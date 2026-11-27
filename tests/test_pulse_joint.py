import json

import numpy as np
import pytest

from fit_pulse import PulseData, measurement_response
from fit_pulse_joint import edge_alignment, write_windows


def test_both_polarities_use_one_delay():
    time = np.arange(25001) * 0.16e-9
    voltage = np.zeros_like(time)
    current = np.zeros_like(time)
    for start, sign in ((0, 1), (2e-6, -1)):
        voltage[(time >= start + 4e-9) & (time <= start + 22e-9)] = sign
        current[(time >= start + 12e-9) & (time <= start + 30e-9)] = sign
    data = PulseData("edges", time, voltage, current, 20, "hires", 0)
    alignment = edge_alignment(data)
    delay = alignment["delay_s"]
    assert delay == pytest.approx(8e-9, abs=0.16e-9)
    assert all(abs(edge["remaining_lag_s"]) < 0.16e-9 for edge in alignment["edges"])
    # Evaluating the delayed observation on the acquisition axis is equivalent
    # to querying the undelayed observation once on the aligned current axis.
    predicted = measurement_response(time, voltage, time, delay_s=delay)
    aligned = measurement_response(time, voltage, time - delay)
    np.testing.assert_array_equal(predicted, aligned)


def test_missing_edge_is_reported():
    time = np.arange(25001) * 0.16e-9
    zeros = np.zeros_like(time)
    with pytest.raises(ValueError, match="上升沿"):
        edge_alignment(PulseData("flat", time, zeros, zeros, 100, "hires", 0))


def test_single_pulse_window_excludes_record_end():
    time = np.array([0, 20e-9, 2e-6, 2.02e-6, 4e-6])
    data = PulseData("end", time, time, time, 100, "hires", 0)
    set_rows, reset_rows = write_windows(data)
    np.testing.assert_array_equal(set_rows, [0, 1])
    np.testing.assert_array_equal(reset_rows, [2, 3])


def test_short_voltage_pulse_is_not_lost_in_background_percentile():
    time = np.arange(25000) * 0.16e-9 + 0.065e-9
    voltage = np.zeros_like(time)
    current = np.zeros_like(time)
    for index, sign in ((0, 1), (12500, -1)):
        voltage[index : index + 6] = sign * np.array([0.28, 0.8, 1.68, 1.91, 1.88, 1.2])
        current[index + 90 : index + 120] = sign * 1e-3
    data = PulseData("one_ns", time, voltage, current, 1, "hires", 0)
    assert edge_alignment(data)["delay_s"] == pytest.approx(14e-9, abs=0.5e-9)


def test_prepare_preserves_already_converted_hires_sign(tmp_path):
    from fit_pulse import prepare

    source = tmp_path / "pulse_iv_100ns_HiRes.csv"
    source.write_text(
        "time_s,voltage_v,measured_a\n0.0,0.2,0.001\n"
        "0.001,-0.3,-0.002\n0.002,0.4,0.003\n"
    )
    (data,), audit = prepare(tmp_path, tmp_path / "prepared")
    np.testing.assert_array_equal(data.voltage_v, [0.2, -0.3, 0.4])
    np.testing.assert_array_equal(data.current_a, [0.001, -0.002, 0.003])
    assert audit["files"][0]["source_columns"] == ["time_s", "voltage_v", "measured_a"]


def test_falling_windows_keep_signed_ring_and_ignore_early_edges():
    from fit_pulse_joint import write_shape_metrics, write_shapes

    t = np.arange(25001) * 0.16e-9
    voltage = np.zeros_like(t)
    current = voltage.copy()
    peak_rows = []
    for start, sign in ((0, 1), (2e-6, -1)):
        on = (t > start + 2e-9) & (t < start + 100e-9)
        voltage[on] = sign
        current[on] = sign * 0.001
        peak_rows.append(np.argmin(abs(t - start - 90e-9)))
    data = PulseData("ring", t, voltage, current, 100, "hires", 0)
    shapes = write_shapes(data, 10e-9, peak_rows)
    predicted = current.copy()
    for sign, _, center, _, _, _ in shapes:
        predicted[np.argmin(abs(t - center + 11e-9))] = -sign * 0.002
    metrics = write_shape_metrics(t, current, predicted, shapes)
    assert [m["premature_reversal_samples"] for m in metrics] == [1, 1]
    assert [m["opposite_predicted_a"] for m in metrics] == [-0.002, 0.002]


def test_huber_tail_is_quadratic_near_zero_and_linear_for_outliers():
    from fit_pulse_joint import huber_residual

    residual = huber_residual(np.array([-0.5, -0.05, 0, 0.05, 0.5]), 0.1)
    np.testing.assert_allclose(residual, [-0.3, -0.05, 0, 0.05, 0.3])


def test_weighted_mse_regions_partition_all_samples():
    from fit_pulse_joint import mse_regions

    t = np.array([0, 10e-9, 20e-9, 40e-9, 1.2e-6, 2e-6, 3.2e-6, 4e-6])
    data = PulseData("partition", t, t, np.ones_like(t), 10, "hires", 0)
    falling = np.isin(t, [10e-9, 20e-9])
    tail = t == 40e-9
    empty = np.zeros(len(t), dtype=bool)
    shapes = [(1, 1, 0, empty, falling, tail), (-1, 1, 2e-6, empty, empty, empty)]
    regions = mse_regions(data, shapes, [np.arange(4), np.array([5])])
    np.testing.assert_array_equal(
        np.sort(np.concatenate([rows for rows, _, _ in regions.values()])),
        np.arange(len(t)),
    )
    np.testing.assert_array_equal(regions["set"][0], [0])
    assert regions["set_fall"][1] > regions["set_tail"][1]


def test_read_priority_requires_both_read_means_on_both_grids():
    from fit_pulse_joint import read_priority_key

    def report(coarse, fine):
        return dict(
            relative_errors=coarse,
            passed=False,
            numerical=dict(relative_errors=fine, passed=False),
        )

    read_match = report([0.04, -0.03, 0.20, -0.2], [0.04, -0.05, 0.2, -0.2])
    peak_match = report([0.01, -0.049, 0, 0], [0.01, -0.051, 0, 0])
    assert read_priority_key(read_match) < read_priority_key(peak_match)


def test_read_edge_residual_and_rmse_cover_all_four_edges():
    from fit_pulse_joint import read_edge_residual, read_edge_rmse

    t = np.linspace(0, 4e-6, 4001)
    measured = np.zeros_like(t)
    predicted = measured.copy()
    predicted[(t >= 3.50e-6) & (t <= 3.62e-6)] = 1e-4
    data = PulseData("edges", t, np.zeros_like(t), measured, 100, "hires", 0)
    res = read_edge_residual(data, predicted)
    assert np.all(np.isfinite(res))
    assert np.linalg.norm(res) > 0
    rmse = read_edge_rmse(data, predicted)
    assert set(rmse) == {"lrs_rise", "lrs_fall", "hrs_rise", "hrs_fall"}
    assert rmse["lrs_rise"] == 0
    assert rmse["hrs_fall"] == pytest.approx(1e-4)


def test_read_shape_priority_prefers_jump_free_hrs():
    from fit_pulse_joint import read_shape_priority_key

    def report(errors, env):
        return dict(
            relative_errors=errors,
            envelope_errors=env,
            passed=False,
            numerical=dict(relative_errors=errors, envelope_errors=env, passed=False),
        )

    jump_free = report([0.04, -0.04, 0.15, -0.15], [0.08, 0.05])
    jumping_mean_ok = report([0.01, 0.001, 0.02, 0.02], [0.05, 0.95])
    assert read_shape_priority_key(jump_free) < read_shape_priority_key(jumping_mean_ok)


def test_load_joint_config_validates_bounds(tmp_path):
    from fit_pulse_joint import load_joint_config

    cfg = tmp_path / "joint.json"
    cfg.write_text(
        json.dumps(
            {
                "edge_objective": "read-edge-first",
                "set_variant": "variable-cap",
                "max_nfev": 45,
                "dc_reference": "output/pulse/dc_reference_parameters.json",
                "coordinate_names": ["a", "b"],
                "fits": [
                    {
                        "source": "pulse_iv_10ns_HiRes.csv",
                        "optimizer_grid_ns": 0.5,
                        "lower": [0.0, 1.0],
                        "upper": [1.0, 2.0],
                        "initial_coordinates": [0.5, 2.5],
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="越界"):
        load_joint_config(cfg)
