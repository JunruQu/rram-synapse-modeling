"""原始数据换算及 READ 窗口回归。"""

import numpy as np
import pytest

from fit_ltp import prepare, read_trend_residual


def test_prepare_preserves_source_and_signed_conversion(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "data/ltp_ltd"
    source.mkdir(parents=True)
    a = np.array(
        [
            [0.1e-6, 1.2, 0.01],
            [1.2e-6, -0.4, -0.002],
            [1.3e-6, -0.38, -0.006],
            [2.1e-6, -1.3, -0.01],
            [3.2e-6, -0.4, -0.004],
        ]
    )
    path = source / "ltp_ltd_100ns.csv"
    np.savetxt(path, a, delimiter=",")
    original = path.read_bytes()
    out, g, t, v = prepare(100, tmp_path / "result")
    assert path.read_bytes() == original
    assert g[0] == pytest.approx((-0.004 / 50) / (-0.39 + 0.004))
    assert g[1] == pytest.approx((-0.004 / 50) / (-0.4 + 0.004))
    assert np.all(np.diff(t) > 0)
    assert min(v) < 0 < max(v)
    assert (
        (out / "prepared.csv")
        .read_text()
        .startswith("source_row,time_s,vforce_v,vsense_v")
    )


def test_first_read_error_is_not_hidden_by_bin_median():
    observed = np.ones(12)
    prediction = observed.copy()
    prediction[0] = 3
    groups = [np.arange(6), np.arange(6, 12)]
    assert np.median(prediction[:6]) == np.median(observed[:6])
    assert (
        np.linalg.norm(read_trend_residual(prediction, observed, groups, np.ones(2)))
        > 0
    )
    assert np.all(read_trend_residual(observed, observed, groups, np.ones(2)) == 0)


def test_early_read_error_is_not_hidden_by_trend_bin():
    observed = np.ones(100)
    prediction = observed.copy()
    prediction[4] = 2
    groups = [np.arange(50), np.arange(50, 100)]
    assert np.median(prediction[:50]) == 1
    assert (
        np.linalg.norm(read_trend_residual(prediction, observed, groups, np.ones(2)))
        > 0
    )


def test_initial_width_decoding_preserves_material_geometry():
    from fit_ltp import decode_ltp
    from rram_model import Parameters, State

    reference = Parameters()
    coordinates = [2.0, 0.8, np.log(2e5), 0.5, 0.6, 0.6, 0.5]
    parameters, initial = decode_ltp(coordinates, reference, State())
    assert initial.w_m == pytest.approx(0.5e-9)
    assert parameters.seed_diameter_m == reference.seed_diameter_m
    assert parameters.filament_max_m == reference.filament_max_m
    coordinates[6] = 0.4
    with pytest.raises(ValueError):
        decode_ltp(coordinates, reference, State())


@pytest.mark.parametrize("width", [100, 1])
def test_independent_warm_starts_and_common_width_seeds(width):
    from fit_ltp import (
        INITIAL_WIDTH_BOUNDS_NM,
        decode_ltp,
        load_initialization,
        width_seeds,
    )
    from rram_model import Parameters, State

    warm = load_initialization(width)
    assert f"/{width}ns/" in warm["warm_origin"]
    if width == 1:
        assert "thin_filament" in warm["warm_origin"]
        assert warm["initial_state"]["w_m"] * 1e9 == pytest.approx(0.829, abs=0.002)
    else:
        assert "mean_read_updated" in warm["warm_origin"]
    z = np.array([2, 1, 12, 0.5, 0.6, 0.6, warm["initial_state"]["w_m"] * 1e9])
    assert INITIAL_WIDTH_BOUNDS_NM == (0.5, 2.5)
    for diameter in INITIAL_WIDTH_BOUNDS_NM:
        trial = z.copy()
        trial[6] = diameter
        parameters, initial = decode_ltp(
            trial,
            Parameters(**warm["parameters"]),
            State(**warm["initial_state"]),
        )
        assert initial.w_m * 1e9 == pytest.approx(diameter)
        assert parameters.filament_max_m == 5e-9
    seeds = width_seeds(z)
    np.testing.assert_array_equal(seeds[0], z)
    assert [seed[6] for seed in seeds[1:]] == [0.65, 0.8, 1, 1.5, 2.5]
    for seed in seeds:
        np.testing.assert_array_equal(seed[:6], z[:6])


def test_unified_cli_runs_two_independent_fits(tmp_path, monkeypatch):
    import fit_ltp

    calls = []
    monkeypatch.setattr(fit_ltp, "fit", lambda *args: calls.append(args))
    monkeypatch.setattr(fit_ltp, "summarize", lambda *args: None)
    fit_ltp.main(["--unified", "--max-nfev", "40", "--output", str(tmp_path)])
    assert [call[0] for call in calls] == [100, 1]
    for call in calls:
        assert call[2:] == (20,)


def test_asymmetric_measured_drive_and_rtn_robust_residual(tmp_path):
    from fit_ltp import (
        UNIFIED_COORDINATE_NAMES,
        decode_ltp_unified,
        extract_pulse_physics,
        load_ltp_config,
        prepare,
        read_curve_residual,
    )
    from rram_model import Parameters, State, TransientOptions, simulate_transient

    # Build a synthetic 3-cycle (2 SET + 1 RESET) high-res file
    t = np.arange(0, 6e-6, 10e-9)
    vf = np.zeros_like(t)
    vs = np.zeros_like(t)
    for k, amp in enumerate((0.92, 0.92, -1.23)):
        t0 = k * 2e-6
        wr = (t >= t0 + 10e-9) & (t <= t0 + 90e-9)
        rd = (t >= t0 + 1.05e-6) & (t <= t0 + 1.55e-6)
        vf[wr] = amp
        vs[wr] = 0.02 * np.sign(amp)
        vf[rd] = -0.386
        vs[rd] = -0.008
    np.savetxt(
        tmp_path / "ltp_ltd_100ns.csv", np.column_stack((t, vf, vs)), delimiter=","
    )
    _, g, td, vd = prepare(
        100,
        tmp_path / "out",
        input_dir=tmp_path,
        write_mode="measured",
        set_cycles=2,
        reset_cycles=1,
    )
    assert len(g) == 3
    assert np.all(np.diff(td) > 0)
    assert np.max(vd) > 0.8 and np.min(vd) < -1.1

    # Single RTN glitch at last SET point should not move median endpoint anchor
    obs = np.r_[np.linspace(1e-4, 7e-4, 30), np.linspace(7e-4, 2e-4, 30)]
    obs_glitch = obs.copy()
    obs_glitch[29] = 4e-4
    r_clean = read_curve_residual(obs, obs, 30)
    r_glitch = read_curve_residual(obs, obs_glitch, 30)
    assert np.allclose(r_clean, 0.0)
    # Only the single-point residual at index 29 should respond; robust endpoint stays 0
    assert abs(r_glitch[29]) > 0
    assert np.allclose(r_glitch[60:], 0.0)
    # With clean_mask excluding the glitch point, entire residual stays 0
    cm = np.ones(60, dtype=bool)
    cm[29] = False
    assert np.allclose(read_curve_residual(obs, obs_glitch, 30, clean_mask=cm), 0.0)

    # Config bounds validation
    bad_cfg = tmp_path / "bad_ltp.json"
    bad_cfg.write_text(
        __import__("json").dumps(
            {
                "coordinate_names": UNIFIED_COORDINATE_NAMES,
                "fits": [
                    {
                        "width_ns": 100,
                        "lower": [0.0] * len(UNIFIED_COORDINATE_NAMES),
                        "upper": [1.0] * len(UNIFIED_COORDINATE_NAMES),
                        "initial_coordinates": [2.0] * len(UNIFIED_COORDINATE_NAMES),
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="越界"):
        load_ltp_config(bad_cfg)

    # Physical state invariants on extract_pulse_physics
    z = [0.0, 0.0, 0.3, 0.5, 1.5, 6.0, 2.0, 0.5, 1.0, 1.0, 1.2, 0.4, 0.6, 1.0]
    par, init = decode_ltp_unified(z, Parameters(), State())
    res = simulate_transient(
        td,
        vd,
        init,
        par,
        TransientOptions(thermal_time_s=20e-9),
        rtol=1e-3,
        max_step_s=50e-9,
    )
    phys, drift = extract_pulse_physics(td, vd, res, par, 3)
    assert phys.shape == (3, 8)
    assert np.all((phys[:, 1] >= 0) & (phys[:, 1] <= phys[:, 2] + 1e-12))
    assert np.all(
        (phys[:, 3] >= par.seed_diameter_m * 1e9 - 1e-9)
        & (phys[:, 3] <= phys[:, 4] + 1e-9)
    )
    assert np.all(phys[:, 6] >= phys[:, 5] - 1e-6)
    assert np.all(phys[:, 5] >= par.ambient_k - 1e-6)
    assert len(drift) == 3
