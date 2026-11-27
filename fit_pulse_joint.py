"""Candidate-only HiRes calibration with a fixed delay measured from both write edges."""

import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import fit_pulse as pulse
from rram_model import KB_EV, ModelError, Parameters, State

WIDTHS = (500, 200, 100, 20, 10, 5, 2, 1)
READ_EDGE_WINDOWS = (
    ("lrs_rise", (1.00e-6, 1.10e-6)),
    ("lrs_fall", (1.50e-6, 1.62e-6)),
    ("hrs_rise", (3.00e-6, 3.10e-6)),
    ("hrs_fall", (3.50e-6, 3.62e-6)),
)
COORDINATE_NAMES = [
    *pulse.NAMES,
    "hopping_ev",
    "release_ev",
    "hopping_alpha_nm",
    "generation_alpha_nm",
    "initial_gap_nm",
    "hopping_voltage_v",
]


def rising_edge(time, signal, start, stop):
    indices = np.flatnonzero((time >= start) & (time <= stop))
    if len(indices) < 4:
        raise ValueError("上升沿窗口采样点不足")
    t, values = time[indices], signal[indices]
    baseline = np.median(values[:3])
    amplitude = np.percentile(values, 95) - baseline
    if amplitude <= 0:
        raise ValueError("未找到正向上升沿")
    threshold = baseline + 0.3 * amplitude
    crossings = np.flatnonzero((values[:-1] < threshold) & (values[1:] >= threshold))
    if not len(crossings):
        raise ValueError("未找到有效上升沿交点")
    i = crossings[0]
    fraction = (threshold - values[i]) / (values[i + 1] - values[i])
    return float(t[i] + fraction * (t[i + 1] - t[i]))


def edge_alignment(data):
    edges = []
    for phase, start, sign in (("set", 0, 1), ("reset", 2e-6, -1)):
        stop = start + 60e-9
        # With a sub-3 ns pulse the active samples occupy less than 5% of
        # the 60 ns window, so its percentile can describe only the tail.
        voltage_stop = start + data.width_ns * 1e-9 if data.width_ns <= 2 else stop
        voltage = rising_edge(data.time_s, sign * data.voltage_v, start, voltage_stop)
        current = rising_edge(
            data.time_s, sign * data.current_a, start, min(stop, voltage + 30e-9)
        )
        if current < voltage:
            raise ValueError(f"{phase}: 检出负电流时移")
        edges.append(
            dict(
                phase=phase,
                voltage_s=voltage,
                current_s=current,
                lag_s=current - voltage,
            )
        )
    delay = float(np.median([edge["lag_s"] for edge in edges]))
    for edge in edges:
        edge["remaining_lag_s"] = edge["lag_s"] - delay
    return dict(delay_s=delay, edges=edges)


def write_windows(data):
    duration = min(500, data.width_ns + 80) * 1e-9
    return [
        np.flatnonzero((data.time_s >= start) & (data.time_s <= start + duration))
        for start in (0, 2e-6)
    ]


def dc_coordinates(p):
    z = np.r_[
        pulse.HIRES_SEED.copy(),
        p.hopping_ev,
        p.release_ev,
        p.hopping_alpha_m * 1e9,
        p.generation_alpha_m * 1e9,
        0.15,
        p.hopping_voltage_v,
    ]
    z[:6] = [
        math.log(p.conductivity_s_m / 5e5) + p.conduction_ev / (KB_EV * p.ambient_k),
        math.log(p.hopping_density_a_m2 / 1e13),
        p.generation_ev,
        p.recombination_ev,
        p.release_gamma,
        math.log(p.thermal_k_w / 1e5),
    ]
    z[7:10] = [5.394015491627448, 7.352863995975265, p.conduction_ev]
    return z


def candidate_key(metrics):
    errors = np.abs(metrics["relative_errors"])
    return (
        not (metrics["passed"] and metrics["numerical"]["passed"]),
        float(max(errors)),
        float(np.linalg.norm(errors)),
    )


def read_priority_key(metrics):
    coarse, fine = metrics["relative_errors"], metrics["numerical"]["relative_errors"]
    read = max(abs(value) for result in (coarse, fine) for value in result[:2])
    return (read > 0.05, read if read > 0.05 else candidate_key(metrics)[1], read)


def read_edge_residual(data, predicted):
    blocks = []
    for _, window in READ_EDGE_WINDOWS:
        mask = pulse._phase_mask(data, window)
        blocks.append(
            pulse._asinh_residual(data.current_a[mask], predicted[mask])
            / math.sqrt(mask.sum())
        )
    return np.concatenate(blocks)


def read_edge_rmse(data, predicted):
    result = {}
    for name, window in READ_EDGE_WINDOWS:
        mask = pulse._phase_mask(data, window)
        result[name] = float(
            np.sqrt(np.mean((predicted[mask] - data.current_a[mask]) ** 2))
        )
    return result


def read_subwindow_residuals(data, predicted):
    """Split LRS/HRS READ plateaus into sub-windows to block low-then-jump mean cancellation."""
    windows = (
        (1.10e-6, 1.30e-6),
        (1.30e-6, 1.50e-6),
        (3.10e-6, 3.20e-6),
        (3.20e-6, 3.30e-6),
        (3.30e-6, 3.40e-6),
        (3.40e-6, 3.50e-6),
    )
    errors = []
    for window in windows:
        mask = pulse._phase_mask(data, window)
        target = float(np.mean(data.current_a[mask]))
        scale = max(abs(target), 1e-6)
        errors.append((float(np.mean(predicted[mask])) - target) / scale)
    return np.asarray(errors)


def hrs_linear_waveform_residual(data, predicted):
    """Linear relative waveform residual across HRS READ so large false-SET jumps are not compressed."""
    mask = pulse._phase_mask(data, (3.00e-6, 3.62e-6))
    plateau = pulse._phase_mask(data, pulse.READ_WINDOWS[1])
    scale = max(abs(float(np.mean(data.current_a[plateau]))), 1e-5)
    return (predicted[mask] - data.current_a[mask]) / (scale * math.sqrt(mask.sum()))


def hrs_gap_drop_penalty(sim):
    """Smooth fractional gap-loss metric during HRS READ to push false-SET closure out of the window."""
    times = np.asarray(sim.time_s)
    mask = (times >= 3.00e-6) & (times <= 3.62e-6)
    if not np.any(mask):
        return 0.0
    gaps = np.array([state.x_m for state in sim.states])[mask]
    start_gap = float(gaps[0])
    if start_gap <= 0:
        return 1.0
    loss = np.maximum(0.0, (start_gap - gaps) / max(start_gap, 1e-12))
    return float(np.mean(loss) + 0.5 * np.max(loss))


def read_shape_priority_key(metrics):
    coarse, fine = metrics, metrics["numerical"]
    hrs_overshoot = max(
        max(0.0, coarse["envelope_errors"][1]),
        max(0.0, fine["envelope_errors"][1]),
    )
    read = max(
        abs(value)
        for result in (coarse["relative_errors"], fine["relative_errors"])
        for value in result[:2]
    )
    return (
        hrs_overshoot > 0.20,
        read > 0.05,
        hrs_overshoot if hrs_overshoot > 0.20 else 0.0,
        read if read > 0.05 else candidate_key(metrics)[1],
        hrs_overshoot,
    )


def set_coordinates(variant, low, high, reference, state, filament_max_upper_nm=8.0):
    names = COORDINATE_NAMES.copy()
    lower, upper, defaults = [], [], []
    if variant != "baseline":
        low[[2, 13]], high[[2, 13]] = [0.7, 0.1], [2.5, 2]
        names += ["initial_diameter_nm", "radial_shell_nm"]
        lower += [0.5, 0.1]
        upper += [4, 5]
        defaults += [state.w_m * 1e9, reference.radial_shell_m * 1e9]
    if variant in ("radial-field", "variable-cap"):
        names.append("radial_field_scale")
        lower.append(1)
        upper.append(4)
        defaults.append(1)
    if variant == "variable-cap":
        if filament_max_upper_nm <= 5:
            raise ValueError("filament_max_upper_nm 必须大于 5 nm")
        names.append("filament_max_nm")
        lower.append(5)
        upper.append(filament_max_upper_nm)
        defaults.append(reference.filament_max_m * 1e9)
    return names, np.r_[low, lower], np.r_[high, upper], defaults


def set_inputs(z, reference, state):
    if len(z) > 16:
        state = replace(state, w_m=z[16] * 1e-9)
        reference = replace(reference, radial_shell_m=z[17] * 1e-9)
    if len(z) > 18:
        reference = replace(reference, radial_field_scale=z[18])
    if len(z) > 19:
        reference = replace(reference, filament_max_m=z[19] * 1e-9)
    return reference, state


def trajectory_summary(data, sim):
    times = np.asarray(sim.time_s)
    x = np.array([state.x_m for state in sim.states])
    w = np.array([state.w_m for state in sim.states])
    temperature = np.array([point.temperature_k for point in sim.points])
    current = np.array([point.current_a for point in sim.points])
    sample = np.searchsorted(times, [data.width_ns * 1e-9, 1.3e-6, 3.3e-6])
    closure = np.flatnonzero((x == 0) & (times < 1e-6))
    read = (times >= pulse.READ_WINDOWS[0][0]) & (times <= pulse.READ_WINDOWS[0][1])
    voltage = np.interp(times, data.time_s, data.voltage_v)
    return dict(
        closure_ns=float(times[closure[0]] * 1e9) if len(closure) else None,
        states_at_set_end_lrs_hrs=[
            dict(
                time_ns=float(times[i] * 1e9),
                gap_nm=float(x[i] * 1e9),
                diameter_nm=float(w[i] * 1e9),
            )
            for i in sample
        ],
        lrs_conductive_a=float(
            np.trapezoid(current[read], times[read]) / np.ptp(times[read])
        ),
        lrs_effective_s=float(
            np.trapezoid(current[read], times[read])
            / np.trapezoid(voltage[read], times[read])
        ),
        max_temperature_k=float(max(temperature)),
    ), np.column_stack((times, x, w, temperature, current))


def write_shapes(data, delay, peak_rows):
    times = data.time_s
    shapes = []
    for start, sign, peak in zip((0, 2e-6), (1, -1), peak_rows, strict=True):
        end = start + data.width_ns * 1e-9
        # Find the trailing voltage edge within the nominal pulse's second half.
        candidates = np.flatnonzero(
            (times[:-1] >= (start + end) / 2) & (times[1:] <= end + 15e-9)
        )
        slopes = sign * np.diff(data.voltage_v) / np.diff(times)
        if not len(candidates) or np.min(slopes[candidates]) >= 0:
            raise ValueError("写入脉冲缺少有效回零沿")
        edge = candidates[np.argmin(slopes[candidates])]
        center = float((times[edge] + times[edge + 1]) / 2 + delay)
        peak_window = abs(times - times[peak]) <= 10e-9
        falling = (times >= center - 12e-9) & (times <= center + 25e-9)
        tail = (times > center + 25e-9) & (times <= center + 60e-9)
        if not all(np.any(mask) for mask in (peak_window, falling, tail)):
            raise ValueError("局部写入波形窗口采样点不足")
        shapes.append(
            (sign, abs(data.current_a[peak]), center, peak_window, falling, tail)
        )
    return shapes


def huber_residual(error, threshold):
    magnitude = np.abs(error)
    return np.sign(error) * np.sqrt(
        np.minimum(magnitude, threshold) ** 2
        + 2 * threshold * np.maximum(magnitude - threshold, 0)
    )


def write_shape_metrics(time, measured, predicted, shapes):
    rows = []
    for sign, scale, center, peak, falling, tail in shapes:
        window = falling | tail
        indices = np.flatnonzero(window)
        real = indices[np.argmax(-sign * measured[indices])]
        model = indices[np.argmax(-sign * predicted[indices])]
        wrong = window & (sign * measured > 0.05 * scale) & (sign * predicted < 0)
        rows.append(
            dict(
                falling_edge_ns=center * 1e9,
                falling_rmse_a=float(
                    np.sqrt(np.mean((predicted[falling] - measured[falling]) ** 2))
                ),
                peak_local_rmse_a=float(
                    np.sqrt(np.mean((predicted[peak] - measured[peak]) ** 2))
                ),
                tail_rmse_a=float(
                    np.sqrt(np.mean((predicted[tail] - measured[tail]) ** 2))
                ),
                opposite_measured_a=float(measured[real]),
                opposite_predicted_a=float(predicted[model]),
                opposite_measured_ns=float(time[real] * 1e9),
                opposite_predicted_ns=float(time[model] * 1e9),
                premature_reversal_samples=int(np.count_nonzero(wrong)),
            )
        )
    return rows


def mse_regions(data, shapes, write_rows):
    """Partition every current sample once, prioritizing the READ and edge windows."""
    assigned = np.zeros(len(data.time_s), dtype=bool)
    regions = {}

    def add(name, mask, weight, scale=None):
        rows = np.flatnonzero(mask & ~assigned)
        if not len(rows):
            return
        if scale is None:
            scale = float(np.percentile(np.abs(data.current_a[rows]), 95))
        regions[name] = (rows, weight, max(scale, 1e-6))
        assigned[rows] = True

    for name, (start, end) in zip(
        ("lrs", "hrs"), pulse.READ_PULSE_WINDOWS, strict=True
    ):
        add(name, (data.time_s >= start) & (data.time_s <= end), 2)
    for name, (_, scale, _, _, falling, tail) in zip(
        ("set", "reset"), shapes, strict=True
    ):
        add(f"{name}_fall", falling, 2, scale)
        add(f"{name}_tail", tail, 0.25, scale)
    for name, rows, (_, scale, *_) in zip(
        ("set", "reset"), write_rows, shapes, strict=True
    ):
        mask = np.zeros_like(assigned)
        mask[rows] = True
        add(name, mask, 1, scale)
    add("remaining", ~assigned, 0.1, max(shape[1] for shape in shapes))
    return regions


def load_joint_config(path):
    config = json.loads(Path(path).read_text())
    names = config["coordinate_names"]
    by_source = {}
    for entry in config["fits"]:
        low = np.asarray(entry["lower"], dtype=float)
        high = np.asarray(entry["upper"], dtype=float)
        init = np.asarray(entry["initial_coordinates"], dtype=float)
        if not (len(names) == len(low) == len(high) == len(init)):
            raise ValueError(f"{entry['source']}: 坐标与边界长度不一致")
        if not (
            np.all(np.isfinite(low))
            and np.all(np.isfinite(high))
            and np.all(np.isfinite(init))
        ):
            raise ValueError(f"{entry['source']}: 坐标或边界含非有限值")
        if np.any(low >= high) or np.any(init < low) or np.any(init > high):
            raise ValueError(f"{entry['source']}: 初值越界或上下界非法")
        by_source[entry["source"]] = entry
    return config, by_source


def fit_source(source, args, reference, grid, config_entry=None):
    out = Path(args.output) / source.removesuffix(".csv")
    (data,), _ = pulse.prepare(args.input, out / "input", [source])
    alignment = edge_alignment(data)
    delay = alignment["delay_s"]
    pulse.save_json(out / "alignment.json", alignment)
    low = np.r_[pulse.LOWER, 0.5, 0.6, 0.2, 0.2, 0, 0.1]
    high = np.r_[pulse.UPPER, 1.5, 1.8, 1.5, 1.5, 1, 1]
    low[7:9], high[7:9] = [3, 4], [8, 12]
    state = State(0.15e-9, 2.5e-9, 1e-9)
    names, low, high, defaults = set_coordinates(
        args.set_variant,
        low,
        high,
        reference,
        state,
        getattr(args, "filament_max_upper_nm", 8.0),
    )
    if config_entry is not None:
        low = np.asarray(config_entry["lower"], dtype=float)
        high = np.asarray(config_entry["upper"], dtype=float)
        z = np.asarray(config_entry["initial_coordinates"], dtype=float)
        if z.shape != low.shape or z.shape != (len(names),):
            raise ValueError("配置文件坐标维度与当前模型变体不匹配")
        seeds = {"config": z}
        seed_sources = {"config": str(args.joint_config)}
    else:
        initial = np.clip(np.r_[dc_coordinates(reference), defaults], low, high)
        initial[14] = pulse._initial_gap_seed(initial[:16], reference, state, 100e-6)
        seeds = {"dc": initial}
        seed_sources = {"dc": str(args.dc_reference)}
        previous_report = (
            args.previous_candidates / source.removesuffix(".csv") / "report.json"
            if args.previous_candidates is not None
            else None
        )
        if args.edge_seed_report is not None:
            z = np.asarray(
                json.loads(args.edge_seed_report.read_text())["final_coordinates"]
            )
            if z.shape != low.shape or np.any(z < low) or np.any(z > high):
                raise ValueError("指定的候选初值与当前模型边界不兼容")
            seeds = {"paired": z}
            seed_sources = {"paired": str(args.edge_seed_report)}
        elif previous_report is not None and previous_report.is_file():
            saved = json.loads(previous_report.read_text())
            selected = saved["selected"]
            z = saved["candidates"][selected]["final_coordinates"]
            seeds["previous"] = np.clip(np.r_[z[:16], defaults], low, high)
            seed_sources["previous"] = str(
                previous_report.parent / selected / "report.json"
            )
        elif args.previous_candidates is not None:
            group = f"{data.width_ns}ns_hires"
            paths = [args.previous_candidates / group / "fit_config.json"]
            paths.extend(
                args.previous_candidates / branch / group / "fit_config.json"
                for branch in ("retry", "continuation")
            )
            reports = []
            for path in paths:
                if path.is_file():
                    report = json.loads(path.with_name("report.json").read_text())
                    stats = report["statistics"][0]
                    errors = np.abs(stats["read_mean_relative_error"])
                    peaks = [
                        abs(p["relative_error"]) for p in stats["pulse_peaks"].values()
                    ]
                    read = float(max(errors))
                    reports.append(
                        ((read > 0.05, max(peaks) if read <= 0.05 else read), path)
                    )
            if reports:
                previous = min(reports)[1]
                z = np.asarray(json.loads(previous.read_text())["final_coordinates"])
                seeds["previous"] = np.clip(np.r_[z[:16], defaults], low, high)
                seed_sources["previous"] = str(previous)

    measured = data.current_a
    windows = write_windows(data)
    signs = (1, -1)
    peak_rows = [
        ids[np.argmax(sign * measured[ids])]
        for ids, sign in zip(windows, signs, strict=True)
    ]
    scales = measured[peak_rows]
    if np.any(np.asarray(signs) * scales <= 0):
        raise ValueError("SET/RESET 窗口缺少正确极性的电流峰")
    shapes = (
        write_shapes(data, delay, peak_rows)
        if (args.edge_seed_report is not None or args.edge_objective != "standard")
        else []
    )

    regions = mse_regions(data, shapes, windows) if shapes else {}

    def predict(z, step, full=False):
        params, initial_state = set_inputs(z, reference, state)
        return pulse.predict(
            data,
            z[:16],
            params,
            initial_state,
            grid_s=step,
            include_sample_nodes=full,
            include_priority_nodes=True,
            current_delay_s=delay,
            initial_observed_a=float(measured[0]),
            charge_conserving_capacitance=True,
        )

    def measures(y):
        rows = [
            ids[np.argmax(sign * y[ids])]
            for ids, sign in zip(windows, signs, strict=True)
        ]
        errors = np.r_[pulse._read_relative_errors(data, y), y[rows] / scales - 1]
        return errors, rows

    def residual(z, stage=None):
        y, sim, _ = predict(z, grid)
        errors, _ = measures(y)
        params, initial_state = set_inputs(z, reference, state)
        conductance = pulse._initial_conductance_residual(
            z[:16], params, initial_state, 100e-6
        )
        if stage == "read":
            if args.edge_objective == "read-edge-first":
                envelope = pulse._read_pulse_envelope_errors(data, y)
                overshoot = np.maximum(envelope - 0.10, 0.0)
                return np.r_[
                    errors[:2] / 0.02,
                    read_subwindow_residuals(data, y) / 0.02,
                    overshoot / 0.02,
                    np.array([25.0 * hrs_gap_drop_penalty(sim)]),
                    4.0 * hrs_linear_waveform_residual(data, y) / 0.05,
                    3.0 * pulse._read_waveform_residual(data, y),
                    5.0 * read_edge_residual(data, y),
                    0.1 * conductance,
                ]
            return np.r_[
                errors[:2] / 0.01,
                0.1 * conductance,
                0.1 * pulse._read_waveform_residual(data, y),
            ]
        if stage == "refine":
            guard = np.maximum(np.abs(errors[:2]) - 0.04, 0)
            if args.edge_objective == "read-edge-first":
                envelope = pulse._read_pulse_envelope_errors(data, y)
                overshoot = np.maximum(envelope - 0.10, 0.0)
                return np.r_[
                    errors[:2] / 0.05,
                    40 * guard / 0.05,
                    read_subwindow_residuals(data, y) / 0.03,
                    overshoot / 0.02,
                    np.array([25.0 * hrs_gap_drop_penalty(sim)]),
                    4.0 * hrs_linear_waveform_residual(data, y) / 0.05,
                    errors[2:] / 0.05,
                    0.5 * conductance,
                    3.0 * pulse._read_waveform_residual(data, y),
                    5.0 * read_edge_residual(data, y),
                ]
            return np.r_[
                errors[:2] / 0.05,
                40 * guard / 0.05,
                errors[2:] / 0.05,
                0.5 * conductance,
                2 * pulse._read_waveform_residual(data, y),
            ]
        if args.edge_objective == "weighted-mse":
            return np.concatenate(
                [
                    (y[rows] - measured[rows])
                    * math.sqrt(weight / len(rows))
                    / (0.05 * scale)
                    for rows, weight, scale in regions.values()
                ]
                + [np.array([0.5 * conductance])]
            )
        main = np.r_[
            errors / 0.05,
            0.5 * (y[peak_rows] / scales - 1) / 0.05,
            2 * pulse._read_waveform_residual(data, y),
            0.5 * conductance,
        ]

        if args.edge_objective == "standard":
            return main
        blocks = []
        for sign, scale, _, peak, falling, tail in shapes:
            error = (y - measured) / scale
            blocks.extend(
                [
                    error[peak] / (0.10 * math.sqrt(np.count_nonzero(peak))),
                    error[falling] / (0.05 * math.sqrt(np.count_nonzero(falling))),
                    0.25
                    * huber_residual(error[tail], 0.10)
                    / (0.10 * math.sqrt(np.count_nonzero(tail))),
                ]
            )
            wrong_polarity = np.maximum(-sign * y[falling], 0)
            expected_reverse = np.maximum(-sign * measured[falling], 0)
            blocks.append(
                np.maximum(wrong_polarity - expected_reverse, 0)
                / (scale * 0.05 * math.sqrt(np.count_nonzero(falling)))
            )
        return np.concatenate([main, *blocks])

    def jacobian(z, stage=None):
        base = residual(z, stage)
        columns = []
        for i, step in enumerate(0.002 * (high - low)):
            if z[i] + step > high[i]:
                step = -step
            shifted = z.copy()
            shifted[i] += step
            columns.append((residual(shifted, stage) - base) / step)
        return np.column_stack(columns)

    def metrics(y):
        if not np.isfinite(y).all():
            raise ValueError("预测含非有限值")
        errors, rows = measures(y)
        envelope = pulse._read_pulse_envelope_errors(data, y)
        lrs = pulse._phase_mask(data, pulse.READ_WINDOWS[0])
        lrs_voltage = float(np.mean(data.voltage_v[lrs]))
        return dict(
            write_shape_metrics=write_shape_metrics(data.time_s, measured, y, shapes),
            read_edge_rmse_a=read_edge_rmse(data, y),
            region_rmse={
                name: dict(
                    rows=len(rows),
                    weight=weight,
                    scale_a=scale,
                    rmse_a=float(np.sqrt(np.mean((y[rows] - measured[rows]) ** 2))),
                )
                for name, (rows, weight, scale) in regions.items()
            },
            lrs_measured_a=float(np.mean(measured[lrs])),
            lrs_predicted_a=float(np.mean(y[lrs])),
            lrs_measured_effective_s=float(np.mean(measured[lrs])) / lrs_voltage,
            lrs_predicted_effective_s=float(np.mean(y[lrs])) / lrs_voltage,
            relative_errors=errors.tolist(),
            envelope_errors=envelope.tolist(),
            measured_peak_a=scales.tolist(),
            predicted_peak_a=y[rows].tolist(),
            peak_time_error_ns=(
                (data.time_s[rows] - data.time_s[peak_rows]) * 1e9
            ).tolist(),
            rmse_a=float(np.sqrt(np.mean((y - measured) ** 2))),
            read_passed=bool(max(abs(errors[:2])) <= 0.05),
            passed=bool(max(abs(errors)) <= 0.05 and max(abs(envelope)) <= 0.10),
        )

    def optimize(z, budget, stage=None):
        return least_squares(
            residual,
            z,
            args=(stage,),
            bounds=(low, high),
            jac=jacobian,
            max_nfev=budget,
            x_scale="jac",
            ftol=1e-5,
            xtol=1e-5,
        )

    def evaluate(z):
        y, sim, _ = predict(z, grid, full=True)
        fine, _, _ = predict(z, grid / 2, full=True)
        return y, sim, fine, metrics(y), metrics(fine)

    def read_quality(evaluation):
        return max(
            abs(value)
            for result in evaluation[-2:]
            for value in result["relative_errors"][:2]
        )

    def hrs_overshoot_quality(evaluation):
        return max(max(0.0, result["envelope_errors"][1]) for result in evaluation[-2:])

    def stage_rank(evaluation):
        if args.edge_objective == "read-edge-first":
            ov = hrs_overshoot_quality(evaluation)
            rq = read_quality(evaluation)
            return (ov > 0.20, rq > 0.05, ov if ov > 0.20 else 0.0, rq, ov)
        return (read_quality(evaluation),)

    candidates = {}
    failures = {}
    for name, z in seeds.items():
        folder = out / name
        folder.mkdir(exist_ok=True)
        try:
            stages = []
            if args.edge_objective in ("read-first", "read-edge-first"):
                first = optimize(z, min(30, args.max_nfev), "read")
                chosen = ("initial", z, evaluate(z))
                stage = ("read", first.x, evaluate(first.x))
                if stage_rank(stage[2]) <= stage_rank(chosen[2]):
                    chosen = stage
                stages.append(
                    dict(
                        name="read",
                        nfev=first.nfev,
                        message=first.message,
                        read_max_error=read_quality(stage[2]),
                        hrs_overshoot=hrs_overshoot_quality(stage[2]),
                    )
                )
                remaining = args.max_nfev - first.nfev
                if remaining > 0:
                    if args.edge_objective == "read-edge-first":
                        refine = (
                            read_quality(chosen[2]) <= 0.05
                            and hrs_overshoot_quality(chosen[2]) <= 0.20
                        )
                    else:
                        refine = read_quality(chosen[2]) <= 0.05
                    label = "refine" if refine else "read"
                    second = optimize(chosen[1], remaining, label)
                    stage = (label, second.x, evaluate(second.x))
                    quality = read_quality(stage[2])
                    overshoot_q = hrs_overshoot_quality(stage[2])
                    if refine:
                        accepted = quality <= 0.05 and (
                            args.edge_objective != "read-edge-first"
                            or overshoot_q <= 0.20
                        )
                    else:
                        accepted = stage_rank(stage[2]) <= stage_rank(chosen[2])
                    if accepted:
                        chosen = stage
                    stages.append(
                        dict(
                            name=label,
                            nfev=second.nfev,
                            message=second.message,
                            read_max_error=quality,
                            hrs_overshoot=overshoot_q,
                            accepted=accepted,
                        )
                    )
                selected_stage, coordinates, evaluation = chosen
                nfev = sum(item["nfev"] for item in stages)
                success = read_quality(evaluation) <= 0.05 and (
                    args.edge_objective != "read-edge-first"
                    or hrs_overshoot_quality(evaluation) <= 0.20
                )
                message = stages[-1]["message"]
            else:
                result = optimize(z, args.max_nfev)
                coordinates = result.x
                nfev, success, message = result.nfev, result.success, result.message
                selected_stage = args.edge_objective
                evaluation = evaluate(coordinates)
            y, sim, fine, report, refined = evaluation
        except (ValueError, ModelError, OverflowError) as exc:
            failures[name] = str(exc)
            pulse.save_json(folder / "failure.json", failures[name])
            continue
        params, initial_state = set_inputs(coordinates, reference, state)
        p, options, response = pulse._decode_candidate(coordinates[:16], params)
        trajectory, trajectory_data = trajectory_summary(data, sim)
        np.savetxt(
            folder / "trajectory.csv",
            trajectory_data,
            delimiter=",",
            comments="",
            header="time_s,gap_m,diameter_m,temperature_k,conductive_a",
        )
        cap_replay = None
        if args.set_variant == "variable-cap" and data.width_ns in (100, 500):
            z_fixed = coordinates.copy()
            z_fixed[19] = 5
            try:
                y_fixed, sim_fixed, _ = predict(z_fixed, grid, full=True)
                cap_replay = dict(
                    metrics=metrics(y_fixed),
                    trajectory=trajectory_summary(data, sim_fixed)[0],
                )
            except (ValueError, ModelError, OverflowError) as exc:
                cap_replay = dict(error=str(exc))
        report.update(
            coordinate_names=names,
            edge_objective=args.edge_objective,
            selected_stage=selected_stage,
            optimization_stages=stages,
            conductive_polarity_violations=sum(
                1 for point in sim.points if point.internal_v * point.switching_a < 0
            ),
            seed_source=seed_sources[name],
            trajectory=trajectory,
            fixed_5nm_replay=cap_replay,
            initial_coordinates=z.tolist(),
            final_coordinates=coordinates.tolist(),
            lower=low.tolist(),
            upper=high.tolist(),
            success=success,
            message=message,
            nfev=nfev,
            fixed_delay_ns=delay * 1e9,
            capacitance_pf=coordinates[7],
            response_ns=response * 1e9,
            bound_hits=np.flatnonzero(
                np.minimum(coordinates - low, high - coordinates) <= 0.01 * (high - low)
            ).tolist(),
            numerical=refined,
            numerical_pass_changed=refined["passed"] != report["passed"],
            numerical_max_change_a=float(max(abs(fine - y))),
        )
        pulse.save_json(folder / "report.json", report)
        pulse.save_json(
            folder / "parameters.json",
            dict(
                device=asdict(p),
                transient=asdict(options),
                reference=asdict(reference),
                initial_gap_nm=coordinates[14],
                initial_state=asdict(
                    replace(initial_state, x_m=coordinates[14] * 1e-9)
                ),
                response_ns=response * 1e9,
                delay_s=delay,
            ),
        )
        np.savetxt(
            folder / "prediction.csv",
            np.column_stack(
                (
                    data.time_s,
                    data.time_s - delay,
                    data.voltage_v,
                    measured,
                    y,
                    fine,
                )
            ),
            delimiter=",",
            comments="",
            header="time_s,aligned_current_time_s,voltage_v,measured_a,predicted_a,refined_a",
        )
        pulse.plot_result(data, y, folder, filename="comparison.png", zoom_peaks=True)
        candidates[name] = report
        print(source, name, report["relative_errors"], flush=True)
    if not candidates:
        raise ValueError(f"所有初值失败: {failures}")
    assert (
        hashlib.sha256((Path(args.input) / source).read_bytes()).hexdigest()
        == data.source_sha256
    )
    if args.edge_objective == "read-edge-first":
        rank = read_shape_priority_key
    elif args.edge_objective == "read-first":
        rank = read_priority_key
    else:
        rank = candidate_key
    selected = min(candidates, key=lambda name: rank(candidates[name]))
    pulse.save_json(
        out / "report.json",
        dict(
            source=source,
            set_variant=args.set_variant,
            source_sha256=data.source_sha256,
            rows=len(measured),
            grid_s=grid,
            alignment=alignment,
            selected=selected,
            candidates=candidates,
            failures=failures,
        ),
    )


def run(args):
    config_by_source = {}
    if getattr(args, "joint_config", None) is not None:
        config, config_by_source = load_joint_config(args.joint_config)
        args.edge_objective = config["edge_objective"]
        args.set_variant = config["set_variant"]
        args.max_nfev = int(config["max_nfev"])
        dc_ref_path = args.dc_reference or Path(config["dc_reference"])
        reference = Parameters(**json.loads(dc_ref_path.read_text()))
        grids = {
            row["source"]: row["optimizer_grid_ns"] * 1e-9 for row in config["fits"]
        }
        sources = args.dataset or [row["source"] for row in config["fits"]]
    else:
        reference = Parameters(**json.loads(args.dc_reference.read_text()))
        manifest = json.loads(
            (Path(__file__).parent / "configs/accepted_pulse_fits.json").read_text()
        )
        grids = {
            row["source"]: row["optimizer_grid_ns"] * 1e-9 for row in manifest["fits"]
        }
        sources = args.dataset or [f"pulse_iv_{width}ns_HiRes.csv" for width in WIDTHS]
    root = Path(args.output)
    if not root.resolve().is_relative_to((Path(__file__).parent / "tmp").resolve()):
        raise ValueError("edge-joint 候选输出必须位于仓库 tmp/")
    failed = False
    for source in sources:
        try:
            fit_source(
                source,
                args,
                reference,
                grids[source],
                config_entry=config_by_source.get(source),
            )
        except (ValueError, ModelError, OSError, KeyError, OverflowError) as exc:
            failed = True
            print(f"{source}: {exc}", flush=True)
    return int(failed)
