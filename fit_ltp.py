"""连续 LTP/LTD 定性校准；原始文件不改写。"""

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from rram_model import (
    KB_EV,
    Parameters,
    State,
    TransientOptions,
    _fixed_temperature_point,
    simulate_transient,
)

INITIAL_WIDTH_BOUNDS_NM = (0.5, 2.5)
UNIFIED_COORDINATE_NAMES = [
    "log_sigma300_over_5e5",
    "log_J0_over_1e13",
    "hopping_voltage_v",
    "initial_gap_nm",
    "initial_diameter_nm",
    "filament_max_nm",
    "generation_ev",
    "generation_alpha_nm",
    "radial_shell_nm",
    "radial_field_scale",
    "release_ev",
    "release_gamma",
    "recombination_ev",
    "log_Rth_over_1e5",
]


def _resolve_ltp_csv(width, input_dir=None):
    if input_dir is not None:
        base = Path(input_dir)
        candidates = [
            base / f"ltp_ltd_{width}ns.csv",
            base / "ltp_ltd" / f"ltp_ltd_{width}ns.csv",
        ]
    else:
        candidates = [
            Path(f"data/ltp_ltd/ltp_ltd_{width}ns.csv"),
            Path(f"data/ltp_ltd_{width}ns.csv"),
        ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def _detect_rtn_glitches(g, threshold_s=50e-6, set_cycles=None):
    """分阶段用局部中位窗识别单周期 RTN 瞬时毛刺（短序列 <20 点不做毛刺剔除）。"""
    glitches = []
    n = len(g)
    segments = (
        [(0, set_cycles), (set_cycles, n)] if set_cycles is not None else [(0, n)]
    )
    for start, stop in segments:
        count = stop - start
        if count < 20:
            continue
        seg = g[start:stop]
        for i in range(count):
            lo, hi = max(0, i - 5), min(count, i + 6)
            med = float(np.median(seg[lo:hi]))
            if abs(float(seg[i]) - med) > threshold_s:
                glitches.append(start + i)
    return glitches


def reconstruct_measured_drive(a, cycles, write_step_s=2e-9):
    """按实测 Vdut=Vforce-Vsense 保形构建驱动波形（用于 100 ns 高分辨数据）。"""
    vdut = a[:, 1] - a[:, 2]
    ids = np.floor(a[:, 0] / 2e-6).astype(int)
    write_grid = np.arange(0.0, 130e-9 + 0.5 * write_step_s, write_step_s)
    read_offsets = np.r_[
        1.00e-6,
        1.03e-6,
        1.05e-6,
        1.10e-6,
        np.linspace(1.15e-6, 1.45e-6, 7),
        1.50e-6,
        1.55e-6,
        1.58e-6,
        1.60e-6,
    ]
    times = []
    volts = []
    for k in range(cycles):
        start_idx, stop_idx = np.searchsorted(ids, [k, k + 1])
        seg = a[start_idx:stop_idx]
        seg_v = vdut[start_idx:stop_idx]
        t0 = k * 2e-6
        loc = seg[:, 0] - t0
        # 写入区保留采样步长节点与实测峰值点
        wr_mask = loc <= 130e-9
        wr_offsets = write_grid
        if np.any(wr_mask):
            peak_loc = float(loc[wr_mask][int(np.argmax(np.abs(seg_v[wr_mask])))])
            wr_offsets = np.unique(np.r_[write_grid, peak_loc])
        wr_v = np.interp(wr_offsets, loc, seg_v)
        wr_v[0] = 0.0 if wr_offsets[0] < float(loc[0]) else wr_v[0]
        rd_v = np.interp(read_offsets, loc, seg_v)
        offsets = np.r_[
            wr_offsets, 150e-9, 1.00e-6 - 1e-9, read_offsets, 1.62e-6, 2.0e-6
        ]
        # 确保时间严格递增
        v_cyc = np.r_[wr_v, 0.0, 0.0, rd_v, 0.0, 0.0]
        keep = np.r_[True, np.diff(offsets) > 1e-15]
        offsets = offsets[keep]
        v_cyc = v_cyc[keep]
        ts = t0 + offsets
        times.extend(ts if k == 0 else ts[1:])
        volts.extend(v_cyc if k == 0 else v_cyc[1:])
    return np.asarray(times, dtype=float), np.asarray(volts, dtype=float)


def reconstruct_nominal_drive(
    a, width, set_cycles, reset_cycles, set_v=1.2, reset_v=-1.3
):
    """按标称写入梯形扣除实测 Vsense，READ 段采用实测 Vdut（用于 1 ns 欠采样数据）。"""
    cycles = set_cycles + reset_cycles
    w = width * 1e-9
    read_offsets = np.r_[
        1.00e-6,
        1.05e-6,
        np.linspace(1.15e-6, 1.45e-6, 7),
        1.50e-6,
        1.55e-6,
        1.60e-6,
    ]
    offsets = np.r_[
        0.0, 0.1 * w, w, 1.1 * w, 1.00e-6 - 1e-9, read_offsets, 1.62e-6, 2e-6
    ]
    vdut = a[:, 1] - a[:, 2]
    times = []
    volts = []
    for k in range(cycles):
        ts = k * 2e-6 + offsets
        amplitude = set_v if k < set_cycles else reset_v
        v = np.zeros_like(offsets)
        # 写入区标称梯形减去插值实测 Vsense
        wr_force = np.interp(
            offsets[:4], [0.0, 0.1 * w, w, 1.1 * w], [0.0, amplitude, amplitude, 0.0]
        )
        wr_v = wr_force - np.interp(ts[:4], a[:, 0], a[:, 2])
        wr_v[wr_force == 0] = 0.0
        v[:4] = wr_v
        # READ 区直接使用实测 Vdut=Vforce-Vsense
        rd_slice = slice(5, 5 + len(read_offsets))
        v[rd_slice] = np.interp(ts[rd_slice], a[:, 0], vdut)
        times.extend(ts if k == 0 else ts[1:])
        volts.extend(v if k == 0 else v[1:])
    return np.asarray(times, dtype=float), np.asarray(volts, dtype=float)


def prepare(
    width,
    root,
    *,
    input_dir=None,
    write_mode="nominal",
    set_cycles=None,
    reset_cycles=None,
    write_voltages=(1.2, -1.3),
):
    path = _resolve_ltp_csv(width, input_dir)
    a = np.loadtxt(path, delimiter=",")
    if a.shape[1] != 3 or not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError(f"Invalid input: {path}")
    out = root / f"{width}ns"
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        out / "prepared.csv",
        np.column_stack((np.arange(len(a)), a, a[:, 2] / 50, a[:, 1] - a[:, 2])),
        delimiter=",",
        header="source_row,time_s,vforce_v,vsense_v,current_a,dut_voltage_v",
        comments="",
    )
    if set_cycles is not None and reset_cycles is not None:
        cycles = set_cycles + reset_cycles
    else:
        cycles = round(a[-1, 0] / 2e-6)
        set_cycles = cycles // 2
        reset_cycles = cycles - set_cycles
    local = a[:, 0] % 2e-6
    ids = np.floor(a[:, 0] / 2e-6).astype(int)
    mask = (local >= 1.15e-6) & (local <= 1.45e-6)
    read = []
    for k in range(cycles):
        start, stop = np.searchsorted(ids, [k, k + 1])
        window = a[start:stop][mask[start:stop]]
        g = window[:, 2] / 50 / (window[:, 1] - window[:, 2])
        if not len(g):
            raise ValueError(f"Missing READ {k}")
        read.append(
            (
                np.mean(window[:, 2] / 50) / np.mean(window[:, 1] - window[:, 2]),
                np.median(abs(g - np.median(g))),
                len(g),
            )
        )
    np.savetxt(
        out / "reads.csv",
        read,
        delimiter=",",
        header="conductance_s,mad_s,rows",
        comments="",
    )
    dt = np.diff(a[:, 0])
    nominal = np.median(dt)
    g_arr = np.array(read)[:, 0]
    audit = dict(
        source=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        rows=len(a),
        cycles=cycles,
        set_cycles=set_cycles,
        reset_cycles=reset_cycles,
        dt_s=nominal,
        irregular_intervals=np.flatnonzero(abs(dt - nominal) > 0.02 * nominal).tolist(),
        initial_read_available=False,
        read_window_s=[1.15e-6, 1.45e-6],
        conductance_definition="mean(current_a) / mean(dut_voltage_v)",
        write_mode=write_mode,
        write_voltages_v=list(write_voltages),
        rtn_glitch_cycles=_detect_rtn_glitches(g_arr, set_cycles=set_cycles),
        write_reconstruction=(
            "measured Vforce - Vsense (edge-preserving 2 ns nodes)"
            if write_mode == "measured"
            else "nominal source trapezoid minus interpolated measured sense voltage; uncertain especially at 1ns"
        ),
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    if write_mode == "measured":
        times, volts = reconstruct_measured_drive(a, cycles)
    elif set_cycles != reset_cycles or tuple(write_voltages) != (1.2, -1.3):
        times, volts = reconstruct_nominal_drive(
            a, width, set_cycles, reset_cycles, write_voltages[0], write_voltages[1]
        )
    else:
        times, volts = reconstruct_drive(a, width, cycles)
    return out, g_arr, times, volts


def reconstruct_drive(a, width, cycles):
    """复用已确认时序；欠采样写入按标称波形重建。"""
    # 每周期仅保留输入波形节点；READ和WRITE全部保留。
    w = width * 1e-9
    offsets = np.r_[
        0,
        0.1 * w,
        w,
        1.1 * w,
        1e-6,
        1.05e-6,
        np.linspace(1.15e-6, 1.45e-6, 7),
        1.5e-6,
        1.55e-6,
        2e-6,
    ]
    times = []
    volts = []
    for k in range(cycles):
        ts = k * 2e-6 + offsets
        amplitude = 1.2 if k < cycles // 2 else -1.3
        force = np.interp(
            offsets,
            [0, 0.1 * w, w, 1.1 * w, 1e-6, 1.05e-6, 1.5e-6, 1.55e-6, 2e-6],
            [0, amplitude, amplitude, 0, 0, -0.4, -0.4, 0, 0],
        )
        v = force - np.interp(ts, a[:, 0], a[:, 2])
        v[force == 0] = 0
        times.extend(ts if k == 0 else ts[1:])
        volts.extend(v if k == 0 else v[1:])
    return np.array(times), np.array(volts)


def read_trend_residual(pred, observed, groups, trend_scale):
    """趋势窗口之外显式约束首末READ，避免首个窗口中位数掩盖起点误差。"""
    shape = (
        np.array([np.median(pred[group]) for group in groups])
        - np.array([np.median(observed[group]) for group in groups])
    ) / trend_scale
    half = len(groups) // 2
    endpoints = []
    count = len(observed) // 2
    for start, offset in [(0, 0), (half, count)]:
        endpoints.extend(
            [
                shape[start],
                shape[start + half - 1],
                shape[start + half - 1] - shape[start],
            ]
        )
        first = (pred[offset] - observed[offset]) / trend_scale[start]
        last = (pred[offset + count - 1] - observed[offset + count - 1]) / trend_scale[
            start
        ]
        endpoints.extend([first, last, last - first])
        for index in [1, 2, 4, 9, 19]:
            if index < count:
                endpoints.append(
                    (pred[offset + index] - observed[offset + index])
                    / trend_scale[start]
                )
    return np.r_[shape, 3 * np.array(endpoints)]


def decode_ltp(z, reference, state):
    """优化使用nm及室温电导率坐标；初态变化不修改材料几何边界。"""
    par = replace(
        reference,
        generation_ev=z[0],
        release_ev=z[1],
        conductivity_s_m=np.exp(z[2] - reference.conduction_ev / (KB_EV * 300)),
        generation_alpha_m=z[4] * 1e-9,
        recombination_ev=z[5],
    )
    initial = replace(state, x_m=z[3] * 1e-9, w_m=z[6] * 1e-9)
    initial.validate(par)
    return par, initial


def load_initialization(width):
    """独立保存本轮初值；不依赖已删除的历史输出。"""
    path = Path(__file__).resolve().parent / "configs/ltp_ltd_hires.json"
    return json.loads(path.read_text())[str(width)]


def width_seeds(z):
    seeds = [z.copy()]
    for diameter in [0.65, 0.8, 1.0, 1.5, 2.5]:
        seed = z.copy()
        seed[6] = diameter
        seeds.append(seed)
    return seeds


def fit(width, root, max_nfev):
    out, g, t, v = prepare(width, root)
    warm = load_initialization(width)
    p = Parameters(**warm["parameters"])
    state = State(**warm["initial_state"])
    options = TransientOptions(**warm["transient_options"])
    n = len(g) // 2
    # 只比较每阶段20个窗口的READ中位趋势，原始逐脉冲数据仍完整保留。
    groups = [
        part + offset
        for offset in [0, n]
        for part in np.array_split(np.arange(n), min(n, 20))
    ]
    target = np.array([np.median(g[group]) for group in groups])
    trend_scale = np.array(
        [max(np.ptp(target[: len(groups) // 2]), 1e-5)] * (len(groups) // 2)
        + [max(np.ptp(target[len(groups) // 2 :]), 1e-5)] * (len(groups) // 2)
    )
    scale = np.r_[
        np.full(n, max(np.ptp(g[:n]), 1e-5)), np.full(n, max(np.ptp(g[n:]), 1e-5))
    ]

    def predict(z, rtol=1e-3, step=50e-9):
        par, initial = decode_ltp(z, p, state)
        result = simulate_transient(
            t,
            v,
            initial,
            par,
            options,
            rtol=rtol,
            max_step_s=step,
            max_steps=20000000,
        )
        queries = (
            np.arange(len(g))[:, None] * 2e-6
            + np.linspace(1.15e-6, 1.45e-6, 7)[None, :]
        )
        indices = np.searchsorted(t, queries)
        currents = np.array(
            [
                _fixed_temperature_point(
                    v[i], result.states[i], par, result.points[i].temperature_k
                ).current_a
                for i in indices.ravel()
            ]
        ).reshape(indices.shape)
        values = currents.mean(axis=1) / v[indices].mean(axis=1)
        return values, result, par, initial

    z = [
        p.generation_ev,
        p.release_ev,
        np.log(p.conductivity_s_m) + p.conduction_ev / (KB_EV * 300),
        state.x_m * 1e9,
    ]
    low = [1.1, 0.6, np.log(1e5), 0]
    high = [2.2, 1.8, np.log(2.5e6), state.x0_m * 1e9]
    z += [p.generation_alpha_m * 1e9, p.recombination_ev, state.w_m * 1e9]
    low += [0.2, 0.45, INITIAL_WIDTH_BOUNDS_NM[0]]
    high += [1.5, 0.85, INITIAL_WIDTH_BOUNDS_NM[1]]
    z = np.clip(z, low, high)

    def residual(z):
        pred, *_ = predict(z)
        return read_trend_residual(pred, g, groups, trend_scale)

    seeds = width_seeds(z)
    screening = []
    for seed in seeds:
        error = residual(seed)
        score = float(np.sum(0.01 * (np.sqrt(1 + (error / 0.1) ** 2) - 1)))
        screening.append(
            dict(
                initial_width_nm=float(seed[6]),
                coordinates=seed.tolist(),
                full_cost=score,
            )
        )
        print(width, "diameter seed", seed[6], "full cost", score, flush=True)
    (out / "seed_screen.json").write_text(json.dumps(screening, indent=2))
    seed = seeds[int(np.argmin([s["full_cost"] for s in screening]))]
    opt = least_squares(
        residual,
        seed,
        bounds=(low, high),
        loss="soft_l1",
        f_scale=0.1,
        ftol=0.03,
        xtol=1e-4,
        x_scale="jac",
        max_nfev=max_nfev,
        diff_step=0.001,
    )
    print(width, "cost", opt.cost, "nfev", opt.nfev, flush=True)
    pred, result, par, initial = predict(opt.x)
    refined, *_ = predict(opt.x, 3e-4, 25e-9)
    numerical_checks = [
        dict(
            rtol=3e-4,
            max_step_s=25e-9,
            pass_check=bool(np.all(abs(pred - refined) <= 2e-6 + 0.02 * abs(refined))),
            max_difference_us=float(np.max(abs(pred - refined)) * 1e6),
        )
    ]
    if not numerical_checks[0]["pass_check"]:
        previous = refined
        for tolerance, step in [(1e-4, 12.5e-9), (3e-5, 6.25e-9)]:
            tighter, *_ = predict(opt.x, tolerance, step)
            numerical_checks.append(
                dict(
                    rtol=tolerance,
                    max_step_s=step,
                    pass_check=bool(
                        np.all(abs(previous - tighter) <= 2e-6 + 0.02 * abs(tighter))
                    ),
                    max_difference_us=float(np.max(abs(previous - tighter)) * 1e6),
                )
            )
            previous = tighter
    trends = {}
    for phase, section, sign in [
        ("set", slice(0, n), 1),
        ("reset", slice(n, None), -1),
    ]:
        observed, modeled = g[section], pred[section]
        size = max(1, len(observed) // 10)
        delta = float(np.median(modeled[-size:]) - np.median(modeled[:size]))
        measured_delta = float(np.median(observed[-size:]) - np.median(observed[:size]))
        ratio = delta / measured_delta if measured_delta else None
        trends[phase] = dict(
            measured_change_s=measured_delta,
            predicted_change_s=delta,
            change_ratio=ratio,
            largest_step_fraction=float(
                np.max(abs(np.diff(modeled))) / max(np.ptp(modeled), 1e-12)
            ),
            jump_then_plateau=bool(
                (
                    np.max(abs(np.diff(modeled))) > 0.25 * max(np.ptp(modeled), 1e-12)
                    and np.ptp(modeled[-max(2, len(modeled) // 4) :])
                    < 0.05 * max(np.ptp(modeled), 1e-12)
                )
                or (
                    abs(modeled[max(1, len(modeled) // 5)] - modeled[0])
                    > 0.8 * max(np.ptp(modeled), 1e-12)
                    and np.ptp(modeled[len(modeled) // 2 :])
                    < 0.05 * max(np.ptp(modeled), 1e-12)
                )
            ),
            trend_pass=bool(
                sign * delta > 0 and ratio is not None and 0.5 <= ratio <= 2
            ),
        )
    report = dict(
        fit_initial_width=True,
        initial_width_bounds_nm=[low[6], high[6]],
        warm_source="configs/ltp_ltd_hires.json",
        warm_origin=warm["warm_origin"],
        first_read_predicted_us=float(pred[0] * 1e6),
        first_read_measured_us=float(g[0] * 1e6),
        first_write_x_nm=result.states[
            np.argmin(abs(np.asarray(result.time_s) - width * 1.1e-9))
        ].x_m
        * 1e9,
        read_trends=trends,
        objective="mean READ current / mean READ voltage, 1.15–1.45 us; trend bins plus endpoints and update range; no WRITE current residual",
        parameter_names=[
            "generation_ev",
            "release_ev",
            "log_sigma300",
            "initial_gap_nm",
            "generation_alpha_nm",
            "recombination_ev",
            "initial_width_nm",
        ],
        numerical_checks=numerical_checks,
        final_width_nm=result.states[-1].w_m * 1e9,
        first_read_bias_us=float((pred[0] - g[0]) * 1e6),
        optimizer_status=int(opt.status),
        optimizer_cost=float(opt.cost),
        success=bool(opt.success),
        bound_hits=[
            i
            for i, (value, lo, hi) in enumerate(zip(opt.x, low, high, strict=True))
            if min(value - lo, hi - value) < 0.01 * (hi - lo)
        ],
        qualitative_target_pass=bool(
            all(value["trend_pass"] for value in trends.values())
        ),
        message=opt.message,
        nfev=opt.nfev,
        normalized_rmse=float(np.sqrt(np.mean(((pred - g) / scale) ** 2))),
        convergence_pass=bool(
            np.all(abs(pred - refined) <= 2e-6 + 0.02 * abs(refined))
        ),
        parameters=par.__dict__,
        initial_state=initial.__dict__,
        warning="conditional trend fit; reconstructed write waveform; geometry and temperature not independently measured",
    )
    config = dict(
        width_ns=width,
        max_nfev=max_nfev,
        fit_initial_width=True,
        initialization=warm,
        warm_source="configs/ltp_ltd_hires.json",
        warm_coordinates=z.tolist(),
        selected_seed=seed.tolist(),
        final_coordinates=opt.x.tolist(),
        lower_bounds=low,
        upper_bounds=high,
        transient_options=options.__dict__,
        rtol=1e-3,
        max_step_s=50e-9,
        max_steps=20000000,
        read_window_s=[1.15e-6, 1.45e-6],
        read_samples=7,
        trend_bins_per_phase=min(n, 20),
        optimizer=dict(
            loss="soft_l1",
            f_scale=0.1,
            ftol=0.03,
            xtol=1e-4,
            gtol=1e-8,
            x_scale="jac",
            diff_step=0.001,
        ),
    )
    (out / "fit_config.json").write_text(json.dumps(config, indent=2))
    (out / "parameters.json").write_text(json.dumps(par.__dict__, indent=2))
    (out / "initial_state.json").write_text(json.dumps(initial.__dict__, indent=2))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    np.savetxt(
        out / "prediction.csv",
        np.column_stack((np.arange(1, len(g) + 1), g, pred)),
        delimiter=",",
        header="cumulative_pulse,measured_s,predicted_s",
        comments="",
    )
    with (out / "trajectory.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "x_m", "w_m", "x0_m", "temperature_k"])
        writer.writerows(
            (time, s.x_m, s.w_m, s.x0_m, o.temperature_k)
            for time, s, o in zip(t, result.states, result.points, strict=True)
        )
    plt.figure()
    plt.plot(np.arange(1, len(g) + 1), g * 1e6, label="measured")
    plt.plot(np.arange(1, len(g) + 1), pred * 1e6, label="model")
    plt.legend()
    plt.xlabel("Cumulative pulse")
    plt.ylabel("READ G (uS)")
    plt.savefig(out / "fit.png")
    plt.close()
    indices = np.searchsorted(t, np.arange(len(g)) * 2e-6 + 1.3e-6)
    fig, axes = plt.subplots(3, 1, sharex=True)
    for axis, values, label in zip(
        axes,
        [
            [result.states[i].x_m * 1e9 for i in indices],
            [result.states[i].w_m * 1e9 for i in indices],
            [result.points[i].temperature_k for i in indices],
        ],
        ["Gap x (nm)", "Diameter w (nm)", "Model sampled READ T (K)"],
        strict=True,
    ):
        axis.plot(np.arange(1, len(g) + 1), values)
        axis.set_ylabel(label)
    axes[-1].set_xlabel("Cumulative pulse")
    fig.tight_layout()
    fig.savefig(out / "states.png")
    plt.close(fig)
    print(width, report["normalized_rmse"], report["convergence_pass"], flush=True)


def load_ltp_config(path):
    """加载并校验统一的 LTP/LTD 固定配置文件。"""
    config = json.loads(Path(path).read_text())
    names = config["coordinate_names"]
    if names != UNIFIED_COORDINATE_NAMES:
        raise ValueError("LTP 统一配置坐标名称与模型不匹配")
    by_width = {}
    for entry in config["fits"]:
        low = np.asarray(entry["lower"], dtype=float)
        high = np.asarray(entry["upper"], dtype=float)
        init = np.asarray(entry["initial_coordinates"], dtype=float)
        if not (len(names) == len(low) == len(high) == len(init)):
            raise ValueError(f"{entry['width_ns']} ns: 坐标与边界长度不一致")
        if not (
            np.all(np.isfinite(low))
            and np.all(np.isfinite(high))
            and np.all(np.isfinite(init))
        ):
            raise ValueError(f"{entry['width_ns']} ns: 坐标或边界含非有限值")
        if np.any(low >= high) or np.any(init < low) or np.any(init > high):
            raise ValueError(f"{entry['width_ns']} ns: 初值越界或上下界非法")
        by_width[int(entry["width_ns"])] = entry
    return config, by_width


def decode_ltp_unified(z, reference, state):
    """将 14 维 variable-cap 统一坐标解码为器件参数与初态。"""
    sigma_300 = 5e5 * float(np.exp(z[0]))
    conductivity_s_m = sigma_300 * float(
        np.exp(-reference.conduction_ev / (KB_EV * reference.ambient_k))
    )
    par = replace(
        reference,
        conductivity_s_m=conductivity_s_m,
        hopping_density_a_m2=1e13 * float(np.exp(z[1])),
        hopping_voltage_v=float(z[2]),
        filament_max_m=float(z[5]) * 1e-9,
        generation_ev=float(z[6]),
        generation_alpha_m=float(z[7]) * 1e-9,
        radial_shell_m=float(z[8]) * 1e-9,
        radial_field_scale=float(z[9]),
        release_ev=float(z[10]),
        release_gamma=float(z[11]),
        recombination_ev=float(z[12]),
        thermal_k_w=1e5 * float(np.exp(z[13])),
    )
    gap_m = float(z[3]) * 1e-9
    initial = replace(
        state,
        x_m=gap_m,
        w_m=float(z[4]) * 1e-9,
        x0_m=max(state.x0_m, gap_m),
    )
    initial.validate(par)
    return par, initial


def extract_pulse_physics(t, v, result, par, cycles):
    """提取逐脉冲 READ 电导及物理量 x, x0, w, w0, T_read, T_peak, T_end。"""
    queries = (
        np.arange(cycles)[:, None] * 2e-6 + np.linspace(1.15e-6, 1.45e-6, 7)[None, :]
    )
    indices = np.searchsorted(t, queries)
    currents = np.array([op.current_a for op in result.points])
    g = currents[indices].mean(axis=1) / v[indices].mean(axis=1)
    mid = indices[:, 3]
    starts = np.searchsorted(t, np.arange(cycles) * 2e-6 - 1e-12)
    ends = np.searchsorted(t, (np.arange(cycles) + 1) * 2e-6 - 1e-12)
    read_starts = indices[:, 0]
    read_ends = indices[:, -1]

    rows = np.empty((cycles, 8), dtype=float)
    read_drift_nm = np.empty(cycles, dtype=float)
    w0_nm = par.filament_max_m * 1e9
    for k in range(cycles):
        m = int(mid[k])
        a_idx, b_idx = int(starts[k]), int(ends[k])
        end_idx = min(b_idx, len(result.points) - 1)
        peak_t = float(max(result.interval_peak_temperature_k[a_idx:b_idx]))
        rows[k] = [
            g[k],
            result.states[m].x_m * 1e9,
            result.states[m].x0_m * 1e9,
            result.states[m].w_m * 1e9,
            w0_nm,
            result.points[m].temperature_k,
            peak_t,
            result.points[end_idx].temperature_k,
        ]
        read_drift_nm[k] = (
            abs(
                result.states[int(read_ends[k])].x_m
                - result.states[int(read_starts[k])].x_m
            )
            * 1e9
        )
    return rows, read_drift_nm


def read_curve_residual(
    pred, observed, set_cycles, read_drift_nm=None, clean_mask=None
):
    """逐脉冲全量 READ 残差 + 分段趋势 + 稳健端态/四分位锚定 + 负向读扰动护栏。"""
    n_set = set_cycles
    n_reset = len(observed) - set_cycles
    phases = ((slice(0, n_set), n_set), (slice(n_set, len(observed)), n_reset))
    blocks = []
    for sl, count in phases:
        obs_p = observed[sl]
        pred_p = pred[sl]
        if clean_mask is not None:
            cm = np.asarray(clean_mask[sl], dtype=bool)
            obs_c = obs_p[cm]
            pred_c = pred_p[cm]
        else:
            cm = np.ones(count, dtype=bool)
            obs_c = obs_p
            pred_c = pred_p
        # 稳健动态范围，防止单个 RTN 离群点扭曲尺度
        if len(obs_c) >= 20:
            span = float(np.percentile(obs_c, 98) - np.percentile(obs_c, 2))
        else:
            span = float(np.ptp(obs_c))
        scale = max(span, 1e-5)
        # 1. 清洁逐脉冲归一化残差
        blocks.append((pred_c - obs_c) / (scale * np.sqrt(len(obs_c))))
        # 2. 分段中位趋势残差
        n_bins = min(count, 20 if count >= 40 else 4)
        bins = np.array_split(np.arange(count), n_bins)
        bin_vals = []
        for b in bins:
            b_clean = b[cm[b]]
            use = b_clean if len(b_clean) else b
            bin_vals.append(
                (float(np.median(pred_p[use])) - float(np.median(obs_p[use]))) / scale
            )
        blocks.append(2.5 * np.asarray(bin_vals) / np.sqrt(n_bins))
        # 3. 稳健起止端态、四分位弯曲度与早期斜率锚点
        anchors = []
        if count >= 20:
            first_use = np.flatnonzero(cm[:11])
            first_use = first_use if len(first_use) else np.arange(min(5, count))
            last_use = count - 11 + np.flatnonzero(cm[count - 11 :])
            last_use = (
                last_use if len(last_use) else np.arange(max(0, count - 5), count)
            )
            first_obs = float(np.median(obs_p[first_use]))
            first_pred = float(np.median(pred_p[first_use]))
            last_obs = float(np.median(obs_p[last_use]))
            last_pred = float(np.median(pred_p[last_use]))
            anchors.extend(
                [
                    (first_pred - first_obs) / scale,
                    (last_pred - last_obs) / scale,
                    ((last_pred - first_pred) - (last_obs - first_obs)) / scale,
                ]
            )
            # 四分位与末段锚点直接约束非线性弯曲度与末段翘尾
            for frac in (0.15, 0.25, 0.5, 0.75, 0.90, 0.97):
                c_idx = round(frac * (count - 1))
                lo, hi = max(0, c_idx - 5), min(count, c_idx + 6)
                local_idx = np.arange(lo, hi)
                local_clean = local_idx[cm[local_idx]]
                use = local_clean if len(local_clean) else local_idx
                anchors.append(
                    (float(np.median(pred_p[use])) - float(np.median(obs_p[use])))
                    / scale
                )
        else:
            anchors.extend(
                [
                    (pred_p[0] - obs_p[0]) / scale,
                    (pred_p[-1] - obs_p[-1]) / scale,
                    ((pred_p[-1] - pred_p[0]) - (obs_p[-1] - obs_p[0])) / scale,
                ]
            )
            for idx in (1, 2, 4):
                if idx < count:
                    anchors.append((pred_p[idx] - obs_p[idx]) / scale)
        blocks.append(3.0 * np.asarray(anchors) / np.sqrt(len(anchors)))
    if read_drift_nm is not None:
        blocks.append(np.array([10.0 * float(np.max(read_drift_nm)) / 0.05]))
    return np.concatenate(blocks)


def _write_current_cross_check(raw_path, t, result, cycles):
    """对高分辨实测写入电流做独立交叉诊断（不参与拟合残差）。"""
    a = np.loadtxt(raw_path, delimiter=",")
    ids = np.floor(a[:, 0] / 2e-6).astype(int)
    sim_i = np.array([op.current_a for op in result.points])
    rows = []
    for k in range(cycles):
        s, e = np.searchsorted(ids, [k, k + 1])
        seg = a[s:e]
        t0 = k * 2e-6
        wr = seg[(seg[:, 0] - t0 >= 10e-9) & (seg[:, 0] - t0 <= 90e-9)]
        meas_mean = float(np.mean(wr[:, 2] / 50.0))
        meas_peak = float(wr[int(np.argmax(np.abs(wr[:, 2]))), 2] / 50.0)
        sim_mask = (t >= t0 + 10e-9) & (t <= t0 + 90e-9)
        pred_mean = float(np.mean(sim_i[sim_mask]))
        pred_peak = float(sim_i[sim_mask][int(np.argmax(np.abs(sim_i[sim_mask])))])
        rows.append(
            dict(
                pulse=k + 1,
                measured_mean_ua=meas_mean * 1e6,
                predicted_mean_ua=pred_mean * 1e6,
                measured_peak_ua=meas_peak * 1e6,
                predicted_peak_ua=pred_peak * 1e6,
            )
        )
    rel_means = [
        (r["predicted_mean_ua"] - r["measured_mean_ua"])
        / max(abs(r["measured_mean_ua"]), 1.0)
        for r in rows
    ]
    return dict(
        note="independent diagnostic only; WRITE current not included in fit objective",
        mean_abs_relative_error=float(np.mean(np.abs(rel_means))),
        per_pulse=rows,
    )


def fit_joint_entry(entry, root, input_dir, max_nfev_override=None):
    """按固定统一配置执行单组 LTP/LTD 的 14 维 variable-cap 逐脉冲 READ 校准。"""
    width = int(entry["width_ns"])
    set_cycles = int(entry["set_cycles"])
    reset_cycles = int(entry["reset_cycles"])
    write_mode = entry.get("write_mode", "nominal")
    write_voltages = tuple(entry.get("write_voltages_v", [1.2, -1.3]))
    out, g, t, v = prepare(
        width,
        root,
        input_dir=input_dir,
        write_mode=write_mode,
        set_cycles=set_cycles,
        reset_cycles=reset_cycles,
        write_voltages=write_voltages,
    )
    cycles = set_cycles + reset_cycles
    assert len(g) == cycles
    ref = Parameters(**entry["reference_parameters"])
    base_state = State(**entry["base_state"])
    options = TransientOptions(**entry["transient_options"])
    rtol = float(entry.get("rtol", 1e-3))
    atol_m = float(entry.get("atol_m", 1e-13))
    max_step_s = float(entry.get("max_step_s", 50e-9))
    max_nfev = int(
        max_nfev_override if max_nfev_override is not None else entry["max_nfev"]
    )
    low = np.asarray(entry["lower"], dtype=float)
    high = np.asarray(entry["upper"], dtype=float)
    seed = np.asarray(entry["initial_coordinates"], dtype=float)
    glitch_thresh = float(entry.get("rtn_glitch_threshold_s", 50e-6))
    glitches = set(
        _detect_rtn_glitches(g, threshold_s=glitch_thresh, set_cycles=set_cycles)
    )
    clean_mask = np.array([k not in glitches for k in range(cycles)], dtype=bool)
    fit_clean_mask = clean_mask if entry.get("exclude_rtn_glitches", False) else None
    loss_name = entry.get("loss", "soft_l1")
    f_scale = float(entry.get("f_scale", 0.05))

    def simulate_z(z, rtol_v=rtol, atol_v=atol_m, step_v=max_step_s):
        par, initial = decode_ltp_unified(z, ref, base_state)
        result = simulate_transient(
            t,
            v,
            initial,
            par,
            options,
            rtol=rtol_v,
            atol_m=atol_v,
            max_step_s=step_v,
            max_steps=20000000,
        )
        physics, drift = extract_pulse_physics(t, v, result, par, cycles)
        return physics, drift, result, par, initial

    def residual(z):
        physics, drift, *_ = simulate_z(z)
        return read_curve_residual(
            physics[:, 0], g, set_cycles, drift, clean_mask=fit_clean_mask
        )

    def jacobian(z):
        base = residual(z)
        cols = []
        for i, step in enumerate(0.002 * (high - low)):
            if z[i] + step > high[i]:
                step = -step
            shifted = z.copy()
            shifted[i] += step
            cols.append((residual(shifted) - base) / step)
        return np.column_stack(cols)

    opt = least_squares(
        residual,
        seed,
        bounds=(low, high),
        jac=jacobian,
        loss=loss_name,
        f_scale=f_scale,
        ftol=1e-4,
        xtol=1e-4,
        x_scale="jac",
        max_nfev=max_nfev,
    )
    print(
        f"LTP {width}ns done: cost={opt.cost:.5f} nfev={opt.nfev} status={opt.status}",
        flush=True,
    )
    physics, drift, result, par, initial = simulate_z(opt.x)
    # 多级固定参数数值收敛检验（同时检验 G, x, x0, w, T_read, T_peak）
    numerical_checks = []
    prev_phys = physics
    tol_abs = np.array([2e-6, 1e-3, 1e-3, 1e-3, 1e-3, 0.1, 0.1, 0.1])
    tol_rel = np.array([0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
    for level in range(1, 4):
        scale_f = 2**level
        fine_phys, fine_drift, fine_res, _, _ = simulate_z(
            opt.x, rtol / scale_f, atol_m / scale_f, max_step_s / scale_f
        )
        diff = np.abs(prev_phys - fine_phys)
        allowed = tol_abs + tol_rel * np.abs(fine_phys)
        ratios = diff / allowed
        passed = bool(np.all(ratios <= 1.0))
        numerical_checks.append(
            dict(
                level=level,
                rtol=rtol / scale_f,
                atol_m=atol_m / scale_f,
                max_step_s=max_step_s / scale_f,
                pass_check=passed,
                max_g_diff_us=float(np.max(diff[:, 0]) * 1e6),
                max_x_diff_nm=float(np.max(diff[:, 1])),
                max_w_diff_nm=float(np.max(diff[:, 3])),
                max_t_read_diff_k=float(np.max(diff[:, 5])),
                max_t_peak_diff_k=float(np.max(diff[:, 6])),
                max_tolerance_ratio=float(np.max(ratios)),
            )
        )
        prev_phys = fine_phys
        if passed:
            break
        physics, drift, result = fine_phys, fine_drift, fine_res

    pred = physics[:, 0]
    set_span = max(float(np.ptp(g[:set_cycles][clean_mask[:set_cycles]])), 1e-5)
    rst_span = max(float(np.ptp(g[set_cycles:][clean_mask[set_cycles:]])), 1e-5)
    scale = np.r_[np.full(set_cycles, set_span), np.full(reset_cycles, rst_span)]
    rel_err = (pred - g) / np.maximum(np.abs(g), 1e-9)

    def _mid_bow(arr, mask):
        vals = arr[mask] if np.any(mask) else arr
        k = min(11, max(1, len(vals) // 10))
        v0, v1 = float(np.median(vals[:k])), float(np.median(vals[-k:]))
        mid = len(vals) // 2
        w = max(1, len(vals) // 20)
        vm = float(np.median(vals[max(0, mid - w) : min(len(vals), mid + w + 1)]))
        span = max(abs(v1 - v0), 1e-9)
        return float((vm - 0.5 * (v0 + v1)) / span)

    nonlinearity = dict(
        ltp_measured_mid_bow=_mid_bow(g[:set_cycles], clean_mask[:set_cycles]),
        ltp_predicted_mid_bow=_mid_bow(pred[:set_cycles], clean_mask[:set_cycles]),
        ltd_measured_mid_bow=_mid_bow(g[set_cycles:], clean_mask[set_cycles:]),
        ltd_predicted_mid_bow=_mid_bow(pred[set_cycles:], clean_mask[set_cycles:]),
    )

    trends = {}
    for phase, sl, sign in (
        ("set", slice(0, set_cycles), 1),
        ("reset", slice(set_cycles, cycles), -1),
    ):
        obs_p, mod_p = g[sl], pred[sl]
        size = max(1, len(obs_p) // 10)
        delta = float(np.median(mod_p[-size:]) - np.median(mod_p[:size]))
        measured_delta = float(np.median(obs_p[-size:]) - np.median(obs_p[:size]))
        ratio = delta / measured_delta if measured_delta else None
        trends[phase] = dict(
            measured_change_s=measured_delta,
            predicted_change_s=delta,
            change_ratio=ratio,
            largest_step_fraction=float(
                np.max(abs(np.diff(mod_p))) / max(np.ptp(mod_p), 1e-12)
            ),
            jump_then_plateau=bool(
                (
                    np.max(abs(np.diff(mod_p))) > 0.25 * max(np.ptp(mod_p), 1e-12)
                    and np.ptp(mod_p[-max(2, len(mod_p) // 4) :])
                    < 0.05 * max(np.ptp(mod_p), 1e-12)
                )
                or (
                    abs(mod_p[max(1, len(mod_p) // 5)] - mod_p[0])
                    > 0.8 * max(np.ptp(mod_p), 1e-12)
                    and np.ptp(mod_p[len(mod_p) // 2 :])
                    < 0.05 * max(np.ptp(mod_p), 1e-12)
                )
            ),
            trend_pass=bool(
                sign * delta > 0 and ratio is not None and 0.5 <= ratio <= 2.0
            ),
        )

    write_diag = None
    if write_mode == "measured":
        write_diag = _write_current_cross_check(
            _resolve_ltp_csv(width, input_dir), t, result, cycles
        )

    physics_summary = dict(
        w0_nm=float(par.filament_max_m * 1e9),
        initial_x_nm=float(initial.x_m * 1e9),
        initial_x0_nm=float(initial.x0_m * 1e9),
        initial_w_nm=float(initial.w_m * 1e9),
        set_end_x_nm=float(physics[set_cycles - 1, 1]),
        set_end_x0_nm=float(physics[set_cycles - 1, 2]),
        set_end_w_nm=float(physics[set_cycles - 1, 3]),
        final_x_nm=float(physics[-1, 1]),
        final_x0_nm=float(physics[-1, 2]),
        final_w_nm=float(physics[-1, 3]),
        max_temp_peak_k=float(np.max(physics[:, 6])),
        set_max_temp_peak_k=float(np.max(physics[:set_cycles, 6])),
        reset_max_temp_peak_k=float(np.max(physics[set_cycles:, 6])),
        max_temp_read_k=float(np.max(physics[:, 5])),
        max_temp_end_k=float(np.max(physics[:, 7])),
        max_read_gap_drift_nm=float(np.max(drift)),
    )

    report = dict(
        width_ns=width,
        mode="unified_variable_cap",
        set_cycles=set_cycles,
        reset_cycles=reset_cycles,
        write_mode=write_mode,
        write_voltages_v=list(write_voltages),
        parameter_names=UNIFIED_COORDINATE_NAMES,
        initial_coordinates=seed.tolist(),
        final_coordinates=opt.x.tolist(),
        lower=low.tolist(),
        upper=high.tolist(),
        first_read_predicted_us=float(pred[0] * 1e6),
        first_read_measured_us=float(g[0] * 1e6),
        first_read_bias_us=float((pred[0] - g[0]) * 1e6),
        normalized_rmse=float(np.sqrt(np.mean(((pred - g) / scale) ** 2))),
        clean_normalized_rmse=float(
            np.sqrt(
                np.mean(((pred[clean_mask] - g[clean_mask]) / scale[clean_mask]) ** 2)
            )
        ),
        median_abs_relative_error=float(np.median(np.abs(rel_err))),
        clean_mean_abs_relative_error=float(np.mean(np.abs(rel_err[clean_mask]))),
        rtn_glitch_count=len(glitches),
        exclude_rtn_glitches=bool(entry.get("exclude_rtn_glitches", False)),
        loss=loss_name,
        nonlinearity=nonlinearity,
        read_trends=trends,
        qualitative_target_pass=bool(
            all(value["trend_pass"] for value in trends.values())
        ),
        physics_summary=physics_summary,
        final_width_nm=float(physics[-1, 3]),
        numerical_checks=numerical_checks,
        convergence_pass=bool(numerical_checks[-1]["pass_check"]),
        optimizer_status=int(opt.status),
        optimizer_cost=float(opt.cost),
        success=bool(opt.success),
        message=opt.message,
        nfev=int(opt.nfev),
        bound_hits=[
            i
            for i, (value, lo, hi) in enumerate(zip(opt.x, low, high, strict=True))
            if min(value - lo, hi - value) <= 0.01 * (hi - lo)
        ],
        parameters=par.__dict__,
        initial_state=initial.__dict__,
        transient_options=options.__dict__,
        write_current_cross_check=write_diag,
    )
    (out / "fit_config.json").write_text(json.dumps(entry, indent=2) + "\n")
    (out / "parameters.json").write_text(json.dumps(par.__dict__, indent=2) + "\n")
    (out / "initial_state.json").write_text(
        json.dumps(initial.__dict__, indent=2) + "\n"
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    with (out / "prediction.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "pulse",
                "phase",
                "measured_g_s",
                "predicted_g_s",
                "rel_error",
                "x_nm",
                "x0_nm",
                "w_nm",
                "w0_nm",
                "temp_read_k",
                "temp_peak_k",
                "temp_end_k",
            ]
        )
        for k in range(cycles):
            phase_label = "SET" if k < set_cycles else "RESET"
            writer.writerow(
                [
                    k + 1,
                    phase_label,
                    float(g[k]),
                    float(physics[k, 0]),
                    float(rel_err[k]),
                    *[float(physics[k, j]) for j in range(1, 8)],
                ]
            )
    with (out / "trajectory.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["time_s", "voltage_v", "current_a", "x_m", "w_m", "x0_m", "temperature_k"]
        )
        writer.writerows(
            (time_v, volt_v, op.current_a, s.x_m, s.w_m, s.x0_m, op.temperature_k)
            for time_v, volt_v, s, op in zip(
                t, v, result.states, result.points, strict=True
            )
        )

    pulses = np.arange(1, cycles + 1)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7, 5.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    ax1.plot(pulses, g * 1e6, "o-" if cycles <= 50 else "-", ms=3, label="Measured")
    ax1.plot(pulses, pred * 1e6, "s--" if cycles <= 50 else "-", ms=3, label="Model")
    ax1.axvline(set_cycles + 0.5, color="gray", ls=":", lw=1)
    ax1.set_ylabel("READ G (µS)")
    ax1.set_title(f"{width} ns LTP/LTD READ Fit")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(pulses, rel_err * 100, "-" if cycles > 50 else "o-", ms=3)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.axvline(set_cycles + 0.5, color="gray", ls=":", lw=1)
    ax2.set_xlabel("Cumulative pulse P")
    ax2.set_ylabel("Rel. error (%)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fit.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(4, 1, figsize=(7.5, 9.5), sharex=True)
    axes[0].plot(pulses, physics[:, 1], label="Gap x (nm)")
    axes[0].plot(pulses, physics[:, 2], "--", label="History x0 (nm)")
    axes[0].set_ylabel("Gap (nm)")
    axes[0].legend()
    axes[1].plot(pulses, physics[:, 3], label="Filament w (nm)")
    axes[1].axhline(
        par.filament_max_m * 1e9,
        color="C3",
        ls="--",
        label=f"Cap w0 = {par.filament_max_m * 1e9:.2f} nm",
    )
    axes[1].set_ylabel("Diameter (nm)")
    axes[1].legend()
    axes[2].plot(pulses, g * 1e6, alpha=0.6, label="Measured G")
    axes[2].plot(pulses, pred * 1e6, label="Model G")
    axes[2].set_ylabel("READ G (µS)")
    axes[2].legend()
    axes[3].plot(pulses, physics[:, 6], label="WRITE Peak T (K)")
    axes[3].plot(pulses, physics[:, 5], label="READ T (K)")
    axes[3].plot(pulses, physics[:, 7], ":", label="Cycle-end T (K)")
    axes[3].set_ylabel("T (K)")
    axes[3].set_xlabel("Cumulative pulse P")
    axes[3].legend()
    for ax in axes:
        ax.axvline(set_cycles + 0.5, color="gray", ls=":", lw=1)
        ax.grid(alpha=0.3)
    axes[0].set_title(f"{width} ns Physical States (x, x0, w, w0, T)")
    fig.tight_layout()
    fig.savefig(out / "states.png", dpi=150)
    plt.close(fig)
    print(
        f"LTP {width}ns summary: clean_nRMSE={report['clean_normalized_rmse']:.2%}, "
        f"med_rel={report['median_abs_relative_error']:.2%}, conv={report['convergence_pass']}",
        flush=True,
    )
    return report


def summarize_unified(root, widths):
    reports = {}
    lines = [
        "# HiRes LTP/LTD 统一配置（`variable-cap`）逐脉冲 READ 拟合与物理量汇总",
        "",
        "| ns | 周期 (SET+RESET) | 清洁归一化 RMSE | 中位绝对相对误差 | 数值收敛 | $w_0$ (nm) | $x$ (初→峰→末 nm) | $x_0$ (初→末 nm) | $w$ (初→峰→末 nm) | 最高峰温 $T_{\\text{peak}}$ (K) | 最高读温 $T_{\\text{READ}}$ (K) | 触边参数 |",
        "|---:|---|---:|---:|---|---:|---|---|---|---:|---:|---|",
    ]
    fig, axes = plt.subplots(
        1, len(widths), figsize=(5.5 * len(widths), 4.2), squeeze=False
    )
    for width, axis in zip(widths, axes[0], strict=True):
        out = root / f"{width}ns"
        report = json.loads((out / "report.json").read_text())
        reports[str(width)] = report
        ps = report["physics_summary"]
        hits = [report["parameter_names"][i] for i in report["bound_hits"]]
        lines.append(
            f"| {width} | {report['set_cycles']}+{report['reset_cycles']} | "
            f"{report['clean_normalized_rmse']:.2%} | "
            f"{report['median_abs_relative_error']:.2%} | "
            f"{'是' if report['convergence_pass'] else '否'} | "
            f"{ps['w0_nm']:.2f} | "
            f"{ps['initial_x_nm']:.3f}→{ps['set_end_x_nm']:.3f}→{ps['final_x_nm']:.3f} | "
            f"{ps['initial_x0_nm']:.3f}→{ps['final_x0_nm']:.3f} | "
            f"{ps['initial_w_nm']:.2f}→{ps['set_end_w_nm']:.2f}→{ps['final_w_nm']:.2f} | "
            f"{ps['max_temp_peak_k']:.1f} | {ps['max_temp_read_k']:.1f} | "
            f"{', '.join(hits) or '无'} |"
        )
        data = np.genfromtxt(out / "prediction.csv", delimiter=",", names=True)
        axis.plot(data["pulse"], data["measured_g_s"] * 1e6, label="Measured")
        axis.plot(data["pulse"], data["predicted_g_s"] * 1e6, label="Model")
        axis.set(title=f"{width} ns", xlabel="Cumulative pulse P", ylabel="READ G (µS)")
        axis.legend()
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=150)
    plt.close(fig)
    (root / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    (root / "summary.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/ltp_ltd_hires"))
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--joint-config", type=Path, default=None)
    parser.add_argument("--max-nfev", type=int, default=20)
    parser.add_argument("--width", type=int, choices=[100, 1])
    parser.add_argument(
        "--unified", action="store_true", help="统一策略（默认；保留原命令兼容）"
    )
    args = parser.parse_args(argv)
    if args.joint_config is not None:
        if not args.output.resolve().is_relative_to(
            (Path(__file__).resolve().parent / "tmp").resolve()
        ):
            raise ValueError("joint-config 候选输出必须位于仓库 tmp/")
        _, by_width = load_ltp_config(args.joint_config)
        widths = [args.width] if args.width else list(by_width)
        for width in widths:
            fit_joint_entry(
                by_width[width],
                args.output,
                args.input,
                max_nfev_override=args.max_nfev if args.max_nfev != 20 else None,
            )
        summarize_unified(args.output, widths)
        return
    for width in [args.width] if args.width else [100, 1]:
        fit(width, args.output, min(args.max_nfev, 20))
    summarize(args.output, [args.width] if args.width else [100, 1])


def summarize(root, widths):
    reports = {}
    lines = [
        "# HiRes LTP/LTD 统一策略条件校准",
        "",
        "READ：1.15–1.45 μs 平均电流/平均器件电压；每组独立参数，连续 SET→RESET。",
        "初始有效直径边界 0.5–2.5 nm，最终扩径上限 5 nm。",
        "",
        "| ns | 归一化 RMSE | 首 READ 偏差 μS | 初始/最终直径 nm | SET/LTD 趋势 | 触边参数（1%范围内） | 数值对照 | 突变后平台 SET/LTD |",
        "|---|---|---|---|---|---|---|---|",
    ]
    fig, axes = plt.subplots(
        1, len(widths), figsize=(5 * len(widths), 4), squeeze=False
    )
    for width, axis in zip(widths, axes[0], strict=True):
        out = root / f"{width}ns"
        reports[str(width)] = json.loads((out / "report.json").read_text())
        report = reports[str(width)]
        trends = report["read_trends"]
        hits = [report["parameter_names"][i] for i in report["bound_hits"]]
        lines.append(
            f"| {width} | {report['normalized_rmse']:.2%} | "
            f"{report['first_read_bias_us']:+.2f} | "
            f"{report['initial_state']['w_m'] * 1e9:.3f}/{report['final_width_nm']:.3f} | "
            f"{trends['set']['trend_pass']}/{trends['reset']['trend_pass']} | "
            f"{', '.join(hits) or '无'} | {report['convergence_pass']} | "
            f"{trends['set']['jump_then_plateau']}/{trends['reset']['jump_then_plateau']} |"
        )
        values = np.loadtxt(out / "prediction.csv", delimiter=",", skiprows=1)
        axis.plot(values[:, 0], values[:, 1] * 1e6, label="measured")
        axis.plot(values[:, 0], values[:, 2] * 1e6, label="model")
        axis.set(title=f"{width} ns", xlabel="Cumulative pulse", ylabel="READ G (uS)")
        axis.legend()
    fig.tight_layout()
    fig.savefig(root / "comparison.png")
    plt.close(fig)
    (root / "summary.json").write_text(json.dumps(reports, indent=2))
    lines.extend(
        [
            "",
            "趋势通过不表示逐点吻合或完成物理校准；优化器终止原因、筛选代价和完整参数见各组 JSON。",
            "突变/快速饱和后平台诊断：相邻跃变超过全幅25%且末四分之一范围小于5%；或前20%脉冲完成超过80%全幅且后半程范围小于5%。仅作曲线形状提示。",
            "数值门槛为逐 READ 2%＋2 μS；初次对照失败不会被后续更严格重放覆盖，详见 numerical_checks。",
            "温度为模型在每周期1.3 μs的采样值。参数是条件校准值；拟合不证明真实细丝尺寸或脉宽的因果作用。",
            "1 ns WRITE波形依赖欠采样重建；独立形貌、温度及输入波形验证仍待完成。",
        ]
    )
    (root / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
