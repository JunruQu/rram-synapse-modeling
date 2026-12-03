"""DC 数据读取、参数校准和绘图；所有器件公式均调用 rram_model.py。

配置为 JSON，路径相对于配置文件。不同数据集共享 Parameters，可以各自
指定阻态、环境温度、限流及采样时间。CLI 帮助：python fit_dc.py --help。
NumPy/SciPy 只在拟合时导入，Matplotlib 只在绘图时导入，故无第三方依赖
也可生成示例数据、运行仿真和检查输入。拟合必须使用真实 SciPy 优化器。
"""

import argparse
import csv
import hashlib
import json
import logging
import math
import random
import sys
from dataclasses import asdict, dataclass, fields, replace
from itertools import pairwise
from pathlib import Path

from rram_model import (
    KB_EV,
    ModelError,
    Parameters,
    State,
    operating_point,
    simulate_dc,
)

UNIFIED_DC_COORDINATE_NAMES = [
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


@dataclass
class Dataset:
    name: str
    voltage_v: list[float]
    current_a: list[float]
    time_s: list[float] | None
    mode: str
    state: State
    compliance_a: float | None = None
    ambient_k: float | None = None
    weight: float = 1.0
    compliance_mode: str = "both"


def load_csv(path, *, dynamic=False, dwell_s=None):
    """读取 SI 单位 CSV，不排序、不补测量时间、不丢弃坏行。

    动态扫描允许用明确的每点间隔 dwell_s 生成时间；若有 time_s 列则必须
    二选一，以免配置中的时间和文件时间互相覆盖。相邻电压点线性连接。
    """
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if {"voltage_v", "current_a"}.issubset(headers):
            v_col, i_col = "voltage_v", "current_a"
        elif {"terminal_v", "measured_a"}.issubset(headers):
            v_col, i_col = "terminal_v", "measured_a"
        else:
            raise ValueError(
                f"{path}: 缺少 voltage_v/current_a 或 terminal_v/measured_a 列（单位 V/A）"
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: 数据为空")
    has_time = "time_s" in headers
    if dwell_s is not None:
        if not math.isfinite(dwell_s) or dwell_s <= 0:
            raise ValueError("dwell_s 必须为有限正数")
        if has_time:
            raise ValueError("time_s 列和 dwell_s 只能选择其一")
    voltage, current, times = [], [], []
    for line, row in enumerate(rows, 2):
        try:
            v, i = float(row[v_col]), float(row[i_col])
            t = (
                float(row["time_s"])
                if has_time
                else ((line - 2) * dwell_s if dwell_s is not None else None)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line}: 无法解析数值") from exc
        if not all(math.isfinite(x) for x in (v, i)) or (
            t is not None and not math.isfinite(t)
        ):
            raise ValueError(f"{path}:{line}: 不允许 NaN/Inf")
        voltage.append(v)
        current.append(i)
        if t is not None:
            times.append(t)
    if dynamic and (
        not times or len(times) < 2 or any(b <= a for a, b in pairwise(times))
    ):
        raise ValueError(
            f"{path}: 动态扫描需要至少两个严格递增的 time_s，或显式 dwell_s"
        )
    return voltage, current, times if times else None


def load_config(path):
    """加载共享参数和各曲线的条件；未知参数名直接由数据类拒绝。"""
    config_path = Path(path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    allowed = {"parameters", "datasets", "solver", "fit", "description"}
    if set(config) - allowed:
        raise ValueError(f"未知配置字段: {sorted(set(config) - allowed)}")
    params = Parameters(**config.get("parameters", {}))
    datasets = []
    allowed_dataset = {
        "path",
        "name",
        "mode",
        "state",
        "dwell_s",
        "compliance_a",
        "ambient_k",
        "weight",
        "compliance_mode",
    }
    for index, item in enumerate(config.get("datasets", [])):
        if set(item) - allowed_dataset:
            raise ValueError(f"未知数据集字段: {sorted(set(item) - allowed_dataset)}")
        mode = item.get("mode", "dynamic")
        if mode not in ("static", "dynamic"):
            raise ValueError("mode 只能为 static 或 dynamic")
        v, i, t = load_csv(
            config_path.parent / item["path"],
            dynamic=mode == "dynamic",
            dwell_s=item.get("dwell_s"),
        )
        state = State(**item.get("state", {}))
        state.validate(params)
        weight = float(item.get("weight", 1.0))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("数据集 weight 必须为有限正数")
        ambient = item.get("ambient_k")
        if ambient is not None:
            replace(params, ambient_k=ambient)
        cc = item.get("compliance_a")
        if cc is not None and (not math.isfinite(cc) or cc <= 0):
            raise ValueError("compliance_a 必须为有限正数")
        compliance_mode = item.get("compliance_mode", "both")
        if compliance_mode not in ("both", "set"):
            raise ValueError("compliance_mode 必须为 both 或 set")
        datasets.append(
            Dataset(
                item.get("name", f"curve_{index}"),
                v,
                i,
                t,
                mode,
                state,
                cc,
                ambient,
                weight,
                compliance_mode,
            )
        )
    if not datasets:
        raise ValueError("配置至少需要一个数据集")
    if len({d.name for d in datasets}) != len(datasets):
        raise ValueError("数据集 name 不可重复")
    solver = config.get("solver", {})
    if set(solver) - {"rtol", "atol_m", "max_step_s", "max_steps"}:
        raise ValueError("solver 仅支持 rtol、atol_m、max_step_s、max_steps")
    return config, params, datasets


def predict(params, dataset, solver=None):
    """返回电热解和状态序列；静态拟合不会意外更新几何状态。"""
    p = (
        replace(params, ambient_k=dataset.ambient_k)
        if dataset.ambient_k is not None
        else params
    )
    dataset.state.validate(p)
    if dataset.mode == "dynamic":
        result = simulate_dc(
            dataset.time_s,
            dataset.voltage_v,
            dataset.state,
            p,
            compliance_a=dataset.compliance_a,
            compliance_mode=dataset.compliance_mode,
            **(solver or {}),
        )
        return result.points, result.states
    return (
        [
            operating_point(
                v,
                dataset.state,
                p,
                dataset.compliance_a,
                compliance_mode=dataset.compliance_mode,
            )
            for v in dataset.voltage_v
        ],
        [dataset.state] * len(dataset.voltage_v),
    )


def residual_values(predicted, measured, *, scale_a=1e-6, kind="asinh", weight=1.0):
    """有符号残差：asinh 保留负电流与零点，又减弱大电流支配。

    每条曲线除以 sqrt(N)，使曲线的总权重不单由采样点数决定。
    linear 使用相同的电流尺度，以得到无量纲残差。
    """
    if not math.isfinite(scale_a) or scale_a <= 0:
        raise ValueError("current_scale_a 必须为有限正数")
    if len(predicted) != len(measured) or len(predicted) == 0:
        raise ValueError("预测和观测必须等长且非空")
    if kind not in ("asinh", "linear"):
        raise ValueError("residual 必须为 asinh 或 linear")
    transform = math.asinh if kind == "asinh" else lambda x: x
    multiplier = math.sqrt(weight / len(measured))
    return [
        multiplier * (transform(a / scale_a) - transform(b / scale_a))
        for a, b in zip(predicted, measured, strict=True)
    ]


def objective_blocks(datasets, settings):
    """显式残差分块；窗口是原始行序的半开区间，绝不重置动态状态。

    默认仍为每条完整曲线一个块。允许显式重叠，例如全周期线性误差加上
    HRS 的 asinh 误差；每块按 sqrt(N) 归一化，权重是平方目标中的权重。
    这些权重表达校准优先级，不冒充未知的仪器噪声方差。
    """
    by_name = {d.name: d for d in datasets}
    blocks = settings.get("residual_blocks")
    if blocks is None:
        blocks = [{"name": d.name, "dataset": d.name} for d in datasets]
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("residual_blocks 必须为非空列表")
    result = []
    for item in blocks:
        if set(item) - {
            "name",
            "dataset",
            "start",
            "stop",
            "residual",
            "current_scale_a",
            "weight",
        }:
            raise ValueError("未知残差块字段")
        if item.get("dataset") not in by_name:
            raise ValueError("残差块 dataset 必须匹配数据集 name")
        dataset = by_name[item["dataset"]]
        start, stop = item.get("start", 0), item.get("stop", len(dataset.current_a))
        if (
            type(start) is not int
            or type(stop) is not int
            or not 0 <= start < stop <= len(dataset.current_a)
        ):
            raise ValueError("残差块 start/stop 须为合法原始行半开区间")
        block = {
            "name": item.get("name", dataset.name),
            "dataset": dataset.name,
            "start": start,
            "stop": stop,
            "residual": item.get("residual", settings.get("residual", "asinh")),
            "current_scale_a": float(
                item.get("current_scale_a", settings.get("current_scale_a", 1e-6))
            ),
            "weight": float(item.get("weight", 1.0)) * dataset.weight,
        }
        if not math.isfinite(block["weight"]) or block["weight"] <= 0:
            raise ValueError("残差块 weight 必须为有限正数")
        residual_values(
            [0], [0], scale_a=block["current_scale_a"], kind=block["residual"]
        )
        result.append(block)
    if len({b["name"] for b in result}) != len(result):
        raise ValueError("残差块 name 不可重复")
    return result


def fit_stages(base, datasets, settings, solver=None):
    """分块校准传导/动力学后联合拟合；每次预测均从记录首点连续积分。

    各阶段仅释放总参数表中的子集，阶段不导出初始曲线或中间快照。
    最后使用完整目标联合校准；可显式固定前阶段选出的形状参数，以避免
    E_a/alpha_a 的近退化使局部优化停滞。其 Jacobian 仅为固定形状下的诊断。
    """
    stages = settings["stages"]
    if not isinstance(stages, list) or not stages:
        raise ValueError("stages 必须为非空列表")
    common = {
        k: v for k, v in settings.items() if k not in {"stages", "joint_parameters"}
    }
    specs = common.get("parameters", {})
    joint_names = settings.get("joint_parameters", list(specs))
    if (
        not joint_names
        or len(set(joint_names)) != len(joint_names)
        or not set(joint_names).issubset(specs)
    ):
        raise ValueError("joint_parameters 必须为总参数表的非空不重复子集")
    # 最终目标必须覆盖每个原始测点。阶段可侧重局部窗口，但状态始终连续。
    for dataset in datasets:
        covered = set()
        for block in objective_blocks(datasets, common):
            if block["dataset"] == dataset.name:
                covered.update(range(block["start"], block["stop"]))
        if covered != set(range(len(dataset.current_a))):
            raise ValueError("分阶段拟合的最终残差目标须覆盖全部原始测点")
    initial = replace(
        base, **{n: s.get("initial", getattr(base, n)) for n, s in specs.items()}
    )
    params, reports = initial, []
    for stage in [*stages, {"name": "joint", "parameters": joint_names}]:
        if set(stage) - {
            "name",
            "parameters",
            "residual_blocks",
            "initialization_points",
            "global_search",
            "max_nfev",
        }:
            raise ValueError("未知 stage 字段")
        names = stage.get("parameters", [])
        if not names or len(set(names)) != len(names) or not set(names).issubset(specs):
            raise ValueError("stage.parameters 必须为总参数表的非空不重复子集")
        local = {**common, **{k: v for k, v in stage.items() if k != "name"}}
        local["parameters"] = {
            n: {**specs[n], "initial": getattr(params, n)} for n in names
        }
        logging.getLogger(__name__).info("校准阶段：%s", stage.get("name", "stage"))
        params, report = fit_parameters(params, datasets, local, solver)
        logging.getLogger(__name__).info(
            "阶段完成，残差平方和 %.6g → %.6g",
            report["initial_squared_residual"],
            report["final_squared_residual"],
        )
        # 只存阶段摘要；参数初值已在配置中，不积累阶段参数快照。
        reports.append(
            {
                "name": stage.get("name", "stage"),
                **{
                    k: report[k]
                    for k in (
                        "success",
                        "status",
                        "message",
                        "nfev",
                        "residual_evaluations",
                        "fitted_parameters",
                        "initial_squared_residual",
                        "final_squared_residual",
                        "global_search",
                        "boundary_parameters",
                        "near_boundary_parameters",
                    )
                },
            }
        )
    # 不同阶段的目标值不可直接比较；初始/最终对照须使用完全相同的最终目标。
    blocks = objective_blocks(datasets, common)
    initial_currents = {
        d.name: [p.current_a for p in predict(initial, d, solver)[0]] for d in datasets
    }
    measured = {d.name: d.current_a for d in datasets}
    initial_residual = [
        r
        for b in blocks
        for r in residual_values(
            initial_currents[b["dataset"]][b["start"] : b["stop"]],
            measured[b["dataset"]][b["start"] : b["stop"]],
            scale_a=b["current_scale_a"],
            kind=b["residual"],
            weight=b["weight"],
        )
    ]
    report = dict(report)
    report["initial_squared_residual"] = sum(r * r for r in initial_residual)
    report["stages"] = reports
    report["calibrated_parameters"] = list(specs)
    report["profiled_parameters"] = {
        n: getattr(params, n) for n in specs if n not in joint_names
    }
    return params, report


def _dependencies():
    try:
        import numpy as np
        from scipy.optimize import least_squares, minimize_scalar
    except ImportError as exc:
        raise RuntimeError(
            "拟合需要 NumPy/SciPy；请先运行 uv sync --group dev"
        ) from exc
    return np, least_squares, minimize_scalar


def fit_parameters(base, datasets, settings, solver=None):
    """有界最小二乘：只释放配置指定的参数，正值参数默认用对数坐标。

    数值/物理失败会中止并给出原因，不用常量罚值把失败伪装成成功拟合。
    Jacobian 的秩、条件数及相关性仅用于局部诊断，不代表唯一可辨识性。
    """
    if "stages" in settings:
        return fit_stages(base, datasets, settings, solver)
    np, least_squares, minimize_scalar = _dependencies()
    allowed = {
        "parameters",
        "current_scale_a",
        "residual",
        "loss",
        "max_nfev",
        "diff_step",
        "jacobian_step_fraction",
        "set_coordinates",
        "xtol",
        "ftol",
        "gtol",
        "initialization_points",
        "residual_blocks",
        "global_search",
    }
    if set(settings) - allowed:
        raise ValueError(f"未知 fit 字段: {sorted(set(settings) - allowed)}")
    specs = settings.get("parameters", {})
    if not specs:
        raise ValueError("fit.parameters 至少指定一个待拟合参数")
    permitted = {f.name for f in fields(base)} - {
        "set_polarity",
        "temperature_limit_k",
        "parallel_ohm",
        "ambient_k",
    }
    if not set(specs).issubset(permitted):
        raise ValueError(f"不可拟合或未知的参数: {sorted(set(specs) - permitted)}")
    set_coordinates = settings.get("set_coordinates")
    reference_field = None
    if set_coordinates is not None:
        if not isinstance(set_coordinates, dict) or set(set_coordinates) != {
            "reference_field_v_m",
            "barrier_bounds_ev",
        }:
            raise ValueError(
                "set_coordinates 需指定 reference_field_v_m 和 barrier_bounds_ev"
            )
        reference_field = float(set_coordinates["reference_field_v_m"])
        barrier_lo, barrier_hi = map(float, set_coordinates["barrier_bounds_ev"])
        if (
            not all(math.isfinite(v) for v in (reference_field, barrier_lo, barrier_hi))
            or reference_field <= 0
            or not barrier_lo < barrier_hi
        ):
            raise ValueError("SET 参考场须为正，参考能垒边界须有限且递增")
        if "charge_number" in specs:
            raise ValueError("SET 参考坐标需要固定 charge_number")
        if "generation_ev" in specs:
            alpha_spec = specs.get("generation_alpha_m", {})
            alpha_bounds = alpha_spec.get("bounds", [base.generation_alpha_m] * 2)
            physical_lo, physical_hi = specs["generation_ev"]["bounds"]
            # b=E_a-Z*alpha_a*E_ref 是优化坐标而非新增能垒。矩形搜索域
            # 的四角均须落在声明的 E_a 物理边界内，不能悄悄扩展物理边界。
            if (
                barrier_lo + base.charge_number * min(alpha_bounds) * reference_field
                < physical_lo - 1e-12
                or barrier_hi + base.charge_number * max(alpha_bounds) * reference_field
                > physical_hi + 1e-12
            ):
                raise ValueError("SET 参考坐标的搜索域超出 generation_ev 的物理边界")
    names, transforms, lower, upper, initial = [], [], [], [], []
    for name, spec in specs.items():
        if set(spec) - {"initial", "bounds", "log"}:
            raise ValueError(f"{name}: 仅支持 initial、bounds、log")
        lo, hi = map(float, spec["bounds"])
        value = float(spec.get("initial", getattr(base, name)))
        if (
            not all(math.isfinite(x) for x in (lo, hi, value))
            or not lo < hi
            or not lo <= value <= hi
        ):
            raise ValueError(f"{name}: 边界须有限且下限<上限，初值须在边界内")
        logarithmic = spec.get("log", lo > 0)
        if not isinstance(logarithmic, bool) or (logarithmic and lo <= 0):
            raise ValueError(f"{name}: 对数拟合需要正下界及布尔 log")
        for endpoint in (lo, hi):
            trial = replace(base, **{name: endpoint})
            for dataset in datasets:
                dataset.state.validate(trial)
        if reference_field is not None and name == "generation_ev":
            alpha = specs.get("generation_alpha_m", {}).get(
                "initial", base.generation_alpha_m
            )
            value -= base.charge_number * alpha * reference_field
            lo, hi = barrier_lo, barrier_hi
            logarithmic = False
            if not lo <= value <= hi:
                raise ValueError("初始 SET 参考能垒不在 barrier_bounds_ev 内")
        transform = math.log if logarithmic else lambda x: x
        names.append(name)
        transforms.append(logarithmic)
        lower.append(transform(lo))
        upper.append(transform(hi))
        initial.append(transform(value))

    def decode(values):
        changes = {
            name: math.exp(float(v)) if log else float(v)
            for name, v, log in zip(names, values, transforms, strict=True)
        }
        if reference_field is not None and "generation_ev" in changes:
            alpha = changes.get("generation_alpha_m", base.generation_alpha_m)
            changes["generation_ev"] += base.charge_number * alpha * reference_field
        return replace(base, **changes)

    blocks = objective_blocks(datasets, settings)
    measured = {d.name: d.current_a for d in datasets}
    residual_evaluations = 0

    def residual(values):
        nonlocal residual_evaluations
        residual_evaluations += 1
        if residual_evaluations % 100 == 0:
            logging.getLogger(__name__).info("残差评价次数：%d", residual_evaluations)
        params = decode(values)
        currents = {}
        # 因果前缀加速：窗口之前的历史完整保留，只省去目标末点之后
        # 不影响本次残差的未来区间。最终全周期目标仍积分全部原始测点。
        for dataset in datasets:
            stop = max(
                (b["stop"] for b in blocks if b["dataset"] == dataset.name), default=0
            )
            if not stop:
                continue
            prefix = replace(
                dataset,
                voltage_v=dataset.voltage_v[:stop],
                current_a=dataset.current_a[:stop],
                time_s=dataset.time_s[:stop] if dataset.time_s is not None else None,
            )
            try:
                points, _ = predict(params, prefix, solver)
            except (ValueError, ModelError) as exc:
                raise ModelError(
                    f"数据集 {dataset.name} 仿真失败: {exc}；请检查参数边界/初态"
                ) from exc
            currents[dataset.name] = [p.current_a for p in points]
        result = []
        for block in blocks:
            name, start, stop = block["dataset"], block["start"], block["stop"]
            result.extend(
                residual_values(
                    currents[name][start:stop],
                    measured[name][start:stop],
                    scale_a=block["current_scale_a"],
                    kind=block["residual"],
                    weight=block["weight"],
                )
            )
        return np.asarray(result, dtype=float)

    loss = settings.get("loss", "linear")
    loss_functions = {
        "linear": lambda z: z,
        "soft_l1": lambda z: 2 * z / (np.sqrt(1 + z) + 1),
        "huber": lambda z: np.where(z <= 1, z, 2 * np.sqrt(z) - 1),
        "cauchy": np.log1p,
        "arctan": np.arctan,
    }
    if loss not in loss_functions:
        raise ValueError("loss 必须为 linear、soft_l1、huber、cauchy 或 arctan")

    def score(values):
        # 与 least_squares 的默认 f_scale=1 使用同一个目标，避免鲁棒损失的
        # 初值搜索按普通平方和选出受异常点支配的参数。
        return float(0.5 * np.sum(loss_functions[loss](values * values)))

    initial_residual = residual(initial)
    dynamic = any(d.mode == "dynamic" for d in datasets)
    scan_points = settings.get("initialization_points", 17 if dynamic else 0)
    if type(scan_points) is not int or (scan_points != 0 and scan_points < 3):
        raise ValueError("initialization_points 必须为 0（关闭）或至少为 3 的整数")
    start = np.asarray(initial, dtype=float)
    best_score = score(initial_residual)
    best_residual = initial_residual
    scan_nfev = 0
    failed_trials = 0

    # 稀疏采样的突变 SET 回线会出现残差平台：参数变化未将开关时刻移过
    # 观测点时，电流几乎不变。仅靠局部有限差分可能 gtol 成功却未改善拟合。
    # 在声明的边界内逐坐标粗搜，再于最佳网格点邻域无导数细化，给局部
    # 最小二乘选择更好的起点。只接受更低目标值，不覆盖用户给定的边界。
    # 这不是全局最优保证，也不能补足缺失的开关区观测信息。
    if scan_points:
        for coordinate in range(len(names)):
            anchor = start.copy()

            def trial_score(value, anchor=anchor, coordinate=coordinate):
                nonlocal start, best_score, best_residual, scan_nfev, failed_trials
                trial = anchor.copy()
                trial[coordinate] = value
                scan_nfev += 1
                try:
                    trial_residual = residual(trial)
                except (ModelError, ValueError, OverflowError):
                    # 搜索阶段允许绕过无有效电热解的候选，但必须计入报告。
                    # 用户初态和最终局部求解仍然显式失败，不接受伪造残差。
                    failed_trials += 1
                    return math.inf
                value_score = score(trial_residual)
                if value_score < best_score:
                    start = trial
                    best_score, best_residual = value_score, trial_residual
                return value_score

            grid = np.linspace(lower[coordinate], upper[coordinate], scan_points)
            scores = [trial_score(value) for value in grid]
            winner = int(np.argmin(scores))
            if math.isfinite(scores[winner]):
                left = grid[max(0, winner - 1)]
                right = grid[min(scan_points - 1, winner + 1)]
                minimize_scalar(
                    trial_score,
                    bounds=(left, right),
                    method="bounded",
                    options={"xatol": 1e-6, "maxiter": 30},
                )

    search_report = None
    search = settings.get("global_search")
    if search is not None:
        from scipy.optimize import differential_evolution

        if not isinstance(search, dict) or set(search) - {"maxiter", "popsize", "seed"}:
            raise ValueError("global_search 仅支持 maxiter、popsize、seed")
        search_options = {"maxiter": 20, "popsize": 8, "seed": 17, **search}
        if any(
            type(v) is not int or v < (0 if n in {"seed", "maxiter"} else 1)
            for n, v in search_options.items()
        ):
            raise ValueError("global_search 选项须为合法整数")
        search_failures = 0
        search_nfev = 0
        lo_array, span = np.asarray(lower), np.asarray(upper) - np.asarray(lower)

        def global_objective(unit):
            nonlocal start, best_score, best_residual, search_failures, search_nfev
            search_nfev += 1
            trial = lo_array + unit * span
            try:
                trial_residual = residual(trial)
            except (ModelError, ValueError, OverflowError):
                search_failures += 1
                return math.inf
            trial_score = score(trial_residual)
            if trial_score < best_score:
                start, best_score, best_residual = trial, trial_score, trial_residual
            return trial_score

        # 在归一化坐标上联合搜索耦合参数（特别是 E_a/alpha_a），保留最优
        # 有效候选。不把无电热解的失败候选当作有限残差；局部阶段仍显式报错。
        global_result = differential_evolution(
            global_objective,
            [(0.0, 1.0)] * len(names),
            x0=(start - lo_array) / span,
            polish=False,
            **search_options,
        )
        search_report = {
            "method": "differential_evolution",
            **search_options,
            "nfev": search_nfev,
            "failed_trials": search_failures,
            "success": bool(global_result.success),
            "message": str(global_result.message),
            "best_cost": best_score,
        }

    # 状态积分的误差可能盖过默认的极小有限差分，因此动态拟合显式使用 1e-3。
    diff_step = float(settings.get("diff_step", 1e-3 if dynamic else 1e-5))
    if not math.isfinite(diff_step) or diff_step <= 0:
        raise ValueError("diff_step 必须为有限正数")
    max_nfev = settings.get("max_nfev", 100)
    if not isinstance(max_nfev, int) or max_nfev <= 0:
        raise ValueError("max_nfev 必须为正整数")
    jacobian = "2-point"
    step_fraction = settings.get("jacobian_step_fraction")
    if step_fraction is not None:
        step_fraction = float(step_fraction)
        if not math.isfinite(step_fraction) or not 0 < step_fraction < 0.1:
            raise ValueError("jacobian_step_fraction 须在 (0,0.1) 内")
        steps = step_fraction * (np.asarray(upper) - np.asarray(lower))

        def jacobian(values):
            # SciPy 的相对步长乘坐标绝对值；log(alpha) 约 -21，而 E_a
            # 约 1，故相同 diff_step 可对两个耦合参数产生不匹配的场扰动。
            # 用声明的边界跨度定义绝对差分步长；内部中心差分，边界单侧
            # 差分，不跨出物理边界。该尺度仍须与积分细化结果一起检查。
            columns = []
            for k, step in enumerate(steps):
                left, right = values.copy(), values.copy()
                if values[k] - step >= lower[k] and values[k] + step <= upper[k]:
                    left[k] -= step
                    right[k] += step
                elif values[k] + step <= upper[k]:
                    right[k] += step
                else:
                    left[k] -= step
                columns.append(
                    (residual(right) - residual(left)) / (right[k] - left[k])
                )
            return np.column_stack(columns)

    result = least_squares(
        residual,
        start,
        bounds=(lower, upper),
        x_scale="jac",
        jac=jacobian,
        diff_step=diff_step,
        loss=loss,
        max_nfev=max_nfev,
        xtol=settings.get("xtol", 1e-7),
        ftol=settings.get("ftol", 1e-7),
        gtol=settings.get("gtol", 1e-7),
    )
    singular = np.linalg.svd(result.jac, compute_uv=False)
    threshold = (
        (singular[0] * max(result.jac.shape) * np.finfo(float).eps)
        if len(singular)
        else 0
    )
    rank = int(np.sum(singular > threshold))
    condition = (
        float(singular[0] / singular[-1])
        if rank == len(names) and len(singular) and singular[-1] > threshold
        else None
    )
    correlated = []
    if rank == len(names):
        _, s, vh = np.linalg.svd(result.jac, full_matrices=False)
        covariance = (vh.T / s**2) @ vh
        diagonal = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(diagonal, diagonal)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if abs(correlation[i, j]) >= 0.95:
                    correlated.append(
                        {
                            "parameters": [names[i], names[j]],
                            "correlation": float(correlation[i, j]),
                        }
                    )
    boundary = [
        name
        for name, value, lo, hi in zip(names, result.x, lower, upper, strict=True)
        if min(value - lo, hi - value) <= 1e-4 * (hi - lo)
    ]
    report = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "nfev": int(result.nfev),
        "residual_evaluations": residual_evaluations,
        "fitted_parameters": names,
        "objective_blocks": blocks,
        "global_search": search_report,
        "initial_squared_residual": float(initial_residual @ initial_residual),
        "final_squared_residual": float(result.fun @ result.fun),
        "initialization": {
            "method": "bounded_coordinate_scan" if scan_points else "none",
            "points_per_parameter": scan_points,
            "nfev": scan_nfev,
            "failed_trials": failed_trials,
            "parameters": {name: getattr(decode(start), name) for name in names},
            "squared_residual": float(best_residual @ best_residual),
        },
        "cost": float(result.cost),
        "optimality": float(result.optimality),
        "jacobian_rank": rank,
        "jacobian_condition": condition,
        "jacobian_step_fraction": step_fraction,
        "set_coordinates": set_coordinates,
        "boundary_parameters": boundary,
        "near_boundary_fraction": 0.01,
        "near_boundary_parameters": [
            name
            for name, value, lo, hi in zip(names, result.x, lower, upper, strict=True)
            if min(value - lo, hi - value) <= 0.01 * (hi - lo)
        ],
        "high_correlations": correlated,
        "parameter_coordinates": {
            n: (
                "reference_barrier"
                if reference_field is not None and n == "generation_ev"
                else ("log" if log else "linear")
            )
            for n, log in zip(names, transforms, strict=True)
        },
        "note": "局部 Jacobian 诊断不证明全局唯一可辨识；成功标志仅表示优化器终止条件。",
    }
    return decode(result.x), report


def _write_json(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def export_results(
    output_dir, params, datasets, solver=None, report=None, *, plot=True
):
    """导出可复核的电流、几何、温度和限流结果；不将真实数据标签改成合成。"""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "parameters.json", asdict(params))
    predictions, statistics = [], {}
    for index, dataset in enumerate(datasets):
        points, states = predict(params, dataset, solver)
        predictions.append(points)
        errors = [
            p.current_a - i for p, i in zip(points, dataset.current_a, strict=True)
        ]
        statistics[dataset.name] = {
            "rmse_a": math.sqrt(sum(e * e for e in errors) / len(errors)),
            "max_abs_error_a": max(abs(e) for e in errors),
        }
        if report and "objective_blocks" in report:
            region_stats = {}
            for block in report["objective_blocks"]:
                if block["dataset"] != dataset.name:
                    continue
                start, stop = block["start"], block["stop"]
                region_errors = errors[start:stop]
                signed_log = residual_values(
                    [p.current_a for p in points[start:stop]],
                    dataset.current_a[start:stop],
                    scale_a=1e-6,
                    kind="asinh",
                )
                region_stats[block["name"]] = {
                    "start": start,
                    "stop": stop,
                    "n": stop - start,
                    "rmse_a": math.sqrt(
                        sum(e * e for e in region_errors) / len(region_errors)
                    ),
                    "bias_a": sum(region_errors) / len(region_errors),
                    "asinh_rmse_1ua": math.sqrt(sum(r * r for r in signed_log)),
                }
            statistics[dataset.name]["regions"] = region_stats
        prediction_name = (
            "prediction.csv" if len(datasets) == 1 else f"prediction_{index}.csv"
        )
        with (output / prediction_name).open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "time_s",
                    "requested_v",
                    "terminal_v",
                    "internal_v",
                    "measured_a",
                    "predicted_a",
                    "switching_a",
                    "temperature_k",
                    "x_m",
                    "w_m",
                    "x0_m",
                    "gap_v",
                    "limited",
                ]
            )
            for row, (point, state) in enumerate(zip(points, states, strict=True)):
                writer.writerow(
                    [
                        dataset.time_s[row] if dataset.time_s else "",
                        point.requested_v,
                        point.terminal_v,
                        point.internal_v,
                        dataset.current_a[row],
                        point.current_a,
                        point.switching_a,
                        point.temperature_k,
                        state.x_m,
                        state.w_m,
                        state.x0_m,
                        point.gap_v,
                        point.limited,
                    ]
                )
    summary = dict(report or {"mode": "simulation"})
    summary["datasets"] = statistics
    _write_json(output / "report.json", summary)
    if plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise RuntimeError(
                "绘图需要 Matplotlib；请 uv sync 或使用 --no-plot。CSV/JSON 已导出。"
            ) from exc
        fig, axes = plt.subplots(
            len(datasets), 2, squeeze=False, figsize=(10, 3.5 * len(datasets))
        )
        for row, (dataset, points) in enumerate(
            zip(datasets, predictions, strict=True)
        ):
            simulated = [p.current_a for p in points]
            for axis in axes[row]:
                axis.plot(dataset.voltage_v, dataset.current_a, ".", ms=3, label="Data")
                axis.plot(dataset.voltage_v, simulated, "-", lw=1, label="Model")
                axis.set(
                    xlabel="Requested voltage (V)",
                    ylabel="Current (A)",
                    title=dataset.name,
                )
                axis.grid(True, alpha=0.25)
                axis.legend()
            axes[row, 1].set_yscale("symlog", linthresh=1e-8)
        fig.tight_layout()
        fig.savefig(output / "comparison.png", dpi=160)
        plt.close(fig)
    return summary


def validate_numerics(params, datasets, solver=None):
    """固定参数、原始测点及历史，逐级细化 DC 积分；不执行重新拟合。

    同时检查电流、实际端电压、温度与几何，避免仅看全周期电流掩盖
    SET 附近的边界跳变。报告数值变化，不用它替代实测拟合误差。
    """
    report = {
        "mode": "fixed_parameter_numerical_validation",
        "reference_solver": dict(solver or {}),
        "datasets": {},
    }
    for dataset in datasets:
        options = dict(solver or {})
        previous_points, previous_states = predict(params, dataset, options)
        checks = []
        for _ in range(2):
            options = {
                **options,
                "rtol": options.get("rtol", 1e-3) / 4,
                "atol_m": options.get("atol_m", 1e-13) / 4,
            }
            if dataset.time_s is not None and len(dataset.time_s) > 1:
                interval = min(b - a for a, b in pairwise(dataset.time_s))
                options["max_step_s"] = min(
                    options.get("max_step_s", interval / 8) / 4, interval / 32
                )
            points, states = predict(params, dataset, options)
            differences = [
                a.current_a - b.current_a
                for a, b in zip(points, previous_points, strict=True)
            ]
            checks.append(
                {
                    "solver": dict(options),
                    "n": len(points),
                    "current_rms_change_a": math.sqrt(
                        sum(e * e for e in differences) / len(differences)
                    ),
                    "current_max_change_a": max(abs(e) for e in differences),
                    "terminal_max_change_v": max(
                        abs(a.terminal_v - b.terminal_v)
                        for a, b in zip(points, previous_points, strict=True)
                    ),
                    "temperature_max_change_k": max(
                        abs(a.temperature_k - b.temperature_k)
                        for a, b in zip(points, previous_points, strict=True)
                    ),
                    "x_max_change_m": max(
                        abs(a.x_m - b.x_m)
                        for a, b in zip(states, previous_states, strict=True)
                    ),
                    "w_max_change_m": max(
                        abs(a.w_m - b.w_m)
                        for a, b in zip(states, previous_states, strict=True)
                    ),
                    "x0_max_change_m": max(
                        abs(a.x0_m - b.x0_m)
                        for a, b in zip(states, previous_states, strict=True)
                    ),
                    "compliance_label_changes": sum(
                        a.limited != b.limited
                        for a, b in zip(points, previous_points, strict=True)
                    ),
                }
            )
            previous_points, previous_states = points, states
        report["datasets"][dataset.name] = checks
    return report


def run_config(config_path, output, *, fit=True, plot=True):
    config, params, datasets = load_config(config_path)
    solver = config.get("solver", {})
    report = None
    if fit:
        params, report = fit_parameters(params, datasets, config.get("fit", {}), solver)
    output = Path(output)
    export_results(output, params, datasets, solver, report, plot=plot)
    # 归档配置使用绝对输入路径，避免放到输出目录后相对路径指向错误文件。
    for item in config["datasets"]:
        item["path"] = str(
            (Path(config_path).resolve().parent / item["path"]).resolve()
        )
    # 模拟此配置直接重放最终参数；fit.initial 继续保存原始校准起点。
    config["parameters"] = asdict(params)
    _write_json(output / "config_used.json", config)
    return params, report


def create_demo(output_dir):
    """生成明确标为 SYNTHETIC 的固定阻态数据和 DC 回线，不冒充论文数字化数据。"""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261022)
    params = Parameters()
    _write_json(output / "synthetic_truth.json", asdict(params))

    def save(name, voltage, current, time=None):
        with (output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                (["time_s"] if time is not None else []) + ["voltage_v", "current_a"]
            )
            for index, (v, i) in enumerate(zip(voltage, current, strict=True)):
                noisy = i + rng.gauss(0, 0.01 * abs(i) + 1e-9)
                writer.writerow(
                    ([time[index]] if time is not None else []) + [v, noisy]
                )

    static_datasets = []
    for index, state in enumerate(
        [
            State(0.8e-9, 0.5e-9, 0.8e-9),
            State(1.2e-9, 0.5e-9, 1.2e-9),
            State(0, 5e-9, 1e-9),
        ]
    ):
        voltage = [-0.25 + 0.5 * k / 40 for k in range(41)]
        current = [operating_point(v, state, params).current_a for v in voltage]
        name = f"SYNTHETIC_static_{index}.csv"
        save(name, voltage, current)
        static_datasets.append(
            {
                "name": f"SYNTHETIC static {index}",
                "path": name,
                "mode": "static",
                "state": asdict(state),
            }
        )
    static_config = {
        "description": "SYNTHETIC: same-model pipeline validation; not experimental calibration.",
        "parameters": asdict(params),
        "datasets": static_datasets,
        "fit": {
            "parameters": {
                "hopping_density_a_m2": {"initial": 7e12, "bounds": [2e12, 3e13]},
                "hopping_voltage_v": {"initial": 0.48, "bounds": [0.25, 0.6]},
                "conductivity_s_m": {"initial": 7e5, "bounds": [2e5, 3e6]},
            },
            "current_scale_a": 1e-6,
            "max_nfev": 100,
        },
    }
    _write_json(output / "static_config.json", static_config)
    times, voltage = [], []
    knots = [(0, 0), (0.002, 0.6), (0.004, 0), (0.006, -2), (0.008, 0)]
    for segment, ((ta, va), (tb, vb)) in enumerate(pairwise(knots)):
        for k in range(41):
            if segment and k == 0:
                continue
            times.append(ta + (tb - ta) * k / 40)
            voltage.append(va + (vb - va) * k / 40)
    result = simulate_dc(times, voltage, params=params, rtol=2e-4, atol_m=2e-14)
    save("SYNTHETIC_dynamic.csv", voltage, [p.current_a for p in result.points], times)
    dynamic_config = {
        "description": "SYNTHETIC: conduction fixed; fit a small kinetic subset. No compliance in this example.",
        "parameters": asdict(params),
        "datasets": [
            {
                "name": "SYNTHETIC DC loop",
                "path": "SYNTHETIC_dynamic.csv",
                "mode": "dynamic",
                "state": asdict(State()),
            }
        ],
        "solver": {"rtol": 2e-4, "atol_m": 2e-14},
        "fit": {
            "parameters": {
                "generation_ev": {"initial": 1.15, "bounds": [1.05, 1.35]},
                "hopping_ev": {"initial": 0.95, "bounds": [0.85, 1.15]},
            },
            "current_scale_a": 1e-6,
            "diff_step": 1e-3,
            "max_nfev": 80,
        },
    }
    _write_json(output / "dynamic_config.json", dynamic_config)
    return output / "static_config.json", output / "dynamic_config.json"


def decode_dc_unified(values, reference, base_state):
    """将 14 维 variable-cap 统一坐标映射为 DC 器件参数与初态。

    与 LTP/LTD 统一参数化保持一致：sigma300 锚定环境温度有效电导率，
    x0 初值与初始间隙一致（单周期首次扫描断裂记忆尺度）。
    """
    if len(values) != len(UNIFIED_DC_COORDINATE_NAMES):
        raise ValueError(
            f"统一 DC 坐标长度须为 {len(UNIFIED_DC_COORDINATE_NAMES)}，收到 {len(values)}"
        )
    (
        log_sigma300,
        log_j0,
        hopping_voltage_v,
        initial_gap_nm,
        initial_diameter_nm,
        filament_max_nm,
        generation_ev,
        generation_alpha_nm,
        radial_shell_nm,
        radial_field_scale,
        release_ev,
        release_gamma,
        recombination_ev,
        log_rth,
    ) = (float(v) for v in values)
    sigma300 = 5e5 * math.exp(log_sigma300)
    sigma0 = sigma300 * math.exp(
        -reference.conduction_ev / (KB_EV * reference.ambient_k)
    )
    params = replace(
        reference,
        conductivity_s_m=sigma0,
        hopping_density_a_m2=1e13 * math.exp(log_j0),
        hopping_voltage_v=hopping_voltage_v,
        filament_max_m=filament_max_nm * 1e-9,
        generation_ev=generation_ev,
        generation_alpha_m=generation_alpha_nm * 1e-9,
        radial_shell_m=radial_shell_nm * 1e-9,
        radial_field_scale=radial_field_scale,
        release_ev=release_ev,
        release_gamma=release_gamma,
        recombination_ev=recombination_ev,
        thermal_k_w=1e5 * math.exp(log_rth),
    )
    x_m = initial_gap_nm * 1e-9
    state = State(x_m=x_m, w_m=initial_diameter_nm * 1e-9, x0_m=x_m)
    state.validate(params)
    return params, state


def load_dc_unified_config(path):
    """加载并严格校验 14 维 variable-cap DC 统一校准配置。"""
    config_path = Path(path).resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("DC 统一配置 schema_version 须为 1")
    if raw.get("coordinate_names") != UNIFIED_DC_COORDINATE_NAMES:
        raise ValueError(
            "DC 统一配置 coordinate_names 与 UNIFIED_DC_COORDINATE_NAMES 不一致"
        )
    ref = Parameters(**raw["reference_parameters"])
    base_state = State(**raw.get("base_state", {}))
    low = [float(v) for v in raw["lower"]]
    high = [float(v) for v in raw["upper"]]
    seed = [float(v) for v in raw["initial_coordinates"]]
    n = len(UNIFIED_DC_COORDINATE_NAMES)
    if not (len(low) == len(high) == len(seed) == n):
        raise ValueError(f"lower/upper/initial_coordinates 长度均须为 {n}")
    for name, lo, hi, val in zip(
        UNIFIED_DC_COORDINATE_NAMES, low, high, seed, strict=True
    ):
        if not all(math.isfinite(x) for x in (lo, hi, val)):
            raise ValueError(f"{name}: 边界与初值必须为有限数")
        if not lo < hi:
            raise ValueError(f"{name}: 下界必须小于上界")
        if not lo <= val <= hi:
            raise ValueError(f"{name}: 初值 {val} 超出边界 [{lo}, {hi}]")
    # 校验初值可合法解码为物理参数和初态
    decode_dc_unified(seed, ref, base_state)
    return raw, ref, base_state


def _resolve_dc_csv(source, config_path, input_dir=None):
    src = Path(source)
    if src.is_absolute():
        return src
    candidates = []
    if input_dir is not None:
        base = Path(input_dir)
        candidates.extend([base / src, base / src.name])
    candidates.extend(
        [Path(config_path).resolve().parent / src, Path("data") / src.name]
    )
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise ValueError(f"找不到 DC 输入数据文件: {source}")


def _check_dc_convergence(checks):
    """固定参数 4x/16x 数值细化门槛，独立于优化器收敛状态。"""
    if not checks:
        return False
    for check in checks:
        if check["compliance_label_changes"] != 0:
            return False
        if check["current_rms_change_a"] > 1e-6:
            return False
        if check["current_max_change_a"] > 1e-5:
            return False
        if check["x_max_change_m"] > 1e-11 or check["w_max_change_m"] > 1e-11:
            return False
        if check["temperature_max_change_k"] > 0.5:
            return False
    return True


def _plot_dc_unified(output, dataset, points, states, params):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "绘图需要 Matplotlib；请 uv sync 或使用 --no-plot。CSV/JSON 已导出。"
        ) from exc

    t_ms = [tv * 1e3 for tv in dataset.time_s]
    v_meas = dataset.voltage_v
    i_meas = dataset.current_a
    i_pred = [p.current_a for p in points]
    err_ua = [(a - b) * 1e6 for a, b in zip(i_pred, i_meas, strict=True)]

    # 1. 综合对比图：线性 I-V、对称对数 I-V、时域电流与逐点残差
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    for ax in (axes[0, 0], axes[0, 1]):
        ax.plot(v_meas, [i * 1e3 for i in i_meas], ".", ms=3.2, label="Measured")
        ax.plot(v_meas, [i * 1e3 for i in i_pred], "-", lw=1.3, label="Model")
        ax.set(xlabel="Terminal voltage (V)", ylabel="Current (mA)")
        ax.grid(True, alpha=0.28)
        ax.legend()
    axes[0, 0].set_title(f"{dataset.name} — Linear I–V")
    axes[0, 1].set_yscale("symlog", linthresh=1e-5)
    axes[0, 1].set_title(f"{dataset.name} — Symlog I–V")

    axes[1, 0].plot(t_ms, [i * 1e3 for i in i_meas], ".", ms=2.8, label="Measured")
    axes[1, 0].plot(t_ms, [i * 1e3 for i in i_pred], "-", lw=1.2, label="Model")
    axes[1, 0].set(
        xlabel="Time (ms)",
        ylabel="Current (mA)",
        title="Time-Domain Current Trajectory",
    )
    axes[1, 0].grid(True, alpha=0.28)
    axes[1, 0].legend()

    axes[1, 1].plot(t_ms, err_ua, "-", lw=1.0, color="C3")
    axes[1, 1].axhline(0.0, color="k", lw=0.8)
    axes[1, 1].set(
        xlabel="Time (ms)",
        ylabel="Residual I_pred - I_meas (µA)",
        title="Pointwise Current Residual",
    )
    axes[1, 1].grid(True, alpha=0.28)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)

    # 2. 物理状态轨迹图：间隙 x/x0、细丝直径 w/w0、局部温度 T、偏压与电流
    fig, axes = plt.subplots(4, 1, figsize=(8.2, 9.6), sharex=True)
    axes[0].plot(t_ms, [s.x_m * 1e9 for s in states], label="Gap x (nm)")
    axes[0].plot(t_ms, [s.x0_m * 1e9 for s in states], "--", label="History x0 (nm)")
    axes[0].set_ylabel("Gap (nm)")
    axes[0].set_title(f"{dataset.name} — Physical States (x, x0, w, w0, T)")
    axes[0].legend()

    axes[1].plot(t_ms, [s.w_m * 1e9 for s in states], label="Filament w (nm)")
    axes[1].axhline(
        params.filament_max_m * 1e9,
        color="C3",
        ls="--",
        label=f"Cap w0 = {params.filament_max_m * 1e9:.2f} nm",
    )
    axes[1].set_ylabel("Diameter (nm)")
    axes[1].legend()

    axes[2].plot(
        t_ms, [p.temperature_k for p in points], color="C1", label="Local T (K)"
    )
    axes[2].set_ylabel("T (K)")
    axes[2].legend()

    ax_v = axes[3]
    ax_i = ax_v.twinx()
    l1 = ax_v.plot(t_ms, v_meas, color="C0", lw=1.1, label="Terminal V (V)")
    l2 = ax_i.plot(
        t_ms, [i * 1e3 for i in i_pred], color="C2", lw=1.1, label="Model I (mA)"
    )
    ax_v.set_xlabel("Time (ms)")
    ax_v.set_ylabel("Voltage (V)", color="C0")
    ax_i.set_ylabel("Current (mA)", color="C2")
    lines = l1 + l2
    ax_v.legend(lines, [ln.get_label() for ln in lines], loc="upper right")

    for ax in axes:
        ax.grid(True, alpha=0.28)
    fig.tight_layout()
    fig.savefig(output / "states.png", dpi=160)
    plt.close(fig)


def fit_dc_unified(
    config_path,
    output_dir,
    *,
    input_dir=None,
    max_nfev_override=None,
    plot=True,
):
    """按固定统一配置执行 14 维 variable-cap DC I-V 校准、收敛检验与产物导出。"""
    np, least_squares, _ = _dependencies()
    raw, ref, base_state = load_dc_unified_config(config_path)
    csv_path = _resolve_dc_csv(raw["source"], config_path, input_dir=input_dir)
    voltage, current, times = load_csv(csv_path, dynamic=True)
    name = raw.get("name", "Measured cycle 1")
    compliance_a = raw.get("compliance_a", 1e-3)
    compliance_mode = raw.get("compliance_mode", "set")
    solver = dict(raw.get("solver", {"rtol": 1e-5, "atol_m": 1e-15}))
    low = np.asarray(raw["lower"], dtype=float)
    high = np.asarray(raw["upper"], dtype=float)
    seed = np.asarray(raw["initial_coordinates"], dtype=float)
    span = high - low

    # 先基于初态构造占位数据集以校验残差块与全点覆盖
    _, init_state = decode_dc_unified(seed, ref, base_state)
    dataset = Dataset(
        name=name,
        voltage_v=voltage,
        current_a=current,
        time_s=times,
        mode="dynamic",
        state=init_state,
        compliance_a=compliance_a,
        compliance_mode=compliance_mode,
    )
    blocks = objective_blocks([dataset], {"residual_blocks": raw["residual_blocks"]})
    covered = set()
    for block in blocks:
        covered.update(range(block["start"], block["stop"]))
    if covered != set(range(len(current))):
        raise ValueError("DC 统一配置的 residual_blocks 必须覆盖全部原始测点")

    max_nfev = int(
        max_nfev_override if max_nfev_override is not None else raw.get("max_nfev", 35)
    )
    step_fraction = float(raw.get("jacobian_step_fraction", 2e-4))
    ftol = float(raw.get("ftol", 1e-5))
    xtol = float(raw.get("xtol", 1e-5))
    gtol = float(raw.get("gtol", 1e-8))
    loss = raw.get("loss", "linear")
    residual_evaluations = 0
    total_residual_len = sum(b["stop"] - b["start"] for b in blocks)

    def eval_residual(z):
        nonlocal residual_evaluations
        residual_evaluations += 1
        params, state = decode_dc_unified(z, ref, base_state)
        ds = replace(dataset, state=state)
        try:
            points, _ = predict(params, ds, solver)
        except (ModelError, ValueError):
            return np.full(total_residual_len, 1e3, dtype=float)
        pred_i = [p.current_a for p in points]
        out = []
        for block in blocks:
            s, e = block["start"], block["stop"]
            out.extend(
                residual_values(
                    pred_i[s:e],
                    current[s:e],
                    scale_a=block["current_scale_a"],
                    kind=block["residual"],
                    weight=block["weight"],
                )
            )
        return np.asarray(out, dtype=float)

    def jacobian(z):
        base_r = eval_residual(z)
        cols = []
        for k, step in enumerate(step_fraction * span):
            shifted = z.copy()
            if z[k] + step <= high[k]:
                shifted[k] += step
                cols.append((eval_residual(shifted) - base_r) / step)
            else:
                shifted[k] -= step
                cols.append((base_r - eval_residual(shifted)) / step)
        return np.column_stack(cols)

    initial_residual = eval_residual(seed)
    opt = least_squares(
        eval_residual,
        seed,
        bounds=(low, high),
        jac=jacobian,
        x_scale="jac",
        loss=loss,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        max_nfev=max_nfev,
    )
    final_params, final_state = decode_dc_unified(opt.x, ref, base_state)
    final_dataset = replace(dataset, state=final_state)
    points, states = predict(final_params, final_dataset, solver)
    num_validation = validate_numerics(final_params, [final_dataset], solver)
    checks = num_validation["datasets"][name]
    convergence_pass = _check_dc_convergence(checks)

    singular = np.linalg.svd(opt.jac, compute_uv=False)
    threshold = (
        (singular[0] * max(opt.jac.shape) * np.finfo(float).eps)
        if len(singular)
        else 0.0
    )
    rank = int(np.sum(singular > threshold))
    condition = (
        float(singular[0] / singular[-1])
        if rank == len(UNIFIED_DC_COORDINATE_NAMES)
        and len(singular)
        and singular[-1] > threshold
        else None
    )
    bound_hits = [
        UNIFIED_DC_COORDINATE_NAMES[k]
        for k, (val, lo, hi) in enumerate(zip(opt.x, low, high, strict=True))
        if min(val - lo, hi - val) <= 0.01 * (hi - lo)
    ]

    # 汇总物理状态量与分区误差（额外包含 compliance_plateau 诊断窗）
    diagnostic_blocks = list(blocks)
    for extra in raw.get("diagnostic_blocks", []):
        if extra["name"] not in {b["name"] for b in diagnostic_blocks}:
            diagnostic_blocks.append(
                {
                    "name": extra["name"],
                    "dataset": name,
                    "start": int(extra["start"]),
                    "stop": int(extra["stop"]),
                    "residual": extra.get("residual", "linear"),
                    "current_scale_a": float(extra.get("current_scale_a", 1e-3)),
                    "weight": 1.0,
                }
            )

    set_end_idx = max(
        (idx for idx, vv in enumerate(voltage) if vv > 0), default=len(voltage) // 2
    )
    neg_peak_idx = min(range(len(voltage)), key=lambda idx: voltage[idx])
    set_temps = [p.temperature_k for p in points[: set_end_idx + 1]]
    reset_temps = [p.temperature_k for p in points[set_end_idx + 1 :]]
    init_g_us = (
        abs(points[1].current_a / voltage[1]) * 1e6
        if len(voltage) > 1 and abs(voltage[1]) > 1e-9
        else 0.0
    )
    lrs_g_samples = [
        abs(points[k].current_a / voltage[k]) * 1e6
        for k in range(168, min(250, len(voltage)))
        if abs(voltage[k]) > 0.05
    ]
    final_g_samples = [
        abs(points[k].current_a / voltage[k]) * 1e6
        for k in range(max(0, len(voltage) - 10), len(voltage))
        if abs(voltage[k]) > 0.02
    ]
    physics_summary = {
        "w0_nm": float(final_params.filament_max_m * 1e9),
        "initial_x_nm": float(final_state.x_m * 1e9),
        "initial_x0_nm": float(final_state.x0_m * 1e9),
        "initial_w_nm": float(final_state.w_m * 1e9),
        "lrs_w_nm": float(states[set_end_idx].w_m * 1e9),
        "reset_peak_x_nm": float(states[neg_peak_idx].x_m * 1e9),
        "final_x_nm": float(states[-1].x_m * 1e9),
        "final_x0_nm": float(states[-1].x0_m * 1e9),
        "final_w_nm": float(states[-1].w_m * 1e9),
        "max_temperature_k": float(max(p.temperature_k for p in points)),
        "set_max_temperature_k": float(max(set_temps)),
        "reset_max_temperature_k": float(max(reset_temps)) if reset_temps else 300.0,
        "initial_hrs_conductance_us": float(init_g_us),
        "lrs_conductance_us": float(sum(lrs_g_samples) / len(lrs_g_samples))
        if lrs_g_samples
        else 0.0,
        "final_hrs_conductance_us": float(sum(final_g_samples) / len(final_g_samples))
        if final_g_samples
        else 0.0,
        "compliance_points": int(sum(1 for p in points if p.limited)),
    }

    report = {
        "mode": "unified_variable_cap",
        "success": bool(opt.success),
        "status": int(opt.status),
        "message": str(opt.message),
        "nfev": int(opt.nfev),
        "residual_evaluations": residual_evaluations,
        "parameter_names": list(UNIFIED_DC_COORDINATE_NAMES),
        "initial_coordinates": seed.tolist(),
        "final_coordinates": opt.x.tolist(),
        "lower": low.tolist(),
        "upper": high.tolist(),
        "objective_blocks": diagnostic_blocks,
        "initial_squared_residual": float(initial_residual @ initial_residual),
        "final_squared_residual": float(opt.fun @ opt.fun),
        "cost": float(opt.cost),
        "optimality": float(opt.optimality),
        "jacobian_rank": rank,
        "jacobian_condition": condition,
        "jacobian_step_fraction": step_fraction,
        "bound_hits": bound_hits,
        "physics_summary": physics_summary,
        "numerical_checks": checks,
        "convergence_pass": convergence_pass,
        "parameters": asdict(final_params),
        "initial_state": asdict(final_state),
        "note": "局部 Jacobian 诊断不证明全局唯一可辨识；数值收敛以固定参数 4x/16x 细化检验为准。",
    }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = export_results(
        output, final_params, [final_dataset], solver, report, plot=False
    )
    if plot:
        _plot_dc_unified(output, final_dataset, points, states, final_params)

    audit = {
        "source": str(csv_path),
        "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "rows": len(current),
        "positive_voltage_points": sum(1 for vv in voltage if vv > 0),
        "negative_voltage_points": sum(1 for vv in voltage if vv < 0),
        "negative_voltage_negative_current": sum(
            1 for vv, ii in zip(voltage, current, strict=True) if vv < 0 and ii < 0
        ),
        "compliance_a": compliance_a,
        "compliance_mode": compliance_mode,
    }
    _write_json(output / "audit.json", audit)
    _write_json(output / "initial_state.json", asdict(final_state))
    _write_json(output / "fit_config.json", raw)
    _write_json(output / "numerical_validation.json", num_validation)

    replay_config = {
        "description": raw.get(
            "description", "Unified 14D variable-cap DC calibration replay config."
        ),
        "parameters": asdict(final_params),
        "datasets": [
            {
                "name": name,
                "path": str(csv_path),
                "mode": "dynamic",
                "state": asdict(final_state),
                "compliance_a": compliance_a,
                "compliance_mode": compliance_mode,
            }
        ],
        "solver": solver,
    }
    _write_json(output / "config_used.json", replay_config)

    ds_stats = summary["datasets"][name]
    regions = ds_stats.get("regions", {})
    lines = [
        "# DC I–V 统一配置（`variable-cap`）校准汇总",
        "",
        f"- 源数据：`{csv_path.name}`（`{len(current)}` 点，SHA-256 `{audit['sha256'][:16]}...`）",
        f"- 全周期 RMSE：**`{ds_stats['rmse_a'] * 1e6:.2f} µA`**，最大绝对误差：**`{ds_stats['max_abs_error_a'] * 1e6:.2f} µA`**，`asinh(1 µA)` RMSE：**`{regions.get('full_cycle', {}).get('asinh_rmse_1ua', 0.0):.4f}`**",
        f"- 数值细化收敛（4× / 16×）：**`{'通过' if convergence_pass else '未通过'}`**（16× 电流 RMS 变化 `{checks[-1]['current_rms_change_a'] * 1e6:.5f} µA`，限流标记变化 `{checks[-1]['compliance_label_changes']}`）",
        f"- 触边参数（1% 范围）：`{', '.join(bound_hits) if bound_hits else '无'}`",
        "",
        "## 分区误差",
        "",
        "| 区域 | 行区间 | 点数 | 线性 RMSE (µA) | 均值偏差 (µA) | `asinh(1 µA)` RMSE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for rname, rstat in regions.items():
        lines.append(
            f"| `{rname}` | `[{rstat['start']}, {rstat['stop']})` | {rstat['n']} | "
            f"{rstat['rmse_a'] * 1e6:.2f} | {rstat['bias_a'] * 1e6:+.2f} | "
            f"{rstat['asinh_rmse_1ua']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 物理状态汇总",
            "",
            f"- 残余细丝直径上限 $w_0$：`{physics_summary['w0_nm']:.2f} nm`",
            f"- 绝缘间隙 $x$（初 → LRS → −1.5 V 峰 → 终）：`{physics_summary['initial_x_nm']:.3f} → 0.000 → {physics_summary['reset_peak_x_nm']:.3f} → {physics_summary['final_x_nm']:.3f} nm`",
            f"- 有效细丝直径 $w$（初 → LRS → 终）：`{physics_summary['initial_w_nm']:.2f} → {physics_summary['lrs_w_nm']:.2f} → {physics_summary['final_w_nm']:.2f} nm`",
            f"- 局部峰温 $T_{{\\max}}$：`{physics_summary['max_temperature_k']:.1f} K`（SET `{physics_summary['set_max_temperature_k']:.1f} K` / RESET `{physics_summary['reset_max_temperature_k']:.1f} K`）",
            f"- 有效热阻 $R_{{\\text{{th}}}}$：`{final_params.thermal_k_w:.0f} K/W`，非线性尺度 $V_T$：`{final_params.hopping_voltage_v:.3f} V`",
        ]
    )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return final_params, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "simulate", "validate"):
        child = sub.add_parser(command)
        child.add_argument("config", type=Path)
        child.add_argument("--output", type=Path, required=True)
        child.add_argument("--no-plot", action="store_true")
    unified = sub.add_parser(
        "unified", help="按固定统一配置执行 14 维 variable-cap DC 校准"
    )
    unified.add_argument("--joint-config", type=Path, required=True)
    unified.add_argument("--input", type=Path, default=None)
    unified.add_argument("--output", type=Path, required=True)
    unified.add_argument("--max-nfev", type=int, default=None)
    unified.add_argument("--no-plot", action="store_true")
    demo = sub.add_parser("demo", help="生成合成数据；--fit 顺序进行传导和动力学校准")
    demo.add_argument("--output", type=Path, default=Path("outputs/demo"))
    demo.add_argument("--fit", action="store_true")
    demo.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.command == "unified":
            repo_tmp = (Path(__file__).resolve().parent / "tmp").resolve()
            if not args.output.resolve().is_relative_to(repo_tmp):
                raise ValueError("unified 候选输出必须位于仓库 tmp/ 下")
            _, report = fit_dc_unified(
                args.joint_config,
                args.output,
                input_dir=args.input,
                max_nfev_override=args.max_nfev,
                plot=not args.no_plot,
            )
            print(f"结果已导出：{args.output}")
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["convergence_pass"] else 2
        if args.command == "demo":
            static, dynamic = create_demo(args.output)
            print(f"合成数据/配置已生成：{args.output}")
            if args.fit:
                calibrated, static_report = run_config(
                    static, args.output / "static_fit", plot=not args.no_plot
                )
                if not static_report["success"]:
                    print(
                        "传导优化尚未成功终止；请查看报告，未开始动力学校准",
                        file=sys.stderr,
                    )
                    return 2
                config = json.loads(dynamic.read_text(encoding="utf-8"))
                for name in static_report["fitted_parameters"]:
                    config["parameters"][name] = getattr(calibrated, name)
                _write_json(dynamic, config)
                _, report = run_config(
                    dynamic, args.output / "dynamic_fit", plot=not args.no_plot
                )
                print(json.dumps(report, ensure_ascii=False, indent=2))
                return 0 if report["success"] else 2
            return 0
        if args.command == "validate":
            config, params, datasets = load_config(args.config)
            report = validate_numerics(params, datasets, config.get("solver"))
            args.output.mkdir(parents=True, exist_ok=True)
            _write_json(args.output / "numerical_validation.json", report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        _, report = run_config(
            args.config, args.output, fit=args.command == "fit", plot=not args.no_plot
        )
        print(f"结果已导出：{args.output}")
        if report:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report is None or report["success"] else 2
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        OverflowError,
    ) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
