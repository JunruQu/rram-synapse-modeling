# RRAM Synapse Modeling

## 1. 仓库简介

本仓库基于 Huang 等 2013 年 IEEE TED 论文 *A Physics-Based Compact Model of Metal-Oxide-Based RRAM DC and AC Operations*（`PengHuang_RRAM_Model.pdf`），实现氧化物 RRAM 的确定性物理紧凑模型，覆盖 **DC I–V**、**单周期 HiRes Pulse** 与 **多脉冲 LTP/LTD** 三类实验的仿真与统一参数校准。

- 模型方程、物理假设与三类实验的校准方法学见 [MODEL_NOTES.md](MODEL_NOTES.md)。
- 历次诊断与调试记录见 [DEBUG_HISTORY.log](DEBUG_HISTORY.log)。
- 贡献与目录约定见 [AGENTS.md](AGENTS.md)。

## 2. 如何操作

### 2.1 环境安装

要求 Python 3.11+，依赖由 `pyproject.toml` 与 `uv.lock` 管理：

```bash
uv sync --group dev
```

### 2.2 统一单命令复现校准结果

三类实验均通过固定配置文件从 `data/` 平铺原始 CSV 单命令复现，候选输出强制写入仓库 `tmp/` 下独立目录：

```bash
# 1. DC cycle 1（14 维 variable-cap，404 点，含 4×/16× 数值收敛检验）
uv run python fit_dc.py unified \
  --joint-config configs/dc_cycle1_unified.json \
  --input data --output tmp/dc-candidate

# 2. 单周期 HiRes Pulse 全部 8 组脉宽（20 维 variable-cap + read-edge-first）
uv run python fit_pulse.py edge-joint \
  --joint-config configs/pulse_variable_cap_unified.json \
  --input data --output tmp/pulse-candidate

#    或仅复现单组脉宽（示例：500 ns）
uv run python fit_pulse.py edge-joint \
  --joint-config configs/pulse_variable_cap_unified.json \
  --input data --dataset pulse_iv_500ns_HiRes.csv \
  --output tmp/pulse-500ns-candidate

# 3. 多脉冲 LTP/LTD 全部 2 组（100 ns / 1 ns，14 维 variable-cap，含多级收敛检验）
uv run python fit_ltp.py \
  --joint-config configs/ltp_ltd_unified.json \
  --input data --output tmp/ltp-candidate

#    或仅复现单组脉宽（--width 100 或 --width 1）
uv run python fit_ltp.py \
  --joint-config configs/ltp_ltd_unified.json \
  --input data --width 1 --output tmp/ltp-1ns-candidate
```

### 2.3 固定参数重放与数值验证

```bash
# 重放已采纳 DC 配置
uv run python fit_dc.py simulate output/dc/config_used.json \
  --output tmp/dc-replay

# 对指定 DC 配置执行固定参数 4×/16× 数值细化检验
uv run python fit_dc.py validate output/dc/config_used.json \
  --output tmp/dc-validate
```

### 2.4 测试与代码检查

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

> 本地原始数据（`data/`）、已采纳输出（`output/`）与候选运行（`tmp/`）均在 `.gitignore` 中忽略；`outputs/` **不被**忽略，使用旧入口前请核对 `--output` 路径。

## 3. 仓库结构与数据约定

### 3.1 脚本与测试

| 路径 | 功能 |
|---|---|
| `rram_model.py` | 共享器件方程（`Parameters`、`State`、`OperatingPoint`、`TransientOptions`）与 DC / 瞬态求解器 |
| `fit_dc.py` | DC `unified` 统一校准、`simulate` 重放、`validate` 数值细化、`fit`（旧分阶段）、`demo` |
| `fit_pulse.py` | Pulse `edge-joint` 统一校准、`prepare`、以及旧 `fit` / `fit-batch` / `validate` |
| `fit_pulse_joint.py` | HiRes 上升沿对齐、`read-edge-first` 与对照目标、`variable-cap` 变体及双网格复核 |
| `fit_ltp.py` | LTP/LTD 数据读取、驱动重建、14 维 `variable-cap` 校准、物理状态提取与收敛检验 |
| `simulate_ltp_independent.py` | 读取 LTP/LTD 最终参数执行缩短协议预测 |
| `tests/` | 单元测试与已采纳结果重放测试（`test_model.py`、`test_fit.py`、`test_transient.py`、`test_pulse_joint.py`、`test_ltp.py`、`test_ltp_data.py`、`test_simulate_ltp_independent.py`） |

### 3.2 输入、配置与文档

| 路径 | 内容 |
|---|---|
| `data/dc_iv_cycle1.csv` | DC 原始输入（含表头 `time_s,terminal_v,measured_a`，404 点，SET 1 mA 限流，RESET 不限流） |
| `data/pulse_iv_*_HiRes.csv` | 8 组单周期 HiRes 原始输入（1/2/5/10/20/100/200/500 ns，含表头 `time_s,voltage_v,measured_a`，每组 25,000 点，已扣 50 Ω、不限流） |
| `data/ltp_ltd_100ns.csv`、`data/ltp_ltd_1ns.csv` | 2 组多脉冲 LTP/LTD 无表头三列原始输入（时间、`Vforce`、`Vsense`；`V = Vforce - Vsense`，`I = Vsense / 50 Ω`，不限流） |
| `configs/dc_cycle1_unified.json` | DC 统一校准固定配置 |
| `configs/pulse_variable_cap_unified.json` | Pulse 8 组统一校准固定配置 |
| `configs/ltp_ltd_unified.json` | LTP/LTD 2 组统一校准固定配置 |
| `configs/dc_cycle1_balanced.json`、`configs/accepted_pulse_fits.json`、`configs/pulse_reproduction_report.json`、`configs/ltp_ltd_hires.json` | 旧流程兼容配置与历史重放记录 |
| `output/dc/`、`output/pulse/`、`output/ltp_ltd/` | 本地已采纳的 DC、Pulse、LTP/LTD 结果目录（各含 `accepted_manifest.json` 与 `summary.md`） |

### 3.3 常见输出文件

| 文件 | 含义 |
|---|---|
| `parameters.json`、`initial_state.json`、`transient_options.json` | 器件参数、初态、瞬态热/电容选项 |
| `fit_config.json`、`config_used.json`、`accepted_manifest.json` | 拟合配置、自含重放配置、含数据/配置/代码 SHA-256 的采纳清单 |
| `audit.json`、`alignment.json`、`numerical_validation.json` | 源数据校验审计、Pulse 上升沿对齐审计、固定参数细化检验 |
| `prediction.csv`、`trajectory.csv`、`reads.csv` | 实测/预测对齐表、连续状态轨迹、READ 窗口提取 |
| `report.json`、`summary.json`、`summary.md` | 误差、终止状态、物理量与跨组汇总 |
| `comparison.png`、`fit.png`、`states.png` | I–V / 波形 / READ 对比图与 $x, x_0, w, T$ 状态轨迹图 |

## 4. 模型状态与参数概览

内部统一采用 SI 单位（m、A、V、s、K），能垒以 eV 输入并配合 `KB_EV` 使用。状态满足 `0 <= x <= x0 <= thickness_m` 与 `seed_diameter_m <= w <= filament_max_m`。

| 状态 / 观测量 | 代码字段 | 单位 | 含义 |
|---|---|---|---|
| $x$ | `State.x_m` | m | 细丝轴向绝缘间隙（$x=0$ 为闭合） |
| $w$ | `State.w_m` | m | 新生/有效导电细丝直径 |
| $x_0$ | `State.x0_m` | m | 历史断裂区域尺度 |
| $T$ | `OperatingPoint.temperature_k` | K | 细丝局部温度 |
| $G$ | READ 窗口计算 | S | 指定 READ 窗口平均电流 / 平均器件电压 |

| 参数分组 | 参数字段 | 作用 |
|---|---|---|
| 几何 | `thickness_m`、`filament_max_m`、`seed_diameter_m` | 氧化层厚度、残余细丝直径上限 $w_0$、直径下界 |
| 原子尺度 | `atomic_step_m`、`attempt_hz`、`charge_number` | 跳跃步长 $a$、尝试频率 $f$、氧离子电荷数 $Z$ |
| 反应能垒 | `generation_ev`、`hopping_ev`、`release_ev`、`recombination_ev` | 生成、迁移、电极释放与复合弛豫能垒 |
| 场增强与扩径 | `generation_alpha_m`、`hopping_alpha_m`、`release_gamma`、`radial_shell_m`、`radial_field_scale` | 场致势垒降低、电压增强释放、径向扩径尺度与闭合后径向场缩放 $s_r$ |
| 传导 | `conductivity_s_m`、`conduction_ev`、`hopping_density_a_m2`、`hopping_length_m`、`hopping_voltage_v` | 金属细丝电导 $\sigma(T)$ 与间隙 hopping 传导 $J(x, V_{\text{gap}})$ |
| 热与电路 | `ambient_k`、`thermal_k_w`、`series_ohm`、`parallel_ohm`、`TransientOptions.thermal_time_s`、`TransientOptions.pad_capacitance_f` | 环境温度、有效热阻、串/并联电阻、热弛豫时间与端子有效电容 |
| 极性与保护 | `set_polarity`、`temperature_limit_k` | SET 极性约定与温度保护上限 |

## 5. 已采纳拟合结果

三类实验均共用未改动的 `rram_model.py` 方程与 `variable-cap` 参数化，所有已采纳产物保存在本地 `output/` 目录。

### 5.1 DC I–V（2026-12-02，[`output/dc/`](output/dc/summary.md)）

清单见 [`output/dc/accepted_manifest.json`](output/dc/accepted_manifest.json)，统一配置见 [`configs/dc_cycle1_unified.json`](configs/dc_cycle1_unified.json)。

| 区域 | 行区间 | 点数 | 线性 RMSE (µA) | 均值偏差 (µA) | `asinh(1 µA)` RMSE |
|---|---|---:|---:|---:|---:|
| 全周期 `full_cycle` | `[0, 404)` | 404 | **35.48** | −6.81 | **0.1012** |
| 正偏 HRS `positive_hrs` | `[0, 44)` | 44 | **0.54** | −0.02 | **0.0480** |
| SET 过渡 `set_transition` | `[35, 55)` | 20 | **0.56** | +0.29 | **0.0226** |
| 限流平台 `compliance_plateau` | `[44, 168)` | 124 | **27.26** | −20.47 | 0.0278 |
| 未限流 LRS `unclamped_lrs` | `[168, 250)` | 82 | **29.08** | −2.70 | 0.0635 |
| RESET 过渡 `reset_transition` | `[250, 304)` | 54 | **79.99** | −2.28 | 0.2212 |
| 返回 HRS `return_hrs` | `[304, 404)` | 100 | **3.94** | +1.33 | **0.0986** |

- 最大绝对误差 `163.05 µA`，触边参数 `无`，固定参数 4×/16× 细化通过（16× 电流 RMS 变化 `4.48×10⁻¹¹ A`，限流标记变化 `0`），重放误差 `0.0 A`。
- 提取状态：$w_0 = 5.80\text{ nm}$，$w: 0.80 \to 5.80\text{ nm}$，$x: 1.602 \to 0.000 \to 1.263 \to 1.313\text{ nm}$，$T_{\max} = 660.9\text{ K}$，$R_{\text{th}} = 5.37\times 10^5\text{ K/W}$，$V_T = 0.536\text{ V}$。

### 5.2 单周期 HiRes Pulse（2026-11-27，[`output/pulse/`](output/pulse/summary.md)）

清单见 [`output/pulse/accepted_manifest.json`](output/pulse/accepted_manifest.json)，统一配置见 [`configs/pulse_variable_cap_unified.json`](configs/pulse_variable_cap_unified.json)。全部 8 组通过双网格 READ ±5% 门槛。

| 脉宽 | LRS READ | HRS READ | SET 峰 | RESET 峰 | 双网格 READ | LRS / HRS 包络 | 全量 RMSE (µA) | $w_0$ / $w_{\max}$ / $s_r$ | HRS 闭合 |
|---|---:|---:|---:|---:|---|---:|---:|---|---|
| 500 ns | −0.04% | +0.16% | −4.41% | +13.43% | 是 | −5.3% / −26.4% | 117.2 | 1.69 / 5.71 nm / 1.19 | 无 |
| 200 ns | +0.00% | −0.31% | −0.81% | −0.73% | 是 | +11.9% / −30.7% | 66.1 | 2.48 / 5.00 nm / 1.00 | 无 |
| 100 ns | +1.14% | −1.72% | −17.27% | +1.20% | 是 | −18.6% / −44.9% | 63.6 | 1.69 / 5.67 nm / 1.08 | 无 |
| 20 ns | +0.35% | −0.05% | −11.20% | +1.79% | 是 | −7.9% / −4.9% | 69.2 | 3.55 / 5.08 nm / 1.61 | 无 |
| 10 ns | −0.60% | +0.00% | −4.21% | +4.10% | 是 | −4.9% / +25.5% | 67.7 | 2.51 / 5.00 nm / 1.06 | 3.315 µs |
| 5 ns | +0.08% | −0.29% | −33.58% | +12.90% | 是 | −7.9% / −17.7% | 45.2 | 3.06 / 5.00 nm / 1.00 | 无 |
| 2 ns | +4.00% | −1.27% | −14.67% | +10.60% | 是 | −19.4% / −14.7% | 37.8 | 1.63 / 5.00 nm / 1.01 | 3.000 µs |
| 1 ns | +4.02% | −2.61% | −8.87% | +2.38% | 是 | +10.1% / −13.1% | 32.8 | 2.47 / 5.04 nm / 1.00 | 3.000 µs |

### 5.3 多脉冲 LTP/LTD（2026-12-02，[`output/ltp_ltd/`](output/ltp_ltd/summary.md)）

清单见 [`output/ltp_ltd/accepted_manifest.json`](output/ltp_ltd/accepted_manifest.json)，统一配置见 [`configs/ltp_ltd_unified.json`](configs/ltp_ltd_unified.json)。

| 指标 / 提取物理量 | `100 ns`（`11 SET + 10 RESET`，实测 `Vdut`） | `1 ns`（`1000 SET + 1000 RESET`，`+1.2/−1.3 V`） |
|---|---:|---:|
| 全量 / 清洁归一化 RMSE | `10.50%` / **`10.50%`** | `4.50%` / **`3.05%`** |
| 中位绝对相对误差 / 清洁 MARE | **`5.93%`** / `6.09%` | **`2.82%`** / **`3.49%`** |
| LTP 中点弯曲度（预测 / 实测） | `+20.1%` / `+30.8%` | **`+11.3%`** / **`+10.7%`** |
| LTD 中点弯曲度（预测 / 实测） | `−29.0%` / `−41.9%` | **`−13.3%`** / **`−14.3%`** |
| 残余细丝直径上限 $w_0$ | **`5.65 nm`** | **`13.94 nm`** |
| 绝缘间隙 $x(P)$（初 → SET 末 → 终） | **`0.748 → 0.000 → 1.002 nm`** | **`0.006 → 0.000 → 0.102 nm`** |
| 有效细丝直径 $w(P)$（初 → SET 末 → 终） | **`0.90 → 1.97 → 1.97 nm`** | **`1.89 → 5.51 → 5.51 nm`** |
| 写入峰温 $T_{\text{peak}}$（LTP / LTD） | **`363.9 K` / `407.8 K`** | **`334.1 K` / `339.9 K`** |
| 数值收敛（减半步长/容差） | 通过（`max_ratio = 0.191 ≤ 1.0`） | 通过（`max_ratio = 0.217 ≤ 1.0`） |
