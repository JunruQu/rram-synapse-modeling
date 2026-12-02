# RRAM Synapse Modeling

## 1. 仓库简介

本仓库以Huang等人2013年IEEE TED论文 *A Physics-Based Compact Model of Metal-Oxide-Based RRAM DC and AC Operations* 为基础(PengHuang_RRAM_Model.pdf)，建立氧化物RRAM的确定性物理紧凑模型，处理DC I–V、单周期Pulse和多脉冲LTP/LTD。

三类实验共用器件方程，但各自具有加压协议、初态、观测方式和校准参数。目标是解释与复现实验中的电流、READ电导及模型状态演化。

Python 3.11+，依赖由 `pyproject.toml` 和 `uv.lock` 管理，使用 `uv sync --group dev` 安装。

## 2. RRAM模型参数介绍及物理假设

### 2.1 状态、观测量与单位

| 量 | 代码表示 | 单位 | 含义 |
|---|---|---|---|
| x | `State.x_m` | m | 细丝轴向绝缘间隙；x=0表示接通 |
| w | `State.w_m` | m | 新生/有效导电细丝的**直径** |
| x0 | `State.x0_m` | m | 断裂区域历史尺度；RESET扩大间隙时可增长，SET时保留 |
| T | `OperatingPoint.temperature_k` | K | 模型局部温度；瞬态中连续演化 |
| G | READ观测计算 | S | 指定READ窗口的平均电流/平均器件电压 |

状态满足 `0 ≤ x ≤ x0 ≤ thickness_m`，直径限制在 `seed_diameter_m` 和 `filament_max_m` 之间。内部采用m/A/V/s/K；能垒以eV输入，与 `KB_EV` 配合使用。绘图中的nm、μA、μS、ns仅为单位换算。

### 2.2 器件与观测参数

以下为 `rram_model.Parameters` 和 `TransientOptions` 的参数分组。各条件的实际数值、初态、拟合边界和固定项以对应输出的JSON配置为准。

| 分组 | 参数与单位 | 物理作用 |
|---|---|---|
| 几何 | `thickness_m`、`filament_max_m`、`seed_diameter_m`（m） | 氧化层厚度、残余细丝直径/有效直径上界、合法直径下界 |
| 原子尺度 | `atomic_step_m`（m）、`attempt_hz`（Hz）、`charge_number`（无量纲） | 跳跃步长、速率前因子、氧离子电荷数绝对值 |
| 反应能垒 | `generation_ev`、`hopping_ev`、`release_ev`、`recombination_ev`（eV） | 空位生成、离子迁移、电极释放及复合弛豫；影响SET/RESET动力学 |
| 场增强与扩径 | `generation_alpha_m`、`hopping_alpha_m`、`radial_shell_m`（m）；`release_gamma`、`radial_field_scale`（无量纲） | 生成/迁移的场致能垒降低、径向生成尺度、电压增强的离子释放；`radial_field_scale`（默认 1）为候选扩展，仅增强闭合后扩径的局部场 |
| 金属传导 | `conductivity_s_m`（S/m）、`conduction_ev`（eV） | 电导率前因子及温度依赖；公式为 `σ=σ0 exp(E_AC/(kBT))`，指数为正号 |
| 间隙hopping传导 | `hopping_density_a_m2`（A/m²）、`hopping_length_m`（m）、`hopping_voltage_v`（V） | `J=J0 exp(−x/x_T) sinh(V_gap/V_T)`；电流还需乘有效面积 |
| 热 | `ambient_k`（K）、`thermal_k_w`（K/W）；`TransientOptions.thermal_time_s`（s） | 环境温度、有效热阻及热弛豫时间；时间常数为零时采用准静态热近似 |
| 电路 | `series_ohm`、`parallel_ohm`（Ω）；`TransientOptions.pad_capacitance_f`（F） | 外部总串联电阻、可选并联漏电阻、端子有效电容；并联电阻为None表示开路 |
| 方向与保护 | `set_polarity`、`temperature_limit_k`（K） | SET极性约定及数值/适用性温度保护 |
| 测量响应 | Pulse保存配置中的响应时间、观测延迟、积分时间等 | 描述测量通道，对应观测模型 |

面积与电导率/电流密度、频率与能垒、初始间隙与hopping衰减尺度、热参数与反应速率存在相关性。

### 2.3 物理假设与模型边界

- 以近似圆柱形细丝及连续反应速率描述开关，不模拟单离子随机事件。SET先缩小间隙，闭合后可扩径；RESET主要通过间隙演化降导，没有额外经验缩径窗口或逐周期参数。
- 主支路包含残余金属段及新生细丝/间隙，另有背景hopping路径。背景路径、历史尺度x0及亚原子间隙的处理属于工程闭合假设。
- 间隙未闭合时使用实际间隙压降计算局部场；闭合后改用内部电压与历史/原子尺度计算，避免除以零。x小于原子步长时采用连续接触闭合，详见代码注释。
- DC准静态温升由开关元件导电耗散决定；瞬态采用有限热弛豫，断电后连续冷却。外部接触电阻、可选并联漏电阻的耗散及电容充电功率不计入局部细丝焦耳热。
- 导电、电容电流与通道响应分开；有效端子电容概括电极/夹具。HiRes使用器件端差分电压驱动，不额外求解发生器输出电路。

详细公式、论文原式与扩展的区别见 [MODEL_NOTES.md](MODEL_NOTES.md) 和 `rram_model.py` 中文注释。

## 3. RRAM仿真优化算法

### 3.1 前向求解

给定输入电压、初态和参数，求解电流、内部压降及温度，并积分x、w、x0。DC限流通过降低实际器件端电压实现；瞬态保留热历史，连续执行WRITE、READ、冷却和SET→RESET连接。

状态积分采用带误差控制和边界投影的Heun方法，自动调整步长。瞬态热弛豫在积分中处理，零偏段解析冷却；场辅助速率限制有效能垒大于等于零。求解失败显式报告。

### 3.2 三类校准

| 任务 | 目标与优化方法 |
|---|---|
| DC | 有界最小二乘；线性电流与有符号asinh残差按窗口组合。分阶段配方依次校准HRS传导、SET动力学、LRS传导、RESET动力学及条件联合目标，可使用初值筛选和差分进化全局搜索。对正值参数采用对数坐标，SET可用参考场有效能垒坐标减轻退化；精确设置见配置 |
| Pulse | 当前统一流程为 `fit_pulse.py edge-joint --joint-config configs/pulse_variable_cap_unified.json`（`--set-variant variable-cap` + `--edge-objective read-edge-first`）：全部八组共用 20 维可变直径电热模型与有界 `least_squares`（按参数边界跨度定义的有限差分 Jacobian，每组 `max_nfev=60`）；先由 SET/RESET 上升沿估计并固定统一电流时移，再以**消除 HRS READ 末端读穿跳变与保证响应波形正确**为最优先——`read` 阶段（最多 30 次评价）联合约束 LRS/HRS 均值、4 段 HRS / 2 段 LRS 子窗均值、线性 HRS 波形、>10% 包络超调罚项、HRS 间隙连续稳定项、四段 READ 上升/下降沿及 100 µS 初态电导软约束；仅当双网格 HRS 包络超调 `≤ +20%` 且两项 READ 均值均在 ±5% 内才进入 `refine` 细化写入峰（超界回退）。另保留 `read-first`/`standard`/`fall-aware`/`weighted-mse` 对照目标及旧 `fit`/`fit-batch` 流程 |
| LTP/LTD | 当前统一流程为 `fit_ltp.py --joint-config configs/ltp_ltd_unified.json --input data --output tmp/<run>`：采用 14 维 `variable-cap` 可变直径电热模型与有界 `least_squares`（按参数边界跨度定义的有限差分 Jacobian，`x_scale=jac`）。`100 ns`（`11 SET + 10 RESET`）直接按实测 `Vdut=Vforce-Vsense` 保形驱动；`1 ns`（`1000 SET + 1000 RESET`）写入段采用标称 `+1.2/−1.3 V` 梯形扣除实测 `Vsense`、READ 段采用实测 `Vdut`。目标函数 `read_curve_residual` 组合全量逐脉冲 READ 残差、20 桶分段中位、首末与 `15%/25%/50%/75%/90%/97%` 分位锚点及读扰动护栏；`1 ns` 开启分阶段 11 点局部中位窗 RTN 毛刺剔除（`>50 µS`）与清洁点 L2 损失（`loss="linear"`），`100 ns` 沿用 `soft_l1`。另保留旧 `--unified` 兼容入口 |

`fit_ltp.py --joint-config` 由配置声明每组预算（`100 ns` `max_nfev=60`，`1 ns` `max_nfev=35`）、`ftol=xtol=1e-4`、并强制执行固定参数减半步长/容差的多级数值收敛检验（同时校验 `G, x, x0, w, T_read, T_peak`）。DC/Pulse 采用各自保存配方与预算。优化器 `success` 或达到评价上限只说明数值终止状态。

### 3.3 验证与候选运行

固定参数细化步长、网格和容差，使用相同测点、READ窗口及误差定义比较；分别记录拟合误差、数值变化和独立预测结果。物理/求解器修改还要核对公式极限、状态边界、连续性、电热/电容守恒及冷却。

```bash
uv run pytest
uvx --from ruff==0.16.10 ruff check .
uvx --from ruff==0.16.10 ruff format --check .
```

新运行写入仓库下独立的 `tmp/` 候选目录（`edge-joint` 强制要求 `--output` 位于 `tmp/` 下）。当前工作区可用以下命令重放带符号 DC 候选，或基于固定统一配置复现全部八组（或单组）Pulse 拟合：

```bash
uv run python fit_dc.py simulate tmp/dc-signed-IB6kHo/results/config_used.json \
  --output tmp/dc-replay
uv run python fit_pulse.py edge-joint \
  --joint-config configs/pulse_variable_cap_unified.json \
  --input data --output tmp/pulse-candidate
uv run python fit_pulse.py edge-joint \
  --joint-config configs/pulse_variable_cap_unified.json \
  --input data --dataset pulse_iv_500ns_HiRes.csv \
  --output tmp/pulse-500ns-candidate
uv run python fit_ltp.py \
  --joint-config configs/ltp_ltd_unified.json \
  --input data --output tmp/ltp-candidate
```

上述 `--joint-config` 入口直接读取平铺在 `data/` 下的原始 CSV，并强制候选输出位于 `tmp/` 下；旧 `fit_ltp.py --unified` 入口仍保留兼容（默认读取 `data/ltp_ltd/`）。注意 `.gitignore` 忽略 `output/` 与 `tmp/`，但**不忽略** `outputs/`；`fit_dc.py demo` 默认写入 `outputs/demo`，旧 Pulse `fit-batch` 会写入和清理 `outputs/pulse/`，`fit_ltp.py` 未传 `--output` 时默认写入 `outputs/ltp_ltd_hires/`，独立 LTP 重放入口固定写入 `outputs/ltp_ltd_simulate/`，执行前请核对实际写入路径。

## 4. 仓库目录和功能

### 4.1 Python脚本与对应输出

| 脚本 | 功能 | 当前对应的结果或产物 |
|---|---|---|
| `rram_model.py` | 共同器件方程、DC/瞬态前向求解器；由其他脚本调用 | 无独立默认输出，支撑全部仿真 |
| `fit_dc.py` | `simulate`固定参数仿真、`fit`校准、`validate`数值细化、`demo`合成示例 | 带符号 DC 候选位于 `tmp/dc-signed-IB6kHo/`；新任务通过 `--output` 导出结果 |
| `fit_pulse.py` | `prepare` 转换数据，`edge-joint` 运行当前候选校准，`fit`、`fit-batch` 和 `validate` 支持旧流程；默认 `--input data/pulse`（平铺目录需传 `--input data`） | 当前候选写入 `tmp/`，已采纳结果见第 5 节 |
| `fit_pulse_joint.py` | HiRes 上升沿对齐、READ 优先与对照目标、SET 变体、候选筛选与双网格复核；强制输出位于 `tmp/` | 由 `fit_pulse.py edge-joint` 调用 |
| `fit_ltp.py` | 准备 100/1 ns 数据，重建实测/标称驱动、14 维 `variable-cap` 逐脉冲 READ 校准、RTN 去毛刺、物理状态（$x, x_0, w, w_0, T$）提取与多级数值收敛校验 | 统一 `--joint-config` 候选写入 `tmp/`，已采纳结果见第 6 节；旧入口默认写入 `outputs/ltp_ltd_hires/` |
| `simulate_ltp_independent.py` | 读取 100/1 ns LTP 最终参数，按缩短协议（10/1000 周期每阶段）预测 x/w/G/T 及周期峰温，并细化对照 | 固定写入 `outputs/ltp_ltd_simulate/`；读取 `outputs/ltp_ltd_hires/` |
| `tests/test_model.py` | 器件公式、物理极限及基础求解 | 只产生测试报告/缓存 |
| `tests/test_fit.py` | DC 数据、优化和 CLI | 同上 |
| `tests/test_transient.py` | 瞬态、电热/电容、Pulse数据与采纳Pulse重放 | 同上 |
| `tests/test_pulse_joint.py` | Pulse 上升沿、目标分区和双网格 READ 筛选 | 同上 |
| `tests/test_ltp_data.py` | LTP换算、READ目标、暖启动和两组CLI | 同上 |
| `tests/test_ltp.py` | LTP的SET→RESET几何和温度连续性 | 同上 |
| `tests/test_simulate_ltp_independent.py` | 固定参数仿真的READ观测定义 | 同上 |

### 4.2 输入、配置与说明文件

`data/`、`output/`、`tmp/` 与 `*.pdf` 由 `.gitignore` 忽略，仅保存于本地工作区。常见文件含义如下，具体以各目录实际内容为准。

| 路径 | 类型与用途 |
|---|---|
| `data/dc_iv_cycle1.csv` | DC 原始输入，含表头，404 点扫描 |
| `data/pulse_iv_*_HiRes.csv` | 八组单周期 HiRes 原始输入（1/2/5/10/20/100/200/500 ns），含表头，每组 25,000 点 |
| `data/ltp_ltd_100ns.csv`、`data/ltp_ltd_1ns.csv` | 两组多脉冲 LTP/LTD 原始输入（无表头三列） |
| `configs/dc_cycle1_balanced.json` | DC 分阶段校准配方（配置内数据集路径为 `../data/dc/prepared/cycle1_prepared.csv`，直接运行前需按需准备或调整路径） |
| `configs/pulse_variable_cap_unified.json` | 当前 Pulse 统一校准固定配置（`variable-cap` + `read-edge-first`，拟合前声明全部八组的初值坐标、上下界与积分网格） |
| `configs/accepted_pulse_fits.json` | 旧 Pulse 批次配方，也提供未指定 `--joint-config` 时 `edge-joint` 的各脉宽积分网格 |
| `configs/pulse_reproduction_report.json` | 旧 Pulse 批次重放记录 |
| `configs/ltp_ltd_unified.json` | 当前 LTP/LTD 统一校准固定配置（`100 ns` 实测驱动 + `1 ns` 清洁点 L2 宽界低热阻 `release` 控速） |
| `configs/ltp_ltd_hires.json` | 旧版 100/1 ns LTP 自含暖启动及热/电容选项（供旧 `--unified` 兼容） |
| `MODEL_NOTES.md` | 模型公式、假设和适用范围 |
| `AGENTS.md`、`DEBUG_HISTORY.log` | 贡献约定与历史调试记录 |
| `pyproject.toml`、`uv.lock` | Python依赖及测试/Ruff配置 |

DC使用SET过程1mA限流，RESET过程不限流。
HiRes和ltp-ltd统一使用已扣除50 Ω压降、不限流。
DC（`time_s,terminal_v,measured_a`）和 HiRes（`time_s,voltage_v,measured_a`）三列数据分别为时间、RRAM 两端电压差、RRAM 响应电流。
ltp-ltd 无表头三列数据分别为时间、force 电压和 sense 电压；RRAM 电压和电流分别计算为 `V = Vforce - Vsense`，`I = Vsense / 50 Ω`。

### 4.3 输出文件含义

`output/` 保存本地已采纳结果，包括单周期 Pulse（`output/pulse/`，清单见 `output/pulse/accepted_manifest.json`）与多脉冲 LTP/LTD（`output/ltp_ltd/`，清单见 `output/ltp_ltd/accepted_manifest.json`）；DC 参考参数见 `output/pulse/dc_reference_parameters.json`。新候选和实验对照写入独立的 `tmp/` 子目录。全量测试会在本地采纳清单存在时重放八组 Pulse，并核对原始数据校验值和双网格预测。

| 文件 | 含义 |
|---|---|
| `parameters.json`、`initial_state.json`、`transient_options.json` | 器件参数、初态、热/电容选项；有些任务将这些合并在运行配置中 |
| `config_used.json`、`fit_config.json`、`initial_coordinates.json` | 自含运行/校准配置、输入来源、求解或观测设置及初始/最终坐标 |
| `alignment.json` | `edge-joint` 由 SET/RESET 上升沿估计的固定电流时移与残余时差审计 |
| `prediction.csv` | 与实测点对应的预测，或逐READ的x/w/G/T预测，列定义见文件头 |
| `trajectory.csv` | 完整协议的连续输出节点与状态 |
| `report.json`、`summary.json`、`summary.md` | 拟合误差、终止原因、参数来源、接受/数值检查或跨组汇总 |
| `numerical_validation.json`、JSON内的 `numerical_checks` | 固定参数数值细化记录，与拟合质量分开 |
| `audit.json`、`prepared.csv`、`reads.csv` | 数据来源、转换副本、原实验READ提取 |
| `seed_screen.json` | 初始直径候选及其目标代价 |
| `comparison.png`、`fit.png`、`states.png` | 曲线比较、READ拟合或状态图 |

## 5. 已采纳的 Pulse 统一可变直径拟合（2026-11-27）

八组 HiRes Pulse 的已采纳结果保存在本地工作区 [`output/pulse/`](output/pulse/summary.md)（已列入 `.gitignore`）。[采纳清单](output/pulse/accepted_manifest.json) 记录各组结果、源数据 SHA-256、固定配置校验值、代码校验值与参考参数。每组包含参数 JSON、自含拟合配置、初始坐标、对比图、实测与预测电流 CSV、状态轨迹、上升沿对齐审计和数值细化报告。

本批全部八组严格使用同一套模型（`variable-cap` 20 维可变直径）、求解器、优化算法与 HRS 形状优先目标函数（`read-edge-first`），统一复现入口为 `fit_pulse.py edge-joint --joint-config configs/pulse_variable_cap_unified.json --input data --output tmp/<run>`。各组固定初值与参数上下界在拟合前写入 [`configs/pulse_variable_cap_unified.json`](configs/pulse_variable_cap_unified.json)（其中 500 ns 放宽 `filament_max_nm` 上界至 15 nm，其余为 8 nm）。详细物理诊断（500/20 ns 读扰动跳变机理）、目标函数演进与初值筛选过程见 [`DEBUG_HISTORY.log`](DEBUG_HISTORY.log)。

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

**全部八组（8/8）通过双网格 READ ±5% 门槛**，其中 `500 ns` 与 `20 ns` 彻底消除了此前 HRS READ 末端的假 SET 读穿跳变（`20 ns` 两段 READ 包络均进入 ±10%），`200 ns` 与 `10 ns` 的四项幅值误差均在 ±5% 内。除 `20 ns` 外，其余组的 HRS READ 包络或写入峰值仍有一定局部波形残差，各组参数属于脉宽条件校准值。

`configs/accepted_pulse_fits.json` 与 `configs/pulse_reproduction_report.json` 保留旧批次配方和记录。本批已采纳结果以 `output/pulse/accepted_manifest.json` 及 `configs/pulse_variable_cap_unified.json` 为准。

## 6. 已采纳的 LTP/LTD 统一逐脉冲 READ 拟合（2026-12-02）

两组多脉冲 LTP/LTD（`100 ns` 与 `1 ns`）的已采纳结果保存在本地工作区 [`output/ltp_ltd/`](output/ltp_ltd/summary.md)（已列入 `.gitignore`）。[采纳清单](output/ltp_ltd/accepted_manifest.json) 记录源 CSV SHA-256、统一配置与代码校验值、全部精度与非线性度指标、逐脉冲物理状态汇总及数值收敛结果；每组目录包含 `parameters.json`、`initial_state.json`、`fit_config.json`、`prediction.csv`（逐脉冲 `G, x, x0, w, w0, T_read, T_peak, T_end`）、`trajectory.csv`、`fit.png`、`states.png`、`reads.csv`、`audit.json` 与 `report.json`。

本批严格复用未改动的 `rram_model.py` 方程与 14 维 `variable-cap` 参数化，由统一配置文件 [`configs/ltp_ltd_unified.json`](configs/ltp_ltd_unified.json) 单命令复现：
`uv run python fit_ltp.py --joint-config configs/ltp_ltd_unified.json --input data --output tmp/<run>`。

| 指标 / 提取物理量 | `100 ns`（`11 SET + 10 RESET`，实测 `Vdut`） | `1 ns`（`1000 SET + 1000 RESET`，`+1.2/−1.3 V`） |
|---|---:|---:|
| 目标与损失 | 全量逐脉冲 + 分位锚点（`soft_l1`） | 剔除 40 个 RTN 毛刺 + 清洁点 L2（`linear`）+ 宽物理边界 |
| 全量 / 清洁归一化 RMSE | `10.50%` / **`10.50%`** | `4.50%` / **`3.05%`**（实测清洁噪声下限 `1.99%`） |
| 中位绝对相对误差 / 清洁 MARE | **`5.93%`** / `6.09%` | **`2.82%`** / **`3.49%`** |
| LTP 中点弯曲度（预测 / 实测） | `+20.1%` / `+30.8%` | **`+11.3%`** / **`+10.7%`**（偏差 `0.6 pp`） |
| LTD 中点弯曲度（预测 / 实测） | `−29.0%` / `−41.9%` | **`−13.3%`** / **`−14.3%`**（偏差 `1.0 pp`） |
| 残余细丝直径上限 $w_0$ | **`5.65 nm`** | **`13.94 nm`** |
| 绝缘间隙 $x(P)$（初 → SET 末 → 终） | **`0.748 → 0.000 → 1.002 nm`** | **`0.006 → 0.000 → 0.102 nm`**（全程 `< 0.25 nm` 无折点） |
| 历史断裂尺度 $x_0(P)$（初 → 终） | **`1.000 → 1.002 nm`** | **`1.000 → 1.000 nm`** |
| 有效细丝直径 $w(P)$（初 → SET 末 → 终） | **`0.90 → 1.97 → 1.97 nm`** | **`1.89 → 5.51 → 5.51 nm`** |
| 写入峰温 $T_{\text{peak}}$（LTP / LTD） | **`363.9 K` / `407.8 K`** | **`334.1 K` / `339.9 K`** |
| 最高 READ 温度 / 周期末温度 | `310.6 K` / `300.0 K` | `304.7 K` / `300.0 K`（无脉冲间热累积） |
| 数值收敛（减半步长/容差） | 通过（`max_ratio = 0.191 ≤ 1.0`） | 通过（`max_ratio = 0.217 ≤ 1.0`） |

`100 ns` 独立对比实测写入电流仍存在系统偏差（未纳入拟合目标），说明仅凭 $G(P)$ 存在面积/电导率/热阻条件退化；提取的 $x, x_0, w, w_0, T$ 属于给定驱动协议下的条件校准值。

## 7. Pulse 与 LTP/LTD 校准方法学与成功经验总结

以下汇总单周期 HiRes Pulse（8 脉宽）与连续多脉冲 LTP/LTD（`100 ns` / `1 ns`）校准中经验证有效的物理假设、数学算法与工程步骤，供后续器件扩展复用（详细调试历程见 [`DEBUG_HISTORY.log`](DEBUG_HISTORY.log)）。

### 7.1 经验证的物理假设与失败反例

- **统一 `variable-cap` 可变直径与径向场缩放**：固定 `w_max = 5 nm` 会人为截断宽脉冲或长序列扩径；将 `filament_max_m`（$w_0$）、`initial_diameter_m`、`radial_shell_m` 与 `radial_field_scale`（$s_r$）纳入统一参数化后，单周期与多脉冲均能不修改底层物理方程即覆盖完整阻态动态范围。
- **单周期 Pulse 的 HRS READ 跳变本质是读扰动假 SET，而非热失控**：当 $V_T$ 触近 1 V 上界时，模型被迫用过窄 RESET 间隙（`0.32–0.38 nm`）凑出 HRS 电流，叠加偏大 $\alpha_a$ 在 `+0.4 V` 读压下将有效生成能垒压低至 `< 0.5 eV`，导致 500 ns 读窗末端雪崩闭合。通过降低 $V_T$、提高 $J_0$ 保留更宽间隙并约束读窗内间隙不收缩，彻底消除 `500 ns` 与 `20 ns` 假跳变。
- **LTP 渐进更新的物理机制是“早期闭合 + 渐进扩径”，而非“高能垒慢闭合”**：固定 `2.5 nm` 粗细丝配合高 $E_a$ 会产生“延迟突变后长平台”，违背实测渐进曲线；从薄初始细丝（`w_init ≈ 0.9–1.9 nm`）闭合后径向渐进扩径可自然复现平滑凹型/近线性 LTP。
- **1 ns LTD 线性度的核心控制机制是“低热阻 + 电压辅助 `release` 控速 + 避开 `x = a` 分段拐点”**：
  - 高热阻（`R_th ≈ 200 kK/W`）+ 复合瓶颈（`E_r ≥ 0.4 eV`）在 LTD 中随电导下降冷却 ~30 K，使 `dx/dP` 骤降 ~3 倍，与双曲型 $G(x)$ 叠加产生严重过弯（`mid_bow = −24.1%`）与尾翘；
  - 放宽上下界转入低热阻（`R_th ≈ 45 kK/W`）+ 电压辅助电极释放控速（`E_i = 2.05 eV`, `γ = 0.624`, `E_r = 0.30 eV`）后，LTD 中电导下降带动串联压降减小、内电压 $U$ 上升，正反馈补偿 $G(x)$ 衰减，将 LTD 弯曲度从 `−24.1%` 精准拉正至 `−13.3%`（实测 `−14.3%`）；
  - 保持终态间隙 $x_{\text{end}} = 0.102\text{ nm} < a = 0.25\text{ nm}$ 避开了 `rram_model.py` 中 `min(1, x/a)` 亚原子接触闭合的分段角点，彻底消除折痕。

### 7.2 数学算法与目标函数要点

1. **观测端解耦与守恒离散**：HiRes Pulse 先由 SET/RESET 上升沿估计并固定统一电流时移，再按分段电压精确推进守恒电容电流 $C\Delta V$（不计入细丝焦耳热），避免将通道延迟或电容尖峰误归因于本征开关。
2. **反抵消的形状优先目标**：仅优化平台均值会纵容“前低后跳”互相抵消（Pulse `read-first`），仅用 `soft_l1` 会弱化中段弯曲与末段尾部的梯度（LTP `1 ns`）。改用子窗口均值 + 线性波形 + 超调罚项 + 四段边沿（Pulse `read-edge-first`）以及分阶段 11 点局部中位窗剔除 RTN 瞬时毛刺 + 清洁点 L2 + 多分位锚点（LTP `1 ns`），使优化器梯度与视觉形态一致。
3. **跨量级数值稳定性**：对正定跨量级参数（$\sigma_0, J_0, R_{\text{th}}$）使用对数坐标，有限差分 Jacobian 步长按参数上下界跨度比例缩放（并配合 `x_scale="jac"`），防止 eV 能垒与 nm 几何在同一相对步长下失衡。
4. **独立于拟合的数值验收**：绝不把 `least_squares` 的 `success`/`xtol` 等同于物理或数值收敛；所有候选必须通过固定参数减半步长与容差（`rtol, atol_m, max_step_s`）重放，且直接核对 `fit.png`/`states.png` 轨迹形态、触边情况与原始 CSV SHA-256。

### 7.3 可复用的标准校准步骤

1. **原始数据审计与保形驱动重建**：核对 SHA-256、脉冲计数、极性与采样率；高分辨写入（Pulse / `100 ns` LTP）直接用实测 `Vdut` 驱动，欠采样窄写入（`1 ns` LTP）用标称梯形扣实测 `Vsense` 并在 READ 段回用实测 `Vdut`。
2. **低成本物理前向初值筛选**：由于电热开关强非线性、多局部极小，先沿物理控速流形（如恒定速率线 $E_i - Z\gamma U \approx \text{const}$ 或 $(J_0, V_T, R_{\text{th}})$ 网格）做 10–50 次单次前向评价，在进入优化前即锁定无假跳变、无折点、端态与弯曲度接近实测的内点初值。
3. **有界局部优化与可视化诊断**：从筛选初值运行有界 `least_squares`，同时检查逐点相对误差分布、中点弯曲度、状态轨迹（$x, w, T$）与触边参数；若发现局部折点或跳变，回到物理机理换盆地而非盲目加权。
4. **固定配置单命令复现与清单归档**：将最终初值、上下界与目标参数固化进 `configs/*_unified.json`，单命令从零复现通过全部数值收敛与单元测试后，归档至 `output/` 并生成含源码/配置/数据 SHA-256 的 `accepted_manifest.json`，最后清理 `tmp/` 试错目录。
