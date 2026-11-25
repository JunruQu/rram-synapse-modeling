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
| 场增强与扩径 | `generation_alpha_m`、`hopping_alpha_m`、`radial_shell_m`（m）；`release_gamma`（无量纲） | 生成/迁移的场致能垒降低、径向生成尺度、电压增强的离子释放 |
| 金属传导 | `conductivity_s_m`（S/m）、`conduction_ev`（eV） | 电导率前因子及温度依赖；公式为 `σ=σ0 exp(E_AC/(kBT))`，指数为正号 |
| 间隙hopping传导 | `hopping_density_a_m2`（A/m²）、`hopping_length_m`（m）、`hopping_voltage_v`（V） | `J=J0 exp(−x/x_T) sinh(V_gap/V_T)`；电流还需乘有效面积 |
| 热 | `ambient_k`（K）、`thermal_k_w`（K/W）、`thermal_time_s`（s） | 环境温度、有效热阻及热弛豫时间；时间常数为零时采用准静态热近似 |
| 电路 | `series_ohm`、`parallel_ohm`（Ω）、`pad_capacitance_f`（F） | 外部总串联电阻、可选并联漏电阻、端子有效电容；并联电阻为None表示开路 |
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
| Pulse | 每条HiRes独立进行有界least-squares；波形目标按READ→RESET→SET优化，窄脉冲峰值目标先约束READ再强调SET/RESET峰值。使用按参数边界跨度定义的有限差分Jacobian；保留先前目标的接受规则，拒绝退化候选。初态电导、通道响应、电容与延迟可有软约束 |
| LTP/LTD | 每组独立有界least-squares，soft-L1损失、`f_scale=0.1`；筛选暖启动及多种初始直径后联合优化。完整积分所有周期，仅压缩READ残差：每阶段最多20个趋势窗口，并约束首末和早期READ |

LTP/LTD当前配方每组最多20次函数评价，`ftol=0.03`、`xtol=1e-4`、`diff_step=0.001`、`x_scale=jac`。DC/Pulse采用各自保存配方与预算。优化器success或达到评价上限只说明数值终止状态。

### 3.3 验证与候选运行

固定参数细化步长、网格和容差，使用相同测点、READ窗口及误差定义比较；分别记录拟合误差、数值变化和独立预测结果。物理/求解器修改还要核对公式极限、状态边界、连续性、电热/电容守恒及冷却。

```bash
uv run pytest
uvx --from ruff==0.16.10 ruff check .
uvx --from ruff==0.16.10 ruff format --check .
```

新运行写入仓库下独立的 `tmp/` 候选目录。当前工作区可用以下命令重放带符号 DC 候选，或从已采纳 Pulse 参数启动新的 20 ns 拟合。

```bash
uv run python fit_dc.py simulate tmp/dc-signed-IB6kHo/results/config_used.json \
  --output tmp/dc-replay
uv run python fit_pulse.py edge-joint --edge-objective read-first \
  --input data --dataset pulse_iv_20ns_HiRes.csv \
  --dc-reference output/pulse/dc_reference_parameters.json \
  --edge-seed-report output/pulse/20ns_hires/report.json \
  --max-nfev 45 --output tmp/pulse-candidate
```

LTP/LTD 拟合通过 `fit_ltp.py --unified --output tmp/ltp-candidate` 启动。入口从 `data/ltp_ltd/` 读取 CSV，本地平铺的测量文件需按该布局在运行目录准备。旧 Pulse `fit-batch` 会写入和清理 `outputs/pulse/`，独立 LTP 重放入口使用固定的 `outputs/ltp_ltd_simulate/`。执行前核对实际写入路径。

## 4. 仓库目录和功能

### 4.1 Python脚本与对应输出

| 脚本 | 功能 | 当前对应的结果或产物 |
|---|---|---|
| `rram_model.py` | 共同器件方程、DC/瞬态前向求解器；由其他脚本调用 | 无独立默认输出，支撑全部仿真 |
| `fit_dc.py` | `simulate`固定参数仿真、`fit`校准、`validate`数值细化、`demo`合成示例 | 带符号 DC 候选位于 `tmp/dc-signed-IB6kHo/`；新任务通过 `--output` 导出结果 |
| `fit_pulse.py` | `prepare` 转换数据，`edge-joint` 运行当前候选校准，`fit`、`fit-batch` 和 `validate` 支持旧流程 | 当前候选写入 `tmp/`，已采纳结果见第 5 节 |
| `fit_pulse_joint.py` | HiRes 上升沿对齐、READ 优先目标、候选筛选与双网格复核 | 由 `fit_pulse.py edge-joint` 调用 |
| `fit_ltp.py` | 准备100/1 ns数据，重建驱动、连续校准、数值对照及汇总 | 默认写入 `outputs/ltp_ltd_hires/`；新候选使用独立 `--output` |
| `simulate_ltp_independent.py` | 读取各组LTP最终参数，按缩短协议预测x/w/G/T及周期峰温，并细化对照 | 固定写入 `outputs/ltp_ltd_simulate/`；读取 `outputs/ltp_ltd_hires/` |
| `tests/test_model.py` | 器件公式、物理极限及基础求解 | 只产生测试报告/缓存 |
| `tests/test_fit.py` | DC 数据、优化和 CLI | 同上 |
| `tests/test_transient.py` | 瞬态、电热/电容、Pulse数据与采纳Pulse重放 | 同上 |
| `tests/test_pulse_joint.py` | Pulse 上升沿、目标分区和双网格 READ 筛选 | 同上 |
| `tests/test_ltp_data.py` | LTP换算、READ目标、暖启动和两组CLI | 同上 |
| `tests/test_ltp.py` | LTP的SET→RESET几何和温度连续性 | 同上 |
| `tests/test_simulate_ltp_independent.py` | 固定参数仿真的READ观测定义 | 同上 |

### 4.2 输入、配置与说明文件

`data/` 存放输入数据，常见文件含义如下，具体以各目录实际内容为准。

| 路径 | 类型与用途 |
|---|---|
| `data/dc_iv_cycle1.csv` | DC原始输入，404点扫描 |
| `data/pulse_iv_*_HiRes.csv` | 八组单周期原始输入 |
| `configs/dc_cycle1_balanced.json` | DC校准配方 |
| `configs/accepted_pulse_fits.json` | 旧 Pulse 批次配方，也提供当前拟合的各脉宽积分网格 |
| `configs/pulse_reproduction_report.json` | 旧 Pulse 批次重放记录 |
| `configs/ltp_ltd_hires.json` | 两组LTP自含暖启动及热/电容选项 |
| `MODEL_NOTES.md` | 模型公式、假设和适用范围 |
| `AGENTS.md`、`DEBUG_HISTORY.log` | 贡献约定与历史调试记录 |
| `pyproject.toml`、`uv.lock` | Python依赖及测试/Ruff配置 |

DC使用SET过程1mA限流，RESET过程不限流。
HiRes和ltp-ltd统一使用已扣除50 Ω压降、不限流。
DC和HiRes三列数据分别为时间，RRAM两端电压差，RRAM响应电流。
ltp-ltd三列数据分别为时间，force电压和sense电压。RRAM电压和电流分别计算为 `V = Vforce - Vsense`, `I = Vsense / 50 Ω`

### 4.3 输出文件含义

`output/` 保存已采纳结果，例如 `output/pulse/100ns_hires/`。新候选和实验对照写入独立的 `tmp/` 子目录。全量测试会在本地采纳清单存在时重放八组 Pulse，并核对原始数据校验值和双网格预测。

| 文件 | 含义 |
|---|---|
| `parameters.json`、`initial_state.json`、`transient_options.json` | 器件参数、初态、热/电容选项；有些任务将这些合并在运行配置中 |
| `config_used.json`、`fit_config.json` | 自含运行/校准配置、输入来源、求解或观测设置及最终坐标 |
| `prediction.csv` | 与实测点对应的预测，或逐READ的x/w/G/T预测，列定义见文件头 |
| `trajectory.csv` | 完整协议的连续输出节点与状态 |
| `report.json`、`summary.json`、`summary.md` | 拟合误差、终止原因、参数来源、接受/数值检查或跨组汇总 |
| `numerical_validation.json`、JSON内的 `numerical_checks` | 固定参数数值细化记录，与拟合质量分开 |
| `audit.json`、`prepared.csv`、`reads.csv` | 数据来源、转换副本、原实验READ提取 |
| `seed_screen.json` | 初始直径候选及其目标代价 |
| `comparison.png`、`fit.png`、`states.png` | 曲线比较、READ拟合或状态图 |

## 5. 已采纳的 Pulse READ 优先拟合（2026-11-25）

八组 HiRes Pulse 的已采纳结果保存在 [`output/pulse/`](output/pulse/summary.md)。[采纳清单](output/pulse/accepted_manifest.json) 记录各组结果、源数据 SHA-256、参考参数和候选来源。每组包含参数 JSON、拟合配置、对比图、实测与预测电流 CSV、状态轨迹、对齐审计和数值细化报告。11 个初值分支仍可在 [候选快照](tmp/pulse_read_first_candidate_2026-11-25/summary.md) 查阅。

本批拟合入口为 `fit_pulse.py edge-joint --edge-objective read-first`。每组用 SET/RESET 上升沿估计一个固定电流时移，沿用带符号 DC 参数作参考。先拟合两个 READ 平台的平均电流，只有原网格与减半网格上的两项误差都在 ±5% 内，才允许保留写入峰和 READ 波形的细化结果。100 ns 采用可调直径上限扩展，其余组采用固定 5 nm 上限。详细目标、模型假设和对照过程见 [`DEBUG_HISTORY.log`](DEBUG_HISTORY.log)。

六组通过双 READ 均值门槛，500 ns 和 20 ns 未通过。200 ns 和 10 ns 的四项幅值误差均在 ±5% 内。八组 HRS READ 包络均超出 ±10%，本批已采纳结果仍有局部波形偏差。

`configs/accepted_pulse_fits.json` 与 `configs/pulse_reproduction_report.json` 保留旧批次配方和记录。本批已采纳结果以 `output/pulse/accepted_manifest.json` 为准。
