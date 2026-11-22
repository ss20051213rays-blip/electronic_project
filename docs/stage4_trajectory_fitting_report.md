# 阶段四：三维抛体仿真、观测射线与重力约束拟合验收交付报告

> **报告版本**：v1.0 (2026-11-21)  
> **依据规范**：[`EE318_Tennis_Trajectory/docs/可执行任务清单.md`](../EE318_Tennis_Trajectory/docs/可执行任务清单.md) 阶段四全部实现顺序与验收准则  
> **测试环境**：macOS (Apple Silicon), Python 3.9.25 (`tennis` 环境), NumPy 2.0.2, OpenCV 5.0.0, PyTest 8.4.2（零 `scipy` 外部依赖）  
> **基准快照**：[`data/stage4_simulation_benchmark.json`](../data/stage4_simulation_benchmark.json)

---

## 1. 交付概览与产出清单

本阶段严格按照《可执行任务清单》阶段四 6 步实现顺序，在**不依赖实体相机**的并行条件下完成了全部相机投影仿真、去畸变观测射线生成、多帧重力约束最小二乘拟合、一阶协方差传播与 95% 置信椭圆估计、几何退化门禁、以及重力未知诊断拟合（步骤 6）的算法开发与仿真闭环验收。

| 模块 / 资产 | 核心功能与交付内容 | 存放路径 | 交付状态 |
|---|---|---|:---:|
| **相机几何与观测射线** | `CameraModel`（支持 `CalibrationManager` 加载与 `from_look_at` 构建）、`cv2.projectPoints` 投影与解析对照、跨 OpenCV 4.x/5.0 高精度迭代去畸变（`< 1e-15` 精度）、世界坐标单位观测射线 `ObservationRay` 与地面求交 | `EE318_Tennis_Trajectory/src/camera_geometry.py` | **已完成** |
| **三维抛体物理仿真器** | `ProjectileTruth` 解析弹道模型、`simulate_monocular_trajectory`（支持视角、观测时长、像素噪声、随机/连续漏检、时间戳抖动）、标准 4 视角测试相机组、阶段二标准 7 列 CSV 导出 | `EE318_Tennis_Trajectory/src/trajectory_simulator.py` | **已完成** |
| **重力约束轨迹拟合与诊断** | `GravityTrajectoryFitter`：线性射线垂距初值 + 纯 NumPy 解析雅可比 Levenberg-Marquardt 非线性精修（像素/角度双模式）、地面 $Y_w=0$ 交点与协方差传播（95% 置信椭圆）、8 类退化与失败状态拒伪门禁、步骤 6 重力未知诊断拟合（3 种尺度锚定模式 + 单目静态尺度不可观显式检测） | `EE318_Tennis_Trajectory/src/trajectory_fitter.py` | **已完成** |
| **离线拟合与基准 CLI 工具** | `--mode benchmark` 蒙特卡洛仿真基准套件；`--mode fit` 读取阶段二标准 7 列 CSV 与 `camera_calib.json` 执行真实抛球拟合与 `--diagnose-gravity` 诊断 | `EE318_Tennis_Trajectory/scripts/fit_trajectory_offline.py` | **已完成** |
| **阶段四自动化测试集** | 覆盖投影一致性、去畸变射线精度、4 视角无噪声 `< 1 mm` 验收、纯射线/大时间戳/共面径向运动、观测时长/噪声/漏检/抖动扫频、95% 椭圆蒙特卡洛覆盖率、全部退化拒伪用例、重力诊断标定偏差检出与 CSV/CLI 端到端 | `tests/test_stage4_trajectory_fitting.py` (32 项) | **已完成** |
| **仿真基准数据包** | 50 次蒙特卡洛试验完整指标快照 | `data/stage4_simulation_benchmark.json` | **已完成** |

---

## 2. 核心数学模型与算法实现细节

### 2.1 世界坐标系与相机射线生成（步骤 1–2）
- 严格对齐阶段一 `CalibrationManager` 坐标系：地面 $Y_w = 0$，竖直向上为 $+Y_w$，重力矢量 $\mathbf{g} = [0, -9.81, 0]^T\text{ m/s}^2$；相机投影 $\mathbf{p}_c = R \mathbf{p}_w + \mathbf{t}$，光心 $\mathbf{C}_w = -R^T \mathbf{t}$。
- 像素去畸变采用 OpenCV 5.0/4.x 兼容的高精度迭代反演（40 步、容差 $10^{-12}$），对 5 参数/8 参数径向切向畸变模型均可达到浮点机器精度（误差 $\sim 2.8 \times 10^{-16}$），确保无噪声合成射线与原始 3D 空间点的垂距 $< 10^{-10}\text{ m}$。
- 独立实现了 Brown-Conrady / 8 参数有理多项式解析投影 `project_points_manual`，在单测中与 `cv2.projectPoints` 逐点比对，最大误差 $< 10^{-9}\text{ px}$。

### 2.2 两阶段重力约束最小二乘拟合（步骤 3）
以首帧时间 $t_{\text{ref}}$ 平移时间轴 $\tau_i = t_i - t_{\text{ref}}$，并用总观测时长 $\Delta T$ 归一化 $u_i = \tau_i / \Delta T \in [0, 1]$，彻底规避 Unix 纪元大时间戳导致的矩阵病态：
1. **阶段 A（闭式线性初始化）**：构造射线垂直投影矩阵 $P_{\perp,i} = I_3 - \mathbf{d}_i \mathbf{d}_i^T$，建立关于 $[\mathbf{p}_0, \Delta T \mathbf{v}_0]^T \in \mathbb{R}^6$ 的线性方程组：
   $$P_{\perp,i} \mathbf{p}_0 + u_i P_{\perp,i} (\Delta T \mathbf{v}_0) = P_{\perp,i} \left(\mathbf{C}_i - \frac{1}{2}\mathbf{g}\tau_i^2\right)$$
   通过 SVD 检验矩阵秩与条件数并获得无局部极小值的全局初始解。
2. **阶段 B（非线性 Levenberg-Marquardt 精修）**：消除线性阶段“远点权重偏大”的代数偏差，在存在标定相机时直接最小化去畸变 2D 像素重投影误差（极大似然估计），在纯射线或多相机模式下最小化 2D 射线切平面角误差（弧度），全程采用解析雅可比与纯 NumPy 阻尼求解，单条轨迹耗时 $< 1\text{ ms}$。

### 2.3 地面交点、协方差传播与退化拒伪门禁（步骤 4）
- 求解 $p_{0y} + v_{0y}\tau - \frac{1}{2}g\tau^2 = Y_{\text{ground}}$ 的物理下降根 $\tau_{\text{land}} = (v_{0y} + \sqrt{\Delta})/g$（要求 $\Delta > 0$ 且触地竖直速度 $|V_y| \ge 0.05\text{ m/s}$）。
- 由隐函数定理推导落点雅可比 $J_{\text{land}} = \partial [X_{\text{land}}, Z_{\text{land}}]^T / \partial [\mathbf{p}_0, \mathbf{v}_0]^T \in \mathbb{R}^{2 \times 6}$，结合 SVD 逆信息阵传播获得 $2 \times 2$ 落点协方差 $\Sigma_{\text{land}}$、径向标准差 $\sigma_r$、触地时间标准差 $\sigma_{t_{\text{land}}}$ 及 95% 置信椭圆（$\chi^2_2(0.95) = 5.9915$），可直接无缝对接阶段六 Web 控制台渲染。
- 建立完整失败状态机 `FitStatus`（`INSUFFICIENT_OBSERVATIONS` / `INSUFFICIENT_TIME_SPAN` / `DEGENERATE_GEOMETRY` / `INVALID_DEPTH` / `EXCESSIVE_RESIDUAL` / `NO_GROUND_INTERSECTION` / `NUMERICAL_INSTABILITY` / `SCALE_AMBIGUOUS`），任意门禁不满足时强制返回 `success=False` 且 `landing_point=None`，绝不伪造落点。

### 2.4 重力加速度未知诊断拟合（步骤 6）
从摄影测量原理严格证明：对**静态单目相机**，缩放 $(\mathbf{p}_0 - \mathbf{C}_w, \mathbf{v}_0, g) \mapsto \lambda (\mathbf{p}_0 - \mathbf{C}_w, \mathbf{v}_0, g)$ 保持全部 2D 像素投影严格不变（存在 1 自由度尺度规范不变性）。因此本模块实现了 3 种物理可观锚定模式并在无锚定时显式报 `SCALE_AMBIGUOUS`：
1. **`anchor_height`**：给定触地/已知高度时刻 $(t_a, Y_a)$（如视频触地帧 $Y_a = 0$），解析消元 $p_{ay}=Y_a$ 得 6 维线性+LM 求解，精确估计 $\hat{g}$ 与 $\sigma_g$；
2. **`known_landing_xz`**：给定地面粉印真值 $(X_{\text{gt}}, Z_{\text{gt}})$（无需触地时间戳），联合优化 7 维参数并锚定落点解算 $\hat{g}$；
3. **`multi_camera`**：若射线来自不同光心基线，直接执行 7 维无锚定求解。
当 $|\hat{g} - 9.81|/9.81 > 5\%$ 时，自动标记 `within_tolerance=False` 并根据偏大/偏小方向输出针对性排查提示（时间基准/帧率、ArUco 物理尺度、外参姿态与检测偏差）。

---

## 3. 仿真基准量化验收数据（50 次蒙特卡洛试验）

标准测试轨迹：$\mathbf{p}_0 = [0.2, 1.35, 0.4]\text{ m}$，$\mathbf{v}_0 = [1.8, 3.8, 4.2]\text{ m/s}$，真实落点 $[2.071, 0.0, 4.766]\text{ m}$，飞行时长 $1.039\text{ s}$（30 FPS，含 5 参数镜头畸变）。

### 3.1 无噪声多视角精度（验收门禁：$< 1\text{ mm}$）

| 相机视角 | 有效帧数 | 落点误差 (mm) | 重投影 RMSE (px) | 雅可比条件数 | 验收结论 |
|---|---:|---:|---:|---:|:---:|
| `side_elevated`（侧视高位） | 32 | $4.53 \times 10^{-12}$ | $3.33 \times 10^{-13}$ | 27.9 | **通过（远优于 1 mm）** |
| `baseline_elevated`（底线高位） | 32 | $4.19 \times 10^{-12}$ | $2.71 \times 10^{-13}$ | 40.7 | **通过** |
| `corner_oblique`（斜角俯视） | 32 | $7.28 \times 10^{-12}$ | $3.11 \times 10^{-13}$ | 39.7 | **通过** |
| `high_angle`（高机位） | 32 | $4.37 \times 10^{-12}$ | $2.74 \times 10^{-13}$ | 24.3 | **通过** |

### 3.2 观测时长收敛性（1.0 px 像素噪声，50 次试验）

| 观测窗口 (s) | 距触地提前量 (s) | 成功率 | 中位落点误差 (cm) | 均值落点误差 (cm) | 理论预测标准差 $\sigma_r$ (cm) |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.74 | 100% | 20.43 | 24.15 | 33.10 |
| 0.45 | 0.59 | 100% | 8.42 | 9.61 | 11.58 |
| 0.60 | 0.44 | 100% | 3.06 | 3.56 | 4.33 |
| 0.75 | 0.29 | 100% | 1.88 | 1.91 | 2.30 |
| 0.90 | 0.14 | 100% | 0.80 | 0.96 | 1.20 |

### 3.3 像素噪声扫频（全弧段，50 次试验，验收门禁：趋势可解释且随噪声单调增大）

| 像素噪声 $\sigma_{px}$ (px) | 成功率 | 中位落点误差 (cm) | 均值落点误差 (cm) | P90 误差 (cm) | 平均重投影 RMSE (px) |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 100% | $4.53 \times 10^{-13}$ | $4.53 \times 10^{-13}$ | $4.53 \times 10^{-13}$ | $3.33 \times 10^{-13}$ |
| 0.5 | 100% | 0.26 | 0.34 | 0.62 | 0.68 |
| 1.0 | 100% | 0.52 | 0.69 | 1.25 | 1.36 |
| 2.0 | 100% | 1.03 | 1.37 | 2.52 | 2.71 |
| 4.0 | 100% | 2.06 | 2.75 | 5.09 | 5.42 |

> **物理可解释性核验**：误差与 $\sigma_{px}$ 呈精确线性比例增长（2.0 px → 4.0 px 严格放大 2.00 倍），且 80 次蒙特卡洛 95% 置信椭圆覆盖率测试与理论 $\chi^2_2(0.95)$ 一致通过。

### 3.4 漏检鲁棒性与时间戳抖动灵敏度（50 次试验）

- **随机漏检（1.0 px 噪声）**：0% 漏检中位误差 `0.50 cm`，20% 漏检 `0.58 cm`，40% 漏检 `0.77 cm`（成功率均 100%）；中段连续 8 帧遮挡仍保持 `< 5 cm` 精度。
- **时间戳抖动（0 px 噪声）**：0.5 ms → `0.30 cm`；1.0 ms → `0.60 cm`；2.0 ms → `1.15 cm`；5.0 ms → `2.67 cm`（呈严格线性可控增长）。
- **步骤 6 重力诊断标定偏差检出**：标称数据恢复 $\hat{g} = 9.8100\text{ m/s}^2$（误差 $1.8 \times 10^{-14}\%$，`within_tolerance=True`）；注入 $0.90\times$ 时钟漂移后解算 $\hat{g} = 12.111\text{ m/s}^2$（相对误差 $+23.46\%$，`within_tolerance=False`）；注入 $1.10\times$ 空间尺度误差后解算 $\hat{g} = 10.791\text{ m/s}^2$（相对误差 $+10.0\%$，`within_tolerance=False`）。

---

## 4. 自动化测试与遗留边界声明

- **阶段四专项测试**：`pytest -v tests/test_stage4_trajectory_fitting.py` — **32/32 全部绿色通过**（耗时 0.75s）。
- **全工程回归测试**：`pytest -q`（阶段 1 + 阶段 2 + 阶段 4 + 阶段 6）**103 passed, 6 skipped**（0 失败，6 项为当前 `tennis` 虚拟环境未装可选 FastAPI 时自动跳过项），配合 Node.js 前端算法测试 **11/11 全部通过**。
- **尚未完成的实体硬件边界（待相机 A 到位后补齐）**：
  - 阶段四验收条款中的“至少 3 次真实抛球输出可检查的落点结果”及“真实抛球重力加速度未知诊断拟合（步骤 6 实测）”依赖阶段二实拍录像与阶段三真实内外参标定，已同步登记于 [`个人待办任务清单.md`](../个人待办任务清单.md) 第 2.3 节，硬件就位后可直接调用 `scripts/fit_trajectory_offline.py --mode fit --diagnose-gravity` 一键完成实测核验。
