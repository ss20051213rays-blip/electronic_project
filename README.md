# EE318：基于 TrackNet 与重力约束的单目网球 3D 轨迹重构与落点预测
*(Monocular Tennis Trajectory Reconstruction and Landing Prediction with Domain-Adapted TrackNet and Gravity Constraints)*

本项目为南方科技大学**高级电子科学实验（EE318）/ 电子创新实验**课题。使用标定过的 `1280×720` 黑白全局快门高速单目相机（`LRCP V720P`，驱动标称 120 FPS），结合**黑白高速传统追踪（`MonoBallTracker`）与灰度域适配 TrackNet 检测**、ArUco 4 角点鲁棒外参热更新、多帧空间射线重力约束 3D 轨迹拟合与落点不确定度估计，构建实时监控与鹰眼慢动作复盘全闭环系统。

> **当前进度（Update 83 后续）**：
> - ✅ **机位 A 外参已正式冻结（`session_d8d3e0a9`，G2-b 全通过）**：黑框实测 `14.35 cm`，标准单帧入口 20 角点均值 **`1.2208 px`**（RMS `1.4029 px`）、光心高 `1.283 m`；含留出 14 号共 24 角点均值 `1.3626 px`（14 号 `1.99 px`）；独立三点 V1/V2/V3 误差 **`1.03 / 3.16 / 2.34 cm`**（三点 RMSE `2.35 cm`）。
> - ✅ **第 23 组实拍同步回放**：原片、二维球心、XYZ 直角坐标系中的球点与当时预测按原始帧号联动；支持逐帧、拖动、慢放与视角旋转，见[Web 使用说明](EE318_Tennis_Trajectory/web_ui/README.md)。
> - ✅ **Web 实时会话实现**：真实相机启动/停止、同帧 JPEG 和 MonoBallTracker／重力拟合结果、独立 MJPEG 接口、手动录制及回放。无有效拟合不绘制三维球点；实际采集与显示 FPS、掉帧和回放等待仍待相机接入后验收。
> - ✅ 2027-01-01 当前回归：**`162 passed`**（Python）+ **11 项 Node.js 前端算法测试通过**；第 23 组实拍回放和实时页测试数据的浏览器回归通过。
> - ✅ 真实相机 `LRCP V720P`（`1280×720 @ 120 FPS` 黑白全局快门）已接入，完成张正友内参标定（32/32 张棋盘格，**总体 RMS = `0.3611 px`**）并通过**阶段 1（M0）60 秒物理时钟取流基准**（`7197` 帧、实测 `119.821 FPS`、丢帧率 `0.00%`、时间戳 100% 单调递增）。
> - ✅ 已完成黑白高速追踪器 `MonoBallTracker v2`（`src/mono_tracker.py`），在 886 帧实拍视频上离线算法耗时 `2.06 ms/帧`（不含取流与显示 I/O），真实视觉检出（`LOCKED`）235 帧、卡尔曼滑行预测（`COAST`）128 帧。
> - ✅ 已完成 **Step 1 公开网球赛场转灰度基础微调（Windows RTX 5070，`public_gray_base`）**：在 `17,357` 训练 / `2,288` 隔离验证样本上取得 **Epoch 4 Best `F1=0.9623`**（`P=0.9775, R=0.9475, FP: 75→47`），完成同权重 ONNX 导出与 INT8 动态量化（`42.88 MB → 10.83 MB`；CPU PT vs CPU ONNX `max_abs_diff = 2.57e-5`）及边缘端四合一部署微基准（`256×256` ROI 加速 `3.22×/3.24×`，离线 Web 控制台额外 CPU 开销 `+0.81%`）。
> - ✅ 已完成 **Stage 6 四大感知与追踪增强拓展（A/B/C/D）**与 50 轨迹 E0→E4 消融验证（**Gate G2-a 全通过**，`E4` 达成 `Rec=100%, Prec=100%, FP_Rej=100%, Frag=0%, RMSE_3D=0.0298 m, RMSE_land=0.0331 m`）。
> - ✅ 已完成全生命周期跨机后端日志检索与结题汇报证据归档（[`logs/`](logs/README.md)，收录 Windows RTX 5070 训练日志/TensorBoard 事件、本机硬件/标定/消融/部署微基准及自动化测试日志）。
> - **本轮现场范围**：第 23 组仅用于开发和回归；实机 Web 验收由用户接入相机后完成。本轮不另采 10～12 组落点真值，不以开发回放替代独立实测。详见[执行清单](docs/可执行任务清单.md)。

---

## 目录结构（重构规范版）

```text
电子创新实验/
├── README.md                                  # 项目总览与快速入口
├── 项目日志.md                                 # 全局工程演进日志（至 Update 82 后续）
├── logs/                                      # 【结题汇报后端日志与证据归档中心】
│   ├── README.md                              # 跨机后端日志证据矩阵与复核指南
│   ├── 01_training_windows/                   # Windows RTX 5070 训练、诊断与历史剪枝日志（含 TensorBoard）
│   ├── 02_camera_and_calibration/             # LRCP V720P 探测、60s 120FPS 实测、内参标定与 ArUco 包校验
│   ├── 03_detection_and_tracking/             # RGB/灰度对照、MonoBallTracker v2 与自动标定烟雾日志
│   ├── 04_trajectory_and_ablation/            # 阶段 4 轨迹拟合基准与 Stage 6 E0→E4 消融验证日志
│   ├── 05_edge_benchmarks/                    # 边缘端 FP32/INT8/线程扫描/Web CPU 开销与 Stage 2 基准
│   └── 06_automated_tests/                    # 各里程碑及当日全量 PyTest (123) + Node.js (11) 回归日志
├── docs/                                      # 【统一文档中心】
│   ├── 可执行任务清单.md                        # 项目唯一总执行计划（阶段 1 → 阶段 8）
│   ├── hardware/                              # 相机基线、主机硬件规格与性能表
│   ├── reports/                               # 阶段验收报告、前端审计与误差分析
│   ├── research/                              # 立项评估、拓展论证、环境配置与参考论文
│   ├── results_summary/                       # Stage 6 消融、边缘部署微基准与统计汇总输出
│   └── final_submission/                      # 结题交付归档目录
├── EE318_Tennis_Trajectory/                   # 【主工程代码包】
│   ├── run_demo.py                            # 实时追踪演示入口
│   ├── config/                                # 内参 camera_calib.json、棋盘格/ArUco 规格、场地布局
│   ├── src/                                   # 核心算法（采集/标定/黑白追踪/TrackNet/拓展 A-D/3D拟合）
│   ├── scripts/                               # CLI 工具（采集/黑白实测/录流/推理/3D拟合/消融/部署基准）
│   ├── models/                                # TrackNet 权重（原版 PyTorch/FP32/INT8 ONNX）
│   ├── tracknet_pytorch/                      # TrackNet 网络结构唯一规范定义
│   ├── web_ui/                                # 边缘端轻量 Web 控制台（FastAPI + Three.js，全离线）
│   ├── data/                                  # 【统一数据中心】（标定图/ArUco打印包/实录片段/基准产物）
│   ├── docs -> ../docs                        # 兼容软链接
│   └── frontend -> web_ui                     # 兼容软链接
├── TrackNet_Training/                         # TrackNet 迁移微调训练工程（含 public_gray_base 灰度微调产物）
├── tests/                                     # 统一自动化测试套件（124 pytest + 11 Node.js）
├── data -> EE318_Tennis_Trajectory/data       # 根目录快捷软链接
├── scripts -> EE318_Tennis_Trajectory/scripts # 根目录快捷软链接
├── web_ui -> EE318_Tennis_Trajectory/web_ui   # 根目录快捷软链接
└── frontend -> EE318_Tennis_Trajectory/web_ui # 根目录快捷软链接
```

---

## 核心文档导航

| 文档 | 用途 |
|---|---|
| [`docs/可执行任务清单.md`](docs/可执行任务清单.md) | 项目唯一总执行计划（阶段 1 → 阶段 8 与录播答辩路线） |
| [`项目日志.md`](项目日志.md) | 全周期技术决策、排雷与验收台账（Update 1 ~ Update 82 后续） |
| [`logs/README.md`](logs/README.md) | 跨机后端运行日志与结题汇报证据索引矩阵（Windows RTX 5070 + Mac） |
| [`docs/results_summary/stage6_ablation_report.md`](docs/results_summary/stage6_ablation_report.md) | Stage 6 拓展 A/B/C/D 50 轨迹 E0→E4 消融量化报告 |
| [`docs/results_summary/edge_deployment_benchmarks.md`](docs/results_summary/edge_deployment_benchmarks.md) | 同权重 FP32/INT8 ONNX 延迟、线程扫描与 Web 开销微基准 |
| [`docs/hardware/camera_baseline.txt`](docs/hardware/camera_baseline.txt) | `LRCP V720P` 原生分辨率/帧率能力与 60s 物理取流基线记录表 |
| [`docs/reports/stage4_trajectory_fitting_report.md`](docs/reports/stage4_trajectory_fitting_report.md) | 阶段 4 三维抛体仿真、重力拟合与重力诊断验收报告 |
| [`docs/research/environment_setup.md`](docs/research/environment_setup.md) | DevPC (macOS) / EdgePC (Linux) 环境配置指引 |

---

## 快速上手（命令参数均已核对）

```bash
conda activate tennis

# 1. 运行全套自动化测试（124 Python 单测 + 11 Node.js 前端单测）
pytest -q && node tests/test_frontend_algorithms.js

# 2. 执行 60 秒真实相机物理时钟连续取流基准（注意参数为 --source 与 --fps 120）
python EE318_Tennis_Trajectory/scripts/record_session.py \
  --source 0 --width 1280 --height 720 --fps 120 --duration 60 \
  --output-dir EE318_Tennis_Trajectory/data/results/physical_60s

# 3. 启动黑白高速实时追踪器（按 r 同步录制视频与逐帧纳秒时间戳 CSV）
python EE318_Tennis_Trajectory/scripts/track_mono_realtime.py --camera 0 --width 1280 --height 720 --fps 120

# 4. 标准化离线 7 列 CSV 检测（注意视频为位置参数，--save-vis 需指定输出路径）
python EE318_Tennis_Trajectory/scripts/infer_offline.py \
  EE318_Tennis_Trajectory/data/test_clips/mono_toss_20261123_230021.mp4 \
  --stride dynamic \
  --save-vis EE318_Tennis_Trajectory/data/results/mono_toss_vis.mp4

# 5. 启动边缘端 3D 鹰眼与实时监控 Web 控制台（全离线可用）
python EE318_Tennis_Trajectory/web_ui/start_web.py
```
