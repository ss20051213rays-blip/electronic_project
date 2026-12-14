# EE318 结题汇报 · 全生命周期后端运行日志与证据归档中心

> **归档日期**：2026-12-14（对应 [`项目日志.md`](../项目日志.md) **Update 1 ~ Update 74**）  
> **证据来源**：远端 SSH Windows 训练主机（`DESKTOP-5BA4RG2`，NVIDIA RTX 5070 / CUDA 12.8）与本机 MacBook Air M5 开发机（macOS Darwin arm64，10 核 CPU）  
> **归档规模**：共 **55** 份原始日志、TensorBoard 事件、结构化基准 JSON/CSV 及自动化测试流水记录（总计约 `2.0 MB`），未改动原始业务代码与模型目录。

---

## 一、快速索引：汇报核心数据 ↔ 后端日志证明矩阵

### 1. Windows RTX 5070 模型训练、诊断与历史剪枝日志（`01_training_windows/`）

#### 1.1 主力公开灰度微调闭环（`public_gray_base/`，Update 71）
| 文件 | Update | 来源主机 | 日期 | 大小 | 关键核验指标 / 证明内容 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| [`public_gray_base/train.log`](01_training_windows/public_gray_base/train.log) | 71 | Windows RTX 5070 | 2026-11-25 | 873 KB | `Adadelta(lr=0.5) + BF16 AMP` 6 轮完整原始训练输出（Epoch 0~6）；Epoch 4 达最佳 **`F1=0.9623`**（`P=0.9775, R=0.9475, FP: 75→47`） |
| [`public_gray_base/train_summary.log`](01_training_windows/public_gray_base/train_summary.log) | 71 | 派生自 `train.log` | 2026-12-14 | 6.9 KB | 剥离 tqdm 过程刷新行后的纯净版训练轮次总结（共 63 行，便于汇报 PPT 截图与快速核对） |
| [`public_gray_base/metrics.csv`](01_training_windows/public_gray_base/metrics.csv) | 71 | Windows RTX 5070 | 2026-11-25 | 633 B | Epoch 0~6 逐轮 `train_loss, val_loss, precision, recall, f1, mean_err_px, rmse_px, tp, fp, tn, fn` 台账 |
| [`public_gray_base/train_config.json`](01_training_windows/public_gray_base/train_config.json) | 71 | Windows RTX 5070 | 2026-11-25 | 634 B | 完整超参配置（`batch_size=6, steps_per_epoch=500, adadelta lr=0.5, grayscale=true, augment=false, amp=true`） |
| [`public_gray_base/events.out.tfevents.1795580891.DESKTOP-5BA4RG2`](01_training_windows/public_gray_base/events.out.tfevents.1795580891.DESKTOP-5BA4RG2) | 71 | Windows RTX 5070 | 2026-11-25 | 1.8 KB | TensorBoard 原始训练曲线事件文件 |
| [`public_gray_base/export_onnx_public_gray.log`](01_training_windows/public_gray_base/export_onnx_public_gray.log) | 71 | Windows RTX 5070 | 2026-11-25 | 2.0 KB | 从 `model_best.pt` 导出 FP32 `tracknet_public_gray.onnx` 与 INT8 动态量化 `tracknet_public_gray_int8.onnx` 后台输出 |
| [`public_gray_base/onnx_pytorch_parity.log`](01_training_windows/public_gray_base/onnx_pytorch_parity.log) | 71 | Windows RTX 5070 | 2026-11-25 | 370 B | 导出一致性校验：`CPU_PT vs CPU_ONNX max_abs_diff = 2.5749e-05`，`xy=(540.0, 544.0), max_conf=242` 完全对齐 |

#### 1.2 公开数据集校验、基线对比与优化器对照诊断（`diagnostics_20261124/`，Update 70）
| 文件 | Update | 来源主机 | 日期 | 大小 | 关键核验指标 / 证明内容 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| [`diagnostics_20261124/rtx5070_env_check.log`](01_training_windows/diagnostics_20261124/rtx5070_env_check.log) | 70 | Windows RTX 5070 | 2026-11-24 | 271 B | Windows GPU 环境自检（Python 3.12.14, PyTorch 2.11.0+cu128, CUDA=True, RTX 5070） |
| [`diagnostics_20261124/public_dataset_download_and_gtgen_mac.log`](01_training_windows/diagnostics_20261124/public_dataset_download_and_gtgen_mac.log) | 70 | MacBook Air M5 | 2026-11-24 | 15.2 KB | 2.56 GB 公开网球数据集下载校验与 Clip 级无泄露灰度热力图生成（81 train / 14 val clips, `missing_images=0`） |
| [`diagnostics_20261124/public_dataset_gtgen_windows.log`](01_training_windows/diagnostics_20261124/public_dataset_gtgen_windows.log) | 70 | Windows RTX 5070 | 2026-11-24 | 657 B | Windows 端解压与 19,835 帧热力图生成汇总 |
| [`diagnostics_20261124/public_dataset_audit_report.json`](01_training_windows/diagnostics_20261124/public_dataset_audit_report.json) | 70 | MacBook Air M5 | 2026-11-24 | 517 B | 公开数据集结构化审计报告（10 games / 95 clips / 19,835 rows，`1280×720`，`corrupt_positive_nan_rows=0`） |
| [`diagnostics_20261124/rtx5070_rgb_vs_gray_baseline_2288.log`](01_training_windows/diagnostics_20261124/rtx5070_rgb_vs_gray_baseline_2288.log) | 70 | Windows RTX 5070 | 2026-11-24 | 83.4 KB | 2,288 帧隔离集零微调基线实测：RGB `F1=0.9681` vs 灰度 `F1=0.9484` |
| [`diagnostics_20261124/rtx5070_adamw_early_stop_run1.log`](01_training_windows/diagnostics_20261124/rtx5070_adamw_early_stop_run1.log) | 70 | Windows RTX 5070 | 2026-11-24 | 112.4 KB | `AdamW + augment=True` 首轮诊断实录（验证步长过大破坏时序差分线索） |
| [`diagnostics_20261124/rtx5070_adamw_early_stop_run2.log`](01_training_windows/diagnostics_20261124/rtx5070_adamw_early_stop_run2.log) | 70 | Windows RTX 5070 | 2026-11-24 | 500.3 KB | `AdamW` 多轮触发早停机制保护 Epoch-0 基线权重的完整过程日志 |
| [`diagnostics_20261124/rtx5070_optimizer_6probes.log`](01_training_windows/diagnostics_20261124/rtx5070_optimizer_6probes.log) | 70 | Windows RTX 5070 | 2026-11-24 | 2.0 KB | **6 组优化器对照探针**：锁定 `adadelta_0.5_fp32_noaug`（40 步即从 `0.9410` 升至 **`F1=0.9633`**） |
| [`diagnostics_20261124/rtx5070_adadelta_probe_run.log`](01_training_windows/diagnostics_20261124/rtx5070_adadelta_probe_run.log) | 70 | Windows RTX 5070 | 2026-11-24 | 86.0 KB | `Adadelta(lr=0.5) + AMP + no_augment` 切回验证后的首轮训练流日志 |
| [`diagnostics_20261124/model_compare_court_vs_mono.log`](01_training_windows/diagnostics_20261124/model_compare_court_vs_mono.log) | 70~71 | MacBook Air M5 | 2026-11-25 | 482 B | `tracknet_full` vs `public_gray_base` 在赛场视频与室内走廊实拍视频上的跨域检出对比 |

#### 1.3 早期模型剪枝探索、灾难性遗忘实证与异步架构剖析（`legacy_pruning_and_edge_202609/`，Update 6~48）
| 文件 | Update | 来源主机 | 日期 | 大小 | 关键核验指标 / 证明内容 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| [`legacy_pruning_and_edge_202609/20260919_onnx_export_initial.log`](01_training_windows/legacy_pruning_and_edge_202609/20260919_onnx_export_initial.log) | 6 | Windows | 2026-09-19 | 3.1 KB | 初版 ONNX 图导出记录（`torch.onnx.export`） |
| [`legacy_pruning_and_edge_202609/20260919_detector_smoke_test.log`](01_training_windows/legacy_pruning_and_edge_202609/20260919_detector_smoke_test.log) | 6 | Windows | 2026-09-19 | 530 B | 初版 `model_best.pt` 检测器烟雾测试日志 |
| [`legacy_pruning_and_edge_202609/20260920_prune_retrain_resume.log`](01_training_windows/legacy_pruning_and_edge_202609/20260920_prune_retrain_resume.log) | 18 | Windows | 2026-09-20 | 7.0 KB | 30% 全局非结构化剪枝断点续训（`./exps/prune_retrain/model_last.pt` 加载与虚拟钩子恢复） |
| [`legacy_pruning_and_edge_202609/20260920_pruned_model_zero_conf_0_19.log`](01_training_windows/legacy_pruning_and_edge_202609/20260920_pruned_model_zero_conf_0_19.log) | 33 | Windows | 2026-09-20 | 500 B | 小样本微调引发**灾难性遗忘**实证（`pruned_final_model.pt` Frame 0~19 全为 `conf=0.00`） |
| [`legacy_pruning_and_edge_202609/20260920_pruned_model_zero_conf_500.log`](01_training_windows/legacy_pruning_and_edge_202609/20260920_pruned_model_zero_conf_500.log) | 33 | Windows | 2026-09-20 | 564 B | 灾难性遗忘中后段复核（Frame 500 起置信度依然全为 `0.00`） |
| [`legacy_pruning_and_edge_202609/20260920_onnx_int8_export.log`](01_training_windows/legacy_pruning_and_edge_202609/20260920_onnx_int8_export.log) | 26 | Windows | 2026-09-20 | 8.8 KB | 85MB 原模型压缩至 `10.9MB` `tracknet_full_int8.onnx` 动态量化导出日志 |
| [`legacy_pruning_and_edge_202609/20260920_cpu_async_profiler.log`](01_training_windows/legacy_pruning_and_edge_202609/20260920_cpu_async_profiler.log) | 35~48 | Windows | 2026-09-20 | 2.1 KB | 纯 CPU 异步 AI 线程与 LK 光流 Profiler 日志（`Full 640×360` / `ROI 256×256` ~500 ms + Drift corrected） |
| [`legacy_pruning_and_edge_202609/20260920_heatmap_conf_diagnostics.log`](01_training_windows/legacy_pruning_and_edge_202609/20260920_heatmap_conf_diagnostics.log) | 43~47 | Windows | 2026-09-20 | 873 B | 修复 `uint8` 溢出后的单帧热力图峰值置信度恢复记录（`max_conf: 220 / 242`） |
| [`legacy_pruning_and_edge_202609/windows_powershell_ee318_history.txt`](01_training_windows/legacy_pruning_and_edge_202609/windows_powershell_ee318_history.txt) | 11~48 | Windows | 2026-09 | 6.1 KB | Windows 终端实操命令历史（仅保留 EE318/TrackNet 相关命令，共 53 条） |

---

### 2. 相机硬件、60s 物理取流基准、内参标定与 ArUco 包（`02_camera_and_calibration/`）
| 文件 | Update | 来源主机 | 日期 | 大小 | 关键核验指标 / 证明内容 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| [`20261123_lrcp_v720p_avfoundation_probe.log`](02_camera_and_calibration/20261123_lrcp_v720p_avfoundation_probe.log) | 69 | MacBook Air M5 | 2026-11-23 | 1.6 KB | `LRCP V720P` UVC 型号（`VendorID_3034 ProductID_33077`）与 AVFoundation 120/210 FPS 格式枚举 |
| [`20261123_intrinsic_calib_capture.log`](02_camera_and_calibration/20261123_intrinsic_calib_capture.log) | 69 | MacBook Air M5 | 2026-11-23 | 4.1 KB | 32 张 `8×5` 内角点棋盘格标定图交互式采集后台日志 |
| [`20261123_intrinsic_calib_solve.log`](02_camera_and_calibration/20261123_intrinsic_calib_solve.log) | 69 | MacBook Air M5 | 2026-11-23 | 1.0 KB | 张正友内参解算输出：**32/32 有效，总体 RMS = `0.3611 px`**，$f_x=900.35, f_y=892.38$ |
| [`camera_calib_snapshot.json`](02_camera_and_calibration/camera_calib_snapshot.json) | 69 | MacBook Air M5 | 2026-11-23 | 2.0 KB | 原子落盘的相机内参、5 项畸变系数及 32 张逐图重投影误差 JSON 快照 |
| [`20261124_physical_60s_120fps_capture.log`](02_camera_and_calibration/20261124_physical_60s_120fps_capture.log) | 70 | MacBook Air M5 | 2026-11-24 | 1.9 KB | **阶段 1（M0）60 秒真实物理时钟取流基准**：`7197` 帧、实测 **`119.82 FPS`**、零丢帧 |
| [`trial_20261124_191201_metadata.json`](02_camera_and_calibration/trial_20261124_191201_metadata.json) | 70 | MacBook Air M5 | 2026-11-24 | 2.2 KB | M0 60 秒基准结构化元数据（`effective_fps=119.821`, `drop_rate=0.0`, `duration_s=60.0644`） |
| [`trial_20261124_191201_timestamps.csv`](02_camera_and_calibration/trial_20261124_191201_timestamps.csv) | 70 | MacBook Air M5 | 2026-11-24 | 263 KB | M0 60 秒基准逐帧纳秒单调时钟 CSV（共 7,197 帧） |
| [`20261126_aruco_print_pack_verify.log`](02_camera_and_calibration/20261126_aruco_print_pack_verify.log) | 72 | MacBook Air M5 | 2026-11-26 | 6.3 KB | Stage 3 `DICT_4X4_50` ID 10~15 A4 打印包尺寸与可识别性自动核验日志 |

---

### 3. 2D 检测、RGB vs 灰度对照、MonoBallTracker v2 与自动标注（`03_detection_and_tracking/`）
| 文件 | Update | 来源主机 | 日期 | 大小 | 关键核验指标 / 证明内容 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| [`20261123_rgb_vs_gray_int8_15triplets.log`](03_detection_and_tracking/20261123_rgb_vs_gray_int8_15triplets.log) | 69 | MacBook Air M5 | 2026-11-23 | 199 B | INT8 模型 15 组三帧彩色 vs 灰度初步对照（`Color 14/15` vs `Gray 11/15`） |
| [`20261123_rgb_vs_gray_24triplets.log`](03_detection_and_tracking/20261123_rgb_vs_gray_24triplets.log) | 69 | MacBook Air M5 | 2026-11-23 | 1.7 KB | 24 组三帧控制变量逐帧对照（中位重叠偏差 `0.00 px`，证实纯灰度仅约 25% 召回折损） |
| [`20261123_mono_live_record_session.log`](03_detection_and_tracking/20261123_mono_live_record_session.log) | 69 | MacBook Air M5 | 2026-11-23 | 862 B | `LRCP V720P` 120 FPS 实拍走廊抛球测试视频 `mono_toss_20261123_230021.mp4` 录制终端记录 |
| [`20261123_mono_vs_tracknet_coreml_886frames.log`](03_detection_and_tracking/20261123_mono_vs_tracknet_coreml_886frames.log) | 69 | MacBook Air M5 | 2026-11-23 | 750 B | 886 帧实拍上 TrackNet CoreML 分区拆分（`1326.5 ms/帧`）与低检出对照实测 |
| [`20261123_mono_v2_eval_886frames.log`](03_detection_and_tracking/20261123_mono_v2_eval_886frames.log) | 69 | MacBook Air M5 | 2026-11-23 | 2.2 KB | `MonoBallTracker v2` 886 帧评测：`LOCKED=235/886`, `COAST=128/886`, 12 段有效轨迹，**`2.06 ms/帧`** |
| [`20261124_auto_label_mono_smoke.log`](03_detection_and_tracking/20261124_auto_label_mono_smoke.log) | 70 | MacBook Air M5 | 2026-11-24 | 684 B | `auto_label_mono.py` 伪标签严控测试：`total=886, LOCKED=229, COAST_excluded=73`（彻底剔除平滑外推帧） |

---

### 4. 三维轨迹拟合与 Stage 6 拓展消融（`04_trajectory_and_ablation/`）
| 文件 | Update | 来源主机 | 日期 | 大小 | 关键核验指标 / 证明内容 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| [`stage4_simulation_benchmark.json`](04_trajectory_and_ablation/stage4_simulation_benchmark.json) | 68 | MacBook Air M5 | 2026-11-21 | 6.8 KB | 阶段 4 50 试验蒙特卡洛仿真与 4 视角无噪声精度、观测时长/噪声扫描、重力诊断标定偏移基准 |
| [`20261126_stage6_ablation_final.log`](04_trajectory_and_ablation/20261126_stage6_ablation_final.log) | 71 | MacBook Air M5 | 2026-11-26 | 3.3 KB | Stage 6 50 轨迹 E0→E4 消融验证终端全输出（**Gate G2-a `all_passed=True`**，耗时 `13.977 s`） |
| [`stage6_ablation_metrics.json`](04_trajectory_and_ablation/stage6_ablation_metrics.json) | 71 | MacBook Air M5 | 2026-11-26 | 2.8 KB | E0~E4 各配置详细数值（`E4: Rec=100%, Prec=100%, FP_Rej=100%, Frag=0%, RMSE_3D=0.0298m, RMSE_land=0.0331m`） |
| [`stage6_ablation_report.md`](04_trajectory_and_ablation/stage6_ablation_report.md) | 71 | MacBook Air M5 | 2026-11-26 | 1.4 KB | Stage 6 消融量化对比报告副本 |

---

### 5. 边缘端部署微基准与 Stage 2 数据链基准（`05_edge_benchmarks/`）
| 文件 | Update | 来源主机 | 日期 | 大小 | 关键核验指标 / 证明内容 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| [`20261124_mac_cpu_latency_benchmark.log`](05_edge_benchmarks/20261124_mac_cpu_latency_benchmark.log) | 70 | MacBook Air M5 | 2026-11-24 | 1.2 KB | `MonoBallTracker_v2` (`1.831 ms`, `546.1 FPS`) 与 `tracknet_full*` 全图/ROI CPU 延迟对比 |
| [`20261127_edge_deployment_benchmarks.log`](05_edge_benchmarks/20261127_edge_deployment_benchmarks.log) | 73 | MacBook Air M5 | 2026-11-27 | 2.9 KB | `benchmark_edge_deployment.py` 四合一实测终端日志（FP32/INT8、线程数、Web 开销、20 样本精度对齐） |
| [`edge_deployment_benchmarks.json`](05_edge_benchmarks/edge_deployment_benchmarks.json) | 73 | MacBook Air M5 | 2026-11-27 | 5.3 KB | 四合一微基准结构化 JSON（INT8 体积 `-74.7%`、ROI 提速 `3.22×/3.24×`、Web CPU `+0.81%`） |
| [`edge_deployment_benchmarks.md`](05_edge_benchmarks/edge_deployment_benchmarks.md) | 73 | MacBook Air M5 | 2026-11-27 | 2.4 KB | 边缘端微基准 Markdown 报告副本 |
| [`benchmark_60s_stage2_metadata.json`](05_edge_benchmarks/benchmark_60s_stage2_metadata.json) | 64 | MacBook Air M5 | 2026-11-07 | 2.1 KB | 阶段 2 1800 帧离线数据链验证元数据 |
| [`benchmark_sample_detections.csv`](05_edge_benchmarks/benchmark_sample_detections.csv) | 64 | MacBook Air M5 | 2026-11-07 | 1.3 KB | 阶段 2 标准 7 列离线检测输出 CSV 样例 |

---

### 6. 自动化测试全周期演进与当日回归流水（`06_automated_tests/`）
| 文件 | Update | 来源主机 | 日期 | 大小 | 关键核验指标 / 证明内容 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| [`20261121_stage4_pytest_103_and_node11.log`](06_automated_tests/20261121_stage4_pytest_103_and_node11.log) | 68 | MacBook Air M5 | 2026-11-21 | 1.8 KB | 阶段 4 交付节点：`103 passed, 6 skipped` + Node.js 11/11 通过 |
| [`20261123_stage3_mono_pytest_108.log`](06_automated_tests/20261123_stage3_mono_pytest_108.log) | 69 | MacBook Air M5 | 2026-11-23 | 1.5 KB | 内参 + `MonoBallTracker v2` 合入节点：`108 passed, 6 skipped` |
| [`20261125_stage2_preflight_pytest_115.log`](06_automated_tests/20261125_stage2_preflight_pytest_115.log) | 70 | MacBook Air M5 | 2026-11-25 | 1.8 KB | Stage 2 训练与标注工具合入节点：`115 passed, 6 skipped` + `PREFLIGHT_OK` |
| [`20261127_final_pytest_123_and_node11.log`](06_automated_tests/20261127_final_pytest_123_and_node11.log) | 71~73 | MacBook Air M5 | 2026-11-27 | 2.3 KB | Stage 6 拓展入库节点：链接零断链 + `123 passed, 6 skipped` + Node.js 11/11 通过 |
| [`20261214_current_full_regression_pytest_123_node11.log`](06_automated_tests/20261214_current_full_regression_pytest_123_node11.log) | 74 | MacBook Air M5 | 2026-12-14 | 15 KB | **当日完整逐用例命名回归实证**：`pytest -v` 全部 123 项通过（6 项为缺 FastAPI 跳过）+ Node.js 11 项全通过 |

---

## 二、常用汇报复核命令

```bash
# 1. 可视化查看 Windows RTX 5070 训练 TensorBoard 曲线
tensorboard --logdir logs/01_training_windows/public_gray_base

# 2. 快速查看 Windows 主力微调训练每轮指标摘要
cat logs/01_training_windows/public_gray_base/train_summary.log

# 3. 当场复现全套自动化测试（123 PyTest + 11 Node.js）
pytest -v && node tests/test_frontend_algorithms.js

# 4. 当场复现 Stage 6 50 轨迹消融实验（约 14 秒）
python EE318_Tennis_Trajectory/scripts/ablation_study.py
```

---

## 三、缺失与边界诚实说明

1. **2026-09-20 结构化剪枝 100-Epoch 原 `exps/` 目录（Update 32~34）**：原实验权重与中间热力图已在 Update 34 按技术决策清理移除；本归档已完整保留 Windows PowerShell 实操命令历史（`windows_powershell_ee318_history.txt`）、L1 剪枝续训日志及剪枝后灾难性遗忘 `conf=0.00` 实测日志作为直接证据。若本地另有当时控制台截图或额外文件，可手动放入 `logs/01_training_windows/legacy_pruning_and_edge_202609/`。
2. **2026-11-07~08（阶段 1 / 阶段 2 / 阶段 6 Web UI 初期）**：原始终端记录已沉淀为正式阶段验收报告（[`docs/reports/stage1_integration_test_report.md`](../docs/reports/stage1_integration_test_report.md)、[`docs/reports/stage2_data_pipeline_report.md`](../docs/reports/stage2_data_pipeline_report.md)、[`docs/reports/frontend_audit_report.md`](../docs/reports/frontend_audit_report.md)）、`.agent-teams/archive/` 团队记录与 `06_automated_tests/` 中的全量逐用例回归日志。
3. **树莓派（`raspberrypi` / `10.26.79.223`）**：本次检索时该主机局域网连接超时（离线）；按项目日志记载，本项目全部训练与基准实测均在 Windows RTX 5070 主机与 MacBook Air M5 上完成。如后续在树莓派有补充实测，待开机联网后可另行拉取补充至 `logs/05_edge_benchmarks/`。
