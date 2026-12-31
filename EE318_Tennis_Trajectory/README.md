# EE318_Tennis_Trajectory 核心工程包

> 本文档为 `EE318_Tennis_Trajectory/` 主代码包的使用说明；项目总路线、硬件记录与验收报告已统一归档于根目录 [`docs/`](../docs/)（本目录下 `docs -> ../docs` 软链接保持完全兼容）。

---

## 当前实验入口（2026-12-31）

[现场操作单](../开机测试/现场操作单.md) → [两球复跑说明](../开机测试/采集记录/15_试抛01/项目预测说明.md) → [阶段 6～7 计划](../docs/可执行任务清单.md)。

`scripts/evaluate_throw_prefix.py` 读取灰度原帧、时间戳和人工区间，默认使用当前配置，旧会话应通过 `--config` 指定对应快照。复跑会写入同名追踪和预测 CSV。区域参数当前仅用于离线评估。`record_session.py` 的视频和时间戳需先适配评估入口，正式采集前验证一次完整读回。

## 模块结构

| 路径 | 职责 |
|---|---|
| `src/capture.py` | 统一多线程相机采集（`CameraCapture`）、纳秒级单调时钟与硬件参数锁定探测 |
| `src/calibration_manager.py` | 原子写入的内外参管理（含逐图重投影误差持久化）、ArUco 4 角点顺时针世界坐标解析 |
| `src/calibrate.py` | 张正友棋盘格内参标定（含 `findChessboardCornersSB` 抗反光兜底与逐图误差输出）与 4 角点鲁棒 PnP 外参标定 |
| `src/mono_tracker.py` | 黑白高速相机专用追踪核心（`MonoBallTracker` + 抛物线 2D 卡尔曼，支持远景 1.8px 小球、静止闪烁抑制、LOCKED/COAST 严格区分） |
| `src/tracknet_detector.py` | TrackNet PyTorch / ONNX 推理封装与热力图峰值解码 |
| `src/camera_geometry.py` | 相机投影、跨版本高精度迭代去畸变与世界坐标观测射线生成 |
| `src/trajectory_simulator.py` | 三维抛体真值仿真器（支持多视角、噪声、遮挡漏检与时间戳抖动） |
| `src/trajectory_fitter.py` | 两阶段重力约束最小二乘拟合、95% 落点置信椭圆与重力未知诊断 |
| `scripts/capture_calib_images.py` | 实时角点检测与覆盖率可视化的交互式内参拍照工具 |
| `scripts/track_mono_realtime.py` | 黑白实时追踪、前景调试与带纳秒时间戳 CSV 的实拍录像工具 |
| `scripts/record_session.py` | 全帧率原始视频 + 逐帧纳秒时间戳 CSV + 元数据 JSON 标准化录制工具 |
| `scripts/infer_offline.py` | 标准化 7 列离线检测 CSV 导出（支持 33 ms 动态跨度抽取与可视化叠加） |
| `scripts/fit_trajectory_offline.py` | 离线 3D 轨迹拟合、重力诊断与蒙特卡洛仿真基准 CLI |
| `scripts/export_onnx.py` | PyTorch TrackNet 转 ONNX / INT8 动态量化导出工具 |
| `run_demo.py` | 实时异步演示主入口（支持按 `r` 热更新外参、按 `q` 优雅退出） |
| `web_ui/` | 边缘端轻量 Web 控制台（FastAPI + Three.js 3D 场地与鹰眼慢动作复盘，零外网依赖） |
| `config/` | `camera_calib.json`（已标定 RMS `0.3611 px` 及 32 张逐图误差）、`checkerboard_spec.txt`、`field_layout.json` |
| `models/` | `tracknet_full.pt`、`tracknet_full.onnx`、`tracknet_full_int8.onnx`（待 Step 2 补充场景/灰度微调权重 `tracknet_mono.*`） |
| `data/` | 统一数据目录（`calibration_images/`、`test_clips/`、`raw_videos/`、`benchmarks/`、`results/`） |

---

## 常用指令（均在 `conda activate tennis` 下执行，参数已与 CLI 严格核对）

```bash
cd EE318_Tennis_Trajectory

# 1. 60 秒真实相机全帧率录制与硬件参数锁定实测（--source 指定相机索引，--fps 显式指定 120）
python scripts/record_session.py \
  --source 0 --width 1280 --height 720 --fps 120 --duration 60 \
  --output-dir data/results/physical_60s

# 2. 黑白高速实时追踪（支持按 r 同步保存 mp4 与逐帧纳秒时间戳 CSV）
python scripts/track_mono_realtime.py --camera 0 --width 1280 --height 720 --fps 120

# 3. 离线标准化 7 列检测（video 为位置参数，--save-vis 后接输出视频路径）
python scripts/infer_offline.py \
  data/test_clips/mono_toss_20261123_230021.mp4 \
  --stride dynamic \
  --save-vis data/results/mono_toss_vis.mp4

# 4. 离线 3D 轨迹拟合与重力未知诊断
python scripts/fit_trajectory_offline.py --mode fit --csv <det.csv> --diagnose-gravity --anchor-time <t_land>

# 5. 边缘端 Web 控制台（局域网 / 本机浏览器访问）
python web_ui/start_web.py
```
