# EE318 单目网球 3D 轨迹重构与落点预测：主线工程

> **定位说明**：本目录是课题的主线代码，包含相机采集、标定、TrackNet 检测与实时演示。3D 轨迹拟合、落点预测和两个研究拓展的模块尚未实现，按 [`docs/可执行任务清单.md`](docs/可执行任务清单.md) 第 3–4 节逐步加入。
>
> 本文件中标为“已实现”的模块只表示代码存在且可导入，现场实测结果以任务清单和 `docs/` 下的记录为准。

---

## 目录
1. [目录结构与模块状态](#1-目录结构与模块状态)
2. [运行约定](#2-运行约定)
3. [已实现功能的运行方式](#3-已实现功能的运行方式)
4. [实时追踪引擎说明（Update 48 架构）](#4-实时追踪引擎说明update-48-架构)
5. [相关文档](#5-相关文档)

---

## 1. 目录结构与模块状态

```text
EE318_Tennis_Trajectory/
├── run_demo.py                # [已实现] 实时演示：多线程读帧 + 异步 TrackNet + LK 光流 + 按 r 重估外参
├── config/
│   ├── camera_calib.json      # 内外参（当前为空，待标定后写入）
│   ├── field_layout.json      # ArUco 标志点布局（字段名待与代码统一，见任务清单 W5-0）
│   └── checkerboard_spec.txt  # 棋盘格规格（待填写）
├── data/
│   ├── raw_videos/            # 公开测试视频
│   ├── test_clips/            # 边缘端短切片
│   ├── calibration_images/    # 内参标定图片
│   ├── recordings/            # [待建] 研究录像 + 每帧时间戳（已 gitignore）
│   └── results/               # 轨迹 CSV、误差统计、渲染录像
├── models/                    # tracknet_full.pt / .onnx / _int8.onnx
├── scripts/
│   └── export_onnx.py         # [已实现] PyTorch → ONNX / INT8 导出
├── src/
│   ├── capture.py             # [已实现] 单线程相机采集 + 时间戳
│   ├── calibrate.py           # [已实现] 棋盘格内参；单帧 ArUco 外参
│   ├── calibration_manager.py # [已实现] 内外参读写与失效标记
│   └── tracknet_detector.py   # [已实现] TrackNet 三帧检测与峰值解码
├── tracknet_pytorch/          # TrackNet 网络结构 model.py（部署用精简版）
└── docs/                      # 任务清单、基准记录、误差分析模板
```

**计划新增的模块**（详见任务清单第 5 节目录拓扑）：

| 层次 | 文件 | 任务编号 |
|---|---|---|
| 数据采集 | `scripts/record_session.py`、`scripts/infer_offline.py` | X1、X2 |
| 3D 重建 | `src/ray_lift_3d.py`、`src/trajectory_predict.py`、`src/kalman_filter.py`（可选） | W5、X4、W6 |
| 展示 | `src/visualizer_3d.py` | W6 |
| 评测 | `scripts/test_3d_accuracy.py`、`sim/` | W7、X3 |
| 拓展 | `src/depth_cues.py`、`src/blur_speed.py`、`src/stereo_truth.py` | A2、B3、A6 |

---

## 2. 运行约定

1. **工作目录**：在 `EE318_Tennis_Trajectory/` 目录下运行。`CalibrationManager` 使用相对路径 `config/`，从其他目录运行会找不到标定文件。
2. **坐标系**：场地世界坐标系 $W$，原点在地面参考角点，$Y_w=0$ 为地面，$Y_w$ 竖直向上。
3. **大文件**：原始视频与研究录像不推送到远程仓库（见 `.gitignore`）。
4. **结论以实测为准**：实时帧率以 EdgePC 实测为准；落点误差以带真值的录像统计为准。

---

## 3. 已实现功能的运行方式

```bash
cd EE318_Tennis_Trajectory

# 离线视频 2D 追踪（自动在 data/raw_videos 等目录查找视频）
python run_demo.py --video tennis_court_level_match.mp4 --model models/tracknet_full_int8.onnx

# USB 相机实时 2D 追踪；画面中按 r 用当前帧重估外参
python run_demo.py --device 0 --model models/tracknet_full_int8.onnx --max-fps 24.0

# 棋盘格内参标定（--chessboard 为内角点数，12×9 方格板应传 11,8）
python -m src.calibrate --mode intrinsic --image_dir data/calibration_images --chessboard 11,8 --square_size 0.025

# ArUco 外参标定（输入图片路径或相机编号）
python -m src.calibrate --mode extrinsic --input 0

# 导出 ONNX
python scripts/export_onnx.py
```

> 外参标定在修复 `field_layout.json` 字段名之前会报 KeyError（任务清单 W5-0）。

---

## 4. 实时追踪引擎说明（Update 48 架构）

- **前台**：主线程用 Lucas-Kanade 光流跟踪上一次检测到的球心（约 1 ms），并锁定显示帧率（默认 24 FPS）；
- **后台**：AI 线程从容量为 1 的队列取最新三帧运行 TrackNet，忙碌时不接新任务，避免处理过期画面；
- **解码**：直接取热力图最大值像素作为球心；
- **防漂移**：光流连续失败超过 `MAX_LK_COAST = 3` 帧即放弃跟踪，等待下一次检测。

EdgePC CPU 上每秒只能得到少量 TrackNet 检测点，所以实时模式只用于演示。研究用的数据走“全帧率录像 + 离线逐帧检测”路线（任务清单第 7.1 节）。

---

## 5. 相关文档

| 需求 | 文档 |
|---|---|
| 全局计划、周路线与拓展任务 | [`docs/可执行任务清单.md`](docs/可执行任务清单.md) |
| 研究问题与实验设计 | [`../研究选题与论文路线评估.md`](../研究选题与论文路线评估.md) |
| 人工实操待办 | [`../个人待办任务清单.md`](../个人待办任务清单.md) |
| 开发日志 | [`../项目日志.md`](../项目日志.md) |
| 落点误差分析模板 | [`docs/3d_error_analysis.md`](docs/3d_error_analysis.md) |
