# EE318 单目 3D 网球轨迹重构与激光落点指引部署工程 (Deployment Core)

> **定位说明**：本模块为《高级电子科学实验（EE318）》主线部署工程，集成工业相机多线程取流、外参解耦热重估、TrackNet 弱算力端异步追踪、单目 3D 几何反投影、动力学落点预测以及 ESP32 双轴舵机激光落点实体指引全套可执行系统。

---

## 目录
1. [系统模块职责与文件结构](#1-系统模块职责与文件结构)
2. [开发约定与软硬件协同原则](#2-开发约定与软硬件协同原则)
3. [核心架构：边缘端极速异步追踪引擎 (Update 48 架构)](#3-核心架构边缘端极速异步追踪引擎-update-48-架构)
4. [四大最终效果与主线快速运行指令](#4-四大最终效果与主线快速运行指令)
5. [权威关联文档与协同守则](#5-权威关联文档与协同守则)

---

## 1. 系统模块职责与文件结构

```text
EE318_Tennis_Trajectory/
├── run_demo.py                # 主演示程序 (支持2D/3D/外参热重估/下位机激光联动)
├── config/                    # 标定参数 (camera_calib.json) 与场地布局 (field_layout.json)
├── data/                      # 标定图片、结果输出及原始测试长视频库 (raw_videos/)
├── models/                    # ONNX / INT8 量化模型及 PyTorch 满血权重
├── scripts/                   # 离线推理、帧率测试、ONNX 导出与一键边缘运行脚本
├── src/                       # 核心算法模块库
│   ├── capture.py             # 独立后台线程工业相机视频采集 (消灭I/O阻塞)
│   ├── calibrate.py           # 内参标定与基于场地 ArUco 的 PnP 外参估计
│   ├── calibration_manager.py # 外参热更新管理、位姿健康预检与 2D 失效保护
│   ├── tracknet_detector.py   # TrackNet 目标检测器 (Update 48 单行极速解码)
│   ├── ray_lift_3d.py         # 射线反投影升维求解三维世界坐标 (Xw, Yw, Zw)
│   ├── kalman_filter.py       # 9自由度时空卡尔曼平滑滤波与漏检外推
│   ├── trajectory_predict.py  # 动力学重力抛物线落点提前外推预测
│   ├── visualizer_3d.py       # 2D/3D 立体可视化视锥与网格渲染
│   └── servo_controller.py    # 上位机异步非阻塞串口桥接器 (守护线程发送 $HIT)
├── docs/                      # 部署工程技术报告与基准记录
│   ├── 可执行任务清单.md       # 全周期系统设计方案与接口规范
│   ├── hardware_spec.txt      # 双机实际硬件配置记录
│   ├── camera_baseline.txt    # 相机实测分辨率与帧率记录
│   ├── resolution_benchmark.csv # 分辨率性能基准测试表
│   ├── midterm_fps_table.md   # 中期帧率评测矩阵
│   └── 3d_error_analysis.md   # 3D 误差分析报告模板
└── tracknet_pytorch/          # TrackNet 模型底层结构定义
```

---

## 2. 开发约定与软硬件协同原则

1. **真实闭环为准**：一切关于“实时流畅”与“外参成功”的最终结论，必须以 Linux EdgePC 真实实机运行为准；
2. **绝对相对路径**：所有代码严格使用 `pathlib` 相对寻址，内建多级路径回退探测，不写死本机绝对路径；
3. **大文件防膨胀**：几十 GB 原始视频与生成大文件遵循 `.gitignore` 规则，严禁直接推送至远程仓库；
4. **统一坐标系统**：全工程严格遵循场地世界坐标系 $W$（原点在地面参考角点，$Y_w=0$ 为地面，$Y_w$ 竖直向上）。

---

## 3. 核心架构：边缘端极速异步追踪引擎 (Update 48 架构)

针对 EdgePC 弱 CPU 算力痛点，工程彻底剔除了存在累积误差的旧版“时光机追溯循环”，实现了高效稳健的异步追踪：
- **前台极速稳帧**：主线程仅执行 1ms 耗时的 Lucas-Kanade (LK) 光流法，配合定长缓存死锁 24 FPS 影院级流畅度；
- **后台深度追踪**：AI 线程在 `Queue(maxsize=1)` 的单槽弃帧信箱保护下运行 TrackNet INT8 ONNX 模型，限制 4 核以内防止 CPU 热节流；
- **单行峰值解码**：采用超极速 `cv2.minMaxLoc` 单行提取 Heatmap 最高置信度坐标，从根源上消灭了轮廓筛选导致的“认人头假阳性”；
- **滑行安全保护**：引入 `MAX_LK_COAST = 3` 计数器，光流失效超 3 帧立即放弃跟球等待 AI，彻底消灭绿框盲飞。

---

## 4. 四大最终效果与主线快速运行指令

本项目原生支持**模式 A（实时交互全闭环）**与**模式 B（商业级鹰眼离线保底）**：

```bash
# 1. 运行离线网球比赛视频测试 (自动在 data/raw_videos 寻找视频，验证效果 1 与效果 2)
python run_demo.py --video tennis_court_level_match.mp4 --model models/tracknet_full_int8.onnx

# 2. 连接 USB 相机运行现场演示 (启动自动预检外参，按 'r' 键随时触发热重估，验证效果 1~4)
python run_demo.py --device 0 --model models/tracknet_full_int8.onnx --max-fps 24.0

# 3. 单独执行现场外参热重估
python run_demo.py --mode calibrate_extrinsic --device 0 --frames 8

# 4. 离线批量高精度鹰眼批处理 (模式 B 保底，输出 3D 轨迹 CSV 与渲染录像)
python scripts/infer_offline.py --video data/raw_videos/tennis_court_level_match.mp4 --model models/tracknet_full_int8.onnx
```

---

## 5. 权威关联文档与协同守则

| 关联需求 | 目标文档与路径 |
|---|---|
| **查看人工硬件实操任务** | 根目录 [`个人待办任务清单.md`](../个人待办任务清单.md) |
| **查阅全局开发计划与契约** | 本目录 [`docs/可执行任务清单.md`](docs/可执行任务清单.md) |
| **器材采购明细与报销规范** | 根目录 [`器材采购清单.md`](../器材采购清单.md) |
| **开源第三方生态复用清单** | 根目录 [`开源项目复用清单.md`](../开源项目复用清单.md) |
| **全周期开发进展与技术日志** | 根目录 [`项目日志.md`](../项目日志.md) |

> 💡 **多机协同黄金守则**：坐下开工第一条命令永远是 `git pull`，关机收工最后一条命令永远是 `git push`！
