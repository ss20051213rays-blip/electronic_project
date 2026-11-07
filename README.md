# EE318：单目网球 3D 轨迹重构与落点预测
*(Monocular Tennis Trajectory Reconstruction and Landing Prediction with Gravity Constraints and On-Demand Extrinsic Re-estimation)*

本项目为南方科技大学**高级电子科学实验（EE318）/ 电子创新实验**课题。用一台标定过的相机拍摄抛出的网球，以 TrackNet 检测球心，用多帧观测射线和重力模型拟合 3D 轨迹并预测落点，再用实测数据给出落点误差和最早可用预测时刻。

在主线之上设两个研究拓展：
- **拓展 A**：比较重力、球的大小、影子三种单目深度线索的精度，第二台相机提供双目真值；
- **拓展 B**：用运动模糊拖影长度测速，检验能否改善早期落点预测。

> **当前状态（2026-10-29）**：2D 检测、实时演示、内参标定和单帧外参标定的代码已存在；3D 拟合、落点预测、可视化和拓展模块尚未实现。相机标定、标志点测量等人工任务均未完成。详见 [`可执行任务清单.md`](EE318_Tennis_Trajectory/docs/可执行任务清单.md) 第 12 节。

---

## 目录
- [1. 系统架构](#1-系统架构)
- [2. 研究问题](#2-研究问题)
- [3. 目录结构](#3-目录结构)
- [4. 文档入口](#4-文档入口)
- [5. 快速上手](#5-快速上手)
- [6. 硬件](#6-硬件)
- [7. 协作约定](#7-协作约定)

---

## 1. 系统架构

```text
相机 A（主相机）                         相机 B（拓展 A，仅作真值）
   │  全帧率录像 + 每帧时间戳                │
   │  ArUco 外参标定 → 世界坐标系 W  ←───────┘（同一组标志点标定到同一坐标系）
   ↓
TrackNet 2D 检测（逐帧离线 / 实时异步演示）
   ↓
观测射线（像素去畸变 → 世界坐标系射线）
   ↓
重力约束轨迹拟合（多帧射线 + 时间戳 → 初始位置与速度）
   ↓                              ↘ 拓展 A：球的大小、影子线索与融合
落点 = 轨迹与 Y_w=0 交点            ↘ 拓展 B：拖影测速作为额外速度观测
   ↓
2D/3D 可视化 + 落点误差统计 + 早期预测曲线

ESP32 LED 计时板：测相机实际曝光时间；给两台相机提供共同时间基准
```

| 交付效果 | 内容 | 状态 |
|:---:|---|:---:|
| 效果 1 | TrackNet 识别并追踪网球 | 已实现（离线视频验证） |
| 效果 2 | 实时画面标注球的位置 | 已实现 |
| 效果 3 | 3D 视口显示轨迹与世界坐标，空间盒随轨迹自动拓宽 | 待实现 |
| 效果 4 | 预测落点并在屏幕标注，落地后与真实落点比对 | 待实现 |

---

## 2. 研究问题

主线与拓展的完整论证、实验设计和风险见 [`研究选题与论文路线评估.md`](研究选题与论文路线评估.md)。

1. **主线**：已知相机标定和重力时，单目视频能把 3D 轨迹和落点恢复到多准？误差随观测时长、噪声和相机几何如何变化？最早在触地前多久能给出误差 ≤15 cm 的落点？
2. **拓展 A**：重力、球的大小、影子三种深度线索，哪种最准？融合是否更好？
3. **拓展 B**：已知曝光时间时，拖影长度测速的精度如何？加入速度观测能否让落点预测更早可用？

---

## 3. 目录结构

```text
.
├── README.md                      # 本文档
├── 研究选题与论文路线评估.md        # 研究问题、实验设计、拓展方向
├── 个人待办任务清单.md             # 需要人工完成的硬件、测量、实验任务
├── 项目日志.md                    # 开发日志（Update 1 ~ 57）
├── docs/references/               # 参考文献（TrackNetV4、Where Is The Ball）
├── tools/                         # 环境安装说明（安装包已 gitignore）
├── TrackNet_Training/             # TrackNet 训练、剪枝与视频推理工程
└── EE318_Tennis_Trajectory/       # 主线工程
    ├── run_demo.py                # 实时演示
    ├── config/                    # 标定参数与标志点布局
    ├── data/                      # 测试视频、标定图片、录像、结果
    ├── models/                    # TrackNet 权重（pt / onnx / int8 onnx）
    ├── scripts/                   # 导出与评测脚本
    ├── src/                       # 采集、标定、检测模块
    ├── tracknet_pytorch/          # TrackNet 网络结构 model.py
    └── docs/                      # 可执行任务清单、基准记录、误差模板
```

计划新增的文件见 [`EE318_Tennis_Trajectory/README.md`](EE318_Tennis_Trajectory/README.md) 第 1 节；ESP32 LED 计时板固件将放在 `firmware/esp32_led_timer/`。

---

## 4. 文档入口

| 文档 | 内容 |
|---|---|
| [`可执行任务清单.md`](EE318_Tennis_Trajectory/docs/可执行任务清单.md) | 按依赖顺序排列的可执行路线、拓展 A/B、数据真值规范、门禁、风险与现场 SOP |
| [`研究选题与论文路线评估.md`](研究选题与论文路线评估.md) | 8 个候选研究问题、推荐组合、拓展 A/B 的原理与估算 |
| [`个人待办任务清单.md`](个人待办任务清单.md) | 采购、标定拍摄、标志点测量、抛球实验等人工任务 |
| [`项目日志.md`](项目日志.md) | 每次技术迭代与决策记录 |
| [`3d_error_analysis.md`](EE318_Tennis_Trajectory/docs/3d_error_analysis.md) | 落点误差指标定义与实验记录表 |
| [`docs/references/README.md`](docs/references/README.md) | 参考文献说明 |

---

## 5. 快速上手

```bash
# 1. 环境
conda create -n tennis python=3.10 -y
conda activate tennis
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu
pip install opencv-contrib-python onnxruntime numpy scipy pandas

# 2. 在主线工程目录下运行（标定模块使用相对路径 config/）
cd EE318_Tennis_Trajectory

# 离线视频 2D 追踪
python run_demo.py --video tennis_court_level_match.mp4 --model models/tracknet_full_int8.onnx

# USB 相机实时 2D 追踪（按 r 重估外参，按 q 退出）
python run_demo.py --device 0 --model models/tracknet_full_int8.onnx --max-fps 24.0
```

---

## 6. 硬件

| 硬件 | 用途 | 状态 |
|---|---|---|
| 相机 A（现有 USB 单目相机） | 主线录像与检测 | 已有，型号与参数待确认 |
| 相机 B（再获得一台单目相机） | 拓展 A 的双目真值；不进入主线系统 | 待获得 |
| ArUco 标志点 ≥4 个 + 卷尺/激光测距仪 | 建立世界坐标系 | 待制作 |
| 棋盘格标定板 | 两台相机各自标定内参 | 待准备 |
| ESP32 + 74HC595 + LED | LED 计时板（曝光测量、双相机对时） | 待采购 |
| 小发光面直流 LED 点光源 | 拓展 A 影子线索；直流供电避免拖影条纹 | 待采购 |

两台普通单目相机可以组成双目：各自标定内参，再用同一组 ArUco 标志点标定到同一世界坐标系，并通过可验证的时间信息对齐。具体要求见任务清单第 4 节拓展 A。

---

## 7. 协作约定

本项目在开发机（DevPC）与现场小主机（EdgePC）之间切换：开工先 `git pull`，收工后 `git push`。
