# EE318: 网球单目 3D 轨迹重构与激光落点实体指引系统
*(Edge-Deployed Monocular Tennis Trajectory Reconstruction with On-Demand Extrinsic Re-estimation and Laser Impact Actuation)*

[![Course](https://img.shields.io/badge/Course-EE318%20Advanced%20Electronic%20Experiments-blue.svg)](#)
[![Platform](https://img.shields.io/badge/Platform-EdgePC%20%7C%20DevPC%20%7C%20ESP32-green.svg)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](#)
[![License](https://img.shields.io/badge/License-Academic-orange.svg)](#)

本项目为南方科技大学**高级电子科学实验（EE318）/ 电子创新实验**综合项目。针对传统网球鹰眼系统依赖昂贵多机位、固定标定不可迁移、且缺乏物理交互的痛点，设计并实现了**单相机便携部署、外参随时按需重估、弱算力边缘端极速跟球，并通过 ESP32 双轴舵机激光云台将预测落点实时投射在球场真实地面**的端到端软硬件闭环系统。

---

## 目录
- [1. 系统核心架构与创新亮点](#1-系统核心架构与创新亮点)
- [2. 全项目工程目录导航](#2-全项目工程目录导航)
- [3. 核心权威文档入口](#3-核心权威文档入口)
- [4. 快速上手指南](#4-快速上手指南)
- [5. 边缘端部署与双机协同准则](#5-边缘端部署与双机协同准则)

---

## 1. 系统核心架构与创新亮点

```text
现场相机摆放/移动
      ↓
实时捕捉场地已知 ArUco 标志点
      ↓
按需热重估外参 (solvePnPRansac) ──[姿态/重投影健康自检]──> 屏幕左上角变绿提示 3D VALID
      ↓
实时视频采集 ──> TrackNet 2D 异步追踪 (Update 48 架构: LK光流稳帧 + 单行峰值解码)
      ↓
单目 3D 几何反投影 ──> 地面约束/高度模型 ──> 卡尔曼滤波平滑
      ↓
动力学抛物线落点外推预测
 ├── 屏幕 2D/3D 立体渲染与虚拟落点圆环
 └── 后台非阻塞串口通信 ($HIT 报文, 耗时 <0.1ms)
       ↓
     ESP32 双核主控 (空间逆运动学 IK 解算 + LEDC 硬件 PWM)
       ↓
     双轴金属齿舵机云台毫秒级偏转 ──> 5V 绿光激光提前 150ms 投射地面真实落点！
```

### 三大核心技术创新
1. **外参按需热重估与解耦机制**：
   - 彻底打破“标定一次即绑死”的局限，内参（相机自身畸变）与外参（球场相对位姿）解耦；
   - 移动相机或换场地后，只需按下键盘 `r` 键，系统即可在 15 秒内自动通过场地 ArUco 重新解算有效外参并原子更新，附带严密的异常降级失效保护。
2. **极弱算力 CPU 边缘端高帧率追踪（Update 48 终极架构）**：
   - 针对无独显的 EdgePC 小主机，采用多线程生产者-消费者读流；
   - 前台采用 Lucas-Kanade (LK) 极速光流锁定 24 FPS 观感，后台单槽弃帧信箱运行 TrackNet INT8 ONNX 模型；
   - 采用单行 `cv2.minMaxLoc` 峰值提取，彻底消灭旧架构“时光机追溯”的累积延迟与人头误识别假阳性。
3. **机电一体化实体交互闭环（方案一落地）**：
   - 摆脱纯软件预测的空洞感，引入 ESP32 下位机与双自由度 MG90S 舵机云台；
   - 视觉算法外推落点瞬间经串口广播，下位机执行三维空间逆运动学（IK）解算，控制高亮绿光激光在球落地前毫秒级打向物理落点，极具现场答辩冲击力。
4. **场地解绑与自适应动态拓宽 3D 观察空间 (Auto-expanding 3D Box)**：
   - 摆脱网球场物理束缚，完全支持实验室、活动室、走廊等任意室内场地；
   - 3D 模型初始构建代表真实世界 $2\text{m}$ 空间的立体线框盒子，高频标定并打印网球三维坐标 $(X_w, Y_w, Z_w)$；当网球飞行脱离现有边界时，系统自动动态拓宽三维线框与网格，自适应缩放视口。

---

## 2. 全项目工程目录导航

为保障项目规范化，仓库划分为主线工程、训练微调、下位机固件与标准化文档体系：

```text
.
├── README.md                      # [本文档] 项目顶层架构与全景导航
├── 项目日志.md                    # [开发日志] 全周期开发进度、技术重构与踩坑日志 (已记录至 Update 51)
├── 个人待办任务清单.md             # [人工待办] 必须由人工操作的硬件连接、标定采集与现场实测总表
├── 器材采购清单.md                 # [唯一采购清单] 全冗余硬件采购 BOM、技术选型与免入库报销规范
│
├── docs/                          # [项目文档中心]
│   └── references/                # 学术论文与理论依据 (TrackNetV4 与单目 3D 论文及解读)
│
├── tools/                         # [开发工具与环境]
│   └── Miniconda3-latest-MacOSX-arm64.sh # 环境安装脚本 (已配置 gitignore)
│
├── firmware/                      # [嵌入式机电下位机工程]
│   └── esp32_laser_gimbal/        # ESP32 逆运动学舵机激光云台固件 (含 Arduino 源码与接线说明)
│
├── TrackNet_Training/             # [模型训练与压缩工程]
│   ├── start_training.ps1         # 一键数据集生成与 30% 物理通道剪枝微调流水线
│   └── main.py / gt_gen.py        # 训练主程序与 Ground Truth 热力图生成
│
└── EE318_Tennis_Trajectory/       # [主线部署与演示工程]
    ├── run_demo.py                # 主演示程序 (支持2D/3D/按键外参重估/下位机联动)
    ├── config/                    # 标定参数 (camera_calib.json) 与场地布局 (field_layout.json)
    ├── data/                      # 标定图片、结果输出及原始测试长视频库 (raw_videos/)
    ├── models/                    # ONNX / INT8 量化模型及 PyTorch 满血权重
    ├── scripts/                   # 离线推理、帧率测试、ONNX 导出与一键边缘运行脚本
    ├── src/                       # 核心算法库 (采集/标定/检测/3D重构/卡尔曼/串口控制)
    └── docs/                      # 部署工程技术报告与《可执行任务清单.md》
```

---

## 3. 核心权威文档入口

| 文档名称 | 存放路径 | 核心内容与阅读指引 |
|---|---|---|
| **个人待办任务清单** | [`个人待办任务清单.md`](个人待办任务清单.md) | **人工专属**：室内硬件配置、标定拍摄、球场实测与验收必办任务 |
| **可执行任务清单** | [`EE318_Tennis_Trajectory/docs/可执行任务清单.md`](EE318_Tennis_Trajectory/docs/可执行任务清单.md) | **系统蓝图**：四大终极效果、双模交付路线、数学推导与契约 |
| **开源项目复用清单** | [`开源项目复用清单.md`](开源项目复用清单.md) | **生态复用**：除 TrackNet 外可直接复用的 GitHub 开源项目详细清单 |
| **器材采购清单** | [`器材采购清单.md`](器材采购清单.md) | **报销必备**：全链路双机热备 BOM、选型标准、财务报销与开票规范 |
| **项目日志** | [`项目日志.md`](项目日志.md) | **进展留痕**：详细记录每一次技术演进、Bug 修复与版本迭代 |
| **参考文献说明** | [`docs/references/README.md`](docs/references/README.md) | **理论基础**：TrackNet 目标检测与单目几何反投影的核心论文 |

---

## 4. 快速上手指南

### 4.1 环境准备
```bash
# 1. 创建并激活 Python 3.10+ 环境
conda create -n tennis python=3.10 -y
conda activate tennis

# 2. 安装核心依赖
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu
pip install opencv-contrib-python onnxruntime numpy scipy pandas pyserial
```

### 4.2 运行主程序演示
```bash
# 运行离线网球视频追踪测试 (默认启用异步多线程，锁帧 24 FPS 观感丝滑)
python EE318_Tennis_Trajectory/run_demo.py --video tennis_court_level_match.mp4 --model models/tracknet_full_int8.onnx

# 现场连接 USB 相机运行实时 3D 追踪 (启动时自动校验外参，按 'r' 键可现场快速重估)
python EE318_Tennis_Trajectory/run_demo.py --device 0 --model models/tracknet_full_int8.onnx
```

### 4.3 方案一下位机 ESP32 烧录与联调
1. 使用 Arduino IDE 打开 [`firmware/esp32_laser_gimbal/esp32_laser_gimbal.ino`](firmware/esp32_laser_gimbal/esp32_laser_gimbal.ino)；
2. 硬件连线：水平舵机接 GPIO 18，垂直舵机接 GPIO 19，激光控制接 GPIO 23；
3. 将开发板插入 EdgePC USB 口，程序开机自动握手回正，主程序预测落点时即刻触发激光实体打点。

---

## 5. 边缘端部署与双机协同准则

### 多机协作“黄金习惯”
本项目在远程开发机（DevPC）与现场小主机（EdgePC）之间频繁切换：
- **开工第一件事**：打开终端，第一条命令永远是 `git pull`。
- **收工最后一件事**：完成测试，最后一条命令永远是 `git push`。

遵守“上机先 pull，下机必 push”原则，确保多机协作无冲突！

