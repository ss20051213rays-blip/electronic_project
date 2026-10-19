# EE318 Tennis Trajectory 部署工程

网球单目 3D 轨迹重构与激光落点实体指引主线部署工程。按照“远程 DevPC 研发 + 本地 Linux EdgePC 现场部署/演示 + ESP32 激光舵机下位机”组织。

## 目录结构
- `src/`：采集、标定、检测、3D 重构、滤波、可视化与串口通信模块
- `scripts/`：离线推理、性能摸底、ONNX 导出与一键边缘演示脚本
- `config/`：相机内外参标定数据与球场几何布局配置
- `data/`：原始视频库 (`raw_videos/`)、测试短片段 (`test_clips/`)、标定图像与输出结果
- `models/`：TrackNet PyTorch 满血模型、ONNX 与 CPU 优化 INT8 模型
- `docs/`：详细可执行任务清单、双机硬件参数与基准测试记录
- `run_demo.py`：主线实时综合演示入口

## 开发与运行约定
1. 最终验收以 Linux EdgePC 的真实相机闭环与 ESP32 实体激光落点为准。
2. 代码全量使用 `pathlib` 与标准相对路径，具备自动路径回退查找能力。
3. 原始长视频已归档至 `data/raw_videos/`，大文件遵循 `.gitignore` 规范。
4. 全流程设计方案与接口规范见 [`docs/可执行任务清单.md`](docs/可执行任务清单.md)。
5. 硬件器材选型与报销规范见根目录 [`器材采购清单.md`](../../器材采购清单.md)。

## 核心架构：边缘端异步追踪引擎 (Update 48 架构)
针对 EdgePC 弱 CPU 算力痛点，工程彻底剔除了存在累积误差的旧版“时光机追溯循环”，实现了高效稳健的异步追踪：
- **前台极速稳帧**：主线程仅执行 1ms 耗时的 Lucas-Kanade (LK) 光流法，配合定长缓存死锁 24 FPS 影院级流畅度。
- **后台深度追踪**：AI 线程在 `Queue(maxsize=1)` 的单槽弃帧信箱保护下运行 TrackNet INT8 ONNX 模型，限制 4 核以内防止 CPU 热节流。
- **单行峰值解码**：采用超极速 `cv2.minMaxLoc` 单行提取 Heatmap 最高置信度坐标，从根源上消灭了轮廓筛选导致的“认人头假阳性”。
- **滑行安全保护**：引入 `MAX_LK_COAST = 3` 计数器，光流失效超 3 帧立即放弃跟球等待 AI，彻底消灭绿框盲飞。

## 快速运行指令
```bash
# 1. 运行离线网球比赛视频测试 (自动在 data/raw_videos 寻找视频)
python run_demo.py --video tennis_court_level_match.mp4 --model models/tracknet_full_int8.onnx

# 2. 连接 USB 相机运行现场演示 (启动自动预检外参，按 'r' 键随时触发热重估)
python run_demo.py --device 0 --model models/tracknet_full_int8.onnx --max-fps 24.0

# 3. 现场外参单独标定
python run_demo.py --mode calibrate_extrinsic --device 0 --frames 8
```

## 关联文档与协同
- 必须由人工执行的线下/硬件操作见根目录：[`个人待办任务清单.md`](../../个人待办任务清单.md)
- 每次开始与结束工作必须查阅与同步根目录：[`项目日志.md`](../../项目日志.md)
- 多机协作守则：**上机必 git pull，下机必 git push**！
