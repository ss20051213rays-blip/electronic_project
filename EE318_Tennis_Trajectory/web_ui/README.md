# EE318 Web 控制台：实时球心与鹰眼回放

实时页和回放页都用米制 XYZ 三维直角坐标系绘制网球的位置：X 横向、Y 高度、Z 纵深，地面为 Y = 0。有有效三维拟合时显示球点及坐标读数；只有二维锁定时，不补画三维点。

## 启动真实相机控制台

在项目根目录运行。`tennis` 环境需已有项目的 OpenCV 和分析依赖。

```bash
conda run -n tennis python -m pip install -r EE318_Tennis_Trajectory/web_ui/server/requirements.txt
conda run --no-capture-output -n tennis python EE318_Tennis_Trajectory/web_ui/start_web.py --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000/>。接入 LRCP V720P、授予系统相机权限，并确认 [camera_calib.json](../config/camera_calib.json) 的当前外参有效。默认相机设备号为 0，可在启动服务前设置 `EE318_CAMERA_DEVICE`。不要同时在原生 Tennis Live 和 Web 中打开同一设备。

1. 点击「启动相机追踪」，等左侧画面出现。未接相机或外参无效时会提示失败。
2. 点击「开始本次录制」后手动抛球。录制尝试保留最近两秒内的 JPEG 预滚，帧数上限为标称帧率的两倍。
3. 点击「停止本次录制」→「打开本次回放」。相机可以继续运行；直接「停止相机」也会结束当前录制。每次录制使用独立目录，不覆盖上一次。

录制将 MP4、逐帧 JPEG、整纳秒时间戳 CSV 和回放清单保存在本机 `web_ui/recordings/<session>/`。网页回放按原始帧号配对，并按采集时间差慢放；MP4 轨道则使用固定的标称帧率。默认只监听本机，不上传录制；若主动绑定局域网，网络客户端也可访问控制台及录制，勿暴露到公网。只看离线回放时可用静态 HTTP 服务，静态模式不支持相机 API。

## 第 23 组开发回放

第 23 组只用于开发与回归测试。本机没有回放包时，在项目根目录从原片生成：

```bash
conda run -n tennis python EE318_Tennis_Trajectory/scripts/build_shot_replay.py
```

访问 <http://127.0.0.1:8000/shot_replay.html>，或在首页点「鹰眼回放」；其他试次通过「回放列表」打开。可逐帧、拖动、以 0.1×～1× 播放及旋转 3D 视角。回放含原片 F179–F305，原片与回放影像仅留本机。

| 书签 | 预期读数 |
| --- | --- |
| F190 | 有二维锁定球心；观测不足，不显示预测或三维球位。 |
| F249 | 球心 X/Y/Z = 61.71 / 46.69 / 171.65 cm；预测 X/Z = 87.00 / 172.28 cm，预计 105.29 ms 后触地。 |
| F262 | 首次显示视频估读参考 X/Z = 85.63 / 180.92 cm；没有新的预测。 |

「事后重建」只叠加完整弧段，不改变当时的预测。视频估读参考不是卷尺真值，也不代表实机预测精度或显示延迟。

## 软件验证与实机验收边界

- 控制台通过 `/api/live/preview` 成对读取 JPEG 和同帧的 MonoBallTracker／重力拟合结果。独立 MJPEG 接口 `/api/video_feed` 和 WebSocket 遥测仍可用，但控制台不把它们的最新值直接拼接。实时预览可跳过中间帧，不代表相机丢帧。
- 软件验证覆盖无相机错误、720p 同帧映射、无有效拟合不画三维点、录制封口及第 23 组回放。测试客户端依赖见 [test-requirements.txt](server/test-requirements.txt)；回放浏览器检查见 [verify_shot_replay_browser.mjs](../../tests/verify_shot_replay_browser.mjs)，需要 Node 22+ 和启用 WebGL 的本地 Chromium DevTools 端口。
- 实机接入后待测：实际采集与显示 FPS、摄像头掉帧、端到端延迟，以及录制停止到可回放的等待时间。当前采集循环仍串行处理分析、JPEG 编码和录制写入，不保证达到 120 FPS；浏览器轮询的约 30 Hz 上限也不是实测显示帧率。
- 外参在线重估、自动切球和反弹分段尚未接入这条 Web 链路，详见[执行清单](../../docs/可执行任务清单.md)。

## 暂停录制并复核（Mono 实时 + 异步预测 + TrackNet 灰度复核 + 离线三维重算）

控制台新增「输入源」下拉框（`真实相机` / `第 23 组测试输入（归档原片）`）与「暂停录制并复核」按钮：

1. 启动服务：
   ```bash
   conda run --no-capture-output -n tennis python EE318_Tennis_Trajectory/web_ui/start_web.py --host 127.0.0.1 --port 8000
   ```
   可选环境变量：`EE318_CAMERA_DEVICE`（相机设备号）、`EE318_TRACKNET_MODEL_PATH`（覆盖默认 `TrackNet_Training/exps/public_gray_base/tracknet_public_gray.onnx`）、`EE318_TRACKNET_THREADS`（限制 ONNX `intra_op_num_threads`，默认 `2`）。
2. 无相机验证：在 <http://127.0.0.1:8000/> 选择「第 23 组测试输入（归档原片）」→「启动相机追踪」→「开始本次录制」→ 等待球体经过飞行区间 →「暂停录制并复核」。
   - 「暂停录制并复核」会封存本段并提交顺序后台复核任务，**不停止相机/测试输入预览**；恢复录制自动创建新片段目录。
   - 状态持久化于 `web_ui/recordings/<clip_id>/review_state.json`：`录制中 → 保存中 → 等待复核 → TrackNet 复核中 → 三维重算中 → 可回看 / 复核失败 / 未复核`。页面刷新后自动读取进度；重复点击不会重复入队。
3. 每次复核独立保存以下产物（均按原始帧号对齐，不覆盖原始 Mono 记录）：
   - `mono_realtime.json`（录制时 Mono 二维追踪与因果异步预测）
   - `tracknet_review.json`（TrackNet 灰度模型复核、与 Mono 对照类别及采纳/拒绝原因）
   - `offline_3d.json`（按断轨/触地拐点分段的事后重力约束三维重建）
   - `calibration_snapshot.json`、`timestamps.csv`、`telemetry.csv`、`capture.mp4`、`frames/<frame>.jpg`（无标记原图）、`manifest.json`
4. 点击「打开回放」：左侧默认保留录制时 Mono 球心，可用「显示 TrackNet 复核」开关独立叠加橙色 TrackNet 标记；右侧米制 XYZ 坐标系由同一原始帧号驱动，无有效三维解或触地拐点帧自动隐藏球点。复核失败时原始录制仍可打开，但横幅明确标示「未复核」。
