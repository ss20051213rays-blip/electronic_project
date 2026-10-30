# 审核报告：可执行任务清单.md

> **审核范围**：仅对 `EE318_Tennis_Trajectory/docs/可执行任务清单.md`（460 行，2026-10-30 版）做事实核查。
> 交叉引用了仓库全部 9 个源文件、15 个配置/文档文件及项目日志 61 条更新记录。
> **未修改任何文件。**

---

## 问题总表（按严重度降序）

| # | 严重度 | 章节/行 | 简述 |
|:-:|:------:|---------|------|
| 1 | 🔴 严重 | §12.1 L448 | `field_layout.json` 字段不匹配被写成过去式"曾存在"，实际 **至今未修复** |
| 2 | 🔴 严重 | §3 阶段1 步骤5 L94 | 外参升级到"标志物角点约束"缺少对 `size_m` 字段的依赖说明 |
| 3 | 🟠 重大 | §3 阶段1 L83–100 | 代码盘点清单遗漏多项已知缺陷 |
| 4 | 🟠 重大 | §3 阶段1 步骤2 L92 | OpenCV 目标版本从未锁定，ArUco API 兼容策略不明 |
| 5 | 🟠 重大 | §3 阶段2 步骤1 L107 | `record_session.py` 依赖的采集类未确定 |
| 6 | 🟡 中等 | §3 阶段1 步骤4 L93 | "临时文件后替换"尚未实现，且计划未注明需新写 |
| 7 | 🟡 中等 | §3 阶段5 步骤1 L151 | 人工标注工作流缺少工具和格式规范 |
| 8 | 🟡 中等 | §3 阶段8 L208 / §9 L216 | N=20 样本的统计功效不足以支撑 P95 和置信区间 |
| 9 | 🟡 中等 | §3 阶段2 步骤4 L110 | 高帧率三帧抽取策略表述模糊 |
| 10 | 🟡 中等 | §3 阶段3 验收 L131 | 内参 RMS < 0.5 px 对普通 USB 相机偏严格 |
| 11 | 🔵 轻微 | §1.1 表格 L34 | "TrackNet/ONNX 代码存在"表述过于笼统 |
| 12 | 🔵 轻微 | §3 阶段2 步骤3 L109 | `infer_offline.py` 输出规格缺少检测器版本列 |

---

## 逐项详细说明

### 🔴 问题 1：`field_layout.json` 字段不匹配被错误地描述为历史问题

**原文** §12.1 第 3 条（L448）：
> `field_layout.json` 与标定加载代码**曾存在**字段不匹配

**事实**：截至本次审核，[`calibration_manager.py`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/src/calibration_manager.py) 的 `load_field_layout()` 仍然读取 `item["position_xyz"]`，而 [`field_layout.json`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/config/field_layout.json) 实际字段名为 `"center_world_m"`。**调用会抛出 `KeyError`，外参标定必然失败。** 项目日志 Update 56/58 也只是"发现"了此问题，并无修复提交。

**影响**：计划 §3 阶段1 步骤 3 正确列出了修复任务，但 §12.1 的"曾存在"措辞让读者误认为已修。

**建议**：
- 将 §12.1 改为"**仍存在**"并注明"修复安排在阶段 1 步骤 3"。
- 补充：JSON 还有 `size_m` 字段，代码完全未读取（关联问题 2）。

---

### 🔴 问题 2：角点约束升级的隐藏依赖

**原文** §3 阶段1 步骤 5（L94）：
> 将外参标定升级为多帧观测和标志物**角点约束**；使用鲁棒 PnP、LM 细化和几何健康检查。有效外参至少要求 4 个非共线标志点、重投影误差 ≤2 px。

**事实**：
- 当前 [`calibrate.py`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/src/calibrate.py) 的外参估计只使用每个标志物的 **中心点**（4 个角的均值），每个标志物贡献 1 个 3D–2D 对应。
- 若要改为"角点约束"（每个标志物贡献 4 个角点对应），代码必须从 `field_layout.json` 读取 `size_m` 来计算角点世界坐标。但 `CalibrationManager.load_field_layout()` **从未读取 `size_m`**，也没有角点排列约定。
- 计划 §3 阶段1 步骤 3 只说"明确标志物中心坐标、角点顺序和尺寸定义"，但没有说明需要修改 `load_field_layout()` 返回 `size_m`、也没有定义角点排列顺序（ArUco 标准为左上起顺时针或逆时针？）。

**影响**：步骤 3 和步骤 5 之间存在未声明的数据依赖——步骤 3 若不增加 `size_m` 读取和角点顺序定义，步骤 5 无法实施角点约束。

**建议**：
- 步骤 3 明确写入："`load_field_layout()` 返回值需同时包含中心坐标和 `size_m`；定义角点排列顺序为 OpenCV ArUco 的左上→右上→右下→左下（顺时针）"。
- 步骤 5 加注前置条件："依赖步骤 3 的标志物尺寸定义和角点约定"。

---

### 🟠 问题 3：阶段 1 代码盘点清单不完整

**原文** §3 阶段1（L89–100）列出了 7 个执行步骤，但遗漏了以下已知工程缺陷：

| 遗漏项 | 出处 | 影响 |
|--------|------|------|
| `run_demo.py` 的 `--skip-frames` 参数已定义但**从未使用** | 源码 L51 argparse | 死代码，误导用户 |
| `tracknet_detector.py` 的 `__main__` 测试调用不存在的 `process_frame()` 方法 | 源码 L177–204 | 模块自测脚本损坏 |
| `TrackNetDetector` 中 `self.frame_queue`（deque）初始化但从未使用 | 源码内部 | 死代码 |
| `src/capture.py` 的 `CameraCapture` 类**未被任何模块导入**；`run_demo.py` 使用自建 `VideoCaptureThreaded` | 源码对比 | 两套采集实现共存，职责不清 |
| `run_demo.py` 使用函数属性 `main._frame_buf` 存储可变状态 | 源码 L202–216 | 脆弱模式，容易在重构时丢失 |

**建议**：在阶段 1 步骤 1"盘点实际代码"中补充一份待清理项子清单，至少涵盖上述 5 项。

---

### 🟠 问题 4：OpenCV 目标版本悬而未决

**原文** §3 阶段1 步骤 2（L92）：
> 锁定并记录 OpenCV 版本；修复 ArUco `ids` 一维/二维差异兼容问题，禁止未经目标版本验证的标定结果入库。

**原文** §12.1（L448）：
> OpenCV 5.0 的 ArUco `ids` 维度曾导致索引错误

**事实**：
- [`calibrate.py`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/src/calibrate.py) 使用 **OpenCV ≥ 4.7 新 API**（`cv2.aruco.ArucoDetector` 类），而非旧版 `cv2.aruco.detectMarkers()` 函数。
- "ids 维度"问题指 OpenCV 5.0 将 `ids` 返回格式从 `(N, 1)` 改为 `(N,)`，但计划没有说明当前代码适配的是 4.x 还是 5.x。
- 项目环境安装指导（`README.md` 快速上手）写 `pip install opencv-contrib-python`，未锁定版本号。

**影响**：如果 DevPC 和 EdgePC 的 OpenCV 版本不同（一台 4.x 一台 5.x），标定代码可能在一端通过另一端崩溃，而计划未给出处理策略。

**建议**：
- 在步骤 2 中明确："选定 OpenCV ≥ 4.7 或 ≥ 5.0 中的一个作为目标；在 `requirements.txt` 或 `pyproject.toml` 中锁定版本范围"。
- 补充 `ids` 维度的具体兼容代码（如 `ids = ids.flatten()`），或声明只支持一个大版本。

---

### 🟠 问题 5：`record_session.py` 的采集类依赖未确定

**原文** §3 阶段2 步骤 1（L107）：
> 实现 `scripts/record_session.py`：保存原始全帧率视频、逐帧时间戳 CSV 和元数据 JSON

**事实**：
- [`src/capture.py`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/src/capture.py) 提供 `CameraCapture` 类（带 FPS 统计和帧时间戳），但**从未被 `run_demo.py` 使用**。
- `run_demo.py` 自带 `VideoCaptureThreaded` 类（线程化、基于 queue），但**不记录时间戳**。
- 阶段 2 要求"逐帧时间戳 CSV"，需要选定并统一采集后端。

**影响**：如果不先解决阶段 1 中"两套采集实现"问题，阶段 2 实现 `record_session.py` 时会再造第三套。

**建议**：
- 在阶段 1 步骤 1 或步骤 6 中加入："统一采集后端为一个类（建议基于 `CameraCapture` 增加线程化），`run_demo.py` 和 `record_session.py` 共用"。

---

### 🟡 问题 6：原子写入标注为计划要求但未标注为新增工作

**原文** §3 阶段1 步骤 4（L93）：
> 统一 `camera_calib.json` 的字段结构；写入采用**临时文件后替换**，避免中断时损坏配置。

**事实**：[`calibration_manager.py`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/src/calibration_manager.py) 的 `save_intrinsics()` 和 `save_extrinsic()` 当前执行 `json.dump()` 直接写入，**无原子写入逻辑**。

**影响**：计划陈述读起来像现有能力的确认，而实际上是需要新增的功能。不是阻塞问题，但可能导致工时低估。

**建议**：在步骤 4 中注明"当前为直接写入，需新增 `tempfile + os.replace` 逻辑"。

---

### 🟡 问题 7：2D 标注工作流缺少工具和格式规范

**原文** §3 阶段5 步骤 1（L151）：
> 从先导录像选取 100–200 帧，AI 给候选点，人工校正球心；对不可判读帧标记为不可标注，不能静默删除。

**事实**：
- 计划未指定标注工具（CVAT？LabelImg？自建 GUI？纯 CSV 手动编辑？）。
- 未定义标注文件格式（CSV 列名？JSON 结构？）。
- `infer_offline.py`（阶段 2 产出）的输出格式 `frame,t,u,v,conf,status` 未包含"人工校正列"。
- 100–200 帧的人工标注工时（§7.1 估算 2–3 h）可能低估，取决于工具。

**建议**：
- 在阶段 5 中增加："选定标注工具并定义标注 CSV 格式（至少包含 `frame, u_pred, v_pred, u_gt, v_gt, annotator, is_readable`）"。
- 在 §7.1 中将工时估算拆分为"工具准备"和"实际标注"两行。

---

### 🟡 问题 8：N=20 的统计功效

**原文** §3 阶段8（L208）：
> 录制至少 20 次有效抛球

**原文** §3 阶段9（L216）：
> 统计 RMSE、MAE、中位数、**P95**、成功覆盖率及**置信区间**

**问题**：
- 20 个样本估算 P95 本质上依赖最大值附近的 1 个样本，置信区间极宽（bootstrap 95% CI 可覆盖样本的 P75–P100）。
- RMSE 和 MAE 的 95% CI 在 N=20 时约为 ±30–40% 相对误差（假设正态），统计结论有限。
- 计划 §9 的措辞"把 15 cm 作为'可用'分析阈值之一而非保证值"是好的，但没有提到 N=20 下无法区分 15 cm 和 25 cm 的可能性。

**建议**：
- 增加一句："N=20 时 P95 估计不稳定；报告 P95 时同时注明样本量限制和 bootstrap CI 宽度，或改用 P90。"
- 若资源允许，建议 N≥30 以获得更有意义的分位数估计。

---

### 🟡 问题 9：高帧率三帧输入策略不够清晰

**原文** §3 阶段2 步骤 4（L110）：
> TrackNet 三帧输入若源帧率显著高于训练数据约 30 fps，按时间间隔抽取输入帧；保留原始录像不降采样。

**问题**：
- "按时间间隔抽取"没有指定间隔应该匹配训练数据的 33 ms（≈30 fps），还是固定为某个值。
- 如果相机是 60 fps，取隔一帧（60→30 fps 等效）还是隔两帧（60→20 fps 等效）？
- TrackNet 在训练时看到的运动幅度与帧间隔耦合，间隔错误会导致检测性能下降，但计划未设置验证步骤。

**建议**：明确公式："选取时间间隔最接近 33 ms 的帧对；在阶段 5 先导评估中对比 33 ms 和相邻帧两种策略的检出率。"

---

### 🟡 问题 10：内参 RMS < 0.5 px 可能过于严格

**原文** §3 阶段3 验收（L131）：
> 内参 RMS 目标 < 0.5 px

**讨论**：
- 对高质量镜头（工业相机、低畸变）和精心采集的 20–30 张标定图，0.3–0.5 px 是合理的。
- 但 §2.1 的相机描述为"先查明型号"的普通 USB 相机，可能存在较大桶形畸变或滚动快门伪影，0.5 px 并非总能达到。
- 计划有"阈值不达标时先复查...不放宽阈值硬通过"的兜底条款（L131），立场是对的。

**建议**：保留 0.5 px 作为目标，但增加："若相机畸变模型不足（如 5 参数无法拟合鱼眼），可尝试 8 参数或有理模型，仍不达标时记录实际 RMS 并分析对 3D 的影响。"

---

### 🔵 问题 11："代码存在"表述过于笼统

**原文** §1.1 表格第 1 行（L34）：
> TrackNet/ONNX 代码存在；室内精度未完成标注评估

**事实**：
- `tracknet_detector.py` 的 `__main__` 自测代码调用了不存在的 `process_frame()` 方法——该模块无法独立自测。
- `CameraCapture` 类存在但未被任何入口引用。
- 模型推理本身确实可用（ONNX 和 PyTorch 路径均经 Update 48/58 验证）。

**建议**：改为"TrackNet/ONNX **推理核心**可用；`tracknet_detector.py` 自测脚本损坏，`CameraCapture` 未集成。"

---

### 🔵 问题 12：离线检测 CSV 缺少检测器版本列

**原文** §3 阶段2 步骤 3（L109）：
> 对录像逐帧生成 `frame,t,u,v,conf,status` 结果

**讨论**：
- §5.1（L287）要求记录"算法版本"，但 CSV 列定义中没有版本字段。
- 若将来切换检测器（如颜色阈值对照），同格式 CSV 无法区分来源。

**建议**：CSV 中增加 `detector_version` 列，或在伴随的元数据 JSON 中记录。

---

## 计划的可靠之处

以下方面经核实**与代码/数据实际状态一致**，且设计合理：

| 方面 | 评价 |
|------|------|
| **§1.2 原则 1（单帧不是 3D 点）** | 正确。与项目日志 Update 56 的方法论转变一致。物理上必要。 |
| **§1.2 原则 3（真值独立）** | 严格且正确。§5.2 的真值表与 §4.1 A6 双目门槛互相呼应。 |
| **§1.2 原则 4（先导/测试分离）** | 实验设计上必要。按整次轨迹划分防止帧级泄漏，是正确做法。 |
| **§1.2 坐标约定** | $Y_w$ 向上、地面 $Y_w=0$、外参 $p_c=R_{w→c}p_w+t_{w→c}$。与 `solvePnP` 返回值和 `field_layout.json` 的 y=0 标志点一致。 |
| **§3 阶段4 步骤 6（重力诊断）** | 将拟合出的 $g$ 与 9.81 对比，是检测时间基准/坐标尺度错误的有效 sanity check。 |
| **§6 门禁 G1/G2** | 逻辑正确：先仿真通过 → 先导实测 → 正式测试。拓展受门禁约束，不会在主线未验证时产出伪结论。 |
| **§7.2 裁剪顺序** | 优先裁剪拓展、保留主线和真值，决策合理。 |
| **§9 风险预案** | 10 项风险覆盖了主要失败模式，降级策略务实。"时间问题排除前不汇报物理落点精度"是正确立场。 |
| **§10 SOP** | 现场操作流程详尽，包括相机碰触后的恢复步骤。 |
| **§11 MVP** | 最低可答辩版本定义诚实，不包含未验证的拓展。 |
| **§12.1 基线事实** | 除问题 1 的时态错误外，对空占位文件、空标定配置和演示局限的描述与代码一致。 |

---

## 建议的修订优先级

```mermaid
flowchart TD
    P0["🔴 P0: 修正 §12.1 时态 + 补全字段不匹配现状"]
    P1["🔴 P1: 阶段1步骤3/5 补充 size_m 依赖和角点约定"]
    P2["🟠 P2: 阶段1 补充完整代码盘点子清单"]
    P3["🟠 P3: 锁定 OpenCV 版本策略"]
    P4["🟠 P4: 统一采集后端，消除 CameraCapture 孤立"]
    P5["🟡 P5: 补充标注工具/格式、原子写入标注、帧间隔策略"]
    P6["🟡 P6: 增加 N=20 统计功效说明"]
    P7["🔵 P7: 细化表述和 CSV 格式"]

    P0 --> P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7
```

> [!IMPORTANT]
> **P0 和 P1 应在下一次计划修订中立即处理**——P0 是事实错误，P1 是会导致阶段 1 步骤 5 无法按计划执行的隐藏依赖。其余可在执行阶段 1 时逐步细化。

---

## 附录：代码与配置实际状态速查

| 文件 | 实际状态 | 计划引用 |
|------|---------|----------|
| [`camera_calib.json`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/config/camera_calib.json) | `{}`（空） | §12.1 ✅ 准确 |
| [`field_layout.json`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/config/field_layout.json) | 字段名 `center_world_m`，代码读 `position_xyz` | §12.1 ❌ 时态错误 |
| [`calibration_manager.py`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/src/calibration_manager.py) | 117 行，完整实现但 `load_field_layout()` 有 KeyError | §3 阶段1 步骤3 ✅ 已识别 |
| [`calibrate.py`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/src/calibrate.py) | 161 行，用新 ArUco API（≥4.7），只用中心点做 PnP | §3 阶段1 步骤5 ⚠️ 角点约束未提 size_m |
| [`run_demo.py`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/run_demo.py) | 273 行，可运行，退出无 join，死代码 | §3 阶段1 步骤6 ⚠️ 部分识别 |
| [`tracknet_detector.py`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/src/tracknet_detector.py) | 205 行，推理可用，`__main__` 损坏 | §1.1 ⚠️ 过于笼统 |
| [`capture.py`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/src/capture.py) | 75 行，完整但孤立，无调用方 | 计划 ❌ 未提及 |
| `ray_lift_3d.py` 等 6 个模块 | 已删除（原为空文件） | §12.1 ✅ 准确 |
| [`checkerboard_spec.txt`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/config/checkerboard_spec.txt) | 空模板 | §2.2 隐含但未显式标注 |
| [`camera_baseline.txt`](file:///Users/rats/Desktop/大三上/电子创新实验/EE318_Tennis_Trajectory/docs/camera_baseline.txt) | 空模板 | §3 阶段1 步骤7 ✅ 列为待填 |
| 个人待办 §1–5 | **全部未勾选** | §12.1 ✅ 一致 |
| 项目日志 Update 49–61 | 全部为计划/文档重写，无新功能代码 | §12.3 ✅ 一致 |
