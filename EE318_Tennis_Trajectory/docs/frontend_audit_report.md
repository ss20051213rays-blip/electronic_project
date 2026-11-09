# EE318 前端控制台 (web_ui) 全方位架构、规范与功能审计报告

> **报告版本**：v1.0.0  
> **审计日期**：2025年11月  
> **审计范围**：`EE318_Tennis_Trajectory/web_ui/`（包含 `index.html`, `css/`, `js/`, `server/`, `start_web.py`）及根目录快捷软链接  
> **依据规范**：[`EE318_Tennis_Trajectory/docs/可执行任务清单.md`](../EE318_Tennis_Trajectory/docs/可执行任务清单.md) 第 6.3 节《边缘设备前端交互界面（Web / 轻量 GUI）设计与集成》、阶段一与阶段二算法数据链规范  
> **审计专家**：`frontend_auditor`（前端架构与全方位代码审计专家）

---

## 1. 执行摘要与整体评估

本审计针对单目网球 3D 轨迹重构与落点预测工程的轻量 Web 前端控制台（`web_ui/`）开展全方位代码质量、系统架构、离线依赖、容灾网络、渲染管线、跨端体验与测试闭环审查。

### 1.1 总体评价
当前前端工程已搭建起良好的科技感暗黑 HUD 控制台基础雏形，成功集成了本地离线 Three.js 3D 虚拟网球场、Canvas 2D 准星 HUD、落点预测裁判看板、模式 A（实时）与模式 B（离线复盘）双模切换，以及开箱即用的离线重力抛物线物理仿真器（`MockPhysicsSimulator`）。基础结构通过了现有的 6 项静态资产基础测试。

### 1.2 关键审计发现（风险摘要）
在深入的代码逻辑审查、运行时链路模拟与多端跨设备评估中，共发现 **14 项具体缺陷与优化点**，其中 **Blocker（阻断级）3 项、High（严重级）5 项、Medium（中级）4 项、Low（轻微/优化建议）2 项**：
1. **[Blocker] 离线 CSV 格式解析与阶段二产物完全不兼容**：`replay_engine.js` 预期的表头与 `scripts/infer_offline.py` 标准导出的 7 列 CSV（`frame,t,u,v,conf,status,detector_version`）字段名及空值格式不一致，导致导入后坐标全部为 `NaN` 或 0，复盘功能失效；
2. **[Blocker] 3D 自适应空间盒每帧重建无 `dispose` 导致 WebGL 严重内存泄漏**：网球外拓时频繁 `new THREE.BoxGeometry` 与 `new THREE.LineBasicMaterial` 但从未调用底层 GPU 显存释放，几分钟内即可引发 WebGL Context 丢失与页面崩溃；
3. **[Blocker] FastAPI WebSocket 缺少广播循环导致前端接入真实推流时画面冻结**：`/ws` 仅在建立握手时推发 1 次遥测快照，随后陷入仅接收不发送的阻塞状态；而前端收到第 1 条消息即自动停止本地仿真器，导致画面永久卡死定格；
4. **[High] 2D HUD 画布未适配 Retina / 高 DPI 屏幕**：未引入 `window.devicePixelRatio` 缩放，在 MacBook Pro、iPad 及现代高清屏上渲染模糊泛白，准星与尾迹呈现明显锯齿；
5. **[High] 2D 坐标映射硬编码 1920×1080**：未对 720p（1280×720）或其它分辨率视频进行动态自适应归一化，导致非 1080p 视频源下准星位置发生 33% 严重位移；
6. **[High] 缺少线程安全信箱（Mailbox / RingBuffer）与算法主进程推流通道**：FastAPI 后端与 `run_demo.py` 无实际 IPC 或接口桥接，无法动态接收真实推理视频帧与落点协方差数据；
7. **[High] `start_web.py` 与 `server/app.py` 模块导入路径在特定工作目录下引发 `ModuleNotFoundError`**；
8. **[High] 自动化测试仅停留在静态文件存在性断言，JS 业务算法与 API 端点缺乏单元测试覆盖**。

---

## 2. 缺陷与优化清单汇总矩阵 (Audit Defect Matrix)

| 编号 | 缺陷分类 | 严重级别 | 涉及文件与行号 | 缺陷现象与技术成因 | 建议解决措施 | 承接下游任务 |
|---|---|---|---|---|---|---|
| **BUG-01** | 数据协议 | **Blocker** | `js/replay_engine.js:52-78`<br>`index.html:150-155` | 离线 CSV 解析器仅匹配 `ball_u, ball_v, timestamp_ns`，与 `scripts/infer_offline.py` 真实输出 `frame,t,u,v,conf,status,detector_version` 不匹配，空值被解析为 `NaN`，导致 3D 坐标计算崩溃。 | 重构 CSV 解析器，自适应支持阶段二标准 7 列、录制时间戳 CSV 与旧版格式；处理漏检空字符串为合法跳过/补间。 | `t3` (图形/数据), `t4` (测试) |
| **BUG-02** | 图形渲染 | **Blocker** | `js/court3d.js:237-252`<br>`js/court3d.js:268-275` | `updateAdaptiveBoundingBox` 动态拓宽时，频繁 `new BoxGeometry` / `new LineSegments`，旧 Geometry 与 Material 从未 `dispose()`，导致 GPU VRAM 持续泄漏。 | 改为复用单例线框立方体，通过 `scale.set` / `position.set` 变换；或在重建前严密递归调用 `dispose()`。 | `t3` (渲染优化) |
| **BUG-03** | 网络协议 | **Blocker** | `server/app.py:102-126`<br>`js/app.js:107-116` | WebSocket 连接建立后仅推送 1 条遥测快照便停止，前端收到后停用仿真器，造成界面永久冻结；后端缺乏主动推流心跳循环。 | 后端启动异步推流任务（30 FPS / 60 FPS）；前端增加推流超时自愈回退仿真保护。 | `t3` (网络容灾) |
| **BUG-04** | 高DPI支持 | **High** | `js/hud2d.js:37-41` | Canvas 宽高直接取 CSS 像素，未乘 `window.devicePixelRatio`，Retina 屏（Mac/iPad）上画面模糊、锯齿明显。 | 采用 `dpr = window.devicePixelRatio`，设置物理像素 `canvas.width = rect.width * dpr`，并 `ctx.scale(dpr, dpr)`。 | `t3` (渲染管线), `t2` (UI) |
| **BUG-05** | 坐标映射 | **High** | `js/hud2d.js:124-127`<br>`js/hud2d.js:145-146` | 准星与尾迹坐标硬编码除以 1920×1080，无法支持任务清单 6.3 要求的 720p（1280×720）视频流，坐标偏移 33.3%。 | 引入动态 `sourceResolution: { width, height }`，支持根据视频流自适应更新。 | `t3` (渲染管线) |
| **BUG-06** | 解耦架构 | **High** | `server/app.py:30-50`<br>`server/app.py:75-95` | 边缘后端缺少任务清单 6.3 要求的线程安全信箱（Mailbox / RingBuffer），无外部推理进程推流与 MJPEG 视频流端点。 | 引入 `TelemetryRingBuffer` 类；增设 `/api/telemetry/push` 与 `/api/video_feed`（MJPEG 流）。 | `t3` (网络通信) |
| **BUG-07** | 启动规范 | **High** | `start_web.py:12-17`<br>`server/app.py:155` | `start_web.py` 在 `web_ui` 目录下启动时，`uvicorn` 加载字符串 `"EE318_Tennis_Trajectory.web_ui.server.app:app"` 无法解析导致闪退。 | 统一修正模块路径，使用直接传入 `app` 实例或兼容性路径判断。 | `t3` (后端工程) |
| **BUG-08** | 质量门禁 | **High** | `tests/test_stage6_web_ui.py` | 仅有 6 项 Python 静态断言，前端 JS 核心算法（欧氏距离核算、CSV 解析、状态机、坐标变换）测试覆盖率为 0。 | 扩充全链路端到端与数据逻辑测试集，构建自动化测试套件。 | `t4` (测试验收) |
| **BUG-09** | 容灾自愈 | **Medium** | `js/stream_client.js:30-80` | WebSocket 重连采用固定 4000ms 轮询，无指数退避与抖动保护；多次并发 `connect()` 导致多重连接泄漏。 | 引入指数退避重连（1s、2s、4s、8s、max 10s）；连接状态机互斥锁；断开自动降级回退。 | `t3` (容灾自愈) |
| **BUG-10** | 跨端响应 | **Medium** | `css/style.css:169-181`<br>`css/style.css:278-292` | 容器 `height: calc(100vh - 60px); overflow: hidden;`，在 iPad 竖屏与手机屏上底部看板被截断，卡片无自适应流动。 | 重构媒体查询（`@media (max-width: 1024px)` 与 `768px`），优化移动端滚动与弹性布局。 | `t2` (UI/UX 优化) |
| **BUG-11** | 视觉体验 | **Medium** | `index.html:15-180`<br>`css/style.css:25-35` | 界面全量依赖系统 Emoji（🎾, 📡, 🦅, ⚡, 📹），在缺少彩色 Emoji 字体的 Linux/Windows 演示端显示为黑白乱码/框框。 | 替换为现代轻量内联 SVG 图标库或 CSS 纯矢量图形，提升工业级科技感质感。 | `t2` (视觉体系) |
| **BUG-12** | 交互动效 | **Medium** | `css/style.css:295-330`<br>`js/app.js:65-75` | 触地瞬间 IN / OUT 判定动效生硬，缺乏具有科技感的冲击波/闪烁微交互，落点置信椭圆未动态脉冲渲染。 | 为裁决横幅与 3D 场地着陆点增加 Spring 缓动动效与置信度雷达脉冲光环。 | `t2` (动效交互) |
| **BUG-13** | 性能防热 | **Low** | `js/court3d.js:319-328`<br>`js/hud2d.js:63-66` | 两个独立 `requestAnimationFrame` 无限制循环，后台页面依然满帧渲染，导致平板与笔记本无谓耗电发热。 | 引入 Page Visibility API（`document.visibilityState`）与脏标记渲染控制，休眠省电。 | `t3` (性能优化) |
| **BUG-14** | 防御编码 | **Low** | `js/app.js:20-80` | `handleTelemetry` 缺少对 `null`/`undefined` 的深度解构防护，上游丢球或未检出时易抛出 Uncaught TypeError。 | 统一使用可选链操作符 `?.` 与安全默认值。 | `t2`, `t3` |

---

## 3. 六大核心维度深度技术剖析

### 3.1 代码架构与目录规范 (Architecture & Code Standards)
- **前后端结构规范**：工程结构清晰，前端资源集中于 `web_ui/`，根目录软链接配置合理，符合单目 3D 项目规范。
- **全局作用域污染**：各模块在浏览器全局对象 `window` 上直接挂载 `Court3DVisualizer`、`HUD2DVisualizer` 等。在现代工程实践中，建议保持开箱即用原生 `<script>` 引入的同时，对状态与事件统一封装在命名空间 `window.EE318` 下，避免全局命名冲突。
- **DOM 查询效率问题**：`app.js` 的 `handleTelemetry` 在每帧（30~60 FPS）中重复调用 `document.getElementById('hud-uv')`、`document.getElementById('land-x')` 等多达 15 次，未对 DOM 节点进行预先缓存，在高刷屏幕下存在不必要的 DOM 查询开销。

### 3.2 离线依赖完整性 (Offline Dependency Integrity)
- **核心类库离线化**：`libs/three.min.js`（v0.128.0，589 KB）与 `libs/OrbitControls.js`（26 KB）已完整本地化，完全杜绝了对 cdnjs、unpkg 等外网源的引用。经静态全文检索验证，前端 HTML/CSS/JS 中零外网 CDN 资源请求，断网验收门限完全满足。
- **跨平台字体与图标完整性**：当前界面广泛采用 Unicode Emoji 作为图标。这在 macOS / iOS 上显示良好，但在 Ubuntu / EdgePC 嵌入式 Linux 环境下，极易退化为单色轮廓或字符框（`□`）。必须引入离线 SVG 图标，确保全离线工业答辩演示效果统一。

### 3.3 异常处理与网络通信容灾 (Exception Handling & Network Resilience)
- **断网自愈与仿真回退闭环**：
  当前设计支持在无网络时启动 `MockPhysicsSimulator`，这一设计非常优秀。然而一旦 WebSocket 连接建立后，只要收到一条消息就会无条件关闭仿真器。如果局域网推流意外中断或 FastAPI 进程异常退出，界面缺少自动无缝回退到仿真模式的机制，导致画面停滞。
- **WebSocket 重连雪崩与死锁防护**：
  `StreamClient` 的 `scheduleReconnect` 使用固定的 4000ms 定时器。若用户频繁切换网络或反复点击连接，未先清理原有 `ws` 实例与定时器，会导致多个 WebSocket 实例并发重连，占用边缘后端连接句柄。必须实现严格的单例连接生命周期管理与指数退避（Exponential Backoff）。

### 3.4 跨端响应式布局与移动触控 (Cross-device Responsive Layout)
- **多端视口适配分析**：
  任务清单 6.3 明确指出前端需支持局域网平板电脑（iPad）、手机与大屏演示本。
  - **大屏模式（$\ge 1200\text{ px}$）**：左 2D HUD + 右 3D Three.js（双栏等宽），底部三栏看板（裁判 + 运动学 + 控制台），布局紧凑合理；
  - **平板横屏（$1024\text{ px}$）**：由于固定高度 `calc(100vh - 60px)` 与过大 padding，底部看板发生内容溢出截断；
  - **平板竖屏与手机端（$\le 768\text{ px}$）**：2D 与 3D 视口纵向堆叠后，高度固定导致下方控制台被挤出屏幕，用户无法快捷点击“一键重估外参”和“真值核算”。需要支持流式高度自适应与视口折叠面板（Accordion/Tab）。
- **3D 视口手势冲突**：
  在 iPad 上单指滑动 3D 场地时，默认会触发整个浏览器页面的上下滚动。需在 `court-canvas-container` 上显式设置 `touch-action: none;`，并将手势操作完全委托给 `OrbitControls`。

### 3.5 高 DPI / Retina 屏幕高清支持 (HiDPI / Retina Screen Support)
- **2D Canvas 模糊度根因**：
  在 Retina 屏幕（如 MacBook、iPad Retina 屏，`devicePixelRatio = 2`）上，`video-canvas` 的真实渲染分辨率仅为 CSS 尺寸的一半，浏览器自动对其进行双线性插值放大，导致网球准星、尾迹光晕及雷达网格呈现毛刺与模糊。
- **修复方案**：
  ```javascript
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  canvas.style.width = `${rect.width}px`;
  canvas.style.height = `${rect.height}px`;
  ctx.scale(dpr, dpr);
  ```
- **Three.js 容器尺寸瞬态 0 防护**：
  窗口改变大小或视口在 Tab 间切换时，容器 `clientWidth` 可能瞬时为 0。直接执行 `camera.aspect = width / height` 将产生 `Infinity` 或 `NaN`，引发三维投影矩阵失效。需在 `onResize()` 中加入最小宽高防御（`Math.max(1, width)`）。

### 3.6 前后端解耦协议与数据链流式传输 (Frontend-Backend Decoupling Protocol)
- **阶段二 CSV 数据回放协议失配（核心阻断级缺陷）**：
  阶段二离线推理脚本 `scripts/infer_offline.py` 严格输出 7 列：
  ```csv
  frame,t,u,v,conf,status,detector_version
  10,0.333333,1290.00,201.00,220,detected,TrackNetV2_ONNX
  ```
  而当前前端 `replay_engine.js` 读取时寻找字段：`ball_u`、`ball_v`、`timestamp_ns`，全部落空（`indexOf` 返回 -1），直接降级取 0，且将漏检空值解析为 `NaN`。必须在 `replay_engine.js` 中建立鲁棒的多模式解析器：
  - 兼容字段别名映射：`u` / `ball_u` / `x`，`v` / `ball_v` / `y`，`t`（秒）/ `timestamp_ns`（纳秒）；
  - 严格校验 `status`：对 `missed`、`insufficient_frames`、`warmup` 帧进行平滑插值或标记不可见，杜绝 `NaN` 污染三维坐标。
- **线程安全信箱（Mailbox / RingBuffer）与多源广播**：
  遵循任务清单 6.3 算力隔离原则（边缘端额外负载 $\le 5\%$），后端需构建轻量级无锁或读写锁 `TelemetryRingBuffer`，容量设为 60~120 帧。当 `run_demo.py` 推理产生新球心与 3D 拟合参数时，写入 RingBuffer；FastAPI 的异步推流协程以非阻塞方式向局域网已连接客户端广播，客户端渲染掉帧绝不拖慢算法推理主链。

---

## 4. 下游协同任务细化实施与分工指南

为确保本次审计成果高效转化为高质量代码实现，特为团队后续三个子任务制定精准行动指南：

### 4.1 致 `ui_ux_engineer`（任务 t2：UI/UX 视觉体系与多端交互体验优化）
1. **视觉规范升级**：
   - 彻底清理系统 Emoji，全面替换为科技感精细内联 SVG 图标（针对 2D/3D 模式、录制、重估外参、导入 CSV 等控件）；
   - 优化深色科技感配色与玻璃拟态（Glassmorphism）面板层次，增加对比度与微光晕效果；
2. **多端响应式体验重构**：
   - 编写针对 iPad（768px~1024px）与手机屏幕的高保真媒体查询，实现头部指标栏折叠收纳、底部看板网格自适应单列/双列流式排版；
   - 优化触控体验：为移动端按钮增加 $\ge 44\text{ px}$ 触控安全区与点击弹性反馈，为 3D 画布增加 `touch-action: none;`；
3. **裁判看板微动效增强**：
   - 为 IN / OUT 裁决横幅引入激活动画（弹性放大与发光脉冲）；
   - 增强现场粉印真值误差核算交互，增加一键填入常用真值预设与误差容限可视化进度条（绿 $\le 10\text{ cm}$，黄 $\le 15\text{ cm}$，红 $> 15\text{ cm}$）。

### 4.2 致 `graphics_performance_engineer`（任务 t3：3D/2D 渲染管线与网络容灾自愈优化）
1. **3D 显存泄漏彻底修复与渲染优化**：
   - 重构 `court3d.js` 的 `updateAdaptiveBoundingBox`：禁止每帧新建 Geometry 和 Material，采用静态 BoxGeometry 并仅动态更新 scale 与 position；
   - 规范资源销毁流程，在组件重置和退出时显式遍历释放 WebGL 显存；
   - 结合 Page Visibility API，当标签页不可见时自动暂停 rAF 渲染循环，消除空闲发热；
2. **高 DPI Retina 物理像素重渲染**：
   - 重构 `hud2d.js`，严格按照 `devicePixelRatio` 动态缩放 Canvas 内存位图与上下文坐标系，呈现极清准星与光滑尾迹；
   - 消除 1920×1080 硬编码，引入动态分辨率配置，完美适配 720p（1280×720）与 1080p；
3. **数据链协议与离线回放引擎重构**：
   - 重写 `replay_engine.js`，无缝解析 `scripts/infer_offline.py` 的 7 列 CSV（`frame,t,u,v,conf,status,detector_version`），严密过滤漏检空值与 `NaN`；
4. **后端 FastAPI 信箱解耦与推流增强**：
   - 在 `server/app.py` 中实现 `TelemetryRingBuffer` 线程安全信箱，支持算法主链非阻塞写入；
   - 完善 WebSocket 异步推送机制，增加周期性推流广播循环（30 FPS）与心跳保活；
   - 重构 `stream_client.js`，实现断线指数退避重连、并发连接互斥锁与无网络自动平滑降级到物理仿真模式。

### 4.3 致 `quality_assurance_engineer`（任务 t4：全方位前端自动化测试扩充与全链路验收）
1. **自动化测试套件扩充**：
   - 在 `tests/` 下建立更深度的自动化验证脚本，覆盖：
     - 标准 7 列 CSV 解析器单元测试（包含正常检测、漏检空值、时间戳转换）；
     - 现场粉印欧氏空间误差核算与门限（$\le 15\text{ cm}$）单测；
     - Canvas 高 DPI 坐标缩放与视口变换数学验证；
     - FastAPI 服务端 `/api/status`、`/api/re-estimate`、`/api/record` 及 WebSocket 协议单元测试；
2. **全链路验收与门限闭环**：
   - 验证 Web 服务启动延迟 $\le 2\text{ s}$；
   - 验证连续运行与频繁缩放无 WebGL 内存持续攀升；
   - 验证断开/重连网络客户端绝不引发服务端异常退出。

---

## 5. 审计结论与准出判定

本阶段代码全方位审计工作已彻底穿透代码实现层、协议交互层与图形渲染层，明确输出了包含 **14 项缺陷与优化点** 的全景清单，对阶段二与阶段六之间的数据断点（CSV 格式失配）、WebGL 显存泄漏风险以及推流死锁风险进行了精确锁定，并为下游开发与测试专家提供了明确的技术规格说明书。

**审计结论**：当前前端工程具备良好的科技感架构基底，在落实本报告提出的各项优化重构后，将完全满足《可执行任务清单.md》第 6.3 节的全部严苛指标，达到国家级/结题答辩工业级演示水准。
