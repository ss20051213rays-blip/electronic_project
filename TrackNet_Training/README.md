# TrackNet 灰度域适配微调工程 (Stage 2 Training Workspace)

> **定位说明**：本模块用于 EE318 阶段二 **TrackNet 灰度（`R=G=B`）/ 场景域适配微调**与离线验证。
> 依据阶段二规范：**严禁结构化剪枝**，以 `EE318_Tennis_Trajectory/models/tracknet_full.pt` 为起点，将公开 TrackNet 网球数据集（转 `R=G=B` 灰度）与自采高机位 `LOCKED` 黑白抛球片段按 clip 级无泄露划分混训。

---

## 1. 审核修复与关键机制

相比早期上游移植版，本目录已完成以下工程修复：
- **`general.py`**：修复 `postprocess()` 中 `feature_map *= 255` 导致 `uint8` 溢出毁掉所有验证指标的致命 Bug；改用 `cv2.minMaxLoc`（与 `src/tracknet_detector.py` 对齐），修复 `x=0` 判空、`max_iters` off-by-one 与逐 batch 刷屏，新增 TP 像素平均误差与 RMSE 统计。
- **`gt_gen.py`**：移除硬编码 `game1..game10` 循环与嵌套慢速逐像素赋值，改为多数据源自动发现（支持 `public_tracknet` + `mono_self`）、向量化高斯热图生成、**Clip 级无泄露划分**、空值/`NaN` 安全解析，并强制过滤 `visibility < 0`（如被剔除的 `COAST` 帧）。
- **`datasets.py`**：新增 `R=G=B` 3 通道灰度转换、时序一致的水平翻转/亮度对比度/单通道传感器噪声增强，以及混训域均衡采样权重（`compute_mix_sample_weights`）。
- **`main.py`**：支持 `--device auto`（CUDA → Apple MPS → CPU）、`--pretrained` 与完整断点 `--resume` 分离、Epoch-0 灰度基线验证、`Adadelta(lr=0.5) / AdamW + BF16 AMP + ReduceLROnPlateau + EarlyStopping`、`Ctrl+C` 真实安全落盘与阶段二禁剪枝门禁。
- **`prepare_public_dataset.py`**：支持断点续传下载、ZIP 完整性校验与 `Label.csv` / 图片全量审计。

---

## 2. 阶段二标准混训流程

### Step 1：下载并审计公开 TrackNet 网球数据集（一次性）
```bash
cd TrackNet_Training
python prepare_public_dataset.py --download --extract --audit --generate-gt
```
产物默认存放在 `TrackNet_Training/datasets/`（已被 `.gitignore` 忽略，不会污染 Git 仓库）。

### Step 2：将自采高机位黑白抛球录像转为 `mono_self` 伪标签切片
> 严格只导出 `MonoBallTracker` 的 `LOCKED` 帧（`COAST` 帧标为 `visibility=-1` 彻底隔离）：
```bash
python EE318_Tennis_Trajectory/scripts/auto_label_mono.py \
  --input <自采训练集视频或目录> \
  --output-dir TrackNet_Training/datasets/mono_self
```

### Step 3：执行混训并导出 `tracknet_mono.{pt,onnx,_int8.onnx}`
- **Windows (RTX 5070 主选)**：
  - 默认项目根目录：`D:\1sustech\github_projects\electronic`
  - 默认 Python 环境：`D:\Microsoft VS Code\.venv\Scripts\python.exe`
  ```powershell
  cd D:\1sustech\github_projects\electronic
  .\TrackNet_Training\start_finetune_mono.ps1
  ```
- **macOS (Apple MPS 备选) / Linux**：
  ```bash
  bash TrackNet_Training/start_finetune_mono.sh
  ```

### Step 4：独立手工标注隔离验证集上的三方评测
使用 `EE318_Tennis_Trajectory/scripts/annotate_frames.py` 完成 100~200 帧 100% 人工标注后，运行：
```bash
python EE318_Tennis_Trajectory/scripts/evaluate_stage2_detectors.py \
  --video <隔离测试视频.mp4> \
  --gt-csv <人工标注9列.csv> \
  --models EE318_Tennis_Trajectory/models/tracknet_full.onnx EE318_Tennis_Trajectory/models/tracknet_mono.onnx \
  --include-mono
```
