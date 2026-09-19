# TrackNet 训练与微调空间
本项目专用于 EE318 课题中 TrackNet 模型的重训练、微调（Fine-tune）与通道剪枝实验。网络将输入 3 帧连续图像（9 通道），并输出目标位置的高斯热力图。

## 🚀 快速开始（数据准备与训练）

你只需在 Windows PowerShell 终端中，逐行或一并复制运行以下代码块。该脚本会自动利用 Junction 软链接挂载主项目的几十 GB 图片（避免重复占用硬盘），并开始生成热力图和启动训练：

```powershell
# 1. 激活你的虚拟环境 
conda activate tennis

# 2. 准备 TrackNet 必须的输出目录结构
$OutputFolder = "datasets/trackNet"
if (-not (Test-Path -Path $OutputFolder)) {
    New-Item -ItemType Directory -Path $OutputFolder | Out-Null
}

# 3. 软链接挂载原项目中的 Dataset 图像，节省海量硬盘空间！
$TargetImages = "$OutputFolder/images"
$SourceImages = "../EE318_Tennis_Trajectory/data/Dataset"
if (-not (Test-Path -Path $TargetImages)) {
    Write-Host "Creating Junction for Dataset images..."
    New-Item -ItemType Junction -Path $TargetImages -Target $SourceImages | Out-Null
}

# 4. 生成 Ground Truth (高斯热力图和 CSV 标签)
# 注意：此步骤纯靠 CPU 运算遍历数万张图片，需要几十分钟耐心等待
Write-Host "Generating Ground Truth Heatmaps and Labels... (This might take a while)"
python gt_gen.py --path_input ../EE318_Tennis_Trajectory/data/Dataset --path_output ./datasets/trackNet

# 5. 开始基于 GPU 的深度学习训练! (已集成 tqdm 进度条)
Write-Host "Starting Training Pipeline..."
python main.py --batch_size 2 --num_epochs 100 --exp_id prune_retrain
```

## ⏸ 断点续传（随时暂停与恢复）
> 💡 **核心优化**：为了方便你随时使用显卡玩游戏或处理其他任务，本项目的 `main.py` 已被深度定制，支持**断点续传（`--resume`）**与**进度条显示（`tqdm`）**！

**如何暂停？**
如果你在训练中途需要中断，直接在终端按下 `Ctrl + C`。程序会自动将当前最新的模型权重安全保存在：
`./exps/prune_retrain/model_last.pt`

**如何无缝恢复？**
当你准备接着训练时，只需在原命令末尾加上 `--resume` 参数指向该文件，模型就会恢复记忆，继续训练，绝对不浪费一丁点进度：
```bash
python main.py --batch_size 2 --num_epochs 100 --exp_id prune_retrain --resume ./exps/prune_retrain/model_last.pt
```

---
*(附注：若需脱离主项目单独测试视频推理效果，可运行 `python infer_on_video.py --video_name <视频路径>`)*
