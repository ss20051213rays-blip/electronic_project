# 0. 无论从哪个目录运行此脚本，强制将工作目录切换到脚本所在的 TrackNet_Training 文件夹
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -Path $ScriptDir

# 1. 准备 TrackNet 必须的输出目录结构
$OutputFolder = "datasets/trackNet"
if (-not (Test-Path -Path $OutputFolder)) {
    New-Item -ItemType Directory -Path $OutputFolder | Out-Null
}

# 2. 软链接挂载原项目中的 Dataset 图像，节省海量硬盘空间！
$TargetImages = "$OutputFolder/images"
$SourceImages = "../EE318_Tennis_Trajectory/data/Dataset"
if (-not (Test-Path -Path $TargetImages)) {
    Write-Host "Creating Junction for Dataset images..."
    New-Item -ItemType Junction -Path $TargetImages -Target $SourceImages | Out-Null
}

# 3. 生成 Ground Truth (高斯热力图和 CSV 标签)
Write-Host "Generating Ground Truth Heatmaps and Labels... (This might take a while)"
python gt_gen.py --path_input ../EE318_Tennis_Trajectory/data/Dataset --path_output ./datasets/trackNet

# 4. 限制 GPU 功耗并开始基于 GPU 的剪枝微调训练! (已集成 tqdm 进度条)
Write-Host "Setting GPU Power Limit to 175W (A UAC prompt will appear to request admin privileges)..."
Start-Process nvidia-smi -ArgumentList "-pl 175" -Verb RunAs -Wait


Write-Host "Installing torch-pruning for structured compression..."
python -m pip install torch-pruning

# 默认开启 30% 的通道结构化剪枝 (--structured_prune 0.3)，并进行 100 轮训练以恢复精度
Write-Host "Starting Structured Pruning and Fine-tuning Pipeline..."
python main.py --batch_size 2 --num_epochs 100 --exp_id prune_retrain --structured_prune 0.3

# 5. 自动导出最终的纯净版剪枝模型
Write-Host "Training finished! Exporting physically shrunk model for EdgePC deployment..."
Copy-Item -Path "./exps/prune_retrain/model_best.pt" -Destination "../EE318_Tennis_Trajectory/models/tracknet_pruned_struct.pt" -Force

Write-Host "All Done! Your compressed model is saved as tracknet_pruned_struct.pt"

