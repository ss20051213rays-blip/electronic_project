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

# 4. 开始基于 GPU 的深度学习训练! (已集成 tqdm 进度条)
Write-Host "Starting Training Pipeline..."
python main.py --batch_size 2 --num_epochs 100 --exp_id prune_retrain

