# 1. 激活虚拟环境 (假设还是 tennis)
# conda activate tennis

# 2. 创建输出目录
$OutputFolder = "datasets/trackNet"
if (-not (Test-Path -Path $OutputFolder)) {
    New-Item -ItemType Directory -Path $OutputFolder | Out-Null
}

# 3. 链接原项目中的图像数据集，避免重复拷贝占用几十G硬盘！
$TargetImages = "$OutputFolder/images"
$SourceImages = "../EE318_Tennis_Trajectory/data/Dataset"

if (-not (Test-Path -Path $TargetImages)) {
    Write-Host "Creating Junction for Dataset images..."
    New-Item -ItemType Junction -Path $TargetImages -Target $SourceImages | Out-Null
}

# 4. 生成 Ground Truth (热力图和 CSV 标签)
Write-Host "Generating Ground Truth Heatmaps and Labels... (This might take a while)"
python gt_gen.py --path_input ../EE318_Tennis_Trajectory/data/Dataset --path_output ./datasets/trackNet

# 5. 开始训练! 
Write-Host "Starting Training Pipeline..."
python main.py --batch_size 2 --num_epochs 100 --exp_id prune_retrain

# 【随时暂停与恢复】
# 如果你在终端按 Ctrl+C 中断了训练，程序在中断前已经保存了 ./exps/prune_retrain/model_last.pt
# 下次想要接着训练，只需要在终端运行以下命令即可无缝恢复：
# python main.py --batch_size 2 --num_epochs 100 --exp_id prune_retrain --resume ./exps/prune_retrain/model_last.pt
