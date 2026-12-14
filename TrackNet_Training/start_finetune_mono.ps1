param(
    [string]$PublicDir = ".\datasets\raw_public\Dataset",
    [string]$SelfDir = ".\datasets\mono_self",
    [string]$OutDataset = ".\datasets\trackNet",
    [string]$ExpId = "mono_finetune",
    [int]$BatchSize = 8,
    [int]$NumEpochs = 15,
    [int]$StepsPerEpoch = 500,
    [int]$NumWorkers = 4,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -Path $ScriptDir

if (-not $PythonExe) {
    $DefaultVenv = "D:\Microsoft VS Code\.venv\Scripts\python.exe"
    if (Test-Path -Path $DefaultVenv) {
        $PythonExe = $DefaultVenv
    } else {
        $PythonExe = "python"
    }
}

if (-not (Test-Path -Path $PublicDir)) {
    Write-Host "[1/4] Downloading and auditing public TrackNet Dataset..."
    & $PythonExe prepare_public_dataset.py --download --extract --audit
}

Write-Host "[2/4] Generating Gaussian heatmaps and leak-free clip splits..."
$GtArgs = @(
    "gt_gen.py",
    "--path_input", $PublicDir,
    "--source_name", "public_tracknet",
    "--path_output", $OutDataset,
    "--train_rate", "0.85",
    "--skip_existing"
)
if (Test-Path -Path $SelfDir) {
    $GtArgs += @("--extra_input", "mono_self=$SelfDir", "--force_train_sources", "mono_self")
}
& $PythonExe @GtArgs

Write-Host "[3/4] Starting Stage 2 grayscale (R=G=B) domain-adaptation fine-tuning..."
& $PythonExe main.py `
    --dataset_dir $OutDataset `
    --batch_size $BatchSize `
    --num_epochs $NumEpochs `
    --steps_per_epoch $StepsPerEpoch `
    --num_workers $NumWorkers `
    --exp_id $ExpId `
    --pretrained ..\EE318_Tennis_Trajectory\models\tracknet_full.pt `
    --optimizer adadelta `
    --lr 0.5 `
    --grayscale `
    --augment `
    --amp `
    --mix_self_ratio 0.5 `
    --device auto

Write-Host "[4/4] Exporting models/tracknet_mono.{pt,onnx,_int8.onnx}..."
$BestPt = ".\exps\$ExpId\model_best.pt"
$TargetPt = "..\EE318_Tennis_Trajectory\models\tracknet_mono.pt"
Copy-Item -Path $BestPt -Destination $TargetPt -Force
& $PythonExe ..\EE318_Tennis_Trajectory\scripts\export_onnx.py --weights $TargetPt --output ..\EE318_Tennis_Trajectory\models\tracknet_mono.onnx --int8

Write-Host "Done! Saved tracknet_mono.pt, tracknet_mono.onnx, and tracknet_mono_int8.onnx."
