# TrackNet (网球轨迹追踪模型训练仓库)
*注意：这是非官方的 PyTorch 实现版本，现被用于项目的模型重训练、微调（Fine-tune）和通道剪枝实验。*

**TrackNet** 是一个专门用于在转播视频中追踪网球的深度学习网络。在真实的比赛视频中，网球往往由于高速运动而显得非常微小、模糊甚至带有残影。TrackNet 通过一次性输入连续的 3 帧图像，不仅能够学习目标追踪，还能学习物体的运动轨迹模式，从而极大地增强其定位和抗干扰能力。模型的输出是一张以网球为中心的高斯概率热力图。

## 网络架构
![](pics/tracknet_arch.jpg)

## 数据集
原始数据集包含了 10 场网球转播比赛的视频片段，涵盖了从发球到得分的完整回合。数据集中共有 19,835 帧经过精准标注的图像。分辨率为 1280×720，帧率为 30 fps。标签文件中包含了每帧画面的：“帧名称”、“可见度类别”、“X坐标”、“Y坐标”等。

> **🎯 本地项目特供说明**：
> 你无需重新下载几十 GB 的数据。原始的 `Dataset` 我们已在主项目中下载完毕（位于 `../EE318_Tennis_Trajectory/data/Dataset`）。你只需要直接运行本目录下的 `setup_and_train.ps1` 脚本，它会自动通过软链接（Junction）的形式挂载图片数据集，避免占用双倍硬盘空间。

## 🚀 快速开始

1. **环境准备**：
   确保你在终端激活了 `tennis` 虚拟环境，并且安装了必要的依赖包：
   ```bash
   pip install -r requirements.txt
   ```

2. **数据初始化与模型训练（PowerShell 终端执行）**：
   你可以直接在你的 Windows PowerShell 终端中，逐行或一并复制运行以下代码块。这段代码会自动创建目录、利用 Junction 软链接挂载主项目的几十 GB 图片（避免重复占用硬盘），并开始生成热力图和启动训练：

   ```powershell
   # 1. 激活你的虚拟环境 (假设是 tennis)
   # conda activate tennis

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

   # 5. 开始基于 GPU 的深度学习训练!
   Write-Host "Starting Training Pipeline..."
   python main.py --batch_size 2 --num_epochs 100 --exp_id prune_retrain
   ```

3. **期望的数据目录结构（执行上述命令后）**：
```text
datasets/trackNet
    ├── images/       <-- (由脚本创建的软链接，指向 EE318 主项目的 Dataset)
    │   ├── game1/...
    │   └── game10/...
    ├── gts/          <-- (由 gt_gen.py 生成的高斯目标热力图)
    │   ├── game1/...
    │   └── game10/...
    ├── labels_train.csv
    └── labels_val.csv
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

## 📦 预训练模型
用于在纯 CPU 或边缘设备（EdgePC）上部署的最佳预训练权重保存在上级主项目的 `models/model_best.pt` 路径下，这也是未来做剪枝或微调的基线（Baseline）参考模型。

## 🎥 视频推理测试
![](pics/video_infer.gif)

除了主项目里写好的 `run_demo.py` 外，你也可以使用原作者的脚本单独进行视频测试体验：
```bash
python infer_on_video.py --video_name <你的视频路径.mp4>
```

## 📚 参考文献
[TrackNet: A Deep Learning Network for Tracking High-speed and Tiny Objects in Sports Applications](https://arxiv.org/abs/1907.03698)
