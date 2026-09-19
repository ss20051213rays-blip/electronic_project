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

2. **数据初始化与模型训练（一键脚本）**：
   强烈建议直接运行本目录下特制的自动化 PowerShell 脚本：
   ```bash
   .\setup_and_train.ps1
   ```
   *该脚本将自动执行以下 3 步核心操作：*
   - 将主项目的数据集挂载到 `datasets/trackNet/images`。
   - 调用 `gt_gen.py` 生成 Ground Truth 目标热力图和供模型训练读取的 CSV 标签（此步骤完全靠 CPU 运算，可能需要几十分钟）。
   - 自动调用 `main.py` 开始基于显卡（GPU）的深度学习训练。

3. **期望的数据目录结构（脚本跑完后）**：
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
为了方便随时使用显卡玩游戏或干别的事，我们对原始的 `main.py` 进行了代码重构，增加了断点续传（`--resume`）功能。
如果你在训练中途按了 `Ctrl+C` 强行暂停，随时可以通过运行以下命令无缝恢复之前的进度（不会浪费挂机时间）：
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
