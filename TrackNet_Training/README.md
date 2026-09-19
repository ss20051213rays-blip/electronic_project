# TrackNet 训练与微调空间
本项目专用于 EE318 课题中 TrackNet 模型的重训练、微调（Fine-tune）与通道剪枝实验。网络将输入 3 帧连续图像（9 通道），并输出目标位置的高斯热力图。

## 🚀 快速开始（数据准备与训练）

你只需在 Windows PowerShell 终端中执行以下整合脚本。该脚本会自动利用 Junction 软链接挂载主项目的几十 GB 图片，生成热力图，并一键启动训练：

```powershell
# 1. 激活你的虚拟环境 
conda activate tennis

# 2. 执行一键启动脚本 
# (此脚本已默认配置为切除 30% 参数，训练完成后会自动导出可供后续 INT8 量化的精简模型)
.\start_training.ps1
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
