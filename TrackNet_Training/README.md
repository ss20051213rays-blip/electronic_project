# TrackNet 训练与微调空间
本项目专用于 EE318 课题中 TrackNet 模型的重训练、微调（Fine-tune）与通道剪枝实验。网络将输入 3 帧连续图像（9 通道），并输出目标位置的高斯热力图。

## 🚀 快速开始（数据准备与训练）

你只需在 Windows PowerShell 终端中执行以下整合脚本。该脚本会自动利用 Junction 软链接挂载主项目的几十 GB 图片，生成热力图，并一键启动训练：

```powershell
# 执行一键启动脚本 (脚本内部已集成 conda 激活、目录挂载、限电与训练功能)
# (此脚本默认开启了 30% 的全局非结构化剪枝，并保护了头尾关键层以最大程度保留精度。训练完成后会自动导出精简版模型 pruned_final_model.pt)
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

*(💡 **小提醒**：因为你是通过手动执行 `main.py` 恢复的，所以当进度条跑满 100 轮彻底结束后，你需要手动运行以下脚本来剥离掩码，导出最终的精简模型：)*
```powershell
python export_pruned.py --weights ./exps/prune_retrain/model_best.pt --output ./pruned_final_model.pt
```

## 🎾 模型推理与测试

当你通过 `start_training.ps1` 获得精简后的最终模型 `pruned_final_model.pt` 后，可以运行以下命令来测试视频的追踪效果（会在视频中绘制红色网球轨迹）：

```powershell
python infer_on_video.py --model_path ./pruned_final_model.pt --video_path <你的输入视频.mp4> --video_out_path <输出预测视频.avi>
```

> 💡 **提示**：如果发现网球运动轨迹出现断帧（某一帧未检测到），可以在命令末尾添加 `--extrapolation` 参数，脚本会自动进行线性插值，补全断开的轨迹。
