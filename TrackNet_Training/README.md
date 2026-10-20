# TrackNet 训练、微调与物理剪枝工程 (TrackNet Training & Pruning Workspace)

> **定位说明**：本模块专用于 EE318 课题中 TrackNet 深度神经网络模型的二次重训练、特定场景微调（Fine-tuning）与 30% 物理通道剪枝（Structural Channel Pruning）实验。
> 网络输入为 3 帧连续图像时空堆叠（9 通道张量），输出为网球像素空间中心高斯热力图（Heatmap）。

---

## 目录
1. [模型架构与训练机制](#1-模型架构与训练机制)
2. [一键启动训练与自动化剪枝流水线](#2-一键启动训练与自动化剪枝流水线)
3. [断点无缝续传指南（随时暂停与恢复）](#3-断点无缝续传指南随时暂停与恢复)
4. [模型推理评测与视频轨迹生成](#4-模型推理评测与视频轨迹生成)
5. [目录文件拓扑与产物说明](#5-目录文件拓扑与产物说明)

---

## 1. 模型架构与训练机制

- **输入规格**：3 帧时空拼接切片，尺寸 $640\times 360$，通道数 $C = 9$；
- **网络主干**：带有特征复用与跨层跳连的编码器-解码器卷积架构；
- **输出规格**：单通道高斯热力图（Heatmap），值域 $[0, 255]$ 或 $[0.0, 1.0]$；
- **剪枝策略**：采用全局非结构化/通道级物理剪枝，保护头尾特征敏感层（`conv1` 与 `conv18`），在保持特征提取能力的同时物理削减 30% 的通道参数量，导出精简模型。

---

## 2. 一键启动训练与自动化剪枝流水线

在 Windows PowerShell 终端中执行一键整合脚本。该脚本会自动利用 Windows Junction 软链接机制挂载主项目的数十 GB 数据集，自动生成热力图真值，并调用显卡启动训练：

```powershell
# 执行一键启动脚本 (脚本内部已集成 Python 环境检测、目录自动挂载、功耗控制与剪枝训练)
# (默认开启 30% 全局剪枝并保护关键层，训练结束后自动导出精简版模型 pruned_final_model.pt)
.\start_training.ps1
```

---

## 3. 断点无缝续传指南（随时暂停与恢复）

> 💡 **显卡资源保护设计**：为方便随时释放 GPU 算力处理其他紧急任务，`main.py` 已深度注入 `tqdm` 实时进度条与 `--resume` 断点无缝续传机制。

### 3.1 如何安全暂停训练？
训练过程中随时在终端中按下快捷键：
```text
Ctrl + C
```
程序会自动将当前最新的模型权重、优化器状态及剪枝掩码安全持久化至：
`./exps/prune_retrain/model_last.pt`

### 3.2 如何无缝恢复训练？
当你准备继续训练时，在原命令末尾加上 `--resume` 参数指向该断点权重文件，程序将自动识别剪枝状态并恢复记忆，无缝继续训练：
```bash
python main.py --batch_size 2 --num_epochs 100 --exp_id prune_retrain --resume ./exps/prune_retrain/model_last.pt
```

### 3.3 导出最终无掩码精简模型
当 100 轮训练完全跑满后，手动运行导出脚本，剥离剪枝掩码，生成轻量化部署权重：
```powershell
python export_pruned.py --weights ./exps/prune_retrain/model_best.pt --output ./pruned_final_model.pt
```

---

## 4. 模型推理评测与视频轨迹生成

当获得剪枝模型 `pruned_final_model.pt` 或标准权重后，可直接调用离线视频推理脚本，自动在测试视频中渲染红色网球轨迹：

```powershell
python infer_on_video.py --model_path ./pruned_final_model.pt --video_path <你的输入视频.mp4> --video_out_path <输出预测视频.avi>
```

> 💡 **断帧插值补偿提示**：若视频中网球因高速挥拍产生微小断帧（个别帧置信度偏低导致断线），可在命令末尾追加 `--extrapolation` 参数，脚本将自动执行线性插值，平滑补全轨迹。

---

## 5. 目录文件拓扑与产物说明

```text
TrackNet_Training/
├── start_training.ps1         # 一键数据集生成与剪枝训练启动脚本 (PowerShell)
├── main.py                    # 训练主循环 (支持断点续传、L1剪枝与进度条)
├── model.py                   # TrackNet 底层神经网络定义
├── datasets.py                # PyTorch 数据集加载与多帧拼接处理
├── gt_gen.py                  # Ground Truth 高斯热力图批量生成器
├── general.py                 # 训练辅助函数与损失计算
├── infer_on_video.py          # 离线视频推理与红点轨迹渲染脚本
├── test.py                    # 模型验证与指标计算
├── requirements.txt           # 训练专属依赖清单
├── pics/                      # 架构图与演示动图素材
└── README.md                  # 本文档
```
