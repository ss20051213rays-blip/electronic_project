# TrackNet 模型定义（部署用精简版）

> **本目录角色**：只保留部署所需的 TrackNet 网络结构 `model.py`（`BallTrackerNet`），供 [`src/tracknet_detector.py`](../src/tracknet_detector.py) 与 [`scripts/export_onnx.py`](../scripts/export_onnx.py) 导入。
>
> 训练、数据集生成、剪枝与视频推理脚本统一放在根目录 [`TrackNet_Training/`](../../TrackNet_Training/README.md)。两处的 `model.py` 内容相同；修改网络结构时需同步两处。

---

## 1. 文件说明

| 文件 | 作用 |
|---|---|
| `model.py` | `BallTrackerNet`：输入 3 帧拼接（9 通道，640×360），输出逐像素热力图分类结果 |
| `__init__.py` | 包标记（空文件） |

## 2. 模型来源与权重

- 实现来源：[yastrebksv/TrackNet](https://github.com/yastrebksv/TrackNet)（非官方 PyTorch 复现）。
- 训练数据：10 场转播网球比赛，共 19,835 帧标注，1280×720，30 FPS。
- 预训练权重：[`model_best.pt`](https://drive.google.com/file/d/1XEYZ4myUN7QT-NeBYJI0xteLsvs-ZAOl/view?usp=sharing)，本仓库归档为 `EE318_Tennis_Trajectory/models/tracknet_full.pt`。

## 3. 参考文献

- Y.-C. Huang et al., “TrackNet: A Deep Learning Network for Tracking High-speed and Tiny Objects in Sports Applications,” arXiv:1907.03698.
