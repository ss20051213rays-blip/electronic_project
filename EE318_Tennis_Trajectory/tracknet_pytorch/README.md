# TrackNet (PyTorch Implementation)

> *Non-official PyTorch reproduction of TrackNet architecture for tennis ball tracking.*  
> **本项目角色**：作为主工程 [`EE318_Tennis_Trajectory`](../README.md) 的底层神经网络支撑库，为主部署系统提供标准 TrackNet 模型定义与权重加载支持。

---

## 目录 / Table of Contents
1. [Overview & Principle](#1-overview--principle)
2. [Model Architecture](#2-model-architecture)
3. [Dataset Format & Preparation](#3-dataset-format--preparation)
4. [Getting Started & Training](#4-getting-started--training)
5. [Pretrained Model Weights](#5-pretrained-model-weights)
6. [Inference on Video](#6-inference-on-video)
7. [Academic Reference](#7-academic-reference)

---

## 1. Overview & Principle

**TrackNet** is a deep convolutional neural network designed for tracking high-speed, tiny tennis balls from broadcast match videos where the ball is often blurry, obstructed, or nearly invisible. 
By taking **multiple consecutive frames** as input (typically 3 frames, 9 channels), TrackNet learns both spatial appearance and temporal trajectory patterns. The network outputs a 2D Gaussian heatmap centered on the ball's coordinates to achieve sub-pixel center localization.

---

## 2. Model Architecture

The architecture utilizes an encoder-decoder backbone with skip connections to preserve fine-grained spatial details:

![TrackNet Architecture](pics/tracknet_arch.jpg)

---

## 3. Dataset Format & Preparation

The reference dataset consists of 10 broadcast tennis match videos. Each match includes multiple service-to-score rally clips. 
- **Total Labeled Frames**: 19,835 frames
- **Resolution & Frame Rate**: $1280 \times 720$, 30 FPS
- **Ground Truth Attributes**: `Frame Name`, `Visibility Class`, `X`, `Y`, `Trajectory Pattern`
- **Dataset Download**: [Official Google Drive Dataset Link](https://drive.google.com/drive/folders/11r0RUaQHX7I3ANkaYG4jOxXK1OYo01Ut)

### Expected Directory Hierarchy
```text
datasets/trackNet/
├── images/
│   ├── game1/
│   │   ├── Clip1/
│   │   │   ├── 0000.jpg
│   │   │   └── ... / 0206.jpg
│   │   └── Clip13/
│   │       ├── 0000.jpg
│   │       └── ... / 0252.jpg
│   └── ... / game10/
├── gts/
│   ├── game1/
│   │   ├── Clip1/
│   │   │   ├── 0000.jpg
│   │   │   └── ... / 0206.jpg
│   │   └── Clip13/
│   └── ... / game10/
├── labels_train.csv
└── labels_val.csv
```

---

## 4. Getting Started & Training

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yastrebksv/TrackNet.git
   ```
2. **Install required dependencies**:
   ```bash
   pip3 install -r requirements.txt
   ```
3. **Generate ground truth heatmaps**:
   ```bash
   python gt_gen.py <args>
   ```
4. **Prepare the dataset structure** as illustrated in Section 3.
5. **Start training**:
   ```bash
   python main.py
   ```

---

## 5. Pretrained Model Weights

Pre-trained baseline model weights are available via Google Drive:
- [TrackNet Model Weights (model_best.pt)](https://drive.google.com/file/d/1XEYZ4myUN7QT-NeBYJI0xteLsvs-ZAOl/view?usp=sharing)  
*(In this repository, pre-trained weights are structured and archived in `EE318_Tennis_Trajectory/models/tracknet_full.pt`)*.

---

## 6. Inference on Video

![Video Inference Demo](pics/video_infer.gif)

Run `infer_on_video.py` to evaluate the detector on custom tennis videos:
```bash
python infer_on_video.py --model_path models/tracknet_full.pt --video_path input.mp4 --video_out_path output.avi
```

---

## 7. Academic Reference

If you use TrackNet in your research or course projects, please cite the original paper:
- **Paper Link**: [https://arxiv.org/abs/1907.03698](https://arxiv.org/abs/1907.03698)
- **Title**: *TrackNet: A Deep Learning Network for Tracking High-speed and Tiny Objects in Sports Applications*
