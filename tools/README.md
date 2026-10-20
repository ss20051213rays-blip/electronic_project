# 工具与环境安装包中心 (Tools & Environment Workspace)

> **定位说明**：本目录集中归档系统开发、编译与部署所需的离线环境安装包、依赖脚本及自动化工具。
> 为了防止大体积二进制安装包导致 Git 仓库膨胀，本目录下的安装脚本（如 `*.sh`, `*.exe`）已配置在 `.gitignore` 中进行物理过滤。

---

## 目录
1. [离线安装包资产清单](#1-离线安装包资产清单)
2. [DevPC (macOS Apple Silicon) 快速初始化指令](#2-devpc-macos-apple-silicon-快速初始化指令)
3. [EdgePC (Linux Ubuntu) 部署环境建议](#3-edgepc-linux-ubuntu-部署环境建议)
4. [核心依赖库一键安装说明](#4-核心依赖库一键安装说明)

---

## 1. 离线安装包资产清单

- **`Miniconda3-latest-MacOSX-arm64.sh`**：
  - **适用平台**：macOS (Apple Silicon M系列芯片架构: M1/M2/M3/M4/M5)
  - **体积**：~148 MB（已安全置于 `.gitignore`，免入库）
  - **用途**：在全新 Mac 开发机上离线快速初始化独立的 Conda 虚拟环境。

---

## 2. DevPC (macOS Apple Silicon) 快速初始化指令

若在 macOS 开发主机上重新配置环境，可在终端直接执行本目录下的离线脚本：

```bash
# 1. 静默免交互安装 Miniconda 至用户目录
bash tools/Miniconda3-latest-MacOSX-arm64.sh -b -p $HOME/miniconda3

# 2. 激活基础环境并完成 Shell 初始化
source $HOME/miniconda3/bin/activate
conda init zsh

# 3. 创建课题专属 tennis 虚拟环境
conda create -n tennis python=3.10 -y
conda activate tennis
```

---

## 3. EdgePC (Linux Ubuntu) 部署环境建议

在边缘端 Linux 小主机（如 Intel N100 / Jetson）上，建议通过官方源获取对应的 x86_64 或 aarch64 安装包：

```bash
# 下载并安装 Linux 64位 Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/bin/activate
conda init bash
```

---

## 4. 核心依赖库一键安装说明

在激活 `tennis` 环境后，执行以下指令完成视觉与边缘推理依赖补齐：

```bash
# 安装 PyTorch CPU / MPS 轻量推理版
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu

# 安装 OpenCV 扩展版、ONNX 运行时与科学计算库
pip install opencv-contrib-python onnxruntime numpy scipy pandas pyserial filterpy
```
