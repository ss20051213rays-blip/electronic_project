# 工具与环境安装包 (Tools & Environment)

本目录用于存放开发与部署所需的离线安装包和系统配置脚本：

- **`Miniconda3-latest-MacOSX-arm64.sh`**：
  - macOS Apple Silicon (M系列芯片) 的 Miniconda 离线安装脚本。
  - 安装指令：
    ```bash
    bash tools/Miniconda3-latest-MacOSX-arm64.sh -b -p $HOME/miniconda3
    source $HOME/miniconda3/bin/activate
    conda init
    ```
- EdgePC (Linux) 环境配置可参考各模块环境指南。

