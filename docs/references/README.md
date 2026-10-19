# 参考文献与理论依据 (References)

本目录归档了网球单目 3D 轨迹重构与激光落点实体指引系统的核心理论依据：

1. **`1.TrackNetV4.pdf`**：
   - **作用**：本项目 2D 网球目标检测网络的基础模型架构。
   - **原理**：采用连续多帧（通常为 3 帧）输入拼接，输出网球中心热力图（Heatmap），能够在高速运动、网球模糊、球拍遮挡等极限工况下精准定位网球像素坐标。
   - **工程落地**：对应 `EE318_Tennis_Trajectory/src/tracknet_detector.py` 与 `TrackNet_Training/` 重训练微调模块。

2. **`2.3D Ball Trajectory Estimation.pdf`**：
   - **作用**：单目几何反投影、高度模型与 3D 空间轨迹估计的数理基础。
   - **原理**：基于单目相机外参（通过球场标志点 PnP 求解），结合射线反投影（Ray-lifting）与物理约束（球场平面交点、网球物理几何约束），推导网球在世界坐标系下的三维轨迹。
   - **工程落地**：对应 `EE318_Tennis_Trajectory/src/ray_lift_3d.py` 与 `EE318_Tennis_Trajectory/src/trajectory_predict.py`。
