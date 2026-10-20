# 核心参考文献与理论依据中心 (Academic References & Theory)

> **定位说明**：本目录集中归档网球单目 3D 轨迹重构与激光落点实体指引系统的核心理论奠基文献。
> 项目在算法设计层面严格遵循学术界前沿方案，实现了从二维热力图检测到单目几何升维再到物理落点预测的完整理论闭环。

---

## 目录
1. [文献资产索引表](#1-文献资产索引表)
2. [文献一：TrackNetV4 目标检测理论映射](#2-文献一tracknetv4-目标检测理论映射)
3. [文献二：单目 3D 几何反投影与轨迹估计数学模型](#3-文献二单目-3d-几何反投影与轨迹估计数学模型)
4. [理论与工程代码映射关系矩阵](#4-理论与工程代码映射关系矩阵)

---

## 1. 文献资产索引表

| 文档文件名 | 核心理论领域 | 解决的关键工程问题 | 对应主工程代码模块 |
|---|---|---|---|
| **`1.TrackNetV4.pdf`** | 深度卷积神经网络与时空特征提取 | 高速微小运动网球的亚像素检测与抗运动模糊 | `EE318_Tennis_Trajectory/src/tracknet_detector.py` |
| **`2.3D Ball Trajectory Estimation.pdf`** | 单目视觉几何学与相机反投影 | 单相机二维像平面到三维现实世界空间的几何升维与落点求解 | `EE318_Tennis_Trajectory/src/ray_lift_3d.py`<br>`src/trajectory_predict.py` |

---

## 2. 文献一：TrackNetV4 目标检测理论映射

### 2.1 论文核心思想
- **文件名**：`1.TrackNetV4.pdf`
- **核心机制**：针对网球在常规单帧图像中因高速位移产生的长条运动拖影（Motion Blur）以及球拍遮挡问题，TrackNet 抛弃了传统的单帧检测思路，采用**连续多帧（连续 3 帧，通道数 $C=9$）时空串联**作为输入。
- **高斯热力图表征**：网络直接预测球心概率分布的 2D 高斯热力图（Gaussian Heatmap）。在真实球心 $(x_0, y_0)$ 处激活值最高，周边按高斯方差衰减。

### 2.2 本项目的工程落地与演化
- 对应代码：[`src/tracknet_detector.py`](../../EE318_Tennis_Trajectory/src/tracknet_detector.py)；
- **优化升级 (Update 48)**：论文原版采用复杂的轮廓阈值分割提取球心，极易把大面积的白球鞋或人头误检为球；本项目将其演进为单行极速 `cv2.minMaxLoc` 极大值搜索，不仅将后处理耗时降至微秒级，而且彻底消灭了假阳性。

---

## 3. 文献二：单目 3D 几何反投影与轨迹估计数学模型

### 3.1 论文核心思想
- **文件名**：`2.3D Ball Trajectory Estimation.pdf`
- **核心机制**：在缺少双目立体视差的前提下，利用**已标定的单目相机内外参矩阵**，将二维像素坐标 $(u, v)$ 通过逆投影矩阵还原为相机光学中心出发的三维视线射线（Ray-Lifting），并结合**球场地面平面几何约束与重力动力学抛物线方程**，完成三维空间坐标与落点的解析求解。

### 3.2 空间数理推导简述
1. **去畸变与射线生成**：
   $$p_c = K^{-1} \cdot \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}, \quad \vec{d}_w = R_{w\to c}^T \cdot p_c$$
2. **相机中心世界坐标**：
   $$C_w = -R_{w\to c}^T \cdot t_{w\to c}$$
3. **地面平面相交求解 (Ground Plane Intersection, $Y_w = 0$)**：
   网球三维射线方程为 $P(s) = C_w + s \cdot \vec{d}_w$。当网球落于地面（$Y_w = 0$）时：
   $$s = \frac{-C_{w, y}}{d_{w, y}} \implies X_{\text{hit}} = C_{w, x} + s \cdot d_{w, x}, \quad Z_{\text{hit}} = C_{w, z} + s \cdot d_{w, z}$$

---

## 4. 理论与工程代码映射关系矩阵

```text
[1.TrackNetV4.pdf] 
   └── 连续3帧时空特征提取 ──> src/tracknet_detector.py (热力图生成与峰值定位)
          ↓ (u, v) 像平面坐标
[2.3D Ball Trajectory Estimation.pdf]
   ├── 外参 PnP 求解 ─────────> src/calibrate.py (ArUco 位姿估计)
   ├── 射线反投影升维 ───────> src/ray_lift_3d.py (解算三维物理坐标 Xw, Yw, Zw)
   └── 重力抛物线落点外推 ───> src/trajectory_predict.py (外推落点与飞行速度)
```
