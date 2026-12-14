/**
 * mock_simulator.js - 物理抛物线轨迹仿真与相机透视投影发生器
 * 用于无真实相机、断网或离线演示时，提供高保真的 3D 轨迹生成、落点拟合预测与 2D 准星投影
 */

class MockPhysicsSimulator {
  constructor(onTelemetryCallback) {
    this.callback = onTelemetryCallback;
    this.isRunning = false;
    this.timer = null;

    // 重力常数与时间步长
    this.g = 9.80665;
    this.dt = 0.033; // 30 FPS (~33ms 动态跨度)

    // 相机虚拟外参与内参 (模拟位于底线后方斜上方俯视场地)
    // 焦距 f ~ 1200, 主点 (960, 540)
    this.fx = 1250;
    this.fy = 1250;
    this.cx = 960;
    this.cy = 540;
    this.camPos = { x: 0, y: 3.2, z: 14.5 }; // 相机在世界坐标系中的位置

    // 当前物理状态
    this.state = {
      x: 0, y: 1.5, z: 0,
      vx: 0, vy: 0, vz: 0,
      t: 0
    };

    // 预计算的落点
    this.predictedLanding = { x: 0, z: 0, isOut: false, confRadius: 0.065 };

    this.resetTrajectory();
  }

  resetTrajectory() {
    // 随机生成一次发球/抛球轨迹 (从底线发向对方发球区/边线附近)
    const sign = Math.random() > 0.5 ? 1 : -1;
    const startX = (Math.random() * 1.5 - 0.75);
    const startY = 1.4 + Math.random() * 0.4;
    const startZ = -10.5; // 从一侧底线附近抛出

    // 目标初速度
    const vx = sign * (1.2 + Math.random() * 1.8);
    const vz = 12.0 + Math.random() * 4.0; // 约 45~60 km/h
    const vy = 3.2 + Math.random() * 1.5;

    this.state = {
      x: startX,
      y: startY,
      z: startZ,
      vx: vx,
      vy: vy,
      vz: vz,
      t: 0
    };

    // 解析解预计算落点 (落地时间 t_land 满足: startY + vy*t - 0.5*g*t^2 = 0)
    const a = 0.5 * this.g;
    const b = -vy;
    const c = -startY;
    const tLand = (-b + Math.sqrt(b * b - 4 * a * c)) / (2 * a);

    const landX = startX + vx * tLand;
    const landZ = startZ + vz * tLand;

    // 单打界内标准: |X| <= 4.115m (8.23/2), |Z| <= 11.885m (23.77/2)
    const isOut = (Math.abs(landX) > 4.115 || Math.abs(landZ) > 11.885);

    this.predictedLanding = {
      x: landX,
      z: landZ,
      tLand: tLand,
      isOut: isOut,
      confRadius: 0.05 + Math.random() * 0.03
    };
  }

  start() {
    if (this.isRunning) return;
    this.isRunning = true;
    this.tick();
  }

  stop() {
    this.isRunning = false;
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }

  tick() {
    if (!this.isRunning) return;

    // 1. 物理步进 (简单欧拉积分 + 重力)
    this.state.x += this.state.vx * this.dt;
    this.state.y += this.state.vy * this.dt - 0.5 * this.g * this.dt * this.dt;
    this.state.z += this.state.vz * this.dt;
    this.state.vy -= this.g * this.dt;
    this.state.t += this.dt;

    // 2. 地面碰撞反弹 (Y_w = 0)
    let bounced = false;
    if (this.state.y <= 0.03) {
      this.state.y = 0.03;
      this.state.vy = -this.state.vy * 0.72; // 恢复系数 ~0.72
      this.state.vx *= 0.85;
      this.state.vz *= 0.85;
      bounced = true;

      // 如果反弹后动能衰减或飞出过远，300ms 后重置抛球
      if (Math.abs(this.state.vy) < 0.8 || this.state.z > 13.0) {
        setTimeout(() => this.resetTrajectory(), 400);
      }
    }

    // 3. 计算 3D 绝对速度与运动学参数
    const vTotal = Math.hypot(this.state.vx, this.state.vy, this.state.vz);
    const timeRemaining = Math.max(0, this.predictedLanding.tLand - this.state.t);

    // 4. 世界坐标投射至相机 2D 像素 (Pin-hole Projection)
    // 相对相机位姿向量
    const rx = this.state.x - this.camPos.x;
    const ry = -(this.state.y - this.camPos.y); // 图像坐标系 y 向下
    const rz = this.camPos.z - this.state.z;    // 纵深深度 (朝向相机为正)

    const depth = Math.max(0.5, rz);
    const u = this.cx + (rx / depth) * this.fx;
    const v = this.cy + (ry / depth) * this.fy;

    // 5. 组装遥测数据包
    const telemetry = {
      timestamp_ns: Date.now() * 1000000,
      ball_2d: {
        u: Math.round(u),
        v: Math.round(v),
        confidence: 0.94 + Math.random() * 0.05,
        is_lk: Math.random() > 0.85,
        coast: 0
      },
      ball_3d: {
        x: this.state.x,
        y: this.state.y,
        z: this.state.z,
        vx: this.state.vx,
        vy: this.state.vy,
        vz: this.state.vz,
        v_total: vTotal,
        time_to_bounce: timeRemaining
      },
      prediction: {
        x_land: this.predictedLanding.x,
        z_land: this.predictedLanding.z,
        conf_radius_m: this.predictedLanding.confRadius,
        verdict: this.predictedLanding.isOut ? 'OUT' : 'IN',
        bounced: bounced
      },
      pnp_status: {
        valid: true,
        reproj_error_px: 0.82 + Math.random() * 0.15
      }
    };

    if (this.callback) {
      this.callback(telemetry);
    }

    this.timer = setTimeout(() => this.tick(), this.dt * 1000);
  }
}

window.MockPhysicsSimulator = MockPhysicsSimulator;
