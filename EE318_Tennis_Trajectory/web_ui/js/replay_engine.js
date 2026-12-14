/**
 * replay_engine.js - 模式 B 鹰眼慢动作与 7 列离线检测 CSV 解析回放引擎
 * 核心优化：
 * 1. 深度适配 scripts/infer_offline.py 标准 7 列 CSV (frame,t,u,v,conf,status,detector_version)
 * 2. 智能多别名字段映射与空值/漏检/NaN 容错清洗
 * 3. 丢失帧紧凑线性插值补齐 (is_interpolated) 与单目几何逆投影 3D 轨迹恢复
 * 4. 高精度慢动作步进 (0.1x ~ 2.0x) 与时间轴进度分发
 */

class ReplayEngine {
  constructor(onFrameCallback) {
    this.callback = onFrameCallback;
    this.frames = [];
    this.currentIndex = 0;
    this.isPlaying = false;
    this.playbackSpeed = 0.5; // 默认 0.5x 慢动作
    this.timer = null;

    this.initDefaultFrames();
  }

  initDefaultFrames() {
    // 预置一段标定样本帧 (60 帧标准化击球抛物线，开箱即用)
    this.frames = [];
    const totalFrames = 60;
    const g = 9.80665;
    const dt = 0.0333; // 30 FPS

    let x = -0.5, y = 1.4, z = -8.0;
    let vx = 0.8, vy = 3.8, vz = 13.5;

    for (let i = 0; i < totalFrames; i++) {
      x += vx * dt;
      y += vy * dt - 0.5 * g * dt * dt;
      z += vz * dt;
      vy -= g * dt;

      if (y < 0.03) {
        y = 0.03;
        vy = -vy * 0.7;
      }

      const depth = Math.max(0.5, 14.5 - z);
      const u = Math.round(960 + ((x - 0) / depth) * 1250);
      const v = Math.round(540 + (-(y - 3.2) / depth) * 1250);

      this.frames.push({
        frame_idx: i,
        timestamp_ns: 1000000000 + i * 33333333,
        time_sec: i * dt,
        ball_u: u,
        ball_v: v,
        confidence: 0.95,
        status: 'detected',
        is_interpolated: 0,
        valid: 1,
        x_w: x,
        y_w: y,
        z_w: z
      });
    }
  }

  /**
   * 鲁棒解析 CSV 文本 (兼容阶段二标准 7 列、录制 CSV 以及自定义 3D CSV)
   */
  loadCSVText(csvContent) {
    if (!csvContent || typeof csvContent !== 'string') return false;

    const rawLines = csvContent.split(/\r?\n/).map(l => l.trim()).filter(l => l.length > 0);
    if (rawLines.length < 2) return false;

    const header = rawLines[0].split(',').map(s => s.trim().toLowerCase());

    // 寻找列索引辅助函数
    const findIndex = (candidates) => {
      for (const c of candidates) {
        const idx = header.indexOf(c);
        if (idx >= 0) return idx;
      }
      return -1;
    };

    // 匹配字段索引
    const frameIdx = findIndex(['frame', 'frame_idx', 'frame_id', 'idx', 'f']);
    const timeIdx = findIndex(['t', 'timestamp_ns', 'timestamp', 'time', 'ts']);
    const uIdx = findIndex(['u', 'ball_u', 'x_2d', 'u_px', 'x']);
    const vIdx = findIndex(['v', 'ball_v', 'y_2d', 'v_px', 'y']);
    const confIdx = findIndex(['conf', 'confidence', 'score', 'prob']);
    const statusIdx = findIndex(['status', 'state', 'flag', 'detector_status']);
    const xwIdx = findIndex(['x_w', 'x3d', 'xw']);
    const ywIdx = findIndex(['y_w', 'y3d', 'yw']);
    const zwIdx = findIndex(['z_w', 'z3d', 'zw']);

    // 至少需要存在坐标列候选
    if (uIdx === -1 && vIdx === -1 && xwIdx === -1) {
      console.warn('CSV missing coordinate columns');
      return false;
    }

    const rawParsed = [];
    const totalLines = rawLines.length;

    for (let i = 1; i < totalLines; i++) {
      const parts = rawLines[i].split(',').map(s => s.trim());
      if (parts.length === 0 || (parts.length === 1 && parts[0] === '')) continue;

      const fId = frameIdx >= 0 ? parseInt(parts[frameIdx], 10) || (i - 1) : (i - 1);

      // 时间解析 (秒或纳秒)
      let timeSec = (i - 1) * 0.0333;
      let timeNs = (i - 1) * 33333333;
      if (timeIdx >= 0 && parts[timeIdx]) {
        const tVal = parseFloat(parts[timeIdx]);
        if (!isNaN(tVal)) {
          if (tVal > 1e11) {
            // 纳秒
            timeNs = tVal;
            timeSec = tVal / 1e9;
          } else {
            // 秒
            timeSec = tVal;
            timeNs = Math.round(tVal * 1e9);
          }
        }
      }

      // 置信度解析 (支持 0~255 或 0~1.0)
      let conf = 0.9;
      if (confIdx >= 0 && parts[confIdx] !== undefined && parts[confIdx] !== '') {
        const rawConf = parseFloat(parts[confIdx]);
        if (!isNaN(rawConf)) {
          conf = rawConf > 1.0 ? rawConf / 255.0 : rawConf;
        }
      }

      // 状态解析
      let statusStr = 'detected';
      if (statusIdx >= 0 && parts[statusIdx]) {
        statusStr = parts[statusIdx].toLowerCase();
      }

      // 坐标解析与空值防护
      const rawU = uIdx >= 0 ? parts[uIdx] : '';
      const rawV = vIdx >= 0 ? parts[vIdx] : '';
      const isMissed = (rawU === '' || rawV === '' || statusStr === 'missed' || statusStr === 'insufficient_frames' || statusStr === 'warmup');

      let u = parseFloat(rawU);
      let v = parseFloat(rawV);
      const hasValid2D = !isMissed && !isNaN(u) && !isNaN(v);

      if (!hasValid2D) {
        u = null;
        v = null;
      }

      // 3D 坐标
      let xw = xwIdx >= 0 ? parseFloat(parts[xwIdx]) : NaN;
      let yw = ywIdx >= 0 ? parseFloat(parts[ywIdx]) : NaN;
      let zw = zwIdx >= 0 ? parseFloat(parts[zwIdx]) : NaN;

      rawParsed.push({
        frame_idx: fId,
        timestamp_ns: timeNs,
        time_sec: timeSec,
        ball_u: u,
        ball_v: v,
        confidence: conf,
        status: statusStr,
        is_interpolated: 0,
        valid: hasValid2D ? 1 : 0,
        x_w: isNaN(xw) ? null : xw,
        y_w: isNaN(yw) ? null : yw,
        z_w: isNaN(zw) ? null : zw
      });
    }

    if (rawParsed.length === 0) return false;

    // 线性插值修补漏检帧 (至多修补连续 6 帧跳变)
    this.interpolateMissingFrames(rawParsed);

    // 计算反投影 3D 坐标
    this.compute3DPositions(rawParsed);

    this.frames = rawParsed;
    this.currentIndex = 0;
    this.seek(0);
    return true;
  }

  /**
   * 平滑插值缺失帧与漏检点
   */
  interpolateMissingFrames(parsed) {
    const n = parsed.length;
    let lastValidIdx = -1;

    for (let i = 0; i < n; i++) {
      if (parsed[i].valid) {
        if (lastValidIdx !== -1 && i - lastValidIdx > 1 && i - lastValidIdx <= 8) {
          // 在 lastValidIdx 与 i 之间执行线性插值
          const pStart = parsed[lastValidIdx];
          const pEnd = parsed[i];
          const span = i - lastValidIdx;

          for (let k = lastValidIdx + 1; k < i; k++) {
            const alpha = (k - lastValidIdx) / span;
            parsed[k].ball_u = Math.round(pStart.ball_u + (pEnd.ball_u - pStart.ball_u) * alpha);
            parsed[k].ball_v = Math.round(pStart.ball_v + (pEnd.ball_v - pStart.ball_v) * alpha);
            parsed[k].confidence = pStart.confidence * (1 - alpha) + pEnd.confidence * alpha;
            parsed[k].is_interpolated = 1;
            parsed[k].valid = 1;
          }
        }
        lastValidIdx = i;
      }
    }

    // 处理起始与末尾若为 null 的兜底
    let defaultU = 960, defaultV = 540;
    for (let i = 0; i < n; i++) {
      if (parsed[i].ball_u !== null) {
        defaultU = parsed[i].ball_u;
        defaultV = parsed[i].ball_v;
        break;
      }
    }
    for (let i = 0; i < n; i++) {
      if (parsed[i].ball_u === null) {
        parsed[i].ball_u = defaultU;
        parsed[i].ball_v = defaultV;
        parsed[i].valid = 0;
      } else {
        defaultU = parsed[i].ball_u;
        defaultV = parsed[i].ball_v;
      }
    }
  }

  /**
   * 基于单目几何逆投影恢复 3D 世界坐标
   */
  compute3DPositions(parsed) {
    const total = parsed.length;
    for (let i = 0; i < total; i++) {
      const f = parsed[i];
      if (f.x_w === null || isNaN(f.x_w)) {
        // 单目透视几何重构 (标准机位 1920x1080 -> 世界坐标)
        const progress = total > 1 ? i / (total - 1) : 0;
        const depth = 6.0 + progress * 16.0; // 纵深 Z 从 -8m 运动到 +8m
        const normX = (f.ball_u - 960) / 1250;
        const normY = -(f.ball_v - 540) / 1250;

        f.x_w = normX * depth;
        f.y_w = Math.max(0.03, 3.2 + normY * depth);
        f.z_w = -8.0 + progress * 16.0;
      }
    }
  }

  play() {
    this.isPlaying = true;
    this.step();
  }

  pause() {
    this.isPlaying = false;
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }

  togglePlay() {
    if (this.isPlaying) {
      this.pause();
    } else {
      this.play();
    }
    return this.isPlaying;
  }

  setSpeed(speed) {
    this.playbackSpeed = Math.max(0.05, Math.min(2.0, speed));
  }

  seek(index) {
    if (this.frames.length === 0) return;
    this.currentIndex = Math.max(0, Math.min(this.frames.length - 1, index));
    this.dispatchCurrentFrame();
  }

  seekRatio(ratio) {
    if (this.frames.length === 0) return;
    const idx = Math.round(ratio * (this.frames.length - 1));
    this.seek(idx);
  }

  step() {
    if (!this.isPlaying) return;

    this.currentIndex++;
    if (this.currentIndex >= this.frames.length) {
      this.currentIndex = 0; // 循环慢动作回放
    }

    this.dispatchCurrentFrame();

    const intervalMs = Math.max(10, (33.3 / this.playbackSpeed));
    this.timer = setTimeout(() => this.step(), intervalMs);
  }

  dispatchCurrentFrame() {
    const frame = this.frames[this.currentIndex];
    if (!frame) return;

    if (this.callback) {
      this.callback({
        frame: frame,
        index: this.currentIndex,
        total: this.frames.length,
        progress: this.frames.length > 1 ? this.currentIndex / (this.frames.length - 1) : 0,
        timeSec: (this.currentIndex * 0.033).toFixed(2),
        totalSec: ((this.frames.length - 1) * 0.033).toFixed(2)
      });
    }
  }
}

window.ReplayEngine = ReplayEngine;
