/**
 * hud2d.js - 2D 视频流与 TrackNet 极清准星、高分屏抗锯齿及批处理发光拖影渲染引擎
 * 核心优化特性：
 * 1. Retina / HiDPI (devicePixelRatio) 物理像素精确映射与无锯齿超采样
 * 2. 动态分辨率映射 (支持 1080p, 720p 视频流及归一化坐标自适应)
 * 3. 拖影尾迹多通道批处理绘制 (Glow Pass + Crisp Core Pass)，避免逐段上下文状态颠簸
 * 4. Page Visibility API 自动休眠与完整生命周期管理
 */

class HUD2DVisualizer {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    if (!this.canvas) {
      console.error(`Canvas #${canvasId} not found`);
      return;
    }
    this.ctx = this.canvas.getContext('2d');

    // 逻辑尺寸与高 DPI 比例
    this.logicalWidth = 800;
    this.logicalHeight = 450;
    this.dpr = window.devicePixelRatio || 1;

    // 视频源分辨率 (默认 1920x1080，支持 1280x720 或任意分辨率动态切换)
    this.sourceResolution = {
      width: 1920,
      height: 1080
    };

    // 历史追踪尾迹 (存放 {u, v, timestamp, conf})
    this.trail = [];
    this.maxTrailLength = 30;

    // 当前最新检测球心
    this.currentBall = {
      u: 960,
      v: 540,
      conf: 0.96,
      visible: false,
      isLK: false,
      coast: 0
    };

    // 背景图像 (来自真实相机帧流 / 视频流 / ImageBitmap)
    this.bgImage = null;

    // 渲染循环与生命周期
    this.rafId = null;
    this.isDisposed = false;
    this.isVisible = true;

    // 事件监听句柄
    this._onResize = () => this.resizeCanvas();
    this._onVisibilityChange = () => this.handleVisibilityChange();
    this._resizeObserver = null;

    this.init();
  }

  init() {
    this.resizeCanvas();
    window.addEventListener('resize', this._onResize);
    document.addEventListener('visibilitychange', this._onVisibilityChange);
    if (typeof ResizeObserver !== 'undefined' && this.canvas.parentElement) {
      this._resizeObserver = new ResizeObserver(() => this.resizeCanvas());
      this._resizeObserver.observe(this.canvas.parentElement);
    }
    this.renderLoop();
  }

  setSourceResolution(width, height) {
    if (width > 0 && height > 0) {
      this.sourceResolution.width = width;
      this.sourceResolution.height = height;
    }
  }

  resizeCanvas() {
    if (!this.canvas || this.isDisposed) return;
    const parent = this.canvas.parentElement;
    const rect = parent ? parent.getBoundingClientRect() : { width: 800, height: 450 };

    this.logicalWidth = Math.max(1, Math.round(rect.width || 800));
    this.logicalHeight = Math.max(1, Math.round(rect.height || 450));
    this.dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 3));

    // 设置物理像素分辨率 (消除 Retina 屏模糊锯齿)
    this.canvas.width = Math.round(this.logicalWidth * this.dpr);
    this.canvas.height = Math.round(this.logicalHeight * this.dpr);

    // 设置 CSS 样式尺寸
    this.canvas.style.width = `${this.logicalWidth}px`;
    this.canvas.style.height = `${this.logicalHeight}px`;
  }

  setVideoFrame(imageOrBitmap) {
    this.bgImage = imageOrBitmap;
    if (imageOrBitmap) {
      const srcW = imageOrBitmap.videoWidth || imageOrBitmap.naturalWidth || imageOrBitmap.width;
      const srcH = imageOrBitmap.videoHeight || imageOrBitmap.naturalHeight || imageOrBitmap.height;
      if (srcW && srcH && (srcW !== this.sourceResolution.width || srcH !== this.sourceResolution.height)) {
        this.setSourceResolution(srcW, srcH);
      }
    }
  }

  updateDetection(u, v, conf, isLK = false, coast = 0, source = null, isEstimate = false, trackState = null) {
    if (this.isDisposed) return;

    // 容错与坐标归一化检测
    const numU = Number(u);
    const numV = Number(v);
    const numConf = Number(conf);

    if (isNaN(numU) || isNaN(numV)) return;

    const realPixelSource = source === 'camera' || /^trial\d+(_test_input)?$/.test(source || '');
    this.currentBall = {
      u: numU,
      v: numV,
      conf: isNaN(numConf) ? 0.9 : numConf,
      visible: realPixelSource || numConf > 0.25,
      isLK: Boolean(isLK),
      isEstimate: Boolean(isEstimate),
      trackState: trackState || (isEstimate ? 'COAST' : 'LOCKED'),
      coast: Number(coast) || 0,
      source
    };

    if (this.currentBall.visible) {
      this.trail.push({
        u: numU,
        v: numV,
        conf: this.currentBall.conf,
        time: performance.now(),
        source,
        isEstimate: this.currentBall.isEstimate
      });
      if (this.trail.length > this.maxTrailLength) {
        this.trail.shift();
      }
    }
  }

  clearDetection() {
    this.currentBall.visible = false;
    this.trail = [];
  }

  clearTrail() {
    this.trail = [];
  }

  handleVisibilityChange() {
    if (document.visibilityState === 'hidden') {
      this.isVisible = false;
      if (this.rafId) {
        cancelAnimationFrame(this.rafId);
        this.rafId = null;
      }
    } else {
      this.isVisible = true;
      if (!this.rafId && !this.isDisposed) {
        this.renderLoop();
      }
    }
  }

  renderLoop() {
    if (this.isDisposed) return;
    this.rafId = requestAnimationFrame(() => this.renderLoop());
    this.draw();
  }

  /**
   * 计算保持源画面宽高比 (contain) 的绘制区域，避免裁剪或拉伸。
   */
  getContentRect() {
    const lw = this.logicalWidth;
    const lh = this.logicalHeight;
    const srcW = this.sourceResolution.width || lw;
    const srcH = this.sourceResolution.height || lh;
    if (srcW <= 0 || srcH <= 0 || lw <= 0 || lh <= 0) {
      return { x: 0, y: 0, width: lw, height: lh };
    }
    const scale = Math.min(lw / srcW, lh / srcH);
    const width = srcW * scale;
    const height = srcH * scale;
    return {
      x: (lw - width) * 0.5,
      y: (lh - height) * 0.5,
      width,
      height
    };
  }

  /**
   * 将源坐标映射至当前逻辑画板（与 contain 绘制区域严格对齐）
   */
  mapCoords(u, v, source = null) {
    const rect = this.getContentRect();
    const realPixelSource = source === 'camera' || /^trial\d+(_test_input)?$/.test(source || '');
    // 若输入已在 0~1 归一化区间
    if (!realPixelSource && u >= 0 && u <= 1.0 && v >= 0 && v <= 1.0) {
      return {
        x: rect.x + u * rect.width,
        y: rect.y + v * rect.height
      };
    }
    // 按照配置的 sourceResolution (默认 1920x1080 / 1280x720) 映射
    const x = rect.x + (u / this.sourceResolution.width) * rect.width;
    const y = rect.y + (v / this.sourceResolution.height) * rect.height;
    return { x, y };
  }

  draw() {
    const ctx = this.ctx;
    if (!ctx) return;

    const lw = this.logicalWidth;
    const lh = this.logicalHeight;
    const dpr = this.dpr;

    // 清除全量物理像素
    ctx.save();
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    // 缩放至逻辑视口 (HiDPI 极清坐标系)
    ctx.scale(dpr, dpr);

    // 1. 绘制背景 (保持宽高比完整显示真实视频帧，避免裁剪或拉伸)
    if (this.bgImage && this.bgImage.complete !== false && this.bgImage.naturalWidth !== 0) {
      ctx.fillStyle = '#020409';
      ctx.fillRect(0, 0, lw, lh);
      const rect = this.getContentRect();
      ctx.drawImage(this.bgImage, rect.x, rect.y, rect.width, rect.height);
    } else {
      this.drawProceduralBackground(ctx, lw, lh);
    }

    // 2. 批处理两道 Pass 绘制高能拖影尾迹
    this.drawMotionTrailBatched(ctx, lw, lh);

    // 3. 绘制 TrackNet 工业级准星与置信度雷达
    if (this.currentBall.visible) {
      this.drawCrosshair(ctx, lw, lh, this.currentBall);
    }

    ctx.restore();
  }

  drawProceduralBackground(ctx, w, h) {
    // 科技感微渐变深黑底色
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, '#0a1020');
    grad.addColorStop(1, '#050710');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // 辅线网格
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.08)';
    ctx.lineWidth = 1;

    // 透视地平线
    const horizon = h * 0.45;
    ctx.beginPath();
    ctx.moveTo(0, horizon);
    ctx.lineTo(w, horizon);
    ctx.stroke();

    // 球场透视侧翼边线
    ctx.beginPath();
    ctx.moveTo(w * 0.15, h);
    ctx.lineTo(w * 0.35, horizon);
    ctx.moveTo(w * 0.85, h);
    ctx.lineTo(w * 0.65, horizon);
    ctx.stroke();

    // 画面中央准心框与微刻度
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.15)';
    ctx.strokeRect(w * 0.5 - 24, h * 0.5 - 24, 48, 48);

    ctx.fillStyle = 'rgba(148, 163, 184, 0.4)';
    ctx.font = '10px ui-monospace, monospace';
    ctx.fillText(`${this.sourceResolution.width}×${this.sourceResolution.height} (LIVE FEED)`, 14, 22);
  }

  /**
   * 批处理发光拖影 (Glow Pass + Crisp Core Pass)
   * 彻底避免在 for 循环中反复设置 shadowBlur 导致 GPU 状态重置与渲染瓶颈
   */
  drawMotionTrailBatched(ctx, w, h) {
    const len = this.trail.length;
    if (len < 2) return;

    // 转换所有轨迹点坐标
    const pts = new Array(len);
    for (let i = 0; i < len; i++) {
      pts[i] = this.mapCoords(this.trail[i].u, this.trail[i].v, this.trail[i].source);
    }

    // ==========================================
    // Pass 1: 单次发光晕影路径 (Glow Pass)
    // ==========================================
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < len; i++) {
      ctx.lineTo(pts[i].x, pts[i].y);
    }
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.45)';
    ctx.lineWidth = 5;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.shadowColor = '#06b6d4';
    ctx.shadowBlur = 10;
    ctx.stroke();
    ctx.restore();

    // ==========================================
    // Pass 2: 渐进锐利高光内芯 (Crisp Core Pass)
    // ==========================================
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.shadowBlur = 0; // 核心线关闭阴影，保障高刷性能与锐利度

    for (let i = 1; i < len; i++) {
      const p0 = pts[i - 1];
      const p1 = pts[i];
      const progress = i / len;
      const alpha = 0.2 + progress * 0.8;
      const lineWidth = 1.2 + progress * 2.8;

      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.strokeStyle = `rgba(165, 243, 252, ${alpha})`;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    }
    ctx.restore();
  }

  drawCrosshair(ctx, w, h, ball) {
    const pos = this.mapCoords(ball.u, ball.v, ball.source);
    const r = 16;

    ctx.save();
    ctx.translate(pos.x, pos.y);

    const isReal = ball.source === 'camera' || /^trial\d+(_test_input)?$/.test(ball.source || '');
    const isEst = Boolean(ball.isEstimate);
    const isLK = ball.isLK || isEst;
    const strokeColor = isLK ? '#f59e0b' : '#06b6d4';
    const tagBg = isLK ? 'rgba(245, 158, 11, 0.2)' : 'rgba(6, 182, 212, 0.2)';

    // 准星外环与光晕
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 1.8;
    ctx.shadowColor = strokeColor;
    ctx.shadowBlur = 8;
    if (isEst) ctx.setLineDash([4, 3]);

    // 1. 动态双弧准心环
    ctx.beginPath();
    ctx.arc(0, 0, r, 0.15 * Math.PI, 0.85 * Math.PI);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(0, 0, r, 1.15 * Math.PI, 1.85 * Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);

    // 2. 四向准星精密刻度线
    const tickLen = 7;
    ctx.beginPath();
    ctx.moveTo(0, -r - tickLen); ctx.lineTo(0, -r + 2);
    ctx.moveTo(0, r - 2);        ctx.lineTo(0, r + tickLen);
    ctx.moveTo(-r - tickLen, 0); ctx.lineTo(-r + 2, 0);
    ctx.moveTo(r - 2, 0);        ctx.lineTo(r + tickLen, 0);
    ctx.stroke();

    // 3. 中心锁定光斑
    ctx.shadowBlur = 0;
    ctx.fillStyle = isEst ? '#fbbf24' : '#ffffff';
    ctx.beginPath();
    ctx.arc(0, 0, 2.5, 0, Math.PI * 2);
    ctx.fill();

    // 4. 精密科技标签 (HUD Callout)
    const coordStr = `(${Math.round(ball.u)}, ${Math.round(ball.v)})`;
    const label = isReal
      ? (isEst ? `MONO · 滑行估计 ${coordStr}` : `MONO ${coordStr}`)
      : `${isLK ? 'LK OPTICAL' : '遥测'}: ${(ball.conf * 100).toFixed(0)}%`;
    ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
    const textWidth = ctx.measureText(label).width;

    ctx.fillStyle = tagBg;
    ctx.fillRect(r + 4, -18, textWidth + 8, 15);
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 1;
    ctx.strokeRect(r + 4, -18, textWidth + 8, 15);

    ctx.fillStyle = strokeColor;
    ctx.fillText(label, r + 8, -7);

    ctx.restore();
  }

  destroy() {
    this.isDisposed = true;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    window.removeEventListener('resize', this._onResize);
    document.removeEventListener('visibilitychange', this._onVisibilityChange);
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
    this.bgImage = null;
    this.trail = [];
  }
}

window.HUD2DVisualizer = HUD2DVisualizer;
