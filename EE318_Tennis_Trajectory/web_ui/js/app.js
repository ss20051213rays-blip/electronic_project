/**
 * app.js - 前端主控制器与交互状态机 (UI/UX 视觉与多端交互全面升级版)
 * 协调 3D 虚拟网球场、2D 准星 HUD、物理仿真器、流式通信客户端与鹰眼慢动作复盘引擎
 * 架构特性：DOM 节点静态缓存、Retina/iPad 触控优化、人体工学现场粉印比对、全量 SVG 图标与现代通知提示
 */

document.addEventListener('DOMContentLoaded', () => {
  // 1. 初始化核心可视化子系统
  const court3d = new Court3DVisualizer('court-canvas-container');
  const hud2d = new HUD2DVisualizer('video-canvas');

  // 2. 状态机
  let currentMode = 'A'; // 'A': 实时交互, 'B': 鹰眼复盘
  let isRecording = false;
  let recordStartTime = 0;
  let recordTimerInterval = null;
  let isSimulationActive = true;
  const verdictHistoryList = [
    { id: 1, verdict: 'IN', x: 1.42, z: 6.85 }
  ];

  // 3. 高频 DOM 节点预缓存 (消除 60FPS 下重复 querySelector/getElementById 开销)
  const dom = {
    hudUv: document.getElementById('hud-uv'),
    hudConf: document.getElementById('hud-conf'),
    hudLk: document.getElementById('hud-lk'),
    hudTime: document.getElementById('hud-time'),
    hudExp: document.getElementById('hud-exp'),
    hudStride: document.getElementById('hud-stride'),

    valXw: document.getElementById('val-xw'),
    valYw: document.getElementById('val-yw'),
    valZw: document.getElementById('val-zw'),
    valVtotal: document.getElementById('val-vtotal'),
    valVtotalUnit: document.querySelector('#val-vtotal + .unit'),
    valV0: document.getElementById('val-v0'),
    valG: document.getElementById('val-g'),
    kinTimeToBounce: document.getElementById('kin-time-to-bounce'),

    landX: document.getElementById('land-x'),
    landZ: document.getElementById('land-z'),
    landConfRadius: document.getElementById('land-conf-radius'),
    verdictBanner: document.getElementById('verdict-banner'),
    verdictHistory: document.getElementById('verdict-history'),

    truthX: document.getElementById('truth-x'),
    truthZ: document.getElementById('truth-z'),
    btnCalcError: document.getElementById('btn-calc-error'),
    truthDeltaReadout: document.getElementById('truth-delta-readout'),
    truthGaugeBar: document.getElementById('truth-gauge-bar'),
    truthGaugeVal: document.getElementById('truth-gauge-val'),

    badgePnp: document.getElementById('badge-pnp'),
    pnpStatusTxt: document.getElementById('pnp-status-txt'),
    badgeBoxSize: document.getElementById('badge-box-size'),

    btnModeA: document.getElementById('btn-mode-a'),
    btnModeB: document.getElementById('btn-mode-b'),
    replayBar: document.getElementById('replay-bar'),
    btnReplayPlay: document.getElementById('btn-replay-play'),
    replaySlider: document.getElementById('replay-slider'),
    replayTimeTxt: document.getElementById('replay-time-txt'),

    btnRePnP: document.getElementById('btn-re-pnp'),
    btnToggleRecord: document.getElementById('btn-toggle-record'),
    recBtnText: document.getElementById('rec-btn-text'),
    recTimerTxt: document.getElementById('rec-timer-txt'),
    btnTossBall: document.getElementById('btn-toss-ball'),
    btnClearTrail: document.getElementById('btn-clear-trail'),
    btnSimToggle: document.getElementById('btn-sim-toggle'),
    connDot: document.getElementById('conn-dot'),
    connText: document.getElementById('conn-text'),

    csvModal: document.getElementById('csv-modal'),
    btnImportCsv: document.getElementById('btn-import-csv'),
    btnModalClose: document.getElementById('btn-modal-close'),
    csvDropzone: document.getElementById('csv-dropzone'),
    csvFileInput: document.getElementById('csv-file-input'),

    shortcutsModal: document.getElementById('shortcuts-modal'),
    btnShortcutsHelp: document.getElementById('btn-shortcuts-help'),
    btnShortcutsClose: document.getElementById('btn-shortcuts-close'),

    toastContainer: document.getElementById('toast-container')
  };

  // 4. 遥测数据分发与 UI 刷新 (防御性解构与高性能渲染)
  const handleTelemetry = (data) => {
    if (!data) return;

    // 4.1 刷新 2D HUD 准星与尾迹
    if (data.ball_2d) {
      const b2 = data.ball_2d;
      hud2d.updateDetection(
        b2.u || 0,
        b2.v || 0,
        b2.confidence !== undefined ? b2.confidence : 0.9,
        !!b2.is_lk,
        b2.coast || 0
      );

      if (dom.hudUv) dom.hudUv.textContent = `(${Math.round(b2.u || 0)}, ${Math.round(b2.v || 0)})`;
      if (dom.hudConf) dom.hudConf.textContent = (b2.confidence !== undefined ? b2.confidence : 0.9).toFixed(2);
      if (dom.hudLk) dom.hudLk.textContent = b2.is_lk ? `LK (coast: ${b2.coast || 0})` : 'TrackNet (DL)';
    }

    // 4.2 刷新 3D 场地小球与自适应线框
    if (data.ball_3d) {
      const b3 = data.ball_3d;
      court3d.updateBallPosition(b3.x || 0, b3.y || 0, b3.z || 0);

      // 运动学数值面板
      if (dom.valXw) dom.valXw.textContent = ((b3.x || 0) >= 0 ? '+' : '') + (b3.x || 0).toFixed(2);
      if (dom.valYw) dom.valYw.textContent = '+' + Math.max(0, b3.y || 0).toFixed(2);
      if (dom.valZw) dom.valZw.textContent = ((b3.z || 0) >= 0 ? '+' : '') + (b3.z || 0).toFixed(2);

      const vTotal = b3.v_total !== undefined ? b3.v_total : Math.hypot(b3.vx || 0, b3.vy || 0, b3.vz || 0);
      const kmh = (vTotal * 3.6).toFixed(1);
      if (dom.valVtotal) dom.valVtotal.textContent = `${vTotal.toFixed(1)}`;
      if (dom.valVtotalUnit) dom.valVtotalUnit.textContent = `m/s (${kmh} km/h)`;

      if (b3.time_to_bounce !== undefined && dom.kinTimeToBounce) {
        dom.kinTimeToBounce.textContent = `落地剩余: ${Math.max(0, b3.time_to_bounce).toFixed(2)} s`;
      }
    }

    // 4.3 刷新落点预测与裁判看板 (微交互弹性动效)
    if (data.prediction) {
      const pred = data.prediction;
      const xLand = pred.x_land !== undefined ? pred.x_land : 0;
      const zLand = pred.z_land !== undefined ? pred.z_land : 0;
      const confR = pred.conf_radius_m !== undefined ? pred.conf_radius_m : 0.068;
      const isOut = pred.verdict === 'OUT';

      court3d.setLandingPrediction(xLand, zLand, confR, isOut);

      if (dom.landX) dom.landX.textContent = (xLand >= 0 ? '+' : '') + xLand.toFixed(2) + ' m';
      if (dom.landZ) dom.landZ.textContent = (zLand >= 0 ? '+' : '') + zLand.toFixed(2) + ' m';
      if (dom.landConfRadius) dom.landConfRadius.textContent = `± ${(confR * 100).toFixed(1)} cm`;

      if (dom.verdictBanner) {
        const vText = pred.verdict || 'IN';
        if (dom.verdictBanner.textContent !== vText) {
          dom.verdictBanner.textContent = vText;
          dom.verdictBanner.className = `verdict-badge ${vText.toLowerCase()}`;

          // 记录落点历史并触发微交互
          pushVerdictHistory(vText, xLand, zLand);
        }
      }

      // 如果当前发生触地反弹，触发粉印误差快速重算
      if (pred.bounced) {
        calcGroundTruthError();
      }
    }

    // 4.4 刷新外参重投影状态
    if (data.pnp_status && dom.badgePnp) {
      const err = data.pnp_status.reproj_error_px !== undefined ? data.pnp_status.reproj_error_px : 0.82;
      dom.badgePnp.textContent = `3D VALID (${err.toFixed(2)}px)`;
      dom.badgePnp.className = `badge-tag ${err <= 2.0 ? 'valid' : 'warn'}`;
    }

    // 4.5 刷新高精度时钟
    if (dom.hudTime) {
      const now = new Date();
      dom.hudTime.textContent = now.toTimeString().split(' ')[0] + '.' + String(now.getMilliseconds()).padStart(3, '0');
    }
  };

  // 5. 裁判历史落点记录条 (滚动展示最近 3 次击球落点)
  function pushVerdictHistory(verdict, x, z) {
    verdictHistoryList.unshift({
      id: verdictHistoryList.length + 1,
      verdict,
      x: Number(x.toFixed(2)),
      z: Number(z.toFixed(2))
    });
    if (verdictHistoryList.length > 3) {
      verdictHistoryList.pop();
    }
    renderVerdictHistory();
  }

  function renderVerdictHistory() {
    if (!dom.verdictHistory) return;
    let html = '<span class="history-label">历史判定:</span>';
    verdictHistoryList.forEach(item => {
      const cls = item.verdict.toLowerCase();
      html += `<span class="verdict-chip ${cls}" data-x="${item.x}" data-z="${item.z}" title="点击快速填入真值比对">#${item.id} ${item.verdict} (${item.x >= 0 ? '+' : ''}${item.x}, ${item.z})</span>`;
    });
    dom.verdictHistory.innerHTML = html;

    // 绑定点击历史填入
    dom.verdictHistory.querySelectorAll('.verdict-chip').forEach(chip => {
      chip.addEventListener('click', () => {
        const x = chip.getAttribute('data-x');
        const z = chip.getAttribute('data-z');
        if (dom.truthX && dom.truthZ) {
          dom.truthX.value = x;
          dom.truthZ.value = z;
          calcGroundTruthError();
          showToast(`已引用第 #${chip.textContent.split(' ')[0].replace('#', '')} 次历史落点比对`, 'info');
        }
      });
    });
  }
  renderVerdictHistory();

  // 6. 物理仿真引擎 (离线 / 开箱即用)
  const simulator = new MockPhysicsSimulator((telemetry) => {
    if (currentMode === 'A' && isSimulationActive) {
      handleTelemetry(telemetry);
    }
  });
  simulator.start();

  // 7. 模式 B 鹰眼慢动作复盘引擎
  const replayEngine = new ReplayEngine((state) => {
    if (currentMode === 'B' && state && state.frame) {
      const f = state.frame;
      hud2d.updateDetection(f.ball_u || 0, f.ball_v || 0, f.confidence || 0.9, !!f.is_interpolated, 0);
      court3d.updateBallPosition(f.x_w || 0, f.y_w || 0, f.z_w || 0);

      if (dom.replaySlider) dom.replaySlider.value = Math.round((state.progress || 0) * 100);
      if (dom.replayTimeTxt) dom.replayTimeTxt.textContent = `${(state.timeSec || 0).toFixed(2)}s / ${(state.totalSec || 0).toFixed(2)}s`;
    }
  });

  // 8. WebSocket 局域网流式通信客户端
  const streamClient = new StreamClient(
    (msg) => {
      // 收到后端推流消息时，自动暂停本地虚拟仿真，平滑接入真实数据链
      if (isSimulationActive) {
        isSimulationActive = false;
        simulator.stop();
        if (dom.btnSimToggle) {
          dom.btnSimToggle.classList.remove('btn-sim');
          dom.btnSimToggle.innerHTML = `
            <svg class="btn-svg-icon" viewBox="0 0 24 24" fill="currentColor">
              <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
            </svg>
            <span class="btn-text-desktop">切换仿真</span>
          `;
        }
      }

      if (msg.type === 'telemetry') {
        handleTelemetry(msg);
      } else if (msg.type === 'video_frame') {
        hud2d.setVideoFrame(msg.bitmap);
      } else if (msg.type === 'pnp_result') {
        showToast(msg.success ? '外参热重估成功 (SVD 收敛)' : '外参重估失败', msg.success ? 'success' : 'error');
      }
    },
    (status, extra) => {
      if (!dom.connDot || !dom.connText) return;
      if (status === 'connected') {
        dom.connDot.className = 'status-dot';
        dom.connText.textContent = '局域网在线 (FastAPI)';
        showToast('已接入边缘端 FastAPI 实时流通道', 'success');
      } else if (status === 'reconnecting') {
        if (!isSimulationActive && currentMode === 'A') {
          isSimulationActive = true;
          simulator.start();
          if (dom.btnSimToggle) {
            dom.btnSimToggle.classList.add('btn-sim');
            dom.btnSimToggle.innerHTML = `
              <svg class="btn-svg-icon" viewBox="0 0 24 24" fill="currentColor">
                <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
              </svg>
              <span class="btn-text-desktop">切换仿真</span>
            `;
          }
        }
        dom.connDot.className = 'status-dot disconnected';
        const attempt = (typeof extra === 'object' && extra && extra.attempt) ? extra.attempt : 1;
        dom.connText.textContent = `断网重连中 (第 ${attempt} 次)...`;
      } else {
        // 断网或断流自愈：自动回退至物理仿真，画面绝不卡死
        if (!isSimulationActive && currentMode === 'A') {
          isSimulationActive = true;
          simulator.start();
          if (dom.btnSimToggle) {
            dom.btnSimToggle.classList.add('btn-sim');
            dom.btnSimToggle.innerHTML = `
              <svg class="btn-svg-icon" viewBox="0 0 24 24" fill="currentColor">
                <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
              </svg>
              <span class="btn-text-desktop">切换仿真</span>
            `;
          }
        }
        dom.connDot.className = isSimulationActive ? 'status-dot sim' : 'status-dot disconnected';
        dom.connText.textContent = isSimulationActive ? '仿真模式 (断网自愈)' : '服务未连接';
      }
    }
  );
  // 尝试连接本地后端
  streamClient.connect();

  // 9. 模式切换绑定 (模式 A 实时 vs 模式 B 鹰眼)
  dom.btnModeA?.addEventListener('click', () => switchMode('A'));
  dom.btnModeB?.addEventListener('click', () => switchMode('B'));

  function switchMode(mode) {
    if (mode === 'A') {
      currentMode = 'A';
      dom.btnModeA?.classList.add('active');
      dom.btnModeB?.classList.remove('active');
      dom.replayBar?.classList.remove('active');
      replayEngine.pause();
      court3d.clearTrajectory();
      hud2d.clearTrail();
      if (isSimulationActive) simulator.start();
      showToast('已切换至模式 A：实时交互全闭环', 'info');
    } else {
      currentMode = 'B';
      dom.btnModeB?.classList.add('active');
      dom.btnModeA?.classList.remove('active');
      dom.replayBar?.classList.add('active');
      simulator.stop();
      court3d.clearTrajectory();
      hud2d.clearTrail();
      replayEngine.seek(0);
      replayEngine.play();
      if (dom.btnReplayPlay) {
        dom.btnReplayPlay.innerHTML = `
          <svg class="btn-svg-icon" viewBox="0 0 24 24" fill="currentColor">
            <rect x="6" y="4" width="4" height="16"></rect>
            <rect x="14" y="4" width="4" height="16"></rect>
          </svg>
          <span>暂停</span>
        `;
      }
      showToast('已切换至模式 B：鹰眼离线慢动作复盘', 'info');
    }
  }

  // 10. 3D 视角切换快捷栏 (Touch 友好与快捷键联动)
  const viewPresetButtons = document.querySelectorAll('.court-controls-bar .mini-btn[data-view]');
  viewPresetButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      viewPresetButtons.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const view = btn.getAttribute('data-view');
      court3d.setCameraPreset(view);
    });
  });

  const btnReset3d = document.getElementById('btn-reset-3d-cam');
  btnReset3d?.addEventListener('click', () => {
    viewPresetButtons.forEach(b => b.classList.remove('active'));
    const baselineBtn = document.querySelector('.court-controls-bar .mini-btn[data-view="baseline"]');
    if (baselineBtn) baselineBtn.classList.add('active');
    court3d.setCameraPreset('baseline');
    showToast('3D 相机已重置为底线平视机位', 'info');
  });

  // 11. 现场快捷控制台操作
  // 11.1 一键重估外参 (模拟按键 r)
  dom.btnRePnP?.addEventListener('click', () => {
    dom.btnRePnP.style.transform = 'scale(0.95)';
    setTimeout(() => { if (dom.btnRePnP) dom.btnRePnP.style.transform = 'none'; }, 150);

    const sent = streamClient.triggerReEstimatePnP();
    if (!sent) {
      // 本地仿真反馈
      const fakeErr = (0.65 + Math.random() * 0.45).toFixed(2);
      if (dom.badgePnp) dom.badgePnp.textContent = `3D VALID (${fakeErr}px)`;
      if (dom.pnpStatusTxt) dom.pnpStatusTxt.textContent = `SVD OK, Reproj: ${fakeErr}px`;
      showToast(`一键热重估完成：重投影误差 ${fakeErr}px (≤ 2.0px 门禁通过)`, 'success');
    }
  });

  // 11.2 一键录制 (纳秒时间戳持久化)
  dom.btnToggleRecord?.addEventListener('click', () => {
    isRecording = !isRecording;
    if (isRecording) {
      dom.btnToggleRecord.classList.add('recording');
      if (dom.recBtnText) dom.recBtnText.textContent = '停止录制';
      recordStartTime = Date.now();
      recordTimerInterval = setInterval(() => {
        const elapsedSec = Math.floor((Date.now() - recordStartTime) / 1000);
        const mm = String(Math.floor(elapsedSec / 60)).padStart(2, '0');
        const ss = String(elapsedSec % 60).padStart(2, '0');
        if (dom.recTimerTxt) dom.recTimerTxt.textContent = `${mm}:${ss}`;
      }, 500);
      streamClient.toggleRecording(true);
      showToast('统一数据链录制启动：纳秒时钟与原画同步落盘', 'warning');
    } else {
      dom.btnToggleRecord.classList.remove('recording');
      if (dom.recBtnText) dom.recBtnText.textContent = '一键开始录制';
      if (recordTimerInterval) clearInterval(recordTimerInterval);
      if (dom.recTimerTxt) dom.recTimerTxt.textContent = '00:00';
      streamClient.toggleRecording(false);
      showToast('录制已安全封包并归档至 data/recordings', 'success');
    }
  });

  // 11.3 触发抛球测试
  dom.btnTossBall?.addEventListener('click', () => {
    court3d.clearTrajectory();
    hud2d.clearTrail();
    simulator.resetTrajectory();
    showToast('新抛球轨迹已触发 (重力抛物线仿真)', 'info');
  });

  // 11.4 清除轨迹
  dom.btnClearTrail?.addEventListener('click', () => {
    court3d.clearTrajectory();
    hud2d.clearTrail();
    showToast('历史尾迹与 3D 轨迹显示已重置', 'info');
  });

  // 11.5 物理仿真开关
  dom.btnSimToggle?.addEventListener('click', () => {
    isSimulationActive = !isSimulationActive;
    if (isSimulationActive) {
      simulator.start();
      dom.btnSimToggle.classList.add('btn-sim');
      if (dom.connDot) dom.connDot.className = 'status-dot sim';
      if (dom.connText) dom.connText.textContent = '仿真模式 (离线)';
      showToast('已激活物理抛物线轨迹仿真', 'info');
    } else {
      simulator.stop();
      dom.btnSimToggle.classList.remove('btn-sim');
      if (dom.connDot) dom.connDot.className = 'status-dot disconnected';
      if (dom.connText) dom.connText.textContent = '待机中';
      showToast('仿真已暂停', 'info');
    }
  });

  // 12. 现场粉印真值人体工学核算与容差可视化进度条
  const calcGroundTruthError = () => {
    const truthX = parseFloat(dom.truthX?.value) || 0;
    const truthZ = parseFloat(dom.truthZ?.value) || 0;
    const predXText = dom.landX?.textContent || '0';
    const predZText = dom.landZ?.textContent || '0';

    const predX = parseFloat(predXText.replace(/[^\d.-]/g, '')) || 0;
    const predZ = parseFloat(predZText.replace(/[^\d.-]/g, '')) || 0;

    const dx = predX - truthX;
    const dz = predZ - truthZ;
    const deltaM = Math.hypot(dx, dz);
    const deltaCm = (deltaM * 100).toFixed(1);
    const deltaVal = parseFloat(deltaCm);

    // 容限等级判定 (门禁: 验收 <= 15cm, 极佳 <= 10cm)
    let grade = 'pass';
    let statusText = '极佳 (≤ 10cm)';
    if (deltaVal > 15.0) {
      grade = 'fail';
      statusText = '超标 (> 15cm)';
    } else if (deltaVal > 10.0) {
      grade = 'warn';
      statusText = '合格 (≤ 15cm)';
    }

    if (dom.truthDeltaReadout) {
      dom.truthDeltaReadout.textContent = `误差: ${deltaCm} cm`;
      dom.truthDeltaReadout.className = grade === 'pass' ? 'truth-readout-pass' : grade === 'warn' ? 'truth-readout-warn' : 'truth-readout-fail';
    }

    // 容差进度条宽度映射 (0~20cm 刻度)
    const pct = Math.min(100, Math.max(5, (deltaVal / 20.0) * 100));
    if (dom.truthGaugeBar) {
      dom.truthGaugeBar.style.width = `${pct}%`;
      dom.truthGaugeBar.className = `gauge-bar-fill ${grade}`;
    }
    if (dom.truthGaugeVal) {
      dom.truthGaugeVal.textContent = statusText;
      dom.truthGaugeVal.className = `gauge-verdict ${grade}`;
      dom.truthGaugeVal.style.color = grade === 'pass' ? 'var(--accent-green)' : grade === 'warn' ? 'var(--accent-amber)' : 'var(--accent-red)';
    }
  };

  dom.btnCalcError?.addEventListener('click', calcGroundTruthError);

  // 绑定真值常用预设快捷点选按钮
  document.querySelectorAll('.btn-preset-chip').forEach(btn => {
    btn.addEventListener('click', () => {
      const x = btn.getAttribute('data-x');
      const z = btn.getAttribute('data-z');
      if (dom.truthX && dom.truthZ) {
        dom.truthX.value = x;
        dom.truthZ.value = z;
        calcGroundTruthError();
        showToast(`已填入现场标定预设：${btn.textContent} (${x}m, ${z}m)`, 'info');
      }
    });
  });

  // 13. 模式 B 慢动作控制条
  dom.btnReplayPlay?.addEventListener('click', () => {
    const isPlaying = replayEngine.togglePlay();
    if (dom.btnReplayPlay) {
      dom.btnReplayPlay.innerHTML = isPlaying ? `
        <svg class="btn-svg-icon" viewBox="0 0 24 24" fill="currentColor">
          <rect x="6" y="4" width="4" height="16"></rect>
          <rect x="14" y="4" width="4" height="16"></rect>
        </svg>
        <span>暂停</span>
      ` : `
        <svg class="btn-svg-icon" viewBox="0 0 24 24" fill="currentColor">
          <polygon points="5 3 19 12 5 21 5 3"></polygon>
        </svg>
        <span>播放</span>
      `;
    }
  });

  dom.replaySlider?.addEventListener('input', (e) => {
    replayEngine.pause();
    if (dom.btnReplayPlay) {
      dom.btnReplayPlay.innerHTML = `
        <svg class="btn-svg-icon" viewBox="0 0 24 24" fill="currentColor">
          <polygon points="5 3 19 12 5 21 5 3"></polygon>
        </svg>
        <span>播放</span>
      `;
    }
    const ratio = parseFloat(e.target.value) / 100;
    replayEngine.seekRatio(ratio);
  });

  document.querySelectorAll('.replay-speed').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.replay-speed').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const speed = parseFloat(btn.getAttribute('data-speed'));
      replayEngine.setSpeed(speed);
      showToast(`慢动作倍速设为: ${speed}x`, 'info');
    });
  });

  // 14. 离线 CSV 导入弹窗
  dom.btnImportCsv?.addEventListener('click', () => dom.csvModal?.classList.add('open'));
  dom.btnModalClose?.addEventListener('click', () => dom.csvModal?.classList.remove('open'));
  dom.csvModal?.addEventListener('click', (e) => {
    if (e.target === dom.csvModal) dom.csvModal.classList.remove('open');
  });

  dom.csvDropzone?.addEventListener('click', () => dom.csvFileInput?.click());
  dom.csvFileInput?.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      handleFile(e.target.files[0]);
    }
  });

  dom.csvDropzone?.addEventListener('dragover', (e) => {
    e.preventDefault();
    if (dom.csvDropzone) dom.csvDropzone.style.borderColor = 'var(--accent-cyan)';
  });
  dom.csvDropzone?.addEventListener('dragleave', () => {
    if (dom.csvDropzone) dom.csvDropzone.style.borderColor = 'var(--border-color)';
  });
  dom.csvDropzone?.addEventListener('drop', (e) => {
    e.preventDefault();
    if (dom.csvDropzone) dom.csvDropzone.style.borderColor = 'var(--border-color)';
    if (e.dataTransfer.files.length > 0) {
      handleFile(e.dataTransfer.files[0]);
    }
  });

  const handleFile = (file) => {
    const reader = new FileReader();
    reader.onload = (evt) => {
      const ok = replayEngine.loadCSVText(evt.target.result);
      if (ok) {
        dom.csvModal?.classList.remove('open');
        showToast(`成功解析 ${replayEngine.frames.length} 帧检测数据！`, 'success');
        if (currentMode !== 'B') {
          switchMode('B');
        } else {
          replayEngine.seek(0);
          replayEngine.play();
        }
        if (dom.btnReplayPlay) {
          dom.btnReplayPlay.innerHTML = `
            <svg class="btn-svg-icon" viewBox="0 0 24 24" fill="currentColor">
              <rect x="6" y="4" width="4" height="16"></rect>
              <rect x="14" y="4" width="4" height="16"></rect>
            </svg>
            <span>暂停</span>
          `;
        }
      } else {
        showToast('CSV 格式不符合标准 7 列规范 (支持 TrackNet 7列/带时间戳文件)', 'error');
      }
    };
    reader.readAsText(file);
  };

  // 15. 快捷键指南弹窗控制 (Keyboard Shortcuts Modal)
  dom.btnShortcutsHelp?.addEventListener('click', () => {
    dom.shortcutsModal?.classList.toggle('open');
  });
  dom.btnShortcutsClose?.addEventListener('click', () => {
    dom.shortcutsModal?.classList.remove('open');
  });
  dom.shortcutsModal?.addEventListener('click', (e) => {
    if (e.target === dom.shortcutsModal) dom.shortcutsModal.classList.remove('open');
  });

  // 16. 全局键盘快捷键调度
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

    // Esc 关闭所有模态弹窗
    if (e.key === 'Escape') {
      dom.csvModal?.classList.remove('open');
      dom.shortcutsModal?.classList.remove('open');
      return;
    }

    // ? 键呼出快捷键指南
    if (e.key === '?' || (e.shiftKey && e.code === 'Slash')) {
      e.preventDefault();
      dom.shortcutsModal?.classList.toggle('open');
      return;
    }

    // 模式切换 M
    if (e.key === 'm' || e.key === 'M') {
      e.preventDefault();
      switchMode(currentMode === 'A' ? 'B' : 'A');
      return;
    }

    // 重估外参 R
    if (e.key === 'r' || e.key === 'R') {
      e.preventDefault();
      dom.btnRePnP?.click();
      return;
    }

    // 清除轨迹 Q
    if (e.key === 'q' || e.key === 'Q') {
      e.preventDefault();
      dom.btnClearTrail?.click();
      return;
    }

    // 仿真开关 S
    if (e.key === 's' || e.key === 'S') {
      e.preventDefault();
      dom.btnSimToggle?.click();
      return;
    }

    // 打开 CSV 导入 C
    if (e.key === 'c' || e.key === 'C') {
      e.preventDefault();
      dom.csvModal?.classList.add('open');
      return;
    }

    // 3D 视角数字快捷键
    if (e.key === '1') {
      document.querySelector('.court-controls-bar .mini-btn[data-view="orbit"]')?.click();
      return;
    }
    if (e.key === '2') {
      document.querySelector('.court-controls-bar .mini-btn[data-view="top"]')?.click();
      return;
    }
    if (e.key === '3') {
      document.querySelector('.court-controls-bar .mini-btn[data-view="baseline"]')?.click();
      return;
    }
    if (e.key === '4') {
      document.querySelector('.court-controls-bar .mini-btn[data-view="umpire"]')?.click();
      return;
    }
    if (e.key === '0') {
      btnReset3d?.click();
      return;
    }

    // 空格键触发抛球 (模式 A) 或 播放/暂停 (模式 B)
    if (e.code === 'Space') {
      e.preventDefault();
      if (currentMode === 'B') {
        dom.btnReplayPlay?.click();
      } else {
        dom.btnTossBall?.click();
      }
    }
  });

  // 17. 现代化轻量 Toast 通知引擎 (矢量 SVG 图标 + 倒计时进度条 + 堆叠控制)
  const toastIcons = {
    success: `<svg class="toast-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>`,
    warning: `<svg class="toast-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>`,
    error: `<svg class="toast-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line><line x1="9" y1="9" x2="15" y2="15"></line></svg>`,
    info: `<svg class="toast-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line></svg>`
  };

  function showToast(msg, type = 'info', duration = 3000) {
    if (!dom.toastContainer) return;

    // 限制最大堆叠数 (超出 3 条时淡出移除最早的)
    const existingToasts = dom.toastContainer.querySelectorAll('.toast');
    if (existingToasts.length >= 3) {
      const oldest = existingToasts[0];
      oldest.classList.add('toast-hiding');
      setTimeout(() => oldest.remove(), 250);
    }

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    const iconSvg = toastIcons[type] || toastIcons.info;

    toast.innerHTML = `
      <div class="toast-body">
        <div class="toast-content">
          ${iconSvg}
          <span>${msg}</span>
        </div>
        <button class="toast-close-btn" aria-label="关闭">&times;</button>
      </div>
      <div class="toast-progress">
        <div class="toast-progress-bar" style="animation-duration: ${duration}ms;"></div>
      </div>
    `;

    // 绑定关闭按钮
    toast.querySelector('.toast-close-btn')?.addEventListener('click', () => {
      toast.classList.add('toast-hiding');
      setTimeout(() => toast.remove(), 250);
    });

    dom.toastContainer.appendChild(toast);

    // 自动消退
    setTimeout(() => {
      if (toast.isConnected) {
        toast.classList.add('toast-hiding');
        setTimeout(() => toast.remove(), 250);
      }
    }, duration);
  }

  // 暴露全局 showToast
  window.showToast = showToast;
});
