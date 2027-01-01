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
  // Generated physics is opt-in; it must not be mistaken for camera telemetry.
  let isSimulationActive = false;
  let hasLiveTelemetry = false;
  const verdictHistoryList = [];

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
  const liveState = document.getElementById('live-state');
  const liveSourceSelect = document.getElementById('live-source-select');
  const liveStart = document.getElementById('btn-live-start');
  const liveStop = document.getElementById('btn-live-stop');
  const liveRecord = document.getElementById('btn-live-record');
  const livePauseReview = document.getElementById('btn-live-pause-review');
  const liveReplay = document.getElementById('btn-live-replay');
  const xyzReadout = document.getElementById('xyz-live-readout');
  const predBasisFrame = document.getElementById('pred-basis-frame');
  const predStatusText = document.getElementById('pred-status-text');
  const predEtaText = document.getElementById('pred-eta-text');
  const liveCountersText = document.getElementById('live-counters-text');
  const reviewStateBadge = document.getElementById('review-state-badge');
  const reviewClipIdEl = document.getElementById('review-clip-id');
  const reviewProgressText = document.getElementById('review-progress-text');
  const reviewProgressBar = document.getElementById('review-progress-bar');
  const reviewErrorText = document.getElementById('review-error-text');
  const reviewRetryBtn = document.getElementById('btn-review-retry');
  const reviewReplayLink = document.getElementById('btn-review-replay');
  const reviewClipsList = document.getElementById('review-clips-list');
  const reviewDrawer = document.getElementById('review-drawer');
  const reviewDrawerToggle = document.getElementById('btn-review-drawer-toggle');
  const reviewClipsCount = document.getElementById('review-clips-count');

  function setLivePhase(phase) {
    if (liveState) liveState.dataset.phase = phase || 'idle';
  }

  reviewDrawerToggle?.addEventListener('click', () => {
    if (!reviewDrawer) return;
    const willOpen = reviewDrawer.hidden;
    reviewDrawer.hidden = !willOpen;
    reviewDrawerToggle.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
  });
  let livePreview = null;
  let previewBitmap = null;
  let activeReviewClipId = null;
  let reviewPollTimer = null;
  let pauseReviewInFlight = false;
  let retryInFlight = false;

  const predStatusLabels = {
    IDLE: '待机',
    SUCCESS: '有效预测',
    STALE: '已过期',
    PAST: '触地时刻已过',
    INSUFFICIENT_OBSERVATIONS: '观测不足',
    INSUFFICIENT_TIME_SPAN: '跨度不足',
    NO_LOCKED_OBSERVATION: '无锁定观测',
    DEGENERATE_GEOMETRY: '几何退化',
    INVALID_DEPTH: '深度无效',
    EXCESSIVE_RESIDUAL: '残差过大',
    NO_GROUND_INTERSECTION: '无地面交点',
    NUMERICAL_INSTABILITY: '数值不稳定',
    FIT_FAILED: '拟合失败',
  };

  // 4. 遥测数据分发与 UI 刷新 (防御性解构与高性能渲染)
  const handleTelemetry = (data) => {
    if (!data) return;

    // 4.1 刷新 2D HUD 准星与尾迹
    const isRealSource = data.source === 'camera' || /^trial\d+(_test_input)?$/.test(data.source || '');
    if (Number.isFinite(data.ball_2d?.u) && Number.isFinite(data.ball_2d?.v)) {
      const b2 = data.ball_2d;
      const isEst = Boolean(b2.is_estimate) || b2.state === 'COAST' || data.track_state === 'COAST';
      hud2d.updateDetection(
        b2.u,
        b2.v,
        b2.confidence ?? (isRealSource ? undefined : 0.9),
        !!b2.is_lk,
        b2.coast || 0,
        data.source,
        isEst,
        data.track_state
      );

      if (dom.hudUv) dom.hudUv.textContent = Number.isFinite(b2.u) && Number.isFinite(b2.v)
        ? `(${Math.round(b2.u)}, ${Math.round(b2.v)})${isEst ? ' [估计]' : ''}` : '未锁定';
      if (dom.hudConf) dom.hudConf.textContent = Number.isFinite(b2.confidence) ? b2.confidence.toFixed(2) : '—';
      if (dom.hudLk) dom.hudLk.textContent = b2.is_lk
        ? `LK (coast: ${b2.coast || 0})`
        : (isRealSource
          ? (isEst ? 'Mono · 滑行估计（不参与拟合）' : `MonoBallTracker · ${data.track_state || 'LOCKED'}`)
          : '遥测追踪');
    } else {
      hud2d.clearDetection?.();
      if (dom.hudUv) dom.hudUv.textContent = '未锁定';
      if (dom.hudConf) dom.hudConf.textContent = '—';
      if (dom.hudLk) dom.hudLk.textContent = data.track_state || '未锁定';
    }

    // 4.2 刷新 3D 场地小球与自适应线框
    if (data.ball_3d && Number.isFinite(data.ball_3d.x) && Number.isFinite(data.ball_3d.y) && Number.isFinite(data.ball_3d.z)) {
      const b3 = data.ball_3d;
      court3d.updateBallPosition(b3.x, b3.y, b3.z);
      if (xyzReadout) xyzReadout.textContent = `X ${b3.x.toFixed(3)}　Y ${b3.y.toFixed(3)}　Z ${b3.z.toFixed(3)} m`;

      // 运动学数值面板
      if (dom.valXw) dom.valXw.textContent = ((b3.x || 0) >= 0 ? '+' : '') + (b3.x || 0).toFixed(2);
      if (dom.valYw) dom.valYw.textContent = (b3.y >= 0 ? '+' : '') + b3.y.toFixed(2);
      if (dom.valZw) dom.valZw.textContent = ((b3.z || 0) >= 0 ? '+' : '') + (b3.z || 0).toFixed(2);

      const vTotal = b3.v_total ?? ([b3.vx, b3.vy, b3.vz].every(Number.isFinite) ? Math.hypot(b3.vx, b3.vy, b3.vz) : null);
      if (dom.valVtotal) dom.valVtotal.textContent = Number.isFinite(vTotal) ? vTotal.toFixed(1) : '—';
      if (dom.valVtotalUnit) dom.valVtotalUnit.textContent = Number.isFinite(vTotal) ? `m/s (${(vTotal * 3.6).toFixed(1)} km/h)` : 'm/s';

      const remainingMs = data.prediction?.remaining_ms;
      if (dom.kinTimeToBounce) {
        dom.kinTimeToBounce.textContent = Number.isFinite(remainingMs) ? `落地剩余: ${remainingMs.toFixed(0)} ms`
          : (Number.isFinite(b3.time_to_bounce) ? `落地剩余: ${Math.max(0, b3.time_to_bounce).toFixed(2)} s` : '暂无触地预测');
      }
    } else if (typeof court3d.clearBallPosition === 'function') {
      court3d.clearBallPosition();
      if (xyzReadout) xyzReadout.textContent = 'X —　Y —　Z — m';
      if (dom.valXw) dom.valXw.textContent = '—';
      if (dom.valYw) dom.valYw.textContent = '—';
      if (dom.valZw) dom.valZw.textContent = '—';
      if (dom.valVtotal) dom.valVtotal.textContent = '—';
      if (dom.valVtotalUnit) dom.valVtotalUnit.textContent = 'm/s';
      if (dom.kinTimeToBounce) dom.kinTimeToBounce.textContent = '等待有效三维拟合';
    }

    // 4.3 刷新异步落点预测与裁判看板 (微交互弹性动效)
    const asyncPred = data.async_prediction || null;
    const validPred = data.prediction &&
      !data.prediction.stale &&
      Number.isFinite(data.prediction.x_land) &&
      Number.isFinite(data.prediction.z_land);
    if (validPred) {
      const pred = data.prediction;
      const xLand = pred.x_land !== undefined ? pred.x_land : 0;
      const zLand = pred.z_land !== undefined ? pred.z_land : 0;
      const confR = pred.conf_radius_m;
      const hasVerdict = pred.verdict === 'OUT' || pred.verdict === 'IN';

      if (Number.isFinite(confR) && hasVerdict) {
        court3d.setLandingPrediction(xLand, zLand, confR, pred.verdict === 'OUT');
      } else {
        court3d.clearLandingPrediction?.();
      }

      if (dom.landX) dom.landX.textContent = (xLand >= 0 ? '+' : '') + xLand.toFixed(2) + ' m';
      if (dom.landZ) dom.landZ.textContent = (zLand >= 0 ? '+' : '') + zLand.toFixed(2) + ' m';
      if (dom.landConfRadius) dom.landConfRadius.textContent = Number.isFinite(confR)
        ? `± ${(confR * 100).toFixed(1)} cm` : '未评估';

      if (dom.verdictBanner) {
        const vText = hasVerdict ? pred.verdict : '异步预测';
        if (dom.verdictBanner.textContent !== vText) {
          dom.verdictBanner.textContent = vText;
          dom.verdictBanner.className = `verdict-badge ${hasVerdict ? vText.toLowerCase() : ''}`;

          if (hasVerdict) pushVerdictHistory(vText, xLand, zLand);
        }
      }
      if (predBasisFrame) predBasisFrame.textContent = Number.isFinite(pred.basis_frame) ? `依据帧: F${pred.basis_frame}` : '依据帧: —';
      if (predStatusText) predStatusText.textContent = `状态: ${predStatusLabels[pred.status] || '有效预测'}`;
      if (predEtaText) predEtaText.textContent = Number.isFinite(pred.remaining_ms) ? `预计触地: ${pred.remaining_ms.toFixed(1)} ms` : '预计触地: —';
    } else {
      court3d.clearLandingPrediction?.();
      if (dom.landX) dom.landX.textContent = '—';
      if (dom.landZ) dom.landZ.textContent = '—';
      if (dom.landConfRadius) dom.landConfRadius.textContent = '—';
      if (dom.verdictBanner) {
        dom.verdictBanner.textContent = '—';
        dom.verdictBanner.className = 'verdict-badge';
      }
      if (predBasisFrame) {
        predBasisFrame.textContent = Number.isFinite(asyncPred?.basis_frame) ? `依据帧: F${asyncPred.basis_frame}` : '依据帧: —';
      }
      if (predStatusText) {
        const st = asyncPred?.status || data.fit_status || 'IDLE';
        predStatusText.textContent = `状态: ${predStatusLabels[st] || st}`;
        predStatusText.title = asyncPred?.reason || data.fit_reason || '';
      }
      if (predEtaText) predEtaText.textContent = '预计触地: —';
    }

    if (data.counters && liveCountersText) {
      const c = data.counters;
      liveCountersText.textContent = `预览跳帧 ${c.preview_skipped_frames || 0} · 预测替换 ${c.prediction_tasks_replaced || 0} · 录制缺帧 ${c.recording_dropped_frames || 0}`;
    }
    // A ground-truth comparison is only meaningful when a real prediction exists.
    if (data.prediction?.bounced) calcGroundTruthError();

    // 4.4 刷新外参重投影状态
    if (data.pnp_status) {
      renderPnpStatus(data.pnp_status);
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
    if (verdictHistoryList.length === 0) {
      dom.verdictHistory.innerHTML = '<span class="history-label">尚无预测记录</span>';
      return;
    }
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
      // Built-in camera or archived trial test-input frames are rendered only with their paired JPEG response.
      if (msg.source === 'camera' || /^trial\d+_test_input$/.test(msg.source || '') ||
          (livePreview && ['telemetry', 'video_frame'].includes(msg.type))) return;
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
        hasLiveTelemetry = true;
        if (dom.connDot) dom.connDot.className = 'status-dot';
        if (dom.connText) dom.connText.textContent = '真实遥测已接收';
        handleTelemetry(msg);
      } else if (msg.type === 'video_frame') {
        hud2d.setVideoFrame(msg.bitmap);
      } else if (msg.type === 'pnp_result') {
        if (msg.success) renderPnpStatus({ ...msg, valid: true });
        showToast(
          msg.success
            ? `外参重估成功：均值 ${Number(msg.reproj_error_px).toFixed(2)} px`
            : `外参重估失败：${msg.error || '未知原因'}`,
          msg.success ? 'success' : 'error'
        );
      } else if (msg.type === 'operation_unavailable') {
        showToast(msg.message || '此操作当前不可用', 'warning');
      }
    },
    (status, extra) => {
      if (!dom.connDot || !dom.connText) return;
      if (status === 'connected') {
        dom.connDot.className = 'status-dot';
        dom.connText.textContent = hasLiveTelemetry ? '真实遥测已接收' : '服务已连接 · 等待真实数据';
        showToast('已连接数据服务；等待真实遥测', 'info');
      } else if (status === 'reconnecting') {
        dom.connDot.className = 'status-dot disconnected';
        const attempt = (typeof extra === 'object' && extra && extra.attempt) ? extra.attempt : 1;
        dom.connText.textContent = `断网重连中 (第 ${attempt} 次)...`;
      } else {
        hasLiveTelemetry = false;
        dom.connDot.className = isSimulationActive ? 'status-dot sim' : 'status-dot disconnected';
        dom.connText.textContent = isSimulationActive ? '手动仿真模式' : '服务未连接 · 等待真实数据';
      }
    }
  );
  // 尝试连接本地后端
  streamClient.connect();

  async function liveRequest(path, method = 'POST', body = undefined) {
    const opts = { method };
    if (body !== undefined) {
      opts.headers = { 'Content-Type': 'application/json' };
      opts.body = JSON.stringify(body);
    }
    const response = await fetch(path, opts);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `请求失败 (${response.status})`);
    return data;
  }

  const activeReviewStates = new Set(['RECORDING', 'SAVING', 'PENDING_REVIEW', 'TRACKNET_REVIEWING', 'RECONSTRUCTING_3D']);

  function stopReviewPolling() {
    if (reviewPollTimer) {
      clearTimeout(reviewPollTimer);
      reviewPollTimer = null;
    }
  }

  function renderClipState(clip) {
    if (!clip || !reviewStateBadge) return;
    activeReviewClipId = clip.clip_id;
    const st = clip.state || 'UNREVIEWED';
    const label = clip.state_label || st;
    reviewStateBadge.closest('.review-status-bar').dataset.state = st;
    reviewStateBadge.textContent = label;
    reviewStateBadge.className = 'review-badge ' + (
      st === 'READY' ? 'ready'
        : st === 'FAILED' ? 'failed'
        : st === 'UNREVIEWED' ? 'unreviewed'
        : activeReviewStates.has(st) ? 'running' : ''
    );
    if (reviewClipIdEl) {
      reviewClipIdEl.textContent = clip.clip_id;
      reviewClipIdEl.hidden = false;
    }
    const pct = Math.round(Math.max(0, Math.min(1, Number(clip.progress || 0))) * 100);
    if (reviewProgressBar) reviewProgressBar.style.width = `${st === 'READY' ? 100 : pct}%`;
    if (reviewProgressText) {
      const realTag = st === 'READY'
        ? (clip.is_real_tracknet === true ? ' · 真实 TrackNet' : (clip.is_real_tracknet === false ? ' · 测试替身' : ''))
        : '';
      const summaryText = `${clip.message || label}${pct > 0 && st !== 'READY' ? ` (${pct}%)` : ''}${realTag}`;
      reviewProgressText.textContent = summaryText;
      reviewProgressText.title = summaryText;
    }
    if (reviewErrorText) {
      if (st === 'FAILED' && clip.failure_reason) {
        reviewErrorText.hidden = false;
        reviewErrorText.textContent = `失败阶段: ${clip.failed_stage || 'UNKNOWN'} · 原因: ${clip.failure_reason}`;
      } else {
        reviewErrorText.hidden = true;
        reviewErrorText.textContent = '';
      }
    }
    if (reviewRetryBtn) {
      const canReview = st === 'UNREVIEWED' || st === 'FAILED' || st === 'READY';
      reviewRetryBtn.hidden = !canReview;
      if (canReview) {
        reviewRetryBtn.textContent = st === 'UNREVIEWED' ? '启动复核'
          : (st === 'FAILED' ? '重试复核' : '重新复核');
        reviewRetryBtn.dataset.state = st;
      }
      reviewRetryBtn.disabled = retryInFlight;
    }
    if (reviewReplayLink) {
      const hasUrl = Boolean(clip.replay_url) && !['RECORDING', 'SAVING'].includes(st);
      reviewReplayLink.hidden = !hasUrl;
      if (hasUrl) {
        reviewReplayLink.href = clip.replay_url;
        reviewReplayLink.textContent = st === 'READY' ? '打开回放'
          : (st === 'FAILED' || st === 'UNREVIEWED' ? '打开原始录制（未复核）' : '查看原始录制');
      }
    }
  }

  function renderClipsList(clips) {
    if (!reviewClipsList) return;
    if (!Array.isArray(clips) || clips.length === 0) {
      reviewClipsList.hidden = true;
      reviewClipsList.innerHTML = '';
      if (reviewClipsCount) {
        reviewClipsCount.hidden = true;
        reviewClipsCount.textContent = '0';
      }
      return;
    }
    if (reviewClipsCount) {
      reviewClipsCount.hidden = false;
      reviewClipsCount.textContent = String(clips.length);
    }
    reviewClipsList.hidden = false;
    reviewClipsList.innerHTML = '';
    for (const clip of clips.slice(0, 6)) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'review-clip-chip' + (clip.clip_id === activeReviewClipId ? ' active' : '');
      btn.textContent = `${clip.clip_id.replace(/^session_/, '')} · ${clip.state_label || clip.state}`;
      btn.addEventListener('click', () => {
        renderClipState(clip);
        renderClipsList(clips);
        if (activeReviewStates.has(clip.state)) scheduleReviewPoll(clip.clip_id);
      });
      reviewClipsList.appendChild(btn);
    }
  }

  function scheduleReviewPoll(clipId) {
    stopReviewPolling();
    if (!clipId) return;
    reviewPollTimer = setTimeout(async () => {
      try {
        const clip = await liveRequest(`/api/clips/${encodeURIComponent(clipId)}`, 'GET');
        renderClipState(clip);
        const listData = await liveRequest('/api/clips', 'GET').catch(() => null);
        if (listData?.clips) renderClipsList(listData.clips);
        if (activeReviewStates.has(clip.state)) {
          scheduleReviewPoll(clipId);
        } else {
          stopReviewPolling();
          if (clip.state === 'READY') {
            showToast(`片段 ${clip.clip_id} 复核完成，可打开回放`, 'success');
          } else if (clip.state === 'FAILED') {
            showToast(`片段 ${clip.clip_id} 复核失败：${clip.failure_reason || '未知原因'}`, 'error');
          }
        }
      } catch {
        reviewPollTimer = setTimeout(() => scheduleReviewPoll(clipId), 1500);
      }
    }, 600);
  }

  async function refreshClips(autoSelectLatest = false) {
    try {
      const data = await liveRequest('/api/clips', 'GET');
      const clips = data?.clips || [];
      if (clips.length === 0) return;
      if (autoSelectLatest || !activeReviewClipId) {
        renderClipState(clips[0]);
      } else {
        const matched = clips.find((c) => c.clip_id === activeReviewClipId) || clips[0];
        renderClipState(matched);
      }
      renderClipsList(clips);
      updateReplayMenu(clips);
      const current = clips.find((c) => c.clip_id === activeReviewClipId) || clips[0];
      if (current && activeReviewStates.has(current.state)) {
        scheduleReviewPoll(current.clip_id);
      }
    } catch {
      // Static mode without backend API.
    }
  }

  function updateRecordingControls(state) {
    liveRecord.dataset.recording = String(state.recording);
    liveRecord.textContent = state.recording ? '停止本次录制' : '开始本次录制';
    if (livePauseReview) {
      livePauseReview.disabled = !state.recording || pauseReviewInFlight || !livePreview;
    }
    liveReplay.hidden = !state.replay_url;
    if (state.replay_url) liveReplay.href = state.replay_url;
    if (state.review) renderClipState(state.review);
    if (state.pnp_status) renderPnpStatus(state.pnp_status);
  }

  function renderPnpStatus(pnp) {
    if (!pnp) return;
    const err = Number(pnp.reproj_error_px);
    const hasErr = Number.isFinite(err);
    const isValid = Boolean(pnp.valid) && (!hasErr || err <= 2.0);
    if (dom.badgePnp) {
      dom.badgePnp.textContent = hasErr ? `3D ${isValid ? 'VALID' : 'WARN'} (${err.toFixed(2)}px)` : (isValid ? '3D VALID' : '待标定');
      dom.badgePnp.className = `badge-tag ${isValid ? 'valid' : 'warn'}`;
      if (pnp.session_id) dom.badgePnp.title = `外参会话 ${pnp.session_id}`;
    }
    if (dom.pnpStatusTxt) {
      const idsText = Array.isArray(pnp.detected_marker_ids) && pnp.detected_marker_ids.length
        ? ` · ID ${pnp.detected_marker_ids.join(',')}`
        : '';
      dom.pnpStatusTxt.textContent = hasErr
        ? `${isValid ? '已收敛' : '偏大'} ${err.toFixed(2)}px${idsText}`
        : (pnp.session_id || '待标定');
      dom.pnpStatusTxt.className = isValid ? 'pnp-status-ok' : '';
    }
  }

  function releasePreview() {
    livePreview?.abort();
    livePreview = null;
    hud2d.setVideoFrame(null);
    previewBitmap?.close();
    previewBitmap = null;
    handleTelemetry({});
    court3d.clearTrajectory();
    if (dom.connText) dom.connText.textContent = '等待真实数据';
  }

  function showStopped(state) {
    releasePreview();
    liveStart.disabled = false;
    liveStop.disabled = true;
    liveRecord.disabled = true;
    if (livePauseReview) livePauseReview.disabled = true;
    if (liveSourceSelect) liveSourceSelect.disabled = false;
    if (state) updateRecordingControls(state);
    liveState.textContent = state?.error ? `采集停止：${state.error}` : '相机已停止';
    setLivePhase(state?.error ? 'error' : 'idle');
  }

  function attachCamera(state) {
    releasePreview();
    isSimulationActive = false;
    simulator.stop();
    dom.btnSimToggle?.classList.remove('btn-sim');
    if (currentMode !== 'A') switchMode('A');
    liveStart.disabled = true;
    liveStop.disabled = false;
    liveRecord.disabled = false;
    if (liveSourceSelect) {
      liveSourceSelect.disabled = true;
      if (/^trial\d+$/.test(state.source_mode || '')) liveSourceSelect.value = state.source_mode;
    }
    updateRecordingControls(state);
    const srcMatch = String(state.source_mode || '').match(/^trial(\d+)$/);
    const srcText = srcMatch ? `第 ${srcMatch[1]} 组测试输入` : '真实相机';
    liveState.textContent = state.recording ? `${srcText} · 正在录制` : `${srcText}运行中`;
    setLivePhase(state.recording ? 'recording' : 'running');
    livePreview = new AbortController();
    void previewCamera(state.session_id, livePreview);
  }

  async function previewCamera(sessionId, controller) {
    let after = -1;
    try {
      while (!controller.signal.aborted) {
        const started = performance.now();
        const response = await fetch(`/api/live/preview?session=${encodeURIComponent(sessionId)}&after=${after}`,
          { signal: controller.signal });
        if (response.status !== 204) {
          if (!response.ok) throw new Error((await response.json()).detail || `预览失败 (${response.status})`);
          const telemetry = JSON.parse(response.headers.get('X-Frame-Telemetry'));
          const bitmap = await createImageBitmap(await response.blob());
          if (controller.signal.aborted) { bitmap.close(); return; }
          previewBitmap?.close();
          previewBitmap = bitmap;
          hud2d.setVideoFrame(bitmap);
          handleTelemetry(telemetry);
          after = telemetry.frame;
          if (dom.connText) {
            const tm = String(telemetry.source || '').match(/^trial(\d+)_test_input$/);
            dom.connText.textContent = `${tm ? `第 ${tm[1]} 组测试` : '相机'}预览 · F${after}`;
          }
        }
        await new Promise(resolve => setTimeout(resolve, Math.max(0, 33 - (performance.now() - started))));
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      const state = await liveRequest('/api/live/status', 'GET').catch(() => null);
      if (controller.signal.aborted) return;
      if (state && !state.running) showStopped(state);
      else {
        releasePreview();
        liveState.textContent = '预览中断 · 可停止相机后重启';
        setLivePhase('error');
      }
      showToast(error.message, 'error');
    }
  }

  liveStart?.addEventListener('click', async () => {
    liveStart.disabled = true;
    const selectedSource = liveSourceSelect?.value || 'camera';
    const selMatch = String(selectedSource).match(/^trial(\d+)$/);
    const selLabel = selMatch ? `第 ${selMatch[1]} 组测试输入` : '';
    if (liveState) liveState.textContent = selMatch ? `正在启动${selLabel}…` : '正在打开相机…';
    setLivePhase('loading');
    try {
      const state = await liveRequest('/api/live/start', 'POST', { source: selectedSource });
      attachCamera(state);
      if (dom.connText) dom.connText.textContent = '等待分析结果';
      showToast(
        selMatch
          ? `${selLabel}已启动（替代相机帧源，走同一实时/录制/复核链路）`
          : '真实相机已启动；分析结果到达后显示追踪',
        'success'
      );
    } catch (error) {
      liveStart.disabled = false;
      if (liveState) liveState.textContent = selMatch ? '测试输入启动失败' : '相机启动失败';
      setLivePhase('error');
      showToast(error.message, 'error');
    }
  });

  // Returning from replay or refreshing restores live camera status AND persisted clip review status.
  void liveRequest('/api/live/status', 'GET').then(state => {
    if (liveStart.disabled) return;
    if (state.running && state.session_id && state.frames > 0) attachCamera(state);
    else if (state.replay_url) updateRecordingControls(state);
    if (state.review) {
      renderClipState(state.review);
      if (activeReviewStates.has(state.review.state)) scheduleReviewPoll(state.review.clip_id);
    }
  }).catch(() => {});
  void refreshClips(false);

  liveStop?.addEventListener('click', async () => {
    liveStop.disabled = true;
    liveRecord.disabled = true;
    if (livePauseReview) livePauseReview.disabled = true;
    try {
      const state = await liveRequest('/api/live/stop');
      showStopped(state);
      showToast(state.error || '相机与采集线程已停止', state.error ? 'warning' : 'info');
    } catch (error) {
      liveStop.disabled = false;
      liveRecord.disabled = !livePreview;
      if (livePauseReview) livePauseReview.disabled = !livePreview || liveRecord.dataset.recording !== 'true';
      showToast(error.message, 'error');
    }
  });

  liveRecord?.addEventListener('click', async () => {
    const starting = liveRecord.dataset.recording !== 'true';
    liveRecord.disabled = true;
    if (livePauseReview) livePauseReview.disabled = true;
    try {
      const state = await liveRequest(starting ? '/api/live/record/start' : '/api/live/record/stop');
      if (!state.running) { showStopped(state); return; }
      updateRecordingControls(state);
      const recMatch = String(state.source_mode || '').match(/^trial(\d+)$/);
      const srcText = recMatch ? `第 ${recMatch[1]} 组测试输入` : '相机运行';
      if (liveState) liveState.textContent = starting ? `${srcText} · 正在录制` : '录制停止 · 数据已保存（未复核）';
      setLivePhase(starting ? 'recording' : 'running');
      showToast(starting ? '本次视频、无标记帧和遥测开始保存' : '录制已停止（未复核），可继续预览或打开原始录制', 'success');
      void refreshClips(starting);
    } catch (error) {
      showToast(error.message, 'error');
    } finally {
      liveRecord.disabled = !livePreview || liveStop.disabled;
      if (livePauseReview) livePauseReview.disabled = !livePreview || liveStop.disabled || liveRecord.dataset.recording !== 'true';
    }
  });

  livePauseReview?.addEventListener('click', async () => {
    if (pauseReviewInFlight) return;
    pauseReviewInFlight = true;
    livePauseReview.disabled = true;
    liveRecord.disabled = true;
    try {
      const res = await liveRequest('/api/live/record/pause-review', 'POST');
      if (res.live_status) {
        updateRecordingControls(res.live_status);
        const prMatch = String(res.live_status.source_mode || '').match(/^trial(\d+)$/);
        const srcText = prMatch ? `第 ${prMatch[1]} 组测试输入` : '相机';
        if (liveState) liveState.textContent = res.live_status.running ? `${srcText}继续预览 · 复核已提交` : '复核已提交';
        setLivePhase(res.live_status.running ? 'running' : 'idle');
      }
      if (res.clip) {
        renderClipState(res.clip);
        scheduleReviewPoll(res.clip.clip_id);
      }
      void refreshClips(false);
      showToast(res.duplicate ? '本段已提交复核，未重复创建任务' : '已封存本段并启动 TrackNet 复核与三维重算', 'success');
    } catch (error) {
      showToast(error.message, 'error');
    } finally {
      pauseReviewInFlight = false;
      liveRecord.disabled = !livePreview || liveStop.disabled;
      livePauseReview.disabled = !livePreview || liveStop.disabled || liveRecord.dataset.recording !== 'true';
    }
  });

  reviewRetryBtn?.addEventListener('click', async () => {
    if (!activeReviewClipId || retryInFlight) return;
    const actionLabel = reviewRetryBtn.textContent || '复核';
    retryInFlight = true;
    reviewRetryBtn.disabled = true;
    try {
      const clip = await liveRequest(`/api/clips/${encodeURIComponent(activeReviewClipId)}/retry`, 'POST');
      renderClipState(clip);
      scheduleReviewPoll(clip.clip_id);
      void refreshClips(false);
      showToast(`已提交片段 ${clip.clip_id}（${actionLabel}）`, 'info');
    } catch (error) {
      reviewRetryBtn.disabled = false;
      showToast(error.message, 'error');
    } finally {
      retryInFlight = false;
    }
  });

  // 8.5 顶部「实拍回放」下拉菜单（动态同步最新第 22 / 23 组复核回放，保留旧基线）
  const replayMenuWrap = document.getElementById('replay-menu-wrap');
  const replayMenuBtn = document.getElementById('btn-replay-menu');
  const replayMenuPanel = document.getElementById('replay-menu-panel');

  function setReplayMenuOpen(open) {
    if (!replayMenuBtn || !replayMenuPanel) return;
    replayMenuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    replayMenuPanel.hidden = !open;
  }

  replayMenuBtn?.addEventListener('click', (event) => {
    event.stopPropagation();
    const isOpen = replayMenuBtn.getAttribute('aria-expanded') === 'true';
    setReplayMenuOpen(!isOpen);
  });
  document.addEventListener('click', (event) => {
    if (replayMenuWrap && !replayMenuWrap.contains(event.target)) {
      setReplayMenuOpen(false);
    }
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && replayMenuBtn?.getAttribute('aria-expanded') === 'true') {
      setReplayMenuOpen(false);
      if (replayMenuWrap?.contains(event.target)) replayMenuBtn.focus();
    }
  });

  function updateReplayMenu(clips) {
    if (!replayMenuPanel || !Array.isArray(clips)) return;
    const readyByTrial = new Map();
    for (const c of clips) {
      if (c.state !== 'READY' || !c.replay_url) continue;
      const m = String(c.source_mode || '').match(/^trial(\d+)_test_input$/);
      if (m && !readyByTrial.has(m[1])) {
        readyByTrial.set(m[1], c);
      }
    }
    const trialEntries = [...readyByTrial.entries()].sort((a, b) => Number(a[0]) - Number(b[0]));
    if (!trialEntries.length) return;
    replayMenuPanel.innerHTML = '';
    for (const [num, c] of trialEntries) {
      const a = document.createElement('a');
      a.className = 'replay-menu-item';
      a.href = c.replay_url;
      const title = document.createElement('span');
      title.className = 'replay-item-title';
      title.textContent = `第 ${num} 组复核回放`;
      const meta = document.createElement('span');
      meta.className = 'replay-item-meta';
      const fr = c.summary?.tracknet?.frame_range;
      const rangeText = Array.isArray(fr) && fr.length === 2 ? `F${fr[0]}–F${fr[1]}` : '';
      const valid3d = c.summary?.offline_3d?.valid_3d_frames;
      const ptsText = Number.isFinite(valid3d) ? ` · ${valid3d} 帧三维` : '';
      meta.textContent = `${rangeText}${ptsText}${c.review_verified ? ' · 已复核' : ''}`.replace(/^ · /, '');
      a.append(title, meta);
      replayMenuPanel.append(a);
    }
    const divider = document.createElement('div');
    divider.className = 'replay-menu-divider';
    divider.setAttribute('role', 'separator');
    replayMenuPanel.append(divider);
    const baseline = document.createElement('a');
    baseline.className = 'replay-menu-item replay-menu-item-muted';
    baseline.href = 'shot_replay.html';
    const bTitle = document.createElement('span');
    bTitle.className = 'replay-item-title';
    bTitle.textContent = '第 23 组旧回放（基线）';
    const bMeta = document.createElement('span');
    bMeta.className = 'replay-item-meta';
    bMeta.textContent = '仅首次触地前 · F190–F261';
    baseline.append(bTitle, bMeta);
    replayMenuPanel.append(baseline);
  }

  // 9. 模式切换绑定 (模式 A 实时 vs 模式 B 鹰眼)
  dom.btnModeA?.addEventListener('click', () => switchMode('A'));
  // The frame-indexed real-footage replay is the only supported Hawk-Eye entry.
  dom.btnModeB?.addEventListener('click', () => { window.location.href = 'shot_replay.html'; });

  function switchMode(mode) {
    document.body.classList.toggle('live-minimal', mode === 'A');
    dom.btnModeA?.setAttribute('aria-pressed', String(mode === 'A'));
    if (mode === 'A') {
      currentMode = 'A';
      dom.btnModeA?.classList.add('active');
      dom.btnModeB?.classList.remove('active');
      dom.replayBar?.classList.remove('active');
      replayEngine.pause();
      court3d.clearTrajectory();
      hud2d.clearTrail();
      if (isSimulationActive) simulator.start();
      showToast(isSimulationActive ? '已切换至模式 A：手动仿真' : '已切换至模式 A：等待真实遥测', 'info');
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
    document.querySelector('.court-controls-bar .mini-btn[data-view="orbit"]')?.classList.add('active');
    court3d.setCameraPreset('orbit');
    showToast('已恢复坐标系默认斜视角度', 'info');
  });

  // 11. 现场快捷控制台操作
  // 11.1 一键重估外参 (快捷键 R)：从当前真实相机预览抓帧并执行 ArUco PnP 重估与热切换
  let pnpBusy = false;
  dom.btnRePnP?.addEventListener('click', async () => {
    if (pnpBusy || !dom.btnRePnP) return;
    pnpBusy = true;
    const origHtml = dom.btnRePnP.innerHTML;
    dom.btnRePnP.disabled = true;
    dom.btnRePnP.style.transform = 'scale(0.95)';
    setTimeout(() => { if (dom.btnRePnP) dom.btnRePnP.style.transform = 'none'; }, 150);
    dom.btnRePnP.innerHTML = '<span>正在重估外参…</span>';
    try {
      const response = await fetch('/api/live/re-estimate-extrinsic', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sample_count: 8 }),
      });
      const data = await response.json().catch(() => ({}));
      if (response.ok && data.success) {
        renderPnpStatus({ ...data, valid: true });
        const cw = Array.isArray(data.camera_center_m) ? ` · Yw=${Number(data.camera_center_m[1]).toFixed(2)}m` : '';
        const ids = Array.isArray(data.detected_marker_ids) ? ` · ID ${data.detected_marker_ids.join(',')}` : '';
        showToast(`外参重估成功：均值 ${Number(data.reproj_error_px).toFixed(2)} px${cw}${ids}`, 'success');
      } else {
        const msg = data.error || data.detail || `重估失败 (${response.status})`;
        showToast(msg, response.status === 409 ? 'warning' : 'error');
      }
    } catch (err) {
      showToast(`外参重估请求失败：${err.message}`, 'error');
    } finally {
      pnpBusy = false;
      if (dom.btnRePnP) {
        dom.btnRePnP.disabled = false;
        dom.btnRePnP.innerHTML = origHtml;
      }
    }
  });

  // 11.2 Retired placeholder recorder. Real capture uses #btn-live-record above.
  dom.btnToggleRecord?.addEventListener('click', () => {
    showToast('此旧录制按钮不连接相机；请使用实时视野上方的“开始本次录制”', 'warning');
  });

  // 11.3 触发抛球测试
  dom.btnTossBall?.addEventListener('click', () => {
    court3d.clearTrajectory();
    hud2d.clearTrail();
      if (isSimulationActive) {
        simulator.resetTrajectory();
        showToast('已重置手动仿真轨迹', 'info');
      } else {
        showToast('此按钮不能控制相机抛球；请使用真实采集端', 'warning');
      }
  });

  // 11.4 清除轨迹
  dom.btnClearTrail?.addEventListener('click', () => {
    court3d.clearTrajectory();
    hud2d.clearTrail();
    showToast('历史尾迹与 3D 轨迹显示已重置', 'info');
  });

  // 11.5 物理仿真开关
  dom.btnSimToggle?.addEventListener('click', () => {
    if (liveStart.disabled) {
      showToast('请先停止真实相机，再切换到仿真', 'warning');
      return;
    }
    isSimulationActive = !isSimulationActive;
    if (isSimulationActive) {
      simulator.start();
      dom.btnSimToggle.classList.add('btn-sim');
      if (dom.connDot) dom.connDot.className = 'status-dot sim';
      if (dom.connText) dom.connText.textContent = '手动仿真模式';
      showToast('已激活物理抛物线轨迹仿真', 'info');
    } else {
      simulator.stop();
      dom.btnSimToggle.classList.remove('btn-sim');
      if (dom.connDot) dom.connDot.className = 'status-dot disconnected';
      if (dom.connText) dom.connText.textContent = '服务未连接 · 等待真实数据';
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
    if (liveStart.disabled) {
      showToast('请先停止真实相机，再导入 CSV', 'warning');
      return;
    }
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
    // Esc 关闭所有模态弹窗
    if (e.key === 'Escape') {
      dom.csvModal?.classList.remove('open');
      dom.shortcutsModal?.classList.remove('open');
      return;
    }
    if (e.altKey || e.ctrlKey || e.metaKey || e.target.closest('input, textarea, select, [contenteditable]')) return;

    // ? 键呼出快捷键指南
    if (e.key === '?' || (e.shiftKey && e.code === 'Slash')) {
      e.preventDefault();
      dom.shortcutsModal?.classList.toggle('open');
      return;
    }

    // 模式切换 M
    if (e.key === 'm' || e.key === 'M') {
      e.preventDefault();
      if (currentMode === 'A') dom.btnModeB?.click();
      else switchMode('A');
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
    if (e.code === 'Space' && !e.target.closest('button, a')) {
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
