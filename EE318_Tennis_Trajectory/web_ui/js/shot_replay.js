(() => {
  'use strict';
  const params = new URLSearchParams(window.location.search);
  const requestedManifest = params.get('manifest');
  const isSessionReplay = Boolean(requestedManifest && requestedManifest.startsWith('recordings/') &&
    !requestedManifest.split('/').includes('..'));
  const base = isSessionReplay ? requestedManifest.slice(0, requestedManifest.lastIndexOf('/') + 1) : 'replay_data/trial23/';
  const byId = (id) => document.getElementById(id);
  const canvas = byId('replay-image');
  const ctx = canvas.getContext('2d');
  const field = byId('timeline');
  const status = byId('load-status');
  const range = byId('seek');
  const play = byId('play');
  const speed = byId('speed');
  const reconstruct = byId('reconstruction');
  const toggleTracknet = byId('toggle-tracknet');
  const tracknetToggleWrap = byId('tracknet-toggle-wrap');
  const reviewBanner = byId('review-banner');
  const positionNote = byId('position-note');
  const readoutsGrid = byId('readouts-grid');
  const tracknetReadoutBox = byId('tracknet-readout-box');
  const tracknetSummary = byId('tracknet-summary');
  const tracknetReason = byId('tracknet-reason');
  const colors = { ball: '#9ae3ed', prediction: '#f1ca77', contact: '#baf0af', recon: '#e4b7f3', tracknet: '#ff8a4c', estimate: '#f5b041' };
  const comparisonLabels = {
    AGREE: '一致',
    LARGE_DEVIATION: '偏差较大',
    MONO_ONLY: '仅 Mono 检出',
    TRACKNET_ONLY: '仅 TrackNet 检出',
    BOTH_NONE: '双方都无有效检测',
    MISSING_FRAME: '录制缺帧',
  };
  const fitNotes = {
    INSUFFICIENT_OBSERVATIONS: '观测点不足', INSUFFICIENT_TIME_SPAN: '观测跨度不足',
    DEGENERATE_GEOMETRY: '拟合几何退化', INVALID_DEPTH: '深度无效',
    EXCESSIVE_RESIDUAL: '拟合残差过大', NO_GROUND_INTERSECTION: '没有地面交点',
    NUMERICAL_INSTABILITY: '拟合数值不稳定', PAST: '预测触地时刻已过',
    NO_LOCKED_UPDATE: '本帧无锁定观测', NO_LOCKED_OBSERVATION: '本帧无锁定观测',
    SCALE_AMBIGUOUS: '尺度不确定', IDLE: '待机', STALE: '预测已过期',
    BOUNCE_CONTACT_FRAME: '触地拐点帧', NO_ACCEPTED_OBSERVATION: '无已采纳观测',
    NO_VALID_SEGMENT: '未归入有效弹道段', BELOW_GROUND: '低于地面阈值', PAST_IMPACT: '触地时刻已过',
    OK_GROUND_ROLL: '地面滚动（Y=球半径）', WALL_BOUNCE_CONTACT: '墙面反弹接触点',
    BOUNCE_CONTACT: '触地接触点',
  };
  let data, world, currentImage = null, hasReviewLayer = false, hasOffline3D = false;
  let frameToIndex = new Map();
  let throwRounds = [];
  let isolateCurrentThrow = true;
  const images = new Map();
  let shown = 0, requested = 0, requestId = 0, playing = false, timer = 0, started, startCapture;

  function makeWorld(host, manifest) {
    const T = window.THREE;
    const scene = new T.Scene();
    scene.background = new T.Color(0x17171a);
    const renderer = new T.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    host.appendChild(renderer.domElement);
    const orbitPreset = { pos: [4.25, 3.4, 4.85], target: [0.7, 0.92, 1.2] };
    const camera = new T.PerspectiveCamera(43, 1, 0.025, 50);
    camera.position.set(...orbitPreset.pos);
    const controls = new T.OrbitControls(camera, renderer.domElement);
    controls.target.set(...orbitPreset.target);
    controls.minDistance = 0.5;
    controls.maxDistance = 12;
    controls.update();
    const render = () => renderer.render(scene, camera);
    controls.addEventListener('change', render);
    new ResizeObserver(() => {
      const width = Math.max(1, host.clientWidth), height = Math.max(1, host.clientHeight);
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      render();
    }).observe(host);

    // World-space right-angle coordinate frame (metres): X lateral, Y height, Z depth.
    const grid = new T.GridHelper(3, 12, 0x565659, 0x3a3a3c);
    grid.position.set(1.25, 0, 1.25);
    scene.add(grid);
    function isReasonableWorldPoint(p) {
      if (!Array.isArray(p) || p.length !== 3 || !p.every(Number.isFinite)) return false;
      return Math.abs(p[0]) <= 5.0 && p[1] >= -0.05 && p[1] <= 4.0 && p[2] >= -0.15 && p[2] <= 6.0;
    }
    function pointDist3(a, b) {
      return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    }
    function buildTrailData(entries, maxStepJumpM) {
      // Split polyline cleanly across frame gaps, non-bounce segment breaks, and non-physical jumps.
      const segVerts = [];
      const dotVerts = [];
      let prev = null;
      for (const cur of entries) {
        if (!cur || !isReasonableWorldPoint(cur.pos)) {
          prev = null;
          continue;
        }
        dotVerts.push(cur.pos[0], cur.pos[1], cur.pos[2]);
        if (prev) {
          const frameGap = cur.frame - prev.frame;
          const dist = pointDist3(prev.pos, cur.pos);
          const sameSeg = !prev.segId || !cur.segId || prev.segId === cur.segId;
          const bounceLinked = Boolean(cur.isBounce || prev.isBounce) && dist <= maxStepJumpM;
          if (frameGap > 0 && frameGap <= 5 && dist <= maxStepJumpM && (sameSeg || bounceLinked)) {
            segVerts.push(prev.pos[0], prev.pos[1], prev.pos[2], cur.pos[0], cur.pos[1], cur.pos[2]);
          }
        }
        prev = cur;
      }
      return { segVerts, dotVerts };
    }
    function line(color) {
      const object = new T.Line(new T.BufferGeometry(), new T.LineBasicMaterial({ color }));
      scene.add(object);
      return object;
    }
    function lineSegments(color) {
      const object = new T.LineSegments(new T.BufferGeometry(), new T.LineBasicMaterial({ color }));
      scene.add(object);
      return object;
    }
    function pointsCloud(color, size = 0.032) {
      const object = new T.Points(
        new T.BufferGeometry(),
        new T.PointsMaterial({ color, size, sizeAttenuation: true })
      );
      scene.add(object);
      return object;
    }
    function setLine(object, points) {
      object.geometry.dispose();
      object.geometry = new T.BufferGeometry().setFromPoints(points.map((p) => new T.Vector3(...p)));
      object.visible = points.length > 1;
    }
    function setBufferVerts(object, verts, minCount) {
      object.geometry.dispose();
      const geom = new T.BufferGeometry();
      if (verts.length >= minCount * 3) {
        geom.setAttribute('position', new T.Float32BufferAttribute(verts, 3));
        object.visible = true;
      } else {
        object.visible = false;
      }
      object.geometry = geom;
    }
    const axisLength = 2.5;
    const axes = [
      { key: 'X', color: 0xff746c, direction: new T.Vector3(1, 0, 0) },
      { key: 'Y', color: 0x8ddf9b, direction: new T.Vector3(0, 1, 0) },
      { key: 'Z', color: 0x79bbff, direction: new T.Vector3(0, 0, 1) },
    ];
    for (const axis of axes) {
      scene.add(new T.ArrowHelper(axis.direction, new T.Vector3(0, 0, 0), axisLength,
        axis.color, .16, .1));
    }
    function label(text, x, y, z, width = .18) {
      const texture = document.createElement('canvas');
      texture.width = 128; texture.height = 64;
      const brush = texture.getContext('2d');
      brush.font = 'bold 35px sans-serif'; brush.fillStyle = '#f0f2e9';
      brush.textAlign = 'center'; brush.fillText(text, 64, 44);
      const sprite = new T.Sprite(new T.SpriteMaterial({ map: new T.CanvasTexture(texture), depthTest: false }));
      sprite.position.set(x, y, z); sprite.scale.set(width, width / 2, 1);
      scene.add(sprite);
    }
    label('+X · m', axisLength + .18, .04, 0, .5);
    label('+Y · m', 0, axisLength + .18, 0, .5);
    label('+Z · m', 0, .04, axisLength + .18, .5);

    const ball = new T.Mesh(new T.SphereGeometry(.035, 20, 12), new T.MeshBasicMaterial({ color: colors.ball }));
    scene.add(ball);
    const coordinateTag = document.createElement('canvas');
    coordinateTag.width = 420; coordinateTag.height = 64;
    const coordinateBrush = coordinateTag.getContext('2d');
    coordinateBrush.font = 'bold 24px ui-monospace, sans-serif';
    coordinateBrush.textAlign = 'center';
    const coordinateSprite = new T.Sprite(new T.SpriteMaterial({ map: new T.CanvasTexture(coordinateTag),
      transparent: true, depthTest: false }));
    coordinateSprite.scale.set(1.32, .20, 1);
    coordinateSprite.visible = false;
    scene.add(coordinateSprite);
    const vertical = line(0x73b4bf);
    const trail = lineSegments(colors.ball);
    const trailDots = pointsCloud(colors.ball, 0.045);
    const hindsight = lineSegments(colors.recon);
    const reconEntries = (manifest.reconstruction.points || []).map((p) => ({
      frame: p.frame,
      pos: p.position_m,
      segId: p.segment_id || null,
      isBounce: Boolean(p.is_bounce),
    }));
    const reconBuilt = buildTrailData(reconEntries, 0.45);
    setBufferVerts(hindsight, reconBuilt.segVerts, 2);
    hindsight.visible = false;
    function groundMark(color, radius) {
      const marker = new T.Mesh(new T.RingGeometry(radius * .76, radius, 32),
        new T.MeshBasicMaterial({ color, side: T.DoubleSide, depthTest: false }));
      marker.rotation.x = -Math.PI / 2; marker.visible = false; scene.add(marker);
      return marker;
    }
    const forecast = groundMark(colors.prediction, .042), reference = groundMark(colors.contact, .057);
    function setMark(marker, point) {
      marker.visible = Boolean(point);
      if (point) marker.position.set(point[0], .008, point[1]);
    }
    const camPresets = {
      orbit: orbitPreset,
      top: { pos: [0.8, 5.2, 1.21], target: [0.8, 0.0, 1.2] },
      z: { pos: [0.8, 1.2, 5.2], target: [0.8, 0.6, 1.2] },
      x: { pos: [5.2, 1.2, 1.2], target: [0.8, 0.6, 1.2] },
      reset: orbitPreset,
    };
    return {
      update(framePoint, predictionPoint, trailEntries, showReference, maxStepJumpM = 0.30) {
        const point = framePoint;
        ball.visible = Boolean(point);
        coordinateSprite.visible = Boolean(point);
        if (point) {
          ball.position.set(...point);
          coordinateSprite.position.set(point[0], point[1] + .12, point[2]);
          coordinateBrush.clearRect(0, 0, coordinateTag.width, coordinateTag.height);
          coordinateBrush.fillStyle = '#eaf3eb';
          coordinateBrush.fillText(`X ${point[0].toFixed(2)}  Y ${point[1].toFixed(2)}  Z ${point[2].toFixed(2)} m`, 210, 42);
          coordinateSprite.material.map.needsUpdate = true;
        }
        setLine(vertical, point ? [[point[0], 0, point[2]], point] : []);
        const built = buildTrailData(trailEntries, maxStepJumpM);
        setBufferVerts(trail, built.segVerts, 2);
        setBufferVerts(trailDots, built.dotVerts, 1);
        setMark(forecast, predictionPoint);
        setMark(reference, showReference && manifest.reference ? manifest.reference.landing_xz_m : null);
        render();
      },
      setReconstruction(enabled) {
        hindsight.visible = enabled && reconBuilt.segVerts.length >= 6;
        render();
      },
      setCameraPreset(name) {
        const p = camPresets[name] || camPresets.orbit;
        camera.position.set(...p.pos);
        controls.target.set(...p.target);
        controls.update();
        render();
      },
    };
  }

  function loadImage(frame) {
    if (images.has(frame)) {
      const pending = images.get(frame);
      images.delete(frame);
      images.set(frame, pending);
    } else {
      const image = new Image();
      images.set(frame, new Promise((resolve, reject) => {
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error(`无法读取 F${frame} 画面`));
        image.src = `${base}frames/${frame}.jpg`;
      }).catch((error) => { images.delete(frame); throw error; }));
      if (images.size > 16) images.delete(images.keys().next().value);
    }
    return images.get(frame);
  }

  function drawMarker(u, v, color, kind, labelText = null) {
    ctx.save();
    ctx.lineWidth = 3;
    ctx.strokeStyle = color;
    ctx.beginPath();
    if (kind === 'cross') {
      ctx.moveTo(u - 9, v); ctx.lineTo(u + 9, v); ctx.moveTo(u, v - 9); ctx.lineTo(u, v + 9);
    } else if (kind === 'diamond') {
      const r = 13;
      ctx.moveTo(u, v - r); ctx.lineTo(u + r, v); ctx.lineTo(u, v + r); ctx.lineTo(u - r, v); ctx.closePath();
    } else if (kind === 'dashed') {
      ctx.setLineDash([5, 4]);
      ctx.arc(u, v, 12, 0, 2 * Math.PI);
    } else {
      ctx.arc(u, v, 12, 0, 2 * Math.PI);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    if (labelText) {
      ctx.font = 'bold 16px ui-monospace, SFMono-Regular, monospace';
      const w = ctx.measureText(labelText).width;
      const lx = Math.min(Math.max(4, u + 16), canvas.width - w - 12);
      const ly = Math.min(Math.max(22, v - 10), canvas.height - 8);
      ctx.fillStyle = 'rgba(12, 28, 29, 0.82)';
      ctx.fillRect(lx - 4, ly - 16, w + 8, 22);
      ctx.fillStyle = color;
      ctx.fillText(labelText, lx, ly);
    }
    ctx.restore();
  }

  function nearestIndexForFrame(targetFrame) {
    if (frameToIndex.has(targetFrame)) return frameToIndex.get(targetFrame);
    let best = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < data.frames.length; i++) {
      const d = Math.abs(data.frames[i].frame - targetFrame);
      if (d < bestDiff) { bestDiff = d; best = i; }
    }
    return best;
  }

  const cms = (values) => values.map((v) => (v * 100).toFixed(2)).join(' / ') + ' cm';
  function draw(index, image) {
    currentImage = image;
    const frame = data.frames[index];
    const contact = data.contact_frame >= 0 && frame.frame >= data.contact_frame;
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);

    // 1. Default overlay: live recorded Mono marker (never replaced by TrackNet).
    let monoDrawn = false;
    if (frame.observed_uv) {
      const label = hasReviewLayer ? `Mono (${Math.round(frame.observed_uv[0])}, ${Math.round(frame.observed_uv[1])})` : null;
      drawMarker(frame.observed_uv[0], frame.observed_uv[1], colors.ball, 'circle', label);
      monoDrawn = true;
    } else if (frame.mono_is_estimate && frame.estimate_uv) {
      drawMarker(
        frame.estimate_uv[0],
        frame.estimate_uv[1],
        colors.estimate,
        'dashed',
        `Mono 估计 (${Math.round(frame.estimate_uv[0])}, ${Math.round(frame.estimate_uv[1])})`
      );
      monoDrawn = true;
    }

    // 2. Toggleable TrackNet review marker in distinct orange color.
    let tnDrawn = false;
    const tn = frame.tracknet;
    if (toggleTracknet?.checked && tn?.uv) {
      drawMarker(
        tn.uv[0],
        tn.uv[1],
        colors.tracknet,
        'diamond',
        `TN (${Math.round(tn.uv[0])}, ${Math.round(tn.uv[1])}) c=${tn.conf ?? 0}`
      );
      tnDrawn = true;
    }

    if (frame.frame === data.contact_frame && data.reference?.pixel) {
      drawMarker(data.reference.pixel[0], data.reference.pixel[1], colors.contact, 'cross');
    }

    // 3. Drive right-side 3D XYZ coordinate system strictly by the SAME original frame index.
    const activePoint = hasOffline3D ? (frame.offline_3d?.position_m || null) : (frame.position_m || null);
    const activeSeg = hasOffline3D ? (frame.offline_3d?.segment_id || null) : null;
    const activePred = frame.prediction?.landing_xz_m || null;

    // Auto-isolate the active throw round in multi-throw clips so separate throws never pile into spaghetti.
    let activeRound = null;
    if (isolateCurrentThrow && throwRounds.length > 1) {
      activeRound = throwRounds.find((r) => frame.frame >= r.startFrame - 8 && frame.frame <= r.endFrame + 8) || null;
      if (!activeRound) {
        // When parked in an idle gap between throws, show the most recent throw up to current frame.
        const prior = throwRounds.filter((r) => r.endFrame < frame.frame);
        activeRound = prior.length ? prior[prior.length - 1] : null;
      }
    }
    const startLoopIdx = activeRound ? Math.max(0, activeRound.startIndex) : 0;
    const trailEntries = [];
    for (let i = startLoopIdx; i <= index; i++) {
      const row = data.frames[i];
      if (activeRound && row.frame > activeRound.endFrame) break;
      if (hasOffline3D) {
        if (row.offline_3d?.position_m) {
          trailEntries.push({
            frame: row.frame,
            pos: row.offline_3d.position_m,
            segId: row.offline_3d.segment_id || null,
            isBounce: Boolean(row.offline_3d.is_bounce),
          });
        }
      } else if (row.position_m) {
        trailEntries.push({
          frame: row.frame,
          pos: row.position_m,
          segId: null,
          isBounce: false,
        });
      }
    }
    const maxStepJumpM = hasOffline3D ? 0.45 : 0.22;
    world?.update(activePoint, activePred, trailEntries, contact, maxStepJumpM);

    byId('frame-number').textContent = `F${frame.frame}`;
    byId('capture-time').textContent = `${frame.capture_s.toFixed(5)} s`;
    byId('image-summary').textContent = frame.observed_uv
      ? `球心 (${frame.observed_uv.map((v) => v.toFixed(2)).join(', ')}) px · ${frame.state}`
      : (frame.mono_is_estimate && frame.estimate_uv
        ? `滑行估计 (${frame.estimate_uv.map((v) => v.toFixed(2)).join(', ')}) px · ${frame.state}`
        : `无锁定球心 · ${frame.state}`);
    byId('position').textContent = activePoint ? cms(activePoint) : '—';
    if (positionNote) {
      if (hasOffline3D) {
        positionNote.hidden = false;
        positionNote.textContent = activePoint
          ? (frame.offline_3d?.is_bounce
            ? '事后重建 · 触地接触点（跨弹跳连续衔接）'
            : `事后重建（${activeSeg || '离线'}）`)
          : (frame.offline_3d?.reason || fitNotes[frame.offline_3d?.status] || '无有效三维解');
      } else if (activePoint && (activePoint[2] < 0 || Math.abs(activePoint[0]) > 4.5)) {
        positionNote.hidden = false;
        positionNote.textContent = data.reconstruction?.points?.length
          ? '实时前缀拟合纵深不稳定；已断开异常跳线，可勾选“显示事后重建”'
          : '实时前缀拟合超出正常视野范围；已断开异常跳线，等待 TrackNet 复核';
      } else if (!hasOffline3D && isSessionReplay && activePoint) {
        positionNote.hidden = false;
        positionNote.textContent = '实时拟合预览（尚未完成 TrackNet 复核，已自动断开异常跳线）';
      } else {
        positionNote.hidden = true;
      }
    }
    byId('prediction').textContent = frame.prediction ? cms(frame.prediction.landing_xz_m) : '—';
    byId('reference').textContent = contact && data.reference ? cms(data.reference.landing_xz_m) : '—';
    byId('fit-status').textContent = frame.prediction
      ? `预计 ${frame.prediction.remaining_ms.toFixed(2)} ms 后触地 · ${frame.observation_count} 点${Number.isFinite(frame.prediction.basis_frame) ? ` · 依据 F${frame.prediction.basis_frame}` : ''}`
      : frame.fit_status ? `${fitNotes[frame.fit_status] ?? frame.fit_status} · ${frame.observation_count ?? 0} 点`
      : contact ? '首次触地后不再出预测' : (frame.fit_status === 'NOT_COMPUTED' ? '实时会话数据；未执行事后重建' : '尚未进入拟合区间');
    byId('fit-status').title = frame.fit_reason ?? '';

    if (hasReviewLayer && tracknetSummary && tracknetReason) {
      if (tn) {
        const cmpLabel = comparisonLabels[tn.comparison] || tn.comparison || '—';
        const tnCoord = tn.uv ? `(${tn.uv[0].toFixed(1)}, ${tn.uv[1].toFixed(1)}) px · c=${tn.conf ?? 0}` : `状态: ${tn.status || '无检出'}`;
        tracknetSummary.textContent = `${cmpLabel} · ${tnCoord}`;
        tracknetReason.textContent = `${tn.accepted_source ? `[${tn.accepted_source}] ` : ''}${tn.decision_reason || ''}`;
      } else {
        tracknetSummary.textContent = '未复核';
        tracknetReason.textContent = '当前片段无 TrackNet 复核结果';
      }
    }

    // Update full verified kinematics & landing analysis cards strictly from verified offline_3d (or explicit fallback).
    const off = hasOffline3D ? frame.offline_3d : null;
    const kinX = byId('kin-x'), kinY = byId('kin-y'), kinZ = byId('kin-z');
    const kinVt = byId('kin-vtotal'), kinVv = byId('kin-vvec'), kinSrc = byId('kin-source-tag');
    if (kinX && kinY && kinZ) {
      kinX.textContent = activePoint ? activePoint[0].toFixed(3) : '—';
      kinY.textContent = activePoint ? activePoint[1].toFixed(3) : '—';
      kinZ.textContent = activePoint ? activePoint[2].toFixed(3) : '—';
    }
    if (kinVt && kinVv) {
      const vel = off?.velocity_mps;
      if (Array.isArray(vel) && vel.length === 3 && vel.every(Number.isFinite)) {
        const speedVal = Math.hypot(vel[0], vel[1], vel[2]);
        kinVt.textContent = `${speedVal.toFixed(2)} (${(speedVal * 3.6).toFixed(1)} km/h)`;
        kinVv.textContent = `(${vel.map((v) => v.toFixed(2)).join(', ')})`;
      } else {
        kinVt.textContent = '—';
        kinVv.textContent = '—';
      }
    }
    if (kinSrc) {
      kinSrc.textContent = off?.position_m
        ? (off.is_bounce ? '触地锚点' : `${off.segment_id || '离线'} · ${Number.isFinite(off.reproj_rmse_px) ? `${off.reproj_rmse_px.toFixed(2)}px` : '已核算'}`)
        : (activePoint ? '基线离线解' : '无有效三维帧');
    }

    const landEl = byId('replay-landing-xz'), landMeta = byId('replay-landing-meta');
    const landXz = off?.landing_xz_m || frame.prediction?.landing_xz_m || null;
    if (landEl) {
      landEl.textContent = Array.isArray(landXz) && landXz.length === 2
        ? `${landXz[0].toFixed(3)} / ${landXz[1].toFixed(3)} m`
        : '—';
    }
    if (landMeta) {
      landMeta.textContent = off?.segment_id
        ? `${off.segment_id}${Number.isFinite(off.reproj_rmse_px) ? ` · ${off.reproj_rmse_px.toFixed(2)} px` : ''}`
        : (frame.prediction ? `预测剩余 ${frame.prediction.remaining_ms.toFixed(0)} ms` : '—');
    }
    document.querySelectorAll('#segments-table-body tr[data-seg]').forEach((tr) => {
      tr.classList.toggle('active-seg', Boolean(off?.segment_id && tr.dataset.seg === off.segment_id));
    });
    window.__replayActiveLandingXZ = landXz;

    canvas.dataset.frame = String(frame.frame);
    canvas.dataset.monoOverlay = monoDrawn ? '1' : '0';
    canvas.dataset.tracknetOverlay = tnDrawn ? '1' : '0';
    range.value = String(frame.frame);
    range.setAttribute('aria-valuetext', `F${frame.frame}，采集时间 ${frame.capture_s.toFixed(5)} 秒`);
    shown = index;
    window.__shotReplayDebug = {
      frame: frame.frame,
      index,
      hasReviewLayer,
      hasOffline3D,
      monoOverlay: monoDrawn,
      monoUv: frame.observed_uv || null,
      tracknetOverlay: tnDrawn,
      tracknetUv: tn?.uv || null,
      position3d: activePoint,
      ball3dVisible: Boolean(activePoint),
    };
  }

  function pause() {
    playing = false;
    clearTimeout(timer);
    play.textContent = '播放';
    requestId++;
    requested = shown;
  }

  async function display(index) {
    const id = ++requestId;
    requested = Math.min(Math.max(index, 0), data.frames.length - 1);
    const target = requested;
    try {
      const image = await loadImage(data.frames[target].frame);
      if (id !== requestId) return false;
      draw(target, image);
      for (const offset of [1, 2, 3, 4, -1]) {
        const neighbor = data.frames[target + offset];
        if (neighbor) loadImage(neighbor.frame).catch(() => {});
      }
      status.textContent = `${data.tracker} · ${data.frames.length} 帧 · 主机读帧时钟`;
      status.classList.remove('error');
      return true;
    } catch (error) {
      if (id !== requestId) return false;
      pause();
      range.value = String(data.frames[shown].frame);
      status.classList.add('error');
      status.textContent = `${error.message}。请重新生成回放数据。`;
      return false;
    }
  }

  function seek(index) {
    pause();
    return display(index);
  }

  function advance() {
    const next = shown + 1;
    if (!playing || next >= data.frames.length) { pause(); return; }
    const delay = (data.frames[next].capture_s - startCapture) * 1000 / Number(speed.value);
    timer = setTimeout(async () => {
      if (playing && await display(next)) advance();
    }, Math.max(0, started + delay - performance.now()));
  }

  async function togglePlay() {
    if (playing) { pause(); return; }
    if (shown === data.frames.length - 1 && !await display(0)) return;
    playing = true;
    play.textContent = '暂停';
    started = performance.now();
    startCapture = data.frames[shown].capture_s;
    advance();
  }

  async function init() {
    const manifestUrl = isSessionReplay ? requestedManifest : `${base}manifest.json`;
    const response = await fetch(manifestUrl);
    if (!response.ok) throw new Error(isSessionReplay ? '没有找到本次录制回放' : '没有找到第 23 组回放包');
    data = await response.json();
    // Allow strictly increasing original frame numbers (gaps allowed when recording dropped frames).
    if (data.schema_version !== 1 || data.frames.length < 1 || !data.frames.every((row, i, rows) =>
      Number.isFinite(row.capture_s) && (!i || (row.frame > rows[i - 1].frame && row.capture_s > rows[i - 1].capture_s)))) {
      throw new Error('回放数据的帧号或采集时间无效');
    }
    frameToIndex = new Map(data.frames.map((row, idx) => [row.frame, idx]));
    hasReviewLayer = Boolean(isSessionReplay && (data.review_status || data.frames.some((f) => 'tracknet' in f)));
    hasOffline3D = Boolean(isSessionReplay && data.frames.some((f) => 'offline_3d' in f));

    // Group consecutive valid 3D frames separated by <= 30 frames into separate throw rounds.
    throwRounds = [];
    let curRound = null;
    data.frames.forEach((row, idx) => {
      const hasPos = hasOffline3D ? Boolean(row.offline_3d?.position_m) : Boolean(row.position_m);
      if (!hasPos) return;
      if (!curRound || row.frame - curRound.endFrame > 30) {
        curRound = { id: throwRounds.length + 1, startFrame: row.frame, endFrame: row.frame, startIndex: idx, endIndex: idx, count: 1 };
        throwRounds.push(curRound);
      } else {
        curRound.endFrame = row.frame;
        curRound.endIndex = idx;
        curRound.count += 1;
      }
    });
    const isolateBtn = byId('btn-isolate-throw');
    if (isolateBtn && throwRounds.length > 1) {
      isolateBtn.hidden = false;
      isolateBtn.classList.toggle('active', isolateCurrentThrow);
      isolateBtn.setAttribute('aria-pressed', String(isolateCurrentThrow));
      isolateBtn.textContent = isolateCurrentThrow ? `仅当前球 (${throwRounds.length}球)` : '显示全部球';
      isolateBtn.addEventListener('click', () => {
        isolateCurrentThrow = !isolateCurrentThrow;
        isolateBtn.classList.toggle('active', isolateCurrentThrow);
        isolateBtn.setAttribute('aria-pressed', String(isolateCurrentThrow));
        isolateBtn.textContent = isolateCurrentThrow ? `仅当前球 (${throwRounds.length}球)` : '显示全部球';
        if (currentImage) draw(shown, currentImage);
      });
    }

    try {
      world = makeWorld(byId('replay-world'), data);
    } catch {
      byId('replay-world').textContent = '';
      const message = document.createElement('p');
      message.textContent = '浏览器未启用 WebGL。左侧画面和下方数值仍可用。';
      byId('replay-world').append(message);
      document.querySelector('.world-cam-bar').hidden = true;
      byId('view-hint').textContent = 'WebGL 不可用';
      reconstruct.disabled = true;
    }
    if (!data.reconstruction.points.length) reconstruct.disabled = true;
    [canvas.width, canvas.height] = data.frame_size;

    if (isSessionReplay) {
      const mTrial = String(data.source_meta?.source_mode || '').match(/^trial(\d+)_test_input$/);
      const replayTitle = mTrial ? `第 ${mTrial[1]} 组复核回放` : '录制复核回放';
      document.title = `${replayTitle} | EE318`;
      document.querySelector('h1').textContent = replayTitle;
      const srcLabel = data.source_meta?.source_label ? `${data.source_meta.source_label} · ` : '';
      byId('capture-meta').textContent = `${srcLabel}${data.session_id}`;
      byId('replay-note').textContent = hasOffline3D
        ? '左侧默认保留录制时 Mono 球心，TrackNet 复核可独立开关；右侧 XYZ 球点为事后重建（可使用后续帧），不改写录制时预测。Y 为离地高度。'
        : '按采集帧号配对，慢放使用主机读帧时钟。XYZ 球位和预测取自录制时的在线拟合；Y 为离地高度。';

      if (reviewBanner) {
        reviewBanner.hidden = false;
        const rs = data.review_status || 'UNREVIEWED';
        if (rs === 'READY' && data.review_verified) {
          reviewBanner.className = 'review-banner ready';
          const alg = data.engine_info?.algorithm_label || 'TrackNet Gray';
          const missNote = data.missing_frames?.length ? ` · 录制缺帧 ${data.missing_frames.length} 帧（已保留原帧号）` : '';
          reviewBanner.textContent = `复核完成（${alg} + 事后三维重建）${missNote}`;
        } else if (rs === 'READY' && !data.review_verified) {
          reviewBanner.className = 'review-banner unreviewed';
          const alg = data.engine_info?.algorithm_label || '测试替身';
          reviewBanner.textContent = `流程已完成，但使用非真实 TrackNet 引擎：${alg}`;
        } else if (rs === 'FAILED') {
          reviewBanner.className = 'review-banner failed';
          reviewBanner.textContent = `未复核（复核失败 · 阶段: ${data.failed_stage || '未知'} · 原因: ${data.failure_reason || '未知'}）— 当前仅显示原始录制`;
        } else if (['PENDING_REVIEW', 'TRACKNET_REVIEWING', 'RECONSTRUCTING_3D', 'SAVING'].includes(rs)) {
          reviewBanner.className = 'review-banner pending';
          reviewBanner.textContent = `复核进行中（${rs}）— 当前仅显示原始录制`;
        } else {
          reviewBanner.className = 'review-banner unreviewed';
          reviewBanner.textContent = '未复核（原始录制，未运行 TrackNet 复核与离线三维重算）';
        }
      }
      if (tracknetToggleWrap && data.frames.some((f) => f.tracknet)) {
        tracknetToggleWrap.hidden = false;
      }
      if (tracknetReadoutBox && readoutsGrid && hasReviewLayer) {
        tracknetReadoutBox.hidden = false;
        readoutsGrid.classList.add('with-review');
      }
    } else {
      byId('capture-meta').textContent = `机位 A · 开发试次 · ${data.session_id}`;
    }

    const first = data.frames[0].frame, last = data.frames.at(-1).frame;
    range.min = first; range.max = last;
    const anchors = [[data.start_frame, '开始'], [249, '提前预测'], [data.contact_frame, '首次触地']];
    for (const [frame, label] of anchors) {
      if (label === '提前预测' && isSessionReplay) continue;
      if (frame < first || frame > last || !frameToIndex.has(frame)) continue;
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'ui-control'; button.textContent = `${label} F${frame}`;
      button.addEventListener('click', () => seek(frameToIndex.get(frame)));
      byId('anchors').append(button);
    }
    const visibleRounds = throwRounds.filter((rr) => rr.count >= 5);
    if (visibleRounds.length > 1) {
      visibleRounds.forEach((r, idx) => {
        const button = document.createElement('button');
        button.type = 'button'; button.className = 'ui-control';
        button.textContent = `球${idx + 1} F${r.startFrame}`;
        button.addEventListener('click', () => seek(r.endIndex));
        byId('anchors').append(button);
      });
    }
    range.addEventListener('input', () => seek(nearestIndexForFrame(Number(range.value))));
    byId('prev-frame').addEventListener('click', () => seek(requested - 1));
    byId('next-frame').addEventListener('click', () => seek(requested + 1));
    reconstruct.addEventListener('change', () => world?.setReconstruction(reconstruct.checked));
    toggleTracknet?.addEventListener('change', () => { if (currentImage) draw(shown, currentImage); });
    play.addEventListener('click', togglePlay);
    speed.addEventListener('change', () => {
      if (playing) { pause(); togglePlay(); }
    });
    document.addEventListener('keydown', (event) => {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
          event.target.closest('button, input, select, a')) return;
      if (event.code === 'Space') { event.preventDefault(); togglePlay(); }
      if (event.code === 'ArrowLeft') { event.preventDefault(); seek(requested - 1); }
      if (event.code === 'ArrowRight') { event.preventDefault(); seek(requested + 1); }
    });
    const initialIdx = frameToIndex.has(data.start_frame) ? frameToIndex.get(data.start_frame) : 0;
    populateAnalysisSummary(data);
    bindWorldCameraButtons();
    bindGroundTruthCheck();
    if (!await display(initialIdx)) return;
    field.disabled = false;
  }

  function populateAnalysisSummary(manifest) {
    const srcBadge = byId('world-source-badge');
    if (srcBadge) {
      if (hasOffline3D && manifest.review_verified) {
        srcBadge.textContent = 'TrackNet + 多段重力核算';
        srcBadge.className = 'source-badge';
      } else if (hasOffline3D) {
        srcBadge.textContent = '离线重算（非真实 TrackNet）';
        srcBadge.className = 'source-badge baseline';
      } else {
        srcBadge.textContent = isSessionReplay ? '未复核（原始数据）' : '第 23 组旧基线';
        srcBadge.className = 'source-badge baseline';
      }
    }

    const rs = manifest.review_summary || {};
    const tnSum = rs.tracknet || {};
    const o3Sum = rs.offline_3d || {};
    const setTxt = (id, v) => { const el = byId(id); if (el) el.textContent = v; };
    setTxt('audit-badge', manifest.review_status === 'READY' ? (manifest.review_verified ? '已多次核算' : '测试替身') : (isSessionReplay ? (manifest.review_status || 'UNREVIEWED') : '基线'));
    setTxt('audit-engine', `引擎：${manifest.engine_info?.algorithm_label || (isSessionReplay ? '未运行 TrackNet 复核' : '离线开发基线回放')}`);
    setTxt('stat-total', tnSum.total_recorded_frames ?? manifest.frames.length);
    setTxt('stat-tn-det', tnSum.tracknet_detected ?? '—');
    setTxt('stat-agree', tnSum.AGREE ?? '—');
    setTxt('stat-mono', tnSum.MONO_ONLY ?? '—');
    setTxt('stat-tn-only', tnSum.TRACKNET_ONLY ?? '—');
    setTxt('stat-3d-valid', o3Sum.valid_3d_frames ?? manifest.frames.filter((f) => f.position_m).length);
    setTxt('stat-bounces', o3Sum.bounce_count ?? (manifest.contact_frame >= 0 ? 1 : 0));
    setTxt('stat-segs', o3Sum.segment_count ?? '—');

    const segs = Array.isArray(rs.segments) ? rs.segments : [];
    const segSection = byId('segments-section');
    const tbody = byId('segments-table-body');
    if (segSection && tbody && segs.length > 0) {
      segSection.hidden = false;
      tbody.innerHTML = '';
      for (const s of segs) {
        const tr = document.createElement('tr');
        tr.dataset.seg = s.segment_id;
        const landStr = Array.isArray(s.landing_xz_m) && s.landing_xz_m.length === 2
          ? `${(s.landing_xz_m[0] * 100).toFixed(1)} / ${(s.landing_xz_m[1] * 100).toFixed(1)}`
          : '—';
        const tag = s.is_ground_roll
          ? `${s.segment_id} · 地面滚动`
          : (s.split_in_reason === 'WALL_BOUNCE_CUSP'
            ? `${s.segment_id} · 墙面反弹`
            : (s.coupled ? `${s.segment_id} · 耦合锚定` : (s.bounce_anchored ? `${s.segment_id} · 触地锚定` : s.segment_id)));
        tr.innerHTML = `<td>${tag}</td><td>F${s.frame_start}–F${s.frame_end}</td><td>${s.observation_count}</td><td>${Number.isFinite(s.reproj_rmse_px) ? `${s.reproj_rmse_px.toFixed(2)}px` : '—'}</td><td>${landStr}</td>`;
        tbody.append(tr);
      }
    }
  }

  function bindWorldCameraButtons() {
    const btns = document.querySelectorAll('.world-cam-bar [data-cam]');
    btns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const name = btn.dataset.cam;
        const selected = name === 'reset' ? btns[0] : btn;
        btns.forEach((b) => {
          b.classList.toggle('active', b === selected);
          if (b.hasAttribute('aria-pressed')) b.setAttribute('aria-pressed', String(b === selected));
        });
        world?.setCameraPreset(name);
      });
    });
  }

  function bindGroundTruthCheck() {
    const tx = byId('replay-truth-x'), tz = byId('replay-truth-z');
    const calcBtn = byId('replay-calc-err'), badge = byId('replay-err-badge');
    if (!tx || !tz || !calcBtn || !badge) return;
    const calc = () => {
      const x = parseFloat(tx.value), z = parseFloat(tz.value);
      const pred = window.__replayActiveLandingXZ;
      if (!Number.isFinite(x) || !Number.isFinite(z)) {
        badge.textContent = '待输入真值';
        badge.className = '';
        return;
      }
      if (!Array.isArray(pred) || pred.length !== 2) {
        badge.textContent = '当前帧无落点解';
        badge.className = 'warn';
        return;
      }
      const errCm = Math.hypot(pred[0] - x, pred[1] - z) * 100;
      badge.textContent = `误差: ${errCm.toFixed(2)} cm`;
      badge.className = errCm <= 5 ? 'ok' : (errCm <= 15 ? 'warn' : 'bad');
    };
    calcBtn.addEventListener('click', calc);
    tx.addEventListener('change', calc);
    tz.addEventListener('change', calc);
  }

  function setupReplaySwitcher() {
    const switcher = byId('replay-switcher');
    if (!switcher) return;
    const currentUrl = isSessionReplay ? `/shot_replay.html?manifest=${requestedManifest}` : 'shot_replay.html';
    const syncSelected = () => {
      for (const opt of switcher.options) {
        if (opt.value === currentUrl || (isSessionReplay && opt.value.endsWith(`manifest=${requestedManifest}`))) {
          switcher.value = opt.value;
          return;
        }
      }
      if (isSessionReplay) {
        const extra = document.createElement('option');
        extra.value = currentUrl;
        extra.textContent = `当前回放（${requestedManifest.split('/')[1] || '自定义'}）`;
        switcher.prepend(extra);
        switcher.value = currentUrl;
      } else {
        switcher.value = 'shot_replay.html';
      }
    };
    syncSelected();
    switcher.addEventListener('change', () => {
      if (switcher.value && switcher.value !== currentUrl) {
        window.location.href = switcher.value;
      }
    });
    // Dynamically keep the switcher updated with latest READY trial22/trial23 clips from backend.
    fetch('/api/clips').then((r) => (r.ok ? r.json() : null)).then((payload) => {
      const clips = payload?.clips;
      if (!Array.isArray(clips) || !clips.length) return;
      const readyByTrial = new Map();
      for (const c of clips) {
        if (c.state !== 'READY' || !c.replay_url) continue;
        const m = String(c.source_mode || '').match(/^trial(\d+)_test_input$/);
        if (m && !readyByTrial.has(m[1])) readyByTrial.set(m[1], c);
      }
      const entries = [...readyByTrial.entries()].sort((a, b) => Number(a[0]) - Number(b[0]));
      if (!entries.length) return;
      switcher.innerHTML = '';
      for (const [num, c] of entries) {
        const opt = document.createElement('option');
        opt.value = c.replay_url;
        const fr = c.summary?.tracknet?.frame_range;
        const rText = Array.isArray(fr) && fr.length === 2 ? `（F${fr[0]}–F${fr[1]}）` : '';
        opt.textContent = `第 ${num} 组复核回放${rText}`;
        switcher.append(opt);
      }
      const baseOpt = document.createElement('option');
      baseOpt.value = 'shot_replay.html';
      baseOpt.textContent = '第 23 组旧回放（触地前基线）';
      switcher.append(baseOpt);
      syncSelected();
    }).catch(() => {});
  }

  function setupReviewTrigger() {
    if (!isSessionReplay) return;
    const btn = byId('btn-start-review');
    if (!btn) return;
    const parts = requestedManifest.split('/');
    const clipId = parts.length >= 3 && parts[0] === 'recordings' ? parts[1] : null;
    if (!clipId) return;

    const activeStates = new Set(['RECORDING', 'SAVING', 'PENDING_REVIEW', 'TRACKNET_REVIEWING', 'RECONSTRUCTING_3D']);
    let pollTimer = null;
    let inFlight = false;
    let wasPolling = false;

    const applyState = (clip) => {
      if (!clip) return;
      const st = clip.state || 'UNREVIEWED';
      const canReview = st === 'UNREVIEWED' || st === 'FAILED' || st === 'READY';
      btn.hidden = !canReview;
      btn.disabled = inFlight || activeStates.has(st);
      if (canReview) {
        btn.textContent = st === 'UNREVIEWED' ? '启动复核'
          : (st === 'FAILED' ? '重试复核' : '重新复核');
        btn.classList.toggle('ui-primary', st === 'UNREVIEWED' || st === 'FAILED');
      }
      if (reviewBanner && activeStates.has(st)) {
        const pct = Math.round(Math.max(0, Math.min(1, Number(clip.progress || 0))) * 100);
        reviewBanner.hidden = false;
        reviewBanner.className = 'review-banner pending';
        reviewBanner.textContent = `${clip.message || clip.state_label || st}${pct > 0 ? ` (${pct}%)` : ''}`;
      } else if (reviewBanner && st === 'FAILED' && clip.failure_reason) {
        reviewBanner.hidden = false;
        reviewBanner.className = 'review-banner failed';
        reviewBanner.textContent = `复核失败 · 阶段: ${clip.failed_stage || '未知'} · 原因: ${clip.failure_reason}`;
      }
    };

    const schedulePoll = () => {
      if (pollTimer) clearTimeout(pollTimer);
      wasPolling = true;
      pollTimer = setTimeout(async () => {
        try {
          const resp = await fetch(`/api/clips/${encodeURIComponent(clipId)}`);
          if (!resp.ok) {
            pollTimer = setTimeout(schedulePoll, 2000);
            return;
          }
          const clip = await resp.json();
          applyState(clip);
          if (activeStates.has(clip.state)) {
            schedulePoll();
          } else if (wasPolling && clip.state === 'READY') {
            window.location.reload();
          }
        } catch {
          pollTimer = setTimeout(schedulePoll, 2000);
        }
      }, 1000);
    };

    btn.addEventListener('click', async () => {
      if (inFlight) return;
      inFlight = true;
      btn.disabled = true;
      try {
        const resp = await fetch(`/api/clips/${encodeURIComponent(clipId)}/retry`, { method: 'POST' });
        const payload = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(payload.detail || `提交复核失败 (${resp.status})`);
        applyState(payload);
        schedulePoll();
      } catch (err) {
        btn.disabled = false;
        if (reviewBanner) {
          reviewBanner.hidden = false;
          reviewBanner.className = 'review-banner failed';
          reviewBanner.textContent = `启动复核失败：${err.message}`;
        }
      } finally {
        inFlight = false;
      }
    });

    fetch(`/api/clips/${encodeURIComponent(clipId)}`).then((r) => (r.ok ? r.json() : null)).then((clip) => {
      if (!clip) return;
      applyState(clip);
      if (activeStates.has(clip.state)) schedulePoll();
    }).catch(() => {});
  }

  setupReplaySwitcher();
  setupReviewTrigger();
  init().catch((error) => {
    status.textContent = `${error.message}。请启动项目 Web 服务，并按 Web 使用说明生成回放包。`;
    status.classList.add('error');
  });
})();
