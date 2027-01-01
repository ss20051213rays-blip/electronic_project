// Real browser E2E verification for the Group 23 pause-and-review workflow.
// Run with Node >=22 against a live FastAPI server (EE318_Tennis_Trajectory/web_ui/start_web.py)
// and a headless Chromium DevTools port (http://127.0.0.1:9222).
import assert from 'node:assert/strict';
import { setTimeout as delay } from 'node:timers/promises';

const [devtools = 'http://127.0.0.1:9222', baseUrl = 'http://127.0.0.1:8000'] = process.argv.slice(2);
const indexUrl = new URL('/', baseUrl).href;
const target = await fetch(`${devtools}/json/new?${encodeURIComponent(indexUrl)}`, { method: 'PUT' }).then((r) => r.json());
const ws = new WebSocket(target.webSocketDebuggerUrl);
const pending = new Map();
const errors = [];
let seq = 0;

await new Promise((resolve, reject) => {
  ws.addEventListener('open', resolve, { once: true });
  ws.addEventListener('error', reject, { once: true });
});
ws.addEventListener('message', ({ data }) => {
  const message = JSON.parse(data);
  if (message.method === 'Runtime.exceptionThrown') errors.push(message.params.exceptionDetails);
  if (!message.id) return;
  pending.get(message.id)?.(message);
  pending.delete(message.id);
});

function send(method, params = {}) {
  return new Promise((resolve, reject) => {
    pending.set(++seq, ({ result, error }) => (error ? reject(new Error(error.message)) : resolve(result)));
    ws.send(JSON.stringify({ id: seq, method, params }));
  });
}

async function evaluate(expression) {
  const { result, exceptionDetails } = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description || exceptionDetails.text);
  return result.value;
}

async function until(expression, timeoutMs = 15000, stepMs = 100) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const val = await evaluate(expression);
    if (val) return val;
    await delay(stepMs);
  }
  throw new Error(`Timed out after ${timeoutMs}ms waiting for: ${expression}`);
}

try {
  await send('Runtime.enable');
  await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1360, height: 1000, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url: indexUrl });
  await until("document.querySelector('#live-source-select') && document.querySelector('#btn-live-start')");

  // 1. Select Group 23 test input and start live preview.
  await evaluate("document.querySelector('#live-source-select').value = 'trial23'");
  await evaluate("document.querySelector('#btn-live-start').click()");
  await until("document.querySelector('#conn-text').textContent.includes('F')", 15000);
  await until("document.querySelector('#btn-live-record') && !document.querySelector('#btn-live-record').disabled", 5000);

  // 2. Start recording and let frames accumulate across Group 23 flight window.
  await evaluate("document.querySelector('#btn-live-record').click()");
  await until("document.querySelector('#btn-live-record').dataset.recording === 'true'", 5000);
  await until("document.querySelector('#btn-live-pause-review') && !document.querySelector('#btn-live-pause-review').disabled", 5000);

  // Wait until at least F262 has been processed (with real-time cadence ~1.3s from F160->F262).
  let seenMono = false;
  let seenPred = false;
  const captureDeadline = Date.now() + 8000;
  while (Date.now() < captureDeadline) {
    const uv = await evaluate("document.querySelector('#hud-uv').textContent");
    const predBasis = await evaluate("document.querySelector('#pred-basis-frame').textContent");
    const conn = await evaluate("document.querySelector('#conn-text').textContent");
    if (/\(\d+,\s*\d+\)/.test(uv)) seenMono = true;
    if (/F\d+/.test(predBasis)) seenPred = true;
    const match = conn.match(/F(\d+)/);
    if (seenMono && match && Number(match[1]) >= 265) break;
    await delay(100);
  }
  assert.equal(seenMono, true, 'Expected live MonoBallTracker (u, v) coordinates during Group 23 recording');

  // 3. Click 「暂停录制并复核」 and verify camera stays running!
  await evaluate("document.querySelector('#btn-live-pause-review').click()");
  await until("document.querySelector('#review-clip-id').textContent.startsWith('session_')", 10000);
  const clipId = await evaluate("document.querySelector('#review-clip-id').textContent");
  const liveStatusAfterPause = await evaluate("fetch('/api/live/status').then(r => r.json())");
  assert.equal(liveStatusAfterPause.running, true, 'Pause-and-review must NOT stop the camera/source preview');
  assert.equal(liveStatusAfterPause.recording, false);
  console.log(`Clip sealed & enqueued: ${clipId} (seenMono=${seenMono}, seenPred=${seenPred})`);

  // 4. Reload page mid-review to verify persisted status recovery.
  await send('Page.reload', { ignoreCache: true });
  await until(`document.querySelector('#review-clip-id')?.textContent === ${JSON.stringify(clipId)}`, 10000);
  console.log('Page reload restored persisted clip review status.');

  // 5. Wait for real TrackNet ONNX review + offline 3D reconstruction to complete (READY).
  let finalClip = null;
  const reviewDeadline = Date.now() + 360000;
  while (Date.now() < reviewDeadline) {
    const resp = await fetch(`${baseUrl}/api/clips/${encodeURIComponent(clipId)}`);
    finalClip = await resp.json();
    if (finalClip.state === 'READY' || finalClip.state === 'FAILED') break;
    await delay(500);
  }
  assert.ok(finalClip, 'Did not retrieve final clip status');
  assert.equal(finalClip.state, 'READY', `Expected READY, got ${JSON.stringify(finalClip)}`);
  assert.equal(finalClip.is_real_tracknet, true, 'Expected REAL TrackNet gray ONNX execution');
  console.log(`REAL TrackNet review complete for ${clipId}: ${JSON.stringify(finalClip.summary)}`);

  // Stop the Group 23 source cleanly now that recording & review are done.
  await fetch(`${baseUrl}/api/live/stop`, { method: 'POST' }).catch(() => {});

  // 6. Open the replay page for this exact reviewed clip.
  const replayUrl = new URL(finalClip.replay_url, baseUrl).href;
  await send('Page.navigate', { url: replayUrl });
  await until("document.querySelector('#timeline') && !document.querySelector('#timeline').disabled", 15000);
  const bannerText = await evaluate("document.querySelector('#review-banner').textContent");
  assert.match(bannerText, /复核完成/, `Unexpected banner: ${bannerText}`);
  assert.equal(await evaluate("document.querySelector('#tracknet-toggle-wrap').hidden"), false);

  // Pick a flight frame with valid Mono + offline 3D, and a frame without valid 3D.
  const manifest = await fetch(new URL(`recordings/${clipId}/manifest.json`, baseUrl).href).then((r) => r.json());
  const valid3dFrame = manifest.frames.find((f) => f.observed_uv && f.offline_3d?.position_m);
  const invalid3dFrame = manifest.frames.find((f) => !f.offline_3d?.position_m);
  assert.ok(valid3dFrame, 'Expected at least one frame with Mono observation and valid offline 3D');
  assert.ok(invalid3dFrame, 'Expected at least one frame without valid offline 3D');

  const seekTo = async (frameNum) => {
    await evaluate(`{ const s = document.querySelector('#seek'); s.value = ${frameNum}; s.dispatchEvent(new Event('input')); }`);
    await until(`Number(document.querySelector('#replay-image').dataset.frame) === ${frameNum}`, 10000);
  };

  // Verify Mono marker visible by default and 3D point matches manifest.
  await seekTo(valid3dFrame.frame);
  const dbgValid = await evaluate('window.__shotReplayDebug');
  assert.equal(dbgValid.monoOverlay, true, 'Mono marker must stay visible by default');
  assert.equal(dbgValid.ball3dVisible, true);
  assert.ok(
    dbgValid.position3d.every((v, i) => Math.abs(v - valid3dFrame.offline_3d.position_m[i]) < 1e-6),
    '3D point must match current frame offline_3d.position_m'
  );

  // Toggle TrackNet overlay on and confirm Mono marker is NOT replaced.
  await evaluate("document.querySelector('#toggle-tracknet').click()");
  const dbgTn = await evaluate('window.__shotReplayDebug');
  assert.equal(dbgTn.monoOverlay, true, 'Toggling TrackNet must NOT hide or replace Mono marker');

  // Seek to a frame with NO valid 3D solution and confirm sphere is cleared.
  await seekTo(invalid3dFrame.frame);
  const dbgInvalid = await evaluate('window.__shotReplayDebug');
  assert.equal(dbgInvalid.ball3dVisible, false, '3D sphere must be cleared when frame has no valid 3D solution');
  assert.equal(await evaluate("document.querySelector('#position').textContent"), '—');

  // 7. Fast-scrub race check: delay an earlier frame image and confirm late response does NOT overwrite current frame!
  const earlyFrame = manifest.frames[Math.min(2, manifest.frames.length - 1)].frame;
  const lateFrame = valid3dFrame.frame;
  assert.notEqual(earlyFrame, lateFrame);
  await evaluate(`(() => {
    const earlyUrl = '/recordings/${clipId}/frames/${earlyFrame}.jpg';
    const origImgSrc = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'src');
    Object.defineProperty(HTMLImageElement.prototype, 'src', {
      configurable: true,
      get() { return origImgSrc.get.call(this); },
      set(val) {
        if (String(val).includes('${earlyFrame}.jpg')) {
          setTimeout(() => origImgSrc.set.call(this, val), 450);
        } else {
          origImgSrc.set.call(this, val);
        }
      }
    });
  })()`);
  await evaluate(`{ const s = document.querySelector('#seek'); s.value = ${earlyFrame}; s.dispatchEvent(new Event('input')); }`);
  await delay(50);
  await evaluate(`{ const s = document.querySelector('#seek'); s.value = ${lateFrame}; s.dispatchEvent(new Event('input')); }`);
  await until(`Number(document.querySelector('#replay-image').dataset.frame) === ${lateFrame}`, 10000);
  await delay(700); // Wait for delayed early frame to arrive.
  const dbgAfterRace = await evaluate('window.__shotReplayDebug');
  assert.equal(dbgAfterRace.frame, lateFrame, 'Late image response must NOT overwrite current frame');
  assert.equal(dbgAfterRace.ball3dVisible, true);

  assert.deepEqual(errors, [], `Unexpected browser runtime errors: ${JSON.stringify(errors)}`);
  console.log(`Browser pause-and-review E2E PASSED for ${clipId} (valid3d=F${valid3dFrame.frame}, invalid3d=F${invalid3dFrame.frame}, fast-scrub race safe).`);
} finally {
  ws.close();
  await fetch(`${devtools}/json/close/${target.id}`).catch(() => {});
}
