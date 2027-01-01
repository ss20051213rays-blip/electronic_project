// Run with Node >=22 and a headless Chromium that exposes a DevTools port.
import assert from 'node:assert/strict';
import { setTimeout as delay } from 'node:timers/promises';

const [devtools = 'http://127.0.0.1:9222', page = 'http://127.0.0.1:8000/shot_replay.html'] = process.argv.slice(2);
const target = await fetch(`${devtools}/json/new?${encodeURIComponent(page)}`, { method: 'PUT' }).then((r) => r.json());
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
function send(method, params) {
  return new Promise((resolve, reject) => {
    pending.set(++seq, ({ result, error }) => error ? reject(new Error(error.message)) : resolve(result));
    ws.send(JSON.stringify({ id: seq, method, params }));
  });
}
async function evaluate(expression) {
  const { result, exceptionDetails } = await send('Runtime.evaluate', { expression, returnByValue: true });
  if (exceptionDetails) throw Error(exceptionDetails.exception?.description || exceptionDetails.text);
  return result.value;
}
async function until(expression) {
  for (let i = 0; i < 150; i++) {
    const current = await evaluate(expression);
    if (current) return current;
    await delay(40);
  }
  throw Error(`Timed out: ${expression}\n${await evaluate('document.body.innerText')}`);
}
const currentFrame = "Number(document.querySelector('#replay-image').dataset.frame)";
async function jump(frame) {
  await evaluate(`[...document.querySelectorAll('#anchors button')].find(b => b.textContent.endsWith('F${frame}')).click()`);
  await until(`${currentFrame} === ${frame}`);
}
const read = (id) => evaluate(`document.getElementById(${JSON.stringify(id)}).textContent`);
try {
  await send('Runtime.enable');
  await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 1000, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url: page });
  await until("document.querySelector('#timeline') && !document.querySelector('#timeline').disabled");
  assert.equal(await evaluate("Boolean(document.querySelector('#replay-world canvas'))"), true);
  assert.equal(await evaluate(currentFrame), 190);
  assert.match(await read('image-summary'), /LOCKED/);
  assert.equal(await read('position'), '—');
  assert.equal(await read('prediction'), '—');
  assert.equal(await read('reference'), '—');
  assert.match(await read('fit-status'), /观测点不足/);
  await jump(249);
  assert.equal(await read('position'), '61.71 / 46.69 / 171.65 cm');
  assert.equal(await read('prediction'), '87.00 / 172.28 cm');
  assert.match(await read('fit-status'), /105\.29 ms/);
  assert.equal(await read('reference'), '—');
  await evaluate("document.querySelector('#reconstruction').click()");
  assert.equal(await read('prediction'), '87.00 / 172.28 cm');
  await evaluate("document.querySelector('#next-frame').click()");
  await until(`${currentFrame} === 250`);
  await evaluate("document.querySelector('#prev-frame').click()");
  await until(`${currentFrame} === 249`);
  await jump(262);
  assert.equal(await read('prediction'), '—');
  assert.equal(await read('reference'), '85.63 / 180.92 cm');
  await evaluate("const s = document.querySelector('#seek'); s.value = 261; s.dispatchEvent(new Event('input'))");
  await until(`${currentFrame} === 261`);
  assert.equal(await read('reference'), '—');
  await jump(190);
  await evaluate("document.querySelector('#speed').value = '0.1'; document.querySelector('#play').click()");
  await until(`${currentFrame} > 190`);
  await evaluate("document.querySelector('#play').click()");
  const paused = await evaluate(currentFrame);
  await delay(250);
  assert.equal(await evaluate(currentFrame), paused);
  await jump(249);
  if (process.env.REPLAY_SCREENSHOT) {
    const { writeFile } = await import('node:fs/promises');
    const { data } = await send('Page.captureScreenshot', { format: 'png' });
    await writeFile(process.env.REPLAY_SCREENSHOT, Buffer.from(data, 'base64'));
  }
  await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await until("innerWidth === 390 && document.querySelector('#replay-world').getBoundingClientRect().width < 390");
  assert.equal(await evaluate('document.documentElement.scrollWidth <= innerWidth'), true);
  assert.equal(await evaluate(currentFrame), 249);
  assert.deepEqual(errors, []);
  console.log('Browser replay: WebGL, F190/F249/F262, stepping, seek, slow play/pause and separate reconstruction passed.');

  // Exercise the browser preview consumer with a controlled response sequence, not a camera.
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `
    const fetchOriginal = window.fetch.bind(window);
    window.nextPreviewFrame = 1;
    window.fetch = async (input, options) => {
      const url = new URL(input, location.href);
      if (url.pathname === '/api/live/start') {
        return Response.json({ session_id: 'browser_fixture', running: true, recording: false });
      }
      if (url.pathname === '/api/live/stop') return Response.json({ running: false, recording: false });
      if (url.pathname === '/api/live/preview') {
        const frame = window.nextPreviewFrame;
        if (Number(url.searchParams.get('after')) >= frame) return new Response(null, { status: 204 });
        const jpeg = await fetchOriginal('/replay_data/trial23/frames/249.jpg', options).then(r => r.blob());
        const telemetry = { source: 'camera', frame, track_state: 'LOCKED', ball_2d: { u: 640, v: 360 },
          ball_3d: frame === 1 ? { x: 0.617, y: 0.012, z: 1.716 } : null };
        return new Response(jpeg, { headers: { 'X-Frame-Telemetry': JSON.stringify(telemetry) } });
      }
      return fetchOriginal(input, options);
    };
    document.addEventListener('DOMContentLoaded', () => {
      const hud = HUD2DVisualizer.prototype, world = Court3DVisualizer.prototype;
      const update = hud.updateDetection, updateBall = world.updateBallPosition, clearBall = world.clearBallPosition;
      hud.updateDetection = function(...args) {
        window.previewPixel = [this.sourceResolution.width, this.sourceResolution.height, ...args.slice(0, 2)];
        return update.apply(this, args);
      };
      world.updateBallPosition = function(...args) {
        updateBall.apply(this, args);
        window.previewBall = this.ballMesh.position.toArray();
      };
      world.clearBallPosition = function() {
        clearBall.call(this);
        window.previewBall = null;
      };
    }, { once: true });
  ` });
  await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 1000, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url: new URL('index.html', page).href });
  await until("document.querySelector('#court-canvas-container canvas')");
  await evaluate("document.querySelector('#btn-live-start').click()");
  await until("document.querySelector('#xyz-live-readout').textContent.includes('0.617')");
  assert.deepEqual(await evaluate('window.previewPixel'), [1280, 720, 640, 360]);
  assert.deepEqual(await evaluate('window.previewBall'), [0.617, 0.012, 1.716]);
  assert.equal(await read('hud-conf'), '—');
  await evaluate('window.nextPreviewFrame = 2');
  await until("document.querySelector('#conn-text').textContent.includes('F2')");
  assert.equal(await evaluate('window.previewBall'), null);
  assert.equal(await read('xyz-live-readout'), 'X —　Y —　Z — m');
  await evaluate("document.querySelector('#btn-clear-trail').click(); document.querySelector('#btn-reset-3d-cam').click()");
  assert.equal(await read('badge-xyz'), 'XYZ · m');
  assert.equal(await evaluate("document.querySelector('.court-controls-bar .active').dataset.view"), 'orbit');
  await evaluate("document.querySelector('#btn-live-stop').click()");
  await until("document.querySelector('#live-state').textContent === '相机已停止'");
  assert.deepEqual(errors, []);
  console.log('Browser live UI (fixture): paired 720p preview, exact XYZ point, no-fit clearing, reset and stop passed.');
} finally {
  ws.close();
  await fetch(`${devtools}/json/close/${target.id}`).catch(() => {});
}
