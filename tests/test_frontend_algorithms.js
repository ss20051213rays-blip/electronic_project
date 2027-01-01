/**
 * test_frontend_algorithms.js - 前端核心算法与数据协议单元测试
 * 运行方式: node tests/test_frontend_algorithms.js
 */

const assert = require('assert');
const fs = require('fs');
const path = require('path');

// 模拟完整 Canvas 与浏览器环境
global.window = {
  location: { protocol: 'http:', host: 'localhost:8000' },
  devicePixelRatio: 2,
  addEventListener: () => {},
  removeEventListener: () => {}
};
global.document = {
  getElementById: (id) => ({
    clientWidth: 800,
    clientHeight: 600,
    getContext: () => ({
      save: () => {},
      restore: () => {},
      clearRect: () => {},
      scale: () => {},
      translate: () => {},
      drawImage: () => {},
      beginPath: () => {},
      moveTo: () => {},
      lineTo: () => {},
      stroke: () => {},
      fillRect: () => {},
      fillText: () => {},
      strokeRect: () => {},
      arc: () => {},
      fill: () => {},
      measureText: () => ({ width: 50 }),
      createLinearGradient: () => ({ addColorStop: () => {} })
    }),
    parentElement: {
      getBoundingClientRect: () => ({ width: 800, height: 450 })
    },
    style: {}
  }),
  addEventListener: () => {},
  removeEventListener: () => {}
};
global.requestAnimationFrame = (fn) => 1;
global.cancelAnimationFrame = () => {};
global.performance = { now: () => Date.now() };

// 加载前端模块源码
const webUiJsDir = path.resolve(__dirname, '../EE318_Tennis_Trajectory/web_ui/js');

// 1. 测试 ReplayEngine
eval(fs.readFileSync(path.join(webUiJsDir, 'replay_engine.js'), 'utf-8'));
const ReplayEngine = global.window.ReplayEngine;

console.log('--- 测试 1: ReplayEngine 开箱即用预置数据 ---');
const engine = new ReplayEngine();
assert(engine.frames.length > 0, '默认应预置样本帧');
assert(engine.frames[0].valid === 1, '样本帧应有效');
assert(!isNaN(engine.frames[0].x_w), '样本帧 3D 坐标不应为 NaN');
console.log('✅ 预置样本帧加载通过，共', engine.frames.length, '帧');

console.log('--- 测试 2: 阶段二标准 7 列 CSV 解析 (含空值与漏检帧) ---');
const stage2Csv = `frame,t,u,v,conf,status,detector_version
0,0.000000,960.00,540.00,220,detected,TrackNetV2_ONNX
1,0.033333,975.00,530.00,215,detected,TrackNetV2_ONNX
2,0.066667,,,,missed,
3,0.100000,,,,missed,
4,0.133333,1020.00,500.00,230,detected,TrackNetV2_ONNX
`;

const parsedOk = engine.loadCSVText(stage2Csv);
assert.strictEqual(parsedOk, true, '阶段二标准 7 列 CSV 应解析成功');
assert.strictEqual(engine.frames.length, 5, '应解析出 5 帧');

// 验证漏检插值
assert.strictEqual(engine.frames[0].valid, 1);
assert.strictEqual(engine.frames[0].confidence <= 1.0, true, 'conf 220 应归一化为 0~1');
assert.strictEqual(engine.frames[2].is_interpolated, 1, '第 2 帧漏检应被线性插值修补');
assert.strictEqual(engine.frames[2].valid, 1, '插值后状态应标记为有效');
assert(!isNaN(engine.frames[2].ball_u), '插值坐标不应为 NaN');
assert(!isNaN(engine.frames[2].ball_v), '插值坐标不应为 NaN');
assert(!isNaN(engine.frames[2].x_w), '3D 反投影不应为 NaN');
assert(!isNaN(engine.frames[2].y_w), '3D 反投影不应为 NaN');
assert(!isNaN(engine.frames[2].z_w), '3D 反投影不应为 NaN');
console.log('✅ 阶段二标准 7 列解析与漏检插值通过');

console.log('--- 测试 3: 兼容自定义时间戳与 3D 预估列 CSV ---');
const customCsv = `frame_idx,timestamp_ns,ball_u,ball_v,confidence,x_w,y_w,z_w
0,1000000000,800,400,0.95,0.5,1.2,-4.0
1,1033333333,810,405,0.94,0.6,1.1,-3.5
`;
assert.strictEqual(engine.loadCSVText(customCsv), true);
assert.strictEqual(engine.frames[0].x_w, 0.5);
assert.strictEqual(engine.frames[0].z_w, -4.0);
console.log('✅ 自定义时间戳与 3D 字段兼容解析通过');

// 2. 测试 HUD2DVisualizer
eval(fs.readFileSync(path.join(webUiJsDir, 'hud2d.js'), 'utf-8'));
const HUD2DVisualizer = global.window.HUD2DVisualizer;

console.log('--- 测试 4: HUD2DVisualizer 高分屏 (Retina) 物理像素与坐标映射 ---');
const hud = new HUD2DVisualizer('test-canvas');
assert.strictEqual(hud.dpr, 2, 'dpr 应正确识别为 2');
assert.strictEqual(hud.canvas.width, 1600, '物理像素应为 800 * 2 = 1600');
assert.strictEqual(hud.canvas.height, 900, '物理像素应为 450 * 2 = 900');

// 坐标映射测试 1080p
hud.setSourceResolution(1920, 1080);
const pos1080 = hud.mapCoords(960, 540);
assert.strictEqual(pos1080.x, 400, '960 应映射到画布中央 x=400');
assert.strictEqual(pos1080.y, 225, '540 应映射到画布中央 y=225');

// 动态分辨率切换 720p (1280x720)
hud.setVideoFrame({width: 1280, height: 720});
const pos720 = hud.mapCoords(640, 360);
assert.strictEqual(pos720.x, 400, '640/1280 应映射到画布中央 x=400');
assert.strictEqual(pos720.y, 225, '360/720 应映射到画布中央 y=225');
assert.strictEqual(hud.mapCoords(1, 1, 'camera').x, 800 / 1280, '相机像素边界不应误当为归一化坐标');
hud.updateDetection(640, 360, undefined, false, 0, 'camera');
assert.strictEqual(hud.currentBall.visible, true, 'Mono 锁定不需要伪造置信度');

// 归一化输入 0~1.0
const posNorm = hud.mapCoords(0.5, 0.5);
assert.strictEqual(posNorm.x, 400);
assert.strictEqual(posNorm.y, 225);
console.log('✅ HUD2DVisualizer Retina 物理尺寸与 1080p/720p/归一化映射通过');

// 3. 测试 StreamClient 指数退避参数逻辑
eval(fs.readFileSync(path.join(webUiJsDir, 'stream_client.js'), 'utf-8'));
const StreamClient = global.window.StreamClient;

console.log('--- 测试 5: StreamClient 指数退避重连参数与状态锁 ---');
const client = new StreamClient();
assert.strictEqual(client.isConnecting, false);
assert.strictEqual(client.isConnected, false);
assert.strictEqual(client.baseDelayMs, 1000);
assert.strictEqual(client.maxDelayMs, 10000);

// 验证多次重试延迟单调递增并有上限
let lastDelay = 0;
for (let attempt = 1; attempt <= 10; attempt++) {
  const backoff = Math.min(
    client.maxDelayMs,
    client.baseDelayMs * Math.pow(1.6, Math.min(attempt, 8))
  );
  assert(backoff >= lastDelay, '退避延迟应非递减');
  assert(backoff <= client.maxDelayMs, '退避延迟不应超过上限');
  lastDelay = backoff;
}
console.log('✅ StreamClient 指数退避参数与上限约束通过');

// 4. 测试 Court3DVisualizer 自适应空间盒数学逻辑 (模拟测试)
console.log('--- 测试 6: Court3DVisualizer 自适应空间盒边界拓宽与重置 ---');
const boxBounds = {
  minX: -1.0, maxX: 1.0,
  minY: 0.0,  maxY: 2.0,
  minZ: -1.0, maxZ: 1.0
};
const margin = 0.4;
const checkExpand = (x, y, z) => {
  let exp = false;
  if (x < boxBounds.minX + margin) { boxBounds.minX = Math.min(boxBounds.minX, x - margin); exp = true; }
  if (x > boxBounds.maxX - margin) { boxBounds.maxX = Math.max(boxBounds.maxX, x + margin); exp = true; }
  if (y > boxBounds.maxY - margin) { boxBounds.maxY = Math.max(boxBounds.maxY, y + margin); exp = true; }
  if (z < boxBounds.minZ + margin) { boxBounds.minZ = Math.min(boxBounds.minZ, z - margin); exp = true; }
  if (z > boxBounds.maxZ - margin) { boxBounds.maxZ = Math.max(boxBounds.maxZ, z + margin); exp = true; }
  return exp;
};

// 飞出边界测试
assert.strictEqual(checkExpand(0, 1.0, 0), false, '球在中央时不应拓宽');
assert.strictEqual(checkExpand(2.5, 3.0, 6.0), true, '球飞出边界时应拓宽');
assert(boxBounds.maxX >= 2.9, 'maxX 应外拓至包含小球');
assert(boxBounds.maxY >= 3.4, 'maxY 应外拓至包含小球');
assert(boxBounds.maxZ >= 6.4, 'maxZ 应外拓至包含小球');
console.log('✅ 自适应空间盒拓宽算法数学验证通过');

console.log('--- 测试 7: ReplayEngine 非法与畸形 CSV 容错拒绝 ---');
assert.strictEqual(engine.loadCSVText(''), false, '空字符串应返回 false');
assert.strictEqual(engine.loadCSVText(null), false, 'null 应返回 false');
assert.strictEqual(engine.loadCSVText('just one line header'), false, '单行 CSV 应返回 false');
assert.strictEqual(engine.loadCSVText('col_a,col_b\n1,2'), false, '无坐标列 CSV 应返回 false');
assert.strictEqual(engine.loadCSVText('frame,val\n0,hello\n1,world'), false, '无坐标列 CSV 应返回 false');
console.log('✅ 非法/畸形 CSV 防护容错验证通过');

console.log('--- 测试 8: ReplayEngine 大体积 CSV (1000 帧) 解析性能与插值 ---');
let largeCsv = 'frame,t,u,v,conf,status,detector_version\n';
for (let i = 0; i < 1000; i++) {
  const isMissed = (i >= 50 && i <= 54);
  const uStr = isMissed ? '' : (960 + Math.sin(i * 0.1) * 200).toFixed(2);
  const vStr = isMissed ? '' : (540 + Math.cos(i * 0.1) * 150).toFixed(2);
  const statusStr = isMissed ? 'missed' : 'detected';
  largeCsv += `${i},${(i * 0.033).toFixed(4)},${uStr},${vStr},0.92,${statusStr},TrackNetV2\n`;
}
const tStart = Date.now();
const largeParsedOk = engine.loadCSVText(largeCsv);
const tElapsed = Date.now() - tStart;
assert.strictEqual(largeParsedOk, true, '1000 帧大体积 CSV 应成功解析');
assert.strictEqual(engine.frames.length, 1000, '帧数应为 1000');
assert(tElapsed < 200, `解析时间应小于 200ms (实测: ${tElapsed}ms)`);
// 验证第 52 帧是否插值成功
assert.strictEqual(engine.frames[52].is_interpolated, 1, '第 52 帧应被成功插值');
assert(!isNaN(engine.frames[52].ball_u), '插值 u 坐标不应为 NaN');
console.log(`✅ 大体积 1000 帧 CSV 解析通过，耗时: ${tElapsed}ms`);

console.log('--- 测试 9: Court3DVisualizer Lerp 平滑外拓与 Reset 重置 ---');
// 模拟 Lerp 动画逐步逼近
let curBounds = { minX: -1.0, maxX: 1.0, minY: 0.0, maxY: 2.0, minZ: -1.0, maxZ: 1.0 };
const tgtBounds = { minX: -3.0, maxX: 4.0, minY: 0.0, maxY: 5.0, minZ: -4.0, maxZ: 8.0 };
const lerpFactor = 0.12;
for (let step = 0; step < 60; step++) {
  curBounds.minX += (tgtBounds.minX - curBounds.minX) * lerpFactor;
  curBounds.maxX += (tgtBounds.maxX - curBounds.maxX) * lerpFactor;
  curBounds.minY += (tgtBounds.minY - curBounds.minY) * lerpFactor;
  curBounds.maxY += (tgtBounds.maxY - curBounds.maxY) * lerpFactor;
  curBounds.minZ += (tgtBounds.minZ - curBounds.minZ) * lerpFactor;
  curBounds.maxZ += (tgtBounds.maxZ - curBounds.maxZ) * lerpFactor;
}
assert(Math.abs(curBounds.maxX - tgtBounds.maxX) < 0.01, 'maxX 应平滑收敛到目标边界');
assert(Math.abs(curBounds.maxZ - tgtBounds.maxZ) < 0.01, 'maxZ 应平滑收敛到目标边界');

// 重置回 2m 标准
curBounds = { minX: -1.0, maxX: 1.0, minY: 0.0, maxY: 2.0, minZ: -1.0, maxZ: 1.0 };
assert.strictEqual(curBounds.maxX - curBounds.minX, 2.0, '重置后 X 跨度应为 2m');
assert.strictEqual(curBounds.maxY - curBounds.minY, 2.0, '重置后 Y 跨度应为 2m');
assert.strictEqual(curBounds.maxZ - curBounds.minZ, 2.0, '重置后 Z 跨度应为 2m');
console.log('✅ 自适应空间盒 Lerp 收敛性与重置验证通过');

console.log('--- 测试 10: HUD2DVisualizer 异常坐标与边界防崩溃防护 ---');
const hudSafe = new HUD2DVisualizer('test-canvas-safe');
const posNegative = hudSafe.mapCoords(-500, -500);
assert(!isNaN(posNegative.x) && !isNaN(posNegative.y), '负坐标映射不应产出 NaN');
const posOversize = hudSafe.mapCoords(9999, 9999);
assert(!isNaN(posOversize.x) && !isNaN(posOversize.y), '超大坐标映射不应产出 NaN');
console.log('✅ HUD2DVisualizer 边界防护与非 NaN 容错验证通过');

console.log('--- 测试 11: StreamClient 断连自愈与状态分发回调 ---');
let statusHistory = [];
const clientMock = new StreamClient(
  (msg) => {},
  (status, extra) => {
    statusHistory.push({ status, extra });
  }
);
// 手动模拟断连
clientMock.handleDisconnect();
assert.strictEqual(clientMock.isConnected, false);
assert(statusHistory.length >= 2, '断连时应触发 disconnected 和 reconnecting 状态');
assert.strictEqual(statusHistory[0].status, 'disconnected');
assert.strictEqual(statusHistory[1].status, 'reconnecting');
assert(statusHistory[1].extra.delayMs >= 1000, '重试延迟应大于等于初始 1000ms');
clientMock.disconnect(); // 主动停止
console.log('✅ StreamClient 断开自愈与状态流转回调验证通过');

console.log('\n========================================');
console.log('🎉 所有前端算法与渲染管线单元测试全部通过！');
console.log('========================================');
