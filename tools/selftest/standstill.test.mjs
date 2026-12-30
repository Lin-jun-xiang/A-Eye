// 起步判定的行為測試：合成紋理影像 + 已知運動
import { installShims } from '../offline/harness.mjs';
installShims();
const { StandstillMonitor, WidthWatch } = await import('../../src/motion/standstill.js');
const { CONFIG } = await import('../../src/config.js');

let fails = 0;
const check = (label, cond, extra = '') => {
  console.log(`  ${cond ? '✅' : '✗ '} ${label}${extra ? '  ' + extra : ''}`);
  if (!cond) fails++;
};

const VW = 480, VH = 300;
// 平滑亂數紋理：無限大、可任意連續取樣
const tex = (seed) => {
  const T = new Float32Array(4096);
  let s = seed;
  for (let i = 0; i < 4096; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; T[i] = s / 0x7fffffff; }
  const at = (x, y) => T[((x & 63) << 6) | (y & 63)];
  return (x, y) => {
    const X = x / 7, Y = y / 7, x0 = Math.floor(X), y0 = Math.floor(Y), f = X - x0, g = Y - y0;
    const u = f * f * (3 - 2 * f), v = g * g * (3 - 2 * g);
    return 40 + 170 * ((at(x0, y0) * (1 - u) + at(x0 + 1, y0) * u) * (1 - v)
      + (at(x0, y0 + 1) * (1 - u) + at(x0 + 1, y0 + 1) * u) * v);
  };
};
const carT = tex(7), bgT = tex(99);
const CAR = { x: 170, y: 90, w: 140, h: 110 }, VP = { x: 240, y: 100 };

/** s：前車尺度；bs：背景尺度；dx/dy：相機晃動；lat：前車橫移；gain：亮度 */
function img({ s = 1, bs = 1, dx = 0, dy = 0, lat = 0, gain = 1, cover = null }) {
  const data = new Uint8ClampedArray(VW * VH * 4);
  const b = { x0: VP.x + (CAR.x - VP.x) * s + lat, y0: VP.y + (CAR.y - VP.y) * s };
  b.x1 = b.x0 + CAR.w * s; b.y1 = b.y0 + CAR.h * s;
  for (let y = 0, i = 0; y < VH; y++) for (let x = 0; x < VW; x++, i += 4) {
    const X = x - dx, Y = y - dy;
    let v;
    if (cover && x >= cover[0] && x < cover[1]) v = 30 + ((y >> 3) & 1) * 20;
    else if (X >= b.x0 && X < b.x1 && Y >= b.y0 && Y < b.y1) v = carT((X - b.x0) / s, (Y - b.y0) / s);
    else v = bgT(VP.x + (X - VP.x) / bs, VP.y + (Y - VP.y) / bs);
    data[i] = data[i + 1] = data[i + 2] = v * gain; data[i + 3] = 255;
  }
  return { width: VW, height: VH, data };
}

/** 跑一段；偵測器只在第一幀給一次框 —— 之後就算偵測器完全停擺也必須能運作 */
function run(motion, { sec = 6, ego = () => false, primed = () => false, detOnce = true } = {}) {
  const m = new StandstillMonitor(CONFIG);
  const fires = [];
  let armedAt = null;
  for (let i = 0; i < sec * 15; i++) {
    const t = i / 15, now = 1000 + t * 1000;
    const det = i === 0 || !detOnce ? { ...CAR } : null;
    const r = m.update({ source: img(motion(t)), vw: VW, vh: VH, now, det, detTs: now,
      egoMoving: ego(t), primed: primed(t) });
    if (m.state === 'armed' && armedAt === null) armedAt = t;
    if (r.fired) fires.push(t);
  }
  return { m, fires, armedAt };
}
const away = (t, t0, a = 1, z = 7) => (t < t0 ? 1 : z / (z + 0.5 * a * (t - t0) ** 2));

console.log('=== 起步必須抓到，而且偵測器只給過一次框 ===');
{
  const r = run((t) => ({ s: away(t, 3) }));
  check('停穩後進入監看', r.armedAt !== null && r.armedAt < 1.6, `${r.armedAt?.toFixed(2)}s`);
  check('起步觸發恰好一次', r.fires.length === 1, `n=${r.fires.length}`);
  check('延遲 < 1.2 秒（車距 7m、1 m/s²）', r.fires[0] >= 3 && r.fires[0] < 4.2, `${(r.fires[0] - 3).toFixed(2)}s`);
}
{
  const r = run((t) => ({ s: away(t, 3), bs: away(t, 3) }));
  check('整片車陣一起開走（背景同步縮小）仍要觸發', r.fires.length === 1, `n=${r.fires.length}`);
}
{
  const r = run((t) => ({ s: away(t, 3), dx: 9 * Math.sin(t * 5), dy: 6 * Math.sin(t * 7) }));
  check('手持晃動 ±9px 仍要觸發', r.fires.length === 1 && r.fires[0] >= 3, `n=${r.fires.length}`);
}
{
  const slow = run((t) => ({ s: away(t, 3) })).fires[0];
  const fast = run((t) => ({ s: away(t, 3) }), { primed: (t) => t > 2.5 }).fires[0];
  check('剎車燈剛熄 → 更快', fast < slow, `${(slow - 3).toFixed(2)}s → ${(fast - 3).toFixed(2)}s`);
}

console.log('=== 前車沒動就不能報 ===');
{
  const cases = {
    '完全靜止 10 秒': [() => ({}), 10],
    '手持晃動': [(t) => ({ dx: 9 * Math.sin(t * 5), dy: 6 * Math.sin(t * 7) }), 8],
    '手前後移動 ±1.5%': [(t) => ({ s: 1 + 0.015 * Math.sin(t * 3) }), 8],
    '亮度 ±40%': [(t) => ({ gain: 1 + 0.4 * Math.sin(t * 2) }), 8],
    '對焦呼吸（整張縮放 ±1.5%）': [(t) => ({ s: 1 + 0.015 * Math.sin(t * 2), bs: 1 + 0.015 * Math.sin(t * 2) }), 8],
    '機車擋住前車 1 秒': [(t) => ({ cover: t > 3 && t < 4 ? [150, 330] : null }), 8],
    '橫越的車（從沒停過）': [(t) => ({ lat: -60 + 25 * t, s: 1 - 0.02 * t }), 5],
    '自車往前蠕動': [(t) => ({ s: t < 3 ? 1 : 1 + 0.04 * (t - 3), bs: t < 3 ? 1 : 1 + 0.02 * (t - 3) }), 7],
  };
  for (const [k, [f, sec]] of Object.entries(cases)) {
    const r = run(f, { sec });
    check(k, r.fires.length === 0, `n=${r.fires.length} ${r.m.state}`);
  }
}
{
  const r = run((t) => ({ s: away(t, 3) }), { ego: () => true });
  check('自車行駛中 → 不報', r.fires.length === 0);
}

console.log('=== 遮擋後要能接回；再次停下、再次起步要再報 ===');
{
  const r = run((t) => ({ s: away(t, 5), cover: t > 3 && t < 4 ? [150, 330] : null }), { sec: 8 });
  check('遮擋結束後的起步仍抓得到', r.fires.length === 1 && r.fires[0] > 5, `${r.fires.map((x) => x.toFixed(2))}`);
}
{
  const s1 = away(3.6, 2.5);
  const r = run((t) => ({ s: t < 3.6 ? away(t, 2.5) : t < 8 ? s1 : s1 * away(t, 8) }), { sec: 10.5 });
  check('兩次起步 = 兩次通知', r.fires.length === 2, `${r.fires.map((x) => x.toFixed(2))}`);
}

console.log('=== 備援：只有偵測框寬度（1.2Hz）===');
{
  const go = (width, sec = 12) => {
    const w = new WidthWatch(CONFIG), out = [];
    for (let i = 1; i < sec * 1.2; i++) {
      const t = i / 1.2, W = width(t, i);
      if (w.update({ lastBox: { x: 640 - W / 2, y: 200, w: W, h: 200 * (i % 2 ? 1 : 1.6) }, lastBoxTs: t * 1000 }, 1280)) out.push(t);
    }
    return out;
  };
  const jit = (i) => 1 + 0.02 * [0, 1, -1, 0.5, -0.7][i % 5];
  const f = go((t, i) => 300 * jit(i) * away(t, 6));
  check('起步觸發一次', f.length === 1 && f[0] > 6, `${f.map((x) => x.toFixed(1))}`);
  check('靜止、寬度抖 ±2%、高度狂跳 60% → 不報', go((t, i) => 300 * jit(i), 60).length === 0);
  check('一直在遠離（從沒停過）→ 不報', go((t) => 500 / (1 + 0.15 * t)).length === 0);
  const w = new WidthWatch(CONFIG);
  let n = 0;
  for (let i = 1; i < 20; i++) n += w.update({ lastBox: { x: 0, y: 0, w: 1280 - (i > 10 ? 400 : 0), h: 300 }, lastBoxTs: i * 800 }, 1280);
  check('左右緣被畫面裁掉 → 不當量測', n === 0);
}

console.log(fails ? `❌ ${fails} 項未通過` : '✅ 全部通過');
if (fails) process.exitCode = 1;
