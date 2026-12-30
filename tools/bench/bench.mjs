// 起步警示評測台
//
//   node tools/bench/bench.mjs <資料目錄> [--src <src 目錄>] [--only 子字串] [--jobs 7] [--still] [-v]
//
// 正例/負例由真實照片 + 已知運動合成（render.mjs），另加 KITTI 真實靜止片段當負例。
// 偵測器是 app 實際使用的 DETR，並模擬實機時序：推論要 LAT 毫秒、期間不收新幀、
// 結果晚 LAT 才到。偵測結果快取在 <資料目錄>/detcache，之後重跑只剩判定本身的時間。
import { spawn, spawnSync } from 'child_process';
import { createRequire } from 'module';
import { pathToFileURL, fileURLToPath } from 'url';
import fs from 'fs';
import path from 'path';
import { Scene, cabinLayer } from './render.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const A = process.argv.slice(2);
const opt = (k, d) => { const i = A.indexOf(k); return i < 0 ? d : A[i + 1]; };
const DATA = path.resolve(A[0]), SRC = path.resolve(opt('--src', path.join(HERE, '../../src')));
const ONLY = opt('--only', ''), CAB = opt('--group', ''), JOBS = +opt('--jobs', 7), STILL = A.includes('--still'), V = A.includes('-v');
const LAT = +opt('--lat', 800), FPS = +opt('--fps', 20), W0 = 960, H0 = 444, CW = 800, CH = 370, OX = 209;

const KINDS = {
  // ---- 正例：前車在 5 秒起步 ----
  depart:   { pos: 1, acc: 1.0 },
  slow:     { pos: 1, acc: 0.4, vmax: 2 },
  handheld: { pos: 1, acc: 1.0, handheld: 1 },
  night:    { pos: 1, acc: 1.0, night: 1 },
  all_go:   { pos: 1, acc: 1.0, others: 1, othersDepart: 5 },        // 綠燈，整片車陣一起走
  scooters: { pos: 1, acc: 1.0, scooters: [{ at: 2, dur: 2, dir: 1 }, { at: 4.6, dur: 1.6, dir: -1 }] },
  // ---- 負例：前車全程不動 ----
  n_hand:   { handheld: 1 },
  n_nighth: { handheld: 1, night: 1 },
  n_side:   { others: 1, othersDepart: 5 },                          // 旁車/更前面的車走了，前車沒動
  n_scoot:  { scooters: [{ at: 3, dur: 1.5, dir: 1 }, { at: 6, dur: 3, dir: -1 }, { at: 10, dur: 1.2, dir: 1 }] },
  n_expo:   { breathing: 1, exposure: 1, handheld: 1 },
  n_ego:    { egoForward: { at: 6, acc: 0.5 } },                     // 自車往前蠕動
  // ---- 直式手持、鏡頭在車內：儀表板 + 方向盤 + A 柱 + 反光，大幅晃動 ----
  c_depart: { pos: 1, acc: 1.0, handheld: 1, cabin: 1 },
  c_slow:   { pos: 1, acc: 0.4, vmax: 2, handheld: 1, cabin: 1 },
  c_night:  { pos: 1, acc: 1.0, handheld: 1, cabin: 1, night: 1 },
  c_all_go: { pos: 1, acc: 1.0, handheld: 1, cabin: 1, others: 1, othersDepart: 5 },
  cn_still: { handheld: 1, cabin: 1, exposure: 1 },
  cn_night: { handheld: 1, cabin: 1, night: 1 },
  cn_side:  { handheld: 1, cabin: 1, others: 1, othersDepart: 5 },
};
const CABIN = [{ x: 232, y: 190, px: 80 }, { x: 205, y: 165, px: 75 }];
const REAL = [['training_0020', 804, 836], ['training_0006', 0, 180], ['training_0019', 618, 705],
  ['testing_0010', 0, 190], ['testing_0015', 375, 629], ['testing_0001', 0, 146], ['testing_0017', 0, 304]];

const stills = JSON.parse(fs.readFileSync(path.join(DATA, 'stills.json')));
const cases = [];
stills.forEach((s, i) => { for (const k in KINDS) cases.push({ id: `${k}/${s.seq}_${s.frame}`, still: i, kind: k }); });
REAL.forEach(([d, a, b]) => cases.push({ id: `real/${d}`, real: [d, a, b] }));
const todo = cases.filter((c) => c.id.includes(ONLY) && (!CAB || (CAB === 'cabin') === /^cn?_/.test(c.id)));

function decode(file, vf, w, h) {
  const r = spawnSync('ffmpeg', ['-v', 'error', '-i', file, '-vf', vf, '-pix_fmt', 'rgba', '-f', 'rawvideo', '-'], { maxBuffer: 1 << 30 });
  if (r.stdout.length !== w * h * 4) throw new Error(`${file}: ${r.stdout.length}`);
  return new Uint8ClampedArray(r.stdout);
}

async function runWorker(list) {
  const url = (p) => pathToFileURL(p).href;
  const { installShims, loadCv, DetrDetector } = await import(url(path.join(HERE, '../offline/harness.mjs')));
  installShims();
  const { CONFIG } = await import(url(path.join(SRC, 'config.js')));
  const { Pipeline } = await import(url(path.join(SRC, 'core/pipeline.js')));
  const legacy = fs.existsSync(path.join(SRC, 'motion/opticalFlow.js'));
  if (legacy) await loadCv(path.join(HERE, '../offline/opencv.js'));
  let det = null;
  const detect = async (img) => {
    if (!det) {
      const ort = createRequire(path.join(HERE, '../offline/x.js'))('onnxruntime-node');
      const create = ort.InferenceSession.create.bind(ort.InferenceSession);
      det = new DetrDetector(CONFIG, path.join(HERE, '../../models/detr-resnet-50-fp16.onnx'),
        { Tensor: ort.Tensor, InferenceSession: { create: (m) => create(m, { intraOpNumThreads: 2 }) } });
      await det.init();
    }
    return det.detect(img);
  };
  fs.mkdirSync(path.join(DATA, 'detcache'), { recursive: true });

  for (const id of list) {
    const c = cases.find((q) => q.id === id), K = c.kind ? KINDS[c.kind] : {};
    let frameAt, n, fps = FPS, depart = null;
    const W = K.cabin ? 540 : W0, H = K.cabin ? 960 : H0;
    if (c.real) {
      fps = 10; n = c.real[2] - c.real[1] + 1;
      // 一次解碼整段（逐幀開 ffmpeg 會慢 20 倍）
      const r = spawnSync('ffmpeg', ['-v', 'error', '-start_number', String(c.real[1]), '-i', path.join(DATA, c.real[0], '%06d.png'),
        '-frames:v', String(n), '-vf', `crop=${CW}:${CH}:${OX}:0,scale=${W}:${H}`, '-pix_fmt', 'rgba', '-f', 'rawvideo', '-'], { maxBuffer: 1 << 30 });
      const fb = W * H * 4;
      if (r.stdout.length !== fb * n) throw new Error(`Error ${id}: 解碼 ${r.stdout.length / fb}/${n} 幀`);
      frameAt = (i) => ({ width: W, height: H, data: new Uint8ClampedArray(r.stdout.buffer, r.stdout.byteOffset + i * fb, fb) });
    } else {
      const s = stills[c.still];
      const bx = (q) => ({ x: q.box[0] - OX, y: q.box[1], w: q.box[2] - q.box[0], h: q.box[3] - q.box[1] });
      const base = {
        w: CW, h: CH, vp: { x: 609.56 - OX, y: 172.85 },
        data: decode(path.join(DATA, `training_${s.seq}`, String(s.frame).padStart(6, '0') + '.png'), `crop=${CW}:${CH}:${OX}:0`, CW, CH),
        lead: { box: bx(s.lead), z: s.lead.z }, cars: s.cars.map((q) => ({ box: bx(q), z: q.z, lane: Math.round(q.x / 3) })),
      };
      depart = K.pos ? 5 + (c.still % 4) * 0.11 : null;
      const ci = c.still % CABIN.length;
      const cabin = K.cabin && cabinLayer({ w: 960, h: 720, data: decode(path.join(DATA, 'cabin', `${ci}.jpg`), 'scale=960:720', 960, 720) }, CABIN[ci], W, H);
      const sc = new Scene(base, { ...K, cabin, depart, seed: 1000 + c.still * 37 + c.kind.length * 7 }, W, H);
      n = Math.round((K.pos ? 9.5 : 13) * FPS);
      frameAt = (i) => sc.frame(i / FPS);
      c.scene = sc;
    }
    const snap = opt('--snap', '');
    if (snap) {                                       // 輸出影片供人眼檢查，不跑判定
      const o = path.join(snap, id.replace(/\W/g, '_') + '.mp4');
      const ff = spawn('ffmpeg', ['-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${W}x${H}`, '-r', String(fps), '-i', '-',
        '-c:v', 'libx264', '-threads', '2', '-crf', '21', '-pix_fmt', 'yuv420p', o], { stdio: ['pipe', 'ignore', 'inherit'] });
      for (let i = 0; i < n; i++) if (!ff.stdin.write(Buffer.from(frameAt(i).data))) await new Promise((q) => ff.stdin.once('drain', q));
      ff.stdin.end(); await new Promise((q) => ff.on('close', q));
      continue;
    }
    const cf = path.join(DATA, 'detcache', id.replace(/\W/g, '_') + `_${LAT}_${fps}.json`);
    const cache = fs.existsSync(cf) ? JSON.parse(fs.readFileSync(cf)) : {};
    const had = Object.keys(cache).length;
    const p = new Pipeline({ cfg: CONFIG, gps: null, imu: null });
    p.assumeStill = STILL;
    if (legacy) await p.initCv(async () => {});
    const ev = [];
    let fly = null, ms = 0;
    for (let i = 0; i < n; i++) {
      const img = frameAt(i), now = 1000 + i * 1000 / fps;
      if (fly && now >= fly.due) { p.onDetections(fly.boxes.map((b) => ({ ...b })), fly.ts); fly = null; }
      if (!fly) {
        if (!cache[i]) cache[i] = await detect(img);
        if (p.noteSubmit) p.noteSubmit(img, now, W, H);
        fly = { ts: now, due: now + LAT, boxes: cache[i] };
      }
      const t0 = performance.now();
      const { events, hud } = p.tick({ source: img, vw: W, vh: H, now });
      ms += performance.now() - t0;
      for (const e of events) if (!e.silent) ev.push({ t: i / fps, kind: e.kind });
      if (V && i % 4 === 0) {
        const m = p.monitor;
        console.error(`${(i / fps).toFixed(2)} ego=${hud.ego} tgt=${hud.target ? Math.round(hud.target.box.w) : '--'} ${m ? m.debugLine() : p.departure.debugLine()}${events.map((e) => ' ***' + e.kind).join('')}`);
      }
    }
    if (Object.keys(cache).length !== had) fs.writeFileSync(cf, JSON.stringify(cache));
    const dep = ev.filter((e) => e.kind === 'depart');
    const first = depart === null ? null : dep.find((e) => e.t >= depart);
    const r = {
      id, kind: c.kind || 'real', pos: depart !== null, sec: n / fps, msPerTick: ms / n,
      early: dep.filter((e) => depart === null || e.t < depart).length,
      repeat: depart === null ? 0 : Math.max(0, dep.filter((e) => e.t >= depart).length - 1),
      release: ev.filter((e) => e.kind === 'release').length,
      lat: first ? first.t - depart : null, moved: first ? c.scene.advance(first.t, depart, K.acc, K.vmax || 8) : null,
    };
    console.log('@' + JSON.stringify(r));
  }
}

if (process.env.BENCH_LIST) {
  await runWorker(JSON.parse(process.env.BENCH_LIST));
  process.exit(0);
}
const buckets = Array.from({ length: Math.min(JOBS, todo.length) }, () => []);
todo.forEach((c, i) => buckets[i % buckets.length].push(c.id));
const R = [], T0 = Date.now();
await Promise.all(buckets.map((b) => new Promise((res) => {
  const w = spawn(process.execPath, process.argv.slice(1), { env: { ...process.env, BENCH_LIST: JSON.stringify(b) } });
  let buf = '';
  w.stdout.on('data', (d) => { buf += d; let k; while ((k = buf.indexOf('\n')) >= 0) { const l = buf.slice(0, k); buf = buf.slice(k + 1); if (l[0] === '@') R.push(JSON.parse(l.slice(1))); } });
  w.stderr.on('data', (d) => { const s = String(d); if (V || /Error/.test(s)) process.stderr.write(s); });
  w.on('close', res);
})));
const med = (a) => (a.length ? a.slice().sort((x, y) => x - y)[a.length >> 1] : NaN);
const f = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '--');
console.log('情境        抓到(3s內)  延遲中位/最差   前車已走   起步誤報  重複  誤報「鬆剎車」');
for (const k of [...Object.keys(KINDS), 'real']) {
  const g = R.filter((r) => r.kind === k); if (!g.length) continue;
  const hit = g.filter((r) => r.lat !== null && r.lat <= 3), l = hit.map((r) => r.lat);
  console.log(k.padEnd(11), (g[0].pos ? `${hit.length}/${g.length}` : '-').padEnd(10),
    (g[0].pos ? `${f(med(l))}s / ${f(Math.max(...l))}s` : '-').padEnd(16), (g[0].pos ? f(med(hit.map((r) => r.moved))) + 'm' : '-').padEnd(9),
    String(g.reduce((a, r) => a + r.early, 0)).padEnd(8), String(g.reduce((a, r) => a + r.repeat, 0)).padEnd(5), g.reduce((a, r) => a + r.release, 0));
}
const P = R.filter((r) => r.pos), hit = P.filter((r) => r.lat !== null && r.lat <= 3);
console.log(`合計 ${R.length}/${todo.length} 案例：抓到 ${hit.length}/${P.length}，延遲中位 ${f(med(hit.map((r) => r.lat)))}s，`
  + `起步誤報 ${R.reduce((a, r) => a + r.early, 0)} 次 / ${f(R.reduce((a, r) => a + r.sec, 0) / 60, 1)} 分鐘，`
  + `重複 ${R.reduce((a, r) => a + r.repeat, 0)}，鬆剎車誤報 ${R.reduce((a, r) => a + r.release, 0)}，`
  + `每幀 ${f(med(R.map((r) => r.msPerTick)), 1)}ms（耗時 ${((Date.now() - T0) / 1000).toFixed(0)}s）`);
const bad = R.filter((r) => (r.pos && !(r.lat <= 3 && r.lat !== null)) || r.early);
if (bad.length) console.log('未過：' + bad.map((r) => `${r.id}${r.early ? `(誤報${r.early})` : ''}`).sort().join('  '));
fs.writeFileSync(path.join(DATA, `result_${path.basename(path.dirname(SRC))}.json`), JSON.stringify(R));
