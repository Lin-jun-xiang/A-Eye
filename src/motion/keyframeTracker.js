// =============================================
// 關鍵幀追蹤器（純 JS，無 OpenCV）
// =============================================
// 在「前車停著」的那一刻拍下關鍵幀，之後**每一幀都直接對關鍵幀**做對位，
// 而不是一幀接一幀地累加。差別是決定性的：
//
//   逐幀累加 / 每 240ms 換基準  → 每一段的訊號只有 0.x%，淹在雜訊裡
//   直接對關鍵幀               → 訊號是「從停止到現在的總位移」，只增不減；
//                                雜訊固定（一次對位的誤差），不會隨時間漂移
//
// 每個點用 inverse-compositional Lucas-Kanade：模板的梯度與 Hessian 只在
// 建關鍵幀時算一次，每幀只需要對目前影像做雙線性取樣。
// 模板與目前影像都先減均值、除標準差 → 自動曝光、夜間亮度變化不影響對位；
// 最後的 NCC 就是「這個點還是不是同一塊東西」的檢核（被機車擋住 → NCC 掉）。

import { fitSimilarity } from './similarity.js';

const R = 5;                       // 模板半徑 → 11×11
const N = (2 * R + 1) * (2 * R + 1);

function makeCanvas() {
  return typeof document !== 'undefined'
    ? document.createElement('canvas')
    : new OffscreenCanvas(16, 16);
}

/** 2×2 平均的影像金字塔 */
function pyramid(g, w, h, levels) {
  const out = [{ g, w, h }];
  for (let l = 1; l < levels; l++) {
    const p = out[l - 1];
    const nw = p.w >> 1, nh = p.h >> 1;
    if (nw < 3 * R || nh < 3 * R) break;
    const d = new Float32Array(nw * nh);
    for (let y = 0; y < nh; y++) {
      const a = 2 * y * p.w, b = a + p.w;
      for (let x = 0; x < nw; x++) {
        const i = 2 * x;
        d[y * nw + x] = 0.25 * (p.g[a + i] + p.g[a + i + 1] + p.g[b + i] + p.g[b + i + 1]);
      }
    }
    out.push({ g: d, w: nw, h: nh });
  }
  return out;
}

/** 以 (cx,cy) 為中心、格距 step 取樣一塊；超出影像回 false */
function samplePatch(img, cx, cy, step, out) {
  const { g, w, h } = img;
  const r = R * step;
  if (!(cx - r >= 0 && cy - r >= 0 && cx + r < w - 1 && cy + r < h - 1)) return false;
  let k = 0;
  for (let j = -R; j <= R; j++) {
    const y = cy + j * step, y0 = y | 0, fy = y - y0, row = y0 * w;
    for (let i = -R; i <= R; i++) {
      const x = cx + i * step, x0 = x | 0, fx = x - x0, o = row + x0;
      const t = g[o] + (g[o + 1] - g[o]) * fx;
      const b = g[o + w] + (g[o + w + 1] - g[o + w]) * fx;
      out[k++] = t + (b - t) * fy;
    }
  }
  return true;
}

/** 就地標準化成零均值單位變異；回傳原本的標準差 */
function normalize(p) {
  let m = 0;
  for (let i = 0; i < N; i++) m += p[i];
  m /= N;
  let v = 0;
  for (let i = 0; i < N; i++) { p[i] -= m; v += p[i] * p[i]; }
  const sd = Math.sqrt(v / N);
  const k = 1 / Math.max(sd, 1e-3);
  for (let i = 0; i < N; i++) p[i] *= k;
  return sd;
}

export class KeyframeTracker {
  constructor(cfg) {
    this.cfg = cfg;
    this.canvas = makeCanvas();
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    this.key = null;
    this._buf = new Float32Array(N);
  }

  reset() { this.key = null; }
  makeCanvas() { return makeCanvas(); }

  _grab(source, ox, oy, k) {
    if (this.canvas.width !== k.rw) this.canvas.width = k.rw;
    if (this.canvas.height !== k.rh) this.canvas.height = k.rh;
    let d;
    try {
      this.ctx.drawImage(source, ox, oy, k.cw, k.ch, 0, 0, k.rw, k.rh);
      d = this.ctx.getImageData(0, 0, k.rw, k.rh).data;
    } catch (_) { return null; }
    const g = new Float32Array(k.rw * k.rh);
    for (let i = 0, j = 0; i < g.length; i++, j += 4) {
      g[i] = 0.299 * d[j] + 0.587 * d[j + 1] + 0.114 * d[j + 2];
    }
    return pyramid(g, k.rw, k.rh, this.cfg.pyrLevels);
  }

  /**
   * 建立關鍵幀。
   * @param box     目標框（影像座標）
   * @param exclude 其他車輛的框 —— 它們也會動，不能當背景
   * @returns 是否有足夠的紋理
   */
  setKey(source, box, vw, vh, exclude = []) {
    const c = this.cfg;
    const bx0 = Math.max(0, box.x), by0 = Math.max(0, box.y);
    const bx1 = Math.min(vw, box.x + box.w), by1 = Math.min(vh, box.y + box.h);
    const bw = bx1 - bx0, bh = by1 - by0;
    this.key = null;
    if (bw < c.minBoxPx || bh < c.minBoxPx) return false;

    const lo = c.roiMinFrac * Math.min(vw, vh);
    const cw = Math.min(vw, Math.round(Math.max(bw * c.roiInflate, lo)));
    const ch = Math.min(vh, Math.round(Math.max(bh * c.roiInflate, lo * 0.8)));
    const ox = Math.round(Math.min(Math.max(0, bx0 + bw / 2 - cw / 2), vw - cw));
    const oy = Math.round(Math.min(Math.max(0, by0 + bh / 2 - ch / 2), vh - ch));
    const sc = Math.min(1, c.roiMaxSide / Math.max(cw, ch));
    const k = {
      cw, ch, ox, oy, vw, vh,
      rw: Math.max(32, Math.round(cw * sc)), rh: Math.max(32, Math.round(ch * sc)),
      box: { x: bx0, y: by0, w: bw, h: bh },
    };
    k.sx = k.rw / cw; k.sy = k.rh / ch;
    const pyr = this._grab(source, ox, oy, k);
    if (!pyr) return false;

    const roi = (b) => ({
      x0: (b.x - ox) * k.sx, y0: (b.y - oy) * k.sy,
      x1: (b.x + b.w - ox) * k.sx, y1: (b.y + b.h - oy) * k.sy,
    });
    const t = roi(k.box);
    // 手持時儀表板會遮住前車下半，偵測框也常把儀表板一起框進去（實測高度
    // 370 ↔ 645px 亂跳、寬度不變）。所以前景只取「由寬度推得的車身上段」，
    // 背景只取高於前車下緣的部分 —— 儀表板離鏡頭 0.7m，手移 1cm 它就跑 10px，
    // 混進任何一邊都會毀掉尺度估計。
    const bodyH = Math.min(k.box.h, c.bodyAspect * k.box.w) * k.sy;
    const bgMaxY = t.y0 + c.bgBottomFrac * bodyH;
    t.y1 = Math.min(t.y1, t.y0 + bodyH);
    const iw = (t.x1 - t.x0) * c.fgShrink, ih = (t.y1 - t.y0) * c.fgShrink;
    const fgR = { x0: t.x0 + iw, y0: t.y0 + ih, x1: t.x1 - iw, y1: t.y1 - ih };
    const pad = 0.08;
    const ban = [k.box, ...exclude].map((b) => roi({
      x: b.x - b.w * pad, y: b.y - b.h * pad, w: b.w * (1 + 2 * pad), h: b.h * (1 + 2 * pad),
    }));
    const inR = (r, x, y) => x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1;

    k.fg = this._corners(pyr, c.maxFgPoints, (x, y) => inR(fgR, x, y), fgR);
    k.bg = this._corners(pyr, c.maxBgPoints, (x, y) => y < bgMaxY && !ban.some((r) => inR(r, x, y)),
      { x0: 0, y0: 0, x1: k.rw, y1: k.rh });
    if (k.fg.length < c.minFgPoints) return false;
    k.fit = null; k.bgFit = null;
    k.tpl = this._coarseTemplate(pyr, t);
    this.key = k;
    return true;
  }

  /** 粗定位模板：整個車身縮到約 16px 寬，用來找回大幅位移 */
  _coarseTemplate(pyr, t) {
    let l = 0;
    while (l < pyr.length - 1 && (t.x1 - t.x0) / (1 << l) > 20) l++;
    const p = pyr[l], f = 1 / (1 << l);
    const x0 = Math.max(0, Math.round(t.x0 * f)), y0 = Math.max(0, Math.round(t.y0 * f));
    const w = Math.min(p.w - x0, Math.round((t.x1 - t.x0) * f)), h = Math.min(p.h - y0, Math.round((t.y1 - t.y0) * f));
    if (w < 5 || h < 4) return null;
    const T = new Float32Array(w * h);
    let m = 0, v = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) m += (T[y * w + x] = p.g[(y0 + y) * p.w + x0 + x]);
    m /= T.length;
    for (let i = 0; i < T.length; i++) { T[i] -= m; v += T[i] * T[i]; }
    if (!(v > 1)) return null;
    return { l, x0, y0, w, h, T, n: Math.sqrt(v) };
  }

  /** 在整個裁切範圍內找車身，回傳相對關鍵幀的位移（影像 px） */
  _coarse(pyr, ox, oy) {
    const k = this.key, c = k.tpl;
    if (!c) return null;
    const p = pyr[c.l];
    let best = 0.6, bx = 0, by = 0;
    for (let y = 0; y + c.h <= p.h; y++) for (let x = 0; x + c.w <= p.w; x++) {
      let s = 0, ss = 0, d = 0, i = 0;
      for (let j = 0; j < c.h; j++) {
        let o = (y + j) * p.w + x;
        for (let q = 0; q < c.w; q++, o++, i++) { const v = p.g[o]; s += v; ss += v * v; d += v * c.T[i]; }
      }
      const vv = ss - s * s / c.T.length;
      if (vv <= 1) continue;
      const r = d / (c.n * Math.sqrt(vv));
      if (r > best) { best = r; bx = x; by = y; }
    }
    if (best <= 0.6) return null;
    const f = 1 << c.l;
    const dx = ox - k.ox + (bx - c.x0) * f / k.sx, dy = oy - k.oy + (by - c.y0) * f / k.sy;
    return { s: 1, apply: (x, y) => ({ x: x + dx, y: y + dy }) };
  }

  /** Shi-Tomasi 角點，每格只留最強的一個 → 點會散開，尺度的槓桿臂才夠長 */
  _corners(pyr, maxN, allow, area) {
    const { g, w, h } = pyr[0];
    const aw = Math.max(1, area.x1 - area.x0), ah = Math.max(1, area.y1 - area.y0);
    const cell = Math.max(5, Math.sqrt(aw * ah / (maxN * 1.6)));
    const nx = Math.ceil(aw / cell), ny = Math.ceil(ah / cell);
    const cand = [];
    const m = R + 2;
    for (let cy = 0; cy < ny; cy++) {
      for (let cx = 0; cx < nx; cx++) {
        let best = 0, bx = 0, by = 0;
        const x1 = Math.min(w - m - 1, area.x0 + (cx + 1) * cell);
        const y1 = Math.min(h - m - 1, area.y0 + (cy + 1) * cell);
        for (let y = Math.max(m, Math.ceil(area.y0 + cy * cell)); y < y1; y += 2) {
          for (let x = Math.max(m, Math.ceil(area.x0 + cx * cell)); x < x1; x += 2) {
            if (!allow(x, y)) continue;
            let xx = 0, yy = 0, xy = 0;
            for (let j = -2; j <= 2; j++) {
              const row = (y + j) * w + x;
              for (let i = -2; i <= 2; i++) {
                const o = row + i;
                const gx = g[o + 1] - g[o - 1], gy = g[o + w] - g[o - w];
                xx += gx * gx; yy += gy * gy; xy += gx * gy;
              }
            }
            const e = 0.5 * (xx + yy - Math.sqrt((xx - yy) * (xx - yy) + 4 * xy * xy));
            if (e > best) { best = e; bx = x; by = y; }
          }
        }
        if (best > this.cfg.minCorner) cand.push({ x: bx, y: by, e: best });
      }
    }
    cand.sort((a, b) => b.e - a.e);
    const pts = [];
    for (const p of cand) {
      if (pts.length >= maxN) break;
      const tpl = this._template(pyr, p.x, p.y);
      if (tpl) pts.push({ x: p.x, y: p.y, tpl });
    }
    return pts;
  }

  /** 每一層金字塔的標準化模板 + 梯度 + 反 Hessian */
  _template(pyr, x, y) {
    const out = [];
    for (let l = 0; l < pyr.length; l++) {
      const f = 1 / (1 << l);
      // 2×2 平均使第 l 層的像素中心平移 (f−1)/2
      const cx = (x + 0.5) * f - 0.5, cy = (y + 0.5) * f - 0.5;
      const T = new Float32Array(N), a = new Float32Array(N), b = new Float32Array(N);
      if (!samplePatch(pyr[l], cx, cy, 1, T)) { out.push(null); continue; }
      const gx = new Float32Array(N), gy = new Float32Array(N);
      if (!samplePatch(pyr[l], cx + 0.5, cy, 1, a) || !samplePatch(pyr[l], cx - 0.5, cy, 1, b)) { out.push(null); continue; }
      for (let i = 0; i < N; i++) gx[i] = a[i] - b[i];
      if (!samplePatch(pyr[l], cx, cy + 0.5, 1, a) || !samplePatch(pyr[l], cx, cy - 0.5, 1, b)) { out.push(null); continue; }
      for (let i = 0; i < N; i++) gy[i] = a[i] - b[i];
      const sd = normalize(T);
      let xx = 0, yy = 0, xy = 0;
      const kd = 1 / Math.max(sd, 1e-3);
      for (let i = 0; i < N; i++) {
        gx[i] *= kd; gy[i] *= kd;
        xx += gx[i] * gx[i]; yy += gy[i] * gy[i]; xy += gx[i] * gy[i];
      }
      const det = xx * yy - xy * xy;
      if (!(det > 1e-4)) { out.push(null); continue; }
      out.push({ T, gx, gy, a: yy / det, b: -xy / det, c: xx / det });
    }
    return out[0] ? out : null;
  }

  /** 追一個點：guess 是目前 ROI 座標的初值、step 是預測尺度 */
  _trackPoint(pyr, pt, gx0, gy0, step) {
    let x = gx0, y = gy0;
    const I = this._buf;
    let ncc = 0;
    for (let l = Math.min(pyr.length, pt.tpl.length) - 1; l >= 0; l--) {
      const t = pt.tpl[l];
      if (!t) continue;
      const f = 1 / (1 << l);
      let cx = (x + 0.5) * f - 0.5, cy = (y + 0.5) * f - 0.5;
      const sx = cx, sy = cy;
      let ok = true;
      for (let it = 0; it < 8; it++) {
        if (!samplePatch(pyr[l], cx, cy, step, I)) { ok = false; break; }
        normalize(I);
        let bx = 0, by = 0;
        for (let i = 0; i < N; i++) {
          const e = t.T[i] - I[i];
          bx += e * t.gx[i]; by += e * t.gy[i];
        }
        const dx = (t.a * bx + t.b * by) * step, dy = (t.b * bx + t.c * by) * step;
        cx += dx; cy += dy;
        if (dx * dx + dy * dy < 1e-4) break;
      }
      if (!ok || Math.hypot(cx - sx, cy - sy) > 2 * R) {
        if (l === 0) return null;
        continue;                          // 這一層發散 → 沿用上一層的結果
      }
      x = (cx + 0.5) / f - 0.5; y = (cy + 0.5) / f - 0.5;
      if (l === 0) {
        if (!samplePatch(pyr[0], cx, cy, step, I)) return null;
        normalize(I);
        ncc = 0;
        for (let i = 0; i < N; i++) ncc += I[i] * t.T[i];
        ncc /= N;
      }
    }
    return ncc >= this.cfg.minNcc ? { x, y } : null;
  }

  _fitSet(pyr, pts, prevFit, ox, oy, fallbackFit) {
    const k = this.key;
    const P = [], Q = [];
    const g = prevFit || fallbackFit;
    for (const pt of pts) {
      // 關鍵幀位置（影像座標）→ 用上一幀的變換預測現在在哪
      const ix = k.ox + pt.x / k.sx, iy = k.oy + pt.y / k.sy;
      const p = g ? g.apply(ix, iy) : { x: ix, y: iy };
      const r = this._trackPoint(pyr, pt, (p.x - ox) * k.sx, (p.y - oy) * k.sy, g ? g.s : 1);
      if (!r) continue;
      P.push(ix, iy); Q.push(ox + r.x / k.sx, oy + r.y / k.sy);
    }
    return fitSimilarity(P, Q, { tolPx: this.cfg.inlierPx / k.sx });
  }

  /**
   * 量測「現在」相對關鍵幀的變換。
   * @returns { ok, s, sigmaS, conf, box, bg:{ok,s,sigmaS,cx,cy,theta} }
   */
  measure(source) {
    const k = this.key, c = this.cfg;
    if (!k) return { ok: false, reason: 'no-key' };
    // 裁切窗跟著目標走（只平移、大小固定），手持晃動不會讓它跑出 ROI
    let ox = k.ox, oy = k.oy;
    if (k.fit) {
      const cx = k.box.x + k.box.w / 2, cy = k.box.y + k.box.h / 2;
      const q = k.fit.apply(cx, cy);
      ox = Math.round(Math.min(Math.max(0, k.ox + q.x - cx), k.vw - k.cw));
      oy = Math.round(Math.min(Math.max(0, k.oy + q.y - cy), k.vh - k.ch));
    }
    const pyr = this._grab(source, ox, oy, k);
    if (!pyr) return { ok: false, reason: 'capture-fail' };

    // 背景先做：相機晃動對前景與背景是共同的，可以當前景的備用初值
    let bg = k.bg.length >= c.minBgPoints ? this._fitSet(pyr, k.bg, k.bgFit, ox, oy, null) : null;
    let bgOk = !!bg && bg.nIn >= c.minBgPoints && bg.nIn >= c.minBgRatio * k.bg.length;
    let fg = this._fitSet(pyr, k.fg, k.fit, ox, oy, bgOk ? bg : null);
    let conf = fg ? fg.nIn / k.fg.length : 0;
    if (conf < c.minConf && bgOk) {
      // 前景初值可能在遮擋期間過期 → 用背景的變換重試一次
      const again = this._fitSet(pyr, k.fg, null, ox, oy, bg);
      const c2 = again ? again.nIn / k.fg.length : 0;
      if (c2 > conf) { fg = again; conf = c2; }
    }
    if (conf < c.minConf) {
      // 手晃得太快、或關鍵幀拍在 0.8 秒前的那一幀 → 先粗定位再對位
      const g = this._coarse(pyr, ox, oy);
      const r = g && this._fitSet(pyr, k.fg, g, ox, oy, null);
      if (r && r.nIn / k.fg.length > conf) { fg = r; conf = r.nIn / k.fg.length; }
    }
    if (conf < c.minConf) {
      // 被遮住的期間前車可能已經開走 → 舊尺度當初值會全部對不上。
      // 多試幾個「已經縮小」的假設：縮小時中心同時往地平線（框的上緣附近）移動。
      const base = bgOk ? bg : k.fit, cx = k.box.x + k.box.w / 2, cy = k.box.y + 0.2 * k.box.h;
      const p = base ? base.apply(cx, cy) : { x: cx, y: cy };
      for (const q of c.lostScales) {
        const s = q * (k.fit ? k.fit.s : 1);
        const g = { s, apply: (x, y) => ({ x: p.x + (x - cx) * s, y: p.y + (y - cy) * s }) };
        const r = this._fitSet(pyr, k.fg, g, ox, oy, null);
        const cr = r ? r.nIn / k.fg.length : 0;
        if (cr > conf) { fg = r; conf = cr; }
        if (conf >= 0.6) break;
      }
    }
    if (!bgOk && fg && conf >= c.minConf && k.bg.length >= c.minBgPoints) {
      // 晃動是前景與背景共有的 → 用前景的位移當背景初值再試一次
      const q = fg.apply(k.box.x + k.box.w / 2, k.box.y + k.box.h / 2);
      const dx = q.x - k.box.x - k.box.w / 2, dy = q.y - k.box.y - k.box.h / 2;
      const b2 = this._fitSet(pyr, k.bg, { s: 1, apply: (x, y) => ({ x: x + dx, y: y + dy }) }, ox, oy, null);
      if (b2 && b2.nIn >= c.minBgPoints && b2.nIn >= c.minBgRatio * k.bg.length) { bg = b2; bgOk = true; }
    }
    k.bgFit = bgOk ? bg : k.bgFit;
    const out = {
      ok: !!fg && conf >= c.minConf && fg.nIn >= c.minFgPoints * 0.6,
      conf, nFg: fg ? fg.nIn : 0, nKey: k.fg.length,
      bg: bgOk ? { ok: true, s: bg.s, sigmaS: bg.sigmaS, theta: bg.theta, fit: bg, n: bg.nIn } : { ok: false },
    };
    if (!out.ok) { out.reason = 'occluded'; return out; }
    k.fit = fg;
    out.s = fg.s; out.sigmaS = fg.sigmaS;
    const q = fg.apply(k.box.x + k.box.w / 2, k.box.y + k.box.h / 2);
    out.box = { x: q.x - k.box.w * fg.s / 2, y: q.y - k.box.h * fg.s / 2, w: k.box.w * fg.s, h: k.box.h * fg.s };
    return out;
  }
}
