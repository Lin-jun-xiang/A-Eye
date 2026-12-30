// 半合成場景產生器：真實行車照片 + 已知物理運動。
// 前車從照片裡切下來，依「車距 Z(t)」以消失點為中心縮放 —— 這正是針孔相機下
// 車輛沿車道遠離時的成像，所以每一幀的真值（前車走了幾公尺）都是精確已知的。

export function rng(seed) {
  let s = seed >>> 0 || 1;
  const u = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
  return { u, n: () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u()) };
}

/** 平滑隨機晃動（OU 過程），tau 秒、穩態標準差 sd */
class Sway {
  constructor(r, sd, tau) { this.r = r; this.sd = sd; this.tau = tau; this.v = 0; this.y = 0; }
  step(dt) {
    const a = Math.exp(-dt / this.tau);
    this.v = a * this.v + Math.sqrt(1 - a * a) * this.sd * this.r.n();
    this.y += (1 - Math.exp(-dt / (this.tau * 0.5))) * (this.v - this.y);   // 再平滑一次
    return this.y;
  }
}

export class Scene {
  /**
   * @param base  { w, h, data(RGBA), vp:{x,y}, lead:{box,z}, cars:[{box,z,lane}] }
   * @param opt   見 bench.mjs 的情境表
   */
  constructor(base, opt, outW, outH) {
    this.b = base; this.o = opt; this.W = outW; this.H = outH;
    const r = this.r = rng(opt.seed);
    const hand = opt.handheld;
    this.sx = new Sway(r, hand ? 9 : 0.5, hand ? 0.5 : 0.08);
    this.sy = new Sway(r, hand ? 7 : 0.7, hand ? 0.5 : 0.08);
    this.roll = new Sway(r, hand ? 0.012 : 0.0006, 0.6);
    this.sz = new Sway(r, hand ? 0.035 : 0, 0.8);      // 手前後移動（公尺）
    this.zoom = new Sway(r, opt.breathing ? 0.006 : 0.0005, 1.0);
    this.gain = new Sway(r, opt.exposure ? 0.25 : 0.02, 1.5);
    // 手的平移（公尺）：對 0.7m 外的內裝影響巨大、對前車幾乎沒有 —— 這就是視差
    this.hx = new Sway(r, opt.cabin ? 0.015 : 0, 0.8);
    this.hy = new Sway(r, opt.cabin ? 0.012 : 0, 0.8);
    if (opt.cabin) { this.sx.sd = 18; this.sy.sd = 15; this.roll.sd = 0.02; this.sz.sd = 0.04; }
    this.plate = this._plate();
    this.noise = new Int8Array(65536);
    for (let i = 0; i < 65536; i++) this.noise[i] = Math.max(-60, Math.min(60, Math.round(r.n() * (opt.night ? 5 : 2.5))));
    this.out = new Uint8ClampedArray(outW * outH * 4).fill(255);
    this.lastT = 0;
  }

  _movers() { return this.o.others ? [...this.b.cars, this.b.lead] : [this.b.lead]; }

  /** 把會移動的車從底圖抹掉：逐列用左右邊緣內插 */
  _plate() {
    const { w, h, data } = this.b;
    const p = new Uint8ClampedArray(data);
    for (const c of this._movers()) {
      const x0 = Math.max(3, Math.floor(c.box.x - 4)), x1 = Math.min(w - 4, Math.ceil(c.box.x + c.box.w + 4));
      const y0 = Math.max(0, Math.floor(c.box.y - 4)), y1 = Math.min(h, Math.ceil(c.box.y + c.box.h + 4));
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
        const f = (x - x0) / (x1 - x0);
        for (let k = 0; k < 3; k++) {
          const a = p[(y * w + x0 - 2) * 4 + k], b = p[(y * w + x1 + 2) * 4 + k];
          p[(y * w + x) * 4 + k] = a + (b - a) * f;
        }
      }
    }
    return p;
  }

  /** 前車在 t 秒時已前進的距離（公尺） */
  advance(t, start, acc, vmax) {
    if (t <= start) return 0;
    const dt = t - start, ta = vmax / acc;
    return dt < ta ? 0.5 * acc * dt * dt : 0.5 * acc * ta * ta + vmax * (dt - ta);
  }

  frame(t) {
    const { o, b, W, H } = this;
    const dt = Math.max(1e-3, t - this.lastT); this.lastT = t;
    const shx = this.sx.step(dt), shy = this.sy.step(dt), ro = this.roll.step(dt);
    const hz = this.sz.step(dt), zm = 1 + this.zoom.step(dt);
    let g = 1 + this.gain.step(dt);
    if (o.night) g *= 0.3;
    const lead = b.lead;
    const layers = [];
    for (const c of this._movers()) {
      const isLead = c === lead;
      let adv = 0;
      if (isLead) { if (o.depart != null) adv = this.advance(t, o.depart, o.acc, o.vmax || 8); }
      else adv = this.advance(t, (o.othersDepart ?? 1e9) + (c.lane === 0 ? 0 : 0.2), o.othersAcc || 1.3, 9);
      const z = c.z + adv + hz;                 // 手往後 → 距離變大
      layers.push({ c, s: c.z / z, z });
    }
    layers.sort((a, q) => q.z - a.z);           // 遠的先畫
    const ego = o.egoForward ? this.advance(t, o.egoForward.at, o.egoForward.acc, 6) : 0;
    const sBg = 25 / (25 + hz - ego);           // 背景當作 25m 外
    const k = b.w / W;                          // 輸出 → 底圖
    const cr = Math.cos(ro), sr = Math.sin(ro);
    const { w, h } = b, vp = b.vp, D = this.out, P = this.plate, S = b.data, NZ = this.noise;
    let ni = (this.r.u() * 65536) | 0;
    const L = layers.map(({ c, s }) => {
      const e = ego ? c.z / Math.max(1, c.z / s - ego) / s : 1;
      const S2 = s * e;
      return { inv: 1 / S2, x0: vp.x + (c.box.x - vp.x) * S2, x1: vp.x + (c.box.x + c.box.w - vp.x) * S2,
        y0: vp.y + (c.box.y - vp.y) * S2, y1: vp.y + (c.box.y + c.box.h - vp.y) * S2 };
    }).reverse();                                // 由近到遠測試
    // 機車橫越：深色長方形 + 條紋
    const occ = (o.scooters || []).map((q) => {
      const f = (t - q.at) / q.dur; if (f < 0 || f > 1) return null;
      const cx = (q.dir > 0 ? f : 1 - f) * (w + 160) - 80, hh = lead.box.h * 1.15, ww = hh * 0.55;
      const y1 = lead.box.y + lead.box.h + 14;
      return { x0: cx - ww / 2, x1: cx + ww / 2, y0: y1 - hh, y1 };
    }).filter(Boolean);
    const cab = o.cabin;
    // 直式車內構圖：消失點放在畫面 34% 高處，下方是儀表板
    const k2 = cab ? 520 / W : k;
    const iS = 1 / sBg, cx0 = cab ? vp.x : w / 2, cy0 = cab ? vp.y : h / 2, iz = 1 / zm;
    const px0 = cab ? W / 2 : cx0 / k, py0 = cab ? H * 0.34 : cy0 / k;
    const iw = cab ? cab.w : 0, ih = cab ? cab.h : 0, C = cab ? cab.data : null;
    const cs = (0.7 + hz) / 0.7, cdx = this.hx.step(dt) * 750 / 0.7, cdy = this.hy.step(dt) * 750 / 0.7;
    for (let y = 0, i = 0; y < H; y++) {
      for (let x = 0; x < W; x++, i += 4) {
        const ux = ((x - px0) * k2 - shx) * iz, uy = ((y - py0) * k2 - shy) * iz;
        const X = cx0 + cr * ux + sr * uy, Y = cy0 - sr * ux + cr * uy;
        let sx = vp.x + (X - vp.x) * iS, sy = vp.y + (Y - vp.y) * iS, T = P, solid = -1;
        for (const l of L) if (X >= l.x0 && X < l.x1 && Y >= l.y0 && Y < l.y1) {
          sx = vp.x + (X - vp.x) * l.inv; sy = vp.y + (Y - vp.y) * l.inv; T = S; break;
        }
        for (const q of occ) if (X >= q.x0 && X < q.x1 && Y >= q.y0 && Y < q.y1) {
          solid = 35 + 45 * (((X - q.x0) >> 3) & 1) + 30 * (((Y - q.y0) >> 4) & 1);
        }
        const z = NZ[ni = (ni + 1) & 65535];
        let rf = 0;
        if (cab) {
          const qx = (cr * ux + sr * uy) / k2 * cs + iw / 2 + cdx, qy = (cr * uy - sr * ux) / k2 * cs + py0 + (ih - H) / 2 + cdy;
          const xi = Math.min(iw - 2, Math.max(0, qx | 0)), yi = Math.min(ih - 2, Math.max(0, qy | 0));
          const q = (yi * iw + xi) * 4;
          if (C[q + 3]) {
            const fx = Math.min(1, Math.max(0, qx - xi)), fy = Math.min(1, Math.max(0, qy - yi)), q2 = q + iw * 4;
            for (let c = 0; c < 3; c++) {
              D[i + c] = ((C[q + c] * (1 - fx) + C[q + 4 + c] * fx) * (1 - fy) + (C[q2 + c] * (1 - fx) + C[q2 + 4 + c] * fx) * fy) * g + z;
            }
            continue;
          }
          // 擋風玻璃反光：儀表板的倒影，跟著內裝動
          const ry = Math.min(ih - 1, Math.max(0, Math.round(ih * 1.02 - yi)));
          rf = C[(ry * iw + xi) * 4 + 1] * 0.07;
        }
        if (solid >= 0) { D[i] = D[i + 1] = D[i + 2] = solid * g + z; continue; }
        if (sx < 0) sx = 0; else if (sx > w - 1.01) sx = w - 1.01;
        if (sy < 0) sy = 0; else if (sy > h - 1.01) sy = h - 1.01;
        const xi = sx | 0, yi = sy | 0, fx = sx - xi, fy = sy - yi, q = (yi * w + xi) * 4, q2 = q + w * 4;
        const a = (1 - fx) * (1 - fy), bb = fx * (1 - fy), c = (1 - fx) * fy, d = fx * fy;
        D[i] = (a * T[q] + bb * T[q + 4] + c * T[q2] + d * T[q2 + 4]) * g + z + rf;
        D[i + 1] = (a * T[q + 1] + bb * T[q + 5] + c * T[q2 + 1] + d * T[q2 + 5]) * g + z + rf;
        D[i + 2] = (a * T[q + 2] + bb * T[q + 6] + c * T[q2 + 2] + d * T[q2 + 6]) * g + z + rf;
      }
      ni = (ni + ((this.r.u() * 977) | 0)) & 65535;
    }
    return { width: W, height: H, data: D };
  }
}

/**
 * 車內前景：駕駛座照片（960×720）貼到直式畫面下半，加上車頂內襯與後照鏡。
 * alpha=0 的地方是擋風玻璃。
 * @param edge { x, y, px }：儀表板上緣高度 y，A 柱從 (x,y) 斜向 (px,0)
 */
export function cabinLayer(photo, edge, W, H) {
  const M = 140, w = W + 2 * M, h = H + 2 * M, d = new Uint8ClampedArray(w * h * 4);
  const top = H * 0.425, sc = 1.12, ox = 412 - W / 2 / sc;     // 方向盤中心對畫面中線
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const X = x - M, Y = y - M, i = (y * w + x) * 4;
    const px = Math.round(ox + X / sc), py = Math.round(edge.y + (Y - top) / sc);
    const mirror = X > W * 0.62 && Y > 60 && Y < 120;
    if (Y < 48 || mirror) {
      const v = mirror ? 22 + ((X * 7 + Y * 3) % 40 < 4 ? 30 : 0) : 120 + (X >> 4) % 3 * 6;
      d[i] = d[i + 1] = d[i + 2] = v; d[i + 3] = 255; continue;
    }
    const pillar = px < edge.x && py < edge.y && (px - edge.px) * edge.y < (edge.x - edge.px) * Math.max(py, 0) ;
    if (py < edge.y && !pillar) continue;
    const q = (Math.min(photo.h - 1, Math.max(0, py)) * photo.w + Math.min(photo.w - 1, Math.max(0, px))) * 4;
    d[i] = photo.data[q]; d[i + 1] = photo.data[q + 1]; d[i + 2] = photo.data[q + 2]; d[i + 3] = 255;
  }
  return { w, h, data: d };
}
