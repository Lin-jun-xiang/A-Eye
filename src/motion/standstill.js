// =============================================
// 前車起步判定：停止 → 監看 → 起步
// =============================================
// 要回答的問題是「前車**從停止狀態**離開了嗎」，所以判定量就直接用
//
//     d = −ln( 現在的大小 / 停止時的大小 )  ≈  前車已前進的距離 / 車距
//
// 6 公尺外的前車前進 20 公分 → d = 3.3%。它是累積量，只要車真的往前走，
// 訊號只增不減；車沒動，不論等多久它都在 0 附近。
//
// 狀態機：
//   idle    沒有可監看的目標
//   settle  已鎖定，等它真的停住（橫越路口的車永遠過不了這一關）
//   armed   前車停著，關鍵幀已建立，監看中
//   gone    已起步並已通知；它再次停下來之前不會重複通知
//
// 偵測器只負責「在前車停著的時候認出它一次」。之後完全由關鍵幀追蹤器
// 每幀量測，所以偵測器一秒只跑一次、漏抓、換 id，都不影響反應速度。

import { KeyframeTracker } from './keyframeTracker.js';
import { iou, clamp, median } from '../util/math.js';
import { CONFIG } from '../config.js';

/** 對 (t 秒, v) 做最小平方，回傳斜率與其標準誤 */
function slope(S, key) {
  const n = S.length;
  if (n < 3) return null;
  let mt = 0, mv = 0;
  for (const s of S) { mt += s.t; mv += s[key]; }
  mt /= n; mv /= n;
  let tt = 0, tv = 0;
  for (const s of S) { tt += (s.t - mt) ** 2; tv += (s.t - mt) * (s[key] - mv); }
  if (!(tt > 1e-9)) return null;
  const k = tv / tt;
  let ss = 0;
  for (const s of S) ss += ((s[key] - mv) - k * (s.t - mt)) ** 2;
  return { k, se: Math.sqrt(ss / Math.max(n - 2, 1) / tt) };
}

export class StandstillMonitor {
  constructor(cfg = CONFIG) {
    this.cfg = cfg;
    this.kf = new KeyframeTracker(cfg.keyframe);
    this.snap = null;          // 送去偵測的那一幀（偵測框屬於它，不屬於「現在」）
    this.reset();
  }

  /** 送出偵測的同時留下那一幀：結果 0.8 秒後才回來，手早就晃開了 */
  noteSubmit(source, ts, vw, vh) {
    if (!this.snap) this.snap = { ts: -1, c: this.kf.makeCanvas() };
    const c = this.snap.c;
    if (c.width !== vw) c.width = vw;
    if (c.height !== vh) c.height = vh;
    try { c.getContext('2d').drawImage(source, 0, 0, vw, vh); this.snap.ts = ts; } catch (_) { this.snap.ts = -1; }
  }

  /** 追蹤框在時刻 ts 的位置（和當時的偵測框比才公平） */
  boxAt(ts) {
    let b = this.box, d = Infinity;
    for (const h of this.boxHist) { const e = Math.abs(h.ts - ts); if (e < d) { d = e; b = h.box; } }
    return b;
  }

  reset() {
    this.boxHist = [];
    this.egoProven = false;
    this.kf.reset();
    this.state = 'idle';
    this.reason = 'idle';
    this.hist = [];            // { t(秒), x, lat }
    this.ref = 0;              // 停止時的 x
    this.carry = 0;            // 換關鍵幀時保留的累積量
    this.d = 0;
    this.V = 0;
    this.thr = this.cfg.standstill.minShift;
    this.conf = 0;
    this.box = null;
    this.keyTs = 0;
    this.lostSince = 0;
    this.mismatchSince = 0;
    this.lastTs = 0;
    this.lastFireTs = -Infinity;
    this.lastResult = null;
    this.bgHist = [];
    this.vis = null;           // 給 egoMotion：背景有沒有在逼近
    this.bgStep = null;        // 給 IMU 校準：這一步的背景位移
    this.quietStill = false;
  }

  /** 目前是否有可信的逐幀追蹤 */
  get tracking() { return !!this.box && this.state !== 'idle' && !this.lostSince; }

  _setKey(source, box, vw, vh, others, now, keep) {
    const ex = others.filter((b) => iou(b, box) < 0.3);
    if (!this.kf.setKey(source, box, vw, vh, ex)) return false;
    this.box = { ...this.kf.key.box };
    this.keyTs = now;
    this.lostSince = 0;
    this.bgHist.length = 0;
    this._bgPrev = null;
    if (keep) {
      this.carry = this.hist.length ? this.hist[this.hist.length - 1].x : this.carry;
      this._latCarry = this._latNow || { x: 0, y: 0 };
    } else {
      this.carry = 0; this.hist.length = 0; this.ref = 0; this.d = 0; this.V = 0;
      this._latCarry = { x: 0, y: 0 };
    }
    return true;
  }

  _acquire(source, box, vw, vh, others, now, detTs) {
    // 監看中被機車擋住，前車可能就在這段時間起步。重新看到的若是同一台車
    //（位置相近、沒有變大），它「剛才是停著的」這件事仍然成立 → 直接續看，
    // 不要重新等它停穩 —— 它已經在走了，永遠等不到。
    const old = this.box, w = old ? old.w : 0;
    const resume = this.state === 'armed' && this.lostSince > 0 && old
      && Math.hypot(box.x + box.w / 2 - old.x - w / 2, box.y + box.h / 2 - old.y - old.h / 2) < 0.5 * w
      && box.w < 1.15 * w && box.w > 0.6 * w;
    const proven = this.egoProven;
    this.boxHist.length = 0;
    this.egoProven = resume && proven;
    const src = this.snap && this.snap.ts === detTs ? this.snap.c : source;
    if (this._setKey(src, box, vw, vh, others, now, false)) {
      this.state = resume ? 'armed' : 'settle'; this.reason = resume ? 'watching' : 'settling';
      return true;
    }
    this.state = 'idle'; this.reason = 'low-texture'; this.box = null;
    return false;
  }

  /**
   * @param o.det     目標的偵測框（影像座標）或 null
   * @param o.detTs   該框所屬影像的時間戳
   * @param o.force   使用者手動鎖定 → 立刻換目標
   * @param o.others  其他車輛的框（不能當背景）
   * @param o.egoMoving 自車行駛中 → 不監看
   * @param o.primed  剎車燈剛熄 → 所需位移減少
   * @returns { fired, measured }
   */
  update({ source, vw, vh, now, det = null, detTs = 0, force = false, others = [], egoMoving = false, primed = false }) {
    const c = this.cfg.standstill;
    const none = { fired: false, measured: false };

    if (this.state === 'idle') {
      if (!det || now - detTs > c.maxDetAgeMs) { this.reason = 'no-target'; return none; }
      this._acquire(source, det, vw, vh, others, now, detTs);
      return none;
    }

    const m = this.kf.measure(source);
    this.lastResult = m;
    this.conf = m.conf || 0;
    this._noteBackground(m, now);

    // ---- 目標換人？----
    // 追蹤良好時不輕易換：選取結果要持續不同一段時間才算數。
    if (det && this.box && iou(det, this.boxAt(detTs)) < c.sameIou) {
      if (!this.mismatchSince) this.mismatchSince = now;
      const wait = force || this.lostSince ? 0
        : this.state === 'armed' && det.w < c.nearerRatio * this.box.w ? c.switchArmedMs : c.switchMs;
      if (now - this.mismatchSince >= wait && now - detTs <= c.maxDetAgeMs) {
        this.mismatchSince = 0;
        this._acquire(source, det, vw, vh, others, now, detTs);
        return none;
      }
    } else this.mismatchSince = 0;

    // ---- 追丟（機車擋住、車開遠）----
    if (!m.ok) {
      if (!this.lostSince) this.lostSince = now;
      this.reason = 'occluded';
      if (det && detTs > this.lostSince && now - this.lostSince > c.lostReacquireMs) {
        this._acquire(source, det, vw, vh, others, now, detTs);
        return none;
      }
      if (now - this.lostSince > c.lostMs) {
        this.state = 'idle'; this.box = null; this.kf.reset(); this.reason = 'lost';
      }
      return none;
    }
    if (this.lostSince) {
      this.lostSince = 0;
      // 遮擋期間沒有樣本 → 舊歷史不能拿來算速度
      this.hist = this.hist.slice(-1);
    }
    this.box = m.box;
    this.boxHist.push({ ts: now, box: m.box });
    if (this.boxHist.length > 60) this.boxHist.shift();

    // ---- 累積縮小量 ----
    // 背景的尺度變化只扣「有限的量」：對焦呼吸／手持前後晃頂多 1~2%。
    // 若全額扣除，綠燈後整片車陣一起開走、背景點又混到別的車時，
    // 真訊號會被背景抵消成 0。
    const bgx = m.bg.ok ? -Math.log(m.bg.s) : 0;
    const x = this.carry - Math.log(m.s) - clamp(bgx, -c.bgCorrMax, c.bgCorrMax);
    // 橫向位移（以車寬為單位，已扣相機晃動）：用來認出橫越的車
    const kb = this.kf.key.box, kx = kb.x + kb.w / 2, ky = kb.y + kb.h / 2;
    const q = m.bg.ok ? m.bg.fit.apply(kx, ky) : { x: kx, y: ky };
    const lx = this._latCarry.x + (m.box.x + m.box.w / 2 - q.x) / kb.w;
    const ly = this._latCarry.y + (m.box.y + m.box.h / 2 - q.y) / kb.w;
    this._latNow = { x: lx, y: ly };
    const t = now / 1000;
    this.hist.push({ t, x, lx, bg: m.bg.ok });
    while (this.hist.length && t - this.hist[0].t > c.historySec) this.hist.shift();

    const recent = this.hist.filter((s) => t - s.t <= c.trendMs / 1000);
    const sl = slope(recent, 'x');
    this.V = sl ? sl.k : 0;

    if (egoMoving) {
      if (this.state !== 'settle') { this.state = 'settle'; }
      this.reason = 'ego-moving';
      this._settleFrom = now;
      if (now - this.keyTs > c.rekeyMovingMs) this._rekeyMoving(source, vw, vh, others, now);
      return { fired: false, measured: true };
    }

    const res = this.state === 'armed'
      ? this._armed(source, vw, vh, others, now, t, m, sl, primed)
      : this._settle(source, vw, vh, others, now, t);
    return { fired: res, measured: true };
  }

  _rekeyMoving(source, vw, vh, others, now) {
    if (!this._setKey(source, this.box, vw, vh, others, now, true)) {
      this.state = 'idle'; this.box = null; this.reason = 'low-texture';
    }
  }

  /** 等目標停住：最近 armMs 內大小與橫向位置都沒變 */
  _settle(source, vw, vh, others, now, t) {
    const c = this.cfg.standstill;
    const from = Math.max(this._settleFrom || 0, now - c.armMs);
    const w = this.hist.filter((s) => s.t * 1000 >= from);
    const span = w.length ? (w[w.length - 1].t - w[0].t) * 1000 : 0;
    this.reason = 'settling';
    this.d = 0;
    if (span >= c.armMs * 0.85 && w.length >= 6) {
      const xs = w.map((s) => s.x), ls = w.map((s) => s.lx);
      const mid = median(xs);
      const sx = median(xs.map((v) => Math.abs(v - mid))) * 1.4826;
      const k = slope(w, 'x');
      const drift = k ? Math.abs(k.k) * span / 1000 : 1;
      const spanL = Math.max(...ls) - Math.min(...ls);
      const hasBg = w.every((s) => s.bg);
      // 沒有背景可扣時，橫向量含手震，放寬
      if (drift < c.settleDrift && sx < c.settleNoise && spanL < (hasBg ? c.settleLateral : c.settleLateralNoBg)) {
        // 從停止的這一刻重新拍關鍵幀，基準歸零
        if (!this._setKey(source, this.box, vw, vh, others, now, false)) {
          this.state = 'idle'; this.box = null; this.reason = 'low-texture';
          return false;
        }
        this.noise = sx;
        this.state = 'armed'; this.reason = 'watching';
        return false;
      }
    }
    if (now - this.keyTs > c.rekeyMovingMs) this._rekeyMoving(source, vw, vh, others, now);
    return false;
  }

  _armed(source, vw, vh, others, now, t, m, sl, primed) {
    const c = this.cfg.standstill;
    const last = this.hist.slice(-3).map((s) => s.x);
    const d = median(last) - this.ref;
    this.d = d;
    // 門檻 = max(物理下限, 這支手機目前的實測雜訊)
    this.thr = Math.max(c.minShift * (primed ? c.primedFactor : 1), c.noiseSigma * this.noise);
    this.reason = 'watching';

    const rising = !!sl && sl.k >= c.minRate && sl.k > 2 * sl.se;
    if (d >= this.thr && this.hist.length >= 3) {
      if (rising && now - this.lastFireTs > c.cooldownMs) {
        this.lastFireTs = now;
        this.state = 'gone'; this.reason = 'FIRE';
        this._settleFrom = now;
        return true;
      }
      this.reason = 'not-rising';
    }
    // 反而變大超過容差 → 自車往前蠕動或前車倒退，重新等停穩
    if (d < -c.approachReset) {
      this.state = 'settle'; this._settleFrom = now;
      return false;
    }

    // 安靜時：學雜訊、讓基準慢慢跟上（熱漂移、曝光、手慢慢移動），並適時換關鍵幀
    const quiet = Math.abs(d) < 0.6 * this.thr && (!sl || Math.abs(sl.k) < c.minRate);
    if (quiet) {
      const dt = this._quietTs ? Math.min((now - this._quietTs) / 1000, 0.5) : 0;
      const a = 1 - Math.exp(-dt / c.refTau);
      this.ref += a * d;
      const n1 = Math.abs(last[last.length - 1] - median(this.hist.slice(-9).map((s) => s.x))) * 1.4826;
      this.noise += (1 - Math.exp(-dt / 2)) * (n1 - this.noise);
      if (now - this.keyTs > c.rekeyQuietMs || (this.conf < 0.55 && now - this.keyTs > 1500)) {
        this._setKey(source, this.box, vw, vh, others, now, true);
      }
    }
    this._quietTs = now;
    return false;
  }

  /** 背景尺度變化率：自車前進 → 背景逼近 → 尺度變大 */
  _noteBackground(m, now) {
    this.bgStep = null;
    if (!m.bg || !m.bg.ok) { this._bgPrev = null; return; }
    const kb = this.kf.key.box;
    const p = m.bg.fit.apply(kb.x + kb.w / 2, kb.y + kb.h / 2);
    if (this._bgPrev) {
      const b = this._bgPrev;
      this.bgStep = { t0: b.ts, t1: now, dx: p.x - b.x, dy: p.y - b.y, dtheta: m.bg.theta - b.th };
    }
    this._bgPrev = { ts: now, x: p.x, y: p.y, th: m.bg.theta };
    this.bgHist.push({ t: now / 1000, l: Math.log(m.bg.s) });
    while (this.bgHist.length && now / 1000 - this.bgHist[0].t > 0.7) this.bgHist.shift();
    const span = this.bgHist[this.bgHist.length - 1].t - this.bgHist[0].t;
    const s = span > 0.35 ? slope(this.bgHist, 'l') : null;
    if (s) this.vis = { ts: now, resid: null, bgExpZ: s.k / Math.max(s.se, 1e-4), bgInvTtc: -s.k };
  }

  status() {
    return {
      state: this.state, reason: this.reason, shift: this.d, thr: this.thr,
      progress: this.state === 'armed' ? clamp(this.d / this.thr, 0, 1) : this.state === 'gone' ? 1 : 0,
      V: this.V, ttc: this.V > 1e-3 ? 1 / this.V : Infinity,
      conf: this.conf, noise: this.noise || 0,
    };
  }

  debugLine() {
    const m = this.lastResult;
    return `起步 ${this.state}/${this.reason} 位移=${(this.d * 100).toFixed(1)}%/${(this.thr * 100).toFixed(1)}%`
      + ` V=${this.V.toFixed(3)} 雜訊=${((this.noise || 0) * 100).toFixed(2)}%`
      + ` 點=${m ? `${m.nFg || 0}/${m.nKey || 0}` : '--'} 背景=${m && m.bg && m.bg.ok ? m.bg.n : '無'}`;
  }
}

/**
 * 備援：只看偵測框寬度的起步判定。
 * 夜間車尾沒有紋理、追蹤器建不起關鍵幀時用；也用在同車道的其他候選車上，
 * 讓「選錯目標」不致命。它受限於偵測速率，會比關鍵幀那條路慢。
 */
export class WidthWatch {
  constructor(cfg = CONFIG) { this.cfg = cfg; this.reset(); }
  reset() { this.S = []; this.ref = null; this.sd = 0; this.lastTs = 0; this.below = 0; this.fired = false; }

  /** @returns 是否起步 */
  update(track, vw) {
    const c = this.cfg.widthWatch;
    const b = track.lastBox, ts = track.lastBoxTs;
    if (!b || ts <= this.lastTs) return false;
    this.lastTs = ts;
    // 左右緣被畫面切掉 → 寬度是設限值，不是量測
    if (b.x <= c.edgeClipPx || b.x + b.w >= vw - c.edgeClipPx) { this.S.length = 0; this.below = 0; return false; }
    this.S.push({ ts, l: Math.log(b.w), cx: (b.x + b.w / 2) / b.w });
    if (this.S.length > c.maxSamples) this.S.shift();
    if (this.ref !== null) {
      const d = this.ref - this.S[this.S.length - 1].l;
      const thr = Math.max(c.minShift, c.noiseSigma * this.sd);
      this.below = d > thr ? this.below + 1 : 0;
      if (!this.fired && this.below >= c.confirm) { this.fired = true; this.ref = null; this.S.length = 0; return true; }
      if (this.below) return false;
    }
    // 停穩：最近 stillMs 內寬度與位置都沒變
    const w = this.S.filter((s) => ts - s.ts <= c.stillMs * 2);
    if (w.length >= c.minSamples && ts - w[0].ts >= c.stillMs) {
      const ls = w.map((s) => s.l), m = median(ls);
      const spread = Math.max(...ls) - Math.min(...ls);
      const cx = w.map((s) => s.cx);
      if (spread < c.stillSpread && Math.max(...cx) - Math.min(...cx) < 0.25) {
        this.ref = m; this.sd = spread / 2; this.fired = false;
      }
    }
    return false;
  }
}
