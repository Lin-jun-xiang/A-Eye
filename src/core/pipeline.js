// =============================================
// 感知/判定管線（不接觸任何 DOM）
// =============================================
// 這是整個重構的關鍵：v6 把偵測邏輯、canvas 繪製、音效、DOM 更新全部
// 交纏在 1900 行的單一檔案裡，用 ~40 個模組級全域變數當狀態，
// 導致「無法單元測試、無法離線回放」——於是所有調參都只能盲調。
//
// 這裡的規則：
//   * 狀態全部掛在 this 上，可以被完整檢視與重置
//   * 不 import 任何 DOM 模組；影像來源只要是「可被 canvas drawImage 的東西」
//     （HTMLVideoElement / ImageBitmap / OffscreenCanvas 都符合）
//   * tick() 回傳 events 與 hud 資料，由呼叫端決定怎麼呈現
//   → 於是同一份 pipeline 可以同時被「即時 App」與「離線回放評測」驅動

import { CONFIG } from '../config.js';
import { iou } from '../util/math.js';
import { Tracker } from '../tracking/tracker.js';
import { StandstillMonitor, WidthWatch } from '../motion/standstill.js';
import { EgoMotionEstimator, EgoState } from '../motion/egoMotion.js';
import { FrontCarSelector } from '../logic/frontCar.js';
import { TrafficLightDetector } from '../logic/trafficLight.js';
import { BrakeLightDetector } from '../logic/brakeLight.js';

export class Pipeline {
  constructor({ cfg = CONFIG, gps = null, imu = null } = {}) {
    this.cfg = cfg;
    this.gps = gps;
    this.imu = imu;

    this.tracker = new Tracker(cfg);
    this.monitor = new StandstillMonitor(cfg);
    // ---- 手動鎖定 ----
    // pinnedId = 使用者點選的 track；pinnedBox = 最後一次看到它的框
    //（track id 斷掉重建時，用「新框蓋在原框上」的幾何事實接回 ——
    //  與 sameTargetIou 換目標判定同一個邏輯：id 是實作細節，
    //  幾何上是同一台車才是該用的判準）。
    this.pinnedId = null;
    this.pinnedBox = null;
    this.pinnedLostTs = 0;
    this.lastNow = 0;
    // 備援判定：trackId -> WidthWatch（見 tick() 的 4.5 節）
    this.widthWatch = new Map();
    // 管線級的警示冷卻。主路徑與備援各自判定，
    // 沒有這一層的話「同一次起步」會被報兩次。
    this.lastDepartFireTs = -Infinity;
    this.ego = new EgoMotionEstimator(cfg, gps, imu);
    this.frontCar = new FrontCarSelector(cfg);
    this.brake = new BrakeLightDetector(cfg);
    this.light = new TrafficLightDetector(cfg);

    this.enableCarDepart = true;
    this.enableTrafficLight = true;
    // 影片模式：檔案沒有 GPS / IMU，自車是否靜止無從得知。
    // 這是一個「明確宣告的假設」而不是靜默的行為改變 —— hud 會把它傳給 UI 顯示。
    this.assumeStill = false;

    this.lastMonitorTs = 0;
    this.lastMonitorMs = 0;
    this.lastDetTs = 0;
    this.detIntervalMs = 0;
    this.brakeStale = false;
    this.lastLightTs = 0;
    this.lastBrakeTs = 0;
    // trackId -> { ms, everOn }：某個框被觀察了多久、期間有沒有出現過剎車燈。
    // 「觀察夠久卻始終沒有一對對稱的紅燈」是自車結構/反光的正向反證。
    this.lampEvidence = new Map();
    this.lastTickTs = 0;
    // 給 egoMotion 的視覺證據（上一個 tick 算出來的，因為 ego 判定在光流之前）
    this.visEvidence = null;
    this.target = null;
    this.lastTargetBox = null;
    this.stats = this._freshStats();
  }

  _freshStats() {
    return {
      ticks: 0, detections: 0, monitorTicks: 0, monitorOk: 0, monitorFail: {},
      targetTicks: 0, targetFresh: 0, targetChanges: 0,
    };
  }

  reset() {
    this.tracker.reset();
    this.monitor.reset();
    this.widthWatch.clear();
    this.lastDepartFireTs = -Infinity;
    this.pinnedId = null;
    this.pinnedBox = null;
    this.pinnedLostTs = 0;
    this.ego.reset();
    this.frontCar.reset();
    this.brake.reset();
    this.light.reset();
    this.lampEvidence.clear();
    this.lastBrakeTs = 0;
    this.lastMonitorTs = 0;
    this.lastDetTs = 0;
    this.detIntervalMs = 0;
    this.brakeStale = false;
    this.lastTickTs = 0;
    this.visEvidence = null;
    this.target = null;
    this.lastTargetBox = null;
    this.stats = this._freshStats();
  }

  /** 送出偵測時呼叫：留下那一幀，結果回來時才對得上位置 */
  noteSubmit(source, ts, vw, vh) {
    if (this.enableCarDepart) this.monitor.noteSubmit(source, ts, vw, vh);
  }

  /** 偵測結果抵達（帶著它自己的影像時間戳，可能已延遲數百毫秒） */
  onDetections(boxes, ts) {
    this.stats.detections++;
    // 實際的偵測間隔。`loop.detectHz` 只是**提交上限**，真正的節拍由推論速度
    // 決定：models/yolov8n_384.onnx 不存在時會退回 640px 的模型，
    // 實際節拍可能遠慢於設定的 8Hz。用設定值當「這個框新不新鮮」的門檻，
    // 會讓每個框幾乎永遠是虛線，而「實線=觀測／虛線=預測」這個語意
    // 是使用者唯一看得到的偵測健康度指標 —— 它必須量測，不能用設定值假裝。
    if (this.lastDetTs) {
      const gap = ts - this.lastDetTs;
      if (gap > 0 && gap < 5000) {
        this.detIntervalMs = this.detIntervalMs
          ? 0.8 * this.detIntervalMs + 0.2 * gap : gap;
      }
    }
    this.lastDetTs = ts;
    // tracker 的 coast 容忍度以「實測偵測週期」為單位（見 effCoastMs）
    this.tracker.detIntervalMs = this.detIntervalMs;
    this.tracker.update(boxes, ts);
  }

  /** 框「還算新鮮」的上限（ms）：以實際量到的偵測間隔為準，設定值只當下限 */
  get freshWindowMs() {
    return 1.8 * Math.max(1000 / this.cfg.loop.detectHz, this.detIntervalMs || 0);
  }

  setFeatures({ car, light }) {
    if (car !== undefined) {
      this.enableCarDepart = car;
      if (!car) {
        this.monitor.reset(); this.widthWatch.clear(); this.frontCar.reset();
        this.brake.reset(); this.lampEvidence.clear();
      }
    }
    if (light !== undefined) {
      this.enableTrafficLight = light;
      if (!light) this.light.reset();
    }
  }

  /**
   * 每個 video frame 呼叫一次。
   * @returns { events: [{type, text}], hud: {...} }
   */
  /**
   * 手動鎖定：使用者點按畫面（影像座標）。
   * 點到框上（含容差）→ 鎖定該 track；點到已鎖定的目標 → 取消鎖定。
   * 巢狀框時取「內含點的最小框」—— 大框（例如整排車陣）不該搶走
   * 使用者明顯想點的那台小車。
   * @returns { action: 'pin'|'unpin'|'none', id? }
   */
  pinAt(x, y) {
    const now = this.lastNow;
    const tol = this.cfg.frontCar.pin.tapMaxDistFrac
      * Math.min(this.lastVw || 1e9, this.lastVh || 1e9);
    let inBest = null, inArea = Infinity;      // 內含點的框：取最小面積
    let nearBest = null, nearD = tol;          // 沒點中任何框：取容差內最近的
    for (const tr of this.tracker.confirmedOf(this.cfg.vehicleClasses, now)) {
      const b = tr.boxAt(now);
      const dx = Math.max(b.x - x, 0, x - (b.x + b.w));
      const dy = Math.max(b.y - y, 0, y - (b.y + b.h));
      const d = Math.hypot(dx, dy);            // 0 = 點在框內
      if (d === 0) {
        const a = b.w * b.h;
        if (a < inArea) { inArea = a; inBest = tr; }
      } else if (d <= nearD) { nearD = d; nearBest = tr; }
    }
    const picked = inBest || nearBest;
    if (!picked) return { action: 'none' };
    if (picked.id === this.pinnedId) {
      this.pinnedId = null; this.pinnedBox = null; this.pinnedLostTs = 0;
      return { action: 'unpin' };
    }
    this.pinnedId = picked.id;
    this.pinnedBox = picked.boxAt(now);
    this.pinnedLostTs = 0;
    return { action: 'pin', id: picked.id };
  }

  /**
   * 解析鎖定目標。id 還活著就用它；死了就用幾何接回（新框蓋在原框上）；
   * 接不回時進入寬限期（不讓自動選取亂接手），逾時恢復自動並發無聲事件。
   * @returns 鎖定的 track，或 null（寬限期中 / 剛恢復自動）
   */
  _resolvePinned(vehTracks, now, events) {
    const cfg = this.cfg;
    let tr = this.tracker.byId(this.pinnedId);
    if (tr && (!tr.confirmed || now - tr.lastSeenTs > this.tracker.effCoastMs())) tr = null;
    if (!tr && this.pinnedBox) {
      let best = null, bi = 0;
      for (const c of vehTracks) {
        const i = iou(c.boxAt(now), this.pinnedBox);
        if (i > bi) { bi = i; best = c; }
      }
      if (best && bi >= cfg.tracker.sameTargetIou) { this.pinnedId = best.id; tr = best; }
    }
    if (tr) { this.pinnedBox = tr.boxAt(now); this.pinnedLostTs = 0; return tr; }
    if (!this.pinnedLostTs) this.pinnedLostTs = now;
    // 寬限期同樣以偵測週期為單位：實機 1.2Hz 時 4 秒只有 ~4 次偵測機會，
    // 再加上新 track 要 confirmHits=2 才成立 —— 固定毫秒數在慢偵測下太苛
    const revertMs = Math.max(cfg.frontCar.pin.lostRevertMs,
      6 * (this.detIntervalMs || 0));
    if (now - this.pinnedLostTs > revertMs) {
      this.pinnedId = null; this.pinnedBox = null; this.pinnedLostTs = 0;
      events.push({ type: 'pin', kind: 'info', silent: true,
        text: '📌 鎖定目標已離開，恢復自動選取' });
    }
    return null;
  }

  tick({ source, vw, vh, now }) {
    const cfg = this.cfg;
    const events = [];
    this.stats.ticks++;
    this.lastNow = now;
    this.lastVw = vw; this.lastVh = vh;

    // ---- 1) 地平線（IMU 重力向量）----
    if (this.imu) {
      const f = this.imu.focalPxEstimate();      // 影像像素（背景位移以影像座標回報）
      const hr = f ? this.imu.horizonRatio(f, vh) : null;
      if (hr !== null) this.frontCar.setHorizon(hr);
    }

    // ---- 2) 自車運動（三路融合）----
    this.ego.update(now, this.visEvidence);
    const canAlert = this.ego.canAlert || this.assumeStill;

    // ---- 3) 目標選取 ----
    const vehTracks = this.tracker.confirmedOf(cfg.vehicleClasses, now);
    const lightTracks = this.tracker.confirmedOf([cfg.lightClass], now);

    let target = null;
    if (this.enableCarDepart) {
      // 先學自車結構（引擎蓋 / 儀表板 / 反光被 YOLO 認成 car）。
      // 它的底邊在畫面最下方 → proximity 最高 → 不排除就會永遠被選成「前車」，
      // 於是光流量的是一個永遠不動的東西，起步警示結構上不可能觸發。
      this.frontCar.learnEgoStructure(
        vehTracks, vw, vh, now, this.ego.state === EgoState.MOVING
      );
      // 手動鎖定優先：使用者指定的目標只跳過**選取**，量測與判定照舊。
      // 寬限期中（鎖定目標暫時追丟）維持無目標 —— 不讓自動選取亂接手，
      // 否則使用者一鎖定，目標反而在「鎖定車」與「自動選的車」之間跳。
      if (this.pinnedId !== null) {
        target = this._resolvePinned(vehTracks, now, events);
      }
      if (this.pinnedId === null && target === null) {
        target = this.frontCar.select(vehTracks, vw, vh, now, {
          lampWeightFn: (id) => this._lampWeight(id),
          // 新鮮度半衰期的下限（stale 的定義是「比一個偵測週期舊」）
          detIntervalMs: this.detIntervalMs,
        });
      }
    }
    const newBox = target ? target.boxAt(now) : null;
    if (target && this.target && target.id !== this.target.id
        && !(this.lastTargetBox && iou(this.lastTargetBox, newBox) >= cfg.tracker.sameTargetIou)) {
      this.stats.targetChanges++;                 // 真的換了一台車（不只是 id 重建）
    }
    this.target = target;
    this.lastTargetBox = newBox;
    const targetFresh = !!target && now - target.lastSeenTs <= this.freshWindowMs;
    if (target) {
      this.stats.targetTicks++;
      if (targetFresh) this.stats.targetFresh++;
    }

    // ---- 4) 起步判定（主路徑：關鍵幀追蹤，每幀量測，不依賴偵測器速度）----
    const mon = this.monitor;
    let measured = false;
    const depart = () => {
      if (now - this.lastDepartFireTs < cfg.standstill.cooldownMs) return;
      this.lastDepartFireTs = now;
      events.push({ type: 'move', text: '🚗 前車已起步！', kind: 'depart' });
    };
    if (this.enableCarDepart && now - this.lastMonitorTs >= 1000 / cfg.standstill.hz - 4) {
      this.lastMonitorTs = now;
      const t0 = performance.now();
      // 監看期間曾證實自車靜止，之後只是暫時沒有證據 → 不算「未知」
      if (mon.state === 'armed' && canAlert) mon.egoProven = true;
      const okEgo = canAlert || (this.ego.state === EgoState.UNKNOWN && mon.egoProven);
      const r = mon.update({
        source, vw, vh, now,
        // 用原始偵測框，不用 KF 外推：目標停著時，舊的量測比外推準
        det: target ? target.lastBox : null,
        detTs: target ? target.lastBoxTs : 0,
        force: this.pinnedId !== null,
        others: this.tracker.confirmedOf(cfg.vehicleClasses, now)
          .filter((t) => !target || t.id !== target.id).map((t) => t.lastBox),
        egoMoving: this.ego.state === EgoState.MOVING && !this.assumeStill,
        primed: this.brake.primed(now),
      });
      this.lastMonitorMs = performance.now() - t0;
      measured = r.measured;
      this.stats.monitorTicks++;
      if (r.measured) this.stats.monitorOk++;
      else this.stats.monitorFail[mon.reason] = (this.stats.monitorFail[mon.reason] || 0) + 1;
      if (mon.vis) this.visEvidence = mon.vis;
      if (this.imu && this.imu.hasGyro && mon.bgStep) {
        const b = mon.bgStep;                     // 用背景位移校準陀螺儀 → 焦距 → 地平線
        this.imu.teachImageMotion(this.imu.integrateRotation(b.t0, b.t1), b);
      }
      if (r.fired && okEgo) depart();
    }
    // 追蹤中的框每幀都是量測值，比偵測框新也比 KF 外推準
    const liveBox = mon.tracking && target && !mon.mismatchSince ? mon.box : null;

    // ---- 4.5) 備援：偵測框寬度 ----
    // 夜間車尾沒有紋理時主路徑建不起關鍵幀；選錯目標時主路徑看的是別的東西。
    // 所以本車道上的每台候選車都各跑一份極便宜的寬度判定。
    // 主路徑若正清楚看著同一台車且確定它沒動，就否決備援。
    if (this.enableCarDepart) {
      const alive = new Set();
      for (const tr of vehTracks) {
        alive.add(tr.id);
        const b = tr.lastBox;
        let w = this.widthWatch.get(tr.id);
        if (!w) { w = new WidthWatch(cfg); this.widthWatch.set(tr.id, w); }
        if (!canAlert) { w.reset(); continue; }
        if (!w.update(tr, vw)) continue;
        if (!this.frontCar.isCandidate(b, vw, vh) || this.frontCar.corridorWeight(b, vw, vh) < 0.8) continue;
        // 後面的車開走不算：前車還停在那裡
        if (target && tr.id !== target.id && target.lastBox.w > b.w * 1.3) continue;
        const vetoed = mon.state === 'armed' && mon.tracking && iou(mon.box, b) > 0.2
          && mon.d < 0.5 * mon.thr;
        if (!vetoed) depart();
      }
      for (const id of this.widthWatch.keys()) if (!alive.has(id)) this.widthWatch.delete(id);
    }

    // ---- 4.6) 剎車燈 ----
    // 燈區是「框的固定比例」，所以只在框可信時分析：逐幀追蹤框優先，其次新鮮偵測框。
    let brakeRes = null;
    this.brakeStale = !!target && !targetFresh && !liveBox;
    if (this.enableCarDepart && target && !this.brakeStale) {
      const gap = 1000 / cfg.brakeLight.hz;
      if (now - this.lastBrakeTs >= gap) {
        const dtMs = this.lastBrakeTs ? now - this.lastBrakeTs : gap;
        this.lastBrakeTs = now;
        brakeRes = this.brake.update(source, liveBox || newBox, now);
        this._noteLamp(target.id, brakeRes, dtMs);
        // 只有確認前車「停著」時，剎車燈的變化才與起步有關
        if (mon.state === 'armed' && canAlert) {
          if (brakeRes.released && cfg.brakeLight.alertOnRelease) {
            events.push({ type: 'release', text: '🟠 前車鬆開剎車，準備起步', kind: 'release' });
          }
          // 自排車打檔必須踩剎車 → 起步前兆，但領先太久，預設無聲
          if (brakeRes.pressed) {
            events.push({
              type: 'ready', kind: 'ready',
              text: '⏸ 前車踩下剎車（可能正在打檔）',
              silent: !cfg.brakeLight.chmsl.alertOnPress,
            });
          }
        }
      }
    }

    // ---- 5) 紅綠燈 ----
    let lightInfo = null;
    if (this.enableTrafficLight) {
      const minGap = 1000 / cfg.loop.lightHz;
      if (now - this.lastLightTs >= minGap) {
        this.lastLightTs = now;
        lightInfo = this.light.update(source, lightTracks, vw, vh, now, canAlert);
        if (lightInfo.fired) events.push({ type: 'green', text: '🟢 綠燈了！起步！', kind: 'green' });
      }
    }

    this.lastTickTs = now;

    return {
      events,
      hud: {
        ego: this.ego.state,
        egoSource: this.ego.source,
        bgExpZ: this.visEvidence ? this.visEvidence.bgExpZ : null,
        bgInvTtc: this.visEvidence ? this.visEvidence.bgInvTtc : null,
        egoLabel: this.ego.label,
        canAlert,
        assumeStill: this.assumeStill,
        speed: this.ego.speed,
        target: target ? { id: target.id, box: liveBox || newBox, score: target.score } : null,
        pinnedId: this.pinnedId,
        tracks: this.tracker.tracks.map((t) => ({
          id: t.id, classId: t.classId,
          box: liveBox && t.id === target.id ? liveBox : t.boxAt(now),
          confirmed: t.confirmed, score: t.score,
          // 「還沒被新的偵測更新」的門檻要跟**實際量到的**偵測週期綁在一起。
          // 寫死 60ms 會讓每個框永遠是虛線；用設定的 detectHz 也一樣 ——
          // 推論比 8Hz 慢的時候（384 模型不存在、退回 640px 就是這種情形），
          // 每個框還是永遠虛線，等於這個指示燈壞掉。
          coasting: now - t.lastSeenTs > this.freshWindowMs && !(liveBox && t.id === target.id),
        })),
        horizon: this.frontCar.horizon,
        laneCenterX: this.frontCar.laneCenterX,
        egoRegions: this.frontCar.egoRegions,
        corridor: this._corridorPoly(vw, vh),
        departure: mon.status(),
        measured,
        brake: brakeRes,
        brakeState: this.brake.state,
        brakePrimed: this.brake.primed(now),
        brakeDetail: this.brake.lastDetail,
        brakeStale: this.brakeStale,
        detIntervalMs: this.detIntervalMs,
        brakeCfg: cfg.brakeLight,
        // 判定「熄滅」靠的是「位準 / 峰值」這個比值，所以峰值與門檻要一起給 UI
        // 第三剎車燈：可用時它就是權威判據（落差 70 倍 vs 外側燈的 1.5 倍）
        brakeChmsl: brakeRes && brakeRes.chmsl ? brakeRes.chmsl : null,
        brakeChmslState: this.brake.chState,
        brakeChmslUsable: this.brake.chUsable,
        brakeChmslVal: this.brake.chVal,
        brakeChmslPeak: this.brake.chPeak,
        brakeChmslFar: this.brake.chFar,
        brakeChmslFound: !!this.brake.chPos,
        brakePressed: this.brake.pressed(now),
        brakePeak: Math.min(this.brake.peakL, this.brake.peakR),
        brakeLevel: Math.min(this.brake.levelL, this.brake.levelR),
        brakeBlinking: this.brake.blinking,
        brakeOffRatio: cfg.brakeLight.offRatio,
        light: lightInfo,
        lightColor: this.light.lastColor,
        imuCalibrated: this.imu ? this.imu.calibrated : false,
        imuQuality: this.imu ? this.imu.calibX.quality : 0,
        stats: this.stats,
        trackerStats: this.tracker.stats,
      },
    };
  }

  /** 累積「這個框被觀察了多久、期間有沒有出現剎車燈」 */
  _noteLamp(id, res, dtMs) {
    if (!res || !res.usable) return;          // 過曝/裁切失敗不算證據
    let e = this.lampEvidence.get(id);
    if (!e) { e = { ms: 0, everOn: false }; this.lampEvidence.set(id, e); }
    e.ms += dtMs;
    if (res.everOn) e.everOn = true;
    // 只保留還活著的 track，避免長時間行駛後 Map 無限成長
    if (this.lampEvidence.size > 32) {
      const alive = new Set(this.tracker.tracks.map((t) => t.id));
      for (const k of this.lampEvidence.keys()) if (!alive.has(k)) this.lampEvidence.delete(k);
    }
  }

  /**
   * 剎車燈的正向證據加權：**只加分，不扣分**。
   * 只有被選中的目標會被分析，所以「扣分」會變成自我毀滅的迴路
   * （被選中者是唯一會被扣分的 → 一扣分就輸給沒被分析過的競爭者 → 震盪）。
   * 加分則讓同樣的不對稱變成穩定性：已確認有尾燈的目標更難被搶走。
   */
  _lampWeight(id) {
    const e = this.lampEvidence.get(id);
    return e && e.everOn ? this.cfg.frontCar.plausibility.lampBonus : 1;
  }

  _corridorPoly(vw, vh) {
    const fc = this.frontCar;
    const pts = [];
    for (let i = 0; i <= 8; i++) {
      const yr = fc.horizon + (1 - fc.horizon) * (i / 8);
      const hw = fc.halfWidthAt(yr, vh / vw);
      pts.push({ yr, left: fc.laneCenterX - hw, right: fc.laneCenterX + hw });
    }
    return pts;
  }

  debugLines() {
    const l = [];
    l.push(this.ego.debugLine());
    l.push(this.frontCar.debugLine());
    const st = this.stats;
    l.push(`target 新鮮 ${st.targetTicks ? (st.targetFresh / st.targetTicks * 100).toFixed(0) : '--'}%`
      + ` 換車 ${st.targetChanges} 次`);
    const ts2 = this.tracker.stats;
    l.push(`高分框 ${ts2.dets} → 配對 ${ts2.matched} 新建 ${ts2.created} 淘汰 ${ts2.dropped}`
      + `｜低分框 ${ts2.detsLow} → 救回 ${ts2.recoveredLow}`);
    l.push(this.monitor.debugLine());
    l.push(this.brake.debugLine());
    const bz = this.visEvidence && this.visEvidence.bgExpZ;
    const bv = this.visEvidence && this.visEvidence.bgInvTtc;
    l.push(`bgExpZ=${bz === null || bz === undefined ? '--' : bz.toFixed(1)}`
      + ` bg1/TTC=${bv === null || bv === undefined ? '--' : bv.toFixed(3)}`
      + `（背景逼近 >${this.cfg.ego.visualStaticInvTtc}/s 才算行駛中）`);
    l.push(`imu cal=${this.imu?.calibrated ? 'Y' : 'N'} q=${(this.imu?.calibX.quality || 0).toFixed(2)}`);
    l.push(this.light.debugLine());
    return l;
  }
}

export { EgoState };
