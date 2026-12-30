// =============================================
// 穩健相似變換擬合（平移 + 旋轉 + 等向尺度）
// =============================================
// 先用固定種子的 RANSAC 找一致集合，再對內點做閉式最小平方（Procrustes）。
//
// 為什麼不能只用「全部點最小平方 → MAD 剔除」：機車從前車前面穿過時，
// 可能有四成的點黏在機車上往旁邊跑，初始解已經被拉歪，MAD 也跟著變大，
// 剔除不掉任何東西。RANSAC 只要求「過半的點在同一台剛體上」。
// 種子固定 → 結果決定性 → 離線評測可重現。
//
// 座標慣例：q = M·p + t，M = [[a, b], [−b, a]]，s = hypot(a, b)

function lsq(p, q, use, n) {
  let k = 0, px = 0, py = 0, qx = 0, qy = 0;
  for (let i = 0; i < n; i++) {
    if (!use[i]) continue;
    px += p[i * 2]; py += p[i * 2 + 1]; qx += q[i * 2]; qy += q[i * 2 + 1]; k++;
  }
  if (k < 3) return null;
  px /= k; py /= k; qx /= k; qy /= k;
  let dot = 0, cross = 0, den = 0;
  for (let i = 0; i < n; i++) {
    if (!use[i]) continue;
    const ax = p[i * 2] - px, ay = p[i * 2 + 1] - py;
    const bx = q[i * 2] - qx, by = q[i * 2 + 1] - qy;
    dot += ax * bx + ay * by; cross += ax * by - ay * bx; den += ax * ax + ay * ay;
  }
  if (!(den > 1e-9)) return null;
  const a = dot / den, b = -cross / den;
  return { a, b, tx: qx - (a * px + b * py), ty: qy - (-b * px + a * py), cx: px, cy: py, k, den };
}

/**
 * @param prev,next  [x0,y0,x1,y1,...]
 * @param tolPx      內點容差（px）
 * @returns { a,b,tx,ty,s,theta,sigmaS,sigmaResid,n,nIn,inlierRatio,centroid,inlier,apply } 或 null
 */
export function fitSimilarity(prev, next, { tolPx = 1.5, iters = 80 } = {}) {
  const n = prev.length >> 1;
  if (n < 4) return null;
  let seed = 12345;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  const tol2 = tolPx * tolPx;
  const inlier = new Uint8Array(n);
  let bestN = 0, bestA = 1, bestB = 0, bestTx = 0, bestTy = 0;

  for (let it = 0; it < iters; it++) {
    const i = (rnd() * n) | 0;
    let j = (rnd() * n) | 0;
    if (i === j) j = (j + 1) % n;
    const ax = prev[j * 2] - prev[i * 2], ay = prev[j * 2 + 1] - prev[i * 2 + 1];
    const d2 = ax * ax + ay * ay;
    if (d2 < 100) continue;                       // 兩點太近 → 尺度沒有約束力
    const bx = next[j * 2] - next[i * 2], by = next[j * 2 + 1] - next[i * 2 + 1];
    const a = (ax * bx + ay * by) / d2, b = -(ax * by - ay * bx) / d2;
    const s = Math.hypot(a, b);
    if (s < 0.4 || s > 2.5) continue;
    const tx = next[i * 2] - (a * prev[i * 2] + b * prev[i * 2 + 1]);
    const ty = next[i * 2 + 1] - (-b * prev[i * 2] + a * prev[i * 2 + 1]);
    let c = 0;
    for (let k = 0; k < n; k++) {
      const x = prev[k * 2], y = prev[k * 2 + 1];
      const ex = next[k * 2] - (a * x + b * y + tx), ey = next[k * 2 + 1] - (-b * x + a * y + ty);
      if (ex * ex + ey * ey <= tol2) c++;
    }
    if (c > bestN) { bestN = c; bestA = a; bestB = b; bestTx = tx; bestTy = ty; }
  }
  if (bestN < 4) return null;

  // 內點 → 最小平方，再用新解重選一次內點
  let m = { a: bestA, b: bestB, tx: bestTx, ty: bestTy };
  let ss = 0, nIn = 0;
  for (let round = 0; round < 3; round++) {
    ss = 0; nIn = 0;
    for (let k = 0; k < n; k++) {
      const x = prev[k * 2], y = prev[k * 2 + 1];
      const ex = next[k * 2] - (m.a * x + m.b * y + m.tx);
      const ey = next[k * 2 + 1] - (-m.b * x + m.a * y + m.ty);
      const e2 = ex * ex + ey * ey;
      inlier[k] = e2 <= tol2 ? 1 : 0;
      if (inlier[k]) { ss += e2; nIn++; }
    }
    if (round === 2) break;
    const r = lsq(prev, next, inlier, n);
    if (!r) return null;
    m = r;
  }
  if (nIn < 4 || !m.den) return null;
  const s = Math.hypot(m.a, m.b);
  if (!(s > 0.4 && s < 2.5)) return null;
  // 每軸殘差 σ（2n 個觀測、4 個參數），下限 0.03px 避免宣稱無限精確
  const sigmaResid = Math.max(Math.sqrt(ss / Math.max(2 * nIn - 4, 1)), 0.03);
  const { a, b, tx, ty } = m;
  return {
    a, b, tx, ty, s, theta: Math.atan2(-b, a),
    sigmaResid, sigmaS: sigmaResid / Math.sqrt(m.den),
    n, nIn, inlierRatio: nIn / n, inlier,
    centroid: { x: m.cx, y: m.cy },
    apply: (x, y) => ({ x: a * x + b * y + tx, y: -b * x + a * y + ty }),
  };
}
