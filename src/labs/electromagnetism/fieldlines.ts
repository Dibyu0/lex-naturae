/**
 * Electric field-line tracer (DOM-free).
 *
 * Lines are integrated along the unit field direction (arc-length parametrisation)
 * with an adaptive RK4: the step scales with the distance to the nearest source and
 * is halved until the direction turns by less than ~0.2 rad per step.
 *
 * Seeding follows Gauss's law: the number of lines leaving a point charge is
 * proportional to |q|; lines leaving a charged plate are distributed by the local
 * outward flux on each face. Lines end on negative charges/plates; negative
 * sources that are under-served (e.g. when the net charge is negative) get the
 * missing lines traced backwards into the largest angular gaps.
 */
import type { World } from './engine';

export interface FieldLine {
  pts: Float32Array;
  n: number;
  /** total arc length (world units) */
  len: number;
}

export interface TraceOptions {
  bounds: [number, number, number, number];
  /** lines per unit charge */
  density: number;
  maxLines: number;
  /** total field-evaluation budget */
  maxEvals: number;
}

const STRIP_K = 1.0;

function cRad(q: number) {
  return 0.2 + 0.055 * Math.sqrt(Math.abs(q));
}

export function traceFieldLines(w: World, o: TraceOptions): FieldLine[] {
  const out: FieldLine[] = [];
  const f = new Float64Array(8);
  const [bx0, by0, bx1, by1] = o.bounds;
  const W = bx1 - bx0, H = by1 - by0;
  const mg = 0.6 * Math.max(W, H);
  const X0 = bx0 - mg, X1 = bx1 + mg, Y0 = by0 - mg, Y1 = by1 + mg;
  const hMax = Math.max(W, H) / 160;
  const hMin = Math.max(W, H) / 20000;
  const t = w.t;
  let evals = 0;
  const charges = w.charges;
  const strips = w.strips;
  const discs = w.discs;
  const tmp = new Float64Array(2);
  let dn = 1;

  const dir = (x: number, y: number, sgn: number): boolean => {
    evals++;
    w.fieldAt(x, y, 0, t, f, 0.0, null, false);
    const m = Math.hypot(f[0], f[1]);
    dn = f[6];
    if (!(m > 1e-12)) return false;
    tmp[0] = (sgn * f[0]) / m;
    tmp[1] = (sgn * f[1]) / m;
    return true;
  };

  const MAXP = 3000;
  const buf = new Float64Array(MAXP * 2);

  interface TraceResult {
    line: FieldLine | null;
    endCharge: number;
    endStrip: number;
    endX: number;
    endY: number;
  }

  const trace = (sx: number, sy: number, sgn: number): TraceResult => {
    let x = sx, y = sy, n = 0, len = 0;
    buf[0] = x;
    buf[1] = y;
    n = 1;
    let endCharge = -1, endStrip = -1;
    let h = hMax * 0.25;
    while (n < MAXP && evals < o.maxEvals) {
      if (!dir(x, y, sgn)) break;
      const k1x = tmp[0], k1y = tmp[1];
      h = Math.min(hMax, Math.max(hMin, 0.12 * dn), h * 2);
      let nx = 0, ny = 0, ok = false;
      for (let tries = 0; tries < 8; tries++) {
        if (!dir(x + 0.5 * h * k1x, y + 0.5 * h * k1y, sgn)) break;
        const k2x = tmp[0], k2y = tmp[1];
        if (!dir(x + 0.5 * h * k2x, y + 0.5 * h * k2y, sgn)) break;
        const k3x = tmp[0], k3y = tmp[1];
        if (!dir(x + h * k3x, y + h * k3y, sgn)) break;
        const k4x = tmp[0], k4y = tmp[1];
        const c = k1x * k4x + k1y * k4y;
        if (c < 0.98 && h > hMin * 2) {
          h *= 0.5;
          continue;
        }
        nx = x + (h / 6) * (k1x + 2 * k2x + 2 * k3x + k4x);
        ny = y + (h / 6) * (k1y + 2 * k2y + 2 * k3y + k4y);
        ok = true;
        break;
      }
      if (!ok) break;
      // plate termination: crossing a plate of the opposite sign
      let hitS = -1, hx = 0, hy = 0;
      for (let i = 0; i < strips.length; i++) {
        const s = strips[i];
        if (s.sigma * sgn >= 0) continue;
        const rx = nx - x, ry = ny - y, qx = s.x2 - s.x1, qy = s.y2 - s.y1;
        const den = rx * qy - ry * qx;
        if (Math.abs(den) < 1e-14) continue;
        const ax = s.x1 - x, ay = s.y1 - y;
        const tt = (ax * qy - ay * qx) / den, uu = (ax * ry - ay * rx) / den;
        if (tt >= 0 && tt <= 1 && uu >= 0 && uu <= 1) {
          hitS = i;
          hx = x + rx * tt;
          hy = y + ry * tt;
          break;
        }
      }
      if (hitS >= 0) {
        buf[n * 2] = hx;
        buf[n * 2 + 1] = hy;
        n++;
        len += Math.hypot(hx - x, hy - y);
        endStrip = hitS;
        x = hx;
        y = hy;
        break;
      }
      len += Math.hypot(nx - x, ny - y);
      x = nx;
      y = ny;
      buf[n * 2] = x;
      buf[n * 2 + 1] = y;
      n++;
      if (x < X0 || x > X1 || y < Y0 || y > Y1) break;
      // charge termination
      let hit = -1;
      for (let i = 0; i < charges.length; i++) {
        const c = charges[i];
        if (c.q * sgn >= 0) continue;
        const dx = x - c.x, dy = y - c.y;
        const r = cRad(c.q) * 0.55;
        if (dx * dx + dy * dy < r * r) {
          hit = i;
          break;
        }
      }
      if (hit >= 0) {
        endCharge = hit;
        const c = charges[hit];
        buf[n * 2] = c.x;
        buf[n * 2 + 1] = c.y;
        n++;
        break;
      }
      // background discs of the opposite sign absorb lines
      let inDisc = false;
      for (const d of discs) {
        if (d.rho * sgn >= 0) continue;
        const dx = x - d.x, dy = y - d.y;
        if (dx * dx + dy * dy < d.R * d.R * 0.8) inDisc = true;
      }
      if (inDisc) break;
    }
    if (n < 2) return { line: null, endCharge, endStrip, endX: x, endY: y };
    const pts = new Float32Array(n * 2);
    if (sgn > 0) for (let i = 0; i < n * 2; i++) pts[i] = buf[i];
    else
      for (let i = 0; i < n; i++) {
        pts[i * 2] = buf[(n - 1 - i) * 2];
        pts[i * 2 + 1] = buf[(n - 1 - i) * 2 + 1];
      }
    return { line: { pts, n, len }, endCharge, endStrip, endX: x, endY: y };
  };

  // expected line counts
  let total = 0;
  for (const c of charges) total += Math.abs(c.q) * o.density;
  for (const s of strips) total += Math.abs(s.sigma) * Math.hypot(s.x2 - s.x1, s.y2 - s.y1) * o.density * STRIP_K;
  const Eext = Math.hypot(w.extEx, w.extEy);
  const scale = total > o.maxLines ? o.maxLines / total : 1;
  const want = (q: number) => (Math.abs(q) < 0.02 ? 0 : Math.max(2, Math.round(Math.abs(q) * o.density * scale)));

  const arrivals: number[][] = charges.map(() => []);
  const stripArrivals: number[] = strips.map(() => 0);

  const record = (r: TraceResult) => {
    if (!r.line) return;
    out.push(r.line);
    if (r.endCharge >= 0) {
      const c = charges[r.endCharge];
      // arrival angle from the point just before the centre
      const L = r.line;
      const k = r.line === null ? 0 : Math.max(0, (L.n - 2) * 2);
      arrivals[r.endCharge].push(Math.atan2(L.pts[k + 1] - c.y, L.pts[k] - c.x));
    }
    if (r.endStrip >= 0) stripArrivals[r.endStrip]++;
  };

  const nearestOpp = (i: number) => {
    const c = charges[i];
    let best = 1e18, ang = 0;
    for (let j = 0; j < charges.length; j++) {
      const o2 = charges[j];
      if (o2.q * c.q >= 0) continue;
      const d = (o2.x - c.x) ** 2 + (o2.y - c.y) ** 2;
      if (d < best) {
        best = d;
        ang = Math.atan2(o2.y - c.y, o2.x - c.x);
      }
    }
    return ang;
  };

  // flux-weighted seeds along a strip face set
  const stripSeeds = (si: number, count: number, sgn: number): [number, number][] => {
    const s = strips[si];
    const L = Math.hypot(s.x2 - s.x1, s.y2 - s.y1) || 1e-9;
    const tx = (s.x2 - s.x1) / L, ty = (s.y2 - s.y1) / L;
    const nx = -ty, ny = tx;
    const M = 160;
    const delta = Math.max(0.03, L * 0.002);
    const pts: number[] = [];
    const wts: number[] = [];
    for (let side = -1; side <= 1; side += 2)
      for (let k = 0; k < M; k++) {
        const u = ((k + 0.5) / M) * L;
        const px = s.x1 + tx * u + side * nx * delta, py = s.y1 + ty * u + side * ny * delta;
        w.fieldAt(px, py, 0, t, f, 0, null, false);
        evals++;
        const fl = sgn * (f[0] * nx * side + f[1] * ny * side);
        pts.push(px, py);
        wts.push(Math.max(0, fl));
      }
    const tot = wts.reduce((a, b) => a + b, 0);
    const res: [number, number][] = [];
    if (!(tot > 0)) return res;
    let acc = 0, j = 0;
    for (let i = 0; i < wts.length && j < count; i++) {
      const next = acc + wts[i];
      while (j < count && ((j + 0.5) / count) * tot <= next) {
        res.push([pts[i * 2], pts[i * 2 + 1]]);
        j++;
      }
      acc = next;
    }
    return res;
  };

  // 1) positive point charges, forward
  for (let i = 0; i < charges.length; i++) {
    const c = charges[i];
    if (c.q <= 0) continue;
    const n = want(c.q);
    const rot = nearestOpp(i);
    const r0 = cRad(c.q) * 0.6;
    for (let k = 0; k < n; k++) {
      const a = rot + (Math.PI * 2 * (k + 0.5)) / n;
      record(trace(c.x + r0 * Math.cos(a), c.y + r0 * Math.sin(a), 1));
    }
  }
  // 2) positive plates, forward
  for (let i = 0; i < strips.length; i++) {
    const s = strips[i];
    if (s.sigma <= 0) continue;
    const n = Math.max(2, Math.round(Math.abs(s.sigma) * Math.hypot(s.x2 - s.x1, s.y2 - s.y1) * o.density * STRIP_K * scale));
    for (const [x, y] of stripSeeds(i, n, 1)) record(trace(x, y, 1));
  }
  // 3) uniform external field: seeds along the upwind edge
  if (Eext > 1e-9) {
    const ex = w.extEx / Eext, ey = w.extEy / Eext;
    const cx = (bx0 + bx1) / 2, cy = (by0 + by1) / 2;
    const R = 0.5 * Math.hypot(W, H) * 1.02;
    const spacing = Math.min(4, Math.max(0.35, 3.2 / (o.density * Math.sqrt(Eext / 2))));
    const nx = -ey, ny = ex;
    for (let s = -R + ((R * 2) % spacing) / 2; s <= R; s += spacing) {
      const x = cx - ex * R + nx * s, y = cy - ey * R + ny * s;
      record(trace(x, y, 1));
    }
  }
  // 4) negative point charges: fill missing lines backwards into the largest gaps
  for (let i = 0; i < charges.length; i++) {
    const c = charges[i];
    if (c.q >= 0) continue;
    const n = want(c.q);
    const arr = arrivals[i].slice().sort((a, b) => a - b);
    let need = n - arr.length;
    if (need <= 0) continue;
    const r0 = cRad(c.q) * 0.6;
    const seeds: number[] = [];
    if (arr.length === 0) {
      const rot = nearestOpp(i);
      for (let k = 0; k < need; k++) seeds.push(rot + (Math.PI * 2 * (k + 0.5)) / need);
    } else {
      const angs = arr.slice();
      while (need-- > 0) {
        angs.sort((a, b) => a - b);
        let gi = 0, gmax = -1;
        for (let k = 0; k < angs.length; k++) {
          const a0 = angs[k], a1 = k + 1 < angs.length ? angs[k + 1] : angs[0] + Math.PI * 2;
          if (a1 - a0 > gmax) {
            gmax = a1 - a0;
            gi = k;
          }
        }
        const a = angs[gi] + gmax / 2;
        angs.push(a > Math.PI ? a - Math.PI * 2 : a);
        seeds.push(a);
      }
    }
    for (const a of seeds) record(trace(c.x + r0 * Math.cos(a), c.y + r0 * Math.sin(a), -1));
  }
  // 5) under-served negative plates
  for (let i = 0; i < strips.length; i++) {
    const s = strips[i];
    if (s.sigma >= 0) continue;
    const n = Math.max(2, Math.round(Math.abs(s.sigma) * Math.hypot(s.x2 - s.x1, s.y2 - s.y1) * o.density * STRIP_K * scale));
    if (stripArrivals[i] >= 0.5 * n) continue;
    for (const [x, y] of stripSeeds(i, n - stripArrivals[i], -1)) record(trace(x, y, -1));
  }
  return out;
}
