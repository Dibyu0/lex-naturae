/**
 * Thermodynamics lab — statistical estimators (DOM-free, shared with the headless check).
 */
import type { ThermoEngine } from './engine';

/** 2D Maxwell–Boltzmann speed density for mass m at temperature T */
export function mb2d(v: number, m: number, T: number): number {
  if (v < 0 || T <= 0) return 0;
  const a = m / T;
  return a * v * Math.exp(-0.5 * a * v * v);
}

/**
 * Speed histogram of the small particles (probability density per unit speed).
 * Returns the number of particles counted.
 */
export function speedHistogram(e: ThermoEngine, bins: Float64Array, vmax: number): number {
  bins.fill(0);
  const nb = bins.length;
  const k = nb / vmax;
  let cnt = 0;
  for (let i = 0; i < e.n; i++) {
    if (e.big[i]) continue;
    const v = Math.sqrt(e.vx[i] * e.vx[i] + e.vy[i] * e.vy[i]);
    cnt++;
    const b = Math.floor(v * k);
    if (b < nb) bins[b]++;
  }
  if (cnt) {
    const norm = 1 / (cnt * (vmax / nb));
    for (let b = 0; b < nb; b++) bins[b] *= norm;
  }
  return cnt;
}

/**
 * Boltzmann H-function H = ∫ f ln f d²u of the (isotropic) velocity distribution,
 * estimated from a histogram of the mass-scaled speed u = v√m (so species of
 * different mass share one distribution). The equilibrium value at temperature T
 * is H_eq = −ln(2πT) − 1, i.e. S/Nk = −H = 1 + ln(2πT).
 */
export function hFunction(e: ThermoEngine, scratch: Float64Array, umax: number): number {
  scratch.fill(0);
  const nb = scratch.length;
  const du = umax / nb;
  let cnt = 0;
  for (let i = 0; i < e.n; i++) {
    if (e.big[i]) continue;
    const u = Math.sqrt(e.m[i] * (e.vx[i] * e.vx[i] + e.vy[i] * e.vy[i]));
    cnt++;
    const b = Math.floor(u / du);
    if (b < nb) scratch[b]++;
  }
  if (!cnt) return 0;
  let H = 0;
  for (let b = 0; b < nb; b++) {
    const p = scratch[b] / cnt;
    if (p <= 0) continue;
    const uc = (b + 0.5) * du;
    H += p * Math.log(p / (2 * Math.PI * uc * du));
  }
  return H;
}

export const hEquilibrium = (T: number) => -Math.log(2 * Math.PI * Math.max(T, 1e-12)) - 1;

/** Kolmogorov–Smirnov distance of the mass-scaled speeds from the 2D MB CDF 1 − exp(−u²/2T) */
export function ksStatistic(e: ThermoEngine, T: number): { D: number; n: number } {
  const us: number[] = [];
  for (let i = 0; i < e.n; i++) {
    if (e.big[i]) continue;
    us.push(e.m[i] * (e.vx[i] * e.vx[i] + e.vy[i] * e.vy[i]));
  }
  us.sort((a, b) => a - b);
  const n = us.length;
  let D = 0;
  for (let k = 0; k < n; k++) {
    const F = 1 - Math.exp(-us[k] / (2 * T));
    D = Math.max(D, Math.abs(F - k / n), Math.abs(F - (k + 1) / n));
  }
  return { D, n };
}

/** Pearson χ² of the mass-scaled speed histogram vs MB (bins with expectation ≥ 5) */
export function chiSquare(e: ThermoEngine, T: number, nb = 30): { chi2: number; dof: number } {
  const umax = 4 * Math.sqrt(T);
  const obs = new Float64Array(nb + 1);
  let n = 0;
  for (let i = 0; i < e.n; i++) {
    if (e.big[i]) continue;
    const u = Math.sqrt(e.m[i] * (e.vx[i] * e.vx[i] + e.vy[i] * e.vy[i]));
    const b = Math.min(nb, Math.floor((u / umax) * nb));
    obs[b]++;
    n++;
  }
  let chi2 = 0, dof = -1;
  const F = (u: number) => 1 - Math.exp((-u * u) / (2 * T));
  for (let b = 0; b <= nb; b++) {
    const lo = (b * umax) / nb, hi = b === nb ? Infinity : ((b + 1) * umax) / nb;
    const ex = n * ((hi === Infinity ? 1 : F(hi)) - F(lo));
    if (ex < 5) continue;
    chi2 += ((obs[b] - ex) * (obs[b] - ex)) / ex;
    dof++;
  }
  return { chi2, dof };
}

/** Henderson equation of state for hard disks, packing fraction η */
export function hendersonZ(eta: number): number {
  const e = Math.min(eta, 0.9);
  return (1 + (e * e) / 8) / ((1 - e) * (1 - e));
}

/** contact value of the hard-disk pair correlation (Henderson) — Enskog collision factor */
export function contactG(eta: number): number {
  const e = Math.min(eta, 0.9);
  return (1 - (7 * e) / 16) / ((1 - e) * (1 - e));
}

/** packing fraction of the small disks */
export function packing(e: ThermoEngine): number {
  let a = 0;
  for (let i = 0; i < e.n; i++) if (!e.big[i]) a += Math.PI * e.r[i] * e.r[i];
  return a / Math.max(1e-9, e.boxArea());
}

/** Mean-squared displacement with averaging over all time origins. */
export class MSDTracker {
  readonly cap: number;
  private xs: Float64Array;
  private ys: Float64Array;
  private head = 0;
  count = 0;
  private acc = 0;
  readonly dtS: number;
  constructor(cap = 4000, dtS = 0.25) {
    this.cap = cap;
    this.dtS = dtS;
    this.xs = new Float64Array(cap);
    this.ys = new Float64Array(cap);
  }
  reset() {
    this.head = 0;
    this.count = 0;
    this.acc = 0;
  }
  push(simDt: number, x: number, y: number) {
    this.acc += simDt;
    while (this.acc >= this.dtS) {
      this.acc -= this.dtS;
      this.xs[this.head] = x;
      this.ys[this.head] = y;
      this.head = (this.head + 1) % this.cap;
      if (this.count < this.cap) this.count++;
    }
  }
  /** fills outT/outM with lags 0..maxLag (in samples); returns number of points */
  compute(maxLag: number, outT: Float64Array, outM: Float64Array): number {
    const n = this.count;
    const L = Math.min(maxLag, n - 1, outT.length - 1);
    if (L < 1) return 0;
    const base = (this.head - n + this.cap) % this.cap;
    const xs = this.xs, ys = this.ys, cap = this.cap;
    for (let lag = 0; lag <= L; lag++) {
      let s = 0;
      const m = n - lag;
      for (let k = 0; k < m; k++) {
        const a = (base + k) % cap, b = (base + k + lag) % cap;
        const dx = xs[b] - xs[a], dy = ys[b] - ys[a];
        s += dx * dx + dy * dy;
      }
      outT[lag] = lag * this.dtS;
      outM[lag] = s / m;
    }
    return L + 1;
  }
}

/** least-squares line y = a + b x over points with x ≥ xmin */
export function linFit(xs: ArrayLike<number>, ys: ArrayLike<number>, n: number, xmin: number): { a: number; b: number } {
  let sx = 0, sy = 0, sxx = 0, sxy = 0, k = 0;
  for (let i = 0; i < n; i++) {
    const x = xs[i];
    if (x < xmin) continue;
    const y = ys[i];
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
    k++;
  }
  if (k < 2) return { a: 0, b: 0 };
  const d = k * sxx - sx * sx;
  if (Math.abs(d) < 1e-12) return { a: sy / k, b: 0 };
  const b = (k * sxy - sx * sy) / d;
  return { a: (sy - b * sx) / k, b };
}

/**
 * Coarse-grained entropy of mixing on a gx×gy grid, normalised by its maximum
 * N ln 2 (two species). 0 = fully segregated, 1 = perfectly mixed.
 */
export function mixingEntropy(e: ThermoEngine, gx: number, gy: number, counts: Float64Array): number {
  const nc = gx * gy;
  counts.fill(0, 0, nc * 2);
  const xr = e.xRight(), H = e.H;
  let N = 0;
  for (let i = 0; i < e.n; i++) {
    if (e.big[i]) continue;
    const s = e.sp[i] > 0 ? 1 : 0;
    const cx = Math.min(gx - 1, Math.max(0, Math.floor((e.x[i] / xr) * gx)));
    const cy = Math.min(gy - 1, Math.max(0, Math.floor((e.y[i] / H) * gy)));
    counts[(cy * gx + cx) * 2 + s]++;
    N++;
  }
  if (!N) return 0;
  let S = 0;
  for (let c = 0; c < nc; c++) {
    const a = counts[2 * c], b = counts[2 * c + 1], t = a + b;
    if (a > 0) S -= a * Math.log(a / t);
    if (b > 0) S -= b * Math.log(b / t);
  }
  return S / (N * Math.LN2);
}

/** temperature (flow-free kinetic) and number of particles in nb slabs along x */
export function profileX(e: ThermoEngine, x0: number, x1: number, outKE: Float64Array, outN: Float64Array) {
  const nb = outKE.length;
  outKE.fill(0);
  outN.fill(0);
  const k = nb / (x1 - x0);
  for (let i = 0; i < e.n; i++) {
    if (e.big[i]) continue;
    const b = Math.floor((e.x[i] - x0) * k);
    if (b < 0 || b >= nb) continue;
    outKE[b] += 0.5 * e.m[i] * (e.vx[i] * e.vx[i] + e.vy[i] * e.vy[i]);
    outN[b]++;
  }
}

/** counts per height slab for one species */
export function profileY(e: ThermoEngine, species: number, out: Float64Array) {
  const nb = out.length;
  out.fill(0);
  const k = nb / e.H;
  for (let i = 0; i < e.n; i++) {
    if (e.big[i] || e.sp[i] !== species) continue;
    const b = Math.floor(e.y[i] * k);
    if (b >= 0 && b < nb) out[b]++;
  }
}

export interface ChamberStats {
  nL: number;
  nR: number;
  keL: number;
  keR: number;
  nLs: number[];
  nRs: number[];
}

/** populations and kinetic energies left/right of the partition */
export function chambers(e: ThermoEngine, nSpecies: number, out: ChamberStats): ChamberStats {
  out.nL = out.nR = out.keL = out.keR = 0;
  for (let s = 0; s < nSpecies; s++) out.nLs[s] = out.nRs[s] = 0;
  const px = e.partX;
  for (let i = 0; i < e.n; i++) {
    if (e.big[i]) continue;
    const ke = 0.5 * e.m[i] * (e.vx[i] * e.vx[i] + e.vy[i] * e.vy[i]);
    const s = e.sp[i];
    if (e.x[i] < px) {
      out.nL++;
      out.keL += ke;
      if (s < nSpecies) out.nLs[s]++;
    } else {
      out.nR++;
      out.keR += ke;
      if (s < nSpecies) out.nRs[s]++;
    }
  }
  return out;
}

/** local density and flow-subtracted temperature inside an axis-aligned rectangle */
export function probeRect(e: ThermoEngine, x0: number, y0: number, x1: number, y1: number) {
  let n = 0, px = 0, py = 0, M = 0, ke = 0;
  const ax = Math.min(x0, x1), bx = Math.max(x0, x1), ay = Math.min(y0, y1), by = Math.max(y0, y1);
  for (let i = 0; i < e.n; i++) {
    const x = e.x[i], y = e.y[i];
    if (x < ax || x > bx || y < ay || y > by) continue;
    const m = e.m[i];
    n++;
    px += m * e.vx[i];
    py += m * e.vy[i];
    M += m;
    ke += 0.5 * m * (e.vx[i] * e.vx[i] + e.vy[i] * e.vy[i]);
  }
  const area = Math.max(1e-9, (bx - ax) * (by - ay));
  const keFlow = M > 0 ? (0.5 * (px * px + py * py)) / M : 0;
  const T = n > 1 ? (ke - keFlow) / (n - 1) : NaN;
  return { n, density: n / area, T, ux: M > 0 ? px / M : 0, uy: M > 0 ? py / M : 0, area };
}
