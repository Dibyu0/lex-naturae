/**
 * Oscillators & Chaos — exact equations of motion and integrators.
 *
 * DOM-free and import-free so it runs headless under Node (type stripping):
 *   node src/labs/chaos/chaos.check.ts
 *
 * Every system's EOM is derived from its Lagrangian L = T − V (generalised
 * coordinates noted per system). Angles are measured from the downward vertical,
 * world y points up, pivots sit at the origin unless stated otherwise.
 */

export type Deriv = (t: number, y: Float64Array, out: Float64Array) => void;
export type Method = 'gl4' | 'rk4' | 'euler';

const TAU = Math.PI * 2;
export const wrapPi = (a: number) => a - TAU * Math.floor((a + Math.PI) / TAU);

// ════════════════════════════════════════════════════════════════════ integrators

/**
 * Fixed-step integrators on a preallocated workspace (no allocation per step).
 * gl4 = 2-stage Gauss–Legendre collocation (implicit, order 4, symplectic and
 * time-reversible): for Hamiltonian systems the energy error stays bounded
 * instead of drifting. Stages are solved by fixed-point iteration to ~1e-15.
 */
export class Integrator {
  readonly n: number;
  private k1: Float64Array;
  private k2: Float64Array;
  private k3: Float64Array;
  private k4: Float64Array;
  private tmp: Float64Array;
  private y2: Float64Array;
  /** fixed-point iterations used by the last gl4 step */
  iters = 0;

  constructor(n: number) {
    this.n = n;
    this.k1 = new Float64Array(n);
    this.k2 = new Float64Array(n);
    this.k3 = new Float64Array(n);
    this.k4 = new Float64Array(n);
    this.tmp = new Float64Array(n);
    this.y2 = new Float64Array(n);
  }

  step(method: Method, f: Deriv, t: number, y: Float64Array, h: number) {
    if (method === 'gl4') this.gl4(f, t, y, h);
    else if (method === 'rk4') this.rk4(f, t, y, h);
    else this.euler(f, t, y, h);
  }

  euler(f: Deriv, t: number, y: Float64Array, h: number) {
    const { n, k1 } = this;
    f(t, y, k1);
    for (let i = 0; i < n; i++) y[i] += h * k1[i];
  }

  rk4(f: Deriv, t: number, y: Float64Array, h: number) {
    const { n, k1, k2, k3, k4, tmp } = this;
    f(t, y, k1);
    for (let i = 0; i < n; i++) tmp[i] = y[i] + 0.5 * h * k1[i];
    f(t + 0.5 * h, tmp, k2);
    for (let i = 0; i < n; i++) tmp[i] = y[i] + 0.5 * h * k2[i];
    f(t + 0.5 * h, tmp, k3);
    for (let i = 0; i < n; i++) tmp[i] = y[i] + h * k3[i];
    f(t + h, tmp, k4);
    for (let i = 0; i < n; i++) y[i] += (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
  }

  gl4(f: Deriv, t: number, y: Float64Array, h: number) {
    const { n, k1: K1, k2: K2, k3: N1, k4: N2, tmp: Y1, y2: Y2 } = this;
    const s = Math.sqrt(3) / 6;
    const a11 = 0.25, a12 = 0.25 - s, a21 = 0.25 + s, a22 = 0.25;
    const c1 = 0.5 - s, c2 = 0.5 + s;
    f(t, y, K1);
    for (let i = 0; i < n; i++) K2[i] = K1[i];
    let it = 0;
    for (; it < 40; it++) {
      for (let i = 0; i < n; i++) {
        Y1[i] = y[i] + h * (a11 * K1[i] + a12 * K2[i]);
        Y2[i] = y[i] + h * (a21 * K1[i] + a22 * K2[i]);
      }
      f(t + c1 * h, Y1, N1);
      f(t + c2 * h, Y2, N2);
      let diff = 0, scale = 1e-300;
      for (let i = 0; i < n; i++) {
        const d1 = Math.abs(N1[i] - K1[i]), d2 = Math.abs(N2[i] - K2[i]);
        if (d1 > diff) diff = d1;
        if (d2 > diff) diff = d2;
        const m = Math.abs(N1[i]);
        if (m > scale) scale = m;
        K1[i] = N1[i];
        K2[i] = N2[i];
      }
      if (diff <= 2e-16 * scale + 1e-300) break;
    }
    this.iters = it + 1;
    for (let i = 0; i < n; i++) y[i] += 0.5 * h * (K1[i] + K2[i]);
  }
}

/**
 * Benettin's method for the largest Lyapunov exponent with a shadow trajectory:
 * after every renormalisation interval the separation d is measured, ln(d/d0)
 * accumulated and the shadow pulled back to distance d0 along the same direction.
 * `angular` marks components that are angles (differences wrapped to (−π, π]).
 */
export class Lyapunov {
  readonly d0: number;
  sum = 0;
  time = 0;
  private angular: boolean[];
  constructor(d0: number, angular: boolean[]) {
    this.d0 = d0;
    this.angular = angular;
  }
  reset() {
    this.sum = 0;
    this.time = 0;
  }
  /** set shadow = y + d0 · (unit vector along component 0) */
  seed(y: Float64Array, ys: Float64Array) {
    ys.set(y);
    ys[0] += this.d0;
  }
  distance(y: Float64Array, ys: Float64Array): number {
    let s = 0;
    for (let i = 0; i < y.length; i++) {
      const d = this.angular[i] ? wrapPi(ys[i] - y[i]) : ys[i] - y[i];
      s += d * d;
    }
    return Math.sqrt(s);
  }
  /** call after advancing both trajectories by `dt` */
  renormalize(y: Float64Array, ys: Float64Array, dt: number) {
    const d = this.distance(y, ys);
    this.time += dt;
    if (!(d > 0) || !Number.isFinite(d)) {
      this.seed(y, ys);
      return;
    }
    this.sum += Math.log(d / this.d0);
    const k = this.d0 / d;
    for (let i = 0; i < y.length; i++) {
      const dd = this.angular[i] ? wrapPi(ys[i] - y[i]) : ys[i] - y[i];
      ys[i] = y[i] + dd * k;
    }
  }
  get lambda() {
    return this.time > 0 ? this.sum / this.time : NaN;
  }
}

// ════════════════════════════════════════════════════════════════ double pendulum

/**
 * Double pendulum, point masses on massless rods. q = (θ1, θ2).
 *   T = ½(m1+m2)L1²θ̇1² + ½m2L2²θ̇2² + m2L1L2θ̇1θ̇2 cos(θ1−θ2)
 *   V = −(m1+m2)gL1 cos θ1 − m2gL2 cos θ2
 * Euler–Lagrange gives M(q) q̈ = f(q, q̇); M is solved exactly (2×2).
 * Joint friction b: torque −bθ̇1 at the pivot and −b(θ̇2−θ̇1) at the elbow.
 */
export interface DPParams {
  m1: number;
  m2: number;
  L1: number;
  L2: number;
  g: number;
  b: number;
}

let ACC1 = 0, ACC2 = 0;
function dpAcc(P: DPParams, t1: number, t2: number, w1: number, w2: number) {
  const { m1, m2, L1, L2, g, b } = P;
  const d = t1 - t2;
  const c = Math.cos(d), s = Math.sin(d);
  const M11 = (m1 + m2) * L1 * L1, M12 = m2 * L1 * L2 * c, M22 = m2 * L2 * L2;
  const rel = w2 - w1;
  const f1 = -m2 * L1 * L2 * w2 * w2 * s - (m1 + m2) * g * L1 * Math.sin(t1) - b * w1 + b * rel;
  const f2 = m2 * L1 * L2 * w1 * w1 * s - m2 * g * L2 * Math.sin(t2) - b * rel;
  const det = M11 * M22 - M12 * M12;
  ACC1 = (M22 * f1 - M12 * f2) / det;
  ACC2 = (M11 * f2 - M12 * f1) / det;
}

export function dpDeriv(P: DPParams): Deriv {
  return (_t, y, out) => {
    dpAcc(P, y[0], y[1], y[2], y[3]);
    out[0] = y[2];
    out[1] = y[3];
    out[2] = ACC1;
    out[3] = ACC2;
  };
}

export function dpEnergy(P: DPParams, t1: number, t2: number, w1: number, w2: number): { T: number; V: number } {
  const { m1, m2, L1, L2, g } = P;
  const T = 0.5 * (m1 + m2) * L1 * L1 * w1 * w1 + 0.5 * m2 * L2 * L2 * w2 * w2 + m2 * L1 * L2 * w1 * w2 * Math.cos(t1 - t2);
  const V = -(m1 + m2) * g * L1 * Math.cos(t1) - m2 * g * L2 * Math.cos(t2);
  return { T, V };
}

/**
 * Instantaneous impulse (Jx, Jy) [N·s] applied to bob 1 or 2: the generalised
 * momenta change by Δp = Jᵀ ∂r/∂q, then Δq̇ = M⁻¹ Δp.
 */
export function dpImpulse(P: DPParams, y: Float64Array, bob: 1 | 2, Jx: number, Jy: number) {
  const { m1, m2, L1, L2 } = P;
  const t1 = y[0], t2 = y[1];
  const p1 = Jx * L1 * Math.cos(t1) + Jy * L1 * Math.sin(t1);
  const p2 = bob === 2 ? Jx * L2 * Math.cos(t2) + Jy * L2 * Math.sin(t2) : 0;
  const c = Math.cos(t1 - t2);
  const M11 = (m1 + m2) * L1 * L1, M12 = m2 * L1 * L2 * c, M22 = m2 * L2 * L2;
  const det = M11 * M22 - M12 * M12;
  y[2] += (M22 * p1 - M12 * p2) / det;
  y[3] += (M11 * p2 - M12 * p1) / det;
}

/** N independent double pendulums (struct-of-arrays), classic RK4 inlined for speed. */
export class DPEnsemble {
  readonly N: number;
  t1: Float64Array;
  t2: Float64Array;
  w1: Float64Array;
  w2: Float64Array;
  constructor(N: number) {
    this.N = N;
    this.t1 = new Float64Array(N);
    this.t2 = new Float64Array(N);
    this.w1 = new Float64Array(N);
    this.w2 = new Float64Array(N);
  }
  step(P: DPParams, h: number) {
    const { N, t1, t2, w1, w2 } = this;
    const hh = 0.5 * h, h6 = h / 6;
    for (let i = 0; i < N; i++) {
      const a = t1[i], b = t2[i], c = w1[i], d = w2[i];
      dpAcc(P, a, b, c, d);
      const k1a = ACC1, k1b = ACC2;
      const c2 = c + hh * k1a, d2 = d + hh * k1b;
      dpAcc(P, a + hh * c, b + hh * d, c2, d2);
      const k2a = ACC1, k2b = ACC2;
      const c3 = c + hh * k2a, d3 = d + hh * k2b;
      dpAcc(P, a + hh * c2, b + hh * d2, c3, d3);
      const k3a = ACC1, k3b = ACC2;
      const c4 = c + h * k3a, d4 = d + h * k3b;
      dpAcc(P, a + h * c3, b + h * d3, c4, d4);
      t1[i] = a + h6 * (c + 2 * c2 + 2 * c3 + c4);
      t2[i] = b + h6 * (d + 2 * d2 + 2 * d3 + d4);
      w1[i] = c + h6 * (k1a + 2 * k2a + 2 * k3a + ACC1);
      w2[i] = d + h6 * (k1b + 2 * k2b + 2 * k3b + ACC2);
    }
  }
}

// ═══════════════════════════════════════════════════════ driven damped pendulum

/** θ̈ + γθ̇ + ω0² sin θ = A cos(ωd t) */
export interface DrivenParams {
  gamma: number;
  w0: number;
  A: number;
  wd: number;
}

export function drivenDeriv(P: DrivenParams): Deriv {
  return (t, y, out) => {
    out[0] = y[1];
    out[1] = -P.gamma * y[1] - P.w0 * P.w0 * Math.sin(y[0]) + P.A * Math.cos(P.wd * t);
  };
}

/**
 * Ensemble of driven pendulums sharing the same clock. Because the forcing is
 * T-periodic, the clock is kept as a phase τ ∈ [0, T) and every period is exactly
 * `nsteps` RK4 steps, so strobing at τ = const gives an exact Poincaré section.
 */
export class DrivenEnsemble {
  readonly N: number;
  th: Float64Array;
  om: Float64Array;
  /** step index within the current drive period */
  k = 0;
  nsteps: number;
  periods = 0;
  constructor(N: number, nsteps = 200) {
    this.N = N;
    this.nsteps = nsteps;
    this.th = new Float64Array(N);
    this.om = new Float64Array(N);
  }
  /** advance one RK4 step of h = T/nsteps, starting at phase offset tau0 + k·h */
  step(P: DrivenParams, tau0: number) {
    const T = TAU / P.wd;
    const h = T / this.nsteps;
    const t = tau0 + this.k * h;
    const f0 = P.A * Math.cos(P.wd * t), fm = P.A * Math.cos(P.wd * (t + 0.5 * h)), f1 = P.A * Math.cos(P.wd * (t + h));
    const g = P.gamma, w2 = P.w0 * P.w0, hh = 0.5 * h, h6 = h / 6;
    const { N, th, om } = this;
    for (let i = 0; i < N; i++) {
      const x = th[i], v = om[i];
      const a1 = -g * v - w2 * Math.sin(x) + f0;
      const v2 = v + hh * a1;
      const a2 = -g * v2 - w2 * Math.sin(x + hh * v) + fm;
      const v3 = v + hh * a2;
      const a3 = -g * v3 - w2 * Math.sin(x + hh * v2) + fm;
      const v4 = v + h * a3;
      const a4 = -g * v4 - w2 * Math.sin(x + h * v3) + f1;
      th[i] = x + h6 * (v + 2 * v2 + 2 * v3 + v4);
      om[i] = v + h6 * (a1 + 2 * a2 + 2 * a3 + a4);
    }
    this.k++;
    if (this.k >= this.nsteps) {
      this.k = 0;
      this.periods++;
      for (let i = 0; i < N; i++) th[i] = wrapPi(th[i]);
    }
  }
}

/**
 * One column of a bifurcation diagram: continue from `state` (θ, ω) at drive
 * phase 0 for `ntrans` periods (discarded) then record ω at the next `nrec`
 * stroboscopic instants t = kT into out[off..off+nrec).
 */
export function bifurcationColumn(P: DrivenParams, state: Float64Array, nsteps: number, ntrans: number, nrec: number, out: Float32Array, off: number) {
  const T = TAU / P.wd, h = T / nsteps, hh = 0.5 * h, h6 = h / 6;
  const g = P.gamma, w2 = P.w0 * P.w0;
  let x = state[0], v = state[1];
  for (let p = 0; p < ntrans + nrec; p++) {
    for (let k = 0; k < nsteps; k++) {
      const t = k * h;
      const f0 = P.A * Math.cos(P.wd * t), fm = P.A * Math.cos(P.wd * (t + hh)), f1 = P.A * Math.cos(P.wd * (t + h));
      const a1 = -g * v - w2 * Math.sin(x) + f0;
      const v2 = v + hh * a1;
      const a2 = -g * v2 - w2 * Math.sin(x + hh * v) + fm;
      const v3 = v + hh * a2;
      const a3 = -g * v3 - w2 * Math.sin(x + hh * v2) + fm;
      const v4 = v + h * a3;
      const a4 = -g * v4 - w2 * Math.sin(x + h * v3) + f1;
      x = x + h6 * (v + 2 * v2 + 2 * v3 + v4);
      v = v + h6 * (a1 + 2 * a2 + 2 * a3 + a4);
    }
    x = wrapPi(x);
    if (p >= ntrans) out[off + p - ntrans] = v;
  }
  if (!Number.isFinite(x) || !Number.isFinite(v)) {
    x = 0.1;
    v = 0;
  }
  state[0] = x;
  state[1] = v;
}

// ═════════════════════════════════════════════════════════════ simple pendulums

/** Arithmetic–geometric mean. */
export function agm(a: number, b: number): number {
  for (let i = 0; i < 40 && Math.abs(a - b) > 1e-15 * a; i++) {
    const an = 0.5 * (a + b);
    b = Math.sqrt(a * b);
    a = an;
  }
  return a;
}

/** Exact period of a simple pendulum released from rest at amplitude θ0: T = 2π√(L/g) / AGM(1, cos(θ0/2)). */
export function pendulumPeriod(L: number, g: number, theta0: number): number {
  return (TAU * Math.sqrt(L / g)) / agm(1, Math.cos(Math.abs(theta0) / 2));
}

/** Length giving an exact period T at amplitude θ0 (inverse of pendulumPeriod). */
export function lengthForPeriod(T: number, g: number, theta0: number): number {
  const a = agm(1, Math.cos(Math.abs(theta0) / 2));
  const s = (T * a) / TAU;
  return g * s * s;
}

/** Bank of independent simple pendulums θ̈ = −(g/L) sin θ (or −(g/L)θ when linear). RK4. */
export class PendulumBank {
  readonly N: number;
  th: Float64Array;
  om: Float64Array;
  k: Float64Array; // g/L
  linear = false;
  constructor(N: number) {
    this.N = N;
    this.th = new Float64Array(N);
    this.om = new Float64Array(N);
    this.k = new Float64Array(N);
  }
  step(h: number) {
    const { N, th, om, k } = this;
    const hh = 0.5 * h, h6 = h / 6;
    const lin = this.linear;
    for (let i = 0; i < N; i++) {
      const x = th[i], v = om[i], w = k[i];
      const a1 = -w * (lin ? x : Math.sin(x));
      const x2 = x + hh * v, v2 = v + hh * a1;
      const a2 = -w * (lin ? x2 : Math.sin(x2));
      const x3 = x + hh * v2, v3 = v + hh * a2;
      const a3 = -w * (lin ? x3 : Math.sin(x3));
      const x4 = x + h * v3, v4 = v + h * a3;
      const a4 = -w * (lin ? x4 : Math.sin(x4));
      th[i] = x + h6 * (v + 2 * v2 + 2 * v3 + v4);
      om[i] = v + h6 * (a1 + 2 * a2 + 2 * a3 + a4);
    }
  }
}

// ═══════════════════════════════════════════════════ coupled pendulum chain

/**
 * N identical pendulums (mass m, length L) hanging from pivots spaced `a` apart;
 * neighbouring bobs joined by springs of stiffness k and rest length a.
 * Exact nonlinear geometry: V = Σ mgL(1−cos θi) + Σ ½k(|r_{i+1} − r_i| − a)².
 */
export interface ChainParams {
  N: number;
  m: number;
  L: number;
  k: number;
  a: number;
  g: number;
  b: number;
}

export function chainDeriv(P: ChainParams, Q: Float64Array): Deriv {
  return (_t, y, out) => {
    const { N, m, L, k, a, g, b } = P;
    for (let i = 0; i < N; i++) Q[i] = 0;
    for (let i = 0; i < N - 1; i++) {
      const s0 = Math.sin(y[i]), c0 = Math.cos(y[i]), s1 = Math.sin(y[i + 1]), c1 = Math.cos(y[i + 1]);
      const dx = a + L * (s1 - s0), dy = -L * (c1 - c0);
      const l = Math.sqrt(dx * dx + dy * dy) || 1e-12;
      const F = (k * (l - a)) / l; // tension per unit separation
      // force on bob i = +F·d, on bob i+1 = −F·d; Q = F·∂r/∂θ, ∂r/∂θ = (L cos θ, L sin θ)
      Q[i] += F * (dx * L * c0 + dy * L * s0);
      Q[i + 1] -= F * (dx * L * c1 + dy * L * s1);
    }
    const I = m * L * L;
    for (let i = 0; i < N; i++) {
      out[i] = y[N + i];
      out[N + i] = (Q[i] - m * g * L * Math.sin(y[i]) - b * y[N + i]) / I;
    }
  };
}

export function chainEnergy(P: ChainParams, y: Float64Array, perBob?: Float64Array): number {
  const { N, m, L, k, a, g } = P;
  let E = 0;
  for (let i = 0; i < N; i++) {
    const e = 0.5 * m * L * L * y[N + i] * y[N + i] + m * g * L * (1 - Math.cos(y[i]));
    if (perBob) perBob[i] = e;
    E += e;
  }
  for (let i = 0; i < N - 1; i++) {
    const dx = a + L * (Math.sin(y[i + 1]) - Math.sin(y[i])), dy = -L * (Math.cos(y[i + 1]) - Math.cos(y[i]));
    const s = Math.sqrt(dx * dx + dy * dy) - a;
    const e = 0.5 * k * s * s;
    if (perBob) {
      perBob[i] += 0.5 * e;
      perBob[i + 1] += 0.5 * e;
    }
    E += e;
  }
  return E;
}

/** Linear normal modes of the free-ended chain: ωn² = g/L + (4k/m) sin²(nπ/2N), ψn(i) ∝ cos(nπ(i+½)/N). */
export function chainModes(N: number, g: number, L: number, k: number, m: number): { omega: Float64Array; shape: Float64Array } {
  const omega = new Float64Array(N);
  const shape = new Float64Array(N * N);
  for (let n = 0; n < N; n++) {
    const s = Math.sin((n * Math.PI) / (2 * N));
    omega[n] = Math.sqrt(g / L + ((4 * k) / m) * s * s);
    let norm = 0;
    for (let i = 0; i < N; i++) {
      const v = Math.cos((n * Math.PI * (i + 0.5)) / N);
      shape[n * N + i] = v;
      norm += v * v;
    }
    norm = Math.sqrt(norm);
    for (let i = 0; i < N; i++) shape[n * N + i] /= norm;
  }
  return { omega, shape };
}

// ═══════════════════════════════════════ driven (Duffing) oscillator & resonance

/** m ẍ + c ẋ + k x + k3 x³ = F0 cos ωt */
export interface OscParams {
  m: number;
  k: number;
  c: number;
  F0: number;
  k3: number;
}

/** Steady-state linear response: A = (F0/m) / √((ω0² − ω²)² + (γω)²), δ = atan2(γω, ω0² − ω²). */
export function linearResponse(P: OscParams, w: number): { A: number; delta: number } {
  const w0s = P.k / P.m, gam = P.c / P.m;
  const re = w0s - w * w, im = gam * w;
  return { A: P.F0 / P.m / Math.hypot(re, im), delta: Math.atan2(im, re) };
}

/**
 * Harmonic-balance frequency response of the Duffing oscillator (includes the
 * linear case k3 = 0). For each amplitude A solve for ω² from
 *   (ω0² + ¾(k3/m)A² − ω²)² + γ²ω² = (F0/(mA))².
 * Returns the response curve as a polyline (lower branch up to the peak, then back).
 */
export function duffingResponse(P: OscParams, wMax: number, n = 400): { w: Float64Array; A: Float64Array; delta: Float64Array } {
  const w0s = P.k / P.m, gam = P.c / P.m, f = P.F0 / P.m, b3 = P.k3 / P.m;
  // amplitude bound: peak of linear-ish response
  const Apk = f / Math.max(1e-9, gam * Math.sqrt(Math.max(1e-9, w0s)));
  const left: number[] = [], right: number[] = [], AL: number[] = [], AR: number[] = [];
  for (let j = 1; j <= n; j++) {
    const A = (Apk * 1.02 * j) / n;
    const c = w0s + 0.75 * b3 * A * A;
    const B = 2 * c - gam * gam;
    const disc = B * B - 4 * (c * c - (f * f) / (A * A));
    if (disc < 0) continue;
    const sq = Math.sqrt(disc);
    const s1 = (B - sq) / 2, s2 = (B + sq) / 2;
    if (s1 > 0) { left.push(Math.sqrt(s1)); AL.push(A); }
    if (s2 > 0) { right.push(Math.sqrt(s2)); AR.push(A); }
  }
  const W: number[] = [], AA: number[] = [];
  // branch with ω < peak (s1 increasing A) then branch ω > peak (reverse)
  for (let i = 0; i < left.length; i++) { W.push(left[i]); AA.push(AL[i]); }
  for (let i = right.length - 1; i >= 0; i--) { W.push(right[i]); AA.push(AR[i]); }
  // extend to ω = 0 and ω = wMax with the small-amplitude limit
  const outW: number[] = [], outA: number[] = [];
  const lin = (w: number) => linearResponse(P, w).A;
  if (W.length === 0 || W[0] > 1e-6) { outW.push(0); outA.push(lin(0)); }
  for (let i = 0; i < W.length; i++) { outW.push(W[i]); outA.push(AA[i]); }
  if (W.length && W[W.length - 1] < wMax) { outW.push(wMax); outA.push(lin(wMax)); }
  const delta = new Float64Array(outW.length);
  for (let i = 0; i < outW.length; i++) {
    const w = outW[i], A = outA[i];
    delta[i] = Math.atan2(gam * w, w0s + 0.75 * b3 * A * A - w * w);
  }
  return { w: Float64Array.from(outW), A: Float64Array.from(outA), delta };
}

/**
 * Bank of identical oscillators, each driven at its own frequency ω_j.
 * A digital lock-in amplifier measures every oscillator's amplitude and phase
 * lag over each of its drive periods: X = (2/T)∫x cos ωt, Y = (2/T)∫x sin ωt.
 */
export class OscBank {
  readonly N: number;
  x: Float64Array;
  v: Float64Array;
  w: Float64Array;
  X: Float64Array;
  Y: Float64Array;
  el: Float64Array;
  amp: Float64Array;
  lag: Float64Array;
  /** completed measurement windows per oscillator */
  count: Uint32Array;
  t = 0;
  constructor(N: number) {
    this.N = N;
    this.x = new Float64Array(N);
    this.v = new Float64Array(N);
    this.w = new Float64Array(N);
    this.X = new Float64Array(N);
    this.Y = new Float64Array(N);
    this.el = new Float64Array(N);
    this.amp = new Float64Array(N).fill(NaN);
    this.lag = new Float64Array(N).fill(NaN);
    this.count = new Uint32Array(N);
  }
  reset() {
    this.x.fill(0);
    this.v.fill(0);
    this.X.fill(0);
    this.Y.fill(0);
    this.el.fill(0);
    this.amp.fill(NaN);
    this.lag.fill(NaN);
    this.count.fill(0);
    this.t = 0;
  }
  step(P: OscParams, h: number) {
    const { N, x, v, w } = this;
    const im = 1 / P.m, k = P.k, c = P.c, k3 = P.k3, F = P.F0;
    const t = this.t, hh = 0.5 * h, h6 = h / 6;
    for (let i = 0; i < N; i++) {
      const wi = w[i];
      const f0 = F * Math.cos(wi * t), fm = F * Math.cos(wi * (t + hh)), f1 = F * Math.cos(wi * (t + h));
      const X0 = x[i], V0 = v[i];
      const a1 = (f0 - k * X0 - k3 * X0 * X0 * X0 - c * V0) * im;
      const x2 = X0 + hh * V0, v2 = V0 + hh * a1;
      const a2 = (fm - k * x2 - k3 * x2 * x2 * x2 - c * v2) * im;
      const x3 = X0 + hh * v2, v3 = V0 + hh * a2;
      const a3 = (fm - k * x3 - k3 * x3 * x3 * x3 - c * v3) * im;
      const x4 = X0 + h * v3, v4 = V0 + h * a3;
      const a4 = (f1 - k * x4 - k3 * x4 * x4 * x4 - c * v4) * im;
      const xn = X0 + h6 * (V0 + 2 * v2 + 2 * v3 + v4);
      x[i] = xn;
      v[i] = V0 + h6 * (a1 + 2 * a2 + 2 * a3 + a4);
      // lock-in (midpoint rule)
      const tm = t + hh, xm = 0.5 * (X0 + xn);
      this.X[i] += xm * Math.cos(wi * tm) * h;
      this.Y[i] += xm * Math.sin(wi * tm) * h;
      this.el[i] += h;
      const T = TAU / wi;
      if (this.el[i] >= T) {
        const s = 2 / this.el[i];
        this.amp[i] = Math.hypot(this.X[i], this.Y[i]) * s;
        this.lag[i] = Math.atan2(this.Y[i], this.X[i]);
        if (this.lag[i] < -0.5) this.lag[i] += TAU;
        this.X[i] = 0;
        this.Y[i] = 0;
        this.el[i] = 0;
        this.count[i]++;
      }
    }
    this.t = t + h;
  }
}

// ════════════════════════════════════════════════════════════ Kapitza pendulum

/**
 * Pendulum whose pivot oscillates vertically, y_p = a cos Ωt. q = θ (from down).
 *   L = ½m(L²θ̇² + ẏp² + 2Lθ̇ẏp sin θ) + mg(L cos θ − y_p)  ⇒  Lθ̈ = −(g + ÿp) sin θ
 * Averaging over the fast drive gives U_eff = −mgL cos θ + (m a²Ω²/4) sin²θ:
 * the inverted state θ = π is stable when a²Ω² > 2gL.
 */
export interface KapitzaParams {
  L: number;
  g: number;
  a: number;
  W: number;
  b: number;
}

export function kapitzaDeriv(P: KapitzaParams): Deriv {
  return (t, y, out) => {
    out[0] = y[1];
    out[1] = (-(P.g - P.a * P.W * P.W * Math.cos(P.W * t)) / P.L) * Math.sin(y[0]) - P.b * y[1];
  };
}

/** effective potential per unit mass */
export function kapitzaUeff(P: KapitzaParams, th: number): number {
  const s = Math.sin(th);
  return -P.g * P.L * Math.cos(th) + 0.25 * P.a * P.a * P.W * P.W * s * s;
}

// ═══════════════════════════════════════════════════════════ elastic pendulum

/**
 * Spring pendulum in Cartesian coordinates (x, y), H = |p|²/2m + mgy + ½k(r − L0)².
 * Separable ⇒ integrated with Yoshida's 4th-order symplectic composition of
 * velocity Verlet; linear damping c is applied as an exact exponential decay.
 */
export interface ElasticParams {
  m: number;
  k: number;
  L0: number;
  g: number;
  c: number;
}

const Y_W1 = 1 / (2 - Math.cbrt(2));
const Y_W0 = -Math.cbrt(2) * Y_W1;
const Y_C = [Y_W1 / 2, (Y_W0 + Y_W1) / 2, (Y_W0 + Y_W1) / 2, Y_W1 / 2];
const Y_D = [Y_W1, Y_W0, Y_W1];

export function elasticStep(P: ElasticParams, s: Float64Array, h: number) {
  const km = P.k / P.m, g = P.g;
  let x = s[0], y = s[1], vx = s[2], vy = s[3];
  const damp = P.c > 0 ? Math.exp((-P.c / P.m) * h * 0.5) : 1;
  vx *= damp;
  vy *= damp;
  for (let i = 0; i < 4; i++) {
    x += Y_C[i] * h * vx;
    y += Y_C[i] * h * vy;
    if (i < 3) {
      const r = Math.max(1e-6, Math.sqrt(x * x + y * y));
      const f = km * (1 - P.L0 / r);
      vx -= Y_D[i] * h * f * x;
      vy -= Y_D[i] * h * (f * y + g);
    }
  }
  vx *= damp;
  vy *= damp;
  s[0] = x;
  s[1] = y;
  s[2] = vx;
  s[3] = vy;
}

export function elasticEnergy(P: ElasticParams, s: Float64Array): { T: number; V: number; Eswing: number; Ebounce: number } {
  const x = s[0], y = s[1], vx = s[2], vy = s[3];
  const r = Math.sqrt(x * x + y * y) || 1e-9;
  const T = 0.5 * P.m * (vx * vx + vy * vy);
  const V = P.m * P.g * y + 0.5 * P.k * (r - P.L0) * (r - P.L0);
  // decomposition into radial (bounce) and tangential (swing) motion about equilibrium r_eq
  const req = P.L0 + (P.m * P.g) / P.k;
  const vr = (x * vx + y * vy) / r;
  const vt = (x * vy - y * vx) / r;
  const th = Math.atan2(x, -y);
  const Ebounce = 0.5 * P.m * vr * vr + 0.5 * P.k * (r - req) * (r - req);
  const Eswing = 0.5 * P.m * vt * vt + P.m * P.g * req * (1 - Math.cos(th));
  return { T, V, Eswing, Ebounce };
}

// ═════════════════════════════════════════════════════ Lorenz & Rössler flows

export interface FlowParams {
  kind: 'lorenz' | 'rossler';
  sigma: number;
  rho: number;
  beta: number;
  a: number;
  b: number;
  c: number;
}

let FX = 0, FY = 0, FZ = 0;
function flow(P: FlowParams, x: number, y: number, z: number) {
  if (P.kind === 'lorenz') {
    FX = P.sigma * (y - x);
    FY = x * (P.rho - z) - y;
    FZ = x * y - P.beta * z;
  } else {
    FX = -y - z;
    FY = x + P.a * y;
    FZ = P.b + z * (x - P.c);
  }
}

/** Tangent map J·δ */
function flowTangent(P: FlowParams, x: number, y: number, z: number, dx: number, dy: number, dz: number) {
  if (P.kind === 'lorenz') {
    FX = P.sigma * (dy - dx);
    FY = (P.rho - z) * dx - dy - x * dz;
    FZ = y * dx + x * dy - P.beta * dz;
  } else {
    FX = -dy - dz;
    FY = dx + P.a * dy;
    FZ = z * dx + (x - P.c) * dz;
  }
}

export class FlowEnsemble {
  readonly N: number;
  x: Float64Array;
  y: Float64Array;
  z: Float64Array;
  constructor(N: number) {
    this.N = N;
    this.x = new Float64Array(N);
    this.y = new Float64Array(N);
    this.z = new Float64Array(N);
  }
  step(P: FlowParams, h: number) {
    const { N, x, y, z } = this;
    const hh = 0.5 * h, h6 = h / 6;
    for (let i = 0; i < N; i++) {
      const X = x[i], Y = y[i], Z = z[i];
      flow(P, X, Y, Z);
      const ax = FX, ay = FY, az = FZ;
      flow(P, X + hh * ax, Y + hh * ay, Z + hh * az);
      const bx = FX, by = FY, bz = FZ;
      flow(P, X + hh * bx, Y + hh * by, Z + hh * bz);
      const cx = FX, cy = FY, cz = FZ;
      flow(P, X + h * cx, Y + h * cy, Z + h * cz);
      let nx = X + h6 * (ax + 2 * bx + 2 * cx + FX);
      let ny = Y + h6 * (ay + 2 * by + 2 * cy + FY);
      let nz = Z + h6 * (az + 2 * bz + 2 * cz + FZ);
      if (!Number.isFinite(nx + ny + nz) || Math.abs(nx) + Math.abs(ny) + Math.abs(nz) > 1e4) {
        nx = 1 + i * 1e-3;
        ny = 1;
        nz = 1;
      }
      x[i] = nx;
      y[i] = ny;
      z[i] = nz;
    }
  }
}

/**
 * Largest Lyapunov exponent of a 3-D flow from the variational equations
 * δ̇ = J(x)δ integrated alongside the trajectory (RK4), renormalised every step.
 */
export class FlowLyapunov {
  s = new Float64Array(6);
  sum = 0;
  time = 0;
  reset(x: number, y: number, z: number) {
    this.s.set([x, y, z, 1, 0, 0]);
    this.sum = 0;
    this.time = 0;
  }
  private d(P: FlowParams, s: Float64Array, o: Float64Array) {
    flow(P, s[0], s[1], s[2]);
    o[0] = FX; o[1] = FY; o[2] = FZ;
    flowTangent(P, s[0], s[1], s[2], s[3], s[4], s[5]);
    o[3] = FX; o[4] = FY; o[5] = FZ;
  }
  private k1 = new Float64Array(6);
  private k2 = new Float64Array(6);
  private k3 = new Float64Array(6);
  private k4 = new Float64Array(6);
  private tmp = new Float64Array(6);
  step(P: FlowParams, h: number, measure = true) {
    const { s, k1, k2, k3, k4, tmp } = this;
    this.d(P, s, k1);
    for (let i = 0; i < 6; i++) tmp[i] = s[i] + 0.5 * h * k1[i];
    this.d(P, tmp, k2);
    for (let i = 0; i < 6; i++) tmp[i] = s[i] + 0.5 * h * k2[i];
    this.d(P, tmp, k3);
    for (let i = 0; i < 6; i++) tmp[i] = s[i] + h * k3[i];
    this.d(P, tmp, k4);
    for (let i = 0; i < 6; i++) s[i] += (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
    const n = Math.hypot(s[3], s[4], s[5]);
    if (n > 0 && Number.isFinite(n)) {
      if (measure) {
        this.sum += Math.log(n);
        this.time += h;
      }
      s[3] /= n; s[4] /= n; s[5] /= n;
    } else {
      s[3] = 1; s[4] = 0; s[5] = 0;
    }
    if (!Number.isFinite(s[0] + s[1] + s[2])) s.set([1, 1, 1, 1, 0, 0]);
  }
  get lambda() {
    return this.time > 0 ? this.sum / this.time : NaN;
  }
}

/** Fixed points of the Lorenz system (origin and C±). */
export function lorenzFixedPoints(P: FlowParams): [number, number, number][] {
  const pts: [number, number, number][] = [[0, 0, 0]];
  if (P.rho > 1) {
    const q = Math.sqrt(P.beta * (P.rho - 1));
    pts.push([q, q, P.rho - 1], [-q, -q, P.rho - 1]);
  }
  return pts;
}

/** Critical ρ above which C± lose stability (subcritical Hopf): ρ_H = σ(σ+β+3)/(σ−β−1). */
export function lorenzHopf(P: FlowParams): number {
  return (P.sigma * (P.sigma + P.beta + 3)) / (P.sigma - P.beta - 1);
}
