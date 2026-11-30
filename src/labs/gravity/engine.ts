/**
 * GRAVITATION — headless N-body engine (no DOM; runs in Node for checks).
 *
 * Units: astronomical units (AU), Julian years (yr), solar masses (M☉) → G = 4π².
 *
 * Bodies are stored struct-of-arrays in typed arrays. Massive "sources" (m > 0) live in
 * [0, ns); massless test particles ("tracers") live in [ns, n). Sources are integrated with
 * one shared, power-of-two-quantised step h chosen from the minimum close-encounter
 * timescale τ = √(r³/GM). Tracers feel the sources but exert nothing; each tracer is
 * sub-cycled with its own 2^k sub-steps inside h, using cubic-Hermite interpolation of the
 * source trajectories, so a dust grain grazing a planet never slows the whole system.
 *
 * Forces: direct summation (exact, momentum-conserving) for small N; a Barnes–Hut
 * quadtree (monopole, opening angle θ) for large N. Plummer softening ε throughout.
 * Integrators: Yoshida-4 (symplectic), leapfrog (DKD), classical RK4, explicit Euler.
 * Optional 1PN (Schwarzschild, harmonic gauge) correction with an exaggeration factor.
 */

export const G_AU = 4 * Math.PI * Math.PI;
/** speed of light in AU / yr */
export const C_AU = 63241.07708426628;
export const KMS_PER_AUYR = 4.740470463533348;
export const KM_PER_AU = 149597870.7;
export const MEARTH = 3.0034896149157645e-6;
export const MJUP = 9.547919384243266e-4;
export const RSUN_AU = 0.00465047;

export const KIND = { planet: 0, star: 1, bh: 2, dust: 3, tracer: 4, probe: 5 } as const;
export const FLAG = { trail: 1, label: 2, pinned: 4, noGR: 8, bulge: 16, important: 32 } as const;

export type IntegratorId = 'yoshida' | 'leapfrog' | 'rk4' | 'euler';
export type CollisionMode = 'merge' | 'bounce' | 'none';

export interface BodySpec {
  x: number;
  y: number;
  vx: number;
  vy: number;
  m: number;
  /** collision radius (AU); 0 = point mass */
  r?: number;
  kind?: number;
  /** 0xRRGGBB */
  color?: number;
  name?: string | null;
  flags?: number;
}

export interface CollisionEvent {
  x: number;
  y: number;
  m: number;
  t: number;
  /** kinetic energy dissipated (M☉ AU² / yr²) */
  e: number;
  kind: number;
  merged: boolean;
}

// Yoshida (1990) 4th-order composition of three leapfrogs, in drift-kick-drift form.
const CBRT2 = Math.cbrt(2);
const YW1 = 1 / (2 - CBRT2);
const YW0 = -CBRT2 / (2 - CBRT2);
const YC = [YW1 / 2, (YW0 + YW1) / 2, (YW0 + YW1) / 2, YW1 / 2];
const YD = [YW1, YW0, YW1];
/** fractional stage times of the three Yoshida kicks within a step */
const YT = [YC[0], YC[0] + YC[1], YC[0] + YC[1] + YC[2]];

export function pow2floor(v: number): number {
  if (!(v > 0) || !Number.isFinite(v)) return 1;
  return Math.pow(2, Math.floor(Math.log2(v)));
}

/** main-sequence effective temperature (K) from mass (M☉), rough power-law fit */
export function starTemp(m: number): number {
  const T = 5772 * Math.pow(Math.max(m, 0.01), m < 1 ? 0.57 : 0.5);
  return Math.min(45000, Math.max(2300, T));
}

/** approximate sRGB colour of a blackbody (Tanner Helland fit), packed 0xRRGGBB */
export function blackbody(T: number): number {
  const t = T / 100;
  let r: number, g: number, b: number;
  if (t <= 66) {
    r = 255;
    g = 99.4708025861 * Math.log(t) - 161.1195681661;
    b = t <= 19 ? 0 : 138.5177312231 * Math.log(t - 10) - 305.0447927307;
  } else {
    r = 329.698727446 * Math.pow(t - 60, -0.1332047592);
    g = 288.1221695283 * Math.pow(t - 60, -0.0755148492);
    b = 255;
  }
  const c = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
  return (c(r) << 16) | (c(g) << 8) | c(b);
}

export function starColor(m: number): number {
  return blackbody(starTemp(m));
}

// ───────────────────────────────────────────────────────────── Barnes–Hut quadtree
const MAX_DEPTH = 40;
const LEAF_CAP = 6;

export class QuadTree {
  cap = 0;
  count = 0;
  cx = new Float64Array(0);
  cy = new Float64Array(0);
  hs = new Float64Array(0);
  mass = new Float64Array(0);
  mx = new Float64Array(0);
  my = new Float64Array(0);
  child = new Int32Array(0);
  /** -1 empty leaf, -2 internal, >=0 first body of leaf (bucket list via next) */
  body = new Int32Array(0);
  cnt = new Int32Array(0);
  next = new Int32Array(0);
  stack = new Int32Array(4 * MAX_DEPTH + 16);
  px: Float64Array = new Float64Array(0);
  py: Float64Array = new Float64Array(0);
  pm: Float64Array = new Float64Array(0);
  // results of the last walk
  fx = 0;
  fy = 0;
  t2 = Infinity;
  phi = 0;
  interactions = 0;

  private grow(need: number) {
    if (need <= this.cap) return;
    const cap = Math.max(need, this.cap * 2, 64);
    const g = (a: Float64Array) => {
      const b = new Float64Array(cap);
      b.set(a);
      return b;
    };
    this.cx = g(this.cx);
    this.cy = g(this.cy);
    this.hs = g(this.hs);
    this.mass = g(this.mass);
    this.mx = g(this.mx);
    this.my = g(this.my);
    const c = new Int32Array(cap * 4);
    c.set(this.child);
    this.child = c;
    const b = new Int32Array(cap);
    b.set(this.body);
    this.body = b;
    const ct = new Int32Array(cap);
    ct.set(this.cnt);
    this.cnt = ct;
    this.cap = cap;
  }

  private node(cx: number, cy: number, hs: number): number {
    if (this.count >= this.cap) this.grow(this.count + 1);
    const k = this.count++;
    this.cx[k] = cx;
    this.cy[k] = cy;
    this.hs[k] = hs;
    this.mass[k] = 0;
    this.mx[k] = 0;
    this.my[k] = 0;
    this.body[k] = -1;
    this.cnt[k] = 0;
    const c4 = k * 4;
    this.child[c4] = this.child[c4 + 1] = this.child[c4 + 2] = this.child[c4 + 3] = -1;
    return k;
  }

  build(x: Float64Array, y: Float64Array, m: Float64Array, n: number) {
    this.px = x;
    this.py = y;
    this.pm = m;
    if (this.next.length < n) this.next = new Int32Array(Math.max(n, this.next.length * 2));
    this.grow(4 * n + 16);
    this.count = 0;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < n; i++) {
      const xi = x[i], yi = y[i];
      if (xi < x0) x0 = xi;
      if (xi > x1) x1 = xi;
      if (yi < y0) y0 = yi;
      if (yi > y1) y1 = yi;
    }
    if (!(x1 >= x0)) { x0 = y0 = -1; x1 = y1 = 1; }
    const half = Math.max(x1 - x0, y1 - y0, 1e-9) * 0.5 * 1.0001;
    this.node((x0 + x1) / 2, (y0 + y1) / 2, half);
    for (let i = 0; i < n; i++) this.insert(i);
    for (let k = 0; k < this.count; k++) {
      const M = this.mass[k];
      if (M > 0) {
        this.mx[k] /= M;
        this.my[k] /= M;
      } else {
        this.mx[k] = this.cx[k];
        this.my[k] = this.cy[k];
      }
    }
  }

  private quadrant(nd: number, x: number, y: number): number {
    return (x >= this.cx[nd] ? 1 : 0) | (y >= this.cy[nd] ? 2 : 0);
  }

  private makeChild(nd: number, q: number): number {
    const h = this.hs[nd] * 0.5;
    const c = this.node(this.cx[nd] + (q & 1 ? h : -h), this.cy[nd] + (q & 2 ? h : -h), h);
    this.child[nd * 4 + q] = c;
    return c;
  }

  private insert(i: number) {
    this.insertFrom(0, 0, i);
  }

  /** insert body i starting at node nd (mass is accumulated along the path from nd down) */
  private insertFrom(nd: number, depth: number, i: number) {
    const x = this.px[i], y = this.py[i], m = this.pm[i];
    for (;;) {
      this.mass[nd] += m;
      this.mx[nd] += m * x;
      this.my[nd] += m * y;
      const b = this.body[nd];
      if (b === -1) {
        this.body[nd] = i;
        this.next[i] = -1;
        this.cnt[nd] = 1;
        return;
      }
      if (b >= 0) {
        if (this.cnt[nd] < LEAF_CAP || depth >= MAX_DEPTH) {
          this.next[i] = b;
          this.body[nd] = i;
          this.cnt[nd]++;
          return;
        }
        // split the bucket: re-insert its bodies one level down (their mass is already counted here)
        this.body[nd] = -2;
        let k = b;
        while (k !== -1) {
          const nk = this.next[k];
          const q = this.quadrant(nd, this.px[k], this.py[k]);
          let c = this.child[nd * 4 + q];
          if (c === -1) c = this.makeChild(nd, q);
          this.insertFrom(c, depth + 1, k);
          k = nk;
        }
      }
      const q = this.quadrant(nd, x, y);
      let c = this.child[nd * 4 + q];
      if (c === -1) c = this.makeChild(nd, q);
      nd = c;
      depth++;
    }
  }

  /**
   * Acceleration / G at (x, y) for a body of mass mSelf (self index skipped).
   * Results in fx, fy; t2 = min τ² over direct (leaf) interactions; phi = potential / G.
   */
  walk(x: number, y: number, self: number, mSelf: number, G: number, e2: number, theta2: number, wantPhi: boolean) {
    let fx = 0, fy = 0, kmax = 0, phi = 0, inter = 0;
    const st = this.stack;
    const stLen = st.length;
    let sp = 0;
    st[sp++] = 0;
    const px = this.px, py = this.py, pm = this.pm;
    const body = this.body, next = this.next, mass = this.mass, hsA = this.hs, cxA = this.cx, cyA = this.cy, mxA = this.mx, myA = this.my, child = this.child;
    while (sp > 0) {
      const nd = st[--sp];
      const b = body[nd];
      if (b >= 0) {
        for (let k = b; k !== -1; k = next[k]) {
          if (k === self) continue;
          const dx = px[k] - x, dy = py[k] - y;
          let r2 = dx * dx + dy * dy + e2;
          if (r2 < 1e-24) r2 = 1e-24;
          const rr = Math.sqrt(r2);
          const inv = 1 / (r2 * rr);
          const mk = pm[k];
          fx += mk * inv * dx;
          fy += mk * inv * dy;
          if (wantPhi) phi -= mk / rr;
          const kk = inv * (mk + mSelf);
          if (kk > kmax) kmax = kk;
          inter++;
        }
        continue;
      }
      if (b === -1) continue;
      const M = mass[nd];
      if (M <= 0) continue;
      const h = hsA[nd];
      const ox = x - cxA[nd], oy = y - cyA[nd];
      const inside = ox <= h && ox >= -h && oy <= h && oy >= -h;
      const dx = mxA[nd] - x, dy = myA[nd] - y;
      const d2 = dx * dx + dy * dy;
      const s = 2 * h;
      if (!inside && s * s < theta2 * d2) {
        const r2 = d2 + e2;
        const rr = Math.sqrt(r2);
        const inv = 1 / (r2 * rr);
        fx += M * inv * dx;
        fy += M * inv * dy;
        if (wantPhi) phi -= M / rr;
        inter++;
        continue;
      }
      const c4 = nd * 4;
      for (let q = 0; q < 4; q++) {
        const c = child[c4 + q];
        if (c !== -1 && sp < stLen) st[sp++] = c;
      }
    }
    this.fx = fx;
    this.fy = fy;
    this.t2 = kmax > 0 ? 1 / (G * kmax) : Infinity;
    this.phi = phi;
    this.interactions += inter;
  }
}

// ───────────────────────────────────────────────────────────── orbital elements
export interface OrbitEls {
  r: number;
  v: number;
  /** specific orbital energy */
  eps: number;
  a: number;
  e: number;
  T: number;
  q: number;
  Q: number;
  /** argument of periapsis (rad, from +x) */
  omega: number;
  /** specific angular momentum (z) */
  h: number;
  bound: boolean;
  mu: number;
}

export function newEls(): OrbitEls {
  return { r: 0, v: 0, eps: 0, a: 0, e: 0, T: Infinity, q: 0, Q: Infinity, omega: 0, h: 0, bound: false, mu: 0 };
}

export function elementsFromState(rx: number, ry: number, vx: number, vy: number, mu: number, out: OrbitEls): OrbitEls {
  const r = Math.hypot(rx, ry);
  const v2 = vx * vx + vy * vy;
  out.r = r;
  out.v = Math.sqrt(v2);
  out.mu = mu;
  if (!(r > 0) || !(mu > 0)) {
    out.eps = 0; out.a = 0; out.e = 0; out.T = Infinity; out.q = 0; out.Q = Infinity; out.omega = 0; out.h = 0; out.bound = false;
    return out;
  }
  const h = rx * vy - ry * vx;
  const eps = v2 / 2 - mu / r;
  const rv = rx * vx + ry * vy;
  const ex = ((v2 - mu / r) * rx - rv * vx) / mu;
  const ey = ((v2 - mu / r) * ry - rv * vy) / mu;
  const e = Math.hypot(ex, ey);
  out.h = h;
  out.eps = eps;
  out.e = e;
  out.bound = eps < 0 && e < 1;
  out.a = Math.abs(eps) > 1e-300 ? -mu / (2 * eps) : Infinity;
  out.T = out.bound ? 2 * Math.PI * Math.sqrt((out.a * out.a * out.a) / mu) : Infinity;
  const p = (h * h) / mu;
  out.q = p / (1 + e);
  out.Q = out.bound ? out.a * (1 + e) : Infinity;
  out.omega = e > 1e-9 ? Math.atan2(ey, ex) : Math.atan2(ry, rx);
  return out;
}

export interface Attractor {
  ok: boolean;
  i1: number;
  i2: number;
  M: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
}

export function newAttractor(): Attractor {
  return { ok: false, i1: -1, i2: -1, M: 0, x: 0, y: 0, vx: 0, vy: 0 };
}

/**
 * Dominant attractor of a point (mass mSelf) using a Hill-sphere hierarchy: the tightest
 * heavier body whose Hill sphere contains the point; if that body has a close massive
 * companion (binary), the pair's barycentre is used instead.
 */
export function findAttractorAt(sim: Sim, px: number, py: number, mSelf: number, exclude: number, out: Attractor): Attractor {
  const ns = sim.ns, m = sim.m, x = sim.x, y = sim.y;
  out.ok = false;
  out.i1 = out.i2 = -1;
  let hv = -1, hm = -1;
  for (let j = 0; j < ns; j++) {
    if (j === exclude) continue;
    if (m[j] > hm) { hm = m[j]; hv = j; }
  }
  if (hv < 0) return out;
  let best = -1, bestRH = Infinity;
  for (let j = 0; j < ns; j++) {
    if (j === exclude || m[j] <= mSelf) continue;
    const dx = px - x[j], dy = py - y[j];
    const d2 = dx * dx + dy * dy;
    let rH = Infinity;
    if (j !== hv) {
      const ex = x[j] - x[hv], ey = y[j] - y[hv];
      rH = Math.sqrt(ex * ex + ey * ey) * Math.cbrt(m[j] / (3 * m[hv]));
    }
    if (d2 < rH * rH && (best < 0 || rH < bestRH)) { best = j; bestRH = rH; }
  }
  if (best < 0) best = hv;
  const dB = Math.hypot(px - x[best], py - y[best]);
  let partner = -1, pmass = 0;
  for (let k = 0; k < ns; k++) {
    if (k === best || k === exclude) continue;
    if (m[k] > 0.05 * m[best] && m[k] > mSelf && m[k] > pmass) {
      const dk = Math.hypot(x[k] - x[best], y[k] - y[best]);
      if (dk < 0.6 * dB) { partner = k; pmass = m[k]; }
    }
  }
  out.ok = true;
  out.i1 = best;
  out.i2 = partner;
  if (partner < 0) {
    out.M = m[best];
    out.x = x[best];
    out.y = y[best];
    out.vx = sim.vx[best];
    out.vy = sim.vy[best];
  } else {
    const M = m[best] + m[partner];
    out.M = M;
    out.x = (m[best] * x[best] + m[partner] * x[partner]) / M;
    out.y = (m[best] * y[best] + m[partner] * y[partner]) / M;
    out.vx = (m[best] * sim.vx[best] + m[partner] * sim.vx[partner]) / M;
    out.vy = (m[best] * sim.vy[best] + m[partner] * sim.vy[partner]) / M;
  }
  return out;
}

export function findAttractor(sim: Sim, i: number, out: Attractor): Attractor {
  return findAttractorAt(sim, sim.x[i], sim.y[i], sim.m[i], i, out);
}

/** refresh the attractor's state from its (still valid) indices */
export function refreshAttractor(sim: Sim, a: Attractor): boolean {
  const ns = sim.ns;
  if (!a.ok || a.i1 < 0 || a.i1 >= ns || (a.i2 >= ns)) return false;
  const m = sim.m;
  if (a.i2 < 0) {
    a.M = m[a.i1]; a.x = sim.x[a.i1]; a.y = sim.y[a.i1]; a.vx = sim.vx[a.i1]; a.vy = sim.vy[a.i1];
  } else {
    const m1 = m[a.i1], m2 = m[a.i2], M = m1 + m2;
    a.M = M;
    a.x = (m1 * sim.x[a.i1] + m2 * sim.x[a.i2]) / M;
    a.y = (m1 * sim.y[a.i1] + m2 * sim.y[a.i2]) / M;
    a.vx = (m1 * sim.vx[a.i1] + m2 * sim.vx[a.i2]) / M;
    a.vy = (m1 * sim.vy[a.i1] + m2 * sim.vy[a.i2]) / M;
  }
  return true;
}

export interface Diagnostics {
  E: number;
  K: number;
  U: number;
  L: number;
  M: number;
  px: number;
  py: number;
  cmx: number;
  cmy: number;
  vcm: number;
  exact: boolean;
}

// ───────────────────────────────────────────────────────────── simulation
export class Sim {
  cap = 0;
  n = 0;
  ns = 0;
  x = new Float64Array(0);
  y = new Float64Array(0);
  vx = new Float64Array(0);
  vy = new Float64Array(0);
  ax = new Float64Array(0);
  ay = new Float64Array(0);
  m = new Float64Array(0);
  r = new Float64Array(0);
  tau2 = new Float64Array(0);
  kind = new Uint8Array(0);
  flags = new Uint8Array(0);
  id = new Int32Array(0);
  color = new Uint32Array(0);
  name: (string | null)[] = [];

  // scratch
  private bx = new Float64Array(0);
  private by = new Float64Array(0);
  private bvx = new Float64Array(0);
  private bvy = new Float64Array(0);
  private kx = new Float64Array(0);
  private ky = new Float64Array(0);
  private kvx = new Float64Array(0);
  private kvy = new Float64Array(0);
  private gx = new Float64Array(0);
  private gy = new Float64Array(0);
  private hvx = new Float64Array(0);
  private hvy = new Float64Array(0);
  /** source state at the start of the step (for Hermite interpolation) */
  private p0x = new Float64Array(0);
  private p0y = new Float64Array(0);
  private p0vx = new Float64Array(0);
  private p0vy = new Float64Array(0);
  /** interpolated source state */
  private ix = new Float64Array(0);
  private iy = new Float64Array(0);
  private ivx = new Float64Array(0);
  private ivy = new Float64Array(0);
  private lvl = new Int32Array(0);
  private lvlOrder = new Int32Array(0);
  private lvlCounts = new Int32Array(17);
  private lvlStarts = new Int32Array(17);
  private sortKey = new Float64Array(0);
  private order = new Int32Array(0);
  private orderN = -1;
  private pairA: number[] = [];
  private pairB: number[] = [];

  // settings
  G = G_AU;
  eps = 0;
  eta = 0.02;
  integrator: IntegratorId = 'yoshida';
  collision: CollisionMode = 'merge';
  gr = false;
  grFactor = 1;
  theta = 0.7;
  bhHi = 420;
  bhLo = 320;
  maxTracerLevel = 10;

  // state
  t = 0;
  nextId = 1;
  useBH = false;
  tree = new QuadTree();
  private srcTree = new QuadTree();
  structureDirty = true;
  private primed = false;
  private stepH = 0;

  // diagnostics
  tauMin = Infinity;
  lastH = 0;
  interactions = 0;
  forceEvals = 0;
  eOffset = 0;
  lOffset = 0;
  mergers = 0;
  absorbed = 0;
  events: CollisionEvent[] = [];
  maxLevelUsed = 0;

  // ─────────────────────────────── storage
  ensure(need: number) {
    if (need <= this.cap) return;
    const cap = Math.max(need, Math.ceil(this.cap * 1.6), 64);
    const f = (a: Float64Array) => {
      const b = new Float64Array(cap);
      b.set(a);
      return b;
    };
    const u8 = (a: Uint8Array) => {
      const b = new Uint8Array(cap);
      b.set(a);
      return b;
    };
    this.x = f(this.x); this.y = f(this.y); this.vx = f(this.vx); this.vy = f(this.vy);
    this.ax = f(this.ax); this.ay = f(this.ay); this.m = f(this.m); this.r = f(this.r); this.tau2 = f(this.tau2);
    this.kind = u8(this.kind); this.flags = u8(this.flags);
    const id = new Int32Array(cap); id.set(this.id); this.id = id;
    const col = new Uint32Array(cap); col.set(this.color); this.color = col;
    const z = () => new Float64Array(cap);
    this.bx = z(); this.by = z(); this.bvx = z(); this.bvy = z();
    this.kx = z(); this.ky = z(); this.kvx = z(); this.kvy = z();
    this.gx = z(); this.gy = z(); this.hvx = z(); this.hvy = z();
    this.p0x = z(); this.p0y = z(); this.p0vx = z(); this.p0vy = z();
    this.ix = z(); this.iy = z(); this.ivx = z(); this.ivy = z();
    this.lvl = new Int32Array(cap); this.lvlOrder = new Int32Array(cap);
    this.sortKey = z(); this.order = new Int32Array(cap);
    this.orderN = -1;
    this.cap = cap;
  }

  private copyBody(from: number, to: number) {
    this.x[to] = this.x[from]; this.y[to] = this.y[from];
    this.vx[to] = this.vx[from]; this.vy[to] = this.vy[from];
    this.ax[to] = this.ax[from]; this.ay[to] = this.ay[from];
    this.m[to] = this.m[from]; this.r[to] = this.r[from]; this.tau2[to] = this.tau2[from];
    this.kind[to] = this.kind[from]; this.flags[to] = this.flags[from];
    this.id[to] = this.id[from]; this.color[to] = this.color[from];
    this.name[to] = this.name[from];
  }

  clear() {
    this.n = 0;
    this.ns = 0;
    this.name.length = 0;
    this.t = 0;
    this.eOffset = 0;
    this.lOffset = 0;
    this.mergers = 0;
    this.absorbed = 0;
    this.events.length = 0;
    this.structureDirty = true;
    this.primed = false;
    this.tauMin = Infinity;
    this.useBH = false;
  }

  add(b: BodySpec): number {
    this.ensure(this.n + 1);
    let i: number;
    if (b.m > 0) {
      if (this.n > this.ns) this.copyBody(this.ns, this.n);
      i = this.ns;
      this.ns++;
      this.n++;
    } else {
      i = this.n;
      this.n++;
    }
    this.x[i] = b.x; this.y[i] = b.y; this.vx[i] = b.vx; this.vy[i] = b.vy;
    this.ax[i] = 0; this.ay[i] = 0;
    this.m[i] = Math.max(0, b.m);
    this.r[i] = Math.max(0, b.r ?? 0);
    this.tau2[i] = Infinity;
    this.kind[i] = b.kind ?? (b.m > 0 ? KIND.planet : KIND.tracer);
    this.flags[i] = b.flags ?? 0;
    this.color[i] = b.color ?? 0xcccccc;
    this.name[i] = b.name ?? null;
    const id = this.nextId++;
    this.id[i] = id;
    this.structureDirty = true;
    this.primed = false;
    return id;
  }

  remove(i: number) {
    if (i < 0 || i >= this.n) return;
    if (i < this.ns) {
      const lastS = this.ns - 1;
      if (i !== lastS) this.copyBody(lastS, i);
      if (this.n - 1 !== lastS) this.copyBody(this.n - 1, lastS);
      this.ns--;
      this.n--;
    } else {
      if (i !== this.n - 1) this.copyBody(this.n - 1, i);
      this.n--;
    }
    this.name.length = this.n;
    this.structureDirty = true;
  }

  indexOf(id: number): number {
    if (id <= 0) return -1;
    const ids = this.id;
    for (let i = 0, n = this.n; i < n; i++) if (ids[i] === id) return i;
    return -1;
  }

  /** mark that positions/velocities were edited externally (forces & τ must be recomputed) */
  touch() {
    this.primed = false;
    this.structureDirty = true;
  }

  get grActive() {
    return this.gr && this.grFactor > 0 && !this.useBH && this.ns <= 600;
  }

  // ─────────────────────────────── forces
  private chooseSolver() {
    if (!this.useBH && this.ns > this.bhHi) this.useBH = true;
    else if (this.useBH && this.ns < this.bhLo) this.useBH = false;
  }

  /** Newtonian acceleration of all sources at (x, y); also τ² per source. */
  accSources() {
    const ns = this.ns;
    const x = this.x, y = this.y, m = this.m, ax = this.ax, ay = this.ay, tau2 = this.tau2;
    const G = this.G, e2 = this.eps * this.eps;
    this.forceEvals++;
    if (ns === 0) return;
    if (this.useBH) {
      const tr = this.srcTree;
      tr.interactions = 0;
      tr.build(x, y, m, ns);
      const th2 = this.theta * this.theta;
      for (let i = 0; i < ns; i++) {
        tr.walk(x[i], y[i], i, m[i], G, e2, th2, false);
        ax[i] = G * tr.fx;
        ay[i] = G * tr.fy;
        tau2[i] = tr.t2;
      }
      this.interactions += tr.interactions;
      return;
    }
    for (let i = 0; i < ns; i++) {
      ax[i] = 0;
      ay[i] = 0;
      tau2[i] = 0;
    }
    for (let i = 0; i < ns; i++) {
      const xi = x[i], yi = y[i], mi = m[i];
      let axi = 0, ayi = 0, ki = tau2[i];
      for (let j = i + 1; j < ns; j++) {
        const dx = x[j] - xi, dy = y[j] - yi;
        let r2 = dx * dx + dy * dy + e2;
        if (r2 < 1e-24) r2 = 1e-24;
        const inv = 1 / (r2 * Math.sqrt(r2));
        const mj = m[j];
        axi += mj * inv * dx;
        ayi += mj * inv * dy;
        ax[j] -= mi * inv * dx;
        ay[j] -= mi * inv * dy;
        const kk = inv * (mi + mj);
        if (kk > ki) ki = kk;
        if (kk > tau2[j]) tau2[j] = kk;
      }
      ax[i] += axi;
      ay[i] += ayi;
      tau2[i] = ki;
    }
    for (let i = 0; i < ns; i++) {
      ax[i] *= G;
      ay[i] *= G;
      const kk = tau2[i];
      tau2[i] = kk > 0 ? 1 / (G * kk) : Infinity;
    }
    this.interactions += (ns * (ns - 1)) / 2;
  }

  /** 1PN relative acceleration, split by mass between partners: writes gx, gy for velocities (vxA, vyA). */
  private grSources(vxA: Float64Array, vyA: Float64Array) {
    const ns = this.ns, x = this.x, y = this.y, m = this.m, gx = this.gx, gy = this.gy, fl = this.flags;
    const k = this.grFactor / (C_AU * C_AU);
    const e2 = this.eps * this.eps;
    for (let i = 0; i < ns; i++) { gx[i] = 0; gy[i] = 0; }
    for (let i = 0; i < ns; i++) {
      if (fl[i] & FLAG.noGR) continue;
      for (let j = i + 1; j < ns; j++) {
        if (fl[j] & FLAG.noGR) continue;
        const M = m[i] + m[j];
        const rx = x[i] - x[j], ry = y[i] - y[j];
        const r2 = rx * rx + ry * ry + e2;
        if (r2 < 1e-20) continue;
        const r = Math.sqrt(r2);
        const vx = vxA[i] - vxA[j], vy = vyA[i] - vyA[j];
        const GM = this.G * M;
        const v2 = vx * vx + vy * vy;
        const rv = rx * vx + ry * vy;
        const pre = (GM * k) / (r2 * r);
        const A = 4 * GM / r - v2;
        const arx = pre * (A * rx + 4 * rv * vx);
        const ary = pre * (A * ry + 4 * rv * vy);
        const wi = m[j] / M, wj = m[i] / M;
        gx[i] += wi * arx; gy[i] += wi * ary;
        gx[j] -= wj * arx; gy[j] -= wj * ary;
      }
    }
  }

  private driftSources(dt: number) {
    const ns = this.ns, x = this.x, y = this.y, vx = this.vx, vy = this.vy, fl = this.flags;
    for (let i = 0; i < ns; i++) {
      if (fl[i] & FLAG.pinned) continue;
      x[i] += dt * vx[i];
      y[i] += dt * vy[i];
    }
  }

  private kickSources(dt: number) {
    const ns = this.ns, vx = this.vx, vy = this.vy, ax = this.ax, ay = this.ay, fl = this.flags;
    if (!this.grActive) {
      for (let i = 0; i < ns; i++) {
        if (fl[i] & FLAG.pinned) continue;
        vx[i] += dt * ax[i];
        vy[i] += dt * ay[i];
      }
      return;
    }
    // velocity-dependent 1PN term: one fixed-point (implicit-midpoint) iteration
    const gx = this.gx, gy = this.gy, hvx = this.hvx, hvy = this.hvy;
    this.grSources(vx, vy);
    for (let i = 0; i < ns; i++) {
      hvx[i] = vx[i] + 0.5 * dt * (ax[i] + gx[i]);
      hvy[i] = vy[i] + 0.5 * dt * (ay[i] + gy[i]);
    }
    this.grSources(hvx, hvy);
    for (let i = 0; i < ns; i++) {
      if (fl[i] & FLAG.pinned) continue;
      vx[i] += dt * (ax[i] + gx[i]);
      vy[i] += dt * (ay[i] + gy[i]);
    }
  }

  private stepSources(h: number) {
    const ns = this.ns;
    if (ns === 0) return;
    switch (this.integrator) {
      case 'leapfrog':
        this.driftSources(0.5 * h);
        this.accSources();
        this.kickSources(h);
        this.driftSources(0.5 * h);
        break;
      case 'yoshida':
        this.driftSources(YC[0] * h);
        this.accSources();
        this.kickSources(YD[0] * h);
        this.driftSources(YC[1] * h);
        this.accSources();
        this.kickSources(YD[1] * h);
        this.driftSources(YC[2] * h);
        this.accSources();
        this.kickSources(YD[2] * h);
        this.driftSources(YC[3] * h);
        break;
      case 'euler': {
        this.accSources();
        const gr = this.grActive;
        if (gr) this.grSources(this.vx, this.vy);
        const x = this.x, y = this.y, vx = this.vx, vy = this.vy, ax = this.ax, ay = this.ay, fl = this.flags;
        for (let i = 0; i < ns; i++) {
          if (fl[i] & FLAG.pinned) continue;
          const vxi = vx[i], vyi = vy[i];
          vx[i] += h * (ax[i] + (gr ? this.gx[i] : 0));
          vy[i] += h * (ay[i] + (gr ? this.gy[i] : 0));
          x[i] += h * vxi;
          y[i] += h * vyi;
        }
        break;
      }
      case 'rk4': {
        const x = this.x, y = this.y, vx = this.vx, vy = this.vy, ax = this.ax, ay = this.ay, fl = this.flags;
        const bx = this.bx, by = this.by, bvx = this.bvx, bvy = this.bvy;
        const kx = this.kx, ky = this.ky, kvx = this.kvx, kvy = this.kvy;
        const gr = this.grActive;
        for (let i = 0; i < ns; i++) {
          bx[i] = x[i]; by[i] = y[i]; bvx[i] = vx[i]; bvy[i] = vy[i];
          kx[i] = 0; ky[i] = 0; kvx[i] = 0; kvy[i] = 0;
        }
        const W = [1, 2, 2, 1];
        const C = [0.5, 0.5, 1];
        for (let s = 0; s < 4; s++) {
          this.accSources();
          if (gr) this.grSources(vx, vy);
          const w = W[s];
          for (let i = 0; i < ns; i++) {
            const dvx = ax[i] + (gr ? this.gx[i] : 0), dvy = ay[i] + (gr ? this.gy[i] : 0);
            const dxx = vx[i], dyy = vy[i];
            kx[i] += w * dxx; ky[i] += w * dyy; kvx[i] += w * dvx; kvy[i] += w * dvy;
            if (s < 3) {
              if (fl[i] & FLAG.pinned) continue;
              const c = C[s] * h;
              x[i] = bx[i] + c * dxx;
              y[i] = by[i] + c * dyy;
              vx[i] = bvx[i] + c * dvx;
              vy[i] = bvy[i] + c * dvy;
            }
          }
        }
        for (let i = 0; i < ns; i++) {
          if (fl[i] & FLAG.pinned) { x[i] = bx[i]; y[i] = by[i]; vx[i] = bvx[i]; vy[i] = bvy[i]; continue; }
          x[i] = bx[i] + (h / 6) * kx[i];
          y[i] = by[i] + (h / 6) * ky[i];
          vx[i] = bvx[i] + (h / 6) * kvx[i];
          vy[i] = bvy[i] + (h / 6) * kvy[i];
        }
        break;
      }
    }
  }

  // ─────────────────────────────── tracers (sub-cycled test particles)
  /** Hermite-interpolate source state at fraction u ∈ [0,1] of the current step. */
  private interpSources(u: number, withVel: boolean) {
    const ns = this.ns, h = this.stepH;
    const p0x = this.p0x, p0y = this.p0y, v0x = this.p0vx, v0y = this.p0vy;
    const x = this.x, y = this.y, vx = this.vx, vy = this.vy;
    const ix = this.ix, iy = this.iy;
    if (u <= 0) {
      for (let j = 0; j < ns; j++) { ix[j] = p0x[j]; iy[j] = p0y[j]; }
      if (withVel) for (let j = 0; j < ns; j++) { this.ivx[j] = v0x[j]; this.ivy[j] = v0y[j]; }
    } else if (u >= 1) {
      for (let j = 0; j < ns; j++) { ix[j] = x[j]; iy[j] = y[j]; }
      if (withVel) for (let j = 0; j < ns; j++) { this.ivx[j] = vx[j]; this.ivy[j] = vy[j]; }
    } else {
      const s = u, s2 = s * s, s3 = s2 * s;
      const h00 = 2 * s3 - 3 * s2 + 1, h10 = (s3 - 2 * s2 + s) * h, h01 = -2 * s3 + 3 * s2, h11 = (s3 - s2) * h;
      for (let j = 0; j < ns; j++) {
        ix[j] = h00 * p0x[j] + h10 * v0x[j] + h01 * x[j] + h11 * vx[j];
        iy[j] = h00 * p0y[j] + h10 * v0y[j] + h01 * y[j] + h11 * vy[j];
      }
      if (withVel) {
        const d00 = (6 * s2 - 6 * s) / h, d10 = 3 * s2 - 4 * s + 1, d01 = (-6 * s2 + 6 * s) / h, d11 = 3 * s2 - 2 * s;
        for (let j = 0; j < ns; j++) {
          this.ivx[j] = d00 * p0x[j] + d10 * v0x[j] + d01 * x[j] + d11 * vx[j];
          this.ivy[j] = d00 * p0y[j] + d10 * v0y[j] + d01 * y[j] + d11 * vy[j];
        }
      }
    }
    if (this.useBH) this.tree.build(ix, iy, this.m, ns);
  }

  /** accelerations of tracers list[a..b) against the interpolated sources */
  private accTracers(list: Int32Array, a: number, b: number) {
    const ns = this.ns, ix = this.ix, iy = this.iy, m = this.m;
    const x = this.x, y = this.y, ax = this.ax, ay = this.ay, tau2 = this.tau2;
    const G = this.G, e2 = this.eps * this.eps;
    if (ns === 0) {
      for (let q = a; q < b; q++) { const i = list[q]; ax[i] = 0; ay[i] = 0; tau2[i] = Infinity; }
      return;
    }
    if (this.useBH) {
      const tr = this.tree;
      tr.interactions = 0;
      const th2 = this.theta * this.theta;
      for (let q = a; q < b; q++) {
        const i = list[q];
        tr.walk(x[i], y[i], -1, 0, G, e2, th2, false);
        ax[i] = G * tr.fx;
        ay[i] = G * tr.fy;
        tau2[i] = tr.t2;
      }
      this.interactions += tr.interactions;
      return;
    }
    for (let q = a; q < b; q++) {
      const i = list[q];
      const xi = x[i], yi = y[i];
      let axi = 0, ayi = 0, ki = 0;
      for (let j = 0; j < ns; j++) {
        const dx = ix[j] - xi, dy = iy[j] - yi;
        let r2 = dx * dx + dy * dy + e2;
        if (r2 < 1e-24) r2 = 1e-24;
        const inv = 1 / (r2 * Math.sqrt(r2));
        const mj = m[j];
        axi += mj * inv * dx;
        ayi += mj * inv * dy;
        const kk = inv * mj;
        if (kk > ki) ki = kk;
      }
      ax[i] = G * axi;
      ay[i] = G * ayi;
      tau2[i] = ki > 0 ? 1 / (G * ki) : Infinity;
    }
    this.interactions += (b - a) * ns;
  }

  /** test-particle 1PN acceleration about each source (into gx, gy) for velocities vA */
  private grTracers(list: Int32Array, a: number, b: number, vxA: Float64Array, vyA: Float64Array) {
    const ns = this.ns, ix = this.ix, iy = this.iy, ivx = this.ivx, ivy = this.ivy, m = this.m;
    const x = this.x, y = this.y, gx = this.gx, gy = this.gy, fl = this.flags;
    const k = this.grFactor / (C_AU * C_AU);
    const e2 = this.eps * this.eps;
    for (let q = a; q < b; q++) {
      const i = list[q];
      let sx = 0, sy = 0;
      if (!(fl[i] & FLAG.noGR)) {
        for (let j = 0; j < ns; j++) {
          if (fl[j] & FLAG.noGR) continue;
          const rx = x[i] - ix[j], ry = y[i] - iy[j];
          const r2 = rx * rx + ry * ry + e2;
          if (r2 < 1e-20) continue;
          const r = Math.sqrt(r2);
          const vx = vxA[i] - ivx[j], vy = vyA[i] - ivy[j];
          const GM = this.G * m[j];
          const pre = (GM * k) / (r2 * r);
          const A = 4 * GM / r - (vx * vx + vy * vy);
          const rv = rx * vx + ry * vy;
          sx += pre * (A * rx + 4 * rv * vx);
          sy += pre * (A * ry + 4 * rv * vy);
        }
      }
      gx[i] = sx;
      gy[i] = sy;
    }
  }

  private kickTracers(list: Int32Array, a: number, b: number, dt: number, gr: boolean) {
    const vx = this.vx, vy = this.vy, ax = this.ax, ay = this.ay, fl = this.flags;
    if (!gr) {
      for (let q = a; q < b; q++) {
        const i = list[q];
        if (fl[i] & FLAG.pinned) continue;
        vx[i] += dt * ax[i];
        vy[i] += dt * ay[i];
      }
      return;
    }
    const gx = this.gx, gy = this.gy, hvx = this.hvx, hvy = this.hvy;
    this.grTracers(list, a, b, vx, vy);
    for (let q = a; q < b; q++) {
      const i = list[q];
      hvx[i] = vx[i] + 0.5 * dt * (ax[i] + gx[i]);
      hvy[i] = vy[i] + 0.5 * dt * (ay[i] + gy[i]);
    }
    this.grTracers(list, a, b, hvx, hvy);
    for (let q = a; q < b; q++) {
      const i = list[q];
      if (fl[i] & FLAG.pinned) continue;
      vx[i] += dt * (ax[i] + gx[i]);
      vy[i] += dt * (ay[i] + gy[i]);
    }
  }

  private driftTracers(list: Int32Array, a: number, b: number, dt: number) {
    const x = this.x, y = this.y, vx = this.vx, vy = this.vy, fl = this.flags;
    for (let q = a; q < b; q++) {
      const i = list[q];
      if (fl[i] & FLAG.pinned) continue;
      x[i] += dt * vx[i];
      y[i] += dt * vy[i];
    }
  }

  private stepTracerGroup(list: Int32Array, a: number, b: number, k: number, h: number) {
    const nsub = 1 << k;
    const hs = h / nsub;
    const gr = this.grActive;
    const x = this.x, y = this.y, vx = this.vx, vy = this.vy, ax = this.ax, ay = this.ay, fl = this.flags;
    for (let s = 0; s < nsub; s++) {
      const u0 = s / nsub;
      const du = 1 / nsub;
      switch (this.integrator) {
        case 'leapfrog':
          this.driftTracers(list, a, b, 0.5 * hs);
          this.interpSources(u0 + 0.5 * du, gr);
          this.accTracers(list, a, b);
          this.kickTracers(list, a, b, hs, gr);
          this.driftTracers(list, a, b, 0.5 * hs);
          break;
        case 'yoshida':
          for (let st = 0; st < 3; st++) {
            this.driftTracers(list, a, b, YC[st] * hs);
            this.interpSources(u0 + YT[st] * du, gr);
            this.accTracers(list, a, b);
            this.kickTracers(list, a, b, YD[st] * hs, gr);
          }
          this.driftTracers(list, a, b, YC[3] * hs);
          break;
        case 'euler':
          this.interpSources(u0, gr);
          this.accTracers(list, a, b);
          if (gr) this.grTracers(list, a, b, vx, vy);
          for (let q = a; q < b; q++) {
            const i = list[q];
            if (fl[i] & FLAG.pinned) continue;
            const vxi = vx[i], vyi = vy[i];
            vx[i] += hs * (ax[i] + (gr ? this.gx[i] : 0));
            vy[i] += hs * (ay[i] + (gr ? this.gy[i] : 0));
            x[i] += hs * vxi;
            y[i] += hs * vyi;
          }
          break;
        case 'rk4': {
          const bx = this.bx, by = this.by, bvx = this.bvx, bvy = this.bvy;
          const kx = this.kx, ky = this.ky, kvx = this.kvx, kvy = this.kvy;
          for (let q = a; q < b; q++) {
            const i = list[q];
            bx[i] = x[i]; by[i] = y[i]; bvx[i] = vx[i]; bvy[i] = vy[i];
            kx[i] = 0; ky[i] = 0; kvx[i] = 0; kvy[i] = 0;
          }
          const W = [1, 2, 2, 1];
          const U = [0, 0.5, 0.5, 1];
          const C = [0.5, 0.5, 1];
          for (let st = 0; st < 4; st++) {
            this.interpSources(u0 + U[st] * du, gr);
            this.accTracers(list, a, b);
            if (gr) this.grTracers(list, a, b, vx, vy);
            const w = W[st];
            for (let q = a; q < b; q++) {
              const i = list[q];
              const dvx = ax[i] + (gr ? this.gx[i] : 0), dvy = ay[i] + (gr ? this.gy[i] : 0);
              const dxx = vx[i], dyy = vy[i];
              kx[i] += w * dxx; ky[i] += w * dyy; kvx[i] += w * dvx; kvy[i] += w * dvy;
              if (st < 3 && !(fl[i] & FLAG.pinned)) {
                const c = C[st] * hs;
                x[i] = bx[i] + c * dxx;
                y[i] = by[i] + c * dyy;
                vx[i] = bvx[i] + c * dvx;
                vy[i] = bvy[i] + c * dvy;
              }
            }
          }
          for (let q = a; q < b; q++) {
            const i = list[q];
            if (fl[i] & FLAG.pinned) { x[i] = bx[i]; y[i] = by[i]; vx[i] = bvx[i]; vy[i] = bvy[i]; continue; }
            x[i] = bx[i] + (hs / 6) * kx[i];
            y[i] = by[i] + (hs / 6) * ky[i];
            vx[i] = bvx[i] + (hs / 6) * kvx[i];
            vy[i] = bvy[i] + (hs / 6) * kvy[i];
          }
          break;
        }
      }
    }
  }

  private stepTracers(h: number) {
    const n = this.n, ns = this.ns;
    if (n === ns) return;
    const eta = this.eta;
    const maxK = Math.min(14, this.useBH ? Math.min(3, this.maxTracerLevel) : this.maxTracerLevel);
    const counts = this.lvlCounts;
    counts.fill(0);
    const lvl = this.lvl, tau2 = this.tau2;
    let maxUsed = 0;
    // anticipate close approaches inside this step: straight-line closest approach to each source
    const look = !this.useBH && ns <= 64;
    const x = this.x, y = this.y, vx = this.vx, vy = this.vy, m = this.m;
    const p0x = this.p0x, p0y = this.p0y, e2 = this.eps * this.eps, G = this.G;
    for (let i = ns; i < n; i++) {
      let t2 = tau2[i];
      if (look) {
        const xi = x[i], yi = y[i], vxi = vx[i], vyi = vy[i];
        for (let j = 0; j < ns; j++) {
          const rx = xi - p0x[j], ry = yi - p0y[j];
          const wx = vxi - vx[j], wy = vyi - vy[j];
          const w2 = wx * wx + wy * wy;
          let ts = w2 > 0 ? -(rx * wx + ry * wy) / w2 : 0;
          if (ts <= 0) continue;
          if (ts > h) ts = h;
          const dx = rx + wx * ts, dy = ry + wy * ts;
          const d2 = dx * dx + dy * dy + e2;
          const tt = (d2 * Math.sqrt(d2)) / (G * m[j]);
          if (tt < t2) t2 = tt;
        }
      }
      let k = 0;
      if (Number.isFinite(t2) && t2 > 0) {
        const ratio = h / (eta * Math.sqrt(t2));
        if (ratio > 1) k = Math.min(maxK, Math.ceil(Math.log2(ratio)));
      }
      lvl[i] = k;
      counts[k + 1]++;
      if (k > maxUsed) maxUsed = k;
    }
    this.maxLevelUsed = maxUsed;
    for (let k = 1; k <= maxK + 1; k++) counts[k] += counts[k - 1];
    const starts = this.lvlStarts;
    starts.set(counts);
    const order = this.lvlOrder;
    for (let i = ns; i < n; i++) order[starts[lvl[i]]++] = i;
    for (let k = 0; k <= maxK; k++) {
      const a = counts[k], b = counts[k + 1];
      if (b > a) this.stepTracerGroup(order, a, b, k, h);
    }
  }

  // ─────────────────────────────── stepping
  /** compute accelerations and τ for the current state (after edits / preset load) */
  prime() {
    this.chooseSolver();
    this.accSources();
    this.updateTauMin();
    const n = this.n, ns = this.ns;
    if (n > ns) {
      this.stepH = 1;
      const list = this.lvlOrder;
      for (let i = ns; i < n; i++) list[i - ns] = i;
      for (let j = 0; j < ns; j++) {
        this.p0x[j] = this.x[j]; this.p0y[j] = this.y[j]; this.p0vx[j] = this.vx[j]; this.p0vy[j] = this.vy[j];
      }
      this.interpSources(0, false);
      this.accTracers(list, 0, n - ns);
    }
    this.primed = true;
  }

  private updateTauMin() {
    let tm = Infinity;
    const tau2 = this.tau2;
    for (let i = 0, ns = this.ns; i < ns; i++) if (tau2[i] < tm) tm = tau2[i];
    this.tauMin = Math.sqrt(tm);
  }

  /** power-of-two step from the close-encounter timescale, capped at hcap */
  suggestStep(hcap: number): number {
    if (!this.primed) this.prime();
    let h = hcap;
    if (Number.isFinite(this.tauMin) && this.tauMin > 0) h = Math.min(h, this.eta * this.tauMin);
    h = pow2floor(h);
    return Math.max(h, 1e-14);
  }

  /** advance by one step of size h */
  step(h: number) {
    if (!this.primed) this.prime();
    this.chooseSolver();
    const ns = this.ns;
    this.stepH = h;
    if (this.n > ns) {
      for (let j = 0; j < ns; j++) {
        this.p0x[j] = this.x[j]; this.p0y[j] = this.y[j]; this.p0vx[j] = this.vx[j]; this.p0vy[j] = this.vy[j];
      }
    }
    this.stepSources(h);
    this.updateTauMin();
    this.stepTracers(h);
    this.t += h;
    this.lastH = h;
    if (this.collision !== 'none') this.collide();
    this.sanitize();
  }

  // ─────────────────────────────── collisions
  private collide() {
    const n = this.n, ns = this.ns;
    if (n < 2 || ns === 0) return;
    const x = this.x, y = this.y, r = this.r, key = this.sortKey;
    // any source with a radius at all?
    let anyR = false;
    for (let i = 0; i < ns; i++) if (r[i] > 0) { anyR = true; break; }
    if (!anyR) return;
    for (let i = 0; i < n; i++) key[i] = x[i] - r[i];
    const order = this.order;
    if (this.orderN !== n || this.structureDirty) {
      for (let i = 0; i < n; i++) order[i] = i;
      const sub = order.subarray(0, n);
      sub.sort((a, b) => key[a] - key[b]);
      this.orderN = n;
      this.structureDirty = false;
    } else {
      // insertion sort (temporal coherence) with bail-out
      let work = 0;
      const limit = 16 * n + 1024;
      let ok = true;
      for (let a = 1; a < n && ok; a++) {
        const v = order[a];
        const kv = key[v];
        let b = a - 1;
        while (b >= 0 && key[order[b]] > kv) {
          order[b + 1] = order[b];
          b--;
          if (++work > limit) { ok = false; break; }
        }
        order[b + 1] = v;
      }
      if (!ok) {
        const sub = order.subarray(0, n);
        sub.sort((a, b) => key[a] - key[b]);
      }
    }
    const pa = this.pairA, pb = this.pairB;
    pa.length = 0;
    pb.length = 0;
    for (let a = 0; a < n; a++) {
      const i = order[a];
      const ri = r[i];
      const hi = x[i] + ri;
      const xi = x[i], yi = y[i];
      const iTr = i >= ns;
      for (let b = a + 1; b < n; b++) {
        const j = order[b];
        if (key[j] > hi) break;
        if (iTr && j >= ns) continue;
        const rr = ri + r[j];
        if (rr <= 0) continue;
        const dx = x[j] - xi, dy = y[j] - yi;
        if (dx * dx + dy * dy < rr * rr) {
          pa.push(this.id[i]);
          pb.push(this.id[j]);
          if (pa.length > 4096) break;
        }
      }
    }
    if (pa.length === 0) return;
    for (let p = 0; p < pa.length; p++) {
      const i = this.indexOf(pa[p]);
      const j = this.indexOf(pb[p]);
      if (i < 0 || j < 0) continue;
      const dx = x[j] - x[i], dy = y[j] - y[i];
      const rr = r[i] + r[j];
      if (dx * dx + dy * dy >= rr * rr) continue;
      this.resolve(i, j);
    }
  }

  /** potential energy of a mass-1 probe at (px,py) from all sources except a, b */
  private phiExcept(px: number, py: number, a: number, b: number): number {
    const ns = this.ns, x = this.x, y = this.y, m = this.m, e2 = this.eps * this.eps;
    let s = 0;
    for (let k = 0; k < ns; k++) {
      if (k === a || k === b) continue;
      const dx = x[k] - px, dy = y[k] - py;
      s -= m[k] / Math.sqrt(dx * dx + dy * dy + e2);
    }
    return this.G * s;
  }

  private resolve(i: number, j: number) {
    const ns = this.ns;
    const x = this.x, y = this.y, vx = this.vx, vy = this.vy, m = this.m, r = this.r;
    const iSrc = i < ns, jSrc = j < ns;
    if (!iSrc && !jSrc) return;
    if (iSrc !== jSrc) {
      // tracer meets a source
      const s = iSrc ? i : j, tr = iSrc ? j : i;
      if (this.collision === 'merge') {
        this.absorbed++;
        this.remove(tr);
      } else {
        const nx0 = x[tr] - x[s], ny0 = y[tr] - y[s];
        const d = Math.hypot(nx0, ny0) || 1e-12;
        const nx = nx0 / d, ny = ny0 / d;
        const rvx = vx[tr] - vx[s], rvy = vy[tr] - vy[s];
        const vn = rvx * nx + rvy * ny;
        if (vn < 0) { vx[tr] -= 2 * vn * nx; vy[tr] -= 2 * vn * ny; }
        x[tr] = x[s] + nx * r[s] * 1.0001;
        y[tr] = y[s] + ny * r[s] * 1.0001;
      }
      return;
    }
    const mi = m[i], mj = m[j], M = mi + mj;
    const e2 = this.eps * this.eps;
    const G = this.G;
    const dx = x[j] - x[i], dy = y[j] - y[i];
    const d = Math.hypot(dx, dy);
    if (this.collision === 'merge') {
      const cx = (mi * x[i] + mj * x[j]) / M, cy = (mi * y[i] + mj * y[j]) / M;
      const cvx = (mi * vx[i] + mj * vx[j]) / M, cvy = (mi * vy[i] + mj * vy[j]) / M;
      const rvx = vx[j] - vx[i], rvy = vy[j] - vy[i];
      const mu = (mi * mj) / M;
      const dK = -0.5 * mu * (rvx * rvx + rvy * rvy);
      const uPair = (G * mi * mj) / Math.sqrt(d * d + e2);
      const uOthers = M * this.phiExcept(cx, cy, i, j) - mi * this.phiExcept(x[i], y[i], i, j) - mj * this.phiExcept(x[j], y[j], i, j);
      const dE = dK + uPair + uOthers;
      const Lb = mi * (x[i] * vy[i] - y[i] * vx[i]) + mj * (x[j] * vy[j] - y[j] * vx[j]);
      const La = M * (cx * cvy - cy * cvx);
      this.eOffset += dE;
      this.lOffset += La - Lb;
      // survivor = heavier body (keeps id, name, selection)
      const keep = mi >= mj ? i : j, gone = keep === i ? j : i;
      const kk = this.kind[keep], kg = this.kind[gone];
      const pri = (k: number) => (k === KIND.bh ? 4 : k === KIND.star ? 3 : k === KIND.planet || k === KIND.probe ? 2 : 1);
      let kind = pri(kk) >= pri(kg) ? kk : kg;
      if (kind === KIND.dust && M > 1e-6) kind = KIND.planet;
      if ((kind === KIND.planet || kind === KIND.dust) && M >= 0.075) kind = KIND.star;
      let rad = Math.cbrt(r[i] * r[i] * r[i] + r[j] * r[j] * r[j]);
      if (kind === KIND.bh) rad = Math.max(r[kk === KIND.bh ? keep : gone], 0.004 * Math.cbrt(M / 10));
      // colour: mass-weighted blend
      const ca = this.color[keep], cb = this.color[gone];
      const wa = m[keep] / M, wb = 1 - wa;
      const blend = (sh: number) => Math.round(((ca >> sh) & 255) * wa + ((cb >> sh) & 255) * wb) & 255;
      const col = (blend(16) << 16) | (blend(8) << 8) | blend(0);
      x[keep] = cx; y[keep] = cy; vx[keep] = cvx; vy[keep] = cvy;
      m[keep] = M;
      r[keep] = rad;
      this.kind[keep] = kind;
      this.color[keep] = col;
      this.flags[keep] |= this.flags[gone] & (FLAG.trail | FLAG.label | FLAG.important);
      if (!this.name[keep] && this.name[gone]) this.name[keep] = this.name[gone];
      this.mergers++;
      this.events.push({ x: cx, y: cy, m: M, t: this.t, e: -dK, kind, merged: true });
      if (this.events.length > 512) this.events.splice(0, this.events.length - 512);
      this.remove(gone);
      this.primed = false;
    } else {
      // elastic bounce + positional de-overlap
      const nx = d > 0 ? dx / d : 1, ny = d > 0 ? dy / d : 0;
      const rvx = vx[j] - vx[i], rvy = vy[j] - vy[i];
      const vn = rvx * nx + rvy * ny;
      const Lb = mi * (x[i] * vy[i] - y[i] * vx[i]) + mj * (x[j] * vy[j] - y[j] * vx[j]);
      const ub = -(G * mi * mj) / Math.sqrt(d * d + e2) + mi * this.phiExcept(x[i], y[i], i, j) + mj * this.phiExcept(x[j], y[j], i, j);
      if (vn < 0) {
        const J = (2 * mi * mj * vn) / M;
        vx[i] += (J / mi) * nx; vy[i] += (J / mi) * ny;
        vx[j] -= (J / mj) * nx; vy[j] -= (J / mj) * ny;
        this.events.push({ x: (x[i] + x[j]) / 2, y: (y[i] + y[j]) / 2, m: M, t: this.t, e: 0, kind: this.kind[i], merged: false });
        if (this.events.length > 512) this.events.splice(0, this.events.length - 512);
      }
      const overlap = r[i] + r[j] - d;
      if (overlap > 0) {
        const fi = this.flags[i] & FLAG.pinned ? 0 : this.flags[j] & FLAG.pinned ? 1 : mj / M;
        const fj = 1 - fi;
        x[i] -= nx * overlap * fi * 1.0001; y[i] -= ny * overlap * fi * 1.0001;
        x[j] += nx * overlap * fj * 1.0001; y[j] += ny * overlap * fj * 1.0001;
      }
      const d2 = Math.hypot(x[j] - x[i], y[j] - y[i]);
      const ua = -(G * mi * mj) / Math.sqrt(d2 * d2 + e2) + mi * this.phiExcept(x[i], y[i], i, j) + mj * this.phiExcept(x[j], y[j], i, j);
      const La = mi * (x[i] * vy[i] - y[i] * vx[i]) + mj * (x[j] * vy[j] - y[j] * vx[j]);
      this.eOffset += ua - ub;
      this.lOffset += La - Lb;
    }
  }

  private sanitize() {
    const x = this.x, y = this.y, vx = this.vx, vy = this.vy;
    for (let i = this.n - 1; i >= 0; i--) {
      const s = x[i] + y[i] + vx[i] + vy[i];
      if (!Number.isFinite(s) || Math.abs(x[i]) > 1e7 || Math.abs(y[i]) > 1e7) this.remove(i);
    }
  }

  // ─────────────────────────────── diagnostics
  diagnostics(out?: Diagnostics): Diagnostics {
    const d: Diagnostics = out ?? { E: 0, K: 0, U: 0, L: 0, M: 0, px: 0, py: 0, cmx: 0, cmy: 0, vcm: 0, exact: true };
    const ns = this.ns, x = this.x, y = this.y, vx = this.vx, vy = this.vy, m = this.m;
    const G = this.G, e2 = this.eps * this.eps;
    let K = 0, L = 0, M = 0, px = 0, py = 0, cx = 0, cy = 0;
    for (let i = 0; i < ns; i++) {
      const mi = m[i];
      K += 0.5 * mi * (vx[i] * vx[i] + vy[i] * vy[i]);
      L += mi * (x[i] * vy[i] - y[i] * vx[i]);
      M += mi;
      px += mi * vx[i];
      py += mi * vy[i];
      cx += mi * x[i];
      cy += mi * y[i];
    }
    let U = 0;
    d.exact = ns <= 1600;
    if (d.exact) {
      for (let i = 0; i < ns; i++) {
        const xi = x[i], yi = y[i];
        let s = 0;
        for (let j = i + 1; j < ns; j++) {
          const dx = x[j] - xi, dy = y[j] - yi;
          s += m[j] / Math.sqrt(dx * dx + dy * dy + e2);
        }
        U -= m[i] * s;
      }
      U *= G;
    } else {
      const tr = this.srcTree;
      tr.build(x, y, m, ns);
      const th2 = Math.min(0.25, this.theta * this.theta);
      for (let i = 0; i < ns; i++) {
        tr.walk(x[i], y[i], i, m[i], G, e2, th2, true);
        U += 0.5 * m[i] * tr.phi;
      }
      U *= G;
    }
    if (this.grActive) {
      // 1PN correction to the conserved energy (test-particle form per pair)
      const k = this.grFactor / (C_AU * C_AU);
      const fl = this.flags;
      let e1 = 0;
      for (let i = 0; i < ns; i++) {
        if (fl[i] & FLAG.noGR) continue;
        for (let j = i + 1; j < ns; j++) {
          if (fl[j] & FLAG.noGR) continue;
          const Mp = m[i] + m[j];
          const mu = (m[i] * m[j]) / Mp;
          const rx = x[i] - x[j], ry = y[i] - y[j];
          const r = Math.sqrt(rx * rx + ry * ry + e2);
          const wx = vx[i] - vx[j], wy = vy[i] - vy[j];
          const v2 = wx * wx + wy * wy;
          const u = (G * Mp) / r;
          e1 += mu * k * (0.375 * v2 * v2 + 1.5 * u * v2 + 0.5 * u * u);
        }
      }
      K += e1;
    }
    d.K = K;
    d.U = U;
    d.E = K + U;
    d.L = L;
    d.M = M;
    d.px = px;
    d.py = py;
    d.cmx = M > 0 ? cx / M : 0;
    d.cmy = M > 0 ? cy / M : 0;
    d.vcm = M > 0 ? Math.hypot(px, py) / M : 0;
    return d;
  }

  /** gravitational potential (per unit mass) at a point from the given number of heaviest sources (direct) */
  potentialAt(px: number, py: number): number {
    const ns = this.ns, x = this.x, y = this.y, m = this.m, e2 = this.eps * this.eps;
    let s = 0;
    for (let k = 0; k < ns; k++) {
      const dx = x[k] - px, dy = y[k] - py;
      s -= m[k] / Math.sqrt(dx * dx + dy * dy + e2);
    }
    return this.G * s;
  }

  /** remove all net momentum (shift to the barycentric frame) */
  toBarycentric() {
    const ns = this.ns, n = this.n, m = this.m;
    let M = 0, px = 0, py = 0, cx = 0, cy = 0;
    for (let i = 0; i < ns; i++) {
      M += m[i]; px += m[i] * this.vx[i]; py += m[i] * this.vy[i]; cx += m[i] * this.x[i]; cy += m[i] * this.y[i];
    }
    if (M <= 0) return;
    const vxc = px / M, vyc = py / M, xc = cx / M, yc = cy / M;
    for (let i = 0; i < n; i++) {
      this.vx[i] -= vxc; this.vy[i] -= vyc; this.x[i] -= xc; this.y[i] -= yc;
    }
    this.touch();
  }
}

// ───────────────────────────────────────────────────────────── ghost predictor
export interface GhostBody {
  x: number;
  y: number;
  vx: number;
  vy: number;
  m: number;
  r: number;
}

/**
 * Cheap trajectory forecast: the K heaviest sources plus the ghost body, integrated together
 * with an adaptive kick-drift-kick leapfrog (direct summation, same softening and G).
 */
export class Predictor {
  readonly K = 16;
  px = new Float64Array(17);
  py = new Float64Array(17);
  vx = new Float64Array(17);
  vy = new Float64Array(17);
  ax = new Float64Array(17);
  ay = new Float64Array(17);
  m = new Float64Array(17);
  r = new Float64Array(17);
  maxPts = 2400;
  out = new Float64Array(2 * 2400);
  /** rotating-frame data per point: origin x, y and angle */
  fo = new Float64Array(3 * 2400);
  count = 0;
  hit = false;
  hitName: string | null = null;
  elapsed = 0;
  private srcIdx = new Int32Array(16);

  run(sim: Sim, g: GhostBody, opts: { horizon: number; maxSteps: number; minDist: number; exclude: number; rot: boolean; eta?: number }) {
    // pick the heaviest K sources (excluding the body being dragged)
    const ns = sim.ns;
    const K = this.K;
    let nk = 0;
    const idx = this.srcIdx;
    for (let i = 0; i < ns; i++) {
      if (i === opts.exclude) continue;
      const mi = sim.m[i];
      if (nk < K) {
        let p = nk++;
        while (p > 0 && sim.m[idx[p - 1]] < mi) { idx[p] = idx[p - 1]; p--; }
        idx[p] = i;
      } else if (mi > sim.m[idx[K - 1]]) {
        let p = K - 1;
        while (p > 0 && sim.m[idx[p - 1]] < mi) { idx[p] = idx[p - 1]; p--; }
        idx[p] = i;
      }
    }
    const N = nk + 1;
    const X = this.px, Y = this.py, VX = this.vx, VY = this.vy, M = this.m, R = this.r;
    for (let k = 0; k < nk; k++) {
      const i = idx[k];
      X[k] = sim.x[i]; Y[k] = sim.y[i]; VX[k] = sim.vx[i]; VY[k] = sim.vy[i]; M[k] = sim.m[i]; R[k] = sim.r[i];
    }
    const gI = nk;
    X[gI] = g.x; Y[gI] = g.y; VX[gI] = g.vx; VY[gI] = g.vy; M[gI] = g.m; R[gI] = g.r;
    const G = sim.G, e2 = sim.eps * sim.eps;
    const eta = opts.eta ?? 0.012;
    this.count = 0;
    this.hit = false;
    this.hitName = null;
    const out = this.out, fo = this.fo;
    const minD2 = opts.minDist * opts.minDist;
    let lx = g.x, ly = g.y;
    const record = (force: boolean) => {
      const dx = X[gI] - lx, dy = Y[gI] - ly;
      if (!force && dx * dx + dy * dy < minD2) return;
      if (this.count >= this.maxPts) return;
      const c = this.count++;
      out[2 * c] = X[gI];
      out[2 * c + 1] = Y[gI];
      if (opts.rot && nk >= 2) {
        const m0 = M[0], m1 = M[1], mt = m0 + m1;
        fo[3 * c] = (m0 * X[0] + m1 * X[1]) / mt;
        fo[3 * c + 1] = (m0 * Y[0] + m1 * Y[1]) / mt;
        fo[3 * c + 2] = Math.atan2(Y[1] - Y[0], X[1] - X[0]);
      }
      lx = X[gI];
      ly = Y[gI];
    };
    record(true);
    let tauMin2 = Infinity;
    // only the ghost's own encounters and pairs of dynamically important masses set the step
    const thr = nk > 0 ? 0.01 * M[0] : 0;
    const acc = () => {
      tauMin2 = Infinity;
      for (let i = 0; i < N; i++) { this.ax[i] = 0; this.ay[i] = 0; }
      for (let i = 0; i < N; i++) {
        for (let j = i + 1; j < N; j++) {
          const dx = X[j] - X[i], dy = Y[j] - Y[i];
          let r2 = dx * dx + dy * dy + e2;
          if (r2 < 1e-24) r2 = 1e-24;
          const inv = 1 / (r2 * Math.sqrt(r2));
          this.ax[i] += M[j] * inv * dx; this.ay[i] += M[j] * inv * dy;
          this.ax[j] -= M[i] * inv * dx; this.ay[j] -= M[i] * inv * dy;
          const msum = M[i] + M[j];
          if (msum > 0 && (i === gI || j === gI || (M[i] > thr && M[j] > thr))) {
            const tt = 1 / (inv * G * msum);
            if (tt < tauMin2) tauMin2 = tt;
          }
        }
      }
      for (let i = 0; i < N; i++) { this.ax[i] *= G; this.ay[i] *= G; }
    };
    acc();
    let t = 0;
    const hmax = opts.horizon / 60;
    for (let s = 0; s < opts.maxSteps && t < opts.horizon; s++) {
      let h = eta * Math.sqrt(tauMin2);
      if (!Number.isFinite(h) || h > hmax) h = hmax;
      if (h < opts.horizon * 1e-7) h = opts.horizon * 1e-7;
      for (let i = 0; i < N; i++) { VX[i] += 0.5 * h * this.ax[i]; VY[i] += 0.5 * h * this.ay[i]; }
      for (let i = 0; i < N; i++) { X[i] += h * VX[i]; Y[i] += h * VY[i]; }
      acc();
      for (let i = 0; i < N; i++) { VX[i] += 0.5 * h * this.ax[i]; VY[i] += 0.5 * h * this.ay[i]; }
      t += h;
      for (let k = 0; k < nk; k++) {
        const rr = R[k] + R[gI];
        if (rr <= 0) continue;
        const dx = X[k] - X[gI], dy = Y[k] - Y[gI];
        if (dx * dx + dy * dy < rr * rr) {
          this.hit = true;
          this.hitName = sim.name[idx[k]] ?? null;
          break;
        }
      }
      record(this.hit);
      if (this.hit || this.count >= this.maxPts) break;
    }
    record(true);
    this.elapsed = t;
  }
}
