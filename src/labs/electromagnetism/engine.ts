/**
 * Electromagnetism engine — DOM-free, dependency-free (runs headless under Node).
 *
 * World model: a 3D world that is invariant along z for wires and charged plates
 * (both extend to ±∞ perpendicular to the screen) and contains point charges in
 * the z = 0 plane. Test particles move in full 3D (they can leave the plane when
 * v × B has a z component, e.g. near wires); free source charges are constrained
 * to the plane.
 *
 * Lab units: length u, time s, charge e (elementary charge), mass m_p (proton
 * mass). k_e = 1 and μ0/2π = 1. Hence a proton has q/m = 1 and an electron
 * q/m = −1836.15: every species has its real charge-to-mass ratio. Energies are
 * in e·V (charge × potential). Electric and magnetic scales are independent
 * (quasi-static limit, c → ∞, non-relativistic).
 */

export const K_E = 1;
export const MU0_2PI = 1;
export const FOUR_PI_K = 4 * Math.PI * K_E; // = 1/ε0
/** reference radius of the logarithmic potentials of z-infinite sources (V = 0 at r = POT_REF for a lone plate/cylinder) */
export const POT_REF = 30;
/** potential of a uniformly charged z-infinite cylinder */
export function discPotential(rho: number, R: number, r2: number) {
  const lam = Math.PI * R * R * rho;
  const R2 = R * R;
  return r2 < R2 ? 2 * K_E * lam * Math.log(POT_REF / R) + Math.PI * K_E * rho * (R2 - r2) : K_E * lam * Math.log((POT_REF * POT_REF) / r2);
}

export interface Species {
  id: string;
  name: string;
  symbol: string;
  /** charge in e */
  q: number;
  /** mass in proton masses */
  m: number;
  color: string;
}

const ME = 1 / 1836.15267343;
export const SPECIES: Record<string, Species> = {
  electron: { id: 'electron', name: 'Electron', symbol: 'e⁻', q: -1, m: ME, color: '#56c8ff' },
  positron: { id: 'positron', name: 'Positron', symbol: 'e⁺', q: 1, m: ME, color: '#ff6ad5' },
  proton: { id: 'proton', name: 'Proton', symbol: 'p⁺', q: 1, m: 1, color: '#ffae42' },
  deuteron: { id: 'deuteron', name: 'Deuteron', symbol: 'd⁺', q: 1, m: 1.99900750, color: '#ff7f50' },
  alpha: { id: 'alpha', name: 'Alpha', symbol: 'α²⁺', q: 2, m: 3.97259967, color: '#ffe45c' },
  ne20: { id: 'ne20', name: '²⁰Ne⁺', symbol: '²⁰Ne⁺', q: 1, m: 19.8475, color: '#6dffa8' },
  ne21: { id: 'ne21', name: '²¹Ne⁺', symbol: '²¹Ne⁺', q: 1, m: 20.8417, color: '#ffd166' },
  ne22: { id: 'ne22', name: '²²Ne⁺', symbol: '²²Ne⁺', q: 1, m: 21.8320, color: '#ff5d8f' },
};
/** proton mass in unified atomic mass units */
export const MP_IN_U = 1.00727646688;

/** display / absorption radius of a point charge (world units) */
export function chargeRadius(q: number) {
  return 0.2 + 0.055 * Math.sqrt(Math.abs(q));
}

export class Trail {
  buf: Float32Array;
  cap: number;
  head = 0;
  len = 0;
  constructor(cap: number) {
    this.cap = Math.max(2, cap | 0);
    this.buf = new Float32Array(this.cap * 2);
  }
  push(x: number, y: number) {
    const i = this.head * 2;
    this.buf[i] = x;
    this.buf[i + 1] = y;
    this.head = (this.head + 1) % this.cap;
    if (this.len < this.cap) this.len++;
  }
  clear() {
    this.head = 0;
    this.len = 0;
  }
  /** k-th point, 0 = oldest */
  idx(k: number) {
    return ((this.head - this.len + k + this.cap * 2) % this.cap) * 2;
  }
  get lastX() {
    return this.len ? this.buf[((this.head - 1 + this.cap) % this.cap) * 2] : NaN;
  }
  get lastY() {
    return this.len ? this.buf[((this.head - 1 + this.cap) % this.cap) * 2 + 1] : NaN;
  }
  resize(cap: number) {
    cap = Math.max(2, cap | 0);
    if (cap === this.cap) return;
    const keep = Math.min(this.len, cap);
    const nb = new Float32Array(cap * 2);
    for (let k = 0; k < keep; k++) {
      const s = this.idx(this.len - keep + k);
      nb[k * 2] = this.buf[s];
      nb[k * 2 + 1] = this.buf[s + 1];
    }
    this.buf = nb;
    this.cap = cap;
    this.len = keep;
    this.head = keep % cap;
  }
}

export interface Charge {
  kind: 'charge';
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  q: number;
  m: number;
  fixed: boolean;
  /** last total force (for display) */
  fx: number;
  fy: number;
  /** adaptive-step bookkeeping */
  aMag: number;
  dNear: number;
  trail: Trail | null;
  label?: string;
}
export interface Strip {
  kind: 'strip';
  id: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  /** surface charge density (charge per unit length per unit depth) */
  sigma: number;
}
export interface Wire {
  kind: 'wire';
  id: number;
  x: number;
  y: number;
  /** current, positive = out of the screen (⊙) */
  I: number;
  fx: number;
  fy: number;
}
/** uniformly charged cylinder (∥ z) — e.g. the neutralising background of a one-component plasma */
export interface Disc {
  kind: 'disc';
  id: number;
  x: number;
  y: number;
  R: number;
  rho: number;
}
export type Source = Charge | Strip | Wire | Disc;

export interface Region {
  id: number;
  shape: 'rect' | 'circle';
  /** rect: [x0,y0]-[x1,y1]; circle: centre (x0,y0), radius x1 */
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  ex: number;
  ey: number;
  bz: number;
  /** angular frequency of the E field (0 = static). E(t) = E·cos(ωt + φ) */
  omega: number;
  phase: number;
  style: 'plain' | 'gap' | 'dees' | 'wien' | 'magnet';
  label?: string;
}

export interface Hit {
  x: number;
  y: number;
  t: number;
  color: string;
  sp: string;
}
export interface Barrier {
  id: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  kind: 'metal' | 'screen' | 'detector';
  hits: Hit[];
  label?: string;
}

export interface BurstSpec {
  sp: string;
  dx: number;
  dy: number;
  vx: number;
  vy: number;
}

export interface Emitter {
  id: number;
  x: number;
  y: number;
  /** launch direction (rad) */
  dir: number;
  species: string[];
  weights: number[];
  /** accelerating voltage (energy per charge, V) */
  U: number;
  /** relative energy spread (uniform ±) */
  dU: number;
  /** transverse half-width of the beam (impact-parameter range) */
  spread: number;
  /** angular half-spread (rad); ≥ π means isotropic */
  angle: number;
  /** start offset along the launch direction */
  offset: number;
  /** particles per sim second */
  rate: number;
  acc: number;
  /** emit once per RF period at the phase where cos(ωt+φ) = 1 */
  phaseLock?: { omega: number; phase: number };
  burst?: BurstSpec[];
  period?: number;
  enabled: boolean;
  label: string;
  /** track scattering off world.scatter target */
  track?: boolean;
  /** show the gun graphics */
  visible: boolean;
}

export interface Particle {
  id: number;
  sp: Species;
  q: number;
  m: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  alive: boolean;
  age: number;
  trail: Trail;
  /** adaptive step state */
  wB: number;
  aMag: number;
  dNear: number;
  /** launch state */
  KE0: number;
  E0: number;
  vx0: number;
  vy0: number;
  /** spawn position */
  sx: number;
  sy: number;
  /** Rutherford bookkeeping */
  track: boolean;
  measured: boolean;
  b: number;
  dColl: number;
  rPrev: number;
  user: boolean;
}

export interface FlashEvent {
  x: number;
  y: number;
  t: number;
  color: string;
}

export interface ScatterRecord {
  b: number;
  theta: number;
  thetaTh: number;
  d: number;
}

export interface WorldOptions {
  seed?: number;
}

const TAU = Math.PI * 2;

/** segment–segment intersection; returns parameter along the first segment or -1 */
function segX(ax: number, ay: number, bx: number, by: number, cx: number, cy: number, dx: number, dy: number): number {
  const rx = bx - ax, ry = by - ay, sx = dx - cx, sy = dy - cy;
  const den = rx * sy - ry * sx;
  if (Math.abs(den) < 1e-14) return -1;
  const qx = cx - ax, qy = cy - ay;
  const t = (qx * sy - qy * sx) / den;
  const u = (qx * ry - qy * rx) / den;
  if (t >= 0 && t <= 1 && u >= 0 && u <= 1) return t;
  return -1;
}

export function distToSeg(px: number, py: number, x1: number, y1: number, x2: number, y2: number) {
  const dx = x2 - x1, dy = y2 - y1;
  const L2 = dx * dx + dy * dy;
  let s = L2 > 0 ? ((px - x1) * dx + (py - y1) * dy) / L2 : 0;
  s = s < 0 ? 0 : s > 1 ? 1 : s;
  return Math.hypot(px - x1 - s * dx, py - y1 - s * dy);
}

/** point in closed polygon (even–odd) */
export function pointInPoly(x: number, y: number, pts: ArrayLike<number>, n: number) {
  let inside = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = pts[i * 2], yi = pts[i * 2 + 1], xj = pts[j * 2], yj = pts[j * 2 + 1];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

export class World {
  charges: Charge[] = [];
  strips: Strip[] = [];
  wires: Wire[] = [];
  discs: Disc[] = [];
  regions: Region[] = [];
  barriers: Barrier[] = [];
  emitters: Emitter[] = [];
  particles: Particle[] = [];
  events: FlashEvent[] = [];

  /** uniform external fields */
  extEx = 0;
  extEy = 0;
  extBz = 0;
  /** Coulomb softening between free/source charges */
  soft = 0.15;
  /** core softening for test particles */
  testSoft = 0.02;
  absorb = true;
  /** velocity damping rate of free charges (laser cooling), 1/s */
  cooling = 0;
  trailCap = 800;
  freeTrailCap = 160;
  maxParticles = 320;
  /** largest global step (sim s) */
  hMax = 1 / 120;
  /** Boris accuracy: max gyro-phase per step (rad) */
  gyroStep = 0.06;
  /** world radius beyond which particles are removed */
  bound = 160;

  t = 0;
  nextId = 1;
  /** bumped whenever the static configuration changes (sources, ext fields) */
  version = 0;
  /** true while the last step was cut short by the work budget */
  throttled = false;

  scatter: { target: Charge; R: number; records: ScatterRecord[] } | null = null;

  private seed: number;
  private f = new Float64Array(8);
  private hFreeNext = 1 / 120;

  constructor(opts: WorldOptions = {}) {
    this.seed = (opts.seed ?? 12345) >>> 0;
  }

  // ───────────────────────────────────────── utilities
  rand() {
    this.seed = (this.seed + 0x6d2b79f5) >>> 0;
    let t = this.seed;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  gauss() {
    let u = 0;
    while (u === 0) u = this.rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * this.rand());
  }
  touch() {
    this.version++;
  }

  clear() {
    this.charges = [];
    this.strips = [];
    this.wires = [];
    this.discs = [];
    this.regions = [];
    this.barriers = [];
    this.emitters = [];
    this.particles = [];
    this.events = [];
    this.extEx = this.extEy = this.extBz = 0;
    this.t = 0;
    this.scatter = null;
    this.testSoft = 0.02;
    this.touch();
  }

  // ───────────────────────────────────────── construction
  addCharge(x: number, y: number, q: number, opts: { fixed?: boolean; m?: number; vx?: number; vy?: number; label?: string } = {}): Charge {
    const c: Charge = {
      kind: 'charge', id: this.nextId++, x, y, vx: opts.vx ?? 0, vy: opts.vy ?? 0, q, m: opts.m ?? 1,
      fixed: opts.fixed ?? true, fx: 0, fy: 0, aMag: 0, dNear: 1e9, trail: null, label: opts.label,
    };
    if (!c.fixed) c.trail = new Trail(this.freeTrailCap);
    this.charges.push(c);
    this.touch();
    return c;
  }
  addStrip(x1: number, y1: number, x2: number, y2: number, sigma: number): Strip {
    const s: Strip = { kind: 'strip', id: this.nextId++, x1, y1, x2, y2, sigma };
    this.strips.push(s);
    this.touch();
    return s;
  }
  addWire(x: number, y: number, I: number): Wire {
    const w: Wire = { kind: 'wire', id: this.nextId++, x, y, I, fx: 0, fy: 0 };
    this.wires.push(w);
    this.touch();
    return w;
  }
  addDisc(x: number, y: number, R: number, rho: number): Disc {
    const d: Disc = { kind: 'disc', id: this.nextId++, x, y, R, rho };
    this.discs.push(d);
    this.touch();
    return d;
  }
  addRegion(r: Omit<Region, 'id'>): Region {
    const reg = { ...r, id: this.nextId++ };
    this.regions.push(reg);
    this.touch();
    return reg;
  }
  addBarrier(x1: number, y1: number, x2: number, y2: number, kind: Barrier['kind'] = 'metal', label?: string): Barrier {
    const b: Barrier = { id: this.nextId++, x1, y1, x2, y2, kind, hits: [], label };
    this.barriers.push(b);
    return b;
  }
  addEmitter(e: Partial<Emitter> & { x: number; y: number }): Emitter {
    const em: Emitter = {
      id: this.nextId++, dir: 0, species: ['proton'], weights: [1], U: 10, dU: 0, spread: 0, angle: 0, offset: 0,
      rate: 1, acc: 0, enabled: true, label: '', visible: true, ...e,
    };
    this.emitters.push(em);
    return em;
  }
  setFree(c: Charge, free: boolean) {
    c.fixed = !free;
    c.vx = c.vy = 0;
    if (free && !c.trail) c.trail = new Trail(this.freeTrailCap);
    if (!free) c.trail = null;
    this.touch();
  }
  removeSource(id: number) {
    const n0 = this.charges.length + this.strips.length + this.wires.length + this.discs.length + this.emitters.length;
    this.charges = this.charges.filter((c) => c.id !== id);
    this.strips = this.strips.filter((c) => c.id !== id);
    this.wires = this.wires.filter((c) => c.id !== id);
    this.discs = this.discs.filter((c) => c.id !== id);
    this.emitters = this.emitters.filter((c) => c.id !== id);
    if (this.scatter && this.scatter.target.id === id) this.scatter = null;
    const n1 = this.charges.length + this.strips.length + this.wires.length + this.discs.length + this.emitters.length;
    if (n1 !== n0) this.touch();
    return n1 !== n0;
  }
  findSource(id: number): Source | Emitter | null {
    return (
      this.charges.find((c) => c.id === id) ??
      this.strips.find((c) => c.id === id) ??
      this.wires.find((c) => c.id === id) ??
      this.discs.find((c) => c.id === id) ??
      this.emitters.find((c) => c.id === id) ??
      null
    );
  }
  hasFree() {
    for (const c of this.charges) if (!c.fixed) return true;
    return false;
  }
  /** is the field felt by test particles static & conservative (so KE + qV is conserved)? */
  isConservative() {
    if (this.hasFree()) return false;
    for (const r of this.regions) if (r.ex !== 0 || r.ey !== 0) return false;
    return true;
  }
  rfOmega() {
    let w = 0;
    for (const r of this.regions) if (r.omega > w && (r.ex !== 0 || r.ey !== 0)) w = r.omega;
    return w;
  }

  // ───────────────────────────────────────── fields
  /**
   * Total E and B at (x, y, z) at time t. out = [Ex, Ey, Ez, Bx, By, Bz, dNear].
   * eps: softening of point charges; skip: a charge to exclude (self-force).
   */
  fieldAt(x: number, y: number, z: number, t: number, out: Float64Array, eps: number, skip: Charge | null = null, withRegions = true) {
    let ex = this.extEx, ey = this.extEy, ez = 0, bx = 0, by = 0, bz = this.extBz;
    let dn = 1e9;
    const e2 = eps * eps;
    const cs = this.charges;
    for (let i = 0; i < cs.length; i++) {
      const c = cs[i];
      if (c === skip) continue;
      const dx = x - c.x, dy = y - c.y;
      const r2 = dx * dx + dy * dy + z * z;
      const d = Math.sqrt(r2);
      if (d < dn) dn = d;
      const s = r2 + e2;
      const k = (K_E * c.q) / (s * Math.sqrt(s));
      ex += dx * k;
      ey += dy * k;
      ez += z * k;
    }
    const ss = this.strips;
    for (let i = 0; i < ss.length; i++) {
      const s = ss[i];
      const tx0 = s.x2 - s.x1, ty0 = s.y2 - s.y1;
      const L = Math.hypot(tx0, ty0) || 1e-9;
      const tx = tx0 / L, ty = ty0 / L;
      const px = x - s.x1, py = y - s.y1;
      const up = px * tx + py * ty;
      const w = -px * ty + py * tx;
      const um = up - L;
      const w2 = w * w + 1e-6;
      const r1 = up * up + w2, r2 = um * um + w2;
      // subtended angle between vectors to the two ends
      const e1x = -px, e1y = -py, e2x = s.x2 - x, e2y = s.y2 - y;
      const ang = Math.atan2(e1x * e2y - e1y * e2x, e1x * e2x + e1y * e2y);
      const Eu = K_E * s.sigma * Math.log(r1 / r2);
      const Ew = 2 * K_E * s.sigma * ang;
      ex += Eu * tx - Ew * ty;
      ey += Eu * ty + Ew * tx;
      const sp = up < 0 ? 0 : up > L ? L : up;
      const dd = Math.hypot(up - sp, w);
      if (dd < dn) dn = dd;
    }
    const ds = this.discs;
    for (let i = 0; i < ds.length; i++) {
      const d = ds[i];
      const dx = x - d.x, dy = y - d.y;
      const r2 = dx * dx + dy * dy;
      const R2 = d.R * d.R;
      const k = r2 < R2 ? TAU * K_E * d.rho : (TAU * K_E * d.rho * R2) / Math.max(r2, 1e-12);
      ex += k * dx;
      ey += k * dy;
    }
    const ws = this.wires;
    for (let i = 0; i < ws.length; i++) {
      const w = ws[i];
      const dx = x - w.x, dy = y - w.y;
      const r2 = dx * dx + dy * dy;
      const d = Math.sqrt(r2);
      if (d < dn) dn = d;
      const k = (MU0_2PI * w.I) / (r2 + 1e-4);
      bx += -dy * k;
      by += dx * k;
    }
    if (withRegions) {
      const rs = this.regions;
      for (let i = 0; i < rs.length; i++) {
        const r = rs[i];
        let inside: boolean;
        if (r.shape === 'rect') inside = x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1;
        else {
          const dx = x - r.x0, dy = y - r.y0;
          inside = dx * dx + dy * dy <= r.x1 * r.x1;
        }
        if (!inside) continue;
        const f = r.omega > 0 ? Math.cos(r.omega * t + r.phase) : 1;
        ex += r.ex * f;
        ey += r.ey * f;
        bz += r.bz;
      }
    }
    out[0] = ex;
    out[1] = ey;
    out[2] = ez;
    out[3] = bx;
    out[4] = by;
    out[5] = bz;
    out[6] = dn;
  }

  /** electric potential at (x, y, z) from charges, plates, discs and the external field (regions excluded) */
  potential(x: number, y: number, z = 0, eps = 0.02): number {
    let V = -(this.extEx * x + this.extEy * y);
    const e2 = eps * eps;
    for (const c of this.charges) {
      const dx = x - c.x, dy = y - c.y;
      V += (K_E * c.q) / Math.sqrt(dx * dx + dy * dy + z * z + e2);
    }
    for (const s of this.strips) V += stripPotential(s, x, y);
    for (const d of this.discs) {
      const dx = x - d.x, dy = y - d.y;
      V += discPotential(d.rho, d.R, dx * dx + dy * dy);
    }
    return V;
  }

  /** z-component of the vector potential of the wires (B-field lines are its contours) */
  azAt(x: number, y: number): number {
    let A = 0;
    for (const w of this.wires) {
      const dx = x - w.x, dy = y - w.y;
      A -= 0.5 * MU0_2PI * w.I * Math.log(dx * dx + dy * dy + 1e-4);
    }
    return A;
  }

  /** z-integrated ("2D-equivalent") electric field used for the Gauss prism flux */
  field2D(x: number, y: number, out: Float64Array) {
    let ex = this.extEx, ey = this.extEy;
    for (const c of this.charges) {
      const dx = x - c.x, dy = y - c.y;
      const r2 = dx * dx + dy * dy + 1e-9;
      // ∫ k q ρ/(ρ²+z²)^{3/2} dz = 2kq/ρ
      const k = (2 * K_E * c.q) / r2;
      ex += k * dx;
      ey += k * dy;
    }
    const save = this.charges;
    const sx = this.extEx, sy = this.extEy, sb = this.extBz;
    this.charges = [];
    this.extEx = this.extEy = this.extBz = 0;
    const wires = this.wires;
    this.wires = [];
    this.fieldAt(x, y, 0, this.t, this.f, 0, null, false);
    this.charges = save;
    this.wires = wires;
    this.extEx = sx;
    this.extEy = sy;
    this.extBz = sb;
    out[0] = ex + this.f[0];
    out[1] = ey + this.f[1];
  }

  /** flux of E through the closed loop extruded to ±∞ along z, and the enclosed charge */
  gaussFlux(pts: ArrayLike<number>, n: number): { flux: number; qEnc: number } {
    // orientation
    let area = 0;
    for (let i = 0, j = n - 1; i < n; j = i++) area += pts[j * 2] * pts[i * 2 + 1] - pts[i * 2] * pts[j * 2 + 1];
    const sgn = area >= 0 ? 1 : -1;
    const o = new Float64Array(2);
    let flux = 0;
    const sub = 4;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const ax = pts[i * 2], ay = pts[i * 2 + 1], bx = pts[j * 2], by = pts[j * 2 + 1];
      const dx = (bx - ax) / sub, dy = (by - ay) / sub;
      for (let k = 0; k < sub; k++) {
        const mx = ax + dx * (k + 0.5), my = ay + dy * (k + 0.5);
        this.field2D(mx, my, o);
        // outward normal of a CCW loop: (dy, −dx)
        flux += sgn * (o[0] * dy - o[1] * dx);
      }
    }
    let qEnc = 0;
    for (const c of this.charges) if (pointInPoly(c.x, c.y, pts, n)) qEnc += c.q;
    for (const s of this.strips) {
      const L = Math.hypot(s.x2 - s.x1, s.y2 - s.y1);
      const M = 200;
      let inside = 0;
      for (let k = 0; k < M; k++) {
        const u = (k + 0.5) / M;
        if (pointInPoly(s.x1 + (s.x2 - s.x1) * u, s.y1 + (s.y2 - s.y1) * u, pts, n)) inside++;
      }
      qEnc += (s.sigma * L * inside) / M;
    }
    return { flux, qEnc };
  }

  /** electrostatic interaction energy of all point-charge pairs (softened like the dynamics) */
  pairEnergy(): number {
    let U = 0;
    const cs = this.charges;
    const e2 = this.soft * this.soft;
    for (let i = 0; i < cs.length; i++)
      for (let j = i + 1; j < cs.length; j++) {
        const dx = cs[i].x - cs[j].x, dy = cs[i].y - cs[j].y;
        U += (K_E * cs[i].q * cs[j].q) / Math.sqrt(dx * dx + dy * dy + e2);
      }
    return U;
  }

  /** potential from everything except point charges (plates, discs, external) */
  private bgPotential(x: number, y: number) {
    let V = -(this.extEx * x + this.extEy * y);
    for (const s of this.strips) V += stripPotential(s, x, y);
    for (const d of this.discs) {
      const dx = x - d.x, dy = y - d.y;
      V += discPotential(d.rho, d.R, dx * dx + dy * dy);
    }
    return V;
  }

  /** mechanical energy of the free charges: KE + pair energy + energy in background fields */
  freeEnergy(): { ke: number; u: number } {
    let ke = 0, u = this.pairEnergy();
    for (const c of this.charges) {
      if (c.fixed) continue;
      ke += 0.5 * c.m * (c.vx * c.vx + c.vy * c.vy);
      u += c.q * this.bgPotential(c.x, c.y);
    }
    return { ke, u };
  }

  /** compute display forces on all point charges and wires */
  computeForces() {
    const f = this.f;
    for (const c of this.charges) {
      this.fieldAt(c.x, c.y, 0, this.t, f, this.soft, c, true);
      c.fx = c.q * (f[0] + c.vy * f[5]);
      c.fy = c.q * (f[1] - c.vx * f[5]);
    }
    for (const w of this.wires) {
      let bx = 0, by = 0;
      for (const o of this.wires) {
        if (o === w) continue;
        const dx = w.x - o.x, dy = w.y - o.y;
        const r2 = dx * dx + dy * dy + 1e-6;
        bx += (-dy * MU0_2PI * o.I) / r2;
        by += (dx * MU0_2PI * o.I) / r2;
      }
      // F/L = I ẑ × B
      w.fx = -w.I * by;
      w.fy = w.I * bx;
    }
  }

  // ───────────────────────────────────────── particles
  addParticle(spId: string, x: number, y: number, vx: number, vy: number, opts: { user?: boolean; track?: boolean; vz?: number } = {}): Particle | null {
    const sp = SPECIES[spId] ?? SPECIES.proton;
    if (this.particles.length >= this.maxParticles) {
      // drop the oldest
      let oi = -1, oa = -1;
      for (let i = 0; i < this.particles.length; i++) if (this.particles[i].age > oa && !this.particles[i].user) { oa = this.particles[i].age; oi = i; }
      if (oi < 0) oi = 0;
      this.particles.splice(oi, 1);
    }
    const vz = opts.vz ?? 0;
    const p: Particle = {
      id: this.nextId++, sp, q: sp.q, m: sp.m, x, y, z: 0, vx, vy, vz, alive: true, age: 0,
      trail: new Trail(this.trailCap), wB: 0, aMag: 0, dNear: 1e9,
      KE0: 0.5 * sp.m * (vx * vx + vy * vy + vz * vz), E0: 0, vx0: vx, vy0: vy, sx: x, sy: y,
      track: !!opts.track, measured: false, b: 0, dColl: 0, rPrev: 0, user: !!opts.user,
    };
    p.E0 = p.KE0 + p.q * this.potential(x, y, 0, this.testSoft);
    p.trail.push(x, y);
    this.primeParticle(p);
    if (p.track && this.scatter) {
      const T = this.scatter.target;
      const rx = x - T.x, ry = y - T.y;
      const r = Math.hypot(rx, ry);
      const Einf = p.KE0 + (K_E * p.q * T.q) / r;
      const vinf = Math.sqrt((2 * Math.max(Einf, 1e-12)) / p.m);
      p.b = Math.abs(rx * vy - ry * vx) / vinf;
      p.dColl = (K_E * p.q * T.q) / Einf;
      p.rPrev = r;
    }
    this.particles.push(p);
    return p;
  }

  private primeParticle(p: Particle) {
    const f = this.f;
    this.fieldAt(p.x, p.y, p.z, this.t, f, this.testSoft);
    const qm = Math.abs(p.q / p.m);
    p.wB = qm * Math.hypot(f[3], f[4], f[5]);
    p.aMag = qm * Math.hypot(f[0], f[1], f[2]);
    p.dNear = f[6];
  }

  /** advance one test particle by H with adaptive drift–kick–drift Boris substeps; returns substeps used */
  advanceParticle(p: Particle, H: number, t0: number, trailRes = 0.04): number {
    const f = this.f;
    const qmS = p.q / p.m;
    const qm = Math.abs(qmS);
    const wrf = this.rfOmega();
    let tl = 0;
    let n = 0;
    while (tl < H - 1e-15 && p.alive && n < 20000) {
      let h = H - tl;
      const sp = Math.sqrt(p.vx * p.vx + p.vy * p.vy + p.vz * p.vz);
      if (p.wB > 0) h = Math.min(h, this.gyroStep / p.wB);
      const dn = Math.max(p.dNear, 0.02);
      if (sp > 0 && dn < 1e8) h = Math.min(h, (0.03 * dn) / sp);
      if (p.aMag > 0) h = Math.min(h, 0.03 * Math.sqrt(Math.min(dn, 3) / p.aMag));
      if (wrf > 0) h = Math.min(h, 0.03 / wrf);
      if (h < 1e-8) h = 1e-8;
      const ox = p.x, oy = p.y;
      // drift ½
      p.x += 0.5 * h * p.vx;
      p.y += 0.5 * h * p.vy;
      p.z += 0.5 * h * p.vz;
      this.fieldAt(p.x, p.y, p.z, t0 + tl + 0.5 * h, f, this.testSoft);
      // Boris kick (full h)
      const k = 0.5 * h * qmS;
      let vx = p.vx + k * f[0], vy = p.vy + k * f[1], vz = p.vz + k * f[2];
      const tx = k * f[3], ty = k * f[4], tz = k * f[5];
      const s = 2 / (1 + tx * tx + ty * ty + tz * tz);
      const px = vx + (vy * tz - vz * ty), py = vy + (vz * tx - vx * tz), pz = vz + (vx * ty - vy * tx);
      vx += s * (py * tz - pz * ty);
      vy += s * (pz * tx - px * tz);
      vz += s * (px * ty - py * tx);
      p.vx = vx + k * f[0];
      p.vy = vy + k * f[1];
      p.vz = vz + k * f[2];
      // drift ½
      p.x += 0.5 * h * p.vx;
      p.y += 0.5 * h * p.vy;
      p.z += 0.5 * h * p.vz;
      p.wB = qm * Math.hypot(f[3], f[4], f[5]);
      p.aMag = qm * Math.hypot(f[0], f[1], f[2]);
      p.dNear = f[6];
      tl += h;
      n++;
      this.collide(p, ox, oy);
      if (!Number.isFinite(p.x + p.y + p.z + p.vx + p.vy + p.vz)) p.alive = false;
      if (Math.abs(p.x) > this.bound || Math.abs(p.y) > this.bound || Math.abs(p.z) > this.bound) p.alive = false;
      const lx = p.trail.lastX, ly = p.trail.lastY;
      const ddx = p.x - lx, ddy = p.y - ly;
      if (ddx * ddx + ddy * ddy > trailRes * trailRes) p.trail.push(p.x, p.y);
    }
    p.age += tl;
    return n;
  }

  private collide(p: Particle, ox: number, oy: number) {
    if (!p.alive) return;
    const dry = p.id < 0;
    // barriers always absorb
    for (const b of this.barriers) {
      const t = segX(ox, oy, p.x, p.y, b.x1, b.y1, b.x2, b.y2);
      if (t >= 0) {
        const hx = ox + (p.x - ox) * t, hy = oy + (p.y - oy) * t;
        p.alive = false;
        p.x = hx;
        p.y = hy;
        p.trail.push(hx, hy);
        if (dry) return;
        if (b.kind !== 'metal') {
          b.hits.push({ x: hx, y: hy, t: this.t, color: p.sp.color, sp: p.sp.id });
          if (b.hits.length > 4000) b.hits.splice(0, b.hits.length - 4000);
        } else this.events.push({ x: hx, y: hy, t: this.t, color: p.sp.color });
        return;
      }
    }
    if (!this.absorb) return;
    if (Math.abs(p.z) < 0.6) {
      for (const c of this.charges) {
        const R = chargeRadius(c.q);
        const dx = p.x - c.x, dy = p.y - c.y;
        if (dx * dx + dy * dy + p.z * p.z < R * R) {
          p.alive = false;
          if (!dry) this.events.push({ x: p.x, y: p.y, t: this.t, color: p.sp.color });
          return;
        }
      }
    }
    for (const s of this.strips) {
      const t = segX(ox, oy, p.x, p.y, s.x1, s.y1, s.x2, s.y2);
      if (t >= 0) {
        p.alive = false;
        p.x = ox + (p.x - ox) * t;
        p.y = oy + (p.y - oy) * t;
        p.trail.push(p.x, p.y);
        if (!dry) this.events.push({ x: p.x, y: p.y, t: this.t, color: p.sp.color });
        return;
      }
    }
    for (const w of this.wires) {
      const dx = p.x - w.x, dy = p.y - w.y;
      if (dx * dx + dy * dy < 0.3 * 0.3) {
        p.alive = false;
        if (!dry) this.events.push({ x: p.x, y: p.y, t: this.t, color: p.sp.color });
        return;
      }
    }
  }

  /** dry-run trajectory of a would-be particle in the current (frozen-source) fields */
  preview(spId: string, x: number, y: number, vx: number, vy: number, maxT: number, maxPts: number, res: number, maxSteps = 6000): Trail {
    const sp = SPECIES[spId] ?? SPECIES.proton;
    const p: Particle = {
      id: -1, sp, q: sp.q, m: sp.m, x, y, z: 0, vx, vy, vz: 0, alive: true, age: 0, trail: new Trail(maxPts),
      wB: 0, aMag: 0, dNear: 1e9, KE0: 0, E0: 0, vx0: vx, vy0: vy, sx: x, sy: y, track: false, measured: false, b: 0, dColl: 0, rPrev: 0, user: false,
    };
    p.trail.push(x, y);
    this.primeParticle(p);
    let t = this.t, steps = 0;
    const H = maxT / 300;
    while (p.alive && t < this.t + maxT && steps < maxSteps && p.trail.len < maxPts) {
      steps += this.advanceParticle(p, H, t, res);
      t += H;
    }
    if (p.alive) p.trail.push(p.x, p.y);
    return p.trail;
  }

  /** test-particle total energy KE + qV (meaningful when isConservative()) */
  particleEnergy(p: Particle) {
    return 0.5 * p.m * (p.vx * p.vx + p.vy * p.vy + p.vz * p.vz) + p.q * this.potential(p.x, p.y, p.z, this.testSoft);
  }

  // ───────────────────────────────────────── free charges (N-body, leapfrog/Boris DKD)
  private stepFree(h: number) {
    const cs = this.charges;
    let any = false;
    for (const c of cs) if (!c.fixed) { any = true; c.x += 0.5 * h * c.vx; c.y += 0.5 * h * c.vy; }
    if (!any) return;
    const f = this.f;
    const tm = this.t + 0.5 * h;
    const damp = this.cooling > 0 ? Math.exp(-this.cooling * h) : 1;
    let hn = this.hMax;
    // fields must be evaluated at the half-drift positions of ALL free charges before any kick
    const n = cs.length;
    if (this.kick.length < n * 3) this.kick = new Float64Array(n * 3 + 24);
    const K = this.kick;
    for (let i = 0; i < n; i++) {
      const c = cs[i];
      if (c.fixed) continue;
      this.fieldAt(c.x, c.y, 0, tm, f, this.soft, c, true);
      K[i * 3] = f[0];
      K[i * 3 + 1] = f[1];
      K[i * 3 + 2] = f[5];
      c.dNear = f[6];
    }
    for (let i = 0; i < n; i++) {
      const c = cs[i];
      if (c.fixed) continue;
      const Ex = K[i * 3], Ey = K[i * 3 + 1], Bz = K[i * 3 + 2];
      const k = (0.5 * h * c.q) / c.m;
      let vx = c.vx + k * Ex, vy = c.vy + k * Ey;
      const tz = k * Bz;
      const s = (2 * tz) / (1 + tz * tz);
      const px = vx + vy * tz, py = vy - vx * tz;
      vx += py * s;
      vy -= px * s;
      c.vx = (vx + k * Ex) * damp;
      c.vy = (vy + k * Ey) * damp;
      c.x += 0.5 * h * c.vx;
      c.y += 0.5 * h * c.vy;
      c.fx = c.q * (Ex + c.vy * Bz);
      c.fy = c.q * (Ey - c.vx * Bz);
      const a = Math.hypot(c.fx, c.fy) / c.m;
      c.aMag = a;
      const sp = Math.hypot(c.vx, c.vy);
      const L = Math.max(Math.min(c.dNear, 2), this.soft);
      if (a > 0) hn = Math.min(hn, 0.05 * Math.sqrt(L / a));
      if (sp > 0) hn = Math.min(hn, (0.04 * L) / sp);
      const wc = Math.abs((c.q / c.m) * Bz);
      if (wc > 0) hn = Math.min(hn, 0.1 / wc);
      if (c.trail) {
        const dx = c.x - c.trail.lastX, dy = c.y - c.trail.lastY;
        if (!(dx * dx + dy * dy < 0.0025)) c.trail.push(c.x, c.y);
      }
      if (!Number.isFinite(c.x + c.y + c.vx + c.vy) || Math.abs(c.x) > this.bound || Math.abs(c.y) > this.bound) {
        c.x = Number.isFinite(c.x) ? Math.max(-this.bound, Math.min(this.bound, c.x)) : 0;
        c.y = Number.isFinite(c.y) ? Math.max(-this.bound, Math.min(this.bound, c.y)) : 0;
        c.vx = c.vy = 0;
      }
    }
    this.hFreeNext = Math.max(hn, 2e-5);
  }
  private kick = new Float64Array(64);

  // ───────────────────────────────────────── emitters
  spawnFrom(em: Emitter) {
    let r = this.rand() * em.weights.reduce((a, b) => a + b, 0);
    let spId = em.species[0];
    for (let i = 0; i < em.species.length; i++) {
      r -= em.weights[i];
      if (r <= 0) { spId = em.species[i]; break; }
    }
    const sp = SPECIES[spId] ?? SPECIES.proton;
    const U = Math.max(0, em.U * (1 + em.dU * (2 * this.rand() - 1)));
    const v = Math.sqrt((2 * Math.abs(sp.q) * U) / sp.m);
    const a = em.angle >= Math.PI ? this.rand() * TAU : em.dir + em.angle * (2 * this.rand() - 1);
    const off = em.spread * (2 * this.rand() - 1);
    const nx = -Math.sin(em.dir), ny = Math.cos(em.dir);
    const x = em.x + Math.cos(a) * em.offset + nx * off;
    const y = em.y + Math.sin(a) * em.offset + ny * off;
    return this.addParticle(spId, x, y, v * Math.cos(a), v * Math.sin(a), { track: em.track });
  }

  private stepEmitters(h: number) {
    for (const em of this.emitters) {
      if (!em.enabled) continue;
      if (em.burst && em.period) {
        if (em.acc <= 0) {
          for (const b of em.burst) this.addParticle(b.sp, em.x + b.dx, em.y + b.dy, b.vx, b.vy);
          em.acc = em.period;
        }
        em.acc -= h;
      } else if (em.phaseLock) {
        const { omega, phase } = em.phaseLock;
        if (em.acc === 0) {
          em.acc = 1;
          if (Math.cos(omega * this.t + phase) > 0.999) this.spawnFrom(em);
        }
        const k1 = Math.floor((omega * this.t + phase) / TAU);
        const k2 = Math.floor((omega * (this.t + h) + phase) / TAU);
        if (k2 > k1) this.spawnFrom(em);
      } else if (em.rate > 0) {
        em.acc += h * em.rate;
        let guard = 0;
        while (em.acc >= 1 && guard++ < 50) {
          em.acc -= 1;
          this.spawnFrom(em);
        }
      }
    }
  }

  private measureScatter() {
    const S = this.scatter;
    if (!S) return;
    for (const p of this.particles) {
      if (!p.track || p.measured || !p.alive) continue;
      const rx = p.x - S.target.x, ry = p.y - S.target.y;
      const r = Math.hypot(rx, ry);
      if (r > S.R && r > p.rPrev && rx * p.vx + ry * p.vy > 0) {
        const v0 = Math.hypot(p.vx0, p.vy0), v1 = Math.hypot(p.vx, p.vy);
        const c = (p.vx0 * p.vx + p.vy0 * p.vy) / (v0 * v1 || 1);
        const theta = Math.acos(Math.max(-1, Math.min(1, c)));
        const thetaTh = 2 * Math.atan(p.dColl / (2 * Math.max(p.b, 1e-9)));
        S.records.push({ b: p.b, theta, thetaTh, d: p.dColl });
        if (S.records.length > 3000) S.records.splice(0, S.records.length - 3000);
        p.measured = true;
      }
      p.rPrev = r;
    }
  }

  /** suggested global step */
  private hGlobal() {
    return this.hasFree() ? Math.min(this.hMax, this.hFreeNext) : this.hMax;
  }

  /**
   * Advance the world by dt (sim seconds) with a work budget (substeps × sources).
   * Returns the sim time actually advanced.
   */
  step(dt: number, maxWork = 4e5): number {
    let rem = dt;
    let work = 0;
    const nsrc = this.charges.length + this.strips.length + this.wires.length + this.discs.length + this.regions.length + 1;
    let nFree = 0;
    for (const c of this.charges) if (!c.fixed) nFree++;
    this.throttled = false;
    let guard = 0;
    while (rem > 1e-12 && guard++ < 100000) {
      const h = Math.min(rem, this.hGlobal());
      this.stepFree(h);
      work += nFree * nsrc;
      const t0 = this.t;
      for (let i = 0; i < this.particles.length; i++) {
        const p = this.particles[i];
        if (p.alive) work += this.advanceParticle(p, h, t0) * nsrc;
      }
      this.t += h;
      rem -= h;
      this.stepEmitters(h);
      this.measureScatter();
      if (work > maxWork) {
        this.throttled = rem > 1e-9;
        break;
      }
    }
    // compact dead particles
    let j = 0;
    for (let i = 0; i < this.particles.length; i++) {
      const p = this.particles[i];
      if (p.alive) this.particles[j++] = p;
    }
    this.particles.length = j;
    if (this.events.length > 200) this.events.splice(0, this.events.length - 200);
    return dt - rem;
  }
}

/** potential of a z-infinite charged strip (log reference: 1 u) */
export function stripPotential(s: Strip, x: number, y: number) {
  const tx0 = s.x2 - s.x1, ty0 = s.y2 - s.y1;
  const L = Math.hypot(tx0, ty0) || 1e-9;
  const tx = tx0 / L, ty = ty0 / L;
  const px = x - s.x1, py = y - s.y1;
  const up = px * tx + py * ty;
  const w = -px * ty + py * tx;
  const um = up - L;
  const aw = Math.max(Math.abs(w), 1e-9);
  const w2 = w * w + 1e-6;
  const F = (t: number) => t * Math.log(t * t + w2) - 2 * t + 2 * aw * Math.atan(t / aw);
  return -K_E * s.sigma * (F(up) - F(um)) + 2 * K_E * s.sigma * L * Math.log(POT_REF);
}
