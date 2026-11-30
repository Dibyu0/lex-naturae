/**
 * LEX NATURAE · Thermodynamics — 2D molecular-dynamics engine (DOM-free).
 *
 * Reduced units: particle mass unit m, length σ, energy ε (= k_B·1), k_B = 1,
 * time τ = σ·√(m/ε). Container: x ∈ [0, xRight], y ∈ [0, H], gravity along −y.
 *
 * Two interaction models:
 *  • 'hd' hard disks — ballistic (exact parabolic) drift, then every overlapping,
 *    approaching pair is rewound to its exact time of impact τ < 0 (the relative
 *    motion is linear even under gravity), given the elastic impulse there, and
 *    advanced back to the present. Kinetic+potential energy is conserved to
 *    round-off.
 *  • 'lj' Lennard-Jones 12-6, cut & shifted at 2.5σ, velocity-Verlet.
 *
 * Neighbour search: a uniform cell list (counting sort) rebuilt every step.
 * Everything lives in preallocated typed arrays — no allocation in hot loops.
 */

export type Model = 'hd' | 'lj';
export type DoorMode = 'open' | 'closed' | 'demon';
export type PistonMode = 'free' | 'cycle';
export type ThermostatKind = 'off' | 'berendsen' | 'andersen';

export interface SpeciesDef {
  mass: number;
}

const TWO_PI = Math.PI * 2;
/** speed limit for user-driven walls (σ/τ) */
export const DRAG_VLIM = 10;
/** hard per-particle speed cap — only ever reached by abusing the heat brush */
const VCAP = 60;

/** mulberry32 + Box–Muller with spare */
export class Rand {
  private s: number;
  private spare = NaN;
  constructor(seed = 12345) {
    this.s = seed >>> 0;
  }
  next(): number {
    this.s = (this.s + 0x6d2b79f5) >>> 0;
    let t = this.s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  gauss(): number {
    if (this.spare === this.spare) {
      const v = this.spare;
      this.spare = NaN;
      return v;
    }
    let u = 0;
    while (u === 0) u = this.next();
    const w = this.next();
    const R = Math.sqrt(-2 * Math.log(u));
    this.spare = R * Math.sin(TWO_PI * w);
    return R * Math.cos(TWO_PI * w);
  }
}

export class ThermoEngine {
  readonly cap: number;
  n = 0;
  readonly x: Float64Array;
  readonly y: Float64Array;
  readonly vx: Float64Array;
  readonly vy: Float64Array;
  readonly ax: Float64Array;
  readonly ay: Float64Array;
  readonly m: Float64Array;
  readonly im: Float64Array;
  readonly r: Float64Array;
  readonly sp: Uint8Array;
  readonly big: Uint8Array;
  private readonly doorState: Uint8Array;

  species: SpeciesDef[] = [{ mass: 1 }];
  model: Model = 'hd';
  /** hard-disk radius of the small particles (σ) */
  rSmall = 0.5;
  W = 100;
  H = 60;
  g = 0;
  eps = 1;
  readonly rc = 2.5;

  // ── piston (right wall)
  pistonOn = false;
  pistonMode: PistonMode = 'free';
  pX = 100;
  pV = 0;
  pM = 50;
  pExt = 0.05;
  readonly pThick = 2.4;
  cycleT = 0;
  cyclePeriod = 600;
  cycleMinFrac = 0.25;
  /** world x the user is dragging the piston towards, or null */
  pistonDrag: number | null = null;

  // ── partition
  partOn = false;
  partX = 50;
  partV = 0;
  partDrag: number | null = null;
  holeY = 30;
  hole = 4;
  door: DoorMode = 'open';
  readonly wt = 0.35;

  // ── thermal walls
  thermL = false;
  thermR = false;
  thermB = false;
  TL = 1;
  TR = 1;
  TB = 1;

  // ── thermostat
  thermostat: ThermostatKind = 'off';
  Ttarget = 1;
  tauT = 2;
  andersenNu = 0.25;

  // ── diagnostics (cumulative; readers difference them)
  t = 0;
  impulse = 0;
  pairColl = 0;
  wallHits = 0;
  /** energy delivered to the gas by the left / right / bottom thermal walls and the thermostat */
  readonly heatIn = new Float64Array(4);
  pistonWork = 0;
  /** LJ potential energy (cut & shifted) at the last force evaluation */
  pot = 0;
  /** Σ r_ij·F_ij at the last force evaluation */
  vir = 0;
  virAcc = 0;
  virTime = 0;
  demonPass = 0;
  demonReject = 0;
  /** mean kinetic energy used by the demon as its fast/slow threshold */
  demonKE = 1;
  /** set whenever something non-Hamiltonian acted (thermal wall, thermostat, motor, user) */
  nonConservative = false;
  throttled = false;
  lastH = 0;
  tag = -1;
  brownian = -1;
  readonly rand = new Rand(20261130);

  // ── cell list
  private cellCs = 1;
  private ncx = 1;
  private ncy = 1;
  private csx = 1;
  private csy = 1;
  private cellStart = new Int32Array(2);
  private cellCnt = new Int32Array(1);
  private readonly cellItems: Int32Array;
  private cellsN = 0;
  private cellsValid = false;
  private forcesDirty = true;
  private bigDirty = true;
  private bigIdx = new Int32Array(16);
  nBig = 0;
  private ljAcc = 0;

  constructor(cap = 4096) {
    this.cap = cap;
    this.x = new Float64Array(cap);
    this.y = new Float64Array(cap);
    this.vx = new Float64Array(cap);
    this.vy = new Float64Array(cap);
    this.ax = new Float64Array(cap);
    this.ay = new Float64Array(cap);
    this.m = new Float64Array(cap);
    this.im = new Float64Array(cap);
    this.r = new Float64Array(cap);
    this.sp = new Uint8Array(cap);
    this.big = new Uint8Array(cap);
    this.doorState = new Uint8Array(cap);
    this.cellItems = new Int32Array(cap);
  }

  // ───────────────────────────────────────────── geometry & bookkeeping

  get rRef(): number {
    return this.model === 'lj' ? 0.5 : this.rSmall;
  }

  xRight(): number {
    return this.pistonOn ? this.pX : this.W;
  }

  /** area available to the centres of small particles (σ²) */
  accessibleArea(): number {
    const r = this.rRef;
    return Math.max(1e-9, (this.xRight() - 2 * r) * (this.H - 2 * r));
  }

  accessiblePerimeter(): number {
    const r = this.rRef;
    return Math.max(1e-9, 2 * (this.xRight() - 2 * r) + 2 * (this.H - 2 * r));
  }

  boxArea(): number {
    return this.xRight() * this.H;
  }

  pistonMinX(): number {
    return (this.partOn ? this.partX + this.wt : 0) + 4 * this.rRef + 3;
  }

  cycleBounds(): [number, number] {
    const hi = this.W;
    const lo = Math.min(hi - 1, Math.max(this.pistonMinX(), this.cycleMinFrac * this.W));
    return [lo, hi];
  }

  /** phase-continuous restart of the piston motor at the present piston position */
  syncCycleToPiston(compressing = true) {
    const [lo, hi] = this.cycleBounds();
    const c = Math.max(-1, Math.min(1, (2 * (this.pX - lo)) / Math.max(1e-9, hi - lo) - 1));
    const ph = Math.acos(c); // 0..π  (compression half)
    this.cycleT = ((compressing ? ph : TWO_PI - ph) * this.cyclePeriod) / TWO_PI;
  }

  clear() {
    this.n = 0;
    this.t = 0;
    this.impulse = 0;
    this.pairColl = 0;
    this.wallHits = 0;
    this.heatIn.fill(0);
    this.pistonWork = 0;
    this.pot = 0;
    this.vir = 0;
    this.virAcc = 0;
    this.virTime = 0;
    this.demonPass = 0;
    this.demonReject = 0;
    this.nonConservative = false;
    this.tag = -1;
    this.brownian = -1;
    this.pV = 0;
    this.partV = 0;
    this.pistonDrag = null;
    this.partDrag = null;
    this.cycleT = 0;
    this.ljAcc = 0;
    this.cellsValid = false;
    this.forcesDirty = true;
    this.bigDirty = true;
  }

  setModel(model: Model) {
    if (model === this.model) return;
    this.model = model;
    this.setSmallRadius(this.rSmall);
    this.ljAcc = 0;
  }

  setSmallRadius(rad: number) {
    this.rSmall = rad;
    const rr = this.rRef;
    for (let i = 0; i < this.n; i++) if (!this.big[i]) this.r[i] = rr;
    this.cellsValid = false;
    this.forcesDirty = true;
  }

  markDirty() {
    this.cellsValid = false;
    this.forcesDirty = true;
  }

  addParticle(x: number, y: number, vx: number, vy: number, s: number, bigR = 0, bigM = 0): number {
    if (this.n >= this.cap) return -1;
    const i = this.n++;
    this.x[i] = x;
    this.y[i] = y;
    this.vx[i] = vx;
    this.vy[i] = vy;
    this.sp[i] = s;
    if (bigR > 0) {
      this.big[i] = 1;
      this.r[i] = bigR;
      this.m[i] = bigM;
      this.bigDirty = true;
    } else {
      this.big[i] = 0;
      this.r[i] = this.rRef;
      this.m[i] = this.species[s]?.mass ?? 1;
    }
    this.im[i] = 1 / this.m[i];
    this.ax[i] = 0;
    this.ay[i] = -this.g;
    this.doorState[i] = 0;
    this.forcesDirty = true;
    return i;
  }

  removeParticle(i: number) {
    const last = this.n - 1;
    if (i < 0 || i > last) return;
    if (this.big[i]) this.bigDirty = true;
    if (i !== last) {
      this.x[i] = this.x[last];
      this.y[i] = this.y[last];
      this.vx[i] = this.vx[last];
      this.vy[i] = this.vy[last];
      this.ax[i] = this.ax[last];
      this.ay[i] = this.ay[last];
      this.m[i] = this.m[last];
      this.im[i] = this.im[last];
      this.r[i] = this.r[last];
      this.sp[i] = this.sp[last];
      this.big[i] = this.big[last];
      this.doorState[i] = this.doorState[last];
      if (this.big[i]) this.bigDirty = true;
    }
    if (this.tag === i) this.tag = -1;
    else if (this.tag === last) this.tag = i;
    if (this.brownian === i) this.brownian = -1;
    else if (this.brownian === last) this.brownian = i;
    this.n--;
    this.cellsValid = false;
    this.forcesDirty = true;
  }

  private rebuildBig() {
    let k = 0;
    for (let i = 0; i < this.n; i++) {
      if (!this.big[i]) continue;
      if (k >= this.bigIdx.length) {
        const nb = new Int32Array(this.bigIdx.length * 2);
        nb.set(this.bigIdx);
        this.bigIdx = nb;
      }
      this.bigIdx[k++] = i;
    }
    this.nBig = k;
    this.bigDirty = false;
  }

  countBig(): number {
    if (this.bigDirty) this.rebuildBig();
    return this.nBig;
  }

  // ───────────────────────────────────────────── energies

  kinetic(): number {
    let k = 0;
    const { vx, vy, m } = this;
    for (let i = 0; i < this.n; i++) k += m[i] * (vx[i] * vx[i] + vy[i] * vy[i]);
    return 0.5 * k;
  }

  /** kinetic temperature: 2D equipartition ⟨½mv²⟩ = k_B T */
  temperature(): number {
    return this.n ? this.kinetic() / this.n : 0;
  }

  gravityPE(): number {
    if (this.g === 0) return 0;
    let u = 0;
    for (let i = 0; i < this.n; i++) u += this.m[i] * this.y[i];
    return u * this.g;
  }

  /** total mechanical energy; includes the free piston (½MV² + P_ext·H·X) */
  totalEnergy(): number {
    if (this.model === 'lj' && this.forcesDirty) this.computeForces();
    let e = this.kinetic() + this.gravityPE();
    if (this.model === 'lj') e += this.pot;
    if (this.pistonOn && this.pistonMode === 'free') e += 0.5 * this.pM * this.pV * this.pV + this.pExt * this.H * this.pX;
    return e;
  }

  // ───────────────────────────────────────────── seeding

  /** Maxwellian velocity components for species mass m at temperature T */
  private mbVel(mass: number, T: number): [number, number] {
    const s = Math.sqrt(Math.max(T, 0) / mass);
    return [s * this.rand.gauss(), s * this.rand.gauss()];
  }

  /**
   * Fill a rectangle with `count` particles on a jittered triangular lattice
   * (guaranteed non-overlapping), velocities Maxwellian ('mb', then momentum
   * zeroed and rescaled to exactly T) or all with the same speed ('equal').
   */
  fill(count: number, x0: number, y0: number, x1: number, y1: number, pick: (k: number) => number, T: number, mode: 'mb' | 'equal' = 'mb'): number {
    const rr = this.rRef;
    const pad = rr * 1.02;
    const X0 = Math.max(x0, 0) + pad;
    const X1 = Math.min(x1, this.xRight()) - pad;
    const Y0 = Math.max(y0, 0) + pad;
    const Y1 = Math.min(y1, this.H) - pad;
    count = Math.min(count, this.cap - this.n);
    if (X1 <= X0 || Y1 <= Y0 || count <= 0) return 0;
    const area = (X1 - X0) * (Y1 - Y0);
    let a = Math.sqrt((2 * area) / (Math.sqrt(3) * count)) * 0.97;
    a = Math.max(a, 2 * rr * 1.03);
    const dy = (a * Math.sqrt(3)) / 2;
    const jit = Math.max(0, ((a - 2 * rr) / 2) * 0.95);
    this.ensureCells();
    const sites: number[] = [];
    for (let j = 0; ; j++) {
      const yy = Y0 + j * dy;
      if (yy > Y1) break;
      for (let xx = X0 + (j & 1 ? a / 2 : 0); xx <= X1; xx += a) {
        if (this.partOn && Math.abs(xx - this.partX) < rr + this.wt + jit + 0.05) continue;
        if (!this.canPlace(xx, yy, rr + jit, false)) continue;
        sites.push(xx, yy);
      }
    }
    const ns = sites.length >> 1;
    const order = new Int32Array(ns);
    for (let k = 0; k < ns; k++) order[k] = k;
    for (let k = ns - 1; k > 0; k--) {
      const j = Math.floor(this.rand.next() * (k + 1));
      const t = order[k];
      order[k] = order[j];
      order[j] = t;
    }
    const take = Math.min(count, ns);
    const first = this.n;
    for (let k = 0; k < take; k++) {
      const si = order[k];
      const ang = this.rand.next() * TWO_PI;
      const rad = jit * Math.sqrt(this.rand.next());
      const s = pick(k);
      const mass = this.species[s]?.mass ?? 1;
      let vx: number, vy: number;
      if (mode === 'equal') {
        const sp = Math.sqrt((2 * T) / mass);
        const th = this.rand.next() * TWO_PI;
        vx = sp * Math.cos(th);
        vy = sp * Math.sin(th);
      } else [vx, vy] = this.mbVel(mass, T);
      const lo = rr * 1.01;
      const px = Math.min(this.xRight() - lo, Math.max(lo, sites[2 * si] + rad * Math.cos(ang)));
      const py = Math.min(this.H - lo, Math.max(lo, sites[2 * si + 1] + rad * Math.sin(ang)));
      this.addParticle(px, py, vx, vy, s);
    }
    if (mode === 'mb') this.normalize(first, this.n, T);
    this.cellsValid = false;
    return take;
  }

  /** remove centre-of-mass drift of [a,b) and rescale its kinetic energy to (b−a)·T */
  private normalize(a: number, b: number, T: number) {
    if (b - a < 2) return;
    let px = 0, py = 0, M = 0;
    for (let i = a; i < b; i++) {
      px += this.m[i] * this.vx[i];
      py += this.m[i] * this.vy[i];
      M += this.m[i];
    }
    const ux = px / M, uy = py / M;
    let ke = 0;
    for (let i = a; i < b; i++) {
      this.vx[i] -= ux;
      this.vy[i] -= uy;
      ke += 0.5 * this.m[i] * (this.vx[i] * this.vx[i] + this.vy[i] * this.vy[i]);
    }
    if (ke <= 0) return;
    const s = Math.sqrt(((b - a) * T) / ke);
    for (let i = a; i < b; i++) {
      this.vx[i] *= s;
      this.vy[i] *= s;
    }
  }

  /** re-draw every velocity: Maxwell–Boltzmann at T, or all with the same speed (H-theorem start) */
  thermalize(T: number, mode: 'mb' | 'equal') {
    for (let i = 0; i < this.n; i++) {
      const mass = this.m[i];
      if (mode === 'equal' && !this.big[i]) {
        const sp = Math.sqrt((2 * T) / mass);
        const th = this.rand.next() * TWO_PI;
        this.vx[i] = sp * Math.cos(th);
        this.vy[i] = sp * Math.sin(th);
      } else {
        const [a, b] = this.mbVel(mass, T);
        this.vx[i] = a;
        this.vy[i] = b;
      }
    }
    if (mode === 'mb') this.normalize(0, this.n, T);
    this.nonConservative = true;
  }

  /** scale all velocities so that the kinetic temperature becomes T */
  rescaleTo(T: number) {
    const T0 = this.temperature();
    if (T0 <= 1e-12) {
      this.thermalize(T, 'mb');
      return;
    }
    const s = Math.sqrt(T / T0);
    for (let i = 0; i < this.n; i++) {
      this.vx[i] *= s;
      this.vy[i] *= s;
    }
    this.nonConservative = true;
  }

  private ensureCells() {
    if (!this.cellsValid) this.buildCells(this.model === 'lj' ? this.rc : this.hdCellSize());
  }

  private hdCellSize(): number {
    return Math.max(0.2, 2 * this.rRef);
  }

  /** is a disk of radius rad at (px,py) free of walls, partition and other particles? */
  canPlace(px: number, py: number, rad: number, checkWalls = true): boolean {
    if (checkWalls && (px < rad || py < rad || py > this.H - rad || px > this.xRight() - rad)) return false;
    if (this.partOn && Math.abs(px - this.partX) < rad + this.wt + 0.02) return false;
    this.ensureCells();
    if (this.bigDirty) this.rebuildBig();
    const reach = rad + this.rRef + 0.02;
    const { x, y, r } = this;
    const c0x = Math.max(0, Math.floor((px - reach) / this.csx));
    const c1x = Math.min(this.ncx - 1, Math.floor((px + reach) / this.csx));
    const c0y = Math.max(0, Math.floor((py - reach) / this.csy));
    const c1y = Math.min(this.ncy - 1, Math.floor((py + reach) / this.csy));
    const start = this.cellStart, items = this.cellItems;
    for (let cy = c0y; cy <= c1y; cy++)
      for (let cx = c0x; cx <= c1x; cx++) {
        const c = cy * this.ncx + cx;
        for (let k = start[c]; k < start[c + 1]; k++) {
          const j = items[k];
          if (j >= this.n) continue;
          const dx = x[j] - px, dy = y[j] - py, s = r[j] + rad;
          if (dx * dx + dy * dy < s * s) return false;
        }
      }
    for (let j = this.cellsN; j < this.n; j++) {
      const dx = x[j] - px, dy = y[j] - py, s = r[j] + rad;
      if (dx * dx + dy * dy < s * s) return false;
    }
    for (let k = 0; k < this.nBig; k++) {
      const j = this.bigIdx[k];
      const dx = x[j] - px, dy = y[j] - py, s = r[j] + rad;
      if (dx * dx + dy * dy < s * s) return false;
    }
    return true;
  }

  /** insert one particle with a Maxwellian velocity at T if the spot is free */
  tryInsert(px: number, py: number, s: number, T: number): boolean {
    if (this.n >= this.cap) return false;
    if (!this.canPlace(px, py, this.rRef * 1.01)) return false;
    const [vx, vy] = this.mbVel(this.species[s]?.mass ?? 1, T);
    this.addParticle(px, py, vx, vy, s);
    this.nonConservative = true;
    return true;
  }

  smallCount(): number {
    return this.n - this.countBig();
  }

  /** grow or shrink the number of small particles to N (random placement / random removal) */
  setCount(N: number, pick: () => number, T: number): number {
    let small = this.smallCount();
    if (N < small) {
      let guard = 0;
      while (small > N && guard++ < 100000) {
        const i = Math.floor(this.rand.next() * this.n);
        if (this.big[i]) continue;
        this.removeParticle(i);
        small--;
      }
    } else if (N > small) {
      this.cellsValid = false;
      let fails = 0;
      const xr = this.xRight();
      while (small < N && fails < 4000 && this.n < this.cap) {
        const px = this.rand.next() * xr, py = this.rand.next() * this.H;
        if (this.tryInsert(px, py, pick(), T)) {
          small++;
          if (this.n - this.cellsN > 256) this.cellsValid = false;
        } else fails++;
      }
    }
    this.nonConservative = true;
    return small;
  }

  removeInRadius(cx: number, cy: number, R: number): number {
    let k = 0;
    for (let i = this.n - 1; i >= 0; i--) {
      const dx = this.x[i] - cx, dy = this.y[i] - cy;
      if (dx * dx + dy * dy < (R + (this.big[i] ? this.r[i] * 0.5 : 0)) ** 2) {
        this.removeParticle(i);
        k++;
      }
    }
    if (k) this.nonConservative = true;
    return k;
  }

  /** multiply velocities inside a disk by f (heat / cool brush) */
  scaleInRadius(cx: number, cy: number, R: number, f: number): number {
    let k = 0;
    const R2 = R * R;
    for (let i = 0; i < this.n; i++) {
      const dx = this.x[i] - cx, dy = this.y[i] - cy;
      if (dx * dx + dy * dy < R2) {
        this.vx[i] *= f;
        this.vy[i] *= f;
        k++;
      }
    }
    if (k) this.nonConservative = true;
    return k;
  }

  /** drop a heavy Brownian disk at (cx,cy); overlapping small particles are removed */
  insertBig(cx: number, cy: number, R: number, M: number, T: number): number {
    const xr = this.xRight();
    cx = Math.min(Math.max(cx, R + 0.05), xr - R - 0.05);
    cy = Math.min(Math.max(cy, R + 0.05), this.H - R - 0.05);
    if (this.partOn && Math.abs(cx - this.partX) < R + this.wt + 0.05) cx = this.partX + (cx < this.partX ? -1 : 1) * (R + this.wt + 0.1);
    for (let i = this.n - 1; i >= 0; i--) {
      const dx = this.x[i] - cx, dy = this.y[i] - cy;
      const s = this.r[i] + R + 0.05;
      if (dx * dx + dy * dy < s * s) this.removeParticle(i);
    }
    const [vx, vy] = this.mbVel(M, T);
    const i = this.addParticle(cx, cy, vx, vy, 0, R, M);
    this.rebuildBig();
    this.cellsValid = false;
    this.nonConservative = true;
    return i;
  }

  /** push particles out of the partition slab when it is switched on */
  clearPartitionSlab() {
    const px = this.partX;
    for (let i = 0; i < this.n; i++) {
      const s = this.r[i] + this.wt + 0.01;
      const dx = this.x[i] - px;
      if (Math.abs(dx) < s) this.x[i] = px + (dx < 0 ? -s : s);
    }
    this.markDirty();
  }

  // ───────────────────────────────────────────── time stepping

  /**
   * Advance by dt (τ). Sub-steps adaptively so that no particle moves more than
   * 0.3 radii per step (hard disks) or uses h ≤ 0.005τ (LJ). Returns the
   * simulated time actually advanced (less than dt when throttled).
   */
  advance(dt: number, budgetMs = 9): number {
    if (!(dt > 0)) return 0;
    if (this.bigDirty) this.rebuildBig();
    const n = this.n, vx = this.vx, vy = this.vy;
    let v2max = 0;
    for (let i = 0; i < n; i++) {
      const v2 = vx[i] * vx[i] + vy[i] * vy[i];
      if (v2 > v2max) v2max = v2;
    }
    const dragging = this.pistonDrag !== null || this.partDrag !== null;
    const vmax = Math.sqrt(v2max) + Math.abs(this.pV) + Math.abs(this.partV) + (dragging ? DRAG_VLIM : 0) + this.g * dt + 1e-3;
    this.throttled = false;
    // demon threshold = current mean kinetic energy per particle
    this.demonKE = Math.max(1e-9, this.temperature());
    const t0 = performance.now();
    let done = 0;
    if (this.model === 'hd') {
      const hlim = Math.min(0.05, (0.3 * this.rRef) / vmax);
      let steps = Math.max(1, Math.ceil(dt / hlim - 1e-9));
      if (steps > 120) {
        steps = 120;
        this.throttled = true;
      }
      const h = Math.min(dt / steps, hlim);
      for (let s = 0; s < steps; s++) {
        this.stepHD(h);
        done += h;
        if ((s & 7) === 7 && performance.now() - t0 > budgetMs) {
          this.throttled = s < steps - 1;
          break;
        }
      }
      this.lastH = h;
    } else {
      const h = Math.min(0.005, 0.05 / vmax);
      this.ljAcc += dt;
      let steps = Math.floor(this.ljAcc / h);
      if (steps > 60) {
        steps = 60;
        this.throttled = true;
        this.ljAcc = 0;
      } else this.ljAcc -= steps * h;
      for (let s = 0; s < steps; s++) {
        this.stepLJ(h);
        done += h;
        if ((s & 3) === 3 && performance.now() - t0 > budgetMs) {
          this.throttled = s < steps - 1;
          this.ljAcc = 0;
          break;
        }
      }
      this.lastH = h;
    }
    this.t += done;
    this.applyThermostat(done);
    this.sanitize();
    return done;
  }

  private stepHD(h: number) {
    const n = this.n, x = this.x, y = this.y, vx = this.vx, vy = this.vy;
    const g = this.g;
    const hg = 0.5 * g * h * h, gh = g * h;
    for (let i = 0; i < n; i++) {
      x[i] += vx[i] * h;
      y[i] += vy[i] * h - hg;
      vy[i] -= gh;
    }
    this.movePiston(h);
    this.movePartition(h);
    this.buildCells(this.hdCellSize());
    this.collidePairs(h);
    if (this.nBig) this.collideBig(h);
    this.walls(h, true);
    if (this.partOn) this.partitionCollide();
  }

  private stepLJ(h: number) {
    if (this.forcesDirty) this.computeForces();
    const n = this.n, x = this.x, y = this.y, vx = this.vx, vy = this.vy, ax = this.ax, ay = this.ay;
    const hh = 0.5 * h;
    for (let i = 0; i < n; i++) {
      vx[i] += hh * ax[i];
      vy[i] += hh * ay[i];
      x[i] += vx[i] * h;
      y[i] += vy[i] * h;
    }
    this.movePiston(h);
    this.movePartition(h);
    this.walls(h, false);
    if (this.partOn) this.partitionCollide();
    this.computeForces();
    if (this.nBig) this.collideBig(h);
    for (let i = 0; i < n; i++) {
      vx[i] += hh * ax[i];
      vy[i] += hh * ay[i];
    }
    this.virAcc += this.vir * h;
    this.virTime += h;
  }

  private movePiston(h: number) {
    if (!this.pistonOn) {
      this.pV = 0;
      return;
    }
    const lo = this.pistonMinX(), hi = this.W;
    if (this.pistonDrag !== null) {
      const tgt = Math.min(hi, Math.max(lo, this.pistonDrag));
      let v = (tgt - this.pX) / h;
      v = Math.max(-DRAG_VLIM, Math.min(DRAG_VLIM, v));
      this.pV = v;
      this.pX += v * h;
      this.nonConservative = true;
    } else if (this.pistonMode === 'cycle') {
      this.cycleT += h;
      const [clo, chi] = this.cycleBounds();
      const X = clo + ((chi - clo) * (1 + Math.cos((TWO_PI * this.cycleT) / this.cyclePeriod))) / 2;
      this.pV = (X - this.pX) / h;
      if (Math.abs(this.pV) > DRAG_VLIM) this.pV = Math.sign(this.pV) * DRAG_VLIM;
      this.pX += this.pV * h;
      this.nonConservative = true;
    } else {
      const A = (-this.pExt * this.H) / this.pM;
      this.pX += this.pV * h + 0.5 * A * h * h;
      this.pV += A * h;
    }
    if (this.pX < lo) {
      this.pX = Math.min(hi, 2 * lo - this.pX);
      this.pV = Math.abs(this.pV);
    }
    if (this.pX > hi) {
      this.pX = Math.max(lo, 2 * hi - this.pX);
      this.pV = -Math.abs(this.pV);
    }
  }

  private movePartition(h: number) {
    if (!this.partOn || this.partDrag === null) {
      this.partV = 0;
      return;
    }
    const lo = 3, hi = this.xRight() - 3;
    const tgt = Math.min(hi, Math.max(lo, this.partDrag));
    let v = (tgt - this.partX) / h;
    v = Math.max(-DRAG_VLIM, Math.min(DRAG_VLIM, v));
    this.partV = v;
    this.partX += v * h;
    this.nonConservative = true;
  }

  private buildCells(cs: number) {
    const W = this.W, H = this.H;
    const ncx = Math.max(1, Math.floor(W / cs)), ncy = Math.max(1, Math.floor(H / cs));
    const nc = ncx * ncy;
    if (this.cellStart.length < nc + 1) {
      this.cellStart = new Int32Array(nc + 1);
      this.cellCnt = new Int32Array(nc);
    }
    this.ncx = ncx;
    this.ncy = ncy;
    this.csx = W / ncx;
    this.csy = H / ncy;
    this.cellCs = cs;
    const cnt = this.cellCnt, start = this.cellStart, items = this.cellItems;
    cnt.fill(0, 0, nc);
    const n = this.n, x = this.x, y = this.y, big = this.big;
    const icx = 1 / this.csx, icy = 1 / this.csy;
    // first pass: count (cell index cached in items temporarily is not possible — recompute)
    for (let i = 0; i < n; i++) {
      if (big[i]) continue;
      let cx = (x[i] * icx) | 0, cy = (y[i] * icy) | 0;
      if (cx < 0) cx = 0;
      else if (cx >= ncx) cx = ncx - 1;
      if (cy < 0) cy = 0;
      else if (cy >= ncy) cy = ncy - 1;
      cnt[cy * ncx + cx]++;
    }
    let acc = 0;
    for (let c = 0; c < nc; c++) {
      start[c] = acc;
      acc += cnt[c];
      cnt[c] = start[c];
    }
    start[nc] = acc;
    for (let i = 0; i < n; i++) {
      if (big[i]) continue;
      let cx = (x[i] * icx) | 0, cy = (y[i] * icy) | 0;
      if (cx < 0) cx = 0;
      else if (cx >= ncx) cx = ncx - 1;
      if (cy < 0) cy = 0;
      else if (cy >= ncy) cy = ncy - 1;
      items[cnt[cy * ncx + cx]++] = i;
    }
    this.cellsN = n;
    this.cellsValid = true;
  }

  /**
   * Exact elastic collision with time-of-impact correction. If disks i and j
   * overlap while approaching, they are rewound along their (relative-linear)
   * trajectories to the contact time τ ∈ [−h, 0], exchange the elastic impulse
   * along the line of centres there, and are advanced back to the present.
   */
  private resolvePair(i: number, j: number, h: number): void {
    const x = this.x, y = this.y;
    const dx = x[j] - x[i], dy = y[j] - y[i];
    const s = this.r[i] + this.r[j];
    const d2 = dx * dx + dy * dy;
    if (d2 >= s * s) return;
    const vx = this.vx, vy = this.vy;
    const wx = vx[j] - vx[i], wy = vy[j] - vy[i];
    const b = dx * wx + dy * wy;
    if (b >= 0) return; // already separating
    const a = wx * wx + wy * wy;
    const c = d2 - s * s;
    let tau = (-b - Math.sqrt(b * b - a * c)) / a;
    if (tau < -h) tau = -h;
    const cx = dx + wx * tau, cy = dy + wy * tau;
    const cl = Math.sqrt(cx * cx + cy * cy);
    if (cl < 1e-12) return;
    const nx = cx / cl, ny = cy / cl;
    const vn = wx * nx + wy * ny;
    if (vn >= 0) return;
    const mi = this.m[i], mj = this.m[j];
    const J = ((2 * mi * mj) / (mi + mj)) * vn;
    const ki = J / mi, kj = -J / mj;
    vx[i] += ki * nx;
    vy[i] += ki * ny;
    vx[j] += kj * nx;
    vy[j] += kj * ny;
    x[i] -= tau * ki * nx;
    y[i] -= tau * ki * ny;
    x[j] -= tau * kj * nx;
    y[j] -= tau * kj * ny;
    this.pairColl++;
  }

  private collidePairs(h: number) {
    const ncx = this.ncx, ncy = this.ncy, start = this.cellStart, items = this.cellItems;
    const x = this.x, y = this.y, r = this.r;
    const cell = (i: number, c2: number) => {
      const xi = x[i], yi = y[i], ri = r[i];
      const e = start[c2 + 1];
      for (let b = start[c2]; b < e; b++) {
        const j = items[b];
        const dx = x[j] - xi, dy = y[j] - yi, s = ri + r[j];
        if (dx * dx + dy * dy < s * s) this.resolvePair(i, j, h);
      }
    };
    for (let cy = 0; cy < ncy; cy++) {
      for (let cx = 0; cx < ncx; cx++) {
        const c = cy * ncx + cx;
        const s0 = start[c], s1 = start[c + 1];
        if (s0 === s1) continue;
        const right = cx + 1 < ncx, up = cy + 1 < ncy, left = cx > 0;
        for (let a = s0; a < s1; a++) {
          const i = items[a];
          const xi = x[i], yi = y[i], ri = r[i];
          for (let b = a + 1; b < s1; b++) {
            const j = items[b];
            const dx = x[j] - xi, dy = y[j] - yi, s = ri + r[j];
            if (dx * dx + dy * dy < s * s) this.resolvePair(i, j, h);
          }
          if (right) cell(i, c + 1);
          if (up) {
            const cu = c + ncx;
            if (left) cell(i, cu - 1);
            cell(i, cu);
            if (right) cell(i, cu + 1);
          }
        }
      }
    }
  }

  private collideBig(h: number) {
    const start = this.cellStart, items = this.cellItems;
    const x = this.x, y = this.y, r = this.r;
    const rs = this.rRef;
    for (let k = 0; k < this.nBig; k++) {
      const b = this.bigIdx[k];
      const reach = r[b] + rs + 0.1;
      const c0x = Math.max(0, Math.floor((x[b] - reach) / this.csx));
      const c1x = Math.min(this.ncx - 1, Math.floor((x[b] + reach) / this.csx));
      const c0y = Math.max(0, Math.floor((y[b] - reach) / this.csy));
      const c1y = Math.min(this.ncy - 1, Math.floor((y[b] + reach) / this.csy));
      for (let cy = c0y; cy <= c1y; cy++)
        for (let cx = c0x; cx <= c1x; cx++) {
          const c = cy * this.ncx + cx;
          for (let q = start[c]; q < start[c + 1]; q++) this.resolvePair(b, items[q], h);
        }
      for (let k2 = k + 1; k2 < this.nBig; k2++) this.resolvePair(b, this.bigIdx[k2], h);
    }
  }

  /** a particle hitting a thermal wall is re-emitted with the wall's Maxwellian flux distribution */
  private thermalHit(i: number, wall: 0 | 1 | 2, T: number, face: number, h: number): number {
    const mi = this.m[i];
    const s = Math.sqrt(T / mi);
    const x = this.x, y = this.y, vx = this.vx, vy = this.vy;
    const keOld = 0.5 * mi * (vx[i] * vx[i] + vy[i] * vy[i]);
    const vn = s * Math.sqrt(-2 * Math.log(1 - this.rand.next())); // Rayleigh: flux-weighted normal speed
    const vt = s * this.rand.gauss();
    let vnOld: number, dtc: number;
    if (wall === 0) {
      vnOld = -vx[i];
      dtc = Math.min(h, (face - x[i]) / Math.max(vnOld, 1e-12));
      y[i] += (vt - vy[i]) * dtc;
      x[i] = face + vn * dtc;
      vx[i] = vn;
      vy[i] = vt;
    } else if (wall === 1) {
      vnOld = vx[i];
      dtc = Math.min(h, (x[i] - face) / Math.max(vnOld, 1e-12));
      y[i] += (vt - vy[i]) * dtc;
      x[i] = face - vn * dtc;
      vx[i] = -vn;
      vy[i] = vt;
    } else {
      vnOld = -vy[i];
      dtc = Math.min(h, (face - y[i]) / Math.max(vnOld, 1e-12));
      x[i] += (vt - vx[i]) * dtc;
      y[i] = face + vn * dtc;
      vy[i] = vn;
      vx[i] = vt;
    }
    this.heatIn[wall] += 0.5 * mi * (vn * vn + vt * vt) - keOld;
    this.nonConservative = true;
    return mi * (vn + vnOld);
  }

  private walls(h: number, gfix: boolean) {
    const n = this.n, x = this.x, y = this.y, vx = this.vx, vy = this.vy, r = this.r, m = this.m;
    const H = this.H;
    const g = gfix ? this.g : 0;
    const piston = this.pistonOn;
    const freePiston = piston && this.pistonMode === 'free' && this.pistonDrag === null;
    let imp = 0, hits = 0;
    for (let i = 0; i < n; i++) {
      const ri = r[i];
      // left wall
      if (x[i] < ri && vx[i] < 0) {
        hits++;
        if (this.thermL) imp += this.thermalHit(i, 0, this.TL, ri, h);
        else {
          imp += -2 * m[i] * vx[i];
          vx[i] = -vx[i];
          x[i] = 2 * ri - x[i];
        }
      }
      // right wall / piston face
      const xf = (piston ? this.pX : this.W) - ri;
      if (x[i] > xf) {
        if (piston) {
          const u = vx[i] - this.pV;
          if (u > 0) {
            hits++;
            let tau = -(x[i] - xf) / u;
            if (tau < -h) tau = -h;
            let dv: number;
            if (freePiston) {
              const mi = m[i], M = this.pM;
              const v1 = ((mi - M) * vx[i] + 2 * M * this.pV) / (mi + M);
              const V1 = ((M - mi) * this.pV + 2 * mi * vx[i]) / (mi + M);
              dv = v1 - vx[i];
              const dV = V1 - this.pV;
              this.pV = V1;
              this.pX -= tau * dV;
            } else {
              const v1 = 2 * this.pV - vx[i];
              dv = v1 - vx[i];
              this.pistonWork += 0.5 * m[i] * (v1 * v1 - vx[i] * vx[i]);
            }
            vx[i] += dv;
            x[i] -= tau * dv;
            imp += m[i] * Math.abs(dv);
          }
        } else if (vx[i] > 0) {
          hits++;
          if (this.thermR) imp += this.thermalHit(i, 1, this.TR, xf, h);
          else {
            imp += 2 * m[i] * vx[i];
            vx[i] = -vx[i];
            x[i] = 2 * xf - x[i];
          }
        }
      }
      // floor
      if (y[i] < ri && vy[i] < 0) {
        hits++;
        if (this.thermB) imp += this.thermalHit(i, 2, this.TB, ri, h);
        else {
          const v0 = -vy[i];
          const y0 = y[i];
          y[i] = 2 * ri - y0;
          // energy-exact reflection under gravity: ½v² + g y conserved
          const v2 = v0 * v0 - 2 * g * (y[i] - y0);
          const v1 = v2 > 0 ? Math.sqrt(v2) : 0;
          vy[i] = v1;
          imp += m[i] * (v0 + v1);
        }
      }
      // ceiling
      const yt = H - ri;
      if (y[i] > yt && vy[i] > 0) {
        hits++;
        const v0 = vy[i];
        const y0 = y[i];
        y[i] = 2 * yt - y0;
        const v1 = Math.sqrt(v0 * v0 + 2 * g * (y0 - y[i]));
        vy[i] = -v1;
        imp += m[i] * (v0 + v1);
      }
    }
    this.impulse += imp;
    this.wallHits += hits;
  }

  private partitionCollide() {
    const n = this.n, x = this.x, y = this.y, vx = this.vx, vy = this.vy, r = this.r, m = this.m;
    const px = this.partX, wt = this.wt, pv = this.partV;
    const half = Math.max(0, this.hole) * 0.5;
    const yLo = this.holeY - half - wt;
    const yHi = this.holeY + half + wt;
    const hasDoor = this.door !== 'open' && half > 0;
    const demon = this.door === 'demon';
    const ds = this.doorState;
    for (let i = 0; i < n; i++) {
      const ri = r[i];
      const reach = ri + wt;
      const dx = x[i] - px;
      if (dx > reach || dx < -reach) {
        ds[i] = 0;
        continue;
      }
      const yi = y[i];
      // segment index: lower wall, door, upper wall
      let ya: number, yb: number, isDoor = false;
      if (yi <= yLo) {
        ya = -1e9;
        yb = yLo;
      } else if (yi >= yHi) {
        ya = yHi;
        yb = 1e9;
      } else {
        // inside the hole band: check the nearer jamb first, then the door
        const dLo = yi - yLo, dHi = yHi - yi;
        if (!hasDoor) {
          if (dLo < dHi) {
            ya = -1e9;
            yb = yLo;
          } else {
            ya = yHi;
            yb = 1e9;
          }
        } else {
          ya = yLo;
          yb = yHi;
          isDoor = true;
        }
      }
      const cy = yi < ya ? ya : yi > yb ? yb : yi;
      const ddy = yi - cy;
      const d2 = dx * dx + ddy * ddy;
      if (d2 >= reach * reach) {
        ds[i] = 0;
        continue;
      }
      let d = Math.sqrt(d2), nx: number, ny: number;
      if (d < 1e-9) {
        nx = vx[i] > pv ? -1 : 1;
        ny = 0;
        d = 0;
      } else {
        nx = dx / d;
        ny = ddy / d;
      }
      const un = (vx[i] - pv) * nx + vy[i] * ny;
      if (un >= 0) continue;
      if (isDoor && demon) {
        if (ds[i] === 1) continue;
        const ke = 0.5 * m[i] * (vx[i] * vx[i] + vy[i] * vy[i]);
        const fast = ke > this.demonKE;
        const fromLeft = dx < 0;
        if ((fromLeft && fast) || (!fromLeft && !fast)) {
          ds[i] = 1;
          this.demonPass++;
          continue;
        }
        this.demonReject++;
      }
      vx[i] -= 2 * un * nx;
      vy[i] -= 2 * un * ny;
      const pen = reach - d;
      x[i] += 2 * pen * nx;
      y[i] += 2 * pen * ny;
    }
  }

  /** LJ forces, potential energy and virial via the cell list (cell ≥ r_c) */
  private computeForces() {
    this.buildCells(this.rc);
    const n = this.n, x = this.x, y = this.y, ax = this.ax, ay = this.ay, big = this.big;
    ax.fill(0, 0, n);
    ay.fill(0, 0, n);
    const rc2 = this.rc * this.rc;
    const e4 = 4 * this.eps, e24 = 24 * this.eps;
    const ic6 = 1 / (rc2 * rc2 * rc2);
    const uc = e4 * ic6 * (ic6 - 1);
    const rmin2 = 0.7; // soft floor against pathological overlaps (r ≥ 0.84σ)
    const partOn = this.partOn, px = this.partX, hy = this.holeY, hh = Math.max(0, this.hole) * 0.5;
    let pot = 0, vir = 0;
    const ncx = this.ncx, ncy = this.ncy, start = this.cellStart, items = this.cellItems;
    const pairs = (i: number, b0: number, b1: number) => {
      const xi = x[i], yi = y[i];
      let fxi = 0, fyi = 0;
      for (let b = b0; b < b1; b++) {
        const j = items[b];
        const dx = x[j] - xi, dy = y[j] - yi;
        let r2 = dx * dx + dy * dy;
        if (r2 >= rc2) continue;
        if (partOn && (xi - px) * (x[j] - px) < 0 && (Math.abs(yi - hy) > hh || Math.abs(y[j] - hy) > hh)) continue;
        if (r2 < rmin2) r2 = rmin2;
        const inv2 = 1 / r2;
        const s6 = inv2 * inv2 * inv2;
        const fr = e24 * inv2 * s6 * (2 * s6 - 1);
        const fx = fr * dx, fy = fr * dy;
        ax[j] += fx;
        ay[j] += fy;
        fxi -= fx;
        fyi -= fy;
        pot += e4 * s6 * (s6 - 1) - uc;
        vir += fr * r2;
      }
      ax[i] += fxi;
      ay[i] += fyi;
    };
    for (let cy = 0; cy < ncy; cy++) {
      for (let cx = 0; cx < ncx; cx++) {
        const c = cy * ncx + cx;
        const s0 = start[c], s1 = start[c + 1];
        if (s0 === s1) continue;
        const right = cx + 1 < ncx, up = cy + 1 < ncy, left = cx > 0;
        for (let a = s0; a < s1; a++) {
          const i = items[a];
          pairs(i, a + 1, s1);
          if (right) pairs(i, start[c + 1], start[c + 2]);
          if (up) {
            const cu = c + ncx;
            if (left) pairs(i, start[cu - 1], start[cu]);
            pairs(i, start[cu], start[cu + 1]);
            if (right) pairs(i, start[cu + 1], start[cu + 2]);
          }
        }
      }
    }
    const g = this.g, im = this.im;
    for (let i = 0; i < n; i++) {
      if (big[i]) {
        ax[i] = 0;
        ay[i] = -g;
        continue;
      }
      ax[i] *= im[i];
      ay[i] = ay[i] * im[i] - g;
    }
    this.pot = pot;
    this.vir = vir;
    this.forcesDirty = false;
  }

  private applyThermostat(dt: number) {
    if (this.thermostat === 'off' || dt <= 0 || this.n === 0) return;
    const T0 = Math.max(1e-6, this.Ttarget);
    const keBefore = this.kinetic();
    if (this.thermostat === 'berendsen') {
      const T = keBefore / this.n;
      if (T < 1e-9) {
        this.thermalize(T0 * 0.1, 'mb');
      } else {
        let l2 = 1 + (dt / this.tauT) * (T0 / T - 1);
        l2 = Math.min(1.44, Math.max(0.64, l2));
        const l = Math.sqrt(l2);
        for (let i = 0; i < this.n; i++) {
          this.vx[i] *= l;
          this.vy[i] *= l;
        }
      }
    } else {
      const p = 1 - Math.exp(-this.andersenNu * dt);
      for (let i = 0; i < this.n; i++) {
        if (this.rand.next() < p) {
          const [a, b] = this.mbVel(this.m[i], T0);
          this.vx[i] = a;
          this.vy[i] = b;
        }
      }
    }
    this.heatIn[3] += this.kinetic() - keBefore;
    this.nonConservative = true;
  }

  /** NaN / runaway guard — never lets a bad particle poison the system */
  private sanitize() {
    const n = this.n, x = this.x, y = this.y, vx = this.vx, vy = this.vy, r = this.r;
    const xr = this.xRight(), H = this.H;
    const vc2 = VCAP * VCAP;
    for (let i = 0; i < n; i++) {
      if (!(x[i] === x[i] && y[i] === y[i] && vx[i] === vx[i] && vy[i] === vy[i]) || !Number.isFinite(vx[i] + vy[i] + x[i] + y[i])) {
        x[i] = r[i] + this.rand.next() * Math.max(0, xr - 2 * r[i]);
        y[i] = r[i] + this.rand.next() * Math.max(0, H - 2 * r[i]);
        vx[i] = 0;
        vy[i] = 0;
        this.nonConservative = true;
        this.markDirty();
        continue;
      }
      const v2 = vx[i] * vx[i] + vy[i] * vy[i];
      if (v2 > vc2) {
        const s = VCAP / Math.sqrt(v2);
        vx[i] *= s;
        vy[i] *= s;
        this.nonConservative = true;
      }
      const ri = r[i];
      if (x[i] < ri - 0.5 * ri) x[i] = ri;
      else if (x[i] > xr - ri + 0.5 * ri) x[i] = xr - ri;
      if (y[i] < 0.5 * ri) y[i] = ri;
      else if (y[i] > H - 0.5 * ri) y[i] = H - ri;
    }
    if (!Number.isFinite(this.pX + this.pV)) {
      this.pX = this.W;
      this.pV = 0;
    }
  }

  // ───────────────────────────────────────────── structure analysis

  /**
   * Bond-orientational order |ψ6| per particle (1 = perfect hexagonal
   * environment). Neighbours within `cut` (σ).
   */
  computePsi6(out: Float32Array, cut: number) {
    if (!this.cellsValid || this.cellCs < cut || this.cellsN !== this.n) this.buildCells(Math.max(cut, this.model === 'lj' ? this.rc : this.hdCellSize()));
    const n = this.n, x = this.x, y = this.y, big = this.big;
    const ncx = this.ncx, ncy = this.ncy, start = this.cellStart, items = this.cellItems;
    const cut2 = cut * cut;
    const icx = 1 / this.csx, icy = 1 / this.csy;
    for (let i = 0; i < n; i++) {
      if (big[i]) {
        out[i] = 0;
        continue;
      }
      const xi = x[i], yi = y[i];
      let cx = (xi * icx) | 0, cy = (yi * icy) | 0;
      cx = cx < 0 ? 0 : cx >= ncx ? ncx - 1 : cx;
      cy = cy < 0 ? 0 : cy >= ncy ? ncy - 1 : cy;
      let re = 0, imv = 0, k = 0;
      for (let oy = -1; oy <= 1; oy++) {
        const yy = cy + oy;
        if (yy < 0 || yy >= ncy) continue;
        for (let ox = -1; ox <= 1; ox++) {
          const xx = cx + ox;
          if (xx < 0 || xx >= ncx) continue;
          const c = yy * ncx + xx;
          for (let b = start[c]; b < start[c + 1]; b++) {
            const j = items[b];
            if (j === i) continue;
            const dx = x[j] - xi, dy = y[j] - yi;
            const r2 = dx * dx + dy * dy;
            if (r2 >= cut2 || r2 < 1e-12) continue;
            // cos6θ, sin6θ from the unit vector via Chebyshev identities (no atan2)
            const inv = 1 / Math.sqrt(r2);
            const c1 = dx * inv, s1 = dy * inv;
            const c2 = c1 * c1 - s1 * s1, s2 = 2 * c1 * s1;
            const c3 = c2 * c1 - s2 * s1, s3 = s2 * c1 + c2 * s1;
            re += c3 * c3 - s3 * s3;
            imv += 2 * c3 * s3;
            k++;
          }
        }
      }
      out[i] = k >= 2 ? Math.sqrt(re * re + imv * imv) / k : 0;
    }
  }
}
