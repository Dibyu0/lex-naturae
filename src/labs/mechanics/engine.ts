/**
 * LEX NATURAE — 2D rigid-body engine (no DOM).
 *
 * Erin Catto lineage (Box2D-lite → Box2D v3 "soft step"):
 *  - shapes: circles (treated as spheres for mass/inertia), convex polygons, static 2-vertex segments
 *  - broadphase: incremental sweep-and-prune on x (insertion sort, nearly O(n) frame to frame)
 *  - narrowphase: SAT + reference-face clipping (2-point manifolds) for polygon/polygon, Voronoi-region
 *    circle/polygon, circle/circle; speculative contacts (velocity-scaled margin) against tunnelling
 *  - solver: sub-stepped sequential impulses with accumulated-impulse clamping, warm starting,
 *    Coulomb friction, soft-step (mass-spring-damper) penetration recovery + rigid relax pass,
 *    rolling resistance
 *  - restitution: Guendelman-style collision pass on approaching contacts (per sub-step, iterated
 *    sweeps, 2-point block solve). This propagates impulses through touching chains — the reason a
 *    Newton's cradle transmits momentum correctly here.
 *  - joints: revolute pin (+motor), distance rod, rope (max length), Hooke spring (explicit,
 *    symplectic), mouse (soft point constraint)
 *  - environment: gravity, quadratic air drag ½ρC_dA|v|v
 *  - islands (union-find) + sleeping
 */

export const LINEAR_SLOP = 0.005;
const SPEC_BASE = 4 * LINEAR_SLOP;
const MAX_PUSHOUT = 3; // m/s
const MAX_V = 300;
const MAX_W = 200;

export type ShapeKind = 'circle' | 'poly';

export interface BodyOpts {
  isStatic?: boolean;
  density?: number; // kg/m³
  friction?: number;
  restitution?: number;
  angle?: number;
  vx?: number;
  vy?: number;
  w?: number;
  material?: string;
  color?: string;
  depth?: number; // prism depth for polygons (m)
  cat?: number;
  mask?: number;
  crr?: number; // rolling-resistance coefficient (circles)
  dragScale?: number;
  cd?: number;
  label?: string;
  disk?: boolean; // circle as thin disk instead of sphere
  mass?: number; // override: density is rescaled so the body has exactly this mass (kg)
}

let NEXT_ID = 1;

export class Body {
  readonly id = NEXT_ID++;
  shape: ShapeKind;
  radius = 0; // circle radius / bounding radius for polygons
  n = 0;
  lv: Float64Array = new Float64Array(0);
  ln: Float64Array = new Float64Array(0);
  wv: Float64Array = new Float64Array(0);
  wn: Float64Array = new Float64Array(0);
  x = 0; y = 0; a = 0;
  c = 1; s = 0;
  vx = 0; vy = 0; w = 0;
  mass = 0; invMass = 0; I = 0; invI = 0;
  area = 0;
  depth = 1;
  density = 600;
  friction = 0.5;
  restitution = 0.2;
  crr = 0;
  cd = 1;
  dragScale = 1;
  isStatic = false;
  cat = 1; mask = 0xffff;
  awake = true;
  sleepTime = 0;
  minX = 0; minY = 0; maxX = 0; maxY = 0;
  fminX = 0; fminY = 0; fmaxX = 0; fmaxY = 0;
  /** chain segments: neighbouring vertices (ghost vertices) for smooth collision, or NaN */
  g0x = NaN; g0y = NaN; g3x = NaN; g3y = NaN;
  // decoration (used by the renderer, ignored by physics)
  material = 'wood';
  color = '';
  label = '';
  shade = 0; // per-body random tint −1..1
  trail: Float32Array | null = null;
  trailHead = 0;
  trailLen = 0;
  // scratch
  fx = 0; fy = 0; tq = 0;
  island = 0;
  evStamp = 0;
  px = 0; py = 0; pa = 0;
  tag = '';

  constructor(shape: ShapeKind) {
    this.shape = shape;
  }

  setAngle(a: number) {
    this.a = a;
    this.c = Math.cos(a);
    this.s = Math.sin(a);
  }

  /** world-space vertex/normal cache + AABB (margin added by caller) */
  sync() {
    const c = this.c, s = this.s;
    if (this.shape === 'poly') {
      const lv = this.lv, ln = this.ln, wv = this.wv, wn = this.wn;
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (let i = 0; i < this.n; i++) {
        const lx = lv[2 * i], ly = lv[2 * i + 1];
        const wx = this.x + c * lx - s * ly;
        const wy = this.y + s * lx + c * ly;
        wv[2 * i] = wx;
        wv[2 * i + 1] = wy;
        const nx = ln[2 * i], ny = ln[2 * i + 1];
        wn[2 * i] = c * nx - s * ny;
        wn[2 * i + 1] = s * nx + c * ny;
        if (wx < x0) x0 = wx;
        if (wx > x1) x1 = wx;
        if (wy < y0) y0 = wy;
        if (wy > y1) y1 = wy;
      }
      this.minX = x0; this.minY = y0; this.maxX = x1; this.maxY = y1;
    } else {
      const r = this.radius;
      this.minX = this.x - r; this.maxX = this.x + r;
      this.minY = this.y - r; this.maxY = this.y + r;
    }
  }

  /** speed bound used for speculative margins */
  speedBound() {
    return Math.hypot(this.vx, this.vy) + Math.abs(this.w) * this.radius;
  }

  containsPoint(px: number, py: number, tol = 0): boolean {
    if (this.shape === 'circle') {
      const dx = px - this.x, dy = py - this.y;
      return dx * dx + dy * dy <= (this.radius + tol) * (this.radius + tol);
    }
    if (this.n === 2) {
      return distToSegment(px, py, this.wv[0], this.wv[1], this.wv[2], this.wv[3]) <= Math.max(tol, 0.06);
    }
    for (let i = 0; i < this.n; i++) {
      const d = this.wn[2 * i] * (px - this.wv[2 * i]) + this.wn[2 * i + 1] * (py - this.wv[2 * i + 1]);
      if (d > tol) return false;
    }
    return true;
  }

  /** world point → body local */
  toLocal(px: number, py: number): [number, number] {
    const dx = px - this.x, dy = py - this.y;
    return [this.c * dx + this.s * dy, -this.s * dx + this.c * dy];
  }
  toWorld(lx: number, ly: number): [number, number] {
    return [this.x + this.c * lx - this.s * ly, this.y + this.s * lx + this.c * ly];
  }

  kinetic() {
    return 0.5 * this.mass * (this.vx * this.vx + this.vy * this.vy) + 0.5 * this.I * this.w * this.w;
  }

  applyImpulse(jx: number, jy: number, px: number, py: number) {
    if (this.isStatic) return;
    this.vx += jx * this.invMass;
    this.vy += jy * this.invMass;
    this.w += this.invI * ((px - this.x) * jy - (py - this.y) * jx);
    this.awake = true;
    this.sleepTime = 0;
  }
}

export function distToSegment(px: number, py: number, ax: number, ay: number, bx: number, by: number) {
  const ex = bx - ax, ey = by - ay;
  const l2 = ex * ex + ey * ey;
  let t = l2 > 0 ? ((px - ax) * ex + (py - ay) * ey) / l2 : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  return Math.hypot(px - ax - t * ex, py - ay - t * ey);
}

/** Andrew's monotone chain → CCW hull, flat [x,y,...] */
export function convexHull(pts: number[]): number[] {
  const n = pts.length / 2;
  const idx = Array.from({ length: n }, (_, i) => i).sort((i, j) => pts[2 * i] - pts[2 * j] || pts[2 * i + 1] - pts[2 * j + 1]);
  const cross = (o: number, a: number, b: number) =>
    (pts[2 * a] - pts[2 * o]) * (pts[2 * b + 1] - pts[2 * o + 1]) - (pts[2 * a + 1] - pts[2 * o + 1]) * (pts[2 * b] - pts[2 * o]);
  const lower: number[] = [];
  for (const i of idx) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], i) <= 1e-9) lower.pop();
    lower.push(i);
  }
  const upper: number[] = [];
  for (let k = idx.length - 1; k >= 0; k--) {
    const i = idx[k];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], i) <= 1e-9) upper.pop();
    upper.push(i);
  }
  upper.pop();
  lower.pop();
  const hull = lower.concat(upper);
  const out: number[] = [];
  for (const i of hull) out.push(pts[2 * i], pts[2 * i + 1]);
  return out;
}

// ───────────────────────────────────────────── contacts

class Manifold {
  nx = 0; ny = 0; count = 0;
  px = new Float64Array(2); py = new Float64Array(2);
  sep = new Float64Array(2);
  id = new Int32Array(2);
}

export class Contact {
  a: Body; b: Body;
  key: number;
  nx = 0; ny = 0; count = 0;
  id = new Int32Array(2);
  px = new Float64Array(2); py = new Float64Array(2); // world contact points at detection
  sep = new Float64Array(2);
  rAx = new Float64Array(2); rAy = new Float64Array(2);
  rBx = new Float64Array(2); rBy = new Float64Array(2);
  lAx = new Float64Array(2); lAy = new Float64Array(2);
  lBx = new Float64Array(2); lBy = new Float64Array(2);
  nMass = new Float64Array(2); tMass = new Float64Array(2);
  nImp = new Float64Array(2); tImp = new Float64Array(2);
  rollImp = 0; rollMass = 0; rolling = 0;
  block = false; i11 = 0; i12 = 0; i22 = 0;
  friction = 0.5; restitution = 0;
  stamp = 0;
  constructor(a: Body, b: Body, key: number) {
    this.a = a;
    this.b = b;
    this.key = key;
  }
  /** current separation of point i given current body poses */
  separation(i: number) {
    const A = this.a, B = this.b;
    const ax = A.x + A.c * this.lAx[i] - A.s * this.lAy[i];
    const ay = A.y + A.s * this.lAx[i] + A.c * this.lAy[i];
    const bx = B.x + B.c * this.lBx[i] - B.s * this.lBy[i];
    const by = B.y + B.s * this.lBx[i] + B.c * this.lBy[i];
    return (bx - ax) * this.nx + (by - ay) * this.ny + this.sep[i];
  }
}

let sepEdge = 0;
function maxSeparation(A: Body, B: Body): number {
  let best = -Infinity, bi = 0;
  const av = A.wv, an = A.wn, bv = B.wv, nb = B.n;
  for (let i = 0; i < A.n; i++) {
    const nx = an[2 * i], ny = an[2 * i + 1];
    const vx = av[2 * i], vy = av[2 * i + 1];
    let si = Infinity;
    for (let j = 0; j < nb; j++) {
      const d = nx * (bv[2 * j] - vx) + ny * (bv[2 * j + 1] - vy);
      if (d < si) si = d;
    }
    if (si > best) {
      best = si;
      bi = i;
    }
  }
  sepEdge = bi;
  return best;
}

function collidePolygons(A: Body, B: Body, spec: number, M: Manifold) {
  M.count = 0;
  const sA = maxSeparation(A, B);
  const eA = sepEdge;
  if (sA > spec) return;
  const sB = maxSeparation(B, A);
  const eB = sepEdge;
  if (sB > spec) return;
  let R = A, I = B, edge = eA, flip = 0;
  if (sB > sA + 0.1 * LINEAR_SLOP) {
    R = B; I = A; edge = eB; flip = 1;
  }
  const i2 = (edge + 1) % R.n;
  const v1x = R.wv[2 * edge], v1y = R.wv[2 * edge + 1];
  const v2x = R.wv[2 * i2], v2y = R.wv[2 * i2 + 1];
  const nx = R.wn[2 * edge], ny = R.wn[2 * edge + 1];
  // incident edge: most anti-parallel
  let minDot = Infinity, inc = 0;
  for (let j = 0; j < I.n; j++) {
    const d = nx * I.wn[2 * j] + ny * I.wn[2 * j + 1];
    if (d < minDot) {
      minDot = d;
      inc = j;
    }
  }
  const j2 = (inc + 1) % I.n;
  let ax = I.wv[2 * inc], ay = I.wv[2 * inc + 1], bx = I.wv[2 * j2], by = I.wv[2 * j2 + 1];
  let ida = inc, idb = j2;
  let tx = v2x - v1x, ty = v2y - v1y;
  const tl = Math.hypot(tx, ty) || 1;
  tx /= tl; ty /= tl;
  const lo = tx * v1x + ty * v1y;
  const hi = tx * v2x + ty * v2y;
  let da = tx * ax + ty * ay - lo, db = tx * bx + ty * by - lo;
  if (da < 0 && db < 0) return;
  if (da < 0) {
    const t = da / (da - db);
    ax += t * (bx - ax); ay += t * (by - ay);
    ida = 32 + 2 * inc;
  } else if (db < 0) {
    const t = db / (db - da);
    bx += t * (ax - bx); by += t * (ay - by);
    idb = 32 + 2 * inc;
  }
  da = hi - (tx * ax + ty * ay);
  db = hi - (tx * bx + ty * by);
  if (da < 0 && db < 0) return;
  if (da < 0) {
    const t = da / (da - db);
    ax += t * (bx - ax); ay += t * (by - ay);
    ida = 33 + 2 * inc;
  } else if (db < 0) {
    const t = db / (db - da);
    bx += t * (ax - bx); by += t * (ay - by);
    idb = 33 + 2 * inc;
  }
  const front = nx * v1x + ny * v1y;
  const base = (flip << 16) | (edge << 8);
  const sa = nx * ax + ny * ay - front;
  const sb = nx * bx + ny * by - front;
  if (sa <= spec) {
    const k = M.count++;
    M.px[k] = ax - 0.5 * sa * nx; M.py[k] = ay - 0.5 * sa * ny;
    M.sep[k] = sa; M.id[k] = base | ida;
  }
  if (sb <= spec) {
    const k = M.count++;
    M.px[k] = bx - 0.5 * sb * nx; M.py[k] = by - 0.5 * sb * ny;
    M.sep[k] = sb; M.id[k] = base | idb;
  }
  M.nx = flip ? -nx : nx;
  M.ny = flip ? -ny : ny;
}

/** A = polygon, B = circle; normal from A to B */
function collidePolyCircle(A: Body, B: Body, spec: number, M: Manifold) {
  M.count = 0;
  const cx = B.x, cy = B.y, r = B.radius;
  if (A.n === 2 && (A.g0x === A.g0x || A.g3x === A.g3x)) {
    collideChainCircle(A, B, spec, M);
    return;
  }
  let best = -Infinity, bi = 0;
  for (let i = 0; i < A.n; i++) {
    const d = A.wn[2 * i] * (cx - A.wv[2 * i]) + A.wn[2 * i + 1] * (cy - A.wv[2 * i + 1]);
    if (d > best) {
      best = d;
      bi = i;
    }
  }
  if (best > r + spec) return;
  const i2 = (bi + 1) % A.n;
  const v1x = A.wv[2 * bi], v1y = A.wv[2 * bi + 1], v2x = A.wv[2 * i2], v2y = A.wv[2 * i2 + 1];
  let nx = A.wn[2 * bi], ny = A.wn[2 * bi + 1], dist = best;
  let id = bi;
  if (best > 1e-9) {
    const u1 = (cx - v1x) * (v2x - v1x) + (cy - v1y) * (v2y - v1y);
    const u2 = (cx - v2x) * (v1x - v2x) + (cy - v2y) * (v1y - v2y);
    if (u1 <= 0) {
      const dx = cx - v1x, dy = cy - v1y;
      dist = Math.hypot(dx, dy);
      if (dist - r > spec) return;
      if (dist > 1e-12) { nx = dx / dist; ny = dy / dist; }
      id = 64 + bi;
    } else if (u2 <= 0) {
      const dx = cx - v2x, dy = cy - v2y;
      dist = Math.hypot(dx, dy);
      if (dist - r > spec) return;
      if (dist > 1e-12) { nx = dx / dist; ny = dy / dist; }
      id = 64 + i2;
    }
  }
  const s = dist - r;
  M.count = 1;
  M.nx = nx; M.ny = ny;
  M.sep[0] = s;
  M.px[0] = cx - nx * (r + 0.5 * s);
  M.py[0] = cy - ny * (r + 0.5 * s);
  M.id[0] = id;
}

/**
 * Smooth chain segment vs circle (Box2D's ghost-vertex edge test): a vertex shared with a neighbour
 * only produces a contact if the circle is not already in the neighbour's region, so a ball glides
 * across chain joints without "ghost" collisions.
 */
function collideChainCircle(A: Body, B: Body, spec: number, M: Manifold) {
  M.count = 0;
  const qx = B.x, qy = B.y, r = B.radius;
  const ax = A.wv[0], ay = A.wv[1], bx = A.wv[2], by = A.wv[3];
  const ex = bx - ax, ey = by - ay;
  const u = ex * (bx - qx) + ey * (by - qy);
  const v = ex * (qx - ax) + ey * (qy - ay);
  let px: number, py: number, id: number;
  if (v <= 0) {
    if (A.g0x === A.g0x) {
      const e1x = ax - A.g0x, e1y = ay - A.g0y;
      if (e1x * (ax - qx) + e1y * (ay - qy) > 0) return; // previous segment owns this region
    }
    px = ax; py = ay; id = 64;
  } else if (u <= 0) {
    if (A.g3x === A.g3x) {
      const e2x = A.g3x - bx, e2y = A.g3y - by;
      if (e2x * (qx - bx) + e2y * (qy - by) > 0) return; // next segment owns this region
    }
    px = bx; py = by; id = 65;
  } else {
    const l2 = ex * ex + ey * ey;
    px = ax + (ex * v) / l2;
    py = ay + (ey * v) / l2;
    id = 0;
  }
  const dx = qx - px, dy = qy - py;
  const d = Math.hypot(dx, dy);
  const s = d - r;
  if (s > spec) return;
  let nx: number, ny: number;
  if (d > 1e-9) { nx = dx / d; ny = dy / d; }
  else { const l = Math.hypot(ex, ey) || 1; nx = ey / l; ny = -ex / l; }
  M.count = 1;
  M.nx = nx; M.ny = ny;
  M.sep[0] = s;
  M.px[0] = qx - nx * (r + 0.5 * s);
  M.py[0] = qy - ny * (r + 0.5 * s);
  M.id[0] = id;
}

function collideCircles(A: Body, B: Body, spec: number, M: Manifold) {
  M.count = 0;
  const dx = B.x - A.x, dy = B.y - A.y;
  const d = Math.hypot(dx, dy);
  const s = d - A.radius - B.radius;
  if (s > spec) return;
  let nx = 0, ny = 1;
  if (d > 1e-12) { nx = dx / d; ny = dy / d; }
  M.count = 1;
  M.nx = nx; M.ny = ny;
  M.sep[0] = s;
  M.px[0] = A.x + nx * (A.radius + 0.5 * s);
  M.py[0] = A.y + ny * (A.radius + 0.5 * s);
  M.id[0] = 0;
}

// ───────────────────────────────────────────── joints

export type JointKind = 'pin' | 'rod' | 'rope' | 'spring' | 'mouse';

export class Joint {
  kind: JointKind;
  a: Body | null; // null → world
  b: Body;
  /** local anchor on A (or world point when a === null) */
  ax = 0; ay = 0;
  /** local anchor on B */
  bx = 0; by = 0;
  length = 1; // rod length / rope max length / spring rest length
  k = 100; // spring stiffness N/m
  damping = 0; // spring damping N·s/m
  motor = false;
  motorSpeed = 0;
  maxMotorTorque = 0;
  collideConnected = true;
  // mouse
  tx = 0; ty = 0;
  hertz = 5; zeta = 0.7; maxForce = 1e4;
  // solver state
  impX = 0; impY = 0; imp = 0; motorImp = 0;
  /** last spring force / rope tension for display (N) */
  force = 0;
  readonly id = NEXT_ID++;
  color = '';
  constructor(kind: JointKind, a: Body | null, b: Body) {
    this.kind = kind;
    this.a = a;
    this.b = b;
  }
  /** world anchor points */
  anchorA(): [number, number] {
    const A = this.a;
    if (!A) return [this.ax, this.ay];
    return [A.x + A.c * this.ax - A.s * this.ay, A.y + A.s * this.ax + A.c * this.ay];
  }
  anchorB(): [number, number] {
    const B = this.b;
    return [B.x + B.c * this.bx - B.s * this.by, B.y + B.s * this.bx + B.c * this.by];
  }
  currentLength() {
    const [x1, y1] = this.anchorA();
    const [x2, y2] = this.anchorB();
    return Math.hypot(x2 - x1, y2 - y1);
  }
}

interface Soft {
  biasRate: number;
  massScale: number;
  impulseScale: number;
}
function makeSoft(hertz: number, zeta: number, h: number): Soft {
  if (hertz === 0) return { biasRate: 0, massScale: 1, impulseScale: 0 };
  const omega = 2 * Math.PI * hertz;
  const a1 = 2 * zeta + h * omega;
  const a2 = h * omega * a1;
  const a3 = 1 / (1 + a2);
  return { biasRate: omega / a1, massScale: a2 * a3, impulseScale: a3 };
}

// ───────────────────────────────────────────── world

export interface StepStats {
  contacts: number;
  points: number;
  events: number;
  awake: number;
}

export class World {
  bodies: Body[] = [];
  joints: Joint[] = [];
  contacts = new Map<number, Contact>();
  active: Contact[] = [];
  gx = 0;
  gy = -9.81;
  airDensity = 0; // kg/m³ (0 = vacuum)
  substeps = 8;
  iterations = 1;
  allowSleep = true;
  restitutionThreshold = 0.35;
  contactHertz = 60;
  linearDamping = 0;
  angularDamping = 0.02;
  killY = -400;
  time = 0;
  stepCount = 0;
  stats: StepStats = { contacts: 0, points: 0, events: 0, awake: 0 };
  /** called when a body is removed (e.g. falls out of the world) */
  onRemove: ((b: Body) => void) | null = null;

  private sap: Body[] = [];
  private noCollide = new Set<number>();
  private M = new Manifold();
  private oldId = new Int32Array(2);
  private oldN = new Float64Array(2);
  private oldT = new Float64Array(2);
  private contactSoft: Soft = makeSoft(30, 10, 1 / 480);
  private staticSoft: Soft = makeSoft(60, 10, 1 / 480);
  private jointSoft: Soft = makeSoft(60, 2, 1 / 480);
  private parent: Int32Array = new Int32Array(64);

  // ───────── creation
  private applyOpts(b: Body, o: BodyOpts) {
    b.isStatic = !!o.isStatic;
    if (b.isStatic) b.restitution = 0; // static geometry never adds bounce unless asked to
    if (o.density !== undefined) b.density = o.density;
    if (o.friction !== undefined) b.friction = o.friction;
    if (o.restitution !== undefined) b.restitution = o.restitution;
    if (o.material !== undefined) b.material = o.material;
    if (o.color !== undefined) b.color = o.color;
    if (o.cat !== undefined) b.cat = o.cat;
    if (o.mask !== undefined) b.mask = o.mask;
    if (o.crr !== undefined) b.crr = o.crr;
    if (o.dragScale !== undefined) b.dragScale = o.dragScale;
    if (o.label !== undefined) b.label = o.label;
    b.vx = o.vx ?? 0;
    b.vy = o.vy ?? 0;
    b.w = o.w ?? 0;
    b.setAngle(o.angle ?? 0);
    b.shade = Math.random() * 2 - 1;
  }

  addCircle(x: number, y: number, r: number, o: BodyOpts = {}): Body {
    const b = new Body('circle');
    b.radius = Math.max(r, 0.01);
    b.x = x;
    b.y = y;
    this.applyOpts(b, o);
    b.cd = o.cd ?? 0.47;
    b.depth = 2 * b.radius;
    if (b.isStatic) {
      b.mass = b.invMass = b.I = b.invI = 0;
    } else if (o.disk) {
      const d = o.depth ?? 2 * r;
      b.depth = d;
      b.mass = b.density * Math.PI * r * r * d;
      b.I = 0.5 * b.mass * r * r;
    } else {
      b.mass = b.density * (4 / 3) * Math.PI * r * r * r;
      b.I = 0.4 * b.mass * r * r;
    }
    b.area = Math.PI * r * r;
    this.finishBody(b, o);
    return b;
  }

  /** verts: flat local CCW (any centre; recentred on the centroid). (x,y) is the position of the local origin. */
  addPolygon(x: number, y: number, verts: number[], o: BodyOpts = {}): Body {
    let v = verts.slice();
    // ensure CCW
    let ar = 0;
    const n0 = v.length / 2;
    for (let i = 0; i < n0; i++) {
      const j = (i + 1) % n0;
      ar += v[2 * i] * v[2 * j + 1] - v[2 * j] * v[2 * i + 1];
    }
    if (ar < 0) {
      const r: number[] = [];
      for (let i = n0 - 1; i >= 0; i--) r.push(v[2 * i], v[2 * i + 1]);
      v = r;
    }
    const b = new Body('poly');
    const n = v.length / 2;
    b.n = n;
    // mass properties (Box2D b2ComputePolygonMass), about v0
    let area = 0, cx = 0, cy = 0, J = 0;
    if (n >= 3) {
      const ox = v[0], oy = v[1];
      for (let i = 1; i < n - 1; i++) {
        const e1x = v[2 * i] - ox, e1y = v[2 * i + 1] - oy;
        const e2x = v[2 * i + 2] - ox, e2y = v[2 * i + 3] - oy;
        const D = e1x * e2y - e1y * e2x;
        const tri = 0.5 * D;
        area += tri;
        cx += tri * (e1x + e2x) / 3;
        cy += tri * (e1y + e2y) / 3;
        const ix = e1x * e1x + e2x * e1x + e2x * e2x;
        const iy = e1y * e1y + e2y * e1y + e2y * e2y;
        J += (0.25 / 3) * D * (ix + iy);
      }
      cx /= area;
      cy /= area;
      J -= area * (cx * cx + cy * cy);
      cx += ox;
      cy += oy;
    } else {
      cx = 0.5 * (v[0] + v[2]);
      cy = 0.5 * (v[1] + v[3]);
    }
    this.applyOpts(b, o);
    b.lv = new Float64Array(2 * n);
    b.ln = new Float64Array(2 * n);
    b.wv = new Float64Array(2 * n);
    b.wn = new Float64Array(2 * n);
    let rmax = 0;
    for (let i = 0; i < n; i++) {
      b.lv[2 * i] = v[2 * i] - cx;
      b.lv[2 * i + 1] = v[2 * i + 1] - cy;
      rmax = Math.max(rmax, Math.hypot(b.lv[2 * i], b.lv[2 * i + 1]));
    }
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const ex = b.lv[2 * j] - b.lv[2 * i], ey = b.lv[2 * j + 1] - b.lv[2 * i + 1];
      const l = Math.hypot(ex, ey) || 1;
      b.ln[2 * i] = ey / l;
      b.ln[2 * i + 1] = -ex / l;
    }
    b.radius = rmax;
    // body origin goes to the centroid (world position of centroid)
    const c = Math.cos(b.a), s = Math.sin(b.a);
    b.x = x + c * cx - s * cy;
    b.y = y + s * cx + c * cy;
    b.area = Math.max(area, 0);
    b.cd = o.cd ?? 1.05;
    b.depth = o.depth ?? Math.min(1.2, Math.max(0.05, Math.sqrt(b.area)));
    if (b.isStatic || n < 3) {
      b.isStatic = true;
      b.mass = b.invMass = b.I = b.invI = 0;
    } else {
      b.mass = b.density * area * b.depth;
      b.I = b.density * b.depth * J;
    }
    this.finishBody(b, o);
    return b;
  }

  addBox(x: number, y: number, w: number, h: number, o: BodyOpts = {}): Body {
    const hw = w / 2, hh = h / 2;
    return this.addPolygon(x, y, [-hw, -hh, hw, -hh, hw, hh, -hw, hh], o);
  }

  /** static two-sided segment (zero thickness) */
  addSegment(x1: number, y1: number, x2: number, y2: number, o: BodyOpts = {}): Body {
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
    return this.addPolygon(mx, my, [x1 - mx, y1 - my, x2 - mx, y2 - my], { ...o, isStatic: true });
  }

  /** static smooth chain through points [x0,y0,x1,y1,…]: segments share ghost vertices */
  addChain(pts: number[], o: BodyOpts = {}): Body[] {
    const n = pts.length / 2;
    const out: Body[] = [];
    for (let i = 0; i < n - 1; i++) {
      const s = this.addSegment(pts[2 * i], pts[2 * i + 1], pts[2 * i + 2], pts[2 * i + 3], o);
      if (i > 0) { s.g0x = pts[2 * i - 2]; s.g0y = pts[2 * i - 1]; }
      if (i < n - 2) { s.g3x = pts[2 * i + 4]; s.g3y = pts[2 * i + 5]; }
      s.tag = 'chain';
      out.push(s);
    }
    return out;
  }

  private finishBody(b: Body, o: BodyOpts) {
    if (!b.isStatic) {
      if (o.mass !== undefined && o.mass > 0 && b.mass > 0) {
        const f = o.mass / b.mass;
        b.mass *= f;
        b.I *= f;
        b.density *= f;
      }
      b.invMass = b.mass > 0 ? 1 / b.mass : 0;
      b.invI = b.I > 0 ? 1 / b.I : 0;
    }
    b.px = b.x; b.py = b.y; b.pa = b.a;
    b.sync();
    this.bodies.push(b);
    this.sap.push(b);
  }

  addJoint(j: Joint): Joint {
    this.joints.push(j);
    this.rebuildFilter();
    j.b.awake = true;
    j.b.sleepTime = 0;
    if (j.a) {
      j.a.awake = true;
      j.a.sleepTime = 0;
    }
    return j;
  }

  /** world-anchored pin or body–body pin at world point (px,py) */
  pin(a: Body | null, b: Body, px: number, py: number, motor = 0, maxTorque = 0): Joint {
    const j = new Joint('pin', a, b);
    if (a) [j.ax, j.ay] = a.toLocal(px, py);
    else { j.ax = px; j.ay = py; }
    [j.bx, j.by] = b.toLocal(px, py);
    j.collideConnected = false;
    if (maxTorque > 0) {
      j.motor = true;
      j.motorSpeed = motor;
      j.maxMotorTorque = maxTorque;
    }
    return this.addJoint(j);
  }

  /** distance-type joint between world points pa (on a / world) and pb (on b) */
  connect(kind: 'rod' | 'rope' | 'spring', a: Body | null, pax: number, pay: number, b: Body, pbx: number, pby: number, opts: { length?: number; k?: number; damping?: number } = {}): Joint {
    const j = new Joint(kind, a, b);
    if (a) [j.ax, j.ay] = a.toLocal(pax, pay);
    else { j.ax = pax; j.ay = pay; }
    [j.bx, j.by] = b.toLocal(pbx, pby);
    j.length = opts.length ?? Math.hypot(pbx - pax, pby - pay);
    if (opts.k !== undefined) j.k = opts.k;
    if (opts.damping !== undefined) j.damping = opts.damping;
    j.collideConnected = true;
    return this.addJoint(j);
  }

  removeJoint(j: Joint) {
    const i = this.joints.indexOf(j);
    if (i >= 0) this.joints.splice(i, 1);
    this.rebuildFilter();
    j.b.awake = true;
    j.b.sleepTime = 0;
    if (j.a) { j.a.awake = true; j.a.sleepTime = 0; }
  }

  removeBody(b: Body) {
    const i = this.bodies.indexOf(b);
    if (i < 0) return;
    this.bodies.splice(i, 1);
    const k = this.sap.indexOf(b);
    if (k >= 0) this.sap.splice(k, 1);
    for (const [key, c] of this.contacts) {
      if (c.a === b || c.b === b) {
        const o = c.a === b ? c.b : c.a;
        o.awake = true;
        o.sleepTime = 0;
        this.contacts.delete(key);
      }
    }
    const before = this.joints.length;
    this.joints = this.joints.filter((j) => j.a !== b && j.b !== b);
    if (this.joints.length !== before) this.rebuildFilter();
    this.onRemove?.(b);
  }

  clear() {
    this.bodies = [];
    this.joints = [];
    this.sap = [];
    this.contacts.clear();
    this.active = [];
    this.noCollide.clear();
    this.time = 0;
    this.stepCount = 0;
  }

  wakeAll() {
    for (const b of this.bodies) {
      if (!b.isStatic) {
        b.awake = true;
        b.sleepTime = 0;
      }
    }
  }

  private rebuildFilter() {
    this.noCollide.clear();
    for (const j of this.joints) {
      if (!j.collideConnected && j.a) this.noCollide.add(pairKey(j.a, j.b));
    }
  }

  /** topmost body under a world point (dynamic preferred) */
  bodyAt(x: number, y: number, tol = 0, includeStatic = true): Body | null {
    let stat: Body | null = null;
    for (let i = this.bodies.length - 1; i >= 0; i--) {
      const b = this.bodies[i];
      if (x < b.minX - tol - 0.1 || x > b.maxX + tol + 0.1 || y < b.minY - tol - 0.1 || y > b.maxY + tol + 0.1) continue;
      if (!b.containsPoint(x, y, tol)) continue;
      if (!b.isStatic) return b;
      if (!stat) stat = b;
    }
    return includeStatic ? stat : null;
  }

  jointNear(x: number, y: number, tol: number): Joint | null {
    let best: Joint | null = null, bd = tol;
    for (const j of this.joints) {
      if (j.kind === 'mouse') continue;
      const [x1, y1] = j.anchorA();
      const [x2, y2] = j.anchorB();
      const d = j.kind === 'pin' ? Math.hypot(x - x2, y - y2) : distToSegment(x, y, x1, y1, x2, y2);
      if (d < bd) {
        bd = d;
        best = j;
      }
    }
    return best;
  }

  /** radial blast: impulse per exposed area I0 (N·s/m²) with (1−d/R)² falloff */
  explode(x: number, y: number, radius: number, I0: number) {
    for (const b of this.bodies) {
      if (b.isStatic) continue;
      const dx = b.x - x, dy = b.y - y;
      const d = Math.hypot(dx, dy);
      if (d > radius + b.radius) continue;
      const f = Math.max(0, 1 - Math.max(0, d - b.radius * 0.5) / radius);
      const ux = d > 1e-6 ? dx / d : 0, uy = d > 1e-6 ? dy / d : 1;
      const exposed = 2 * b.radius * b.depth;
      const J = I0 * exposed * f * f;
      // apply at the face pointing at the blast (with slight offset → spin)
      const off = (Math.random() - 0.5) * b.radius * 0.6;
      const px = b.x - ux * b.radius * 0.5 - uy * off;
      const py = b.y - uy * b.radius * 0.5 + ux * off;
      b.applyImpulse(ux * J, uy * J, px, py);
    }
  }

  // ───────── energy & momentum
  kinetic() {
    let k = 0;
    for (const b of this.bodies) if (!b.isStatic) k += b.kinetic();
    return k;
  }
  potential() {
    let p = 0;
    for (const b of this.bodies) if (!b.isStatic) p -= b.mass * (this.gx * b.x + this.gy * b.y);
    for (const j of this.joints) {
      if (j.kind === 'spring') {
        const x = j.currentLength() - j.length;
        p += 0.5 * j.k * x * x;
      }
    }
    return p;
  }
  momentum(): [number, number] {
    let px = 0, py = 0;
    for (const b of this.bodies) if (!b.isStatic) { px += b.mass * b.vx; py += b.mass * b.vy; }
    return [px, py];
  }
  angularMomentum() {
    let L = 0;
    for (const b of this.bodies) if (!b.isStatic) L += b.I * b.w + b.mass * (b.x * b.vy - b.y * b.vx);
    return L;
  }

  // ───────── stepping
  step(H: number) {
    const sub = Math.max(1, Math.round(this.substeps));
    const iters = Math.max(1, Math.round(this.iterations));
    const h = H / sub;
    const contactHertz = Math.min(this.contactHertz, 0.125 / h);
    this.contactSoft = makeSoft(contactHertz, 10, h);
    this.staticSoft = makeSoft(2 * contactHertz, 10, h);
    this.jointSoft = makeSoft(2 * contactHertz, 2, h);
    this.stepCount++;

    this.collide(H);
    this.islands();
    this.prepareContacts();
    let events = 0;
    for (let s = 0; s < sub; s++) {
      this.integrateVelocities(h);
      // collisions are resolved before any constraint pass that could see a closing speculative gap
      // (solve and relax would otherwise treat it as a perfectly inelastic stop)
      events += this.restitutionPass(h);
      this.warmStart();
      for (let i = 0; i < iters; i++) {
        this.solveJoints(h, true);
        this.solveContacts(h, true);
      }
      this.integratePositions(h);
      events += this.restitutionPass(h);
      for (let i = 0; i < iters; i++) {
        this.solveJoints(h, false);
        this.solveContacts(h, false);
      }
    }
    this.stats.events = events;
    this.finalize(H);
    this.time += H;
  }

  private collide(H: number) {
    // AABBs are synced in finalize / creation. insertion sort on minX
    const a = this.sap;
    // fat (speculative, velocity-swept) AABBs
    for (const b of a) {
      const m = SPEC_BASE + (b.isStatic || !b.awake ? 0 : b.speedBound() * H);
      b.fminX = b.minX - m; b.fmaxX = b.maxX + m;
      b.fminY = b.minY - m; b.fmaxY = b.maxY + m;
    }
    for (let i = 1; i < a.length; i++) {
      const b = a[i];
      let j = i - 1;
      while (j >= 0 && a[j].fminX > b.fminX) {
        a[j + 1] = a[j];
        j--;
      }
      a[j + 1] = b;
    }
    const stamp = this.stepCount;
    const M = this.M;
    let points = 0;
    for (let i = 0; i < a.length; i++) {
      const A = a[i];
      const ax1 = A.fmaxX;
      for (let j = i + 1; j < a.length; j++) {
        const B = a[j];
        if (B.fminX > ax1) break;
        if (A.isStatic && B.isStatic) continue;
        if (B.fmaxY < A.fminY || A.fmaxY < B.fminY) continue;
        const asleepA = A.isStatic || !A.awake, asleepB = B.isStatic || !B.awake;
        if ((A.cat & B.mask) === 0 || (B.cat & A.mask) === 0) continue;
        const key = pairKey(A, B);
        if (this.noCollide.has(key)) continue;
        let c = this.contacts.get(key);
        if (asleepA && asleepB) {
          if (c) c.stamp = stamp;
          continue;
        }
        // canonical order
        let P = A, Q = B;
        if (P.shape === 'circle' && Q.shape === 'poly') { P = B; Q = A; }
        else if (P.shape === Q.shape && P.id > Q.id) { P = B; Q = A; }
        const spec = SPEC_BASE + (P.isStatic ? 0 : P.speedBound() * H) + (Q.isStatic ? 0 : Q.speedBound() * H);
        if (P.shape === 'poly') {
          if (Q.shape === 'poly') collidePolygons(P, Q, spec, M);
          else collidePolyCircle(P, Q, spec, M);
        } else collideCircles(P, Q, spec, M);
        if (M.count === 0) continue;
        if (!c) {
          c = new Contact(P, Q, key);
          this.contacts.set(key, c);
        } else if (c.a !== P) {
          c.a = P;
          c.b = Q;
          c.count = 0;
        }
        this.updateManifold(c, M);
        c.stamp = stamp;
      }
    }
    // gather + purge
    const act = this.active;
    act.length = 0;
    for (const [key, c] of this.contacts) {
      if (c.stamp !== stamp) {
        this.contacts.delete(key);
        continue;
      }
      points += c.count;
      act.push(c);
    }
    this.stats.contacts = act.length;
    this.stats.points = points;
  }

  private updateManifold(c: Contact, M: Manifold) {
    const oc = c.count;
    for (let k = 0; k < oc; k++) {
      this.oldId[k] = c.id[k];
      this.oldN[k] = c.nImp[k];
      this.oldT[k] = c.tImp[k];
    }
    c.nx = M.nx;
    c.ny = M.ny;
    c.count = M.count;
    for (let i = 0; i < M.count; i++) {
      c.px[i] = M.px[i];
      c.py[i] = M.py[i];
      c.sep[i] = M.sep[i];
      c.id[i] = M.id[i];
      let n = 0, t = 0;
      for (let k = 0; k < oc; k++) {
        if (this.oldId[k] === M.id[i]) {
          n = this.oldN[k];
          t = this.oldT[k];
          break;
        }
      }
      c.nImp[i] = n;
      c.tImp[i] = t;
    }
    const A = c.a, B = c.b;
    c.friction = Math.sqrt(A.friction * B.friction);
    c.restitution = Math.max(A.restitution, B.restitution);
    let roll = 0;
    if (A.shape === 'circle') roll = Math.max(roll, A.crr * A.radius);
    if (B.shape === 'circle') roll = Math.max(roll, B.crr * B.radius);
    c.rolling = roll;
  }

  private islands() {
    const bodies = this.bodies;
    const n = bodies.length;
    if (this.parent.length < n) this.parent = new Int32Array(n * 2);
    const par = this.parent;
    for (let i = 0; i < n; i++) {
      par[i] = i;
      bodies[i].island = i;
    }
    const find = (i: number) => {
      while (par[i] !== i) {
        par[i] = par[par[i]];
        i = par[i];
      }
      return i;
    };
    const unite = (a: Body, b: Body) => {
      if (a.isStatic || b.isStatic) return;
      const ra = find(a.island), rb = find(b.island);
      if (ra !== rb) par[ra] = rb;
    };
    for (const c of this.active) if (c.count > 0) unite(c.a, c.b);
    for (const j of this.joints) if (j.a) unite(j.a, j.b);
    // per-island: min sleep time, any asleep
    const minSleep = new Float64Array(n).fill(Infinity);
    for (let i = 0; i < n; i++) {
      const b = bodies[i];
      if (b.isStatic) continue;
      const r = find(i);
      const st = b.awake ? b.sleepTime : 1e9;
      if (st < minSleep[r]) minSleep[r] = st;
    }
    let awake = 0;
    const T = 0.6;
    for (let i = 0; i < n; i++) {
      const b = bodies[i];
      if (b.isStatic) continue;
      const r = find(i);
      if (this.allowSleep && minSleep[r] >= T) {
        if (b.awake) {
          b.awake = false;
          b.vx = b.vy = b.w = 0;
        }
      } else if (!b.awake) {
        b.awake = true;
        b.sleepTime = 0;
      }
      if (b.awake) awake++;
    }
    this.stats.awake = awake;
    // drop contacts where both are inactive from the active list
    const act = this.active;
    let w = 0;
    for (let i = 0; i < act.length; i++) {
      const c = act[i];
      const ia = c.a.isStatic || !c.a.awake, ib = c.b.isStatic || !c.b.awake;
      if (ia && ib) continue;
      act[w++] = c;
    }
    act.length = w;
  }

  private prepareContacts() {
    for (const c of this.active) {
      const A = c.a, B = c.b;
      const mA = A.awake ? A.invMass : 0, iA = A.awake ? A.invI : 0;
      const mB = B.awake ? B.invMass : 0, iB = B.awake ? B.invI : 0;
      const nx = c.nx, ny = c.ny, tx = ny, ty = -nx;
      for (let i = 0; i < c.count; i++) {
        const rAx = c.px[i] - A.x, rAy = c.py[i] - A.y;
        const rBx = c.px[i] - B.x, rBy = c.py[i] - B.y;
        c.rAx[i] = rAx; c.rAy[i] = rAy; c.rBx[i] = rBx; c.rBy[i] = rBy;
        c.lAx[i] = A.c * rAx + A.s * rAy;
        c.lAy[i] = -A.s * rAx + A.c * rAy;
        c.lBx[i] = B.c * rBx + B.s * rBy;
        c.lBy[i] = -B.s * rBx + B.c * rBy;
        const rnA = rAx * ny - rAy * nx, rnB = rBx * ny - rBy * nx;
        const kn = mA + mB + iA * rnA * rnA + iB * rnB * rnB;
        c.nMass[i] = kn > 0 ? 1 / kn : 0;
        const rtA = rAx * ty - rAy * tx, rtB = rBx * ty - rBy * tx;
        const kt = mA + mB + iA * rtA * rtA + iB * rtB * rtB;
        c.tMass[i] = kt > 0 ? 1 / kt : 0;
      }
      const kr = iA + iB;
      c.rollMass = kr > 0 ? 1 / kr : 0;
      // 2-point block solver matrix (Box2D v2 style), only when well conditioned
      c.block = false;
      if (c.count === 2) {
        const rn0A = c.rAx[0] * ny - c.rAy[0] * nx, rn0B = c.rBx[0] * ny - c.rBy[0] * nx;
        const rn1A = c.rAx[1] * ny - c.rAy[1] * nx, rn1B = c.rBx[1] * ny - c.rBy[1] * nx;
        const k11 = mA + mB + iA * rn0A * rn0A + iB * rn0B * rn0B;
        const k22 = mA + mB + iA * rn1A * rn1A + iB * rn1B * rn1B;
        const k12 = mA + mB + iA * rn0A * rn1A + iB * rn0B * rn1B;
        const det = k11 * k22 - k12 * k12;
        if (k11 * k11 < 1000 * det) {
          c.block = true;
          c.i11 = k22 / det;
          c.i22 = k11 / det;
          c.i12 = -k12 / det;
        }
      }
    }
  }

  private integrateVelocities(h: number) {
    const gx = this.gx, gy = this.gy;
    for (const b of this.bodies) {
      b.fx = 0; b.fy = 0; b.tq = 0;
    }
    // explicit Hooke springs  F = −k x − c ẋ
    for (const j of this.joints) {
      if (j.kind !== 'spring') continue;
      const A = j.a, B = j.b;
      if (!B.awake && (!A || !A.awake)) continue;
      const [pax, pay] = j.anchorA();
      const [pbx, pby] = j.anchorB();
      let dx = pbx - pax, dy = pby - pay;
      const L = Math.hypot(dx, dy);
      if (L < 1e-9) continue;
      dx /= L; dy /= L;
      let vax = 0, vay = 0;
      if (A) {
        vax = A.vx - A.w * (pay - A.y);
        vay = A.vy + A.w * (pax - A.x);
      }
      const vbx = B.vx - B.w * (pby - B.y), vby = B.vy + B.w * (pbx - B.x);
      const vrel = (vbx - vax) * dx + (vby - vay) * dy;
      const F = -j.k * (L - j.length) - j.damping * vrel;
      j.force = F;
      const fx = F * dx, fy = F * dy;
      B.fx += fx; B.fy += fy;
      B.tq += (pbx - B.x) * fy - (pby - B.y) * fx;
      if (A) {
        A.fx -= fx; A.fy -= fy;
        A.tq -= (pax - A.x) * fy - (pay - A.y) * fx;
      }
    }
    const rho = this.airDensity;
    const ld = 1 / (1 + h * this.linearDamping), ad = 1 / (1 + h * this.angularDamping);
    for (const b of this.bodies) {
      if (b.isStatic || !b.awake) continue;
      b.vx = (b.vx + h * (gx + b.fx * b.invMass)) * ld;
      b.vy = (b.vy + h * (gy + b.fy * b.invMass)) * ld;
      b.w = (b.w + h * b.tq * b.invI) * ad;
      if (rho > 0 && b.dragScale > 0) {
        const sp = Math.hypot(b.vx, b.vy);
        if (sp > 1e-6) {
          let A: number;
          if (b.shape === 'circle') A = Math.PI * b.radius * b.radius;
          else {
            const ux = -b.vy / sp, uy = b.vx / sp;
            let lo = Infinity, hi = -Infinity;
            for (let i = 0; i < b.n; i++) {
              const d = b.wv[2 * i] * ux + b.wv[2 * i + 1] * uy;
              if (d < lo) lo = d;
              if (d > hi) hi = d;
            }
            A = (hi - lo) * b.depth;
          }
          // implicit in |v|: v ← v / (1 + k|v|h/m)
          const kq = 0.5 * rho * b.cd * A * b.dragScale;
          const f = 1 / (1 + (kq * sp * h) * b.invMass);
          b.vx *= f;
          b.vy *= f;
          // rotational air drag (rough): τ ≈ −k_r ω|ω|
          const kr = 0.5 * rho * 0.5 * A * b.radius * b.radius * b.radius;
          b.w /= 1 + kr * Math.abs(b.w) * h * b.invI;
        }
      }
    }
  }

  private evTick = 1;
  /** Guendelman-style collision pass: process approaching contacts with restitution, sweeping until none approach. */
  private restitutionPass(h: number): number {
    const thr = this.restitutionThreshold;
    let events = 0;
    let prev = 0;
    for (let sweep = 0; sweep < 12; sweep++) {
      let any = false;
      const cur = ++this.evTick;
      for (const c of this.active) {
        const e = c.restitution;
        if (e <= 0.001) continue;
        const A = c.a, B = c.b;
        // after the first sweep only contacts touching a body that just received an impulse can change
        if (sweep > 0 && A.evStamp < prev && B.evStamp < prev) continue;
        const dynA = A.awake && !A.isStatic, dynB = B.awake && !B.isStatic;
        const mA = dynA ? A.invMass : 0, iA = dynA ? A.invI : 0;
        const mB = dynB ? B.invMass : 0, iB = dynB ? B.invI : 0;
        const nx = c.nx, ny = c.ny;
        let act0 = false, act1 = false;
        let vn0 = 0, vn1 = 0, s0 = 1, s1 = 1;
        let trigger = false;
        for (let i = 0; i < c.count; i++) {
          const rAx = c.rAx[i], rAy = c.rAy[i], rBx = c.rBx[i], rBy = c.rBy[i];
          const dvx = B.vx - B.w * rBy - A.vx + A.w * rAy;
          const dvy = B.vy + B.w * rBx - A.vy - A.w * rAx;
          const vn = dvx * nx + dvy * ny;
          if (vn >= 0) continue;
          const s = c.separation(i);
          if (i === 0) { vn0 = vn; s0 = s; } else { vn1 = vn; s1 = s; }
          if (vn < -thr && s + vn * h < 0) trigger = true;
        }
        if (!trigger) continue;
        // include every approaching point of the manifold that is (nearly) closing this sub-step, so a
        // face-on impact is resolved symmetrically instead of point by point
        act0 = vn0 < 0 && s0 + vn0 * h < LINEAR_SLOP;
        act1 = c.count > 1 && vn1 < 0 && s1 + vn1 * h < LINEAR_SLOP;
        if (!act0 && !act1) continue;
        // symplectic-Euler correction: reflect the half-step velocity, so a bounce under gravity
        // neither gains nor loses the O(g·v·h) shadow-energy offset
        const dgn = ((dynB ? this.gx : 0) - (dynA ? this.gx : 0)) * nx + ((dynB ? this.gy : 0) - (dynA ? this.gy : 0)) * ny;
        const corr = -dgn * h;
        let l0 = 0, l1 = 0;
        if (act0 && act1) {
          const rn0A = c.rAx[0] * ny - c.rAy[0] * nx, rn0B = c.rBx[0] * ny - c.rBy[0] * nx;
          const rn1A = c.rAx[1] * ny - c.rAy[1] * nx, rn1B = c.rBx[1] * ny - c.rBy[1] * nx;
          const k11 = mA + mB + iA * rn0A * rn0A + iB * rn0B * rn0B;
          const k22 = mA + mB + iA * rn1A * rn1A + iB * rn1B * rn1B;
          const k12 = mA + mB + iA * rn0A * rn1A + iB * rn0B * rn1B;
          const det = k11 * k22 - k12 * k12;
          const b0 = -(1 + e) * vn0 + corr, b1 = -(1 + e) * vn1 + corr;
          // 2×2 LCP by enumeration (Box2D block solver): Δv = K λ ≥ b, λ ≥ 0, complementary
          let ok = false;
          if (det > 1e-9 * k11 * k22) {
            l0 = (k22 * b0 - k12 * b1) / det;
            l1 = (k11 * b1 - k12 * b0) / det;
            ok = l0 >= 0 && l1 >= 0;
          }
          if (!ok) {
            l0 = b0 / k11; l1 = 0;
            ok = l0 >= 0 && k12 * l0 >= b1;
          }
          if (!ok) {
            l1 = b1 / k22; l0 = 0;
            ok = l1 >= 0 && k12 * l1 >= b0;
          }
          if (!ok) {
            if (vn0 <= vn1) { l0 = Math.max(0, b0 / k11); l1 = 0; } else { l1 = Math.max(0, b1 / k22); l0 = 0; }
          }
        } else if (act0) l0 = (-(1 + e) * vn0 + corr) * c.nMass[0];
        else l1 = (-(1 + e) * vn1 + corr) * c.nMass[1];
        const tx = ny, ty = -nx;
        for (let i = 0; i < c.count; i++) {
          const l = i === 0 ? l0 : l1;
          if (!(l > 0)) continue;
          const rAx = c.rAx[i], rAy = c.rAy[i], rBx = c.rBx[i], rBy = c.rBy[i];
          let Px = l * nx, Py = l * ny;
          // impact friction (Coulomb cone on the collision impulse)
          const dvx = B.vx - B.w * rBy - A.vx + A.w * rAy;
          const dvy = B.vy + B.w * rBx - A.vy - A.w * rAx;
          // velocity after normal impulse (approximately, tangential part unaffected to first order)
          const vt = dvx * tx + dvy * ty;
          let lt = -vt * c.tMass[i];
          const mf = c.friction * l;
          lt = lt < -mf ? -mf : lt > mf ? mf : lt;
          Px += lt * tx;
          Py += lt * ty;
          A.vx -= mA * Px; A.vy -= mA * Py; A.w -= iA * (rAx * Py - rAy * Px);
          B.vx += mB * Px; B.vy += mB * Py; B.w += iB * (rBx * Py - rBy * Px);
        }
        if (dynA) A.evStamp = cur;
        if (dynB) B.evStamp = cur;
        any = true;
        events++;
      }
      prev = cur;
      if (!any) break;
    }
    return events;
  }

  private warmStart() {
    for (const c of this.active) {
      const A = c.a, B = c.b;
      const mA = A.awake ? A.invMass : 0, iA = A.awake ? A.invI : 0;
      const mB = B.awake ? B.invMass : 0, iB = B.awake ? B.invI : 0;
      const nx = c.nx, ny = c.ny, tx = ny, ty = -nx;
      for (let i = 0; i < c.count; i++) {
        const Px = c.nImp[i] * nx + c.tImp[i] * tx;
        const Py = c.nImp[i] * ny + c.tImp[i] * ty;
        A.vx -= mA * Px; A.vy -= mA * Py; A.w -= iA * (c.rAx[i] * Py - c.rAy[i] * Px);
        B.vx += mB * Px; B.vy += mB * Py; B.w += iB * (c.rBx[i] * Py - c.rBy[i] * Px);
      }
      if (c.rolling > 0) {
        A.w -= iA * c.rollImp;
        B.w += iB * c.rollImp;
      }
    }
    for (const j of this.joints) {
      if (j.kind === 'spring') continue;
      const A = j.a, B = j.b;
      const mA = A && A.awake ? A.invMass : 0, iA = A && A.awake ? A.invI : 0;
      const mB = B.awake ? B.invMass : 0, iB = B.awake ? B.invI : 0;
      if (mA === 0 && mB === 0 && iA === 0 && iB === 0) continue;
      const [pax, pay] = j.anchorA();
      const [pbx, pby] = j.anchorB();
      const rAx = A ? pax - A.x : 0, rAy = A ? pay - A.y : 0;
      const rBx = pbx - B.x, rBy = pby - B.y;
      let Px = 0, Py = 0, T = 0;
      if (j.kind === 'pin' || j.kind === 'mouse') {
        Px = j.impX; Py = j.impY;
        T = j.motorImp;
      } else {
        let dx = pbx - pax, dy = pby - pay;
        const L = Math.hypot(dx, dy);
        if (L > 1e-9) { dx /= L; dy /= L; } else { dx = 0; dy = 1; }
        Px = j.imp * dx; Py = j.imp * dy;
      }
      if (A) {
        A.vx -= mA * Px; A.vy -= mA * Py; A.w -= iA * (rAx * Py - rAy * Px + T);
      }
      B.vx += mB * Px; B.vy += mB * Py; B.w += iB * (rBx * Py - rBy * Px + T);
    }
  }

  private solveContacts(h: number, useBias: boolean) {
    const invh = 1 / h;
    for (const c of this.active) {
      const A = c.a, B = c.b;
      const mA = A.awake ? A.invMass : 0, iA = A.awake ? A.invI : 0;
      const mB = B.awake ? B.invMass : 0, iB = B.awake ? B.invI : 0;
      const soft = A.isStatic || B.isStatic ? this.staticSoft : this.contactSoft;
      const nx = c.nx, ny = c.ny, tx = ny, ty = -nx;
      let vAx = A.vx, vAy = A.vy, wA = A.w, vBx = B.vx, vBy = B.vy, wB = B.w;
      let totalN = 0;
      let blockDone = false;
      if (c.block) {
        // both points in the same regime → solve them simultaneously (symmetric face impacts)
        const s0 = c.separation(0), s1 = c.separation(1);
        const spec0 = s0 > 0, spec1 = s1 > 0;
        if (spec0 === spec1) {
          let b0 = 0, b1 = 0, ms = 1, is = 0;
          if (spec0) { b0 = s0 * invh; b1 = s1 * invh; }
          else if (useBias) {
            b0 = Math.max(soft.biasRate * s0, -MAX_PUSHOUT);
            b1 = Math.max(soft.biasRate * s1, -MAX_PUSHOUT);
            ms = soft.massScale;
            is = soft.impulseScale;
          }
          const r0Ax = c.rAx[0], r0Ay = c.rAy[0], r0Bx = c.rBx[0], r0By = c.rBy[0];
          const r1Ax = c.rAx[1], r1Ay = c.rAy[1], r1Bx = c.rBx[1], r1By = c.rBy[1];
          const vn0 = (vBx - wB * r0By - vAx + wA * r0Ay) * nx + (vBy + wB * r0Bx - vAy - wA * r0Ax) * ny;
          const vn1 = (vBx - wB * r1By - vAx + wA * r1Ay) * nx + (vBy + wB * r1Bx - vAy - wA * r1Ax) * ny;
          const q0 = vn0 + b0, q1 = vn1 + b1;
          const x0 = -ms * (c.i11 * q0 + c.i12 * q1) - is * c.nImp[0];
          const x1 = -ms * (c.i12 * q0 + c.i22 * q1) - is * c.nImp[1];
          const n0 = c.nImp[0] + x0, n1 = c.nImp[1] + x1;
          if (n0 >= 0 && n1 >= 0) {
            c.nImp[0] = n0;
            c.nImp[1] = n1;
            totalN = n0 + n1;
            const P0x = x0 * nx, P0y = x0 * ny, P1x = x1 * nx, P1y = x1 * ny;
            vAx -= mA * (P0x + P1x); vAy -= mA * (P0y + P1y);
            wA -= iA * (r0Ax * P0y - r0Ay * P0x + r1Ax * P1y - r1Ay * P1x);
            vBx += mB * (P0x + P1x); vBy += mB * (P0y + P1y);
            wB += iB * (r0Bx * P0y - r0By * P0x + r1Bx * P1y - r1By * P1x);
            blockDone = true;
          }
        }
      }
      for (let i = 0; i < c.count && !blockDone; i++) {
        const rAx = c.rAx[i], rAy = c.rAy[i], rBx = c.rBx[i], rBy = c.rBy[i];
        const s = c.separation(i);
        let bias = 0, massScale = 1, impulseScale = 0;
        if (s > 0) bias = s * invh;
        else if (useBias) {
          bias = Math.max(soft.biasRate * s, -MAX_PUSHOUT);
          massScale = soft.massScale;
          impulseScale = soft.impulseScale;
        }
        const dvx = vBx - wB * rBy - vAx + wA * rAy;
        const dvy = vBy + wB * rBx - vAy - wA * rAx;
        const vn = dvx * nx + dvy * ny;
        let imp = -c.nMass[i] * massScale * (vn + bias) - impulseScale * c.nImp[i];
        const ni = Math.max(c.nImp[i] + imp, 0);
        imp = ni - c.nImp[i];
        c.nImp[i] = ni;
        totalN += ni;
        const Px = imp * nx, Py = imp * ny;
        vAx -= mA * Px; vAy -= mA * Py; wA -= iA * (rAx * Py - rAy * Px);
        vBx += mB * Px; vBy += mB * Py; wB += iB * (rBx * Py - rBy * Px);
      }
      const mu = c.friction;
      for (let i = 0; i < c.count; i++) {
        const rAx = c.rAx[i], rAy = c.rAy[i], rBx = c.rBx[i], rBy = c.rBy[i];
        const dvx = vBx - wB * rBy - vAx + wA * rAy;
        const dvy = vBy + wB * rBx - vAy - wA * rAx;
        const vt = dvx * tx + dvy * ty;
        let imp = -c.tMass[i] * vt;
        const mf = mu * c.nImp[i];
        const ti = Math.max(-mf, Math.min(c.tImp[i] + imp, mf));
        imp = ti - c.tImp[i];
        c.tImp[i] = ti;
        const Px = imp * tx, Py = imp * ty;
        vAx -= mA * Px; vAy -= mA * Py; wA -= iA * (rAx * Py - rAy * Px);
        vBx += mB * Px; vBy += mB * Py; wB += iB * (rBx * Py - rBy * Px);
      }
      if (c.rolling > 0) {
        let imp = -c.rollMass * (wB - wA);
        const mx = c.rolling * totalN;
        const ri = Math.max(-mx, Math.min(c.rollImp + imp, mx));
        imp = ri - c.rollImp;
        c.rollImp = ri;
        wA -= iA * imp;
        wB += iB * imp;
      }
      if (A.awake && !A.isStatic) { A.vx = vAx; A.vy = vAy; A.w = wA; }
      if (B.awake && !B.isStatic) { B.vx = vBx; B.vy = vBy; B.w = wB; }
    }
  }

  private solveJoints(h: number, useBias: boolean) {
    const invh = 1 / h;
    const soft = this.jointSoft;
    for (const j of this.joints) {
      if (j.kind === 'spring') continue;
      const A = j.a, B = j.b;
      const dynA = !!A && A.awake && !A.isStatic;
      const mA = dynA ? A!.invMass : 0, iA = dynA ? A!.invI : 0;
      const mB = B.awake && !B.isStatic ? B.invMass : 0, iB = B.awake && !B.isStatic ? B.invI : 0;
      if (mA + mB + iA + iB === 0) continue;
      let pax: number, pay: number, rAx = 0, rAy = 0;
      if (A) {
        rAx = A.c * j.ax - A.s * j.ay;
        rAy = A.s * j.ax + A.c * j.ay;
        pax = A.x + rAx; pay = A.y + rAy;
      } else { pax = j.ax; pay = j.ay; }
      const rBx = B.c * j.bx - B.s * j.by, rBy = B.s * j.bx + B.c * j.by;
      const pbx = B.x + rBx, pby = B.y + rBy;
      const vAx = A ? A.vx : 0, vAy = A ? A.vy : 0, wA = A ? A.w : 0;
      let dPx = 0, dPy = 0;

      if (j.kind === 'mouse') {
        const ms = makeSoft(j.hertz, j.zeta, h);
        const Cx = pbx - j.tx, Cy = pby - j.ty;
        const cdx = B.vx - B.w * rBy, cdy = B.vy + B.w * rBx;
        const k11 = mB + iB * rBy * rBy, k12 = -iB * rBx * rBy, k22 = mB + iB * rBx * rBx;
        const det = k11 * k22 - k12 * k12;
        if (det <= 0) continue;
        const bx = cdx + ms.biasRate * Cx, by = cdy + ms.biasRate * Cy;
        const sx = (k22 * bx - k12 * by) / det, sy = (k11 * by - k12 * bx) / det;
        let ix = -ms.massScale * sx - ms.impulseScale * j.impX;
        let iy = -ms.massScale * sy - ms.impulseScale * j.impY;
        let nx = j.impX + ix, ny = j.impY + iy;
        const mx = j.maxForce * h;
        const l = Math.hypot(nx, ny);
        if (l > mx) { nx *= mx / l; ny *= mx / l; }
        ix = nx - j.impX; iy = ny - j.impY;
        j.impX = nx; j.impY = ny;
        B.vx += mB * ix; B.vy += mB * iy; B.w += iB * (rBx * iy - rBy * ix);
        B.w *= 1 / (1 + h * 2);
        continue;
      }

      if (j.kind === 'pin') {
        if (j.motor) {
          const km = iA + iB;
          if (km > 0) {
            const cd = B.w - wA - j.motorSpeed;
            let imp = -cd / km;
            const mx = j.maxMotorTorque * h;
            const ni = Math.max(-mx, Math.min(j.motorImp + imp, mx));
            imp = ni - j.motorImp;
            j.motorImp = ni;
            if (A && dynA) A.w -= iA * imp;
            B.w += iB * imp;
          }
        }
        const wAc = A ? A.w : 0;
        const cdx = B.vx - B.w * rBy - vAx + wAc * rAy;
        const cdy = B.vy + B.w * rBx - vAy - wAc * rAx;
        let bx = 0, by = 0, massScale = 1, impulseScale = 0;
        if (useBias) {
          bx = soft.biasRate * (pbx - pax);
          by = soft.biasRate * (pby - pay);
          massScale = soft.massScale;
          impulseScale = soft.impulseScale;
        }
        const k11 = mA + mB + iA * rAy * rAy + iB * rBy * rBy;
        const k12 = -iA * rAx * rAy - iB * rBx * rBy;
        const k22 = mA + mB + iA * rAx * rAx + iB * rBx * rBx;
        const det = k11 * k22 - k12 * k12;
        if (det <= 1e-15) continue;
        const qx = cdx + bx, qy = cdy + by;
        const sx = (k22 * qx - k12 * qy) / det, sy = (k11 * qy - k12 * qx) / det;
        const ix = -massScale * sx - impulseScale * j.impX;
        const iy = -massScale * sy - impulseScale * j.impY;
        j.impX += ix; j.impY += iy;
        dPx = ix; dPy = iy;
      } else {
        // rod / rope (distance)
        let ux = pbx - pax, uy = pby - pay;
        const L = Math.hypot(ux, uy);
        if (L > 1e-9) { ux /= L; uy /= L; } else { ux = 0; uy = 1; }
        const C = L - j.length;
        const crA = rAx * uy - rAy * ux, crB = rBx * uy - rBy * ux;
        const k = mA + mB + iA * crA * crA + iB * crB * crB;
        if (k <= 0) continue;
        const mass = 1 / k;
        const cdot = (B.vx - B.w * rBy - vAx + wA * rAy) * ux + (B.vy + B.w * rBx - vAy - wA * rAx) * uy;
        let bias = 0, massScale = 1, impulseScale = 0;
        if (j.kind === 'rope' && C < 0) bias = C * invh;
        else if (useBias) {
          bias = soft.biasRate * C;
          massScale = soft.massScale;
          impulseScale = soft.impulseScale;
        }
        let imp = -massScale * mass * (cdot + bias) - impulseScale * j.imp;
        let ni = j.imp + imp;
        if (j.kind === 'rope') ni = Math.min(ni, 0);
        imp = ni - j.imp;
        j.imp = ni;
        j.force = -ni / h;
        dPx = imp * ux; dPy = imp * uy;
      }
      if (A && dynA) {
        A.vx -= mA * dPx; A.vy -= mA * dPy; A.w -= iA * (rAx * dPy - rAy * dPx);
      }
      B.vx += mB * dPx; B.vy += mB * dPy; B.w += iB * (rBx * dPy - rBy * dPx);
    }
  }

  private integratePositions(h: number) {
    for (const b of this.bodies) {
      if (b.isStatic || !b.awake) continue;
      const v2 = b.vx * b.vx + b.vy * b.vy;
      if (v2 > MAX_V * MAX_V) {
        const f = MAX_V / Math.sqrt(v2);
        b.vx *= f;
        b.vy *= f;
      }
      if (b.w > MAX_W) b.w = MAX_W;
      else if (b.w < -MAX_W) b.w = -MAX_W;
      b.x += h * b.vx;
      b.y += h * b.vy;
      b.a += h * b.w;
      b.c = Math.cos(b.a);
      b.s = Math.sin(b.a);
    }
  }

  private finalize(H: number) {
    const linTol = 0.05, angTol = 0.05;
    const dead: Body[] = [];
    for (const b of this.bodies) {
      if (b.isStatic) continue;
      if (!Number.isFinite(b.x + b.y + b.a + b.vx + b.vy + b.w)) {
        // NaN guard: restore last good pose, kill velocity
        b.x = b.px; b.y = b.py; b.setAngle(b.pa);
        b.vx = b.vy = b.w = 0;
      }
      if (b.awake) {
        if (b.vx * b.vx + b.vy * b.vy > linTol * linTol || b.w * b.w > angTol * angTol) b.sleepTime = 0;
        else b.sleepTime += H;
        b.sync();
      }
      b.px = b.x; b.py = b.y; b.pa = b.a;
      if (b.y < this.killY) dead.push(b);
    }
    for (const j of this.joints) if (j.kind === 'mouse') { j.b.sleepTime = 0; j.b.awake = true; }
    for (const b of dead) this.removeBody(b);
  }
}

function pairKey(a: Body, b: Body) {
  return a.id < b.id ? a.id * 1048576 + b.id : b.id * 1048576 + a.id;
}
