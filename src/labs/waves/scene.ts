/**
 * Waves & Optics — scene model (DOM-free and import-free so it can be run
 * headless by Node's type stripping, see the .check script in the report).
 *
 * World units: centimetres and seconds (a ripple tank). The visible domain is
 * WORLD_W cm wide; its height follows the viewport aspect. The FDTD grid adds
 * a PML layer of P cells on every side, outside the visible domain.
 */

export const WORLD_W = 64;
export const TAU = Math.PI * 2;

// ───────────────────────────────────────────────────────────── grid
export interface Grid {
  /** quality = visible cells across */
  q: number;
  nvx: number;
  nvy: number;
  /** PML thickness in cells */
  P: number;
  nx: number;
  ny: number;
  /** cell size, cm */
  dx: number;
  /** visible width / height in cm */
  W: number;
  H: number;
}

export function makeGrid(q: number, aspect: number): Grid {
  const a = Math.min(1.6, Math.max(0.3, Number.isFinite(aspect) ? aspect : 0.6));
  const nvx = q;
  const nvy = Math.max(32, Math.round((q * a) / 2) * 2);
  const P = Math.max(20, Math.round(q * 0.06));
  const dx = WORLD_W / q;
  return { q, nvx, nvy, P, nx: nvx + 2 * P, ny: nvy + 2 * P, dx, W: WORLD_W, H: nvy * dx };
}

/** world → continuous cell index (cell centre i ↔ integer i) */
export const toGx = (g: Grid, x: number) => x / g.dx + g.nx / 2 - 0.5;
export const toGy = (g: Grid, y: number) => y / g.dx + g.ny / 2 - 0.5;
export const fromGx = (g: Grid, i: number) => (i + 0.5 - g.nx / 2) * g.dx;
export const fromGy = (g: Grid, j: number) => (j + 0.5 - g.ny / 2) * g.dx;

/** Courant number used for the leapfrog step (2-D stability limit is 1/√2 ≈ 0.707) */
export const COURANT = 0.6;
export const stepFor = (g: Grid, c0: number) => (COURANT * g.dx) / c0;

/** PML damping profile: ζ(depth) = ζmax (depth/P)³, ζmax chosen for a nominal R = 1e-8 at normal incidence */
export const PML_POW = 3;
export function pmlZetaMax(g: Grid, c0: number) {
  return (((PML_POW + 1) * c0) / (2 * g.P * g.dx)) * Math.log(1e8);
}

// ───────────────────────────────────────────────────────────── shapes (SDF)
export type MatKind = 'wall' | 'glass' | 'erase';
type V2 = [number, number];
export interface Geom {
  sdf: (x: number, y: number) => number;
  bb: [number, number, number, number];
}
export interface Shape extends Geom {
  kind: MatKind;
  /** refractive index for glass (ignored when live) */
  n: number;
  /** follows the live "glass index" parameter */
  live: boolean;
  tag?: string;
}

export function shape(kind: MatKind, g: Geom, n = 1.5, live = false, tag?: string): Shape {
  return { kind, n, live, tag, sdf: g.sdf, bb: g.bb };
}

export function gBox(cx: number, cy: number, w: number, h: number, ang = 0): Geom {
  const c = Math.cos(ang), s = Math.sin(ang);
  const hw = w / 2, hh = h / 2;
  const ex = Math.abs(c) * hw + Math.abs(s) * hh, ey = Math.abs(s) * hw + Math.abs(c) * hh;
  return {
    bb: [cx - ex, cy - ey, cx + ex, cy + ey],
    sdf: (x, y) => {
      const dx = x - cx, dy = y - cy;
      const lx = Math.abs(c * dx + s * dy) - hw, ly = Math.abs(-s * dx + c * dy) - hh;
      const ox = Math.max(lx, 0), oy = Math.max(ly, 0);
      return Math.hypot(ox, oy) + Math.min(Math.max(lx, ly), 0);
    },
  };
}

/** axis-aligned rectangle by corners (handy for walls reaching off-grid) */
export function gRect(x0: number, y0: number, x1: number, y1: number): Geom {
  return gBox((x0 + x1) / 2, (y0 + y1) / 2, Math.abs(x1 - x0), Math.abs(y1 - y0));
}

export function gCircle(cx: number, cy: number, r: number): Geom {
  return { bb: [cx - r, cy - r, cx + r, cy + r], sdf: (x, y) => Math.hypot(x - cx, y - cy) - r };
}

export function gCapsule(x0: number, y0: number, x1: number, y1: number, r: number): Geom {
  const vx = x1 - x0, vy = y1 - y0;
  const l2 = vx * vx + vy * vy || 1e-12;
  return {
    bb: [Math.min(x0, x1) - r, Math.min(y0, y1) - r, Math.max(x0, x1) + r, Math.max(y0, y1) + r],
    sdf: (x, y) => {
      const t = Math.max(0, Math.min(1, ((x - x0) * vx + (y - y0) * vy) / l2));
      return Math.hypot(x - x0 - vx * t, y - y0 - vy * t) - r;
    },
  };
}

export function gPolyline(pts: V2[], r: number): Geom {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of pts) {
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
  }
  return {
    bb: [x0 - r, y0 - r, x1 + r, y1 + r],
    sdf: (x, y) => {
      let best = Infinity;
      for (let k = 0; k < pts.length - 1; k++) {
        const [ax, ay] = pts[k], [bx, by] = pts[k + 1];
        const vx = bx - ax, vy = by - ay;
        const t = Math.max(0, Math.min(1, ((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy || 1e-12)));
        const d = Math.hypot(x - ax - vx * t, y - ay - vy * t);
        if (d < best) best = d;
      }
      return best - r;
    },
  };
}

/** general simple polygon (Inigo Quilez' exact polygon SDF) */
export function gPoly(pts: V2[]): Geom {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of pts) {
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
  }
  const N = pts.length;
  return {
    bb: [x0, y0, x1, y1],
    sdf: (px, py) => {
      let d = (px - pts[0][0]) ** 2 + (py - pts[0][1]) ** 2;
      let s = 1;
      for (let i = 0, j = N - 1; i < N; j = i, i++) {
        const ex = pts[j][0] - pts[i][0], ey = pts[j][1] - pts[i][1];
        const wx = px - pts[i][0], wy = py - pts[i][1];
        const t = Math.max(0, Math.min(1, (wx * ex + wy * ey) / (ex * ex + ey * ey || 1e-12)));
        const bx = wx - ex * t, by = wy - ey * t;
        d = Math.min(d, bx * bx + by * by);
        const c1 = py >= pts[i][1], c2 = py < pts[j][1], c3 = ex * wy > ey * wx;
        if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) s = -s;
      }
      return s * Math.sqrt(d);
    },
  };
}

/**
 * Symmetric biconvex lens: chord (aperture) D, surface radius R, centred at (cx,cy);
 * `ang` is the direction of the optical axis.
 */
export function gLens(cx: number, cy: number, D: number, R: number, ang = 0): Geom {
  const Rr = Math.max(R, D / 2 + 1e-6);
  const sag = Rr - Math.sqrt(Rr * Rr - (D * D) / 4);
  const off = Rr - sag; // centre of each sphere from the lens centre
  const c = Math.cos(ang), s = Math.sin(ang);
  const e = Math.max(D / 2, sag);
  return {
    bb: [cx - e - 0.1, cy - e - 0.1, cx + e + 0.1, cy + e + 0.1],
    sdf: (x, y) => {
      const dx = x - cx, dy = y - cy;
      const u = c * dx + s * dy, v = -s * dx + c * dy; // u along axis
      const d1 = Math.hypot(u - off, v) - Rr;
      const d2 = Math.hypot(u + off, v) - Rr;
      return Math.max(d1, d2);
    },
  };
}
export const lensThickness = (D: number, R: number) => 2 * (R - Math.sqrt(Math.max(0, R * R - (D * D) / 4)));
/** thick-lens (lensmaker) effective focal length and back focal distance */
export function lensFocal(D: number, R: number, n: number) {
  const t = lensThickness(D, R);
  const P = (n - 1) * (2 / R - ((n - 1) * t) / (n * R * R));
  const f = 1 / P;
  const bfd = f * (1 - ((n - 1) * t) / (n * R));
  return { f, bfd, t };
}

export function equilateral(cx: number, cy: number, side: number, ang = Math.PI / 2): V2[] {
  const r = side / Math.sqrt(3);
  return [0, 1, 2].map((k) => [cx + r * Math.cos(ang + (k * TAU) / 3), cy + r * Math.sin(ang + (k * TAU) / 3)] as V2);
}

/**
 * Aberration-free (Fermat) plano-convex lens: flat face at x = xf facing a plane wave
 * from the left, aspheric (hyperbolic) exit face that sends every ray to (focusX, 0)
 * for index n. Edge thickness `edge`. Returns the polygon and the vertex data.
 */
export function asphericLens(xf: number, a: number, focusX: number, n: number, edge = 0.5) {
  const surf = (t: number, r: number) => {
    const opl = n * t + (focusX - xf - t);
    let lo = xf - 10, hi = xf + t;
    for (let it = 0; it < 60; it++) {
      const s = (lo + hi) / 2;
      const g = n * (s - xf) + Math.hypot(focusX - s, r) - opl;
      if (g > 0) hi = s; else lo = s;
    }
    return (lo + hi) / 2;
  };
  let tl = edge, th = 20;
  for (let it = 0; it < 60; it++) {
    const t = (tl + th) / 2;
    if (surf(t, a) - xf > edge) th = t; else tl = t;
  }
  const t = (tl + th) / 2;
  const pts: V2[] = [[xf, -a]];
  const N = 240;
  for (let k = 0; k <= N; k++) {
    const r = -a + (2 * a * k) / N;
    pts.push([surf(t, Math.abs(r)), r]);
  }
  pts.push([xf, a]);
  const vx = xf + t;
  // vertex radius of curvature of the exit face: paraxial f = R0/(n−1) measured from the vertex
  const R0 = (n - 1) * (focusX - vx);
  // exit-surface samples (input ray height → exit x) for the diffraction theory
  const rs: number[] = [], ss: number[] = [];
  const M = 160;
  for (let k = 0; k < M; k++) {
    const r = -a + ((k + 0.5) / M) * 2 * a;
    rs.push(r);
    ss.push(surf(t, Math.abs(r)));
  }
  return { pts: pts.reverse(), vx, t, R0, rs, ss };
}

// ───────────────────────────────────────────────────────────── material field
export interface MatField {
  n: Float32Array;
  wall: Float32Array;
}
export function makeMat(g: Grid): MatField {
  const N = g.nx * g.ny;
  const m = { n: new Float32Array(N), wall: new Float32Array(N) };
  m.n.fill(1);
  return m;
}

/** rasterise one shape with SDF anti-aliasing; returns the dirty row range or null */
export function rasterShape(g: Grid, m: MatField, s: Shape, nLive: number): [number, number] | null {
  const pad = g.dx * 1.5;
  const i0 = Math.max(0, Math.floor(toGx(g, s.bb[0] - pad)));
  const i1 = Math.min(g.nx - 1, Math.ceil(toGx(g, s.bb[2] + pad)));
  const j0 = Math.max(0, Math.floor(toGy(g, s.bb[1] - pad)));
  const j1 = Math.min(g.ny - 1, Math.ceil(toGy(g, s.bb[3] + pad)));
  if (i1 < i0 || j1 < j0) return null;
  const nn = s.live ? nLive : s.n;
  const inv = 1 / g.dx;
  for (let j = j0; j <= j1; j++) {
    const y = fromGy(g, j);
    const row = j * g.nx;
    for (let i = i0; i <= i1; i++) {
      const d = s.sdf(fromGx(g, i), y);
      const cov = 0.5 - d * inv;
      if (cov <= 0) continue;
      const cv = cov >= 1 ? 1 : cov;
      const k = row + i;
      if (s.kind === 'wall') {
        if (cv > m.wall[k]) m.wall[k] = cv;
      } else if (s.kind === 'glass') {
        m.n[k] += (nn - m.n[k]) * cv;
        m.wall[k] *= 1 - cv;
      } else {
        m.n[k] += (1 - m.n[k]) * cv;
        m.wall[k] *= 1 - cv;
      }
    }
  }
  return [j0, j1];
}

export function rasterAll(g: Grid, m: MatField, shapes: Shape[], nLive: number) {
  m.n.fill(1);
  m.wall.fill(0);
  for (const s of shapes) rasterShape(g, m, s, nLive);
}

// ───────────────────────────────────────────────────────────── sources
export interface PointSrc {
  x: number;
  y: number;
  /** relative amplitude (× global amplitude); amplitude of u at one wavelength */
  amp: number;
  /** base phase, rad */
  ph: number;
  /** multiplier of the global phase-difference parameter Δφ */
  dmul: number;
  /** phased-array element: y offset from the array centre (cm), else NaN */
  arrY: number;
  /** moves along +x at Mach × c (Doppler preset) */
  mach: boolean;
  /** switch-on time (smooth ramp) */
  t0: number;
}
export interface LineSrc {
  x0: number; y0: number; x1: number; y1: number;
  amp: number;
  ph: number;
  /** 0 = flat profile, else Gaussian apodisation width as a fraction of the length */
  apod: number;
  /** one-way emission along (fx,fy) using a λ/4-spaced quadrature pair */
  dir: boolean;
  fx: number;
  fy: number;
  t0: number;
}

export const point = (x: number, y: number, o: Partial<PointSrc> = {}): PointSrc => ({
  x, y, amp: 1, ph: 0, dmul: 0, arrY: NaN, mach: false, t0: 0, ...o,
});

/** plane-wave / beam source centred at (cx,cy) emitting along angle `ang`, segment length `len` */
export function beam(cx: number, cy: number, ang: number, len: number, apod = 0, amp = 1): LineSrc {
  const fx = Math.cos(ang), fy = Math.sin(ang);
  const sx = -fy, sy = fx;
  return {
    x0: cx - (sx * len) / 2, y0: cy - (sy * len) / 2, x1: cx + (sx * len) / 2, y1: cy + (sy * len) / 2,
    amp, ph: 0, apod, dir: true, fx, fy, t0: 0,
  };
}

/** source envelope ramp (avoids a broadband switch-on transient) */
export const RAMP = 0.25;
export function ramp(t: number, t0: number) {
  const x = Math.max(0, Math.min(1, (t - t0) / RAMP));
  return x * x * (3 - 2 * x);
}

/** spatial Gaussian width of sources in cells */
export const SIG_POINT = 1.3;
export const SIG_MOVING = 1.6;
export const SIG_LINE = 1.0;

export interface SrcEnv {
  t: number;
  /** accumulated phase ∫ω dt */
  theta: number;
  omega: number;
  c0: number;
  h: number;
  amp: number;
  dphi: number;
  /** steering angle, rad */
  steer: number;
}

/**
 * Pack sources into the GPU/CPU uniform layout (grid units):
 *   points: [gx, gy, K, 1/(2σ²)] — forcing h²F = K·exp(−r²/2σ²)
 *   lines : [gx0, gy0, gx1, gy1], [K, 1/(2σ²), apod, 0]
 * K is calibrated so that a point source has |u| = amp one wavelength away
 * (2-D Green's function, h²F = 2C²A sin/σc²) and a line source launches a plane
 * wave of amplitude amp (1-D: F = 2cωA).
 */
export function packSources(g: Grid, env: SrcEnv, points: PointSrc[], lines: LineSrc[], outP: Float32Array, outL: Float32Array, maxP: number, maxL: number): [number, number] {
  const C = (env.c0 * env.h) / g.dx;
  const k0 = env.omega / env.c0;
  let np = 0;
  for (const s of points) {
    if (np >= maxP) break;
    let ph = s.ph + s.dmul * env.dphi;
    if (Number.isFinite(s.arrY)) ph = -k0 * s.arrY * Math.sin(env.steer);
    const sig = s.mach ? SIG_MOVING : SIG_POINT;
    const A = env.amp * s.amp * ramp(env.t, s.t0);
    const K = ((2 * C * C) / (sig * sig)) * A * Math.sin(env.theta + ph);
    outP[np * 4] = toGx(g, s.x);
    outP[np * 4 + 1] = toGy(g, s.y);
    outP[np * 4 + 2] = K;
    outP[np * 4 + 3] = 1 / (2 * sig * sig);
    np++;
  }
  let nl = 0;
  const lam = TAU / k0;
  for (const s of lines) {
    const A = env.amp * s.amp * ramp(env.t, s.t0);
    const base = (2 * C * (env.h * env.omega)) / (SIG_LINE * Math.sqrt(TAU));
    const parts: [number, number, number][] = s.dir
      ? [[-lam / 8, Math.PI / 4, 0.5], [lam / 8, -Math.PI / 4, 0.5]]
      : [[0, 0, 1]];
    for (const [off, dph, w] of parts) {
      if (nl >= maxL) break;
      const ox = s.dir ? s.fx * off : 0, oy = s.dir ? s.fy * off : 0;
      const o = nl * 8;
      outL[o] = toGx(g, s.x0 + ox);
      outL[o + 1] = toGy(g, s.y0 + oy);
      outL[o + 2] = toGx(g, s.x1 + ox);
      outL[o + 3] = toGy(g, s.y1 + oy);
      outL[o + 4] = base * A * w * Math.cos(env.theta + s.ph + dph);
      outL[o + 5] = 1 / (2 * SIG_LINE * SIG_LINE);
      outL[o + 6] = s.apod;
      outL[o + 7] = 0;
      nl++;
    }
  }
  return [np, nl];
}

// ───────────────────────────────────────────────────────────── presets
export type Info =
  | { type: 'none' }
  | { type: 'slits'; bx: number; centres: number[]; a: number; d: number; tw: number }
  | { type: 'lens'; xf: number; vx: number; cy: number; D: number; R0: number; nd: number; fx: number; rs: number[]; ss: number[] }
  | { type: 'snell'; hx: number; hy: number; dist: number }
  | { type: 'prism'; pts: V2[]; bx: number; by: number; ang: number }
  | { type: 'doppler'; y: number }
  | { type: 'cavity'; x0: number; y0: number; x1: number; y1: number; m: number; k: number }
  | { type: 'array'; x: number; y: number; d: number; N: number }
  | { type: 'twosrc'; d: number };

export interface Scene {
  shapes: Shape[];
  points: PointSrc[];
  lines: LineSrc[];
  probe: V2 | null;
  screen: [number, number, number, number] | null;
  info: Info;
}

export interface PresetCtx {
  W: number;
  H: number;
  lambda: number;
  n: number;
  steer: number;
}

export interface PresetSpec {
  id: string;
  label: string;
  description: string;
  params: Record<string, number | string | boolean>;
  /** sim seconds to fast-forward at load so the scene opens fully developed */
  preroll: number;
  build(ctx: PresetCtx): Scene;
}

const BIG = 400;
const empty = (): Scene => ({ shapes: [], points: [], lines: [], probe: null, screen: null, info: { type: 'none' } });

/** vertical barrier at x=bx (thickness tw) with openings of width a centred at `centres` */
export function barrier(bx: number, tw: number, centres: number[], a: number): Shape[] {
  const out: Shape[] = [];
  const cs = [...centres].sort((p, q) => p - q);
  let y = -BIG;
  for (const c of cs) {
    const top = c - a / 2;
    if (top > y) out.push(shape('wall', gRect(bx - tw / 2, y, bx + tw / 2, top)));
    y = c + a / 2;
  }
  out.push(shape('wall', gRect(bx - tw / 2, y, bx + tw / 2, BIG)));
  return out;
}

/** S-curve / bent fibre centre line used by the Snell preset */
function fibrePath(H: number): V2[] {
  const pts: V2[] = [[10, BIG], [10, 3]];
  const R = 9, cx = 19, cy = 3;
  for (let k = 1; k <= 24; k++) {
    const a = Math.PI + (k / 24) * (Math.PI / 2);
    pts.push([cx + R * Math.cos(a), cy + R * Math.sin(a)]);
  }
  pts.push([BIG, cy - R]);
  void H;
  return pts;
}

export function snellBeam(info: { hx: number; hy: number; dist: number }, theta: number): LineSrc {
  // beam travels down-right towards the horizontal interface; θ measured from the normal (−y)
  const ang = -Math.PI / 2 + theta;
  const cx = info.hx - Math.cos(ang) * info.dist, cy = info.hy - Math.sin(ang) * info.dist;
  return beam(cx, cy, ang, 12, 0.22, 1);
}

export function prismBeam(info: { bx: number; by: number; ang: number }): LineSrc {
  return beam(info.bx, info.by, info.ang, 11, 0.22, 1);
}

export const PRESETS: PresetSpec[] = [
  {
    id: 'young',
    label: "Young's double slit",
    description: 'A plane wave meets two narrow slits. The two diffracted cylindrical waves interfere into a fan of bright and dark fringes; the screen shows I(y) against the Huygens–Fresnel theory and Δy = λL/d.',
    params: { c: 32, f: 16, amp: 1, gamma: 0, dphi: 0, n: 1.5, display: 'hybrid', gain: 2.2, tau: 0.35 },
    preroll: 2.4,
    build(ctx) {
      const s = empty();
      const bx = -14, d = 8, a = 1.5, tw = 0.6;
      s.shapes.push(...barrier(bx, tw, [-d / 2, d / 2], a));
      s.lines.push(beam(-27, 0, 0, 2 * BIG, 0, 1));
      const sh = Math.min(16, ctx.H / 2 - 2.5);
      s.screen = [16, -sh, 16, sh];
      s.probe = [7, 0];
      s.info = { type: 'slits', bx, centres: [-d / 2, d / 2], a, d, tw };
      return s;
    },
  },
  {
    id: 'single',
    label: 'Single-slit diffraction',
    description: 'One slit of width a = 3λ. The central lobe spreads with its first minima at sin θ = λ/a; compare the measured screen profile with the Fresnel–Kirchhoff integral.',
    params: { c: 32, f: 16, amp: 1, gamma: 0, dphi: 0, n: 1.5, display: 'hybrid', gain: 1.6, tau: 0.35 },
    preroll: 2.4,
    build(ctx) {
      const s = empty();
      const bx = -18, a = 6, tw = 0.6;
      s.shapes.push(...barrier(bx, tw, [0], a));
      s.lines.push(beam(-29, 0, 0, 2 * BIG, 0, 1));
      const sh = Math.min(17, ctx.H / 2 - 2.5);
      s.screen = [18, -sh, 18, sh];
      s.probe = [8, 0];
      s.info = { type: 'slits', bx, centres: [0], a, d: 0, tw };
      return s;
    },
  },
  {
    id: 'grating',
    label: 'Diffraction grating',
    description: 'Six slits with period d = 3.5 cm split the plane wave into discrete orders at d sin θ = mλ. Change the frequency and watch the first-order beams swing like colours in a spectrometer.',
    params: { c: 32, f: 16, amp: 1, gamma: 0, dphi: 0, n: 1.5, display: 'intensity', gain: 2.2, tau: 0.35 },
    preroll: 2.6,
    build(ctx) {
      const s = empty();
      const bx = -20, d = 3.5, a = 1.5, tw = 0.6, N = 6;
      const cs = Array.from({ length: N }, (_, k) => (k - (N - 1) / 2) * d);
      s.shapes.push(...barrier(bx, tw, cs, a));
      s.lines.push(beam(-29, 0, 0, 2 * BIG, 0, 1));
      const sh = Math.min(17, ctx.H / 2 - 2.5);
      s.screen = [14, -sh, 14, sh];
      s.probe = [4, 0];
      s.info = { type: 'slits', bx, centres: cs, a, d, tw };
      return s;
    },
  },
  {
    id: 'lens',
    label: 'Convex lens focusing',
    description: 'An aspheric plano-convex glass lens (n = 1.5, aperture 24 cm) in an aperture stop focuses a plane wave to a diffraction-limited spot of width ≈ λf/D. F marks the paraxial focus R₀/(n − 1); slide the glass index n and the focus moves.',
    params: { c: 32, f: 16, amp: 1, gamma: 0, dphi: 0, n: 1.5, display: 'hybrid', gain: 1.0, tau: 0.35 },
    preroll: 2.4,
    build() {
      const s = empty();
      const xf = -16, a = 12, fx = 8;
      const L = asphericLens(xf, a, fx, 1.5, 0.5);
      s.shapes.push(shape('glass', gPoly(L.pts), 1.5, true, 'lens'));
      s.shapes.push(shape('wall', gRect(xf - 0.9, a + 0.15, xf - 0.3, BIG)));
      s.shapes.push(shape('wall', gRect(xf - 0.9, -BIG, xf - 0.3, -a - 0.15)));
      s.lines.push(beam(-28, 0, 0, 2 * BIG, 0, 1));
      s.screen = [-4, 0, 30, 0];
      s.probe = [fx, 0];
      s.info = { type: 'lens', xf, vx: L.vx, cy: 0, D: 2 * a, R0: L.R0, nd: 1.5, fx, rs: L.rs, ss: L.ss };
      return s;
    },
  },
  {
    id: 'snell',
    label: "Snell's law & optical fibre",
    description: 'Left: a beam refracts into glass, n₁ sin θ₁ = n₂ sin θ₂ (the steering angle sets θ₁). Right: a bent glass fibre guides a wave by total internal reflection — the field cannot escape beyond the critical angle.',
    params: { c: 32, f: 16, amp: 1, gamma: 0, dphi: 0, n: 1.5, steer: 40, display: 'amplitude', gain: 1.6, tau: 0.35 },
    preroll: 2.2,
    build(ctx) {
      const s = empty();
      const info = { type: 'snell' as const, hx: -14, hy: -2, dist: 13 };
      s.shapes.push(shape('glass', gRect(-BIG, -BIG, 2.5, -2), 1.5, true, 'block'));
      s.shapes.push(shape('glass', gPolyline(fibrePath(ctx.H), 1.25), 1.5, true, 'fibre'));
      s.lines.push(snellBeam(info, (ctx.steer * Math.PI) / 180));
      const ys = Math.min(ctx.H / 2 - 3, 14);
      s.lines.push({ ...beam(10, ys, -Math.PI / 2, 2.5, 0, 1.4) });
      s.probe = [26, -6];
      s.info = info;
      return s;
    },
  },
  {
    id: 'prism',
    label: 'Prism',
    description: 'An equilateral glass prism deviates a beam. It is launched at the minimum-deviation angle, δ = 2 arcsin(n sin(A/2)) − A; the dashed line is the ray-traced prediction. Vary n to steer the beam.',
    params: { c: 32, f: 16, amp: 1, gamma: 0, dphi: 0, n: 1.5, display: 'amplitude', gain: 1.6, tau: 0.35 },
    preroll: 2.4,
    build(ctx) {
      const s = empty();
      const pts = equilateral(-2, -1, 17);
      s.shapes.push(shape('glass', gPoly(pts), 1.5, true, 'prism'));
      // entry at the middle of the left face, min-deviation incidence for the current n
      const [top, bl] = [pts[0], pts[1]];
      const mx = (top[0] + bl[0]) / 2, my = (top[1] + bl[1]) / 2;
      const ti = Math.asin(Math.min(1, ctx.n * Math.sin(Math.PI / 6)));
      const ang = -Math.PI / 6 + ti; // inward normal of the left face is at −30°
      const dist = 13;
      const info = { type: 'prism' as const, pts, bx: mx - Math.cos(ang) * dist, by: my - Math.sin(ang) * dist, ang };
      s.lines.push(prismBeam(info));
      s.probe = [20, -6];
      s.info = info;
      return s;
    },
  },
  {
    id: 'doppler',
    label: 'Doppler effect & sonic boom',
    description: 'An oscillator moving at Mach M = v/c. Ahead the waves bunch up (f′ = f/(1−M)), behind they stretch. Push the source speed above Mach 1 and a Mach cone forms with sin μ = c/v.',
    params: { c: 32, f: 12, amp: 1, gamma: 0, dphi: 0, n: 1.5, mach: 0.7, display: 'amplitude', gain: 1.4, tau: 0.35 },
    preroll: 1.2,
    build() {
      const s = empty();
      s.points.push(point(-30, 0, { mach: true }));
      s.probe = [24, 0];
      s.info = { type: 'doppler', y: 0 };
      return s;
    },
  },
  {
    id: 'cavity',
    label: 'Standing waves in a cavity',
    description: 'A closed 30 × 20 cm box with reflecting walls, driven exactly at its (12, 8) eigenfrequency. Energy piles up into a standing-wave chessboard of nodal lines; detune the frequency and the resonance collapses.',
    params: { c: 32, f: 9.05, amp: 0.25, gamma: 0.5, dphi: 0, n: 1.5, display: 'ripple', gain: 3.5, tau: 0.6 },
    preroll: 4,
    build() {
      const s = empty();
      const x0 = -15, x1 = 15, y0 = -10, y1 = 10, t = 0.8;
      s.shapes.push(shape('wall', gRect(x0 - t, y0 - t, x1 + t, y0)));
      s.shapes.push(shape('wall', gRect(x0 - t, y1, x1 + t, y1 + t)));
      s.shapes.push(shape('wall', gRect(x0 - t, y0 - t, x0, y1 + t)));
      s.shapes.push(shape('wall', gRect(x1, y0 - t, x1 + t, y1 + t)));
      s.points.push(point(-13.75, -8.75));
      s.probe = [1.25, 1.25];
      s.info = { type: 'cavity', x0, y0, x1, y1, m: 12, k: 8 };
      return s;
    },
  },
  {
    id: 'array',
    label: 'Phased-array beam steering',
    description: 'Sixteen emitters spaced λ/2 apart, each delayed by φₖ = −k·y·sin θ. Their wavelets add up into a narrow beam that you steer with the steering angle — no moving parts, exactly like a radar or ultrasound probe.',
    params: { c: 32, f: 16, amp: 0.5, gamma: 0, dphi: 0, n: 1.5, steer: 25, display: 'amplitude', gain: 1.5, tau: 0.35 },
    preroll: 1.8,
    build() {
      const s = empty();
      const N = 16, d = 1.0, x = -22;
      for (let k = 0; k < N; k++) {
        const y = (k - (N - 1) / 2) * d;
        s.points.push(point(x, y, { arrY: y }));
      }
      s.probe = [10, 15];
      s.info = { type: 'array', x, y: 0, d, N };
      return s;
    },
  },
  {
    id: 'twosrc',
    label: "Huygens: two-source interference",
    description: 'Two dippers in a ripple tank, d = 6 cm apart. Their circular waves cancel along hyperbolic nodal lines |r₁ − r₂| = (m + ½)λ (dashed). Change the phase difference Δφ and the whole pattern rotates.',
    params: { c: 32, f: 16, amp: 1, gamma: 0, dphi: 0, n: 1.5, display: 'ripple', gain: 1.0, tau: 0.35 },
    preroll: 1.8,
    build() {
      const s = empty();
      const d = 6;
      s.points.push(point(-4, -d / 2, { dmul: 0 }));
      s.points.push(point(-4, d / 2, { dmul: 1 }));
      s.probe = [16, 0];
      s.info = { type: 'twosrc', d };
      return s;
    },
  },
];

// ───────────────────────────────────────────────────────────── theory
/**
 * 2-D Huygens–Fresnel (Rayleigh–Sommerfeld I) diffraction integral over slit
 * apertures, uniform aperture field, cylindrical-wave kernel cos θ·e^{ikr}/√r.
 * Returns relative intensity at (x,y) (unnormalised).
 */
export function slitIntensity(info: { bx: number; centres: number[]; a: number; tw: number }, lambda: number, x: number, y: number, samples = 24): number {
  const k = TAU / lambda;
  const xs = info.bx + info.tw / 2;
  let re = 0, im = 0;
  for (const c of info.centres) {
    for (let q = 0; q < samples; q++) {
      const yy = c - info.a / 2 + ((q + 0.5) / samples) * info.a;
      const dx = x - xs, dy = y - yy;
      const r = Math.hypot(dx, dy);
      if (r < 1e-6) continue;
      const amp = dx / r / Math.sqrt(r);
      re += amp * Math.cos(k * r);
      im += amp * Math.sin(k * r);
    }
  }
  return re * re + im * im;
}

/**
 * Focused field of the lens preset: Kirchhoff integral over the converging
 * cylindrical wavefront behind the lens (radius ρ around the focus). Each input
 * ray (uniform intensity across the aperture) is followed from its exit point on
 * the aspheric surface towards the focus; energy conservation sets the amplitude
 * on the wavefront. Includes the diffraction focal shift. Exact at the design
 * index; for other n the paraxial focus R₀/(n−1) is used (approximation).
 */
export function lensIntensity(info: { vx: number; cy: number; R0: number; rs: number[]; ss: number[] }, n: number, lambda: number, x: number, y: number, stride = 1): number {
  const k = TAU / lambda;
  const F = info.vx + info.R0 / Math.max(1e-3, n - 1);
  const rho = (F - info.vx) * 0.98;
  if (x <= info.vx + 0.2 || rho <= 0) return 0;
  const { rs, ss } = info;
  const N = rs.length;
  let re = 0, im = 0;
  const al: number[] = [];
  for (let q = 0; q < N; q++) al.push(Math.atan2(rs[q], F - ss[q]));
  for (let q = 0; q < N; q += stride) {
    const a0 = al[Math.max(0, q - 1)], a1 = al[Math.min(N - 1, q + 1)];
    const dl = Math.max(1e-9, (rho * Math.abs(a1 - a0)) / (Math.min(N - 1, q + 1) - Math.max(0, q - 1)));
    const dr = rs[1] - rs[0];
    const qx = F - rho * Math.cos(al[q]), qy = info.cy + rho * Math.sin(al[q]);
    const dx = x - qx, dy = y - qy;
    const R = Math.hypot(dx, dy);
    if (R < 1e-6) continue;
    const nx = (F - qx) / rho, ny = (info.cy - qy) / rho;
    const obl = Math.max(0, (nx * dx + ny * dy) / R);
    // Fresnel power transmission at the aspheric exit face (scalar/TE-like interface)
    const q0 = Math.max(0, q - 1), q1 = Math.min(N - 1, q + 1);
    const sl = (ss[q1] - ss[q0]) / (rs[q1] - rs[q0]);
    const ci = 1 / Math.sqrt(1 + sl * sl);
    const ct = Math.max(0, (nx - ny * sl) * ci);
    const rr = (n * ci - ct) / (n * ci + ct);
    const T = ct > 0 ? 1 - rr * rr : 0;
    const w = (Math.sqrt(dr * dl * T) * stride * obl) / Math.sqrt(R);
    re += w * Math.cos(k * R);
    im += w * Math.sin(k * R);
  }
  return re * re + im * im;
}

/** exact maxima positions on a vertical screen at x for two point-like slits (path difference = mλ) */
export function twoSlitMaxima(d: number, L: number, lambda: number, mMax = 4): { m: number; y: number }[] {
  const out: { m: number; y: number }[] = [];
  for (let m = -mMax; m <= mMax; m++) {
    const target = m * lambda;
    if (Math.abs(target) >= d) continue;
    // solve r1 - r2 = target by bisection along y
    const f = (y: number) => Math.hypot(L, y + d / 2) - Math.hypot(L, y - d / 2) - target;
    let lo = -200, hi = 200;
    for (let it = 0; it < 80; it++) {
      const mid = (lo + hi) / 2;
      if (f(mid) > 0) hi = mid; else lo = mid;
    }
    out.push({ m, y: (lo + hi) / 2 });
  }
  return out;
}

/** cavity: continuum and exact discrete (leapfrog + 5-point Laplacian) eigenfrequencies */
export function cavityModes(nInX: number, nInY: number, dx: number, c0: number, h: number, m: number, k: number) {
  const Lx = (nInX + 1) * dx, Ly = (nInY + 1) * dx;
  const fc = (c0 / 2) * Math.hypot(m / Lx, k / Ly);
  const C = (c0 * h) / dx;
  const s = C * Math.sqrt(Math.sin((Math.PI * m) / (2 * (nInX + 1))) ** 2 + Math.sin((Math.PI * k) / (2 * (nInY + 1))) ** 2);
  const fd = s < 1 ? ((2 / h) * Math.asin(s)) / TAU : NaN;
  return { Lx, Ly, fc, fd };
}

/** trace a ray through a convex glass polygon (index n in air); returns polyline points */
export function traceConvex(poly: V2[], n: number, ox: number, oy: number, dx: number, dy: number, far = 60): V2[] {
  const pts: V2[] = [[ox, oy]];
  let inside = false;
  let px = ox, py = oy, vx = dx, vy = dy;
  for (let bounce = 0; bounce < 8; bounce++) {
    // nearest intersection with polygon edges
    let best = Infinity, nxv = 0, nyv = 0;
    for (let i = 0; i < poly.length; i++) {
      const [ax, ay] = poly[i], [bx, by] = poly[(i + 1) % poly.length];
      const ex = bx - ax, ey = by - ay;
      const den = vx * ey - vy * ex;
      if (Math.abs(den) < 1e-12) continue;
      const t = ((ax - px) * ey - (ay - py) * ex) / den;
      const u = ((ax - px) * vy - (ay - py) * vx) / den;
      if (t > 1e-6 && u >= 0 && u <= 1 && t < best) {
        best = t;
        const l = Math.hypot(ex, ey);
        nxv = ey / l; nyv = -ex / l; // outward for CCW polygons
      }
    }
    if (!Number.isFinite(best)) break;
    px += vx * best; py += vy * best;
    pts.push([px, py]);
    // ensure the normal opposes the ray
    let nx = nxv, ny = nyv;
    if (nx * vx + ny * vy > 0) { nx = -nx; ny = -ny; }
    const eta = inside ? n : 1 / n;
    const cosi = -(nx * vx + ny * vy);
    const k = 1 - eta * eta * (1 - cosi * cosi);
    if (k < 0) {
      vx += 2 * cosi * nx; vy += 2 * cosi * ny; // TIR
    } else {
      const a = eta * cosi - Math.sqrt(k);
      vx = eta * vx + a * nx; vy = eta * vy + a * ny;
      inside = !inside;
    }
    const l = Math.hypot(vx, vy);
    vx /= l; vy /= l;
    if (!inside) break;
  }
  pts.push([px + vx * far, py + vy * far]);
  return pts;
}
