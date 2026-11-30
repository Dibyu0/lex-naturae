/**
 * GRAVITATION — Newtonian N-body laboratory (AU · yr · M☉, G = 4π²).
 * Lab contract, interaction tools, instruments and HUD. Physics lives in engine.ts,
 * initial conditions in scenarios.ts, drawing in render.ts.
 */
import { Camera2D } from '../../core/camera';
import { icons } from '../../core/icons';
import { fmt } from '../../core/math';
import type { Lab, LabHost, ParamDef, ParamValue, Plot, Readout } from '../../core/types';
import {
  C_AU, FLAG, G_AU, KIND, KMS_PER_AUYR, MEARTH, MJUP, Predictor, RSUN_AU, Sim,
  elementsFromState, findAttractor, findAttractorAt, newAttractor, newEls, pow2floor, refreshAttractor, starColor,
  type Attractor, type CollisionMode, type Diagnostics, type IntegratorId,
} from './engine';
import { PRESETS, buildScenario } from './scenarios';
import { Renderer, type Flash, type Scene, type TrailDraw, type ViewXf, type WedgeDraw } from './render';

const PARAMS: ParamDef[] = [
  {
    type: 'select', key: 'integrator', label: 'Integrator', group: 'Physics', value: 'yoshida',
    options: [
      { value: 'yoshida', label: 'Yoshida 4th-order (symplectic)' },
      { value: 'leapfrog', label: 'Leapfrog / velocity Verlet (symplectic, 2nd)' },
      { value: 'rk4', label: 'Runge–Kutta 4 (not symplectic)' },
      { value: 'euler', label: 'Explicit Euler (1st order)' },
    ],
    help: 'Switch live and watch the energy-error plot change colour: symplectic schemes keep the error bounded, RK4 drifts slowly, Euler spirals out.',
  },
  { type: 'range', key: 'eta', label: 'Step accuracy η', group: 'Physics', min: 0.002, max: 0.3, value: 0.02, scale: 'log', help: 'Step h = η · min √(r³/GM) over all pairs (the close-encounter timescale), rounded down to a power of two. Larger η → larger steps → more error.' },
  { type: 'range', key: 'softening', label: 'Plummer softening ε', group: 'Physics', min: 1e-6, max: 1, value: 1e-6, scale: 'log', unit: 'AU', help: 'Replaces 1/r² by r/(r²+ε²)^{3/2}: removes the singularity, used for galaxies. The minimum value means no softening. Energy is re-baselined when changed.' },
  {
    type: 'select', key: 'collisions', label: 'Collisions', group: 'Physics', value: 'merge',
    options: [
      { value: 'merge', label: 'Inelastic merge (conserves m, p)' },
      { value: 'bounce', label: 'Elastic bounce' },
      { value: 'none', label: 'Pass through' },
    ],
    help: 'Merging conserves mass and momentum; the merged radius follows from volume. Dissipated energy is book-kept so ΔE/E₀ still measures integration error.',
  },
  { type: 'toggle', key: 'gr', label: 'GR 1PN correction', group: 'Physics', value: false, help: 'Adds the first post-Newtonian (Schwarzschild, harmonic-gauge) acceleration between pairs. Direct-summation mode only.' },
  { type: 'range', key: 'grFactor', label: 'GR exaggeration', group: 'Physics', min: 1, max: 1e6, value: 1e5, scale: 'log', unit: '×', help: 'Multiplies the 1PN term (equivalent to lowering c² by this factor). 1 = real general relativity.' },
  { type: 'range', key: 'gmult', label: 'G multiplier', group: 'Physics', min: 0.1, max: 10, value: 1, scale: 'log', unit: '×', help: 'Scales Newton’s constant live (energy is re-baselined).' },
  { type: 'range', key: 'theta', label: 'Barnes–Hut θ', group: 'Physics', min: 0.2, max: 1.2, step: 0.05, value: 0.7, help: 'Opening angle of the quadtree (used automatically above ~400 massive bodies). Smaller = more accurate, slower.' },

  { type: 'range', key: 'planetMass', label: 'Planet mass', group: 'Spawn', min: 0.01, max: 3000, value: 1, scale: 'log', unit: 'M⊕' },
  { type: 'range', key: 'starMass', label: 'Star mass', group: 'Spawn', min: 0.08, max: 30, value: 1, scale: 'log', unit: 'M☉' },
  { type: 'range', key: 'bhMass', label: 'Black-hole mass', group: 'Spawn', min: 3, max: 1000, value: 10, scale: 'log', unit: 'M☉' },
  { type: 'range', key: 'debrisCount', label: 'Debris particles', group: 'Spawn', min: 50, max: 3000, step: 50, value: 600 },

  { type: 'toggle', key: 'trails', label: 'Trails', group: 'Display', value: true },
  { type: 'range', key: 'trailLen', label: 'Trail length', group: 'Display', min: 50, max: 5000, value: 900, scale: 'log', unit: 'pts' },
  { type: 'toggle', key: 'glow', label: 'Glow & bloom', group: 'Display', value: true },
  { type: 'toggle', key: 'grid', label: 'Spacetime-curvature grid', group: 'Display', value: true, help: 'A grid pulled into each body’s potential well (well size ∝ m^{1/3} so planets show as dimples).' },
  { type: 'toggle', key: 'heatmap', label: 'Potential heatmap + equipotentials', group: 'Display', value: false, help: 'log|Φ| with contour lines; in the co-rotating frame it shows the effective potential and the zero-velocity curves through L1–L3.' },
  { type: 'toggle', key: 'vectors', label: 'Velocity vectors', group: 'Display', value: false },
  { type: 'toggle', key: 'com', label: 'Centre-of-mass marker', group: 'Display', value: false },
  { type: 'toggle', key: 'labels', label: 'Labels', group: 'Display', value: true },
  { type: 'toggle', key: 'rotframe', label: 'Co-rotating frame (two heaviest)', group: 'Display', value: false, help: 'View the system in the frame rotating with the two most massive bodies; Lagrange points are marked.' },
  { type: 'toggle', key: 'wedges', label: 'Kepler equal-area wedges', group: 'Display', value: false, help: 'For the selected body: wedges swept in equal time intervals (T/12), with their measured areas.' },

  { type: 'range', key: 'speed', label: 'Simulation speed', group: 'Simulation', min: 0.001, max: 100, value: 0.25, scale: 'log', unit: 'yr/s' },
  { type: 'toggle', key: 'slowmo', label: 'Slow motion at close encounters', group: 'Simulation', value: false, help: 'Automatically slows the clock when the shortest encounter timescale drops (cinematic, does not change the physics).' },
  { type: 'range', key: 'galaxyStars', label: 'Galaxy stars (on load)', group: 'Simulation', min: 1000, max: 6000, step: 500, value: 4000, help: 'Applied when the Galaxy collision preset is (re)loaded.' },
  { type: 'toggle', key: 'galaxySG', label: 'Self-gravitating galaxy stars (on load)', group: 'Simulation', value: false, help: 'Give the disc stars 18 % of the galaxy mass: thousands of massive bodies → Barnes–Hut. Applied on reload; heavier.' },
  { type: 'button', key: 'clearTrails', label: 'Clear trails', group: 'Simulation' },
  { type: 'button', key: 'rebase', label: 'Re-zero ΔE / ΔL baseline', group: 'Simulation' },
];

const DEFAULTS: Record<string, ParamValue> = {};
for (const p of PARAMS) if (p.type !== 'button') DEFAULTS[p.key] = p.value;
/** parameters that every preset resets before applying its own overrides */
const SCENE_KEYS = ['eta', 'softening', 'collisions', 'gr', 'grFactor', 'gmult', 'rotframe', 'heatmap', 'wedges', 'slowmo', 'speed', 'trailLen', 'grid'];

const INTEG_INDEX: Record<string, number> = { yoshida: 0, leapfrog: 1, rk4: 2, euler: 3 };
const INTEG_NAME = ['Yoshida-4', 'Leapfrog', 'RK4', 'Euler'];
const BUDGET_MS = 10;

const BH_ICON = '<circle cx="12" cy="12" r="4.2" fill="currentColor"/><circle cx="12" cy="12" r="7.2"/><path d="M3 12c2.5-1.6 5.5-2.4 9-2.4s6.5.8 9 2.4" opacity=".7"/>';
const DEBRIS_ICON = '<circle cx="12" cy="12" r="2.2"/><circle cx="12" cy="12" r="7.5" stroke-dasharray="1 2.6"/><circle cx="12" cy="12" r="10" stroke-dasharray="0.6 3.4"/>';
const FOLLOW_ICON = '<rect x="7" y="7" width="10" height="10" rx="2"/><path d="M3 8V4h4M21 8V4h-4M3 16v4h4M21 16v4h-4"/><circle cx="12" cy="12" r="1.6" fill="currentColor"/>';
const SELECT_ICON = '<path d="M5 3l12 6-5 1.6L9.6 16Z"/><ellipse cx="14.5" cy="16" rx="7" ry="3.2" stroke-dasharray="2 2"/>';

class Trail implements TrailDraw {
  xs: Float64Array;
  ys: Float64Array;
  head = 0;
  len = 0;
  cap: number;
  color: number;
  width: number;
  constructor(cap: number, color: number, width: number) {
    this.cap = cap;
    this.xs = new Float64Array(cap);
    this.ys = new Float64Array(cap);
    this.color = color;
    this.width = width;
  }
  push(x: number, y: number) {
    this.xs[this.head] = x;
    this.ys[this.head] = y;
    this.head = (this.head + 1) % this.cap;
    if (this.len < this.cap) this.len++;
  }
  last(): [number, number] | null {
    if (!this.len) return null;
    const k = (this.head - 1 + this.cap) % this.cap;
    return [this.xs[k], this.ys[k]];
  }
  resize(cap: number) {
    const n = Math.min(this.len, cap);
    const xs = new Float64Array(cap), ys = new Float64Array(cap);
    for (let k = 0; k < n; k++) {
      const q = (this.head - n + k + this.cap) % this.cap;
      xs[k] = this.xs[q];
      ys[k] = this.ys[q];
    }
    this.xs = xs;
    this.ys = ys;
    this.cap = cap;
    this.len = n;
    this.head = n % cap;
  }
}

interface WedgeState {
  id: number;
  attr: Attractor;
  a1: number;
  a2: number;
  dt: number;
  nextT: number;
  theory: number;
  cur: number[];
  curArea: number;
  done: { pts: Float64Array; area: number }[];
  prev: [number, number, number, number, number] | null;
  lastAng: number;
}

interface PeriState {
  id: number;
  attr: Attractor;
  pts: { t: number; ang: number; x: number; y: number }[];
  prevRV: number;
  prev: [number, number];
}

type SlingDrag = { mode: 'sling'; kind: number; wx: number; wy: number; sx: number; sy: number; cx: number; cy: number; attr: Attractor };
type DebrisDrag = { mode: 'debris'; attr: Attractor; r1: number; r2: number };
type Drag = SlingDrag | DebrisDrag | { mode: 'grab'; id: number; ox: number; oy: number } | { mode: 'erase' };

export default function createLab(): Lab {
  let host: LabHost;
  const sim = new Sim();
  const R = new Renderer();
  const cam = new Camera2D({ flipY: true });
  const pred = new Predictor();
  let detachCam: () => void = () => {};
  let W = 1, H = 1;
  let preset = 'solar';
  let accent = '#a78bfa';

  // view frame (identity, or co-rotating with the two heaviest bodies)
  const xf: ViewXf = { rot: false, ox: 0, oy: 0, c: 1, s: 0 };
  let xfOmega = 0, xfVox = 0, xfVoy = 0;
  let pairI1 = -1, pairI2 = -1;

  // interaction state
  let selectedId = 0, followId = 0, hoverIdx = -1;
  let mouse: [number, number] | null = null;
  let drag: Drag | null = null;
  let pointerId = -1;

  // time keeping
  let acc = 0;
  let stepsLast = 0;
  let throttled = false;
  let slow = 1;
  let tauRef = 1;
  let lastReal = performance.now();
  let realDt = 1 / 60;
  let zoomTarget = 1;
  let zoomAnchor: [number, number] = [0, 0];

  // diagnostics
  let E0 = 0, L0 = 0;
  let diag: Diagnostics | null = null;
  let diagAt = 0;
  const samples: { t: number; e: number; l: number; k: number }[] = [];
  let sampleEvery = 0.1;
  let sampleTimer = 0;
  let distTimer = 0;
  let energyPlot: Plot | null = null, distPlot: Plot | null = null;
  let plotDirty = false;

  // visual state
  const trails = new Map<number, Trail>();
  let flashes: Flash[] = [];
  let gridScale = 1, gridMref = 1, vecScale = 20;
  let sx = new Float32Array(0), sy = new Float32Array(0), vvx = new Float32Array(0), vvy = new Float32Array(0);
  let wedge: WedgeState | null = null;
  let peri: PeriState | null = null;
  const selAttr = newAttractor();
  const els = newEls();
  let names = { p: 0, s: 0, b: 0 };

  // ───────────────────────────────────────── helpers
  const num = (k: string) => Number(host.params[k]);
  const bool = (k: string) => !!host.params[k];

  function applyPhysics() {
    sim.integrator = String(host.params.integrator) as IntegratorId;
    sim.eta = num('eta');
    sim.eps = num('softening') <= 1.01e-6 ? 0 : num('softening');
    sim.collision = String(host.params.collisions) as CollisionMode;
    sim.gr = bool('gr');
    sim.grFactor = num('grFactor');
    sim.G = G_AU * num('gmult');
    sim.theta = num('theta');
  }

  function rebaseline() {
    const d = sim.diagnostics();
    E0 = d.E;
    L0 = d.L;
    sim.eOffset = 0;
    sim.lOffset = 0;
    diag = d;
  }

  function tauImportant(): number {
    let t2 = Infinity;
    const n = sim.n, ns = sim.ns;
    for (let i = 0; i < n; i++) {
      const k = sim.kind[i];
      if (i < ns ? k === KIND.dust : !(sim.flags[i] & FLAG.important)) continue;
      if (sim.tau2[i] < t2) t2 = sim.tau2[i];
    }
    return Math.sqrt(t2);
  }

  function updateFrame() {
    if (!bool('rotframe') || sim.ns < 2) {
      xf.rot = false; xf.ox = 0; xf.oy = 0; xf.c = 1; xf.s = 0;
      xfOmega = 0; xfVox = 0; xfVoy = 0;
      pairI1 = pairI2 = -1;
      return;
    }
    const ns = sim.ns, m = sim.m;
    let a = -1, b = -1;
    for (let i = 0; i < ns; i++) {
      if (a < 0 || m[i] > m[a]) { b = a; a = i; } else if (b < 0 || m[i] > m[b]) b = i;
    }
    pairI1 = a; pairI2 = b;
    const m1 = m[a], m2 = m[b], M = m1 + m2;
    const ox = (m1 * sim.x[a] + m2 * sim.x[b]) / M, oy = (m1 * sim.y[a] + m2 * sim.y[b]) / M;
    const dx = sim.x[b] - sim.x[a], dy = sim.y[b] - sim.y[a];
    const th = Math.atan2(dy, dx);
    xf.rot = true; xf.ox = ox; xf.oy = oy; xf.c = Math.cos(th); xf.s = Math.sin(th);
    xfVox = (m1 * sim.vx[a] + m2 * sim.vx[b]) / M;
    xfVoy = (m1 * sim.vy[a] + m2 * sim.vy[b]) / M;
    const d2 = dx * dx + dy * dy;
    const dvx = sim.vx[b] - sim.vx[a], dvy = sim.vy[b] - sim.vy[a];
    xfOmega = d2 > 0 ? (dx * dvy - dy * dvx) / d2 : 0;
  }
  const toView = (x: number, y: number): [number, number] => {
    const dx = x - xf.ox, dy = y - xf.oy;
    return [xf.c * dx + xf.s * dy, -xf.s * dx + xf.c * dy];
  };
  const toWorld = (vx: number, vy: number): [number, number] => [xf.ox + xf.c * vx - xf.s * vy, xf.oy + xf.s * vx + xf.c * vy];
  const rotV = (x: number, y: number): [number, number] => [xf.c * x + xf.s * y, -xf.s * x + xf.c * y];
  const rotW = (x: number, y: number): [number, number] => [xf.c * x - xf.s * y, xf.s * x + xf.c * y];

  function screenOf(i: number): [number, number] {
    const [vx, vy] = toView(sim.x[i], sim.y[i]);
    return cam.toScreen(vx, vy);
  }

  function pick(px: number, py: number, rad: number): number {
    let best = -1, bd = rad;
    for (let i = 0; i < sim.n; i++) {
      const [x, y] = screenOf(i);
      const major = (i < sim.ns && sim.kind[i] !== KIND.dust) || sim.kind[i] === KIND.probe || (sim.flags[i] & FLAG.label) !== 0;
      const d = Math.hypot(x - px, y - py) - (major ? 7 : 0);
      if (d < bd) { bd = d; best = i; }
    }
    return best;
  }

  const worldAt = (px: number, py: number): [number, number] => {
    const [vx, vy] = cam.toWorld(px, py);
    return toWorld(vx, vy);
  };

  function bodyName(i: number): string {
    if (i < 0 || i >= sim.n) return '—';
    if (sim.name[i]) return sim.name[i]!;
    const k = sim.kind[i];
    return k === KIND.star ? 'star' : k === KIND.bh ? 'black hole' : k === KIND.tracer ? 'test particle' : k === KIND.dust ? 'planetesimal' : 'planet';
  }

  function attrName(a: Attractor): string {
    if (!a.ok) return '—';
    if (a.i2 >= 0) return `${bodyName(a.i1)} + ${bodyName(a.i2)}`;
    return bodyName(a.i1);
  }

  function progradeSign(): number {
    const d = diag ?? sim.diagnostics();
    return d.L < 0 ? -1 : 1;
  }

  function resetTrackers() {
    wedge = null;
    peri = null;
    distPlot?.clear();
  }

  function afterEdit() {
    sim.prime();
    rebaseline();
    tauRef = tauImportant();
  }

  // ───────────────────────────────────────── presets
  function frameView(v: [number, number, number, number]) {
    const bw = Math.abs(v[2] - v[0]), bh = Math.abs(v[3] - v[1]);
    cam.cx = (v[0] + v[2]) / 2;
    cam.cy = (v[1] + v[3]) / 2;
    const aw = Math.max(80, W - 190), ah = Math.max(80, H - 170);
    cam.zoom = Math.min(aw / Math.max(bw, 1e-9), ah / Math.max(bh, 1e-9));
    zoomTarget = cam.zoom;
  }

  function loadPreset(id: string) {
    if (drag && drag.mode === 'grab') drag = null;
    drag = null;
    preset = id;
    for (const k of SCENE_KEYS) host.setParam(k, DEFAULTS[k], true);
    const res = buildScenario(id, sim, { galaxyStars: num('galaxyStars'), galaxySG: bool('galaxySG') });
    for (const [k, v] of Object.entries(res.settings)) host.setParam(k, v, true);
    applyPhysics();
    sim.prime();
    trails.clear();
    flashes = [];
    resetTrackers();
    samples.length = 0;
    sampleEvery = 0.1;
    energyPlot?.clear();
    names = { p: 0, s: 0, b: 0 };
    selectedId = 0;
    followId = 0;
    if (res.select) for (let i = 0; i < sim.n; i++) if (sim.name[i] === res.select) selectedId = sim.id[i];
    if (res.follow) for (let i = 0; i < sim.n; i++) if (sim.name[i] === res.follow) followId = sim.id[i];
    let mmax = 0;
    for (let i = 0; i < sim.ns; i++) mmax = Math.max(mmax, sim.m[i]);
    gridMref = mmax || 1;
    gridScale = 0.085 * Math.abs(res.view[3] - res.view[1]);
    updateFrame();
    frameView(res.view);
    const sp: number[] = [];
    for (let i = 0; i < sim.ns; i++) if (sim.kind[i] !== KIND.dust) sp.push(Math.hypot(sim.vx[i], sim.vy[i]));
    sp.sort((a, b) => a - b);
    const med = sp.length ? sp[Math.floor(sp.length / 2)] : 1;
    vecScale = 32 / Math.max(med, 1e-6);
    rebaseline();
    tauRef = tauImportant();
    slow = 1;
    acc = 0;
    plotDirty = true;
    host.setStatus(null);
  }

  // ───────────────────────────────────────── per-step hooks
  function relState(i: number, a: Attractor): [number, number, number, number] {
    return [sim.x[i] - a.x, sim.y[i] - a.y, sim.vx[i] - a.vx, sim.vy[i] - a.vy];
  }

  function validAttr(a: Attractor, id1: number, id2: number): boolean {
    if (a.i1 < 0 || a.i1 >= sim.ns || sim.id[a.i1] !== id1) {
      a.i1 = sim.indexOf(id1);
      if (a.i1 < 0 || a.i1 >= sim.ns) return false;
    }
    if (id2 > 0 && (a.i2 < 0 || a.i2 >= sim.ns || sim.id[a.i2] !== id2)) {
      a.i2 = sim.indexOf(id2);
      if (a.i2 < 0 || a.i2 >= sim.ns) a.i2 = -1;
    }
    return refreshAttractor(sim, a);
  }

  function stepHooks(selIdx: number) {
    if (bool('trails')) {
      if (xf.rot) updateFrame();
      const thr = 1.25 / cam.zoom;
      const thr2 = thr * thr;
      const cap = Math.max(10, Math.round(num('trailLen')));
      const n = sim.n;
      for (let i = 0; i < n; i++) {
        if (!(sim.flags[i] & FLAG.trail)) continue;
        const id = sim.id[i];
        let T = trails.get(id);
        if (!T) {
          if (trails.size > 400) continue;
          const k = sim.kind[i];
          T = new Trail(cap, sim.color[i], k === KIND.star || k === KIND.bh ? 1.8 : k === KIND.tracer ? 1.1 : 1.5);
          trails.set(id, T);
        }
        const [vx, vy] = toView(sim.x[i], sim.y[i]);
        const l = T.last();
        if (!l || (vx - l[0]) ** 2 + (vy - l[1]) ** 2 > thr2) T.push(vx, vy);
      }
    }
    if (sim.events.length) {
      for (const e of sim.events) {
        const [vx, vy] = toView(e.x, e.y);
        flashes.push({ x: vx, y: vy, age: 0, m: e.m, merged: e.merged });
      }
      sim.events.length = 0;
      if (flashes.length > 160) flashes.splice(0, flashes.length - 160);
    }
    if (selIdx < 0 || selIdx >= sim.n) return;
    // Kepler wedges: areas integrated per step with Hermite mid-points, split exactly at t = k·T/12
    if (wedge && wedge.id === sim.id[selIdx] && validAttr(wedge.attr, wedge.a1, wedge.a2)) {
      const [rx, ry, rvx, rvy] = relState(selIdx, wedge.attr);
      const t1 = sim.t;
      const pv = wedge.prev;
      if (pv) {
        const [x0, y0, vx0, vy0, t0] = pv;
        const hh = t1 - t0;
        const herm = (s: number): [number, number] => {
          const s2 = s * s, s3 = s2 * s;
          const h00 = 2 * s3 - 3 * s2 + 1, h10 = (s3 - 2 * s2 + s) * hh, h01 = -2 * s3 + 3 * s2, h11 = (s3 - s2) * hh;
          return [h00 * x0 + h10 * vx0 + h01 * rx + h11 * rvx, h00 * y0 + h10 * vy0 + h01 * ry + h11 * rvy];
        };
        const areaPart = (sa: number, sb: number) => {
          const [ax, ay] = herm(sa), [mx, my] = herm(0.5 * (sa + sb)), [bx, by] = herm(sb);
          return 0.5 * ((ax * my - ay * mx) + (mx * by - my * bx));
        };
        let sA = 0;
        let guard = 0;
        while (hh > 0 && wedge.nextT <= t1 && guard++ < 24) {
          const sb = (wedge.nextT - t0) / hh;
          wedge.curArea += areaPart(sA, sb);
          const [bx, by] = herm(sb);
          wedge.cur.push(bx, by);
          wedge.done.push({ pts: Float64Array.from(wedge.cur), area: Math.abs(wedge.curArea) });
          if (wedge.done.length > 12) wedge.done.shift();
          wedge.cur = [bx, by];
          wedge.curArea = 0;
          sA = sb;
          wedge.nextT += wedge.dt;
        }
        if (hh > 0) wedge.curArea += areaPart(sA, 1);
        const ang = Math.atan2(ry, rx);
        let da = Math.abs(ang - wedge.lastAng);
        if (da > Math.PI) da = 2 * Math.PI - da;
        if (da > 0.012 && wedge.cur.length < 1600) {
          wedge.cur.push(rx, ry);
          wedge.lastAng = ang;
        }
      }
      wedge.prev = [rx, ry, rvx, rvy, t1];
    }
    // periapsis passages (precession measurement)
    if (peri && peri.id === sim.id[selIdx] && refreshAttractor(sim, peri.attr)) {
      const [rx, ry, rvx, rvy] = relState(selIdx, peri.attr);
      const rv = rx * rvx + ry * rvy;
      if (peri.prevRV < 0 && rv >= 0) {
        const s = peri.prevRV / (peri.prevRV - rv);
        const px = peri.prev[0] + s * (rx - peri.prev[0]), py = peri.prev[1] + s * (ry - peri.prev[1]);
        let ang = Math.atan2(py, px);
        const last = peri.pts[peri.pts.length - 1];
        if (last) {
          while (ang - last.ang > Math.PI) ang -= 2 * Math.PI;
          while (ang - last.ang < -Math.PI) ang += 2 * Math.PI;
        }
        peri.pts.push({ t: sim.t, ang, x: px, y: py });
        if (peri.pts.length > 400) peri.pts.splice(1, 1);
      }
      peri.prevRV = rv;
      peri.prev = [rx, ry];
    }
  }

  function ensureTrackers(selIdx: number) {
    if (selIdx < 0) { wedge = null; peri = null; return; }
    const id = sim.id[selIdx];
    if (!peri || peri.id !== id) {
      const a = findAttractor(sim, selIdx, newAttractor());
      if (a.ok) {
        const [rx, ry, rvx, rvy] = relState(selIdx, a);
        peri = { id, attr: a, pts: [], prevRV: rx * rvx + ry * rvy, prev: [rx, ry] };
      }
    }
    if (bool('wedges')) {
      if (!wedge || wedge.id !== id) {
        const a = findAttractor(sim, selIdx, newAttractor());
        if (!a.ok) return;
        const [rx, ry, rvx, rvy] = relState(selIdx, a);
        const el = elementsFromState(rx, ry, rvx, rvy, sim.G * (a.M + sim.m[selIdx]), newEls());
        if (!el.bound || !Number.isFinite(el.T)) { wedge = null; return; }
        const b = el.a * Math.sqrt(1 - el.e * el.e);
        wedge = {
          id, attr: a, a1: sim.id[a.i1], a2: a.i2 >= 0 ? sim.id[a.i2] : 0,
          dt: el.T / 12, nextT: sim.t + el.T / 12, theory: (Math.PI * el.a * b) / 12,
          cur: [rx, ry], curArea: 0, done: [], prev: [rx, ry, rvx, rvy, sim.t], lastAng: Math.atan2(ry, rx),
        };
      }
    } else wedge = null;
  }

  // ───────────────────────────────────────── spawning
  function planetRadius(m: number): number {
    const me = m / MEARTH;
    const r = me < 120 ? 4.2588e-5 * Math.pow(me, 0.28) : 4.7789e-4 * Math.pow(m / MJUP, -0.04);
    return r * 10;
  }
  function planetColor(m: number): number {
    const me = m / MEARTH;
    const pal = me < 0.3 ? [0xb0a090, 0x9d9389, 0xc2a88a] : me < 4 ? [0x5d9ef5, 0x6fbf8f, 0xd08a5a, 0xc96f4a] : me < 40 ? [0x7fd4e8, 0x6aa9e8] : [0xd9b48a, 0xe3c08f, 0xc9a27a];
    return pal[(names.p + names.s) % pal.length];
  }

  function slingVelocity(d: SlingDrag, mNew: number): [number, number, number] {
    const a = d.attr;
    let vcirc = 2 * Math.PI;
    let r = 1;
    if (a.ok && refreshAttractor(sim, a)) {
      r = Math.hypot(d.wx - a.x, d.wy - a.y);
      vcirc = Math.sqrt((sim.G * (a.M + mNew)) / Math.max(r, 1e-9));
    }
    const dxp = d.cx - d.sx, dyp = d.cy - d.sy;
    const L = Math.hypot(dxp, dyp);
    let vx: number, vy: number;
    if (L < 5 && a.ok) {
      const ux = (d.wx - a.x) / r, uy = (d.wy - a.y) / r;
      const sgn = progradeSign();
      vx = a.vx - sgn * uy * vcirc;
      vy = a.vy + sgn * ux * vcirc;
    } else {
      const k = vcirc / 110;
      const [wx, wy] = rotW(dxp * k, -dyp * k);
      vx = (a.ok ? a.vx : 0) + wx;
      vy = (a.ok ? a.vy : 0) + wy;
    }
    return [vx, vy, vcirc];
  }

  function spawnSpec(kind: number): { m: number; r: number; color: number; kind: number } {
    if (kind === KIND.star) {
      const m = num('starMass');
      return { m, r: RSUN_AU * Math.pow(m, 0.8) * 5, color: starColor(m), kind };
    }
    if (kind === KIND.bh) {
      const m = num('bhMass');
      return { m, r: 0.004 * Math.cbrt(m / 10), color: 0xffb070, kind };
    }
    const m = num('planetMass') * MEARTH;
    return { m, r: planetRadius(m), color: planetColor(m), kind: KIND.planet };
  }

  function finishSling(d: SlingDrag) {
    const spec = spawnSpec(d.kind);
    const [vx, vy] = slingVelocity(d, spec.m);
    let name: string;
    if (spec.kind === KIND.star) name = `★${++names.s}`;
    else if (spec.kind === KIND.bh) name = `BH-${++names.b}`;
    else name = `P${++names.p}`;
    const id = sim.add({ x: d.wx, y: d.wy, vx, vy, m: spec.m, r: spec.r, kind: spec.kind, color: spec.color, name, flags: FLAG.trail | FLAG.label | FLAG.important });
    afterEdit();
    if (!selectedId) selectedId = id;
  }

  function spawnDebris(d: DebrisDrag) {
    const a = d.attr;
    if (!a.ok || !refreshAttractor(sim, a)) return;
    let r0 = Math.min(d.r1, d.r2), r1 = Math.max(d.r1, d.r2);
    if (r1 - r0 < 4 / cam.zoom) { r0 = d.r1 * 0.94; r1 = d.r1 * 1.06; }
    const N = Math.round(num('debrisCount'));
    const sgn = progradeSign();
    const cols = [0xc9b08f, 0xa89c8c, 0x9fb4c8, 0xd6c3a5];
    const GM = sim.G * a.M;
    for (let k = 0; k < N; k++) {
      const r = Math.sqrt(r0 * r0 + (r1 * r1 - r0 * r0) * Math.random());
      const ph = Math.random() * 2 * Math.PI;
      const v = Math.sqrt(GM / r) * (1 + (Math.random() - 0.5) * 0.01);
      const c = Math.cos(ph), s = Math.sin(ph);
      sim.add({ x: a.x + r * c, y: a.y + r * s, vx: a.vx - sgn * v * s, vy: a.vy + sgn * v * c, m: 0, r: 0, kind: KIND.tracer, color: cols[k & 3] });
    }
    sim.prime();
  }

  // ───────────────────────────────────────── pointer handling
  function eraseAt(px: number, py: number, single: boolean) {
    let removed = 0;
    if (single) {
      const i = pick(px, py, 14);
      if (i >= 0) { if (sim.id[i] === selectedId) selectedId = 0; sim.remove(i); removed++; }
    } else {
      const r2 = 18 * 18;
      for (let i = sim.n - 1; i >= 0; i--) {
        const [x, y] = screenOf(i);
        if ((x - px) ** 2 + (y - py) ** 2 < r2) { sim.remove(i); removed++; }
      }
    }
    if (removed) afterEdit();
  }

  const onDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    const px = e.offsetX, py = e.offsetY;
    const [wx, wy] = worldAt(px, py);
    const tool = host.tool;
    pointerId = e.pointerId;
    try { R.canvas.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    if (tool === 'planet' || tool === 'star' || tool === 'bh') {
      const kind = tool === 'star' ? KIND.star : tool === 'bh' ? KIND.bh : KIND.planet;
      const spec = spawnSpec(kind);
      const attr = findAttractorAt(sim, wx, wy, spec.m, -1, newAttractor());
      drag = { mode: 'sling', kind, wx, wy, sx: px, sy: py, cx: px, cy: py, attr };
    } else if (tool === 'debris') {
      const attr = findAttractorAt(sim, wx, wy, 0, -1, newAttractor());
      if (!attr.ok) { host.toast('Need a massive body to orbit'); return; }
      const r = Math.hypot(wx - attr.x, wy - attr.y);
      drag = { mode: 'debris', attr, r1: r, r2: r };
    } else if (tool === 'grab') {
      const i = pick(px, py, 22);
      if (i < 0) return;
      sim.flags[i] |= FLAG.pinned;
      drag = { mode: 'grab', id: sim.id[i], ox: sim.x[i] - wx, oy: sim.y[i] - wy };
    } else if (tool === 'select') {
      const i = pick(px, py, 18);
      selectedId = i >= 0 ? sim.id[i] : 0;
      resetTrackers();
    } else if (tool === 'follow') {
      const i = pick(px, py, 18);
      if (i >= 0) {
        followId = sim.id[i];
        selectedId = followId;
        resetTrackers();
        host.setStatus(`<b>Following ${bodyName(i)}</b> — click empty space, press Esc or right-drag to release`);
      } else {
        followId = 0;
        host.setStatus(null);
      }
    } else if (tool === 'delete') {
      drag = { mode: 'erase' };
      eraseAt(px, py, true);
    }
  };

  const onMove = (e: PointerEvent) => {
    const px = e.offsetX, py = e.offsetY;
    mouse = [px, py];
    if (!drag || e.pointerId !== pointerId) {
      hoverIdx = sim.n < 3000 ? pick(px, py, 14) : -1;
      return;
    }
    if (drag.mode === 'sling') { drag.cx = px; drag.cy = py; }
    else if (drag.mode === 'debris') {
      const [wx, wy] = worldAt(px, py);
      refreshAttractor(sim, drag.attr);
      drag.r2 = Math.hypot(wx - drag.attr.x, wy - drag.attr.y);
    } else if (drag.mode === 'grab') {
      const i = sim.indexOf(drag.id);
      if (i < 0) { drag = null; return; }
      const [wx, wy] = worldAt(px, py);
      sim.x[i] = wx + drag.ox;
      sim.y[i] = wy + drag.oy;
      sim.touch();
    } else if (drag.mode === 'erase') eraseAt(px, py, false);
  };

  const onUp = (e: PointerEvent) => {
    if (e.pointerId !== pointerId || !drag) return;
    const d = drag;
    drag = null;
    pointerId = -1;
    if (d.mode === 'sling') finishSling(d);
    else if (d.mode === 'debris') spawnDebris(d);
    else if (d.mode === 'grab') {
      const i = sim.indexOf(d.id);
      if (i >= 0) sim.flags[i] &= ~FLAG.pinned;
      afterEdit();
    }
  };

  const onLeave = () => {
    mouse = null;
    hoverIdx = -1;
  };

  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    const f = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.06 : 0.0016));
    zoomTarget = Math.min(1e9, Math.max(0.02, zoomTarget * f));
    zoomAnchor = followId ? [W / 2, H / 2] : [e.offsetX, e.offsetY];
  };

  // ───────────────────────────────────────── plots
  function pushSamples() {
    if (!diag) return;
    const Eref = E0 + sim.eOffset, Lref = L0 + sim.lOffset;
    const de = Math.abs((diag.E - Eref) / (Eref || 1));
    const dl = Math.abs(Lref) > 1e-300 ? Math.abs((diag.L - Lref) / Lref) : NaN;
    samples.push({ t: sim.t, e: Math.log10(Math.max(de, 1e-16)), l: Number.isFinite(dl) ? Math.log10(Math.max(dl, 1e-16)) : NaN, k: INTEG_INDEX[sim.integrator] ?? 0 });
    if (samples.length > 1200) {
      const half = Math.floor(samples.length / 2);
      for (let k = 0; k < half; k++) samples[k] = samples[2 * k];
      samples.length = half;
      sampleEvery *= 2;
    }
    plotDirty = true;
  }

  function flushEnergyPlot() {
    if (!plotDirty || !energyPlot) return;
    plotDirty = false;
    const n = samples.length;
    for (let s = 0; s < 4; s++) {
      const xs: number[] = [], ys: number[] = [];
      for (let k = 0; k < n; k++) {
        const p = samples[k];
        if (p.k === s) {
          if (k > 0 && samples[k - 1].k !== s) { xs.push(samples[k - 1].t); ys.push(samples[k - 1].e); }
          xs.push(p.t); ys.push(p.e);
        } else if (xs.length && Number.isFinite(ys[ys.length - 1])) { xs.push(NaN); ys.push(NaN); }
      }
      energyPlot.setSeries(s, xs, ys);
    }
    energyPlot.setSeries(4, samples.map((p) => p.t), samples.map((p) => p.l));
  }

  // ───────────────────────────────────────── scene assembly
  function grabHorizon(i: number): number {
    const a = findAttractor(sim, i, newAttractor());
    if (!a.ok) return 10;
    const [rx, ry, rvx, rvy] = relState(i, a);
    const el = elementsFromState(rx, ry, rvx, rvy, sim.G * (a.M + sim.m[i]), newEls());
    return el.bound ? Math.min(400, el.T * 2.5) : Math.min(400, (8 * el.r) / Math.max(el.v, 1e-9));
  }

  function ghostToView(): Float64Array {
    const n = pred.count;
    const out = new Float64Array(2 * n);
    for (let k = 0; k < n; k++) {
      const x = pred.out[2 * k], y = pred.out[2 * k + 1];
      if (xf.rot) {
        const ox = pred.fo[3 * k], oy = pred.fo[3 * k + 1], ang = pred.fo[3 * k + 2];
        const c = Math.cos(ang), s = Math.sin(ang);
        const dx = x - ox, dy = y - oy;
        out[2 * k] = c * dx + s * dy;
        out[2 * k + 1] = -s * dx + c * dy;
      } else {
        out[2 * k] = x;
        out[2 * k + 1] = y;
      }
    }
    return out;
  }

  function lagrangePoints(): Scene['lagrange'] {
    if (!xf.rot || pairI1 < 0 || pairI2 < 0 || pairI1 >= sim.ns || pairI2 >= sim.ns) return null;
    const m1 = sim.m[pairI1], m2 = sim.m[pairI2], M = m1 + m2;
    const d = Math.hypot(sim.x[pairI2] - sim.x[pairI1], sim.y[pairI2] - sim.y[pairI1]);
    if (!(d > 0) || m2 / M < 1e-7) return null;
    const G = sim.G;
    const x1 = (-d * m2) / M, x2 = (d * m1) / M;
    const Om2 = (G * M) / (d * d * d);
    const fx = (x: number) => (-G * m1 * (x - x1)) / Math.abs(x - x1) ** 3 - (G * m2 * (x - x2)) / Math.abs(x - x2) ** 3 + Om2 * x;
    const bis = (a: number, b: number) => {
      let fa = fx(a);
      for (let k = 0; k < 80; k++) {
        const c = 0.5 * (a + b), fc = fx(c);
        if (fc > 0 === fa > 0) { a = c; fa = fc; } else b = c;
      }
      return 0.5 * (a + b);
    };
    const e = d * 1e-7;
    const L1 = bis(x1 + e, x2 - e), L2 = bis(x2 + e, x2 + 2 * d), L3 = bis(x1 - 2 * d, x1 - e);
    const phi = (x: number, y: number) => (-G * m1) / Math.hypot(x - x1, y) - (G * m2) / Math.hypot(x - x2, y) - 0.5 * Om2 * (x * x + y * y);
    const yl = (Math.sqrt(3) / 2) * d, xl = x1 + d / 2;
    return {
      pts: [{ x: L1, y: 0, name: 'L1' }, { x: L2, y: 0, name: 'L2' }, { x: L3, y: 0, name: 'L3' }, { x: xl, y: yl, name: 'L4' }, { x: xl, y: -yl, name: 'L5' }],
      phi: [phi(L1, 0), phi(L2, 0), phi(L3, 0), phi(xl, yl), phi(xl, -yl)],
      omega: Math.sqrt(Om2),
    };
  }

  function buildScene(): Scene {
    const n = sim.n;
    if (sx.length < n) {
      const c = Math.max(n, sx.length * 2, 64);
      sx = new Float32Array(c); sy = new Float32Array(c); vvx = new Float32Array(c); vvy = new Float32Array(c);
    }
    const z = cam.zoom, hw = W / 2, hh = H / 2, ccx = cam.cx, ccy = cam.cy;
    for (let i = 0; i < n; i++) {
      const dx = sim.x[i] - xf.ox, dy = sim.y[i] - xf.oy;
      const vx = xf.c * dx + xf.s * dy, vy = -xf.s * dx + xf.c * dy;
      sx[i] = (vx - ccx) * z + hw;
      sy[i] = (ccy - vy) * z + hh;
      const ux = sim.vx[i] - xfVox, uy = sim.vy[i] - xfVoy;
      let wx = xf.c * ux + xf.s * uy, wy = -xf.s * ux + xf.c * uy;
      if (xf.rot) { wx += xfOmega * vy; wy -= xfOmega * vx; }
      vvx[i] = wx;
      vvy[i] = wy;
    }
    const selIdx = selectedId ? sim.indexOf(selectedId) : -1;
    if (selectedId && selIdx < 0) { selectedId = 0; resetTrackers(); }
    const folIdx = followId ? sim.indexOf(followId) : -1;
    let osc: Scene['osc'] = null;
    let card: Scene['card'] = null;
    if (selIdx >= 0) {
      const a = findAttractor(sim, selIdx, selAttr);
      if (a.ok) {
        const [rx, ry, rvx, rvy] = relState(selIdx, a);
        const mu = sim.G * (a.M + sim.m[selIdx]);
        elementsFromState(rx, ry, rvx, rvy, mu, els);
        const [fx, fy] = toView(a.x, a.y);
        const [ex, ey] = rotV(Math.cos(els.omega), Math.sin(els.omega));
        osc = { fx, fy, a: els.a, e: els.e, w: Math.atan2(ey, ex), bound: els.bound, q: els.q, Q: els.Q, p: (els.h * els.h) / mu };
        const m = sim.m[selIdx];
        const massTxt = m <= 0 ? 'test particle' : m < 0.003 ? `${fmt(m / MEARTH, 3)} M⊕` : `${fmt(m, 4)} M☉`;
        const rows: [string, string][] = [
          ['mass', massTxt],
          ['orbits', attrName(a)],
          ['a  semi-major axis', els.bound ? `${fmt(els.a, 5)} AU` : '∞ (unbound)'],
          ['e  eccentricity', els.e.toFixed(5)],
          ['T  period', els.bound ? (els.T < 1 ? `${fmt(els.T, 5)} yr · ${fmt(els.T * 365.25, 4)} d` : `${fmt(els.T, 5)} yr`) : '—'],
          ['q  periapsis', `${fmt(els.q, 4)} AU`],
          ['Q  apoapsis', els.bound ? `${fmt(els.Q, 4)} AU` : '—'],
          ['r  distance', `${fmt(els.r, 4)} AU`],
          ['v  speed (rel.)', `${fmt(els.v, 4)} AU/yr · ${fmt(els.v * KMS_PER_AUYR, 3)} km/s`],
          ['ε  specific energy', `${fmt(els.eps, 4)} ${els.eps < 0 ? '(bound)' : '(escaping)'}`],
        ];
        const foot: string[] = [];
        if (peri && peri.id === selectedId && peri.pts.length >= 3) {
          const pts = peri.pts;
          const per = (pts[pts.length - 1].ang - pts[0].ang) / (pts.length - 1);
          foot.push(`ϖ advance, measured: ${per >= 0 ? '+' : '−'}${fmt(Math.abs((per * 180) / Math.PI), 4)}°/orbit (${pts.length - 1} orbits)`);
          if (sim.grActive && els.bound) {
            const th = (sim.grFactor * 6 * Math.PI * mu) / (C_AU * C_AU * els.a * (1 - els.e * els.e));
            foot.push(`1PN theory f·6πGM/[c²a(1−e²)]: +${fmt((th * 180) / Math.PI, 4)}°/orbit`);
          }
        }
        if (wedge && wedge.id === selectedId && wedge.done.length) {
          const ar = wedge.done.map((d) => d.area);
          const mean = ar.reduce((s, v) => s + v, 0) / ar.length;
          const spread = Math.max(...ar) - Math.min(...ar);
          foot.push(`Kepler II: ${ar.length} wedges of T/12, mean A = ${fmt(mean, 5)} AU²`);
          foot.push(`spread ${fmt((spread / mean) * 100, 2)} %  ·  πab/12 = ${fmt(wedge.theory, 5)} AU²`);
        }
        card = { title: bodyName(selIdx), color: sim.color[selIdx], rows, foot };
      }
    }
    let wedges: WedgeDraw[] | null = null;
    let wedgeFocus: [number, number] | null = null;
    const wd = wedge;
    if (wd && selIdx >= 0 && wd.id === selectedId && refreshAttractor(sim, wd.attr)) {
      wedgeFocus = toView(wd.attr.x, wd.attr.y);
      const conv = (pts: ArrayLike<number>): Float64Array => {
        const out = new Float64Array(pts.length);
        for (let k = 0; k < pts.length; k += 2) {
          const [vx, vy] = toView(wd.attr.x + pts[k], wd.attr.y + pts[k + 1]);
          out[k] = vx;
          out[k + 1] = vy;
        }
        return out;
      };
      const nd = wd.done.length;
      wedges = wd.done.map((d, k) => ({ pts: conv(d.pts), n: d.pts.length / 2, label: d.area.toFixed(4), odd: (nd - k) % 2 === 0, current: false }));
      const cur = conv(wd.cur);
      wedges.push({ pts: cur, n: cur.length / 2, label: '', odd: true, current: true });
    }
    let spokes: Scene['spokes'] = null;
    if (peri && selIdx >= 0 && peri.id === selectedId && peri.pts.length >= 1 && sim.gr && refreshAttractor(sim, peri.attr)) {
      const [fx, fy] = toView(peri.attr.x, peri.attr.y);
      const pts: number[] = [];
      const src = peri.pts.length > 40 ? [peri.pts[0], ...peri.pts.slice(-39)] : peri.pts;
      for (const p of src) {
        const [vx, vy] = toView(peri.attr.x + p.x, peri.attr.y + p.y);
        pts.push(vx, vy);
      }
      spokes = { fx, fy, pts };
    }
    const lagrange = lagrangePoints();
    let sling: Scene['sling'] = null, ghost: Scene['ghost'] = null, debris: Scene['debris'] = null, erase: Scene['erase'] = null;
    let grab = -1;
    if (drag && drag.mode === 'sling') {
      const spec = spawnSpec(drag.kind);
      const [vx, vy, vcirc] = slingVelocity(drag, spec.m);
      const a = drag.attr;
      const lines: string[] = [];
      const rvx = vx - (a.ok ? a.vx : 0), rvy = vy - (a.ok ? a.vy : 0);
      const vrel = Math.hypot(rvx, rvy);
      lines.push(`v = ${fmt(vrel, 3)} AU/yr  (${fmt(vrel * KMS_PER_AUYR, 3)} km/s)`);
      let horizon = 10;
      if (a.ok) {
        const rx = drag.wx - a.x, ry = drag.wy - a.y;
        const mu = sim.G * (a.M + spec.m);
        const el = elementsFromState(rx, ry, rvx, rvy, mu, newEls());
        lines.push(`v / v_circ = ${(vrel / vcirc).toFixed(3)}  about ${attrName(a)}`);
        if (el.bound) {
          lines.push(`a = ${fmt(el.a, 4)} AU   e = ${el.e.toFixed(3)}   T = ${fmt(el.T, 4)} yr`);
          horizon = Math.min(400, Math.max(1e-6, el.T * 3));
        } else {
          lines.push(`unbound: e = ${el.e.toFixed(3)}   v∞ = ${fmt(Math.sqrt(2 * Math.max(0, el.eps)) * KMS_PER_AUYR, 3)} km/s`);
          horizon = Math.min(400, (8 * el.r) / Math.max(el.v, 1e-9));
        }
      } else lines.push('no attractor: free flight');
      lines.push(Math.hypot(drag.cx - drag.sx, drag.cy - drag.sy) < 5 ? 'release now → circular orbit · or drag to aim' : 'release to launch · Esc cancels');
      pred.run(sim, { x: drag.wx, y: drag.wy, vx, vy, m: spec.m, r: spec.r }, { horizon, maxSteps: 3000, minDist: 1.5 / z, exclude: -1, rot: xf.rot });
      ghost = { pts: ghostToView(), count: pred.count, hit: pred.hit, hitName: pred.hitName, color: spec.color };
      const [v0x, v0y] = toView(drag.wx, drag.wy);
      const [s0x, s0y] = cam.toScreen(v0x, v0y);
      const rad = spec.kind === KIND.star ? 5 : spec.kind === KIND.bh ? 6 : 4;
      sling = { sx0: s0x, sy0: s0y, sx1: drag.cx, sy1: drag.cy, lines, color: spec.color, radius: rad, kind: spec.kind };
    } else if (drag && drag.mode === 'debris') {
      refreshAttractor(sim, drag.attr);
      const [ax, ay] = toView(drag.attr.x, drag.attr.y);
      const [cx, cy] = cam.toScreen(ax, ay);
      debris = { cx, cy, r1: drag.r1 * z, r2: drag.r2 * z };
    } else if (drag && drag.mode === 'grab') {
      const i = sim.indexOf(drag.id);
      if (i >= 0) {
        grab = i;
        pred.run(sim, { x: sim.x[i], y: sim.y[i], vx: sim.vx[i], vy: sim.vy[i], m: sim.m[i], r: sim.r[i] }, { horizon: grabHorizon(i), maxSteps: 3000, minDist: 1.5 / z, exclude: i < sim.ns ? i : -1, rot: xf.rot });
        ghost = { pts: ghostToView(), count: pred.count, hit: pred.hit, hitName: pred.hitName, color: sim.color[i] };
      }
    }
    if (host.tool === 'delete' && mouse) erase = { x: mouse[0], y: mouse[1], r: drag && drag.mode === 'erase' ? 18 : 14 };
    const extraLabels: { i: number; text: string }[] = [];
    if (sim.ns > 30) {
      const top: number[] = [];
      for (let i = 0; i < sim.ns; i++) {
        if (sim.name[i] || sim.kind[i] === KIND.star) continue;
        if (top.length < 5) { top.push(i); top.sort((a, b) => sim.m[b] - sim.m[a]); }
        else if (sim.m[i] > sim.m[top[4]]) { top[4] = i; top.sort((a, b) => sim.m[b] - sim.m[a]); }
      }
      for (const i of top) extraLabels.push({ i, text: `${fmt(sim.m[i] / MEARTH, 2)} M⊕` });
    }
    const d = diag;
    const com: [number, number] = d ? toView(d.cmx, d.cmy) : [0, 0];
    const tr: TrailDraw[] = bool('trails') ? Array.from(trails.values()) : [];
    return {
      sim, cam, xf, sx, sy, vvx, vvy, time: performance.now() / 1000,
      glow: bool('glow'), grid: bool('grid'), heatmap: bool('heatmap'), labels: bool('labels'),
      vectors: bool('vectors'), showCom: bool('com'),
      trails: tr, selected: selIdx, hover: hoverIdx < sim.n ? hoverIdx : -1, follow: folIdx, osc, ghost, sling, debris, erase, grab,
      wedges, wedgeFocus, spokes, lagrange, flashes, com, card, extraLabels,
      gridScale, gridMref, vecScale, accent, mouse,
    };
  }

  // ───────────────────────────────────────── the Lab object
  const lab: Lab = {
    params: PARAMS,
    tools: [
      { id: 'planet', label: 'Sling a planet', icon: icons.planet, hint: 'Press where the planet starts and drag to set its velocity (live forecast of the next orbits). A plain click gives a circular orbit. Mass: Spawn ▸ Planet mass.' },
      { id: 'star', label: 'Spawn a star', icon: icons.star, hint: 'Press and drag to launch a star (Spawn ▸ Star mass); a plain click puts it on a circular orbit about the dominant body.' },
      { id: 'bh', label: 'Spawn a black hole', icon: BH_ICON, hint: 'Press and drag to launch a black hole (Spawn ▸ Black-hole mass). Anything inside its capture radius is swallowed.' },
      { id: 'debris', label: 'Debris ring', icon: DEBRIS_ICON, hint: 'Press at the inner radius and drag to the outer radius: a ring of test particles on circular orbits about the nearest dominant mass.' },
      { id: 'grab', label: 'Grab & move', icon: icons.hand, hint: 'Drag a body to a new place; it keeps its velocity. The dashed line forecasts its new orbit while you hold it.' },
      { id: 'select', label: 'Select & inspect', icon: SELECT_ICON, hint: 'Click a body: orbital elements about its dominant attractor (a, e, T, q, Q) and its osculating ellipse. C = follow, Del = delete, Esc = clear.' },
      { id: 'follow', label: 'Follow camera', icon: FOLLOW_ICON, hint: 'Click a body to lock the camera onto it; click empty space or press Esc to release. The wheel still zooms.' },
      { id: 'delete', label: 'Delete', icon: icons.eraser, hint: 'Click a body to delete it, or drag to erase everything under the brush.' },
    ],
    presets: PRESETS,
    equations: [
      { name: 'Newtonian N-body problem (Plummer-softened)', tex: '\\ddot{\\vec r}_i = -G\\sum_{j\\neq i} m_j\\,\\frac{\\vec r_i-\\vec r_j}{\\left(|\\vec r_i-\\vec r_j|^2+\\varepsilon^2\\right)^{3/2}}', caption: 'Every body pulls every other. In astronomical units (AU, yr, M☉) Newton’s constant is exactly G = 4π².' },
      { name: 'Conserved quantities', tex: 'E=\\sum_i\\tfrac12 m_i v_i^2-\\sum_{i<j}\\frac{G m_i m_j}{\\sqrt{r_{ij}^2+\\varepsilon^2}},\\qquad L_z=\\sum_i m_i\\,(x_i v_{y,i}-y_i v_{x,i})', caption: 'The true dynamics conserve energy and angular momentum exactly, so their drift (HUD and plot) measures the integrator’s error.' },
      { name: 'Kepler’s third and second laws', tex: 'T^2=\\frac{4\\pi^2 a^3}{G(M+m)}=\\frac{a^3}{M+m}\\;[\\text{yr, AU, }M_\\odot],\\qquad \\frac{dA}{dt}=\\frac{L}{2\\mu}', caption: 'The period depends only on the semi-major axis. The radius vector sweeps equal areas in equal times because angular momentum is conserved.' },
      { name: 'Osculating orbital elements', tex: '\\varepsilon=\\tfrac12 v^2-\\frac{\\mu}{r}=-\\frac{\\mu}{2a},\\quad \\vec e=\\frac{(v^2-\\mu/r)\\,\\vec r-(\\vec r\\cdot\\vec v)\\,\\vec v}{\\mu},\\quad q=a(1-e)', caption: 'The Kepler ellipse a body would follow if every other force vanished now (μ = G(M+m) about the dominant attractor).' },
      { name: 'Yoshida 4th-order symplectic integrator', tex: '\\Psi^{[4]}_h=\\Psi^{[2]}_{w_1h}\\circ\\Psi^{[2]}_{w_0h}\\circ\\Psi^{[2]}_{w_1h},\\quad w_1=\\frac{1}{2-2^{1/3}},\\; w_0=-\\frac{2^{1/3}}{2-2^{1/3}}', caption: 'Three leapfrog (drift–kick–drift) steps, the middle one backwards in time. A symplectic map conserves a nearby “shadow” Hamiltonian, so the energy error stays bounded instead of growing.' },
      { name: 'First post-Newtonian correction', tex: '\\vec a_{\\rm 1PN}=\\frac{GM}{c^2r^3}\\Big[\\Big(\\frac{4GM}{r}-v^2\\Big)\\vec r+4(\\vec r\\cdot\\vec v)\\,\\vec v\\Big],\\qquad \\Delta\\varpi=\\frac{6\\pi GM}{c^2a(1-e^2)}', caption: 'Schwarzschild geodesics to order (v/c)². Orbits no longer close and the periapsis advances (43″ per century for Mercury).' },
      { name: 'Co-rotating frame', tex: '\\Phi_{\\rm eff}=-\\frac{GM_1}{r_1}-\\frac{GM_2}{r_2}-\\tfrac12\\Omega^2 r^2,\\qquad \\Omega^2=\\frac{G(M_1+M_2)}{d^3}', caption: 'The stationary points of Φ_eff are the five Lagrange points. L4 and L5 are maxima, stabilised by the Coriolis force when M₂/M₁ < 0.0385.' },
      { name: 'Barnes–Hut opening criterion', tex: '\\frac{s}{d}<\\theta\\;\\Rightarrow\\;\\text{use the cell’s total mass at its centre of mass}', caption: 'A quadtree cell of size s seen from distance d is replaced by a single point mass, so the cost is O(N log N) instead of O(N²).' },
    ],
    about: `<p><b>What is simulated.</b> The full Newtonian N-body problem in astronomical units (AU, years, solar masses, so <i>G</i> = 4π²). Massive bodies attract each other pairwise, by direct summation or, above ~400 bodies, through a Barnes–Hut quadtree. Thousands of massless test particles (asteroids, galaxy stars, debris) feel the massive bodies but exert nothing. Collisions can merge (conserving mass, momentum and angular momentum, with the radius set by volume), bounce elastically, or pass through. An optional 1PN term adds the leading general-relativistic correction.</p>
<p><b>How it is integrated.</b> All massive bodies share one step <i>h</i> = η·min√(r³/GM), the shortest close-encounter timescale, rounded down to a power of two so that it rarely changes; this keeps the symplectic schemes symplectic between changes. Each test particle gets its own 2<sup>k</sup> sub-steps, using cubic-Hermite interpolation of the massive bodies’ trajectories, so a dust grain grazing Jupiter never slows the solar system down. The default Yoshida 4th-order scheme keeps |ΔE/E| near 10⁻¹⁰ for the Earth over a century. The plot colours the energy error by the integrator in use, so switching live shows the difference at once. Work per frame is capped. When the cap is reached the clock slows down instead of the physics degrading, and the HUD turns amber.</p>
<p><b>Approximations.</b> The motion is 2-D. For collisions, the radii of spawned bodies are exaggerated ×10 (planets) and ×5 (stars), and planetesimal radii are inflated so that accretion happens within decades. The 1PN term uses the test-particle form between each pair and can be exaggerated by a factor <i>f</i>. The reported energy includes the 1PN energy, leaving an O(<i>f</i>²/c⁴) residual. The curvature grid visualises the potential; it is not a metric.</p>
<p><b>Try this.</b></p><ul>
<li>Solar System: switch the integrator to <i>Explicit Euler</i> and raise η to 0.1. Mercury spirals outwards and the energy plot turns red and climbs. RK4 drifts slowly, while Yoshida stays flat.</li>
<li>Sling a planet near Jupiter and watch the forecast flip from bound to unbound as you aim it behind the planet (a gravity assist).</li>
<li>Drop a 30 M☉ black hole through the asteroid belt, or spawn a debris ring around a planet just outside its Hill sphere.</li>
<li>Trojans: untick <i>Co-rotating frame</i> to see the swarms sweep round with Jupiter, then raise the G multiplier.</li></ul>`,

    mount(h) {
      host = h;
      accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#a78bfa';
      host.container.append(R.canvas);
      R.canvas.style.touchAction = 'none';
      detachCam = cam.attach(R.canvas, {
        pan: 'middle-right', wheel: false, minZoom: 0.02, maxZoom: 1e9,
        onChange: () => {
          zoomTarget = cam.zoom;
          if (followId) { followId = 0; host.setStatus(null); }
        },
      });
      R.canvas.addEventListener('pointerdown', onDown);
      R.canvas.addEventListener('pointermove', onMove);
      R.canvas.addEventListener('pointerup', onUp);
      R.canvas.addEventListener('pointercancel', onUp);
      R.canvas.addEventListener('pointerleave', onLeave);
      R.canvas.addEventListener('wheel', onWheel, { passive: false });
      energyPlot = host.createPlot({
        title: 'Energy error log₁₀|ΔE/E₀| (colour = integrator)', type: 'xy', height: 130, xLabel: 'yr',
        series: [
          { name: 'Yoshida', color: '#a78bfa' },
          { name: 'Leapfrog', color: '#4ade80' },
          { name: 'RK4', color: '#fbbf24' },
          { name: 'Euler', color: '#f87171' },
          { name: '|ΔL/L₀|', color: '#94a3b8', dashed: true },
        ],
      });
      distPlot = host.createPlot({
        title: 'Selected body: distance to attractor', type: 'line', height: 110, xLabel: 'yr', yLabel: 'AU', maxPoints: 600,
        series: [
          { name: 'r', color: '#67e8f9' },
          { name: 'q', color: '#a78bfa', dashed: true },
          { name: 'Q', color: '#f0abfc', dashed: true },
        ],
      });
      applyPhysics();
    },

    unmount() {
      detachCam();
      R.canvas.removeEventListener('pointerdown', onDown);
      R.canvas.removeEventListener('pointermove', onMove);
      R.canvas.removeEventListener('pointerup', onUp);
      R.canvas.removeEventListener('pointercancel', onUp);
      R.canvas.removeEventListener('pointerleave', onLeave);
      R.canvas.removeEventListener('wheel', onWheel);
    },

    resize(w, h, dpr) {
      W = Math.max(1, w);
      H = Math.max(1, h);
      R.resize(W, H, dpr);
      cam.setViewport(W, H);
    },

    update(dt) {
      if (!(dt > 0)) return;
      const speed = num('speed');
      if (bool('slowmo')) {
        const t = tauImportant();
        const target = Number.isFinite(t) && tauRef > 0 ? Math.min(1, Math.max(0.025, Math.pow(t / tauRef, 3))) : 1;
        slow += (target - slow) * Math.min(1, realDt * (target < slow ? 10 : 2.5));
      } else slow = 1;
      const target = dt * speed * slow;
      acc += target;
      const hcap = pow2floor(Math.max(target, 1e-14));
      const t0 = performance.now();
      let steps = 0;
      throttled = false;
      let selIdx = selectedId ? sim.indexOf(selectedId) : -1;
      ensureTrackers(selIdx);
      while (acc > 0) {
        const h = sim.suggestStep(hcap);
        if (h > acc) break;
        const nBefore = sim.n;
        sim.step(h);
        acc -= h;
        steps++;
        if (sim.n !== nBefore && selectedId) selIdx = sim.indexOf(selectedId);
        stepHooks(selIdx);
        if (performance.now() - t0 > BUDGET_MS) {
          if (acc > h) throttled = true;
          acc = Math.min(acc, h);
          break;
        }
      }
      stepsLast = steps;
      if (drag && drag.mode === 'grab' && mouse) {
        const i = sim.indexOf(drag.id);
        if (i >= 0) {
          const [wx, wy] = worldAt(mouse[0], mouse[1]);
          sim.x[i] = wx + drag.ox;
          sim.y[i] = wy + drag.oy;
        }
      }
      sampleTimer += realDt;
      distTimer += realDt;
      if (sampleTimer >= sampleEvery) {
        sampleTimer = 0;
        diag = sim.diagnostics(diag ?? undefined);
        diagAt = performance.now();
        pushSamples();
      }
      if (distTimer >= 1 / 12 && selIdx >= 0 && selIdx < sim.n && distPlot) {
        distTimer = 0;
        const a = findAttractor(sim, selIdx, newAttractor());
        if (a.ok) {
          const [rx, ry, rvx, rvy] = relState(selIdx, a);
          const el = elementsFromState(rx, ry, rvx, rvy, sim.G * (a.M + sim.m[selIdx]), newEls());
          distPlot.push(sim.t, [el.r, el.q, el.bound && el.Q < 50 * el.r ? el.Q : NaN]);
        }
      }
    },

    render() {
      const now = performance.now();
      realDt = Math.min(0.1, Math.max(0.001, (now - lastReal) / 1000));
      lastReal = now;
      if (W < 2 || H < 2) return;
      updateFrame();
      if (followId) {
        const i = sim.indexOf(followId);
        if (i < 0) { followId = 0; host.setStatus(null); host.toast('The followed body is gone'); }
        else {
          const [vx, vy] = toView(sim.x[i], sim.y[i]);
          const k = 1 - Math.exp(-realDt * 9);
          cam.cx += (vx - cam.cx) * k;
          cam.cy += (vy - cam.cy) * k;
        }
      }
      const lz = Math.log(zoomTarget / cam.zoom);
      if (Math.abs(lz) > 1e-4) {
        const f = Math.exp(lz * (1 - Math.exp(-realDt * 14)));
        const anchor: [number, number] = followId ? [W / 2, H / 2] : zoomAnchor;
        cam.zoomAt(f, anchor[0], anchor[1], 0.02, 1e9);
      }
      for (const f of flashes) f.age += realDt;
      if (flashes.length && flashes[0].age > 1.2) flashes = flashes.filter((f) => f.age < 1.2);
      if (trails.size) {
        const alive = new Set<number>();
        for (let i = 0; i < sim.n; i++) if (sim.flags[i] & FLAG.trail) alive.add(sim.id[i]);
        for (const id of trails.keys()) if (!alive.has(id)) trails.delete(id);
      }
      if (!diag || now - diagAt > 250) {
        diag = sim.diagnostics(diag ?? undefined);
        diagAt = now;
      }
      R.draw(buildScene());
      flushEnergyPlot();
    },

    onParam(key, value) {
      switch (key) {
        case 'integrator': case 'eta': case 'theta': case 'collisions':
          applyPhysics();
          break;
        case 'softening': case 'gr': case 'grFactor': case 'gmult':
          applyPhysics();
          afterEdit();
          if (key === 'gr' || key === 'grFactor') peri = null;
          break;
        case 'rotframe': {
          const [wx, wy] = toWorld(cam.cx, cam.cy);
          updateFrame();
          const [vx, vy] = toView(wx, wy);
          cam.cx = vx;
          cam.cy = vy;
          trails.clear();
          break;
        }
        case 'trailLen': {
          const cap = Math.max(10, Math.round(Number(value)));
          for (const t of trails.values()) t.resize(cap);
          break;
        }
        case 'wedges':
          wedge = null;
          if (value && !selectedId) host.toast('Select a body to draw its equal-area wedges');
          break;
        case 'trails':
          if (!value) trails.clear();
          break;
        case 'clearTrails':
          trails.clear();
          break;
        case 'rebase':
          rebaseline();
          samples.length = 0;
          sampleEvery = 0.1;
          energyPlot?.clear();
          plotDirty = true;
          break;
        case 'galaxyStars': case 'galaxySG':
          host.toast('Applied when the Galaxy collision preset is (re)loaded');
          break;
      }
    },

    onTool() {
      if (drag && drag.mode === 'grab') {
        const i = sim.indexOf(drag.id);
        if (i >= 0) sim.flags[i] &= ~FLAG.pinned;
      }
      drag = null;
    },

    loadPreset(id) {
      loadPreset(id);
    },

    reset() {
      loadPreset(preset);
    },

    readouts(): Readout[] {
      const d = diag ?? sim.diagnostics();
      const Eref = E0 + sim.eOffset, Lref = L0 + sim.lOffset;
      const dE = Eref !== 0 ? (d.E - Eref) / Math.abs(Eref) : 0;
      const dL = Math.abs(Lref) > 1e-300 ? (d.L - Lref) / Math.abs(Lref) : 0;
      const sev = (v: number) => (Math.abs(v) < 1e-6 ? '#86efac' : Math.abs(v) < 1e-3 ? '#fde68a' : '#fca5a5');
      const sgn = (v: number) => (v >= 0 ? '+' : '−') + fmt(Math.abs(v), 2);
      const solver = `${INTEG_NAME[INTEG_INDEX[sim.integrator] ?? 0]} · ${sim.useBH ? `Barnes–Hut θ ${sim.theta}` : 'direct N²'}`;
      const eff = num('speed') * slow;
      return [
        { label: 'Bodies', value: `${sim.ns}${sim.n > sim.ns ? ` + ${sim.n - sim.ns} test` : ''}` },
        { label: 'Energy E', value: fmt(d.E, 5), unit: 'M☉AU²/yr²' },
        { label: 'ΔE / E₀', value: sgn(dE), color: sev(dE) },
        { label: 'Ang. mom. L', value: fmt(d.L, 5), unit: 'M☉AU²/yr' },
        { label: 'ΔL / L₀', value: sgn(dL), color: sev(dL) },
        { label: '|v_cm|', value: fmt(d.vcm, 3), unit: 'AU/yr' },
        { label: 'Step h', value: `${fmt(sim.lastH, 3)} yr ×${stepsLast}`, color: throttled ? '#fbbf24' : undefined },
        { label: 'Clock rate', value: `${fmt(eff, 3)} yr/s${slow < 0.98 ? ' slow-mo' : ''}${throttled ? ' (capped)' : ''}`, color: throttled || slow < 0.98 ? '#fbbf24' : undefined },
        { label: 'Solver', value: solver },
      ];
    },

    clock() {
      const t = sim.t;
      if (t < 0.1) return `t = ${(t * 365.25).toFixed(2)} d`;
      return `t = ${t < 1000 ? t.toFixed(3) : fmt(t, 5)} yr`;
    },

    onKey(e) {
      if (e.key === 'Escape') {
        if (drag) {
          if (drag.mode === 'grab') {
            const i = sim.indexOf(drag.id);
            if (i >= 0) sim.flags[i] &= ~FLAG.pinned;
          }
          drag = null;
        } else if (followId) { followId = 0; host.setStatus(null); }
        else if (selectedId) { selectedId = 0; resetTrackers(); }
        return true;
      }
      if ((e.key === 'c' || e.key === 'C') && selectedId) {
        followId = followId === selectedId ? 0 : selectedId;
        const i = sim.indexOf(selectedId);
        host.setStatus(followId ? `<b>Following ${bodyName(i)}</b> — Esc or right-drag to release` : null);
        return true;
      }
      if ((e.key === 'Delete' || e.key === 'Backspace') && selectedId) {
        const i = sim.indexOf(selectedId);
        if (i >= 0) {
          sim.remove(i);
          afterEdit();
        }
        selectedId = 0;
        resetTrackers();
        return true;
      }
      return false;
    },
  };
  return lab;
}
