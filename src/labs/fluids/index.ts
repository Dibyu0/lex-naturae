/**
 * FLUID DYNAMICS — incompressible Navier–Stokes on the GPU.
 * Staggered MAC grid, MacCormack/BFECC advection, implicit viscosity,
 * warm-started pressure projection, no-slip obstacles, Boussinesq buoyancy.
 */
import { Camera2D } from '../../core/camera';
import { glCaps, type GLCaps } from '../../core/gl';
import { icons } from '../../core/icons';
import { fmt } from '../../core/math';
import type { Lab, LabHost, Plot, Readout } from '../../core/types';
import { FreqEstimator, GHIA_U, GHIA_Y, strouhalWilliamson } from './analysis';
import { heatEmitter, hsv, makeFields, PRESETS, type Setup } from './presets';
import { airfoilOutline, sdShape, shapeFrontal, type Shape } from './shapes';
import { FluidGPU, type Emitter, type StatsResult, type StepParams } from './solver';

const MODES = ['dye', 'vorticity', 'pressure', 'speed', 'temperature', 'streaks'];
const MODE_LABEL: Record<string, string> = {
  dye: 'Dye',
  vorticity: 'Vorticity ω',
  pressure: 'Pressure',
  speed: 'Speed |u|',
  temperature: 'Temperature',
  streaks: 'Streamlines (tracers)',
};
const PR = 0.71;

interface EmitterSlot {
  e: Emitter;
  ax: number;
  ay: number;
  user: boolean;
  jx: number;
  jy: number;
}

type Drag =
  | { kind: 'none' }
  | { kind: 'stroke'; tool: 'stir' | 'dye'; ax: number; ay: number; cx: number; cy: number; lastT: number; hue: number; vx: number; vy: number }
  | { kind: 'paint'; erase: boolean; lx: number; ly: number }
  | { kind: 'cyl'; cx: number; cy: number; r: number }
  | { kind: 'foil'; x: number; y: number; c: number }
  | { kind: 'emitter'; slot: EmitterSlot; created: boolean; moved: boolean; ox: number; oy: number }
  | { kind: 'probe' };

// JS mirrors of the GLSL colormaps (for the legend)
const sstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const mix3 = (a: number[], b: number[], t: number) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
function divergeJS(t: number) {
  const a = Math.abs(t);
  const lo = [0.025, 0.032, 0.05];
  if (t < 0) {
    let c = mix3(lo, [0.05, 0.32, 0.85], sstep(0, 0.45, a));
    c = mix3(c, [0.35, 0.78, 1.0], sstep(0.4, 0.8, a));
    return mix3(c, [0.9, 0.98, 1.0], sstep(0.8, 1.0, a));
  }
  let c = mix3(lo, [0.8, 0.15, 0.08], sstep(0, 0.45, a));
  c = mix3(c, [1.0, 0.58, 0.15], sstep(0.4, 0.8, a));
  return mix3(c, [1.0, 0.95, 0.75], sstep(0.8, 1.0, a));
}
function icefireJS(t: number) {
  const a = Math.abs(t);
  const lo = [0.03, 0.03, 0.05];
  if (t < 0) {
    let c = mix3(lo, [0.08, 0.15, 0.55], sstep(0, 0.35, a));
    c = mix3(c, [0.15, 0.6, 0.95], sstep(0.3, 0.7, a));
    return mix3(c, [0.85, 0.97, 1.0], sstep(0.7, 1.0, a));
  }
  let c = mix3(lo, [0.5, 0.05, 0.08], sstep(0, 0.35, a));
  c = mix3(c, [0.98, 0.4, 0.06], sstep(0.3, 0.7, a));
  return mix3(c, [1.0, 0.93, 0.6], sstep(0.7, 1.0, a));
}
function infernoJS(t: number) {
  t = Math.min(1, Math.max(0, t));
  const c = [
    [0.0002, 0.0016, -0.0194], [0.1065, 0.5639, 3.9327], [11.6024, -3.9728, -15.9423], [-41.7039, 17.4363, 44.3541],
    [77.1629, -33.4023, -81.8073], [-71.3194, 32.6261, 73.2095], [25.1311, -12.2426, -23.0703],
  ];
  const out = [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    let v = c[6][k];
    for (let i = 5; i >= 0; i--) v = c[i][k] + t * v;
    out[k] = Math.min(1, Math.max(0, v));
  }
  return out;
}
const css = (c: number[]) => `rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)})`;

export default function createLab(): Lab {
  let host: LabHost;
  let canvas: HTMLCanvasElement;
  let overlay: HTMLCanvasElement;
  let ctx: CanvasRenderingContext2D;
  let gl: WebGL2RenderingContext | null = null;
  let caps: GLCaps | null = null;
  let solver: FluidGPU | null = null;
  let failMsg = '';
  let lost = false;
  let cssW = 1, cssH = 1, dpr = 1;
  const cam = new Camera2D({ flipY: true });
  let detachCam: () => void = () => {};
  let accent: [number, number, number] = [0.38, 0.65, 0.98];
  let accentCss = '#60a5fa';

  // experiment state
  let presetId = PRESETS[0].id;
  let setup: Setup | null = null;
  let shapes: Shape[] = [];
  let bodyIdx = -1;
  let airfoilIdx = -1;
  let lref = 0.1;
  let lname = 'D';
  let slots: EmitterSlot[] = [];
  let probe: [number, number] | null = null;
  let probeVals: Float32Array | null = null;
  let stats: StatsResult | null = null;
  let maxUs = 0.5;
  let vortScale = 10;
  let pScale = 0.5;
  let thermalOn = false;
  let obstaclesDirty = false;

  // time keeping
  let t = 0;
  let acc = 0;
  let budget = 4;
  let hitCap = false;
  let frameAcc = 0;
  let frameN = 0;
  let lastReal = 0;
  let stepsWin = 0;
  let stepsPerSec = 0;
  let stepsT0 = 0;
  let prerollLeft = 0;
  let prerollStart = 0;
  let prerollBudget = 8;
  let frameMs = 16.7;
  let slowSeconds = 0;
  let autoDowngraded = false;
  let gpuName = '';
  let statsTimer = 0;
  let profileTimer = 0;
  let plotTimer = 0;
  let forceTimer = 0;
  let rebuildAt = 0;
  let pendingGrid: [number, number] | null = null;

  // instruments
  const freqProbe = new FreqEstimator(16);
  const freqLift = new FreqEstimator(16);
  let probePlot: Plot | null = null;
  let forcePlot: Plot | null = null;
  let kePlot: Plot | null = null;
  let profilePlot: Plot | null = null;
  let cd = NaN, cl = NaN;

  // interaction
  let drag: Drag = { kind: 'none' };
  let hover: [number, number] | null = null;
  let pid = -1;

  const num = (k: string) => Number(host.params[k]);
  const str = (k: string) => String(host.params[k]);
  const bool = (k: string) => !!host.params[k];

  const isTunnel = () => setup?.bc.left === 2;
  const isCavity = () => setup?.bc.top === 5;
  const Ubc = () => (isTunnel() || isCavity() ? num('U') : 0);
  const Uchar = () => Math.max(Ubc(), setup?.uref ?? 0.5, 1e-3);

  // ───────────────────────────────────────── grid & solver lifecycle
  function gridFor(w: number, h: number): [number, number] {
    const Q = Number(host.params.quality) || 256;
    const aspect = Math.min(3.2, Math.max(0.6, w / Math.max(1, h)));
    if (aspect >= 1) return [Math.max(16, Math.round((Q * aspect) / 2) * 2), Q];
    return [Q - (Q % 2), Math.max(16, Math.round(Q / aspect))];
  }

  function buildSolver(nx: number, ny: number) {
    if (!gl || !caps) return;
    if (solver) {
      solver.dispose();
      solver = null;
    }
    try {
      solver = new FluidGPU(gl, caps, nx, ny);
      solver.setParticleCount(wantParticles());
      failMsg = '';
    } catch (e) {
      console.error(e);
      failMsg = 'GPU solver could not be created: ' + (e instanceof Error ? e.message.split('\n')[0] : String(e));
      solver = null;
    }
    fitCamera();
  }

  function fitCamera() {
    cam.setViewport(cssW, cssH);
    const W = solver ? solver.width : cssW / cssH;
    cam.fit(0, 0, W, 1, 0);
    const z = cam.zoom;
    detachCam();
    detachCam = cam.attach(canvas, { pan: 'middle-right', minZoom: z * 0.9, maxZoom: z * 14 });
  }

  function wantParticles() {
    return bool('particles') || str('display') === 'streaks' ? Number(host.params.pcount) || 32768 : 0;
  }

  function syncParticles() {
    if (!solver) return;
    const want = wantParticles();
    if (want !== solver.particleCount) solver.setParticleCount(want);
  }

  // ───────────────────────────────────────── presets
  function loadPreset(id: string) {
    presetId = id;
    drag = { kind: 'none' };
    if (!solver) return;
    const def = PRESETS.find((p) => p.id === id) ?? PRESETS[0];
    const nx = solver.nx, ny = solver.ny;
    const W = solver.width;
    const s = def.build(W, nx, ny);
    setup = s;
    for (const [k, v] of Object.entries(s.params)) host.setParam(k, v, true);
    syncParticles();
    shapes = s.shapes.map((x) => ({ ...x }));
    bodyIdx = s.body;
    airfoilIdx = s.airfoil;
    lref = s.lref;
    lname = s.lname;
    slots = s.emitters.map((e) => ({ e: { ...e }, ax: e.x, ay: e.y, user: false, jx: 0, jy: 0 }));
    probe = s.probe ? [s.probe[0], s.probe[1]] : null;
    probeVals = null;
    thermalOn = s.thermal;
    stats = null;
    maxUs = Math.max(0.3, s.uref);
    vortScale = 8;
    pScale = 0.5;
    cd = cl = NaN;
    freqProbe.clear();
    freqLift.clear();
    t = 0;
    acc = 0;

    solver.clearAll();
    solver.inU = Ubc();
    solver.lidU = isCavity() ? num('U') : 0;
    solver.setBC(s.bc);
    solver.inflow = { pattern: s.inflow.pattern, spacing: s.inflow.spacing, splitY: s.inflow.splitY / solver.dx, amp: s.inflow.amp };
    solver.thermalWalls = s.thermalWalls;
    solver.thermalOn = thermalOn;
    solver.setShapes(shapes);
    const f = makeFields(nx, ny);
    s.init(f);
    solver.uploadVel(f.vel);
    solver.uploadDye(f.dye);
    solver.uploadTS(f.ts);
    solver.setBC(s.bc); // re-applies flags + velocity BCs to the uploaded field
    pushEmitters();
    prerollLeft = s.preroll;
    prerollStart = performance.now();
    if (prerollLeft > 0) host.setStatus('<b>Spinning up</b> — fast-forwarding the flow to a developed state…');
    else host.setStatus(null);
    setupPlots();
  }

  function setupPlots() {
    for (const p of [forcePlot, kePlot, profilePlot]) p?.remove();
    forcePlot = kePlot = profilePlot = null;
    probePlot?.clear();
    if (!setup) return;
    if (setup.kind === 'tunnel') {
      forcePlot = host.createPlot({
        title: 'Force coefficients',
        type: 'line',
        series: [
          { name: 'C_D', color: '#f472b6' },
          { name: 'C_L', color: '#4ade80' },
        ],
        maxPoints: 700,
        height: 110,
      });
    }
    if (setup.kind === 'cavity') {
      profilePlot = host.createPlot({
        title: 'Centre-line u/U vs y/L',
        type: 'xy',
        series: [
          { name: 'simulation', color: '#60a5fa' },
          { name: 'Ghia et al.', color: '#fbbf24', points: true },
        ],
        xLabel: 'u/U',
        yLabel: 'y/L',
        xMin: -0.6,
        xMax: 1.05,
        yMin: 0,
        yMax: 1,
        height: 150,
      });
      updateGhia();
    }
    kePlot = host.createPlot({ title: 'Kinetic energy', type: 'line', series: [{ name: 'E_k', color: '#a78bfa' }], yLabel: 'J/m', maxPoints: 500, height: 90 });
  }

  function updateGhia() {
    if (!profilePlot) return;
    const re = (num('U') * lref) / Math.max(num('nu'), 1e-12);
    const keys = [100, 400, 1000];
    const k = keys.reduce((a, b) => (Math.abs(Math.log(b / re)) < Math.abs(Math.log(a / re)) ? b : a));
    profilePlot.setTitle(`Centre-line u/U vs y/L — Ghia Re = ${k} ●`);
    profilePlot.setSeries(1, GHIA_U[k], GHIA_Y);
  }

  function pushEmitters() {
    if (!solver) return;
    solver.emitters = slots.map((s) => ({ ...s.e, x: s.ax + s.jx, y: s.ay + s.jy }));
    solver.thermalOn = thermalOn;
  }

  // ───────────────────────────────────────── physics parameters
  function stepParams(): StepParams {
    const nu = num('nu');
    return {
      nu,
      kappa: thermalOn ? nu / PR : 0,
      eps: num('eps'),
      g: num('g'),
      beta: num('beta'),
      drho: num('drho'),
      dyeDiss: num('dyeDiss'),
      cool: num('cool'),
      scheme: str('scheme') === 'sl' ? 0 : str('scheme') === 'bfecc' ? 2 : 1,
      iters: Math.round(num('iters')),
      rbsor: str('solver') === 'rbsor',
      inU: isTunnel() ? num('U') : 0,
      lidU: isCavity() ? num('U') : 0,
    };
  }

  function timestep(): number {
    if (!solver) return 0.01;
    const uc = Math.max(Ubc(), 0.85 * maxUs, 0.3);
    return Math.min(0.02, (1.0 * solver.dx) / uc);
  }

  // ───────────────────────────────────────── user forcing (per sub-step)
  function applyStroke(h: number, frac0: number, frac1: number) {
    if (!solver || drag.kind !== 'stroke') return;
    const d = drag;
    const s = 1 / solver.dx;
    const ax = d.ax + (d.cx - d.ax) * frac0, ay = d.ay + (d.cy - d.ay) * frac0;
    const bx = d.ax + (d.cx - d.ax) * frac1, by = d.ay + (d.cy - d.ay) * frac1;
    const r = num('brush') * s * 0.75;
    if (d.tool === 'stir') solver.splatVelocity(ax * s, ay * s, bx * s, by * s, r, d.vx, d.vy, 1 - Math.exp(-h / 0.025));
    const col = hsv(d.hue, 0.82, 1);
    solver.splatDye(ax * s, ay * s, bx * s, by * s, r * (d.tool === 'dye' ? 1.0 : 0.8), col, (d.tool === 'dye' ? 7 : 5) * h);
  }

  // ───────────────────────────────────────── async measurements
  function onStats(s: StatsResult) {
    if (!Number.isFinite(s.maxU) || s.maxU > 200) {
      host.toast('Solver diverged — velocity reset');
      solver?.clearVelocity();
      return;
    }
    stats = s;
    maxUs = maxUs * 0.6 + Math.max(s.maxU, 0.05) * 0.4;
    const area = Math.max(s.fluidArea, 1e-6);
    const wrms = Math.sqrt(s.enstrophy / area);
    vortScale = vortScale * 0.7 + Math.max(4 * wrms, 0.5) * 0.3;
    pScale = pScale * 0.7 + Math.max(3 * s.pRms, 1e-4) * 0.3;
    kePlot?.push(t, [s.ke]);
  }

  function onForces(fx: number, fy: number, simT: number) {
    if (bodyIdx < 0 || bodyIdx >= shapes.length) return;
    const U = num('U');
    const L = shapeFrontal(shapes[bodyIdx]);
    const q = 0.5 * U * U * L;
    if (q <= 1e-9 || !Number.isFinite(fx)) return;
    cd = fx / q;
    cl = fy / q;
    freqLift.push(simT, cl);
    if (forcePlot && (simT - forceTimer > 1 / 30 || simT < forceTimer)) {
      forceTimer = simT;
      forcePlot.push(simT, [cd, cl]);
    }
  }

  function onProbe(d: Float32Array, simT: number) {
    probeVals = d;
    freqProbe.push(simT, d[1]);
  }

  // ───────────────────────────────────────── pointer interaction
  const worldAt = (e: PointerEvent): [number, number] => {
    const r = canvas.getBoundingClientRect();
    return cam.toWorld(e.clientX - r.left, e.clientY - r.top);
  };

  function findSlot(x: number, y: number): EmitterSlot | null {
    let best: EmitterSlot | null = null;
    let bd = Infinity;
    const tol = Math.max(cam.px(16), 0.02);
    for (const s of slots) {
      if (s.e.kind > 1) continue;
      const d = Math.hypot(s.ax - x, s.ay - y);
      if (d < tol && d < bd) {
        bd = d;
        best = s;
      }
    }
    return best;
  }

  function addShape(sh: Shape): number {
    if (shapes.length >= 16) {
      host.toast('Too many shapes — erase some first');
      return -1;
    }
    shapes.push(sh);
    solver?.setShapes(shapes);
    return shapes.length - 1;
  }

  function eraseShapes(x: number, y: number, r: number) {
    const before = shapes.length;
    const keep: Shape[] = [];
    let newBody = -1, newFoil = -1;
    shapes.forEach((s, i) => {
      if (sdShape(s, x, y) < r) return;
      if (i === bodyIdx) newBody = keep.length;
      if (i === airfoilIdx) newFoil = keep.length;
      keep.push(s);
    });
    if (keep.length !== before) {
      shapes = keep;
      bodyIdx = newBody;
      airfoilIdx = newFoil;
      solver?.setShapes(shapes);
    }
  }

  function onDown(e: PointerEvent) {
    if (e.button !== 0 || !solver) return;
    const [x, y] = worldAt(e);
    pid = e.pointerId;
    canvas.setPointerCapture(e.pointerId);
    const tool = host.tool;
    const now = performance.now();
    switch (tool) {
      case 'stir':
      case 'dye':
        drag = { kind: 'stroke', tool, ax: x, ay: y, cx: x, cy: y, lastT: now, hue: (now * 0.00007) % 1, vx: 0, vy: 0 };
        break;
      case 'heat':
      case 'cold': {
        const hit = findSlot(x, y);
        if (hit) drag = { kind: 'emitter', slot: hit, created: false, moved: false, ox: x - hit.ax, oy: y - hit.ay };
        else {
          if (slots.length >= 8) {
            host.toast('At most 8 sources — click one to remove it');
            drag = { kind: 'none' };
            break;
          }
          const em = heatEmitter(x, y, Math.max(0.012, num('brush') * 0.4), tool === 'heat');
          const slot: EmitterSlot = { e: em, ax: x, ay: y, user: true, jx: 0, jy: 0 };
          slots.push(slot);
          if (!thermalOn) {
            thermalOn = true;
            solver.clearThermal();
          }
          pushEmitters();
          drag = { kind: 'emitter', slot, created: true, moved: false, ox: 0, oy: 0 };
        }
        break;
      }
      case 'brush':
      case 'eraser': {
        const erase = tool === 'eraser';
        solver.paintStroke(x, y, x, y, num('brush'), erase);
        if (erase) eraseShapes(x, y, num('brush'));
        obstaclesDirty = true;
        drag = { kind: 'paint', erase, lx: x, ly: y };
        break;
      }
      case 'cylinder':
        drag = { kind: 'cyl', cx: x, cy: y, r: 0 };
        break;
      case 'airfoil':
        drag = { kind: 'foil', x, y, c: 0 };
        break;
      case 'probe':
        probe = [x, y];
        freqProbe.clear();
        probePlot?.clear();
        drag = { kind: 'probe' };
        break;
    }
    e.preventDefault();
  }

  function onMove(e: PointerEvent) {
    const [x, y] = worldAt(e);
    hover = [x, y];
    if (e.pointerId !== pid || !solver) return;
    switch (drag.kind) {
      case 'stroke':
        drag.cx = x;
        drag.cy = y;
        break;
      case 'paint':
        solver.paintStroke(drag.lx, drag.ly, x, y, num('brush'), drag.erase);
        if (drag.erase) eraseShapes(x, y, num('brush'));
        drag.lx = x;
        drag.ly = y;
        obstaclesDirty = true;
        break;
      case 'cyl':
        drag.r = Math.hypot(x - drag.cx, y - drag.cy);
        break;
      case 'foil':
        drag.c = Math.hypot(x - drag.x, y - drag.y);
        break;
      case 'emitter':
        if (Math.hypot(x - drag.ox - drag.slot.ax, y - drag.oy - drag.slot.ay) > cam.px(2)) drag.moved = true;
        drag.slot.ax = x - drag.ox;
        drag.slot.ay = y - drag.oy;
        pushEmitters();
        break;
      case 'probe':
        probe = [x, y];
        freqProbe.clear();
        break;
    }
  }

  function onUp(e: PointerEvent) {
    if (e.pointerId !== pid) return;
    pid = -1;
    if (!solver) {
      drag = { kind: 'none' };
      return;
    }
    const minR = 2.5 * solver.dx;
    const d = drag;
    switch (d.kind) {
      case 'cyl': {
        const r = d.r < minR ? 0.05 : d.r;
        const i = addShape({ kind: 'circle', x: d.cx, y: d.cy, r });
        if (i >= 0) {
          bodyIdx = i;
          lref = 2 * r;
          lname = 'D';
          freqLift.clear();
        }
        break;
      }
      case 'foil': {
        const c = d.c < 4 * solver.dx ? 0.35 : Math.min(d.c, 0.9);
        const a = (num('aoa') * Math.PI) / 180;
        const px = d.x + 0.25 * c * Math.cos(a), py = d.y - 0.25 * c * Math.sin(a);
        const i = addShape({ kind: 'airfoil', x: px, y: py, chord: c, aoa: a, t: 0.12 });
        if (i >= 0) {
          airfoilIdx = i;
          bodyIdx = i;
          lref = c;
          lname = 'c';
          freqLift.clear();
        }
        break;
      }
      case 'emitter':
        if (!d.created && !d.moved) {
          slots = slots.filter((s) => s !== d.slot);
          pushEmitters();
        }
        break;
    }
    drag = { kind: 'none' };
  }

  function onLeave() {
    hover = null;
  }

  // ───────────────────────────────────────── overlay drawing
  function fmtS(v: number) {
    if (!Number.isFinite(v)) return '—';
    const s = Math.abs(v) < 1e-4 ? '0.000' : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3);
    return (v >= 0 ? ' ' : '') + s.replace('-', '−');
  }

  function fieldScale(mode: string): { scale: number; contour: number; label: string; unit: string } {
    const U = Ubc();
    switch (mode) {
      case 'vorticity':
        return { scale: vortScale, contour: 0, label: 'ω', unit: '1/s' };
      case 'pressure':
        if (isTunnel() && U > 0) {
          const q = 0.5 * U * U;
          return { scale: 1.2 * q, contour: 0.1 * q, label: 'Cp', unit: '' };
        }
        return { scale: pScale, contour: pScale / 6, label: 'p/ρ', unit: 'm²/s²' };
      case 'speed':
      case 'streaks': {
        const s = Math.max(1.35 * Math.max(U, 0.25), maxUs * 1.05);
        return { scale: s, contour: s / 8, label: '|u|', unit: 'm/s' };
      }
      case 'temperature':
        return { scale: setup?.tempScale ?? 40, contour: 0, label: 'T', unit: 'K' };
    }
    return { scale: 1, contour: 0, label: '', unit: '' };
  }

  function drawLegend(mode: string) {
    const fs = fieldScale(mode);
    const w = 150, h = 7;
    const x = cssW - w - 22, y = cssH - 34;
    const signed = mode === 'vorticity' || mode === 'pressure' || mode === 'temperature';
    const g = ctx.createLinearGradient(x, 0, x + w, 0);
    for (let i = 0; i <= 24; i++) {
      const u = i / 24;
      let c: number[];
      if (mode === 'vorticity') {
        const s = u * 2 - 1;
        c = divergeJS(Math.sign(s) * Math.pow(Math.abs(s), 0.8));
      } else if (mode === 'pressure') c = divergeJS(u * 2 - 1);
      else if (mode === 'temperature') c = icefireJS(u * 2 - 1);
      else c = infernoJS(u * 0.92);
      g.addColorStop(u, css(c));
    }
    ctx.save();
    ctx.fillStyle = 'rgba(8,11,18,0.6)';
    ctx.beginPath();
    ctx.roundRect(x - 10, y - 18, w + 20, h + 34, 6);
    ctx.fill();
    ctx.fillStyle = g;
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = 'rgba(210,222,245,0.85)';
    ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
    const isCp = mode === 'pressure' && fs.label === 'Cp';
    ctx.fillText(isCp ? 'Pressure coefficient Cp' : `${MODE_LABEL[mode] ?? mode}${fs.unit ? ` [${fs.unit}]` : ''}`, x, y - 6);
    const sv = isCp ? fs.scale / (0.5 * Ubc() * Ubc()) : fs.scale;
    ctx.fillText(signed ? `−${fmt(sv, 2)}` : '0', x, y + h + 12);
    ctx.textAlign = 'right';
    ctx.fillText(`${signed ? '+' : ''}${fmt(sv, 2)}`, x + w, y + h + 12);
    ctx.restore();
  }

  function drawOverlay() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    if (failMsg) {
      ctx.fillStyle = 'rgba(5,7,11,0.85)';
      ctx.fillRect(0, 0, cssW, cssH);
      ctx.fillStyle = '#ffb4b4';
      ctx.font = '13px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(failMsg, cssW / 2, cssH / 2);
      ctx.textAlign = 'left';
      return;
    }
    if (!solver || !setup) return;
    const mono = '10px "JetBrains Mono", ui-monospace, monospace';
    ctx.font = mono;
    const S = (x: number, y: number) => cam.toScreen(x, y);
    // inflow chevrons
    if (isTunnel()) {
      const U = num('U');
      ctx.save();
      ctx.strokeStyle = 'rgba(160,200,255,0.35)';
      ctx.lineWidth = 1.2;
      const ph = ((t * U) / 0.1) % 1;
      for (let k = 0; k < 9; k++) {
        const yy = 0.06 + (k / 8) * 0.88;
        const [sx, sy] = S(0.012 + ph * 0.02, yy);
        ctx.beginPath();
        ctx.moveTo(sx - 4, sy - 4);
        ctx.lineTo(sx, sy);
        ctx.lineTo(sx - 4, sy + 4);
        ctx.stroke();
      }
      const [lx, ly] = S(0.03, 0.035);
      ctx.fillStyle = 'rgba(190,215,255,0.7)';
      ctx.fillText(`U∞ = ${U.toFixed(2)} m/s →`, lx, ly);
      ctx.restore();
    }
    if (isCavity() && setup.cavity) {
      const c = setup.cavity;
      const [ax, ay] = S(c.x0 + 0.05, 1);
      const [bx] = S(c.x1 - 0.05, 1);
      ctx.save();
      ctx.strokeStyle = accentCss;
      ctx.fillStyle = accentCss;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(ax, ay + 12);
      ctx.lineTo(bx, ay + 12);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(bx + 6, ay + 12);
      ctx.lineTo(bx - 3, ay + 7);
      ctx.lineTo(bx - 3, ay + 17);
      ctx.fill();
      ctx.fillText(`lid U = ${num('U').toFixed(2)} m/s`, ax, ay + 30);
      ctx.restore();
    }
    // emitters
    for (const s of slots) {
      if (s.e.kind > 1) continue;
      const [sx, sy] = S(s.ax, s.ay);
      const hot = s.e.kind === 0;
      const rr = Math.max(10, s.e.r * cam.zoom * 2.5);
      const g = ctx.createRadialGradient(sx, sy, 0, sx, sy, rr);
      g.addColorStop(0, hot ? 'rgba(255,190,90,0.55)' : 'rgba(140,200,255,0.5)');
      g.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(sx, sy, rr, 0, Math.PI * 2);
      ctx.fill();
      ctx.save();
      ctx.translate(sx, sy);
      if (hot) {
        const fl = 1 + 0.12 * Math.sin(performance.now() * 0.02 + s.ax * 50);
        ctx.fillStyle = 'rgba(255,214,140,0.95)';
        ctx.beginPath();
        ctx.moveTo(0, -9 * fl);
        ctx.quadraticCurveTo(5, -1, 0, 4);
        ctx.quadraticCurveTo(-5, -1, 0, -9 * fl);
        ctx.fill();
      } else {
        ctx.strokeStyle = 'rgba(200,230,255,0.95)';
        ctx.lineWidth = 1.3;
        for (let k = 0; k < 3; k++) {
          const a = (k * Math.PI) / 3;
          ctx.beginPath();
          ctx.moveTo(-6 * Math.cos(a), -6 * Math.sin(a));
          ctx.lineTo(6 * Math.cos(a), 6 * Math.sin(a));
          ctx.stroke();
        }
      }
      ctx.restore();
    }
    // probe
    if (probe) {
      const [sx, sy] = S(probe[0], probe[1]);
      ctx.save();
      ctx.strokeStyle = accentCss;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(sx, sy, 7, 0, Math.PI * 2);
      ctx.moveTo(sx - 12, sy);
      ctx.lineTo(sx - 4, sy);
      ctx.moveTo(sx + 4, sy);
      ctx.lineTo(sx + 12, sy);
      ctx.moveTo(sx, sy - 12);
      ctx.lineTo(sx, sy - 4);
      ctx.moveTo(sx, sy + 4);
      ctx.lineTo(sx, sy + 12);
      ctx.stroke();
      if (probeVals) {
        const d = probeVals;
        const lines = [`u  ${fmtS(d[0])} m/s`, `v  ${fmtS(d[1])} m/s`];
        const U = Ubc();
        if (isTunnel() && U > 0) lines.push(`Cp ${fmtS(d[2] / (0.5 * U * U))}`);
        else lines.push(`p/ρ${fmtS(d[2] - (stats?.pMean ?? 0))} m²/s²`);
        lines.push(`ω  ${fmtS(d[3])} 1/s`);
        if (thermalOn) lines.push(`T  ${fmtS(d[4])} K`);
        const bw = 134, bh = 8 + lines.length * 13;
        let bx = sx + 16, by = sy - bh - 10;
        if (bx + bw > cssW - 8) bx = sx - bw - 16;
        if (by < 76) by = sy + 14;
        // keep clear of the HUD panel (top-right)
        if (bx + bw > cssW - 240 && by < 300) bx = Math.min(bx, sx - bw - 16);
        ctx.fillStyle = 'rgba(8,11,18,0.78)';
        ctx.strokeStyle = 'rgba(96,165,250,0.35)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(bx, by, bw, bh, 5);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = 'rgba(220,232,255,0.92)';
        ctx.font = mono;
        lines.forEach((l, i) => ctx.fillText(l, bx + 8, by + 15 + i * 13));
      }
      ctx.restore();
    }
    // tool previews
    const tool = host.tool;
    if (drag.kind === 'cyl') {
      const r = drag.r < 2.5 * solver.dx ? 0.05 : drag.r;
      const [sx, sy] = S(drag.cx, drag.cy);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = accentCss;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(sx, sy, r * cam.zoom, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(220,232,255,0.9)';
      const re = (Math.max(Ubc(), 1e-9) * 2 * r) / num('nu');
      ctx.fillText(`D = ${(2 * r).toFixed(3)} m${isTunnel() ? ` · Re = ${fmt(re, 3)}` : ''}`, sx + r * cam.zoom + 8, sy);
      ctx.restore();
    }
    if (drag.kind === 'foil') {
      const c = drag.c < 4 * solver.dx ? 0.35 : Math.min(drag.c, 0.9);
      const a = (num('aoa') * Math.PI) / 180;
      const af = { x: drag.x + 0.25 * c * Math.cos(a), y: drag.y - 0.25 * c * Math.sin(a), chord: c, aoa: a, t: 0.12 };
      const pts = airfoilOutline(af, 40);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = accentCss;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      pts.forEach(([x, y], i) => {
        const [sx, sy] = S(x, y);
        if (i) ctx.lineTo(sx, sy);
        else ctx.moveTo(sx, sy);
      });
      ctx.closePath();
      ctx.stroke();
      ctx.setLineDash([]);
      const [sx, sy] = S(drag.x, drag.y);
      ctx.fillStyle = 'rgba(220,232,255,0.9)';
      ctx.fillText(`NACA 0012 · c = ${c.toFixed(2)} m · α = ${num('aoa').toFixed(1)}°`, sx, sy - 14);
      ctx.restore();
    }
    if (drag.kind === 'stroke' && drag.tool === 'stir') {
      const sp = Math.hypot(drag.vx, drag.vy);
      if (sp > 0.05) {
        const [bx, by] = S(drag.cx, drag.cy);
        const [hx, hy] = S(drag.cx + drag.vx * 0.06, drag.cy + drag.vy * 0.06);
        ctx.save();
        ctx.strokeStyle = 'rgba(255,255,255,0.75)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(bx, by);
        ctx.lineTo(hx, hy);
        const ang = Math.atan2(hy - by, hx - bx);
        ctx.moveTo(hx, hy);
        ctx.lineTo(hx - 7 * Math.cos(ang - 0.4), hy - 7 * Math.sin(ang - 0.4));
        ctx.moveTo(hx, hy);
        ctx.lineTo(hx - 7 * Math.cos(ang + 0.4), hy - 7 * Math.sin(ang + 0.4));
        ctx.stroke();
        ctx.fillStyle = 'rgba(230,240,255,0.9)';
        ctx.fillText(`${sp.toFixed(2)} m/s`, hx + 6, hy - 6);
        ctx.restore();
      }
    }
    if (hover && (tool === 'brush' || tool === 'eraser' || tool === 'stir' || tool === 'dye')) {
      const [sx, sy] = S(hover[0], hover[1]);
      const r = num('brush') * cam.zoom * (tool === 'stir' || tool === 'dye' ? 0.75 : 1);
      ctx.save();
      ctx.strokeStyle = tool === 'eraser' ? 'rgba(255,140,140,0.6)' : 'rgba(220,232,255,0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(3, r), 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
    const mode = str('display');
    if (mode !== 'dye') drawLegend(mode);
  }

  // ───────────────────────────────────────── lab definition
  const lab: Lab = {
    params: [
      { type: 'range', key: 'nu', label: 'Viscosity ν', group: 'Flow', min: 1e-5, max: 5e-2, value: 6.67e-4, scale: 'log', unit: 'm²/s', help: 'Kinematic viscosity. Re = U·L/ν. Applied implicitly (unconditionally stable).' },
      { type: 'range', key: 'U', label: 'Inflow / lid speed U', group: 'Flow', min: 0, max: 3, step: 0.01, value: 1, unit: 'm/s', help: 'Free-stream speed in the wind tunnel or the lid speed of the cavity.' },
      { type: 'range', key: 'eps', label: 'Vorticity confinement ε', group: 'Flow', min: 0, max: 2, step: 0.01, value: 0, help: 'Fedkiw confinement f = ε·Δx·(N̂×ω)/τ₀ re-injects small-scale swirl lost to numerical diffusion. Not physical: keep 0 for quantitative runs.' },
      {
        type: 'select', key: 'scheme', label: 'Advection scheme', group: 'Numerics', value: 'mac',
        options: [
          { value: 'sl', label: 'Semi-Lagrangian (1st order)' },
          { value: 'mac', label: 'MacCormack (2nd order)' },
          { value: 'bfecc', label: 'BFECC (2nd order)' },
        ],
        help: 'MacCormack and BFECC add an error-compensation pass with a min/max limiter: far less numerical diffusion.',
      },
      { type: 'range', key: 'iters', label: 'Pressure iterations', group: 'Numerics', min: 20, max: 80, step: 1, value: 40, help: 'Sweeps of the pressure Poisson solver per step (warm-started from the previous pressure).' },
      {
        type: 'select', key: 'solver', label: 'Pressure solver', group: 'Numerics', value: 'jacobi',
        options: [
          { value: 'jacobi', label: 'Jacobi' },
          { value: 'rbsor', label: 'Red–black SOR (ω = 1.8)' },
        ],
        help: 'Same cost per iteration. SOR removes large-scale (smooth) pressure error faster; warm-started Jacobi damps local divergence spikes at walls better (lower max |∇·u|). Watch the ∇·u readout.',
      },
      { type: 'range', key: 'g', label: 'Gravity g', group: 'Buoyancy', min: 0, max: 20, step: 0.01, value: 9.81, unit: 'm/s²' },
      { type: 'range', key: 'beta', label: 'Thermal expansion β', group: 'Buoyancy', min: 1e-4, max: 2e-2, value: 3.4e-3, scale: 'log', unit: '1/K', help: 'Boussinesq buoyancy g·β·T (T = temperature above ambient).' },
      { type: 'range', key: 'drho', label: 'Density contrast Δρ/ρ', group: 'Buoyancy', min: 0, max: 0.3, step: 0.001, value: 0.06, help: 'Weight of the heavy fluid (Rayleigh–Taylor): force −g·(Δρ/ρ)·s.' },
      { type: 'range', key: 'cool', label: 'Temperature cooling λ', group: 'Buoyancy', min: 0, max: 2, step: 0.01, value: 0.1, unit: '1/s', help: 'Newtonian cooling dT/dt = −λT (radiative loss). Heat also diffuses with κ = ν/Pr, Pr = 0.71.' },
      { type: 'range', key: 'dyeDiss', label: 'Dye dissipation', group: 'Dye', min: 0, max: 2, step: 0.01, value: 0.1, unit: '1/s', help: 'Exponential fading of the passive dye.' },
      { type: 'select', key: 'display', label: 'Display', group: 'Display', value: 'dye', options: MODES.map((m) => ({ value: m, label: MODE_LABEL[m] })) },
      { type: 'toggle', key: 'particles', label: 'Tracer particles overlay', group: 'Display', value: false },
      {
        type: 'select', key: 'pcount', label: 'Tracer count', group: 'Display', value: '32768',
        options: [
          { value: '4096', label: '4 096' },
          { value: '16384', label: '16 384' },
          { value: '32768', label: '32 768' },
          { value: '65536', label: '65 536' },
          { value: '131072', label: '131 072' },
        ],
      },
      { type: 'toggle', key: 'shade', label: 'Lighting & bloom', group: 'Display', value: true },
      { type: 'range', key: 'brush', label: 'Brush radius', group: 'Tools', min: 0.006, max: 0.15, value: 0.035, scale: 'log', unit: 'm' },
      { type: 'range', key: 'aoa', label: 'Airfoil angle of attack α', group: 'Tools', min: -20, max: 35, step: 0.5, value: 8, unit: '°', help: 'Rotates the most recently placed airfoil about its quarter chord (live).' },
      {
        type: 'select', key: 'quality', label: 'Grid (cells across)', group: 'Simulation', value: '256',
        options: [
          { value: '128', label: '128 — fast' },
          { value: '256', label: '256 — balanced' },
          { value: '384', label: '384 — fine' },
        ],
        help: 'Number of cells across the short side of the viewport. Changing it re-initialises the experiment.',
      },
      { type: 'button', key: 'clearDye', label: 'Clear dye' },
      { type: 'button', key: 'clearObst', label: 'Clear obstacles' },
      { type: 'button', key: 'resetView', label: 'Reset view' },
    ],
    tools: [
      { id: 'stir', label: 'Stir', icon: icons.hand, hint: 'Drag to push the fluid along your stroke and inject dye (colour cycles). Wheel zooms, right-drag pans.' },
      { id: 'dye', label: 'Dye', icon: icons.droplet, hint: 'Drag to release passive dye without disturbing the flow.' },
      { id: 'heat', label: 'Heat source', icon: icons.flame, hint: 'Click to place a candle-like heat source; drag it to move it; click it again to remove it.' },
      { id: 'cold', label: 'Cold source', icon: icons.snow, hint: 'Click to place a cold source (sinking plume); drag to move; click again to remove.' },
      { id: 'brush', label: 'Obstacle brush', icon: icons.brush, hint: 'Paint solid no-slip walls. Brush radius is in the Tools section.' },
      { id: 'eraser', label: 'Eraser', icon: icons.eraser, hint: 'Erase painted solids and remove any cylinder / airfoil you touch.' },
      { id: 'cylinder', label: 'Cylinder', icon: icons.circle, hint: 'Click at the centre and drag out the radius (click alone: D = 0.1 m). Sets D for Re and St.' },
      { id: 'airfoil', label: 'NACA 0012 airfoil', icon: '<path d="M2.5 12.5c3-3.2 7-4 11-3.4 3 .5 5.6 1.6 8 2.9-2.6.6-5.4 1-8.4 1.1-4 .2-7.4-.1-10.6-.6Z"/>', hint: 'Press at the leading edge and drag to set the chord. The angle of attack comes from the α slider.' },
      { id: 'probe', label: 'Probe', icon: icons.probe, hint: 'Click or drag to place the probe: live u, v, p, ω and the v(t) trace used to measure the shedding frequency.' },
    ],
    presets: PRESETS.map((p) => ({ id: p.id, label: p.label, description: p.description })),
    equations: [
      {
        name: 'Momentum (Navier–Stokes, Boussinesq)',
        tex: '\\frac{\\partial \\vec u}{\\partial t} + (\\vec u\\cdot\\nabla)\\vec u = -\\frac{\\nabla p}{\\rho_0} + \\nu\\nabla^2\\vec u + g\\Big(\\beta T - \\frac{\\Delta\\rho}{\\rho_0}s\\Big)\\hat y',
        caption: 'Newton’s second law for a fluid parcel: advection, pressure, viscous diffusion and buoyancy from temperature T and heavy-fluid fraction s.',
      },
      { name: 'Incompressibility', tex: '\\nabla\\cdot\\vec u = 0', caption: 'Mass conservation for a constant-density fluid; enforced every step by the pressure projection.' },
      {
        name: 'Pressure projection (Helmholtz–Hodge)',
        tex: '\\nabla^2 p = \\frac{\\rho_0}{\\Delta t}\\,\\nabla\\cdot\\vec u^{*},\\qquad \\vec u = \\vec u^{*} - \\frac{\\Delta t}{\\rho_0}\\nabla p',
        caption: 'Pressure is the Lagrange multiplier that removes the divergent part of the provisional velocity. Neumann ∂p/∂n = 0 at solids, p = 0 at the outlet.',
      },
      {
        name: 'Transport of heat and dye',
        tex: '\\frac{\\partial T}{\\partial t} + \\vec u\\cdot\\nabla T = \\kappa\\nabla^2 T - \\lambda T,\\qquad \\frac{Dc}{Dt} = -k\\,c',
        caption: 'Temperature is advected, diffuses (κ = ν/Pr) and cools; dye is a passive tracer that only fades.',
      },
      {
        name: 'Vorticity & confinement',
        tex: '\\omega = \\frac{\\partial v}{\\partial x} - \\frac{\\partial u}{\\partial y},\\qquad \\vec f_{c} = \\varepsilon\\,\\Delta x\\,(\\hat N\\times\\omega\\hat z),\\; \\hat N = \\frac{\\nabla|\\omega|}{|\\nabla|\\omega||}',
        caption: 'Vorticity is local spin. Confinement (optional) counteracts the numerical smearing of vortex cores.',
      },
      {
        name: 'Similarity numbers',
        tex: '\\mathrm{Re} = \\frac{UD}{\\nu},\\quad \\mathrm{St} = \\frac{fD}{U}\\approx 0.2175-\\frac{5.106}{\\mathrm{Re}},\\quad \\mathrm{Ra} = \\frac{g\\beta\\Delta T H^3}{\\nu\\kappa}',
        caption: 'Flows with equal Re are dynamically similar. Cylinder wakes shed vortices for Re ≳ 47 at the Strouhal frequency (Williamson fit); convection starts above Ra ≈ 1708.',
      },
      {
        name: 'MacCormack advection',
        tex: '\\hat\\phi = A(\\phi^n),\\quad \\tilde\\phi = A^{R}(\\hat\\phi),\\quad \\phi^{n+1} = \\hat\\phi + \\tfrac12(\\phi^n - \\tilde\\phi)',
        caption: 'A semi-Lagrangian step is run forward and backward; half of the round-trip error is subtracted, giving 2nd-order accuracy (clamped to avoid overshoots).',
      },
    ],
    about: `<p>A real incompressible <b>Navier–Stokes</b> solver running entirely on your GPU (WebGL2, 32-bit float textures). Velocities live on a <b>staggered MAC grid</b> (u on vertical faces, v on horizontal faces), so the discrete divergence, gradient and Laplacian are mutually consistent and the projection really drives ∇·u to zero — the HUD reports the residual measured by a GPU reduction.</p>
<p>Each step follows Stam’s <i>Stable Fluids</i>, upgraded: RK2 back-traced <b>MacCormack / BFECC</b> advection with a min/max limiter (much less numerical diffusion than plain semi-Lagrangian), <b>implicit viscosity</b> (Jacobi, with mirrored ghost faces so walls are exactly no-slip), Boussinesq <b>buoyancy</b>, optional vorticity confinement, and a <b>warm-started pressure projection</b> (Jacobi or red–black SOR). Solids come from a supersampled mask: velocity vanishes in and on them and the pressure is Neumann. The wind tunnel has a Dirichlet inflow and a p = 0 outflow. Forces on bodies integrate surface pressure plus wall shear. Approximations: 2-D, Boussinesq, staircase obstacles, and the numerical viscosity of a ~256-cell grid makes the <i>effective</i> Reynolds number somewhat lower than the nominal one.</p>
<ul>
<li><b>Kármán street:</b> the probe sits on the wake centre-line — read St and compare with the Williamson value. Lower ν to raise Re and watch the street turn irregular.</li>
<li><b>Airfoil:</b> sweep α from 0° to 25° in the pressure view; the suction peak on the upper surface collapses at stall while C<sub>D</sub> jumps.</li>
<li><b>Rayleigh–Bénard:</b> raise ν until Ra drops below ≈ 1708 — the cells die out.</li>
<li><b>Free play:</b> paint a nozzle with the obstacle brush, put a heat source beneath it, and switch to the vorticity view.</li>
</ul>
<p>Keys: <kbd>V</kbd> cycle display, <kbd>C</kbd> clear dye, <kbd>P</kbd> tracers, <kbd>0</kbd> reset view.</p>`,

    mount(h) {
      host = h;
      canvas = document.createElement('canvas');
      canvas.style.touchAction = 'none';
      overlay = document.createElement('canvas');
      overlay.style.pointerEvents = 'none';
      host.container.append(canvas, overlay);
      ctx = overlay.getContext('2d')!;
      const ac = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#60a5fa';
      accentCss = ac;
      const m = /^#?([0-9a-f]{6})$/i.exec(ac);
      if (m) {
        const v = parseInt(m[1], 16);
        accent = [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
      }
      gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true, premultipliedAlpha: false, alpha: false, depth: false, stencil: false });
      if (!gl) failMsg = 'WebGL2 is not available in this browser — the fluid solver needs it.';
      else {
        caps = glCaps(gl);
        const dbg = gl.getExtension('WEBGL_debug_renderer_info');
        gpuName = String(dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
        console.info('[fluids] GPU:', gpuName, caps);
        if (!caps.float && !caps.halfFloat) failMsg = 'This GPU cannot render to floating-point textures (EXT_color_buffer_float).';
      }
      canvas.addEventListener('pointerdown', onDown);
      canvas.addEventListener('pointermove', onMove);
      canvas.addEventListener('pointerup', onUp);
      canvas.addEventListener('pointercancel', onUp);
      canvas.addEventListener('pointerleave', onLeave);
      canvas.addEventListener('webglcontextlost', onLost);
      canvas.addEventListener('webglcontextrestored', onRestored);
      probePlot = host.createPlot({
        title: 'Probe velocity',
        type: 'line',
        series: [
          { name: 'u', color: '#60a5fa' },
          { name: 'v', color: '#fb923c' },
        ],
        yLabel: 'm/s',
        maxPoints: 700,
        height: 110,
      });
      lastReal = performance.now();
      stepsT0 = lastReal;
    },

    unmount() {
      detachCam();
      canvas.removeEventListener('pointerdown', onDown);
      canvas.removeEventListener('pointermove', onMove);
      canvas.removeEventListener('pointerup', onUp);
      canvas.removeEventListener('pointercancel', onUp);
      canvas.removeEventListener('pointerleave', onLeave);
      canvas.removeEventListener('webglcontextlost', onLost);
      canvas.removeEventListener('webglcontextrestored', onRestored);
      try {
        if (solver && !lost) solver.dispose();
      } catch (e) {
        console.error(e);
      }
      solver = null;
      gl?.getExtension('WEBGL_lose_context')?.loseContext();
      gl = null;
    },

    resize(w, h, d) {
      cssW = Math.max(1, w);
      cssH = Math.max(1, h);
      dpr = d;
      canvas.width = Math.max(1, Math.round(cssW * d));
      canvas.height = Math.max(1, Math.round(cssH * d));
      overlay.width = canvas.width;
      overlay.height = canvas.height;
      if (!gl || failMsg || lost) {
        fitCamera();
        return;
      }
      const [nx, ny] = gridFor(cssW, cssH);
      if (!solver) {
        buildSolver(nx, ny);
        if (solver && setup === null) loadPreset(presetId);
      } else if (nx !== solver.nx || ny !== solver.ny) {
        pendingGrid = [nx, ny];
        rebuildAt = performance.now() + 350;
        fitCamera();
      } else fitCamera();
    },

    update(dt) {
      if (!solver || lost) return;
      const now = performance.now();
      if (pendingGrid && now >= rebuildAt) {
        const [nx, ny] = pendingGrid;
        pendingGrid = null;
        buildSolver(nx, ny);
        loadPreset(presetId);
        if (!solver) return;
      }
      // adapt the per-frame sub-step budget to the GPU
      const real = now - lastReal;
      lastReal = now;
      frameAcc += real;
      frameN++;
      if (frameAcc > 1000) {
        const avg = frameAcc / frameN;
        frameMs = avg;
        if (avg > 26 && budget > 1) budget--;
        else if (avg < 19 && hitCap && budget < 10) budget++;
        // a very slow GPU: drop to the coarse grid once
        if (avg > 85 && budget <= 1 && prerollLeft <= 0 && !autoDowngraded && Number(host.params.quality) > 128) {
          slowSeconds++;
          if (slowSeconds >= 3) {
            autoDowngraded = true;
            host.toast('Slow GPU detected — switching to the 128-cell grid');
            host.setParam('quality', '128');
          }
        } else slowSeconds = 0;
        frameAcc = 0;
        frameN = 0;
        hitCap = false;
      }
      if (obstaclesDirty) {
        solver.composeObstacles();
        obstaclesDirty = false;
      }
      // flicker of candle flames
      for (const s of slots) {
        if (s.e.kind !== 0) continue;
        s.jx = Math.max(-0.004, Math.min(0.004, s.jx * 0.9 + (Math.random() - 0.5) * 0.002));
        s.jy = Math.max(-0.003, Math.min(0.003, s.jy * 0.9 + (Math.random() - 0.5) * 0.0015));
      }
      pushEmitters();
      const P = stepParams();
      const h = timestep();
      let n = 0;
      if (prerollLeft > 0) {
        // fast-forward, but keep frames responsive on slow GPUs
        if (real > 90) prerollBudget = Math.max(2, prerollBudget >> 1);
        else if (real < 30) prerollBudget = Math.min(24, prerollBudget + 2);
        while (prerollLeft > 0 && n < prerollBudget) {
          solver.step(h, P);
          t += h;
          prerollLeft -= h;
          n++;
        }
        if (prerollLeft <= 0 || now - prerollStart > 2600) {
          prerollLeft = 0;
          host.setStatus(null);
        }
      } else {
        // stroke kinematics (real-time pointer speed)
        if (drag.kind === 'stroke') {
          const el = Math.max((now - drag.lastT) / 1000, 1 / 240);
          let vx = (drag.cx - drag.ax) / el, vy = (drag.cy - drag.ay) / el;
          const sp = Math.hypot(vx, vy);
          if (sp > 6) {
            vx *= 6 / sp;
            vy *= 6 / sp;
          }
          drag.vx = drag.vx * 0.3 + vx * 0.7;
          drag.vy = drag.vy * 0.3 + vy * 0.7;
          drag.hue = (drag.hue + dt * 0.08) % 1;
        }
        acc += dt;
        const planned = Math.max(1, Math.min(budget, Math.floor(acc / h)));
        while (acc >= h && n < budget) {
          const k = n;
          solver.step(h, P, () => applyStroke(h, k / planned, Math.min(1, (k + 1) / planned)));
          t += h;
          acc -= h;
          n++;
        }
        if (n >= budget && acc > h) {
          acc = 0;
          hitCap = true;
        }
        if (n > 0 && drag.kind === 'stroke') {
          drag.ax = drag.cx;
          drag.ay = drag.cy;
          drag.lastT = now;
        }
      }
      stepsWin += n;
      if (now - stepsT0 > 1000) {
        stepsPerSec = (stepsWin * 1000) / (now - stepsT0);
        stepsWin = 0;
        stepsT0 = now;
      }
      if (n === 0) return;
      // measurements (asynchronous GPU readbacks)
      if (probe) {
        const simT = t;
        solver.requestProbe(probe[0], probe[1], (d) => onProbe(d, simT));
      }
      statsTimer += real;
      if (statsTimer > 200) {
        statsTimer = 0;
        solver.requestStats(num('nu'), onStats);
      }
      if (setup?.kind === 'tunnel' && bodyIdx >= 0) {
        const simT = t;
        solver.requestForces(num('nu'), (fx, fy) => onForces(fx, fy, simT));
      }
      if (setup?.cavity && profilePlot) {
        profileTimer += real;
        if (profileTimer > 500) {
          profileTimer = 0;
          const c = setup.cavity;
          const xc = (c.x0 + c.x1) / 2;
          const L = c.y1 - c.y0;
          const dx = solver.dx;
          solver.requestProfile([xc, c.y0, xc, c.y1], [c.x0, 0.5, c.x1, 0.5], (d, m) => {
            const U = Math.max(num('U'), 1e-6);
            const us: number[] = [0], ys: number[] = [0];
            for (let i = 0; i < m; i++) {
              us.push(d[i * 4] / U);
              ys.push((d[i * 4 + 3] * dx - c.y0) / L);
            }
            us.push(1);
            ys.push(1);
            profilePlot?.setSeries(0, us, ys);
          });
        }
      }
      plotTimer += real;
      if (plotTimer > 50 && probeVals) {
        plotTimer = 0;
        probePlot?.push(t, [probeVals[0], probeVals[1]]);
      }
    },

    render() {
      drawOverlay();
      if (!solver || !gl || lost) {
        if (gl && !lost) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          gl.viewport(0, 0, canvas.width, canvas.height);
          gl.clearColor(0.02, 0.027, 0.043, 1);
          gl.clear(gl.COLOR_BUFFER_BIT);
        }
        return;
      }
      solver.reader.poll();
      const mode = str('display');
      const mi = Math.max(0, MODES.indexOf(mode));
      const fs = fieldScale(mode);
      const z = cam.zoom;
      const xf: [number, number, number, number] = [(2 * z) / cssW, (2 * z) / cssH, (-cam.cx * 2 * z) / cssW, (-cam.cy * 2 * z) / cssH];
      const U = Uchar();
      solver.render({
        xf,
        width: canvas.width,
        height: canvas.height,
        mode: mi,
        scale: fs.scale,
        contour: fs.contour,
        shade: bool('shade'),
        exposure: 1.25,
        bloomK: 0.55,
        accent,
        pRef: mode === 'pressure' && !(isTunnel() && Ubc() > 0) ? (stats?.pMean ?? 0) : 0,
        particles: (bool('particles') || mode === 'streaks') && solver.particleCount > 0,
        particleAlpha: mode === 'streaks' ? 0.6 : 0.32,
        streak: Math.min(0.08, (0.045 * Math.max(U, 0.3)) / Math.max(maxUs, 0.3)) * (mode === 'streaks' ? 1.6 : 1),
        speedRef: Math.max(U, maxUs * 0.8),
      });
    },

    onParam(key, value) {
      if (!solver) return;
      switch (key) {
        case 'quality': {
          const [nx, ny] = gridFor(cssW, cssH);
          buildSolver(nx, ny);
          loadPreset(presetId);
          break;
        }
        case 'particles':
        case 'pcount':
        case 'display':
          syncParticles();
          break;
        case 'aoa':
          if (airfoilIdx >= 0 && airfoilIdx < shapes.length) {
            const s = shapes[airfoilIdx];
            if (s.kind === 'airfoil') {
              s.aoa = (Number(value) * Math.PI) / 180;
              solver.setShapes(shapes);
              freqLift.clear();
            }
          }
          break;
        case 'nu':
        case 'U':
          if (profilePlot) updateGhia();
          break;
        case 'clearDye':
          solver.clearDye();
          break;
        case 'clearObst':
          shapes = [];
          bodyIdx = -1;
          airfoilIdx = -1;
          solver.clearPaint();
          solver.setShapes(shapes);
          break;
        case 'resetView':
          fitCamera();
          break;
      }
    },

    onTool() {
      drag = { kind: 'none' };
    },

    loadPreset(id) {
      loadPreset(id);
    },

    reset() {
      loadPreset(presetId);
    },

    readouts(): Readout[] {
      if (!solver || !setup) return failMsg ? [{ label: 'Status', value: 'no WebGL2', color: '#ff8a8a' }] : [];
      const nu = num('nu');
      const out: Readout[] = [];
      const U = Ubc();
      if (setup.kind === 'rb') {
        const kappa = nu / PR;
        const dT = setup.thermalWalls ? setup.thermalWalls[0] - setup.thermalWalls[1] : 0;
        const H = 1 - solver.dx;
        const ra = (num('g') * num('beta') * dT * H * H * H) / (nu * kappa);
        out.push({ label: 'Ra = gβΔTH³/νκ', value: fmt(ra, 3), color: ra > 1708 ? undefined : '#ff9f9f' });
      } else {
        const uref = U > 0 ? U : setup.kind === 'vortex' ? setup.uref : Math.max(stats?.maxU ?? 0, 1e-6);
        out.push({ label: `Re = U${lname}/ν`, value: fmt((uref * lref) / nu, 3) });
      }
      out.push({ label: 'Grid', value: `${solver.nx}×${solver.ny}`, unit: `Δx ${fmt(solver.dx * 1000, 3)} mm` });
      out.push({ label: 'Viscosity ν', value: fmt(nu, 3), unit: 'm²/s' });
      if (U > 0) out.push({ label: isCavity() ? 'Lid speed U' : 'Inflow U∞', value: U.toFixed(2), unit: 'm/s' });
      out.push({ label: 'max |u|', value: stats ? fmt(stats.maxU, 3) : '—', unit: 'm/s' });
      if (setup.kind === 'tunnel' || probe) {
        const est = (probe ? freqProbe.estimate() : null) ?? (setup.kind === 'tunnel' && bodyIdx >= 0 ? freqLift.estimate() : null);
        if (est && U > 0 && est.amp > 0.01 * U) {
          const st = (est.f * lref) / U;
          const reN = (U * lref) / nu;
          const th = bodyIdx >= 0 && shapes[bodyIdx]?.kind === 'circle' ? strouhalWilliamson(reN) : NaN;
          out.push({ label: `St = f${lname}/U`, value: st.toFixed(3), unit: `f ${est.f.toFixed(2)} Hz${Number.isFinite(th) ? ` · theory ${th.toFixed(3)}` : ''}`, color: '#fbbf24' });
        } else if (est) {
          out.push({ label: 'Probe frequency', value: est.f.toFixed(2), unit: 'Hz', color: '#fbbf24' });
        } else out.push({ label: setup.kind === 'tunnel' ? 'St (probe)' : 'Probe frequency', value: '—', unit: probe ? 'measuring…' : 'place probe' });
      }
      if (setup.kind === 'tunnel' && bodyIdx >= 0 && Number.isFinite(cd)) {
        out.push({ label: 'C_D · C_L', value: `${cd.toFixed(2)} · ${cl >= 0 ? '+' : '−'}${Math.abs(cl).toFixed(2)}` });
      } else if (setup.kind === 'rb' && stats) {
        const dT = setup.thermalWalls ? setup.thermalWalls[0] - setup.thermalWalls[1] : 1;
        const H = 1 - solver.dx;
        const kappa = nu / PR;
        const nus = 1 + (stats.vT / Math.max(stats.fluidArea, 1e-9)) * (H / (kappa * dT));
        out.push({ label: 'Nusselt Nu', value: nus.toFixed(2) });
      } else if (stats && setup.kind !== 'tunnel') {
        out.push({ label: 'Kinetic energy', value: fmt(stats.ke, 3), unit: 'J/m' });
      }
      if (stats) {
        const uc = Math.max(Uchar(), stats.maxU, 1e-3);
        const a = (stats.maxDivAfter * solver.dx) / uc;
        const b = (stats.maxDivBefore * solver.dx) / uc;
        out.push({ label: 'max|∇·u|·Δx/U', value: fmt(a, 2), unit: `pre-proj. ${fmt(b, 2)}`, color: a < 1e-2 ? '#86efac' : '#fca5a5' });
      }
      out.push({ label: 'Solver', value: Math.round(stepsPerSec).toString(), unit: `steps/s · ${frameMs.toFixed(0)} ms/frame · ${gpuName.slice(0, 40)}` });
      return out.slice(0, 9);
    },

    clock: () => `t = ${t.toFixed(2)} s`,

    onKey(e) {
      const k = e.key.toLowerCase();
      if (k === 'v') {
        const i = MODES.indexOf(str('display'));
        host.setParam('display', MODES[(i + 1) % MODES.length]);
        return true;
      }
      if (k === 'c') {
        solver?.clearDye();
        return true;
      }
      if (k === 'p') {
        host.setParam('particles', !bool('particles'));
        return true;
      }
      if (k === '0') {
        fitCamera();
        return true;
      }
      return false;
    },
  };

  function onLost(e: Event) {
    e.preventDefault();
    lost = true;
    solver = null;
  }
  function onRestored() {
    lost = false;
    if (!gl) return;
    caps = glCaps(gl);
    const [nx, ny] = gridFor(cssW, cssH);
    buildSolver(nx, ny);
    loadPreset(presetId);
  }

  return lab;
}
