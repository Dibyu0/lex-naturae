/**
 * WAVES & OPTICS — 2-D scalar wave equation on the GPU.
 *
 *   ∂²u/∂t² = c(x,y)² ∇²u − γ ∂u/∂t + s(x,t),   c = c₀ / n(x,y)
 *
 * Second-order leapfrog FDTD in WebGL2 float textures, Grote–Sim PML outside
 * the visible tank, Dirichlet walls, refractive-index field for glass, and an
 * exponential moving average of 2u² for time-averaged intensity.
 */
import { Camera2D } from '../../core/camera';
import { icons } from '../../core/icons';
import { fmt } from '../../core/math';
import type { Lab, LabHost, ParamValue, Plot, Readout } from '../../core/types';
import { HIST, LINE_N, WaveGPU } from './gpu';
import { MAXL, MAXP } from './shaders';
import {
  PRESETS, TAU, cavityModes, equilateral, gCapsule, gLens, gPoly, lensFocal, lensIntensity, makeGrid, makeMat,
  packSources, pmlZetaMax, point, rasterAll, rasterShape, shape, slitIntensity, snellBeam, stepFor, toGx, toGy,
  traceConvex, twoSlitMaxima,
} from './scene';
import type { Grid, MatField, PointSrc, Scene, Shape } from './scene';

const ACCENT = '#2dd4bf';
const THEORY = '#fbbf24';
const LABEL = 'rgba(214,226,242,0.88)';
const DIM = 'rgba(160,178,205,0.55)';
const FONT = '10.5px "JetBrains Mono", ui-monospace, monospace';
const MAX_STEPS = 110;
const PRE_STEPS = 260;
const DISPLAY_MODES: Record<string, number> = { amplitude: 0, intensity: 1, ripple: 2, hybrid: 3 };
const DEFAULTS: Record<string, ParamValue> = {
  c: 32, f: 16, amp: 1, gamma: 0, dphi: 0, n: 1.5, steer: 25, mach: 0.7, display: 'amplitude', gain: 1.5, tau: 0.35,
};
const deg = (r: number) => (r * 180) / Math.PI;
const rad = (d: number) => (d * Math.PI) / 180;

interface UserLens { cx: number; cy: number; D: number; R: number; ang: number; n: number }
type Drag =
  | { kind: 'ripple'; lx: number; ly: number }
  | { kind: 'move'; src: PointSrc }
  | { kind: 'brush'; lx: number; ly: number }
  | { kind: 'lens' | 'prism' | 'screen'; x0: number; y0: number; x1: number; y1: number }
  | { kind: 'probe' };

const emptyScene = (): Scene => ({ shapes: [], points: [], lines: [], probe: null, screen: null, info: { type: 'none' } });

export default function createLab(): Lab {
  let host: LabHost;
  let glCanvas: HTMLCanvasElement;
  let ov: HTMLCanvasElement;
  let octx: CanvasRenderingContext2D;
  let gl: WebGL2RenderingContext | null = null;
  let gpu: WaveGPU | null = null;
  let glError: string | null = null;
  let cssW = 1, cssH = 1, dpr = 1;
  const cam = new Camera2D({ flipY: true });
  let detachCam: () => void = () => {};

  let grid: Grid | null = null;
  let mat: MatField | null = null;
  let matRGBA: Float32Array | null = null;
  let scene: Scene = emptyScene();
  let presetId = PRESETS[0].id;
  let presetLoaded = false;
  let userLenses: UserLens[] = [];
  let userOsc = 0;

  let t = 0, theta = 0, acc = 0, stepIdx = 0, preroll = 0;
  const pts = new Float32Array(MAXP * 4);
  const lns = new Float32Array(MAXL * 8);

  // probe
  let probeU = 0, probeI = 0, lastIdx = -1, lastPushT = -1e9, histFrames = 0;
  // screen
  const scrI = new Float32Array(LINE_N);
  const scrS = new Float32Array(LINE_N);
  const scrTh = new Float32Array(LINE_N);
  let scrValid = false, scrHasTheory = false, scrMax = 0, lineFrames = 0;
  let scrPending: [number, number, number, number] | null = null;
  const measured: Record<string, string> = {};
  // cavity
  let cav: { nx: number; ny: number } | null = null;

  let plotProbe: Plot;
  let plotScreen: Plot;
  let drag: Drag | null = null;
  let hover: [number, number] | null = null;
  let shift = false;

  const P = () => host.params;
  const num = (k: string) => Number(host.params[k]);

  // ─────────────────────────────────────────── grid & materials
  function syncRows(j0: number, j1: number) {
    if (!grid || !mat || !matRGBA) return;
    const nx = grid.nx;
    for (let j = j0; j <= j1; j++)
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        matRGBA[k * 4] = mat.n[k];
        matRGBA[k * 4 + 1] = mat.wall[k];
      }
    gpu?.uploadMatRows(matRGBA, j0, j1);
  }

  function rebuildMaterials() {
    if (!grid || !mat) return;
    rasterAll(grid, mat, scene.shapes, num('n'));
    syncRows(0, grid.ny - 1);
    measureCavity();
  }

  function addShape(s: Shape) {
    scene.shapes.push(s);
    if (!grid || !mat) return;
    const r = rasterShape(grid, mat, s, num('n'));
    if (r) syncRows(r[0], r[1]);
  }

  function regrid(force = false) {
    if (cssW < 4 || cssH < 4) return;
    const q = Number(P().quality) || 512;
    const g = makeGrid(q, cssH / cssW);
    const same = grid && grid.nx === g.nx && grid.ny === g.ny;
    cam.setViewport(cssW, cssH);
    cam.fit(-g.W / 2, -g.H / 2, g.W / 2, g.H / 2, 0);
    if (same && !force) return;
    grid = g;
    mat = makeMat(g);
    matRGBA = new Float32Array(g.nx * g.ny * 4);
    if (gpu) {
      try {
        gpu.alloc(g, matRGBA);
      } catch (e) {
        glError = String(e);
        gpu = null;
      }
    }
    if (!presetLoaded) return;
    rebuildMaterials();
    if (presetId === 'cavity') tuneCavity(12, 8);
    gpu?.clear();
    t = 0; theta = 0; acc = 0;
    preroll = Math.min(1.6, PRESETS.find((p) => p.id === presetId)?.preroll ?? 1);
    resetProbe();
    scrValid = false;
  }

  // ─────────────────────────────────────────── cavity helpers
  function measureCavity() {
    cav = null;
    const info = scene.info;
    if (info.type !== 'cavity' || !grid || !mat) return;
    const jc = Math.round(toGy(grid, (info.y0 + info.y1) / 2)), ic = Math.round(toGx(grid, (info.x0 + info.x1) / 2));
    let nx = 0, ny = 0;
    for (let i = ic; i < grid.nx && mat.wall[jc * grid.nx + i] <= 0.5; i++) nx++;
    for (let i = ic - 1; i >= 0 && mat.wall[jc * grid.nx + i] <= 0.5; i--) nx++;
    for (let j = jc; j < grid.ny && mat.wall[j * grid.nx + ic] <= 0.5; j++) ny++;
    for (let j = jc - 1; j >= 0 && mat.wall[j * grid.nx + ic] <= 0.5; j--) ny++;
    cav = { nx, ny };
  }
  function tuneCavity(m?: number, k?: number) {
    if (!cav || !grid) return;
    const c0 = num('c'), h = stepFor(grid, c0), f = num('f');
    let best = { m: 1, k: 1, fd: 0, err: Infinity };
    for (let a = 1; a <= 40; a++)
      for (let b = 1; b <= 40; b++) {
        if (m !== undefined && (a !== m || b !== k)) continue;
        const md = cavityModes(cav.nx, cav.ny, grid.dx, c0, h, a, b);
        const err = Math.abs(md.fd - f);
        if (Number.isFinite(md.fd) && err < best.err) best = { m: a, k: b, fd: md.fd, err };
      }
    if (best.fd > 0) {
      const info = scene.info;
      if (info.type === 'cavity') { info.m = best.m; info.k = best.k; }
      host.setParam('f', Math.min(30, Math.max(3, best.fd)), true);
    }
  }
  function nearestMode() {
    if (!cav || !grid) return null;
    const c0 = num('c'), h = stepFor(grid, c0), f = num('f');
    let best: { m: number; k: number; fd: number; fc: number } | null = null;
    let err = Infinity;
    for (let a = 1; a <= 40; a++)
      for (let b = 1; b <= 40; b++) {
        const md = cavityModes(cav.nx, cav.ny, grid.dx, c0, h, a, b);
        if (Math.abs(md.fd - f) < err) { err = Math.abs(md.fd - f); best = { m: a, k: b, fd: md.fd, fc: md.fc }; }
      }
    return best;
  }

  // ─────────────────────────────────────────── presets
  function resetProbe() {
    lastIdx = stepIdx - 1;
    lastPushT = -1e9;
    probeU = 0; probeI = 0;
    plotProbe?.clear();
  }

  function loadPresetImpl(id: string) {
    const spec = PRESETS.find((p) => p.id === id) ?? PRESETS[0];
    presetId = spec.id;
    presetLoaded = true;
    drag = null;
    const prm = { ...DEFAULTS, ...spec.params };
    for (const [k, v] of Object.entries(prm)) host.setParam(k, v, true);
    host.setParamVisible('steer', spec.id === 'array' || spec.id === 'snell');
    host.setParamVisible('mach', spec.id === 'doppler');
    host.setParamVisible('tune', spec.id === 'cavity');
    const g = grid;
    const W = g?.W ?? 64, H = g?.H ?? 36;
    scene = spec.build({ W, H, lambda: num('c') / num('f'), n: num('n'), steer: num('steer') });
    userLenses = [];
    userOsc = 0;
    for (const k of Object.keys(measured)) delete measured[k];
    t = 0; theta = 0; acc = 0;
    if (g) {
      cam.fit(-g.W / 2, -g.H / 2, g.W / 2, g.H / 2, 0);
      rebuildMaterials();
      if (spec.id === 'cavity') tuneCavity(12, 8);
    }
    gpu?.clear();
    preroll = spec.preroll;
    resetProbe();
    scrValid = false;
    plotScreen?.clear();
    plotScreen?.setTitle(scene.screen ? 'Intensity along the screen' : 'Intensity along screen — drag one with the Screen tool');
  }

  // ─────────────────────────────────────────── simulation
  function stepOnce(h: number, c0: number, omega: number) {
    const g = grid!;
    const M = num('mach');
    for (const s of scene.points) {
      if (!s.mach) continue;
      s.x += M * c0 * h;
      if (s.x > g.W / 2 + 4) { s.x = -g.W / 2 - 4; s.t0 = t; }
    }
    const [np, nl] = packSources(
      g,
      { t, theta, omega, c0, h, amp: num('amp'), dphi: rad(num('dphi')), steer: rad(num('steer')) },
      scene.points, scene.lines, pts, lns, MAXP, MAXL,
    );
    const C0 = (c0 * h) / g.dx;
    gpu!.step({ C02: C0 * C0, zh: pmlZetaMax(g, c0) * h, gh: num('gamma') * h, alpha: Math.min(1, h / Math.max(0.01, num('tau'))), pts, np, lns, nl });
    t += h;
    theta = (theta + omega * h) % TAU;
    if (scene.probe) gpu!.recordProbe(stepIdx % HIST, toGx(g, scene.probe[0]), toGy(g, scene.probe[1]), t, stepIdx);
    stepIdx++;
  }

  function readBack() {
    if (!gpu || !grid) return;
    // probe history
    if (gpu.histReader.poll()) {
      const d = gpu.histReader.data;
      const items: number[] = [];
      for (let k = 0; k < HIST; k++) if (d[k * 4 + 3] > lastIdx && d[k * 4 + 3] < stepIdx + 1) items.push(k);
      items.sort((a, b) => d[a * 4 + 3] - d[b * 4 + 3]);
      const f = num('f');
      const dtPlot = 1 / (16 * Math.max(1, f));
      for (const k of items) {
        const tt = d[k * 4 + 2];
        probeU = d[k * 4];
        probeI = Math.max(0, d[k * 4 + 1]);
        if (tt - lastPushT >= dtPlot && scene.probe) {
          lastPushT = tt;
          const A = Math.sqrt(probeI);
          plotProbe.push(tt, [probeU, A, -A]);
        }
      }
      if (items.length) lastIdx = d[items[items.length - 1] * 4 + 3];
    }
    if (++histFrames >= 2 && !gpu.histReader.busy && scene.probe) {
      histFrames = 0;
      gpu.histReader.request(gpu.hist, HIST);
    }
    // screen profile
    if (gpu.lineReader.poll() && scrPending) {
      processScreen(gpu.lineReader.data, scrPending);
      scrPending = null;
    }
    if (++lineFrames >= 5 && !gpu.lineReader.busy && scene.screen) {
      lineFrames = 0;
      const [x0, y0, x1, y1] = scene.screen;
      gpu.sampleLine(toGx(grid, x0), toGy(grid, y0), toGx(grid, x1), toGy(grid, y1));
      gpu.lineReader.request(gpu.line, LINE_N);
      scrPending = [x0, y0, x1, y1];
    }
  }

  function theoryAt(x: number, y: number): number | null {
    const info = scene.info;
    const lambda = num('c') / num('f');
    if (info.type === 'slits') {
      if (x <= info.bx + info.tw) return 0;
      return slitIntensity(info, lambda, x, y, info.centres.length > 2 ? 12 : 24);
    }
    if (info.type === 'lens') return lensIntensity(info, num('n'), lambda, x, y, 2);
    if (info.type === 'twosrc' && scene.points.length >= 2) {
      const k = TAU / lambda;
      const [a, b] = scene.points;
      const r1 = Math.max(0.2, Math.hypot(x - a.x, y - a.y)), r2 = Math.max(0.2, Math.hypot(x - b.x, y - b.y));
      const ph = rad(num('dphi'));
      const re = Math.cos(-k * r1) / Math.sqrt(r1) + Math.cos(-k * r2 + ph) / Math.sqrt(r2);
      const im = Math.sin(-k * r1) / Math.sqrt(r1) + Math.sin(-k * r2 + ph) / Math.sqrt(r2);
      return re * re + im * im;
    }
    return null;
  }

  function processScreen(d: Float32Array, line: [number, number, number, number]) {
    const [x0, y0, x1, y1] = line;
    const len = Math.hypot(x1 - x0, y1 - y0);
    let mx = 0;
    scrHasTheory = true;
    for (let k = 0; k < LINE_N; k++) {
      const tt = (k + 0.5) / LINE_N;
      scrS[k] = (tt - 0.5) * len;
      const v = d[k * 4] > 0 && d[k * 4 + 2] < 0.5 ? d[k * 4] : 0;
      scrI[k] = v;
      if (v > mx) mx = v;
      const th = theoryAt(x0 + (x1 - x0) * tt, y0 + (y1 - y0) * tt);
      if (th === null) scrHasTheory = false;
      scrTh[k] = th ?? 0;
    }
    scrMax = mx;
    if (scrHasTheory) {
      let s1 = 0, s2 = 0;
      for (let k = 0; k < LINE_N; k++) { s1 += scrI[k] * scrTh[k]; s2 += scrTh[k] * scrTh[k]; }
      const sc = s2 > 0 ? s1 / s2 : 0;
      for (let k = 0; k < LINE_N; k++) scrTh[k] *= sc;
    }
    scrValid = mx > 0;
    plotScreen.setSeries(0, scrS, scrI);
    if (scrHasTheory) plotScreen.setSeries(1, scrS, scrTh);
    else plotScreen.setSeries(1, [], []);
    measureScreen(line);
  }

  function peaks(vals: Float32Array, rel: number, sign = 1): number[] {
    let mx = -Infinity, mn = Infinity;
    for (const v of vals) { mx = Math.max(mx, v); mn = Math.min(mn, v); }
    const out: number[] = [];
    for (let k = 2; k < vals.length - 2; k++) {
      const v = sign * vals[k];
      const ok = v >= sign * vals[k - 1] && v > sign * vals[k + 1] && v >= sign * vals[k - 2] && v > sign * vals[k + 2];
      if (!ok) continue;
      if (sign > 0 && vals[k] < mn + rel * (mx - mn)) continue;
      const a = vals[k - 1], b = vals[k], c = vals[k + 1];
      const den = a - 2 * b + c;
      const off = den !== 0 ? (0.5 * (a - c)) / den : 0;
      out.push(scrS[k] + off * (scrS[1] - scrS[0]));
    }
    return out;
  }

  function measureScreen(line: [number, number, number, number]) {
    for (const k of Object.keys(measured)) delete measured[k];
    if (!scrValid) return;
    const id = presetId;
    const vertical = Math.abs(line[0] - line[2]) < 1e-6;
    if (id === 'young' && vertical) {
      const pk = peaks(scrI, 0.15);
      const c = pk.reduce((b, v) => (Math.abs(v) < Math.abs(b) ? v : b), Infinity);
      const p1 = pk.filter((v) => v > c + 1).sort((a, b) => a - b)[0];
      const m1 = pk.filter((v) => v < c - 1).sort((a, b) => b - a)[0];
      if (p1 !== undefined && m1 !== undefined) measured.dy = fmt((p1 - m1) / 2, 4);
    } else if (id === 'single' && vertical) {
      const mins = peaks(scrI, 0, -1).filter((v) => Math.abs(v) > 3);
      const pos = mins.filter((v) => v > 0).sort((a, b) => a - b)[0];
      const neg = mins.filter((v) => v < 0).sort((a, b) => b - a)[0];
      if (pos !== undefined && neg !== undefined) measured.y1 = fmt((pos - neg) / 2, 4);
    } else if (id === 'lens') {
      let best = 0, bi = 0, tb = 0, ti = 0;
      for (let k = 0; k < LINE_N; k++) {
        if (scrI[k] > best) { best = scrI[k]; bi = k; }
        if (scrTh[k] > tb) { tb = scrTh[k]; ti = k; }
      }
      measured.focus = fmt(line[0] + ((line[2] - line[0]) * (bi + 0.5)) / LINE_N, 4);
      if (scrHasTheory) measured.focusTh = fmt(line[0] + ((line[2] - line[0]) * (ti + 0.5)) / LINE_N, 4);
    }
  }

  // ─────────────────────────────────────────── interaction
  const world = (e: PointerEvent) => cam.toWorld(e.offsetX, e.offsetY);
  const brushR = () => Math.max(0.1, num('brush') / 2);

  function splatAt(x: number, y: number, amp: number) {
    if (!gpu || !grid) return;
    const sig = Math.min(3, Math.max(0.3, num('brush') * 0.45)) / grid.dx;
    gpu.splat(toGx(grid, x), toGy(grid, y), sig, amp);
  }

  function stamp(x0: number, y0: number, x1: number, y1: number) {
    const tool = host.tool;
    const r = brushR();
    if (tool === 'wall') addShape(shape('wall', gCapsule(x0, y0, x1, y1, r)));
    else if (tool === 'glass') addShape(shape('glass', gCapsule(x0, y0, x1, y1, r), num('n'), false));
    else {
      addShape(shape('erase', gCapsule(x0, y0, x1, y1, r)));
      const near = (s: { x: number; y: number }) => Math.hypot(s.x - x1, s.y - y1) < r + 0.4;
      const before = scene.points.length;
      scene.points = scene.points.filter((s) => !near(s));
      scene.lines = scene.lines.filter((l) => {
        const vx = l.x1 - l.x0, vy = l.y1 - l.y0;
        const tt = Math.max(0, Math.min(1, ((x1 - l.x0) * vx + (y1 - l.y0) * vy) / (vx * vx + vy * vy || 1)));
        return Math.hypot(x1 - l.x0 - vx * tt, y1 - l.y0 - vy * tt) > r + 0.4;
      });
      userLenses = userLenses.filter((L) => Math.hypot(L.cx - x1, L.cy - y1) > r + 0.5);
      if (scene.points.length !== before && scene.info.type === 'twosrc') scene.info = { type: 'none' };
    }
  }

  const onDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    shift = e.shiftKey;
    try {
      glCanvas.setPointerCapture(e.pointerId);
    } catch {
      /* ignore */
    }
    const [x, y] = world(e);
    const tool = host.tool;
    if (tool === 'ripple') {
      splatAt(x, y, 1.6 * num('amp'));
      drag = { kind: 'ripple', lx: x, ly: y };
    } else if (tool === 'osc') {
      let best: PointSrc | null = null, bd = 1.3;
      for (const s of scene.points) {
        const d = Math.hypot(s.x - x, s.y - y);
        if (d < bd) { bd = d; best = s; }
      }
      if (best && e.shiftKey) {
        scene.points = scene.points.filter((s) => s !== best);
        if (scene.info.type === 'twosrc') scene.info = { type: 'none' };
        drag = null;
      } else if (best) {
        drag = { kind: 'move', src: best };
      } else if (scene.points.length < MAXP) {
        const s = point(x, y, { dmul: userOsc++, t0: t });
        scene.points.push(s);
        drag = { kind: 'move', src: s };
      } else host.toast(`At most ${MAXP} point sources`);
    } else if (tool === 'wall' || tool === 'glass' || tool === 'erase') {
      stamp(x, y, x, y);
      drag = { kind: 'brush', lx: x, ly: y };
    } else if (tool === 'lens' || tool === 'prism' || tool === 'screen') {
      drag = { kind: tool, x0: x, y0: y, x1: x, y1: y };
    } else if (tool === 'probe') {
      scene.probe = [x, y];
      resetProbe();
      drag = { kind: 'probe' };
    }
  };

  const onMove = (e: PointerEvent) => {
    const [x, y] = world(e);
    hover = [x, y];
    shift = e.shiftKey;
    if (!drag) return;
    switch (drag.kind) {
      case 'ripple':
        if (Math.hypot(x - drag.lx, y - drag.ly) > 0.35) {
          splatAt(x, y, 0.32 * num('amp'));
          drag.lx = x; drag.ly = y;
        }
        break;
      case 'move':
        drag.src.x = x; drag.src.y = y;
        break;
      case 'brush':
        if (Math.hypot(x - drag.lx, y - drag.ly) > 0.05) {
          stamp(drag.lx, drag.ly, x, y);
          drag.lx = x; drag.ly = y;
        }
        break;
      case 'lens':
      case 'prism':
      case 'screen':
        drag.x1 = x; drag.y1 = y;
        break;
      case 'probe':
        if (scene.probe) { scene.probe[0] = x; scene.probe[1] = y; }
        break;
    }
  };

  const onUp = () => {
    const d = drag;
    drag = null;
    if (!d) return;
    if (d.kind === 'lens') {
      const D = Math.hypot(d.x1 - d.x0, d.y1 - d.y0);
      if (D < 1) return;
      const cx = (d.x0 + d.x1) / 2, cy = (d.y0 + d.y1) / 2;
      const ang = Math.atan2(d.y1 - d.y0, d.x1 - d.x0) + Math.PI / 2;
      const n = num('n');
      addShape(shape('glass', gLens(cx, cy, D, D, ang), n, false, 'lens'));
      userLenses.push({ cx, cy, D, R: D, ang, n });
    } else if (d.kind === 'prism') {
      const r = Math.hypot(d.x1 - d.x0, d.y1 - d.y0);
      if (r < 0.8) return;
      const ang = Math.atan2(d.y1 - d.y0, d.x1 - d.x0);
      addShape(shape('glass', gPoly(equilateral(d.x0, d.y0, r * Math.sqrt(3), ang)), num('n'), false, 'prism'));
    } else if (d.kind === 'screen') {
      if (Math.hypot(d.x1 - d.x0, d.y1 - d.y0) < 1) return;
      scene.screen = [d.x0, d.y0, d.x1, d.y1];
      scrValid = false;
      plotScreen.clear();
      plotScreen.setTitle('Intensity along the screen');
    }
  };

  const onLeave = () => {
    hover = null;
  };

  // ─────────────────────────────────────────── overlay drawing
  function S(x: number, y: number): [number, number] {
    return cam.toScreen(x, y);
  }
  function line(x0: number, y0: number, x1: number, y1: number) {
    const [a, b] = S(x0, y0), [c, d] = S(x1, y1);
    octx.moveTo(a, b);
    octx.lineTo(c, d);
  }
  function text(s: string, x: number, y: number, color = LABEL, align: CanvasTextAlign = 'left', base: CanvasTextBaseline = 'middle') {
    octx.fillStyle = color;
    octx.textAlign = align;
    octx.textBaseline = base;
    octx.fillText(s, x, y);
  }
  function label(s: string, wx: number, wy: number, color = LABEL, align: CanvasTextAlign = 'left', dx = 0, dy = 0) {
    if (!s) return;
    const [x, y] = S(wx, wy);
    octx.save();
    octx.font = FONT;
    const w = octx.measureText(s).width;
    const bx = align === 'left' ? x + dx : align === 'right' ? x + dx - w : x + dx - w / 2;
    octx.fillStyle = 'rgba(5,7,11,0.62)';
    octx.fillRect(bx - 4, y + dy - 8, w + 8, 16);
    text(s, x + dx, y + dy, color, align);
    octx.restore();
  }
  function arrowHead(x0: number, y0: number, x1: number, y1: number, size = 7) {
    const [a, b] = S(x0, y0), [c, d] = S(x1, y1);
    const ang = Math.atan2(d - b, c - a);
    octx.beginPath();
    octx.moveTo(c, d);
    octx.lineTo(c - size * Math.cos(ang - 0.4), d - size * Math.sin(ang - 0.4));
    octx.lineTo(c - size * Math.cos(ang + 0.4), d - size * Math.sin(ang + 0.4));
    octx.closePath();
    octx.fill();
  }
  function ray(x0: number, y0: number, ang: number, len: number) {
    line(x0, y0, x0 + Math.cos(ang) * len, y0 + Math.sin(ang) * len);
  }
  function arcLabel(cx: number, cy: number, r: number, a0: number, a1: number, txt: string, color: string) {
    const [x, y] = S(cx, cy);
    const rp = r * cam.zoom;
    octx.beginPath();
    // screen y is flipped: world angle a → screen angle −a
    octx.arc(x, y, rp, -a0, -a1, a1 > a0);
    octx.strokeStyle = color;
    octx.setLineDash([]);
    octx.stroke();
    const am = (a0 + a1) / 2;
    label(txt, cx + Math.cos(am) * (r + 1.8), cy + Math.sin(am) * (r + 1.8), color, 'center');
  }

  function drawSources() {
    for (const s of scene.points) {
      const [x, y] = S(s.x, s.y);
      const g = octx.createRadialGradient(x, y, 0, x, y, 14);
      g.addColorStop(0, 'rgba(255,240,200,0.9)');
      g.addColorStop(0.35, 'rgba(45,212,191,0.45)');
      g.addColorStop(1, 'rgba(45,212,191,0)');
      octx.globalCompositeOperation = 'lighter';
      octx.fillStyle = g;
      octx.beginPath();
      octx.arc(x, y, Number.isFinite(s.arrY) ? 8 : 14, 0, TAU);
      octx.fill();
      octx.globalCompositeOperation = 'source-over';
      octx.fillStyle = '#fff6df';
      octx.beginPath();
      octx.arc(x, y, Number.isFinite(s.arrY) ? 1.8 : 3, 0, TAU);
      octx.fill();
      if (!Number.isFinite(s.arrY)) {
        const k = ((theta + s.ph + s.dmul * rad(num('dphi'))) / TAU) % 1;
        const fr = (k + 1) % 1;
        octx.strokeStyle = `rgba(255,246,223,${0.5 * (1 - fr)})`;
        octx.lineWidth = 1.2;
        octx.beginPath();
        octx.arc(x, y, 4 + fr * 12, 0, TAU);
        octx.stroke();
      }
      if (s.mach) {
        const M = num('mach');
        octx.strokeStyle = ACCENT;
        octx.fillStyle = ACCENT;
        octx.lineWidth = 1.6;
        const L = 2 + 4 * M;
        octx.beginPath();
        line(s.x + 0.8, s.y, s.x + L, s.y);
        octx.stroke();
        arrowHead(s.x + 0.8, s.y, s.x + L, s.y);
        label(`M = ${M.toFixed(2)}`, s.x, s.y + 2.4, ACCENT, 'center');
      }
    }
    for (const l of scene.lines) {
      octx.save();
      octx.strokeStyle = 'rgba(45,212,191,0.75)';
      octx.lineWidth = 1.5;
      octx.setLineDash([5, 4]);
      octx.beginPath();
      if (l.apod > 0) {
        // draw only the illuminated part of an apodised beam emitter
        const a = 0.5 - l.apod * 1.5, b = 0.5 + l.apod * 1.5;
        line(l.x0 + (l.x1 - l.x0) * a, l.y0 + (l.y1 - l.y0) * a, l.x0 + (l.x1 - l.x0) * b, l.y0 + (l.y1 - l.y0) * b);
      } else line(l.x0, l.y0, l.x1, l.y1);
      octx.stroke();
      octx.setLineDash([]);
      if (l.dir) {
        const [bx0, by0, bx1, by1] = cam.bounds();
        const len = Math.hypot(l.x1 - l.x0, l.y1 - l.y0);
        const visLen = Math.min(len, Math.max(bx1 - bx0, by1 - by0));
        const step = Math.max(2.2, visLen / 9);
        octx.fillStyle = 'rgba(45,212,191,0.85)';
        octx.strokeStyle = 'rgba(45,212,191,0.85)';
        let count = 0;
        for (let s0 = (len % step) / 2; s0 <= len && count < 60; s0 += step) {
          const px = l.x0 + ((l.x1 - l.x0) * s0) / len, py = l.y0 + ((l.y1 - l.y0) * s0) / len;
          if (px < bx0 || px > bx1 || py < by0 + 1 || py > by1 - 1) continue;
          if (l.apod > 0 && Math.abs(s0 / len - 0.5) > l.apod * 1.3) continue;
          count++;
          const ex = px + l.fx * 1.5, ey = py + l.fy * 1.5;
          octx.beginPath();
          line(px, py, ex, ey);
          octx.stroke();
          arrowHead(px, py, ex, ey, 5);
        }
      }
      octx.restore();
    }
  }

  function drawProbe() {
    if (!scene.probe) return;
    const [px, py] = scene.probe;
    const [x, y] = S(px, py);
    octx.strokeStyle = '#ffffff';
    octx.lineWidth = 1.3;
    octx.beginPath();
    octx.arc(x, y, 7, 0, TAU);
    octx.moveTo(x - 12, y); octx.lineTo(x - 4, y);
    octx.moveTo(x + 4, y); octx.lineTo(x + 12, y);
    octx.moveTo(x, y - 12); octx.lineTo(x, y - 4);
    octx.moveTo(x, y + 4); octx.lineTo(x, y + 12);
    octx.stroke();
    const A = Math.sqrt(probeI);
    const flip = x > cssW - 250;
    label(`probe  A ${A.toFixed(3)}  ⟨I⟩ ${probeI.toFixed(4)}`, px, py, '#ffffff', flip ? 'right' : 'left', flip ? -14 : 14, 16);
  }

  function drawScreen() {
    const sc = drag && drag.kind === 'screen' ? [drag.x0, drag.y0, drag.x1, drag.y1] : scene.screen;
    if (!sc) return;
    const [x0, y0, x1, y1] = sc;
    const len = Math.hypot(x1 - x0, y1 - y0);
    if (len < 1e-6) return;
    const ux = (x1 - x0) / len, uy = (y1 - y0) / len;
    const nx = uy, ny = -ux;
    octx.save();
    octx.strokeStyle = 'rgba(235,240,250,0.85)';
    octx.lineWidth = 2;
    octx.beginPath();
    line(x0, y0, x1, y1);
    octx.stroke();
    octx.lineWidth = 1;
    octx.beginPath();
    line(x0 - nx * 0.6, y0 - ny * 0.6, x0 + nx * 0.6, y0 + ny * 0.6);
    line(x1 - nx * 0.6, y1 - ny * 0.6, x1 + nx * 0.6, y1 + ny * 0.6);
    octx.stroke();
    if (drag && drag.kind === 'screen') {
      label(`${len.toFixed(1)} cm`, (x0 + x1) / 2, (y0 + y1) / 2, LABEL, 'left', 10, -10);
      octx.restore();
      return;
    }
    if (scrValid && scrMax > 0) {
      const Hp = 5.5;
      const off = 0.5;
      const pt = (k: number, v: number): [number, number] => {
        const s = scrS[k] + len / 2;
        const h = off + (Math.min(v, scrMax * 1.3) / scrMax) * Hp;
        return S(x0 + ux * s + nx * h, y0 + uy * s + ny * h);
      };
      octx.beginPath();
      const [sx0, sy0] = S(x0 + nx * off, y0 + ny * off);
      octx.moveTo(sx0, sy0);
      for (let k = 0; k < LINE_N; k++) {
        const [a, b] = pt(k, scrI[k]);
        octx.lineTo(a, b);
      }
      const [sx1, sy1] = S(x1 + nx * off, y1 + ny * off);
      octx.lineTo(sx1, sy1);
      octx.closePath();
      const [ga, gb] = S(x0 + nx * off, y0 + ny * off), [gc, gd] = S(x0 + nx * (off + Hp), y0 + ny * (off + Hp));
      const grad = octx.createLinearGradient(ga, gb, gc, gd);
      grad.addColorStop(0, 'rgba(45,212,191,0.06)');
      grad.addColorStop(1, 'rgba(45,212,191,0.42)');
      octx.fillStyle = grad;
      octx.fill();
      octx.strokeStyle = ACCENT;
      octx.lineWidth = 1.6;
      octx.beginPath();
      for (let k = 0; k < LINE_N; k++) {
        const [a, b] = pt(k, scrI[k]);
        if (k) octx.lineTo(a, b); else octx.moveTo(a, b);
      }
      octx.stroke();
      if (scrHasTheory && P().annot) {
        octx.strokeStyle = THEORY;
        octx.setLineDash([4, 3]);
        octx.lineWidth = 1.2;
        octx.beginPath();
        for (let k = 0; k < LINE_N; k++) {
          const [a, b] = pt(k, scrTh[k]);
          if (k) octx.lineTo(a, b); else octx.moveTo(a, b);
        }
        octx.stroke();
        octx.setLineDash([]);
      }
    }
    octx.restore();
  }

  function drawFocus(x: number, y: number, txt: string) {
    const [a, b] = S(x, y);
    octx.save();
    octx.strokeStyle = THEORY;
    octx.lineWidth = 1.4;
    octx.setLineDash([]);
    octx.beginPath();
    octx.moveTo(a - 6, b - 6); octx.lineTo(a + 6, b + 6);
    octx.moveTo(a - 6, b + 6); octx.lineTo(a + 6, b - 6);
    octx.stroke();
    octx.restore();
    label(txt, x, y, THEORY, 'left', 10, -12);
  }

  function drawAnnotations() {
    const info = scene.info;
    const g = grid;
    if (!g) return;
    const lambda = num('c') / num('f');
    const n = num('n');
    octx.save();
    octx.font = FONT;
    octx.lineWidth = 1.1;
    const dashed = (color: string) => {
      octx.strokeStyle = color;
      octx.setLineDash([6, 5]);
    };
    if (info.type === 'slits') {
      const xs = info.bx + info.tw / 2;
      const cmid = info.centres.reduce((a, b) => a + b, 0) / info.centres.length;
      const ybot = -g.H / 2 + 3.2;
      if (presetId === 'young' && info.centres.length === 2) {
        const xb = info.bx - 1.6;
        octx.strokeStyle = LABEL;
        octx.beginPath();
        line(xb, info.centres[0], xb, info.centres[1]);
        line(xb - 0.4, info.centres[0], xb + 0.4, info.centres[0]);
        line(xb - 0.4, info.centres[1], xb + 0.4, info.centres[1]);
        octx.stroke();
        label(`d = ${info.d.toFixed(1)} cm`, xb - 0.8, 0, LABEL, 'right');
        label(`a = ${info.a.toFixed(1)} cm`, info.bx + 1, info.centres[1] + 1.8, DIM, 'left');
        if (scene.screen) {
          const sx = scene.screen[0];
          const L = sx - xs;
          octx.strokeStyle = DIM;
          octx.beginPath();
          line(xs, ybot, sx, ybot);
          octx.stroke();
          octx.fillStyle = DIM;
          arrowHead(xs, ybot, sx, ybot, 6);
          arrowHead(sx, ybot, xs, ybot, 6);
          label(`L = ${L.toFixed(1)} cm`, (xs + sx) / 2, ybot, LABEL, 'center');
          const mx = twoSlitMaxima(info.d, L, lambda, 4);
          const [, sy0, , sy1] = scene.screen;
          for (const m of mx) {
            if (m.y < Math.min(sy0, sy1) || m.y > Math.max(sy0, sy1)) continue;
            octx.strokeStyle = THEORY;
            octx.setLineDash([]);
            octx.beginPath();
            line(sx - 0.9, m.y, sx, m.y);
            octx.stroke();
            label(m.m === 0 ? 'm=0' : `m=${m.m > 0 ? '+' : '−'}${Math.abs(m.m)}`, sx - 1.1, m.y, THEORY, 'right');
          }
        }
      } else if (info.centres.length === 1) {
        const th = lambda < info.a ? Math.asin(lambda / info.a) : NaN;
        if (Number.isFinite(th)) {
          dashed(THEORY);
          octx.beginPath();
          ray(xs, cmid, th, 60);
          ray(xs, cmid, -th, 60);
          octx.stroke();
          octx.setLineDash([]);
          arcLabel(xs, cmid, 7, 0, th, `θ₁ ${deg(th).toFixed(1)}°`, THEORY);
          label('first minimum: sin θ₁ = λ/a', xs + 13 * Math.cos(th), cmid - 13 * Math.sin(th) - 1.2, THEORY, 'left');
        }
        label(`a = ${info.a.toFixed(1)} cm`, info.bx - 1, cmid + info.a / 2 + 1.6, LABEL, 'right');
      } else {
        for (let m = -3; m <= 3; m++) {
          const s = (m * lambda) / info.d;
          if (Math.abs(s) >= 1) continue;
          const th = Math.asin(s);
          dashed(m === 0 ? DIM : THEORY);
          octx.beginPath();
          ray(xs, cmid, th, 70);
          octx.stroke();
          octx.setLineDash([]);
          const r = 17 + Math.abs(m) * 3;
          label(m === 0 ? 'm=0' : `m=${m > 0 ? '+' : '−'}${Math.abs(m)}  ${deg(th).toFixed(1)}°`, xs + r * Math.cos(th), cmid + r * Math.sin(th) + 1.4, m === 0 ? DIM : THEORY, 'center');
        }
        label(`d = ${info.d.toFixed(1)} cm, a = ${info.a.toFixed(1)} cm`, info.bx + 1, info.centres[info.centres.length - 1] + 2.4, LABEL, 'left');
      }
    } else if (info.type === 'lens') {
      const fpar = info.R0 / (n - 1);
      dashed(DIM);
      octx.beginPath();
      line(-g.W / 2, info.cy, g.W / 2, info.cy);
      octx.stroke();
      octx.setLineDash([]);
      drawFocus(info.vx + fpar, info.cy, `F  f = R₀/(n−1) = ${fpar.toFixed(1)} cm`);
      label(`aspheric lens  D = ${info.D.toFixed(0)} cm, n = ${n.toFixed(2)}`, info.vx + 1, info.D / 2 + 1.6, LABEL, 'left');
    } else if (info.type === 'snell') {
      const th1 = rad(num('steer'));
      const s2 = Math.sin(th1) / n;
      dashed(DIM);
      octx.beginPath();
      line(info.hx, info.hy + 12, info.hx, info.hy - 12);
      octx.stroke();
      octx.setLineDash([]);
      const din = -Math.PI / 2 + th1;
      octx.strokeStyle = THEORY;
      octx.fillStyle = THEORY;
      octx.beginPath();
      ray(info.hx, info.hy, din + Math.PI, 11);
      octx.stroke();
      arrowHead(info.hx - Math.cos(din) * 6, info.hy - Math.sin(din) * 6, info.hx - Math.cos(din) * 3, info.hy - Math.sin(din) * 3, 6);
      arcLabel(info.hx, info.hy, 4.5, Math.PI / 2, Math.PI / 2 + th1, `θ₁ ${num('steer').toFixed(1)}°`, THEORY);
      if (s2 < 1) {
        const th2 = Math.asin(s2);
        const dr = -Math.PI / 2 + th2;
        dashed(THEORY);
        octx.beginPath();
        ray(info.hx, info.hy, dr, 16);
        octx.stroke();
        octx.setLineDash([]);
        arcLabel(info.hx, info.hy, 5.5, -Math.PI / 2, -Math.PI / 2 + th2, `θ₂ ${deg(th2).toFixed(1)}°`, THEORY);
      }
      dashed('rgba(251,191,36,0.45)');
      octx.beginPath();
      ray(info.hx, info.hy, Math.PI / 2 - th1, 10);
      octx.stroke();
      octx.setLineDash([]);
      label('n₁ = 1', info.hx + 8, info.hy + 2.2, DIM, 'center');
      label(`n₂ = ${n.toFixed(2)}`, info.hx + 8, info.hy - 2.2, DIM, 'center');
      label(`optical fibre: total internal reflection (θc = ${deg(Math.asin(1 / n)).toFixed(1)}°)`, 21, -8.4, LABEL, 'center');
    } else if (info.type === 'prism') {
      const path = traceConvex(info.pts, n, info.bx, info.by, Math.cos(info.ang), Math.sin(info.ang), 50);
      dashed(THEORY);
      octx.beginPath();
      path.forEach(([x, y], k) => {
        const [a, b] = S(x, y);
        if (k) octx.lineTo(a, b); else octx.moveTo(a, b);
      });
      octx.stroke();
      octx.setLineDash([]);
      if (path.length >= 2) {
        const [ax, ay] = path[path.length - 2], [bx, by] = path[path.length - 1];
        const dev = Math.atan2(by - ay, bx - ax) - info.ang;
        label(`δ = ${Math.abs(deg(dev)).toFixed(1)}° (ray trace)`, ax + (bx - ax) * 0.25, ay + (by - ay) * 0.25 + 2, THEORY, 'left');
      }
      const top = info.pts[0];
      label(`n = ${n.toFixed(2)}, A = 60°`, top[0], top[1] + 1.8, LABEL, 'center');
    } else if (info.type === 'doppler') {
      const s = scene.points.find((p) => p.mach);
      const M = num('mach');
      if (s && M > 1) {
        const mu = Math.asin(1 / M);
        dashed(THEORY);
        octx.beginPath();
        ray(s.x, s.y, Math.PI - mu, 80);
        ray(s.x, s.y, Math.PI + mu, 80);
        octx.stroke();
        octx.setLineDash([]);
        arcLabel(s.x, s.y, 8, Math.PI - mu, Math.PI, `μ ${deg(mu).toFixed(1)}°`, THEORY);
      }
    } else if (info.type === 'cavity') {
      const md = nearestMode();
      if (md) label(`nearest eigenmode (${md.m}, ${md.k}) · f = ${md.fd.toFixed(3)} Hz`, (info.x0 + info.x1) / 2, info.y1 + 2.4, LABEL, 'center');
    } else if (info.type === 'array') {
      const th = rad(num('steer'));
      octx.strokeStyle = THEORY;
      octx.fillStyle = THEORY;
      octx.lineWidth = 1.5;
      octx.beginPath();
      ray(info.x, info.y, th, 14);
      octx.stroke();
      arrowHead(info.x, info.y, info.x + Math.cos(th) * 14, info.y + Math.sin(th) * 14, 8);
      arcLabel(info.x, info.y, 6, 0, th, `θ ${num('steer').toFixed(1)}°`, THEORY);
      for (const sg of [-1, 1]) {
        const s = Math.sin(th) + (sg * lambda) / info.d;
        if (Math.abs(s) < 1) {
          const tg = Math.asin(s);
          dashed('rgba(251,113,133,0.85)');
          octx.beginPath();
          ray(info.x, info.y, tg, 18);
          octx.stroke();
          octx.setLineDash([]);
          label('grating lobe', info.x + Math.cos(tg) * 19, info.y + Math.sin(tg) * 19, '#fb7185', 'left');
        }
      }
      label(`d = ${info.d.toFixed(1)} cm = ${(info.d / lambda).toFixed(2)} λ`, info.x + 1, info.y - (info.N * info.d) / 2 - 1.8, LABEL, 'left');
    } else if (info.type === 'twosrc' && scene.points.length >= 2) {
      const [a, b] = scene.points;
      const d = Math.hypot(b.x - a.x, b.y - a.y);
      const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
      const ang = Math.atan2(b.y - a.y, b.x - a.x);
      const ca = Math.cos(ang), sa = Math.sin(ang);
      const dph = rad(num('dphi'));
      dashed('rgba(251,191,36,0.6)');
      octx.beginPath();
      for (let m = -30; m <= 30; m++) {
        const del = -(m + 0.5 + dph / TAU) * lambda; // r₁ − r₂ on the nodal line
        if (Math.abs(del) >= d - 1e-3) continue;
        const A = Math.abs(del) / 2, B = Math.sqrt(Math.max(1e-9, (d / 2) ** 2 - A * A));
        const sgn = del > 0 ? 1 : -1; // r₁ > r₂ → closer to b
        let first = true;
        for (let q = -60; q <= 60; q++) {
          const s = q / 15;
          const u = sgn * A * Math.cosh(s), v = B * Math.sinh(s);
          const x = mx + ca * u - sa * v, y = my + sa * u + ca * v;
          const [px, py] = S(x, y);
          if (first) { octx.moveTo(px, py); first = false; } else octx.lineTo(px, py);
        }
      }
      octx.stroke();
      octx.setLineDash([]);
      label('nodal lines: |r₁ − r₂| = (m + ½)λ', mx + 9, my - d / 2 - 3, THEORY, 'left');
    }
    for (const L of userLenses) {
      const lf = lensFocal(L.D, L.R, L.n);
      for (const sg of [-1, 1]) {
        const d = sg * (lf.t / 2 + lf.bfd);
        drawFocus(L.cx + Math.cos(L.ang) * d, L.cy + Math.sin(L.ang) * d, sg > 0 ? `F  f = ${lf.f.toFixed(1)} cm` : 'F′');
      }
    }
    octx.restore();
  }

  /** outline of an SDF shape by radial bisection (previews only) */
  function outlineSdf(sdf: (x: number, y: number) => number, bb: [number, number, number, number], color: string) {
    const cx = (bb[0] + bb[2]) / 2, cy = (bb[1] + bb[3]) / 2;
    const R = Math.hypot(bb[2] - bb[0], bb[3] - bb[1]);
    octx.strokeStyle = color;
    octx.lineWidth = 1.4;
    octx.beginPath();
    for (let k = 0; k <= 120; k++) {
      const a = (k / 120) * TAU;
      const dx = Math.cos(a), dy = Math.sin(a);
      let lo = 0, hi = R;
      for (let it = 0; it < 24; it++) {
        const m = (lo + hi) / 2;
        if (sdf(cx + dx * m, cy + dy * m) < 0) lo = m; else hi = m;
      }
      const [x, y] = S(cx + dx * lo, cy + dy * lo);
      if (k) octx.lineTo(x, y); else octx.moveTo(x, y);
    }
    octx.closePath();
    octx.stroke();
  }

  function drawTools() {
    const tool = host.tool;
    if (hover && (tool === 'wall' || tool === 'glass' || tool === 'erase' || tool === 'ripple')) {
      const [x, y] = S(hover[0], hover[1]);
      const r = tool === 'ripple' ? Math.min(3, Math.max(0.3, num('brush') * 0.45)) * 2 : brushR();
      octx.strokeStyle = tool === 'wall' ? 'rgba(200,205,215,0.8)' : tool === 'glass' ? 'rgba(140,200,255,0.85)' : tool === 'erase' ? 'rgba(251,113,133,0.8)' : 'rgba(45,212,191,0.7)';
      octx.lineWidth = 1.2;
      octx.beginPath();
      octx.arc(x, y, Math.max(2, r * cam.zoom), 0, TAU);
      octx.stroke();
      if (tool === 'glass') label(`n = ${num('n').toFixed(2)}`, hover[0], hover[1], 'rgba(160,210,255,0.95)', 'left', r * cam.zoom + 6, 0);
    }
    if (hover && tool === 'osc' && !drag) {
      label(shift ? 'Shift-click a source to remove it' : `f = ${num('f').toFixed(2)} Hz · φ = ${(userOsc * num('dphi')).toFixed(0)}°`, hover[0], hover[1], LABEL, 'left', 12, 14);
    }
    if (drag && drag.kind === 'lens') {
      const D = Math.hypot(drag.x1 - drag.x0, drag.y1 - drag.y0);
      if (D > 0.5) {
        const cx = (drag.x0 + drag.x1) / 2, cy = (drag.y0 + drag.y1) / 2;
        const ang = Math.atan2(drag.y1 - drag.y0, drag.x1 - drag.x0) + Math.PI / 2;
        const geo = gLens(cx, cy, D, D, ang);
        outlineSdf(geo.sdf, geo.bb, 'rgba(140,200,255,0.95)');
        const lf = lensFocal(D, D, num('n'));
        for (const sg of [-1, 1]) {
          const d = sg * (lf.t / 2 + lf.bfd);
          drawFocus(cx + Math.cos(ang) * d, cy + Math.sin(ang) * d, sg > 0 ? `f = ${lf.f.toFixed(1)} cm` : '');
        }
        label(`D = ${D.toFixed(1)} cm`, drag.x1, drag.y1, LABEL, 'left', 10, 0);
      }
    }
    if (drag && drag.kind === 'prism') {
      const r = Math.hypot(drag.x1 - drag.x0, drag.y1 - drag.y0);
      if (r > 0.3) {
        const p = equilateral(drag.x0, drag.y0, r * Math.sqrt(3), Math.atan2(drag.y1 - drag.y0, drag.x1 - drag.x0));
        octx.strokeStyle = 'rgba(140,200,255,0.95)';
        octx.lineWidth = 1.4;
        octx.beginPath();
        p.forEach(([x, y], k) => {
          const [a, b] = S(x, y);
          if (k) octx.lineTo(a, b); else octx.moveTo(a, b);
        });
        octx.closePath();
        octx.stroke();
        label(`side ${(r * Math.sqrt(3)).toFixed(1)} cm · n = ${num('n').toFixed(2)}`, drag.x1, drag.y1, LABEL, 'left', 10, 0);
      }
    }
  }

  function drawChrome() {
    const g = grid;
    if (!g) return;
    const [a, b] = S(-g.W / 2, g.H / 2), [c, d] = S(g.W / 2, -g.H / 2);
    if (a > 1 || b > 1 || c < cssW - 1 || d < cssH - 1) {
      octx.save();
      octx.strokeStyle = 'rgba(45,212,191,0.35)';
      octx.setLineDash([4, 4]);
      octx.strokeRect(a, b, c - a, d - b);
      octx.setLineDash([]);
      octx.font = FONT;
      text('PML absorbing layer outside', a + 4, b - 9, 'rgba(45,212,191,0.6)');
      octx.restore();
    }
    const lambda = num('c') / num('f');
    const px = lambda * cam.zoom;
    if (px > 8 && px < 400) {
      const x0 = 78, y0 = cssH - 26;
      octx.save();
      octx.strokeStyle = 'rgba(214,226,242,0.75)';
      octx.lineWidth = 1.4;
      octx.beginPath();
      for (let k = 0; k <= 40; k++) {
        const s = k / 40;
        const x = x0 + s * px, y = y0 - Math.sin(s * TAU) * 5;
        if (k) octx.lineTo(x, y); else octx.moveTo(x, y);
      }
      octx.stroke();
      octx.lineWidth = 1;
      octx.beginPath();
      octx.moveTo(x0, y0 + 8); octx.lineTo(x0, y0 + 3);
      octx.moveTo(x0 + px, y0 + 8); octx.lineTo(x0 + px, y0 + 3);
      octx.moveTo(x0, y0 + 6); octx.lineTo(x0 + px, y0 + 6);
      octx.stroke();
      octx.font = FONT;
      text(`λ = ${lambda.toFixed(2)} cm`, x0 + px + 8, y0 + 1, LABEL);
      octx.restore();
    }
  }

  function drawOverlay() {
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
    octx.clearRect(0, 0, cssW, cssH);
    octx.font = FONT;
    if (!gpu) {
      text(glError ? 'WebGL2 problem: ' + glError.slice(0, 140) : 'WebGL2 is required for this laboratory.', cssW / 2, cssH / 2, '#fb7185', 'center');
      return;
    }
    if (P().annot) drawAnnotations();
    drawScreen();
    drawSources();
    drawProbe();
    drawTools();
    drawChrome();
  }

  // ─────────────────────────────────────────── GL setup
  function initGL() {
    try {
      gl = glCanvas.getContext('webgl2', { antialias: false, premultipliedAlpha: false, preserveDrawingBuffer: true, alpha: false });
      if (!gl) throw new Error('WebGL2 context could not be created');
      gpu = new WaveGPU(gl);
      if (!gpu.caps.float) host.toast('Float render targets unavailable — using half precision');
      glError = null;
    } catch (e) {
      glError = e instanceof Error ? e.message.split('\n')[0] : String(e);
      console.error(e);
      gpu = null;
    }
  }
  const onLost = (e: Event) => {
    e.preventDefault();
    gpu = null;
    glError = 'WebGL context lost';
  };
  const onRestored = () => {
    initGL();
    grid = null;
    regrid(true);
  };
  const onKeyUp = (e: KeyboardEvent) => {
    shift = e.shiftKey;
  };

  // ─────────────────────────────────────────── the Lab
  const lab: Lab = {
    params: [
      { type: 'range', key: 'c', label: 'Wave speed c₀', min: 10, max: 60, step: 0.5, value: 32, unit: 'cm/s', group: 'Medium', help: 'Phase velocity in open water (n = 1). Inside glass the speed is c₀/n. The time step follows the CFL condition c·Δt/Δx = 0.6.' },
      { type: 'range', key: 'gamma', label: 'Damping γ', min: 0, max: 3, step: 0.01, value: 0, unit: '1/s', group: 'Medium', help: 'Viscous damping term −γ ∂u/∂t: amplitudes decay as e^(−γt/2).' },
      { type: 'range', key: 'n', label: 'Glass index n', min: 1.05, max: 2.5, step: 0.01, value: 1.5, group: 'Medium', digits: 2, help: 'Refractive index n = c₀/c for the glass brush, lens and prism tools. Preset optics follow it live.' },
      { type: 'range', key: 'f', label: 'Frequency f', min: 3, max: 30, step: 0.01, value: 16, unit: 'Hz', scale: 'log', digits: 2, group: 'Sources', help: 'All oscillators are driven by one signal generator (phase-continuous when changed).' },
      { type: 'range', key: 'amp', label: 'Amplitude', min: 0.05, max: 3, step: 0.01, value: 1, scale: 'log', digits: 2, group: 'Sources', help: 'Point sources: |u| one wavelength away. Plane waves: |u| of the launched wave.' },
      { type: 'range', key: 'dphi', label: 'Phase difference Δφ', min: -180, max: 180, step: 1, value: 0, unit: '°', group: 'Sources', help: 'The k-th oscillator is driven with phase k·Δφ (two-source preset: between the two dippers).' },
      { type: 'range', key: 'steer', label: 'Steering angle θ', min: -70, max: 70, step: 0.5, value: 25, unit: '°', group: 'Sources', help: 'Phased array: beam direction (φₖ = −k₀ yₖ sin θ). Snell preset: angle of incidence.' },
      { type: 'range', key: 'mach', label: 'Source speed (Mach)', min: 0, max: 2.2, step: 0.01, value: 0.7, digits: 2, group: 'Sources', help: 'Speed of the moving source as a multiple of c₀. Above 1 a Mach cone forms.' },
      { type: 'button', key: 'tune', label: 'Tune to nearest eigenmode', group: 'Sources', hidden: true, help: 'Sets f to the exact discrete eigenfrequency of the nearest cavity mode.' },
      { type: 'range', key: 'brush', label: 'Brush size', min: 0.2, max: 5, step: 0.05, value: 0.8, unit: 'cm', group: 'Tools', help: 'Diameter of the wall / glass / eraser brush and width of dropped ripples.' },
      {
        type: 'select', key: 'display', label: 'Display', value: 'hybrid', group: 'Display', options: [
          { value: 'amplitude', label: 'Signed amplitude u' },
          { value: 'intensity', label: 'Intensity ⟨u²⟩ (inferno)' },
          { value: 'hybrid', label: 'Wave + intensity' },
          { value: 'ripple', label: 'Ripple tank (lit water)' },
        ],
      },
      { type: 'range', key: 'gain', label: 'Colour gain', min: 0.1, max: 20, step: 0.01, value: 2, scale: 'log', digits: 2, group: 'Display' },
      { type: 'range', key: 'tau', label: 'Intensity averaging τ', min: 0.05, max: 5, step: 0.01, value: 0.35, unit: 's', scale: 'log', digits: 2, group: 'Display', help: 'Time constant of the exponential moving average ⟨2u²⟩.' },
      { type: 'toggle', key: 'annot', label: 'Theory overlay & labels', value: true, group: 'Display' },
      {
        type: 'select', key: 'quality', label: 'Grid quality', value: '512', group: 'Display', help: 'Cells across the tank (plus the absorbing layer). Changing it re-grids the scene and restarts the waves.', options: [
          { value: '256', label: '256 cells (fast)' },
          { value: '512', label: '512 cells' },
          { value: '768', label: '768 cells (fine)' },
        ],
      },
      { type: 'button', key: 'calm', label: 'Calm the water', group: 'Scene', help: 'Zero the wave field (keeps objects and sources). Key: C' },
      { type: 'button', key: 'clearAll', label: 'Remove all objects & sources', group: 'Scene' },
    ],
    tools: [
      { id: 'ripple', label: 'Drop ripple', icon: icons.droplet, hint: 'Click to drop a stone (Gaussian ripple); drag to stir the water. Wheel zooms, right-drag pans.' },
      { id: 'osc', label: 'Oscillator', icon: icons.source, hint: 'Click to place an oscillator (phase k·Δφ); drag one to move it; Shift-click removes it.' },
      { id: 'wall', label: 'Wall', icon: icons.wall, hint: 'Drag to paint a reflecting wall (u = 0). Brush size in the inspector.' },
      { id: 'glass', label: 'Glass', icon: icons.brush, hint: 'Drag to paint glass of index n: waves slow down to c₀/n and refract.' },
      { id: 'erase', label: 'Eraser', icon: icons.eraser, hint: 'Drag to erase walls, glass and sources under the brush.' },
      { id: 'lens', label: 'Convex lens', icon: icons.lens, hint: 'Drag across the aperture: the chord becomes a biconvex lens (R = D); F marks the lensmaker focus.' },
      { id: 'prism', label: 'Prism', icon: icons.triangle, hint: 'Press at the centre and drag out to a corner: an equilateral glass prism of index n.' },
      { id: 'probe', label: 'Probe', icon: icons.probe, hint: 'Click or drag to move the probe: live u(t) with the ±√⟨I⟩ envelope, amplitude and intensity.' },
      { id: 'screen', label: 'Screen', icon: icons.ruler, hint: 'Drag a line: time-averaged intensity along it, drawn in the tank and in Instruments.' },
    ],
    presets: PRESETS.map((p) => ({ id: p.id, label: p.label, description: p.description })),
    equations: [
      { name: 'Damped wave equation', tex: '\\frac{\\partial^2 u}{\\partial t^2} = \\frac{c_0^2}{n(\\mathbf r)^2}\\,\\nabla^2 u \\;-\\; \\gamma\\,\\frac{\\partial u}{\\partial t} \\;+\\; s(\\mathbf r, t)', caption: 'A refractive index n = c₀/c slows the wave inside glass; walls impose u = 0.' },
      { name: 'Leapfrog FDTD (2nd order)', tex: 'u^{n+1}_{ij} = 2u^n_{ij} - u^{n-1}_{ij} + C^2\\big(u^n_{i\\pm1,j} + u^n_{i,j\\pm1} - 4u^n_{ij}\\big),\\quad C = \\frac{c\\,\\Delta t}{\\Delta x} \\le \\frac{1}{\\sqrt 2}', caption: 'Explicit, time-reversible and stable below the 2-D CFL limit; here C = 0.6.' },
      { name: "Young's fringes", tex: '\\Delta y = \\frac{\\lambda L}{d},\\qquad I(\\theta) \\propto \\cos^2\\!\\Big(\\frac{\\pi d \\sin\\theta}{\\lambda}\\Big)\\,\\mathrm{sinc}^2\\!\\Big(\\frac{\\pi a \\sin\\theta}{\\lambda}\\Big)', caption: 'Two slits of width a, distance d apart: bright where the path difference is mλ. Single-slit minima at a sin θ = mλ; grating orders at d sin θ = mλ.' },
      { name: "Snell's law & critical angle", tex: 'n_1 \\sin\\theta_1 = n_2 \\sin\\theta_2, \\qquad \\sin\\theta_c = \\frac{n_2}{n_1}', caption: 'Wavefronts stay continuous across the interface while the wavelength shrinks to λ/n, so the ray bends. Beyond θc all light is reflected.' },
      { name: 'Lensmaker (thick lens)', tex: '\\frac{1}{f} = (n-1)\\left[\\frac{2}{R} - \\frac{(n-1)\\,t}{n R^2}\\right]', caption: 'Focal length of a symmetric biconvex lens of surface radius R and centre thickness t.' },
      { name: 'Doppler shift & Mach cone', tex: "f' = \\frac{f}{1 \\mp v/c}, \\qquad \\sin\\mu = \\frac{c}{v}", caption: 'A moving source compresses the waves ahead of it; above the wave speed the wavefronts pile up into a cone of half-angle μ.' },
      { name: 'Cavity eigenmodes', tex: 'f_{mn} = \\frac{c}{2}\\sqrt{\\Big(\\frac{m}{L_x}\\Big)^2 + \\Big(\\frac{n}{L_y}\\Big)^2}', caption: 'A closed box only rings at discrete frequencies; driving at one builds a standing wave.' },
      { name: 'Perfectly matched layer', tex: '\\partial_x \\;\\to\\; \\frac{1}{1 + \\zeta(x)/s}\\,\\partial_x', caption: 'Complex coordinate stretching outside the tank (Grote–Sim auxiliary fields) makes outgoing waves decay before they can reflect.' },
    ],
    about: `<p>A ripple tank and optical bench in one. The 2-D scalar wave equation is integrated on your GPU with a second-order leapfrog finite-difference time-domain (FDTD) scheme in WebGL2 float textures: about 200 000 cells, advanced several hundred times per simulated second. Each cell carries a refractive index n = c₀/c (glass, lenses, prisms, fibres) and a wall mask (u = 0). Outgoing waves are absorbed by a <b>perfectly matched layer</b> outside the visible tank (Grote–Sim formulation with staggered auxiliary fields), so the tank behaves as if it were open.</p>
<p>Sources are smooth Gaussian forcing terms calibrated with the 2-D Green's function, so a point oscillator gives amplitude A one wavelength away and a plane-wave emitter launches exactly A. Plane waves and beams use a λ/4-spaced quadrature pair that radiates in one direction only. Time-averaged intensity is an exponential moving average of 2u², the pattern a photographic plate would record. The screen compares the measured profile with the Huygens–Fresnel (Rayleigh–Sommerfeld) integral over the apertures.</p>
<p>Approximations: a scalar, non-dispersive medium (no polarisation, no colour dispersion in glass), staircased walls, and the small numerical dispersion of the 5-point Laplacian (about 1 % phase-speed error at 16 cells per wavelength).</p>
<ul><li>Double slit: change the frequency and watch the fringe spacing follow Δy = λL/d; compare "Δy measured" with theory.</li>
<li>Paint glass over one slit: the phase delay shifts the whole fringe pattern sideways.</li>
<li>Doppler: drag the source speed past Mach 1 and the Mach cone snaps into the predicted angle.</li>
<li>Phased array: raise the frequency until d &gt; λ/2 and grating lobes appear.</li></ul>`,

    mount(h) {
      host = h;
      glCanvas = document.createElement('canvas');
      glCanvas.style.touchAction = 'none';
      ov = document.createElement('canvas');
      ov.style.pointerEvents = 'none';
      host.container.append(glCanvas, ov);
      octx = ov.getContext('2d')!;
      initGL();
      detachCam = cam.attach(glCanvas, { minZoom: 2, maxZoom: 400 });
      glCanvas.addEventListener('pointerdown', onDown);
      glCanvas.addEventListener('pointermove', onMove);
      glCanvas.addEventListener('pointerup', onUp);
      glCanvas.addEventListener('pointercancel', onUp);
      glCanvas.addEventListener('pointerleave', onLeave);
      glCanvas.addEventListener('webglcontextlost', onLost);
      glCanvas.addEventListener('webglcontextrestored', onRestored);
      window.addEventListener('keyup', onKeyUp);
      plotProbe = host.createPlot({
        title: 'Probe u(t)', type: 'line', maxPoints: 320, height: 110, xLabel: 's', yLabel: 'u',
        series: [{ name: 'u', color: ACCENT }, { name: '±√⟨I⟩', color: THEORY, dashed: true }, { name: '', color: THEORY, dashed: true }],
      });
      plotScreen = host.createPlot({
        title: 'Intensity along the screen', type: 'xy', height: 130, xLabel: 'cm', yLabel: '⟨I⟩',
        series: [{ name: 'measured', color: ACCENT }, { name: 'Huygens–Fresnel', color: THEORY, dashed: true }],
      });
    },

    unmount() {
      detachCam();
      glCanvas.removeEventListener('pointerdown', onDown);
      glCanvas.removeEventListener('pointermove', onMove);
      glCanvas.removeEventListener('pointerup', onUp);
      glCanvas.removeEventListener('pointercancel', onUp);
      glCanvas.removeEventListener('pointerleave', onLeave);
      glCanvas.removeEventListener('webglcontextlost', onLost);
      glCanvas.removeEventListener('webglcontextrestored', onRestored);
      window.removeEventListener('keyup', onKeyUp);
      try {
        gpu?.dispose();
      } catch {
        /* ignore */
      }
      gpu = null;
      gl?.getExtension('WEBGL_lose_context')?.loseContext();
      gl = null;
    },

    resize(w, h, d) {
      cssW = Math.max(1, w);
      cssH = Math.max(1, h);
      dpr = d;
      for (const c of [glCanvas, ov]) {
        c.width = Math.max(1, Math.round(cssW * d));
        c.height = Math.max(1, Math.round(cssH * d));
      }
      try {
        regrid();
      } catch (e) {
        console.error(e);
      }
    },

    update(dt) {
      if (!gpu || !grid || !presetLoaded) return;
      try {
        const c0 = num('c');
        const h = stepFor(grid, c0);
        const omega = TAU * num('f');
        acc = Math.min(acc + dt, 0.25);
        let nReal = Math.floor(acc / h);
        acc -= nReal * h;
        if (nReal > MAX_STEPS) { nReal = MAX_STEPS; acc = 0; }
        let nPre = 0;
        if (preroll > 0) {
          nPre = Math.min(Math.ceil(preroll / h), PRE_STEPS);
          preroll -= nPre * h;
        }
        for (let k = 0; k < nReal + nPre; k++) stepOnce(h, c0, omega);
      } catch (e) {
        console.error(e);
      }
    },

    render() {
      try {
        if (gpu && grid) {
          readBack();
          const z = cam.zoom * dpr;
          const sx = 1 / (z * grid.dx);
          const ox = (-cssW / 2 / cam.zoom + cam.cx) / grid.dx + grid.nx / 2 - 0.5;
          const oy = (-cssH / 2 / cam.zoom + cam.cy) / grid.dx + grid.ny / 2 - 0.5;
          gpu.display({
            map: [sx, sx, ox, oy],
            mode: DISPLAY_MODES[String(P().display)] ?? 0,
            gain: num('gain'),
            pxCells: sx,
            time: t,
            width: glCanvas.width,
            height: glCanvas.height,
          });
        }
        drawOverlay();
      } catch (e) {
        console.error(e);
      }
    },

    onParam(key, value) {
      try {
        if (key === 'quality') regrid(true);
        else if (key === 'n') {
          if (scene.shapes.some((s) => s.live)) rebuildMaterials();
        } else if (key === 'steer') {
          const info = scene.info;
          if (info.type === 'snell' && scene.lines.length) scene.lines[0] = { ...snellBeam(info, rad(Number(value))), t0: scene.lines[0].t0 };
        } else if (key === 'calm') {
          gpu?.clear();
        } else if (key === 'clearAll') {
          scene.shapes = [];
          scene.points = [];
          scene.lines = [];
          scene.info = { type: 'none' };
          userLenses = [];
          userOsc = 0;
          rebuildMaterials();
          host.setParamVisible('tune', false);
        } else if (key === 'tune') {
          tuneCavity();
        }
      } catch (e) {
        console.error(e);
      }
    },

    onTool() {
      drag = null;
    },

    loadPreset(id) {
      try {
        loadPresetImpl(id);
      } catch (e) {
        console.error(e);
      }
    },

    reset() {
      lab.loadPreset(presetId);
    },

    readouts(): Readout[] {
      const c0 = num('c'), f = num('f');
      const lambda = c0 / f;
      const out: Readout[] = [
        { label: 'Wavelength λ = c/f', value: fmt(lambda, 4), unit: 'cm', color: ACCENT },
        { label: 'f · c₀', value: `${fmt(f, 4)} Hz · ${fmt(c0, 3)}`, unit: 'cm/s' },
      ];
      if (grid) out.push({ label: 'Grid', value: `${grid.nvx}×${grid.nvy} · ${(lambda / grid.dx).toFixed(1)} cells/λ` });
      out.push({ label: 'Sources', value: `${scene.points.length} point · ${scene.lines.length} line` });
      if (scene.probe) out.push({ label: 'Probe A · ⟨I⟩', value: `${fmt(Math.sqrt(probeI), 3)} · ${fmt(probeI, 3)}` });
      const info = scene.info;
      const n = num('n');
      if (info.type === 'slits' && scene.screen) {
        const xs = info.bx + info.tw / 2;
        const L = scene.screen[0] - xs;
        if (presetId === 'young') {
          const ex = twoSlitMaxima(info.d, L, lambda).find((m) => m.m === 1);
          out.push({ label: 'Δy = λL/d (small angle)', value: fmt((lambda * L) / info.d, 4), unit: 'cm', color: THEORY });
          if (ex) out.push({ label: 'Δy exact (path diff = λ)', value: fmt(ex.y, 4), unit: 'cm', color: THEORY });
          out.push({ label: 'Δy measured', value: measured.dy ?? '…', unit: 'cm', color: ACCENT });
        } else if (presetId === 'single') {
          const th = lambda < info.a ? Math.asin(lambda / info.a) : NaN;
          out.push({ label: 'θ₁ = asin(λ/a)', value: Number.isFinite(th) ? `${deg(th).toFixed(2)}°` : 'none', color: THEORY });
          out.push({ label: 'y₁ = L tan θ₁', value: Number.isFinite(th) ? fmt(L * Math.tan(th), 4) : '—', unit: 'cm', color: THEORY });
          out.push({ label: 'y₁ measured', value: measured.y1 ?? '…', unit: 'cm', color: ACCENT });
        } else {
          const s1 = lambda / info.d;
          out.push({ label: 'θ₁ = asin(λ/d)', value: s1 < 1 ? `${deg(Math.asin(s1)).toFixed(2)}°` : 'evanescent', color: THEORY });
          out.push({ label: 'θ₂ = asin(2λ/d)', value: 2 * s1 < 1 ? `${deg(Math.asin(2 * s1)).toFixed(2)}°` : 'evanescent', color: THEORY });
        }
      } else if (info.type === 'lens') {
        const fpar = info.R0 / (n - 1);
        out.push({ label: 'f = R₀/(n−1) (paraxial)', value: fmt(fpar, 4), unit: 'cm', color: THEORY });
        out.push({ label: 'geometric focus x', value: fmt(info.vx + fpar, 4), unit: 'cm', color: THEORY });
        out.push({ label: 'peak x, Huygens–Fresnel', value: measured.focusTh ?? '…', unit: 'cm', color: THEORY });
        out.push({ label: 'peak x measured', value: measured.focus ?? '…', unit: 'cm', color: ACCENT });
      } else if (info.type === 'snell') {
        const th1 = rad(num('steer'));
        const s2 = Math.sin(th1) / n;
        out.push({ label: 'θ₁ (incidence)', value: `${num('steer').toFixed(1)}°`, color: THEORY });
        out.push({ label: 'θ₂ = asin(sin θ₁ / n)', value: s2 < 1 ? `${deg(Math.asin(s2)).toFixed(2)}°` : '—', color: THEORY });
        out.push({ label: 'θc = asin(1/n)', value: `${deg(Math.asin(1 / n)).toFixed(2)}°`, color: THEORY });
        out.push({ label: 'λ in glass = λ/n', value: fmt(lambda / n, 3), unit: 'cm' });
      } else if (info.type === 'prism') {
        const dmin = 2 * Math.asin(Math.min(1, n * Math.sin(Math.PI / 6))) - Math.PI / 3;
        out.push({ label: 'δmin = 2 asin(n sin 30°) − 60°', value: n * 0.5 < 1 ? `${deg(dmin).toFixed(2)}°` : 'TIR', color: THEORY });
        const path = traceConvex(info.pts, n, info.bx, info.by, Math.cos(info.ang), Math.sin(info.ang), 50);
        if (path.length >= 2) {
          const [ax, ay] = path[path.length - 2], [bx, by] = path[path.length - 1];
          out.push({ label: 'δ for this beam (ray trace)', value: `${Math.abs(deg(Math.atan2(by - ay, bx - ax) - info.ang)).toFixed(2)}°`, color: THEORY });
        }
      } else if (info.type === 'doppler') {
        const M = num('mach');
        out.push({ label: "f′ ahead = f/(1−M)", value: M < 1 ? fmt(f / (1 - M), 4) : '— (supersonic)', unit: M < 1 ? 'Hz' : '', color: THEORY });
        out.push({ label: "f′ behind = f/(1+M)", value: fmt(f / (1 + M), 4), unit: 'Hz', color: THEORY });
        out.push({ label: 'Mach angle μ = asin(1/M)', value: M > 1 ? `${deg(Math.asin(1 / M)).toFixed(2)}°` : 'no cone (M < 1)', color: THEORY });
      } else if (info.type === 'cavity') {
        const md = nearestMode();
        if (md) {
          out.push({ label: `mode (${md.m}, ${md.k}) f continuum`, value: fmt(md.fc, 5), unit: 'Hz', color: THEORY });
          out.push({ label: `mode (${md.m}, ${md.k}) f on grid`, value: fmt(md.fd, 5), unit: 'Hz', color: THEORY });
          out.push({ label: 'detuning f − f_mn', value: fmt(f - md.fd, 3), unit: 'Hz' });
        }
      } else if (info.type === 'array') {
        out.push({ label: 'steering θ', value: `${num('steer').toFixed(1)}°`, color: THEORY });
        out.push({ label: 'element pitch d/λ', value: (info.d / lambda).toFixed(3), color: info.d / lambda > 0.5 ? '#fb7185' : undefined });
        out.push({ label: 'beamwidth ≈ λ/(N d cos θ)', value: `${deg(lambda / (info.N * info.d * Math.cos(rad(num('steer'))))).toFixed(1)}°` });
      } else if (info.type === 'twosrc') {
        out.push({ label: 'd/λ', value: (info.d / lambda).toFixed(3), color: THEORY });
        out.push({ label: 'nodal lines', value: String(2 * Math.floor(info.d / lambda + 0.5)), color: THEORY });
      }
      return out.slice(0, 9);
    },

    clock: () => `t = ${t.toFixed(2)} s`,

    onKey(e) {
      if (e.key === 'c' || e.key === 'C') {
        gpu?.clear();
        return true;
      }
      if (e.key === 'm' || e.key === 'M') {
        const order = ['amplitude', 'hybrid', 'intensity', 'ripple'];
        const i = order.indexOf(String(P().display));
        host.setParam('display', order[(i + 1) % order.length]);
        return true;
      }
      return false;
    },
  };
  return lab;
}
