/**
 * ELECTROMAGNETISM — 2D electrostatics, magnetostatics and charged-particle
 * dynamics. Engine: ./engine.ts (DOM-free). Field lines: ./fieldlines.ts.
 * GPU potential map: ./glmap.ts. Overlay: ./render.ts. Presets: ./presets.ts.
 */
import { Camera2D } from '../../core/camera';
import { icons } from '../../core/icons';
import { drift, fmt } from '../../core/math';
import type { Lab, LabHost, ParamValue, Plot, Readout } from '../../core/types';
import { chargeRadius, distToSeg, FOUR_PI_K, MP_IN_U, SPECIES, World } from './engine';
import type { Charge, Emitter, Source } from './engine';
import { traceFieldLines } from './fieldlines';
import type { FieldLine } from './fieldlines';
import { computeScales, FieldMapGL } from './glmap';
import type { MapScales } from './glmap';
import { BASE_PARAMS, buildPreset, PRESETS } from './presets';
import type { PresetResult } from './presets';
import { Painter, renderCpuMap } from './render';
import type { Flash, Overlay } from './render';

type Drag =
  | { t: 'none' }
  | { t: 'move'; id: number; ox: number; oy: number; moved: boolean }
  | { t: 'stripEnd'; id: number; end: 1 | 2 }
  | { t: 'gaussHandle'; i: number }
  | { t: 'gaussMove'; lx: number; ly: number }
  | { t: 'plate'; x0: number; y0: number; x1: number; y1: number }
  | { t: 'dipole'; x0: number; y0: number; x1: number; y1: number }
  | { t: 'sling'; x0: number; y0: number; x1: number; y1: number }
  | { t: 'erase' }
  | { t: 'probe' };

type PickKind = 'charge' | 'wire' | 'strip' | 'stripEnd' | 'emitter' | 'gaussHandle' | 'gaussCurve';
interface Pick {
  kind: PickKind;
  id: number;
  sub: number;
}

const PLATE_ICON = '<path d="M3 8.5h18" stroke-width="2.4"/><path d="M3 15.5h18" stroke-width="2.4"/><path d="M8 10.5v3M12 10.5v3M16 10.5v3" stroke-width="1.2"/>';
const SLING_ICON = '<circle cx="5.5" cy="18.5" r="2.2"/><path d="M7.3 16.7L19 5"/><path d="M12.5 5H19v6.5"/><path d="M3 12c1.5-1 3-1 4.5 0" stroke-dasharray="1.5 2"/>';

export default function createLab(): Lab {
  let host: LabHost;
  let glCanvas: HTMLCanvasElement;
  let canvas: HTMLCanvasElement;
  let painter: Painter;
  let fmap: FieldMapGL;
  let cpuCanvas: HTMLCanvasElement | null = null;
  let dpr = 1;
  let glScale = 1;
  let vw = 1, vh = 1;
  const cam = new Camera2D({ flipY: true });
  let detachCam: () => void = () => {};
  const world = new World({ seed: 20261130 });
  let preset: PresetResult = { view: [-12, -7.5, 12, 7.5], params: {}, special: 'none' };
  let presetId = PRESETS[0].id;
  let accent = '#38bdf8';

  // plots
  let plotKE: Plot, plotV: Plot, plotR: Plot, plotMS: Plot;
  let plotTimer = 0, slowTimer = 0;

  // interaction
  let drag: Drag = { t: 'none' };
  let hover: { x: number; y: number } | null = null;
  let probePin: { x: number; y: number } | null = null;
  let selectedId = 0, hoverId = 0;
  let gaussHandles: number[] | null = null;
  let gaussCurve = new Float64Array(0);
  let gaussN = 0;
  let gaussFlux = { flux: 0, qEnc: 0 };
  let focusId = 0;
  let flashes: Flash[] = [];
  let slingPrev: { key: string; pts: Float32Array; n: number } = { key: '', pts: new Float32Array(0), n: 0 };
  let lastRender = 0;

  // caches
  let lines: FieldLine[] = [];
  let linesKey = '';
  let linesAt = 0;
  let scales: MapScales = { Vs: 1, Umax: 1, lin: false, Es: 1, Emax: 10, Bs: 1, Bmax: 10, dA: 0 };
  let mapKey = '';
  let frame = 0;
  let freeE0 = NaN, freeE0Key = '';
  let e0Key = '';
  const f8 = new Float64Array(8);

  const P = () => host.params;
  const num = (k: string) => P()[k] as number;
  const bool = (k: string) => !!P()[k];
  const realNow = () => performance.now() / 1000;

  // ───────────────────────────────────────── helpers
  function syncParams() {
    const E = num('extE'), a = (num('extAngle') * Math.PI) / 180;
    let ex = E * Math.cos(a), ey = E * Math.sin(a);
    if (Math.abs(ex) < 1e-12) ex = 0;
    if (Math.abs(ey) < 1e-12) ey = 0;
    const bz = num('extBz');
    if (ex !== world.extEx || ey !== world.extEy || bz !== world.extBz) {
      world.extEx = ex;
      world.extEy = ey;
      world.extBz = bz;
      world.touch();
    }
    if (world.soft !== num('softening')) {
      world.soft = num('softening');
      world.touch();
    }
    world.absorb = bool('absorb');
    world.cooling = num('cooling');
    const tc = Math.round(num('trail'));
    if (tc !== world.trailCap) {
      world.trailCap = tc;
      for (const p of world.particles) p.trail.resize(tc);
    }
  }

  /** frame the preset's view rectangle inside the area not covered by the host overlays */
  function fitView() {
    const [x0, y0, x1, y1] = preset.view;
    const w = Math.abs(x1 - x0), h = Math.abs(y1 - y0);
    const zoom = Math.max(1e-3, Math.min((vw - 150) / w, (vh - 150) / h));
    cam.zoom = zoom;
    cam.cx = (x0 + x1) / 2 - 18 / zoom;
    cam.cy = (y0 + y1) / 2 + 4 / zoom;
  }

  /** closed Catmull–Rom spline through the Gauss-loop handles */
  function gaussRebuild() {
    if (!gaussHandles) {
      gaussN = 0;
      return;
    }
    const H = gaussHandles, m = H.length / 2, SUB = 16;
    gaussN = m * SUB;
    if (gaussCurve.length !== gaussN * 2) gaussCurve = new Float64Array(gaussN * 2);
    for (let i = 0; i < m; i++) {
      const i0 = (i - 1 + m) % m, i2 = (i + 1) % m, i3 = (i + 2) % m;
      for (let s = 0; s < SUB; s++) {
        const t = s / SUB, t2 = t * t, t3 = t2 * t;
        for (let k = 0; k < 2; k++) {
          const p0 = H[i0 * 2 + k], p1 = H[i * 2 + k], p2 = H[i2 * 2 + k], p3 = H[i3 * 2 + k];
          gaussCurve[(i * SUB + s) * 2 + k] = 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
        }
      }
    }
  }

  function objAt(wx: number, wy: number): Pick | null {
    const tol = 7 / cam.zoom;
    if (gaussHandles) {
      for (let i = 0; i < gaussHandles.length / 2; i++)
        if (Math.hypot(wx - gaussHandles[i * 2], wy - gaussHandles[i * 2 + 1]) < 9 / cam.zoom) return { kind: 'gaussHandle', id: 0, sub: i };
    }
    let best: Pick | null = null;
    let bd = Infinity;
    for (const c of world.charges) {
      const d = Math.hypot(wx - c.x, wy - c.y) - Math.max(chargeRadius(c.q), 6 / cam.zoom);
      if (d < tol && d < bd) {
        bd = d;
        best = { kind: 'charge', id: c.id, sub: 0 };
      }
    }
    for (const w of world.wires) {
      const d = Math.hypot(wx - w.x, wy - w.y) - Math.max(0.3, 7 / cam.zoom);
      if (d < tol && d < bd) {
        bd = d;
        best = { kind: 'wire', id: w.id, sub: 0 };
      }
    }
    if (best) return best;
    for (const s of world.strips) {
      if (Math.hypot(wx - s.x1, wy - s.y1) < 9 / cam.zoom) return { kind: 'stripEnd', id: s.id, sub: 1 };
      if (Math.hypot(wx - s.x2, wy - s.y2) < 9 / cam.zoom) return { kind: 'stripEnd', id: s.id, sub: 2 };
      if (distToSeg(wx, wy, s.x1, s.y1, s.x2, s.y2) < tol) return { kind: 'strip', id: s.id, sub: 0 };
    }
    for (const e of world.emitters) {
      if (!e.visible) continue;
      const lx = Math.cos(e.dir), ly = Math.sin(e.dir);
      const along = (wx - e.x) * lx + (wy - e.y) * ly, perp = -(wx - e.x) * ly + (wy - e.y) * lx;
      const len = Math.max(26 / cam.zoom, 1.1);
      if (along < 0.2 && along > -len - 0.2 && Math.abs(perp) < e.spread + 0.4) return { kind: 'emitter', id: e.id, sub: 0 };
    }
    if (gaussHandles) {
      for (let i = 0; i < gaussN; i++) {
        const j = (i + 1) % gaussN;
        if (distToSeg(wx, wy, gaussCurve[i * 2], gaussCurve[i * 2 + 1], gaussCurve[j * 2], gaussCurve[j * 2 + 1]) < tol) return { kind: 'gaussCurve', id: 0, sub: 0 };
      }
    }
    return null;
  }

  function describe(o: Source | Emitter | null): string {
    if (!o) return '';
    if ('kind' in o) {
      if (o.kind === 'charge') return `charge ${o.q >= 0 ? '+' : '−'}${Math.abs(o.q).toFixed(1)} e · ${o.fixed ? 'fixed' : 'free'}`;
      if (o.kind === 'wire') return `wire I = ${o.I >= 0 ? '+' : '−'}${Math.abs(o.I).toFixed(0)} A ${o.I >= 0 ? '⊙' : '⊗'}`;
      if (o.kind === 'strip') return `plate σ = ${o.sigma >= 0 ? '+' : '−'}${Math.abs(o.sigma).toFixed(2)}`;
      return `background ρ = ${o.rho.toFixed(3)}`;
    }
    return `${o.label || 'emitter'} · U = ${fmt(o.U, 3)} V`;
  }

  function adjust(o: Source | Emitter, dir: number) {
    if ('kind' in o) {
      if (o.kind === 'charge') {
        const a = Math.abs(o.q);
        const step = a < 2 ? 0.5 : a < 20 ? 1 : 5;
        let q = Math.round((o.q + dir * step) / 0.5) * 0.5;
        if (q === 0) q = dir * 0.5;
        o.q = Math.max(-200, Math.min(200, q));
      } else if (o.kind === 'wire') {
        let I = Math.round(o.I + dir);
        if (I === 0) I = dir;
        o.I = Math.max(-100, Math.min(100, I));
      } else if (o.kind === 'strip') {
        let s = Math.round((o.sigma + dir * 0.1) * 10) / 10;
        if (Math.abs(s) < 1e-9) s = dir * 0.1;
        o.sigma = Math.max(-10, Math.min(10, s));
      } else o.rho = Math.round((o.rho + dir * 0.005) * 1000) / 1000;
    } else o.U = Math.max(0.01, o.U * (1 + 0.1 * dir));
    world.touch();
    host.setStatus(describe(o) + '   (scroll to change)');
  }

  function eraseAt(wx: number, wy: number, r: number) {
    for (const c of world.charges.slice()) if (Math.hypot(c.x - wx, c.y - wy) < r + chargeRadius(c.q)) world.removeSource(c.id);
    for (const w of world.wires.slice()) if (Math.hypot(w.x - wx, w.y - wy) < r + 0.3) world.removeSource(w.id);
    for (const s of world.strips.slice()) if (distToSeg(wx, wy, s.x1, s.y1, s.x2, s.y2) < r) world.removeSource(s.id);
    for (const e of world.emitters.slice()) if (e.visible && Math.hypot(e.x - wx, e.y - wy) < r + 0.6) world.removeSource(e.id);
    for (const p of world.particles) if (Math.hypot(p.x - wx, p.y - wy) < r) p.alive = false;
    if (!world.findSource(selectedId)) selectedId = 0;
  }

  function newestAlive(): number {
    let best = 0;
    for (const p of world.particles) if (p.alive && p.id > best) best = p.id;
    return best;
  }

  // ───────────────────────────────────────── pointer
  const toW = (e: PointerEvent | WheelEvent) => cam.toWorld(e.offsetX, e.offsetY);

  const onDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    const [wx, wy] = toW(e);
    canvas.setPointerCapture(e.pointerId);
    const tool = host.tool;
    hover = { x: wx, y: wy };
    if (tool === 'plus' || tool === 'minus') {
      const q = (tool === 'plus' ? 1 : -1) * num('qPlace');
      const c = world.addCharge(wx, wy, q, { fixed: !bool('placeFree'), m: 1 });
      selectedId = c.id;
      drag = { t: 'move', id: c.id, ox: 0, oy: 0, moved: false };
    } else if (tool === 'wire') {
      const I = num('wireI') * (P().wireDir === 'in' ? -1 : 1);
      const w = world.addWire(wx, wy, I);
      selectedId = w.id;
      drag = { t: 'move', id: w.id, ox: 0, oy: 0, moved: false };
    } else if (tool === 'dipole') drag = { t: 'dipole', x0: wx, y0: wy, x1: wx, y1: wy };
    else if (tool === 'plate') drag = { t: 'plate', x0: wx, y0: wy, x1: wx, y1: wy };
    else if (tool === 'launch') drag = { t: 'sling', x0: wx, y0: wy, x1: wx, y1: wy };
    else if (tool === 'probe') {
      probePin = { x: wx, y: wy };
      drag = { t: 'probe' };
    } else if (tool === 'eraser') {
      eraseAt(wx, wy, 14 / cam.zoom);
      drag = { t: 'erase' };
    } else if (tool === 'select') {
      const o = objAt(wx, wy);
      if (!o) {
        selectedId = 0;
        host.setStatus(null);
        drag = { t: 'none' };
        return;
      }
      if (o.kind === 'gaussHandle') drag = { t: 'gaussHandle', i: o.sub };
      else if (o.kind === 'gaussCurve') drag = { t: 'gaussMove', lx: wx, ly: wy };
      else if (o.kind === 'stripEnd') {
        selectedId = o.id;
        drag = { t: 'stripEnd', id: o.id, end: o.sub === 1 ? 1 : 2 };
      } else {
        selectedId = o.id;
        const src = world.findSource(o.id);
        if (src) {
          const sx = 'x' in src ? src.x : (src.x1 + src.x2) / 2;
          const sy = 'y' in src ? src.y : (src.y1 + src.y2) / 2;
          drag = { t: 'move', id: o.id, ox: sx - wx, oy: sy - wy, moved: false };
          host.setStatus(describe(src) + '   (scroll to change, Del to delete)');
        }
      }
    }
  };

  const onMove = (e: PointerEvent) => {
    const [wx, wy] = toW(e);
    hover = { x: wx, y: wy };
    const tool = host.tool;
    if (drag.t === 'none') {
      if (tool === 'select' || tool === 'eraser') {
        const o = objAt(wx, wy);
        hoverId = o && o.id ? o.id : 0;
        if (tool === 'select') canvas.style.cursor = o ? 'grab' : 'default';
      } else hoverId = 0;
      return;
    }
    switch (drag.t) {
      case 'move': {
        const src = world.findSource(drag.id);
        if (!src) {
          drag = { t: 'none' };
          break;
        }
        const nx = wx + drag.ox, ny = wy + drag.oy;
        if ('kind' in src && src.kind === 'strip') {
          const cx = (src.x1 + src.x2) / 2, cy = (src.y1 + src.y2) / 2;
          src.x1 += nx - cx;
          src.x2 += nx - cx;
          src.y1 += ny - cy;
          src.y2 += ny - cy;
        } else if ('x' in src) {
          src.x = nx;
          src.y = ny;
          if ('kind' in src && src.kind === 'charge') {
            src.vx = src.vy = 0;
            src.trail?.clear();
          }
        }
        drag.moved = true;
        if (tool === 'select') canvas.style.cursor = 'grabbing';
        world.touch();
        break;
      }
      case 'stripEnd': {
        const id = drag.id;
        const s = world.strips.find((x) => x.id === id);
        if (!s) {
          drag = { t: 'none' };
          break;
        }
        if (drag.end === 1) {
          s.x1 = wx;
          s.y1 = wy;
        } else {
          s.x2 = wx;
          s.y2 = wy;
        }
        world.touch();
        break;
      }
      case 'gaussHandle':
        if (gaussHandles) {
          gaussHandles[drag.i * 2] = wx;
          gaussHandles[drag.i * 2 + 1] = wy;
          gaussRebuild();
        }
        break;
      case 'gaussMove':
        if (gaussHandles) {
          const dx = wx - drag.lx, dy = wy - drag.ly;
          for (let i = 0; i < gaussHandles.length; i += 2) {
            gaussHandles[i] += dx;
            gaussHandles[i + 1] += dy;
          }
          drag.lx = wx;
          drag.ly = wy;
          gaussRebuild();
        }
        break;
      case 'plate':
      case 'dipole':
      case 'sling':
        drag.x1 = wx;
        drag.y1 = wy;
        break;
      case 'probe':
        probePin = { x: wx, y: wy };
        break;
      case 'erase':
        eraseAt(wx, wy, 14 / cam.zoom);
        break;
    }
  };

  const onUp = (e: PointerEvent) => {
    const d = drag;
    drag = { t: 'none' };
    try {
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    } catch {
      /* ignore */
    }
    if (d.t === 'plate') {
      let { x0, x1, y1 } = d;
      const y0 = d.y0;
      if (Math.hypot(x1 - x0, y1 - y0) < 0.3) {
        x0 -= 3;
        x1 = x0 + 6;
        y1 = y0;
      }
      const s = world.addStrip(x0, y0, x1, y1, (P().plateSign === '-' ? -1 : 1) * num('plateSigma'));
      selectedId = s.id;
    } else if (d.t === 'dipole') {
      let { x0, x1, y1 } = d;
      const y0 = d.y0;
      if (Math.hypot(x1 - x0, y1 - y0) < 0.3) {
        x0 -= 1;
        x1 = x0 + 2;
        y1 = y0;
      }
      const q = num('qPlace');
      world.addCharge(x0, y0, q, { fixed: !bool('placeFree') });
      world.addCharge(x1, y1, -q, { fixed: !bool('placeFree') });
    } else if (d.t === 'sling') {
      const L = Math.hypot(d.x1 - d.x0, d.y1 - d.y0);
      const spId = P().species as string;
      const sp = SPECIES[spId] ?? SPECIES.proton;
      const U = num('slingScale') * L * L;
      const v = Math.sqrt((2 * Math.abs(sp.q) * U) / sp.m);
      const ux = L > 1e-9 ? (d.x1 - d.x0) / L : 1, uy = L > 1e-9 ? (d.y1 - d.y0) / L : 0;
      const p = world.addParticle(spId, d.x0, d.y0, v * ux, v * uy, { user: true, track: !!world.scatter });
      if (p) {
        focusId = p.id;
        plotKE.clear();
      }
    }
    if (host.tool === 'select') canvas.style.cursor = 'default';
  };

  const onLeave = () => {
    if (drag.t === 'none') hover = null;
  };

  const onWheel = (e: WheelEvent) => {
    if (!(host.tool === 'select' || e.shiftKey)) return;
    const [wx, wy] = toW(e);
    const o = objAt(wx, wy);
    if (!o || !o.id) return;
    const src = world.findSource(o.id);
    if (!src) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    selectedId = o.id;
    adjust(src, e.deltaY < 0 ? 1 : -1);
  };

  // ───────────────────────────────────────── per-frame derived data
  function refreshLines(now: number) {
    if (!bool('showLines')) {
      lines = [];
      linesKey = '';
      return;
    }
    const [x0, y0, x1, y1] = cam.bounds();
    const q = (x1 - x0) / 16;
    const free = world.hasFree();
    const key = `${world.version}|${num('lineDensity')}|${Math.round(x0 / q)}|${Math.round(y0 / q)}|${Math.round(Math.log(x1 - x0) * 12)}|${free ? frame : ''}`;
    if (key === linesKey) return;
    if (linesKey !== '' && now - linesAt < (free ? 0.1 : 0.04)) return;
    linesKey = key;
    linesAt = now;
    lines = traceFieldLines(world, { bounds: [x0, y0, x1, y1], density: num('lineDensity'), maxLines: 220, maxEvals: free ? 250000 : 900000 });
  }

  function refreshMap() {
    const free = world.hasFree();
    const key = `${world.version}|${cam.cx.toFixed(4)}|${cam.cy.toFixed(4)}|${cam.zoom.toFixed(4)}|${P().mapMode}|${bool('showMap')}|${bool('showContours')}|${num('contours')}|${bool('showB')}|${num('lineDensity')}|${glCanvas.width}x${glCanvas.height}|${free ? frame : ''}`;
    if (key === mapKey) return;
    mapKey = key;
    const s = computeScales(world, cam, 0.15, num('lineDensity'));
    if (free && scales.Vs > 0 && frame > 2) {
      const a = 0.1;
      scales = { ...s, Vs: scales.Vs * (1 - a) + s.Vs * a, Umax: scales.Umax * (1 - a) + s.Umax * a };
    } else scales = s;
    const mode = P().mapMode === 'E' ? 1 : P().mapMode === 'B' ? 2 : 0;
    if (fmap.ok) {
      fmap.render(world, cam, glScale, { mode, showMap: bool('showMap'), showContours: bool('showContours'), levels: num('contours'), showB: bool('showB'), scales, soft: 0.15 });
    } else {
      if (!cpuCanvas) cpuCanvas = document.createElement('canvas');
      if (!free || frame % 6 === 0) renderCpuMap(cpuCanvas, world, cam, scales, num('contours'), bool('showMap'), bool('showContours'));
    }
  }

  function slingPreview(): { pts: Float32Array; n: number; U: number; v: number } {
    if (drag.t !== 'sling') return { pts: new Float32Array(0), n: 0, U: 0, v: 0 };
    const d = drag;
    const L = Math.hypot(d.x1 - d.x0, d.y1 - d.y0);
    const spId = P().species as string;
    const sp = SPECIES[spId] ?? SPECIES.proton;
    const U = num('slingScale') * L * L;
    const v = Math.sqrt((2 * Math.abs(sp.q) * U) / sp.m);
    const key = `${d.x0},${d.y0},${d.x1},${d.y1},${spId},${world.version},${num('slingScale')}`;
    if (key !== slingPrev.key && L > 1e-6) {
      const ux = (d.x1 - d.x0) / L, uy = (d.y1 - d.y0) / L;
      const [bx0, by0, bx1, by1] = cam.bounds();
      const span = Math.max(bx1 - bx0, by1 - by0);
      // long enough to cross the view a few times, or ~5 gyrations
      const fB = Math.abs(world.extBz) + world.regions.reduce((m, r) => Math.max(m, Math.abs(r.bz)), 0);
      const Tg = fB > 0 ? (2 * Math.PI * sp.m) / (Math.abs(sp.q) * fB) : Infinity;
      const maxT = Math.min((3 * span) / Math.max(v, 1e-3), Tg * 5, 60);
      const tr = world.preview(spId, d.x0, d.y0, v * ux, v * uy, maxT, 1500, span / 400);
      const n = tr.len;
      const pts = new Float32Array(n * 2);
      for (let k = 0; k < n; k++) {
        const i = tr.idx(k);
        pts[k * 2] = tr.buf[i];
        pts[k * 2 + 1] = tr.buf[i + 1];
      }
      slingPrev = { key, pts, n };
    }
    return { pts: slingPrev.pts, n: slingPrev.n, U, v };
  }

  function updatePlots(dtReal: number) {
    plotTimer += dtReal;
    slowTimer += dtReal;
    if (plotTimer > 1 / 15) {
      plotTimer = 0;
      const fp = world.particles.find((p) => p.id === focusId);
      if (fp && !host.paused) {
        const ke = 0.5 * fp.m * (fp.vx * fp.vx + fp.vy * fp.vy + fp.vz * fp.vz);
        plotKE.push(world.t, [ke, fp.KE0]);
      }
    }
    if (slowTimer > 0.2) {
      slowTimer = 0;
      // potential profile along the horizontal line through the view centre
      const [x0, , x1] = cam.bounds();
      const N = 240;
      const xs = new Float64Array(N), vs = new Float64Array(N);
      const abs: number[] = [];
      for (let i = 0; i < N; i++) {
        const x = x0 + ((i + 0.5) / N) * (x1 - x0);
        xs[i] = x;
        vs[i] = world.potential(x, cam.cy, 0, 0.15);
        abs.push(Math.abs(vs[i]));
      }
      abs.sort((a, b) => a - b);
      const clip = Math.max(1e-6, abs[Math.floor(N * 0.9)] * 1.6);
      for (let i = 0; i < N; i++) vs[i] = Math.max(-clip, Math.min(clip, vs[i]));
      plotV.setSeries(0, xs, vs);
      plotV.setTitle(`Potential V(x) along y = ${cam.cy.toFixed(1)} u`);
      if (preset.special === 'rutherford' && world.scatter) {
        const recs = world.scatter.records;
        const bs = recs.map((r) => r.b), th = recs.map((r) => (r.theta * 180) / Math.PI);
        plotR.setSeries(0, bs, th);
        const dm = recs.length ? recs.reduce((a, r) => a + r.d, 0) / recs.length : 1.21;
        const tb: number[] = [], tt: number[] = [];
        for (let i = 1; i <= 120; i++) {
          const b = (i / 120) * 4.6;
          tb.push(b);
          tt.push((2 * Math.atan(dm / (2 * b)) * 180) / Math.PI);
        }
        plotR.setSeries(1, tb, tt);
      }
      if (preset.special === 'massspec' && preset.massspec) {
        const det = world.barriers.find((b) => b.kind === 'detector');
        if (det) {
          const bins = new Float64Array(100);
          const { B, v0, yEntry } = preset.massspec;
          for (const h of det.hits) {
            const r = (yEntry - h.y) / 2;
            const mu = ((B * r) / v0) * MP_IN_U;
            const i = Math.floor(((mu - 19) / 4) * 100);
            if (i >= 0 && i < 100) bins[i]++;
          }
          plotMS.setHistogram(bins, 19, 23);
        }
      }
    }
  }

  // ───────────────────────────────────────── the lab
  const lab: Lab = {
    params: [
      { type: 'toggle', key: 'showMap', label: 'Field map', value: true, group: 'Display', help: 'GPU heat-map of the selected quantity' },
      {
        type: 'select', key: 'mapMode', label: 'Map quantity', value: 'V', group: 'Display',
        options: [{ value: 'V', label: 'Potential V' }, { value: 'E', label: '|E| (log)' }, { value: 'B', label: '|B| in-plane (log)' }],
      },
      { type: 'toggle', key: 'showContours', label: 'Equipotentials', value: true, group: 'Display' },
      { type: 'range', key: 'contours', label: 'Contour levels', min: 3, max: 40, step: 1, value: 12, group: 'Display', help: 'levels per sign, evenly spaced in asinh(V/V₀) (≈ linear for small V; exactly linear in uniform fields)' },
      { type: 'toggle', key: 'showLines', label: 'E field lines', value: true, group: 'Display' },
      { type: 'range', key: 'lineDensity', label: 'Line density', min: 0.5, max: 8, step: 0.25, value: 3, unit: '/e', group: 'Display', help: 'field lines per unit charge (Gauss: number of lines ∝ q); also sets the B-line spacing' },
      { type: 'toggle', key: 'flow', label: 'Animate flow', value: true, group: 'Display' },
      { type: 'toggle', key: 'showVectors', label: 'E vector grid', value: false, group: 'Display' },
      { type: 'toggle', key: 'showB', label: 'B field (lines, ⊙/⊗)', value: true, group: 'Display' },
      { type: 'toggle', key: 'showForces', label: 'Force arrows', value: true, group: 'Display' },

      { type: 'range', key: 'extE', label: 'External |E|', min: 0, max: 30, step: 0.1, value: 0, unit: 'V/u', group: 'External fields' },
      { type: 'range', key: 'extAngle', label: 'E direction', min: 0, max: 360, step: 1, value: 0, unit: '°', group: 'External fields' },
      { type: 'range', key: 'extBz', label: 'External Bz', min: -10, max: 10, step: 0.05, value: 0, unit: 'T', group: 'External fields', help: '+ = out of the screen (⊙), − = into it (⊗); adds to any field regions' },

      { type: 'range', key: 'qPlace', label: 'New charge |q|', min: 0.5, max: 80, step: 0.5, value: 5, unit: 'e', group: 'Sources' },
      { type: 'toggle', key: 'placeFree', label: 'New charges free', value: false, group: 'Sources', help: 'placed charges move under Coulomb + Lorentz forces' },
      { type: 'select', key: 'wireDir', label: 'Wire current', value: 'out', group: 'Sources', options: [{ value: 'out', label: '⊙ out of screen' }, { value: 'in', label: '⊗ into screen' }] },
      { type: 'range', key: 'wireI', label: 'Wire |I|', min: 1, max: 40, step: 1, value: 10, unit: 'A', group: 'Sources' },
      { type: 'select', key: 'plateSign', label: 'Plate charge', value: '+', group: 'Sources', options: [{ value: '+', label: '+ positive' }, { value: '-', label: '− negative' }] },
      { type: 'range', key: 'plateSigma', label: 'Plate |σ|', min: 0.05, max: 3, step: 0.05, value: 0.8, unit: 'e/u²', group: 'Sources' },
      { type: 'range', key: 'softening', label: 'Coulomb softening ε', min: 0.02, max: 1, value: 0.15, scale: 'log', unit: 'u', group: 'Sources', help: 'F ∝ r/(r²+ε²)^{3/2} between source charges' },
      { type: 'range', key: 'cooling', label: 'Laser cooling γ', min: 0, max: 3, step: 0.05, value: 0, unit: '1/s', group: 'Sources', help: 'velocity damping of free charges' },
      { type: 'button', key: 'flipSel', label: 'Flip sign of selection', group: 'Sources' },
      { type: 'button', key: 'freeSel', label: 'Toggle fixed / free (selection)', group: 'Sources' },
      { type: 'button', key: 'clearAll', label: 'Clear all sources', group: 'Sources' },

      {
        type: 'select', key: 'species', label: 'Particle species', value: 'proton', group: 'Particles',
        options: Object.values(SPECIES).map((s) => ({ value: s.id, label: `${s.name}  (q/m = ${fmt(s.q / s.m, 4)})` })),
      },
      { type: 'range', key: 'slingScale', label: 'Sling energy', min: 0.1, max: 300, value: 3, scale: 'log', unit: 'V/u²', group: 'Particles', help: 'accelerating voltage U = k·(drag length)²; v = √(2qU/m)' },
      { type: 'range', key: 'timeScale', label: 'Time scale', min: 0.001, max: 10, value: 1, scale: 'log', unit: '×', group: 'Particles', help: 'sim seconds per real second (electrons are 43× faster than protons at equal energy)' },
      { type: 'range', key: 'trail', label: 'Trail length', min: 20, max: 4000, step: 10, value: 800, unit: 'pts', group: 'Particles' },
      { type: 'toggle', key: 'absorb', label: 'Absorb on collision', value: true, group: 'Particles', help: 'particles hitting charges, plates or wires are absorbed' },
      { type: 'button', key: 'clearParticles', label: 'Clear particles (X)', group: 'Particles' },
    ],
    tools: [
      { id: 'plus', label: 'Place + charge', icon: icons.plus, hint: 'Click to place a positive charge (|q| in Sources); keep the button down to position it.' },
      { id: 'minus', label: 'Place − charge', icon: icons.minus, hint: 'Click to place a negative charge; keep the button down to position it.' },
      { id: 'wire', label: 'Place wire', icon: icons.wire, hint: 'Click to place a current ⊥ screen (⊙/⊗ and |I| in Sources). Scroll over it with Select to change I.' },
      { id: 'dipole', label: 'Place dipole', icon: icons.dipole, hint: 'Drag from the + end to the − end (click for a default horizontal dipole).' },
      { id: 'plate', label: 'Draw plate', icon: PLATE_ICON, hint: 'Drag to draw a charged plate (sign and σ in Sources).' },
      { id: 'launch', label: 'Launch particle', icon: SLING_ICON, hint: 'Drag from the launch point: direction = velocity, length² ∝ accelerating voltage. Dashed = predicted path.' },
      { id: 'select', label: 'Select / drag', icon: icons.hand, hint: 'Drag sources, plate ends, guns or loop handles. Scroll over a source to change q / I / σ. Del deletes.' },
      { id: 'probe', label: 'Probe', icon: icons.probe, hint: 'Hover to read E, V and B; click to pin a probe.' },
      { id: 'eraser', label: 'Eraser', icon: icons.eraser, hint: 'Click or drag over sources and particles to remove them.' },
    ],
    presets: PRESETS,
    equations: [
      { name: 'Coulomb field & potential', tex: '\\vec E = k_e\\sum_i q_i\\,\\frac{\\vec r-\\vec r_i}{|\\vec r-\\vec r_i|^3},\\qquad V = k_e\\sum_i\\frac{q_i}{|\\vec r-\\vec r_i|}', caption: 'Superposition of point charges. The heat-map shows V; the white curves are equipotentials, everywhere perpendicular to the field lines.' },
      { name: 'Lorentz force', tex: 'm\\,\\frac{d\\vec v}{dt} = q\\,(\\vec E + \\vec v\\times\\vec B)', caption: 'The magnetic part is always perpendicular to v: it bends paths but never changes the kinetic energy.' },
      { name: 'Boris integrator', tex: '\\vec v^{-} = \\vec v^{n} + \\tfrac{qh}{2m}\\vec E,\\quad \\vec v^{+} = \\mathcal R_{\\vec B}\\,\\vec v^{-},\\quad \\vec v^{n+1} = \\vec v^{+} + \\tfrac{qh}{2m}\\vec E', caption: 'Half electric kick, norm-preserving rotation about B by 2·atan(qBh/2m), half kick: |v| is conserved to round-off in a pure magnetic field.' },
      { name: 'Field of a straight current', tex: '\\vec B = \\frac{\\mu_0 I}{2\\pi r}\\,\\hat\\varphi,\\qquad \\frac{F}{L} = \\frac{\\mu_0 I_1 I_2}{2\\pi d}', caption: 'Biot–Savart for an infinite wire; parallel currents attract, antiparallel currents repel. B-lines are contours of A_z = −(μ₀I/2π) ln r.' },
      { name: "Gauss's law", tex: '\\oint_S \\vec E\\cdot d\\vec A = \\frac{Q_{\\text{enc}}}{\\varepsilon_0}', caption: 'The flux through any closed surface depends only on the charge inside (here: the loop extruded to ±∞ along z).' },
      { name: 'Cyclotron motion', tex: '\\omega_c = \\frac{|q|B}{m},\\qquad r_L = \\frac{m v_\\perp}{|q|B}', caption: 'The gyration frequency does not depend on speed — the principle of the cyclotron and of the mass spectrometer.' },
      { name: 'E×B drift', tex: '\\vec v_d = \\frac{\\vec E\\times\\vec B}{B^2}', caption: 'In crossed fields every charge drifts with the same velocity, whatever its charge or mass.' },
      { name: 'Rutherford scattering', tex: '\\tan\\frac{\\theta}{2} = \\frac{d}{2b},\\qquad d = \\frac{k_e\\,qQ}{E_\\infty}', caption: 'Hyperbolic orbits in a repulsive 1/r potential: deflection θ versus impact parameter b.' },
    ],
    about: `
<p><b>What is simulated.</b> A 2D slice of a 3D world: point charges in the screen plane (3D Coulomb 1/r² fields), charged plates and straight wires that extend to ±∞ perpendicular to the screen (exact analytic strip fields; Biot–Savart B = μ₀I/2πr), uniform external E and B<sub>z</sub>, field regions (cyclotron dees with an RF gap, a Wien filter, a magnetic sector) and a uniformly charged background cylinder. Test particles — e⁻, e⁺, p, d, α and neon ions with their <i>real</i> charge-to-mass ratios — move in full 3D (near wires v×B points out of the plane); free source charges interact through softened Coulomb forces and feel the Lorentz force in the plane.</p>
<p><b>Numerics.</b> Particles use the <b>Boris</b> scheme in time-symmetric drift–kick–drift form with adaptive sub-steps (≤ 0.06 rad of gyration, a fraction of the distance to the nearest source, of the local dynamical time and of the RF period). In a pure magnetic field the speed is conserved to round-off and the gyroradius is exact; the period error is (ωh)²/12 ≈ 0.03 %. Free charges use the same leapfrog/Boris step (symplectic in electrostatics). Field lines are traced with adaptive RK4 and seeded by Gauss's law (number ∝ |q|; plates seeded by their outward flux). The potential, |E| and |B| maps are summed per pixel on the GPU; B-lines are contours of the vector potential A<sub>z</sub>, so their density is exactly ∝ |B|.</p>
<p><b>Units & approximations.</b> Lab units: lengths in u, time in s, charge in e, mass in m<sub>p</sub>, with k<sub>e</sub> = 1 and μ₀/2π = 1, so energies are in eV and a proton has q/m = 1, an electron −1836. Electrostatics and magnetostatics are treated independently (quasi-static and non-relativistic: no radiation, no induction, c → ∞). In a 2D slice the density of a point charge's field lines cannot represent |E| exactly (it falls as 1/r instead of 1/r²). Field regions are idealised (sharp edges, no fringe fields).</p>
<ul>
<li><b>Capacitor:</b> raise B<sub>z</sub> until the electron beam goes straight — you have built a velocity selector (v = E/B).</li>
<li><b>Cyclotron:</b> launch an alpha (q/m ≈ ½): it is off resonance and gains no net energy. Or nudge B<sub>z</sub> and watch the spiral lose step with the RF.</li>
<li><b>Rutherford:</b> compare the cloud of θ(b) with the dashed 2·atan(d/2b) curve; lower the α energy (scroll over the source) to see back-scattering.</li>
<li><b>Crystal / Gauss:</b> set cooling to 0 and drop in an extra ion to melt the crystal; drag a charge across the Gauss loop and watch Φ jump by q/ε₀.</li>
</ul>`,

    mount(h) {
      host = h;
      accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#38bdf8';
      glCanvas = document.createElement('canvas');
      glCanvas.style.pointerEvents = 'none';
      canvas = document.createElement('canvas');
      canvas.style.touchAction = 'none';
      host.container.append(glCanvas, canvas);
      fmap = new FieldMapGL(glCanvas);
      if (!fmap.ok) glCanvas.style.display = 'none';
      painter = new Painter(canvas);
      // registered before the camera so that scrolling over a source adjusts it instead of zooming
      canvas.addEventListener('wheel', onWheel, { passive: false });
      detachCam = cam.attach(canvas, { minZoom: 2, maxZoom: 3000 });
      canvas.addEventListener('pointerdown', onDown);
      canvas.addEventListener('pointermove', onMove);
      canvas.addEventListener('pointerup', onUp);
      canvas.addEventListener('pointercancel', onUp);
      canvas.addEventListener('pointerleave', onLeave);
      plotKE = host.createPlot({
        title: 'Kinetic energy of the latest particle', type: 'line', maxPoints: 900, yLabel: 'eV', xLabel: 't (s)',
        series: [{ name: 'KE', color: '#ffb547' }, { name: 'KE₀', color: '#8aa0c8', dashed: true }],
      });
      plotV = host.createPlot({ title: 'Potential V(x) along the centre line', type: 'xy', yLabel: 'V', xLabel: 'x (u)', series: [{ name: 'V(x)', color: '#ff7a5c' }] });
      plotR = host.createPlot({
        title: 'Rutherford: deflection θ vs impact parameter b', type: 'xy', xLabel: 'b (u)', yLabel: 'θ (°)', yMin: 0, yMax: 180, xMin: 0, xMax: 4.6, height: 150,
        series: [{ name: 'measured', color: '#ffe45c', points: true }, { name: '2·atan(d/2b)', color: '#7cc4ff', dashed: true }],
      });
      plotMS = host.createPlot({ title: 'Detector: mass spectrum m/q (u/e)', type: 'histogram', xLabel: 'm/q (u/e)', yLabel: 'counts', height: 130, series: [{ name: 'Ne⁺ hits', color: '#6dffa8' }] });
    },
    unmount() {
      detachCam();
      canvas.removeEventListener('wheel', onWheel);
      canvas.removeEventListener('pointerdown', onDown);
      canvas.removeEventListener('pointermove', onMove);
      canvas.removeEventListener('pointerup', onUp);
      canvas.removeEventListener('pointercancel', onUp);
      canvas.removeEventListener('pointerleave', onLeave);
      fmap.dispose();
    },
    resize(w, h, d) {
      vw = Math.max(1, w);
      vh = Math.max(1, h);
      dpr = d;
      glScale = Math.min(d, 1.5);
      canvas.width = Math.max(1, Math.round(vw * d));
      canvas.height = Math.max(1, Math.round(vh * d));
      glCanvas.width = Math.max(1, Math.round(vw * glScale));
      glCanvas.height = Math.max(1, Math.round(vh * glScale));
      cam.setViewport(vw, vh);
      fitView();
      mapKey = '';
      linesKey = '';
    },
    update(dt) {
      try {
        const dtSim = Math.min(dt, 0.4) * num('timeScale');
        world.step(dtSim);
        if (world.events.length) {
          const now = realNow();
          for (const e of world.events) flashes.push({ x: e.x, y: e.y, color: e.color, t0: now });
          world.events.length = 0;
          if (flashes.length > 120) flashes.splice(0, flashes.length - 120);
        }
        if (!world.particles.some((p) => p.id === focusId)) {
          const nf = newestAlive();
          if (nf !== focusId) {
            focusId = nf;
            if (nf) plotKE.clear();
          }
        }
      } catch (err) {
        console.error(err);
      }
    },
    render() {
      try {
        frame++;
        const now = realNow();
        const dtReal = Math.min(0.1, now - (lastRender || now));
        lastRender = now;
        if (vw < 2 || vh < 2) return;
        refreshMap();
        refreshLines(now);
        world.computeForces();
        if (gaussHandles) gaussFlux = world.gaussFlux(gaussCurve, gaussN);
        flashes = flashes.filter((f) => now - f.t0 < 0.7);
        const sp = slingPreview();
        const ui: Overlay = {
          time: now,
          lines,
          showLines: bool('showLines'),
          flow: bool('flow'),
          showVectors: bool('showVectors'),
          showB: bool('showB'),
          showForces: bool('showForces'),
          scales,
          hover,
          probe: probePin,
          probeHover: host.tool === 'probe' && drag.t === 'none',
          selectedId,
          hoverId,
          gauss: gaussHandles ? { handles: gaussHandles, curve: gaussCurve, n: gaussN, flux: gaussFlux.flux, qEnc: gaussFlux.qEnc } : null,
          sling: drag.t === 'sling' ? { x0: drag.x0, y0: drag.y0, x1: drag.x1, y1: drag.y1, sp: P().species as string, U: sp.U, v: sp.v, preview: sp.pts, n: sp.n } : null,
          plate: drag.t === 'plate' ? { x0: drag.x0, y0: drag.y0, x1: drag.x1, y1: drag.y1, sigma: (P().plateSign === '-' ? -1 : 1) * num('plateSigma') } : null,
          dipole: drag.t === 'dipole' ? { x0: drag.x0, y0: drag.y0, x1: drag.x1, y1: drag.y1, q: num('qPlace') } : null,
          eraser: host.tool === 'eraser' && hover ? { x: hover.x, y: hover.y, r: 14 / cam.zoom } : null,
          flashes,
          special: preset.special,
          focusId,
          accent,
          cpuMap: fmap.ok ? null : cpuCanvas,
        };
        painter.draw(world, cam, dpr, ui);
        updatePlots(dtReal);
      } catch (err) {
        console.error(err);
      }
    },
    onParam(key: string, value: ParamValue) {
      syncParams();
      const sel = world.findSource(selectedId);
      if (key === 'clearParticles') {
        world.particles.length = 0;
        focusId = 0;
        plotKE.clear();
        for (const b of world.barriers) b.hits.length = 0;
        if (world.scatter) world.scatter.records.length = 0;
      } else if (key === 'flipSel') {
        if (sel && 'kind' in sel) {
          if (sel.kind === 'charge') sel.q = -sel.q;
          else if (sel.kind === 'wire') sel.I = -sel.I;
          else if (sel.kind === 'strip') sel.sigma = -sel.sigma;
          else sel.rho = -sel.rho;
          world.touch();
          host.setStatus(describe(sel));
        } else host.toast('Select a charge, wire or plate first (Select tool).');
      } else if (key === 'freeSel') {
        if (sel && 'kind' in sel && sel.kind === 'charge') {
          world.setFree(sel as Charge, sel.fixed);
          host.setStatus(describe(sel));
        } else host.toast('Select a point charge first (Select tool).');
      } else if (key === 'clearAll') {
        world.charges = [];
        world.strips = [];
        world.wires = [];
        world.discs = [];
        world.scatter = null;
        world.touch();
        selectedId = 0;
      }
      mapKey = '';
      void value;
    },
    onTool(id) {
      host.setStatus(null);
      hoverId = 0;
      canvas.style.cursor = id === 'select' ? 'default' : id === 'probe' ? 'none' : 'crosshair';
    },
    loadPreset(id) {
      drag = { t: 'none' };
      presetId = id;
      preset = buildPreset(id, world);
      const all = { ...BASE_PARAMS, ...preset.params };
      for (const k of Object.keys(all)) host.setParam(k, all[k], true);
      world.trailCap = -1;
      syncParams();
      world.touch();
      fitView();
      gaussHandles = preset.gauss ? preset.gauss.slice() : null;
      gaussRebuild();
      selectedId = 0;
      hoverId = 0;
      focusId = 0;
      probePin = null;
      flashes = [];
      lines = [];
      linesKey = '';
      mapKey = '';
      freeE0 = NaN;
      freeE0Key = '';
      plotKE.clear();
      plotV.clear();
      plotR.clear();
      plotMS.clear();
      plotR.el.style.display = preset.special === 'rutherford' ? '' : 'none';
      plotMS.el.style.display = preset.special === 'massspec' ? '' : 'none';
      accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || accent;
      e0Key = '';
      host.setStatus(preset.hint ?? null);
    },
    reset() {
      lab.loadPreset(presetId);
    },
    readouts(): Readout[] {
      const r: Readout[] = [];
      let net = 0;
      for (const c of world.charges) net += c.q;
      const parts: string[] = [`${world.charges.length} q`];
      if (world.wires.length) parts.push(`${world.wires.length} I`);
      if (world.strips.length) parts.push(`${world.strips.length} plates`);
      r.push({ label: 'Sources · Σq', value: `${parts.join(' · ')} · ${fmt(net, 3)}`, unit: 'e' });
      if (hover) {
        world.fieldAt(hover.x, hover.y, 0, world.t, f8, 0.02, null, true);
        const Em = Math.hypot(f8[0], f8[1]);
        const V = world.potential(hover.x, hover.y, 0, 0.02);
        r.push({ label: '|E| · V @ cursor', value: `${fmt(Em, 3)} V/u · ${fmt(V, 3)}`, unit: 'V' });
        const Bm = Math.hypot(f8[3], f8[4]);
        if (Bm > 0 || f8[5] !== 0) r.push({ label: 'B @ cursor (∥ · z)', value: `${fmt(Bm, 3)} · ${fmt(f8[5], 3)}`, unit: 'T' });
      }
      const fp = world.particles.find((p) => p.id === focusId);
      if (fp) {
        const v = Math.hypot(fp.vx, fp.vy, fp.vz);
        const ke = 0.5 * fp.m * v * v;
        r.push({ label: `${fp.sp.symbol} speed · KE`, value: `${fmt(v, 4)} u/s · ${fmt(ke, 4)}`, unit: 'eV', color: fp.sp.color });
        world.fieldAt(fp.x, fp.y, fp.z, world.t, f8, world.testSoft, null, true);
        const B = Math.hypot(f8[3], f8[4], f8[5]);
        if (B > 1e-9) {
          const bx = f8[3] / B, by = f8[4] / B, bz = f8[5] / B;
          const vpar = fp.vx * bx + fp.vy * by + fp.vz * bz;
          const vperp = Math.sqrt(Math.max(0, v * v - vpar * vpar));
          const fc = (Math.abs(fp.q) * B) / (2 * Math.PI * fp.m);
          const rl = (fp.m * vperp) / (Math.abs(fp.q) * B);
          r.push({ label: 'f_c = qB/2πm · r_L', value: `${fmt(fc, 4)} Hz · ${fmt(rl, 3)}`, unit: 'u' });
        }
        if (world.isConservative()) {
          // the reference energy restarts whenever the sources are edited
          const k = `${fp.id}|${world.version}`;
          if (k !== e0Key) {
            if (e0Key.startsWith(`${fp.id}|`)) fp.E0 = world.particleEnergy(fp);
            e0Key = k;
          }
          r.push({ label: 'Energy drift (KE + qV)', value: drift(world.particleEnergy(fp), fp.E0) });
        }
      }
      if (world.charges.length >= 2 && preset.special !== 'crystal') r.push({ label: 'Electrostatic energy U', value: fmt(world.pairEnergy(), 4), unit: 'eV' });
      switch (preset.special) {
        case 'dipole': {
          let px = 0, py = 0;
          for (const c of world.charges) {
            px += c.q * c.x;
            py += c.q * c.y;
          }
          r.push({ label: 'Dipole moment |p|', value: fmt(Math.hypot(px, py), 4), unit: 'e·u' });
          break;
        }
        case 'capacitor':
          if (preset.capacitor) {
            world.fieldAt(0, 0, 0, world.t, f8, 0.02, null, false);
            r.push({ label: 'E centre · σ/ε₀ (ideal)', value: `${fmt(Math.hypot(f8[0], f8[1]), 4)} · ${fmt(FOUR_PI_K * preset.capacitor.sigma, 4)}`, unit: 'V/u' });
          }
          break;
        case 'cyclotron':
          if (preset.cyclotron) r.push({ label: 'f_RF (gap voltage)', value: fmt(preset.cyclotron.omega / (2 * Math.PI), 4), unit: 'Hz', color: '#ffb547' });
          break;
        case 'massspec': {
          const det = world.barriers.find((b) => b.kind === 'detector');
          if (det) {
            const cnt: Record<string, number> = {};
            for (const h of det.hits) cnt[h.sp] = (cnt[h.sp] ?? 0) + 1;
            r.push({ label: 'Hits ²⁰Ne · ²¹Ne · ²²Ne', value: `${cnt.ne20 ?? 0} · ${cnt.ne21 ?? 0} · ${cnt.ne22 ?? 0}` });
          }
          if (preset.massspec) r.push({ label: 'Wien filter passes v = E/B', value: fmt(preset.massspec.Ew / preset.massspec.Bw, 4), unit: 'u/s' });
          break;
        }
        case 'exb': {
          const B = world.extBz;
          if (Math.abs(B) > 1e-9) {
            const vd = Math.hypot(world.extEx, world.extEy) / Math.abs(B);
            let meas = '—';
            if (fp && fp.age > 0) meas = fmt(Math.hypot(fp.x - fp.sx, fp.y - fp.sy) / fp.age, 4);
            r.push({ label: 'v_d = E/B · measured', value: `${fmt(vd, 4)} · ${meas}`, unit: 'u/s' });
          }
          break;
        }
        case 'wires':
          if (world.wires.length === 2) {
            const [a, b] = world.wires;
            const d = Math.hypot(a.x - b.x, a.y - b.y) || 1e-9;
            const th = Math.abs(a.I * b.I) / d;
            const along = a.fx * (b.x - a.x) + a.fy * (b.y - a.y);
            r.push({ label: 'F/L sim · μ₀I₁I₂/2πd', value: `${fmt(Math.hypot(a.fx, a.fy), 4)} · ${fmt(th, 4)}`, unit: 'N/m' });
            r.push({ label: 'Interaction', value: along > 0 ? 'attract (parallel I)' : 'repel (antiparallel I)', color: along > 0 ? '#6dffa8' : '#ff8a7a' });
          }
          break;
        case 'rutherford':
          if (world.scatter) {
            const rec = world.scatter.records;
            let rms = 0;
            for (const x of rec) rms += (((x.theta - x.thetaTh) * 180) / Math.PI) ** 2;
            rms = rec.length ? Math.sqrt(rms / rec.length) : NaN;
            r.push({ label: 'Scattered α · RMS(θ − θ_th)', value: `${rec.length} · ${Number.isFinite(rms) ? rms.toFixed(2) + '°' : '—'}` });
          }
          break;
        case 'crystal': {
          const e = world.freeEnergy();
          let n = 0;
          for (const c of world.charges) if (!c.fixed) n++;
          r.push({ label: 'Total energy KE + U', value: fmt(e.ke + e.u, 5), unit: 'eV' });
          r.push({ label: '⟨KE⟩ per ion', value: fmt(n ? e.ke / n : 0, 3), unit: 'eV' });
          break;
        }
        case 'gauss':
          if (gaussHandles) {
            r.push({ label: 'Flux Φ through loop', value: fmt(gaussFlux.flux, 5), unit: 'V·u' });
            r.push({ label: 'Q_enc/ε₀ (Q_enc)', value: `${fmt(FOUR_PI_K * gaussFlux.qEnc, 5)} (${fmt(gaussFlux.qEnc, 3)} e)`, color: accent });
          }
          break;
        default:
          break;
      }
      if (preset.special !== 'crystal' && world.hasFree() && world.cooling === 0) {
        const key = `${world.version}`;
        const e = world.freeEnergy();
        if (key !== freeE0Key || !Number.isFinite(freeE0)) {
          freeE0 = e.ke + e.u;
          freeE0Key = key;
        }
        r.push({ label: 'Free-charge energy drift', value: drift(e.ke + e.u, freeE0) });
      }
      const sel = world.findSource(selectedId);
      if (sel) r.push({ label: 'Selected', value: describe(sel), color: accent });
      if (world.throttled) r.push({ label: 'Note', value: 'sim throttled (work budget)', color: '#ffb547' });
      return r.slice(0, 9);
    },
    clock() {
      const t = world.t;
      return t < 1 ? `t = ${(t * 1000).toFixed(2)} ms` : `t = ${t.toFixed(2)} s`;
    },
    onKey(e) {
      if (e.key === 'Delete' || e.key === 'Backspace') {
        if (selectedId && world.removeSource(selectedId)) {
          selectedId = 0;
          host.setStatus(null);
          return true;
        }
        return false;
      }
      if (e.key === 'x' || e.key === 'X') {
        lab.onParam?.('clearParticles', true);
        return true;
      }
      return false;
    },
  };
  return lab;
}
