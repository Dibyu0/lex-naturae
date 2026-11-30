/**
 * OSCILLATORS & CHAOS — nonlinear dynamics laboratory.
 *
 * The shell owns the canvas, layout (apparatus area + in-canvas instrument panel),
 * pointer routing and parameter visibility; each physical system lives in its own
 * module implementing `Sim` (see common.ts) on top of the DOM-free physics.ts.
 */
import { Camera2D } from '../../core/camera';
import { icons } from '../../core/icons';
import type { Lab, LabHost, ParamDef, ParamValue, Plot, PlotOptions } from '../../core/types';
import type { Env, Ptr, Sim } from './common';
import { background, hexRGB } from './draw';
import type { Rect } from './draw';
import { PARAMS, PRESETS, EQUATIONS, ABOUT, ALWAYS_VISIBLE } from './content';
import { DoubleSim } from './sim-double';
import { ButterflySim } from './sim-butterfly';
import { DrivenSim } from './sim-driven';
import { WaveSim } from './sim-wave';
import { CoupledSim } from './sim-coupled';
import { ResonanceSim } from './sim-resonance';
import { KapitzaSim } from './sim-kapitza';
import { ElasticSim } from './sim-elastic';
import { LorenzSim } from './sim-lorenz';

const FACTORIES: Record<string, (env: Env) => Sim> = {
  double: (e) => new DoubleSim(e),
  butterfly: (e) => new ButterflySim(e),
  driven: (e) => new DrivenSim(e),
  wave: (e) => new WaveSim(e),
  coupled: (e) => new CoupledSim(e),
  resonance: (e) => new ResonanceSim(e),
  kapitza: (e) => new KapitzaSim(e),
  elastic: (e) => new ElasticSim(e),
  lorenz: (e) => new LorenzSim(e),
};

export default function createLab(): Lab {
  let host: LabHost;
  let canvas: HTMLCanvasElement;
  let ctx: CanvasRenderingContext2D;
  const cam = new Camera2D({ flipY: true });
  let detachCam: () => void = () => {};
  let sim: Sim | null = null;
  let simId = '';
  let plots: Plot[] = [];
  let dragging = false;
  let dragPid = -1;
  let currentPreset = PRESETS[0].id;
  let failedSim = false;

  const env = {
    W: 1,
    H: 1,
    dpr: 1,
    accent: '#4ade80',
    accentRGB: [74, 222, 128],
    main: { x: 0, y: 0, w: 1, h: 1 },
    inset: null,
    deadline: 0,
    cam,
  } as unknown as Env;

  const defaults: Record<string, ParamValue> = {};
  for (const p of PARAMS) if (p.type !== 'button') defaults[p.key] = p.value;

  // ───────────────────────────────────────────── layout
  function layout() {
    const W = env.W, H = env.H;
    const mode = sim ? sim.insetMode() : 'none';
    const showInset = mode !== 'none' && (mode === 'large' || host.params.inset !== false);
    const left = W < 520 ? 60 : 78, top = 84, bottom = 108;
    const hudBottom = Math.min(292, Math.max(top, H * 0.42));
    if (showInset) {
      const frac = mode === 'large' ? 0.6 : 0.36;
      const iw = Math.max(Math.min(240, W * 0.5), Math.min(mode === 'large' ? 980 : 560, W * frac));
      let iy = hudBottom;
      let ih = H - bottom - iy;
      if (ih < 220) {
        ih = Math.min(H - bottom - top, 220);
        iy = H - bottom - ih;
      }
      const inset: Rect = { x: W - iw - 14, y: iy, w: iw, h: Math.max(60, ih) };
      env.inset = inset;
      env.main = { x: left, y: top, w: Math.max(80, inset.x - left - 16), h: Math.max(80, H - top - bottom) };
    } else {
      env.inset = null;
      const right = W > 900 ? 240 : 24;
      env.main = { x: left, y: top, w: Math.max(80, W - left - right), h: Math.max(80, H - top - bottom) };
    }
  }

  function fit() {
    if (!sim) return;
    const [x0, y0, x1, y1] = sim.frame();
    const m = env.main;
    const w = Math.max(1e-9, x1 - x0), h = Math.max(1e-9, y1 - y0);
    const zoom = Math.max(1e-6, Math.min(m.w / w, m.h / h));
    cam.zoom = zoom;
    const wcx = (x0 + x1) / 2, wcy = (y0 + y1) / 2;
    const rcx = m.x + m.w / 2, rcy = m.y + m.h / 2;
    cam.cx = wcx - (rcx - env.W / 2) / zoom;
    cam.cy = wcy + (rcy - env.H / 2) / zoom;
  }

  function refit() {
    layout();
    fit();
  }

  // ───────────────────────────────────────────── system switching
  function applyVisibility(keys: string[]) {
    const vis = new Set([...ALWAYS_VISIBLE, ...keys]);
    for (const p of PARAMS) host.setParamVisible(p.key, vis.has(p.key));
  }

  function switchSystem(id: string) {
    dragging = false;
    try {
      sim?.dispose?.();
    } catch (e) {
      console.error(e);
    }
    plots.forEach((p) => p.remove());
    plots = [];
    const make = FACTORIES[id] ?? FACTORIES.double;
    simId = FACTORIES[id] ? id : 'double';
    sim = make(env);
    applyVisibility(sim.params);
    refit();
    sim.reset();
    failedSim = false;
  }

  function guard<T>(fn: () => T, fallback: T): T {
    if (failedSim) return fallback;
    try {
      return fn();
    } catch (e) {
      console.error('[chaos]', e);
      failedSim = true;
      host?.toast?.('Simulation error — press R to reset');
      return fallback;
    }
  }

  // ───────────────────────────────────────────── pointer routing
  function ptr(e: PointerEvent): Ptr {
    const r = canvas.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    const [wx, wy] = cam.toWorld(sx, sy);
    return { sx, sy, wx, wy, shift: e.shiftKey };
  }
  const onDown = (e: PointerEvent) => {
    if (e.button !== 0 || !sim) return;
    const p = ptr(e);
    const s = sim;
    const captured = guard(() => !!s.down?.(p, host.tool), false);
    if (captured) {
      dragging = true;
      dragPid = e.pointerId;
      canvas.setPointerCapture(e.pointerId);
      e.preventDefault();
    }
  };
  const onMove = (e: PointerEvent) => {
    if (!sim) return;
    const p = ptr(e);
    const s = sim;
    if (dragging && e.pointerId === dragPid) guard(() => s.move?.(p, host.tool), undefined);
    else if (!dragging) guard(() => s.hover?.(p, host.tool), undefined);
  };
  const onUp = (e: PointerEvent) => {
    if (!dragging || e.pointerId !== dragPid || !sim) return;
    dragging = false;
    dragPid = -1;
    const p = ptr(e);
    const s = sim;
    guard(() => s.up?.(p, host.tool), undefined);
    host.setStatus(null);
  };
  const onLeave = () => {
    if (!dragging) host?.setStatus(null);
  };

  function loadPresetParams(id: string) {
    const pr = PRESETS.find((p) => p.id === id) ?? PRESETS[0];
    currentPreset = pr.id;
    for (const k in defaults) {
      const v = k in pr.params ? pr.params[k] : defaults[k];
      if (host.params[k] !== v) host.setParam(k, v, true);
    }
    host.setParam('system', pr.system, true);
  }

  const lab: Lab = {
    params: PARAMS as ParamDef[],
    tools: [
      { id: 'grab', label: 'Grab', icon: icons.hand, hint: 'Drag a bob to set its angle — the dynamics pause while you hold it, release to let go. Lorenz & pendulum wave: drag rotates the 3-D view. Click inside a chart panel to pick its parameter.' },
      { id: 'nudge', label: 'Nudge', icon: icons.arrow, hint: 'Press on a bob and drag to aim an impulse; release to strike it (arrow = Δv). Lorenz: click to regroup all trajectories into a tight cluster.' },
      { id: 'perturb', label: 'Perturb', icon: icons.chaos, hint: 'Click to launch a ghost twin displaced by 10⁻⁶ rad and watch the two histories separate. Ensembles: tiny random kick to every member.' },
      { id: 'orbit', label: 'Orbit / pan', icon: icons.orbit, hint: '3-D systems: drag to rotate the view. Elsewhere: left-drag pans. Wheel zooms, right-drag pans everywhere.' },
    ],
    presets: PRESETS.map(({ id, label, description }) => ({ id, label, description })),
    equations: EQUATIONS,
    about: ABOUT,

    mount(h) {
      host = h;
      env.host = h;
      canvas = document.createElement('canvas');
      canvas.style.cursor = 'crosshair';
      host.container.append(canvas);
      ctx = canvas.getContext('2d', { alpha: false })!;
      env.ctx = ctx;
      const acc = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#4ade80';
      env.accent = acc;
      env.accentRGB = hexRGB(acc);
      env.num = (k) => {
        const v = host.params[k];
        return typeof v === 'number' && Number.isFinite(v) ? v : Number(defaults[k] ?? 0);
      };
      env.bool = (k) => !!host.params[k];
      env.str = (k) => String(host.params[k] ?? defaults[k] ?? '');
      env.plot = (opts: PlotOptions) => {
        const p = host.createPlot(opts);
        plots.push(p);
        return p;
      };
      env.refit = refit;
      detachCam = cam.attach(canvas, {
        leftPans: () => host.tool === 'orbit' && simId !== 'lorenz' && simId !== 'wave',
        minZoom: 1e-3,
        maxZoom: 1e7,
      });
      canvas.addEventListener('pointerdown', onDown);
      canvas.addEventListener('pointermove', onMove);
      canvas.addEventListener('pointerup', onUp);
      canvas.addEventListener('pointercancel', onUp);
      canvas.addEventListener('pointerleave', onLeave);
    },
    unmount() {
      detachCam();
      canvas.removeEventListener('pointerdown', onDown);
      canvas.removeEventListener('pointermove', onMove);
      canvas.removeEventListener('pointerup', onUp);
      canvas.removeEventListener('pointercancel', onUp);
      canvas.removeEventListener('pointerleave', onLeave);
      try {
        sim?.dispose?.();
      } catch {
        /* ignore */
      }
      sim = null;
    },
    resize(w, h, d) {
      env.W = Math.max(1, w);
      env.H = Math.max(1, h);
      env.dpr = d;
      canvas.width = Math.max(1, Math.round(w * d));
      canvas.height = Math.max(1, Math.round(h * d));
      cam.setViewport(env.W, env.H);
      refit();
    },
    update(dt) {
      if (!sim || dragging || !(dt > 0)) return;
      env.deadline = performance.now() + 9;
      const s = sim;
      guard(() => s.update(Math.min(dt, 0.5)), undefined);
    },
    render() {
      if (!ctx) return;
      ctx.setTransform(env.dpr, 0, 0, env.dpr, 0, 0);
      background(ctx, env.W, env.H, env.accentRGB);
      if (!sim) return;
      const s = sim;
      env.deadline = performance.now() + 4;
      guard(() => s.render(), undefined);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    },
    onParam(key, v) {
      if (!sim) return;
      if (key === 'system') {
        switchSystem(String(v));
        return;
      }
      if (key === 'inset') {
        refit();
        return;
      }
      if (key === 'clear') {
        sim.clearTrails?.();
        return;
      }
      const s = sim;
      guard(() => s.onParam?.(key, v), undefined);
    },
    onTool() {
      host.setStatus(null);
    },
    loadPreset(id) {
      loadPresetParams(id);
      switchSystem(host.params.system as string);
    },
    reset() {
      failedSim = false;
      if (!sim) {
        lab.loadPreset(currentPreset);
        return;
      }
      plots.forEach((p) => p.clear());
      refit();
      const s = sim;
      guard(() => s.reset(), undefined);
    },
    readouts() {
      if (!sim) return [];
      const s = sim;
      return guard(() => s.readouts(), []);
    },
    clock() {
      if (!sim) return '';
      const s = sim;
      return guard(() => (s.clock ? s.clock() : ''), '');
    },
    onKey(e) {
      if (e.key === 'c' || e.key === 'C') {
        sim?.clearTrails?.();
        host.toast('Trails cleared');
        return true;
      }
      return false;
    },
  };
  return lab;
}
