/**
 * LEX NATURAE · Thermodynamics — statistical mechanics of a 2D molecular gas.
 *
 * Files: engine.ts (DOM-free MD), analysis.ts (estimators), render.ts (WebGL
 * particle renderer + colormaps), presets.ts (experiments), index.ts (this: UI glue,
 * overlay drawing, tools, plots, readouts).
 */
import { Camera2D, drawWorldGrid } from '../../core/camera';
import { icons } from '../../core/icons';
import { fmt } from '../../core/math';
import type { Lab, LabHost, ParamValue, Plot, Readout } from '../../core/types';
import { ThermoEngine, type DoorMode, type ThermostatKind } from './engine';
import * as AN from './analysis';
import { GLParticles, SPEED_LUT, KE_LUT, ORDER_LUT, SPECIES_RGB, BIG_RGB } from './render';
import { PRESETS, type PresetCfg, type PlotKind } from './presets';

const DEFAULT_MASS = [1, 4, 0.25];
const MAXN = 4096;
const TRAIL = 1200;

/** argon-equivalent conversion factors (σ = 0.3405 nm, ε/k = 119.8 K, m = 39.948 u) */
const AR = { T: 119.8, v: 157.9, t: 2.156, P: 14.27, L: 0.3405, n: 8.625 };

const ICON_BROWN = '<circle cx="12" cy="12" r="5.5"/><circle cx="4" cy="5" r="1.2"/><circle cx="20" cy="6" r="1.2"/><circle cx="19" cy="19" r="1.2"/><circle cx="5" cy="19" r="1.2"/><path d="M6.5 7l2 2M17.5 8l-1.5 1.5M17.5 17.5l-1.6-1.6M6.5 17.5l1.7-1.7"/>';
const ICON_DEMON = '<path d="M12 3v18"/><path d="M12 9h6l2-3M12 15H6l-2 3"/><circle cx="16.5" cy="15.5" r="1.5"/><circle cx="7.5" cy="8.5" r="1.5"/>';

interface Pointer {
  kind: 'brush' | 'piston' | 'part' | 'hole' | 'probe';
  id: number;
  off: number;
  sx: number;
  sy: number;
}

export default function createLab(): Lab {
  const engine = new ThermoEngine(MAXN);
  let host!: LabHost;
  let glCanvas!: HTMLCanvasElement;
  let ov!: HTMLCanvasElement;
  let ctx!: CanvasRenderingContext2D;
  let glr: GLParticles | null = null;
  let dpr = 1, vw = 1, vh = 1;
  const cam = new Camera2D({ flipY: true });
  let detachCam: () => void = () => {};
  let accent = '#fb7185';
  let cfg: PresetCfg = PRESETS[0];
  let mounted = false;

  // ── plots
  let plotHist: Plot | null = null;
  let plotTP: Plot | null = null;
  let plotX: Plot | null = null;
  let plotKind: PlotKind | null = null;

  // ── measurement state
  let Pema = NaN, PvirEma = NaN, rateEma = NaN, J0 = NaN, J1 = NaN, measAge = 0;
  let lastImp = 0, lastColl = 0, lastQ0 = 0, lastQ1 = 0;
  let Hval = 0, vmpMeas = 0;
  const HB = 56;
  const histBins = new Float64Array(HB);
  const histEma = new Float64Array(HB);
  let histVmax = 4;
  let histFresh = true;
  const hScratch = new Float64Array(64);
  let tHist = 0, tTP = 0, tX = 0, tMSD = 0;
  let eRef = 0, eRefT = 0;
  let throttleTime = 0, speedRatio = 1;
  let lifted = false, liftFade = 0;
  let prog = { phase: 0, timer: 0, dir: -1, paramT: 0 };
  let demonSeen = 0, rejectSeen = 0, doorFlash = 0, doorFlashSign = 0;
  const trail = new Float32Array(TRAIL * 2);
  let trailN = 0, trailHead = 0, trailTag = -1;
  const msd = new AN.MSDTracker(4000, 0.25);
  let msdTag = -1;
  const msdT = new Float64Array(220), msdM = new Float64Array(220);
  let Dfit = NaN;
  const psi = new Float32Array(MAXN);
  const psiS = new Float32Array(MAXN);
  let psiFrame = 0;
  const mixCounts = new Float64Array(12 * 8 * 2);
  let mixS = 0;
  const PX = 24;
  const profKE = new Float64Array(PX), profN = new Float64Array(PX), profKEa = new Float64Array(PX), profNa = new Float64Array(PX);
  const BY = 24;
  const baroTmp = new Float64Array(BY);
  const baroAcc = [new Float64Array(BY), new Float64Array(BY)];
  let baroW = 0;
  const pvA: number[] = [], pvP: number[] = [];
  const taA: number[] = [], taT: number[] = [];
  let T0ad = 1, A0ad = 1;
  const calT: number[][] = [[], []], calU: number[][] = [[], []];
  let calTimer = 0;
  const ch: AN.ChamberStats = { nL: 0, nR: 0, keL: 0, keR: 0, nLs: [0, 0, 0], nRs: [0, 0, 0] };
  let gT0 = 0;
  let N0s = [0, 0];

  // ── interaction state
  let ptr: Pointer | null = null;
  let hoverX = NaN, hoverY = NaN, hoverIn = false;
  let probe: { x0: number; y0: number; x1: number; y1: number } | null = null;
  let probeStats: ReturnType<typeof AN.probeRect> | null = null;
  let hintShown = false;

  // ───────────────────────────────────────────── helpers
  const num = (k: string) => Number(host.params[k]);
  const str = (k: string) => String(host.params[k]);
  const bool = (k: string) => !!host.params[k];
  const argon = () => str('units') === 'argon';
  /** temperature mapped to the middle of the speed colormap */
  const colorT = () => {
    const base = cfg.colorT ?? cfg.T;
    return engine.thermostat !== 'off' ? Math.max(0.02, engine.Ttarget * (base / cfg.T)) : base;
  };

  function pickRandom(): number {
    const f = cfg.fractions;
    let u = engine.rand.next();
    for (let s = 0; s < f.length; s++) {
      u -= f[s];
      if (u <= 0) return s;
    }
    return f.length - 1;
  }

  function fmtT(T: number): [string, string] {
    return argon() ? [fmt(T * AR.T, 4), 'K'] : [fmt(T, 4), 'ε/k'];
  }
  const fmtP = (P: number) => (argon() ? fmt(P * AR.P, 3) : fmt(P, 3));
  const unitP = () => (argon() ? 'mN/m' : 'ε/σ²');
  const fmtV = (v: number) => (argon() ? fmt(v * AR.v, 3) : fmt(v, 3));
  const unitV = () => (argon() ? 'm/s' : 'σ/τ');

  function isolated(): boolean {
    return engine.thermostat === 'off' && !engine.thermL && !(engine.thermR && !engine.pistonOn) && !(engine.pistonOn && engine.pistonMode === 'cycle');
  }

  // ───────────────────────────────────────────── camera framing
  function frameRight(): number {
    return engine.W + (engine.pistonOn ? engine.pThick + 0.6 : 0);
  }
  function fitCamera() {
    const left = vw > 700 ? 80 : 16, right = vw > 900 ? 240 : 16, top = vh > 500 ? 88 : 12, bottom = vh > 500 ? 92 : 12;
    const aw = Math.max(50, vw - left - right), ah = Math.max(50, vh - top - bottom);
    const x0 = -4, x1 = frameRight() + (engine.pistonOn ? 9 : 2), y0 = -5, y1 = engine.H + 4;
    const zoom = Math.min(aw / (x1 - x0), ah / (y1 - y0));
    cam.zoom = Math.max(0.5, zoom);
    const sxc = left + aw / 2, syc = top + ah / 2;
    cam.cx = (x0 + x1) / 2 - (sxc - vw / 2) / cam.zoom;
    cam.cy = (y0 + y1) / 2 + (syc - vh / 2) / cam.zoom;
  }

  // ───────────────────────────────────────────── plots
  function makeExtraPlot(kind: PlotKind) {
    if (plotX) plotX.remove();
    plotX = null;
    plotKind = kind;
    const cy = '#5cc8ff', am = '#ffa842', wh = '#e8eef8';
    switch (kind) {
      case 'H':
        plotX = host.createPlot({ title: 'Boltzmann H-function', type: 'line', series: [{ name: 'H(t)', color: accent }, { name: 'H_eq (MB)', color: wh, dashed: true }], xLabel: 't (τ)', maxPoints: 600, height: 110 });
        break;
      case 'PV':
        plotX = host.createPlot({ title: 'Isotherm: P vs area', type: 'xy', series: [{ name: 'measured', color: accent, points: true }, { name: 'NkT/A', color: wh, dashed: true }, { name: 'hard-disk EOS', color: cy, dashed: true }], xLabel: 'area A (σ²)', yLabel: 'P', height: 130 });
        break;
      case 'TA':
        plotX = host.createPlot({ title: 'Adiabat: T vs area', type: 'xy', series: [{ name: 'measured', color: accent }, { name: 'T₀A₀/A', color: wh, dashed: true }, { name: 'excl. area', color: cy, dashed: true }], xLabel: 'area A (σ²)', yLabel: 'T', height: 130 });
        break;
      case 'mix':
        plotX = host.createPlot({ title: 'Entropy of mixing ΔS / Nk ln2', type: 'line', series: [{ name: 'coarse-grained', color: accent }, { name: 'max', color: wh, dashed: true }], xLabel: 't (τ)', yMin: 0, yMax: 1.1, maxPoints: 600, height: 110 });
        break;
      case 'profile':
        plotX = host.createPlot({ title: 'Temperature profile T(x)', type: 'xy', series: [{ name: 'measured T', color: accent }, { name: 'kinetic theory κ∝√T', color: wh, dashed: true }, { name: 'density (rel.)', color: cy }], xLabel: 'x (σ)', yLabel: 'T', height: 130 });
        break;
      case 'msd':
        plotX = host.createPlot({ title: 'Brownian MSD ⟨Δr²⟩', type: 'xy', series: [{ name: 'measured', color: accent }, { name: 'fit 4Dt + c', color: wh, dashed: true }], xLabel: 'lag t (τ)', yLabel: 'σ²', height: 130 });
        break;
      case 'baro':
        plotX = host.createPlot({ title: 'Density vs height', type: 'xy', series: [{ name: 'light', color: cy }, { name: 'n₀e^(−mgh/kT)', color: cy, dashed: true }, { name: 'heavy', color: am }, { name: '', color: am, dashed: true }], xLabel: 'height h (σ)', yLabel: 'n (σ⁻²)', height: 130 });
        break;
      case 'caloric':
        plotX = host.createPlot({ title: 'Caloric curve U/N vs T', type: 'xy', series: [{ name: 'cooling', color: cy, points: true }, { name: 'heating', color: accent, points: true }], xLabel: 'T (ε/k)', yLabel: 'U/N (ε)', height: 130 });
        break;
      case 'demon':
        plotX = host.createPlot({ title: 'Chamber temperatures', type: 'line', series: [{ name: 'T left', color: cy }, { name: 'T right', color: accent }], xLabel: 't (τ)', maxPoints: 600, height: 110 });
        break;
      case 'graham':
        plotX = host.createPlot({ title: 'Fraction effused', type: 'line', series: [{ name: 'light m=1', color: cy }, { name: 'heavy m=4', color: am }, { name: 'theory', color: cy, dashed: true }, { name: '', color: am, dashed: true }], xLabel: 't (τ)', yMin: 0, yMax: 0.55, maxPoints: 600, height: 120 });
        break;
    }
  }

  function resetMeasurements() {
    Pema = PvirEma = rateEma = J0 = J1 = NaN;
    measAge = 0;
    lastImp = engine.impulse;
    lastColl = engine.pairColl;
    lastQ0 = engine.heatIn[0];
    lastQ1 = engine.heatIn[1];
    histFresh = true;
    tHist = tTP = tX = tMSD = 0;
    eRef = engine.totalEnergy();
    eRefT = engine.t;
    engine.nonConservative = false;
    throttleTime = 0;
    speedRatio = 1;
    trailN = trailHead = 0;
    trailTag = engine.tag;
    msd.reset();
    msdTag = engine.brownian;
    Dfit = NaN;
    psiS.fill(0);
    profKEa.fill(0);
    profNa.fill(0);
    baroAcc[0].fill(0);
    baroAcc[1].fill(0);
    baroW = 0;
    pvA.length = pvP.length = taA.length = taT.length = 0;
    calT[0].length = calT[1].length = calU[0].length = calU[1].length = 0;
    calTimer = 0;
    demonSeen = engine.demonPass;
    rejectSeen = engine.demonReject;
    doorFlash = 0;
    T0ad = engine.temperature();
    A0ad = engine.accessibleArea();
    gT0 = engine.t;
    mixS = 0;
    plotHist?.clear();
    plotTP?.clear();
    plotX?.clear();
  }

  // ───────────────────────────────────────────── presets
  function applyPreset(c: PresetCfg) {
    cfg = c;
    ptr = null;
    probe = null;
    probeStats = null;
    const set = (k: string, v: ParamValue) => host.setParam(k, v, true);
    set('model', c.model);
    set('radius', c.radius);
    set('eps', c.eps);
    set('gravity', c.gravity);
    set('thermostat', c.thermostat);
    set('T', c.T);
    set('program', c.program);
    set('piston', c.piston);
    set('pmass', c.pmass);
    set('pext', c.pext);
    set('period', c.period);
    set('thermL', c.thermL);
    set('TL', c.TL);
    set('thermR', c.thermR);
    set('TR', c.TR);
    set('partition', c.partition);
    set('hole', c.hole);
    set('door', c.door);
    set('color', c.color);
    set('trail', c.trail);
    set('glow', c.glow);
    set('speed', c.speed);

    const e = engine;
    e.clear();
    e.model = c.model;
    e.rSmall = c.radius;
    e.W = c.W;
    e.H = c.H;
    e.g = c.gravity;
    e.eps = c.eps;
    e.species = [0, 1, 2].map((k) => ({ mass: c.masses[k] ?? DEFAULT_MASS[k] }));
    e.thermostat = c.thermostat;
    e.Ttarget = c.T;
    e.tauT = c.tauT;
    e.pistonOn = c.piston !== 'off';
    e.pistonMode = c.piston === 'cycle' ? 'cycle' : 'free';
    e.pX = c.W;
    e.pM = c.pmass;
    e.pExt = c.pext;
    e.cyclePeriod = c.period;
    e.cycleMinFrac = c.cycleMinFrac;
    e.thermL = c.thermL;
    e.TL = c.TL;
    e.thermR = c.thermR;
    e.TR = c.TR;
    e.thermB = false;
    e.partOn = c.partition;
    e.partX = c.W / 2;
    e.holeY = c.H / 2;
    e.hole = c.hole;
    e.door = c.door;
    e.setSmallRadius(c.radius);

    const counts = c.fractions.map((f) => Math.round(f * c.N));
    const seq = (k: number) => {
      let acc = 0;
      for (let s = 0; s < counts.length; s++) {
        acc += counts[s];
        if (k < acc) return s;
      }
      return counts.length - 1;
    };
    if (c.init === 'split') {
      e.fill(counts[0], 0, 0, c.W / 2, c.H, () => 0, c.T);
      e.fill(counts[1] ?? 0, c.W / 2, 0, c.W, c.H, () => 1, c.T);
    } else if (c.init === 'left') {
      e.fill(c.N, 0, 0, e.partX, c.H, seq, c.T);
    } else {
      e.fill(c.N, 0, 0, c.W, c.H, seq, c.T, c.init === 'equal' ? 'equal' : 'mb');
    }
    N0s = [0, 0];
    for (let i = 0; i < e.n; i++) if (e.sp[i] < 2) N0s[e.sp[i]]++;
    if (c.brownian) {
      const i = e.insertBig(c.W / 2, c.H / 2, c.brownian.R, c.brownian.M, c.T);
      e.brownian = i;
      e.tag = i;
    } else if (c.trail) {
      let best = -1, bd = Infinity;
      for (let i = 0; i < e.n; i++) {
        const d = (e.x[i] - c.W / 2) ** 2 + (e.y[i] - c.H / 2) ** 2;
        if (d < bd) {
          bd = d;
          best = i;
        }
      }
      e.tag = best;
    }
    set('N', e.smallCount());
    lifted = false;
    liftFade = 0;
    prog = { phase: 0, timer: 0, dir: -1, paramT: 0 };
    makeExtraPlot(c.plot);
    resetMeasurements();
    fitCamera();
    syncVisibility();
  }

  function syncVisibility() {
    const lj = str('model') === 'lj';
    host.setParamVisible('radius', !lj);
    host.setParamVisible('eps', lj);
    const pm = str('piston');
    host.setParamVisible('pmass', pm === 'free');
    host.setParamVisible('pext', pm === 'free');
    host.setParamVisible('period', pm === 'cycle');
    host.setParamVisible('TL', bool('thermL'));
    host.setParamVisible('thermR', pm === 'off');
    host.setParamVisible('TR', bool('thermR') && pm === 'off');
    host.setParamVisible('hole', bool('partition'));
    host.setParamVisible('door', bool('partition'));
    host.setParamVisible('program', str('thermostat') !== 'off');
  }

  // ───────────────────────────────────────────── per-frame analysis
  function afterStep(simDt: number, realDt: number, requested: number) {
    const e = engine;
    speedRatio = requested > 0 ? speedRatio + (simDt / requested - speedRatio) * 0.1 : 1;
    throttleTime = e.throttled ? throttleTime + realDt : Math.max(0, throttleTime - realDt * 2);

    if (simDt > 0) {
      measAge += simDt;
      const a = (tau: number) => Math.max(1 - Math.exp(-simDt / tau), simDt / Math.max(measAge, simDt));
      const Pinst = (e.impulse - lastImp) / (simDt * e.accessiblePerimeter());
      Pema = Pema === Pema ? Pema + a(4) * (Pinst - Pema) : Pinst;
      const rinst = (e.pairColl - lastColl) / simDt;
      rateEma = rateEma === rateEma ? rateEma + a(3) * (rinst - rateEma) : rinst;
      const j0 = (e.heatIn[0] - lastQ0) / simDt, j1 = (e.heatIn[1] - lastQ1) / simDt;
      J0 = J0 === J0 ? J0 + a(20) * (j0 - J0) : j0;
      J1 = J1 === J1 ? J1 + a(20) * (j1 - J1) : j1;
      if (e.model === 'lj' && e.virTime > 0) {
        const vir = e.virAcc / e.virTime;
        const pv = (e.n * e.temperature() + 0.5 * vir) / e.accessibleArea();
        PvirEma = PvirEma === PvirEma ? PvirEma + a(4) * (pv - PvirEma) : pv;
      }
    }
    e.virAcc = 0;
    e.virTime = 0;
    lastImp = e.impulse;
    lastColl = e.pairColl;
    lastQ0 = e.heatIn[0];
    lastQ1 = e.heatIn[1];

    runProgram(simDt, realDt);

    // scheduled partition lift
    if (cfg.liftAt !== undefined && !lifted && e.t >= cfg.liftAt) {
      lifted = true;
      liftFade = 1;
      e.partOn = false;
      host.setParam('partition', false, true);
      syncVisibility();
      host.toast('Partition lifted — the gases mix irreversibly');
    }
    if (liftFade > 0) liftFade = Math.max(0, liftFade - realDt * 0.8);

    // demon door flashes
    if (e.demonPass !== demonSeen) {
      demonSeen = e.demonPass;
      doorFlash = 1;
      doorFlashSign = 1;
    } else if (e.demonReject !== rejectSeen) {
      rejectSeen = e.demonReject;
      if (doorFlash < 0.3) {
        doorFlash = 0.7;
        doorFlashSign = -1;
      }
    }
    doorFlash = Math.max(0, doorFlash - realDt * 4);

    // tagged particle trail & Brownian MSD
    if (e.tag !== trailTag) {
      trailTag = e.tag;
      trailN = trailHead = 0;
    }
    if (e.tag >= 0 && e.tag < e.n && simDt > 0) {
      trail[trailHead * 2] = e.x[e.tag];
      trail[trailHead * 2 + 1] = e.y[e.tag];
      trailHead = (trailHead + 1) % TRAIL;
      trailN = Math.min(TRAIL, trailN + 1);
    }
    if (e.brownian !== msdTag) {
      msdTag = e.brownian;
      msd.reset();
      Dfit = NaN;
    }
    if (e.brownian >= 0 && e.brownian < e.n && simDt > 0) msd.push(simDt, e.x[e.brownian], e.y[e.brownian]);

    // energy reference for the drift readout
    if (e.nonConservative) {
      e.nonConservative = false;
      eRef = e.totalEnergy();
      eRefT = e.t;
    }

    // continuous accumulators
    if (plotKind === 'profile' && simDt > 0) {
      AN.profileX(e, 0, e.xRight(), profKE, profN);
      const k = Math.max(1 - Math.exp(-simDt / 40), simDt / Math.max(measAge, simDt));
      for (let b = 0; b < PX; b++) {
        profKEa[b] += k * (profKE[b] - profKEa[b]);
        profNa[b] += k * (profN[b] - profNa[b]);
      }
    }
    if (plotKind === 'baro' && simDt > 0) {
      const k = Math.max(1 - Math.exp(-simDt / 60), simDt / Math.max(measAge, simDt));
      for (let s = 0; s < 2; s++) {
        AN.profileY(e, s, baroTmp);
        for (let b = 0; b < BY; b++) baroAcc[s][b] += k * (baroTmp[b] - baroAcc[s][b]);
      }
      baroW = 1;
    }
    if (plotKind === 'caloric' && simDt > 0) {
      calTimer += simDt;
      if (calTimer >= 1) {
        calTimer = 0;
        const s = prog.dir < 0 ? 0 : 1;
        calT[s].push(e.temperature());
        calU[s].push(e.pot / Math.max(1, e.n));
        if (calT[s].length > 1500) {
          calT[s].splice(0, 100);
          calU[s].splice(0, 100);
        }
      }
    }

    tHist += realDt;
    tTP += realDt;
    tX += realDt;
    tMSD += realDt;
    if (tHist > 1 / 15) {
      tHist = 0;
      updateHistogram();
    }
    if (tTP > 0.1) {
      tTP = 0;
      if (Pema === Pema) plotTP?.push(e.t, [e.temperature(), Pema]);
    }
    if (tX > 0.1) {
      tX = 0;
      updateExtraPlot();
    }
  }

  function runProgram(simDt: number, realDt: number) {
    const mode = str('program');
    if (mode === 'hold' || engine.thermostat === 'off' || simDt <= 0) return;
    const lo = cfg.progLo ?? 0.12, hi = cfg.progHi ?? Math.max(1.2, cfg.T), ramp = cfg.progRamp ?? 240, hold = cfg.progHold ?? 50;
    const rate = (hi - lo) / ramp;
    let T = engine.Ttarget;
    if (mode === 'cool') {
      T = Math.max(lo, T - rate * simDt);
      prog.dir = -1;
    } else if (mode === 'heat') {
      T = Math.min(hi, T + rate * simDt);
      prog.dir = 1;
    } else if (prog.phase === 0) {
      T -= rate * simDt;
      prog.dir = -1;
      if (T <= lo) {
        T = lo;
        prog.phase = 1;
        prog.timer = 0;
      }
    } else if (prog.phase === 1) {
      prog.timer += simDt;
      if (prog.timer > hold) prog.phase = 2;
    } else if (prog.phase === 2) {
      T += rate * simDt;
      prog.dir = 1;
      if (T >= hi) {
        T = hi;
        prog.phase = 3;
        prog.timer = 0;
      }
    } else {
      prog.timer += simDt;
      if (prog.timer > hold) prog.phase = 0;
    }
    engine.Ttarget = T;
    prog.paramT += realDt;
    if (prog.paramT > 0.25) {
      prog.paramT = 0;
      host.setParam('T', T, true);
    }
  }

  function mixtureOverlay(T: number): (v: number) => number {
    const xs: number[] = [], ms: number[] = [];
    const cnt = [0, 0, 0];
    let tot = 0;
    for (let i = 0; i < engine.n; i++) {
      if (engine.big[i]) continue;
      cnt[Math.min(2, engine.sp[i])]++;
      tot++;
    }
    for (let s = 0; s < 3; s++)
      if (cnt[s]) {
        xs.push(cnt[s] / Math.max(1, tot));
        ms.push(engine.species[s].mass);
      }
    return (v: number) => {
      let f = 0;
      for (let k = 0; k < xs.length; k++) f += xs[k] * AN.mb2d(v, ms[k], T);
      return f;
    };
  }

  function updateHistogram() {
    const e = engine;
    const T = e.temperature();
    let mMin = Infinity;
    for (let i = 0; i < e.n; i++) if (!e.big[i] && e.m[i] < mMin) mMin = e.m[i];
    if (!Number.isFinite(mMin)) mMin = 1;
    const target = 4.2 * Math.sqrt(Math.max(T, 1e-4) / mMin);
    if (histFresh || target > histVmax * 1.3 || target < histVmax * 0.6) {
      histVmax = target;
      histFresh = true;
    }
    AN.speedHistogram(e, histBins, histVmax);
    const k = histFresh ? 1 : 0.35;
    histFresh = false;
    let best = 0, bi = 0;
    for (let b = 0; b < HB; b++) {
      histEma[b] += k * (histBins[b] - histEma[b]);
      if (histEma[b] > best) {
        best = histEma[b];
        bi = b;
      }
    }
    vmpMeas = ((bi + 0.5) * histVmax) / HB;
    Hval = AN.hFunction(e, hScratch, 6 * Math.sqrt(Math.max(T, 1e-6)));
    plotHist?.setHistogram(histEma, 0, histVmax, mixtureOverlay(T));
  }

  function updateExtraPlot() {
    const e = engine;
    if (!plotX) return;
    const T = e.temperature();
    switch (plotKind) {
      case 'H':
        plotX.push(e.t, [Hval, AN.hEquilibrium(T)]);
        break;
      case 'PV': {
        if (measAge < 3 || Pema !== Pema) break;
        pvA.push(e.accessibleArea());
        pvP.push(Pema);
        if (pvA.length > 900) {
          pvA.splice(0, 100);
          pvP.splice(0, 100);
        }
        plotX.setSeries(0, pvA, pvP);
        const [lo, hi] = e.cycleBounds();
        const r = e.rRef, Ns = e.n, T0 = e.thermostat !== 'off' ? e.Ttarget : T;
        const As: number[] = [], Pi: number[] = [], Ph: number[] = [];
        for (let k = 0; k <= 60; k++) {
          const X = lo + ((hi - lo) * k) / 60;
          const A = (X - 2 * r) * (e.H - 2 * r);
          As.push(A);
          Pi.push((Ns * T0) / A);
          const eta = (Ns * Math.PI * r * r) / (X * e.H);
          Ph.push(((Ns * T0) / A) * AN.hendersonZ(eta));
        }
        plotX.setSeries(1, As, Pi);
        if (e.model === 'hd') plotX.setSeries(2, As, Ph);
        break;
      }
      case 'TA': {
        taA.push(e.accessibleArea());
        taT.push(T);
        if (taA.length > 2400) {
          taA.splice(0, 200);
          taT.splice(0, 200);
        }
        plotX.setSeries(0, taA, taT);
        const [lo, hi] = e.cycleBounds();
        const r = e.rRef;
        const NB = e.model === 'hd' ? e.n * 2 * Math.PI * r * r : 0;
        const As: number[] = [], Ti: number[] = [], Te: number[] = [];
        for (let k = 0; k <= 60; k++) {
          const X = lo + ((hi - lo) * k) / 60;
          const A = (X - 2 * r) * (e.H - 2 * r);
          As.push(A);
          Ti.push((T0ad * A0ad) / A);
          Te.push((T0ad * (A0ad - NB)) / Math.max(1, A - NB));
        }
        plotX.setSeries(1, As, Ti);
        if (NB > 0) plotX.setSeries(2, As, Te);
        break;
      }
      case 'mix':
        mixS = AN.mixingEntropy(e, 12, 7, mixCounts);
        plotX.push(e.t, [mixS, 1]);
        break;
      case 'profile': {
        const xr = e.xRight();
        const xs: number[] = [], ts: number[] = [], ns: number[] = [];
        let nTot = 0;
        for (let b = 0; b < PX; b++) nTot += profNa[b];
        const nMean = nTot / PX;
        const tMid = 0.5 * (e.TL + e.TR);
        for (let b = 0; b < PX; b++) {
          if (profNa[b] < 0.5) continue;
          xs.push(((b + 0.5) * xr) / PX);
          ts.push(profKEa[b] / profNa[b]);
          ns.push(nMean > 0 ? (profNa[b] / nMean) * tMid * 0.5 : 0);
        }
        plotX.setSeries(0, xs, ts);
        if (e.thermL && e.thermR && !e.pistonOn) {
          const a = Math.pow(e.TL, 1.5), b = Math.pow(e.TR, 1.5);
          const tx: number[] = [], ty: number[] = [];
          for (let k = 0; k <= 50; k++) {
            const x = (k / 50) * xr;
            tx.push(x);
            ty.push(Math.pow(a + ((b - a) * x) / xr, 2 / 3));
          }
          plotX.setSeries(1, tx, ty);
        }
        plotX.setSeries(2, xs, ns);
        break;
      }
      case 'msd': {
        if (tMSD < 0.5) break;
        tMSD = 0;
        const L = msd.compute(200, msdT, msdM);
        if (L < 4) break;
        const tmax = msdT[L - 1];
        const fit = AN.linFit(msdT, msdM, L, Math.min(12, tmax * 0.4));
        Dfit = fit.b / 4;
        plotX.setSeries(0, msdT.subarray(0, L), msdM.subarray(0, L));
        plotX.setSeries(1, [0, tmax], [fit.a, fit.a + fit.b * tmax]);
        break;
      }
      case 'baro': {
        if (!baroW) break;
        const dy = e.H / BY;
        const W = e.xRight() - 2 * e.rRef;
        const Hh = e.H - 2 * e.rRef;
        for (let s = 0; s < 2; s++) {
          const hs: number[] = [], ds: number[] = [];
          let Ns = 0;
          for (let b = 0; b < BY; b++) {
            hs.push((b + 0.5) * dy);
            ds.push(baroAcc[s][b] / (W * dy));
            Ns += baroAcc[s][b];
          }
          if (Ns < 1) continue;
          plotX.setSeries(2 * s, hs, ds);
          const a = (e.species[s].mass * e.g) / Math.max(T, 1e-6);
          const n0 = a > 1e-9 ? (Ns * a) / (W * (1 - Math.exp(-a * Hh))) : Ns / (W * Hh);
          const th: number[] = [], tv: number[] = [];
          for (let k = 0; k <= 48; k++) {
            const h = e.rRef + (k / 48) * Hh;
            th.push(h);
            tv.push(n0 * Math.exp(-a * (h - e.rRef)));
          }
          plotX.setSeries(2 * s + 1, th, tv);
        }
        break;
      }
      case 'caloric':
        plotX.setSeries(0, calT[0], calU[0]);
        plotX.setSeries(1, calT[1], calU[1]);
        break;
      case 'demon':
        if (!e.partOn) break;
        AN.chambers(e, 3, ch);
        plotX.push(e.t, [ch.nL ? ch.keL / ch.nL : NaN, ch.nR ? ch.keR / ch.nR : NaN]);
        break;
      case 'graham': {
        AN.chambers(e, 3, ch);
        const t = e.t - gT0;
        const fA = N0s[0] ? ch.nRs[0] / N0s[0] : 0, fB = N0s[1] ? ch.nRs[1] / N0s[1] : 0;
        const Ach = Math.max(1, (e.partX - e.wt - 2 * e.rRef) * (e.H - 2 * e.rRef));
        const w = Math.max(0, e.hole - 2 * e.rRef);
        const th = (m: number) => {
          const vbar = Math.sqrt((Math.PI * cfg.T) / (2 * m));
          const k = (vbar * w) / (Math.PI * Ach);
          return 0.5 * (1 - Math.exp(-2 * k * t));
        };
        plotX.push(e.t, [fA, fB, th(e.species[0].mass), th(e.species[1].mass)]);
        break;
      }
    }
  }

  // ───────────────────────────────────────────── tools
  function applyTools(realDt: number) {
    if (!ptr || ptr.kind !== 'brush' || !(hoverX === hoverX)) return;
    const tool = host.tool;
    const R = num('brush');
    const e = engine;
    if (tool === 'heat' || tool === 'cool') {
      const f = Math.exp((tool === 'heat' ? 0.9 : -1.1) * realDt);
      e.scaleInRadius(hoverX, hoverY, R, f);
      if (tool === 'heat') {
        // additive kicks so that even a frozen crystal can be melted
        const Tk = Math.max(0.3, colorT()) * 0.6 * realDt;
        const R2 = R * R;
        for (let i = 0; i < e.n; i++) {
          const dx = e.x[i] - hoverX, dy = e.y[i] - hoverY;
          if (dx * dx + dy * dy >= R2) continue;
          const s = Math.sqrt(Tk / e.m[i]);
          e.vx[i] += s * e.rand.gauss();
          e.vy[i] += s * e.rand.gauss();
        }
      }
    } else if (tool === 'spray') {
      const k = Math.max(1, Math.round(160 * realDt));
      const T = Math.max(0.05, e.n ? e.temperature() : cfg.T);
      const s = Math.min(2, Math.max(0, Number(str('spraySp')) || 0));
      for (let q = 0; q < k; q++) {
        const a = e.rand.next() * Math.PI * 2, rr = R * Math.sqrt(e.rand.next());
        e.tryInsert(hoverX + rr * Math.cos(a), hoverY + rr * Math.sin(a), s, T);
      }
      host.setParam('N', e.smallCount(), true);
    } else if (tool === 'erase') {
      if (e.removeInRadius(hoverX, hoverY, R)) host.setParam('N', e.smallCount(), true);
    }
  }

  const toWorld = (ev: PointerEvent): [number, number] => {
    const r = ov.getBoundingClientRect();
    return cam.toWorld(ev.clientX - r.left, ev.clientY - r.top);
  };

  function onDown(ev: PointerEvent) {
    if (ev.button !== 0) return;
    const [wx, wy] = toWorld(ev);
    hoverX = wx;
    hoverY = wy;
    hoverIn = true;
    const tool = host.tool;
    const e = engine;
    const base = { id: ev.pointerId, off: 0, sx: ev.clientX, sy: ev.clientY };
    if (tool === 'heat' || tool === 'cool' || tool === 'spray' || tool === 'erase') {
      ptr = { kind: 'brush', ...base };
    } else if (tool === 'drag') {
      const tol = Math.max(1.2, cam.px(10));
      if (e.pistonOn && wx > e.pX - tol && wx < e.pX + e.pThick + tol && wy > -2 && wy < e.H + 2) {
        ptr = { kind: 'piston', ...base, off: wx - e.pX };
        e.pistonDrag = e.pX;
      } else if (e.partOn && Math.abs(wx - e.partX) < tol + e.wt) {
        if (Math.abs(wy - e.holeY) < e.hole / 2 + tol) {
          ptr = { kind: 'hole', ...base, off: wy - e.holeY };
        } else {
          ptr = { kind: 'part', ...base, off: wx - e.partX };
          e.partDrag = e.partX;
        }
      } else if (!hintShown) {
        hintShown = true;
        host.toast('Grab the piston or the partition (enable them under Container)');
      }
    } else if (tool === 'brown') {
      if (e.countBig() >= 6) host.toast('At most 6 Brownian particles');
      else {
        const i = e.insertBig(wx, wy, 3.2, 15, Math.max(0.05, e.temperature()));
        if (i >= 0) {
          e.brownian = i;
          e.tag = i;
          if (plotKind !== 'msd') makeExtraPlot('msd');
          host.setParam('N', e.smallCount(), true);
          if (!bool('trail')) host.setParam('trail', true, true);
        }
      }
    } else if (tool === 'demon') {
      if (!e.partOn) {
        host.setParam('partition', true);
        if (e.hole < 3) host.setParam('hole', 5);
        host.setParam('door', 'demon');
        host.toast('Partition with demon trapdoor installed');
      } else {
        const order: DoorMode[] = ['open', 'closed', 'demon'];
        const next = order[(order.indexOf(e.door) + 1) % 3];
        if (e.hole < 1) host.setParam('hole', 5);
        host.setParam('door', next);
        host.toast(next === 'demon' ? 'Door: Maxwell’s demon (fast → right, slow → left)' : next === 'open' ? 'Door: open (effusion)' : 'Door: closed');
      }
    } else if (tool === 'probe') {
      ptr = { kind: 'probe', ...base };
      probe = { x0: wx, y0: wy, x1: wx, y1: wy };
      probeStats = null;
    }
    if (ptr) {
      try {
        ov.setPointerCapture(ev.pointerId);
      } catch {
        /* ignore */
      }
    }
  }

  function onMove(ev: PointerEvent) {
    const [wx, wy] = toWorld(ev);
    hoverX = wx;
    hoverY = wy;
    hoverIn = true;
    if (!ptr || ev.pointerId !== ptr.id) return;
    const e = engine;
    if (ptr.kind === 'piston') e.pistonDrag = wx - ptr.off;
    else if (ptr.kind === 'part') e.partDrag = wx - ptr.off;
    else if (ptr.kind === 'hole') e.holeY = Math.min(e.H - e.hole / 2 - 0.5, Math.max(e.hole / 2 + 0.5, wy - ptr.off));
    else if (ptr.kind === 'probe' && probe) {
      probe.x1 = wx;
      probe.y1 = wy;
    }
  }

  function endPointer(ev: PointerEvent) {
    if (!ptr || ev.pointerId !== ptr.id) return;
    const e = engine;
    if (ptr.kind === 'piston') {
      e.pistonDrag = null;
      if (e.pistonMode === 'cycle') e.syncCycleToPiston(true);
      else e.pV = Math.max(-1, Math.min(1, e.pV));
    } else if (ptr.kind === 'part') {
      e.partDrag = null;
    } else if (ptr.kind === 'probe' && probe) {
      const moved = Math.hypot(ev.clientX - ptr.sx, ev.clientY - ptr.sy);
      if (moved < 5) {
        // click: tag the nearest particle (or clear the tag)
        probe = null;
        let best = -1, bd = Math.max(2.5, cam.px(14)) ** 2;
        for (let i = 0; i < e.n; i++) {
          const d = (e.x[i] - hoverX) ** 2 + (e.y[i] - hoverY) ** 2;
          if (d < bd) {
            bd = d;
            best = i;
          }
        }
        e.tag = best;
        if (best >= 0 && !bool('trail')) host.setParam('trail', true, true);
      } else probeStats = AN.probeRect(e, probe.x0, probe.y0, probe.x1, probe.y1);
    }
    ptr = null;
  }

  const onLeave = () => {
    hoverIn = false;
  };

  // ───────────────────────────────────────────── rendering
  const fallbackInst = new Float32Array(MAXN * 3);
  const fallbackCol = new Float32Array(MAXN * 4);

  function fillInstances(): number {
    const e = engine;
    const n = e.n;
    const inst = glr ? glr.inst : fallbackInst;
    const col = glr ? glr.col : fallbackCol;
    const mode = str('color');
    const ct = colorT();
    const uScale = 1 / (3 * Math.sqrt(Math.max(ct, 1e-6)));
    const keScale = 1 / (4 * Math.max(ct, 1e-6));
    if (mode === 'order' && psiFrame++ % 3 === 0) {
      e.computePsi6(psi, e.model === 'lj' ? 1.5 : 2.9 * e.rRef);
      for (let i = 0; i < n; i++) psiS[i] += 0.5 * (psi[i] - psiS[i]);
    }
    const tag = e.tag;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3, i4 = i * 4;
      inst[i3] = e.x[i];
      inst[i3 + 1] = e.y[i];
      inst[i3 + 2] = e.r[i];
      let r: number, gg: number, b: number;
      const v2 = e.vx[i] * e.vx[i] + e.vy[i] * e.vy[i];
      if (e.big[i]) {
        [r, gg, b] = BIG_RGB;
      } else if (mode === 'species') {
        const c = SPECIES_RGB[Math.min(2, e.sp[i])];
        const k = 0.72 + 0.45 * Math.min(1, Math.sqrt(e.m[i] * v2) * uScale);
        r = c[0] * k;
        gg = c[1] * k;
        b = c[2] * k;
      } else {
        let t: number, L: Float32Array;
        if (mode === 'ke') {
          t = 0.5 * e.m[i] * v2 * keScale;
          L = KE_LUT;
        } else if (mode === 'order') {
          t = psiS[i];
          L = ORDER_LUT;
        } else {
          t = Math.sqrt(e.m[i] * v2) * uScale;
          L = SPEED_LUT;
        }
        const li = Math.max(0, Math.min(255, (t * 255) | 0)) * 3;
        r = L[li];
        gg = L[li + 1];
        b = L[li + 2];
      }
      col[i4] = r;
      col[i4 + 1] = gg;
      col[i4 + 2] = b;
      col[i4 + 3] = e.big[i] ? 1.6 : i === tag ? 2 : 1;
    }
    return n;
  }

  function drawFallbackParticles(n: number) {
    cam.apply(ctx, dpr);
    for (let i = 0; i < n; i++) {
      const c = (k: number) => Math.round(Math.min(1, fallbackCol[i * 4 + k]) * 255);
      ctx.fillStyle = `rgb(${c(0)},${c(1)},${c(2)})`;
      ctx.beginPath();
      ctx.arc(fallbackInst[i * 3], fallbackInst[i * 3 + 1], fallbackInst[i * 3 + 2], 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function screenText(text: string, wx: number, wy: number, color: string, align: CanvasTextAlign = 'left', dx = 0, dy = 0) {
    const [sx, sy] = cam.toScreen(wx, wy);
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.font = '10.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.textAlign = align;
    ctx.textBaseline = 'middle';
    ctx.fillStyle = color;
    ctx.fillText(text, sx + dx, sy + dy);
    ctx.restore();
  }

  function wallFill(x0: number, y0: number, x1: number, y1: number, vertical: boolean, kind: 'metal' | 'hot' | 'cold') {
    const gr = vertical ? ctx.createLinearGradient(x0, 0, x1, 0) : ctx.createLinearGradient(0, y0, 0, y1);
    if (kind === 'metal') {
      gr.addColorStop(0, '#1b2130');
      gr.addColorStop(0.45, '#3a4560');
      gr.addColorStop(0.55, '#46526e');
      gr.addColorStop(1, '#161b27');
    } else if (kind === 'hot') {
      gr.addColorStop(0, '#5a1408');
      gr.addColorStop(0.5, '#ff6a32');
      gr.addColorStop(1, '#ffc070');
    } else {
      gr.addColorStop(0, '#0a2a48');
      gr.addColorStop(0.5, '#3dbdff');
      gr.addColorStop(1, '#d4f6ff');
    }
    ctx.fillStyle = gr;
    ctx.fillRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
  }

  function drawOverlay(nParticles: number) {
    const e = engine;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, ov.width, ov.height);
    const xr = e.xRight(), H = e.H;
    const xf = frameRight();
    const wallT = Math.max(cam.px(7), 0.45);
    const now = performance.now() / 1000;

    // grid outside the container
    ctx.save();
    cam.apply(ctx, dpr);
    const [bx0, by0, bx1, by1] = cam.bounds();
    ctx.beginPath();
    ctx.rect(bx0 - 1, by0 - 1, bx1 - bx0 + 2, by1 - by0 + 2);
    ctx.rect(-wallT, -wallT, xf + 2 * wallT, H + 2 * wallT);
    ctx.clip('evenodd');
    drawWorldGrid(ctx, cam, dpr, { labels: false, color: 'rgba(140,160,200,0.035)', majorColor: 'rgba(140,160,200,0.07)' });
    ctx.restore();

    if (!glr) drawFallbackParticles(nParticles);

    cam.apply(ctx, dpr);
    const refT = Math.max(0.05, colorT());

    // thermal glow (light spilling from hot / cold walls)
    const glowWall = (x0: number, x1: number, T: number) => {
      const hot = T >= refT;
      const inten = Math.min(1, Math.abs(Math.log(T / refT)) / 1.5 + 0.25);
      const gr = ctx.createLinearGradient(x0, 0, x1, 0);
      const a = 0.2 * inten * (0.85 + 0.15 * Math.sin(now * 2.2));
      const c = hot ? '255,96,48' : '70,190,255';
      gr.addColorStop(0, `rgba(${c},${a.toFixed(3)})`);
      gr.addColorStop(1, `rgba(${c},0)`);
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      ctx.fillStyle = gr;
      ctx.fillRect(Math.min(x0, x1), 0, Math.abs(x1 - x0), H);
      ctx.restore();
      return hot;
    };
    let lwHot: boolean | null = null, rwHot: boolean | null = null;
    if (e.thermL) lwHot = glowWall(0, Math.min(9, xr * 0.3), e.TL);
    if (e.thermR && !e.pistonOn) rwHot = glowWall(xr, xr - Math.min(9, xr * 0.3), e.TR);

    // gravity tint
    if (e.g > 0) {
      const gr = ctx.createLinearGradient(0, 0, 0, H);
      const a = Math.min(0.08, e.g * 0.8);
      gr.addColorStop(0, `rgba(120,140,255,${a.toFixed(3)})`);
      gr.addColorStop(1, 'rgba(120,140,255,0)');
      ctx.fillStyle = gr;
      ctx.fillRect(0, 0, xr, H);
    }

    // trail of the tagged particle
    if (bool('trail') && trailN > 1) {
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      const seg = 60;
      const isBig = e.tag >= 0 && e.tag < e.n && !!e.big[e.tag];
      const tc = isBig ? '255,226,170' : '255,255,255';
      ctx.lineWidth = cam.px(isBig ? 2 : 1.4);
      for (let s0 = 0; s0 < trailN - 1; s0 += seg) {
        const s1 = Math.min(trailN - 1, s0 + seg);
        const age = (s0 + s1) / 2 / trailN;
        ctx.strokeStyle = `rgba(${tc},${(0.05 + 0.6 * age).toFixed(3)})`;
        ctx.beginPath();
        for (let k = s0; k <= s1; k++) {
          const idx = (trailHead - trailN + k + TRAIL) % TRAIL;
          const x = trail[idx * 2], y = trail[idx * 2 + 1];
          if (k === s0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    }
    if (e.tag >= 0 && e.tag < e.n) {
      ctx.strokeStyle = 'rgba(255,255,255,0.85)';
      ctx.lineWidth = cam.px(1.3);
      ctx.beginPath();
      ctx.arc(e.x[e.tag], e.y[e.tag], e.r[e.tag] + cam.px(4), 0, Math.PI * 2);
      ctx.stroke();
    }

    // region behind the piston
    if (e.pistonOn) {
      const x0 = e.pX + e.pThick;
      if (xf > x0) {
        ctx.fillStyle = '#070910';
        ctx.fillRect(x0, 0, xf - x0, H);
        ctx.save();
        ctx.beginPath();
        ctx.rect(x0, 0, xf - x0, H);
        ctx.clip();
        ctx.strokeStyle = 'rgba(120,135,170,0.07)';
        ctx.lineWidth = cam.px(1);
        ctx.beginPath();
        for (let s = -H; s < xf - x0 + H; s += 2.2) {
          ctx.moveTo(x0 + s, 0);
          ctx.lineTo(x0 + s + H, H);
        }
        ctx.stroke();
        ctx.restore();
      }
    }

    // container walls
    ctx.save();
    ctx.shadowColor = 'rgba(0,0,0,0.6)';
    ctx.shadowBlur = 12 * dpr;
    wallFill(-wallT, -wallT, xf + wallT, 0, false, 'metal');
    wallFill(-wallT, H, xf + wallT, H + wallT, false, 'metal');
    ctx.restore();
    const vwall = (x0: number, x1: number, hot: boolean | null) => {
      if (hot === null) {
        wallFill(x0, -wallT, x1, H + wallT, true, 'metal');
        return;
      }
      ctx.save();
      ctx.shadowColor = hot ? 'rgba(255,90,40,0.95)' : 'rgba(80,200,255,0.95)';
      ctx.shadowBlur = (14 + 6 * Math.sin(now * 2.2)) * dpr;
      wallFill(x0, -wallT, x1, H + wallT, true, hot ? 'hot' : 'cold');
      ctx.restore();
    };
    vwall(-wallT, 0, lwHot);
    vwall(xf + wallT, xf, rwHot);
    ctx.strokeStyle = 'rgba(170,190,235,0.28)';
    ctx.lineWidth = cam.px(1);
    ctx.strokeRect(0, 0, xf, H);
    ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    ctx.strokeRect(-wallT, -wallT, xf + 2 * wallT, H + 2 * wallT);

    // piston
    if (e.pistonOn) {
      const x0 = e.pX, x1 = e.pX + e.pThick;
      const hot = ptr?.kind === 'piston' || (host.tool === 'drag' && hoverIn && hoverX > x0 - 1.5 && hoverX < x1 + 1.5 && hoverY > 0 && hoverY < H);
      const rh = Math.min(H * 0.14, 6);
      const rg = ctx.createLinearGradient(0, H / 2 - rh / 2, 0, H / 2 + rh / 2);
      rg.addColorStop(0, '#4b5568');
      rg.addColorStop(0.35, '#dfe6f0');
      rg.addColorStop(1, '#3a4252');
      ctx.fillStyle = rg;
      const rodEnd = xf + wallT + 6;
      ctx.fillRect(x1, H / 2 - rh / 2, rodEnd - x1, rh);
      const sg = ctx.createLinearGradient(x0, 0, x1, 0);
      sg.addColorStop(0, '#5a6576');
      sg.addColorStop(0.16, '#e4eaf3');
      sg.addColorStop(0.42, '#8b96a8');
      sg.addColorStop(0.72, '#c3ccd9');
      sg.addColorStop(1, '#3a4250');
      ctx.save();
      ctx.shadowColor = hot ? accent : 'rgba(0,0,0,0.7)';
      ctx.shadowBlur = (hot ? 18 : 10) * dpr;
      ctx.fillStyle = sg;
      ctx.fillRect(x0, 0, x1 - x0, H);
      ctx.restore();
      ctx.fillStyle = 'rgba(20,24,34,0.55)';
      for (const fy of [0.06, 0.09, 0.91, 0.94]) ctx.fillRect(x0, H * fy, x1 - x0, cam.px(1.5));
      ctx.strokeStyle = hot ? accent : 'rgba(255,255,255,0.6)';
      ctx.lineWidth = cam.px(hot ? 2 : 1.2);
      ctx.beginPath();
      ctx.moveTo(x0, 0);
      ctx.lineTo(x0, H);
      ctx.stroke();
      ctx.fillStyle = '#9aa6ba';
      ctx.beginPath();
      ctx.arc(rodEnd, H / 2, rh * 0.75, 0, Math.PI * 2);
      ctx.fill();
      const label = ptr?.kind === 'piston' ? 'dragging' : e.pistonMode === 'cycle' ? `motor ${fmt(e.cyclePeriod, 3)} τ` : `P_ext ${fmtP(e.pExt)}`;
      screenText(label, rodEnd, H / 2 + rh, 'rgba(200,210,230,0.75)', 'right', 0, 14);
      if (e.pistonMode === 'free' && e.pExt > 0) {
        const ay = H / 2 + rh * 1.4;
        ctx.strokeStyle = 'rgba(251,113,133,0.85)';
        ctx.lineWidth = cam.px(1.6);
        ctx.beginPath();
        ctx.moveTo(rodEnd - 0.5, ay);
        ctx.lineTo(x1 + 0.8, ay);
        ctx.moveTo(x1 + 0.8 + cam.px(6), ay + cam.px(5));
        ctx.lineTo(x1 + 0.8, ay);
        ctx.lineTo(x1 + 0.8 + cam.px(6), ay - cam.px(5));
        ctx.stroke();
      }
    }

    // partition & trapdoor
    const drawPartition = (alpha: number) => {
      const px = e.partX, wt = e.wt;
      const half = Math.max(0, e.hole) / 2;
      const yLo = e.holeY - half, yHi = e.holeY + half;
      const hot = ptr?.kind === 'part' || ptr?.kind === 'hole';
      ctx.save();
      ctx.globalAlpha = alpha;
      const pg = ctx.createLinearGradient(px - wt, 0, px + wt, 0);
      pg.addColorStop(0, '#5a6680');
      pg.addColorStop(0.5, '#d5deec');
      pg.addColorStop(1, '#4a556c');
      ctx.fillStyle = pg;
      ctx.shadowColor = hot ? accent : 'rgba(150,180,255,0.45)';
      ctx.shadowBlur = (hot ? 14 : 8) * dpr;
      const capsule = (y0: number, y1: number) => {
        if (y1 <= y0) return;
        ctx.beginPath();
        ctx.roundRect(px - wt, y0, 2 * wt, y1 - y0, wt);
        ctx.fill();
      };
      capsule(-wallT * 0.5, yLo);
      capsule(yHi, H + wallT * 0.5);
      ctx.shadowBlur = 0;
      if (half > 0 && e.door !== 'open') {
        if (e.door === 'closed') {
          ctx.fillStyle = 'rgba(255,170,70,0.75)';
          ctx.fillRect(px - wt * 0.6, yLo, wt * 1.2, yHi - yLo);
        } else {
          const fl = doorFlash;
          const c = fl > 0 ? (doorFlashSign > 0 ? `rgba(110,255,170,${(0.45 + 0.55 * fl).toFixed(3)})` : `rgba(255,90,90,${(0.45 + 0.5 * fl).toFixed(3)})`) : 'rgba(190,140,255,0.8)';
          ctx.shadowColor = fl > 0 ? (doorFlashSign > 0 ? '#6effaa' : '#ff5a5a') : '#b38cff';
          ctx.shadowBlur = (8 + 14 * fl) * dpr;
          ctx.fillStyle = c;
          ctx.fillRect(px - wt * 0.5, yLo, wt, yHi - yLo);
        }
      }
      ctx.restore();
      if (alpha > 0.5 && half > 0) {
        if (e.door === 'demon') screenText(`demon  ✓${e.demonPass}  ✗${e.demonReject}`, px, H, 'rgba(200,170,255,0.9)', 'center', 0, -12 - cam.zoom * wallT);
        else if (e.door === 'open') screenText(`hole ${fmt(e.hole, 3)} σ`, px, H, 'rgba(190,200,220,0.6)', 'center', 0, -12 - cam.zoom * wallT);
      }
    };
    if (e.partOn) drawPartition(1);
    else if (liftFade > 0) drawPartition(liftFade);

    // tool overlays
    const tool = host.tool;
    if (hoverIn && (tool === 'heat' || tool === 'cool' || tool === 'spray' || tool === 'erase') && hoverX === hoverX) {
      const R = num('brush');
      const c = tool === 'heat' ? '255,106,61' : tool === 'cool' ? '92,200,255' : tool === 'spray' ? '124,240,168' : '203,213,225';
      const active = ptr?.kind === 'brush';
      if (active) {
        const gr = ctx.createRadialGradient(hoverX, hoverY, 0, hoverX, hoverY, R);
        gr.addColorStop(0, `rgba(${c},0.22)`);
        gr.addColorStop(1, `rgba(${c},0)`);
        ctx.save();
        ctx.globalCompositeOperation = 'lighter';
        ctx.fillStyle = gr;
        ctx.beginPath();
        ctx.arc(hoverX, hoverY, R, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
      ctx.strokeStyle = `rgba(${c},${active ? 0.95 : 0.55})`;
      ctx.lineWidth = cam.px(1.4);
      ctx.setLineDash([cam.px(5), cam.px(4)]);
      ctx.beginPath();
      ctx.arc(hoverX, hoverY, R, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      if (active) {
        const ps = AN.probeRect(e, hoverX - R * 0.7, hoverY - R * 0.7, hoverX + R * 0.7, hoverY + R * 0.7);
        const [tv, tu] = fmtT(ps.T);
        screenText(tool === 'spray' || tool === 'erase' ? `N = ${e.smallCount()}` : `T_local ${ps.n > 1 ? tv : '—'} ${tu}`, hoverX + R * 0.72, hoverY + R * 0.72, `rgb(${c})`, 'left', 6, 0);
      }
    }
    if (probe) {
      const x0 = Math.min(probe.x0, probe.x1), x1 = Math.max(probe.x0, probe.x1);
      const y0 = Math.min(probe.y0, probe.y1), y1 = Math.max(probe.y0, probe.y1);
      ctx.fillStyle = 'rgba(251,113,133,0.07)';
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeStyle = accent;
      ctx.lineWidth = cam.px(1.3);
      ctx.setLineDash([cam.px(6), cam.px(4)]);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.setLineDash([]);
      if (!probeStats || psiFrame % 8 === 0 || ptr?.kind === 'probe') probeStats = AN.probeRect(e, x0, y0, x1, y1);
      const ps = probeStats;
      const [tv, tu] = fmtT(ps.T);
      const dens = argon() ? `${fmt(ps.density * AR.n, 3)} nm⁻²` : `${fmt(ps.density, 3)} σ⁻²`;
      const lines = ['PROBE', `N  ${ps.n}`, `n  ${dens}`, `T  ${ps.n > 1 ? tv : '—'} ${tu}`, `u  ${fmtV(Math.hypot(ps.ux, ps.uy))} ${unitV()}`];
      const [sx, sy] = cam.toScreen(x1, y1);
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.font = '10.5px "JetBrains Mono", ui-monospace, monospace';
      const bw = 156, bh = lines.length * 15 + 10;
      const bx = Math.max(8, Math.min(vw - bw - 8, sx + 8)), by = Math.max(8, Math.min(vh - bh - 8, sy - bh));
      ctx.fillStyle = 'rgba(8,11,18,0.85)';
      ctx.strokeStyle = 'rgba(251,113,133,0.5)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 6);
      ctx.fill();
      ctx.stroke();
      ctx.textBaseline = 'top';
      lines.forEach((l, k) => {
        ctx.fillStyle = k === 0 ? accent : '#e6ebf5';
        ctx.fillText(l, bx + 9, by + 6 + k * 15);
      });
      ctx.restore();
    }

    // labels: wall temperatures, gravity, scale bar, dimensions
    if (e.thermL) {
      const [tv, tu] = fmtT(e.TL);
      screenText(`${lwHot ? 'HOT' : 'COLD'} ${tv} ${tu}`, 0, H, lwHot ? '#ff9a6a' : '#8ad8ff', 'left', 0, -12 - cam.zoom * wallT);
    }
    if (e.thermR && !e.pistonOn) {
      const [tv, tu] = fmtT(e.TR);
      screenText(`${rwHot ? 'HOT' : 'COLD'} ${tv} ${tu}`, xf, H, rwHot ? '#ff9a6a' : '#8ad8ff', 'right', 0, -12 - cam.zoom * wallT);
    }
    if (e.g > 0) {
      const gx = -wallT - cam.px(16);
      ctx.strokeStyle = 'rgba(150,170,255,0.7)';
      ctx.lineWidth = cam.px(1.5);
      for (const fy of [0.72, 0.28]) {
        const y = H * fy, L = cam.px(18);
        ctx.beginPath();
        ctx.moveTo(gx, y + L / 2);
        ctx.lineTo(gx, y - L / 2);
        ctx.moveTo(gx - cam.px(4), y - L / 2 + cam.px(5));
        ctx.lineTo(gx, y - L / 2);
        ctx.lineTo(gx + cam.px(4), y - L / 2 + cam.px(5));
        ctx.stroke();
      }
      screenText('g', gx, H * 0.5, 'rgba(170,185,255,0.9)', 'center');
    }
    // scale bar
    const nice = [1, 2, 5, 10, 20, 50, 100];
    let sb = 10;
    for (const v of nice) if (v * cam.zoom <= 110) sb = v;
    const sby = -wallT - cam.px(13);
    ctx.strokeStyle = 'rgba(200,210,230,0.6)';
    ctx.lineWidth = cam.px(1.3);
    ctx.beginPath();
    ctx.moveTo(0, sby + cam.px(4));
    ctx.lineTo(0, sby);
    ctx.lineTo(sb, sby);
    ctx.lineTo(sb, sby + cam.px(4));
    ctx.stroke();
    screenText(argon() ? `${fmt(sb * AR.L, 3)} nm` : `${sb} σ`, sb, sby, 'rgba(200,210,230,0.65)', 'left', 6, 0);
    const dim = argon() ? `${fmt(xr * AR.L, 3)} × ${fmt(H * AR.L, 3)} nm` : `${fmt(xr, 3)} × ${fmt(H, 3)} σ`;
    screenText(`${e.model === 'lj' ? 'Lennard-Jones 12-6' : 'hard disks'} · ${dim}`, xf, sby, 'rgba(170,182,210,0.55)', 'right');

    if (throttleTime > 0.8) {
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.font = '11px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillStyle = 'rgba(255,190,110,0.85)';
      ctx.fillText(`CPU-limited: running at ${Math.round(Math.min(1, speedRatio) * 100)}% of the requested sim speed`, vw / 2, vh - 112);
      ctx.restore();
    }
  }

  // ───────────────────────────────────────────── lab object
  const P0 = PRESETS[0];
  const lab: Lab = {
    params: [
      { type: 'select', key: 'model', label: 'Interaction', group: 'Model', value: P0.model, options: [{ value: 'hd', label: 'Hard disks (exact elastic)' }, { value: 'lj', label: 'Lennard-Jones 12-6' }], help: 'Hard disks: exact elastic collisions with time-of-impact correction. LJ: cut & shifted at 2.5σ, velocity-Verlet (h = 0.005τ) — allows gas, liquid and solid.' },
      { type: 'range', key: 'N', label: 'Particles N', group: 'Model', min: 10, max: 3000, step: 10, value: P0.N, help: 'Live: particles are added at random free spots or removed at random.' },
      { type: 'range', key: 'radius', label: 'Disk radius', group: 'Model', min: 0.15, max: 1.2, step: 0.01, value: P0.radius, unit: 'σ', digits: 2, help: 'Hard-disk radius (live). The packing fraction η = Nπr²/A sets the non-ideality.' },
      { type: 'range', key: 'eps', label: 'LJ well depth ε', group: 'Model', min: 0.2, max: 3, step: 0.05, value: P0.eps, unit: 'ε₀', digits: 2, hidden: true, help: 'Depth of the Lennard-Jones well (live). Deeper wells condense at higher T.' },
      { type: 'range', key: 'gravity', label: 'Gravity g', group: 'Model', min: 0, max: 0.3, step: 0.002, value: P0.gravity, unit: 'ε/mσ', digits: 3, help: 'Uniform field along −y. Scale height h = kT/mg.' },

      { type: 'select', key: 'thermostat', label: 'Thermostat', group: 'Heat bath', value: P0.thermostat, options: [{ value: 'off', label: 'Off (isolated, NVE)' }, { value: 'berendsen', label: 'Berendsen (velocity rescale)' }, { value: 'andersen', label: 'Andersen (stochastic collisions)' }] },
      { type: 'range', key: 'T', label: 'Temperature T', group: 'Heat bath', min: 0.05, max: 10, scale: 'log', value: P0.T, unit: 'ε/k', digits: 3, help: 'Thermostat target. With the thermostat off, moving this slider instantly rescales every velocity to the new temperature.' },
      { type: 'select', key: 'program', label: 'Temperature program', group: 'Heat bath', value: P0.program, hidden: true, options: [{ value: 'hold', label: 'Hold' }, { value: 'cool', label: 'Slow cooling' }, { value: 'heat', label: 'Slow heating' }, { value: 'cycle', label: 'Cool ↔ heat cycle' }], help: 'Ramps the thermostat target slowly (≈0.004 ε/k per τ).' },

      { type: 'select', key: 'piston', label: 'Piston (right wall)', group: 'Container', value: P0.piston, options: [{ value: 'off', label: 'Off (fixed wall)' }, { value: 'free', label: 'Free: mass + external pressure' }, { value: 'cycle', label: 'Motor: slow compress / expand' }] },
      { type: 'range', key: 'pmass', label: 'Piston mass M', group: 'Container', min: 2, max: 1000, scale: 'log', value: P0.pmass, unit: 'm', digits: 3, hidden: true },
      { type: 'range', key: 'pext', label: 'External pressure', group: 'Container', min: 0, max: 1.5, step: 0.005, value: P0.pext, unit: 'ε/σ²', digits: 3, hidden: true, help: 'Constant force P_ext·H pushing the piston in. Total energy incl. ½MV² + P_ext·H·X is conserved.' },
      { type: 'range', key: 'period', label: 'Motor period', group: 'Container', min: 40, max: 4000, scale: 'log', value: P0.period, unit: 'τ', digits: 3, hidden: true, help: 'Long periods ≈ quasi-static (reversible); short periods heat the gas irreversibly.' },
      { type: 'toggle', key: 'thermL', label: 'Left wall thermal', group: 'Container', value: P0.thermL, help: 'Molecules hitting it are re-emitted with the wall’s Maxwellian flux distribution.' },
      { type: 'range', key: 'TL', label: 'Left wall T', group: 'Container', min: 0.05, max: 10, scale: 'log', value: P0.TL, unit: 'ε/k', digits: 3, hidden: true },
      { type: 'toggle', key: 'thermR', label: 'Right wall thermal', group: 'Container', value: P0.thermR },
      { type: 'range', key: 'TR', label: 'Right wall T', group: 'Container', min: 0.05, max: 10, scale: 'log', value: P0.TR, unit: 'ε/k', digits: 3, hidden: true },
      { type: 'toggle', key: 'partition', label: 'Partition', group: 'Container', value: P0.partition },
      { type: 'range', key: 'hole', label: 'Hole size', group: 'Container', min: 0, max: 30, step: 0.1, value: P0.hole, unit: 'σ', digits: 1, hidden: true },
      { type: 'select', key: 'door', label: 'Trapdoor', group: 'Container', value: P0.door, hidden: true, options: [{ value: 'open', label: 'Open (effusion)' }, { value: 'closed', label: 'Closed' }, { value: 'demon', label: 'Maxwell’s demon' }], help: 'Demon: passes a molecule left→right only if its KE exceeds the mean, right→left only if below.' },

      { type: 'range', key: 'brush', label: 'Brush radius', group: 'Tools', min: 1, max: 20, step: 0.5, value: 6, unit: 'σ', digits: 1 },
      { type: 'select', key: 'spraySp', label: 'Spray species', group: 'Tools', value: '0', options: [{ value: '0', label: 'A · cyan (m = 1)' }, { value: '1', label: 'B · amber (heavy)' }, { value: '2', label: 'C · violet (light)' }], help: 'Masses follow the preset (default A = 1, B = 4, C = 0.25).' },

      { type: 'select', key: 'color', label: 'Colour by', group: 'Display', value: P0.color, options: [{ value: 'speed', label: 'Speed (√m·v)' }, { value: 'species', label: 'Species' }, { value: 'ke', label: 'Kinetic energy' }, { value: 'order', label: 'Bond order ψ₆' }] },
      { type: 'toggle', key: 'trail', label: 'Trail of tagged particle', group: 'Display', value: P0.trail, help: 'Click a molecule with the Probe tool to tag it.' },
      { type: 'range', key: 'glow', label: 'Glow', group: 'Display', min: 0, max: 1, step: 0.01, value: P0.glow, digits: 2 },
      { type: 'select', key: 'units', label: 'Units', group: 'Display', value: 'reduced', options: [{ value: 'reduced', label: 'Reduced (σ, ε, τ, m)' }, { value: 'argon', label: 'Argon-equivalent SI' }], help: 'Argon: σ = 0.3405 nm, ε/k = 119.8 K, m = 39.95 u, τ = 2.156 ps. 2D pressure is a force per length (mN/m). Plots stay in reduced units.' },
      { type: 'range', key: 'speed', label: 'Sim speed', group: 'Display', min: 0.2, max: 60, scale: 'log', value: P0.speed, unit: 'τ/s', digits: 3 },

      { type: 'button', key: 'equal', label: 'All speeds equal  (E)', group: 'Actions', help: 'Give every molecule the same speed √(2kT/m) in a random direction: restarts the H-theorem experiment.' },
      { type: 'button', key: 'maxwell', label: 'Re-thermalise to Maxwell  (M)', group: 'Actions' },
      { type: 'button', key: 'clearProbe', label: 'Clear probe & tag', group: 'Actions' },
    ],
    tools: [
      { id: 'heat', label: 'Heat brush', icon: icons.flame, hint: 'Hold the left button to pump kinetic energy into the molecules under the brush. Wheel zooms, right-drag pans.' },
      { id: 'cool', label: 'Cool brush', icon: icons.snow, hint: 'Hold to drain kinetic energy locally — freeze a Lennard-Jones droplet into a crystal.' },
      { id: 'spray', label: 'Add particles', icon: icons.plus, hint: 'Hold to spray molecules (species chosen under Tools) at the gas temperature.' },
      { id: 'erase', label: 'Remove particles', icon: icons.eraser, hint: 'Hold to delete molecules under the brush.' },
      { id: 'drag', label: 'Piston / partition', icon: icons.piston, hint: 'Drag the piston to compress or expand; drag the partition sideways, or its hole up and down.' },
      { id: 'brown', label: 'Brownian particle', icon: ICON_BROWN, hint: 'Click to drop a heavy disk (R = 3.2σ, M = 15m); its trail and mean-squared displacement are tracked.' },
      { id: 'demon', label: 'Demon door', icon: ICON_DEMON, hint: 'Click to cycle the trapdoor: open → closed → Maxwell’s demon (installs a partition if needed).' },
      { id: 'probe', label: 'Probe', icon: icons.probe, hint: 'Drag a rectangle to measure local density and temperature. Click a molecule to tag it and follow its trail.' },
    ],
    presets: PRESETS.map((p) => ({ id: p.id, label: p.label, description: p.description })),
    equations: [
      { name: 'Maxwell–Boltzmann (2D) & equipartition', tex: 'f(v)=\\frac{m v}{k_B T}\\,e^{-m v^2/2k_B T},\\qquad \\big\\langle \\tfrac12 m v^2\\big\\rangle = k_B T', caption: 'The equilibrium speed law in two dimensions (dashed curve in the histogram). Two quadratic degrees of freedom give k<sub>B</sub>T of kinetic energy per molecule — this defines the temperature readout.' },
      { name: 'Pressure: momentum flux & virial', tex: 'P=\\frac{1}{L\\,\\Delta t}\\sum_{\\text{hits}}\\Delta p_\\perp,\\qquad PA=Nk_BT+\\tfrac12\\Big\\langle\\sum_{i<j}\\mathbf r_{ij}\\!\\cdot\\!\\mathbf F_{ij}\\Big\\rangle', caption: 'Measured as the time-averaged momentum delivered to the walls, and for LJ also from the virial. Z = PA/Nk<sub>B</sub>T → 1 for a dilute gas; hard disks follow Henderson’s EOS (1+η²/8)/(1−η)².' },
      { name: 'Boltzmann H-theorem', tex: 'H(t)=\\int f\\ln f\\;d^2v,\\qquad \\frac{dH}{dt}\\le 0,\\qquad S=-Nk_B H', caption: 'Collisions drive any velocity distribution towards Maxwell–Boltzmann; H falls (up to fluctuations) to H<sub>eq</sub> = −ln(2πk<sub>B</sub>T/m) − 1.' },
      { name: 'Lennard-Jones 12-6', tex: 'U(r)=4\\varepsilon\\Big[\\Big(\\frac{\\sigma}{r}\\Big)^{12}-\\Big(\\frac{\\sigma}{r}\\Big)^{6}\\Big]-U(r_c),\\qquad r<r_c=2.5\\,\\sigma', caption: 'Short-range repulsion plus van der Waals attraction. The attraction lets the gas condense and freeze into a hexagonal crystal (2D triple point ≈ 0.4 ε/k).' },
      { name: 'Adiabat (2D, γ = 2)', tex: 'T\\,A^{\\gamma-1}=\\text{const},\\qquad \\gamma=\\frac{f+2}{f}=2', caption: 'With f = 2 degrees of freedom the work done by a slow piston heats the gas so that T·A is conserved; finite disks replace A by A − NB₂ with B₂ = 2πr².' },
      { name: 'Barometric law', tex: 'n(h)=n_0\\,e^{-mgh/k_BT}', caption: 'The Boltzmann factor for potential energy mgh: each species thins out with its own scale height k<sub>B</sub>T/mg.' },
      { name: 'Einstein diffusion (2D)', tex: '\\big\\langle|\\Delta\\mathbf r(t)|^2\\big\\rangle \\to 4Dt,\\qquad D=\\frac{k_BT}{\\gamma}', caption: 'A heavy particle is ballistic (MSD ∝ t²) for t ≲ M/γ, then diffuses with an MSD growing linearly in time.' },
      { name: 'Effusion & Graham’s law', tex: '\\Phi=\\frac{n\\langle v\\rangle}{\\pi}\\,w,\\qquad \\langle v\\rangle=\\sqrt{\\frac{\\pi k_BT}{2m}}\\;\\Rightarrow\\;\\frac{\\Phi_1}{\\Phi_2}=\\sqrt{\\frac{m_2}{m_1}}', caption: 'Through a hole of width w smaller than the mean free path, molecules leak at a rate ∝ ⟨v⟩ ∝ 1/√m.' },
    ],
    about: `<p><b>A molecular gas you can touch.</b> Up to 3000 molecules move in a 2D box in reduced units (σ, ε, m, k<sub>B</sub> = 1; switch to argon-equivalent SI under <i>Display</i>). Temperature, pressure and entropy are not inputs — they are <i>measured</i> from the molecules: T from the mean kinetic energy, P from the momentum the walls receive (plus the virial for LJ), S from Boltzmann’s H-function of the live velocity histogram.</p>
<p><b>Methods.</b> Hard disks move ballistically (exact parabolas under gravity); every overlapping, approaching pair is rewound to its exact moment of contact, given the elastic impulse there, and advanced back — energy is conserved to round-off (≈10⁻¹⁴ after 10⁵ collisions). Lennard-Jones particles use velocity-Verlet with a cut-and-shifted potential. Neighbours come from a cell list in typed arrays. Thermal walls re-emit molecules with the wall’s Maxwellian <i>flux</i> distribution; the piston is a real mass under an external force (or a motor); the demon is a velocity-selective trapdoor; Berendsen or Andersen thermostats are optional.</p>
<p><b>Approximations.</b> Two dimensions; smooth walls; LJ molecules reflect specularly from hard walls; several contacts of one molecule within a sub-step are resolved sequentially (each exactly elastic). The H estimate assumes an isotropic distribution and carries a small histogram bias (~0.01).</p>
<ul>
<li>In <i>Approach to equilibrium</i>, press <b>E</b> again and again: the histogram always morphs back into Maxwell–Boltzmann and H always falls.</li>
<li>In <i>Ideal gas law</i>, raise <i>N</i> to 3000: Z climbs above 1 exactly as the hard-disk equation of state predicts.</li>
<li>Set the motor period to 60 τ in <i>Adiabatic compression</i>: the T–A loop opens up — irreversible heating.</li>
<li>In <i>Lennard-Jones phases</i>, freeze a droplet with the cool brush and watch golden hexagonal crystallites nucleate.</li>
</ul>`,

    mount(h) {
      host = h;
      accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#fb7185';
      if (!/^#[0-9a-f]{6}$/i.test(accent)) accent = '#fb7185';
      glCanvas = document.createElement('canvas');
      ov = document.createElement('canvas');
      host.container.append(glCanvas, ov);
      ov.style.touchAction = 'none';
      try {
        glr = new GLParticles(glCanvas, MAXN);
      } catch (err) {
        console.warn('thermo: WebGL2 unavailable, using Canvas2D fallback', err);
        glr = null;
      }
      ctx = ov.getContext('2d')!;
      detachCam = cam.attach(ov, { minZoom: 0.5, maxZoom: 400 });
      ov.addEventListener('pointerdown', onDown);
      ov.addEventListener('pointermove', onMove);
      ov.addEventListener('pointerup', endPointer);
      ov.addEventListener('pointercancel', endPointer);
      ov.addEventListener('pointerleave', onLeave);
      plotHist = host.createPlot({ title: 'Speed distribution f(v)', type: 'histogram', series: [{ name: 'measured', color: accent }, { name: 'Maxwell–Boltzmann', color: '#e8eef8', dashed: true }], xLabel: 'speed v (σ/τ)', height: 120 });
      plotTP = host.createPlot({ title: 'Temperature & wall pressure', type: 'line', series: [{ name: 'T', color: accent }, { name: 'P', color: '#5cc8ff' }], xLabel: 't (τ)', maxPoints: 500, height: 100 });
      mounted = true;
    },

    unmount() {
      mounted = false;
      detachCam();
      ov.removeEventListener('pointerdown', onDown);
      ov.removeEventListener('pointermove', onMove);
      ov.removeEventListener('pointerup', endPointer);
      ov.removeEventListener('pointercancel', endPointer);
      ov.removeEventListener('pointerleave', onLeave);
      glr?.dispose();
      glr = null;
    },

    resize(w, h, d) {
      dpr = d;
      vw = Math.max(1, w);
      vh = Math.max(1, h);
      const W = Math.max(1, Math.round(vw * d)), H = Math.max(1, Math.round(vh * d));
      glCanvas.width = W;
      glCanvas.height = H;
      ov.width = W;
      ov.height = H;
      cam.setViewport(vw, vh);
      fitCamera();
    },

    update(dt) {
      if (!mounted || !(dt > 0)) return;
      const realDt = dt / Math.max(1e-6, host.timeScale);
      try {
        applyTools(realDt);
        const requested = dt * num('speed');
        const simDt = engine.advance(requested, 11);
        afterStep(simDt, realDt, requested);
      } catch (err) {
        console.error('thermo update', err);
      }
    },

    render() {
      if (!mounted) return;
      try {
        const n = fillInstances();
        if (glr) glr.draw(n, { cx: cam.cx, cy: cam.cy, zoom: cam.zoom, width: vw, height: vh, dpr }, num('glow'), [0, 0, engine.xRight(), engine.H]);
        drawOverlay(n);
      } catch (err) {
        console.error('thermo render', err);
      }
    },

    onParam(key, value) {
      const e = engine;
      e.nonConservative = true;
      switch (key) {
        case 'model':
          e.setModel(value === 'lj' ? 'lj' : 'hd');
          if (value === 'lj' && e.thermostat === 'off') host.toast('Lennard-Jones: enable a thermostat to steer the phase');
          histFresh = true;
          break;
        case 'N': {
          const want = Math.round(Number(value));
          const got = e.setCount(want, pickRandom, Math.max(0.05, e.n ? e.temperature() : cfg.T));
          if (got < want - 5) host.toast(`Box full — ${got} particles fit`);
          host.setParam('N', got, true);
          break;
        }
        case 'radius':
          e.setSmallRadius(Number(value));
          break;
        case 'eps':
          e.eps = Number(value);
          e.markDirty();
          break;
        case 'gravity':
          e.g = Number(value);
          e.markDirty();
          break;
        case 'thermostat':
          e.thermostat = value as ThermostatKind;
          e.Ttarget = num('T');
          prog.phase = 0;
          break;
        case 'T':
          e.Ttarget = Number(value);
          if (e.thermostat === 'off') {
            e.rescaleTo(Number(value));
            histFresh = true;
          }
          break;
        case 'program':
          prog.phase = 0;
          prog.timer = 0;
          break;
        case 'piston': {
          const was = e.pistonOn;
          e.pistonOn = value !== 'off';
          e.pistonMode = value === 'cycle' ? 'cycle' : 'free';
          if (e.pistonOn && !was) {
            e.pX = e.W;
            e.pV = 0;
          }
          if (e.pistonMode === 'cycle') e.syncCycleToPiston(true);
          e.pistonDrag = null;
          fitCamera();
          break;
        }
        case 'pmass':
          e.pM = Number(value);
          break;
        case 'pext':
          e.pExt = Number(value);
          break;
        case 'period': {
          const old = e.cyclePeriod;
          e.cyclePeriod = Number(value);
          e.cycleT *= e.cyclePeriod / old;
          break;
        }
        case 'thermL':
          e.thermL = !!value;
          break;
        case 'TL':
          e.TL = Number(value);
          break;
        case 'thermR':
          e.thermR = !!value;
          break;
        case 'TR':
          e.TR = Number(value);
          break;
        case 'partition':
          e.partOn = !!value;
          if (e.partOn) {
            e.partX = Math.min(e.xRight() - 4, Math.max(4, e.partX || e.W / 2));
            e.holeY = Math.min(e.H - 1, Math.max(1, e.holeY || e.H / 2));
            e.clearPartitionSlab();
          }
          break;
        case 'hole':
          e.hole = Number(value);
          e.holeY = Math.min(e.H - e.hole / 2 - 0.5, Math.max(e.hole / 2 + 0.5, e.holeY));
          break;
        case 'door':
          e.door = value as DoorMode;
          break;
        case 'equal':
          e.thermalize(Math.max(0.02, e.temperature()), 'equal');
          histFresh = true;
          if (plotKind === 'H') plotX?.clear();
          break;
        case 'maxwell':
          e.thermalize(Math.max(0.02, e.thermostat !== 'off' ? e.Ttarget : e.temperature()), 'mb');
          histFresh = true;
          break;
        case 'clearProbe':
          probe = null;
          probeStats = null;
          e.tag = e.brownian;
          break;
      }
      syncVisibility();
    },

    onTool() {
      ptr = null;
      engine.pistonDrag = null;
      engine.partDrag = null;
    },

    loadPreset(id) {
      applyPreset(PRESETS.find((p) => p.id === id) ?? PRESETS[0]);
    },

    reset() {
      applyPreset(cfg);
    },

    readouts(): Readout[] {
      if (!mounted) return [];
      const e = engine;
      const out: Readout[] = [];
      const n = e.n, ns = e.smallCount();
      const T = e.temperature();
      const A = e.accessibleArea();
      const dens = ns / Math.max(1e-9, e.boxArea());
      out.push({ label: 'N · density', value: `${ns}${e.nBig ? '+' + e.nBig : ''} · ${argon() ? fmt(dens * AR.n, 3) : fmt(dens, 3)}`, unit: argon() ? 'nm⁻²' : 'σ⁻²' });
      const [tv, tu] = fmtT(T);
      out.push({ label: 'Temperature T', value: tv, unit: tu, color: '#ffb4c0' });
      let pv = Pema === Pema ? fmtP(Pema) : '—';
      if (e.model === 'lj' && PvirEma === PvirEma) pv += ` <small>vir ${fmtP(PvirEma)}</small>`;
      out.push({ label: 'Pressure P (wall)', value: pv, unit: unitP() });
      const Z = Pema === Pema && n > 0 && T > 0 ? (Pema * A) / (n * T) : NaN;
      const eta = AN.packing(e);
      out.push({ label: 'Z = PA / Nk_BT', value: `${Z === Z ? fmt(Z, 3) : '—'}${e.model === 'hd' ? ` <small>EOS ${fmt(AN.hendersonZ(eta), 3)}</small>` : ''}` });
      let s1 = 0, s2 = 0, k = 0;
      for (let i = 0; i < n; i++) {
        if (e.big[i]) continue;
        const v2 = e.vx[i] * e.vx[i] + e.vy[i] * e.vy[i];
        s1 += Math.sqrt(v2);
        s2 += v2;
        k++;
      }
      const vmean = k ? s1 / k : 0, vrms = k ? Math.sqrt(s2 / k) : 0;
      out.push({ label: '⟨v⟩ · v_rms · v_mp', value: `${fmtV(vmean)} · ${fmtV(vrms)} · ${fmtV(vmpMeas)}`, unit: unitV() });
      out.push({ label: 'Entropy S/Nk = −H', value: `${fmt(-Hval, 3)} <small>eq ${fmt(-AN.hEquilibrium(T), 3)}</small>` });
      if (e.model === 'hd') {
        const rate = rateEma === rateEma ? rateEma : 0;
        const lam = rate > 0 ? (vmean * ns) / (2 * rate) : NaN;
        const lamTh = 1 / (2 * Math.SQRT2 * dens * 2 * e.rRef * AN.contactG(eta));
        const rs = argon() ? `${fmt(rate / AR.t, 3)}/ps` : `${fmt(rate, 3)}/τ`;
        const ls = argon() ? `${fmt(lam * AR.L, 3)}nm` : `${fmt(lam, 3)}σ`;
        out.push({ label: 'Collisions · λ', value: `${rs} · ${ls} <small>th ${argon() ? fmt(lamTh * AR.L, 3) : fmt(lamTh, 3)}</small>` });
      } else {
        out.push({ label: 'Potential U/N', value: fmt(e.pot / Math.max(1, n), 4), unit: 'ε' });
      }
      // context-specific extras
      if (e.partOn && cfg.plot !== 'graham') {
        AN.chambers(e, 3, ch);
        const [a] = fmtT(ch.nL ? ch.keL / ch.nL : NaN);
        const [b, u] = fmtT(ch.nR ? ch.keR / ch.nR : NaN);
        out.push({ label: 'T left · right', value: `${a} · ${b}`, unit: u });
        out.push({ label: 'N left · right', value: `${ch.nL} · ${ch.nR}` });
      } else if (cfg.plot === 'graham' && e.partOn) {
        AN.chambers(e, 3, ch);
        const fA = N0s[0] ? ch.nRs[0] / N0s[0] : 0, fB = N0s[1] ? ch.nRs[1] / N0s[1] : 0;
        const ok = fA > 0.02 && fB > 0.01 && fA < 0.46 && fB < 0.46;
        const ratio = ok ? Math.log(1 - 2 * fA) / Math.log(1 - 2 * fB) : NaN;
        out.push({ label: 'Effused light · heavy', value: `${(fA * 100).toFixed(1)}% · ${(fB * 100).toFixed(1)}%` });
        out.push({ label: 'Rate ratio (theory 2)', value: ratio === ratio ? fmt(ratio, 3) : '…', color: '#7cf0a8' });
      } else if (cfg.plot === 'mix') {
        out.push({ label: 'Mixing ΔS / Nk ln2', value: fmt(mixS, 3) });
      } else if (cfg.plot === 'TA') {
        out.push({ label: 'T·A / T₀A₀', value: fmt((T * A) / (T0ad * A0ad), 4), color: '#7cf0a8' });
      }
      if (e.thermL || (e.thermR && !e.pistonOn)) {
        const conv = argon() ? AR.t : 1;
        out.push({ label: 'Heat in · out', value: `${J0 === J0 ? fmt(J0 / conv, 3) : '—'} · ${J1 === J1 ? fmt(-J1 / conv, 3) : '—'}`, unit: argon() ? 'ε/ps' : 'ε/τ' });
      }
      if (e.brownian >= 0) out.push({ label: 'Diffusion D (MSD)', value: Dfit === Dfit ? (argon() ? fmt((Dfit * AR.L * AR.L) / AR.t, 3) : fmt(Dfit, 3)) : '…', unit: argon() ? 'nm²/ps' : 'σ²/τ' });
      if (isolated() && e.partDrag === null && e.pistonDrag === null) {
        const E = e.totalEnergy();
        const d = Math.abs(eRef) > 1e-12 ? (E - eRef) / Math.abs(eRef) : 0;
        out.push({ label: 'Energy drift ΔE/E', value: `${d >= 0 ? '+' : '−'}${Math.abs(d).toExponential(1)}`, unit: `in ${fmt(e.t - eRefT, 3)}τ`, color: Math.abs(d) < 1e-6 ? '#7cf0a8' : '#ffcf7a' });
      } else if (e.thermostat !== 'off') {
        const [tt, tu2] = fmtT(e.Ttarget);
        out.push({ label: 'Thermostat target', value: tt, unit: tu2 });
      }
      return out;
    },

    clock() {
      const t = engine.t;
      if (argon()) {
        const ps = t * AR.t;
        return ps > 2000 ? `t = ${(ps / 1000).toFixed(2)} ns` : `t = ${ps.toFixed(0)} ps`;
      }
      return `t = ${t.toFixed(1)} τ`;
    },

    onKey(ev) {
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return false;
      const tgt = ev.target as HTMLElement | null;
      if (tgt && (tgt.tagName === 'INPUT' || tgt.tagName === 'SELECT' || tgt.tagName === 'TEXTAREA')) return false;
      if (ev.key === 'e' || ev.key === 'E') {
        lab.onParam?.('equal', true);
        return true;
      }
      if (ev.key === 'm' || ev.key === 'M') {
        lab.onParam?.('maxwell', true);
        return true;
      }
      return false;
    },
  };
  return lab;
}
