/**
 * LEX NATURAE — Quantum Mechanics laboratory.
 *
 * 2D time-dependent Schrödinger equation (ħ = m = 1) by the split-operator Fourier method,
 * run in a Web Worker; WebGL2 domain-colouring renderer with bloom; detector-screen dot build-up.
 */
import { Camera2D } from '../../core/camera';
import { icons } from '../../core/icons';
import { fmt, colormap, smoothstep } from '../../core/math';
import type { Lab, LabHost, Plot, Readout, ParamValue } from '../../core/types';
import { QRenderer } from './render';
import { PRESETS, buildPreset, buildW, addSlitWall, tunnelBarrier, capWidth, type Setup, type PresetParams } from './presets';
import { barrierT, barrierTPacket, gx, gy, ix, iy, emptyObs, type Obs } from './engine';
import type { InMsg, OutMsg, ImagInfo } from './sim.worker';

const MAXD = 60000;
const NB = 120;
const PLATE_W = 72, PLATE_H = 720;
const KM = 128;
const MONO = '"JetBrains Mono", ui-monospace, monospace';

const svg = {
  launch: '<circle cx="7" cy="17" r="3.2"/><path d="M9.5 14.5L19 5"/><path d="M13.5 5H19v5.5"/>',
  well: '<path d="M3 6c3 0 3 12 9 12s6-12 9-12"/><path d="M8 13h8" stroke-dasharray="1.5 2"/>',
  measure: '<circle cx="12" cy="12" r="2.2"/><circle cx="12" cy="12" r="6.5" stroke-dasharray="2 2.4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>',
};

export default function createLab(): Lab {
  let host: LabHost;
  let glCanvas: HTMLCanvasElement;
  let ovCanvas: HTMLCanvasElement;
  let octx: CanvasRenderingContext2D;
  let renderer: QRenderer | null = null;
  let glError = '';
  let cssW = 1, cssH = 1, dpr = 1;
  const cam = new Camera2D({ flipY: true });
  let detachCam: () => void = () => {};
  let accent = '#e879f9';

  // worker & sim mirror
  let worker: Worker | null = null;
  let workerError = '';
  let epoch = 0;
  let inflight = false;
  let pending = 0;
  let needFrame = true;
  let imagActive = false;
  let imagInfo: ImagInfo | null = null;
  let imagResult: { which: 0 | 1; E: number } | null = null;
  let recycle: ArrayBuffer[] = [];

  let presetId = PRESETS[0].id;
  let setup: Setup | null = null;
  let V: Float64Array = new Float64Array(0);
  let W: Float64Array = new Float64Array(0);
  let initRe: Float64Array = new Float64Array(0);
  let initIm: Float64Array = new Float64Array(0);
  let lastLaunch: { x0: number; y0: number; sx: number; sy: number; kx: number; ky: number } | null = null;
  let potDirty = { full: false, i0: 1e9, j0: 1e9, i1: -1, j1: -1 };
  let potTexDirty = true;
  let potRG = new Float32Array(0);
  let psiRG = new Float32Array(0);
  let frRe: Float32Array | null = null;
  let frIm: Float32Array | null = null;
  let frNew = false;
  let kimg: Float32Array | null = null;
  let obs: Obs = emptyObs();
  let simT = 0;
  let simSteps = 0;
  let stepRate = 0;
  let peakDisp = 0;
  let resetPeak = true;
  let needERef = true;
  let Eref = 0;
  let lastPlot = 0;
  let resetWall = 0;

  // detector
  const dotY = new Float32Array(MAXD);
  const dotJ = new Float32Array(MAXD);
  const dotT = new Float64Array(MAXD);
  let nDots = 0;
  let plateDrawn = 0;
  const hist = new Float64Array(NB);
  let runFlux = new Float64Array(0);
  let lastRunFlux: Float64Array | null = null;
  let runCount = 0;
  let replayLock = false;
  let burstQueue = 0;
  let lastHist = 0;
  let plate: HTMLCanvasElement | null = null;
  let pctx: CanvasRenderingContext2D | null = null;
  let dotSprite: HTMLCanvasElement | null = null;

  // k-space inset
  let kCanvas: HTMLCanvasElement | null = null;
  let kctx: CanvasRenderingContext2D | null = null;
  let kData: ImageData | null = null;
  const inferno = colormap('inferno');

  // plots
  let plots: Plot[] = [];
  let pUnc: Plot | null = null;
  let p2: Plot | null = null;
  let p3: Plot | null = null;
  let p3Kind: 'hist' | 'xsec' | 'none' = 'none';
  let p2Kind: 'xsecScreen' | 'xsec' | 'line' | 'energy' = 'line';
  let xsX = new Float32Array(0), xsY = new Float32Array(0), xsV = new Float32Array(0);
  let imagPlotN = 0;

  // interaction
  let hover: { sx: number; sy: number; wx: number; wy: number } | null = null;
  type Drag =
    | { kind: 'launch'; x0: number; y0: number; x1: number; y1: number; add: boolean }
    | { kind: 'paint'; lx: number; ly: number }
    | { kind: 'slit'; x: number; y: number }
    | { kind: 'probe' };
  let drag: Drag | null = null;
  let pins: { x: number; y: number }[] = [];
  let flashes: { x: number; y: number; t0: number; found: boolean }[] = [];
  let wallFlash = 0;

  const P = () => host.params;
  const num = (k: string) => Number(P()[k]);
  const now = () => performance.now() / 1000;

  // ───────────────────────────── worker plumbing ─────────────────────────────

  function post(m: InMsg, tr: Transferable[] = []) {
    if (!worker) return;
    try {
      worker.postMessage(m, tr);
    } catch (e) {
      workerError = String(e);
    }
  }

  function presetParams(): PresetParams {
    return {
      quality: Number(P().quality) || 256,
      sigma: num('sigma'),
      k0: num('k0'),
      V0: num('V0'),
      omega: num('omega'),
      slits: Number(P().slits) || 2,
      slitWidth: num('slitWidth'),
      slitSep: num('slitSep'),
      absorb: !!P().absorb,
    };
  }

  function currentW(s: Setup) {
    if (s.oddSym) return new Float64Array(s.g.nx * s.g.ny);
    return buildW(s.g, !!P().absorb, s.detectorX);
  }

  function colOf(s: Setup, x: number) {
    return Math.max(1, Math.min(s.g.nx - 2, Math.round(ix(s.g, x))));
  }

  /** (re)build the preset with the current params and ship everything to the worker */
  function rebuild() {
    const s = buildPreset(presetId, presetParams());
    setup = s;
    const g = s.g;
    const n = g.nx * g.ny;
    V = s.V;
    W = currentW(s);
    initRe = Float64Array.from(s.re);
    initIm = Float64Array.from(s.im);
    lastLaunch = null;
    potRG = new Float32Array(2 * n);
    psiRG = new Float32Array(2 * n);
    frRe = frIm = null;
    kimg = null;
    recycle = [];
    runFlux = new Float64Array(g.ny);
    lastRunFlux = null;
    runCount = 0;
    replayLock = false;
    burstQueue = 0;
    clearDots();
    imagActive = false;
    imagInfo = null;
    imagResult = null;
    pins = [];
    flashes = [];
    drag = null;
    epoch++;
    inflight = false;
    pending = 0;
    simT = 0;
    simSteps = 0;
    obs = emptyObs();
    resetPeak = true;
    needERef = true;
    needFrame = true;
    resetWall = now();
    potTexDirty = true;
    potDirty = { full: false, i0: 1e9, j0: 1e9, i1: -1, j1: -1 };
    const kK = Math.min(14, Math.PI / g.dx);
    post({
      type: 'init', epoch, nx: g.nx, ny: g.ny, dx: g.dx, dt: s.dt,
      re: s.re, im: s.im, V: Float64Array.from(V), W: Float64Array.from(W),
      splitCol: colOf(s, s.splitX), fluxCol: s.detectorX !== null ? colOf(s, s.detectorX) : -1,
      oddSym: s.oddSym, kM: KM, kK,
    });
    xsX = new Float32Array(g.nx);
    xsY = new Float32Array(g.nx);
    xsV = new Float32Array(g.nx);
    for (let i = 0; i < g.nx; i++) xsX[i] = gx(g, i);
    makePlots(s);
    fitCamera();
    host.setStatus(null);
    if (s.autoImag !== undefined) startImag(s.autoImag);
  }

  function sendPotentialFull() {
    post({ type: 'potential', V: Float64Array.from(V), W: Float64Array.from(W) });
    potTexDirty = true;
    potDirty.full = false;
    potDirty.i1 = -1;
  }

  function flushPotential() {
    if (!setup) return;
    if (potDirty.full) {
      sendPotentialFull();
      return;
    }
    if (potDirty.i1 < 0) return;
    const g = setup.g;
    const i0 = Math.max(0, potDirty.i0), j0 = Math.max(0, potDirty.j0);
    const i1 = Math.min(g.nx, potDirty.i1), j1 = Math.min(g.ny, potDirty.j1);
    potDirty.i1 = -1;
    potDirty.i0 = potDirty.j0 = 1e9;
    potDirty.j1 = -1;
    if (i1 <= i0 || j1 <= j0) return;
    const w = i1 - i0, h = j1 - j0;
    const sub = new Float64Array(w * h);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) sub[j * w + i] = V[(j0 + j) * g.nx + i0 + i];
    post({ type: 'potRect', i0, j0, w, h, V: sub }, [sub.buffer]);
    potTexDirty = true;
  }

  function pump() {
    if (!worker || inflight) return;
    flushPotential();
    const n = Math.floor(pending);
    if (n >= 1 || needFrame || imagActive) {
      inflight = true;
      needFrame = false;
      const rc = recycle;
      recycle = [];
      post({ type: 'step', n: imagActive ? 0 : n, maxMs: 15, recycle: rc }, rc);
    }
  }

  function replay() {
    if (lastLaunch) post({ type: 'gaussian', ...lastLaunch, add: false });
    else post({ type: 'psi', re: Float64Array.from(initRe), im: Float64Array.from(initIm), resetClock: true });
    resetPeak = true;
    needERef = true;
    needFrame = true;
    resetWall = now();
    replayLock = true;
  }

  function startImag(which: 0 | 1) {
    imagActive = true;
    imagResult = null;
    imagPlotN = 0;
    if (p2Kind === 'energy') p2?.clear();
    post({ type: 'imag', which });
    host?.setStatus(which === 0 ? 'Imaginary-time relaxation → ground state…' : 'Imaginary-time relaxation with Gram–Schmidt → first excited state…');
  }

  function onWorker(e: MessageEvent<OutMsg>) {
    const m = e.data;
    try {
      if (m.type === 'error') {
        workerError = m.message;
        console.error('[quantum worker]', m.message);
        inflight = false;
        return;
      }
      if (m.type === 'measured') {
        if (m.epoch !== epoch) return;
        flashes.push({ x: m.x, y: m.y, t0: now(), found: m.found });
        if (m.found) { wallFlash = now(); resetPeak = true; needERef = true; }
        else host.toast('Measurement found nothing — the particle had already been absorbed at the boundary.');
        needFrame = true;
        return;
      }
      if (m.type === 'imagDone') {
        if (m.epoch !== epoch) return;
        imagActive = false;
        imagResult = { which: m.which, E: m.E };
        imagInfo = null;
        needERef = true;
        resetPeak = true;
        host.setStatus(null);
        host.toast(`${m.which === 0 ? 'Ground state' : 'First excited state'} found: E${m.which === 0 ? '₀' : '₁'} = ${m.E.toFixed(6)}  (${m.iters} imaginary-time steps)`);
        return;
      }
      // frame
      if (m.reply) inflight = false;
      if (m.epoch !== epoch || !setup) return;
      if (m.reply) {
        pending = Math.max(0, pending - m.done);
        if (m.ms > 0 && m.done > 0) stepRate = 0.8 * stepRate + 0.2 * (m.done / (m.ms / 1000));
      }
      if (frRe) recycle.push(frRe.buffer as ArrayBuffer);
      if (frIm) recycle.push(frIm.buffer as ArrayBuffer);
      if (kimg && m.kimg) recycle.push(kimg.buffer as ArrayBuffer);
      frRe = m.re;
      frIm = m.im;
      kimg = m.kimg;
      frNew = true;
      obs = m.obs;
      simT = m.t;
      simSteps = m.steps;
      imagInfo = m.imag;
      if (needERef && !m.imag) { Eref = obs.E; needERef = false; }
      if (m.flux) handleFlux(m.flux);
      checkRunEnd();
      const tn = now();
      if (tn - lastPlot > 0.066) {
        lastPlot = tn;
        pushPlots();
      }
    } catch (err) {
      console.error(err);
    }
  }

  // ───────────────────────────── detector ─────────────────────────────

  function clearDots() {
    nDots = 0;
    plateDrawn = 0;
    hist.fill(0);
    if (pctx) {
      pctx.globalCompositeOperation = 'source-over';
      pctx.fillStyle = '#000';
      pctx.fillRect(0, 0, PLATE_W, PLATE_H);
    }
    if (p3Kind === 'hist') p3?.clear();
  }

  function plateRange(): [number, number] {
    if (!setup) return [-1, 1];
    const g = setup.g;
    const cw = capWidth(g);
    return [-g.ly / 2 + cw * 0.5, g.ly / 2 - cw * 0.5];
  }

  function gauss() {
    let u = 0;
    while (u === 0) u = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
  }
  function poisson(lam: number) {
    if (!(lam > 0)) return 0;
    if (lam > 40) return Math.max(0, Math.round(lam + Math.sqrt(lam) * gauss()));
    const L = Math.exp(-lam);
    let k = 0, p = 1;
    do { k++; p *= Math.random(); } while (p > L);
    return k - 1;
  }

  function addDot(y: number) {
    if (nDots >= MAXD) return;
    dotY[nDots] = y;
    dotJ[nDots] = Math.random();
    dotT[nDots] = now();
    nDots++;
    const [y0, y1] = plateRange();
    const b = Math.floor(((y - y0) / (y1 - y0)) * NB);
    if (b >= 0 && b < NB) hist[b]++;
  }

  function sampleRows(dist: ArrayLike<number>, count: number) {
    if (!setup) return;
    const g = setup.g;
    let tot = 0;
    for (let j = 0; j < dist.length; j++) tot += dist[j];
    if (!(tot > 0)) return;
    for (let c = 0; c < count; c++) {
      let u = Math.random() * tot;
      let j = 0;
      for (; j < dist.length - 1; j++) { u -= dist[j]; if (u <= 0) break; }
      addDot(gy(g, j) + (Math.random() - 0.5) * g.dx);
    }
  }

  function handleFlux(flux: Float32Array) {
    if (!setup || setup.detectorX === null) return;
    let tot = 0;
    for (let j = 0; j < flux.length && j < runFlux.length; j++) { runFlux[j] += flux[j]; tot += flux[j]; }
    const k = poisson(num('dotsPerRun') * tot);
    if (k > 0) sampleRows(flux, Math.min(k, 2000));
  }

  function checkRunEnd() {
    if (!setup || setup.detectorX === null || !setup.runTime) return;
    if (replayLock) {
      if (simT < 0.5 * setup.runTime) replayLock = false;
      return;
    }
    const rt = setup.runTime;
    if (simT > rt && (obs.norm < 0.03 || simT > 1.7 * rt)) {
      let tot = 0;
      for (let j = 0; j < runFlux.length; j++) tot += runFlux[j];
      if (tot > 1e-4) lastRunFlux = Float64Array.from(runFlux);
      runFlux.fill(0);
      runCount++;
      if (P().autoRepeat) replay();
      else replayLock = true;
    }
  }

  // ───────────────────────────── plots ─────────────────────────────

  function makePlots(s: Setup) {
    for (const p of plots) p.remove();
    plots = [];
    p2 = p3 = null;
    const k = s.kind;
    pUnc = host.createPlot({
      title: 'Uncertainty Δx·Δpₓ vs ħ/2', type: 'line', maxPoints: 500, xLabel: 't', yLabel: 'ħ',
      series: [{ name: 'Δx·Δpₓ', color: accent }, { name: 'ħ/2', color: '#94a3b8', dashed: true }],
    });
    plots.push(pUnc);
    const line = (title: string, series: { name: string; color: string; dashed?: boolean }[], yLabel = '', extra: Partial<{ yMin: number; yMax: number }> = {}) =>
      host.createPlot({ title, type: 'line', maxPoints: 600, xLabel: 't', yLabel, series, ...extra });
    p2Kind = 'line';
    switch (k) {
      case 'slit':
        p2 = host.createPlot({ title: '|ψ|² along the detector line', type: 'xy', xLabel: 'y', series: [{ name: '|ψ(x_s, y)|²', color: '#7dd3fc' }] });
        p2Kind = 'xsecScreen';
        break;
      case 'tunnel':
        p2 = line('Transmission & reflection vs t', [
          { name: 'P_T', color: '#4ade80' }, { name: 'P_R', color: '#f87171' }, { name: '⟨T⟩ packet', color: '#4ade80', dashed: true }, { name: 'T(E₀)', color: '#cbd5e1', dashed: true },
        ], 'P', { yMin: 0, yMax: 1 });
        break;
      case 'coherent':
        p2 = line('⟨x⟩ vs classical x(t)', [{ name: '⟨x⟩', color: accent }, { name: 'x_cl', color: '#e2e8f0', dashed: true }, { name: 'Δx', color: '#38bdf8' }, { name: '1/√(2ω)', color: '#38bdf8', dashed: true }]);
        break;
      case 'squeezed':
        p2 = line('Breathing width Δx(t)', [{ name: 'Δx', color: accent }, { name: 'theory', color: '#e2e8f0', dashed: true }, { name: 'Δy', color: '#38bdf8' }]);
        break;
      case 'free':
        p2 = line('Spreading σ(t)', [{ name: 'σₓ', color: accent }, { name: 'σ₀√(1+(t/2σ₀²)²)', color: '#e2e8f0', dashed: true }, { name: 'σ_y', color: '#38bdf8' }]);
        break;
      case 'box':
        p2 = line('Autocorrelation |⟨ψ(0)|ψ(t)⟩|²', [{ name: '|A(t)|²', color: accent }, { name: 't/T_rev (mod 1)', color: '#64748b', dashed: true }], '', { yMin: 0, yMax: 1 });
        break;
      case 'scatter':
        p2 = host.createPlot({ title: '|ψ|² cross-section through ⟨y⟩', type: 'xy', xLabel: 'x', series: [{ name: '|ψ|²', color: accent }, { name: 'V (scaled)', color: '#f59e0b', dashed: true }] });
        p2Kind = 'xsec';
        break;
      case 'ground':
        p2 = host.createPlot({ title: 'Energy during imaginary-time relaxation', type: 'line', maxPoints: 800, xLabel: 'frame', yLabel: 'E', series: [{ name: '⟨H⟩', color: accent }] });
        p2Kind = 'energy';
        break;
      case 'dwell':
        p2 = line('Probability in the left well', [{ name: 'P_left', color: accent }, { name: '½ + I cos(ΔE t)', color: '#e2e8f0', dashed: true }], 'P', { yMin: 0, yMax: 1 });
        break;
    }
    if (p2) plots.push(p2);
    if (k === 'slit') {
      p3 = host.createPlot({ title: 'Detector screen: dots vs |ψ|² flux prediction', type: 'histogram', xLabel: 'y', height: 130 });
      p3Kind = 'hist';
    } else if (k !== 'scatter') {
      p3 = host.createPlot({ title: '|ψ|² cross-section through the packet', type: 'xy', xLabel: 'x', series: [{ name: '|ψ|²', color: accent }, { name: 'V (scaled)', color: '#f59e0b', dashed: true }] });
      p3Kind = 'xsec';
    } else p3Kind = 'none';
    if (p3) plots.push(p3);
  }

  function crossSection(target: Plot) {
    if (!frRe || !frIm || !setup) return;
    const g = setup.g;
    const j = Math.max(0, Math.min(g.ny - 1, Math.round(iy(g, obs.y))));
    let mx = 0, vmx = 0;
    let i0 = 0, i1 = g.nx;
    if (setup.oddSym) i0 = g.nx / 2;
    if (setup.kind === 'slit') i1 = Math.min(g.nx, Math.round(ix(g, setup.rect[2])));
    for (let i = 0; i < g.nx; i++) {
      const k = j * g.nx + i;
      const p = frRe[k] * frRe[k] + frIm[k] * frIm[k];
      xsY[i] = p;
      if (i >= i0 && i < i1) {
        if (p > mx) mx = p;
        const v = Math.abs(V[k]);
        if (v > vmx && v < 1e3) vmx = v;
      }
    }
    const sc = vmx > 0 ? (mx > 0 ? mx : 1) / vmx : 0;
    for (let i = 0; i < g.nx; i++) xsV[i] = Math.max(-2 * mx, Math.min(2 * mx, V[j * g.nx + i] * sc));
    target.setSeries(0, xsX.subarray(i0, i1), xsY.subarray(i0, i1));
    target.setSeries(1, xsX.subarray(i0, i1), xsV.subarray(i0, i1));
  }

  function autocorr() {
    if (!frRe || !frIm || !setup) return 0;
    let cr = 0, ci = 0;
    const n = Math.min(initRe.length, frRe.length);
    for (let k = 0; k < n; k++) {
      cr += initRe[k] * frRe[k] + initIm[k] * frIm[k];
      ci += initRe[k] * frIm[k] - initIm[k] * frRe[k];
    }
    const da = setup.g.dx * setup.g.dx;
    return (cr * cr + ci * ci) * da * da;
  }

  function pushPlots() {
    if (!pUnc || !setup) return;
    const t = simT;
    if (!imagActive) pUnc.push(t, [obs.sx * obs.spx, 0.5]);
    switch (setup.kind) {
      case 'slit': {
        if (p2 && frRe && frIm && setup.detectorX !== null) {
          const g = setup.g;
          const c = colOf(setup, setup.detectorX) - 2;
          const ys = new Float32Array(g.ny), ps = new Float32Array(g.ny);
          for (let j = 0; j < g.ny; j++) {
            const k = j * g.nx + c;
            ys[j] = gy(g, j);
            ps[j] = frRe[k] * frRe[k] + frIm[k] * frIm[k];
          }
          p2.setSeries(0, ys, ps);
        }
        break;
      }
      case 'tunnel': {
        const b = setup.barrier!;
        p2?.push(t, [obs.probR + obs.absorbedR, obs.probL + obs.absorbedL, b.Tpk, b.T0]);
        break;
      }
      case 'coherent': {
        const h = setup.ho!;
        const xc = h.x0 * Math.cos(h.omega * t) + (h.px / h.omega) * Math.sin(h.omega * t);
        p2?.push(t, [obs.x, xc, obs.sx, h.sx0]);
        break;
      }
      case 'squeezed': {
        const h = setup.ho!;
        const c = Math.cos(h.omega * t), s = Math.sin(h.omega * t);
        const th = Math.sqrt(h.sx0 * h.sx0 * c * c + (s * s) / (4 * h.sx0 * h.sx0 * h.omega * h.omega));
        p2?.push(t, [obs.sx, th, obs.sy]);
        break;
      }
      case 'free': {
        const s0 = setup.free!.s0;
        p2?.push(t, [obs.sx, s0 * Math.sqrt(1 + (t / (2 * s0 * s0)) ** 2), obs.sy]);
        break;
      }
      case 'box':
        if (!imagActive) p2?.push(t, [autocorr(), (t / setup.box!.Trev) % 1]);
        break;
      case 'ground':
        if (imagActive && imagInfo) p2?.push(imagPlotN++, [obs.E]);
        break;
      case 'dwell': {
        const d = setup.dwell!;
        p2?.push(t, [obs.probL, 0.5 + d.I * Math.cos(d.dE * t)]);
        break;
      }
      case 'scatter':
        if (p2) crossSection(p2);
        break;
    }
    if (p3Kind === 'xsec' && p3) crossSection(p3);
    const tn = now();
    if (p3Kind === 'hist' && p3 && tn - lastHist > 0.25) {
      lastHist = tn;
      const [y0, y1] = plateRange();
      const ref = lastRunFlux ?? runFlux;
      let tot = 0;
      for (let j = 0; j < ref.length; j++) tot += ref[j];
      const g = setup.g;
      const bw = (y1 - y0) / NB;
      const count = nDots;
      p3.setTitle(`Detector screen: ${count} dots vs |ψ|² flux prediction`);
      p3.setHistogram(hist, y0, y1, tot > 0 ? (y: number) => {
        const f = iy(g, y);
        const j = Math.floor(f);
        if (j < 0 || j >= g.ny - 1) return 0;
        const u = f - j;
        const pdf = ((1 - u) * ref[j] + u * ref[j + 1]) / (tot * g.dx);
        return count * bw * pdf;
      } : undefined);
    }
  }

  // ───────────────────────────── camera ─────────────────────────────

  function fitCamera() {
    if (!setup) return;
    const r = setup.rect;
    const w = r[2] - r[0], h = r[3] - r[1];
    const L = 84, R = setup.detectorX !== null ? 96 : 28, T = 84, B = 92;
    const aw = Math.max(60, cssW - L - R), ah = Math.max(60, cssH - T - B);
    const z = Math.max(1e-3, Math.min(aw / w, ah / h));
    cam.zoom = z;
    const wcx = (r[0] + r[2]) / 2, wcy = (r[1] + r[3]) / 2;
    cam.cx = wcx - (L + aw / 2 - cssW / 2) / z;
    cam.cy = wcy + (T + ah / 2 - cssH / 2) / z;
  }

  // ───────────────────────────── editing ─────────────────────────────

  function markDirty(i0: number, j0: number, i1: number, j1: number) {
    potDirty.i0 = Math.min(potDirty.i0, i0);
    potDirty.j0 = Math.min(potDirty.j0, j0);
    potDirty.i1 = Math.max(potDirty.i1, i1);
    potDirty.j1 = Math.max(potDirty.j1, j1);
    potTexDirty = true;
  }

  function stampOne(s: Setup, wx: number, wy: number, mode: string) {
    const g = s.g;
    const R = num('brush');
    const V0 = num('V0');
    const i0 = Math.max(0, Math.floor(ix(g, wx - R))), i1 = Math.min(g.nx - 1, Math.ceil(ix(g, wx + R)));
    const j0 = Math.max(0, Math.floor(iy(g, wy - R))), j1 = Math.min(g.ny - 1, Math.ceil(iy(g, wy + R)));
    if (i1 < i0 || j1 < j0) return;
    for (let j = j0; j <= j1; j++) {
      const dy = gy(g, j) - wy;
      for (let i = i0; i <= i1; i++) {
        const d = Math.hypot(gx(g, i) - wx, dy);
        if (d > R) continue;
        const f = smoothstep(R, 0.5 * R, d);
        const k = j * g.nx + i;
        if (mode === 'barrier') V[k] = Math.max(V[k], V0 * f);
        else if (mode === 'well') V[k] = Math.min(V[k], -V0 * f);
        else V[k] *= 1 - f;
      }
    }
    markDirty(i0, j0, i1 + 1, j1 + 1);
  }

  function stamp(wx: number, wy: number, mode: string) {
    if (!setup) return;
    stampOne(setup, wx, wy, mode);
    if (setup.oddSym) {
      // keep V even about the box walls so the odd extension stays exact
      stampOne(setup, -wx, wy, mode);
      stampOne(setup, wx, -wy, mode);
      stampOne(setup, -wx, -wy, mode);
    }
  }

  function paintSegment(x0: number, y0: number, x1: number, y1: number, mode: string) {
    const R = num('brush');
    const d = Math.hypot(x1 - x0, y1 - y0);
    const n = Math.max(1, Math.ceil(d / (R * 0.3)));
    for (let s = 1; s <= n; s++) stamp(x0 + ((x1 - x0) * s) / n, y0 + ((y1 - y0) * s) / n, mode);
  }

  function launchK(d: { x0: number; y0: number; x1: number; y1: number }): [number, number] {
    const dx = d.x1 - d.x0, dy = d.y1 - d.y0;
    const len = Math.hypot(dx, dy);
    const kmax = 0.75 * (Math.PI / (setup?.g.dx ?? 0.1));
    if (len * cam.zoom < 6) return [Math.min(num('k0'), kmax), 0];
    const k = Math.min(1.5 * len, kmax);
    return [(dx / len) * k, (dy / len) * k];
  }

  // ───────────────────────────── pointer ─────────────────────────────

  const toWorld = (e: PointerEvent) => cam.toWorld(e.offsetX, e.offsetY);

  const onDown = (e: PointerEvent) => {
    if (e.button !== 0 || !setup) return;
    const [wx, wy] = toWorld(e);
    try { glCanvas.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    switch (host.tool) {
      case 'launch':
        drag = { kind: 'launch', x0: wx, y0: wy, x1: wx, y1: wy, add: e.shiftKey };
        break;
      case 'barrier':
      case 'well':
      case 'erase':
        stamp(wx, wy, host.tool);
        drag = { kind: 'paint', lx: wx, ly: wy };
        break;
      case 'measure':
        doMeasure();
        break;
      case 'slit':
        drag = { kind: 'slit', x: wx, y: wy };
        break;
      case 'probe':
        if (e.shiftKey) pins = [];
        else {
          pins.push({ x: wx, y: wy });
          if (pins.length > 4) pins.shift();
        }
        drag = { kind: 'probe' };
        break;
    }
  };

  const onMove = (e: PointerEvent) => {
    if (!setup) return;
    const [wx, wy] = toWorld(e);
    hover = { sx: e.offsetX, sy: e.offsetY, wx, wy };
    if (!drag) return;
    if (drag.kind === 'launch') { drag.x1 = wx; drag.y1 = wy; }
    else if (drag.kind === 'paint') {
      paintSegment(drag.lx, drag.ly, wx, wy, host.tool);
      drag.lx = wx; drag.ly = wy;
    } else if (drag.kind === 'slit') { drag.x = wx; drag.y = wy; }
  };

  const onUp = (e: PointerEvent) => {
    if (e.button !== 0 || !drag || !setup) { if (e.button === 0) drag = null; return; }
    const d = drag;
    drag = null;
    if (d.kind === 'launch') {
      const [kx, ky] = launchK(d);
      const s = num('sigma');
      const L = { x0: d.x0, y0: d.y0, sx: s, sy: s, kx, ky };
      post({ type: 'gaussian', ...L, add: d.add });
      if (!d.add) {
        lastLaunch = L;
        replayLock = true;
        runFlux.fill(0);
      }
      imagActive = false;
      host.setStatus(null);
      resetPeak = true;
      needERef = true;
      needFrame = true;
      resetWall = now();
    } else if (d.kind === 'slit') {
      const th = 0.4;
      addSlitWall(setup.g, V, d.x - th / 2, d.y, Number(P().slits) || 2, num('slitWidth'), num('slitSep'), 100, th);
      potDirty.full = true;
      potTexDirty = true;
    }
  };

  const onLeave = () => { hover = null; };

  function doMeasure() {
    if (!setup) return;
    post({ type: 'measure', sigma: Math.max(2 * setup.g.dx, 0.2) });
    imagActive = false;
    host.setStatus(null);
    needFrame = true;
  }

  // ───────────────────────────── drawing helpers ─────────────────────────────

  function packPsi(s: Setup) {
    if (!frRe || !frIm || !renderer) return;
    const n = frRe.length;
    if (n !== s.g.nx * s.g.ny) return;
    if (psiRG.length !== 2 * n) psiRG = new Float32Array(2 * n);
    let mx = 0;
    for (let k = 0; k < n; k++) { const p = frRe[k] * frRe[k] + frIm[k] * frIm[k]; if (p > mx) mx = p; }
    if (resetPeak || !(peakDisp > 0)) { peakDisp = mx; resetPeak = false; }
    else if (mx > peakDisp) peakDisp = mx;
    else peakDisp = Math.max(mx, peakDisp * 0.992);
    const sc = peakDisp > 0 ? 1 / Math.sqrt(peakDisp) : 1;
    for (let k = 0; k < n; k++) { psiRG[2 * k] = frRe[k] * sc; psiRG[2 * k + 1] = frIm[k] * sc; }
    renderer.uploadPsi(psiRG, s.g.nx, s.g.ny);
  }

  function packPot(s: Setup) {
    if (!renderer) return;
    const n = V.length;
    if (potRG.length !== 2 * n) potRG = new Float32Array(2 * n);
    const vs = 1 / Math.max(1e-6, s.vScale);
    for (let k = 0; k < n; k++) { potRG[2 * k] = Math.max(-60, Math.min(60, V[k] * vs)); potRG[2 * k + 1] = W[k] / 20; }
    renderer.uploadPot(potRG, s.g.nx, s.g.ny);
    potTexDirty = false;
  }

  function ensurePlate() {
    if (plate) return;
    plate = document.createElement('canvas');
    plate.width = PLATE_W;
    plate.height = PLATE_H;
    pctx = plate.getContext('2d');
    if (pctx) { pctx.fillStyle = '#000'; pctx.fillRect(0, 0, PLATE_W, PLATE_H); }
    dotSprite = document.createElement('canvas');
    dotSprite.width = dotSprite.height = 7;
    const c = dotSprite.getContext('2d');
    if (c) {
      const gr = c.createRadialGradient(3.5, 3.5, 0, 3.5, 3.5, 3.5);
      gr.addColorStop(0, 'rgba(225,245,255,0.95)');
      gr.addColorStop(0.35, 'rgba(160,220,255,0.55)');
      gr.addColorStop(1, 'rgba(120,180,255,0)');
      c.fillStyle = gr;
      c.fillRect(0, 0, 7, 7);
    }
  }

  function drawPlateDots() {
    if (!pctx || !dotSprite) return;
    const [y0, y1] = plateRange();
    pctx.globalCompositeOperation = 'lighter';
    pctx.globalAlpha = 0.75;
    for (let d = plateDrawn; d < nDots; d++) {
      const u = 4 + dotJ[d] * (PLATE_W - 8);
      const v = ((y1 - dotY[d]) / (y1 - y0)) * PLATE_H;
      pctx.drawImage(dotSprite, u - 3.5, v - 3.5);
    }
    pctx.globalAlpha = 1;
    plateDrawn = nDots;
  }

  const S = (wx: number, wy: number) => cam.toScreen(wx, wy);

  function label(text: string, x: number, y: number, color = 'rgba(200,210,230,0.85)', align: CanvasTextAlign = 'left', size = 11) {
    octx.font = `${size}px ${MONO}`;
    octx.textAlign = align;
    octx.textBaseline = 'middle';
    octx.fillStyle = 'rgba(5,7,11,0.65)';
    const w = octx.measureText(text).width;
    const x0 = align === 'center' ? x - w / 2 : align === 'right' ? x - w : x;
    octx.fillRect(x0 - 4, y - 8, w + 8, 16);
    octx.fillStyle = color;
    octx.fillText(text, x, y);
  }

  function arrow(x0: number, y0: number, x1: number, y1: number, color: string, width = 2) {
    const a = Math.atan2(y1 - y0, x1 - x0);
    const L = Math.hypot(x1 - x0, y1 - y0);
    octx.strokeStyle = color;
    octx.fillStyle = color;
    octx.lineWidth = width;
    octx.beginPath();
    octx.moveTo(x0, y0);
    octx.lineTo(x1 - Math.cos(a) * Math.min(10, L * 0.4), y1 - Math.sin(a) * Math.min(10, L * 0.4));
    octx.stroke();
    octx.beginPath();
    octx.moveTo(x1, y1);
    octx.lineTo(x1 - 12 * Math.cos(a - 0.38), y1 - 12 * Math.sin(a - 0.38));
    octx.lineTo(x1 - 12 * Math.cos(a + 0.38), y1 - 12 * Math.sin(a + 0.38));
    octx.closePath();
    octx.fill();
  }

  function sampleAt(wx: number, wy: number) {
    if (!frRe || !frIm || !setup) return null;
    const g = setup.g;
    const i = Math.round(ix(g, wx)), j = Math.round(iy(g, wy));
    if (i < 0 || j < 0 || i >= g.nx || j >= g.ny) return null;
    const k = j * g.nx + i;
    if (k >= frRe.length) return null;
    return { re: frRe[k], im: frIm[k], p: frRe[k] * frRe[k] + frIm[k] * frIm[k], V: V[k] };
  }

  function probIn(wx: number, wy: number, R: number) {
    if (!frRe || !frIm || !setup) return 0;
    const g = setup.g;
    const i0 = Math.max(0, Math.floor(ix(g, wx - R))), i1 = Math.min(g.nx - 1, Math.ceil(ix(g, wx + R)));
    const j0 = Math.max(0, Math.floor(iy(g, wy - R))), j1 = Math.min(g.ny - 1, Math.ceil(iy(g, wy + R)));
    let s = 0;
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      if (Math.hypot(gx(g, i) - wx, gy(g, j) - wy) > R) continue;
      const k = j * g.nx + i;
      s += frRe[k] * frRe[k] + frIm[k] * frIm[k];
    }
    return s * g.dx * g.dx * (setup.oddSym ? 4 : 1);
  }

  const fmtTick = (v: number, step: number) => (Math.abs(v) < 1e-9 ? '0' : step >= 1 ? v.toFixed(0) : v.toFixed(Math.max(0, -Math.floor(Math.log10(step)))));

  function drawTicks(s: Setup) {
    const r = s.rect;
    const [ax, ay] = S(r[0], r[1]);
    const raw = 70 / cam.zoom;
    const p10 = Math.pow(10, Math.floor(Math.log10(raw)));
    const m = raw / p10;
    const step = (m < 2 ? 2 : m < 5 ? 5 : 10) * p10;
    octx.strokeStyle = 'rgba(150,170,210,0.35)';
    octx.lineWidth = 1;
    octx.font = `10px ${MONO}`;
    octx.fillStyle = 'rgba(160,175,205,0.55)';
    octx.textBaseline = 'top';
    octx.textAlign = 'center';
    octx.beginPath();
    for (let x = Math.ceil(r[0] / step) * step; x <= r[2] + 1e-9; x += step) {
      const [sx] = S(x, 0);
      octx.moveTo(sx, ay);
      octx.lineTo(sx, ay + 5);
      octx.fillText(fmtTick(x, step), sx, ay + 7);
    }
    octx.textAlign = 'right';
    octx.textBaseline = 'middle';
    for (let y = Math.ceil(r[1] / step) * step; y <= r[3] + 1e-9; y += step) {
      const [, sy] = S(0, y);
      octx.moveTo(ax, sy);
      octx.lineTo(ax - 5, sy);
      octx.fillText(fmtTick(y, step), ax - 8, sy);
    }
    octx.stroke();
  }

  function drawAnnotations(s: Setup) {
    octx.save();
    switch (s.kind) {
      case 'slit': {
        const xw = s.wallX ?? -8;
        const n = Number(P().slits) || 2;
        const [sx, sy] = S(xw + 0.2, s.rect[3]);
        label(`${n} slit${n > 1 ? 's' : ''} · a = ${num('slitWidth').toFixed(2)}${n > 1 ? ` · d = ${num('slitSep').toFixed(1)}` : ''}`, sx, sy + 16, 'rgba(255,200,130,0.9)', 'center');
        const lam = (2 * Math.PI) / Math.max(1e-6, num('k0'));
        const [lx, ly] = S(s.rect[0], s.rect[1]);
        label(`λ = 2π/k₀ = ${lam.toFixed(2)}`, lx + 10, ly - 16, 'rgba(190,200,220,0.8)');
        break;
      }
      case 'tunnel': {
        const b = s.barrier!;
        const [sx, sy] = S(b.x0 + b.a / 2, s.rect[3]);
        label(`V₀ = ${b.V0.toFixed(1)} · a = ${b.a.toFixed(2)} · E = k₀²/2 = ${b.E.toFixed(2)}`, sx, sy + 16, 'rgba(255,200,130,0.95)', 'center');
        const [lx, ly] = S(s.rect[0], s.rect[1]);
        const [rx] = S(s.rect[2], 0);
        label(`← reflected ${(obs.probL + obs.absorbedL).toFixed(3)}   |   transmitted ${(obs.probR + obs.absorbedR).toFixed(3)} →`, (lx + rx) / 2, ly + 30, '#e2e8f0', 'center');
        break;
      }
      case 'box': {
        const a = s.box!.a;
        const [x0, y0] = S(0, 0);
        const [x1, y1] = S(a, a);
        octx.strokeStyle = 'rgba(255,190,110,0.9)';
        octx.shadowColor = 'rgba(255,170,80,0.9)';
        octx.shadowBlur = 12;
        octx.lineWidth = 3;
        octx.strokeRect(x0, y1, x1 - x0, y0 - y1);
        octx.shadowBlur = 0;
        const tr = s.box!.Trev;
        label(`a = ${a.toFixed(1)} · T_rev = 4a²/π = ${tr.toFixed(3)} · t/T_rev = ${(simT / tr).toFixed(3)}`, (x0 + x1) / 2, y0 + 30, 'rgba(255,205,140,0.95)', 'center');
        break;
      }
      case 'coherent': {
        const h = s.ho!;
        const w = h.omega;
        octx.setLineDash([3, 5]);
        octx.strokeStyle = 'rgba(230,236,255,0.25)';
        octx.lineWidth = 1;
        octx.beginPath();
        for (let q = 0; q <= 64; q++) {
          const ph = (q / 64) * 2 * Math.PI;
          const [px, py] = S(h.x0 * Math.cos(ph) + (h.px / w) * Math.sin(ph), h.y0 * Math.cos(ph) + (h.py / w) * Math.sin(ph));
          if (q === 0) octx.moveTo(px, py); else octx.lineTo(px, py);
        }
        octx.stroke();
        octx.setLineDash([]);
        const t = simT;
        const [cx, cy] = S(h.x0 * Math.cos(w * t) + (h.px / w) * Math.sin(w * t), h.y0 * Math.cos(w * t) + (h.py / w) * Math.sin(w * t));
        octx.strokeStyle = 'rgba(255,255,255,0.85)';
        octx.lineWidth = 1.5;
        octx.beginPath();
        octx.arc(cx, cy, 2 * h.sx0 * cam.zoom, 0, Math.PI * 2);
        octx.stroke();
        label('classical particle', cx + 2 * h.sx0 * cam.zoom + 6, cy, 'rgba(255,255,255,0.75)', 'left', 10);
        break;
      }
      case 'dwell': {
        const d = s.dwell!;
        const [lx, ly] = S(-d.b, s.rect[3]);
        const [rx] = S(d.b, 0);
        label(`L ${obs.probL.toFixed(3)}`, lx, ly + 18, '#e9d5ff', 'center');
        label(`R ${obs.probR.toFixed(3)}`, rx, ly + 18, '#e9d5ff', 'center');
        const [mx, my] = S(0, s.rect[1]);
        label(`ΔE = E₁ − E₀ = ${d.dE.toFixed(4)} · T = 2π/ΔE = ${d.T.toFixed(2)}`, mx, my - 16, 'rgba(210,200,240,0.9)', 'center');
        break;
      }
      case 'scatter': {
        const [sx, sy] = S(0, 1.5);
        label(`V₀ = ${num('V0').toFixed(0)} · R = 1.5`, sx, sy - 16, 'rgba(255,200,130,0.9)', 'center', 10);
        break;
      }
      default:
        break;
    }
    // launch ghost arrow at the start of a run
    const age = now() - resetWall;
    if (s.launch && age < 2.2 && !lastLaunch) {
      const l = s.launch;
      const kk = Math.hypot(l.kx, l.ky);
      if (kk > 0.05) {
        const a = Math.max(0, 1 - age / 2.2);
        const [x0, y0] = S(l.x0, l.y0);
        const len = Math.min(140, 12 * kk);
        const x1 = x0 + (l.kx / kk) * len, y1 = y0 - (l.ky / kk) * len;
        octx.globalAlpha = a;
        arrow(x0, y0, x1, y1, 'rgba(255,255,255,0.9)', 2);
        label(`k₀ = ${kk.toFixed(1)}`, x1 + 8, y1 - 10, '#fff', 'left', 10);
        octx.globalAlpha = 1;
      }
    }
    octx.restore();
  }

  function drawDetector(s: Setup) {
    if (s.detectorX === null) return;
    ensurePlate();
    drawPlateDots();
    const [y0, y1] = plateRange();
    const xd = s.detectorX;
    const px0 = xd + 0.35, px1 = xd + 2.6;
    const [ax, ay] = S(px0, y1);
    const [bx, by] = S(px1, y0);
    octx.fillStyle = 'rgba(3,5,8,0.92)';
    octx.fillRect(ax, ay, bx - ax, by - ay);
    if (plate) {
      octx.imageSmoothingEnabled = true;
      octx.drawImage(plate, ax, ay, bx - ax, by - ay);
    }
    octx.strokeStyle = 'rgba(140,170,220,0.45)';
    octx.lineWidth = 1;
    octx.strokeRect(ax + 0.5, ay + 0.5, bx - ax - 1, by - ay - 1);
    const [lx] = S(xd, 0);
    octx.strokeStyle = 'rgba(125,211,252,0.35)';
    octx.setLineDash([4, 4]);
    octx.beginPath();
    octx.moveTo(lx, ay);
    octx.lineTo(lx, by);
    octx.stroke();
    octx.setLineDash([]);
    // fresh-dot flashes
    const tn = now();
    octx.globalCompositeOperation = 'lighter';
    let drawn = 0;
    for (let d = nDots - 1; d >= 0 && tn - dotT[d] < 0.6 && drawn < 400; d--, drawn++) {
      const a = 1 - (tn - dotT[d]) / 0.6;
      const u = ax + 4 + dotJ[d] * (bx - ax - 8);
      const v = ay + ((y1 - dotY[d]) / (y1 - y0)) * (by - ay);
      const r = 2 + 9 * (1 - a);
      const gr = octx.createRadialGradient(u, v, 0, u, v, r);
      gr.addColorStop(0, `rgba(255,255,255,${0.95 * a})`);
      gr.addColorStop(0.4, `rgba(140,220,255,${0.5 * a})`);
      gr.addColorStop(1, 'rgba(100,180,255,0)');
      octx.fillStyle = gr;
      octx.fillRect(u - r, v - r, 2 * r, 2 * r);
    }
    octx.globalCompositeOperation = 'source-over';
    // histogram profile beside the plate, with the |ψ|²-flux prediction dashed
    let hm = 0;
    for (let b = 0; b < NB; b++) hm = Math.max(hm, hist[b]);
    const pw = Math.min(70, Math.max(24, cssW - bx - 30));
    const ref = lastRunFlux ?? runFlux;
    const g = s.g;
    const binv = new Float64Array(NB);
    let tot = 0;
    for (let j = 0; j < g.ny && j < ref.length; j++) {
      tot += ref[j];
      const b = Math.floor(((gy(g, j) - y0) / (y1 - y0)) * NB);
      if (b >= 0 && b < NB) binv[b] += ref[j];
    }
    let hmT = 0;
    const sc = tot > 0 ? nDots / tot : 0;
    for (let b = 0; b < NB; b++) hmT = Math.max(hmT, binv[b] * sc);
    const norm = Math.max(hm, hmT, 1e-9);
    if (tot > 0 && nDots > 0) {
      octx.strokeStyle = 'rgba(226,232,240,0.5)';
      octx.setLineDash([3, 3]);
      octx.lineWidth = 1;
      octx.beginPath();
      for (let b = 0; b < NB; b++) {
        const v = ay + ((NB - b - 0.5) / NB) * (by - ay);
        const x = bx + 6 + ((binv[b] * sc) / norm) * pw;
        if (b === 0) octx.moveTo(x, v); else octx.lineTo(x, v);
      }
      octx.stroke();
      octx.setLineDash([]);
    }
    if (hm > 0) {
      octx.save();
      octx.strokeStyle = accent;
      octx.shadowColor = accent;
      octx.shadowBlur = 8;
      octx.lineWidth = 1.5;
      octx.beginPath();
      for (let b = 0; b < NB; b++) {
        const v = ay + ((NB - b - 0.5) / NB) * (by - ay);
        const x = bx + 6 + (hist[b] / norm) * pw;
        if (b === 0) octx.moveTo(x, v); else octx.lineTo(x, v);
      }
      octx.stroke();
      octx.restore();
    }
    label(`DETECTOR · ${nDots} dots · run ${runCount + 1}`, (ax + bx) / 2, ay - 14, 'rgba(186,230,253,0.95)', 'center', 10);
  }

  function drawInset(s: Setup) {
    if (!P().kInset || !kimg || kimg.length !== KM * KM) return;
    const M = KM;
    if (!kCanvas) {
      kCanvas = document.createElement('canvas');
      kCanvas.width = kCanvas.height = M;
      kctx = kCanvas.getContext('2d');
      kData = kctx ? kctx.createImageData(M, M) : null;
    }
    if (!kctx || !kData) return;
    const d = kData.data;
    for (let k = 0; k < M * M; k++) {
      const v = Math.min(255, Math.floor(Math.pow(Math.max(0, kimg[k]), 0.4) * 255));
      d[4 * k] = inferno[3 * v];
      d[4 * k + 1] = inferno[3 * v + 1];
      d[4 * k + 2] = inferno[3 * v + 2];
      d[4 * k + 3] = 255;
    }
    kctx.putImageData(kData, 0, 0);
    const size = Math.max(80, Math.min(160, cssH * 0.19 - (cssH < 700 ? 30 : 0)));
    const x = cssW - size - 22, y = cssH - size - 96;
    octx.save();
    octx.fillStyle = 'rgba(5,7,11,0.82)';
    octx.fillRect(x - 6, y - 22, size + 12, size + 36);
    octx.strokeStyle = 'rgba(140,160,200,0.35)';
    octx.strokeRect(x - 6.5, y - 22.5, size + 13, size + 37);
    octx.imageSmoothingEnabled = true;
    octx.drawImage(kCanvas, x, y, size, size);
    octx.strokeStyle = 'rgba(255,255,255,0.16)';
    octx.beginPath();
    octx.moveTo(x + size / 2, y);
    octx.lineTo(x + size / 2, y + size);
    octx.moveTo(x, y + size / 2);
    octx.lineTo(x + size, y + size / 2);
    octx.stroke();
    const K = Math.min(14, Math.PI / s.g.dx);
    const mx = x + size / 2 + (obs.px / K) * (size / 2), my = y + size / 2 - (obs.py / K) * (size / 2);
    octx.strokeStyle = 'rgba(255,255,255,0.8)';
    octx.beginPath();
    octx.arc(mx, my, 4, 0, Math.PI * 2);
    octx.stroke();
    octx.font = `10px ${MONO}`;
    octx.fillStyle = 'rgba(200,210,230,0.85)';
    octx.textAlign = 'left';
    octx.textBaseline = 'middle';
    octx.fillText('|φ(k)|²  momentum space', x, y - 11);
    octx.fillStyle = 'rgba(160,175,205,0.6)';
    octx.textAlign = 'right';
    octx.fillText(`kₓ, k_y ∈ ±${K.toFixed(1)}`, x + size, y + size + 7);
    octx.restore();
  }

  function drawProbe(s: Setup, wx: number, wy: number, sx: number, sy: number, full: boolean) {
    const smp = sampleAt(wx, wy);
    if (!smp) return;
    const R = num('brush');
    octx.strokeStyle = 'rgba(125,211,252,0.85)';
    octx.lineWidth = 1.2;
    octx.beginPath();
    octx.arc(sx, sy, R * cam.zoom, 0, Math.PI * 2);
    octx.moveTo(sx - 4, sy); octx.lineTo(sx + 4, sy);
    octx.moveTo(sx, sy - 4); octx.lineTo(sx, sy + 4);
    octx.stroke();
    const ph = Math.atan2(smp.im, smp.re);
    const pr = probIn(wx, wy, R);
    const lines = full
      ? [`(${wx.toFixed(2)}, ${wy.toFixed(2)})`, `|ψ|² = ${fmt(smp.p, 3)}`, `arg ψ = ${(ph / Math.PI).toFixed(2)}π`, `P(r<${R.toFixed(1)}) = ${fmt(pr, 3)}`, `V = ${fmt(smp.V, 3)}`]
      : [`|ψ|² = ${fmt(smp.p, 3)}`, `P = ${fmt(pr, 3)}`];
    octx.font = `10px ${MONO}`;
    let w = 0;
    for (const l of lines) w = Math.max(w, octx.measureText(l).width);
    const bx = sx + R * cam.zoom + 10, by = sy - (lines.length * 14) / 2;
    octx.fillStyle = 'rgba(5,7,11,0.78)';
    octx.fillRect(bx - 5, by - 4, w + 10, lines.length * 14 + 6);
    octx.fillStyle = 'rgba(186,230,253,0.95)';
    octx.textAlign = 'left';
    octx.textBaseline = 'top';
    lines.forEach((l, i) => octx.fillText(l, bx, by + i * 14));
    void s;
  }

  function drawTools(s: Setup) {
    const tool = host.tool;
    if (drag && drag.kind === 'launch') {
      const [x0, y0] = S(drag.x0, drag.y0);
      const [x1, y1] = S(drag.x1, drag.y1);
      const [kx, ky] = launchK(drag);
      const k = Math.hypot(kx, ky);
      const sg = num('sigma');
      octx.strokeStyle = 'rgba(255,255,255,0.35)';
      octx.setLineDash([4, 4]);
      octx.beginPath();
      octx.arc(x0, y0, 2 * sg * cam.zoom, 0, Math.PI * 2);
      octx.stroke();
      octx.setLineDash([]);
      if (Math.hypot(x1 - x0, y1 - y0) > 6) arrow(x0, y0, x1, y1, '#ffffff', 2.2);
      label(`k = ${k.toFixed(2)}  λ = ${(k > 0 ? (2 * Math.PI) / k : Infinity).toFixed(2)}  ⟨E⟩ = ${(0.5 * k * k + 1 / (4 * sg * sg)).toFixed(2)}${drag.add ? '  (superpose)' : ''}`, x1 + 12, y1 - 14, '#fff');
    }
    if (!hover) return;
    const { sx, sy, wx, wy } = hover;
    if (tool === 'barrier' || tool === 'well' || tool === 'erase') {
      const R = num('brush') * cam.zoom;
      const c = tool === 'barrier' ? 'rgba(255,190,110,0.85)' : tool === 'well' ? 'rgba(180,140,255,0.9)' : 'rgba(220,230,255,0.75)';
      octx.strokeStyle = c;
      octx.lineWidth = 1.5;
      octx.beginPath();
      octx.arc(sx, sy, R, 0, Math.PI * 2);
      octx.stroke();
      octx.beginPath();
      octx.arc(sx, sy, R * 0.5, 0, Math.PI * 2);
      octx.setLineDash([2, 3]);
      octx.stroke();
      octx.setLineDash([]);
      const txt = tool === 'erase' ? 'erase V' : `${tool === 'barrier' ? '+' : '−'}V₀ = ${num('V0').toFixed(1)}`;
      label(txt, sx + R + 8, sy, c, 'left', 10);
    } else if (tool === 'slit') {
      const x = drag && drag.kind === 'slit' ? drag.x : wx;
      const y = drag && drag.kind === 'slit' ? drag.y : wy;
      const n = Number(P().slits) || 2, a = num('slitWidth'), d = num('slitSep');
      const r = s.rect;
      const [px] = S(x, 0);
      const [, top] = S(0, r[3]);
      const [, bot] = S(0, r[1]);
      const th = Math.max(3, 0.4 * cam.zoom);
      octx.fillStyle = 'rgba(255,190,110,0.4)';
      const gaps: [number, number][] = [];
      for (let q = 0; q < n; q++) { const c = y + (q - (n - 1) / 2) * d; gaps.push([c - a / 2, c + a / 2]); }
      gaps.sort((p, q) => q[1] - p[1]);
      let cur = top;
      for (const [g0, g1] of gaps) {
        const [, s1] = S(0, g1);
        const [, s0] = S(0, g0);
        if (s1 > cur) octx.fillRect(px - th / 2, cur, th, s1 - cur);
        cur = Math.max(cur, s0);
      }
      if (bot > cur) octx.fillRect(px - th / 2, cur, th, bot - cur);
      label(`${n} slit${n > 1 ? 's' : ''} · a = ${a.toFixed(2)}${n > 1 ? ` · d = ${d.toFixed(1)}` : ''}`, px + 10, sy, 'rgba(255,200,130,0.95)', 'left', 10);
    } else if (tool === 'probe') {
      drawProbe(s, wx, wy, sx, sy, true);
    } else if (tool === 'measure') {
      octx.strokeStyle = 'rgba(255,255,255,0.6)';
      octx.lineWidth = 1;
      octx.beginPath();
      octx.arc(sx, sy, 9, 0, Math.PI * 2);
      octx.moveTo(sx - 15, sy); octx.lineTo(sx - 5, sy);
      octx.moveTo(sx + 5, sy); octx.lineTo(sx + 15, sy);
      octx.moveTo(sx, sy - 15); octx.lineTo(sx, sy - 5);
      octx.moveTo(sx, sy + 5); octx.lineTo(sx, sy + 15);
      octx.stroke();
      label('click: measure position', sx + 18, sy - 14, 'rgba(255,255,255,0.8)', 'left', 10);
    } else if (tool === 'launch' && !drag) {
      const sg = num('sigma');
      octx.strokeStyle = 'rgba(255,255,255,0.3)';
      octx.setLineDash([4, 4]);
      octx.beginPath();
      octx.arc(sx, sy, 2 * sg * cam.zoom, 0, Math.PI * 2);
      octx.stroke();
      octx.setLineDash([]);
    }
  }

  function drawFlashes(s: Setup) {
    const tn = now();
    flashes = flashes.filter((f) => tn - f.t0 < 2.2);
    for (const f of flashes) {
      if (!f.found) continue;
      const age = tn - f.t0;
      const [x, y] = S(f.x, f.y);
      octx.save();
      octx.globalCompositeOperation = 'lighter';
      const a = Math.max(0, 1 - age / 1.2);
      if (a > 0) {
        const r0 = 6 + age * 160;
        const gr = octx.createRadialGradient(x, y, 0, x, y, 30 + 30 * a);
        gr.addColorStop(0, `rgba(255,255,255,${a})`);
        gr.addColorStop(0.3, `rgba(255,220,255,${0.5 * a})`);
        gr.addColorStop(1, 'rgba(232,121,249,0)');
        octx.fillStyle = gr;
        octx.fillRect(x - 70, y - 70, 140, 140);
        octx.strokeStyle = `rgba(255,255,255,${0.8 * a})`;
        octx.lineWidth = 2;
        octx.beginPath();
        octx.arc(x, y, r0, 0, Math.PI * 2);
        octx.stroke();
        octx.strokeStyle = `rgba(232,121,249,${0.6 * a})`;
        octx.beginPath();
        octx.arc(x, y, r0 * 0.6, 0, Math.PI * 2);
        octx.stroke();
      }
      octx.restore();
      const la = Math.max(0, Math.min(1, (2.2 - age) / 0.5));
      octx.globalAlpha = la;
      octx.strokeStyle = 'rgba(255,255,255,0.9)';
      octx.lineWidth = 1;
      octx.beginPath();
      octx.moveTo(x - 14, y); octx.lineTo(x - 5, y);
      octx.moveTo(x + 5, y); octx.lineTo(x + 14, y);
      octx.moveTo(x, y - 14); octx.lineTo(x, y - 5);
      octx.moveTo(x, y + 5); octx.lineTo(x, y + 14);
      octx.stroke();
      label(`found at (${f.x.toFixed(2)}, ${f.y.toFixed(2)})`, x + 16, y - 16, '#fff', 'left', 10);
      octx.globalAlpha = 1;
    }
    const wa = 1 - (tn - wallFlash) / 0.35;
    if (wa > 0) {
      const r = s.rect;
      const [ax, ay] = S(r[0], r[3]);
      const [bx, by] = S(r[2], r[1]);
      octx.fillStyle = `rgba(255,240,255,${0.18 * wa})`;
      octx.fillRect(ax, ay, bx - ax, by - ay);
    }
  }

  function drawBanner() {
    let text = '';
    if (imagActive) {
      const it = imagInfo;
      text = `IMAGINARY TIME${it ? ` · ${it.stage === 1 ? 'excited state ⊥ ψ₀' : 'ground state'} · τ = ${it.tau} · E ≈ ${Number.isFinite(it.E) ? it.E.toFixed(6) : '…'} · step ${it.iter}` : ''}`;
    } else if (imagResult && simT < 1.5) {
      text = `${imagResult.which === 0 ? 'GROUND STATE' : 'FIRST EXCITED STATE'}  E = ${imagResult.E.toFixed(6)} · stationary: only the phase rotates`;
    }
    if (!text) return;
    const x = Math.max(260, (cssW - 230) / 2 + 40), y = cssH - 112;
    octx.font = `11px ${MONO}`;
    const w = octx.measureText(text).width;
    octx.fillStyle = 'rgba(10,8,20,0.84)';
    octx.fillRect(x - w / 2 - 12, y - 12, w + 24, 24);
    octx.strokeStyle = 'rgba(167,139,250,0.7)';
    octx.lineWidth = 1;
    octx.strokeRect(x - w / 2 - 11.5, y - 11.5, w + 23, 23);
    octx.fillStyle = '#ddd6fe';
    octx.textAlign = 'center';
    octx.textBaseline = 'middle';
    octx.fillText(text, x, y);
  }

  function drawOverlay() {
    octx.setTransform(1, 0, 0, 1, 0, 0);
    octx.clearRect(0, 0, ovCanvas.width, ovCanvas.height);
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const s = setup;
    if (!s) return;
    if (glError) label('WebGL2 unavailable: ' + glError, cssW / 2, cssH / 2, '#fca5a5', 'center', 12);
    if (workerError) label('Simulation worker error: ' + workerError, cssW / 2, cssH / 2 + 24, '#fca5a5', 'center', 11);
    drawTicks(s);
    drawAnnotations(s);
    drawDetector(s);
    for (const p of pins) {
      const [sx, sy] = S(p.x, p.y);
      drawProbe(s, p.x, p.y, sx, sy, false);
    }
    drawFlashes(s);
    drawTools(s);
    drawInset(s);
    drawBanner();
  }

  // ───────────────────────────── lab object ─────────────────────────────

  const lab: Lab = {
    params: [
      { type: 'range', key: 'sigma', label: 'Packet width σ', group: 'Wave packet', min: 0.15, max: 4, step: 0.01, value: 1.6, unit: 'ℓ', digits: 2, help: 'Position spread of launched packets (std of |ψ|²); Δp = 1/(2σ). Applies to the next launch / reset (R). Units: ħ = m = 1, lengths in ℓ.' },
      { type: 'range', key: 'k0', label: 'Momentum |k₀|', group: 'Wave packet', min: 0, max: 16, step: 0.1, value: 9, unit: 'ħ/ℓ', digits: 1, help: 'Mean wavenumber of preset packets and of a plain click with the launch tool (λ = 2π/k₀, E = k₀²/2). Applies on reset (R).' },
      { type: 'range', key: 'V0', label: 'Barrier height V₀', group: 'Potential', min: 0.5, max: 200, scale: 'log', value: 18, digits: 3, help: 'Height of brush barriers / depth of wells. Live for the tunnelling, disc and drawn-well presets.' },
      { type: 'range', key: 'brush', label: 'Brush / probe radius', group: 'Potential', min: 0.2, max: 4, step: 0.05, value: 0.8, unit: 'ℓ', digits: 2 },
      { type: 'range', key: 'omega', label: 'Harmonic ω', group: 'Potential', min: 0.3, max: 3, step: 0.05, value: 1, digits: 2, help: 'Trap frequency of the oscillator presets (restarts them).' },
      { type: 'button', key: 'clearV', label: 'Clear potential', group: 'Potential' },
      { type: 'select', key: 'slits', label: 'Slits', group: 'Slit wall', value: '2', options: [{ value: '1', label: 'single' }, { value: '2', label: 'double' }, { value: '3', label: 'triple' }, { value: '4', label: 'four' }], help: 'Slit count for the slit tool and the slit presets (live: rebuilds the wall and clears the screen).' },
      { type: 'range', key: 'slitWidth', label: 'Slit width a', group: 'Slit wall', min: 0.3, max: 3, step: 0.05, value: 0.7, unit: 'ℓ', digits: 2 },
      { type: 'range', key: 'slitSep', label: 'Slit separation d', group: 'Slit wall', min: 1, max: 8, step: 0.1, value: 4, unit: 'ℓ', digits: 1 },
      { type: 'toggle', key: 'absorb', label: 'Absorbing boundaries', group: 'Boundaries', value: true, help: 'On: a complex absorbing potential −iW swallows waves near the edges (open space). Off: periodic boundaries — what leaves one side re-enters the other. (Ignored in the box, whose walls are exact.)' },
      { type: 'button', key: 'ground', label: 'Find ground state  (G)', group: 'Eigenstates', help: 'Imaginary-time evolution e^{−Hτ} in the current potential, with τ refined 0.05 → 0.003.' },
      { type: 'button', key: 'excited', label: 'Find 1st excited state  (E)', group: 'Eigenstates', help: 'Imaginary time with Gram–Schmidt projection against the ground state (computed first if needed).' },
      { type: 'range', key: 'dotsPerRun', label: 'Particles per run', group: 'Detector', min: 1, max: 400, step: 1, value: 60, help: 'Each run stands for this many identically prepared, independent particles; every one is detected as a single dot sampled from the probability current reaching the screen.' },
      { type: 'toggle', key: 'autoRepeat', label: 'Repeat runs', group: 'Detector', value: true },
      { type: 'button', key: 'burst', label: 'Fire 1000 more particles  (B)', group: 'Detector', help: 'Sample 1000 extra single-particle detections from the probability current of the last complete run.' },
      { type: 'button', key: 'clearDots', label: 'Clear screen', group: 'Detector' },
      { type: 'range', key: 'spf', label: 'Steps per frame', group: 'Simulation', min: 1, max: 40, step: 1, value: 6, help: 'Split-operator steps per animation frame at 1× speed (the worker does as many as fit into 15 ms).' },
      { type: 'select', key: 'quality', label: 'Grid', group: 'Simulation', value: '256', options: [{ value: '128', label: '128 (fast)' }, { value: '256', label: '256' }, { value: '512', label: '512 (sharp, slow)' }], help: 'Cells across the short side (wide presets use twice as many along x). Restarts the preset.' },
      { type: 'select', key: 'mode', label: 'Display', group: 'Display', value: 'phase', options: [{ value: 'phase', label: 'Domain colouring (phase → hue)' }, { value: 'density', label: 'Probability density |ψ|²' }, { value: 'real', label: 'Real part Re ψ' }] },
      { type: 'range', key: 'gamma', label: 'Gamma', group: 'Display', min: 0.15, max: 1.2, step: 0.01, value: 0.45, digits: 2, help: 'Brightness ∝ (|ψ|²)^γ — small γ reveals faint waves.' },
      { type: 'range', key: 'bright', label: 'Brightness', group: 'Display', min: 0.3, max: 4, scale: 'log', value: 1.15, digits: 2 },
      { type: 'range', key: 'glow', label: 'Glow', group: 'Display', min: 0, max: 2, step: 0.01, value: 0.7, digits: 2 },
      { type: 'range', key: 'potA', label: 'Potential overlay', group: 'Display', min: 0, max: 1.5, step: 0.01, value: 1, digits: 2 },
      { type: 'toggle', key: 'kInset', label: 'Momentum-space inset', group: 'Display', value: true },
    ],
    tools: [
      { id: 'launch', label: 'Launch packet', icon: svg.launch, hint: 'Click to place a Gaussian packet, drag to aim its momentum k (arrow). Shift-drag superposes it with the current ψ.' },
      { id: 'barrier', label: 'Draw barrier', icon: icons.barrier, hint: 'Paint a repulsive potential +V₀ (Potential › V₀ and brush radius).' },
      { id: 'well', label: 'Draw well', icon: svg.well, hint: 'Paint an attractive potential −V₀.' },
      { id: 'erase', label: 'Erase potential', icon: icons.eraser, hint: 'Paint to remove potential.' },
      { id: 'measure', label: 'Measure position', icon: svg.measure, hint: 'Click (or press M): a position measurement collapses ψ to a narrow packet at a point drawn from |ψ|².' },
      { id: 'slit', label: 'Slit wall', icon: icons.slit, hint: 'Click to place a vertical wall with slits centred on the cursor (see Slit wall settings).' },
      { id: 'probe', label: 'Probe', icon: icons.probe, hint: 'Hover to read |ψ|², phase, local probability and V. Click pins a live probe (max 4); shift-click clears.' },
    ],
    presets: PRESETS.map((p) => ({ id: p.id, label: p.label, description: p.description })),
    equations: [
      { name: 'Time-dependent Schrödinger equation', tex: 'i\\hbar\\,\\frac{\\partial\\psi}{\\partial t}=\\Big[-\\frac{\\hbar^2}{2m}\\nabla^2+V(\\mathbf r)-iW(\\mathbf r)\\Big]\\psi', caption: 'Solved in units ħ = m = 1 on a periodic grid; W ≥ 0 is an optional complex absorbing potential that swallows outgoing waves at the edges.' },
      { name: 'Split-operator (Strang) step', tex: '\\psi(t+\\Delta t)\\simeq e^{-iV\\Delta t/2\\hbar}\\,\\mathcal F^{-1}\\Big[e^{-i\\hbar k^2\\Delta t/2m}\\,\\mathcal F\\big[e^{-iV\\Delta t/2\\hbar}\\psi\\big]\\Big]', caption: 'Kinetic energy is diagonal in k-space, the potential in x-space. Each factor is a pure phase, so the scheme is exactly unitary (norm conserved to round-off), with O(Δt³) local error.' },
      { name: 'Born rule & probability current', tex: '\\rho=|\\psi|^2,\\qquad \\mathbf J=\\frac{\\hbar}{m}\\,\\mathrm{Im}(\\psi^*\\nabla\\psi),\\qquad \\partial_t\\rho+\\nabla\\!\\cdot\\mathbf J=0', caption: 'Detector dots are sampled from the current J·x̂ flowing through the screen; a position measurement samples ρ.' },
      { name: 'Heisenberg uncertainty', tex: '\\Delta x\\,\\Delta p_x\\;\\ge\\;\\frac{\\hbar}{2}', caption: 'Equality only for Gaussians with no position–momentum correlation: a fresh packet, or a coherent state.' },
      { name: 'Free spreading of a Gaussian', tex: '\\sigma(t)=\\sigma_0\\sqrt{1+\\Big(\\frac{\\hbar t}{2m\\sigma_0^2}\\Big)^2}', caption: 'Narrow packets contain many momenta and disperse fastest.' },
      { name: 'Rectangular-barrier transmission', tex: 'T(E)=\\Big[1+\\frac{V_0^2\\sinh^2(\\kappa a)}{4E(V_0-E)}\\Big]^{-1},\\quad \\kappa=\\frac{\\sqrt{2m(V_0-E)}}{\\hbar}', caption: 'For a plane wave below the barrier top. A packet transmits the average of T over its momentum distribution.' },
      { name: 'Imaginary-time projection', tex: 'e^{-\\hat H\\tau/\\hbar}\\psi=\\sum_n c_n e^{-E_n\\tau/\\hbar}\\phi_n\\;\\xrightarrow{\\;\\tau\\to\\infty\\;}\\;c_0e^{-E_0\\tau/\\hbar}\\phi_0', caption: 'Higher states decay faster, so renormalised imaginary-time evolution converges to the ground state; projecting out φ₀ each step gives φ₁.' },
      { name: 'Quantum revival in a box', tex: 'E_{n,m}=\\frac{\\pi^2\\hbar^2 (n^2+m^2)}{2ma^2}\\;\\Rightarrow\\;T_{\\rm rev}=\\frac{4ma^2}{\\pi\\hbar}', caption: 'All phases e^{−iEt/ħ} realign when E₁t/ħ is a multiple of 2π: the scrambled packet re-forms.' },
    ],
    about: `<p>A live solution of the two-dimensional <b>time-dependent Schrödinger equation</b> for one particle (units ħ = m = 1). The wavefunction ψ(x,y) lives on a 256² (or 512×256) grid and is advanced with the <b>split-operator Fourier method</b>: half a potential phase, the exact free evolution e^{−ik²Δt/2} in momentum space via a hand-written radix-2² FFT, then another half potential phase. Every factor is a pure phase, so the evolution is exactly <b>unitary</b> — the HUD shows a norm drift of ~10⁻¹⁴. The solver runs in a Web Worker; the picture is domain colouring (hue = phase, brightness = |ψ|^{2γ}) rendered in WebGL2 with bicubic upsampling and bloom, the potential as an amber landscape (barriers) or violet basins (wells).</p>
<p>Edges are either <b>periodic</b> or lined with a <b>complex absorbing potential</b> −iW that models open space; absorbed probability is book-kept left/right of the scatterer so transmission and reflection add up exactly. Eigenstates come from <b>imaginary-time</b> relaxation (Gram–Schmidt for the first excited state). The particle-in-a-box uses an odd extension of the grid, which imposes perfectly hard walls, so its revival is exact. Approximations: a finite grid (momenta above π/Δx cannot be represented), Strang-splitting error O(Δt²) in the energy, and an absorbing layer that reflects a little of very slow waves. The detector shows single-particle events: each run stands for many identically prepared, independent particles, and each dot is drawn from the probability current through the screen.</p>
<ul><li><b>Double slit:</b> let a few runs accumulate, then press <i>Fire 1000 more particles</i>. Switch to a single slit and the fringes vanish; try a triple slit.</li>
<li><b>Tunnelling:</b> raise V₀ or lower k₀ and compare P_T with the analytic ⟨T⟩. Transmission falls off exponentially with κa.</li>
<li><b>Measure:</b> use the measure tool (M) mid-flight. The collapsed packet is narrow, so its momentum spread is huge and it bursts outward (Δx·Δp ≥ ħ/2).</li>
<li><b>Your own potential:</b> paint a well, press <i>Find ground state</i> (G), then <i>Find 1st excited state</i> (E). Or launch packets into barriers you draw and watch them diffract.</li></ul>`,

    mount(h) {
      host = h;
      accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || accent;
      glCanvas = document.createElement('canvas');
      ovCanvas = document.createElement('canvas');
      ovCanvas.style.pointerEvents = 'none';
      host.container.append(glCanvas, ovCanvas);
      octx = ovCanvas.getContext('2d')!;
      try {
        renderer = new QRenderer(glCanvas);
      } catch (e) {
        glError = String((e as Error)?.message ?? e);
        renderer = null;
      }
      detachCam = cam.attach(glCanvas, { minZoom: 2, maxZoom: 2000 });
      glCanvas.addEventListener('pointerdown', onDown);
      glCanvas.addEventListener('pointermove', onMove);
      glCanvas.addEventListener('pointerup', onUp);
      glCanvas.addEventListener('pointercancel', onUp);
      glCanvas.addEventListener('pointerleave', onLeave);
      try {
        worker = new Worker(new URL('./sim.worker.ts', import.meta.url), { type: 'module' });
        worker.onmessage = onWorker;
        worker.onerror = (ev) => { workerError = ev.message || 'failed to start'; inflight = false; };
      } catch (e) {
        workerError = String(e);
      }
    },
    unmount() {
      detachCam();
      glCanvas.removeEventListener('pointerdown', onDown);
      glCanvas.removeEventListener('pointermove', onMove);
      glCanvas.removeEventListener('pointerup', onUp);
      glCanvas.removeEventListener('pointercancel', onUp);
      glCanvas.removeEventListener('pointerleave', onLeave);
      worker?.terminate();
      worker = null;
      renderer?.dispose();
      renderer = null;
      for (const p of plots) p.remove();
      plots = [];
    },
    resize(w, h, d) {
      cssW = Math.max(1, w);
      cssH = Math.max(1, h);
      dpr = d;
      for (const c of [glCanvas, ovCanvas]) {
        c.width = Math.max(1, Math.round(cssW * d));
        c.height = Math.max(1, Math.round(cssH * d));
      }
      cam.setViewport(cssW, cssH);
      fitCamera();
    },
    update(dt) {
      if (!setup) return;
      const spf = num('spf') || 1;
      pending += spf * Math.min(dt, 0.4) * 60;
      pending = Math.min(pending, Math.max(3, spf * 3));
      if (burstQueue > 0) {
        const ref = lastRunFlux ?? runFlux;
        const k = Math.min(burstQueue, Math.max(1, Math.round(900 * Math.min(dt / Math.max(0.05, host.timeScale), 0.05))));
        sampleRows(ref, k);
        burstQueue -= k;
      }
      pump();
    },
    render() {
      const s = setup;
      if (!s) return;
      pump();
      try {
        if (renderer) {
          if (frNew) { packPsi(s); frNew = false; }
          if (potTexDirty) packPot(s);
          const mode = P().mode === 'density' ? 1 : P().mode === 'real' ? 2 : 0;
          renderer.render({
            css: [cssW, cssH], dpr, cam: { cx: cam.cx, cy: cam.cy, zoom: cam.zoom },
            lx: s.g.lx, ly: s.g.ly, rect: s.rect, mode,
            gamma: num('gamma'), bright: num('bright'), glow: num('glow'), potAlpha: num('potA'),
            showCap: !!P().absorb && !s.oddSym, time: now(),
          });
        }
        drawOverlay();
      } catch (e) {
        console.error(e);
      }
    },
    onParam(key: string, value: ParamValue) {
      const s = setup;
      if (!s) return;
      switch (key) {
        case 'quality':
          rebuild();
          break;
        case 'absorb':
          W = currentW(s);
          sendPotentialFull();
          break;
        case 'omega':
          if (s.kind === 'coherent' || s.kind === 'squeezed') rebuild();
          break;
        case 'V0':
          if (s.kind === 'tunnel') {
            const V0 = num('V0');
            const a = tunnelBarrier(s.g, V, V0, 0.5);
            const k0 = lastLaunch ? Math.hypot(lastLaunch.kx, lastLaunch.ky) : (s.launch?.kx ?? num('k0'));
            const sx = lastLaunch?.sx ?? num('sigma');
            const E = 0.5 * k0 * k0;
            s.barrier = { x0: 0, a, V0, E, T0: barrierT(E, V0, a), Tpk: barrierTPacket(k0, sx, V0, a) };
            s.vScale = Math.max(5, V0 * 1.3);
            sendPotentialFull();
          } else if (s.kind === 'scatter' || s.kind === 'ground') {
            const s2 = buildPreset(presetId, presetParams());
            V.set(s2.V);
            s.vScale = s2.vScale;
            sendPotentialFull();
          }
          break;
        case 'slits':
        case 'slitWidth':
        case 'slitSep':
          if (s.kind === 'slit') {
            V.fill(0);
            addSlitWall(s.g, V, s.wallX ?? -8, 0, Number(P().slits) || 2, num('slitWidth'), num('slitSep'), 100);
            sendPotentialFull();
            runFlux.fill(0);
            lastRunFlux = null;
            clearDots();
          }
          break;
        case 'clearV':
          V.fill(0);
          sendPotentialFull();
          break;
        case 'ground':
          startImag(0);
          break;
        case 'excited':
          startImag(1);
          break;
        case 'burst':
          if (s.detectorX === null) host.toast('The detector screen exists in the slit presets.');
          else if (!lastRunFlux) {
            let tot = 0;
            for (let j = 0; j < runFlux.length; j++) tot += runFlux[j];
            if (tot > 1e-3) burstQueue += 1000;
            else host.toast('Wait until the first wave reaches the screen.');
          } else burstQueue += 1000;
          break;
        case 'clearDots':
          clearDots();
          break;
        default:
          break;
      }
      void value;
    },
    onTool() {
      drag = null;
    },
    loadPreset(id) {
      const meta = PRESETS.find((p) => p.id === id) ?? PRESETS[0];
      presetId = meta.id;
      for (const [k, v] of Object.entries(meta.params)) host.setParam(k, v, true);
      rebuild();
    },
    reset() {
      rebuild();
    },
    readouts(): Readout[] {
      const s = setup;
      if (!s) return [];
      const r: Readout[] = [];
      const unit = obs.norm + obs.absorbed - 1;
      if (imagActive) {
        r.push({ label: 'Mode', value: 'imaginary time', color: '#c4b5fd' });
        r.push({ label: 'E (relaxing)', value: imagInfo && Number.isFinite(imagInfo.E) ? imagInfo.E.toFixed(6) : '…', color: '#c4b5fd' });
      }
      r.push({ label: 'Norm ⟨ψ|ψ⟩', value: obs.norm.toFixed(6), color: obs.absorbed > 1e-6 ? '#fde68a' : undefined });
      if (obs.absorbed > 1e-6) r.push({ label: 'Absorbed at edges', value: obs.absorbed.toFixed(4) });
      r.push({ label: 'Unitarity drift', value: (unit >= 0 ? '+' : '−') + Math.abs(unit).toExponential(1), color: Math.abs(unit) < 1e-8 ? '#86efac' : '#fca5a5' });
      const dE = obs.E - Eref;
      r.push({ label: 'Energy ⟨H⟩', value: `${fmt(obs.E, 5)}  (Δ ${dE >= 0 ? '+' : '−'}${Math.abs(dE).toExponential(1)})` });
      if (s.kind === 'tunnel') {
        const b = s.barrier!;
        r.push({ label: 'P transmitted', value: (obs.probR + obs.absorbedR).toFixed(4), color: '#86efac' });
        r.push({ label: 'P reflected', value: (obs.probL + obs.absorbedL).toFixed(4), color: '#fca5a5' });
        r.push({ label: 'T analytic ⟨T⟩ / T(E₀)', value: `${b.Tpk.toFixed(4)} / ${b.T0.toFixed(4)}` });
      }
      if (s.kind === 'slit') r.push({ label: 'Detections · run', value: `${nDots} · ${runCount + 1}`, color: '#bae6fd' });
      if (s.kind === 'box') r.push({ label: 't / T_rev', value: (simT / s.box!.Trev).toFixed(4) });
      if (s.kind === 'dwell') {
        const d = s.dwell!;
        r.push({ label: 'P left well', value: obs.probL.toFixed(4) });
        r.push({ label: 'ΔE · T_tunnel', value: `${d.dE.toFixed(4)} · ${d.T.toFixed(2)}` });
      }
      if (s.kind === 'free') {
        const s0 = s.free!.s0;
        r.push({ label: 'σₓ sim / theory', value: `${obs.sx.toFixed(4)} / ${(s0 * Math.sqrt(1 + (simT / (2 * s0 * s0)) ** 2)).toFixed(4)}` });
      }
      if (imagResult) r.push({ label: imagResult.which === 0 ? 'E₀ (imag. time)' : 'E₁ (imag. time)', value: imagResult.E.toFixed(6), color: '#c4b5fd' });
      r.push({ label: '⟨x⟩, ⟨y⟩', value: `${fmt(obs.x, 3)}, ${fmt(obs.y, 3)}` });
      r.push({ label: '⟨pₓ⟩', value: fmt(obs.px, 4) });
      r.push({ label: 'Δx · Δpₓ', value: `${fmt(obs.sx, 3)} · ${fmt(obs.spx, 3)} = ${(obs.sx * obs.spx).toFixed(4)}` });
      r.push({ label: 'Δx·Δpₓ / (ħ/2)', value: (obs.sx * obs.spx / 0.5).toFixed(4), color: obs.sx * obs.spx < 0.5 - 1e-3 ? '#fca5a5' : '#86efac' });
      return r.slice(0, 11);
    },
    clock() {
      return `t = ${simT.toFixed(2)} · ${simSteps} steps${stepRate > 0 ? ` · ${Math.round(stepRate)}/s` : ''}`;
    },
    onKey(e) {
      if (e.ctrlKey || e.metaKey || e.altKey) return false;
      const k = e.key.toLowerCase();
      if (k === 'm') { doMeasure(); return true; }
      if (k === 'g') { startImag(0); return true; }
      if (k === 'e') { startImag(1); return true; }
      if (k === 'b') { lab.onParam?.('burst', true); return true; }
      return false;
    },
  };
  return lab;
}
