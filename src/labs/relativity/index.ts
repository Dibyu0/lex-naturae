/**
 * LEX NATURAE — Special Relativity laboratory.
 * Views: Minkowski spacetime diagram · light clocks & length contraction · relativistic flight.
 */
import { icons } from '../../core/icons';
import { fmt } from '../../core/math';
import type { Lab, LabHost, ParamValue, Plot, Readout } from '../../core/types';
import { addVelocities, C_KM_PER_US, dopplerObs, gammaOf, MUON_HALF_LIFE_US, MUON_TAU_US, muonSurvival, rapidityOf } from './engine';
import { FlightView, type FlightOptions } from './flight';
import { LightClockView } from './lightclock';
import { sceneBarnPole, sceneBoost, sceneCausality, sceneMuon, sceneSimultaneity, sceneTwins, sceneVelocity } from './scene';
import type { ScenarioParams, Scene } from './scene';
import { num, SpacetimeView, type STOptions } from './spacetime';

type View = 'spacetime' | 'lightclock' | 'flight';
type Ctx = 'twins' | 'muon' | 'velocity' | 'lightclock' | 'flight' | null;

const BETA_MAX = 0.99;
const LADDER = [0.1, 0.5, 0.9, 0.99, 0.999];
const LADDER_DWELL = 7;

const ICON_BOOST = '<path d="M3 21L21 3M3 3l18 18" stroke-dasharray="1.5 2.5"/><path d="M7.5 2.5c3.5 4 3.5 15 0 19M16.5 2.5c-3.5 4-3.5 15 0 19"/>';

interface PresetCfg {
  view: View;
  scene?: () => Scene;
  animate?: boolean;
  diag?: Partial<Record<'cones' | 'hyper' | 'simul' | 'axes2' | 'grid' | 'nowLine', boolean>>;
  ctxParams?: string[];
}

export default function createLab(): Lab {
  let host: LabHost;
  let canvas: HTMLCanvasElement;
  let glCanvas: HTMLCanvasElement;
  let ctx: CanvasRenderingContext2D;
  let dpr = 1;
  let W = 1, H = 1;
  let accent = '#facc15';
  let view: View = 'spacetime';
  let presetId = 'boost';
  const st = new SpacetimeView();
  const lc = new LightClockView();
  let flight: FlightView | null = null;
  // boost state
  let phiE = 0; // eased rapidity of the β parameter
  let lastReal = 0;
  let animT = 0;
  let betaAnim = 0;
  let uiTimer = 0;
  let caption = '';
  // flight ladder
  let ladderOn = false;
  let ladderT = 0;
  // plots
  let gammaPlot: Plot | null = null;
  let ctxPlot: Plot | null = null;
  let ctxKind: Ctx = null;
  let plotTimer = 0;
  let lcPlotTimer = 0;
  let muonMC: { alt: number[]; frac: number[] } | null = null;
  // pointer
  let pan: { x: number; y: number } | null = null;
  let look: { x: number; y: number } | null = null;
  let boostDrag: { x: number } | null = null;

  const P = () => host.params;
  const num01 = (k: string) => +(P()[k] as number);
  const bool = (k: string) => !!P()[k];

  const scenario = (): ScenarioParams => ({
    twinBeta: num01('twinBeta'),
    twinDist: num01('twinDist'),
    twinAccel: String(P().twinAccel),
    shipV: num01('shipV'),
    projU: num01('projU'),
    stages: Math.round(num01('stages')),
    muonGamma: num01('muonGamma'),
    muonAlt: num01('muonAlt'),
  });

  const PRESETS: Record<string, PresetCfg> = {
    boost: { view: 'spacetime', scene: sceneBoost, animate: true, diag: { cones: true, hyper: true, simul: false, axes2: true, grid: true, nowLine: true } },
    simultaneity: { view: 'spacetime', scene: sceneSimultaneity, animate: true, diag: { cones: false, hyper: false, simul: true, axes2: true, grid: true, nowLine: true } },
    twins: { view: 'spacetime', scene: () => sceneTwins(scenario()), animate: true, diag: { cones: false, hyper: false, simul: true, axes2: false, grid: true, nowLine: true }, ctxParams: ['twinBeta', 'twinDist', 'twinAccel'] },
    lightclock: { view: 'lightclock' },
    barnpole: { view: 'spacetime', scene: sceneBarnPole, animate: true, diag: { cones: false, hyper: false, simul: true, axes2: true, grid: true, nowLine: false } },
    velocity: { view: 'spacetime', scene: () => sceneVelocity(scenario()), animate: true, diag: { cones: true, hyper: false, simul: false, axes2: true, grid: true, nowLine: true }, ctxParams: ['shipV', 'projU', 'stages'] },
    causality: { view: 'spacetime', scene: sceneCausality, animate: true, diag: { cones: false, hyper: true, simul: false, axes2: true, grid: true, nowLine: false } },
    muon: { view: 'spacetime', scene: () => sceneMuon(scenario()), animate: false, diag: { cones: false, hyper: false, simul: false, axes2: false, grid: true, nowLine: true }, ctxParams: ['muonGamma', 'muonAlt'] },
    starfield: { view: 'flight' },
    ladder: { view: 'flight' },
  };
  const CTX_PARAMS = ['twinBeta', 'twinDist', 'twinAccel', 'shipV', 'projU', 'stages', 'muonGamma', 'muonAlt'];

  // ───────────────────────────────────────── helpers
  const stOpts = (): STOptions => ({
    cones: bool('cones'),
    hyper: bool('hyper'),
    simul: bool('simul'),
    axes2: bool('axes2'),
    grid: bool('grid'),
    nowLine: bool('nowLine'),
    tick: num01('tick'),
    transformed: bool('transform'),
  });
  const flOpts = (): FlightOptions => ({
    aberr: bool('aberr'),
    doppler: bool('doppler'),
    head: bool('head'),
    law: String(P().beamLaw),
    proj: String(P().proj),
    fov: num01('fov'),
    rings: bool('rings'),
    targetLy: num01('targetLy'),
  });
  const targetPhi = () => {
    const s = st.scene;
    const animating = bool('animate') && view === 'spacetime' && !!s && (!!s.script || !!s.sweep);
    const b = animating ? betaAnim : num01('beta');
    return rapidityOf(Math.max(-BETA_MAX, Math.min(BETA_MAX, b)));
  };
  const ensureFlight = () => {
    if (!flight) {
      flight = new FlightView(glCanvas);
      flight.resize(W, H, dpr);
    }
    flight.ensure(Math.round(num01('stars')), num01('targetLy'));
    return flight;
  };

  const setView = (v: View) => {
    view = v;
    glCanvas.style.display = v === 'flight' ? 'block' : 'none';
    if (v === 'flight') {
      const f = ensureFlight();
      f.phiTarget = rapidityOf(num01('shipBeta'));
    }
    if (v === 'lightclock') lc.resize(W, H);
    syncCtxPlot();
  };

  const loadScene = (s: Scene) => {
    st.setScene(s);
    animT = 0;
    betaAnim = 0;
    st.now = s.fit[1];
    if (s.id === 'muon') muonMC = runMuonMC(s.muon!.gamma, s.muon!.alt);
    if (P().tick !== s.tick) host.setParam('tick', s.tick, true);
  };

  function runMuonMC(gamma: number, H0: number) {
    const beta = Math.sqrt(1 - 1 / (gamma * gamma));
    const lam = beta * gamma * MUON_TAU_US * C_KM_PER_US; // mean decay length in the lab (km)
    let sd = 99;
    const rnd = () => {
      sd = (sd * 1664525 + 1013904223) >>> 0;
      return (sd + 0.5) / 4294967296;
    };
    const N = 4000;
    const L = new Float64Array(N);
    for (let i = 0; i < N; i++) L[i] = -Math.log(rnd()) * lam;
    const alt: number[] = [], frac: number[] = [];
    for (let k = 0; k <= 30; k++) {
      const h = H0 * (1 - k / 30);
      let c = 0;
      for (let i = 0; i < N; i++) if (L[i] > H0 - h) c++;
      alt.push(h);
      frac.push(c / N);
    }
    return { alt, frac };
  }

  // ───────────────────────────────────────── plots
  const ctxWanted = (): Ctx => {
    if (view === 'flight') return 'flight';
    if (view === 'lightclock') return 'lightclock';
    const id = st.scene?.id;
    return id === 'twins' || id === 'muon' || id === 'velocity' ? id : null;
  };
  function syncCtxPlot() {
    if (!host) return;
    const want = ctxWanted();
    if (want === ctxKind && ctxPlot) return;
    if (ctxPlot) {
      ctxPlot.remove();
      ctxPlot = null;
    }
    ctxKind = want;
    if (!want) return;
    switch (want) {
      case 'twins':
        ctxPlot = host.createPlot({ title: 'Twin ages: proper time vs Earth time', type: 'xy', series: [{ name: 'Earth twin', color: '#67e8f9' }, { name: 'traveller', color: '#facc15' }, { name: 'now', color: 'rgba(255,255,255,0.7)', dashed: true }], xLabel: 'Earth time t (yr)', yLabel: 'τ (yr)', height: 130 });
        break;
      case 'muon':
        ctxPlot = host.createPlot({ title: 'Muon survival vs altitude', type: 'xy', series: [{ name: 'SR: e^(−t/γτ)', color: '#facc15' }, { name: 'no dilation', color: '#f87171', dashed: true }, { name: 'Monte Carlo 4000 μ', color: '#ffffff', points: true }], xLabel: 'altitude (km)', yLabel: 'N/N₀', yMin: 0, yMax: 1.05, height: 130 });
        break;
      case 'velocity':
        ctxPlot = host.createPlot({ title: 'Lab speed of the projectile', type: 'xy', series: [{ name: 'u′ ⊕ v', color: '#facc15' }, { name: 'Galileo u′+v', color: '#f87171', dashed: true }, { name: 'c', color: 'rgba(255,255,255,0.6)', dashed: true }, { name: '', color: '#ffffff' }], xLabel: 'u′ (ship frame, c)', yLabel: 'lab speed (c)', xMin: 0, xMax: 1, yMin: 0, yMax: 2, height: 130 });
        break;
      case 'lightclock':
        ctxPlot = host.createPlot({ title: 'Clock readings vs lab time', type: 'line', series: [{ name: 'clock at rest', color: '#7dd3fc' }, { name: 'moving clock', color: '#facc15' }], xLabel: 'lab time (s)', yLabel: 'reading (s)', maxPoints: 600, height: 120 });
        break;
      case 'flight':
        ctxPlot = host.createPlot({ title: 'What the ship sees vs viewing angle θ′', type: 'xy', series: [{ name: 'log₁₀ D', color: '#facc15' }, { name: 'log₁₀ flux, 5800 K star', color: '#67e8f9' }, { name: 'log₁₀ star density (D²)', color: '#a78bfa', dashed: true }], xLabel: 'θ′ from the direction of motion (°)', yLabel: 'log₁₀', xMin: 0, xMax: 180, height: 130 });
        break;
    }
  }

  function pushPlots() {
    if (!host) return;
    // γ(β) with the current point
    if (gammaPlot) {
      const xs: number[] = [], ys: number[] = [];
      for (let i = 0; i <= 160; i++) {
        const b = (i / 160) * 0.995;
        xs.push(b);
        ys.push(gammaOf(b));
      }
      gammaPlot.setSeries(0, xs, ys);
      const b = Math.min(0.9999, Math.abs(currentBeta()));
      const g = Math.min(gammaOf(b), 10.5);
      gammaPlot.setSeries(1, [b, b, 0], [0, g, g]);
      const mx: number[] = [], my: number[] = [];
      for (let k = 0; k <= 16; k++) {
        const a = (k / 16) * Math.PI * 2;
        mx.push(b + 0.013 * Math.cos(a));
        my.push(g + 0.3 * Math.sin(a));
      }
      gammaPlot.setSeries(2, mx, my);
    }
    if (!ctxPlot) return;
    const s = st.scene;
    switch (ctxKind) {
      case 'twins': {
        if (!s?.twins) break;
        const tw = s.twins;
        ctxPlot.setSeries(0, [0, tw.T], [0, tw.T]);
        const p = tw.away.pts, tau = tw.away.tau!;
        const xs: number[] = [], ys: number[] = [];
        for (let i = 0; i < tau.length; i += Math.max(1, Math.floor(tau.length / 200))) {
          xs.push(p[2 * i]);
          ys.push(tau[i]);
        }
        xs.push(p[p.length - 2]);
        ys.push(tau[tau.length - 1]);
        ctxPlot.setSeries(1, xs, ys);
        const c = st.crossing(tw.home, st.now);
        if (c) ctxPlot.setSeries(2, [c.t, c.t], [0, tw.T]);
        else ctxPlot.setSeries(2, [], []);
        break;
      }
      case 'muon': {
        if (!s?.muon || !muonMC) break;
        const { gamma, alt } = s.muon;
        const xs: number[] = [], y1: number[] = [], y2: number[] = [];
        for (let k = 0; k <= 120; k++) {
          const h = alt * (1 - k / 120);
          xs.push(h);
          y1.push(muonSurvival(gamma, alt - h, true));
          y2.push(muonSurvival(gamma, alt - h, false));
        }
        ctxPlot.setSeries(0, xs, y1);
        ctxPlot.setSeries(1, xs, y2);
        ctxPlot.setSeries(2, muonMC.alt, muonMC.frac);
        break;
      }
      case 'velocity': {
        const v = num01('shipV'), u = num01('projU');
        const xs: number[] = [], y1: number[] = [], y2: number[] = [];
        for (let k = 0; k <= 100; k++) {
          const uu = (k / 100) * 0.999;
          xs.push(uu);
          y1.push(addVelocities(uu, v));
          y2.push(uu + v);
        }
        ctxPlot.setSeries(0, xs, y1);
        ctxPlot.setSeries(1, xs, y2);
        ctxPlot.setSeries(2, [0, 1], [1, 1]);
        const w = addVelocities(u, v);
        ctxPlot.setSeries(3, [u, u, 0], [0, w, w]);
        break;
      }
      case 'flight': {
        if (!flight) break;
        const o = flOpts();
        const b = flight.beta;
        const xs: number[] = [], y1: number[] = [], y2: number[] = [], y3: number[] = [];
        for (let k = 0; k <= 90; k++) {
          const th = (k / 90) * 180;
          const cp = Math.cos((th * Math.PI) / 180);
          const D = dopplerObs(cp, b);
          xs.push(th);
          y1.push(Math.log10(D));
          y2.push(Math.log10(Math.max(1e-30, flight.factor(5800, D, o))));
          y3.push(Math.log10(D * D));
        }
        ctxPlot.setSeries(0, xs, y1);
        ctxPlot.setSeries(1, xs, y2);
        ctxPlot.setSeries(2, xs, y3);
        break;
      }
      default:
        break;
    }
  }

  const currentBeta = () => {
    if (view === 'flight') return flight ? flight.beta : num01('shipBeta');
    if (view === 'lightclock') return Math.tanh(phiE);
    return Math.tanh(st.phiD !== 0 ? st.phiD : st.phiO);
  };

  // ───────────────────────────────────────── pointer
  const onDown = (e: PointerEvent) => {
    canvas.setPointerCapture(e.pointerId);
    const mx = e.offsetX, my = e.offsetY;
    if (e.button === 1 || e.button === 2) {
      if (view === 'spacetime') pan = { x: e.clientX, y: e.clientY };
      else if (view === 'flight') look = { x: e.clientX, y: e.clientY };
      e.preventDefault();
      return;
    }
    if (e.button !== 0) return;
    const tool = host.tool;
    if (view === 'spacetime') {
      if (tool === 'look') pan = { x: e.clientX, y: e.clientY };
      else {
        if (tool === 'boost' && bool('animate')) host.setParam('animate', false);
        st.pointerDown(mx, my, tool as never);
      }
    } else if (view === 'lightclock') {
      boostDrag = { x: e.clientX };
      if (tool !== 'boost') host.setStatus('Light-clock view: drag horizontally to change the speed β (any tool)');
    } else {
      if (tool === 'boost') boostDrag = { x: e.clientX };
      else look = { x: e.clientX, y: e.clientY };
    }
  };
  const onMove = (e: PointerEvent) => {
    const mx = e.offsetX, my = e.offsetY;
    if (pan) {
      st.cam.panPixels(e.clientX - pan.x, e.clientY - pan.y);
      pan = { x: e.clientX, y: e.clientY };
      return;
    }
    if (look && flight) {
      const k = (0.0042 * flOpts().fov) / 100;
      flight.yaw -= (e.clientX - look.x) * k * (flOpts().proj === 'aitoff' ? 2.5 : 1);
      flight.pitch = Math.max(-1.5, Math.min(1.5, flight.pitch + (e.clientY - look.y) * k));
      look = { x: e.clientX, y: e.clientY };
      return;
    }
    if (boostDrag) {
      const dx = e.clientX - boostDrag.x;
      boostDrag = { x: e.clientX };
      if (view === 'flight') {
        ladderOn = false;
        const phi = Math.max(0, Math.min(rapidityOf(0.999), rapidityOf(num01('shipBeta')) + dx * 0.006));
        host.setParam('shipBeta', +Math.tanh(phi).toFixed(4));
      } else nudgeBoost(dx * 0.0045);
      return;
    }
    if (view === 'spacetime') st.pointerMove(mx, my, host.tool as never, e.buttons);
  };
  const onUp = (e: PointerEvent) => {
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    pan = null;
    look = null;
    if (boostDrag) host.setStatus(null);
    boostDrag = null;
    if (view === 'spacetime') st.pointerUp();
  };
  const onLeave = () => st.pointerLeave();
  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    const f = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015));
    if (view === 'spacetime') st.cam.zoomAt(f, e.offsetX, e.offsetY, 2, 5000);
    else if (view === 'flight') host.setParam('fov', Math.max(30, Math.min(170, Math.round(num01('fov') / f))));
  };
  const onCtxMenu = (e: Event) => e.preventDefault();

  function nudgeBoost(dphi: number) {
    if (bool('animate')) host.setParam('animate', false);
    const phi = Math.max(-rapidityOf(BETA_MAX), Math.min(rapidityOf(BETA_MAX), rapidityOf(num01('beta')) + dphi));
    host.setParam('beta', +Math.tanh(phi).toFixed(4));
  }
  st.onBoostDrag = nudgeBoost;

  // ───────────────────────────────────────── the lab
  const lab: Lab = {
    params: [
      { type: 'select', key: 'view', label: 'View', group: 'Frame & scenario', value: 'spacetime', options: [{ value: 'spacetime', label: 'Spacetime (Minkowski) diagram' }, { value: 'lightclock', label: 'Light clocks & length contraction' }, { value: 'flight', label: 'Relativistic flight (starfield)' }] },
      { type: 'range', key: 'beta', label: 'Boost β = v/c', group: 'Frame & scenario', min: -BETA_MAX, max: BETA_MAX, step: 0.001, value: 0, digits: 3, help: 'Velocity of frame S′ relative to the lab S (diagram) — or of the moving clock and train (light-clock view)' },
      { type: 'toggle', key: 'animate', label: 'Animate boost (guided tour / sweep)', group: 'Frame & scenario', value: true, help: 'Plays the preset\'s scripted boosts with captions, or a smooth sweep. Touching β turns it off.' },
      { type: 'toggle', key: 'transform', label: 'Transform the diagram into S′', group: 'Frame & scenario', value: true, help: 'On: every event is Lorentz transformed into S′ (events slide along hyperbolae). Off: the diagram stays in S and the axes of S′ are drawn skewed.' },
      { type: 'range', key: 'twinBeta', label: 'Cruise speed β', group: 'Frame & scenario', min: 0.1, max: 0.995, step: 0.005, value: 0.8, digits: 3, hidden: true },
      { type: 'range', key: 'twinDist', label: 'Distance to the star', group: 'Frame & scenario', min: 1, max: 20, step: 0.5, value: 4, unit: 'ly', hidden: true },
      { type: 'select', key: 'twinAccel', label: 'Turnaround', group: 'Frame & scenario', value: 'instant', hidden: true, options: [{ value: 'instant', label: 'instantaneous (classic)' }, { value: '1g', label: 'constant 1 g acceleration' }, { value: '3g', label: 'constant 3 g acceleration' }] },
      { type: 'range', key: 'shipV', label: 'Ship speed v', group: 'Frame & scenario', min: 0, max: 0.95, step: 0.01, value: 0.6, unit: 'c', hidden: true },
      { type: 'range', key: 'projU', label: 'Projectile speed u′ (ship frame)', group: 'Frame & scenario', min: 0.05, max: 0.99, step: 0.01, value: 0.7, unit: 'c', hidden: true },
      { type: 'range', key: 'stages', label: 'Stages (each fires the next)', group: 'Frame & scenario', min: 1, max: 5, step: 1, value: 1, hidden: true },
      { type: 'range', key: 'muonGamma', label: 'Muon Lorentz factor γ', group: 'Frame & scenario', min: 1.5, max: 60, value: 25, scale: 'log', digits: 3, hidden: true, help: 'γ = E/(m c²); m_μ c² = 105.7 MeV, so γ = 10 is a 1.06 GeV muon' },
      { type: 'range', key: 'muonAlt', label: 'Production altitude', group: 'Frame & scenario', min: 2, max: 20, step: 0.5, value: 15, unit: 'km', hidden: true },

      { type: 'toggle', key: 'cones', label: 'Light cones', group: 'Spacetime diagram', value: true },
      { type: 'toggle', key: 'hyper', label: 'Invariant hyperbolae s² = const', group: 'Spacetime diagram', value: true },
      { type: 'toggle', key: 'simul', label: 'Lines of simultaneity', group: 'Spacetime diagram', value: false },
      { type: 'toggle', key: 'axes2', label: 'Other frame\'s axes & grid (skewed)', group: 'Spacetime diagram', value: true },
      { type: 'toggle', key: 'grid', label: 'Grid', group: 'Spacetime diagram', value: true },
      { type: 'toggle', key: 'nowLine', label: '“Now” line with proper-time readings', group: 'Spacetime diagram', value: true },
      { type: 'range', key: 'tick', label: 'Proper-time tick Δτ', group: 'Spacetime diagram', min: 0.05, max: 50, value: 0.5, scale: 'log', digits: 3, help: 'In the scene\'s clock unit (s, yr, µs, ns). Ticks are spaced equally in proper time along every worldline.' },

      { type: 'range', key: 'shipBeta', label: 'Ship speed β (throttle)', group: 'Relativistic flight', min: 0, max: 0.999, step: 0.001, value: 0.9, digits: 3, help: 'Keys W/S or ↑/↓ also work in the flight view' },
      { type: 'range', key: 'targetLy', label: 'Target distance', group: 'Relativistic flight', min: 1, max: 1000, value: 4.24, scale: 'log', unit: 'ly' },
      { type: 'range', key: 'warp', label: 'Time warp (ship years / s)', group: 'Relativistic flight', min: 0.01, max: 20, value: 0.25, scale: 'log', unit: 'yr/s' },
      { type: 'range', key: 'stars', label: 'Star count', group: 'Relativistic flight', min: 500, max: 40000, value: 9000, scale: 'log', digits: 0, help: 'Plus a Milky-Way haze of 1.6× as many faint stars' },
      { type: 'range', key: 'fov', label: 'Field of view', group: 'Relativistic flight', min: 30, max: 170, step: 1, value: 110, unit: '°' },
      { type: 'select', key: 'proj', label: 'Projection', group: 'Relativistic flight', value: 'persp', options: [{ value: 'persp', label: 'Perspective (cockpit)' }, { value: 'aitoff', label: 'All-sky (Aitoff)' }] },
      { type: 'toggle', key: 'aberr', label: 'Aberration', group: 'Relativistic flight', value: true },
      { type: 'toggle', key: 'doppler', label: 'Doppler colour shift', group: 'Relativistic flight', value: true },
      { type: 'toggle', key: 'head', label: 'Headlight (beaming)', group: 'Relativistic flight', value: true },
      { type: 'select', key: 'beamLaw', label: 'Brightness law', group: 'Relativistic flight', value: 'exact', options: [{ value: 'exact', label: 'exact: F′ν′ = D·Fν(ν′/D)' }, { value: '2', label: 'D² (bolometric flux)' }, { value: '3', label: 'D³' }, { value: '4', label: 'D⁴ (intensity)' }], help: 'Exact point-source law with the blackbody spectrum integrated over the eye\'s response, or a simple power of D' },
      { type: 'toggle', key: 'rings', label: 'Aberration rings (rest-frame 30°…150°)', group: 'Relativistic flight', value: false },
      { type: 'button', key: 'restartTrip', label: 'Restart trip', group: 'Relativistic flight' },
    ],
    tools: [
      { id: 'select', label: 'Select / drag event', icon: icons.hand, hint: 'Click an event to select it (two selections → interval). Drag to move it. Del removes the hovered event.' },
      { id: 'event', label: 'Add event', icon: icons.plus, hint: 'Click to place an event (with its light cone) — drag while placing.' },
      { id: 'worldline', label: 'Draw worldline', icon: icons.brush, hint: 'Press and drag upward. Segments are kept timelike (|dx/dt| < c); proper time is integrated and ticked.' },
      { id: 'pulse', label: 'Light pulse', icon: icons.source, hint: 'Click (on an event or empty space) to emit two light rays at ±45°.' },
      { id: 'measure', label: 'Measure interval', icon: icons.ruler, hint: 'Click two events (or empty spots) → Δt, Δx, s², classification and proper time, in S and S′.' },
      { id: 'boost', label: 'Boost drag', icon: ICON_BOOST, hint: 'Drag horizontally to change β (in the flight view: the throttle).' },
      { id: 'erase', label: 'Erase', icon: icons.eraser, hint: 'Click an event, worldline or light ray to delete it.' },
      { id: 'look', label: 'Pan / look around', icon: icons.eye, hint: 'Diagram: drag to pan (wheel zooms). Flight view: drag to look around, wheel changes the field of view.' },
    ],
    presets: [
      { id: 'boost', label: 'Lorentz boost', description: 'A ring of events, three observers and a light flash swept through boosts: events glide along hyperbolae, light stays at 45°.' },
      { id: 'simultaneity', label: 'Relativity of simultaneity', description: 'Lightning strikes both ends of a moving train — simultaneous on the platform, not on the train.' },
      { id: 'twins', label: 'Twin paradox', description: 'Proper-time ticks, the turnaround, lines of simultaneity and birthday flashes. Adjustable cruise speed.' },
      { id: 'lightclock', label: 'Light-clock time dilation', description: 'Bouncing photons: the moving clock\'s zig-zag is longer, so it ticks slower by γ. Plus a contracted, Doppler-coloured train.' },
      { id: 'barnpole', label: 'Barn–pole paradox', description: 'A 20 m pole in a 12 m barn at γ = 2. Both doors shut together — or not, depending on the frame.' },
      { id: 'velocity', label: 'Velocity addition', description: 'A ship at 0.6c fires a 0.7c projectile: the lab sees 0.915c, not 1.3c. Multi-stage rockets add rapidities.' },
      { id: 'causality', label: 'Causality & light cones', description: 'Absolute future, past and elsewhere. Spacelike events swap time order under boosts; timelike ones never do.' },
      { id: 'muon', label: 'Muon decay', description: 'Cosmic-ray muons with a 1.52 µs half-life reach the ground from 15 km only thanks to time dilation.' },
      { id: 'starfield', label: 'Starfield at 0.9c', description: 'Aberration crowds the stars ahead and Doppler-shifts them blue; behind, the sky reddens and fades.' },
      { id: 'ladder', label: 'Ladder of speeds', description: '0.1c → 0.5c → 0.9c → 0.99c → 0.999c: watch the sky collapse into a blazing forward cone.' },
    ],
    equations: [
      { name: 'Lorentz transformation', tex: "t' = \\gamma\\left(t - \\frac{v x}{c^2}\\right),\\quad x' = \\gamma (x - v t),\\quad \\gamma = \\frac{1}{\\sqrt{1-\\beta^2}}", caption: 'Coordinates of the same event in a frame moving at v = βc. Equivalent to a hyperbolic rotation by the rapidity φ = artanh β.' },
      { name: 'Invariant interval', tex: 's^2 = c^2\\Delta t^2 - \\Delta x^2 = c^2\\Delta t\'^2 - \\Delta x\'^2', caption: 'All observers agree on s². s² > 0 timelike (causal), s² < 0 spacelike (order frame-dependent), s² = 0 lightlike.' },
      { name: 'Proper time', tex: '\\tau = \\int \\sqrt{1 - \\frac{v^2}{c^2}}\\,dt = \\int \\frac{dt}{\\gamma}', caption: 'The time shown by a clock carried along a worldline. The straight (inertial) worldline between two events has the longest proper time.' },
      { name: 'Velocity addition', tex: 'u \\oplus v = \\frac{u+v}{1+uv/c^2} = c\\tanh(\\varphi_u + \\varphi_v)', caption: 'Speeds never exceed c; rapidities simply add.' },
      { name: 'Time dilation & length contraction', tex: '\\Delta t = \\gamma\\,\\Delta\\tau, \\qquad L = \\frac{L_0}{\\gamma}', caption: 'A moving clock runs slow; a moving rod is shorter along its motion.' },
      { name: 'Aberration', tex: "\\cos\\theta' = \\frac{\\cos\\theta + \\beta}{1 + \\beta\\cos\\theta}", caption: 'Directions to the stars crowd toward the direction of motion; the rest-frame 90° circle shrinks to θ′ = arccos β.' },
      { name: 'Doppler shift & beaming', tex: "D = \\frac{\\nu'}{\\nu} = \\frac{1}{\\gamma(1-\\beta\\cos\\theta')},\\quad T' = D\\,T,\\quad F'_{\\nu'} = D\\,F_\\nu(\\nu'/D)", caption: 'A blackbody stays a blackbody at temperature DT; a point source\'s spectral flux follows D·Fν(ν′/D) (bolometric ∝ D²).' },
      { name: 'Muon decay', tex: 'N(t) = N_0\\, e^{-t/(\\gamma\\tau_\\mu)},\\quad \\tau_\\mu = 2.197\\,\\mu s', caption: 'In the lab the muon\'s lifetime is stretched by γ — or, in the muon frame, the atmosphere is contracted by γ.' },
    ],
    about: `<p><b>Special relativity, hands-on.</b> Three instruments share one boost parameter β. The <b>spacetime diagram</b> stores events in the lab frame S (c = 1, ct vertical) and draws them in a frame S′ of rapidity φ = artanh β using the exact Lorentz transformation; animated boosts interpolate in rapidity, so every event glides along its invariant hyperbola. Worldlines are polylines whose segments are forced to be timelike while you draw; proper time is the exact sum of √(Δt² − Δx²) over the inertial segments (curved worldlines such as the 1 g twin are sampled hyperbolic arcs; the polyline error is ~10⁻⁶).</p>
<p>The <b>light-clock view</b> integrates photon phases in the lab frame: the moving photon must travel the hypotenuse, so the moving clock ticks γ times slower. The passing train is drawn contracted to L₀/γ and coloured with the relativistic Doppler factor evaluated at the <i>retarded</i> (light-delayed) position of each slice, using CIE 1931 colour matching; the dashed outline is where the eye actually sees it. The <b>flight view</b> renders ~25 000 GPU point sprites: nearby stars in a periodic 3-D box (true parallax), distant stars and a Milky-Way haze. Each star's direction is aberrated, its blackbody temperature Doppler shifted to T′ = DT, and its visible flux computed from the exact law F′<sub>ν′</sub> = D·F<sub>ν</sub>(ν′/D) integrated against the eye's luminosity curve (switchable to D², D³, D⁴; each effect can be toggled to isolate it).</p>
<p><b>Approximations:</b> one space dimension in the diagram; the train's apparent shape includes light delay only along its length; star spectra are pure blackbodies; the flight ignores the ship's acceleration effects on the view (only its velocity matters for aberration and Doppler).</p>
<ul><li>Twin paradox: set the cruise speed to 0.99 and compare the ages; switch on the 1 g turnaround and watch the simultaneity fan sweep across Earth's worldline.</li>
<li>Pick two events with the Measure tool and drag β: Δt′ and Δx′ change, s² does not. Try a spacelike pair — Δt′ changes sign.</li>
<li>In the flight view, switch off Doppler and headlight to see pure aberration, then use the all-sky projection at 0.99c: the whole sky fits into a 16° cone.</li>
<li>Muons: lower γ to 3 and watch nearly all decay before reaching the ground.</li></ul>`,

    mount(h) {
      host = h;
      accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#facc15';
      glCanvas = document.createElement('canvas');
      glCanvas.style.display = 'none';
      canvas = document.createElement('canvas');
      canvas.style.touchAction = 'none';
      host.container.append(glCanvas, canvas);
      ctx = canvas.getContext('2d')!;
      canvas.addEventListener('pointerdown', onDown);
      canvas.addEventListener('pointermove', onMove);
      canvas.addEventListener('pointerup', onUp);
      canvas.addEventListener('pointercancel', onUp);
      canvas.addEventListener('pointerleave', onLeave);
      canvas.addEventListener('wheel', onWheel, { passive: false });
      canvas.addEventListener('contextmenu', onCtxMenu);
      st.toast = (m) => host.toast(m);
      gammaPlot = host.createPlot({ title: 'Lorentz factor γ(β)', type: 'xy', series: [{ name: 'γ = 1/√(1−β²)', color: '#facc15' }, { name: 'current β', color: 'rgba(255,255,255,0.65)', dashed: true }, { name: '', color: '#ffffff' }], xLabel: 'β = v/c', yLabel: 'γ', xMin: 0, xMax: 1, yMin: 0, yMax: 10, height: 120 });
      lastReal = performance.now();
    },
    unmount() {
      canvas.removeEventListener('pointerdown', onDown);
      canvas.removeEventListener('pointermove', onMove);
      canvas.removeEventListener('pointerup', onUp);
      canvas.removeEventListener('pointercancel', onUp);
      canvas.removeEventListener('pointerleave', onLeave);
      canvas.removeEventListener('wheel', onWheel);
      canvas.removeEventListener('contextmenu', onCtxMenu);
      flight?.dispose();
      flight = null;
    },
    resize(w, h, d) {
      W = Math.max(1, w);
      H = Math.max(1, h);
      dpr = d;
      canvas.width = Math.max(1, Math.round(W * d));
      canvas.height = Math.max(1, Math.round(H * d));
      st.resize(W, H);
      lc.resize(W, H);
      flight?.resize(W, H, d);
    },
    update(dt) {
      const s = st.scene;
      // scripted / swept boosts
      if (view === 'spacetime' && s && bool('animate')) {
        animT += dt;
        if (s.sweep) {
          betaAnim = Math.tanh(rapidityOf(s.sweep.amp) * Math.sin((2 * Math.PI * animT) / s.sweep.period));
        } else if (s.script) {
          const tt = animT % s.script.period;
          let key = s.script.keys[0];
          for (const k of s.script.keys) if (k.at <= tt) key = k;
          betaAnim = key.beta;
          caption = key.caption;
        }
        uiTimer += dt;
        if (uiTimer > 0.08) {
          uiTimer = 0;
          host.setParam('beta', +betaAnim.toFixed(3), true);
        }
      }
      if (view === 'spacetime') st.update(dt);
      if (view === 'lightclock') {
        lc.beta = Math.tanh(phiE);
        lc.update(dt);
        lcPlotTimer += dt;
        if (lcPlotTimer > 0.1 && ctxPlot && ctxKind === 'lightclock') {
          lcPlotTimer = 0;
          ctxPlot.push(lc.t, [lc.t, lc.tauM]);
        }
      }
      if (view === 'flight' && flight) {
        if (ladderOn) {
          ladderT += dt;
          const i = Math.min(LADDER.length - 1, Math.floor(ladderT / LADDER_DWELL) % (LADDER.length + 1));
          const b = LADDER[i];
          if (Math.abs(num01('shipBeta') - b) > 1e-9) host.setParam('shipBeta', b, true);
          flight.phiTarget = rapidityOf(b);
          if (ladderT > LADDER_DWELL * (LADDER.length + 1)) ladderT = 0;
        }
        flight.update(dt, num01('warp'), num01('targetLy'));
      }
      plotTimer += dt;
      if (plotTimer > 0.15) {
        plotTimer = 0;
        pushPlots();
      }
    },
    render() {
      const nowR = performance.now();
      const rdt = Math.min(0.1, Math.max(0, (nowR - lastReal) / 1000));
      lastReal = nowR;
      // boost easing in real time (works while paused, too)
      const s = st.scene;
      const tphi = targetPhi();
      const sweeping = bool('animate') && view === 'spacetime' && !!s?.sweep;
      const k = sweeping ? 1 : 1 - Math.exp(-rdt * (bool('animate') ? 2.4 : 6));
      phiE += (tphi - phiE) * k;
      const transformed = bool('transform');
      const dTarget = transformed ? tphi : 0, oTarget = transformed ? 0 : tphi;
      st.phiD += (dTarget - st.phiD) * k;
      st.phiO += (oTarget - st.phiO) * k;
      if (!host) return;
      try {
        if (view === 'spacetime') {
          st.render(ctx, dpr, stOpts(), accent);
          drawSpacetimeHud();
        } else if (view === 'lightclock') {
          lc.render(ctx, dpr, accent);
        } else {
          const f = ensureFlight();
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, W, H);
          const o = flOpts();
          f.render(o, f.hasGL ? null : ctx);
          let cap: string | null = null;
          if (ladderOn) {
            const b = f.beta;
            cap = `β = ${b.toFixed(b > 0.99 ? 3 : 2)}  ·  γ = ${gammaOf(b).toFixed(2)}  ·  the forward half of the sky now fills a ${((2 * Math.acos(b) * 180) / Math.PI).toFixed(0)}° cone`;
          }
          f.drawOverlay(ctx, o, accent, cap);
        }
      } catch (err) {
        console.error(err);
      }
    },
    onParam(key: string, v: ParamValue) {
      switch (key) {
        case 'view':
          setView(v as View);
          break;
        case 'beta':
          if (bool('animate')) host.setParam('animate', false, true);
          break;
        case 'animate':
          if (v) animT = 0;
          break;
        case 'twinBeta':
        case 'twinDist':
        case 'twinAccel':
        case 'shipV':
        case 'projU':
        case 'stages':
        case 'muonGamma':
        case 'muonAlt': {
          const cfg = PRESETS[presetId];
          if (cfg?.scene && cfg.ctxParams?.includes(key)) {
            loadScene(cfg.scene());
            pushPlots();
          }
          break;
        }
        case 'shipBeta':
          ladderOn = false;
          if (flight) flight.phiTarget = rapidityOf(v as number);
          break;
        case 'targetLy':
          if (flight) {
            flight.setTarget(v as number);
            if (flight.arrived && flight.dist < (v as number)) flight.arrived = null;
          }
          break;
        case 'stars':
          if (flight && view === 'flight') flight.ensure(Math.round(v as number), num01('targetLy'));
          break;
        case 'restartTrip':
          flight?.resetTrip();
          break;
        default:
          break;
      }
    },
    onTool(id) {
      host.setStatus(null);
      if (view === 'flight' && id !== 'boost' && id !== 'look') host.setStatus('Flight view: drag to look around · Boost tool drag = throttle · W/S or ↑/↓ throttle · wheel = field of view');
    },
    loadPreset(id) {
      const cfg = PRESETS[id] ?? PRESETS.boost;
      presetId = PRESETS[id] ? id : 'boost';
      pan = look = boostDrag = null;
      for (const k of CTX_PARAMS) host.setParamVisible(k, !!cfg.ctxParams?.includes(k));
      host.setParam('beta', 0, true);
      host.setParam('transform', true, true);
      phiE = 0;
      st.phiD = 0;
      st.phiO = 0;
      ladderOn = false;
      if (cfg.scene) {
        host.setParam('animate', cfg.animate ?? false, true);
        if (cfg.diag) for (const [k, val] of Object.entries(cfg.diag)) host.setParam(k, val, true);
        loadScene(cfg.scene());
        caption = st.scene.caption;
        if (id === 'muon' || id === 'twins') host.setParam('tick', st.scene.tick, true);
      }
      if (id === 'lightclock') {
        host.setParam('beta', 0.6, true);
        host.setParam('animate', false, true);
        phiE = rapidityOf(0.6);
        lc.reset();
      }
      if (id === 'starfield' || id === 'ladder') {
        const f = (() => {
          host.setParam('view', 'flight', true);
          view = 'flight';
          return ensureFlight();
        })();
        f.resetTrip();
        f.yaw = 0;
        f.pitch = 0;
        host.setParam('proj', 'persp', true);
        host.setParam('aberr', true, true);
        host.setParam('doppler', true, true);
        host.setParam('head', true, true);
        host.setParam('beamLaw', 'exact', true);
        if (id === 'starfield') {
          host.setParam('shipBeta', 0.9, true);
          host.setParam('fov', 110, true);
          host.setParam('rings', false, true);
          f.phi = f.phiTarget = rapidityOf(0.9);
        } else {
          host.setParam('shipBeta', LADDER[0], true);
          host.setParam('fov', 120, true);
          host.setParam('rings', true, true);
          f.phi = 0;
          f.phiTarget = rapidityOf(LADDER[0]);
          ladderOn = true;
          ladderT = 0;
        }
      }
      host.setParam('view', cfg.view, true);
      setView(cfg.view);
      pushPlots();
    },
    reset() {
      lab.loadPreset(presetId);
    },
    readouts(): Readout[] {
      if (!host) return [];
      if (view === 'flight') {
        const f = flight;
        const b = f ? f.beta : num01('shipBeta');
        const g = gammaOf(b);
        const out: Readout[] = [
          { label: 'β ship', value: b.toFixed(b > 0.99 ? 4 : 3), color: accent },
          { label: 'γ', value: fmt(g) },
          { label: 'rapidity φ', value: fmt(Math.atanh(Math.min(b, 0.99999999))) },
          { label: 'D ahead / behind', value: `${fmt(dopplerObs(1, b), 3)} / ${fmt(dopplerObs(-1, b), 3)}` },
          { label: 'rest 90° seen at', value: ((Math.acos(b) * 180) / Math.PI).toFixed(1), unit: '°' },
          { label: 'Ship clock τ', value: f ? fmt(f.arrived ? f.arrived.tau : f.tau) : '0', unit: 'yr', color: accent },
          { label: 'Earth clock t', value: f ? fmt(f.arrived ? f.arrived.t : f.tE) : '0', unit: 'yr', color: '#7dd3fc' },
          { label: 'Distance left', value: f ? fmt(Math.max(0, num01('targetLy') - f.dist)) : '—', unit: 'ly' },
        ];
        return out;
      }
      if (view === 'lightclock') {
        const b = Math.tanh(phiE), g = gammaOf(b);
        const Dh = Math.sqrt((1 + Math.abs(b)) / (1 - Math.abs(b)));
        return [
          { label: 'β', value: b.toFixed(3), color: accent },
          { label: 'γ (time dilation)', value: fmt(g, 5) },
          { label: 'rapidity φ', value: fmt(Math.atanh(b)) },
          { label: 'Ticks: rest / moving', value: `${lc.ticksS} / ${lc.ticksM}` },
          { label: 't / τ measured', value: lc.tauM > 0.5 ? fmt(lc.t / lc.tauM, 5) : '—' },
          { label: 'L / L₀ = 1/γ', value: fmt(1 / g, 4) },
          { label: 'D approaching', value: fmt(Dh, 4), color: '#93c5fd' },
          { label: 'D receding', value: fmt(1 / Dh, 4), color: '#fca5a5' },
        ];
      }
      const s = st.scene;
      if (!s) return [];
      const phi = bool('transform') ? st.phiD : st.phiO;
      const b = Math.tanh(phi), g = Math.cosh(phi);
      const out: Readout[] = [
        { label: 'β of S′', value: (b >= 0 ? '+' : '') + b.toFixed(3), color: accent },
        { label: 'γ (time dilation)', value: fmt(g, 5) },
        { label: 'rapidity φ', value: fmt(phi, 4) },
      ];
      const u = s.units;
      const iv = st.intervalData(phi);
      if (s.twins) {
        out.push({ label: 'Earth twin ages', value: fmt(s.twins.T * u.tPer), unit: u.time, color: '#67e8f9' });
        out.push({ label: 'Traveller ages', value: fmt(s.twins.tau * u.tPer), unit: u.time, color: '#facc15' });
        out.push({ label: 'Age difference', value: fmt((s.twins.T - s.twins.tau) * u.tPer), unit: u.time });
      } else if (s.muon) {
        const m = s.muon;
        out.push({ label: 'Reach ground (sim)', value: `${m.survivedSim}/${m.total}`, color: '#86efac' });
        out.push({ label: 'SR prediction', value: (muonSurvival(m.gamma, m.alt) * 100).toFixed(1), unit: '%' });
        out.push({ label: 'Without dilation', value: fmt(muonSurvival(m.gamma, m.alt, false) * 100, 3), unit: '%', color: '#f87171' });
        out.push({ label: 'Half-life (rest / lab)', value: `${MUON_HALF_LIFE_US.toFixed(3)} / ${fmt(MUON_HALF_LIFE_US * m.gamma, 3)}`, unit: 'µs' });
      } else if (s.velocity) {
        out.push({ label: 'u′ ⊕ v (lab)', value: s.velocity.w.toFixed(5), unit: 'c', color: '#facc15' });
        out.push({ label: 'Galileo u′ + v', value: (s.velocity.u + s.velocity.v).toFixed(3), unit: 'c', color: '#f87171' });
      } else {
        out.push({ label: 'Length contraction 1/γ', value: fmt(1 / g, 4) });
        out.push({ label: 'Doppler √((1+β)/(1−β))', value: fmt(Math.exp(phi), 4) });
      }
      if (iv) {
        out.push({ label: 's² in S / S′', value: `${num(iv.s2, 4)} / ${num(iv.s2p, 4)}`, unit: `${u.len}²` });
        out.push({ label: 'Δt′, Δx′', value: `${num(iv.dtp * u.tPer, 3)} ${u.time}, ${num(iv.dxp, 3)}`, unit: u.len });
        if (iv.cls === 'timelike') out.push({ label: 'proper time τ_AB', value: fmt(Math.sqrt(iv.s2) * u.tPer, 5), unit: u.time, color: '#facc15' });
        else out.push({ label: 'class', value: iv.cls === 'spacelike' ? `spacelike, L₀ = ${fmt(Math.sqrt(-iv.s2), 4)} ${u.len}` : 'lightlike', color: iv.cls === 'spacelike' ? '#a78bfa' : '#ffffff' });
      }
      return out.slice(0, 9);
    },
    clock() {
      if (!host) return '';
      if (view === 'flight' && flight) return `τ ship = ${flight.tau.toFixed(2)} yr · t Earth = ${flight.tE.toFixed(2)} yr`;
      if (view === 'lightclock') return `t = ${lc.t.toFixed(2)} s · τ moving = ${lc.tauM.toFixed(2)} s`;
      const s = st.scene;
      if (!s) return '';
      const pm = bool('transform') && Math.abs(st.phiD) > 1e-4 ? '′' : '';
      return `now: ct${pm} = ${(st.now * s.units.tPer).toFixed(2)} ${s.units.time}`;
    },
    onKey(e) {
      if (view === 'flight') {
        const k = e.key.toLowerCase();
        if (k === 'w' || e.key === 'ArrowUp' || k === 's' || e.key === 'ArrowDown') {
          ladderOn = false;
          const up = k === 'w' || e.key === 'ArrowUp';
          const phi = Math.max(0, Math.min(rapidityOf(0.999), rapidityOf(num01('shipBeta')) + (up ? 0.12 : -0.12)));
          host.setParam('shipBeta', +Math.tanh(phi).toFixed(4));
          e.preventDefault();
          return true;
        }
        if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && flight) {
          flight.yaw += e.key === 'ArrowLeft' ? -0.08 : 0.08;
          e.preventDefault();
          return true;
        }
        return false;
      }
      if (view === 'spacetime') {
        if (e.key === 'Delete' || e.key === 'Backspace') {
          if (st.deleteSelected()) {
            e.preventDefault();
            return true;
          }
        }
        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
          nudgeBoost(e.key === 'ArrowLeft' ? -0.05 : 0.05);
          e.preventDefault();
          return true;
        }
      }
      return false;
    },
  };

  // ───────────────────────────────────────── on-canvas HUD for the diagram
  function drawSpacetimeHud() {
    const s = st.scene;
    if (!s) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const transformed = bool('transform');
    const phiShow = transformed ? st.phiD : st.phiO;
    const b = Math.tanh(phiShow), g = Math.cosh(phiShow);
    const MONO = '"JetBrains Mono", ui-monospace, monospace';
    const SANS = 'Inter, system-ui, sans-serif';
    // frame badge + caption (top-left)
    const x0 = 76;
    let y = 84;
    ctx.font = `600 12px ${SANS}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const badge = transformed
      ? Math.abs(phiShow) < 1e-4
        ? 'Lab frame S'
        : `Frame S′ — moving at β = ${b >= 0 ? '+' : ''}${b.toFixed(3)} relative to the lab S   (γ = ${g.toFixed(3)})`
      : `Lab frame S — skewed axes: S′ at β = ${b >= 0 ? '+' : ''}${b.toFixed(3)}`;
    const maxW = Math.max(220, Math.min(620, W - 330));
    const cap = bool('animate') && s.script ? caption : s.caption;
    ctx.font = `12px ${SANS}`;
    const lines = wrap(cap, maxW - 24);
    ctx.font = `600 12px ${SANS}`;
    const bw = Math.min(maxW, Math.max(ctx.measureText(badge).width + 24, ...lines.map((l) => ctx.measureText(l).width + 24)));
    const bh = 26 + lines.length * 16 + 6;
    ctx.fillStyle = 'rgba(8,10,16,0.72)';
    ctx.strokeStyle = 'rgba(250,204,21,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x0, y - 14, bw, bh, 8);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = accent;
    ctx.fillText(badge, x0 + 12, y);
    ctx.font = `12px ${SANS}`;
    ctx.fillStyle = 'rgba(225,232,248,0.85)';
    lines.forEach((l, i) => ctx.fillText(l, x0 + 12, y + 20 + i * 16));
    y += bh;
    // interval panel (bottom-left)
    const iv = st.intervalData(phiShow);
    if (iv) {
      const u = s.units;
      const pw = 330, ph = 128;
      const px = 76, py = H - ph - 72;
      ctx.fillStyle = 'rgba(8,10,16,0.8)';
      ctx.strokeStyle = 'rgba(250,204,21,0.28)';
      ctx.beginPath();
      ctx.roundRect(px, py, pw, ph, 8);
      ctx.fill();
      ctx.stroke();
      ctx.font = `600 10px ${SANS}`;
      ctx.fillStyle = 'rgba(250,204,21,0.8)';
      ctx.textBaseline = 'alphabetic';
      ctx.fillText(`I N T E R V A L   ${(st.selA?.label || 'A').split(' ')[0]} → ${(st.selB?.label || 'B').split(' ')[0]}`, px + 12, py + 18);
      ctx.font = `10.5px ${MONO}`;
      const c1 = px + 104, c2 = px + 214;
      ctx.fillStyle = 'rgba(200,210,235,0.55)';
      ctx.fillText('lab S', c1, py + 36);
      ctx.fillText(Math.abs(phiShow) < 1e-4 ? 'S′ (β = 0)' : `S′ (β ${b >= 0 ? '+' : ''}${b.toFixed(2)})`, c2, py + 36);
      const row = (lab: string, a: string, bb: string, yy: number, col = 'rgba(230,236,250,0.9)') => {
        ctx.fillStyle = 'rgba(200,210,235,0.7)';
        ctx.fillText(lab, px + 12, yy);
        ctx.fillStyle = col;
        ctx.fillText(a, c1, yy);
        ctx.fillText(bb, c2, yy);
      };
      row(`Δt (${u.time})`, num(iv.dt * u.tPer), num(iv.dtp * u.tPer), py + 54);
      row(`Δx (${u.len})`, num(iv.dx), num(iv.dxp), py + 70);
      row(`s² (${u.len}²)`, num(iv.s2, 4), num(iv.s2p, 4), py + 86, '#facc15');
      const col = iv.cls === 'timelike' ? '#facc15' : iv.cls === 'spacelike' ? '#a78bfa' : '#ffffff';
      ctx.fillStyle = col;
      const extra = iv.cls === 'timelike' ? `proper time τ = ${num(Math.sqrt(iv.s2) * u.tPer, 4)} ${u.time}` : iv.cls === 'spacelike' ? `proper length = ${num(Math.sqrt(-iv.s2), 4)} ${u.len}` : 'connected by a light ray';
      ctx.fillText(`${iv.cls.toUpperCase()} · ${extra}`, px + 12, py + 106);
      ctx.fillStyle = 'rgba(200,210,235,0.5)';
      ctx.font = `9.5px ${MONO}`;
      const drift = Math.abs(iv.s2p - iv.s2);
      ctx.fillText(`invariance |Δs²| = ${drift.toExponential(1)}${iv.cls === 'spacelike' && Math.sign(iv.dt) !== Math.sign(iv.dtp) && Math.abs(iv.dtp) > 1e-9 ? '   · time order reversed!' : ''}`, px + 12, py + 121);
    }
    // causality: order flips of the coloured events relative to O
    if (s.causal) {
      const O = s.causal;
      const ch = Math.cosh(phiShow), sh = Math.sinh(phiShow);
      ctx.font = `10px ${MONO}`;
      ctx.textBaseline = 'middle';
      for (const e of s.events) {
        if (e === O) continue;
        const dt = e.t - O.t, dx = e.x - O.x;
        const dtp = ch * dt - sh * dx;
        const s2 = dt * dt - dx * dx;
        if (s2 >= -1e-9) continue;
        const flipped = Math.sign(dtp) !== Math.sign(dt) && Math.abs(dtp) > 1e-6;
        const tP = transformed ? st.dT(e.t, e.x) : e.t, xP = transformed ? st.dX(e.t, e.x) : e.x;
        const [sx, sy] = st.cam.toScreen(xP, tP);
        ctx.fillStyle = flipped ? '#fb7185' : 'rgba(167,139,250,0.75)';
        ctx.textAlign = 'left';
        ctx.fillText(flipped ? `${dtp > 0 ? 'after' : 'before'} O now — order flipped!` : `${dtp > 0 ? 'after' : 'before'} O (Δt′ = ${num(dtp, 2)})`, sx + 10, sy + 13);
      }
    }
  }

  function wrap(text: string, maxW: number): string[] {
    if (!text) return [];
    const words = text.split(' ');
    const out: string[] = [];
    let cur = '';
    for (const w of words) {
      const t = cur ? cur + ' ' + w : w;
      if (ctx.measureText(t).width > maxW && cur) {
        out.push(cur);
        cur = w;
      } else cur = t;
    }
    if (cur) out.push(cur);
    return out.slice(0, 4);
  }

  return lab;
}
