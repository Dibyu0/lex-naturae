/**
 * Spacetime scene model + the curated preset scenes. Pure data, no DOM.
 * All coordinates are lab-frame (S) events (t, x) with t ≡ ct (same length unit as x).
 */
import { addVelocities, gammaOf, MUON_TAU_US, C_KM_PER_US, properTimes, rapidityOf, twinTrip, LY_PER_YR2_PER_G } from './engine';

export interface Units {
  /** length unit (x and ct) */
  len: string;
  /** time unit used for clocks */
  time: string;
  /** clock time per unit of ct (1 for ls/s, ly/yr; 3.33564 for km→µs, m→ns) */
  tPer: number;
}

export interface Ev {
  t: number;
  x: number;
  label: string;
  color: string;
  cone?: boolean;
  hyper?: boolean;
  simul?: boolean;
  kind?: 'dot' | 'burst' | 'strike' | 'hit' | 'small';
  /** extra line under the label */
  note?: string;
}

export interface WL {
  pts: number[];
  color: string;
  label?: string;
  ticks?: boolean;
  width?: number;
  /** show the moving "now" marker with its proper-time reading */
  marker?: boolean;
  /** draw this worldline's lines of simultaneity (at each tick) back to x = fanTo */
  fan?: boolean;
  dashed?: boolean;
  /** not a physical worldline (e.g. Galilean prediction) — no timelike constraint, no ticks */
  ghost?: boolean;
  /** dim thin rendering */
  faint?: boolean;
  /** cumulative proper time per vertex (filled by finalize) */
  tau?: Float64Array;
  /** where to put the label */
  labelAt?: 'end' | 'start';
}

export interface Ray {
  /** linked origin event (follows it when dragged) or a fixed origin */
  ev?: Ev;
  t: number;
  x: number;
  dir: 1 | -1;
  /** coordinate length (Infinity: to the edge of the view) */
  len: number;
  color: string;
  faint?: boolean;
}

export interface Band {
  a: WL;
  b: WL;
  color: string;
  label?: string;
}

export interface ScriptKey {
  at: number;
  beta: number;
  caption: string;
}

export interface Scene {
  id: string;
  title: string;
  units: Units;
  events: Ev[];
  wls: WL[];
  rays: Ray[];
  bands: Band[];
  /** world rectangle to frame: x0, t0, x1, t1 */
  fit: [number, number, number, number];
  /** default proper-time tick spacing (scene clock units) */
  tick: number;
  caption: string;
  script?: { keys: ScriptKey[]; period: number };
  sweep?: { amp: number; period: number };
  /** colour the causal regions of this event */
  causal?: Ev;
  /** speed of the "now" line, in length units per second of sim time */
  nowRate: number;
  /** x position simultaneity fans connect to (twins: Earth) */
  fanTo?: number;
  /** pre-selected pair for the interval panel */
  selA?: Ev;
  selB?: Ev;
  /** worldlines whose final proper times are reported (twins) */
  twins?: { home: WL; away: WL; T: number; tau: number };
  muon?: { gamma: number; alt: number; survivedSim: number; total: number };
  velocity?: { v: number; u: number; w: number; stages: number[] };
  /** suggested β for the "jump to the interesting frame" */
  frameBeta?: number;
}

export const PAL = {
  gold: '#facc15',
  amber: '#fbbf24',
  cyan: '#67e8f9',
  sky: '#7dd3fc',
  rose: '#fb7185',
  violet: '#a78bfa',
  green: '#86efac',
  orange: '#fb923c',
  white: '#f8fafc',
  red: '#f87171',
};
export const CYCLE = [PAL.cyan, PAL.rose, PAL.green, PAL.violet, PAL.orange, PAL.sky, PAL.amber];

export function finalize(w: WL): WL {
  w.tau = properTimes(w.pts);
  return w;
}

function line(t0: number, x0: number, beta: number, t1: number): number[] {
  return [t0, x0, t1, x0 + beta * (t1 - t0)];
}

function emptyScene(id: string, title: string, units: Units): Scene {
  return { id, title, units, events: [], wls: [], rays: [], bands: [], fit: [-5, -4, 5, 5], tick: 1, caption: '', nowRate: 0.8 };
}

const LS: Units = { len: 'ls', time: 's', tPer: 1 };

export interface ScenarioParams {
  twinBeta: number;
  twinDist: number;
  twinAccel: string;
  shipV: number;
  projU: number;
  stages: number;
  muonGamma: number;
  muonAlt: number;
}

// ─────────────────────────────────────────────── 1. opening scene
export function sceneBoost(): Scene {
  const s = emptyScene('boost', 'Lorentz boost', LS);
  s.fit = [-6.2, -4.6, 6.2, 6.2];
  s.tick = 0.5;
  s.nowRate = 0.9;
  s.caption = 'A boost is a hyperbolic rotation: every event slides along its hyperbola t² − x² = const, the light cone stays at 45°.';
  s.sweep = { amp: 0.8, period: 16 };
  const O: Ev = { t: 0, x: 0, label: 'O', color: PAL.gold, cone: true };
  s.events.push(O);
  // a ring of events — a Lorentz boost squeezes it along the light-cone diagonals
  const N = 18;
  for (let i = 0; i < N; i++) {
    const a = (i / N) * Math.PI * 2 + 0.11;
    const hue = i / N;
    const col = `hsl(${Math.round(40 + 260 * hue)}, 90%, 68%)`;
    s.events.push({ t: 3.1 * Math.sin(a), x: 3.1 * Math.cos(a), label: '', color: col, kind: 'small', hyper: i % 3 === 0 });
  }
  const P: Ev = { t: 4.6, x: -1.4, label: 'P', color: PAL.cyan, cone: true, hyper: true };
  const Q: Ev = { t: 1.9, x: 1.3, label: 'Q', color: PAL.rose, hyper: true };
  const R: Ev = { t: -2.2, x: 4.6, label: 'R', color: PAL.violet, hyper: true };
  s.events.push(P, Q, R);
  s.selA = O;
  s.selB = P;
  s.wls.push(finalize({ pts: line(-4.4, 0, 0, 6), color: PAL.gold, label: 'observer at rest', ticks: true, marker: true }));
  s.wls.push(finalize({ pts: line(-4.4, -4.4 * 0.55, 0.55, 6), color: PAL.cyan, label: 'β = 0.55', ticks: true, marker: true }));
  s.wls.push(finalize({ pts: line(-4.4, 4.4 * 0.8, -0.8, 6), color: PAL.rose, label: 'β = −0.80', ticks: true, marker: true }));
  s.rays.push({ ev: O, t: 0, x: 0, dir: 1, len: Infinity, color: PAL.amber }, { ev: O, t: 0, x: 0, dir: -1, len: Infinity, color: PAL.amber });
  return s;
}

// ─────────────────────────────────────────────── 2. relativity of simultaneity
export function sceneSimultaneity(): Scene {
  const s = emptyScene('simultaneity', 'Lightning and the train', LS);
  const b = 0.6, L = 1.6;
  s.fit = [-4.6, -1.6, 6.2, 5.6];
  s.tick = 0.5;
  s.nowRate = 0.6;
  s.frameBeta = b;
  s.caption = 'Two bolts hit the ends of a moving train. Simultaneous on the platform — not on the train.';
  const rear = finalize({ pts: line(-1.5, -L - 1.5 * b, b, 5.5), color: PAL.gold, label: 'train rear', faint: true });
  const front = finalize({ pts: line(-1.5, L - 1.5 * b, b, 5.5), color: PAL.gold, label: 'train front', faint: true });
  const mid = finalize({ pts: line(-1.5, -1.5 * b, b, 5.5), color: PAL.cyan, label: 'passenger M′', ticks: true, marker: true });
  const M = finalize({ pts: line(-1.5, 0, 0, 5.5), color: PAL.rose, label: 'platform M', ticks: true, marker: true });
  s.wls.push(rear, front, mid, M);
  s.bands.push({ a: rear, b: front, color: 'rgba(250,204,21,0.07)', label: 'train' });
  const A: Ev = { t: 0, x: -L, label: 'A  bolt at rear', color: PAL.white, kind: 'strike', simul: true, cone: true };
  const B: Ev = { t: 0, x: L, label: 'B  bolt at front', color: PAL.white, kind: 'strike', simul: true, cone: true };
  s.events.push(A, B);
  s.rays.push({ ev: A, t: 0, x: -L, dir: 1, len: 5.4, color: PAL.amber }, { ev: B, t: 0, x: L, dir: -1, len: 5.4, color: PAL.amber });
  s.rays.push({ ev: A, t: 0, x: -L, dir: -1, len: 2.2, color: PAL.amber, faint: true }, { ev: B, t: 0, x: L, dir: 1, len: 2.2, color: PAL.amber, faint: true });
  s.events.push({ t: L, x: 0, label: 'M sees both', color: PAL.rose, kind: 'hit' });
  s.events.push({ t: L / (1 + b), x: (b * L) / (1 + b), label: 'M′ sees B', color: PAL.cyan, kind: 'hit' });
  s.events.push({ t: L / (1 - b), x: (b * L) / (1 - b), label: 'M′ sees A', color: PAL.cyan, kind: 'hit' });
  s.selA = A;
  s.selB = B;
  s.script = {
    period: 22,
    keys: [
      { at: 0, beta: 0, caption: 'Platform frame S: both bolts strike at t = 0 — simultaneous. Their flashes reach M (midway) together.' },
      { at: 7, beta: b, caption: 'Train frame S′ (β = 0.6): bolt B at the front struck first, Δt′ = −γβΔx/c. The passenger M′ sees B first.' },
      { at: 15, beta: 0, caption: 'Both frames agree on what each observer sees; they disagree on which distant events are “now”.' },
    ],
  };
  return s;
}

// ─────────────────────────────────────────────── 3. twin paradox
export function sceneTwins(p: ScenarioParams): Scene {
  const s = emptyScene('twins', 'Twin paradox', { len: 'ly', time: 'yr', tPer: 1 });
  const a = p.twinAccel === 'instant' ? Infinity : p.twinAccel === '3g' ? 3 * LY_PER_YR2_PER_G : LY_PER_YR2_PER_G;
  const D = p.twinDist;
  const trip = twinTrip(p.twinBeta, D, a);
  const T = trip.T;
  s.fit = [-0.35 * D - 1.2, -0.8, D + 1.6, T + 0.9];
  s.tick = T > 30 ? 2 : 1;
  s.nowRate = Math.max(0.6, T / 14);
  s.fanTo = 0;
  const bc = Math.tanh(trip.phiC);
  s.frameBeta = bc;
  s.caption = `The travelling twin cruises at ${bc.toFixed(3)}c to a star ${D} ly away and back. Ticks: one per ${s.tick === 1 ? 'year' : s.tick + ' years'} of proper time.`;
  const home = finalize({ pts: [0, 0, T, 0], color: PAL.cyan, label: 'Earth twin', ticks: true, marker: true });
  const away = finalize({ pts: trip.pts, color: PAL.gold, label: 'travelling twin', ticks: true, marker: true, fan: true });
  const star = finalize({ pts: [-0.6, D, T + 0.6, D], color: PAL.violet, label: 'star', faint: true });
  s.wls.push(star, home, away);
  const tau = away.tau![away.tau!.length - 1];
  const apexT = trip.pts[2 * trip.apex], apexX = trip.pts[2 * trip.apex + 1];
  s.events.push({ t: 0, x: 0, label: 'departure', color: PAL.white });
  s.events.push({ t: apexT, x: apexX, label: 'turnaround', color: PAL.gold, cone: true });
  s.events.push({ t: T, x: 0, label: 'reunion', color: PAL.white, note: `Earth ${T.toFixed(2)} yr · traveller ${tau.toFixed(2)} yr` });
  // yearly birthday flashes from Earth to the traveller (light rays clipped at the worldline)
  const tp = trip.pts;
  for (let k = 1; k < T; k++) {
    // find where x = t − k meets the traveller
    let hit = -1;
    for (let i = 1; i < tp.length / 2; i++) {
      const f0 = tp[2 * i - 1] - (tp[2 * i - 2] - k), f1 = tp[2 * i + 1] - (tp[2 * i] - k);
      if (f0 > 0 && f1 <= 0) {
        const u = f0 / (f0 - f1);
        hit = tp[2 * i - 2] + u * (tp[2 * i] - tp[2 * i - 2]);
        break;
      }
    }
    if (hit > k) s.rays.push({ t: k, x: 0, dir: 1, len: hit - k, color: PAL.cyan, faint: true });
  }
  s.twins = { home, away, T, tau };
  s.selA = s.events[0];
  s.selB = s.events[2];
  s.script = {
    period: 27,
    keys: [
      { at: 0, beta: 0, caption: `Earth frame: the traveller's clock runs slow by γ = ${gammaOf(bc).toFixed(3)} on both legs → ${tau.toFixed(2)} yr vs ${T.toFixed(2)} yr.` },
      { at: 8, beta: bc, caption: 'Outbound frame: now Earth\'s clock runs slow… but this frame is not the traveller\'s frame on the way back.' },
      { at: 15, beta: -bc, caption: 'Inbound frame: the turnaround swings the traveller\'s lines of simultaneity — Earth\'s clock “jumps” ahead.' },
      { at: 22, beta: 0, caption: 'Every frame computes the same proper times: the bent worldline is shorter. The straight one is the longest.' },
    ],
  };
  return s;
}

// ─────────────────────────────────────────────── 5. barn–pole
export function sceneBarnPole(): Scene {
  const s = emptyScene('barnpole', 'Barn–pole paradox', { len: 'm', time: 'ns', tPer: 1 / 0.299792458 });
  const b = Math.sqrt(3) / 2; // γ = 2
  const Lp = 20, Lb = 12;
  s.fit = [-15, -11, 27, 15];
  s.tick = 20;
  s.nowRate = 3;
  s.frameBeta = b;
  s.caption = 'A 20 m pole at γ = 2 vs a 12 m barn. Red bars: doors shut. Which frame is right? Both — simultaneity differs.';
  const doorF = finalize({ pts: [-11, 0, 15, 0], color: PAL.violet, label: 'front door', faint: true });
  const doorB = finalize({ pts: [-11, Lb, 15, Lb], color: PAL.violet, label: 'back door', faint: true });
  const rear = finalize({ pts: line(-11, -11 * b, b, 15), color: PAL.gold, label: 'pole rear', ticks: false });
  const front = finalize({ pts: line(-11, Lp / 2 - 11 * b, b, 15), color: PAL.gold, label: 'pole front' });
  s.wls.push(doorF, doorB, rear, front);
  s.bands.push({ a: doorF, b: doorB, color: 'rgba(167,139,250,0.09)', label: 'barn' });
  s.bands.push({ a: rear, b: front, color: 'rgba(250,204,21,0.12)', label: 'pole' });
  // doors closed during ct ∈ [0.6, 1.6] m (pole fully inside for ct ∈ [0, 2/β])
  const c0 = 0.5, c1 = 1.8;
  s.wls.push(finalize({ pts: [c0, 0, c1, 0], color: PAL.red, width: 7, ghost: true }));
  s.wls.push(finalize({ pts: [c0, Lb, c1, Lb], color: PAL.red, width: 7, ghost: true }));
  const e1: Ev = { t: c0, x: 0, label: 'front door shuts', color: PAL.red, simul: true };
  const e2: Ev = { t: c1, x: Lb, label: 'back door opens', color: PAL.red, simul: true };
  const e3: Ev = { t: c0, x: Lb, label: 'back door shuts', color: PAL.red, kind: 'small' };
  const e4: Ev = { t: c1, x: 0, label: 'front door opens', color: PAL.red, kind: 'small' };
  s.events.push(e1, e2, e3, e4);
  s.events.push({ t: 0, x: 0, label: 'rear enters', color: PAL.gold, kind: 'small' });
  s.events.push({ t: (Lb - Lp / 2) / b, x: Lb, label: 'front reaches back door', color: PAL.gold, kind: 'small' });
  s.selA = e1;
  s.selB = e2;
  s.script = {
    period: 22,
    keys: [
      { at: 0, beta: 0, caption: 'Barn frame: the pole is contracted to 10 m and is wholly inside while both doors are shut (red bars overlap in time).' },
      { at: 7, beta: b, caption: 'Pole frame (γ = 2): the barn is 6 m. The back door opens BEFORE the front door shuts — never both shut at once.' },
      { at: 15, beta: 0, caption: '“Both doors shut” is a pair of spacelike-separated events: their order is frame dependent, so there is no paradox.' },
    ],
  };
  return s;
}

// ─────────────────────────────────────────────── 6. velocity addition
export function sceneVelocity(p: ScenarioParams): Scene {
  const s = emptyScene('velocity', 'Velocity addition', LS);
  const v = p.shipV, u = p.projU;
  s.fit = [-2.2, -1.6, 7.4, 6.6];
  s.tick = 0.5;
  s.nowRate = 0.7;
  const ship = finalize({ pts: line(-1.5, -1.5 * v, v, 6.5), color: PAL.cyan, label: `ship v = ${v.toFixed(2)}c`, ticks: true, marker: true });
  s.wls.push(ship);
  const tl = 1;
  const L: Ev = { t: tl, x: v * tl, label: 'launch', color: PAL.white, cone: true };
  s.events.push(L);
  const stages: number[] = [];
  let w = v, t0 = tl, x0 = v * tl;
  const cols = [PAL.gold, PAL.orange, PAL.rose, PAL.violet, PAL.green];
  for (let k = 0; k < p.stages; k++) {
    w = addVelocities(w, u);
    stages.push(w);
    const t1 = 6.5;
    const pts = [t0, x0, t1, x0 + w * (t1 - t0)];
    s.wls.push(finalize({ pts, color: cols[k % cols.length], label: k === 0 ? `projectile u⊕v = ${w.toFixed(3)}c` : `stage ${k + 1}: ${w.toFixed(4)}c`, ticks: k === 0, marker: true, faint: k > 0 }));
    if (k + 1 < p.stages) {
      const dtl = 0.9; // lab time before the next stage fires
      t0 += dtl;
      x0 += w * dtl;
      s.events.push({ t: t0, x: x0, label: `stage ${k + 2}`, color: cols[(k + 1) % cols.length], kind: 'small' });
    }
  }
  const wg = v + u;
  s.wls.push({ pts: [tl, v * tl, 6.5, v * tl + wg * (6.5 - tl)], color: PAL.red, label: `Galileo: v + u = ${wg.toFixed(2)}c ✗`, ghost: true, dashed: true });
  s.rays.push({ ev: L, t: tl, x: v * tl, dir: 1, len: 5.5, color: PAL.amber });
  s.velocity = { v, u, w: stages[0], stages };
  s.frameBeta = v;
  s.caption = `In the ship frame the projectile leaves at u′ = ${u.toFixed(2)}c. In the lab: (u′+v)/(1+u′v) = ${stages[0].toFixed(4)}c < c — rapidities add, speeds don't.`;
  s.selA = L;
  s.script = {
    period: 22,
    keys: [
      { at: 0, beta: 0, caption: `Lab frame: ship at ${v.toFixed(2)}c fires a projectile at ${u.toFixed(2)}c (relative to the ship). The lab sees ${stages[0].toFixed(4)}c, not ${wg.toFixed(2)}c.` },
      { at: 7, beta: v, caption: `Ship frame: the ship is at rest and the projectile moves at exactly u′ = ${u.toFixed(2)}c.` },
      { at: 14, beta: stages[0], caption: 'Projectile frame: the light ray still moves at c. No boost can catch a light ray.' },
    ],
  };
  return s;
}

// ─────────────────────────────────────────────── 7. causality
export function sceneCausality(): Scene {
  const s = emptyScene('causality', 'Causality & light cones', LS);
  s.fit = [-5.8, -4.2, 5.8, 4.6];
  s.tick = 0.5;
  s.nowRate = 0.7;
  s.caption = 'Inside the cone: absolute future/past — every observer agrees on the order. Outside (elsewhere), the order depends on the frame.';
  s.sweep = { amp: 0.75, period: 18 };
  const O: Ev = { t: 0, x: 0, label: 'O  here-now', color: PAL.white, cone: false };
  s.causal = O;
  s.events.push(O);
  s.events.push({ t: 2.8, x: 0.9, label: 'A', color: PAL.gold, hyper: true });
  s.events.push({ t: -2.4, x: -1.1, label: 'B', color: PAL.cyan, hyper: true });
  const C: Ev = { t: 1.0, x: 3.2, label: 'C', color: PAL.violet, hyper: true };
  s.events.push(C);
  s.events.push({ t: -1.0, x: -3.4, label: 'D', color: PAL.violet, hyper: true });
  s.events.push({ t: 2.3, x: 2.3, label: 'E  on the cone', color: PAL.white });
  s.events.push({ t: 1.6, x: -3.6, label: 'F', color: PAL.violet, hyper: true });
  s.events.push({ t: -1.4, x: 2.6, label: 'G', color: PAL.violet, hyper: true });
  s.wls.push(finalize({ pts: line(-4, 0, 0, 4.5), color: PAL.gold, label: 'you', ticks: true, marker: true, faint: true }));
  s.selA = O;
  s.selB = C;
  return s;
}

// ─────────────────────────────────────────────── 8. muons
export function sceneMuon(p: ScenarioParams, seed = 7): Scene {
  const s = emptyScene('muon', 'Atmospheric muons', { len: 'km', time: 'µs', tPer: 1 / C_KM_PER_US });
  const g = p.muonGamma, H = p.muonAlt;
  const beta = Math.sqrt(1 - 1 / (g * g));
  const tauLen = MUON_TAU_US * C_KM_PER_US; // proper lifetime as a ct length (km)
  s.fit = [-2.5, -2, H + 2.2, Math.max(H / beta + 9, 16)];
  s.tick = 1;
  s.nowRate = 2.2;
  s.frameBeta = -Math.min(0.99, beta);
  let sd = seed >>> 0;
  const rnd = () => {
    sd = (sd * 1664525 + 1013904223) >>> 0;
    return (sd + 0.5) / 4294967296;
  };
  s.wls.push(finalize({ pts: [-1.5, 0, s.fit[3], 0], color: PAL.green, label: 'ground', faint: true }));
  s.wls.push(finalize({ pts: [-1.5, H, s.fit[3], H], color: PAL.violet, label: `${H} km — muons born`, faint: true }));
  const N = 30;
  let survived = 0;
  for (let i = 0; i < N; i++) {
    const t0 = (i / N) * 8 + rnd() * 0.25;
    const tauD = -Math.log(rnd()) * tauLen; // proper decay time (ct units)
    const tGround = H / beta; // lab ct to reach the ground
    const tDecay = g * tauD;
    const hl = i % 10 === 0;
    if (tDecay < tGround) {
      const t1 = t0 + tDecay, x1 = H - beta * tDecay;
      s.wls.push(finalize({ pts: [t0, H, t1, x1], color: PAL.amber, ticks: hl, marker: true, faint: !hl }));
      s.events.push({ t: t1, x: x1, label: '', color: PAL.orange, kind: 'burst' });
    } else {
      survived++;
      const t1 = t0 + tGround;
      s.wls.push(finalize({ pts: [t0, H, t1, 0], color: PAL.gold, ticks: hl, marker: true, faint: !hl }));
      s.events.push({ t: t1, x: 0, label: '', color: PAL.green, kind: 'hit' });
    }
  }
  // Newtonian expectation: mean decay length β c τ (no dilation)
  const lNewt = beta * tauLen;
  s.wls.push({ pts: [0, H, tauLen, H - lNewt], color: PAL.red, label: `no dilation: decays after ${(lNewt).toFixed(2)} km`, ghost: true, dashed: true, labelAt: 'end' });
  s.muon = { gamma: g, alt: H, survivedSim: survived, total: N };
  s.caption = `γ = ${g.toFixed(1)}: a muon lives τ = 2.197 µs (half-life 1.523 µs) — only ${(lNewt).toFixed(2)} km of flight without time dilation, yet ${survived}/${N} reach the ground.`;
  return s;
}

/** rapidity helper re-export for the UI */
export const rap = rapidityOf;
