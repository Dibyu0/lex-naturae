/** Driven damped pendulum: phase portrait, ensemble Poincaré section, progressive bifurcation diagram. */
import { fmt } from '../../core/math';
import type { Plot, Readout } from '../../core/types';
import { Stepper, Trail, deg, drawTrail } from './common';
import type { Env, InsetMode, Ptr, Sim } from './common';
import { METAL, arrow, ax2sx, ax2sy, axes, inRect, metalBall, panel, rgba, rod, shade, bearing, tag } from './draw';
import type { Axes, Rect, RGB } from './draw';
import { DrivenEnsemble, Integrator, Lyapunov, bifurcationColumn, drivenDeriv, wrapPi } from './physics';
import type { Deriv, DrivenParams } from './physics';

const NS = 200; // ensemble steps per drive period
const WARM = 30; // periods to settle onto the attractor
const SEC_CAP = 240000;
const NREC = 72; // strobe samples per bifurcation column
const BIF_NS = 120;

function lut(accent: RGB): Uint8Array {
  const stops: [number, RGB][] = [
    [0, [6, 9, 14]],
    [0.25, shade(accent, 0.35)],
    [0.55, accent],
    [0.8, shade(accent, 1.45)],
    [1, [255, 255, 255]],
  ];
  const out = new Uint8Array(768);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let j = 0;
    while (j < stops.length - 2 && t > stops[j + 1][0]) j++;
    const [t0, c0] = stops[j], [t1, c1] = stops[j + 1];
    const u = Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
    for (let c = 0; c < 3; c++) out[i * 3 + c] = c0[c] + (c1[c] - c0[c]) * u;
  }
  return out;
}

export class DrivenSim implements Sim {
  readonly params = ['gamma', 'w0', 'A', 'wd', 'dview', 'secphase', 'ens', 'Amin', 'Amax', 'rebif'];
  private env: Env;
  private P: DrivenParams = { gamma: 0.5, w0: 1, A: 1.5, wd: 2 / 3 };
  private f: Deriv;
  private y = new Float64Array(2);
  private ys = new Float64Array(2);
  private ghost: Float64Array | null = null;
  private I = new Integrator(2);
  private ly = new Lyapunov(1e-8, [true, false]);
  private t = 0;
  private nstep = 0;
  private hMain = 0.01;
  private stepper = new Stepper();
  private trail = new Trail(600);
  private ghostTrail = new Trail(600);
  private ph = new Trail(2500);
  private strobes = new Trail(400);
  private lastPhaseK = 0;
  // ensembles
  private live = new DrivenEnsemble(1, NS);
  private te = 0;
  private warmTarget = 0;
  private acc = new DrivenEnsemble(300, NS);
  private accWarm = 0;
  private secX = new Float32Array(SEC_CAP);
  private secY = new Float32Array(SEC_CAP);
  private secN = 0;
  private wLo = -3;
  private wHi = 3;
  private rangeLocked = false;
  // density image
  private img: HTMLCanvasElement | null = null;
  private bins: Float32Array | null = null;
  private binW = 0;
  private binH = 0;
  private binned = 0;
  private binMax = 1;
  private imgDirty = true;
  private imgTimer = 0;
  private lut: Uint8Array;
  // bifurcation
  private bifCols = 0;
  private bifA = new Float64Array(0);
  private bifW = new Float32Array(0);
  private bifDone = 0;
  private bifState = new Float64Array([0.1, 0]);
  private bifLo = -1;
  private bifHi = 3;
  private bifImg: HTMLCanvasElement | null = null;
  private bifDirty = true;
  private hoverA = NaN;
  // layout cache for hit testing
  private area: Rect | null = null;
  private axesNow: Axes = { x0: -Math.PI, x1: Math.PI, y0: -3, y1: 3 };
  // plots
  private plotPhase: Plot;
  private plotSec: Plot;
  private phX: number[] = [];
  private phY: number[] = [];
  private plotTimer = 0;
  private secPlotTimer = 0;
  private drag: { mode: 'grab' | 'nudge' | 'bif' | 'place'; ex: number; ey: number } | null = null;

  constructor(env: Env) {
    this.env = env;
    this.f = drivenDeriv(this.P);
    this.lut = lut(env.accentRGB);
    this.plotPhase = env.plot({ title: 'Phase portrait (θ, ω)', type: 'xy', series: [{ name: 'pendulum', color: '#7cc4ff' }], xMin: -Math.PI, xMax: Math.PI, xLabel: 'θ (rad)', yLabel: 'ω (rad/s)', height: 140 });
    this.plotSec = env.plot({ title: 'Poincaré section (strobed at the drive period)', type: 'xy', series: [{ name: 'ensemble strobe points', color: '#4ade80', points: true }], xMin: -Math.PI, xMax: Math.PI, xLabel: 'θ (rad)', yLabel: 'ω (rad/s)', height: 170 });
  }

  private view() {
    return this.env.str('dview');
  }
  insetMode(): InsetMode {
    return this.view() === 'bifurcation' ? 'large' : 'side';
  }
  frame(): [number, number, number, number] {
    return [-1.4, -1.45, 1.4, 1.35];
  }

  private readParams() {
    const e = this.env;
    this.P.gamma = e.num('gamma');
    this.P.w0 = e.num('w0');
    this.P.A = e.num('A');
    this.P.wd = Math.max(0.01, e.num('wd'));
    const T = (2 * Math.PI) / this.P.wd;
    // main step: ≤ 1/400 drive period and ≤ 1/150 natural period
    this.hMain = Math.min(T / 400, (2 * Math.PI) / Math.max(0.1, this.P.w0) / 150, 0.02);
  }

  private get T() {
    return (2 * Math.PI) / this.P.wd;
  }

  reset() {
    this.readParams();
    this.y.set([0.2, 0]);
    this.t = 0;
    this.nstep = 0;
    this.ghost = null;
    this.restartLy();
    this.clearTrails();
    this.strobes.clear();
    this.lastPhaseK = 0;
    this.phX = [];
    this.phY = [];
    this.plotPhase.clear();
    const N = Math.max(50, Math.round(this.env.num('ens')));
    this.live = new DrivenEnsemble(N, NS);
    for (let i = 0; i < N; i++) {
      this.live.th[i] = -Math.PI + (2 * Math.PI * (i + Math.random())) / N;
      this.live.om[i] = (Math.random() - 0.5) * 4;
    }
    this.te = 0;
    this.warmTarget = WARM * this.T;
    this.wLo = -3;
    this.wHi = 3;
    this.rangeLocked = false;
    this.resetSection();
    this.resetBif();
    this.resizeTrails();
  }

  private restartLy() {
    this.ly.reset();
    this.ly.seed(this.y, this.ys);
  }

  private resetSection() {
    const acc = this.acc;
    for (let i = 0; i < acc.N; i++) {
      // seed from the live cloud when available
      const j = Math.floor(Math.random() * this.live.N);
      acc.th[i] = this.live.th[j] + (Math.random() - 0.5) * 0.01;
      acc.om[i] = this.live.om[j];
    }
    acc.k = 0;
    acc.periods = 0;
    this.accWarm = this.te >= this.warmTarget ? 12 : WARM;
    this.secN = 0;
    this.binned = 0;
    this.bins?.fill(0);
    this.binMax = 1;
    this.imgDirty = true;
    this.plotSec.clear();
  }

  private resetBif() {
    const w = this.area && this.view() === 'bifurcation' ? this.area.w : 640;
    this.bifCols = Math.max(120, Math.min(760, Math.floor(w)));
    this.bifA = new Float64Array(this.bifCols);
    const a0 = Math.min(this.env.num('Amin'), this.env.num('Amax')), a1 = Math.max(this.env.num('Amin'), this.env.num('Amax')) + 1e-6;
    for (let i = 0; i < this.bifCols; i++) this.bifA[i] = a0 + ((a1 - a0) * (i + 0.5)) / this.bifCols;
    this.bifW = new Float32Array(this.bifCols * NREC);
    this.bifDone = 0;
    this.bifState.set([0.1, 0]);
    this.bifLo = Infinity;
    this.bifHi = -Infinity;
    this.bifDirty = true;
  }

  clearTrails() {
    this.trail.clear();
    this.ghostTrail.clear();
    this.ph.clear();
  }

  private resizeTrails() {
    const cap = Math.max(30, Math.round(this.env.num('trailLen') * 60));
    if (cap !== this.trail.cap) {
      this.trail = new Trail(cap);
      this.ghostTrail = new Trail(cap);
    }
  }

  onParam(key: string) {
    if (key === 'gamma' || key === 'w0' || key === 'A') {
      this.readParams();
      this.restartLy();
      this.strobes.clear();
      // the ensemble re-settles onto the new attractor
      this.warmTarget = Math.max(this.warmTarget, this.te + 15 * this.T);
      this.rangeLocked = false;
      this.resetSection();
      if (key !== 'A') this.resetBif();
    } else if (key === 'wd') {
      this.readParams();
      this.restartLy();
      this.strobes.clear();
      // keep the ensemble clock in phase with the main pendulum
      const T = this.T;
      const k = Math.floor((((this.t % T) + T) % T) / (T / NS));
      this.live.k = k;
      this.te = this.t - (this.t % T) + (k * T) / NS;
      this.warmTarget = this.te + 15 * T;
      this.rangeLocked = false;
      this.resetSection();
      this.resetBif();
    } else if (key === 'secphase') {
      this.resetSection();
      this.strobes.clear();
    } else if (key === 'Amin' || key === 'Amax' || key === 'rebif') {
      this.resetBif();
    } else if (key === 'dview') {
      this.env.refit();
      if (this.view() === 'bifurcation' && this.area) this.resetBif();
    } else if (key === 'trailLen') this.resizeTrails();
    else if (key === 'ens') this.reset();
  }

  update(dt: number) {
    const P = this.P, y = this.y, T = this.T, h = this.hMain;
    const secPhase = (this.env.num('secphase') / 360) * T;
    const nTrail = Math.max(1, Math.round(1 / 60 / h));
    this.stepper.run(dt, h, this.env.deadline, () => {
      this.I.rk4(this.f, this.t, y, h);
      this.I.rk4(this.f, this.t, this.ys, h);
      if (this.ghost) this.I.rk4(this.f, this.t, this.ghost, h);
      this.t += h;
      this.nstep++;
      if (this.nstep % 40 === 0) this.ly.renormalize(y, this.ys, 40 * h);
      if (this.nstep % nTrail === 0) {
        this.trail.push(Math.sin(y[0]), -Math.cos(y[0]));
        if (this.ghost) this.ghostTrail.push(Math.sin(this.ghost[0]), -Math.cos(this.ghost[0]));
        this.ph.push(y[0], y[1]);
      }
      // main pendulum strobe crossing
      const k = Math.floor((this.t - secPhase) / T);
      if (k !== this.lastPhaseK) {
        this.lastPhaseK = k;
        this.strobes.push(wrapPi(y[0]), y[1]);
      }
    });
    if (!Number.isFinite(y[0] + y[1])) {
      y.set([0.2, 0]);
      this.restartLy();
    }
    // bifurcation columns get priority in the bifurcation view
    const bif = this.view() === 'bifurcation';
    if (bif) this.computeBif(this.env.deadline - 0.5);
    const bifBusy = bif && this.bifDone < this.bifCols;
    // live ensemble: catch up with main time (+ warm-up periods), within budget
    const he = T / NS;
    const ensGoal = this.ensembleGoal();
    let guard = 0;
    while (!bifBusy && this.te + 0.5 * he < ensGoal && performance.now() < this.env.deadline - 3) {
      this.live.step(P, 0);
      this.te += he;
      if (++guard > 4000) break;
    }
    // ω range from the settled cloud
    if (this.te >= this.warmTarget - 1e-9) {
      let lo = Infinity, hi = -Infinity;
      const om = this.live.om;
      for (let i = 0; i < om.length; i++) {
        if (om[i] < lo) lo = om[i];
        if (om[i] > hi) hi = om[i];
      }
      if (Number.isFinite(lo) && Number.isFinite(hi)) {
        const span = Math.max(0.5, hi - lo);
        const nlo = lo - span * 0.12, nhi = hi + span * 0.12;
        if (!this.rangeLocked) {
          this.wLo = nlo;
          this.wHi = nhi;
          this.rangeLocked = true;
          this.binned = 0;
          this.bins?.fill(0);
          this.imgDirty = true;
        } else if (nlo < this.wLo - 0.02 * span || nhi > this.wHi + 0.02 * span) {
          this.wLo = Math.min(this.wLo, nlo);
          this.wHi = Math.max(this.wHi, nhi);
          this.binned = 0;
          this.bins?.fill(0);
          this.imgDirty = true;
        }
      }
    }
    // accumulator for the static Poincaré section
    if (!bifBusy) {
      const acc = this.acc;
      while (this.secN < SEC_CAP && performance.now() < this.env.deadline - 1) {
        acc.step(P, secPhase);
        if (acc.k === 0) {
          if (acc.periods > this.accWarm) {
            const n = Math.min(acc.N, SEC_CAP - this.secN);
            for (let i = 0; i < n; i++) {
              this.secX[this.secN] = wrapPi(acc.th[i]);
              this.secY[this.secN] = acc.om[i];
              this.secN++;
            }
            this.imgDirty = true;
          }
        }
      }
    }
    // plots
    this.plotTimer += dt;
    if (this.plotTimer > 0.05) {
      this.plotTimer = 0;
      const x = wrapPi(y[0]);
      if (this.phX.length && Math.abs(x - this.phX[this.phX.length - 1]) > Math.PI) {
        this.phX.push(NaN);
        this.phY.push(NaN);
      }
      this.phX.push(x);
      this.phY.push(y[1]);
      if (this.phX.length > 1600) {
        this.phX.splice(0, 400);
        this.phY.splice(0, 400);
      }
      this.plotPhase.setSeries(0, this.phX, this.phY);
    }
    this.secPlotTimer += dt;
    if (this.secPlotTimer > 0.6 && this.secN > 0) {
      this.secPlotTimer = 0;
      const n = Math.min(this.secN, 6000);
      const stride = this.secN / n;
      const xs = new Float32Array(n), ys = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const j = Math.floor(i * stride);
        xs[i] = this.secX[j];
        ys[i] = this.secY[j];
      }
      this.plotSec.setSeries(0, xs, ys);
    }
  }

  /** ensemble clock target: same drive phase as the main pendulum, plus the warm-up periods */
  private ensembleGoal() {
    const T = this.T;
    if (this.te < this.warmTarget) return this.warmTarget;
    // after warm-up: same drive phase as the main clock, never going backwards
    const phaseMain = ((this.t % T) + T) % T;
    const base = this.te - (((this.te % T) + T) % T);
    let g = base + phaseMain;
    if (g < this.te - 0.5 * T) g += T;
    return g;
  }

  private computeBif(deadline: number) {
    if (this.bifDone >= this.bifCols) return;
    const P2: DrivenParams = { gamma: this.P.gamma, w0: this.P.w0, A: 0, wd: this.P.wd };
    while (this.bifDone < this.bifCols && performance.now() < deadline) {
      const i = this.bifDone;
      P2.A = this.bifA[i];
      bifurcationColumn(P2, this.bifState, BIF_NS, i === 0 ? 200 : 50, NREC, this.bifW, i * NREC);
      for (let k = 0; k < NREC; k++) {
        const v = this.bifW[i * NREC + k];
        if (v < this.bifLo) this.bifLo = v;
        if (v > this.bifHi) this.bifHi = v;
      }
      this.bifDone++;
      this.bifDirty = true;
    }
  }

  // ───────────────────────────────────────────── rendering
  render() {
    const { ctx, cam } = this.env;
    const z = cam.zoom;
    const [px, py] = cam.toScreen(0, 0);
    const R = z; // rod length = 1 L
    // dial
    ctx.strokeStyle = 'rgba(160,180,220,0.10)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(px, py, R * 1.18, 0, Math.PI * 2);
    ctx.stroke();
    for (let d = 0; d < 360; d += 15) {
      const a = (d * Math.PI) / 180;
      const l = d % 90 === 0 ? 10 : 5;
      ctx.strokeStyle = d % 90 === 0 ? 'rgba(160,180,220,0.35)' : 'rgba(160,180,220,0.16)';
      ctx.beginPath();
      ctx.moveTo(px + Math.sin(a) * R * 1.18, py + Math.cos(a) * R * 1.18);
      ctx.lineTo(px + Math.sin(a) * (R * 1.18 - l), py + Math.cos(a) * (R * 1.18 - l));
      ctx.stroke();
    }
    // trails
    if (this.env.bool('trails')) {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      if (this.ghost) drawTrail(ctx, cam, this.ghostTrail, (u) => `rgba(190,150,255,${0.6 * u * u})`, 2, 8);
      drawTrail(ctx, cam, this.trail, (u) => rgba(this.env.accentRGB, 0.85 * u * u), 3, 6);
      ctx.restore();
    }
    // drive: torque arc at the hub
    const ph = this.P.wd * this.t;
    const tq = this.P.A * Math.cos(ph);
    const amax = Math.max(0.3, this.env.num('Amax'), this.P.A);
    const span = (tq / amax) * Math.PI * 0.9;
    ctx.save();
    ctx.strokeStyle = tq >= 0 ? 'rgba(251,191,36,0.85)' : 'rgba(56,189,248,0.85)';
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    const r0 = Math.max(26, R * 0.22);
    ctx.beginPath();
    // screen angles: counter-clockwise torque (θ increasing) appears CCW on screen
    ctx.arc(px, py, r0, Math.PI / 2, Math.PI / 2 - span, span > 0);
    ctx.stroke();
    const ea = Math.PI / 2 - span;
    const hx = px + Math.cos(ea) * r0, hy = py + Math.sin(ea) * r0;
    const dir = span > 0 ? -1 : 1;
    const tx = -Math.sin(ea) * dir, ty = Math.cos(ea) * dir;
    if (Math.abs(span) > 0.05) {
      ctx.fillStyle = ctx.strokeStyle;
      ctx.beginPath();
      ctx.moveTo(hx + tx * 8, hy + ty * 8);
      ctx.lineTo(hx - Math.cos(ea) * 5, hy - Math.sin(ea) * 5);
      ctx.lineTo(hx + Math.cos(ea) * 5, hy + Math.sin(ea) * 5);
      ctx.fill();
    }
    ctx.restore();
    // drive wheel (phase indicator)
    ctx.fillStyle = '#121822';
    ctx.strokeStyle = 'rgba(170,185,215,0.3)';
    ctx.beginPath();
    ctx.arc(px, py, 16, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(px + Math.cos(-ph) * 14, py + Math.sin(-ph) * 14);
    ctx.stroke();
    // ghost
    if (this.ghost) {
      const gx = px + Math.sin(this.ghost[0]) * R, gy = py + Math.cos(this.ghost[0]) * R;
      ctx.save();
      ctx.globalAlpha = 0.5;
      rod(ctx, px, py, gx, gy, 3, [190, 160, 255]);
      metalBall(ctx, gx, gy, Math.max(8, R * 0.09), METAL.violet, 0.4);
      ctx.restore();
    }
    const bx = px + Math.sin(this.y[0]) * R, by = py + Math.cos(this.y[0]) * R;
    rod(ctx, px, py, bx, by, 4);
    bearing(ctx, px, py, 6);
    metalBall(ctx, bx, by, Math.max(9, R * 0.1), METAL.brass, 0.6);
    if (this.drag?.mode === 'nudge') {
      const [ex, ey] = cam.toScreen(this.drag.ex, this.drag.ey);
      arrow(ctx, bx, by, ex, ey, this.env.accent, 2.5, `Δω ${this.nudgeDw().toFixed(2)} rad/s`);
    }
    const m = this.env.main;
    tag(ctx, `L = g/ω₀² = ${(9.81 / (this.P.w0 * this.P.w0)).toFixed(2)} m · drive period ${this.T.toFixed(2)} s`, m.x + 12, m.y + m.h - 12, '#9aa3b5');
    this.renderInset();
  }

  private ensureBins(w: number, h: number) {
    const dpr = Math.min(2, this.env.dpr);
    const bw = Math.max(16, Math.round(w * dpr)), bh = Math.max(16, Math.round(h * dpr));
    if (!this.bins || bw !== this.binW || bh !== this.binH) {
      this.binW = bw;
      this.binH = bh;
      this.bins = new Float32Array(bw * bh);
      this.binned = 0;
      this.binMax = 1;
      this.img = document.createElement('canvas');
      this.img.width = bw;
      this.img.height = bh;
      this.imgDirty = true;
    }
  }

  private updateImage() {
    const bins = this.bins!, bw = this.binW, bh = this.binH;
    const x0 = -Math.PI, x1 = Math.PI, y0 = this.wLo, y1 = this.wHi;
    const sx = bw / (x1 - x0), sy = bh / (y1 - y0);
    let mx = this.binMax;
    for (let i = this.binned; i < this.secN; i++) {
      const cx = Math.floor((this.secX[i] - x0) * sx), cy = Math.floor((y1 - this.secY[i]) * sy);
      if (cx < 0 || cy < 0 || cx >= bw || cy >= bh) continue;
      const v = ++bins[cy * bw + cx];
      if (v > mx) mx = v;
    }
    this.binned = this.secN;
    this.binMax = mx;
    const g = this.img!.getContext('2d')!;
    const im = g.createImageData(bw, bh);
    const d = im.data, L = this.lut;
    const norm = 1 / Math.log(1 + mx);
    for (let i = 0; i < bins.length; i++) {
      const v = bins[i];
      const k = i * 4;
      if (v === 0) {
        d[k + 3] = 0;
        continue;
      }
      const c = Math.min(255, Math.floor((0.25 + 0.75 * Math.log(1 + v) * norm) * 255));
      d[k] = L[c * 3];
      d[k + 1] = L[c * 3 + 1];
      d[k + 2] = L[c * 3 + 2];
      d[k + 3] = 255;
    }
    g.putImageData(im, 0, 0);
    this.imgDirty = false;
  }

  private renderInset() {
    const r = this.env.inset;
    if (!r) {
      this.area = null;
      return;
    }
    const view = this.view();
    if (view === 'bifurcation') return this.renderBif(r);
    const { ctx } = this.env;
    const warming = this.te < this.warmTarget - 1e-9;
    const sub = view === 'poincare' ? `φ = ${this.env.num('secphase').toFixed(0)}° · ${this.secN.toLocaleString()} pts` : 'θ wrapped to (−π, π]';
    const a = panel(ctx, r, view === 'poincare' ? 'Poincaré section' : 'Phase portrait', this.env.accent, sub);
    this.area = a;
    const A: Axes = { x0: -Math.PI, x1: Math.PI, y0: this.wLo, y1: this.wHi };
    this.axesNow = A;
    ctx.save();
    ctx.beginPath();
    ctx.rect(a.x, a.y, a.w, a.h);
    ctx.clip();
    if (view === 'poincare') {
      this.ensureBins(a.w, a.h);
      this.imgTimer++;
      if (this.imgDirty && (this.imgTimer % 6 === 0 || this.binned === 0)) this.updateImage();
      if (this.img) {
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(this.img, a.x, a.y, a.w, a.h);
      }
    }
    // live cloud
    ctx.globalCompositeOperation = 'lighter';
    const L = this.live;
    ctx.fillStyle = view === 'poincare' ? 'rgba(255,255,255,0.55)' : rgba(this.env.accentRGB, 0.28);
    const sxk = a.w / (2 * Math.PI), syk = a.h / (A.y1 - A.y0);
    for (let i = 0; i < L.N; i++) {
      const x = a.x + (wrapPi(L.th[i]) + Math.PI) * sxk, yy = a.y + (A.y1 - L.om[i]) * syk;
      ctx.fillRect(x - 0.8, yy - 0.8, 1.6, 1.6);
    }
    // main phase trail
    if (view === 'phase') {
      const tr = this.ph;
      const n = tr.len;
      ctx.lineWidth = 1.3;
      for (let i = 0; i < n - 1; i += 20) {
        const u = i / n;
        ctx.strokeStyle = `rgba(124,196,255,${0.1 + 0.8 * u * u})`;
        ctx.beginPath();
        let k = tr.idx(i);
        let lx = wrapPi(tr.xs[k]);
        ctx.moveTo(ax2sx(a, A, lx), ax2sy(a, A, tr.ys[k]));
        for (let m = i + 1; m <= Math.min(n - 1, i + 20); m++) {
          k = tr.idx(m);
          const x = wrapPi(tr.xs[k]);
          if (Math.abs(x - lx) > Math.PI) ctx.moveTo(ax2sx(a, A, x), ax2sy(a, A, tr.ys[k]));
          else ctx.lineTo(ax2sx(a, A, x), ax2sy(a, A, tr.ys[k]));
          lx = x;
        }
        ctx.stroke();
      }
    }
    // main strobe points
    ctx.fillStyle = '#fbbf24';
    for (let i = 0; i < this.strobes.len; i++) {
      const k = this.strobes.idx(i);
      ctx.beginPath();
      ctx.arc(ax2sx(a, A, this.strobes.xs[k]), ax2sy(a, A, this.strobes.ys[k]), 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalCompositeOperation = 'source-over';
    const dot = (th: number, w: number, c: string) => {
      const x = ax2sx(a, A, wrapPi(th)), yy = ax2sy(a, A, w);
      ctx.strokeStyle = c;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x, yy, 6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = c;
      ctx.beginPath();
      ctx.arc(x, yy, 2.5, 0, Math.PI * 2);
      ctx.fill();
    };
    if (this.ghost) dot(this.ghost[0], this.ghost[1], '#c4a5ff');
    dot(this.y[0], this.y[1], '#ffffff');
    ctx.restore();
    axes(ctx, a, A, 'θ', 'ω (rad/s)', { xPi: true });
    if (warming) tag(ctx, `settling ${this.live.N} pendulums onto the attractor… ${Math.min(100, (100 * this.te) / this.warmTarget).toFixed(0)}%`, a.x + 8, a.y + a.h - 14, '#fbbf24');
    ctx.font = '9.5px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(160,172,200,0.6)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(view === 'poincare' ? 'dots: live ensemble at the current drive phase · gold: this pendulum strobed' : 'gold: strobe points · click to place the pendulum', r.x + 14, r.y + r.h - 6);
  }

  private renderBif(r: Rect) {
    const { ctx } = this.env;
    const pct = (100 * this.bifDone) / this.bifCols;
    const a = panel(ctx, r, 'Bifurcation diagram', this.env.accent, `ω at t = kT vs A · γ = ${this.P.gamma}, ω_d = ${this.P.wd.toFixed(3)}${pct < 100 ? ` · computing ${pct.toFixed(0)}%` : ''}`);
    this.area = a;
    const lo = Number.isFinite(this.bifLo) ? this.bifLo : -1, hi = Number.isFinite(this.bifHi) ? this.bifHi : 3;
    const span = Math.max(0.2, hi - lo);
    const A: Axes = { x0: this.bifA[0] ?? 1, x1: this.bifA[this.bifCols - 1] ?? 1.5, y0: lo - 0.06 * span, y1: hi + 0.06 * span };
    this.axesNow = A;
    // raster
    const H = 480;
    if (!this.bifImg || this.bifImg.width !== this.bifCols || this.bifImg.height !== H) {
      this.bifImg = document.createElement('canvas');
      this.bifImg.width = this.bifCols;
      this.bifImg.height = H;
      this.bifDirty = true;
    }
    if (this.bifDirty) {
      this.bifDirty = false;
      const g = this.bifImg.getContext('2d')!;
      const im = g.createImageData(this.bifCols, H);
      const cnt = new Uint16Array(this.bifCols * H);
      for (let i = 0; i < this.bifDone; i++) {
        for (let k = 0; k < NREC; k++) {
          const v = this.bifW[i * NREC + k];
          const row = Math.floor(((A.y1 - v) / (A.y1 - A.y0)) * H);
          if (row >= 0 && row < H) cnt[row * this.bifCols + i]++;
        }
      }
      const L = this.lut;
      for (let p = 0; p < cnt.length; p++) {
        const c = cnt[p];
        if (!c) continue;
        const idx = Math.min(255, 110 + c * 36);
        im.data[p * 4] = L[idx * 3];
        im.data[p * 4 + 1] = L[idx * 3 + 1];
        im.data[p * 4 + 2] = L[idx * 3 + 2];
        im.data[p * 4 + 3] = 255;
      }
      g.putImageData(im, 0, 0);
    }
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.bifImg, a.x, a.y, a.w, a.h);
    axes(ctx, a, A, 'drive amplitude A (rad/s²)', 'ω (rad/s)');
    // sweep cursor
    if (this.bifDone < this.bifCols) {
      const x = a.x + (this.bifDone / this.bifCols) * a.w;
      ctx.fillStyle = rgba(this.env.accentRGB, 0.15);
      ctx.fillRect(x, a.y, 2, a.h);
    }
    // current A
    const cx = ax2sx(a, A, this.P.A);
    if (cx >= a.x && cx <= a.x + a.w) {
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, a.y);
      ctx.lineTo(cx, a.y + a.h);
      ctx.stroke();
      ctx.setLineDash([]);
      // live pendulum strobe points
      ctx.fillStyle = '#fbbf24';
      for (let i = Math.max(0, this.strobes.len - 40); i < this.strobes.len; i++) {
        const k = this.strobes.idx(i);
        ctx.beginPath();
        ctx.arc(cx, ax2sy(a, A, this.strobes.ys[k]), 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
      tag(ctx, `A = ${this.P.A.toFixed(3)} · ${this.periodLabel(this.P.A)}`, Math.min(cx + 8, a.x + a.w - 150), a.y + 12, '#fbbf24');
    }
    if (Number.isFinite(this.hoverA)) {
      const hx = ax2sx(a, A, this.hoverA);
      ctx.strokeStyle = 'rgba(255,255,255,0.35)';
      ctx.beginPath();
      ctx.moveTo(hx, a.y);
      ctx.lineTo(hx, a.y + a.h);
      ctx.stroke();
      tag(ctx, `A = ${this.hoverA.toFixed(3)} · ${this.periodLabel(this.hoverA)} — click to drive at this A`, Math.min(hx + 8, a.x + a.w - 300), a.y + a.h - 14, '#e2e8f0');
    }
  }

  /** count distinct strobe values in the column nearest to A */
  private periodLabel(Aq: number): string {
    if (!this.bifCols) return '';
    const i = Math.round(((Aq - this.bifA[0]) / (this.bifA[this.bifCols - 1] - this.bifA[0] || 1)) * (this.bifCols - 1));
    if (i < 0 || i >= this.bifDone) return '…';
    const vals = Array.from(this.bifW.subarray(i * NREC, i * NREC + NREC)).sort((p, q) => p - q);
    const tol = Math.max(1e-3, (this.bifHi - this.bifLo) * 2e-3);
    let n = 1;
    for (let k = 1; k < vals.length; k++) if (vals[k] - vals[k - 1] > tol) n++;
    return n > 24 ? 'chaotic' : `period ${n}`;
  }

  // ───────────────────────────────────────────── interaction
  private nudgeDw() {
    const d = this.drag;
    if (!d) return 0;
    const bx = Math.sin(this.y[0]), by = -Math.cos(this.y[0]);
    // tangential component of the drag (unit-length rod)
    const tx = Math.cos(this.y[0]), ty = Math.sin(this.y[0]);
    return ((d.ex - bx) * tx + (d.ey - by) * ty) * 3;
  }

  private bifAt(sx: number): number {
    const a = this.area!;
    const A = this.axesNow;
    return A.x0 + ((sx - a.x) / a.w) * (A.x1 - A.x0);
  }

  hover(p: Ptr) {
    if (this.view() === 'bifurcation' && this.area && inRect(this.area, p.sx, p.sy)) this.hoverA = this.bifAt(p.sx);
    else this.hoverA = NaN;
  }

  down(p: Ptr, tool: string): boolean {
    if (this.area && inRect(this.env.inset, p.sx, p.sy)) {
      if (tool === 'orbit') return false;
      if (this.view() === 'bifurcation') {
        if (!inRect(this.area, p.sx, p.sy)) return false;
        this.drag = { mode: 'bif', ex: 0, ey: 0 };
        this.move(p);
        return true;
      }
      if (!inRect(this.area, p.sx, p.sy)) return false;
      this.drag = { mode: 'place', ex: 0, ey: 0 };
      this.move(p);
      return true;
    }
    if (tool === 'perturb') {
      this.ghost = Float64Array.from(this.y);
      this.ghost[0] += 1e-6;
      this.ghostTrail.clear();
      this.env.host.toast('Ghost twin launched: θ + 10⁻⁶ rad');
      return false;
    }
    if (tool !== 'grab' && tool !== 'nudge') return false;
    const [bx, by] = this.env.cam.toScreen(Math.sin(this.y[0]), -Math.cos(this.y[0]));
    if (Math.hypot(p.sx - bx, p.sy - by) > 50) return false;
    this.drag = { mode: tool, ex: p.wx, ey: p.wy };
    if (tool === 'grab') {
      this.ghost = null;
      this.move(p);
    }
    return true;
  }

  move(p: Ptr) {
    const d = this.drag;
    if (!d) return;
    if (d.mode === 'bif') {
      const A = Math.min(2.5, Math.max(0, this.bifAt(p.sx)));
      this.env.host.setParam('A', +A.toFixed(4));
      this.env.host.setStatus(`A = ${A.toFixed(4)} rad/s² · ${this.periodLabel(A)}`);
      return;
    }
    if (d.mode === 'place') {
      const a = this.area!, A = this.axesNow;
      this.y[0] = A.x0 + ((p.sx - a.x) / a.w) * (A.x1 - A.x0);
      this.y[1] = A.y1 - ((p.sy - a.y) / a.h) * (A.y1 - A.y0);
      this.ph.clear();
      this.env.host.setStatus(`placed at θ = ${deg(this.y[0]).toFixed(1)}°, ω = ${this.y[1].toFixed(2)} rad/s`);
      return;
    }
    d.ex = p.wx;
    d.ey = p.wy;
    if (d.mode === 'grab') {
      this.y[0] = Math.atan2(p.wx, -p.wy);
      this.y[1] = 0;
      this.env.host.setStatus(`θ = ${deg(this.y[0]).toFixed(1)}° — release to let go`);
    }
  }

  up() {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    if (d.mode === 'nudge') this.y[1] += this.nudgeDw();
    if (d.mode === 'grab') this.y[1] = 0;
    this.restartLy();
    this.strobes.clear();
  }

  readouts(): Readout[] {
    const y = this.y, P = this.P;
    const E = 0.5 * y[1] * y[1] + P.w0 * P.w0 * (1 - Math.cos(y[0]));
    const phase = ((((P.wd * this.t) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) * (180 / Math.PI);
    const out: Readout[] = [
      { label: 'Drive A/ω₀²', value: (P.A / (P.w0 * P.w0)).toFixed(3) },
      { label: 'Drive phase ω_d t', value: phase.toFixed(0), unit: '°' },
      { label: 'θ · ω', value: `${deg(wrapPi(y[0])).toFixed(0)}° · ${y[1].toFixed(2)}`, unit: 'rad/s' },
      { label: 'Energy / mL²', value: fmt(E, 3), unit: 's⁻²' },
      { label: 'Net revolutions', value: String(Math.round(y[0] / (2 * Math.PI))) },
      { label: 'Lyapunov λ₁', value: this.ly.time > 20 ? fmt(this.ly.lambda, 3) : '…', unit: 's⁻¹' },
    ];
    if (this.view() === 'bifurcation') {
      out.push({ label: 'Regime at A', value: this.periodLabel(P.A) });
      out.push({ label: 'Diagram', value: `${this.bifDone} / ${this.bifCols} columns` });
    } else {
      out.push({ label: 'Section points', value: this.secN.toLocaleString() });
    }
    if (this.ghost) out.push({ label: 'Ghost separation', value: fmt(this.ly.distance(this.y, this.ghost), 3), color: '#c4a5ff' });
    return out;
  }

  clock() {
    return `t = ${this.t.toFixed(2)} s · ${(this.t / this.T).toFixed(1)} T`;
  }
}
