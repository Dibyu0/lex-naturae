/** Driven (Duffing) oscillator: live resonance curve from a lock-in bank, phase lag, sweep with hysteresis. */
import { fmt } from '../../core/math';
import type { Plot, Readout } from '../../core/types';
import { Stepper, Trail } from './common';
import type { Env, InsetMode, Ptr, Sim } from './common';
import { METAL, arrow, ax2sx, ax2sy, axes, coilSpring, dashpot, inRect, panel, rgba, tag, MONO } from './draw';
import type { Axes, Rect } from './draw';
import { OscBank, duffingResponse, linearResponse } from './physics';
import type { OscParams } from './physics';

const H = 5e-4;
const NB = 160;

export class ResonanceSim implements Sim {
  readonly params = ['rm', 'rk', 'rc', 'F0', 'duff', 'wdr', 'sweep'];
  private env: Env;
  private P: OscParams = { m: 1, k: 39.5, c: 0.4, F0: 0.5, k3: 0 };
  private x = 0;
  private v = 0;
  private phi = 0;
  private w = 5.9;
  private t = 0;
  private stepper = new Stepper();
  private bank = new OscBank(NB);
  private n = 0;
  // main lock-in
  private LX = 0;
  private LY = 0;
  private Lphi = 0;
  private amp = NaN;
  private lag = NaN;
  private sweepDir = 1;
  private trW: number[] = [];
  private trA: number[] = [];
  private trD: number[] = [];
  private theory: { w: Float64Array; A: Float64Array; delta: Float64Array } = { w: new Float64Array(0), A: new Float64Array(0), delta: new Float64Array(0) };
  private Apk = 0.2;
  private trail = new Trail(400);
  private plotA: Plot;
  private plotD: Plot;
  private plotTimer = 0;
  private paramTimer = 0;
  private aRect: Rect | null = null;
  private aAxes: Axes = { x0: 0, x1: 1, y0: 0, y1: 1 };
  private drag: { mode: 'grab' | 'nudge' | 'pick'; ex: number; ey: number } | null = null;

  constructor(env: Env) {
    this.env = env;
    this.plotA = env.plot({ title: 'Resonance curve A(ω)', type: 'xy', series: [{ name: 'theory', color: '#e2e8f0', dashed: true }, { name: 'measured (lock-in)', color: '#4ade80', points: true }, { name: 'sweep', color: '#fbbf24' }], xLabel: 'ω (rad/s)', yLabel: 'A (m)', height: 150 });
    this.plotD = env.plot({ title: 'Phase lag δ(ω)', type: 'xy', series: [{ name: 'theory', color: '#e2e8f0', dashed: true }, { name: 'measured', color: '#38bdf8', points: true }], xLabel: 'ω (rad/s)', yLabel: 'δ (rad)', yMin: 0, yMax: Math.PI, height: 110 });
  }

  insetMode(): InsetMode {
    return 'side';
  }
  frame(): [number, number, number, number] {
    return [-0.75, -2.0, 0.75, 0.15];
  }
  private get w0() {
    return Math.sqrt(this.P.k / this.P.m);
  }

  private readParams() {
    const e = this.env;
    this.P.m = e.num('rm');
    this.P.k = e.num('rk');
    this.P.c = e.num('rc');
    this.P.F0 = e.num('F0');
    this.P.k3 = e.num('duff');
    this.w = e.num('wdr');
  }

  private rebuild() {
    const w0 = this.w0;
    for (let j = 0; j < NB; j++) {
      const u = -1 + (2 * j) / (NB - 1);
      this.bank.w[j] = w0 * (1 + 0.97 * Math.sign(u) * Math.pow(Math.abs(u), 1.7));
    }
    this.bank.reset();
    const wMax = 2 * w0;
    if (this.P.k3 > 0) this.theory = duffingResponse(this.P, wMax, 900);
    else {
      const n = 700;
      const W = new Float64Array(n), A = new Float64Array(n), D = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const w = (wMax * i) / (n - 1);
        const r = linearResponse(this.P, w);
        W[i] = w;
        A[i] = r.A;
        D[i] = r.delta;
      }
      this.theory = { w: W, A, delta: D };
    }
    let mx = 0;
    for (let i = 0; i < this.theory.A.length; i++) if (this.theory.w[i] <= wMax && this.theory.A[i] > mx) mx = this.theory.A[i];
    this.Apk = Math.max(1e-6, mx);
    this.plotA.setSeries(0, this.theory.w, this.theory.A);
    this.plotD.setSeries(0, this.theory.w, this.theory.delta);
    this.trW = [];
    this.trA = [];
    this.trD = [];
    this.resetLock();
  }

  private resetLock() {
    this.LX = 0;
    this.LY = 0;
    this.Lphi = 0;
    this.amp = NaN;
    this.lag = NaN;
  }

  reset() {
    this.readParams();
    this.x = 0;
    this.v = 0;
    this.phi = 0;
    this.t = 0;
    this.trail.clear();
    this.rebuild();
  }

  clearTrails() {
    this.trail.clear();
    this.trW = [];
    this.trA = [];
    this.trD = [];
  }

  onParam(key: string) {
    if (key === 'wdr') {
      this.w = this.env.num('wdr');
      this.resetLock();
    } else if (key === 'sweep') {
      this.trW = [];
      this.trA = [];
      this.trD = [];
      if (this.env.bool('sweep')) {
        this.w = 0.4 * this.w0;
        this.sweepDir = 1;
        this.resetLock();
      }
    } else if (['rm', 'rk', 'rc', 'F0', 'duff'].includes(key)) {
      this.readParams();
      this.rebuild();
    }
  }

  private acc(x: number, v: number, ph: number) {
    const P = this.P;
    return (P.F0 * Math.cos(ph) - P.k * x - P.k3 * x * x * x - P.c * v) / P.m;
  }

  update(dt: number) {
    const sweep = this.env.bool('sweep');
    const w0 = this.w0;
    const rate = (1.2 * w0) / 150; // full sweep 0.4ω0 → 1.6ω0 in 150 s
    this.stepper.run(dt, H, this.env.deadline, () => {
      if (sweep) {
        this.w += this.sweepDir * rate * H;
        if (this.w > 1.6 * w0) { this.w = 1.6 * w0; this.sweepDir = -1; }
        if (this.w < 0.4 * w0) { this.w = 0.4 * w0; this.sweepDir = 1; }
      }
      const w = this.w, h = H, hh = 0.5 * h;
      const x = this.x, v = this.v, p = this.phi;
      const a1 = this.acc(x, v, p);
      const a2 = this.acc(x + hh * v, v + hh * a1, p + w * hh);
      const a3 = this.acc(x + hh * (v + hh * a1), v + hh * a2, p + w * hh);
      const a4 = this.acc(x + h * (v + hh * a2), v + h * a3, p + w * h);
      const xn = x + (h / 6) * (v + 2 * (v + hh * a1) + 2 * (v + hh * a2) + (v + h * a3));
      this.v = v + (h / 6) * (a1 + 2 * a2 + 2 * a3 + a4);
      this.x = xn;
      // lock-in on the main oscillator (phase-referenced to the drive)
      const pm = p + w * hh, xm = 0.5 * (x + xn);
      this.LX += xm * Math.cos(pm) * w * h;
      this.LY += xm * Math.sin(pm) * w * h;
      this.Lphi += w * h;
      this.phi = p + w * h;
      if (this.phi > 1e6) this.phi -= 2 * Math.PI * Math.floor(this.phi / (2 * Math.PI));
      if (this.Lphi >= 2 * Math.PI) {
        this.amp = Math.hypot(this.LX, this.LY) / Math.PI;
        let d = Math.atan2(this.LY, this.LX);
        if (d < -0.5) d += 2 * Math.PI;
        this.lag = d;
        this.LX = 0;
        this.LY = 0;
        this.Lphi = 0;
        if (sweep) {
          this.trW.push(this.w);
          this.trA.push(this.amp);
          this.trD.push(this.sweepDir);
          if (this.trW.length > 3000) {
            this.trW.splice(0, 500);
            this.trA.splice(0, 500);
            this.trD.splice(0, 500);
          }
        }
      }
      this.t += H;
      if ((++this.n & 1) === 0) this.bank.step(this.P, 2 * H);
    });
    if (!Number.isFinite(this.x + this.v)) {
      this.x = 0;
      this.v = 0;
    }
    this.trail.push(this.t, this.x);
    if (sweep) {
      this.paramTimer += dt;
      if (this.paramTimer > 0.2) {
        this.paramTimer = 0;
        this.env.host.setParam('wdr', +this.w.toFixed(3), true);
      }
    }
    this.plotTimer += dt;
    if (this.plotTimer > 0.4) {
      this.plotTimer = 0;
      const xs: number[] = [], ys: number[] = [], ds: number[] = [];
      for (let j = 0; j < NB; j++) {
        if (!Number.isFinite(this.bank.amp[j])) continue;
        xs.push(this.bank.w[j]);
        ys.push(this.bank.amp[j]);
        ds.push(this.bank.lag[j]);
      }
      this.plotA.setSeries(1, xs, ys);
      this.plotD.setSeries(1, xs, ds);
      this.plotA.setSeries(2, this.trW, this.trA);
    }
  }

  render() {
    const { ctx, cam } = this.env;
    const z = cam.zoom;
    const vs = Math.min(1, 0.45 / this.Apk); // visual displacement scale
    const yeq = -1.05;
    const ym = yeq + this.x * vs;
    const [cx, cy] = cam.toScreen(0, 0);
    // ceiling
    const [lx] = cam.toScreen(-0.5, 0);
    const [rx] = cam.toScreen(0.5, 0);
    ctx.fillStyle = '#1a212d';
    ctx.fillRect(lx, cy - 14, rx - lx, 14);
    ctx.strokeStyle = 'rgba(170,185,215,0.3)';
    ctx.beginPath();
    ctx.moveTo(lx, cy);
    ctx.lineTo(rx, cy);
    ctx.stroke();
    ctx.strokeStyle = 'rgba(170,185,215,0.12)';
    for (let xx = lx; xx < rx; xx += 10) {
      ctx.beginPath();
      ctx.moveTo(xx, cy - 14);
      ctx.lineTo(xx + 10, cy);
      ctx.stroke();
    }
    const half = 0.13;
    const [, mTop] = cam.toScreen(0, ym + half);
    const [, mBot] = cam.toScreen(0, ym - half);
    const [mxl] = cam.toScreen(-half * 1.3, 0);
    const [mxr] = cam.toScreen(half * 1.3, 0);
    // amplitude guides
    if (Number.isFinite(this.amp)) {
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = 'rgba(251,191,36,0.4)';
      for (const s of [-1, 1]) {
        const [, yy] = cam.toScreen(0, yeq + s * this.amp * vs);
        ctx.beginPath();
        ctx.moveTo(mxl - 30, yy);
        ctx.lineTo(mxr + 30, yy);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      const [, ye] = cam.toScreen(0, yeq);
      ctx.strokeStyle = 'rgba(200,210,230,0.25)';
      ctx.beginPath();
      ctx.moveTo(mxl - 40, ye);
      ctx.lineTo(mxr + 40, ye);
      ctx.stroke();
      tag(ctx, `A = ${(this.amp * 100).toFixed(2)} cm`, mxr + 36, cam.toScreen(0, yeq + this.amp * vs)[1], '#fbbf24');
    }
    // spring & dashpot
    const [sx] = cam.toScreen(-0.05, 0);
    coilSpring(ctx, sx, cy, sx, mTop, 14, Math.max(6, 0.06 * z), [190, 200, 220], 1.8);
    const [dx] = cam.toScreen(0.08, 0);
    dashpot(ctx, dx, cy, dx, mTop, Math.max(10, 0.06 * z));
    // mass block (metal)
    const g = ctx.createLinearGradient(mxl, mTop, mxr, mBot);
    g.addColorStop(0, '#d9e1ee');
    g.addColorStop(0.35, '#8794aa');
    g.addColorStop(1, '#2a3241');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.roundRect(mxl, mTop, mxr - mxl, mBot - mTop, 6);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.25)';
    ctx.stroke();
    ctx.fillStyle = 'rgba(10,12,18,0.7)';
    ctx.font = `600 11px ${MONO}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${this.P.m.toFixed(2)} kg`, (mxl + mxr) / 2, (mTop + mBot) / 2);
    // shaker below + force arrow
    const [, shY] = cam.toScreen(0, -1.78);
    ctx.fillStyle = '#18202c';
    ctx.strokeStyle = 'rgba(170,185,215,0.3)';
    ctx.beginPath();
    ctx.roundRect(mxl, shY, mxr - mxl, 30, 5);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = rgba(METAL.copper, 0.8);
    for (let i = 0; i < 6; i++) ctx.fillRect(mxl + 6 + i * ((mxr - mxl - 12) / 6), shY + 6, (mxr - mxl - 12) / 6 - 3, 18);
    tag(ctx, 'shaker  F₀ cos ωt', (mxl + mxr) / 2, shY + 44, '#9aa3b5', 'center');
    const F = Math.cos(this.phi);
    const amid = (mTop + mBot) / 2;
    arrow(ctx, mxl - 26, amid, mxl - 26, amid - F * 55, F > 0 ? '#fbbf24' : '#38bdf8', 3, 'F');
    if (vs < 1) tag(ctx, `displacement drawn ×${vs.toFixed(2)}`, cx + 50, cy + 24, '#9aa3b5');
    // phasor diagram
    const m = this.env.main;
    const pc = { x: m.x + 78, y: m.y + m.h - 78 };
    const R = 54;
    ctx.strokeStyle = 'rgba(160,180,220,0.18)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(pc.x, pc.y, R, 0, Math.PI * 2);
    ctx.stroke();
    const ph = this.phi % (2 * Math.PI);
    arrow(ctx, pc.x, pc.y, pc.x + Math.cos(ph) * R, pc.y - Math.sin(ph) * R, '#fbbf24', 2, 'F');
    const lag = Number.isFinite(this.lag) ? this.lag : 0;
    const rA = Number.isFinite(this.amp) ? Math.min(1, this.amp / this.Apk) : 0;
    arrow(ctx, pc.x, pc.y, pc.x + Math.cos(ph - lag) * R * Math.max(0.12, rA), pc.y - Math.sin(ph - lag) * R * Math.max(0.12, rA), this.env.accent, 2, 'x');
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.beginPath();
    ctx.arc(pc.x, pc.y, 18, -ph, -(ph - lag), false);
    ctx.stroke();
    tag(ctx, `phasors · δ = ${((lag * 180) / Math.PI).toFixed(0)}°`, pc.x - 40, pc.y - R - 16, '#cfd6e4');
    this.renderInset();
  }

  private renderInset() {
    const r = this.env.inset;
    if (!r) {
      this.aRect = null;
      return;
    }
    const { ctx } = this.env;
    const w0 = this.w0;
    const Q = Math.sqrt(this.P.k * this.P.m) / this.P.c;
    panel(ctx, r, 'Resonance', this.env.accent, `ω₀ = ${w0.toFixed(3)} rad/s · Q = ${Q.toFixed(1)}`);
    const top: Rect = { x: r.x + 44, y: r.y + 34, w: r.w - 58, h: (r.h - 80) * 0.64 };
    const A: Axes = { x0: 0, x1: 2 * w0, y0: 0, y1: this.Apk * 1.15 };
    this.aRect = top;
    this.aAxes = A;
    axes(ctx, top, A, 'ω (rad/s)', 'A (m)');
    ctx.save();
    ctx.beginPath();
    ctx.rect(top.x, top.y, top.w, top.h);
    ctx.clip();
    // half-power band
    const gam = this.P.c / this.P.m;
    if (this.P.k3 === 0) {
      ctx.fillStyle = rgba(this.env.accentRGB, 0.07);
      const xa = ax2sx(top, A, w0 - gam / 2), xb = ax2sx(top, A, w0 + gam / 2);
      ctx.fillRect(xa, top.y, xb - xa, top.h);
    }
    const th = this.theory;
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = 'rgba(226,232,240,0.75)';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    for (let i = 0; i < th.w.length; i++) {
      const x = ax2sx(top, A, th.w[i]), y = ax2sy(top, A, th.A[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    // sweep trace
    for (let i = 1; i < this.trW.length; i++) {
      ctx.strokeStyle = this.trD[i] > 0 ? 'rgba(251,191,36,0.9)' : 'rgba(56,189,248,0.9)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(ax2sx(top, A, this.trW[i - 1]), ax2sy(top, A, this.trA[i - 1]));
      ctx.lineTo(ax2sx(top, A, this.trW[i]), ax2sy(top, A, this.trA[i]));
      ctx.stroke();
    }
    // bank points
    const B = this.bank;
    for (let j = 0; j < NB; j++) {
      if (!Number.isFinite(B.amp[j])) continue;
      const settled = Math.min(1, B.count[j] / 12);
      ctx.fillStyle = rgba(this.env.accentRGB, 0.35 + 0.65 * settled);
      ctx.beginPath();
      ctx.arc(ax2sx(top, A, B.w[j]), ax2sy(top, A, B.amp[j]), 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    // current drive marker
    const xw = ax2sx(top, A, this.w);
    ctx.strokeStyle = '#fbbf24';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(xw, top.y);
    ctx.lineTo(xw, top.y + top.h);
    ctx.stroke();
    ctx.setLineDash([]);
    if (Number.isFinite(this.amp)) {
      ctx.fillStyle = '#fbbf24';
      ctx.beginPath();
      ctx.arc(xw, ax2sy(top, A, Math.min(A.y1, this.amp)), 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
    const xr = ax2sx(top, A, w0);
    ctx.fillStyle = 'rgba(200,210,230,0.6)';
    ctx.font = '9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('ω₀', xr, top.y + 2);
    // phase lag
    const bot: Rect = { x: r.x + 44, y: top.y + top.h + 28, w: r.w - 58, h: r.y + r.h - (top.y + top.h + 28) - 22 };
    const D: Axes = { x0: 0, x1: 2 * w0, y0: 0, y1: Math.PI };
    axes(ctx, bot, D, 'ω', 'δ', { yPi: true });
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = 'rgba(226,232,240,0.75)';
    ctx.beginPath();
    for (let i = 0; i < th.w.length; i++) {
      const x = ax2sx(bot, D, th.w[i]), y = ax2sy(bot, D, th.delta[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(56,189,248,0.9)';
    for (let j = 0; j < NB; j++) {
      if (!Number.isFinite(B.lag[j])) continue;
      ctx.beginPath();
      ctx.arc(ax2sx(bot, D, B.w[j]), ax2sy(bot, D, Math.min(Math.PI, Math.max(0, B.lag[j]))), 1.8, 0, Math.PI * 2);
      ctx.fill();
    }
    if (Number.isFinite(this.lag)) {
      ctx.fillStyle = '#fbbf24';
      ctx.beginPath();
      ctx.arc(xw, ax2sy(bot, D, Math.min(Math.PI, Math.max(0, this.lag))), 4, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.font = '9.5px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(160,172,200,0.6)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('dots: 160 oscillators measured by lock-in · click to set ω', r.x + 14, r.y + r.h - 5);
  }

  // ───────────────────────────────────────────── interaction
  down(p: Ptr, tool: string): boolean {
    if (this.aRect && inRect(this.env.inset, p.sx, p.sy)) {
      if (!inRect(this.aRect, p.sx, p.sy) || tool === 'orbit') return false;
      this.drag = { mode: 'pick', ex: 0, ey: 0 };
      this.move(p);
      return true;
    }
    const vs = Math.min(1, 0.45 / this.Apk);
    const ym = -1.05 + this.x * vs;
    const [mx, my] = this.env.cam.toScreen(0, ym);
    if (tool === 'perturb') {
      this.v += 0.01 * this.w0 * this.Apk;
      this.env.host.toast('Small kick to the mass — watch the transient decay with τ = 2m/c');
      return false;
    }
    if ((tool !== 'grab' && tool !== 'nudge') || Math.abs(p.sx - mx) > 80 || Math.abs(p.sy - my) > 60) return false;
    this.drag = { mode: tool, ex: p.wx, ey: p.wy };
    return true;
  }

  move(p: Ptr) {
    const d = this.drag;
    if (!d) return;
    if (d.mode === 'pick') {
      const a = this.aRect!, A = this.aAxes;
      const w = Math.max(0.5, Math.min(25, A.x0 + ((p.sx - a.x) / a.w) * (A.x1 - A.x0)));
      if (this.env.bool('sweep')) this.env.host.setParam('sweep', false);
      this.env.host.setParam('wdr', +w.toFixed(3));
      this.env.host.setStatus(`drive ω = ${w.toFixed(3)} rad/s = ${(w / this.w0).toFixed(3)} ω₀`);
      return;
    }
    d.ex = p.wx;
    d.ey = p.wy;
    if (d.mode === 'grab') {
      const vs = Math.min(1, 0.45 / this.Apk);
      this.x = Math.max(-0.6, Math.min(0.6, (p.wy + 1.05) / vs));
      this.v = 0;
      this.env.host.setStatus(`x = ${(this.x * 100).toFixed(1)} cm — release to let go`);
    }
  }

  up() {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    if (d.mode === 'nudge') {
      const vs = Math.min(1, 0.45 / this.Apk);
      this.v += ((d.ey - (-1.05 + this.x * vs)) * 2) / vs;
    }
    if (d.mode !== 'pick') this.resetLock();
  }

  readouts(): Readout[] {
    const w0 = this.w0;
    const Q = Math.sqrt(this.P.k * this.P.m) / this.P.c;
    const th = linearResponse(this.P, this.w);
    const lin = this.P.k3 === 0;
    return [
      { label: 'ω₀ = √(k/m)', value: w0.toFixed(3), unit: 'rad/s' },
      { label: 'Quality factor Q', value: Q.toFixed(1) },
      { label: 'Drive ω / ω₀', value: (this.w / w0).toFixed(3), color: '#fbbf24' },
      { label: 'Amplitude (lock-in)', value: Number.isFinite(this.amp) ? fmt(this.amp * 100, 4) : '…', unit: 'cm' },
      { label: lin ? 'Amplitude theory' : 'Linear theory', value: fmt(th.A * 100, 4), unit: 'cm' },
      { label: 'Phase lag δ', value: Number.isFinite(this.lag) ? ((this.lag * 180) / Math.PI).toFixed(1) : '…', unit: `° (th ${((th.delta * 180) / Math.PI).toFixed(1)}°)` },
      { label: 'Power ½F₀ωA sin δ', value: Number.isFinite(this.amp) ? fmt(0.5 * this.P.F0 * this.w * this.amp * Math.sin(this.lag), 3) : '…', unit: 'W' },
      { label: 'Bandwidth γ = c/m', value: (this.P.c / this.P.m).toFixed(3), unit: 'rad/s' },
    ];
  }

  clock() {
    return `t = ${this.t.toFixed(2)} s`;
  }
}
