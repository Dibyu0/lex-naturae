/** Pendulum wave: N pendulums whose periods realign after Γ seconds, rendered in 3-D. */
import { fmt } from '../../core/math';
import type { Plot, Readout } from '../../core/types';
import { Stepper, deg, rad } from './common';
import type { Env, InsetMode, Ptr, Sim } from './common';
import { ax2sx, ax2sy, axes, ballFast, inRect, panel, rgba, tag } from './draw';
import type { Axes, RGB } from './draw';
import { PendulumBank, lengthForPeriod, pendulumPeriod } from './physics';

const H = 1e-3;

export class WaveSim implements Sim {
  readonly params = ['g', 'npend', 'cycles', 'Gamma', 'amp', 'dyn', 'design'];
  private env: Env;
  private B = new PendulumBank(15);
  private N = 15;
  private L = new Float64Array(15);
  private Tn = new Float64Array(15);
  private g = 9.81;
  private Gamma = 60;
  private amp = 0.26;
  private t = 0;
  private stepper = new Stepper();
  private yaw = -0.62;
  private pitch = 0.38;
  private sp = 0.05;
  private Lmax = 0.35;
  private colors: RGB[] = [];
  private histT: number[] = [];
  private histR: number[] = [];
  private R = 1;
  private lastCross = NaN;
  private Tmeas = NaN;
  private prevTh0 = 0;
  private swings = 0;
  private plotR: Plot;
  private plotPh: Plot;
  private plotTimer = 0;
  private drag: { mode: 'board' | 'rotate' | 'nudge'; sx: number; sy: number; v0: number; v1: number; idx: number; ex: number; ey: number } | null = null;

  constructor(env: Env) {
    this.env = env;
    this.plotR = env.plot({ title: 'Coherence R(t) = |⟨e^{iφₙ}⟩|', type: 'line', series: [{ name: 'R', color: '#4ade80' }], maxPoints: 1200, yMin: 0, yMax: 1, xLabel: 't (s)' });
    this.plotPh = env.plot({ title: 'Phase of each pendulum', type: 'xy', series: [{ name: 'φₙ', color: '#fbbf24', points: true }], xLabel: 'pendulum n', yLabel: 'φ (rad)', yMin: -Math.PI, yMax: Math.PI, height: 110 });
  }

  insetMode(): InsetMode {
    return 'side';
  }

  private project(X: number, Y: number, Z: number): [number, number, number] {
    const cy = -this.Lmax * 0.55;
    const y0 = Y - cy;
    const c = Math.cos(this.yaw), s = Math.sin(this.yaw);
    const x1 = X * c + Z * s, z1 = -X * s + Z * c;
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const y2 = y0 * cp - z1 * sp, z2 = y0 * sp + z1 * cp;
    const D = Math.max(1.2, (this.N * this.sp) * 2.6);
    const k = D / Math.max(0.2, D - z2);
    return [x1 * k, y2 * k, z2];
  }

  frame(): [number, number, number, number] {
    const w = (this.N * this.sp) / 2 + this.sp, base = -this.Lmax - 0.1;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const X of [-w, w]) for (const Y of [0.04, base]) for (const Z of [-this.Lmax * 0.6, this.Lmax * 0.6]) {
      const [px, py] = this.project(X, Y, Z);
      x0 = Math.min(x0, px); x1 = Math.max(x1, px); y0 = Math.min(y0, py); y1 = Math.max(y1, py);
    }
    return [x0, y0, x1, y1];
  }

  private design() {
    const e = this.env;
    this.N = Math.round(e.num('npend'));
    this.g = Math.max(0.01, e.num('g'));
    this.Gamma = e.num('Gamma');
    this.amp = rad(e.num('amp'));
    const K = Math.round(e.num('cycles'));
    const corrected = e.str('design') === 'corrected';
    this.B = new PendulumBank(this.N);
    this.L = new Float64Array(this.N);
    this.Tn = new Float64Array(this.N);
    this.colors = [];
    for (let n = 0; n < this.N; n++) {
      const T = this.Gamma / (K + n);
      this.Tn[n] = T;
      this.L[n] = corrected ? lengthForPeriod(T, this.g, this.amp) : this.g * Math.pow(T / (2 * Math.PI), 2);
      this.B.k[n] = this.g / this.L[n];
      this.colors.push(hsl3((n / this.N) * 0.85, 0.75, 0.58));
    }
    this.Lmax = this.L[0];
    this.sp = Math.max(0.03, this.Lmax * 0.17);
    this.B.linear = e.str('dyn') === 'linear';
  }

  reset() {
    this.design();
    this.release(this.amp);
    this.env.refit();
  }

  private release(amp: number) {
    for (let n = 0; n < this.N; n++) {
      this.B.th[n] = amp;
      this.B.om[n] = 0;
    }
    this.t = 0;
    this.histT = [];
    this.histR = [];
    this.plotR.clear();
    this.lastCross = NaN;
    this.Tmeas = NaN;
    this.prevTh0 = amp;
    this.swings = 0;
  }

  clearTrails() {
    this.histT = [];
    this.histR = [];
  }

  onParam(key: string) {
    if (key === 'dyn') this.B.linear = this.env.str('dyn') === 'linear';
    else if (key === 'g') {
      // keep lengths, change frequencies: the realignment is broken until reset
      this.g = Math.max(0.01, this.env.num('g'));
      for (let n = 0; n < this.N; n++) this.B.k[n] = this.g / this.L[n];
    } else if (['npend', 'cycles', 'Gamma', 'amp', 'design'].includes(key)) this.reset();
  }

  private coherence(): number {
    let cs = 0, sn = 0;
    for (let n = 0; n < this.N; n++) {
      const W = (2 * Math.PI) / this.Tn[n];
      const ph = Math.atan2(-this.B.om[n] / W, this.B.th[n]);
      cs += Math.cos(ph);
      sn += Math.sin(ph);
    }
    return Math.hypot(cs, sn) / this.N;
  }

  update(dt: number) {
    this.stepper.run(dt, H, this.env.deadline, () => {
      this.B.step(H);
      this.t += H;
      const th = this.B.th[0];
      // period of the longest pendulum from downward zero crossings (linear interpolation)
      if (this.prevTh0 > 0 && th <= 0) {
        const tc = this.t - H + (H * this.prevTh0) / (this.prevTh0 - th);
        if (Number.isFinite(this.lastCross)) this.Tmeas = tc - this.lastCross;
        this.lastCross = tc;
        this.swings++;
      }
      this.prevTh0 = th;
    });
    this.R = this.coherence();
    this.plotTimer += dt;
    if (this.plotTimer > 0.1) {
      this.plotTimer = 0;
      this.histT.push(this.t);
      this.histR.push(this.R);
      if (this.histT.length > 6000) {
        this.histT.splice(0, 1000);
        this.histR.splice(0, 1000);
      }
      this.plotR.push(this.t, [this.R]);
      const xs: number[] = [], ys: number[] = [];
      for (let n = 0; n < this.N; n++) {
        const W = (2 * Math.PI) / this.Tn[n];
        xs.push(n + 1);
        ys.push(Math.atan2(-this.B.om[n] / W, this.B.th[n]));
      }
      this.plotPh.setSeries(0, xs, ys);
    }
  }

  private bobPos(n: number): [number, number, number] {
    const x = (n - (this.N - 1) / 2) * this.sp;
    const th = this.B.th[n];
    return [x, -this.L[n] * Math.cos(th), this.L[n] * Math.sin(th)];
  }

  render() {
    const { ctx, cam } = this.env;
    const S = (X: number, Y: number, Z: number) => {
      const [px, py, d] = this.project(X, Y, Z);
      const [sx, sy] = cam.toScreen(px, py);
      return [sx, sy, d] as [number, number, number];
    };
    const w = (this.N * this.sp) / 2 + this.sp * 0.6;
    const base = -this.Lmax - 0.1;
    const zr = this.Lmax * 0.62;
    // base plate
    const c1 = S(-w, base, -zr), c2 = S(w, base, -zr), c3 = S(w, base, zr), c4 = S(-w, base, zr);
    const gp = ctx.createLinearGradient(c1[0], c1[1], c3[0], c3[1]);
    gp.addColorStop(0, '#0f141d');
    gp.addColorStop(1, '#151b26');
    ctx.fillStyle = gp;
    ctx.strokeStyle = 'rgba(160,180,220,0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(c1[0], c1[1]);
    ctx.lineTo(c2[0], c2[1]);
    ctx.lineTo(c3[0], c3[1]);
    ctx.lineTo(c4[0], c4[1]);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    // grid lines on plate (swing direction)
    ctx.strokeStyle = 'rgba(160,180,220,0.05)';
    for (let k = -4; k <= 4; k++) {
      const a = S(-w, base, (k / 4) * zr), b = S(w, base, (k / 4) * zr);
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }
    // shadows
    ctx.save();
    for (let n = 0; n < this.N; n++) {
      const [x, , z] = this.bobPos(n);
      const s = S(x, base, z);
      const r = (this.sp * 0.42 * cam.zoom) * 1.1;
      const g = ctx.createRadialGradient(s[0], s[1], 0, s[0], s[1], r * 1.6);
      g.addColorStop(0, 'rgba(0,0,0,0.55)');
      g.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.ellipse(s[0], s[1], r * 1.6, r * 0.7, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    // posts
    for (const X of [-w, w]) {
      const a = S(X, 0.02, 0), b = S(X, base, 0);
      ctx.strokeStyle = '#2a3343';
      ctx.lineWidth = 6;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
      ctx.strokeStyle = 'rgba(200,210,230,0.25)';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    // top bar
    const ta = S(-w, 0.01, 0), tb = S(w, 0.01, 0);
    ctx.strokeStyle = '#3a4558';
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.moveTo(ta[0], ta[1]);
    ctx.lineTo(tb[0], tb[1]);
    ctx.stroke();
    ctx.strokeStyle = 'rgba(230,236,248,0.35)';
    ctx.lineWidth = 2;
    ctx.stroke();
    // pendulums, back to front
    const order = Array.from({ length: this.N }, (_, i) => i).map((n) => {
      const [x, y, z] = this.bobPos(n);
      return { n, x, y, z, d: this.project(x, y, z)[2] };
    });
    order.sort((a, b) => a.d - b.d);
    const rr = this.sp * 0.4;
    for (const o of order) {
      const s = S(o.x, o.y, o.z);
      const a1 = S(o.x - this.sp * 0.42, 0, 0), a2 = S(o.x + this.sp * 0.42, 0, 0);
      ctx.strokeStyle = 'rgba(210,218,235,0.55)';
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.moveTo(a1[0], a1[1]);
      ctx.lineTo(s[0], s[1]);
      ctx.lineTo(a2[0], a2[1]);
      ctx.stroke();
      const k = this.project(o.x, o.y, o.z);
      const D = Math.max(1.2, this.N * this.sp * 2.6);
      const persp = D / Math.max(0.2, D - k[2]);
      const r = Math.max(3, rr * persp * cam.zoom);
      ballFast(ctx, s[0], s[1], r, this.colors[o.n]);
    }
    const m = this.env.main;
    const tm = this.t % this.Gamma;
    tag(ctx, `t mod Γ = ${tm.toFixed(1)} s · realigns in ${(this.Gamma - tm).toFixed(1)} s`, m.x + 12, m.y + 12, '#cfd6e4');
    if (this.drag?.mode === 'board') tag(ctx, `release angle θ₀ = ${deg(this.B.th[0]).toFixed(1)}°`, m.x + 12, m.y + 34, this.env.accent);
    this.renderInset();
  }

  private renderInset() {
    const r = this.env.inset;
    if (!r) return;
    const { ctx } = this.env;
    panel(ctx, r, 'Top view & coherence', this.env.accent, `${this.N} pendulums`);
    // top view (looking down): x along the bar, z = swing displacement
    const top = { x: r.x + 40, y: r.y + 34, w: r.w - 54, h: (r.h - 70) * 0.5 };
    const zmax = this.Lmax * Math.sin(Math.min(1.4, this.amp * 1.15)) || 0.05;
    const At: Axes = { x0: 0.5, x1: this.N + 0.5, y0: -zmax, y1: zmax };
    axes(ctx, top, At, 'pendulum n', 'x (m)');
    ctx.strokeStyle = 'rgba(255,255,255,0.25)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let n = 0; n < this.N; n++) {
      const z = this.L[n] * Math.sin(this.B.th[n]);
      const x = ax2sx(top, At, n + 1), y = ax2sy(top, At, z);
      if (n === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    for (let n = 0; n < this.N; n++) {
      const z = this.L[n] * Math.sin(this.B.th[n]);
      ballFast(ctx, ax2sx(top, At, n + 1), ax2sy(top, At, z), Math.max(3, Math.min(7, top.w / this.N / 2.6)), this.colors[n]);
    }
    // coherence history
    const bot = { x: r.x + 40, y: top.y + top.h + 30, w: r.w - 54, h: r.y + r.h - (top.y + top.h + 30) - 22 };
    const tmax = Math.max(this.Gamma * 1.05, this.t * 1.02);
    const Ab: Axes = { x0: 0, x1: tmax, y0: 0, y1: 1.05 };
    axes(ctx, bot, Ab, 't (s)', 'R');
    ctx.save();
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = 'rgba(251,191,36,0.45)';
    for (let k = 1; k * this.Gamma <= tmax + 1e-9; k++) {
      for (const f of [0.5, 1]) {
        const xx = ax2sx(bot, Ab, (k - 1 + f) * this.Gamma);
        ctx.beginPath();
        ctx.moveTo(xx, bot.y);
        ctx.lineTo(xx, bot.y + bot.h);
        ctx.stroke();
      }
    }
    ctx.restore();
    ctx.strokeStyle = rgba(this.env.accentRGB, 0.95);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < this.histT.length; i++) {
      const x = ax2sx(bot, Ab, this.histT[i]), y = ax2sy(bot, Ab, this.histR[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.font = '9.5px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(251,191,36,0.7)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('Γ/2', ax2sx(bot, Ab, this.Gamma / 2), bot.y + 2);
    ctx.fillText('Γ', ax2sx(bot, Ab, this.Gamma), bot.y + 2);
  }

  // ───────────────────────────────────────────── interaction
  private nearest(p: Ptr): number {
    let best = -1, bd = 32;
    for (let n = 0; n < this.N; n++) {
      const [x, y, z] = this.bobPos(n);
      const [px, py] = this.project(x, y, z);
      const [sx, sy] = this.env.cam.toScreen(px, py);
      const d = Math.hypot(sx - p.sx, sy - p.sy);
      if (d < bd) {
        bd = d;
        best = n;
      }
    }
    return best;
  }

  down(p: Ptr, tool: string): boolean {
    if (inRect(this.env.inset, p.sx, p.sy)) return false;
    if (tool === 'perturb') {
      for (let n = 0; n < this.N; n++) this.B.om[n] += (Math.random() - 0.5) * 0.02;
      this.env.host.toast('Every pendulum kicked by a random ±0.01 rad/s');
      return false;
    }
    const idx = this.nearest(p);
    if (tool === 'nudge') {
      if (idx < 0) return false;
      this.drag = { mode: 'nudge', sx: p.sx, sy: p.sy, v0: 0, v1: 0, idx, ex: p.sx, ey: p.sy };
      return true;
    }
    if (tool === 'grab' && idx >= 0) {
      this.drag = { mode: 'board', sx: p.sx, sy: p.sy, v0: this.B.th[0], v1: 0, idx, ex: p.sx, ey: p.sy };
      return true;
    }
    if (tool === 'grab' || tool === 'orbit') {
      this.drag = { mode: 'rotate', sx: p.sx, sy: p.sy, v0: this.yaw, v1: this.pitch, idx: -1, ex: p.sx, ey: p.sy };
      return true;
    }
    return false;
  }

  move(p: Ptr) {
    const d = this.drag;
    if (!d) return;
    d.ex = p.sx;
    d.ey = p.sy;
    if (d.mode === 'rotate') {
      this.yaw = d.v0 + (p.sx - d.sx) * 0.006;
      this.pitch = Math.max(-0.2, Math.min(1.45, d.v1 + (p.sy - d.sy) * 0.006));
    } else if (d.mode === 'board') {
      // the release board: drag sideways to set the common release angle
      const a = Math.max(0, Math.min(rad(60), d.v0 + (p.sx - d.sx) * 0.004 - (p.sy - d.sy) * 0.002));
      for (let n = 0; n < this.N; n++) {
        this.B.th[n] = a;
        this.B.om[n] = 0;
      }
      this.env.host.setStatus(`release board at θ₀ = ${deg(a).toFixed(1)}° — let go to release all ${this.N} pendulums together`);
    }
  }

  up() {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    if (d.mode === 'board') {
      const a = this.B.th[0];
      this.env.host.setParam('amp', Math.max(1, Math.round(deg(a) * 2) / 2), true);
      this.design();
      this.release(a);
    } else if (d.mode === 'nudge') {
      this.B.om[d.idx] += (d.ex - d.sx) * 0.01;
    }
  }

  readouts(): Readout[] {
    const T0 = pendulumPeriod(this.L[0], this.g, this.amp);
    const Tsmall = 2 * Math.PI * Math.sqrt(this.L[0] / this.g);
    return [
      { label: 'Realigns in', value: (this.Gamma - (this.t % this.Gamma)).toFixed(1), unit: 's' },
      { label: 'Coherence R', value: this.R.toFixed(3), color: this.R > 0.97 ? '#4ade80' : undefined },
      { label: 'Lengths', value: `${(this.L[this.N - 1] * 100).toFixed(1)}–${(this.L[0] * 100).toFixed(1)}`, unit: 'cm' },
      { label: 'Longest: T measured', value: Number.isFinite(this.Tmeas) ? this.Tmeas.toFixed(4) : '…', unit: 's' },
      { label: 'T exact (AGM)', value: T0.toFixed(4), unit: 's' },
      { label: 'T design Γ/K', value: this.Tn[0].toFixed(4), unit: 's' },
      { label: '2π√(L/g)', value: Tsmall.toFixed(4), unit: 's' },
      { label: 'Swings (longest)', value: `${this.swings}`, unit: `of ${Math.round(this.env.num('cycles'))} per Γ` },
    ].map((r) => ({ ...r, value: r.value === 'NaN' ? '—' : r.value })) as Readout[];
  }

  clock() {
    return `t = ${fmt(this.t, 4)} s`;
  }
}

function hsl3(h: number, s: number, l: number): RGB {
  const a = s * Math.min(l, 1 - l);
  const f = (n: number) => {
    const k = (n + h * 12) % 12;
    return 255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)));
  };
  return [f(0), f(8), f(4)];
}
