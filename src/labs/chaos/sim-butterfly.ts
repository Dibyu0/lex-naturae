/** Butterfly effect: N double pendulums started 1e-9 rad apart, rainbow fan, Lyapunov fit. */
import { fmt } from '../../core/math';
import type { Plot, Readout } from '../../core/types';
import { Stepper, deg, rad } from './common';
import type { Env, InsetMode, Ptr, Sim } from './common';
import { arrow, ax2sx, ax2sy, axes, hslCss, inRect, panel, pivotMount, scaleBar, tag } from './draw';
import type { Axes } from './draw';
import { DPEnsemble, Integrator, Lyapunov, dpDeriv, dpEnergy, wrapPi } from './physics';
import type { DPParams, Deriv } from './physics';

const BUCKETS = 36;
const TRAIL_DT = 0.025;

export class ButterflySim implements Sim {
  readonly params = ['g', 'm1', 'm2', 'L1', 'L2', 'damp', 'th1', 'th2', 'count', 'delta'];
  private env: Env;
  private P: DPParams = { m1: 1, m2: 1, L1: 1, L2: 1, g: 9.81, b: 0 };
  private E = new DPEnsemble(1);
  private N = 1;
  private h = 1e-3;
  private t = 0;
  private n = 0;
  private delta = 1e-9;
  private d0 = 1e-9;
  private t0 = 0; // time at which d0 was set
  private ref = new Float64Array(4);
  private sh = new Float64Array(4);
  private ly = new Lyapunov(1e-8, [true, true, false, false]);
  private I = new Integrator(4);
  private f: Deriv;
  private stepper = new Stepper();
  // separation history
  private histT: number[] = [];
  private histD: number[] = [];
  private fit = { n: 0, sx: 0, sy: 0, sxx: 0, sxy: 0 };
  private tSat = NaN;
  // tip trails: ring of K samples per member
  private K = 24;
  private tr = new Float32Array(0);
  private trHead = 0;
  private trLen = 0;
  private trTimer = 0;
  private plotSep: Plot;
  private plotHist: Plot;
  private plotTimer = 0;
  private histTimer = 0;
  private drag: { mode: 'grab' | 'nudge'; bob: 1 | 2; ex: number; ey: number } | null = null;

  constructor(env: Env) {
    this.env = env;
    this.f = dpDeriv(this.P);
    this.plotSep = env.plot({ title: 'Separation log₁₀ ‖δx‖ (first ↔ last pendulum)', type: 'line', series: [{ name: 'measured', color: '#f472b6' }, { name: 'e^{λt} (Benettin λ)', color: '#e2e8f0', dashed: true }], maxPoints: 900, xLabel: 't (s)', height: 140 });
    this.plotHist = env.plot({ title: 'Distribution of the lower-arm angle θ₂', type: 'histogram', series: [{ name: 'pendulums', color: '#a78bfa' }], height: 110 });
  }

  insetMode(): InsetMode {
    return 'side';
  }
  frame(): [number, number, number, number] {
    const R = (this.env.num('L1') + this.env.num('L2')) * 1.08;
    return [-R, -R, R, R * 0.9];
  }

  private readParams() {
    const e = this.env;
    this.P.m1 = e.num('m1');
    this.P.m2 = e.num('m2');
    this.P.L1 = e.num('L1');
    this.P.L2 = e.num('L2');
    this.P.g = e.num('g');
    this.P.b = e.num('damp');
  }

  reset() {
    this.readParams();
    this.N = Math.max(2, Math.round(this.env.num('count')));
    this.E = new DPEnsemble(this.N);
    this.h = this.N > 400 ? 2e-3 : 1e-3;
    this.delta = this.env.num('delta');
    this.setAngles(rad(this.env.num('th1')), rad(this.env.num('th2')));
    this.allocTrails();
  }

  private allocTrails() {
    this.K = Math.max(4, Math.min(60, Math.round(this.env.num('trailLen') / TRAIL_DT), Math.floor(36000 / this.N)));
    this.tr = new Float32Array(this.N * this.K * 2);
    this.trHead = 0;
    this.trLen = 0;
  }

  clearTrails() {
    this.trLen = 0;
  }

  /** place the whole ensemble at (θ1 + iδ, θ2), at rest */
  private setAngles(a: number, b: number) {
    const { E, N } = this;
    for (let i = 0; i < N; i++) {
      E.t1[i] = a + (i - (N - 1) / 2) * this.delta;
      E.t2[i] = b;
      E.w1[i] = 0;
      E.w2[i] = 0;
    }
    this.t = 0;
    this.n = 0;
    this.restartMeasure();
  }

  private restartMeasure() {
    const { E } = this;
    this.ref.set([E.t1[0], E.t2[0], E.w1[0], E.w2[0]]);
    this.ly.reset();
    this.ly.seed(this.ref, this.sh);
    this.d0 = this.sep();
    this.t0 = this.t;
    this.histT = [];
    this.histD = [];
    this.fit = { n: 0, sx: 0, sy: 0, sxx: 0, sxy: 0 };
    this.tSat = NaN;
    this.plotSep.clear();
  }

  /** phase-space distance between the first and last member */
  private sep() {
    const { E, N } = this;
    const j = N - 1;
    const a = wrapPi(E.t1[j] - E.t1[0]), b = wrapPi(E.t2[j] - E.t2[0]), c = E.w1[j] - E.w1[0], d = E.w2[j] - E.w2[0];
    return Math.sqrt(a * a + b * b + c * c + d * d);
  }

  onParam(key: string) {
    if (['m1', 'm2', 'L1', 'L2', 'g', 'damp'].includes(key)) {
      this.readParams();
      this.restartMeasure();
      if (key === 'L1' || key === 'L2') this.env.refit();
    } else if (key === 'trailLen') this.allocTrails();
  }

  update(dt: number) {
    const h = this.h;
    this.stepper.run(dt, h, this.env.deadline, () => {
      this.E.step(this.P, h);
      this.I.rk4(this.f, 0, this.ref, h);
      this.I.rk4(this.f, 0, this.sh, h);
      this.t += h;
      this.n++;
      if (this.n % 25 === 0) this.ly.renormalize(this.ref, this.sh, 25 * h);
    });
    // trails
    this.trTimer += dt;
    if (this.trTimer >= TRAIL_DT) {
      this.trTimer = 0;
      const { E, N, K, P } = this;
      const base = this.trHead * N * 2;
      for (let i = 0; i < N; i++) {
        const x1 = P.L1 * Math.sin(E.t1[i]), y1 = -P.L1 * Math.cos(E.t1[i]);
        this.tr[base + i * 2] = x1 + P.L2 * Math.sin(E.t2[i]);
        this.tr[base + i * 2 + 1] = y1 - P.L2 * Math.cos(E.t2[i]);
      }
      this.trHead = (this.trHead + 1) % K;
      this.trLen = Math.min(K, this.trLen + 1);
    }
    // separation history & fit
    this.plotTimer += dt;
    if (this.plotTimer > 0.05) {
      this.plotTimer = 0;
      const d = Math.max(1e-300, this.sep());
      const tt = this.t - this.t0;
      this.histT.push(tt);
      this.histD.push(Math.log10(d));
      if (this.histT.length > 4000) {
        this.histT.splice(0, 1000);
        this.histD.splice(0, 1000);
      }
      if (d > 30 * this.d0 && d < 0.03) {
        const F = this.fit, ly = Math.log(d);
        F.n++; F.sx += tt; F.sy += ly; F.sxx += tt * tt; F.sxy += tt * ly;
      }
      if (Number.isNaN(this.tSat) && d > 0.5) this.tSat = tt;
      const lam = this.ly.lambda;
      this.plotSep.push(tt, [Math.log10(d), Number.isFinite(lam) && this.ly.time > 2 ? Math.min(1, Math.log10(this.d0) + (lam * tt) / Math.LN10) : NaN]);
    }
    this.histTimer += dt;
    if (this.histTimer > 0.25) {
      this.histTimer = 0;
      const bins = new Float64Array(48);
      for (let i = 0; i < this.N; i++) {
        const b = Math.floor(((wrapPi(this.E.t2[i]) + Math.PI) / (2 * Math.PI)) * 48);
        bins[Math.min(47, Math.max(0, b))]++;
      }
      this.plotHist.setHistogram(bins, -180, 180);
    }
  }

  private fitLambda() {
    const F = this.fit;
    if (F.n < 8) return NaN;
    const den = F.n * F.sxx - F.sx * F.sx;
    return den > 0 ? (F.n * F.sxy - F.sx * F.sy) / den : NaN;
  }

  render() {
    const { ctx, cam } = this.env;
    const { E, N, P } = this;
    const [px, py] = cam.toScreen(0, 0);
    const z = cam.zoom;
    ctx.strokeStyle = 'rgba(160,180,220,0.06)';
    ctx.setLineDash([2, 6]);
    ctx.beginPath();
    ctx.arc(px, py, (P.L1 + P.L2) * z, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    const alpha = Math.min(0.5, Math.max(0.035, 9 / N));
    // tip trails
    if (this.env.bool('trails') && this.trLen > 1) {
      const K = this.K, L = this.trLen;
      ctx.lineWidth = 1;
      for (let b = 0; b < BUCKETS; b++) {
        ctx.strokeStyle = hslCss(b / BUCKETS, 0.95, 0.6, alpha * 0.8);
        ctx.beginPath();
        for (let i = Math.floor((b * N) / BUCKETS); i < Math.floor(((b + 1) * N) / BUCKETS); i++) {
          for (let s = 0; s < L; s++) {
            const slot = (this.trHead - L + s + K) % K;
            const k = (slot * N + i) * 2;
            const x = px + this.tr[k] * z, y = py - this.tr[k + 1] * z;
            if (s === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
      }
    }
    // arms
    ctx.lineWidth = 1.6;
    ctx.lineCap = 'round';
    for (let b = 0; b < BUCKETS; b++) {
      ctx.strokeStyle = hslCss(b / BUCKETS, 0.9, 0.6, alpha);
      ctx.beginPath();
      for (let i = Math.floor((b * N) / BUCKETS); i < Math.floor(((b + 1) * N) / BUCKETS); i++) {
        const x1 = P.L1 * Math.sin(E.t1[i]), y1 = -P.L1 * Math.cos(E.t1[i]);
        const x2 = x1 + P.L2 * Math.sin(E.t2[i]), y2 = y1 - P.L2 * Math.cos(E.t2[i]);
        ctx.moveTo(px, py);
        ctx.lineTo(px + x1 * z, py - y1 * z);
        ctx.lineTo(px + x2 * z, py - y2 * z);
      }
      ctx.stroke();
    }
    // bobs
    const r = Math.max(2, Math.min(6, 0.035 * z));
    for (let b = 0; b < BUCKETS; b++) {
      ctx.fillStyle = hslCss(b / BUCKETS, 0.95, 0.62, Math.min(0.9, alpha * 3));
      ctx.beginPath();
      for (let i = Math.floor((b * N) / BUCKETS); i < Math.floor(((b + 1) * N) / BUCKETS); i++) {
        const x1 = P.L1 * Math.sin(E.t1[i]), y1 = -P.L1 * Math.cos(E.t1[i]);
        const x2 = x1 + P.L2 * Math.sin(E.t2[i]), y2 = y1 - P.L2 * Math.cos(E.t2[i]);
        const sx = px + x2 * z, sy = py - y2 * z;
        ctx.moveTo(sx + r, sy);
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        const ux = px + x1 * z, uy = py - y1 * z;
        ctx.moveTo(ux + r * 0.7, uy);
        ctx.arc(ux, uy, r * 0.7, 0, Math.PI * 2);
      }
      ctx.fill();
    }
    ctx.restore();
    pivotMount(ctx, px, py, 1);

    if (this.drag?.mode === 'nudge') {
      const d = this.drag;
      const x1 = P.L1 * Math.sin(E.t1[0]), y1 = -P.L1 * Math.cos(E.t1[0]);
      const bx = d.bob === 1 ? x1 : x1 + P.L2 * Math.sin(E.t2[0]), by = d.bob === 1 ? y1 : y1 - P.L2 * Math.cos(E.t2[0]);
      const [sx, sy] = cam.toScreen(bx, by);
      const [tx, ty] = cam.toScreen(d.ex, d.ey);
      arrow(ctx, sx, sy, tx, ty, this.env.accent, 2.5, `Δv ${(Math.hypot(d.ex - bx, d.ey - by) * 3).toFixed(2)} m/s`);
    }
    const m = this.env.main;
    const tt = this.t - this.t0;
    const d = this.sep();
    tag(ctx, `${N} pendulums · δθ₁ = ${this.delta.toExponential(0)} rad · spread ${d.toExponential(1)}`, m.x + 12, m.y + 12, '#cfd6e4');
    if (!Number.isNaN(this.tSat)) tag(ctx, `diverged after ${this.tSat.toFixed(1)} s`, m.x + 12, m.y + 34, '#f472b6');
    else if (tt < 1.5) tag(ctx, 'all pendulums start (almost) identical…', m.x + 12, m.y + 34, '#9aa3b5');
    scaleBar(ctx, m.x + 12, m.y + m.h - 6, cam.zoom);
    this.renderInset();
  }

  private renderInset() {
    const r = this.env.inset;
    if (!r) return;
    const { ctx } = this.env;
    const a = panel(ctx, r, 'Divergence', this.env.accent, 'log₁₀ ‖δx(t)‖');
    const T = this.histT;
    const tmax = Math.max(20, T.length ? T[T.length - 1] * 1.05 : 0);
    const ymin = Math.floor(Math.log10(Math.max(1e-300, this.d0))) - 1;
    const A: Axes = { x0: 0, x1: tmax, y0: ymin, y1: 1.5 };
    axes(ctx, a, A, 't (s)', 'log₁₀ ‖δx‖');
    ctx.save();
    ctx.beginPath();
    ctx.rect(a.x, a.y, a.w, a.h);
    ctx.clip();
    // saturation band
    const ys = ax2sy(a, A, Math.log10(Math.PI));
    ctx.fillStyle = 'rgba(244,114,182,0.06)';
    ctx.fillRect(a.x, a.y, a.w, ys - a.y);
    ctx.fillStyle = 'rgba(244,114,182,0.6)';
    ctx.font = '9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillText('saturated (size of phase space)', a.x + a.w - 4, ys - 2);
    // theory line
    const lam = this.ly.lambda;
    const lf = this.fitLambda();
    const useL = Number.isFinite(lf) ? lf : lam;
    if (Number.isFinite(useL) && useL > 0) {
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = 'rgba(226,232,240,0.6)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      const y0 = Math.log10(this.d0);
      ctx.moveTo(ax2sx(a, A, 0), ax2sy(a, A, y0));
      const tEnd = Math.min(tmax, (1.5 - y0) * Math.LN10 / useL);
      ctx.lineTo(ax2sx(a, A, tEnd), ax2sy(a, A, y0 + (useL * tEnd) / Math.LN10));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // measured
    ctx.strokeStyle = '#f472b6';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < T.length; i++) {
      const x = ax2sx(a, A, T[i]), y = ax2sy(a, A, this.histD[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
    ctx.font = '10.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = '#e2e8f0';
    const txt = Number.isFinite(lf) ? `slope fit  λ = ${lf.toFixed(2)} s⁻¹` : 'slope fit  λ = …';
    ctx.fillText(txt, a.x + a.w - 8, a.y + a.h - 36);
    ctx.fillStyle = 'rgba(160,172,200,0.75)';
    ctx.fillText(`Benettin λ₁ = ${this.ly.time > 3 ? lam.toFixed(2) : '…'} s⁻¹`, a.x + a.w - 8, a.y + a.h - 20);
  }

  // ───────────────────────────────────────────── interaction
  private bob0() {
    const { E, P } = this;
    const x1 = P.L1 * Math.sin(E.t1[0]), y1 = -P.L1 * Math.cos(E.t1[0]);
    return { x1, y1, x2: x1 + P.L2 * Math.sin(E.t2[0]), y2: y1 - P.L2 * Math.cos(E.t2[0]) };
  }

  down(p: Ptr, tool: string): boolean {
    if (inRect(this.env.inset, p.sx, p.sy)) return false;
    if (tool === 'perturb') {
      const { E, N } = this;
      for (let i = 0; i < N; i++) E.t1[i] += (Math.random() - 0.5) * 2 * this.delta;
      this.restartMeasure();
      this.env.host.toast(`Every pendulum kicked by ±${this.delta.toExponential(0)} rad`);
      return false;
    }
    if (tool !== 'grab' && tool !== 'nudge') return false;
    const B = this.bob0();
    const [ax, ay] = this.env.cam.toScreen(B.x1, B.y1);
    const [bx, by] = this.env.cam.toScreen(B.x2, B.y2);
    const d1 = Math.hypot(p.sx - ax, p.sy - ay), d2 = Math.hypot(p.sx - bx, p.sy - by);
    if (Math.min(d1, d2) > 50) return false;
    this.drag = { mode: tool, bob: d2 <= d1 ? 2 : 1, ex: p.wx, ey: p.wy };
    if (tool === 'grab') this.move(p);
    return true;
  }

  move(p: Ptr) {
    const d = this.drag;
    if (!d) return;
    d.ex = p.wx;
    d.ey = p.wy;
    if (d.mode !== 'grab') return;
    const { E } = this;
    let a = E.t1[0] + ((this.N - 1) / 2) * this.delta, b = E.t2[0];
    if (d.bob === 1) a = Math.atan2(p.wx, -p.wy);
    else {
      const B = this.bob0();
      b = Math.atan2(p.wx - B.x1, -(p.wy - B.y1));
    }
    this.setAngles(a, b);
    this.clearTrails();
    this.env.host.setStatus(`θ₁ = ${deg(wrapPi(a)).toFixed(1)}°   θ₂ = ${deg(wrapPi(b)).toFixed(1)}° for all ${this.N} pendulums — release to start`);
  }

  up() {
    const d = this.drag;
    this.drag = null;
    if (!d || d.mode !== 'nudge') return;
    const B = this.bob0();
    const bx = d.bob === 1 ? B.x1 : B.x2, by = d.bob === 1 ? B.y1 : B.y2;
    const dvx = (d.ex - bx) * 3, dvy = (d.ey - by) * 3;
    const { E, N, P } = this;
    const tmp = new Float64Array(4);
    for (let i = 0; i < N; i++) {
      tmp[0] = E.t1[i]; tmp[1] = E.t2[i]; tmp[2] = E.w1[i]; tmp[3] = E.w2[i];
      const m = d.bob === 1 ? P.m1 : P.m2;
      // same impulse for every member
      const t1 = tmp[0], t2 = tmp[1];
      const p1 = m * (dvx * P.L1 * Math.cos(t1) + dvy * P.L1 * Math.sin(t1));
      const p2 = d.bob === 2 ? m * (dvx * P.L2 * Math.cos(t2) + dvy * P.L2 * Math.sin(t2)) : 0;
      const c = Math.cos(t1 - t2);
      const M11 = (P.m1 + P.m2) * P.L1 * P.L1, M12 = P.m2 * P.L1 * P.L2 * c, M22 = P.m2 * P.L2 * P.L2;
      const det = M11 * M22 - M12 * M12;
      E.w1[i] += (M22 * p1 - M12 * p2) / det;
      E.w2[i] += (M11 * p2 - M12 * p1) / det;
    }
    this.restartMeasure();
  }

  readouts(): Readout[] {
    const d = this.sep();
    const lam = this.ly.lambda;
    const lf = this.fitLambda();
    const L = Number.isFinite(lf) ? lf : lam;
    const en = dpEnergy(this.P, this.E.t1[0], this.E.t2[0], this.E.w1[0], this.E.w2[0]);
    const Vmin = -(this.P.m1 + this.P.m2) * this.P.g * this.P.L1 - this.P.m2 * this.P.g * this.P.L2;
    return [
      { label: 'Pendulums', value: String(this.N) },
      { label: 'Initial spread', value: fmt(this.d0, 2), unit: 'rad' },
      { label: 'Separation ‖δx‖', value: fmt(d, 3), color: d > 0.5 ? '#f472b6' : undefined },
      { label: 'Growth factor', value: `10^${Math.log10(Math.max(1e-300, d / this.d0)).toFixed(1)}` },
      { label: 'λ (fit of slope)', value: Number.isFinite(lf) ? fmt(lf, 3) : '…', unit: 's⁻¹' },
      { label: 'λ₁ (Benettin)', value: this.ly.time > 3 ? fmt(lam, 3) : '…', unit: 's⁻¹' },
      { label: 'Horizon ln(0.5/δ₀)/λ', value: L > 0 ? fmt(Math.log(0.5 / this.d0) / L, 3) : '—', unit: 's' },
      { label: 'Energy (member 0)', value: fmt(en.T + en.V - Vmin), unit: 'J' },
    ];
  }

  clock() {
    return `t = ${this.t.toFixed(2)} s`;
  }
}
