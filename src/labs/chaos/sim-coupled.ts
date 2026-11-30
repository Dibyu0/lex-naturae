/** Coupled pendulums / spring chain: beats, normal modes, mode spectrum, energy kymograph. */
import { drift, fmt } from '../../core/math';
import type { Plot, Readout } from '../../core/types';
import { Stepper, Trail, deg, drawTrail, rad } from './common';
import type { Env, InsetMode, Ptr, Sim } from './common';
import { METAL, arrow, ax2sx, ax2sy, axes, beam, bearing, coilSpring, inRect, metalBall, panel, rgba, rod, scaleBar, tag } from './draw';
import type { Axes, RGB } from './draw';
import { Integrator, chainDeriv, chainEnergy, chainModes } from './physics';
import type { ChainParams, Deriv } from './physics';

const H = 1e-3;
const KY = 360; // kymograph columns
const KY_DT = 0.1;

function mix(a: RGB, b: RGB, t: number): RGB {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

export class CoupledSim implements Sim {
  readonly params = ['g', 'ncoup', 'mc', 'Lc', 'kc', 'dampc', 'mode', 'excite', 'pluck'];
  private env: Env;
  private P: ChainParams = { N: 2, m: 1, L: 1, k: 1, a: 0.6, g: 9.81, b: 0 };
  private y = new Float64Array(4);
  private Q = new Float64Array(2);
  private f: Deriv;
  private I = new Integrator(4);
  private t = 0;
  private stepper = new Stepper();
  private per = new Float64Array(2);
  private E0 = 0;
  private modes = chainModes(2, 9.81, 1, 1, 1);
  private modeE = new Float64Array(2);
  private trails: Trail[] = [];
  private ky = new Float32Array(KY * 2);
  private kyHead = 0;
  private kyLen = 0;
  private kyTimer = 0;
  private kyImg: HTMLCanvasElement | null = null;
  private hist1: number[] = [];
  private hist2: number[] = [];
  private histT: number[] = [];
  private transfer = NaN;
  private seenMax = false;
  private plotE: Plot;
  private plotM: Plot;
  private plotTimer = 0;
  private n = 0;
  private drag: { mode: 'grab' | 'nudge'; i: number; ex: number; ey: number } | null = null;

  constructor(env: Env) {
    this.env = env;
    this.f = chainDeriv(this.P, this.Q);
    this.plotE = env.plot({ title: 'Energy of pendulum 1 and 2 (J)', type: 'line', series: [{ name: 'E₁', color: '#7cc4ff' }, { name: 'E₂', color: '#ffb86b' }], maxPoints: 700, xLabel: 't (s)' });
    this.plotM = env.plot({ title: 'Energy in each linear normal mode', type: 'histogram', series: [{ name: 'mode energy', color: '#4ade80' }], height: 110 });
  }

  insetMode(): InsetMode {
    return 'side';
  }
  frame(): [number, number, number, number] {
    const N = Math.round(this.env.num('ncoup')), L = this.env.num('Lc');
    const a = L * Math.min(0.6, Math.max(0.12, 2.4 / N));
    const w = ((N - 1) * a) / 2 + L * 0.45;
    return [-w, -L * 1.25, w, L * 0.25];
  }

  private readParams() {
    const e = this.env;
    const N = Math.round(e.num('ncoup'));
    this.P.N = N;
    this.P.m = e.num('mc');
    this.P.L = e.num('Lc');
    this.P.k = e.num('kc');
    this.P.g = e.num('g');
    this.P.b = e.num('dampc');
    this.P.a = this.P.L * Math.min(0.6, Math.max(0.12, 2.4 / N));
    this.modes = chainModes(N, this.P.g, this.P.L, this.P.k, this.P.m);
  }

  reset() {
    this.readParams();
    const N = this.P.N;
    if (this.y.length !== 2 * N) {
      this.y = new Float64Array(2 * N);
      this.Q = new Float64Array(N);
      this.f = chainDeriv(this.P, this.Q);
      this.I = new Integrator(2 * N);
      this.per = new Float64Array(N);
      this.modeE = new Float64Array(N);
      this.ky = new Float32Array(KY * N);
    }
    this.trails = Array.from({ length: N }, () => new Trail(Math.max(30, Math.round(this.env.num('trailLen') * 60))));
    this.t = 0;
    this.kyLen = 0;
    this.kyHead = 0;
    if (N === 2) this.pluck();
    else this.excite(Math.min(N, Math.round(this.env.num('mode'))));
  }

  private restart() {
    this.E0 = chainEnergy(this.P, this.y);
    this.hist1 = [];
    this.hist2 = [];
    this.histT = [];
    this.transfer = NaN;
    this.seenMax = false;
    this.plotE.clear();
  }

  private pluck() {
    this.y.fill(0);
    this.y[0] = rad(10);
    this.tStart = this.t;
    this.restart();
  }
  private tStart = 0;

  private excite(n1: number) {
    const N = this.P.N, n = Math.max(0, Math.min(N - 1, n1 - 1));
    let mx = 0;
    for (let i = 0; i < N; i++) mx = Math.max(mx, Math.abs(this.modes.shape[n * N + i]));
    for (let i = 0; i < N; i++) {
      this.y[i] = (rad(10) * this.modes.shape[n * N + i]) / (mx || 1);
      this.y[N + i] = 0;
    }
    this.tStart = this.t;
    this.restart();
  }

  clearTrails() {
    this.trails.forEach((t) => t.clear());
  }

  onParam(key: string) {
    if (key === 'ncoup') {
      this.reset();
      this.env.refit();
    } else if (['mc', 'Lc', 'kc', 'g', 'dampc'].includes(key)) {
      const N = this.P.N;
      this.readParams();
      if (this.P.N !== N) this.reset();
      this.restart();
      if (key === 'Lc') this.env.refit();
    } else if (key === 'excite') this.excite(Math.round(this.env.num('mode')));
    else if (key === 'pluck') this.pluck();
    else if (key === 'trailLen') this.trails = this.trails.map(() => new Trail(Math.max(30, Math.round(this.env.num('trailLen') * 60))));
  }

  private bob(i: number, s = this.y): [number, number] {
    const x0 = (i - (this.P.N - 1) / 2) * this.P.a;
    return [x0 + this.P.L * Math.sin(s[i]), -this.P.L * Math.cos(s[i])];
  }

  private computeModes() {
    const N = this.P.N, { omega, shape } = this.modes;
    const I = this.P.m * this.P.L * this.P.L;
    for (let n = 0; n < N; n++) {
      let q = 0, qd = 0;
      for (let i = 0; i < N; i++) {
        q += shape[n * N + i] * this.y[i];
        qd += shape[n * N + i] * this.y[N + i];
      }
      this.modeE[n] = 0.5 * I * (qd * qd + omega[n] * omega[n] * q * q);
    }
  }

  update(dt: number) {
    const N = this.P.N;
    const sampleEvery = Math.max(1, Math.round(1 / 60 / H));
    this.stepper.run(dt, H, this.env.deadline, () => {
      this.I.gl4(this.f, this.t, this.y, H);
      this.t += H;
      this.n++;
      if (this.n % sampleEvery === 0 && N <= 8) for (let i = 0; i < N; i++) {
        const [x, yy] = this.bob(i);
        this.trails[i].push(x, yy);
      }
    });
    if (!Number.isFinite(this.y[0])) this.reset();
    const E = chainEnergy(this.P, this.y, this.per);
    // energy transfer time for N = 2 (first time pendulum 2 holds ≥ 99 % of the energy)
    if (N === 2 && !this.seenMax && this.per[1] > 0.985 * E) {
      this.seenMax = true;
      this.transfer = this.t - this.tStart;
    }
    this.kyTimer += dt;
    if (this.kyTimer >= KY_DT) {
      this.kyTimer = 0;
      for (let i = 0; i < N; i++) this.ky[this.kyHead * N + i] = this.per[i] / Math.max(1e-12, E);
      this.kyHead = (this.kyHead + 1) % KY;
      this.kyLen = Math.min(KY, this.kyLen + 1);
      this.histT.push(this.t);
      this.hist1.push(this.per[0] / Math.max(1e-12, E));
      this.hist2.push(this.per[N - 1] / Math.max(1e-12, E));
      if (this.histT.length > KY) {
        this.histT.shift();
        this.hist1.shift();
        this.hist2.shift();
      }
    }
    this.plotTimer += dt;
    if (this.plotTimer > 0.066) {
      this.plotTimer = 0;
      this.plotE.push(this.t, [this.per[0], this.per[Math.min(1, N - 1)]]);
      this.computeModes();
      this.plotM.setHistogram(this.modeE, 0.5, N + 0.5);
    }
  }

  render() {
    const { ctx, cam } = this.env;
    const N = this.P.N, L = this.P.L;
    const z = cam.zoom;
    chainEnergy(this.P, this.y, this.per);
    let emax = 1e-12;
    for (let i = 0; i < N; i++) emax = Math.max(emax, this.per[i]);
    const x0 = -((N - 1) / 2) * this.P.a - L * 0.3, x1 = -x0;
    const [bx0, by] = cam.toScreen(x0, 0);
    const [bx1] = cam.toScreen(x1, 0);
    beam(ctx, bx0, bx1, by - 4, 14);
    if (this.env.bool('trails') && N <= 8) {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      for (let i = 0; i < N; i++) {
        const c: RGB = i === 0 ? [124, 196, 255] : i === N - 1 ? [255, 184, 107] : [180, 200, 230];
        drawTrail(ctx, cam, this.trails[i], (u) => rgba(c, 0.6 * u * u), 2, 8);
      }
      ctx.restore();
    }
    const r = Math.max(5, Math.min(22, (0.05 + 0.03 * Math.cbrt(this.P.m)) * z * Math.min(1, 6 / N + 0.4)));
    // springs
    for (let i = 0; i < N - 1; i++) {
      const [ax, ay] = cam.toScreen(...this.bob(i));
      const [bx, byy] = cam.toScreen(...this.bob(i + 1));
      const len = Math.hypot(bx - ax, byy - ay);
      const coils = Math.max(5, Math.round((this.P.a * z) / 9));
      const ux = (bx - ax) / (len || 1), uy = (byy - ay) / (len || 1);
      coilSpring(ctx, ax + ux * r, ay + uy * r, bx - ux * r, byy - uy * r, coils, Math.max(3, Math.min(9, r * 0.55)), [150, 200, 170], 1.3);
    }
    for (let i = 0; i < N; i++) {
      const xp = (i - (N - 1) / 2) * this.P.a;
      const [px, py] = cam.toScreen(xp, 0);
      const [bx, byy] = cam.toScreen(...this.bob(i));
      rod(ctx, px, py, bx, byy, N > 10 ? 2 : 2.8);
      bearing(ctx, px, py, N > 10 ? 3.5 : 5);
      const share = this.per[i] / emax;
      const col = mix(METAL.cobalt, METAL.gold, Math.min(1, share));
      metalBall(ctx, bx, byy, r, col, share * 0.9);
    }
    if (this.drag?.mode === 'nudge') {
      const [bx, byy] = cam.toScreen(...this.bob(this.drag.i));
      const [ex, ey] = cam.toScreen(this.drag.ex, this.drag.ey);
      arrow(ctx, bx, byy, ex, ey, this.env.accent, 2.5, `Δω ${this.nudgeDw().toFixed(2)} rad/s`);
    }
    const m = this.env.main;
    if (N === 2) {
      const w1 = this.modes.omega[0], w2 = this.modes.omega[1];
      tag(ctx, `in-phase ω₁ = ${w1.toFixed(3)} · anti-phase ω₂ = ${w2.toFixed(3)} rad/s · beat T = ${((2 * Math.PI) / (w2 - w1)).toFixed(2)} s`, m.x + 12, m.y + m.h - 12, '#9aa3b5');
    } else tag(ctx, `${N} pendulums · band ω ∈ [${this.modes.omega[0].toFixed(2)}, ${this.modes.omega[N - 1].toFixed(2)}] rad/s`, m.x + 12, m.y + m.h - 12, '#9aa3b5');
    scaleBar(ctx, m.x + m.w - 120, m.y + m.h - 30, z);
    this.renderInset();
  }

  private renderInset() {
    const r = this.env.inset;
    if (!r) return;
    const { ctx } = this.env;
    const N = this.P.N;
    panel(ctx, r, N === 2 ? 'Energy exchange' : 'Energy kymograph', this.env.accent, N === 2 ? 'E₁/E, E₂/E vs t' : 'energy per pendulum vs time');
    const top = { x: r.x + 40, y: r.y + 34, w: r.w - 54, h: (r.h - 74) * 0.55 };
    if (N === 2) {
      const T = this.histT;
      const t1 = T.length ? T[T.length - 1] : 0;
      const A: Axes = { x0: Math.max(0, t1 - KY * KY_DT), x1: Math.max(KY * KY_DT, t1), y0: 0, y1: 1.05 };
      axes(ctx, top, A, 't (s)', 'share');
      const line = (arr: number[], c: string) => {
        ctx.strokeStyle = c;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let i = 0; i < T.length; i++) {
          const x = ax2sx(top, A, T[i]), yy = ax2sy(top, A, arr[i]);
          if (i === 0) ctx.moveTo(x, yy);
          else ctx.lineTo(x, yy);
        }
        ctx.stroke();
      };
      line(this.hist1, '#7cc4ff');
      line(this.hist2, '#ffb86b');
    } else {
      if (!this.kyImg || this.kyImg.width !== KY || this.kyImg.height !== N) {
        this.kyImg = document.createElement('canvas');
        this.kyImg.width = KY;
        this.kyImg.height = N;
      }
      const g = this.kyImg.getContext('2d')!;
      const im = g.createImageData(KY, N);
      const acc = this.env.accentRGB;
      for (let c = 0; c < this.kyLen; c++) {
        const slot = (this.kyHead - this.kyLen + c + KY) % KY;
        const col = KY - this.kyLen + c;
        for (let i = 0; i < N; i++) {
          const v = Math.min(1, Math.sqrt(this.ky[slot * N + i] * N * 0.5));
          const k = (i * KY + col) * 4;
          const cc = v < 0.6 ? mix([8, 12, 20], acc, v / 0.6) : mix(acc, [255, 250, 220], (v - 0.6) / 0.4);
          im.data[k] = cc[0];
          im.data[k + 1] = cc[1];
          im.data[k + 2] = cc[2];
          im.data[k + 3] = 255;
        }
      }
      g.putImageData(im, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(this.kyImg, top.x, top.y, top.w, top.h);
      ctx.imageSmoothingEnabled = true;
      axes(ctx, top, { x0: -KY * KY_DT, x1: 0, y0: 0.5, y1: N + 0.5 }, 't − now (s)', 'n');
    }
    // mode spectrum
    this.computeModes();
    const bot = { x: r.x + 40, y: top.y + top.h + 30, w: r.w - 54, h: r.y + r.h - (top.y + top.h + 30) - 24 };
    let tot = 0;
    for (let n = 0; n < N; n++) tot += this.modeE[n];
    const A2: Axes = { x0: 0.5, x1: N + 0.5, y0: 0, y1: 1.05 };
    axes(ctx, bot, A2, 'normal mode n', 'energy share');
    const bw = bot.w / N;
    for (let n = 0; n < N; n++) {
      const s = this.modeE[n] / Math.max(1e-15, tot);
      const x = bot.x + n * bw + bw * 0.15, yy = ax2sy(bot, A2, s);
      const gr = ctx.createLinearGradient(0, yy, 0, bot.y + bot.h);
      gr.addColorStop(0, rgba(this.env.accentRGB, 0.95));
      gr.addColorStop(1, rgba(this.env.accentRGB, 0.15));
      ctx.fillStyle = gr;
      ctx.fillRect(x, yy, bw * 0.7, bot.y + bot.h - yy);
      if (N <= 12) {
        ctx.font = '9px "JetBrains Mono", monospace';
        ctx.fillStyle = 'rgba(200,210,230,0.65)';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(`ω=${this.modes.omega[n].toFixed(2)}`, x + bw * 0.35, Math.max(bot.y + 10, yy - 2));
      }
    }
  }

  // ───────────────────────────────────────────── interaction
  private pick(p: Ptr): number {
    let best = -1, bd = 40;
    for (let i = 0; i < this.P.N; i++) {
      const [sx, sy] = this.env.cam.toScreen(...this.bob(i));
      const d = Math.hypot(sx - p.sx, sy - p.sy);
      if (d < bd) {
        bd = d;
        best = i;
      }
    }
    return best;
  }

  private nudgeDw() {
    const d = this.drag;
    if (!d) return 0;
    const th = this.y[d.i];
    const [bx, by] = this.bob(d.i);
    return (((d.ex - bx) * Math.cos(th) + (d.ey - by) * Math.sin(th)) * 3) / this.P.L;
  }

  down(p: Ptr, tool: string): boolean {
    if (inRect(this.env.inset, p.sx, p.sy)) return false;
    if (tool === 'perturb') {
      for (let i = 0; i < this.P.N; i++) this.y[i] += (Math.random() - 0.5) * 2e-3;
      this.env.host.toast('Every pendulum kicked by ±1 mrad');
      return false;
    }
    if (tool !== 'grab' && tool !== 'nudge') return false;
    const i = this.pick(p);
    if (i < 0) return false;
    this.drag = { mode: tool, i, ex: p.wx, ey: p.wy };
    if (tool === 'grab') this.move(p);
    return true;
  }

  move(p: Ptr) {
    const d = this.drag;
    if (!d) return;
    d.ex = p.wx;
    d.ey = p.wy;
    if (d.mode === 'grab') {
      const xp = (d.i - (this.P.N - 1) / 2) * this.P.a;
      this.y[d.i] = Math.max(-2.8, Math.min(2.8, Math.atan2(p.wx - xp, -p.wy)));
      this.y[this.P.N + d.i] = 0;
      this.env.host.setStatus(`pendulum ${d.i + 1}: θ = ${deg(this.y[d.i]).toFixed(1)}° — release to let go`);
    }
  }

  up() {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    if (d.mode === 'nudge') this.y[this.P.N + d.i] += this.nudgeDw();
    this.tStart = this.t;
    this.restart();
  }

  readouts(): Readout[] {
    const N = this.P.N;
    const E = chainEnergy(this.P, this.y, this.per);
    const w = this.modes.omega;
    const out: Readout[] = [
      { label: 'Total energy', value: fmt(E), unit: 'J' },
      { label: this.P.b > 0 ? 'Dissipated' : 'Drift ΔE/E₀', value: drift(E, this.E0) },
      { label: 'Pendulum 1 share', value: ((100 * this.per[0]) / Math.max(1e-15, E)).toFixed(1), unit: '%' },
      { label: 'ω₁ (in phase)', value: w[0].toFixed(4), unit: 'rad/s' },
      { label: `ω${N === 2 ? '₂' : '_N'} (anti-phase)`, value: w[N - 1].toFixed(4), unit: 'rad/s' },
    ];
    if (N === 2) {
      out.push({ label: 'Transfer π/(ω₂−ω₁)', value: (Math.PI / (w[1] - w[0])).toFixed(3), unit: 's' });
      out.push({ label: 'Transfer measured', value: Number.isFinite(this.transfer) ? this.transfer.toFixed(3) : '…', unit: 's' });
    } else {
      let best = 0;
      for (let n = 1; n < N; n++) if (this.modeE[n] > this.modeE[best]) best = n;
      out.push({ label: 'Dominant mode', value: `n = ${best + 1}` });
    }
    return out;
  }

  clock() {
    return `t = ${this.t.toFixed(2)} s`;
  }
}
