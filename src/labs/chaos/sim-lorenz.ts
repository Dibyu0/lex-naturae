/** Lorenz / Rössler strange attractors: many trajectories, rotating 3-D view, Lyapunov, return map. */
import { fmt } from '../../core/math';
import type { Plot, Readout } from '../../core/types';
import type { Env, InsetMode, Ptr, Sim } from './common';
import { ax2sx, ax2sy, axes, hslCss, inRect, panel, tag } from './draw';
import type { Axes } from './draw';
import { FlowEnsemble, FlowLyapunov, lorenzFixedPoints, lorenzHopf } from './physics';
import type { FlowParams } from './physics';

const MAP_CAP = 8000;

export class LorenzSim implements Sim {
  readonly params = ['attr', 'sigma', 'rho', 'beta', 'ra', 'rb', 'rcc', 'ntraj', 'rate', 'autorot'];
  private env: Env;
  private P: FlowParams = { kind: 'lorenz', sigma: 10, rho: 28, beta: 8 / 3, a: 0.2, b: 0.2, c: 5.7 };
  private E = new FlowEnsemble(1);
  private N = 1;
  private h = 0.005;
  private acc = 0;
  private t = 0;
  private ly = new FlowLyapunov();
  private lyWarm = 0;
  // trails: per trajectory ring of 3-D points
  private cap = 800;
  private tr = new Float32Array(0);
  private head = 0;
  private len = 0;
  // return map
  private prev1 = new Float64Array(1);
  private prev2 = new Float64Array(1);
  private lastMax = new Float64Array(1);
  private mapX = new Float32Array(MAP_CAP);
  private mapY = new Float32Array(MAP_CAP);
  private mapN = 0;
  private mapHead = 0;
  // view
  private yaw = 0.6;
  private pitch = 0.18;
  private plotMap: Plot;
  private plotLy: Plot;
  private plotX: Plot;
  private plotTimer = 0;
  private mapTimer = 0;
  private drag: { sx: number; sy: number; yaw: number; pitch: number } | null = null;

  constructor(env: Env) {
    this.env = env;
    this.plotMap = env.plot({ title: 'Return map of successive maxima', type: 'xy', series: [{ name: 'max_n → max_{n+1}', color: '#f472b6', points: true }], xLabel: 'max n', yLabel: 'max n+1', equalAspect: true, height: 150 });
    this.plotLy = env.plot({ title: 'Largest Lyapunov exponent λ₁ (running estimate)', type: 'line', series: [{ name: 'λ₁', color: '#4ade80' }, { name: 'literature 0.906', color: '#e2e8f0', dashed: true }], maxPoints: 600, xLabel: 't' });
    this.plotX = env.plot({ title: 'x(t) of two neighbouring trajectories', type: 'line', series: [{ name: 'traj. 1', color: '#7cc4ff' }, { name: 'traj. 2', color: '#ffb86b' }], maxPoints: 500, xLabel: 't' });
  }

  insetMode(): InsetMode {
    return 'side';
  }

  private readParams() {
    const e = this.env;
    this.P.kind = e.str('attr') === 'rossler' ? 'rossler' : 'lorenz';
    this.P.sigma = e.num('sigma');
    this.P.rho = e.num('rho');
    this.P.beta = e.num('beta');
    this.P.a = e.num('ra');
    this.P.b = e.num('rb');
    this.P.c = e.num('rcc');
    this.h = this.P.kind === 'lorenz' ? 0.004 : 0.012;
  }

  private center(): [number, number, number] {
    if (this.P.kind === 'rossler') return [0, -1, 4];
    const r = Math.max(1, this.P.rho);
    return [0, 0, Math.max(1, r - 3)];
  }

  private scale(): number {
    if (this.P.kind === 'rossler') return 14 + this.P.c;
    return 24 * Math.sqrt(Math.max(1, this.P.rho) / 28) + 2;
  }

  private project(x: number, y: number, z: number): [number, number, number] {
    const [cx, cy, cz] = this.center();
    const X = x - cx, Y = y - cy, Z = z - cz;
    const c = Math.cos(this.yaw), s = Math.sin(this.yaw);
    const u = X * c - Y * s, d = X * s + Y * c;
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const v = Z * cp - d * sp, dd = Z * sp + d * cp;
    const F = this.scale() * 4;
    const k = F / Math.max(F * 0.2, F - dd);
    return [u * k, v * k, dd];
  }

  frame(): [number, number, number, number] {
    this.readParams();
    const S = this.scale();
    return [-S * 1.15, -S * 1.15, S * 1.15, S * 1.15];
  }

  reset() {
    this.readParams();
    this.N = Math.max(1, Math.round(this.env.num('ntraj')));
    this.E = new FlowEnsemble(this.N);
    this.prev1 = new Float64Array(this.N);
    this.prev2 = new Float64Array(this.N);
    this.lastMax = new Float64Array(this.N).fill(NaN);
    // settle a seed point onto the attractor, then a tight cluster around it
    const seed = new FlowEnsemble(1);
    seed.x[0] = 1;
    seed.y[0] = 1;
    seed.z[0] = this.P.kind === 'lorenz' ? 20 : 0;
    for (let i = 0; i < 3000; i++) seed.step(this.P, this.h);
    this.regroup(seed.x[0], seed.y[0], seed.z[0], 1e-5);
    this.ly.reset(seed.x[0], seed.y[0], seed.z[0]);
    this.lyWarm = 0;
    this.t = 0;
    this.mapN = 0;
    this.mapHead = 0;
    this.plotLy.clear();
    this.plotX.clear();
    this.plotMap.clear();
    this.allocTrails();
  }

  private allocTrails() {
    const mult = this.P.kind === 'rossler' ? 5 : 1;
    const want = Math.round((this.env.num('trailLen') * this.env.num('rate') * mult) / this.h);
    this.cap = Math.max(60, Math.min(want, Math.floor(90000 / this.N), 4000));
    this.tr = new Float32Array(this.N * this.cap * 3);
    this.head = 0;
    this.len = 0;
  }

  private regroup(x: number, y: number, z: number, eps: number) {
    for (let i = 0; i < this.N; i++) {
      this.E.x[i] = x + (Math.random() - 0.5) * eps;
      this.E.y[i] = y + (Math.random() - 0.5) * eps;
      this.E.z[i] = z + (Math.random() - 0.5) * eps;
      this.prev1[i] = this.prev2[i] = this.mon(i);
      this.lastMax[i] = NaN;
    }
    this.len = 0;
  }

  private mon(i: number) {
    return this.P.kind === 'lorenz' ? this.E.z[i] : this.E.x[i];
  }

  clearTrails() {
    this.len = 0;
  }

  onParam(key: string) {
    if (['sigma', 'rho', 'beta', 'ra', 'rb', 'rcc'].includes(key)) {
      this.readParams();
      this.ly.reset(this.E.x[0], this.E.y[0], this.E.z[0]);
      this.lyWarm = 0;
      this.mapN = 0;
      this.mapHead = 0;
      this.lastMax.fill(NaN);
      this.plotLy.clear();
      if (key === 'rho' || key === 'rcc') this.env.refit();
    } else if (key === 'attr') {
      this.reset();
      this.env.refit();
    } else if (key === 'ntraj') this.reset();
    else if (key === 'trailLen' || key === 'rate') this.allocTrails();
  }

  update(dt: number) {
    const mult = this.P.kind === 'rossler' ? 5 : 1;
    if (this.env.bool('autorot') && !this.drag) this.yaw += dt * 0.12;
    this.acc += dt * this.env.num('rate') * mult;
    const h = this.h;
    let steps = 0;
    while (this.acc >= h) {
      this.acc -= h;
      this.E.step(this.P, h);
      this.ly.step(this.P, h, this.lyWarm > 500);
      this.lyWarm++;
      this.t += h;
      // trails
      const base = this.head * this.N * 3;
      for (let i = 0; i < this.N; i++) {
        this.tr[base + i * 3] = this.E.x[i];
        this.tr[base + i * 3 + 1] = this.E.y[i];
        this.tr[base + i * 3 + 2] = this.E.z[i];
        // successive maxima of the monitor variable
        const cur = this.mon(i);
        if (this.prev1[i] > this.prev2[i] && this.prev1[i] >= cur) {
          const mx = this.prev1[i];
          if (Number.isFinite(this.lastMax[i])) {
            this.mapX[this.mapHead] = this.lastMax[i];
            this.mapY[this.mapHead] = mx;
            this.mapHead = (this.mapHead + 1) % MAP_CAP;
            this.mapN = Math.min(MAP_CAP, this.mapN + 1);
          }
          this.lastMax[i] = mx;
        }
        this.prev2[i] = this.prev1[i];
        this.prev1[i] = cur;
      }
      this.head = (this.head + 1) % this.cap;
      this.len = Math.min(this.cap, this.len + 1);
      if (++steps > 2000 || ((steps & 31) === 0 && performance.now() > this.env.deadline)) {
        this.acc = 0;
        break;
      }
    }
    this.plotTimer += dt;
    if (this.plotTimer > 0.1) {
      this.plotTimer = 0;
      if (this.ly.time > 1) this.plotLy.push(this.t, [this.ly.lambda, this.P.kind === 'lorenz' && this.P.rho === 28 && this.P.sigma === 10 ? 0.9056 : NaN]);
      this.plotX.push(this.t, [this.E.x[0], this.E.x[Math.min(1, this.N - 1)]]);
    }
    this.mapTimer += dt;
    if (this.mapTimer > 0.5) {
      this.mapTimer = 0;
      this.plotMap.setSeries(0, this.mapX.subarray(0, this.mapN), this.mapY.subarray(0, this.mapN));
    }
  }

  render() {
    const { ctx, cam } = this.env;
    const S = (x: number, y: number, z: number) => {
      const [u, v] = this.project(x, y, z);
      return cam.toScreen(u, v);
    };
    // axes tripod through the origin
    const L = this.scale() * 0.35;
    const o = S(0, 0, 0);
    const axs: [number, number, number, string][] = [[L, 0, 0, 'x'], [0, L, 0, 'y'], [0, 0, L, 'z']];
    ctx.lineWidth = 1;
    for (const [x, y, z, lab] of axs) {
      const p = S(x, y, z);
      ctx.strokeStyle = 'rgba(160,180,220,0.28)';
      ctx.beginPath();
      ctx.moveTo(o[0], o[1]);
      ctx.lineTo(p[0], p[1]);
      ctx.stroke();
      ctx.fillStyle = 'rgba(160,180,220,0.6)';
      ctx.font = 'italic 11px Inter, sans-serif';
      ctx.fillText(lab, p[0] + 4, p[1] - 4);
    }
    // floor grid (z = 0 plane for Lorenz)
    ctx.strokeStyle = 'rgba(160,180,220,0.05)';
    const G = this.scale();
    for (let k = -4; k <= 4; k++) {
      const a = S((k / 4) * G, -G, 0), b = S((k / 4) * G, G, 0);
      const c = S(-G, (k / 4) * G, 0), d = S(G, (k / 4) * G, 0);
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.moveTo(c[0], c[1]);
      ctx.lineTo(d[0], d[1]);
      ctx.stroke();
    }
    // trails
    const N = this.N, cap = this.cap, Lr = this.len;
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const bands = 6;
    const showTrails = this.env.bool('trails');
    for (let i = 0; i < N && showTrails; i++) {
      const hue = N > 1 ? (i / N) * 0.82 : 0.38;
      for (let b = 0; b < bands; b++) {
        const s0 = Math.floor((b * (Lr - 1)) / bands), s1 = Math.floor(((b + 1) * (Lr - 1)) / bands);
        if (s1 <= s0) continue;
        const u = (b + 1) / bands;
        ctx.beginPath();
        for (let s = s0; s <= s1; s++) {
          const slot = (this.head - Lr + s + cap) % cap;
          const k = (slot * N + i) * 3;
          const [px, py] = S(this.tr[k], this.tr[k + 1], this.tr[k + 2]);
          if (s === s0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = hslCss(hue, 0.95, 0.6, 0.07 * u * u);
        ctx.lineWidth = 4;
        ctx.stroke();
        ctx.strokeStyle = hslCss(hue, 0.95, 0.66, Math.min(1, (0.75 * u * u * 30) / Math.max(30, N)) + 0.05);
        ctx.lineWidth = 1.1;
        ctx.stroke();
      }
    }
    // heads
    for (let i = 0; i < N; i++) {
      const hue = N > 1 ? (i / N) * 0.82 : 0.38;
      const [px, py] = S(this.E.x[i], this.E.y[i], this.E.z[i]);
      const g = ctx.createRadialGradient(px, py, 0, px, py, 9);
      g.addColorStop(0, hslCss(hue, 1, 0.8, 0.9));
      g.addColorStop(1, hslCss(hue, 1, 0.6, 0));
      ctx.fillStyle = g;
      ctx.fillRect(px - 9, py - 9, 18, 18);
    }
    ctx.restore();
    // fixed points
    const fps: [number, number, number, string][] = [];
    if (this.P.kind === 'lorenz') {
      const pts = lorenzFixedPoints(this.P);
      pts.forEach((p, i) => fps.push([p[0], p[1], p[2], i === 0 ? 'O' : i === 1 ? 'C⁺' : 'C⁻']));
    } else {
      const { a, b, c } = this.P;
      const D = c * c - 4 * a * b;
      if (D >= 0) for (const sg of [-1, 1]) {
        const x = (c + sg * Math.sqrt(D)) / 2;
        fps.push([x, -x / a, x / a, sg < 0 ? 'P₁' : 'P₂']);
      }
    }
    for (const [x, y, z, lab] of fps) {
      if (Math.abs(x) + Math.abs(y) + Math.abs(z) > 400) continue;
      const [px, py] = S(x, y, z);
      ctx.strokeStyle = 'rgba(255,255,255,0.55)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.moveTo(px - 8, py);
      ctx.lineTo(px + 8, py);
      ctx.moveTo(px, py - 8);
      ctx.lineTo(px, py + 8);
      ctx.stroke();
      ctx.fillStyle = 'rgba(230,236,248,0.8)';
      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillText(lab, px + 8, py - 8);
    }
    const m = this.env.main;
    tag(ctx, this.regime(), m.x + 12, m.y + 12, '#cfd6e4');
    this.renderInset();
  }

  private regime(): string {
    if (this.P.kind === 'rossler') return `Rössler a=${this.P.a}, b=${this.P.b}, c=${this.P.c}`;
    const rH = lorenzHopf(this.P);
    const r = this.P.rho;
    if (r < 1) return `ρ = ${r} < 1: convection off — all flow decays to O`;
    if (r < rH) return `1 < ρ = ${r} < ρ_H = ${rH.toFixed(2)}: steady convection, spirals into C±`;
    return `ρ = ${r} > ρ_H = ${rH.toFixed(2)}: chaotic convection (strange attractor)`;
  }

  private renderInset() {
    const r = this.env.inset;
    if (!r) return;
    const { ctx } = this.env;
    const v = this.P.kind === 'lorenz' ? 'z' : 'x';
    const a = panel(ctx, r, 'Return map', this.env.accent, `successive maxima of ${v} · ${this.mapN} pairs`);
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < this.mapN; i++) {
      lo = Math.min(lo, this.mapX[i], this.mapY[i]);
      hi = Math.max(hi, this.mapX[i], this.mapY[i]);
    }
    if (!Number.isFinite(lo)) {
      lo = 0;
      hi = 50;
    }
    const pad = Math.max(0.5, (hi - lo) * 0.08);
    const s = Math.min(a.w, a.h);
    const area = { x: a.x + (a.w - s) / 2, y: a.y + (a.h - s) / 2, w: s, h: s };
    const A: Axes = { x0: lo - pad, x1: hi + pad, y0: lo - pad, y1: hi + pad };
    axes(ctx, area, A, `${v}ₙ`, `${v}ₙ₊₁`);
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(226,232,240,0.35)';
    ctx.beginPath();
    ctx.moveTo(ax2sx(area, A, A.x0), ax2sy(area, A, A.y0));
    ctx.lineTo(ax2sx(area, A, A.x1), ax2sy(area, A, A.y1));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.fillStyle = 'rgba(244,114,182,0.75)';
    for (let i = 0; i < this.mapN; i++) {
      ctx.fillRect(ax2sx(area, A, this.mapX[i]) - 1, ax2sy(area, A, this.mapY[i]) - 1, 2, 2);
    }
    ctx.restore();
    ctx.font = '9.5px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(160,172,200,0.6)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText("Lorenz's 1963 cusp map: a 1-D map hides inside the 3-D flow", r.x + 14, r.y + r.h - 5);
  }

  // ───────────────────────────────────────────── interaction
  down(p: Ptr, tool: string): boolean {
    if (inRect(this.env.inset, p.sx, p.sy)) return false;
    if (tool === 'nudge') {
      this.regroup(this.E.x[0], this.E.y[0], this.E.z[0], 1e-5);
      this.env.host.toast(`All ${this.N} trajectories regrouped within 10⁻⁵ — watch them spread`);
      return false;
    }
    if (tool === 'perturb') {
      for (let i = 0; i < this.N; i++) {
        this.E.x[i] += (Math.random() - 0.5) * 1e-3;
        this.E.y[i] += (Math.random() - 0.5) * 1e-3;
      }
      this.env.host.toast('Every trajectory kicked by ±5×10⁻⁴');
      return false;
    }
    if (tool === 'grab' || tool === 'orbit') {
      this.drag = { sx: p.sx, sy: p.sy, yaw: this.yaw, pitch: this.pitch };
      return true;
    }
    return false;
  }

  move(p: Ptr) {
    const d = this.drag;
    if (!d) return;
    this.yaw = d.yaw + (p.sx - d.sx) * 0.008;
    this.pitch = Math.max(-1.4, Math.min(1.4, d.pitch + (p.sy - d.sy) * 0.008));
    this.env.host.setStatus(`view azimuth ${((this.yaw * 180) / Math.PI % 360).toFixed(0)}°, elevation ${((this.pitch * 180) / Math.PI).toFixed(0)}°`);
  }

  up() {
    this.drag = null;
  }

  readouts(): Readout[] {
    const lam = this.ly.lambda;
    // cluster spread
    let mx = 0, my = 0, mz = 0;
    for (let i = 0; i < this.N; i++) {
      mx += this.E.x[i];
      my += this.E.y[i];
      mz += this.E.z[i];
    }
    mx /= this.N; my /= this.N; mz /= this.N;
    let s2 = 0;
    for (let i = 0; i < this.N; i++) s2 += (this.E.x[i] - mx) ** 2 + (this.E.y[i] - my) ** 2 + (this.E.z[i] - mz) ** 2;
    const spread = Math.sqrt(s2 / this.N);
    const out: Readout[] = [
      { label: 'Lyapunov λ₁', value: this.ly.time > 2 ? fmt(lam, 3) : '…', unit: 't⁻¹', color: '#4ade80' },
      { label: 'Lyapunov time 1/λ₁', value: this.ly.time > 2 && lam > 0.005 ? fmt(1 / lam, 3) : '—', unit: 't' },
      { label: 'Trajectories', value: String(this.N) },
      { label: 'Cluster spread', value: fmt(spread, 3) },
      { label: 'Return-map pairs', value: String(this.mapN) },
    ];
    if (this.P.kind === 'lorenz') {
      out.push({ label: 'Hopf ρ_H', value: lorenzHopf(this.P).toFixed(2) });
      const q = Math.sqrt(Math.max(0, this.P.beta * (this.P.rho - 1)));
      out.push({ label: 'C± = (±q, ±q, ρ−1)', value: this.P.rho > 1 ? `q = ${q.toFixed(2)}` : '—' });
    }
    return out;
  }

  clock() {
    return `t = ${this.t.toFixed(2)} (model units)`;
  }
}
