/** Double pendulum: exact Lagrangian EOM, GL4/RK4/Euler, Lyapunov, ghost twin, configuration torus. */
import { drift, fmt } from '../../core/math';
import type { Plot, Readout } from '../../core/types';
import { Stepper, Trail, deg, drawTrail, rad } from './common';
import type { Env, InsetMode, Ptr, Sim } from './common';
import { METAL, angleArc, arrow, ax2sx, ax2sy, axes, hslCss, inRect, metalBall, panel, pivotMount, rgba, rod, scaleBar, tag } from './draw';
import type { Axes } from './draw';
import { Integrator, Lyapunov, dpDeriv, dpEnergy, dpImpulse, wrapPi } from './physics';
import type { DPParams, Deriv, Method } from './physics';

const H = 1e-3; // fixed step, s
const SAMPLE = 4; // trail sample every 4 steps (4 ms)

interface Drag {
  mode: 'grab' | 'nudge';
  bob: 1 | 2;
  ex: number;
  ey: number;
}

export class DoubleSim implements Sim {
  readonly params = ['g', 'm1', 'm2', 'L1', 'L2', 'damp', 'integrator', 'th1', 'th2'];
  private env: Env;
  private P: DPParams = { m1: 1, m2: 1, L1: 1, L2: 1, g: 9.81, b: 0 };
  private y = new Float64Array(4);
  private ys = new Float64Array(4);
  private ghost: Float64Array | null = null;
  private I = new Integrator(4);
  private IS = new Integrator(4);
  private IG = new Integrator(4);
  private f: Deriv;
  private ly = new Lyapunov(1e-8, [true, true, false, false]);
  private t = 0;
  private n = 0;
  private E0 = 0;
  private Vmin = 0;
  private trail = new Trail(1800);
  private ghostTrail = new Trail(1800);
  private cfg = new Trail(2400);
  private stepper = new Stepper();
  private plotPhase: Plot;
  private plotE: Plot;
  private phX1: number[] = [];
  private phY1: number[] = [];
  private phX2: number[] = [];
  private phY2: number[] = [];
  private plotTimer = 0;
  private sampleTimer = 0;
  private drag: Drag | null = null;
  private flips = 0;
  private lastT2 = 0;
  private hill: HTMLCanvasElement | null = null;
  private hillE = NaN;
  private blown = false;

  constructor(env: Env) {
    this.env = env;
    this.f = dpDeriv(this.P);
    this.plotPhase = env.plot({ title: 'Phase portrait (θ, ω)', type: 'xy', series: [{ name: 'θ₁, ω₁', color: '#7cc4ff' }, { name: 'θ₂, ω₂', color: '#ffb86b' }], xMin: -Math.PI, xMax: Math.PI, xLabel: 'θ (rad)', yLabel: 'ω (rad/s)', height: 150 });
    this.plotE = env.plot({ title: 'Energy (J, above rest)', type: 'line', series: [{ name: 'kinetic', color: '#f472b6' }, { name: 'potential', color: '#60a5fa' }, { name: 'total', color: '#4ade80' }], maxPoints: 450, xLabel: 't (s)' });
  }

  private readParams() {
    const e = this.env;
    this.P.m1 = e.num('m1');
    this.P.m2 = e.num('m2');
    this.P.L1 = e.num('L1');
    this.P.L2 = e.num('L2');
    this.P.g = e.num('g');
    this.P.b = e.num('damp');
    this.Vmin = -(this.P.m1 + this.P.m2) * this.P.g * this.P.L1 - this.P.m2 * this.P.g * this.P.L2;
  }

  private energy() {
    const { T, V } = dpEnergy(this.P, this.y[0], this.y[1], this.y[2], this.y[3]);
    return { T, V: V - this.Vmin, E: T + V - this.Vmin };
  }

  private restart() {
    this.E0 = this.energy().E;
    this.ly.reset();
    this.ly.seed(this.y, this.ys);
    this.flips = 0;
    this.lastT2 = this.y[1];
    this.blown = false;
  }

  insetMode(): InsetMode {
    return 'side';
  }
  frame(): [number, number, number, number] {
    const R = (this.env.num('L1') + this.env.num('L2')) * 1.08;
    return [-R, -R, R, R * 0.9];
  }

  reset() {
    this.readParams();
    this.y.set([rad(this.env.num('th1')), rad(this.env.num('th2')), 0, 0]);
    this.t = 0;
    this.n = 0;
    this.ghost = null;
    this.clearTrails();
    this.plotE.clear();
    this.phX1 = [];
    this.phY1 = [];
    this.phX2 = [];
    this.phY2 = [];
    this.plotPhase.clear();
    this.restart();
    this.resizeTrails();
  }

  clearTrails() {
    this.trail.clear();
    this.ghostTrail.clear();
    this.cfg.clear();
  }

  private resizeTrails() {
    const cap = Math.max(50, Math.round(this.env.num('trailLen') / (SAMPLE * H)));
    if (cap !== this.trail.cap) {
      this.trail = new Trail(cap);
      this.ghostTrail = new Trail(cap);
      this.cfg = new Trail(Math.max(cap, 2400));
    }
  }

  onParam(key: string) {
    if (['m1', 'm2', 'L1', 'L2', 'g', 'damp'].includes(key)) {
      this.readParams();
      this.restart();
      if (key === 'L1' || key === 'L2') this.env.refit();
    } else if (key === 'trailLen') this.resizeTrails();
    else if (key === 'integrator') this.restart();
  }

  update(dt: number) {
    const method = this.env.str('integrator') as Method;
    const y = this.y;
    const tip = () => {
      const { L1, L2 } = this.P;
      const x1 = L1 * Math.sin(y[0]), y1 = -L1 * Math.cos(y[0]);
      return [x1 + L2 * Math.sin(y[1]), y1 - L2 * Math.cos(y[1])];
    };
    this.stepper.run(dt, H, this.env.deadline, () => {
      this.I.step(method, this.f, this.t, y, H);
      this.IS.step(method, this.f, this.t, this.ys, H);
      if (this.ghost) this.IG.step(method, this.f, this.t, this.ghost, H);
      this.t += H;
      this.n++;
      if (this.n % 50 === 0) this.ly.renormalize(y, this.ys, 50 * H);
      // flips of the outer arm over the top
      const k0 = Math.floor((this.lastT2 + Math.PI) / (2 * Math.PI)), k1 = Math.floor((y[1] + Math.PI) / (2 * Math.PI));
      if (k0 !== k1) this.flips++;
      this.lastT2 = y[1];
      if (this.n % SAMPLE === 0) {
        const [tx, ty] = tip();
        this.trail.push(tx, ty, this.t);
        this.cfg.push(y[0], y[1], this.t);
        if (this.ghost) {
          const g = this.ghost;
          const gx = this.P.L1 * Math.sin(g[0]) + this.P.L2 * Math.sin(g[1]);
          const gy = -this.P.L1 * Math.cos(g[0]) - this.P.L2 * Math.cos(g[1]);
          this.ghostTrail.push(gx, gy, this.t);
        }
      }
    });
    if (!Number.isFinite(y[0] + y[1] + y[2] + y[3]) || Math.abs(y[2]) + Math.abs(y[3]) > 2e3) {
      // explicit Euler (or absurd parameters) blew up: restore a sane state
      this.blown = true;
      this.y.set([rad(this.env.num('th1')), rad(this.env.num('th2')), 0, 0]);
      this.ghost = null;
      this.clearTrails();
      this.restart();
      this.blown = true;
      this.env.host.toast('The integration blew up (energy diverged) — restarted');
    }
    // plots
    this.plotTimer += dt;
    this.sampleTimer += dt;
    if (this.sampleTimer > 0.02) {
      this.sampleTimer = 0;
      const push = (xs: number[], ys: number[], th: number, w: number) => {
        const x = wrapPi(th);
        if (xs.length && Math.abs(x - xs[xs.length - 1]) > Math.PI) {
          xs.push(NaN);
          ys.push(NaN);
        }
        xs.push(x);
        ys.push(w);
        if (xs.length > 1500) {
          xs.splice(0, xs.length - 1500);
          ys.splice(0, ys.length - 1500);
        }
      };
      push(this.phX1, this.phY1, y[0], y[2]);
      push(this.phX2, this.phY2, y[1], y[3]);
    }
    if (this.plotTimer > 0.066) {
      this.plotTimer = 0;
      const e = this.energy();
      this.plotE.push(this.t, [e.T, e.V, e.E]);
      this.plotPhase.setSeries(0, this.phX1, this.phY1);
      this.plotPhase.setSeries(1, this.phX2, this.phY2);
    }
  }

  // ───────────────────────────────────────────── geometry helpers
  private bobs(s: Float64Array) {
    const { L1, L2 } = this.P;
    const x1 = L1 * Math.sin(s[0]), y1 = -L1 * Math.cos(s[0]);
    return { x1, y1, x2: x1 + L2 * Math.sin(s[1]), y2: y1 - L2 * Math.cos(s[1]) };
  }
  private radius(m: number) {
    const z = this.env.cam.zoom;
    return Math.max(6, Math.min(30, (0.055 + 0.035 * Math.cbrt(m)) * z));
  }

  render() {
    const { ctx, cam } = this.env;
    const accent = this.env.accent;
    const [px, py] = cam.toScreen(0, 0);
    // reach circle
    ctx.strokeStyle = 'rgba(160,180,220,0.06)';
    ctx.setLineDash([2, 6]);
    ctx.beginPath();
    ctx.arc(px, py, (this.P.L1 + this.P.L2) * cam.zoom, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    if (this.env.bool('trails')) {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      if (this.ghost) drawTrail(ctx, cam, this.ghostTrail, (u) => `rgba(190,150,255,${0.5 * u * u})`, 1.5, 16);
      drawTrail(ctx, cam, this.trail, (u, v) => hslCss(v * 0.09, 0.95, 0.6, 0.1 * u * u), 7, 10);
      drawTrail(ctx, cam, this.trail, (u, v) => hslCss(v * 0.09, 0.95, 0.62, 0.9 * Math.pow(u, 1.6)), 2.2, 10);
      ctx.restore();
    }

    pivotMount(ctx, px, py, 1);
    if (this.ghost) {
      const g = this.bobs(this.ghost);
      const [a, b] = cam.toScreen(g.x1, g.y1);
      const [c, d] = cam.toScreen(g.x2, g.y2);
      ctx.save();
      ctx.globalAlpha = 0.55;
      rod(ctx, px, py, a, b, 2.5, [190, 160, 255]);
      rod(ctx, a, b, c, d, 2.5, [190, 160, 255]);
      metalBall(ctx, a, b, this.radius(this.P.m1) * 0.9, METAL.violet, 0.4);
      metalBall(ctx, c, d, this.radius(this.P.m2) * 0.9, METAL.violet, 0.4);
      ctx.restore();
    }
    const B = this.bobs(this.y);
    const [ax, ay] = cam.toScreen(B.x1, B.y1);
    const [bx, by] = cam.toScreen(B.x2, B.y2);
    rod(ctx, px, py, ax, ay, 3.2);
    rod(ctx, ax, ay, bx, by, 3.2);
    metalBall(ctx, ax, ay, this.radius(this.P.m1), METAL.cobalt, 0.5);
    const hue = (this.t * 0.09) % 1;
    metalBall(ctx, bx, by, this.radius(this.P.m2), METAL.copper, 0);
    // tip glow in the current trail colour
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    const gg = ctx.createRadialGradient(bx, by, 0, bx, by, 34);
    gg.addColorStop(0, hslCss(hue, 1, 0.6, 0.35));
    gg.addColorStop(1, hslCss(hue, 1, 0.6, 0));
    ctx.fillStyle = gg;
    ctx.fillRect(bx - 34, by - 34, 68, 68);
    ctx.restore();

    // drag overlays
    const d = this.drag;
    if (d && d.mode === 'grab') {
      angleArc(ctx, px, py, 46, wrapPi(this.y[0]), '#7cc4ff', `θ₁ ${deg(wrapPi(this.y[0])).toFixed(1)}°`);
      angleArc(ctx, ax, ay, 40, wrapPi(this.y[1]), '#ffb86b', `θ₂ ${deg(wrapPi(this.y[1])).toFixed(1)}°`);
    } else if (d && d.mode === 'nudge') {
      const [sx, sy] = d.bob === 1 ? [ax, ay] : [bx, by];
      const [wx, wy] = cam.toWorld(sx, sy);
      const dv = Math.hypot(d.ex - wx, d.ey - wy) * 3;
      const [tx, ty] = cam.toScreen(d.ex, d.ey);
      arrow(ctx, sx, sy, tx, ty, accent, 2.5, `Δv ${dv.toFixed(2)} m/s`);
    }
    scaleBar(ctx, this.env.main.x + 12, this.env.main.y + this.env.main.h - 6, cam.zoom);
    if (this.blown) tag(ctx, 'integration diverged — try GL4 or RK4', this.env.main.x + 12, this.env.main.y + 12, '#fb7185');
    this.renderInset();
  }

  private buildHill(E: number) {
    const N = 140;
    if (!this.hill) {
      this.hill = document.createElement('canvas');
      this.hill.width = this.hill.height = N;
    }
    const g = this.hill.getContext('2d')!;
    const img = g.createImageData(N, N);
    const { m1, m2, L1, L2, g: gr } = this.P;
    const a = (m1 + m2) * gr * L1, b = m2 * gr * L2;
    const span = Math.max(1e-9, E + 1e-9);
    const acc = this.env.accentRGB;
    for (let j = 0; j < N; j++) {
      const t2 = Math.PI - ((j + 0.5) / N) * 2 * Math.PI;
      for (let i = 0; i < N; i++) {
        const t1 = -Math.PI + ((i + 0.5) / N) * 2 * Math.PI;
        const V = a * (1 - Math.cos(t1)) + b * (1 - Math.cos(t2));
        const k = (j * N + i) * 4;
        if (V > E) {
          img.data[k] = 38; img.data[k + 1] = 14; img.data[k + 2] = 26; img.data[k + 3] = 200;
        } else {
          const u = V / span;
          const band = Math.abs(((u * 8) % 1) - 0.5) < 0.06 ? 1 : 0;
          const s = 0.05 + 0.1 * (1 - u) + band * 0.09;
          img.data[k] = acc[0] * s; img.data[k + 1] = acc[1] * s; img.data[k + 2] = acc[2] * s; img.data[k + 3] = 255;
        }
      }
    }
    g.putImageData(img, 0, 0);
    this.hillE = E;
  }

  private renderInset() {
    const r = this.env.inset;
    if (!r) return;
    const { ctx } = this.env;
    const a = panel(ctx, r, 'Configuration torus', this.env.accent, '(θ₁, θ₂)');
    const s = Math.min(a.w, a.h);
    const A: Axes = { x0: -Math.PI, x1: Math.PI, y0: -Math.PI, y1: Math.PI };
    const area = { x: a.x + (a.w - s) / 2, y: a.y + (a.h - s) / 2, w: s, h: s };
    if (Math.abs(this.E0 - this.hillE) > 1e-9 * Math.max(1, this.E0) || !this.hill) this.buildHill(this.E0);
    ctx.imageSmoothingEnabled = true;
    if (this.hill) ctx.drawImage(this.hill, area.x, area.y, area.w, area.h);
    axes(ctx, area, A, 'θ₁', 'θ₂', { xPi: true, yPi: true });
    // trail
    const tr = this.cfg;
    const n = tr.len;
    if (n > 1) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(area.x, area.y, area.w, area.h);
      ctx.clip();
      ctx.globalCompositeOperation = 'lighter';
      ctx.lineWidth = 1.3;
      const chunk = 12;
      for (let i = 0; i < n - 1; i += chunk) {
        const u = i / (n - 1);
        const k0 = tr.idx(i);
        ctx.strokeStyle = hslCss(tr.vs[k0] * 0.09, 0.9, 0.62, 0.15 + 0.75 * u * u);
        ctx.beginPath();
        let lx = wrapPi(tr.xs[k0]), lyv = wrapPi(tr.ys[k0]);
        ctx.moveTo(ax2sx(area, A, lx), ax2sy(area, A, lyv));
        for (let m = i + 1; m <= Math.min(n - 1, i + chunk); m++) {
          const k = tr.idx(m);
          const x = wrapPi(tr.xs[k]), yv = wrapPi(tr.ys[k]);
          if (Math.abs(x - lx) > Math.PI || Math.abs(yv - lyv) > Math.PI) ctx.moveTo(ax2sx(area, A, x), ax2sy(area, A, yv));
          else ctx.lineTo(ax2sx(area, A, x), ax2sy(area, A, yv));
          lx = x;
          lyv = yv;
        }
        ctx.stroke();
      }
      ctx.restore();
    }
    const dot = (t1: number, t2: number, c: string) => {
      const x = ax2sx(area, A, wrapPi(t1)), y = ax2sy(area, A, wrapPi(t2));
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      const g = ctx.createRadialGradient(x, y, 0, x, y, 10);
      g.addColorStop(0, c);
      g.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = g;
      ctx.fillRect(x - 10, y - 10, 20, 20);
      ctx.restore();
      ctx.fillStyle = '#fff';
      ctx.beginPath();
      ctx.arc(x, y, 2.2, 0, Math.PI * 2);
      ctx.fill();
    };
    if (this.ghost) dot(this.ghost[0], this.ghost[1], 'rgba(190,150,255,0.9)');
    dot(this.y[0], this.y[1], rgba(this.env.accentRGB, 0.9));
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(160,172,200,0.55)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('dark: V > E (forbidden)', r.x + 14, r.y + r.h - 18);
  }

  // ───────────────────────────────────────────── interaction
  private pick(p: Ptr): 1 | 2 | 0 {
    const B = this.bobs(this.y);
    const [ax, ay] = this.env.cam.toScreen(B.x1, B.y1);
    const [bx, by] = this.env.cam.toScreen(B.x2, B.y2);
    const d1 = Math.hypot(p.sx - ax, p.sy - ay), d2 = Math.hypot(p.sx - bx, p.sy - by);
    if (Math.min(d1, d2) > 45) return 0;
    return d2 <= d1 ? 2 : 1;
  }

  down(p: Ptr, tool: string): boolean {
    if (inRect(this.env.inset, p.sx, p.sy)) return false;
    if (tool === 'perturb') {
      this.ghost = Float64Array.from(this.y);
      this.ghost[1] += 1e-6;
      this.ghostTrail.clear();
      this.env.host.toast('Ghost twin launched: θ₂ + 10⁻⁶ rad');
      return false;
    }
    if (tool !== 'grab' && tool !== 'nudge') return false;
    const bob = this.pick(p);
    if (!bob) return false;
    this.drag = { mode: tool, bob, ex: p.wx, ey: p.wy };
    if (tool === 'grab') {
      this.ghost = null;
      this.clearTrails();
      this.move(p);
    }
    return true;
  }

  move(p: Ptr) {
    const d = this.drag;
    if (!d) return;
    d.ex = p.wx;
    d.ey = p.wy;
    if (d.mode === 'grab') {
      if (d.bob === 1) this.y[0] = Math.atan2(p.wx, -p.wy);
      else {
        const B = this.bobs(this.y);
        this.y[1] = Math.atan2(p.wx - B.x1, -(p.wy - B.y1));
      }
      this.y[2] = 0;
      this.y[3] = 0;
      const e = this.energy();
      this.env.host.setStatus(`θ₁ = ${deg(wrapPi(this.y[0])).toFixed(1)}°   θ₂ = ${deg(wrapPi(this.y[1])).toFixed(1)}°   E = ${fmt(e.E)} J — release to let go`);
    }
  }

  up() {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    if (d.mode === 'grab') {
      this.y[2] = 0;
      this.y[3] = 0;
      this.plotE.clear();
      this.restart();
    } else {
      const B = this.bobs(this.y);
      const bx = d.bob === 1 ? B.x1 : B.x2, by = d.bob === 1 ? B.y1 : B.y2;
      const m = d.bob === 1 ? this.P.m1 : this.P.m2;
      dpImpulse(this.P, this.y, d.bob, m * (d.ex - bx) * 3, m * (d.ey - by) * 3);
      this.restart();
    }
  }

  readouts(): Readout[] {
    const e = this.energy();
    const lam = this.ly.lambda;
    const out: Readout[] = [
      { label: 'Energy E', value: fmt(e.E), unit: 'J' },
      { label: this.P.b > 0 ? 'Dissipated' : 'Drift ΔE/E₀', value: drift(e.E, this.E0), color: this.P.b > 0 ? undefined : Math.abs(e.E - this.E0) / Math.max(1e-12, this.E0) < 1e-6 ? '#4ade80' : '#fbbf24' },
      { label: 'θ₁ · θ₂', value: `${deg(wrapPi(this.y[0])).toFixed(1)}° · ${deg(wrapPi(this.y[1])).toFixed(1)}°` },
      { label: 'ω₁ · ω₂', value: `${this.y[2].toFixed(2)} · ${this.y[3].toFixed(2)}`, unit: 'rad/s' },
      { label: 'Lyapunov λ₁', value: this.ly.time > 3 ? fmt(lam, 3) : '…', unit: 's⁻¹' },
      { label: 'Lyapunov time', value: this.ly.time > 3 && lam > 0.02 ? fmt(1 / lam, 3) : '—', unit: 's' },
      { label: 'Outer-arm flips', value: String(this.flips) },
      { label: 'Integrator', value: `${this.env.str('integrator').toUpperCase()} · h = 1 ms` },
    ];
    if (this.ghost) {
      const sep = this.ly.distance(this.y, this.ghost);
      out.push({ label: 'Ghost separation', value: fmt(sep, 3), color: '#c4a5ff' });
    }
    return out;
  }

  clock() {
    return `t = ${this.t.toFixed(2)} s`;
  }
}
