/** Kapitza pendulum: inverted pendulum stabilised by a fast vertically vibrating pivot. */
import { fmt } from '../../core/math';
import type { Plot, Readout } from '../../core/types';
import { Stepper, Trail, deg, drawTrail, rad } from './common';
import type { Env, InsetMode, Ptr, Sim } from './common';
import { METAL, arrow, ax2sx, ax2sy, axes, bearing, inRect, metalBall, panel, rgba, rod, scaleBar, tag } from './draw';
import type { Axes } from './draw';
import { Integrator, Lyapunov, kapitzaDeriv, kapitzaUeff, wrapPi } from './physics';
import type { Deriv, KapitzaParams } from './physics';

export class KapitzaSim implements Sim {
  readonly params = ['g', 'kL', 'ka', 'kf', 'kdamp', 'ktilt', 'flip'];
  private env: Env;
  private P: KapitzaParams = { L: 0.3, g: 9.81, a: 0.02, W: 2 * Math.PI * 40, b: 0.15 };
  private f: Deriv;
  private y = new Float64Array(2);
  private ghost: Float64Array | null = null;
  private I = new Integrator(2);
  private ly = new Lyapunov(1e-8, [true, false]);
  private t = 0;
  private h = 5e-5;
  private stepper = new Stepper();
  private trail = new Trail(300);
  private ghostTrail = new Trail(300);
  private plotTh: Plot;
  private plotPh: Plot;
  private phX: number[] = [];
  private phY: number[] = [];
  private plotTimer = 0;
  private trailTimer = 0;
  private drag: { mode: 'grab' | 'nudge'; ex: number; ey: number } | null = null;

  constructor(env: Env) {
    this.env = env;
    this.f = kapitzaDeriv(this.P);
    this.plotTh = env.plot({ title: 'Tilt from upright (°)', type: 'line', series: [{ name: 'π − θ', color: '#4ade80' }], maxPoints: 600, xLabel: 't (s)' });
    this.plotPh = env.plot({ title: 'Phase portrait (θ, θ̇)', type: 'xy', series: [{ name: 'pendulum', color: '#7cc4ff' }], xMin: -Math.PI, xMax: Math.PI, xLabel: 'θ (rad)', yLabel: 'θ̇ (rad/s)', height: 130 });
  }

  insetMode(): InsetMode {
    return 'side';
  }
  frame(): [number, number, number, number] {
    const L = this.env.num('kL');
    return [-L * 1.35, -L * 1.5, L * 1.35, L * 1.35];
  }

  private readParams() {
    const e = this.env;
    this.P.L = e.num('kL');
    this.P.g = e.num('g');
    this.P.a = e.num('ka');
    this.P.W = 2 * Math.PI * e.num('kf');
    this.P.b = e.num('kdamp');
    this.h = Math.min(1e-4, (2 * Math.PI) / this.P.W / 120);
  }

  reset() {
    this.readParams();
    this.y.set([Math.PI - rad(this.env.num('ktilt')), 0]);
    this.t = 0;
    this.ghost = null;
    this.restart();
    this.clearTrails();
    this.phX = [];
    this.phY = [];
  }

  private restart() {
    this.ly.reset();
    const ys = new Float64Array(2);
    this.ly.seed(this.y, ys);
  }

  clearTrails() {
    this.trail.clear();
    this.ghostTrail.clear();
  }

  onParam(key: string) {
    if (['kL', 'g', 'ka', 'kf', 'kdamp'].includes(key)) {
      this.readParams();
      if (key === 'kL') this.env.refit();
    } else if (key === 'flip') {
      this.y.set([Math.PI - rad(3), 0]);
      this.ghost = null;
      this.clearTrails();
    }
  }

  private pivotY(t: number) {
    return this.P.a * Math.cos(this.P.W * t);
  }

  update(dt: number) {
    const y = this.y, h = this.h;
    this.stepper.run(dt, h, this.env.deadline, () => {
      this.I.rk4(this.f, this.t, y, h);
      if (this.ghost) this.I.rk4(this.f, this.t, this.ghost, h);
      this.t += h;
    });
    if (!Number.isFinite(y[0] + y[1]) || Math.abs(y[1]) > 1e4) {
      y.set([Math.PI - 0.2, 0]);
    }
    this.trailTimer += dt;
    if (this.trailTimer > 1 / 90) {
      this.trailTimer = 0;
      const yp = this.pivotY(this.t);
      this.trail.push(this.P.L * Math.sin(y[0]), yp - this.P.L * Math.cos(y[0]));
      if (this.ghost) this.ghostTrail.push(this.P.L * Math.sin(this.ghost[0]), yp - this.P.L * Math.cos(this.ghost[0]));
      const cap = Math.max(30, Math.round(this.env.num('trailLen') * 90));
      if (cap !== this.trail.cap) {
        this.trail = new Trail(cap);
        this.ghostTrail = new Trail(cap);
      }
    }
    this.plotTimer += dt;
    if (this.plotTimer > 0.05) {
      this.plotTimer = 0;
      this.plotTh.push(this.t, [deg(wrapPi(Math.PI - y[0]))]);
      const x = wrapPi(y[0]);
      if (this.phX.length && Math.abs(x - this.phX[this.phX.length - 1]) > Math.PI) {
        this.phX.push(NaN);
        this.phY.push(NaN);
      }
      this.phX.push(x);
      this.phY.push(y[1]);
      if (this.phX.length > 1200) {
        this.phX.splice(0, 300);
        this.phY.splice(0, 300);
      }
      this.plotPh.setSeries(0, this.phX, this.phY);
    }
  }

  private ratio() {
    return (this.P.a * this.P.a * this.P.W * this.P.W) / (2 * this.P.g * this.P.L);
  }

  render() {
    const { ctx, cam } = this.env;
    const z = cam.zoom;
    const L = this.P.L, a = this.P.a;
    const yp = this.pivotY(this.t);
    // guide rail and motion-blur envelope of the vibrating pivot
    const [rx, rTop] = cam.toScreen(0, L * 0.25);
    const [, rBot] = cam.toScreen(0, -L * 0.42);
    ctx.fillStyle = '#121822';
    ctx.strokeStyle = 'rgba(170,185,215,0.25)';
    ctx.beginPath();
    ctx.roundRect(rx - 7, rTop, 14, rBot - rTop, 4);
    ctx.fill();
    ctx.stroke();
    const [, eTop] = cam.toScreen(0, a);
    const [, eBot] = cam.toScreen(0, -a);
    const gb = ctx.createLinearGradient(0, eTop - 10, 0, eBot + 10);
    gb.addColorStop(0, 'rgba(251,191,36,0)');
    gb.addColorStop(0.5, 'rgba(251,191,36,0.22)');
    gb.addColorStop(1, 'rgba(251,191,36,0)');
    ctx.fillStyle = gb;
    ctx.fillRect(rx - 20, eTop - 10, 40, eBot - eTop + 20);
    // motor + connecting rod below
    const [mx, my] = cam.toScreen(0, -L * 0.42 - 0.035);
    const crankR = Math.max(4, a * z);
    const ang = this.P.W * this.t;
    ctx.fillStyle = '#18202c';
    ctx.beginPath();
    ctx.arc(mx, my, Math.max(14, crankR + 8), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle = 'rgba(251,191,36,0.35)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(mx, my, crankR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = '#fbbf24';
    ctx.beginPath();
    ctx.arc(mx + Math.sin(ang) * crankR, my - Math.cos(ang) * crankR, 2.5, 0, Math.PI * 2);
    ctx.fill();
    tag(ctx, `${this.env.num('kf').toFixed(1)} Hz · a = ${(a * 1000).toFixed(1)} mm`, mx + 26, my, '#fbbf24');
    // slider block at the pivot
    const [px, py] = cam.toScreen(0, yp);
    ctx.fillStyle = '#2a3242';
    ctx.strokeStyle = 'rgba(200,210,230,0.35)';
    ctx.beginPath();
    ctx.roundRect(px - 14, py - 9, 28, 18, 3);
    ctx.fill();
    ctx.stroke();
    // upright reference
    ctx.setLineDash([3, 5]);
    ctx.strokeStyle = 'rgba(200,210,230,0.18)';
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(px, py - L * z * 1.2);
    ctx.stroke();
    ctx.setLineDash([]);
    if (this.env.bool('trails')) {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      if (this.ghost) drawTrail(ctx, cam, this.ghostTrail, (u) => `rgba(190,150,255,${0.6 * u * u})`, 2, 8);
      drawTrail(ctx, cam, this.trail, (u) => rgba(this.env.accentRGB, 0.8 * u * u), 2.5, 6);
      ctx.restore();
    }
    if (this.ghost) {
      const [gx, gy] = cam.toScreen(L * Math.sin(this.ghost[0]), yp - L * Math.cos(this.ghost[0]));
      ctx.save();
      ctx.globalAlpha = 0.5;
      rod(ctx, px, py, gx, gy, 3, [190, 160, 255]);
      metalBall(ctx, gx, gy, Math.max(7, 0.045 * z), METAL.violet, 0.3);
      ctx.restore();
    }
    const [bx, by] = cam.toScreen(L * Math.sin(this.y[0]), yp - L * Math.cos(this.y[0]));
    rod(ctx, px, py, bx, by, 4);
    bearing(ctx, px, py, 5);
    metalBall(ctx, bx, by, Math.max(8, 0.05 * z), METAL.gold, 0.6);
    if (this.drag?.mode === 'nudge') {
      const [ex, ey] = cam.toScreen(this.drag.ex, this.drag.ey);
      arrow(ctx, bx, by, ex, ey, this.env.accent, 2.5, `Δθ̇ ${this.nudgeDw().toFixed(2)} rad/s`);
    }
    const m = this.env.main;
    const R = this.ratio();
    tag(ctx, `a²Ω²/2gL = ${R.toFixed(2)} → upright is ${R > 1 ? 'STABLE' : 'UNSTABLE'}`, m.x + 12, m.y + 12, R > 1 ? '#4ade80' : '#fb7185');
    tag(ctx, 'tip: slow the transport to 0.05× to see the vibration', m.x + 12, m.y + m.h - 12, '#7d8699');
    scaleBar(ctx, m.x + m.w - 110, m.y + m.h - 30, z);
    this.renderInset();
  }

  private renderInset() {
    const r = this.env.inset;
    if (!r) return;
    const { ctx } = this.env;
    panel(ctx, r, 'Effective potential', this.env.accent, 'U_eff(θ) per unit mass');
    const a = { x: r.x + 44, y: r.y + 34, w: r.w - 58, h: r.h - 112 };
    const n = 240;
    const U = new Float64Array(n + 1), G = new Float64Array(n + 1);
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i <= n; i++) {
      const th = -Math.PI + (2 * Math.PI * i) / n;
      U[i] = kapitzaUeff(this.P, th);
      G[i] = -this.P.g * this.P.L * Math.cos(th);
      lo = Math.min(lo, U[i], G[i]);
      hi = Math.max(hi, U[i], G[i]);
    }
    const pad = (hi - lo) * 0.1 || 1;
    const A: Axes = { x0: -Math.PI, x1: Math.PI, y0: lo - pad, y1: hi + pad };
    axes(ctx, a, A, 'θ (0 = hanging, ±π = upright)', 'U (J/kg)', { xPi: true });
    const curve = (arr: Float64Array, c: string, dash: boolean) => {
      ctx.setLineDash(dash ? [5, 4] : []);
      ctx.strokeStyle = c;
      ctx.lineWidth = dash ? 1.2 : 2;
      ctx.beginPath();
      for (let i = 0; i <= n; i++) {
        const x = ax2sx(a, A, -Math.PI + (2 * Math.PI * i) / n), y = ax2sy(a, A, arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    };
    curve(G, 'rgba(226,232,240,0.55)', true);
    curve(U, rgba(this.env.accentRGB, 1), false);
    const th = wrapPi(this.y[0]);
    const bx = ax2sx(a, A, th), by = ax2sy(a, A, kapitzaUeff(this.P, th));
    metalBall(ctx, bx, by - 6, 6, METAL.gold, 0.5);
    // stability meter
    const R = this.ratio();
    const mY = r.y + r.h - 46;
    const mx0 = r.x + 44, mw = r.w - 58;
    ctx.fillStyle = 'rgba(255,255,255,0.05)';
    ctx.fillRect(mx0, mY, mw, 10);
    const frac = Math.min(1, R / 4);
    ctx.fillStyle = R > 1 ? '#4ade80' : '#fb7185';
    ctx.fillRect(mx0, mY, mw * frac, 10);
    const t1 = mx0 + mw * 0.25;
    ctx.fillStyle = '#e2e8f0';
    ctx.fillRect(t1 - 1, mY - 4, 2, 18);
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillStyle = 'rgba(200,210,230,0.75)';
    ctx.fillText(`stability a²Ω²/2gL = ${R.toFixed(2)}   (threshold 1)`, mx0, mY + 16);
    ctx.fillStyle = 'rgba(160,172,200,0.55)';
    ctx.fillText('dashed: gravity alone  −gL cos θ', mx0, mY - 22);
  }

  // ───────────────────────────────────────────── interaction
  private nudgeDw() {
    const d = this.drag;
    if (!d) return 0;
    const th = this.y[0];
    const yp = this.pivotY(this.t);
    const bx = this.P.L * Math.sin(th), by = yp - this.P.L * Math.cos(th);
    return (((d.ex - bx) * Math.cos(th) + (d.ey - by) * Math.sin(th)) * 3) / this.P.L;
  }

  down(p: Ptr, tool: string): boolean {
    if (inRect(this.env.inset, p.sx, p.sy)) return false;
    if (tool === 'perturb') {
      this.ghost = Float64Array.from(this.y);
      this.ghost[0] += 1e-6;
      this.ghostTrail.clear();
      this.env.host.toast('Ghost twin launched: θ + 10⁻⁶ rad');
      return false;
    }
    if (tool !== 'grab' && tool !== 'nudge') return false;
    const yp = this.pivotY(this.t);
    const [bx, by] = this.env.cam.toScreen(this.P.L * Math.sin(this.y[0]), yp - this.P.L * Math.cos(this.y[0]));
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
    d.ex = p.wx;
    d.ey = p.wy;
    if (d.mode === 'grab') {
      this.y[0] = Math.atan2(p.wx, -(p.wy - this.pivotY(this.t)));
      this.y[1] = 0;
      this.env.host.setStatus(`tilt from upright ${deg(wrapPi(Math.PI - this.y[0])).toFixed(1)}° — release`);
    }
  }

  up() {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    if (d.mode === 'nudge') this.y[1] += this.nudgeDw();
    else this.y[1] = 0;
    this.restart();
  }

  readouts(): Readout[] {
    const R = this.ratio();
    const fc = Math.sqrt(2 * this.P.g * this.P.L) / (2 * Math.PI * this.P.a);
    const tilt = deg(wrapPi(Math.PI - this.y[0]));
    const wslow = Math.sqrt(Math.max(0, (this.P.a * this.P.a * this.P.W * this.P.W) / (2 * this.P.L * this.P.L) - this.P.g / this.P.L));
    return [
      { label: 'Stability a²Ω²/2gL', value: R.toFixed(2), color: R > 1 ? '#4ade80' : '#fb7185' },
      { label: 'Critical frequency f_c', value: fc.toFixed(1), unit: 'Hz' },
      { label: 'Drive frequency f', value: this.env.num('kf').toFixed(1), unit: 'Hz' },
      { label: 'Tilt from upright', value: tilt.toFixed(1), unit: '°' },
      { label: 'Peak pivot accel.', value: ((this.P.a * this.P.W * this.P.W) / this.P.g).toFixed(1), unit: 'g' },
      { label: 'Slow wobble period', value: R > 1 && wslow > 0 ? fmt((2 * Math.PI) / wslow, 3) : '—', unit: 's' },
      ...(this.ghost ? [{ label: 'Ghost separation', value: fmt(this.ly.distance(this.y, this.ghost), 3), color: '#c4a5ff' }] : []),
    ];
  }

  clock() {
    return `t = ${this.t.toFixed(3)} s`;
  }
}
