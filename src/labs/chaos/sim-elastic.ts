/** Elastic (spring) pendulum: symplectic Yoshida-4, swing ↔ bounce energy exchange at 2:1 resonance. */
import { drift, fmt } from '../../core/math';
import type { Plot, Readout } from '../../core/types';
import { Stepper, Trail, deg, drawTrail, rad } from './common';
import type { Env, InsetMode, Ptr, Sim } from './common';
import { METAL, arrow, ax2sx, ax2sy, axes, coilSpring, hslCss, inRect, metalBall, panel, pivotMount, scaleBar, tag } from './draw';
import type { Axes } from './draw';
import { elasticEnergy, elasticStep } from './physics';
import type { ElasticParams } from './physics';

const H = 5e-4;

export class ElasticSim implements Sim {
  readonly params = ['g', 'em', 'ek', 'eL0', 'edamp', 'eth0', 'estretch', 'tune'];
  private env: Env;
  private P: ElasticParams = { m: 1, k: 29.43, L0: 1, g: 9.81, c: 0 };
  private s = new Float64Array(4);
  private ghost: Float64Array | null = null;
  private t = 0;
  private n = 0;
  private E0 = 0;
  private stepper = new Stepper();
  private trail = new Trail(1000);
  private ghostTrail = new Trail(1000);
  private hT: number[] = [];
  private hS: number[] = [];
  private hB: number[] = [];
  private plotE: Plot;
  private plotP: Plot;
  private phX: number[] = [];
  private phY: number[] = [];
  private plotTimer = 0;
  private drag: { mode: 'grab' | 'nudge'; ex: number; ey: number } | null = null;

  constructor(env: Env) {
    this.env = env;
    this.plotE = env.plot({ title: 'Swing ↔ bounce energy exchange (J)', type: 'line', series: [{ name: 'swing', color: '#7cc4ff' }, { name: 'bounce', color: '#f472b6' }], maxPoints: 700, xLabel: 't (s)' });
    this.plotP = env.plot({ title: 'Bob path (m)', type: 'xy', series: [{ name: 'trajectory', color: '#4ade80' }], equalAspect: true, xLabel: 'x (m)', yLabel: 'y (m)', height: 140 });
  }

  insetMode(): InsetMode {
    return 'side';
  }
  private req() {
    return this.P.L0 + (this.P.m * this.P.g) / this.P.k;
  }
  frame(): [number, number, number, number] {
    const e = this.env;
    const req = e.num('eL0') + (e.num('em') * e.num('g')) / e.num('ek');
    const R = req * 1.45;
    return [-R * 0.85, -R, R * 0.85, req * 0.15];
  }

  private readParams() {
    const e = this.env;
    this.P.m = e.num('em');
    this.P.k = e.num('ek');
    this.P.L0 = e.num('eL0');
    this.P.g = e.num('g');
    this.P.c = e.num('edamp');
  }

  reset() {
    this.readParams();
    const th = rad(this.env.num('eth0'));
    const r = this.req() + this.env.num('estretch');
    this.s.set([r * Math.sin(th), -r * Math.cos(th), 0, 0]);
    this.t = 0;
    this.ghost = null;
    this.restart();
    this.clearTrails();
  }

  private restart() {
    const e = elasticEnergy(this.P, this.s);
    this.E0 = e.T + e.V;
    this.hT = [];
    this.hS = [];
    this.hB = [];
    this.phX = [];
    this.phY = [];
    this.plotE.clear();
  }

  clearTrails() {
    this.trail.clear();
    this.ghostTrail.clear();
  }

  onParam(key: string) {
    if (key === 'tune') {
      const k = (3 * this.P.m * this.P.g) / this.P.L0;
      this.env.host.setParam('ek', +k.toFixed(2));
      this.env.host.toast(`k = 3mg/L₀ = ${k.toFixed(2)} N/m → ω_spring = 2 ω_swing`);
      return;
    }
    if (['em', 'ek', 'eL0', 'g', 'edamp'].includes(key)) {
      this.readParams();
      this.restart();
      this.env.refit();
    }
  }

  update(dt: number) {
    const every = Math.max(1, Math.round(1 / 120 / H));
    this.stepper.run(dt, H, this.env.deadline, () => {
      elasticStep(this.P, this.s, H);
      if (this.ghost) elasticStep(this.P, this.ghost, H);
      this.t += H;
      if (++this.n % every === 0) {
        this.trail.push(this.s[0], this.s[1], this.t);
        if (this.ghost) this.ghostTrail.push(this.ghost[0], this.ghost[1], this.t);
      }
    });
    if (!Number.isFinite(this.s[0] + this.s[1] + this.s[2] + this.s[3])) this.reset();
    const cap = Math.max(60, Math.round(this.env.num('trailLen') * 120));
    if (cap !== this.trail.cap) {
      this.trail = new Trail(cap);
      this.ghostTrail = new Trail(cap);
    }
    this.plotTimer += dt;
    if (this.plotTimer > 0.05) {
      this.plotTimer = 0;
      const e = elasticEnergy(this.P, this.s);
      this.plotE.push(this.t, [e.Eswing, e.Ebounce]);
      this.hT.push(this.t);
      this.hS.push(e.Eswing);
      this.hB.push(e.Ebounce);
      if (this.hT.length > 900) {
        this.hT.shift();
        this.hS.shift();
        this.hB.shift();
      }
      this.phX.push(this.s[0]);
      this.phY.push(this.s[1]);
      if (this.phX.length > 1500) {
        this.phX.splice(0, 300);
        this.phY.splice(0, 300);
      }
      this.plotP.setSeries(0, this.phX, this.phY);
    }
  }

  render() {
    const { ctx, cam } = this.env;
    const z = cam.zoom;
    const [px, py] = cam.toScreen(0, 0);
    const req = this.req();
    // equilibrium circle
    ctx.setLineDash([2, 6]);
    ctx.strokeStyle = 'rgba(160,180,220,0.1)';
    ctx.beginPath();
    ctx.arc(px, py, req * z, 0, Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);
    if (this.env.bool('trails')) {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      if (this.ghost) drawTrail(ctx, cam, this.ghostTrail, (u) => `rgba(190,150,255,${0.55 * u * u})`, 1.5, 12);
      drawTrail(ctx, cam, this.trail, (u, v) => hslCss(0.45 + 0.25 * Math.sin(v * 0.4), 0.85, 0.6, 0.85 * u * u), 2.2, 10);
      ctx.restore();
    }
    const r = Math.max(8, Math.min(26, (0.06 + 0.03 * Math.cbrt(this.P.m)) * z));
    const drawPend = (s: Float64Array, ghost: boolean) => {
      const [bx, by] = cam.toScreen(s[0], s[1]);
      const len = Math.hypot(bx - px, by - py) || 1;
      const ux = (bx - px) / len, uy = (by - py) / len;
      ctx.save();
      if (ghost) ctx.globalAlpha = 0.45;
      coilSpring(ctx, px, py, bx - ux * r * 0.9, by - uy * r * 0.9, 16, Math.max(5, Math.min(11, r * 0.5)), ghost ? [190, 160, 255] : [190, 200, 220], 1.7);
      metalBall(ctx, bx, by, r, ghost ? METAL.violet : METAL.rose, ghost ? 0.3 : 0.5);
      ctx.restore();
      return [bx, by];
    };
    if (this.ghost) drawPend(this.ghost, true);
    const [bx, by] = drawPend(this.s, false);
    pivotMount(ctx, px, py, 1);
    if (this.drag?.mode === 'nudge') {
      const [ex, ey] = cam.toScreen(this.drag.ex, this.drag.ey);
      arrow(ctx, bx, by, ex, ey, this.env.accent, 2.5, `Δv ${(Math.hypot(this.drag.ex - this.s[0], this.drag.ey - this.s[1]) * 3).toFixed(2)} m/s`);
    }
    const m = this.env.main;
    const ws = Math.sqrt(this.P.k / this.P.m), wp = Math.sqrt(this.P.g / req);
    const ratio = ws / wp;
    tag(ctx, `ω_spring / ω_swing = ${ratio.toFixed(3)}${Math.abs(ratio - 2) < 0.02 ? '  (2 : 1 internal resonance)' : ''}`, m.x + 12, m.y + 12, Math.abs(ratio - 2) < 0.02 ? '#4ade80' : '#cfd6e4');
    scaleBar(ctx, m.x + 12, m.y + m.h - 6, z);
    this.renderInset();
  }

  private renderInset() {
    const r = this.env.inset;
    if (!r) return;
    const { ctx } = this.env;
    panel(ctx, r, 'Energy exchange', this.env.accent, 'swing vs bounce');
    const a = { x: r.x + 44, y: r.y + 34, w: r.w - 58, h: r.h - 64 };
    const T = this.hT;
    const t1 = T.length ? T[T.length - 1] : 0;
    let mx = 1e-9;
    for (let i = 0; i < T.length; i++) mx = Math.max(mx, this.hS[i] + this.hB[i]);
    const A: Axes = { x0: Math.max(0, t1 - 45), x1: Math.max(45, t1), y0: 0, y1: mx * 1.1 };
    axes(ctx, a, A, 't (s)', 'E (J)');
    const fill = (arr: number[], base: number[] | null, c: string) => {
      ctx.fillStyle = c;
      ctx.beginPath();
      for (let i = 0; i < T.length; i++) {
        const x = ax2sx(a, A, T[i]), y = ax2sy(a, A, arr[i] + (base ? base[i] : 0));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      for (let i = T.length - 1; i >= 0; i--) ctx.lineTo(ax2sx(a, A, T[i]), ax2sy(a, A, base ? base[i] : 0));
      ctx.closePath();
      ctx.fill();
    };
    if (T.length > 1) {
      fill(this.hS, null, 'rgba(124,196,255,0.55)');
      fill(this.hB, this.hS, 'rgba(244,114,182,0.55)');
    }
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#7cc4ff';
    ctx.fillText('■ swing', a.x + 8, a.y + 20);
    ctx.fillStyle = '#f472b6';
    ctx.fillText('■ bounce (stacked)', a.x + 70, a.y + 20);
  }

  // ───────────────────────────────────────────── interaction
  down(p: Ptr, tool: string): boolean {
    if (inRect(this.env.inset, p.sx, p.sy)) return false;
    if (tool === 'perturb') {
      this.ghost = Float64Array.from(this.s);
      this.ghost[0] += 1e-6;
      this.ghostTrail.clear();
      this.env.host.toast('Ghost twin launched: x + 1 µm');
      return false;
    }
    if (tool !== 'grab' && tool !== 'nudge') return false;
    const [bx, by] = this.env.cam.toScreen(this.s[0], this.s[1]);
    if (Math.hypot(p.sx - bx, p.sy - by) > 50) return false;
    this.drag = { mode: tool, ex: p.wx, ey: p.wy };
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
      this.s[0] = p.wx;
      this.s[1] = Math.min(-0.05, p.wy);
      this.s[2] = 0;
      this.s[3] = 0;
      const rr = Math.hypot(this.s[0], this.s[1]);
      this.env.host.setStatus(`θ = ${deg(Math.atan2(this.s[0], -this.s[1])).toFixed(1)}°   stretch r − r_eq = ${((rr - this.req()) * 100).toFixed(1)} cm — release`);
    }
  }

  up() {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    if (d.mode === 'nudge') {
      this.s[2] += (d.ex - this.s[0]) * 3;
      this.s[3] += (d.ey - this.s[1]) * 3;
    }
    this.restart();
  }

  readouts(): Readout[] {
    const e = elasticEnergy(this.P, this.s);
    const E = e.T + e.V;
    const req = this.req();
    const ws = Math.sqrt(this.P.k / this.P.m), wp = Math.sqrt(this.P.g / req);
    const tot = Math.max(1e-12, e.Eswing + e.Ebounce);
    const out: Readout[] = [
      { label: 'Energy E', value: fmt(E), unit: 'J' },
      { label: this.P.c > 0 ? 'Dissipated' : 'Drift ΔE/E₀', value: drift(E, this.E0), color: this.P.c > 0 ? undefined : '#4ade80' },
      { label: 'ω_spring = √(k/m)', value: ws.toFixed(3), unit: 'rad/s' },
      { label: 'ω_swing = √(g/r_eq)', value: wp.toFixed(3), unit: 'rad/s' },
      { label: 'Frequency ratio', value: (ws / wp).toFixed(3), color: Math.abs(ws / wp - 2) < 0.02 ? '#4ade80' : undefined },
      { label: 'Swing share', value: ((100 * e.Eswing) / tot).toFixed(0), unit: '%' },
      { label: 'Bounce share', value: ((100 * e.Ebounce) / tot).toFixed(0), unit: '%' },
      { label: 'Integrator', value: 'Yoshida-4 · h = 0.5 ms' },
    ];
    return out;
  }

  clock() {
    return `t = ${this.t.toFixed(2)} s`;
  }
}
