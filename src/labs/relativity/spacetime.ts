/**
 * Minkowski-diagram view: rendering + pointer interaction.
 * Coordinates: events are stored in the lab frame S; they are displayed in the frame of
 * rapidity `phiD` (S′ when the boost is applied). The camera maps display (x′, ct′) to the screen.
 */
import { Camera2D } from '../../core/camera';
import { classify, gammaOf, interval2 } from './engine';
import { CYCLE, PAL, finalize } from './scene';
import type { Ev, Scene, WL } from './scene';

export interface STOptions {
  cones: boolean;
  hyper: boolean;
  simul: boolean;
  axes2: boolean;
  grid: boolean;
  nowLine: boolean;
  /** proper-time tick spacing in scene clock units */
  tick: number;
  /** is the diagram drawn in the boosted frame? */
  transformed: boolean;
}

type Tool = 'select' | 'event' | 'worldline' | 'pulse' | 'measure' | 'boost' | 'erase' | 'look';

const MONO = '"JetBrains Mono", ui-monospace, monospace';
const SANS = 'Inter, system-ui, sans-serif';

function niceStep(raw: number) {
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}
export function num(v: number, d = 3): string {
  if (!Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(2).replace('-', '−');
  return v.toFixed(d).replace('-', '−');
}
function rgba(hex: string, a: number) {
  if (hex.startsWith('hsl')) return hex.replace('hsl(', 'hsla(').replace(')', `, ${a})`);
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

export class SpacetimeView {
  readonly cam = new Camera2D({ flipY: true });
  scene!: Scene;
  /** displayed rapidity (relative to S) and the overlay frame's rapidity */
  phiD = 0;
  phiO = 0;
  /** display-frame time of the animated "now" line */
  now = 0;
  selA: Ev | null = null;
  selB: Ev | null = null;
  hover: Ev | null = null;
  private drag: Ev | null = null;
  private drawing: { pts: number[]; color: string; curT: number; curX: number; ok: boolean; clamped: boolean } | null = null;
  private boostDrag: { x: number } | null = null;
  private colorIdx = 0;
  private evCount = 0;
  private ch = 1;
  private sh = 0;
  private w = 1;
  private h = 1;
  private dashT = 0;
  /** callback: boost-drag wants a new rapidity */
  onBoostDrag: (dphi: number) => void = () => {};
  toast: (m: string) => void = () => {};

  setScene(s: Scene) {
    this.scene = s;
    this.selA = s.selA ?? null;
    this.selB = s.selB ?? null;
    this.hover = null;
    this.drag = null;
    this.drawing = null;
    this.boostDrag = null;
    this.evCount = 0;
    this.now = s.fit[1];
    this.fit();
  }

  resize(w: number, h: number) {
    this.w = w;
    this.h = h;
    this.cam.setViewport(w, h);
    if (this.scene) this.fit();
  }

  fit() {
    const [x0, t0, x1, t1] = this.scene.fit;
    // leave room for the palette (left), HUD (top right) and transport (bottom)
    const availW = Math.max(50, this.w - 150), availH = Math.max(50, this.h - 150);
    const z = Math.min(availW / (x1 - x0), availH / (t1 - t0));
    this.cam.zoom = z;
    this.cam.cx = (x0 + x1) / 2 - 10 / z;
    this.cam.cy = (t0 + t1) / 2 + 5 / z;
  }

  // ─────────────────────────────── coordinate helpers
  private setBoost(phi: number) {
    this.ch = Math.cosh(phi);
    this.sh = Math.sinh(phi);
  }
  /** lab (t, x) → display (T, X) */
  dT(t: number, x: number) {
    return this.ch * t - this.sh * x;
  }
  dX(t: number, x: number) {
    return this.ch * x - this.sh * t;
  }
  /** display → lab */
  labT(T: number, X: number) {
    return this.ch * T + this.sh * X;
  }
  labX(T: number, X: number) {
    return this.ch * X + this.sh * T;
  }
  private sx(X: number) {
    return (X - this.cam.cx) * this.cam.zoom + this.w / 2;
  }
  private sy(T: number) {
    return (this.cam.cy - T) * this.cam.zoom + this.h / 2;
  }
  /** lab event → screen */
  private ps(t: number, x: number): [number, number] {
    return [this.sx(this.dX(t, x)), this.sy(this.dT(t, x))];
  }

  update(dt: number) {
    this.dashT += dt;
    const s = this.scene;
    if (!s) return;
    // the "now" line sweeps through the visible display-frame time range
    const [, tb0, , tb1] = this.cam.bounds();
    this.now += dt * s.nowRate;
    if (this.now > tb1 || this.now < tb0 - 1) this.now = tb0;
  }

  /** τ of worldline w at display time T (NaN if not crossing) and the screen position */
  crossing(w: WL, T: number): { tau: number; t: number; x: number } | null {
    const p = w.pts;
    const n = p.length >> 1;
    for (let i = 1; i < n; i++) {
      const T0 = this.dT(p[2 * i - 2], p[2 * i - 1]), T1 = this.dT(p[2 * i], p[2 * i + 1]);
      if ((T0 <= T && T1 > T) || (T1 <= T && T0 > T)) {
        const f = (T - T0) / (T1 - T0);
        const t = p[2 * i - 2] + f * (p[2 * i] - p[2 * i - 2]);
        const x = p[2 * i - 1] + f * (p[2 * i + 1] - p[2 * i - 1]);
        const tau = w.tau ? w.tau[i - 1] + f * (w.tau[i] - w.tau[i - 1]) : NaN;
        return { tau, t, x };
      }
    }
    return null;
  }

  // ─────────────────────────────── rendering
  render(ctx: CanvasRenderingContext2D, dpr: number, o: STOptions, accent: string) {
    const s = this.scene;
    const W = this.w, H = this.h;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = '#05070b';
    ctx.fillRect(0, 0, W, H);
    const vg = ctx.createRadialGradient(W * 0.5, H * 0.45, 0, W * 0.5, H * 0.45, Math.max(W, H) * 0.75);
    vg.addColorStop(0, 'rgba(30,26,12,0.35)');
    vg.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = vg;
    ctx.fillRect(0, 0, W, H);
    if (!s) return;
    this.setBoost(this.phiD);
    const z = this.cam.zoom;
    const step = niceStep(70 / z);
    const [bx0, bt0, bx1, bt1] = this.cam.bounds();
    const big = (Math.abs(bx1 - bx0) + Math.abs(bt1 - bt0)) * 2 + Math.abs(this.cam.cx) + Math.abs(this.cam.cy);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // causal regions
    if (s.causal) this.drawCausal(ctx, s.causal);

    // display-frame grid and axes
    if (o.grid) {
      ctx.lineWidth = 1;
      ctx.strokeStyle = 'rgba(140,160,200,0.07)';
      ctx.beginPath();
      for (let x = Math.ceil(bx0 / step) * step; x <= bx1; x += step) {
        const X = Math.round(this.sx(x)) + 0.5;
        ctx.moveTo(X, 0);
        ctx.lineTo(X, H);
      }
      for (let t = Math.ceil(bt0 / step) * step; t <= bt1; t += step) {
        const Y = Math.round(this.sy(t)) + 0.5;
        ctx.moveTo(0, Y);
        ctx.lineTo(W, Y);
      }
      ctx.stroke();
    }
    const primed = o.transformed && Math.abs(this.phiD) > 1e-4;
    const pm = primed ? '′' : '';
    // axes of the display frame
    ctx.strokeStyle = 'rgba(200,210,235,0.38)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(this.sx(0), 0);
    ctx.lineTo(this.sx(0), H);
    ctx.moveTo(0, this.sy(0));
    ctx.lineTo(W, this.sy(0));
    ctx.stroke();
    ctx.font = `10px ${MONO}`;
    ctx.fillStyle = 'rgba(190,200,225,0.55)';
    // tick labels along the axes
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const y0s = Math.min(H - 70, Math.max(10, this.sy(0) + 4));
    for (let x = Math.ceil(bx0 / step) * step; x <= bx1; x += step) {
      if (Math.abs(x) < step * 1e-6) continue;
      ctx.fillText(num(x, step < 1 ? (step < 0.1 ? 2 : 1) : 0), this.sx(x), y0s);
    }
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const x0s = Math.min(W - 40, Math.max(70, this.sx(0) + 5));
    for (let t = Math.ceil(bt0 / step) * step; t <= bt1; t += step) {
      if (Math.abs(t) < step * 1e-6) continue;
      ctx.fillText(num(t, step < 1 ? (step < 0.1 ? 2 : 1) : 0), x0s, this.sy(t));
    }
    ctx.font = `600 12px ${SANS}`;
    ctx.fillStyle = 'rgba(230,235,250,0.85)';
    ctx.textAlign = 'left';
    ctx.fillText(`ct${pm}  (${s.units.len})`, Math.min(W - 90, Math.max(74, this.sx(0) + 8)), 84);
    ctx.textAlign = 'right';
    ctx.fillText(`x${pm}  (${s.units.len})`, W - 18, Math.min(H - 80, Math.max(90, this.sy(0) - 12)));

    // light cone of the origin
    ctx.strokeStyle = 'rgba(250,204,21,0.10)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 5]);
    ctx.beginPath();
    ctx.moveTo(this.sx(-big), this.sy(-big));
    ctx.lineTo(this.sx(big), this.sy(big));
    ctx.moveTo(this.sx(-big), this.sy(big));
    ctx.lineTo(this.sx(big), this.sy(-big));
    ctx.stroke();
    ctx.setLineDash([]);

    // the other frame's skewed grid & axes
    if (o.axes2) this.drawOtherFrame(ctx, step, big, o);

    // invariant hyperbolae
    if (o.hyper) {
      ctx.lineWidth = 1;
      ctx.strokeStyle = 'rgba(167,139,250,0.16)';
      ctx.beginPath();
      for (let k = 1; k <= 12; k++) {
        const sg = k * step;
        if (sg > big) break;
        this.hyperPath(ctx, sg, true, 1);
        this.hyperPath(ctx, sg, true, -1);
        this.hyperPath(ctx, sg, false, 1);
        this.hyperPath(ctx, sg, false, -1);
      }
      ctx.stroke();
    }

    // light cones of events
    if (o.cones) {
      for (const e of s.events) {
        if (e.cone || e === this.selA || e === this.selB || e === this.hover) this.drawCone(ctx, e, e === this.selA || e === this.selB || e === this.hover ? 1 : 0.7);
      }
    }

    // worldsheets
    for (const b of s.bands) {
      const pa = b.a.pts, pb = b.b.pts;
      ctx.beginPath();
      for (let i = 0; i < pa.length; i += 2) {
        const [X, Y] = this.ps(pa[i], pa[i + 1]);
        if (i === 0) ctx.moveTo(X, Y);
        else ctx.lineTo(X, Y);
      }
      for (let i = pb.length - 2; i >= 0; i -= 2) {
        const [X, Y] = this.ps(pb[i], pb[i + 1]);
        ctx.lineTo(X, Y);
      }
      ctx.closePath();
      ctx.fillStyle = b.color;
      ctx.fill();
      if (b.label) {
        const n = Math.min(pa.length, pb.length);
        const i = Math.floor(n / 4) * 2;
        const [Xa, Ya] = this.ps(pa[i], pa[i + 1]);
        const [Xb, Yb] = this.ps(pb[i], pb[i + 1]);
        ctx.font = `600 10px ${SANS}`;
        ctx.fillStyle = 'rgba(230,230,240,0.35)';
        ctx.textAlign = 'center';
        ctx.fillText(b.label.toUpperCase().split('').join(' '), (Xa + Xb) / 2, Math.min(H - 80, Math.max(90, (Ya + Yb) / 2)));
      }
    }

    // event hyperbolae (each event's own invariant track)
    for (const e of s.events) {
      if (!(e.hyper && o.hyper) && e !== this.selA && e !== this.selB) continue;
      const T = this.dT(e.t, e.x), X = this.dX(e.t, e.x);
      const s2 = T * T - X * X;
      if (Math.abs(s2) < 1e-9) continue;
      ctx.strokeStyle = rgba(e.color, 0.3);
      ctx.setLineDash([2, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      this.hyperPath(ctx, Math.sqrt(Math.abs(s2)), s2 > 0, s2 > 0 ? Math.sign(T) : Math.sign(X));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // lines of simultaneity
    if (o.simul) this.drawSimultaneity(ctx, big, o);

    // light rays
    for (const r of s.rays) {
      const t0 = r.ev ? r.ev.t : r.t, x0 = r.ev ? r.ev.x : r.x;
      const [X0, Y0] = this.ps(t0, x0);
      let X1: number, Y1: number;
      if (Number.isFinite(r.len)) [X1, Y1] = this.ps(t0 + r.len, x0 + r.dir * r.len);
      else {
        const L = Math.max(W, H) * 2;
        X1 = X0 + r.dir * L;
        Y1 = Y0 - L;
      }
      ctx.globalCompositeOperation = 'lighter';
      ctx.strokeStyle = rgba(r.color, r.faint ? 0.1 : 0.16);
      ctx.lineWidth = r.faint ? 3 : 6;
      ctx.beginPath();
      ctx.moveTo(X0, Y0);
      ctx.lineTo(X1, Y1);
      ctx.stroke();
      ctx.strokeStyle = rgba(r.color, r.faint ? 0.35 : 0.8);
      ctx.lineWidth = r.faint ? 0.8 : 1.3;
      ctx.stroke();
      // travelling photons
      if (!r.faint) {
        ctx.setLineDash([2.5, 13]);
        ctx.lineDashOffset = -this.dashT * 40;
        ctx.strokeStyle = 'rgba(255,250,220,0.95)';
        ctx.lineWidth = 2.4;
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.globalCompositeOperation = 'source-over';
    }

    // worldlines
    const tickLen = o.tick / s.units.tPer;
    for (const w of s.wls) this.drawWorldline(ctx, w, tickLen, o);

    // "now" line (display-frame simultaneity) with proper-time readings
    if (o.nowLine) {
      const Yn = this.sy(this.now);
      ctx.strokeStyle = rgba(accent, 0.22);
      ctx.setLineDash([6, 6]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, Yn);
      ctx.lineTo(W, Yn);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = `10px ${MONO}`;
      ctx.fillStyle = rgba(accent, 0.6);
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText(`now: t${pm} = ${num(this.now * s.units.tPer, 2)} ${s.units.time}`, 74, Yn - 3);
      for (const w of s.wls) {
        if (!w.marker || w.ghost) continue;
        const c = this.crossing(w, this.now);
        if (!c) continue;
        const [X, Y] = this.ps(c.t, c.x);
        this.glowDot(ctx, X, Y, w.faint ? 3 : 4.5, w.color, w.faint ? 0.6 : 1);
        if (!w.faint) {
          ctx.font = `10.5px ${MONO}`;
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          this.haloText(ctx, `τ ${num(c.tau * s.units.tPer, 2)}`, X + 9, Y - 9, rgba(w.color, 0.95));
        }
      }
    }

    // interval between the selected events
    if (this.selA && this.selB) this.drawInterval(ctx);

    // events
    for (const e of s.events) this.drawEvent(ctx, e);

    // worldline being drawn
    if (this.drawing) this.drawPreview(ctx);

    // hover tooltip for an event
    const he = this.drag ?? this.hover;
    if (he) this.eventTooltip(ctx, he, primed);
  }

  private hyperPath(ctx: CanvasRenderingContext2D, sg: number, timelike: boolean, sign: number) {
    const N = 90;
    const pmax = 4.2;
    for (let k = 0; k <= N; k++) {
      const p = -pmax + (2 * pmax * k) / N;
      const a = sg * Math.sinh(p), b = sign * sg * Math.cosh(p);
      const X = timelike ? a : b, T = timelike ? b : a;
      const sx = this.sx(X), sy = this.sy(T);
      if (k === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
  }

  private drawCausal(ctx: CanvasRenderingContext2D, O: Ev) {
    const [X, Y] = this.ps(O.t, O.x);
    const L = Math.max(this.w, this.h) * 3;
    const wedge = (dx1: number, dy1: number, dx2: number, dy2: number, col: string, a0: number) => {
      const g = ctx.createRadialGradient(X, Y, 0, X, Y, Math.max(this.w, this.h) * 0.8);
      g.addColorStop(0, rgba(col, a0));
      g.addColorStop(1, rgba(col, a0 * 0.35));
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.moveTo(X, Y);
      ctx.lineTo(X + dx1 * L, Y + dy1 * L);
      ctx.lineTo(X + dx2 * L, Y + dy2 * L);
      ctx.closePath();
      ctx.fill();
    };
    wedge(-1, -1, 1, -1, PAL.gold, 0.16);
    wedge(-1, 1, 1, 1, PAL.cyan, 0.13);
    wedge(-1, -1, -1, 1, '#6d5bd0', 0.07);
    wedge(1, -1, 1, 1, '#6d5bd0', 0.07);
    ctx.font = `600 11px ${SANS}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const lab = (txt: string, x: number, y: number, col: string) => {
      ctx.fillStyle = col;
      ctx.fillText(txt.split('').join(' '), Math.max(110, Math.min(this.w - 110, x)), Math.max(100, Math.min(this.h - 90, y)));
    };
    const r = Math.min(this.w, this.h) * 0.33;
    lab('ABSOLUTE FUTURE', X, Y - r, 'rgba(250,204,21,0.55)');
    lab('ABSOLUTE PAST', X, Y + r, 'rgba(103,232,249,0.5)');
    lab('ELSEWHERE', X - r * 1.15, Y, 'rgba(167,139,250,0.55)');
    lab('ELSEWHERE', X + r * 1.15, Y, 'rgba(167,139,250,0.55)');
  }

  private drawCone(ctx: CanvasRenderingContext2D, e: Ev, strength: number) {
    const [X, Y] = this.ps(e.t, e.x);
    const R = Math.min(this.w, this.h) * 0.42;
    const L = Math.max(this.w, this.h) * 2;
    for (const dir of [-1, 1]) {
      const col = dir < 0 ? PAL.gold : PAL.cyan;
      const g = ctx.createRadialGradient(X, Y, 0, X, Y, R);
      g.addColorStop(0, rgba(col, 0.2 * strength));
      g.addColorStop(0.6, rgba(col, 0.06 * strength));
      g.addColorStop(1, rgba(col, 0));
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.moveTo(X, Y);
      ctx.lineTo(X - L, Y + dir * L);
      ctx.lineTo(X + L, Y + dir * L);
      ctx.closePath();
      ctx.fill();
      for (const sx of [-1, 1]) {
        const lg = ctx.createLinearGradient(X, Y, X + sx * R * 0.9, Y + dir * R * 0.9);
        lg.addColorStop(0, rgba(col, 0.55 * strength));
        lg.addColorStop(1, rgba(col, 0));
        ctx.strokeStyle = lg;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(X, Y);
        ctx.lineTo(X + sx * R, Y + dir * R);
        ctx.stroke();
      }
    }
  }

  private drawOtherFrame(ctx: CanvasRenderingContext2D, step: number, big: number, o: STOptions) {
    const psi = this.phiO - this.phiD; // rapidity of the overlay frame seen from the display frame
    if (Math.abs(psi) < 1e-3) return;
    const c = Math.cosh(psi), sn = Math.sinh(psi);
    // overlay coords (t″, x″) → display: T = c t″ + sn x″, X = c x″ + sn t″
    const toS = (tt: number, xx: number): [number, number] => [this.sx(c * xx + sn * tt), this.sy(c * tt + sn * xx)];
    const M = big;
    const lines = Math.min(80, Math.ceil(M / step));
    const col = o.transformed ? PAL.sky : PAL.gold;
    ctx.lineWidth = 1;
    ctx.strokeStyle = rgba(col, 0.09);
    ctx.beginPath();
    for (let k = -lines; k <= lines; k++) {
      if (k === 0) continue;
      const v = k * step;
      let [a, b] = toS(-M, v);
      ctx.moveTo(a, b);
      [a, b] = toS(M, v);
      ctx.lineTo(a, b);
      [a, b] = toS(v, -M);
      ctx.moveTo(a, b);
      [a, b] = toS(v, M);
      ctx.lineTo(a, b);
    }
    ctx.stroke();
    ctx.strokeStyle = rgba(col, 0.75);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let [a, b] = toS(-M, 0);
    ctx.moveTo(a, b);
    [a, b] = toS(M, 0);
    ctx.lineTo(a, b);
    [a, b] = toS(0, -M);
    ctx.moveTo(a, b);
    [a, b] = toS(0, M);
    ctx.lineTo(a, b);
    ctx.stroke();
    // unit marks along the skewed axes (calibration hyperbolae intersect here)
    ctx.fillStyle = rgba(col, 0.85);
    for (let k = -lines; k <= lines; k++) {
      if (k === 0) continue;
      for (const [tt, xx] of [[k * step, 0], [0, k * step]]) {
        const [px, py] = toS(tt, xx);
        if (px < -20 || py < -20 || px > this.w + 20 || py > this.h + 20) continue;
        ctx.beginPath();
        ctx.arc(px, py, 1.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    // labels near the edge of the view
    const name = o.transformed ? ['ct', 'x'] : ['ct′', 'x′'];
    const sub = o.transformed ? 'lab S' : 'S′';
    ctx.font = `600 12px ${SANS}`;
    ctx.textBaseline = 'middle';
    const tAxis = this.edgePoint(toS, 1, 0), xAxis = this.edgePoint(toS, 0, 1);
    if (tAxis) {
      ctx.textAlign = 'left';
      this.haloText(ctx, `${name[0]}  (${sub})`, tAxis[0] + 8, tAxis[1] + 12, rgba(col, 0.95));
    }
    if (xAxis) {
      ctx.textAlign = 'right';
      this.haloText(ctx, `${name[1]}  (${sub})`, xAxis[0] - 8, xAxis[1] - 12, rgba(col, 0.95));
    }
  }

  /** where an overlay axis (direction tt, xx) leaves the inner view rectangle */
  private edgePoint(toS: (t: number, x: number) => [number, number], tt: number, xx: number): [number, number] | null {
    const [ox, oy] = toS(0, 0);
    const [dx0, dy0] = toS(tt, xx);
    let dx = dx0 - ox, dy = dy0 - oy;
    const L = Math.hypot(dx, dy);
    if (L < 1e-9) return null;
    dx /= L;
    dy /= L;
    const m = 80;
    let best = Infinity;
    if (dx > 1e-9) best = Math.min(best, (this.w - m - ox) / dx);
    if (dx < -1e-9) best = Math.min(best, (m - ox) / dx);
    if (dy > 1e-9) best = Math.min(best, (this.h - m - oy) / dy);
    if (dy < -1e-9) best = Math.min(best, (m + 20 - oy) / dy);
    if (!Number.isFinite(best) || best < 0) return null;
    return [ox + dx * best, oy + dy * best];
  }

  private drawSimultaneity(ctx: CanvasRenderingContext2D, big: number, o: STOptions) {
    const s = this.scene;
    const psi = this.phiO - this.phiD;
    const tn = Math.tanh(psi);
    const colO = o.transformed ? PAL.sky : PAL.gold;
    for (const e of s.events) {
      if (!(e.simul || e === this.selA || e === this.selB)) continue;
      const T = this.dT(e.t, e.x), X = this.dX(e.t, e.x);
      // display-frame simultaneity: horizontal
      ctx.strokeStyle = rgba(e.color === PAL.white ? '#dfe6f5' : e.color, 0.35);
      ctx.setLineDash([5, 5]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, this.sy(T));
      ctx.lineTo(this.w, this.sy(T));
      ctx.stroke();
      // overlay frame's simultaneity: slope dT/dX = tanh ψ
      if (o.axes2 && Math.abs(psi) > 1e-3) {
        ctx.strokeStyle = rgba(colO, 0.45);
        ctx.setLineDash([2, 4]);
        ctx.beginPath();
        ctx.moveTo(this.sx(X - big), this.sy(T - big * tn));
        ctx.lineTo(this.sx(X + big), this.sy(T + big * tn));
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    // the travelling twin's lines of simultaneity (to the Earth worldline)
    if (s.fanTo !== undefined) {
      for (const w of s.wls) {
        if (!w.fan || !w.tau) continue;
        const p = w.pts;
        const tick = (s.tick / s.units.tPer) * 0.5;
        const total = w.tau[w.tau.length - 1];
        ctx.lineWidth = 1;
        let i = 1;
        for (let k = 1; k * tick < total; k++) {
          const tau = k * tick;
          while (i < w.tau.length - 1 && w.tau[i] < tau) i++;
          const f = (tau - w.tau[i - 1]) / Math.max(1e-12, w.tau[i] - w.tau[i - 1]);
          const t = p[2 * i - 2] + f * (p[2 * i] - p[2 * i - 2]);
          const x = p[2 * i - 1] + f * (p[2 * i + 1] - p[2 * i - 1]);
          const dt = p[2 * i] - p[2 * i - 2], dx = p[2 * i + 1] - p[2 * i - 1];
          // traveller's simultaneity direction in S: (Δt, Δx) ∝ (dx, dt) → reach x = fanTo
          if (Math.abs(dt) < 1e-12) continue;
          const tf = t + ((s.fanTo - x) * dx) / dt;
          const [X0, Y0] = this.ps(t, x);
          const [X1, Y1] = this.ps(tf, s.fanTo);
          ctx.strokeStyle = rgba(w.color, 0.13);
          ctx.beginPath();
          ctx.moveTo(X0, Y0);
          ctx.lineTo(X1, Y1);
          ctx.stroke();
        }
      }
    }
  }

  private drawWorldline(ctx: CanvasRenderingContext2D, w: WL, tickLen: number, o: STOptions) {
    const p = w.pts;
    const n = p.length >> 1;
    if (n < 2) return;
    const wid = w.width ?? (w.faint ? 1.2 : 2);
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const [X, Y] = this.ps(p[2 * i], p[2 * i + 1]);
      if (i === 0) ctx.moveTo(X, Y);
      else ctx.lineTo(X, Y);
    }
    if (w.dashed) ctx.setLineDash([7, 6]);
    if (!w.faint) {
      ctx.globalCompositeOperation = 'lighter';
      ctx.strokeStyle = rgba(w.color, 0.1);
      ctx.lineWidth = wid + 9;
      ctx.stroke();
      ctx.strokeStyle = rgba(w.color, 0.18);
      ctx.lineWidth = wid + 4;
      ctx.stroke();
      ctx.globalCompositeOperation = 'source-over';
    }
    ctx.strokeStyle = rgba(w.color, w.faint ? 0.55 : 0.95);
    ctx.lineWidth = wid;
    ctx.stroke();
    ctx.setLineDash([]);
    // proper-time ticks
    if (w.ticks && w.tau && !w.ghost && tickLen > 0) {
      const tau = w.tau;
      const total = tau[n - 1];
      const count = Math.min(600, Math.floor(total / tickLen));
      let i = 1;
      let px = NaN, py = NaN, lx = -1e9, ly = -1e9;
      ctx.font = `9.5px ${MONO}`;
      ctx.textBaseline = 'middle';
      for (let k = 1; k <= count; k++) {
        const tk = k * tickLen;
        while (i < n - 1 && tau[i] < tk) i++;
        const seg = tau[i] - tau[i - 1];
        if (seg <= 0) continue;
        const f = (tk - tau[i - 1]) / seg;
        const t = p[2 * i - 2] + f * (p[2 * i] - p[2 * i - 2]);
        const x = p[2 * i - 1] + f * (p[2 * i + 1] - p[2 * i - 1]);
        const dt = p[2 * i] - p[2 * i - 2], dx = p[2 * i + 1] - p[2 * i - 1];
        // tick along the mover's own line of simultaneity: lab direction (Δt, Δx) = (dx, dt)
        const sT = this.dT(dx, dt), sX = this.dX(dx, dt);
        let ux = sX, uy = -sT;
        const L = Math.hypot(ux, uy) || 1;
        ux /= L;
        uy /= L;
        const [X, Y] = this.ps(t, x);
        const major = k % 5 === 0;
        const r = major ? 7 : 4.5;
        ctx.strokeStyle = rgba(w.color, major ? 1 : 0.85);
        ctx.lineWidth = major ? 1.6 : 1.1;
        ctx.beginPath();
        ctx.moveTo(X - ux * r, Y - uy * r);
        ctx.lineTo(X + ux * r, Y + uy * r);
        ctx.stroke();
        // label stride from the local on-screen tick spacing (labels ≥ ~34 px apart)
        const sp = Number.isFinite(px) ? Math.hypot(X - px, Y - py) : 1e9;
        px = X;
        py = Y;
        const stride = sp >= 34 ? 1 : sp * 2 >= 34 ? 2 : sp * 5 >= 34 ? 5 : sp * 10 >= 34 ? 10 : sp * 20 >= 34 ? 20 : 50;
        if (!w.faint && k % stride === 0 && Math.hypot(X - lx, Y - ly) > 22) {
          lx = X;
          ly = Y;
          const v = tk * this.scene.units.tPer;
          ctx.textAlign = ux > 0 ? 'left' : 'right';
          ctx.fillStyle = rgba(w.color, 0.75);
          ctx.fillText(num(v, Math.abs(v - Math.round(v)) < 1e-6 ? 0 : 1), X + ux * (r + 3), Y + uy * (r + 3));
        }
      }
    }
    // label
    if (w.label) {
      const atStart = w.labelAt === 'start';
      const j = atStart ? 0 : n - 1;
      let [X, Y] = this.ps(p[2 * j], p[2 * j + 1]);
      X = Math.max(80, Math.min(this.w - 20, X));
      Y = Math.max(96, Math.min(this.h - 80, Y));
      ctx.font = `${w.faint ? 500 : 600} 11px ${SANS}`;
      ctx.textAlign = X > this.w - 140 ? 'right' : 'left';
      ctx.textBaseline = 'bottom';
      this.haloText(ctx, w.label, X + (X > this.w - 140 ? -6 : 6), Y - 4, rgba(w.color, w.faint ? 0.7 : 1));
    }
  }

  private glowDot(ctx: CanvasRenderingContext2D, X: number, Y: number, r: number, col: string, a = 1) {
    ctx.globalCompositeOperation = 'lighter';
    const g = ctx.createRadialGradient(X, Y, 0, X, Y, r * 4);
    g.addColorStop(0, rgba(col, 0.7 * a));
    g.addColorStop(0.35, rgba(col, 0.22 * a));
    g.addColorStop(1, rgba(col, 0));
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(X, Y, r * 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = rgba(col, a);
    ctx.beginPath();
    ctx.arc(X, Y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = `rgba(255,255,255,${0.85 * a})`;
    ctx.beginPath();
    ctx.arc(X, Y, r * 0.45, 0, Math.PI * 2);
    ctx.fill();
  }

  private drawEvent(ctx: CanvasRenderingContext2D, e: Ev) {
    const [X, Y] = this.ps(e.t, e.x);
    if (X < -40 || Y < -40 || X > this.w + 40 || Y > this.h + 40) return;
    const sel = e === this.selA || e === this.selB;
    const hov = e === this.hover;
    const kind = e.kind ?? 'dot';
    if (kind === 'burst') {
      ctx.globalCompositeOperation = 'lighter';
      ctx.strokeStyle = rgba(e.color, 0.85);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (let k = 0; k < 8; k++) {
        const a = (k / 8) * Math.PI * 2 + 0.3;
        const r0 = 2, r1 = k % 2 ? 5 : 8;
        ctx.moveTo(X + Math.cos(a) * r0, Y + Math.sin(a) * r0);
        ctx.lineTo(X + Math.cos(a) * r1, Y + Math.sin(a) * r1);
      }
      ctx.stroke();
      ctx.globalCompositeOperation = 'source-over';
      this.glowDot(ctx, X, Y, 1.8, e.color, 0.9);
    } else if (kind === 'strike') {
      this.glowDot(ctx, X, Y, 5, '#fff7d6', 1);
      ctx.strokeStyle = 'rgba(255,247,214,0.9)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(X + 4, Y - 26);
      ctx.lineTo(X - 3, Y - 13);
      ctx.lineTo(X + 3, Y - 12);
      ctx.lineTo(X - 2, Y - 3);
      ctx.stroke();
    } else if (kind === 'hit') {
      this.glowDot(ctx, X, Y, 3, e.color, 0.95);
      ctx.strokeStyle = rgba(e.color, 0.7);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(X, Y, 7, 0, Math.PI * 2);
      ctx.stroke();
    } else {
      this.glowDot(ctx, X, Y, kind === 'small' ? 2.8 : 4.2, e.color, 1);
    }
    if (sel || hov) {
      ctx.strokeStyle = sel ? 'rgba(255,255,255,0.9)' : 'rgba(255,255,255,0.5)';
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.arc(X, Y, 10, 0, Math.PI * 2);
      ctx.stroke();
      if (sel) {
        ctx.font = `700 9px ${SANS}`;
        ctx.fillStyle = '#05070b';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const tag = e === this.selA ? 'A' : 'B';
        ctx.fillStyle = 'rgba(255,255,255,0.92)';
        ctx.beginPath();
        ctx.arc(X - 10, Y + 10, 6.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#05070b';
        ctx.fillText(tag, X - 10, Y + 10.5);
      }
    }
    if (e.label) {
      ctx.font = `600 11px ${SANS}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      const lx = kind === 'strike' ? X + 10 : X + 10, ly = kind === 'strike' ? Y + 12 : Y - 11;
      this.haloText(ctx, e.label, lx, ly, e.color === PAL.white ? '#eef2ff' : e.color);
      if (e.note) {
        ctx.font = `10.5px ${MONO}`;
        this.haloText(ctx, e.note, lx, ly + 14, 'rgba(235,240,255,0.85)');
      }
    }
  }

  private haloText(ctx: CanvasRenderingContext2D, txt: string, x: number, y: number, col: string) {
    ctx.lineWidth = 3.5;
    ctx.strokeStyle = 'rgba(5,7,11,0.85)';
    ctx.strokeText(txt, x, y);
    ctx.fillStyle = col;
    ctx.fillText(txt, x, y);
  }

  /** interval data between the selected events in the lab frame and in the frame of rapidity phi */
  intervalData(phi: number) {
    const A = this.selA, B = this.selB;
    if (!A || !B) return null;
    const dt = B.t - A.t, dx = B.x - A.x;
    const c = Math.cosh(phi), sn = Math.sinh(phi);
    const dtp = c * dt - sn * dx, dxp = c * dx - sn * dt;
    return { dt, dx, dtp, dxp, s2: interval2(dt, dx), s2p: interval2(dtp, dxp), cls: classify(dt, dx, 1e-6) };
  }

  private drawInterval(ctx: CanvasRenderingContext2D) {
    const A = this.selA!, B = this.selB!;
    const [XA, YA] = this.ps(A.t, A.x);
    const [XB, YB] = this.ps(B.t, B.x);
    const d = this.intervalData(0)!;
    const col = d.cls === 'timelike' ? PAL.gold : d.cls === 'spacelike' ? PAL.violet : '#ffffff';
    ctx.strokeStyle = rgba(col, 0.9);
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(XA, YA);
    ctx.lineTo(XB, YB);
    ctx.stroke();
    ctx.setLineDash([]);
    // invariant locus of B around A: the hyperbola (T−TA)² − (X−XA)² = s²
    if (d.cls !== 'lightlike') {
      const sg = Math.sqrt(Math.abs(d.s2));
      const TA = this.dT(A.t, A.x), XAd = this.dX(A.t, A.x);
      const TB = this.dT(B.t, B.x), XBd = this.dX(B.t, B.x);
      const tl = d.cls === 'timelike';
      const sign = tl ? Math.sign(TB - TA) : Math.sign(XBd - XAd);
      const p0 = Math.asinh((tl ? XBd - XAd : TB - TA) / sg);
      ctx.strokeStyle = rgba(col, 0.55);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (let k = 0; k <= 80; k++) {
        const p = p0 - 2.2 + (4.4 * k) / 80;
        const a = sg * Math.sinh(p), b = sign * sg * Math.cosh(p);
        const X = XAd + (tl ? a : b), T = TA + (tl ? b : a);
        if (k === 0) ctx.moveTo(this.sx(X), this.sy(T));
        else ctx.lineTo(this.sx(X), this.sy(T));
      }
      ctx.stroke();
    }
  }

  private drawPreview(ctx: CanvasRenderingContext2D) {
    const d = this.drawing!;
    const p = d.pts;
    const n = p.length >> 1;
    ctx.strokeStyle = rgba(d.color, 0.95);
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const [X, Y] = this.ps(p[2 * i], p[2 * i + 1]);
      if (i === 0) ctx.moveTo(X, Y);
      else ctx.lineTo(X, Y);
    }
    ctx.stroke();
    const [Xl, Yl] = this.ps(p[2 * n - 2], p[2 * n - 1]);
    const Xc = this.sx(d.curX), Yc = this.sy(d.curT);
    // light cone guide at the last vertex
    ctx.strokeStyle = 'rgba(250,204,21,0.35)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(Xl, Yl);
    ctx.lineTo(Xl - 400, Yl - 400);
    ctx.moveTo(Xl, Yl);
    ctx.lineTo(Xl + 400, Yl - 400);
    ctx.stroke();
    ctx.setLineDash(d.ok ? [] : [4, 4]);
    ctx.strokeStyle = d.ok ? (d.clamped ? PAL.orange : rgba(d.color, 0.9)) : PAL.red;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(Xl, Yl);
    ctx.lineTo(Xc, Yc);
    ctx.stroke();
    ctx.setLineDash([]);
    const lastT = this.dT(p[2 * n - 2], p[2 * n - 1]), lastX = this.dX(p[2 * n - 2], p[2 * n - 1]);
    const dT = d.curT - lastT, dX = d.curX - lastX;
    ctx.font = `10.5px ${MONO}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    if (d.ok) {
      const b = dX / dT;
      this.haloText(ctx, `β = ${num(b, 3)}  γ = ${num(gammaOf(b), 3)}${d.clamped ? '  (clamped to timelike)' : ''}`, Xc + 12, Yc - 12, d.clamped ? PAL.orange : '#eef2ff');
    } else {
      this.haloText(ctx, 'worldlines must point into the future light cone', Xc + 12, Yc - 12, PAL.red);
    }
  }

  private eventTooltip(ctx: CanvasRenderingContext2D, e: Ev, primed: boolean) {
    const s = this.scene;
    const [X, Y] = this.ps(e.t, e.x);
    const u = s.units;
    const T = this.dT(e.t, e.x), Xd = this.dX(e.t, e.x);
    const lines = [`S : ct = ${num(e.t)}  x = ${num(e.x)} ${u.len}`];
    if (primed) lines.push(`S′: ct′ = ${num(T)}  x′ = ${num(Xd)} ${u.len}`);
    const s2 = e.t * e.t - e.x * e.x;
    lines.push(`s² from O = ${num(s2)} ${u.len}²  (${classify(e.t, e.x, 1e-6)})`);
    ctx.font = `10.5px ${MONO}`;
    const wBox = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 16;
    const hBox = lines.length * 15 + 10;
    let bx = X + 16, by = Y + 14;
    if (bx + wBox > this.w - 10) bx = X - 16 - wBox;
    if (by + hBox > this.h - 70) by = Y - 14 - hBox;
    ctx.fillStyle = 'rgba(10,12,18,0.88)';
    ctx.strokeStyle = 'rgba(250,204,21,0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(bx, by, wBox, hBox, 6);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = 'rgba(230,236,250,0.9)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    lines.forEach((l, i) => ctx.fillText(l, bx + 8, by + 6 + i * 15));
  }

  // ─────────────────────────────── interaction
  private pick(mx: number, my: number, r = 14): Ev | null {
    let best: Ev | null = null;
    let bd = r * r;
    for (const e of this.scene.events) {
      const [X, Y] = this.ps(e.t, e.x);
      const d = (X - mx) ** 2 + (Y - my) ** 2;
      if (d < bd) {
        bd = d;
        best = e;
      }
    }
    return best;
  }
  private toLab(mx: number, my: number): [number, number] {
    const [X, T] = this.cam.toWorld(mx, my);
    return [this.labT(T, X), this.labX(T, X)];
  }
  private newEvent(t: number, x: number, prefix = 'E'): Ev {
    const e: Ev = { t, x, label: `${prefix}${++this.evCount}`, color: CYCLE[this.colorIdx++ % CYCLE.length], cone: false, hyper: false };
    this.scene.events.push(e);
    return e;
  }

  pointerDown(mx: number, my: number, tool: Tool) {
    if (!this.scene) return;
    this.setBoost(this.phiD);
    const hit = this.pick(mx, my);
    switch (tool) {
      case 'select':
        this.drag = hit;
        if (hit) {
          if (this.selA && this.selB) {
            if (hit !== this.selA && hit !== this.selB) {
              this.selA = this.selB;
              this.selB = hit;
            }
          } else if (!this.selA) this.selA = hit;
          else if (hit !== this.selA) this.selB = hit;
        }
        break;
      case 'event': {
        const [t, x] = this.toLab(mx, my);
        const e = this.newEvent(t, x);
        e.cone = true;
        this.drag = e;
        break;
      }
      case 'pulse': {
        let e = hit;
        if (!e) {
          const [t, x] = this.toLab(mx, my);
          e = this.newEvent(t, x, 'L');
          e.color = PAL.amber;
        }
        this.scene.rays.push({ ev: e, t: e.t, x: e.x, dir: 1, len: Infinity, color: PAL.amber }, { ev: e, t: e.t, x: e.x, dir: -1, len: Infinity, color: PAL.amber });
        break;
      }
      case 'measure': {
        let e = hit ?? this.pick(mx, my, 22);
        if (!e) {
          const [t, x] = this.toLab(mx, my);
          e = this.newEvent(t, x);
        }
        if (!this.selA || this.selB) {
          this.selA = e;
          this.selB = null;
        } else if (e !== this.selA) this.selB = e;
        break;
      }
      case 'worldline': {
        let t: number, x: number;
        if (hit) {
          t = hit.t;
          x = hit.x;
        } else [t, x] = this.toLab(mx, my);
        const [X, T] = this.cam.toWorld(mx, my);
        this.drawing = { pts: [t, x], color: CYCLE[this.colorIdx++ % CYCLE.length], curT: T, curX: X, ok: false, clamped: false };
        break;
      }
      case 'boost':
        this.boostDrag = { x: mx };
        break;
      case 'erase':
        this.erase(mx, my);
        break;
      default:
        break;
    }
  }

  pointerMove(mx: number, my: number, tool: Tool, buttons: number) {
    if (!this.scene) return;
    this.setBoost(this.phiD);
    if (this.drag && buttons & 1) {
      const [t, x] = this.toLab(mx, my);
      this.drag.t = t;
      this.drag.x = x;
      return;
    }
    if (this.boostDrag && buttons & 1) {
      const dx = mx - this.boostDrag.x;
      this.boostDrag.x = mx;
      this.onBoostDrag(dx * 0.0045);
      return;
    }
    if (this.drawing && buttons & 1) {
      const d = this.drawing;
      const p = d.pts;
      const n = p.length >> 1;
      const lastT = this.dT(p[2 * n - 2], p[2 * n - 1]), lastX = this.dX(p[2 * n - 2], p[2 * n - 1]);
      let [X, T] = this.cam.toWorld(mx, my);
      const dT = T - lastT;
      let dX = X - lastX;
      d.ok = dT > 2 / this.cam.zoom;
      d.clamped = false;
      if (d.ok && Math.abs(dX) > 0.97 * dT) {
        dX = Math.sign(dX) * 0.97 * dT;
        d.clamped = true;
        X = lastX + dX;
      }
      d.curT = T;
      d.curX = X;
      if (d.ok && Math.hypot(dX, dT) * this.cam.zoom > 18) {
        p.push(this.labT(T, X), this.labX(T, X));
      }
      return;
    }
    this.hover = tool === 'select' || tool === 'measure' || tool === 'erase' || tool === 'pulse' || tool === 'worldline' ? this.pick(mx, my) : null;
  }

  pointerUp() {
    if (this.drawing) {
      const d = this.drawing;
      if (d.ok) {
        const p = d.pts;
        const n = p.length >> 1;
        const lastT = this.dT(p[2 * n - 2], p[2 * n - 1]);
        if (d.curT - lastT > 4 / this.cam.zoom) p.push(this.labT(d.curT, d.curX), this.labX(d.curT, d.curX));
      }
      if (d.pts.length >= 4) {
        const w = finalize({ pts: d.pts, color: d.color, ticks: true, marker: true });
        const tau = w.tau![w.tau!.length - 1];
        w.label = `τ = ${num(tau * this.scene.units.tPer, 2)} ${this.scene.units.time}`;
        this.scene.wls.push(w);
      } else this.toast('Drag upward (inside the light cone) to draw a worldline');
      this.drawing = null;
    }
    this.drag = null;
    this.boostDrag = null;
  }

  pointerLeave() {
    this.hover = null;
  }

  deleteSelected(): boolean {
    const e = this.hover ?? this.selB ?? this.selA;
    if (!e) return false;
    this.removeEvent(e);
    return true;
  }

  private removeEvent(e: Ev) {
    const s = this.scene;
    s.events = s.events.filter((x) => x !== e);
    s.rays = s.rays.filter((r) => r.ev !== e);
    if (this.selA === e) this.selA = this.selB, this.selB = null;
    if (this.selB === e) this.selB = null;
    if (this.hover === e) this.hover = null;
    if (s.causal === e) s.causal = undefined;
  }

  private erase(mx: number, my: number) {
    const s = this.scene;
    const e = this.pick(mx, my, 12);
    if (e) {
      this.removeEvent(e);
      return;
    }
    const segDist = (ax: number, ay: number, bx: number, by: number) => {
      const vx = bx - ax, vy = by - ay;
      const L2 = vx * vx + vy * vy || 1;
      const u = Math.max(0, Math.min(1, ((mx - ax) * vx + (my - ay) * vy) / L2));
      return Math.hypot(ax + u * vx - mx, ay + u * vy - my);
    };
    let bestW: WL | null = null;
    let bd = 8;
    for (const w of s.wls) {
      const p = w.pts;
      for (let i = 1; i < p.length / 2; i++) {
        const [a, b] = this.ps(p[2 * i - 2], p[2 * i - 1]);
        const [c, d] = this.ps(p[2 * i], p[2 * i + 1]);
        const dd = segDist(a, b, c, d);
        if (dd < bd) {
          bd = dd;
          bestW = w;
        }
      }
    }
    if (bestW) {
      s.wls = s.wls.filter((w) => w !== bestW);
      s.bands = s.bands.filter((b) => b.a !== bestW && b.b !== bestW);
      return;
    }
    for (let k = 0; k < s.rays.length; k++) {
      const r = s.rays[k];
      const t0 = r.ev ? r.ev.t : r.t, x0 = r.ev ? r.ev.x : r.x;
      const L = Number.isFinite(r.len) ? r.len : 1e4;
      const [a, b] = this.ps(t0, x0);
      const [c, d] = this.ps(t0 + L, x0 + r.dir * L);
      if (segDist(a, b, c, d) < 8) {
        s.rays.splice(k, 1);
        return;
      }
    }
  }

  get isInteracting() {
    return !!(this.drag || this.drawing || this.boostDrag);
  }
}
