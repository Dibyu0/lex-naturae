/**
 * Light clocks (time dilation) and a passing train (length contraction + relativistic
 * Doppler colour with light-travel delay). Lab-frame animation, c_vis = 3 units / s.
 */
import { dopplerAtRetarded, gammaOf, retardedX, toSRGB8, wavelengthColor } from './engine';

const MONO = '"JetBrains Mono", ui-monospace, monospace';
const SANS = 'Inter, system-ui, sans-serif';
export const C_VIS = 3; // units per second
const HC = 2.5; // clock height (mirror separation)
const L0 = 5; // proper length of the train
const LAMBDA0 = 525; // rest-frame colour of the train (nm)

export class LightClockView {
  t = 0;
  tauM = 0;
  private phaseS = 0;
  private phaseM = 0;
  private xm = -4.6;
  private trail: number[] = [];
  private xf = -6;
  private w = 1;
  private h = 1;
  private scale = 40;
  private ox = 0;
  private oy = 0;
  beta = 0.6;

  reset() {
    this.t = 0;
    this.tauM = 0;
    this.phaseS = 0;
    this.phaseM = 0;
    this.xm = -4.4;
    this.trail = [this.xm, 1.0];
    this.xf = -2;
  }

  resize(w: number, h: number) {
    this.w = w;
    this.h = h;
    const availW = Math.max(100, w - 140), availH = Math.max(100, h - 150);
    this.scale = Math.min(availW / 20.5, availH / 10.6);
    this.ox = w / 2 + 12;
    this.oy = h / 2 + 4;
  }
  private X(x: number) {
    return this.ox + x * this.scale;
  }
  private Y(y: number) {
    return this.oy - y * this.scale;
  }

  get gamma() {
    return gammaOf(this.beta);
  }
  get ticksS() {
    return Math.floor(this.phaseS);
  }
  get ticksM() {
    return Math.floor(this.phaseM);
  }
  /** photon height for a phase (cycles) */
  private py(ph: number) {
    const f = ph - Math.floor(ph);
    return 1.0 + HC * (f < 0.5 ? 2 * f : 2 - 2 * f);
  }

  update(dt: number) {
    const b = this.beta;
    const g = gammaOf(b);
    const P0 = (2 * HC) / C_VIS;
    // integrate in small steps so the trail vertices are exact even for large dt
    const n = Math.max(1, Math.ceil(dt / (1 / 120)));
    const h = dt / n;
    for (let k = 0; k < n; k++) {
      this.t += h;
      this.tauM += h / g;
      this.phaseS += h / P0;
      const prev = this.phaseM;
      this.phaseM += h / (g * P0);
      const xPrev = this.xm;
      this.xm += b * C_VIS * h;
      // bounce vertices at half-integer phases
      const kPrev = Math.floor(prev * 2), kNow = Math.floor(this.phaseM * 2);
      if (kNow > kPrev) {
        const f = (kNow / 2 - prev) / (this.phaseM - prev);
        this.trail.push(xPrev + f * (this.xm - xPrev), this.py(kNow / 2));
        if (this.trail.length > 400) this.trail.splice(0, 2);
      }
      // wrap the moving clock around its lane
      if (this.xm > 9.6) {
        this.xm = -4.6;
        this.trail = [this.xm, this.py(this.phaseM)];
      } else if (this.xm < -4.6) {
        this.xm = 9.6;
        this.trail = [this.xm, this.py(this.phaseM)];
      }
      // train
      const L = L0 / g;
      this.xf += b * C_VIS * h;
      if (b >= 0 && this.xf - L > 10.8) this.xf = -10.8;
      if (b < 0 && this.xf < -10.8) this.xf = 10.8 + L;
    }
  }

  render(ctx: CanvasRenderingContext2D, dpr: number, accent: string) {
    const W = this.w, H = this.h;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = '#05070b';
    ctx.fillRect(0, 0, W, H);
    const vg = ctx.createRadialGradient(W * 0.5, H * 0.4, 0, W * 0.5, H * 0.4, Math.max(W, H) * 0.7);
    vg.addColorStop(0, 'rgba(30,26,12,0.3)');
    vg.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = vg;
    ctx.fillRect(0, 0, W, H);
    const b = this.beta, g = gammaOf(b);
    const s = this.scale;

    // section titles
    ctx.font = `600 10px ${SANS}`;
    ctx.fillStyle = 'rgba(250,204,21,0.6)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('L I G H T   C L O C K S  —  T I M E   D I L A T I O N', this.X(-9.8), this.Y(4.95));
    ctx.fillText('A   P A S S I N G   T R A I N  —  L E N G T H   C O N T R A C T I O N   &   D O P P L E R', this.X(-9.8), this.Y(-0.45));
    ctx.strokeStyle = 'rgba(250,204,21,0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(this.X(-9.8), this.Y(0.15));
    ctx.lineTo(this.X(10), this.Y(0.15));
    ctx.stroke();

    // ── stationary clock
    const xs = -7.6;
    this.drawClock(ctx, xs, this.py(this.phaseS), this.t, this.ticksS, 'at rest', '#7dd3fc', null);
    // ── moving clock and its zig-zag
    if (this.trail.length >= 2) {
      ctx.globalCompositeOperation = 'lighter';
      ctx.beginPath();
      ctx.moveTo(this.X(this.trail[0]), this.Y(this.trail[1]));
      for (let i = 2; i < this.trail.length; i += 2) ctx.lineTo(this.X(this.trail[i]), this.Y(this.trail[i + 1]));
      ctx.lineTo(this.X(this.xm), this.Y(this.py(this.phaseM)));
      ctx.strokeStyle = 'rgba(250,204,21,0.14)';
      ctx.lineWidth = 7;
      ctx.stroke();
      ctx.strokeStyle = 'rgba(253,230,138,0.75)';
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.globalCompositeOperation = 'source-over';
    }
    // geometry of the last completed half-bounce
    const tn = this.trail.length;
    if (tn >= 4 && Math.abs(b) > 0.05) {
      const xa = this.trail[tn - 4], ya = this.trail[tn - 3], xb = this.trail[tn - 2], yb = this.trail[tn - 1];
      const Xa = this.X(xa), Ya = this.Y(ya), Xb = this.X(xb), Yb = this.Y(yb);
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = 'rgba(200,210,235,0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Xa, Ya);
      ctx.lineTo(Xb, Ya);
      ctx.lineTo(Xb, Yb);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = `10.5px ${MONO}`;
      ctx.fillStyle = 'rgba(220,228,245,0.8)';
      ctx.textAlign = 'center';
      ctx.textBaseline = ya < yb ? 'top' : 'bottom';
      ctx.fillText('v·Δt', (Xa + Xb) / 2, Ya + (ya < yb ? 4 : -4));
      ctx.textAlign = Xb > Xa ? 'left' : 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText('L = c·Δτ/2', Xb + (Xb > Xa ? 6 : -6), (Ya + Yb) / 2);
      ctx.fillStyle = 'rgba(253,230,138,0.95)';
      ctx.textAlign = Xb > Xa ? 'right' : 'left';
      ctx.fillText('c·Δt', (Xa + Xb) / 2 + (Xb > Xa ? -8 : 8), (Ya + Yb) / 2 - 8);
    }
    this.drawClock(ctx, this.xm, this.py(this.phaseM), this.tauM, this.ticksM, `moving  v = ${b.toFixed(3)}c`, accent, b);
    // explanation
    ctx.font = `11px ${SANS}`;
    ctx.fillStyle = 'rgba(220,228,245,0.75)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    const tx = this.X(-9.8), ty = this.Y(0.45);
    ctx.fillText(`(cΔt)² = (vΔt)² + (cΔτ)²   ⇒   Δt = γ Δτ,   γ = ${g.toFixed(4)}`, tx, ty);
    ctx.font = `10.5px ${MONO}`;
    ctx.fillStyle = 'rgba(250,204,21,0.85)';
    ctx.textAlign = 'right';
    ctx.fillText(`lab t = ${this.t.toFixed(2)} s   moving τ = ${this.tauM.toFixed(2)} s   ratio t/τ = ${(this.t / Math.max(1e-9, this.tauM)).toFixed(4)}`, this.X(10), ty);

    // ── trains
    const yTrack1 = -1.55, yTrack2 = -2.95, yEye = -4.55;
    const d = yTrack2 - yEye; // perpendicular distance of the moving train from the eye
    // ruler
    ctx.strokeStyle = 'rgba(160,175,205,0.35)';
    ctx.fillStyle = 'rgba(160,175,205,0.5)';
    ctx.font = `9px ${MONO}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = -10; x <= 10; x++) {
      const big = x % 5 === 0;
      ctx.moveTo(this.X(x), this.Y(yTrack2 - 0.32));
      ctx.lineTo(this.X(x), this.Y(yTrack2 - 0.32) + (big ? 8 : 4));
      if (big) ctx.fillText(String(x), this.X(x), this.Y(yTrack2 - 0.32) + 10);
    }
    ctx.moveTo(this.X(-10), this.Y(yTrack2 - 0.32));
    ctx.lineTo(this.X(10), this.Y(yTrack2 - 0.32));
    ctx.stroke();
    for (const y of [yTrack1, yTrack2]) {
      ctx.strokeStyle = 'rgba(120,130,160,0.35)';
      ctx.beginPath();
      ctx.moveTo(this.X(-10.5), this.Y(y - 0.28));
      ctx.lineTo(this.X(10.5), this.Y(y - 0.28));
      ctx.stroke();
    }
    // parked train (proper length L0), centred
    const rest = wavelengthColor(LAMBDA0);
    this.drawTrainBody(ctx, -L0 / 2, L0 / 2, yTrack1, (_u) => rest, 1, false);
    ctx.font = `10.5px ${MONO}`;
    ctx.fillStyle = 'rgba(220,228,245,0.8)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(`at rest: L₀ = ${L0.toFixed(2)}  ·  λ₀ = ${LAMBDA0} nm`, this.X(L0 / 2) + 10, this.Y(yTrack1 + 0.25));
    // moving train (contracted)
    const L = L0 / g;
    const xr = this.xf - L;
    const col = (x: number) => {
      const u = retardedX(x, d, b);
      const D = dopplerAtRetarded(u, d, b);
      return wavelengthColor(LAMBDA0 / D);
    };
    this.drawTrainBody(ctx, xr, this.xf, yTrack2, col, b >= 0 ? 1 : -1, true);
    // apparent image (light-travel delay): where the eye sees the ends right now
    const ur = retardedX(xr, d, b), uf = retardedX(this.xf, d, b);
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(230,236,250,0.4)';
    ctx.lineWidth = 1;
    const yA = yTrack2 + 0.72;
    ctx.strokeRect(this.X(Math.min(ur, uf)), this.Y(yA + 0.28), Math.abs(uf - ur) * s, 0.28 * s);
    ctx.setLineDash([]);
    ctx.font = `9.5px ${MONO}`;
    ctx.fillStyle = 'rgba(230,236,250,0.55)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    const midA = (ur + uf) / 2;
    if (midA > -10 && midA < 10) ctx.fillText(`as seen by the eye (light delay): ${Math.abs(uf - ur).toFixed(2)}`, this.X(midA), this.Y(yA + 0.32));
    ctx.textBaseline = 'top';
    const midT = (xr + this.xf) / 2;
    if (midT > -10 && midT < 10) {
      ctx.fillStyle = 'rgba(250,204,21,0.95)';
      ctx.font = `10.5px ${MONO}`;
      ctx.fillText(`L = L₀/γ = ${L.toFixed(3)}`, this.X(midT), this.Y(yTrack2 - 0.75));
    }
    // the eye and the light rays reaching it
    const Xe = this.X(0), Ye = this.Y(yEye);
    ctx.globalCompositeOperation = 'lighter';
    for (const [u, x] of [[ur, xr], [uf, this.xf]]) {
      const c = col(x);
      const cs = `rgba(${toSRGB8(c.rgb[0])},${toSRGB8(c.rgb[1])},${toSRGB8(c.rgb[2])},0.35)`;
      ctx.strokeStyle = cs;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(this.X(u), this.Y(yTrack2));
      ctx.lineTo(Xe, Ye);
      ctx.stroke();
    }
    ctx.globalCompositeOperation = 'source-over';
    ctx.strokeStyle = 'rgba(230,236,250,0.85)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(Xe - 11, Ye);
    ctx.quadraticCurveTo(Xe, Ye - 8, Xe + 11, Ye);
    ctx.quadraticCurveTo(Xe, Ye + 8, Xe - 11, Ye);
    ctx.stroke();
    ctx.fillStyle = 'rgba(230,236,250,0.9)';
    ctx.beginPath();
    ctx.arc(Xe, Ye, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = `10px ${SANS}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('observer', Xe + 16, Ye);
    // Doppler legend
    const Dh = Math.sqrt((1 + Math.abs(b)) / (1 - Math.abs(b)));
    ctx.font = `10.5px ${MONO}`;
    ctx.textAlign = 'right';
    ctx.fillStyle = 'rgba(220,228,245,0.75)';
    ctx.fillText(`approaching: D = ${Dh.toFixed(3)} → λ = ${(LAMBDA0 / Dh).toFixed(0)} nm    receding: D = ${(1 / Dh).toFixed(3)} → λ = ${(LAMBDA0 * Dh).toFixed(0)} nm`, this.X(10), Ye);
  }

  private drawTrainBody(ctx: CanvasRenderingContext2D, x0: number, x1: number, y: number, col: (x: number) => { rgb: [number, number, number]; lum: number }, dir: number, moving: boolean) {
    const s = this.scale;
    const hgt = 0.62;
    const N = Math.max(8, Math.round((x1 - x0) * 10));
    // body in coloured slices
    for (let i = 0; i < N; i++) {
      const xa = x0 + ((x1 - x0) * i) / N, xb = x0 + ((x1 - x0) * (i + 1)) / N;
      const c = col((xa + xb) / 2);
      const k = Math.max(0.16, Math.min(1, c.lum * 1.15));
      ctx.fillStyle = `rgb(${toSRGB8(c.rgb[0] * k)},${toSRGB8(c.rgb[1] * k)},${toSRGB8(c.rgb[2] * k)})`;
      ctx.fillRect(this.X(xa), this.Y(y + hgt), (xb - xa) * s + 0.6, hgt * s);
    }
    // glow
    if (moving) {
      ctx.globalCompositeOperation = 'lighter';
      for (let i = 0; i < N; i += 2) {
        const xm = x0 + ((x1 - x0) * (i + 0.5)) / N;
        const c = col(xm);
        const k = Math.max(0, Math.min(1, c.lum)) * 0.22;
        if (k < 0.01) continue;
        const gx = this.X(xm), gy = this.Y(y + hgt / 2);
        const gr = ctx.createRadialGradient(gx, gy, 0, gx, gy, hgt * s * 1.6);
        gr.addColorStop(0, `rgba(${toSRGB8(c.rgb[0])},${toSRGB8(c.rgb[1])},${toSRGB8(c.rgb[2])},${k})`);
        gr.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = gr;
        ctx.fillRect(gx - hgt * s * 1.6, gy - hgt * s * 1.6, hgt * s * 3.2, hgt * s * 3.2);
      }
      ctx.globalCompositeOperation = 'source-over';
    }
    // windows, outline, wheels
    ctx.fillStyle = 'rgba(5,7,11,0.55)';
    const nw = Math.max(2, Math.floor((x1 - x0) / 0.55));
    for (let i = 0; i < nw; i++) {
      const xa = x0 + ((x1 - x0) * (i + 0.25)) / nw;
      ctx.fillRect(this.X(xa), this.Y(y + hgt * 0.82), ((x1 - x0) / nw) * 0.5 * s, hgt * 0.32 * s);
    }
    ctx.strokeStyle = 'rgba(235,240,255,0.55)';
    ctx.lineWidth = 1;
    ctx.strokeRect(this.X(x0), this.Y(y + hgt), (x1 - x0) * s, hgt * s);
    // nose
    const xn = dir > 0 ? x1 : x0;
    ctx.beginPath();
    ctx.moveTo(this.X(xn), this.Y(y + hgt));
    ctx.lineTo(this.X(xn) + dir * 0.0 * s, this.Y(y));
    ctx.stroke();
    ctx.fillStyle = 'rgba(200,210,230,0.6)';
    const nwh = Math.max(2, Math.floor((x1 - x0) / 1.1));
    for (let i = 0; i <= nwh; i++) {
      const xw = x0 + 0.25 + ((x1 - x0 - 0.5) * i) / nwh;
      ctx.beginPath();
      ctx.arc(this.X(xw), this.Y(y - 0.08), Math.max(1.5, 0.11 * s), 0, Math.PI * 2);
      ctx.fill();
    }
  }

  private drawClock(ctx: CanvasRenderingContext2D, x: number, py: number, tau: number, ticks: number, label: string, col: string, beta: number | null) {
    const s = this.scale;
    const y0 = 1.0, y1 = 1.0 + HC;
    const hw = 0.55;
    // frame
    ctx.strokeStyle = 'rgba(160,175,205,0.25)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(this.X(x - hw), this.Y(y0));
    ctx.lineTo(this.X(x - hw), this.Y(y1));
    ctx.moveTo(this.X(x + hw), this.Y(y0));
    ctx.lineTo(this.X(x + hw), this.Y(y1));
    ctx.stroke();
    // mirrors
    for (const yy of [y0, y1]) {
      const g = ctx.createLinearGradient(0, this.Y(yy) - 3, 0, this.Y(yy) + 3);
      g.addColorStop(0, 'rgba(220,230,255,0.95)');
      g.addColorStop(1, 'rgba(120,140,180,0.6)');
      ctx.fillStyle = g;
      ctx.fillRect(this.X(x - hw - 0.1), this.Y(yy) - (yy === y0 ? 0 : 4), (2 * hw + 0.2) * s, 4);
    }
    // photon
    const X = this.X(x), Y = this.Y(py);
    ctx.globalCompositeOperation = 'lighter';
    const gr = ctx.createRadialGradient(X, Y, 0, X, Y, 16);
    gr.addColorStop(0, 'rgba(255,245,200,0.95)');
    gr.addColorStop(0.3, 'rgba(250,204,21,0.45)');
    gr.addColorStop(1, 'rgba(250,204,21,0)');
    ctx.fillStyle = gr;
    ctx.beginPath();
    ctx.arc(X, Y, 16, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = '#fffbe8';
    ctx.beginPath();
    ctx.arc(X, Y, 2.6, 0, Math.PI * 2);
    ctx.fill();
    // dial above
    const dr = Math.min(0.62 * s, 30);
    const DX = X, DY = this.Y(y1 + 0.35) - dr - 4;
    ctx.strokeStyle = col;
    ctx.globalAlpha = 0.9;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(DX, DY, dr, 0, Math.PI * 2);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = 'rgba(10,12,18,0.8)';
    ctx.beginPath();
    ctx.arc(DX, DY, dr - 1, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'rgba(200,210,235,0.5)';
    ctx.lineWidth = 1;
    for (let k = 0; k < 12; k++) {
      const a = (k / 12) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(DX + Math.sin(a) * dr * 0.78, DY - Math.cos(a) * dr * 0.78);
      ctx.lineTo(DX + Math.sin(a) * dr * 0.92, DY - Math.cos(a) * dr * 0.92);
      ctx.stroke();
    }
    // hand: one turn per 6 s of the clock's own proper time
    const a = (tau / 6) * Math.PI * 2;
    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(DX, DY);
    ctx.lineTo(DX + Math.sin(a) * dr * 0.8, DY - Math.cos(a) * dr * 0.8);
    ctx.stroke();
    ctx.font = `10px ${MONO}`;
    ctx.fillStyle = 'rgba(230,236,250,0.9)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(tau.toFixed(1), DX, DY + dr * 0.45);
    // labels
    ctx.font = `600 10.5px ${SANS}`;
    ctx.fillStyle = col;
    ctx.textBaseline = 'top';
    ctx.fillText(label, X, this.Y(y0) + 7);
    ctx.font = `10px ${MONO}`;
    ctx.fillStyle = 'rgba(220,228,245,0.75)';
    ctx.fillText(`${ticks} ticks${beta !== null ? `  ·  τ = t/γ` : ''}`, X, this.Y(y0) + 21);
  }
}
