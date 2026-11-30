/**
 * GRAVITATION — Canvas 2D renderer: parallax starfield, spacetime-curvature grid, potential
 * heatmap with equipotential contours, fading trails, glowing stars, shaded planets, black holes
 * and all the interactive overlays. Everything is drawn in CSS pixels (ctx scaled by dpr).
 */
import type { Camera2D } from '../../core/camera';
import { FLAG, KIND, type Sim } from './engine';

export interface ViewXf {
  rot: boolean;
  ox: number;
  oy: number;
  c: number;
  s: number;
}

export interface TrailDraw {
  xs: Float64Array;
  ys: Float64Array;
  head: number;
  len: number;
  cap: number;
  color: number;
  width: number;
}

export interface Flash {
  x: number;
  y: number;
  age: number;
  m: number;
  merged: boolean;
}

export interface OscDraw {
  fx: number;
  fy: number;
  a: number;
  e: number;
  /** periapsis direction in view coordinates */
  w: number;
  bound: boolean;
  q: number;
  Q: number;
  p: number;
}

export interface GhostDraw {
  pts: Float64Array;
  count: number;
  hit: boolean;
  hitName: string | null;
  color: number;
}

export interface SlingDraw {
  sx0: number;
  sy0: number;
  sx1: number;
  sy1: number;
  lines: string[];
  color: number;
  radius: number;
  kind: number;
}

export interface WedgeDraw {
  pts: Float64Array;
  n: number;
  label: string;
  odd: boolean;
  current: boolean;
}

export interface LagrangeDraw {
  pts: { x: number; y: number; name: string }[];
  phi: number[];
  omega: number;
}

export interface Scene {
  sim: Sim;
  cam: Camera2D;
  xf: ViewXf;
  /** screen coordinates of every body (css px) */
  sx: Float32Array;
  sy: Float32Array;
  /** view-frame velocities (for vectors) */
  vvx: Float32Array;
  vvy: Float32Array;
  time: number;
  glow: boolean;
  grid: boolean;
  heatmap: boolean;
  labels: boolean;
  vectors: boolean;
  showCom: boolean;
  trails: TrailDraw[];
  selected: number;
  hover: number;
  follow: number;
  osc: OscDraw | null;
  ghost: GhostDraw | null;
  sling: SlingDraw | null;
  debris: { cx: number; cy: number; r1: number; r2: number } | null;
  erase: { x: number; y: number; r: number } | null;
  grab: number;
  wedges: WedgeDraw[] | null;
  wedgeFocus: [number, number] | null;
  spokes: { fx: number; fy: number; pts: number[] } | null;
  lagrange: LagrangeDraw | null;
  flashes: Flash[];
  com: [number, number];
  card: { title: string; color: number; rows: [string, string][]; foot?: string[] } | null;
  extraLabels: { i: number; text: string }[];
  /** world size (AU) of the heaviest body's curvature well */
  gridScale: number;
  gridMref: number;
  vecScale: number;
  accent: string;
  mouse: [number, number] | null;
}

const TAU = Math.PI * 2;
const FONT = '500 11px Inter, system-ui, sans-serif';
const MONO = '10px "JetBrains Mono", ui-monospace, monospace';

const rgbOf = (c: number) => [(c >> 16) & 255, (c >> 8) & 255, c & 255] as const;
const rgba = (c: number, a: number) => `rgba(${(c >> 16) & 255},${(c >> 8) & 255},${c & 255},${a})`;
const mixWhite = (c: number, t: number) => {
  const [r, g, b] = rgbOf(c);
  return ((r + (255 - r) * t) << 16) | ((g + (255 - g) * t) << 8) | (b + (255 - b) * t);
};
const shade = (c: number, k: number) => {
  const [r, g, b] = rgbOf(c);
  return (Math.min(255, Math.round(r * k)) << 16) | (Math.min(255, Math.round(g * k)) << 8) | Math.min(255, Math.round(b * k));
};

export function planetRadiusPx(m: number, rPhys: number, zoom: number, kind: number): number {
  if (kind === KIND.dust) return Math.max(rPhys * zoom * 0.55, Math.max(0.9, 0.9 + 0.75 * Math.log10(Math.max(m, 1e-9) / 1e-8)));
  return Math.max(rPhys * zoom, 1.7 + 1.45 * Math.log10(Math.max(m, 1e-9) / 1e-7));
}
export function starRadiusPx(m: number, rPhys: number, zoom: number): number {
  return Math.max(rPhys * zoom, 3 + 2.4 * Math.log10(1 + 4 * m));
}
export function bhRadiusPx(m: number, rCap: number, zoom: number): number {
  return Math.max(rCap * zoom * 0.5, 4.5 + 2 * Math.log10(Math.max(m, 1)));
}

/** marching squares: append contour segments of field f (W×H) at level L to path, scaled to screen */
function contour(path: Path2D, f: Float32Array, W: number, H: number, L: number, cw: number, ch: number) {
  for (let j = 0; j < H - 1; j++) {
    for (let i = 0; i < W - 1; i++) {
      const k = j * W + i;
      const a = f[k], b = f[k + 1], c = f[k + 1 + W], d = f[k + W];
      let idx = 0;
      if (a > L) idx |= 1;
      if (b > L) idx |= 2;
      if (c > L) idx |= 4;
      if (d > L) idx |= 8;
      if (idx === 0 || idx === 15) continue;
      const x0 = (i + 0.5) * cw, y0 = (j + 0.5) * ch;
      const tA = (L - a) / (b - a), tB = (L - b) / (c - b), tC = (L - d) / (c - d), tD = (L - a) / (d - a);
      const eT = () => [x0 + tA * cw, y0] as const;
      const eR = () => [x0 + cw, y0 + tB * ch] as const;
      const eB = () => [x0 + tC * cw, y0 + ch] as const;
      const eL = () => [x0, y0 + tD * ch] as const;
      const seg = (p: readonly [number, number], q: readonly [number, number]) => {
        path.moveTo(p[0], p[1]);
        path.lineTo(q[0], q[1]);
      };
      switch (idx) {
        case 1: case 14: seg(eL(), eT()); break;
        case 2: case 13: seg(eT(), eR()); break;
        case 3: case 12: seg(eL(), eR()); break;
        case 4: case 11: seg(eR(), eB()); break;
        case 6: case 9: seg(eT(), eB()); break;
        case 7: case 8: seg(eL(), eB()); break;
        case 5: seg(eL(), eT()); seg(eR(), eB()); break;
        case 10: seg(eT(), eR()); seg(eL(), eB()); break;
      }
    }
  }
}

export class Renderer {
  readonly canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private w = 1;
  private h = 1;
  private dpr = 1;
  private stars: HTMLCanvasElement[] = [];
  private starSize: number[] = [];
  private sprites = new Map<number, HTMLCanvasElement>();
  private spikes = new Map<number, HTMLCanvasElement>();
  private bloom: HTMLCanvasElement;
  private bctx: CanvasRenderingContext2D;
  private heat: HTMLCanvasElement;
  private hctx: CanvasRenderingContext2D;
  private heatImg: ImageData | null = null;
  private heatF = new Float32Array(0);
  private heatW = 0;
  private heatH = 0;
  private heatLo = NaN;
  private heatHi = NaN;
  private heatFrame = 0;
  private heatContours: Path2D | null = null;
  private heatCritical: Path2D | null = null;
  private panX = 0;
  private panY = 0;
  private lastCx = NaN;
  private lastCy = NaN;
  private heatLut: Uint8Array;
  private rotLut: Uint8Array;
  private hx = new Float64Array(32);
  private hy = new Float64Array(32);
  private hm = new Float64Array(32);
  private hs = new Float64Array(32);

  constructor() {
    this.canvas = document.createElement('canvas');
    this.ctx = this.canvas.getContext('2d', { alpha: false })!;
    this.bloom = document.createElement('canvas');
    this.bctx = this.bloom.getContext('2d')!;
    this.heat = document.createElement('canvas');
    this.hctx = this.heat.getContext('2d')!;
    this.heatLut = this.makeLut([
      [0, 3, 4, 12, 0], [0.25, 22, 14, 58, 0.55], [0.5, 74, 30, 120, 0.7], [0.7, 150, 56, 140, 0.78],
      [0.85, 226, 110, 96, 0.84], [1, 255, 214, 150, 0.9],
    ]);
    this.rotLut = this.makeLut([
      [0, 2, 4, 14, 0.15], [0.3, 12, 30, 70, 0.55], [0.55, 40, 70, 140, 0.7], [0.75, 120, 90, 190, 0.8],
      [0.9, 240, 160, 110, 0.88], [1, 255, 236, 180, 0.95],
    ]);
  }

  private makeLut(stops: [number, number, number, number, number][]): Uint8Array {
    const lut = new Uint8Array(256 * 4);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let j = 0;
      while (j < stops.length - 2 && t > stops[j + 1][0]) j++;
      const a = stops[j], b = stops[j + 1];
      const u = Math.max(0, Math.min(1, (t - a[0]) / (b[0] - a[0])));
      for (let c = 0; c < 4; c++) lut[i * 4 + c] = (a[c + 1] + (b[c + 1] - a[c + 1]) * u) * (c === 3 ? 255 : 1);
    }
    return lut;
  }

  resize(w: number, h: number, dpr: number) {
    this.w = Math.max(1, w);
    this.h = Math.max(1, h);
    this.dpr = dpr;
    this.canvas.width = Math.max(1, Math.round(w * dpr));
    this.canvas.height = Math.max(1, Math.round(h * dpr));
    this.bloom.width = Math.max(1, Math.ceil(w / 3));
    this.bloom.height = Math.max(1, Math.ceil(h / 3));
    this.buildStars();
    this.heatW = 0;
  }

  // ─────────────────────────────────────── starfield
  private buildStars() {
    const dpr = this.dpr;
    let seed = 12345;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const layers: [number, number, number, number, number][] = [
      // size(css px), count, rmin, rmax, alpha
      [900, 26, 0, 0, 0],
      [512, 340, 0.35, 0.8, 0.55],
      [700, 150, 0.55, 1.15, 0.75],
      [900, 60, 0.8, 1.6, 0.95],
    ];
    this.stars = [];
    this.starSize = [];
    layers.forEach(([size, count, r0, r1, amax], li) => {
      const c = document.createElement('canvas');
      c.width = Math.round(size * dpr);
      c.height = Math.round(size * dpr);
      const g = c.getContext('2d')!;
      g.scale(dpr, dpr);
      if (li === 0) {
        // faint nebular haze
        for (let k = 0; k < count; k++) {
          const x = rnd() * size, y = rnd() * size, r = 60 + rnd() * 180;
          const hue = [[90, 60, 160], [40, 70, 150], [120, 50, 120], [30, 90, 120]][k % 4];
          for (const ox of [-size, 0, size]) for (const oy of [-size, 0, size]) {
            const gr = g.createRadialGradient(x + ox, y + oy, 0, x + ox, y + oy, r);
            gr.addColorStop(0, `rgba(${hue[0]},${hue[1]},${hue[2]},${0.035 + rnd() * 0.02})`);
            gr.addColorStop(1, 'rgba(0,0,0,0)');
            g.fillStyle = gr;
            g.fillRect(x + ox - r, y + oy - r, 2 * r, 2 * r);
          }
        }
      } else {
        for (let k = 0; k < count; k++) {
          const x = rnd() * size, y = rnd() * size;
          const r = r0 + (r1 - r0) * Math.pow(rnd(), 2);
          const tint = rnd();
          const col = tint < 0.15 ? [255, 214, 170] : tint < 0.3 ? [170, 200, 255] : [235, 238, 255];
          const a = amax * (0.25 + 0.75 * rnd());
          g.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${a})`;
          g.beginPath();
          g.arc(x, y, r, 0, TAU);
          g.fill();
          if (li === 3 && rnd() < 0.5) {
            const gr = g.createRadialGradient(x, y, 0, x, y, r * 5);
            gr.addColorStop(0, `rgba(${col[0]},${col[1]},${col[2]},${a * 0.25})`);
            gr.addColorStop(1, 'rgba(0,0,0,0)');
            g.fillStyle = gr;
            g.fillRect(x - r * 5, y - r * 5, r * 10, r * 10);
          }
        }
      }
      this.stars.push(c);
      this.starSize.push(size);
    });
  }

  private drawStarfield(cam: Camera2D) {
    const ctx = this.ctx;
    if (Number.isFinite(this.lastCx)) {
      let dx = (cam.cx - this.lastCx) * cam.zoom, dy = (cam.cy - this.lastCy) * cam.zoom;
      if (!Number.isFinite(dx) || Math.abs(dx) > 300) dx = 0;
      if (!Number.isFinite(dy) || Math.abs(dy) > 300) dy = 0;
      this.panX += dx;
      this.panY -= dy;
    }
    this.lastCx = cam.cx;
    this.lastCy = cam.cy;
    const fac = [0.006, 0.018, 0.04, 0.085];
    for (let li = 0; li < this.stars.length; li++) {
      const S = this.starSize[li];
      const img = this.stars[li];
      let ox = -(this.panX * fac[li]) % S, oy = -(this.panY * fac[li]) % S;
      if (ox > 0) ox -= S;
      if (oy > 0) oy -= S;
      for (let x = ox; x < this.w; x += S) for (let y = oy; y < this.h; y += S) ctx.drawImage(img, x, y, S, S);
    }
  }

  // ─────────────────────────────────────── sprites
  private sprite(col: number): HTMLCanvasElement {
    let s = this.sprites.get(col);
    if (s) return s;
    const S = 128;
    s = document.createElement('canvas');
    s.width = s.height = S;
    const g = s.getContext('2d')!;
    const gr = g.createRadialGradient(S / 2, S / 2, 0, S / 2, S / 2, S / 2);
    const hot = mixWhite(col, 0.55);
    gr.addColorStop(0, 'rgba(255,255,255,1)');
    gr.addColorStop(0.045, rgba(hot, 0.95));
    gr.addColorStop(0.11, rgba(col, 0.5));
    gr.addColorStop(0.25, rgba(col, 0.17));
    gr.addColorStop(0.5, rgba(col, 0.05));
    gr.addColorStop(0.75, rgba(col, 0.015));
    gr.addColorStop(1, rgba(col, 0));
    g.fillStyle = gr;
    g.fillRect(0, 0, S, S);
    this.sprites.set(col, s);
    return s;
  }

  private spike(col: number): HTMLCanvasElement {
    let s = this.spikes.get(col);
    if (s) return s;
    s = document.createElement('canvas');
    s.width = 256;
    s.height = 8;
    const g = s.getContext('2d')!;
    const gr = g.createLinearGradient(0, 0, 256, 0);
    gr.addColorStop(0, rgba(col, 0));
    gr.addColorStop(0.42, rgba(mixWhite(col, 0.5), 0.35));
    gr.addColorStop(0.5, 'rgba(255,255,255,0.9)');
    gr.addColorStop(0.58, rgba(mixWhite(col, 0.5), 0.35));
    gr.addColorStop(1, rgba(col, 0));
    g.fillStyle = gr;
    const vg = g.createLinearGradient(0, 0, 0, 8);
    g.fillRect(0, 3, 256, 2);
    vg.addColorStop(0, 'rgba(0,0,0,0)');
    this.spikes.set(col, s);
    return s;
  }

  // ─────────────────────────────────────── main
  draw(S: Scene) {
    const ctx = this.ctx;
    const { w, h, dpr } = this;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    ctx.fillStyle = '#04060a';
    ctx.fillRect(0, 0, w, h);
    this.drawStarfield(S.cam);
    // vignette-ish deep space gradient
    const vg = ctx.createRadialGradient(w / 2, h / 2, Math.min(w, h) * 0.2, w / 2, h / 2, Math.max(w, h) * 0.75);
    vg.addColorStop(0, 'rgba(10,8,24,0)');
    vg.addColorStop(1, 'rgba(0,0,0,0.45)');
    ctx.fillStyle = vg;
    ctx.fillRect(0, 0, w, h);

    if (S.heatmap) this.drawHeat(S);
    if (S.grid) this.drawGrid(S);
    if (S.lagrange) this.drawLagrange(S);
    if (S.wedges) this.drawWedges(S);
    if (S.spokes) this.drawSpokes(S);
    this.drawTrails(S);
    if (S.osc) this.drawOsc(S);
    if (S.ghost) this.drawGhost(S);
    this.drawParticles(S);
    this.drawBodies(S);
    this.drawFlashes(S);
    if (S.vectors) this.drawVectors(S);
    if (S.showCom) this.drawCom(S);
    this.drawMarkers(S);
    if (S.labels) this.drawLabels(S);
    if (S.debris) this.drawDebris(S);
    if (S.sling) this.drawSling(S);
    if (S.erase) {
      ctx.strokeStyle = 'rgba(255,110,110,0.75)';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(S.erase.x, S.erase.y, S.erase.r, 0, TAU);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    this.drawScaleBar(S);
    if (S.card) this.drawCard(S);
  }

  private toS(S: Scene, vx: number, vy: number): [number, number] {
    const c = S.cam;
    return [(vx - c.cx) * c.zoom + this.w / 2, (c.cy - vy) * c.zoom + this.h / 2];
  }

  // ─────────────────────────────────────── heavy-body list (view coords)
  private heavy(S: Scene, K: number): number {
    const sim = S.sim, ns = sim.ns, m = sim.m;
    const idx: number[] = [];
    for (let i = 0; i < ns; i++) {
      if (idx.length < K) {
        idx.push(i);
        idx.sort((a, b) => m[b] - m[a]);
      } else if (m[i] > m[idx[K - 1]]) {
        idx[K - 1] = i;
        idx.sort((a, b) => m[b] - m[a]);
      }
    }
    const xf = S.xf;
    for (let k = 0; k < idx.length; k++) {
      const i = idx[k];
      const dx = sim.x[i] - xf.ox, dy = sim.y[i] - xf.oy;
      this.hx[k] = xf.c * dx + xf.s * dy;
      this.hy[k] = -xf.s * dx + xf.c * dy;
      this.hm[k] = m[i];
    }
    return idx.length;
  }

  // ─────────────────────────────────────── potential heatmap + contours
  private drawHeat(S: Scene) {
    const ctx = this.ctx;
    const cell = 5;
    const W = Math.max(2, Math.ceil(this.w / cell)), H = Math.max(2, Math.ceil(this.h / cell));
    if (W !== this.heatW || H !== this.heatH) {
      this.heatW = W;
      this.heatH = H;
      this.heat.width = W;
      this.heat.height = H;
      this.heatImg = this.hctx.createImageData(W, H);
      this.heatF = new Float32Array(W * H);
      this.heatFrame = 0;
    }
    const recompute = this.heatFrame++ % 2 === 0 || !this.heatContours;
    if (recompute) {
      const sim = S.sim;
      const K = this.heavy(S, 24);
      const cam = S.cam;
      const z = cam.zoom;
      const G = sim.G;
      const ev = Math.max(sim.eps, 2.5 / z);
      const e2 = ev * ev;
      const f = this.heatF;
      const rot = !!S.lagrange;
      const Om2 = rot ? S.lagrange!.omega * S.lagrange!.omega : 0;
      const x0 = cam.cx - this.w / 2 / z, y0 = cam.cy + this.h / 2 / z;
      const cw = this.w / W, ch = this.h / H;
      let lo = Infinity, hi = -Infinity;
      for (let j = 0; j < H; j++) {
        const vy = y0 - ((j + 0.5) * ch) / z;
        for (let i = 0; i < W; i++) {
          const vx = x0 + ((i + 0.5) * cw) / z;
          let phi = 0;
          for (let k = 0; k < K; k++) {
            const dx = vx - this.hx[k], dy = vy - this.hy[k];
            phi -= this.hm[k] / Math.sqrt(dx * dx + dy * dy + e2);
          }
          phi *= G;
          let v: number;
          if (rot) v = phi - 0.5 * Om2 * (vx * vx + vy * vy);
          else v = Math.log10(Math.max(1e-30, -phi));
          f[j * W + i] = v;
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
      const img = this.heatImg!;
      const d = img.data;
      const cont = new Path2D();
      const crit = new Path2D();
      if (!rot) {
        if (!Number.isFinite(this.heatLo)) { this.heatLo = lo; this.heatHi = hi; }
        this.heatLo += (lo - this.heatLo) * 0.25;
        this.heatHi += (hi - this.heatHi) * 0.25;
        const L0 = this.heatLo, L1 = Math.max(this.heatHi, L0 + 1e-6);
        const lut = this.heatLut;
        for (let k = 0; k < W * H; k++) {
          const t = Math.max(0, Math.min(1, (f[k] - L0) / (L1 - L0)));
          const li = Math.round(Math.pow(t, 1.15) * 255) * 4;
          d[k * 4] = lut[li]; d[k * 4 + 1] = lut[li + 1]; d[k * 4 + 2] = lut[li + 2]; d[k * 4 + 3] = lut[li + 3];
        }
        // equipotentials every nice step in log10(−Φ)
        const span = L1 - L0;
        const raw = span / 9;
        const p10 = Math.pow(10, Math.floor(Math.log10(raw)));
        const step = (raw / p10 < 2 ? 1 : raw / p10 < 5 ? 2 : 5) * p10;
        for (let L = Math.ceil(L0 / step) * step; L < L1; L += step) contour(cont, f, W, H, L, cw, ch);
      } else {
        const lag = S.lagrange!;
        const pL4 = lag.phi[3], pL1 = lag.phi[0];
        const span = Math.max(1e-12, pL4 - pL1);
        const lut = this.rotLut;
        for (let k = 0; k < W * H; k++) {
          const s = Math.max(0, (pL4 - f[k]) / span);
          const t = 1 / (1 + 0.9 * s);
          const li = Math.round(Math.max(0, Math.min(1, t)) * 255) * 4;
          d[k * 4] = lut[li]; d[k * 4 + 1] = lut[li + 1]; d[k * 4 + 2] = lut[li + 2]; d[k * 4 + 3] = lut[li + 3];
        }
        for (let q = 0; q < 3; q++) contour(crit, f, W, H, lag.phi[q], cw, ch);
        const pL3 = lag.phi[2];
        for (let k = 1; k <= 3; k++) contour(cont, f, W, H, pL3 + ((pL4 - pL3) * k) / 4, cw, ch);
        for (let k = 1; k <= 7; k++) contour(cont, f, W, H, pL1 - span * 0.6 * k * k, cw, ch);
      }
      this.hctx.putImageData(img, 0, 0);
      this.heatContours = cont;
      this.heatCritical = crit;
    }
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.globalAlpha = 0.85;
    ctx.drawImage(this.heat, 0, 0, this.w, this.h);
    ctx.globalAlpha = 1;
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(205,190,255,0.16)';
    if (this.heatContours) ctx.stroke(this.heatContours);
    if (this.heatCritical) {
      ctx.strokeStyle = 'rgba(255,214,140,0.55)';
      ctx.lineWidth = 1.2;
      ctx.stroke(this.heatCritical);
    }
    ctx.restore();
  }

  // ─────────────────────────────────────── spacetime curvature grid
  private drawGrid(S: Scene) {
    const ctx = this.ctx;
    const cam = S.cam;
    const z = cam.zoom;
    const K = this.heavy(S, 10);
    if (K === 0) return;
    const mref = S.gridMref > 0 ? S.gridMref : this.hm[0];
    const wells: number[] = [];
    for (let k = 0; k < K; k++) {
      const [sx, sy] = this.toS(S, this.hx[k], this.hy[k]);
      this.hx[k] = sx;
      this.hy[k] = sy;
      const s = S.gridScale * z * Math.cbrt(this.hm[k] / mref);
      this.hs[k] = Math.min(s, 4 * Math.max(this.w, this.h));
      if (this.hs[k] > 1.2) wells.push(k);
    }
    const target = 46;
    const g = Math.pow(2, Math.round(Math.log2(target / z)));
    const gp = g * z;
    const [vx0, vy1] = [cam.cx - this.w / 2 / z, cam.cy + this.h / 2 / z];
    const vx1 = cam.cx + this.w / 2 / z, vy0 = cam.cy - this.h / 2 / z;
    const margin = 2;
    const NB = 6;
    const paths: Path2D[] = [];
    for (let b = 0; b < NB; b++) paths.push(new Path2D());
    const stepPx = 7;
    const disp = (px: number, py: number, out: number[]) => {
      let dx = 0, dy = 0, depth = 0, nearest = Infinity;
      for (const k of wells) {
        const rx = px - this.hx[k], ry = py - this.hy[k];
        const r2 = rx * rx + ry * ry;
        const s2 = this.hs[k] * this.hs[k];
        const f = 1 - Math.sqrt(r2 / (r2 + s2));
        dx -= rx * f * 0.88;
        dy -= ry * f * 0.88;
        depth += this.hs[k] / Math.sqrt(r2 + s2);
        if (r2 < nearest) nearest = r2;
      }
      const dl = Math.hypot(dx, dy), lim = 0.93 * Math.sqrt(nearest);
      if (dl > lim && dl > 0) { dx *= lim / dl; dy *= lim / dl; }
      out[0] = px + dx;
      out[1] = py + dy;
      out[2] = depth;
    };
    const o = [0, 0, 0];
    const line = (ax: number, ay: number, bx: number, by: number) => {
      const L = Math.hypot(bx - ax, by - ay);
      const n = Math.max(2, Math.ceil(L / stepPx));
      disp(ax, ay, o);
      let px = o[0], py = o[1], pd = o[2];
      for (let k = 1; k <= n; k++) {
        const t = k / n;
        disp(ax + (bx - ax) * t, ay + (by - ay) * t, o);
        const dd = 0.5 * (pd + o[2]);
        const bucket = Math.min(NB - 1, Math.floor(Math.pow(dd, 0.8) * 3.2));
        const P = paths[bucket];
        P.moveTo(px, py);
        P.lineTo(o[0], o[1]);
        px = o[0]; py = o[1]; pd = o[2];
      }
    };
    const pad = 3 * gp;
    for (let k = Math.floor(vx0 / g) - margin; k <= Math.ceil(vx1 / g) + margin; k++) {
      const [sx] = this.toS(S, k * g, 0);
      line(sx, -pad, sx, this.h + pad);
    }
    for (let k = Math.floor(vy0 / g) - margin; k <= Math.ceil(vy1 / g) + margin; k++) {
      const [, sy] = this.toS(S, 0, k * g);
      line(-pad, sy, this.w + pad, sy);
    }
    const alphas = [0.075, 0.12, 0.17, 0.24, 0.32, 0.42];
    const cols = [0x8a7fd6, 0x9a88f0, 0xa78bfa, 0xb79cff, 0xcdb8ff, 0xe6dcff];
    ctx.save();
    ctx.lineWidth = 1;
    for (let b = 0; b < NB; b++) {
      ctx.strokeStyle = rgba(cols[b], alphas[b]);
      ctx.stroke(paths[b]);
    }
    ctx.restore();
  }

  // ─────────────────────────────────────── trails
  private drawTrails(S: Scene) {
    const ctx = this.ctx;
    const cam = S.cam;
    const z = cam.zoom, hw = this.w / 2, hh = this.h / 2, cx = cam.cx, cy = cam.cy;
    const CH = 14;
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    if (S.glow) ctx.globalCompositeOperation = 'lighter';
    for (const T of S.trails) {
      const n = T.len;
      if (n < 2) continue;
      const start = (T.head - n + T.cap) % T.cap;
      const per = Math.ceil(n / CH);
      const col = mixWhite(T.color, 0.15);
      for (let c = 0; c < CH; c++) {
        const a = c * per, b = Math.min(n - 1, (c + 1) * per);
        if (b <= a) continue;
        const f = (c + 1) / CH;
        ctx.strokeStyle = rgba(col, (0.04 + 0.62 * Math.pow(f, 1.7)) * (S.glow ? 0.9 : 1));
        ctx.lineWidth = T.width * (0.45 + 0.75 * f);
        ctx.beginPath();
        for (let k = a; k <= b; k++) {
          const q = (start + k) % T.cap;
          const sx = (T.xs[q] - cx) * z + hw, sy = (cy - T.ys[q]) * z + hh;
          if (k === a) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  // ─────────────────────────────────────── osculating orbit of the selection
  private drawOsc(S: Scene) {
    const o = S.osc!;
    const ctx = this.ctx;
    const z = S.cam.zoom;
    const [fx, fy] = this.toS(S, o.fx, o.fy);
    const ux = Math.cos(o.w), uy = Math.sin(o.w);
    ctx.save();
    ctx.strokeStyle = S.accent;
    ctx.globalAlpha = 0.75;
    ctx.lineWidth = 1.2;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    if (o.bound && o.e < 0.999) {
      const b = o.a * Math.sqrt(1 - o.e * o.e);
      const ccx = o.fx - o.a * o.e * ux, ccy = o.fy - o.a * o.e * uy;
      const [sx, sy] = this.toS(S, ccx, ccy);
      if (o.a * z < 2e5) ctx.ellipse(sx, sy, Math.max(0.5, o.a * z), Math.max(0.5, b * z), -o.w, 0, TAU);
    } else {
      const fmax = Math.acos(Math.max(-1, Math.min(1, -1 / Math.max(o.e, 1.000001)))) * 0.985;
      let first = true;
      for (let k = 0; k <= 160; k++) {
        const f = -fmax + (2 * fmax * k) / 160;
        const r = o.p / (1 + o.e * Math.cos(f));
        if (!(r > 0) || r * z > 1e5) { first = true; continue; }
        const px = o.fx + r * Math.cos(f + o.w), py = o.fy + r * Math.sin(f + o.w);
        const [sx, sy] = this.toS(S, px, py);
        if (first) { ctx.moveTo(sx, sy); first = false; } else ctx.lineTo(sx, sy);
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);
    // periapsis / apoapsis markers
    const mark = (r: number, sign: number, label: string) => {
      const [px, py] = this.toS(S, o.fx + sign * r * ux, o.fy + sign * r * uy);
      ctx.globalAlpha = 0.5;
      ctx.beginPath();
      ctx.moveTo(fx, fy);
      ctx.lineTo(px, py);
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillStyle = S.accent;
      ctx.beginPath();
      ctx.arc(px, py, 3, 0, TAU);
      ctx.fill();
      ctx.font = MONO;
      ctx.fillStyle = 'rgba(225,218,255,0.85)';
      ctx.fillText(label, px + 6, py - 6);
    };
    if (o.q * z > 6) mark(o.q, 1, 'q');
    if (o.bound && Number.isFinite(o.Q) && o.Q * z > 6 && o.Q * z < 1e5) mark(o.Q, -1, 'Q');
    ctx.restore();
  }

  private drawGhost(S: Scene) {
    const gd = S.ghost!;
    if (gd.count < 2) return;
    const ctx = this.ctx;
    const CH = 12;
    const n = gd.count;
    const per = Math.ceil(n / CH);
    ctx.save();
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    for (let c = 0; c < CH; c++) {
      const a = c * per, b = Math.min(n - 1, (c + 1) * per);
      if (b <= a) continue;
      ctx.strokeStyle = rgba(mixWhite(gd.color, 0.35), 0.9 - 0.72 * (c / CH));
      ctx.beginPath();
      for (let k = a; k <= b; k++) {
        const [sx, sy] = this.toS(S, gd.pts[2 * k], gd.pts[2 * k + 1]);
        if (k === a) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    const [ex, ey] = this.toS(S, gd.pts[2 * (n - 1)], gd.pts[2 * (n - 1) + 1]);
    if (gd.hit) {
      ctx.strokeStyle = '#ff6b6b';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(ex - 6, ey - 6); ctx.lineTo(ex + 6, ey + 6);
      ctx.moveTo(ex + 6, ey - 6); ctx.lineTo(ex - 6, ey + 6);
      ctx.stroke();
      ctx.font = MONO;
      ctx.fillStyle = '#ff9b9b';
      ctx.fillText(`impact${gd.hitName ? ' · ' + gd.hitName : ''}`, ex + 9, ey + 4);
    }
    ctx.restore();
  }

  // ─────────────────────────────────────── tracers / dust
  private drawParticles(S: Scene) {
    const sim = S.sim;
    const n = sim.n, ns = sim.ns;
    const ctx = this.ctx;
    const z = S.cam.zoom;
    const w = this.w, h = this.h;
    const groups = new Map<number, Path2D>();
    const big: number[] = [];
    let count = 0;
    for (let i = 0; i < n; i++) {
      const k = sim.kind[i];
      if (i < ns && k !== KIND.dust) continue;
      if (k === KIND.probe) continue;
      const x = S.sx[i], y = S.sy[i];
      if (x < -4 || y < -4 || x > w + 4 || y > h + 4) continue;
      let r = 0.9;
      if (k === KIND.dust) r = planetRadiusPx(sim.m[i], sim.r[i], z, k);
      if (r > 2.2) { big.push(i); continue; }
      let P = groups.get(sim.color[i]);
      if (!P) { P = new Path2D(); groups.set(sim.color[i], P); }
      const d = Math.max(1.1, r * 1.35);
      P.rect(x - d / 2, y - d / 2, d, d);
      count++;
    }
    ctx.save();
    if (S.glow) {
      ctx.globalCompositeOperation = 'lighter';
      // soft bloom for dense swarms (galaxies)
      if (count > 400) {
        const b = this.bctx;
        const bw = this.bloom.width, bh = this.bloom.height;
        b.setTransform(1, 0, 0, 1, 0, 0);
        b.globalCompositeOperation = 'source-over';
        b.clearRect(0, 0, bw, bh);
        b.globalCompositeOperation = 'lighter';
        b.setTransform(bw / w, 0, 0, bh / h, 0, 0);
        b.globalAlpha = 0.5;
        for (const [col, P] of groups) {
          b.fillStyle = rgba(col, 1);
          b.fill(P);
        }
        b.globalAlpha = 1;
        ctx.globalAlpha = 0.75;
        ctx.filter = 'blur(3px)';
        ctx.drawImage(this.bloom, 0, 0, w, h);
        ctx.filter = 'none';
        ctx.globalAlpha = 1;
      }
    }
    for (const [col, P] of groups) {
      ctx.fillStyle = rgba(col, S.glow ? 0.9 : 0.85);
      ctx.fill(P);
    }
    ctx.restore();
    for (const i of big) this.drawPlanet(S, i, planetRadiusPx(sim.m[i], sim.r[i], z, sim.kind[i]));
  }

  private lightDir(S: Scene, i: number): [number, number] {
    // direction toward the most luminous nearby star (screen space)
    const sim = S.sim;
    let best = -1, bs = 0;
    for (let j = 0; j < sim.ns; j++) {
      if (j === i || sim.kind[j] !== KIND.star) continue;
      const dx = S.sx[j] - S.sx[i], dy = S.sy[j] - S.sy[i];
      const sc = Math.pow(sim.m[j], 3.5) / (dx * dx + dy * dy + 1);
      if (sc > bs) { bs = sc; best = j; }
    }
    if (best < 0) return [-0.6, -0.8];
    const dx = S.sx[best] - S.sx[i], dy = S.sy[best] - S.sy[i];
    const d = Math.hypot(dx, dy) || 1;
    return [dx / d, dy / d];
  }

  private drawPlanet(S: Scene, i: number, r: number) {
    const ctx = this.ctx;
    const sim = S.sim;
    const x = S.sx[i], y = S.sy[i];
    const col = sim.color[i];
    const [lx, ly] = this.lightDir(S, i);
    ctx.save();
    if (S.glow && r > 2) {
      // faint atmospheric halo
      const hg = ctx.createRadialGradient(x, y, r * 0.8, x, y, r * 2.4);
      hg.addColorStop(0, rgba(col, 0.22));
      hg.addColorStop(1, rgba(col, 0));
      ctx.fillStyle = hg;
      ctx.beginPath();
      ctx.arc(x, y, r * 2.4, 0, TAU);
      ctx.fill();
    }
    const g = ctx.createRadialGradient(x + lx * r * 0.45, y + ly * r * 0.45, r * 0.08, x, y, r * 1.05);
    g.addColorStop(0, rgba(mixWhite(col, 0.45), 1));
    g.addColorStop(0.45, rgba(col, 1));
    g.addColorStop(0.85, rgba(shade(col, 0.32), 1));
    g.addColorStop(1, rgba(shade(col, 0.12), 1));
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, TAU);
    ctx.fill();
    // gas-giant bands
    if (sim.m[i] > 1e-4 && r >= 5) {
      ctx.clip();
      ctx.globalAlpha = 0.22;
      ctx.strokeStyle = rgba(shade(col, 0.6), 1);
      ctx.lineWidth = Math.max(1, r * 0.16);
      for (const f of [-0.55, -0.2, 0.15, 0.5]) {
        ctx.beginPath();
        ctx.moveTo(x - r, y + f * r);
        ctx.lineTo(x + r, y + f * r * 0.9);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  private drawStar(S: Scene, i: number) {
    const ctx = this.ctx;
    const sim = S.sim;
    const z = S.cam.zoom;
    const x = S.sx[i], y = S.sy[i];
    const m = sim.m[i];
    const col = sim.color[i];
    if (sim.flags[i] & FLAG.bulge) {
      // galactic bulge: broad warm glow, scaled with the world
      const R = Math.max(10, 0.22 * z * Math.sqrt(m));
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      const g = ctx.createRadialGradient(x, y, 0, x, y, R * 2.2);
      g.addColorStop(0, 'rgba(255,250,235,0.95)');
      g.addColorStop(0.08, rgba(col, 0.7));
      g.addColorStop(0.3, rgba(col, 0.22));
      g.addColorStop(0.65, rgba(col, 0.05));
      g.addColorStop(1, rgba(col, 0));
      ctx.fillStyle = g;
      ctx.fillRect(x - R * 2.2, y - R * 2.2, R * 4.4, R * 4.4);
      ctx.restore();
      return;
    }
    const rc = starRadiusPx(m, sim.r[i], z);
    const L = Math.pow(m, 3.5);
    const halo = Math.min(220, rc * (S.glow ? 5.2 + 2.6 * Math.log10(1 + L) : 2.2));
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    const sp = this.sprite(col);
    ctx.globalAlpha = S.glow ? 1 : 0.6;
    ctx.drawImage(sp, x - halo, y - halo, 2 * halo, 2 * halo);
    if (S.glow && m >= 0.5) {
      const sk = this.spike(col);
      const len = halo * 1.7;
      const tw = 1.4;
      ctx.globalAlpha = 0.55;
      ctx.drawImage(sk, x - len, y - tw, 2 * len, 2 * tw);
      ctx.translate(x, y);
      ctx.rotate(Math.PI / 2);
      ctx.drawImage(sk, -len, -tw, 2 * len, 2 * tw);
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    }
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    const g = ctx.createRadialGradient(x, y, 0, x, y, rc);
    g.addColorStop(0, '#ffffff');
    g.addColorStop(0.55, rgba(mixWhite(col, 0.6), 1));
    g.addColorStop(1, rgba(col, 1));
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, rc, 0, TAU);
    ctx.fill();
    ctx.restore();
  }

  private drawBH(S: Scene, i: number) {
    const ctx = this.ctx;
    const sim = S.sim;
    const x = S.sx[i], y = S.sy[i];
    const R = bhRadiusPx(sim.m[i], sim.r[i], S.cam.zoom);
    const t = S.time;
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    // outer lensing glow
    const g = ctx.createRadialGradient(x, y, R * 0.9, x, y, R * 5);
    g.addColorStop(0, 'rgba(255,190,120,0.55)');
    g.addColorStop(0.18, 'rgba(255,140,80,0.25)');
    g.addColorStop(0.45, 'rgba(140,110,255,0.08)');
    g.addColorStop(1, 'rgba(60,60,160,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, R * 5, 0, TAU);
    ctx.fill();
    // Einstein ring of lensed starlight
    ctx.strokeStyle = 'rgba(170,200,255,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(x, y, R * 2.3, 0, TAU);
    ctx.stroke();
    // accretion swirl
    ctx.lineWidth = Math.max(1, R * 0.22);
    for (let k = 0; k < 3; k++) {
      const a0 = t * (1.6 - k * 0.35) + k * 2.1;
      ctx.strokeStyle = `rgba(255,${170 - k * 30},${90 - k * 20},${0.32 - k * 0.08})`;
      ctx.beginPath();
      ctx.arc(x, y, R * (1.55 + k * 0.42), a0, a0 + 1.9);
      ctx.stroke();
    }
    // photon ring with Doppler-beaming asymmetry
    const anyCtx = ctx as CanvasRenderingContext2D & { createConicGradient?: (a: number, x: number, y: number) => CanvasGradient };
    let ringStyle: string | CanvasGradient = 'rgba(255,220,170,0.95)';
    if (anyCtx.createConicGradient) {
      const cg = anyCtx.createConicGradient(t * 0.4, x, y);
      cg.addColorStop(0, 'rgba(255,245,220,1)');
      cg.addColorStop(0.25, 'rgba(255,170,90,0.9)');
      cg.addColorStop(0.5, 'rgba(200,90,50,0.45)');
      cg.addColorStop(0.75, 'rgba(255,170,90,0.9)');
      cg.addColorStop(1, 'rgba(255,245,220,1)');
      ringStyle = cg;
    }
    ctx.strokeStyle = ringStyle;
    ctx.lineWidth = Math.max(1.4, R * 0.28);
    ctx.beginPath();
    ctx.arc(x, y, R * 1.12, 0, TAU);
    ctx.stroke();
    ctx.globalCompositeOperation = 'source-over';
    // event-horizon shadow
    ctx.fillStyle = '#000000';
    ctx.beginPath();
    ctx.arc(x, y, R, 0, TAU);
    ctx.fill();
    ctx.restore();
  }

  private drawBodies(S: Scene) {
    const sim = S.sim;
    const ns = sim.ns;
    const z = S.cam.zoom;
    const w = this.w, h = this.h;
    const order: number[] = [];
    for (let i = 0; i < ns; i++) if (sim.kind[i] !== KIND.dust) order.push(i);
    // probes are massless but drawn as bodies
    for (let i = ns; i < sim.n; i++) if (sim.kind[i] === KIND.probe || (sim.flags[i] & FLAG.label && sim.name[i])) order.push(i);
    order.sort((a, b) => sim.m[a] - sim.m[b]);
    for (const i of order) {
      const x = S.sx[i], y = S.sy[i];
      if (x < -250 || y < -250 || x > w + 250 || y > h + 250) continue;
      const k = sim.kind[i];
      if (k === KIND.star) this.drawStar(S, i);
      else if (k === KIND.bh) this.drawBH(S, i);
      else if (k === KIND.probe) this.drawProbe(S, i);
      else if (k === KIND.tracer) this.drawTracerMarker(S, i);
      else this.drawPlanet(S, i, planetRadiusPx(sim.m[i], sim.r[i], z, k));
    }
  }

  private drawProbe(S: Scene, i: number) {
    const ctx = this.ctx;
    const x = S.sx[i], y = S.sy[i];
    const col = S.sim.color[i];
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    const g = ctx.createRadialGradient(x, y, 0, x, y, 12);
    g.addColorStop(0, rgba(col, 0.9));
    g.addColorStop(1, rgba(col, 0));
    ctx.fillStyle = g;
    ctx.fillRect(x - 12, y - 12, 24, 24);
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = '#eafff7';
    ctx.beginPath();
    ctx.moveTo(x, y - 4); ctx.lineTo(x + 4, y); ctx.lineTo(x, y + 4); ctx.lineTo(x - 4, y);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  private drawTracerMarker(S: Scene, i: number) {
    const ctx = this.ctx;
    const col = S.sim.color[i];
    ctx.fillStyle = rgba(mixWhite(col, 0.3), 0.95);
    ctx.beginPath();
    ctx.arc(S.sx[i], S.sy[i], 2.6, 0, TAU);
    ctx.fill();
  }

  private drawFlashes(S: Scene) {
    if (!S.flashes.length) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (const f of S.flashes) {
      const [x, y] = this.toS(S, f.x, f.y);
      const life = f.merged ? 0.9 : 0.5;
      const u = f.age / life;
      if (u >= 1) continue;
      const R = 4 + u * (f.merged ? 26 + 6 * Math.log10(1 + f.m * 1e6) : 16);
      ctx.strokeStyle = `rgba(255,${200 - u * 80},${140 - u * 60},${0.8 * (1 - u)})`;
      ctx.lineWidth = 1.5 * (1 - u) + 0.5;
      ctx.beginPath();
      ctx.arc(x, y, R, 0, TAU);
      ctx.stroke();
      if (f.merged) {
        const g = ctx.createRadialGradient(x, y, 0, x, y, R * 0.8);
        g.addColorStop(0, `rgba(255,236,200,${0.7 * (1 - u)})`);
        g.addColorStop(1, 'rgba(255,120,40,0)');
        ctx.fillStyle = g;
        ctx.fillRect(x - R, y - R, 2 * R, 2 * R);
      }
    }
    ctx.restore();
  }

  private drawVectors(S: Scene) {
    const sim = S.sim;
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = 'rgba(110,231,255,0.85)';
    ctx.fillStyle = 'rgba(110,231,255,0.85)';
    ctx.lineWidth = 1.3;
    const n = sim.n;
    let drawn = 0;
    for (let i = 0; i < n && drawn < 400; i++) {
      const k = sim.kind[i];
      const major = (i < sim.ns && k !== KIND.dust) || k === KIND.probe || (sim.flags[i] & FLAG.trail) !== 0;
      if (!major) continue;
      const x = S.sx[i], y = S.sy[i];
      if (x < 0 || y < 0 || x > this.w || y > this.h) continue;
      let dx = S.vvx[i] * S.vecScale, dy = -S.vvy[i] * S.vecScale;
      const L = Math.hypot(dx, dy);
      if (L < 3) continue;
      if (L > 160) { dx *= 160 / L; dy *= 160 / L; }
      const ex = x + dx, ey = y + dy;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      const a = Math.atan2(dy, dx);
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 7 * Math.cos(a - 0.4), ey - 7 * Math.sin(a - 0.4));
      ctx.lineTo(ex - 7 * Math.cos(a + 0.4), ey - 7 * Math.sin(a + 0.4));
      ctx.closePath();
      ctx.fill();
      drawn++;
    }
    ctx.restore();
  }

  private drawCom(S: Scene) {
    const ctx = this.ctx;
    const [x, y] = this.toS(S, S.com[0], S.com[1]);
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.8)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, TAU);
    ctx.moveTo(x - 10, y); ctx.lineTo(x + 10, y);
    ctx.moveTo(x, y - 10); ctx.lineTo(x, y + 10);
    ctx.stroke();
    ctx.fillStyle = 'rgba(255,255,255,0.7)';
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, Math.PI / 2);
    ctx.lineTo(x, y);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.arc(x, y, 6, Math.PI, 1.5 * Math.PI);
    ctx.lineTo(x, y);
    ctx.closePath();
    ctx.fill();
    ctx.font = MONO;
    ctx.fillText('CM', x + 9, y + 14);
    ctx.restore();
  }

  private bodyRadius(S: Scene, i: number): number {
    const sim = S.sim, z = S.cam.zoom, k = sim.kind[i];
    if (k === KIND.star) return sim.flags[i] & FLAG.bulge ? 10 : starRadiusPx(sim.m[i], sim.r[i], z);
    if (k === KIND.bh) return bhRadiusPx(sim.m[i], sim.r[i], z) * 1.3;
    if (k === KIND.tracer || k === KIND.probe) return 3;
    return planetRadiusPx(sim.m[i], sim.r[i], z, k);
  }

  private drawMarkers(S: Scene) {
    const ctx = this.ctx;
    const sim = S.sim;
    ctx.save();
    if (S.hover >= 0 && S.hover < sim.n && S.hover !== S.selected) {
      const r = this.bodyRadius(S, S.hover) + 6;
      ctx.strokeStyle = 'rgba(255,255,255,0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(S.sx[S.hover], S.sy[S.hover], r, 0, TAU);
      ctx.stroke();
    }
    if (S.selected >= 0 && S.selected < sim.n) {
      const i = S.selected;
      const r = this.bodyRadius(S, i) + 8;
      ctx.strokeStyle = S.accent;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 4]);
      ctx.lineDashOffset = -S.time * 12;
      ctx.beginPath();
      ctx.arc(S.sx[i], S.sy[i], r, 0, TAU);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (S.follow >= 0 && S.follow < sim.n) {
      const i = S.follow;
      const r = this.bodyRadius(S, i) + 14;
      const x = S.sx[i], y = S.sy[i];
      ctx.strokeStyle = 'rgba(125,255,207,0.8)';
      ctx.lineWidth = 1.5;
      const L = 6;
      ctx.beginPath();
      for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        ctx.moveTo(x + sx * r, y + sy * (r - L));
        ctx.lineTo(x + sx * r, y + sy * r);
        ctx.lineTo(x + sx * (r - L), y + sy * r);
      }
      ctx.stroke();
    }
    if (S.grab >= 0 && S.grab < sim.n) {
      const i = S.grab;
      ctx.strokeStyle = 'rgba(255,214,140,0.9)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(S.sx[i], S.sy[i], this.bodyRadius(S, i) + 10, 0, TAU);
      ctx.stroke();
    }
    ctx.restore();
  }

  private label(x: number, y: number, text: string, col = 'rgba(226,230,245,0.9)', font = FONT) {
    const ctx = this.ctx;
    ctx.font = font;
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(3,4,8,0.75)';
    ctx.strokeText(text, x, y);
    ctx.fillStyle = col;
    ctx.fillText(text, x, y);
  }

  private drawLabels(S: Scene) {
    const sim = S.sim;
    const ctx = this.ctx;
    ctx.save();
    ctx.textBaseline = 'alphabetic';
    const placed: number[] = [];
    const tryLabel = (i: number, text: string, col?: string) => {
      const x = S.sx[i], y = S.sy[i];
      if (x < -20 || y < -20 || x > this.w + 20 || y > this.h + 20) return;
      const r = this.bodyRadius(S, i);
      let lx = x + r + 5, ly = y - r - 3;
      // simple collision avoidance against already placed labels
      for (let k = 0; k < placed.length; k += 2) {
        if (Math.abs(placed[k] - lx) < 60 && Math.abs(placed[k + 1] - ly) < 12) ly += 13;
      }
      placed.push(lx, ly);
      this.label(lx, ly, text, col);
    };
    for (let i = 0; i < sim.n; i++) {
      if (!(sim.flags[i] & FLAG.label) || !sim.name[i]) continue;
      tryLabel(i, sim.name[i]!);
    }
    for (const e of S.extraLabels) if (e.i >= 0 && e.i < sim.n) tryLabel(e.i, e.text, 'rgba(255,214,170,0.9)');
    ctx.restore();
  }

  private drawLagrange(S: Scene) {
    const ctx = this.ctx;
    const lag = S.lagrange!;
    ctx.save();
    ctx.strokeStyle = 'rgba(255,214,140,0.9)';
    ctx.lineWidth = 1.3;
    for (const p of lag.pts) {
      const [x, y] = this.toS(S, p.x, p.y);
      ctx.beginPath();
      ctx.moveTo(x - 5, y); ctx.lineTo(x + 5, y);
      ctx.moveTo(x, y - 5); ctx.lineTo(x, y + 5);
      ctx.stroke();
      this.label(x + 7, y - 6, p.name, 'rgba(255,224,170,0.95)', MONO);
    }
    ctx.restore();
  }

  private drawWedges(S: Scene) {
    const ctx = this.ctx;
    const W = S.wedges!;
    if (!S.wedgeFocus) return;
    const [fx, fy] = this.toS(S, S.wedgeFocus[0], S.wedgeFocus[1]);
    ctx.save();
    for (const wd of W) {
      if (wd.n < 2) continue;
      ctx.beginPath();
      ctx.moveTo(fx, fy);
      let cxs = 0, cys = 0;
      for (let k = 0; k < wd.n; k++) {
        const [x, y] = this.toS(S, wd.pts[2 * k], wd.pts[2 * k + 1]);
        ctx.lineTo(x, y);
        cxs += x;
        cys += y;
      }
      ctx.closePath();
      const col = wd.odd ? 0x67e8f9 : 0xa78bfa;
      ctx.fillStyle = rgba(col, wd.current ? 0.1 : 0.17);
      ctx.fill();
      ctx.strokeStyle = rgba(col, wd.current ? 0.35 : 0.55);
      ctx.lineWidth = 1;
      ctx.stroke();
      if (!wd.current && wd.label) {
        const mx = cxs / wd.n, my = cys / wd.n;
        const tx = fx + (mx - fx) * 0.72, ty = fy + (my - fy) * 0.72;
        ctx.font = MONO;
        const tw = ctx.measureText(wd.label).width;
        this.label(tx - tw / 2, ty + 3, wd.label, 'rgba(235,240,255,0.95)', MONO);
      }
    }
    ctx.restore();
  }

  private drawSpokes(S: Scene) {
    const sp = S.spokes!;
    const ctx = this.ctx;
    const [fx, fy] = this.toS(S, sp.fx, sp.fy);
    ctx.save();
    const n = sp.pts.length / 2;
    for (let k = 0; k < n; k++) {
      const [x, y] = this.toS(S, sp.pts[2 * k], sp.pts[2 * k + 1]);
      const a = k === 0 ? 0.5 : 0.08 + 0.5 * ((k + 1) / n);
      ctx.strokeStyle = k === 0 ? 'rgba(160,170,190,0.5)' : `rgba(255,190,120,${a})`;
      ctx.lineWidth = k === n - 1 ? 1.6 : 1;
      ctx.setLineDash(k === 0 ? [3, 4] : []);
      ctx.beginPath();
      ctx.moveTo(fx, fy);
      ctx.lineTo(x, y);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.restore();
  }

  private drawDebris(S: Scene) {
    const d = S.debris!;
    const ctx = this.ctx;
    ctx.save();
    ctx.fillStyle = 'rgba(200,170,130,0.08)';
    ctx.beginPath();
    ctx.arc(d.cx, d.cy, Math.max(d.r1, d.r2), 0, TAU);
    ctx.arc(d.cx, d.cy, Math.min(d.r1, d.r2), 0, TAU, true);
    ctx.fill();
    ctx.strokeStyle = 'rgba(230,200,150,0.6)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(d.cx, d.cy, d.r1, 0, TAU);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(d.cx, d.cy, d.r2, 0, TAU);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  }

  private drawSling(S: Scene) {
    const sl = S.sling!;
    const ctx = this.ctx;
    ctx.save();
    // ghost body
    ctx.globalAlpha = 0.85;
    if (sl.kind === KIND.star) {
      ctx.globalCompositeOperation = 'lighter';
      const sp = this.sprite(sl.color);
      const R = sl.radius * 6;
      ctx.drawImage(sp, sl.sx0 - R, sl.sy0 - R, 2 * R, 2 * R);
      ctx.globalCompositeOperation = 'source-over';
    } else if (sl.kind === KIND.bh) {
      ctx.fillStyle = '#000';
      ctx.strokeStyle = 'rgba(255,200,140,0.9)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sl.sx0, sl.sy0, sl.radius, 0, TAU);
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = rgba(sl.color, 0.9);
    ctx.beginPath();
    ctx.arc(sl.sx0, sl.sy0, sl.kind === KIND.bh ? 0 : sl.radius, 0, TAU);
    ctx.fill();
    ctx.globalAlpha = 1;
    const dx = sl.sx1 - sl.sx0, dy = sl.sy1 - sl.sy0;
    const L = Math.hypot(dx, dy);
    if (L > 3) {
      ctx.strokeStyle = S.accent;
      ctx.fillStyle = S.accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(sl.sx0, sl.sy0);
      ctx.lineTo(sl.sx1, sl.sy1);
      ctx.stroke();
      const a = Math.atan2(dy, dx);
      ctx.beginPath();
      ctx.moveTo(sl.sx1, sl.sy1);
      ctx.lineTo(sl.sx1 - 11 * Math.cos(a - 0.38), sl.sy1 - 11 * Math.sin(a - 0.38));
      ctx.lineTo(sl.sx1 - 11 * Math.cos(a + 0.38), sl.sy1 - 11 * Math.sin(a + 0.38));
      ctx.closePath();
      ctx.fill();
    }
    // readout box near the cursor
    ctx.font = MONO;
    let bw = 0;
    for (const s of sl.lines) bw = Math.max(bw, ctx.measureText(s).width);
    const bx = Math.min(this.w - bw - 24, sl.sx1 + 16), by = Math.max(80, Math.min(this.h - 20 - sl.lines.length * 14, sl.sy1 + 14));
    ctx.fillStyle = 'rgba(8,10,18,0.78)';
    ctx.strokeStyle = 'rgba(167,139,250,0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(bx - 8, by - 12, bw + 16, sl.lines.length * 14 + 8, 6);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = 'rgba(230,226,255,0.95)';
    sl.lines.forEach((s, k) => ctx.fillText(s, bx, by + k * 14));
    ctx.restore();
  }

  private drawScaleBar(S: Scene) {
    const ctx = this.ctx;
    const z = S.cam.zoom;
    const target = 110 / z;
    const p = Math.pow(10, Math.floor(Math.log10(target)));
    const mlt = target / p >= 5 ? 5 : target / p >= 2 ? 2 : 1;
    const L = mlt * p;
    const px = L * z;
    const x1 = this.w - 22, x0 = x1 - px, y = this.h - 22;
    ctx.save();
    ctx.strokeStyle = 'rgba(200,205,225,0.6)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(x0, y - 4); ctx.lineTo(x0, y); ctx.lineTo(x1, y); ctx.lineTo(x1, y - 4);
    ctx.stroke();
    let txt: string;
    if (L >= 0.01) txt = `${+L.toPrecision(3)} AU`;
    else {
      const km = L * 149597870.7;
      txt = km >= 1e6 ? `${+(km / 1e6).toPrecision(3)} Mkm` : `${+km.toPrecision(3)} km`;
    }
    ctx.font = MONO;
    ctx.fillStyle = 'rgba(200,205,225,0.75)';
    const tw = ctx.measureText(txt).width;
    ctx.fillText(txt, x0 + (px - tw) / 2, y - 7);
    ctx.restore();
  }

  private drawCard(S: Scene) {
    const card = S.card!;
    const ctx = this.ctx;
    ctx.save();
    ctx.font = MONO;
    const rowH = 15;
    let wL = 0, wV = 0;
    for (const [l, v] of card.rows) {
      wL = Math.max(wL, ctx.measureText(l).width);
      wV = Math.max(wV, ctx.measureText(v).width);
    }
    const foot = card.foot ?? [];
    let wF = 0;
    for (const f of foot) wF = Math.max(wF, ctx.measureText(f).width);
    const W = Math.max(wL + wV + 26, wF + 16, 190);
    const H = 30 + card.rows.length * rowH + (foot.length ? 8 + foot.length * 14 : 0) + 6;
    const x = 84, y = Math.max(84, this.h - 84 - H);
    if (x + W > this.w - 10 || this.h < H + 120) { ctx.restore(); return; }
    ctx.fillStyle = 'rgba(8,10,18,0.72)';
    ctx.strokeStyle = 'rgba(167,139,250,0.28)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x, y, W, H, 10);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = rgba(card.color, 1);
    ctx.beginPath();
    ctx.arc(x + 14, y + 16, 4, 0, TAU);
    ctx.fill();
    ctx.font = '600 12px Inter, system-ui, sans-serif';
    ctx.fillStyle = 'rgba(240,240,250,0.95)';
    ctx.fillText(card.title, x + 24, y + 20);
    ctx.font = MONO;
    card.rows.forEach(([l, v], k) => {
      const yy = y + 40 + k * rowH;
      ctx.fillStyle = 'rgba(160,168,195,0.8)';
      ctx.fillText(l, x + 10, yy);
      ctx.fillStyle = 'rgba(232,234,250,0.95)';
      ctx.fillText(v, x + W - 10 - ctx.measureText(v).width, yy);
    });
    if (foot.length) {
      const y0 = y + 40 + card.rows.length * rowH + 6;
      ctx.fillStyle = 'rgba(255,214,150,0.9)';
      foot.forEach((f, k) => ctx.fillText(f, x + 10, y0 + k * 14));
    }
    ctx.restore();
  }
}
