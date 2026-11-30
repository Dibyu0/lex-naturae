/**
 * Canvas-2D overlay: field lines (with flowing dashes and arrows), vector grid,
 * B-field arrows and ⊙/⊗ pattern, regions, plates, wires, glowing charges,
 * particles with glowing trails, force arrows, probe and tool previews.
 * Everything is drawn in device pixels with a manual world→screen transform.
 */
import type { Camera2D } from '../../core/camera';
import { drawWorldGrid } from '../../core/camera';
import { colormap, fmt } from '../../core/math';
import { chargeRadius, SPECIES } from './engine';
import type { Charge, Particle, World } from './engine';
import type { FieldLine } from './fieldlines';
import type { MapScales } from './glmap';
import type { Special } from './presets';

export interface Flash {
  x: number;
  y: number;
  color: string;
  t0: number;
}

export interface Overlay {
  time: number;
  lines: FieldLine[];
  showLines: boolean;
  flow: boolean;
  showVectors: boolean;
  showB: boolean;
  showForces: boolean;
  scales: MapScales;
  hover: { x: number; y: number } | null;
  probe: { x: number; y: number } | null;
  probeHover: boolean;
  selectedId: number;
  hoverId: number;
  gauss: { handles: number[]; curve: Float64Array; n: number; flux: number; qEnc: number } | null;
  sling: { x0: number; y0: number; x1: number; y1: number; sp: string; U: number; v: number; preview: Float32Array; n: number } | null;
  plate: { x0: number; y0: number; x1: number; y1: number; sigma: number } | null;
  dipole: { x0: number; y0: number; x1: number; y1: number; q: number } | null;
  eraser: { x: number; y: number; r: number } | null;
  flashes: Flash[];
  special: Special;
  focusId: number;
  accent: string;
  cpuMap: HTMLCanvasElement | null;
}

const MONO = '"JetBrains Mono", ui-monospace, monospace';
const BG = '#05070b';

function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace('#', '');
  const v = parseInt(h.length === 3 ? h.split('').map((c) => c + c).join('') : h, 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}
const rgba = (hex: string, a: number) => {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${a})`;
};

export class Painter {
  ctx: CanvasRenderingContext2D;
  dpr = 1;
  k = 1;
  ox = 0;
  oy = 0;
  W = 1;
  H = 1;
  private sprites = new Map<string, HTMLCanvasElement>();
  private f = new Float64Array(8);

  constructor(readonly canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext('2d')!;
  }

  X(x: number) {
    return this.ox + x * this.k;
  }
  Y(y: number) {
    return this.oy - y * this.k;
  }

  sprite(color: string): HTMLCanvasElement {
    let s = this.sprites.get(color);
    if (s) return s;
    s = document.createElement('canvas');
    s.width = s.height = 64;
    const g = s.getContext('2d')!;
    const grd = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    grd.addColorStop(0, rgba(color, 1));
    grd.addColorStop(0.18, rgba(color, 0.55));
    grd.addColorStop(0.45, rgba(color, 0.16));
    grd.addColorStop(1, rgba(color, 0));
    g.fillStyle = grd;
    g.fillRect(0, 0, 64, 64);
    this.sprites.set(color, s);
    return s;
  }
  glow(color: string, x: number, y: number, r: number, a = 1) {
    const c = this.ctx;
    c.globalAlpha = a;
    c.drawImage(this.sprite(color), x - r, y - r, 2 * r, 2 * r);
    c.globalAlpha = 1;
  }
  text(s: string, x: number, y: number, color = 'rgba(220,230,245,0.85)', align: CanvasTextAlign = 'left', size = 10.5) {
    const c = this.ctx;
    c.font = `${size * this.dpr}px ${MONO}`;
    c.textAlign = align;
    c.textBaseline = 'middle';
    c.lineWidth = 3 * this.dpr;
    c.strokeStyle = 'rgba(5,7,11,0.85)';
    c.strokeText(s, x, y);
    c.fillStyle = color;
    c.fillText(s, x, y);
  }
  arrowHead(x: number, y: number, ux: number, uy: number, size: number) {
    const c = this.ctx;
    const px = -uy, py = ux;
    c.moveTo(x + ux * size, y + uy * size);
    c.lineTo(x - ux * size * 0.6 + px * size * 0.55, y - uy * size * 0.6 + py * size * 0.55);
    c.lineTo(x - ux * size * 0.3, y - uy * size * 0.3);
    c.lineTo(x - ux * size * 0.6 - px * size * 0.55, y - uy * size * 0.6 - py * size * 0.55);
    c.closePath();
  }
  arrow(x0: number, y0: number, x1: number, y1: number, color: string, width: number, head: number) {
    const c = this.ctx;
    const dx = x1 - x0, dy = y1 - y0;
    const L = Math.hypot(dx, dy);
    if (L < 1) return;
    const ux = dx / L, uy = dy / L;
    c.strokeStyle = color;
    c.lineWidth = width;
    c.beginPath();
    c.moveTo(x0, y0);
    c.lineTo(x1 - ux * head * 0.5, y1 - uy * head * 0.5);
    c.stroke();
    c.fillStyle = color;
    c.beginPath();
    this.arrowHead(x1 - ux * head * 0.4, y1 - uy * head * 0.4, ux, uy, head);
    c.fill();
  }

  // ───────────────────────────────────────────── main
  draw(w: World, cam: Camera2D, dpr: number, ui: Overlay) {
    const c = this.ctx;
    this.dpr = dpr;
    this.W = this.canvas.width;
    this.H = this.canvas.height;
    this.k = cam.zoom * dpr;
    this.ox = (cam.width / 2 - cam.cx * cam.zoom) * dpr;
    this.oy = (cam.height / 2 + cam.cy * cam.zoom) * dpr;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.globalCompositeOperation = 'source-over';
    c.globalAlpha = 1;
    c.setLineDash([]);
    if (ui.cpuMap) {
      c.fillStyle = BG;
      c.fillRect(0, 0, this.W, this.H);
      c.imageSmoothingEnabled = true;
      c.drawImage(ui.cpuMap, 0, 0, this.W, this.H);
    } else c.clearRect(0, 0, this.W, this.H);
    drawWorldGrid(c, cam, dpr, { labels: false, color: 'rgba(140,165,210,0.035)', majorColor: 'rgba(140,165,210,0.075)' });
    this.gridLabels(cam);
    c.setTransform(1, 0, 0, 1, 0, 0);

    this.drawRegions(w, cam);
    if (ui.showB) this.drawBzPattern(w, cam);
    this.drawBarriers(w);
    if (ui.showVectors) this.drawVectors(w, cam, ui);
    if (ui.showLines) this.drawFieldLines(ui);
    if (ui.showB) this.drawBArrows(w, cam, ui);
    if (ui.gauss) this.drawGauss(w, ui);
    this.drawTrails(w, ui);
    this.drawDiscs(w);
    this.drawStrips(w, ui);
    this.drawWires(w, ui);
    this.drawCharges(w, ui);
    this.drawEmitters(w);
    this.drawParticles(w, ui);
    if (ui.showForces) this.drawForces(w);
    this.drawFlashes(ui);
    this.drawTools(w, ui);
    if (ui.probe) this.drawProbe(w, ui.probe.x, ui.probe.y, ui, true);
    if (ui.probeHover && ui.hover) this.drawProbe(w, ui.hover.x, ui.hover.y, ui, false);
  }

  /** axis labels kept clear of the host's tool palette (left) and transport bar (bottom) */
  private gridLabels(cam: Camera2D) {
    const c = this.ctx, d = this.dpr;
    const [x0, y0, x1, y1] = cam.bounds();
    const raw = 90 / cam.zoom;
    const p = Math.pow(10, Math.floor(Math.log10(raw)));
    const m = raw / p;
    const major = (m < 2 ? 2 : m < 5 ? 5 : 10) * p;
    const lab = (v: number) => (Math.abs(v) < 1e-9 ? '0' : major >= 1 ? v.toFixed(0) : v.toFixed(Math.max(0, -Math.floor(Math.log10(major))))) + ' u';
    c.font = `${10 * d}px ${MONO}`;
    c.fillStyle = 'rgba(160,178,210,0.42)';
    c.textBaseline = 'middle';
    c.textAlign = 'left';
    for (let y = Math.ceil(y0 / major) * major; y <= y1; y += major) {
      const sy = this.Y(y);
      if (sy < 80 * d || sy > this.H - 80 * d) continue;
      c.fillText(lab(y), 66 * d, sy);
    }
    c.textAlign = 'center';
    for (let x = Math.ceil(x0 / major) * major; x <= x1; x += major) {
      const sx = this.X(x);
      if (sx < 80 * d) continue;
      c.fillText(lab(x), sx, this.H - 10 * d);
    }
  }

  // ───────────────────────────────────────────── regions & B pattern
  private drawRegions(w: World, cam: Camera2D) {
    const c = this.ctx, d = this.dpr;
    const gapR = w.regions.find((r) => r.style === 'gap');
    for (const r of w.regions) {
      if (r.style === 'dees') {
        const R = r.x1 * this.k, cx = this.X(r.x0), cy = this.Y(r.y0);
        const g = gapR ? ((gapR.x1 - gapR.x0) / 2) * this.k : 0.35 * this.k;
        const del = Math.asin(Math.min(0.99, g / R));
        for (const side of [-1, 1]) {
          c.beginPath();
          if (side < 0) c.arc(cx, cy, R, Math.PI / 2 + del, (3 * Math.PI) / 2 - del);
          else c.arc(cx, cy, R, -Math.PI / 2 + del, Math.PI / 2 - del);
          c.closePath();
          const grd = c.createRadialGradient(cx, cy, 0, cx, cy, R);
          grd.addColorStop(0, 'rgba(210,140,80,0.03)');
          grd.addColorStop(1, 'rgba(230,150,80,0.10)');
          c.fillStyle = grd;
          c.fill();
          c.strokeStyle = 'rgba(240,175,110,0.6)';
          c.lineWidth = 1.6 * d;
          c.stroke();
          this.text(side < 0 ? 'D₁' : 'D₂', cx + side * R * 0.55, cy - R * 0.78, 'rgba(240,190,140,0.75)', 'center', 12);
        }
        if (r.label) this.text(r.label, cx, cy + R + 14 * d, 'rgba(200,185,255,0.8)', 'center');
      } else if (r.style === 'gap') {
        const f = r.omega > 0 ? Math.cos(r.omega * w.t + r.phase) : 1;
        const x0 = this.X(r.x0), x1 = this.X(r.x1);
        const sgn = Math.sign(r.ex * f) || 1;
        const a = 0.2 + 0.8 * Math.abs(f);
        c.fillStyle = `rgba(255,181,71,${0.04 + 0.1 * Math.abs(f)})`;
        c.fillRect(x0, this.Y(r.y1), x1 - x0, this.Y(r.y0) - this.Y(r.y1));
        const step = Math.max(0.9, 26 / this.k * d);
        for (let y = r.y0 + step / 2; y < r.y1; y += step) {
          const yy = this.Y(y);
          const xa = sgn > 0 ? x0 + 1 : x1 - 1, xb = sgn > 0 ? x1 - 1 : x0 + 1;
          this.arrow(xa, yy, xb, yy, `rgba(255,190,90,${a})`, 1.4 * d, Math.min(6 * d, Math.abs(x1 - x0) * 0.6));
        }
        const V = (r.ex * f * (r.x1 - r.x0));
        this.text(`V_gap = ${V >= 0 ? '+' : '−'}${Math.abs(V).toFixed(1)} V`, this.X((r.x0 + r.x1) / 2), this.Y(r.y1) - 12 * d, `rgba(255,200,120,${0.5 + 0.5 * Math.abs(f)})`, 'center');
      } else if (r.style === 'wien') {
        const x0 = this.X(r.x0), x1 = this.X(r.x1), yt = this.Y(r.y1), yb = this.Y(r.y0);
        c.fillStyle = 'rgba(255,190,90,0.05)';
        c.fillRect(x0, yt, x1 - x0, yb - yt);
        const up = r.ey > 0;
        // E points from + to −
        c.fillStyle = up ? 'rgba(80,140,255,0.85)' : 'rgba(255,80,70,0.85)';
        c.fillRect(x0, yt - 4 * d, x1 - x0, 4 * d);
        c.fillStyle = up ? 'rgba(255,80,70,0.85)' : 'rgba(80,140,255,0.85)';
        c.fillRect(x0, yb, x1 - x0, 4 * d);
        const step = Math.max(0.7, 30 / this.k * d);
        for (let x = r.x0 + step / 2; x < r.x1; x += step) {
          const xx = this.X(x);
          const ya = up ? yb - 3 * d : yt + 3 * d, yb2 = up ? yt + 3 * d : yb - 3 * d;
          this.arrow(xx, ya, xx, yb2, 'rgba(255,190,90,0.35)', 1 * d, 5 * d);
        }
        if (r.label) this.text(r.label, (x0 + x1) / 2, yt - 14 * d, 'rgba(255,205,140,0.85)', 'center');
      } else {
        const isC = r.shape === 'circle';
        c.beginPath();
        if (isC) c.arc(this.X(r.x0), this.Y(r.y0), r.x1 * this.k, 0, Math.PI * 2);
        else c.rect(this.X(r.x0), this.Y(r.y1), (r.x1 - r.x0) * this.k, (r.y1 - r.y0) * this.k);
        c.fillStyle = r.style === 'magnet' ? 'rgba(150,120,255,0.045)' : 'rgba(150,170,220,0.03)';
        c.fill();
        c.setLineDash([6 * d, 5 * d]);
        c.strokeStyle = r.style === 'magnet' ? 'rgba(170,145,255,0.45)' : 'rgba(170,190,230,0.35)';
        c.lineWidth = 1.2 * d;
        c.stroke();
        c.setLineDash([]);
        if (r.label) {
          const lx = isC ? this.X(r.x0) : this.X(r.x0) + 8 * d;
          const ly = isC ? this.Y(r.y0 + r.x1) - 12 * d : this.Y(r.y0) - 14 * d;
          this.text(r.label, lx, ly, 'rgba(200,185,255,0.85)', isC ? 'center' : 'left');
        }
      }
    }
    void cam;
  }

  private drawBzPattern(w: World, cam: Camera2D) {
    const hasB = w.extBz !== 0 || w.regions.some((r) => r.bz !== 0);
    if (!hasB) return;
    const c = this.ctx, d = this.dpr;
    const [x0, y0, x1, y1] = cam.bounds();
    const raw = 34 / cam.zoom;
    const p = Math.pow(10, Math.floor(Math.log10(raw)));
    const m = raw / p;
    const step = (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p * (m < 1.5 ? 1.5 : 1);
    let bmax = Math.abs(w.extBz);
    for (const r of w.regions) bmax = Math.max(bmax, Math.abs(r.bz + w.extBz));
    const dots = new Path2D(), crosses = new Path2D(), rings = new Path2D();
    const rr = 3.4 * d;
    let cnt = 0;
    for (let gx = Math.ceil(x0 / step) * step; gx <= x1 && cnt < 4000; gx += step)
      for (let gy = Math.ceil(y0 / step) * step; gy <= y1; gy += step) {
        let bz = w.extBz;
        for (const r of w.regions) {
          if (r.bz === 0) continue;
          let inside: boolean;
          if (r.shape === 'rect') inside = gx >= r.x0 && gx <= r.x1 && gy >= r.y0 && gy <= r.y1;
          else inside = (gx - r.x0) ** 2 + (gy - r.y0) ** 2 <= r.x1 * r.x1;
          if (inside) bz += r.bz;
        }
        if (Math.abs(bz) < 1e-9) continue;
        cnt++;
        const sx = this.X(gx), sy = this.Y(gy);
        rings.moveTo(sx + rr, sy);
        rings.arc(sx, sy, rr, 0, Math.PI * 2);
        if (bz > 0) {
          dots.moveTo(sx + 1.1 * d, sy);
          dots.arc(sx, sy, 1.1 * d, 0, Math.PI * 2);
        } else {
          const q = rr * 0.62;
          crosses.moveTo(sx - q, sy - q);
          crosses.lineTo(sx + q, sy + q);
          crosses.moveTo(sx + q, sy - q);
          crosses.lineTo(sx - q, sy + q);
        }
      }
    void bmax;
    c.strokeStyle = 'rgba(175,150,255,0.28)';
    c.lineWidth = 1 * d;
    c.stroke(rings);
    c.fillStyle = 'rgba(190,170,255,0.55)';
    c.fill(dots);
    c.strokeStyle = 'rgba(190,170,255,0.5)';
    c.stroke(crosses);
  }

  private drawBarriers(w: World) {
    const c = this.ctx, d = this.dpr;
    for (const b of w.barriers) {
      const x1 = this.X(b.x1), y1 = this.Y(b.y1), x2 = this.X(b.x2), y2 = this.Y(b.y2);
      c.lineCap = 'round';
      if (b.kind === 'metal') {
        c.strokeStyle = 'rgba(20,24,32,0.9)';
        c.lineWidth = 5 * d;
        c.beginPath();
        c.moveTo(x1, y1);
        c.lineTo(x2, y2);
        c.stroke();
        c.strokeStyle = 'rgba(150,162,182,0.85)';
        c.lineWidth = 2.4 * d;
        c.stroke();
      } else {
        const col = b.kind === 'screen' ? '#5cff8a' : '#b7c4ff';
        c.strokeStyle = rgba(col, 0.18);
        c.lineWidth = 7 * d;
        c.beginPath();
        c.moveTo(x1, y1);
        c.lineTo(x2, y2);
        c.stroke();
        c.strokeStyle = rgba(col, 0.7);
        c.lineWidth = 2 * d;
        c.stroke();
        if (b.label) {
          const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
          c.save();
          c.translate(mx, my);
          let ang = Math.atan2(y2 - y1, x2 - x1);
          if (ang > Math.PI / 2) ang -= Math.PI;
          if (ang < -Math.PI / 2) ang += Math.PI;
          c.rotate(ang);
          this.text(b.label, 0, -12 * d, rgba(col, 0.75), 'center');
          c.restore();
        }
        c.globalCompositeOperation = 'lighter';
        const n = b.hits.length;
        if (b.kind === 'screen') {
          const N = Math.min(n, 260);
          for (let i = n - N; i < n; i++) {
            const h = b.hits[i];
            const a = ((i - (n - N)) / N) ** 2;
            this.glow('#5cff8a', this.X(h.x), this.Y(h.y), 9 * d, 0.25 + 0.75 * a);
          }
        } else {
          const N = Math.min(n, 2500);
          for (let i = n - N; i < n; i++) {
            const h = b.hits[i];
            this.glow(h.color, this.X(h.x), this.Y(h.y), 5 * d, 0.55);
          }
        }
        c.globalCompositeOperation = 'source-over';
      }
    }
  }

  // ───────────────────────────────────────────── fields
  private drawVectors(w: World, cam: Camera2D, ui: Overlay) {
    const c = this.ctx, d = this.dpr;
    const sp = 42 * d;
    const f = this.f;
    const Es = ui.scales.Es * 2;
    c.lineCap = 'round';
    for (let sy = sp / 2; sy < this.H; sy += sp)
      for (let sx = sp / 2; sx < this.W; sx += sp) {
        const [x, y] = cam.toWorld(sx / d, sy / d);
        let skip = false;
        for (const q of w.charges) if ((q.x - x) ** 2 + (q.y - y) ** 2 < (chargeRadius(q.q) * 1.8) ** 2) skip = true;
        if (skip) continue;
        w.fieldAt(x, y, 0, w.t, f, 0.05, null, true);
        const m = Math.hypot(f[0], f[1]);
        if (m < 1e-9) continue;
        const s = Math.tanh(m / Es);
        const L = (6 + 18 * s) * d;
        const ux = f[0] / m, uy = -f[1] / m;
        const a = 0.25 + 0.6 * s;
        const col = `rgba(${Math.round(140 + 115 * s)},${Math.round(200 - 40 * s)},${Math.round(255 - 150 * s)},${a})`;
        this.arrow(sx - ux * L * 0.5, sy - uy * L * 0.5, sx + ux * L * 0.5, sy + uy * L * 0.5, col, 1.2 * d, 4.5 * d);
      }
  }

  private drawFieldLines(ui: Overlay) {
    const c = this.ctx, d = this.dpr;
    if (!ui.lines.length) return;
    const path = new Path2D();
    const heads = new Path2D();
    const spacing = 230 * d;
    for (const L of ui.lines) {
      const p = L.pts;
      let px = this.X(p[0]), py = this.Y(p[1]);
      path.moveTo(px, py);
      // screen length for arrow placement
      let total = 0;
      for (let i = 1; i < L.n; i++) {
        const x = this.X(p[i * 2]), y = this.Y(p[i * 2 + 1]);
        total += Math.hypot(x - px, y - py);
        px = x;
        py = y;
      }
      px = this.X(p[0]);
      py = this.Y(p[1]);
      const nArr = total < 50 * d ? 0 : Math.max(1, Math.floor(total / spacing));
      const first = (total - (nArr - 1) * spacing) / 2;
      let next = nArr > 0 ? first : Infinity;
      let acc = 0;
      for (let i = 1; i < L.n; i++) {
        const x = this.X(p[i * 2]), y = this.Y(p[i * 2 + 1]);
        const seg = Math.hypot(x - px, y - py);
        while (acc + seg >= next && seg > 0) {
          const t = (next - acc) / seg;
          const hx = px + (x - px) * t, hy = py + (y - py) * t;
          this.addHead(heads, hx, hy, (x - px) / seg, (y - py) / seg, 5 * d);
          next += spacing;
        }
        acc += seg;
        path.lineTo(x, y);
        px = x;
        py = y;
      }
    }
    c.lineJoin = 'round';
    c.lineCap = 'round';
    c.strokeStyle = ui.flow ? 'rgba(215,228,255,0.30)' : 'rgba(225,235,255,0.55)';
    c.lineWidth = 1.15 * d;
    c.stroke(path);
    if (ui.flow) {
      c.globalCompositeOperation = 'lighter';
      c.setLineDash([5 * d, 17 * d]);
      c.lineDashOffset = -ui.time * 38 * d;
      c.strokeStyle = 'rgba(255,255,255,0.55)';
      c.lineWidth = 1.7 * d;
      c.stroke(path);
      c.setLineDash([]);
      c.globalCompositeOperation = 'source-over';
    }
    c.fillStyle = 'rgba(235,242,255,0.8)';
    c.fill(heads);
  }
  private addHead(p: Path2D, x: number, y: number, ux: number, uy: number, s: number) {
    const px = -uy, py = ux;
    p.moveTo(x + ux * s, y + uy * s);
    p.lineTo(x - ux * s * 0.7 + px * s * 0.6, y - uy * s * 0.7 + py * s * 0.6);
    p.lineTo(x - ux * s * 0.35, y - uy * s * 0.35);
    p.lineTo(x - ux * s * 0.7 - px * s * 0.6, y - uy * s * 0.7 - py * s * 0.6);
    p.closePath();
  }

  private drawBArrows(w: World, cam: Camera2D, ui: Overlay) {
    if (!w.wires.length || !(ui.scales.dA > 0)) return;
    const c = this.ctx, d = this.dpr;
    const heads = new Path2D();
    const [x0, y0, x1, y1] = cam.bounds();
    const dA = ui.scales.dA;
    const f = this.f;
    for (const wi of w.wires) {
      for (const ang of [Math.PI / 2, -Math.PI / 2, Math.PI * 0.18, Math.PI * 1.18]) {
        const ux = Math.cos(ang), uy = Math.sin(ang);
        let r = 0.45;
        let prev = Math.floor(w.azAt(wi.x + ux * r, wi.y + uy * r) / dA);
        let placed = 0;
        let lastR = -1;
        while (r < 40 && placed < 8) {
          r += 0.04;
          const x = wi.x + ux * r, y = wi.y + uy * r;
          if (x < x0 || x > x1 || y < y0 || y > y1) break;
          const lvl = Math.floor(w.azAt(x, y) / dA);
          if (lvl !== prev) {
            prev = lvl;
            if (lastR > 0 && (r - lastR) * this.k < 28 * d) continue;
            lastR = r;
            w.fieldAt(x, y, 0, w.t, f, 0.05, null, false);
            const m = Math.hypot(f[3], f[4]);
            if (m < 1e-9) continue;
            this.addHead(heads, this.X(x), this.Y(y), f[3] / m, -f[4] / m, 5 * d);
            placed++;
          }
        }
      }
    }
    c.fillStyle = 'rgba(110,255,190,0.85)';
    c.fill(heads);
  }

  // ───────────────────────────────────────────── gauss loop
  private drawGauss(w: World, ui: Overlay) {
    const g = ui.gauss!;
    const c = this.ctx, d = this.dpr;
    const path = new Path2D();
    for (let i = 0; i < g.n; i++) {
      const x = this.X(g.curve[i * 2]), y = this.Y(g.curve[i * 2 + 1]);
      if (i === 0) path.moveTo(x, y);
      else path.lineTo(x, y);
    }
    path.closePath();
    c.fillStyle = rgba(ui.accent, 0.06);
    c.fill(path);
    // flux arrows along the outward normal
    let area = 0;
    for (let i = 0, j = g.n - 1; i < g.n; j = i++) area += g.curve[j * 2] * g.curve[i * 2 + 1] - g.curve[i * 2] * g.curve[j * 2 + 1];
    const sgn = area >= 0 ? 1 : -1;
    const f = new Float64Array(2);
    const M = 36;
    const vals: number[] = [];
    const geo: number[] = [];
    for (let k = 0; k < M; k++) {
      const i = Math.floor((k / M) * g.n);
      const j = (i + 1) % g.n;
      const x = g.curve[i * 2], y = g.curve[i * 2 + 1];
      const tx = g.curve[j * 2] - x, ty = g.curve[j * 2 + 1] - y;
      const tl = Math.hypot(tx, ty) || 1;
      const nx = (sgn * ty) / tl, ny = (-sgn * tx) / tl;
      w.field2D(x, y, f);
      vals.push(f[0] * nx + f[1] * ny);
      geo.push(x, y, nx, ny);
    }
    const vmax = Math.max(1e-9, ...vals.map(Math.abs));
    for (let k = 0; k < M; k++) {
      const v = vals[k];
      const s = Math.sign(v) * Math.sqrt(Math.abs(v) / vmax);
      const x = this.X(geo[k * 4]), y = this.Y(geo[k * 4 + 1]);
      const nx = geo[k * 4 + 2], ny = -geo[k * 4 + 3];
      const L = s * 30 * d;
      const col = v >= 0 ? 'rgba(255,120,90,0.85)' : 'rgba(110,170,255,0.85)';
      if (Math.abs(L) > 2 * d) this.arrow(x, y, x + nx * L, y + ny * L, col, 1.5 * d, 5 * d);
    }
    c.setLineDash([8 * d, 6 * d]);
    c.lineDashOffset = -ui.time * 12 * d;
    c.strokeStyle = rgba(ui.accent, 0.9);
    c.lineWidth = 2 * d;
    c.stroke(path);
    c.setLineDash([]);
    for (let i = 0; i < g.handles.length / 2; i++) {
      const x = this.X(g.handles[i * 2]), y = this.Y(g.handles[i * 2 + 1]);
      c.beginPath();
      c.arc(x, y, 4.5 * d, 0, Math.PI * 2);
      c.fillStyle = BG;
      c.fill();
      c.strokeStyle = ui.accent;
      c.lineWidth = 1.6 * d;
      c.stroke();
    }
    // label
    let topI = 0;
    for (let i = 0; i < g.n; i++) if (g.curve[i * 2 + 1] > g.curve[topI * 2 + 1]) topI = i;
    const lx = this.X(g.curve[topI * 2]), ly = this.Y(g.curve[topI * 2 + 1]) - 16 * d;
    this.text(`Φ = ${fmt(g.flux, 4)}   Q_enc/ε₀ = ${fmt(4 * Math.PI * g.qEnc, 4)}`, lx, ly, ui.accent, 'center', 11);
  }

  // ───────────────────────────────────────────── trails & bodies
  private drawTrails(w: World, ui: Overlay) {
    const c = this.ctx, d = this.dpr;
    c.globalCompositeOperation = 'lighter';
    c.lineJoin = 'round';
    c.lineCap = 'round';
    for (const p of w.particles) this.trail(p.trail.buf, p.trail.cap, p.trail.head, p.trail.len, p.sp.color, p.id === ui.focusId ? 1 : 0.8, p.x, p.y);
    for (const q of w.charges) if (q.trail && q.trail.len > 1) this.trail(q.trail.buf, q.trail.cap, q.trail.head, q.trail.len, q.q > 0 ? '#ff7a5c' : '#5ca8ff', 0.5, q.x, q.y);
    c.globalCompositeOperation = 'source-over';
    void d;
  }
  private trail(buf: Float32Array, cap: number, head: number, len: number, color: string, alpha: number, hx: number, hy: number) {
    if (len < 2) return;
    const c = this.ctx, d = this.dpr;
    const CH = Math.min(10, Math.max(1, Math.floor(len / 6)));
    const start = (head - len + cap * 2) % cap;
    const [r, g, b] = hexToRgb(color);
    for (let pass = 0; pass < 2; pass++) {
      c.lineWidth = pass === 0 ? 5 * d : 1.5 * d;
      for (let ch = 0; ch < CH; ch++) {
        const i0 = Math.floor((ch * (len - 1)) / CH), i1 = Math.floor(((ch + 1) * (len - 1)) / CH);
        const fa = (ch + 1) / CH;
        const a = alpha * fa * fa * (pass === 0 ? 0.16 : 0.9);
        c.strokeStyle = `rgba(${r},${g},${b},${a})`;
        c.beginPath();
        for (let i = i0; i <= i1; i++) {
          const j = ((start + i) % cap) * 2;
          const x = this.X(buf[j]), y = this.Y(buf[j + 1]);
          if (i === i0) c.moveTo(x, y);
          else c.lineTo(x, y);
        }
        if (ch === CH - 1) c.lineTo(this.X(hx), this.Y(hy));
        c.stroke();
      }
    }
  }

  private drawDiscs(w: World) {
    const c = this.ctx, d = this.dpr;
    for (const disc of w.discs) {
      const x = this.X(disc.x), y = this.Y(disc.y), R = disc.R * this.k;
      const col = disc.rho < 0 ? '90,150,255' : '255,110,90';
      const grd = c.createRadialGradient(x, y, 0, x, y, R);
      grd.addColorStop(0, `rgba(${col},0.05)`);
      grd.addColorStop(1, `rgba(${col},0.12)`);
      c.fillStyle = grd;
      c.beginPath();
      c.arc(x, y, R, 0, Math.PI * 2);
      c.fill();
      c.setLineDash([3 * d, 6 * d]);
      c.strokeStyle = `rgba(${col},0.45)`;
      c.lineWidth = 1.2 * d;
      c.stroke();
      c.setLineDash([]);
      this.text(`neutralising background  ρ = ${fmt(disc.rho, 3)} e/u³`, x, y + R + 12 * d, `rgba(${col},0.8)`, 'center');
    }
  }

  private drawStrips(w: World, ui: Overlay) {
    const c = this.ctx, d = this.dpr;
    c.lineCap = 'round';
    for (const s of w.strips) {
      const pos = s.sigma >= 0;
      const col = pos ? '#ff4b3e' : '#3e8bff';
      const x1 = this.X(s.x1), y1 = this.Y(s.y1), x2 = this.X(s.x2), y2 = this.Y(s.y2);
      c.globalCompositeOperation = 'lighter';
      c.strokeStyle = rgba(col, 0.18);
      c.lineWidth = 16 * d;
      c.beginPath();
      c.moveTo(x1, y1);
      c.lineTo(x2, y2);
      c.stroke();
      c.globalCompositeOperation = 'source-over';
      c.strokeStyle = pos ? '#c9302a' : '#2a5fc9';
      c.lineWidth = 6 * d;
      c.stroke();
      c.strokeStyle = pos ? '#ff8a7a' : '#8ab8ff';
      c.lineWidth = 2 * d;
      c.stroke();
      // sign glyphs
      const L = Math.hypot(x2 - x1, y2 - y1);
      const n = Math.max(1, Math.floor(L / (26 * d)));
      const ux = (x2 - x1) / L, uy = (y2 - y1) / L;
      c.strokeStyle = 'rgba(255,255,255,0.9)';
      c.lineWidth = 1.4 * d;
      c.beginPath();
      for (let i = 0; i < n; i++) {
        const t = (i + 0.5) / n;
        const x = x1 + (x2 - x1) * t, y = y1 + (y2 - y1) * t;
        const q = 2.4 * d;
        c.moveTo(x - ux * q, y - uy * q);
        c.lineTo(x + ux * q, y + uy * q);
        if (pos) {
          c.moveTo(x + uy * q, y - ux * q);
          c.lineTo(x - uy * q, y + ux * q);
        }
      }
      c.stroke();
      if (s.id === ui.selectedId || s.id === ui.hoverId) {
        c.setLineDash([4 * d, 4 * d]);
        c.strokeStyle = s.id === ui.selectedId ? ui.accent : 'rgba(255,255,255,0.5)';
        c.lineWidth = 1.2 * d;
        c.beginPath();
        c.moveTo(x1, y1);
        c.lineTo(x2, y2);
        c.stroke();
        c.setLineDash([]);
        for (const [hx, hy] of [[x1, y1], [x2, y2]]) {
          c.beginPath();
          c.arc(hx, hy, 4 * d, 0, Math.PI * 2);
          c.strokeStyle = ui.accent;
          c.stroke();
        }
        this.text(`σ = ${s.sigma >= 0 ? '+' : '−'}${Math.abs(s.sigma).toFixed(2)}`, (x1 + x2) / 2, (y1 + y2) / 2 - 16 * d, 'rgba(230,235,245,0.9)', 'center');
      }
    }
  }

  private drawWires(w: World, ui: Overlay) {
    const c = this.ctx, d = this.dpr;
    for (const wi of w.wires) {
      const x = this.X(wi.x), y = this.Y(wi.y);
      const R = Math.max(7 * d, 0.3 * this.k);
      c.globalCompositeOperation = 'lighter';
      this.glow('#3dffb0', x, y, R * 3.2, 0.5);
      c.globalCompositeOperation = 'source-over';
      const grd = c.createRadialGradient(x - R * 0.3, y - R * 0.3, R * 0.1, x, y, R);
      grd.addColorStop(0, '#ffd2a0');
      grd.addColorStop(0.6, '#c87a3a');
      grd.addColorStop(1, '#6b3815');
      c.fillStyle = grd;
      c.beginPath();
      c.arc(x, y, R, 0, Math.PI * 2);
      c.fill();
      c.strokeStyle = 'rgba(255,220,180,0.8)';
      c.lineWidth = 1.2 * d;
      c.stroke();
      c.fillStyle = '#1a0d05';
      c.strokeStyle = '#1a0d05';
      if (wi.I >= 0) {
        c.beginPath();
        c.arc(x, y, R * 0.28, 0, Math.PI * 2);
        c.fill();
      } else {
        const q = R * 0.5;
        c.lineWidth = 2 * d;
        c.beginPath();
        c.moveTo(x - q, y - q);
        c.lineTo(x + q, y + q);
        c.moveTo(x + q, y - q);
        c.lineTo(x - q, y + q);
        c.stroke();
      }
      if (wi.id === ui.selectedId || wi.id === ui.hoverId) {
        c.setLineDash([3 * d, 3 * d]);
        c.strokeStyle = wi.id === ui.selectedId ? ui.accent : 'rgba(255,255,255,0.6)';
        c.lineWidth = 1.4 * d;
        c.beginPath();
        c.arc(x, y, R + 5 * d, 0, Math.PI * 2);
        c.stroke();
        c.setLineDash([]);
      }
      this.text(`I = ${wi.I >= 0 ? '' : '−'}${Math.abs(wi.I).toFixed(1)} ${wi.I >= 0 ? '⊙' : '⊗'}`, x, y + R + 12 * d, 'rgba(150,255,205,0.85)', 'center');
    }
  }

  private drawCharges(w: World, ui: Overlay) {
    const c = this.ctx, d = this.dpr;
    const labels = w.charges.length <= 14;
    c.globalCompositeOperation = 'lighter';
    for (const q of w.charges) {
      const R = Math.max(6 * d, chargeRadius(q.q) * this.k);
      this.glow(q.q >= 0 ? '#ff4a30' : '#3a7dff', this.X(q.x), this.Y(q.y), R * 3.6, 0.85);
    }
    c.globalCompositeOperation = 'source-over';
    for (const q of w.charges) this.chargeBody(q, ui, labels);
    void d;
  }
  private chargeBody(q: Charge, ui: Overlay, label: boolean) {
    const c = this.ctx, d = this.dpr;
    const x = this.X(q.x), y = this.Y(q.y);
    const R = Math.max(6 * d, chargeRadius(q.q) * this.k);
    const pos = q.q >= 0;
    const grd = c.createRadialGradient(x - R * 0.35, y - R * 0.35, R * 0.05, x, y, R);
    if (pos) {
      grd.addColorStop(0, '#ffe2d6');
      grd.addColorStop(0.45, '#ff4d3a');
      grd.addColorStop(1, '#8a0f18');
    } else {
      grd.addColorStop(0, '#dcefff');
      grd.addColorStop(0.45, '#3b86ff');
      grd.addColorStop(1, '#0c2a85');
    }
    c.fillStyle = grd;
    c.beginPath();
    c.arc(x, y, R, 0, Math.PI * 2);
    c.fill();
    if (q.fixed) {
      c.strokeStyle = 'rgba(255,255,255,0.28)';
      c.lineWidth = 1 * d;
      c.beginPath();
      c.arc(x, y, R + 2.5 * d, 0, Math.PI * 2);
      c.stroke();
    }
    const g = R * 0.5;
    c.strokeStyle = 'rgba(255,255,255,0.95)';
    c.lineWidth = Math.max(1.4 * d, R * 0.16);
    c.lineCap = 'round';
    c.beginPath();
    c.moveTo(x - g, y);
    c.lineTo(x + g, y);
    if (pos) {
      c.moveTo(x, y - g);
      c.lineTo(x, y + g);
    }
    c.stroke();
    if (q.id === ui.selectedId || q.id === ui.hoverId) {
      c.setLineDash([3 * d, 3 * d]);
      c.lineDashOffset = -ui.time * 10 * d;
      c.strokeStyle = q.id === ui.selectedId ? ui.accent : 'rgba(255,255,255,0.6)';
      c.lineWidth = 1.4 * d;
      c.beginPath();
      c.arc(x, y, R + 6 * d, 0, Math.PI * 2);
      c.stroke();
      c.setLineDash([]);
    }
    if (label || q.id === ui.selectedId || q.id === ui.hoverId) {
      const s = `${pos ? '+' : '−'}${Math.abs(q.q) % 1 === 0 ? Math.abs(q.q).toFixed(0) : Math.abs(q.q).toFixed(1)} e${q.fixed ? '' : ' · free'}`;
      this.text(q.label ? `${q.label}  ${s}` : s, x + R + 6 * d, y - R - 4 * d, pos ? 'rgba(255,190,175,0.9)' : 'rgba(175,210,255,0.9)');
    }
  }

  private drawEmitters(w: World) {
    const c = this.ctx, d = this.dpr;
    for (const em of w.emitters) {
      if (!em.visible) continue;
      const sp = SPECIES[em.species[0]] ?? SPECIES.proton;
      const x = this.X(em.x), y = this.Y(em.y);
      c.save();
      c.translate(x, y);
      c.rotate(-em.dir);
      const len = Math.max(26 * d, 1.1 * this.k);
      const hh = Math.max(5 * d, (em.spread + 0.18) * this.k);
      const grd = c.createLinearGradient(0, -hh, 0, hh);
      grd.addColorStop(0, '#3a4252');
      grd.addColorStop(0.5, '#8d97a8');
      grd.addColorStop(1, '#2a303b');
      c.fillStyle = grd;
      c.beginPath();
      c.roundRect(-len, -hh, len, 2 * hh, 3 * d);
      c.fill();
      c.strokeStyle = 'rgba(200,210,225,0.5)';
      c.lineWidth = 1 * d;
      c.stroke();
      c.fillStyle = rgba(sp.color, 0.9);
      c.fillRect(-3 * d, -hh + 2 * d, 3 * d, 2 * hh - 4 * d);
      c.restore();
      c.globalCompositeOperation = 'lighter';
      this.glow(sp.color, x, y, 10 * d, 0.6);
      c.globalCompositeOperation = 'source-over';
      if (em.label) this.text(em.label, x - Math.cos(em.dir) * len, y + Math.max(hh, 6 * d) + 13 * d, rgba(sp.color, 0.85), 'left');
    }
  }

  private drawParticles(w: World, ui: Overlay) {
    const c = this.ctx, d = this.dpr;
    c.globalCompositeOperation = 'lighter';
    for (const p of w.particles) {
      const x = this.X(p.x), y = this.Y(p.y);
      const zf = 1 / (1 + Math.abs(p.z) * 0.15);
      this.glow(p.sp.color, x, y, 11 * d * zf, 0.9);
      c.fillStyle = 'rgba(255,255,255,0.95)';
      c.beginPath();
      c.arc(x, y, 1.9 * d * zf, 0, Math.PI * 2);
      c.fill();
    }
    c.globalCompositeOperation = 'source-over';
    const fp = w.particles.find((p: Particle) => p.id === ui.focusId);
    if (fp) {
      const x = this.X(fp.x), y = this.Y(fp.y);
      c.strokeStyle = rgba(fp.sp.color, 0.8);
      c.lineWidth = 1.2 * d;
      c.setLineDash([2 * d, 3 * d]);
      c.beginPath();
      c.arc(x, y, 9 * d, 0, Math.PI * 2);
      c.stroke();
      c.setLineDash([]);
      if (Math.abs(fp.z) > 0.05) this.text(`z = ${fp.z.toFixed(2)}`, x + 12 * d, y - 10 * d, rgba(fp.sp.color, 0.9));
    }
  }

  private drawForces(w: World) {
    const d = this.dpr;
    let fmax = 0;
    for (const q of w.charges) fmax = Math.max(fmax, Math.hypot(q.fx, q.fy));
    if (fmax > 0 && w.charges.length <= 40)
      for (const q of w.charges) {
        const F = Math.hypot(q.fx, q.fy);
        if (F < fmax * 1e-3) continue;
        const s = Math.sqrt(F / fmax);
        const R = Math.max(6 * d, chargeRadius(q.q) * this.k);
        const L = R + 8 * d + 46 * d * s;
        const ux = q.fx / F, uy = -q.fy / F;
        const x = this.X(q.x), y = this.Y(q.y);
        this.arrow(x + ux * R, y + uy * R, x + ux * L, y + uy * L, 'rgba(255,214,102,0.9)', 2 * d, 7 * d);
      }
    let wmax = 0;
    for (const wi of w.wires) wmax = Math.max(wmax, Math.hypot(wi.fx, wi.fy));
    if (wmax > 0)
      for (const wi of w.wires) {
        const F = Math.hypot(wi.fx, wi.fy);
        if (F < wmax * 1e-3) continue;
        const s = Math.sqrt(F / wmax);
        const ux = wi.fx / F, uy = -wi.fy / F;
        const x = this.X(wi.x), y = this.Y(wi.y);
        const R = Math.max(7 * d, 0.3 * this.k);
        const L = R + 10 * d + 50 * d * s;
        this.arrow(x + ux * (R + 4 * d), y + uy * (R + 4 * d), x + ux * L, y + uy * L, 'rgba(255,214,102,0.95)', 2.2 * d, 8 * d);
        this.text(`F/L = ${fmt(F, 4)} N/m`, x, y + R + 27 * d, 'rgba(255,220,130,0.95)', 'center');
      }
  }

  private drawFlashes(ui: Overlay) {
    const c = this.ctx, d = this.dpr;
    c.globalCompositeOperation = 'lighter';
    for (const f of ui.flashes) {
      const a = (ui.time - f.t0) / 0.6;
      if (a < 0 || a > 1) continue;
      const x = this.X(f.x), y = this.Y(f.y);
      this.glow(f.color, x, y, (8 + 26 * a) * d, (1 - a) * 0.9);
      c.strokeStyle = rgba(f.color, (1 - a) * 0.7);
      c.lineWidth = 1.5 * d;
      c.beginPath();
      c.arc(x, y, (4 + 20 * a) * d, 0, Math.PI * 2);
      c.stroke();
    }
    c.globalCompositeOperation = 'source-over';
  }

  // ───────────────────────────────────────────── tool previews & probe
  private drawTools(w: World, ui: Overlay) {
    const c = this.ctx, d = this.dpr;
    if (ui.sling) {
      const s = ui.sling;
      const sp = SPECIES[s.sp] ?? SPECIES.proton;
      if (s.n > 1) {
        c.setLineDash([4 * d, 5 * d]);
        c.strokeStyle = rgba(sp.color, 0.75);
        c.lineWidth = 1.4 * d;
        c.beginPath();
        for (let i = 0; i < s.n; i++) {
          const x = this.X(s.preview[i * 2]), y = this.Y(s.preview[i * 2 + 1]);
          if (i === 0) c.moveTo(x, y);
          else c.lineTo(x, y);
        }
        c.stroke();
        c.setLineDash([]);
      }
      const x0 = this.X(s.x0), y0 = this.Y(s.y0), x1 = this.X(s.x1), y1 = this.Y(s.y1);
      this.arrow(x0, y0, x1, y1, rgba(sp.color, 0.95), 2 * d, 9 * d);
      c.globalCompositeOperation = 'lighter';
      this.glow(sp.color, x0, y0, 12 * d, 1);
      c.globalCompositeOperation = 'source-over';
      this.text(`${sp.symbol}  U = ${fmt(s.U, 3)} V   v = ${fmt(s.v, 3)} u/s   KE = ${fmt(Math.abs(sp.q) * s.U, 3)} eV`, x1 + 12 * d, y1 - 12 * d, rgba(sp.color, 1));
    }
    if (ui.plate) {
      const p = ui.plate;
      const col = p.sigma >= 0 ? '#ff5a4a' : '#4a8cff';
      c.strokeStyle = rgba(col, 0.8);
      c.lineWidth = 6 * d;
      c.lineCap = 'round';
      c.beginPath();
      c.moveTo(this.X(p.x0), this.Y(p.y0));
      c.lineTo(this.X(p.x1), this.Y(p.y1));
      c.stroke();
      const L = Math.hypot(p.x1 - p.x0, p.y1 - p.y0);
      this.text(`plate  L = ${L.toFixed(2)} u   σ = ${p.sigma >= 0 ? '+' : '−'}${Math.abs(p.sigma).toFixed(2)}`, this.X(p.x1) + 12 * d, this.Y(p.y1) - 10 * d, rgba(col, 1));
    }
    if (ui.dipole) {
      const p = ui.dipole;
      c.globalAlpha = 0.7;
      for (const [x, y, s] of [[p.x0, p.y0, 1], [p.x1, p.y1, -1]] as const) {
        c.beginPath();
        c.arc(this.X(x), this.Y(y), Math.max(6 * d, chargeRadius(p.q) * this.k), 0, Math.PI * 2);
        c.fillStyle = s > 0 ? '#ff4d3a' : '#3b86ff';
        c.fill();
      }
      c.globalAlpha = 1;
      c.setLineDash([4 * d, 4 * d]);
      c.strokeStyle = 'rgba(255,255,255,0.5)';
      c.lineWidth = 1 * d;
      c.beginPath();
      c.moveTo(this.X(p.x0), this.Y(p.y0));
      c.lineTo(this.X(p.x1), this.Y(p.y1));
      c.stroke();
      c.setLineDash([]);
      const L = Math.hypot(p.x1 - p.x0, p.y1 - p.y0);
      this.text(`dipole  p = q·d = ${fmt(p.q * L, 3)} e·u`, this.X(p.x1) + 14 * d, this.Y(p.y1) - 12 * d);
    }
    if (ui.eraser) {
      c.strokeStyle = 'rgba(255,120,120,0.7)';
      c.lineWidth = 1.2 * d;
      c.setLineDash([3 * d, 3 * d]);
      c.beginPath();
      c.arc(this.X(ui.eraser.x), this.Y(ui.eraser.y), ui.eraser.r * this.k, 0, Math.PI * 2);
      c.stroke();
      c.setLineDash([]);
    }
    void w;
  }

  private drawProbe(w: World, x: number, y: number, ui: Overlay, pinned: boolean) {
    const c = this.ctx, d = this.dpr;
    const f = this.f;
    w.fieldAt(x, y, 0, w.t, f, 0.02, null, true);
    const V = w.potential(x, y, 0, 0.02);
    const Em = Math.hypot(f[0], f[1]);
    const Bp = Math.hypot(f[3], f[4]);
    const sx = this.X(x), sy = this.Y(y);
    c.strokeStyle = pinned ? ui.accent : 'rgba(255,255,255,0.75)';
    c.lineWidth = 1.2 * d;
    c.beginPath();
    c.arc(sx, sy, 6 * d, 0, Math.PI * 2);
    c.moveTo(sx - 11 * d, sy);
    c.lineTo(sx - 3 * d, sy);
    c.moveTo(sx + 3 * d, sy);
    c.lineTo(sx + 11 * d, sy);
    c.moveTo(sx, sy - 11 * d);
    c.lineTo(sx, sy - 3 * d);
    c.moveTo(sx, sy + 3 * d);
    c.lineTo(sx, sy + 11 * d);
    c.stroke();
    if (Em > 1e-9) {
      const L = (14 + 44 * Math.tanh(Em / (ui.scales.Es * 2))) * d;
      this.arrow(sx, sy, sx + (f[0] / Em) * L, sy - (f[1] / Em) * L, '#ffd166', 2 * d, 8 * d);
    }
    if (Bp > 1e-9) {
      const L = (12 + 34 * Math.tanh(Bp / (ui.scales.Bs * 2))) * d;
      this.arrow(sx, sy, sx + (f[3] / Bp) * L, sy - (f[4] / Bp) * L, '#5dffb5', 1.6 * d, 7 * d);
    }
    const ang = (Math.atan2(f[1], f[0]) * 180) / Math.PI;
    const lines = [
      `|E| = ${fmt(Em, 4)} V/u  ∠ ${ang.toFixed(0)}°`,
      `E = (${fmt(f[0], 3)}, ${fmt(f[1], 3)})`,
      `V = ${fmt(V, 4)} V`,
      `B∥ = ${fmt(Bp, 3)} T   Bz = ${fmt(f[5], 3)} T`,
    ];
    const bx = sx + 16 * d, by = sy + 14 * d;
    c.font = `${10.5 * d}px ${MONO}`;
    const wBox = Math.max(...lines.map((s) => c.measureText(s).width)) + 14 * d;
    const hBox = lines.length * 14 * d + 8 * d;
    const bx2 = bx + wBox > this.W ? sx - 16 * d - wBox : bx;
    const by2 = by + hBox > this.H ? sy - 14 * d - hBox : by;
    c.fillStyle = 'rgba(8,11,18,0.82)';
    c.strokeStyle = pinned ? rgba(ui.accent, 0.6) : 'rgba(150,170,210,0.3)';
    c.lineWidth = 1 * d;
    c.beginPath();
    c.roundRect(bx2, by2, wBox, hBox, 5 * d);
    c.fill();
    c.stroke();
    c.textAlign = 'left';
    c.textBaseline = 'middle';
    lines.forEach((s, i) => {
      c.fillStyle = i === 0 ? '#ffd98a' : i === 3 ? '#8affc8' : 'rgba(220,230,245,0.9)';
      c.fillText(s, bx2 + 7 * d, by2 + 11 * d + i * 14 * d);
    });
  }
}

// ───────────────────────────────────────────── CPU fallback map
const LUT = colormap('diverging');
export function renderCpuMap(target: HTMLCanvasElement, w: World, cam: Camera2D, scales: MapScales, levels: number, showMap: boolean, showContours: boolean) {
  const W = Math.max(2, Math.floor(cam.width / 4)), H = Math.max(2, Math.floor(cam.height / 4));
  if (target.width !== W || target.height !== H) {
    target.width = W;
    target.height = H;
  }
  const g = target.getContext('2d')!;
  const img = g.createImageData(W, H);
  const U = new Float32Array(W * H);
  for (let j = 0; j < H; j++)
    for (let i = 0; i < W; i++) {
      const [x, y] = cam.toWorld((i + 0.5) * 4, (j + 0.5) * 4);
      const V = w.potential(x, y, 0, 0.15);
      U[j * W + i] = scales.lin ? V / scales.Vs : Math.asinh(V / scales.Vs);
    }
  for (let j = 0; j < H; j++)
    for (let i = 0; i < W; i++) {
      const u = U[j * W + i];
      const t = Math.max(-1, Math.min(1, u / scales.Umax));
      const li = Math.round((t * 0.5 + 0.5) * 255);
      let r = 5, gg = 7, b = 11;
      if (showMap) {
        r = LUT[li * 3];
        gg = LUT[li * 3 + 1];
        b = LUT[li * 3 + 2];
      }
      if (showContours && i > 0 && j > 0) {
        const c0 = (u * levels) / scales.Umax;
        const c1 = (U[j * W + i - 1] * levels) / scales.Umax, c2 = (U[(j - 1) * W + i] * levels) / scales.Umax;
        if (Math.floor(c0) !== Math.floor(c1) || Math.floor(c0) !== Math.floor(c2)) {
          r = r * 0.5 + 110;
          gg = gg * 0.5 + 115;
          b = b * 0.5 + 125;
        }
      }
      const k = (j * W + i) * 4;
      img.data[k] = r;
      img.data[k + 1] = gg;
      img.data[k + 2] = b;
      img.data[k + 3] = 255;
    }
  g.putImageData(img, 0, 0);
}
