/**
 * Drawing primitives for the Oscillators & Chaos lab. Everything is drawn in CSS
 * pixels (the caller sets ctx.setTransform(dpr, 0, 0, dpr, 0, 0)).
 */
export type RGB = [number, number, number];

export const MONO = '"JetBrains Mono", ui-monospace, monospace';
export const SANS = 'Inter, system-ui, sans-serif';

export const rgba = (c: RGB, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
/** f < 1 darkens toward black, f > 1 lightens toward white */
export function shade(c: RGB, f: number): RGB {
  if (f <= 1) return [c[0] * f, c[1] * f, c[2] * f];
  const t = Math.min(1, f - 1);
  return [c[0] + (255 - c[0]) * t, c[1] + (255 - c[1]) * t, c[2] + (255 - c[2]) * t];
}
export function hexRGB(hex: string): RGB {
  const h = hex.trim().replace('#', '');
  if (h.length === 3) return [parseInt(h[0] + h[0], 16), parseInt(h[1] + h[1], 16), parseInt(h[2] + h[2], 16)];
  const n = parseInt(h.slice(0, 6), 16);
  if (!Number.isFinite(n)) return [74, 222, 128];
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
/** fast hsl → css (h in turns) */
export function hslCss(h: number, s: number, l: number, a = 1) {
  return `hsla(${(((h % 1) + 1) % 1) * 360},${s * 100}%,${l * 100}%,${a})`;
}

export const METAL = {
  steel: [150, 170, 200] as RGB,
  chrome: [200, 210, 225] as RGB,
  brass: [214, 168, 82] as RGB,
  copper: [214, 120, 80] as RGB,
  gold: [240, 196, 90] as RGB,
  cobalt: [90, 140, 240] as RGB,
  jade: [70, 210, 140] as RGB,
  rose: [236, 110, 140] as RGB,
  violet: [160, 120, 240] as RGB,
};

// ─────────────────────────────────────────────────────────────── metallic spheres

const spriteCache = new Map<string, HTMLCanvasElement>();
const SPR = 128;

function ballSprite(c: RGB): HTMLCanvasElement {
  const key = `${c[0] | 0},${c[1] | 0},${c[2] | 0}`;
  let s = spriteCache.get(key);
  if (s) return s;
  s = document.createElement('canvas');
  s.width = s.height = SPR;
  const g = s.getContext('2d')!;
  const R = SPR / 2 - 1, cx = SPR / 2, cy = SPR / 2;
  // body: environment-mapped metal look
  const body = g.createRadialGradient(cx - R * 0.38, cy - R * 0.42, R * 0.02, cx, cy, R);
  body.addColorStop(0, rgba(shade(c, 1.85)));
  body.addColorStop(0.16, rgba(shade(c, 1.35)));
  body.addColorStop(0.5, rgba(c));
  body.addColorStop(0.82, rgba(shade(c, 0.38)));
  body.addColorStop(1, rgba(shade(c, 0.16)));
  g.fillStyle = body;
  g.beginPath();
  g.arc(cx, cy, R, 0, Math.PI * 2);
  g.fill();
  // horizon band reflection (darker equator, brighter floor bounce)
  g.save();
  g.beginPath();
  g.arc(cx, cy, R, 0, Math.PI * 2);
  g.clip();
  const band = g.createLinearGradient(0, cy - R, 0, cy + R);
  band.addColorStop(0, 'rgba(255,255,255,0.10)');
  band.addColorStop(0.48, 'rgba(255,255,255,0.0)');
  band.addColorStop(0.56, 'rgba(0,0,0,0.22)');
  band.addColorStop(0.8, rgba(shade(c, 1.2), 0.18));
  band.addColorStop(1, rgba(shade(c, 1.5), 0.3));
  g.fillStyle = band;
  g.fillRect(0, 0, SPR, SPR);
  g.restore();
  // rim light
  g.strokeStyle = rgba(shade(c, 1.6), 0.35);
  g.lineWidth = 2;
  g.beginPath();
  g.arc(cx, cy, R - 1.5, Math.PI * 0.15, Math.PI * 0.85);
  g.stroke();
  // specular highlight
  const sp = g.createRadialGradient(cx - R * 0.36, cy - R * 0.42, 0, cx - R * 0.36, cy - R * 0.42, R * 0.32);
  sp.addColorStop(0, 'rgba(255,255,255,0.95)');
  sp.addColorStop(0.35, 'rgba(255,255,255,0.45)');
  sp.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = sp;
  g.beginPath();
  g.arc(cx, cy, R, 0, Math.PI * 2);
  g.fill();
  spriteCache.set(key, s);
  return s;
}

/** shiny metal sphere of radius r (px) with optional coloured glow */
export function metalBall(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, c: RGB, glow = 0) {
  if (!Number.isFinite(x) || !Number.isFinite(y) || r <= 0) return;
  if (glow > 0) {
    const R = r * (2.2 + glow);
    const gg = ctx.createRadialGradient(x, y, r * 0.6, x, y, R);
    gg.addColorStop(0, rgba(c, 0.28 * Math.min(1, glow)));
    gg.addColorStop(1, rgba(c, 0));
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.fillStyle = gg;
    ctx.beginPath();
    ctx.arc(x, y, R, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  // soft contact shadow
  ctx.fillStyle = 'rgba(0,0,0,0.35)';
  ctx.beginPath();
  ctx.arc(x + r * 0.12, y + r * 0.18, r * 1.02, 0, Math.PI * 2);
  ctx.fill();
  ctx.drawImage(ballSprite(c), x - r, y - r, 2 * r, 2 * r);
}

/** sprite-only sphere (no shadow/glow) for large ensembles */
export function ballFast(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, c: RGB) {
  ctx.drawImage(ballSprite(c), x - r, y - r, 2 * r, 2 * r);
}

// ──────────────────────────────────────────────────────────────── rods & mounts

/** polished steel rod */
export function rod(ctx: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number, w = 3, tint: RGB = [190, 200, 218]) {
  ctx.lineCap = 'round';
  ctx.strokeStyle = 'rgba(0,0,0,0.55)';
  ctx.lineWidth = w + 2;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.strokeStyle = rgba(shade(tint, 0.55));
  ctx.lineWidth = w;
  ctx.stroke();
  // highlight line offset perpendicular (light from top-left)
  const dx = x2 - x1, dy = y2 - y1;
  const l = Math.hypot(dx, dy) || 1;
  let nx = -dy / l, ny = dx / l;
  if (nx + ny > 0) { nx = -nx; ny = -ny; }
  const o = w * 0.22;
  ctx.strokeStyle = rgba(shade(tint, 1.4), 0.85);
  ctx.lineWidth = Math.max(0.8, w * 0.35);
  ctx.beginPath();
  ctx.moveTo(x1 + nx * o, y1 + ny * o);
  ctx.lineTo(x2 + nx * o, y2 + ny * o);
  ctx.stroke();
}

/** thin string / wire */
export function wire(ctx: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number, alpha = 0.7) {
  ctx.lineCap = 'round';
  ctx.strokeStyle = `rgba(200,210,230,${alpha})`;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

/** bearing at a joint: dark hub + steel ring + pin */
export function bearing(ctx: CanvasRenderingContext2D, x: number, y: number, r = 5) {
  ctx.fillStyle = '#0b0e14';
  ctx.beginPath();
  ctx.arc(x, y, r + 1.5, 0, Math.PI * 2);
  ctx.fill();
  const g = ctx.createRadialGradient(x - r * 0.4, y - r * 0.4, 0, x, y, r);
  g.addColorStop(0, '#e9eef7');
  g.addColorStop(0.5, '#8b96aa');
  g.addColorStop(1, '#2c3442');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#10141c';
  ctx.beginPath();
  ctx.arc(x, y, r * 0.35, 0, Math.PI * 2);
  ctx.fill();
}

/** wall/ceiling bracket holding a pivot at (x, y) */
export function pivotMount(ctx: CanvasRenderingContext2D, x: number, y: number, s = 1) {
  const w = 46 * s, h = 22 * s;
  // plate
  const g = ctx.createLinearGradient(0, y - h - 8 * s, 0, y + 4 * s);
  g.addColorStop(0, '#2a3242');
  g.addColorStop(1, '#141922');
  ctx.fillStyle = g;
  ctx.strokeStyle = 'rgba(170,185,215,0.25)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(x - w / 2, y - h - 8 * s, w, h, 4 * s);
  ctx.fill();
  ctx.stroke();
  // screws
  for (const sx of [-w / 2 + 7 * s, w / 2 - 7 * s]) {
    ctx.fillStyle = '#6b778c';
    ctx.beginPath();
    ctx.arc(x + sx, y - h / 2 - 8 * s, 2.2 * s, 0, Math.PI * 2);
    ctx.fill();
  }
  // yoke
  ctx.fillStyle = '#1b212c';
  ctx.beginPath();
  ctx.moveTo(x - 8 * s, y - 9 * s);
  ctx.lineTo(x + 8 * s, y - 9 * s);
  ctx.lineTo(x + 6 * s, y + 3 * s);
  ctx.lineTo(x - 6 * s, y + 3 * s);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  bearing(ctx, x, y, 5.5 * s);
}

/** horizontal support beam with hatching (ceiling) */
export function beam(ctx: CanvasRenderingContext2D, x0: number, x1: number, y: number, th = 12) {
  const g = ctx.createLinearGradient(0, y - th, 0, y);
  g.addColorStop(0, '#2b3445');
  g.addColorStop(0.5, '#1c2330');
  g.addColorStop(1, '#10141c');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.roundRect(x0, y - th, x1 - x0, th, 3);
  ctx.fill();
  ctx.strokeStyle = 'rgba(170,185,215,0.22)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.beginPath();
  ctx.moveTo(x0 + 3, y - th + 1.5);
  ctx.lineTo(x1 - 3, y - th + 1.5);
  ctx.stroke();
}

/** helical coil spring between two points (drawn as a 3-D helix) */
export function coilSpring(ctx: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number, coils = 12, radius = 7, color: RGB = [180, 190, 210], w = 1.6) {
  const dx = x2 - x1, dy = y2 - y1;
  const L = Math.hypot(dx, dy);
  if (L < 1e-3) return;
  const ux = dx / L, uy = dy / L, nx = -uy, ny = ux;
  const lead = Math.min(10, L * 0.12);
  const body = L - 2 * lead;
  const N = coils * 16;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  // back strands then front strands
  for (const pass of [0, 1]) {
    ctx.strokeStyle = pass === 0 ? rgba(shade(color, 0.45)) : rgba(color);
    ctx.lineWidth = pass === 0 ? w : w + 0.3;
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i <= N; i++) {
      const u = i / N;
      const ph = u * coils * Math.PI * 2;
      const front = Math.cos(ph) > 0;
      const along = lead + u * body;
      const side = Math.sin(ph) * radius;
      const px = x1 + ux * along + nx * side, py = y1 + uy * along + ny * side;
      if (front === (pass === 1)) {
        if (!pen) { ctx.moveTo(px, py); pen = true; } else ctx.lineTo(px, py);
      } else pen = false;
    }
    ctx.stroke();
  }
  ctx.strokeStyle = rgba(color);
  ctx.lineWidth = w;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 + ux * lead, y1 + uy * lead);
  ctx.moveTo(x2 - ux * lead, y2 - uy * lead);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

/** dashpot (viscous damper) between two points */
export function dashpot(ctx: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number, wpx = 12) {
  const dx = x2 - x1, dy = y2 - y1;
  const L = Math.hypot(dx, dy);
  if (L < 1e-3) return;
  const ux = dx / L, uy = dy / L, nx = -uy, ny = ux;
  const cyl = Math.min(L * 0.55, 60);
  const mid = L * 0.5;
  ctx.strokeStyle = 'rgba(170,185,215,0.7)';
  ctx.lineWidth = 1.5;
  // rod from x2 to piston
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x1 + ux * mid, y1 + uy * mid);
  ctx.stroke();
  // cylinder (open towards x2) from x1
  const c0 = Math.max(4, mid - cyl * 0.6), c1 = c0 + cyl;
  ctx.fillStyle = 'rgba(80,120,170,0.18)';
  ctx.beginPath();
  ctx.moveTo(x1 + ux * c1 + nx * wpx / 2, y1 + uy * c1 + ny * wpx / 2);
  ctx.lineTo(x1 + ux * c0 + nx * wpx / 2, y1 + uy * c0 + ny * wpx / 2);
  ctx.lineTo(x1 + ux * c0 - nx * wpx / 2, y1 + uy * c0 - ny * wpx / 2);
  ctx.lineTo(x1 + ux * c1 - nx * wpx / 2, y1 + uy * c1 - ny * wpx / 2);
  ctx.fill();
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 + ux * c0, y1 + uy * c0);
  ctx.stroke();
  // piston
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(x1 + ux * mid + nx * (wpx / 2 - 2), y1 + uy * mid + ny * (wpx / 2 - 2));
  ctx.lineTo(x1 + ux * mid - nx * (wpx / 2 - 2), y1 + uy * mid - ny * (wpx / 2 - 2));
  ctx.stroke();
}

/** arrow with optional label */
export function arrow(ctx: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number, color: string, w = 2, label?: string) {
  const dx = x2 - x1, dy = y2 - y1;
  const L = Math.hypot(dx, dy);
  if (L < 2) return;
  const ux = dx / L, uy = dy / L;
  const hl = Math.min(12, L * 0.4);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = w;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2 - ux * hl * 0.6, y2 - uy * hl * 0.6);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - ux * hl - uy * hl * 0.45, y2 - uy * hl + ux * hl * 0.45);
  ctx.lineTo(x2 - ux * hl + uy * hl * 0.45, y2 - uy * hl - ux * hl * 0.45);
  ctx.closePath();
  ctx.fill();
  if (label) tag(ctx, label, x2 + ux * 8 + 4, y2 + uy * 8, color);
}

/** small label with dark backing */
export function tag(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color = '#cfd6e4', align: CanvasTextAlign = 'left') {
  ctx.font = `11px ${MONO}`;
  ctx.textAlign = align;
  ctx.textBaseline = 'middle';
  const w = ctx.measureText(text).width;
  const bx = align === 'left' ? x - 4 : align === 'right' ? x - w - 4 : x - w / 2 - 4;
  ctx.fillStyle = 'rgba(6,8,12,0.72)';
  ctx.beginPath();
  ctx.roundRect(bx, y - 9, w + 8, 18, 4);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.fillText(text, x, y + 0.5);
}

/** dashed angle arc from the downward vertical to angle th (screen y down) */
export function angleArc(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, th: number, color: string, label?: string) {
  ctx.save();
  ctx.strokeStyle = 'rgba(200,210,230,0.25)';
  ctx.setLineDash([3, 4]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x, y + r * 1.25);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  const a0 = Math.PI / 2;
  ctx.arc(x, y, r, a0, a0 - th, th > 0);
  ctx.stroke();
  if (label) {
    const am = a0 - th / 2;
    tag(ctx, label, x + Math.cos(am) * (r + 16), y + Math.sin(am) * (r + 16), color, 'center');
  }
  ctx.restore();
}

// ─────────────────────────────────────────────────────────────────── panels

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export const inRect = (r: Rect | null, x: number, y: number) => !!r && x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h;

/** glass instrument panel with title; returns the plotting area (inner rect) */
export function panel(ctx: CanvasRenderingContext2D, r: Rect, title: string, accent: string, subtitle?: string): Rect {
  ctx.save();
  ctx.fillStyle = 'rgba(8,11,17,0.82)';
  ctx.strokeStyle = 'rgba(160,180,220,0.14)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(r.x + 0.5, r.y + 0.5, r.w - 1, r.h - 1, 12);
  ctx.fill();
  ctx.stroke();
  ctx.font = `600 10px ${SANS}`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = accent;
  ctx.fillText(title.toUpperCase(), r.x + 14, r.y + 15);
  if (subtitle) {
    const w = ctx.measureText(title.toUpperCase()).width;
    ctx.font = `10px ${MONO}`;
    ctx.fillStyle = 'rgba(160,172,200,0.6)';
    ctx.fillText(subtitle, r.x + 22 + w, r.y + 15.5);
  }
  ctx.restore();
  return { x: r.x + 40, y: r.y + 30, w: r.w - 54, h: r.h - 54 };
}

export interface Axes {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

export const ax2sx = (a: Rect, A: Axes, x: number) => a.x + ((x - A.x0) / (A.x1 - A.x0)) * a.w;
export const ax2sy = (a: Rect, A: Axes, y: number) => a.y + a.h - ((y - A.y0) / (A.y1 - A.y0)) * a.h;

function nice(span: number, count: number) {
  const raw = span / count;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  return (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p;
}

/** grid, ticks and axis labels for a panel's plotting area */
export function axes(ctx: CanvasRenderingContext2D, a: Rect, A: Axes, xl: string, yl: string, opts: { xPi?: boolean; yPi?: boolean } = {}) {
  ctx.save();
  ctx.font = `9.5px ${MONO}`;
  ctx.lineWidth = 1;
  const xs = opts.xPi ? Math.PI / 2 : nice(A.x1 - A.x0, 5);
  const ys = opts.yPi ? Math.PI / 2 : nice(A.y1 - A.y0, 4);
  const lab = (v: number, pi?: boolean) => {
    if (pi) {
      const k = Math.round(v / (Math.PI / 2));
      const m: Record<number, string> = { [-4]: '−2π', [-3]: '−3π/2', [-2]: '−π', [-1]: '−π/2', 0: '0', 1: 'π/2', 2: 'π', 3: '3π/2', 4: '2π' };
      return m[k] ?? `${k}π/2`;
    }
    const s = Math.abs(v) < 1e-9 ? '0' : Math.abs(v) >= 1000 || Math.abs(v) < 0.01 ? v.toExponential(0) : (+v.toPrecision(3)).toString();
    return s.replace('-', '−');
  };
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let v = Math.ceil(A.x0 / xs - 1e-9) * xs; v <= A.x1 + 1e-9; v += xs) {
    const x = Math.round(ax2sx(a, A, v)) + 0.5;
    ctx.strokeStyle = Math.abs(v) < 1e-9 ? 'rgba(200,210,230,0.16)' : 'rgba(160,172,200,0.07)';
    ctx.beginPath();
    ctx.moveTo(x, a.y);
    ctx.lineTo(x, a.y + a.h);
    ctx.stroke();
    ctx.fillStyle = 'rgba(160,172,200,0.55)';
    ctx.fillText(lab(v, opts.xPi), x, a.y + a.h + 4);
  }
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let v = Math.ceil(A.y0 / ys - 1e-9) * ys; v <= A.y1 + 1e-9; v += ys) {
    const y = Math.round(ax2sy(a, A, v)) + 0.5;
    ctx.strokeStyle = Math.abs(v) < 1e-9 ? 'rgba(200,210,230,0.16)' : 'rgba(160,172,200,0.07)';
    ctx.beginPath();
    ctx.moveTo(a.x, y);
    ctx.lineTo(a.x + a.w, y);
    ctx.stroke();
    ctx.fillStyle = 'rgba(160,172,200,0.55)';
    ctx.fillText(lab(v, opts.yPi), a.x - 5, y);
  }
  ctx.strokeStyle = 'rgba(160,180,220,0.18)';
  ctx.strokeRect(a.x + 0.5, a.y + 0.5, a.w, a.h);
  ctx.fillStyle = 'rgba(190,200,220,0.7)';
  ctx.font = `italic 11px ${SANS}`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  ctx.fillText(xl, a.x + a.w - 4, a.y + a.h - 3);
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText(yl, a.x + 5, a.y + 4);
  ctx.restore();
}

/** metric scale bar (world length per px = 1/zoom) at bottom-left of a rect */
export function scaleBar(ctx: CanvasRenderingContext2D, x: number, y: number, zoom: number, unit = 'm') {
  if (!(zoom > 0)) return;
  const target = 90 / zoom;
  const p = Math.pow(10, Math.floor(Math.log10(target)));
  const m = target / p;
  const len = (m < 2 ? 1 : m < 5 ? 2 : 5) * p;
  const px = len * zoom;
  ctx.save();
  ctx.strokeStyle = 'rgba(190,200,220,0.45)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x, y - 4);
  ctx.lineTo(x, y);
  ctx.lineTo(x + px, y);
  ctx.lineTo(x + px, y - 4);
  ctx.stroke();
  ctx.font = `10px ${MONO}`;
  ctx.fillStyle = 'rgba(190,200,220,0.55)';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'bottom';
  const metric = unit === 'm';
  const s = !metric ? (+len.toPrecision(2)).toString() : len >= 1 ? len.toFixed(0) : len >= 0.01 ? (len * 100).toFixed(0) : (len * 1000).toFixed(0);
  const u = !metric || len >= 1 ? unit : len >= 0.01 ? 'cm' : 'mm';
  ctx.fillText(`${s} ${u}`, x + px / 2, y - 4);
  ctx.restore();
}

/** background: deep vignette (cached per size) */
let bgCache: HTMLCanvasElement | null = null;
let bgKey = '';
export function background(ctx: CanvasRenderingContext2D, W: number, H: number, accent: RGB) {
  const key = `${W | 0}x${H | 0}:${accent.join(',')}`;
  if (!bgCache || key !== bgKey) {
    bgCache = document.createElement('canvas');
    bgCache.width = Math.max(1, Math.ceil(W / 2));
    bgCache.height = Math.max(1, Math.ceil(H / 2));
    const g2 = bgCache.getContext('2d')!;
    g2.scale(0.5, 0.5);
    g2.fillStyle = '#05070b';
    g2.fillRect(0, 0, W, H);
    const g = g2.createRadialGradient(W * 0.42, H * 0.35, 0, W * 0.42, H * 0.35, Math.max(W, H) * 0.75);
    g.addColorStop(0, rgba(shade(accent, 0.09), 1));
    g.addColorStop(0.55, 'rgba(8,10,16,1)');
    g.addColorStop(1, '#04050a');
    g2.fillStyle = g;
    g2.fillRect(0, 0, W, H);
    bgKey = key;
  }
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(bgCache, 0, 0, W, H);
}

