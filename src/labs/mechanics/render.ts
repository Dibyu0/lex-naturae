/**
 * Canvas-2D renderer for the mechanics lab: soft shadows, material gradients, hatched static
 * geometry, coil springs, sagging ropes, debug overlays.
 */
import type { Camera2D } from '../../core/camera';
import type { Body, Joint, World } from './engine';

export interface MaterialDef {
  label: string;
  density: number;
  friction: number;
  restitution: number;
  color: string;
}

export const MATERIALS: Record<string, MaterialDef> = {
  wood: { label: 'Wood', density: 650, friction: 0.55, restitution: 0.2, color: '#c98a4b' },
  steel: { label: 'Steel', density: 7850, friction: 0.4, restitution: 0.6, color: '#a9bccf' },
  rubber: { label: 'Rubber', density: 1150, friction: 0.95, restitution: 0.85, color: '#e0564f' },
  ice: { label: 'Ice', density: 917, friction: 0.03, restitution: 0.15, color: '#9fe3ff' },
  stone: { label: 'Stone', density: 2600, friction: 0.7, restitution: 0.1, color: '#a39a8e' },
  foam: { label: 'Foam', density: 60, friction: 0.6, restitution: 0.45, color: '#f4d47c' },
};

export interface DrawOpts {
  vel: boolean;
  contacts: boolean;
  com: boolean;
  trails: boolean;
  forces: boolean;
  sleepTint: boolean;
  selected: Body | null;
  hover: Body | null;
  accent: string;
  time: number;
  /** sub-step length (s), to turn impulses into forces */
  h: number;
  gx: number;
  gy: number;
}

type RGB = [number, number, number];
const rgbCache = new Map<string, RGB>();
export function hexToRgb(hex: string): RGB {
  let c = rgbCache.get(hex);
  if (c) return c;
  let h = hex.trim().replace('#', '');
  if (h.length === 3) h = h.split('').map((x) => x + x).join('');
  const n = parseInt(h.slice(0, 6), 16);
  c = Number.isFinite(n) ? [(n >> 16) & 255, (n >> 8) & 255, n & 255] : [255, 159, 67];
  rgbCache.set(hex, c);
  return c;
}
function shade(c: RGB, f: number, a = 1): string {
  let r: number, g: number, b: number;
  if (f >= 0) {
    r = c[0] + (255 - c[0]) * f; g = c[1] + (255 - c[1]) * f; b = c[2] + (255 - c[2]) * f;
  } else {
    r = c[0] * (1 + f); g = c[1] * (1 + f); b = c[2] * (1 + f);
  }
  return `rgba(${r | 0},${g | 0},${b | 0},${a})`;
}

interface Style {
  key: string;
  light: string;
  base: string;
  dark: string;
  stroke: string;
  detail: string;
  spec: string;
  alpha: number;
}
const styleCache = new WeakMap<Body, Style>();
function bodyStyle(b: Body): Style {
  const col = b.color || MATERIALS[b.material]?.color || '#c98a4b';
  const key = col + b.material;
  let s = styleCache.get(b);
  if (s && s.key === key) return s;
  const c0 = hexToRgb(col);
  const j = b.shade * 0.07;
  const c: RGB = [
    Math.max(0, Math.min(255, c0[0] * (1 + j))),
    Math.max(0, Math.min(255, c0[1] * (1 + j))),
    Math.max(0, Math.min(255, c0[2] * (1 + j))),
  ];
  const ice = b.material === 'ice';
  const steel = b.material === 'steel';
  const alpha = ice ? 0.62 : 1;
  s = {
    key,
    light: shade(c, steel ? 0.55 : 0.28, alpha),
    base: shade(c, 0, alpha),
    dark: shade(c, steel ? -0.55 : -0.42, alpha),
    stroke: shade(c, ice ? 0.6 : 0.42, ice ? 0.9 : 0.85),
    detail: shade(c, -0.3, ice ? 0.5 : 0.55),
    spec: steel ? 'rgba(255,255,255,0.85)' : ice ? 'rgba(255,255,255,0.7)' : b.material === 'rubber' ? 'rgba(255,255,255,0.18)' : 'rgba(255,255,255,0.35)',
    alpha,
  };
  styleCache.set(b, s);
  return s;
}

function polyPath(ctx: CanvasRenderingContext2D, b: Body) {
  const v = b.wv;
  ctx.moveTo(v[0], v[1]);
  for (let i = 1; i < b.n; i++) ctx.lineTo(v[2 * i], v[2 * i + 1]);
  ctx.closePath();
}

export const TRAIL_N = 120;

export class Renderer {
  private shadow: HTMLCanvasElement;
  private sctx: CanvasRenderingContext2D;
  private hatchColor = 'rgba(120,140,170,0.16)';

  constructor() {
    this.shadow = document.createElement('canvas');
    this.sctx = this.shadow.getContext('2d')!;
  }

  draw(ctx: CanvasRenderingContext2D, cam: Camera2D, dpr: number, world: World, o: DrawOpts) {
    const W = ctx.canvas.width, Hh = ctx.canvas.height;
    if (W < 2 || Hh < 2) return;
    const [vx0, vy0, vx1, vy1] = cam.bounds();
    const visible = (b: Body) => b.maxX >= vx0 && b.minX <= vx1 && b.maxY >= vy0 && b.minY <= vy1;

    // ── soft drop shadows: silhouettes at ¼ resolution, bilinear upscale = free blur
    const SW = Math.max(1, Math.round(W / 4)), SH = Math.max(1, Math.round(Hh / 4));
    if (this.shadow.width !== SW || this.shadow.height !== SH) {
      this.shadow.width = SW;
      this.shadow.height = SH;
    }
    const s = this.sctx;
    s.setTransform(1, 0, 0, 1, 0, 0);
    s.clearRect(0, 0, SW, SH);
    const z = (cam.zoom * dpr) / 4;
    const offX = 6 * dpr / 4, offY = 9 * dpr / 4;
    s.setTransform(z, 0, 0, -z, (cam.width / 2 - cam.cx * cam.zoom) * dpr / 4 + offX, (cam.height / 2 + cam.cy * cam.zoom) * dpr / 4 + offY);
    s.fillStyle = '#000';
    s.beginPath();
    for (const b of world.bodies) {
      if (!visible(b) || b.tag === 'ground' || b.tag === 'decor-back' || b.mask === 0 && b.tag !== 'decor') continue;
      if (b.shape === 'circle') {
        s.moveTo(b.x + b.radius, b.y);
        s.arc(b.x, b.y, b.radius, 0, Math.PI * 2);
      } else if (b.n >= 3) polyPath(s, b);
    }
    s.fill();
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 0.55;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(this.shadow, 0, 0, W, Hh);
    ctx.restore();

    cam.apply(ctx, dpr);
    const px = cam.px(1);

    // ── static geometry (hatched)
    const chains: Body[] = [];
    for (const b of world.bodies) {
      if (!b.isStatic || !visible(b)) continue;
      if (b.tag === 'chain') {
        chains.push(b);
        continue;
      }
      this.drawStatic(ctx, cam, b, px, vx0, vy0, vx1, vy1);
    }
    if (chains.length) this.drawChains(ctx, chains, px);

    // ── trails
    if (o.trails) this.drawTrails(ctx, world, px);

    // ── joints behind bodies
    for (const j of world.joints) if (j.kind !== 'pin' && j.kind !== 'mouse') this.drawJoint(ctx, j, px, o);

    // ── dynamic bodies
    for (const b of world.bodies) {
      if (b.isStatic || !visible(b)) continue;
      this.drawBody(ctx, b, px, o);
    }

    // ── pins on top
    for (const j of world.joints) if (j.kind === 'pin') this.drawPin(ctx, j, px, o);

    // ── debug overlays
    if (o.contacts || o.forces) this.drawContacts(ctx, world, px, o);
    if (o.com) for (const b of world.bodies) if (!b.isStatic && visible(b)) this.drawCOM(ctx, b, px);
    if (o.vel) for (const b of world.bodies) if (!b.isStatic && b.awake && visible(b)) this.drawVelocity(ctx, b, px);
    if (o.forces) this.drawGravity(ctx, world, px, o);
  }

  private drawStatic(ctx: CanvasRenderingContext2D, cam: Camera2D, b: Body, px: number, vx0: number, vy0: number, vx1: number, vy1: number) {
    if (b.tag === 'decor' || b.tag === 'decor-back') {
      // non-colliding scenery (frames, cannon…) drawn as brushed metal
      if (b.shape === 'circle') {
        const g = ctx.createRadialGradient(b.x - b.radius * 0.3, b.y + b.radius * 0.3, b.radius * 0.1, b.x, b.y, b.radius);
        g.addColorStop(0, b.color || '#4a5568');
        g.addColorStop(1, '#151a22');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(b.x, b.y, b.radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = 'rgba(190,205,230,0.35)';
        ctx.lineWidth = px * 1.2;
        ctx.stroke();
        return;
      }
      const g = ctx.createLinearGradient(b.minX, b.maxY, b.maxX, b.minY);
      const c = hexToRgb(b.color || '#3b4556');
      g.addColorStop(0, shade(c, 0.25));
      g.addColorStop(1, shade(c, -0.45));
      ctx.fillStyle = g;
      ctx.beginPath();
      polyPath(ctx, b);
      ctx.fill();
      ctx.strokeStyle = 'rgba(190,205,230,0.3)';
      ctx.lineWidth = px * 1.1;
      ctx.stroke();
      return;
    }
    const edge = b.color || '#8fa3c0';
    if (b.n === 2) {
      // zero-thickness segment: hatched band on the underside
      const ax = b.wv[0], ay = b.wv[1], bx = b.wv[2], by = b.wv[3];
      let nx = b.wn[0], ny = b.wn[1];
      if (ny > 0 || (Math.abs(ny) < 1e-6 && nx < 0)) { nx = -nx; ny = -ny; }
      const t = Math.max(0.12, px * 10);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.lineTo(bx + nx * t, by + ny * t);
      ctx.lineTo(ax + nx * t, ay + ny * t);
      ctx.closePath();
      const g = ctx.createLinearGradient(ax, ay, ax + nx * t, ay + ny * t);
      g.addColorStop(0, '#1f2938');
      g.addColorStop(1, 'rgba(14,18,26,0.4)');
      ctx.fillStyle = g;
      ctx.fill();
      ctx.clip();
      this.hatch(ctx, Math.min(ax, bx, ax + nx * t, bx + nx * t), Math.min(ay, by, ay + ny * t, by + ny * t), Math.max(ax, bx, ax + nx * t, bx + nx * t), Math.max(ay, by, ay + ny * t, by + ny * t), px);
      ctx.restore();
      ctx.strokeStyle = edge;
      ctx.lineWidth = px * 2;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
      return;
    }
    ctx.save();
    ctx.beginPath();
    if (b.shape === 'circle') ctx.arc(b.x, b.y, b.radius, 0, Math.PI * 2);
    else polyPath(ctx, b);
    const top = Math.min(b.maxY, vy1), bot = Math.max(b.minY, vy0);
    const g = ctx.createLinearGradient(0, top, 0, Math.max(bot, top - 3));
    g.addColorStop(0, '#1d2634');
    g.addColorStop(1, '#0b0f16');
    ctx.fillStyle = g;
    ctx.fill();
    ctx.clip();
    this.hatch(ctx, Math.max(b.minX, vx0), Math.max(b.minY, vy0), Math.min(b.maxX, vx1), Math.min(b.maxY, vy1), px);
    ctx.restore();
    // edges: upward-facing edges get a bright rim
    ctx.lineCap = 'round';
    if (b.shape === 'circle') {
      ctx.strokeStyle = edge;
      ctx.lineWidth = px * 1.5;
      ctx.beginPath();
      ctx.arc(b.x, b.y, b.radius, 0, Math.PI * 2);
      ctx.stroke();
      return;
    }
    for (let i = 0; i < b.n; i++) {
      const k = (i + 1) % b.n;
      const up = b.wn[2 * i + 1];
      ctx.strokeStyle = up > 0.3 ? edge : 'rgba(110,128,160,0.35)';
      ctx.lineWidth = px * (up > 0.3 ? 2 : 1);
      ctx.beginPath();
      ctx.moveTo(b.wv[2 * i], b.wv[2 * i + 1]);
      ctx.lineTo(b.wv[2 * k], b.wv[2 * k + 1]);
      ctx.stroke();
    }
    if (b.tag === 'ground') {
      // soft glow line on the ground surface
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      const gy = b.maxY;
      const gg = ctx.createLinearGradient(0, gy, 0, gy - px * 14);
      gg.addColorStop(0, 'rgba(255,159,67,0.10)');
      gg.addColorStop(1, 'rgba(255,159,67,0)');
      ctx.fillStyle = gg;
      ctx.fillRect(Math.max(b.minX, vx0), gy - px * 14, Math.min(b.maxX, vx1) - Math.max(b.minX, vx0), px * 14);
      ctx.restore();
    }
  }

  /** smooth chains (consecutive segments) as one hatched band per run */
  private drawChains(ctx: CanvasRenderingContext2D, segs: Body[], px: number) {
    const t = Math.max(0.14, px * 10);
    let i = 0;
    while (i < segs.length) {
      // a run = consecutive segments whose endpoints connect
      let j = i + 1;
      while (j < segs.length && Math.abs(segs[j].wv[0] - segs[j - 1].wv[2]) < 1e-9 && Math.abs(segs[j].wv[1] - segs[j - 1].wv[3]) < 1e-9) j++;
      const run = segs.slice(i, j);
      i = j;
      // underside normal: the side facing down (for a valley this is outward)
      const top: number[] = [run[0].wv[0], run[0].wv[1]];
      for (const s of run) top.push(s.wv[2], s.wv[3]);
      const n = top.length / 2;
      const off: number[] = [];
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (let k = 0; k < n; k++) {
        const a = Math.max(0, k - 1), b = Math.min(n - 1, k + 1);
        let tx = top[2 * b] - top[2 * a], ty = top[2 * b + 1] - top[2 * a + 1];
        const l = Math.hypot(tx, ty) || 1;
        tx /= l; ty /= l;
        let nx = ty, ny = -tx;
        if (ny > 0) { nx = -nx; ny = -ny; }
        off.push(top[2 * k] + nx * t, top[2 * k + 1] + ny * t);
        x0 = Math.min(x0, top[2 * k], off[2 * k]); x1 = Math.max(x1, top[2 * k], off[2 * k]);
        y0 = Math.min(y0, top[2 * k + 1], off[2 * k + 1]); y1 = Math.max(y1, top[2 * k + 1], off[2 * k + 1]);
      }
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(top[0], top[1]);
      for (let k = 1; k < n; k++) ctx.lineTo(top[2 * k], top[2 * k + 1]);
      for (let k = n - 1; k >= 0; k--) ctx.lineTo(off[2 * k], off[2 * k + 1]);
      ctx.closePath();
      ctx.fillStyle = '#1a2230';
      ctx.fill();
      ctx.clip();
      this.hatch(ctx, x0, y0, x1, y1, px);
      ctx.restore();
      ctx.strokeStyle = run[0].color || '#8fa3c0';
      ctx.lineWidth = px * 2.2;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(top[0], top[1]);
      for (let k = 1; k < n; k++) ctx.lineTo(top[2 * k], top[2 * k + 1]);
      ctx.stroke();
    }
  }

  private hatch(ctx: CanvasRenderingContext2D, x0: number, y0: number, x1: number, y1: number, px: number) {
    if (!(x1 > x0) || !(y1 > y0)) return;
    const sp = px * 9;
    const hgt = y1 - y0;
    const n = Math.ceil((x1 - x0 + hgt) / sp);
    if (n > 2000) return;
    ctx.strokeStyle = this.hatchColor;
    ctx.lineWidth = px;
    ctx.beginPath();
    const start = Math.floor((x0 - hgt) / sp) * sp;
    for (let i = 0; i <= n + 1; i++) {
      const x = start + i * sp;
      ctx.moveTo(x, y0);
      ctx.lineTo(x + hgt, y1);
    }
    ctx.stroke();
  }

  private drawBody(ctx: CanvasRenderingContext2D, b: Body, px: number, o: DrawOpts) {
    const st = bodyStyle(b);
    const r = b.radius;
    if (b.shape === 'circle') {
      const g = ctx.createRadialGradient(b.x - r * 0.38, b.y + r * 0.42, r * 0.05, b.x, b.y, r * 1.02);
      g.addColorStop(0, st.light);
      g.addColorStop(0.55, st.base);
      g.addColorStop(1, st.dark);
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(b.x, b.y, r, 0, Math.PI * 2);
      ctx.fill();
      // specular glint
      if (r > px * 3) {
        const sg = ctx.createRadialGradient(b.x - r * 0.4, b.y + r * 0.45, 0, b.x - r * 0.4, b.y + r * 0.45, r * 0.45);
        sg.addColorStop(0, st.spec);
        sg.addColorStop(1, 'rgba(255,255,255,0)');
        ctx.fillStyle = sg;
        ctx.beginPath();
        ctx.arc(b.x, b.y, r, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.strokeStyle = st.stroke;
      ctx.lineWidth = px * 1.2;
      ctx.stroke();
      // rotation indicator
      if (r > px * 4) {
        ctx.strokeStyle = st.detail;
        ctx.lineWidth = Math.max(px * 1.5, r * 0.07);
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(b.x + b.c * r * 0.15, b.y + b.s * r * 0.15);
        ctx.lineTo(b.x + b.c * r * 0.86, b.y + b.s * r * 0.86);
        ctx.stroke();
        if (r > px * 10) {
          ctx.beginPath();
          ctx.arc(b.x, b.y, r * 0.62, b.a + 2.2, b.a + 2.9);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(b.x, b.y, r * 0.62, b.a + 3.6, b.a + 4.1);
          ctx.stroke();
        }
      }
    } else {
      const g = ctx.createLinearGradient(b.minX, b.maxY, b.maxX, b.minY);
      g.addColorStop(0, st.light);
      g.addColorStop(0.5, st.base);
      g.addColorStop(1, st.dark);
      ctx.fillStyle = g;
      ctx.beginPath();
      polyPath(ctx, b);
      ctx.fill();
      ctx.strokeStyle = st.stroke;
      ctx.lineWidth = px * 1.2;
      ctx.lineJoin = 'round';
      ctx.stroke();
      // material detail
      if (r > px * 9) this.detail(ctx, b, st, px);
    }
    if (o.sleepTint && !b.awake) {
      ctx.fillStyle = 'rgba(40,70,140,0.38)';
      ctx.beginPath();
      if (b.shape === 'circle') ctx.arc(b.x, b.y, r, 0, Math.PI * 2);
      else polyPath(ctx, b);
      ctx.fill();
    }
    if (o.selected === b || o.hover === b) {
      ctx.save();
      ctx.strokeStyle = o.accent;
      ctx.lineWidth = px * (o.selected === b ? 2.2 : 1.4);
      ctx.shadowColor = o.accent;
      ctx.shadowBlur = 12;
      if (o.selected !== b) ctx.globalAlpha = 0.6;
      ctx.beginPath();
      if (b.shape === 'circle') ctx.arc(b.x, b.y, r + px * 2.5, 0, Math.PI * 2);
      else polyPath(ctx, b);
      ctx.stroke();
      ctx.restore();
    }
  }

  private detail(ctx: CanvasRenderingContext2D, b: Body, st: Style, px: number) {
    const m = b.material;
    if (m === 'wood' && b.n === 4) {
      // crate: inset frame + diagonal brace
      const k = 0.78;
      ctx.strokeStyle = st.detail;
      ctx.lineWidth = px * 1;
      ctx.beginPath();
      for (let i = 0; i < 4; i++) {
        const x = b.x + (b.wv[2 * i] - b.x) * k, y = b.y + (b.wv[2 * i + 1] - b.y) * k;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      // only brace squarish crates (not planks / dominoes)
      const e1 = Math.hypot(b.lv[2] - b.lv[0], b.lv[3] - b.lv[1]), e2 = Math.hypot(b.lv[4] - b.lv[2], b.lv[5] - b.lv[3]);
      if (Math.max(e1, e2) / Math.min(e1, e2) < 2.2) {
        ctx.moveTo(b.x + (b.wv[0] - b.x) * k, b.y + (b.wv[1] - b.y) * k);
        ctx.lineTo(b.x + (b.wv[4] - b.x) * k, b.y + (b.wv[5] - b.y) * k);
      }
      ctx.stroke();
    } else if (m === 'steel') {
      ctx.fillStyle = st.detail;
      for (let i = 0; i < b.n; i++) {
        const x = b.x + (b.wv[2 * i] - b.x) * 0.78, y = b.y + (b.wv[2 * i + 1] - b.y) * 0.78;
        ctx.beginPath();
        ctx.arc(x, y, Math.max(px * 1.2, b.radius * 0.04), 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (m === 'ice' || m === 'stone' || m === 'rubber' || m === 'foam') {
      // inner bevel highlight on the upper-left edges
      ctx.strokeStyle = st.spec;
      ctx.lineWidth = px * 1;
      ctx.beginPath();
      for (let i = 0; i < b.n; i++) {
        const k = (i + 1) % b.n;
        const nx = b.wn[2 * i], ny = b.wn[2 * i + 1];
        if (ny - nx * 0.6 > 0.35) {
          const f = 0.9;
          ctx.moveTo(b.x + (b.wv[2 * i] - b.x) * f, b.y + (b.wv[2 * i + 1] - b.y) * f);
          ctx.lineTo(b.x + (b.wv[2 * k] - b.x) * f, b.y + (b.wv[2 * k + 1] - b.y) * f);
        }
      }
      ctx.stroke();
    }
  }

  private drawJoint(ctx: CanvasRenderingContext2D, j: Joint, px: number, o: DrawOpts) {
    const [ax, ay] = j.anchorA();
    const [bx, by] = j.anchorB();
    const dx = bx - ax, dy = by - ay;
    const L = Math.hypot(dx, dy);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    if (j.kind === 'spring') {
      const ux = L > 1e-9 ? dx / L : 0, uy = L > 1e-9 ? dy / L : 1;
      const nx = -uy, ny = ux;
      const coils = Math.max(6, Math.min(22, Math.round(j.length / 0.12)));
      const wdt = Math.max(px * 5, Math.min(0.16, 0.05 + j.length * 0.04));
      const lead = Math.min(L * 0.12, 0.25);
      const body = L - 2 * lead;
      const stretch = j.length > 0 ? (L - j.length) / j.length : 0;
      const hot = Math.min(1, Math.abs(stretch) * 1.5);
      const col = stretch >= 0 ? `rgba(${255},${(210 - 90 * hot) | 0},${(120 - 60 * hot) | 0},0.95)` : `rgba(${(150 - 40 * hot) | 0},${(210) | 0},255,0.95)`;
      const path = () => {
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax + ux * lead, ay + uy * lead);
        const N = coils * 2;
        for (let i = 1; i < N; i++) {
          const t = lead + (body * i) / N;
          const side = i % 2 === 1 ? 1 : -1;
          ctx.lineTo(ax + ux * t + nx * wdt * side, ay + uy * t + ny * wdt * side);
        }
        ctx.lineTo(bx - ux * lead, by - uy * lead);
        ctx.lineTo(bx, by);
      };
      path();
      ctx.strokeStyle = 'rgba(0,0,0,0.55)';
      ctx.lineWidth = px * 4;
      ctx.stroke();
      ctx.strokeStyle = col;
      ctx.lineWidth = px * 2;
      ctx.stroke();
      ctx.strokeStyle = 'rgba(255,255,255,0.35)';
      ctx.lineWidth = px * 0.7;
      ctx.stroke();
      this.endCap(ctx, ax, ay, px, j.a === null);
      this.endCap(ctx, bx, by, px, false);
      return;
    }
    if (j.kind === 'rod') {
      ctx.strokeStyle = 'rgba(0,0,0,0.6)';
      ctx.lineWidth = px * 6;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
      ctx.strokeStyle = '#7d8ba3';
      ctx.lineWidth = px * 4;
      ctx.stroke();
      ctx.strokeStyle = 'rgba(230,240,255,0.55)';
      ctx.lineWidth = px * 1.2;
      ctx.stroke();
      this.endCap(ctx, ax, ay, px, j.a === null);
      this.endCap(ctx, bx, by, px, false);
      return;
    }
    if (j.kind === 'rope') {
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      if (L < j.length * 0.999 && L > 1e-6) {
        // catenary-like sag (parabola whose arc length ≈ rope length), sagging along gravity
        const sag = Math.sqrt((3 * L * (j.length - L)) / 8);
        let gx = o.gx, gy = o.gy;
        const gl = Math.hypot(gx, gy);
        if (gl > 1e-6) { gx /= gl; gy /= gl; } else { gx = 0; gy = -1; }
        const mx = (ax + bx) / 2 + gx * sag * 2, my = (ay + by) / 2 + gy * sag * 2;
        const N = 16;
        for (let i = 1; i <= N; i++) {
          const t = i / N;
          const x = (1 - t) * (1 - t) * ax + 2 * t * (1 - t) * mx + t * t * bx;
          const y = (1 - t) * (1 - t) * ay + 2 * t * (1 - t) * my + t * t * by;
          ctx.lineTo(x, y);
        }
      } else ctx.lineTo(bx, by);
      ctx.strokeStyle = 'rgba(0,0,0,0.55)';
      ctx.lineWidth = px * 4.5;
      ctx.stroke();
      ctx.strokeStyle = '#b8955c';
      ctx.lineWidth = px * 2.6;
      ctx.stroke();
      ctx.setLineDash([px * 3, px * 3]);
      ctx.strokeStyle = 'rgba(255,236,190,0.55)';
      ctx.lineWidth = px * 1;
      ctx.stroke();
      ctx.setLineDash([]);
      this.endCap(ctx, ax, ay, px, j.a === null);
      this.endCap(ctx, bx, by, px, false);
    }
  }

  private endCap(ctx: CanvasRenderingContext2D, x: number, y: number, px: number, world: boolean) {
    ctx.fillStyle = world ? '#cfd8e6' : '#e8edf5';
    ctx.strokeStyle = 'rgba(0,0,0,0.6)';
    ctx.lineWidth = px;
    ctx.beginPath();
    ctx.arc(x, y, px * (world ? 3.5 : 2.5), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  private drawPin(ctx: CanvasRenderingContext2D, j: Joint, px: number, o: DrawOpts) {
    const [x, y] = j.anchorB();
    const R = px * 5.5;
    if (j.a === null) {
      // world mount: small bracket
      ctx.fillStyle = '#2a3445';
      ctx.strokeStyle = 'rgba(200,215,240,0.55)';
      ctx.lineWidth = px;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x - R * 1.4, y + R * 2.2);
      ctx.lineTo(x + R * 1.4, y + R * 2.2);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = '#0d1219';
    ctx.strokeStyle = '#e8edf5';
    ctx.lineWidth = px * 1.6;
    ctx.beginPath();
    ctx.arc(x, y, R, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#e8edf5';
    ctx.beginPath();
    ctx.arc(x, y, R * 0.35, 0, Math.PI * 2);
    ctx.fill();
    if (j.motor) {
      const a0 = o.time * j.motorSpeed;
      ctx.strokeStyle = o.accent;
      ctx.lineWidth = px * 2;
      ctx.beginPath();
      ctx.arc(x, y, R * 2, a0, a0 + Math.PI * 1.3 * Math.sign(j.motorSpeed || 1), j.motorSpeed < 0);
      ctx.stroke();
      const ae = a0 + Math.PI * 1.3 * Math.sign(j.motorSpeed || 1);
      const hx = x + Math.cos(ae) * R * 2, hy = y + Math.sin(ae) * R * 2;
      const tx = -Math.sin(ae) * Math.sign(j.motorSpeed || 1), ty = Math.cos(ae) * Math.sign(j.motorSpeed || 1);
      ctx.beginPath();
      ctx.moveTo(hx + tx * R * 0.9, hy + ty * R * 0.9);
      ctx.lineTo(hx - ty * R * 0.6, hy + tx * R * 0.6);
      ctx.lineTo(hx + ty * R * 0.6, hy - tx * R * 0.6);
      ctx.closePath();
      ctx.fillStyle = o.accent;
      ctx.fill();
    }
  }

  private drawTrails(ctx: CanvasRenderingContext2D, world: World, px: number) {
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const CH = 4;
    for (const b of world.bodies) {
      const tr = b.trail;
      if (!tr || b.trailLen < 2) continue;
      const col = hexToRgb(b.color || '#ff9f43');
      const n = b.trailLen;
      const per = Math.ceil(n / CH);
      for (let c = 0; c < CH; c++) {
        const i0 = c * per, i1 = Math.min(n - 1, (c + 1) * per);
        if (i1 <= i0) continue;
        ctx.strokeStyle = `rgba(${col[0]},${col[1]},${col[2]},${(0.08 + 0.42 * ((c + 1) / CH)).toFixed(3)})`;
        ctx.lineWidth = px * (1 + c * 0.5);
        ctx.beginPath();
        for (let i = i0; i <= i1; i++) {
          const k = (b.trailHead - n + i + TRAIL_N * 2) % TRAIL_N;
          if (i === i0) ctx.moveTo(tr[2 * k], tr[2 * k + 1]);
          else ctx.lineTo(tr[2 * k], tr[2 * k + 1]);
        }
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  private drawContacts(ctx: CanvasRenderingContext2D, world: World, px: number, o: DrawOpts) {
    let wref = 0, nb = 0;
    for (const b of world.bodies) if (!b.isStatic) { wref += b.mass; nb++; }
    const gmag = Math.hypot(o.gx, o.gy) || 9.81;
    wref = nb ? (wref / nb) * gmag : 1;
    for (const c of world.contacts.values()) {
      for (let i = 0; i < c.count; i++) {
        if (c.sep[i] > 0.02) continue;
        const x = c.px[i], y = c.py[i];
        if (o.forces && c.nImp[i] > 0) {
          const F = c.nImp[i] / o.h;
          const L = 0.6 * Math.sqrt(F / wref);
          if (L > px * 3) {
            // force on body B (along +n), drawn from the contact point
            arrow(ctx, x, y, x + c.nx * L, y + c.ny * L, px, 'rgba(120,255,170,0.9)', 1.6);
          }
        }
        if (o.contacts) {
          ctx.strokeStyle = 'rgba(255,90,90,0.95)';
          ctx.lineWidth = px * 1.2;
          ctx.beginPath();
          ctx.moveTo(x, y);
          ctx.lineTo(x + c.nx * px * 14, y + c.ny * px * 14);
          ctx.stroke();
          ctx.fillStyle = '#ffdd55';
          ctx.beginPath();
          ctx.arc(x, y, px * 2.4, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  }

  private drawGravity(ctx: CanvasRenderingContext2D, world: World, px: number, o: DrawOpts) {
    let wref = 0, nb = 0;
    for (const b of world.bodies) if (!b.isStatic) { wref += b.mass; nb++; }
    const gmag = Math.hypot(o.gx, o.gy);
    if (gmag < 1e-6 || !nb) return;
    wref = (wref / nb) * gmag;
    for (const b of world.bodies) {
      if (b.isStatic) continue;
      const F = b.mass * gmag;
      const L = 0.6 * Math.sqrt(F / wref);
      arrow(ctx, b.x, b.y, b.x + (o.gx / gmag) * L, b.y + (o.gy / gmag) * L, px, 'rgba(190,140,255,0.9)', 1.6);
    }
  }

  private drawCOM(ctx: CanvasRenderingContext2D, b: Body, px: number) {
    const r = px * 4.5;
    ctx.fillStyle = '#f2f5fa';
    ctx.beginPath();
    ctx.arc(b.x, b.y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#0a0d12';
    ctx.beginPath();
    ctx.moveTo(b.x, b.y);
    ctx.arc(b.x, b.y, r, b.a, b.a + Math.PI / 2);
    ctx.closePath();
    ctx.moveTo(b.x, b.y);
    ctx.arc(b.x, b.y, r, b.a + Math.PI, b.a + 1.5 * Math.PI);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = '#0a0d12';
    ctx.lineWidth = px;
    ctx.beginPath();
    ctx.arc(b.x, b.y, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  private drawVelocity(ctx: CanvasRenderingContext2D, b: Body, px: number) {
    const sp = Math.hypot(b.vx, b.vy);
    if (sp < 0.05) return;
    const k = 0.18; // seconds of travel
    arrow(ctx, b.x, b.y, b.x + b.vx * k, b.y + b.vy * k, px, 'rgba(90,200,255,0.95)', 1.8);
  }
}

export function arrow(ctx: CanvasRenderingContext2D, x0: number, y0: number, x1: number, y1: number, px: number, color: string, wpx = 1.6) {
  const dx = x1 - x0, dy = y1 - y0;
  const L = Math.hypot(dx, dy);
  if (L < 1e-9) return;
  const ux = dx / L, uy = dy / L;
  const hl = Math.min(L * 0.45, px * 9), hw = hl * 0.5;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = px * wpx;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1 - ux * hl * 0.8, y1 - uy * hl * 0.8);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - ux * hl - uy * hw, y1 - uy * hl + ux * hw);
  ctx.lineTo(x1 - ux * hl + uy * hw, y1 - uy * hl - ux * hw);
  ctx.closePath();
  ctx.fill();
}

/** screen-space label with a dark pill backing; (sx, sy) in CSS px */
export function pill(ctx: CanvasRenderingContext2D, dpr: number, sx: number, sy: number, text: string, color = '#e6ebf3', align: 'left' | 'center' | 'right' = 'center', bg = 'rgba(8,11,17,0.78)') {
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.font = '11px "JetBrains Mono", ui-monospace, monospace';
  const w = ctx.measureText(text).width + 12;
  const x = align === 'center' ? sx - w / 2 : align === 'right' ? sx - w : sx;
  ctx.fillStyle = bg;
  ctx.strokeStyle = 'rgba(140,160,200,0.18)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(x, sy - 9, w, 18, 5);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x + 6, sy + 0.5);
  ctx.restore();
}
