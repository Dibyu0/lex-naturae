/**
 * Curated experiments for the mechanics lab. Each builder populates the world and returns a Scene:
 * a camera framing plus optional per-step instrumentation (timers, period counters, momentum tables)
 * and a screen overlay.
 */
import type { Camera2D } from '../../core/camera';
import type { ParamValue, Readout } from '../../core/types';
import { fmt, fixed, hsl } from '../../core/math';
import type { Body, BodyOpts, Joint, World } from './engine';
import { MATERIALS, pill } from './render';

export interface SceneAPI {
  world: World;
  params: Record<string, ParamValue>;
  setParam(key: string, v: ParamValue): void;
  /** visual flash/shockwave at a world point */
  effect(x: number, y: number, radius: number): void;
}

export interface Overlay {
  ctx: CanvasRenderingContext2D;
  cam: Camera2D;
  dpr: number;
  px: number;
  t: number;
  /** pill label at a world point (offset in CSS px) */
  label(wx: number, wy: number, text: string, color?: string, align?: 'left' | 'center' | 'right', dx?: number, dy?: number): void;
}

export interface Scene {
  view: [number, number, number, number];
  tick?(t: number, h: number): void;
  overlay?(o: Overlay): void;
  hud?(): Readout[];
}

export const mat = (name: string, extra: BodyOpts = {}): BodyOpts => {
  const m = MATERIALS[name] ?? MATERIALS.wood;
  return { density: m.density, friction: m.friction, restitution: m.restitution, material: name, ...extra };
};

export function ground(w: World, x0 = -300, x1 = 300, friction = 0.7): Body {
  const g = w.addBox((x0 + x1) / 2, -2, x1 - x0, 4, { isStatic: true, friction, restitution: 0 });
  g.tag = 'ground';
  return g;
}

function decorBox(w: World, x: number, y: number, wd: number, ht: number, angle = 0, color = '#3b4556'): Body {
  const b = w.addBox(x, y, wd, ht, { isStatic: true, angle, cat: 0, mask: 0, color });
  b.tag = 'decor';
  return b;
}

function staticBox(w: World, x: number, y: number, wd: number, ht: number, o: BodyOpts = {}): Body {
  return w.addBox(x, y, wd, ht, { isStatic: true, friction: 0.6, restitution: 0, ...o });
}

/** thin static plank between two points (like a user-drawn wall) */
export function wall(w: World, x1: number, y1: number, x2: number, y2: number, thick = 0.15, o: BodyOpts = {}): Body {
  const dx = x2 - x1, dy = y2 - y1;
  const L = Math.hypot(dx, dy);
  const b = w.addBox((x1 + x2) / 2, (y1 + y2) / 2, L, thick, { isStatic: true, friction: 0.6, restitution: 0, angle: Math.atan2(dy, dx), ...o });
  b.tag = 'wall';
  return b;
}

const G = (api: SceneAPI) => (api.params.g as number) || 0;

// ───────────────────────────────────────────── 1. wrecking ball
function wrecking(api: SceneAPI): Scene {
  const w = api.world;
  ground(w);
  // pyramid
  const rows = 16, s = 0.55, cx = 4.6;
  for (let r = 0; r < rows; r++) {
    for (let i = 0; i < rows - r; i++) {
      const x = cx + (i - (rows - r - 1) / 2) * s;
      w.addBox(x, s / 2 + r * s, s, s, mat('wood'));
    }
  }
  // post-and-lintel tower
  const tx = 11.6;
  let y = 0;
  for (let k = 0; k < 7; k++) {
    w.addBox(tx - 0.62, y + 0.6, 0.24, 1.2, mat('stone', { color: '#9a9184' }));
    w.addBox(tx + 0.62, y + 0.6, 0.24, 1.2, mat('stone', { color: '#9a9184' }));
    y += 1.2;
    w.addBox(tx, y + 0.12, 1.75, 0.24, mat('wood', { color: '#b77942' }));
    y += 0.24;
  }
  // crane
  staticBox(w, -12.8, 6.4, 0.5, 12.8, { color: '#6f7f99' });
  staticBox(w, -5.9, 12.95, 14.3, 0.3, { color: '#6f7f99' });
  decorBox(w, -12.8, 13.4, 1.2, 0.6, 0, '#50607a');
  const px = 0.6, py = 12.6, L = 9.2, th = (76 * Math.PI) / 180;
  const ball = w.addCircle(px - L * Math.sin(th), py - L * Math.cos(th), 0.66, mat('steel', { restitution: 0.15, friction: 0.5, color: '#8d9db0' }));
  ball.label = 'wrecking ball';
  w.connect('rope', null, px, py, ball, ball.x, ball.y);
  return {
    view: [-14.5, -0.6, 15.5, 14],
    overlay(o) {
      o.label(ball.x, ball.y - 0.66, `${fmt(ball.mass / 1000, 3)} t · ${fixed(Math.hypot(ball.vx, ball.vy), 1)} m/s`, '#cfd8e6', 'center', 0, 16);
    },
  };
}

// ───────────────────────────────────────────── 2. Newton's cradle
function cradle(api: SceneAPI): Scene {
  const w = api.world;
  ground(w);
  const n = 5, r = 0.25, L = 2.6, top = 4.6;
  const lift = Math.max(1, Math.min(3, Number(api.params.lift) || 1));
  // frame (scenery)
  decorBox(w, 0, top + 0.08, 4.8, 0.16, 0, '#566580');
  decorBox(w, -2.32, (top + 0.25) / 2, 0.16, top - 0.25, 0, '#566580');
  decorBox(w, 2.32, (top + 0.25) / 2, 0.16, top - 0.25, 0, '#566580');
  staticBox(w, 0, 0.125, 5.4, 0.25, { color: '#7d8ca6' });
  const balls: Body[] = [];
  const th = (38 * Math.PI) / 180;
  for (let i = 0; i < n; i++) {
    const pivx = (i - (n - 1) / 2) * 2 * r;
    let bx = pivx, by = top - L;
    if (i < lift) {
      bx = pivx - L * Math.sin(th);
      by = top - L * Math.cos(th);
    }
    const b = w.addCircle(bx, by, r, mat('steel', { restitution: 1, friction: 0.0, color: '#b8c8da' }));
    w.connect('rod', null, pivx, top, b, b.x, b.y);
    balls.push(b);
  }
  return {
    view: [-3.6, -0.3, 3.6, 5.3],
    overlay(o) {
      // live velocity bars above the frame
      for (let i = 0; i < n; i++) {
        const b = balls[i];
        const pivx = (i - (n - 1) / 2) * 2 * r;
        const v = b.vx;
        o.label(pivx, top + 0.45, `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`, Math.abs(v) > 0.05 ? '#ffb877' : '#7f8aa0', 'center');
      }
      o.label(0, top + 0.85, 'ball velocities vₓ (m/s)', '#9aa7bd', 'center');
    },
  };
}

// ───────────────────────────────────────────── 3. dominoes
function dominoes(api: SceneAPI): Scene {
  const w = api.world;
  ground(w);
  let x = 0;
  let h = 0.5;
  const list: Body[] = [];
  const N1 = 12, N2 = 14, growth = 1.2;
  for (let i = 0; i < N1 + N2; i++) {
    if (i >= N1) h *= growth;
    const t = h / 6;
    const [r, g, b] = hsl(0.02 + (i / (N1 + N2)) * 0.8, 0.62, 0.58);
    const col = '#' + [r, g, b].map((c) => c.toString(16).padStart(2, '0')).join('');
    const d = w.addBox(x, h / 2, t, h, mat('wood', { color: col, friction: 0.45, restitution: 0.05, depth: h / 2 }));
    list.push(d);
    x += h * 0.62;
  }
  const first = list[0];
  // pendulum striker
  const L = 1.25, rb = 0.1;
  const hitY = 0.42;
  const pivx = first.x - 0.5 / 12 - rb, pivy = hitY + L;
  const th = (55 * Math.PI) / 180;
  const striker = w.addCircle(pivx - L * Math.sin(th), pivy - L * Math.cos(th), rb, mat('steel', { restitution: 0.3 }));
  w.connect('rod', null, pivx, pivy, striker, striker.x, striker.y);
  decorBox(w, pivx - 0.9, pivy / 2, 0.08, pivy, 0, '#4a5870');
  decorBox(w, pivx - 0.45, pivy + 0.04, 0.98, 0.08, 0, '#4a5870');
  const last = list[list.length - 1];
  return {
    view: [-2.6, -0.4, last.x + 4, 7.4],
    overlay(o) {
      const fallen = list.filter((d) => Math.abs(Math.sin(d.a)) > 0.5).length;
      o.label(last.x, (last.maxY - last.minY) + 0.9, `domino ×${list.length} · height grows ×${growth} each · fallen ${fallen}`, '#cfd8e6', 'right');
    },
    hud: () => [{ label: 'Fallen', value: `${list.filter((d) => Math.abs(Math.sin(d.a)) > 0.5).length} / ${list.length}` }],
  };
}

// ───────────────────────────────────────────── 4. Galileo's race (brachistochrone)
function galileo(api: SceneAPI): Scene {
  const w = api.world;
  ground(w);
  const R = 3.2;
  const Ax = -5, Ay = 7.2;
  const Bx = Ax + Math.PI * R, By = Ay - 2 * R;
  const r = 0.18;
  // categories: 2 = line track, 4 = cycloid track, 8 = line ball, 16 = cycloid ball
  const lineOpts: BodyOpts = { friction: 0, cat: 2, mask: 8 | 1, color: '#56c7ff' };
  const cycOpts: BodyOpts = { friction: 0, cat: 4, mask: 16 | 1, color: '#ff9f43' };
  w.addSegment(Ax, Ay, Bx, By, lineOpts);
  const N = 240;
  const cyc: number[] = [Ax, Ay];
  for (let i = 1; i <= N; i++) {
    const th = (Math.PI * i) / N;
    cyc.push(Ax + R * (th - Math.sin(th)), Ay - R * (1 - Math.cos(th)));
  }
  // smooth chain: continues into the run-out so the ball glides through B
  cyc.push(Bx + 3.2, By);
  w.addChain(cyc, cycOpts);
  // run-out for the straight-line ball + stop
  w.addSegment(Bx, By, Bx + 3.2, By, { friction: 0.4, cat: 2, mask: 8 | 1, color: '#8fa3c0' });
  w.addSegment(Bx + 3.2, By, Bx + 3.2, By + 0.8, { friction: 0.4, cat: 6, mask: 24 | 1, color: '#8fa3c0' });
  decorBox(w, Ax - 0.3, Ay / 2, 0.2, Ay, 0, '#3a4558');
  // line ball: touching the line at A
  const dx = Bx - Ax, dy = By - Ay;
  const Lab = Math.hypot(dx, dy);
  const ux = dx / Lab, uy = dy / Lab;
  const nx = -uy, ny = ux; // up-normal (left of direction)
  const startS = 0.05;
  const lb = w.addCircle(Ax + ux * startS + nx * r, Ay + uy * startS + ny * r, r, mat('steel', { friction: 0, restitution: 0, cat: 8, mask: 2, color: '#56c7ff' }));
  // cycloid ball: rests against the curve just below the cusp
  const ts = 0.22;
  const cxp = Ax + R * (ts - Math.sin(ts)), cyp = Ay - R * (1 - Math.cos(ts));
  // inward normal of the cycloid at θ: tangent (1−cosθ, −sinθ) → normal (sinθ, 1−cosθ)/|…|
  let cnx = Math.sin(ts), cny = 1 - Math.cos(ts);
  const cl = Math.hypot(cnx, cny);
  cnx /= cl; cny /= cl;
  const cb = w.addCircle(cxp + cnx * r, cyp + cny * r, r, mat('steel', { friction: 0, restitution: 0, cat: 16, mask: 4, color: '#ff9f43' }));
  const sinA = -uy;
  const g0 = G(api) || 9.81;
  const tLine = () => Math.sqrt((2 * (Lab - startS)) / ((G(api) || g0) * sinA));
  const tCyc = () => Math.PI * Math.sqrt(R / (G(api) || g0));
  let finLine = -1, finCyc = -1;
  let tNow = 0;
  const finLineX = Bx + nx * r, finCycX = Bx;
  return {
    view: [-6.6, -0.5, 9.4, 8.6],
    tick(t) {
      tNow = t;
      if (finLine < 0 && lb.x >= finLineX) finLine = t;
      if (finCyc < 0 && cb.x >= finCycX) finCyc = t;
    },
    overlay(o) {
      o.label(Ax, Ay + 0.55, 'A', '#e6ebf3', 'center');
      o.label(Bx, By - 0.5, 'B', '#e6ebf3', 'center');
      const tl = finLine >= 0 ? finLine : tNow;
      const tc = finCyc >= 0 ? finCyc : tNow;
      o.label(Ax + 2.3, Ay - 0.6, `straight line  t = ${tl.toFixed(3)} s  (theory ${tLine().toFixed(3)} s)`, '#56c7ff', 'left');
      o.label(Ax + 2.3, Ay - 1.25, `cycloid  t = ${tc.toFixed(3)} s  (theory π√(R/g) = ${tCyc().toFixed(3)} s)`, '#ffb877', 'left');
      if (finLine >= 0 && finCyc >= 0) o.label(Ax + 2.3, Ay - 1.9, `the cycloid wins by ${(finLine - finCyc).toFixed(3)} s — the brachistochrone`, '#e6ebf3', 'left');
      else o.label(Ax + 2.3, Ay - 1.9, 'frictionless beads released together from rest', '#8794aa', 'left');
    },
    hud: () => [
      { label: 'Line time', value: finLine >= 0 ? finLine.toFixed(3) : '…', unit: 's', color: '#56c7ff' },
      { label: 'Cycloid time', value: finCyc >= 0 ? finCyc.toFixed(3) : '…', unit: 's', color: '#ffb877' },
    ],
  };
}

// ───────────────────────────────────────────── 5. projectile cannon
function cannon(api: SceneAPI): Scene {
  const w = api.world;
  ground(w, -300, 300, 0.8);
  api.setParam('air', true);
  api.setParam('trails', true);
  const v0 = 22, ang = (45 * Math.PI) / 180;
  const mx = 0, my = 1.5;
  const ux = Math.cos(ang), uy = Math.sin(ang);
  decorBox(w, mx - ux * 1.0, my - uy * 1.0, 2.2, 0.46, ang, '#4b5970');
  const wheel = w.addCircle(-0.95, 0.55, 0.55, { isStatic: true, cat: 0, mask: 0, color: '#3b4556' });
  wheel.tag = 'decor';
  decorBox(w, -0.9, 0.3, 1.8, 0.3, 0, '#323c4d');
  interface Shot { b: Body | null; name: string; color: string; land: number; make: () => Body }
  const mk = (r: number, m: string, o: BodyOpts) => () => w.addCircle(mx, my, r, mat(m, { vx: v0 * ux, vy: v0 * uy, crr: 0.08, ...o }));
  const shots: Shot[] = [
    { b: null, name: 'vacuum (no drag)', color: '#e6ebf3', land: NaN, make: mk(0.2, 'foam', { dragScale: 0, color: '#e6ebf3', cat: 2, mask: 1 }) },
    { b: null, name: 'steel shot r=10 cm', color: '#a9bccf', land: NaN, make: mk(0.1, 'steel', { cat: 4, mask: 1 }) },
    { b: null, name: 'foam ball r=20 cm', color: '#f4d47c', land: NaN, make: mk(0.2, 'foam', { cat: 8, mask: 1 }) },
    { b: null, name: 'beach ball r=30 cm', color: '#ff6b8b', land: NaN, make: mk(0.3, 'foam', { density: 8, color: '#ff6b8b', cat: 16, mask: 1 }) },
  ];
  let fired = false;
  let tf = 0;
  const g0 = () => G(api) || 9.81;
  return {
    view: [-3.5, -1, 56, 17],
    tick(t) {
      if (!fired && t >= 0.4) {
        fired = true;
        tf = t;
        for (const s of shots) {
          s.b = s.make();
          s.b.label = s.name;
        }
        api.effect(mx + ux * 0.3, my + uy * 0.3, 1.6);
      }
      for (const s of shots) {
        if (s.b && Number.isNaN(s.land) && t - tf > 0.3 && s.b.y - s.b.radius < 0.08) s.land = s.b.x;
      }
    },
    overlay(o) {
      // theoretical vacuum parabola
      const { ctx, cam, dpr } = o;
      const g = g0();
      ctx.save();
      cam.apply(ctx, dpr);
      ctx.setLineDash([o.px * 6, o.px * 5]);
      ctx.strokeStyle = 'rgba(230,235,243,0.35)';
      ctx.lineWidth = o.px * 1.2;
      ctx.beginPath();
      for (let i = 0; i <= 200; i++) {
        const tt = (i / 200) * 5;
        const x = mx + v0 * ux * tt, y = my + v0 * uy * tt - 0.5 * g * tt * tt;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        if (y < 0) break;
      }
      ctx.stroke();
      ctx.restore();
      const R = (v0 * ux / g) * (v0 * uy + Math.sqrt(v0 * v0 * uy * uy + 2 * g * my));
      o.label(R, -0.45, `vacuum theory ${R.toFixed(1)} m`, '#9aa7bd', 'center', 0, 6);
      shots.forEach((s, i) => {
        if (!Number.isNaN(s.land)) {
          o.label(s.land, 0.2, `▼ ${s.land.toFixed(1)} m`, s.color, 'center', 0, -18 - 20 * (i % 2));
        }
      });
      shots.forEach((s, i) => o.label(mx + 2, 15.5 - i * 0.9, `● ${s.name}`, s.color, 'left'));
      o.label(mx + 2, 15.5 - 4 * 0.9, `v₀ = ${v0} m/s at 45° · ρ_air = ${fmt(api.world.airDensity, 3)} kg/m³ · F_D = ½ρC_DAv²`, '#8794aa', 'left');
    },
  };
}

// ───────────────────────────────────────────── 6. spring–mass oscillators
function springs(api: SceneAPI): Scene {
  const w = api.world;
  ground(w);
  const top = 6.6;
  staticBox(w, 0.4, top + 0.15, 12.6, 0.3, { color: '#7d8ca6' });
  const g = () => G(api);
  const defs = [
    { m: 5, k: 200, color: '#ffb35c' },
    { m: 10, k: 200, color: '#ff8a5c' },
    { m: 20, k: 200, color: '#ff5c7a' },
    { m: 5, k: 800, color: '#7cc4ff' },
  ];
  const L0 = 1.6, sz = 0.45, amp = 0.35;
  interface Osc { b: Body; j: Joint; m: number; k: number; color: string; x: number; last: number; cross: number[] }
  const osc: Osc[] = defs.map((d, i) => {
    const x = -4.6 + i * 1.75;
    const stretch = (d.m * (g() || 9.81)) / d.k;
    const yc = top - L0 - stretch - sz / 2 - amp;
    const b = w.addBox(x, yc, sz, sz, mat('steel', { mass: d.m, color: d.color }));
    const j = w.connect('spring', null, x, top, b, x, yc + sz / 2, { length: L0, k: d.k, damping: 0 });
    j.length = L0;
    return { b, j, m: d.m, k: d.k, color: d.color, x, last: -1, cross: [] };
  });
  // elastic pendulum
  const pvx = 3.9, k2 = 260, m2 = 4, L2 = 1.5;
  const th = (55 * Math.PI) / 180;
  const ext = 1.9;
  const pb = w.addCircle(pvx + ext * Math.sin(th), top - ext * Math.cos(th), 0.2, mat('steel', { mass: m2, color: '#b48cff' }));
  w.connect('spring', null, pvx, top, pb, pb.x, pb.y, { length: L2, k: k2, damping: 0 });
  api.setParam('trails', true);
  return {
    view: [-5.8, -0.3, 6.4, 7.4],
    tick(t) {
      for (const o of osc) {
        const yeq = top - L0 - (o.m * g()) / o.k - sz / 2;
        const d = o.b.y - yeq;
        if (o.last < 0 && d >= 0) o.cross.push(t);
        if (o.cross.length > 12) o.cross.shift();
        o.last = d;
      }
    },
    overlay(o) {
      for (const s of osc) {
        const T0 = 2 * Math.PI * Math.sqrt(s.m / s.k);
        const n = s.cross.length;
        const T = n >= 2 ? (s.cross[n - 1] - s.cross[0]) / (n - 1) : NaN;
        o.label(s.x, 0.95, `m=${s.m} kg  k=${s.k} N/m`, s.color, 'center');
        o.label(s.x, 0.95, Number.isNaN(T) ? 'T = …' : `T = ${T.toFixed(3)} s`, '#e6ebf3', 'center', 0, 20);
        o.label(s.x, 0.95, `2π√(m/k) = ${T0.toFixed(3)} s`, '#8f9bb1', 'center', 0, 40);
      }
      o.label(pvx, 0.95, 'elastic pendulum', '#b48cff', 'center');
      o.label(pvx, 0.95, 'spring + gravity: chaotic', '#8f9bb1', 'center', 0, 20);
    },
  };
}

// ───────────────────────────────────────────── 7. elastic vs inelastic collisions
function collisions(api: SceneAPI): Scene {
  const w = api.world;
  ground(w, -300, 300, 0);
  const rows = [
    { e: 1, y: 4.8, name: 'elastic  e = 1' },
    { e: 0.5, y: 2.4, name: 'partially elastic  e = 0.5' },
    { e: 0, y: 0, name: 'perfectly inelastic  e = 0' },
  ];
  const m1 = 1, m2 = 3, u1 = 3;
  interface Row { e: number; y: number; name: string; a: Body; b: Body; tHit: number; v1: number; v2: number; done: boolean; p0: number; k0: number }
  const R: Row[] = rows.map((r) => {
    if (r.y > 0) staticBox(w, 0, r.y - 0.15, 14, 0.3, { friction: 0, color: '#7d8ca6' });
    staticBox(w, -7.1, r.y + 0.3, 0.2, 0.6, { friction: 0, color: '#7d8ca6' });
    staticBox(w, 7.1, r.y + 0.3, 0.2, 0.6, { friction: 0, color: '#7d8ca6' });
    const a = w.addBox(-5, r.y + 0.18, 0.7, 0.36, mat('steel', { mass: m1, friction: 0, restitution: r.e, color: '#7cc4ff', vx: u1 }));
    const b = w.addBox(0.5, r.y + 0.2, 1.0, 0.4, mat('steel', { mass: m2, friction: 0, restitution: r.e, color: '#ff9f43' }));
    return { ...r, a, b, tHit: -1, v1: 0, v2: 0, done: false, p0: m1 * u1, k0: 0.5 * m1 * u1 * u1 };
  });
  return {
    view: [-7.6, -0.7, 7.6, 7.2],
    tick(t) {
      for (const r of R) {
        if (r.tHit < 0 && r.b.minX - r.a.maxX < 0.03) r.tHit = t;
        if (!r.done && r.tHit >= 0 && t - r.tHit > 0.35) {
          r.done = true;
          r.v1 = r.a.vx;
          r.v2 = r.b.vx;
        }
      }
    },
    overlay(o) {
      for (const r of R) {
        const th1 = ((m1 - r.e * m2) / (m1 + m2)) * u1;
        const th2 = ((1 + r.e) * m1 / (m1 + m2)) * u1;
        const yl = r.y + 1.75;
        o.label(-6.8, yl, `${r.name}   m₁ = ${m1} kg → u₁ = ${u1} m/s,  m₂ = ${m2} kg at rest`, '#e6ebf3', 'left');
        if (r.done) {
          const p1 = m1 * r.v1 + m2 * r.v2;
          const k1 = 0.5 * m1 * r.v1 * r.v1 + 0.5 * m2 * r.v2 * r.v2;
          o.label(-6.8, yl, `p: ${fixed(r.p0)} → ${fixed(p1)} kg·m/s    KE: ${fixed(r.k0)} → ${fixed(k1)} J (${((k1 / r.k0) * 100).toFixed(0)} %)`, '#ffd29a', 'left', 0, 20);
          o.label(-6.8, yl, `v₁′ = ${fixed(r.v1)} (theory ${fixed(th1)})   v₂′ = ${fixed(r.v2)} (theory ${fixed(th2)}) m/s`, '#9fd8ff', 'left', 0, 40);
        } else {
          o.label(-6.8, yl, `p: ${fixed(m1 * r.a.vx + m2 * r.b.vx)} kg·m/s    KE: ${fixed(0.5 * m1 * r.a.vx ** 2 + 0.5 * m2 * r.b.vx ** 2)} J`, '#ffd29a', 'left', 0, 20);
          o.label(-6.8, yl, `theory after: v₁′ = ${fixed(th1)}, v₂′ = ${fixed(th2)} m/s`, '#8794aa', 'left', 0, 40);
        }
      }
    },
  };
}

// ───────────────────────────────────────────── 8. seesaw / lever
function seesaw(api: SceneAPI): Scene {
  const w = api.world;
  ground(w);
  interface Beam { pivot: [number, number]; beam: Body; loads: { b: Body; j: Joint; m: number }[] }
  const beams: Beam[] = [];
  const mkBeam = (cx: number, loads: [number, number][]) => {
    const py = 4.2;
    staticBox(w, cx, py / 2 - 0.1, 0.3, py - 0.2, { color: '#6f7f99' });
    const beam = w.addBox(cx, py, 6.4, 0.16, mat('steel', { mass: 4, color: '#c2cedc' }));
    w.pin(null, beam, cx, py);
    const L: Beam['loads'] = [];
    for (const [d, m] of loads) {
      const s = 0.22 + 0.06 * m;
      const bx = cx + d;
      const box = w.addBox(bx, py - 1.6 - s / 2, s, s, mat('steel', { mass: m, color: m > 3 ? '#ff8a5c' : '#7cc4ff' }));
      const j = w.connect('rope', beam, bx, py, box, bx, py - 1.6);
      L.push({ b: box, j, m });
    }
    beams.push({ pivot: [cx, py], beam, loads: L });
  };
  mkBeam(-5.2, [[-1, 6], [3, 2]]);
  mkBeam(2.6, [[-1.5, 6], [3, 2]]);
  // catapult seesaw
  const fx = 10.6;
  w.addPolygon(fx, 0, [-0.55, 0, 0.55, 0, 0, 0.85], { isStatic: true, friction: 0.6, color: '#8fa3c0' });
  const half = 2.6, tilt = -Math.asin(0.85 / half) * 0.98;
  const plank = w.addBox(fx, 0.85 + 0.08, half * 2, 0.16, mat('wood', { angle: -tilt, color: '#c98a4b' }));
  // plank pinned at its centre on the apex
  plank.x = fx; plank.y = 0.85 + 0.08; plank.sync();
  w.pin(null, plank, fx, 0.85 + 0.08);
  const c = Math.cos(-tilt), s = Math.sin(-tilt);
  const lx = fx - c * (half - 0.35), ly = 0.93 - s * (half - 0.35);
  w.addBox(lx - s * 0.28, ly + c * 0.28, 0.4, 0.4, mat('wood', { angle: -tilt, friction: 1.2, color: '#ffd27a' }));
  const rx = fx + c * (half - 0.4), ry = 0.93 + s * (half - 0.4);
  w.addBox(rx, ry + 5.5, 0.7, 0.7, mat('stone', { color: '#a39a8e' }));
  return {
    view: [-9, -0.5, 14.5, 8.6],
    overlay(o) {
      const g = G(api);
      for (const bm of beams) {
        let tl = 0, tr = 0;
        for (const ld of bm.loads) {
          const [ax] = ld.j.anchorA();
          const d = ax - bm.pivot[0];
          const tau = ld.m * g * d;
          if (d < 0) tl += -tau;
          else tr += tau;
          o.label(ax, bm.pivot[1], `${ld.m} kg × ${Math.abs(d).toFixed(2)} m`, '#cfd8e6', 'center', 0, -18);
        }
        const net = tr - tl;
        o.label(bm.pivot[0], 6.6, `τ_left = ${tl.toFixed(1)} N·m   τ_right = ${tr.toFixed(1)} N·m`, '#e6ebf3', 'center');
        o.label(bm.pivot[0], 6.6, Math.abs(net) < 0.5 ? 'Στ = 0 → balanced' : `Στ = ${net.toFixed(1)} N·m → ${net > 0 ? 'clockwise' : 'counter-clockwise'}`, Math.abs(net) < 0.5 ? '#7dffb0' : '#ffb877', 'center', 0, 20);
      }
      o.label(fx, 6.6, 'catapult: a falling stone vs the lever arm', '#cfd8e6', 'center');
    },
  };
}

// ───────────────────────────────────────────── 9. friction ramp
function friction(api: SceneAPI): Scene {
  const w = api.world;
  ground(w);
  const th = (25 * Math.PI) / 180;
  const Ls = 7;
  const Lc = Ls * Math.cos(th), Lh = Ls * Math.sin(th);
  const c = Math.cos(th), s = Math.sin(th);
  const ux = c, uy = -s; // down-slope
  const nx = s, ny = c; // outward normal
  interface Racer { b: Body; name: string; theory: number; color: string; x0: number; y0: number; a: number; done: boolean; tEnd: number; lx: number; ly: number }
  const racers: Racer[] = [];
  const g = () => G(api);
  const mk = (x0: number, y0: number, kind: 'ice' | 'wood' | 'sphere' | 'disk') => {
    w.addPolygon(x0, y0, [0, 0, Lc + 0.02, 0, 0, Lh], { isStatic: true, friction: 1, color: '#8fa3c0' });
    staticBox(w, x0 + Lc + 1.6, y0 - 0.1, 3.2, 0.2, { friction: 0.6 });
    const sx = x0 + 0.6 * c, sy = y0 + Lh - 0.6 * s;
    let b: Body, name: string, theory: number, color: string;
    if (kind === 'ice' || kind === 'wood') {
      const mu = kind === 'ice' ? 0.03 : 0.3;
      color = kind === 'ice' ? '#9fe3ff' : '#c98a4b';
      b = w.addBox(sx + nx * 0.25, sy + ny * 0.25, 0.5, 0.5, mat(kind, { friction: mu * mu, angle: -th, restitution: 0 }));
      name = kind === 'ice' ? `ice block μ = ${mu}` : `wooden block μ = ${mu}`;
      theory = Math.max(0, Math.sin(th) - mu * Math.cos(th));
    } else {
      const disk = kind === 'disk';
      color = disk ? '#7dd3a8' : '#e0564f';
      b = w.addCircle(sx + nx * 0.3, sy + ny * 0.3, 0.3, mat(disk ? 'stone' : 'rubber', { friction: 0.9, disk, restitution: 0, crr: 0, color }));
      name = disk ? 'rolling cylinder (I = ½mr²)' : 'rolling sphere (I = ⅖mr²)';
      theory = disk ? (2 / 3) * Math.sin(th) : (5 / 7) * Math.sin(th);
    }
    racers.push({ b, name, theory, color, x0: b.x, y0: b.y, a: 0, done: false, tEnd: 0, lx: x0 + 0.2, ly: y0 + Lh + 1.0 });
  };
  mk(-8.6, 4.4, 'ice');
  mk(1.4, 4.4, 'sphere');
  mk(-8.6, 0, 'wood');
  mk(1.4, 0, 'disk');
  staticBox(w, -8.6 + Lc / 2 + 1, 4.3, Lc + 2.4, 0.2, { friction: 0.6, color: '#7d8ca6' });
  staticBox(w, 1.4 + Lc / 2 + 1, 4.3, Lc + 2.4, 0.2, { friction: 0.6, color: '#7d8ca6' });
  let tNow = 0;
  return {
    view: [-9.4, -0.5, 11.6, 9.2],
    tick(t) {
      tNow = t;
      for (const r of racers) {
        if (r.done || t < 0.05) continue;
        const sAlong = (r.b.x - r.x0) * ux + (r.b.y - r.y0) * uy;
        r.a = (2 * sAlong) / (t * t);
        if (sAlong > Ls - 1.3) {
          r.done = true;
          r.tEnd = t;
        }
      }
    },
    overlay(o) {
      for (const r of racers) {
        const th0 = r.theory * g();
        o.label(r.lx, r.ly, r.name, r.color, 'left');
        o.label(r.lx, r.ly, `a = ${r.a.toFixed(3)} m/s²   theory ${th0.toFixed(3)}`, '#e6ebf3', 'left', 0, 20);
        if (r.done) o.label(r.lx, r.ly, `reached the foot at t = ${r.tEnd.toFixed(2)} s`, '#8f9bb1', 'left', 0, 40);
        else if (tNow > 0) o.label(r.lx, r.ly, `t = ${tNow.toFixed(2)} s`, '#8f9bb1', 'left', 0, 40);
      }
    },
  };
}

// ───────────────────────────────────────────── 10. Rube-Goldberg contraption
function rube(api: SceneAPI): Scene {
  const w = api.world;
  ground(w);
  // stage 1: steel ball rolls down a zig-zag of ramps
  const ball = w.addCircle(-13.4, 11.15, 0.22, mat('steel', { restitution: 0.2, crr: 0.002, color: '#b8c8da' }));
  ball.label = 'start';
  wall(w, -14, 11, -9.5, 9.9);
  wall(w, -7.6, 9.2, -11.6, 8.0);
  wall(w, -13.2, 7.3, -8.2, 6.0);
  // stage 2: dominoes on a shelf
  staticBox(w, -5.05, 5.8, 6.9, 0.3, { friction: 0.6, color: '#7d8ca6' });
  const dom: Body[] = [];
  for (let i = 0; i < 9; i++) {
    const [r, g, b] = hsl(0.55 + i * 0.05, 0.6, 0.6);
    const col = '#' + [r, g, b].map((c) => c.toString(16).padStart(2, '0')).join('');
    dom.push(w.addBox(-7.4 + i * 0.6, 5.95 + 0.45, 0.13, 0.9, mat('wood', { color: col, friction: 0.45, depth: 0.4 })));
  }
  // stage 3: the last domino shoves an ice ball off the shelf, through a funnel, down a long ramp
  const ice = w.addCircle(-1.75, 6.21, 0.26, mat('ice', { restitution: 0.1 }));
  wall(w, -2.7, 4.8, -0.8, 3.0);
  wall(w, 0.9, 4.8, -0.05, 3.0);
  wall(w, -1.2, 2.5, 5.6, 0.07, 0.15, { friction: 0.3 });
  // stage 4: three hanging rubber balls pass the momentum along (a mini Newton's cradle)
  const top = 3.2, L = 2.92, rb = 0.25;
  decorBox(w, 7.5, top + 0.06, 2.2, 0.12, 0, '#566580');
  decorBox(w, 6.45, top / 2, 0.1, top, 0, '#566580');
  const cr: Body[] = [];
  for (let i = 0; i < 3; i++) {
    const x = 7.0 + i * 2 * rb;
    const b = w.addCircle(x, top - L, rb, mat('rubber', { restitution: 0.9, friction: 0.2 }));
    w.connect('rod', null, x, top, b, x, b.y);
    cr.push(b);
  }
  // stage 5: tall boards topple in a row onto a crate pyramid
  const boards: Body[] = [];
  for (let i = 0; i < 6; i++) {
    boards.push(w.addBox(9.95 + i * 0.85, 0.65, 0.12, 1.3, mat('wood', { color: i % 2 ? '#d9a066' : '#c98a4b', friction: 0.5 })));
  }
  const cs = 0.36;
  const foamCols = ['#f4d47c', '#ff8a5c', '#7cc4ff', '#b48cff', '#7dd3a8', '#ff6b8b', '#f4d47c'];
  for (let k = 0; k < 7; k++) w.addBox(15.0, cs / 2 + k * cs, cs, cs, mat('foam', { color: foamCols[k] }));
  for (let k = 0; k < 4; k++) w.addBox(15.0 + cs, cs / 2 + k * cs, cs, cs, mat('foam', { color: foamCols[6 - k] }));
  api.setParam('trails', true);
  return {
    view: [-14.8, -0.5, 16.6, 12.2],
    overlay(o) {
      const fallen = dom.filter((d) => Math.abs(Math.sin(d.a)) > 0.5).length;
      const bf = boards.filter((d) => Math.abs(Math.sin(d.a)) > 0.5).length;
      o.label(-13.4, 11.9, '① release', '#cfd8e6', 'center');
      o.label(-5, 7.6, `② dominoes ${fallen}/${dom.length}`, '#cfd8e6', 'center');
      o.label(-0.4, 5.6, '③ funnel & ramp', '#cfd8e6', 'center');
      o.label(7.5, top + 0.55, '④ momentum chain', '#cfd8e6', 'center');
      o.label(12.6, 2.4, `⑤ boards ${bf}/${boards.length} → crates`, '#cfd8e6', 'center');
      void ice;
    },
  };
}

export interface PresetEntry {
  id: string;
  label: string;
  description: string;
  build: (api: SceneAPI) => Scene;
}

export const PRESETS: PresetEntry[] = [
  { id: 'wrecking', label: 'Wrecking ball', description: 'A 9-tonne steel ball on a rope swings into a 136-crate pyramid and a stone tower', build: wrecking },
  { id: 'cradle', label: "Newton's cradle", description: 'Momentum and energy pass through the chain of touching balls (try the lift count)', build: cradle },
  { id: 'dominoes', label: 'Domino cascade', description: 'Each domino 1.2× taller than the last: a chain reaction that amplifies energy', build: dominoes },
  { id: 'galileo', label: "Galileo's race", description: 'Straight ramp vs cycloid: the brachistochrone wins, even though it is longer', build: galileo },
  { id: 'cannon', label: 'Cannon: air drag', description: 'Four shots at 22 m/s: vacuum parabola vs quadratic drag ½ρC_DAv²', build: cannon },
  { id: 'springs', label: 'Spring oscillators', description: 'Measured periods vs 2π√(m/k), plus a chaotic elastic pendulum', build: springs },
  { id: 'collisions', label: 'Collisions & momentum', description: 'Elastic, partially elastic and perfectly inelastic gliders with a momentum table', build: collisions },
  { id: 'seesaw', label: 'Levers & torque', description: 'Balanced and unbalanced beams (Στ = 0?) and a stone-powered catapult', build: seesaw },
  { id: 'friction', label: 'Sliding vs rolling', description: 'Ice and wood slide, a sphere and a cylinder roll: accelerations vs theory', build: friction },
  { id: 'rube', label: 'Rube Goldberg machine', description: 'Ramps → dominoes → lever → pendulum → tower', build: rube },
];

export function drawOverlayLabel(ctx: CanvasRenderingContext2D, cam: Camera2D, dpr: number, wx: number, wy: number, text: string, color?: string, align: 'left' | 'center' | 'right' = 'center', dx = 0, dy = 0) {
  const [sx, sy] = cam.toScreen(wx, wy);
  pill(ctx, dpr, sx + dx, sy + dy, text, color, align);
}
