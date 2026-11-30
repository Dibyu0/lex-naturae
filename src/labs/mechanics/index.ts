/**
 * LEX NATURAE — Classical Mechanics lab.
 * A real 2D rigid-body engine (engine.ts) with tools, presets, instruments and a careful renderer.
 */
import { Camera2D, drawWorldGrid } from '../../core/camera';
import { icons } from '../../core/icons';
import { fmt, drift } from '../../core/math';
import type { Lab, LabHost, ParamValue, Plot, Readout } from '../../core/types';
import { Body, Joint, World, convexHull } from './engine';
import { MATERIALS, Renderer, TRAIL_N, arrow, pill } from './render';
import { PRESETS, type Scene, type SceneAPI, drawOverlayLabel, wall } from './presets';

type Drag =
  | { kind: 'grab'; joint: Joint; body: Body }
  | { kind: 'spawn'; shape: 'circle' | 'box' | 'poly'; x0: number; y0: number; x1: number; y1: number; sx: number; sy: number }
  | { kind: 'wall'; x0: number; y0: number; x1: number; y1: number }
  | { kind: 'connect'; a: Body | null; x0: number; y0: number; x1: number; y1: number }
  | { kind: 'sling'; body: Body | null; x0: number; y0: number; x1: number; y1: number }
  | { kind: 'erase' };

interface Effect { x: number; y: number; R: number; t0: number }

const H_MAX = 1 / 60;
const MAX_BODIES = 1500;

const ICON_SLING = '<path d="M6 21V11a6 6 0 0 1 12 0v10"/><path d="M6 11l6 5 6-5"/><circle cx="12" cy="16" r="1.6" fill="currentColor"/>';
const ICON_BOX = '<rect x="4" y="7" width="13" height="13" rx="1"/><path d="M4 7l4-4h13l-4 4M21 3v13l-4 4"/>';

export default function createLab(): Lab {
  let host: LabHost;
  let canvas: HTMLCanvasElement;
  let ctx: CanvasRenderingContext2D;
  let dpr = 1;
  let vw = 1, vh = 1;
  const cam = new Camera2D({ flipY: true });
  let detachCam: () => void = () => {};
  let userCam = false;
  let plot: Plot | null = null;
  let renderer: Renderer;
  let accent = '#ff9f43';

  const world = new World();
  let scene: Scene = { view: [-10, -1, 10, 10] };
  let presetId = PRESETS[0].id;
  let t = 0;
  let plotTimer = 0;
  let eRef = 0;
  let peRef = 0;
  let selected: Body | null = null;
  let hover: Body | null = null;
  let drag: Drag | null = null;
  let mouseX = 0, mouseY = 0, mouseIn = false;
  let shift = false;
  const effects: Effect[] = [];
  let lastStepH = H_MAX / 8;
  let trailTimer = 0;

  world.onRemove = (b) => {
    if (selected === b) selected = null;
    if (hover === b) hover = null;
    if (drag && drag.kind === 'grab' && drag.body === b) drag = null;
  };

  const P = () => host.params;
  const num = (k: string) => Number(P()[k]);

  const sceneApi: SceneAPI = {
    world,
    get params() {
      return host.params;
    },
    setParam: (k, v) => host.setParam(k, v),
    effect: (x, y, R) => effects.push({ x, y, R, t0: performance.now() }),
  };

  function applyWorldParams() {
    const g = num('g');
    world.gx = 0;
    world.gy = Number.isFinite(g) ? -g : -9.81;
    world.airDensity = P().air ? num('rho') : 0;
    world.allowSleep = !!P().sleep;
    world.substeps = num('substeps') || 8;
    world.iterations = num('iters') || 1;
  }

  function rereference() {
    eRef = world.kinetic() + world.potential();
  }

  function frame(view: [number, number, number, number]) {
    const [x0, y0, x1, y1] = view;
    const L = 78, R = 36, T = 82, B = 78;
    const aw = Math.max(50, vw - L - R), ah = Math.max(50, vh - T - B);
    const zoom = Math.min(aw / Math.max(1e-6, x1 - x0), ah / Math.max(1e-6, y1 - y0));
    cam.zoom = zoom;
    const sx = L + aw / 2, sy = T + ah / 2; // screen centre of the safe area
    cam.cx = (x0 + x1) / 2 - (sx - vw / 2) / zoom;
    cam.cy = (y0 + y1) / 2 + (sy - vh / 2) / zoom;
  }

  function load(id: string) {
    const entry = PRESETS.find((p) => p.id === id) ?? PRESETS[0];
    presetId = entry.id;
    drag = null;
    selected = null;
    hover = null;
    effects.length = 0;
    world.clear();
    world.angularDamping = 0.02;
    applyWorldParams();
    host.setParamVisible('lift', presetId === 'cradle');
    try {
      scene = entry.build(sceneApi);
    } catch (e) {
      console.error(e);
      scene = { view: [-10, -1, 10, 10] };
    }
    applyWorldParams();
    t = 0;
    plotTimer = 0;
    userCam = false;
    frame(scene.view);
    rereference();
    peRef = world.potential();
    plot?.clear();
  }

  // ───────────────────────────────────────────── spawning helpers
  function newBodyOpts() {
    const m = String(P().material);
    return {
      density: num('density'),
      friction: num('friction'),
      restitution: num('restitution'),
      material: MATERIALS[m] ? m : 'wood',
      crr: 0.004,
    };
  }

  function randomPolyVerts(r: number): number[] {
    for (let tries = 0; tries < 10; tries++) {
      const n = 5 + Math.floor(Math.random() * 4);
      const pts: number[] = [];
      const sx = 0.75 + Math.random() * 0.5, sy = 0.75 + Math.random() * 0.5;
      for (let i = 0; i < n; i++) {
        const a = (i / n) * Math.PI * 2 + (Math.random() - 0.5) * 0.9;
        const rr = r * (0.7 + Math.random() * 0.3);
        pts.push(Math.cos(a) * rr * sx, Math.sin(a) * rr * sy);
      }
      const hull = convexHull(pts);
      if (hull.length >= 8) {
        // reject slivers: minimum edge length
        let ok = true;
        for (let i = 0; i < hull.length / 2; i++) {
          const j = (i + 1) % (hull.length / 2);
          if (Math.hypot(hull[2 * j] - hull[2 * i], hull[2 * j + 1] - hull[2 * i + 1]) < r * 0.18) ok = false;
        }
        if (ok) return hull;
      }
    }
    const out: number[] = [];
    for (let i = 0; i < 6; i++) out.push(Math.cos((i / 6) * Math.PI * 2) * r, Math.sin((i / 6) * Math.PI * 2) * r);
    return out;
  }

  function canSpawn() {
    if (world.bodies.length >= MAX_BODIES) {
      host.toast(`Body limit reached (${MAX_BODIES}) — erase some first`);
      return false;
    }
    return true;
  }

  function spawn(shape: 'circle' | 'box' | 'poly', x0: number, y0: number, x1: number, y1: number, dragged: boolean): Body | null {
    if (!canSpawn()) return null;
    const size = num('size');
    const o = newBodyOpts();
    let b: Body;
    if (shape === 'circle') {
      const r = dragged ? Math.max(0.03, Math.hypot(x1 - x0, y1 - y0)) : size / 2;
      b = world.addCircle(x0, y0, Math.min(r, 6), o);
    } else if (shape === 'box') {
      if (dragged) {
        const w = Math.max(0.04, Math.abs(x1 - x0)), h = Math.max(0.04, Math.abs(y1 - y0));
        b = world.addBox((x0 + x1) / 2, (y0 + y1) / 2, Math.min(w, 20), Math.min(h, 20), o);
      } else b = world.addBox(x0, y0, size, size, o);
    } else {
      const r = dragged ? Math.max(0.05, Math.hypot(x1 - x0, y1 - y0)) : size * 0.6;
      b = world.addPolygon(x0, y0, randomPolyVerts(Math.min(r, 6)), { ...o, angle: Math.random() * Math.PI * 2 });
    }
    rereference();
    return b;
  }

  function reducedMass(a: Body | null, b: Body) {
    if (!a || a.isStatic) return b.mass;
    return (a.mass * b.mass) / (a.mass + b.mass);
  }

  function makeConnector(a: Body | null, ax: number, ay: number, b: Body | null, bx: number, by: number) {
    const type = String(P().conn);
    if (a && a.isStatic) a = null;
    if (b && b.isStatic) b = null;
    if (!a && !b) {
      host.toast('Connect at least one movable body');
      return;
    }
    if (a === b) return;
    if (!b) {
      // keep the dynamic body as B
      [a, b] = [b, a];
      [ax, ay, bx, by] = [bx, by, ax, ay];
    }
    const B = b!;
    const L = Math.hypot(bx - ax, by - ay);
    if (L < 0.02) {
      host.toast('Drag further to make a connector');
      return;
    }
    if (type === 'spring') {
      const mr = reducedMass(a, B);
      let k = num('k');
      const kmax = (0.2 * mr) / (lastStepH * lastStepH);
      if (k > kmax) {
        k = kmax;
        host.toast(`Stiffness clamped to ${fmt(k, 3)} N/m for stability`);
      }
      const c = 2 * num('zeta') * Math.sqrt(k * mr);
      world.connect('spring', a, ax, ay, B, bx, by, { k, damping: c });
    } else if (type === 'rod') world.connect('rod', a, ax, ay, B, bx, by);
    else world.connect('rope', a, ax, ay, B, bx, by, { length: L * 1.02 });
    rereference();
  }

  function pinAt(x: number, y: number, motor: boolean) {
    const top = world.bodyAt(x, y, cam.px(2), false);
    if (!top) {
      host.toast('Click on a body to pin it');
      return;
    }
    let under: Body | null = null;
    for (let i = world.bodies.length - 1; i >= 0; i--) {
      const b = world.bodies[i];
      if (b === top || b.isStatic) continue;
      if (b.containsPoint(x, y)) {
        under = b;
        break;
      }
    }
    const torque = motor ? 400 * (top.I + (under ? under.I : 0)) + 40 * top.mass : 0;
    world.pin(under, top, x, y, motor ? 2.5 : 0, torque);
    host.toast(under ? 'Pinned two bodies together' : motor ? 'Motor pin (2.5 rad/s) to the world' : 'Pinned to the world');
    rereference();
  }

  function slingVelocity(d: Extract<Drag, { kind: 'sling' }>): [number, number] {
    const gain = 5;
    let vx = (d.x0 - d.x1) * gain, vy = (d.y0 - d.y1) * gain;
    const sp = Math.hypot(vx, vy);
    if (sp > 80) { vx *= 80 / sp; vy *= 80 / sp; }
    return [vx, vy];
  }

  function eraseAt(x: number, y: number) {
    const tol = cam.px(4);
    const j = world.jointNear(x, y, cam.px(7));
    if (j) world.removeJoint(j);
    const b = world.bodyAt(x, y, tol, true);
    if (b && b.tag !== 'ground') world.removeBody(b);
    if (b || j) rereference();
  }

  // ───────────────────────────────────────────── pointer
  const toWorld = (e: PointerEvent): [number, number] => {
    const r = canvas.getBoundingClientRect();
    return cam.toWorld(e.clientX - r.left, e.clientY - r.top);
  };

  const onDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    const [x, y] = toWorld(e);
    shift = e.shiftKey;
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch {
      /* synthetic events */
    }
    const tool = host.tool;
    const r = canvas.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    switch (tool) {
      case 'grab': {
        const b = world.bodyAt(x, y, cam.px(3), false);
        selected = b;
        if (b) {
          const j = new Joint('mouse', null, b);
          [j.bx, j.by] = b.toLocal(x, y);
          j.tx = x;
          j.ty = y;
          j.hertz = 5;
          j.zeta = 0.7;
          j.maxForce = 1000 * b.mass * Math.max(9.81, num('g'));
          world.addJoint(j);
          drag = { kind: 'grab', joint: j, body: b };
        } else {
          const s = world.bodyAt(x, y, cam.px(2), true);
          selected = s && s.tag !== 'ground' ? s : null;
        }
        break;
      }
      case 'circle':
      case 'box':
      case 'poly':
        drag = { kind: 'spawn', shape: tool, x0: x, y0: y, x1: x, y1: y, sx, sy };
        break;
      case 'wall':
        drag = { kind: 'wall', x0: x, y0: y, x1: x, y1: y };
        break;
      case 'connect': {
        const type = String(P().conn);
        if (type === 'pin' || type === 'motor') {
          pinAt(x, y, type === 'motor');
          break;
        }
        const a = world.bodyAt(x, y, cam.px(3), true);
        let ax = x, ay = y;
        if (a && !a.isStatic && a.shape === 'circle' && Math.hypot(x - a.x, y - a.y) < a.radius * 0.35) { ax = a.x; ay = a.y; }
        drag = { kind: 'connect', a, x0: ax, y0: ay, x1: x, y1: y };
        break;
      }
      case 'sling': {
        const b = world.bodyAt(x, y, cam.px(3), false);
        if (b) drag = { kind: 'sling', body: b, x0: b.x, y0: b.y, x1: x, y1: y };
        else drag = { kind: 'sling', body: null, x0: x, y0: y, x1: x, y1: y };
        if (b) selected = b;
        break;
      }
      case 'explode': {
        const I0 = num('blast');
        world.explode(x, y, 4, I0);
        effects.push({ x, y, R: 4, t0: performance.now() });
        rereference();
        break;
      }
      case 'erase':
        drag = { kind: 'erase' };
        eraseAt(x, y);
        break;
    }
  };

  const onMove = (e: PointerEvent) => {
    const [x, y] = toWorld(e);
    mouseX = x;
    mouseY = y;
    mouseIn = true;
    shift = e.shiftKey;
    if (!drag) {
      if (host.tool === 'grab' || host.tool === 'sling' || host.tool === 'erase' || host.tool === 'connect') {
        const b = world.bodyAt(x, y, cam.px(3), host.tool === 'erase' || host.tool === 'connect');
        hover = b && b.tag !== 'ground' ? b : null;
      } else hover = null;
      return;
    }
    switch (drag.kind) {
      case 'grab':
        drag.joint.tx = x;
        drag.joint.ty = y;
        break;
      case 'spawn':
      case 'connect':
      case 'sling':
        drag.x1 = x;
        drag.y1 = y;
        break;
      case 'wall': {
        let x1 = x, y1 = y;
        if (shift) {
          const a = Math.atan2(y - drag.y0, x - drag.x0);
          const L = Math.hypot(x - drag.x0, y - drag.y0);
          const sa = Math.round(a / (Math.PI / 12)) * (Math.PI / 12);
          x1 = drag.x0 + Math.cos(sa) * L;
          y1 = drag.y0 + Math.sin(sa) * L;
        }
        drag.x1 = x1;
        drag.y1 = y1;
        break;
      }
      case 'erase':
        eraseAt(x, y);
        break;
    }
  };

  const onUp = (e: PointerEvent) => {
    if (e.type === 'pointerup' && e.button !== 0) return;
    const d = drag;
    drag = null;
    if (!d) return;
    const r = canvas.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    switch (d.kind) {
      case 'grab':
        world.removeJoint(d.joint);
        rereference();
        break;
      case 'spawn': {
        const dragged = Math.hypot(sx - d.sx, sy - d.sy) > 6;
        const b = spawn(d.shape, d.x0, d.y0, d.x1, d.y1, dragged);
        if (b) selected = b;
        break;
      }
      case 'wall': {
        const L = Math.hypot(d.x1 - d.x0, d.y1 - d.y0);
        if (L < 0.1) {
          host.toast('Drag to draw a wall or ramp');
          break;
        }
        if (!canSpawn()) break;
        wall(world, d.x0, d.y0, d.x1, d.y1, Math.max(0.1, Math.min(0.25, cam.px(10))));
        world.wakeAll();
        break;
      }
      case 'connect': {
        let b = world.bodyAt(d.x1, d.y1, cam.px(3), true);
        let bx = d.x1, by = d.y1;
        if (b && !b.isStatic && b.shape === 'circle' && Math.hypot(bx - b.x, by - b.y) < b.radius * 0.35) { bx = b.x; by = b.y; }
        if (b === d.a && b && !b.isStatic) b = null;
        makeConnector(d.a, d.x0, d.y0, b, bx, by);
        break;
      }
      case 'sling': {
        const [vx, vy] = slingVelocity(d);
        if (Math.hypot(vx, vy) < 0.3) break;
        let b = d.body;
        if (!b) b = spawn('circle', d.x0, d.y0, d.x0, d.y0, false);
        if (b && world.bodies.includes(b)) {
          b.vx = vx;
          b.vy = vy;
          b.awake = true;
          b.sleepTime = 0;
          selected = b;
          rereference();
        }
        break;
      }
      case 'erase':
        break;
    }
  };

  const onLeave = () => {
    mouseIn = false;
    hover = null;
  };

  // ───────────────────────────────────────────── trails
  function updateTrails() {
    const on = !!P().trails;
    const minD = cam.px(2.5);
    for (const b of world.bodies) {
      if (b.isStatic) continue;
      if (!on) {
        b.trailLen = 0;
        continue;
      }
      if (!b.trail) b.trail = new Float32Array(TRAIL_N * 2);
      const tr = b.trail;
      const moving = b.awake && Math.hypot(b.vx, b.vy) > 0.08;
      if (moving) {
        const k = (b.trailHead - 1 + TRAIL_N) % TRAIL_N;
        if (b.trailLen === 0 || Math.hypot(tr[2 * k] - b.x, tr[2 * k + 1] - b.y) > minD) {
          tr[2 * b.trailHead] = b.x;
          tr[2 * b.trailHead + 1] = b.y;
          b.trailHead = (b.trailHead + 1) % TRAIL_N;
          b.trailLen = Math.min(TRAIL_N, b.trailLen + 1);
        }
      } else if (b.trailLen > 0) b.trailLen--;
    }
  }

  // ───────────────────────────────────────────── overlays
  function drawToolOverlay() {
    const px = cam.px(1);
    const d = drag;
    ctx.save();
    cam.apply(ctx, dpr);
    if (d && d.kind === 'grab') {
      const [bx, by] = d.joint.anchorB();
      ctx.setLineDash([px * 4, px * 4]);
      ctx.strokeStyle = 'rgba(255,255,255,0.65)';
      ctx.lineWidth = px * 1.4;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(d.joint.tx, d.joint.ty);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = accent;
      ctx.beginPath();
      ctx.arc(bx, by, px * 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = accent;
      ctx.beginPath();
      ctx.arc(d.joint.tx, d.joint.ty, px * 6, 0, Math.PI * 2);
      ctx.stroke();
    } else if (d && d.kind === 'spawn') {
      ctx.strokeStyle = accent;
      ctx.fillStyle = 'rgba(255,159,67,0.12)';
      ctx.lineWidth = px * 1.5;
      ctx.setLineDash([px * 5, px * 4]);
      ctx.beginPath();
      if (d.shape === 'box') ctx.rect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0));
      else ctx.arc(d.x0, d.y0, Math.hypot(d.x1 - d.x0, d.y1 - d.y0), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
    } else if (d && d.kind === 'wall') {
      const L = Math.hypot(d.x1 - d.x0, d.y1 - d.y0);
      if (L > 1e-3) {
        const th = Math.max(0.1, Math.min(0.25, cam.px(10)));
        const ux = (d.x1 - d.x0) / L, uy = (d.y1 - d.y0) / L;
        ctx.fillStyle = 'rgba(143,163,192,0.25)';
        ctx.strokeStyle = '#8fa3c0';
        ctx.lineWidth = px * 1.5;
        ctx.beginPath();
        ctx.moveTo(d.x0 - (uy * th) / 2, d.y0 + (ux * th) / 2);
        ctx.lineTo(d.x1 - (uy * th) / 2, d.y1 + (ux * th) / 2);
        ctx.lineTo(d.x1 + (uy * th) / 2, d.y1 - (ux * th) / 2);
        ctx.lineTo(d.x0 + (uy * th) / 2, d.y0 - (ux * th) / 2);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    } else if (d && d.kind === 'connect') {
      const type = String(P().conn);
      ctx.strokeStyle = type === 'spring' ? '#ffd27a' : type === 'rope' ? '#b8955c' : '#9fb0c8';
      ctx.lineWidth = px * 2;
      ctx.setLineDash([px * 6, px * 4]);
      ctx.beginPath();
      ctx.moveTo(d.x0, d.y0);
      ctx.lineTo(d.x1, d.y1);
      ctx.stroke();
      ctx.setLineDash([]);
      for (const [x, y] of [[d.x0, d.y0], [d.x1, d.y1]]) {
        ctx.fillStyle = '#fff';
        ctx.beginPath();
        ctx.arc(x, y, px * 3, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (d && d.kind === 'sling') {
      const [vx, vy] = slingVelocity(d);
      const sp = Math.hypot(vx, vy);
      const b = d.body;
      const ox = b ? b.x : d.x0, oy = b ? b.y : d.y0;
      // elastic band
      ctx.strokeStyle = 'rgba(255,120,120,0.8)';
      ctx.lineWidth = px * 2;
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(d.x1, d.y1);
      ctx.stroke();
      if (!b) {
        ctx.strokeStyle = accent;
        ctx.setLineDash([px * 4, px * 3]);
        ctx.beginPath();
        ctx.arc(ox, oy, num('size') / 2, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      if (sp > 0.3) {
        arrow(ctx, ox, oy, ox + vx * 0.15, oy + vy * 0.15, px, accent, 2.4);
        // trajectory preview (gravity + quadratic drag), point-mass approximation
        const r = b ? b.radius : num('size') / 2;
        const m = b ? b.mass : num('density') * (4 / 3) * Math.PI * r * r * r;
        const A = b && b.shape === 'poly' ? 2 * b.radius * b.depth * 0.7 : Math.PI * r * r;
        const cd = b ? b.cd : 0.47;
        const kq = world.airDensity > 0 && (!b || b.dragScale > 0) ? (0.5 * world.airDensity * cd * A) / Math.max(m, 1e-6) : 0;
        let x = ox, y = oy, ux = vx, uy = vy;
        const dt = 1 / 60;
        ctx.fillStyle = 'rgba(255,200,140,0.85)';
        const [bx0, by0] = cam.bounds();
        for (let i = 0; i < 360; i++) {
          const s = Math.hypot(ux, uy);
          ux += (world.gx - kq * s * ux) * dt;
          uy += (world.gy - kq * s * uy) * dt;
          x += ux * dt;
          y += uy * dt;
          if (y < by0 - 1 || x < bx0 - 50) break;
          if (i % 3 === 0) {
            if (i > 6) {
              const hit = world.bodyAt(x, y, 0, true);
              if (hit && hit.isStatic && hit.mask !== 0) break;
            }
            ctx.globalAlpha = Math.max(0.15, 1 - i / 360);
            ctx.beginPath();
            ctx.arc(x, y, px * 2, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.globalAlpha = 1;
      }
    } else if (!d && mouseIn && (host.tool === 'circle' || host.tool === 'box' || host.tool === 'poly')) {
      // ghost of the body that a click would spawn
      const s = num('size');
      ctx.strokeStyle = 'rgba(255,159,67,0.5)';
      ctx.lineWidth = px * 1.2;
      ctx.setLineDash([px * 4, px * 4]);
      ctx.beginPath();
      if (host.tool === 'box') ctx.rect(mouseX - s / 2, mouseY - s / 2, s, s);
      else ctx.arc(mouseX, mouseY, host.tool === 'circle' ? s / 2 : s * 0.6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    } else if (!d && mouseIn && host.tool === 'explode') {
      ctx.strokeStyle = 'rgba(255,120,80,0.35)';
      ctx.lineWidth = px * 1.2;
      ctx.setLineDash([px * 3, px * 5]);
      ctx.beginPath();
      ctx.arc(mouseX, mouseY, 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();

    // screen-space labels for drags
    if (d && d.kind === 'sling') {
      const [vx, vy] = slingVelocity(d);
      const [sx, sy] = cam.toScreen(d.x1, d.y1);
      pill(ctx, dpr, sx + 14, sy + 18, `v = ${fmt(Math.hypot(vx, vy), 3)} m/s  θ = ${((Math.atan2(vy, vx) * 180) / Math.PI).toFixed(0)}°`, '#ffd29a', 'left');
    } else if (d && d.kind === 'wall') {
      const L = Math.hypot(d.x1 - d.x0, d.y1 - d.y0);
      const [sx, sy] = cam.toScreen(d.x1, d.y1);
      pill(ctx, dpr, sx + 14, sy + 18, `${L.toFixed(2)} m  ∠ ${((Math.atan2(d.y1 - d.y0, d.x1 - d.x0) * 180) / Math.PI).toFixed(1)}°${shift ? '' : '  (Shift: snap 15°)'}`, '#cfd8e6', 'left');
    } else if (d && d.kind === 'spawn') {
      const [sx, sy] = cam.toScreen(d.x1, d.y1);
      const txt = d.shape === 'box' ? `${Math.abs(d.x1 - d.x0).toFixed(2)} × ${Math.abs(d.y1 - d.y0).toFixed(2)} m` : `r = ${Math.hypot(d.x1 - d.x0, d.y1 - d.y0).toFixed(2)} m`;
      pill(ctx, dpr, sx + 14, sy + 18, txt, '#cfd8e6', 'left');
    } else if (d && d.kind === 'connect') {
      const [sx, sy] = cam.toScreen(d.x1, d.y1);
      pill(ctx, dpr, sx + 14, sy + 18, `${String(P().conn)}  L = ${Math.hypot(d.x1 - d.x0, d.y1 - d.y0).toFixed(2)} m`, '#cfd8e6', 'left');
    } else if (d && d.kind === 'grab') {
      const b = d.body;
      const [sx, sy] = cam.toScreen(d.joint.tx, d.joint.ty);
      pill(ctx, dpr, sx + 14, sy + 18, `${fmt(b.mass, 3)} kg · ${fmt(Math.hypot(b.vx, b.vy), 3)} m/s`, '#cfd8e6', 'left');
    }
  }

  function drawEffects() {
    const now = performance.now();
    ctx.save();
    cam.apply(ctx, dpr);
    ctx.globalCompositeOperation = 'lighter';
    for (let i = effects.length - 1; i >= 0; i--) {
      const e = effects[i];
      const age = (now - e.t0) / 1000;
      if (age > 0.7 || age < 0) {
        effects.splice(i, 1);
        continue;
      }
      const k = age / 0.7;
      const R = e.R * (0.15 + 0.85 * Math.sqrt(k));
      const g = ctx.createRadialGradient(e.x, e.y, 0, e.x, e.y, R);
      g.addColorStop(0, `rgba(255,230,180,${(0.55 * (1 - k)).toFixed(3)})`);
      g.addColorStop(0.4, `rgba(255,140,60,${(0.35 * (1 - k)).toFixed(3)})`);
      g.addColorStop(1, 'rgba(255,80,30,0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(e.x, e.y, R, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = `rgba(255,200,150,${(0.7 * (1 - k)).toFixed(3)})`;
      ctx.lineWidth = cam.px(2.5 * (1 - k) + 0.5);
      ctx.beginPath();
      ctx.arc(e.x, e.y, R, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawSelection() {
    const b = selected;
    if (!b) return;
    const [sx, sy] = cam.toScreen(b.x, b.maxY);
    const ke = b.kinetic();
    const lines = b.isStatic
      ? ['static body', `μ = ${b.friction.toFixed(2)}  e = ${b.restitution.toFixed(2)}`]
      : [
          `${MATERIALS[b.material]?.label ?? b.material} · m = ${fmt(b.mass, 3)} kg · I = ${fmt(b.I, 3)} kg·m²`,
          `|v| = ${fmt(Math.hypot(b.vx, b.vy), 3)} m/s · ω = ${fmt(b.w, 3)} rad/s`,
          `KE = ${fmt(ke, 3)} J (rotational ${fmt(0.5 * b.I * b.w * b.w, 3)} J)`,
        ];
    lines.forEach((l, i) => pill(ctx, dpr, sx, sy - 18 - (lines.length - 1 - i) * 21, l, i === 0 ? accent : '#e6ebf3', 'center'));
  }

  // ───────────────────────────────────────────── lab
  const lab: Lab = {
    params: [
      { type: 'range', key: 'g', label: 'Gravity g', min: 0, max: 30, step: 0.01, value: 9.81, unit: 'm/s²', group: 'World', help: 'Uniform gravitational field (Earth 9.81, Moon 1.62, Mars 3.71).' },
      { type: 'toggle', key: 'air', label: 'Air drag', value: false, group: 'World', help: 'Quadratic drag F = ½ρC_D A v² on every body (spheres C_D = 0.47, boxes 1.05).' },
      { type: 'range', key: 'rho', label: 'Air density ρ', min: 0.01, max: 1000, value: 1.225, unit: 'kg/m³', scale: 'log', digits: 3, group: 'World', help: 'Sea-level air is 1.225 kg/m³; 1000 mimics water (no buoyancy).' },
      { type: 'toggle', key: 'sleep', label: 'Allow sleeping', value: true, group: 'World', help: 'Islands of bodies at rest for 0.6 s are frozen until something touches them.' },
      { type: 'select', key: 'lift', label: 'Cradle: balls lifted', value: '1', options: [{ value: '1', label: '1 ball' }, { value: '2', label: '2 balls' }, { value: '3', label: '3 balls' }], group: 'World', hidden: true },
      { type: 'range', key: 'substeps', label: 'Sub-steps', min: 1, max: 16, step: 1, value: 8, group: 'Solver', help: 'Soft-step sub-steps per 1/60 s frame: more = stiffer stacks and joints.' },
      { type: 'range', key: 'iters', label: 'Velocity iterations', min: 1, max: 8, step: 1, value: 1, group: 'Solver', help: 'Sequential-impulse passes per sub-step (solve and relax).' },
      {
        type: 'select', key: 'material', label: 'Material', value: 'wood', group: 'New bodies',
        options: Object.entries(MATERIALS).map(([k, m]) => ({ value: k, label: m.label })),
        help: 'Sets density, friction and restitution below (and the colour).',
      },
      { type: 'range', key: 'density', label: 'Density', min: 10, max: 20000, value: 650, unit: 'kg/m³', scale: 'log', digits: 4, group: 'New bodies', help: 'Circles are spheres; polygons are prisms with depth √area.' },
      { type: 'range', key: 'friction', label: 'Friction μ', min: 0, max: 1.5, step: 0.01, value: 0.55, group: 'New bodies', help: 'Coulomb coefficient; pairs combine as √(μ₁μ₂).' },
      { type: 'range', key: 'restitution', label: 'Restitution e', min: 0, max: 1, step: 0.01, value: 0.2, group: 'New bodies', help: 'Newton’s coefficient; pairs use max(e₁, e₂). Impacts slower than 0.35 m/s are inelastic.' },
      { type: 'range', key: 'size', label: 'Size', min: 0.1, max: 3, step: 0.01, value: 0.6, unit: 'm', group: 'New bodies', help: 'Side / diameter for click-spawned bodies (drag to size them freely).' },
      {
        type: 'select', key: 'conn', label: 'Connector type', value: 'spring', group: 'Connectors',
        options: [
          { value: 'spring', label: 'Spring (Hooke)' },
          { value: 'rod', label: 'Rigid rod' },
          { value: 'rope', label: 'Rope (max length)' },
          { value: 'pin', label: 'Pin / hinge' },
          { value: 'motor', label: 'Motor pin' },
        ],
        help: 'What the Connect tool creates.',
      },
      { type: 'range', key: 'k', label: 'Spring stiffness k', min: 10, max: 1e6, value: 2000, unit: 'N/m', scale: 'log', digits: 3, group: 'Connectors' },
      { type: 'range', key: 'zeta', label: 'Spring damping ratio ζ', min: 0, max: 2, step: 0.01, value: 0.05, group: 'Connectors', help: 'c = 2ζ√(k·m_red). ζ = 1 is critical damping.' },
      { type: 'range', key: 'blast', label: 'Blast impulse', min: 50, max: 30000, value: 2500, unit: 'N·s/m²', scale: 'log', digits: 3, group: 'Connectors', help: 'Impulse per exposed area at the centre of an explosion (radius 4 m, (1−d/R)² falloff).' },
      { type: 'toggle', key: 'vel', label: 'Velocity vectors', value: false, group: 'Display' },
      { type: 'toggle', key: 'contacts', label: 'Contact points & normals', value: false, group: 'Display' },
      { type: 'toggle', key: 'com', label: 'Centre-of-mass markers', value: false, group: 'Display' },
      { type: 'toggle', key: 'trails', label: 'Motion trails', value: true, group: 'Display' },
      { type: 'toggle', key: 'forces', label: 'Force arrows (weight, contact)', value: false, group: 'Display' },
      { type: 'toggle', key: 'sleeptint', label: 'Sleeping tint', value: false, group: 'Display' },
      { type: 'button', key: 'clear', label: 'Remove all movable bodies', group: 'Display' },
    ],
    tools: [
      { id: 'grab', label: 'Grab / select', icon: icons.hand, hint: 'Drag a body with a soft mouse spring · click to inspect mass, v, ω, KE · Del removes the selection' },
      { id: 'circle', label: 'Spawn ball', icon: icons.circle, hint: 'Click to drop a ball (size from params) · drag to set its radius' },
      { id: 'box', label: 'Spawn box', icon: ICON_BOX, hint: 'Click to drop a box · drag corner to corner for any rectangle' },
      { id: 'poly', label: 'Spawn polygon', icon: icons.polygon, hint: 'Click for a random convex polygon · drag to set its size' },
      { id: 'wall', label: 'Draw wall / ramp', icon: icons.wall, hint: 'Drag a line to build a static wall or ramp · hold Shift to snap to 15°' },
      { id: 'connect', label: 'Connect', icon: icons.spring, hint: 'Drag between two bodies (or body ↔ empty space = world) for a spring / rod / rope · pin types: click a body' },
      { id: 'sling', label: 'Sling launcher', icon: ICON_SLING, hint: 'Drag back from a body (or empty space for a new ball) and release to fire · dots = predicted trajectory' },
      { id: 'explode', label: 'Explosion', icon: icons.explode, hint: 'Click to detonate: radial impulse ∝ exposed area with (1−d/R)² falloff' },
      { id: 'erase', label: 'Eraser', icon: icons.eraser, hint: 'Click or drag over bodies and connectors to delete them' },
    ],
    presets: PRESETS.map((p) => ({ id: p.id, label: p.label, description: p.description })),
    equations: [
      { name: 'Newton–Euler equations', tex: 'm\\,\\dot{\\vec v} = m\\vec g + \\sum_i \\vec F_i, \\qquad I\\,\\dot\\omega = \\sum_i (\\vec r_i \\times \\vec F_i)_z', caption: 'Each rigid body translates with its centre of mass and spins about it. Mass and moment of inertia come from density and shape (spheres: I = ⅖mr²).' },
      { name: 'Non-penetration (contact impulses)', tex: '\\Delta\\lambda_n = -m_{\\text{eff}}\\,(\\vec v_{\\text{rel}}\\cdot\\hat n + b), \\qquad \\lambda_n \\ge 0', caption: 'Sequential impulses: every contact point gets an impulse along its normal, accumulated and clamped so contacts push but never pull. b is the soft position-correction bias.' },
      { name: 'Coulomb friction', tex: '|\\lambda_t| \\le \\mu\\,\\lambda_n', caption: 'The tangential impulse opposes sliding but is capped at μ times the normal impulse. Below the cap bodies stick or roll; at the cap they slide.' },
      { name: 'Newton’s law of restitution', tex: 'v_n^{+} = -e\\,v_n^{-}', caption: 'Approaching contacts are processed as collisions, iterated until none approach, so impulses travel along chains. This is why the cradle works.' },
      { name: 'Hooke spring with damping', tex: 'F = -k\\,(L-L_0) - c\\,\\dot L, \\qquad T = 2\\pi\\sqrt{m/k}', caption: 'Springs are explicit forces integrated symplectically, so an undamped oscillator keeps both its energy and its period.' },
      { name: 'Quadratic air drag', tex: '\\vec F_D = -\\tfrac12\\,\\rho\\,C_D\\,A\\,|\\vec v|\\,\\vec v', caption: 'A is the frontal area perpendicular to the motion. Light, large bodies reach terminal velocity quickly.' },
      { name: 'Mechanical energy', tex: 'E = \\sum \\tfrac12 m v^2 + \\tfrac12 I\\omega^2 + m g y + \\tfrac12 k x^2', caption: 'Conserved when there is no friction, drag or inelastic impact. The plot shows where the energy goes.' },
      { name: 'Brachistochrone (cycloid)', tex: 'x = R(\\theta - \\sin\\theta),\\; y = -R(1-\\cos\\theta), \\qquad t_{\\text{bottom}} = \\pi\\sqrt{R/g}', caption: 'The curve of fastest descent. It is also a tautochrone: the time to reach the bottom does not depend on where you start.' },
    ],
    about: `
      <p>This lab runs a real 2D rigid-body engine written for it, in the lineage of Erin Catto’s Box2D. Bodies are circles (with sphere mass and inertia), convex polygons (prisms of depth √area) and static walls and segments. Collision detection uses a sweep-and-prune broadphase, the separating-axis test with reference-face clipping (two-point manifolds) and velocity-scaled speculative contacts, which stop fast bodies tunnelling through each other.</p>
      <p>The solver uses <b>sub-stepped sequential impulses</b>, by default 8 sub-steps per 1/60 s frame, with warm starting, accumulated-impulse clamping, Coulomb friction and rolling resistance. Penetration is corrected by a <i>soft-step</i> constraint, a stiff mass–spring–damper, followed by a rigid relax pass that adds no energy. Restitution is handled in a separate collision pass (Guendelman-style) that repeats until no contact is approaching, so momentum travels along chains of touching bodies. Joints are soft constraints: pins and motors, rods, ropes and the mouse spring. Springs are explicit Hooke forces, integrated symplectically. Islands of resting bodies go to sleep.</p>
      <p>Approximations: the world is a 2D slice, and air drag uses a 3D frontal area. Very thin, very fast bodies have no continuous collision against each other. Impacts slower than 0.35 m/s are treated as inelastic.</p>
      <ul>
        <li>In <b>Newton’s cradle</b>, set “balls lifted” to 2 or 3 and the same number fly out the other side.</li>
        <li>In <b>Galileo’s race</b>, lower g to the Moon’s 1.62. Both times scale by √(g₀/g), but the cycloid still wins.</li>
        <li>Build a pendulum: choose Connect → Rigid rod and drag from empty space to a ball. Its period should match 2π√(L/g).</li>
        <li>Turn on air drag, set ρ = 1000 and drop foam and steel balls side by side.</li>
      </ul>`,

    mount(h) {
      host = h;
      canvas = document.createElement('canvas');
      canvas.style.touchAction = 'none';
      host.container.append(canvas);
      ctx = canvas.getContext('2d')!;
      renderer = new Renderer();
      accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#ff9f43';
      detachCam = cam.attach(canvas, { minZoom: 2, maxZoom: 2000, onChange: () => (userCam = true) });
      canvas.addEventListener('pointerdown', onDown);
      canvas.addEventListener('pointermove', onMove);
      canvas.addEventListener('pointerup', onUp);
      canvas.addEventListener('pointercancel', onUp);
      canvas.addEventListener('pointerleave', onLeave);
      plot = host.createPlot({
        title: 'Energy vs time (J) · ΔPE, ΔE relative to t = 0',
        type: 'line',
        series: [
          { name: 'KE', color: '#ff9f43' },
          { name: 'ΔPE', color: '#7cc4ff' },
          { name: 'ΔE total', color: '#e6ebf3', dashed: true },
        ],
        xLabel: 's',
        yLabel: 'J',
        maxPoints: 600,
        height: 150,
      });
      applyWorldParams();
    },

    unmount() {
      detachCam();
      canvas.removeEventListener('pointerdown', onDown);
      canvas.removeEventListener('pointermove', onMove);
      canvas.removeEventListener('pointerup', onUp);
      canvas.removeEventListener('pointercancel', onUp);
      canvas.removeEventListener('pointerleave', onLeave);
      world.clear();
      drag = null;
    },

    resize(w, h, d) {
      dpr = d;
      vw = Math.max(1, w);
      vh = Math.max(1, h);
      canvas.width = Math.max(1, Math.round(w * d));
      canvas.height = Math.max(1, Math.round(h * d));
      const cx = cam.cx, cy = cam.cy;
      cam.setViewport(vw, vh);
      if (!userCam) frame(scene.view);
      else {
        cam.cx = cx;
        cam.cy = cy;
      }
    },

    update(dt) {
      if (!(dt > 0)) return;
      applyWorldParams();
      const n = Math.min(10, Math.max(1, Math.ceil(dt / H_MAX - 1e-6)));
      const H = Math.min(dt / n, H_MAX);
      const t0 = performance.now();
      for (let i = 0; i < n; i++) {
        try {
          world.step(H);
        } catch (e) {
          console.error(e);
        }
        t += H;
        lastStepH = H / Math.max(1, world.substeps);
        try {
          scene.tick?.(t, H);
        } catch (e) {
          console.error(e);
        }
        if (performance.now() - t0 > 30) break; // never freeze the tab
      }
      trailTimer += dt;
      if (trailTimer > 1 / 90) {
        trailTimer = 0;
        updateTrails();
      }
      plotTimer += dt;
      if (plot && plotTimer > 1 / 15) {
        plotTimer = 0;
        const ke = world.kinetic();
        const pe = world.potential() - peRef;
        plot.push(t, [ke, pe, ke + pe - (eRef - peRef)]);
      }
    },

    render() {
      if (!ctx) return;
      const W = canvas.width, Hh = canvas.height;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = '#05070b';
      ctx.fillRect(0, 0, W, Hh);
      if (W < 2 || Hh < 2) return;
      // vignette glow
      const vg = ctx.createRadialGradient(W * 0.5, Hh * 0.38, 0, W * 0.5, Hh * 0.45, Math.max(W, Hh) * 0.75);
      vg.addColorStop(0, 'rgba(40,52,78,0.22)');
      vg.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = vg;
      ctx.fillRect(0, 0, W, Hh);
      drawWorldGrid(ctx, cam, dpr, { unit: 'm' });
      renderer.draw(ctx, cam, dpr, world, {
        vel: !!P().vel,
        contacts: !!P().contacts,
        com: !!P().com,
        trails: !!P().trails,
        forces: !!P().forces,
        sleepTint: !!P().sleeptint,
        selected,
        hover: drag ? null : hover,
        accent,
        time: t,
        h: lastStepH,
        gx: world.gx,
        gy: world.gy,
      });
      drawEffects();
      try {
        scene.overlay?.({
          ctx,
          cam,
          dpr,
          px: cam.px(1),
          t,
          label: (wx, wy, text, color, align, dx, dy) => drawOverlayLabel(ctx, cam, dpr, wx, wy, text, color, align, dx, dy),
        });
      } catch (e) {
        console.error(e);
      }
      drawToolOverlay();
      drawSelection();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    },

    onParam(key: string, value: ParamValue) {
      if (key === 'material') {
        const m = MATERIALS[String(value)];
        if (m) {
          host.setParam('density', m.density, true);
          host.setParam('friction', m.friction, true);
          host.setParam('restitution', m.restitution, true);
        }
      } else if (key === 'g' || key === 'air' || key === 'rho' || key === 'sleep') {
        applyWorldParams();
        world.wakeAll();
        rereference();
        if (key === 'g') peRef = world.potential();
      } else if (key === 'lift') {
        if (presetId === 'cradle') load('cradle');
      } else if (key === 'clear') {
        for (const b of world.bodies.slice()) if (!b.isStatic) world.removeBody(b);
        rereference();
      }
    },

    onTool() {
      if (drag && drag.kind === 'grab') world.removeJoint(drag.joint);
      drag = null;
      hover = null;
    },

    loadPreset(id) {
      load(id);
    },

    reset() {
      load(presetId);
    },

    readouts(): Readout[] {
      let dyn = 0, awake = 0;
      for (const b of world.bodies) {
        if (b.isStatic) continue;
        dyn++;
        if (b.awake) awake++;
      }
      const ke = world.kinetic();
      const pe = world.potential();
      const E = ke + pe;
      const [px, py] = world.momentum();
      const out: Readout[] = [
        { label: 'Bodies · awake', value: `${dyn} · ${awake}` },
        { label: 'Contacts (points)', value: `${world.stats.contacts} (${world.stats.points})` },
        { label: 'Kinetic (trans+rot)', value: fmt(ke), unit: 'J', color: '#ffb877' },
        { label: 'Potential (y = 0)', value: fmt(pe), unit: 'J', color: '#9fd0ff' },
        { label: 'Total E · drift', value: `${fmt(E)} · ${drift(E, eRef)}`, unit: 'J' },
        { label: 'Momentum |p|', value: fmt(Math.hypot(px, py)), unit: 'kg·m/s' },
        { label: 'Ang. mom. L₀', value: fmt(world.angularMomentum()), unit: 'kg·m²/s' },
      ];
      const s = selected;
      if (s && !s.isStatic && world.bodies.includes(s)) {
        out.push({ label: 'Selected m · KE', value: `${fmt(s.mass, 3)} kg · ${fmt(s.kinetic(), 3)} J`, color: accent });
        out.push({ label: 'Selected |v| · ω', value: `${fmt(Math.hypot(s.vx, s.vy), 3)} m/s · ${fmt(s.w, 3)} rad/s`, color: accent });
      } else if (scene.hud) {
        try {
          out.push(...scene.hud().slice(0, 2));
        } catch {
          /* ignore */
        }
      }
      return out;
    },

    clock: () => `t = ${t.toFixed(2)} s`,

    onKey(e) {
      if ((e.key === 'Delete' || e.key === 'Backspace') && selected && !selected.isStatic) {
        world.removeBody(selected);
        selected = null;
        rereference();
        return true;
      }
      if (e.key === 'Escape') {
        if (drag && drag.kind === 'grab') world.removeJoint(drag.joint);
        drag = null;
        selected = null;
        return true;
      }
      return false;
    },
  };
  return lab;
}
