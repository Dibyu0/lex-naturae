/** Shared types and helpers for the per-system simulations of the chaos lab. */
import type { Camera2D } from '../../core/camera';
import type { LabHost, ParamValue, Plot, PlotOptions, Readout } from '../../core/types';
import type { Rect, RGB } from './draw';

export interface Env {
  host: LabHost;
  ctx: CanvasRenderingContext2D;
  cam: Camera2D;
  /** viewport in CSS px */
  W: number;
  H: number;
  dpr: number;
  accent: string;
  accentRGB: RGB;
  /** apparatus area (CSS px), already avoiding HUD / palette / transport and the inset */
  main: Rect;
  /** in-canvas instrument panel, or null when hidden */
  inset: Rect | null;
  /** create an inspector plot owned by the active system */
  plot(opts: PlotOptions): Plot;
  /** wall-clock deadline (performance.now) for background work this frame */
  deadline: number;
  /** param getters */
  num(key: string): number;
  bool(key: string): boolean;
  str(key: string): string;
  /** request the shell to refit the camera (e.g. after a length change) */
  refit(): void;
}

export interface Ptr {
  /** CSS px within the viewport */
  sx: number;
  sy: number;
  /** world coordinates through the 2-D camera */
  wx: number;
  wy: number;
  shift: boolean;
}

export type InsetMode = 'none' | 'side' | 'large';

export interface Sim {
  /** param keys shown while this system is active (besides the always-visible ones) */
  readonly params: string[];
  insetMode(): InsetMode;
  /** world rectangle [x0, y0, x1, y1] to frame in the main area */
  frame(): [number, number, number, number];
  reset(): void;
  update(dt: number): void;
  render(): void;
  readouts(): Readout[];
  clock?(): string;
  onParam?(key: string, v: ParamValue): void;
  /** pointer: return true to capture the drag */
  down?(p: Ptr, tool: string): boolean;
  move?(p: Ptr, tool: string): void;
  up?(p: Ptr, tool: string): void;
  hover?(p: Ptr, tool: string): void;
  clearTrails?(): void;
  dispose?(): void;
}

/** Ring buffer of 2-D points (world units) with a per-point scalar. */
export class Trail {
  readonly cap: number;
  xs: Float32Array;
  ys: Float32Array;
  vs: Float32Array;
  head = 0;
  len = 0;
  constructor(cap: number) {
    this.cap = cap;
    this.xs = new Float32Array(cap);
    this.ys = new Float32Array(cap);
    this.vs = new Float32Array(cap);
  }
  push(x: number, y: number, v = 0) {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    this.xs[this.head] = x;
    this.ys[this.head] = y;
    this.vs[this.head] = v;
    this.head = (this.head + 1) % this.cap;
    if (this.len < this.cap) this.len++;
  }
  clear() {
    this.len = 0;
    this.head = 0;
  }
  /** index of the i-th oldest point */
  idx(i: number) {
    return (this.head - this.len + i + this.cap * 2) % this.cap;
  }
}

/** Time-stepping accumulator with a fixed step and a wall-clock cap. */
export class Stepper {
  acc = 0;
  /** run `fn` for each fixed step of size h covering dt; returns sim time actually advanced */
  run(dt: number, h: number, deadline: number, fn: () => void): number {
    this.acc += dt;
    let n = 0;
    let done = 0;
    while (this.acc >= h) {
      fn();
      this.acc -= h;
      done += h;
      n++;
      if ((n & 63) === 0 && performance.now() > deadline) {
        this.acc = 0; // drop the backlog: sim slows down rather than freezing the tab
        break;
      }
    }
    return done;
  }
}

/** world → screen helper bound to a camera */
export function ws(cam: Camera2D) {
  return (x: number, y: number): [number, number] => cam.toScreen(x, y);
}

export const deg = (r: number) => (r * 180) / Math.PI;
export const rad = (d: number) => (d * Math.PI) / 180;

/** draw a polyline trail in world space with per-segment colour (batched in chunks) */
export function drawTrail(
  ctx: CanvasRenderingContext2D,
  cam: Camera2D,
  tr: Trail,
  color: (u: number, v: number) => string,
  width: number,
  chunk = 12,
  widthFade = true,
) {
  const n = tr.len;
  if (n < 2) return;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  let i = 0;
  while (i < n - 1) {
    const j = Math.min(n - 1, i + chunk);
    const u = (i + j) / 2 / (n - 1);
    const k0 = tr.idx(i);
    ctx.strokeStyle = color(u, tr.vs[k0]);
    ctx.lineWidth = widthFade ? width * (0.25 + 0.75 * u) : width;
    ctx.beginPath();
    let [sx, sy] = cam.toScreen(tr.xs[k0], tr.ys[k0]);
    ctx.moveTo(sx, sy);
    for (let m = i + 1; m <= j; m++) {
      const k = tr.idx(m);
      [sx, sy] = cam.toScreen(tr.xs[k], tr.ys[k]);
      ctx.lineTo(sx, sy);
    }
    ctx.stroke();
    i = j;
  }
}
