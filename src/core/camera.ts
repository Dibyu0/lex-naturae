/**
 * Camera2D — world ↔ screen transform with pan & zoom.
 *
 *   const cam = new Camera2D({ flipY: true });      // physics convention: +y up
 *   cam.setViewport(w, h);                          // CSS pixels
 *   cam.fit(-10, -2, 10, 12);                       // show this world rectangle
 *   const detach = cam.attach(canvas, { pan: 'middle-right' }); // wheel zoom + drag pan
 *   cam.apply(ctx, dpr);                            // set ctx transform → draw in world units
 *   const [wx, wy] = cam.toWorld(e.offsetX, e.offsetY);
 *
 * Note: when drawing in world units with apply(), line widths are in world units too —
 * use `cam.px(n)` to get a world length equal to n screen pixels.
 */
export interface CameraAttachOptions {
  /** which mouse buttons pan: 'middle-right' (default), 'any' (left too — use for a pan tool), 'none' */
  pan?: 'middle-right' | 'any' | 'none';
  wheel?: boolean;
  minZoom?: number;
  maxZoom?: number;
  onChange?: () => void;
  /** return true to let the camera pan with the left button right now (e.g. when the pan tool is active) */
  leftPans?: () => boolean;
}

export class Camera2D {
  /** world coordinates of the viewport centre */
  cx = 0;
  cy = 0;
  /** screen pixels per world unit */
  zoom = 1;
  width = 1;
  height = 1;
  readonly flipY: boolean;

  constructor(opts: { flipY?: boolean } = {}) {
    this.flipY = opts.flipY ?? false;
  }

  setViewport(w: number, h: number) {
    this.width = w;
    this.height = h;
  }

  /** frame the world rectangle (with optional margin fraction) */
  fit(x0: number, y0: number, x1: number, y1: number, margin = 0.05) {
    const w = Math.abs(x1 - x0) * (1 + 2 * margin);
    const h = Math.abs(y1 - y0) * (1 + 2 * margin);
    this.cx = (x0 + x1) / 2;
    this.cy = (y0 + y1) / 2;
    this.zoom = Math.min(this.width / Math.max(w, 1e-12), this.height / Math.max(h, 1e-12));
  }

  toScreen(wx: number, wy: number): [number, number] {
    const sx = (wx - this.cx) * this.zoom + this.width / 2;
    const sy = this.flipY ? (this.cy - wy) * this.zoom + this.height / 2 : (wy - this.cy) * this.zoom + this.height / 2;
    return [sx, sy];
  }

  toWorld(sx: number, sy: number): [number, number] {
    const wx = (sx - this.width / 2) / this.zoom + this.cx;
    const wy = this.flipY ? this.cy - (sy - this.height / 2) / this.zoom : (sy - this.height / 2) / this.zoom + this.cy;
    return [wx, wy];
  }

  /** world length that corresponds to n screen pixels */
  px(n: number) {
    return n / this.zoom;
  }

  /** visible world bounds [xmin, ymin, xmax, ymax] */
  bounds(): [number, number, number, number] {
    const [ax, ay] = this.toWorld(0, 0);
    const [bx, by] = this.toWorld(this.width, this.height);
    return [Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)];
  }

  /** set the 2D context transform so subsequent drawing is in world units */
  apply(ctx: CanvasRenderingContext2D, dpr: number) {
    const z = this.zoom * dpr;
    const tx = (this.width / 2 - this.cx * this.zoom) * dpr;
    if (this.flipY) {
      const ty = (this.height / 2 + this.cy * this.zoom) * dpr;
      ctx.setTransform(z, 0, 0, -z, tx, ty);
    } else {
      const ty = (this.height / 2 - this.cy * this.zoom) * dpr;
      ctx.setTransform(z, 0, 0, z, tx, ty);
    }
  }

  /** zoom by factor keeping the world point under screen (sx, sy) fixed */
  zoomAt(factor: number, sx: number, sy: number, minZoom = 1e-9, maxZoom = 1e9) {
    const [wx, wy] = this.toWorld(sx, sy);
    this.zoom = Math.min(maxZoom, Math.max(minZoom, this.zoom * factor));
    const [nx, ny] = this.toWorld(sx, sy);
    this.cx += wx - nx;
    this.cy += wy - ny;
  }

  panPixels(dx: number, dy: number) {
    this.cx -= dx / this.zoom;
    this.cy += (this.flipY ? dy : -dy) / this.zoom;
  }

  /** wheel zoom + drag pan. Returns a detach function. */
  attach(el: HTMLElement, opts: CameraAttachOptions = {}): () => void {
    const pan = opts.pan ?? 'middle-right';
    const minZ = opts.minZoom ?? 1e-9;
    const maxZ = opts.maxZoom ?? 1e9;
    let dragging = false;
    let lx = 0;
    let ly = 0;
    let pid = -1;
    const onWheel = (e: WheelEvent) => {
      if (opts.wheel === false) return;
      e.preventDefault();
      const r = el.getBoundingClientRect();
      const factor = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015));
      this.zoomAt(factor, e.clientX - r.left, e.clientY - r.top, minZ, maxZ);
      opts.onChange?.();
    };
    const onDown = (e: PointerEvent) => {
      if (pan === 'none') return;
      const left = e.button === 0;
      const ok = pan === 'any' ? true : e.button === 1 || e.button === 2 || (left && !!opts.leftPans?.());
      if (!ok) return;
      dragging = true;
      pid = e.pointerId;
      lx = e.clientX;
      ly = e.clientY;
      el.setPointerCapture(e.pointerId);
      e.preventDefault();
    };
    const onMove = (e: PointerEvent) => {
      if (!dragging || e.pointerId !== pid) return;
      this.panPixels(e.clientX - lx, e.clientY - ly);
      lx = e.clientX;
      ly = e.clientY;
      opts.onChange?.();
    };
    const onUp = (e: PointerEvent) => {
      if (e.pointerId !== pid) return;
      dragging = false;
      pid = -1;
    };
    const onCtx = (e: Event) => e.preventDefault();
    el.addEventListener('wheel', onWheel, { passive: false });
    el.addEventListener('pointerdown', onDown);
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerup', onUp);
    el.addEventListener('pointercancel', onUp);
    el.addEventListener('contextmenu', onCtx);
    return () => {
      el.removeEventListener('wheel', onWheel);
      el.removeEventListener('pointerdown', onDown);
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerup', onUp);
      el.removeEventListener('pointercancel', onUp);
      el.removeEventListener('contextmenu', onCtx);
    };
  }

  /** is a camera drag (middle/right button) in progress for this event? helper for labs */
  static isPanButton(e: PointerEvent | MouseEvent) {
    return e.button === 1 || e.button === 2;
  }
}

/**
 * Draws a subtle metric grid with labelled major lines (world units).
 * Call after cam.apply(); it resets nothing.
 */
export function drawWorldGrid(
  ctx: CanvasRenderingContext2D,
  cam: Camera2D,
  dpr: number,
  opts: { color?: string; majorColor?: string; labels?: boolean; unit?: string; labelColor?: string } = {},
) {
  const [x0, y0, x1, y1] = cam.bounds();
  const targetPx = 90;
  const raw = targetPx / cam.zoom;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  const major = (m < 2 ? 2 : m < 5 ? 5 : 10) * p;
  const minor = major / 5;
  ctx.save();
  cam.apply(ctx, dpr);
  ctx.lineWidth = cam.px(1);
  ctx.strokeStyle = opts.color ?? 'rgba(140,160,200,0.05)';
  ctx.beginPath();
  for (let x = Math.ceil(x0 / minor) * minor; x <= x1; x += minor) {
    ctx.moveTo(x, y0);
    ctx.lineTo(x, y1);
  }
  for (let y = Math.ceil(y0 / minor) * minor; y <= y1; y += minor) {
    ctx.moveTo(x0, y);
    ctx.lineTo(x1, y);
  }
  ctx.stroke();
  ctx.strokeStyle = opts.majorColor ?? 'rgba(140,160,200,0.11)';
  ctx.beginPath();
  for (let x = Math.ceil(x0 / major) * major; x <= x1; x += major) {
    ctx.moveTo(x, y0);
    ctx.lineTo(x, y1);
  }
  for (let y = Math.ceil(y0 / major) * major; y <= y1; y += major) {
    ctx.moveTo(x0, y);
    ctx.lineTo(x1, y);
  }
  ctx.stroke();
  ctx.restore();
  if (opts.labels !== false) {
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = opts.labelColor ?? 'rgba(160,175,205,0.45)';
    ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
    const fmt = (v: number) => {
      const s = Math.abs(v) < 1e-9 ? '0' : Math.abs(major) >= 1 ? v.toFixed(0) : v.toFixed(Math.max(0, -Math.floor(Math.log10(major))));
      return s + (opts.unit ? ' ' + opts.unit : '');
    };
    ctx.textBaseline = 'top';
    for (let x = Math.ceil(x0 / major) * major; x <= x1; x += major) {
      const [sx] = cam.toScreen(x, 0);
      ctx.fillText(fmt(x), sx + 3, cam.height - 14);
    }
    for (let y = Math.ceil(y0 / major) * major; y <= y1; y += major) {
      const [, sy] = cam.toScreen(0, y);
      ctx.fillText(fmt(y), 4, sy + 3);
    }
    ctx.restore();
  }
}
