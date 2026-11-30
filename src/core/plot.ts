import type { Plot, PlotOptions } from './types';

const FONT = '10px "JetBrains Mono", ui-monospace, monospace';

function niceTicks(min: number, max: number, count = 4): number[] {
  const span = max - min;
  if (!(span > 0) || !Number.isFinite(span)) return [min];
  const raw = span / count;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  const step = (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

function tickLabel(v: number): string {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e4 || a < 1e-2) return v.toExponential(0).replace('-', '−');
  return (+v.toPrecision(3)).toString().replace('-', '−');
}

/** Canvas plot used by the inspector. Redraws lazily (dirty flag) at most once per frame. */
export class PlotView implements Plot {
  readonly el: HTMLElement;
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private titleEl: HTMLElement;
  private legendEl: HTMLElement;
  private opts: PlotOptions;
  private dirty = true;
  // line data: ring buffers
  private xs: number[] = [];
  private ys: number[][] = [];
  // xy data
  private sx: Float64Array[] = [];
  private sy: Float64Array[] = [];
  // histogram
  private bins: Float64Array | null = null;
  private hmin = 0;
  private hmax = 1;
  private overlay?: (x: number) => number;
  private raf = 0;
  private ro: ResizeObserver;

  constructor(opts: PlotOptions) {
    this.opts = opts;
    this.el = document.createElement('div');
    this.el.className = 'plot';
    this.titleEl = document.createElement('div');
    this.titleEl.className = 'plot-title';
    this.titleEl.textContent = opts.title;
    this.legendEl = document.createElement('div');
    this.legendEl.className = 'plot-legend';
    const head = document.createElement('div');
    head.className = 'plot-head';
    head.append(this.titleEl, this.legendEl);
    this.canvas = document.createElement('canvas');
    this.canvas.style.height = (opts.height ?? 120) + 'px';
    this.el.append(head, this.canvas);
    this.ctx = this.canvas.getContext('2d')!;
    const series = opts.series ?? [{ name: '', color: '#7cc4ff' }];
    this.opts.series = series;
    for (const s of series) {
      if (!s.name) continue;
      const item = document.createElement('span');
      item.innerHTML = `<i style="background:${s.color};${s.dashed ? 'opacity:.6' : ''}"></i>${s.name}`;
      this.legendEl.append(item);
    }
    this.ys = series.map(() => []);
    this.ro = new ResizeObserver(() => this.markDirty());
    this.ro.observe(this.canvas);
  }

  private markDirty() {
    this.dirty = true;
    if (!this.raf) this.raf = requestAnimationFrame(() => {
      this.raf = 0;
      if (this.dirty) this.draw();
    });
  }

  push(x: number, ys: number[]) {
    const max = this.opts.maxPoints ?? 400;
    this.xs.push(x);
    for (let i = 0; i < this.ys.length; i++) this.ys[i].push(ys[i] ?? NaN);
    if (this.xs.length > max) {
      const drop = this.xs.length - max;
      this.xs.splice(0, drop);
      for (const a of this.ys) a.splice(0, drop);
    }
    this.markDirty();
  }

  setSeries(i: number, xs: ArrayLike<number>, ys: ArrayLike<number>) {
    this.sx[i] = Float64Array.from(xs);
    this.sy[i] = Float64Array.from(ys);
    this.markDirty();
  }

  setHistogram(bins: ArrayLike<number>, min: number, max: number, overlay?: (x: number) => number) {
    this.bins = Float64Array.from(bins);
    this.hmin = min;
    this.hmax = max;
    this.overlay = overlay;
    this.markDirty();
  }

  clear() {
    this.xs = [];
    this.ys = this.ys.map(() => []);
    this.sx = [];
    this.sy = [];
    this.bins = null;
    this.markDirty();
  }

  setTitle(t: string) {
    this.titleEl.textContent = t;
  }

  remove() {
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    this.el.remove();
  }

  private draw() {
    this.dirty = false;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = this.canvas.clientWidth;
    const H = this.canvas.clientHeight;
    if (W === 0 || H === 0) return;
    if (this.canvas.width !== Math.round(W * dpr) || this.canvas.height !== Math.round(H * dpr)) {
      this.canvas.width = Math.round(W * dpr);
      this.canvas.height = Math.round(H * dpr);
    }
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const padL = this.opts.yLabel ? 52 : 40, padR = 8, padT = 6, padB = this.opts.xLabel ? 26 : 16;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const series = this.opts.series!;

    // compute ranges
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    const type = this.opts.type;
    if (type === 'line') {
      if (this.xs.length) {
        x0 = this.xs[0];
        x1 = this.xs[this.xs.length - 1];
      }
      for (const a of this.ys) for (const v of a) if (Number.isFinite(v)) { if (v < y0) y0 = v; if (v > y1) y1 = v; }
    } else if (type === 'xy') {
      for (let i = 0; i < this.sx.length; i++) {
        const xs = this.sx[i], ys = this.sy[i];
        if (!xs) continue;
        for (let k = 0; k < xs.length; k++) {
          const x = xs[k], y = ys[k];
          if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
          if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        }
      }
    } else if (this.bins) {
      x0 = this.hmin; x1 = this.hmax; y0 = 0; y1 = 0;
      for (const b of this.bins) if (b > y1) y1 = b;
      if (this.overlay) {
        for (let k = 0; k <= 60; k++) {
          const v = this.overlay(x0 + ((x1 - x0) * k) / 60);
          if (Number.isFinite(v) && v > y1) y1 = v;
        }
      }
      y1 *= 1.08;
    }
    if (this.opts.xMin !== undefined) x0 = this.opts.xMin;
    if (this.opts.xMax !== undefined) x1 = this.opts.xMax;
    if (this.opts.yMin !== undefined) y0 = this.opts.yMin;
    if (this.opts.yMax !== undefined) y1 = this.opts.yMax;
    if (!Number.isFinite(x0) || !Number.isFinite(x1)) { x0 = 0; x1 = 1; }
    if (!Number.isFinite(y0) || !Number.isFinite(y1)) { y0 = 0; y1 = 1; }
    if (x1 - x0 < 1e-12) { x1 = x0 + 1; }
    if (y1 - y0 < 1e-12 * Math.max(1, Math.abs(y0))) { const c = y0; y0 = c - Math.max(1e-9, Math.abs(c) * 0.01 + 1e-9); y1 = c + Math.max(1e-9, Math.abs(c) * 0.01 + 1e-9); }
    else if (this.opts.yMin === undefined && type !== 'histogram') { const m = (y1 - y0) * 0.08; y0 -= m; y1 += m; }
    if (this.opts.equalAspect) {
      const sx = pw / (x1 - x0), sy = ph / (y1 - y0);
      if (sx > sy) { const c = (x0 + x1) / 2, h = (pw / sy) / 2; x0 = c - h; x1 = c + h; }
      else { const c = (y0 + y1) / 2, h = (ph / sx) / 2; y0 = c - h; y1 = c + h; }
    }
    const X = (x: number) => padL + ((x - x0) / (x1 - x0)) * pw;
    const Y = (y: number) => padT + ph - ((y - y0) / (y1 - y0)) * ph;

    // axes & grid
    ctx.font = FONT;
    ctx.fillStyle = 'rgba(160,172,200,0.55)';
    ctx.strokeStyle = 'rgba(160,172,200,0.08)';
    ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const t of niceTicks(y0, y1, 3)) {
      const yy = Math.round(Y(t)) + 0.5;
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
      ctx.fillText(tickLabel(t), padL - 5, yy);
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const t of niceTicks(x0, x1, 4)) {
      const xx = Math.round(X(t)) + 0.5;
      ctx.beginPath(); ctx.moveTo(xx, padT); ctx.lineTo(xx, padT + ph); ctx.stroke();
      ctx.fillText(tickLabel(t), xx, padT + ph + 3);
    }
    if (this.opts.xLabel) {
      ctx.fillStyle = 'rgba(160,172,200,0.4)';
      ctx.fillText(this.opts.xLabel, padL + pw / 2, H - 11);
    }
    if (this.opts.yLabel) {
      ctx.save();
      ctx.translate(7, padT + ph / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = 'rgba(160,172,200,0.4)';
      ctx.textBaseline = 'middle';
      ctx.fillText(this.opts.yLabel, 0, 0);
      ctx.restore();
    }
    // zero line
    if (y0 < 0 && y1 > 0) {
      ctx.strokeStyle = 'rgba(200,210,230,0.18)';
      ctx.beginPath(); ctx.moveTo(padL, Y(0)); ctx.lineTo(W - padR, Y(0)); ctx.stroke();
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, pw, ph);
    ctx.clip();
    ctx.lineJoin = 'round';
    if (type === 'line') {
      for (let i = 0; i < this.ys.length; i++) {
        const s = series[i];
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 1.5;
        ctx.setLineDash(s.dashed ? [4, 3] : []);
        ctx.beginPath();
        let pen = false;
        const a = this.ys[i];
        for (let k = 0; k < a.length; k++) {
          const v = a[k];
          if (!Number.isFinite(v)) { pen = false; continue; }
          const px = X(this.xs[k]), py = Y(v);
          if (pen) ctx.lineTo(px, py); else { ctx.moveTo(px, py); pen = true; }
        }
        ctx.stroke();
      }
    } else if (type === 'xy') {
      for (let i = 0; i < this.sx.length; i++) {
        const xs = this.sx[i], ys = this.sy[i];
        if (!xs) continue;
        const s = series[i] ?? series[0];
        if (s.points) {
          ctx.fillStyle = s.color;
          for (let k = 0; k < xs.length; k++) {
            if (!Number.isFinite(xs[k]) || !Number.isFinite(ys[k])) continue;
            ctx.fillRect(X(xs[k]) - 0.75, Y(ys[k]) - 0.75, 1.5, 1.5);
          }
          continue;
        }
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 1.4;
        ctx.setLineDash(s.dashed ? [4, 3] : []);
        ctx.beginPath();
        let pen = false;
        for (let k = 0; k < xs.length; k++) {
          if (!Number.isFinite(xs[k]) || !Number.isFinite(ys[k])) { pen = false; continue; }
          const px = X(xs[k]), py = Y(ys[k]);
          if (pen) ctx.lineTo(px, py); else { ctx.moveTo(px, py); pen = true; }
        }
        ctx.stroke();
      }
    } else if (this.bins) {
      const n = this.bins.length;
      const bw = pw / n;
      const col = series[0].color;
      const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
      grad.addColorStop(0, col);
      grad.addColorStop(1, col + '33');
      ctx.fillStyle = grad;
      for (let k = 0; k < n; k++) {
        const h = (this.bins[k] / (y1 - y0)) * ph;
        ctx.fillRect(padL + k * bw + 0.5, padT + ph - h, Math.max(1, bw - 1), h);
      }
      if (this.overlay) {
        const oc = series[1]?.color ?? '#ffffff';
        ctx.strokeStyle = oc;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        for (let k = 0; k <= 120; k++) {
          const x = x0 + ((x1 - x0) * k) / 120;
          const v = this.overlay(x);
          if (k === 0) ctx.moveTo(X(x), Y(v)); else ctx.lineTo(X(x), Y(v));
        }
        ctx.stroke();
      }
    }
    ctx.restore();
  }
}
