/**
 * Obstacle geometry (world units, metres). Pure functions — no DOM, no imports —
 * so they can be used by the headless checks too.
 */

export type Shape =
  | { kind: 'circle'; x: number; y: number; r: number }
  /** x, y = quarter-chord pivot; aoa in radians (positive = nose up); t = thickness ratio */
  | { kind: 'airfoil'; x: number; y: number; chord: number; aoa: number; t: number }
  | { kind: 'rect'; x0: number; y0: number; x1: number; y1: number }
  | { kind: 'capsule'; x0: number; y0: number; x1: number; y1: number; r: number };

/** NACA 4-digit symmetric half-thickness (fraction of chord), closed trailing edge */
export function nacaHalfThickness(x: number, t: number): number {
  x = Math.min(1, Math.max(0, x));
  return 5 * t * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1036 * x * x * x * x);
}

/** approximate signed distance (negative inside) */
export function sdShape(s: Shape, px: number, py: number): number {
  switch (s.kind) {
    case 'circle':
      return Math.hypot(px - s.x, py - s.y) - s.r;
    case 'airfoil': {
      const ca = Math.cos(s.aoa), sa = Math.sin(s.aoa);
      const dx = px - s.x, dy = py - s.y;
      const xi = ca * dx - sa * dy + 0.25 * s.chord;
      const eta = sa * dx + ca * dy;
      if (xi < 0) return Math.hypot(xi, eta);
      if (xi > s.chord) return Math.hypot(xi - s.chord, eta);
      return Math.abs(eta) - s.chord * nacaHalfThickness(xi / s.chord, s.t);
    }
    case 'rect': {
      const cx = (s.x0 + s.x1) / 2, cy = (s.y0 + s.y1) / 2;
      const hx = Math.abs(s.x1 - s.x0) / 2, hy = Math.abs(s.y1 - s.y0) / 2;
      const qx = Math.abs(px - cx) - hx, qy = Math.abs(py - cy) - hy;
      return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0);
    }
    case 'capsule': {
      const abx = s.x1 - s.x0, aby = s.y1 - s.y0;
      const t = Math.min(1, Math.max(0, ((px - s.x0) * abx + (py - s.y0) * aby) / Math.max(abx * abx + aby * aby, 1e-12)));
      return Math.hypot(px - s.x0 - abx * t, py - s.y0 - aby * t) - s.r;
    }
  }
}

/** pack for the FINE_FS shader: A = (kind, x, y, size), B = (aoa|x1, t|y1, 0, 0) */
export function packShapes(shapes: Shape[], A: Float32Array, B: Float32Array): number {
  const n = Math.min(16, shapes.length);
  A.fill(0);
  B.fill(0);
  for (let i = 0; i < n; i++) {
    const s = shapes[i];
    const o = i * 4;
    switch (s.kind) {
      case 'circle':
        A.set([0, s.x, s.y, s.r], o);
        break;
      case 'airfoil':
        A.set([1, s.x, s.y, s.chord], o);
        B.set([s.aoa, s.t, 0, 0], o);
        break;
      case 'rect':
        A.set([2, s.x0, s.y0, 0], o);
        B.set([s.x1, s.y1, 0, 0], o);
        break;
      case 'capsule':
        A.set([3, s.x0, s.y0, s.r], o);
        B.set([s.x1, s.y1, 0, 0], o);
        break;
    }
  }
  return n;
}

/** outline polygon of an airfoil (world coordinates) for overlays */
export function airfoilOutline(s: { x: number; y: number; chord: number; aoa: number; t: number }, n = 48): [number, number][] {
  const pts: [number, number][] = [];
  const ca = Math.cos(s.aoa), sa = Math.sin(s.aoa);
  const toWorld = (xi: number, eta: number): [number, number] => {
    const lx = xi - 0.25 * s.chord;
    // inverse of the rotation used in sdShape
    return [s.x + ca * lx + sa * eta, s.y - sa * lx + ca * eta];
  };
  for (let i = 0; i <= n; i++) {
    const b = Math.PI * (i / n);
    const x = 0.5 * (1 - Math.cos(b));
    pts.push(toWorld(x * s.chord, s.chord * nacaHalfThickness(x, s.t)));
  }
  for (let i = n; i >= 0; i--) {
    const b = Math.PI * (i / n);
    const x = 0.5 * (1 - Math.cos(b));
    pts.push(toWorld(x * s.chord, -s.chord * nacaHalfThickness(x, s.t)));
  }
  return pts;
}

/** characteristic length used for Re and St: diameter, chord, … */
export function shapeLength(s: Shape): number {
  switch (s.kind) {
    case 'circle':
      return 2 * s.r;
    case 'airfoil':
      return s.chord;
    case 'rect':
      return Math.abs(s.y1 - s.y0);
    case 'capsule':
      return Math.hypot(s.x1 - s.x0, s.y1 - s.y0) + 2 * s.r;
  }
}

/** frontal (cross-stream) extent, used for drag/lift coefficients */
export function shapeFrontal(s: Shape): number {
  switch (s.kind) {
    case 'circle':
      return 2 * s.r;
    case 'airfoil':
      return s.chord;
    case 'rect':
      return Math.abs(s.y1 - s.y0);
    case 'capsule':
      return Math.abs(s.y1 - s.y0) + 2 * s.r;
  }
}
