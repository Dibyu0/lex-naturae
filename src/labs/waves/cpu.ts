/**
 * CPU reference implementation of exactly the same FDTD scheme as the GPU
 * shaders (float32 storage, staggered Grote–Sim PML, Gaussian sources).
 * Only used by the headless physics checks; import-free for Node.
 */
import type { Grid } from './scene';

export class CpuWave {
  g: Grid;
  u: Float32Array;
  up: Float32Array;
  I: Float32Array;
  phx: Float32Array;
  phy: Float32Array;
  n: Float32Array;
  wall: Float32Array;
  private un: Float32Array;

  constructor(g: Grid, n: Float32Array, wall: Float32Array) {
    this.g = g;
    const N = g.nx * g.ny;
    this.u = new Float32Array(N);
    this.up = new Float32Array(N);
    this.un = new Float32Array(N);
    this.I = new Float32Array(N);
    this.phx = new Float32Array(N);
    this.phy = new Float32Array(N);
    this.n = n;
    this.wall = wall;
  }

  /** PML profile power (scene.PML_POW) and time-centred Φ in the u update (both as in the shaders) */
  pw = 3;
  centered = true;
  private ox: Float32Array | null = null;
  private oy: Float32Array | null = null;
  zeta(s: number, N: number, zh: number) {
    const P = this.g.P;
    const d = Math.max(P - s, s - (N - 1 - P), 0);
    return zh * Math.pow(d / P, this.pw);
  }

  splat(gx: number, gy: number, sig: number, amp: number) {
    const { nx, ny } = this.g;
    const R = Math.ceil(sig * 4);
    for (let j = Math.max(1, Math.floor(gy - R)); j <= Math.min(ny - 2, Math.ceil(gy + R)); j++)
      for (let i = Math.max(1, Math.floor(gx - R)); i <= Math.min(nx - 2, Math.ceil(gx + R)); i++) {
        const k = j * nx + i;
        if (this.wall[k] > 0.5) continue;
        const v = amp * Math.exp(-((i - gx) ** 2 + (j - gy) ** 2) / (2 * sig * sig));
        this.u[k] += v;
        this.up[k] += v;
      }
  }

  /**
   * One leapfrog step. C0 = c0·h/dx, zh = ζmax·h, gh = γ·h, alpha = h/τ.
   * pts/lns use the packSources() layout.
   */
  step(C0: number, zh: number, gh: number, alpha: number, pts: Float32Array, np: number, lns: Float32Array, nl: number) {
    const { nx, ny } = this.g;
    const { u, up, un, phx, phy, n, wall, I } = this;
    const C02 = C0 * C0;
    const P = this.g.P;
    if (this.centered) {
      if (!this.ox) { this.ox = new Float32Array(phx.length); this.oy = new Float32Array(phy.length); }
      this.ox.set(phx);
      this.oy!.set(phy);
    }
    // ── pass 1: auxiliary PML fields (only non-zero inside the layer)
    for (let j = 0; j < ny; j++) {
      const inY = j > P + 1 && j < ny - P - 2;
      for (let i = 0; i < nx; i++) {
        if (inY && i > P + 1 && i < nx - P - 2) continue;
        const k = j * nx + i;
        // Φx at (i+½, j)
        if (i < nx - 1) {
          const z1 = this.zeta(i + 0.5, nx, zh), z2 = this.zeta(j, ny, zh);
          const c2 = 0.5 * (C02 / (n[k] * n[k]) + C02 / (n[k + 1] * n[k + 1]));
          phx[k] = ((1 - 0.5 * z1) * phx[k] + (z2 - z1) * c2 * (u[k + 1] - u[k])) / (1 + 0.5 * z1);
        } else phx[k] = 0;
        if (j < ny - 1) {
          const z2 = this.zeta(j + 0.5, ny, zh), z1 = this.zeta(i, nx, zh);
          const c2 = 0.5 * (C02 / (n[k] * n[k]) + C02 / (n[k + nx] * n[k + nx]));
          phy[k] = ((1 - 0.5 * z2) * phy[k] + (z1 - z2) * c2 * (u[k + nx] - u[k])) / (1 + 0.5 * z2);
        } else phy[k] = 0;
      }
    }
    // ── forcing accumulated into un (as h²F)
    un.fill(0);
    for (let s = 0; s < np; s++) {
      const gx = pts[s * 4], gy = pts[s * 4 + 1], K = pts[s * 4 + 2], inv = pts[s * 4 + 3];
      const R = Math.ceil(Math.sqrt(16 / (2 * inv)) + 1);
      for (let j = Math.max(0, Math.floor(gy - R)); j <= Math.min(ny - 1, Math.ceil(gy + R)); j++)
        for (let i = Math.max(0, Math.floor(gx - R)); i <= Math.min(nx - 1, Math.ceil(gx + R)); i++)
          un[j * nx + i] += K * Math.exp(-((i - gx) ** 2 + (j - gy) ** 2) * inv);
    }
    for (let s = 0; s < nl; s++) {
      const o = s * 8;
      const ax = lns[o], ay = lns[o + 1], bx = lns[o + 2], by = lns[o + 3], K = lns[o + 4], inv = lns[o + 5], apod = lns[o + 6];
      const R = Math.ceil(Math.sqrt(16 / (2 * inv)) + 1);
      const vx = bx - ax, vy = by - ay, l2 = vx * vx + vy * vy || 1e-12;
      const i0 = Math.max(0, Math.floor(Math.min(ax, bx) - R)), i1 = Math.min(nx - 1, Math.ceil(Math.max(ax, bx) + R));
      const j0 = Math.max(0, Math.floor(Math.min(ay, by) - R)), j1 = Math.min(ny - 1, Math.ceil(Math.max(ay, by) + R));
      for (let j = j0; j <= j1; j++)
        for (let i = i0; i <= i1; i++) {
          const t = Math.max(0, Math.min(1, ((i - ax) * vx + (j - ay) * vy) / l2));
          const ddx = i - ax - vx * t, ddy = j - ay - vy * t;
          let prof = Math.exp(-(ddx * ddx + ddy * ddy) * inv);
          if (apod > 0) prof *= Math.exp(-(((t - 0.5) / apod) ** 2));
          un[j * nx + i] += K * prof;
        }
    }
    // ── pass 2: wave update
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        if (i === 0 || j === 0 || i === nx - 1 || j === ny - 1 || wall[k] > 0.5) {
          un[k] = 0;
          continue;
        }
        const c2 = C02 / (n[k] * n[k]);
        const lap = u[k - 1] + u[k + 1] + u[k - nx] + u[k + nx] - 4 * u[k];
        const z1 = this.zeta(i, nx, zh), z2 = this.zeta(j, ny, zh);
        const a = gh + z1 + z2;
        const b = z1 * z2;
        let div = phx[k] - phx[k - 1] + phy[k] - phy[k - nx];
        if (this.centered) div = 0.5 * (div + this.ox![k] - this.ox![k - 1] + this.oy![k] - this.oy![k - nx]);
        un[k] = (2 * u[k] - (1 - 0.5 * a) * up[k] + c2 * lap + div - b * u[k] + un[k]) / (1 + 0.5 * a);
      }
    }
    for (let k = 0; k < u.length; k++) {
      const v = un[k];
      I[k] += alpha * (2 * v * v - I[k]);
      up[k] = u[k];
      u[k] = v;
    }
  }
}
