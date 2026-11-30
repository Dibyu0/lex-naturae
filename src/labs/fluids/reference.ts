/**
 * CPU reference implementation of exactly the same discretisation as the GPU
 * solver (MAC grid, face classification, ghost-face no-slip, RK2 MacCormack,
 * implicit Jacobi viscosity, warm-started Jacobi / red–black SOR projection).
 * Used only by the headless checks (fluids.check.ts). No imports, no DOM.
 */

const T_FLUID = 0, T_WALL = 1, T_SLIP = 2, T_IN = 3, T_OUT = 4, T_LID = 5, T_OBST = 6;
const F_FREE = 0, F_FIXED = 1, F_GHOST = 2, F_OUT = 3;

export interface RefBC {
  left: number;
  right: number;
  bottom: number;
  top: number;
}

export class RefSolver {
  nx: number;
  ny: number;
  dx: number;
  perX: boolean;
  inU = 0;
  lidU = 0;
  bc: RefBC;
  flags: Uint8Array;
  u: Float64Array;
  v: Float64Array;
  p: Float64Array;
  div: Float64Array;
  private hu: Float64Array;
  private hv: Float64Array;
  private tu: Float64Array;
  private tv: Float64Array;
  private p2: Float64Array;
  private fv = 0;
  private wt = T_WALL;
  private tx = 0;
  private ty = 0;
  lastDivBefore = 0;
  lastDivAfter = 0;

  constructor(nx: number, ny: number, bc: RefBC, solid?: (x: number, y: number) => boolean) {
    this.nx = nx;
    this.ny = ny;
    this.dx = 1 / ny;
    this.bc = bc;
    this.perX = bc.left === 4;
    const n = nx * ny;
    this.flags = new Uint8Array(n);
    this.u = new Float64Array(n);
    this.v = new Float64Array(n);
    this.p = new Float64Array(n);
    this.div = new Float64Array(n);
    this.hu = new Float64Array(n);
    this.hv = new Float64Array(n);
    this.tu = new Float64Array(n);
    this.tv = new Float64Array(n);
    this.p2 = new Float64Array(n);
    const side = (b: number) => (b === 1 ? T_SLIP : b === 2 ? T_IN : b === 3 ? T_OUT : b === 5 ? T_LID : T_WALL);
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        let t = solid && solid((i + 0.5) * this.dx, (j + 0.5) * this.dx) ? T_OBST : T_FLUID;
        if (!this.perX) {
          if (i === 0) t = side(bc.left);
          if (i === nx - 1) t = side(bc.right);
        }
        if (j === 0) t = side(bc.bottom);
        if (j === ny - 1) t = side(bc.top);
        this.flags[j * nx + i] = t;
      }
  }

  id(i: number, j: number) {
    const nx = this.nx;
    if (this.perX) {
      if (i < 0) i += nx;
      else if (i >= nx) i -= nx;
    }
    if (i < 0) i = 0;
    else if (i >= nx) i = nx - 1;
    if (j < 0) j = 0;
    else if (j >= this.ny) j = this.ny - 1;
    return j * nx + i;
  }
  ct(i: number, j: number) {
    return this.flags[this.id(i, j)];
  }

  faceKind(i: number, j: number, ax: number): number {
    const a = ax === 0 ? this.ct(i - 1, j) : this.ct(i, j - 1);
    const b = this.ct(i, j);
    this.fv = 0;
    this.wt = T_WALL;
    const fa = a === T_FLUID, fb = b === T_FLUID;
    if (fa && fb) return F_FREE;
    if ((fa && b === T_OUT) || (fb && a === T_OUT)) return F_FREE;
    if (fa || fb) {
      const o = fa ? b : a;
      if (o === T_IN && ax === 0) this.fv = this.inU;
      return F_FIXED;
    }
    if (a === T_OUT && b === T_OUT) return F_OUT;
    if (a === T_IN && b === T_IN && ax === 0) {
      this.fv = this.inU;
      return F_FIXED;
    }
    this.wt = a === T_LID || b === T_LID ? T_LID : a === T_SLIP || b === T_SLIP ? T_SLIP : T_WALL;
    return F_GHOST;
  }

  private inward(i: number, j: number): [number, number] {
    if (j >= this.ny - 1) return [0, -1];
    if (j <= 0) return [0, 1];
    if (i >= this.nx - 1) return [-1, 0];
    return [1, 0];
  }

  /** boundary conditions on (u, v) in place (via temporaries) */
  bnd() {
    const { nx, ny } = this;
    for (let ax = 0; ax < 2; ax++) {
      const src = ax === 0 ? this.u : this.v;
      const dst = ax === 0 ? this.tu : this.tv;
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const k = this.faceKind(i, j, ax);
          const idx = j * nx + i;
          if (k === F_FREE) dst[idx] = src[idx];
          else if (k === F_FIXED) dst[idx] = this.fv;
          else if (k === F_OUT) {
            const [di, dj] = this.inward(i, j);
            dst[idx] = src[this.id(i + di, j + dj)];
          } else {
            const wt = this.wt;
            const ti = ax === 0 ? 0 : 1, tj = ax === 0 ? 1 : 0;
            let s = 0, n = 0;
            if (this.faceKind(i + ti, j + tj, ax) === F_FREE) {
              s += src[this.id(i + ti, j + tj)];
              n++;
            }
            if (this.faceKind(i - ti, j - tj, ax) === F_FREE) {
              s += src[this.id(i - ti, j - tj)];
              n++;
            }
            if (n === 0) dst[idx] = 0;
            else {
              const avg = s / n;
              dst[idx] = wt === T_SLIP ? avg : wt === T_LID && ax === 0 ? 2 * this.lidU - avg : -avg;
            }
          }
        }
    }
    this.u.set(this.tu);
    this.v.set(this.tv);
  }

  bil(a: Float64Array, qx: number, qy: number) {
    const fx = Math.floor(qx), fy = Math.floor(qy);
    const sx = qx - fx, sy = qy - fy;
    const a00 = a[this.id(fx, fy)], a10 = a[this.id(fx + 1, fy)], a01 = a[this.id(fx, fy + 1)], a11 = a[this.id(fx + 1, fy + 1)];
    return (a00 * (1 - sx) + a10 * sx) * (1 - sy) + (a01 * (1 - sx) + a11 * sx) * sy;
  }
  private mm(a: Float64Array, qx: number, qy: number): [number, number] {
    const fx = Math.floor(qx), fy = Math.floor(qy);
    const a00 = a[this.id(fx, fy)], a10 = a[this.id(fx + 1, fy)], a01 = a[this.id(fx, fy + 1)], a11 = a[this.id(fx + 1, fy + 1)];
    return [Math.min(a00, a10, a01, a11), Math.max(a00, a10, a01, a11)];
  }
  velX(x: number, y: number) {
    return this.bil(this.u, x, y - 0.5);
  }
  velY(x: number, y: number) {
    return this.bil(this.v, x - 0.5, y);
  }
  private trace(x: number, y: number, dt: number) {
    const s = dt / this.dx;
    const u1 = this.velX(x, y), v1 = this.velY(x, y);
    const mx = x - 0.5 * s * u1, my = y - 0.5 * s * v1;
    this.tx = x - s * this.velX(mx, my);
    this.ty = y - s * this.velY(mx, my);
  }

  private advectInto(su: Float64Array, sv: Float64Array, dt: number, ou: Float64Array, ov: Float64Array) {
    const { nx, ny } = this;
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        this.trace(i, j + 0.5, dt);
        ou[k] = this.bil(su, this.tx, this.ty - 0.5);
        this.trace(i + 0.5, j, dt);
        ov[k] = this.bil(sv, this.tx - 0.5, this.ty);
      }
  }

  /** scheme 0: semi-Lagrangian, 1: MacCormack (limited) */
  advectVelocity(dt: number, scheme: number) {
    const { nx, ny } = this;
    const nu_ = new Float64Array(nx * ny), nv_ = new Float64Array(nx * ny);
    if (scheme === 0) {
      this.advectInto(this.u, this.v, dt, nu_, nv_);
    } else {
      this.advectInto(this.u, this.v, dt, this.hu, this.hv);
      this.advectInto(this.hu, this.hv, -dt, this.tu, this.tv);
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const k = j * nx + i;
          this.trace(i, j + 0.5, dt);
          let [lo, hi] = this.mm(this.u, this.tx, this.ty - 0.5);
          nu_[k] = Math.min(hi, Math.max(lo, this.hu[k] + 0.5 * (this.u[k] - this.tu[k])));
          this.trace(i + 0.5, j, dt);
          [lo, hi] = this.mm(this.v, this.tx - 0.5, this.ty);
          nv_[k] = Math.min(hi, Math.max(lo, this.hv[k] + 0.5 * (this.v[k] - this.tv[k])));
        }
    }
    this.u.set(nu_);
    this.v.set(nv_);
    this.bnd();
  }

  diffuse(dt: number, nu: number) {
    const alpha = (nu * dt) / (this.dx * this.dx);
    if (alpha < 2e-3) return;
    const rho = (4 * alpha) / (1 + 4 * alpha);
    const iters = Math.max(2, Math.min(40, Math.ceil(Math.log(3e-3) / Math.log(rho))));
    const { nx, ny } = this;
    const Bu = this.u.slice(), Bv = this.v.slice();
    let Xu = this.u.slice(), Xv = this.v.slice();
    let Yu = new Float64Array(nx * ny), Yv = new Float64Array(nx * ny);
    const nb = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ];
    for (let it = 0; it < iters; it++) {
      for (let ax = 0; ax < 2; ax++) {
        const X = ax === 0 ? Xu : Xv, Y = ax === 0 ? Yu : Yv, B = ax === 0 ? Bu : Bv;
        for (let j = 0; j < ny; j++)
          for (let i = 0; i < nx; i++) {
            const k = j * nx + i;
            if (this.faceKind(i, j, ax) !== F_FREE) {
              Y[k] = X[k];
              continue;
            }
            let sum = 0, diag = 1 + 4 * alpha;
            for (const [di, dj] of nb) {
              const kn = this.faceKind(i + di, j + dj, ax);
              if (kn === F_GHOST) {
                if (this.wt === T_SLIP) diag -= alpha;
                else if (this.wt === T_LID && ax === 0) {
                  diag += alpha;
                  sum += 2 * this.lidU;
                } else diag += alpha;
              } else if (kn === F_FIXED) sum += this.fv;
              else sum += X[this.id(i + di, j + dj)];
            }
            Y[k] = (B[k] + alpha * sum) / diag;
          }
      }
      [Xu, Yu] = [Yu, Xu];
      [Xv, Yv] = [Yv, Xv];
    }
    this.u.set(Xu);
    this.v.set(Xv);
    this.bnd();
  }

  computeDiv(out: Float64Array): number {
    const { nx, ny } = this;
    let mx = 0;
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        if (this.flags[k] !== T_FLUID) {
          out[k] = 0;
          continue;
        }
        const d = (this.u[this.id(i + 1, j)] - this.u[k] + this.v[this.id(i, j + 1)] - this.v[k]) / this.dx;
        out[k] = d;
        if (Math.abs(d) > mx) mx = Math.abs(d);
      }
    return mx;
  }

  project(dt: number, iters: number, rbsor: boolean, omega = 1.8) {
    const { nx, ny } = this;
    this.lastDivBefore = this.computeDiv(this.div);
    const rhs = (this.dx * this.dx) / dt;
    const nb = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ];
    for (let it = 0; it < iters; it++) {
      const P = this.p, Q = this.p2;
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const k = j * nx + i;
          if (this.flags[k] !== T_FLUID) {
            Q[k] = 0;
            continue;
          }
          if (rbsor && ((i + j) & 1) !== (it & 1)) {
            Q[k] = P[k];
            continue;
          }
          let s = 0, n = 0;
          for (const [di, dj] of nb) {
            const t = this.ct(i + di, j + dj);
            if (t === T_FLUID) {
              s += P[this.id(i + di, j + dj)];
              n++;
            } else if (t === T_OUT) n++;
          }
          let pn = n > 0 ? (s - rhs * this.div[k]) / n : 0;
          if (rbsor) pn = P[k] + omega * (pn - P[k]);
          Q[k] = pn;
        }
      this.p = Q;
      this.p2 = P;
    }
    const pAt = (i: number, j: number) => (this.ct(i, j) === T_FLUID ? this.p[this.id(i, j)] : 0);
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        if (this.faceKind(i, j, 0) === F_FREE) this.u[k] -= (dt / this.dx) * (pAt(i, j) - pAt(i - 1, j));
        if (this.faceKind(i, j, 1) === F_FREE) this.v[k] -= (dt / this.dx) * (pAt(i, j) - pAt(i, j - 1));
      }
    this.bnd();
    this.lastDivAfter = this.computeDiv(this.hu);
  }

  step(dt: number, nu: number, scheme = 1, iters = 40, rbsor = false) {
    this.advectVelocity(dt, scheme);
    if (nu > 0) this.diffuse(dt, nu);
    this.project(dt, iters, rbsor);
  }

  /** pressure + viscous force on obstacle cells (identical to the GPU stats pass) */
  bodyForce(nu: number): [number, number] {
    const { nx, ny, dx } = this;
    let fx = 0, fy = 0;
    const uc = (i: number, j: number): [number, number] => [
      0.5 * (this.u[this.id(i, j)] + this.u[this.id(i + 1, j)]),
      0.5 * (this.v[this.id(i, j)] + this.v[this.id(i, j + 1)]),
    ];
    const nb = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ];
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        if (this.flags[j * nx + i] !== T_OBST) continue;
        for (const [di, dj] of nb) {
          if (this.ct(i + di, j + dj) !== T_FLUID) continue;
          const nxv = -di, nyv = -dj;
          const p = this.p[this.id(i + di, j + dj)];
          const [ux, uy] = uc(i + di, j + dj);
          const un = ux * nxv + uy * nyv;
          fx += p * nxv * dx + 2 * nu * (ux - un * nxv);
          fy += p * nyv * dx + 2 * nu * (uy - un * nyv);
        }
      }
    return [fx, fy];
  }
}
