/**
 * Quantum engine — 2D time-dependent Schrödinger equation, ħ = m = 1.
 *
 *   i ∂ψ/∂t = [ −½∇² + V(x,y) − i W(x,y) ] ψ
 *
 * Split-operator Fourier method (Strang splitting):
 *   ψ(t+dt) = e^{−i(V−iW)dt/2} · F⁻¹ e^{−i k² dt/2} F · e^{−i(V−iW)dt/2} ψ(t)
 * Every factor has modulus 1 when W = 0, so the scheme is exactly unitary
 * (up to FFT round-off). W ≥ 0 is a complex absorbing potential (CAP).
 *
 * Imaginary time (t → −iτ) with renormalisation relaxes any state onto the
 * ground state; Gram–Schmidt against it gives the first excited state.
 *
 * DOM-free and import-free so it runs in a Web Worker and under Node.
 */

// ───────────────────────────── FFT ─────────────────────────────

export class FFTTable {
  readonly n: number;
  readonly log: number;
  readonly cos: Float64Array;
  readonly sin: Float64Array;
  readonly rev: Uint32Array;
  constructor(n: number) {
    if (n < 2 || (n & (n - 1)) !== 0) throw new Error('FFT size must be a power of two');
    this.n = n;
    this.cos = new Float64Array(n);
    this.sin = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      this.cos[k] = Math.cos((2 * Math.PI * k) / n);
      this.sin[k] = Math.sin((2 * Math.PI * k) / n);
    }
    let bits = 0;
    while (1 << bits < n) bits++;
    this.log = bits;
    this.rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      this.rev[i] = r;
    }
  }
}

/*
 * Radix-2² decimation-in-time FFT: after bit reversal, pairs of radix-2 stages are fused into
 * one radix-4 pass (3 complex multiplies per 4 points instead of 4, half the memory passes).
 * Stage A (half q) uses W_{2q}^j; stage B (half 2q) uses W_{4q}^j and W_{4q}^{j+q} = W_{4q}^j·(∓i).
 */

/** in-place FFT of one contiguous run [off, off+n). inverse = +i convention, unscaled */
export function fft1(re: Float64Array, im: Float64Array, off: number, t: FFTTable, inverse: boolean) {
  const n = t.n, rev = t.rev, C = t.cos, S = t.sin;
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) {
      const a = off + i, b = off + j;
      let x = re[a]; re[a] = re[b]; re[b] = x;
      x = im[a]; im[a] = im[b]; im[b] = x;
    }
  }
  const sg = inverse ? 1 : -1;
  const end = off + n;
  let q = 1;
  if (t.log & 1) {
    for (let s = off; s < end; s += 2) {
      const ar = re[s], ai = im[s], br = re[s + 1], bi = im[s + 1];
      re[s] = ar + br; im[s] = ai + bi; re[s + 1] = ar - br; im[s + 1] = ai - bi;
    }
    q = 2;
  }
  for (; q < n; q <<= 2) {
    const q4 = q << 2, sA = n / (2 * q), sB = n / q4;
    for (let j = 0; j < q; j++) {
      const ar = C[j * sA], ai = sg * S[j * sA], br = C[j * sB], bi = sg * S[j * sB];
      for (let s = off + j; s < end; s += q4) {
        const i1 = s + q, i2 = i1 + q, i3 = i2 + q;
        let x0r = re[s], x0i = im[s], x1r = re[i1], x1i = im[i1];
        let x2r = re[i2], x2i = im[i2], x3r = re[i3], x3i = im[i3];
        let tr = ar * x1r - ai * x1i, ti = ar * x1i + ai * x1r;
        x1r = x0r - tr; x1i = x0i - ti; x0r += tr; x0i += ti;
        tr = ar * x3r - ai * x3i; ti = ar * x3i + ai * x3r;
        x3r = x2r - tr; x3i = x2i - ti; x2r += tr; x2i += ti;
        tr = br * x2r - bi * x2i; ti = br * x2i + bi * x2r;
        re[s] = x0r + tr; im[s] = x0i + ti; re[i2] = x0r - tr; im[i2] = x0i - ti;
        const ur = br * x3r - bi * x3i, ui = br * x3i + bi * x3r;
        tr = -sg * ui; ti = sg * ur;
        re[i1] = x1r + tr; im[i1] = x1i + ti; re[i3] = x1r - tr; im[i3] = x1i - ti;
      }
    }
  }
}

/** the same transform along y for every column at once: each "element" is a whole row of nx values */
function fftCols(re: Float64Array, im: Float64Array, nx: number, t: FFTTable, inverse: boolean) {
  const n = t.n, rev = t.rev, C = t.cos, S = t.sin;
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) {
      const a = i * nx, b = j * nx;
      for (let x = 0; x < nx; x++) {
        let v = re[a + x]; re[a + x] = re[b + x]; re[b + x] = v;
        v = im[a + x]; im[a + x] = im[b + x]; im[b + x] = v;
      }
    }
  }
  const sg = inverse ? 1 : -1;
  let q = 1;
  if (t.log & 1) {
    for (let s = 0; s < n; s += 2) {
      const a = s * nx, b = a + nx;
      for (let x = 0; x < nx; x++) {
        const ar = re[a + x], ai = im[a + x], br = re[b + x], bi = im[b + x];
        re[a + x] = ar + br; im[a + x] = ai + bi; re[b + x] = ar - br; im[b + x] = ai - bi;
      }
    }
    q = 2;
  }
  for (; q < n; q <<= 2) {
    const q4 = q << 2, sA = n / (2 * q), sB = n / q4;
    for (let j = 0; j < q; j++) {
      const ar = C[j * sA], ai = sg * S[j * sA], br = C[j * sB], bi = sg * S[j * sB];
      for (let s = j; s < n; s += q4) {
        const o0 = s * nx, o1 = o0 + q * nx, o2 = o1 + q * nx, o3 = o2 + q * nx;
        for (let x = 0; x < nx; x++) {
          let x0r = re[o0 + x], x0i = im[o0 + x], x1r = re[o1 + x], x1i = im[o1 + x];
          let x2r = re[o2 + x], x2i = im[o2 + x], x3r = re[o3 + x], x3i = im[o3 + x];
          let tr = ar * x1r - ai * x1i, ti = ar * x1i + ai * x1r;
          x1r = x0r - tr; x1i = x0i - ti; x0r += tr; x0i += ti;
          tr = ar * x3r - ai * x3i; ti = ar * x3i + ai * x3r;
          x3r = x2r - tr; x3i = x2i - ti; x2r += tr; x2i += ti;
          tr = br * x2r - bi * x2i; ti = br * x2i + bi * x2r;
          re[o0 + x] = x0r + tr; im[o0 + x] = x0i + ti; re[o2 + x] = x0r - tr; im[o2 + x] = x0i - ti;
          const ur = br * x3r - bi * x3i, ui = br * x3i + bi * x3r;
          tr = -sg * ui; ti = sg * ur;
          re[o1 + x] = x1r + tr; im[o1 + x] = x1i + ti; re[o3 + x] = x1r - tr; im[o3 + x] = x1i - ti;
        }
      }
    }
  }
}

/** 2D FFT in place (row-major, x fastest) */
export function fft2(re: Float64Array, im: Float64Array, tx: FFTTable, ty: FFTTable, inverse: boolean) {
  const nx = tx.n, ny = ty.n;
  for (let r = 0; r < ny; r++) fft1(re, im, r * nx, tx, inverse);
  fftCols(re, im, nx, ty, inverse);
}

// ───────────────────────────── grid ─────────────────────────────

export interface Grid {
  nx: number;
  ny: number;
  dx: number;
  lx: number;
  ly: number;
}
export function makeGrid(nx: number, ny: number, dx: number): Grid {
  return { nx, ny, dx, lx: nx * dx, ly: ny * dx };
}
/** cell-centre coordinates, symmetric about 0 */
export const gx = (g: Grid, i: number) => (i - g.nx / 2 + 0.5) * g.dx;
export const gy = (g: Grid, j: number) => (j - g.ny / 2 + 0.5) * g.dx;
/** fractional cell index of a world coordinate */
export const ix = (g: Grid, x: number) => x / g.dx + g.nx / 2 - 0.5;
export const iy = (g: Grid, y: number) => y / g.dx + g.ny / 2 - 0.5;
/** angular wavenumber of FFT bin i */
export const kOf = (n: number, L: number, i: number) => ((2 * Math.PI) / L) * (i < n / 2 ? i : i - n);

/** ψ = exp(−(x−x0)²/4σx² − (y−y0)²/4σy²) · e^{i(kx x + ky y)} — |ψ|² has std σ. add=true superposes. */
export function gaussian(g: Grid, re: Float64Array, im: Float64Array, x0: number, y0: number, sx: number, sy: number, kx: number, ky: number, add = false, amp = 1) {
  const { nx, ny } = g;
  const ax = 1 / (4 * sx * sx), ay = 1 / (4 * sy * sy);
  // normalisation of a single Gaussian: ∫|ψ|² = 2π σx σy
  const A = amp / Math.sqrt(2 * Math.PI * sx * sy);
  for (let j = 0; j < ny; j++) {
    const y = gy(g, j) - y0;
    const ey = Math.exp(-ay * y * y);
    const py = ky * (y + y0);
    const o = j * nx;
    for (let i = 0; i < nx; i++) {
      const x = gx(g, i) - x0;
      const e = A * ey * Math.exp(-ax * x * x);
      const ph = kx * (x + x0) + py;
      const r = e < 1e-300 ? 0 : e * Math.cos(ph);
      const m = e < 1e-300 ? 0 : e * Math.sin(ph);
      if (add) { re[o + i] += r; im[o + i] += m; }
      else { re[o + i] = r; im[o + i] = m; }
    }
  }
}

export function normOf(g: Grid, re: Float64Array, im: Float64Array) {
  let s = 0;
  for (let i = 0; i < re.length; i++) s += re[i] * re[i] + im[i] * im[i];
  return s * g.dx * g.dx;
}
export function normalize(g: Grid, re: Float64Array, im: Float64Array, target = 1) {
  const n = normOf(g, re, im);
  if (!(n > 0)) return 0;
  const f = Math.sqrt(target / n);
  for (let i = 0; i < re.length; i++) { re[i] *= f; im[i] *= f; }
  return n;
}

// ───────────────────────────── observables ─────────────────────────────

export interface Obs {
  norm: number;
  /** probability lost into the absorbing potential since the last reset */
  absorbed: number;
  absorbedL: number;
  absorbedR: number;
  /** probability currently left / right of splitX (excluding absorbed) */
  probL: number;
  probR: number;
  x: number; y: number;
  sx: number; sy: number;
  px: number; py: number;
  spx: number; spy: number;
  kin: number;
  pot: number;
  /** ⟨H⟩ per unit norm */
  E: number;
  maxP: number;
}
export function emptyObs(): Obs {
  return { norm: 1, absorbed: 0, absorbedL: 0, absorbedR: 0, probL: 0, probR: 0, x: 0, y: 0, sx: 0, sy: 0, px: 0, py: 0, spx: 0, spy: 0, kin: 0, pot: 0, E: 0, maxP: 0 };
}

// ───────────────────────────── simulator ─────────────────────────────

export class QSim {
  readonly g: Grid;
  readonly n: number;
  dt: number;
  readonly re: Float64Array;
  readonly im: Float64Array;
  readonly V: Float64Array;
  readonly W: Float64Array;
  /** potential half-step factor e^{−i V dt/2 − W dt/2} */
  private pr: Float64Array;
  private pi: Float64Array;
  /** probability fraction lost per half step: 1 − e^{−W dt} */
  private lossF: Float64Array;
  private hasW = false;
  /** kinetic factor e^{−i k² dt/2} / (nx ny) */
  private kr: Float64Array;
  private ki: Float64Array;
  readonly k2: Float64Array;
  readonly tx: FFTTable;
  readonly ty: FFTTable;
  private sr: Float64Array;
  private si: Float64Array;
  // imaginary-time factors
  private itTau = -1;
  private ipr: Float64Array;
  private ikr: Float64Array;

  t = 0;
  steps = 0;
  absorbed = 0;
  absorbedL = 0;
  absorbedR = 0;
  /** column index splitting "left" and "right" for transmission bookkeeping */
  splitCol: number;
  /** column where the probability current through a detector screen is integrated (−1 = off) */
  fluxCol = -1;
  /** ∫ max(Jx,0) dt dy per row, accumulated until read */
  readonly fluxAcc: Float64Array;

  constructor(g: Grid, dt: number) {
    this.g = g;
    this.n = g.nx * g.ny;
    this.dt = dt;
    const n = this.n;
    this.re = new Float64Array(n);
    this.im = new Float64Array(n);
    this.V = new Float64Array(n);
    this.W = new Float64Array(n);
    this.pr = new Float64Array(n);
    this.pi = new Float64Array(n);
    this.lossF = new Float64Array(n);
    this.kr = new Float64Array(n);
    this.ki = new Float64Array(n);
    this.k2 = new Float64Array(n);
    this.sr = new Float64Array(n);
    this.si = new Float64Array(n);
    this.ipr = new Float64Array(n);
    this.ikr = new Float64Array(n);
    this.tx = new FFTTable(g.nx);
    this.ty = new FFTTable(g.ny);
    this.fluxAcc = new Float64Array(g.ny);
    this.splitCol = g.nx >> 1;
    for (let j = 0; j < g.ny; j++) {
      const ky = kOf(g.ny, g.ly, j);
      for (let i = 0; i < g.nx; i++) {
        const kx = kOf(g.nx, g.lx, i);
        this.k2[j * g.nx + i] = kx * kx + ky * ky;
      }
    }
    this.setDt(dt);
  }

  setDt(dt: number) {
    this.dt = dt;
    const inv = 1 / this.n;
    for (let i = 0; i < this.n; i++) {
      const ph = 0.5 * this.k2[i] * dt;
      this.kr[i] = Math.cos(ph) * inv;
      this.ki[i] = -Math.sin(ph) * inv;
    }
    this.updatePotential();
    this.itTau = -1;
  }

  /** call after editing V or W (optionally only the cell rectangle [i0,i1)×[j0,j1) changed, W untouched) */
  updatePotential(i0 = 0, j0 = 0, i1 = this.g.nx, j1 = this.g.ny) {
    const h = 0.5 * this.dt;
    const nx = this.g.nx;
    const full = i0 === 0 && j0 === 0 && i1 === nx && j1 === this.g.ny;
    let hasW = false;
    for (let j = Math.max(0, j0); j < Math.min(this.g.ny, j1); j++) {
      for (let ii = Math.max(0, i0); ii < Math.min(nx, i1); ii++) {
        const i = j * nx + ii;
        const w = this.W[i] > 0 ? this.W[i] : 0;
        const m = w > 0 ? Math.exp(-w * h) : 1;
        const v = this.V[i];
        this.pr[i] = m * Math.cos(v * h);
        this.pi[i] = -m * Math.sin(v * h);
        this.lossF[i] = 1 - m * m;
        if (w > 0) hasW = true;
      }
    }
    if (full) this.hasW = hasW;
    this.itTau = -1;
  }

  resetCounters() {
    this.t = 0;
    this.steps = 0;
    this.absorbed = this.absorbedL = this.absorbedR = 0;
    this.fluxAcc.fill(0);
  }

  private potentialHalf() {
    const { re, im, pr, pi } = this;
    const n = this.n;
    if (this.hasW) {
      const { nx, ny } = this.g;
      const lf = this.lossF;
      const sc = this.splitCol;
      let lossL = 0, lossR = 0;
      for (let j = 0; j < ny; j++) {
        const o = j * nx;
        for (let i = 0; i < nx; i++) {
          const k = o + i;
          const a = re[k], b = im[k];
          const f = lf[k];
          if (f > 0) {
            const p = (a * a + b * b) * f;
            if (i < sc) lossL += p; else lossR += p;
          }
          const c = pr[k], d = pi[k];
          re[k] = a * c - b * d;
          im[k] = a * d + b * c;
        }
      }
      const da = this.g.dx * this.g.dx;
      this.absorbedL += lossL * da;
      this.absorbedR += lossR * da;
      this.absorbed += (lossL + lossR) * da;
    } else {
      for (let k = 0; k < n; k++) {
        const a = re[k], b = im[k], c = pr[k], d = pi[k];
        re[k] = a * c - b * d;
        im[k] = a * d + b * c;
      }
    }
  }

  private kinetic() {
    const { re, im, kr, ki } = this;
    fft2(re, im, this.tx, this.ty, false);
    for (let k = 0; k < this.n; k++) {
      const a = re[k], b = im[k], c = kr[k], d = ki[k];
      re[k] = a * c - b * d;
      im[k] = a * d + b * c;
    }
    fft2(re, im, this.tx, this.ty, true);
  }

  private accumulateFlux() {
    const c = this.fluxCol;
    const { nx, ny, dx } = this.g;
    if (c < 1 || c >= nx - 1) return;
    const { re, im } = this;
    const f = this.dt * dx / (2 * dx); // dt·dy / (2dx) for the central difference
    for (let j = 0; j < ny; j++) {
      const k = j * nx + c;
      // Jx = Im(ψ* ∂xψ) = Re ψ · ∂x Im ψ − Im ψ · ∂x Re ψ
      const J = re[k] * (im[k + 1] - im[k - 1]) - im[k] * (re[k + 1] - re[k - 1]);
      if (J > 0) this.fluxAcc[j] += J * f;
    }
  }

  /** advance n real-time steps */
  step(n = 1) {
    for (let s = 0; s < n; s++) {
      this.potentialHalf();
      this.kinetic();
      this.potentialHalf();
      this.t += this.dt;
      this.steps++;
      if (this.fluxCol >= 0) this.accumulateFlux();
    }
  }

  private prepImag(tau: number) {
    if (this.itTau === tau) return;
    this.itTau = tau;
    const inv = 1 / this.n;
    for (let i = 0; i < this.n; i++) {
      this.ikr[i] = Math.exp(-0.5 * this.k2[i] * tau) * inv;
      // clamp the exponent so deep wells cannot overflow between renormalisations
      this.ipr[i] = Math.exp(Math.max(-60, Math.min(60, -0.5 * this.V[i] * tau)));
    }
  }

  /**
   * One imaginary-time step of size τ, then renormalise (and project out `ortho` states first).
   * Returns the energy estimate E ≈ −ln(‖ψ'‖²/‖ψ‖²)/(2τ).
   */
  imagStep(tau: number, ortho: { re: Float64Array; im: Float64Array }[] = []) {
    this.prepImag(tau);
    const { re, im, ipr, ikr } = this;
    const n = this.n;
    for (let k = 0; k < n; k++) { re[k] *= ipr[k]; im[k] *= ipr[k]; }
    fft2(re, im, this.tx, this.ty, false);
    for (let k = 0; k < n; k++) { re[k] *= ikr[k]; im[k] *= ikr[k]; }
    fft2(re, im, this.tx, this.ty, true);
    for (let k = 0; k < n; k++) { re[k] *= ipr[k]; im[k] *= ipr[k]; }
    for (const o of ortho) this.project(o.re, o.im);
    const nrm = normalize(this.g, re, im, 1);
    return nrm > 0 ? -Math.log(nrm) / (2 * tau) : 0;
  }

  /** ψ ← ψ − ⟨φ|ψ⟩ φ   (φ normalised) */
  project(fr: Float64Array, fi: Float64Array) {
    const { re, im } = this;
    let cr = 0, ci = 0;
    for (let k = 0; k < this.n; k++) {
      // conj(φ) ψ
      cr += fr[k] * re[k] + fi[k] * im[k];
      ci += fr[k] * im[k] - fi[k] * re[k];
    }
    const da = this.g.dx * this.g.dx;
    cr *= da; ci *= da;
    for (let k = 0; k < this.n; k++) {
      re[k] -= cr * fr[k] - ci * fi[k];
      im[k] -= cr * fi[k] + ci * fr[k];
    }
  }

  /**
   * Full set of expectation values. If kimg is given (length M·M) it receives |φ(k)|²
   * on the central M×M k-points (fft-shifted, normalised to its max).
   */
  observe(out: Obs, kimg?: Float32Array, M = 0, K = 0) {
    const { nx, ny, dx } = this.g;
    const { re, im, V } = this;
    const da = dx * dx;
    let s = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sv = 0, mx = 0, pl = 0, pr = 0;
    const sc = this.splitCol;
    for (let j = 0; j < ny; j++) {
      const y = gy(this.g, j);
      const o = j * nx;
      let rowS = 0, rowX = 0, rowXX = 0, rowV = 0, rowL = 0;
      for (let i = 0; i < nx; i++) {
        const k = o + i;
        const p = re[k] * re[k] + im[k] * im[k];
        const x = (i - nx / 2 + 0.5) * dx;
        rowS += p; rowX += p * x; rowXX += p * x * x; rowV += p * V[k];
        if (i < sc) rowL += p;
        if (p > mx) mx = p;
      }
      s += rowS; sx += rowX; sxx += rowXX; sv += rowV;
      sy += rowS * y; syy += rowS * y * y;
      pl += rowL; pr += rowS - rowL;
    }
    const norm = s * da;
    out.norm = norm;
    out.maxP = mx;
    out.absorbed = this.absorbed;
    out.absorbedL = this.absorbedL;
    out.absorbedR = this.absorbedR;
    out.probL = pl * da;
    out.probR = pr * da;
    if (s > 0) {
      out.x = sx / s; out.y = sy / s;
      out.sx = Math.sqrt(Math.max(0, sxx / s - out.x * out.x));
      out.sy = Math.sqrt(Math.max(0, syy / s - out.y * out.y));
      out.pot = sv / s;
    }
    // momentum space
    const fr = this.sr, fi = this.si;
    fr.set(re); fi.set(im);
    fft2(fr, fi, this.tx, this.ty, false);
    let w = 0, kx1 = 0, ky1 = 0, kxx = 0, kyy = 0;
    let kmax = 0;
    for (let j = 0; j < ny; j++) {
      const ky = kOf(ny, this.g.ly, j);
      const o = j * nx;
      for (let i = 0; i < nx; i++) {
        const k = o + i;
        const p = fr[k] * fr[k] + fi[k] * fi[k];
        const kx = kOf(nx, this.g.lx, i);
        w += p; kx1 += p * kx; ky1 += p * ky; kxx += p * kx * kx; kyy += p * ky * ky;
        if (p > kmax) kmax = p;
      }
    }
    if (w > 0) {
      out.px = kx1 / w; out.py = ky1 / w;
      out.spx = Math.sqrt(Math.max(0, kxx / w - out.px * out.px));
      out.spy = Math.sqrt(Math.max(0, kyy / w - out.py * out.py));
      out.kin = 0.5 * (kxx + kyy) / w;
    }
    out.E = out.kin + out.pot;
    if (kimg && M > 0 && K > 0) {
      // sample |φ|² on a square window k ∈ [−K, K]² (nearest FFT bin), +ky up
      const inv = kmax > 0 ? 1 / kmax : 0;
      const dkx = (2 * Math.PI) / this.g.lx, dky = (2 * Math.PI) / this.g.ly;
      for (let b = 0; b < M; b++) {
        const ky = K - ((b + 0.5) * 2 * K) / M;
        const jj = Math.round(ky / dky);
        const okY = Math.abs(jj) < ny / 2;
        const j = ((jj % ny) + ny) % ny;
        for (let a = 0; a < M; a++) {
          const kx = -K + ((a + 0.5) * 2 * K) / M;
          const ii = Math.round(kx / dkx);
          if (!okY || Math.abs(ii) >= nx / 2) { kimg[b * M + a] = 0; continue; }
          const i = ((ii % nx) + nx) % nx;
          const k = j * nx + i;
          kimg[b * M + a] = (fr[k] * fr[k] + fi[k] * fi[k]) * inv;
        }
      }
    }
    return out;
  }

  /**
   * Projective position measurement: with probability ‖ψ‖² the particle is found at a point
   * sampled from |ψ|²; ψ collapses to a normalised Gaussian of width σ there.
   * Returns null if it was not found (it had already been absorbed).
   */
  measurePosition(rand: () => number, sigma: number): { x: number; y: number } | null {
    const { re, im } = this;
    const g = this.g;
    const da = g.dx * g.dx;
    let total = 0;
    for (let k = 0; k < this.n; k++) total += re[k] * re[k] + im[k] * im[k];
    const norm = total * da;
    if (rand() > Math.min(1, norm)) return null;
    let u = rand() * total;
    let idx = this.n - 1;
    for (let k = 0; k < this.n; k++) {
      u -= re[k] * re[k] + im[k] * im[k];
      if (u <= 0) { idx = k; break; }
    }
    const i = idx % g.nx, j = (idx / g.nx) | 0;
    const x = gx(g, i) + (rand() - 0.5) * g.dx;
    const y = gy(g, j) + (rand() - 0.5) * g.dx;
    gaussian(g, re, im, x, y, sigma, sigma, 0, 0);
    normalize(g, re, im, 1);
    return { x, y };
  }
}

// ───────────────────────────── 1D eigenstates ─────────────────────────────

/**
 * Lowest `count` eigenstates of H = −½ d²/dx² + V(x) on a periodic 1D grid by imaginary-time
 * split-operator relaxation with Gram–Schmidt. States are real, normalised (Σ φ² dx = 1),
 * returned with energies from the spectral ⟨H⟩.
 */
export function eigen1D(V: Float64Array, dx: number, count: number, tau = 0.005, iters = 20000) {
  const n = V.length;
  const t = new FFTTable(n);
  const L = n * dx;
  const k2 = new Float64Array(n);
  for (let i = 0; i < n; i++) { const k = kOf(n, L, i); k2[i] = k * k; }
  const states: Float64Array[] = [];
  const energies: number[] = [];
  const re = new Float64Array(n), im = new Float64Array(n);
  const ep = new Float64Array(n), ek = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    ep[i] = Math.exp(Math.max(-60, Math.min(60, -0.5 * V[i] * tau)));
    ek[i] = Math.exp(-0.5 * k2[i] * tau) / n;
  }
  const nrm = () => {
    let s = 0;
    for (let i = 0; i < n; i++) s += re[i] * re[i];
    const f = 1 / Math.sqrt(s * dx);
    for (let i = 0; i < n; i++) re[i] *= f;
  };
  for (let c = 0; c < count; c++) {
    // initial guess: Gaussian × polynomial of order c around the potential minimum
    let vmin = Infinity, imin = n >> 1;
    for (let i = 0; i < n; i++) if (V[i] < vmin) { vmin = V[i]; imin = i; }
    const xc = (n >> 1) * dx, w = L / 8;
    for (let i = 0; i < n; i++) {
      const x = i * dx - xc;
      re[i] = Math.exp(-(x * x) / (2 * w * w)) * Math.pow(x / w + 0.3, c) + 1e-3 * Math.sin(i * 1.7 + c);
    }
    void imin;
    let Eprev = Infinity;
    for (let it = 0; it < iters; it++) {
      for (let i = 0; i < n; i++) { re[i] *= ep[i]; im[i] = 0; }
      fft1(re, im, 0, t, false);
      for (let i = 0; i < n; i++) { re[i] *= ek[i]; im[i] *= ek[i]; }
      fft1(re, im, 0, t, true);
      for (let i = 0; i < n; i++) re[i] *= ep[i];
      for (const s of states) {
        let d = 0;
        for (let i = 0; i < n; i++) d += s[i] * re[i];
        d *= dx;
        for (let i = 0; i < n; i++) re[i] -= d * s[i];
      }
      let s2 = 0;
      for (let i = 0; i < n; i++) s2 += re[i] * re[i];
      const E = -Math.log(s2 * dx) / (2 * tau);
      nrm();
      if (it > 50 && Math.abs(E - Eprev) < 1e-13 * Math.max(1, Math.abs(E))) break;
      Eprev = E;
    }
    const st = Float64Array.from(re);
    states.push(st);
    // spectral energy
    const fr = Float64Array.from(st), fi = new Float64Array(n);
    fft1(fr, fi, 0, t, false);
    let w2 = 0, kin = 0;
    for (let i = 0; i < n; i++) { const p = fr[i] * fr[i] + fi[i] * fi[i]; w2 += p; kin += 0.5 * k2[i] * p; }
    let pot = 0;
    for (let i = 0; i < n; i++) pot += V[i] * st[i] * st[i] * dx;
    energies.push(kin / w2 + pot);
  }
  return { states, energies };
}

/** analytic plane-wave transmission through a rectangular barrier of height V0 and width a at energy E (ħ=m=1) */
export function barrierT(E: number, V0: number, a: number) {
  if (E <= 0) return 0;
  if (V0 === 0) return 1;
  if (Math.abs(E - V0) < 1e-9) return 1 / (1 + (V0 * a * a) / 2);
  if (E < V0) {
    const kap = Math.sqrt(2 * (V0 - E));
    const sh = Math.sinh(Math.min(kap * a, 300));
    return 1 / (1 + (V0 * V0 * sh * sh) / (4 * E * (V0 - E)));
  }
  const kp = Math.sqrt(2 * (E - V0));
  const sn = Math.sin(kp * a);
  return 1 / (1 + (V0 * V0 * sn * sn) / (4 * E * (E - V0)));
}

/** T averaged over a Gaussian packet's kx distribution: |φ(k)|² ∝ exp(−(k−k0)²/(2σk²)), σk = 1/(2σx) */
export function barrierTPacket(k0: number, sigmaX: number, V0: number, a: number) {
  const sk = 1 / (2 * sigmaX);
  let s = 0, w = 0;
  for (let i = -400; i <= 400; i++) {
    const k = k0 + (i / 100) * sk;
    if (k <= 0) continue;
    const p = Math.exp(-0.5 * (i / 100) * (i / 100));
    s += p * barrierT(0.5 * k * k, V0, a);
    w += p;
  }
  return w > 0 ? s / w : 0;
}
