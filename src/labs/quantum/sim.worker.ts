/// <reference lib="webworker" />
/**
 * Quantum lab simulation worker: owns the QSim state, steps it on request and ships
 * Float32 snapshots of ψ, observables, |φ(k)|² and detector flux back to the main thread.
 */
import { QSim, makeGrid, gaussian, normalize, emptyObs, gx, gy, type Obs } from './engine';

export type InMsg =
  | { type: 'init'; epoch: number; nx: number; ny: number; dx: number; dt: number; re: Float64Array; im: Float64Array; V: Float64Array; W: Float64Array; splitCol: number; fluxCol: number; oddSym: boolean; kM: number; kK: number }
  | { type: 'potential'; V: Float64Array; W: Float64Array }
  | { type: 'potRect'; i0: number; j0: number; w: number; h: number; V: Float64Array }
  | { type: 'psi'; re: Float64Array; im: Float64Array; resetClock: boolean }
  | { type: 'gaussian'; x0: number; y0: number; sx: number; sy: number; kx: number; ky: number; add: boolean }
  | { type: 'measure'; sigma: number }
  | { type: 'imag'; which: 0 | 1 }
  | { type: 'stopImag' }
  | { type: 'step'; n: number; maxMs: number; recycle: ArrayBuffer[] };

export interface ImagInfo { which: 0 | 1; stage: 0 | 1; tau: number; E: number; iter: number }

export type OutMsg =
  | { type: 'frame'; epoch: number; reply: boolean; done: number; nx: number; ny: number; re: Float32Array; im: Float32Array; kimg: Float32Array | null; kM: number; obs: Obs; flux: Float32Array | null; t: number; steps: number; imag: ImagInfo | null; ms: number }
  | { type: 'measured'; epoch: number; found: boolean; x: number; y: number }
  | { type: 'imagDone'; epoch: number; which: 0 | 1; E: number; iters: number }
  | { type: 'error'; message: string };

const ctx = self as unknown as DedicatedWorkerGlobalScope;

let sim: QSim | null = null;
let epoch = 0;
let oddSym = false;
let kM = 0;
let kK = 0;
const pool: ArrayBuffer[] = [];
const obs: Obs = emptyObs();

// imaginary-time state
const TAUS = [0.05, 0.02, 0.008, 0.003];
let imag: { which: 0 | 1; stage: 0 | 1; ti: number; Ep: number; iter: number; calm: number } | null = null;
let ground: { re: Float64Array; im: Float64Array } | null = null;
let groundValid = false;

function antisymmetrize(s: QSim) {
  if (!oddSym) return;
  const { nx, ny } = s.g;
  const re = s.re, im = s.im;
  for (let j = 0; j < ny / 2; j++) {
    const jm = ny - 1 - j;
    for (let i = 0; i < nx / 2; i++) {
      const im_ = nx - 1 - i;
      const a = j * nx + i, b = j * nx + im_, c = jm * nx + i, d = jm * nx + im_;
      // odd in x and in y: ψ(x,y) for the (+,+) quadrant d is the master copy
      const r = 0.25 * (re[d] - re[c] - re[b] + re[a]);
      const m = 0.25 * (im[d] - im[c] - im[b] + im[a]);
      re[d] = r; im[d] = m;
      re[c] = -r; im[c] = -m;
      re[b] = -r; im[b] = -m;
      re[a] = r; im[a] = m;
    }
  }
  normalize(s.g, re, im, 1);
}

function getBuf(n: number): Float32Array {
  while (pool.length) {
    const b = pool.pop()!;
    if (b.byteLength === n * 4) return new Float32Array(b);
  }
  return new Float32Array(n);
}

function observeQuadrantFix(s: QSim, o: Obs) {
  if (!oddSym) return;
  // position moments over the physical box (the +,+ quadrant) only
  const { nx, ny, dx } = s.g;
  let w = 0, sx = 0, sy = 0, sxx = 0, syy = 0;
  for (let j = ny / 2; j < ny; j++) {
    const y = gy(s.g, j);
    for (let i = nx / 2; i < nx; i++) {
      const k = j * nx + i;
      const p = s.re[k] * s.re[k] + s.im[k] * s.im[k];
      const x = gx(s.g, i);
      w += p; sx += p * x; sy += p * y; sxx += p * x * x; syy += p * y * y;
    }
  }
  if (w > 0) {
    o.x = sx / w; o.y = sy / w;
    o.sx = Math.sqrt(Math.max(0, sxx / w - o.x * o.x));
    o.sy = Math.sqrt(Math.max(0, syy / w - o.y * o.y));
  }
  void dx;
}

function sendFrame(reply: boolean, done: number, ms: number) {
  if (!sim) return;
  const n = sim.n;
  const re = getBuf(n), im = getBuf(n);
  for (let k = 0; k < n; k++) { re[k] = sim.re[k]; im[k] = sim.im[k]; }
  const kimg = kM > 0 ? getBuf(kM * kM) : null;
  sim.observe(obs, kimg ?? undefined, kM, kK);
  observeQuadrantFix(sim, obs);
  let flux: Float32Array | null = null;
  if (sim.fluxCol >= 0) {
    flux = new Float32Array(sim.g.ny);
    for (let j = 0; j < sim.g.ny; j++) flux[j] = sim.fluxAcc[j];
    sim.fluxAcc.fill(0);
  }
  const msg: OutMsg = {
    type: 'frame', epoch, reply, done, nx: sim.g.nx, ny: sim.g.ny, re, im, kimg, kM, obs: { ...obs }, flux,
    t: sim.t, steps: sim.steps, ms,
    imag: imag ? { which: imag.which, stage: imag.stage, tau: TAUS[imag.ti], E: imag.Ep, iter: imag.iter } : null,
  };
  const tr: Transferable[] = [re.buffer, im.buffer];
  if (kimg) tr.push(kimg.buffer);
  if (flux) tr.push(flux.buffer);
  ctx.postMessage(msg, tr);
}

function startImagStage(s: QSim, which: 0 | 1, stage: 0 | 1) {
  const { re, im } = s;
  const n = s.n;
  if (stage === 0) {
    // guess: |ψ| plus a broad Gaussian (positive ⇒ overlaps the nodeless ground state)
    const tmpR = new Float64Array(n), tmpI = new Float64Array(n);
    gaussian(s.g, tmpR, tmpI, 0, 0, s.g.lx / 7, s.g.ly / 7, 0, 0);
    for (let k = 0; k < n; k++) {
      re[k] = Math.hypot(re[k], im[k]) + 0.5 * tmpR[k];
      im[k] = 0;
    }
    if (oddSym) {
      // in the odd-extended box the "ground state" is the lowest odd-odd state: seed with sin·sin
      for (let j = 0; j < s.g.ny; j++) for (let i = 0; i < s.g.nx; i++) {
        const x = gx(s.g, i), y = gy(s.g, j);
        re[j * s.g.nx + i] += Math.sin((Math.PI * x) / (s.g.lx / 2)) * Math.sin((Math.PI * y) / (s.g.ly / 2));
      }
      antisymmetrize(s);
    }
  } else if (ground) {
    // guess: current state + a dipole-shaped perturbation of the ground state
    let mx = 0, my = 0, w = 0;
    for (let j = 0; j < s.g.ny; j++) for (let i = 0; i < s.g.nx; i++) {
      const k = j * s.g.nx + i;
      const p = ground.re[k] ** 2 + ground.im[k] ** 2;
      mx += p * gx(s.g, i); my += p * gy(s.g, j); w += p;
    }
    mx /= w || 1; my /= w || 1;
    for (let j = 0; j < s.g.ny; j++) for (let i = 0; i < s.g.nx; i++) {
      const k = j * s.g.nx + i;
      const d = (gx(s.g, i) - mx) + 0.37 * (gy(s.g, j) - my);
      re[k] = 0.3 * re[k] + d * Math.hypot(ground.re[k], ground.im[k]);
      im[k] = 0.3 * im[k];
    }
    if (oddSym) antisymmetrize(s);
  }
  normalize(s.g, re, im, 1);
  imag = { which, stage, ti: 0, Ep: Infinity, iter: imag?.iter ?? 0, calm: 0 };
}

function runImag(s: QSim, maxMs: number) {
  if (!imag) return 0;
  const t0 = performance.now();
  let done = 0;
  while (imag && performance.now() - t0 < maxMs) {
    const tau = TAUS[imag.ti];
    const ortho = imag.stage === 1 && ground ? [ground] : [];
    for (let r = 0; r < 4; r++) {
      const E = s.imagStep(tau, ortho);
      if (oddSym && (imag.iter & 15) === 0) antisymmetrize(s);
      imag.iter++;
      done++;
      const tol = 2e-9 * Math.max(1, Math.abs(E));
      if (Math.abs(E - imag.Ep) < tol) imag.calm++;
      else imag.calm = 0;
      imag.Ep = E;
    }
    if (imag.calm > 12 || imag.iter > 40000) {
      // converged at this τ → refine τ, or finish the stage
      if (imag.ti < TAUS.length - 1 && imag.iter <= 40000) {
        imag.ti++;
        imag.calm = 0;
        imag.Ep = Infinity;
      } else if (imag.which === 1 && imag.stage === 0) {
        ground = { re: Float64Array.from(s.re), im: Float64Array.from(s.im) };
        groundValid = true;
        startImagStage(s, 1, 1);
      } else {
        if (imag.stage === 0) {
          ground = { re: Float64Array.from(s.re), im: Float64Array.from(s.im) };
          groundValid = true;
        }
        const which = imag.which, iters = imag.iter;
        imag = null;
        s.observe(obs);
        s.resetCounters();
        ctx.postMessage({ type: 'imagDone', epoch, which, E: obs.E, iters } satisfies OutMsg);
      }
    }
  }
  return done;
}

ctx.onmessage = (e: MessageEvent<InMsg>) => {
  try {
    const m = e.data;
    switch (m.type) {
      case 'init': {
        epoch = m.epoch;
        oddSym = m.oddSym;
        kM = m.kM;
        kK = m.kK;
        const g = makeGrid(m.nx, m.ny, m.dx);
        if (!sim || sim.g.nx !== m.nx || sim.g.ny !== m.ny || sim.g.dx !== m.dx) sim = new QSim(g, m.dt);
        sim.V.set(m.V);
        sim.W.set(m.W);
        sim.setDt(m.dt);
        sim.re.set(m.re);
        sim.im.set(m.im);
        sim.splitCol = m.splitCol;
        sim.fluxCol = m.fluxCol;
        sim.resetCounters();
        imag = null;
        groundValid = false;
        pool.length = 0;
        sendFrame(false, 0, 0);
        break;
      }
      case 'potential':
        if (!sim) break;
        sim.V.set(m.V);
        sim.W.set(m.W);
        sim.updatePotential();
        groundValid = false;
        break;
      case 'potRect': {
        if (!sim) break;
        const nx = sim.g.nx;
        for (let j = 0; j < m.h; j++) for (let i = 0; i < m.w; i++) sim.V[(m.j0 + j) * nx + m.i0 + i] = m.V[j * m.w + i];
        sim.updatePotential(m.i0, m.j0, m.i0 + m.w, m.j0 + m.h);
        groundValid = false;
        break;
      }
      case 'psi':
        if (!sim) break;
        sim.re.set(m.re);
        sim.im.set(m.im);
        imag = null;
        if (m.resetClock) sim.resetCounters();
        break;
      case 'gaussian':
        if (!sim) break;
        imag = null;
        if (m.add) {
          // superpose with equal weight: scale the new packet to the current norm
          gaussian(sim.g, sim.re, sim.im, m.x0, m.y0, m.sx, m.sy, m.kx, m.ky, true, 1);
        } else {
          gaussian(sim.g, sim.re, sim.im, m.x0, m.y0, m.sx, m.sy, m.kx, m.ky, false);
          sim.resetCounters();
        }
        if (oddSym) antisymmetrize(sim);
        normalize(sim.g, sim.re, sim.im, 1);
        break;
      case 'measure': {
        if (!sim) break;
        imag = null;
        const r = sim.measurePosition(Math.random, m.sigma);
        let x = r?.x ?? 0, y = r?.y ?? 0;
        if (r && oddSym) {
          // fold onto the physical box and rebuild the odd-extended collapsed state
          x = Math.abs(x); y = Math.abs(y);
          gaussian(sim.g, sim.re, sim.im, x, y, m.sigma, m.sigma, 0, 0);
          antisymmetrize(sim);
        }
        if (r) sim.absorbed = sim.absorbedL = sim.absorbedR = 0;
        ctx.postMessage({ type: 'measured', epoch, found: !!r, x, y } satisfies OutMsg);
        break;
      }
      case 'imag':
        if (!sim) break;
        if (m.which === 1 && (!groundValid || !ground)) startImagStage(sim, 1, 0);
        else startImagStage(sim, m.which, m.which === 1 ? 1 : 0);
        break;
      case 'stopImag':
        imag = null;
        break;
      case 'step': {
        for (const b of m.recycle) pool.push(b);
        if (!sim) break;
        const t0 = performance.now();
        let done = 0;
        if (imag) done = runImag(sim, m.maxMs);
        else {
          while (done < m.n) {
            sim.step(1);
            done++;
            if ((done & 1) === 0 && performance.now() - t0 > m.maxMs) break;
          }
          if (oddSym && sim.steps % 256 < done) {
            // keep the exact symmetry free of round-off drift
            antisymmetrize(sim);
          }
        }
        sendFrame(true, imag ? 0 : done, performance.now() - t0);
        break;
      }
    }
  } catch (err) {
    ctx.postMessage({ type: 'error', message: String((err as Error)?.message ?? err) } satisfies OutMsg);
  }
};
