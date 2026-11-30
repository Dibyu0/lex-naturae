/**
 * Headless physics check for the thermodynamics engine.
 *   node src/labs/thermo/thermo.check.ts
 * (Node ≥ 22 type-stripping; the engine has no DOM or runtime imports.)
 */
import type * as EngineMod from './engine';
import type * as AnalysisMod from './analysis';

const E: typeof EngineMod = await import('./engine' + '.ts');
const A: typeof AnalysisMod = await import('./analysis' + '.ts');

const log = (s: string) => console.log(s);
const f = (v: number, d = 4) => (Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(2) : v.toFixed(d));

function gas(N: number, r: number, W: number, H: number, T: number, mode: 'mb' | 'equal' = 'mb') {
  const e = new E.ThermoEngine(4096);
  e.W = W;
  e.H = H;
  e.rSmall = r;
  e.clear();
  e.fill(N, 0, 0, W, H, () => 0, T, mode);
  return e;
}

// ── 1. hard-disk energy conservation over 10^5 collisions ─────────────────
{
  const e = gas(1000, 0.5, 60, 40, 1);
  const E0 = e.totalEnergy();
  const t0 = performance.now();
  let maxDev = 0;
  while (e.pairColl < 100000) {
    e.advance(0.2, 1e9);
    maxDev = Math.max(maxDev, Math.abs(e.totalEnergy() - E0) / E0);
  }
  const E1 = e.totalEnergy();
  log(`[1] HD energy, N=${e.n}, η=${f(A.packing(e), 3)}: ${e.pairColl} pair collisions + ${e.wallHits} wall hits in t=${f(e.t, 1)}τ`);
  log(`    relative drift ΔE/E = ${(Math.abs(E1 - E0) / E0).toExponential(2)}   max |ΔE/E| = ${maxDev.toExponential(2)}   (${f(performance.now() - t0, 0)} ms)`);
}

// ── 1b. same with gravity (KE + PE) ─────────────────────────────────────
{
  const e = gas(800, 0.4, 60, 40, 1);
  e.g = 0.08;
  const E0 = e.totalEnergy();
  while (e.pairColl < 100000) e.advance(0.2, 1e9);
  const E1 = e.totalEnergy();
  log(`[1b] HD + gravity g=0.08: ${e.pairColl} collisions, ΔE/E = ${(Math.abs(E1 - E0) / E0).toExponential(2)}`);
}

// ── 2. approach to Maxwell–Boltzmann from equal speeds (H-theorem) ─────────
{
  const e = gas(2400, 0.35, 120, 66, 1, 'equal');
  const scratch = new Float64Array(60);
  const T = e.temperature();
  const Hs: string[] = [];
  for (const tt of [0, 1, 2, 4, 8, 16, 40]) {
    while (e.t < tt) e.advance(Math.min(0.2, tt - e.t + 1e-9), 1e9);
    Hs.push(`t=${tt}:${f(A.hFunction(e, scratch, 6 * Math.sqrt(T)), 3)}`);
  }
  // pool many independent snapshots for the distribution test
  let Dsum = 0, nsnap = 0;
  let chi = 0, dof = 0;
  for (let k = 0; k < 10; k++) {
    const t1 = e.t + 5;
    while (e.t < t1) e.advance(0.2, 1e9);
    Dsum += A.ksStatistic(e, e.temperature()).D;
    const c = A.chiSquare(e, e.temperature());
    chi += c.chi2;
    dof += c.dof;
    nsnap++;
  }
  const ks = A.ksStatistic(e, e.temperature());
  log(`[2] H-theorem, N=${e.n}: H(t) ${Hs.join('  ')}   H_eq=${f(A.hEquilibrium(T), 3)}`);
  log(`    KS distance vs 2D MB: D=${f(ks.D, 4)} (5% critical ${f(1.36 / Math.sqrt(ks.n), 4)}), mean over ${nsnap} snapshots ${f(Dsum / nsnap, 4)}`);
  log(`    χ² = ${f(chi, 1)} for ${dof} dof pooled (χ²/dof = ${f(chi / dof, 3)})`);
}

// ── 3. dilute gas: Z = PA/NkT ≈ 1, and mean free path ─────────────────────
for (const [N, r, W, H] of [
  [300, 0.3, 100, 60],
  [1500, 0.5, 60, 40],
] as const) {
  const e = gas(N, r, W, H, 1);
  // equilibrate
  while (e.t < 20) e.advance(0.2, 1e9);
  const I0 = e.impulse, t0 = e.t, c0 = e.pairColl;
  let Tsum = 0, k = 0;
  while (e.t < t0 + (N < 500 ? 3000 : 600)) {
    e.advance(0.2, 1e9);
    Tsum += e.temperature();
    k++;
  }
  const T = Tsum / k;
  const P = (e.impulse - I0) / ((e.t - t0) * e.accessiblePerimeter());
  const Z = (P * e.accessibleArea()) / (e.n * T);
  const eta = A.packing(e);
  const rate = (e.pairColl - c0) / (e.t - t0);
  const vmean = Math.sqrt((Math.PI * T) / 2);
  const lam = (vmean * e.n) / (2 * rate);
  const nDen = e.n / e.boxArea();
  const lamTh = 1 / (2 * Math.SQRT2 * nDen * 2 * r * A.contactG(eta));
  log(`[3] N=${N} r=${r}: η=${f(eta, 3)} T=${f(T, 4)} P=${f(P, 5)}  Z=${f(Z, 4)}  Henderson Z=${f(A.hendersonZ(eta), 4)}  |  λ=${f(lam, 3)} vs Enskog ${f(lamTh, 3)}`);
}

// ── 4. Lennard-Jones velocity-Verlet energy conservation ─────────────────
{
  const e = new E.ThermoEngine(4096);
  e.W = 50;
  e.H = 40;
  e.setModel('lj');
  e.clear();
  e.fill(900, 0, 0, 50, 40, () => 0, 0.8);
  // let it relax off the lattice, then measure
  while (e.t < 10) e.advance(0.05, 1e9);
  const E0 = e.totalEnergy();
  const t0 = e.t;
  let maxDev = 0;
  while (e.t < t0 + 100) {
    e.advance(0.05, 1e9);
    maxDev = Math.max(maxDev, Math.abs(e.totalEnergy() - E0));
  }
  const E1 = e.totalEnergy();
  log(`[4] LJ N=${e.n}, h=${e.lastH}: over 100τ ΔE/N = ${f((E1 - E0) / e.n, 6)} ε  max|ΔE|/N = ${f(maxDev / e.n, 6)} ε  (T=${f(e.temperature(), 3)}, U/N=${f(e.pot / e.n, 3)})`);
}

// ── 5. thermal walls & barometric atmosphere ─────────────────────────────
{
  const e = gas(400, 0.3, 60, 40, 0.5);
  e.thermL = e.thermR = true;
  e.TL = e.TR = 2;
  while (e.t < 400) e.advance(0.2, 1e9);
  let Ts = 0, k = 0;
  while (e.t < 800) {
    e.advance(0.2, 1e9);
    Ts += e.temperature();
    k++;
  }
  log(`[5] two thermal walls at T=2 → gas T = ${f(Ts / k, 3)}`);
}
{
  // dilute (η ≈ 0.01) so excluded-volume corrections at the floor are negligible
  const e = gas(250, 0.25, 80, 80, 1);
  e.g = 0.05; // scale height kT/mg = 20σ
  while (e.t < 300) e.advance(0.2, 1e9);
  const hist = new Float64Array(16), acc = new Float64Array(16);
  let Ts = 0, k = 0;
  while (e.t < 2300) {
    e.advance(0.2, 1e9);
    A.profileY(e, 0, hist);
    for (let b = 0; b < 16; b++) acc[b] += hist[b];
    Ts += e.temperature();
    k++;
  }
  const T = Ts / k;
  // fit ln n(y) slope
  const xs: number[] = [], ys: number[] = [];
  for (let b = 0; b < 16; b++) if (acc[b] > 0) {
    xs.push(((b + 0.5) * 80) / 16);
    ys.push(Math.log(acc[b]));
  }
  const fit = A.linFit(xs, ys, xs.length, 0);
  log(`[5b] barometric: fitted scale height ${f(-1 / fit.b, 2)}σ vs kT/mg = ${f(T / 0.05, 2)}σ (T=${f(T, 3)})`);
}

// ── 6. adiabatic compression T·A = const (γ = 2) ────────────────────────
{
  const e = gas(300, 0.3, 100, 60, 1);
  e.pistonOn = true;
  e.pX = 100;
  e.pistonMode = 'cycle';
  e.cyclePeriod = 4000;
  e.cycleT = 0;
  while (e.t < 20) e.advance(0.2, 1e9);
  e.cycleT = 0;
  const T0 = e.temperature(), A0 = e.accessibleArea();
  while (e.t < 20 + 2000) e.advance(0.25, 1e9);
  const T1 = e.temperature(), A1 = e.accessibleArea();
  const NB = e.n * 2 * Math.PI * 0.3 * 0.3; // N·B₂, B₂ = 2πr² (hard-disk excluded area)
  log(`[6] slow adiabatic compression A: ${f(A0, 0)}→${f(A1, 0)}: T ${f(T0, 3)}→${f(T1, 3)}; (T·A)/(T0·A0) = ${f((T1 * A1) / (T0 * A0), 3)} (ideal gas 1); with excluded area T·(A−NB₂) ratio = ${f((T1 * (A1 - NB)) / (T0 * (A0 - NB)), 3)}`);
}

// ── 7. throughput at N = 3000 ─────────────────────────────────────────────
for (const model of ['hd', 'lj'] as const) {
  const e = new E.ThermoEngine(4096);
  e.W = 120;
  e.H = 66;
  e.rSmall = 0.35;
  if (model === 'lj') e.setModel('lj');
  e.clear();
  e.fill(3000, 0, 0, 120, 66, () => 0, 1);
  if (model === 'lj') {
    e.thermostat = 'berendsen';
    e.Ttarget = 1;
  }
  for (let k = 0; k < 30; k++) e.advance(1 / 60 * (model === 'hd' ? 1.6 : 1), 1e9);
  const frames = 120;
  const t0 = performance.now();
  for (let k = 0; k < frames; k++) e.advance(1 / 60 * (model === 'hd' ? 1.6 : 1), 1e9);
  const ms = (performance.now() - t0) / frames;
  log(`[7] ${model.toUpperCase()} N=3000: ${f(ms, 2)} ms of physics per frame at ${model === 'hd' ? '1.6' : '1.0'} τ/s (h=${f(e.lastH, 4)})`);
}
