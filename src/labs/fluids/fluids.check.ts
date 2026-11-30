/**
 * Headless physics checks for the fluids lab (Node 24: `node src/labs/fluids/fluids.check.ts`).
 * Runs the CPU reference port of the GPU discretisation:
 *   1. lid-driven cavity, Re = 100 → centre-line u(y) vs Ghia, Ghia & Shin (1982)
 *   2. projection quality: max |∇·u| before/after, Jacobi vs red–black SOR
 *   3. Kármán street behind a cylinder, Re = 150 → Strouhal number, C_D, C_L
 */
// @ts-ignore — Node type-stripping needs explicit .ts extensions
import { RefSolver } from './reference.ts';
// @ts-ignore
import { FreqEstimator, GHIA_U, GHIA_Y, strouhalWilliamson } from './analysis.ts';

const log = (...a: unknown[]) => console.log(...a);
const t0 = performance.now();

// ───────────────────────────── 1. cavity Re = 100
{
  const n = 66; // 64 fluid cells + walls
  const s = new RefSolver(n, n, { left: 0, right: 0, bottom: 0, top: 5 });
  s.lidU = 1;
  const L = 1 - 2 * s.dx;
  const nu = L / 100;
  const dt = s.dx; // CFL ≈ 1
  let t = 0;
  while (t < 25) {
    s.step(dt, nu, 1, 60, true);
    t += dt;
  }
  // u along the vertical centre line (x = 0.5), y measured from the cavity floor
  let err2 = 0, errMax = 0;
  const rows: string[] = [];
  const xc = n / 2; // grid units, cavity centre
  for (let k = 0; k < GHIA_Y.length; k++) {
    const yg = 1 + GHIA_Y[k] * (n - 2); // grid units
    const u = GHIA_Y[k] >= 1 ? 1 : GHIA_Y[k] <= 0 ? 0 : s.velX(xc, yg);
    const e = u - GHIA_U[100][k];
    err2 += e * e;
    errMax = Math.max(errMax, Math.abs(e));
    rows.push(`   y/L=${GHIA_Y[k].toFixed(4)}  u/U sim=${u.toFixed(4)}  Ghia=${GHIA_U[100][k].toFixed(4)}`);
  }
  log('1) Lid-driven cavity Re=100, 64×64 cells, t=25 L/U');
  log(rows.join('\n'));
  log(`   RMS error vs Ghia = ${Math.sqrt(err2 / GHIA_Y.length).toFixed(4)} U, max = ${errMax.toFixed(4)} U`);
  log(`   divergence: max|∇·u|·Δx/U  before projection ${(s.lastDivBefore * s.dx).toExponential(2)}  after ${(s.lastDivAfter * s.dx).toExponential(2)}`);
}

// ───────────────────────────── 2 + 3. Kármán street Re = 150
{
  const ny = 128;
  const nx = 2 * Math.round((ny * 1.9) / 2);
  const D = 0.1, xc = 0.5, yc = 0.5;
  const s = new RefSolver(nx, ny, { left: 2, right: 3, bottom: 1, top: 1 }, (x, y) => Math.hypot(x - xc, y - yc) < D / 2);
  const U = 1;
  s.inU = U;
  const nu = (U * D) / 150;
  // impulsive start + transverse kick to break symmetry
  for (let j = 0; j < ny; j++)
    for (let i = 0; i < nx; i++) {
      const k = j * nx + i;
      s.u[k] = U;
      const x = (i + 0.5) * s.dx, y = j * s.dx;
      s.v[k] = 0.25 * Math.exp(-((x - xc - 1.5 * D) ** 2 + (y - yc) ** 2) / (D * D));
    }
  s.bnd();
  const dt = s.dx / U;
  const fe = new FreqEstimator(16);
  const fl = new FreqEstimator(16);
  let t = 0;
  let cdSum = 0, cdN = 0, clMax = 0;
  const probe: [number, number] = [(xc + 3 * D) / s.dx, yc / s.dx];
  const divStats: number[] = [];
  while (t < 16) {
    s.step(dt, nu, 1, 40, false);
    t += dt;
    fe.push(t, s.velY(probe[0], probe[1]));
    const [fx, fy] = s.bodyForce(nu);
    const q = 0.5 * U * U * D;
    fl.push(t, fy / q);
    if (t > 9) {
      cdSum += fx / q;
      cdN++;
      clMax = Math.max(clMax, Math.abs(fy / q));
      divStats.push(s.lastDivAfter / Math.max(s.lastDivBefore, 1e-30));
    }
  }
  const est = fe.estimate();
  const estL = fl.estimate();
  const st = est ? (est.f * D) / U : NaN;
  log(`\n2/3) Kármán street, ${nx}×${ny} cells, D = ${D / s.dx} cells, Re = ${(U * D) / nu}, MacCormack, 40 Jacobi iterations`);
  log(`   probe v(t) at 3D downstream: f = ${est?.f.toFixed(3)} Hz over ${est?.periods} periods → St = ${st.toFixed(4)}`);
  log(`   lift C_L(t): f = ${estL?.f.toFixed(3)} Hz → St = ${estL ? ((estL.f * D) / U).toFixed(4) : '—'}`);
  log(`   Williamson (1988) St(150) = ${strouhalWilliamson(150).toFixed(4)}  (blockage D/H = ${D})`);
  log(`   mean C_D = ${(cdSum / cdN).toFixed(3)} (lit. ≈ 1.33),  |C_L|max = ${clMax.toFixed(3)} (lit. ≈ 0.5)`);
  log(`   max|∇·u|·Δx/U: before ${(s.lastDivBefore * s.dx).toExponential(2)}, after ${(s.lastDivAfter * s.dx).toExponential(2)}; mean after/before ratio ${(divStats.reduce((a, b) => a + b, 0) / divStats.length).toExponential(2)}`);

  // projection comparison on the same developed field
  const u0 = s.u.slice(), v0 = s.v.slice(), p0 = s.p.slice();
  for (const [name, rb] of [['Jacobi', false], ['RB-SOR', true]] as [string, boolean][]) {
    for (const it of [20, 40, 80]) {
      s.u.set(u0);
      s.v.set(v0);
      s.p.set(p0);
      s.advectVelocity(dt, 1);
      s.diffuse(dt, nu);
      s.project(dt, it, rb);
      log(`   ${name.padEnd(7)} ${String(it).padStart(2)} its (warm start): max|∇·u|Δx/U  ${(s.lastDivBefore * s.dx).toExponential(2)} → ${(s.lastDivAfter * s.dx).toExponential(2)}`);
    }
  }
}
log(`\nall checks done in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
