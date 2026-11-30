/**
 * Headless physics check for the electromagnetism engine.
 * Run: node src/labs/electromagnetism/em.check.ts
 */
type EngineModule = typeof import('./engine');
const enginePath = './engine' + '.ts';
const E = (await import(enginePath)) as EngineModule;
const { World, SPECIES, FOUR_PI_K } = E;

const pct = (a: number, b: number) => (((a - b) / b) * 100).toFixed(4) + ' %';
let failures = 0;
const check = (name: string, ok: boolean, detail: string) => {
  if (!ok) failures++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`);
};

// ───────────────────────────── 1. Boris gyration: radius, period, energy over 100 gyrations
function gyration(spId: string, B: number, v: number) {
  const w = new World();
  w.extBz = B;
  const sp = SPECIES[spId];
  const p = w.addParticle(spId, 0, 0, v, 0)!;
  const omega = Math.abs(sp.q * B) / sp.m;
  const rTh = (sp.m * v) / (Math.abs(sp.q) * B);
  const Tth = (2 * Math.PI * sp.m) / (Math.abs(sp.q) * B);
  const h = w.gyroStep / omega; // the step the adaptive integrator picks in a pure B field
  const N = 100;
  const steps = Math.ceil((N * Tth) / h) + 4;
  // guiding centre: for v along +x, centre at (0, −r·sign(qB))
  const cx = 0, cy = -Math.sign(sp.q * B) * rTh;
  let rMin = 1e9, rMax = 0, rSum = 0;
  let keMaxDev = 0;
  const ke0 = 0.5 * sp.m * v * v;
  const crossings: number[] = [];
  let t = 0;
  let prevVy = p.vy;
  for (let i = 0; i < steps; i++) {
    w.advanceParticle(p, h, t, 1e9);
    t += h;
    const r = Math.hypot(p.x - cx, p.y - cy);
    rMin = Math.min(rMin, r);
    rMax = Math.max(rMax, r);
    rSum += r;
    const ke = 0.5 * sp.m * (p.vx * p.vx + p.vy * p.vy + p.vz * p.vz);
    keMaxDev = Math.max(keMaxDev, Math.abs(ke / ke0 - 1));
    if (prevVy < 0 && p.vy >= 0) {
      const f = -prevVy / (p.vy - prevVy);
      crossings.push(t - h + f * h);
    }
    prevVy = p.vy;
  }
  const nG = crossings.length - 1;
  const Tm = (crossings[crossings.length - 1] - crossings[0]) / nG;
  const phi = 2 * Math.atan((omega * h) / 2);
  const Tboris = (2 * Math.PI * h) / phi;
  const rMean = rSum / steps;
  console.log(`\n[${sp.name}] q/m = ${(sp.q / sp.m).toFixed(3)}, B = ${B}, v = ${v}, ωh = ${(omega * h).toFixed(3)} (${(Tth / h).toFixed(1)} steps/gyration), ${nG} gyrations`);
  console.log(`  radius  theory mv/qB = ${rTh.toPrecision(8)}  measured mean = ${rMean.toPrecision(8)} (${pct(rMean, rTh)}), min/max = ${rMin.toPrecision(8)} / ${rMax.toPrecision(8)}`);
  console.log(`  period  theory 2πm/qB = ${Tth.toPrecision(8)}  measured = ${Tm.toPrecision(8)} (${pct(Tm, Tth)}); Boris prediction 2πh/[2·atan(ωh/2)] = ${Tboris.toPrecision(8)} (${pct(Tboris, Tth)})`);
  console.log(`  energy  max |KE/KE0 − 1| over the run = ${keMaxDev.toExponential(2)}`);
  check(`${sp.name} radius`, Math.abs(rMean / rTh - 1) < 1e-3 && (rMax - rMin) / rTh < 2e-3, '');
  check(`${sp.name} period`, Math.abs(Tm / Tth - 1) < 1e-3 && nG >= 99, '');
  check(`${sp.name} energy`, keMaxDev < 1e-10, '');
}
console.log('═══ 1. Boris gyration over 100 gyrations (uniform Bz)');
gyration('proton', 2, 3);
gyration('alpha', 1.5, 4);
gyration('electron', 0.5, 40);

// ───────────────────────────── 2. E×B drift
{
  console.log('\n═══ 2. E×B drift (E = 4 ŷ, B = 2 ẑ ⇒ v_d = E/B = 2 x̂)');
  for (const spId of ['proton', 'alpha', 'electron']) {
    const w = new World();
    w.extEy = 4;
    w.extBz = 2;
    w.bound = 1e9;
    const sp = SPECIES[spId];
    const p = w.addParticle(spId, 0, 0, 0, 0)!;
    const T = (2 * Math.PI * sp.m) / (Math.abs(sp.q) * 2);
    const tEnd = 20 * T;
    let t = 0;
    const H = T / 50;
    while (t < tEnd - 1e-12) {
      w.advanceParticle(p, H, t, 1e9);
      t += H;
    }
    const vd = p.x / t;
    console.log(`  ${sp.name.padEnd(9)} after 20 gyrations: ⟨v_x⟩ = ${vd.toPrecision(7)}  (${pct(vd, 2)}), y-excursion ${p.y.toExponential(2)}`);
    check(`E×B ${sp.name}`, Math.abs(vd / 2 - 1) < 2e-3, '');
  }
}

// ───────────────────────────── 3. Rutherford scattering
{
  console.log('\n═══ 3. Rutherford: α (KE 120 eV) on Z = 79, θ = 2·atan(d/2b), d = kqQ/E∞');
  const bs = [0.25, 0.5, 1, 2, 4];
  let worst = 0;
  for (const b of bs) {
    const w = new World();
    w.testSoft = 0.005;
    w.bound = 1e9;
    const Au = w.addCharge(0, 0, 79);
    w.scatter = { target: Au, R: 200, records: [] };
    const v = Math.sqrt((2 * 120) / SPECIES.alpha.m);
    w.addParticle('alpha', -400, b, v, 0, { track: true });
    let n = 0;
    while (w.scatter.records.length === 0 && n++ < 200000) w.step(1 / 120, 1e9);
    const r = w.scatter.records[0];
    const err = (r.theta - r.thetaTh) * (180 / Math.PI);
    worst = Math.max(worst, Math.abs(err));
    console.log(`  b = ${b.toFixed(2)}  θ_sim = ${((r.theta * 180) / Math.PI).toFixed(4)}°  θ_theory = ${((r.thetaTh * 180) / Math.PI).toFixed(4)}°  Δ = ${err.toExponential(2)}°`);
  }
  check('Rutherford (far field)', worst < 0.05, `worst |Δθ| = ${worst.toFixed(4)}°`);
  // the in-app geometry: source 15 u from the nucleus, measured at r = 12
  const w = new World({ seed: 7 });
  w.testSoft = 0.005;
  const Au = w.addCharge(3, 0, 79);
  w.scatter = { target: Au, R: 12, records: [] };
  w.bound = 40;
  w.addEmitter({ x: -12.2, y: 0, dir: 0, species: ['alpha'], weights: [1], U: 60, spread: 4.5, rate: 5, track: true });
  for (let i = 0; i < 120 * 120; i++) w.step(1 / 120, 1e9);
  const recs = w.scatter.records;
  let rms = 0;
  for (const r of recs) rms += ((r.theta - r.thetaTh) * 180 / Math.PI) ** 2;
  rms = Math.sqrt(rms / recs.length);
  console.log(`  in-app geometry: ${recs.length} alphas, RMS(θ_sim − θ_theory) = ${rms.toFixed(3)}°`);
  check('Rutherford (in-app geometry)', rms < 1.0, '');
}

// ───────────────────────────── 4. Cyclotron
{
  console.log('\n═══ 4. Cyclotron: B = 2, gap 0.7 u, E0 = 14 V/u (V0 = 9.8 V), f_RF = qB/2πm');
  const w = new World();
  const B = 2, R = 9.5, g = 0.7, E0 = 14, omega = 2;
  w.addRegion({ shape: 'circle', x0: 0, y0: 0, x1: R, y1: 0, ex: 0, ey: 0, bz: B, omega: 0, phase: 0, style: 'dees' });
  w.addRegion({ shape: 'rect', x0: -g / 2, y0: -R, x1: g / 2, y1: R, ex: E0, ey: 0, bz: 0, omega, phase: 0, style: 'gap' });
  const p = w.addParticle('proton', 0, 0, 0, 0)!;
  const kes: number[] = [];
  const times: number[] = [];
  let lastSide = 0;
  let t = 0;
  while (t < 60 && p.alive && Math.hypot(p.x, p.y) < R) {
    w.step(1 / 240, 1e9);
    t = w.t;
    const side = p.x > g / 2 ? 1 : p.x < -g / 2 ? -1 : 0;
    if (side !== 0 && side !== lastSide) {
      kes.push(0.5 * p.m * (p.vx * p.vx + p.vy * p.vy));
      times.push(t);
      lastSide = side;
    }
  }
  const nC = kes.length;
  const gain = (kes[nC - 1] - kes[1]) / (nC - 2);
  const halfT = (times[nC - 1] - times[1]) / (nC - 2);
  const fOrbit = 1 / (2 * halfT);
  const fc = (SPECIES.proton.q * B) / (2 * Math.PI * SPECIES.proton.m);
  console.log(`  ${nC} gap crossings, final KE = ${kes[nC - 1].toFixed(2)} eV at r = ${Math.hypot(p.x, p.y).toFixed(2)} u`);
  console.log(`  mean energy gain per crossing = ${gain.toFixed(3)} eV  (ideal qV0 = 9.8 eV; transit-time factor ${(gain / 9.8).toFixed(3)})`);
  console.log(`  orbit frequency = ${fOrbit.toPrecision(6)} Hz   qB/2πm = ${fc.toPrecision(6)} Hz  (${pct(fOrbit, fc)})`);
  check('cyclotron resonance', Math.abs(fOrbit / fc - 1) < 0.02 && gain > 0.85 * 9.8, '');
}

// ───────────────────────────── 5. Plate fields: −∇V = E and capacitor interior field
{
  console.log('\n═══ 5. Charged plates (z-infinite strips)');
  const w = new World();
  w.addStrip(-6, 1.5, 6, 1.5, 0.8);
  w.addStrip(-6, -1.5, 6, -1.5, -0.8);
  w.addCharge(4, 4, 2);
  const f = new Float64Array(8);
  let worst = 0;
  for (let i = 0; i < 200; i++) {
    const x = (Math.sin(i * 12.9898) * 43758.5453) % 9, y = (Math.sin(i * 78.233) * 12345.678) % 6;
    w.fieldAt(x, y, 0, 0, f, 0.02);
    const hh = 1e-5;
    const gx = -(w.potential(x + hh, y) - w.potential(x - hh, y)) / (2 * hh);
    const gy = -(w.potential(x, y + hh) - w.potential(x, y - hh)) / (2 * hh);
    const rel = Math.hypot(gx - f[0], gy - f[1]) / Math.max(1e-6, Math.hypot(f[0], f[1]));
    if (Math.hypot(x - 4, y - 4) > 0.5 && Math.abs(Math.abs(y) - 1.5) > 0.05) worst = Math.max(worst, rel);
  }
  check('−∇V = E (plates + charge)', worst < 1e-5, `worst relative mismatch ${worst.toExponential(2)}`);
  const w2 = new World();
  w2.addStrip(-6, 1.5, 6, 1.5, 0.8);
  w2.addStrip(-6, -1.5, 6, -1.5, -0.8);
  w2.fieldAt(0, 0, 0, 0, f, 0);
  const finite = 2 * 2 * 0.8 * 2 * Math.atan(6 / 1.5);
  console.log(`  E at centre = ${(-f[1]).toFixed(5)} V/u; analytic finite plates 8kσ·atan(L/d) = ${finite.toFixed(5)}; ideal σ/ε0 = ${(FOUR_PI_K * 0.8).toFixed(5)}`);
  check('capacitor centre field', Math.abs(-f[1] / finite - 1) < 1e-6, '');
  const w3 = new World();
  w3.addStrip(-500, 1.5, 500, 1.5, 0.8);
  w3.addStrip(-500, -1.5, 500, -1.5, -0.8);
  w3.fieldAt(0, 0.7, 0, 0, f, 0);
  console.log(`  very long plates (L = 1000): E = ${(-f[1]).toFixed(5)} vs σ/ε0 = ${(FOUR_PI_K * 0.8).toFixed(5)}`);
  check('infinite-plate limit', Math.abs(-f[1] / (FOUR_PI_K * 0.8) - 1) < 3e-3, '');
}

// ───────────────────────────── 6. Gauss's law
{
  console.log("\n═══ 6. Gauss's law: flux through the loop extruded along z");
  const w = new World();
  w.addCharge(-1.8, 1.0, 4);
  w.addCharge(1.7, -1.2, -2);
  w.addCharge(7.6, 2.6, 3);
  w.addStrip(-2, -2.5, 2, -2.5, 0.3);
  const pts: number[] = [];
  const N = 400;
  for (let i = 0; i < N; i++) {
    const a = (i / N) * Math.PI * 2;
    const wob = 1 + 0.12 * Math.sin(3 * a + 0.7);
    pts.push(4.7 * wob * Math.cos(a), 3.7 * wob * Math.sin(a));
  }
  const { flux, qEnc } = w.gaussFlux(pts, N);
  console.log(`  Φ = ${flux.toFixed(5)}   Q_enc/ε0 = 4πk·${qEnc.toFixed(4)} = ${(FOUR_PI_K * qEnc).toFixed(5)}   (${pct(flux, FOUR_PI_K * qEnc)})`);
  check('Gauss', Math.abs(flux / (FOUR_PI_K * qEnc) - 1) < 2e-3, '');
}

// ───────────────────────────── 7. Free charges: two-body Coulomb orbit energy conservation
{
  console.log('\n═══ 7. Free charges (leapfrog N-body): bound ± pair, 20 orbits');
  const w = new World();
  w.soft = 0.05;
  const a = 2, q = 3;
  // circular orbit of reduced mass: v² = k q² /(2·m·a) for each body at distance a/2 … use μ = m/2
  const v = Math.sqrt((q * q) / (2 * a)) ;
  w.addCharge(-a / 2, 0, q, { fixed: false, m: 1, vy: -v / 1 });
  w.addCharge(a / 2, 0, -q, { fixed: false, m: 1, vy: v / 1 });
  const e0 = w.freeEnergy();
  const E0 = e0.ke + e0.u;
  let maxDev = 0;
  const Torb = (Math.PI * a) / v;
  const steps = Math.ceil((20 * Torb) * 120);
  for (let i = 0; i < steps; i++) {
    w.step(1 / 120, 1e9);
    const e = w.freeEnergy();
    maxDev = Math.max(maxDev, Math.abs((e.ke + e.u) / E0 - 1));
  }
  console.log(`  E0 = ${E0.toFixed(5)} eV; max |ΔE/E0| over ${(w.t / Torb).toFixed(1)} orbits = ${maxDev.toExponential(2)}`);
  check('free-charge energy', maxDev < 1e-3, '');
}

// ───────────────────────────── 8. Parallel wires
{
  console.log('\n═══ 8. Parallel wires: F/L = μ0 I1 I2 / 2πd');
  const w = new World();
  const a = w.addWire(-3, 0, 10);
  const b = w.addWire(3, 0, -7);
  w.computeForces();
  const th = (10 * 7) / 6;
  console.log(`  F/L on wire 1 = ${a.fx.toFixed(5)} x̂ (repulsive, opposite currents); theory ${(-th).toFixed(5)}; wire 2: ${b.fx.toFixed(5)}`);
  check('wire force', Math.abs(a.fx + th) < 1e-3 && Math.abs(b.fx - th) < 1e-3, '');
}

console.log(`\n${failures === 0 ? 'ALL CHECKS PASSED' : failures + ' CHECK(S) FAILED'}`);
export {};
