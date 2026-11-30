/**
 * Headless physics check for the Special Relativity lab.
 *   node src/labs/relativity/relativity.check.ts
 * (Node ≥ 22.6 strips the types; the engine is DOM-free.)
 */
type Engine = typeof import('./engine');
const E: Engine = await import(new URL('./engine.ts', import.meta.url).href);

let failures = 0;
const report = (name: string, value: string, ok: boolean) => {
  if (!ok) failures++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(58)} ${value}`);
};

// deterministic PRNG
let seed = 12345;
const rnd = () => {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 4294967296;
};

// 1. s² invariance under boosts (both implementations: rapidity form and γ form)
{
  let maxRel = 0;
  let maxAbsUnit = 0;
  const out: [number, number] = [0, 0];
  for (let k = 0; k < 200000; k++) {
    const t = (rnd() - 0.5) * 20, x = (rnd() - 0.5) * 20;
    const beta = (rnd() * 2 - 1) * 0.99;
    E.lorentz(t, x, beta, out);
    const s2 = E.interval2(t, x), s2p = E.interval2(out[0], out[1]);
    const g = E.gammaOf(beta);
    // rounding in t′², x′² scales with γ²(t² + x²); normalize by that magnitude
    maxRel = Math.max(maxRel, Math.abs(s2p - s2) / (g * g * (t * t + x * x)));
    if (Math.abs(t) < 1 && Math.abs(x) < 1) maxAbsUnit = Math.max(maxAbsUnit, Math.abs(s2p - s2));
    const phi = E.rapidityOf(beta);
    const ch = Math.cosh(phi), sh = Math.sinh(phi);
    const tp = E.boostT(t, x, ch, sh), xp = E.boostX(t, x, ch, sh);
    maxRel = Math.max(maxRel, Math.abs(E.interval2(tp, xp) - s2) / (g * g * (t * t + x * x)));
  }
  report('s² invariance, 2×10⁵ random events, |β| ≤ 0.99 (relative)', maxRel.toExponential(2), maxRel < 1e-12);
  report('s² invariance, events with |t|,|x| < 1 (absolute)', maxAbsUnit.toExponential(2), maxAbsUnit < 1e-12);
}

// 2. boosts compose by adding rapidities  ⇔  velocity addition
{
  let maxErr = 0;
  for (let k = 0; k < 20000; k++) {
    const u = (rnd() * 2 - 1) * 0.999, v = (rnd() * 2 - 1) * 0.999;
    const w1 = E.addVelocities(u, v);
    const w2 = Math.tanh(E.rapidityOf(u) + E.rapidityOf(v));
    // velocity of a worldline x = u t seen from a frame moving at −v
    const [tp, xp] = E.lorentz(1, u, -v);
    const w3 = xp / tp;
    maxErr = Math.max(maxErr, Math.abs(w1 - w2), Math.abs(w1 - w3));
    if (Math.abs(w1) >= 1) maxErr = Infinity;
  }
  report('u ⊕ v = tanh(φu + φv) = boosted worldline slope', maxErr.toExponential(2), maxErr < 1e-12);
  const w = E.addVelocities(0.6, 0.7);
  report('ship 0.6c fires projectile at 0.7c → lab speed', w.toFixed(6) + ' c (Galileo: 1.3 c)', Math.abs(w - 1.3 / 1.42) < 1e-15);
  report('c ⊕ v = c for any v', E.addVelocities(1, 0.73).toString(), E.addVelocities(1, 0.73) === 1);
  let s = 0;
  const chain = [];
  for (let i = 0; i < 5; i++) { s = E.addVelocities(s, 0.5); chain.push(s.toFixed(4)); }
  report('five 0.5c stages (rapidities add)', chain.join(' → '), Math.abs(s - Math.tanh(5 * Math.atanh(0.5))) < 1e-14);
}

// 3. light cones are invariant: null vectors stay null
{
  let maxErr = 0;
  for (let k = 0; k < 10000; k++) {
    const L = rnd() * 10, beta = (rnd() * 2 - 1) * 0.99, sgn = rnd() < 0.5 ? -1 : 1;
    const [tp, xp] = E.lorentz(L, sgn * L, beta);
    maxErr = Math.max(maxErr, Math.abs(Math.abs(xp) - tp) / Math.max(1e-300, tp));
    const dpred = Math.sqrt((1 + sgn * -beta) / (1 - sgn * -beta)); // null vectors are rescaled by the Doppler factor e^{∓φ}
    maxErr = Math.max(maxErr, Math.abs(tp / L - dpred));
  }
  report('null rays stay null (rescaled by e^{∓φ})', maxErr.toExponential(2), maxErr < 1e-12);
}

// 4. twin paradox: polyline proper time vs analytic
{
  const instant = E.twinTrip(0.8, 4, Infinity);
  const tauI = E.properTimes(instant.pts);
  report('twins β=0.8, D=4 ly, instant turn: Earth T, traveller τ', `T = ${instant.T.toFixed(6)} yr, τ = ${tauI[tauI.length - 1].toFixed(6)} yr (analytic 6.000000)`,
    Math.abs(instant.T - 10) < 1e-12 && Math.abs(tauI[tauI.length - 1] - 6) < 1e-12);
  for (const N of [40, 160, 640]) {
    const trip = E.twinTrip(0.9, 6, E.LY_PER_YR2_PER_G, N);
    const tau = E.properTimes(trip.pts);
    const num = tau[tau.length - 1];
    const tEnd = trip.pts[trip.pts.length - 2], xEnd = trip.pts[trip.pts.length - 1];
    const rel = Math.abs(num - trip.tau) / trip.tau;
    report(`twins β=0.9, D=6 ly, 1 g, ${N} pts/arc: τ polyline vs analytic`, `${num.toFixed(7)} vs ${trip.tau.toFixed(7)} yr (rel ${rel.toExponential(1)})`, rel < 2e-4 / (N / 40) ** 2 * 4);
    report(`   … reunion event (T, x) vs analytic T`, `(${tEnd.toFixed(9)}, ${xEnd.toExponential(1)}) vs ${trip.T.toFixed(9)}`, Math.abs(tEnd - trip.T) < 1e-9 && Math.abs(xEnd) < 1e-9);
  }
  // analytic hyperbolic motion: τ = asinh(a t)/a
  const a = 1.0323, tt = 3;
  const pts: number[] = [0, 0];
  E.appendHyperbolicArc(pts, 0, 0, 0, Math.asinh(a * tt), a, 4000);
  const tau = E.properTimes(pts);
  report('hyperbolic motion 1 g for 3 yr: τ vs asinh(at)/a', `${tau[tau.length - 1].toFixed(8)} vs ${(Math.asinh(a * tt) / a).toFixed(8)} yr`, Math.abs(tau[tau.length - 1] - Math.asinh(a * tt) / a) < 1e-6);
}

// 5. aberration & Doppler
{
  let maxErr = 0;
  let maxOmega = 0;
  for (let k = 0; k < 10000; k++) {
    const c = rnd() * 2 - 1, beta = rnd() * 0.999;
    const cp = E.aberrate(c, beta);
    maxErr = Math.max(maxErr, Math.abs(E.deaberrate(cp, beta) - c), Math.abs(E.dopplerRest(c, beta) - E.dopplerObs(cp, beta)) / E.dopplerRest(c, beta));
  }
  // solid-angle Jacobian dΩ′/dΩ = 1/D² integrates to 4π
  for (const beta of [0.5, 0.9, 0.99]) {
    let s = 0;
    const N = 200000;
    for (let i = 0; i < N; i++) {
      const c = -1 + (2 * (i + 0.5)) / N;
      const D = E.dopplerRest(c, beta);
      s += (2 / N) / (D * D);
    }
    maxOmega = Math.max(maxOmega, Math.abs(s - 2));
  }
  report('aberration ∘ inverse = id, D(θ) = D(θ′) consistency', maxErr.toExponential(2), maxErr < 1e-12);
  report('∫ dΩ′ = 4π (aberration conserves the sky)', maxOmega.toExponential(2), maxOmega < 1e-6);
  const b = 0.9;
  const fwd = E.dopplerObs(1, b), bwd = E.dopplerObs(-1, b);
  report('β = 0.9: D ahead / behind / rest-90° maps to θ′', `${fwd.toFixed(4)} / ${bwd.toFixed(4)} / ${(Math.acos(E.aberrate(0, b)) * 180 / Math.PI).toFixed(2)}°`, Math.abs(fwd - Math.sqrt(19)) < 1e-12);
}

// 6. blackbody colour sanity: Wien peak & Sun's chromaticity
{
  const xyz = E.blackbodyXYZ(5778);
  const sum = xyz[0] + xyz[1] + xyz[2];
  const x = xyz[0] / sum, y = xyz[1] / sum;
  report('blackbody 5778 K chromaticity (x, y) ≈ (0.326, 0.336)', `(${x.toFixed(3)}, ${y.toFixed(3)})`, Math.abs(x - 0.326) < 0.01 && Math.abs(y - 0.336) < 0.01);
  const lut = E.blackbodyLUT(1024);
  const i1 = E.lutIndex(3000, 1024), i2 = E.lutIndex(30000, 1024);
  report('3000 K is red-dominant, 30000 K is blue-dominant', `rgb(3000)=${[...lut.slice(i1 * 4, i1 * 4 + 3)].map((v) => v.toFixed(2))} rgb(30000)=${[...lut.slice(i2 * 4, i2 * 4 + 3)].map((v) => v.toFixed(2))}`,
    lut[i1 * 4] > lut[i1 * 4 + 2] && lut[i2 * 4 + 2] > lut[i2 * 4]);
}

// 7. muons
{
  const g = 1 / Math.sqrt(1 - 0.9952 ** 2);
  const h = 1.907; // Frisch & Smith 1963: Mt Washington (1907 m) → sea level (3 m)
  const pRel = E.muonSurvival(g, h, true), pNon = E.muonSurvival(g, h, false);
  report('Frisch–Smith: β=0.9952 over 1.907 km, survival (SR / Newton)', `${(pRel * 100).toFixed(1)} % / ${(pNon * 100).toFixed(1)} % (observed ≈ 72 %)`, Math.abs(pRel - 0.73) < 0.05);
  report('muon half-life at rest', `${E.MUON_HALF_LIFE_US.toFixed(4)} µs`, Math.abs(E.MUON_HALF_LIFE_US - 1.5228) < 1e-3);
}

console.log(failures ? `\n${failures} check(s) FAILED` : '\nall checks passed');
export {};
