/**
 * Headless physics check for the Oscillators & Chaos lab.
 *   node src/labs/chaos/chaos.check.ts
 * (Node ≥ 22.6 strips the TypeScript types; physics.ts has no runtime imports.)
 */
type Phys = typeof import('./physics');

const modPath = './physics.ts';
const M: Phys = await import(/* @vite-ignore */ modPath);
const { Integrator, dpDeriv, dpEnergy, PendulumBank, pendulumPeriod, FlowLyapunov, Lyapunov, DPEnsemble, DrivenEnsemble, bifurcationColumn, chainDeriv, chainModes, chainEnergy, OscBank, linearResponse, kapitzaDeriv, elasticStep, elasticEnergy } = M;

const line = (s: string) => console.log(s);
const pct = (x: number) => (x * 100).toExponential(2) + ' %';
let failures = 0;
const verdict = (ok: boolean, what: string) => {
  if (!ok) failures++;
  line(`  ${ok ? 'PASS' : 'FAIL'}  ${what}`);
};

// ── 1. double pendulum energy conservation, undamped, 60 s ─────────────────────
line('1) Double pendulum, m1=m2=1 kg, L1=L2=1 m, g=9.81, θ1=θ2=120° (chaotic), 60 s');
for (const [method, h] of [['gl4', 1e-3], ['rk4', 1e-3], ['rk4', 2.5e-4], ['euler', 1e-3]] as const) {
  const P = { m1: 1, m2: 1, L1: 1, L2: 1, g: 9.81, b: 0 };
  const y = new Float64Array([(2 * Math.PI) / 3, (2 * Math.PI) / 3, 0, 0]);
  const f = dpDeriv(P);
  const I = new Integrator(4);
  const E0v = dpEnergy(P, y[0], y[1], y[2], y[3]);
  const E0 = E0v.T + E0v.V;
  let maxRel = 0;
  const n = Math.round(60 / h);
  const t0 = performance.now();
  for (let i = 0; i < n; i++) {
    I.step(method, f, i * h, y, h);
    const e = dpEnergy(P, y[0], y[1], y[2], y[3]);
    const rel = Math.abs((e.T + e.V - E0) / E0);
    if (rel > maxRel) maxRel = rel;
  }
  const ms = performance.now() - t0;
  line(`   ${method.padEnd(5)} h=${h.toExponential(1)}  max |ΔE/E| = ${pct(maxRel)}   (${ms.toFixed(0)} ms)`);
  if (method === 'gl4') verdict(maxRel < 1e-6, 'GL4 energy drift < 1e-6 relative over 60 s');
}

// ── 2. small-angle period vs 2π√(L/g) and large-amplitude AGM formula ─────────
line('2) Simple pendulum period (RK4, h = 0.1 ms), L = 1 m, g = 9.81');
function measurePeriod(theta0: number, linear = false): number {
  const B = new PendulumBank(1);
  B.th[0] = theta0;
  B.k[0] = 9.81;
  B.linear = linear;
  const h = 1e-4;
  let t = 0, prev = B.th[0];
  const crossings: number[] = [];
  while (crossings.length < 11 && t < 200) {
    B.step(h);
    t += h;
    const cur = B.th[0];
    if (prev > 0 && cur <= 0) crossings.push(t - h + (h * prev) / (prev - cur));
    prev = cur;
  }
  return (crossings[10] - crossings[0]) / 10;
}
const T0 = 2 * Math.PI * Math.sqrt(1 / 9.81);
for (const deg of [0.5, 10, 45, 90, 170]) {
  const th0 = (deg * Math.PI) / 180;
  const Tm = measurePeriod(th0);
  const Te = pendulumPeriod(1, 9.81, th0);
  line(`   θ0 = ${String(deg).padStart(5)}°  measured ${Tm.toFixed(6)} s   2π√(L/g) = ${T0.toFixed(6)} s   exact AGM ${Te.toFixed(6)} s   rel.err vs AGM ${((Tm - Te) / Te).toExponential(2)}`);
  if (deg === 0.5) verdict(Math.abs(Tm - T0) / T0 < 2e-5, 'small-angle period matches 2π√(L/g) within 2e-5');
  if (deg === 90) verdict(Math.abs(Tm - Te) / Te < 1e-6, 'large-amplitude period matches 2π√(L/g)/AGM(1,cos θ0/2)');
}

// ── 3. Lorenz Lyapunov exponent ────────────────────────────────────────────────
line('3) Lorenz σ=10, ρ=28, β=8/3: largest Lyapunov exponent (variational eqs, RK4 h=0.005)');
{
  const P = { kind: 'lorenz' as const, sigma: 10, rho: 28, beta: 8 / 3, a: 0, b: 0, c: 0 };
  const L = new FlowLyapunov();
  L.reset(1, 1, 20);
  for (let i = 0; i < 4000; i++) L.step(P, 0.005, false); // transient onto attractor
  for (let i = 0; i < 200000; i++) L.step(P, 0.005);
  line(`   λ1 = ${L.lambda.toFixed(4)} (t = ${L.time.toFixed(0)})   literature 0.9056`);
  verdict(Math.abs(L.lambda - 0.906) < 0.03, 'Lorenz λ ≈ 0.906');
  const R = { kind: 'rossler' as const, sigma: 0, rho: 0, beta: 0, a: 0.2, b: 0.2, c: 5.7 };
  const L2 = new FlowLyapunov();
  L2.reset(1, 1, 0);
  for (let i = 0; i < 20000; i++) L2.step(R, 0.01, false);
  for (let i = 0; i < 400000; i++) L2.step(R, 0.01);
  line(`   Rössler a=b=0.2, c=5.7: λ1 = ${L2.lambda.toFixed(4)}   literature 0.0714`);
}

// ── 4. double pendulum Lyapunov & butterfly ensemble ───────────────────────────
line('4) Double pendulum Lyapunov exponent (Benettin, d0 = 1e-8, τ = 0.05 s) and butterfly ensemble');
{
  const P = { m1: 1, m2: 1, L1: 1, L2: 1, g: 9.81, b: 0 };
  const y = new Float64Array([(2 * Math.PI) / 3, (2 * Math.PI) / 3, 0, 0]);
  const ys = new Float64Array(4);
  const ly = new Lyapunov(1e-8, [true, true, false, false]);
  ly.seed(y, ys);
  const f = dpDeriv(P);
  const I = new Integrator(4);
  const h = 1e-3;
  for (let i = 1; i <= 200000; i++) {
    I.rk4(f, 0, y, h);
    I.rk4(f, 0, ys, h);
    if (i % 50 === 0) ly.renormalize(y, ys, 50 * h);
  }
  line(`   λ1 = ${ly.lambda.toFixed(3)} s⁻¹ after ${ly.time.toFixed(0)} s`);
  const N = 500;
  const E = new DPEnsemble(N);
  for (let i = 0; i < N; i++) { E.t1[i] = (2 * Math.PI) / 3 + i * 1e-9; E.t2[i] = (2 * Math.PI) / 3; }
  let tSat = NaN;
  const t0 = performance.now();
  for (let k = 1; k <= 30000; k++) {
    E.step(P, 1e-3);
    if (k % 100 === 0) {
      const d = Math.abs(M.wrapPi(E.t2[N - 1] - E.t2[0]));
      if (Number.isNaN(tSat) && d > 0.5) tSat = k * 1e-3;
    }
  }
  line(`   500 pendulums spread 5e-7 rad: tip angles diverge by >0.5 rad at t = ${tSat.toFixed(2)} s  (30 s of sim in ${(performance.now() - t0).toFixed(0)} ms)`);
  line(`   expected ≈ ln(0.5/5e-7)/λ = ${(Math.log(0.5 / 5e-7) / ly.lambda).toFixed(1)} s`);
}

// ── 5. driven pendulum: Poincaré & bifurcation ─────────────────────────────────
line('5) Driven pendulum γ=0.5, ω0=1, ωd=2/3: number of distinct strobe values (period) vs A');
{
  const out = new Float32Array(64);
  const st = new Float64Array([0.1, 0]);
  for (const A of [0.9, 1.07, 1.15, 1.35, 1.45, 1.47, 1.5]) {
    const P = { gamma: 0.5, w0: 1, A, wd: 2 / 3 };
    st[0] = 0.1; st[1] = 0;
    bifurcationColumn(P, st, 200, 300, 64, out, 0);
    const vals = Array.from(out).sort((a, b) => a - b);
    let distinct = 1;
    for (let i = 1; i < vals.length; i++) if (vals[i] - vals[i - 1] > 1e-3) distinct++;
    line(`   A = ${A.toFixed(2)}: ${distinct >= 32 ? 'chaotic' : 'period-' + distinct}   ω ∈ [${vals[0].toFixed(3)}, ${vals[vals.length - 1].toFixed(3)}]`);
  }
  const P = { gamma: 0.5, w0: 1, A: 1.5, wd: 2 / 3 };
  const E = new DrivenEnsemble(400, 200);
  for (let i = 0; i < 400; i++) { E.th[i] = -1 + i / 200; E.om[i] = 0; }
  const t0 = performance.now();
  for (let p = 0; p < 30 * 200; p++) E.step(P, 0);
  line(`   400-member ensemble, 30 drive periods: ${(performance.now() - t0).toFixed(0)} ms`);
}

// ── 6. coupled pendulums: beat period ─────────────────────────────────────────
line('6) Two coupled pendulums (m=1 kg, L=1 m, k=1 N/m): energy transfer time vs linear theory');
{
  const P = { N: 2, m: 1, L: 1, k: 1, a: 0.5, g: 9.81, b: 0 };
  const Q = new Float64Array(2);
  const f = chainDeriv(P, Q);
  const y = new Float64Array([0.05, 0, 0, 0]);
  const I = new Integrator(4);
  const per = new Float64Array(2);
  const E0 = chainEnergy(P, y);
  let tTransfer = NaN, maxDrift = 0;
  const h = 1e-3;
  for (let i = 1; i < 40000; i++) {
    I.gl4(f, 0, y, h);
    const E = chainEnergy(P, y, per);
    maxDrift = Math.max(maxDrift, Math.abs(E - E0) / E0);
    if (Number.isNaN(tTransfer) && per[1] > 0.99 * E0) tTransfer = i * h;
  }
  const { omega } = chainModes(2, 9.81, 1, 1, 1);
  const theory = Math.PI / (omega[1] - omega[0]);
  line(`   energy fully in pendulum 2 at t = ${tTransfer.toFixed(3)} s; theory π/(ω2−ω1) = ${theory.toFixed(3)} s   (ω1=${omega[0].toFixed(4)}, ω2=${omega[1].toFixed(4)} rad/s)`);
  line(`   max |ΔE/E| over 40 s (GL4, h=1 ms): ${pct(maxDrift)}`);
  verdict(Math.abs(tTransfer - theory) / theory < 0.03, 'beat transfer time within 3 % of linear normal-mode theory');
}

// ── 7. resonance: lock-in amplitude vs theory ─────────────────────────────────
line('7) Driven oscillator m=1, k=4π², c=0.6283 (Q=10): lock-in amplitude & phase after 60 s vs theory');
{
  const P = { m: 1, k: 4 * Math.PI * Math.PI, c: (2 * Math.PI) / 10, F0: 1, k3: 0 };
  const B = new OscBank(5);
  const ws = [0.5, 0.9, 1, 1.1, 2].map((r) => r * 2 * Math.PI);
  ws.forEach((w, i) => (B.w[i] = w));
  for (let i = 0; i < 60000; i++) B.step(P, 1e-3);
  let worst = 0;
  ws.forEach((w, i) => {
    const th = linearResponse(P, w);
    const e = Math.abs(B.amp[i] - th.A) / th.A;
    worst = Math.max(worst, e);
    line(`   ω/ω0 = ${(w / (2 * Math.PI)).toFixed(2)}: A = ${B.amp[i].toFixed(5)} m (theory ${th.A.toFixed(5)}), δ = ${B.lag[i].toFixed(4)} rad (theory ${th.delta.toFixed(4)})`);
  });
  verdict(worst < 0.01, 'measured resonance curve within 1 % of theory');
}

// ── 8. Kapitza stability ──────────────────────────────────────────────────────
line('8) Kapitza pendulum L=0.2 m, a=1.5 cm, starts 10° from inverted, 20 s');
for (const f of [20, 45]) {
  const W = 2 * Math.PI * f;
  const P = { L: 0.2, g: 9.81, a: 0.015, W, b: 0.05 };
  const y = new Float64Array([Math.PI - 0.1745, 0]);
  const I = new Integrator(2);
  const der = kapitzaDeriv(P);
  let maxDev = 0;
  const h = 2e-5;
  for (let i = 0; i < 20 / h; i++) {
    I.rk4(der, i * h, y, h);
    maxDev = Math.max(maxDev, Math.abs(M.wrapPi(y[0] - Math.PI)));
  }
  const ratio = (P.a * P.a * W * W) / (2 * P.g * P.L);
  line(`   f = ${f} Hz: a²Ω²/2gL = ${ratio.toFixed(2)} → max deviation from upright ${((maxDev * 180) / Math.PI).toFixed(1)}° (${maxDev < 0.5 ? 'stays inverted' : 'falls'})`);
  verdict((ratio > 1) === (maxDev < 0.5), `stability matches criterion at ${f} Hz`);
}

// ── 9. elastic pendulum energy (Yoshida 4) ────────────────────────────────────
line('9) Elastic pendulum (k/m = 4g/L resonance), Yoshida-4 h = 0.5 ms, 60 s');
{
  const P = { m: 1, k: 0, L0: 1, g: 9.81, c: 0 };
  // choose k so that ω_spring = 2 ω_swing: k/m = 4 g / (L0 + mg/k) → k = 3mg/L0
  P.k = (3 * P.m * P.g) / P.L0;
  const req = P.L0 + (P.m * P.g) / P.k;
  const s = new Float64Array([req * Math.sin(0.3), -req * Math.cos(0.3) - 0.02, 0, 0]);
  const e0 = elasticEnergy(P, s);
  const E0 = e0.T + e0.V;
  let maxRel = 0, maxBounce = 0;
  for (let i = 0; i < 120000; i++) {
    elasticStep(P, s, 5e-4);
    const e = elasticEnergy(P, s);
    maxRel = Math.max(maxRel, Math.abs((e.T + e.V - E0) / E0));
    maxBounce = Math.max(maxBounce, e.Ebounce);
  }
  line(`   max |ΔE/E| = ${pct(maxRel)};  bounce energy reaches ${maxBounce.toFixed(3)} J of initial swing ${e0.Eswing.toFixed(3)} J (internal resonance)`);
  verdict(maxRel < 1e-6, 'symplectic energy error bounded < 1e-6');
}

line(failures ? `\n${failures} check(s) FAILED` : '\nAll checks passed.');
export {};
