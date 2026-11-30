/**
 * Headless physics check for the Gravitation lab.   Run:  node src/labs/gravity/gravity.check.ts
 * (Node ≥ 23 strips the types; a tiny resolve hook lets the extension-less imports load.)
 */
// @ts-ignore — node built-in, no @types/node in this project
import { register } from 'node:module';

register(
  'data:text/javascript,' +
    encodeURIComponent(
      `export async function resolve(s, c, n) { try { return await n(s, c); } catch (e) { if ((s.startsWith('./') || s.startsWith('../')) && !/\\.[cm]?[jt]s$/.test(s)) return n(s + '.ts', c); throw e; } }`,
    ),
);

const E = (await import('./engine' + '.ts')) as typeof import('./engine');
const S = (await import('./scenarios' + '.ts')) as typeof import('./scenarios');
const { Sim, G_AU, MEARTH, KIND, elementsFromState, newEls } = E;

const out: string[] = [];
const log = (s: string) => {
  out.push(s);
  console.log(s);
};
const sci = (v: number, d = 2) => (Number.isFinite(v) ? v.toExponential(d) : String(v));

function advance(sim: InstanceType<typeof Sim>, T: number, hcap = 0.05, onStep?: () => void) {
  while (sim.t < T - 1e-12) {
    const h = sim.suggestStep(Math.min(hcap, T - sim.t));
    sim.step(h);
    onStep?.();
  }
}

// ── 1. Earth around the Sun for 100 years, each integrator
log('== 1. Sun + Earth, 100 yr, eta = 0.02 ==');
for (const integ of ['yoshida', 'leapfrog', 'rk4', 'euler'] as const) {
  const sim = new Sim();
  sim.integrator = integ;
  sim.eta = 0.02;
  sim.collision = 'none';
  const a = 1.00000261, e = 0.01671123, m = 3.0404327e-6;
  const mu = G_AU * (1 + m);
  const rp = a * (1 - e), vp = Math.sqrt((mu * (1 + e)) / (a * (1 - e)));
  sim.add({ x: 0, y: 0, vx: 0, vy: 0, m: 1, r: 0, kind: KIND.star });
  sim.add({ x: rp, y: 0, vx: 0, vy: vp, m, r: 0, kind: KIND.planet });
  sim.toBarycentric();
  const E0 = sim.diagnostics().E;
  const L0 = sim.diagnostics().L;
  let maxDE = 0;
  const crossings: number[] = [];
  let prevY = sim.y[1] - sim.y[0], prevT = 0;
  let steps = 0;
  const t0 = performance.now();
  advance(sim, 100, 0.05, () => {
    steps++;
    const ry = sim.y[1] - sim.y[0];
    const rx = sim.x[1] - sim.x[0];
    if (prevY < 0 && ry >= 0 && rx > 0) crossings.push(prevT + (sim.t - prevT) * (-prevY / (ry - prevY)));
    prevY = ry;
    prevT = sim.t;
    if (steps % 16 === 0) {
      const d = Math.abs((sim.diagnostics().E - E0) / E0);
      if (d > maxDE) maxDE = d;
    }
  });
  const dt = performance.now() - t0;
  const D = sim.diagnostics();
  const dE = (D.E - E0) / Math.abs(E0);
  const dL = (D.L - L0) / Math.abs(L0);
  const Tkep = Math.sqrt((a * a * a) / (1 + m)); // T² = a³/(M+m) in AU, yr, M☉
  // sidereal period from consecutive +x-axis crossings (orbit is barely precessing in the 2-body problem)
  const n = crossings.length;
  const Tnum = n > 1 ? (crossings[n - 1] - crossings[0]) / (n - 1) : NaN;
  log(`${integ.padEnd(9)} steps=${steps} h=${sci(sim.lastH)} yr  final dE/E=${sci(dE)}  max|dE/E|=${sci(maxDE)}  dL/L=${sci(dL)}  T=${Tnum.toFixed(9)} yr (Kepler ${Tkep.toFixed(9)}, rel.err ${sci((Tnum - Tkep) / Tkep)})  ${dt.toFixed(0)} ms`);
}

// ── 2. Figure-8 choreography stability
log('\n== 2. Figure-8, 12 periods, Yoshida eta = 0.02 ==');
{
  const sim = new Sim();
  sim.collision = 'none';
  S.buildScenario('figure8', sim, { galaxyStars: 1000, galaxySG: false });
  const T8 = 6.32591398 / (2 * Math.PI);
  const x0 = Array.from(sim.x.subarray(0, 3)), y0 = Array.from(sim.y.subarray(0, 3));
  const E0 = sim.diagnostics().E;
  let maxDE = 0;
  let k = 0;
  advance(sim, 12 * T8, 0.02, () => {
    if (++k % 8 === 0) maxDE = Math.max(maxDE, Math.abs((sim.diagnostics().E - E0) / E0));
  });
  // compare against the initial configuration after 12 periods (each body returns to its own start)
  let dev = 0;
  for (let i = 0; i < 3; i++) dev = Math.max(dev, Math.hypot(sim.x[i] - x0[i], sim.y[i] - y0[i]));
  log(`after 12 T (T = ${T8.toFixed(6)} yr): max position deviation = ${sci(dev)} AU, max|dE/E| = ${sci(maxDE)}, steps h = ${sci(sim.lastH)}`);
  // and with RK4 / Euler for contrast
  for (const integ of ['rk4', 'euler'] as const) {
    const s2 = new Sim();
    s2.collision = 'none';
    s2.integrator = integ;
    S.buildScenario('figure8', s2, { galaxyStars: 1000, galaxySG: false });
    const E0b = s2.diagnostics().E;
    advance(s2, 12 * T8, 0.02);
    let dv = 0;
    for (let i = 0; i < 3; i++) dv = Math.max(dv, Math.hypot(s2.x[i] - x0[i], s2.y[i] - y0[i]));
    log(`  ${integ}: deviation ${sci(dv)} AU, dE/E ${sci((s2.diagnostics().E - E0b) / E0b)}`);
  }
}

// ── 3. Pythagorean problem
log('\n== 3. Pythagorean 3-4-5 (preset eta = 0.004, to t = 100 N-body units = 15.9 yr) ==');
{
  const sim = new Sim();
  sim.collision = 'none';
  sim.eta = 0.004;
  S.buildScenario('pythag', sim, { galaxyStars: 1000, galaxySG: false });
  const E0 = sim.diagnostics().E;
  let minH = Infinity, steps = 0;
  const t0 = performance.now();
  advance(sim, 100 / (2 * Math.PI), 0.01, () => {
    steps++;
    if (sim.lastH < minH && sim.lastH > 1e-11) minH = sim.lastH;
  });
  const D = sim.diagnostics();
  const desc = [0, 1, 2].map((i) => `m=${sim.m[i]} r=(${sim.x[i].toFixed(2)}, ${sim.y[i].toFixed(2)}) |v|=${Math.hypot(sim.vx[i], sim.vy[i]).toFixed(2)}`).join('; ');
  log(`steps=${steps}, min h=${sci(minH)} yr, dE/E=${sci((D.E - E0) / E0)}, ${(performance.now() - t0).toFixed(0)} ms`);
  log(`final: ${desc}`);
  // which pair is bound?
  for (const [i, j] of [[0, 1], [0, 2], [1, 2]]) {
    const el = elementsFromState(sim.x[i] - sim.x[j], sim.y[i] - sim.y[j], sim.vx[i] - sim.vx[j], sim.vy[i] - sim.vy[j], G_AU * (sim.m[i] + sim.m[j]), newEls());
    log(`  pair (m=${sim.m[i]}, m=${sim.m[j]}): ${el.bound ? `BOUND a=${el.a.toFixed(4)} e=${el.e.toFixed(3)}` : 'unbound'}`);
  }
}

// ── 4. GR precession
log('\n== 4. 1PN perihelion precession (factor 1e5) ==');
{
  const sim = new Sim();
  sim.collision = 'none';
  S.buildScenario('gr', sim, { galaxyStars: 1000, galaxySG: false });
  sim.gr = true;
  sim.grFactor = 1e5;
  const E0 = sim.diagnostics().E;
  const angles: number[] = [];
  let prv = NaN, px0 = 0, py0 = 0;
  const pi = 1; // Mercury index (sources: Sun 0, Mercury 1)
  advance(sim, 12, 0.01, () => {
    const rx = sim.x[pi] - sim.x[0], ry = sim.y[pi] - sim.y[0];
    const rv = rx * (sim.vx[pi] - sim.vx[0]) + ry * (sim.vy[pi] - sim.vy[0]);
    if (prv < 0 && rv >= 0) {
      const s = prv / (prv - rv);
      const ax = px0 + s * (rx - px0), ay = py0 + s * (ry - py0);
      angles.push(Math.atan2(ay, ax));
    }
    prv = rv;
    px0 = rx;
    py0 = ry;
  });
  const un: number[] = [];
  for (const a of angles) {
    let v = a;
    if (un.length) while (v - un[un.length - 1] < -Math.PI) v += 2 * Math.PI;
    un.push(v);
  }
  const per = (un[un.length - 1] - un[0]) / (un.length - 1);
  const a = 0.387098, e = 0.20563;
  const pred = (1e5 * 6 * Math.PI * G_AU * (1 + 1.6601e-7)) / (E.C_AU * E.C_AU * a * (1 - e * e));
  log(`orbits=${un.length - 1}, measured ${((per * 180) / Math.PI).toFixed(4)} deg/orbit, 1PN theory ${((pred * 180) / Math.PI).toFixed(4)} deg/orbit, ratio ${(per / pred).toFixed(4)}; dE/E (incl. 1PN energy) = ${sci((sim.diagnostics().E - E0) / E0)}`);
}

// ── 5. Barnes–Hut accuracy vs direct
log('\n== 5. Barnes–Hut accuracy (N = 2000 Plummer-ish cluster) ==');
{
  const mk = () => {
    const s = new Sim();
    let seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < 2000; i++) {
      const r = 0.2 / Math.sqrt(Math.pow(rnd(), -2 / 3) - 1 + 1e-9);
      const ph = rnd() * 2 * Math.PI;
      s.add({ x: Math.min(r, 5) * Math.cos(ph), y: Math.min(r, 5) * Math.sin(ph), vx: 0, vy: 0, m: 1e-4 * (0.5 + rnd()), r: 0, kind: KIND.dust });
    }
    s.eps = 0.01;
    return s;
  };
  const d = mk();
  d.bhHi = 1e9;
  d.prime();
  const ax = Float64Array.from(d.ax.subarray(0, 2000)), ay = Float64Array.from(d.ay.subarray(0, 2000));
  for (const th of [0.4, 0.7, 1.0]) {
    const b = mk();
    b.theta = th;
    b.bhHi = 100;
    b.bhLo = 50;
    const t0 = performance.now();
    b.interactions = 0;
    b.prime();
    const dt = performance.now() - t0;
    let num = 0, den = 0;
    for (let i = 0; i < 2000; i++) {
      num += (b.ax[i] - ax[i]) ** 2 + (b.ay[i] - ay[i]) ** 2;
      den += ax[i] ** 2 + ay[i] ** 2;
    }
    log(`theta=${th}: rms relative force error ${sci(Math.sqrt(num / den))}, ${(b.interactions / 2000).toFixed(0)} interactions/body (direct: 1999), ${dt.toFixed(1)} ms`);
  }
}

// ── 6. Merge conservation
log('\n== 6. Inelastic merger bookkeeping ==');
{
  const s = new Sim();
  s.collision = 'merge';
  s.add({ x: 0, y: 0, vx: 0, vy: 0, m: 1, r: 0.005, kind: KIND.star });
  s.add({ x: 1, y: 0, vx: 0, vy: 6.2, m: 1e-3, r: 0.01, kind: KIND.planet });
  s.add({ x: 1, y: 0.3, vx: 0.5, vy: -4.0, m: 5e-4, r: 0.01, kind: KIND.planet });
  s.add({ x: -2, y: 0, vx: 0, vy: -4.4, m: 2e-3, r: 0.02, kind: KIND.planet });
  s.add({ x: -2.1, y: 0.5, vx: 1.5, vy: -3.0, m: 1e-3, r: 0.02, kind: KIND.planet });
  s.toBarycentric();
  const D0 = s.diagnostics();
  advance(s, 1, 0.01);
  const D1 = s.diagnostics();
  log(`mergers=${s.mergers}, N=${s.ns}; momentum |p| ${sci(Math.hypot(D0.px, D0.py))} -> ${sci(Math.hypot(D1.px, D1.py))}; (E - Eoffset) drift ${sci((D1.E - s.eOffset - D0.E) / Math.abs(D0.E))}; (L - Loffset) drift ${sci((D1.L - s.lOffset - D0.L) / Math.abs(D0.L))}; dissipated ${sci(s.eOffset)}`);
}

// -- 7. Gravity-assist preset: closest approach and outcome
log('\n== 7. Gravity-assist preset (probe past Jupiter) ==');
for (const integ of ['yoshida', 'rk4', 'leapfrog'] as const) {
  const s = new Sim();
  s.collision = 'none';
  s.integrator = integ;
  S.buildScenario('slingshot', s, { galaxyStars: 1000, galaxySG: false });
  const pid = s.id[s.n - 1];
  const p0 = s.n - 1;
  const el0 = elementsFromState(s.x[p0] - s.x[0], s.y[p0] - s.y[0], s.vx[p0] - s.vx[0], s.vy[p0] - s.vy[0], G_AU, newEls());
  let dmin = Infinity, tmin = 0, lx = NaN, ly = NaN;
  advance(s, 6, 0.004, () => {
    const p = s.indexOf(pid);
    const rx = s.x[p] - s.x[1], ry = s.y[p] - s.y[1];
    let d = Math.hypot(rx, ry);
    if (lx === lx) {
      const ex = rx - lx, ey = ry - ly, L2 = ex * ex + ey * ey;
      const u = Math.max(0, Math.min(1, L2 > 0 ? -(lx * ex + ly * ey) / L2 : 0));
      d = Math.min(d, Math.hypot(lx + u * ex, ly + u * ey));
    }
    lx = rx; ly = ry;
    if (d < dmin) { dmin = d; tmin = s.t; }
  });
  const p = s.indexOf(pid);
  const el = elementsFromState(s.x[p] - s.x[0], s.y[p] - s.y[0], s.vx[p] - s.vx[0], s.vy[p] - s.vy[0], G_AU, newEls());
  log(`${integ.padEnd(9)} before: e=${el0.e.toFixed(3)} eps=${el0.eps.toFixed(2)} (bound)  closest approach ${dmin.toFixed(4)} AU = ${(dmin / 4.7789e-4).toFixed(1)} R_J at t=${tmin.toFixed(3)} yr  after: e=${el.e.toFixed(3)} eps=${el.eps.toFixed(2)} ${el.eps > 0 ? '(escapes the Sun)' : '(bound)'}`);
}
// ── 8. Preset sanity + cost
log('\n== 8. Presets: build + 200 steps, cost and energy drift ==');
for (const p of S.PRESETS) {
  const s = new Sim();
  const res = S.buildScenario(p.id, s, { galaxyStars: 4000, galaxySG: false });
  if (typeof res.settings.softening === 'number') s.eps = res.settings.softening;
  if (typeof res.settings.collisions === 'string') s.collision = res.settings.collisions as 'merge';
  if (typeof res.settings.eta === 'number') s.eta = res.settings.eta;
  if (res.settings.gr === true) { s.gr = true; s.grFactor = Number(res.settings.grFactor ?? 1e5); }
  const E0 = s.diagnostics().E;
  const hcap = Number(res.settings.speed ?? 0.3) / 60;
  const t0 = performance.now();
  let steps = 0;
  while (steps < 200) { s.step(s.suggestStep(hcap)); steps++; }
  const dt = performance.now() - t0;
  const D = s.diagnostics();
  log(`${p.id.padEnd(10)} N=${s.ns}+${s.n - s.ns} ${s.useBH ? 'BH' : 'direct'} h=${sci(s.lastH)} ${(dt / steps).toFixed(3)} ms/step  t=${s.t.toFixed(3)} yr  dE/E=${sci((D.E - s.eOffset - E0) / Math.abs(E0))} mergers=${s.mergers}`);
}

void MEARTH;