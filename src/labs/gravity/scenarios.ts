/**
 * GRAVITATION — curated initial conditions (DOM-free).
 * Every builder fills a cleared Sim and returns camera framing + parameter overrides.
 */
import { FLAG, G_AU, KIND, MEARTH, MJUP, RSUN_AU, blackbody, starColor } from './engine';
import type { Sim } from './engine';

export interface ScenarioResult {
  /** camera framing in view coordinates [x0, y0, x1, y1] */
  view: [number, number, number, number];
  /** parameter overrides applied on load (scene parameters not listed revert to defaults) */
  settings: Record<string, number | boolean | string>;
  select?: string;
  follow?: string;
}

export interface ScenarioOptions {
  galaxyStars: number;
  galaxySG: boolean;
  /** override Jupiter's initial phase in the slingshot preset (deg) */
  slingPhase?: number;
}

export const PRESETS = [
  { id: 'solar', label: 'Inner Solar System', description: 'Sun, Mercury–Mars and Jupiter from J2000 orbital elements, with the asteroid belt (Kirkwood gaps), the Hilda triangle and Jupiter’s Trojan swarms.' },
  { id: 'figure8', label: 'Figure-8 choreography', description: 'Chenciner–Montgomery (2000): three equal stars chasing each other along one figure-eight. Exact initial conditions.' },
  { id: 'pythag', label: 'Pythagorean 3-4-5', description: 'Burrau’s problem: masses 3, 4, 5 at rest on a 3-4-5 triangle. Violent chaos, then a binary and an ejection.' },
  { id: 'trojans', label: 'Trojans at L4 / L5', description: 'Sun–Jupiter in the co-rotating frame over the effective potential: tadpole and horseshoe orbits around the Lagrange points.' },
  { id: 'kepler', label: 'Kepler’s 2nd law', description: 'An e = 0.75 orbit sweeping wedges in equal times. The measured areas are printed in each wedge.' },
  { id: 'binary', label: 'Circumbinary planet', description: 'Kepler-16 AB with its Saturn-mass planet. Test particles inside ~2.4 binary separations are cleared.' },
  { id: 'galaxy', label: 'Galaxy collision', description: 'Toomre & Toomre (1972): two disc galaxies on a parabolic encounter throw out tidal tails and a bridge.' },
  { id: 'accretion', label: 'Protoplanetary disc', description: '600 planetesimals on near-circular orbits collide and merge, growing protoplanets (Barnes–Hut forces).' },
  { id: 'slingshot', label: 'Gravity assist', description: 'A probe on a Hohmann-like transfer passes behind Jupiter, gains heliocentric energy and escapes the Sun.' },
  { id: 'gr', label: 'GR perihelion precession', description: 'A Mercury-like orbit with the 1PN correction (exaggerated) traces a rosette; a Newtonian twin does not.' },
];

// ───────────────────────────────────────────── helpers
function rng(seed: number) {
  let s = seed >>> 0;
  const next = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const gauss = () => {
    let u = 0;
    while (u === 0) u = next();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next());
  };
  return { next, range: (a: number, b: number) => a + (b - a) * next(), gauss };
}

const DEG = Math.PI / 180;

/** heliocentric state from planar elements: semi-major axis, eccentricity, longitude of periapsis ϖ, mean anomaly M (deg) */
function kepler(a: number, e: number, varpi: number, M: number, mu: number): [number, number, number, number] {
  const Mr = (((M % 360) + 540) % 360 - 180) * DEG;
  let E = e < 0.8 ? Mr : Math.PI * Math.sign(Mr || 1);
  for (let k = 0; k < 50; k++) {
    const f = E - e * Math.sin(E) - Mr;
    const d = f / (1 - e * Math.cos(E));
    E -= d;
    if (Math.abs(d) < 1e-15) break;
  }
  const cE = Math.cos(E), sE = Math.sin(E);
  const b = Math.sqrt(1 - e * e);
  const xp = a * (cE - e), yp = a * b * sE;
  const r = a * (1 - e * cE);
  const k = Math.sqrt(mu * a) / r;
  const vxp = -k * sE, vyp = k * b * cE;
  const w = varpi * DEG, cw = Math.cos(w), sw = Math.sin(w);
  return [xp * cw - yp * sw, xp * sw + yp * cw, vxp * cw - vyp * sw, vxp * sw + vyp * cw];
}

const PLANET_COLORS = { mercury: 0xb8afa4, venus: 0xead39c, earth: 0x5d9ef5, mars: 0xe0714a, jupiter: 0xd9b48a };

// ───────────────────────────────────────────── builders
function solar(sim: Sim): ScenarioResult {
  const G = G_AU;
  const R = rng(20000);
  sim.add({ x: 0, y: 0, vx: 0, vy: 0, m: 1, r: RSUN_AU, kind: KIND.star, color: starColor(1), name: 'Sun', flags: FLAG.label | FLAG.important });
  // JPL "Keplerian elements for approximate positions" (J2000): a, e, mean longitude L, longitude of perihelion ϖ
  const planets: [string, number, number, number, number, number, number, number][] = [
    ['Mercury', 0.38709927, 0.20563593, 252.2503235, 77.45779628, 1.6601e-7, 1.6308e-5, PLANET_COLORS.mercury],
    ['Venus', 0.72333566, 0.00677672, 181.9790995, 131.60246718, 2.4478383e-6, 4.0454e-5, PLANET_COLORS.venus],
    ['Earth', 1.00000261, 0.01671123, 100.46457166, 102.93768193, 3.0404327e-6, 4.2588e-5, PLANET_COLORS.earth],
    ['Mars', 1.52371034, 0.0933941, -4.55343205, -23.94362959, 3.2271560e-7, 2.2660e-5, PLANET_COLORS.mars],
    ['Jupiter', 5.202887, 0.04838624, 34.39644051, 14.72847983, 9.5479194e-4, 4.7789e-4, PLANET_COLORS.jupiter],
  ];
  let lamJ = 0;
  for (const [name, a, e, L, w, m, r, col] of planets) {
    const [x, y, vx, vy] = kepler(a, e, w, L - w, G * (1 + m));
    sim.add({ x, y, vx, vy, m, r, kind: KIND.planet, color: col, name, flags: FLAG.trail | FLAG.label | FLAG.important });
    if (name === 'Jupiter') lamJ = L;
  }
  const mu = G;
  // main belt with the Kirkwood gaps (3:1, 5:2, 7:3, 2:1 resonances with Jupiter) already cleared
  const gaps: [number, number][] = [[2.502, 0.03], [2.825, 0.025], [2.958, 0.02]];
  const beltCols = [0x8c8478, 0x9a8f80, 0x7d7a74, 0xa69684];
  let placed = 0;
  while (placed < 1300) {
    const a = R.range(2.06, 3.27);
    if (gaps.some(([g, w]) => Math.abs(a - g) < w)) continue;
    const e = Math.abs(R.gauss()) * 0.07;
    const [x, y, vx, vy] = kepler(a, Math.min(e, 0.3), R.range(0, 360), R.range(0, 360), mu);
    sim.add({ x, y, vx, vy, m: 0, kind: KIND.tracer, color: beltCols[placed & 3] });
    placed++;
  }
  // Hildas: 3:2 resonance, resonant angle 3λ_J − 2λ − ϖ ≈ 0 ⇒ aphelia toward L3, L4, L5
  for (let k = 0; k < 150; k++) {
    const a = 3.97 + R.gauss() * 0.02;
    const e = R.range(0.1, 0.26);
    const lam = R.range(0, 360);
    const varpi = 3 * lamJ - 2 * lam + R.gauss() * 12;
    const [x, y, vx, vy] = kepler(a, e, varpi, lam - varpi, mu);
    sim.add({ x, y, vx, vy, m: 0, kind: KIND.tracer, color: 0xc89d6a });
  }
  // Jupiter Trojans around L4 / L5
  for (let k = 0; k < 260; k++) {
    const sgn = k & 1 ? 1 : -1;
    const lam = lamJ + sgn * 60 + R.gauss() * 9;
    const a = 5.2026 + R.gauss() * 0.04;
    const e = Math.abs(R.gauss()) * 0.05;
    const varpi = R.range(0, 360);
    const [x, y, vx, vy] = kepler(a, e, varpi, lam - varpi, mu);
    sim.add({ x, y, vx, vy, m: 0, kind: KIND.tracer, color: sgn > 0 ? 0x86b7d9 : 0x9fc7a8 });
  }
  sim.toBarycentric();
  return { view: [-5.9, -5.9, 5.9, 5.9], settings: { speed: 0.25, trailLen: 700, grid: true } };
}

function figure8(sim: Sim): ScenarioResult {
  const s = 2 * Math.PI; // velocity scale for G = 4π² (period 6.32591398/2π yr)
  const x1 = 0.97000436, y1 = -0.24308753;
  const v3x = -0.93240737, v3y = -0.86473146;
  const cols = [0xfff1d6, 0xffc58a, 0xbcd6ff];
  const names = ['A', 'B', 'C'];
  const st: [number, number, number, number][] = [
    [x1, y1, -v3x / 2, -v3y / 2],
    [-x1, -y1, -v3x / 2, -v3y / 2],
    [0, 0, v3x, v3y],
  ];
  st.forEach(([x, y, vx, vy], k) =>
    sim.add({ x, y, vx: vx * s, vy: vy * s, m: 1, r: RSUN_AU, kind: KIND.star, color: cols[k], name: names[k], flags: FLAG.trail | FLAG.label | FLAG.important }),
  );
  return { view: [-1.35, -0.75, 1.35, 0.75], settings: { speed: 0.2, trailLen: 900, softening: 1e-6 } };
}

function pythag(sim: Sim): ScenarioResult {
  const B: [number, number, number, number][] = [
    [3, 1, 3, 0xffc58a],
    [4, -2, -1, 0xfff1d6],
    [5, 1, -1, 0xa9c8ff],
  ];
  for (const [m, x, y, c] of B) sim.add({ x, y, vx: 0, vy: 0, m, r: 0, kind: KIND.star, color: c, name: `m=${m}`, flags: FLAG.trail | FLAG.label | FLAG.important });
  return { view: [-4.2, -3.2, 4.2, 4.8], settings: { speed: 0.3, trailLen: 2500, slowmo: true, softening: 1e-6, eta: 0.004 } };
}

function trojans(sim: Sim): ScenarioResult {
  const G = G_AU;
  const R = rng(4242);
  const mS = 1, mJ = MJUP, M = mS + mJ, d = 5.2026;
  const Om = Math.sqrt((G * M) / (d * d * d));
  const xs = (-d * mJ) / M, xj = (d * mS) / M;
  sim.add({ x: xs, y: 0, vx: 0, vy: Om * xs, m: mS, r: RSUN_AU, kind: KIND.star, color: starColor(1), name: 'Sun', flags: FLAG.label | FLAG.important });
  sim.add({ x: xj, y: 0, vx: 0, vy: Om * xj, m: mJ, r: 4.7789e-4, kind: KIND.planet, color: PLANET_COLORS.jupiter, name: 'Jupiter', flags: FLAG.label | FLAG.important | FLAG.trail });
  // co-rotating test particle at polar position (rho, phi) relative to the barycentre, at rest in the rotating frame
  const addRot = (rho: number, phi: number, col: number, trail: boolean) => {
    const x = rho * Math.cos(phi), y = rho * Math.sin(phi);
    sim.add({ x, y, vx: -Om * y, vy: Om * x, m: 0, kind: KIND.tracer, color: col, flags: trail ? FLAG.trail : 0 });
  };
  // L4 / L5: equilateral points; radius from barycentre
  const l4x = d / 2 + xs, l4y = (d * Math.sqrt(3)) / 2;
  const rhoL = Math.hypot(l4x, l4y), phiL = Math.atan2(l4y, l4x);
  const trailAmps = [3, 8, 14, 20, 27, 34];
  for (const sgn of [1, -1]) {
    const col = sgn > 0 ? 0xffcf6b : 0x6bd5ff;
    for (let k = 0; k < 170; k++) {
      const dphi = R.gauss() * 13 * DEG;
      const drho = R.gauss() * 0.02;
      addRot(rhoL + drho, sgn * phiL + dphi, col, false);
    }
    for (const amp of trailAmps) addRot(rhoL, sgn * phiL - sgn * amp * DEG, col, true);
  }
  // horseshoes: start at rest near L3
  for (let k = 0; k < 40; k++) addRot(d * (1 + R.gauss() * 0.0015), Math.PI + R.gauss() * 10 * DEG, 0xff86b8, k < 3);
  // L1 / L2: unstable equilibria — anything placed there leaves
  const rH = d * Math.cbrt(mJ / (3 * mS));
  for (let k = 0; k < 6; k++) {
    addRot(xj - rH + R.gauss() * 0.01, R.gauss() * 0.002, 0xffffff, k === 0);
    addRot(xj + rH + R.gauss() * 0.01, R.gauss() * 0.002, 0xffffff, k === 0);
  }
  return { view: [-6.4, -6.4, 6.4, 6.4], settings: { speed: 8, trailLen: 2600, rotframe: true, heatmap: true, grid: false } };
}

function keplerII(sim: Sim): ScenarioResult {
  const G = G_AU;
  const a = 2, e = 0.75, Q = a * (1 + e);
  const m = MEARTH;
  const mu = G * (1 + m);
  const v = Math.sqrt(mu * (2 / Q - 1 / a));
  sim.add({ x: 0, y: 0, vx: 0, vy: 0, m: 1, r: RSUN_AU, kind: KIND.star, color: starColor(1), name: 'Star', flags: FLAG.label | FLAG.important });
  sim.add({ x: -Q, y: 0, vx: 0, vy: -v, m, r: 4.26e-5, kind: KIND.planet, color: 0x6fb2ff, name: 'Planet', flags: FLAG.trail | FLAG.label | FLAG.important });
  sim.toBarycentric();
  return { view: [-3.85, -1.75, 0.95, 1.75], settings: { speed: 0.4, trailLen: 1400, wedges: true }, select: 'Planet' };
}

function binary(sim: Sim): ScenarioResult {
  const G = G_AU;
  const R = rng(1616);
  // Kepler-16 (Doyle et al. 2011)
  const mA = 0.6897, mB = 0.20255, ab = 0.22431, eb = 0.15944;
  const Mb = mA + mB;
  const rp = ab * (1 - eb);
  const vp = Math.sqrt((G * Mb * (1 + eb)) / (ab * (1 - eb)));
  sim.add({ x: (-mB / Mb) * rp, y: 0, vx: 0, vy: (-mB / Mb) * vp, m: mA, r: 0.6489 * RSUN_AU, kind: KIND.star, color: blackbody(4450), name: 'Kepler-16A', flags: FLAG.label | FLAG.trail | FLAG.important });
  sim.add({ x: (mA / Mb) * rp, y: 0, vx: 0, vy: (mA / Mb) * vp, m: mB, r: 0.2262 * RSUN_AU, kind: KIND.star, color: blackbody(3311), name: 'Kepler-16B', flags: FLAG.label | FLAG.trail | FLAG.important });
  const mp = 0.333 * MJUP, ap = 0.7048;
  const vpl = Math.sqrt((G * (Mb + mp)) / ap);
  sim.add({ x: 0, y: ap, vx: -vpl, vy: 0, m: mp, r: 3.6e-4, kind: KIND.planet, color: 0xdcc394, name: 'Kepler-16b', flags: FLAG.label | FLAG.trail | FLAG.important });
  const cols = [0x8fb4d8, 0xa9b8c9, 0xc7b79c];
  for (let k = 0; k < 650; k++) {
    const r = R.range(0.27, 1.25);
    const ph = R.range(0, 2 * Math.PI);
    const v = Math.sqrt((G * Mb) / r) * (1 + R.gauss() * 0.004);
    sim.add({ x: r * Math.cos(ph), y: r * Math.sin(ph), vx: -v * Math.sin(ph), vy: v * Math.cos(ph), m: 0, kind: KIND.tracer, color: cols[k % 3] });
  }
  sim.toBarycentric();
  return { view: [-1.45, -1.45, 1.45, 1.45], settings: { speed: 0.12, trailLen: 500 } };
}

function galaxy(sim: Sim, opts: ScenarioOptions): ScenarioResult {
  const G = G_AU;
  const R = rng(1972);
  const eps = 0.06;
  const MA = 1, MB = 0.75, Mt = MA + MB;
  const q = 1.25, r0 = 7;
  const mu = G * Mt, p = 2 * q;
  const f = -Math.acos((2 * q) / r0 - 1);
  const rot = 205 * DEG;
  const relx0 = r0 * Math.cos(f), rely0 = r0 * Math.sin(f);
  const k = Math.sqrt(mu / p);
  const rvx0 = -k * Math.sin(f), rvy0 = k * (1 + Math.cos(f));
  const cr = Math.cos(rot), sr = Math.sin(rot);
  const relx = relx0 * cr - rely0 * sr, rely = relx0 * sr + rely0 * cr;
  const rvx = rvx0 * cr - rvy0 * sr, rvy = rvx0 * sr + rvy0 * cr;
  const A = { x: (-MB / Mt) * relx, y: (-MB / Mt) * rely, vx: (-MB / Mt) * rvx, vy: (-MB / Mt) * rvy };
  const B = { x: (MA / Mt) * relx, y: (MA / Mt) * rely, vx: (MA / Mt) * rvx, vy: (MA / Mt) * rvy };
  const N = Math.max(500, Math.min(8000, Math.round(opts.galaxyStars)));
  const sg = opts.galaxySG;
  const discFrac = 0.18;
  sim.add({ ...A, m: MA, r: 0, kind: KIND.star, color: 0xffe2b0, name: 'Galaxy A', flags: FLAG.label | FLAG.bulge | FLAG.trail | FLAG.important });
  sim.add({ ...B, m: MB, r: 0, kind: KIND.star, color: 0xffd6a0, name: 'Galaxy B', flags: FLAG.label | FLAG.bulge | FLAG.trail | FLAG.important });
  const disc = (c: typeof A, M: number, n: number, rmin: number, rmax: number, warm: boolean) => {
    const mStar = sg ? (discFrac * M) / n : 0;
    for (let s = 0; s < n; s++) {
      const u = (s + R.next()) / n;
      const r = rmin + (rmax - rmin) * Math.pow(u, 0.9);
      const ph = R.range(0, 2 * Math.PI);
      const r2 = r * r;
      let v2 = (G * M * r2) / Math.pow(r2 + eps * eps, 1.5);
      if (sg) v2 += (G * discFrac * M * u) / r;
      const v = Math.sqrt(v2) * (1 + R.gauss() * 0.01);
      const x = c.x + r * Math.cos(ph), y = c.y + r * Math.sin(ph);
      const vx = c.vx - v * Math.sin(ph), vy = c.vy + v * Math.cos(ph);
      const fr = (r - rmin) / (rmax - rmin);
      let col: number;
      const z = R.next();
      if (z < 0.03) col = 0xff8fb8;
      else if (fr < 0.22) col = warm ? 0xffd59a : 0xffe6bf;
      else if (fr < 0.55) col = warm ? 0xffeedd : 0xeef2ff;
      else col = warm ? 0xbac8ff : 0x9cc0ff;
      sim.add({ x, y, vx, vy, m: mStar, r: 0, kind: sg ? KIND.dust : KIND.tracer, color: col });
    }
  };
  const nA = Math.round(N * 0.58);
  disc(A, MA, nA, 0.2, 1.6, false);
  disc(B, MB, N - nA, 0.17, 1.25, true);
  sim.toBarycentric();
  return { view: [-5.6, -5.6, 5.6, 5.6], settings: { speed: 0.3, softening: eps, collisions: 'none', trailLen: 1500, grid: false } };
}

function accretion(sim: Sim): ScenarioResult {
  const G = G_AU;
  const R = rng(777);
  sim.add({ x: 0, y: 0, vx: 0, vy: 0, m: 1, r: RSUN_AU * 4, kind: KIND.star, color: starColor(1), name: 'Proto-Sun', flags: FLAG.label | FLAG.important });
  const cols = [0xa38d74, 0xb79a7a, 0x8d8f99, 0xc0a07e, 0x9c8a7a];
  for (let k = 0; k < 600; k++) {
    const r = R.range(0.55, 2.6);
    const ph = R.range(0, 2 * Math.PI);
    const m = 5e-8 * Math.pow(10, R.next());
    const vc = Math.sqrt((G * 1) / r);
    const sig = 0.028;
    const vr = R.gauss() * sig * vc;
    const vt = vc * (1 + R.gauss() * sig * 0.5);
    const c = Math.cos(ph), s = Math.sin(ph);
    sim.add({
      x: r * c, y: r * s, vx: vr * c - vt * s, vy: vr * s + vt * c, m,
      r: 0.0075 * Math.cbrt(m / 3e-7), kind: KIND.dust, color: cols[k % cols.length],
    });
  }
  sim.toBarycentric();
  return { view: [-2.85, -2.85, 2.85, 2.85], settings: { speed: 0.35, collisions: 'merge', trailLen: 400, eta: 0.05 } };
}

/** Jupiter's initial phase for the gravity-assist preset, found by a headless scan (see gravity.check.ts) */
export const SLING_PHASE = 98.1;
export const SLING_VP = 8.6;

function slingshot(sim: Sim, opts: ScenarioOptions): ScenarioResult {
  const G = G_AU;
  sim.add({ x: 0, y: 0, vx: 0, vy: 0, m: 1, r: RSUN_AU, kind: KIND.star, color: starColor(1), name: 'Sun', flags: FLAG.label | FLAG.important });
  const aJ = 5.2026, mJ = MJUP;
  const phJ = (opts.slingPhase ?? SLING_PHASE) * DEG;
  const vJ = Math.sqrt((G * (1 + mJ)) / aJ);
  sim.add({ x: aJ * Math.cos(phJ), y: aJ * Math.sin(phJ), vx: -vJ * Math.sin(phJ), vy: vJ * Math.cos(phJ), m: mJ, r: 4.7789e-4, kind: KIND.planet, color: PLANET_COLORS.jupiter, name: 'Jupiter', flags: FLAG.label | FLAG.trail | FLAG.important });
  const phE = -12 * DEG, vE = Math.sqrt(G * (1 + MEARTH));
  sim.add({ x: Math.cos(phE), y: Math.sin(phE), vx: -vE * Math.sin(phE), vy: vE * Math.cos(phE), m: 3.0404e-6, r: 4.2588e-5, kind: KIND.planet, color: PLANET_COLORS.earth, name: 'Earth', flags: FLAG.label | FLAG.trail });
  sim.add({ x: 1.0, y: 0, vx: 0, vy: SLING_VP, m: 0, r: 0, kind: KIND.probe, color: 0x7dffcf, name: 'Probe', flags: FLAG.label | FLAG.trail | FLAG.important });
  sim.toBarycentric();
  return { view: [-6.2, -6.2, 6.2, 6.2], settings: { speed: 0.5, trailLen: 3000, slowmo: true }, select: 'Probe' };
}

function grPrecession(sim: Sim): ScenarioResult {
  const G = G_AU;
  const a = 0.387098, e = 0.20563, m = 1.6601e-7;
  const mu = G * (1 + m);
  const rp = a * (1 - e);
  const vp = Math.sqrt((mu * (1 + e)) / (a * (1 - e)));
  sim.add({ x: 0, y: 0, vx: 0, vy: 0, m: 1, r: RSUN_AU, kind: KIND.star, color: starColor(1), name: 'Sun', flags: FLAG.label | FLAG.important });
  sim.add({ x: rp, y: 0, vx: 0, vy: vp, m, r: 1.6308e-5, kind: KIND.planet, color: PLANET_COLORS.mercury, name: 'Mercury', flags: FLAG.label | FLAG.trail | FLAG.important });
  sim.add({ x: rp, y: 0, vx: 0, vy: vp, m: 0, r: 0, kind: KIND.tracer, color: 0x7f8899, name: 'Newtonian twin', flags: FLAG.label | FLAG.trail | FLAG.noGR });
  sim.toBarycentric();
  return { view: [-0.72, -0.5, 0.42, 0.5], settings: { speed: 0.8, trailLen: 4000, gr: true, grFactor: 1e5 }, select: 'Mercury' };
}

export function buildScenario(id: string, sim: Sim, opts: ScenarioOptions): ScenarioResult {
  sim.clear();
  switch (id) {
    case 'figure8': return figure8(sim);
    case 'pythag': return pythag(sim);
    case 'trojans': return trojans(sim);
    case 'kepler': return keplerII(sim);
    case 'binary': return binary(sim);
    case 'galaxy': return galaxy(sim, opts);
    case 'accretion': return accretion(sim);
    case 'slingshot': return slingshot(sim, opts);
    case 'gr': return grPrecession(sim);
    default: return solar(sim);
  }
}
