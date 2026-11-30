/**
 * Special-relativity engine — pure functions, no DOM.
 *
 * Conventions: c = 1. Events are (t, x) with t meaning ct, so both are measured
 * in the same length unit (light-seconds, light-years, km …). A boost of
 * rapidity φ (β = tanh φ) maps the coordinates of an event in frame S to those
 * in a frame S′ moving at +β along x:
 *     t′ = t cosh φ − x sinh φ,   x′ = x cosh φ − t sinh φ.
 */

export const C_KM_PER_US = 0.299792458; // km per microsecond
export const LY_PER_YR2_PER_G = 1.0323; // 1 g expressed in light-years / year²
export const MUON_TAU_US = 2.1969811; // muon mean lifetime at rest (µs), PDG
export const MUON_HALF_LIFE_US = MUON_TAU_US * Math.LN2; // ≈ 1.523 µs

export const gammaOf = (b: number) => 1 / Math.sqrt(Math.max(1e-300, 1 - b * b));
export const rapidityOf = (b: number) => Math.atanh(Math.max(-0.999999999999, Math.min(0.999999999999, b)));
export const betaOfRapidity = (phi: number) => Math.tanh(phi);

/** relativistic velocity addition u ⊕ v */
export const addVelocities = (u: number, v: number) => (u + v) / (1 + u * v);

/** boost of the event (t, x) into the frame of rapidity φ given ch = cosh φ, sh = sinh φ */
export const boostT = (t: number, x: number, ch: number, sh: number) => ch * t - sh * x;
export const boostX = (t: number, x: number, ch: number, sh: number) => ch * x - sh * t;

/** Lorentz boost with a velocity β (uses γ and γβ directly, as a textbook would) */
export function lorentz(t: number, x: number, beta: number, out: [number, number] = [0, 0]): [number, number] {
  const g = gammaOf(beta);
  out[0] = g * (t - beta * x);
  out[1] = g * (x - beta * t);
  return out;
}

/** squared interval s² = c²Δt² − Δx² (signature +,−) */
export const interval2 = (dt: number, dx: number) => dt * dt - dx * dx;

export type IntervalClass = 'timelike' | 'spacelike' | 'lightlike';
export function classify(dt: number, dx: number, relEps = 1e-9): IntervalClass {
  const s2 = interval2(dt, dx);
  const scale = dt * dt + dx * dx;
  if (Math.abs(s2) <= relEps * Math.max(scale, 1e-300)) return 'lightlike';
  return s2 > 0 ? 'timelike' : 'spacelike';
}

/**
 * Cumulative proper time along a polyline worldline stored as [t0,x0,t1,x1,…].
 * Each segment is inertial, so dτ = √(Δt² − Δx²) exactly. Spacelike segments
 * (should never exist) contribute 0.
 */
export function properTimes(pts: ArrayLike<number>, out?: Float64Array): Float64Array {
  const n = pts.length >> 1;
  const tau = out && out.length >= n ? out : new Float64Array(n);
  if (n === 0) return tau;
  tau[0] = 0;
  for (let i = 1; i < n; i++) {
    const dt = pts[2 * i] - pts[2 * i - 2];
    const dx = pts[2 * i + 1] - pts[2 * i - 1];
    tau[i] = tau[i - 1] + Math.sqrt(Math.max(0, dt * dt - dx * dx));
  }
  return tau;
}

/**
 * Arc of constant proper acceleration a (rapidity changes linearly with proper
 * time from φ0 to φ1). Appends N samples (excluding the start point) to `pts`.
 * Exact hyperbolic motion: t = t0 + (sinh φ − sinh φ0)/a, x = x0 + (cosh φ − cosh φ0)/a.
 * Returns the analytic proper duration |φ1 − φ0| / a.
 */
export function appendHyperbolicArc(pts: number[], t0: number, x0: number, phi0: number, phi1: number, a: number, N: number): number {
  const as = phi1 >= phi0 ? a : -a;
  for (let k = 1; k <= N; k++) {
    const phi = phi0 + ((phi1 - phi0) * k) / N;
    pts.push(t0 + (Math.sinh(phi) - Math.sinh(phi0)) / as, x0 + (Math.cosh(phi) - Math.cosh(phi0)) / as);
  }
  return Math.abs(phi1 - phi0) / a;
}

export interface TwinTrip {
  /** traveller worldline [t,x,…] starting at (0,0) */
  pts: number[];
  /** analytic proper time of the traveller */
  tau: number;
  /** analytic coordinate (Earth) time of the reunion */
  T: number;
  /** cruise rapidity actually reached */
  phiC: number;
  /** index (point number) of the turnaround apex */
  apex: number;
}

/**
 * Twin-paradox trip to a star at distance D and back. a = proper acceleration
 * (Infinity = instantaneous velocity changes, the classic kinked worldline).
 */
export function twinTrip(beta: number, D: number, a: number, arcN = 160): TwinTrip {
  let phiC = rapidityOf(Math.abs(beta));
  if (!Number.isFinite(a) || a <= 0) {
    const T = (2 * D) / Math.tanh(phiC);
    const pts = [0, 0, T / 2, D, T, 0];
    return { pts, tau: T / Math.cosh(phiC), T, phiC, apex: 1 };
  }
  // distance used by acceleration phases on the way out: 2(cosh φ − 1)/a
  const phiMax = Math.acosh(1 + (a * D) / 2);
  if (phiC > phiMax) phiC = phiMax;
  const cruiseDist = Math.max(0, D - (2 * (Math.cosh(phiC) - 1)) / a);
  const tauCruise = cruiseDist > 1e-9 ? cruiseDist / Math.sinh(phiC) : 0;
  const pts: number[] = [0, 0];
  let tau = 0;
  const last = () => [pts[pts.length - 2], pts[pts.length - 1]] as const;
  // 1. accelerate away
  tau += appendHyperbolicArc(pts, 0, 0, 0, phiC, a, arcN);
  // 2. cruise out
  if (tauCruise > 1e-9) {
    const [t, x] = last();
    pts.push(t + Math.cosh(phiC) * tauCruise, x + Math.sinh(phiC) * tauCruise);
    tau += tauCruise;
  }
  // 3. turnaround: φC → −φC
  let [t, x] = last();
  const apexStart = pts.length / 2 - 1;
  tau += appendHyperbolicArc(pts, t, x, phiC, -phiC, a, 2 * arcN);
  const apex = apexStart + arcN;
  // 4. cruise home
  if (tauCruise > 1e-9) {
    [t, x] = last();
    pts.push(t + Math.cosh(phiC) * tauCruise, x - Math.sinh(phiC) * tauCruise);
    tau += tauCruise;
  }
  // 5. decelerate to rest at home
  [t, x] = last();
  tau += appendHyperbolicArc(pts, t, x, -phiC, 0, a, arcN);
  const T = (4 * Math.sinh(phiC)) / a + 2 * Math.cosh(phiC) * tauCruise;
  return { pts, tau, T, phiC, apex };
}

// ─────────────────────────────────────────────── optics: aberration & Doppler

/** cos θ′ in the moving (ship) frame from the rest-frame angle θ to the source (measured from the direction of motion) */
export const aberrate = (cosTheta: number, beta: number) => (cosTheta + beta) / (1 + beta * cosTheta);
/** inverse aberration: rest-frame cos θ from the observed cos θ′ */
export const deaberrate = (cosThetaP: number, beta: number) => (cosThetaP - beta) / (1 - beta * cosThetaP);
/** Doppler factor D = ν′/ν expressed with the rest-frame angle θ */
export const dopplerRest = (cosTheta: number, beta: number) => gammaOf(beta) * (1 + beta * cosTheta);
/** Doppler factor D = 1/(γ(1 − β cos θ′)) expressed with the observed angle θ′ */
export const dopplerObs = (cosThetaP: number, beta: number) => 1 / (gammaOf(beta) * (1 - beta * cosThetaP));

/**
 * Retarded (apparent) position of a point moving along x with velocity β, seen by an
 * observer at the origin, the line of motion being at perpendicular distance d.
 * `xNow` is the point's present position (lab simultaneity). Returns the emission
 * position u satisfying xNow − u = β √(u² + d²).
 */
export function retardedX(xNow: number, d: number, beta: number): number {
  const b2 = beta * beta;
  return (xNow - beta * Math.sqrt(xNow * xNow + (1 - b2) * d * d)) / (1 - b2);
}
/** Doppler factor seen by the observer for light emitted at u (see retardedX) */
export function dopplerAtRetarded(u: number, d: number, beta: number): number {
  const dist = Math.sqrt(u * u + d * d);
  return 1 / (gammaOf(beta) * (1 + (beta * u) / Math.max(dist, 1e-12)));
}

// ─────────────────────────────────────────────── colour science (CIE 1931)

function lobe(l: number, mu: number, s1: number, s2: number) {
  const t = (l - mu) / (l < mu ? s1 : s2);
  return Math.exp(-0.5 * t * t);
}
/** CIE 1931 2° colour matching functions, multi-lobe Gaussian fit (Wyman, Sloan & Shirley 2013) */
export function cmf(lnm: number): [number, number, number] {
  const x = 1.056 * lobe(lnm, 599.8, 37.9, 31.0) + 0.362 * lobe(lnm, 442.0, 16.0, 26.7) - 0.065 * lobe(lnm, 501.1, 20.4, 26.2);
  const y = 0.821 * lobe(lnm, 568.8, 46.9, 40.5) + 0.286 * lobe(lnm, 530.9, 16.3, 31.1);
  const z = 1.217 * lobe(lnm, 437.0, 11.8, 36.0) + 0.681 * lobe(lnm, 459.0, 26.0, 13.8);
  return [x, y, z];
}

const HC_K_NM = 1.438776877e7; // hc/k in nm·K

/** Planck spectral radiance B_λ(T) up to a constant factor (λ in nm) */
export function planck(lnm: number, T: number): number {
  const a = HC_K_NM / (lnm * T);
  if (a > 700) return 0;
  return 1 / (Math.pow(lnm * 1e-3, 5) * Math.expm1(a));
}

/** linear sRGB from XYZ */
export function xyzToLinearRGB(X: number, Y: number, Z: number): [number, number, number] {
  return [3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z, 0.0557 * X - 0.204 * Y + 1.057 * Z];
}

/** chromaticity as linear RGB with max channel = 1 (out-of-gamut colours desaturated toward white) */
export function normalizeChroma(rgb: [number, number, number]): [number, number, number] {
  let [r, g, b] = rgb;
  const m = Math.min(r, g, b);
  if (m < 0) { r -= m; g -= m; b -= m; }
  const M = Math.max(r, g, b, 1e-30);
  return [r / M, g / M, b / M];
}

/** CIE XYZ of a blackbody (arbitrary absolute scale, consistent across T) */
export function blackbodyXYZ(T: number): [number, number, number] {
  let X = 0, Y = 0, Z = 0;
  for (let l = 360; l <= 830; l += 5) {
    const p = planck(l, T);
    const [x, y, z] = cmf(l);
    X += p * x; Y += p * y; Z += p * z;
  }
  return [X * 5, Y * 5, Z * 5];
}

export const BB_TMIN = 200;
export const BB_TMAX = 400000;
/**
 * Blackbody lookup table over log T: per entry [r, g, b, log10 Y] where rgb is the
 * normalized linear chromaticity and Y the photopic luminance (arbitrary but
 * consistent units). Used by the starfield shader and the CPU.
 */
export function blackbodyLUT(n = 1024): Float32Array {
  const lut = new Float32Array(n * 4);
  const l0 = Math.log(BB_TMIN), l1 = Math.log(BB_TMAX);
  for (let i = 0; i < n; i++) {
    const T = Math.exp(l0 + ((l1 - l0) * i) / (n - 1));
    const [X, Y, Z] = blackbodyXYZ(T);
    const c = Y > 0 ? normalizeChroma(xyzToLinearRGB(X, Y, Z)) : ([1, 0.2, 0] as [number, number, number]);
    lut[i * 4] = c[0];
    lut[i * 4 + 1] = c[1];
    lut[i * 4 + 2] = c[2];
    lut[i * 4 + 3] = Y > 0 ? Math.log10(Y) : -60;
  }
  return lut;
}
export function lutIndex(T: number, n: number): number {
  const l0 = Math.log(BB_TMIN), l1 = Math.log(BB_TMAX);
  const f = (Math.log(Math.max(BB_TMIN, Math.min(BB_TMAX, T))) - l0) / (l1 - l0);
  return Math.round(f * (n - 1));
}

/** visible-band brightness factor of a point source (exact): F′/F = D·[Y(DT)/(D³ Y(T))] = Y(DT)/(D² Y(T)) */
export function starBrightnessFactor(logY: (T: number) => number, T: number, D: number, doppler: boolean, headlight: boolean): number {
  let f = 1;
  if (headlight) f *= D;
  if (doppler) f *= Math.pow(10, logY(T * D) - logY(T)) / (D * D * D);
  return f;
}

/** monochromatic light: normalized linear chromaticity and photopic weight ȳ(λ) */
export function wavelengthColor(lnm: number): { rgb: [number, number, number]; lum: number } {
  const [x, y, z] = cmf(lnm);
  const lum = y;
  if (x + y + z < 1e-6) return { rgb: lnm < 500 ? [0.35, 0.1, 0.6] : [0.6, 0.05, 0.05], lum: 0 };
  return { rgb: normalizeChroma(xyzToLinearRGB(x, y, z)), lum };
}

/** linear → sRGB-encoded 0..255 */
export function toSRGB8(v: number): number {
  const c = Math.max(0, Math.min(1, v));
  const s = c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
  return Math.round(s * 255);
}

// ─────────────────────────────────────────────── muons

/** fraction of muons surviving a lab-frame descent of `distKm` at Lorentz factor γ */
export function muonSurvival(gamma: number, distKm: number, dilation = true): number {
  const beta = Math.sqrt(1 - 1 / (gamma * gamma));
  const tLab = distKm / (beta * C_KM_PER_US); // µs
  const tau = dilation ? gamma * MUON_TAU_US : MUON_TAU_US;
  return Math.exp(-tLab / tau);
}
