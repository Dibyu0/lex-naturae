/** Small math / formatting toolkit shared by labs. */

export const TAU = Math.PI * 2;

export const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const smoothstep = (a: number, b: number, x: number) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

/** Deterministic PRNG (mulberry32). */
export function rng(seed = 1) {
  let s = seed >>> 0;
  const next = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    next,
    range: (a: number, b: number) => a + (b - a) * next(),
    /** standard normal via Box–Muller */
    gauss: () => {
      let u = 0;
      while (u === 0) u = next();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * next());
    },
  };
}

/**
 * Format a number for display with SI-style precision.
 * fmt(12345.678) → "1.235e4"   fmt(0.012345) → "0.01235"   fmt(3.14159, 2) → "3.14"
 */
export function fmt(v: number, digits = 4): string {
  if (!Number.isFinite(v)) return v > 0 ? '∞' : v < 0 ? '−∞' : '—';
  if (v === 0) return '0';
  const a = Math.abs(v);
  let s: string;
  if (a >= 1e5 || a < 1e-3) {
    const e = Math.floor(Math.log10(a));
    const m = v / Math.pow(10, e);
    s = `${m.toFixed(Math.max(0, digits - 1))}×10${superscript(e)}`;
  } else {
    const d = Math.max(0, digits - 1 - Math.floor(Math.log10(a)));
    s = v.toFixed(Math.min(d, 8));
  }
  return s.replace('-', '−');
}

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
export function superscript(n: number): string {
  return String(n)
    .split('')
    .map((c) => SUP[c] ?? c)
    .join('');
}

/** Fixed decimals with a proper minus sign. */
export function fixed(v: number, d = 2): string {
  if (!Number.isFinite(v)) return '—';
  return v.toFixed(d).replace('-', '−');
}

/** Signed percentage relative drift e.g. energy conservation. */
export function drift(now: number, ref: number): string {
  if (!Number.isFinite(now) || !Number.isFinite(ref) || ref === 0) return '—';
  const p = ((now - ref) / Math.abs(ref)) * 100;
  return (p >= 0 ? '+' : '−') + Math.abs(p).toExponential(1) + ' %';
}

/** Generic RK4 step for a state vector y' = f(t, y). Writes into y in place. */
export function rk4(f: (t: number, y: Float64Array, out: Float64Array) => void, t: number, y: Float64Array, h: number, scratch?: Float64Array[]) {
  const n = y.length;
  const [k1, k2, k3, k4, tmp] = scratch ?? [new Float64Array(n), new Float64Array(n), new Float64Array(n), new Float64Array(n), new Float64Array(n)];
  f(t, y, k1);
  for (let i = 0; i < n; i++) tmp[i] = y[i] + 0.5 * h * k1[i];
  f(t + 0.5 * h, tmp, k2);
  for (let i = 0; i < n; i++) tmp[i] = y[i] + 0.5 * h * k2[i];
  f(t + 0.5 * h, tmp, k3);
  for (let i = 0; i < n; i++) tmp[i] = y[i] + h * k3[i];
  f(t + h, tmp, k4);
  for (let i = 0; i < n; i++) y[i] += (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
}
export function rk4Scratch(n: number): Float64Array[] {
  return [new Float64Array(n), new Float64Array(n), new Float64Array(n), new Float64Array(n), new Float64Array(n)];
}

/** HSL (h in [0,1)) → [r,g,b] 0..255 */
export function hsl(h: number, s: number, l: number): [number, number, number] {
  h = ((h % 1) + 1) % 1;
  const a = s * Math.min(l, 1 - l);
  const f = (n: number) => {
    const k = (n + h * 12) % 12;
    return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
  };
  return [Math.round(f(0) * 255), Math.round(f(8) * 255), Math.round(f(4) * 255)];
}

/**
 * Perceptual colormaps as 256-entry RGB lookup tables (Uint8Array length 768).
 * 'inferno' | 'viridis' | 'diverging' (blue-white-red, for signed fields) | 'ice' | 'fire'
 */
export function colormap(name: 'inferno' | 'viridis' | 'diverging' | 'ice' | 'fire' | 'twilight'): Uint8Array {
  const stops: Record<string, [number, number, number, number][]> = {
    inferno: [
      [0, 0, 0, 4], [0.13, 31, 12, 72], [0.25, 85, 15, 109], [0.38, 136, 34, 106], [0.5, 186, 54, 85],
      [0.63, 227, 89, 51], [0.75, 249, 140, 10], [0.88, 249, 201, 50], [1, 252, 255, 164],
    ],
    viridis: [
      [0, 68, 1, 84], [0.13, 72, 36, 117], [0.25, 65, 68, 135], [0.38, 53, 95, 141], [0.5, 42, 120, 142],
      [0.63, 33, 145, 140], [0.75, 34, 168, 132], [0.88, 122, 209, 81], [1, 253, 231, 37],
    ],
    diverging: [
      [0, 10, 40, 120], [0.2, 30, 110, 210], [0.4, 120, 190, 245], [0.5, 12, 14, 20], [0.6, 245, 170, 110], [0.8, 220, 70, 40], [1, 120, 10, 20],
    ],
    ice: [[0, 2, 4, 10], [0.3, 10, 40, 90], [0.6, 40, 130, 200], [0.85, 150, 220, 250], [1, 255, 255, 255]],
    fire: [[0, 0, 0, 0], [0.25, 90, 10, 0], [0.5, 200, 60, 0], [0.75, 255, 170, 20], [1, 255, 255, 220]],
    twilight: [[0, 226, 217, 226], [0.25, 95, 130, 190], [0.5, 47, 20, 55], [0.75, 180, 80, 60], [1, 226, 217, 226]],
  };
  const s = stops[name];
  const lut = new Uint8Array(768);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let j = 0;
    while (j < s.length - 2 && t > s[j + 1][0]) j++;
    const [t0, r0, g0, b0] = s[j];
    const [t1, r1, g1, b1] = s[j + 1];
    const u = clamp((t - t0) / (t1 - t0), 0, 1);
    lut[i * 3] = r0 + (r1 - r0) * u;
    lut[i * 3 + 1] = g0 + (g1 - g0) * u;
    lut[i * 3 + 2] = b0 + (b1 - b0) * u;
  }
  return lut;
}

/** Physical constants (SI, CODATA 2018). */
export const CONST = {
  G: 6.6743e-11,
  c: 299792458,
  h: 6.62607015e-34,
  hbar: 1.054571817e-34,
  kB: 1.380649e-23,
  e: 1.602176634e-19,
  me: 9.1093837015e-31,
  mp: 1.67262192369e-27,
  eps0: 8.8541878128e-12,
  mu0: 1.25663706212e-6,
  NA: 6.02214076e23,
  R: 8.314462618,
  g0: 9.80665,
  AU: 1.495978707e11,
  Msun: 1.98847e30,
  Mearth: 5.9722e24,
  ke: 8.9875517923e9,
};
