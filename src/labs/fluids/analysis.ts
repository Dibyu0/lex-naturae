/**
 * Signal analysis for the probe: vortex-shedding frequency by hysteretic
 * zero-crossing detection on the fluctuating velocity. Pure TS (no imports).
 */
export class FreqEstimator {
  private t: number[] = [];
  private v: number[] = [];
  private window: number;
  private maxSamples: number;
  constructor(window = 14, maxSamples = 6000) {
    this.window = window;
    this.maxSamples = maxSamples;
  }

  clear() {
    this.t.length = 0;
    this.v.length = 0;
  }

  push(t: number, v: number) {
    if (!Number.isFinite(v)) return;
    const n = this.t.length;
    if (n && t <= this.t[n - 1]) {
      if (t < this.t[n - 1] - 1e-9) this.clear();
      else return;
    }
    this.t.push(t);
    this.v.push(v);
    // drop old samples
    let drop = 0;
    const tmin = t - this.window;
    while (drop < this.t.length && this.t[drop] < tmin) drop++;
    if (this.t.length - drop > this.maxSamples) drop = this.t.length - this.maxSamples;
    if (drop > 0) {
      this.t.splice(0, drop);
      this.v.splice(0, drop);
    }
  }

  get span() {
    const n = this.t.length;
    return n > 1 ? this.t[n - 1] - this.t[0] : 0;
  }

  /** returns dominant frequency (Hz) and amplitude, or null when no clean oscillation */
  estimate(): { f: number; amp: number; mean: number; periods: number } | null {
    const n = this.t.length;
    if (n < 16) return null;
    // use the most recent half of the window for the mean (wake may still be developing)
    let mean = 0;
    for (let i = 0; i < n; i++) mean += this.v[i];
    mean /= n;
    let rms = 0;
    for (let i = 0; i < n; i++) rms += (this.v[i] - mean) ** 2;
    rms = Math.sqrt(rms / n);
    if (!(rms > 1e-9)) return null;
    const hyst = 0.35 * rms;
    const crossings: number[] = [];
    let armed = this.v[0] - mean < -hyst;
    for (let i = 1; i < n; i++) {
      const a = this.v[i - 1] - mean;
      const b = this.v[i] - mean;
      if (b < -hyst) armed = true;
      if (armed && a <= 0 && b > 0) {
        const s = a / (a - b);
        crossings.push(this.t[i - 1] + s * (this.t[i] - this.t[i - 1]));
        armed = false;
      }
    }
    if (crossings.length < 3) return null;
    const k = Math.min(crossings.length, 9);
    const c = crossings.slice(-k);
    const T = (c[k - 1] - c[0]) / (k - 1);
    if (!(T > 0)) return null;
    // reject irregular signals: period jitter must be modest
    let jit = 0;
    for (let i = 1; i < k; i++) jit = Math.max(jit, Math.abs(c[i] - c[i - 1] - T) / T);
    if (jit > 0.6) return null;
    return { f: 1 / T, amp: rms * Math.SQRT2, mean, periods: k - 1 };
  }
}

/** Williamson (1988) fit for the parallel-shedding Strouhal number of a circular cylinder */
export function strouhalWilliamson(re: number): number {
  if (re < 47) return NaN;
  return Math.max(0, 0.2175 - 5.1064 / re);
}

/** Ghia, Ghia & Shin (1982) — u/U along the vertical centreline of the lid-driven cavity */
export const GHIA_Y = [1.0, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0];
export const GHIA_U: Record<number, number[]> = {
  100: [1.0, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581, -0.2109, -0.15662, -0.1015, -0.06434, -0.04775, -0.04192, -0.03717, 0.0],
  400: [1.0, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135, -0.11477, -0.17119, -0.32726, -0.24299, -0.14612, -0.10338, -0.09266, -0.08186, 0.0],
  1000: [1.0, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702, -0.0608, -0.10648, -0.27805, -0.38289, -0.2973, -0.2222, -0.20196, -0.18109, 0.0],
};
