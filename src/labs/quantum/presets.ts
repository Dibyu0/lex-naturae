/**
 * Preset construction for the quantum lab — DOM-free (potentials, initial states, analytic info).
 */
import { makeGrid, gaussian, normalize, gx, gy, eigen1D, barrierT, barrierTPacket, type Grid } from './engine';

export type Kind = 'slit' | 'tunnel' | 'coherent' | 'squeezed' | 'free' | 'box' | 'scatter' | 'ground' | 'dwell';

export interface PresetParams {
  quality: number; // 128 | 256 | 512 (cells across the short side)
  sigma: number;
  k0: number;
  V0: number;
  omega: number;
  slits: number;
  slitWidth: number;
  slitSep: number;
  absorb: boolean;
}

export interface Setup {
  id: string;
  kind: Kind;
  g: Grid;
  dt: number;
  V: Float64Array;
  re: Float64Array;
  im: Float64Array;
  /** detector screen x (world) or null */
  detectorX: number | null;
  /** x splitting reflected / transmitted bookkeeping */
  splitX: number;
  /** potential magnitude used to scale the overlay */
  vScale: number;
  /** slit-wall x for slit presets */
  wallX?: number;
  barrier?: { x0: number; a: number; V0: number; E: number; T0: number; Tpk: number };
  box?: { a: number; aEff: number; Trev: number };
  dwell?: { E0: number; E1: number; dE: number; T: number; I: number; Vb: number; b: number };
  ho?: { omega: number; x0: number; y0: number; px: number; py: number; sx0: number };
  free?: { s0: number; x0: number; k: number };
  autoImag?: 0 | 1;
  /** expected duration of one run (detector presets) */
  runTime?: number;
  /** packet launch description (for the reset "ghost" arrow) */
  launch?: { x0: number; y0: number; kx: number; ky: number };
  /** box mode: ψ kept odd in x and y on a doubled periodic grid (exact Dirichlet walls) */
  oddSym: boolean;
  /** physical region shown (world units) */
  rect: [number, number, number, number];
}

/** project onto states odd in x and in y about 0 (cell-centred grid: i ↔ nx−1−i) */
export function antisymmetrize(g: Grid, re: Float64Array, im: Float64Array) {
  const { nx, ny } = g;
  for (let j = 0; j < ny / 2; j++) {
    const jm = ny - 1 - j;
    for (let i = 0; i < nx / 2; i++) {
      const i2 = nx - 1 - i;
      const a = j * nx + i, b = j * nx + i2, c = jm * nx + i, d = jm * nx + i2;
      const r = 0.25 * (re[d] - re[c] - re[b] + re[a]);
      const m = 0.25 * (im[d] - im[c] - im[b] + im[a]);
      re[d] = r; im[d] = m; re[a] = r; im[a] = m;
      re[b] = -r; im[b] = -m; re[c] = -r; im[c] = -m;
    }
  }
}

export interface PresetMeta {
  id: string;
  label: string;
  description: string;
  kind: Kind;
  /** params pushed to the UI when the preset is loaded */
  params: Record<string, number | boolean | string>;
}

export const PRESETS: PresetMeta[] = [
  {
    id: 'double', label: 'Double slit · Tonomura', kind: 'slit',
    description: 'One electron at a time through two slits. Each particle lands as a single dot on the screen, yet run after run the dots build up the interference pattern predicted by |ψ|².',
    params: { sigma: 1.2, k0: 9, slits: '2', slitWidth: 0.7, slitSep: 4, absorb: true, spf: 6 },
  },
  {
    id: 'tunnel', label: 'Tunnelling through a barrier', kind: 'tunnel',
    description: 'A packet with mean energy E = k₀²/2 below the barrier height V₀ partly leaks through. Live transmission/reflection probabilities are compared with the plane-wave formula T(E).',
    params: { sigma: 2.5, k0: 5.5, V0: 18, absorb: true, spf: 6 },
  },
  {
    id: 'coherent', label: 'Harmonic oscillator · coherent state', kind: 'coherent',
    description: 'A displaced ground-state Gaussian in V = ½ω²r² orbits like a classical particle and never spreads: ⟨x⟩ follows x₀cos ωt and Δx stays 1/√(2ω).',
    params: { omega: 1, absorb: false, spf: 8 },
  },
  {
    id: 'squeezed', label: 'Squeezed state', kind: 'squeezed',
    description: 'A Gaussian narrower than the ground state (σ = width param) oscillates in the trap while its width breathes at 2ω between σ and 1/(2σω).',
    params: { omega: 1, sigma: 0.3, absorb: false, spf: 8 },
  },
  {
    id: 'free', label: 'Free-particle spreading', kind: 'free',
    description: 'No forces at all, yet the packet spreads: σ(t) = σ₀√(1+(t/2σ₀²)²). A narrower start (smaller σ₀) means a wider momentum spread and faster spreading.',
    params: { sigma: 0.6, k0: 2, absorb: true, spf: 6 },
  },
  {
    id: 'box', label: 'Particle in a box · revival', kind: 'box',
    description: 'A packet bouncing in a hard-walled box dissolves into a quantum carpet, then re-forms: mirrored at T_rev/2 and almost perfectly at T_rev = 4a²/π, because all energies are integer multiples of E₁.',
    params: { sigma: 0.25, k0: 11, absorb: false, spf: 8 },
  },
  {
    id: 'scatter', label: 'Scattering off a disc', kind: 'scatter',
    description: 'A wide packet hits a repulsive circular barrier: a shadow forms behind it, scattered circular waves spread out, and diffraction puts probability back into the shadow.',
    params: { sigma: 2, k0: 8, V0: 40, absorb: true, spf: 6 },
  },
  {
    id: 'single', label: 'Single-slit diffraction', kind: 'slit',
    description: 'A single slit of width a: the narrower the slit, the wider the diffraction fan (Δy·Δp_y ≥ ħ/2). Detector dots build the sinc² pattern.',
    params: { sigma: 1.2, k0: 9, slits: '1', slitWidth: 1.1, slitSep: 4, absorb: true, spf: 6 },
  },
  {
    id: 'ground', label: 'Ground state of a drawn well', kind: 'ground',
    description: 'Imaginary-time evolution relaxes any wave onto the lowest-energy eigenstate of an arbitrary potential: here a pentagonal well with a repulsive peg. Draw your own and press “Find ground state”.',
    params: { V0: 25, absorb: false, spf: 8 },
  },
  {
    id: 'dwell', label: 'Double-well tunnelling', kind: 'dwell',
    description: 'The superposition (ψ₀+ψ₁)/√2 of the two lowest states of a double well starts in the left well and tunnels back and forth with period 2π/(E₁−E₀).',
    params: { absorb: false, spf: 16 },
  },
];

const smooth = (d: number, w: number) => 0.5 * (1 + Math.tanh(d / w));

/** vertical wall at x ∈ [x0, x0+th] with slits; returns max-combined into V */
export function addSlitWall(g: Grid, V: Float64Array, x0: number, yc: number, slits: number, width: number, sep: number, Vw: number, th = 0.4) {
  const w = 0.6 * g.dx;
  const centers: number[] = [];
  for (let s = 0; s < slits; s++) centers.push(yc + (s - (slits - 1) / 2) * sep);
  for (let i = 0; i < g.nx; i++) {
    const x = gx(g, i);
    const inX = Math.min(x - x0, x0 + th - x);
    if (inX < -4 * w) continue;
    const fx = smooth(inX, w);
    for (let j = 0; j < g.ny; j++) {
      const y = gy(g, j);
      let open = -Infinity;
      for (const c of centers) open = Math.max(open, width / 2 - Math.abs(y - c));
      const f = fx * (slits > 0 ? smooth(-open, w) : 1);
      const k = j * g.nx + i;
      const v = Vw * f;
      if (v > V[k]) V[k] = v;
    }
  }
}

/** complex absorbing potential: quadratic ramps at the domain edges (if absorb) + the detector region */
export function buildW(g: Grid, absorb: boolean, detectorX: number | null): Float64Array {
  const W = new Float64Array(g.nx * g.ny);
  const cw = Math.min(3, 0.12 * Math.min(g.lx, g.ly));
  const W0 = 20;
  for (let j = 0; j < g.ny; j++) {
    const y = gy(g, j);
    const sy = cw - (g.ly / 2 - Math.abs(y));
    for (let i = 0; i < g.nx; i++) {
      const x = gx(g, i);
      let w = 0;
      if (absorb) {
        const sx = cw - (g.lx / 2 - Math.abs(x));
        const s = Math.max(sx, sy);
        if (s > 0) w = W0 * (s / cw) * (s / cw);
      }
      if (detectorX !== null && x > detectorX + 0.15) {
        const d = Math.min(1, (x - detectorX - 0.15) / 1.5);
        w = Math.max(w, 30 * d * d);
      }
      W[j * g.nx + i] = w;
    }
  }
  return W;
}

export function capWidth(g: Grid) {
  return Math.min(3, 0.12 * Math.min(g.lx, g.ly));
}

/** harmonic potential ½ω²r² */
export function harmonicV(g: Grid, omega: number, V: Float64Array) {
  for (let j = 0; j < g.ny; j++) {
    const y = gy(g, j);
    for (let i = 0; i < g.nx; i++) {
      const x = gx(g, i);
      V[j * g.nx + i] = 0.5 * omega * omega * (x * x + y * y);
    }
  }
}

export function tunnelBarrier(g: Grid, V: Float64Array, V0: number, aNom: number) {
  let cells = 0;
  V.fill(0);
  for (let i = 0; i < g.nx; i++) {
    const x = gx(g, i);
    if (x >= 0 && x < aNom - 1e-9) {
      cells++;
      for (let j = 0; j < g.ny; j++) V[j * g.nx + i] = V0;
    }
  }
  return cells * g.dx;
}

export function buildPreset(id: string, p: PresetParams): Setup {
  const meta = PRESETS.find((m) => m.id === id) ?? PRESETS[0];
  const Q = p.quality;
  const kind = meta.kind;
  const sq = (L: number, n = Q) => makeGrid(n, n, L / n);
  let g: Grid;
  switch (kind) {
    case 'slit':
      g = sq(32);
      break;
    case 'tunnel':
      // separable problem: a 4:1 strip, 2Q × Q/2 cells
      g = makeGrid(2 * Q, Math.max(32, Q / 2), 25.6 / Q);
      break;
    case 'box':
      g = sq(8, Math.max(64, Q / 2));
      break;
    case 'dwell':
      g = sq(12.8, Math.max(64, Q / 2));
      break;
    case 'coherent':
    case 'squeezed':
      g = sq(20.48);
      break;
    case 'scatter':
      g = sq(32);
      break;
    default:
      g = sq(25.6);
  }
  const n = g.nx * g.ny;
  const V = new Float64Array(n);
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  const s: Setup = { id: meta.id, kind, g, dt: 0.005, V, re, im, detectorX: null, splitX: 0, vScale: 20, oddSym: false, rect: [-g.lx / 2, -g.ly / 2, g.lx / 2, g.ly / 2] };

  switch (kind) {
    case 'slit': {
      const wallX = -4, det = 9.5;
      addSlitWall(g, V, wallX, 0, p.slits, p.slitWidth, p.slitSep, 100);
      s.wallX = wallX;
      s.detectorX = det;
      s.splitX = wallX + 0.2;
      s.vScale = 60;
      s.rect = [-g.lx / 2, -g.ly / 2, det + 3.1, g.ly / 2];
      const x0 = -9;
      gaussian(g, re, im, x0, 0, p.sigma, 2 * p.sigma, p.k0, 0);
      s.launch = { x0, y0: 0, kx: p.k0, ky: 0 };
      s.runTime = (det - x0) / Math.max(1, p.k0) + 2.2;
      s.dt = 0.01;
      break;
    }
    case 'tunnel': {
      const a = tunnelBarrier(g, V, p.V0, 0.5);
      const E = 0.5 * p.k0 * p.k0;
      s.barrier = { x0: 0, a, V0: p.V0, E, T0: barrierT(E, p.V0, a), Tpk: barrierTPacket(p.k0, p.sigma, p.V0, a) };
      s.splitX = a / 2;
      s.vScale = Math.max(5, p.V0 * 1.3);
      const x0 = -12;
      gaussian(g, re, im, x0, 0, p.sigma, Math.min(p.sigma, 0.12 * g.ly), p.k0, 0);
      s.launch = { x0, y0: 0, kx: p.k0, ky: 0 };
      break;
    }
    case 'coherent':
    case 'squeezed': {
      const w = p.omega;
      harmonicV(g, w, V);
      const sg = 1 / Math.sqrt(2 * w);
      s.vScale = 0.5 * w * w * 100;
      if (kind === 'coherent') {
        const x0 = 5, py = 3.5 * Math.sqrt(w);
        gaussian(g, re, im, x0, 0, sg, sg, 0, py);
        s.ho = { omega: w, x0, y0: 0, px: 0, py, sx0: sg };
        s.launch = { x0, y0: 0, kx: 0, ky: py };
      } else {
        const x0 = 4;
        gaussian(g, re, im, x0, 0, p.sigma, sg, 0, 0);
        s.ho = { omega: w, x0, y0: 0, px: 0, py: 0, sx0: p.sigma };
      }
      break;
    }
    case 'free': {
      const x0 = -6;
      gaussian(g, re, im, x0, 0, p.sigma, p.sigma, p.k0, 0);
      s.free = { s0: p.sigma, x0, k: p.k0 };
      s.launch = { x0, y0: 0, kx: p.k0, ky: 0 };
      break;
    }
    case 'box': {
      // Exact hard walls by odd extension: the physical box is the quadrant [0,a]² of a periodic
      // [−a,a]² grid on which ψ is kept odd in x and in y, so ψ = 0 on x,y ∈ {0, a} exactly and the
      // spectrum is exactly E = (π²/2a²)(n² + m²).
      const a = g.lx / 2;
      s.box = { a, aEff: a, Trev: (4 * a * a) / Math.PI };
      s.dt = 0.005;
      s.vScale = 20;
      s.oddSym = true;
      s.rect = [0, 0, a, a];
      const ang = Math.atan2(6, 10);
      const kx = p.k0 * Math.cos(ang), ky = p.k0 * Math.sin(ang);
      const x0 = 1.3, y0 = 1.6;
      gaussian(g, re, im, x0, y0, p.sigma, p.sigma, kx, ky);
      antisymmetrize(g, re, im);
      s.launch = { x0, y0, kx, ky };
      break;
    }
    case 'scatter': {
      const R = 1.5, w = 0.6 * g.dx;
      for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
        const r = Math.hypot(gx(g, i), gy(g, j));
        V[j * g.nx + i] = p.V0 * smooth(R - r, w);
      }
      s.vScale = Math.max(10, p.V0 * 1.2);
      const x0 = -8;
      gaussian(g, re, im, x0, 0, p.sigma, p.sigma, p.k0, 0);
      s.launch = { x0, y0: 0, kx: p.k0, ky: 0 };
      break;
    }
    case 'ground': {
      // pentagonal well (soft edges) with a repulsive peg off-centre
      const R = 6, w = 0.35;
      for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
        const x = gx(g, i), y = gy(g, j);
        // signed distance-ish to a regular pentagon (apothem form)
        let d = -Infinity;
        for (let q = 0; q < 5; q++) {
          const a = (q * 2 * Math.PI) / 5 + Math.PI / 2;
          d = Math.max(d, x * Math.cos(a) + y * Math.sin(a) - R * Math.cos(Math.PI / 5));
        }
        let v = -p.V0 * smooth(-d, w);
        const rp = Math.hypot(x - 1.2, y + 0.6);
        v += 1.6 * p.V0 * smooth(1.3 - rp, 0.25);
        V[j * g.nx + i] = v;
      }
      s.vScale = p.V0;
      gaussian(g, re, im, -2, 1.5, 1.2, 1.2, 3, -2);
      s.autoImag = 0;
      break;
    }
    case 'dwell': {
      const Vb = 1, b = 2, wy = 1.5;
      const V1 = new Float64Array(g.nx);
      for (let i = 0; i < g.nx; i++) { const x = gx(g, i); V1[i] = Vb * ((x / b) ** 2 - 1) ** 2; }
      const { states, energies } = eigen1D(V1, g.dx, 2, 0.002, 30000);
      const [f0, f1] = states;
      // choose signs so that (f0 + f1) lives in the left well
      let s0 = 0, s1 = 0;
      for (let i = 0; i < g.nx; i++) { s0 += f0[i]; if (gx(g, i) < 0) s1 += f1[i]; }
      const sg0 = s0 >= 0 ? 1 : -1, sg1 = s1 * sg0 >= 0 ? 1 : -1;
      const sy = 1 / Math.sqrt(2 * wy);
      const Ay = 1 / Math.pow(2 * Math.PI * sy * sy, 0.25);
      for (let j = 0; j < g.ny; j++) {
        const y = gy(g, j);
        const chi = Ay * Math.exp(-(y * y) / (4 * sy * sy));
        for (let i = 0; i < g.nx; i++) {
          const k = j * g.nx + i;
          V[k] = V1[i] + 0.5 * wy * wy * y * y;
          re[k] = ((sg0 * f0[i] + sg1 * f1[i]) / Math.SQRT2) * chi;
        }
      }
      const dE = energies[1] - energies[0];
      let I = 0;
      for (let i = 0; i < g.nx; i++) if (gx(g, i) < 0) I += sg0 * f0[i] * sg1 * f1[i] * g.dx;
      s.dwell = { E0: energies[0] + 0.5 * wy, E1: energies[1] + 0.5 * wy, dE, T: (2 * Math.PI) / dE, I: Math.abs(I), Vb, b };
      s.dt = 0.02;
      s.vScale = 4;
      break;
    }
  }
  normalize(g, re, im, 1);
  return s;
}
