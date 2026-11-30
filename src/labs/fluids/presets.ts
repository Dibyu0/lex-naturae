/**
 * Curated experiments. Each preset returns boundary conditions, obstacles,
 * emitters, parameter values and a CPU initialiser for the fields.
 * World units: metres, the domain is W × 1 m (W = nx/ny).
 */
import type { ParamValue } from '../../core/types';
import type { Shape } from './shapes';
import type { BC, Emitter } from './solver';

export interface Fields {
  nx: number;
  ny: number;
  dx: number;
  W: number;
  /** MAC velocity, 2 channels: u at (i, j+.5), v at (i+.5, j) — grid units */
  vel: Float32Array;
  /** dye rgba at cell centres */
  dye: Float32Array;
  /** temperature (K above ambient), heavy-fluid fraction s */
  ts: Float32Array;
}

export type Kind = 'tunnel' | 'cavity' | 'plume' | 'rt' | 'rb' | 'kh' | 'vortex' | 'free';

export interface Setup {
  kind: Kind;
  bc: BC;
  params: Record<string, ParamValue>;
  shapes: Shape[];
  /** index of the body used for forces / Re / St (−1 none) */
  body: number;
  /** index of the airfoil controlled by the α slider (−1 none) */
  airfoil: number;
  emitters: Emitter[];
  probe: [number, number] | null;
  /** reference length (m) for Re / St and its name */
  lref: number;
  lname: string;
  /** characteristic speed if no inflow / lid defines it */
  uref: number;
  inflow: { pattern: number; spacing: number; splitY: number; amp: number };
  thermal: boolean;
  thermalWalls: [number, number] | null;
  tempScale: number;
  /** fast-forward this many seconds of sim time on load */
  preroll: number;
  cavity: { x0: number; x1: number; y0: number; y1: number } | null;
  init: (f: Fields) => void;
}

export interface PresetDef {
  id: string;
  label: string;
  description: string;
  build: (W: number, nx: number, ny: number) => Setup;
}

export function hsv(h: number, s: number, v: number): [number, number, number] {
  h = ((h % 1) + 1) % 1;
  const f = (n: number) => {
    const k = (n + h * 6) % 6;
    return v - v * s * Math.max(0, Math.min(k, 4 - k, 1));
  };
  return [f(5), f(3), f(1)];
}

function rand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function makeFields(nx: number, ny: number): Fields {
  return { nx, ny, dx: 1 / ny, W: nx / ny, vel: new Float32Array(nx * ny * 2), dye: new Float32Array(nx * ny * 4), ts: new Float32Array(nx * ny * 2) };
}

const WALL = 0, SLIP = 1, IN = 2, OUT = 3, PER = 4, LID = 5;

/** visit every cell centre: cb(index, x, y) in world metres */
function eachCell(f: Fields, cb: (i: number, x: number, y: number) => void) {
  for (let j = 0; j < f.ny; j++) for (let i = 0; i < f.nx; i++) cb(j * f.nx + i, (i + 0.5) * f.dx, (j + 0.5) * f.dx);
}
/** visit every MAC face: cbU(index, x, y) at u-faces, cbV at v-faces */
function eachFace(f: Fields, cbU: (k: number, x: number, y: number) => number, cbV: (k: number, x: number, y: number) => number) {
  for (let j = 0; j < f.ny; j++)
    for (let i = 0; i < f.nx; i++) {
      const k = j * f.nx + i;
      f.vel[k * 2] = cbU(k, i * f.dx, (j + 0.5) * f.dx);
      f.vel[k * 2 + 1] = cbV(k, (i + 0.5) * f.dx, j * f.dx);
    }
}

/** streak pattern identical to the inflow shader, for pre-filling the tunnel */
function streakDye(f: Fields, spacingCells: number, amp: number, pattern: number, splitY: number) {
  eachCell(f, (i, _x, y) => {
    const yc = y / f.dx;
    const d = Math.abs(((yc / spacingCells + 0.5) % 1) - 0.5) * spacingCells;
    const line = Math.exp((-d * d) / 0.9);
    const col = pattern === 1 ? hsv(0.58 + (0.75 * yc) / f.ny, 0.7, 1) : y > splitY ? [1, 0.42, 0.12] : [0.12, 0.52, 1];
    f.dye[i * 4] = col[0] * line * amp;
    f.dye[i * 4 + 1] = col[1] * line * amp;
    f.dye[i * 4 + 2] = col[2] * line * amp;
  });
}

const base = (): Omit<Setup, 'kind' | 'bc' | 'init'> => ({
  params: {},
  shapes: [],
  body: -1,
  airfoil: -1,
  emitters: [],
  probe: null,
  lref: 1,
  lname: 'L',
  uref: 0.5,
  inflow: { pattern: 0, spacing: 12, splitY: 0, amp: 0.3 },
  thermal: false,
  thermalWalls: null,
  tempScale: 40,
  preroll: 0,
  cavity: null,
});

function dyeEmitter(x: number, y: number, r: number, color: [number, number, number], rate: number): Emitter {
  return { x, y, r, kind: 2, T: 0, relax: 0, color, rate };
}

export function heatEmitter(x: number, y: number, r: number, hot: boolean): Emitter {
  return hot
    ? { x, y, r, kind: 0, T: 70, relax: 30, color: [1.0, 0.56, 0.24], rate: 9 }
    : { x, y, r, kind: 1, T: -50, relax: 30, color: [0.25, 0.6, 1.0], rate: 7 };
}

export const PRESETS: PresetDef[] = [
  {
    id: 'karman',
    label: 'Kármán vortex street',
    description: 'Wind tunnel past a cylinder at Re = UD/ν = 150: alternate vortex shedding, St = fD/U ≈ 0.18.',
    build: (W) => {
      const D = 0.1;
      const xc = Math.min(0.5, 0.28 * W), yc = 0.5;
      const r = D / 2;
      const s = base();
      const sp = 12;
      const em = (ang: number, col: [number, number, number]) => {
        const a = (ang * Math.PI) / 180;
        return dyeEmitter(xc + (r + 0.008) * Math.cos(a), yc + (r + 0.008) * Math.sin(a), 0.006, col, 14);
      };
      return {
        ...s,
        kind: 'tunnel',
        bc: { left: IN, right: OUT, bottom: SLIP, top: SLIP },
        params: { nu: 6.67e-4, U: 1, eps: 0, dyeDiss: 0.1, display: 'dye', particles: false },
        shapes: [{ kind: 'circle', x: xc, y: yc, r }],
        body: 0,
        emitters: [em(100, [1.0, 0.36, 0.08]), em(-100, [0.08, 0.5, 1.0])],
        probe: [xc + 3 * D, yc],
        lref: D,
        lname: 'D',
        uref: 1,
        inflow: { pattern: 1, spacing: sp, splitY: yc, amp: 0.28 },
        preroll: 3.0,
        init: (f) => {
          eachFace(
            f,
            () => 1,
            (_k, x, y) => 0.25 * Math.exp(-((x - xc - 1.5 * D) ** 2 + (y - yc) ** 2) / (D * D)),
          );
          streakDye(f, sp, 0.28, 1, yc);
        },
      };
    },
  },
  {
    id: 'airfoil',
    label: 'Airfoil & stall',
    description: 'NACA 0012 at α = 8° in the pressure view (Cp). Raise α past ~14° to watch the flow separate and the wing stall.',
    build: (W) => {
      const c = 0.42;
      const px = Math.min(0.62, 0.3 * W) + 0.25 * c, py = 0.52;
      const s = base();
      return {
        ...s,
        kind: 'tunnel',
        bc: { left: IN, right: OUT, bottom: SLIP, top: SLIP },
        params: { nu: 2e-4, U: 1, eps: 0, dyeDiss: 0.1, display: 'pressure', particles: true, aoa: 8 },
        shapes: [{ kind: 'airfoil', x: px, y: py, chord: c, aoa: (8 * Math.PI) / 180, t: 0.12 }],
        body: 0,
        airfoil: 0,
        probe: [px + 0.75 * c + 0.18, py - 0.06],
        lref: c,
        lname: 'c',
        uref: 1,
        inflow: { pattern: 1, spacing: 10, splitY: py, amp: 0.3 },
        preroll: 1.2,
        init: (f) => {
          eachFace(f, () => 1, () => 0);
          streakDye(f, 10, 0.3, 1, py);
        },
      };
    },
  },
  {
    id: 'kh',
    label: 'Kelvin–Helmholtz',
    description: 'A thin shear layer (ΔU = 1 m/s) is unstable: it rolls up into billows that pair and merge. Periodic in x.',
    build: (W) => {
      const s = base();
      const delta = 0.012;
      const k = Math.max(3, Math.round(W / 0.22));
      return {
        ...s,
        kind: 'kh',
        bc: { left: PER, right: PER, bottom: SLIP, top: SLIP },
        params: { nu: 1.5e-5, U: 1, eps: 0.12, dyeDiss: 0, display: 'dye', particles: false },
        lref: W / k,
        lname: 'λ',
        uref: 0.6,
        init: (f) => {
          const rnd = rand(7);
          const ph = rnd() * 6.28;
          eachFace(
            f,
            (_k, _x, y) => 0.5 * Math.tanh((y - 0.5) / delta),
            (_k, x, y) =>
              Math.exp(-(((y - 0.5) / 0.04) ** 2)) *
              (0.02 * Math.sin((2 * Math.PI * k * x) / W) + 0.008 * Math.sin((Math.PI * k * x) / W + ph) + 0.004 * (rnd() - 0.5)),
          );
          eachCell(f, (i, _x, y) => {
            const band = 0.62 + 0.38 * Math.pow(Math.sin((Math.PI * y) / 0.045), 2);
            const top: [number, number, number] = [0.16, 0.42, 1.0];
            const bot: [number, number, number] = [1.0, 0.42, 0.12];
            const m = 0.5 + 0.5 * Math.tanh((y - 0.5) / (delta * 0.6));
            const line = Math.exp(-(((y - 0.5) / 0.006) ** 2));
            for (let c = 0; c < 3; c++) f.dye[i * 4 + c] = ((top[c] * m + bot[c] * (1 - m)) * band + line * 0.9) * 0.9;
          });
        },
      };
    },
  },
  {
    id: 'rt',
    label: 'Rayleigh–Taylor',
    description: 'Heavy fluid (Δρ/ρ = 6 %) resting on light fluid: fingers of heavy fluid fall, mushroom-capped bubbles rise.',
    build: (W) => {
      const s = base();
      return {
        ...s,
        kind: 'rt',
        bc: { left: PER, right: PER, bottom: WALL, top: WALL },
        params: { nu: 1.2e-5, eps: 0.05, g: 9.81, drho: 0.06, dyeDiss: 0, display: 'dye', particles: false, cool: 0 },
        lref: 0.1,
        lname: 'λ',
        uref: 0.3,
        thermal: true,
        tempScale: 1,
        init: (f) => {
          const rnd = rand(3);
          const modes: [number, number, number][] = [];
          for (let m = 0; m < 10; m++) modes.push([Math.round(W / (0.06 + 0.25 * rnd())), 0.0025 * (0.3 + rnd()), rnd() * 6.283]);
          const eta = (x: number) => modes.reduce((a, [k, A, p]) => a + A * Math.cos((2 * Math.PI * k * x) / W + p), 0);
          eachCell(f, (i, x, y) => {
            const yi = 0.5 + eta(x);
            const sfrac = 0.5 + 0.5 * Math.tanh((y - yi) / (1.2 * f.dx));
            f.ts[i * 2 + 1] = sfrac;
            const band = 0.65 + 0.35 * Math.pow(Math.cos((Math.PI * (y - 0.5)) / 0.05), 2);
            const hv: [number, number, number] = [1.0, 0.45, 0.13];
            const lt: [number, number, number] = [0.1, 0.48, 1.0];
            for (let c = 0; c < 3; c++) f.dye[i * 4 + c] = (hv[c] * sfrac + lt[c] * (1 - sfrac)) * band * 0.85;
          });
        },
      };
    },
  },
  {
    id: 'plume',
    label: 'Smoke plume',
    description: 'A candle-like heat source drives a buoyant plume that turns turbulent. Drag the flame around; add more with the heat tool.',
    build: (W) => {
      const s = base();
      return {
        ...s,
        kind: 'plume',
        bc: { left: WALL, right: WALL, bottom: WALL, top: OUT },
        params: { nu: 1.5e-5, eps: 0.3, g: 9.81, beta: 3.4e-3, cool: 0.12, dyeDiss: 0.06, display: 'dye', particles: false },
        emitters: [heatEmitter(W / 2, 0.07, 0.014, true)],
        probe: [W / 2, 0.55],
        lref: 0.028,
        lname: 'd',
        uref: 0.5,
        thermal: true,
        tempScale: 40,
        init: () => {},
      };
    },
  },
  {
    id: 'rb',
    label: 'Rayleigh–Bénard cells',
    description: 'Fluid between a hot floor (+10 K) and a cold lid (−10 K). Above Ra ≈ 1708 convection rolls appear; here Ra ≈ 5×10⁵.',
    build: (W) => {
      const s = base();
      return {
        ...s,
        kind: 'rb',
        bc: { left: PER, right: PER, bottom: WALL, top: WALL },
        params: { nu: 9.5e-4, eps: 0, g: 9.81, beta: 3.4e-3, cool: 0, dyeDiss: 0, display: 'temperature', particles: true },
        probe: [W * 0.5, 0.5],
        lref: 1,
        lname: 'H',
        uref: 0.4,
        thermal: true,
        thermalWalls: [10, -10],
        tempScale: 10,
        init: (f) => {
          const rnd = rand(11);
          eachCell(f, (i, _x, y) => {
            f.ts[i * 2] = 10 - 20 * y + 0.6 * (rnd() - 0.5);
          });
        },
      };
    },
  },
  {
    id: 'vortex',
    label: 'Vortex-pair collision',
    description: 'Two Lamb–Oseen vortex dipoles (2-D slices of vortex rings) collide head-on, swap partners and rebound off the walls.',
    build: (W) => {
      const s = base();
      const b = 0.14, G = 0.5, a = 0.03;
      const vs: [number, number, number, [number, number, number]][] = [
        [0.27 * W, 0.5 + b / 2, G, [1.0, 0.42, 0.1]],
        [0.27 * W, 0.5 - b / 2, -G, [1.0, 0.15, 0.55]],
        [0.73 * W, 0.506 + b / 2, -G, [0.1, 0.6, 1.0]],
        [0.73 * W, 0.506 - b / 2, G, [0.35, 1.0, 0.45]],
      ];
      return {
        ...s,
        kind: 'vortex',
        bc: { left: WALL, right: WALL, bottom: WALL, top: WALL },
        params: { nu: 2e-5, eps: 0, dyeDiss: 0, display: 'vorticity', particles: false },
        probe: [W / 2, 0.5],
        lref: b,
        lname: 'b',
        uref: G / (2 * Math.PI * b),
        init: (f) => {
          const vel = (x: number, y: number, comp: 0 | 1) => {
            let s2 = 0;
            for (const [cx, cy, g] of vs) {
              const dx = x - cx, dy = y - cy;
              const r2 = dx * dx + dy * dy + 1e-12;
              const ut = (g / (2 * Math.PI * r2)) * (1 - Math.exp(-r2 / (a * a)));
              s2 += comp === 0 ? -ut * dy : ut * dx;
            }
            return s2;
          };
          eachFace(f, (_k, x, y) => vel(x, y, 0), (_k, x, y) => vel(x, y, 1));
          eachCell(f, (i, x, y) => {
            const stripe = 0.05 * (0.5 + 0.5 * Math.cos((2 * Math.PI * y) / 0.04));
            let r = stripe, g = stripe * 1.1, bb = stripe * 1.4;
            for (const [cx, cy, , col] of vs) {
              const w = 1.3 * Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (1.6 * a * a));
              r += col[0] * w;
              g += col[1] * w;
              bb += col[2] * w;
            }
            f.dye[i * 4] = r;
            f.dye[i * 4 + 1] = g;
            f.dye[i * 4 + 2] = bb;
          });
        },
      };
    },
  },
  {
    id: 'cavity',
    label: 'Lid-driven cavity',
    description: 'A square box whose lid slides at U (Re = UL/ν = 1000). Compare the centre-line profile with Ghia et al. (1982).',
    build: (W, _nx, ny) => {
      const s = base();
      const dx = 1 / ny;
      const L = 1 - 2 * dx;
      const x0 = Math.round((W - L) / 2 / dx) * dx;
      const x1 = x0 + L;
      return {
        ...s,
        kind: 'cavity',
        bc: { left: WALL, right: WALL, bottom: WALL, top: LID },
        params: { nu: 1e-3 * L, U: 1, eps: 0, dyeDiss: 0, display: 'dye', particles: true },
        shapes: [
          { kind: 'rect', x0: -0.1, y0: -0.1, x1: x0, y1: 1.1 },
          { kind: 'rect', x0: x1, y0: -0.1, x1: W + 0.1, y1: 1.1 },
        ],
        probe: [x0 + L / 2, 0.5],
        lref: L,
        lname: 'L',
        uref: 1,
        cavity: { x0, x1, y0: dx, y1: 1 - dx },
        init: (f) => {
          const cols: [number, number, number][] = [
            [1.0, 0.42, 0.1],
            [0.1, 0.55, 1.0],
            [1.0, 0.85, 0.2],
            [0.85, 0.2, 0.75],
          ];
          eachCell(f, (i, x, y) => {
            if (x < x0 || x > x1) return;
            const band = Math.floor(y / 0.0625);
            const fr = (y / 0.0625) % 1;
            const soft = Math.sin(Math.PI * fr) ** 0.6;
            const c = cols[band % 4];
            for (let k = 0; k < 3; k++) f.dye[i * 4 + k] = c[k] * soft * 0.8;
          });
        },
      };
    },
  },
  {
    id: 'ink',
    label: 'Free-play ink',
    description: 'Low-viscosity ink in a closed tank. Stir with the mouse, drop obstacles, add heat — make your own flow.',
    build: (W) => {
      const s = base();
      return {
        ...s,
        kind: 'free',
        bc: { left: WALL, right: WALL, bottom: WALL, top: WALL },
        params: { nu: 1e-5, eps: 0.35, g: 9.81, dyeDiss: 0.04, display: 'dye', particles: false },
        lref: 0.1,
        lname: 'ℓ',
        uref: 0.6,
        init: (f) => {
          const rnd = rand(42);
          const jets: { x: number; y: number; ux: number; uy: number; c: [number, number, number] }[] = [];
          for (let k = 0; k < 7; k++) {
            const a = rnd() * 6.283;
            const sp = 1.2 + 1.2 * rnd();
            jets.push({ x: 0.15 * W + 0.7 * W * rnd(), y: 0.2 + 0.6 * rnd(), ux: Math.cos(a) * sp, uy: Math.sin(a) * sp, c: hsv(k / 7 + 0.05 * rnd(), 0.85, 1) });
          }
          const R = 0.05;
          eachFace(
            f,
            (_k, x, y) => jets.reduce((acc, j) => acc + j.ux * Math.exp(-((x - j.x) ** 2 + (y - j.y) ** 2) / (R * R)), 0),
            (_k, x, y) => jets.reduce((acc, j) => acc + j.uy * Math.exp(-((x - j.x) ** 2 + (y - j.y) ** 2) / (R * R)), 0),
          );
          eachCell(f, (i, x, y) => {
            for (const j of jets) {
              const w = 1.6 * Math.exp(-((x - j.x) ** 2 + (y - j.y) ** 2) / (R * R * 0.8));
              f.dye[i * 4] += j.c[0] * w;
              f.dye[i * 4 + 1] += j.c[1] * w;
              f.dye[i * 4 + 2] += j.c[2] * w;
            }
          });
        },
      };
    },
  },
];
