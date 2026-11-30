/**
 * Thermodynamics lab — curated experiments.
 */
import type { DoorMode, ThermostatKind } from './engine';

export type PlotKind = 'H' | 'PV' | 'TA' | 'mix' | 'profile' | 'msd' | 'baro' | 'caloric' | 'demon' | 'graham';
export type ColorMode = 'speed' | 'species' | 'ke' | 'order';
export type Program = 'hold' | 'cool' | 'heat' | 'cycle';

export interface PresetCfg {
  id: string;
  label: string;
  description: string;
  model: 'hd' | 'lj';
  N: number;
  radius: number;
  eps: number;
  gravity: number;
  thermostat: ThermostatKind;
  T: number;
  tauT: number;
  program: Program;
  piston: 'off' | 'free' | 'cycle';
  pmass: number;
  pext: number;
  period: number;
  cycleMinFrac: number;
  thermL: boolean;
  TL: number;
  thermR: boolean;
  TR: number;
  partition: boolean;
  hole: number;
  door: DoorMode;
  color: ColorMode;
  trail: boolean;
  glow: number;
  speed: number;
  W: number;
  H: number;
  /** species masses */
  masses: number[];
  /** population fractions per species */
  fractions: number[];
  /** 'mb' Maxwellian everywhere · 'equal' same speed · 'split' species 0 left / 1 right · 'left' everything in the left chamber */
  init: 'mb' | 'equal' | 'split' | 'left';
  plot: PlotKind;
  brownian?: { R: number; M: number };
  /** lift the partition at this sim time (τ) */
  liftAt?: number;
  /** temperature that maps to the middle of the speed colormap */
  colorT?: number;
  progLo?: number;
  progHi?: number;
  progRamp?: number;
  progHold?: number;
}

const BASE: Omit<PresetCfg, 'id' | 'label' | 'description'> = {
  model: 'hd',
  N: 800,
  radius: 0.4,
  eps: 1,
  gravity: 0,
  thermostat: 'off',
  T: 1,
  tauT: 2,
  program: 'hold',
  piston: 'off',
  pmass: 60,
  pext: 0.05,
  period: 600,
  cycleMinFrac: 0.25,
  thermL: false,
  TL: 2,
  thermR: false,
  TR: 0.5,
  partition: false,
  hole: 4,
  door: 'open',
  color: 'speed',
  trail: false,
  glow: 0.55,
  speed: 8,
  W: 110,
  H: 62,
  masses: [1],
  fractions: [1],
  init: 'mb',
  plot: 'H',
};

const P = (o: Partial<PresetCfg> & Pick<PresetCfg, 'id' | 'label' | 'description'>): PresetCfg => ({ ...BASE, ...o });

export const PRESETS: PresetCfg[] = [
  P({
    id: 'hthm',
    label: 'Approach to equilibrium',
    description: '2400 disks start with identical speeds. Collisions spread them into the Maxwell–Boltzmann law while Boltzmann’s H falls — the arrow of time, live.',
    N: 2400,
    radius: 0.35,
    W: 120,
    H: 66,
    init: 'equal',
    speed: 1.6,
    plot: 'H',
    trail: true,
    glow: 0.6,
  }),
  P({
    id: 'ideal',
    label: 'Ideal gas law',
    description: 'A motor-driven piston slowly sweeps the area of a thermostatted dilute gas: the isotherm P = NkT/A, with Z = PA/NkT ≈ 1.',
    N: 500,
    radius: 0.4,
    thermostat: 'berendsen',
    tauT: 1.5,
    piston: 'cycle',
    period: 260,
    cycleMinFrac: 0.3,
    speed: 14,
    plot: 'PV',
  }),
  P({
    id: 'adiabatic',
    label: 'Adiabatic compression',
    description: 'No heat bath: the piston does work on the gas and T rises. In 2D γ = 2, so T·A stays constant (corrected for the disks’ excluded area).',
    N: 400,
    radius: 0.3,
    piston: 'cycle',
    period: 1600,
    cycleMinFrac: 0.24,
    speed: 30,
    plot: 'TA',
    colorT: 1.6,
  }),
  P({
    id: 'mixing',
    label: 'Mixing of two gases',
    description: 'Two identical-mass gases are held apart; the partition lifts and they interdiffuse irreversibly. The coarse-grained mixing entropy climbs to Nk ln 2.',
    N: 1600,
    radius: 0.4,
    masses: [1, 1],
    fractions: [0.5, 0.5],
    init: 'split',
    partition: true,
    hole: 0,
    door: 'closed',
    liftAt: 2,
    color: 'species',
    speed: 6,
    plot: 'mix',
    glow: 0.45,
  }),
  P({
    id: 'conduction',
    label: 'Heat conduction',
    description: 'A hot wall (left) and a cold wall (right) re-emit molecules thermally. A steady heat current flows and a temperature profile forms; the gas is denser where it is cold.',
    N: 1300,
    radius: 0.4,
    W: 120,
    H: 50,
    thermL: true,
    TL: 4,
    thermR: true,
    TR: 0.3,
    T: 1.5,
    speed: 8,
    plot: 'profile',
    colorT: 1.4,
  }),
  P({
    id: 'brownian',
    label: 'Brownian motion',
    description: 'A heavy disk (M = 15m) is kicked around by 1400 invisible-scale collisions. Its mean-squared displacement turns from ballistic to diffusive, ⟨Δr²⟩ → 4Dt.',
    N: 1400,
    radius: 0.35,
    W: 90,
    H: 56,
    brownian: { R: 3.2, M: 15 },
    trail: true,
    speed: 10,
    plot: 'msd',
    glow: 0.4,
  }),
  P({
    id: 'baro',
    label: 'Barometric atmosphere',
    description: 'Gravity on a thermostatted two-component gas: each species thins out as exp(−mgh/kT); the heavy one (m = 4) hugs the floor with a 4× shorter scale height.',
    N: 650,
    radius: 0.3,
    W: 90,
    H: 80,
    gravity: 0.04,
    masses: [1, 4],
    fractions: [0.62, 0.38],
    thermostat: 'berendsen',
    tauT: 4,
    color: 'species',
    speed: 14,
    plot: 'baro',
  }),
  P({
    id: 'phases',
    label: 'Lennard-Jones phases',
    description: 'Thermostatted LJ fluid under weak gravity. A slow temperature program condenses gas → liquid → hexagonal crystal and back (colour = bond order ψ₆). Note the latent heat in the caloric curve.',
    model: 'lj',
    N: 900,
    W: 64,
    H: 42,
    gravity: 0.02,
    thermostat: 'berendsen',
    tauT: 1,
    T: 1.1,
    program: 'cycle',
    progLo: 0.12,
    progHi: 1.1,
    progRamp: 240,
    progHold: 50,
    color: 'order',
    speed: 6,
    plot: 'caloric',
    glow: 0.35,
  }),
  P({
    id: 'demon',
    label: 'Maxwell’s demon',
    description: 'A trapdoor lets only fast molecules pass left→right and slow ones right→left. Without any work, one side heats and the other cools — the paradox that links entropy to information.',
    N: 1000,
    radius: 0.35,
    W: 120,
    H: 60,
    partition: true,
    hole: 5,
    door: 'demon',
    speed: 10,
    plot: 'demon',
  }),
  P({
    id: 'graham',
    label: 'Effusion · Graham’s law',
    description: 'Light (m = 1) and heavy (m = 4) molecules leak through a small hole into vacuum. The light gas escapes √(4/1) = 2× faster.',
    N: 240,
    radius: 0.25,
    W: 60,
    H: 40,
    masses: [1, 4],
    fractions: [0.5, 0.5],
    init: 'left',
    partition: true,
    hole: 3,
    door: 'open',
    color: 'species',
    speed: 40,
    plot: 'graham',
  }),
];
