/**
 * Curated experiments. Each builder fills the World and returns the view
 * rectangle, parameter overrides and preset-specific measurement data.
 */
import type { ParamValue, PresetDef } from '../../core/types';
import { SPECIES, World } from './engine';

export type Special = 'none' | 'dipole' | 'capacitor' | 'cyclotron' | 'massspec' | 'exb' | 'wires' | 'rutherford' | 'crystal' | 'gauss';

export interface PresetResult {
  view: [number, number, number, number];
  params: Record<string, ParamValue>;
  special: Special;
  /** Gauss loop control points (world) */
  gauss?: number[];
  cyclotron?: { B: number; omega: number; V0: number; R: number };
  massspec?: { B: number; v0: number; yEntry: number; Bw: number; Ew: number };
  exb?: { E: number; B: number };
  capacitor?: { sigma: number; d: number; L: number };
  hint?: string;
}

export const PRESETS: PresetDef[] = [
  { id: 'dipole', label: 'Electric dipole', description: 'Field lines flowing from +q to −q over the potential landscape; a proton fountain arcs between the poles.' },
  { id: 'quadrupole', label: 'Quadrupole', description: 'Four alternating charges: a saddle point at the centre (Earnshaw: no stable trap).' },
  { id: 'capacitor', label: 'Capacitor + CRT', description: 'Uniform field between finite plates, fringe fields at the edges; an electron beam is deflected onto a phosphor screen.' },
  { id: 'cyclotron', label: 'Cyclotron', description: 'Uniform B in the dees, RF voltage across the gap at f = qB/2πm: protons spiral outward gaining 2qV per turn.' },
  { id: 'massspec', label: 'Mass spectrometer', description: 'Wien filter (v = E/B) then a magnetic sector: neon isotopes ²⁰Ne, ²¹Ne, ²²Ne land at r = mv/qB.' },
  { id: 'exb', label: 'E×B drift', description: 'Crossed E and B: every particle drifts at v = E/B, whatever its charge or mass.' },
  { id: 'wires', label: 'Parallel wires', description: 'Two currents: B-field lines and the force per length F/L = μ₀I₁I₂/2πd. Scroll over a wire to reverse it.' },
  { id: 'rutherford', label: 'Rutherford scattering', description: 'Alpha particles on a gold nucleus (Z = 79): hyperbolic orbits, θ vs impact parameter against 2·atan(d/2b).' },
  { id: 'crystal', label: 'Coulomb crystal', description: 'Free ions in a neutralising background, laser-cooled until they freeze into a crystal of shells.' },
  { id: 'gauss', label: "Gauss's law", description: 'Drag the loop handles: the flux depends only on the enclosed charge, Φ = Q_enc/ε₀.' },
];

/** parameter values every preset starts from */
export const BASE_PARAMS: Record<string, ParamValue> = {
  showMap: true,
  mapMode: 'V',
  showContours: true,
  contours: 12,
  showLines: true,
  lineDensity: 3,
  flow: true,
  showVectors: false,
  showB: true,
  showForces: true,
  extE: 0,
  extAngle: 0,
  extBz: 0,
  softening: 0.15,
  cooling: 0,
  placeFree: false,
  qPlace: 5,
  species: 'proton',
  slingScale: 3,
  timeScale: 1,
  trail: 800,
};

export function buildPreset(id: string, w: World): PresetResult {
  w.clear();
  w.bound = 160;
  w.maxParticles = 320;
  const base = (): PresetResult => ({ view: [-12, -7.5, 12, 7.5], params: {}, special: 'none' });
  switch (id) {
    case 'quadrupole': {
      const r = base();
      r.special = 'none';
      const a = 2.8;
      w.addCharge(a, a, 6);
      w.addCharge(-a, a, -6);
      w.addCharge(-a, -a, 6);
      w.addCharge(a, -a, -6);
      r.params = { contours: 14, lineDensity: 3.5 };
      r.hint = 'Launch a proton (sling tool) through the saddle point.';
      return r;
    }
    case 'capacitor': {
      const r = base();
      r.special = 'capacitor';
      const sigma = 0.8, d = 3, L = 12;
      w.addStrip(-L / 2, d / 2, L / 2, d / 2, sigma);
      w.addStrip(-L / 2, -d / 2, L / 2, -d / 2, -sigma);
      w.addEmitter({ x: -12, y: 0, dir: 0, species: ['electron'], weights: [1], U: 300, dU: 0.004, spread: 0.03, angle: 0.0015, offset: 0.4, rate: 900, label: 'electron gun · 300 V' });
      w.addBarrier(12.5, -6, 12.5, 6, 'screen', 'phosphor screen');
      w.trailCap = 900;
      r.view = [-13.2, -6.8, 13.2, 6.8];
      r.params = { species: 'electron', slingScale: 25, timeScale: 0.006, lineDensity: 2.5, contours: 14, trail: 900 };
      r.capacitor = { sigma, d, L };
      r.hint = 'Electrons are fast: time runs 0.006× here. Try adding a Bz field to cancel the deflection.';
      return r;
    }
    case 'cyclotron': {
      const r = base();
      r.special = 'cyclotron';
      const B = 2, R = 9.5, g = 0.7, E0 = 14;
      const omega = (SPECIES.proton.q * B) / SPECIES.proton.m;
      w.addRegion({ shape: 'circle', x0: 0, y0: 0, x1: R, y1: 0, ex: 0, ey: 0, bz: B, omega: 0, phase: 0, style: 'dees', label: `B = ${B} T ⊙` });
      w.addRegion({ shape: 'rect', x0: -g / 2, y0: -R, x1: g / 2, y1: R, ex: E0, ey: 0, bz: 0, omega, phase: 0, style: 'gap', label: 'RF gap' });
      w.addEmitter({ x: 0, y: 0, dir: 0, species: ['proton'], weights: [1], U: 0.01, phaseLock: { omega, phase: 0 }, rate: 0, label: 'ion source', visible: false });
      w.trailCap = 3200;
      r.view = [-11.5, -10.6, 11.5, 10.6];
      r.params = { showLines: false, showMap: false, showContours: false, timeScale: 3, trail: 3200, species: 'proton', slingScale: 1 };
      r.cyclotron = { B, omega, V0: E0 * g, R };
      r.hint = 'Launch an alpha or change Bz: off resonance the particle stops gaining energy.';
      return r;
    }
    case 'massspec': {
      const r = base();
      r.special = 'massspec';
      const v0 = 3, Bw = 8, Ew = v0 * Bw, Bs = 12, yE = 4;
      w.addEmitter({
        x: -13.2, y: yE, dir: 0, species: ['ne20', 'ne21', 'ne22'], weights: [0.9048, 0.0027, 0.0925],
        U: 100, dU: 0.3, spread: 0.06, angle: 0.004, offset: 0.3, rate: 14, label: 'Ne⁺ source · 100 V ± 30 %',
      });
      // collimator
      w.addBarrier(-12, yE + 0.1, -12, yE + 1.5);
      w.addBarrier(-12, yE - 0.1, -12, yE - 1.5);
      // Wien filter
      w.addRegion({ shape: 'rect', x0: -11, y0: yE - 0.8, x1: -4, y1: yE + 0.8, ex: 0, ey: Ew, bz: Bw, omega: 0, phase: 0, style: 'wien', label: `Wien filter  E = ${Ew} V/u, B = ${Bw} T` });
      w.addBarrier(-11, yE + 0.8, -4, yE + 0.8);
      w.addBarrier(-11, yE - 0.8, -4, yE - 0.8);
      // exit slit
      w.addBarrier(-3.5, yE + 0.1, -3.5, yE + 1.5);
      w.addBarrier(-3.5, yE - 0.1, -3.5, yE - 1.5);
      // magnetic sector
      w.addRegion({ shape: 'rect', x0: -2, y0: -9.6, x1: 13, y1: 6.5, ex: 0, ey: 0, bz: Bs, omega: 0, phase: 0, style: 'magnet', label: `magnetic sector  B′ = ${Bs} T` });
      w.addBarrier(-2.1, yE - 0.5, -2.1, -9.4, 'detector', 'detector plate');
      w.trailCap = 1200;
      r.view = [-14, -9.8, 10.5, 7];
      r.params = { showLines: false, showMap: false, showContours: false, timeScale: 2.5, species: 'ne20', slingScale: 6, trail: 1200 };
      r.massspec = { B: Bs, v0, yEntry: yE, Bw, Ew };
      return r;
    }
    case 'exb': {
      const r = base();
      r.special = 'exb';
      const E = 4, B = 2, vd = E / B;
      w.addEmitter({
        x: -10.5, y: 0, dir: 0, species: ['proton'], weights: [1], U: 0, rate: 0, period: 13, label: '', visible: false,
        burst: [
          { sp: 'electron', dx: 0, dy: 6.6, vx: 0, vy: 0 },
          { sp: 'positron', dx: 0, dy: 5.8, vx: 0, vy: 0 },
          { sp: 'proton', dx: 0, dy: 2.8, vx: 0, vy: 0 },
          { sp: 'proton', dx: 0, dy: 2.0, vx: vd, vy: 0 },
          { sp: 'proton', dx: 0, dy: 1.2, vx: 2 * vd, vy: 0 },
          { sp: 'proton', dx: 0, dy: -5.0, vx: -vd, vy: 0 },
          { sp: 'alpha', dx: 0, dy: -6.0, vx: 1.5 * vd, vy: 0 },
        ],
      });
      w.trailCap = 1600;
      r.view = [-12, -8.6, 12, 7.4];
      r.params = { extE: E, extAngle: 90, extBz: B, lineDensity: 2, contours: 10, showLines: false, showVectors: true, trail: 1600, timeScale: 1.5 };
      r.exb = { E, B };
      r.hint = 'Electrons, positrons, protons and alphas all drift right at E/B = 2 u/s.';
      return r;
    }
    case 'wires': {
      const r = base();
      r.special = 'wires';
      w.addWire(-3, 0, 10);
      w.addWire(3, 0, 10);
      r.params = { mapMode: 'B', showLines: false, lineDensity: 3 };
      r.hint = 'Scroll over a wire (select tool) to change or reverse its current.';
      return r;
    }
    case 'rutherford': {
      const r = base();
      r.special = 'rutherford';
      const Au = w.addCharge(3, 0, 79, { label: '¹⁹⁷Au nucleus' });
      w.scatter = { target: Au, R: 12, records: [] };
      w.addEmitter({ x: -12.2, y: 0, dir: 0, species: ['alpha'], weights: [1], U: 60, spread: 4.5, rate: 5, offset: 0, track: true, label: 'α source · 60 V' });
      w.bound = 40;
      w.maxParticles = 220;
      w.trailCap = 700;
      w.testSoft = 0.005;
      r.view = [-13, -8, 13, 8];
      r.params = { species: 'alpha', lineDensity: 0.9, contours: 14, trail: 700, timeScale: 1.5, slingScale: 3 };
      return r;
    }
    case 'crystal': {
      const r = base();
      r.special = 'crystal';
      w.addDisc(0, 0, 7.5, -0.05);
      const N = 37;
      for (let i = 0; i < N; i++) {
        const a = w.rand() * Math.PI * 2, rr = 5.5 * Math.sqrt(w.rand());
        w.addCharge(rr * Math.cos(a), rr * Math.sin(a), 1, { fixed: false, m: 1, vx: w.gauss() * 1.6, vy: w.gauss() * 1.6 });
      }
      r.view = [-9.5, -7, 9.5, 7];
      r.params = { showLines: false, softening: 0.08, cooling: 0.6, placeFree: true, qPlace: 1, contours: 16, showForces: false };
      r.hint = 'Set cooling to 0 to melt the crystal; drop extra ions with the + tool.';
      return r;
    }
    case 'gauss': {
      const r = base();
      r.special = 'gauss';
      w.addCharge(-1.8, 1.0, 4);
      w.addCharge(1.7, -1.2, -2);
      w.addCharge(7.6, 2.6, 3);
      const g: number[] = [];
      const N = 12;
      for (let i = 0; i < N; i++) {
        const a = (i / N) * Math.PI * 2;
        const wob = 1 + 0.12 * Math.sin(3 * a + 0.7);
        g.push(4.7 * wob * Math.cos(a) - 0.1, 3.7 * wob * Math.sin(a));
      }
      r.gauss = g;
      r.params = { lineDensity: 3, contours: 12, showForces: false };
      r.hint = 'Drag the loop handles or drag a charge across the loop.';
      return r;
    }
    case 'dipole':
    default: {
      const r = base();
      r.special = 'dipole';
      w.addCharge(-3.2, 0, 8);
      w.addCharge(3.2, 0, -8);
      w.addEmitter({ x: -3.2, y: 0, dir: 0, species: ['proton'], weights: [1], U: 0.4, angle: Math.PI, offset: 0.62, rate: 1.4, label: 'proton fountain', visible: false });
      w.trailCap = 900;
      r.params = { lineDensity: 3, contours: 14, trail: 900, timeScale: 1 };
      return r;
    }
  }
}
