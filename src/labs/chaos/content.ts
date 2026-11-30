/** Static content of the chaos lab: parameters, presets, governing laws and the about text. */
import type { EquationDef, ParamDef, ParamValue } from '../../core/types';

const S = 'System', P = 'Physics', X = 'Experiment', D = 'Display';

export const ALWAYS_VISIBLE = ['system', 'trails', 'trailLen', 'inset', 'clear'];

export const PARAMS: ParamDef[] = [
  {
    type: 'select', key: 'system', label: 'Dynamical system', group: S, value: 'double',
    options: [
      { value: 'double', label: 'Double pendulum' },
      { value: 'butterfly', label: 'Butterfly effect (N double pendulums)' },
      { value: 'driven', label: 'Driven damped pendulum' },
      { value: 'wave', label: 'Pendulum wave' },
      { value: 'coupled', label: 'Coupled pendulums / chain' },
      { value: 'resonance', label: 'Driven oscillator & resonance' },
      { value: 'kapitza', label: 'Kapitza inverted pendulum' },
      { value: 'elastic', label: 'Elastic (spring) pendulum' },
      { value: 'lorenz', label: 'Lorenz / Rössler attractor' },
    ],
  },
  // ─────────────── physics
  { type: 'range', key: 'g', label: 'Gravity g', group: P, min: 0, max: 25, step: 0.01, value: 9.81, unit: 'm/s²', help: 'Gravitational acceleration (Earth 9.81, Moon 1.62, Jupiter 24.8).' },
  { type: 'range', key: 'm1', label: 'Mass m₁ (upper)', group: P, min: 0.1, max: 10, value: 1, unit: 'kg', scale: 'log' },
  { type: 'range', key: 'm2', label: 'Mass m₂ (lower)', group: P, min: 0.1, max: 10, value: 1, unit: 'kg', scale: 'log' },
  { type: 'range', key: 'L1', label: 'Length L₁', group: P, min: 0.2, max: 2, step: 0.01, value: 1, unit: 'm' },
  { type: 'range', key: 'L2', label: 'Length L₂', group: P, min: 0.2, max: 2, step: 0.01, value: 1, unit: 'm' },
  { type: 'range', key: 'damp', label: 'Joint friction b', group: P, min: 0, max: 0.5, step: 0.001, value: 0, unit: 'N·m·s', help: 'Viscous friction torque −b·(relative angular velocity) at each joint. 0 = conservative.' },

  { type: 'range', key: 'gamma', label: 'Damping γ', group: P, min: 0, max: 2, step: 0.005, value: 0.5, unit: 's⁻¹' },
  { type: 'range', key: 'w0', label: 'Natural frequency ω₀', group: P, min: 0.2, max: 4, step: 0.01, value: 1, unit: 'rad/s', help: 'ω₀ = √(g/L). The pendulum is drawn in units of L.' },
  { type: 'range', key: 'A', label: 'Drive amplitude A', group: P, min: 0, max: 2.5, step: 0.001, value: 1.5, unit: 'rad/s²', digits: 3, help: 'Strength of the periodic torque per unit moment of inertia.' },
  { type: 'range', key: 'wd', label: 'Drive frequency ω_d', group: P, min: 0.1, max: 3, step: 0.001, value: 0.6667, unit: 'rad/s', digits: 4 },

  { type: 'range', key: 'npend', label: 'Pendulums', group: P, min: 15, max: 24, step: 1, value: 15, help: 'Applied on reset.' },
  { type: 'range', key: 'cycles', label: 'Swings of the longest in Γ', group: P, min: 30, max: 70, step: 1, value: 51, help: 'Pendulum n completes (K + n) swings in the realignment time Γ. Applied on reset.' },
  { type: 'range', key: 'Gamma', label: 'Realignment time Γ', group: P, min: 20, max: 120, step: 1, value: 60, unit: 's', help: 'Applied on reset.' },

  { type: 'range', key: 'ncoup', label: 'Pendulums N', group: P, min: 2, max: 24, step: 1, value: 2, help: 'Applied on reset.' },
  { type: 'range', key: 'mc', label: 'Bob mass m', group: P, min: 0.1, max: 5, value: 1, unit: 'kg', scale: 'log' },
  { type: 'range', key: 'Lc', label: 'Length L', group: P, min: 0.3, max: 2, step: 0.01, value: 1, unit: 'm' },
  { type: 'range', key: 'kc', label: 'Coupling spring k', group: P, min: 0.05, max: 50, value: 1, unit: 'N/m', scale: 'log' },
  { type: 'range', key: 'dampc', label: 'Damping b', group: P, min: 0, max: 0.2, step: 0.001, value: 0, unit: 'N·m·s' },

  { type: 'range', key: 'rm', label: 'Mass m', group: P, min: 0.1, max: 5, value: 1, unit: 'kg', scale: 'log' },
  { type: 'range', key: 'rk', label: 'Spring k', group: P, min: 2, max: 200, value: 39.5, unit: 'N/m', scale: 'log' },
  { type: 'range', key: 'rc', label: 'Damping c', group: P, min: 0.02, max: 10, value: 0.4, unit: 'N·s/m', scale: 'log', help: 'Q = √(km)/c' },
  { type: 'range', key: 'F0', label: 'Drive force F₀', group: P, min: 0.05, max: 10, value: 0.5, unit: 'N', scale: 'log' },
  { type: 'range', key: 'duff', label: 'Duffing stiffness k₃', group: P, min: 0, max: 400, step: 1, value: 0, unit: 'N/m³', help: 'Cubic hardening spring F = −kx − k₃x³: bends the resonance peak and creates hysteresis/jumps.' },

  { type: 'range', key: 'kL', label: 'Rod length L', group: P, min: 0.05, max: 1, step: 0.005, value: 0.3, unit: 'm' },
  { type: 'range', key: 'ka', label: 'Pivot amplitude a', group: P, min: 0.002, max: 0.08, value: 0.02, unit: 'm', scale: 'log' },
  { type: 'range', key: 'kf', label: 'Pivot frequency f', group: P, min: 2, max: 150, value: 40, unit: 'Hz', scale: 'log' },
  { type: 'range', key: 'kdamp', label: 'Damping b', group: P, min: 0, max: 2, step: 0.01, value: 0.15, unit: 's⁻¹' },

  { type: 'range', key: 'em', label: 'Mass m', group: P, min: 0.1, max: 5, value: 1, unit: 'kg', scale: 'log' },
  { type: 'range', key: 'ek', label: 'Spring k', group: P, min: 2, max: 400, value: 29.43, unit: 'N/m', scale: 'log' },
  { type: 'range', key: 'eL0', label: 'Natural length L₀', group: P, min: 0.3, max: 2, step: 0.01, value: 1, unit: 'm' },
  { type: 'range', key: 'edamp', label: 'Damping c', group: P, min: 0, max: 1, step: 0.005, value: 0, unit: 'kg/s' },

  {
    type: 'select', key: 'attr', label: 'Flow', group: P, value: 'lorenz',
    options: [
      { value: 'lorenz', label: 'Lorenz (1963)' },
      { value: 'rossler', label: 'Rössler (1976)' },
    ],
  },
  { type: 'range', key: 'sigma', label: 'σ (Prandtl)', group: P, min: 0.5, max: 30, step: 0.1, value: 10 },
  { type: 'range', key: 'rho', label: 'ρ (Rayleigh)', group: P, min: 0.1, max: 120, step: 0.1, value: 28, help: 'ρ < 1: rest; 1 < ρ < 24.74: steady convection (fixed points C±); ρ = 28: chaos.' },
  { type: 'range', key: 'beta', label: 'β (aspect)', group: P, min: 0.1, max: 6, step: 0.01, value: 2.667, digits: 3 },
  { type: 'range', key: 'ra', label: 'a', group: P, min: 0.01, max: 0.4, step: 0.005, value: 0.2 },
  { type: 'range', key: 'rb', label: 'b', group: P, min: 0.01, max: 2, step: 0.01, value: 0.2 },
  { type: 'range', key: 'rcc', label: 'c', group: P, min: 1, max: 18, step: 0.1, value: 5.7, help: 'c = 2.5 period-1, 3.5 period-2, 4 period-4, 5.7 chaos.' },

  // ─────────────── experiment
  {
    type: 'select', key: 'integrator', label: 'Integrator', group: X, value: 'gl4',
    help: 'Gauss–Legendre 4 is implicit and symplectic (energy error stays bounded); RK4 drifts slowly; explicit Euler gains energy and blows up.',
    options: [
      { value: 'gl4', label: 'Gauss–Legendre 4 (symplectic)' },
      { value: 'rk4', label: 'Runge–Kutta 4' },
      { value: 'euler', label: 'Explicit Euler (unstable!)' },
    ],
  },
  { type: 'range', key: 'th1', label: 'Initial θ₁', group: X, min: -180, max: 180, step: 0.5, value: 125, unit: '°', help: 'Applied on reset (R).' },
  { type: 'range', key: 'th2', label: 'Initial θ₂', group: X, min: -180, max: 180, step: 0.5, value: 160, unit: '°', help: 'Applied on reset (R).' },
  { type: 'range', key: 'count', label: 'Pendulums N', group: X, min: 100, max: 1000, step: 50, value: 500, help: 'Applied on reset.' },
  { type: 'range', key: 'delta', label: 'Initial spread δθ₁', group: X, min: 1e-12, max: 1e-3, value: 1e-9, unit: 'rad', scale: 'log', help: 'Angle difference between neighbouring pendulums. Applied on reset.' },

  {
    type: 'select', key: 'dview', label: 'Phase-space view', group: X, value: 'poincare',
    options: [
      { value: 'poincare', label: 'Poincaré section + live cloud' },
      { value: 'phase', label: 'Phase portrait (θ, ω)' },
      { value: 'bifurcation', label: 'Bifurcation diagram (sweep A)' },
    ],
  },
  { type: 'range', key: 'secphase', label: 'Section phase ω_d t mod 2π', group: X, min: 0, max: 360, step: 1, value: 0, unit: '°', help: 'Strobe phase of the Poincaré section. Slide it to watch the attractor stretch and fold.' },
  { type: 'range', key: 'ens', label: 'Ensemble size', group: X, min: 100, max: 3000, step: 50, value: 1000, help: 'Number of shadow pendulums forming the live attractor cloud. Applied on reset.' },
  { type: 'range', key: 'Amin', label: 'Sweep A from', group: X, min: 0.5, max: 2.5, step: 0.005, value: 1.0, unit: 'rad/s²', digits: 3 },
  { type: 'range', key: 'Amax', label: 'Sweep A to', group: X, min: 0.5, max: 2.5, step: 0.005, value: 1.5, unit: 'rad/s²', digits: 3 },
  { type: 'button', key: 'rebif', label: 'Recompute bifurcation diagram', group: X },

  { type: 'range', key: 'amp', label: 'Release amplitude θ₀', group: X, min: 1, max: 60, step: 0.5, value: 15, unit: '°' },
  {
    type: 'select', key: 'dyn', label: 'Dynamics', group: X, value: 'exact',
    options: [
      { value: 'exact', label: 'Exact  θ̈ = −(g/L) sin θ' },
      { value: 'linear', label: 'Small-angle  θ̈ = −(g/L) θ' },
    ],
  },
  {
    type: 'select', key: 'design', label: 'Length design', group: X, value: 'corrected',
    help: 'Small-angle: L = g(T/2π)². Corrected: L chosen with the exact large-amplitude period so the pattern realigns perfectly at θ₀.',
    options: [
      { value: 'corrected', label: 'Amplitude-corrected (AGM)' },
      { value: 'small', label: 'Small-angle formula' },
    ],
  },

  { type: 'range', key: 'mode', label: 'Normal mode n', group: X, min: 1, max: 24, step: 1, value: 2, help: 'Mode 1 = all in phase; mode N = neighbours in anti-phase.' },
  { type: 'button', key: 'excite', label: 'Excite mode n', group: X },
  { type: 'button', key: 'pluck', label: 'Pluck the first pendulum', group: X },

  { type: 'range', key: 'wdr', label: 'Drive frequency ω', group: X, min: 0.5, max: 25, step: 0.01, value: 5.9, unit: 'rad/s' },
  { type: 'toggle', key: 'sweep', label: 'Sweep drive frequency up & down', group: X, value: false },

  { type: 'range', key: 'ktilt', label: 'Initial tilt from upright', group: X, min: 0, max: 90, step: 0.5, value: 20, unit: '°', help: 'Applied on reset.' },
  { type: 'button', key: 'flip', label: 'Flip pendulum upright', group: X },

  { type: 'range', key: 'eth0', label: 'Initial angle', group: X, min: 0, max: 90, step: 0.5, value: 12, unit: '°', help: 'Applied on reset.' },
  { type: 'range', key: 'estretch', label: 'Initial extra stretch', group: X, min: -0.2, max: 0.4, step: 0.005, value: 0.01, unit: 'm', help: 'Applied on reset.' },
  { type: 'button', key: 'tune', label: 'Tune k for 2 : 1 resonance', group: X },

  { type: 'range', key: 'ntraj', label: 'Trajectories', group: X, min: 1, max: 300, step: 1, value: 40, help: 'Applied on reset.' },
  { type: 'range', key: 'rate', label: 'Flow rate', group: X, min: 0.05, max: 3, value: 0.6, unit: 't/s', scale: 'log', help: 'Model time units per second (on top of the transport speed).' },
  { type: 'toggle', key: 'autorot', label: 'Auto-rotate view', group: X, value: true },

  // ─────────────── display
  { type: 'toggle', key: 'trails', label: 'Motion trails', group: D, value: true },
  { type: 'range', key: 'trailLen', label: 'Trail length', group: D, min: 0.5, max: 30, step: 0.5, value: 7, unit: 's' },
  { type: 'toggle', key: 'inset', label: 'In-canvas phase-space panel', group: D, value: true },
  { type: 'button', key: 'clear', label: 'Clear trails (C)', group: D },
];

export interface PresetSpec {
  id: string;
  label: string;
  description: string;
  system: string;
  params: Record<string, ParamValue>;
}

export const PRESETS: PresetSpec[] = [
  {
    id: 'double', label: 'Double pendulum', system: 'double',
    description: 'Exact Lagrangian dynamics, symplectic integrator, rainbow trace of the tip.',
    params: { th1: 125, th2: 160, trailLen: 7 },
  },
  {
    id: 'butterfly', label: 'Butterfly effect', system: 'butterfly',
    description: '500 double pendulums 10⁻⁹ rad apart — identical for 10 s, then chaos fans them out.',
    params: { count: 500, delta: 1e-9, th1: 130, th2: 150, trailLen: 1.5 },
  },
  {
    id: 'wave', label: 'Pendulum wave', system: 'wave',
    description: '15 pendulums whose periods realign after exactly 60 s: snakes, braids and chaos-looking order.',
    params: { npend: 15, cycles: 51, Gamma: 60, amp: 15, dyn: 'exact', design: 'corrected', trailLen: 2 },
  },
  {
    id: 'attractor', label: 'Strange attractor', system: 'driven',
    description: 'Driven pendulum, γ = 0.5, A = 1.5, ω_d = 2/3: a fractal Poincaré section that stretches and folds.',
    params: { gamma: 0.5, w0: 1, A: 1.5, wd: 0.6667, dview: 'poincare', trailLen: 6 },
  },
  {
    id: 'bifurcation', label: 'Period doubling', system: 'driven',
    description: 'Bifurcation diagram ω(A) computed live: period 1 → 2 → 4 → chaos with periodic windows.',
    params: { gamma: 0.5, w0: 1, A: 1.07, wd: 0.6667, dview: 'bifurcation', Amin: 1.0, Amax: 1.5, trailLen: 6 },
  },
  {
    id: 'beats', label: 'Coupled pendulums', system: 'coupled',
    description: 'Two pendulums joined by a weak spring: energy sloshes back and forth (beats).',
    params: { ncoup: 2, kc: 1, Lc: 1, mc: 1, trailLen: 3 },
  },
  {
    id: 'resonance', label: 'Resonance curve', system: 'resonance',
    description: 'A bank of 160 driven oscillators traces A(ω) live against the Lorentzian; Q ≈ 16.',
    params: { rm: 1, rk: 39.5, rc: 0.4, F0: 0.5, wdr: 5.9, sweep: false, trailLen: 4 },
  },
  {
    id: 'kapitza', label: 'Kapitza pendulum', system: 'kapitza',
    description: 'An inverted pendulum held upright by a 40 Hz vibrating pivot (a²Ω² > 2gL).',
    params: { kL: 0.3, ka: 0.02, kf: 40, kdamp: 0.15, ktilt: 20, trailLen: 3 },
  },
  {
    id: 'elastic', label: 'Elastic pendulum', system: 'elastic',
    description: 'Spring pendulum tuned to 2 : 1 internal resonance — swing and bounce trade energy.',
    params: { em: 1, ek: 29.43, eL0: 1, eth0: 12, estretch: 0.01, trailLen: 12 },
  },
  {
    id: 'lorenz', label: 'Lorenz butterfly', system: 'lorenz',
    description: '40 trajectories born 10⁻⁵ apart on the Lorenz attractor (σ = 10, ρ = 28, β = 8/3).',
    params: { attr: 'lorenz', sigma: 10, rho: 28, beta: 2.667, ntraj: 40, rate: 0.6, trailLen: 7 },
  },
];

export const EQUATIONS: EquationDef[] = [
  {
    name: 'Double pendulum Lagrangian',
    tex: '\\mathcal L = \\tfrac12(m_1{+}m_2)L_1^2\\dot\\theta_1^2 + \\tfrac12 m_2L_2^2\\dot\\theta_2^2 + m_2L_1L_2\\dot\\theta_1\\dot\\theta_2\\cos(\\theta_1{-}\\theta_2) + (m_1{+}m_2)gL_1\\cos\\theta_1 + m_2gL_2\\cos\\theta_2',
    caption: 'The Euler–Lagrange equations give a 2×2 linear system M(θ)θ̈ = f(θ, θ̇) which is solved exactly at every stage of the integrator.',
  },
  {
    name: 'Largest Lyapunov exponent',
    tex: '\\lambda_1 = \\lim_{t\\to\\infty}\\frac1t\\ln\\frac{\\lVert\\delta\\mathbf x(t)\\rVert}{\\lVert\\delta\\mathbf x(0)\\rVert}',
    caption: 'Nearby states separate like e^{λt}. Prediction is lost after the Lyapunov horizon t* ≈ ln(Δ/δ₀)/λ — only logarithmically longer for a million-fold better measurement.',
  },
  {
    name: 'Driven damped pendulum',
    tex: '\\ddot\\theta + \\gamma\\dot\\theta + \\omega_0^2\\sin\\theta = A\\cos\\omega_d t',
    caption: 'Three-dimensional phase space (θ, ω, ω_d t) allows chaos. Strobing once per drive period gives the Poincaré map, whose attractor is a fractal.',
  },
  {
    name: 'Large-amplitude period',
    tex: 'T = \\frac{2\\pi\\sqrt{L/g}}{\\operatorname{AGM}\\!\\left(1, \\cos\\frac{\\theta_0}{2}\\right)} \\approx 2\\pi\\sqrt{\\frac Lg}\\left(1 + \\frac{\\theta_0^2}{16} + \\dots\\right)',
    caption: 'Exact period of a simple pendulum via the arithmetic–geometric mean (complete elliptic integral). Used to design the pendulum wave.',
  },
  {
    name: 'Resonance',
    tex: 'A(\\omega) = \\frac{F_0/m}{\\sqrt{(\\omega_0^2-\\omega^2)^2 + (\\gamma\\omega)^2}},\\quad \\tan\\delta = \\frac{\\gamma\\omega}{\\omega_0^2-\\omega^2},\\quad Q = \\frac{\\omega_0}{\\gamma}',
    caption: 'Steady-state response of a driven damped oscillator (γ = c/m). The width of the peak is ω₀/Q; the phase lag passes through 90° at resonance.',
  },
  {
    name: 'Kapitza effective potential',
    tex: 'U_{\\text{eff}}(\\theta) = -mgL\\cos\\theta + \\frac{m a^2\\Omega^2}{4}\\sin^2\\theta \\quad\\Rightarrow\\quad a^2\\Omega^2 > 2gL',
    caption: 'Averaging over a fast vertical pivot vibration y = a cos Ωt adds a ponderomotive term that turns the inverted position into a potential minimum.',
  },
  {
    name: 'Normal modes of the pendulum chain',
    tex: '\\omega_n^2 = \\frac gL + \\frac{4k}{m}\\sin^2\\frac{n\\pi}{2N},\\qquad T_{\\text{beat}} = \\frac{2\\pi}{\\omega_2-\\omega_1}',
    caption: 'Linearised spectrum of N pendulums coupled by springs (free ends). Two modes beating against each other transfer energy back and forth.',
  },
  {
    name: 'Lorenz equations',
    tex: '\\dot x = \\sigma(y-x),\\quad \\dot y = x(\\rho-z)-y,\\quad \\dot z = xy-\\beta z',
    caption: 'A truncated model of convection. For σ = 10, β = 8/3, ρ = 28 every trajectory falls onto the strange attractor; λ₁ ≈ 0.906.',
  },
];

export const ABOUT = `
<p><b>Oscillators &amp; Chaos</b> collects nine nonlinear dynamical systems, each simulated from its exact equations of motion (derived from the Lagrangian, no small-angle approximations unless you ask for them). Conservative systems use structure-preserving integrators: the double pendulum uses implicit <b>Gauss–Legendre RK4</b> (symplectic, so energy errors stay bounded at ~10⁻⁹ instead of drifting), the elastic pendulum a 4th-order <b>Yoshida</b> symplectic composition, and the driven systems classical RK4 at small fixed steps (0.25–1 ms, or 1/200 of a drive period). Energy and its drift are shown in the HUD.</p>
<p>Chaos is measured, not just shown: largest Lyapunov exponents come from Benettin's renormalised shadow trajectories (pendulums) or the variational equations (Lorenz, λ₁ ≈ 0.906). The driven pendulum integrates a whole <i>ensemble</i> of shadow pendulums so its Poincaré section and the stretching-and-folding of the strange attractor appear in seconds; the bifurcation diagram is computed progressively by adiabatic continuation in A. The resonance curve is measured by a digital lock-in amplifier on a bank of 160 oscillators.</p>
<p>Approximations: rods and springs are massless, bobs are point masses, friction is viscous. The Kapitza pivot vibrates far faster than the frame rate — slow the transport to 0.05× to see it.</p>
<ul>
<li>Double pendulum: switch the integrator to explicit Euler and watch the energy drift explode; GL4 keeps it at 10⁻⁹.</li>
<li>Butterfly effect: change δθ₁ from 10⁻⁹ to 10⁻¹² — the divergence time grows only by ln(1000)/λ ≈ 5 s.</li>
<li>Strange attractor: slide the section phase to watch the fractal fold; in the bifurcation view click a period-4 window and see four dots in the Poincaré plot.</li>
<li>Lorenz: lower ρ below 24.74 and the trajectories spiral into the convection fixed points C±; Kapitza: lower f below f_c and the pendulum falls.</li>
</ul>`;
