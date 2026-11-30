/**
 * GPU incompressible Navier–Stokes solver on a staggered (MAC) grid.
 *
 *  step:  scalars ← advect(scalars; u)            (MacCormack / BFECC / semi-Lagrangian)
 *         u* ← advect(u; u)  → BCs
 *         u* += dt·(confinement + buoyancy) + user forces
 *         u* ← (I − νdt∇²)⁻¹ u*                    (implicit, Jacobi)
 *         ∇²(p/ρ) = div(u*) / dt                   (Jacobi or red–black SOR, warm-started)
 *         u ← u* − dt∇(p/ρ) → BCs
 */
import { DoubleFBO, FBO, FULLSCREEN_VS, FullscreenQuad, Program, type GLCaps, type TexFormat } from '../../core/gl';
import { AsyncReadback } from './readback';
import * as SH from './shaders';
import { packShapes, type Shape } from './shapes';

/** boundary type per side: 0 no-slip wall, 1 free-slip wall, 2 inflow, 3 outflow, 4 periodic, 5 moving lid */
export interface BC {
  left: number;
  right: number;
  bottom: number;
  top: number;
}

export interface Emitter {
  /** world position (m) and radius (m) */
  x: number;
  y: number;
  r: number;
  /** 0 heat, 1 cold, 2 passive dye */
  kind: number;
  /** target temperature (K above ambient) and relaxation rate (1/s) */
  T: number;
  relax: number;
  color: [number, number, number];
  /** dye injection rate (1/s) */
  rate: number;
}

export interface StepParams {
  nu: number;
  kappa: number;
  eps: number;
  g: number;
  beta: number;
  drho: number;
  dyeDiss: number;
  cool: number;
  /** 0 semi-Lagrangian, 1 MacCormack, 2 BFECC */
  scheme: number;
  iters: number;
  rbsor: boolean;
  inU: number;
  lidU: number;
}

export interface StatsResult {
  maxU: number;
  maxDivAfter: number;
  ke: number;
  enstrophy: number;
  fx: number;
  fy: number;
  pMean: number;
  pRms: number;
  maxDivBefore: number;
  fluidArea: number;
  vT: number;
  maxT: number;
}

export interface RenderOpts {
  xf: [number, number, number, number];
  width: number;
  height: number;
  mode: number;
  scale: number;
  contour: number;
  shade: boolean;
  exposure: number;
  bloomK: number;
  accent: [number, number, number];
  pRef: number;
  particles: boolean;
  particleAlpha: number;
  streak: number;
  speedRef: number;
}

type Uniformable = Program;

export class FluidGPU {
  readonly gl: WebGL2RenderingContext;
  readonly nx: number;
  readonly ny: number;
  /** cell size in metres (domain height is 1 m) */
  readonly dx: number;
  /** fine (obstacle rendering) supersampling factor */
  readonly ff: number;
  readonly quad: FullscreenQuad;
  readonly reader: AsyncReadback;

  perX = false;
  bc: BC = { left: 0, right: 0, bottom: 0, top: 0 };
  inU = 0;
  lidU = 0;
  thermalOn = false;
  thermalWalls: [number, number] | null = null;
  inflow = { pattern: 0, spacing: 10, splitY: 0, amp: 0.5 };
  emitters: Emitter[] = [];
  shapes: Shape[] = [];
  stepCount = 0;

  private vel: DoubleFBO;
  private velT1: FBO;
  private velT2: FBO;
  private p: DoubleFBO;
  private div: FBO;
  private vort: FBO;
  private dye: DoubleFBO;
  private dyeT1: FBO;
  private dyeT2: FBO;
  private ts: DoubleFBO;
  private tsT1: FBO;
  private tsT2: FBO;
  private flags: FBO;
  private paint: DoubleFBO;
  private fine: FBO;
  private fineTmp: FBO;
  private fineBlur: FBO;
  private view: FBO;
  private b1a: FBO;
  private b1b: FBO;
  private b2a: FBO;
  private b2b: FBO;
  private parts: DoubleFBO | null = null;
  private pw = 0;
  private ph = 0;
  private statsChain: FBO[] = [];
  private probeFbo: FBO;
  private profileFbo: FBO;
  private readonly profileM = 96;
  private emptyVao: WebGLVertexArrayObject;
  private vortFresh = false;

  private P: Record<string, Program> = {};
  private shA = new Float32Array(64);
  private shB = new Float32Array(64);
  private srcS = new Float32Array(32);
  private srcC = new Float32Array(32);
  private srcX = new Float32Array(32);

  constructor(gl: WebGL2RenderingContext, caps: GLCaps, nx: number, ny: number) {
    this.gl = gl;
    this.nx = nx;
    this.ny = ny;
    this.dx = 1 / ny;
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
    let ff = Math.max(2, Math.min(8, Math.round(1024 / ny)));
    while (ff > 1 && (nx * ff > maxTex || ny * ff > maxTex)) ff--;
    this.ff = ff;
    const hi = caps.float;
    const f4: TexFormat = hi ? 'rgba32f' : 'rgba16f';
    const f2: TexFormat = hi ? 'rg32f' : 'rg16f';
    const f1: TexFormat = hi ? 'r32f' : 'r16f';
    this.quad = new FullscreenQuad(gl);
    this.reader = new AsyncReadback(gl);
    const N = 'nearest' as const;
    this.vel = new DoubleFBO(gl, nx, ny, f2, N);
    this.velT1 = new FBO(gl, nx, ny, f2, N);
    this.velT2 = new FBO(gl, nx, ny, f2, N);
    this.p = new DoubleFBO(gl, nx, ny, f1, N);
    this.div = new FBO(gl, nx, ny, f1, N);
    this.vort = new FBO(gl, nx, ny, f1, N);
    this.dye = new DoubleFBO(gl, nx, ny, f4, N);
    this.dyeT1 = new FBO(gl, nx, ny, f4, N);
    this.dyeT2 = new FBO(gl, nx, ny, f4, N);
    this.ts = new DoubleFBO(gl, nx, ny, f2, N);
    this.tsT1 = new FBO(gl, nx, ny, f2, N);
    this.tsT2 = new FBO(gl, nx, ny, f2, N);
    this.flags = new FBO(gl, nx, ny, 'rgba8', N);
    this.paint = new DoubleFBO(gl, nx * ff, ny * ff, 'rgba8', N);
    this.fine = new FBO(gl, nx * ff, ny * ff, 'rgba8', 'linear');
    this.fineTmp = new FBO(gl, nx * ff, ny * ff, 'rgba8', 'linear');
    this.fineBlur = new FBO(gl, nx * ff, ny * ff, 'rgba8', 'linear');
    this.view = new FBO(gl, nx, ny, 'rgba16f', 'linear');
    const hx = Math.max(1, nx >> 1), hy = Math.max(1, ny >> 1);
    const qx = Math.max(1, nx >> 2), qy = Math.max(1, ny >> 2);
    this.b1a = new FBO(gl, hx, hy, 'rgba16f', 'linear');
    this.b1b = new FBO(gl, hx, hy, 'rgba16f', 'linear');
    this.b2a = new FBO(gl, qx, qy, 'rgba16f', 'linear');
    this.b2b = new FBO(gl, qx, qy, 'rgba16f', 'linear');
    let w = nx, h = ny;
    do {
      w = Math.ceil(w / 4);
      h = Math.ceil(h / 4);
      this.statsChain.push(new FBO(gl, w, h, f4, N));
    } while (w > 8 || h > 8);
    this.probeFbo = new FBO(gl, 2, 1, f4, N);
    this.profileFbo = new FBO(gl, this.profileM, 2, f4, N);
    this.emptyVao = gl.createVertexArray()!;

    const mk = (name: string, src: string, vs = FULLSCREEN_VS) => (this.P[name] = new Program(gl, vs, src));
    mk('flags', SH.FLAGS_FS);
    mk('bnd', SH.BND_FS);
    mk('advect', SH.ADVECT_FS);
    mk('correct', SH.CORRECT_FS);
    mk('diffuse', SH.DIFFUSE_FS);
    mk('tdiffuse', SH.TDIFFUSE_FS);
    mk('div', SH.DIV_FS);
    mk('jacobi', SH.JACOBI_FS);
    mk('grad', SH.GRAD_FS);
    mk('vort', SH.VORT_FS);
    mk('force', SH.FORCE_FS);
    mk('splat', SH.SPLAT_FS);
    mk('source', SH.SOURCE_FS);
    mk('paint', SH.PAINT_FS);
    mk('fine', SH.FINE_FS);
    mk('blur', SH.BLUR_FS);
    mk('copy', SH.COPY_FS);
    mk('prep', SH.PREP_FS);
    mk('bright', SH.BRIGHT_FS);
    mk('composite', SH.COMPOSITE_FS);
    mk('particle', SH.PARTICLE_FS);
    mk('pdraw', SH.PARTICLE_DRAW_FS, SH.PARTICLE_DRAW_VS);
    mk('stats', SH.STATS_FS);
    mk('reduce', SH.REDUCE_FS);
    mk('probe', SH.PROBE_FS);
    mk('profile', SH.PROFILE_FS);

    this.clearAll();
    this.composeObstacles();
  }

  get width() {
    return this.nx * this.dx;
  }

  // ─────────────────────────────────────────── helpers
  private grid(p: Uniformable) {
    const gl = this.gl;
    gl.uniform2i(p.loc('uN'), this.nx, this.ny);
    gl.uniform1i(p.loc('uPerX'), this.perX ? 1 : 0);
    p.tex('uFlags', this.flags.tex, 7);
    gl.uniform1f(p.loc('uInU'), this.inU);
    gl.uniform1f(p.loc('uLidU'), this.lidU);
  }

  private clearFbo(f: FBO, r = 0, g = 0, b = 0, a = 0) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, f.fb);
    gl.viewport(0, 0, f.width, f.height);
    gl.clearColor(r, g, b, a);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  clearAll() {
    for (const d of [this.vel, this.p, this.dye, this.ts, this.paint]) {
      this.clearFbo(d.read);
      this.clearFbo(d.write);
    }
    for (const f of [this.velT1, this.velT2, this.div, this.vort, this.dyeT1, this.dyeT2, this.tsT1, this.tsT2]) this.clearFbo(f);
    if (this.parts) {
      this.clearFbo(this.parts.read);
      this.clearFbo(this.parts.write);
    }
    this.stepCount = 0;
  }

  clearDye() {
    this.clearFbo(this.dye.read);
    this.clearFbo(this.dye.write);
  }

  clearVelocity() {
    this.clearFbo(this.vel.read);
    this.clearFbo(this.vel.write);
    this.clearFbo(this.p.read);
    this.clearFbo(this.p.write);
  }

  clearThermal() {
    this.clearFbo(this.ts.read);
    this.clearFbo(this.ts.write);
  }

  clearPaint() {
    this.clearFbo(this.paint.read);
    this.clearFbo(this.paint.write);
  }

  uploadVel(d: Float32Array) {
    this.vel.read.upload(d);
  }
  uploadDye(d: Float32Array) {
    this.dye.read.upload(d);
  }
  uploadTS(d: Float32Array) {
    this.ts.read.upload(d);
  }

  setBC(bc: BC) {
    this.bc = { ...bc };
    this.perX = bc.left === 4 || bc.right === 4;
    if (this.perX) {
      this.bc.left = 4;
      this.bc.right = 4;
    }
    this.updateFlags();
  }

  // ─────────────────────────────────────────── obstacles
  setShapes(shapes: Shape[]) {
    this.shapes = shapes.slice(0, 16);
    this.composeObstacles();
  }

  paintStroke(ax: number, ay: number, bx: number, by: number, r: number, erase: boolean) {
    const p = this.P.paint.use();
    p.tex('uSrc', this.paint.read.tex, 0);
    p.f('uA', ax, ay).f('uB', bx, by).f('uR', r).i('uErase', erase ? 1 : 0).f('uFdx', this.dx / this.ff);
    this.quad.draw(this.paint.write);
    this.paint.swap();
  }

  composeObstacles() {
    const gl = this.gl;
    const n = packShapes(this.shapes, this.shA, this.shB);
    const p = this.P.fine.use();
    p.tex('uPaint', this.paint.read.tex, 0);
    gl.uniform1i(p.loc('uNSh'), n);
    gl.uniform4fv(p.loc('uShA'), this.shA);
    gl.uniform4fv(p.loc('uShB'), this.shB);
    p.f('uFdx', this.dx / this.ff);
    this.quad.draw(this.fine);
    // bevel height field
    const b = this.P.blur.use();
    b.tex('uSrc', this.fine.tex, 0).f('uDir', 1.6 / this.fine.width, 0);
    this.quad.draw(this.fineTmp);
    b.tex('uSrc', this.fineTmp.tex, 0).f('uDir', 0, 1.6 / this.fine.height);
    this.quad.draw(this.fineBlur);
    this.updateFlags();
  }

  private updateFlags() {
    const gl = this.gl;
    const p = this.P.flags.use();
    gl.uniform2i(p.loc('uN'), this.nx, this.ny);
    gl.uniform1i(p.loc('uPerX'), this.perX ? 1 : 0);
    p.tex('uFine', this.fine.tex, 0);
    gl.uniform1i(p.loc('uFF'), this.ff);
    gl.uniform4i(p.loc('uBC'), this.bc.left, this.bc.right, this.bc.bottom, this.bc.top);
    this.quad.draw(this.flags);
    // velocities inside new solids must vanish immediately
    this.bnd();
  }

  // ─────────────────────────────────────────── passes
  private bnd() {
    const p = this.P.bnd.use();
    this.grid(p);
    p.tex('uVel', this.vel.read.tex, 0);
    this.quad.draw(this.vel.write);
    this.vel.swap();
  }

  private advect(field: DoubleFBO, t1: FBO, t2: FBO, dt: number, scheme: number, stag: boolean, decay: [number, number, number, number]) {
    const gl = this.gl;
    const A = this.P.advect;
    const run = (src: FBO, dst: FBO, d: number, final: boolean) => {
      A.use();
      this.grid(A);
      A.tex('uVel', this.vel.read.tex, 0).tex('uSrc', src.tex, 1);
      A.f('uDt', d).f('uInvDx', 1 / this.dx).i('uStag', stag ? 1 : 0).i('uFinal', final ? 1 : 0);
      gl.uniform4f(A.loc('uDecay'), decay[0], decay[1], decay[2], decay[3]);
      this.quad.draw(dst);
    };
    const src = field.read;
    if (scheme === 0) {
      run(src, field.write, dt, true);
    } else {
      run(src, t1, dt, false);
      run(t1, t2, -dt, false);
      const C = this.P.correct.use();
      this.grid(C);
      C.tex('uVel', this.vel.read.tex, 0).tex('uSrc', src.tex, 1).tex('uHat', t1.tex, 2).tex('uTil', t2.tex, 3);
      C.f('uDt', dt).f('uInvDx', 1 / this.dx).i('uStag', stag ? 1 : 0).i('uMode', scheme === 2 ? 1 : 0);
      gl.uniform4f(C.loc('uDecay'), decay[0], decay[1], decay[2], decay[3]);
      this.quad.draw(field.write);
    }
    field.swap();
  }

  private sources(field: DoubleFBO, target: number, dt: number) {
    const gl = this.gl;
    const p = this.P.source.use();
    this.grid(p);
    p.tex('uSrc', field.read.tex, 0);
    const n = Math.min(8, this.emitters.length);
    this.srcS.fill(0);
    this.srcC.fill(0);
    this.srcX.fill(0);
    for (let i = 0; i < n; i++) {
      const e = this.emitters[i];
      this.srcS.set([e.x / this.dx, e.y / this.dx, Math.max(0.8, e.r / this.dx), e.kind], i * 4);
      this.srcC.set([e.color[0], e.color[1], e.color[2], e.rate], i * 4);
      this.srcX.set([e.T, e.relax, 0, 0], i * 4);
    }
    gl.uniform1i(p.loc('uTarget'), target);
    gl.uniform1i(p.loc('uNS'), n);
    gl.uniform4fv(p.loc('uS'), this.srcS);
    gl.uniform4fv(p.loc('uSC'), this.srcC);
    gl.uniform4fv(p.loc('uSX'), this.srcX);
    p.f('uDt', dt);
    gl.uniform1i(p.loc('uInPat'), this.inflow.pattern);
    p.f('uStreakSp', this.inflow.spacing).f('uSplitY', this.inflow.splitY).f('uInAmp', this.inflow.amp);
    gl.uniform1i(p.loc('uThermal'), this.thermalWalls ? 1 : 0);
    p.f('uWallT', this.thermalWalls?.[0] ?? 0, this.thermalWalls?.[1] ?? 0);
    this.quad.draw(field.write);
    field.swap();
  }

  private computeVort() {
    const p = this.P.vort.use();
    this.grid(p);
    p.tex('uVel', this.vel.read.tex, 0).f('uInvDx', 1 / this.dx);
    this.quad.draw(this.vort);
    this.vortFresh = true;
  }

  private forces(dt: number, P: StepParams) {
    const p = this.P.force.use();
    this.grid(p);
    p.tex('uVel', this.vel.read.tex, 0).tex('uVort', this.vort.tex, 1).tex('uTS', this.ts.read.tex, 2);
    // confinement strength scales with the cell size (vanishes under refinement, Fedkiw et al. 2001)
    p.f('uDt', dt).f('uEps', P.eps * this.dx * 60).f('uG', P.g).f('uBeta', P.beta).f('uDrho', P.drho).f('uMaxU', 30);
    p.i('uThermalOn', this.thermalOn ? 1 : 0);
    this.quad.draw(this.vel.write);
    this.vel.swap();
  }

  private diffuse(dt: number, nu: number) {
    const alpha = (nu * dt) / (this.dx * this.dx);
    if (alpha < 2e-3) return;
    const rho = (4 * alpha) / (1 + 4 * alpha);
    const n = Math.max(2, Math.min(40, Math.ceil(Math.log(3e-3) / Math.log(rho))));
    const p = this.P.diffuse.use();
    this.grid(p);
    p.f('uAlpha', alpha);
    let X = this.vel.read;
    let tgt = this.velT1;
    for (let k = 0; k < n; k++) {
      p.tex('uX', X.tex, 0).tex('uB', this.vel.read.tex, 1);
      this.quad.draw(tgt);
      X = tgt;
      tgt = tgt === this.velT1 ? this.velT2 : this.velT1;
    }
    const b = this.P.bnd.use();
    this.grid(b);
    b.tex('uVel', X.tex, 0);
    this.quad.draw(this.vel.write);
    this.vel.swap();
  }

  private diffuseT(dt: number, kappa: number) {
    const alpha = (kappa * dt) / (this.dx * this.dx);
    if (alpha < 2e-3) return;
    const rho = (4 * alpha) / (1 + 4 * alpha);
    const n = Math.max(2, Math.min(30, Math.ceil(Math.log(3e-3) / Math.log(rho))));
    const p = this.P.tdiffuse.use();
    this.grid(p);
    p.f('uAlpha', alpha).i('uThermal', this.thermalWalls ? 1 : 0);
    let X = this.ts.read;
    let tgt = this.tsT1;
    for (let k = 0; k < n; k++) {
      p.tex('uX', X.tex, 0).tex('uB', this.ts.read.tex, 1);
      this.quad.draw(tgt);
      X = tgt;
      tgt = tgt === this.tsT1 ? this.tsT2 : this.tsT1;
    }
    const c = this.P.copy.use();
    c.tex('uSrc', X.tex, 0);
    this.quad.draw(this.ts.write);
    this.ts.swap();
  }

  private project(dt: number, iters: number, rbsor: boolean) {
    const gl = this.gl;
    const d = this.P.div.use();
    this.grid(d);
    d.tex('uVel', this.vel.read.tex, 0).f('uInvDx', 1 / this.dx);
    this.quad.draw(this.div);
    const j = this.P.jacobi.use();
    this.grid(j);
    j.tex('uDiv', this.div.tex, 1).f('uRhs', (this.dx * this.dx) / dt).i('uRB', rbsor ? 1 : 0).f('uOmega', 1.8);
    for (let k = 0; k < iters; k++) {
      j.tex('uP', this.p.read.tex, 0);
      gl.uniform1i(j.loc('uColor'), k & 1);
      this.quad.draw(this.p.write);
      this.p.swap();
    }
    const g = this.P.grad.use();
    this.grid(g);
    g.tex('uVel', this.vel.read.tex, 0).tex('uP', this.p.read.tex, 1).f('uDt', dt).f('uInvDx', 1 / this.dx);
    this.quad.draw(this.vel.write);
    this.vel.swap();
    this.bnd();
  }

  // ─────────────────────────────────────────── user forcing
  /** velocity splat along a segment (grid units). mode 'relax' drags the fluid toward (vx,vy); 'add' adds */
  splatVelocity(ax: number, ay: number, bx: number, by: number, r: number, vx: number, vy: number, k: number, add = false) {
    const p = this.P.splat.use();
    this.grid(p);
    p.tex('uSrc', this.vel.read.tex, 0).f('uA', ax, ay).f('uB', bx, by).f('uR', Math.max(0.7, r));
    p.f('uVal', vx, vy, 0, 0).f('uK', k).i('uStag', 1).i('uAdd', add ? 1 : 0).f('uCh', 1, 1, 0, 0);
    this.quad.draw(this.vel.write);
    this.vel.swap();
  }

  splatDye(ax: number, ay: number, bx: number, by: number, r: number, c: [number, number, number], amount: number) {
    const p = this.P.splat.use();
    this.grid(p);
    p.tex('uSrc', this.dye.read.tex, 0).f('uA', ax, ay).f('uB', bx, by).f('uR', Math.max(0.7, r));
    p.f('uVal', c[0], c[1], c[2], 0).f('uK', amount).i('uStag', 0).i('uAdd', 1).f('uCh', 1, 1, 1, 0);
    this.quad.draw(this.dye.write);
    this.dye.swap();
  }

  /** relax temperature toward T (channel x) */
  splatHeat(ax: number, ay: number, bx: number, by: number, r: number, T: number, k: number) {
    const p = this.P.splat.use();
    this.grid(p);
    p.tex('uSrc', this.ts.read.tex, 0).f('uA', ax, ay).f('uB', bx, by).f('uR', Math.max(0.7, r));
    p.f('uVal', T, 0, 0, 0).f('uK', k).i('uStag', 0).i('uAdd', 0).f('uCh', 1, 0, 0, 0);
    this.quad.draw(this.ts.write);
    this.ts.swap();
  }

  // ─────────────────────────────────────────── time step
  step(dt: number, P: StepParams, hook?: () => void) {
    this.inU = P.inU;
    this.lidU = P.lidU;
    this.vortFresh = false;
    const sch = P.scheme;
    // 1. passive scalars carried by the (divergence-free) velocity of the previous step
    const kd = Math.exp(-P.dyeDiss * dt);
    this.advect(this.dye, this.dyeT1, this.dyeT2, dt, sch, false, [kd, kd, kd, kd]);
    this.sources(this.dye, 0, dt);
    if (this.thermalOn) {
      const kc = Math.exp(-P.cool * dt);
      this.advect(this.ts, this.tsT1, this.tsT2, dt, sch, false, [kc, 1, 1, 1]);
      this.sources(this.ts, 1, dt);
      if (P.kappa > 0) this.diffuseT(dt, P.kappa);
    }
    // 2. self-advection of momentum
    this.advect(this.vel, this.velT1, this.velT2, dt, sch, true, [1, 1, 1, 1]);
    this.bnd();
    // 3. body forces
    if (P.eps > 0) this.computeVort();
    if (P.eps > 0 || this.thermalOn) this.forces(dt, P);
    hook?.();
    // 4. viscosity
    if (P.nu > 0) this.diffuse(dt, P.nu);
    // 5. pressure projection
    this.project(dt, P.iters, P.rbsor);
    this.vortFresh = false;
    // 6. Lagrangian tracers
    if (this.parts) this.stepParticles(dt);
    this.stepCount++;
  }

  // ─────────────────────────────────────────── particles
  setParticleCount(n: number) {
    if (this.parts) {
      this.parts.dispose();
      this.parts = null;
    }
    if (n <= 0) return;
    const pw = n >= 131072 ? 512 : Math.round(Math.sqrt(n));
    const ph = Math.ceil(n / pw);
    this.pw = pw;
    this.ph = ph;
    this.parts = new DoubleFBO(this.gl, pw, ph, 'rgba32f', 'nearest');
    this.clearFbo(this.parts.read);
    this.clearFbo(this.parts.write);
  }

  get particleCount() {
    return this.parts ? this.pw * this.ph : 0;
  }

  private stepParticles(dt: number) {
    if (!this.parts) return;
    const p = this.P.particle.use();
    this.grid(p);
    p.tex('uState', this.parts.read.tex, 0).tex('uVel', this.vel.read.tex, 1);
    p.f('uDt', dt).f('uInvDx', 1 / this.dx).f('uSeed', (this.stepCount * 0.6180339) % 97);
    this.quad.draw(this.parts.write);
    this.parts.swap();
  }

  // ─────────────────────────────────────────── measurement
  /** first-level stats pass + 4×4 reductions; readback combines the last level on the CPU */
  private reduceStat(which: number, nu: number, mode: [number, number, number, number], cb: (v: number[]) => void) {
    const gl = this.gl;
    const s = this.P.stats.use();
    this.grid(s);
    s.tex('uVel', this.vel.read.tex, 0).tex('uDivB', this.div.tex, 1).tex('uP', this.p.read.tex, 2).tex('uVort', this.vort.tex, 3).tex('uTS', this.ts.read.tex, 4);
    s.f('uInvDx', 1 / this.dx).f('uDx', this.dx).f('uNu', nu).i('uWhich', which);
    this.quad.draw(this.statsChain[0]);
    const r = this.P.reduce.use();
    gl.uniform4f(r.loc('uMax'), mode[0], mode[1], mode[2], mode[3]);
    for (let i = 1; i < this.statsChain.length; i++) {
      const src = this.statsChain[i - 1];
      r.tex('uSrc', src.tex, 0);
      gl.uniform2i(r.loc('uSrcN'), src.width, src.height);
      this.quad.draw(this.statsChain[i]);
    }
    const last = this.statsChain[this.statsChain.length - 1];
    this.reader.read(last, last.width, last.height, (d) => {
      const out = [0, 0, 0, 0];
      for (let c = 0; c < 4; c++) {
        let acc = 0;
        for (let i = c; i < d.length; i += 4) acc = mode[c] ? Math.max(acc, d[i]) : acc + d[i];
        out[c] = acc;
      }
      cb(out);
    });
  }

  /** pressure + viscous force on obstacles (per unit depth, ρ = 1) */
  requestForces(nu: number, cb: (fx: number, fy: number) => void) {
    this.reduceStat(1, nu, [0, 0, 0, 0], (v) => cb(v[0], v[1]));
  }

  /** async statistics; callback receives combined numbers */
  requestStats(nu: number, cb: (s: StatsResult) => void) {
    this.computeVort();
    const res: number[][] = [];
    let pending = 3;
    const modes: [number, number, number, number][] = [
      [1, 1, 0, 0],
      [0, 0, 0, 0],
      [1, 0, 0, 1],
    ];
    for (let which = 0; which < 3; which++) {
      this.reduceStat(which, nu, modes[which], (out) => {
        res[which] = out;
        if (--pending > 0) return;
        const [a, b, c] = res;
        const area = c[1] * this.dx * this.dx;
        const pMean = area > 0 ? b[2] / area : 0;
        const pVar = area > 0 ? Math.max(0, b[3] / area - pMean * pMean) : 0;
        cb({
          maxU: a[0],
          maxDivAfter: a[1],
          ke: a[2],
          enstrophy: a[3],
          fx: b[0],
          fy: b[1],
          pMean,
          pRms: Math.sqrt(pVar),
          maxDivBefore: c[0],
          fluidArea: area,
          vT: c[2],
          maxT: c[3],
        });
      });
    }
  }

  /** async probe at world position: cb(u, v, p, ω, T, s, celltype) */
  requestProbe(x: number, y: number, cb: (d: Float32Array) => void) {
    const p = this.P.probe.use();
    this.grid(p);
    if (!this.vortFresh) this.computeVort();
    p.use();
    p.tex('uVel', this.vel.read.tex, 0).tex('uP', this.p.read.tex, 1).tex('uVort', this.vort.tex, 2).tex('uTS', this.ts.read.tex, 3).tex('uDye', this.dye.read.tex, 4);
    p.f('uPos', x / this.dx, y / this.dx);
    this.quad.draw(this.probeFbo);
    this.reader.read(this.probeFbo, 2, 1, cb);
  }

  /** velocity along two lines (world coordinates). Row 0 = line A, row 1 = line B. */
  requestProfile(a: [number, number, number, number], b: [number, number, number, number], cb: (d: Float32Array, m: number) => void) {
    const p = this.P.profile.use();
    this.grid(p);
    const s = 1 / this.dx;
    p.tex('uVel', this.vel.read.tex, 0);
    p.f('uLineA', a[0] * s, a[1] * s, a[2] * s, a[3] * s).f('uLineB', b[0] * s, b[1] * s, b[2] * s, b[3] * s).f('uM', this.profileM);
    this.quad.draw(this.profileFbo);
    this.reader.read(this.profileFbo, this.profileM, 2, (d) => cb(d, this.profileM));
  }

  // ─────────────────────────────────────────── rendering
  render(o: RenderOpts) {
    const gl = this.gl;
    if (o.mode === 1 && !this.vortFresh) this.computeVort();
    const pr = this.P.prep.use();
    this.grid(pr);
    pr.tex('uDye', this.dye.read.tex, 0).tex('uVel', this.vel.read.tex, 1).tex('uP', this.p.read.tex, 2).tex('uVort', this.vort.tex, 3).tex('uTS', this.ts.read.tex, 4);
    pr.i('uMode', o.mode).f('uPRef', o.pRef);
    this.quad.draw(this.view);
    const bloom = o.shade && o.mode === 0;
    if (bloom) {
      const br = this.P.bright.use();
      br.tex('uSrc', this.view.tex, 0).f('uExposure', o.exposure);
      this.quad.draw(this.b1a);
      const bl = this.P.blur.use();
      bl.tex('uSrc', this.b1a.tex, 0).f('uDir', 1 / this.b1a.width, 0);
      this.quad.draw(this.b1b);
      bl.tex('uSrc', this.b1b.tex, 0).f('uDir', 0, 1 / this.b1a.height);
      this.quad.draw(this.b1a);
      const cp = this.P.copy.use();
      cp.tex('uSrc', this.b1a.tex, 0);
      this.quad.draw(this.b2a);
      bl.use();
      bl.tex('uSrc', this.b2a.tex, 0).f('uDir', 1.5 / this.b2a.width, 0);
      this.quad.draw(this.b2b);
      bl.tex('uSrc', this.b2b.tex, 0).f('uDir', 0, 1.5 / this.b2a.height);
      this.quad.draw(this.b2a);
    }
    const c = this.P.composite.use();
    c.tex('uView', this.view.tex, 0).tex('uFine', this.fine.tex, 1).tex('uFineBlur', this.fineBlur.tex, 2).tex('uBloomA', this.b1a.tex, 3).tex('uBloomB', this.b2a.tex, 4);
    c.f('uRes', o.width, o.height).f('uXf', ...o.xf).f('uGridN', this.nx, this.ny).f('uDx', this.dx);
    c.i('uMode', o.mode).f('uScale', o.scale).f('uContour', o.contour).i('uShade', o.shade ? 1 : 0);
    c.f('uBloomK', bloom ? o.bloomK : 0).f('uExposure', o.exposure).f('uAccent', ...o.accent);
    const isWall = (t: number) => (t === 0 || t === 1 || t === 5 ? 1 : 0);
    gl.uniform4i(c.loc('uWalls'), this.perX ? 0 : isWall(this.bc.left), this.perX ? 0 : isWall(this.bc.right), isWall(this.bc.bottom), isWall(this.bc.top));
    this.quad.draw(null, o.width, o.height);
    if (o.particles && this.parts) {
      const p = this.P.pdraw.use();
      this.grid(p);
      p.tex('uState', this.parts.read.tex, 0).tex('uVel', this.vel.read.tex, 1);
      gl.uniform1i(p.loc('uPW'), this.pw);
      p.f('uXf', ...o.xf).f('uDx', this.dx).f('uStreak', o.streak).f('uInvDx', 1 / this.dx).f('uSpeedRef', o.speedRef).f('uAlpha', o.particleAlpha);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.bindVertexArray(this.emptyVao);
      gl.drawArrays(gl.LINES, 0, this.pw * this.ph * 2);
      gl.bindVertexArray(null);
      gl.disable(gl.BLEND);
    }
  }

  dispose() {
    const all: (FBO | DoubleFBO | null)[] = [
      this.vel, this.velT1, this.velT2, this.p, this.div, this.vort, this.dye, this.dyeT1, this.dyeT2, this.ts, this.tsT1, this.tsT2,
      this.flags, this.paint, this.fine, this.fineTmp, this.fineBlur, this.view, this.b1a, this.b1b, this.b2a, this.b2b,
      this.parts, this.probeFbo, this.profileFbo, ...this.statsChain,
    ];
    for (const f of all) f?.dispose();
    for (const k in this.P) this.P[k].dispose();
    this.quad.dispose();
    this.reader.dispose();
    this.gl.deleteVertexArray(this.emptyVao);
  }
}
