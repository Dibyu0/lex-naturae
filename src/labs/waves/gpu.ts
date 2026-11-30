/**
 * WebGL2 FDTD solver for the scalar wave equation + renderer.
 * Fields live in float textures:
 *   state : R = uⁿ, G = uⁿ⁻¹, B = ⟨2u²⟩ (exponential moving average)
 *   psi   : R = Φx (i+½, j), G = Φy (i, j+½)   (PML auxiliary fields)
 *   mat   : R = refractive index n, G = wall coverage
 */
import { DoubleFBO, FBO, FULLSCREEN_VS, FullscreenQuad, Program, glCaps } from '../../core/gl';
import type { GLCaps, TexFormat } from '../../core/gl';
import type { Grid } from './scene';
import { LINE_FS, MAXL, MAXP, PML_FS, PROBE_FS, SPLAT_FS, STEP_FS, displayFS } from './shaders';

export const HIST = 1024;
export const LINE_N = 256;

export interface StepParams {
  C02: number;
  zh: number;
  gh: number;
  alpha: number;
  pts: Float32Array;
  np: number;
  lns: Float32Array;
  nl: number;
}

export interface DisplayParams {
  /** grid = fragCoord * (sx,sy) + (ox,oy) */
  map: [number, number, number, number];
  mode: number;
  gain: number;
  pxCells: number;
  time: number;
  width: number;
  height: number;
}

/** non-blocking readback through a pixel-pack buffer + fence */
class AsyncReader {
  private buf: WebGLBuffer;
  private sync: WebGLSync | null = null;
  readonly data: Float32Array;
  constructor(
    private gl: WebGL2RenderingContext,
    n: number,
  ) {
    this.data = new Float32Array(n * 4);
    this.buf = gl.createBuffer()!;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.buf);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, this.data.byteLength, gl.STREAM_READ);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
  }
  get busy() {
    return this.sync !== null;
  }
  request(fbo: FBO, w: number) {
    if (this.sync) return;
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fb);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.buf);
    gl.readPixels(0, 0, w, 1, gl.RGBA, gl.FLOAT, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  }
  /** true when fresh data has been copied into `data` */
  poll(): boolean {
    if (!this.sync) return false;
    const gl = this.gl;
    const st = gl.clientWaitSync(this.sync, 0, 0);
    if (st === gl.TIMEOUT_EXPIRED) return false;
    gl.deleteSync(this.sync);
    this.sync = null;
    if (st === gl.WAIT_FAILED) return false;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.buf);
    gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this.data);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    return true;
  }
  dispose() {
    if (this.sync) this.gl.deleteSync(this.sync);
    this.gl.deleteBuffer(this.buf);
  }
}

export class WaveGPU {
  readonly caps: GLCaps;
  readonly fmt: TexFormat;
  private quad: FullscreenQuad;
  private pStep: Program;
  private pPml: Program;
  private pSplat: Program;
  private pProbe: Program;
  private pLine: Program;
  private pDisp: Program;
  state: DoubleFBO | null = null;
  psi: DoubleFBO | null = null;
  private matTex: WebGLTexture | null = null;
  readonly hist: FBO;
  readonly line: FBO;
  readonly histReader: AsyncReader;
  readonly lineReader: AsyncReader;
  g: Grid | null = null;

  constructor(readonly gl: WebGL2RenderingContext) {
    this.caps = glCaps(gl);
    this.fmt = this.caps.float ? 'rgba32f' : 'rgba16f';
    this.quad = new FullscreenQuad(gl);
    this.pStep = new Program(gl, FULLSCREEN_VS, STEP_FS);
    this.pPml = new Program(gl, FULLSCREEN_VS, PML_FS);
    this.pSplat = new Program(gl, FULLSCREEN_VS, SPLAT_FS);
    this.pProbe = new Program(gl, FULLSCREEN_VS, PROBE_FS);
    this.pLine = new Program(gl, FULLSCREEN_VS, LINE_FS);
    const linear = this.caps.float ? this.caps.floatLinear : true;
    this.pDisp = new Program(gl, FULLSCREEN_VS, displayFS(linear));
    this.hist = new FBO(gl, HIST, 1, this.fmt, 'nearest');
    this.line = new FBO(gl, LINE_N, 1, this.fmt, 'nearest');
    this.histReader = new AsyncReader(gl, HIST);
    this.lineReader = new AsyncReader(gl, LINE_N);
  }

  /** (re)allocate all grid textures; mat is RGBA float data (n, wall, 0, 0) */
  alloc(g: Grid, mat: Float32Array) {
    const gl = this.gl;
    this.state?.dispose();
    this.psi?.dispose();
    if (this.matTex) gl.deleteTexture(this.matTex);
    const linear = this.caps.float ? this.caps.floatLinear : true;
    this.state = new DoubleFBO(gl, g.nx, g.ny, this.fmt, linear ? 'linear' : 'nearest');
    this.psi = new DoubleFBO(gl, g.nx, g.ny, this.fmt, 'nearest');
    const t = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, g.nx, g.ny, 0, gl.RGBA, gl.FLOAT, mat);
    this.matTex = t;
    this.g = g;
    this.clear();
  }

  uploadMatRows(mat: Float32Array, j0: number, j1: number) {
    const g = this.g;
    if (!g || !this.matTex) return;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.matTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, j0, g.nx, j1 - j0 + 1, gl.RGBA, gl.FLOAT, mat.subarray(j0 * g.nx * 4, (j1 + 1) * g.nx * 4));
  }

  clear(keepIntensity = false) {
    const gl = this.gl;
    if (!this.state || !this.psi) return;
    gl.clearColor(0, 0, 0, 0);
    const fbs = keepIntensity ? [this.psi.read, this.psi.write] : [this.state.read, this.state.write, this.psi.read, this.psi.write];
    for (const f of fbs) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, f.fb);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    if (keepIntensity) {
      // zero u but keep ⟨I⟩: write (0,0,I) via a splat with zero amplitude is not enough → use colour mask
      gl.colorMask(true, true, false, false);
      for (const f of [this.state.read, this.state.write]) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, f.fb);
        gl.clear(gl.COLOR_BUFFER_BIT);
      }
      gl.colorMask(true, true, true, true);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  clearIntensity() {
    const gl = this.gl;
    if (!this.state) return;
    gl.colorMask(false, false, true, false);
    gl.clearColor(0, 0, 0, 0);
    for (const f of [this.state.read, this.state.write]) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, f.fb);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    gl.colorMask(true, true, true, true);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  private common(p: Program) {
    const g = this.g!;
    return p.f('uN', g.nx, g.ny).f('uP', g.P);
  }

  step(sp: StepParams) {
    const { state, psi, matTex, g } = this;
    if (!state || !psi || !matTex || !g) return;
    const gl = this.gl;
    gl.disable(gl.BLEND);
    // pass 1: PML auxiliary fields Φ^{n+½} from uⁿ
    const pp = this.pPml.use();
    this.common(pp).f('uZh', sp.zh).f('uC02', sp.C02).tex('uState', state.read.tex, 0).tex('uPsi', psi.read.tex, 1).tex('uMat', matTex, 2);
    this.quad.draw(psi.write);
    psi.swap();
    // pass 2: u^{n+1}
    const ps = this.pStep.use();
    this.common(ps)
      .f('uZh', sp.zh)
      .f('uC02', sp.C02)
      .f('uGh', sp.gh)
      .f('uAlpha', sp.alpha)
      .tex('uState', state.read.tex, 0)
      .tex('uPsi', psi.read.tex, 1)
      .tex('uMat', matTex, 2)
      .tex('uPsiOld', psi.write.tex, 3)
      .i('uNP', sp.np)
      .i('uNL', sp.nl);
    if (sp.np > 0) gl.uniform4fv(ps.loc('uPts'), sp.pts, 0, MAXP * 4);
    if (sp.nl > 0) gl.uniform4fv(ps.loc('uLns'), sp.lns, 0, MAXL * 8);
    this.quad.draw(state.write);
    state.swap();
  }

  splat(gx: number, gy: number, sig: number, amp: number) {
    const { state, matTex } = this;
    if (!state || !matTex) return;
    this.pSplat.use().f('uPos', gx, gy).f('uInv', 1 / (2 * sig * sig)).f('uAmp', amp).tex('uState', state.read.tex, 0).tex('uMat', matTex, 1);
    this.quad.draw(state.write);
    state.swap();
  }

  /** append one probe sample to the history strip at column `col` */
  recordProbe(col: number, gx: number, gy: number, t: number, idx: number) {
    const { state } = this;
    if (!state) return;
    const gl = this.gl;
    this.pProbe.use().f('uPos', gx, gy).f('uT', t, idx).tex('uState', state.read.tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.hist.fb);
    gl.viewport(col, 0, 1, 1);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(col, 0, 1, 1);
    this.quad.draw(this.hist);
    gl.disable(gl.SCISSOR_TEST);
  }

  /** sample the segment a→b (cell-index coords) into the line strip */
  sampleLine(ax: number, ay: number, bx: number, by: number) {
    const { state, matTex } = this;
    if (!state || !matTex) return;
    this.pLine.use().f('uA', ax, ay).f('uB', bx, by).f('uCount', LINE_N).tex('uState', state.read.tex, 0).tex('uMat', matTex, 1);
    this.quad.draw(this.line);
  }

  display(dp: DisplayParams) {
    const { state, matTex, g } = this;
    if (!state || !matTex || !g) return;
    const p = this.pDisp.use();
    this.common(p)
      .f('uMap', dp.map[0], dp.map[1], dp.map[2], dp.map[3])
      .i('uMode', dp.mode)
      .f('uGain', dp.gain)
      .f('uPx', dp.pxCells)
      .f('uDx', g.dx)
      .f('uTime', dp.time)
      .tex('uState', state.read.tex, 0)
      .tex('uMat', matTex, 1);
    this.quad.draw(null, dp.width, dp.height);
  }

  dispose() {
    const gl = this.gl;
    this.state?.dispose();
    this.psi?.dispose();
    if (this.matTex) gl.deleteTexture(this.matTex);
    this.hist.dispose();
    this.line.dispose();
    this.histReader.dispose();
    this.lineReader.dispose();
    for (const p of [this.pStep, this.pPml, this.pSplat, this.pProbe, this.pLine, this.pDisp]) p.dispose();
    this.quad.dispose();
  }
}
