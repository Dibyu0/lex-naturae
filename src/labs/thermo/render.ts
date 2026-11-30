/**
 * Thermodynamics lab — WebGL2 instanced particle renderer (glowing shaded discs).
 * One draw call for all particles; premultiplied blending lets the halo add
 * light (alpha 0) while the core occludes (alpha 1).
 */

const VS = `#version 300 es
precision highp float;
layout(location=0) in vec2 aCorner;
layout(location=1) in vec3 aInst;   // x, y, radius (world)
layout(location=2) in vec4 aCol;    // rgb, glow multiplier
uniform vec2 uCenter;
uniform float uZoom;     // css px per world unit
uniform vec2 uViewport;  // css px
uniform float uDpr;
uniform float uExtent;
out vec2 vUv;
out vec4 vCol;
out float vRpx;
void main(){
  float ext = mix(1.18, uExtent, step(0.001, aCol.a));
  vec2 world = aInst.xy + aCorner * aInst.z * ext;
  vec2 s = (world - uCenter) * uZoom;
  gl_Position = vec4(s / (uViewport * 0.5), 0.0, 1.0);
  vUv = aCorner * ext;
  vCol = aCol;
  vRpx = aInst.z * uZoom * uDpr;
}`;

const FS = `#version 300 es
precision highp float;
in vec2 vUv;
in vec4 vCol;
in float vRpx;
uniform float uGlow;
uniform float uExtent;
out vec4 o;
void main(){
  float d = length(vUv);
  float aa = 1.4 / max(vRpx, 0.6);
  float core = 1.0 - smoothstep(1.0 - aa, 1.0 + aa * 0.35, d);
  float z = sqrt(max(0.0, 1.0 - d * d));
  vec2 hl = vUv - vec2(-0.38, 0.42);
  float spec = exp(-dot(hl, hl) * 7.0);
  float rim = smoothstep(0.55, 1.0, d) * 0.25;
  vec3 c = vCol.rgb * (0.62 + 0.38 * z) + spec * (0.30 + 0.25 * vCol.rgb) - rim * vCol.rgb * 0.5;
  float g = uGlow * vCol.a;
  float fall = max(d - 0.9, 0.0);
  float halo = g * (exp(-fall * 2.6) * 0.55 + exp(-fall * 0.9) * 0.18) * (1.0 - smoothstep(uExtent * 0.7, uExtent, d));
  if (core <= 0.0 && halo <= 0.002) discard;
  o = vec4(c * core + vCol.rgb * halo * (1.0 - core), core);
}`;

export interface View {
  cx: number;
  cy: number;
  zoom: number;
  width: number;
  height: number;
  dpr: number;
}

export class GLParticles {
  readonly gl: WebGL2RenderingContext;
  private prog: WebGLProgram;
  private vao: WebGLVertexArrayObject;
  private instBuf: WebGLBuffer;
  private colBuf: WebGLBuffer;
  private loc: Record<string, WebGLUniformLocation | null> = {};
  private capacity = 0;
  readonly inst: Float32Array;
  readonly col: Float32Array;

  constructor(canvas: HTMLCanvasElement, maxN: number) {
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, premultipliedAlpha: true, preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL2 unavailable');
    this.gl = gl;
    const sh = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('shader: ' + gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram()!;
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('link: ' + gl.getProgramInfoLog(p));
    this.prog = p;
    for (const u of ['uCenter', 'uZoom', 'uViewport', 'uDpr', 'uExtent', 'uGlow']) this.loc[u] = gl.getUniformLocation(p, u);
    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    const quad = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.capacity = maxN;
    this.inst = new Float32Array(maxN * 3);
    this.col = new Float32Array(maxN * 4);
    this.instBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.inst.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(1, 1);
    this.colBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.col.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(2, 1);
    gl.bindVertexArray(null);
  }

  /**
   * Clear to the background, paint the container interior (scissor clear) and
   * draw n instances already written into `inst` / `col`.
   */
  draw(n: number, v: View, glow: number, interior: [number, number, number, number] | null) {
    const gl = this.gl;
    const W = gl.canvas.width, H = gl.canvas.height;
    gl.viewport(0, 0, W, H);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0.02, 0.027, 0.043, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (interior) {
      // world rect → device pixels (GL origin bottom-left, world y up)
      const [x0, y0, x1, y1] = interior;
      const sx0 = ((x0 - v.cx) * v.zoom + v.width / 2) * v.dpr;
      const sx1 = ((x1 - v.cx) * v.zoom + v.width / 2) * v.dpr;
      const sy0 = ((y0 - v.cy) * v.zoom + v.height / 2) * v.dpr;
      const sy1 = ((y1 - v.cy) * v.zoom + v.height / 2) * v.dpr;
      const ix = Math.max(0, Math.floor(sx0)), iy = Math.max(0, Math.floor(sy0));
      const iw = Math.min(W, Math.ceil(sx1)) - ix, ih = Math.min(H, Math.ceil(sy1)) - iy;
      if (iw > 0 && ih > 0) {
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(ix, iy, iw, ih);
        gl.clearColor(0.031, 0.043, 0.07, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.disable(gl.SCISSOR_TEST);
      }
    }
    n = Math.min(n, this.capacity);
    if (n <= 0) return;
    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.inst, 0, n * 3);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.col, 0, n * 4);
    const ext = glow > 0.001 ? 3.2 : 1.18;
    gl.uniform2f(this.loc.uCenter, v.cx, v.cy);
    gl.uniform1f(this.loc.uZoom, v.zoom);
    gl.uniform2f(this.loc.uViewport, v.width, v.height);
    gl.uniform1f(this.loc.uDpr, v.dpr);
    gl.uniform1f(this.loc.uExtent, ext);
    gl.uniform1f(this.loc.uGlow, glow);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n);
    gl.bindVertexArray(null);
  }

  dispose() {
    const gl = this.gl;
    gl.deleteBuffer(this.instBuf);
    gl.deleteBuffer(this.colBuf);
    gl.deleteVertexArray(this.vao);
    gl.deleteProgram(this.prog);
    gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}

/** build a 256-entry float RGB LUT from colour stops [t, r, g, b] (0..255) */
export function lut(stops: [number, number, number, number][]): Float32Array {
  const out = new Float32Array(768);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let j = 0;
    while (j < stops.length - 2 && t > stops[j + 1][0]) j++;
    const [t0, r0, g0, b0] = stops[j];
    const [t1, r1, g1, b1] = stops[j + 1];
    const u = Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
    const s = u * u * (3 - 2 * u) * 0.35 + u * 0.65;
    out[i * 3] = (r0 + (r1 - r0) * s) / 255;
    out[i * 3 + 1] = (g0 + (g1 - g0) * s) / 255;
    out[i * 3 + 2] = (b0 + (b1 - b0) * s) / 255;
  }
  return out;
}

/** slow = deep blue → cyan → pale → amber → red → hot pink */
export const SPEED_LUT = lut([
  [0, 28, 40, 150],
  [0.14, 34, 92, 235],
  [0.3, 36, 170, 255],
  [0.45, 150, 236, 255],
  [0.56, 240, 246, 220],
  [0.68, 255, 205, 90],
  [0.8, 255, 128, 48],
  [0.91, 246, 58, 72],
  [1, 255, 60, 170],
]);

export const KE_LUT = lut([
  [0, 40, 12, 60],
  [0.2, 110, 24, 120],
  [0.42, 214, 52, 92],
  [0.62, 250, 120, 40],
  [0.82, 255, 205, 80],
  [1, 255, 252, 210],
]);

/** bond order ψ6: disordered (indigo) → liquid-ish (teal) → crystalline (gold) */
export const ORDER_LUT = lut([
  [0, 52, 40, 120],
  [0.35, 70, 90, 200],
  [0.6, 40, 190, 200],
  [0.8, 160, 230, 140],
  [1, 255, 214, 90],
]);

export const SPECIES_RGB: [number, number, number][] = [
  [0.36, 0.78, 1.0],
  [1.0, 0.66, 0.26],
  [0.7, 0.55, 1.0],
];
export const SPECIES_CSS = ['#5cc8ff', '#ffa842', '#b38cff'];
export const BIG_RGB: [number, number, number] = [1.0, 0.93, 0.78];
