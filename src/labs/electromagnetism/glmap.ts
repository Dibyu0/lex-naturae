/**
 * GPU field map: electric potential heatmap (diverging, red + / blue −) with
 * anti-aliased equipotentials, optional |E| or |B| maps, and magnetic field
 * lines drawn as contours of the wires' vector potential A_z (exact closed
 * loops whose spacing is ∝ 1/|B|). All sources are summed per pixel from a
 * 128×2 RGBA32F data texture.
 */
import { FULLSCREEN_VS, FullscreenQuad, Program } from '../../core/gl';
import type { Camera2D } from '../../core/camera';
import { POT_REF } from './engine';
import type { World } from './engine';

export const MAX_ITEMS = 128;

const FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
out vec4 outColor;
uniform sampler2D uData;
uniform int uN;
uniform vec2 uRes;
uniform vec2 uCenter;
uniform float uZoom;
uniform vec2 uEext;
uniform float uSoft2;
uniform int uMode;
uniform float uShowMap, uShowCont, uShowB;
uniform float uVs, uUmax, uLevels, uLin;
uniform float uEs, uEmax, uBs, uBmax, uDA;
const float PI = 3.14159265359;
const float POT_REF = ${POT_REF.toFixed(1)};

float Fs(float t, float w2, float aw){ return t*log(t*t+w2) - 2.0*t + 2.0*aw*atan(t/aw); }

vec3 divergent(float t){
  float a = abs(t);
  vec3 c;
  if (t >= 0.0) {
    c = mix(vec3(0.020,0.027,0.043), vec3(0.30,0.035,0.07), smoothstep(0.0,0.30,a));
    c = mix(c, vec3(0.80,0.17,0.10), smoothstep(0.25,0.62,a));
    c = mix(c, vec3(1.0,0.60,0.30), smoothstep(0.58,0.90,a));
    c = mix(c, vec3(1.0,0.93,0.82), smoothstep(0.88,1.0,a));
  } else {
    c = mix(vec3(0.020,0.027,0.043), vec3(0.03,0.09,0.30), smoothstep(0.0,0.30,a));
    c = mix(c, vec3(0.10,0.38,0.90), smoothstep(0.25,0.62,a));
    c = mix(c, vec3(0.42,0.80,1.0), smoothstep(0.58,0.90,a));
    c = mix(c, vec3(0.86,0.96,1.0), smoothstep(0.88,1.0,a));
  }
  return c;
}
vec3 emap(float t){
  t = clamp(t, 0.0, 1.0);
  vec3 c = mix(vec3(0.02,0.027,0.043), vec3(0.20,0.05,0.32), smoothstep(0.0,0.3,t));
  c = mix(c, vec3(0.72,0.14,0.42), smoothstep(0.25,0.6,t));
  c = mix(c, vec3(1.0,0.55,0.18), smoothstep(0.55,0.85,t));
  c = mix(c, vec3(1.0,0.95,0.70), smoothstep(0.85,1.0,t));
  return c;
}
vec3 bmap(float t){
  t = clamp(t, 0.0, 1.0);
  vec3 c = mix(vec3(0.02,0.027,0.043), vec3(0.015,0.09,0.12), smoothstep(0.0,0.35,t));
  c = mix(c, vec3(0.03,0.30,0.36), smoothstep(0.3,0.7,t));
  c = mix(c, vec3(0.20,0.66,0.58), smoothstep(0.65,0.92,t));
  c = mix(c, vec3(0.80,1.0,0.92), smoothstep(0.92,1.0,t));
  return c;
}
float aaLine(float c, float halfw){
  float fw = fwidth(c);
  float d = abs(fract(c + 0.5) - 0.5) / max(fw, 1e-6);
  float l = 1.0 - smoothstep(halfw - 0.5, halfw + 0.6, d);
  return l * (1.0 - smoothstep(0.16, 0.42, fw));
}
void main(){
  vec2 p = uCenter + (gl_FragCoord.xy - 0.5*uRes) / uZoom;
  float V = 0.0, A = 0.0;
  vec2 E = vec2(0.0), B = vec2(0.0);
  for (int i = 0; i < ${MAX_ITEMS}; i++) {
    if (i >= uN) break;
    vec4 a = texelFetch(uData, ivec2(i, 0), 0);
    vec4 b = texelFetch(uData, ivec2(i, 1), 0);
    int k = int(a.w + 0.5);
    if (k == 0) {
      vec2 d = p - a.xy;
      float r2 = dot(d, d) + uSoft2;
      float ir = inversesqrt(r2);
      V += a.z * ir;
      E += a.z * d * (ir*ir*ir);
    } else if (k == 1) {
      vec2 tv = b.xy - a.xy;
      float L = max(length(tv), 1e-6);
      vec2 t = tv / L;
      vec2 n = vec2(-t.y, t.x);
      vec2 pa = p - a.xy;
      float up = dot(pa, t);
      float um = up - L;
      float w = dot(pa, n);
      float aw = max(abs(w), 1e-5);
      float w2 = w*w + 1e-6;
      V += -a.z * (Fs(up, w2, aw) - Fs(um, w2, aw)) + 2.0 * a.z * L * log(POT_REF);
      vec2 e1 = a.xy - p, e2 = b.xy - p;
      float ang = atan(e1.x*e2.y - e1.y*e2.x, dot(e1, e2));
      E += a.z * (log((up*up + w2) / (um*um + w2)) * t + 2.0 * ang * n);
    } else if (k == 2) {
      vec2 d = p - a.xy;
      float r2 = dot(d, d);
      float R2 = b.z * b.z;
      float lam = PI * R2 * a.z;
      if (r2 < R2) { V += 2.0 * lam * log(POT_REF / b.z) + PI * a.z * (R2 - r2); E += 2.0 * PI * a.z * d; }
      else { V += lam * log(POT_REF * POT_REF / r2); E += 2.0 * PI * a.z * R2 * d / r2; }
    } else {
      vec2 d = p - a.xy;
      float r2 = dot(d, d) + 1e-4;
      A += -0.5 * a.z * log(r2);
      B += a.z * vec2(-d.y, d.x) / r2;
    }
  }
  V -= dot(uEext, p);
  E += uEext;

  vec3 col = vec3(0.020, 0.027, 0.043);
  float u = uLin > 0.5 ? V / uVs : asinh(V / uVs);
  if (uShowMap > 0.5) {
    if (uMode == 0) {
      float tt = clamp(u / uUmax, -1.0, 1.0);
      tt = sign(tt) * pow(abs(tt), 0.85);
      col = divergent(tt);
    } else if (uMode == 1) {
      col = emap(log(1.0 + length(E) / uEs) / log(1.0 + uEmax / uEs));
    } else {
      col = bmap(log(1.0 + length(B) / uBs) / log(1.0 + uBmax / uBs));
    }
  }
  if (uShowCont > 0.5) {
    float c = u * uLevels / uUmax;
    float l = aaLine(c, 0.7);
    float lum = dot(col, vec3(0.3, 0.55, 0.15));
    vec3 lc = mix(vec3(0.85, 0.9, 1.0), col * 1.5 + 0.18, 0.45);
    col = mix(col, lc, l * (0.42 + 0.25 * (1.0 - lum)));
    float fw0 = max(fwidth(c), 1e-6);
    float z0 = (1.0 - smoothstep(0.6, 1.7, abs(c) / fw0)) * (1.0 - smoothstep(0.2, 0.5, fw0));
    col = mix(col, vec3(0.92, 0.95, 1.0), z0 * 0.55);
  }
  if (uShowB > 0.5 && uDA > 0.0) {
    float lb = aaLine(A / uDA, 0.75);
    col = mix(col, vec3(0.40, 1.0, 0.76), lb * 0.62);
  }
  vec2 q = gl_FragCoord.xy / uRes - 0.5;
  col *= 1.0 - 0.42 * dot(q, q);
  col += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
  outColor = vec4(max(col, 0.0), 1.0);
}`;

export interface MapScales {
  Vs: number;
  Umax: number;
  lin: boolean;
  Es: number;
  Emax: number;
  Bs: number;
  Bmax: number;
  dA: number;
}

export interface MapOptions {
  mode: 0 | 1 | 2;
  showMap: boolean;
  showContours: boolean;
  levels: number;
  showB: boolean;
  scales: MapScales;
  soft: number;
}

/** pack sources into the data array; returns the item count */
export function packSources(w: World, data: Float32Array): number {
  let n = 0;
  const put = (x: number, y: number, s: number, k: number, x2: number, y2: number, R: number) => {
    if (n >= MAX_ITEMS) return;
    const i = n * 4, j = (MAX_ITEMS + n) * 4;
    data[i] = x;
    data[i + 1] = y;
    data[i + 2] = s;
    data[i + 3] = k;
    data[j] = x2;
    data[j + 1] = y2;
    data[j + 2] = R;
    data[j + 3] = 0;
    n++;
  };
  for (const s of w.strips) put(s.x1, s.y1, s.sigma, 1, s.x2, s.y2, 0);
  for (const d of w.discs) put(d.x, d.y, d.rho, 2, 0, 0, d.R);
  for (const wi of w.wires) put(wi.x, wi.y, wi.I, 3, 0, 0, 0);
  for (const c of w.charges) put(c.x, c.y, c.q, 0, 0, 0, 0);
  return n;
}

/** robust auto-scaling of the colour maps from a coarse sample of the view */
export function computeScales(w: World, cam: Camera2D, soft: number, density: number): MapScales {
  const [x0, y0, x1, y1] = cam.bounds();
  const Vs: number[] = [], Es: number[] = [], Bs: number[] = [];
  const f = new Float64Array(8);
  const NX = 24, NY = 15;
  for (let j = 0; j < NY; j++)
    for (let i = 0; i < NX; i++) {
      const x = x0 + ((i + 0.5) / NX) * (x1 - x0), y = y0 + ((j + 0.5) / NY) * (y1 - y0);
      Vs.push(Math.abs(w.potential(x, y, 0, soft)));
      w.fieldAt(x, y, 0, w.t, f, soft, null, false);
      Es.push(Math.hypot(f[0], f[1]));
      Bs.push(Math.hypot(f[3], f[4]));
    }
  const q = (a: number[], p: number) => {
    const s = a.slice().sort((u, v) => u - v);
    return s[Math.min(s.length - 1, Math.floor(p * s.length))];
  };
  const lin = w.charges.length === 0 && w.wires.length === 0 && w.discs.length === 0;
  let vs: number, umax: number;
  const v50 = q(Vs, 0.5), v98 = q(Vs, 0.985);
  if (lin) {
    vs = Math.max(v98, 1e-6);
    umax = 1;
  } else {
    vs = Math.max(v50 * 0.6, v98 * 0.04, 1e-6);
    let peak = 0;
    for (const c of w.charges) peak = Math.max(peak, Math.abs(c.q) / 0.3);
    peak = Math.max(peak, v98 * 2.5);
    umax = Math.asinh(peak / vs);
  }
  const e50 = q(Es, 0.5), e98 = q(Es, 0.985);
  const b50 = q(Bs, 0.5), b98 = q(Bs, 0.985);
  let Imax = 0;
  for (const wi of w.wires) Imax = Math.max(Imax, Math.abs(wi.I));
  return {
    Vs: vs,
    Umax: Math.max(umax, 1e-6),
    lin,
    Es: Math.max(e50 * 0.5, 1e-6),
    Emax: Math.max(e98 * 3, 1e-5),
    Bs: Math.max(b50 * 0.5, 1e-6),
    Bmax: Math.max(b98 * 3, 1e-5),
    dA: Imax > 0 ? (Imax * 0.75) / Math.max(0.25, density) : 0,
  };
}

export class FieldMapGL {
  ok = false;
  private gl: WebGL2RenderingContext | null = null;
  private prog: Program | null = null;
  private quad: FullscreenQuad | null = null;
  private tex: WebGLTexture | null = null;
  readonly data = new Float32Array(MAX_ITEMS * 2 * 4);

  constructor(readonly canvas: HTMLCanvasElement) {
    try {
      const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true, alpha: false, premultipliedAlpha: false });
      if (!gl) return;
      this.gl = gl;
      this.prog = new Program(gl, FULLSCREEN_VS, FS);
      this.quad = new FullscreenQuad(gl);
      this.tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, MAX_ITEMS, 2, 0, gl.RGBA, gl.FLOAT, this.data);
      this.ok = true;
    } catch (e) {
      console.warn('Electromagnetism: WebGL2 field map unavailable, using CPU fallback', e);
      this.ok = false;
    }
  }

  render(w: World, cam: Camera2D, scale: number, o: MapOptions) {
    const gl = this.gl;
    if (!this.ok || !gl || !this.prog || !this.quad) return;
    if (gl.isContextLost()) return;
    const W = this.canvas.width, H = this.canvas.height;
    if (W < 2 || H < 2) return;
    const n = packSources(w, this.data);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, MAX_ITEMS, 2, gl.RGBA, gl.FLOAT, this.data);
    const s = o.scales;
    this.prog
      .use()
      .tex('uData', this.tex!, 0)
      .i('uN', n)
      .f('uRes', W, H)
      .f('uCenter', cam.cx, cam.cy)
      .f('uZoom', cam.zoom * scale)
      .f('uEext', w.extEx, w.extEy)
      .f('uSoft2', o.soft * o.soft)
      .i('uMode', o.mode)
      .f('uShowMap', o.showMap ? 1 : 0)
      .f('uShowCont', o.showContours ? 1 : 0)
      .f('uShowB', o.showB ? 1 : 0)
      .f('uVs', s.Vs)
      .f('uUmax', s.Umax)
      .f('uLevels', o.levels)
      .f('uLin', s.lin ? 1 : 0)
      .f('uEs', s.Es)
      .f('uEmax', s.Emax)
      .f('uBs', s.Bs)
      .f('uBmax', s.Bmax)
      .f('uDA', s.dA);
    this.quad.draw(null, W, H);
  }

  dispose() {
    const gl = this.gl;
    if (!gl) return;
    this.prog?.dispose();
    this.quad?.dispose();
    if (this.tex) gl.deleteTexture(this.tex);
    gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}
