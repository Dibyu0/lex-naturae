/**
 * Relativistic flight through a 3-D starfield (WebGL2 point sprites, additive blending).
 *
 * Stars are at rest in the galaxy frame. The ship moves along +z with velocity β. For each star
 * the rest-frame direction n (from the ship's current position to the star) is aberrated,
 *   cos θ′ = (cos θ + β)/(1 + β cos θ),  azimuth unchanged,
 * its blackbody temperature is Doppler shifted, T′ = D T with D = γ(1 + β cos θ) = 1/(γ(1 − β cos θ′)),
 * and its visible-band flux follows the exact point-source law F′ν′ = D·Fν(ν′/D) (or a D^k power law).
 */
import { Program } from '../../core/gl';
import { aberrate, BB_TMAX, BB_TMIN, blackbodyLUT, dopplerRest, gammaOf, lutIndex, toSRGB8 } from './engine';

const MONO = '"JetBrains Mono", ui-monospace, monospace';
const SANS = 'Inter, system-ui, sans-serif';
const LUT_N = 1024;
const BOX_R = 24; // half-size of the periodic box of nearby stars (ly)
const EXPOSURE = 300;

export interface FlightOptions {
  aberr: boolean;
  doppler: boolean;
  head: boolean;
  law: string; // 'exact' | '2' | '3' | '4'
  proj: string; // 'persp' | 'aitoff'
  fov: number; // degrees (horizontal)
  rings: boolean;
  targetLy: number;
}

const VS = `#version 300 es
precision highp float;
layout(location=0) in vec4 aPos;
layout(location=1) in vec2 aProp;
uniform float uBeta, uGamma, uShipZ, uBoxR, uFocal, uAspect, uDpr, uExposure;
uniform float uAberr, uDoppler, uHead, uLaw, uLutN, uAitoff;
uniform vec2 uAitScale;
uniform mat3 uRot;
uniform sampler2D uLut;
out vec3 vColor;
out float vI;
vec4 lut(float T){
  float f = (log(clamp(T, ${BB_TMIN.toFixed(1)}, ${BB_TMAX.toFixed(1)})) - log(${BB_TMIN.toFixed(1)})) / (log(${BB_TMAX.toFixed(1)}) - log(${BB_TMIN.toFixed(1)}));
  return texelFetch(uLut, ivec2(int(f * (uLutN - 1.0) + 0.5), 0), 0);
}
void main(){
  vec3 rel; float flux;
  if (aPos.w < 0.5) { rel = aPos.xyz; flux = pow(10.0, aProp.x); }
  else {
    rel = aPos.xyz - vec3(0.0, 0.0, uShipZ);
    if (aPos.w < 1.5) rel.z = mod(rel.z + uBoxR, 2.0 * uBoxR) - uBoxR;
    flux = pow(10.0, aProp.x) / max(dot(rel, rel), 0.09);
  }
  vec3 n = normalize(rel);
  float c = clamp(n.z, -1.0, 1.0);
  float D = uGamma * (1.0 + uBeta * c);
  float cp = uAberr > 0.5 ? (c + uBeta) / (1.0 + uBeta * c) : c;
  float s = sqrt(max(1.0 - c * c, 1e-14));
  float sp = sqrt(max(1.0 - cp * cp, 0.0));
  vec3 np = vec3(n.xy * (sp / s), cp);
  float T = aProp.y;
  float Tp = uDoppler > 0.5 ? T * D : T;
  float f = 1.0;
  if (uLaw < 0.5) {
    if (uHead > 0.5) f *= D;
    if (uDoppler > 0.5) f *= pow(10.0, clamp(lut(Tp).a - lut(T).a, -30.0, 30.0)) / (D * D * D);
  } else if (uHead > 0.5) f *= pow(D, uLaw);
  float I = flux * f * uExposure;
  vec3 col = lut(Tp).rgb;
  vec3 v = uRot * np;
  vec2 p;
  if (uAitoff > 0.5) {
    float lon = atan(v.x, v.z);
    float lat = asin(clamp(v.y, -1.0, 1.0));
    float al = acos(clamp(cos(lat) * cos(lon * 0.5), -1.0, 1.0));
    float sc = al < 1e-5 ? 1.0 : sin(al) / al;
    p = vec2(2.0 * cos(lat) * sin(lon * 0.5) / sc / 3.14159265, sin(lat) / sc / 1.5707963) * uAitScale;
  } else {
    if (v.z < 1e-3) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vColor = vec3(0.0); vI = 0.0; return; }
    p = vec2(v.x / v.z * uFocal, v.y / v.z * uFocal * uAspect);
  }
  float a = min(I, 1.0);
  float size = I < 1.0 ? 1.6 + 0.6 * I : clamp(2.2 + 3.2 * log2(I) + 0.6 * sqrt(I), 2.2, 40.0);
  // sRGB-ish encoding of the chromaticity; bright stars saturate to white at the core
  vColor = pow(col, vec3(1.0 / 2.2)) * a;
  vI = I;
  gl_PointSize = size * uDpr;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const FS = `#version 300 es
precision highp float;
in vec3 vColor;
in float vI;
out vec4 outColor;
void main(){
  vec2 d = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(d, d);
  if (r2 > 1.0) discard;
  float core = exp(-r2 * 16.0);
  float halo = exp(-r2 * 4.5) * 0.28;
  float spikes = 0.0;
  if (vI > 8.0) spikes = (exp(-abs(d.x) * 38.0) + exp(-abs(d.y) * 38.0)) * (1.0 - sqrt(r2)) * 0.5;
  float w = clamp((vI - 2.0) / 30.0, 0.0, 0.7);
  vec3 c = mix(vColor, vec3(length(vColor) * 0.6), w * core);
  outColor = vec4(c * (core + halo + spikes), 1.0);
}`;

/** deterministic PRNG */
function prng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class FlightView {
  readonly canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private prog: Program | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private vbo: WebGLBuffer | null = null;
  private lutTex: WebGLTexture | null = null;
  private count = 0;
  private data = new Float32Array(0);
  readonly lut: Float32Array;
  yaw = 0;
  pitch = 0;
  phi = 0;
  phiTarget = 0;
  tau = 0;
  tE = 0;
  dist = 0;
  arrived: { tau: number; t: number } | null = null;
  private w = 1;
  private h = 1;
  private dpr = 1;
  private builtN = -1;
  glError = '';
  /** target star (galaxy frame, ly): slightly off-axis so its drift is visible */
  readonly targetOff: [number, number] = [0.18, 0.1];

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.lut = blackbodyLUT(LUT_N);
    try {
      const gl = canvas.getContext('webgl2', { antialias: false, premultipliedAlpha: false, preserveDrawingBuffer: true, alpha: false });
      if (gl) {
        this.gl = gl;
        this.prog = new Program(gl, VS, FS);
        this.vao = gl.createVertexArray();
        this.vbo = gl.createBuffer();
        this.lutTex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, this.lutTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, LUT_N, 1, 0, gl.RGBA, gl.FLOAT, this.lut);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      }
    } catch (e) {
      this.glError = String(e);
      this.gl = null;
      console.warn('relativity: WebGL2 starfield unavailable, using Canvas 2D fallback', e);
    }
  }

  get hasGL() {
    return !!this.gl;
  }
  get beta() {
    return Math.tanh(this.phi);
  }

  logY(T: number) {
    return this.lut[lutIndex(T, LUT_N) * 4 + 3];
  }

  dispose() {
    const gl = this.gl;
    if (!gl) return;
    gl.deleteBuffer(this.vbo);
    gl.deleteVertexArray(this.vao);
    gl.deleteTexture(this.lutTex);
    this.prog?.dispose();
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    this.gl = null;
  }

  resize(w: number, h: number, dpr: number) {
    this.w = w;
    this.h = h;
    this.dpr = dpr;
    this.canvas.width = Math.max(1, Math.round(w * dpr));
    this.canvas.height = Math.max(1, Math.round(h * dpr));
  }

  resetTrip() {
    this.tau = 0;
    this.tE = 0;
    this.dist = 0;
    this.arrived = null;
  }

  /** build the star catalogue: nearby 3-D stars (periodic box), distant stars, Milky-Way haze, target */
  build(n: number, targetLy: number, seed = 2024) {
    const rnd = prng(seed);
    const nNear = Math.round(n * 0.4), nFar = n - nNear, nDust = Math.round(n * 1.6);
    const total = nNear + nFar + nDust + 1;
    const d = new Float32Array(total * 6);
    let k = 0;
    const put = (x: number, y: number, z: number, w: number, logL: number, T: number) => {
      d[k++] = x; d[k++] = y; d[k++] = z; d[k++] = w; d[k++] = logL; d[k++] = T;
    };
    const U = (a: number, b: number) => a + (b - a) * rnd();
    // main-sequence-ish mix for the local neighbourhood (log L in L☉, T in K)
    const nearStar = (): [number, number] => {
      const u = rnd();
      if (u < 0.7) return [U(-3, -1.3), U(2700, 3800)];
      if (u < 0.82) return [U(-1, -0.4), U(3900, 5200)];
      if (u < 0.9) return [U(-0.25, 0.2), U(5300, 6000)];
      if (u < 0.95) return [U(0.2, 0.7), U(6000, 7400)];
      if (u < 0.97) return [U(0.9, 1.6), U(7500, 10000)];
      if (u < 0.985) return [U(-3.5, -2), U(6000, 20000)];
      if (u < 0.995) return [U(1.6, 2.5), U(3900, 4800)];
      return [U(2.5, 4), U(11000, 28000)];
    };
    // naked-eye stars are dominated by luminous hot stars and giants
    const farT = () => {
      const u = rnd();
      if (u < 0.2) return U(11000, 25000);
      if (u < 0.42) return U(7500, 10000);
      if (u < 0.57) return U(6000, 7500);
      if (u < 0.67) return U(5200, 6000);
      if (u < 0.92) return U(4000, 5000);
      return U(3200, 3700);
    };
    // galactic frame (tilted relative to the flight direction)
    const nG = norm([0.42, 0.82, 0.38]);
    const e1 = norm(cross(nG, [0, 0, 1]));
    const e2 = cross(nG, e1);
    const laplace = (s: number) => {
      const u = rnd() - 0.5;
      return -s * Math.sign(u) * Math.log(1 - 2 * Math.abs(u));
    };
    const galDir = (sb: number, bulge: boolean): [number, number, number] => {
      const l = bulge ? 0.9 + 0.55 * gauss(rnd) : rnd() * Math.PI * 2;
      const b = bulge ? 0.22 * gauss(rnd) : laplace(sb);
      const cb = Math.cos(b), sb2 = Math.sin(b);
      return [
        cb * (Math.cos(l) * e1[0] + Math.sin(l) * e2[0]) + sb2 * nG[0],
        cb * (Math.cos(l) * e1[1] + Math.sin(l) * e2[1]) + sb2 * nG[1],
        cb * (Math.cos(l) * e1[2] + Math.sin(l) * e2[2]) + sb2 * nG[2],
      ];
    };
    const iso = (): [number, number, number] => {
      const z = rnd() * 2 - 1, a = rnd() * Math.PI * 2, r = Math.sqrt(1 - z * z);
      return [r * Math.cos(a), r * Math.sin(a), z];
    };
    for (let i = 0; i < nNear; i++) {
      let x = 0, y = 0;
      do {
        x = U(-BOX_R, BOX_R);
        y = U(-BOX_R, BOX_R);
      } while (x * x + y * y < 1.2);
      const [logL, T] = nearStar();
      put(x, y, U(-BOX_R, BOX_R), 1, logL, T);
    }
    for (let i = 0; i < nFar; i++) {
      const dir = rnd() < 0.55 ? iso() : galDir(0.1, rnd() < 0.15);
      // Euclidean source counts N(>F) ∝ F^(−3/2): F = F₀ u^(−2/3); ~1 % brighter than I = 1 (≈ naked-eye bright stars)
      const f = Math.min(0.2, 1.7e-4 * Math.pow(rnd(), -2 / 3));
      put(dir[0], dir[1], dir[2], 0, Math.log10(f), farT());
    }
    for (let i = 0; i < nDust; i++) {
      const dir = galDir(0.06, rnd() < 0.3);
      put(dir[0], dir[1], dir[2], 0, Math.log10(U(4e-5, 1.8e-4)), U(3800, 7500));
    }
    // the target: a Sun-like star (α Cen A: 1.52 L☉, 5790 K)
    put(this.targetOff[0], this.targetOff[1], targetLy, 2, Math.log10(1.52), 5790);
    this.data = d;
    this.count = total;
    this.builtN = n;
    const gl = this.gl;
    if (gl) {
      gl.bindVertexArray(this.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.bufferData(gl.ARRAY_BUFFER, d, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 24, 16);
      gl.bindVertexArray(null);
    }
  }

  /** move the target star when its distance parameter changes */
  setTarget(targetLy: number) {
    if (this.count === 0) return;
    const i = (this.count - 1) * 6;
    this.data[i + 2] = targetLy;
    const gl = this.gl;
    if (gl) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, i * 4, this.data.subarray(i, i + 6));
    }
  }

  ensure(n: number, targetLy: number) {
    if (n !== this.builtN) this.build(n, targetLy);
  }

  /** dt: sim seconds; warp: ship years per second */
  update(dt: number, warp: number, targetLy: number) {
    // throttle response: rapidity relaxes toward the set value (~1.5 s)
    const k = 1 - Math.exp(-dt * 1.6);
    this.phi += (this.phiTarget - this.phi) * k;
    if (Math.abs(this.phiTarget - this.phi) < 1e-5) this.phi = this.phiTarget;
    const dtau = warp * dt;
    this.tau += dtau;
    this.tE += Math.cosh(this.phi) * dtau;
    this.dist += Math.sinh(this.phi) * dtau;
    if (!this.arrived && this.dist >= targetLy) this.arrived = { tau: this.tau, t: this.tE };
  }

  private basis(): [number[], number[], number[]] {
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), spp = Math.sin(this.pitch);
    const f = [sy * cp, spp, cy * cp];
    const r = [cy, 0, -sy];
    const u = cross(f, r);
    return [r, u, f];
  }

  private projParams(o: FlightOptions) {
    const focal = 1 / Math.tan(((Math.max(20, Math.min(170, o.fov)) * Math.PI) / 180) / 2);
    const aspect = this.w / Math.max(1, this.h);
    const We = Math.min(this.w * 0.94, 2 * (this.h - 150) * 0.98);
    return { focal, aspect, ax: We / this.w, ay: We / 2 / Math.max(1, this.h) };
  }

  /** project a ship-frame direction to CSS pixels (or null) */
  project(n: [number, number, number], o: FlightOptions): [number, number] | null {
    const [r, u, f] = this.basis();
    const v = [dot(r, n), dot(u, n), dot(f, n)];
    const P = this.projParams(o);
    let px: number, py: number;
    if (o.proj === 'aitoff') {
      const lon = Math.atan2(v[0], v[2]);
      const lat = Math.asin(Math.max(-1, Math.min(1, v[1])));
      const al = Math.acos(Math.cos(lat) * Math.cos(lon / 2));
      const sc = al < 1e-5 ? 1 : Math.sin(al) / al;
      px = ((2 * Math.cos(lat) * Math.sin(lon / 2)) / sc / Math.PI) * P.ax;
      py = (Math.sin(lat) / sc / (Math.PI / 2)) * P.ay;
    } else {
      if (v[2] < 1e-3) return null;
      px = (v[0] / v[2]) * P.focal;
      py = (v[1] / v[2]) * P.focal * P.aspect;
    }
    return [(px * 0.5 + 0.5) * this.w, (0.5 - py * 0.5) * this.h];
  }

  /** ship-frame direction of a rest-frame direction (aberration if enabled) */
  aberrDir(n: [number, number, number], o: FlightOptions): [number, number, number] {
    const b = this.beta;
    const c = n[2];
    const cp = o.aberr ? aberrate(c, b) : c;
    const s = Math.sqrt(Math.max(1e-14, 1 - c * c)), sp = Math.sqrt(Math.max(0, 1 - cp * cp));
    return [(n[0] * sp) / s, (n[1] * sp) / s, cp];
  }

  render(o: FlightOptions, ctx2d: CanvasRenderingContext2D | null) {
    const gl = this.gl;
    const b = this.beta, g = gammaOf(b);
    if (!gl || !this.prog) {
      if (ctx2d) this.renderFallback(ctx2d, o);
      return;
    }
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.016, 0.02, 0.035, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    const P = this.projParams(o);
    const [r, u, f] = this.basis();
    // column-major matrix whose rows are r, u, f
    const M = new Float32Array([r[0], u[0], f[0], r[1], u[1], f[1], r[2], u[2], f[2]]);
    const p = this.prog.use();
    p.f('uBeta', b).f('uGamma', g).f('uShipZ', this.dist).f('uBoxR', BOX_R).f('uFocal', P.focal).f('uAspect', P.aspect).f('uDpr', this.dpr).f('uExposure', EXPOSURE);
    p.f('uAberr', o.aberr ? 1 : 0).f('uDoppler', o.doppler ? 1 : 0).f('uHead', o.head ? 1 : 0).f('uLaw', o.law === 'exact' ? 0 : +o.law).f('uLutN', LUT_N).f('uAitoff', o.proj === 'aitoff' ? 1 : 0).f('uAitScale', P.ax, P.ay);
    gl.uniformMatrix3fv(p.loc('uRot'), false, M);
    p.tex('uLut', this.lutTex!, 0);
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.POINTS, 0, this.count);
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
  }

  /** brightness factor of a star (CPU version of the shader) */
  factor(T: number, D: number, o: FlightOptions) {
    if (o.law !== 'exact') return o.head ? Math.pow(D, +o.law) : 1;
    let f = 1;
    if (o.head) f *= D;
    if (o.doppler) f *= Math.pow(10, Math.max(-30, Math.min(30, this.logY(T * D) - this.logY(T)))) / (D * D * D);
    return f;
  }

  private renderFallback(ctx: CanvasRenderingContext2D, o: FlightOptions) {
    const b = this.beta;
    ctx.fillStyle = '#04050a';
    ctx.fillRect(0, 0, this.w, this.h);
    const d = this.data;
    ctx.globalCompositeOperation = 'lighter';
    const stride = Math.max(1, Math.floor(this.count / 6000));
    for (let i = 0; i < this.count; i += stride) {
      const j = i * 6;
      let x = d[j], y = d[j + 1], z = d[j + 2];
      const w = d[j + 3];
      let flux = Math.pow(10, d[j + 4]);
      if (w > 0.5) {
        z -= this.dist;
        if (w < 1.5) z = ((((z + BOX_R) % (2 * BOX_R)) + 2 * BOX_R) % (2 * BOX_R)) - BOX_R;
        flux /= Math.max(x * x + y * y + z * z, 0.09);
      }
      const L = Math.hypot(x, y, z) || 1;
      x /= L; y /= L; z /= L;
      const D = dopplerRest(z, b);
      const T = o.doppler ? d[j + 5] * D : d[j + 5];
      const I = flux * this.factor(d[j + 5], D, o) * EXPOSURE;
      if (I < 0.03) continue;
      const pr = this.project(this.aberrDir([x, y, z], o), o);
      if (!pr) continue;
      const li = lutIndex(T, LUT_N) * 4;
      const a = Math.min(1, I);
      ctx.fillStyle = `rgba(${toSRGB8(this.lut[li])},${toSRGB8(this.lut[li + 1])},${toSRGB8(this.lut[li + 2])},${a})`;
      const s = I < 1 ? 1.5 : Math.min(8, 1.5 + Math.log2(I));
      ctx.fillRect(pr[0] - s / 2, pr[1] - s / 2, s, s);
    }
    ctx.globalCompositeOperation = 'source-over';
  }

  // ─────────────────────────────── overlay HUD (2D canvas on top)
  drawOverlay(ctx: CanvasRenderingContext2D, o: FlightOptions, accent: string, caption: string | null) {
    const W = this.w, H = this.h;
    const b = this.beta, g = gammaOf(b);
    ctx.lineCap = 'round';
    // all-sky frame
    if (o.proj === 'aitoff') {
      ctx.strokeStyle = 'rgba(160,175,205,0.22)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      const P = this.projParams(o);
      ctx.ellipse(W / 2, H / 2, (P.ax * W) / 2, (P.ay * H) / 2, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.font = `600 10px ${SANS}`;
      ctx.fillStyle = 'rgba(200,210,235,0.5)';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText('AHEAD', W / 2, H / 2 + (P.ay * H) / 2 + 6);
      ctx.fillText('BEHIND', W / 2 - (P.ax * W) / 2 + 30, H / 2 + 6);
      ctx.fillText('BEHIND', W / 2 + (P.ax * W) / 2 - 30, H / 2 + 6);
    }
    // aberration rings: rest-frame polar angles mapped into the ship frame
    if (o.rings) {
      for (const th of [30, 60, 90, 120, 150]) {
        const c = Math.cos((th * Math.PI) / 180);
        const cp = o.aberr ? aberrate(c, b) : c;
        const sp = Math.sqrt(Math.max(0, 1 - cp * cp));
        ctx.strokeStyle = th === 90 ? 'rgba(250,204,21,0.55)' : 'rgba(167,139,250,0.28)';
        ctx.lineWidth = th === 90 ? 1.3 : 1;
        ctx.setLineDash(th === 90 ? [] : [3, 5]);
        ctx.beginPath();
        let pen = false;
        let lab: [number, number] | null = null;
        for (let k = 0; k <= 160; k++) {
          const a = (k / 160) * Math.PI * 2;
          const pr = this.project([sp * Math.cos(a), sp * Math.sin(a), cp], o);
          if (!pr || (pen && Math.abs(pr[0] - (lab ? lab[0] : pr[0])) > W * 0.5)) {
            pen = false;
            if (!pr) continue;
          }
          if (pen) ctx.lineTo(pr[0], pr[1]);
          else ctx.moveTo(pr[0], pr[1]);
          pen = true;
          lab = pr;
        }
        ctx.stroke();
        ctx.setLineDash([]);
        const pl = this.project([sp * Math.cos(-0.9), sp * Math.sin(-0.9), cp], o);
        if (pl && pl[0] > 80 && pl[0] < W - 60 && pl[1] > 90 && pl[1] < H - 90) {
          ctx.font = `10px ${MONO}`;
          ctx.fillStyle = th === 90 ? 'rgba(250,204,21,0.85)' : 'rgba(167,139,250,0.7)';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          ctx.fillText(`${th}° rest → ${((Math.acos(cp) * 180) / Math.PI).toFixed(1)}°`, pl[0] + 6, pl[1]);
        }
      }
    }
    // reticle on the direction of motion
    const fw = this.project([0, 0, 1], o);
    if (fw) {
      ctx.strokeStyle = 'rgba(250,204,21,0.7)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(fw[0], fw[1], 9, 0, Math.PI * 2);
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        ctx.moveTo(fw[0] + dx * 13, fw[1] + dy * 13);
        ctx.lineTo(fw[0] + dx * 22, fw[1] + dy * 22);
      }
      ctx.stroke();
    }
    // target marker
    const rz = o.targetLy - this.dist;
    const tr: [number, number, number] = [this.targetOff[0], this.targetOff[1], rz];
    const tl = Math.hypot(...tr);
    const tn: [number, number, number] = [tr[0] / tl, tr[1] / tl, tr[2] / tl];
    const tpr = this.project(this.aberrDir(tn, o), o);
    if (tpr) {
      const D = dopplerRest(tn[2], b);
      ctx.strokeStyle = 'rgba(134,239,172,0.85)';
      ctx.lineWidth = 1.2;
      const s = 14;
      ctx.beginPath();
      for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        ctx.moveTo(tpr[0] + sx * s, tpr[1] + sy * (s - 6));
        ctx.lineTo(tpr[0] + sx * s, tpr[1] + sy * s);
        ctx.lineTo(tpr[0] + sx * (s - 6), tpr[1] + sy * s);
      }
      ctx.stroke();
      ctx.font = `10.5px ${MONO}`;
      ctx.fillStyle = 'rgba(134,239,172,0.95)';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(`TARGET · ${rz > 0 ? rz.toFixed(2) + ' ly ahead' : 'passed'} · D = ${D.toFixed(3)} · T′ = ${o.doppler ? (5790 * D).toFixed(0) : '5790'} K`, tpr[0] + 20, tpr[1] - 2);
    }

    // instrument panel (bottom-left)
    const px = 78, pw = Math.min(390, W - 120), ph = 168;
    const py = H - ph - 74;
    ctx.fillStyle = 'rgba(8,10,16,0.78)';
    ctx.strokeStyle = 'rgba(250,204,21,0.28)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(px, py, pw, ph, 8);
    ctx.fill();
    ctx.stroke();
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.font = `600 22px ${MONO}`;
    ctx.fillStyle = accent;
    ctx.fillText(`β ${b.toFixed(b > 0.99 ? 4 : 3)}`, px + 14, py + 32);
    ctx.fillStyle = '#e8edf8';
    ctx.fillText(`γ ${g < 100 ? g.toFixed(3) : g.toExponential(2)}`, px + 160, py + 32);
    ctx.font = `10px ${MONO}`;
    ctx.fillStyle = 'rgba(200,210,235,0.6)';
    ctx.fillText(`φ = artanh β = ${Math.atanh(Math.min(b, 0.9999999)).toFixed(3)}`, px + 14, py + 48);
    // throttle bar (in rapidity, which adds linearly)
    const bw = pw - 28;
    const fr = Math.min(1, this.phi / Math.atanh(0.999));
    const ft = Math.min(1, this.phiTarget / Math.atanh(0.999));
    ctx.fillStyle = 'rgba(255,255,255,0.06)';
    ctx.fillRect(px + 14, py + 56, bw, 6);
    const grd = ctx.createLinearGradient(px + 14, 0, px + 14 + bw, 0);
    grd.addColorStop(0, '#7dd3fc');
    grd.addColorStop(0.6, accent);
    grd.addColorStop(1, '#fb7185');
    ctx.fillStyle = grd;
    ctx.fillRect(px + 14, py + 56, bw * fr, 6);
    ctx.fillStyle = '#fff';
    ctx.fillRect(px + 14 + bw * ft - 1, py + 53, 2, 12);
    ctx.font = `9px ${MONO}`;
    ctx.fillStyle = 'rgba(200,210,235,0.45)';
    for (const v of [0.5, 0.9, 0.99]) {
      const x = px + 14 + (bw * Math.atanh(v)) / Math.atanh(0.999);
      ctx.fillText(String(v), x - 8, py + 76);
    }
    ctx.fillText('0.999', px + 14 + bw - 26, py + 76);
    const Dh = dopplerRest(1, b), Db = dopplerRest(-1, b);
    ctx.font = `10.5px ${MONO}`;
    ctx.fillStyle = 'rgba(220,228,245,0.85)';
    ctx.fillText(`D ahead ${Dh.toFixed(3)}  behind ${Db.toFixed(3)}  · rest 90° → ${((Math.acos(b) * 180) / Math.PI).toFixed(1)}°`, px + 14, py + 94);
    // trip
    const prog = Math.max(0, Math.min(1, this.dist / Math.max(1e-9, o.targetLy)));
    ctx.fillStyle = 'rgba(255,255,255,0.06)';
    ctx.fillRect(px + 14, py + 104, bw, 4);
    ctx.fillStyle = '#86efac';
    ctx.fillRect(px + 14, py + 104, bw * prog, 4);
    ctx.fillStyle = 'rgba(220,228,245,0.85)';
    const tauShow = this.arrived ? this.arrived.tau : this.tau, tShow = this.arrived ? this.arrived.t : this.tE;
    ctx.fillText(`${this.arrived ? 'ARRIVED' : 'en route'} · ${Math.min(this.dist, o.targetLy).toFixed(2)} / ${o.targetLy.toFixed(2)} ly`, px + 14, py + 124);
    ctx.fillStyle = accent;
    ctx.fillText(`ship clock τ = ${fmtYr(tauShow)}`, px + 14, py + 140);
    ctx.fillStyle = '#7dd3fc';
    ctx.fillText(`Earth clock t = ${fmtYr(tShow)}`, px + 200, py + 140);
    ctx.fillStyle = 'rgba(200,210,235,0.6)';
    if (b > 1e-4) ctx.fillText(`whole trip at this β: Earth ${fmtYr(o.targetLy / b)} · ship ${fmtYr(o.targetLy / (b * g))}`, px + 14, py + 157);
    else ctx.fillText('throttle up (W / ↑) to start the trip', px + 14, py + 157);

    if (caption) {
      ctx.font = `600 15px ${SANS}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'alphabetic';
      ctx.lineWidth = 4;
      ctx.strokeStyle = 'rgba(5,7,11,0.8)';
      ctx.strokeText(caption, W / 2, 104);
      ctx.fillStyle = 'rgba(250,230,160,0.95)';
      ctx.fillText(caption, W / 2, 104);
    }
    if (!this.gl) {
      ctx.font = `11px ${SANS}`;
      ctx.fillStyle = 'rgba(251,113,133,0.9)';
      ctx.textAlign = 'center';
      ctx.fillText('WebGL2 unavailable — reduced Canvas 2D starfield', W / 2, H - 80);
    }
  }
}

function fmtYr(y: number) {
  if (y < 1 / 12) return `${(y * 365.25).toFixed(1)} d`;
  return `${y.toFixed(y < 100 ? 2 : 0)} yr`;
}
function gauss(r: () => number) {
  let u = 0;
  while (u === 0) u = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}
function norm(v: number[]): [number, number, number] {
  const L = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / L, v[1] / L, v[2] / L];
}
function cross(a: number[], b: number[]): [number, number, number] {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function dot(a: number[], b: number[]) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
