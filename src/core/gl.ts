/**
 * Minimal WebGL2 toolkit for grid-based GPU simulations (fluids, waves, fields).
 *
 *   const gl = canvas.getContext('webgl2', { antialias: false, premultipliedAlpha: false })!;
 *   const caps = glCaps(gl);                       // float render targets?
 *   const quad = new FullscreenQuad(gl);
 *   const prog = new Program(gl, FULLSCREEN_VS, fragSrc);
 *   const field = new DoubleFBO(gl, 512, 512, caps.halfFloat ? 'rgba16f' : 'rgba8');
 *   prog.use().tex('uPrev', field.read.tex, 0).f('uDt', 0.016);
 *   quad.draw(field.write);  field.swap();
 *   quad.draw(null);  // to screen
 *
 * Fragment shaders receive `in vec2 vUv;` and should declare `out vec4 outColor;`.
 */

export const FULLSCREEN_VS = `#version 300 es
precision highp float;
layout(location=0) in vec2 aPos;
out vec2 vUv;
void main(){ vUv = aPos*0.5+0.5; gl_Position = vec4(aPos,0.0,1.0); }`;

export interface GLCaps {
  /** RGBA32F renderable */
  float: boolean;
  /** RGBA16F renderable */
  halfFloat: boolean;
  /** linear filtering of float textures */
  floatLinear: boolean;
}

export function glCaps(gl: WebGL2RenderingContext): GLCaps {
  const cbf = !!gl.getExtension('EXT_color_buffer_float');
  const cbhf = cbf || !!gl.getExtension('EXT_color_buffer_half_float');
  const fl = !!gl.getExtension('OES_texture_float_linear');
  return { float: cbf, halfFloat: cbhf, floatLinear: fl };
}

export class Program {
  readonly prog: WebGLProgram;
  private locs = new Map<string, WebGLUniformLocation | null>();
  constructor(
    readonly gl: WebGL2RenderingContext,
    vs: string,
    fs: string,
  ) {
    const compile = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(s);
        const numbered = src
          .split('\n')
          .map((l, i) => `${i + 1}: ${l}`)
          .join('\n');
        throw new Error(`Shader compile error: ${log}\n${numbered}`);
      }
      return s;
    };
    const p = gl.createProgram()!;
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.bindAttribLocation(p, 0, 'aPos');
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('Program link error: ' + gl.getProgramInfoLog(p));
    this.prog = p;
  }
  use() {
    this.gl.useProgram(this.prog);
    return this;
  }
  loc(name: string) {
    if (!this.locs.has(name)) this.locs.set(name, this.gl.getUniformLocation(this.prog, name));
    return this.locs.get(name)!;
  }
  f(name: string, ...v: number[]) {
    const l = this.loc(name);
    const gl = this.gl;
    if (v.length === 1) gl.uniform1f(l, v[0]);
    else if (v.length === 2) gl.uniform2f(l, v[0], v[1]);
    else if (v.length === 3) gl.uniform3f(l, v[0], v[1], v[2]);
    else gl.uniform4f(l, v[0], v[1], v[2], v[3]);
    return this;
  }
  i(name: string, v: number) {
    this.gl.uniform1i(this.loc(name), v);
    return this;
  }
  fv(name: string, arr: Float32Array, comps: 1 | 2 | 3 | 4 = 1) {
    const l = this.loc(name);
    const gl = this.gl;
    if (comps === 1) gl.uniform1fv(l, arr);
    else if (comps === 2) gl.uniform2fv(l, arr);
    else if (comps === 3) gl.uniform3fv(l, arr);
    else gl.uniform4fv(l, arr);
    return this;
  }
  tex(name: string, tex: WebGLTexture, unit: number) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(this.loc(name), unit);
    return this;
  }
  dispose() {
    this.gl.deleteProgram(this.prog);
  }
}

export type TexFormat = 'rgba32f' | 'rgba16f' | 'rgba8' | 'r32f' | 'rg32f' | 'rg16f' | 'r16f';

function formatInfo(gl: WebGL2RenderingContext, f: TexFormat): [number, number, number] {
  switch (f) {
    case 'rgba32f': return [gl.RGBA32F, gl.RGBA, gl.FLOAT];
    case 'rgba16f': return [gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT];
    case 'rg32f': return [gl.RG32F, gl.RG, gl.FLOAT];
    case 'rg16f': return [gl.RG16F, gl.RG, gl.HALF_FLOAT];
    case 'r32f': return [gl.R32F, gl.RED, gl.FLOAT];
    case 'r16f': return [gl.R16F, gl.RED, gl.HALF_FLOAT];
    default: return [gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE];
  }
}

export class FBO {
  readonly tex: WebGLTexture;
  readonly fb: WebGLFramebuffer;
  constructor(
    readonly gl: WebGL2RenderingContext,
    readonly width: number,
    readonly height: number,
    readonly format: TexFormat = 'rgba16f',
    filter: 'linear' | 'nearest' = 'linear',
    wrap: 'clamp' | 'repeat' = 'clamp',
  ) {
    const [internal, fmt, type] = formatInfo(gl, format);
    this.tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    const flt = filter === 'linear' ? gl.LINEAR : gl.NEAREST;
    const wr = wrap === 'repeat' ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, flt);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, flt);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wr);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wr);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, fmt, type, null);
    this.fb = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) throw new Error(`Framebuffer incomplete (${format}): 0x${status.toString(16)}`);
  }
  /** upload Float32Array data (length = w*h*channels) — only for float formats */
  upload(data: ArrayBufferView) {
    const gl = this.gl;
    const [internal, fmt] = formatInfo(gl, this.format);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    const type = data instanceof Float32Array ? gl.FLOAT : gl.UNSIGNED_BYTE;
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, this.width, this.height, 0, fmt, type, data);
  }
  dispose() {
    this.gl.deleteTexture(this.tex);
    this.gl.deleteFramebuffer(this.fb);
  }
}

export class DoubleFBO {
  read: FBO;
  write: FBO;
  constructor(gl: WebGL2RenderingContext, w: number, h: number, format: TexFormat = 'rgba16f', filter: 'linear' | 'nearest' = 'linear', wrap: 'clamp' | 'repeat' = 'clamp') {
    this.read = new FBO(gl, w, h, format, filter, wrap);
    this.write = new FBO(gl, w, h, format, filter, wrap);
  }
  get width() {
    return this.read.width;
  }
  get height() {
    return this.read.height;
  }
  swap() {
    const t = this.read;
    this.read = this.write;
    this.write = t;
  }
  dispose() {
    this.read.dispose();
    this.write.dispose();
  }
}

export class FullscreenQuad {
  private vao: WebGLVertexArrayObject;
  private buf: WebGLBuffer;
  constructor(readonly gl: WebGL2RenderingContext) {
    this.vao = gl.createVertexArray()!;
    this.buf = gl.createBuffer()!;
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }
  /** draw into target (null = default framebuffer with given viewport size) */
  draw(target: FBO | null, viewportW?: number, viewportH?: number) {
    const gl = this.gl;
    if (target) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb);
      gl.viewport(0, 0, target.width, target.height);
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, viewportW ?? gl.drawingBufferWidth, viewportH ?? gl.drawingBufferHeight);
    }
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }
  dispose() {
    this.gl.deleteBuffer(this.buf);
    this.gl.deleteVertexArray(this.vao);
  }
}

/** Shared GLSL snippets. */
export const GLSL = {
  /** float colormaps: inferno(t), viridis(t), diverging(t in [-1,1]) */
  colormaps: `
vec3 inferno(float t){ t=clamp(t,0.0,1.0);
  const vec3 c0=vec3(0.0002,0.0016,-0.0194); const vec3 c1=vec3(0.1065,0.5639,3.9327);
  const vec3 c2=vec3(11.6024,-3.9728,-15.9423); const vec3 c3=vec3(-41.7039,17.4363,44.3541);
  const vec3 c4=vec3(77.1629,-33.4023,-81.8073); const vec3 c5=vec3(-71.3194,32.6261,73.2095);
  const vec3 c6=vec3(25.1311,-12.2426,-23.0703);
  return c0+t*(c1+t*(c2+t*(c3+t*(c4+t*(c5+t*c6))))); }
vec3 viridis(float t){ t=clamp(t,0.0,1.0);
  const vec3 c0=vec3(0.2777,0.0054,0.3341); const vec3 c1=vec3(0.1050,1.4046,1.3846);
  const vec3 c2=vec3(-0.3309,0.2148,0.0951); const vec3 c3=vec3(-4.6342,-5.7991,-19.3324);
  const vec3 c4=vec3(6.2283,14.1799,56.6906); const vec3 c5=vec3(4.7764,-13.7451,-65.3530);
  const vec3 c6=vec3(-5.4355,4.6459,26.3124);
  return c0+t*(c1+t*(c2+t*(c3+t*(c4+t*(c5+t*c6))))); }
vec3 diverging(float t){ t=clamp(t,-1.0,1.0);
  vec3 neg=mix(vec3(0.02,0.03,0.05), vec3(0.15,0.55,1.0), smoothstep(0.0,0.55,-t));
  neg=mix(neg, vec3(0.75,0.92,1.0), smoothstep(0.55,1.0,-t));
  vec3 pos=mix(vec3(0.02,0.03,0.05), vec3(1.0,0.45,0.1), smoothstep(0.0,0.55,t));
  pos=mix(pos, vec3(1.0,0.93,0.75), smoothstep(0.55,1.0,t));
  return t<0.0?neg:pos; }
vec3 hsv2rgb(vec3 c){ vec4 K=vec4(1.0,2.0/3.0,1.0/3.0,3.0); vec3 p=abs(fract(c.xxx+K.xyz)*6.0-K.www);
  return c.z*mix(K.xxx,clamp(p-K.xxx,0.0,1.0),c.y); }
`,
};
