/**
 * WebGL2 renderer for the quantum lab: domain-coloured ψ with bicubic upsampling,
 * two-scale bloom, potential landscape (hill-shaded barriers, violet wells, contour lines)
 * and absorbing-layer hatch.
 */
import { FBO, FullscreenQuad, Program, FULLSCREEN_VS, GLSL, glCaps } from '../../core/gl';

const COMMON = `
uniform sampler2D uPsi;
uniform vec2 uGrid;      // nx, ny
uniform int uMode;       // 0 phase, 1 density, 2 real part
uniform float uGamma;
uniform float uBright;
${GLSL.colormaps}
// cubic B-spline sampling with 4 bilinear taps (smooth, band-limited look)
vec4 cubicW(float v){ vec4 n=vec4(1.0,2.0,3.0,4.0)-v; vec4 s=n*n*n; float x=s.x; float y=s.y-4.0*s.x; float z=s.z-4.0*s.y+6.0*s.x; float w=6.0-x-y-z; return vec4(x,y,z,w)*(1.0/6.0); }
vec2 sampleBicubic(sampler2D t, vec2 uv, vec2 size){
  vec2 inv=1.0/size; vec2 c=uv*size-0.5; vec2 f=fract(c); c-=f;
  vec4 xc=cubicW(f.x), yc=cubicW(f.y);
  vec4 cc=c.xxyy+vec2(-0.5,1.5).xyxy; vec4 s=vec4(xc.xz+xc.yw, yc.xz+yc.yw);
  vec4 o=cc+vec4(xc.yw,yc.yw)/s; o*=inv.xxyy;
  vec2 s0=texture(t,o.xz).rg, s1=texture(t,o.yz).rg, s2=texture(t,o.xw).rg, s3=texture(t,o.yw).rg;
  float sx=s.x/(s.x+s.y), sy=s.z/(s.z+s.w);
  return mix(mix(s3,s2,sx), mix(s1,s0,sx), sy);
}
vec3 phasePal(float a){
  float t=a/6.2831853;
  vec3 c=0.5+0.5*cos(6.2831853*(t+vec3(0.0,0.6667,0.3333)));
  return pow(c, vec3(1.25));
}
vec3 colorize(vec2 psi){
  float p=dot(psi,psi);
  if(uMode==1){
    float b=pow(p,uGamma)*uBright;
    return inferno(min(b,1.0))*min(1.0,b*6.0+0.0) + vec3(max(b-1.0,0.0))*0.6;
  } else if(uMode==2){
    float r=psi.x; float b=pow(r*r,uGamma)*uBright;
    return diverging(sign(r)*min(b,1.0))*1.05 + vec3(max(b-1.0,0.0))*0.4;
  }
  float b=pow(p,uGamma)*uBright;
  vec3 c=phasePal(atan(psi.y,psi.x))*b;
  c+=vec3(1.0)*pow(max(b-0.8,0.0),1.5)*0.55;
  return c;
}
`;

const BRIGHT_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 outColor;
${COMMON}
void main(){ vec2 psi=texture(uPsi,vUv).rg; vec3 c=colorize(psi); outColor=vec4(c,1.0); }`;

const BLUR_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 outColor;
uniform sampler2D uSrc; uniform vec2 uDir;
void main(){
  vec3 c=texture(uSrc,vUv).rgb*0.2270270;
  c+=texture(uSrc,vUv+uDir*1.3846154).rgb*0.3162162; c+=texture(uSrc,vUv-uDir*1.3846154).rgb*0.3162162;
  c+=texture(uSrc,vUv+uDir*3.2307692).rgb*0.0702703; c+=texture(uSrc,vUv-uDir*3.2307692).rgb*0.0702703;
  outColor=vec4(c,1.0);
}`;

const FINAL_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 outColor;
${COMMON}
uniform sampler2D uPot; uniform sampler2D uB1; uniform sampler2D uB2;
uniform vec2 uView;      // css viewport size
uniform float uDpr;
uniform vec3 uCam;       // cx, cy, zoom
uniform vec2 uL;         // lx, ly (grid world size)
uniform vec4 uRect;      // physical rect in world units
uniform float uGlow; uniform float uPotA; uniform float uTime; uniform float uCapShow;
float hash(vec2 p){ return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453); }
void main(){
  vec2 css=gl_FragCoord.xy/uDpr;
  vec2 w=vec2((css.x-uView.x*0.5)/uCam.z+uCam.x, (css.y-uView.y*0.5)/uCam.z+uCam.y);
  vec3 bg=vec3(0.018,0.024,0.036);
  vec2 rc=0.5*(uRect.xy+uRect.zw);
  float vig=1.0-0.35*smoothstep(0.2,1.4,length((css-uView*0.5)/uView.y));
  bg*=vig;
  // distance outside the physical rect (world units)
  vec2 dd=max(uRect.xy-w, w-uRect.zw);
  float outside=max(dd.x,dd.y);
  vec2 uv=(w+0.5*uL)/uL;
  vec3 col=bg;
  if(outside<=0.0){
    vec2 psi=sampleBicubic(uPsi,uv,uGrid);
    col=colorize(psi);
    // potential landscape
    vec2 pv=sampleBicubic(uPot,uv,uGrid);
    float v=pv.r;
    vec2 e=1.0/uGrid;
    float vxp=sampleBicubic(uPot,uv+vec2(e.x,0.0),uGrid).r, vxm=sampleBicubic(uPot,uv-vec2(e.x,0.0),uGrid).r;
    float vyp=sampleBicubic(uPot,uv+vec2(0.0,e.y),uGrid).r, vym=sampleBicubic(uPot,uv-vec2(0.0,e.y),uGrid).r;
    vec2 grad=vec2(vxp-vxm, vyp-vym);
    float h=1.0-exp(-max(v,0.0)*1.8);
    float d=1.0-exp(-max(-v,0.0)*1.8);
    if(h>0.002){
      vec3 n=normalize(vec3(-grad*6.0,1.0));
      float sh=clamp(dot(n,normalize(vec3(-0.55,0.6,0.62))),0.0,1.0);
      vec3 amber=vec3(1.0,0.70,0.32), grey=vec3(0.50,0.55,0.66);
      vec3 bc=mix(grey,amber,smoothstep(0.1,0.9,h))*(0.35+0.75*sh);
      col=col*(1.0-0.42*h*uPotA)+bc*h*0.42*uPotA;
      float rim=smoothstep(0.02,0.25,length(grad));
      col+=amber*rim*0.22*uPotA;
    }
    if(d>0.002){
      vec3 violet=vec3(0.58,0.36,1.0);
      col=col*(1.0-0.15*d*uPotA)+violet*d*0.16*uPotA;
      float rim=smoothstep(0.02,0.3,length(grad));
      col+=violet*rim*0.25*uPotA;
    }
    // contour lines of V (both signs)
    float cv=v*5.0; float fw=fwidth(cv);
    float ln=1.0-smoothstep(0.0,fw*1.3,abs(fract(cv+0.5)-0.5));
    if(abs(v)>0.01&&fw<0.6) col+=(v>0.0?vec3(1.0,0.72,0.4):vec3(0.65,0.45,1.0))*ln*0.10*uPotA;
    // absorbing layer: darken + hatch
    float wv=clamp(pv.g,0.0,1.0);
    if(wv>0.0&&uCapShow>0.5){
      float ht=step(0.82,fract((gl_FragCoord.x+gl_FragCoord.y)/(11.0*uDpr)));
      col*=1.0-0.18*sqrt(wv);
      col+=vec3(0.35,0.45,0.6)*ht*0.05*sqrt(wv);
    }
    // bloom
    vec3 b1=texture(uB1,uv).rgb, b2=texture(uB2,uv).rgb;
    col+=(b1*0.55+b2*0.85)*uGlow;
  } else {
    // bloom spills slightly over the edge
    vec2 uvc=(clamp(w,uRect.xy,uRect.zw)+0.5*uL)/uL;
    vec3 b2=texture(uB2,uvc).rgb;
    col+=b2*uGlow*0.5*exp(-outside*0.9);
    // frame line
    float px=1.0/uCam.z;
    col+=vec3(0.45,0.55,0.75)*0.35*(1.0-smoothstep(0.0,1.5*px,outside));
  }
  col=1.0-exp(-col*1.25);
  col+=(hash(gl_FragCoord.xy+uTime)-0.5)/255.0;
  outColor=vec4(col,1.0);
}`;

export interface RenderParams {
  css: [number, number];
  dpr: number;
  cam: { cx: number; cy: number; zoom: number };
  lx: number;
  ly: number;
  rect: [number, number, number, number];
  mode: number;
  gamma: number;
  bright: number;
  glow: number;
  potAlpha: number;
  showCap: boolean;
  time: number;
}

export class QRenderer {
  readonly gl: WebGL2RenderingContext;
  private quad: FullscreenQuad;
  private pBright: Program;
  private pBlur: Program;
  private pFinal: Program;
  private texPsi: WebGLTexture;
  private texPot: WebGLTexture;
  private nx = 0;
  private ny = 0;
  private bright: FBO | null = null;
  private b1a: FBO | null = null;
  private b1b: FBO | null = null;
  private b2a: FBO | null = null;
  private b2b: FBO | null = null;
  private fmt: 'rgba16f' | 'rgba8';

  constructor(canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true, premultipliedAlpha: false });
    if (!gl) throw new Error('WebGL2 is not available');
    this.gl = gl;
    const caps = glCaps(gl);
    this.fmt = caps.halfFloat ? 'rgba16f' : 'rgba8';
    this.quad = new FullscreenQuad(gl);
    this.pBright = new Program(gl, FULLSCREEN_VS, BRIGHT_FS);
    this.pBlur = new Program(gl, FULLSCREEN_VS, BLUR_FS);
    this.pFinal = new Program(gl, FULLSCREEN_VS, FINAL_FS);
    this.texPsi = this.makeTex();
    this.texPot = this.makeTex();
  }

  private makeTex() {
    const gl = this.gl;
    const t = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  private ensure(nx: number, ny: number) {
    if (nx === this.nx && ny === this.ny && this.bright) return;
    this.nx = nx;
    this.ny = ny;
    for (const f of [this.bright, this.b1a, this.b1b, this.b2a, this.b2b]) f?.dispose();
    const gl = this.gl;
    // bright-pass at (at most) 512 on the long side
    const s = Math.min(1, 512 / Math.max(nx, ny));
    const bw = Math.max(8, Math.round(nx * s)), bh = Math.max(8, Math.round(ny * s));
    this.bright = new FBO(gl, bw, bh, this.fmt, 'linear');
    this.b1a = new FBO(gl, Math.max(4, bw >> 1), Math.max(4, bh >> 1), this.fmt, 'linear');
    this.b1b = new FBO(gl, Math.max(4, bw >> 1), Math.max(4, bh >> 1), this.fmt, 'linear');
    this.b2a = new FBO(gl, Math.max(2, bw >> 2), Math.max(2, bh >> 2), this.fmt, 'linear');
    this.b2b = new FBO(gl, Math.max(2, bw >> 2), Math.max(2, bh >> 2), this.fmt, 'linear');
  }

  /** rg: interleaved (re, im) scaled so that the display peak is ≈ 1 */
  uploadPsi(rg: Float32Array, nx: number, ny: number) {
    const gl = this.gl;
    this.ensure(nx, ny);
    gl.bindTexture(gl.TEXTURE_2D, this.texPsi);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16F, nx, ny, 0, gl.RG, gl.FLOAT, rg);
  }

  /** rg: interleaved (V/vScale, W/Wref) */
  uploadPot(rg: Float32Array, nx: number, ny: number) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.texPot);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16F, nx, ny, 0, gl.RG, gl.FLOAT, rg);
  }

  render(p: RenderParams) {
    const gl = this.gl;
    if (!this.bright || !this.b1a || !this.b1b || !this.b2a || !this.b2b) return;
    gl.disable(gl.BLEND);
    const setCommon = (pr: Program) => pr.tex('uPsi', this.texPsi, 0).f('uGrid', this.nx, this.ny).i('uMode', p.mode).f('uGamma', p.gamma).f('uBright', p.bright);
    // bright pass
    setCommon(this.pBright.use());
    this.quad.draw(this.bright);
    // blur level 1
    const blur = (src: FBO, dst: FBO, dx: number, dy: number) => {
      this.pBlur.use().tex('uSrc', src.tex, 0).f('uDir', dx / dst.width, dy / dst.height);
      this.quad.draw(dst);
    };
    blur(this.bright, this.b1a, 1, 0);
    blur(this.b1a, this.b1b, 0, 1);
    blur(this.b1b, this.b1a, 1.5, 0);
    blur(this.b1a, this.b1b, 0, 1.5);
    blur(this.b1b, this.b2a, 1, 0);
    blur(this.b2a, this.b2b, 0, 1);
    blur(this.b2b, this.b2a, 2, 0);
    blur(this.b2a, this.b2b, 0, 2);
    // final composite
    const pr = this.pFinal.use();
    setCommon(pr);
    pr.tex('uPot', this.texPot, 1).tex('uB1', this.b1b.tex, 2).tex('uB2', this.b2b.tex, 3)
      .f('uView', p.css[0], p.css[1]).f('uDpr', p.dpr).f('uCam', p.cam.cx, p.cam.cy, p.cam.zoom)
      .f('uL', p.lx, p.ly).f('uRect', p.rect[0], p.rect[1], p.rect[2], p.rect[3])
      .f('uGlow', p.glow).f('uPotA', p.potAlpha).f('uTime', p.time % 100).f('uCapShow', p.showCap ? 1 : 0);
    this.quad.draw(null, gl.drawingBufferWidth, gl.drawingBufferHeight);
  }

  dispose() {
    const gl = this.gl;
    for (const f of [this.bright, this.b1a, this.b1b, this.b2a, this.b2b]) f?.dispose();
    this.pBright.dispose();
    this.pBlur.dispose();
    this.pFinal.dispose();
    this.quad.dispose();
    gl.deleteTexture(this.texPsi);
    gl.deleteTexture(this.texPot);
    gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}
