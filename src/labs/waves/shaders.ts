/** GLSL sources for the Waves & Optics GPU solver and renderer. */
import { GLSL } from '../../core/gl';

export const MAXP = 48;
export const MAXL = 8;

const HEAD = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
in vec2 vUv;
out vec4 outColor;
`;

const ZETA = `
uniform vec2 uN;
uniform float uP;
uniform float uZh;
float zeta(float s, float N){
  float d = max(max(uP - s, s - (N - 1.0 - uP)), 0.0);
  float q = d / uP;
  return uZh * q * q * q;
}
bool deepInside(vec2 f){
  return f.x > uP + 1.0 && f.x < uN.x - uP - 2.0 && f.y > uP + 1.0 && f.y < uN.y - uP - 2.0;
}
`;

/** pass 1: staggered auxiliary PML fields Φx (i+½,j), Φy (i,j+½) — Grote & Sim 2010 */
export const PML_FS = HEAD + ZETA + `
uniform sampler2D uState;
uniform sampler2D uPsi;
uniform sampler2D uMat;
uniform float uC02;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 f = vec2(p);
  if (deepInside(f)) { outColor = vec4(0.0); return; }
  vec4 ps = texelFetch(uPsi, p, 0);
  float u0 = texelFetch(uState, p, 0).r;
  float n0 = texelFetch(uMat, p, 0).r;
  float c0 = uC02 / (n0 * n0);
  float px = 0.0, py = 0.0;
  if (p.x < int(uN.x) - 1) {
    float z1 = zeta(f.x + 0.5, uN.x), z2 = zeta(f.y, uN.y);
    float n1 = texelFetch(uMat, p + ivec2(1, 0), 0).r;
    float c2 = 0.5 * (c0 + uC02 / (n1 * n1));
    float g = texelFetch(uState, p + ivec2(1, 0), 0).r - u0;
    px = ((1.0 - 0.5 * z1) * ps.r + (z2 - z1) * c2 * g) / (1.0 + 0.5 * z1);
  }
  if (p.y < int(uN.y) - 1) {
    float z2 = zeta(f.y + 0.5, uN.y), z1 = zeta(f.x, uN.x);
    float n1 = texelFetch(uMat, p + ivec2(0, 1), 0).r;
    float c2 = 0.5 * (c0 + uC02 / (n1 * n1));
    float g = texelFetch(uState, p + ivec2(0, 1), 0).r - u0;
    py = ((1.0 - 0.5 * z2) * ps.g + (z1 - z2) * c2 * g) / (1.0 + 0.5 * z2);
  }
  outColor = vec4(px, py, 0.0, 0.0);
}`;

/** pass 2: leapfrog update of u with sources, damping, PML and the intensity EMA */
export const STEP_FS = HEAD + ZETA + `
#define MAXP ${MAXP}
#define MAXL ${MAXL}
uniform sampler2D uState;
uniform sampler2D uPsi;
uniform sampler2D uPsiOld;
uniform sampler2D uMat;
uniform float uC02;
uniform float uGh;
uniform float uAlpha;
uniform vec4 uPts[MAXP];
uniform int uNP;
uniform vec4 uLns[MAXL * 2];
uniform int uNL;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 N = ivec2(uN);
  vec4 s = texelFetch(uState, p, 0);
  vec2 m = texelFetch(uMat, p, 0).rg;
  float I = s.b;
  if (p.x == 0 || p.y == 0 || p.x == N.x - 1 || p.y == N.y - 1 || m.g > 0.5) {
    outColor = vec4(0.0, 0.0, I * (1.0 - uAlpha), 0.0);
    return;
  }
  float uL = texelFetch(uState, p - ivec2(1, 0), 0).r;
  float uR = texelFetch(uState, p + ivec2(1, 0), 0).r;
  float uD = texelFetch(uState, p - ivec2(0, 1), 0).r;
  float uU = texelFetch(uState, p + ivec2(0, 1), 0).r;
  float lap = uL + uR + uD + uU - 4.0 * s.r;
  float c2 = uC02 / (m.r * m.r);
  vec2 f = vec2(p);
  float z1 = zeta(f.x, uN.x), z2 = zeta(f.y, uN.y);
  float a = uGh + z1 + z2;
  float b = z1 * z2;
  float div = 0.0;
  if (!deepInside(f)) {
    // time-centred: ½(Φ^{n+½} + Φ^{n−½}) — cuts the PML reflection by ~40× vs. using Φ^{n+½} alone
    vec2 q0 = texelFetch(uPsi, p, 0).rg + texelFetch(uPsiOld, p, 0).rg;
    float qx = texelFetch(uPsi, p - ivec2(1, 0), 0).r + texelFetch(uPsiOld, p - ivec2(1, 0), 0).r;
    float qy = texelFetch(uPsi, p - ivec2(0, 1), 0).g + texelFetch(uPsiOld, p - ivec2(0, 1), 0).g;
    div = 0.5 * (q0.x - qx + q0.y - qy);
  }
  float F = 0.0;
  for (int k = 0; k < MAXP; k++) {
    if (k >= uNP) break;
    vec4 q = uPts[k];
    vec2 d = f - q.xy;
    float r2 = dot(d, d) * q.w;
    if (r2 < 9.0) F += q.z * exp(-r2);
  }
  for (int k = 0; k < MAXL; k++) {
    if (k >= uNL) break;
    vec4 A = uLns[2 * k];
    vec4 B = uLns[2 * k + 1];
    vec2 v = A.zw - A.xy;
    float t = clamp(dot(f - A.xy, v) / max(dot(v, v), 1e-12), 0.0, 1.0);
    vec2 d = f - A.xy - v * t;
    float r2 = dot(d, d) * B.y;
    if (r2 < 9.0) {
      float pr = exp(-r2);
      if (B.z > 0.0) { float w = (t - 0.5) / B.z; pr *= exp(-w * w); }
      F += B.x * pr;
    }
  }
  float un = (2.0 * s.r - (1.0 - 0.5 * a) * s.g + c2 * lap + div - b * s.r + F) / (1.0 + 0.5 * a);
  if (!(abs(un) < 1.0e4)) un = 0.0;
  I += uAlpha * (2.0 * un * un - I);
  outColor = vec4(un, s.r, I, 0.0);
}`;

/** Gaussian ripple ("dropped stone"): added to u and u_prev so it starts at rest */
export const SPLAT_FS = HEAD + `
uniform sampler2D uState;
uniform sampler2D uMat;
uniform vec2 uPos;
uniform float uInv;
uniform float uAmp;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 s = texelFetch(uState, p, 0);
  if (texelFetch(uMat, p, 0).g > 0.5) { outColor = s; return; }
  vec2 d = vec2(p) - uPos;
  float v = uAmp * exp(-dot(d, d) * uInv);
  outColor = vec4(s.r + v, s.g + v, s.b, s.a);
}`;

const BILERP = `
vec4 bil(sampler2D t, vec2 g){
  // g in cell-index space (cell centre at integer)
  vec2 b = floor(g);
  vec2 fr = g - b;
  ivec2 i = ivec2(b);
  ivec2 sz = textureSize(t, 0) - 1;
  vec4 a00 = texelFetch(t, clamp(i, ivec2(0), sz), 0);
  vec4 a10 = texelFetch(t, clamp(i + ivec2(1, 0), ivec2(0), sz), 0);
  vec4 a01 = texelFetch(t, clamp(i + ivec2(0, 1), ivec2(0), sz), 0);
  vec4 a11 = texelFetch(t, clamp(i + ivec2(1, 1), ivec2(0), sz), 0);
  return mix(mix(a00, a10, fr.x), mix(a01, a11, fr.x), fr.y);
}
`;

/** writes (u, ⟨I⟩, t, stepIndex) at the probe into one texel of the history strip */
export const PROBE_FS = HEAD + BILERP + `
uniform sampler2D uState;
uniform vec2 uPos;
uniform vec2 uT;
void main(){
  vec4 s = bil(uState, uPos);
  outColor = vec4(s.r, s.b, uT.x, uT.y);
}`;

/** samples (⟨I⟩, u, wall, n) along a segment into an N×1 strip */
export const LINE_FS = HEAD + BILERP + `
uniform sampler2D uState;
uniform sampler2D uMat;
uniform vec2 uA;
uniform vec2 uB;
uniform float uCount;
void main(){
  float t = gl_FragCoord.x / uCount;
  vec2 g = mix(uA, uB, t);
  vec4 s = bil(uState, g);
  vec4 m = bil(uMat, g);
  outColor = vec4(s.b, s.r, m.g, m.r);
}`;

/** final display */
export function displayFS(linear: boolean) {
  return HEAD + GLSL.colormaps + BILERP + `
uniform sampler2D uState;
uniform sampler2D uMat;
uniform vec4 uMap;      // grid = fragCoord * uMap.xy + uMap.zw   (cell-index space)
uniform vec2 uN;
uniform float uP;
uniform int uMode;      // 0 amplitude, 1 intensity, 2 ripple tank, 3 wave + intensity
uniform float uGain;
uniform float uPx;      // grid cells per device pixel
uniform float uDx;      // cell size, cm
uniform float uTime;

vec4 S(vec2 g){
${linear ? '  return texture(uState, (g + 0.5) / uN);' : '  return bil(uState, g);'}
}

vec3 ampMap(float v){
  float a = 1.0 - exp(-abs(v) * 1.15);
  vec3 base = vec3(0.010, 0.016, 0.028);
  vec3 c1 = v > 0.0 ? vec3(0.96, 0.40, 0.10) : vec3(0.05, 0.58, 0.66);
  vec3 c2 = v > 0.0 ? vec3(1.00, 0.93, 0.72) : vec3(0.72, 1.00, 0.96);
  vec3 col = mix(base, c1, smoothstep(0.0, 0.62, a));
  return mix(col, c2, smoothstep(0.62, 1.0, a));
}
vec3 intMap(float I){
  float t = 1.0 - exp(-I * 1.3);
  return inferno(pow(t, 0.8) * 0.97);
}
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

void main(){
  vec2 g = gl_FragCoord.xy * uMap.xy + uMap.zw;
  vec3 bg = vec3(0.018, 0.024, 0.039);
  if (g.x < -0.5 || g.y < -0.5 || g.x > uN.x - 0.5 || g.y > uN.y - 0.5) { outColor = vec4(bg, 1.0); return; }
  vec4 s = S(g);
  float u = s.r * uGain;
  float I = s.b * uGain * uGain;
  vec3 col;
  if (uMode == 0) {
    col = ampMap(u);
  } else if (uMode == 1) {
    col = intMap(I);
  } else if (uMode == 3) {
    // wave + intensity: the time-averaged amplitude envelope glows underneath the live crests
    float A = sqrt(max(I, 0.0));
    float e = 1.0 - exp(-A * 0.95);
    vec3 glow = inferno(0.08 + 0.84 * pow(e, 1.1));
    float a = u / (1.0 + abs(u) * 0.6);
    vec3 crest = a > 0.0 ? vec3(1.0, 0.86, 0.62) : vec3(0.35, 0.95, 0.92);
    col = glow * (0.55 + 0.25 * e) + crest * pow(abs(a), 1.35) * 0.5 * (0.35 + 0.65 * e);
  } else {
    // ripple tank: height field lit from above, caustics projected on the floor.
    // derivatives in world units (cm) so the look is independent of grid quality
    float e = max(1.0, uPx);
    float ew = e * uDx;
    float hc = s.r;
    float hl = S(g - vec2(e, 0.0)).r, hr = S(g + vec2(e, 0.0)).r;
    float hd = S(g - vec2(0.0, e)).r, hu = S(g + vec2(0.0, e)).r;
    float hxy = (S(g + vec2(e, e)).r - S(g + vec2(e, -e)).r - S(g + vec2(-e, e)).r + S(g + vec2(-e, -e)).r) * 0.25;
    float k = uGain / (ew * ew);
    float hxx = (hl + hr - 2.0 * hc) * k, hyy = (hd + hu - 2.0 * hc) * k;
    hxy *= k;
    vec2 grad = vec2(hr - hl, hu - hd) * (0.5 * uGain / ew);
    float D = 0.09;
    float J = (1.0 + D * hxx) * (1.0 + D * hyy) - D * D * hxy * hxy;
    float caust = clamp(1.0 / max(abs(J), 0.06), 0.0, 8.0);
    vec3 Nn = normalize(vec3(-grad * 0.32, 1.0));
    vec3 L = normalize(vec3(-0.45, 0.55, 0.70));
    vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
    float diff = max(dot(Nn, L), 0.0);
    float spec = pow(max(dot(Nn, H), 0.0), 160.0);
    float fres = pow(1.0 - Nn.z, 1.5);
    vec3 deep = vec3(0.010, 0.040, 0.055);
    vec3 lit = vec3(0.20, 0.62, 0.66);
    float light = 0.16 + 0.34 * caust;
    col = deep + lit * light * (0.7 + 0.45 * diff);
    col += vec3(1.0, 0.97, 0.9) * spec * 1.1;
    col += vec3(0.45, 0.65, 0.85) * fres * 0.9;
    col = col / (1.0 + col * 0.45);
  }

  // materials (manually bilinear-filtered for anti-aliased edges)
  vec4 m = bil(uMat, g);
  float nn = m.r;
  if (nn > 1.0005) {
    float dn = nn - 1.0;
    float a = clamp(dn / 1.2, 0.0, 1.0);
    float gx = bil(uMat, g + vec2(1.0, 0.0)).r - bil(uMat, g - vec2(1.0, 0.0)).r;
    float gy = bil(uMat, g + vec2(0.0, 1.0)).r - bil(uMat, g - vec2(0.0, 1.0)).r;
    float rim = clamp(length(vec2(gx, gy)) * 1.6, 0.0, 1.0);
    vec3 tint = col * vec3(0.72, 0.88, 1.12) + vec3(0.035, 0.085, 0.16) * (0.6 + a);
    col = mix(col, tint, smoothstep(0.0, 0.04, dn) * (0.55 + 0.4 * a));
    col += vec3(0.45, 0.75, 1.0) * rim * 0.35;
    // faint diagonal sheen like a glass plate
    float sheen = smoothstep(0.92, 1.0, sin((g.x + g.y) * 0.045 + 1.3)) * 0.05 * smoothstep(0.0, 0.05, dn);
    col += vec3(0.6, 0.85, 1.0) * sheen;
  }
  float w = m.g;
  if (w > 0.02) {
    float wm = smoothstep(0.38, 0.62, w);
    float wl = bil(uMat, g - vec2(1.5, 0.0)).g, wr = bil(uMat, g + vec2(1.5, 0.0)).g;
    float wd = bil(uMat, g - vec2(0.0, 1.5)).g, wu = bil(uMat, g + vec2(0.0, 1.5)).g;
    vec2 wg = vec2(wr - wl, wu - wd);
    float bevel = dot(normalize(wg + 1e-5), normalize(vec2(-0.6, 0.8))) * clamp(length(wg) * 1.5, 0.0, 1.0);
    float grain = hash(floor(g * 1.0)) * 0.035 + hash(floor(g * 0.25)) * 0.03;
    vec3 wc = vec3(0.30, 0.325, 0.36) + grain - bevel * 0.13;
    // soft dark contact edge on the water side
    col *= 1.0 - 0.45 * smoothstep(0.0, 0.4, w) * (1.0 - wm);
    col = mix(col, wc, wm);
  }

  // absorbing layer (outside the visible domain): dim it
  float edge = min(min(g.x - uP + 0.5, uN.x - 0.5 - uP - g.x), min(g.y - uP + 0.5, uN.y - 0.5 - uP - g.y));
  if (edge < 0.0) col = mix(col, bg, 0.72);

  outColor = vec4(col, 1.0);
}`;
}
