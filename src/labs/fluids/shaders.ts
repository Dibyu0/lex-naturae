/**
 * GLSL sources for the GPU Navier–Stokes solver (staggered MAC grid).
 *
 * Grid conventions (all in "grid units", one cell = 1):
 *   cell (i,j) covers [i,i+1]×[j,j+1]; its centre is (i+.5, j+.5).
 *   Velocity texture texel (i,j) stores
 *     .x = u on the LEFT face of cell (i,j)   → physical position (i,     j+.5)
 *     .y = v on the BOTTOM face of cell (i,j) → physical position (i+.5,  j   )
 *   Scalars (pressure, dye, temperature) live at cell centres.
 *   The outermost ring of cells is the boundary (wall / inflow / outflow / lid),
 *   unless the x-direction is periodic.
 *
 * Cell types are cached in a flags texture (R channel × 255).
 */

export const HEAD = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`;

const FS_IO = `in vec2 vUv;
out vec4 outColor;
`;

export const GRID = `
uniform ivec2 uN;
uniform int uPerX;
uniform sampler2D uFlags;
uniform float uInU;
uniform float uLidU;
const int T_FLUID = 0;
const int T_WALL = 1;
const int T_SLIP = 2;
const int T_IN = 3;
const int T_OUT = 4;
const int T_LID = 5;
const int T_OBST = 6;
const int F_FREE = 0;
const int F_FIXED = 1;
const int F_GHOST = 2;
const int F_OUT = 3;
ivec2 wrapc(ivec2 c) {
  if (uPerX == 1) { if (c.x < 0) c.x += uN.x; else if (c.x >= uN.x) c.x -= uN.x; }
  return clamp(c, ivec2(0), uN - 1);
}
int ctype(ivec2 c) { return int(texelFetch(uFlags, wrapc(c), 0).r * 255.0 + 0.5); }
vec4 F(sampler2D t, ivec2 c) { return texelFetch(t, wrapc(c), 0); }
vec4 bilin(sampler2D t, vec2 q) {
  vec2 fq = floor(q); vec2 f = q - fq; ivec2 i = ivec2(fq);
  vec4 a = F(t, i), b = F(t, i + ivec2(1, 0)), c = F(t, i + ivec2(0, 1)), d = F(t, i + ivec2(1, 1));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
vec2 velAt(sampler2D v, vec2 P) {
  return vec2(bilin(v, P - vec2(0.0, 0.5)).x, bilin(v, P - vec2(0.5, 0.0)).y);
}
ivec2 inward(ivec2 c) {
  if (c.y >= uN.y - 1) return ivec2(0, -1);
  if (c.y <= 0) return ivec2(0, 1);
  if (c.x >= uN.x - 1) return ivec2(-1, 0);
  return ivec2(1, 0);
}
// classify the face of axis ax (0: x-face / u, 1: y-face / v) stored at texel c
int faceKind(ivec2 c, int ax, out float fv, out int wt) {
  ivec2 n = ax == 0 ? ivec2(1, 0) : ivec2(0, 1);
  int a = ctype(c - n);
  int b = ctype(c);
  fv = 0.0; wt = T_WALL;
  bool fa = a == T_FLUID;
  bool fb = b == T_FLUID;
  if (fa && fb) return F_FREE;
  if ((fa && b == T_OUT) || (fb && a == T_OUT)) return F_FREE;
  if (fa || fb) { int o = fa ? b : a; if (o == T_IN && ax == 0) fv = uInU; return F_FIXED; }
  if (a == T_OUT && b == T_OUT) return F_OUT;
  if (a == T_IN && b == T_IN && ax == 0) { fv = uInU; return F_FIXED; }
  wt = (a == T_LID || b == T_LID) ? T_LID : ((a == T_SLIP || b == T_SLIP) ? T_SLIP : T_WALL);
  return F_GHOST;
}
float seg2(vec2 p, vec2 a, vec2 b) {
  vec2 ab = b - a; float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-9), 0.0, 1.0);
  vec2 d = p - a - ab * t; return dot(d, d);
}
`;

const fs = (body: string) => HEAD + FS_IO + GRID + body;

/** cell types from the fine obstacle coverage + boundary conditions */
export const FLAGS_FS = fs(`
uniform sampler2D uFine;
uniform int uFF;
uniform ivec4 uBC; // left, right, bottom, top : 0 wall, 1 slip, 2 inflow, 3 outflow, 4 periodic, 5 lid
int sideType(int b) { return b == 1 ? T_SLIP : b == 2 ? T_IN : b == 3 ? T_OUT : b == 5 ? T_LID : T_WALL; }
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  float cov = 0.0;
  for (int j = 0; j < uFF; j++) for (int i = 0; i < uFF; i++) cov += texelFetch(uFine, c * uFF + ivec2(i, j), 0).r;
  cov /= float(uFF * uFF);
  int t = cov > 0.5 ? T_OBST : T_FLUID;
  if (uBC.x != 4) { if (c.x == 0) t = sideType(uBC.x); if (c.x == uN.x - 1) t = sideType(uBC.y); }
  if (c.y == 0) t = sideType(uBC.z);
  if (c.y == uN.y - 1) t = sideType(uBC.w);
  outColor = vec4(float(t) / 255.0, 0.0, 0.0, 1.0);
}`);

/** enforce velocity boundary conditions: fixed normal faces, ghost (mirrored) tangential faces, outflow copy */
export const BND_FS = fs(`
uniform sampler2D uVel;
float faceVal(ivec2 c, int ax) {
  float fv; int wt;
  int k = faceKind(c, ax, fv, wt);
  if (k == F_FREE) return F(uVel, c)[ax];
  if (k == F_FIXED) return fv;
  if (k == F_OUT) return F(uVel, c + inward(c))[ax];
  ivec2 t = ax == 0 ? ivec2(0, 1) : ivec2(1, 0);
  float s = 0.0, n = 0.0, d; int w;
  if (faceKind(c + t, ax, d, w) == F_FREE) { s += F(uVel, c + t)[ax]; n += 1.0; }
  if (faceKind(c - t, ax, d, w) == F_FREE) { s += F(uVel, c - t)[ax]; n += 1.0; }
  if (n == 0.0) return 0.0;
  float avg = s / n;
  if (wt == T_SLIP) return avg;
  if (wt == T_LID && ax == 0) return 2.0 * uLidU - avg;
  return -avg;
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  outColor = vec4(faceVal(c, 0), faceVal(c, 1), 0.0, 0.0);
}`);

const TRACE = `
uniform sampler2D uVel;
uniform float uDt;
uniform float uInvDx;
vec2 trace(vec2 P, float dt) {
  vec2 v1 = velAt(uVel, P);
  vec2 v2 = velAt(uVel, P - 0.5 * dt * uInvDx * v1);
  return P - dt * uInvDx * v2;
}
`;

/** semi-Lagrangian advection (RK2 back-trace). uStag=1: MAC velocity; 0: cell-centred scalar (rgba) */
export const ADVECT_FS = fs(TRACE + `
uniform sampler2D uSrc;
uniform int uStag;
uniform int uFinal;
uniform vec4 uDecay;
vec4 fillCell(ivec2 c) {
  vec4 s = vec4(0.0); float n = 0.0;
  ivec2 o[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
  for (int i = 0; i < 4; i++) { if (ctype(c + o[i]) == T_FLUID) { s += F(uSrc, c + o[i]); n += 1.0; } }
  return n > 0.0 ? s / n : vec4(0.0);
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  if (uStag == 1) {
    vec2 bx = trace(vec2(c) + vec2(0.0, 0.5), uDt);
    vec2 by = trace(vec2(c) + vec2(0.5, 0.0), uDt);
    outColor = vec4(bilin(uSrc, bx - vec2(0.0, 0.5)).x, bilin(uSrc, by - vec2(0.5, 0.0)).y, 0.0, 0.0);
  } else {
    if (uFinal == 1 && ctype(c) != T_FLUID) { outColor = fillCell(c); return; }
    vec2 b = trace(vec2(c) + 0.5, uDt);
    vec4 r = bilin(uSrc, b - 0.5);
    outColor = uFinal == 1 ? r * uDecay : r;
  }
}`);

/** MacCormack (uMode 0) / BFECC (uMode 1) correction with Selle-style min/max limiter */
export const CORRECT_FS = fs(TRACE + `
uniform sampler2D uSrc;
uniform sampler2D uHat;
uniform sampler2D uTil;
uniform int uStag;
uniform int uMode;
uniform vec4 uDecay;
void mm(sampler2D t, vec2 q, out vec4 mn, out vec4 mx) {
  ivec2 i = ivec2(floor(q));
  vec4 a = F(t, i), b = F(t, i + ivec2(1, 0)), c = F(t, i + ivec2(0, 1)), d = F(t, i + ivec2(1, 1));
  mn = min(min(a, b), min(c, d)); mx = max(max(a, b), max(c, d));
}
vec4 fillCell(ivec2 c) {
  vec4 s = vec4(0.0); float n = 0.0;
  ivec2 o[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
  for (int i = 0; i < 4; i++) { if (ctype(c + o[i]) == T_FLUID) { s += F(uSrc, c + o[i]); n += 1.0; } }
  return n > 0.0 ? s / n : vec4(0.0);
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  if (uStag == 1) {
    vec2 qx = trace(vec2(c) + vec2(0.0, 0.5), uDt) - vec2(0.0, 0.5);
    vec2 qy = trace(vec2(c) + vec2(0.5, 0.0), uDt) - vec2(0.5, 0.0);
    vec4 mnx, mxx, mny, mxy;
    mm(uSrc, qx, mnx, mxx); mm(uSrc, qy, mny, mxy);
    vec2 r;
    if (uMode == 0) r = F(uHat, c).xy + 0.5 * (F(uSrc, c).xy - F(uTil, c).xy);
    else r = vec2(1.5 * bilin(uSrc, qx).x - 0.5 * bilin(uTil, qx).x, 1.5 * bilin(uSrc, qy).y - 0.5 * bilin(uTil, qy).y);
    r.x = clamp(r.x, mnx.x, mxx.x);
    r.y = clamp(r.y, mny.y, mxy.y);
    outColor = vec4(r, 0.0, 0.0);
  } else {
    if (ctype(c) != T_FLUID) { outColor = fillCell(c); return; }
    vec2 q = trace(vec2(c) + 0.5, uDt) - 0.5;
    vec4 mn, mx; mm(uSrc, q, mn, mx);
    vec4 r = uMode == 0 ? F(uHat, c) + 0.5 * (F(uSrc, c) - F(uTil, c)) : 1.5 * bilin(uSrc, q) - 0.5 * bilin(uTil, q);
    outColor = clamp(r, mn, mx) * uDecay;
  }
}`);

/** one Jacobi sweep of implicit viscosity (I - ν dt ∇²) u = u*, ghost faces treated implicitly (no-slip) */
export const DIFFUSE_FS = fs(`
uniform sampler2D uX;
uniform sampler2D uB;
uniform float uAlpha;
float jac(ivec2 c, int ax) {
  float fv; int wt;
  int k = faceKind(c, ax, fv, wt);
  float xc = F(uX, c)[ax];
  if (k != F_FREE) return xc;
  float sum = 0.0, diag = 1.0 + 4.0 * uAlpha;
  ivec2 o[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
  for (int i = 0; i < 4; i++) {
    ivec2 nb = c + o[i];
    float f2; int w2;
    int kn = faceKind(nb, ax, f2, w2);
    if (kn == F_GHOST) {
      if (w2 == T_SLIP) diag -= uAlpha;
      else if (w2 == T_LID && ax == 0) { diag += uAlpha; sum += 2.0 * uLidU; }
      else diag += uAlpha;
    } else if (kn == F_FIXED) sum += f2;
    else sum += F(uX, nb)[ax];
  }
  return (F(uB, c)[ax] + uAlpha * sum) / diag;
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  outColor = vec4(jac(c, 0), jac(c, 1), 0.0, 0.0);
}`);

/** Jacobi sweep of implicit heat diffusion on the temperature channel (x); walls adiabatic unless thermal plates */
export const TDIFFUSE_FS = fs(`
uniform sampler2D uX;
uniform sampler2D uB;
uniform float uAlpha;
uniform int uThermal;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 b = F(uB, c);
  if (ctype(c) != T_FLUID) { outColor = F(uX, c); return; }
  float sum = 0.0, n = 0.0;
  ivec2 o[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
  for (int i = 0; i < 4; i++) {
    ivec2 nb = c + o[i];
    int t = ctype(nb);
    bool plate = uThermal == 1 && (t == T_WALL || t == T_LID) && (nb.y <= 0 || nb.y >= uN.y - 1);
    if (t == T_FLUID || t == T_OUT || t == T_IN || plate) { sum += F(uX, nb).x; n += 1.0; }
  }
  outColor = vec4((b.x + uAlpha * sum) / (1.0 + uAlpha * n), b.yzw);
}`);

/** discrete divergence of the MAC field in fluid cells (1/s) */
export const DIV_FS = fs(`
uniform sampler2D uVel;
uniform float uInvDx;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  if (ctype(c) != T_FLUID) { outColor = vec4(0.0); return; }
  vec2 u = F(uVel, c).xy;
  float d = (F(uVel, c + ivec2(1, 0)).x - u.x + F(uVel, c + ivec2(0, 1)).y - u.y) * uInvDx;
  outColor = vec4(d, 0.0, 0.0, 0.0);
}`);

/** pressure Poisson sweep: Jacobi (uRB=0) or red–black SOR (uRB=1). Neumann at solids, p=0 at outflow */
export const JACOBI_FS = fs(`
uniform sampler2D uP;
uniform sampler2D uDiv;
uniform float uRhs;
uniform int uRB;
uniform int uColor;
uniform float uOmega;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  if (ctype(c) != T_FLUID) { outColor = vec4(0.0); return; }
  float pc = F(uP, c).r;
  if (uRB == 1 && ((c.x + c.y) & 1) != uColor) { outColor = vec4(pc); return; }
  float s = 0.0, n = 0.0;
  ivec2 o[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
  for (int i = 0; i < 4; i++) {
    int t = ctype(c + o[i]);
    if (t == T_FLUID) { s += F(uP, c + o[i]).r; n += 1.0; }
    else if (t == T_OUT) n += 1.0;
  }
  float p = n > 0.0 ? (s - uRhs * F(uDiv, c).r) / n : 0.0;
  if (uRB == 1) p = mix(pc, p, uOmega);
  outColor = vec4(p);
}`);

/** u ← u − dt ∇(p/ρ) on free faces */
export const GRAD_FS = fs(`
uniform sampler2D uVel;
uniform sampler2D uP;
uniform float uDt;
uniform float uInvDx;
float pAt(ivec2 c) { return ctype(c) == T_FLUID ? F(uP, c).r : 0.0; }
float g(ivec2 c, int ax) {
  float fv; int wt;
  float u = F(uVel, c)[ax];
  if (faceKind(c, ax, fv, wt) != F_FREE) return u;
  ivec2 n = ax == 0 ? ivec2(1, 0) : ivec2(0, 1);
  return u - uDt * uInvDx * (pAt(c) - pAt(c - n));
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  outColor = vec4(g(c, 0), g(c, 1), 0.0, 0.0);
}`);

/** vorticity ω = ∂v/∂x − ∂u/∂y at cell centres (average of the four corner values) */
export const VORT_FS = fs(`
uniform sampler2D uVel;
uniform float uInvDx;
float wc(ivec2 c) {
  vec2 a = F(uVel, c).xy;
  return (a.y - F(uVel, c - ivec2(1, 0)).y - a.x + F(uVel, c - ivec2(0, 1)).x) * uInvDx;
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  outColor = vec4(0.25 * (wc(c) + wc(c + ivec2(1, 0)) + wc(c + ivec2(0, 1)) + wc(c + ivec2(1, 1))), 0.0, 0.0, 0.0);
}`);

/** body forces: vorticity confinement + Boussinesq buoyancy g(βT − (Δρ/ρ) s) */
export const FORCE_FS = fs(`
uniform sampler2D uVel;
uniform sampler2D uVort;
uniform sampler2D uTS;
uniform float uDt;
uniform float uEps;
uniform float uG;
uniform float uBeta;
uniform float uDrho;
uniform float uMaxU;
uniform int uThermalOn;
vec2 conf(ivec2 c) {
  if (uEps <= 0.0 || ctype(c) != T_FLUID) return vec2(0.0);
  float l = abs(F(uVort, c - ivec2(1, 0)).r), r = abs(F(uVort, c + ivec2(1, 0)).r);
  float b = abs(F(uVort, c - ivec2(0, 1)).r), t = abs(F(uVort, c + ivec2(0, 1)).r);
  vec2 gr = 0.5 * vec2(r - l, t - b);
  float L = length(gr);
  if (L < 1e-6) return vec2(0.0);
  vec2 N = gr / L;
  float w = F(uVort, c).r;
  return uEps * vec2(N.y * w, -N.x * w);
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec2 u = F(uVel, c).xy;
  float fv; int wt;
  if (faceKind(c, 0, fv, wt) == F_FREE) {
    u.x += uDt * 0.5 * (conf(c - ivec2(1, 0)).x + conf(c).x);
  }
  if (faceKind(c, 1, fv, wt) == F_FREE) {
    float fy = 0.5 * (conf(c - ivec2(0, 1)).y + conf(c).y);
    if (uThermalOn == 1) {
      vec2 ts = 0.5 * (F(uTS, c - ivec2(0, 1)).xy + F(uTS, c).xy);
      fy += uG * (uBeta * ts.x - uDrho * ts.y);
    }
    u.y += uDt * fy;
  }
  if (isnan(u.x) || isinf(u.x)) u.x = 0.0;
  if (isnan(u.y) || isinf(u.y)) u.y = 0.0;
  outColor = vec4(clamp(u, -uMaxU, uMaxU), 0.0, 0.0);
}`);

/** gaussian splat along a segment: velocity (MAC, relax toward / add) or scalar (add / relax) */
export const SPLAT_FS = fs(`
uniform sampler2D uSrc;
uniform vec2 uA;
uniform vec2 uB;
uniform float uR;
uniform vec4 uVal;
uniform float uK;
uniform int uStag;
uniform int uAdd;
uniform vec4 uCh;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 s = F(uSrc, c);
  float ir2 = 1.0 / (uR * uR);
  if (uStag == 1) {
    float fv; int wt;
    if (faceKind(c, 0, fv, wt) == F_FREE) {
      float g = exp(-seg2(vec2(c) + vec2(0.0, 0.5), uA, uB) * ir2);
      s.x = uAdd == 1 ? s.x + uVal.x * g * uK : mix(s.x, uVal.x, clamp(g * uK, 0.0, 1.0));
    }
    if (faceKind(c, 1, fv, wt) == F_FREE) {
      float g = exp(-seg2(vec2(c) + vec2(0.5, 0.0), uA, uB) * ir2);
      s.y = uAdd == 1 ? s.y + uVal.y * g * uK : mix(s.y, uVal.y, clamp(g * uK, 0.0, 1.0));
    }
  } else {
    if (ctype(c) != T_FLUID) { outColor = s; return; }
    float g = exp(-seg2(vec2(c) + 0.5, uA, uB) * ir2);
    if (uAdd == 1) s += uVal * g * uK * uCh;
    else s = mix(s, uVal, clamp(g * uK, 0.0, 1.0) * uCh);
  }
  outColor = s;
}`);

/** persistent sources: emitters, inflow dye streaks, thermal plates (uTarget 0: dye, 1: temperature/density) */
export const SOURCE_FS = fs(`
uniform sampler2D uSrc;
uniform int uTarget;
uniform int uNS;
uniform vec4 uS[8];   // x, y, r (grid units), kind (0 heat, 1 cold, 2 dye)
uniform vec4 uSC[8];  // dye rgb, dye rate (1/s)
uniform vec4 uSX[8];  // target temperature, relax rate (1/s)
uniform float uDt;
uniform int uInPat;   // 0 none, 1 rainbow streaks, 2 two-tone streaks
uniform float uStreakSp;
uniform float uSplitY;
uniform float uInAmp;
uniform int uThermal;
uniform vec2 uWallT;
vec3 hsv2rgb(vec3 c) { vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0); vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www); return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y); }
vec4 inflowDye(ivec2 c) {
  if (uInPat == 0) return vec4(0.0);
  float y = float(c.y) + 0.5;
  float d = abs(fract(y / uStreakSp + 0.5) - 0.5) * uStreakSp;
  float line = exp(-d * d / 0.9);
  vec3 col = uInPat == 1 ? hsv2rgb(vec3(fract(0.58 + 0.75 * y / float(uN.y)), 0.7, 1.0))
                         : (y > uSplitY ? vec3(1.0, 0.42, 0.12) : vec3(0.12, 0.52, 1.0));
  return vec4(col * line * uInAmp, 0.0);
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 s = F(uSrc, c);
  int t = ctype(c);
  if (uTarget == 0) {
    if (t == T_IN) { outColor = inflowDye(c); return; }
    if (t != T_FLUID) { outColor = s; return; }
    for (int i = 0; i < 8; i++) {
      if (i >= uNS) break;
      vec2 d = vec2(c) + 0.5 - uS[i].xy;
      float g = exp(-dot(d, d) / (uS[i].z * uS[i].z));
      s.rgb += uSC[i].rgb * g * uDt * uSC[i].a;
    }
  } else {
    if (t == T_IN) { outColor = vec4(0.0); return; }
    if (uThermal == 1 && c.y == 0) { s.x = uWallT.x; outColor = s; return; }
    if (uThermal == 1 && c.y == uN.y - 1) { s.x = uWallT.y; outColor = s; return; }
    if (t != T_FLUID) { outColor = s; return; }
    for (int i = 0; i < 8; i++) {
      if (i >= uNS) break;
      if (uS[i].w > 1.5) continue;
      vec2 d = vec2(c) + 0.5 - uS[i].xy;
      float g = exp(-dot(d, d) / (uS[i].z * uS[i].z));
      float k = 1.0 - exp(-uDt * uSX[i].y);
      s.x = mix(s.x, uSX[i].x, g * k);
    }
  }
  outColor = s;
}`);

/** paint brush strokes into the fine obstacle mask (world units) */
export const PAINT_FS = HEAD + FS_IO + `
uniform sampler2D uSrc;
uniform vec2 uA;
uniform vec2 uB;
uniform float uR;
uniform int uErase;
uniform float uFdx;
float seg2(vec2 p, vec2 a, vec2 b) {
  vec2 ab = b - a; float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
  vec2 d = p - a - ab * t; return dot(d, d);
}
void main() {
  vec2 w = gl_FragCoord.xy * uFdx;
  float d = sqrt(seg2(w, uA, uB)) - uR;
  float cov = clamp(0.5 - d / uFdx, 0.0, 1.0);
  float m = texelFetch(uSrc, ivec2(gl_FragCoord.xy), 0).r;
  m = uErase == 1 ? min(m, 1.0 - cov) : max(m, cov);
  outColor = vec4(m, 0.0, 0.0, 1.0);
}`;

/** analytic shapes (circle, NACA airfoil, rect, capsule) composited over the painted mask */
export const SHAPES_GLSL = `
float nacaT(float x, float t) {
  x = clamp(x, 0.0, 1.0);
  return 5.0 * t * (0.2969 * sqrt(x) - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1036 * x * x * x * x);
}
float nacaDT(float x, float t) {
  x = clamp(x, 1e-4, 1.0);
  return 5.0 * t * (0.14845 / sqrt(x) - 0.1260 - 0.7032 * x + 0.8529 * x * x - 0.4144 * x * x * x);
}
float sdShape(vec4 A, vec4 B, vec2 p) {
  int k = int(A.x + 0.5);
  if (k == 0) return length(p - A.yz) - A.w;
  if (k == 1) {
    float ca = cos(B.x), sa = sin(B.x);
    vec2 d = p - A.yz;
    float c = A.w;
    float xi = ca * d.x - sa * d.y + 0.25 * c;
    float eta = sa * d.x + ca * d.y;
    if (xi < 0.0) return length(vec2(xi, eta));
    if (xi > c) return length(vec2(xi - c, eta));
    float x = xi / c;
    float yt = c * nacaT(x, B.y);
    float s = nacaDT(x, B.y);
    return (abs(eta) - yt) / sqrt(1.0 + s * s);
  }
  if (k == 2) {
    vec2 c = 0.5 * (A.yz + B.xy); vec2 h = 0.5 * abs(B.xy - A.yz);
    vec2 q = abs(p - c) - h;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
  }
  vec2 a = A.yz, b = B.xy;
  vec2 ab = b - a; float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
  return length(p - a - ab * t) - A.w;
}
`;

export const FINE_FS = HEAD + FS_IO + SHAPES_GLSL + `
uniform sampler2D uPaint;
uniform int uNSh;
uniform vec4 uShA[16];
uniform vec4 uShB[16];
uniform float uFdx;
void main() {
  vec2 w = gl_FragCoord.xy * uFdx;
  float m = texelFetch(uPaint, ivec2(gl_FragCoord.xy), 0).r;
  for (int i = 0; i < 16; i++) {
    if (i >= uNSh) break;
    float sd = sdShape(uShA[i], uShB[i], w);
    m = max(m, clamp(0.5 - sd / uFdx, 0.0, 1.0));
  }
  outColor = vec4(m, 0.0, 0.0, 1.0);
}`;

/** separable blur used for obstacle bevel shading and bloom */
export const BLUR_FS = HEAD + FS_IO + `
uniform sampler2D uSrc;
uniform vec2 uDir; // texel step in uv
void main() {
  vec4 s = texture(uSrc, vUv) * 0.2270270270;
  s += (texture(uSrc, vUv + uDir * 1.3846153846) + texture(uSrc, vUv - uDir * 1.3846153846)) * 0.3162162162;
  s += (texture(uSrc, vUv + uDir * 3.2307692308) + texture(uSrc, vUv - uDir * 3.2307692308)) * 0.0702702703;
  outColor = s;
}`;

/** copy with linear sampling (downsample) */
export const COPY_FS = HEAD + FS_IO + `
uniform sampler2D uSrc;
void main() { outColor = texture(uSrc, vUv); }`;

/** display field preparation at grid resolution (to a linear-filterable half-float texture) */
export const PREP_FS = fs(`
uniform sampler2D uDye;
uniform sampler2D uVel;
uniform sampler2D uP;
uniform sampler2D uVort;
uniform sampler2D uTS;
uniform int uMode;
uniform float uPRef;
vec4 val(ivec2 c) {
  if (uMode == 0) { vec3 d = max(F(uDye, c).rgb, 0.0); return vec4(d, dot(d, vec3(0.30, 0.50, 0.20))); }
  if (uMode == 1) return vec4(F(uVort, c).r, 0.0, 0.0, 0.0);
  if (uMode == 2) return vec4(F(uP, c).r - uPRef, 0.0, 0.0, 0.0);
  if (uMode == 4) return vec4(F(uTS, c).x, 0.0, 0.0, 0.0);
  vec2 a = F(uVel, c).xy;
  vec2 uc = 0.5 * vec2(a.x + F(uVel, c + ivec2(1, 0)).x, a.y + F(uVel, c + ivec2(0, 1)).y);
  return vec4(length(uc), 0.0, 0.0, 0.0);
}
bool live(int t) { return t == T_FLUID || t == T_OUT || t == T_IN; }
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  if (live(ctype(c))) { outColor = val(c); return; }
  vec4 s = vec4(0.0); float n = 0.0;
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    ivec2 q = c + ivec2(i, j);
    if ((i != 0 || j != 0) && live(ctype(q))) { s += val(q); n += 1.0; }
  }
  outColor = n > 0.0 ? s / n : vec4(0.0);
}`);

/** bloom bright-pass from the dye view */
export const BRIGHT_FS = HEAD + FS_IO + `
uniform sampler2D uSrc;
uniform float uExposure;
void main() {
  vec3 c = 1.0 - exp(-max(texture(uSrc, vUv).rgb, 0.0) * uExposure);
  float m = max(c.r, max(c.g, c.b));
  float k = smoothstep(0.45, 1.0, m);
  outColor = vec4(c * k, 1.0);
}`;

/** final composite to screen */
export const COMPOSITE_FS = HEAD + FS_IO + `
uniform sampler2D uView;
uniform sampler2D uFine;
uniform sampler2D uFineBlur;
uniform sampler2D uBloomA;
uniform sampler2D uBloomB;
uniform vec2 uRes;
uniform vec4 uXf;
uniform vec2 uGridN;
uniform float uDx;
uniform int uMode;
uniform float uScale;
uniform float uContour;
uniform int uShade;
uniform float uBloomK;
uniform float uExposure;
uniform ivec4 uWalls;
uniform vec3 uAccent;

vec3 inferno(float t){ t=clamp(t,0.0,1.0);
  const vec3 c0=vec3(0.0002,0.0016,-0.0194); const vec3 c1=vec3(0.1065,0.5639,3.9327);
  const vec3 c2=vec3(11.6024,-3.9728,-15.9423); const vec3 c3=vec3(-41.7039,17.4363,44.3541);
  const vec3 c4=vec3(77.1629,-33.4023,-81.8073); const vec3 c5=vec3(-71.3194,32.6261,73.2095);
  const vec3 c6=vec3(25.1311,-12.2426,-23.0703);
  return c0+t*(c1+t*(c2+t*(c3+t*(c4+t*(c5+t*c6))))); }
vec3 diverge(float t) {
  t = clamp(t, -1.0, 1.0);
  float a = abs(t);
  vec3 lo = vec3(0.025, 0.032, 0.05);
  vec3 neg = mix(lo, vec3(0.05, 0.32, 0.85), smoothstep(0.0, 0.45, a));
  neg = mix(neg, vec3(0.35, 0.78, 1.0), smoothstep(0.4, 0.8, a));
  neg = mix(neg, vec3(0.9, 0.98, 1.0), smoothstep(0.8, 1.0, a));
  vec3 pos = mix(lo, vec3(0.8, 0.15, 0.08), smoothstep(0.0, 0.45, a));
  pos = mix(pos, vec3(1.0, 0.58, 0.15), smoothstep(0.4, 0.8, a));
  pos = mix(pos, vec3(1.0, 0.95, 0.75), smoothstep(0.8, 1.0, a));
  return t < 0.0 ? neg : pos;
}
vec3 icefire(float t) {
  t = clamp(t, -1.0, 1.0);
  float a = abs(t);
  vec3 lo = vec3(0.03, 0.03, 0.05);
  vec3 cold = mix(lo, vec3(0.08, 0.15, 0.55), smoothstep(0.0, 0.35, a));
  cold = mix(cold, vec3(0.15, 0.6, 0.95), smoothstep(0.3, 0.7, a));
  cold = mix(cold, vec3(0.85, 0.97, 1.0), smoothstep(0.7, 1.0, a));
  vec3 hot = mix(lo, vec3(0.5, 0.05, 0.08), smoothstep(0.0, 0.35, a));
  hot = mix(hot, vec3(0.98, 0.4, 0.06), smoothstep(0.3, 0.7, a));
  hot = mix(hot, vec3(1.0, 0.93, 0.6), smoothstep(0.7, 1.0, a));
  return t < 0.0 ? cold : hot;
}
vec4 sampleCR(sampler2D t, vec2 uv, vec2 ts) {
  vec2 sp = uv * ts;
  vec2 tp1 = floor(sp - 0.5) + 0.5;
  vec2 f = sp - tp1;
  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  vec2 w3 = f * f * (-0.5 + 0.5 * f);
  vec2 w12 = w1 + w2;
  vec2 t0 = (tp1 - 1.0) / ts, t3 = (tp1 + 2.0) / ts, t12 = (tp1 + w2 / w12) / ts;
  vec4 r = texture(t, vec2(t12.x, t0.y)) * w12.x * w0.y
         + texture(t, vec2(t0.x, t12.y)) * w0.x * w12.y
         + texture(t, vec2(t12.x, t12.y)) * w12.x * w12.y
         + texture(t, vec2(t3.x, t12.y)) * w3.x * w12.y
         + texture(t, vec2(t12.x, t3.y)) * w12.x * w3.y;
  float wsum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return r / wsum;
}
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
float contour(float v) {
  float fw = max(fwidth(v), 1e-5);
  float d = abs(fract(v + 0.5) - 0.5) / fw;
  return 1.0 - clamp(d - 0.25, 0.0, 1.0);
}
void main() {
  vec2 clip = gl_FragCoord.xy / uRes * 2.0 - 1.0;
  vec2 w = (clip - uXf.zw) / uXf.xy;
  vec2 g = w / uDx;
  vec2 uv = g / uGridN;
  vec2 sUv = gl_FragCoord.xy / uRes;
  vec3 bg = vec3(0.018, 0.024, 0.036) + 0.012 * vec3(0.4, 0.6, 1.0) * (1.0 - sUv.y);
  // faint 0.1 m grid
  vec2 gw = w / 0.1;
  vec2 gld = abs(fract(gw + 0.5) - 0.5) / max(fwidth(gw), vec2(1e-5));
  float grid = 1.0 - clamp(min(gld.x, gld.y), 0.0, 1.0);
  bg += grid * 0.022 * vec3(0.55, 0.65, 0.9);
  bool inside = g.x >= 0.0 && g.y >= 0.0 && g.x <= uGridN.x && g.y <= uGridN.y;
  vec3 col = bg;
  if (inside) {
    vec2 tx = 1.0 / uGridN;
    if (uMode == 0) {
      vec4 f = sampleCR(uView, uv, uGridN);
      vec3 c = max(f.rgb, 0.0);
      vec3 base = 1.0 - exp(-c * uExposure);
      float lum = max(f.a, 0.0);
      if (uShade == 1) {
        float lx = texture(uView, uv + vec2(tx.x, 0.0)).a - texture(uView, uv - vec2(tx.x, 0.0)).a;
        float ly = texture(uView, uv + vec2(0.0, tx.y)).a - texture(uView, uv - vec2(0.0, tx.y)).a;
        vec3 n = normalize(vec3(-vec2(lx, ly) * 2.2, 1.0));
        vec3 L = normalize(vec3(-0.45, 0.6, 0.75));
        float diff = clamp(dot(n, L), 0.0, 1.0);
        vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
        float spec = pow(max(dot(n, H), 0.0), 38.0);
        base *= 0.72 + 0.42 * diff;
        base += spec * 0.22 * smoothstep(0.03, 0.5, lum) * vec3(1.0, 0.97, 0.92);
        base += (texture(uBloomA, uv).rgb * 0.55 + texture(uBloomB, uv).rgb * 0.8) * uBloomK;
      }
      float a = 1.0 - exp(-lum * uExposure * 3.0);
      col = bg * (1.0 - a) + base;
    } else {
      vec4 f = sampleCR(uView, uv, uGridN);
      float s = f.r / max(uScale, 1e-9);
      if (uMode == 1) {
        float t = sign(s) * pow(min(abs(s), 1.0), 0.8);
        col = diverge(t);
      } else if (uMode == 2) {
        col = diverge(s);
        if (uContour > 0.0) col = mix(col, vec3(0.92, 0.95, 1.0), contour(f.r / uContour) * 0.32);
      } else if (uMode == 3) {
        col = inferno(s * 0.92);
        if (uContour > 0.0) col = mix(col, vec3(1.0), contour(f.r / uContour) * 0.18);
      } else if (uMode == 4) {
        col = icefire(s);
      } else {
        col = mix(bg, inferno(s * 0.9), 0.35);
      }
      col = mix(bg, col, 0.96);
    }
    // obstacles and walls
    float m = texture(uFine, uv).r;
    float wallM = 0.0;
    if (uWalls.x == 1 && g.x < 1.0) wallM = 1.0;
    if (uWalls.y == 1 && g.x > uGridN.x - 1.0) wallM = 1.0;
    if (uWalls.z == 1 && g.y < 1.0) wallM = 1.0;
    if (uWalls.w == 1 && g.y > uGridN.y - 1.0) wallM = 1.0;
    float fw = max(fwidth(m), 0.02);
    float am = smoothstep(0.5 - fw, 0.5 + fw, m);
    am = max(am, wallM);
    if (am > 0.001) {
      vec2 ftx = 1.0 / vec2(textureSize(uFineBlur, 0));
      float bx = texture(uFineBlur, uv + vec2(ftx.x * 2.0, 0.0)).r - texture(uFineBlur, uv - vec2(ftx.x * 2.0, 0.0)).r;
      float by = texture(uFineBlur, uv + vec2(0.0, ftx.y * 2.0)).r - texture(uFineBlur, uv - vec2(0.0, ftx.y * 2.0)).r;
      float hgt = texture(uFineBlur, uv).r;
      vec3 n = normalize(vec3(-vec2(bx, by) * 9.0 * (1.0 - wallM), 1.0));
      vec3 L = normalize(vec3(-0.5, 0.65, 0.6));
      float diff = clamp(dot(n, L), 0.0, 1.0);
      float spec = pow(max(dot(n, normalize(L + vec3(0.0, 0.0, 1.0))), 0.0), 28.0);
      vec3 sc = vec3(0.115, 0.13, 0.16) * (0.55 + 0.75 * diff);
      sc += spec * 0.18;
      sc += uAccent * 0.22 * smoothstep(0.55, 0.0, hgt) * (1.0 - wallM);
      sc *= 0.92 + 0.08 * hash(floor(g * 3.0));
      col = mix(col, sc, am);
    }
  } else {
    col = bg * 0.6;
  }
  float v = length(sUv - 0.5);
  col *= 1.0 - 0.28 * v * v;
  col += (hash(gl_FragCoord.xy) - 0.5) / 255.0;
  outColor = vec4(max(col, 0.0), 1.0);
}`;

/** tracer particles: RK2 advection with respawn */
export const PARTICLE_FS = fs(`
uniform sampler2D uState;
uniform sampler2D uVel;
uniform float uDt;
uniform float uInvDx;
uniform float uSeed;
float hash(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
void main() {
  ivec2 pc = ivec2(gl_FragCoord.xy);
  vec4 s = texelFetch(uState, pc, 0);
  vec2 p = s.xy;
  float age = s.z + uDt;
  float life = s.w;
  vec2 v1 = velAt(uVel, p);
  vec2 v2 = velAt(uVel, p + 0.5 * uDt * uInvDx * v1);
  p += uDt * uInvDx * v2;
  vec2 N = vec2(uN);
  if (uPerX == 1) p.x = mod(p.x, N.x);
  bool dead = life <= 0.0 || age > life || p.y < 0.5 || p.y > N.y - 0.5 || p.x < 0.0 || p.x > N.x || isnan(p.x) || isnan(p.y);
  if (!dead) { int t = ctype(ivec2(floor(p))); dead = !(t == T_FLUID || t == T_OUT); }
  if (dead) {
    vec2 q = vec2(0.0);
    for (int k = 0; k < 6; k++) {
      vec2 h = vec2(hash(vec2(pc) + uSeed * 17.31 + float(k) * 3.7), hash(vec2(pc.yx) * 1.37 + uSeed * 9.13 + float(k) * 5.1));
      q = vec2(1.0) + h * (N - 2.0);
      if (ctype(ivec2(floor(q))) == T_FLUID) break;
    }
    p = q;
    age = 0.0;
    life = 1.5 + 4.5 * hash(vec2(pc) * 0.71 + uSeed);
  }
  outColor = vec4(p, age, life);
}`);

export const PARTICLE_DRAW_VS = HEAD + GRID + `
uniform sampler2D uState;
uniform sampler2D uVel;
uniform int uPW;
uniform vec4 uXf;
uniform float uDx;
uniform float uStreak;
uniform float uInvDx;
uniform float uSpeedRef;
out float vA;
out vec3 vC;
void main() {
  int id = gl_VertexID >> 1;
  int e = gl_VertexID & 1;
  vec4 s = texelFetch(uState, ivec2(id % uPW, id / uPW), 0);
  vec2 p = s.xy;
  vec2 v = velAt(uVel, p);
  vec2 q = e == 0 ? p : p - v * uStreak * uInvDx;
  vec2 w = q * uDx;
  gl_Position = vec4(w * uXf.xy + uXf.zw, 0.0, 1.0);
  float fade = smoothstep(0.0, 0.5, s.z) * (1.0 - smoothstep(s.w - 0.8, s.w, s.z));
  if (s.w <= 0.0) fade = 0.0;
  float sp = clamp(length(v) / max(uSpeedRef, 1e-4), 0.0, 1.5);
  vC = mix(vec3(0.55, 0.75, 1.0), vec3(1.0, 0.92, 0.8), clamp(sp, 0.0, 1.0));
  vA = fade * (e == 0 ? 1.0 : 0.0) * (0.35 + 0.65 * min(sp, 1.0));
}`;

export const PARTICLE_DRAW_FS = HEAD + `
in float vA;
in vec3 vC;
uniform float uAlpha;
out vec4 outColor;
void main() { outColor = vec4(vC * vA * uAlpha, 0.0); }`;

/** statistics: first-level 4×4 reduction from grid cells. uWhich 0/1/2 → different channel sets */
export const STATS_FS = fs(`
uniform sampler2D uVel;
uniform sampler2D uDivB;
uniform sampler2D uP;
uniform sampler2D uVort;
uniform sampler2D uTS;
uniform float uInvDx;
uniform float uDx;
uniform float uNu;
uniform int uWhich;
vec2 ucell(ivec2 c) {
  vec2 a = F(uVel, c).xy;
  return 0.5 * vec2(a.x + F(uVel, c + ivec2(1, 0)).x, a.y + F(uVel, c + ivec2(0, 1)).y);
}
void main() {
  ivec2 o = ivec2(gl_FragCoord.xy);
  vec4 acc = vec4(0.0);
  float dA = uDx * uDx;
  ivec2 nb4[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
  for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
    ivec2 c = o * 4 + ivec2(i, j);
    if (c.x >= uN.x || c.y >= uN.y) continue;
    int t = ctype(c);
    if (uWhich == 0) {
      if (t != T_FLUID) continue;
      vec2 uc = ucell(c);
      vec2 a = F(uVel, c).xy;
      float dv = abs((F(uVel, c + ivec2(1, 0)).x - a.x + F(uVel, c + ivec2(0, 1)).y - a.y) * uInvDx);
      float w = F(uVort, c).r;
      acc.x = max(acc.x, length(uc));
      acc.y = max(acc.y, dv);
      acc.z += 0.5 * dot(uc, uc) * dA;
      acc.w += w * w * dA;
    } else if (uWhich == 1) {
      if (t == T_OBST) {
        for (int k = 0; k < 4; k++) {
          ivec2 nb = c + nb4[k];
          if (ctype(nb) != T_FLUID) continue;
          vec2 d = -vec2(nb4[k]);           // unit normal from fluid into the body
          float p = F(uP, nb).r;
          vec2 un = ucell(nb);
          vec2 ut = un - dot(un, d) * d;    // tangential slip of the adjacent fluid
          acc.xy += p * d * uDx + 2.0 * uNu * ut;
        }
      } else if (t == T_FLUID) {
        float p = F(uP, c).r;
        acc.z += p * dA;
        acc.w += p * p * dA;
      }
    } else {
      if (t != T_FLUID) continue;
      vec2 uc = ucell(c);
      float T = F(uTS, c).x;
      acc.x = max(acc.x, abs(F(uDivB, c).r));
      acc.y += 1.0;
      acc.z += uc.y * T * dA;
      acc.w = max(acc.w, abs(T));
    }
  }
  outColor = acc;
}`);

export const REDUCE_FS = HEAD + FS_IO + `
uniform sampler2D uSrc;
uniform ivec2 uSrcN;
uniform vec4 uMax;
void main() {
  ivec2 o = ivec2(gl_FragCoord.xy);
  vec4 s = vec4(0.0), m = vec4(0.0);
  for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
    ivec2 c = o * 4 + ivec2(i, j);
    if (c.x >= uSrcN.x || c.y >= uSrcN.y) continue;
    vec4 v = texelFetch(uSrc, c, 0);
    s += v; m = max(m, v);
  }
  outColor = mix(s, m, uMax);
}`;

/** probe: px 0 → (u, v, p, ω); px 1 → (T, s, celltype, |dye|) */
export const PROBE_FS = fs(`
uniform sampler2D uVel;
uniform sampler2D uP;
uniform sampler2D uVort;
uniform sampler2D uTS;
uniform sampler2D uDye;
uniform vec2 uPos;
void main() {
  int px = int(gl_FragCoord.x);
  if (px == 0) {
    vec2 v = velAt(uVel, uPos);
    outColor = vec4(v, bilin(uP, uPos - 0.5).r, bilin(uVort, uPos - 0.5).r);
  } else {
    vec4 ts = bilin(uTS, uPos - 0.5);
    outColor = vec4(ts.x, ts.y, float(ctype(ivec2(floor(uPos)))), length(bilin(uDye, uPos - 0.5).rgb));
  }
}`);

/** velocity profiles along two lines (row 0: u along line A, row 1: v along line B) */
export const PROFILE_FS = fs(`
uniform sampler2D uVel;
uniform vec4 uLineA;
uniform vec4 uLineB;
uniform float uM;
void main() {
  ivec2 o = ivec2(gl_FragCoord.xy);
  float s = (float(o.x) + 0.5) / uM;
  if (o.y == 0) { vec2 P = mix(uLineA.xy, uLineA.zw, s); outColor = vec4(velAt(uVel, P), P); }
  else { vec2 P = mix(uLineB.xy, uLineB.zw, s); outColor = vec4(velAt(uVel, P), P); }
}`);
