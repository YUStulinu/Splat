// A WebGL2 Gaussian splat renderer. It draws every Gaussian as an instanced screen-space quad,
// back to front, with the same projection as the trainer: the EWA approximation with the Jacobian
// clamped to 1.3x the field of view, a 0.3 px^2 low-pass filter, a 3-sigma footprint, opacity capped
// at 0.99, and the color from spherical harmonics (up to degree 3) in the viewing direction.

import { parseAny } from "./loaders.js";

const TEX_WIDTH = 4096;

const VERTEX = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;

in vec2 corner;
in uint index;

uniform highp sampler2D geo;
uniform usampler2D shTex;
uniform mat3 R;          // world to camera rotation (camera: x right, y down, z forward)
uniform vec3 T;
uniform vec2 focal;      // pixels
uniform vec2 principal;  // pixels
uniform vec2 viewport;   // pixels
uniform vec3 camPos;
uniform int degree;
uniform int shTexels;

out vec4 vColor;
out vec2 vPos;

ivec2 tc(uint t) { return ivec2(int(t % ${TEX_WIDTH}u), int(t / ${TEX_WIDTH}u)); }

// Two coefficients per uint (half floats), four uints per texel.
float shCoeff(uint base, int k) {
  uvec4 t = texelFetch(shTex, tc(base + uint(k / 8)), 0);
  int j = (k / 2) % 4;
  uint w = j == 0 ? t.x : (j == 1 ? t.y : (j == 2 ? t.z : t.w));
  vec2 h = unpackHalf2x16(w);
  return (k % 2) == 0 ? h.x : h.y;
}
vec3 sh(uint base, int i) { return vec3(shCoeff(base, 3 * i), shCoeff(base, 3 * i + 1), shCoeff(base, 3 * i + 2)); }

void main() {
  vec4 t0 = texelFetch(geo, tc(index * 3u), 0);
  vec4 t1 = texelFetch(geo, tc(index * 3u + 1u), 0);
  vec4 t2 = texelFetch(geo, tc(index * 3u + 2u), 0);
  vec3 p = t0.xyz;
  vec3 c = R * p + T;
  if (c.z <= 0.2) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }

  mat3 S = mat3(t1.x, t1.y, t1.z, t1.y, t1.w, t2.x, t1.z, t2.x, t2.y);
  float limx = 1.3 * 0.5 * viewport.x / focal.x, limy = 1.3 * 0.5 * viewport.y / focal.y;
  float tx = clamp(c.x / c.z, -limx, limx) * c.z, ty = clamp(c.y / c.z, -limy, limy) * c.z;
  float z2 = c.z * c.z;
  // Columns of J (2x3, padded to 3x3).
  mat3 J = mat3(focal.x / c.z, 0.0, 0.0, 0.0, focal.y / c.z, 0.0, -focal.x * tx / z2, -focal.y * ty / z2, 0.0);
  mat3 M = J * R;
  mat3 cov = M * S * transpose(M);
  float a = cov[0][0] + 0.3, b = cov[0][1], d = cov[1][1] + 0.3;
  float mid = 0.5 * (a + d);
  float rad = sqrt(max(0.25 * (a - d) * (a - d) + b * b, 1e-12));
  float l1 = mid + rad, l2 = max(mid - rad, 0.0);
  vec2 v1 = abs(b) > 1e-9 ? normalize(vec2(b, l1 - a)) : (a >= d ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 v2 = vec2(-v1.y, v1.x);

  vec2 mean = vec2(focal.x * c.x / c.z, focal.y * c.y / c.z) + principal;
  vec2 offset = corner.x * 3.0 * sqrt(l1) * v1 + corner.y * 3.0 * sqrt(l2) * v2;
  vec2 pix = mean + offset;
  gl_Position = vec4(pix.x / viewport.x * 2.0 - 1.0, 1.0 - pix.y / viewport.y * 2.0, 0.0, 1.0);
  vPos = corner * 3.0;

  // Color: SH in the viewing direction.
  uint base = index * uint(shTexels);
  vec3 dir = normalize(p - camPos);
  float x = dir.x, y = dir.y, z = dir.z;
  vec3 col = 0.28209479177387814 * sh(base, 0);
  if (degree > 0) {
    col += -0.4886025119029199 * y * sh(base, 1) + 0.4886025119029199 * z * sh(base, 2) - 0.4886025119029199 * x * sh(base, 3);
    if (degree > 1) {
      float xx = x * x, yy = y * y, zz = z * z;
      col += 1.0925484305920792 * x * y * sh(base, 4) - 1.0925484305920792 * y * z * sh(base, 5)
           + 0.31539156525252005 * (2.0 * zz - xx - yy) * sh(base, 6) - 1.0925484305920792 * x * z * sh(base, 7)
           + 0.5462742152960396 * (xx - yy) * sh(base, 8);
      if (degree > 2) {
        col += -0.5900435899266435 * y * (3.0 * xx - yy) * sh(base, 9) + 2.890611442640554 * x * y * z * sh(base, 10)
             - 0.4570457994644658 * y * (4.0 * zz - xx - yy) * sh(base, 11)
             + 0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh(base, 12)
             - 0.4570457994644658 * x * (4.0 * zz - xx - yy) * sh(base, 13) + 1.445305721320277 * z * (xx - yy) * sh(base, 14)
             - 0.5900435899266435 * x * (xx - 3.0 * yy) * sh(base, 15);
      }
    }
  }
  vColor = vec4(max(col + 0.5, vec3(0.0)), t0.w);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec4 vColor;
in vec2 vPos;
out vec4 frag;
void main() {
  float alpha = min(0.99, vColor.a * exp(-0.5 * dot(vPos, vPos)));
  if (alpha < 1.0 / 255.0) discard;
  frag = vec4(vColor.rgb * alpha, alpha);  // premultiplied, composited back to front
}`;

// --- small math helpers -------------------------------------------------------------------------

const v3 = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  norm: (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  len: (a) => Math.hypot(a[0], a[1], a[2]),
};

// Rotates v around the unit axis k by angle t (Rodrigues).
function rotate(v, k, t) {
  const c = Math.cos(t), s = Math.sin(t);
  const kv = v3.cross(k, v), kd = v3.dot(k, v);
  return [0, 1, 2].map((i) => v[i] * c + kv[i] * s + k[i] * kd * (1 - c));
}

const floatView = new Float32Array(1), intView = new Uint32Array(floatView.buffer);
function toHalf(f) {
  floatView[0] = f;
  const x = intView[0];
  const sign = (x >> 16) & 0x8000;
  let exp = ((x >> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x800000;
    return sign | ((mant >> (14 - exp)) + ((mant >> (13 - exp)) & 1));
  }
  if (exp >= 31) return sign | 0x7bff;  // clamp to the largest half
  return sign | (exp << 10) | ((mant >> 13) + ((mant >> 12) & 1));
}

// --- the viewer -----------------------------------------------------------------------------------

export class SplatViewer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl2", { antialias: false, premultipliedAlpha: true, alpha: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error("WebGL2 is not available in this browser");
    this.gl = gl;
    this.program = this.makeProgram(VERTEX, FRAGMENT);
    this.u = {};
    for (const n of ["geo", "shTex", "R", "T", "focal", "principal", "viewport", "camPos", "degree", "shTexels"])
      this.u[n] = gl.getUniformLocation(this.program, n);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const cornerLoc = gl.getAttribLocation(this.program, "corner");
    gl.enableVertexAttribArray(cornerLoc);
    gl.vertexAttribPointer(cornerLoc, 2, gl.FLOAT, false, 0, 0);
    this.indexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuffer);
    const indexLoc = gl.getAttribLocation(this.program, "index");
    gl.enableVertexAttribArray(indexLoc);
    gl.vertexAttribIPointer(indexLoc, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(indexLoc, 1);
    gl.bindVertexArray(null);

    this.background = [0, 0, 0];
    this.count = 0;
    this.drawCount = 0;
    this.degree = 0;
    this.maxDegree = 0;
    this.cameras = [];
    this.up = [0, -1, 0];
    this.fovY = 50 * Math.PI / 180;
    this.focalScale = null;  // focal length as a fraction of the image width and height (from the dataset)
    this.target = [0, 0, 0];
    this.position = [0, 0, -5];
    this.forward = [0, 0, 1];
    this.sortPending = false;
    this.lastSortView = null;
    this.sortMs = 0;
    this.worker = new Worker(new URL("./sort-worker.js", import.meta.url));
    this.worker.onmessage = (e) => this.onSorted(e.data);
    this.sortId = 0;
    this.keys = new Set();
    this.installControls();
    this.frameTimes = [];
    this.onStats = null;
    requestAnimationFrame((t) => this.frame(t));
  }

  makeProgram(vs, fs) {
    const gl = this.gl;
    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  // Uploads a parsed scene (see loaders.js).
  setScene(scene) {
    const gl = this.gl;
    const n = scene.count;
    this.count = n;
    this.maxDegree = scene.degree;
    this.degree = scene.degree;
    // Geometry texture: position + opacity, then the 6 entries of the 3D covariance.
    const rows = Math.ceil((3 * n) / TEX_WIDTH);
    const geo = new Float32Array(rows * TEX_WIDTH * 4);
    const { positions: P, scales: Sc, rotations: Q, opacities: O } = scene;
    for (let i = 0; i < n; i++) {
      const w = Q[4 * i], x = Q[4 * i + 1], y = Q[4 * i + 2], z = Q[4 * i + 3];
      const R = [
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
      ];
      const s0 = Sc[3 * i], s1 = Sc[3 * i + 1], s2 = Sc[3 * i + 2];
      const M = [R[0] * s0, R[1] * s1, R[2] * s2, R[3] * s0, R[4] * s1, R[5] * s2, R[6] * s0, R[7] * s1, R[8] * s2];
      const cxx = M[0] * M[0] + M[1] * M[1] + M[2] * M[2];
      const cxy = M[0] * M[3] + M[1] * M[4] + M[2] * M[5];
      const cxz = M[0] * M[6] + M[1] * M[7] + M[2] * M[8];
      const cyy = M[3] * M[3] + M[4] * M[4] + M[5] * M[5];
      const cyz = M[3] * M[6] + M[4] * M[7] + M[5] * M[8];
      const czz = M[6] * M[6] + M[7] * M[7] + M[8] * M[8];
      const o = 12 * i;
      geo[o] = P[3 * i]; geo[o + 1] = P[3 * i + 1]; geo[o + 2] = P[3 * i + 2]; geo[o + 3] = O[i];
      geo[o + 4] = cxx; geo[o + 5] = cxy; geo[o + 6] = cxz; geo[o + 7] = cyy;
      geo[o + 8] = cyz; geo[o + 9] = czz;
    }
    this.geoTex = this.makeTexture(this.geoTex, gl.RGBA32F, gl.RGBA, gl.FLOAT, TEX_WIDTH, rows, geo);
    // SH texture: half floats, two per uint. Phones often cap textures at 4096 rows: drop SH degrees
    // until it fits (the color then loses some view dependence, the geometry is unchanged).
    const maxRows = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    if (rows > maxRows) throw new Error(`${n.toLocaleString()} Gaussians exceed this GPU's texture size (${maxRows})`);
    while (scene.degree > 0 && Math.ceil((Math.ceil(Math.ceil(3 * scene.coeffs / 2) / 4) * n) / TEX_WIDTH) > maxRows) {
      scene.degree--;
      const c = (scene.degree + 1) * (scene.degree + 1);
      const sh = new Float32Array(n * 3 * c);
      for (let i = 0; i < n; i++) sh.set(scene.sh.subarray(i * 3 * scene.coeffs, i * 3 * scene.coeffs + 3 * c), i * 3 * c);
      scene.sh = sh;
      scene.coeffs = c;
    }
    this.maxDegree = scene.degree;
    this.degree = scene.degree;
    const values = 3 * scene.coeffs;
    this.shTexels = Math.ceil(Math.ceil(values / 2) / 4);
    const shRows = Math.ceil((this.shTexels * n) / TEX_WIDTH);
    const sh = new Uint32Array(shRows * TEX_WIDTH * 4);
    for (let i = 0; i < n; i++) {
      const src = i * values, dst = i * this.shTexels * 4;
      for (let k = 0; k < values; k += 2) {
        const a = toHalf(scene.sh[src + k]), b = k + 1 < values ? toHalf(scene.sh[src + k + 1]) : 0;
        sh[dst + k / 2] = a | (b << 16);
      }
    }
    this.shTex = this.makeTexture(this.shTex, gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, TEX_WIDTH, shRows, sh);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Uint32Array(n).map((_, i) => i), gl.DYNAMIC_DRAW);
    this.drawCount = n;
    this.worker.postMessage({ positions: new Float32Array(P) });
    this.lastSortView = null;
    if (!this.cameras.length) this.frameScene(P, n);
  }

  makeTexture(old, internal, format, type, w, h, data) {
    const gl = this.gl;
    if (old) gl.deleteTexture(old);
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, data);
    return t;
  }

  // Dataset cameras (cameras.json from the trainer): start views and the scene's up direction.
  setCameras(cams) {
    this.cameras = cams || [];
    if (!this.cameras.length) return;
    // Up: the average of the cameras' "up" (their -y axis in world space).
    let up = [0, 0, 0];
    for (const c of this.cameras) up = v3.add(up, [-c.rotation[3], -c.rotation[4], -c.rotation[5]]);
    this.up = v3.norm(up);
    const c0 = this.cameras[0];
    this.focalScale = { x: c0.fx / c0.width, y: c0.fy / c0.height };
    // Orbit target: the point the cameras look at most (least squares intersection of their axes).
    this.target = this.lookAtPoint();
    this.goToCamera(0);
  }

  lookAtPoint() {
    // Minimizes the sum of squared distances to each camera's optical axis.
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
    for (const c of this.cameras) {
      const d = [c.rotation[6], c.rotation[7], c.rotation[8]], p = c.position;
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++) {
          const m = (i === j ? 1 : 0) - d[i] * d[j];
          A[i][j] += m;
          b[i] += m * p[j];
        }
    }
    const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(A);
    if (Math.abs(D) < 1e-9) return this.cameras[0].position;
    const x = [0, 1, 2].map((k) => det(A.map((row, i) => row.map((v, j) => (j === k ? b[i] : v)))) / D);
    return x;
  }

  goToCamera(i) {
    const c = this.cameras[i];
    if (!c) return;
    this.position = c.position.slice();
    this.forward = v3.norm([c.rotation[6], c.rotation[7], c.rotation[8]]);
    const dist = v3.len(v3.sub(this.target, this.position));
    this.target = v3.add(this.position, v3.scale(this.forward, Math.max(dist, 1e-3)));
    this.cameraIndex = i;
    if (this.onCamera) this.onCamera(i);
  }

  frameScene(P, n) {
    // Center: the median of a sample of positions; distance from their spread.
    const sample = [];
    const step = Math.max(1, Math.floor(n / 20000));
    for (let i = 0; i < n; i += step) sample.push([P[3 * i], P[3 * i + 1], P[3 * i + 2]]);
    const med = [0, 1, 2].map((k) => { const v = sample.map((p) => p[k]).sort((a, b) => a - b); return v[v.length >> 1] || 0; });
    const dists = sample.map((p) => v3.len(v3.sub(p, med))).sort((a, b) => a - b);
    const r = dists[Math.floor(dists.length * 0.8)] || 1;
    this.target = med;
    this.position = v3.add(med, [0, -0.3 * r, -2.2 * r]);
    this.forward = v3.norm(v3.sub(med, this.position));
  }

  // The camera basis (rows of R): right, down, forward.
  basis() {
    // A right-handed frame with y down: right x down = forward, so right = forward x up.
    const f = v3.norm(this.forward);
    let right = v3.cross(f, this.up);
    if (v3.len(right) < 1e-6) right = [1, 0, 0];
    right = v3.norm(right);
    const down = v3.cross(f, right);
    return { right, down, f };
  }

  // --- controls ---
  installControls() {
    const c = this.canvas;
    let drag = null;
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("pointerdown", (e) => { c.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY, button: e.button, shift: e.shiftKey }; });
    c.addEventListener("pointerup", () => { drag = null; });
    c.addEventListener("pointermove", (e) => {
      if (!drag || this.touches > 1) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.button === 0 && !drag.shift) this.orbit(dx, dy);
      else this.pan(dx, dy);
    });
    c.addEventListener("wheel", (e) => { e.preventDefault(); this.dolly(Math.exp(e.deltaY * 0.001)); }, { passive: false });
    // Touch: one finger orbits, two fingers pinch (zoom) and pan.
    this.touches = 0;
    let pinch = null;
    c.addEventListener("touchstart", (e) => { this.touches = e.touches.length; if (e.touches.length === 2) pinch = this.pinchState(e); }, { passive: true });
    c.addEventListener("touchend", (e) => { this.touches = e.touches.length; pinch = null; }, { passive: true });
    c.addEventListener("touchmove", (e) => {
      if (e.touches.length === 2 && pinch) {
        const p = this.pinchState(e);
        this.dolly(pinch.d / p.d);
        this.pan(p.x - pinch.x, p.y - pinch.y);
        pinch = p;
      }
    }, { passive: true });
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      this.keys.add(e.key.toLowerCase());
      if (e.key === "c" && this.cameras.length) this.goToCamera(((this.cameraIndex || 0) + 1) % this.cameras.length);
    });
    window.addEventListener("keyup", (e) => this.keys.delete(e.key.toLowerCase()));
  }

  pinchState(e) {
    const a = e.touches[0], b = e.touches[1];
    return { d: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) || 1, x: (a.clientX + b.clientX) / 2, y: (a.clientY + b.clientY) / 2 };
  }

  orbit(dx, dy) {
    const off = v3.sub(this.position, this.target);
    // Yaw around the up axis, pitch around the camera's right axis (kept away from the poles).
    let o = rotate(off, this.up, -dx * 0.005);
    const { right } = this.basis();
    const o2 = rotate(o, right, dy * 0.005);
    const cosUp = v3.dot(v3.norm(o2), this.up);
    if (Math.abs(cosUp) < 0.98) o = o2;
    this.position = v3.add(this.target, o);
    this.forward = v3.norm(v3.scale(o, -1));
  }

  pan(dx, dy) {
    const { right, down } = this.basis();
    const dist = v3.len(v3.sub(this.target, this.position));
    const s = dist * 0.0015;
    const move = v3.add(v3.scale(right, -dx * s), v3.scale(down, -dy * s));
    this.position = v3.add(this.position, move);
    this.target = v3.add(this.target, move);
  }

  dolly(f) {
    const off = v3.sub(this.position, this.target);
    this.position = v3.add(this.target, v3.scale(off, Math.min(Math.max(f, 0.5), 2)));
  }

  fly(dt) {
    const { right, down, f } = this.basis();
    const dist = Math.max(v3.len(v3.sub(this.target, this.position)), 0.1);
    const s = dist * dt * (this.keys.has("shift") ? 1.5 : 0.5);
    let m = [0, 0, 0];
    if (this.keys.has("w")) m = v3.add(m, f);
    if (this.keys.has("s")) m = v3.sub(m, f);
    if (this.keys.has("d")) m = v3.add(m, right);
    if (this.keys.has("a")) m = v3.sub(m, right);
    if (this.keys.has("e")) m = v3.sub(m, down);
    if (this.keys.has("q")) m = v3.add(m, down);
    if (v3.len(m) === 0) return;
    m = v3.scale(v3.norm(m), s);
    this.position = v3.add(this.position, m);
    this.target = v3.add(this.target, m);
  }

  // --- rendering ---
  requestSort(forward, offset) {
    if (this.sortPending || !this.count) return;
    const last = this.lastSortView;
    if (last && v3.dot(last.f, forward) > 0.9995 && Math.abs(last.o - offset) < 1e-3 * (Math.abs(offset) + 1)) return;
    this.sortPending = true;
    this.sortStart = performance.now();
    this.lastSortView = { f: forward, o: offset };
    this.worker.postMessage({ view: new Float32Array([forward[0], forward[1], forward[2], offset]), id: ++this.sortId });
  }

  onSorted(m) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, m.order, gl.DYNAMIC_DRAW);
    this.drawCount = m.order.length;
    this.sortPending = false;
    this.sortMs = performance.now() - this.sortStart;
  }

  frame(t) {
    const dt = this.lastT ? Math.min((t - this.lastT) / 1000, 0.1) : 0;
    this.lastT = t;
    this.fly(dt);
    const gl = this.gl;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(this.canvas.clientWidth * dpr), h = Math.floor(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(this.background[0], this.background[1], this.background[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (this.count) {
      const { right, down, f } = this.basis();
      const Rm = [right, down, f];
      const T = Rm.map((r) => -v3.dot(r, this.position));
      this.requestSort(f, -v3.dot(f, this.position));
      // The dataset camera's field of view, fitted inside the canvas (a portrait phone screen keeps the
      // horizontal one).
      const focal = this.focalScale ? Math.min(this.focalScale.y * h, this.focalScale.x * w) : 0.5 * Math.min(h, w) / Math.tan(this.fovY / 2);
      gl.useProgram(this.program);
      // Column-major: column j holds R[.][j].
      gl.uniformMatrix3fv(this.u.R, false, new Float32Array([Rm[0][0], Rm[1][0], Rm[2][0], Rm[0][1], Rm[1][1], Rm[2][1], Rm[0][2], Rm[1][2], Rm[2][2]]));
      gl.uniform3fv(this.u.T, T);
      gl.uniform2f(this.u.focal, focal, focal);
      gl.uniform2f(this.u.principal, w / 2, h / 2);
      gl.uniform2f(this.u.viewport, w, h);
      gl.uniform3fv(this.u.camPos, this.position);
      gl.uniform1i(this.u.degree, this.degree);
      gl.uniform1i(this.u.shTexels, this.shTexels);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.geoTex);
      gl.uniform1i(this.u.geo, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.shTex);
      gl.uniform1i(this.u.shTex, 1);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.DEPTH_TEST);
      gl.bindVertexArray(this.vao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.drawCount);
      gl.bindVertexArray(null);
    }
    this.frameTimes.push(t);
    while (this.frameTimes.length && t - this.frameTimes[0] > 1000) this.frameTimes.shift();
    if (this.onStats) this.onStats({ fps: this.frameTimes.length, count: this.count, sortMs: this.sortMs, degree: this.degree, width: w, height: h });
    requestAnimationFrame((tt) => this.frame(tt));
  }

  async loadUrl(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const total = Number(res.headers.get("content-length")) || 0;
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      if (onProgress) onProgress(got, total);
    }
    const buf = new Uint8Array(got);
    let at = 0;
    for (const c of chunks) { buf.set(c, at); at += c.length; }
    return this.loadBuffer(buf.buffer, url);
  }

  loadBuffer(buffer, name) {
    const t0 = performance.now();
    const scene = parseAny(buffer, name);
    this.setScene(scene);
    return { count: scene.count, degree: scene.degree, ms: performance.now() - t0 };
  }
}
