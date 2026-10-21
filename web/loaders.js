// Loaders for Gaussian splat files. Each returns a common in-memory layout:
//   { count, degree, positions: Float32Array(3n), scales: Float32Array(3n) (linear),
//     rotations: Float32Array(4n) (normalized w,x,y,z), opacities: Float32Array(n) (0..1),
//     sh: Float32Array(n * 3 * coeffs) (coefficient-major, rgb inner), coeffs }
// Supported: the reference implementation's PLY, Splat's compact .splatw, and the common .splat.

const SH_C0 = 0.28209479177387814;

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

function normalizeQuats(rot, n) {
  for (let i = 0; i < n; i++) {
    const w = rot[4 * i], x = rot[4 * i + 1], y = rot[4 * i + 2], z = rot[4 * i + 3];
    const l = Math.hypot(w, x, y, z) || 1;
    rot[4 * i] = w / l; rot[4 * i + 1] = x / l; rot[4 * i + 2] = y / l; rot[4 * i + 3] = z / l;
  }
}

export function parsePly(buffer) {
  const bytes = new Uint8Array(buffer);
  // The header is ASCII up to "end_header\n".
  const headerEnd = findSequence(bytes, "end_header");
  if (headerEnd < 0) throw new Error("not a PLY file");
  let dataStart = headerEnd + "end_header".length;
  while (bytes[dataStart] !== 10) dataStart++;
  dataStart++;
  const header = new TextDecoder().decode(bytes.subarray(0, headerEnd));
  if (!header.includes("binary_little_endian")) throw new Error("only binary little-endian PLY files are supported");
  const lines = header.split(/\r?\n/);
  let count = 0, inVertex = false;
  const props = [];
  const sizes = { float: 4, float32: 4, double: 8, uchar: 1, uint8: 1, char: 1, int8: 1, short: 2, ushort: 2, int: 4, uint: 4, int32: 4, uint32: 4 };
  for (const line of lines) {
    const w = line.trim().split(/\s+/);
    if (w[0] === "element") { inVertex = w[1] === "vertex"; if (inVertex) count = parseInt(w[2]); }
    else if (w[0] === "property" && inVertex) props.push({ type: w[1], name: w[2], size: sizes[w[1]] });
  }
  let stride = 0;
  const off = {};
  for (const p of props) { off[p.name] = { at: stride, type: p.type }; stride += p.size; }
  for (const n of ["x", "y", "z", "scale_0", "rot_0", "opacity", "f_dc_0"])
    if (!(n in off)) throw new Error(`PLY without property ${n}: not a Gaussian splat`);
  let rest = 0;
  while (("f_rest_" + rest) in off) rest++;
  rest = Math.floor(rest / 3);
  const degree = rest >= 15 ? 3 : rest >= 8 ? 2 : rest >= 3 ? 1 : 0;
  const coeffs = (degree + 1) * (degree + 1);
  const view = new DataView(buffer, dataStart);
  const positions = new Float32Array(3 * count), scales = new Float32Array(3 * count), rotations = new Float32Array(4 * count);
  const opacities = new Float32Array(count), sh = new Float32Array(count * 3 * coeffs);
  const get = (row, name) => view.getFloat32(row + off[name].at, true);
  const restOff = [];
  for (let c = 0; c < 3; c++) for (let j = 1; j < coeffs; j++) restOff.push(off["f_rest_" + (c * rest + j - 1)].at);
  const dcOff = [off.f_dc_0.at, off.f_dc_1.at, off.f_dc_2.at];
  const sOff = [off.scale_0.at, off.scale_1.at, off.scale_2.at], rOff = [off.rot_0.at, off.rot_1.at, off.rot_2.at, off.rot_3.at];
  for (let i = 0; i < count; i++) {
    const row = i * stride;
    positions[3 * i] = get(row, "x"); positions[3 * i + 1] = get(row, "y"); positions[3 * i + 2] = get(row, "z");
    for (let k = 0; k < 3; k++) scales[3 * i + k] = Math.exp(view.getFloat32(row + sOff[k], true));
    for (let k = 0; k < 4; k++) rotations[4 * i + k] = view.getFloat32(row + rOff[k], true);
    opacities[i] = sigmoid(get(row, "opacity"));
    const base = i * 3 * coeffs;
    for (let c = 0; c < 3; c++) sh[base + c] = view.getFloat32(row + dcOff[c], true);
    for (let c = 0; c < 3; c++)
      for (let j = 1; j < coeffs; j++) sh[base + 3 * j + c] = view.getFloat32(row + restOff[c * (coeffs - 1) + j - 1], true);
  }
  normalizeQuats(rotations, count);
  return { count, degree, coeffs, positions, scales, rotations, opacities, sh };
}

export function parseSplatw(buffer) {
  const dv = new DataView(buffer);
  const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 8));
  if (magic !== "SPLATW01") throw new Error("not a .splatw file");
  const count = dv.getUint32(8, true), degree = dv.getUint32(12, true);
  const sLo = dv.getFloat32(16, true), sHi = dv.getFloat32(20, true);
  const dLo = dv.getFloat32(24, true), dHi = dv.getFloat32(28, true);
  const shR = dv.getFloat32(32, true);
  const coeffs = (degree + 1) * (degree + 1), rest = coeffs - 1;
  let at = 64;
  const positions = new Float32Array(buffer.slice(at, at + 12 * count)); at += 12 * count;
  const qs = new Uint8Array(buffer, at, 3 * count); at += 3 * count;
  const qr = new Uint8Array(buffer, at, 4 * count); at += 4 * count;
  const qc = new Uint8Array(buffer, at, 4 * count); at += 4 * count;
  const qh = new Uint8Array(buffer, at, 3 * rest * count);
  const scales = new Float32Array(3 * count), rotations = new Float32Array(4 * count), opacities = new Float32Array(count);
  const sh = new Float32Array(count * 3 * coeffs);
  for (let i = 0; i < 3 * count; i++) scales[i] = Math.exp(sLo + (sHi - sLo) * qs[i] / 255);
  for (let i = 0; i < 4 * count; i++) rotations[i] = qr[i] / 255 * 2 - 1;
  for (let i = 0; i < count; i++) {
    const base = i * 3 * coeffs;
    for (let c = 0; c < 3; c++) sh[base + c] = dLo + (dHi - dLo) * qc[4 * i + c] / 255;
    opacities[i] = qc[4 * i + 3] / 255;
    for (let c = 0; c < 3; c++)
      for (let j = 1; j <= rest; j++) sh[base + 3 * j + c] = -shR + 2 * shR * qh[i * 3 * rest + c * rest + j - 1] / 255;
  }
  normalizeQuats(rotations, count);
  return { count, degree, coeffs, positions, scales, rotations, opacities, sh };
}

// The .splat format (32 bytes per Gaussian, no view dependence): position, scale (linear), RGBA, rotation.
export function parseSplat(buffer) {
  const count = Math.floor(buffer.byteLength / 32);
  const f = new Float32Array(buffer), u = new Uint8Array(buffer);
  const positions = new Float32Array(3 * count), scales = new Float32Array(3 * count), rotations = new Float32Array(4 * count);
  const opacities = new Float32Array(count), sh = new Float32Array(3 * count);
  for (let i = 0; i < count; i++) {
    for (let k = 0; k < 3; k++) { positions[3 * i + k] = f[8 * i + k]; scales[3 * i + k] = f[8 * i + 3 + k]; }
    for (let c = 0; c < 3; c++) sh[3 * i + c] = (u[32 * i + 24 + c] / 255 - 0.5) / SH_C0;
    opacities[i] = u[32 * i + 27] / 255;
    for (let k = 0; k < 4; k++) rotations[4 * i + k] = (u[32 * i + 28 + k] - 128) / 128;
  }
  normalizeQuats(rotations, count);
  return { count, degree: 0, coeffs: 1, positions, scales, rotations, opacities, sh };
}

export function parseAny(buffer, name) {
  const lower = (name || "").toLowerCase();
  const head = new TextDecoder().decode(new Uint8Array(buffer, 0, Math.min(8, buffer.byteLength)));
  if (head.startsWith("SPLATW01")) return parseSplatw(buffer);
  if (head.startsWith("ply")) return parsePly(buffer);
  if (lower.endsWith(".splat")) return parseSplat(buffer);
  throw new Error("unknown file format (expected .ply, .splatw or .splat)");
}

function findSequence(bytes, text) {
  const t = new TextEncoder().encode(text);
  const limit = Math.min(bytes.length, 1 << 20);
  outer: for (let i = 0; i + t.length <= limit; i++) {
    for (let j = 0; j < t.length; j++) if (bytes[i + j] !== t[j]) continue outer;
    return i;
  }
  return -1;
}
