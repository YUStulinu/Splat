// Node test of the viewer's file loaders: a PLY in the reference layout (as `splat train` writes it)
// and a .splatw (as `splat export` writes it), built byte by byte here from the format descriptions.
import assert from "node:assert/strict";
import { parsePly, parseSplatw, parseAny } from "../loaders.js";

function makePly(n, degree) {
  const rest = (degree + 1) * (degree + 1) - 1;
  const names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"];
  for (let i = 0; i < 3 * rest; i++) names.push("f_rest_" + i);
  names.push("opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3");
  const header = "ply\nformat binary_little_endian 1.0\nelement vertex " + n + "\n" + names.map((p) => "property float " + p + "\n").join("") + "end_header\n";
  const h = new TextEncoder().encode(header);
  const buf = new ArrayBuffer(h.length + n * names.length * 4);
  new Uint8Array(buf).set(h);
  const f = new DataView(buf, h.length);
  for (let i = 0; i < n; i++)
    names.forEach((name, k) => {
      let v = 0;
      if (name === "x") v = i;
      else if (name === "y") v = -i;
      else if (name === "z") v = 0.5;
      else if (name.startsWith("f_dc_")) v = 0.1 * Number(name.slice(5));
      else if (name.startsWith("f_rest_")) v = Number(name.slice(7)) / 100;  // channel-major index
      else if (name === "opacity") v = 0;  // logit 0: opacity 0.5
      else if (name.startsWith("scale_")) v = Math.log(0.1 * (1 + Number(name.slice(6))));
      else if (name === "rot_0") v = 2;  // unnormalized
      f.setFloat32((i * names.length + k) * 4, v, true);
    });
  return buf;
}

{
  const s = parsePly(makePly(3, 3));
  assert.equal(s.count, 3);
  assert.equal(s.degree, 3);
  assert.equal(s.coeffs, 16);
  assert.deepEqual(Array.from(s.positions.slice(3, 6)), [1, -1, 0.5]);
  assert.ok(Math.abs(s.opacities[0] - 0.5) < 1e-6);
  assert.ok(Math.abs(s.scales[1] - 0.2) < 1e-6);
  assert.equal(s.rotations[0], 1);  // normalized
  // SH: coefficient-major in memory; f_rest_k is channel-major (15 per channel).
  const base = 3 * 16;  // second Gaussian
  assert.ok(Math.abs(s.sh[base + 1] - 0.1) < 1e-6);          // DC green
  assert.ok(Math.abs(s.sh[base + 3 * 1 + 0] - 0.0) < 1e-6);  // coefficient 1, red = f_rest_0
  assert.ok(Math.abs(s.sh[base + 3 * 1 + 1] - 0.15) < 1e-6); // coefficient 1, green = f_rest_15
  assert.ok(Math.abs(s.sh[base + 3 * 15 + 2] - 0.44) < 1e-6); // coefficient 15, blue = f_rest_44
}
{
  const s = parsePly(makePly(2, 1));
  assert.equal(s.degree, 1);
  assert.equal(s.coeffs, 4);
}
{
  // .splatw: header, positions, scales, rotations, colors (+opacity), higher-order SH.
  const n = 2, degree = 1, rest = 3;
  const buf = new ArrayBuffer(64 + n * (12 + 3 + 4 + 4 + 3 * rest));
  const dv = new DataView(buf);
  new Uint8Array(buf).set(new TextEncoder().encode("SPLATW01"));
  dv.setUint32(8, n, true);
  dv.setUint32(12, degree, true);
  dv.setFloat32(16, -5, true); dv.setFloat32(20, 0, true);   // log-scale range
  dv.setFloat32(24, -2, true); dv.setFloat32(28, 2, true);   // DC range
  dv.setFloat32(32, 0.5, true);                               // SH range
  let at = 64;
  for (let i = 0; i < 3 * n; i++) dv.setFloat32(at + 4 * i, i, true);
  at += 12 * n;
  const u = new Uint8Array(buf, at);
  u.fill(255, 0, 3 * n);                 // scales: exp(0) = 1
  u.set([255, 128, 128, 128, 255, 128, 128, 128], 3 * n);  // rotations ~ identity
  u.set([128, 128, 128, 255, 0, 0, 0, 0], 3 * n + 4 * n);  // colors, opacity
  const s = parseSplatw(buf);
  assert.equal(s.count, 2);
  assert.equal(s.degree, 1);
  assert.deepEqual(Array.from(s.positions), [0, 1, 2, 3, 4, 5]);
  assert.ok(Math.abs(s.scales[0] - 1) < 1e-6);
  assert.ok(s.rotations[0] > 0.99);
  assert.ok(Math.abs(s.opacities[0] - 1) < 1e-6 && s.opacities[1] === 0);
  assert.ok(Math.abs(s.sh[0] - 2 * 128 / 255 * 2 + 2) < 1e-5);
  assert.equal(parseAny(buf, "x.bin").count, 2);
}
console.log("loader tests passed");
