// Depth sorting off the main thread: a 16-bit counting sort of the Gaussians by view-space depth,
// back to front (alpha blending needs the far ones drawn first).
let positions = null;
let count = 0;
let depths = null, keys = null, counts = null, order = null;

self.onmessage = (e) => {
  const m = e.data;
  if (m.positions) {
    positions = m.positions;
    count = positions.length / 3;
    depths = new Float32Array(count);
    keys = new Uint16Array(count);
    counts = new Uint32Array(65536);
    return;
  }
  if (m.view && positions) {
    const f = m.view;  // the camera's forward axis (world) and its offset: depth = dot(f, p) + f[3]
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < count; i++) {
      const d = f[0] * positions[3 * i] + f[1] * positions[3 * i + 1] + f[2] * positions[3 * i + 2] + f[3];
      depths[i] = d;
      if (d < lo) lo = d;
      if (d > hi) hi = d;
    }
    const scale = 65535 / Math.max(hi - lo, 1e-9);
    counts.fill(0);
    for (let i = 0; i < count; i++) {
      // Far first: invert the key.
      const k = 65535 - Math.min(65535, Math.max(0, Math.floor((depths[i] - lo) * scale)));
      keys[i] = k;
      counts[k]++;
    }
    let sum = 0;
    for (let k = 0; k < 65536; k++) { const c = counts[k]; counts[k] = sum; sum += c; }
    order = new Uint32Array(count);
    for (let i = 0; i < count; i++) order[counts[keys[i]]++] = i;
    self.postMessage({ order, id: m.id }, [order.buffer]);
  }
};
