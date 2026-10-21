"""
3D Gaussian splatting trained with Anvil: the parameters are Anvil Parameters, the forward pass is
Anvil's autograd graph (Splat's rasterizer and loss as Functions), the update is Anvil's AdamW, and
adaptive density control runs on the CuPy arrays in between - the same schedule as `splat train`.

usage (with Anvil's environment):
    python python/train_anvil.py data/tandt/truck --iters 7000 --eval --out output/truck_anvil
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import anvil  # noqa: F401
except ImportError:  # Anvil next to this project (C:/VSCode/ProiecteVSCode/Anvil)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Anvil"))
from anvil.nn.module import Parameter
from anvil.optim import AdamW

from splat_anvil import Dataset, photometric_loss, rasterize, last_visibility
from splat_anvil.lib import write_ply
from splat_anvil.ops import l1_ssim, psnr

GROUPS = ["means", "log_scales", "quats", "opacities", "sh_dc", "sh_rest"]


class Model:
    """The Gaussians as Anvil Parameters, one AdamW per group (each group has its own learning rate)."""

    def __init__(self, arrays, lrs):
        self.lrs = dict(lrs)
        self.params, self.opts = {}, {}
        for name, a in arrays.items():
            self._set(name, cp.asarray(a), None, None, None)

    def _set(self, name, data, m, v, t):
        p = Parameter(data)
        opt = AdamW([p], lr=self.lrs[name], betas=(0.9, 0.999), eps=1e-15, weight_decay=0.0, decay=lambda n, q: False)
        if m is not None:
            opt.m[...] = m.ravel()
            opt.v[...] = v.ravel()
            opt._t[...] = t
        self.params[name] = p
        self.opts[name] = opt

    @property
    def count(self):
        return self.params["means"].data.shape[0]

    def step(self, means_lr):
        self.opts["means"].lr = means_lr
        for o in self.opts.values():
            o.step()
            o.zero_grad()

    def rebuild(self, keep_rows, extra):
        """Keeps `keep_rows` (with their Adam moments) and appends `extra` (dict of arrays, zero moments).

        One group at a time, releasing each old group before building the next, so that the peak is the
        model plus one group's new arrays (on a 6 GB GPU the SH group of a 2M-Gaussian model alone is
        ~350 MB per array)."""
        pool = cp.get_default_memory_pool()
        for name in GROUPS:
            p, opt = self.params.pop(name), self.opts.pop(name)
            shape = p.data.shape
            t = opt._t.copy()
            z = cp.zeros_like(extra[name])
            data = cp.concatenate([p.data[keep_rows], extra[name]])
            m = cp.concatenate([opt.m.reshape(shape)[keep_rows], z])
            v = cp.concatenate([opt.v.reshape(shape)[keep_rows], z])
            # Parameter._flat and FlatParameters.params reference each other: break the cycle so the
            # old buffers go now, not at the next run of the cycle collector.
            p._flat = None
            p._grad = None
            p.data = None
            opt.flat.params = []
            del p, opt, z
            extra[name] = None
            pool.free_all_blocks()
            self._set(name, data, m, v, t)
            del data, m, v
            pool.free_all_blocks()

    def reset_opacity(self, max_opacity=0.01):
        p, opt = self.params["opacities"], self.opts["opacities"]
        p.data[...] = cp.minimum(p.data, math.log(max_opacity / (1 - max_opacity)))
        opt.m[...] = 0
        opt.v[...] = 0


def quat_to_rot(q):
    q = q / cp.linalg.norm(q, axis=1, keepdims=True)
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return cp.stack([
        cp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y)], 1),
        cp.stack([2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x)], 1),
        cp.stack([2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)], 1),
    ], 1)


def densify(model, accum, denom, max_radii, extent, prune_big, thr=2e-4, percent_dense=0.01):
    P = {k: p.data for k, p in model.params.items()}
    grad = cp.where(denom > 0, accum / cp.maximum(denom, 1), 0)
    ms = cp.exp(P["log_scales"].max(axis=1))
    op = 1 / (1 + cp.exp(-P["opacities"][:, 0]))
    hot = grad >= thr
    split = hot & (ms > percent_dense * extent)
    clone = hot & ~split
    transparent = op < 0.005
    big_world = prune_big & (ms > 0.1 * extent)
    big_screen = cp.zeros_like(big_world)  # off, as in the reference implementation (see DensifyOptions)
    keep = ~split & ~(transparent | big_world | big_screen)
    clones = clone & ~(transparent | big_world)
    children = split & ~transparent & ~(prune_big & (ms / 1.6 > 0.1 * extent))
    extra = {}
    ci, si = cp.nonzero(clones)[0], cp.nonzero(children)[0]
    R = quat_to_rot(P["quats"][si])
    s = cp.exp(P["log_scales"][si])
    for name in GROUPS:
        a = P[name]
        parts = [a[ci]]
        for _ in range(2):
            if name == "means":
                z = cp.random.standard_normal(s.shape, dtype=cp.float32) * s
                parts.append(a[si] + cp.einsum("nij,nj->ni", R, z))
            elif name == "log_scales":
                parts.append(a[si] - math.log(1.6))
            else:
                parts.append(a[si])
        extra[name] = cp.concatenate(parts)
    before = model.count
    model.rebuild(cp.nonzero(keep)[0], extra)
    return before, int(ci.size), int(si.size), model.count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--out", default="output/anvil")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--max-width", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cp.random.seed(args.seed)
    # Cap CuPy's memory pool, leaving room for the rasterizer's own buffers: at the cap the pool frees
    # its cached blocks instead of growing, and the driver never has to page GPU memory to the host.
    free, _ = cp.cuda.runtime.memGetInfo()
    cp.get_default_memory_pool().set_limit(size=int(free * 0.75))
    rng = np.random.default_rng(args.seed)

    ds = Dataset(args.dataset, max_width=args.max_width, test_every=8 if args.eval else 0)
    n_train, n_test = ds.count("train"), ds.count("test")
    extent = ds.extent
    means, log_scales, quats, opacities, sh = ds.initial_gaussians()
    lrs = {"means": 1.6e-4 * extent, "log_scales": 5e-3, "quats": 1e-3, "opacities": 0.05, "sh_dc": 2.5e-3, "sh_rest": 2.5e-3 / 20}
    model = Model({"means": means, "log_scales": log_scales, "quats": quats, "opacities": opacities, "sh_dc": sh[:, :1], "sh_rest": sh[:, 1:]}, lrs)
    print(f"{n_train} training + {n_test} test views, {model.count} initial Gaussians, extent {extent:.3f}")
    cams = [ds.camera(i) for i in range(n_train)]
    images = [None] * n_train
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    accum = cp.zeros(model.count, cp.float32)
    denom = cp.zeros(model.count, cp.float32)
    max_radii = cp.zeros(model.count, cp.int32)
    degree, order, t0 = 0, [], time.perf_counter()
    log = open(out / "train_log.csv", "w")
    log.write("iteration,loss,gaussians,seconds\n")
    for it in range(1, args.iters + 1):
        if it % 1000 == 0 and degree < 3:
            degree += 1
        if not order:
            order = list(rng.permutation(n_train))
        i = int(order.pop())
        # The images stay on the host as bytes (all of them as float32 on the GPU would take ~1.4 GB for
        # Truck); each step uploads one and converts it there.
        if images[i] is None:
            images[i] = ds.image_u8(i)
        target = cp.ascontiguousarray(cp.asarray(images[i]).transpose(2, 0, 1)).astype(cp.float32) / 255.0
        P = model.params
        image = rasterize(P["means"], P["log_scales"], P["quats"], P["opacities"], P["sh_dc"], P["sh_rest"], cams[i], degree)
        loss = photometric_loss(image, target)
        loss.backward()

        n = model.count
        if it < 15000:
            radii, g2d = last_visibility(n)
            w, h = cams[i][16], cams[i][17]
            vis = radii > 0
            norm = cp.sqrt((g2d[:, 0] * w / 2) ** 2 + (g2d[:, 1] * h / 2) ** 2)
            accum += cp.where(vis, norm, 0)
            denom += vis
            max_radii = cp.where(vis, cp.maximum(max_radii, radii), max_radii)
        t = min(1.0, it / args.iters)
        model.step(math.exp(math.log(1.6e-4 * extent) * (1 - t) + math.log(1.6e-6 * extent) * t))
        if 500 < it < 15000 and it % 100 == 0:
            densify(model, accum, denom, max_radii, extent, prune_big=it > 3000)
            # The old optimizers and parameters reference each other (Parameter._flat <-> FlatParameters):
            # only the cycle collector frees them, so run it now rather than whenever Python gets to it,
            # then give CuPy's cached blocks of the old sizes back.
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            accum = cp.zeros(model.count, cp.float32)
            denom = cp.zeros(model.count, cp.float32)
            max_radii = cp.zeros(model.count, cp.int32)
        if it < 15000 and it % 3000 == 0:
            model.reset_opacity()
        if it % 100 == 0:
            el = time.perf_counter() - t0
            lv = float(loss.data)
            log.write(f"{it},{lv},{model.count},{el}\n")
            used = cp.get_default_memory_pool().total_bytes() / 1e6
            print(f"\r  iter {it:6d} / {args.iters}  loss {lv:.4f}  {model.count:8d} Gaussians  SH {degree}  {el:.0f} s  CuPy pool {used:.0f} MB   ",
                  end="", flush=True)
    elapsed = time.perf_counter() - t0
    print()
    P = {k: p.data for k, p in model.params.items()}
    sh_all = cp.concatenate([P["sh_dc"], P["sh_rest"]], axis=1)
    write_ply(out / "point_cloud.ply", *(cp.asnumpy(P[k]) for k in ["means", "log_scales", "quats", "opacities"]), cp.asnumpy(sh_all), degree)
    metrics = {"iterations": args.iters, "gaussians": model.count, "train_seconds": elapsed}
    if n_test:
        ps, ss = [], []
        from anvil.autograd import no_grad
        with no_grad():
            for j in range(n_test):
                cam = ds.camera(j, "test")
                img = rasterize(*(model.params[k] for k in GROUPS), cam, degree)
                target = cp.asarray(ds.image(j, "test"))
                ps.append(psnr(img.data, target))
                ss.append(l1_ssim(img.data, target)[1])
        metrics["test_psnr"] = float(np.mean(ps))
        metrics["test_ssim"] = float(np.mean(ss))
        print(f"test PSNR {metrics['test_psnr']:.2f}  SSIM {metrics['test_ssim']:.4f} over {n_test} views")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"{model.count} Gaussians, {elapsed:.0f} s; wrote {out / 'point_cloud.ply'}")


if __name__ == "__main__":
    main()
