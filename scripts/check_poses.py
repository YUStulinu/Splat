#!/usr/bin/env python3
"""How accurate are the camera poses COLMAP recovered from a synthetic capture? Compares the camera
centers of a COLMAP model with the true path of scripts/make_test_video.py (same arguments), after the
best similarity transform (Umeyama 1991: SfM fixes neither scale nor the world frame).

usage: python scripts/check_poses.py data/museum/sparse/0 --frames 180 --center 0,1.25,0 --radius 1.45
"""
import argparse
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np


def read_images_bin(path):
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4)
            q = struct.unpack("<4d", f.read(32))
            t = struct.unpack("<3d", f.read(24))
            f.read(4)
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            npts = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * npts)
            w, x, y, z = q
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            out[name.decode()] = -R.T @ np.array(t)
    return out


def true_eye(i, frames, center, radius):
    # The path of make_test_video.py.
    cx, cy, cz = center
    t = i / frames
    a = 2 * math.pi * 1.05 * t
    elev = math.radians(18 + 14 * math.sin(2 * math.pi * 2 * t))
    r = radius * (1 + 0.08 * math.sin(2 * math.pi * 3 * t + 1))
    return np.array([cx + r * math.cos(elev) * math.sin(a), cy + r * math.sin(elev), cz + r * math.cos(elev) * math.cos(a)])


def umeyama(src, dst):
    """s, R, t minimizing |dst - (s R src + t)|^2."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (xs ** 2).sum() / len(src)
    s = np.trace(np.diag(D) @ S) / var
    return s, R, mu_d - s * R @ mu_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--frames", type=int, default=180)
    ap.add_argument("--center", default="0,1.25,0")
    ap.add_argument("--radius", type=float, default=1.45)
    args = ap.parse_args()
    centers = read_images_bin(Path(args.model) / "images.bin")
    c = tuple(map(float, args.center.split(",")))
    est, ref = [], []
    for name, pos in sorted(centers.items()):
        m = re.search(r"(\d+)", name)
        if not m:
            continue
        est.append(pos)
        ref.append(true_eye(int(m.group(1)), args.frames, c, args.radius))
    est, ref = np.array(est), np.array(ref)
    s, R, t = umeyama(est, ref)
    aligned = (s * (R @ est.T)).T + t
    err = np.linalg.norm(aligned - ref, axis=1)
    print(f"{len(est)} registered cameras; after a similarity alignment, camera center error: "
          f"mean {err.mean() * 1000:.1f} mm, max {err.max() * 1000:.1f} mm "
          f"({100 * err.mean() / args.radius:.2f}% of the {args.radius} m orbit radius)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
