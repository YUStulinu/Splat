#!/usr/bin/env python3
"""Figures for the README from training outputs.

  curves <out_dir> [<out_dir> ...] --png f.png   training loss and Gaussian count over iterations
  compare <out_dir>/iteration_N <dataset> --png f.png [--views a,b]   ground truth | render pairs
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def curves(dirs, png, labels):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for d, label in zip(dirs, labels):
        rows = list(csv.DictReader(open(Path(d) / "train_log.csv")))
        it = np.array([float(r["iteration"]) for r in rows])
        loss = np.array([float(r["loss"]) for r in rows])
        k = 25  # moving average over 250 iterations
        smooth = np.convolve(loss, np.ones(k) / k, mode="valid")
        ax[0].plot(it[k - 1:], smooth, label=label, lw=1.4)
        ax[1].plot(it, np.array([float(r["gaussians"]) for r in rows]) / 1e6, label=label, lw=1.4)
    for x in (3000, 6000, 9000, 12000):
        ax[0].axvline(x, color="0.85", lw=0.8, zorder=0)
    ax[0].set_title("training loss (0.8 L1 + 0.2 D-SSIM), moving average")
    ax[0].set_xlabel("iteration")
    ax[0].set_yscale("log")
    ax[1].set_title("Gaussians (millions)")
    ax[1].set_xlabel("iteration")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    print(f"wrote {png}")


def compare(iteration_dir, dataset, png, views, images="images"):
    d = Path(iteration_dir) / "test"
    renders = sorted(d.glob("*.png"))
    if views:
        wanted = views.split(",")
        renders = [r for r in renders if r.stem in wanted]
    rows = []
    for r in renders[:3]:
        src = next((p for p in (Path(dataset) / images).iterdir() if p.stem == r.stem), None)
        gt = cv2.imread(str(src))
        im = cv2.imread(str(r))
        gt = cv2.resize(gt, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_AREA)
        rows.append(np.hstack([gt, np.full((im.shape[0], 8, 3), 255, np.uint8), im]))
    out = np.vstack([np.vstack([r, np.full((8, r.shape[1], 3), 255, np.uint8)]) for r in rows])[:-8]
    scale = 1400 / out.shape[1]
    out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(png), out, [cv2.IMWRITE_JPEG_QUALITY, 90] if str(png).endswith(".jpg") else [])
    m = json.loads((Path(iteration_dir) / "metrics.json").read_text())
    print(f"wrote {png} ({len(rows)} views; model test PSNR {m.get('test_psnr', float('nan')):.2f})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("dirs", nargs="+")
    c.add_argument("--labels", default="")
    c.add_argument("--png", required=True)
    p = sub.add_parser("compare")
    p.add_argument("iteration_dir")
    p.add_argument("dataset")
    p.add_argument("--png", required=True)
    p.add_argument("--views", default="")
    p.add_argument("--images", default="images")
    a = ap.parse_args()
    if a.cmd == "curves":
        labels = a.labels.split(",") if a.labels else [Path(d).name for d in a.dirs]
        curves(a.dirs, a.png, labels)
    else:
        compare(a.iteration_dir, a.dataset, a.png, a.views, a.images)


if __name__ == "__main__":
    main()
