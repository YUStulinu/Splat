#!/usr/bin/env python3
"""Downloads what the project uses but does not contain:

  datasets   the Tanks and Temples (truck, train) and Deep Blending (drjohnson, playroom) scenes with
             their COLMAP reconstructions, as prepared by the authors of 3D Gaussian splatting (650 MB)
  colmap     the COLMAP 4.2.1 release for Windows with CUDA (414 MB), for scripts/reconstruct.py

usage: python scripts/fetch_data.py [datasets] [colmap]
"""
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ITEMS = {
    "datasets": ("https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip", ROOT / "data"),
    "colmap": ("https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip", ROOT / "third_party" / "colmap"),
}


def fetch(url, dest):
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / url.split("/")[-1]
    if not archive.exists():
        print(f"downloading {url}")
        with urllib.request.urlopen(url) as r, open(str(archive) + ".part", "wb") as f:
            total = int(r.headers.get("content-length", 0))
            got = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if total:
                    print(f"\r  {got / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
        print()
        Path(str(archive) + ".part").rename(archive)
    print(f"extracting into {dest}")
    with zipfile.ZipFile(archive) as z:
        z.extractall(dest)


def main():
    names = sys.argv[1:] or list(ITEMS)
    for n in names:
        if n not in ITEMS:
            sys.exit(f"unknown item {n}; known: {', '.join(ITEMS)}")
        fetch(*ITEMS[n])


if __name__ == "__main__":
    main()
