#!/usr/bin/env python3
"""From a phone video (or a folder of photos) of an object to a Gaussian splat in the web viewer:

  1. frames     the sharpest frame of each window of the video (variance of the Laplacian), so that
                motion-blurred frames are skipped, resized to at most 1600 px;
  2. COLMAP     SIFT features (GPU), exhaustive or sequential matching, incremental mapping, then
                undistortion to pinhole images (the rasterizer needs a pinhole camera);
  3. training   `splat train` on the undistorted images;
  4. viewer     the model exported to .splatw and listed in web/models/index.json.

usage: python scripts/reconstruct.py <video.mp4 | image folder> --name helmet [--frames 150] [--iters 30000]
then serve the project root (python -m http.server) and open http://localhost:8000/web/
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_colmap(explicit):
    for c in [explicit, os.environ.get("COLMAP"), ROOT / "third_party" / "colmap" / "bin" / "colmap.exe", shutil.which("colmap")]:
        if c and Path(c).exists():
            return str(c)
    sys.exit("COLMAP not found: pass --colmap, set COLMAP, or run scripts/fetch_colmap.py")


def find_splat(explicit):
    for c in [explicit, ROOT / "build" / "Release" / "splat.exe", ROOT / "build" / "splat"]:
        if c and Path(c).exists():
            return str(c)
    sys.exit("the splat executable was not found: build the project first")


def run(cmd, log):
    t0 = time.time()
    with open(log, "a") as f:
        f.write("$ " + " ".join(map(str, cmd)) + "\n")
        f.flush()
        r = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"command failed (see {log}): {' '.join(map(str, cmd))}")
    return time.time() - t0


def extract_frames(video, out_dir, count, max_size):
    import cv2

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        sys.exit(f"cannot read video {video}")
    count = min(count, total)
    window = total / count
    best = {}  # window -> (sharpness, frame)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        w = min(int(i / window), count - 1)
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
        if w not in best or sharp > best[w][0]:
            best[w] = (sharp, frame, i)
        i += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    for w, (_, frame, index) in sorted(best.items()):
        h, wd = frame.shape[:2]
        s = min(1.0, max_size / max(h, wd))
        if s < 1:
            frame = cv2.resize(frame, (round(wd * s), round(h * s)), interpolation=cv2.INTER_AREA)
        # Named by the frame's index in the video.
        cv2.imwrite(str(out_dir / f"frame_{index:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return len(best), total


def exhibit_sphere(cameras, k):
    """The point closest to all optical axes (least squares) and k x the median camera distance to it."""
    import numpy as np

    A, b = np.zeros((3, 3)), np.zeros(3)
    for c in cameras:
        d = np.array(c["rotation"][6:9])
        d /= np.linalg.norm(d)
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ np.array(c["position"])
    center = np.linalg.solve(A, b)
    dist = np.median([np.linalg.norm(np.array(c["position"]) - center) for c in cameras])
    return center, k * dist


def largest_model(sparse):
    models = [d for d in sparse.iterdir() if d.is_dir() and (d / "images.bin").exists()]
    if not models:
        sys.exit("COLMAP did not register the images (too little texture or overlap?)")
    return max(models, key=lambda d: (d / "images.bin").stat().st_size)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="a video file or a folder of images")
    ap.add_argument("--name", required=True)
    ap.add_argument("--work", default=None, help="working folder (default data/<name>)")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--max-size", type=int, default=1600)
    ap.add_argument("--camera-model", default="OPENCV", help="COLMAP camera model for the raw frames (phones: OPENCV or SIMPLE_RADIAL)")
    ap.add_argument("--matcher", default="auto", choices=["auto", "exhaustive", "sequential"])
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--eval", action="store_true", help="hold out every 8th frame and report PSNR / SSIM")
    ap.add_argument("--max-gaussians", type=int, default=0)
    ap.add_argument("--colmap", default=None)
    ap.add_argument("--splat", default=None)
    ap.add_argument("--skip-colmap", action="store_true", help="reuse the COLMAP results in the working folder")
    ap.add_argument("--colmap-only", action="store_true", help="stop after COLMAP")
    ap.add_argument("--exhibit", type=float, default=0.35, metavar="K",
                    help="also export the filmed object alone: a sphere around the point the cameras look at, of radius K times "
                         "their median distance to it (0: off)")
    args = ap.parse_args()
    colmap = find_colmap(args.colmap)
    splat = find_splat(args.splat)
    work = Path(args.work or ROOT / "data" / args.name)
    work.mkdir(parents=True, exist_ok=True)
    log = work / "pipeline.log"
    timings = {}
    src = Path(args.input)
    images = work / "input"
    if not args.skip_colmap:
        if images.exists():
            shutil.rmtree(images)
        if src.is_dir():
            images.mkdir(exist_ok=True)
            for f in sorted(src.iterdir()):
                if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    shutil.copy2(f, images / f.name)
            n = len(list(images.iterdir()))
            print(f"{n} images from {src}")
        else:
            t0 = time.time()
            n, total = extract_frames(src, images, args.frames, args.max_size)
            timings["frames"] = time.time() - t0
            print(f"{n} frames selected from {total} ({timings['frames']:.0f} s)")

        db = work / "database.db"
        if db.exists():
            db.unlink()
        print("COLMAP: features")
        timings["features"] = run([colmap, "feature_extractor", "--database_path", db, "--image_path", images, "--ImageReader.single_camera", "1",
                                   "--ImageReader.camera_model", args.camera_model, "--FeatureExtraction.use_gpu", "1"], log)
        matcher = args.matcher if args.matcher != "auto" else ("exhaustive" if n <= 250 else "sequential")
        print(f"COLMAP: {matcher} matching")
        timings["matching"] = run([colmap, f"{matcher}_matcher", "--database_path", db, "--FeatureMatching.use_gpu", "1"], log)
        sparse = work / "sparse"
        if sparse.exists():
            shutil.rmtree(sparse)
        sparse.mkdir()
        print("COLMAP: mapping")
        timings["mapping"] = run([colmap, "mapper", "--database_path", db, "--image_path", images, "--output_path", sparse], log)
        model = largest_model(sparse)
        und = work / "undistorted"
        if und.exists():
            shutil.rmtree(und)
        print("COLMAP: undistortion")
        timings["undistortion"] = run([colmap, "image_undistorter", "--image_path", images, "--input_path", model, "--output_path", und,
                                       "--output_type", "COLMAP"], log)
    und = work / "undistorted"
    (work / "pipeline_timings.json").write_text(json.dumps(timings, indent=1))
    if args.colmap_only:
        print("COLMAP done: " + ", ".join(f"{k} {v:.0f} s" for k, v in timings.items()))
        return

    out = ROOT / "output" / args.name
    print(f"training ({args.iters} iterations)")
    cmd = [splat, "train", und, "--out", out, "--iters", args.iters]
    if args.eval:
        cmd.append("--eval")
    if args.max_gaussians:
        cmd += ["--max-gaussians", args.max_gaussians]
    t0 = time.time()
    r = subprocess.run(list(map(str, cmd)))
    if r.returncode != 0:
        sys.exit("training failed")
    timings["training"] = time.time() - t0
    ply = out / f"iteration_{args.iters}" / "point_cloud.ply"

    # Publish to the viewer.
    models_dir = ROOT / "web" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    web_file = models_dir / f"{args.name}.splatw"
    subprocess.run([splat, "export", str(ply), str(web_file)], check=True)
    shutil.copy2(out / "cameras.json", models_dir / f"{args.name}.cameras.json")
    index = models_dir / "index.json"
    entries = json.loads(index.read_text()) if index.exists() else []
    entries = [e for e in entries if e["name"] not in (args.name, args.name + " (exhibit)")]
    entries.insert(0, {"name": args.name, "file": f"models/{args.name}.splatw", "cameras": f"models/{args.name}.cameras.json"})
    if args.exhibit > 0:
        center, radius = exhibit_sphere(json.loads((out / "cameras.json").read_text()), args.exhibit)
        crop = ",".join(f"{v:.5f}" for v in (*center, radius))
        subprocess.run([splat, "export", str(ply), str(models_dir / f"{args.name}_exhibit.splatw"), "--crop", crop], check=True)
        entries.insert(1, {"name": args.name + " (exhibit)", "file": f"models/{args.name}_exhibit.splatw", "cameras": f"models/{args.name}.cameras.json"})
    index.write_text(json.dumps(entries, indent=1))
    (out / "pipeline_timings.json").write_text(json.dumps(timings, indent=1))
    print("timings: " + ", ".join(f"{k} {v:.0f} s" for k, v in timings.items()))
    print(f"done: {web_file} - serve the project root and open /web/")


if __name__ == "__main__":
    main()
