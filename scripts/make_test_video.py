#!/usr/bin/env python3
"""Renders a synthetic "phone video" of an object with Photon (the path tracer from
https://github.com/YUStulinu/Photon): a hand-held walk around the object, with the camera height,
distance and aim drifting like a person filming it. The result exercises the whole capture pipeline
(frames -> COLMAP -> training) on footage whose ground truth is known.

usage: python scripts/make_test_video.py --photon ../Photon/build/Release/photon.exe \
           --model ../Photon/scenes/models/FlightHelmet/FlightHelmet.gltf \
           --env ../Photon/scenes/hdri/studio_small_09_2k.hdr --out data/helmet_video.mp4
"""
import argparse
import math
import os
import subprocess
import sys
import tempfile

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photon", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--env", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=180)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--center", default="-0.02,0.36,0.015")
    ap.add_argument("--radius", type=float, default=1.35)
    ap.add_argument("--fov", type=float, default=38)
    ap.add_argument("--extra", default="", help="more Photon render options, e.g. \"--exposure 1.5 --clamp 10\"")
    args = ap.parse_args()
    cx, cy, cz = map(float, args.center.split(","))

    tmp = tempfile.mkdtemp(prefix="splat_video_")
    frames = []
    for i in range(args.frames):
        t = i / args.frames
        # One full turn (a little more, so the start is seen again), with a slow wobble in height and
        # distance and a hand-held jitter of the aim point.
        a = 2 * math.pi * 1.05 * t
        elev = math.radians(18 + 14 * math.sin(2 * math.pi * 2 * t))
        r = args.radius * (1 + 0.08 * math.sin(2 * math.pi * 3 * t + 1))
        eye = (cx + r * math.cos(elev) * math.sin(a), cy + r * math.sin(elev), cz + r * math.cos(elev) * math.cos(a))
        jit = 0.02
        look = (cx + jit * math.sin(17 * t), cy + jit * math.cos(13 * t) - 0.02, cz + jit * math.sin(11 * t + 2))
        path = os.path.join(tmp, f"f{i:04d}.png")
        cmd = [args.photon, "render", args.model, "--width", str(args.width), "--height", str(args.height), "--spp", str(args.spp),
               "--look-from", ",".join(f"{v:.5f}" for v in eye), "--look-at", ",".join(f"{v:.5f}" for v in look), "--fov", str(args.fov),
               "--out", path]
        if args.env:
            cmd += ["--env", args.env]
        cmd += args.extra.split()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        frames.append(path)
        print(f"\r  frame {i + 1} / {args.frames}", end="", flush=True)
    print()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    w = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height))
    for p in frames:
        w.write(cv2.imread(p))
    w.release()
    print(f"wrote {args.out} ({args.frames} frames, {args.width}x{args.height})")


if __name__ == "__main__":
    sys.exit(main())
