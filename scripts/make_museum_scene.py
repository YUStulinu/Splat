#!/usr/bin/env python3
"""Builds a small museum room around a glTF exhibit, for synthetic capture tests: a tiled floor, three
walls with framed pictures, and a plinth carrying the exhibit (FlightHelmet by default). The room's
textured surfaces at different depths give structure-from-motion the parallax it needs; an exhibit
floating in an environment map has none (the map is at infinity).

usage: python scripts/make_museum_scene.py --exhibit ../Photon/scenes/models/FlightHelmet/FlightHelmet.gltf --out data/museum
"""
import argparse
import json
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np


def texture_floor(size=1024, seed=1):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32)
    tiles = 8
    t = size // tiles
    for i in range(tiles):
        for j in range(tiles):
            base = np.array([0.82, 0.80, 0.76]) if (i + j) % 2 == 0 else np.array([0.35, 0.33, 0.32])
            base = base * (0.9 + 0.2 * rng.random())
            noise = cv2.GaussianBlur(rng.random((t, t)).astype(np.float32), (0, 0), 3)
            veins = cv2.GaussianBlur((rng.random((t, t)) > 0.995).astype(np.float32), (0, 0), 6) * 6
            tile = base[None, None, :] * (0.85 + 0.3 * noise[..., None]) - 0.25 * veins[..., None]
            img[i * t:(i + 1) * t, j * t:(j + 1) * t] = tile
            img[i * t:i * t + 3, j * t:(j + 1) * t] = 0.15
            img[i * t:(i + 1) * t, j * t:j * t + 3] = 0.15
    return np.clip(img, 0, 1)


def texture_wall(size=1024, seed=2, color=(0.55, 0.62, 0.70)):
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 1.5)
    img = np.array(color, np.float32)[None, None, :] * (0.9 + 0.2 * noise[..., None])
    # Framed "paintings": random strokes and blobs, distinct per frame (features to match).
    for k in range(3):
        x0 = int(size * (0.08 + 0.32 * k))
        y0 = int(size * 0.22)
        w, h = int(size * 0.24), int(size * 0.34)
        canvas = np.full((h, w, 3), rng.random(3) * 0.5 + 0.3, np.float32)
        for _ in range(60):
            c = tuple(float(v) for v in rng.random(3))
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            if rng.random() < 0.5:
                cv2.circle(canvas, p1, int(rng.integers(4, w // 6)), c, -1)
            else:
                p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                cv2.line(canvas, p1, p2, c, int(rng.integers(2, 12)))
        img[y0 - 12:y0 + h + 12, x0 - 12:x0 + w + 12] = (0.45, 0.32, 0.12)  # frame
        img[y0:y0 + h, x0:x0 + w] = canvas
    return np.clip(img, 0, 1)


def texture_wood(size=512, seed=3):
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 40, size)[:, None] + 3 * cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 20)
    rings = 0.5 + 0.5 * np.sin(y + 0 * np.arange(size)[None, :])
    base = np.array([0.42, 0.25, 0.12], np.float32)
    return np.clip(base[None, None, :] * (0.7 + 0.5 * rings[..., None]), 0, 1)


def save_png(path, img):
    cv2.imwrite(str(path), (np.clip(img, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))


def box(center, half):
    """A box as 6 quads (positions, normals, uvs, indices), outward normals."""
    cx, cy, cz = center
    hx, hy, hz = half
    faces = [
        ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
        ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
        ((1, 0, 0), [(1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1)]),
        ((-1, 0, 0), [(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)]),
        ((0, 1, 0), [(-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)]),
        ((0, -1, 0), [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]),
    ]
    pos, nrm, uv, idx = [], [], [], []
    for n, corners in faces:
        base = len(pos)
        for (x, y, z), t in zip(corners, [(0, 1), (1, 1), (1, 0), (0, 0)]):
            pos.append((cx + x * hx, cy + y * hy, cz + z * hz))
            nrm.append(n)
            uv.append(t)
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return pos, nrm, uv, idx


def quad(p0, u, v, n, uv_scale=(1, 1)):
    pts = [p0, tuple(a + b for a, b in zip(p0, u)), tuple(a + b + c for a, b, c in zip(p0, u, v)), tuple(a + c for a, c in zip(p0, v))]
    uvs = [(0, uv_scale[1]), (uv_scale[0], uv_scale[1]), (uv_scale[0], 0), (0, 0)]
    return pts, [n] * 4, uvs, [0, 1, 2, 0, 2, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exhibit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plinth-height", type=float, default=0.9)
    args = ap.parse_args()
    src = Path(args.exhibit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = json.loads(src.read_text())
    # Copy the exhibit's external resources next to the new file.
    for b in doc.get("buffers", []):
        if "uri" in b and not b["uri"].startswith("data:"):
            shutil.copy2(src.parent / b["uri"], out / Path(b["uri"]).name)
            b["uri"] = Path(b["uri"]).name
    for im in doc.get("images", []):
        if "uri" in im and not im["uri"].startswith("data:"):
            shutil.copy2(src.parent / im["uri"], out / Path(im["uri"]).name)
            im["uri"] = Path(im["uri"]).name

    # Room textures.
    save_png(out / "room_floor.png", texture_floor())
    save_png(out / "room_wall_a.png", texture_wall(seed=2, color=(0.55, 0.62, 0.70)))
    save_png(out / "room_wall_b.png", texture_wall(seed=5, color=(0.72, 0.62, 0.52)))
    save_png(out / "room_wall_c.png", texture_wall(seed=9, color=(0.60, 0.70, 0.58)))
    save_png(out / "room_wood.png", texture_wood())

    # Room geometry (meters; the exhibit stands on the plinth at the origin).
    R, H, hp = 2.6, 3.0, args.plinth_height
    parts = [
        ("room_floor.png", quad((-R, 0, R), (2 * R, 0, 0), (0, 0, -2 * R), (0, 1, 0), (3, 3))),
        ("room_wall_a.png", quad((-R, 0, -R), (2 * R, 0, 0), (0, H, 0), (0, 0, 1))),
        ("room_wall_b.png", quad((-R, 0, R), (0, 0, -2 * R), (0, H, 0), (1, 0, 0))),
        ("room_wall_c.png", quad((R, 0, -R), (0, 0, 2 * R), (0, H, 0), (-1, 0, 0))),
        ("room_wood.png", box((0, hp / 2, 0), (0.28, hp / 2, 0.28))),
        ("room_wall_a.png", box((1.6, 0.25, -1.4), (0.25, 0.25, 0.4))),   # a bench
        ("room_wall_b.png", box((-1.7, 0.6, 1.2), (0.2, 0.6, 0.2))),      # a second plinth
    ]
    blob = bytearray()
    first = {k: len(doc.setdefault(k, [])) for k in ["bufferViews", "accessors", "meshes", "materials", "textures", "images", "nodes"]}
    tex_index = {}
    for name, _ in parts:
        if name not in tex_index:
            doc["images"].append({"uri": name})
            doc["textures"].append({"source": len(doc["images"]) - 1})
            doc["materials"].append({"pbrMetallicRoughness": {"baseColorTexture": {"index": len(doc["textures"]) - 1}, "metallicFactor": 0.0,
                                                               "roughnessFactor": 0.75}})
            tex_index[name] = len(doc["materials"]) - 1
    buffer_index = len(doc.setdefault("buffers", []))
    primitives = []
    for name, (pos, nrm, uv, idx) in parts:
        acc = {}
        for key, data, fmt, kind in [("POSITION", pos, "3f", "VEC3"), ("NORMAL", nrm, "3f", "VEC3"), ("TEXCOORD_0", uv, "2f", "VEC2")]:
            off = len(blob)
            for d in data:
                blob += struct.pack("<" + fmt, *d)
            doc["bufferViews"].append({"buffer": buffer_index, "byteOffset": off, "byteLength": len(blob) - off})
            a = {"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": len(data), "type": kind}
            if key == "POSITION":
                a["min"] = [min(p[i] for p in data) for i in range(3)]
                a["max"] = [max(p[i] for p in data) for i in range(3)]
            doc["accessors"].append(a)
            acc[key] = len(doc["accessors"]) - 1
        off = len(blob)
        for i in idx:
            blob += struct.pack("<I", i)
        doc["bufferViews"].append({"buffer": buffer_index, "byteOffset": off, "byteLength": len(blob) - off})
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"})
        primitives.append({"attributes": acc, "indices": len(doc["accessors"]) - 1, "material": tex_index[name]})
    (out / "room.bin").write_bytes(bytes(blob))
    doc["buffers"].append({"uri": "room.bin", "byteLength": len(blob)})
    doc["meshes"].append({"name": "room", "primitives": primitives})
    doc["nodes"].append({"name": "room", "mesh": len(doc["meshes"]) - 1})
    room_node = len(doc["nodes"]) - 1
    # The exhibit's root nodes go on top of the plinth.
    scene = doc["scenes"][doc.get("scene", 0)]
    doc["nodes"].append({"name": "exhibit", "translation": [0, hp, 0], "children": list(scene["nodes"])})
    scene["nodes"] = [room_node, len(doc["nodes"]) - 1]
    (out / "museum.gltf").write_text(json.dumps(doc))
    print(f"wrote {out / 'museum.gltf'}")


if __name__ == "__main__":
    main()
