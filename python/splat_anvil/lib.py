"""ctypes bindings of the splat_capi library."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]


def _find_library():
    name = "splat_capi.dll" if sys.platform == "win32" else "libsplat_capi.so"
    candidates = []
    if os.environ.get("SPLAT_CAPI"):
        candidates.append(Path(os.environ["SPLAT_CAPI"]))
    candidates += [_ROOT / "build" / "Release" / name, _ROOT / "build" / name]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"{name} not found (build the project, or set SPLAT_CAPI); looked in: " + ", ".join(map(str, candidates)))


lib = ctypes.CDLL(str(_find_library()))

_p = ctypes.c_void_p
_i = ctypes.c_int
_f = ctypes.c_float
_fp = ctypes.POINTER(ctypes.c_float)


def _sig(name, res, *args):
    fn = getattr(lib, name)
    fn.restype = res
    fn.argtypes = list(args)


_sig("splat_last_error", ctypes.c_char_p)
_sig("splat_rasterizer_create", _p)
_sig("splat_rasterizer_destroy", None, _p)
_sig("splat_forward", _i, _p, _i, _p, _p, _p, _p, _p, _fp, _i, _fp, _p)
_sig("splat_backward", _i, _p, _i, _p, _p, _p, _p, _p, _fp, _i, _fp, _p, _p, _p, _p, _p, _p)
_sig("splat_visibility", _i, _p, _i, _p, _p)
_sig("splat_loss_create", _p)
_sig("splat_loss", _i, _p, _p, _p, _i, _i, _f, _p, _fp)
_sig("splat_psnr", _f, _p, _p, _i, _i)
_sig("splat_dataset_load", _p, ctypes.c_char_p, _i, _i, _i)
_sig("splat_dataset_destroy", None, _p)
_sig("splat_dataset_count", _i, _p, _i)
_sig("splat_dataset_extent", _f, _p)
_sig("splat_dataset_num_points", _i, _p)
_sig("splat_dataset_camera", None, _p, _i, _i, _fp)
_sig("splat_dataset_image", None, _p, _i, _i, _p)
_sig("splat_dataset_init", None, _p, _p, _p, _p, _p, _p)
_sig("splat_write_ply", _i, ctypes.c_char_p, _i, _p, _p, _p, _p, _p, _i)


def check(status):
    if status != 0:
        raise RuntimeError(lib.splat_last_error().decode())


def fptr(a: np.ndarray):
    """A float* to a contiguous host float32 array."""
    assert a.dtype == np.float32 and a.flags.c_contiguous
    return a.ctypes.data_as(_fp)


class Dataset:
    """A COLMAP dataset loaded by the native loader (the same as the `splat train` command)."""

    def __init__(self, path, downscale=1, max_width=1600, test_every=0):
        self.handle = lib.splat_dataset_load(str(path).encode(), downscale, max_width, test_every)
        if not self.handle:
            raise RuntimeError(lib.splat_last_error().decode())
        self.extent = lib.splat_dataset_extent(self.handle)

    def __del__(self):
        if getattr(self, "handle", None):
            lib.splat_dataset_destroy(self.handle)

    def count(self, split="train"):
        return lib.splat_dataset_count(self.handle, 0 if split == "train" else 1)

    def camera(self, i, split="train"):
        """18 floats: R (row-major, world to camera), t, fx, fy, cx, cy, width, height."""
        c = np.zeros(18, np.float32)
        lib.splat_dataset_camera(self.handle, 0 if split == "train" else 1, i, fptr(c))
        return c

    def image_u8(self, i, split="train"):
        """The view's image as bytes (H, W, 3) (host)."""
        c = self.camera(i, split)
        w, h = int(c[16]), int(c[17])
        buf = np.zeros((h, w, 3), np.uint8)
        lib.splat_dataset_image(self.handle, 0 if split == "train" else 1, i, buf.ctypes.data_as(_p))
        return buf

    def image(self, i, split="train"):
        """The view's image as float32 (3, H, W) in [0, 1] (host)."""
        return np.ascontiguousarray(self.image_u8(i, split).transpose(2, 0, 1)).astype(np.float32) / 255.0

    def initial_gaussians(self):
        """Host arrays (means, log_scales, quats, opacities, sh) initialized from the SfM points."""
        n = lib.splat_dataset_num_points(self.handle)
        arrays = [np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32), np.zeros((n, 4), np.float32), np.zeros((n, 1), np.float32),
                  np.zeros((n, 16, 3), np.float32)]
        lib.splat_dataset_init(self.handle, *[a.ctypes.data_as(_p) for a in arrays])
        return arrays


def write_ply(path, means, log_scales, quats, opacities, sh, degree):
    arrays = [np.ascontiguousarray(a, dtype=np.float32) for a in (means, log_scales, quats, opacities, sh)]
    check(lib.splat_write_ply(str(path).encode(), len(arrays[0]), *[a.ctypes.data_as(_p) for a in arrays], degree))
