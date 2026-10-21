"""The rasterizer and the photometric loss as Anvil autograd Functions."""

from __future__ import annotations

import ctypes

import cupy as cp
import numpy as np
from anvil.autograd import Function

from .lib import check, fptr, lib

_rasterizer = None
_loss = None


def _ptr(a):
    return ctypes.c_void_p(int(a.data.ptr))


def _rast():
    global _rasterizer
    if _rasterizer is None:
        _rasterizer = lib.splat_rasterizer_create()
    return _rasterizer


class Rasterize(Function):
    """image (3, H, W) = render(means (n,3), log_scales (n,3), quats (n,4), opacity logits (n,1),
    sh_dc (n,1,3), sh_rest (n,15,3)); the camera, SH degree and background are plain arguments."""

    @staticmethod
    def forward(ctx, means, log_scales, quats, opacities, sh_dc, sh_rest, camera=None, degree=3, background=(0.0, 0.0, 0.0)):
        n = means.shape[0]
        sh = cp.ascontiguousarray(cp.concatenate([sh_dc, sh_rest], axis=1))
        cam = np.ascontiguousarray(camera, np.float32)
        bg = np.asarray(background, np.float32)
        w, h = int(cam[16]), int(cam[17])
        image = cp.empty((3, h, w), cp.float32)
        args = [cp.ascontiguousarray(a) for a in (means, log_scales, quats, opacities)]
        check(lib.splat_forward(_rast(), n, *[_ptr(a) for a in args], _ptr(sh), fptr(cam), degree, fptr(bg), _ptr(image)))
        ctx.save(*args, sh)
        ctx.extra.update(cam=cam, bg=bg, degree=degree, n=n)
        return image

    @staticmethod
    def backward(ctx, grad):
        means, log_scales, quats, opacities, sh = ctx.saved
        e = ctx.extra
        g = [cp.empty_like(a) for a in (means, log_scales, quats, opacities, sh)]
        grad = cp.ascontiguousarray(grad, cp.float32)
        check(lib.splat_backward(_rast(), e["n"], _ptr(means), _ptr(log_scales), _ptr(quats), _ptr(opacities), _ptr(sh), fptr(e["cam"]), e["degree"],
                                 fptr(e["bg"]), _ptr(grad), *[_ptr(x) for x in g]))
        gsh = g[4]
        return g[0], g[1], g[2], g[3], gsh[:, :1], gsh[:, 1:]


def last_visibility(n):
    """(radii (n,) int32, mean2d gradients (n, 2) float32) of the last forward/backward pass."""
    radii = cp.empty(n, cp.int32)
    g2d = cp.empty((n, 2), cp.float32)
    check(lib.splat_visibility(_rast(), n, _ptr(radii), _ptr(g2d)))
    return radii, g2d


class PhotometricLoss(Function):
    """(1 - lambda) L1 + lambda (1 - SSIM) of a (3, H, W) image against a target (no gradient)."""

    @staticmethod
    def forward(ctx, image, target, lam=0.2):
        global _loss
        if _loss is None:
            _loss = lib.splat_loss_create()
        image = cp.ascontiguousarray(image, cp.float32)
        target = cp.ascontiguousarray(target, cp.float32)
        grad = cp.empty_like(image)
        out = np.zeros(3, np.float32)
        check(lib.splat_loss(_loss, _ptr(image), _ptr(target), image.shape[2], image.shape[1], lam, _ptr(grad), fptr(out)))
        ctx.save(grad)
        ctx.extra.update(l1=float(out[0]), ssim=float(out[1]))
        return cp.asarray(out[2], cp.float32)

    @staticmethod
    def backward(ctx, grad):
        (g,) = ctx.saved
        return g * grad, None


def rasterize(means, log_scales, quats, opacities, sh_dc, sh_rest, camera, degree=3, background=(0.0, 0.0, 0.0)):
    return Rasterize.apply(means, log_scales, quats, opacities, sh_dc, sh_rest, camera=camera, degree=degree, background=background)


def photometric_loss(image, target, lam=0.2):
    return PhotometricLoss.apply(image, target, lam=lam)


def psnr(image, target):
    image = cp.ascontiguousarray(image, cp.float32)
    target = cp.ascontiguousarray(target, cp.float32)
    return float(lib.splat_psnr(_ptr(image), _ptr(target), image.shape[2], image.shape[1]))


def l1_ssim(image, target):
    """(L1, SSIM) of an image against a target (no gradient)."""
    global _loss
    if _loss is None:
        _loss = lib.splat_loss_create()
    image = cp.ascontiguousarray(image, cp.float32)
    target = cp.ascontiguousarray(target, cp.float32)
    grad = cp.empty_like(image)
    out = np.zeros(3, np.float32)
    check(lib.splat_loss(_loss, _ptr(image), _ptr(target), image.shape[2], image.shape[1], 0.2, _ptr(grad), fptr(out)))
    return float(out[0]), float(out[1])
