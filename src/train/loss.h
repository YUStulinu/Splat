// The photometric loss of 3D Gaussian splatting on the GPU:
//     L = (1 - lambda) * L1(x, y) + lambda * (1 - SSIM(x, y)),   lambda = 0.2,
// with SSIM over 11x11 Gaussian windows (sigma 1.5, zero padding) averaged over pixels and channels,
// and its gradient with respect to the rendered image x.
//
// The SSIM gradient: with the local moments mu_x = G*x, E_xx = G*(x^2), E_xy = G*(x y) (G the window,
// symmetric), the SSIM map S depends on x through those three, so
//     dS_mean/dx = (G * dS/dmu_x) + 2 x (G * dS/dE_xx) + y (G * dS/dE_xy)   (divided by the count),
// which costs two more separable blurs.
#pragma once

#include "core/device.h"

namespace splat {

struct LossResult {
    float l1 = 0, ssim = 0, total = 0;
};

class PhotometricLoss {
public:
    float lambda = 0.2f;

    // x: rendered, y: target (both device, 3 planes of width x height). Writes dL/dx into `grad`
    // (device, same layout). The scalar results are copied to the host only if `fetch` is set.
    LossResult compute(const float* x, const float* y, int width, int height, float* grad, bool fetch);

    // SSIM and PSNR for evaluation (no gradient).
    float ssim(const float* x, const float* y, int width, int height);
    static float psnr(const float* x, const float* y, int width, int height);

private:
    void moments(const float* x, const float* y, int w, int h);
    DeviceArray<float> tmp_, mom_, part_, part_blur_;
    DeviceArray<float> sums_;
};

}  // namespace splat
