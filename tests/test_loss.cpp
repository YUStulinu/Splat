// The L1 + D-SSIM loss on the GPU against a direct double-precision implementation, and its gradient
// against finite differences of that implementation.
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "test.h"
#if defined(SPLAT_WITH_CUDA)
#include "train/loss.h"
#endif

namespace {

// SSIM averaged over 3 planes, 11x11 Gaussian window (sigma 1.5), zero padding: the textbook formula
// evaluated window by window.
double ssim_ref(const std::vector<double>& x, const std::vector<double>& y, int w, int h) {
    double win[11], s = 0;
    for (int i = -5; i <= 5; i++) s += win[i + 5] = std::exp(-double(i * i) / (2 * 1.5 * 1.5));
    for (double& v : win) v /= s;
    const double C1 = 1e-4, C2 = 9e-4;
    double total = 0;
    for (int c = 0; c < 3; c++)
        for (int py = 0; py < h; py++)
            for (int px = 0; px < w; px++) {
                double mx = 0, my = 0, exx = 0, eyy = 0, exy = 0;
                for (int dy = -5; dy <= 5; dy++)
                    for (int dx = -5; dx <= 5; dx++) {
                        int xx = px + dx, yy = py + dy;
                        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                        double wt = win[dx + 5] * win[dy + 5];
                        double a = x[size_t((c * h + yy) * w + xx)], b = y[size_t((c * h + yy) * w + xx)];
                        mx += wt * a, my += wt * b, exx += wt * a * a, eyy += wt * b * b, exy += wt * a * b;
                    }
                double sxx = exx - mx * mx, syy = eyy - my * my, sxy = exy - mx * my;
                total += (2 * mx * my + C1) * (2 * sxy + C2) / ((mx * mx + my * my + C1) * (sxx + syy + C2));
            }
    return total / double(3 * w * h);
}

double loss_ref(const std::vector<double>& x, const std::vector<double>& y, int w, int h, double lambda) {
    double l1 = 0;
    for (size_t i = 0; i < x.size(); i++) l1 += std::fabs(x[i] - y[i]);
    l1 /= double(x.size());
    return (1 - lambda) * l1 + lambda * (1 - ssim_ref(x, y, w, h));
}

}  // namespace

#if defined(SPLAT_WITH_CUDA)

using namespace splat;

TEST(loss_matches_reference_and_finite_differences) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) throw test::Skip{"no CUDA device"};
    const int w = 29, h = 19;
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(0, 1);
    std::vector<double> x(size_t(3 * w * h)), y(x.size());
    for (size_t i = 0; i < x.size(); i++) {
        // Correlated images (like a render and its target), so SSIM is far from 0.
        y[i] = u(rng);
        x[i] = std::clamp(y[i] + 0.2 * (u(rng) - 0.5), 0.0, 1.0);
    }
    std::vector<float> xf(x.begin(), x.end()), yf(y.begin(), y.end());
    // Use the float-rounded values in the reference too.
    for (size_t i = 0; i < x.size(); i++) x[i] = xf[i], y[i] = yf[i];
    DeviceArray<float> dx, dy, dg(x.size());
    dx.upload(xf);
    dy.upload(yf);
    PhotometricLoss loss;
    LossResult r = loss.compute(dx.ptr, dy.ptr, w, h, dg.ptr, true);
    double ref_ssim = ssim_ref(x, y, w, h);
    double ref_total = loss_ref(x, y, w, h, 0.2);
    if (test::verbose()) std::printf("    SSIM %.7f (reference %.7f), loss %.7f (reference %.7f)\n", r.ssim, ref_ssim, r.total, ref_total);
    CHECK_NEAR(r.ssim, ref_ssim, 1e-5);
    CHECK_NEAR(r.total, ref_total, 1e-5);
    CHECK_NEAR(loss.ssim(dx.ptr, dy.ptr, w, h), ref_ssim, 1e-5);
    // Gradient: finite differences of the reference (away from the kinks of |x - y|).
    std::vector<float> g = dg.download();
    int checked = 0, bad = 0;
    double worst = 0;
    for (size_t i = 0; i < x.size(); i += 7) {
        if (std::fabs(x[i] - y[i]) < 1e-3) continue;
        double saved = x[i], eps = 1e-5;
        x[i] = saved + eps;
        double lp = loss_ref(x, y, w, h, 0.2);
        x[i] = saved - eps;
        double lm = loss_ref(x, y, w, h, 0.2);
        x[i] = saved;
        double num = (lp - lm) / (2 * eps);
        double err = std::fabs(num - g[i]) / std::max(std::fabs(num), 1e-6);
        worst = std::max(worst, err);
        if (err > 1e-2) bad++;
        checked++;
    }
    if (test::verbose()) std::printf("    %d gradient entries, %d off by more than 1%%, worst %.2e\n", checked, bad, worst);
    CHECK(checked > 100);
    CHECK(bad == 0);
    // PSNR of an image against itself plus a known error.
    std::vector<float> z(yf);
    for (float& v : z) v = std::clamp(v + 0.1f, 0.0f, 1.0f);
    DeviceArray<float> dz;
    dz.upload(z);
    double mse = 0;
    for (size_t i = 0; i < z.size(); i++) mse += double(z[i] - yf[i]) * double(z[i] - yf[i]);
    mse /= double(z.size());
    CHECK_NEAR(PhotometricLoss::psnr(dz.ptr, dy.ptr, w, h), 10 * std::log10(1 / mse), 1e-3);
}

#endif
