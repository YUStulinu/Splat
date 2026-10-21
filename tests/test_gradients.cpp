// The analytic gradients of the rasterizer, checked against central finite differences of the forward
// pass, everything in double precision.
#include <algorithm>
#include <functional>
#include <random>

#include "scene_gen.h"
#include "test.h"

using namespace splat;
using namespace splat::test;

namespace {

struct Check {
    int total = 0, bad = 0, nonzero = 0;
    double worst = 0;
};

// Compares the analytic gradient of L = sum(weights * image) with finite differences for every scalar
// parameter of every Gaussian. A few mismatches are legitimate: the forward pass has discontinuities
// (the alpha threshold, the tile rectangles, early termination) where a finite difference straddles a
// jump. They must be rare.
Check check_scene(const CameraT<double>& cam, GaussiansT<double> g, int degree, Vec3<double> bg, uint32_t seed) {
    ReferenceRasterizer<double> r;
    r.degree = degree;
    r.background = bg;
    std::vector<double> img = r.forward(cam, g);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-1, 1);
    std::vector<double> w(img.size());
    for (double& x : w) x = u(rng);
    auto loss = [&](const GaussiansT<double>& gg) {
        ReferenceRasterizer<double> rr;
        rr.degree = degree;
        rr.background = bg;
        std::vector<double> im = rr.forward(cam, gg);
        double s = 0;
        for (size_t i = 0; i < im.size(); i++) s += w[i] * im[i];
        return s;
    };
    auto grads = r.backward(cam, g, w);
    Check c;
    auto test_array = [&](std::vector<double>& param, const std::vector<double>& analytic, const char* name, int stride, int count) {
        for (int i = 0; i < g.count; i++)
            for (int k = 0; k < count; k++) {
                size_t idx = size_t(i) * stride + k;
                double saved = param[idx];
                double eps = 1e-6 * std::max(1.0, std::fabs(saved));
                param[idx] = saved + eps;
                double lp = loss(g);
                param[idx] = saved - eps;
                double lm = loss(g);
                param[idx] = saved;
                double numeric = (lp - lm) / (2 * eps);
                double a = analytic[idx];
                double err = std::fabs(a - numeric) / std::max(1e-3, std::max(std::fabs(a), std::fabs(numeric)));
                c.total++;
                if (std::fabs(numeric) > 1e-4) c.nonzero++;
                c.worst = std::max(c.worst, err);
                if (err > 1e-4) {
                    c.bad++;
                    if (test::verbose()) std::printf("      %s[%d][%d]: analytic %.8g numeric %.8g\n", name, i, k, a, numeric);
                }
            }
    };
    test_array(g.means, grads.g.means, "mean", 3, 3);
    test_array(g.log_scales, grads.g.log_scales, "log_scale", 3, 3);
    test_array(g.quats, grads.g.quats, "quat", 4, 4);
    test_array(g.opacities, grads.g.opacities, "opacity", 1, 1);
    test_array(g.sh, grads.g.sh, "sh", 48, 3 * sh_count(degree));
    return c;
}

}  // namespace

TEST(gradients_match_finite_differences) {
    // Several cameras (an off-center principal point, oblique views) and SH degrees.
    struct Case {
        Vec3<double> eye, target;
        int degree;
        uint32_t seed;
    };
    Case cases[] = {
        {{0, 0, -4}, {0, 0, 0}, 0, 1},
        {{0.5, -0.3, -4}, {0, 0.1, 0}, 1, 2},
        {{2.5, -1.5, -3}, {0, 0, 0}, 2, 3},
        {{-3, 1, -2.5}, {0.2, 0, 0.3}, 3, 4},
    };
    int total = 0, bad = 0;
    for (const Case& cs : cases) {
        CameraT<double> cam = make_camera<double>(52, 40, 60.0, cs.eye, cs.target);
        GaussiansT<double> g = random_gaussians<double>(14, cs.seed);
        Check c = check_scene(cam, g, cs.degree, {0.1, 0.2, 0.3}, cs.seed + 100);
        if (test::verbose()) std::printf("    degree %d: %d values (%d nonzero), %d mismatches, worst relative error %.2e\n", cs.degree, c.total, c.nonzero, c.bad,
                        c.worst);
        total += c.total;
        bad += c.bad;
        CHECK_MSG(c.nonzero > c.total / 2, "only " << c.nonzero << " of " << c.total << " gradients are nonzero: the scene tests little");
    }
    CHECK_MSG(bad <= total / 200, bad << " of " << total << " gradient values disagree with finite differences");
}

TEST(gradients_with_clamped_projection) {
    // Large Gaussians far to the side of the view: the affine approximation is evaluated at the clamped
    // point, and part of the Jacobian's gradient must vanish.
    CameraT<double> cam = make_camera<double>(48, 48, 40.0, {0, 0, -3}, {0, 0, 0});
    GaussiansT<double> g = random_gaussians<double>(6, 9);
    for (int i = 0; i < g.count; i++) {
        g.means[3 * i] = (i % 2 ? 1 : -1) * (2.5 + 0.3 * i);  // x / z beyond 1.3 x the half field of view
        g.means[3 * i + 2] = 0.2 * i;
        for (int k = 0; k < 3; k++) g.log_scales[3 * i + k] = std::log(0.8 + 0.1 * k);
        g.opacities[size_t(i)] = 0.5;
    }
    Check c = check_scene(cam, g, 1, {0, 0, 0}, 5);
    if (test::verbose()) std::printf("    %d values, %d mismatches, worst %.2e\n", c.total, c.bad, c.worst);
    CHECK_MSG(c.bad <= c.total / 100, c.bad << " of " << c.total);
}

TEST(forward_basic_properties) {
    // An opaque, wide Gaussian covering the image center hides the background there; with no Gaussians
    // the image is the background.
    CameraT<double> cam = make_camera<double>(32, 32, 30.0, {0, 0, -3}, {0, 0, 0});
    ReferenceRasterizer<double> r;
    r.degree = 0;
    r.background = {0.25, 0.5, 0.75};
    GaussiansT<double> none;
    none.resize(0);
    std::vector<double> img = r.forward(cam, none);
    CHECK_NEAR(img[0], 0.25, 1e-12);
    CHECK_NEAR(img[32 * 32 * 2 + 100], 0.75, 1e-12);
    GaussiansT<double> one;
    one.resize(1);
    one.quats[0] = 1;
    for (int k = 0; k < 3; k++) one.log_scales[size_t(k)] = std::log(0.5);
    one.opacities[0] = 20;  // opacity ~ 1, alpha clamped to 0.99
    one.sh[0] = (0.9 - 0.5) / kSH0;  // red 0.9
    one.sh[1] = (0.1 - 0.5) / kSH0;
    one.sh[2] = (0.5 - 0.5) / kSH0;
    img = r.forward(cam, one);
    size_t center = 16 * 32 + 16;
    CHECK_NEAR(img[center], 0.99 * 0.9 + 0.01 * 0.25, 1e-3);
    CHECK_NEAR(img[32 * 32 + center], 0.99 * 0.1 + 0.01 * 0.5, 1e-3);
    CHECK_NEAR(r.final_T[center], 0.01, 1e-3);
}
