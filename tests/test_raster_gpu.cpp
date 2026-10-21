// The CUDA rasterizer against the double-precision CPU reference: the same images and the same
// gradients, up to float rounding (and --use_fast_math).
#include <algorithm>
#include <cmath>
#include <random>

#include "scene_gen.h"
#include "test.h"
#if defined(SPLAT_WITH_CUDA)
#include "raster/rasterizer.h"
#endif

using namespace splat;
using namespace splat::test;

#if defined(SPLAT_WITH_CUDA)

namespace {

bool have_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

template <class T>
GaussiansT<float> to_float(const GaussiansT<T>& g) {
    GaussiansT<float> f;
    f.resize(g.count);
    auto cp = [](const std::vector<T>& a, std::vector<float>& b) {
        for (size_t i = 0; i < a.size(); i++) b[i] = float(a[i]);
    };
    cp(g.means, f.means);
    cp(g.log_scales, f.log_scales);
    cp(g.quats, f.quats);
    cp(g.opacities, f.opacities);
    cp(g.sh, f.sh);
    return f;
}

struct DeviceGaussians {
    DeviceArray<float> means, log_scales, quats, opacities, sh;
    DeviceArray<float> gmeans, glog_scales, gquats, gopacities, gsh;
    int count = 0;
    explicit DeviceGaussians(const GaussiansT<float>& g) {
        count = g.count;
        means.upload(g.means);
        log_scales.upload(g.log_scales);
        quats.upload(g.quats);
        opacities.upload(g.opacities);
        sh.upload(g.sh);
        gmeans.resize(g.means.size());
        glog_scales.resize(g.log_scales.size());
        gquats.resize(g.quats.size());
        gopacities.resize(g.opacities.size());
        gsh.resize(g.sh.size());
    }
    GaussianParams params() const { return {count, means.ptr, log_scales.ptr, quats.ptr, opacities.ptr, sh.ptr}; }
    GaussianGrads grads() { return {gmeans.ptr, glog_scales.ptr, gquats.ptr, gopacities.ptr, gsh.ptr}; }
};

// Relative L2 error of a against the reference b.
double rel_error(const std::vector<float>& a, const std::vector<double>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); i++) {
        num += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        den += b[i] * b[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

}  // namespace

TEST(gpu_rasterizer_matches_reference) {
    if (!have_gpu()) throw Skip{"no CUDA device"};
    struct Case {
        int n, w, h, degree;
        double spread;
        Vec3<double> eye;
    };
    Case cases[] = {{300, 120, 90, 3, 1.0, {0.3, -0.4, -4}}, {3000, 257, 181, 2, 1.5, {2, -1, -3.5}}, {40, 33, 17, 0, 0.6, {0, 0, -3}}};
    for (const Case& cs : cases) {
        CameraT<double> camd = make_camera<double>(cs.w, cs.h, 0.9 * cs.w, cs.eye, {0, 0, 0});
        GaussiansT<double> gd = random_gaussians<double>(cs.n, uint32_t(cs.n), cs.spread);
        // Snap the double scene to float values, so that both start from identical parameters.
        GaussiansT<float> gf = to_float(gd);
        for (size_t i = 0; i < gd.means.size(); i++) gd.means[i] = gf.means[i];
        for (size_t i = 0; i < gd.log_scales.size(); i++) gd.log_scales[i] = gf.log_scales[i];
        for (size_t i = 0; i < gd.quats.size(); i++) gd.quats[i] = gf.quats[i];
        for (size_t i = 0; i < gd.opacities.size(); i++) gd.opacities[i] = gf.opacities[i];
        for (size_t i = 0; i < gd.sh.size(); i++) gd.sh[i] = gf.sh[i];
        Camera cam = cast_camera<float>(camd);

        ReferenceRasterizer<double> ref;
        ref.degree = cs.degree;
        ref.background = {0.2, 0.1, 0.4};
        std::vector<double> img_ref = ref.forward(camd, gd);

        DeviceGaussians dg(gf);
        Rasterizer rast;
        RasterSettings rs;
        rs.sh_degree = cs.degree;
        rs.background = vec3(0.2f, 0.1f, 0.4f);
        DeviceArray<float> img(img_ref.size());
        rast.forward(dg.params(), cam, rs, img.ptr);
        std::vector<float> img_gpu = img.download();
        double max_diff = 0, mean_diff = 0;
        int far = 0;
        for (size_t i = 0; i < img_gpu.size(); i++) {
            double d = std::fabs(img_gpu[i] - img_ref[i]);
            max_diff = std::max(max_diff, d);
            mean_diff += d;
            if (d > 2e-3) far++;
        }
        mean_diff /= double(img_gpu.size());
        // Loss: random weights per pixel.
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> u(-1, 1);
        std::vector<double> w(img_ref.size());
        for (double& x : w) x = u(rng);
        std::vector<float> wf(w.size());
        for (size_t i = 0; i < w.size(); i++) wf[i] = float(w[i]);
        auto gref = ref.backward(camd, gd, w);
        DeviceArray<float> dimg;
        dimg.upload(wf);
        GaussianGrads gg = dg.grads();
        rast.backward(dg.params(), cam, rs, dimg.ptr, gg);
        double e_means = rel_error(dg.gmeans.download(), gref.g.means);
        double e_scales = rel_error(dg.glog_scales.download(), gref.g.log_scales);
        double e_quats = rel_error(dg.gquats.download(), gref.g.quats);
        double e_op = rel_error(dg.gopacities.download(), gref.g.opacities);
        double e_sh = rel_error(dg.gsh.download(), gref.g.sh);
        std::vector<float> m2d(rast.mean2d_grads(), rast.mean2d_grads() + 0);
        if (test::verbose())
            std::printf("    %d Gaussians %dx%d: %d instances; image mean diff %.2e max %.2e (%d values > 2e-3); grad rel. errors: mean %.1e "
                        "scale %.1e quat %.1e opacity %.1e sh %.1e\n",
                        cs.n, cs.w, cs.h, rast.stats().instances, mean_diff, max_diff, far, e_means, e_scales, e_quats, e_op, e_sh);
        CHECK(mean_diff < 1e-5);
        CHECK(far <= int(img_gpu.size() / 1000));
        CHECK(e_means < 1e-2);
        CHECK(e_scales < 1e-2);
        CHECK(e_quats < 1e-2);
        CHECK(e_op < 1e-2);
        CHECK(e_sh < 1e-2);
    }
}

TEST(gpu_rasterizer_handles_empty_and_culled_scenes) {
    if (!have_gpu()) throw Skip{"no CUDA device"};
    CameraT<double> camd = make_camera<double>(64, 48, 50.0, {0, 0, -3}, {0, 0, 0});
    Camera cam = cast_camera<float>(camd);
    RasterSettings rs;
    rs.background = vec3(0.5f, 0.25f, 1.0f);
    Rasterizer rast;
    DeviceArray<float> img(64 * 48 * 3);
    // No Gaussians.
    GaussiansT<float> none;
    none.resize(0);
    DeviceGaussians d0(none);
    rast.forward(d0.params(), cam, rs, img.ptr);
    std::vector<float> out = img.download();
    CHECK_NEAR(out[5], 0.5, 1e-7);
    CHECK_NEAR(out[64 * 48 * 2 + 5], 1.0, 1e-7);
    // Gaussians all behind the camera.
    GaussiansT<double> g = random_gaussians<double>(50, 3);
    for (int i = 0; i < g.count; i++) g.means[3 * i + 2] = -5;
    DeviceGaussians d1(to_float(g));
    rast.forward(d1.params(), cam, rs, img.ptr);
    out = img.download();
    CHECK_NEAR(out[100], 0.5, 1e-7);
    CHECK(rast.stats().instances == 0);
    DeviceArray<float> dimg(64 * 48 * 3);
    dimg.zero();
    GaussianGrads gg = d1.grads();
    rast.backward(d1.params(), cam, rs, dimg.ptr, gg);
    std::vector<float> gm = d1.gmeans.download();
    for (float v : gm) CHECK(v == 0.0f);
}

#else

TEST(gpu_rasterizer_matches_reference) { throw test::Skip{"built without CUDA"}; }

#endif
