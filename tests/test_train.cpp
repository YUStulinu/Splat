// The optimizer, densification, and an end-to-end reconstruction of a synthetic scene.
#include <algorithm>
#include <cmath>
#include <random>

#include "scene_gen.h"
#include "test.h"
#if defined(SPLAT_WITH_CUDA)
#include "io/init.h"
#include "train/trainer.h"
#endif

using namespace splat;

#if defined(SPLAT_WITH_CUDA)

namespace {

bool have_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

GaussiansT<float> random_float_gaussians(int n, uint32_t seed, float spread = 1.0f) {
    GaussiansT<double> d = test::random_gaussians<double>(n, seed, spread);
    GaussiansT<float> g;
    g.resize(n);
    for (size_t i = 0; i < g.means.size(); i++) g.means[i] = float(d.means[i]);
    for (size_t i = 0; i < g.log_scales.size(); i++) g.log_scales[i] = float(d.log_scales[i]);
    for (size_t i = 0; i < g.quats.size(); i++) g.quats[i] = float(d.quats[i]);
    for (size_t i = 0; i < g.opacities.size(); i++) g.opacities[i] = float(d.opacities[i]);
    for (size_t i = 0; i < g.sh.size(); i++) g.sh[i] = float(d.sh[i]);
    return g;
}

}  // namespace

TEST(adam_matches_reference) {
    if (!have_gpu()) throw test::Skip{"no CUDA device"};
    GaussiansT<float> g = random_float_gaussians(100, 1);
    GaussianModel m;
    m.upload(g);
    std::mt19937 rng(2);
    std::normal_distribution<float> nd(0, 1);
    LearningRates lr;
    // Three steps with random gradients, mirrored on the CPU.
    std::vector<float> p = g.sh, mm(p.size(), 0), vv(p.size(), 0);
    std::vector<float> pm = g.means, mmm(pm.size(), 0), vvm(pm.size(), 0);
    for (int step = 1; step <= 3; step++) {
        std::vector<float> gsh(p.size()), gm(pm.size());
        for (float& x : gsh) x = nd(rng);
        for (float& x : gm) x = nd(rng) * 0.01f;
        GaussianGrads gr = m.grads();
        SPLAT_CUDA_CHECK(cudaMemcpy(gr.sh, gsh.data(), gsh.size() * 4, cudaMemcpyHostToDevice));
        SPLAT_CUDA_CHECK(cudaMemcpy(gr.means, gm.data(), gm.size() * 4, cudaMemcpyHostToDevice));
        for (float* q : {gr.log_scales, gr.quats, gr.opacities}) {
            size_t n = q == gr.quats ? 400 : (q == gr.opacities ? 100 : 300);
            SPLAT_CUDA_CHECK(cudaMemset(q, 0, n * 4));
        }
        float means_lr = 0.003f;
        m.adam_step(lr, means_lr);
        auto ref = [&](std::vector<float>& P, std::vector<float>& M, std::vector<float>& V, const std::vector<float>& G, int width, int split, float l0,
                       float l1) {
            float bc1 = 1 - std::pow(0.9f, float(step)), bc2 = 1 - std::pow(0.999f, float(step));
            for (size_t i = 0; i < P.size(); i++) {
                M[i] = 0.9f * M[i] + 0.1f * G[i];
                V[i] = 0.999f * V[i] + 0.001f * G[i] * G[i];
                float l = int(i % size_t(width)) < split ? l0 : l1;
                P[i] -= l * (M[i] / bc1) / (std::sqrt(V[i] / bc2) + 1e-15f);
            }
        };
        ref(p, mm, vv, gsh, 48, 3, lr.sh_dc, lr.sh_rest);
        ref(pm, mmm, vvm, gm, 3, 3, means_lr, means_lr);
    }
    GaussiansT<float> out = m.download();
    double worst = 0;
    for (size_t i = 0; i < p.size(); i++) worst = std::max(worst, double(std::fabs(out.sh[i] - p[i])));
    for (size_t i = 0; i < pm.size(); i++) worst = std::max(worst, double(std::fabs(out.means[i] - pm[i])));
    CHECK(worst < 1e-5);
    // Untouched groups (zero gradients) do not move.
    CHECK(out.opacities == g.opacities);
}

TEST(densification_rules) {
    if (!have_gpu()) throw test::Skip{"no CUDA device"};
    // Five Gaussians, extent 10 (so "small" means max scale <= 0.1):
    //   0 small, high gradient            -> cloned (2 copies)
    //   1 large, high gradient            -> split into 2 children with scales / 1.6
    //   2 small, low gradient             -> kept
    //   3 transparent (opacity 0.001)     -> pruned
    //   4 huge in the world (scale 2)     -> pruned once prune_big applies
    GaussiansT<float> g = random_float_gaussians(5, 3);
    float scales[5] = {0.05f, 0.5f, 0.05f, 0.05f, 2.0f};
    for (int i = 0; i < 5; i++) {
        for (int k = 0; k < 3; k++) g.log_scales[size_t(3 * i + k)] = std::log(scales[i]);
        g.opacities[size_t(i)] = 2.0f;
    }
    g.opacities[3] = std::log(0.001f / 0.999f);
    GaussianModel m;
    m.upload(g);
    m.set_densify_stats({1e-3f, 1e-3f, 1e-5f, 1e-5f, 1e-5f}, {5, 5, 5, 5, 5});
    DensifyOptions opt;
    opt.prune_big = true;
    DensifyResult r = m.densify(opt, 10.0f, 7);
    CHECK(r.cloned == 1);
    CHECK(r.split == 1);
    CHECK(r.after == 2 + 2 + 1);  // 0 twice, 1's two children, 2
    GaussiansT<float> out = m.download();
    int children = 0, copies_of_0 = 0;
    for (int i = 0; i < out.count; i++) {
        float s = std::exp(out.log_scales[size_t(3 * i)]);
        if (std::fabs(s - 0.5f / 1.6f) < 1e-4f) {
            children++;
            // Sampled from the parent: within a few of its standard deviations.
            float d = 0;
            for (int k = 0; k < 3; k++) d += (out.means[size_t(3 * i + k)] - g.means[size_t(3 + k)]) * (out.means[size_t(3 * i + k)] - g.means[size_t(3 + k)]);
            CHECK(std::sqrt(d) < 4 * 0.5f * 1.8f);
        }
        if (out.means[size_t(3 * i)] == g.means[0] && out.means[size_t(3 * i + 1)] == g.means[1]) copies_of_0++;
    }
    CHECK(children == 2);
    CHECK(copies_of_0 == 2);
    // Before the first opacity reset, large Gaussians are not pruned.
    GaussianModel m2;
    m2.upload(g);
    m2.set_densify_stats({1e-5f, 1e-5f, 1e-5f, 1e-5f, 1e-5f}, {5, 5, 5, 5, 5});
    DensifyOptions o2;
    o2.prune_big = false;
    CHECK(m2.densify(o2, 10.0f, 1).after == 4);  // only the transparent one goes
    // The budget: no growth beyond max_gaussians.
    GaussianModel m3;
    m3.upload(g);
    m3.set_densify_stats({1e-3f, 1e-3f, 1e-3f, 1e-3f, 1e-3f}, {5, 5, 5, 5, 5});
    DensifyOptions o3;
    o3.max_gaussians = 4;
    CHECK(m3.densify(o3, 10.0f, 1).after <= 4);
}

TEST(reconstructs_a_synthetic_scene) {
    if (!have_gpu()) throw test::Skip{"no CUDA device"};
    // Ground truth: a random scene of 3000 Gaussians in a unit cube; 48 views on a sphere around it.
    GaussiansT<float> truth = random_float_gaussians(3000, 11, 0.8f);
    for (int i = 0; i < truth.count; i++) {
        truth.opacities[size_t(i)] = 1.5f;
        for (int k = 0; k < 3; k++) truth.log_scales[size_t(3 * i + k)] = std::log(0.02f + 0.03f * float((i * 7 + k) % 5) / 4);
    }
    Dataset ds;
    Rasterizer rast;
    RasterSettings rs;
    rs.sh_degree = 3;
    DeviceArray<float> dm, dl, dq, dop, dsh;
    dm.upload(truth.means);
    dl.upload(truth.log_scales);
    dq.upload(truth.quats);
    dop.upload(truth.opacities);
    dsh.upload(truth.sh);
    GaussianParams gp{truth.count, dm.ptr, dl.ptr, dq.ptr, dop.ptr, dsh.ptr};
    const int W = 160, H = 120, views = 48;
    DeviceArray<float> img(size_t(3) * W * H);
    for (int v = 0; v < views; v++) {
        double phi = 2.399963 * v, z = 1 - 2 * (v + 0.5) / views, r = std::sqrt(1 - z * z);
        Vec3<double> eye(3.2 * r * std::cos(phi), 3.2 * z, 3.2 * r * std::sin(phi));
        Camera cam = cast_camera<float>(test::make_camera<double>(W, H, 150.0, eye, {0, 0, 0}));
        rast.forward(gp, cam, rs, img.ptr);
        std::vector<float> chw = img.download();
        View view;
        view.name = "v" + std::to_string(v);
        view.camera = cam;
        view.width = W;
        view.height = H;
        view.rgb.resize(size_t(W) * H * 3);
        for (int i = 0; i < W * H; i++)
            for (int c = 0; c < 3; c++) view.rgb[size_t(i) * 3 + c] = uint8_t(std::clamp(chw[size_t(c) * W * H + i], 0.0f, 1.0f) * 255 + 0.5f);
        (v % 8 == 0 ? ds.test : ds.train).push_back(std::move(view));
    }
    ds.center = vec3(0, 0, 0);
    ds.extent = 3.2f * 1.1f;
    // Start from 1000 random points: the optimizer has to find the structure.
    ds.points = random_points(1000, vec3(0, 0, 0), 1.0f, 5);
    TrainOptions to;
    to.iterations = 3000;
    to.densify_until = 2000;
    to.opacity_reset_interval = 1500;
    to.sh_increase_interval = 500;
    Trainer tr(ds, to);
    tr.initialize();
    for (int it = 0; it < to.iterations; it++) tr.step();
    EvalResult e = tr.evaluate(ds.test);
    if (test::verbose()) std::printf("    %d Gaussians after %d iterations: test PSNR %.2f, SSIM %.4f\n", tr.model().count(), to.iterations, e.psnr, e.ssim);
    CHECK_MSG(e.psnr > 26, "PSNR " << e.psnr);
    CHECK_MSG(e.ssim > 0.84, "SSIM " << e.ssim);
}

#endif
