#include "train/model.h"

#include <cub/cub.cuh>

#include <cmath>

namespace splat {

namespace {

__global__ void adam_kernel(float* p, const float* g, float* m, float* v, size_t n, int width, int split, float lr0, float lr1, float b1,
                            float b2, float bc1, float bc2, float eps) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float mi = b1 * m[i] + (1 - b1) * gi;
    float vi = b2 * v[i] + (1 - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float lr = int(i % size_t(width)) < split ? lr0 : lr1;
    p[i] -= lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);
}

__global__ void stats_kernel(int n, const int* radii, const float* dmean2d, float half_w, float half_h, float* accum, float* denom, int* max_radii) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || radii[i] <= 0) return;
    // The reference implementation measures this gradient in normalized device coordinates.
    float gx = dmean2d[2 * i] * half_w, gy = dmean2d[2 * i + 1] * half_h;
    accum[i] += sqrtf(gx * gx + gy * gy);
    denom[i] += 1.0f;
    max_radii[i] = max(max_radii[i], radii[i]);
}

constexpr int kSelf = 1, kClone = 2, kSplit = 4;

__global__ void flags_kernel(int n, const float* log_scales, const float* opacities, const float* accum, const float* denom, const int* max_radii,
                             DensifyOptions opt, float extent, bool allow_growth, int* flags, uint32_t* emit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float grad = denom[i] > 0 ? accum[i] / denom[i] : 0.0f;
    float ms = expf(fmaxf(log_scales[3 * i], fmaxf(log_scales[3 * i + 1], log_scales[3 * i + 2])));
    float op = 1.0f / (1.0f + expf(-opacities[i]));
    bool hot = allow_growth && grad >= opt.grad_threshold;
    bool split = hot && ms > opt.percent_dense * extent;
    bool clone = hot && !split;
    bool transparent = op < opt.min_opacity;
    bool big_world = opt.prune_big && ms > opt.max_world_size * extent;
    bool big_screen = opt.prune_big && opt.max_screen_size > 0 && max_radii[i] > opt.max_screen_size;
    int f = 0;
    uint32_t e = 0;
    if (split) {
        // The two samples inherit the opacity; their screen size is unknown yet (not pruned by it).
        bool child_big = opt.prune_big && ms / 1.6f > opt.max_world_size * extent;
        if (!transparent && !child_big) {
            f |= kSplit;
            e += 2;
        }
    } else {
        if (!(transparent || big_world || big_screen)) {
            f |= kSelf;
            e += 1;
        }
        if (clone && !(transparent || big_world)) {
            f |= kClone;
            e += 1;
        }
    }
    flags[i] = f;
    emit[i] = e;
}

__device__ inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

__device__ inline float gaussian_sample(uint32_t a, uint32_t b) {
    float u1 = (float(hash32(a) >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = float(hash32(b) >> 8) * (1.0f / 16777216.0f);
    return sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
}

// Writes one array of the new set. `kind`: 0 parameters, 1 Adam moments (kept for surviving
// Gaussians, zero for new ones). For the parameters of a split, the means are sampled from the parent
// (which needs its scales and rotation, so the means are rebuilt first) and the scales shrink by 1.6.
__global__ void scatter_kernel(int n, const int* flags, const uint32_t* offsets, const float* src, float* dst, int width, int group, int kind,
                               const float* scales, const float* quats, uint32_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int f = flags[i];
    uint32_t j = i == 0 ? 0 : offsets[i - 1];
    const float* s = src + size_t(i) * width;
    auto put = [&](uint32_t at, bool zero) {
        float* d = dst + size_t(at) * width;
        for (int k = 0; k < width; k++) d[k] = zero ? 0.0f : s[k];
    };
    if (f & kSelf) put(j++, false);
    if (f & kClone) put(j++, kind == 1);
    if (f & kSplit) {
        for (int c = 0; c < 2; c++, j++) {
            if (kind == 1) {
                put(j, true);
            } else if (group == GaussianModel::Means) {
                const float* ls = scales + 3 * size_t(i);
                const float* q = quats + 4 * size_t(i);
                mat3 R = quat_to_rot(vec4(q[0], q[1], q[2], q[3]));
                uint32_t base = hash32(seed) ^ (uint32_t(i) * 12u + uint32_t(c) * 6u);
                vec3 z(gaussian_sample(base + 1, base + 2) * expf(ls[0]), gaussian_sample(base + 3, base + 4) * expf(ls[1]),
                       gaussian_sample(base + 5, base + 6) * expf(ls[2]));
                vec3 off = R * z;
                float* d = dst + 3 * size_t(j);
                d[0] = s[0] + off.x;
                d[1] = s[1] + off.y;
                d[2] = s[2] + off.z;
            } else if (group == GaussianModel::Scales) {
                float* d = dst + 3 * size_t(j);
                for (int k = 0; k < 3; k++) d[k] = s[k] - logf(1.6f);
            } else {
                put(j, false);
            }
        }
    }
}

__global__ void reset_opacity_kernel(int n, float* o, float* m, float* v, float max_logit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    o[i] = fminf(o[i], max_logit);
    m[i] = 0;
    v[i] = 0;
}

}  // namespace

constexpr int GaussianModel::kWidth[GaussianModel::kGroups];

void GaussianModel::resize(int n) {
    count_ = n;
    for (int g = 0; g < kGroups; g++) {
        size_t s = size_t(n) * kWidth[g];
        p_[g].resize(s);
        g_[g].resize(s, false);
        m_[g].resize(s);
        v_[g].resize(s);
    }
    grad_accum_.resize(size_t(n), false);
    denom_.resize(size_t(n), false);
    max_radii_.resize(size_t(n), false);
    grad_accum_.zero();
    denom_.zero();
    max_radii_.zero();
}

void GaussianModel::upload(const GaussiansT<float>& g) {
    resize(g.count);
    p_[Means].upload(g.means);
    p_[Scales].upload(g.log_scales);
    p_[Quats].upload(g.quats);
    p_[Opacities].upload(g.opacities);
    p_[SH].upload(g.sh);
    for (int k = 0; k < kGroups; k++) {
        m_[k].zero();
        v_[k].zero();
    }
    step_ = 0;
}

GaussiansT<float> GaussianModel::download() const {
    GaussiansT<float> g;
    g.count = count_;
    g.means = p_[Means].download();
    g.log_scales = p_[Scales].download();
    g.quats = p_[Quats].download();
    g.opacities = p_[Opacities].download();
    g.sh = p_[SH].download();
    return g;
}

GaussianParams GaussianModel::params() const {
    return {count_, p_[Means].ptr, p_[Scales].ptr, p_[Quats].ptr, p_[Opacities].ptr, p_[SH].ptr};
}

GaussianGrads GaussianModel::grads() { return {g_[Means].ptr, g_[Scales].ptr, g_[Quats].ptr, g_[Opacities].ptr, g_[SH].ptr}; }

void GaussianModel::adam_step(const LearningRates& lr, float means_lr) {
    step_++;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-15f;
    float bc1 = 1.0f - std::pow(b1, float(step_)), bc2 = 1.0f - std::pow(b2, float(step_));
    float lrs[kGroups][2] = {{means_lr, means_lr}, {lr.scale, lr.scale}, {lr.rotation, lr.rotation}, {lr.opacity, lr.opacity}, {lr.sh_dc, lr.sh_rest}};
    int split[kGroups] = {3, 3, 4, 1, 3};
    for (int g = 0; g < kGroups; g++) {
        size_t n = size_t(count_) * kWidth[g];
        if (!n) continue;
        adam_kernel<<<unsigned((n + 255) / 256), 256>>>(p_[g].ptr, g_[g].ptr, m_[g].ptr, v_[g].ptr, n, kWidth[g], split[g], lrs[g][0], lrs[g][1], b1, b2,
                                                        bc1, bc2, eps);
    }
    SPLAT_CUDA_CHECK(cudaGetLastError());
}

void GaussianModel::accumulate_stats(const Rasterizer& r, int width, int height) {
    if (!count_) return;
    stats_kernel<<<(count_ + 255) / 256, 256>>>(count_, r.radii(), r.mean2d_grads(), 0.5f * width, 0.5f * height, grad_accum_.ptr, denom_.ptr,
                                               max_radii_.ptr);
}

DensifyResult GaussianModel::densify(const DensifyOptions& opt, float extent, uint32_t seed) {
    DensifyResult res;
    res.before = count_;
    int n = count_;
    if (n == 0) return res;
    flags_.resize(size_t(n), false);
    emit_.resize(size_t(n), false);
    offsets_.resize(size_t(n), false);
    uint32_t total = 0;
    for (int pass = 0; pass < 2; pass++) {
        bool allow_growth = pass == 0;
        flags_kernel<<<(n + 255) / 256, 256>>>(n, p_[Scales].ptr, p_[Opacities].ptr, grad_accum_.ptr, denom_.ptr, max_radii_.ptr, opt, extent, allow_growth,
                                               flags_.ptr, emit_.ptr);
        size_t temp = 0;
        cub::DeviceScan::InclusiveSum(nullptr, temp, emit_.ptr, offsets_.ptr, n);
        scan_temp_.resize(temp, false);
        cub::DeviceScan::InclusiveSum(scan_temp_.ptr, temp, emit_.ptr, offsets_.ptr, n);
        SPLAT_CUDA_CHECK(cudaMemcpy(&total, offsets_.ptr + (n - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost));
        // Over the budget: prune only.
        if (opt.max_gaussians <= 0 || int(total) <= opt.max_gaussians || pass == 1) break;
    }
    std::vector<int> flags = flags_.download();
    for (int f : flags) {
        if (f & kClone) res.cloned++;
        if (f & kSplit) res.split++;
    }
    // One array at a time, freeing each old one at once: densification needs memory for only one
    // extra array, not a second copy of the model. The means go first (their splits read the old
    // scales and rotations).
    DeviceArray<float> fresh;
    for (int g = 0; g < kGroups; g++) {
        size_t sz = size_t(std::max(total, 1u)) * kWidth[g];
        DeviceArray<float>* arrays[3] = {&p_[g], &m_[g], &v_[g]};
        for (int k = 0; k < 3; k++) {
            fresh.resize(sz, false);
            scatter_kernel<<<(n + 255) / 256, 256>>>(n, flags_.ptr, offsets_.ptr, arrays[k]->ptr, fresh.ptr, kWidth[g], g, k == 0 ? 0 : 1, p_[Scales].ptr,
                                                     p_[Quats].ptr, seed);
            SPLAT_CUDA_CHECK(cudaGetLastError());
            std::swap(*arrays[k], fresh);
            arrays[k]->size = size_t(total) * kWidth[g];
            fresh.release();
        }
        g_[g].release();
        g_[g].resize(size_t(total) * kWidth[g], false);
    }
    count_ = int(total);
    grad_accum_.resize(total, false);
    denom_.resize(total, false);
    max_radii_.resize(total, false);
    grad_accum_.zero();
    denom_.zero();
    max_radii_.zero();
    res.after = count_;
    res.pruned = res.before + res.cloned + res.split - res.after;  // a split replaces 1 by 2
    return res;
}

void GaussianModel::reset_opacity(float max_opacity) {
    if (!count_) return;
    float logit = std::log(max_opacity / (1 - max_opacity));
    reset_opacity_kernel<<<(count_ + 255) / 256, 256>>>(count_, p_[Opacities].ptr, m_[Opacities].ptr, v_[Opacities].ptr, logit);
}

size_t GaussianModel::bytes() const {
    size_t b = 0;
    for (int g = 0; g < kGroups; g++) b += (p_[g].capacity + g_[g].capacity + m_[g].capacity + v_[g].capacity ) * sizeof(float);
    return b;
}

void GaussianModel::set_densify_stats(const std::vector<float>& grad, const std::vector<int>& max_radii) {
    grad_accum_.upload(grad);
    std::vector<float> ones(grad.size(), 1.0f);
    denom_.upload(ones);
    max_radii_.upload(max_radii);
}

}  // namespace splat
