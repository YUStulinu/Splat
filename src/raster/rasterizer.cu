#include "raster/rasterizer.h"

#include <cub/cub.cuh>

namespace splat {

namespace {

constexpr int kBlockSize = kTile * kTile;

struct Rect {
    int x0, x1, y0, y1;
};

__device__ inline Rect tile_rect(float mx, float my, float r, int gx, int gy) {
    Rect R;
    R.x0 = min(gx, max(0, int((mx - r) / kTile)));
    R.y0 = min(gy, max(0, int((my - r) / kTile)));
    R.x1 = min(gx, max(0, int((mx + r + kTile - 1) / kTile)));
    R.y1 = min(gy, max(0, int((my + r + kTile - 1) / kTile)));
    return R;
}

__global__ void preprocess_kernel(GaussianParams g, Camera cam, int degree, int gx, int gy, float* mean2d, float* conic_opacity, float* cov2d,
                                  float* depth, float* color, uint8_t* clamped, int* radii, uint32_t* tiles_touched) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.count) return;
    radii[i] = 0;
    tiles_touched[i] = 0;
    vec3 p(g.means[3 * i], g.means[3 * i + 1], g.means[3 * i + 2]);
    vec3 tc = cam.R * p + cam.t;
    if (tc.z <= kNearPlane) return;
    vec3 s(expf(g.log_scales[3 * i]), expf(g.log_scales[3 * i + 1]), expf(g.log_scales[3 * i + 2]));
    vec4 q(g.quats[4 * i], g.quats[4 * i + 1], g.quats[4 * i + 2], g.quats[4 * i + 3]);
    float cov[6];
    covariance_3d(s, q, cov);
    Projected<float> pr = project(cam, p, cov);
    float ca, cb, cc;
    if (!conic_of(pr.a, pr.b, pr.c, ca, cb, cc)) return;
    float r = radius_of(pr.a, pr.b, pr.c);
    Rect R = tile_rect(pr.mean.x, pr.mean.y, r, gx, gy);
    int area = (R.x1 - R.x0) * (R.y1 - R.y0);
    if (area <= 0) return;
    bool cl[3];
    vec3 c = sh_color(degree, p, cam.center, g.sh + size_t(i) * 48, cl);
    mean2d[2 * i] = pr.mean.x;
    mean2d[2 * i + 1] = pr.mean.y;
    conic_opacity[4 * i] = ca;
    conic_opacity[4 * i + 1] = cb;
    conic_opacity[4 * i + 2] = cc;
    conic_opacity[4 * i + 3] = sigmoid(g.opacities[i]);
    cov2d[3 * i] = pr.a;
    cov2d[3 * i + 1] = pr.b;
    cov2d[3 * i + 2] = pr.c;
    depth[i] = pr.depth;
    color[3 * i] = c.x;
    color[3 * i + 1] = c.y;
    color[3 * i + 2] = c.z;
    clamped[i] = uint8_t((cl[0] ? 1 : 0) | (cl[1] ? 2 : 0) | (cl[2] ? 4 : 0));
    radii[i] = int(r);
    tiles_touched[i] = uint32_t(area);
}

__global__ void duplicate_kernel(int n, const float* mean2d, const int* radii, const float* depth, const uint32_t* offsets, int gx, int gy,
                                 uint64_t* keys, uint32_t* values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || radii[i] == 0) return;
    uint32_t off = i == 0 ? 0 : offsets[i - 1];
    Rect R = tile_rect(mean2d[2 * i], mean2d[2 * i + 1], float(radii[i]), gx, gy);
    uint64_t d = __float_as_uint(depth[i]);  // positive: orders like the float
    for (int y = R.y0; y < R.y1; y++)
        for (int x = R.x0; x < R.x1; x++) {
            keys[off] = (uint64_t(uint32_t(y * gx + x)) << 32) | d;
            values[off] = uint32_t(i);
            off++;
        }
}

__global__ void ranges_kernel(int n, const uint64_t* keys, uint32_t* ranges) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t tile = uint32_t(keys[i] >> 32);
    if (i == 0) ranges[2 * tile] = 0;
    else if (uint32_t(keys[i - 1] >> 32) != tile) ranges[2 * tile] = uint32_t(i);
    if (i == n - 1) ranges[2 * tile + 1] = uint32_t(n);
    else if (uint32_t(keys[i + 1] >> 32) != tile) ranges[2 * tile + 1] = uint32_t(i + 1);
}

__global__ void __launch_bounds__(kBlockSize) render_kernel(const uint32_t* ranges, const uint32_t* list, int W, int H, int gx, const float* mean2d,
                                                              const float* conic_opacity, const float* color, vec3 bg, float* final_T,
                                                              uint32_t* n_contrib, float* out) {
    int tile = blockIdx.y * gx + blockIdx.x;
    int px = blockIdx.x * kTile + threadIdx.x, py = blockIdx.y * kTile + threadIdx.y;
    int rank = threadIdx.y * kTile + threadIdx.x;
    bool inside = px < W && py < H;
    float fx = float(px) + 0.5f, fy = float(py) + 0.5f;
    uint32_t start = ranges[2 * tile], end = ranges[2 * tile + 1];
    int todo = int(end - start);
    int rounds = (todo + kBlockSize - 1) / kBlockSize;

    __shared__ int s_id[kBlockSize];
    __shared__ float2 s_xy[kBlockSize];
    __shared__ float4 s_co[kBlockSize];

    float T = 1.0f, C[3] = {0, 0, 0};
    uint32_t contributor = 0, last = 0;
    bool done = !inside;
    for (int r = 0; r < rounds; r++, todo -= kBlockSize) {
        if (__syncthreads_count(done) == kBlockSize) break;
        uint32_t k = start + uint32_t(r * kBlockSize + rank);
        if (k < end) {
            int id = int(list[k]);
            s_id[rank] = id;
            s_xy[rank] = make_float2(mean2d[2 * id], mean2d[2 * id + 1]);
            s_co[rank] = make_float4(conic_opacity[4 * id], conic_opacity[4 * id + 1], conic_opacity[4 * id + 2], conic_opacity[4 * id + 3]);
        }
        __syncthreads();
        int n = min(kBlockSize, todo);
        for (int j = 0; j < n && !done; j++) {
            contributor++;
            float dx = s_xy[j].x - fx, dy = s_xy[j].y - fy;
            float4 co = s_co[j];
            float power = gaussian_power(co.x, co.y, co.z, dx, dy);
            if (power > 0.0f) continue;
            float alpha = fminf(kMaxAlpha, co.w * __expf(power));
            if (alpha < kMinAlpha) continue;
            float test_T = T * (1.0f - alpha);
            if (test_T < kMinTransmittance) {
                done = true;
                continue;
            }
            const float* c = color + 3 * s_id[j];
            float w = alpha * T;
            C[0] += c[0] * w;
            C[1] += c[1] * w;
            C[2] += c[2] * w;
            T = test_T;
            last = contributor;
        }
    }
    if (inside) {
        int pix = py * W + px;
        final_T[pix] = T;
        n_contrib[pix] = last;
        out[pix] = C[0] + T * bg.x;
        out[W * H + pix] = C[1] + T * bg.y;
        out[2 * W * H + pix] = C[2] + T * bg.z;
    }
}

__global__ void __launch_bounds__(kBlockSize)
    render_backward_kernel(const uint32_t* ranges, const uint32_t* list, int W, int H, int gx, const float* mean2d, const float* conic_opacity,
                           const float* color, vec3 bg, const float* final_T, const uint32_t* n_contrib, const float* dimage, float* dmean2d,
                           float* dconic, float* dopacity, float* dcolor) {
    int tile = blockIdx.y * gx + blockIdx.x;
    int px = blockIdx.x * kTile + threadIdx.x, py = blockIdx.y * kTile + threadIdx.y;
    int rank = threadIdx.y * kTile + threadIdx.x;
    bool inside = px < W && py < H;
    float fx = float(px) + 0.5f, fy = float(py) + 0.5f;
    uint32_t start = ranges[2 * tile], end = ranges[2 * tile + 1];
    int todo = int(end - start);
    int rounds = (todo + kBlockSize - 1) / kBlockSize;

    __shared__ int s_id[kBlockSize];
    __shared__ float2 s_xy[kBlockSize];
    __shared__ float4 s_co[kBlockSize];
    __shared__ float s_col[kBlockSize * 3];

    int pix = py * W + px;
    float T_final = inside ? final_T[pix] : 0.0f;
    float T = T_final;
    uint32_t last_contributor = inside ? n_contrib[pix] : 0;
    uint32_t contributor = uint32_t(todo);
    float dpix[3] = {0, 0, 0};
    if (inside) {
        dpix[0] = dimage[pix];
        dpix[1] = dimage[W * H + pix];
        dpix[2] = dimage[2 * W * H + pix];
    }
    float bg_dot = bg.x * dpix[0] + bg.y * dpix[1] + bg.z * dpix[2];
    float accum[3] = {0, 0, 0}, last_color[3] = {0, 0, 0}, last_alpha = 0;
    bool done = !inside;

    for (int r = 0; r < rounds; r++, todo -= kBlockSize) {
        __syncthreads();
        // Back to front: batch r holds the r-th group of 256 from the end.
        int k = int(end) - 1 - (r * kBlockSize + rank);
        if (k >= int(start)) {
            int id = int(list[k]);
            s_id[rank] = id;
            s_xy[rank] = make_float2(mean2d[2 * id], mean2d[2 * id + 1]);
            s_co[rank] = make_float4(conic_opacity[4 * id], conic_opacity[4 * id + 1], conic_opacity[4 * id + 2], conic_opacity[4 * id + 3]);
            s_col[3 * rank] = color[3 * id];
            s_col[3 * rank + 1] = color[3 * id + 1];
            s_col[3 * rank + 2] = color[3 * id + 2];
        }
        __syncthreads();
        int n = min(kBlockSize, todo);
        // Every thread of a warp visits the same Gaussian at the same step, so the gradients are
        // summed across the warp (shuffles) and added with one atomic per warp instead of 32.
        for (int j = 0; j < n; j++) {
            contributor--;
            // g: dcolor (3), dopacity, dmean2d (2), dconic (3).
            float gv[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            bool any = false;
            if (!done && contributor < last_contributor) {
                float dx = s_xy[j].x - fx, dy = s_xy[j].y - fy;
                float4 co = s_co[j];
                float power = gaussian_power(co.x, co.y, co.z, dx, dy);
                float G = __expf(power);
                float raw = co.w * G;
                float alpha = fminf(kMaxAlpha, raw);
                if (power <= 0.0f && alpha >= kMinAlpha) {
                    any = true;
                    T = T / (1.0f - alpha);
                    float w = alpha * T;
                    float dalpha = 0;
                    const float* c = &s_col[3 * j];
                    for (int ch = 0; ch < 3; ch++) {
                        accum[ch] = last_alpha * last_color[ch] + (1.0f - last_alpha) * accum[ch];
                        dalpha += (c[ch] - accum[ch]) * dpix[ch];
                        last_color[ch] = c[ch];
                    }
                    gv[0] = w * dpix[0];
                    gv[1] = w * dpix[1];
                    gv[2] = w * dpix[2];
                    last_alpha = alpha;
                    dalpha *= T;
                    dalpha += -T_final / (1.0f - alpha) * bg_dot;
                    if (raw < kMaxAlpha) {  // a clamped alpha does not depend on G or the opacity
                        gv[3] = G * dalpha;
                        float dpower = co.w * dalpha * G;
                        gv[4] = dpower * (-co.x * dx - co.y * dy);
                        gv[5] = dpower * (-co.z * dy - co.y * dx);
                        gv[6] = dpower * -0.5f * dx * dx;
                        gv[7] = dpower * -dx * dy;
                        gv[8] = dpower * -0.5f * dy * dy;
                    }
                }
            }
            if (!__any_sync(0xffffffffu, any)) continue;
            for (int q = 0; q < 9; q++)
                for (int o = 16; o > 0; o >>= 1) gv[q] += __shfl_down_sync(0xffffffffu, gv[q], o);
            if ((rank & 31) == 0) {
                int id = s_id[j];
                atomicAdd(&dcolor[3 * id], gv[0]);
                atomicAdd(&dcolor[3 * id + 1], gv[1]);
                atomicAdd(&dcolor[3 * id + 2], gv[2]);
                atomicAdd(&dopacity[id], gv[3]);
                atomicAdd(&dmean2d[2 * id], gv[4]);
                atomicAdd(&dmean2d[2 * id + 1], gv[5]);
                atomicAdd(&dconic[3 * id], gv[6]);
                atomicAdd(&dconic[3 * id + 1], gv[7]);
                atomicAdd(&dconic[3 * id + 2], gv[8]);
            }
        }
    }
}

constexpr int kBwdBlock = 128;

// One thread per Gaussian. The SH coefficients (48 floats per Gaussian) dominate the memory traffic:
// a block stages them through shared memory, so that global memory is read and written in contiguous,
// coalesced runs instead of one 192-byte stride per thread, and the gradients accumulate in shared
// memory instead of read-modify-writes in global memory.
__global__ void __launch_bounds__(kBwdBlock)
    preprocess_backward_kernel(GaussianParams g, Camera cam, int degree, const int* radii, const float* cov2d, const float* conic_opacity,
                               const uint8_t* clamped, const float* dmean2d, const float* dconic, const float* dopacity, const float* dcolor,
                               GaussianGrads out) {
    __shared__ float s_sh[kBwdBlock * 48];
    __shared__ float s_dsh[kBwdBlock * 48];
    int first = blockIdx.x * kBwdBlock;
    int count = min(kBwdBlock, g.count - first);
    const float* sh_block = g.sh + size_t(first) * 48;
    for (int k = threadIdx.x; k < count * 48; k += kBwdBlock) {
        s_sh[k] = sh_block[k];
        s_dsh[k] = 0.0f;
    }
    __syncthreads();
    int t = threadIdx.x, i = first + t;
    if (t < count) {
        if (radii[i] == 0) {
            for (int k = 0; k < 3; k++) out.means[3 * i + k] = out.log_scales[3 * i + k] = 0;
            for (int k = 0; k < 4; k++) out.quats[4 * i + k] = 0;
            out.opacities[i] = 0;
        } else {
            vec3 p(g.means[3 * i], g.means[3 * i + 1], g.means[3 * i + 2]);
            vec3 s(expf(g.log_scales[3 * i]), expf(g.log_scales[3 * i + 1]), expf(g.log_scales[3 * i + 2]));
            vec4 q(g.quats[4 * i], g.quats[4 * i + 1], g.quats[4 * i + 2], g.quats[4 * i + 3]);
            float cov[6];
            covariance_3d(s, q, cov);
            float da, db, dc;
            conic_backward(cov2d[3 * i], cov2d[3 * i + 1], cov2d[3 * i + 2], dconic[3 * i], dconic[3 * i + 1], dconic[3 * i + 2], da, db, dc);
            vec3 dp(0, 0, 0);
            float dcov[6] = {0, 0, 0, 0, 0, 0};
            project_backward(cam, p, cov, vec2(dmean2d[2 * i], dmean2d[2 * i + 1]), da, db, dc, dp, dcov);
            mat3 dS;
            dS.m[0][0] = dcov[0];
            dS.m[1][1] = dcov[3];
            dS.m[2][2] = dcov[5];
            dS.m[0][1] = dS.m[1][0] = dcov[1] * 0.5f;
            dS.m[0][2] = dS.m[2][0] = dcov[2] * 0.5f;
            dS.m[1][2] = dS.m[2][1] = dcov[4] * 0.5f;
            vec3 dscale;
            vec4 dq;
            covariance_3d_backward(s, q, dS, dscale, dq);
            bool cl[3] = {(clamped[i] & 1) != 0, (clamped[i] & 2) != 0, (clamped[i] & 4) != 0};
            sh_color_backward(degree, p, cam.center, &s_sh[t * 48], cl, vec3(dcolor[3 * i], dcolor[3 * i + 1], dcolor[3 * i + 2]), &s_dsh[t * 48], dp);
            for (int k = 0; k < 3; k++) {
                out.means[3 * i + k] = dp[k];
                out.log_scales[3 * i + k] = dscale[k] * s[k];
            }
            out.quats[4 * i] = dq.x;
            out.quats[4 * i + 1] = dq.y;
            out.quats[4 * i + 2] = dq.z;
            out.quats[4 * i + 3] = dq.w;
            float op = conic_opacity[4 * i + 3];
            out.opacities[i] = dopacity[i] * op * (1.0f - op);
        }
    }
    __syncthreads();
    float* dsh_block = out.sh + size_t(first) * 48;
    for (int k = threadIdx.x; k < count * 48; k += kBwdBlock) dsh_block[k] = s_dsh[k];
}

int high_bit(uint32_t v) {
    int b = 0;
    while (v) {
        b++;
        v >>= 1;
    }
    return b;
}

}  // namespace

void Rasterizer::ensure(int n, int width, int height) {
    size_t N = size_t(std::max(n, 1));
    mean2d_.resize(2 * N, false);
    conic_opacity_.resize(4 * N, false);
    cov2d_.resize(3 * N, false);
    depth_.resize(N, false);
    color_.resize(3 * N, false);
    clamped_.resize(N, false);
    radii_.resize(N, false);
    tiles_touched_.resize(N, false);
    offsets_.resize(N, false);
    int gx = (width + kTile - 1) / kTile, gy = (height + kTile - 1) / kTile;
    ranges_.resize(size_t(2) * gx * gy, false);
    final_T_.resize(size_t(width) * height, false);
    n_contrib_.resize(size_t(width) * height, false);
    width_ = width;
    height_ = height;
}

void Rasterizer::forward(const GaussianParams& g, const Camera& cam, const RasterSettings& s, float* image) {
    int W = cam.width, H = cam.height;
    int gx = (W + kTile - 1) / kTile, gy = (H + kTile - 1) / kTile;
    ensure(g.count, W, H);
    int n = g.count;
    stats_ = RasterStats{};
    if (n > 0) {
        Profiler::get().begin("raster: preprocess");
        preprocess_kernel<<<(n + 255) / 256, 256>>>(g, cam, s.sh_degree, gx, gy, mean2d_.ptr, conic_opacity_.ptr, cov2d_.ptr, depth_.ptr, color_.ptr,
                                                     clamped_.ptr, radii_.ptr, tiles_touched_.ptr);
        Profiler::get().end("raster: preprocess");
        size_t temp = 0;
        cub::DeviceScan::InclusiveSum(nullptr, temp, tiles_touched_.ptr, offsets_.ptr, n);
        scan_temp_.resize(temp, false);
        cub::DeviceScan::InclusiveSum(scan_temp_.ptr, temp, tiles_touched_.ptr, offsets_.ptr, n);
        uint32_t total = 0;
        SPLAT_CUDA_CHECK(cudaMemcpy(&total, offsets_.ptr + (n - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost));
        stats_.instances = int(total);
        ranges_.zero();
        if (total > 0) {
            keys_.resize(total, false);
            values_.resize(total, false);
            keys_sorted_.resize(total, false);
            values_sorted_.resize(total, false);
            duplicate_kernel<<<(n + 255) / 256, 256>>>(n, mean2d_.ptr, radii_.ptr, depth_.ptr, offsets_.ptr, gx, gy, keys_.ptr, values_.ptr);
            int end_bit = 32 + high_bit(uint32_t(gx * gy));
            cub::DeviceRadixSort::SortPairs(nullptr, temp, keys_.ptr, keys_sorted_.ptr, values_.ptr, values_sorted_.ptr, int(total), 0, end_bit);
            sort_temp_.resize(temp, false);
            Profiler::get().begin("raster: sort");
            cub::DeviceRadixSort::SortPairs(sort_temp_.ptr, temp, keys_.ptr, keys_sorted_.ptr, values_.ptr, values_sorted_.ptr, int(total), 0, end_bit);
            Profiler::get().end("raster: sort");
            ranges_kernel<<<(total + 255) / 256, 256>>>(int(total), keys_sorted_.ptr, ranges_.ptr);
        }
    } else {
        ranges_.zero();
    }
    dim3 grid(gx, gy), block(kTile, kTile);
    Profiler::get().begin("raster: render");
    render_kernel<<<grid, block>>>(ranges_.ptr, values_sorted_.ptr, W, H, gx, mean2d_.ptr, conic_opacity_.ptr, color_.ptr, s.background, final_T_.ptr,
                                   n_contrib_.ptr, image);
    Profiler::get().end("raster: render");
    SPLAT_CUDA_CHECK(cudaGetLastError());
}

void Rasterizer::backward(const GaussianParams& g, const Camera& cam, const RasterSettings& s, const float* dimage, GaussianGrads& grads) {
    int W = cam.width, H = cam.height;
    int gx = (W + kTile - 1) / kTile, gy = (H + kTile - 1) / kTile;
    int n = g.count;
    size_t N = size_t(std::max(n, 1));
    dmean2d_.resize(2 * N, false);
    dconic_.resize(3 * N, false);
    dopacity_.resize(N, false);
    dcolor_.resize(3 * N, false);
    dmean2d_.zero();
    dconic_.zero();
    dopacity_.zero();
    dcolor_.zero();
    if (n == 0) return;
    dim3 grid(gx, gy), block(kTile, kTile);
    Profiler::get().begin("raster: render bwd");
    render_backward_kernel<<<grid, block>>>(ranges_.ptr, values_sorted_.ptr, W, H, gx, mean2d_.ptr, conic_opacity_.ptr, color_.ptr, s.background,
                                            final_T_.ptr, n_contrib_.ptr, dimage, dmean2d_.ptr, dconic_.ptr, dopacity_.ptr, dcolor_.ptr);
    Profiler::get().end("raster: render bwd");
    Profiler::get().begin("raster: preprocess bwd");
    preprocess_backward_kernel<<<(n + kBwdBlock - 1) / kBwdBlock, kBwdBlock>>>(g, cam, s.sh_degree, radii_.ptr, cov2d_.ptr, conic_opacity_.ptr, clamped_.ptr, dmean2d_.ptr,
                                                         dconic_.ptr, dopacity_.ptr, dcolor_.ptr, grads);
    Profiler::get().end("raster: preprocess bwd");
    SPLAT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace splat
