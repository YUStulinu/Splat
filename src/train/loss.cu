#include "train/loss.h"

#include <cmath>

namespace splat {

namespace {

constexpr int kRadius = 5;  // 11-tap window
constexpr float kC1 = 0.01f * 0.01f, kC2 = 0.03f * 0.03f;

__constant__ float c_window[2 * kRadius + 1];

void upload_window() {
    static bool done = false;
    if (done) return;
    float w[2 * kRadius + 1], sum = 0;
    for (int i = -kRadius; i <= kRadius; i++) {
        w[i + kRadius] = std::exp(-float(i * i) / (2.0f * 1.5f * 1.5f));
        sum += w[i + kRadius];
    }
    for (float& v : w) v /= sum;
    SPLAT_CUDA_CHECK(cudaMemcpyToSymbol(c_window, w, sizeof(w)));
    done = true;
}

// Horizontal pass over the five products x, y, x^2, y^2, x y (zero padding).
__global__ void blur_h5(const float* x, const float* y, int w, int h, int planes, float* out) {
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.z;
    if (px >= w || py >= h || c >= planes) return;
    size_t n = size_t(planes) * w * h;
    size_t row = (size_t(c) * h + py) * w;
    float s[5] = {0, 0, 0, 0, 0};
    for (int k = -kRadius; k <= kRadius; k++) {
        int xx = px + k;
        if (xx < 0 || xx >= w) continue;
        float a = x[row + xx], b = y[row + xx], wt = c_window[k + kRadius];
        s[0] += wt * a;
        s[1] += wt * b;
        s[2] += wt * a * a;
        s[3] += wt * b * b;
        s[4] += wt * a * b;
    }
    for (int q = 0; q < 5; q++) out[q * n + row + px] = s[q];
}

// Vertical pass over `count` stacked maps.
__global__ void blur_v(const float* in, int w, int h, int planes, int count, float* out) {
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.z;
    if (px >= w || py >= h || c >= planes) return;
    size_t n = size_t(planes) * w * h;
    size_t base = size_t(c) * h * w;
    for (int q = 0; q < count; q++) {
        float s = 0;
        for (int k = -kRadius; k <= kRadius; k++) {
            int yy = py + k;
            if (yy < 0 || yy >= h) continue;
            s += c_window[k + kRadius] * in[q * n + base + size_t(yy) * w + px];
        }
        out[q * n + base + size_t(py) * w + px] = s;
    }
}

// Horizontal pass over `count` stacked maps.
__global__ void blur_h(const float* in, int w, int h, int planes, int count, float* out) {
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.z;
    if (px >= w || py >= h || c >= planes) return;
    size_t n = size_t(planes) * w * h;
    size_t row = (size_t(c) * h + py) * w;
    for (int q = 0; q < count; q++) {
        float s = 0;
        for (int k = -kRadius; k <= kRadius; k++) {
            int xx = px + k;
            if (xx < 0 || xx >= w) continue;
            s += c_window[k + kRadius] * in[q * n + row + xx];
        }
        out[q * n + row + px] = s;
    }
}

__device__ float block_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    __shared__ float warp[32];
    int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31, wid = (threadIdx.y * blockDim.x + threadIdx.x) >> 5;
    if (lane == 0) warp[wid] = v;
    __syncthreads();
    int nw = (blockDim.x * blockDim.y + 31) / 32;
    v = (threadIdx.y * blockDim.x + threadIdx.x) < nw ? warp[lane] : 0.0f;
    if (wid == 0)
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// The SSIM map from the moments, its sum, the L1 sum, and the partial derivatives of S with respect
// to mu_x, E_xx and E_xy.
__global__ void ssim_map(const float* x, const float* y, const float* mom, int w, int h, int planes, float* part, double* sums) {
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.z;
    bool in = px < w && py < h && c < planes;
    float S = 0, l1 = 0;
    if (in) {
        size_t n = size_t(planes) * w * h;
        size_t i = (size_t(c) * h + py) * w + px;
        float mx = mom[i], my = mom[n + i], exx = mom[2 * n + i], eyy = mom[3 * n + i], exy = mom[4 * n + i];
        float sxx = exx - mx * mx, syy = eyy - my * my, sxy = exy - mx * my;
        float A = 2 * mx * my + kC1, B = 2 * sxy + kC2, C = mx * mx + my * my + kC1, D = sxx + syy + kC2;
        float CD = C * D;
        S = A * B / CD;
        if (part) {
            // d/dmu_x with E_xx, E_xy fixed: dA = 2 my, dB = -2 my, dC = 2 mx, dD = -2 mx.
            float dmu = (2 * my * B - 2 * my * A) / CD - S * (2 * mx / C - 2 * mx / D);
            part[i] = dmu;
            part[n + i] = -S / D;
            part[2 * n + i] = 2 * A / CD;
        }
        l1 = fabsf(x[i] - y[i]);
    }
    float s1 = block_sum(S);
    __syncthreads();
    float s2 = block_sum(l1);
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        atomicAdd(&sums[0], double(s1));
        atomicAdd(&sums[1], double(s2));
    }
}

// Vertical pass of the blurred partials, combined into dL/dx.
__global__ void combine_grad(const float* x, const float* y, const float* hb, int w, int h, int planes, float lambda, float inv_n, float* grad) {
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.z;
    if (px >= w || py >= h || c >= planes) return;
    size_t n = size_t(planes) * w * h;
    size_t base = size_t(c) * h * w;
    float b[3] = {0, 0, 0};
    for (int k = -kRadius; k <= kRadius; k++) {
        int yy = py + k;
        if (yy < 0 || yy >= h) continue;
        float wt = c_window[k + kRadius];
        size_t j = base + size_t(yy) * w + px;
        b[0] += wt * hb[j];
        b[1] += wt * hb[n + j];
        b[2] += wt * hb[2 * n + j];
    }
    size_t i = base + size_t(py) * w + px;
    float xi = x[i], yi = y[i];
    float dssim = (b[0] + 2 * xi * b[1] + yi * b[2]) * inv_n;
    float d = xi - yi;
    float dl1 = (d > 0 ? 1.0f : (d < 0 ? -1.0f : 0.0f)) * inv_n;
    grad[i] = (1 - lambda) * dl1 - lambda * dssim;
}

__global__ void sq_err(const float* x, const float* y, size_t n, double* sum) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    float v = 0;
    if (i < n) {
        float a = fminf(fmaxf(x[i], 0.0f), 1.0f);
        float d = a - y[i];
        v = d * d;
    }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(sum, double(v));
}

}  // namespace

void PhotometricLoss::moments(const float* x, const float* y, int w, int h) {
    upload_window();
    size_t n = size_t(3) * w * h;
    tmp_.resize(5 * n, false);
    mom_.resize(5 * n, false);
    dim3 block(32, 8), grid((w + 31) / 32, (h + 7) / 8, 3);
    blur_h5<<<grid, block>>>(x, y, w, h, 3, tmp_.ptr);
    blur_v<<<grid, block>>>(tmp_.ptr, w, h, 3, 5, mom_.ptr);
}

LossResult PhotometricLoss::compute(const float* x, const float* y, int w, int h, float* grad, bool fetch) {
    size_t n = size_t(3) * w * h;
    moments(x, y, w, h);
    part_.resize(3 * n, false);
    part_blur_.resize(3 * n, false);
    sums_.resize(4, false);
    SPLAT_CUDA_CHECK(cudaMemsetAsync(sums_.ptr, 0, 4 * sizeof(float)));
    double* sums = reinterpret_cast<double*>(sums_.ptr);
    dim3 block(32, 8), grid((w + 31) / 32, (h + 7) / 8, 3);
    ssim_map<<<grid, block>>>(x, y, mom_.ptr, w, h, 3, part_.ptr, sums);
    blur_h<<<grid, block>>>(part_.ptr, w, h, 3, 3, part_blur_.ptr);
    combine_grad<<<grid, block>>>(x, y, part_blur_.ptr, w, h, 3, lambda, 1.0f / float(n), grad);
    SPLAT_CUDA_CHECK(cudaGetLastError());
    LossResult r;
    if (fetch) {
        double s[2];
        SPLAT_CUDA_CHECK(cudaMemcpy(s, sums, sizeof(s), cudaMemcpyDeviceToHost));
        r.ssim = float(s[0] / double(n));
        r.l1 = float(s[1] / double(n));
        r.total = (1 - lambda) * r.l1 + lambda * (1 - r.ssim);
    }
    return r;
}

float PhotometricLoss::ssim(const float* x, const float* y, int w, int h) {
    size_t n = size_t(3) * w * h;
    moments(x, y, w, h);
    sums_.resize(4, false);
    SPLAT_CUDA_CHECK(cudaMemset(sums_.ptr, 0, 4 * sizeof(float)));
    double* sums = reinterpret_cast<double*>(sums_.ptr);
    dim3 block(32, 8), grid((w + 31) / 32, (h + 7) / 8, 3);
    ssim_map<<<grid, block>>>(x, y, mom_.ptr, w, h, 3, nullptr, sums);
    double s[2];
    SPLAT_CUDA_CHECK(cudaMemcpy(s, sums, sizeof(s), cudaMemcpyDeviceToHost));
    return float(s[0] / double(n));
}

float PhotometricLoss::psnr(const float* x, const float* y, int w, int h) {
    size_t n = size_t(3) * w * h;
    DeviceArray<double> sum(1);
    sum.zero();
    sq_err<<<unsigned((n + 255) / 256), 256>>>(x, y, n, sum.ptr);
    double s;
    SPLAT_CUDA_CHECK(cudaMemcpy(&s, sum.ptr, sizeof(s), cudaMemcpyDeviceToHost));
    double mse = s / double(n);
    return float(10.0 * std::log10(1.0 / std::max(mse, 1e-12)));
}

}  // namespace splat
