// The differentiable tile-based Gaussian rasterizer on the GPU.
//
// Forward:
//   1. preprocess (one thread per Gaussian): cull, project, invert the 2D covariance, compute the
//      screen radius, the tiles it overlaps and its view-dependent color;
//   2. an exclusive scan of the tile counts gives each Gaussian its range of (tile, depth) keys;
//   3. each Gaussian writes one 64-bit key per overlapped tile: tile index in the high 32 bits, depth
//      (as the bits of a positive float, which order like the float) in the low 32;
//   4. a radix sort by key orders all instances by tile, then front to back;
//   5. the start and end of each tile's run in the sorted list;
//   6. one 16x16 thread block per tile blends its Gaussians front to back, loading them in batches
//      into shared memory, until every pixel is saturated (transmittance below 1e-4).
// Backward:
//   1. one block per tile walks the same list back to front from each pixel's last contributor,
//      reconstructing the transmittance, and accumulates (atomically) the gradients of each Gaussian's
//      2D mean, conic, opacity and color;
//   2. one thread per Gaussian chains them back to the 3D parameters.
#pragma once

#include <cstdint>

#include "core/device.h"
#include "raster/gaussian.h"

namespace splat {

// Device pointers to the parameters of N Gaussians (structure of arrays).
struct GaussianParams {
    int count = 0;
    const float* means = nullptr;       // 3N
    const float* log_scales = nullptr;  // 3N
    const float* quats = nullptr;       // 4N, (w, x, y, z)
    const float* opacities = nullptr;   // N, logits
    const float* sh = nullptr;          // 48N: 16 coefficients x 3 channels
};

// Device pointers to the gradients, same layout. The backward pass overwrites them.
struct GaussianGrads {
    float* means = nullptr;
    float* log_scales = nullptr;
    float* quats = nullptr;
    float* opacities = nullptr;
    float* sh = nullptr;
};

struct RasterSettings {
    int sh_degree = 3;
    vec3 background{0, 0, 0};
};

struct RasterStats {
    int visible = 0;        // Gaussians with a nonzero footprint
    int instances = 0;      // (Gaussian, tile) pairs rendered
};

class Rasterizer {
public:
    // Renders into `image` (device, 3 planes of width x height).
    void forward(const GaussianParams& g, const Camera& cam, const RasterSettings& s, float* image);
    // Gradients from dL/dimage (device, same layout as the image) for the last forward call.
    void backward(const GaussianParams& g, const Camera& cam, const RasterSettings& s, const float* dimage, GaussianGrads& grads);

    // From the last forward pass: the screen radius of each Gaussian (0: culled), and from the last
    // backward pass the gradient of the loss with respect to its 2D mean (pixels).
    const int* radii() const { return radii_.ptr; }
    const float* mean2d_grads() const { return dmean2d_.ptr; }
    const float* depths() const { return depth_.ptr; }
    RasterStats stats() const { return stats_; }

private:
    void ensure(int n, int width, int height);

    // Per Gaussian.
    DeviceArray<float> mean2d_, conic_opacity_, depth_, color_, cov2d_;
    DeviceArray<int> radii_;
    DeviceArray<uint32_t> tiles_touched_, offsets_;
    DeviceArray<uint8_t> clamped_;
    // Per instance.
    DeviceArray<uint64_t> keys_, keys_sorted_;
    DeviceArray<uint32_t> values_, values_sorted_;
    DeviceArray<uint8_t> scan_temp_, sort_temp_;
    // Per tile and per pixel.
    DeviceArray<uint32_t> ranges_;  // 2 per tile
    DeviceArray<float> final_T_;
    DeviceArray<uint32_t> n_contrib_;
    // Backward.
    DeviceArray<float> dmean2d_, dconic_, dopacity_, dcolor_;

    int width_ = 0, height_ = 0;
    RasterStats stats_;
};

}  // namespace splat
