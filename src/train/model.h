// The trainable Gaussians on the GPU: parameters, gradients, Adam moments, the statistics that drive
// adaptive density control, and the densification itself (Kerbl et al. 2023, section 5).
//
// Densification, every 100 iterations until iteration 15000:
//   - a Gaussian whose average screen-space position gradient exceeds a threshold is
//       cloned (an identical copy) if it is small (max scale <= 1% of the scene extent): under-reconstruction,
//       split into two samples drawn from it, with scales divided by 1.6, if it is large: over-reconstruction;
//   - Gaussians that are nearly transparent (opacity < 0.005), and, after the first opacity reset,
//     those too large on screen (radius > 20 px) or in the world (> 10% of the extent), are removed.
// Every 3000 iterations the opacities are clamped to 0.01, so that densification has to earn them back.
#pragma once

#include <cstdint>
#include <vector>

#include "core/device.h"
#include "raster/rasterizer.h"
#include "raster/reference.h"

namespace splat {

struct LearningRates {
    float means = 1.6e-4f;  // scaled by the scene extent, decays exponentially to 1/100
    float sh_dc = 2.5e-3f;
    float sh_rest = 2.5e-3f / 20;
    float opacity = 0.05f;
    float scale = 5e-3f;
    float rotation = 1e-3f;
};

struct DensifyOptions {
    float grad_threshold = 2e-4f;  // on the screen-space gradient in normalized device coordinates
    float percent_dense = 0.01f;   // clone below, split above this fraction of the extent
    float min_opacity = 0.005f;
    // Pixels, after the first opacity reset; 0 disables it. Off by default: the reference
    // implementation resets the screen-size statistic (in densification_postfix) before it prunes, so
    // there this rule never fires, and its published results are without it.
    int max_screen_size = 0;
    float max_world_size = 0.1f;   // fraction of the extent, idem
    bool prune_big = false;
    int max_gaussians = 0;         // 0: unlimited; otherwise densification stops adding at this count
};

struct DensifyResult {
    int before = 0, cloned = 0, split = 0, pruned = 0, after = 0;
};

class GaussianModel {
public:
    // Parameter groups.
    enum Group { Means, Scales, Quats, Opacities, SH, kGroups };
    static constexpr int kWidth[kGroups] = {3, 3, 4, 1, 48};

    int count() const { return count_; }
    void upload(const GaussiansT<float>& g);
    GaussiansT<float> download() const;

    GaussianParams params() const;
    GaussianGrads grads();

    // One Adam step over all parameters (the means' learning rate is passed already scaled/decayed).
    void adam_step(const LearningRates& lr, float means_lr);
    // Accumulates the densification statistics after a backward pass.
    void accumulate_stats(const Rasterizer& r, int width, int height);
    DensifyResult densify(const DensifyOptions& opt, float extent, uint32_t seed);
    // Opacity reset: sigmoid(o) = min(sigmoid(o), 0.01), with the opacity's Adam state cleared.
    void reset_opacity(float max_opacity = 0.01f);

    size_t bytes() const;
    // For tests: sets the accumulated screen-space gradient of every Gaussian (as if seen once).
    void set_densify_stats(const std::vector<float>& grad, const std::vector<int>& max_radii);

private:
    void resize(int n);
    int count_ = 0;
    int step_ = 0;
    DeviceArray<float> p_[kGroups], g_[kGroups], m_[kGroups], v_[kGroups];
    DeviceArray<float> grad_accum_, denom_;
    DeviceArray<int> max_radii_;
    // Densification scratch.
    DeviceArray<uint32_t> emit_, offsets_;
    DeviceArray<uint8_t> scan_temp_;
    DeviceArray<int> flags_;
};

}  // namespace splat
