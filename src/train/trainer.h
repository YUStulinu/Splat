// The optimization loop of 3D Gaussian splatting, with the schedule of the reference implementation:
// 30k iterations, one random training image each, Adam with per-parameter learning rates (the means'
// decaying exponentially), the SH degree raised every 1000 iterations, densification every 100
// iterations from 500 to 15000, and an opacity reset every 3000.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "data/dataset.h"
#include "raster/rasterizer.h"
#include "train/loss.h"
#include "train/model.h"

namespace splat {

struct TrainOptions {
    int iterations = 30000;
    int densify_from = 500, densify_until = 15000, densify_interval = 100;
    int opacity_reset_interval = 3000;
    int sh_increase_interval = 1000;
    int max_sh_degree = 3;
    float lambda_dssim = 0.2f;
    bool white_background = false;
    LearningRates lr;
    float means_lr_final = 1.6e-6f;  // before scaling by the extent
    DensifyOptions densify;
    uint32_t seed = 0;
};

struct IterationInfo {
    int iteration = 0;
    float loss = 0, l1 = 0, ssim = 0;  // of this iteration's image (fetched every few iterations)
    bool has_loss = false;
    int gaussians = 0;
    double ms = 0;  // wall time of the iteration
    DensifyResult densify;
    bool densified = false;
};

struct EvalResult {
    float psnr = 0, ssim = 0, l1 = 0;
    int images = 0;
    double ms_per_image = 0;
};

class Trainer {
public:
    Trainer(Dataset& data, const TrainOptions& opt);
    ~Trainer();

    // Starts from the SfM points (or `initial`, if given).
    void initialize(const GaussiansT<float>* initial = nullptr);
    // Runs one iteration.
    IterationInfo step();
    int iteration() const { return iteration_; }
    int sh_degree() const { return sh_degree_; }
    void set_sh_degree(int d) { sh_degree_ = d; }

    EvalResult evaluate(const std::vector<View>& views, const std::string& save_dir = "");
    // Renders a view (host, 3 planes).
    std::vector<float> render(const Camera& cam);

    GaussianModel& model() { return model_; }
    const TrainOptions& options() const { return opt_; }

private:
    void upload_target(const View& v);

    Dataset& data_;
    TrainOptions opt_;
    GaussianModel model_;
    Rasterizer rast_;
    PhotometricLoss loss_;
    DeviceArray<uint8_t> target8_;
    DeviceArray<float> target_, image_, dimage_;
    std::vector<int> order_;
    size_t order_pos_ = 0;
    int iteration_ = 0;
    int sh_degree_ = 0;
    uint32_t rng_state_ = 1;
};

}  // namespace splat
