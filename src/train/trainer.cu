#include "train/trainer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <random>

#include "data/image_io.h"
#include "io/init.h"

namespace splat {

namespace {

// HWC bytes to CHW floats in [0, 1].
__global__ void to_planar(const uint8_t* src, int w, int h, float* dst) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    size_t p = size_t(y) * w + x, plane = size_t(w) * h;
    for (int c = 0; c < 3; c++) dst[size_t(c) * plane + p] = float(src[3 * p + size_t(c)]) * (1.0f / 255.0f);
}

}  // namespace

Trainer::Trainer(Dataset& data, const TrainOptions& opt) : data_(data), opt_(opt) {
    rng_state_ = opt.seed * 2654435761u + 1;
    loss_.lambda = opt.lambda_dssim;
}

Trainer::~Trainer() = default;

void Trainer::initialize(const GaussiansT<float>* initial) {
    if (initial) {
        model_.upload(*initial);
    } else {
        std::vector<SeedPoint> pts = data_.points;
        if (pts.empty()) pts = random_points(100000, data_.center, data_.extent, opt_.seed);
        model_.upload(init_from_points(pts));
    }
    iteration_ = 0;
    sh_degree_ = 0;
}

void Trainer::upload_target(const View& v) {
    target8_.upload(v.rgb);
    target_.resize(size_t(3) * v.width * v.height, false);
    dim3 block(16, 16), grid((v.width + 15) / 16, (v.height + 15) / 16);
    to_planar<<<grid, block>>>(target8_.ptr, v.width, v.height, target_.ptr);
}

IterationInfo Trainer::step() {
    auto t0 = std::chrono::steady_clock::now();
    iteration_++;
    IterationInfo info;
    info.iteration = iteration_;
    if (iteration_ % opt_.sh_increase_interval == 0 && sh_degree_ < opt_.max_sh_degree) sh_degree_++;
    // A random permutation of the training views, renewed when used up.
    if (order_pos_ >= order_.size()) {
        order_.resize(data_.train.size());
        for (size_t i = 0; i < order_.size(); i++) order_[i] = int(i);
        std::mt19937 rng(rng_state_++);
        std::shuffle(order_.begin(), order_.end(), rng);
        order_pos_ = 0;
    }
    const View& view = data_.train[size_t(order_[order_pos_++])];
    upload_target(view);
    size_t npix = size_t(3) * view.width * view.height;
    image_.resize(npix, false);
    dimage_.resize(npix, false);

    RasterSettings rs;
    rs.sh_degree = sh_degree_;
    rs.background = opt_.white_background ? vec3(1, 1, 1) : vec3(0, 0, 0);
    GaussianParams params = model_.params();
    rast_.forward(params, view.camera, rs, image_.ptr);
    bool fetch = iteration_ % 10 == 0;
    Profiler::get().begin("loss");
    LossResult lr = loss_.compute(image_.ptr, target_.ptr, view.width, view.height, dimage_.ptr, fetch);
    Profiler::get().end("loss");
    GaussianGrads grads = model_.grads();
    rast_.backward(params, view.camera, rs, dimage_.ptr, grads);

    // Densification statistics, then the optimizer step (as in the reference: stats from this
    // iteration's gradients, densification after the step).
    if (iteration_ < opt_.densify_until) model_.accumulate_stats(rast_, view.width, view.height);
    float t = std::min(1.0f, float(iteration_) / float(opt_.iterations));
    float lr0 = opt_.lr.means * data_.extent, lr1 = opt_.means_lr_final * data_.extent;
    float means_lr = std::exp(std::log(lr0) * (1 - t) + std::log(lr1) * t);
    Profiler::get().begin("adam");
    model_.adam_step(opt_.lr, means_lr);
    Profiler::get().end("adam");

    if (iteration_ < opt_.densify_until && iteration_ > opt_.densify_from && iteration_ % opt_.densify_interval == 0) {
        DensifyOptions d = opt_.densify;
        d.prune_big = iteration_ > opt_.opacity_reset_interval;
        Profiler::get().begin("densify");
        info.densify = model_.densify(d, data_.extent, rng_state_++);
        Profiler::get().end("densify");
        info.densified = true;
    }
    if (iteration_ < opt_.densify_until && iteration_ % opt_.opacity_reset_interval == 0) model_.reset_opacity();

    if (fetch) {
        info.has_loss = true;
        info.loss = lr.total;
        info.l1 = lr.l1;
        info.ssim = lr.ssim;
        SPLAT_CUDA_CHECK(cudaDeviceSynchronize());
    }
    info.gaussians = model_.count();
    info.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return info;
}

std::vector<float> Trainer::render(const Camera& cam) {
    size_t npix = size_t(3) * cam.width * cam.height;
    image_.resize(npix, false);
    RasterSettings rs;
    rs.sh_degree = sh_degree_;
    rs.background = opt_.white_background ? vec3(1, 1, 1) : vec3(0, 0, 0);
    rast_.forward(model_.params(), cam, rs, image_.ptr);
    std::vector<float> out(npix);
    SPLAT_CUDA_CHECK(cudaMemcpy(out.data(), image_.ptr, npix * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}

EvalResult Trainer::evaluate(const std::vector<View>& views, const std::string& save_dir) {
    EvalResult r;
    if (views.empty()) return r;
    if (!save_dir.empty()) std::filesystem::create_directories(save_dir);
    double psnr = 0, ssim = 0, ms = 0;
    for (const View& v : views) {
        upload_target(v);
        size_t npix = size_t(3) * v.width * v.height;
        image_.resize(npix, false);
        RasterSettings rs;
        rs.sh_degree = sh_degree_;
        rs.background = opt_.white_background ? vec3(1, 1, 1) : vec3(0, 0, 0);
        SPLAT_CUDA_CHECK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        rast_.forward(model_.params(), v.camera, rs, image_.ptr);
        SPLAT_CUDA_CHECK(cudaDeviceSynchronize());
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        psnr += PhotometricLoss::psnr(image_.ptr, target_.ptr, v.width, v.height);
        ssim += loss_.ssim(image_.ptr, target_.ptr, v.width, v.height);
        if (!save_dir.empty()) {
            std::vector<float> img = image_.download();
            std::string name = std::filesystem::path(v.name).stem().string();
            save_png_planar(save_dir + "/" + name + ".png", v.width, v.height, img.data());
        }
    }
    r.images = int(views.size());
    r.psnr = float(psnr / r.images);
    r.ssim = float(ssim / r.images);
    r.ms_per_image = ms / r.images;
    return r;
}

}  // namespace splat
