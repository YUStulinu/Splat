// Splat: 3D Gaussian splatting from posed photos (COLMAP), trained with a hand-written CUDA rasterizer.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/dataset.h"
#include "data/image_io.h"
#include "io/ply.h"
#include "io/web_format.h"
#include "train/trainer.h"

using namespace splat;
namespace fs = std::filesystem;

namespace {

void usage() {
    std::printf(
        "Splat: 3D Gaussian splatting with a hand-written differentiable CUDA rasterizer\n"
        "\n"
        "usage: splat <command> [options]\n"
        "\n"
        "commands:\n"
        "  train <dataset> [--out dir]       optimize Gaussians for a COLMAP dataset (images/ + sparse/0/)\n"
        "  eval <model.ply> <dataset>        PSNR / SSIM on the held-out views (every 8th image)\n"
        "  render <model.ply> <dataset>      render the dataset's views to PNG (--out dir)\n"
        "  export <model.ply> <out.splatw>   compact file for the web viewer (--sh-degree d,\n"
        "                                    --crop x,y,z,r: keep a sphere, --min-opacity a; .ply output too)\n"
        "  bench <model.ply> <dataset>       time the forward, loss and backward passes (SPLAT_PROFILE=1: per stage)\n"
        "  info                              the GPU\n"
        "\n"
        "dataset options:\n"
        "  --images <dir>        image folder (default images)\n"
        "  --downscale <k>       downscale the images by k (uses images_<k> if present)\n"
        "  --max-width <w>       resize wider images to this width (default 1600, 0: never)\n"
        "  --eval                hold out every 8th image for evaluation\n"
        "\n"
        "training options:\n"
        "  --iters <n>           iterations (default 30000)\n"
        "  --save <i,j,...>      also save (and evaluate) at these iterations (default 7000)\n"
        "  --white               white background\n"
        "  --max-gaussians <n>   cap on the number of Gaussians (for small GPUs)\n"
        "  --sh-degree <d>       maximum SH degree (default 3)\n"
        "  --seed <n>\n");
}

struct Args {
    std::vector<std::string> pos;
    std::vector<std::pair<std::string, std::string>> opts;
    std::vector<std::string> flags;
};

Args parse(const std::vector<std::string>& a, const std::vector<std::string>& flag_names) {
    Args r;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i].rfind("--", 0) == 0) {
            bool is_flag = false;
            for (const std::string& f : flag_names) is_flag |= a[i] == f;
            if (is_flag) r.flags.push_back(a[i]);
            else if (i + 1 < a.size()) r.opts.push_back({a[i], a[++i]});
            else throw std::runtime_error("option " + a[i] + " needs a value");
        } else {
            r.pos.push_back(a[i]);
        }
    }
    return r;
}

std::string opt(const Args& a, const std::string& name, const std::string& def = "") {
    for (auto& [k, v] : a.opts)
        if (k == name) return v;
    return def;
}
bool flag(const Args& a, const std::string& name) {
    for (auto& f : a.flags)
        if (f == name) return true;
    return false;
}

DatasetOptions dataset_options(const Args& a) {
    DatasetOptions d;
    d.images = opt(a, "--images", "images");
    d.downscale = std::stoi(opt(a, "--downscale", "1"));
    d.max_width = std::stoi(opt(a, "--max-width", "1600"));
    d.test_every = flag(a, "--eval") ? 8 : 0;
    return d;
}

bool load(const std::string& path, const DatasetOptions& d, Dataset& ds) {
    auto t0 = std::chrono::steady_clock::now();
    std::string error;
    if (!load_dataset(path, d, ds, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return false;
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const View& v = ds.train.front();
    std::printf("dataset %s: %zu training + %zu test images (%dx%d), %zu points, extent %.3f, loaded in %.1f s (%.0f MB)\n", path.c_str(),
                ds.train.size(), ds.test.size(), v.width, v.height, ds.points.size(), ds.extent, s, double(ds.bytes()) / 1e6);
    return true;
}

void write_cameras_json(const std::string& path, const Dataset& ds) {
    // Camera poses for the web viewer (start views).
    std::ofstream o(path);
    o << "[\n";
    bool first = true;
    for (const std::vector<View>* set : {&ds.train, &ds.test})
        for (const View& v : *set) {
            const Camera& c = v.camera;
            if (!first) o << ",\n";
            first = false;
            o << "{\"name\": \"" << v.name << "\", \"width\": " << v.width << ", \"height\": " << v.height << ", \"fx\": " << c.fx << ", \"fy\": " << c.fy
              << ", \"position\": [" << c.center.x << ", " << c.center.y << ", " << c.center.z << "], \"rotation\": [";
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) o << (i || j ? ", " : "") << c.R.m[i][j];
            o << "]}";
        }
    o << "\n]\n";
}

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        if (q > p) v.push_back(std::stoi(s.substr(p, q - p)));
        p = q + 1;
    }
    return v;
}

int cmd_train(const std::vector<std::string>& argv) {
    Args a = parse(argv, {"--eval", "--white"});
    if (a.pos.size() != 1) throw std::runtime_error("usage: splat train <dataset> [--out dir]");
    Dataset ds;
    if (!load(a.pos[0], dataset_options(a), ds)) return 1;
    std::string out = opt(a, "--out", (fs::path("output") / fs::path(a.pos[0]).filename()).string());
    fs::create_directories(out);
    TrainOptions to;
    to.iterations = std::stoi(opt(a, "--iters", "30000"));
    to.white_background = flag(a, "--white");
    to.densify.max_gaussians = std::stoi(opt(a, "--max-gaussians", "0"));
    to.max_sh_degree = std::stoi(opt(a, "--sh-degree", "3"));
    to.seed = uint32_t(std::stoul(opt(a, "--seed", "0")));
    std::vector<int> saves = parse_list(opt(a, "--save", "7000"));
    saves.push_back(to.iterations);
    write_cameras_json(out + "/cameras.json", ds);

    Trainer tr(ds, to);
    tr.initialize();
    std::printf("initialized %d Gaussians from the SfM points\n", tr.model().count());
    std::ofstream log(out + "/train_log.csv");
    log << "iteration,loss,l1,ssim,gaussians,ms\n";
    auto t_start = std::chrono::steady_clock::now();
    double window_ms = 0, train_seconds = 0;
    int window_n = 0;
    for (int it = 1; it <= to.iterations; it++) {
        IterationInfo info = tr.step();
        window_ms += info.ms;
        train_seconds += info.ms / 1000.0;
        window_n++;
        if (info.has_loss) log << it << "," << info.loss << "," << info.l1 << "," << info.ssim << "," << info.gaussians << "," << info.ms << "\n";
        if (it % 100 == 0 || it == to.iterations) {
            std::printf("\r  iter %6d / %d  loss %.4f  %8d Gaussians  SH %d  %.1f ms/it  %.0f s  GPU %.0f MB   ", it, to.iterations, info.loss,
                        info.gaussians, tr.sh_degree(), window_ms / window_n, train_seconds, double(device_memory_used()) / 1e6);
            std::fflush(stdout);
            window_ms = 0;
            window_n = 0;
        }
        for (int s : saves)
            if (s == it) {
                std::string dir = out + "/iteration_" + std::to_string(it);
                fs::create_directories(dir);
                std::string error;
                GaussiansT<float> g = tr.model().download();
                if (!write_ply(dir + "/point_cloud.ply", g, tr.sh_degree(), error)) std::fprintf(stderr, "\nerror: %s\n", error.c_str());
                std::printf("\n  saved %s (%d Gaussians, %.0f s of training)\n", dir.c_str(), g.count, train_seconds);
                std::ofstream m(dir + "/metrics.json");
                m << "{\"iteration\": " << it << ", \"gaussians\": " << g.count << ", \"train_seconds\": " << train_seconds;
                if (!ds.test.empty()) {
                    EvalResult e = tr.evaluate(ds.test, dir + "/test");
                    std::printf("  test: PSNR %.2f  SSIM %.4f  (%d images, %.1f ms/image)\n", e.psnr, e.ssim, e.images, e.ms_per_image);
                    m << ", \"test_psnr\": " << e.psnr << ", \"test_ssim\": " << e.ssim << ", \"test_images\": " << e.images
                      << ", \"render_ms\": " << e.ms_per_image;
                }
                m << ", \"peak_gpu_mb\": " << double(device_memory_used()) / 1e6 << "}\n";
            }
    }
    std::printf("\n");
    auto total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("done in %.0f s (%.0f s of training iterations)\n", total, train_seconds);
    Profiler::get().report();
    return 0;
}

int cmd_eval(const std::vector<std::string>& argv, bool save_renders) {
    Args a = parse(argv, {"--eval", "--white", "--all"});
    if (a.pos.size() != 2) throw std::runtime_error("usage: splat eval|render <model.ply> <dataset>");
    GaussiansT<float> g;
    int degree;
    std::string error;
    if (!read_ply(a.pos[0], g, degree, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    DatasetOptions d = dataset_options(a);
    if (!save_renders && !flag(a, "--all")) d.test_every = 8;
    Dataset ds;
    if (!load(a.pos[1], d, ds)) return 1;
    TrainOptions to;
    to.white_background = flag(a, "--white");
    Trainer tr(ds, to);
    tr.initialize(&g);
    tr.set_sh_degree(degree);
    std::string out = opt(a, "--out", "renders");
    bool use_train = save_renders || flag(a, "--all") || ds.test.empty();
    EvalResult e = tr.evaluate(use_train ? ds.train : ds.test, save_renders ? out : "");
    std::printf("%s: %d Gaussians (SH degree %d), %d %s images: PSNR %.2f  SSIM %.4f  (%.1f ms/image)\n", a.pos[0].c_str(), g.count, degree, e.images,
                use_train ? "training" : "test", e.psnr, e.ssim, e.ms_per_image);
    if (save_renders) std::printf("renders written to %s\n", out.c_str());
    return 0;
}

int cmd_export(const std::vector<std::string>& argv) {
    Args a = parse(argv, {});
    if (a.pos.size() != 2) throw std::runtime_error("usage: splat export <model.ply> <out.splatw|out.ply> [--crop x,y,z,r] [--min-opacity a]");
    GaussiansT<float> g;
    int degree;
    std::string error;
    if (!read_ply(a.pos[0], g, degree, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    // Optional selection: a sphere around an object (e.g. an exhibit without its room), and a minimum
    // opacity (nearly transparent Gaussians cost bytes and draw calls, and add almost nothing).
    std::string crop = opt(a, "--crop");
    float min_op = std::stof(opt(a, "--min-opacity", "0"));
    int before = g.count;
    if (!crop.empty() || min_op > 0) {
        float c[4] = {0, 0, 0, 1e30f};
        if (!crop.empty() && std::sscanf(crop.c_str(), "%f,%f,%f,%f", &c[0], &c[1], &c[2], &c[3]) != 4)
            throw std::runtime_error("--crop needs x,y,z,radius");
        GaussiansT<float> k;
        k.resize(0);
        for (int i = 0; i < g.count; i++) {
            float dx = g.means[size_t(3 * i)] - c[0], dy = g.means[size_t(3 * i + 1)] - c[1], dz = g.means[size_t(3 * i + 2)] - c[2];
            float op = 1.0f / (1.0f + std::exp(-g.opacities[size_t(i)]));
            if (dx * dx + dy * dy + dz * dz > c[3] * c[3] || op < min_op) continue;
            k.count++;
            k.means.insert(k.means.end(), g.means.begin() + 3 * i, g.means.begin() + 3 * i + 3);
            k.log_scales.insert(k.log_scales.end(), g.log_scales.begin() + 3 * i, g.log_scales.begin() + 3 * i + 3);
            k.quats.insert(k.quats.end(), g.quats.begin() + 4 * i, g.quats.begin() + 4 * i + 4);
            k.opacities.push_back(g.opacities[size_t(i)]);
            k.sh.insert(k.sh.end(), g.sh.begin() + 48 * i, g.sh.begin() + 48 * i + 48);
        }
        g = std::move(k);
    }
    int out_degree = std::min(degree, std::stoi(opt(a, "--sh-degree", "3")));
    bool ok = fs::path(a.pos[1]).extension() == ".ply" ? write_ply(a.pos[1], g, out_degree, error) : write_web(a.pos[1], g, degree, out_degree, error);
    if (!ok) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("wrote %s (%d of %d Gaussians, %.1f MB, from %.1f MB of PLY)\n", a.pos[1].c_str(), g.count, before, double(fs::file_size(a.pos[1])) / 1e6,
                double(fs::file_size(a.pos[0])) / 1e6);
    return 0;
}

// Times the training-step kernels on a trained model: forward, loss and backward over the dataset's
// views (no parameter updates).
int cmd_bench(const std::vector<std::string>& argv) {
    Args a = parse(argv, {"--eval"});
    if (a.pos.size() != 2) throw std::runtime_error("usage: splat bench <model.ply> <dataset> [--views n]");
    GaussiansT<float> g;
    int degree;
    std::string error;
    if (!read_ply(a.pos[0], g, degree, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    Dataset ds;
    if (!load(a.pos[1], dataset_options(a), ds)) return 1;
    GaussianModel model;
    model.upload(g);
    Rasterizer rast;
    PhotometricLoss loss;
    RasterSettings rs;
    rs.sh_degree = degree;
    int views = std::min<int>(std::stoi(opt(a, "--views", "50")), int(ds.train.size()));
    DeviceArray<float> image, dimage, target;
    DeviceArray<uint8_t> t8;
    double fwd = 0, bwd = 0, lss = 0;
    long long instances = 0;
    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventCreate(&e2);
    cudaEventCreate(&e3);
    for (int pass = 0; pass < 2; pass++)  // the first pass warms up (allocations)
        for (int v = 0; v < views; v++) {
            const View& view = ds.train[size_t(v)];
            size_t n = size_t(3) * view.width * view.height;
            image.resize(n, false);
            dimage.resize(n, false);
            std::vector<float> tf(n);
            for (size_t i = 0; i < size_t(view.width) * view.height; i++)
                for (int c = 0; c < 3; c++) tf[size_t(c) * view.width * view.height + i] = view.rgb[i * 3 + size_t(c)] / 255.0f;
            target.upload(tf);
            GaussianParams p = model.params();
            GaussianGrads gr = model.grads();
            cudaEventRecord(e0);
            rast.forward(p, view.camera, rs, image.ptr);
            cudaEventRecord(e1);
            loss.compute(image.ptr, target.ptr, view.width, view.height, dimage.ptr, false);
            cudaEventRecord(e2);
            rast.backward(p, view.camera, rs, dimage.ptr, gr);
            cudaEventRecord(e3);
            cudaEventSynchronize(e3);
            float a1, a2, a3;
            cudaEventElapsedTime(&a1, e0, e1);
            cudaEventElapsedTime(&a2, e1, e2);
            cudaEventElapsedTime(&a3, e2, e3);
            if (pass == 1) {
                fwd += a1, lss += a2, bwd += a3;
                instances += rast.stats().instances;
            }
        }
    std::printf("%d Gaussians, %d views (%dx%d): forward %.2f ms, loss %.2f ms, backward %.2f ms per view; %.1f M (Gaussian, tile) pairs per view\n",
                g.count, views, ds.train[0].width, ds.train[0].height, fwd / views, lss / views, bwd / views, double(instances) / views / 1e6);
    Profiler::get().report();
    return 0;
}

int cmd_info() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no CUDA device\n");
        return 1;
    }
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    std::printf("GPU: %s (compute %d.%d, %d SMs, %.1f GB)\n", p.name, p.major, p.minor, p.multiProcessorCount, double(p.totalGlobalMem) / (1 << 30));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.empty() || args[0] == "--help" || args[0] == "-h") {
        usage();
        return args.empty() ? 1 : 0;
    }
    std::string cmd = args[0];
    args.erase(args.begin());
    try {
        if (cmd == "train") return cmd_train(args);
        if (cmd == "eval") return cmd_eval(args, false);
        if (cmd == "render") return cmd_eval(args, true);
        if (cmd == "export") return cmd_export(args);
        if (cmd == "bench") return cmd_bench(args);
        if (cmd == "info") return cmd_info();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
