// A C API over the rasterizer and the loss, for use from Python (ctypes) with device pointers owned by
// the caller (e.g. CuPy arrays). The library uses the CUDA runtime's primary context and the legacy
// default stream, which CuPy shares, so the pointers and the ordering of work carry over.
#include <cstring>
#include <string>

#include "raster/rasterizer.h"
#include "train/loss.h"

#if defined(_WIN32)
#define SPLAT_API extern "C" __declspec(dllexport)
#else
#define SPLAT_API extern "C" __attribute__((visibility("default")))
#endif

using namespace splat;

namespace {

thread_local std::string g_error;

// camera: R (9, row-major, world to camera), t (3), fx, fy, cx, cy, width, height.
Camera camera_of(const float* c) {
    Camera cam;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) cam.R.m[i][j] = c[3 * i + j];
    cam.t = vec3(c[9], c[10], c[11]);
    cam.fx = c[12];
    cam.fy = c[13];
    cam.cx = c[14];
    cam.cy = c[15];
    cam.width = int(c[16]);
    cam.height = int(c[17]);
    cam.center = -(cam.R.tmul(cam.t));
    return cam;
}

template <class F>
int guarded(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_error = e.what();
        return 1;
    }
}

}  // namespace

SPLAT_API const char* splat_last_error() { return g_error.c_str(); }
SPLAT_API int splat_version() { return 1; }

SPLAT_API void* splat_rasterizer_create() { return new Rasterizer(); }
SPLAT_API void splat_rasterizer_destroy(void* r) { delete static_cast<Rasterizer*>(r); }

SPLAT_API int splat_forward(void* r, int n, const float* means, const float* log_scales, const float* quats, const float* opacities, const float* sh,
                            const float* camera, int sh_degree, const float* background, float* image) {
    return guarded([&] {
        GaussianParams g{n, means, log_scales, quats, opacities, sh};
        RasterSettings s;
        s.sh_degree = sh_degree;
        s.background = vec3(background[0], background[1], background[2]);
        static_cast<Rasterizer*>(r)->forward(g, camera_of(camera), s, image);
    });
}

SPLAT_API int splat_backward(void* r, int n, const float* means, const float* log_scales, const float* quats, const float* opacities, const float* sh,
                             const float* camera, int sh_degree, const float* background, const float* dimage, float* gmeans, float* glog_scales,
                             float* gquats, float* gopacities, float* gsh) {
    return guarded([&] {
        GaussianParams g{n, means, log_scales, quats, opacities, sh};
        GaussianGrads gr{gmeans, glog_scales, gquats, gopacities, gsh};
        RasterSettings s;
        s.sh_degree = sh_degree;
        s.background = vec3(background[0], background[1], background[2]);
        static_cast<Rasterizer*>(r)->backward(g, camera_of(camera), s, dimage, gr);
    });
}

// Copies the last forward pass's screen radii (int, n) and the last backward pass's 2D mean
// gradients (float, 2n) into caller-owned device memory.
SPLAT_API int splat_visibility(void* r, int n, int* radii, float* mean2d_grads) {
    return guarded([&] {
        auto* R = static_cast<Rasterizer*>(r);
        if (radii) SPLAT_CUDA_CHECK(cudaMemcpy(radii, R->radii(), size_t(n) * sizeof(int), cudaMemcpyDeviceToDevice));
        if (mean2d_grads && R->mean2d_grads())
            SPLAT_CUDA_CHECK(cudaMemcpy(mean2d_grads, R->mean2d_grads(), size_t(n) * 2 * sizeof(float), cudaMemcpyDeviceToDevice));
    });
}

SPLAT_API void* splat_loss_create() { return new PhotometricLoss(); }
SPLAT_API void splat_loss_destroy(void* l) { delete static_cast<PhotometricLoss*>(l); }

// out: l1, ssim, total (host). grad: dL/dx (device).
SPLAT_API int splat_loss(void* l, const float* x, const float* y, int width, int height, float lambda, float* grad, float* out) {
    return guarded([&] {
        auto* L = static_cast<PhotometricLoss*>(l);
        L->lambda = lambda;
        LossResult res = L->compute(x, y, width, height, grad, true);
        out[0] = res.l1;
        out[1] = res.ssim;
        out[2] = res.total;
    });
}

SPLAT_API float splat_psnr(const float* x, const float* y, int width, int height) { return PhotometricLoss::psnr(x, y, width, height); }

// --- datasets, initialization and PLY (host memory) ---

#include "data/dataset.h"
#include "io/init.h"
#include "io/ply.h"

SPLAT_API void* splat_dataset_load(const char* path, int downscale, int max_width, int test_every) {
    auto* ds = new Dataset();
    DatasetOptions o;
    o.downscale = downscale;
    o.max_width = max_width;
    o.test_every = test_every;
    std::string err;
    if (!load_dataset(path, o, *ds, err)) {
        g_error = err;
        delete ds;
        return nullptr;
    }
    return ds;
}

SPLAT_API void splat_dataset_destroy(void* d) { delete static_cast<Dataset*>(d); }

static const std::vector<View>& views_of(void* d, int split) {
    auto* ds = static_cast<Dataset*>(d);
    return split == 0 ? ds->train : ds->test;
}

SPLAT_API int splat_dataset_count(void* d, int split) { return int(views_of(d, split).size()); }
SPLAT_API float splat_dataset_extent(void* d) { return static_cast<Dataset*>(d)->extent; }
SPLAT_API int splat_dataset_num_points(void* d) { return int(static_cast<Dataset*>(d)->points.size()); }

// camera: 18 floats as in camera_of.
SPLAT_API void splat_dataset_camera(void* d, int split, int i, float* camera) {
    const View& v = views_of(d, split)[size_t(i)];
    const Camera& c = v.camera;
    for (int r = 0; r < 3; r++)
        for (int k = 0; k < 3; k++) camera[3 * r + k] = c.R.m[r][k];
    camera[9] = c.t.x;
    camera[10] = c.t.y;
    camera[11] = c.t.z;
    camera[12] = c.fx;
    camera[13] = c.fy;
    camera[14] = c.cx;
    camera[15] = c.cy;
    camera[16] = float(v.width);
    camera[17] = float(v.height);
}

// RGB bytes (height x width x 3).
SPLAT_API void splat_dataset_image(void* d, int split, int i, uint8_t* out) {
    const View& v = views_of(d, split)[size_t(i)];
    std::memcpy(out, v.rgb.data(), v.rgb.size());
}

// Initial Gaussians from the dataset's points: means (3n), log_scales (3n), quats (4n), opacities (n),
// sh (48n), host memory, n = splat_dataset_num_points.
SPLAT_API void splat_dataset_init(void* d, float* means, float* log_scales, float* quats, float* opacities, float* sh) {
    GaussiansT<float> g = init_from_points(static_cast<Dataset*>(d)->points);
    std::memcpy(means, g.means.data(), g.means.size() * 4);
    std::memcpy(log_scales, g.log_scales.data(), g.log_scales.size() * 4);
    std::memcpy(quats, g.quats.data(), g.quats.size() * 4);
    std::memcpy(opacities, g.opacities.data(), g.opacities.size() * 4);
    std::memcpy(sh, g.sh.data(), g.sh.size() * 4);
}

SPLAT_API int splat_write_ply(const char* path, int n, const float* means, const float* log_scales, const float* quats, const float* opacities,
                              const float* sh, int degree) {
    GaussiansT<float> g;
    g.count = n;
    g.means.assign(means, means + size_t(n) * 3);
    g.log_scales.assign(log_scales, log_scales + size_t(n) * 3);
    g.quats.assign(quats, quats + size_t(n) * 4);
    g.opacities.assign(opacities, opacities + size_t(n));
    g.sh.assign(sh, sh + size_t(n) * 48);
    std::string err;
    if (!write_ply(path, g, degree, err)) {
        g_error = err;
        return 1;
    }
    return 0;
}
