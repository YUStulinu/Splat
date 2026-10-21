#include "data/dataset.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <thread>

#include "data/colmap.h"
#include "data/image_io.h"

namespace splat {

namespace fs = std::filesystem;

size_t Dataset::bytes() const {
    size_t b = 0;
    for (const View& v : train) b += v.rgb.size();
    for (const View& v : test) b += v.rgb.size();
    return b;
}

Camera camera_from_pose(const double qvec[4], const double tvec[3], double fx, double fy, double cx, double cy, int width, int height) {
    Mat3<double> R = quat_to_rot(Vec4<double>(qvec[0], qvec[1], qvec[2], qvec[3]));
    Vec3<double> t(tvec[0], tvec[1], tvec[2]);
    CameraT<double> c;
    c.R = R;
    c.t = t;
    c.fx = fx;
    c.fy = fy;
    c.cx = cx;
    c.cy = cy;
    c.width = width;
    c.height = height;
    c.center = -(R.tmul(t));
    return cast_camera<float>(c);
}

bool load_dataset(const std::string& root_str, const DatasetOptions& opt, Dataset& ds, std::string& error) {
    fs::path root(root_str);
    fs::path sparse = opt.sparse.empty() ? (fs::exists(root / "sparse" / "0") ? root / "sparse" / "0" : root / "sparse") : root / opt.sparse;
    colmap::Reconstruction rec;
    if (!colmap::read_model(sparse.string(), rec, error)) return false;
    if (rec.images.empty()) return error = "the reconstruction has no images", false;

    // Prefer pre-downscaled images (images_2, images_4, ...) as in the Mip-NeRF 360 layout.
    fs::path image_dir = root / opt.images;
    int factor = std::max(1, opt.downscale);
    bool prescaled = false;
    if (factor > 1 && fs::exists(root / (opt.images + "_" + std::to_string(factor)))) {
        image_dir = root / (opt.images + "_" + std::to_string(factor));
        prescaled = true;
    }

    std::vector<colmap::Image> images = rec.images;
    std::sort(images.begin(), images.end(), [](const colmap::Image& a, const colmap::Image& b) { return a.name < b.name; });
    std::vector<View> views(images.size());
    std::vector<std::string> errors(images.size());
    std::atomic<size_t> next{0};
    auto work = [&] {
        while (true) {
            size_t i = next.fetch_add(1);
            if (i >= images.size()) break;
            const colmap::Image& im = images[i];
            const colmap::Camera& cam = *rec.camera(im.camera_id);
            if (!cam.is_pinhole()) {
                errors[i] = std::string("camera model ") + colmap::model_name(cam.model) +
                            " is not a pinhole model: undistort the images first (colmap image_undistorter)";
                continue;
            }
            Image8 img;
            std::string err;
            if (!load_image(fs::path(image_dir / im.name).string(), img, err)) {
                errors[i] = err;
                continue;
            }
            // Target size: the downscale factor (unless the folder is already downscaled), then the
            // maximum width.
            int w = img.width, h = img.height;
            if (!prescaled && factor > 1) {
                w = (img.width + factor / 2) / factor;
                h = (img.height + factor / 2) / factor;
            }
            if (opt.max_width > 0 && w > opt.max_width) {
                h = int(double(h) * opt.max_width / w + 0.5);
                w = opt.max_width;
            }
            if (w != img.width || h != img.height) img = resize_image(img, w, h);
            // Intrinsics scale with the image (the reconstruction refers to the original size).
            double sx = double(w) / double(cam.width), sy = double(h) / double(cam.height);
            View& v = views[i];
            v.name = im.name;
            v.width = w;
            v.height = h;
            v.camera = camera_from_pose(im.qvec, im.tvec, cam.fx() * sx, cam.fy() * sy, cam.cx() * sx, cam.cy() * sy, w, h);
            v.rgb = std::move(img.data);
        }
    };
    int n = opt.threads > 0 ? opt.threads : int(std::max(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (int t = 0; t < n; t++) pool.emplace_back(work);
    for (auto& t : pool) t.join();
    for (const std::string& e : errors)
        if (!e.empty()) return error = e, false;

    ds = Dataset();
    for (size_t i = 0; i < views.size(); i++) {
        if (opt.test_every > 0 && i % size_t(opt.test_every) == 0) ds.test.push_back(std::move(views[i]));
        else ds.train.push_back(std::move(views[i]));
    }
    // Normalization radius from the training cameras.
    vec3 c(0, 0, 0);
    for (const View& v : ds.train) c += v.camera.center;
    c = c * (1.0f / float(ds.train.size()));
    float r = 0;
    for (const View& v : ds.train) r = std::max(r, length(v.camera.center - c));
    ds.center = c;
    ds.extent = std::max(r * 1.1f, 1e-3f);
    ds.points.reserve(rec.points.size());
    for (const colmap::Point& p : rec.points)
        ds.points.push_back({vec3(float(p.xyz[0]), float(p.xyz[1]), float(p.xyz[2])), vec3(p.rgb[0] / 255.0f, p.rgb[1] / 255.0f, p.rgb[2] / 255.0f)});
    return true;
}

}  // namespace splat
