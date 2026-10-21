// Reading (and writing, for tests) COLMAP sparse reconstructions: cameras, registered images with their
// poses, and the 3D points, in COLMAP's binary (.bin) or text (.txt) format.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace splat::colmap {

// The camera models of COLMAP (src/colmap/sensor/models.h); Gaussian splatting needs undistorted
// pinhole images, so only the first two are accepted for training (run `colmap image_undistorter`).
enum class Model : int {
    SimplePinhole = 0,
    Pinhole = 1,
    SimpleRadial = 2,
    Radial = 3,
    OpenCV = 4,
    OpenCVFisheye = 5,
    FullOpenCV = 6,
    FOV = 7,
    SimpleRadialFisheye = 8,
    RadialFisheye = 9,
    ThinPrismFisheye = 10,
    RadTanThinPrismFisheye = 11,
};

int num_params(Model m);
const char* model_name(Model m);
bool model_from_name(const std::string& name, Model& m);

struct Camera {
    int id = 0;
    Model model = Model::Pinhole;
    uint64_t width = 0, height = 0;
    std::vector<double> params;
    // Pinhole intrinsics (for the pinhole models).
    double fx() const { return params[0]; }
    double fy() const { return model == Model::SimplePinhole ? params[0] : params[1]; }
    double cx() const { return model == Model::SimplePinhole ? params[1] : params[2]; }
    double cy() const { return model == Model::SimplePinhole ? params[2] : params[3]; }
    bool is_pinhole() const { return model == Model::SimplePinhole || model == Model::Pinhole; }
};

struct Image {
    int id = 0;
    double qvec[4] = {1, 0, 0, 0};  // world-to-camera rotation (w, x, y, z)
    double tvec[3] = {0, 0, 0};     // world-to-camera translation
    int camera_id = 0;
    std::string name;
    size_t num_points2d = 0;
};

struct Point {
    uint64_t id = 0;
    double xyz[3] = {0, 0, 0};
    uint8_t rgb[3] = {0, 0, 0};
    double error = 0;
    size_t track_length = 0;
};

struct Reconstruction {
    std::vector<Camera> cameras;
    std::vector<Image> images;
    std::vector<Point> points;

    const Camera* camera(int id) const;
};

// Reads cameras, images and points3D from a model directory (e.g. sparse/0), binary if present,
// otherwise text. Returns false with a message on failure.
bool read_model(const std::string& dir, Reconstruction& rec, std::string& error);
bool write_model_binary(const std::string& dir, const Reconstruction& rec, std::string& error);
bool write_model_text(const std::string& dir, const Reconstruction& rec, std::string& error);

}  // namespace splat::colmap
