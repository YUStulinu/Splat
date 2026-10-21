// A training set: posed images (from a COLMAP reconstruction) and the sparse points that seed the
// Gaussians.
#pragma once

#include <string>
#include <vector>

#include "raster/gaussian.h"

namespace splat {

struct View {
    std::string name;
    Camera camera;
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;  // height * width * 3, row 0 at the top
};

struct SeedPoint {
    vec3 position;
    vec3 color;  // linear 0..1 (the stored sRGB bytes / 255, as the reference implementation does)
};

struct DatasetOptions {
    std::string images = "images";  // image folder, relative to the dataset root
    std::string sparse = "";        // model folder; default: sparse/0, else sparse
    int downscale = 1;              // integer factor; uses images_<factor> if it exists
    int max_width = 1600;           // larger images are resized to this width (0: never)
    int test_every = 0;             // every n-th image (sorted by name) is held out for evaluation; 0: none
    int threads = 0;
};

struct Dataset {
    std::vector<View> train, test;
    std::vector<SeedPoint> points;
    vec3 center;          // mean of the camera centers
    float extent = 1.0f;  // 1.1 x the largest distance of a camera from the center (scales the learning rates)

    size_t bytes() const;
};

bool load_dataset(const std::string& root, const DatasetOptions& opt, Dataset& ds, std::string& error);

// The camera of a COLMAP pose: qvec (w, x, y, z) and tvec map world to camera.
Camera camera_from_pose(const double qvec[4], const double tvec[3], double fx, double fy, double cx, double cy, int width, int height);

}  // namespace splat
