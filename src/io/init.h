// Initial Gaussians from the sparse SfM points (as in the reference implementation): one isotropic
// Gaussian per point, with the point's color as the SH DC term, opacity 0.1, and a scale equal to the
// root mean squared distance to its three nearest neighbors.
#pragma once

#include <vector>

#include "data/dataset.h"
#include "raster/reference.h"

namespace splat {

GaussiansT<float> init_from_points(const std::vector<SeedPoint>& points);
// Random points in a cube around the cameras (when there is no point cloud).
std::vector<SeedPoint> random_points(int n, vec3 center, float half_size, uint32_t seed);

// Mean squared distance of each point to its k nearest neighbors (uniform-grid search).
std::vector<float> knn_mean_sq_dist(const std::vector<vec3>& p, int k);

}  // namespace splat
