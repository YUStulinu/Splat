// Random test scenes: a camera and a handful of Gaussians in front of it.
#pragma once

#include <cmath>
#include <random>

#include "raster/reference.h"

namespace splat::test {

template <class T>
CameraT<T> make_camera(int width, int height, T f, Vec3<T> eye, Vec3<T> target) {
    // Camera axes: z towards the target, x right, y down (COLMAP convention).
    Vec3<T> z = target - eye;
    z = z * (T(1) / length(z));
    Vec3<T> up(0, -1, 0);
    Vec3<T> x = cross(up, z);
    x = x * (T(-1) / length(x));
    Vec3<T> y = cross(z, x);
    CameraT<T> c;
    for (int j = 0; j < 3; j++) {
        c.R.m[0][j] = x[j];
        c.R.m[1][j] = y[j];
        c.R.m[2][j] = z[j];
    }
    c.t = -(c.R * eye);
    c.fx = c.fy = f;
    c.cx = T(width) * T(0.5) + T(0.37);  // off-center principal point
    c.cy = T(height) * T(0.5) - T(0.21);
    c.width = width;
    c.height = height;
    c.center = eye;
    return c;
}

template <class T>
GaussiansT<T> random_gaussians(int n, uint32_t seed, T spread = T(1)) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0, 1);
    GaussiansT<T> g;
    g.resize(n);
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < 3; k++) {
            g.means[3 * i + k] = T((u(rng) * 2 - 1) * spread);
            g.log_scales[3 * i + k] = T(std::log(0.04 + 0.25 * u(rng)));
        }
        for (int k = 0; k < 4; k++) g.quats[4 * i + k] = T(u(rng) * 2 - 1);
        g.opacities[size_t(i)] = T(u(rng) * 4 - 1.5);
        for (int k = 0; k < 48; k++) g.sh[size_t(i) * 48 + k] = T(k < 3 ? u(rng) * 1.5 - 0.3 : (u(rng) - 0.5) * 0.4);
    }
    return g;
}

}  // namespace splat::test
