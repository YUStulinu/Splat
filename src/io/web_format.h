// A compact file for the web viewer (.splatw), about a quarter of the PLY:
//
//   header (64 bytes): "SPLATW01", uint32 count, uint32 sh degree, float log-scale range [lo, hi],
//                      float DC range [lo, hi], float higher-order SH range [-r, r], 28 reserved bytes
//   positions      count x 3 float32
//   scales         count x 3 uint8     log scale, quantized over [lo, hi]
//   rotations      count x 4 uint8     normalized quaternion (w, x, y, z), w >= 0, mapped from [-1, 1]
//   colors         count x 4 uint8     SH DC coefficients quantized over [lo, hi], then opacity (sigmoid)
//   sh             count x 3 x (n-1) uint8   higher-order coefficients, channel-major per Gaussian
//
// The arrays are separate so the viewer can hand them to the GPU as they are.
#pragma once

#include <string>

#include "raster/reference.h"

namespace splat {

bool write_web(const std::string& path, const GaussiansT<float>& g, int model_degree, int max_degree, std::string& error);
bool read_web(const std::string& path, GaussiansT<float>& g, int& degree, std::string& error);

}  // namespace splat
