// Gaussians in the PLY layout of the reference implementation (Kerbl et al.), which every 3DGS viewer
// and tool reads:
//   x y z  nx ny nz  f_dc_0..2  f_rest_0..44  opacity  scale_0..2  rot_0..3
// f_rest is channel-major (the 15 higher-order coefficients of red, then green, then blue); opacity is
// the logit, scales are logs, rot is the unnormalized quaternion (w, x, y, z).
#pragma once

#include <string>

#include "raster/reference.h"

namespace splat {

bool write_ply(const std::string& path, const GaussiansT<float>& g, int sh_degree, std::string& error);
// Reads any binary little-endian PLY with these properties (fewer f_rest for lower SH degrees).
bool read_ply(const std::string& path, GaussiansT<float>& g, int& sh_degree, std::string& error);

}  // namespace splat
