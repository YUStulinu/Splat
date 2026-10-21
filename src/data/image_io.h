// 8-bit RGB images: loading (PNG, JPEG, ... through stb_image), resizing and writing PNG.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace splat {

struct Image8 {
    int width = 0, height = 0;
    std::vector<uint8_t> data;  // RGB, row-major, top row first
};

bool load_image(const std::string& path, Image8& out, std::string& error);
Image8 resize_image(const Image8& in, int width, int height);
bool save_png(const std::string& path, int width, int height, const uint8_t* rgb);
// Saves a planar float image (3 planes, values clamped to [0, 1]).
bool save_png_planar(const std::string& path, int width, int height, const float* chw);

}  // namespace splat
