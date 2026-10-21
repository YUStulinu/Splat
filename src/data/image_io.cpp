#include "data/image_io.h"

#include <algorithm>
#include <cmath>

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_GIF
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace splat {

bool load_image(const std::string& path, Image8& out, std::string& error) {
    int w, h, n;
    unsigned char* px = stbi_load(path.c_str(), &w, &h, &n, 3);
    if (!px) {
        error = path + ": " + (stbi_failure_reason() ? stbi_failure_reason() : "cannot read");
        return false;
    }
    out.width = w;
    out.height = h;
    out.data.assign(px, px + size_t(w) * h * 3);
    stbi_image_free(px);
    return true;
}

Image8 resize_image(const Image8& in, int width, int height) {
    Image8 out;
    out.width = width;
    out.height = height;
    out.data.resize(size_t(width) * height * 3);
    // Resampled in sRGB space, like the reference implementation's PIL resize.
    stbir_resize_uint8_linear(in.data.data(), in.width, in.height, 0, out.data.data(), width, height, 0, STBIR_RGB);
    return out;
}

bool save_png(const std::string& path, int width, int height, const uint8_t* rgb) {
    return stbi_write_png(path.c_str(), width, height, 3, rgb, width * 3) != 0;
}

bool save_png_planar(const std::string& path, int width, int height, const float* chw) {
    std::vector<uint8_t> rgb(size_t(width) * height * 3);
    size_t plane = size_t(width) * height;
    for (size_t i = 0; i < plane; i++)
        for (int c = 0; c < 3; c++) rgb[i * 3 + size_t(c)] = uint8_t(std::clamp(chw[size_t(c) * plane + i], 0.0f, 1.0f) * 255.0f + 0.5f);
    return save_png(path, width, height, rgb.data());
}

}  // namespace splat
