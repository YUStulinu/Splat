#include "io/web_format.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace splat {

namespace {

struct Header {
    char magic[8];
    uint32_t count;
    uint32_t degree;
    float scale_lo, scale_hi;
    float dc_lo, dc_hi;
    float sh_range;
    uint8_t reserved[28];
};
static_assert(sizeof(Header) == 64, "header layout");

uint8_t quantize(float v, float lo, float hi) {
    float t = (v - lo) / std::max(hi - lo, 1e-12f);
    return uint8_t(std::clamp(std::lround(t * 255.0f), 0L, 255L));
}
float dequantize(uint8_t q, float lo, float hi) { return lo + (hi - lo) * float(q) / 255.0f; }

// A robust range: the given quantile of |values| (outliers are clipped, not allowed to blow up the
// quantization step for everyone else).
float quantile_abs(std::vector<float> v, double q) {
    if (v.empty()) return 1.0f;
    for (float& x : v) x = std::fabs(x);
    size_t k = std::min(v.size() - 1, size_t(q * double(v.size())));
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(k), v.end());
    return std::max(v[k], 1e-6f);
}

}  // namespace

bool write_web(const std::string& path, const GaussiansT<float>& g, int model_degree, int max_degree, std::string& error) {
    int degree = std::min(model_degree, max_degree);
    int rest = sh_count(degree) - 1;
    size_t n = size_t(g.count);
    Header h{};
    std::memcpy(h.magic, "SPLATW01", 8);
    h.count = uint32_t(n);
    h.degree = uint32_t(degree);
    h.scale_lo = 1e30f;
    h.scale_hi = -1e30f;
    for (float v : g.log_scales) h.scale_lo = std::min(h.scale_lo, v), h.scale_hi = std::max(h.scale_hi, v);
    std::vector<float> dc, sh;
    dc.reserve(n * 3);
    for (size_t i = 0; i < n; i++)
        for (int c = 0; c < 3; c++) dc.push_back(g.sh[i * 48 + size_t(c)]);
    h.dc_hi = quantile_abs(dc, 0.999);
    h.dc_lo = -h.dc_hi;
    for (size_t i = 0; i < n; i++)
        for (int k = 3; k < 3 * (rest + 1); k++) sh.push_back(g.sh[i * 48 + size_t(k)]);
    h.sh_range = quantile_abs(sh, 0.999);
    if (n == 0) h.scale_lo = h.scale_hi = 0;

    std::ofstream o(path, std::ios::binary);
    if (!o) return error = "cannot write " + path, false;
    o.write(reinterpret_cast<const char*>(&h), sizeof(h));
    o.write(reinterpret_cast<const char*>(g.means.data()), std::streamsize(n * 3 * sizeof(float)));
    std::vector<uint8_t> buf(n * 3);
    for (size_t i = 0; i < n * 3; i++) buf[i] = quantize(g.log_scales[i], h.scale_lo, h.scale_hi);
    o.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    buf.assign(n * 4, 0);
    for (size_t i = 0; i < n; i++) {
        float q[4] = {g.quats[4 * i], g.quats[4 * i + 1], g.quats[4 * i + 2], g.quats[4 * i + 3]};
        float len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        float sgn = q[0] < 0 ? -1.0f : 1.0f;  // q and -q are the same rotation
        for (int k = 0; k < 4; k++) buf[4 * i + size_t(k)] = quantize(sgn * q[k] / std::max(len, 1e-12f), -1, 1);
    }
    o.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    for (size_t i = 0; i < n; i++) {
        for (int c = 0; c < 3; c++) buf[4 * i + size_t(c)] = quantize(g.sh[i * 48 + size_t(c)], h.dc_lo, h.dc_hi);
        buf[4 * i + 3] = quantize(1.0f / (1.0f + std::exp(-g.opacities[i])), 0, 1);
    }
    o.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    buf.assign(n * size_t(3 * rest), 0);
    for (size_t i = 0; i < n; i++)
        for (int c = 0; c < 3; c++)
            for (int k = 1; k <= rest; k++)
                buf[i * size_t(3 * rest) + size_t(c * rest + k - 1)] = quantize(g.sh[i * 48 + size_t(3 * k + c)], -h.sh_range, h.sh_range);
    o.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    if (!o) return error = "write failed: " + path, false;
    return true;
}

bool read_web(const std::string& path, GaussiansT<float>& g, int& degree, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return error = "cannot open " + path, false;
    Header h{};
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in || std::memcmp(h.magic, "SPLATW01", 8) != 0) return error = path + " is not a .splatw file", false;
    size_t n = h.count;
    degree = int(h.degree);
    int rest = sh_count(degree) - 1;
    g.resize(int(n));
    in.read(reinterpret_cast<char*>(g.means.data()), std::streamsize(n * 3 * sizeof(float)));
    std::vector<uint8_t> buf(n * 3);
    in.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
    for (size_t i = 0; i < n * 3; i++) g.log_scales[i] = dequantize(buf[i], h.scale_lo, h.scale_hi);
    buf.resize(n * 4);
    in.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
    for (size_t i = 0; i < n * 4; i++) g.quats[i] = dequantize(buf[i], -1, 1);
    in.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
    for (size_t i = 0; i < n; i++) {
        for (int c = 0; c < 3; c++) g.sh[i * 48 + size_t(c)] = dequantize(buf[4 * i + size_t(c)], h.dc_lo, h.dc_hi);
        float op = std::clamp(dequantize(buf[4 * i + 3], 0, 1), 1e-4f, 1 - 1e-4f);
        g.opacities[i] = std::log(op / (1 - op));
    }
    buf.resize(n * size_t(3 * rest));
    in.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
    for (size_t i = 0; i < n; i++)
        for (int c = 0; c < 3; c++)
            for (int k = 1; k <= rest; k++) g.sh[i * 48 + size_t(3 * k + c)] = dequantize(buf[i * size_t(3 * rest) + size_t(c * rest + k - 1)], -h.sh_range, h.sh_range);
    if (!in) return error = path + " is truncated", false;
    return true;
}

}  // namespace splat
