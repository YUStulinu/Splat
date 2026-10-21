#include "io/ply.h"

#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

namespace splat {

bool write_ply(const std::string& path, const GaussiansT<float>& g, int sh_degree, std::string& error) {
    std::ofstream o(path, std::ios::binary);
    if (!o) return error = "cannot write " + path, false;
    int rest = sh_count(sh_degree) - 1;
    o << "ply\nformat binary_little_endian 1.0\nelement vertex " << g.count << "\n";
    for (const char* n : {"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"}) o << "property float " << n << "\n";
    for (int i = 0; i < 3 * rest; i++) o << "property float f_rest_" << i << "\n";
    o << "property float opacity\n";
    for (int i = 0; i < 3; i++) o << "property float scale_" << i << "\n";
    for (int i = 0; i < 4; i++) o << "property float rot_" << i << "\n";
    o << "end_header\n";
    std::vector<float> row(size_t(9 + 3 * rest + 1 + 3 + 4));
    for (int i = 0; i < g.count; i++) {
        size_t k = 0;
        for (int j = 0; j < 3; j++) row[k++] = g.means[size_t(3 * i + j)];
        for (int j = 0; j < 3; j++) row[k++] = 0.0f;
        const float* sh = &g.sh[size_t(i) * 48];
        for (int c = 0; c < 3; c++) row[k++] = sh[c];
        for (int c = 0; c < 3; c++)
            for (int j = 1; j <= rest; j++) row[k++] = sh[3 * j + c];
        row[k++] = g.opacities[size_t(i)];
        for (int j = 0; j < 3; j++) row[k++] = g.log_scales[size_t(3 * i + j)];
        for (int j = 0; j < 4; j++) row[k++] = g.quats[size_t(4 * i + j)];
        o.write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size() * sizeof(float)));
    }
    if (!o) return error = "write failed: " + path, false;
    return true;
}

bool read_ply(const std::string& path, GaussiansT<float>& g, int& sh_degree, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return error = "cannot open " + path, false;
    std::string line;
    std::getline(in, line);
    if (line.rfind("ply", 0) != 0) return error = path + " is not a PLY file", false;
    size_t count = 0;
    bool in_vertex = false, binary = false;
    std::vector<std::pair<std::string, int>> props;  // name, size in bytes
    std::map<std::string, int> sizes = {{"float", 4}, {"float32", 4}, {"double", 8}, {"uchar", 1}, {"uint8", 1}, {"char", 1}, {"int", 4},
                                        {"uint", 4}, {"short", 2}, {"ushort", 2}, {"int32", 4}, {"uint32", 4}};
    std::vector<std::string> types;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ss(line);
        std::string w;
        ss >> w;
        if (w == "format") {
            std::string f;
            ss >> f;
            binary = f == "binary_little_endian";
        } else if (w == "element") {
            std::string name;
            ss >> name;
            in_vertex = name == "vertex";
            if (in_vertex) ss >> count;
        } else if (w == "property" && in_vertex) {
            std::string type, name;
            ss >> type >> name;
            if (!sizes.count(type)) return error = "unsupported PLY property type " + type, false;
            props.push_back({name, sizes[type]});
            types.push_back(type);
        } else if (w == "end_header") {
            break;
        }
    }
    if (!binary) return error = path + ": only binary little-endian PLY files are supported", false;
    std::map<std::string, size_t> offset;
    size_t stride = 0;
    for (size_t i = 0; i < props.size(); i++) {
        offset[props[i].first] = stride;
        stride += size_t(props[i].second);
        if (props[i].second != 4 && props[i].first.rfind("f_", 0) == 0) return error = "SH properties must be float", false;
    }
    for (const char* n : {"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"})
        if (!offset.count(n)) return error = std::string(path) + ": missing property " + n + " (not a Gaussian splat PLY?)", false;
    int rest = 0;
    while (offset.count("f_rest_" + std::to_string(rest))) rest++;
    rest /= 3;
    sh_degree = rest >= 15 ? 3 : rest >= 8 ? 2 : rest >= 3 ? 1 : 0;
    int used = sh_count(sh_degree) - 1;
    std::vector<char> data(count * stride);
    in.read(data.data(), std::streamsize(data.size()));
    if (!in) return error = path + " is truncated", false;
    g.resize(int(count));
    // Byte offsets of the 59 destination values, resolved once.
    std::vector<size_t> dc(3), rest_off(size_t(3 * used)), sc(3), rot(4);
    for (int c = 0; c < 3; c++) dc[size_t(c)] = offset["f_dc_" + std::to_string(c)];
    for (int c = 0; c < 3; c++)
        for (int j = 1; j <= used; j++) rest_off[size_t(c * used + j - 1)] = offset["f_rest_" + std::to_string(c * rest + j - 1)];
    for (int j = 0; j < 3; j++) sc[size_t(j)] = offset["scale_" + std::to_string(j)];
    for (int j = 0; j < 4; j++) rot[size_t(j)] = offset["rot_" + std::to_string(j)];
    size_t ox = offset["x"], oy = offset["y"], oz = offset["z"], oo = offset["opacity"];
    for (size_t i = 0; i < count; i++) {
        const char* row = data.data() + i * stride;
        auto f = [&](size_t off) {
            float v;
            std::memcpy(&v, row + off, 4);
            return v;
        };
        g.means[3 * i] = f(ox);
        g.means[3 * i + 1] = f(oy);
        g.means[3 * i + 2] = f(oz);
        float* sh = &g.sh[i * 48];
        for (int c = 0; c < 3; c++) sh[c] = f(dc[size_t(c)]);
        for (int c = 0; c < 3; c++)
            for (int j = 1; j <= used; j++) sh[3 * j + c] = f(rest_off[size_t(c * used + j - 1)]);
        g.opacities[i] = f(oo);
        for (int j = 0; j < 3; j++) g.log_scales[3 * i + size_t(j)] = f(sc[size_t(j)]);
        for (int j = 0; j < 4; j++) g.quats[4 * i + size_t(j)] = f(rot[size_t(j)]);
    }
    return true;
}

}  // namespace splat
