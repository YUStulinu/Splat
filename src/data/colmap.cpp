#include "data/colmap.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace splat::colmap {

namespace fs = std::filesystem;

int num_params(Model m) {
    switch (m) {
        case Model::SimplePinhole: return 3;
        case Model::Pinhole: return 4;
        case Model::SimpleRadial: return 4;
        case Model::Radial: return 5;
        case Model::OpenCV: return 8;
        case Model::OpenCVFisheye: return 8;
        case Model::FullOpenCV: return 12;
        case Model::FOV: return 5;
        case Model::SimpleRadialFisheye: return 4;
        case Model::RadialFisheye: return 5;
        case Model::ThinPrismFisheye: return 12;
        case Model::RadTanThinPrismFisheye: return 16;
    }
    return -1;
}

static const char* kNames[] = {"SIMPLE_PINHOLE", "PINHOLE",        "SIMPLE_RADIAL",         "RADIAL",         "OPENCV",
                               "OPENCV_FISHEYE", "FULL_OPENCV",    "FOV",                   "SIMPLE_RADIAL_FISHEYE",
                               "RADIAL_FISHEYE", "THIN_PRISM_FISHEYE", "RAD_TAN_THIN_PRISM_FISHEYE"};

const char* model_name(Model m) {
    int i = int(m);
    return i >= 0 && i < 12 ? kNames[i] : "UNKNOWN";
}

bool model_from_name(const std::string& name, Model& m) {
    for (int i = 0; i < 12; i++)
        if (name == kNames[i]) {
            m = Model(i);
            return true;
        }
    return false;
}

const Camera* Reconstruction::camera(int id) const {
    for (const Camera& c : cameras)
        if (c.id == id) return &c;
    return nullptr;
}

namespace {

// --- binary ---

struct Reader {
    std::ifstream in;
    bool ok = true;
    template <class T>
    T get() {
        T v{};
        in.read(reinterpret_cast<char*>(&v), sizeof(T));
        if (!in) ok = false;
        return v;
    }
    std::string get_string() {
        std::string s;
        char c;
        while (in.get(c) && c != '\0') s.push_back(c);
        if (!in) ok = false;
        return s;
    }
    void skip(size_t n) {
        in.seekg(std::streamoff(n), std::ios::cur);
        if (!in) ok = false;
    }
};

bool read_cameras_bin(const fs::path& p, Reconstruction& rec, std::string& error) {
    Reader r{std::ifstream(p, std::ios::binary)};
    if (!r.in) return error = "cannot open " + p.string(), false;
    uint64_t n = r.get<uint64_t>();
    for (uint64_t i = 0; i < n && r.ok; i++) {
        Camera c;
        c.id = r.get<int32_t>();
        int model = r.get<int32_t>();
        if (model < 0 || model > 11) return error = "unknown camera model " + std::to_string(model), false;
        c.model = Model(model);
        c.width = r.get<uint64_t>();
        c.height = r.get<uint64_t>();
        c.params.resize(size_t(num_params(c.model)));
        for (double& v : c.params) v = r.get<double>();
        rec.cameras.push_back(c);
    }
    if (!r.ok) return error = "truncated " + p.string(), false;
    return true;
}

bool read_images_bin(const fs::path& p, Reconstruction& rec, std::string& error) {
    Reader r{std::ifstream(p, std::ios::binary)};
    if (!r.in) return error = "cannot open " + p.string(), false;
    uint64_t n = r.get<uint64_t>();
    for (uint64_t i = 0; i < n && r.ok; i++) {
        Image im;
        im.id = r.get<int32_t>();
        for (double& v : im.qvec) v = r.get<double>();
        for (double& v : im.tvec) v = r.get<double>();
        im.camera_id = r.get<int32_t>();
        im.name = r.get_string();
        im.num_points2d = r.get<uint64_t>();
        r.skip(im.num_points2d * (8 + 8 + 8));  // x, y, point3D id
        rec.images.push_back(im);
    }
    if (!r.ok) return error = "truncated " + p.string(), false;
    return true;
}

bool read_points_bin(const fs::path& p, Reconstruction& rec, std::string& error) {
    Reader r{std::ifstream(p, std::ios::binary)};
    if (!r.in) return error = "cannot open " + p.string(), false;
    uint64_t n = r.get<uint64_t>();
    rec.points.reserve(size_t(n));
    for (uint64_t i = 0; i < n && r.ok; i++) {
        Point pt;
        pt.id = r.get<uint64_t>();
        for (double& v : pt.xyz) v = r.get<double>();
        for (uint8_t& v : pt.rgb) v = r.get<uint8_t>();
        pt.error = r.get<double>();
        pt.track_length = r.get<uint64_t>();
        r.skip(pt.track_length * 8);  // image id, point2D index
        rec.points.push_back(pt);
    }
    if (!r.ok) return error = "truncated " + p.string(), false;
    return true;
}

// --- text ---

bool next_data_line(std::ifstream& in, std::string& line) {
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t s = line.find_first_not_of(" \t");
        if (s == std::string::npos || line[s] == '#') continue;
        return true;
    }
    return false;
}

bool read_cameras_txt(const fs::path& p, Reconstruction& rec, std::string& error) {
    std::ifstream in(p);
    if (!in) return error = "cannot open " + p.string(), false;
    std::string line;
    while (next_data_line(in, line)) {
        std::istringstream ss(line);
        Camera c;
        std::string model;
        ss >> c.id >> model >> c.width >> c.height;
        if (!model_from_name(model, c.model)) return error = "unknown camera model " + model, false;
        c.params.resize(size_t(num_params(c.model)));
        for (double& v : c.params) ss >> v;
        if (!ss) return error = "bad camera line: " + line, false;
        rec.cameras.push_back(c);
    }
    return true;
}

bool read_images_txt(const fs::path& p, Reconstruction& rec, std::string& error) {
    std::ifstream in(p);
    if (!in) return error = "cannot open " + p.string(), false;
    std::string line;
    while (next_data_line(in, line)) {
        std::istringstream ss(line);
        Image im;
        ss >> im.id;
        for (double& v : im.qvec) ss >> v;
        for (double& v : im.tvec) ss >> v;
        ss >> im.camera_id;
        // The name may contain spaces: it is the rest of the line.
        std::getline(ss >> std::ws, im.name);
        if (!ss && im.name.empty()) return error = "bad image line: " + line, false;
        // The next line lists the 2D points (possibly empty).
        std::string points;
        std::getline(in, points);
        std::istringstream ps(points);
        double x, y;
        long long id;
        while (ps >> x >> y >> id) im.num_points2d++;
        rec.images.push_back(im);
    }
    return true;
}

bool read_points_txt(const fs::path& p, Reconstruction& rec, std::string& error) {
    std::ifstream in(p);
    if (!in) return error = "cannot open " + p.string(), false;
    std::string line;
    while (next_data_line(in, line)) {
        std::istringstream ss(line);
        Point pt;
        int rgb[3];
        ss >> pt.id >> pt.xyz[0] >> pt.xyz[1] >> pt.xyz[2] >> rgb[0] >> rgb[1] >> rgb[2] >> pt.error;
        if (!ss) return error = "bad point line: " + line, false;
        for (int k = 0; k < 3; k++) pt.rgb[k] = uint8_t(rgb[k]);
        long long a, b;
        while (ss >> a >> b) pt.track_length++;
        rec.points.push_back(pt);
    }
    return true;
}

template <class T>
void put(std::ofstream& o, T v) {
    o.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

}  // namespace

bool read_model(const std::string& dir_str, Reconstruction& rec, std::string& error) {
    fs::path dir = fs::path(dir_str);
    rec = Reconstruction();
    bool ok;
    if (fs::exists(dir / "cameras.bin")) {
        ok = read_cameras_bin(dir / "cameras.bin", rec, error) && read_images_bin(dir / "images.bin", rec, error) &&
             read_points_bin(dir / "points3D.bin", rec, error);
    } else if (fs::exists(dir / "cameras.txt")) {
        ok = read_cameras_txt(dir / "cameras.txt", rec, error) && read_images_txt(dir / "images.txt", rec, error) &&
             read_points_txt(dir / "points3D.txt", rec, error);
    } else {
        error = "no COLMAP model (cameras.bin or cameras.txt) in " + dir.string();
        return false;
    }
    if (!ok) return false;
    for (const Image& im : rec.images)
        if (!rec.camera(im.camera_id)) {
            error = "image " + im.name + " refers to a missing camera";
            return false;
        }
    return true;
}

bool write_model_binary(const std::string& dir_str, const Reconstruction& rec, std::string& error) {
    fs::path dir(dir_str);
    fs::create_directories(dir);
    std::ofstream c(dir / "cameras.bin", std::ios::binary), im(dir / "images.bin", std::ios::binary), pt(dir / "points3D.bin", std::ios::binary);
    if (!c || !im || !pt) return error = "cannot write to " + dir.string(), false;
    put<uint64_t>(c, rec.cameras.size());
    for (const Camera& cam : rec.cameras) {
        put<int32_t>(c, cam.id);
        put<int32_t>(c, int(cam.model));
        put<uint64_t>(c, cam.width);
        put<uint64_t>(c, cam.height);
        for (double v : cam.params) put<double>(c, v);
    }
    put<uint64_t>(im, rec.images.size());
    for (const Image& m : rec.images) {
        put<int32_t>(im, m.id);
        for (double v : m.qvec) put<double>(im, v);
        for (double v : m.tvec) put<double>(im, v);
        put<int32_t>(im, m.camera_id);
        im.write(m.name.c_str(), std::streamsize(m.name.size() + 1));
        put<uint64_t>(im, 0);
    }
    put<uint64_t>(pt, rec.points.size());
    for (const Point& p : rec.points) {
        put<uint64_t>(pt, p.id);
        for (double v : p.xyz) put<double>(pt, v);
        for (uint8_t v : p.rgb) put<uint8_t>(pt, v);
        put<double>(pt, p.error);
        put<uint64_t>(pt, 0);
    }
    return true;
}

bool write_model_text(const std::string& dir_str, const Reconstruction& rec, std::string& error) {
    fs::path dir(dir_str);
    fs::create_directories(dir);
    std::ofstream c(dir / "cameras.txt"), im(dir / "images.txt"), pt(dir / "points3D.txt");
    if (!c || !im || !pt) return error = "cannot write to " + dir.string(), false;
    c.precision(17);
    im.precision(17);
    pt.precision(17);
    c << "# Camera list with one line of data per camera:\n";
    for (const Camera& cam : rec.cameras) {
        c << cam.id << " " << model_name(cam.model) << " " << cam.width << " " << cam.height;
        for (double v : cam.params) c << " " << v;
        c << "\n";
    }
    im << "# Image list with two lines of data per image:\n";
    for (const Image& m : rec.images) {
        im << m.id;
        for (double v : m.qvec) im << " " << v;
        for (double v : m.tvec) im << " " << v;
        im << " " << m.camera_id << " " << m.name << "\n\n";
    }
    pt << "# 3D point list with one line of data per point:\n";
    for (const Point& p : rec.points)
        pt << p.id << " " << p.xyz[0] << " " << p.xyz[1] << " " << p.xyz[2] << " " << int(p.rgb[0]) << " " << int(p.rgb[1]) << " " << int(p.rgb[2]) << " "
           << p.error << "\n";
    return true;
}

}  // namespace splat::colmap
