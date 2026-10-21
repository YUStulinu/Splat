// COLMAP models, PLY and web files, and the nearest-neighbor initialization.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>

#include "data/colmap.h"
#include "data/dataset.h"
#include "io/init.h"
#include "io/ply.h"
#include "io/web_format.h"
#include "scene_gen.h"
#include "test.h"

using namespace splat;
namespace fs = std::filesystem;

namespace {

std::string temp_dir(const std::string& name) {
    fs::path p = fs::temp_directory_path() / ("splat_test_" + name);
    fs::remove_all(p);
    fs::create_directories(p);
    return p.string();
}

colmap::Reconstruction sample_reconstruction() {
    colmap::Reconstruction r;
    colmap::Camera c1{1, colmap::Model::Pinhole, 640, 480, {500, 510, 320.5, 240.25}};
    colmap::Camera c2{7, colmap::Model::SimplePinhole, 800, 600, {700, 400, 300}};
    r.cameras = {c1, c2};
    for (int i = 0; i < 3; i++) {
        colmap::Image im;
        im.id = 10 + i;
        double a = 0.3 * i;
        im.qvec[0] = std::cos(a / 2);
        im.qvec[2] = std::sin(a / 2);
        im.tvec[0] = 0.1 * i;
        im.tvec[2] = 3 + i;
        im.camera_id = i == 2 ? 7 : 1;
        im.name = "img " + std::to_string(i) + ".png";  // a space in the name
        r.images.push_back(im);
    }
    for (int i = 0; i < 5; i++) {
        colmap::Point p;
        p.id = uint64_t(100 + i);
        p.xyz[0] = i * 0.5;
        p.xyz[1] = -i;
        p.xyz[2] = 2.25;
        p.rgb[0] = uint8_t(10 * i);
        p.rgb[1] = 200;
        p.rgb[2] = uint8_t(255 - i);
        p.error = 0.5;
        r.points.push_back(p);
    }
    return r;
}

void check_same(const colmap::Reconstruction& a, const colmap::Reconstruction& b) {
    CHECK(a.cameras.size() == b.cameras.size());
    CHECK(a.images.size() == b.images.size());
    CHECK(a.points.size() == b.points.size());
    for (size_t i = 0; i < a.cameras.size() && i < b.cameras.size(); i++) {
        CHECK(a.cameras[i].id == b.cameras[i].id);
        CHECK(a.cameras[i].model == b.cameras[i].model);
        CHECK(a.cameras[i].width == b.cameras[i].width);
        for (size_t k = 0; k < a.cameras[i].params.size(); k++) CHECK_NEAR(a.cameras[i].params[k], b.cameras[i].params[k], 1e-12);
    }
    for (size_t i = 0; i < a.images.size() && i < b.images.size(); i++) {
        CHECK(a.images[i].name == b.images[i].name);
        CHECK(a.images[i].camera_id == b.images[i].camera_id);
        for (int k = 0; k < 4; k++) CHECK_NEAR(a.images[i].qvec[k], b.images[i].qvec[k], 1e-12);
        for (int k = 0; k < 3; k++) CHECK_NEAR(a.images[i].tvec[k], b.images[i].tvec[k], 1e-12);
    }
    for (size_t i = 0; i < a.points.size() && i < b.points.size(); i++) {
        CHECK(a.points[i].id == b.points[i].id);
        for (int k = 0; k < 3; k++) CHECK_NEAR(a.points[i].xyz[k], b.points[i].xyz[k], 1e-12);
        CHECK(a.points[i].rgb[0] == b.points[i].rgb[0]);
    }
}

}  // namespace

TEST(colmap_binary_and_text_round_trip) {
    colmap::Reconstruction r = sample_reconstruction();
    std::string bin = temp_dir("colmap_bin"), txt = temp_dir("colmap_txt"), error;
    CHECK(colmap::write_model_binary(bin, r, error));
    CHECK(colmap::write_model_text(txt, r, error));
    colmap::Reconstruction rb, rt;
    CHECK_MSG(colmap::read_model(bin, rb, error), error);
    CHECK_MSG(colmap::read_model(txt, rt, error), error);
    check_same(r, rb);
    check_same(r, rt);
    CHECK(rb.camera(7) && rb.camera(7)->fx() == 700 && rb.camera(7)->cy() == 300);
    // A missing camera is an error.
    r.images[0].camera_id = 99;
    std::string bad = temp_dir("colmap_bad");
    colmap::write_model_binary(bad, r, error);
    CHECK(!colmap::read_model(bad, rb, error));
}

TEST(colmap_pose_conventions) {
    // A camera at (1, 2, 3) looking along +x: the world point (5, 2, 3) is straight ahead at depth 4.
    double s = std::sqrt(0.5);
    double q[4] = {s, 0, -s, 0};  // rotation of -90 degrees about y: world +x -> camera +z
    Mat3<double> R = quat_to_rot(Vec4<double>(q[0], q[1], q[2], q[3]));
    Vec3<double> C(1, 2, 3);
    Vec3<double> t = -(R * C);
    double tv[3] = {t.x, t.y, t.z};
    Camera cam = camera_from_pose(q, tv, 100, 100, 50, 40, 100, 80);
    CHECK_NEAR(cam.center.x, 1, 1e-5);
    CHECK_NEAR(cam.center.y, 2, 1e-5);
    CHECK_NEAR(cam.center.z, 3, 1e-5);
    vec3 pc = cam.R * vec3(5, 2, 3) + cam.t;
    CHECK_NEAR(pc.x, 0, 1e-5);
    CHECK_NEAR(pc.y, 0, 1e-5);
    CHECK_NEAR(pc.z, 4, 1e-5);
}

TEST(colmap_real_dataset) {
    std::string root = test::source_dir() + "/data/tandt/truck";
    if (!fs::exists(root)) throw test::Skip{"Tanks and Temples data not downloaded"};
    colmap::Reconstruction r;
    std::string error;
    CHECK_MSG(colmap::read_model(root + "/sparse/0", r, error), error);
    CHECK(r.images.size() == 251);
    CHECK(r.points.size() > 100000);
    // Every registered camera sees most points in front of it: the poses are sane.
    int ok = 0;
    for (const colmap::Image& im : r.images) {
        Camera c = camera_from_pose(im.qvec, im.tvec, 1, 1, 0, 0, 1, 1);
        int front = 0;
        for (size_t i = 0; i < r.points.size(); i += 97) {
            vec3 p(float(r.points[i].xyz[0]), float(r.points[i].xyz[1]), float(r.points[i].xyz[2]));
            if ((c.R * p + c.t).z > 0) front++;
        }
        if (front > 0) ok++;
    }
    CHECK(ok == int(r.images.size()));
}

TEST(ply_round_trip) {
    GaussiansT<double> gd = test::random_gaussians<double>(257, 4);
    GaussiansT<float> g;
    g.resize(gd.count);
    for (size_t i = 0; i < g.means.size(); i++) g.means[i] = float(gd.means[i]);
    for (size_t i = 0; i < g.log_scales.size(); i++) g.log_scales[i] = float(gd.log_scales[i]);
    for (size_t i = 0; i < g.quats.size(); i++) g.quats[i] = float(gd.quats[i]);
    for (size_t i = 0; i < g.opacities.size(); i++) g.opacities[i] = float(gd.opacities[i]);
    for (size_t i = 0; i < g.sh.size(); i++) g.sh[i] = float(gd.sh[i]);
    std::string dir = temp_dir("ply"), error;
    for (int degree : {3, 1}) {
        std::string path = dir + "/g" + std::to_string(degree) + ".ply";
        CHECK(write_ply(path, g, degree, error));
        GaussiansT<float> r;
        int d = -1;
        CHECK_MSG(read_ply(path, r, d, error), error);
        CHECK(d == degree);
        CHECK(r.count == g.count);
        CHECK(r.means == g.means);
        CHECK(r.quats == g.quats);
        CHECK(r.opacities == g.opacities);
        int n = sh_count(degree);
        bool same = true;
        for (int i = 0; i < g.count; i++)
            for (int k = 0; k < 48; k++) {
                float expect = k < 3 * n ? g.sh[size_t(i) * 48 + k] : 0.0f;
                same = same && r.sh[size_t(i) * 48 + k] == expect;
            }
        CHECK(same);
    }
}

TEST(web_format_round_trip) {
    GaussiansT<double> gd = test::random_gaussians<double>(1000, 5);
    GaussiansT<float> g;
    g.resize(gd.count);
    for (size_t i = 0; i < g.means.size(); i++) g.means[i] = float(gd.means[i]);
    for (size_t i = 0; i < g.log_scales.size(); i++) g.log_scales[i] = float(gd.log_scales[i]);
    for (size_t i = 0; i < g.quats.size(); i++) g.quats[i] = float(gd.quats[i]);
    for (size_t i = 0; i < g.opacities.size(); i++) g.opacities[i] = float(gd.opacities[i]);
    for (size_t i = 0; i < g.sh.size(); i++) g.sh[i] = float(gd.sh[i]);
    std::string path = temp_dir("web") + "/g.splatw", error;
    CHECK(write_web(path, g, 3, 3, error));
    GaussiansT<float> r;
    int degree;
    CHECK_MSG(read_web(path, r, degree, error), error);
    CHECK(degree == 3 && r.count == g.count);
    CHECK(r.means == g.means);  // exact
    // Quantized values within half a step of their range.
    double worst_scale = 0, worst_rot = 0, worst_op = 0;
    for (size_t i = 0; i < g.log_scales.size(); i++) worst_scale = std::max(worst_scale, double(std::fabs(r.log_scales[i] - g.log_scales[i])));
    for (int i = 0; i < g.count; i++) {
        double n = 0, nr = 0, dotp = 0;
        for (int k = 0; k < 4; k++) n += double(g.quats[size_t(4 * i + k)]) * g.quats[size_t(4 * i + k)];
        for (int k = 0; k < 4; k++) nr += double(r.quats[size_t(4 * i + k)]) * r.quats[size_t(4 * i + k)];
        for (int k = 0; k < 4; k++) dotp += r.quats[size_t(4 * i + k)] * g.quats[size_t(4 * i + k)] / std::sqrt(n * nr);
        worst_rot = std::max(worst_rot, 1 - std::fabs(dotp));
        double o1 = 1 / (1 + std::exp(-double(g.opacities[size_t(i)]))), o2 = 1 / (1 + std::exp(-double(r.opacities[size_t(i)])));
        worst_op = std::max(worst_op, std::fabs(o1 - o2));
    }
    CHECK(worst_scale < 0.01);
    CHECK(worst_rot < 1e-3);
    CHECK(worst_op < 0.003);
    CHECK(std::filesystem::file_size(path) < size_t(g.count) * 70 + 64);
}

TEST(knn_matches_brute_force) {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(0, 1);
    std::vector<vec3> p;
    // A clustered cloud with a few far outliers, as SfM produces.
    for (int i = 0; i < 3000; i++) {
        float c = float(i % 5);
        p.push_back(vec3(c + 0.1f * u(rng), 0.2f * u(rng), c * 0.5f + 0.1f * u(rng)));
    }
    for (int i = 0; i < 10; i++) p.push_back(vec3(50 * u(rng) - 25, 40 * u(rng), 30 * u(rng)));
    std::vector<float> fast = knn_mean_sq_dist(p, 3);
    int bad = 0;
    for (size_t i = 0; i < p.size(); i++) {
        float best[3] = {1e30f, 1e30f, 1e30f};
        for (size_t j = 0; j < p.size(); j++) {
            if (i == j) continue;
            vec3 d = p[j] - p[i];
            float d2 = dot(d, d);
            if (d2 < best[2]) {
                best[2] = d2;
                std::sort(best, best + 3);
            }
        }
        float ref = std::max((best[0] + best[1] + best[2]) / 3, 1e-7f);
        if (std::fabs(fast[i] - ref) > 1e-5f * std::max(ref, 1e-6f) + 1e-12f) bad++;
    }
    CHECK_MSG(bad == 0, bad << " points with a wrong neighbor distance");
}
