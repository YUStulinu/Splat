#include "io/init.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <random>
#include <thread>

namespace splat {

std::vector<float> knn_mean_sq_dist(const std::vector<vec3>& p, int k) {
    size_t n = p.size();
    std::vector<float> out(n, 1e-7f);
    if (n < 2) return out;
    k = std::min<int>(k, int(n) - 1);
    // Grid with about two points per cell.
    vec3 lo = p[0], hi = p[0];
    for (const vec3& q : p)
        for (int a = 0; a < 3; a++) lo[a] = std::min(lo[a], q[a]), hi[a] = std::max(hi[a], q[a]);
    vec3 ext = hi - lo;
    float vol = std::max(ext.x, 1e-6f) * std::max(ext.y, 1e-6f) * std::max(ext.z, 1e-6f);
    float cell = std::cbrt(vol * 2.0f / float(n));
    cell = std::max(cell, 1e-6f);
    int dims[3];
    for (int a = 0; a < 3; a++) dims[a] = std::clamp(int(ext[a] / cell) + 1, 1, 1024);
    auto cell_of = [&](const vec3& q, int a) { return std::clamp(int((q[a] - lo[a]) / cell), 0, dims[a] - 1); };
    auto key = [&](int x, int y, int z) { return (size_t(z) * dims[1] + size_t(y)) * dims[0] + size_t(x); };
    size_t cells = size_t(dims[0]) * dims[1] * dims[2];
    std::vector<uint32_t> start(cells + 1, 0), order(n);
    for (const vec3& q : p) start[key(cell_of(q, 0), cell_of(q, 1), cell_of(q, 2)) + 1]++;
    for (size_t c = 0; c < cells; c++) start[c + 1] += start[c];
    std::vector<uint32_t> fill(start.begin(), start.end() - 1);
    for (size_t i = 0; i < n; i++) order[fill[key(cell_of(p[i], 0), cell_of(p[i], 1), cell_of(p[i], 2))]++] = uint32_t(i);

    std::atomic<size_t> next{0};
    auto work = [&] {
        std::vector<float> best;
        while (true) {
            size_t i = next.fetch_add(1);
            if (i >= n) break;
            int c[3] = {cell_of(p[i], 0), cell_of(p[i], 1), cell_of(p[i], 2)};
            best.assign(size_t(k), 1e30f);
            // Grow the search shell until the k-th distance is closer than the unsearched region.
            for (int r = 0;; r++) {
                for (int z = c[2] - r; z <= c[2] + r; z++)
                    for (int y = c[1] - r; y <= c[1] + r; y++)
                        for (int x = c[0] - r; x <= c[0] + r; x++) {
                            if (std::max({std::abs(x - c[0]), std::abs(y - c[1]), std::abs(z - c[2])}) != r) continue;  // shell only
                            if (x < 0 || y < 0 || z < 0 || x >= dims[0] || y >= dims[1] || z >= dims[2]) continue;
                            size_t kk = key(x, y, z);
                            for (uint32_t t = start[kk]; t < start[kk + 1]; t++) {
                                uint32_t j = order[t];
                                if (j == i) continue;
                                vec3 d = p[j] - p[i];
                                float d2 = dot(d, d);
                                if (d2 < best.back()) {
                                    best.back() = d2;
                                    std::sort(best.begin(), best.end());
                                }
                            }
                        }
                float reach = float(r) * cell;  // everything closer than this has been seen
                bool covered = r >= std::max({dims[0], dims[1], dims[2]});
                if ((best.back() < reach * reach) || covered) break;
            }
            double s = 0;
            for (float b : best) s += b;
            out[i] = std::max(float(s / k), 1e-7f);
        }
    };
    std::vector<std::thread> pool;
    int nt = int(std::max(1u, std::thread::hardware_concurrency()));
    for (int t = 0; t < nt; t++) pool.emplace_back(work);
    for (auto& t : pool) t.join();
    return out;
}

GaussiansT<float> init_from_points(const std::vector<SeedPoint>& points) {
    GaussiansT<float> g;
    g.resize(int(points.size()));
    std::vector<vec3> pos(points.size());
    for (size_t i = 0; i < points.size(); i++) pos[i] = points[i].position;
    std::vector<float> d2 = knn_mean_sq_dist(pos, 3);
    const float logit = std::log(0.1f / 0.9f);
    for (size_t i = 0; i < points.size(); i++) {
        for (int a = 0; a < 3; a++) {
            g.means[3 * i + size_t(a)] = points[i].position[a];
            g.log_scales[3 * i + size_t(a)] = std::log(std::sqrt(d2[i]));
            g.sh[48 * i + size_t(a)] = (points[i].color[a] - 0.5f) / float(kSH0);
        }
        g.quats[4 * i] = 1;
        g.opacities[i] = logit;
    }
    return g;
}

std::vector<SeedPoint> random_points(int n, vec3 center, float half_size, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1, 1), c(0, 1);
    std::vector<SeedPoint> pts(size_t(std::max(n, 0)));
    for (SeedPoint& p : pts) {
        p.position = center + vec3(u(rng), u(rng), u(rng)) * half_size;
        p.color = vec3(c(rng), c(rng), c(rng));
    }
    return pts;
}

}  // namespace splat
