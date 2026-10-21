// A straightforward CPU implementation of the Gaussian rasterizer, forward and backward, templated on
// the scalar type. It follows the same rules as the CUDA kernels (the same culling, the same 16x16
// tile lists, the same depth order and early termination) but without any of their machinery
// (sorting by key, shared memory, atomics). In double precision it is the ground truth for the tests:
// finite differences of its forward pass check the analytic gradients, and its outputs check the
// CUDA rasterizer.
#pragma once

#include <algorithm>
#include <numeric>
#include <vector>

#include "raster/gaussian.h"

namespace splat {

template <class T>
struct GaussiansT {
    int count = 0;
    std::vector<T> means;       // 3 per Gaussian
    std::vector<T> log_scales;  // 3
    std::vector<T> quats;       // 4 (w, x, y, z), unnormalized
    std::vector<T> opacities;   // 1, logit
    std::vector<T> sh;          // 48: 16 coefficients x 3 channels

    void resize(int n) {
        count = n;
        means.assign(size_t(n) * 3, T(0));
        log_scales.assign(size_t(n) * 3, T(0));
        quats.assign(size_t(n) * 4, T(0));
        opacities.assign(size_t(n), T(0));
        sh.assign(size_t(n) * 48, T(0));
    }
};

template <class T>
struct ReferenceRasterizer {
    struct Prepared {
        bool visible = false;
        Vec2<T> mean;
        T ca, cb, cc;  // conic
        T a, b, c;     // covariance
        T opacity;
        T depth;
        Vec3<T> color;
        bool clamped[3];
        int rect[4];  // tile range [x0, x1) x [y0, y1)
    };

    int degree = 3;
    Vec3<T> background{0, 0, 0};
    std::vector<Prepared> prep;

    // Image: 3 planes of width * height.
    std::vector<T> forward(const CameraT<T>& cam, const GaussiansT<T>& g) {
        int W = cam.width, H = cam.height;
        int gx = (W + kTile - 1) / kTile, gy = (H + kTile - 1) / kTile;
        prep.assign(size_t(g.count), Prepared{});
        for (int i = 0; i < g.count; i++) {
            Prepared& P = prep[size_t(i)];
            Vec3<T> p(g.means[3 * i], g.means[3 * i + 1], g.means[3 * i + 2]);
            Vec3<T> tc = cam.R * p + cam.t;
            if (tc.z <= T(kNearPlane)) continue;
            Vec3<T> s(exp(g.log_scales[3 * i]), exp(g.log_scales[3 * i + 1]), exp(g.log_scales[3 * i + 2]));
            Vec4<T> q(g.quats[4 * i], g.quats[4 * i + 1], g.quats[4 * i + 2], g.quats[4 * i + 3]);
            T cov[6];
            covariance_3d(s, q, cov);
            Projected<T> pr = project(cam, p, cov);
            if (!conic_of(pr.a, pr.b, pr.c, P.ca, P.cb, P.cc)) continue;
            T r = radius_of(pr.a, pr.b, pr.c);
            int x0 = std::min(gx, std::max(0, int((pr.mean.x - r) / kTile)));
            int y0 = std::min(gy, std::max(0, int((pr.mean.y - r) / kTile)));
            int x1 = std::min(gx, std::max(0, int((pr.mean.x + r + kTile - 1) / kTile)));
            int y1 = std::min(gy, std::max(0, int((pr.mean.y + r + kTile - 1) / kTile)));
            if (x1 <= x0 || y1 <= y0) continue;
            P.visible = true;
            P.rect[0] = x0, P.rect[1] = x1, P.rect[2] = y0, P.rect[3] = y1;
            P.mean = pr.mean;
            P.a = pr.a, P.b = pr.b, P.c = pr.c;
            P.depth = pr.depth;
            P.opacity = sigmoid(g.opacities[size_t(i)]);
            P.color = sh_color(degree, p, cam.center, &g.sh[size_t(i) * 48], P.clamped);
        }
        // Per tile: the Gaussians overlapping it, front to back (ties by index, like a stable sort).
        tiles.assign(size_t(gx * gy), {});
        std::vector<int> order(size_t(g.count));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prep[size_t(a)].depth < prep[size_t(b)].depth; });
        for (int i : order) {
            const Prepared& P = prep[size_t(i)];
            if (!P.visible) continue;
            for (int ty = P.rect[2]; ty < P.rect[3]; ty++)
                for (int tx = P.rect[0]; tx < P.rect[1]; tx++) tiles[size_t(ty * gx + tx)].push_back(i);
        }
        std::vector<T> img(size_t(3) * W * H);
        final_T.assign(size_t(W) * H, T(1));
        n_contrib.assign(size_t(W) * H, 0);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                const std::vector<int>& list = tiles[size_t((y / kTile) * gx + x / kTile)];
                T px = T(x) + T(0.5), py = T(y) + T(0.5);
                T Tr = 1;
                Vec3<T> C(0, 0, 0);
                int last = 0;
                for (size_t k = 0; k < list.size(); k++) {
                    const Prepared& P = prep[size_t(list[k])];
                    T dx = P.mean.x - px, dy = P.mean.y - py;
                    T power = gaussian_power(P.ca, P.cb, P.cc, dx, dy);
                    if (power > T(0)) continue;
                    T alpha = std::min(T(kMaxAlpha), P.opacity * exp(power));
                    if (alpha < T(kMinAlpha)) continue;
                    T test_T = Tr * (1 - alpha);
                    if (test_T < T(kMinTransmittance)) break;
                    C += P.color * (alpha * Tr);
                    Tr = test_T;
                    last = int(k) + 1;
                }
                size_t pix = size_t(y) * W + x;
                final_T[pix] = Tr;
                n_contrib[pix] = last;
                for (int ch = 0; ch < 3; ch++) img[size_t(ch) * W * H + pix] = C[ch] + Tr * background[ch];
            }
        return img;
    }

    // Gradients of the loss with respect to the parameters, from dL/dimage. Also returns dL/dmean2D
    // (pixels), which drives densification.
    struct Grads {
        GaussiansT<T> g;
        std::vector<T> mean2d;  // 2 per Gaussian
    };

    Grads backward(const CameraT<T>& cam, const GaussiansT<T>& g, const std::vector<T>& dimg) {
        int W = cam.width, H = cam.height;
        int gx = (W + kTile - 1) / kTile;
        Grads out;
        out.g.resize(g.count);
        out.mean2d.assign(size_t(g.count) * 2, T(0));
        std::vector<T> dconic(size_t(g.count) * 3, T(0)), dop(size_t(g.count), T(0));
        std::vector<Vec3<T>> dcolor(size_t(g.count), Vec3<T>(0, 0, 0));
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                size_t pix = size_t(y) * W + x;
                const std::vector<int>& list = tiles[size_t((y / kTile) * gx + x / kTile)];
                T px = T(x) + T(0.5), py = T(y) + T(0.5);
                Vec3<T> dpix(dimg[pix], dimg[size_t(W) * H + pix], dimg[size_t(2) * W * H + pix]);
                T Tr = final_T[pix];
                // Color accumulated behind the current Gaussian (normalized by its transmittance).
                Vec3<T> accum(0, 0, 0), last_color(0, 0, 0);
                T last_alpha = 0;
                T bg_dot = dot(background, dpix);
                for (int k = n_contrib[pix] - 1; k >= 0; k--) {
                    int i = list[size_t(k)];
                    const Prepared& P = prep[size_t(i)];
                    T dx = P.mean.x - px, dy = P.mean.y - py;
                    T power = gaussian_power(P.ca, P.cb, P.cc, dx, dy);
                    if (power > T(0)) continue;
                    T G = exp(power);
                    T raw = P.opacity * G;
                    T alpha = std::min(T(kMaxAlpha), raw);
                    if (alpha < T(kMinAlpha)) continue;
                    Tr = Tr / (1 - alpha);  // transmittance in front of this Gaussian
                    T w = alpha * Tr;
                    T dalpha = 0;
                    for (int ch = 0; ch < 3; ch++) {
                        accum[ch] = last_alpha * last_color[ch] + (1 - last_alpha) * accum[ch];
                        dalpha += (P.color[ch] - accum[ch]) * dpix[ch];
                    }
                    dcolor[size_t(i)] += dpix * w;
                    last_color = P.color;
                    last_alpha = alpha;
                    dalpha *= Tr;
                    // The background is seen through every Gaussian.
                    dalpha += -final_T[pix] / (1 - alpha) * bg_dot;
                    if (raw >= T(kMaxAlpha)) continue;  // clamped: alpha does not depend on G or opacity
                    dop[size_t(i)] += G * dalpha;
                    T dG = P.opacity * dalpha;
                    T dpower = dG * G;
                    // power = -1/2 (ca dx^2 + cc dy^2) - cb dx dy
                    out.mean2d[2 * i] += dpower * (-P.ca * dx - P.cb * dy);
                    out.mean2d[2 * i + 1] += dpower * (-P.cc * dy - P.cb * dx);
                    dconic[3 * i] += dpower * T(-0.5) * dx * dx;
                    dconic[3 * i + 1] += dpower * (-dx * dy);
                    dconic[3 * i + 2] += dpower * T(-0.5) * dy * dy;
                }
            }
        // Per Gaussian: back through the conic, the projection, the covariance and the SH.
        for (int i = 0; i < g.count; i++) {
            const Prepared& P = prep[size_t(i)];
            if (!P.visible) continue;
            Vec3<T> p(g.means[3 * i], g.means[3 * i + 1], g.means[3 * i + 2]);
            Vec3<T> s(exp(g.log_scales[3 * i]), exp(g.log_scales[3 * i + 1]), exp(g.log_scales[3 * i + 2]));
            Vec4<T> q(g.quats[4 * i], g.quats[4 * i + 1], g.quats[4 * i + 2], g.quats[4 * i + 3]);
            T cov[6];
            covariance_3d(s, q, cov);
            T da, db, dc;
            conic_backward(P.a, P.b, P.c, dconic[3 * i], dconic[3 * i + 1], dconic[3 * i + 2], da, db, dc);
            Vec3<T> dp(0, 0, 0);
            T dcov[6] = {0, 0, 0, 0, 0, 0};
            project_backward(cam, p, cov, Vec2<T>(out.mean2d[2 * i], out.mean2d[2 * i + 1]), da, db, dc, dp, dcov);
            Mat3<T> dS;
            dS.m[0][0] = dcov[0];
            dS.m[1][1] = dcov[3];
            dS.m[2][2] = dcov[5];
            dS.m[0][1] = dS.m[1][0] = dcov[1] * T(0.5);
            dS.m[0][2] = dS.m[2][0] = dcov[2] * T(0.5);
            dS.m[1][2] = dS.m[2][1] = dcov[4] * T(0.5);
            Vec3<T> dscale;
            Vec4<T> dq;
            covariance_3d_backward(s, q, dS, dscale, dq);
            sh_color_backward(degree, p, cam.center, &g.sh[size_t(i) * 48], P.clamped, dcolor[size_t(i)], &out.g.sh[size_t(i) * 48], dp);
            for (int k = 0; k < 3; k++) {
                out.g.means[3 * i + k] = dp[k];
                out.g.log_scales[3 * i + k] = dscale[k] * s[k];
            }
            out.g.quats[4 * i] = dq.x;
            out.g.quats[4 * i + 1] = dq.y;
            out.g.quats[4 * i + 2] = dq.z;
            out.g.quats[4 * i + 3] = dq.w;
            out.g.opacities[size_t(i)] = dop[size_t(i)] * P.opacity * (1 - P.opacity);
        }
        return out;
    }

    std::vector<std::vector<int>> tiles;
    std::vector<T> final_T;
    std::vector<int> n_contrib;
};

}  // namespace splat
