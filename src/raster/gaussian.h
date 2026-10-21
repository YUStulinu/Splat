// The per-Gaussian part of 3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023), forward and backward.
//
// A Gaussian has a mean p, a rotation q (unit quaternion, w first), a scale s = exp(log_s), an opacity
// sigmoid(o) and a view-dependent color given by spherical harmonics up to degree 3. Its covariance is
//     Sigma = R S S^T R^T,    R = R(q), S = diag(s).
// Rendering projects it into the image (the EWA approximation of Zwicker et al. 2002):
//     t = W p + w                                    camera space (W, w: world-to-camera)
//     m = (fx t.x / t.z + cx, fy t.y / t.z + cy)     the projected mean, in pixels
//     Sigma' = J W Sigma W^T J^T + 0.3 I             the 2D covariance, J = d(m)/d(t) (affine
//                                                    approximation), plus a low-pass filter of 0.3 px^2
// and blends it in front-to-back depth order with weight alpha = opacity * exp(-1/2 d^T Sigma'^-1 d).
//
// Everything here is templated on the scalar type and marked SPLAT_HD: the CUDA kernels use it in
// float, and the CPU reference uses it in double to check the hand-derived gradients against finite
// differences.
#pragma once

#include "core/vec.h"

namespace splat {

constexpr int kTile = 16;           // tiles of 16 x 16 pixels, one thread block each
constexpr int kMaxShCoeffs = 16;    // degree 3
constexpr float kNearPlane = 0.2f;
constexpr float kLowPass = 0.3f;    // pixels^2 added to the projected covariance
constexpr float kMinAlpha = 1.0f / 255.0f;
constexpr float kMaxAlpha = 0.99f;
constexpr float kMinTransmittance = 1e-4f;

// A pinhole camera (COLMAP convention: x right, y down, z forward; the pixel (i, j) covers
// [i, i+1) x [j, j+1), so its center is at (i + 0.5, j + 0.5)).
template <class T>
struct CameraT {
    Mat3<T> R;            // world to camera rotation
    Vec3<T> t;            // world to camera translation
    T fx, fy, cx, cy;
    int width, height;
    Vec3<T> center;       // camera center in world space, -R^T t
};
using Camera = CameraT<float>;

template <class T, class U>
SPLAT_HD CameraT<T> cast_camera(const CameraT<U>& c) {
    CameraT<T> r;
    r.R = cast<T>(c.R);
    r.t = cast<T>(c.t);
    r.fx = T(c.fx);
    r.fy = T(c.fy);
    r.cx = T(c.cx);
    r.cy = T(c.cy);
    r.width = c.width;
    r.height = c.height;
    r.center = cast<T>(c.center);
    return r;
}

template <class T>
SPLAT_HD T sigmoid(T x) { return T(1) / (T(1) + exp(-x)); }

// --- rotation ------------------------------------------------------------------------------------

// Rotation matrix of the normalized quaternion q = (w, x, y, z).
template <class T>
SPLAT_HD Mat3<T> quat_to_rot(Vec4<T> q) {
    T n = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    T r = q.x / n, x = q.y / n, y = q.z / n, z = q.w / n;
    Mat3<T> R;
    R.m[0][0] = 1 - 2 * (y * y + z * z);
    R.m[0][1] = 2 * (x * y - r * z);
    R.m[0][2] = 2 * (x * z + r * y);
    R.m[1][0] = 2 * (x * y + r * z);
    R.m[1][1] = 1 - 2 * (x * x + z * z);
    R.m[1][2] = 2 * (y * z - r * x);
    R.m[2][0] = 2 * (x * z - r * y);
    R.m[2][1] = 2 * (y * z + r * x);
    R.m[2][2] = 1 - 2 * (x * x + y * y);
    return R;
}

// Gradient of a loss with respect to the raw (unnormalized) quaternion, given dL/dR.
template <class T>
SPLAT_HD Vec4<T> quat_to_rot_backward(Vec4<T> q, const Mat3<T>& dR) {
    T n = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    T r = q.x / n, x = q.y / n, y = q.z / n, z = q.w / n;
    const auto& g = dR.m;
    // Gradient with respect to the normalized quaternion.
    T dr = 2 * (-z * g[0][1] + y * g[0][2] + z * g[1][0] - x * g[1][2] - y * g[2][0] + x * g[2][1]);
    T dx = 2 * (y * g[0][1] + z * g[0][2] + y * g[1][0] - 2 * x * g[1][1] - r * g[1][2] + z * g[2][0] + r * g[2][1] - 2 * x * g[2][2]);
    T dy = 2 * (-2 * y * g[0][0] + x * g[0][1] + r * g[0][2] + x * g[1][0] + z * g[1][2] - r * g[2][0] + z * g[2][1] - 2 * y * g[2][2]);
    T dz = 2 * (-2 * z * g[0][0] - r * g[0][1] + x * g[0][2] + r * g[1][0] - 2 * z * g[1][1] + y * g[1][2] + x * g[2][0] + y * g[2][1]);
    // Through the normalization u = q / |q|: dL/dq = (dL/du - u (u . dL/du)) / |q|.
    T d = dr * r + dx * x + dy * y + dz * z;
    return {(dr - r * d) / n, (dx - x * d) / n, (dy - y * d) / n, (dz - z * d) / n};
}

// --- 3D covariance -------------------------------------------------------------------------------

// Sigma = M M^T with M = R S. Returned as the 6 upper-triangle entries (xx, xy, xz, yy, yz, zz).
template <class T>
SPLAT_HD void covariance_3d(Vec3<T> scale, Vec4<T> q, T cov[6]) {
    Mat3<T> R = quat_to_rot(q);
    Mat3<T> M;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) M.m[i][j] = R.m[i][j] * scale[j];
    Mat3<T> S = M * M.transpose();
    cov[0] = S.m[0][0];
    cov[1] = S.m[0][1];
    cov[2] = S.m[0][2];
    cov[3] = S.m[1][1];
    cov[4] = S.m[1][2];
    cov[5] = S.m[2][2];
}

// Given dL/dSigma as a full symmetric matrix (each off-diagonal entry holding half of the gradient of
// the shared upper-triangle value), returns dL/dscale and dL/dq.
template <class T>
SPLAT_HD void covariance_3d_backward(Vec3<T> scale, Vec4<T> q, const Mat3<T>& dSigma, Vec3<T>& dscale, Vec4<T>& dq) {
    Mat3<T> R = quat_to_rot(q);
    Mat3<T> M;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) M.m[i][j] = R.m[i][j] * scale[j];
    // Sigma = M M^T  ->  dL/dM = (G + G^T) M = 2 G M for symmetric G.
    Mat3<T> dM = dSigma * M;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) dM.m[i][j] *= T(2);
    // M = R diag(s)
    Mat3<T> dR;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) dR.m[i][j] = dM.m[i][j] * scale[j];
    for (int j = 0; j < 3; j++) dscale[j] = dM.m[0][j] * R.m[0][j] + dM.m[1][j] * R.m[1][j] + dM.m[2][j] * R.m[2][j];
    dq = quat_to_rot_backward(q, dR);
}

// --- projection ----------------------------------------------------------------------------------

template <class T>
struct Projected {
    Vec2<T> mean;    // pixels
    T a, b, c;       // 2D covariance (with the low-pass filter): [[a, b], [b, c]]
    T depth;         // camera-space z
};

// The clamp of the affine approximation's validity range (as in the reference implementation): the
// Jacobian is evaluated at a point clamped to 1.3x the field of view, so Gaussians far outside the
// image do not get absurdly stretched.
template <class T>
SPLAT_HD void clamp_limits(const CameraT<T>& cam, T& limx, T& limy) {
    limx = T(1.3) * T(0.5) * T(cam.width) / cam.fx;
    limy = T(1.3) * T(0.5) * T(cam.height) / cam.fy;
}

template <class T>
SPLAT_HD Projected<T> project(const CameraT<T>& cam, Vec3<T> p, const T cov3[6]) {
    Projected<T> o;
    Vec3<T> tc = cam.R * p + cam.t;
    o.depth = tc.z;
    o.mean = {cam.fx * tc.x / tc.z + cam.cx, cam.fy * tc.y / tc.z + cam.cy};
    T limx, limy;
    clamp_limits(cam, limx, limy);
    T txz = tc.x / tc.z, tyz = tc.y / tc.z;
    T tx = (txz < -limx ? -limx : (txz > limx ? limx : txz)) * tc.z;
    T ty = (tyz < -limy ? -limy : (tyz > limy ? limy : tyz)) * tc.z;
    T z = tc.z, z2 = z * z;
    // J (2x3) and T = J W.
    T J00 = cam.fx / z, J02 = -cam.fx * tx / z2, J11 = cam.fy / z, J12 = -cam.fy * ty / z2;
    Mat3<T> Tm = Mat3<T>::zero();  // only the first two rows are used
    for (int j = 0; j < 3; j++) {
        Tm.m[0][j] = J00 * cam.R.m[0][j] + J02 * cam.R.m[2][j];
        Tm.m[1][j] = J11 * cam.R.m[1][j] + J12 * cam.R.m[2][j];
    }
    Mat3<T> S;
    S.m[0][0] = cov3[0];
    S.m[0][1] = S.m[1][0] = cov3[1];
    S.m[0][2] = S.m[2][0] = cov3[2];
    S.m[1][1] = cov3[3];
    S.m[1][2] = S.m[2][1] = cov3[4];
    S.m[2][2] = cov3[5];
    // Sigma' = T S T^T (2x2)
    Vec3<T> r0 = S.tmul(Vec3<T>(Tm.m[0][0], Tm.m[0][1], Tm.m[0][2]));  // S * T0 (S symmetric)
    Vec3<T> r1 = S.tmul(Vec3<T>(Tm.m[1][0], Tm.m[1][1], Tm.m[1][2]));
    o.a = Tm.m[0][0] * r0.x + Tm.m[0][1] * r0.y + Tm.m[0][2] * r0.z + T(kLowPass);
    o.b = Tm.m[0][0] * r1.x + Tm.m[0][1] * r1.y + Tm.m[0][2] * r1.z;
    o.c = Tm.m[1][0] * r1.x + Tm.m[1][1] * r1.y + Tm.m[1][2] * r1.z + T(kLowPass);
    return o;
}

// Backward of `project`: given dL/dmean, dL/da, dL/db, dL/dc, accumulates dL/dp and dL/dcov3
// (6 upper-triangle entries, each the gradient of that single value).
template <class T>
SPLAT_HD void project_backward(const CameraT<T>& cam, Vec3<T> p, const T cov3[6], Vec2<T> dmean, T da, T db, T dc, Vec3<T>& dp, T dcov3[6]) {
    Vec3<T> tc = cam.R * p + cam.t;
    T limx, limy;
    clamp_limits(cam, limx, limy);
    T txz = tc.x / tc.z, tyz = tc.y / tc.z;
    bool clamp_x = txz < -limx || txz > limx, clamp_y = tyz < -limy || tyz > limy;
    T tx = (txz < -limx ? -limx : (txz > limx ? limx : txz)) * tc.z;
    T ty = (tyz < -limy ? -limy : (tyz > limy ? limy : tyz)) * tc.z;
    T z = tc.z, z2 = z * z, z3 = z2 * z;
    T J00 = cam.fx / z, J02 = -cam.fx * tx / z2, J11 = cam.fy / z, J12 = -cam.fy * ty / z2;
    Mat3<T> Tm = Mat3<T>::zero();
    for (int j = 0; j < 3; j++) {
        Tm.m[0][j] = J00 * cam.R.m[0][j] + J02 * cam.R.m[2][j];
        Tm.m[1][j] = J11 * cam.R.m[1][j] + J12 * cam.R.m[2][j];
    }
    Mat3<T> S;
    S.m[0][0] = cov3[0];
    S.m[0][1] = S.m[1][0] = cov3[1];
    S.m[0][2] = S.m[2][0] = cov3[2];
    S.m[1][1] = cov3[3];
    S.m[1][2] = S.m[2][1] = cov3[4];
    S.m[2][2] = cov3[5];
    // G: dL/dSigma' as a symmetric 2x2 matrix (b is shared by two entries).
    T G00 = da, G01 = db * T(0.5), G11 = dc;
    // dL/dS = T^T G T (3x3, symmetric).
    for (int i = 0; i < 3; i++)
        for (int j = i; j < 3; j++) {
            T v = Tm.m[0][i] * (G00 * Tm.m[0][j] + G01 * Tm.m[1][j]) + Tm.m[1][i] * (G01 * Tm.m[0][j] + G11 * Tm.m[1][j]);
            // Upper-triangle value: the off-diagonal entries appear twice in S.
            int k = i == 0 ? j : (i == 1 ? 2 + j : 5);
            dcov3[k] += (i == j) ? v : T(2) * v;
        }
    // dL/dT = 2 G T S (2x3).
    T TS[2][3];
    for (int r = 0; r < 2; r++)
        for (int j = 0; j < 3; j++) TS[r][j] = Tm.m[r][0] * S.m[0][j] + Tm.m[r][1] * S.m[1][j] + Tm.m[r][2] * S.m[2][j];
    T dT[2][3];
    for (int j = 0; j < 3; j++) {
        dT[0][j] = T(2) * (G00 * TS[0][j] + G01 * TS[1][j]);
        dT[1][j] = T(2) * (G01 * TS[0][j] + G11 * TS[1][j]);
    }
    // T = J W: dJ00 = sum_j dT0j W0j, dJ02 = sum_j dT0j W2j, dJ11 = sum_j dT1j W1j, dJ12 = sum_j dT1j W2j.
    T dJ00 = 0, dJ02 = 0, dJ11 = 0, dJ12 = 0;
    for (int j = 0; j < 3; j++) {
        dJ00 += dT[0][j] * cam.R.m[0][j];
        dJ02 += dT[0][j] * cam.R.m[2][j];
        dJ11 += dT[1][j] * cam.R.m[1][j];
        dJ12 += dT[1][j] * cam.R.m[2][j];
    }
    // J in terms of the camera-space point (tx, ty clamped: no gradient along a clamped axis, except
    // through z, since tx = clamp * z).
    Vec3<T> dt(0, 0, 0);
    // J00 = fx / z
    dt.z += dJ00 * (-cam.fx / z2) + dJ11 * (-cam.fy / z2);
    // J02 = -fx tx / z^2
    if (clamp_x) {
        // tx = c z (c constant): J02 = -fx c / z
        T c = tx / z;
        dt.z += dJ02 * (cam.fx * c / z2);
    } else {
        dt.x += dJ02 * (-cam.fx / z2);
        dt.z += dJ02 * (T(2) * cam.fx * tx / z3);
    }
    if (clamp_y) {
        T c = ty / z;
        dt.z += dJ12 * (cam.fy * c / z2);
    } else {
        dt.y += dJ12 * (-cam.fy / z2);
        dt.z += dJ12 * (T(2) * cam.fy * ty / z3);
    }
    // The projected mean (unclamped).
    dt.x += dmean.x * cam.fx / z;
    dt.y += dmean.y * cam.fy / z;
    dt.z += -(dmean.x * cam.fx * tc.x + dmean.y * cam.fy * tc.y) / z2;
    // t = W p + w
    dp += cam.R.tmul(dt);
}

// --- conic (inverse 2D covariance) ---------------------------------------------------------------

template <class T>
SPLAT_HD bool conic_of(T a, T b, T c, T& ca, T& cb, T& cc) {
    T det = a * c - b * b;
    if (det <= T(0)) return false;
    T inv = T(1) / det;
    ca = c * inv;
    cb = -b * inv;
    cc = a * inv;
    return true;
}

// dL/d(a, b, c) of the covariance from dL/d(ca, cb, cc) of its inverse, with cb the single shared
// off-diagonal value of each.
template <class T>
SPLAT_HD void conic_backward(T a, T b, T c, T dca, T dcb, T dcc, T& da, T& db, T& dc) {
    T det = a * c - b * b;
    T inv = T(1) / det;
    T qa = c * inv, qb = -b * inv, qc = a * inv;  // Q = Sigma^-1
    // dL/dSigma = -Q G Q with G the symmetric gradient matrix [[dca, dcb/2], [dcb/2, dcc]].
    T g00 = dca, g01 = dcb * T(0.5), g11 = dcc;
    // Q G
    T m00 = qa * g00 + qb * g01, m01 = qa * g01 + qb * g11;
    T m10 = qb * g00 + qc * g01, m11 = qb * g01 + qc * g11;
    // (Q G) Q
    T r00 = m00 * qa + m01 * qb, r01 = m00 * qb + m01 * qc, r11 = m10 * qb + m11 * qc;
    da = -r00;
    db = T(-2) * r01;
    dc = -r11;
}

// Screen-space radius: 3 standard deviations along the major axis.
template <class T>
SPLAT_HD T radius_of(T a, T b, T c) {
    T mid = T(0.5) * (a + c);
    T det = a * c - b * b;
    T disc = mid * mid - det;
    T l1 = mid + sqrt(disc > T(0.1) ? disc : T(0.1));
    return ceil(T(3) * sqrt(l1));
}

// --- spherical harmonics -------------------------------------------------------------------------

constexpr double kSH0 = 0.28209479177387814;
constexpr double kSH1 = 0.4886025119029199;
// (Scalars rather than arrays: constexpr host arrays are not visible to device code.)
constexpr double kSH2_0 = 1.0925484305920792, kSH2_1 = -1.0925484305920792, kSH2_2 = 0.31539156525252005, kSH2_3 = -1.0925484305920792,
                 kSH2_4 = 0.5462742152960396;
constexpr double kSH3_0 = -0.5900435899266435, kSH3_1 = 2.890611442640554, kSH3_2 = -0.4570457994644658, kSH3_3 = 0.3731763325901154,
                 kSH3_4 = -0.4570457994644658, kSH3_5 = 1.445305721320277, kSH3_6 = -0.5900435899266435;

// The real SH basis for a unit direction, and optionally its partial derivatives.
template <class T>
SPLAT_HD void sh_basis(int degree, Vec3<T> d, T Y[16], T* dx = nullptr, T* dy = nullptr, T* dz = nullptr) {
    T x = d.x, y = d.y, z = d.z;
    Y[0] = T(kSH0);
    if (dx) dx[0] = dy[0] = dz[0] = 0;
    if (degree < 1) return;
    T c1 = T(kSH1);
    Y[1] = -c1 * y;
    Y[2] = c1 * z;
    Y[3] = -c1 * x;
    if (dx) {
        dx[1] = 0, dy[1] = -c1, dz[1] = 0;
        dx[2] = 0, dy[2] = 0, dz[2] = c1;
        dx[3] = -c1, dy[3] = 0, dz[3] = 0;
    }
    if (degree < 2) return;
    T xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;
    T a0 = T(kSH2_0), a1 = T(kSH2_1), a2 = T(kSH2_2), a3 = T(kSH2_3), a4 = T(kSH2_4);
    Y[4] = a0 * xy;
    Y[5] = a1 * yz;
    Y[6] = a2 * (T(2) * zz - xx - yy);
    Y[7] = a3 * xz;
    Y[8] = a4 * (xx - yy);
    if (dx) {
        dx[4] = a0 * y, dy[4] = a0 * x, dz[4] = 0;
        dx[5] = 0, dy[5] = a1 * z, dz[5] = a1 * y;
        dx[6] = a2 * T(-2) * x, dy[6] = a2 * T(-2) * y, dz[6] = a2 * T(4) * z;
        dx[7] = a3 * z, dy[7] = 0, dz[7] = a3 * x;
        dx[8] = a4 * T(2) * x, dy[8] = a4 * T(-2) * y, dz[8] = 0;
    }
    if (degree < 3) return;
    T b0 = T(kSH3_0), b1 = T(kSH3_1), b2 = T(kSH3_2), b3 = T(kSH3_3), b4 = T(kSH3_4), b5 = T(kSH3_5), b6 = T(kSH3_6);
    Y[9] = b0 * y * (T(3) * xx - yy);
    Y[10] = b1 * xy * z;
    Y[11] = b2 * y * (T(4) * zz - xx - yy);
    Y[12] = b3 * z * (T(2) * zz - T(3) * xx - T(3) * yy);
    Y[13] = b4 * x * (T(4) * zz - xx - yy);
    Y[14] = b5 * z * (xx - yy);
    Y[15] = b6 * x * (xx - T(3) * yy);
    if (dx) {
        dx[9] = b0 * T(6) * xy, dy[9] = b0 * (T(3) * xx - T(3) * yy), dz[9] = 0;
        dx[10] = b1 * yz, dy[10] = b1 * xz, dz[10] = b1 * xy;
        dx[11] = b2 * T(-2) * xy, dy[11] = b2 * (T(4) * zz - xx - T(3) * yy), dz[11] = b2 * T(8) * yz;
        dx[12] = b3 * T(-6) * xz, dy[12] = b3 * T(-6) * yz, dz[12] = b3 * (T(6) * zz - T(3) * xx - T(3) * yy);
        dx[13] = b4 * (T(4) * zz - T(3) * xx - yy), dy[13] = b4 * T(-2) * xy, dz[13] = b4 * T(8) * xz;
        dx[14] = b5 * T(2) * xz, dy[14] = b5 * T(-2) * yz, dz[14] = b5 * (xx - yy);
        dx[15] = b6 * (T(3) * xx - T(3) * yy), dy[15] = b6 * T(-6) * xy, dz[15] = 0;
    }
}

SPLAT_HD constexpr int sh_count(int degree) { return (degree + 1) * (degree + 1); }

// The color of a Gaussian seen from `campos`: SH evaluated in the viewing direction, + 0.5, clamped at 0.
// `sh` holds 16 coefficients of 3 channels each (coefficient-major); `clamped` records which channels
// were clamped (no gradient flows through those).
template <class T>
SPLAT_HD Vec3<T> sh_color(int degree, Vec3<T> p, Vec3<T> campos, const T* sh, bool clamped[3]) {
    Vec3<T> v = p - campos;
    T len = length(v);
    Vec3<T> d = v * (T(1) / len);
    T Y[16];
    sh_basis(degree, d, Y);
    int n = sh_count(degree);
    Vec3<T> c(T(0.5), T(0.5), T(0.5));
    for (int k = 0; k < n; k++) c += Vec3<T>(sh[3 * k], sh[3 * k + 1], sh[3 * k + 2]) * Y[k];
    for (int ch = 0; ch < 3; ch++) {
        clamped[ch] = c[ch] < T(0);
        if (clamped[ch]) c[ch] = T(0);
    }
    return c;
}

// Backward of `sh_color`: accumulates dL/dsh and dL/dp.
template <class T>
SPLAT_HD void sh_color_backward(int degree, Vec3<T> p, Vec3<T> campos, const T* sh, const bool clamped[3], Vec3<T> dcolor, T* dsh, Vec3<T>& dp) {
    for (int ch = 0; ch < 3; ch++)
        if (clamped[ch]) dcolor[ch] = T(0);
    Vec3<T> v = p - campos;
    T len = length(v);
    Vec3<T> d = v * (T(1) / len);
    T Y[16], dx[16], dy[16], dz[16];
    sh_basis(degree, d, Y, dx, dy, dz);
    int n = sh_count(degree);
    Vec3<T> dd(0, 0, 0);
    for (int k = 0; k < n; k++) {
        dsh[3 * k] += Y[k] * dcolor.x;
        dsh[3 * k + 1] += Y[k] * dcolor.y;
        dsh[3 * k + 2] += Y[k] * dcolor.z;
        T g = sh[3 * k] * dcolor.x + sh[3 * k + 1] * dcolor.y + sh[3 * k + 2] * dcolor.z;
        dd.x += g * dx[k];
        dd.y += g * dy[k];
        dd.z += g * dz[k];
    }
    // d = v / |v|
    T proj = dot(d, dd);
    dp += (dd - d * proj) * (T(1) / len);
}

// --- one Gaussian against one pixel ----------------------------------------------------------------

// The exponent of the 2D Gaussian at offset (dx, dy) = mean - pixel: -1/2 d^T Q d.
template <class T>
SPLAT_HD T gaussian_power(T ca, T cb, T cc, T dx, T dy) {
    return T(-0.5) * (ca * dx * dx + cc * dy * dy) - cb * dx * dy;
}

}  // namespace splat
