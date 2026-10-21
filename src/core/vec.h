// Small fixed-size vectors and matrices, templated on the scalar type.
//
// The per-Gaussian math (projection, covariance, spherical harmonics and their derivatives) is written
// once against these types and compiled three ways: in float on the GPU, in float on the CPU, and in
// double on the CPU, where finite differences check the analytic gradients to high precision.
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SPLAT_HD __host__ __device__ __forceinline__
#else
#define SPLAT_HD inline
#endif

namespace splat {

// Unqualified sqrt/exp/ceil in the templated math resolve to the float or double overloads.
using std::ceil;
using std::exp;
using std::sqrt;

template <class T>
struct Vec2 {
    T x = 0, y = 0;
    Vec2() = default;
    SPLAT_HD constexpr Vec2(T x_, T y_) : x(x_), y(y_) {}
};

template <class T>
struct Vec3 {
    T x = 0, y = 0, z = 0;
    Vec3() = default;
    SPLAT_HD constexpr Vec3(T x_, T y_, T z_) : x(x_), y(y_), z(z_) {}
    SPLAT_HD T operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    SPLAT_HD T& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
};

template <class T>
struct Vec4 {
    T x = 0, y = 0, z = 0, w = 0;
    Vec4() = default;
    SPLAT_HD constexpr Vec4(T x_, T y_, T z_, T w_) : x(x_), y(y_), z(z_), w(w_) {}
};

template <class T>
SPLAT_HD Vec2<T> operator+(Vec2<T> a, Vec2<T> b) { return {a.x + b.x, a.y + b.y}; }
template <class T>
SPLAT_HD Vec2<T> operator-(Vec2<T> a, Vec2<T> b) { return {a.x - b.x, a.y - b.y}; }
template <class T>
SPLAT_HD Vec2<T> operator*(Vec2<T> a, T s) { return {a.x * s, a.y * s}; }

template <class T>
SPLAT_HD Vec3<T> operator+(Vec3<T> a, Vec3<T> b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
template <class T>
SPLAT_HD Vec3<T> operator-(Vec3<T> a, Vec3<T> b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
template <class T>
SPLAT_HD Vec3<T> operator-(Vec3<T> a) { return {-a.x, -a.y, -a.z}; }
template <class T>
SPLAT_HD Vec3<T> operator*(Vec3<T> a, T s) { return {a.x * s, a.y * s, a.z * s}; }
template <class T>
SPLAT_HD Vec3<T> operator*(T s, Vec3<T> a) { return {a.x * s, a.y * s, a.z * s}; }
template <class T>
SPLAT_HD Vec3<T> operator*(Vec3<T> a, Vec3<T> b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
template <class T>
SPLAT_HD Vec3<T>& operator+=(Vec3<T>& a, Vec3<T> b) {
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    return a;
}
template <class T>
SPLAT_HD T dot(Vec3<T> a, Vec3<T> b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <class T>
SPLAT_HD Vec3<T> cross(Vec3<T> a, Vec3<T> b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
template <class T>
SPLAT_HD T length(Vec3<T> a) { return sqrt(dot(a, a)); }

// Row-major 3x3 matrix.
template <class T>
struct Mat3 {
    T m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

    SPLAT_HD static Mat3 zero() {
        Mat3 r;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) r.m[i][j] = 0;
        return r;
    }
    SPLAT_HD Vec3<T> operator*(Vec3<T> v) const {
        return {m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z, m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
                m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z};
    }
    SPLAT_HD Mat3 operator*(const Mat3& b) const {
        Mat3 r;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) r.m[i][j] = m[i][0] * b.m[0][j] + m[i][1] * b.m[1][j] + m[i][2] * b.m[2][j];
        return r;
    }
    SPLAT_HD Mat3 transpose() const {
        Mat3 r;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) r.m[i][j] = m[j][i];
        return r;
    }
    // Transpose times vector.
    SPLAT_HD Vec3<T> tmul(Vec3<T> v) const {
        return {m[0][0] * v.x + m[1][0] * v.y + m[2][0] * v.z, m[0][1] * v.x + m[1][1] * v.y + m[2][1] * v.z,
                m[0][2] * v.x + m[1][2] * v.y + m[2][2] * v.z};
    }
};

template <class T, class U>
SPLAT_HD Mat3<T> cast(const Mat3<U>& a) {
    Mat3<T> r;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) r.m[i][j] = T(a.m[i][j]);
    return r;
}
template <class T, class U>
SPLAT_HD Vec3<T> cast(Vec3<U> a) {
    return {T(a.x), T(a.y), T(a.z)};
}

using vec2 = Vec2<float>;
using vec3 = Vec3<float>;
using vec4 = Vec4<float>;
using mat3 = Mat3<float>;
using dvec3 = Vec3<double>;
using dmat3 = Mat3<double>;

}  // namespace splat
