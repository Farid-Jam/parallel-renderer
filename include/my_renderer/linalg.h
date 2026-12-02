#pragma once

#include <cmath>

// Marks functions callable from both host and CUDA device code; empty for normal compilers.
#ifndef RENDERER_HD
#  if defined(__CUDACC__)
#    define RENDERER_HD __host__ __device__
#  else
#    define RENDERER_HD
#  endif
#endif

namespace my_renderer {
    struct Vec2 {
        float x, y;
    };

    struct Vec3 {
        float x, y, z;
    };

    struct Vec4 {
        union {
            struct { float x, y, z, w; };
            float data[4];
        };
        RENDERER_HD Vec4() : x(0), y(0), z(0), w(0) {}
        RENDERER_HD Vec4(float x, float y, float z, float w) : x(x), y(y), z(z), w(w) {}
        RENDERER_HD Vec4(const Vec3& v, float w) : x(v.x), y(v.y), z(v.z), w(w) {}
    };

    struct Mat4 {
        float m[4][4];
    };

    RENDERER_HD inline Mat4 operator*(const Mat4& A, const Mat4& B) {
        Mat4 res{};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                for (int k = 0; k < 4; ++k) {
                    res.m[i][j] += A.m[i][k] * B.m[k][j];
                }
            }
        }
        return res;
    }

    RENDERER_HD inline Vec4 operator*(const Mat4& M, const Vec4 v) {
        Vec4 res{};
        for (int i = 0; i < 4; ++i) {
            res.data[i] = M.m[i][0] * v.x + M.m[i][1]* v.y + M.m[i][2] * v.z + M.m[i][3] * v.w;
        }
        return res;
    }

    RENDERER_HD inline Vec3 operator*(const Vec3& v, const float k) {
        return Vec3 {v.x * k, v.y * k, v.z * k};
    }

    RENDERER_HD inline Vec3 operator+(const Vec3& v1, const Vec3& v2) {
        return Vec3 {v1.x + v2.x, v1.y + v2.y, v1.z + v2.z};
    }

    RENDERER_HD inline Vec3 operator-(const Vec3& v1, const Vec3& v2) {
        return Vec3 {v1.x - v2.x, v1.y - v2.y, v1.z - v2.z};
    }

    RENDERER_HD inline float dot(const Vec4& v1, const Vec4& v2) {
        float product{};
        for (int i = 0; i < 4; ++i) {
            product += v1.data[i] * v2.data[i];
        }
        return product;
    }

    RENDERER_HD inline float dot(const Vec4& v1, const Vec3& v2) {
        return v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
    }

    RENDERER_HD inline float dot(const Vec3& v1, const Vec3& v2) {
        return v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
    }

    RENDERER_HD inline Vec3 normalize(const Vec3& v) {
        float norm = sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
        return Vec3 {v.x / norm, v.y / norm, v.z / norm};
    }

    RENDERER_HD inline Vec3 cross(const Vec3& v1, const Vec3& v2) {
        return Vec3 {v1.y * v2.z - v2.y * v1.z, v1.z * v2.x - v2.z * v1.x, v1.x * v2.y - v2.x * v1.y};
    }

    RENDERER_HD inline Vec4 cross(const Vec4& v1, const Vec4& v2) {
        return Vec4 {v1.y * v2.z - v2.y * v1.z, v1.z * v2.x - v2.z * v1.x, v1.x * v2.y - v2.x * v1.y, 0};
    }

    RENDERER_HD constexpr inline Mat4 identity() {
        return Mat4 {{
            {1.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 1.0f}
        }};
    }

    // Inverse-transpose of the upper-left 3x3 of `m` (for transforming normals),
    // returned as a Mat4 with no translation.
    RENDERER_HD inline Mat4 normalMatrix(const Mat4& m) {
        float a = m.m[0][0], b = m.m[0][1], c = m.m[0][2];
        float d = m.m[1][0], e = m.m[1][1], f = m.m[1][2];
        float g = m.m[2][0], h = m.m[2][1], i = m.m[2][2];
        // Cofactor matrix; inverse-transpose = cofactors / determinant.
        float c00 = e * i - f * h, c01 = -(d * i - f * g), c02 = d * h - e * g;
        float c10 = -(b * i - c * h), c11 = a * i - c * g, c12 = -(a * h - b * g);
        float c20 = b * f - c * e, c21 = -(a * f - c * d), c22 = a * e - b * d;
        float det = a * c00 + b * c01 + c * c02;
        float s = det != 0.0f ? 1.0f / det : 0.0f;
        return Mat4 {{
            {c00 * s, c01 * s, c02 * s, 0.0f},
            {c10 * s, c11 * s, c12 * s, 0.0f},
            {c20 * s, c21 * s, c22 * s, 0.0f},
            {0.0f, 0.0f, 0.0f, 1.0f}
        }};
    }

    RENDERER_HD inline float toRadians(float degrees) {
        return degrees * M_PI / 180;
    }
}