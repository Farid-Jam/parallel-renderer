#pragma once

#include <cmath>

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
        Vec4() : x(0), y(0), z(0), w(0) {}
        Vec4(float x, float y, float z, float w) : x(x), y(y), z(z), w(w) {}
        Vec4(const Vec3& v, float w) : x(v.x), y(v.y), z(v.z), w(w) {}
    };

    struct Mat4 {
        float m[4][4];
    };

    inline Mat4 operator*(const Mat4& A, const Mat4& B) {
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

    inline Vec4 operator*(const Mat4& M, const Vec4 v) {
        Vec4 res{};
        for (int i = 0; i < 4; ++i) {
            res.data[i] = M.m[i][0] * v.x + M.m[i][1]* v.y + M.m[i][2] * v.z + M.m[i][3] * v.w;
        }
        return res;
    }

    inline Vec3 operator*(const Vec3& v, const float k) {
        return Vec3 {v.x * k, v.y * k, v.z * k};
    }

    inline Vec3 operator+(const Vec3& v1, const Vec3& v2) {
        return Vec3 {v1.x + v2.x, v1.y + v2.y, v1.z + v2.z};
    }

    inline Vec3 operator-(const Vec3& v1, const Vec3& v2) {
        return Vec3 {v1.x - v2.x, v1.y - v2.y, v1.z - v2.z};
    }

    inline float dot(const Vec4& v1, const Vec4& v2) {
        float product{};
        for (int i = 0; i < 4; ++i) {
            product += v1.data[i] * v2.data[i];
        }
        return product;
    }

    inline float dot(const Vec4& v1, const Vec3& v2) {
        return v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
    }

    inline float dot(const Vec3& v1, const Vec3& v2) {
        return v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
    }

    inline Vec3 normalize(const Vec3& v) {
        float norm = sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
        return Vec3 {v.x / norm, v.y / norm, v.z / norm};
    }

    inline Vec3 cross(const Vec3& v1, const Vec3& v2) {
        return Vec3 {v1.y * v2.z - v2.y * v1.z, v1.z * v2.x - v2.z * v1.x, v1.x * v2.y - v2.x * v1.y};
    }

    inline Vec4 cross(const Vec4& v1, const Vec4& v2) {
        return Vec4 {v1.y * v2.z - v2.y * v1.z, v1.z * v2.x - v2.z * v1.x, v1.x * v2.y - v2.x * v1.y, 0};
    }

    constexpr inline Mat4 identity() {
        return Mat4 {{
            {1.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 1.0f}
        }};
    }

    inline float toRadians(float degrees) {
        return degrees * M_PI / 180;
    }
}