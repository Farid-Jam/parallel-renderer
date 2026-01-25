#pragma once

#include "my_renderer/linalg.h"
#include <cmath>

namespace my_renderer {
    inline Mat4 translate(float tx, float ty, float tz) {
        return Mat4 {{
            {1.0f, 0.0f, 0.0f, tx},
            {0.0f, 1.0f, 0.0f, ty},
            {0.0f, 0.0f, 1.0f, tz},
            {0.0f, 0.0f, 0.0f, 1.0f}
        }};
    }

    inline Mat4 scale(float sx, float sy, float sz) {
        return Mat4 {{
            {sx, 0.0f, 0.0f, 0.0f},
            {0.0f, sy, 0.0f, 0.0f},
            {0.0f, 0.0f, sz, 0.0f},
            {0.0f, 0.0f, 0.0f, 1.0f}
        }};
    }

    inline Mat4 rotateY(float angle_degree) {
        float radians = M_PI / 180 * angle_degree;
        float cos = cosf(radians);
        float sin = sinf(radians);
        return Mat4 {{
            {cos, 0.0f, sin, 0.0f},
            {0.0f, 1.0f, 0.0f, 0.0f},
            {-sin, 0.0f, cos, 0.0f},
            {0.0f, 0.0f, 0.0f, 1.0f}
        }};
    }

    inline Mat4 rotateX(float angle_degree) {
        float radians = M_PI / 180 * angle_degree;
        float cos = cosf(radians);
        float sin = sinf(radians);
        return Mat4 {{
            {1.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, cos, -sin, 0.0f},
            {0.0f, sin, cos, 0.0f},
            {0.0f, 0.0f, 0.0f, 1.0f}
        }};
    }

    inline Mat4 project(float degreesFOV, float far, float near, float aspect) {
        float tan = 1.0f / tanf((degreesFOV * M_PI / 180) * 0.5f);
        return Mat4 {{
            {tan / aspect, 0.0f, 0.0f, 0.0f},
            {0.0f, tan, 0.0f, 0.0f},
            {0.0f, 0.0f, -(far + near) / (far - near), -2 * near * far / (far - near)},
            {0.0f, 0.0f, -1.0f, 0.0f}
        }};
    }

    inline Mat4 lookAt(const Vec3& position, const Vec3& target, const Vec3& upVector) {
        Vec3 f = normalize(target - position); 
        Vec3 r = normalize(cross(f, upVector));
        Vec3 u = cross(r, f);

        return Mat4 {{
            { r.x, r.y, r.z, -dot(r, position)},
            { u.x, u.y, u.z, -dot(u, position)},
            {-f.x, -f.y, -f.z, dot(f, position)},
            { 0.0f, 0.0f, 0.0f, 1.0f}
        }};
    }
}