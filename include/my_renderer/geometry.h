#pragma once

#include "my_renderer/linalg.h"

namespace my_renderer {
    struct Vertex {
        Vec3 position;
        Vec3 normal;
        Vec2 texCoord;
    };

    inline bool clipLineNear(Vec4& v1, Vec4& v2, float nearPlane) {
        float w1 = v1.w;
        float w2 = v2.w;

        if (w1 < nearPlane && w2 < nearPlane) return false;
        if (w1 >= nearPlane && w2 >= nearPlane) return true;

        float t = (nearPlane - w1) / (w2 - w1);

        if (w1 < nearPlane) {
            v1.x = v1.x + t * (v2.x - v1.x);
            v1.y = v1.y + t * (v2.y - v1.y);
            v1.z = v1.z + t * (v2.z - v1.z);
            v1.w = nearPlane;
        } else {
            v2.x = v1.x + t * (v2.x - v1.x);
            v2.y = v1.y + t * (v2.y - v1.y);
            v2.z = v1.z + t * (v2.z - v1.z);
            v2.w = nearPlane;
        }

        return true;
    }

    inline Vec4 perspectiveDivide(const Vec4& clip) {
        return Vec4 {clip.x / clip.w, clip.y / clip.w, clip.z / clip.w, clip.w};
    }
}
