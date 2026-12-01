#include "my_renderer/pipeline.h"
#include <algorithm>
#include <cmath>

namespace my_renderer {
    namespace {
        constexpr float AMBIENT = 0.15f;

        uint32_t mulColor(uint32_t c, float f) {
            uint8_t r = static_cast<uint8_t>(((c >> 16) & 0xFF) * f);
            uint8_t g = static_cast<uint8_t>(((c >>  8) & 0xFF) * f);
            uint8_t b = static_cast<uint8_t>(((c >>  0) & 0xFF) * f);
            return (static_cast<uint32_t>(r) << 16) | (static_cast<uint32_t>(g) << 8) | b | (c & 0xFF000000u);
        }

        // Flat (per-face) lighting from the clip-space face normal.
        float computeFaceLighting(const Vec4& va, const Vec4& vb, const Vec4& vc, const Vec3& lightDir) {
            Vec3 e1 = {vb.x - va.x, vb.y - va.y, vb.z - va.z};
            Vec3 e2 = {vc.x - va.x, vc.y - va.y, vc.z - va.z};
            Vec3 n = {
                e1.y * e2.z - e1.z * e2.y,
                e1.z * e2.x - e1.x * e2.z,
                e1.x * e2.y - e1.y * e2.x
            };
            float len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
            if (len < 1e-6f) return AMBIENT;
            float ndotl = (n.x * lightDir.x + n.y * lightDir.y + n.z * lightDir.z) / len;
            return AMBIENT + (1.0f - AMBIENT) * std::max(0.0f, ndotl);
        }

        inline float edgeFunction(float ax, float ay, float bx, float by, float cx, float cy) {
            return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
        }
    }

    TileGrid TileGrid::make(int width, int height, int tileSize) {
        TileGrid g;
        g.width = width;
        g.height = height;
        g.tileSize = std::max(1, tileSize);
        g.tilesX = (width + g.tileSize - 1) / g.tileSize;
        g.tilesY = (height + g.tileSize - 1) / g.tileSize;
        return g;
    }

    Tile TileGrid::tile(int index) const {
        int tx = index % tilesX;
        int ty = index / tilesX;
        Tile t;
        t.x0 = tx * tileSize;
        t.y0 = ty * tileSize;
        t.x1 = std::min(t.x0 + tileSize, width);
        t.y1 = std::min(t.y0 + tileSize, height);
        return t;
    }

    void transformVertices(const Vertex* in, Vec4* out, size_t begin, size_t end, const Mat4& mvp) {
        for (size_t i = begin; i < end; ++i) {
            out[i] = mvp * Vec4{in[i].position, 1.0f};
        }
    }

    bool setupTriangle(const Vec4& v1, const Vec4& v2, const Vec4& v3, const FrameParams& p,
        int width, int height, ScreenTri& t) {
        t.visible = 0;

        // Trivial frustum rejection: all three vertices outside the same plane.
        if (v1.w < p.nearPlane && v2.w < p.nearPlane && v3.w < p.nearPlane) return false;
        if (v1.w > p.farPlane && v2.w > p.farPlane && v3.w > p.farPlane) return false;
        if (v1.x >  v1.w && v2.x >  v2.w && v3.x >  v3.w) return false;
        if (v1.x < -v1.w && v2.x < -v2.w && v3.x < -v3.w) return false;
        if (v1.y >  v1.w && v2.y >  v2.w && v3.y >  v3.w) return false;
        if (v1.y < -v1.w && v2.y < -v2.w && v3.y < -v3.w) return false;

        // Triangles crossing the near plane are dropped (no near-plane clipping).
        if (v1.w < p.nearPlane || v2.w < p.nearPlane || v3.w < p.nearPlane) return false;

        const Vec4* v[3] = {&v1, &v2, &v3};
        for (int k = 0; k < 3; ++k) {
            float invW = 1.0f / v[k]->w;
            t.x[k] = (v[k]->x * invW + 1.0f) * 0.5f * width;
            t.y[k] = (-v[k]->y * invW + 1.0f) * 0.5f * height;
            t.z[k] = invW;
        }

        // Back-face / degenerate culling (counter-clockwise front faces).
        float area = edgeFunction(t.x[0], t.y[0], t.x[1], t.y[1], t.x[2], t.y[2]);
        if (!(area > 0.0f)) return false;
        t.invArea = 1.0f / area;

        float minXf = std::min({t.x[0], t.x[1], t.x[2]});
        float maxXf = std::max({t.x[0], t.x[1], t.x[2]});
        float minYf = std::min({t.y[0], t.y[1], t.y[2]});
        float maxYf = std::max({t.y[0], t.y[1], t.y[2]});

        // Clamp in float before converting so huge off-screen coordinates can't overflow int.
        t.minX = static_cast<int>(std::max(0.0f, minXf));
        t.maxX = static_cast<int>(std::min(static_cast<float>(width - 1), maxXf));
        t.minY = static_cast<int>(std::max(0.0f, minYf));
        t.maxY = static_cast<int>(std::min(static_cast<float>(height - 1), maxYf));
        if (maxXf < 0.0f || maxYf < 0.0f || t.minX > t.maxX || t.minY > t.maxY) return false;

        t.colour = mulColor(p.colour, computeFaceLighting(v1, v2, v3, p.lightDir));
        t.visible = 1;
        return true;
    }

    size_t setupTriangles(const uint32_t* indices, const Vec4* clip, size_t triBegin, size_t triEnd,
        const FrameParams& params, int width, int height, ScreenTri* out) {
        size_t visible = 0;
        for (size_t t = triBegin; t < triEnd; ++t) {
            const uint32_t* idx = indices + 3 * t;
            visible += setupTriangle(clip[idx[0]], clip[idx[1]], clip[idx[2]], params, width, height, out[t]);
        }
        return visible;
    }

    void binTriangles(const ScreenTri* tris, size_t begin, size_t end, const TileGrid& grid, TileBins& bins) {
        const int ts = grid.tileSize;
        for (size_t i = begin; i < end; ++i) {
            const ScreenTri& t = tris[i];
            if (!t.visible) continue;
            int tx0 = t.minX / ts, tx1 = t.maxX / ts;
            int ty0 = t.minY / ts, ty1 = t.maxY / ts;
            for (int ty = ty0; ty <= ty1; ++ty) {
                for (int tx = tx0; tx <= tx1; ++tx) {
                    bins[static_cast<size_t>(ty) * grid.tilesX + tx].push_back(static_cast<uint32_t>(i));
                }
            }
        }
    }

    void rasterizeTriangle(const ScreenTri& t, const Tile& clip, Framebuffer& fb) {
        int minX = std::max(t.minX, clip.x0);
        int maxX = std::min(t.maxX, clip.x1 - 1);
        int minY = std::max(t.minY, clip.y0);
        int maxY = std::min(t.maxY, clip.y1 - 1);
        if (minX > maxX || minY > maxY) return;

        const float x1 = t.x[0], y1 = t.y[0];
        const float x2 = t.x[1], y2 = t.y[1];
        const float x3 = t.x[2], y3 = t.y[2];

        // Edge function increments per pixel step in x and per row in y.
        const float stepX0 = y3 - y2, stepY0 = x2 - x3;
        const float stepX1 = y1 - y3, stepY1 = x3 - x1;
        const float stepX2 = y2 - y1, stepY2 = x1 - x2;

        const float px = minX + 0.5f, py = minY + 0.5f;
        float rowE0 = edgeFunction(x2, y2, x3, y3, px, py);
        float rowE1 = edgeFunction(x3, y3, x1, y1, px, py);
        float rowE2 = edgeFunction(x1, y1, x2, y2, px, py);

        const float z1 = t.z[0], z2 = t.z[1], z3 = t.z[2];
        const float invArea = t.invArea;
        const uint32_t colour = t.colour;
        uint32_t* color = fb.color.data();
        float* depth = fb.depth.data();
        const int width = fb.width;

        for (int y = minY; y <= maxY; ++y) {
            float e0 = rowE0, e1 = rowE1, e2 = rowE2;
            size_t index = static_cast<size_t>(y) * width + minX;
            for (int x = minX; x <= maxX; ++x) {
                if (e0 >= 0.0f && e1 >= 0.0f && e2 >= 0.0f) {
                    float w0 = e0 * invArea;
                    float w1 = e1 * invArea;
                    float w2 = 1.0f - w0 - w1;
                    float z = w0 * z1 + w1 * z2 + w2 * z3;
                    if (z > depth[index]) {
                        depth[index] = z;
                        color[index] = colour;
                    }
                }
                e0 += stepX0; e1 += stepX1; e2 += stepX2;
                ++index;
            }
            rowE0 += stepY0; rowE1 += stepY1; rowE2 += stepY2;
        }
    }

    void rasterizeTile(const ScreenTri* tris, const std::vector<uint32_t>& bin, const Tile& tile, Framebuffer& fb) {
        for (uint32_t i : bin) {
            rasterizeTriangle(tris[i], tile, fb);
        }
    }
}
