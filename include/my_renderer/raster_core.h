#pragma once

// Per-pixel rasterization and shading code shared by the CPU backends and the
// CUDA backend. Everything here is plain data or RENDERER_HD functions, so the
// same source compiles for the host and, under nvcc, for the device. That keeps
// the GPU's output consistent with the CPU's.
//
// Rules for this file: no std::vector, no exceptions, no std:: algorithms
// (use the C maths functions such as floorf / sqrtf, which exist on both sides).

#include "my_renderer/linalg.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace my_renderer {
    // Screen positions are fixed point with this many fractional bits (1/256 pixel).
    constexpr int kSubpixelBits = 8;
    constexpr int64_t kSubpixelScale = int64_t(1) << kSubpixelBits;   // fixed-point units per pixel
    constexpr int64_t kSubpixelHalf = kSubpixelScale / 2;            // pixel centre offset
    constexpr float kAmbient = 0.15f;

    // A triangle after setup, ready for rasterization.
    struct ScreenTri {
        int32_t X[3], Y[3];     // fixed-point screen positions
        float z[3];             // 1/w per vertex (depth, larger is closer)
        float attr[3][5];       // (normal.xyz, u, v) * 1/w per vertex, for perspective-correct interpolation
        float invArea;          // 1 / (twice the signed area in fixed-point units)
        float light;            // flat lighting factor
        Vec3 diffuse;           // material colour
        int32_t texture;        // texture index, -1 if untextured or texturing disabled
        uint32_t flatColour;    // final colour when perPixel == 0
        int32_t minX, maxX;     // inclusive pixel bounding box, clamped to the screen
        int32_t minY, maxY;
        uint8_t perPixel;       // 1 if colour must be computed per pixel (smooth shading or texture)
        uint8_t smooth;         // 1 for per-pixel lighting
    };

    // Non-owning view of an RGB texture (0xAARRGGBB, row 0 = top), usable on host and device.
    struct TextureView {
        int width = 0;
        int height = 0;
        const uint32_t* texels = nullptr;

        // Bilinear sample with repeat wrapping. v = 0 is the bottom of the image, as in OBJ.
        RENDERER_HD Vec3 sample(float u, float v) const {
            if (!isfinite(u) || !isfinite(v)) u = v = 0.0f;
            float x = (u - floorf(u)) * width - 0.5f;
            float y = (1.0f - (v - floorf(v))) * height - 0.5f;
            float fx0 = floorf(x), fy0 = floorf(y);
            float fx = x - fx0, fy = y - fy0;
            int x0 = wrap(static_cast<int>(fx0), width), x1 = wrap(x0 + 1, width);
            int y0 = wrap(static_cast<int>(fy0), height), y1 = wrap(y0 + 1, height);
            uint32_t c00 = texels[static_cast<size_t>(y0) * width + x0];
            uint32_t c10 = texels[static_cast<size_t>(y0) * width + x1];
            uint32_t c01 = texels[static_cast<size_t>(y1) * width + x0];
            uint32_t c11 = texels[static_cast<size_t>(y1) * width + x1];
            return {channel(c00, c10, c01, c11, 16, fx, fy),
                    channel(c00, c10, c01, c11, 8, fx, fy),
                    channel(c00, c10, c01, c11, 0, fx, fy)};
        }

        private:
            RENDERER_HD static int wrap(int i, int n) {
                i %= n;
                return i < 0 ? i + n : i;
            }

            RENDERER_HD static float channel(uint32_t c00, uint32_t c10, uint32_t c01, uint32_t c11,
                int shift, float fx, float fy) {
                float a = static_cast<float>((c00 >> shift) & 0xFF), b = static_cast<float>((c10 >> shift) & 0xFF);
                float c = static_cast<float>((c01 >> shift) & 0xFF), d = static_cast<float>((c11 >> shift) & 0xFF);
                float top = a + (b - a) * fx;
                float bottom = c + (d - c) * fx;
                return (top + (bottom - top) * fy) * (1.0f / 255.0f);
            }
    };

    // Lambert diffuse plus ambient; `n` need not be normalised, `lightDir` must be.
    RENDERER_HD inline float lambert(const Vec3& n, const Vec3& lightDir) {
        float len2 = dot(n, n);
        if (len2 < 1e-24f) return kAmbient;
        float ndotl = dot(n, lightDir) / sqrtf(len2);
        return kAmbient + (1.0f - kAmbient) * (ndotl > 0.0f ? ndotl : 0.0f);
    }

    RENDERER_HD inline uint32_t toByte(float c) {
        c = c < 0.0f ? 0.0f : (c > 1.0f ? 1.0f : c);
        return static_cast<uint32_t>(c * 255.0f + 0.5f);
    }

    RENDERER_HD inline uint32_t packColour(float r, float g, float b) {
        return 0xFF000000u | (toByte(r) << 16) | (toByte(g) << 8) | toByte(b);
    }

    // Twice the signed area of (a, b, p) in fixed point; > 0 when p is left of a->b
    // (inside a counter-clockwise triangle on a y-down screen).
    RENDERER_HD inline int64_t edgeFunction(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t px, int64_t py) {
        return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
    }

    // Top-left fill rule: pixels exactly on an edge belong to the triangle only if
    // it is a top edge (horizontal, interior below) or a left edge (interior to the
    // right). Returns the bias added to the edge value so that "inside" is >= 0.
    RENDERER_HD inline int64_t fillBias(int64_t ax, int64_t ay, int64_t bx, int64_t by) {
        int64_t dx = bx - ax, dy = by - ay;
        bool topLeft = dy > 0 || (dy == 0 && dx < 0);
        return topLeft ? 0 : -1;
    }

    // Colour of a covered pixel with barycentric weights l0..l2 and interpolated depth z (= 1/w).
    RENDERER_HD inline uint32_t shadePixel(const ScreenTri& t, float l0, float l1, float l2, float z,
        const TextureView* textures, const Vec3& lightDir) {
        if (!t.perPixel) return t.flatColour;
        float r = t.diffuse.x, g = t.diffuse.y, b = t.diffuse.z;
        if (t.texture >= 0) {
            float invZ = 1.0f / z;
            float u = (l0 * t.attr[0][3] + l1 * t.attr[1][3] + l2 * t.attr[2][3]) * invZ;
            float v = (l0 * t.attr[0][4] + l1 * t.attr[1][4] + l2 * t.attr[2][4]) * invZ;
            Vec3 s = textures[t.texture].sample(u, v);
            r *= s.x; g *= s.y; b *= s.z;
        }
        float light = t.light;
        if (t.smooth) {
            // Direction only, so the common 1/z factor can be skipped.
            Vec3 n = {
                l0 * t.attr[0][0] + l1 * t.attr[1][0] + l2 * t.attr[2][0],
                l0 * t.attr[0][1] + l1 * t.attr[1][1] + l2 * t.attr[2][1],
                l0 * t.attr[0][2] + l1 * t.attr[1][2] + l2 * t.attr[2][2]
            };
            light = lambert(n, lightDir);
        }
        return packColour(r * light, g * light, b * light);
    }
}
