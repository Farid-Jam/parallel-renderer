#pragma once

// Per-vertex, per-triangle and per-pixel pipeline code shared by the CPU
// backends and the CUDA backend. Everything here is plain data or RENDERER_HD functions, so the
// same source compiles for the host and, under nvcc, for the device. That keeps
// the GPU's output consistent with the CPU's.
//
// Rules for this file: no std::vector, no exceptions, no std:: algorithms
// (use the C maths functions such as floorf / sqrtf, which exist on both sides).

#include "my_renderer/geometry.h"
#include "my_renderer/linalg.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace my_renderer {
    // Screen positions are fixed point with this many fractional bits (1/256 pixel).
    constexpr int kSubpixelBits = 8;
    constexpr int64_t kSubpixelScale = int64_t(1) << kSubpixelBits;   // fixed-point units per pixel
    constexpr int64_t kSubpixelHalf = kSubpixelScale / 2;            // pixel centre offset
    // Lighting: hemisphere ambient (a soft sky light that reaches every surface,
    // brighter on surfaces facing up than down) plus one directional "sun".
    constexpr float kAmbientSky = 0.50f;      // ambient on a surface facing straight up
    constexpr float kAmbientGround = 0.25f;   // ambient on a surface facing straight down
    constexpr float kSunStrength = 0.60f;     // added on a surface facing the sun

    // Geometry is clipped to |x|, |y| <= kGuardBand * w. Inside that band triangles
    // are only clamped to the screen by their bounding box; the band keeps
    // fixed-point coordinates small enough that edge functions fit in int64.
    constexpr float kGuardBand = 8.0f;
    constexpr int kMaxClipVerts = 3 + 5;   // each of the 5 clip planes adds at most one vertex

    // Output of the transform stage for one vertex.
    struct ClipVertex {
        Vec4 clip;      // clip-space position
        Vec3 world;     // world-space position (for face normals)
        Vec3 normal;    // world-space unit normal
        Vec2 uv;
    };

    // The parts of a material the pipeline needs, as plain data.
    struct MaterialView {
        Vec3 diffuse;
        int32_t texture;            // diffuse texture, -1 = none
        Vec3 emission;              // Ke, added on top of the lit colour
        int32_t emissionTexture;    // map_Ke, -1 = none
        int32_t alphaTexture;       // map_d cut-out mask, -1 = none; such materials are double-sided
    };

    // Per-frame setup constants, as plain data.
    struct SetupParams {
        float nearPlane;
        float farPlane;
        Vec3 lightDir;      // normalised, world space
        int width, height;
        uint8_t smooth;     // per-pixel lighting
        uint8_t textures;   // texturing enabled
    };

    // A triangle after setup, ready for rasterization.
    struct ScreenTri {
        int32_t X[3], Y[3];     // fixed-point screen positions
        float z[3];             // 1/w per vertex (depth, larger is closer)
        float attr[3][5];       // (normal.xyz, u, v) * 1/w per vertex, for perspective-correct interpolation
        float invArea;          // 1 / (twice the signed area in fixed-point units)
        float light;            // flat lighting factor
        Vec3 diffuse;           // material colour
        int32_t texture;        // texture index, -1 if untextured or texturing disabled
        Vec3 emission;          // emitted colour (Ke)
        int32_t emissionTexture;// emission texture (map_Ke), -1 = none
        int32_t alphaTexture;   // cut-out mask (map_d), -1 = none
        uint32_t flatColour;    // final colour when perPixel == 0
        int32_t minX, maxX;     // inclusive pixel bounding box, clamped to the screen
        int32_t minY, maxY;
        uint8_t perPixel;       // 1 if colour must be computed per pixel (smooth shading or any texture)
        uint8_t smooth;         // 1 for per-pixel lighting
    };

    // Deterministic log2 for mip level selection: exact exponent (frexpf) plus a
    // quadratic fit of log2 on the mantissa (error < 0.005). Built from IEEE basic
    // operations only, so host and device agree bit for bit (library log2f doesn't).
    RENDERER_HD inline float log2Approx(float x) {
        int e = 0;
        float m = frexpf(x, &e);          // x = m * 2^e, m in [0.5, 1)
        float t = 2.0f * m - 1.0f;        // x = (1 + t) * 2^(e - 1), t in [0, 1)
        return static_cast<float>(e - 1) + t + 0.346607f * t * (1.0f - t);
    }

    // Non-owning view of a texture (0xAARRGGBB, row 0 = top) and its mipmap chain,
    // usable on host and device. Level 0 is (width, height, texels); level k > 0 starts
    // at texels + levelOffset[k] with size levelWidth[k] x levelHeight[k].
    struct TextureView {
        static constexpr int kMaxLevels = 16;

        int width = 0;
        int height = 0;
        const uint32_t* texels = nullptr;
        uint8_t hasAlpha = 0;       // image has an alpha channel (used as the cut-out mask)
        int levelCount = 1;         // 1 = no mipmaps
        int levelWidth[kMaxLevels];
        int levelHeight[kMaxLevels];
        uint32_t levelOffset[kMaxLevels];

        // Bilinear sample of level 0 with repeat wrapping. v = 0 is the bottom of the image, as in OBJ.
        RENDERER_HD Vec3 sample(float u, float v) const { return bilinear(texels, width, height, u, v); }

        // Trilinear sample: blends the two mip levels around `lod` (0 = full resolution).
        RENDERER_HD Vec3 sampleLod(float u, float v, float lod) const {
            if (levelCount <= 1 || !(lod > 0.0f)) return sample(u, v);
            int l0; float f;
            splitLod(lod, l0, f);
            Vec3 a = level(l0, u, v);
            if (f == 0.0f) return a;
            Vec3 b = level(l0 + 1, u, v);
            return {a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f, a.z + (b.z - a.z) * f};
        }

        // Cut-out mask value in [0, 1]: the alpha channel if the image has one, else red
        // (greyscale masks such as the Bistro's *_mask.png).
        RENDERER_HD float sampleMask(float u, float v) const {
            return bilinearChannel(texels, width, height, u, v, maskShift());
        }

        RENDERER_HD float sampleMaskLod(float u, float v, float lod) const {
            if (levelCount <= 1 || !(lod > 0.0f)) return sampleMask(u, v);
            int l0; float f;
            splitLod(lod, l0, f);
            float a = levelMask(l0, u, v);
            if (f == 0.0f) return a;
            float b = levelMask(l0 + 1, u, v);
            return a + (b - a) * f;
        }

        private:
            RENDERER_HD int maskShift() const { return hasAlpha ? 24 : 16; }

            // Integer level and blend fraction, clamped to the chain.
            RENDERER_HD void splitLod(float lod, int& l0, float& f) const {
                const float maxLod = static_cast<float>(levelCount - 1);
                if (lod >= maxLod) { l0 = levelCount - 1; f = 0.0f; return; }
                float fl = floorf(lod);
                l0 = static_cast<int>(fl);
                f = lod - fl;
            }

            RENDERER_HD Vec3 level(int k, float u, float v) const {
                if (k == 0) return sample(u, v);
                return bilinear(texels + levelOffset[k], levelWidth[k], levelHeight[k], u, v);
            }

            RENDERER_HD float levelMask(int k, float u, float v) const {
                if (k == 0) return sampleMask(u, v);
                return bilinearChannel(texels + levelOffset[k], levelWidth[k], levelHeight[k], u, v, maskShift());
            }

            // Texel coordinates and weights of a bilinear footprint.
            RENDERER_HD static void footprint(int w, int h, float u, float v, int& x0, int& x1, int& y0, int& y1,
                float& fx, float& fy) {
                if (!isfinite(u) || !isfinite(v)) u = v = 0.0f;
                float x = (u - floorf(u)) * w - 0.5f;
                float y = (1.0f - (v - floorf(v))) * h - 0.5f;
                float fx0 = floorf(x), fy0 = floorf(y);
                fx = x - fx0; fy = y - fy0;
                x0 = wrap(static_cast<int>(fx0), w); x1 = wrap(x0 + 1, w);
                y0 = wrap(static_cast<int>(fy0), h); y1 = wrap(y0 + 1, h);
            }

            RENDERER_HD static Vec3 bilinear(const uint32_t* base, int w, int h, float u, float v) {
                int x0, x1, y0, y1; float fx, fy;
                footprint(w, h, u, v, x0, x1, y0, y1, fx, fy);
                uint32_t c00 = base[static_cast<size_t>(y0) * w + x0];
                uint32_t c10 = base[static_cast<size_t>(y0) * w + x1];
                uint32_t c01 = base[static_cast<size_t>(y1) * w + x0];
                uint32_t c11 = base[static_cast<size_t>(y1) * w + x1];
                return {channel(c00, c10, c01, c11, 16, fx, fy),
                        channel(c00, c10, c01, c11, 8, fx, fy),
                        channel(c00, c10, c01, c11, 0, fx, fy)};
            }

            RENDERER_HD static float bilinearChannel(const uint32_t* base, int w, int h, float u, float v, int shift) {
                int x0, x1, y0, y1; float fx, fy;
                footprint(w, h, u, v, x0, x1, y0, y1, fx, fy);
                return channel(base[static_cast<size_t>(y0) * w + x0], base[static_cast<size_t>(y0) * w + x1],
                    base[static_cast<size_t>(y1) * w + x0], base[static_cast<size_t>(y1) * w + x1], shift, fx, fy);
            }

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

    // Light reaching a surface with normal `n` (need not be normalised; world space, y up):
    // hemisphere ambient blended by how much the surface faces up, plus Lambert diffuse
    // from the sun direction `lightDir` (normalised, pointing towards the light).
    RENDERER_HD inline float lambert(const Vec3& n, const Vec3& lightDir) {
        float len2 = dot(n, n);
        if (len2 < 1e-24f) return 0.5f * (kAmbientSky + kAmbientGround);
        float invLen = 1.0f / sqrtf(len2);
        float up = 0.5f + 0.5f * (n.y * invLen);    // 1 facing up, 0 facing down
        float ambient = kAmbientGround + (kAmbientSky - kAmbientGround) * up;
        float ndotl = dot(n, lightDir) * invLen;
        return ambient + kSunStrength * (ndotl > 0.0f ? ndotl : 0.0f);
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

    // Perspective-correct texture coordinates at barycentric weights l0..l2, depth z (= 1/w).
    RENDERER_HD inline void interpolateUV(const ScreenTri& t, float l0, float l1, float l2, float z, float& u, float& v) {
        float invZ = 1.0f / z;
        u = (l0 * t.attr[0][3] + l1 * t.attr[1][3] + l2 * t.attr[2][3]) * invZ;
        v = (l0 * t.attr[0][4] + l1 * t.attr[1][4] + l2 * t.attr[2][4]) * invZ;
    }

    // Screen-space derivatives of (u, v) at a point with coordinates (u, v) and depth z,
    // per pixel step in x and y. u = A / z with A and z linear in screen space, so
    // du/dx = (dA/dx - u * dz/dx) / z.
    struct UVDerivatives { float dudx, dvdx, dudy, dvdy; };

    RENDERER_HD inline UVDerivatives uvDerivatives(const ScreenTri& t, float u, float v, float z) {
        // Barycentric weight i changes by (edge i's x / y gradient) * invArea per pixel.
        const float s = static_cast<float>(kSubpixelScale) * t.invArea;
        const float dl0dx = static_cast<float>(t.Y[2] - t.Y[1]) * s, dl0dy = static_cast<float>(t.X[1] - t.X[2]) * s;
        const float dl1dx = static_cast<float>(t.Y[0] - t.Y[2]) * s, dl1dy = static_cast<float>(t.X[2] - t.X[0]) * s;
        const float dl2dx = static_cast<float>(t.Y[1] - t.Y[0]) * s, dl2dy = static_cast<float>(t.X[0] - t.X[1]) * s;
        const float dzdx = dl0dx * t.z[0] + dl1dx * t.z[1] + dl2dx * t.z[2];
        const float dzdy = dl0dy * t.z[0] + dl1dy * t.z[1] + dl2dy * t.z[2];
        const float dAudx = dl0dx * t.attr[0][3] + dl1dx * t.attr[1][3] + dl2dx * t.attr[2][3];
        const float dAudy = dl0dy * t.attr[0][3] + dl1dy * t.attr[1][3] + dl2dy * t.attr[2][3];
        const float dAvdx = dl0dx * t.attr[0][4] + dl1dx * t.attr[1][4] + dl2dx * t.attr[2][4];
        const float dAvdy = dl0dy * t.attr[0][4] + dl1dy * t.attr[1][4] + dl2dy * t.attr[2][4];
        const float invZ = 1.0f / z;
        return {(dAudx - u * dzdx) * invZ, (dAvdx - v * dzdx) * invZ,
                (dAudy - u * dzdy) * invZ, (dAvdy - v * dzdy) * invZ};
    }

    // Mip level for a texture of size w x h: log2 of the larger of the x and y footprints in texels.
    RENDERER_HD inline float mipLod(const UVDerivatives& d, const TextureView& tex) {
        if (tex.levelCount <= 1) return 0.0f;
        const float w = static_cast<float>(tex.width), h = static_cast<float>(tex.height);
        const float ax = d.dudx * w, ay = d.dvdx * h, bx = d.dudy * w, by = d.dvdy * h;
        const float lx = ax * ax + ay * ay, ly = bx * bx + by * by;
        const float rho2 = lx > ly ? lx : ly;
        if (!(rho2 > 1.0f)) return 0.0f;        // magnified (or NaN): full resolution
        return 0.5f * log2Approx(rho2);
    }

    constexpr float kAlphaCutoff = 0.5f;

    // False if the point is cut out by the material's mask (it then writes neither colour nor depth).
    RENDERER_HD inline bool alphaTest(const ScreenTri& t, float l0, float l1, float l2, float z,
        const TextureView* textures) {
        if (t.alphaTexture < 0) return true;
        float u, v;
        interpolateUV(t, l0, l1, l2, z, u, v);
        const TextureView& mask = textures[t.alphaTexture];
        const float lod = mask.levelCount > 1 ? mipLod(uvDerivatives(t, u, v, z), mask) : 0.0f;
        return mask.sampleMaskLod(u, v, lod) >= kAlphaCutoff;
    }

    // Colour of a covered pixel with barycentric weights l0..l2 and interpolated depth z (= 1/w).
    RENDERER_HD inline uint32_t shadePixel(const ScreenTri& t, float l0, float l1, float l2, float z,
        const TextureView* textures, const Vec3& lightDir) {
        if (!t.perPixel) return t.flatColour;
        float r = t.diffuse.x, g = t.diffuse.y, b = t.diffuse.z;
        float u = 0.0f, v = 0.0f;
        UVDerivatives d = {0.0f, 0.0f, 0.0f, 0.0f};
        if (t.texture >= 0 || t.emissionTexture >= 0) {
            interpolateUV(t, l0, l1, l2, z, u, v);
            const bool mips = (t.texture >= 0 && textures[t.texture].levelCount > 1)
                || (t.emissionTexture >= 0 && textures[t.emissionTexture].levelCount > 1);
            if (mips) d = uvDerivatives(t, u, v, z);
        }
        if (t.texture >= 0) {
            const TextureView& tex = textures[t.texture];
            Vec3 s = tex.sampleLod(u, v, mipLod(d, tex));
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
        float er = t.emission.x, eg = t.emission.y, eb = t.emission.z;
        if (t.emissionTexture >= 0) {
            const TextureView& tex = textures[t.emissionTexture];
            Vec3 e = tex.sampleLod(u, v, mipLod(d, tex));
            er *= e.x; eg *= e.y; eb *= e.z;
        }
        return packColour(r * light + er, g * light + eg, b * light + eb);
    }

    // ------------------------------------------------------------------ background

    // Optional sky behind the scene: a gradient from `horizon` (at and below eye level)
    // to `zenith` (straight up), chosen per pixel from the world-space view ray.
    struct SkyGradient {
        uint8_t enabled = 0;
        Vec3 forward;   // view ray through the screen centre
        Vec3 rayDx;     // ray change per unit of NDC x (right * tan(fov/2) * aspect)
        Vec3 rayDy;     // ray change per unit of NDC y (up * tan(fov/2))
        Vec3 horizon;   // RGB in [0, 1]
        Vec3 zenith;
    };

    // Background colour of pixel (px, py) on a w x h screen: the sky gradient if enabled,
    // otherwise the flat colour.
    RENDERER_HD inline uint32_t backgroundAt(const SkyGradient& sky, uint32_t flat, int px, int py, int w, int h) {
        if (!sky.enabled) return flat;
        const float nx = (static_cast<float>(px) + 0.5f) * 2.0f / static_cast<float>(w) - 1.0f;
        const float ny = 1.0f - (static_cast<float>(py) + 0.5f) * 2.0f / static_cast<float>(h);
        const Vec3 d = sky.forward + sky.rayDx * nx + sky.rayDy * ny;
        const float up = d.y / sqrtf(dot(d, d));             // sine of the ray's elevation
        float t = up * 1.6f;                                   // reach full sky colour well before straight up
        t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
        return packColour(sky.horizon.x + (sky.zenith.x - sky.horizon.x) * t,
                          sky.horizon.y + (sky.zenith.y - sky.horizon.y) * t,
                          sky.horizon.z + (sky.zenith.z - sky.horizon.z) * t);
    }

    // ------------------------------------------------------------------ MSAA

    constexpr int kMsaaSamples = 4;

    // 4x rotated-grid sample positions, relative to the pixel centre, in fixed-point
    // units (1/256 pixel): (-1/8, -3/8), (3/8, -1/8), (-3/8, 1/8), (1/8, 3/8).
    RENDERER_HD inline void msaaOffset(int s, int64_t& ox, int64_t& oy) {
        switch (s) {
            case 0: ox = -32; oy = -96; break;
            case 1: ox = 96; oy = -32; break;
            case 2: ox = -96; oy = 32; break;
            default: ox = 32; oy = 96; break;
        }
    }

    // Per-triangle constants for evaluating the three edge functions at sample positions.
    struct EdgeSetup {
        int64_t bias[3];    // top-left fill rule bias per edge
        int64_t ddx[3];     // edge value change per fixed-point unit in x
        int64_t ddy[3];     // ... and in y
        int64_t reach[3];   // largest change of the edge value from the centre to any sample
    };

    RENDERER_HD inline EdgeSetup edgeSetup(const ScreenTri& t) {
        EdgeSetup es;
        const int64_t X[3] = {t.X[0], t.X[1], t.X[2]}, Y[3] = {t.Y[0], t.Y[1], t.Y[2]};
        // Edge i is opposite vertex i: E0 = (v1, v2), E1 = (v2, v0), E2 = (v0, v1).
        const int a[3] = {1, 2, 0}, b[3] = {2, 0, 1};
        for (int i = 0; i < 3; ++i) {
            es.bias[i] = fillBias(X[a[i]], Y[a[i]], X[b[i]], Y[b[i]]);
            es.ddx[i] = Y[b[i]] - Y[a[i]];
            es.ddy[i] = -(X[b[i]] - X[a[i]]);
            // Sample offsets are at most 96 units in x and y (msaaOffset).
            es.reach[i] = 96 * ((es.ddx[i] < 0 ? -es.ddx[i] : es.ddx[i]) + (es.ddy[i] < 0 ? -es.ddy[i] : es.ddy[i]));
        }
        return es;
    }

    // One triangle at one pixel with 4x MSAA. e0..e2 are the edge values at the pixel
    // centre (without fill-rule bias). Coverage, depth and the cut-out test are per
    // sample; the colour is computed once (at the centre if it is covered, otherwise at
    // the first covered sample) and stored in every sample the triangle wins.
    RENDERER_HD inline void msaaPixel(const ScreenTri& t, const EdgeSetup& es, int64_t e0, int64_t e1, int64_t e2,
        const TextureView* textures, const Vec3& lightDir, float* depth, uint32_t* colour) {
        const int64_t c0 = e0 + es.bias[0], c1 = e1 + es.bias[1], c2 = e2 + es.bias[2];
        // Fast reject: some edge excludes every sample of this pixel.
        if (c0 + es.reach[0] < 0 || c1 + es.reach[1] < 0 || c2 + es.reach[2] < 0) return;
        // Fast accept: every edge includes every sample, so per-sample coverage tests can be skipped.
        const bool allInside = c0 - es.reach[0] >= 0 && c1 - es.reach[1] >= 0 && c2 - es.reach[2] >= 0;

        // Cut-out mask: one mip level per pixel (from the centre), sampled at each covered sample.
        const TextureView* mask = (t.perPixel && t.alphaTexture >= 0) ? &textures[t.alphaTexture] : nullptr;
        float maskLod = 0.0f;
        bool maskLodReady = false;

        bool wins[kMsaaSamples];
        bool any = false;
        float sl0 = 0.0f, sl1 = 0.0f, sl2 = 0.0f, sz = 0.0f;   // first winning sample
        for (int s = 0; s < kMsaaSamples; ++s) {
            wins[s] = false;
            int64_t ox, oy;
            msaaOffset(s, ox, oy);
            const int64_t s0 = e0 + ox * es.ddx[0] + oy * es.ddy[0];
            const int64_t s1 = e1 + ox * es.ddx[1] + oy * es.ddy[1];
            const int64_t s2 = e2 + ox * es.ddx[2] + oy * es.ddy[2];
            if (!allInside && ((s0 + es.bias[0]) | (s1 + es.bias[1]) | (s2 + es.bias[2])) < 0) continue;
            const float l0 = static_cast<float>(s0) * t.invArea;
            const float l1 = static_cast<float>(s1) * t.invArea;
            const float l2 = static_cast<float>(s2) * t.invArea;
            const float z = l0 * t.z[0] + l1 * t.z[1] + l2 * t.z[2];
            if (!(z > depth[s])) continue;
            if (mask) {
                float u, v;
                interpolateUV(t, l0, l1, l2, z, u, v);
                if (!maskLodReady) {
                    if (mask->levelCount > 1) {
                        // Derivatives at the pixel centre (fall back to this sample if the centre is degenerate).
                        const float cl0 = static_cast<float>(e0) * t.invArea, cl1 = static_cast<float>(e1) * t.invArea;
                        const float cl2 = static_cast<float>(e2) * t.invArea;
                        const float cz = cl0 * t.z[0] + cl1 * t.z[1] + cl2 * t.z[2];
                        if (cz > 0.0f) {
                            float cu, cv;
                            interpolateUV(t, cl0, cl1, cl2, cz, cu, cv);
                            maskLod = mipLod(uvDerivatives(t, cu, cv, cz), *mask);
                        } else {
                            maskLod = mipLod(uvDerivatives(t, u, v, z), *mask);
                        }
                    }
                    maskLodReady = true;
                }
                if (mask->sampleMaskLod(u, v, maskLod) < kAlphaCutoff) continue;
            }
            depth[s] = z;
            wins[s] = true;
            if (!any) { sl0 = l0; sl1 = l1; sl2 = l2; sz = z; any = true; }
        }
        if (!any) return;

        uint32_t c = t.flatColour;
        if (t.perPixel) {
            const bool centreInside = (c0 | c1 | c2) >= 0;
            if (centreInside) {
                const float l0 = static_cast<float>(e0) * t.invArea;
                const float l1 = static_cast<float>(e1) * t.invArea;
                const float l2 = static_cast<float>(e2) * t.invArea;
                c = shadePixel(t, l0, l1, l2, l0 * t.z[0] + l1 * t.z[1] + l2 * t.z[2], textures, lightDir);
            } else {
                c = shadePixel(t, sl0, sl1, sl2, sz, textures, lightDir);
            }
        }
        for (int s = 0; s < kMsaaSamples; ++s)
            if (wins[s]) colour[s] = c;
    }

    // Average of 4 sample colours, per channel, rounded.
    RENDERER_HD inline uint32_t resolveColour(const uint32_t* c) {
        uint32_t result = 0;
        for (int shift = 0; shift < 32; shift += 8) {
            uint32_t sum = 2;
            for (int s = 0; s < kMsaaSamples; ++s) sum += (c[s] >> shift) & 0xFF;
            result |= (sum >> 2) << shift;
        }
        return result;
    }

    // Depth of the closest sample (larger 1/w is closer).
    RENDERER_HD inline float resolveDepth(const float* d) {
        float m = d[0];
        for (int s = 1; s < kMsaaSamples; ++s) m = d[s] > m ? d[s] : m;
        return m;
    }

    // ------------------------------------------------------------------ transform

    // Clip-space position, world position and world-space unit normal of one vertex.
    // MVP = viewProj * model, M = model, N = normal matrix.
    RENDERER_HD inline void transformVertex(const Vertex& in, const Mat4& MVP, const Mat4& M, const Mat4& N,
        ClipVertex& o) {
        const Vec3 pos = in.position;
        const Vec3 nrm = in.normal;
        o.clip.x = MVP.m[0][0] * pos.x + MVP.m[0][1] * pos.y + MVP.m[0][2] * pos.z + MVP.m[0][3];
        o.clip.y = MVP.m[1][0] * pos.x + MVP.m[1][1] * pos.y + MVP.m[1][2] * pos.z + MVP.m[1][3];
        o.clip.z = MVP.m[2][0] * pos.x + MVP.m[2][1] * pos.y + MVP.m[2][2] * pos.z + MVP.m[2][3];
        o.clip.w = MVP.m[3][0] * pos.x + MVP.m[3][1] * pos.y + MVP.m[3][2] * pos.z + MVP.m[3][3];
        o.world.x = M.m[0][0] * pos.x + M.m[0][1] * pos.y + M.m[0][2] * pos.z + M.m[0][3];
        o.world.y = M.m[1][0] * pos.x + M.m[1][1] * pos.y + M.m[1][2] * pos.z + M.m[1][3];
        o.world.z = M.m[2][0] * pos.x + M.m[2][1] * pos.y + M.m[2][2] * pos.z + M.m[2][3];
        float nx = N.m[0][0] * nrm.x + N.m[0][1] * nrm.y + N.m[0][2] * nrm.z;
        float ny = N.m[1][0] * nrm.x + N.m[1][1] * nrm.y + N.m[1][2] * nrm.z;
        float nz = N.m[2][0] * nrm.x + N.m[2][1] * nrm.y + N.m[2][2] * nrm.z;
        float len2 = nx * nx + ny * ny + nz * nz;
        float inv = len2 > 0.0f ? 1.0f / sqrtf(len2) : 0.0f;
        o.normal = {nx * inv, ny * inv, nz * inv};
        o.uv = in.texCoord;
    }

    // ------------------------------------------------------------------ setup

    namespace detail {
        RENDERER_HD inline int32_t min3(int32_t a, int32_t b, int32_t c) { int32_t m = a < b ? a : b; return m < c ? m : c; }
        RENDERER_HD inline int32_t max3(int32_t a, int32_t b, int32_t c) { int32_t m = a > b ? a : b; return m > c ? m : c; }

        RENDERER_HD inline ClipVertex lerp(const ClipVertex& a, const ClipVertex& b, float t) {
            ClipVertex r;
            r.clip = Vec4(a.clip.x + (b.clip.x - a.clip.x) * t, a.clip.y + (b.clip.y - a.clip.y) * t,
                          a.clip.z + (b.clip.z - a.clip.z) * t, a.clip.w + (b.clip.w - a.clip.w) * t);
            r.world = a.world + (b.world - a.world) * t;
            r.normal = a.normal + (b.normal - a.normal) * t;
            r.uv = {a.uv.x + (b.uv.x - a.uv.x) * t, a.uv.y + (b.uv.y - a.uv.y) * t};
            return r;
        }

        // Signed distance to clip plane `plane`; >= 0 means inside.
        RENDERER_HD inline float planeDistance(const ClipVertex& v, int plane, float nearPlane) {
            const Vec4& c = v.clip;
            switch (plane) {
                case 0: return c.w - nearPlane;
                case 1: return kGuardBand * c.w + c.x;
                case 2: return kGuardBand * c.w - c.x;
                case 3: return kGuardBand * c.w + c.y;
                default: return kGuardBand * c.w - c.y;
            }
        }

        // Sutherland-Hodgman: clips polygon `in` (n vertices) against one plane into `out`.
        RENDERER_HD inline int clipPolygon(const ClipVertex* in, int n, int plane, float nearPlane, ClipVertex* out) {
            int m = 0;
            for (int i = 0; i < n; ++i) {
                const ClipVertex& a = in[i];
                const ClipVertex& b = in[(i + 1) % n];
                float da = planeDistance(a, plane, nearPlane);
                float db = planeDistance(b, plane, nearPlane);
                if (da >= 0.0f) out[m++] = a;
                if ((da >= 0.0f) != (db >= 0.0f)) out[m++] = lerp(a, b, da / (da - db));
            }
            return m;
        }

        struct TriShading {
            Vec3 diffuse;
            int32_t texture;
            Vec3 emission;
            int32_t emissionTexture;
            int32_t alphaTexture;
            float light, lightBack;              // flat lighting of the front / back face
            uint32_t flatColour, flatColourBack;
            uint8_t perPixel;
            uint8_t smooth;
            uint8_t doubleSided;
        };

        // Divides, snaps to fixed point and culls one triangle; calls emit(tri) if it survives.
        template <typename Emit>
        RENDERER_HD int emitTriangle(const ClipVertex& v0, const ClipVertex& v1, const ClipVertex& v2,
            const TriShading& sh, int width, int height, Emit& emit) {
            ScreenTri t;
            const ClipVertex* v[3] = {&v0, &v1, &v2};
            for (int k = 0; k < 3; ++k) {
                float invW = 1.0f / v[k]->clip.w;
                float sx = (v[k]->clip.x * invW + 1.0f) * 0.5f * width;
                float sy = (1.0f - v[k]->clip.y * invW) * 0.5f * height;
                t.X[k] = static_cast<int32_t>(lrintf(sx * static_cast<float>(kSubpixelScale)));
                t.Y[k] = static_cast<int32_t>(lrintf(sy * static_cast<float>(kSubpixelScale)));
                t.z[k] = invW;
                t.attr[k][0] = v[k]->normal.x * invW;
                t.attr[k][1] = v[k]->normal.y * invW;
                t.attr[k][2] = v[k]->normal.z * invW;
                t.attr[k][3] = v[k]->uv.x * invW;
                t.attr[k][4] = v[k]->uv.y * invW;
            }

            // Back-face and degenerate culling (counter-clockwise front faces). Double-sided
            // materials keep back faces: swap two vertices so the triangle is counter-clockwise
            // and flip the normals so it is lit as seen from this side.
            int64_t area = edgeFunction(t.X[0], t.Y[0], t.X[1], t.Y[1], t.X[2], t.Y[2]);
            bool back = false;
            if (area < 0 && sh.doubleSided) {
                back = true;
                area = -area;
                int32_t ti = t.X[1]; t.X[1] = t.X[2]; t.X[2] = ti;
                ti = t.Y[1]; t.Y[1] = t.Y[2]; t.Y[2] = ti;
                float tf = t.z[1]; t.z[1] = t.z[2]; t.z[2] = tf;
                for (int c = 0; c < 5; ++c) { tf = t.attr[1][c]; t.attr[1][c] = t.attr[2][c]; t.attr[2][c] = tf; }
                for (int k = 0; k < 3; ++k)
                    for (int c = 0; c < 3; ++c) t.attr[k][c] = -t.attr[k][c];
            }
            if (area <= 0) return 0;

            int32_t minXs = min3(t.X[0], t.X[1], t.X[2]), maxXs = max3(t.X[0], t.X[1], t.X[2]);
            int32_t minYs = min3(t.Y[0], t.Y[1], t.Y[2]), maxYs = max3(t.Y[0], t.Y[1], t.Y[2]);
            int32_t lo, hi;
            lo = minXs >> kSubpixelBits; t.minX = lo > 0 ? lo : 0;
            hi = maxXs >> kSubpixelBits; t.maxX = hi < width - 1 ? hi : width - 1;
            lo = minYs >> kSubpixelBits; t.minY = lo > 0 ? lo : 0;
            hi = maxYs >> kSubpixelBits; t.maxY = hi < height - 1 ? hi : height - 1;
            if (t.minX > t.maxX || t.minY > t.maxY) return 0;

            t.invArea = 1.0f / static_cast<float>(area);
            t.light = back ? sh.lightBack : sh.light;
            t.diffuse = sh.diffuse;
            t.texture = sh.texture;
            t.emission = sh.emission;
            t.emissionTexture = sh.emissionTexture;
            t.alphaTexture = sh.alphaTexture;
            t.flatColour = back ? sh.flatColourBack : sh.flatColour;
            t.perPixel = sh.perPixel;
            t.smooth = sh.smooth;
            emit(t);
            return 1;
        }
    }

    // Setup for one input triangle: frustum rejection, near-plane and guard-band
    // clipping, perspective divide, snapping, culling and flat lighting. Calls
    // emit(const ScreenTri&) for each resulting screen triangle (0 or more, in a
    // fixed order) and returns how many there were.
    template <typename Emit>
    RENDERER_HD int setupTriangleCore(const ClipVertex& a, const ClipVertex& b, const ClipVertex& c,
        const MaterialView& material, const SetupParams& p, Emit& emit) {
        const Vec4 &v1 = a.clip, &v2 = b.clip, &v3 = c.clip;

        // Trivial rejection: all three vertices outside the same frustum plane.
        if (v1.w < p.nearPlane && v2.w < p.nearPlane && v3.w < p.nearPlane) return 0;
        if (v1.w > p.farPlane && v2.w > p.farPlane && v3.w > p.farPlane) return 0;
        if (v1.x >  v1.w && v2.x >  v2.w && v3.x >  v3.w) return 0;
        if (v1.x < -v1.w && v2.x < -v2.w && v3.x < -v3.w) return 0;
        if (v1.y >  v1.w && v2.y >  v2.w && v3.y >  v3.w) return 0;
        if (v1.y < -v1.w && v2.y < -v2.w && v3.y < -v3.w) return 0;

        // Shading inputs shared by every piece of this triangle.
        detail::TriShading sh;
        sh.diffuse = material.diffuse;
        sh.texture = (p.textures && material.texture >= 0) ? material.texture : -1;
        sh.emission = material.emission;
        sh.emissionTexture = (p.textures && material.emissionTexture >= 0) ? material.emissionTexture : -1;
        sh.alphaTexture = (p.textures && material.alphaTexture >= 0) ? material.alphaTexture : -1;
        sh.doubleSided = material.alphaTexture >= 0;   // cut-out foliage, banners, ... are thin sheets
        const Vec3 faceNormal = cross(b.world - a.world, c.world - a.world);
        sh.light = lambert(faceNormal, p.lightDir);
        sh.lightBack = lambert(faceNormal * -1.0f, p.lightDir);
        sh.smooth = p.smooth;
        sh.perPixel = sh.smooth || sh.texture >= 0 || sh.emissionTexture >= 0 || sh.alphaTexture >= 0;
        sh.flatColour = packColour(sh.diffuse.x * sh.light + sh.emission.x, sh.diffuse.y * sh.light + sh.emission.y,
            sh.diffuse.z * sh.light + sh.emission.z);
        sh.flatColourBack = packColour(sh.diffuse.x * sh.lightBack + sh.emission.x,
            sh.diffuse.y * sh.lightBack + sh.emission.y, sh.diffuse.z * sh.lightBack + sh.emission.z);

        bool needsClip = false;
        const ClipVertex* tri[3] = {&a, &b, &c};
        for (int plane = 0; plane < 5 && !needsClip; ++plane)
            for (int k = 0; k < 3; ++k)
                if (detail::planeDistance(*tri[k], plane, p.nearPlane) < 0.0f) { needsClip = true; break; }

        if (!needsClip) return detail::emitTriangle(a, b, c, sh, p.width, p.height, emit);

        // Clip against the near plane and the guard band, then fan-triangulate.
        ClipVertex bufA[kMaxClipVerts], bufB[kMaxClipVerts];
        bufA[0] = a; bufA[1] = b; bufA[2] = c;
        int n = 3;
        ClipVertex* src = bufA;
        ClipVertex* dst = bufB;
        for (int plane = 0; plane < 5 && n >= 3; ++plane) {
            n = detail::clipPolygon(src, n, plane, p.nearPlane, dst);
            ClipVertex* tmp = src; src = dst; dst = tmp;
        }
        int emitted = 0;
        for (int i = 1; i + 1 < n; ++i)
            emitted += detail::emitTriangle(src[0], src[i], src[i + 1], sh, p.width, p.height, emit);
        return emitted;
    }
}
