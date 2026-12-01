#include "my_renderer/pipeline.h"
#include <algorithm>
#include <cmath>

namespace my_renderer {
    namespace {
        constexpr float AMBIENT = 0.15f;
        constexpr int64_t kSub = int64_t(1) << kSubpixelBits;   // fixed-point units per pixel
        constexpr int64_t kHalf = kSub / 2;                      // pixel centre offset

        // Geometry is clipped to |x|, |y| <= kGuardBand * w. Inside that band triangles
        // are only clamped to the screen by their bounding box; the band keeps
        // fixed-point coordinates small enough that edge functions fit in int64.
        constexpr float kGuardBand = 8.0f;
        constexpr int kMaxClipVerts = 3 + 5;   // each of the 5 clip planes adds at most one vertex

        const Material& defaultMaterial() {
            static const Material m;
            return m;
        }

        inline float lambert(const Vec3& n, const Vec3& lightDir) {
            float len2 = dot(n, n);
            if (len2 < 1e-24f) return AMBIENT;
            float ndotl = dot(n, lightDir) / std::sqrt(len2);
            return AMBIENT + (1.0f - AMBIENT) * std::max(0.0f, ndotl);
        }

        inline uint32_t toByte(float c) {
            c = c < 0.0f ? 0.0f : (c > 1.0f ? 1.0f : c);
            return static_cast<uint32_t>(c * 255.0f + 0.5f);
        }

        inline uint32_t packColour(float r, float g, float b) {
            return 0xFF000000u | (toByte(r) << 16) | (toByte(g) << 8) | toByte(b);
        }

        inline ClipVertex lerp(const ClipVertex& a, const ClipVertex& b, float t) {
            ClipVertex r;
            r.clip = {a.clip.x + (b.clip.x - a.clip.x) * t, a.clip.y + (b.clip.y - a.clip.y) * t,
                      a.clip.z + (b.clip.z - a.clip.z) * t, a.clip.w + (b.clip.w - a.clip.w) * t};
            r.world = a.world + (b.world - a.world) * t;
            r.normal = a.normal + (b.normal - a.normal) * t;
            r.uv = {a.uv.x + (b.uv.x - a.uv.x) * t, a.uv.y + (b.uv.y - a.uv.y) * t};
            return r;
        }

        // Signed distance to clip plane `plane`; >= 0 means inside.
        inline float planeDistance(const ClipVertex& v, int plane, float nearPlane) {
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
        int clipPolygon(const ClipVertex* in, int n, int plane, float nearPlane, ClipVertex* out) {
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

        // Twice the signed area of (a, b, p) in fixed point; > 0 when p is left of a->b
        // (inside a counter-clockwise triangle on a y-down screen).
        inline int64_t edge(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t px, int64_t py) {
            return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
        }

        // Top-left fill rule: pixels exactly on an edge belong to the triangle only if
        // it is a top edge (horizontal, interior below) or a left edge (interior to the
        // right). Returns the bias added to the edge value so that "inside" is >= 0.
        inline int64_t fillBias(int64_t ax, int64_t ay, int64_t bx, int64_t by) {
            int64_t dx = bx - ax, dy = by - ay;
            bool topLeft = dy > 0 || (dy == 0 && dx < 0);
            return topLeft ? 0 : -1;
        }

        struct TriShading {
            Vec3 diffuse;
            int32_t texture;
            float light;
            uint32_t flatColour;
            uint8_t perPixel;
            uint8_t smooth;
        };

        // Divides, snaps to fixed point, culls and appends one screen triangle.
        int emitTriangle(const ClipVertex& v0, const ClipVertex& v1, const ClipVertex& v2,
            const TriShading& sh, int width, int height, std::vector<ScreenTri>& out) {
            ScreenTri t;
            const ClipVertex* v[3] = {&v0, &v1, &v2};
            for (int k = 0; k < 3; ++k) {
                float invW = 1.0f / v[k]->clip.w;
                float sx = (v[k]->clip.x * invW + 1.0f) * 0.5f * width;
                float sy = (1.0f - v[k]->clip.y * invW) * 0.5f * height;
                t.X[k] = static_cast<int32_t>(std::lrint(sx * static_cast<float>(kSub)));
                t.Y[k] = static_cast<int32_t>(std::lrint(sy * static_cast<float>(kSub)));
                t.z[k] = invW;
                t.attr[k][0] = v[k]->normal.x * invW;
                t.attr[k][1] = v[k]->normal.y * invW;
                t.attr[k][2] = v[k]->normal.z * invW;
                t.attr[k][3] = v[k]->uv.x * invW;
                t.attr[k][4] = v[k]->uv.y * invW;
            }

            // Back-face and degenerate culling (counter-clockwise front faces).
            int64_t area = edge(t.X[0], t.Y[0], t.X[1], t.Y[1], t.X[2], t.Y[2]);
            if (area <= 0) return 0;

            int32_t minXs = std::min({t.X[0], t.X[1], t.X[2]}), maxXs = std::max({t.X[0], t.X[1], t.X[2]});
            int32_t minYs = std::min({t.Y[0], t.Y[1], t.Y[2]}), maxYs = std::max({t.Y[0], t.Y[1], t.Y[2]});
            t.minX = std::max(0, minXs >> kSubpixelBits);
            t.maxX = std::min(width - 1, maxXs >> kSubpixelBits);
            t.minY = std::max(0, minYs >> kSubpixelBits);
            t.maxY = std::min(height - 1, maxYs >> kSubpixelBits);
            if (t.minX > t.maxX || t.minY > t.maxY) return 0;

            t.invArea = 1.0f / static_cast<float>(area);
            t.light = sh.light;
            t.diffuse = sh.diffuse;
            t.texture = sh.texture;
            t.flatColour = sh.flatColour;
            t.perPixel = sh.perPixel;
            t.smooth = sh.smooth;
            out.push_back(t);
            return 1;
        }

        template <bool PerPixel>
        void rasterize(const ScreenTri& t, int minX, int maxX, int minY, int maxY,
            const ShadingContext& ctx, Framebuffer& fb) {
            const int64_t X0 = t.X[0], Y0 = t.Y[0], X1 = t.X[1], Y1 = t.Y[1], X2 = t.X[2], Y2 = t.Y[2];

            // Edge i is opposite vertex i: E0 = (v1, v2), E1 = (v2, v0), E2 = (v0, v1).
            const int64_t bias0 = fillBias(X1, Y1, X2, Y2);
            const int64_t bias1 = fillBias(X2, Y2, X0, Y0);
            const int64_t bias2 = fillBias(X0, Y0, X1, Y1);

            // Exact per-pixel increments.
            const int64_t stepX0 = (Y2 - Y1) * kSub, stepY0 = -(X2 - X1) * kSub;
            const int64_t stepX1 = (Y0 - Y2) * kSub, stepY1 = -(X0 - X2) * kSub;
            const int64_t stepX2 = (Y1 - Y0) * kSub, stepY2 = -(X1 - X0) * kSub;

            const int64_t px = minX * kSub + kHalf, py = minY * kSub + kHalf;
            int64_t row0 = edge(X1, Y1, X2, Y2, px, py) + bias0;
            int64_t row1 = edge(X2, Y2, X0, Y0, px, py) + bias1;
            int64_t row2 = edge(X0, Y0, X1, Y1, px, py) + bias2;

            const float invArea = t.invArea;
            const float z0 = t.z[0], z1 = t.z[1], z2 = t.z[2];
            uint32_t* color = fb.color.data();
            float* depth = fb.depth.data();
            const int width = fb.width;
            const Texture* tex = (PerPixel && t.texture >= 0) ? &ctx.textures[t.texture] : nullptr;

            for (int y = minY; y <= maxY; ++y) {
                int64_t e0 = row0, e1 = row1, e2 = row2;
                size_t index = static_cast<size_t>(y) * width + minX;
                for (int x = minX; x <= maxX; ++x) {
                    if ((e0 | e1 | e2) >= 0) {
                        float l0 = static_cast<float>(e0 - bias0) * invArea;
                        float l1 = static_cast<float>(e1 - bias1) * invArea;
                        float l2 = static_cast<float>(e2 - bias2) * invArea;
                        float z = l0 * z0 + l1 * z1 + l2 * z2;
                        if (z > depth[index]) {
                            depth[index] = z;
                            if constexpr (PerPixel) {
                                float r = t.diffuse.x, g = t.diffuse.y, b = t.diffuse.z;
                                if (tex) {
                                    float invZ = 1.0f / z;
                                    float u = (l0 * t.attr[0][3] + l1 * t.attr[1][3] + l2 * t.attr[2][3]) * invZ;
                                    float v = (l0 * t.attr[0][4] + l1 * t.attr[1][4] + l2 * t.attr[2][4]) * invZ;
                                    Vec3 s = tex->sample(u, v);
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
                                    light = lambert(n, ctx.lightDir);
                                }
                                color[index] = packColour(r * light, g * light, b * light);
                            } else {
                                color[index] = t.flatColour;
                            }
                        }
                    }
                    e0 += stepX0; e1 += stepX1; e2 += stepX2;
                    ++index;
                }
                row0 += stepY0; row1 += stepY1; row2 += stepY2;
            }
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

    ShadingContext makeShadingContext(const MeshData& mesh, const FrameParams& params) {
        ShadingContext ctx;
        ctx.textures = mesh.textures.data();
        ctx.lightDir = normalize(params.lightDir);
        return ctx;
    }

    void prepareChunks(size_t numTriangles, const TileGrid& grid, std::vector<TriangleChunk>& chunks) {
        size_t count = (numTriangles + kChunkTriangles - 1) / kChunkTriangles;
        chunks.resize(count);
        for (size_t i = 0; i < count; ++i) {
            chunks[i].begin = i * kChunkTriangles;
            chunks[i].end = std::min(numTriangles, (i + 1) * kChunkTriangles);
            if (chunks[i].bins.size() != static_cast<size_t>(grid.count())) chunks[i].bins.assign(grid.count(), {});
        }
    }

    void transformVertices(const Vertex* in, ClipVertex* out, size_t begin, size_t end, const FrameParams& p) {
        // Local copies so the compiler can keep the matrices in registers.
        const Mat4 M = p.model;
        const Mat4 MVP = p.viewProj * p.model;
        const Mat4 N = p.normalMat;
        for (size_t i = begin; i < end; ++i) {
            const Vec3 pos = in[i].position;
            const Vec3 nrm = in[i].normal;
            ClipVertex& o = out[i];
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
            float inv = len2 > 0.0f ? 1.0f / std::sqrt(len2) : 0.0f;
            o.normal = {nx * inv, ny * inv, nz * inv};
            o.uv = in[i].texCoord;
        }
    }

    namespace {
        int setupTriangleImpl(const ClipVertex& a, const ClipVertex& b, const ClipVertex& c, const Material& material,
            const FrameParams& p, const Vec3& lightDir, int width, int height, std::vector<ScreenTri>& out) {
        const Vec4 &v1 = a.clip, &v2 = b.clip, &v3 = c.clip;

        // Trivial rejection: all three vertices outside the same frustum plane.
        if (v1.w < p.nearPlane && v2.w < p.nearPlane && v3.w < p.nearPlane) return 0;
        if (v1.w > p.farPlane && v2.w > p.farPlane && v3.w > p.farPlane) return 0;
        if (v1.x >  v1.w && v2.x >  v2.w && v3.x >  v3.w) return 0;
        if (v1.x < -v1.w && v2.x < -v2.w && v3.x < -v3.w) return 0;
        if (v1.y >  v1.w && v2.y >  v2.w && v3.y >  v3.w) return 0;
        if (v1.y < -v1.w && v2.y < -v2.w && v3.y < -v3.w) return 0;

        // Shading inputs shared by every piece of this triangle.
        TriShading sh;
        sh.diffuse = material.diffuse;
        sh.texture = (p.textures && material.texture >= 0) ? material.texture : -1;
        sh.light = lambert(cross(b.world - a.world, c.world - a.world), lightDir);
        sh.smooth = p.shading == Shading::Smooth;
        sh.perPixel = sh.smooth || sh.texture >= 0;
        sh.flatColour = packColour(sh.diffuse.x * sh.light, sh.diffuse.y * sh.light, sh.diffuse.z * sh.light);

        bool needsClip = false;
        const ClipVertex* tri[3] = {&a, &b, &c};
        for (int plane = 0; plane < 5 && !needsClip; ++plane)
            for (int k = 0; k < 3; ++k)
                if (planeDistance(*tri[k], plane, p.nearPlane) < 0.0f) { needsClip = true; break; }

        if (!needsClip) return emitTriangle(a, b, c, sh, width, height, out);

        // Clip against the near plane and the guard band, then fan-triangulate.
        ClipVertex bufA[kMaxClipVerts], bufB[kMaxClipVerts];
        bufA[0] = a; bufA[1] = b; bufA[2] = c;
        int n = 3;
        ClipVertex* src = bufA;
        ClipVertex* dst = bufB;
        for (int plane = 0; plane < 5 && n >= 3; ++plane) {
            n = clipPolygon(src, n, plane, p.nearPlane, dst);
            std::swap(src, dst);
        }
        int emitted = 0;
        for (int i = 1; i + 1 < n; ++i) emitted += emitTriangle(src[0], src[i], src[i + 1], sh, width, height, out);
        return emitted;
        }
    }

    int setupTriangle(const ClipVertex& a, const ClipVertex& b, const ClipVertex& c, const Material& material,
        const FrameParams& p, int width, int height, std::vector<ScreenTri>& out) {
        return setupTriangleImpl(a, b, c, material, p, normalize(p.lightDir), width, height, out);
    }

    size_t setupChunk(const MeshData& mesh, const ClipVertex* verts, const FrameParams& params,
        int width, int height, TriangleChunk& chunk) {
        chunk.tris.clear();
        const uint32_t* indices = mesh.indices.data();
        const bool hasMaterials = !mesh.triangleMaterials.empty() && !mesh.materials.empty();
        const Vec3 lightDir = normalize(params.lightDir);
        for (size_t t = chunk.begin; t < chunk.end; ++t) {
            const Material& mat = hasMaterials ? mesh.materials[mesh.triangleMaterials[t]] : defaultMaterial();
            const uint32_t* idx = indices + 3 * t;
            setupTriangleImpl(verts[idx[0]], verts[idx[1]], verts[idx[2]], mat, params, lightDir, width, height, chunk.tris);
        }
        return chunk.tris.size();
    }

    void binChunk(const TileGrid& grid, TriangleChunk& chunk) {
        for (auto& bin : chunk.bins) bin.clear();
        const int ts = grid.tileSize;
        for (size_t i = 0; i < chunk.tris.size(); ++i) {
            const ScreenTri& t = chunk.tris[i];
            int tx0 = t.minX / ts, tx1 = t.maxX / ts;
            int ty0 = t.minY / ts, ty1 = t.maxY / ts;
            for (int ty = ty0; ty <= ty1; ++ty)
                for (int tx = tx0; tx <= tx1; ++tx)
                    chunk.bins[static_cast<size_t>(ty) * grid.tilesX + tx].push_back(static_cast<uint32_t>(i));
        }
    }

    void rasterizeTriangle(const ScreenTri& t, const Tile& clip, const ShadingContext& ctx, Framebuffer& fb) {
        int minX = std::max(t.minX, clip.x0);
        int maxX = std::min(t.maxX, clip.x1 - 1);
        int minY = std::max(t.minY, clip.y0);
        int maxY = std::min(t.maxY, clip.y1 - 1);
        if (minX > maxX || minY > maxY) return;
        if (t.perPixel) rasterize<true>(t, minX, maxX, minY, maxY, ctx, fb);
        else rasterize<false>(t, minX, maxX, minY, maxY, ctx, fb);
    }

    void rasterizeTile(const std::vector<TriangleChunk>& chunks, int tileIndex, const Tile& tile,
        const ShadingContext& ctx, Framebuffer& fb) {
        for (const auto& chunk : chunks)
            for (uint32_t i : chunk.bins[tileIndex])
                rasterizeTriangle(chunk.tris[i], tile, ctx, fb);
    }

    PixelSample samplePixel(const ScreenTri& t, int px, int py) {
        const int64_t X0 = t.X[0], Y0 = t.Y[0], X1 = t.X[1], Y1 = t.Y[1], X2 = t.X[2], Y2 = t.Y[2];
        const int64_t cx = px * kSub + kHalf, cy = py * kSub + kHalf;
        int64_t e0 = edge(X1, Y1, X2, Y2, cx, cy);
        int64_t e1 = edge(X2, Y2, X0, Y0, cx, cy);
        int64_t e2 = edge(X0, Y0, X1, Y1, cx, cy);

        PixelSample s;
        s.covered = ((e0 + fillBias(X1, Y1, X2, Y2)) | (e1 + fillBias(X2, Y2, X0, Y0))
                   | (e2 + fillBias(X0, Y0, X1, Y1))) >= 0;
        s.bary[0] = static_cast<float>(e0) * t.invArea;
        s.bary[1] = static_cast<float>(e1) * t.invArea;
        s.bary[2] = static_cast<float>(e2) * t.invArea;
        s.z = s.bary[0] * t.z[0] + s.bary[1] * t.z[1] + s.bary[2] * t.z[2];
        float invZ = 1.0f / s.z;
        float a[5];
        for (int k = 0; k < 5; ++k)
            a[k] = (s.bary[0] * t.attr[0][k] + s.bary[1] * t.attr[1][k] + s.bary[2] * t.attr[2][k]) * invZ;
        s.normal = {a[0], a[1], a[2]};
        s.uv = {a[3], a[4]};
        return s;
    }
}
