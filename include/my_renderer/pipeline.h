#pragma once

// Shared, thread-agnostic pipeline stages. Every CPU backend (sequential,
// OpenMP, Pthreads) calls these same functions and differs only in how it
// splits the work, so performance differences come from the parallel
// strategy and not from different rendering code.
//
// Per-frame pipeline:
//   1. clear      framebuffer colour + depth
//   2. transform  vertex positions -> clip space          (parallel over vertices)
//   3. setup      clip-reject, divide, cull, light, bbox  (parallel over triangles)
//   4. bin        append each visible triangle to the tiles its bbox touches
//   5. raster     fill each tile from its bin              (parallel over tiles, no locks)
//
// Determinism: a tile's bin must list triangles in increasing index order (the
// depth test keeps the first of two equal depths). Binning contiguous triangle
// ranges per thread and concatenating them in range order preserves this, so
// every CPU backend produces a bit-identical image for the same tile size.

#include "my_renderer/framebuffer.h"
#include "my_renderer/geometry.h"
#include "my_renderer/linalg.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace my_renderer {
    struct FrameParams {
        Mat4 mvp;
        float nearPlane = 0.1f;
        float farPlane = 100.0f;
        uint32_t colour = 0xFFFFFFFFu;
        Vec3 lightDir = {0.0f, 0.0f, 1.0f};
    };

    // A triangle after setup, ready for rasterization.
    struct ScreenTri {
        float x[3], y[3];   // screen-space vertex positions
        float z[3];         // 1/w per vertex (depth value, larger is closer)
        float invArea;      // 1 / signed area in screen space
        uint32_t colour;    // flat-shaded colour
        int minX, maxX;     // inclusive pixel bounding box, clamped to the screen
        int minY, maxY;
        uint8_t visible;    // 0 if rejected (clipped, culled, degenerate, off-screen)
    };

    struct TileGrid {
        int width = 0, height = 0;
        int tileSize = 64;
        int tilesX = 0, tilesY = 0;

        static TileGrid make(int width, int height, int tileSize);
        int count() const { return tilesX * tilesY; }
        Tile tile(int index) const;
    };

    using TileBins = std::vector<std::vector<uint32_t>>;

    // Stage 2: out[i] = mvp * (in[i].position, 1) for i in [begin, end).
    void transformVertices(const Vertex* in, Vec4* out, size_t begin, size_t end, const Mat4& mvp);

    // Stage 3 for one triangle. Returns false (and sets out.visible = 0) if rejected.
    bool setupTriangle(const Vec4& v1, const Vec4& v2, const Vec4& v3, const FrameParams& params,
        int width, int height, ScreenTri& out);

    // Stage 3 for triangles [triBegin, triEnd). Writes out[t] for each triangle t.
    // Returns the number of visible triangles in the range.
    size_t setupTriangles(const uint32_t* indices, const Vec4* clip, size_t triBegin, size_t triEnd,
        const FrameParams& params, int width, int height, ScreenTri* out);

    // Stage 4: appends each visible triangle in [begin, end) to every bin its bbox overlaps.
    // `bins` must have grid.count() entries.
    void binTriangles(const ScreenTri* tris, size_t begin, size_t end, const TileGrid& grid, TileBins& bins);

    // Stage 5: rasterize one triangle, writing only pixels inside `clip`.
    void rasterizeTriangle(const ScreenTri& tri, const Tile& clip, Framebuffer& fb);

    // Stage 5 for a whole tile: rasterize every triangle in `bin`, clipped to `tile`.
    void rasterizeTile(const ScreenTri* tris, const std::vector<uint32_t>& bin, const Tile& tile, Framebuffer& fb);
}
