#pragma once

// Shared, thread-agnostic pipeline stages. Every CPU backend (sequential,
// OpenMP, Pthreads) calls these same functions and differs only in how it
// splits the work, so performance differences come from the parallel
// strategy and not from different rendering code.
//
// Per-frame pipeline:
//   1. clear      framebuffer colour + depth                       (parallel over tiles / rows)
//   2. transform  vertices -> clip space, normals -> world space   (parallel over vertices)
//   3. setup      reject, clip, divide, cull, snap, light, bbox    (parallel over chunks)
//   4. bin        add each screen triangle to the tiles it touches (parallel over chunks)
//   5. raster     fill each tile from its bins                     (parallel over tiles, no locks)
//
// Work units: the input triangles are split into fixed-size chunks of
// kChunkTriangles. Setup and binning for a chunk only touch that chunk's own
// output, so chunks can be processed by any thread in any order. Because
// clipping can turn one input triangle into several, each chunk has its own
// variable-length list of screen triangles and its own per-tile bins.
//
// Determinism: rasterizeTile walks chunks in index order and each bin in
// triangle order, and rasterization uses exact fixed-point edge functions, so
// the image is bit-identical for any thread count, scheduling or tile size.

#include "my_renderer/framebuffer.h"
#include "my_renderer/geometry.h"
#include "my_renderer/linalg.h"
#include "my_renderer/mesh.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace my_renderer {
    enum class Shading : uint8_t {
        Flat,     // one lighting value per triangle (face normal)
        Smooth    // per-pixel lighting from interpolated vertex normals
    };

    struct FrameParams {
        Mat4 model = identity();          // object -> world
        Mat4 viewProj = identity();       // world -> clip
        Mat4 normalMat = identity();      // inverse-transpose of model, for normals
        float nearPlane = 0.1f;
        float farPlane = 100.0f;
        Vec3 lightDir = {0.3f, 0.8f, 0.5f};  // world space, pointing towards the light (normalised on use)
        Shading shading = Shading::Smooth;
        bool textures = true;

        void setTransforms(const Mat4& modelM, const Mat4& view, const Mat4& proj) {
            model = modelM;
            viewProj = proj * view;
            normalMat = normalMatrix(modelM);
        }
    };

    // Output of stage 2 for one vertex.
    struct ClipVertex {
        Vec4 clip;      // clip-space position
        Vec3 world;     // world-space position (for face normals)
        Vec3 normal;    // world-space unit normal
        Vec2 uv;
    };

    // Screen positions are fixed point with this many fractional bits (1/256 pixel).
    constexpr int kSubpixelBits = 8;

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

    struct TileGrid {
        int width = 0, height = 0;
        int tileSize = 64;
        int tilesX = 0, tilesY = 0;

        static TileGrid make(int width, int height, int tileSize);
        int count() const { return tilesX * tilesY; }
        Tile tile(int index) const;
    };

    using TileBins = std::vector<std::vector<uint32_t>>;

    constexpr size_t kChunkTriangles = 16384;

    struct TriangleChunk {
        size_t begin = 0, end = 0;          // input triangle range
        std::vector<ScreenTri> tris;        // screen triangles produced by setup
        TileBins bins;                      // per tile: indices into `tris`
    };

    // Everything the raster stage needs besides the triangles.
    struct ShadingContext {
        const Texture* textures = nullptr;
        Vec3 lightDir = {0.0f, 0.0f, 1.0f};   // normalised
    };

    ShadingContext makeShadingContext(const MeshData& mesh, const FrameParams& params);

    // Sizes `chunks` for `numTriangles` input triangles and `grid`, reusing allocations.
    void prepareChunks(size_t numTriangles, const TileGrid& grid, std::vector<TriangleChunk>& chunks);

    // Stage 2 for vertices [begin, end).
    void transformVertices(const Vertex* in, ClipVertex* out, size_t begin, size_t end, const FrameParams& params);

    // Stage 3 for one input triangle: appends 0 or more screen triangles to `out`
    // (more than one only when clipping splits it). Returns how many were appended.
    int setupTriangle(const ClipVertex& a, const ClipVertex& b, const ClipVertex& c, const Material& material,
        const FrameParams& params, int width, int height, std::vector<ScreenTri>& out);

    // Stage 3 for a chunk: replaces chunk.tris. Returns the number of screen triangles.
    size_t setupChunk(const MeshData& mesh, const ClipVertex* verts, const FrameParams& params,
        int width, int height, TriangleChunk& chunk);

    // Stage 4 for a chunk: replaces chunk.bins (which must have grid.count() entries).
    void binChunk(const TileGrid& grid, TriangleChunk& chunk);

    // Stage 5: rasterize one triangle, writing only pixels inside `clip`.
    void rasterizeTriangle(const ScreenTri& tri, const Tile& clip, const ShadingContext& ctx, Framebuffer& fb);

    // Stage 5 for a whole tile: every chunk's bin for `tileIndex`, in chunk order.
    void rasterizeTile(const std::vector<TriangleChunk>& chunks, int tileIndex, const Tile& tile,
        const ShadingContext& ctx, Framebuffer& fb);

    // Interpolated values at the centre of pixel (px, py), for tests and debugging.
    struct PixelSample {
        bool covered;           // inside the triangle under the top-left fill rule
        float bary[3];          // screen-space barycentric weights
        float z;                // 1/w
        Vec3 normal;            // perspective-correct, not normalised
        Vec2 uv;                // perspective-correct
    };
    PixelSample samplePixel(const ScreenTri& tri, int px, int py);
}
