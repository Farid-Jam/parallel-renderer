// CUDA backend, step 1: rasterization on the GPU.
//
// The CPU runs transform, setup and binning exactly as the sequential backend
// does. The screen triangles and a per-tile triangle list are then copied to
// the GPU, one thread block rasterizes each tile, and the finished colour and
// depth buffers are copied back.
//
// Raster kernel: a block of 16x16 threads per tile; each thread owns up to 4x4
// pixels of the tile (tiles up to 64x64). Threads load the tile's triangles into
// shared memory in batches, then every thread tests its own pixels against each
// triangle in bin order. Depth and colour live in registers until the end, so no
// atomics are needed and pixels see triangles in the same order as on the CPU.
// Coverage and shading use the same code as the CPU (raster_core.h); with
// --fmad=false the output is bit-identical to the sequential backend.

#include "my_renderer/backend.h"
#include "my_renderer/backends.h"
#include "my_renderer/raster_core.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace my_renderer {
    namespace {
        void cudaCheck(cudaError_t err, const char* what) {
            if (err != cudaSuccess)
                throw std::runtime_error(std::string("CUDA: ") + what + " failed: " + cudaGetErrorString(err));
        }

        // Grow-only device allocation.
        template <typename T>
        class DeviceBuffer {
            public:
                DeviceBuffer() = default;
                ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
                DeviceBuffer(const DeviceBuffer&) = delete;
                DeviceBuffer& operator=(const DeviceBuffer&) = delete;

                void reserve(size_t count) {
                    count = std::max<size_t>(count, 1);
                    if (count <= capacity) return;
                    if (ptr) cudaFree(ptr);
                    ptr = nullptr;
                    cudaCheck(cudaMalloc(&ptr, count * sizeof(T)), "cudaMalloc");
                    capacity = count;
                }
                T* data() const { return ptr; }

            private:
                T* ptr = nullptr;
                size_t capacity = 0;
        };

        constexpr int kBlockSide = 16;                  // threads per tile side
        constexpr int kMaxPixelsPerSide = 4;            // pixels per thread per side -> tiles up to 64
        constexpr int kMaxTileSize = kBlockSide * kMaxPixelsPerSide;
        constexpr int kBatch = 64;                      // triangles staged in shared memory at once

        __global__ void rasterKernel(const ScreenTri* __restrict__ tris, const uint32_t* __restrict__ tileOffsets,
            const uint32_t* __restrict__ tileTris, int tilesX, int tileSize, int width, int height,
            const TextureView* textures, Vec3 lightDir, uint32_t* color, float* depthOut) {
            __shared__ ScreenTri batch[kBatch];

            const int tile = blockIdx.x;
            const int tileX0 = (tile % tilesX) * tileSize;
            const int tileY0 = (tile / tilesX) * tileSize;
            const int tileX1 = min(tileX0 + tileSize, width);
            const int tileY1 = min(tileY0 + tileSize, height);
            const int tid = threadIdx.y * kBlockSide + threadIdx.x;
            const int perSide = (tileSize + kBlockSide - 1) / kBlockSide;

            float depth[kMaxPixelsPerSide * kMaxPixelsPerSide];
            uint32_t colour[kMaxPixelsPerSide * kMaxPixelsPerSide];
            #pragma unroll
            for (int p = 0; p < kMaxPixelsPerSide * kMaxPixelsPerSide; ++p) { depth[p] = 0.0f; colour[p] = 0u; }

            const uint32_t begin = tileOffsets[tile];
            const uint32_t end = tileOffsets[tile + 1];

            for (uint32_t base = begin; base < end; base += kBatch) {
                const int n = static_cast<int>(min(static_cast<uint32_t>(kBatch), end - base));
                for (int i = tid; i < n; i += kBlockSide * kBlockSide) batch[i] = tris[tileTris[base + i]];
                __syncthreads();

                for (int k = 0; k < n; ++k) {
                    const ScreenTri& t = batch[k];
                    const int64_t X0 = t.X[0], Y0 = t.Y[0], X1 = t.X[1], Y1 = t.Y[1], X2 = t.X[2], Y2 = t.Y[2];
                    const int64_t bias0 = fillBias(X1, Y1, X2, Y2);
                    const int64_t bias1 = fillBias(X2, Y2, X0, Y0);
                    const int64_t bias2 = fillBias(X0, Y0, X1, Y1);

                    for (int j = 0; j < perSide; ++j) {
                        const int py = tileY0 + threadIdx.y + j * kBlockSide;
                        if (py >= tileY1 || py < t.minY || py > t.maxY) continue;
                        const int64_t cy = py * kSubpixelScale + kSubpixelHalf;
                        for (int i = 0; i < perSide; ++i) {
                            const int px = tileX0 + threadIdx.x + i * kBlockSide;
                            if (px >= tileX1 || px < t.minX || px > t.maxX) continue;
                            const int64_t cx = px * kSubpixelScale + kSubpixelHalf;
                            const int64_t e0 = edgeFunction(X1, Y1, X2, Y2, cx, cy);
                            const int64_t e1 = edgeFunction(X2, Y2, X0, Y0, cx, cy);
                            const int64_t e2 = edgeFunction(X0, Y0, X1, Y1, cx, cy);
                            if (((e0 + bias0) | (e1 + bias1) | (e2 + bias2)) < 0) continue;

                            // Same expressions as the CPU rasterizer.
                            const float l0 = static_cast<float>(e0) * t.invArea;
                            const float l1 = static_cast<float>(e1) * t.invArea;
                            const float l2 = static_cast<float>(e2) * t.invArea;
                            const float z = l0 * t.z[0] + l1 * t.z[1] + l2 * t.z[2];
                            const int p = j * kMaxPixelsPerSide + i;
                            if (z > depth[p]) {
                                depth[p] = z;
                                colour[p] = shadePixel(t, l0, l1, l2, z, textures, lightDir);
                            }
                        }
                    }
                }
                __syncthreads();
            }

            for (int j = 0; j < perSide; ++j) {
                const int py = tileY0 + threadIdx.y + j * kBlockSide;
                if (py >= tileY1) continue;
                for (int i = 0; i < perSide; ++i) {
                    const int px = tileX0 + threadIdx.x + i * kBlockSide;
                    if (px >= tileX1) continue;
                    const size_t index = static_cast<size_t>(py) * width + px;
                    color[index] = colour[j * kMaxPixelsPerSide + i];
                    depthOut[index] = depth[j * kMaxPixelsPerSide + i];
                }
            }
        }

        class CudaBackend : public Backend {
            public:
                explicit CudaBackend(const BackendConfig& cfg) : config(cfg) {
                    if (cfg.tileSize > kMaxTileSize)
                        throw std::invalid_argument("cuda backend supports --tile-size up to " + std::to_string(kMaxTileSize));
                    int count = 0;
                    cudaCheck(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
                    if (count == 0) throw std::runtime_error("no CUDA device found");
                    cudaCheck(cudaEventCreate(&evStart), "cudaEventCreate");
                    cudaCheck(cudaEventCreate(&evUploaded), "cudaEventCreate");
                    cudaCheck(cudaEventCreate(&evRastered), "cudaEventCreate");
                    cudaCheck(cudaEventCreate(&evDownloaded), "cudaEventCreate");
                }

                ~CudaBackend() override {
                    cudaEventDestroy(evStart);
                    cudaEventDestroy(evUploaded);
                    cudaEventDestroy(evRastered);
                    cudaEventDestroy(evDownloaded);
                    freeTextures();
                }

                std::string name() const override { return "cuda"; }
                int threads() const override { return 1; }   // CPU stages are single-threaded

                void render(const MeshData& mesh, const FrameParams& params,
                    Framebuffer& fb, FrameStats& stats) override {
                    const size_t numVerts = mesh.vertices.size();
                    const size_t numTris = mesh.indices.size() / 3;

                    if (grid.width != fb.width || grid.height != fb.height)
                        grid = TileGrid::make(fb.width, fb.height, config.tileSize);
                    prepareChunks(numTris, grid, chunks);
                    clipVerts.resize(numVerts);
                    const ShadingContext ctx = makeShadingContext(mesh, params);
                    uploadTexturesIfNeeded(mesh);

                    // ---- CPU stages, as in the sequential backend
                    auto t0 = Clock::now();
                    transformVertices(mesh.vertices.data(), clipVerts.data(), 0, numVerts, params);

                    auto t1 = Clock::now();
                    size_t visible = 0;
                    for (auto& chunk : chunks)
                        visible += setupChunk(mesh, clipVerts.data(), params, fb.width, fb.height, chunk);

                    auto t2 = Clock::now();
                    for (auto& chunk : chunks) binChunk(grid, chunk);
                    flattenBins();

                    // ---- GPU: upload, rasterize, download
                    auto t3 = Clock::now();
                    const size_t numPixels = static_cast<size_t>(fb.width) * fb.height;
                    dTris.reserve(visible);
                    dTileOffsets.reserve(tileOffsets.size());
                    dTileTris.reserve(tileTris.size());
                    dColor.reserve(numPixels);
                    dDepth.reserve(numPixels);

                    cudaCheck(cudaEventRecord(evStart), "cudaEventRecord");
                    size_t offset = 0;
                    for (const auto& chunk : chunks) {
                        if (chunk.tris.empty()) continue;
                        cudaCheck(cudaMemcpyAsync(dTris.data() + offset, chunk.tris.data(),
                            chunk.tris.size() * sizeof(ScreenTri), cudaMemcpyHostToDevice), "upload triangles");
                        offset += chunk.tris.size();
                    }
                    cudaCheck(cudaMemcpyAsync(dTileOffsets.data(), tileOffsets.data(),
                        tileOffsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload tile offsets");
                    if (!tileTris.empty())
                        cudaCheck(cudaMemcpyAsync(dTileTris.data(), tileTris.data(),
                            tileTris.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload tile lists");
                    cudaCheck(cudaEventRecord(evUploaded), "cudaEventRecord");

                    dim3 block(kBlockSide, kBlockSide);
                    rasterKernel<<<grid.count(), block>>>(dTris.data(), dTileOffsets.data(), dTileTris.data(),
                        grid.tilesX, grid.tileSize, fb.width, fb.height, dTextureViews.data(), ctx.lightDir,
                        dColor.data(), dDepth.data());
                    cudaCheck(cudaGetLastError(), "rasterKernel launch");
                    cudaCheck(cudaEventRecord(evRastered), "cudaEventRecord");

                    cudaCheck(cudaMemcpyAsync(fb.color.data(), dColor.data(), numPixels * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost), "download colour");
                    cudaCheck(cudaMemcpyAsync(fb.depth.data(), dDepth.data(), numPixels * sizeof(float),
                        cudaMemcpyDeviceToHost), "download depth");
                    cudaCheck(cudaEventRecord(evDownloaded), "cudaEventRecord");
                    cudaCheck(cudaEventSynchronize(evDownloaded), "cudaEventSynchronize");
                    auto t4 = Clock::now();

                    float uploadMs = 0, rasterMs = 0, downloadMs = 0;
                    cudaCheck(cudaEventElapsedTime(&uploadMs, evStart, evUploaded), "cudaEventElapsedTime");
                    cudaCheck(cudaEventElapsedTime(&rasterMs, evUploaded, evRastered), "cudaEventElapsedTime");
                    cudaCheck(cudaEventElapsedTime(&downloadMs, evRastered, evDownloaded), "cudaEventElapsedTime");

                    stats.visibleTriangles = visible;
                    stats.clearMs = 0.0;   // fused into the raster kernel (every pixel is written)
                    stats.transformMs = elapsedMs(t0, t1);
                    stats.setupMs = elapsedMs(t1, t2);
                    stats.binMs = elapsedMs(t2, t3);
                    stats.rasterMs = rasterMs;
                    stats.transferMs = uploadMs + downloadMs;
                    stats.totalMs = elapsedMs(t0, t4);
                }

            private:
                BackendConfig config;
                TileGrid grid;
                std::vector<TriangleChunk> chunks;
                std::vector<ClipVertex> clipVerts;

                // Bins flattened for the GPU: tile t's triangles are
                // tileTris[tileOffsets[t] .. tileOffsets[t + 1]), as global indices
                // into the concatenation of all chunks' triangles, in chunk order.
                std::vector<uint32_t> tileOffsets;
                std::vector<uint32_t> tileTris;
                std::vector<uint32_t> chunkBase;

                DeviceBuffer<ScreenTri> dTris;
                DeviceBuffer<uint32_t> dTileOffsets;
                DeviceBuffer<uint32_t> dTileTris;
                DeviceBuffer<uint32_t> dColor;
                DeviceBuffer<float> dDepth;

                // Textures stay on the GPU between frames; re-uploaded if the mesh changes.
                const MeshData* textureMesh = nullptr;
                const uint32_t* textureKey = nullptr;
                size_t textureCount = 0;
                std::vector<uint32_t*> dTexels;
                DeviceBuffer<TextureView> dTextureViews;

                cudaEvent_t evStart = nullptr, evUploaded = nullptr, evRastered = nullptr, evDownloaded = nullptr;

                void flattenBins() {
                    const int numTiles = grid.count();
                    chunkBase.resize(chunks.size());
                    uint32_t base = 0;
                    for (size_t c = 0; c < chunks.size(); ++c) {
                        chunkBase[c] = base;
                        base += static_cast<uint32_t>(chunks[c].tris.size());
                    }
                    tileOffsets.assign(static_cast<size_t>(numTiles) + 1, 0u);
                    for (int t = 0; t < numTiles; ++t) {
                        uint32_t count = 0;
                        for (const auto& chunk : chunks) count += static_cast<uint32_t>(chunk.bins[t].size());
                        tileOffsets[t + 1] = tileOffsets[t] + count;
                    }
                    tileTris.resize(tileOffsets[numTiles]);
                    for (int t = 0; t < numTiles; ++t) {
                        uint32_t out = tileOffsets[t];
                        for (size_t c = 0; c < chunks.size(); ++c)
                            for (uint32_t i : chunks[c].bins[t]) tileTris[out++] = chunkBase[c] + i;
                    }
                }

                void freeTextures() {
                    for (uint32_t* p : dTexels) cudaFree(p);
                    dTexels.clear();
                    textureMesh = nullptr;
                    textureKey = nullptr;
                    textureCount = 0;
                }

                void uploadTexturesIfNeeded(const MeshData& mesh) {
                    const uint32_t* key = mesh.textures.empty() ? nullptr : mesh.textures[0].texels.data();
                    if (textureMesh == &mesh && textureKey == key && textureCount == mesh.textures.size()) return;
                    freeTextures();
                    std::vector<TextureView> views;
                    for (const auto& tex : mesh.textures) {
                        uint32_t* d = nullptr;
                        cudaCheck(cudaMalloc(&d, std::max<size_t>(tex.texels.size(), 1) * sizeof(uint32_t)), "cudaMalloc texture");
                        dTexels.push_back(d);
                        cudaCheck(cudaMemcpy(d, tex.texels.data(), tex.texels.size() * sizeof(uint32_t),
                            cudaMemcpyHostToDevice), "upload texture");
                        views.push_back(TextureView{tex.width, tex.height, d});
                    }
                    dTextureViews.reserve(views.size());
                    if (!views.empty())
                        cudaCheck(cudaMemcpy(dTextureViews.data(), views.data(), views.size() * sizeof(TextureView),
                            cudaMemcpyHostToDevice), "upload texture views");
                    textureMesh = &mesh;
                    textureKey = key;
                    textureCount = mesh.textures.size();
                }
        };
    }

    std::unique_ptr<Backend> makeCudaBackend(const BackendConfig& config) {
        return std::make_unique<CudaBackend>(config);
    }
}
