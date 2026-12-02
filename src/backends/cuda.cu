// CUDA backends.
//
//   cuda-raster  (step 1) CPU runs transform, setup and binning exactly as `seq`;
//                screen triangles and per-tile lists are uploaded every frame and
//                only rasterization runs on the GPU.
//   cuda         (step 2) the whole pipeline runs on the GPU. The mesh, materials
//                and textures are uploaded once; each frame only the finished
//                colour and depth buffers are copied back.
//
// GPU pipeline (cuda):
//   transform   1 thread per vertex
//   setup       1 thread per input triangle. Clipping makes the output size vary
//               (0-6 screen triangles), so: count pass -> exclusive prefix sum
//               (CUB) -> write pass. Screen triangles end up in input order, the
//               same order the CPU backends produce.
//   bin         1 thread per screen triangle writes a (tile, triangle) pair for
//               each tile its bounding box touches; a stable radix sort by tile
//               (CUB) groups them while keeping triangle order within each tile.
//   raster      1 block of 16x16 threads per tile, shared with cuda-raster.
//
// All per-vertex, per-triangle and per-pixel maths is the shared code in
// raster_core.h. Compiled with --fmad=false (and the CPU with -ffp-contract=off)
// both backends produce images bit-identical to `seq`.

#include "my_renderer/backend.h"
#include "my_renderer/backends.h"
#include "my_renderer/raster_core.h"
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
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
                void upload(const T* src, size_t count) {
                    reserve(count);
                    if (count) cudaCheck(cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice), "upload");
                }
                T* data() const { return ptr; }
                size_t bytes() const { return capacity * sizeof(T); }

            private:
                T* ptr = nullptr;
                size_t capacity = 0;
        };

        inline unsigned blocksFor(size_t n, unsigned threads) {
            return static_cast<unsigned>((std::max<size_t>(n, 1) + threads - 1) / threads);
        }

        constexpr unsigned kThreads = 256;              // threads per block for 1D kernels
        constexpr int kBlockSide = 16;                  // raster: threads per tile side
        constexpr int kMaxPixelsPerSide = 4;            // raster: pixels per thread per side -> tiles up to 64
        constexpr int kMaxTileSize = kBlockSide * kMaxPixelsPerSide;
        constexpr int kBatch = 64;                      // raster: triangles staged in shared memory at once

        // ------------------------------------------------------------------ kernels

        __global__ void transformKernel(const Vertex* __restrict__ in, size_t count, Mat4 mvp, Mat4 model,
            Mat4 normalMat, ClipVertex* __restrict__ out) {
            size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < count) transformVertex(in[i], mvp, model, normalMat, out[i]);
        }

        struct CountEmit {
            int count = 0;
            RENDERER_HD void operator()(const ScreenTri&) { ++count; }
        };

        struct WriteEmit {
            ScreenTri* out;
            uint32_t next;
            RENDERER_HD void operator()(const ScreenTri& t) { out[next++] = t; }
        };

        __device__ MaterialView triangleMaterial(size_t t, const uint32_t* triMaterials, const MaterialView* materials) {
            if (!triMaterials)   // same as the CPU's default Material
                return MaterialView{Vec3{1.0f, 1.0f, 1.0f}, -1, Vec3{0.0f, 0.0f, 0.0f}, -1, -1};
            return materials[triMaterials[t]];
        }

        // Pass 1: how many screen triangles each input triangle produces. counts has numTris + 1
        // entries; the last is left at 0 so the exclusive scan's last element is the total.
        __global__ void setupCountKernel(const ClipVertex* __restrict__ verts, const uint32_t* __restrict__ indices,
            const uint32_t* triMaterials, const MaterialView* materials, size_t numTris, SetupParams params,
            uint32_t* counts) {
            size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t >= numTris) return;
            const uint32_t* idx = indices + 3 * t;
            CountEmit emit;
            setupTriangleCore(verts[idx[0]], verts[idx[1]], verts[idx[2]],
                triangleMaterial(t, triMaterials, materials), params, emit);
            counts[t] = static_cast<uint32_t>(emit.count);
        }

        // Pass 2: write each input triangle's screen triangles at its offset.
        __global__ void setupWriteKernel(const ClipVertex* __restrict__ verts, const uint32_t* __restrict__ indices,
            const uint32_t* triMaterials, const MaterialView* materials, size_t numTris, SetupParams params,
            const uint32_t* __restrict__ offsets, ScreenTri* __restrict__ out) {
            size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t >= numTris) return;
            if (offsets[t + 1] == offsets[t]) return;   // nothing to write
            const uint32_t* idx = indices + 3 * t;
            WriteEmit emit{out, offsets[t]};
            setupTriangleCore(verts[idx[0]], verts[idx[1]], verts[idx[2]],
                triangleMaterial(t, triMaterials, materials), params, emit);
        }

        __device__ void tileRange(const ScreenTri& t, int tileSize, int& tx0, int& tx1, int& ty0, int& ty1) {
            tx0 = t.minX / tileSize; tx1 = t.maxX / tileSize;
            ty0 = t.minY / tileSize; ty1 = t.maxY / tileSize;
        }

        // Number of tiles each screen triangle's bounding box touches (counts has numTris + 1 entries).
        __global__ void binCountKernel(const ScreenTri* __restrict__ tris, uint32_t numTris, int tileSize,
            uint32_t* counts) {
            uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= numTris) return;
            int tx0, tx1, ty0, ty1;
            tileRange(tris[i], tileSize, tx0, tx1, ty0, ty1);
            counts[i] = static_cast<uint32_t>((tx1 - tx0 + 1) * (ty1 - ty0 + 1));
        }

        // Writes (tile, triangle) pairs and counts triangles per tile.
        __global__ void binEmitKernel(const ScreenTri* __restrict__ tris, uint32_t numTris, int tileSize, int tilesX,
            const uint32_t* __restrict__ offsets, uint32_t* keys, uint32_t* values, uint32_t* tileCounts) {
            uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= numTris) return;
            int tx0, tx1, ty0, ty1;
            tileRange(tris[i], tileSize, tx0, tx1, ty0, ty1);
            uint32_t out = offsets[i];
            for (int ty = ty0; ty <= ty1; ++ty) {
                for (int tx = tx0; tx <= tx1; ++tx) {
                    uint32_t tile = static_cast<uint32_t>(ty * tilesX + tx);
                    keys[out] = tile;
                    values[out] = i;
                    ++out;
                    atomicAdd(&tileCounts[tile], 1u);   // order-independent: only the totals are used
                }
            }
        }

        // Samples = 1: one depth/colour per pixel. Samples = 4: 4x MSAA via the shared
        // msaaPixel(), resolved here before writing, so only the final image leaves the GPU.
        template <int Samples>
        __global__ void rasterKernel(const ScreenTri* __restrict__ tris, const uint32_t* __restrict__ tileOffsets,
            const uint32_t* __restrict__ tileTris, int tilesX, int tileSize, int width, int height,
            const TextureView* textures, Vec3 lightDir, uint32_t background, SkyGradient sky,
            uint32_t* color, float* depthOut) {
            __shared__ ScreenTri batch[kBatch];

            const int tile = blockIdx.x;
            const int tileX0 = (tile % tilesX) * tileSize;
            const int tileY0 = (tile / tilesX) * tileSize;
            const int tileX1 = min(tileX0 + tileSize, width);
            const int tileY1 = min(tileY0 + tileSize, height);
            const int tid = threadIdx.y * kBlockSide + threadIdx.x;
            const int perSide = (tileSize + kBlockSide - 1) / kBlockSide;

            float depth[kMaxPixelsPerSide * kMaxPixelsPerSide * Samples];
            uint32_t colour[kMaxPixelsPerSide * kMaxPixelsPerSide * Samples];
            for (int j = 0; j < kMaxPixelsPerSide; ++j) {
                for (int i = 0; i < kMaxPixelsPerSide; ++i) {
                    const int px = tileX0 + threadIdx.x + i * kBlockSide;
                    const int py = tileY0 + threadIdx.y + j * kBlockSide;
                    const uint32_t bg = (px < width && py < height) ? backgroundAt(sky, background, px, py, width, height)
                                                                    : background;
                    for (int s = 0; s < Samples; ++s) {
                        depth[(j * kMaxPixelsPerSide + i) * Samples + s] = 0.0f;
                        colour[(j * kMaxPixelsPerSide + i) * Samples + s] = bg;
                    }
                }
            }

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
                    EdgeSetup es;
                    if (Samples > 1) es = edgeSetup(t);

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
                            if (Samples > 1) {
                                const int p = (j * kMaxPixelsPerSide + i) * Samples;
                                msaaPixel(t, es, e0, e1, e2, textures, lightDir, depth + p, colour + p);
                                continue;
                            }
                            if (((e0 + bias0) | (e1 + bias1) | (e2 + bias2)) < 0) continue;

                            // Same expressions as the CPU rasterizer.
                            const float l0 = static_cast<float>(e0) * t.invArea;
                            const float l1 = static_cast<float>(e1) * t.invArea;
                            const float l2 = static_cast<float>(e2) * t.invArea;
                            const float z = l0 * t.z[0] + l1 * t.z[1] + l2 * t.z[2];
                            const int p = j * kMaxPixelsPerSide + i;
                            // Cut-out pixels (alpha mask) write neither colour nor depth.
                            if (z > depth[p] && alphaTest(t, l0, l1, l2, z, textures)) {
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
                    const int p = (j * kMaxPixelsPerSide + i) * Samples;
                    if (Samples > 1) {
                        color[index] = resolveColour(colour + p);
                        depthOut[index] = resolveDepth(depth + p);
                    } else {
                        color[index] = colour[p];
                        depthOut[index] = depth[p];
                    }
                }
            }
        }

        // ------------------------------------------------------------------ backend

        class CudaBackend : public Backend {
            public:
                CudaBackend(const BackendConfig& cfg, bool fullPipeline) : config(cfg), full(fullPipeline) {
                    if (cfg.tileSize > kMaxTileSize)
                        throw std::invalid_argument("cuda backends support --tile-size up to " + std::to_string(kMaxTileSize));
                    int count = 0;
                    cudaCheck(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
                    if (count == 0) throw std::runtime_error("no CUDA device found");
                    for (auto& e : events) cudaCheck(cudaEventCreate(&e), "cudaEventCreate");
                }

                ~CudaBackend() override {
                    for (auto& e : events) cudaEventDestroy(e);
                    freeTextures();
                }

                std::string name() const override { return full ? "cuda" : "cuda-raster"; }
                int threads() const override { return 1; }   // CPU work is single-threaded

                void render(const MeshData& mesh, const FrameParams& params,
                    Framebuffer& fb, FrameStats& stats) override {
                    if (grid.width != fb.width || grid.height != fb.height)
                        grid = TileGrid::make(fb.width, fb.height, config.tileSize);
                    uploadTexturesIfNeeded(mesh);
                    if (full) renderFull(mesh, params, fb, stats);
                    else renderRasterOnly(mesh, params, fb, stats);
                }

            private:
                enum Event { EvStart, EvTransform, EvSetup, EvBin, EvUpload, EvRaster, EvDownload, NumEvents };

                BackendConfig config;
                bool full;
                TileGrid grid;
                cudaEvent_t events[NumEvents] = {};

                // cuda-raster: CPU-side state
                std::vector<TriangleChunk> chunks;
                std::vector<ClipVertex> clipVerts;
                std::vector<uint32_t> tileOffsets;     // flattened bins (see flattenBins)
                std::vector<uint32_t> tileTris;
                std::vector<uint32_t> chunkBase;

                // Mesh kept on the GPU (cuda)
                const MeshData* meshKey = nullptr;
                const Vertex* meshVertsKey = nullptr;
                size_t meshVertCount = 0, meshIndexCount = 0;
                DeviceBuffer<Vertex> dVertices;
                DeviceBuffer<uint32_t> dIndices;
                DeviceBuffer<uint32_t> dTriMaterials;
                DeviceBuffer<MaterialView> dMaterials;
                bool hasMaterials = false;

                // Per-frame GPU buffers
                DeviceBuffer<ClipVertex> dClip;
                DeviceBuffer<uint32_t> dCounts, dOffsets;               // setup: per input triangle
                DeviceBuffer<uint32_t> dPairCounts, dPairOffsets;       // bin: per screen triangle
                DeviceBuffer<uint32_t> dKeys, dKeysSorted, dValues, dValuesSorted;
                DeviceBuffer<uint32_t> dTileCounts;
                DeviceBuffer<unsigned char> dTemp;                      // CUB scratch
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
                DeviceBuffer<TextureView> dTextureViews;        // with mipmap levels
                DeviceBuffer<TextureView> dTextureViewsNoMips;  // same textures, level 0 only (--mipmaps off)

                void record(Event e) { cudaCheck(cudaEventRecord(events[e]), "cudaEventRecord"); }

                float between(Event a, Event b) {
                    float ms = 0.0f;
                    cudaCheck(cudaEventElapsedTime(&ms, events[a], events[b]), "cudaEventElapsedTime");
                    return ms;
                }

                // Exclusive prefix sum of n values into out (CUB). Returns nothing; out[n-1] is the
                // total if in[n-1] == 0.
                void exclusiveScan(const uint32_t* in, uint32_t* out, size_t n) {
                    size_t bytes = 0;
                    cudaCheck(cub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, static_cast<int>(n)), "scan size");
                    dTemp.reserve(bytes);
                    cudaCheck(cub::DeviceScan::ExclusiveSum(dTemp.data(), bytes, in, out, static_cast<int>(n)), "scan");
                }

                uint32_t readBack(const uint32_t* devicePtr) {
                    uint32_t v = 0;
                    cudaCheck(cudaMemcpy(&v, devicePtr, sizeof(uint32_t), cudaMemcpyDeviceToHost), "read total");
                    return v;
                }

                void download(Framebuffer& fb) {
                    const size_t numPixels = static_cast<size_t>(fb.width) * fb.height;
                    cudaCheck(cudaMemcpyAsync(fb.color.data(), dColor.data(), numPixels * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost), "download colour");
                    cudaCheck(cudaMemcpyAsync(fb.depth.data(), dDepth.data(), numPixels * sizeof(float),
                        cudaMemcpyDeviceToHost), "download depth");
                }

                void launchRaster(const ScreenTri* tris, const uint32_t* offsets, const uint32_t* list,
                    const FrameParams& params, Framebuffer& fb) {
                    const size_t numPixels = static_cast<size_t>(fb.width) * fb.height;
                    dColor.reserve(numPixels);
                    dDepth.reserve(numPixels);
                    dim3 block(kBlockSide, kBlockSide);
                    const TextureView* views = params.mipmaps ? dTextureViews.data() : dTextureViewsNoMips.data();
                    if (params.msaa == kMsaaSamples)
                        rasterKernel<kMsaaSamples><<<grid.count(), block>>>(tris, offsets, list, grid.tilesX,
                            grid.tileSize, fb.width, fb.height, views, normalize(params.lightDir),
                            params.background, params.sky, dColor.data(), dDepth.data());
                    else
                        rasterKernel<1><<<grid.count(), block>>>(tris, offsets, list, grid.tilesX, grid.tileSize,
                            fb.width, fb.height, views, normalize(params.lightDir),
                            params.background, params.sky, dColor.data(), dDepth.data());
                    cudaCheck(cudaGetLastError(), "rasterKernel launch");
                }

                // ---------------------------------------------------------- cuda (full GPU pipeline)

                void uploadMeshIfNeeded(const MeshData& mesh) {
                    if (meshKey == &mesh && meshVertsKey == mesh.vertices.data()
                        && meshVertCount == mesh.vertices.size() && meshIndexCount == mesh.indices.size()) return;
                    auto t0 = Clock::now();
                    dVertices.upload(mesh.vertices.data(), mesh.vertices.size());
                    dIndices.upload(mesh.indices.data(), mesh.indices.size());
                    hasMaterials = !mesh.triangleMaterials.empty() && !mesh.materials.empty();
                    if (hasMaterials) {
                        std::vector<MaterialView> views;
                        for (const auto& m : mesh.materials) views.push_back(m.view());
                        dMaterials.upload(views.data(), views.size());
                        dTriMaterials.upload(mesh.triangleMaterials.data(), mesh.triangleMaterials.size());
                    }
                    cudaCheck(cudaDeviceSynchronize(), "mesh upload");
                    meshKey = &mesh;
                    meshVertsKey = mesh.vertices.data();
                    meshVertCount = mesh.vertices.size();
                    meshIndexCount = mesh.indices.size();
                    std::fprintf(stderr, "cuda: uploaded mesh (%.1f MB) in %.1f ms\n",
                        (mesh.vertices.size() * sizeof(Vertex) + mesh.indices.size() * sizeof(uint32_t)) / 1048576.0,
                        elapsedMs(t0, Clock::now()));
                }

                void renderFull(const MeshData& mesh, const FrameParams& params, Framebuffer& fb, FrameStats& stats) {
                    uploadMeshIfNeeded(mesh);
                    const size_t numVerts = mesh.vertices.size();
                    const size_t numTris = mesh.indices.size() / 3;
                    const int numTiles = grid.count();
                    const SetupParams sp = params.setupParams(fb.width, fb.height);
                    const Mat4 mvp = params.viewProj * params.model;   // same product as the CPU

                    auto t0 = Clock::now();
                    record(EvStart);

                    // Transform
                    dClip.reserve(numVerts);
                    if (numVerts)
                        transformKernel<<<blocksFor(numVerts, kThreads), kThreads>>>(dVertices.data(), numVerts,
                            mvp, params.model, params.normalMat, dClip.data());
                    cudaCheck(cudaGetLastError(), "transformKernel launch");
                    record(EvTransform);

                    // Setup: count -> scan -> write
                    const uint32_t* triMats = hasMaterials ? dTriMaterials.data() : nullptr;
                    dCounts.reserve(numTris + 1);
                    dOffsets.reserve(numTris + 1);
                    cudaCheck(cudaMemsetAsync(dCounts.data(), 0, (numTris + 1) * sizeof(uint32_t)), "memset");
                    if (numTris)
                        setupCountKernel<<<blocksFor(numTris, kThreads), kThreads>>>(dClip.data(), dIndices.data(),
                            triMats, dMaterials.data(), numTris, sp, dCounts.data());
                    cudaCheck(cudaGetLastError(), "setupCountKernel launch");
                    exclusiveScan(dCounts.data(), dOffsets.data(), numTris + 1);
                    const uint32_t numScreen = readBack(dOffsets.data() + numTris);
                    dTris.reserve(numScreen);
                    if (numTris)
                        setupWriteKernel<<<blocksFor(numTris, kThreads), kThreads>>>(dClip.data(), dIndices.data(),
                            triMats, dMaterials.data(), numTris, sp, dOffsets.data(), dTris.data());
                    cudaCheck(cudaGetLastError(), "setupWriteKernel launch");
                    record(EvSetup);

                    // Bin: count -> scan -> emit pairs -> stable sort by tile -> tile offsets
                    dPairCounts.reserve(numScreen + 1);
                    dPairOffsets.reserve(numScreen + 1);
                    cudaCheck(cudaMemsetAsync(dPairCounts.data(), 0, (numScreen + 1) * sizeof(uint32_t)), "memset");
                    if (numScreen)
                        binCountKernel<<<blocksFor(numScreen, kThreads), kThreads>>>(dTris.data(), numScreen,
                            grid.tileSize, dPairCounts.data());
                    cudaCheck(cudaGetLastError(), "binCountKernel launch");
                    exclusiveScan(dPairCounts.data(), dPairOffsets.data(), numScreen + 1);
                    const uint32_t numPairs = readBack(dPairOffsets.data() + numScreen);

                    dKeys.reserve(numPairs); dKeysSorted.reserve(numPairs);
                    dValues.reserve(numPairs); dValuesSorted.reserve(numPairs);
                    dTileCounts.reserve(numTiles + 1);
                    dTileOffsets.reserve(numTiles + 1);
                    cudaCheck(cudaMemsetAsync(dTileCounts.data(), 0, (numTiles + 1) * sizeof(uint32_t)), "memset");
                    if (numScreen)
                        binEmitKernel<<<blocksFor(numScreen, kThreads), kThreads>>>(dTris.data(), numScreen,
                            grid.tileSize, grid.tilesX, dPairOffsets.data(), dKeys.data(), dValues.data(),
                            dTileCounts.data());
                    cudaCheck(cudaGetLastError(), "binEmitKernel launch");
                    if (numPairs) {
                        int endBit = 1;
                        while ((1 << endBit) < numTiles) ++endBit;
                        size_t bytes = 0;
                        cudaCheck(cub::DeviceRadixSort::SortPairs(nullptr, bytes, dKeys.data(), dKeysSorted.data(),
                            dValues.data(), dValuesSorted.data(), static_cast<int>(numPairs), 0, endBit), "sort size");
                        dTemp.reserve(bytes);
                        cudaCheck(cub::DeviceRadixSort::SortPairs(dTemp.data(), bytes, dKeys.data(), dKeysSorted.data(),
                            dValues.data(), dValuesSorted.data(), static_cast<int>(numPairs), 0, endBit), "sort");
                    }
                    exclusiveScan(dTileCounts.data(), dTileOffsets.data(), numTiles + 1);
                    record(EvBin);

                    // Raster, then copy the image back
                    launchRaster(dTris.data(), dTileOffsets.data(), dValuesSorted.data(), params, fb);
                    record(EvRaster);
                    download(fb);
                    record(EvDownload);
                    cudaCheck(cudaEventSynchronize(events[EvDownload]), "cudaEventSynchronize");
                    auto t1 = Clock::now();

                    stats.visibleTriangles = numScreen;
                    stats.clearMs = 0.0;   // fused into the raster kernel (every pixel is written)
                    stats.transformMs = between(EvStart, EvTransform);
                    stats.setupMs = between(EvTransform, EvSetup);
                    stats.binMs = between(EvSetup, EvBin);
                    stats.rasterMs = between(EvBin, EvRaster);
                    stats.transferMs = between(EvRaster, EvDownload);
                    stats.totalMs = elapsedMs(t0, t1);
                }

                // ---------------------------------------------------------- cuda-raster (step 1)

                void renderRasterOnly(const MeshData& mesh, const FrameParams& params, Framebuffer& fb,
                    FrameStats& stats) {
                    const size_t numVerts = mesh.vertices.size();
                    const size_t numTris = mesh.indices.size() / 3;
                    prepareChunks(numTris, grid, chunks);
                    clipVerts.resize(numVerts);

                    // CPU stages, as in the sequential backend
                    auto t0 = Clock::now();
                    transformVertices(mesh.vertices.data(), clipVerts.data(), 0, numVerts, params);
                    auto t1 = Clock::now();
                    size_t visible = 0;
                    for (auto& chunk : chunks)
                        visible += setupChunk(mesh, clipVerts.data(), params, fb.width, fb.height, chunk);
                    auto t2 = Clock::now();
                    for (auto& chunk : chunks) binChunk(grid, chunk);
                    flattenBins();
                    auto t3 = Clock::now();

                    // Upload, rasterize, download
                    dTris.reserve(visible);
                    dTileOffsets.reserve(tileOffsets.size());
                    dTileTris.reserve(tileTris.size());
                    record(EvStart);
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
                    record(EvUpload);
                    launchRaster(dTris.data(), dTileOffsets.data(), dTileTris.data(), params, fb);
                    record(EvRaster);
                    download(fb);
                    record(EvDownload);
                    cudaCheck(cudaEventSynchronize(events[EvDownload]), "cudaEventSynchronize");
                    auto t4 = Clock::now();

                    stats.visibleTriangles = visible;
                    stats.clearMs = 0.0;
                    stats.transformMs = elapsedMs(t0, t1);
                    stats.setupMs = elapsedMs(t1, t2);
                    stats.binMs = elapsedMs(t2, t3);
                    stats.rasterMs = between(EvUpload, EvRaster);
                    stats.transferMs = between(EvStart, EvUpload) + between(EvRaster, EvDownload);
                    stats.totalMs = elapsedMs(t0, t4);
                }

                // Bins flattened for the GPU: tile t's triangles are
                // tileTris[tileOffsets[t] .. tileOffsets[t + 1]), as global indices
                // into the concatenation of all chunks' triangles, in chunk order.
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

                // ---------------------------------------------------------- textures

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
                        TextureView view = tex.view();
                        view.texels = d;   // same image, device copy
                        views.push_back(view);
                    }
                    dTextureViews.reserve(views.size());
                    dTextureViewsNoMips.reserve(views.size());
                    if (!views.empty()) {
                        cudaCheck(cudaMemcpy(dTextureViews.data(), views.data(), views.size() * sizeof(TextureView),
                            cudaMemcpyHostToDevice), "upload texture views");
                        for (auto& v : views) v.levelCount = 1;
                        cudaCheck(cudaMemcpy(dTextureViewsNoMips.data(), views.data(), views.size() * sizeof(TextureView),
                            cudaMemcpyHostToDevice), "upload texture views");
                    }
                    textureMesh = &mesh;
                    textureKey = key;
                    textureCount = mesh.textures.size();
                }
        };
    }

    std::unique_ptr<Backend> makeCudaBackend(const BackendConfig& config) {
        return std::make_unique<CudaBackend>(config, true);
    }

    std::unique_ptr<Backend> makeCudaRasterBackend(const BackendConfig& config) {
        return std::make_unique<CudaBackend>(config, false);
    }
}
