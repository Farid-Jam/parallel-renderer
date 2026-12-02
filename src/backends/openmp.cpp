#include "my_renderer/backend.h"
#include "my_renderer/backends.h"

#include <algorithm>
#include <omp.h>

namespace my_renderer {
    namespace {
        /*
            OpenMP parallel template

            executes a provided work function in parallel specified by a schedule type
        */
        template <typename work>
        void parallel_for(int count, int thread_count, Schedule schedule, const work& work_) 
        {
            // note: add more schedule cases later if needed
            if (schedule == Schedule::Static) 
            {
                #pragma omp parallel for num_threads(thread_count) schedule(static)
                for (int i = 0; i < count; i++) work_(i);
            }
            else 
            {
                #pragma omp parallel for num_threads(thread_count) schedule(dynamic, 1)
                for (int i = 0; i < count; i++) work_(i);
            }
        }

        /*  
            Single-threaded baseline. Runs exactly the same stages as the parallel
            backends (including chunking, tiling and binning) so that measured
            speedup reflects parallelism rather than an algorithmic difference.
        */
        class OpenMPBackend : public Backend
        {
            public:
                explicit OpenMPBackend(const BackendConfig& cfg) : config(cfg){}
                // renderer name override
                std::string name() const override { return "omp"; }
                // thread number override for renderer
                int threads() const override { return std::max(1, config.threads); }

                void render(
                    const MeshData& mesh,
                    const FrameParams& params,
                    Framebuffer& fb,
                    FrameStats& stats
                ) override 
                {
                    const size_t numVerts = mesh.vertices.size();
                    const size_t numTris = mesh.indices.size() / 3;

                    if (grid.width != fb.width || grid.height != fb.height)
                        grid = TileGrid::make(fb.width, fb.height, config.tileSize);
                    prepareChunks(numTris, grid, chunks);
                    clipVerts.resize(numVerts);
                    const ShadingContext ctx = makeShadingContext(mesh, params);

                    const int thread_count = threads();
                    const int tile_count = grid.count();
                    const int chunk_count = static_cast<int>(chunks.size());
                    constexpr size_t vertex_block_size = 4096;
                    const int block_count = static_cast<int>((numVerts + vertex_block_size - 1) / vertex_block_size);

                    // clear tiles
                    auto t0 = Clock::now();
                    parallel_for(
                        tile_count,
                        thread_count,
                        config.schedule,
                        [&](int tile) { fb.clearRect(grid.tile(tile), params.background); }
                    );

                    // transform block of vertices
                    auto t1 = Clock::now();
                    parallel_for(
                        block_count,
                        thread_count,
                        config.schedule,
                        [&](int block)
                        {
                            const size_t begin = static_cast<size_t>(block) * vertex_block_size;
                            const size_t end = std::min(begin + vertex_block_size, numVerts);
                            transformVertices(mesh.vertices.data(), clipVerts.data(), begin, end, params);
                        }
                    );

                    // set up chunks of triangles
                    auto t2 = Clock::now();
                    parallel_for(
                        chunk_count,
                        thread_count,
                        config.schedule,
                        [&](int chunk) { setupChunk(mesh, clipVerts.data(), params, fb.width, fb.height, chunks[chunk]); }
                    );

                    size_t visible = 0;
                    for (const auto& chunk : chunks) visible += chunk.tris.size();

                    // bin triangle chunks
                    auto t3 = Clock::now();
                    parallel_for(
                        chunk_count,
                        thread_count,
                        config.schedule,
                        [&](int chunk) { binChunk(grid, chunks[chunk]); }
                    );

                    // draw tiles
                    auto t4 = Clock::now();
                    parallel_for(
                        tile_count,
                        thread_count,
                        config.schedule,
                        [&](int tile) { rasterizeTile(chunks, tile, grid.tile(tile), ctx, fb); }
                    );

                    auto t5 = Clock::now();





                    stats.visibleTriangles = visible;
                    stats.clearMs = elapsedMs(t0, t1);
                    stats.transformMs = elapsedMs(t1, t2);
                    stats.setupMs = elapsedMs(t2, t3);
                    stats.binMs = elapsedMs(t3, t4);
                    stats.rasterMs = elapsedMs(t4, t5);
                    stats.totalMs = elapsedMs(t0, t5);
                }

            private:
                BackendConfig config;
                TileGrid grid;
                std::vector<TriangleChunk> chunks;
                std::vector<ClipVertex> clipVerts;
        };
    }

    std::unique_ptr<Backend> makeOpenMPBackend(const BackendConfig& config) {
        return std::make_unique<OpenMPBackend>(config);
    }
}
