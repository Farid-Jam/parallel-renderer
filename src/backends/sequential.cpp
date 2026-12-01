#include "my_renderer/backend.h"
#include "my_renderer/backends.h"

namespace my_renderer {
    namespace {
        // Single-threaded baseline. Runs exactly the same stages as the parallel
        // backends (including tiling and binning) so that measured speedup
        // reflects parallelism rather than an algorithmic difference.
        class SequentialBackend : public Backend {
            public:
                explicit SequentialBackend(const BackendConfig& cfg) : config(cfg) {}

                std::string name() const override { return "seq"; }
                int threads() const override { return 1; }

                void render(const MeshData& mesh, const FrameParams& params,
                    Framebuffer& fb, FrameStats& stats) override {
                    const size_t numVerts = mesh.vertices.size();
                    const size_t numTris = mesh.indices.size() / 3;

                    if (grid.width != fb.width || grid.height != fb.height) {
                        grid = TileGrid::make(fb.width, fb.height, config.tileSize);
                        bins.assign(grid.count(), {});
                    }
                    clipVerts.resize(numVerts);
                    tris.resize(numTris);

                    auto t0 = Clock::now();
                    fb.clear();

                    auto t1 = Clock::now();
                    transformVertices(mesh.vertices.data(), clipVerts.data(), 0, numVerts, params.mvp);

                    auto t2 = Clock::now();
                    stats.visibleTriangles = setupTriangles(mesh.indices.data(), clipVerts.data(), 0, numTris,
                        params, fb.width, fb.height, tris.data());

                    auto t3 = Clock::now();
                    for (auto& bin : bins) bin.clear();
                    binTriangles(tris.data(), 0, numTris, grid, bins);

                    auto t4 = Clock::now();
                    for (int i = 0; i < grid.count(); ++i) {
                        rasterizeTile(tris.data(), bins[i], grid.tile(i), fb);
                    }
                    auto t5 = Clock::now();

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
                TileBins bins;
                std::vector<Vec4> clipVerts;
                std::vector<ScreenTri> tris;
        };
    }

    std::unique_ptr<Backend> makeSequentialBackend(const BackendConfig& config) {
        return std::make_unique<SequentialBackend>(config);
    }
}
