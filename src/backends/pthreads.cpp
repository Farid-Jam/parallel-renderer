// POSIX threads backend.
//
// A persistent pool: threads are created once in the constructor and reused
// every frame. The calling thread takes part as thread 0, so `threads` is the
// total number of threads doing work.
//
// Each frame runs the five pipeline stages with a barrier between them:
//
//   clear (tiles) | transform (vertex blocks) | setup (chunks) | bin (chunks) | raster (tiles)
//
// Within a stage, work items are handed out either statically (one contiguous
// block per thread) or dynamically (a shared atomic counter). Every item writes
// only to its own output (a tile's pixels, a vertex block, a chunk's triangle
// list and bins), so no locks are needed inside a stage.

#include "my_renderer/backend.h"
#include "my_renderer/backends.h"
#include <pthread.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace my_renderer {
    namespace {
        // Reusable barrier from a mutex and condition variable (macOS has no pthread_barrier_t).
        // A generation counter makes it safe to reuse immediately and guards against spurious wake-ups.
        class Barrier {
            public:
                explicit Barrier(int count) : count(count) {
                    check(pthread_mutex_init(&mutex, nullptr), "pthread_mutex_init");
                    check(pthread_cond_init(&cond, nullptr), "pthread_cond_init");
                }
                ~Barrier() {
                    pthread_cond_destroy(&cond);
                    pthread_mutex_destroy(&mutex);
                }
                Barrier(const Barrier&) = delete;
                Barrier& operator=(const Barrier&) = delete;

                void wait() {
                    pthread_mutex_lock(&mutex);
                    unsigned long gen = generation;
                    if (++waiting == count) {
                        waiting = 0;
                        ++generation;
                        pthread_cond_broadcast(&cond);
                    } else {
                        while (gen == generation) pthread_cond_wait(&cond, &mutex);
                    }
                    pthread_mutex_unlock(&mutex);
                }

                // Changes the number of parties. Only call while no other thread is releasing
                // the barrier (used to shut down a partially started pool).
                void setCount(int n) {
                    pthread_mutex_lock(&mutex);
                    count = n;
                    pthread_mutex_unlock(&mutex);
                }

                static void check(int rc, const char* what) {
                    if (rc != 0) throw std::runtime_error(std::string(what) + " failed: " + std::strerror(rc));
                }

            private:
                pthread_mutex_t mutex;
                pthread_cond_t cond;
                int count;
                int waiting = 0;
                unsigned long generation = 0;
        };

        // Per-thread counters padded to separate cache lines (avoids false sharing).
        struct alignas(128) PerThread {
            size_t visible = 0;
        };

        constexpr size_t kVertexBlock = 4096;   // vertices per transform work item

        class PthreadsBackend : public Backend {
            public:
                explicit PthreadsBackend(const BackendConfig& cfg)
                    : config(cfg), numThreads(std::max(1, cfg.threads)), barrier(numThreads), perThread(numThreads) {
                    workers.resize(numThreads - 1);
                    args.resize(numThreads - 1);
                    for (int i = 1; i < numThreads; ++i) {
                        args[i - 1] = {this, i};
                        int rc = pthread_create(&workers[i - 1], nullptr, &PthreadsBackend::threadMain, &args[i - 1]);
                        if (rc != 0) {
                            // Stop the threads already started before reporting the error.
                            numStarted = i - 1;
                            shutdown();
                            Barrier::check(rc, "pthread_create");
                        }
                    }
                    numStarted = numThreads - 1;
                }

                ~PthreadsBackend() override { shutdown(); }

                std::string name() const override { return "pthreads"; }
                int threads() const override { return numThreads; }

                void render(const MeshData& mesh, const FrameParams& params,
                    Framebuffer& fb, FrameStats& stats) override {
                    // Single-threaded preparation: sizes buffers, no per-item work.
                    if (grid.width != fb.width || grid.height != fb.height)
                        grid = TileGrid::make(fb.width, fb.height, config.tileSize);
                    prepareChunks(mesh.indices.size() / 3, grid, chunks);
                    clipVerts.resize(mesh.vertices.size());
                    ctx = makeShadingContext(mesh, params);

                    frame.mesh = &mesh;
                    frame.params = &params;
                    frame.fb = &fb;
                    for (auto& c : counters) c.store(0, std::memory_order_relaxed);
                    for (auto& p : perThread) p.visible = 0;

                    barrier.wait();         // release the workers into this frame
                    runFrame(0);            // the calling thread works as thread 0

                    size_t visible = 0;
                    for (const auto& p : perThread) visible += p.visible;
                    stats.visibleTriangles = visible;
                    stats.clearMs = elapsedMs(times[0], times[1]);
                    stats.transformMs = elapsedMs(times[1], times[2]);
                    stats.setupMs = elapsedMs(times[2], times[3]);
                    stats.binMs = elapsedMs(times[3], times[4]);
                    stats.rasterMs = elapsedMs(times[4], times[5]);
                    stats.totalMs = elapsedMs(times[0], times[5]);
                }

            private:
                struct ThreadArg {
                    PthreadsBackend* self;
                    int id;
                };

                struct FrameData {
                    const MeshData* mesh = nullptr;
                    const FrameParams* params = nullptr;
                    Framebuffer* fb = nullptr;
                };

                enum Stage { Clear, Transform, Setup, Bin, Raster, NumStages };

                BackendConfig config;
                int numThreads;
                int numStarted = 0;
                Barrier barrier;
                std::vector<pthread_t> workers;
                std::vector<ThreadArg> args;
                std::vector<PerThread> perThread;
                bool quit = false;      // written before a barrier, read after it

                // Frame state, written by thread 0 before the start barrier.
                FrameData frame;
                TileGrid grid;
                std::vector<TriangleChunk> chunks;
                std::vector<ClipVertex> clipVerts;
                ShadingContext ctx;
                alignas(128) std::atomic<size_t> counters[NumStages];
                Clock::time_point times[NumStages + 1];

                static void* threadMain(void* arg) {
                    auto* a = static_cast<ThreadArg*>(arg);
                    PthreadsBackend* self = a->self;
                    for (;;) {
                        self->barrier.wait();   // wait for a frame (or shutdown)
                        if (self->quit) break;
                        self->runFrame(a->id);
                    }
                    return nullptr;
                }

                // Wakes the started workers with `quit` set and joins them.
                void shutdown() {
                    if (numStarted == 0) return;
                    quit = true;
                    // If construction failed part-way, only numStarted workers will arrive.
                    barrier.setCount(numStarted + 1);
                    barrier.wait();
                    for (int i = 0; i < numStarted; ++i) pthread_join(workers[i], nullptr);
                    numStarted = 0;
                }

                // Runs f(item) for items [0, count) of `stage`, according to the schedule.
                template <typename F>
                void forEachItem(Stage stage, size_t count, int id, F&& f) {
                    if (config.schedule == Schedule::Static) {
                        size_t begin = count * id / numThreads;
                        size_t end = count * (id + 1) / numThreads;
                        for (size_t i = begin; i < end; ++i) f(i);
                    } else {
                        for (;;) {
                            size_t i = counters[stage].fetch_add(1, std::memory_order_relaxed);
                            if (i >= count) break;
                            f(i);
                        }
                    }
                }

                void runFrame(int id) {
                    const MeshData& mesh = *frame.mesh;
                    const FrameParams& params = *frame.params;
                    Framebuffer& fb = *frame.fb;
                    const size_t numTiles = static_cast<size_t>(grid.count());
                    const size_t numVerts = mesh.vertices.size();
                    const size_t numBlocks = (numVerts + kVertexBlock - 1) / kVertexBlock;

                    if (id == 0) times[0] = Clock::now();

                    forEachItem(Clear, numTiles, id, [&](size_t t) {
                        fb.clearRect(grid.tile(static_cast<int>(t)), params.background);
                    });
                    barrier.wait();
                    if (id == 0) times[1] = Clock::now();

                    forEachItem(Transform, numBlocks, id, [&](size_t b) {
                        size_t begin = b * kVertexBlock;
                        size_t end = std::min(numVerts, begin + kVertexBlock);
                        transformVertices(mesh.vertices.data(), clipVerts.data(), begin, end, params);
                    });
                    barrier.wait();
                    if (id == 0) times[2] = Clock::now();

                    size_t visible = 0;
                    forEachItem(Setup, chunks.size(), id, [&](size_t c) {
                        visible += setupChunk(mesh, clipVerts.data(), params, fb.width, fb.height, chunks[c]);
                    });
                    perThread[id].visible = visible;
                    barrier.wait();
                    if (id == 0) times[3] = Clock::now();

                    forEachItem(Bin, chunks.size(), id, [&](size_t c) {
                        binChunk(grid, chunks[c]);
                    });
                    barrier.wait();
                    if (id == 0) times[4] = Clock::now();

                    forEachItem(Raster, numTiles, id, [&](size_t t) {
                        rasterizeTile(chunks, static_cast<int>(t), grid.tile(static_cast<int>(t)), ctx, fb);
                    });
                    barrier.wait();         // frame complete: thread 0 may return
                    if (id == 0) times[5] = Clock::now();
                }
        };
    }

    std::unique_ptr<Backend> makePthreadsBackend(const BackendConfig& config) {
        return std::make_unique<PthreadsBackend>(config);
    }
}
