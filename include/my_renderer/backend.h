#pragma once

#include "my_renderer/framebuffer.h"
#include "my_renderer/mesh.h"
#include "my_renderer/pipeline.h"
#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace my_renderer {
    // Wall-clock time of each pipeline stage for one frame, in milliseconds.
    // transferMs is host<->device copying (GPU backends only; 0 on the CPU) and is
    // included in totalMs.
    struct FrameStats {
        double clearMs = 0, transformMs = 0, setupMs = 0, binMs = 0, rasterMs = 0;
        double transferMs = 0;
        double totalMs = 0;
        size_t visibleTriangles = 0;
    };

    // How a parallel backend hands work items (tiles, vertex blocks, chunks) to threads.
    enum class Schedule {
        Static,     // each thread gets one contiguous block of items (like OpenMP schedule(static))
        Dynamic     // threads take the next item from a shared counter (like OpenMP schedule(dynamic, 1))
    };

    inline const char* scheduleName(Schedule s) { return s == Schedule::Static ? "static" : "dynamic"; }

    struct BackendConfig {
        int threads = 1;                        // threads (ignored by the sequential backend)
        int tileSize = 64;                      // square tile edge in pixels
        Schedule schedule = Schedule::Dynamic;  // ignored by the sequential backend
    };

    // A complete renderer implementation. Backends differ only in how they
    // distribute the stages in pipeline.h across threads / devices.
    class Backend {
        public:
            virtual ~Backend() = default;
            virtual std::string name() const = 0;
            virtual int threads() const = 0;

            // Renders `mesh` into `fb` (resized by the caller) and fills `stats`.
            virtual void render(const MeshData& mesh, const FrameParams& params,
                Framebuffer& fb, FrameStats& stats) = 0;
    };

    // Creates a backend by name ("seq", ...). Throws std::invalid_argument for unknown names.
    std::unique_ptr<Backend> makeBackend(const std::string& name, const BackendConfig& config);
    std::vector<std::string> availableBackends();

    using Clock = std::chrono::steady_clock;
    inline double elapsedMs(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
}
