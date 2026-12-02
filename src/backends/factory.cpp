#include "my_renderer/backend.h"
#include "my_renderer/backends.h"
#include <functional>
#include <stdexcept>
#include <utility>

namespace my_renderer {
    namespace {
        using Factory = std::function<std::unique_ptr<Backend>(const BackendConfig&)>;

        const std::vector<std::pair<std::string, Factory>>& registry() {
            static const std::vector<std::pair<std::string, Factory>> backends = {
                {"seq", makeSequentialBackend},
#ifdef RENDERER_HAS_PTHREADS
                {"pthreads", makePthreadsBackend},
#endif
#ifdef RENDERER_HAS_OPENMP
                {"omp", makeOpenMPBackend},
#endif
#ifdef RENDERER_HAS_CUDA
                {"cuda", makeCudaBackend},
                {"cuda-raster", makeCudaRasterBackend},
#endif
            };
            return backends;
        }
    }

    std::unique_ptr<Backend> makeBackend(const std::string& name, const BackendConfig& config) {
        for (const auto& [key, factory] : registry()) {
            if (key == name) return factory(config);
        }
        std::string msg = "unknown backend '" + name + "' (available:";
        for (const auto& n : availableBackends()) msg += " " + n;
        throw std::invalid_argument(msg + ")");
    }

    std::vector<std::string> availableBackends() {
        std::vector<std::string> names;
        for (const auto& entry : registry()) names.push_back(entry.first);
        return names;
    }
}
