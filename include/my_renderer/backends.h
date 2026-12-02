#pragma once

// Factory functions for each backend implementation. To add a backend:
//   1. implement it in src/backends/<name>.cpp with a make<Name>Backend function,
//   2. declare that function here,
//   3. register it in src/backends/factory.cpp (guarded by its CMake option if it
//      needs an optional dependency such as OpenMP or CUDA).

#include "my_renderer/backend.h"
#include <memory>

namespace my_renderer {
    std::unique_ptr<Backend> makeSequentialBackend(const BackendConfig& config);
    
#ifdef RENDERER_HAS_PTHREADS
    std::unique_ptr<Backend> makePthreadsBackend(const BackendConfig& config);
#endif

#ifdef RENDERER_HAS_OPENMP
    std::unique_ptr<Backend> makeOpenMPBackend(const BackendConfig& config);
#endif

#ifdef RENDERER_HAS_CUDA
    std::unique_ptr<Backend> makeCudaBackend(const BackendConfig& config);          // whole pipeline on the GPU
    std::unique_ptr<Backend> makeCudaRasterBackend(const BackendConfig& config);    // only rasterization on the GPU
#endif
}
