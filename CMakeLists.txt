cmake_minimum_required(VERSION 3.18)
project(ParallelRenderer VERSION 2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BUILD_INTERACTIVE "Build the SDL2 interactive viewer (rasterizer)" ON)

# -ffast-math and LTO are intentionally not used: they let the compiler reorder
# floating-point math differently per call site, which would break bit-exact
# image comparisons between backends. -ffp-contract=off stops the compiler fusing
# a*b+c into one FMA instruction (GCC and Clang do so by default on x86 and ARM);
# together with nvcc's --fmad=false this makes CPU and GPU results identical.
if(NOT MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native> $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()

include(FetchContent)

FetchContent_Declare(
  erato_model
  URL      https://casual-effects.com/g3d/data10/research/model/erato/erato.zip
  SOURCE_DIR "${CMAKE_SOURCE_DIR}/assets/models/erato"
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(erato_model)

# ---- Core library: pipeline, scenes, backends (no SDL) ----
add_library(renderer_core STATIC
    src/pipeline.cpp
    src/scene.cpp
    src/image.cpp
    src/mesh.cpp
    src/camera.cpp
    src/texture.cpp
    src/backends/factory.cpp
    src/backends/sequential.cpp
)
target_include_directories(renderer_core PUBLIC include)
if(MSVC)
    target_compile_definitions(renderer_core PUBLIC _USE_MATH_DEFINES)
endif()

# POSIX threads backend
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
if(CMAKE_USE_PTHREADS_INIT)
    target_sources(renderer_core PRIVATE src/backends/pthreads.cpp)
    target_compile_definitions(renderer_core PUBLIC RENDERER_HAS_PTHREADS)
    target_link_libraries(renderer_core PUBLIC Threads::Threads)
endif()
target_include_directories(renderer_core SYSTEM PRIVATE third_party/stb)
target_compile_definitions(renderer_core PUBLIC RENDERER_ASSETS_DIR="${CMAKE_SOURCE_DIR}/assets")
# OpenMP backend
option(ENABLE_OPENMP "Build the OpenMP backend" OFF)
if(ENABLE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_sources(renderer_core PRIVATE src/backends/openmp.cpp)
    target_compile_definitions(renderer_core PRIVATE RENDERER_HAS_OPENMP)
    target_link_libraries(renderer_core PRIVATE OpenMP::OpenMP_CXX)
endif()

# ---- CUDA (optional; needs nvcc, e.g. on Google Colab) ----
option(ENABLE_CUDA "Build the CUDA backend and tools" OFF)
if(ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
            set(CMAKE_CUDA_ARCHITECTURES native)   # the GPU in this machine
        else()
            set(CMAKE_CUDA_ARCHITECTURES 75)       # Tesla T4 (Colab)
        endif()
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    # CUDA backend (step 1: rasterization on the GPU)
    find_package(CUDAToolkit REQUIRED)
    target_sources(renderer_core PRIVATE src/backends/cuda.cu)
    # renderer_core was created before CMAKE_CUDA_ARCHITECTURES was set above, so it
    # didn't inherit the value; set it explicitly.
    set_target_properties(renderer_core PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    target_compile_definitions(renderer_core PRIVATE RENDERER_HAS_CUDA)
    target_compile_options(renderer_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    target_link_libraries(renderer_core PUBLIC CUDA::cudart)

    # Toolchain check: prints the GPU and compares shared host/device code.
    # --fmad=false stops nvcc fusing multiply-adds, so device floating point matches the host.
    add_executable(cuda_info tools/cuda_info.cu)
    target_include_directories(cuda_info PRIVATE include)
    target_compile_options(cuda_info PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
endif()

# ---- Headless benchmark ----
add_executable(bench src/bench_main.cpp)
target_link_libraries(bench PRIVATE renderer_core)

# ---- Image comparison tool ----
add_executable(imgdiff tools/imgdiff.cpp)
target_link_libraries(imgdiff PRIVATE renderer_core)

# ---- Unit tests ----
enable_testing()
add_executable(tests tests/test_main.cpp)
target_link_libraries(tests PRIVATE renderer_core)
add_test(NAME unit_tests COMMAND tests)

# ---- Interactive viewer ----
if(BUILD_INTERACTIVE)
    FetchContent_Declare(
      SDL2
      GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
      GIT_TAG        release-2.28.5
      FIND_PACKAGE_ARGS
    )
    FetchContent_MakeAvailable(SDL2)

    add_executable(rasterizer src/main.cpp src/renderer.cpp)
    target_link_libraries(rasterizer PRIVATE renderer_core SDL2::SDL2)
endif()
