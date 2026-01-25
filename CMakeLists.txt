cmake_minimum_required(VERSION 3.14)
project(RasterizerProject VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT MSVC)
    add_compile_options(-O3 -ffast-math -march=native -flto)
    add_link_options(-flto)
endif()

include(FetchContent)

FetchContent_Declare(
  erato_model
  URL      https://casual-effects.com/g3d/data10/research/model/erato/erato.zip
  SOURCE_DIR "${CMAKE_SOURCE_DIR}/assets/models/erato"
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

FetchContent_Declare(
  SDL2
  GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
  GIT_TAG        release-2.28.5 
  FIND_PACKAGE_ARGS 
)

FetchContent_MakeAvailable(erato_model SDL2)

if(NOT EXISTS "${CMAKE_BINARY_DIR}/assets")
    file(CREATE_LINK 
        "${CMAKE_SOURCE_DIR}/assets" 
        "${CMAKE_BINARY_DIR}/assets" 
        SYMBOLIC
    )
endif()

add_executable(rasterizer 
    src/main.cpp 
    src/renderer.cpp 
    src/rasterizer.cpp 
    src/mesh.cpp 
    src/camera.cpp
)

target_include_directories(rasterizer PRIVATE include)
target_link_libraries(rasterizer PRIVATE SDL2::SDL2)
target_compile_definitions(rasterizer PRIVATE NDEBUG)