# **Parallel Renderer**
### Performance Comparison of 3D Rendering Parallelization — CSCI4060U Massively Parallel Programming

<p align="center">
  <img src="images/demo_small.gif">
</p>

This project compares parallelization strategies for a 3D software rasterizer written from scratch in C++. It builds on [Software-Rasterizer](https://github.com/Farid-Jam/Software-Rasterizer) and splits the renderer into interchangeable **backends** that run the same pipeline and differ only in how the work is distributed:

| Backend | Flag | Status |
|---|---|---|
| Sequential (baseline) | `--backend seq` | ✅ |
| OpenMP | `--backend omp` | planned |
| POSIX threads | `--backend pthreads` | planned |
| CUDA | `--backend cuda` | planned |

All backends are measured with the same headless benchmark across resolutions, scene complexities, thread counts and tile sizes.

## **The Pipeline**

Every backend runs the same five stages per frame. The stage functions live in [`src/pipeline.cpp`](src/pipeline.cpp) and contain no threading code.

```mermaid
flowchart LR
    A[Clear<br/>colour + depth] --> B[Transform<br/>vertices → clip space]
    B --> C[Setup<br/>clip · divide · cull · light · bbox]
    C --> D[Bin<br/>triangles → screen tiles]
    D --> E[Raster<br/>edge functions + depth test per tile]
```

| Stage | Work | Natural parallelism |
|---|---|---|
| Clear | every pixel | over pixels / tiles |
| Transform | `MVP × position` for every vertex | over vertices |
| Setup | frustum reject, perspective divide, back-face cull, flat lighting, screen bbox | over triangles |
| Bin | append each visible triangle to every tile its bbox overlaps | over triangles (per-thread bins) |
| Raster | barycentric coverage + depth test, clipped to the tile | over tiles; tiles never share pixels, so no locks |

**Determinism:** a tile's bin must list triangles in increasing index order. If threads bin contiguous triangle ranges and concatenate their bins in range order, every CPU backend produces a bit-identical image for the same tile size, which `imgdiff` can verify.

## **Building**

Requirements: CMake 3.18+, a C++17 compiler, and SDL2 for the interactive viewer only (`brew install sdl2` / `sudo apt-get install libsdl2-dev`). The Erato statue model (~100 MB) is downloaded automatically on first configure.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Pass `-DBUILD_INTERACTIVE=OFF` to build only the headless tools (no SDL needed), for example on a GPU server.

## **Benchmarking**

`bench` renders a deterministic camera orbit around the scene and reports median per-stage timings.

```bash
cd build
./bench --backend seq --res 1920x1080 --frames 100 --csv results.csv
./bench --backend seq --sphere 1000000 --instances 4 --res 3840x2160 --csv results.csv --label 4k-sphere
```

```
backend=seq threads=1 res=1280x720 scene=erato.obj triangles=412498 vertices=1237494 tile=64 frames=20 (+5 warmup)
frame ms: median 18.685  mean 19.081  min 17.857  max 20.826  stddev 0.958  (53.5 fps)
stage median ms: clear 0.147  transform 1.218  setup 6.648  bin 1.423  raster 9.151
visible triangles (median): 193188 of 412498
```

| Option | Default | Meaning |
|---|---|---|
| `--backend NAME` | `seq` | backend to run |
| `--threads N` | all cores | worker threads (ignored by `seq`) |
| `--tile-size N` | 64 | tile edge in pixels |
| `--res WxH` | 1280x720 | resolution |
| `--model PATH` | Erato | `.obj` model |
| `--sphere N` | – | generated UV sphere with ~N triangles (tunable scene complexity) |
| `--instances N` | 1 | copies of the mesh on a grid |
| `--frames N` / `--warmup N` | 100 / 5 | measured / unmeasured frames |
| `--orbit DEG` | 360 | camera orbit covered by the measured frames |
| `--csv FILE` | – | append a summary row (median / mean / min / max / stddev and per-stage medians) |
| `--dump FILE.ppm` | – | write the last frame as an image |
| `--label TEXT` | – | free-form tag stored in the CSV |

### Correctness check

```bash
./bench --backend seq --dump ref.ppm
./bench --backend omp --dump omp.ppm
./imgdiff ref.ppm omp.ppm                  # exit 0 if identical
./imgdiff ref.ppm cuda.ppm --tolerance 1 --max-pixels 100
```

## **Interactive Viewer**

```bash
./rasterizer [--backend NAME] [--threads N] [--tile-size N] [--model PATH]
```

WASD to move, Space / Shift for up / down, mouse to look, Esc to quit. The window title shows the backend's frame time.

## **Project Layout**

```
include/my_renderer/
  pipeline.h      shared stage functions (transform, setup, bin, raster)
  backend.h       Backend interface, FrameStats, makeBackend()
  backends.h      factory declarations for each backend
  framebuffer.h   colour + depth buffers, Tile
  scene.h         OBJ / generated sphere scenes, instancing
src/
  pipeline.cpp
  backends/       sequential.cpp, factory.cpp  (omp / pthreads / cuda go here)
  bench_main.cpp  headless benchmark
  main.cpp, renderer.cpp   SDL viewer
tools/imgdiff.cpp image comparison
```

### Adding a backend

1. Create `src/backends/<name>.cpp` implementing `Backend` (see `sequential.cpp`) and a `make<Name>Backend()` factory.
2. Declare the factory in `include/my_renderer/backends.h`.
3. Register it in `src/backends/factory.cpp` and add the source to `renderer_core` in `CMakeLists.txt`, behind a CMake option if it needs OpenMP or CUDA.
