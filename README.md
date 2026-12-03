# **Parallel Renderer**
### Performance Comparison of 3D Rendering Parallelization — CSCI4060U Massively Parallel Programming

<p align="center">
  <img src="images/demo_small.gif">
</p>

This project compares parallelization strategies for a 3D software rasterizer written from scratch in C++. It builds on [Software-Rasterizer](https://github.com/Farid-Jam/Software-Rasterizer) and splits the renderer into interchangeable **backends** that run the same pipeline and differ only in how the work is distributed:

| Backend | Flag | Status |
|---|---|---|
| Sequential (baseline) | `--backend seq` | ✅ |
| OpenMP | `--backend omp` | ✅ |
| POSIX threads | `--backend pthreads` | ✅ |
| CUDA, whole pipeline | `--backend cuda` | ✅ (needs `-DENABLE_CUDA=ON`) |
| CUDA, raster only | `--backend cuda-raster` | ✅ (needs `-DENABLE_CUDA=ON`) |

All backends are measured with the same headless benchmark across resolutions, scene complexities, thread counts and tile sizes.

**Results:** see the [project report](docs/report.md) (charts in [`docs/figures/`](docs/figures), raw data in [`docs/data/`](docs/data)).

## **The Pipeline**

Every backend runs the same five stages per frame. The stage functions live in [`src/pipeline.cpp`](src/pipeline.cpp) and contain no threading code.

```mermaid
flowchart LR
    A[Clear<br/>colour + depth] --> B[Transform<br/>clip-space positions,<br/>world-space normals]
    B --> C[Setup<br/>reject · clip · divide · cull<br/>snap · light · bbox]
    C --> D[Bin<br/>screen triangles → tiles]
    D --> E[Raster<br/>fixed-point edges · depth test<br/>texture · lighting]
```

| Stage | Work | Natural parallelism |
|---|---|---|
| Clear | every pixel | over pixels / tiles |
| Transform | position → clip space, normal → world space | over vertices |
| Setup | frustum reject, near-plane + guard-band clipping, perspective divide, back-face cull, snap to fixed point, flat lighting, bbox | over chunks of triangles |
| Bin | append each screen triangle to every tile its bbox overlaps | over chunks |
| Raster | coverage (top-left fill rule), depth test, perspective-correct texture + normal interpolation, lighting | over tiles; tiles never share pixels, so no locks |

**Chunks:** input triangles are split into fixed chunks of 16,384. Setup and binning for a chunk write only to that chunk's own triangle list and bins (clipping can turn one triangle into several, so lists vary in length). Any thread can process any chunk in any order.

**Determinism:** the raster stage walks chunks in index order, and coverage uses exact integer edge functions on vertices snapped to 1/256 pixel. Images are therefore bit-identical for any thread count, scheduling or tile size, which `imgdiff` can verify.

### Rendering features
* **Clipping** against the near plane (triangles through the camera are kept, not dropped) and a guard band (keeps fixed-point maths in range).
* **Top-left fill rule**: pixels on a shared edge are drawn by exactly one triangle, with no gaps or double-drawing.
* **Lighting in world space**: one directional light, Lambert diffuse plus ambient. `flat` uses face normals, `smooth` interpolates vertex normals per pixel.
* **Perspective-correct interpolation** of normals and texture coordinates.
* **Materials and textures**: `.mtl` diffuse colour (`Kd`) and texture (`map_Kd`), emission (`Ke`, `map_Ke`) and cut-out masks (`map_d`; such materials are drawn double-sided). Paths written on Windows (backslashes, spaces, different capitalisation) are handled. Images are decoded with the vendored [stb_image](third_party/stb).
* **Mipmapping**: each texture gets a box-filtered mip chain; each pixel picks its level from the screen-space UV derivatives and blends two levels (trilinear). Removes texture shimmer and is usually faster (better cache use). `--mipmaps off` for full-resolution bilinear.
* **Anti-aliasing**: `--msaa 4` gives 4× rotated-grid MSAA. Coverage, depth and cut-out tests are per sample; colour is computed once per pixel. Samples live in a per-tile buffer (CPU) or registers (GPU) and are averaged as each tile finishes.
* **Normals**: computed from the geometry when the OBJ has none, or when the file's normals don't match the surface (as with the Erato scan).

## **Building**

Requirements: CMake 3.18+, a C++17 compiler, and SDL2 for the interactive viewer only (`brew install sdl2` / `sudo apt-get install libsdl2-dev`). The Erato statue model (~100 MB) is downloaded automatically on first configure.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Pass `-DBUILD_INTERACTIVE=OFF` to build only the headless tools (no SDL needed), for example on a GPU server.

OpenMP is off by default. Use `-DENABLE_OPENMP=ON` during configuration in a compiler that supports OpenMP. For a simple Visual Studio Code build, run the following:

```powershell
cmake -S . -B build -DBUILD_INTERACTIVE=OFF -DENABLE_OPENMP=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

### CUDA on Google Colab

The CUDA code needs an NVIDIA GPU. On [Colab](https://colab.research.google.com), choose **Runtime → Change runtime type → T4 GPU**, then run in a notebook cell:

```bash
!nvidia-smi
!git clone https://github.com/Farid-Jam/parallel-renderer.git
%cd parallel-renderer
!cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_INTERACTIVE=OFF -DENABLE_CUDA=ON -DENABLE_OPENMP=ON
!cmake --build build -j
!./build/cuda_info      # prints the GPU and checks shared host/device code (PASS / FAIL)
!./build/tests
```

`ENABLE_CUDA` is off by default, so machines without `nvcc` build as normal. `raster_core.h` holds the per-pixel code shared by the CPU and GPU (`RENDERER_HD` = `__host__ __device__` under `nvcc`).

## **Benchmarking**

`bench` renders a deterministic camera orbit around the scene and reports median per-stage timings.

```bash
cd build
./bench --backend seq --res 1920x1080 --frames 100 --csv results.csv
./bench --backend seq --sphere 1000000 --instances 4 --res 3840x2160 --csv results.csv --label 4k-sphere
```

```
backend=seq threads=1 res=1280x720 scene=erato.obj triangles=412498 vertices=1237494 tile=64 shading=smooth textures=on frames=20 (+5 warmup)
frame ms: median 28.550  mean 28.973  min 27.760  max 31.564  stddev 1.073  (35.0 fps)
stage median ms: clear 0.151  transform 5.971  setup 10.835  bin 0.772  raster 10.864
visible triangles (median): 193192 of 412498
```

| Option | Default | Meaning |
|---|---|---|
| `--backend NAME` | `seq` | backend to run |
| `--threads N` | all cores | worker threads (ignored by `seq`) |
| `--tile-size N` | 64 | tile edge in pixels |
| `--schedule MODE` | `dynamic` | `static` (one contiguous block of work items per thread) or `dynamic` (shared counter) |
| `--res WxH` | 1280x720 | resolution |
| `--model PATH` | Erato | `.obj` model |
| `--sphere N` | – | generated UV sphere with ~N triangles (tunable scene complexity) |
| `--instances N` | 1 | copies of the mesh on a grid |
| `--frames N` / `--warmup N` | 100 / 5 | measured / unmeasured frames |
| `--orbit DEG` | 360 | degrees the camera turns over the measured frames (orbit, or yaw with `--inside`) |
| `--inside` | off | walk-through camera, placed as the viewer's `--inside`; it turns in place instead of orbiting |
| `--start X,Y,Z` / `--yaw` / `--pitch` | centre / −90 / 0 | `--inside` starting camera, in the model file's units (the viewer's **P** key prints these) |
| `--shading MODE` | `smooth` | `flat` (per-triangle) or `smooth` (per-pixel) lighting |
| `--textures on\|off` | `on` | use material textures |
| `--mipmaps on\|off` | `on` | trilinear mipmapping |
| `--msaa N` | 1 | anti-aliasing samples per pixel (1 or 4) |
| `--csv FILE` | – | append a summary row (median / mean / min / max / stddev and per-stage medians, including `transfer_ms` for GPU copies). In `--benchmark` mode, overwrites the file with suite results |
| `--dump FILE.ppm` | – | write the last frame as an image in a single-run mode only |
| `--label TEXT` | – | free-form tag stored in the CSV |
| `--benchmark` | off | run the full benchmark suite across workloads and available backends; requires `--csv FILE` |
| `--quiet` | off | suppress per-trial console output |

### Benchmark sweep (for the report)

[`scripts/benchmark_sweep.py`](scripts/benchmark_sweep.py) runs every experiment across all backends in the build, with interleaved repetitions, and writes `results/sweep-<time>.csv` plus a `-system.json` (CPU, cores, GPU, commit):

| Experiment | Varies | Scene |
|---|---|---|
| `scenes` | Erato (orbit), Bistro interior, Bistro exterior | 1080p |
| `quality` | MSAA 1/4 × mipmaps on/off | Bistro interior, 1080p |
| `resolution` | 720p, 1080p, 4K | Bistro interior |
| `complexity` | sphere with 10k – 4M triangles | 1080p |
| `threads` | 1, 2, 4, all cores × static/dynamic (`omp`, `pthreads`) | Bistro interior, 1080p |
| `tile` | 16, 32, 64 (`pthreads`, `cuda`) | Bistro interior, 1080p |

The Bistro scenes are viewed from inside (front door / street level) and the camera pans 90° over the measured frames. Experiments needing the Bistro are skipped if its files aren't under `--assets` (default `assets/models`, expecting `Amazon/Interior` and `Amazon/Exterior`).

```bash
python3 scripts/benchmark_sweep.py --quick    # smoke test: 1 repetition, 3 frames (~2 min)
python3 scripts/benchmark_sweep.py            # full sweep: 3 repetitions, 20 frames
```

[`scripts/plot_results.py`](scripts/plot_results.py) draws the report's charts from a GPU-machine CSV and a CPU-machine CSV (needs matplotlib):

```bash
python3 scripts/plot_results.py --gpu docs/data/colab-t4.csv --cpu docs/data/m1-gcc.csv --out docs/figures
```

### Correctness check

```bash
./bench --backend seq --dump ref.ppm
./bench --backend omp --dump omp.ppm
./imgdiff ref.ppm omp.ppm                  # exit 0 if identical
./imgdiff ref.ppm cuda.ppm --tolerance 1 --max-pixels 100
```

### Benchmarking Suite

Use `--benchmark --csv FILE` to compare every backend in the current build.

Add `--quiet` to hide the output for each trial.

Run from the repository root after building in Release mode:

```bash
./build/bench --benchmark --csv build/benchmark-full.csv
```

The suite crosses two resolutions (`640x480` and `1280x720`) with two sphere sizes. It runs three iterations per configuration.

- `seq` runs once per workload and trial as the baseline.
- `omp` and `pthreads` run at 1, 2, 4, and 8 threads when they are available in the build.
- Unavailable backends are skipped, and a message at the beggining of benchmarking states which backends will be skipped.

### Unit tests

```bash
./tests          # or: ctest --test-dir build
```

Covers the fill rule (shared edges, watertight fans), near-plane and guard-band clipping, perspective-correct interpolation (against an exact ray–plane intersection), world-space lighting, OBJ/MTL/texture loading, texture sampling, tile-size determinism and image I/O.

## **Interactive Viewer**

```bash
./rasterizer [--backend NAME] [--threads N] [--tile-size N] [--model PATH] [--shading flat|smooth] [--textures on|off]
```

WASD to move, Space / Shift for up / down, mouse to look, `=` / `-` for speed, **M** to toggle 4× MSAA, **N** to toggle mipmaps, Esc to quit. The window title shows the backend's frame time and current settings.

`--inside` is for scenes you walk through, such as the Amazon Lumberyard Bistro: it scales the scene to a 50-unit radius and starts the camera at its centre.

```bash
# Bistro interior, starting just inside the front door looking at the bar and dining room
./rasterizer --model ../assets/models/Amazon/Interior/interior.obj --inside --backend pthreads --msaa 4 \
    --start -30,225,-70 --yaw -22 --pitch -12
```

`--start X,Y,Z` (in the model file's own units), `--yaw` and `--pitch` set the starting camera. Press **P** in the viewer to print the current camera as these flags.

## **Project Layout**

```
include/my_renderer/
  pipeline.h      shared stage functions (transform, setup, bin, raster), FrameParams
  backend.h       Backend interface, FrameStats, makeBackend()
  backends.h      factory declarations for each backend
  framebuffer.h   colour + depth buffers, Tile
  scene.h         OBJ / generated sphere scenes, instancing
  mesh.h          MeshData, materials, textures, OBJ loading
src/
  pipeline.cpp
  mesh.cpp, texture.cpp   OBJ + MTL loading, texture decoding
  backends/       sequential.cpp, factory.cpp  (omp / pthreads / cuda go here)
  bench_main.cpp  headless benchmark
  main.cpp, renderer.cpp   SDL viewer
tools/imgdiff.cpp image comparison
tests/            unit tests
third_party/stb/  stb_image (vendored)
```

### Pthreads backend

[`src/backends/pthreads.cpp`](src/backends/pthreads.cpp) uses the raw POSIX API (`pthread_create`, `pthread_mutex_t`, `pthread_cond_t`):

* **Persistent pool**: `threads − 1` workers are created once and reused every frame; the calling thread works as thread 0.
* **Barriers** separate the five stages. They're built from a mutex and condition variable, since macOS has no `pthread_barrier_t`.
* **Work items** per stage: tiles (clear, raster), blocks of 4,096 vertices (transform) and triangle chunks (setup, bin). Each item writes only its own output, so stages need no locks.
* **`--schedule static`** gives each thread one contiguous block of items. **`--schedule dynamic`** has threads take the next item from an atomic counter, which balances uneven tiles.
* Output is bit-identical to `seq` (unit-tested for 1, 3 and 8 threads with both schedules). The tests also run clean under ThreadSanitizer.

### OpenMP Backend

[`src/backends/openmp.cpp`](src/backends/openmp.cpp) uses the OpenMP API:

* **Work items:** tiles for clearing and rasterization, blocks of up to 4096 vertices, and triangle chunks for setup and binning.
* **Synchronization:** each stage uses an OpenMP `parallel for` to distribute work. All iterations finish before the next stage begins.
* **Scheduling:** **`--schedule static`** assigns work at the start, **`--schedule dynamic`** assigns work one item at a time as threads finish.
* When OpenMP is enabled, the unit tests compare its colour and depth buffers against `seq` with 1, 3, and 8 threads for both schedules.

### CUDA backends

[`src/backends/cuda.cu`](src/backends/cuda.cu) has two backends, so the report can compare offloading one stage with offloading everything:

* **`cuda-raster`**: the CPU runs transform, setup and binning as `seq` does; the screen triangles and per-tile lists are uploaded every frame and only rasterization runs on the GPU.
* **`cuda`**: the whole pipeline runs on the GPU. The mesh, materials and textures are uploaded once, and only the finished image is copied back each frame.
  * **transform**: 1 thread per vertex.
  * **setup**: 1 thread per triangle. Clipping makes the output size vary, so a count pass, a prefix sum (CUB) and a write pass keep screen triangles in input order.
  * **bin**: each screen triangle writes a (tile, triangle) pair per tile it touches; a stable radix sort by tile (CUB) groups them while keeping triangle order.
  * **raster**: one 16×16 thread block per tile, triangles staged in shared memory, depth and colour in registers (no atomics).
* All per-vertex, per-triangle and per-pixel maths is shared with the CPU through [`raster_core.h`](include/my_renderer/raster_core.h). With `--fmad=false` on the GPU and `-ffp-contract=off` on the CPU, both backends' images are bit-identical to `seq` (unit-tested, including clipping).
* `transfer_ms` is host↔device copying: the triangle upload and image download for `cuda-raster`, the image download only for `cuda`. GPU stage times come from CUDA events.

### Adding a backend

1. Create `src/backends/<name>.cpp` implementing `Backend` (see `sequential.cpp`) and a `make<Name>Backend()` factory.
2. Declare the factory in `include/my_renderer/backends.h`.
3. Register it in `src/backends/factory.cpp` and add the source to `renderer_core` in `CMakeLists.txt`, behind a CMake option if it needs OpenMP or CUDA.
