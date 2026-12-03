# Parallel Renderer

**Parallelizing a 3D software rasterizer with Pthreads, OpenMP and CUDA**
CSCI4060U Massively Parallel Programming, course project · Farid Jamshid and Nathan Tandory

![The Amazon Lumberyard Bistro rendered by our rasterizer](images/bistro-interior.jpg)

We wrote a 3D rasterizer from scratch in C++, with no graphics API: every vertex, triangle and pixel is computed by our own code. We then parallelized it in four ways and compared them on the same scenes:

| Backend | Flag | Approach |
|---|---|---|
| Sequential | `--backend seq` | single-threaded baseline |
| POSIX threads | `--backend pthreads` | persistent thread pool, hand-built barriers, static or dynamic work queue |
| OpenMP | `--backend omp` | one `#pragma omp parallel for` per pipeline stage |
| CUDA, raster only | `--backend cuda-raster` | CPU runs the first stages, only rasterization runs on the GPU |
| CUDA, whole pipeline | `--backend cuda` | every stage runs on the GPU; only the finished image comes back |

All backends share the same pipeline code and produce **bit-identical images**, so performance differences come from parallelization alone.

📄 **[Read the full report](docs/report.md)** · charts in [`docs/figures/`](docs/figures) · raw data in [`docs/data/`](docs/data)

---

## Results at a glance

Bistro interior (1.02 M triangles), 1920×1080, speedup over the sequential version on the same machine:

| Backend | Apple M1 (8 cores) | Colab (2 vCPUs + Tesla T4) |
|---|---|---|
| `seq` | 268 ms (1.0×) | 668 ms (1.0×) |
| `pthreads` | 64 ms (**4.2×**) | 539 ms (1.2×) |
| `omp` | 63 ms (**4.3×**) | 533 ms (1.3×) |
| `cuda-raster` | – | 195 ms (3.4×) |
| `cuda` | – | **33 ms (20×)**, 66× at 4K |

![Speedup by backend and scene](docs/figures/1_scenes_speedup.png)

- **CPU:** Pthreads and OpenMP scale almost linearly up to the M1's 4 performance cores, and reach about 4.2× on all 8. **Dynamic scheduling beats static by 14–20%**, because some parts of the image cost far more to draw than others.
- **OpenMP matches Pthreads** with about half the code.
- **GPU:** moving only rasterization to the GPU gives 3.4×, because the CPU stages and data transfers that remain become the bottleneck. Moving **the whole pipeline** gives 20× at 1080p and 66× at 4K.

## Team

| | Responsible for |
|---|---|
| **Farid Jamshid** | renderer and pipeline design, sequential, Pthreads and CUDA backends, benchmarking, report |
| **Nathan Tandory** | OpenMP backend, benchmark suite mode (`bench --benchmark`) |

---

## How it works

Every frame runs five stages. The stage functions live in [`src/pipeline.cpp`](src/pipeline.cpp) and [`include/my_renderer/raster_core.h`](include/my_renderer/raster_core.h) and contain no threading code. Each backend only decides how to distribute the work.

```mermaid
flowchart LR
    A[Clear<br/>colour + depth] --> B[Transform<br/>vertices to screen]
    B --> C[Setup<br/>clip · cull · prepare]
    C --> D[Bin<br/>triangles → tiles]
    D --> E[Raster<br/>depth · texture · light]
```

| Stage | Work | Unit of parallel work |
|---|---|---|
| Clear | reset colour and depth buffers | screen tiles |
| Transform | vertex positions to clip space, normals to world space | blocks of 4,096 vertices |
| Setup | frustum reject, clipping, perspective divide, back-face cull, snap to fixed point | chunks of 16,384 triangles |
| Bin | add each triangle to the tiles its bounding box overlaps | chunks |
| Raster | per-pixel coverage, depth test, textures, lighting, anti-aliasing | screen tiles (64×64 pixels by default) |

**Why it parallelizes cleanly:**
- **Tiles never share pixels,** so threads rasterize different tiles with no locks or atomics.
- **Chunks write only their own output,** so setup and binning need no synchronization either.
- **Stages are separated by barriers.**
- **Results are deterministic:** each tile draws its triangles in input order, using exact integer edge functions. The output is identical for any thread count, schedule, tile size or backend, and the unit tests check this.

### The backends

**Pthreads** ([`src/backends/pthreads.cpp`](src/backends/pthreads.cpp))
- `threads − 1` workers are created once and reused every frame; the calling thread works as thread 0.
- A reusable barrier built from a mutex and condition variable separates the stages (macOS has no `pthread_barrier_t`).
- `--schedule static` gives each thread one contiguous block of work items. `--schedule dynamic` hands out the next item from an atomic counter.

**OpenMP** ([`src/backends/openmp.cpp`](src/backends/openmp.cpp))
- The same work items, each stage a single `#pragma omp parallel for`.
- The implicit barrier at the end of each loop separates the stages.
- `schedule(static)` and `schedule(dynamic, 1)` give the same two policies as Pthreads.

**CUDA** ([`src/backends/cuda.cu`](src/backends/cuda.cu))
- **`cuda-raster`** runs transform, setup and binning on the CPU, uploads the triangles each frame, and rasterizes on the GPU.
- **`cuda`** keeps the mesh and textures on the GPU and runs every stage there:
  - one thread per vertex;
  - one thread per triangle, with a CUB prefix sum to compact the clipped output;
  - binning with a CUB stable radix sort;
  - one 16×16 thread block per tile for rasterization.
- The per-pixel code is shared with the CPU (`RENDERER_HD` = `__host__ __device__`). Building with `--fmad=false` on the GPU and `-ffp-contract=off` on the CPU makes GPU images bit-identical to the CPU's.

<details>
<summary><b>Rendering features</b></summary>

- **Clipping** against the near plane and a guard band; **top-left fill rule** with fixed-point (1/256-pixel) coordinates, so there are no gaps or double-drawn pixels.
- **Lighting:** a directional sun plus hemisphere ambient light. `--shading flat` uses face normals; `smooth` (default) interpolates vertex normals per pixel.
- **Perspective-correct** interpolation of normals and texture coordinates.
- **Materials:** `.mtl` diffuse colour and texture, emission, and alpha cut-outs (drawn double-sided). Windows-style texture paths are handled. Images are decoded with the vendored [stb_image](third_party/stb).
- **Mipmapping** (`--mipmaps on|off`): trilinear filtering with the level of detail computed per pixel. It removes texture shimmer, at a cost of about 20% of CPU frame time on the Bistro.
- **Anti-aliasing** (`--msaa 4`): 4× rotated-grid MSAA. Coverage and depth are tested per sample; shading runs once per pixel.
- **Normals** are recomputed when an OBJ has none or its normals don't match the surface.

</details>

---

## Getting started

### Requirements
- CMake 3.18+ and a C++17 compiler.
- SDL2, only for the interactive viewer (`brew install sdl2` or `sudo apt-get install libsdl2-dev`).
- **For OpenMP:** a compiler with OpenMP support. Apple Clang has none, so on macOS use Homebrew GCC (`brew install gcc`).
- **For CUDA:** an NVIDIA GPU and the CUDA toolkit (Google Colab works, see below).

### Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build          # 29 unit tests
```

| CMake option | Default | |
|---|---|---|
| `-DENABLE_OPENMP=ON` | off | build the `omp` backend |
| `-DENABLE_CUDA=ON` | off | build the `cuda` and `cuda-raster` backends and `cuda_info` |
| `-DBUILD_INTERACTIVE=OFF` | on | skip the SDL viewer (for headless machines) |

**OpenMP on macOS** (separate build folder with GCC):

```bash
cmake -S . -B build-gcc -DCMAKE_BUILD_TYPE=Release -DENABLE_OPENMP=ON \
    -DCMAKE_CXX_COMPILER=g++-16 -DCMAKE_OSX_SYSROOT=$(xcrun --show-sdk-path)
cmake --build build-gcc -j
```

**Windows (Visual Studio):**

```powershell
cmake -S . -B build -DBUILD_INTERACTIVE=OFF -DENABLE_OPENMP=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

**CUDA on Google Colab:** choose **Runtime → Change runtime type → T4 GPU**, then in a notebook cell:

```bash
!git clone https://github.com/Farid-Jam/parallel-renderer.git
%cd parallel-renderer
!cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_INTERACTIVE=OFF -DENABLE_CUDA=ON -DENABLE_OPENMP=ON
!cmake --build build -j
!./build/cuda_info      # prints the GPU and checks the shared host/device code
!./build/tests
```

### Scenes
- **Erato statue** (412k triangles): downloaded automatically by CMake into `assets/models/erato`.
- **Amazon Lumberyard Bistro** (1.0 M interior, 2.8 M exterior): download it from the [Computer Graphics Archive](https://casual-effects.com/data/) and extract it so that `assets/models/Amazon/Interior/interior.obj` and `assets/models/Amazon/Exterior/exterior.obj` exist. `assets/` is ignored by git.
- **Generated sphere:** `--sphere N` builds a sphere with about N triangles, to control scene complexity.

---

## Usage

All commands below run from the `build` folder.

### Interactive viewer

```bash
./rasterizer --backend pthreads                       # Erato statue
./rasterizer --model ../assets/models/Amazon/Interior/interior.obj --inside --backend pthreads --msaa 4 \
    --start -30,225,-70 --yaw -22 --pitch -12         # inside the Bistro, by the front door
```

| Key | Action |
|---|---|
| W A S D, Space / Shift | move, up / down |
| Mouse | look around |
| `=` / `-` | faster / slower |
| M | toggle 4× MSAA |
| N | toggle mipmaps |
| P | print the current camera as `--start/--yaw/--pitch` flags |
| Esc | quit |

The window title shows the backend, thread count and frame time. Other options: `--threads N`, `--tile-size N`, `--schedule static|dynamic`, `--shading flat|smooth`, `--textures on|off`. `--inside` scales the scene for walking through it and starts the camera inside.

### Benchmark

`bench` renders headless while the camera moves (an orbit, or turning in place with `--inside`) and reports median frame and per-stage times:

```bash
./bench --backend omp --threads 8 --res 1920x1080 --csv results.csv
./bench --backend cuda --sphere 1000000 --res 3840x2160
```

```
backend=seq threads=1 res=1280x720 scene=erato.obj triangles=412498 ...
frame ms: median 28.550  mean 28.973  min 27.760  max 31.564  stddev 1.073  (35.0 fps)
stage median ms: clear 0.151  transform 5.971  setup 10.835  bin 0.772  raster 10.864
```

<details>
<summary><b>All <code>bench</code> options</b></summary>

| Option | Default | Meaning |
|---|---|---|
| `--backend NAME` | `seq` | backend to run |
| `--threads N` | all cores | worker threads (ignored by `seq` and CUDA) |
| `--schedule MODE` | `dynamic` | `static` or `dynamic` |
| `--tile-size N` | 64 | tile edge in pixels |
| `--res WxH` | 1280x720 | resolution |
| `--model PATH` | Erato | `.obj` model |
| `--sphere N` | – | generated sphere with about N triangles |
| `--instances N` | 1 | copies of the mesh on a grid |
| `--frames N` / `--warmup N` | 100 / 5 | measured / discarded frames |
| `--orbit DEG` | 360 | degrees the camera turns over the measured frames |
| `--inside` | off | walk-through camera that turns in place |
| `--start X,Y,Z` / `--yaw` / `--pitch` | centre / −90 / 0 | starting camera for `--inside`, in model units |
| `--shading flat\|smooth` | `smooth` | lighting mode |
| `--textures on\|off` | `on` | material textures |
| `--mipmaps on\|off` | `on` | trilinear mipmapping |
| `--msaa 1\|4` | 1 | anti-aliasing samples per pixel |
| `--csv FILE` | – | append a summary row (frame statistics, per-stage medians, `transfer_ms` for GPU copies) |
| `--dump FILE.ppm` | – | save the last frame as an image |
| `--label TEXT` | – | tag stored in the CSV |
| `--benchmark` | off | run the built-in suite (2 resolutions × 2 sphere sizes, every available backend at 1, 2, 4 and 8 threads); overwrites `--csv FILE` |
| `--quiet` | off | suppress per-trial output |

</details>

### Checking correctness

```bash
./bench --backend seq --dump ref.ppm
./bench --backend omp --dump omp.ppm
./imgdiff ref.ppm omp.ppm          # exit code 0 if identical
./tests                            # includes exact colour/depth comparisons of every backend against seq
```

---

## Reproducing the report

1. Run the sweep on each machine. It runs six experiments (scenes, image quality, resolution, triangle count, threads × schedule, tile size) across every backend in the build, with three interleaved repetitions:

   ```bash
   python3 scripts/benchmark_sweep.py --build build     # about 45 minutes; --quick for a 2-minute smoke test
   ```

   It writes `results/sweep-<time>.csv` and a `-system.json` describing the machine.
2. Draw the charts from a GPU-machine CSV and a CPU-machine CSV (needs matplotlib):

   ```bash
   python3 scripts/plot_results.py --gpu docs/data/colab-t4.csv --cpu docs/data/m1-gcc.csv --out docs/figures
   ```

## Repository layout

```
include/my_renderer/
  raster_core.h     per-vertex/triangle/pixel maths shared by CPU and GPU
  pipeline.h        stage functions, tiles, chunks, FrameParams
  backend.h         Backend interface, FrameStats, BackendConfig
  mesh.h, scene.h   OBJ/MTL loading, textures, materials, scenes
src/
  pipeline.cpp      the five stages (no threading code)
  backends/         sequential.cpp, pthreads.cpp, openmp.cpp, cuda.cu, factory.cpp
  bench_main.cpp    headless benchmark
  main.cpp, renderer.cpp, camera.cpp   SDL viewer
  mesh.cpp, texture.cpp, scene.cpp, image.cpp
tools/              imgdiff (image comparison), cuda_info (GPU check)
tests/              unit tests
scripts/            benchmark_sweep.py, plot_results.py
docs/               report.md, figures/, data/
third_party/stb/    stb_image
```

To add a backend: implement `Backend` in `src/backends/<name>.cpp` (see `sequential.cpp`), declare its factory in `include/my_renderer/backends.h`, and register it in `src/backends/factory.cpp` and `CMakeLists.txt`.

## Credits

- Built on Farid's earlier single-threaded [Software-Rasterizer](https://github.com/Farid-Jam/Software-Rasterizer).
- **Amazon Lumberyard Bistro** © Amazon, licensed CC BY 4.0. **Erato** statue scan. Both models are distributed through Morgan McGuire's [Computer Graphics Archive](https://casual-effects.com/data/).
- [stb_image](https://github.com/nothings/stb) by Sean Barrett (public domain / MIT).
