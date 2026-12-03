# Performance Comparison of 3D Rendering Parallelization

**CSCI4060U Massively Parallel Programming: Final Project Report**
Farid Jamshid · Nathan Tandory

---

## Abstract

We parallelized a C++ software rasterizer written from scratch in four ways: a sequential baseline, OpenMP, POSIX threads and CUDA. The CUDA implementation comes in two variants: one moves only rasterization to the GPU and the other runs the whole pipeline there. All backends share the same pipeline and per-pixel code and produce bit-identical images, so measured differences come only from how the work is distributed. We benchmarked them on three scenes (a 0.4M-triangle statue and the 1.0M- and 2.8M-triangle Amazon Lumberyard Bistro) and swept resolution, triangle count, image quality, thread count, scheduling and tile size. On an 8-core Apple M1, OpenMP and Pthreads reach a 4.1–4.4× speedup on the Bistro and scale almost linearly up to the four performance cores. Dynamic scheduling beats static at every thread count. On a Tesla T4, the full-GPU pipeline is 20× faster than the sequential CPU at 1080p and 66× faster at 4K. Offloading only rasterization gains just 3.4×, because the CPU stages and the PCIe transfers that remain become the bottleneck.

---

## 1. Introduction

Rasterization turns triangles into pixels and is how almost all real-time 3D graphics is drawn. GPUs do it in fixed-function hardware, which hides how the work is split up. Writing the rasterizer ourselves lets us control the whole pipeline and parallelize the same algorithm with different programming models.

The project builds on an existing single-threaded software rasterizer ([Software-Rasterizer](https://github.com/Farid-Jam/Software-Rasterizer)). We restructured it so that the pipeline stages are plain functions without threading code, and each **backend** only decides how to distribute the work:

| Backend | Model | Author |
|---|---|---|
| `seq` | single thread (baseline) | Farid |
| `omp` | OpenMP `parallel for` | Nathan |
| `pthreads` | persistent POSIX thread pool with barriers | Farid |
| `cuda-raster` | CPU stages, then GPU rasterization | Farid |
| `cuda` | whole pipeline on the GPU | Farid |

Our questions were:

1. How much speedup does each model deliver on realistic scenes, and where does the time go?
2. How do the CPU backends scale with thread count, and does the scheduling policy matter?
3. How do speedups change with the workload (resolution, geometry, image quality, tile size)?
4. Is it enough to move only the most expensive stage to the GPU?

---

## 2. The rendering pipeline

Every backend runs the same five stages per frame (`src/pipeline.cpp`, `include/my_renderer/raster_core.h`):

| Stage | Work | Unit of parallel work |
|---|---|---|
| **Clear** | reset colour and depth buffers | tiles |
| **Transform** | vertex position → clip space, normal → world space | blocks of 4,096 vertices |
| **Setup** | frustum reject, near-plane and guard-band clipping, perspective divide, back-face cull, snap to fixed point, lighting set-up, bounding box | chunks of 16,384 triangles |
| **Bin** | append each screen triangle to every tile its bounding box overlaps | chunks |
| **Raster** | per-pixel coverage, depth test, perspective-correct texture and normal interpolation, lighting, MSAA resolve | tiles (64×64 pixels by default) |

### 2.1 Design choices that enable parallelism

- **Screen tiles.** The image is cut into square tiles, and binning builds a triangle list per tile. Tiles never share pixels, so any number of threads can rasterize different tiles with **no locks or atomics** on the framebuffer.
- **Triangle chunks.** Setup and binning work on fixed chunks of triangles. Each chunk writes only its own output list. Clipping can produce 0–6 triangles from one input triangle, so output sizes vary, but the chunks never interfere with each other.
- **Deterministic order.** Within each tile, triangles are rasterized in chunk order, which is the input order. Combined with integer edge functions on vertices snapped to 1/256 of a pixel and the top-left fill rule, every backend produces **bit-identical images** for any thread count, schedule or tile size.
- **Shared host/device code.** All per-vertex, per-triangle and per-pixel maths lives in `raster_core.h` and is compiled for both CPU and GPU (`__host__ __device__`). To make floating point identical, the CPU is compiled with `-ffp-contract=off` and CUDA with `--fmad=false`, which stops both compilers from fusing multiply-adds.

### 2.2 Rendering features

Smooth (per-pixel) shading with a directional sun and hemisphere ambient light; textures with trilinear **mipmapping**; emissive materials; alpha cut-outs (foliage, railings) drawn double-sided; and optional **4× rotated-grid MSAA**, which runs coverage, depth and alpha tests per sample and shading once per pixel. These features make the per-pixel work realistic for the Bistro scene, so the benchmarks do not just measure an empty triangle loop.

### 2.3 Correctness

29 unit tests cover:
- the fill rule, clipping and perspective-correct interpolation;
- materials, textures and mipmaps;
- MSAA and the sky gradient;
- **backend parity:** colour and depth buffers must match `seq` exactly for 1, 3 and 8 threads with both schedules, including scenes with clipping, MSAA, textures and mipmaps.

The CUDA backends passed the same parity tests on a Tesla T4. CI builds with OpenMP, runs the tests, and compares rendered images between backends with `imgdiff`. The Pthreads tests also run clean under ThreadSanitizer.

---

## 3. Parallel implementations

### 3.1 Sequential baseline

`seq` runs the five stages in a loop over the same tiles, chunks and vertex blocks as the parallel backends. The speedups we report therefore measure parallelism alone, not a different algorithm.

### 3.2 POSIX threads

`src/backends/pthreads.cpp` (256 lines) uses the raw POSIX API:

- **Persistent pool.** `threads − 1` workers are created once and reused for every frame. The calling thread works as thread 0, so no thread is wasted waiting.
- **Barriers between stages.** macOS has no `pthread_barrier_t`, so we built a reusable barrier from a mutex, a condition variable and a generation counter (which guards against spurious wake-ups and allows immediate reuse). Each frame passes six barriers: one start barrier and one after each stage.
- **Scheduling.**
  - **Static:** thread *i* takes the contiguous block of items `[n·i/T, n·(i+1)/T)`.
  - **Dynamic:** threads take the next item from a shared `std::atomic` counter with `fetch_add`. There is one counter per stage.
- **No other synchronization.** Each work item writes only its own output (a tile's pixels, a vertex block, a chunk's triangle list). Per-thread statistics are padded to 128 bytes to avoid false sharing.

### 3.3 OpenMP

`src/backends/openmp.cpp` (145 lines) expresses the same decomposition with OpenMP directives. A small helper runs one stage:

```cpp
template <typename work>
void parallel_for(int count, int thread_count, Schedule schedule, const work& work_) {
    if (schedule == Schedule::Static) {
        #pragma omp parallel for num_threads(thread_count) schedule(static)
        for (int i = 0; i < count; i++) work_(i);
    } else {
        #pragma omp parallel for num_threads(thread_count) schedule(dynamic, 1)
        for (int i = 0; i < count; i++) work_(i);
    }
}
```

and `render()` calls it five times, once per stage, with a lambda that processes one tile, vertex block or chunk.

- **Work items** are identical to Pthreads: tiles for clear and raster, 4,096-vertex blocks for transform, triangle chunks for setup and bin.
- **Synchronization** comes from the implicit barrier at the end of each `parallel for`, so a stage never starts before the previous one is complete. No explicit locks or atomics are needed, for the same reason as in Pthreads: every iteration writes only its own output. The visible-triangle count is summed serially from the chunk lists after setup instead of being reduced inside the loop.
- **Scheduling.** `schedule(static)` divides the iterations into one contiguous block per thread, which is exactly the Pthreads static policy. `schedule(dynamic, 1)` hands out one iteration at a time from a shared queue, which matches the Pthreads atomic counter.
- **Thread management** is left to the runtime. Each stage opens a parallel region (a fork/join). GCC's libgomp keeps its worker threads alive between regions, so a region costs microseconds, which is negligible against frames of tens of milliseconds.

The two CPU backends implement the same algorithm, the same work decomposition and equivalent scheduling policies. They differ in the **programming model**: Pthreads makes thread lifetime, barriers and work distribution explicit, while OpenMP derives all three from a directive. The OpenMP backend is little more than half the length of the Pthreads one and needs no hand-written barrier, which matters on macOS. As the results show, this convenience costs no performance.

OpenMP is optional at build time (`-DENABLE_OPENMP=ON`). Apple Clang does not ship OpenMP, so on macOS we build with Homebrew GCC 16. For a fair comparison, all three CPU backends in our M1 results come from that same GCC build.

### 3.4 CUDA

`src/backends/cuda.cu` (640 lines) provides two backends that share one raster kernel.

**`cuda-raster`** runs transform, setup and binning on the CPU exactly as `seq` does. Each frame it uploads the screen triangles and per-tile lists, rasterizes on the GPU and downloads the image. This is the obvious approach of moving only the hot loop.

**`cuda`** runs the whole pipeline on the GPU. The mesh, materials and textures (including mip chains) are uploaded once; each frame only the finished colour and depth buffers are copied back.

| Stage | GPU mapping |
|---|---|
| Transform | 1 thread per vertex |
| Setup | 1 thread per triangle. Clipping makes the output count vary (0–6), so we use a **count pass → exclusive prefix sum (CUB) → write pass**, which keeps screen triangles in input order. |
| Bin | 1 thread per screen triangle emits a (tile, triangle) key pair for each tile it touches; a **stable radix sort** by tile (CUB) groups the pairs while preserving triangle order within each tile. |
| Raster | **1 block of 16×16 threads per tile.** Triangles are staged into shared memory 64 at a time; each thread owns up to 4×4 pixels, keeping their depth, colour and MSAA samples in registers. No atomics are needed. |

Prefix sums and stable sorting preserve the CPU's triangle order, so the GPU images are bit-identical to `seq`. Stage times are measured with CUDA events. `transfer_ms` is host↔device copying.

---

## 4. Experimental setup

### 4.1 Machines

| | Colab (GPU results) | MacBook Air (CPU results) |
|---|---|---|
| CPU | Intel Xeon @ 2.00 GHz, 2 vCPUs | Apple M1: 4 performance + 4 efficiency cores |
| GPU | NVIDIA Tesla T4 (Turing, 40 SMs, 16 GB) | (not used) |
| Software | Ubuntu, GCC 13.3, CUDA 13.0 | macOS 15.7, GCC 16 (Homebrew) |
| Flags | `-O3 -march=native -ffp-contract=off`, `--fmad=false` | `-O3 -march=native -ffp-contract=off` |

Colab's two vCPUs behave like one physical core with hyper-threading (Section 5.3), so we use Colab for the GPU comparison and the M1 for CPU scaling.

### 4.2 Scenes

| Scene | Triangles | Visible (1080p) | Camera |
|---|---|---|---|
| Erato statue (3D scan) | 412,498 | 202,964 | orbits the statue |
| Amazon Lumberyard **Bistro interior** | 1,020,907 | ~420,000 | inside the front door, turning 90° across the dining room |
| Amazon Lumberyard **Bistro exterior** | 2,837,209 | ~370,000 | street level, turning 90° across the square |
| Generated UV sphere | 10k – 4M | (varies) | orbit, untextured |

| Erato | Bistro interior | Bistro exterior |
|---|---|---|
| ![Erato](figures/scene_erato.jpg) | ![Bistro interior](figures/scene_interior.jpg) | ![Bistro exterior](figures/scene_exterior.jpg) |

The Bistro interior is the main workload. It is textured, has many overlapping objects, and spreads triangles very unevenly across the screen (dense tables and chairs at the bottom, a sparse ceiling at the top). That unevenness is what makes scheduling matter. The benchmark renders on a plain background, without the viewer's sky gradient.

### 4.3 Method

`bench` renders headless. For every configuration, 3 warm-up frames are discarded, then 20 frames are timed while the camera moves, giving the median frame time and the median of each stage. Each configuration is run 3 times, with repetitions **interleaved** (repetition 1 of every configuration, then repetition 2, and so on) so that thermal drift or noisy neighbours on Colab affect all configurations equally. We report the median of the three repetitions. `scripts/benchmark_sweep.py` runs the sweep and `scripts/plot_results.py` draws the charts. Unless stated otherwise: 1920×1080, 64×64 tiles, smooth shading, textures and mipmaps on, no MSAA, dynamic scheduling, and all hardware threads (2 on Colab, 8 on the M1). The raw data is in [`docs/data/`](data/).

---

## 5. Results

### 5.1 Overall speedup

![Speedup by backend and scene](figures/1_scenes_speedup.png)

| Scene | seq (Colab) | omp | pthreads | cuda-raster | **cuda** | seq (M1) | omp ×8 | pthreads ×8 |
|---|---|---|---|---|---|---|---|---|
| Erato | 125.5 ms | 98.1 | 98.6 | 105.0 | **17.5** (7.2×) | 48.0 ms | 15.3 (3.1×) | 14.0 (3.4×) |
| Bistro interior | 667.6 ms | 533.2 | 538.5 | 194.5 | **32.7** (20.4×) | 268.1 ms | 61.2 (4.4×) | 65.3 (4.1×) |
| Bistro exterior | 876.6 ms | 639.6 | 600.9 | 223.5 | **60.5** (14.5×) | 344.2 ms | 78.8 (4.4×) | 79.0 (4.4×) |

- **The full GPU pipeline is fastest everywhere**, at 7–20× over sequential on the same machine. It renders the Bistro interior at about 30 fps where the sequential CPU manages 1.5 fps.
- **The heavier the scene, the higher the speedup.** Erato has the lowest speedups on both machines. It covers a small part of the screen, so a few tiles hold all the work, and its transform and setup are a larger share of the frame.
- **On the M1, OpenMP and Pthreads perform the same:** their differences (≤ 0.3×) are within run-to-run noise.

### 5.2 Where the time goes

![Stage breakdown](figures/2_stage_breakdown.png)

- **Rasterization is 83% of the sequential Bistro frame** (555 of 668 ms on Colab, 229 of 268 ms on the M1). Setup is the next largest at about 12%. Clear, transform and bin are minor.
- **On the M1 with 8 threads, every stage shrinks by a similar factor** (raster 4.6×, setup 4.3×). No stage becomes a serial bottleneck.
- **`cuda-raster` makes rasterization 12× faster (555 → 45 ms) but only the frame 3.4× faster.** The CPU still spends about 120 ms on transform, setup and binning, and the PCIe transfers add 21 ms per frame. **Moving only the hot loop shifts the bottleneck instead of removing it** (Amdahl's law).
- **The full `cuda` pipeline removes that bottleneck.** Setup drops from 87 ms to 1.4 ms and binning (prefix sum plus radix sort) to 0.6 ms. Rasterization (26 ms) dominates again, and the only per-frame transfer left is the 4 ms image download.

### 5.3 Thread scaling and scheduling (M1)

![Thread scaling](figures/3_thread_scaling.png)

| Threads | pthreads dynamic | pthreads static | omp dynamic | omp static |
|---|---|---|---|---|
| 1 | 269.3 ms (1.00×) | 269.1 (1.00×) | 272.0 (0.99×) | 297.2 (0.90×) |
| 2 | 139.8 (1.92×) | 164.6 (1.63×) | 143.6 (1.87×) | 165.6 (1.62×) |
| 4 | 78.4 (3.42×) | 94.2 (2.85×) | 83.1 (3.23×) | 95.4 (2.81×) |
| 8 | 63.9 (4.19×) | 72.7 (3.69×) | 62.8 (4.27×) | 74.1 (3.62×) |

*(speedup relative to `seq`, 268.1 ms)*

- **Near-linear scaling on the performance cores.** With dynamic scheduling, 2 threads reach 1.9× and 4 threads 3.2–3.4× (80–85% efficiency).
- **Threads 5–8 add much less** (3.4× → 4.2×) because they run on the M1's efficiency cores, which are considerably slower. Efficiency against 8 identical cores (about 53%) understates the result: the 8 cores are not equal.
- **Dynamic scheduling beats static at every thread count above one, by 14–20%.**
  - Static scheduling gives each thread a contiguous block of tiles, which here means a horizontal band of the image. The bottom bands (tables, chairs, patterned floor) cost much more than the top bands (plain ceiling), so the threads with cheap bands finish early and wait at the barrier.
  - Dynamic scheduling hands out tiles one at a time, so the work balances itself. The cost is one atomic increment per tile, negligible next to rasterizing a 64×64 tile.
  - The gap would be larger still if the efficiency cores were given equal static shares: under static scheduling the whole stage waits for the slowest core.
- **OpenMP and Pthreads track each other closely** under both policies, as expected from equivalent decompositions. The one outlier is OpenMP static with a single thread (about 10% slower than `seq`), but the gap disappears at two or more threads.

**Colab** shows the limits of its CPU: 1 → 2 threads gives only 1.39×, and 4 threads are no faster than 2 (Pthreads dynamic: 687 → 493 → 523 ms). The two vCPUs are hyper-threads sharing one physical core, which is why the Colab CPU backends reach only 1.2–1.5× in Section 5.1.

### 5.4 Resolution

![Resolution](figures/4_resolution.png)

| | 720p | 1080p | 4K |
|---|---|---|---|
| seq | 381 ms | 731 ms | 2372 ms |
| pthreads (2 thr) | 274 | 537 | 1792 |
| cuda-raster | 184 | 174 | 221 |
| **cuda** | **42.7** | **32.9** | **36.2** |
| cuda speedup | 8.9× | 22× | **66×** |

- **The CPU backends scale with the pixel count,** since raster dominates: 4K has 4× the pixels of 1080p and takes about 3.2× as long. The M1 shows the same pattern (pthreads ×8: 37.5 → 66.0 → 204.6 ms).
- **The full GPU pipeline is almost flat:** 4K costs about the same as 1080p. Two effects explain this:
  1. **The GPU is under-occupied at low resolution.** At 720p there are only 240 tiles (one thread block each) for 40 SMs, and every tile covers a larger part of the scene, so it holds more triangles. The raster stage waits for the most expensive tile. At 4K, 2,040 smaller blocks balance across the GPU, and raster actually gets *faster* (26 → 18 ms).
  2. **The image download grows with resolution** (1.9 → 4.1 → 15.4 ms at about 4 GB/s), and at 4K it is almost half the frame.
- **`cuda-raster` is flat because its time is dominated by CPU setup,** which does not depend on resolution.

### 5.5 Geometric complexity

![Complexity](figures/5_complexity.png)

| Triangles | seq (Colab) | cuda-raster | cuda | cuda speedup | seq (M1) | pthreads ×8 (M1) |
|---|---|---|---|---|---|---|
| 10k | 29.4 ms | 5.7 | 4.4 | 6.7× | 11.7 ms | 3.5 (3.4×) |
| 100k | 43.2 | 16.5 | 5.6 | 7.7× | 16.8 | 5.0 (3.4×) |
| 1M | 151.7 | 130.0 | 10.9 | 13.9× | 53.8 | 15.1 (3.6×) |
| 4M | 492.3 | **519.2** | 28.0 | **17.6×** | 174.1 | 48.4 (3.6×) |

- **The GPU's advantage grows with triangle count.** The full pipeline's per-triangle stages (setup, bin) are massively parallel, and the mesh never crosses PCIe.
- **`cuda-raster` goes from second-fastest to slower than sequential** at 4M triangles. Every frame it runs setup on one CPU core and uploads every screen triangle. This is the clearest evidence that partial offloading does not scale.
- **On the M1, the bottleneck moves from raster to setup as geometry grows** (setup is 131 of 174 ms sequential at 4M). Both stages parallelize, so the CPU speedup stays around 3.4–3.6×.

### 5.6 Image quality: MSAA and mipmapping

![Quality cost](figures/7_quality_cost.png)

- **4× MSAA costs 1.5–1.7×, not 4×,** on both the CPU and the GPU. Coverage and depth are tested per sample, but texturing and lighting run once per pixel, and most pixels are fully inside a triangle, where a fast path skips the per-sample work.
- **Mipmapping costs about 20–24% on the CPU and about 2% on the GPU.** Trilinear filtering reads two mip levels and computes a level of detail per pixel. The GPU hides this extra latency by running many threads per SM.
- **`cuda-raster` hardly changes** (1.02–1.03×) because its frame is dominated by the CPU stages, so a slower raster kernel barely shows.

### 5.7 Tile size

![Tile size](figures/6_tile_size.png)

The tile size favours opposite directions on the two architectures:

- **GPU: smaller is better.**
  - 16×16 tiles render in 14.4 ms, against 32.7 ms with 64×64.
  - With 16×16 tiles, each of the 256 threads in a block owns exactly one pixel. With 64×64, each thread loops over 16 pixels serially, and there are 16× fewer blocks to spread across the SMs.
  - Our default of 64×64 therefore understates the GPU by about 2.3×. We kept one tile size for all backends in the other experiments so that they run identical work.
- **CPU: larger is (slightly) better.**
  - On the M1: 70.0 → 66.1 → 64.5 ms.
  - Every tile adds fixed costs (bin list traversal, MSAA scratch set-up, scheduling), and edge set-up is repeated for every tile a triangle overlaps.
  - With 8 threads, 510 tiles of 64×64 are still enough to balance the load.

---

## 6. Discussion

**Programming models.**
- **OpenMP and Pthreads gave the same performance** for the same decomposition. The difference is effort. With Pthreads we wrote and debugged a thread pool, a reusable barrier (missing on macOS), shutdown handling and an atomic work queue. OpenMP needed a `#pragma` per stage. For regular, loop-shaped parallelism like a tiled rasterizer, OpenMP gets equal performance with a fraction of the code. Pthreads only pays off when you need control that OpenMP does not expose.
- **CUDA required the most redesign.** Variable-length outputs (clipping) and per-tile lists, which are simple `push_back`s on a CPU, became count → scan → write passes and a radix sort. These patterns had to preserve triangle order to stay bit-identical with the CPU.

**What determines performance.**
1. **Load balance** matters more than any other CPU setting. Dynamic scheduling was worth 14–20%, and it also adapts automatically to the M1's unequal cores.
2. **Data movement** decides whether a GPU port pays off. `cuda-raster` has a 12× faster raster stage but only a 3.4× faster frame, and it loses to the CPU at 4M triangles. Keeping data resident on the GPU and transferring only the final image is what makes CUDA 20–66× faster.
3. **Amdahl's law** applies at the stage level. Once one stage is accelerated, the next-largest one sets the limit.
4. **Granularity** has opposite optima. The GPU wants many small work units (16×16 tiles, one pixel per thread); the CPU wants fewer, larger ones.

**Hardware context.** The M1's 8 cores are a better CPU than Colab's 2 vCPUs: `seq` alone is 2.5× faster on the M1, and pthreads ×8 on the M1 (65 ms) is only 2× slower than the T4 (33 ms). A desktop CPU with 16 equal cores would narrow the gap further, while a newer GPU would widen it.

---

## 7. Limitations and future work

- **CUDA raster kernel.** It uses 64-bit integer edge functions (needed for exact fixed-point coverage but slow on GPUs) and processes each thread's pixels serially. Using 16×16 tiles by default would make it about 2× faster. 32-bit edge functions, which are possible for small tiles, would likely help further.
- **Transfers.** Pageable host memory limits the image download to about 4 GB/s. Pinned memory and overlapping the download with the next frame would hide most of the 4–15 ms.
- **Measurement noise on Colab.** Colab is a shared VM, and some CPU configurations varied by up to ±40 ms between repetitions. We relied on the M1 for CPU conclusions and interleaved repetitions to avoid systematic bias.
- **Heterogeneous cores.** On the M1 we did not control which cores the OS assigns threads to. A static schedule weighted by core speed would be an interesting comparison with dynamic scheduling.
- **Tiles and MSAA on the CPU.** A hierarchical rasterizer, rejecting whole 8×8 blocks before testing individual pixels, would cut per-pixel work further on all backends.

---

## 8. Conclusion

All five backends render identical images from the same pipeline code, so the differences we measured come from parallelization alone. On a CPU, a tiled, chunked pipeline parallelizes well in either OpenMP or Pthreads: 4.1–4.4× on 8 asymmetric cores, nearly linear on the performance cores. Dynamic scheduling is essential for scenes with uneven depth complexity. On the GPU, a full port of the pipeline is 20× faster than sequential at 1080p and 66× faster at 4K. A raster-only port gains just 3.4× and can end up slower than the CPU on heavy geometry, because the CPU stages and transfers that remain become the bottleneck. The main lesson is that the speedup depends less on the programming model than on load balance, data movement, and making sure every stage of the pipeline is parallel.

---

## Appendix A: Reproducing the results

```bash
# build (add -DENABLE_OPENMP=ON for omp, -DENABLE_CUDA=ON on a CUDA machine)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_INTERACTIVE=OFF -DENABLE_OPENMP=ON
cmake --build build -j && ctest --test-dir build

# full sweep (needs the Bistro under assets/models/Amazon; missing scenes are skipped)
python3 scripts/benchmark_sweep.py

# charts
python3 scripts/plot_results.py --gpu results/<colab sweep>.csv --cpu results/<cpu sweep>.csv --out docs/figures
```

The CSVs behind this report are in [`docs/data/`](data/): `colab-t4.csv` (commit `f96e00a`) and `m1-gcc.csv` (commit `c4f5f83`). The two commits have identical source trees (`c4f5f83` is the squash-merge of the branch ending at `f96e00a`).
