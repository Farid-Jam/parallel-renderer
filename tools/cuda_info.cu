// CUDA toolchain check. Prints the GPU, then runs the shared per-pixel code
// (raster_core.h) on the device and compares it with the same code on the host.
//
//   ./cuda_info        exit 0 if a GPU is present and host/device results match

#include "my_renderer/raster_core.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

using namespace my_renderer;

#define CUDA_CHECK(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(err_)); \
        return 2; \
    } \
} while (0)

namespace {
    constexpr int kSamples = 4096;

    // Deterministic barycentric weights covering the triangle interior.
    RENDERER_HD void weights(int i, float& l0, float& l1, float& l2) {
        float a = static_cast<float>(i % 64) / 64.0f;
        float b = static_cast<float>(i / 64) / 64.0f;
        if (a + b > 1.0f) { a = 1.0f - a; b = 1.0f - b; }
        l0 = a; l1 = b; l2 = 1.0f - a - b;
    }

    RENDERER_HD uint32_t evaluate(int i, const ScreenTri& t, const TextureView* tex, const Vec3& light) {
        float l0, l1, l2;
        weights(i, l0, l1, l2);
        float z = l0 * t.z[0] + l1 * t.z[1] + l2 * t.z[2];
        uint32_t colour = shadePixel(t, l0, l1, l2, z, tex, light);
        // Mix in the integer edge maths too.
        int64_t e = edgeFunction(t.X[0], t.Y[0], t.X[1], t.Y[1], i * 37, i * 11) + fillBias(t.X[1], t.Y[1], t.X[2], t.Y[2]);
        return colour ^ static_cast<uint32_t>(e);
    }

    __global__ void evaluateKernel(uint32_t* out, ScreenTri t, const TextureView* tex, Vec3 light) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < kSamples) out[i] = evaluate(i, t, tex, light);
    }

    ScreenTri testTriangle() {
        ScreenTri t{};
        const int X[3] = {1000, 90000, 30000}, Y[3] = {2000, 15000, 70000};
        const float z[3] = {0.5f, 0.25f, 0.125f};
        const float n[3][3] = {{0.0f, 0.0f, 1.0f}, {0.6f, 0.0f, 0.8f}, {0.0f, 0.8f, 0.6f}};
        const float uv[3][2] = {{0.1f, 0.2f}, {2.7f, 0.4f}, {0.5f, -1.3f}};
        for (int k = 0; k < 3; ++k) {
            t.X[k] = X[k]; t.Y[k] = Y[k]; t.z[k] = z[k];
            for (int c = 0; c < 3; ++c) t.attr[k][c] = n[k][c] * z[k];
            t.attr[k][3] = uv[k][0] * z[k];
            t.attr[k][4] = uv[k][1] * z[k];
        }
        t.diffuse = {0.9f, 0.8f, 0.7f};
        t.texture = 0;
        t.perPixel = 1;
        t.smooth = 1;
        return t;
    }
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) { std::fprintf(stderr, "no CUDA device found\n"); return 2; }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int runtime = 0, driver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    std::printf("GPU: %s (compute %d.%d, %d SMs, %.1f GB)\n", prop.name, prop.major, prop.minor,
        prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0);
    std::printf("CUDA runtime %d.%d, driver %d.%d\n", runtime / 1000, (runtime % 1000) / 10, driver / 1000, (driver % 1000) / 10);

    // 4x4 checker texture.
    std::vector<uint32_t> texels(16);
    for (int i = 0; i < 16; ++i) texels[i] = ((i + i / 4) % 2) ? 0xFFF0C080u : 0xFF203040u;
    ScreenTri tri = testTriangle();
    Vec3 light = normalize(Vec3{0.3f, 0.8f, 0.5f});

    uint32_t* dTexels = nullptr;
    TextureView* dView = nullptr;
    uint32_t* dOut = nullptr;
    CUDA_CHECK(cudaMalloc(&dTexels, texels.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(dTexels, texels.data(), texels.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    TextureView deviceView{4, 4, dTexels};
    CUDA_CHECK(cudaMalloc(&dView, sizeof(TextureView)));
    CUDA_CHECK(cudaMemcpy(dView, &deviceView, sizeof(TextureView), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dOut, kSamples * sizeof(uint32_t)));

    evaluateKernel<<<(kSamples + 255) / 256, 256>>>(dOut, tri, dView, light);
    CUDA_CHECK(cudaGetLastError());
    std::vector<uint32_t> gpu(kSamples);
    CUDA_CHECK(cudaMemcpy(gpu.data(), dOut, kSamples * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    TextureView hostView{4, 4, texels.data()};
    int mismatches = 0;
    for (int i = 0; i < kSamples; ++i) {
        uint32_t cpu = evaluate(i, tri, &hostView, light);
        if (cpu != gpu[i]) {
            if (mismatches < 5) std::printf("  sample %d: cpu %08x gpu %08x\n", i, cpu, gpu[i]);
            ++mismatches;
        }
    }
    cudaFree(dOut);
    cudaFree(dView);
    cudaFree(dTexels);

    std::printf("shared code check: %d of %d samples differ between host and device -> %s\n",
        mismatches, kSamples, mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0 ? 0 : 1;
}
