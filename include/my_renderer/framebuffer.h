#pragma once

#include <cstdint>
#include <vector>

namespace my_renderer {
    // Screen-space rectangle in pixels, half-open: [x0, x1) x [y0, y1).
    struct Tile {
        int x0, y0;
        int x1, y1;
    };

    // Colour (0xAARRGGBB) + depth (1/w, larger is closer) buffers owned by the renderer.
    // Independent of SDL so the headless benchmark and the CUDA backend can use it.
    struct Framebuffer {
        int width = 0;
        int height = 0;
        std::vector<uint32_t> color;
        std::vector<float> depth;

        Framebuffer() = default;
        Framebuffer(int w, int h) { resize(w, h); }

        void resize(int w, int h) {
            width = w;
            height = h;
            color.assign(static_cast<size_t>(w) * h, 0u);
            depth.assign(static_cast<size_t>(w) * h, 0.0f);
        }

        void clear() { clearRect({0, 0, width, height}); }

        void clearRect(const Tile& r) {
            for (int y = r.y0; y < r.y1; ++y) {
                size_t row = static_cast<size_t>(y) * width;
                for (int x = r.x0; x < r.x1; ++x) {
                    color[row + x] = 0u;
                    depth[row + x] = 0.0f;
                }
            }
        }
    };
}
