#pragma once

#include "my_renderer/linalg.h"
#include "my_renderer/geometry.h"
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace my_renderer {
    // RGB texture with repeat wrapping and bilinear filtering.
    struct Texture {
        int width = 0;
        int height = 0;
        std::vector<uint32_t> texels;   // 0xAARRGGBB, row 0 = top of the image

        // Loads JPEG / PNG / PNM / TGA / BMP. Returns false on failure.
        static bool load(const std::string& path, Texture& out);

        // u, v in texture space (v = 0 is the bottom of the image, as in OBJ). Returns RGB in [0, 1].
        Vec3 sample(float u, float v) const {
            if (!std::isfinite(u) || !std::isfinite(v)) u = v = 0.0f;
            float x = (u - std::floor(u)) * width - 0.5f;
            float y = (1.0f - (v - std::floor(v))) * height - 0.5f;
            float fx0 = std::floor(x), fy0 = std::floor(y);
            float fx = x - fx0, fy = y - fy0;
            int x0 = wrap(static_cast<int>(fx0), width), x1 = wrap(x0 + 1, width);
            int y0 = wrap(static_cast<int>(fy0), height), y1 = wrap(y0 + 1, height);
            uint32_t c00 = texels[static_cast<size_t>(y0) * width + x0];
            uint32_t c10 = texels[static_cast<size_t>(y0) * width + x1];
            uint32_t c01 = texels[static_cast<size_t>(y1) * width + x0];
            uint32_t c11 = texels[static_cast<size_t>(y1) * width + x1];
            auto channel = [&](int shift) {
                float a = static_cast<float>((c00 >> shift) & 0xFF), b = static_cast<float>((c10 >> shift) & 0xFF);
                float c = static_cast<float>((c01 >> shift) & 0xFF), d = static_cast<float>((c11 >> shift) & 0xFF);
                float top = a + (b - a) * fx;
                float bottom = c + (d - c) * fx;
                return (top + (bottom - top) * fy) * (1.0f / 255.0f);
            };
            return {channel(16), channel(8), channel(0)};
        }

        private:
            static int wrap(int i, int n) {
                i %= n;
                return i < 0 ? i + n : i;
            }
    };

    struct Material {
        std::string name = "default";
        Vec3 diffuse = {1.0f, 1.0f, 1.0f};  // Kd
        int texture = -1;                   // index into MeshData::textures, -1 = none
    };

    struct MeshData {
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;              // 3 per triangle
        std::vector<uint32_t> triangleMaterials;    // material index per triangle (may be empty = all 0)
        std::vector<Material> materials;            // index 0 is always a default white material
        std::vector<Texture> textures;

        // Loads an OBJ file and its .mtl materials / textures. Computes smooth vertex
        // normals if the file has none. Returns nullptr if the file cannot be read.
        static std::shared_ptr<MeshData> fromOBJ(const std::string& path);

        // Area-weighted vertex normals from the triangle faces.
        void computeVertexNormals();
    };

    class Mesh {
        public:
            Mesh(std::shared_ptr<const MeshData> data) : data(std::move(data)) {};

            my_renderer:: Mat4 modelMatrix;
            const std::shared_ptr<const MeshData> data;
    };
}
