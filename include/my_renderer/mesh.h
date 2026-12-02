#pragma once

#include "my_renderer/linalg.h"
#include "my_renderer/geometry.h"
#include "my_renderer/raster_core.h"
#include <algorithm>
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
        // 0xAARRGGBB, row 0 = top of the image. Level 0 (width x height) comes first,
        // followed by the mipmap levels described by `levels`, if built.
        std::vector<uint32_t> texels;
        bool hasAlpha = false;          // image had an alpha channel

        struct Level { int width, height; uint32_t offset; };
        std::vector<Level> levels;      // levels[0] is the full image; empty = no mipmaps

        // Loads JPEG / PNG / PNM / TGA / BMP and builds its mipmaps. Returns false on failure.
        static bool load(const std::string& path, Texture& out);

        // Appends the mipmap chain (each level a 2x2 box filter of the previous, down to 1x1).
        void buildMipmaps();

        TextureView view() const {
            TextureView v{width, height, texels.data(), static_cast<uint8_t>(hasAlpha)};
            v.levelCount = 1;
            if (levels.size() > 1) {
                v.levelCount = static_cast<int>(std::min<size_t>(levels.size(), TextureView::kMaxLevels));
                for (int k = 0; k < v.levelCount; ++k) {
                    v.levelWidth[k] = levels[k].width;
                    v.levelHeight[k] = levels[k].height;
                    v.levelOffset[k] = levels[k].offset;
                }
            }
            return v;
        }

        // u, v in texture space (v = 0 is the bottom of the image, as in OBJ). Returns RGB in [0, 1].
        Vec3 sample(float u, float v) const { return view().sample(u, v); }
    };

    struct Material {
        std::string name = "default";
        Vec3 diffuse = {1.0f, 1.0f, 1.0f};  // Kd
        int texture = -1;                   // map_Kd: index into MeshData::textures, -1 = none
        Vec3 emission = {0.0f, 0.0f, 0.0f}; // Ke
        int emissionTexture = -1;           // map_Ke
        int alphaTexture = -1;              // map_d (cut-out mask; makes the material double-sided)

        // Plain-data form used by the pipeline (CPU and GPU).
        MaterialView view() const { return MaterialView{diffuse, texture, emission, emissionTexture, alphaTexture}; }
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
