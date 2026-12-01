#pragma once

#include "my_renderer/linalg.h"
#include "my_renderer/geometry.h"
#include <vector>
#include <string>
#include <cstdint>
#include <memory>

namespace my_renderer {
    struct MeshData {
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;

        static std::shared_ptr<MeshData> fromOBJ(const std::string& path);
    };

    class Mesh {
        public:
            Mesh(std::shared_ptr<const MeshData> data) : data(std::move(data)) {};

            my_renderer:: Mat4 modelMatrix;
            const std::shared_ptr<const MeshData> data;
    };
}