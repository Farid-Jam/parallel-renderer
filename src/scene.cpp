#include "my_renderer/scene.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifndef RENDERER_ASSETS_DIR
#define RENDERER_ASSETS_DIR "assets"
#endif

namespace my_renderer {
    namespace {
        void boundingSphere(const MeshData& m, Vec3& center, float& radius) {
            Vec3 lo = { std::numeric_limits<float>::max(),  std::numeric_limits<float>::max(),  std::numeric_limits<float>::max()};
            Vec3 hi = {-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
            for (const auto& v : m.vertices) {
                lo = {std::min(lo.x, v.position.x), std::min(lo.y, v.position.y), std::min(lo.z, v.position.z)};
                hi = {std::max(hi.x, v.position.x), std::max(hi.y, v.position.y), std::max(hi.z, v.position.z)};
            }
            center = {(lo.x + hi.x) * 0.5f, (lo.y + hi.y) * 0.5f, (lo.z + hi.z) * 0.5f};
            float r2 = 0.0f;
            for (const auto& v : m.vertices) {
                Vec3 d = v.position - center;
                r2 = std::max(r2, dot(d, d));
            }
            radius = std::max(std::sqrt(r2), 1e-6f);
        }
    }

    std::string defaultModelPath() {
        return std::string(RENDERER_ASSETS_DIR) + "/models/erato/erato.obj";
    }

    MeshData makeUVSphere(int targetTriangles) {
        // Triangle count = 2 * stacks * slices = 4 * stacks^2 (pole triangles are degenerate and culled).
        int stacks = std::max(2, static_cast<int>(std::lround(std::sqrt(targetTriangles / 4.0))));
        int slices = 2 * stacks;
        MeshData m;
        m.vertices.reserve(static_cast<size_t>(stacks + 1) * (slices + 1));
        for (int i = 0; i <= stacks; ++i) {
            float phi = static_cast<float>(M_PI) * i / stacks;
            for (int j = 0; j <= slices; ++j) {
                float theta = 2.0f * static_cast<float>(M_PI) * j / slices;
                Vertex v{};
                v.position = {std::sin(phi) * std::cos(theta), std::cos(phi), std::sin(phi) * std::sin(theta)};
                v.normal = v.position;
                v.texCoord = {static_cast<float>(j) / slices, static_cast<float>(i) / stacks};
                m.vertices.push_back(v);
            }
        }
        m.indices.reserve(static_cast<size_t>(stacks) * slices * 6);
        for (int i = 0; i < stacks; ++i) {
            for (int j = 0; j < slices; ++j) {
                uint32_t a = i * (slices + 1) + j;
                uint32_t b = a + slices + 1;
                // Counter-clockwise when viewed from outside.
                m.indices.insert(m.indices.end(), {a, a + 1, b});
                m.indices.insert(m.indices.end(), {a + 1, b + 1, b});
            }
        }
        m.materials.push_back(Material{});
        m.triangleMaterials.assign(m.indices.size() / 3, 0u);
        return m;
    }

    Scene buildScene(const SceneSpec& spec) {
        MeshData base;
        std::string what;
        if (spec.sphereTriangles > 0) {
            base = makeUVSphere(spec.sphereTriangles);
            what = "sphere";
        } else {
            std::string path = spec.model.empty() ? defaultModelPath() : spec.model;
            auto loaded = MeshData::fromOBJ(path);
            if (!loaded || loaded->indices.empty()) throw std::runtime_error("could not load model: " + path);
            base = std::move(*loaded);
            auto slash = path.find_last_of("/\\");
            what = slash == std::string::npos ? path : path.substr(slash + 1);
        }

        Vec3 baseCenter;
        float baseRadius;
        boundingSphere(base, baseCenter, baseRadius);

        const int n = std::max(1, spec.instances);
        const size_t totalVerts = base.vertices.size() * n;
        if (totalVerts > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("scene too large for 32-bit indices");

        // Normalise each instance to radius 1, then lay instances out on a square grid in the XZ plane.
        const int side = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n))));
        const float spacing = 2.2f;
        const float scale = 1.0f / baseRadius;

        Scene scene;
        scene.mesh.vertices.reserve(totalVerts);
        scene.mesh.indices.reserve(base.indices.size() * n);
        scene.mesh.triangleMaterials.reserve(base.triangleMaterials.size() * n);
        scene.mesh.materials = std::move(base.materials);
        scene.mesh.textures = std::move(base.textures);
        for (int k = 0; k < n; ++k) {
            Vec3 offset = {
                (k % side - (side - 1) * 0.5f) * spacing,
                0.0f,
                (k / side - (side - 1) * 0.5f) * spacing
            };
            uint32_t firstVertex = static_cast<uint32_t>(scene.mesh.vertices.size());
            for (Vertex v : base.vertices) {
                v.position = (v.position - baseCenter) * scale + offset;
                scene.mesh.vertices.push_back(v);
            }
            for (uint32_t idx : base.indices) scene.mesh.indices.push_back(firstVertex + idx);
            scene.mesh.triangleMaterials.insert(scene.mesh.triangleMaterials.end(),
                base.triangleMaterials.begin(), base.triangleMaterials.end());
        }
        boundingSphere(scene.mesh, scene.center, scene.radius);
        scene.modelCenter = baseCenter;
        scene.modelScale = scale;

        scene.description = what + (n > 1 ? "x" + std::to_string(n) : "");
        return scene;
    }
}
