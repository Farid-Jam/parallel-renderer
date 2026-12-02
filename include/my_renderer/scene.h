#pragma once

#include "my_renderer/linalg.h"
#include "my_renderer/mesh.h"
#include <string>

namespace my_renderer {
    // Describes a benchmark workload. Exactly one of `model` / `sphereTriangles` is used.
    struct SceneSpec {
        std::string model;          // path to an .obj file
        int sphereTriangles = 0;    // > 0: generate a UV sphere with about this many triangles
        int instances = 1;          // copies of the mesh laid out on a grid
    };

    // All geometry merged into one world-space mesh, plus its bounding sphere.
    struct Scene {
        MeshData mesh;
        Vec3 center = {0, 0, 0};
        float radius = 1.0f;
        std::string description;
        // How the source model's own coordinates map into the scene (single instance):
        // scenePos = (modelPos - modelCenter) * modelScale.
        Vec3 modelCenter = {0, 0, 0};
        float modelScale = 1.0f;
    };

    // Throws std::runtime_error if the model cannot be loaded or the scene is too large.
    Scene buildScene(const SceneSpec& spec);

    // Unit-radius UV sphere centred at the origin with roughly `targetTriangles` triangles.
    MeshData makeUVSphere(int targetTriangles);

    // Default model shipped via CMake FetchContent.
    std::string defaultModelPath();
}
