#pragma once

#include "my_renderer/backend.h"
#include "my_renderer/camera.h"
#include "my_renderer/framebuffer.h"
#include "my_renderer/linalg.h"
#include "my_renderer/mesh.h"
#include <SDL.h>
#include <memory>

namespace my_renderer {
    // Interactive SDL viewer (WASD + mouse) that renders through any Backend.
    class Renderer {
        public:
            // `modelMatrix` places the mesh in the world (object -> world); `startCamera`
            // gives the starting position, clipping planes and movement speed.
            Renderer(int width, int height, std::shared_ptr<const MeshData> mesh, std::unique_ptr<Backend> backend,
                const Mat4& modelMatrix, const Camera& startCamera,
                Shading shading = Shading::Smooth, bool textures = true, int msaa = 1, bool mipmaps = true);
            ~Renderer();
            Renderer(const Renderer&) = delete;
            Renderer& operator=(const Renderer&) = delete;

            void run();

            // Tells the viewer how model coordinates map to world coordinates (for the P key).
            void setSourceMapping(const Vec3& center, float scale, const Vec3& offset) {
                sourceCenter = center;
                sourceScale = scale;
                sourceOffset = offset;
            }

        private:
            SDL_Window* window = nullptr;
            SDL_Surface* surface = nullptr;

            std::shared_ptr<const MeshData> mesh;
            std::unique_ptr<Backend> backend;
            Framebuffer framebuffer;

            bool running = true;
            int width;
            int height;

            Camera camera;
            Mat4 modelM;
            // World position of a point in the source model's own units:
            // world = (p - sourceCenter) * sourceScale + sourceOffset. Used by P to print the camera.
            Vec3 sourceCenter = {0, 0, 0};
            float sourceScale = 1.0f;
            Vec3 sourceOffset = {0, 0, 0};
            Mat4 viewM;
            Mat4 projM;
            Shading shading;
            bool textures;
            int msaa = 1;           // M toggles 1 <-> 4
            bool mipmaps = true;    // N toggles

            double accumulatedMs = 0.0;
            int accumulatedFrames = 0;
            uint64_t lastTitleUpdate = 0;

            void processEvents();
            void update(float dt);
            void render();
            void present();
    };
}
