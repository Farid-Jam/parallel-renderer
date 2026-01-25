#pragma once

#include "my_renderer/linalg.h"
#include "my_renderer/transformations.h"
#include "my_renderer/geometry.h"
#include "my_renderer/camera.h"
#include "my_renderer/rasterizer.h"
#include <SDL.h>
#include <memory>
#include <vector>
#include <thread>

namespace my_renderer { 
    class Renderer {
        public:
            Renderer(float WINDOW_W, float WINDOW_H);
            ~Renderer();
            void run();

        private:
            SDL_Window* window;
            SDL_Surface* surface;
            std::unique_ptr<Rasterizer> rasterizer;
            std::vector<my_renderer::Vec4> transformedVertices;

            bool running = true;
            int width;
            int height;

            my_renderer::Camera camera;
            my_renderer::Mat4 modelM{my_renderer::identity()};
            my_renderer::Mat4 viewM{my_renderer::identity()};
            my_renderer::Mat4 projM{my_renderer::identity()};
            my_renderer::Mat4 mvp{my_renderer::identity()};

            int numThreads;
            std::vector<std::thread> workerThreads;

            void processEvents();
            void update(float dt);
            void render();
            void renderTile(int tileIndex, uint32_t colour);
            void present();
    };
}