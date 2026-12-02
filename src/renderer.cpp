#include "my_renderer/renderer.h"
#include "my_renderer/transformations.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace my_renderer {
    Renderer::Renderer(int w, int h, std::shared_ptr<const MeshData> meshData, std::unique_ptr<Backend> be,
        const Mat4& modelMatrix, const Camera& startCamera, Shading shadingMode, bool useTextures,
        int msaaSamples, bool useMipmaps)
        : mesh(std::move(meshData)), backend(std::move(be)), framebuffer(w, h), width(w), height(h),
          shading(shadingMode), textures(useTextures), msaa(msaaSamples), mipmaps(useMipmaps) {
        if (SDL_Init(SDL_INIT_VIDEO) < 0) throw std::runtime_error(SDL_GetError());

        window = SDL_CreateWindow("Software Rasterizer", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
            width, height, SDL_WINDOW_SHOWN);
        if (!window) throw std::runtime_error(SDL_GetError());

        surface = SDL_GetWindowSurface(window);
        if (!surface) throw std::runtime_error(SDL_GetError());
        if (surface->format->BytesPerPixel != 4) throw std::runtime_error("expected a 32-bit window surface");

        SDL_SetRelativeMouseMode(SDL_TRUE);
        camera = startCamera;
        camera.aspectRatio = static_cast<float>(width) / height;
        projM = project(camera.fov, camera.farPlane, camera.nearPlane, camera.aspectRatio);
        modelM = modelMatrix;
        viewM = camera.getViewMatrix();
    }

    Renderer::~Renderer() {
        if (window) SDL_DestroyWindow(window);
        SDL_Quit();
    }

    void Renderer::run() {
        uint64_t lastTime = SDL_GetPerformanceCounter();
        lastTitleUpdate = lastTime;
        while (running) {
            uint64_t currentTime = SDL_GetPerformanceCounter();
            float deltaTime = static_cast<float>(currentTime - lastTime)
                / static_cast<float>(SDL_GetPerformanceFrequency());
            lastTime = currentTime;
            processEvents();
            update(deltaTime);
            render();
            present();
        }
    }

    void Renderer::processEvents() {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_QUIT) running = false;
            if (event.type == SDL_KEYDOWN) {
                switch (event.key.keysym.sym) {
                    case SDLK_ESCAPE: running = false; break;
                    case SDLK_EQUALS: case SDLK_KP_PLUS: camera.speed *= 2.0f; break;   // faster
                    case SDLK_MINUS: case SDLK_KP_MINUS: camera.speed *= 0.5f; break;   // slower
                    case SDLK_m: msaa = msaa == 1 ? 4 : 1; break;                       // anti-aliasing
                    case SDLK_n: mipmaps = !mipmaps; break;                              // mipmapping
                    case SDLK_p: {                                                         // print camera
                        Vec3 p = (camera.pos - sourceOffset) * (1.0f / sourceScale) + sourceCenter;
                        std::printf("--start %.0f,%.0f,%.0f --yaw %.0f --pitch %.0f\n",
                            p.x, p.y, p.z, camera.yaw, camera.pitch);
                        std::fflush(stdout);
                        break;
                    }
                    default: break;
                }
            }

            if (event.type == SDL_MOUSEMOTION) {
                camera.yaw += camera.sensitivity * event.motion.xrel;
                camera.pitch -= camera.sensitivity * event.motion.yrel;
                if (camera.pitch > 89.0f) camera.pitch = 89.0f;
                if (camera.pitch < -89.0f) camera.pitch = -89.0f;
                camera.updateCameraVectors();
            }
        }
    }

    void Renderer::update(float dt) {
        const Uint8* keys = SDL_GetKeyboardState(nullptr);
        Vec3 inputDir = {0, 0, 0};
        if (keys[SDL_SCANCODE_W]) inputDir.z += 1.0f;
        if (keys[SDL_SCANCODE_S]) inputDir.z -= 1.0f;
        if (keys[SDL_SCANCODE_D]) inputDir.x += 1.0f;
        if (keys[SDL_SCANCODE_A]) inputDir.x -= 1.0f;
        if (keys[SDL_SCANCODE_SPACE]) inputDir.y += 1.0f;
        if (keys[SDL_SCANCODE_LSHIFT]) inputDir.y -= 1.0f;

        float lenSq = dot(inputDir, inputDir);
        if (lenSq > 0.0f) inputDir = inputDir * (1.0f / std::sqrt(lenSq));

        Vec3 walkForward = normalize(Vec3{camera.front.x, 0.0f, camera.front.z});
        camera.pos = camera.pos + walkForward * inputDir.z * camera.speed * dt;
        camera.pos = camera.pos + camera.right * inputDir.x * camera.speed * dt;
        camera.pos.y += inputDir.y * camera.speed * dt;

        viewM = camera.getViewMatrix();
    }

    void Renderer::render() {
        FrameParams params;
        params.setTransforms(modelM, viewM, projM);
        params.nearPlane = camera.nearPlane;
        params.farPlane = camera.farPlane;
        params.shading = shading;
        params.textures = textures;
        params.background = 0xFF96B9DCu;
        // Sky gradient behind the scene: pale horizon (what you see through windows) to light blue.
        const float tanHalf = std::tan(toRadians(camera.fov) * 0.5f);
        params.sky.enabled = 1;
        params.sky.forward = camera.front;
        params.sky.rayDx = camera.right * (tanHalf * camera.aspectRatio);
        params.sky.rayDy = camera.up * tanHalf;
        params.sky.horizon = {0.93f, 0.92f, 0.88f};
        params.sky.zenith = {0.52f, 0.70f, 0.90f};
        params.msaa = msaa;
        params.mipmaps = mipmaps;

        FrameStats stats;
        backend->render(*mesh, params, framebuffer, stats);

        accumulatedMs += stats.totalMs;
        ++accumulatedFrames;
        uint64_t now = SDL_GetPerformanceCounter();
        if (now - lastTitleUpdate > SDL_GetPerformanceFrequency() / 2) {
            char title[256];
            std::snprintf(title, sizeof(title),
                "Software Rasterizer - %s x%d - %.2f ms/frame - MSAA %dx (M) - mipmaps %s (N) - speed %g (=/-)",
                backend->name().c_str(), backend->threads(), accumulatedMs / accumulatedFrames, msaa,
                mipmaps ? "on" : "off", camera.speed);
            SDL_SetWindowTitle(window, title);
            accumulatedMs = 0.0;
            accumulatedFrames = 0;
            lastTitleUpdate = now;
        }
    }

    void Renderer::present() {
        // The window surface may have row padding, so copy row by row.
        if (SDL_MUSTLOCK(surface)) SDL_LockSurface(surface);
        auto* dst = static_cast<uint8_t*>(surface->pixels);
        for (int y = 0; y < height; ++y) {
            std::memcpy(dst + static_cast<size_t>(y) * surface->pitch,
                framebuffer.color.data() + static_cast<size_t>(y) * width,
                static_cast<size_t>(width) * sizeof(uint32_t));
        }
        if (SDL_MUSTLOCK(surface)) SDL_UnlockSurface(surface);
        SDL_UpdateWindowSurface(window);
    }
}
