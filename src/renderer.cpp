#include "my_renderer/renderer.h"
#include "my_renderer/linalg.h"
#include "my_renderer/transformations.h"
#include "my_renderer/geometry.h"
#include "my_renderer/camera.h"
#include "my_renderer/rasterizer.h"
#include "my_renderer/mesh.h"
#include <SDL.h>
#include <stdexcept>
#include <cstdint>
#include <memory>
#include <thread>

auto data = my_renderer::MeshData::fromOBJ("../assets/models/erato/erato.obj");
my_renderer::Mesh mesh(data);

void my_renderer::Renderer::run() {
    transformedVertices.resize(mesh.data->vertices.size());
    uint64_t lastTime = SDL_GetPerformanceCounter();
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

my_renderer::Renderer::Renderer(float WINDOW_W, float WINDOW_H) : 
    width(static_cast<int>(WINDOW_W)), height(static_cast<int>(WINDOW_H)) {

    if (SDL_Init(SDL_INIT_VIDEO) < 0)
        throw std::runtime_error(SDL_GetError());

    window = SDL_CreateWindow("Software Rasterizer", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        width, height, SDL_WINDOW_SHOWN);
    if (!window) throw std::runtime_error(SDL_GetError());
    
    surface = SDL_GetWindowSurface(window);
    if (!surface) throw std::runtime_error(SDL_GetError());

    SDL_SetRelativeMouseMode(SDL_TRUE);
    camera.aspectRatio = WINDOW_W / WINDOW_H;
    projM = my_renderer::project(camera.fov, camera.farPlane, camera.nearPlane, camera.aspectRatio);
    rasterizer = std::make_unique<Rasterizer>(reinterpret_cast<uint32_t*>(surface->pixels), width, height);
    
    rasterizer->initializeTiles(2, 2);
    
    numThreads = std::thread::hardware_concurrency();
    if (numThreads == 0) numThreads = 4; 
}

my_renderer::Renderer::~Renderer() {
    if (window) SDL_DestroyWindow(window);
    SDL_Quit();
}

void my_renderer::Renderer::processEvents() {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        if (event.type == SDL_QUIT) {
            running = false;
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

void my_renderer::Renderer::update(float dt) {
    const Uint8* keyboardState = SDL_GetKeyboardState(NULL);
    my_renderer::Vec3 inputDir = {0, 0, 0};

    if (keyboardState[SDL_SCANCODE_W]) inputDir.z += 1.0f;
    if (keyboardState[SDL_SCANCODE_S]) inputDir.z -= 1.0f;
    if (keyboardState[SDL_SCANCODE_D]) inputDir.x += 1.0f;
    if (keyboardState[SDL_SCANCODE_A]) inputDir.x -= 1.0f;
    if (keyboardState[SDL_SCANCODE_SPACE]) inputDir.y += 1.0f;
    if (keyboardState[SDL_SCANCODE_LSHIFT]) inputDir.y -= 1.0f;

    float lenSq = inputDir.x * inputDir.x + inputDir.y * inputDir.y + inputDir.z * inputDir.z;

    if (lenSq > 0.0f) {
        float invLen = 1.0f / sqrtf(lenSq);
        inputDir.x *= invLen;
        inputDir.y *= invLen;
        inputDir.z *= invLen;
    }
    
    my_renderer::Vec3 walkForward = normalize(Vec3{camera.front.x, 0.0f, camera.front.z});

    camera.pos = camera.pos + walkForward * inputDir.z * camera.speed * dt;
    camera.pos = camera.pos + camera.right * inputDir.x * camera.speed * dt;
    camera.pos.y += inputDir.y * camera.speed * dt;

    viewM = camera.getViewMatrix();
}

void my_renderer::Renderer::renderTile(int tileIndex, uint32_t colour) {
    const auto& tile = rasterizer->tiles[tileIndex];
    const auto& indices = mesh.data->indices;

    for (int i = 0; i < indices.size(); i += 3) {
        const auto& v1_clip = transformedVertices[indices[i]];
        const auto& v2_clip = transformedVertices[indices[i + 1]];
        const auto& v3_clip = transformedVertices[indices[i + 2]];

        rasterizer->drawTriangleToTile(v1_clip, v2_clip, v3_clip, colour, 
            camera.nearPlane, camera.farPlane, tile);
    }
}

void my_renderer::Renderer::render() {
    rasterizer->clear();
    uint32_t colour = SDL_MapRGBA(surface->format, 255, 255, 255, 255);
    modelM = my_renderer::translate(0, -5, -20);
    mvp = projM * viewM * modelM;

    const auto& vertices = mesh.data->vertices;

    for (int i = 0; i < vertices.size(); ++i) {
        transformedVertices[i] = mvp * my_renderer::Vec4{vertices[i].position, 1.0};
    }

    workerThreads.clear();
    workerThreads.reserve(rasterizer->tiles.size());

    for (int i = 0; i < rasterizer->tiles.size(); ++i) {
        workerThreads.emplace_back(&Renderer::renderTile, this, i, colour);
    }

    for (auto& thread : workerThreads) {
        thread.join();
    }
}

void my_renderer::Renderer::present() {
    SDL_UpdateWindowSurface(window);
}