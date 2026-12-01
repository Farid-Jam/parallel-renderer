// Interactive viewer. WASD / Space / Shift to move, mouse to look, Esc to quit.
//
//   ./rasterizer [--backend NAME] [--threads N] [--tile-size N] [--model PATH]
//                [--shading flat|smooth] [--textures on|off]

#include "my_renderer/backend.h"
#include "my_renderer/renderer.h"
#include "my_renderer/scene.h"
#include <SDL.h>
#include <algorithm>
#include <iostream>
#include <string>
#include <thread>

constexpr int WINDOW_W = 1280;
constexpr int WINDOW_H = 720;

int main(int argc, char** argv) {
    std::string backendName = "seq";
    std::string modelPath = my_renderer::defaultModelPath();
    my_renderer::BackendConfig cfg;
    my_renderer::Shading shading = my_renderer::Shading::Smooth;
    bool textures = true;
    cfg.threads = std::max(1u, std::thread::hardware_concurrency());

    try {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--version") { std::cout << "v2.0\n"; return 0; }
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            if (a == "--backend") backendName = argv[++i];
            else if (a == "--threads") cfg.threads = std::stoi(argv[++i]);
            else if (a == "--tile-size") cfg.tileSize = std::stoi(argv[++i]);
            else if (a == "--model") modelPath = argv[++i];
            else if (a == "--shading") {
                std::string m = argv[++i];
                if (m == "flat") shading = my_renderer::Shading::Flat;
                else if (m == "smooth") shading = my_renderer::Shading::Smooth;
                else throw std::invalid_argument("--shading expects flat or smooth");
            }
            else if (a == "--textures") {
                std::string m = argv[++i];
                if (m == "on") textures = true;
                else if (m == "off") textures = false;
                else throw std::invalid_argument("--textures expects on or off");
            }
            else throw std::invalid_argument("unknown option " + a);
        }

        auto mesh = my_renderer::MeshData::fromOBJ(modelPath);
        if (!mesh) throw std::runtime_error("could not load model: " + modelPath);

        my_renderer::Renderer app(WINDOW_W, WINDOW_H, mesh, my_renderer::makeBackend(backendName, cfg),
            shading, textures);
        app.run();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
