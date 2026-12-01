// Interactive viewer. WASD / Space / Shift to move, mouse to look, Esc to quit.
//
//   ./rasterizer [--backend NAME] [--threads N] [--tile-size N] [--schedule static|dynamic] [--model PATH]
//                [--shading flat|smooth] [--textures on|off]

#include "my_renderer/backend.h"
#include "my_renderer/renderer.h"
#include "my_renderer/scene.h"
#include "my_renderer/transformations.h"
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
            else if (a == "--schedule") {
                std::string m = argv[++i];
                if (m == "static") cfg.schedule = my_renderer::Schedule::Static;
                else if (m == "dynamic") cfg.schedule = my_renderer::Schedule::Dynamic;
                else throw std::invalid_argument("--schedule expects static or dynamic");
            }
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

        // buildScene centres the model and scales it to a unit bounding sphere, so any
        // OBJ appears at the same size regardless of the units it was modelled in.
        my_renderer::SceneSpec spec;
        spec.model = modelPath;
        auto mesh = std::make_shared<my_renderer::MeshData>(std::move(my_renderer::buildScene(spec).mesh));

        // Radius 10 world units, 16 units in front of the starting camera: fits the
        // 90-degree field of view and stays inside the far plane.
        const my_renderer::Mat4 model = my_renderer::translate(0.0f, 0.0f, -16.0f) * my_renderer::scale(10.0f, 10.0f, 10.0f);

        my_renderer::Renderer app(WINDOW_W, WINDOW_H, mesh, my_renderer::makeBackend(backendName, cfg),
            model, shading, textures);
        app.run();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
