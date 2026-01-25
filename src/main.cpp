#include "my_renderer/renderer.h"
#include <SDL.h>
#include <iostream>
#include <cmath>
#include <iostream>
#include <string>

constexpr float WINDOW_W = 1280;
constexpr float WINDOW_H = 720;

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--version") {
        std::cout << "v1.0\n";
        return 0;
    }
    
    try {
        my_renderer::Renderer app(WINDOW_W, WINDOW_H);
        app.run();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}
