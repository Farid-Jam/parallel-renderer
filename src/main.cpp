#include "my_renderer/renderer.h"
#include <SDL.h>
#include <iostream>
#include <cmath>

constexpr float WINDOW_W = 1280;
constexpr float WINDOW_H = 720;

int main() {
    try {
        my_renderer::Renderer app(WINDOW_W, WINDOW_H);
        app.run();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}