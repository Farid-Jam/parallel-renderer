#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace my_renderer {
    // Binary PPM (P6) I/O for 0xAARRGGBB pixel buffers. Alpha is dropped on write.
    bool writePPM(const std::string& path, const uint32_t* pixels, int width, int height);
    bool readPPM(const std::string& path, std::vector<uint32_t>& pixels, int& width, int& height);
}
