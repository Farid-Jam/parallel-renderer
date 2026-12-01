#include "my_renderer/image.h"
#include <cctype>
#include <fstream>

namespace my_renderer {
    bool writePPM(const std::string& path, const uint32_t* pixels, int width, int height) {
        std::ofstream out(path, std::ios::binary);
        if (!out) return false;
        out << "P6\n" << width << " " << height << "\n255\n";
        std::vector<unsigned char> row(static_cast<size_t>(width) * 3);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                uint32_t c = pixels[static_cast<size_t>(y) * width + x];
                row[3 * x + 0] = (c >> 16) & 0xFF;
                row[3 * x + 1] = (c >> 8) & 0xFF;
                row[3 * x + 2] = c & 0xFF;
            }
            out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
        }
        return static_cast<bool>(out);
    }

    namespace {
        // Reads the next whitespace-separated integer from a PPM header, skipping # comments.
        bool readHeaderInt(std::istream& in, int& value) {
            int c;
            while ((c = in.peek()) != EOF) {
                if (std::isspace(c)) { in.get(); continue; }
                if (c == '#') { std::string skip; std::getline(in, skip); continue; }
                break;
            }
            return static_cast<bool>(in >> value);
        }
    }

    bool readPPM(const std::string& path, std::vector<uint32_t>& pixels, int& width, int& height) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        std::string magic;
        in >> magic;
        int maxVal = 0;
        if (magic != "P6" || !readHeaderInt(in, width) || !readHeaderInt(in, height) || !readHeaderInt(in, maxVal))
            return false;
        if (width <= 0 || height <= 0 || maxVal != 255) return false;
        in.get();  // single whitespace after the header

        std::vector<unsigned char> data(static_cast<size_t>(width) * height * 3);
        if (!in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()))) return false;
        pixels.resize(static_cast<size_t>(width) * height);
        for (size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = 0xFF000000u | (data[3 * i] << 16) | (data[3 * i + 1] << 8) | data[3 * i + 2];
        }
        return true;
    }
}
