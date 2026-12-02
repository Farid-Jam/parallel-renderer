#include "my_renderer/mesh.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_PNM
#define STBI_ONLY_TGA
#define STBI_ONLY_BMP
#include "stb_image.h"

namespace my_renderer {
    bool Texture::load(const std::string& path, Texture& out) {
        int w = 0, h = 0, channels = 0;
        unsigned char* data = stbi_load(path.c_str(), &w, &h, &channels, 4);
        if (!data) return false;
        out.width = w;
        out.height = h;
        out.texels.resize(static_cast<size_t>(w) * h);
        out.hasAlpha = channels == 2 || channels == 4;
        for (size_t i = 0; i < out.texels.size(); ++i) {
            out.texels[i] = (static_cast<uint32_t>(data[4 * i + 3]) << 24)
                | (static_cast<uint32_t>(data[4 * i]) << 16)
                | (static_cast<uint32_t>(data[4 * i + 1]) << 8)
                | static_cast<uint32_t>(data[4 * i + 2]);
        }
        stbi_image_free(data);
        return true;
    }
}
