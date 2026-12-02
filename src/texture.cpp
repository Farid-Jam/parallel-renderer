#include "my_renderer/mesh.h"
#include <algorithm>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_PNM
#define STBI_ONLY_TGA
#define STBI_ONLY_BMP
#include "stb_image.h"

namespace my_renderer {
    void Texture::buildMipmaps() {
        levels.clear();
        texels.resize(static_cast<size_t>(width) * height);   // drop any previous chain
        levels.push_back({width, height, 0});
        while ((levels.back().width > 1 || levels.back().height > 1)
               && static_cast<int>(levels.size()) < TextureView::kMaxLevels) {
            const Level src = levels.back();
            Level dst{std::max(1, src.width / 2), std::max(1, src.height / 2), static_cast<uint32_t>(texels.size())};
            texels.resize(texels.size() + static_cast<size_t>(dst.width) * dst.height);
            const uint32_t* in = texels.data() + src.offset;
            uint32_t* out = texels.data() + dst.offset;
            for (int y = 0; y < dst.height; ++y) {
                const int y0 = std::min(2 * y, src.height - 1), y1 = std::min(2 * y + 1, src.height - 1);
                for (int x = 0; x < dst.width; ++x) {
                    const int x0 = std::min(2 * x, src.width - 1), x1 = std::min(2 * x + 1, src.width - 1);
                    const uint32_t c[4] = {in[y0 * src.width + x0], in[y0 * src.width + x1],
                                           in[y1 * src.width + x0], in[y1 * src.width + x1]};
                    uint32_t result = 0;
                    for (int shift = 0; shift < 32; shift += 8) {
                        uint32_t sum = 2;   // round to nearest
                        for (uint32_t t : c) sum += (t >> shift) & 0xFF;
                        result |= (sum >> 2) << shift;
                    }
                    out[y * dst.width + x] = result;
                }
            }
            levels.push_back(dst);
        }
    }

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
        out.buildMipmaps();
        return true;
    }
}
