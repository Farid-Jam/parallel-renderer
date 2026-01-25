#pragma once

#include "my_renderer/linalg.h"
#include <cstdint>
#include <vector>

namespace my_renderer {
    struct Tile {
        int minX, maxX;
        int minY, maxY;
    };

    class Rasterizer {
        public:
            Rasterizer(uint32_t* buffer, int w, int h);
            void clear();
            void drawTriangle(my_renderer::Vec4 v1, my_renderer::Vec4 v2, my_renderer::Vec4 v3,
                uint32_t colour, float nearPlane, float farPlane);
            void drawTriangleToTile(my_renderer::Vec4 v1, my_renderer::Vec4 v2, my_renderer::Vec4 v3,
                uint32_t colour, float nearPlane, float farPlane, const Tile& tile);

            std::vector<Tile> tiles;
            void initializeTiles(int numTilesX, int numTilesY);

        private:
            uint32_t* pixelBuffer;
            std::vector<float> zBuffer;
            int width, height;
            
            void screenSpace(const my_renderer::Vec4& ndc, float& outX, float& outY);
            bool isBackFaceCulling(const my_renderer::Vec4& v1, const my_renderer::Vec4& v2, 
                const my_renderer::Vec4& v3);
            void fillTriangle(const my_renderer::Vec4& v1, const my_renderer::Vec4& v2, 
                const my_renderer::Vec4& v3, uint32_t colour);
            void fillTriangleClipped(const my_renderer::Vec4& v1, const my_renderer::Vec4& v2, 
                const my_renderer::Vec4& v3, uint32_t colour, const Tile& tile);
            bool triangleOverlapsTile(float x1, float y1, float x2, float y2, 
                float x3, float y3, const Tile& tile);
    };
}