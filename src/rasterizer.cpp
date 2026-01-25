#include "my_renderer/rasterizer.h"
#include "my_renderer/geometry.h"
#include <cstdint>
#include <cmath>
#include <algorithm>

struct DirectionalLight {
    my_renderer::Vec3 direction;  
    uint32_t          color;    
    float             intensity;   
};

static constexpr float AMBIENT = 0.15f;

uint32_t mulColor(uint32_t c, float f) {
    uint8_t r = (uint8_t)(((c >> 16) & 0xFF) * f);
    uint8_t g = (uint8_t)(((c >>  8) & 0xFF) * f);
    uint8_t b = (uint8_t)(((c >>  0) & 0xFF) * f);
    return (r << 16) | (g << 8) | b | (c & 0xFF000000); 
}

float computeFaceLighting(const my_renderer::Vec4& va, const my_renderer::Vec4& vb, const my_renderer::Vec4& vc,
    const my_renderer::Vec3& lightDir) {
    my_renderer::Vec3 e1 = { vb.x - va.x, vb.y - va.y, vb.z - va.z };
    my_renderer::Vec3 e2 = { vc.x - va.x, vc.y - va.y, vc.z - va.z };

    my_renderer::Vec3 normal = {
        e1.y * e2.z - e1.z * e2.y,
        e1.z * e2.x - e1.x * e2.z,
        e1.x * e2.y - e1.y * e2.x
    };

    float len = std::sqrt(normal.x*normal.x + normal.y*normal.y + normal.z*normal.z);
    if (len < 1e-6f) return AMBIENT; 

    normal.x /= len; normal.y /= len; normal.z /= len;

    float NdotL = normal.x * lightDir.x +
                  normal.y * lightDir.y +
                  normal.z * lightDir.z;

    return AMBIENT + (1.0f - AMBIENT) * std::max(0.0f, NdotL);
}

my_renderer::Rasterizer::Rasterizer(uint32_t* buffer, int w, int h) : pixelBuffer(buffer), width(w), height(h) {
    zBuffer.resize(width * height);
}

void my_renderer::Rasterizer::screenSpace(const my_renderer::Vec4& ndc, float& outX, float& outY) {
    outX = (ndc.x + 1.0f) * 0.5f * width;
    outY = (-ndc.y + 1.0f) * 0.5f * height;
}

void my_renderer::Rasterizer::clear() {
    uint32_t colour = 0x00000000;
    int totalPixels = width * height;
    for (int i = 0; i < totalPixels; ++i) {
        pixelBuffer[i] = colour;
        zBuffer[i] = 0.0f;
    }
}

bool my_renderer::Rasterizer::isBackFaceCulling(const my_renderer::Vec4& v1, const my_renderer::Vec4& v2, 
    const my_renderer::Vec4& v3) {
    float x1 = v1.x, y1 = v1.y;
    float x2 = v2.x, y2 = v2.y;
    float x3 = v3.x, y3 = v3.y;

    float area = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1);

    return area <= 0.0f;
}

float edgeFunction(const my_renderer::Vec2& a, const my_renderer::Vec2& b, const my_renderer::Vec2& c) {
    return (c.x - a.x) * (b.y - a.y) - (c.y - a.y) * (b.x - a.x);
}

void my_renderer::Rasterizer::fillTriangle(const my_renderer::Vec4& v1, const my_renderer::Vec4& v2, 
    const my_renderer::Vec4& v3, uint32_t colour) {
    float x1, y1, x2, y2, x3, y3;
    screenSpace(v1, x1, y1);
    screenSpace(v2, x2, y2);
    screenSpace(v3, x3, y3);

    float minXf = x1;
    float maxXf = x1;
    if (x2 < minXf) minXf = x2;
    if (x3 < minXf) minXf = x3;
    if (x2 > maxXf) maxXf = x2;
    if (x3 > maxXf) maxXf = x3;

    float minYf = y1;
    float maxYf = y1;
    if (y2 < minYf) minYf = y2;
    if (y3 < minYf) minYf = y3;
    if (y2 > maxYf) maxYf = y2;
    if (y3 > maxYf) maxYf = y3;

    int minX = std::max(0, (int)minXf);
    int maxX = std::min(width - 1, (static_cast<int>(maxXf)));
    int minY = std::max(0, static_cast<int>(minYf));
    int maxY = std::min(height - 1, static_cast<int>(maxYf));

    my_renderer::Vec2 p1{x1, y1}, p2{x2, y2}, p3{x3, y3};
    float area = edgeFunction(p1, p2, p3);
    if (area <= 0) return; 
    float invArea = 1.0f / area; 

    float stepX0 = p3.y - p2.y; float stepY0 = p2.x - p3.x;
    float stepX1 = p1.y - p3.y; float stepY1 = p3.x - p1.x;
    float stepX2 = p2.y - p1.y; float stepY2 = p1.x - p2.x;

    my_renderer::Vec2 topLeft{minX + 0.5f, minY + 0.5f};
    float rowE0 = edgeFunction(p2, p3, topLeft);
    float rowE1 = edgeFunction(p3, p1, topLeft);
    float rowE2 = edgeFunction(p1, p2, topLeft);

    float z1 = 1.0f / v1.w; float z2 = 1.0f / v2.w; float z3 = 1.0f / v3.w;

    for (int y = minY; y <= maxY; ++y) {
        float e0 = rowE0; float e1 = rowE1; float e2 = rowE2;
        int index = y * width + minX;

        for (int x = minX; x <= maxX; ++x) {
            if ((e0 >= 0) && (e1 >= 0) && (e2 >= 0)) {
                float w0 = e0 * invArea;
                float w1 = e1 * invArea;
                float w2 = 1.0f - w0 - w1;

                float currentZ = w0 * z1 + w1 * z2 + w2 * z3;
                if (currentZ > zBuffer[index]) {
                    zBuffer[index] = currentZ;
                    pixelBuffer[index] = colour;
                }
            }
            e0 += stepX0; e1 += stepX1; e2 += stepX2;
            ++index;
        }
        rowE0 += stepY0; rowE1 += stepY1; rowE2 += stepY2;
    }
}

my_renderer::Vec3 lightDir = {0, 0, 1}; 
void my_renderer::Rasterizer::drawTriangle(my_renderer::Vec4 v1, my_renderer::Vec4 v2, 
    my_renderer::Vec4 v3, uint32_t colour, float nearPlane, float farPlane) {
    if (v1.w < nearPlane && v2.w < nearPlane && v3.w < nearPlane) return;
    if (v1.w > farPlane && v2.w > farPlane && v3.w > farPlane) return;
    if (v1.x > v1.w && v2.x > v2.w && v3.x > v3.w) return;
    if (v1.x < -v1.w && v2.x < -v2.w && v3.x < -v3.w) return;
    if (v1.y > v1.w && v2.y > v2.w && v3.y > v3.w) return;
    if (v1.y < -v1.w && v2.y < -v2.w && v3.y < -v3.w) return;
    if (v1.w >= nearPlane && v2.w >= nearPlane && v3.w >= nearPlane) {
        my_renderer::Vec4 n1 = perspectiveDivide(v1);
        my_renderer::Vec4 n2 = perspectiveDivide(v2);
        my_renderer::Vec4 n3 = perspectiveDivide(v3);

        if (isBackFaceCulling(n1, n2, n3)) return;

        float lighting = computeFaceLighting(v1, v2, v3, lightDir);  
        uint32_t litColour = mulColor(colour, lighting);

        fillTriangle(n1, n2, n3, litColour);
    }
}

void my_renderer::Rasterizer::initializeTiles(int numTilesX, int numTilesY) {
    tiles.clear();
    
    int tileWidth = (width + numTilesX - 1) / numTilesX;
    int tileHeight = (height + numTilesY - 1) / numTilesY;
    
    for (int ty = 0; ty < numTilesY; ++ty) {
        for (int tx = 0; tx < numTilesX; ++tx) {
            Tile tile;
            tile.minX = tx * tileWidth;
            tile.maxX = std::min((tx + 1) * tileWidth, width - 1);
            tile.minY = ty * tileHeight;
            tile.maxY = std::min((ty + 1) * tileHeight, height - 1);
            tiles.push_back(tile);
        }
    }
}

bool my_renderer::Rasterizer::triangleOverlapsTile(float x1, float y1, float x2, float y2, 
    float x3, float y3, const Tile& tile) {

    float minXf = x1;
    if (x2 < minXf) minXf = x2;
    if (x3 < minXf) minXf = x3;
    
    float maxXf = x1;
    if (x2 > maxXf) maxXf = x2;
    if (x3 > maxXf) maxXf = x3;
    
    float minYf = y1;
    if (y2 < minYf) minYf = y2;
    if (y3 < minYf) minYf = y3;
    
    float maxYf = y1;
    if (y2 > maxYf) maxYf = y2;
    if (y3 > maxYf) maxYf = y3;
    
    if (maxXf < tile.minX || minXf > tile.maxX) return false;
    if (maxYf < tile.minY || minYf > tile.maxY) return false;
    
    return true;
}

void my_renderer::Rasterizer::fillTriangleClipped(const my_renderer::Vec4& v1, const my_renderer::Vec4& v2, 
    const my_renderer::Vec4& v3, uint32_t colour, const Tile& tile) {
    float x1, y1, x2, y2, x3, y3;
    screenSpace(v1, x1, y1);
    screenSpace(v2, x2, y2);
    screenSpace(v3, x3, y3);

    float minXf = x1;
    float maxXf = x1;
    if (x2 < minXf) minXf = x2;
    if (x3 < minXf) minXf = x3;
    if (x2 > maxXf) maxXf = x2;
    if (x3 > maxXf) maxXf = x3;

    float minYf = y1;
    float maxYf = y1;
    if (y2 < minYf) minYf = y2;
    if (y3 < minYf) minYf = y3;
    if (y2 > maxYf) maxYf = y2;
    if (y3 > maxYf) maxYf = y3;

    int minX = std::max(tile.minX, static_cast<int>(minXf));
    int maxX = std::min(tile.maxX, static_cast<int>(maxXf));
    int minY = std::max(tile.minY, static_cast<int>(minYf));
    int maxY = std::min(tile.maxY, static_cast<int>(maxYf));

    if (minX > maxX || minY > maxY) return;

    my_renderer::Vec2 p1{x1, y1}, p2{x2, y2}, p3{x3, y3};
    float area = edgeFunction(p1, p2, p3);
    if (area <= 0) return; 
    float invArea = 1.0f / area; 

    float stepX0 = p3.y - p2.y; float stepY0 = p2.x - p3.x;
    float stepX1 = p1.y - p3.y; float stepY1 = p3.x - p1.x;
    float stepX2 = p2.y - p1.y; float stepY2 = p1.x - p2.x;

    my_renderer::Vec2 topLeft{minX + 0.5f, minY + 0.5f};
    float rowE0 = edgeFunction(p2, p3, topLeft);
    float rowE1 = edgeFunction(p3, p1, topLeft);
    float rowE2 = edgeFunction(p1, p2, topLeft);

    float z1 = 1.0f / v1.w; float z2 = 1.0f / v2.w; float z3 = 1.0f / v3.w;

    for (int y = minY; y <= maxY; ++y) {
        float e0 = rowE0; float e1 = rowE1; float e2 = rowE2;
        int index = y * width + minX;

        for (int x = minX; x <= maxX; ++x) {
            if ((e0 >= 0) && (e1 >= 0) && (e2 >= 0)) {
                float w0 = e0 * invArea;
                float w1 = e1 * invArea;
                float w2 = 1.0f - w0 - w1;

                float currentZ = w0 * z1 + w1 * z2 + w2 * z3;
                if (currentZ > zBuffer[index]) {
                    zBuffer[index] = currentZ;
                    pixelBuffer[index] = colour;
                }
            }
            e0 += stepX0; e1 += stepX1; e2 += stepX2;
            ++index;
        }
        rowE0 += stepY0; rowE1 += stepY1; rowE2 += stepY2;
    }
}

void my_renderer::Rasterizer::drawTriangleToTile(my_renderer::Vec4 v1, my_renderer::Vec4 v2, 
    my_renderer::Vec4 v3, uint32_t colour, float nearPlane, float farPlane, const Tile& tile) {
    
    if (v1.w < nearPlane && v2.w < nearPlane && v3.w < nearPlane) return;
    if (v1.w > farPlane && v2.w > farPlane && v3.w > farPlane) return;
    if (v1.x > v1.w && v2.x > v2.w && v3.x > v3.w) return;
    if (v1.x < -v1.w && v2.x < -v2.w && v3.x < -v3.w) return;
    if (v1.y > v1.w && v2.y > v2.w && v3.y > v3.w) return;
    if (v1.y < -v1.w && v2.y < -v2.w && v3.y < -v3.w) return;
    
    if (v1.w >= nearPlane && v2.w >= nearPlane && v3.w >= nearPlane) {
        my_renderer::Vec4 n1 = perspectiveDivide(v1);
        my_renderer::Vec4 n2 = perspectiveDivide(v2);
        my_renderer::Vec4 n3 = perspectiveDivide(v3);

        if (isBackFaceCulling(n1, n2, n3)) return;

        float x1, y1, x2, y2, x3, y3;
        screenSpace(n1, x1, y1);
        screenSpace(n2, x2, y2);
        screenSpace(n3, x3, y3);

        if (!triangleOverlapsTile(x1, y1, x2, y2, x3, y3, tile)) return;

        float lighting = computeFaceLighting(v1, v2, v3, lightDir);
        uint32_t litColour = mulColor(colour, lighting);

        fillTriangleClipped(n1, n2, n3, litColour, tile);
    }
}