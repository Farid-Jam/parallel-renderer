#include "my_renderer/mesh.h"
#include "my_renderer/geometry.h"
#include <string>
#include <fstream>
#include <memory>
#include <map>
#include <vector>
#include <tuple>
#include <cctype>
#include <cstdlib>

std::shared_ptr<my_renderer::MeshData> my_renderer::MeshData::fromOBJ(const std::string& path) {
    auto meshData = std::make_shared<my_renderer::MeshData>();
    
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return nullptr; 

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(size);
    file.read(buffer.data(), size);

    std::vector<my_renderer::Vec3> temp_positions;
    std::vector<my_renderer::Vec2> temp_uvs;
    std::vector<my_renderer::Vec3> temp_normals;
    
    std::map<std::tuple<int, int, int>, uint32_t> uniqueVertices;

    const char* ptr = buffer.data();
    const char* end = ptr + size;

    while (ptr < end) {
        while (ptr < end && std::isspace((unsigned char)*ptr)) ptr++;
        if (ptr >= end) break;

        if (ptr[0] == 'v' && ptr[1] == ' ') {
            ptr += 2;
            char* next;
            float x = std::strtof(ptr, &next); ptr = next;
            float y = std::strtof(ptr, &next); ptr = next;
            float z = std::strtof(ptr, &next); ptr = next;
            temp_positions.push_back({x, y, z});
        } 
        else if (ptr[0] == 'v' && ptr[1] == 't') {
            ptr += 2;
            char* next;
            float u = std::strtof(ptr, &next); ptr = next;
            float v = std::strtof(ptr, &next); ptr = next;
            temp_uvs.push_back({u, v});
        }
        else if (ptr[0] == 'v' && ptr[1] == 'n') {
            ptr += 2;
            char* next;
            float x = std::strtof(ptr, &next); ptr = next;
            float y = std::strtof(ptr, &next); ptr = next;
            float z = std::strtof(ptr, &next); ptr = next;
            temp_normals.push_back({x, y, z});
        }
        else if (ptr[0] == 'f' && ptr[1] == ' ') {
            ptr += 2;
            std::vector<uint32_t> faceIndices;

            while (ptr < end && !(*ptr == '\n' || *ptr == '\r')) {
                while (ptr < end && std::isspace((unsigned char)*ptr) && *ptr != '\n') ptr++;
                if (ptr >= end || *ptr == '\n' || *ptr == '\r') break;

                char* next;
                long long v_raw = std::strtoll(ptr, &next, 10);
                ptr = next;

                int v_idx = (v_raw < 0) ? (int)(temp_positions.size() + v_raw) : (int)(v_raw - 1);
                int uv_idx = -1;
                int vn_idx = -1;

                if (ptr < end && *ptr == '/') { 
                    ptr++;
                    if (*ptr != '/') { 
                        long long uv_raw = std::strtoll(ptr, &next, 10);
                        ptr = next;
                        uv_idx = (uv_raw < 0) ? (int)(temp_uvs.size() + uv_raw) : (int)(uv_raw - 1);
                    }
                    if (ptr < end && *ptr == '/') {
                        ptr++;
                        long long vn_raw = std::strtoll(ptr, &next, 10);
                        ptr = next;
                        vn_idx = (vn_raw < 0) ? (int)(temp_normals.size() + vn_raw) : (int)(vn_raw - 1);
                    }
                }

                std::tuple<int, int, int> lookup = {v_idx, uv_idx, vn_idx};
                if (uniqueVertices.find(lookup) == uniqueVertices.end()) {
                    my_renderer::Vertex newV;
                    newV.position = temp_positions[v_idx];
                    if (uv_idx >= 0 && uv_idx < (int)temp_uvs.size()) {
                        newV.texCoord = temp_uvs[uv_idx];
                    }
                    if (vn_idx >= 0 && vn_idx < (int)temp_normals.size()) {
                        newV.normal = temp_normals[vn_idx];
                    }
                    uniqueVertices[lookup] = (uint32_t)meshData->vertices.size();
                    meshData->vertices.push_back(newV);
                }
                
                faceIndices.push_back(uniqueVertices[lookup]);
                while(ptr < end && !std::isspace((unsigned char)*ptr)) ptr++; 
            }

            for (size_t i = 1; i + 1 < faceIndices.size(); ++i) {
                meshData->indices.push_back(faceIndices[0]);
                meshData->indices.push_back(faceIndices[i]);
                meshData->indices.push_back(faceIndices[i+1]);
            }
        }

        while (ptr < end && *ptr != '\n') ptr++;
        if (ptr < end) ptr++;
    }

    return meshData;
}