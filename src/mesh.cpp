#include "my_renderer/mesh.h"
#include "my_renderer/geometry.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace my_renderer {
    namespace {
        std::string directoryOf(const std::string& path) {
            auto slash = path.find_last_of("/\\");
            return slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
        }

        std::string trim(const std::string& s) {
            size_t a = 0, b = s.size();
            while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
            while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
            return s.substr(a, b - a);
        }

        // Rest of the current line after `ptr`, trimmed; advances nothing.
        std::string restOfLine(const char* ptr, const char* end) {
            const char* e = ptr;
            while (e < end && *e != '\n' && *e != '\r') ++e;
            return trim(std::string(ptr, e));
        }

        std::string lower(std::string s) {
            for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return s;
        }

        // Resolves a path written in a model file: accepts Windows separators, and if
        // the exact path doesn't exist, matches each component case-insensitively
        // (files exported on Windows often differ in case, which matters on Linux).
        std::string resolvePath(const std::string& dir, std::string rel) {
            namespace fs = std::filesystem;
            for (char& c : rel) if (c == '\\') c = '/';
            fs::path exact = fs::path(dir) / rel;
            std::error_code ec;
            if (fs::exists(exact, ec)) return exact.string();

            fs::path current = dir.empty() ? fs::path(".") : fs::path(dir);
            for (const auto& part : fs::path(rel)) {
                const std::string name = part.string();
                if (name.empty() || name == ".") continue;
                if (name == "..") { current /= name; continue; }
                fs::path next = current / name;
                if (!fs::exists(next, ec)) {
                    const std::string wanted = lower(name);
                    bool matched = false;
                    for (const auto& entry : fs::directory_iterator(current, ec)) {
                        if (lower(entry.path().filename().string()) == wanted) { next = entry.path(); matched = true; break; }
                    }
                    if (!matched) return exact.string();   // let the caller report the original path
                }
                current = next;
            }
            return current.string();
        }

        // File name of a map_* statement: everything after the options, which may contain spaces.
        std::string textureFileName(const std::string& args) {
            static const std::unordered_map<std::string, int> optionArgs = {
                {"-blendu", 1}, {"-blendv", 1}, {"-bm", 1}, {"-boost", 1}, {"-cc", 1}, {"-clamp", 1},
                {"-imfchan", 1}, {"-mm", 2}, {"-o", 3}, {"-s", 3}, {"-t", 3}, {"-texres", 1},
            };
            std::istringstream ss(args);
            std::string token;
            std::streampos fileStart = 0;
            while (ss >> std::ws, fileStart = ss.tellg(), ss >> token) {
                auto opt = optionArgs.find(token);
                if (opt == optionArgs.end()) break;
                // Options take up to N numeric arguments.
                for (int i = 0; i < opt->second; ++i) {
                    std::streampos before = ss.tellg();
                    std::string value;
                    if (!(ss >> value)) break;
                    char* end = nullptr;
                    std::strtod(value.c_str(), &end);
                    if (end == value.c_str()) { ss.clear(); ss.seekg(before); break; }   // not a number: file name
                }
            }
            if (fileStart < 0) return "";
            return trim(args.substr(static_cast<size_t>(fileStart)));
        }

        // Parses newmtl / Kd / Ke / map_Kd / map_Ke / map_d from a .mtl file into `mesh`, registering names in `byName`.
        void loadMTL(const std::string& path, MeshData& mesh, std::unordered_map<std::string, int>& byName) {
            std::ifstream in(path);
            if (!in) {
                std::fprintf(stderr, "warning: could not open material library %s\n", path.c_str());
                return;
            }
            const std::string dir = directoryOf(path);
            std::unordered_map<std::string, int> textureByPath;
            Material* current = nullptr;

            // Loads each image once; returns its index in mesh.textures, or -1 on failure.
            auto loadTexture = [&](const std::string& full) -> int {
                auto found = textureByPath.find(full);
                if (found != textureByPath.end()) return found->second;
                Texture tex;
                int index = -1;
                if (Texture::load(full, tex)) {
                    index = static_cast<int>(mesh.textures.size());
                    mesh.textures.push_back(std::move(tex));
                } else {
                    std::fprintf(stderr, "warning: could not load texture %s\n", full.c_str());
                }
                textureByPath[full] = index;
                return index;
            };
            std::string line;
            while (std::getline(in, line)) {
                std::istringstream ss(line);
                std::string key;
                ss >> key;
                if (key == "newmtl") {
                    Material m;
                    m.name = trim(line.substr(line.find("newmtl") + 6));
                    byName[m.name] = static_cast<int>(mesh.materials.size());
                    mesh.materials.push_back(m);
                    current = &mesh.materials.back();
                } else if (!current) {
                    continue;
                } else if (key == "Kd") {
                    ss >> current->diffuse.x >> current->diffuse.y >> current->diffuse.z;
                } else if (key == "Ke") {
                    ss >> current->emission.x >> current->emission.y >> current->emission.z;
                } else if (key == "map_Kd" || key == "map_Ke" || key == "map_d") {
                    std::string file = textureFileName(line.substr(line.find(key) + key.size()));
                    if (file.empty()) continue;
                    int index = loadTexture(resolvePath(dir, file));
                    if (key == "map_Kd") current->texture = index;
                    else if (key == "map_Ke") current->emissionTexture = index;
                    else current->alphaTexture = index;
                }
            }
        }
    }

    void MeshData::computeVertexNormals() {
        for (auto& v : vertices) v.normal = {0.0f, 0.0f, 0.0f};
        for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            Vertex& a = vertices[indices[i]];
            Vertex& b = vertices[indices[i + 1]];
            Vertex& c = vertices[indices[i + 2]];
            // Unnormalised cross product = area-weighted face normal.
            Vec3 n = cross(b.position - a.position, c.position - a.position);
            a.normal = a.normal + n;
            b.normal = b.normal + n;
            c.normal = c.normal + n;
        }
        for (auto& v : vertices) {
            float len2 = dot(v.normal, v.normal);
            v.normal = len2 > 0.0f ? v.normal * (1.0f / std::sqrt(len2)) : Vec3{0.0f, 1.0f, 0.0f};
        }
    }

    std::shared_ptr<MeshData> MeshData::fromOBJ(const std::string& path) {
        auto meshData = std::make_shared<MeshData>();
        meshData->materials.push_back(Material{});  // index 0: default white

        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) return nullptr;

        std::streamsize size = file.tellg();
        file.seekg(0, std::ios::beg);
        std::vector<char> buffer(size);
        file.read(buffer.data(), size);

        std::vector<Vec3> temp_positions;
        std::vector<Vec2> temp_uvs;
        std::vector<Vec3> temp_normals;
        std::map<std::tuple<int, int, int>, uint32_t> uniqueVertices;
        std::unordered_map<std::string, int> materialByName;
        uint32_t currentMaterial = 0;
        bool missingNormals = false;

        const std::string dir = directoryOf(path);
        const char* ptr = buffer.data();
        const char* end = ptr + size;

        auto startsWith = [&](const char* word) {
            size_t n = std::char_traits<char>::length(word);
            return static_cast<size_t>(end - ptr) > n && std::equal(word, word + n, ptr)
                && std::isspace(static_cast<unsigned char>(ptr[n]));
        };

        while (ptr < end) {
            while (ptr < end && std::isspace((unsigned char)*ptr)) ptr++;
            if (ptr >= end) break;

            if (startsWith("v")) {
                ptr += 2;
                char* next;
                float x = std::strtof(ptr, &next); ptr = next;
                float y = std::strtof(ptr, &next); ptr = next;
                float z = std::strtof(ptr, &next); ptr = next;
                temp_positions.push_back({x, y, z});
            }
            else if (startsWith("vt")) {
                ptr += 3;
                char* next;
                float u = std::strtof(ptr, &next); ptr = next;
                float v = std::strtof(ptr, &next); ptr = next;
                temp_uvs.push_back({u, v});
            }
            else if (startsWith("vn")) {
                ptr += 3;
                char* next;
                float x = std::strtof(ptr, &next); ptr = next;
                float y = std::strtof(ptr, &next); ptr = next;
                float z = std::strtof(ptr, &next); ptr = next;
                temp_normals.push_back({x, y, z});
            }
            else if (startsWith("mtllib")) {
                loadMTL(resolvePath(dir, restOfLine(ptr + 7, end)), *meshData, materialByName);
            }
            else if (startsWith("usemtl")) {
                auto found = materialByName.find(restOfLine(ptr + 7, end));
                currentMaterial = found == materialByName.end() ? 0u : static_cast<uint32_t>(found->second);
            }
            else if (startsWith("f")) {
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
                        if (ptr < end && *ptr != '/') {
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

                    if (v_idx < 0 || v_idx >= (int)temp_positions.size()) {
                        while (ptr < end && !std::isspace((unsigned char)*ptr)) ptr++;
                        continue;  // malformed index
                    }

                    std::tuple<int, int, int> lookup = {v_idx, uv_idx, vn_idx};
                    auto found = uniqueVertices.find(lookup);
                    uint32_t index;
                    if (found == uniqueVertices.end()) {
                        Vertex newV{};
                        newV.position = temp_positions[v_idx];
                        if (uv_idx >= 0 && uv_idx < (int)temp_uvs.size()) newV.texCoord = temp_uvs[uv_idx];
                        if (vn_idx >= 0 && vn_idx < (int)temp_normals.size()) newV.normal = temp_normals[vn_idx];
                        else missingNormals = true;
                        index = (uint32_t)meshData->vertices.size();
                        uniqueVertices.emplace(lookup, index);
                        meshData->vertices.push_back(newV);
                    } else {
                        index = found->second;
                    }

                    faceIndices.push_back(index);
                    while (ptr < end && !std::isspace((unsigned char)*ptr)) ptr++;
                }

                for (size_t i = 1; i + 1 < faceIndices.size(); ++i) {
                    meshData->indices.push_back(faceIndices[0]);
                    meshData->indices.push_back(faceIndices[i]);
                    meshData->indices.push_back(faceIndices[i + 1]);
                    meshData->triangleMaterials.push_back(currentMaterial);
                }
            }

            while (ptr < end && *ptr != '\n') ptr++;
            if (ptr < end) ptr++;
        }

        if (missingNormals) {
            meshData->computeVertexNormals();
        } else if (!meshData->vertices.empty()) {
            // Some scanned models (including Erato) ship normals that don't match their
            // surfaces. Compare with geometric normals and recompute if they disagree.
            std::vector<Vec3> fileNormals(meshData->vertices.size());
            for (size_t i = 0; i < fileNormals.size(); ++i) fileNormals[i] = meshData->vertices[i].normal;
            meshData->computeVertexNormals();
            double agreement = 0.0;
            for (size_t i = 0; i < fileNormals.size(); ++i)
                agreement += dot(fileNormals[i], meshData->vertices[i].normal);
            agreement /= static_cast<double>(fileNormals.size());
            if (agreement >= 0.5) {
                for (size_t i = 0; i < fileNormals.size(); ++i) meshData->vertices[i].normal = fileNormals[i];
            } else {
                std::fprintf(stderr, "note: %s: vertex normals don't match the surface (mean agreement %.2f), "
                    "using computed normals\n", path.c_str(), agreement);
            }
        }
        return meshData;
    }
}
