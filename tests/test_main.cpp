// Unit tests for the rendering pipeline. Dependency-free: run ./tests or `ctest`.

#include "my_renderer/backend.h"
#include "my_renderer/image.h"
#include "my_renderer/pipeline.h"
#include "my_renderer/scene.h"
#include "my_renderer/transformations.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using namespace my_renderer;

// ---------------------------------------------------------------- mini framework

namespace {
    int g_failures = 0;
    std::vector<std::pair<const char*, std::function<void()>>>& tests() {
        static std::vector<std::pair<const char*, std::function<void()>>> t;
        return t;
    }
    struct Registrar {
        Registrar(const char* name, std::function<void()> fn) { tests().emplace_back(name, std::move(fn)); }
    };
}

#define TEST(name) \
    static void name(); \
    static Registrar registrar_##name(#name, name); \
    static void name()

#define CHECK(cond) do { \
    if (!(cond)) { std::fprintf(stderr, "  %s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); ++g_failures; } \
} while (0)

#define CHECK_NEAR(a, b, tol) do { \
    double va_ = (a), vb_ = (b); \
    if (!(std::fabs(va_ - vb_) <= (tol))) { \
        std::fprintf(stderr, "  %s:%d: CHECK_NEAR failed: %s = %g, %s = %g (tol %g)\n", \
            __FILE__, __LINE__, #a, va_, #b, vb_, static_cast<double>(tol)); ++g_failures; } \
} while (0)

// ---------------------------------------------------------------- helpers

namespace {
    constexpr int W = 64, H = 64;

    // Screen pixel coordinate -> NDC, for building triangles at exact screen positions
    // with an identity view-projection (w = 1).
    float ndcX(float sx) { return sx / (W * 0.5f) - 1.0f; }
    float ndcY(float sy) { return 1.0f - sy / (H * 0.5f); }

    MeshData triangleMesh(std::vector<Vec3> positions) {
        MeshData m;
        for (const auto& p : positions) {
            Vertex v{};
            v.position = p;
            v.normal = {0.0f, 0.0f, 1.0f};
            v.texCoord = {p.x, p.y};
            m.vertices.push_back(v);
        }
        for (uint32_t i = 0; i < m.vertices.size(); ++i) m.indices.push_back(i);
        m.materials.push_back(Material{});
        m.triangleMaterials.assign(m.indices.size() / 3, 0u);
        return m;
    }

    Framebuffer render(const MeshData& mesh, const FrameParams& params, int w = W, int h = H, int tileSize = 16) {
        BackendConfig cfg;
        cfg.tileSize = tileSize;
        auto backend = makeBackend("seq", cfg);
        Framebuffer fb(w, h);
        FrameStats stats;
        backend->render(mesh, params, fb, stats);
        return fb;
    }

    FrameParams orthoParams() {
        FrameParams p;   // identity transforms: positions are NDC, w = 1
        p.shading = Shading::Flat;
        return p;
    }

    FrameParams perspectiveParams(const Mat4& view = identity()) {
        FrameParams p;
        p.nearPlane = 0.1f;
        p.farPlane = 100.0f;
        p.setTransforms(identity(), view, project(90.0f, p.farPlane, p.nearPlane, 1.0f));
        p.shading = Shading::Flat;
        return p;
    }

    std::vector<int> coverage(const Framebuffer& fb) {
        std::vector<int> c(fb.depth.size());
        for (size_t i = 0; i < c.size(); ++i) c[i] = fb.depth[i] > 0.0f ? 1 : 0;
        return c;
    }

    int countCovered(const Framebuffer& fb) {
        int n = 0;
        for (float d : fb.depth) n += d > 0.0f;
        return n;
    }

    std::vector<ScreenTri> setupOne(const MeshData& mesh, const FrameParams& params, int w = W, int h = H) {
        std::vector<ClipVertex> cv(mesh.vertices.size());
        transformVertices(mesh.vertices.data(), cv.data(), 0, cv.size(), params);
        std::vector<ScreenTri> out;
        setupTriangle(cv[0], cv[1], cv[2], mesh.materials[0], params, w, h, out);
        return out;
    }
}

// ---------------------------------------------------------------- fill rule

TEST(fill_rule_shared_edge_through_pixel_centres) {
    // Square split along a diagonal that passes exactly through pixel centres
    // (k + 0.5, k + 0.5). Every pixel must be drawn by exactly one triangle.
    Vec3 a{ndcX(10.5f), ndcY(50.5f), 0}, b{ndcX(50.5f), ndcY(50.5f), 0};
    Vec3 c{ndcX(50.5f), ndcY(10.5f), 0}, d{ndcX(10.5f), ndcY(10.5f), 0};
    auto first = coverage(render(triangleMesh({a, b, c}), orthoParams()));
    auto second = coverage(render(triangleMesh({a, c, d}), orthoParams()));
    auto both = coverage(render(triangleMesh({a, b, c, a, c, d}), orthoParams()));

    int overlap = 0, gaps = 0;
    for (size_t i = 0; i < both.size(); ++i) {
        overlap += first[i] && second[i];
        gaps += both[i] != (first[i] || second[i]);
    }
    CHECK(overlap == 0);
    CHECK(gaps == 0);
    // Pixel centres 11..50 in x and y lie strictly inside or on the top/left edges.
    int total = 0;
    for (int v : both) total += v;
    CHECK(total == 40 * 40);
}

TEST(fill_rule_triangle_fan_is_watertight) {
    // Convex polygon around a centre, split into a fan with irregular vertices:
    // inside the polygon every pixel is covered exactly once.
    const float cx = 31.3f, cy = 30.7f;
    const float radii[] = {25.0f, 21.3f, 27.9f, 23.1f, 26.4f, 22.7f, 24.8f, 20.9f, 26.0f};
    const int n = 9;
    std::vector<int> count(W * H, 0);
    std::vector<Vec3> all;
    for (int i = 0; i < n; ++i) {
        float a0 = 2.0f * static_cast<float>(M_PI) * i / n, a1 = 2.0f * static_cast<float>(M_PI) * (i + 1) / n;
        Vec3 p0{ndcX(cx), ndcY(cy), 0};
        Vec3 p1{ndcX(cx + radii[i] * std::cos(a0)), ndcY(cy - radii[i] * std::sin(a0)), 0};
        Vec3 p2{ndcX(cx + radii[(i + 1) % n] * std::cos(a1)), ndcY(cy - radii[(i + 1) % n] * std::sin(a1)), 0};
        auto cov = coverage(render(triangleMesh({p0, p1, p2}), orthoParams()));
        for (size_t k = 0; k < cov.size(); ++k) count[k] += cov[k];
        all.insert(all.end(), {p0, p1, p2});
    }
    int doubles = 0, holes = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int c = count[y * W + x];
            doubles += c > 1;
            // Pixels well inside the smallest radius must be covered.
            float dx = x + 0.5f - cx, dy = y + 0.5f - cy;
            if (dx * dx + dy * dy < 19.0f * 19.0f) holes += c == 0;
        }
    }
    CHECK(doubles == 0);
    CHECK(holes == 0);
}

TEST(back_faces_are_culled) {
    Vec3 a{-0.5f, -0.5f, 0}, b{0.5f, -0.5f, 0}, c{0.0f, 0.5f, 0};
    CHECK(countCovered(render(triangleMesh({a, b, c}), orthoParams())) > 0);
    CHECK(countCovered(render(triangleMesh({a, c, b}), orthoParams())) == 0);
}

// ---------------------------------------------------------------- clipping

TEST(near_plane_clipping_keeps_triangles_crossing_the_camera) {
    // Floor triangle under the camera that extends behind it (z > 0).
    auto mesh = triangleMesh({{-5, -1, 5}, {5, -1, 5}, {0, -1, -10}});
    Framebuffer fb = render(mesh, perspectiveParams());
    CHECK(countCovered(fb) > W * H / 4);
    CHECK(fb.depth[(H - 1) * W + W / 2] > 0.0f);   // bottom-centre pixel is floor
}

TEST(triangles_fully_behind_the_camera_are_rejected) {
    auto mesh = triangleMesh({{-5, -1, 5}, {5, -1, 5}, {0, -1, 1}});
    CHECK(countCovered(render(mesh, perspectiveParams())) == 0);
}

TEST(guard_band_clipping_handles_huge_triangles) {
    auto mesh = triangleMesh({{-1000, -1000, -1}, {3000, -1000, -1}, {-1000, 3000, -1}});
    CHECK(countCovered(render(mesh, perspectiveParams())) == W * H);
}

// ---------------------------------------------------------------- interpolation

TEST(attributes_are_perspective_correct) {
    // Plane tilted in depth; uv = world (x, y). Compare against an exact ray-plane intersection.
    Vec3 p0{-1, -1, -1.5f}, p1{3, -1, -9}, p2{-1, 2, -1.5f};
    auto mesh = triangleMesh({p0, p1, p2});
    FrameParams params = perspectiveParams();
    auto tris = setupOne(mesh, params);
    CHECK(tris.size() == 1);
    if (tris.empty()) return;

    Vec3 n = cross(p1 - p0, p2 - p0);
    int checked = 0;
    for (int py = 0; py < H; py += 7) {
        for (int px = 0; px < W; px += 7) {
            PixelSample s = samplePixel(tris[0], px, py);
            if (!s.covered) continue;
            Vec3 dir{(px + 0.5f) / (W * 0.5f) - 1.0f, 1.0f - (py + 0.5f) / (H * 0.5f), -1.0f};
            float t = dot(n, p0) / dot(n, dir);
            CHECK_NEAR(s.uv.x, dir.x * t, 0.01);
            CHECK_NEAR(s.uv.y, dir.y * t, 0.01);
            CHECK_NEAR(s.z, 1.0f / t, 1e-3);   // depth = 1/w, and w = distance along -z
            ++checked;
        }
    }
    CHECK(checked > 10);
}

// ---------------------------------------------------------------- lighting

TEST(lighting_is_in_world_space) {
    // A surface facing the light must keep the same colour when the camera moves.
    auto mesh = triangleMesh({{-1, -1, -5}, {1, -1, -5}, {0, 1, -5}});
    for (Shading mode : {Shading::Flat, Shading::Smooth}) {
        uint32_t colours[2] = {0, 0};
        Mat4 views[2] = {identity(), lookAt({1.5f, 0.8f, 0.0f}, {0.0f, 0.0f, -5.0f}, {0.0f, 1.0f, 0.0f})};
        for (int k = 0; k < 2; ++k) {
            FrameParams p = perspectiveParams(views[k]);
            p.shading = mode;
            p.lightDir = {0.0f, 1.0f, 1.0f};
            Framebuffer fb = render(mesh, p);
            for (size_t i = 0; i < fb.depth.size(); ++i)
                if (fb.depth[i] > 0.0f) { colours[k] = fb.color[i]; break; }
        }
        // Surface normal +z, light 45 degrees above it: same value from both cameras.
        const float light = lambert({0.0f, 0.0f, 1.0f}, normalize(Vec3{0.0f, 1.0f, 1.0f}));
        uint32_t expected = packColour(light, light, light);
        CHECK(colours[0] == expected);
        CHECK(colours[1] == expected);
    }
}

TEST(normal_matrix_handles_non_uniform_scale) {
    Mat4 nm = normalMatrix(scale(2.0f, 1.0f, 1.0f));
    Vec4 n = nm * Vec4{1.0f, 1.0f, 0.0f, 0.0f};
    // Surface x + y = c becomes x/2 + y = c after scaling x by 2: normal (0.5, 1, 0).
    CHECK_NEAR(n.x / n.y, 0.5, 1e-6);
    CHECK_NEAR(n.z, 0.0, 1e-6);
}

// ---------------------------------------------------------------- materials & textures

TEST(obj_loads_materials_textures_and_missing_normals) {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "parallel_renderer_test_obj";
    fs::create_directories(dir);
    uint32_t px[4] = {0xFFFF0000u, 0xFF00FF00u, 0xFF0000FFu, 0xFFFFFFFFu};
    CHECK(writePPM((dir / "tex.ppm").string(), px, 2, 2));
    std::ofstream(dir / "test.mtl") << "newmtl red\nKd 1 0 0\n\nnewmtl textured\nKd 1 1 1\nmap_Kd tex.ppm\n";
    std::ofstream(dir / "test.obj")
        << "mtllib test.mtl\n"
           "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
           "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
           "usemtl red\nf 1/1 2/2 3/3\n"
           "usemtl textured\nf 1/1 3/3 4/4\n";

    auto mesh = MeshData::fromOBJ((dir / "test.obj").string());
    CHECK(mesh != nullptr);
    if (!mesh) return;
    CHECK(mesh->indices.size() == 6);
    CHECK(mesh->materials.size() == 3);   // default + red + textured
    CHECK(mesh->triangleMaterials.size() == 2);
    if (mesh->triangleMaterials.size() == 2) {
        CHECK(mesh->triangleMaterials[0] == 1);
        CHECK(mesh->triangleMaterials[1] == 2);
    }
    if (mesh->materials.size() == 3) {
        CHECK_NEAR(mesh->materials[1].diffuse.y, 0.0, 1e-6);
        CHECK(mesh->materials[1].texture == -1);
        CHECK(mesh->materials[2].texture == 0);
    }
    CHECK(mesh->textures.size() == 1 && mesh->textures[0].width == 2 && mesh->textures[0].height == 2);
    for (const auto& v : mesh->vertices) CHECK_NEAR(v.normal.z, 1.0, 1e-5);   // computed, facing +z
    fs::remove_all(dir);
}

TEST(mtl_texture_paths_with_backslashes_spaces_options_and_case) {
    // Like the Amazon Bistro: Windows separators, a space in a file name, and
    // file-name case that differs from the file on disk.
    namespace fs = std::filesystem;
    fs::path root = fs::temp_directory_path() / "parallel_renderer_test_paths";
    fs::remove_all(root);
    fs::create_directories(root / "Scene");
    fs::create_directories(root / "Textures");
    uint32_t px[4] = {0xFFFF0000u, 0xFF00FF00u, 0xFF0000FFu, 0xFFFFFFFFu};
    CHECK(writePPM((root / "Textures" / "Metal_ Roll_Diff.ppm").string(), px, 2, 2));
    std::ofstream(root / "Scene" / "scene.mtl") << "newmtl m\nKd 1 1 1\nmap_Kd -s 2 2 1 ..\\textures\\metal_ roll_diff.ppm\n";
    std::ofstream(root / "Scene" / "scene.obj")
        << "mtllib scene.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl m\nf 1/1 2/2 3/3\n";

    auto mesh = MeshData::fromOBJ((root / "Scene" / "scene.obj").string());
    CHECK(mesh != nullptr);
    if (mesh) {
        CHECK(mesh->textures.size() == 1);
        CHECK(mesh->materials.size() == 2 && mesh->materials[1].texture == 0);
    }
    fs::remove_all(root);
}

TEST(texture_sampling_hits_texel_centres_and_wraps) {
    Texture t;
    t.width = 2;
    t.height = 2;
    t.texels = {0xFFFF0000u, 0xFF00FF00u, 0xFF0000FFu, 0xFFFFFFFFu};   // top row: red, green
    Vec3 red = t.sample(0.25f, 0.75f);
    CHECK_NEAR(red.x, 1.0, 1e-6); CHECK_NEAR(red.y, 0.0, 1e-6);
    Vec3 blue = t.sample(0.25f, 0.25f);
    CHECK_NEAR(blue.z, 1.0, 1e-6); CHECK_NEAR(blue.x, 0.0, 1e-6);
    Vec3 wrapped = t.sample(1.25f, -0.25f);   // same texel as (0.25, 0.75)
    CHECK_NEAR(wrapped.x, 1.0, 1e-6); CHECK_NEAR(wrapped.y, 0.0, 1e-6);
}

// ---------------------------------------------------------------- cut-outs, emission, background

namespace {
    // Screen-aligned quad (identity transforms) with u running u0..u1 left to right.
    MeshData quadMesh(float u0, float u1, bool clockwise = false) {
        MeshData m;
        const Vec3 pos[4] = {{-0.8f, -0.8f, 0}, {0.8f, -0.8f, 0}, {0.8f, 0.8f, 0}, {-0.8f, 0.8f, 0}};
        const Vec2 uv[4] = {{u0, 0.5f}, {u1, 0.5f}, {u1, 0.5f}, {u0, 0.5f}};
        for (int i = 0; i < 4; ++i) {
            Vertex v{};
            v.position = pos[i];
            v.normal = {0.0f, 0.0f, clockwise ? -1.0f : 1.0f};   // consistent with the winding
            v.texCoord = uv[i];
            m.vertices.push_back(v);
        }
        m.indices = clockwise ? std::vector<uint32_t>{0, 2, 1, 0, 3, 2} : std::vector<uint32_t>{0, 1, 2, 0, 2, 3};
        m.materials.push_back(Material{});
        m.triangleMaterials.assign(2, 0u);
        return m;
    }

    Texture solidTexture(std::vector<uint32_t> texels, int w, int h, bool hasAlpha = false) {
        Texture t;
        t.width = w;
        t.height = h;
        t.texels = std::move(texels);
        t.hasAlpha = hasAlpha;
        return t;
    }
}

TEST(alpha_mask_cuts_out_pixels_and_writes_no_depth) {
    // Greyscale mask: black texel then white texel. u runs 0.25..0.75 across the quad, so
    // the mask ramps 0 -> 1 and the left half (mask < 0.5) is cut out.
    MeshData m = quadMesh(0.25f, 0.75f);
    m.textures.push_back(solidTexture({0xFF000000u, 0xFFFFFFFFu}, 2, 1));
    m.materials[0].alphaTexture = 0;
    Framebuffer fb = render(m, orthoParams());
    int left = 0, right = 0;
    for (int y = 10; y < 54; ++y) {
        left += fb.depth[y * W + 12] > 0.0f;
        right += fb.depth[y * W + 51] > 0.0f;
    }
    CHECK(left == 0);
    CHECK(right == 44);
    int covered = countCovered(fb);
    CHECK(covered > 800 && covered < 1500);   // about half of the ~51x51 quad
}

TEST(alpha_mask_uses_alpha_channel_when_present) {
    // RGBA mask: colour is white everywhere, alpha is 0 then 255.
    MeshData m = quadMesh(0.25f, 0.75f);
    m.textures.push_back(solidTexture({0x00FFFFFFu, 0xFFFFFFFFu}, 2, 1, true));
    m.materials[0].alphaTexture = 0;
    Framebuffer fb = render(m, orthoParams());
    CHECK(fb.depth[32 * W + 12] == 0.0f);
    CHECK(fb.depth[32 * W + 51] > 0.0f);
}

TEST(cut_out_materials_are_double_sided) {
    MeshData plain = quadMesh(0.25f, 0.75f, /*clockwise=*/true);
    CHECK(countCovered(render(plain, orthoParams())) == 0);   // back face culled

    MeshData leaf = quadMesh(0.25f, 0.75f, /*clockwise=*/true);
    leaf.textures.push_back(solidTexture({0xFFFFFFFFu, 0xFFFFFFFFu}, 2, 1));   // fully opaque mask
    leaf.materials[0].alphaTexture = 0;
    FrameParams p = orthoParams();
    p.lightDir = {0.0f, 0.0f, 1.0f};   // towards the camera (lightDir points at the light)
    Framebuffer fb = render(leaf, p);
    CHECK(countCovered(fb) > 2000);
    // The geometric normal faces away (-z); flipped for the visible back side it faces the
    // light, so the surface gets full sun. Unflipped it would get only ambient light.
    const float lit = lambert({0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f});
    const uint32_t litColour = packColour(lit, lit, lit);
    CHECK(fb.color[32 * W + 32] == litColour);
    p.shading = Shading::Smooth;   // vertex normals (-z, like the face) are flipped the same way
    CHECK(render(leaf, p).color[32 * W + 32] == litColour);
    p.lightDir = {0.0f, 0.0f, -1.0f};   // light behind the sheet: only ambient on the visible side
    CHECK(render(leaf, p).color[32 * W + 32] != litColour);
}

TEST(emission_is_added_to_the_lit_colour) {
    MeshData m = quadMesh(0.25f, 0.75f);
    m.materials[0].diffuse = {0.0f, 0.0f, 0.0f};
    m.materials[0].emission = {1.0f, 0.5f, 0.0f};
    for (Shading mode : {Shading::Flat, Shading::Smooth}) {
        FrameParams p = orthoParams();
        p.shading = mode;
        CHECK(render(m, p).color[32 * W + 32] == 0xFFFF8000u);
    }
    // Emission texture modulates Ke.
    m.textures.push_back(solidTexture({0xFF808080u, 0xFF808080u}, 2, 1));
    m.materials[0].emissionTexture = 0;
    m.materials[0].emission = {2.0f, 2.0f, 2.0f};
    uint32_t c = render(m, orthoParams()).color[32 * W + 32];
    CHECK(c == 0xFFFFFFFFu);   // 2 * 128/255 > 1, clamped
}

TEST(background_colour_fills_uncovered_pixels) {
    FrameParams p = orthoParams();
    p.background = 0xFF123456u;
    Framebuffer fb = render(quadMesh(0.25f, 0.75f), p);
    CHECK(fb.color[0] == 0xFF123456u);
    CHECK(fb.depth[0] == 0.0f);
    CHECK(fb.color[32 * W + 32] != 0xFF123456u);
}

TEST(sky_gradient_goes_from_horizon_to_zenith) {
    FrameParams p = orthoParams();
    p.sky.enabled = 1;
    p.sky.forward = {0.0f, 0.0f, -1.0f};   // looking at the horizon
    p.sky.rayDx = {1.0f, 0.0f, 0.0f};
    p.sky.rayDy = {0.0f, 1.0f, 0.0f};
    p.sky.horizon = {1.0f, 1.0f, 1.0f};
    p.sky.zenith = {0.0f, 0.0f, 1.0f};
    for (int msaa : {1, 4}) {
        p.msaa = msaa;
        Framebuffer fb = render(MeshData{}, p);
        const uint32_t top = fb.color[0], middle = fb.color[(H / 2) * W], bottom = fb.color[(H - 1) * W];
        CHECK(((top >> 16) & 0xFF) < ((middle >> 16) & 0xFF));   // less red (bluer) looking up
        CHECK(bottom == 0xFFFFFFFFu);                              // below the horizon: horizon colour
        CHECK(fb.depth[0] == 0.0f);
    }
}

TEST(parallel_backends_match_sequential_with_material_features) {
    // Cut-outs, double-sided back faces, emission (constant and textured) and a background.
    MeshData front = quadMesh(0.2f, 1.7f);
    MeshData back = quadMesh(-0.3f, 0.9f, /*clockwise=*/true);
    MeshData m;
    for (const MeshData* part : {&front, &back}) {
        uint32_t base = static_cast<uint32_t>(m.vertices.size());
        for (Vertex v : part->vertices) {
            v.position.z = part == &front ? 0.0f : 0.3f;
            v.position.x *= part == &front ? 1.0f : 0.7f;
            m.vertices.push_back(v);
        }
        for (uint32_t i : part->indices) m.indices.push_back(base + i);
    }
    m.textures.push_back(solidTexture({0xFF000000u, 0xFFFFFFFFu, 0xFF404040u, 0xFFC0C0C0u}, 2, 2));
    {
        // 16x16 coloured checker, mipmapped and minified by the quads' UV range.
        std::vector<uint32_t> texels(256);
        for (int i = 0; i < 256; ++i) texels[i] = ((i / 16 + i) % 2) ? 0xFF20FF80u : 0xFF8020FFu;
        m.textures.push_back(solidTexture(texels, 16, 16));
        m.textures.back().buildMipmaps();
    }
    Material cut;
    cut.alphaTexture = 0;
    cut.texture = 1;
    cut.emission = {0.3f, 0.1f, 0.0f};
    Material glow;
    glow.diffuse = {0.2f, 0.2f, 0.2f};
    glow.emission = {0.5f, 0.5f, 0.5f};
    glow.emissionTexture = 1;
    m.materials = {Material{}, cut, glow};
    m.triangleMaterials = {1, 2, 1, 1};

    for (Shading mode : {Shading::Flat, Shading::Smooth})
    for (int msaa : {1, 4})
    for (bool mipmaps : {true, false}) {
        FrameParams p = orthoParams();
        p.shading = mode;
        p.background = 0xFF336699u;
        p.msaa = msaa;
        p.mipmaps = mipmaps;
        p.sky.enabled = msaa == 4;   // flat background with 1 sample, sky gradient with 4
        p.sky.forward = {0.0f, 0.2f, -1.0f};
        p.sky.rayDx = {0.6f, 0.0f, 0.0f};
        p.sky.rayDy = {0.0f, 0.6f, 0.1f};
        p.sky.horizon = {0.9f, 0.9f, 0.85f};
        p.sky.zenith = {0.4f, 0.6f, 0.9f};
        Framebuffer ref = render(m, p);
        CHECK(countCovered(ref) > 500);
        for (const std::string& name : availableBackends()) {
            if (name == "seq") continue;
            BackendConfig cfg;
            cfg.threads = 3;
            cfg.tileSize = 16;
            auto backend = makeBackend(name, cfg);
            Framebuffer fb(W, H);
            FrameStats stats;
            backend->render(m, p, fb, stats);
            if (fb.color != ref.color || fb.depth != ref.depth) {
                std::fprintf(stderr, "  %s differs from seq with material features (msaa %d, mipmaps %d)\n",
                    name.c_str(), msaa, static_cast<int>(mipmaps));
                ++g_failures;
            }
        }
    }
}

// ---------------------------------------------------------------- mipmaps & MSAA

TEST(mipmap_chain_is_box_filtered_down_to_1x1) {
    Texture t = solidTexture({0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFFFF0000u}, 2, 2);
    t.buildMipmaps();
    CHECK(t.levels.size() == 2);
    CHECK(t.texels.size() == 5);
    if (t.levels.size() == 2) {
        CHECK(t.levels[1].width == 1 && t.levels[1].height == 1 && t.levels[1].offset == 4);
        // Each channel: (0 + 0 + 0 + 255 + 2) / 4 = 64.
        CHECK(t.texels[4] == 0xFF404040u);
    }
    Texture odd = solidTexture(std::vector<uint32_t>(5 * 3, 0xFF808080u), 5, 3);
    odd.buildMipmaps();
    CHECK(odd.levels.size() == 3);   // 5x3 -> 2x1 -> 1x1
    CHECK(odd.texels.back() == 0xFF808080u);
}

TEST(log2_approximation_is_accurate) {
    for (float x : {1.0f, 2.0f, 1024.0f, 0.25f}) CHECK_NEAR(log2Approx(x), std::log2(x), 1e-6);
    for (float x : {1.3f, 3.7f, 10.0f, 1000.0f, 12345.6f}) CHECK_NEAR(log2Approx(x), std::log2(x), 0.01);
}

TEST(mipmaps_remove_aliasing_on_minified_textures) {
    // 64x64 one-texel black/white checker repeated 16 times across the quad: ~20 texels
    // per pixel. Without mipmaps, pixels hit individual black or white texels; with
    // mipmaps they average to mid-grey.
    std::vector<uint32_t> texels(64 * 64);
    for (int i = 0; i < 64 * 64; ++i) texels[i] = ((i / 64 + i) % 2) ? 0xFFFFFFFFu : 0xFF000000u;
    // Non-integer texels per pixel, so unfiltered samples land at varying texel phases.
    MeshData m = quadMesh(0.0f, 13.37f);
    for (auto& v : m.vertices) v.texCoord.y = v.position.y * 7.31f;
    m.textures.push_back(solidTexture(texels, 64, 64));
    m.textures.back().buildMipmaps();
    m.materials[0].texture = 0;
    FrameParams p = orthoParams();
    p.lightDir = {0.0f, 0.0f, 1.0f};   // fully lit: colour = texture
    double deviation[2] = {0, 0};
    for (int mip = 0; mip < 2; ++mip) {
        p.mipmaps = mip == 1;
        Framebuffer fb = render(m, p);
        int n = 0;
        for (int y = 16; y < 48; ++y)
            for (int x = 16; x < 48; ++x, ++n) deviation[mip] += std::fabs(((fb.color[y * W + x] >> 8) & 0xFF) - 127.5);
        deviation[mip] /= n;
    }
    CHECK(deviation[0] > 20.0);   // aliased: scattered dark and light pixels (measured ~32)
    CHECK(deviation[1] < 5.0);    // filtered: close to grey (measured ~0.5)
}

TEST(msaa_smooths_edges_and_keeps_interiors) {
    // Triangle with a long diagonal edge.
    auto mesh = triangleMesh({{ndcX(8.3f), ndcY(56.1f), 0}, {ndcX(57.6f), ndcY(56.1f), 0}, {ndcX(57.6f), ndcY(7.4f), 0}});
    FrameParams p = orthoParams();
    p.background = 0xFF000000u;
    Framebuffer one = render(mesh, p);
    p.msaa = 4;
    Framebuffer four = render(mesh, p);
    const uint32_t full = one.color[50 * W + 55];
    int partial = 0, interiorSame = 0, interior = 0;
    for (int i = 0; i < W * H; ++i) {
        uint32_t c = four.color[i];
        if (c != full && c != 0xFF000000u) ++partial;            // blended edge pixel
        if (one.color[i] == full && one.color[i - (i % W > 0)] == full && one.color[i + (i % W < W - 1)] == full
            && i > W && i < W * (H - 1) && one.color[i - W] == full && one.color[i + W] == full) {
            ++interior;
            interiorSame += c == full;
        }
    }
    CHECK(partial > 30);                 // the diagonal edge is anti-aliased
    CHECK(interior > 500 && interiorSame == interior);
    CHECK(four.color[0] == 0xFF000000u); // uncovered stays background
}

TEST(msaa_images_are_identical_across_tile_sizes) {
    SceneSpec spec;
    spec.sphereTriangles = 20000;
    spec.instances = 4;
    Scene scene = buildScene(spec);
    FrameParams p;
    float dist = scene.radius * 2.2f;
    p.nearPlane = 0.05f;
    p.farPlane = dist + 2.0f * scene.radius;
    p.msaa = 4;
    p.setTransforms(identity(), lookAt(scene.center + Vec3{0.3f * dist, 0.4f * dist, dist}, scene.center, {0, 1, 0}),
        project(60.0f, p.farPlane, p.nearPlane, 320.0f / 200.0f));
    Framebuffer ref = render(scene.mesh, p, 320, 200, 64);
    for (int ts : {7, 16}) {
        Framebuffer other = render(scene.mesh, p, 320, 200, ts);
        CHECK(other.color == ref.color);
        CHECK(other.depth == ref.depth);
    }
}

// ---------------------------------------------------------------- determinism & scenes

TEST(images_are_identical_across_tile_sizes) {
    SceneSpec spec;
    spec.sphereTriangles = 20000;
    spec.instances = 4;
    Scene scene = buildScene(spec);
    FrameParams p;
    float dist = scene.radius * 2.2f;
    p.nearPlane = 0.05f;
    p.farPlane = dist + 2.0f * scene.radius;
    p.setTransforms(identity(), lookAt(scene.center + Vec3{0.3f * dist, 0.4f * dist, dist}, scene.center, {0, 1, 0}),
        project(60.0f, p.farPlane, p.nearPlane, 320.0f / 200.0f));
    Framebuffer ref = render(scene.mesh, p, 320, 200, 64);
    CHECK(countCovered(ref) > 1000);
    for (int ts : {7, 16, 4096}) {
        Framebuffer other = render(scene.mesh, p, 320, 200, ts);
        CHECK(other.color == ref.color);
        CHECK(other.depth == ref.depth);
    }
}

TEST(parallel_backends_match_sequential_exactly) {
    SceneSpec spec;
    spec.sphereTriangles = 60000;   // several chunks
    spec.instances = 4;
    Scene scene = buildScene(spec);
    FrameParams p;
    float dist = scene.radius * 2.2f;
    p.nearPlane = 0.05f;
    p.farPlane = dist + 2.0f * scene.radius;
    p.setTransforms(identity(), lookAt(scene.center + Vec3{0.3f * dist, 0.4f * dist, dist}, scene.center, {0, 1, 0}),
        project(60.0f, p.farPlane, p.nearPlane, 320.0f / 200.0f));
    Framebuffer ref = render(scene.mesh, p, 320, 200, 32);

    for (const std::string& name : availableBackends()) {
        if (name == "seq") continue;
        for (Schedule sched : {Schedule::Static, Schedule::Dynamic}) {
            for (int threads : {1, 3, 8}) {
                BackendConfig cfg;
                cfg.threads = threads;
                cfg.tileSize = 32;
                cfg.schedule = sched;
                auto backend = makeBackend(name, cfg);
                Framebuffer fb(320, 200);
                for (int frame = 0; frame < 3; ++frame) {   // reuse across frames
                    FrameStats stats;
                    backend->render(scene.mesh, p, fb, stats);
                    if (fb.color != ref.color || fb.depth != ref.depth) {
                        std::fprintf(stderr, "  %s %s threads=%d frame %d differs\n",
                            name.c_str(), scheduleName(sched), threads, frame);
                        ++g_failures;
                    }
                }
            }
        }
    }
}

TEST(parallel_backends_match_sequential_when_clipping) {
    // Triangles crossing the near plane and the guard band exercise clipping,
    // which can turn one triangle into several.
    std::vector<MeshData> meshes = {
        triangleMesh({{-5, -1, 5}, {5, -1, 5}, {0, -1, -10}}),
        triangleMesh({{-1000, -1000, -1}, {3000, -1000, -1}, {-1000, 3000, -1},
                      {-2, -2, 3}, {2, -2, -4}, {0, 3, -4}}),
    };
    for (size_t m = 0; m < meshes.size(); ++m)
    for (int msaa : {1, 4}) {
        FrameParams p = perspectiveParams(lookAt({0.3f, 0.2f, 0.0f}, {0.0f, -0.5f, -5.0f}, {0, 1, 0}));
        p.shading = Shading::Smooth;
        p.msaa = msaa;
        Framebuffer ref = render(meshes[m], p);
        CHECK(countCovered(ref) > 0);
        for (const std::string& name : availableBackends()) {
            if (name == "seq") continue;
            BackendConfig cfg;
            cfg.threads = 3;
            cfg.tileSize = 16;
            auto backend = makeBackend(name, cfg);
            Framebuffer fb(W, H);
            FrameStats stats;
            backend->render(meshes[m], p, fb, stats);
            if (fb.color != ref.color || fb.depth != ref.depth) {
                std::fprintf(stderr, "  %s differs from seq on clipping mesh %zu (msaa %d)\n", name.c_str(), m, msaa);
                ++g_failures;
            }
        }
    }
}

TEST(sphere_has_requested_triangle_count) {
    MeshData m = makeUVSphere(10000);
    CHECK(m.indices.size() / 3 == 10000);
    CHECK(m.materials.size() == 1);
    CHECK(m.triangleMaterials.size() == 10000);
}

TEST(ppm_round_trip) {
    namespace fs = std::filesystem;
    std::string path = (fs::temp_directory_path() / "parallel_renderer_test.ppm").string();
    uint32_t px[6] = {0xFF102030u, 0xFFFFFFFFu, 0xFF000000u, 0xFFABCDEFu, 0xFF010203u, 0xFF7F8081u};
    CHECK(writePPM(path, px, 3, 2));
    std::vector<uint32_t> back;
    int w = 0, h = 0;
    CHECK(readPPM(path, back, w, h));
    CHECK(w == 3 && h == 2);
    CHECK(back == std::vector<uint32_t>(px, px + 6));
    fs::remove(path);
}

// ---------------------------------------------------------------- runner

int main() {
    int failedTests = 0;
    for (const auto& [name, fn] : tests()) {
        int before = g_failures;
        fn();
        bool ok = g_failures == before;
        failedTests += !ok;
        std::printf("[%s] %s\n", ok ? " OK " : "FAIL", name);
    }
    std::printf("%zu tests, %d failed\n", tests().size(), failedTests);
    return failedTests == 0 ? 0 : 1;
}
