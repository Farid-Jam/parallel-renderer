// Headless benchmark driver: renders a deterministic camera orbit around a
// scene with one backend and reports per-stage timings.
//
//   ./bench --backend seq --res 1920x1080 --sphere 1000000 --frames 100 --csv results.csv
//
// Run with --help for all options.

#include "my_renderer/backend.h"
#include "my_renderer/image.h"
#include "my_renderer/scene.h"
#include "my_renderer/transformations.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace my_renderer;

namespace {
    struct Options {
        std::string backend = "seq";
        int threads = 0;            // 0 = hardware concurrency
        int width = 1280, height = 720;
        SceneSpec scene;
        int frames = 100;
        int warmup = 5;
        int tileSize = 64;
        Schedule schedule = Schedule::Dynamic;
        float orbitDegrees = 360.0f;
        float fov = 60.0f;
        Shading shading = Shading::Smooth;
        bool textures = true;
        std::string csv;
        std::string dump;
        std::string label;
    };

    void printUsage(const char* argv0) {
        std::printf(
            "Usage: %s [options]\n"
            "\n"
            "Backend\n"
            "  --backend NAME     backend to run (available:", argv0);
        for (const auto& n : availableBackends()) std::printf(" %s", n.c_str());
        std::printf(")\n"
            "  --threads N        worker threads, 0 = all hardware threads (default 0)\n"
            "  --tile-size N      tile edge in pixels (default 64)\n"
            "  --schedule MODE    static | dynamic work distribution (default dynamic)\n"
            "\n"
            "Workload\n"
            "  --res WxH          resolution (default 1280x720)\n"
            "  --model PATH       .obj model (default: Erato statue)\n"
            "  --sphere N         generated UV sphere with ~N triangles instead of a model\n"
            "  --instances N      copies of the mesh on a grid (default 1)\n"
            "  --frames N         measured frames (default 100)\n"
            "  --warmup N         unmeasured warm-up frames (default 5)\n"
            "  --orbit DEG        camera orbit covered by the measured frames (default 360)\n"
            "  --fov DEG          vertical field of view (default 60)\n"
            "  --shading MODE     flat | smooth (default smooth)\n"
            "  --textures on|off  use material textures (default on)\n"
            "\n"
            "Output\n"
            "  --csv FILE         append a summary row to FILE (header written if new)\n"
            "  --dump FILE.ppm    write the last rendered frame as a PPM image\n"
            "  --label TEXT       free-form label stored in the CSV row\n");
    }

    int parseInt(const std::string& flag, const char* value) {
        try {
            size_t used = 0;
            int v = std::stoi(value, &used);
            if (used != std::string(value).size()) throw std::invalid_argument("");
            return v;
        } catch (...) {
            throw std::invalid_argument("invalid integer for " + flag + ": " + value);
        }
    }

    Options parseArgs(int argc, char** argv) {
        Options o;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--help" || a == "-h") { printUsage(argv[0]); std::exit(0); }
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            const char* v = argv[++i];
            if (a == "--backend") o.backend = v;
            else if (a == "--threads") o.threads = parseInt(a, v);
            else if (a == "--tile-size") o.tileSize = parseInt(a, v);
            else if (a == "--schedule") {
                std::string m = v;
                if (m == "static") o.schedule = Schedule::Static;
                else if (m == "dynamic") o.schedule = Schedule::Dynamic;
                else throw std::invalid_argument("--schedule expects static or dynamic");
            }
            else if (a == "--res") {
                if (std::sscanf(v, "%dx%d", &o.width, &o.height) != 2)
                    throw std::invalid_argument("--res expects WxH, e.g. 1920x1080");
            }
            else if (a == "--model") o.scene.model = v;
            else if (a == "--sphere") o.scene.sphereTriangles = parseInt(a, v);
            else if (a == "--instances") o.scene.instances = parseInt(a, v);
            else if (a == "--frames") o.frames = parseInt(a, v);
            else if (a == "--warmup") o.warmup = parseInt(a, v);
            else if (a == "--orbit") o.orbitDegrees = std::stof(v);
            else if (a == "--fov") o.fov = std::stof(v);
            else if (a == "--csv") o.csv = v;
            else if (a == "--dump") o.dump = v;
            else if (a == "--label") o.label = v;
            else if (a == "--shading") {
                std::string m = v;
                if (m == "flat") o.shading = Shading::Flat;
                else if (m == "smooth") o.shading = Shading::Smooth;
                else throw std::invalid_argument("--shading expects flat or smooth");
            }
            else if (a == "--textures") {
                std::string m = v;
                if (m == "on") o.textures = true;
                else if (m == "off") o.textures = false;
                else throw std::invalid_argument("--textures expects on or off");
            }
            else throw std::invalid_argument("unknown option " + a + " (see --help)");
        }
        if (o.width <= 0 || o.height <= 0) throw std::invalid_argument("resolution must be positive");
        if (o.frames <= 0 || o.warmup < 0) throw std::invalid_argument("--frames must be > 0 and --warmup >= 0");
        if (o.tileSize <= 0) throw std::invalid_argument("--tile-size must be > 0");
        if (o.threads < 0) throw std::invalid_argument("--threads must be >= 0");
        if (o.threads == 0) o.threads = std::max(1u, std::thread::hardware_concurrency());
        return o;
    }

    // Camera on a circle around the scene, slightly above it, framing the bounding sphere.
    FrameParams orbitCamera(const Scene& scene, float angleDeg, const Options& o) {
        const float fovRad = toRadians(o.fov);
        const float dist = scene.radius / std::sin(fovRad * 0.5f) * 1.05f;
        const float a = toRadians(angleDeg);
        Vec3 eye = scene.center + Vec3{std::sin(a) * dist, 0.25f * dist, std::cos(a) * dist};

        FrameParams p;
        p.nearPlane = std::max(0.01f, dist - 2.0f * scene.radius);
        p.farPlane = dist + 2.0f * scene.radius;
        Mat4 view = lookAt(eye, scene.center, {0.0f, 1.0f, 0.0f});
        Mat4 proj = project(o.fov, p.farPlane, p.nearPlane, static_cast<float>(o.width) / o.height);
        p.setTransforms(identity(), view, proj);
        p.shading = o.shading;
        p.textures = o.textures;
        return p;
    }

    double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    }

    template <typename F>
    std::vector<double> column(const std::vector<FrameStats>& s, F f) {
        std::vector<double> out;
        out.reserve(s.size());
        for (const auto& x : s) out.push_back(static_cast<double>(f(x)));
        return out;
    }

    const char* shadingName(Shading s) { return s == Shading::Flat ? "flat" : "smooth"; }

    std::string csvEscape(const std::string& s) {
        if (s.find_first_of(",\"\n") == std::string::npos) return s;
        std::string out = "\"";
        for (char c : s) out += (c == '"') ? std::string("\"\"") : std::string(1, c);
        return out + "\"";
    }
}

int main(int argc, char** argv) {
    try {
        Options o = parseArgs(argc, argv);

        Scene scene = buildScene(o.scene);
        const size_t numTris = scene.mesh.indices.size() / 3;

        BackendConfig cfg;
        cfg.threads = o.threads;
        cfg.tileSize = o.tileSize;
        cfg.schedule = o.schedule;
        auto backend = makeBackend(o.backend, cfg);

        const std::string schedule = backend->name() == "seq" ? "-" : scheduleName(o.schedule);
        std::printf("backend=%s threads=%d schedule=%s res=%dx%d scene=%s triangles=%zu vertices=%zu tile=%d shading=%s textures=%s frames=%d (+%d warmup)\n",
            backend->name().c_str(), backend->threads(), schedule.c_str(), o.width, o.height, scene.description.c_str(),
            numTris, scene.mesh.vertices.size(), o.tileSize, shadingName(o.shading), o.textures ? "on" : "off",
            o.frames, o.warmup);

        Framebuffer fb(o.width, o.height);
        std::vector<FrameStats> samples;
        samples.reserve(o.frames);
        for (int f = -o.warmup; f < o.frames; ++f) {
            float angle = f < 0 ? 0.0f : o.orbitDegrees * f / o.frames;
            FrameStats st;
            backend->render(scene.mesh, orbitCamera(scene, angle, o), fb, st);
            if (f >= 0) samples.push_back(st);
        }

        auto total = column(samples, [](const FrameStats& s) { return s.totalMs; });
        double med = median(total);
        double mean = std::accumulate(total.begin(), total.end(), 0.0) / total.size();
        double var = 0.0;
        for (double t : total) var += (t - mean) * (t - mean);
        double stddev = std::sqrt(var / total.size());
        double mn = *std::min_element(total.begin(), total.end());
        double mx = *std::max_element(total.begin(), total.end());
        double clearMed = median(column(samples, [](const FrameStats& s) { return s.clearMs; }));
        double xformMed = median(column(samples, [](const FrameStats& s) { return s.transformMs; }));
        double setupMed = median(column(samples, [](const FrameStats& s) { return s.setupMs; }));
        double binMed = median(column(samples, [](const FrameStats& s) { return s.binMs; }));
        double rasterMed = median(column(samples, [](const FrameStats& s) { return s.rasterMs; }));
        double visibleMed = median(column(samples, [](const FrameStats& s) { return s.visibleTriangles; }));

        std::printf("frame ms: median %.3f  mean %.3f  min %.3f  max %.3f  stddev %.3f  (%.1f fps)\n",
            med, mean, mn, mx, stddev, 1000.0 / med);
        std::printf("stage median ms: clear %.3f  transform %.3f  setup %.3f  bin %.3f  raster %.3f\n",
            clearMed, xformMed, setupMed, binMed, rasterMed);
        std::printf("visible triangles (median): %.0f of %zu\n", visibleMed, numTris);

        if (!o.dump.empty()) {
            if (!writePPM(o.dump, fb.color.data(), fb.width, fb.height))
                throw std::runtime_error("could not write " + o.dump);
            std::printf("wrote %s\n", o.dump.c_str());
        }

        if (!o.csv.empty()) {
            bool exists = static_cast<bool>(std::ifstream(o.csv));
            std::ofstream out(o.csv, std::ios::app);
            if (!out) throw std::runtime_error("could not open " + o.csv);
            if (!exists) {
                out << "label,backend,threads,schedule,width,height,scene,triangles,visible_triangles,tile_size,shading,textures,frames,warmup,"
                       "total_median_ms,total_mean_ms,total_min_ms,total_max_ms,total_stddev_ms,"
                       "clear_ms,transform_ms,setup_ms,bin_ms,raster_ms\n";
            }
            out << csvEscape(o.label) << ',' << backend->name() << ',' << backend->threads() << ',' << schedule << ','
                << o.width << ',' << o.height << ',' << csvEscape(scene.description) << ',' << numTris << ','
                << visibleMed << ',' << o.tileSize << ',' << shadingName(o.shading) << ','
                << (o.textures ? "on" : "off") << ',' << o.frames << ',' << o.warmup << ','
                << med << ',' << mean << ',' << mn << ',' << mx << ',' << stddev << ','
                << clearMed << ',' << xformMed << ',' << setupMed << ',' << binMed << ',' << rasterMed << '\n';
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
