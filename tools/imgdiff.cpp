// Compares two PPM images rendered by different backends.
//
//   ./imgdiff reference.ppm candidate.ppm [--tolerance N] [--max-pixels N]
//
// A pixel "differs" if any channel differs by more than the tolerance (default 0).
// Exits 0 if at most --max-pixels pixels differ (default 0), 1 otherwise, 2 on error.

#include "my_renderer/image.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::vector<std::string> files;
    int tolerance = 0;
    long maxPixels = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tolerance" && i + 1 < argc) tolerance = std::atoi(argv[++i]);
        else if (a == "--max-pixels" && i + 1 < argc) maxPixels = std::atol(argv[++i]);
        else files.push_back(a);
    }
    if (files.size() != 2) {
        std::fprintf(stderr, "usage: %s a.ppm b.ppm [--tolerance N] [--max-pixels N]\n", argv[0]);
        return 2;
    }

    std::vector<uint32_t> a, b;
    int aw, ah, bw, bh;
    if (!my_renderer::readPPM(files[0], a, aw, ah)) { std::fprintf(stderr, "cannot read %s\n", files[0].c_str()); return 2; }
    if (!my_renderer::readPPM(files[1], b, bw, bh)) { std::fprintf(stderr, "cannot read %s\n", files[1].c_str()); return 2; }
    if (aw != bw || ah != bh) {
        std::fprintf(stderr, "size mismatch: %dx%d vs %dx%d\n", aw, ah, bw, bh);
        return 1;
    }

    long differing = 0;
    int maxDelta = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        int worst = 0;
        for (int shift = 0; shift <= 16; shift += 8) {
            int ca = (a[i] >> shift) & 0xFF;
            int cb = (b[i] >> shift) & 0xFF;
            worst = std::max(worst, std::abs(ca - cb));
        }
        maxDelta = std::max(maxDelta, worst);
        if (worst > tolerance) ++differing;
    }

    std::printf("%ld of %zu pixels differ (tolerance %d), max channel delta %d\n",
        differing, a.size(), tolerance, maxDelta);
    return differing <= maxPixels ? 0 : 1;
}
