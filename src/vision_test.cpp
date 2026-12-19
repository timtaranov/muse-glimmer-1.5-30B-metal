// Developer tool for the image encoder.
//   vision-test MMPROJ IMAGE [--ref FILE] [--out FILE] [--ppm FILE] [--max-tokens N] [--repeat N]
// IMAGE is any file ImageIO reads, or a binary PPM (used as is).  --ref compares with the embeddings in a dump
// written by ref/tools/ref_mtmd.cpp; --ppm writes the decoded pixels; --out writes [i32 n][i32 dim][floats];
// --repeat 0 only decodes.  MG_VPROF=1 prints the time per stage, MG_VDUMP=file writes the activations (vision.mm).
#include "vision.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s mmproj.gguf image [--ref f] [--out f] [--ppm f] [--max-tokens n] [--repeat n]\n", argv[0]); return 1; }
    std::string ref, out, ppm; int maxTok = 1024, repeat = 1;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ref") ref = argv[++i];
        else if (a == "--out") out = argv[++i];
        else if (a == "--ppm") ppm = argv[++i];
        else if (a == "--max-tokens") maxTok = atoi(argv[++i]);
        else if (a == "--repeat") repeat = atoi(argv[++i]);
    }
    try {
        std::ifstream f(argv[2], std::ios::binary);
        if (!f) { fprintf(stderr, "cannot open %s\n", argv[2]); return 1; }
        std::stringstream ss; ss << f.rdbuf();
        const std::string bytes = ss.str();
        std::vector<uint8_t> rgb; int w = 0, h = 0;
        if (bytes.compare(0, 2, "P6") == 0) {
            std::istringstream hs(bytes);
            std::string magic; int maxv = 0;
            hs >> magic >> w >> h >> maxv; hs.get();
            rgb.assign(bytes.begin() + (long) hs.tellg(), bytes.begin() + (long) hs.tellg() + (long) w * h * 3);
        } else {
            rgb = mg::decode_image((const uint8_t *) bytes.data(), bytes.size(), &w, &h);
        }
        if (!ppm.empty()) {
            FILE * o = fopen(ppm.c_str(), "wb");
            fprintf(o, "P6\n%d %d\n255\n", w, h); fwrite(rgb.data(), 1, rgb.size(), o); fclose(o);
        }
        if (repeat <= 0) return 0;
        mg::VisionOptions vo; vo.max_tokens = maxTok; vo.verbose = true;
        auto v = mg::Vision::create(argv[1], vo);
        mg::ImageEmbedding e;
        for (int r = 0; r < repeat; ++r) e = v->encode(rgb.data(), w, h);
        printf("image %d x %d -> %d x %d = %d tokens of %d, %.1f ms\n", w, h, e.nx, e.ny, e.nx * e.ny, e.dim, e.ms);
        if (!out.empty()) {
            FILE * o = fopen(out.c_str(), "wb");
            const int32_t hdr[2] = {e.nx * e.ny, e.dim};
            fwrite(hdr, 4, 2, o); fwrite(e.data.data(), 4, e.data.size(), o); fclose(o);
        }
        if (!ref.empty()) {
            FILE * r = fopen(ref.c_str(), "rb"); int32_t nch = 0;
            if (!r || fread(&nch, 4, 1, r) != 1) { fprintf(stderr, "bad ref\n"); return 1; }
            for (int c = 0; c < nch; ++c) {
                int32_t hdr[2]; if (fread(hdr, 4, 2, r) != 2) return 1;
                if (hdr[0] == 0) { fseek(r, (long) hdr[1] * 4, SEEK_CUR); continue; }
                int32_t dim; if (fread(&dim, 4, 1, r) != 1) return 1;
                std::vector<float> x((size_t) hdr[1] * dim);
                if (fread(x.data(), 4, x.size(), r) != x.size()) return 1;
                if (x.size() != e.data.size()) { printf("ref: %d tokens of %d - sizes differ\n", hdr[1], dim); return 1; }
                double d2 = 0, r2 = 0, mx = 0;
                for (size_t i = 0; i < x.size(); ++i) { const double d = e.data[i] - x[i]; d2 += d * d; r2 += (double) x[i] * x[i]; mx = std::max(mx, fabs(d)); }
                printf("vs ref: rel.rms %.5f  max|d| %.4f  ref.rms %.4f\n", sqrt(d2 / r2), mx, sqrt(r2 / (double) x.size()));
                // per token: the encoder amplifies rounding differences in a few tokens, which then dominate the total
                std::vector<double> tok((size_t) hdr[1]);
                for (int t = 0; t < hdr[1]; ++t) {
                    double td = 0, tr = 0;
                    for (int i = 0; i < dim; ++i) { const double xr = x[(size_t) t * dim + i], d = e.data[(size_t) t * dim + i] - xr; td += d * d; tr += xr * xr; }
                    tok[t] = sqrt(td / tr);
                }
                std::sort(tok.begin(), tok.end());
                const size_t over = (size_t) (tok.end() - std::upper_bound(tok.begin(), tok.end(), 0.1));
                printf("        per token: median %.5f  90%% %.5f  max %.5f  above 0.1: %zu of %zu\n", tok[tok.size() / 2], tok[tok.size() * 9 / 10], tok.back(), over, tok.size());
            }
            fclose(r);
        }
    } catch (const std::exception & ex) { fprintf(stderr, "error: %s\n", ex.what()); return 1; }
    return 0;
}
