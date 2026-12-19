// Image encoder of Muse-Glimmer 1.5 (GGUF "mmproj" file, projector type "muse-glimmer-1.5"): a 50-block ViT with
// learned position embeddings resized to the image, 2-D rotary positions and attention inside 32 x 32-patch windows
// on three blocks of four (every fourth block and the last attend globally); 2 x 2 patches are then gathered
// (pixel shuffle) and projected to the language model's width by a three-layer adapter.
// Follows llama.cpp's tools/mtmd implementation (models/muse-glimmer.cpp), still images only.
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include "vision.h"
#include "gguf.h"
#include "weights.h"
#include "kernels_vision_metal.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace mg {

namespace {

struct GemmArgs { uint32_t N, M, K, ldb, ldc, lda, pad1, pad2; };
struct LnArgs { uint32_t N, useAdd, inPlace; float eps; };
struct QkvArgs { uint32_t N, ldv; float qscale; uint32_t pad; };
struct SmArgs { uint32_t N, ldS, invOff, pad1; };
struct CvtArgs { uint32_t N, K, pad0, pad1; };
struct MergeArgs { uint32_t gw, gh, pad0, pad1; };

struct B {
    id<MTLBuffer> buf; size_t off;
    B(id<MTLBuffer> b, size_t o = 0) : buf(b), off(o) {}
};

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline uint16_t f32_to_f16(float f) { __fp16 h = (__fp16) f; uint16_t u; memcpy(&u, &h, 2); return u; }

// tensor data -> floats (every type dequant_range() of weights.h decodes)
void to_f32(const GGTensor & t, float * dst) {
    const size_t n = t.nelements();
    if (!dequant_supported(t.type))
        throw std::runtime_error("vision: unsupported tensor type " + std::to_string(t.type) + " for " + t.name);
    if (n % 256) throw std::runtime_error("vision: unexpected tensor size: " + t.name);
    dequant_range(t.type, t.data, 0, n, dst);
}

// Pillow's separable Lanczos resampling (three lobes, widened when shrinking, 22-bit fixed point), as llama.cpp
// uses it: rows first, then columns; a side that keeps its size is not filtered.
struct Resampler {
    int ksize = 0;
    std::vector<int> bounds;
    std::vector<int32_t> weights;
    Resampler(int inSize, int outSize) {
        const double scale = (double) inSize / outSize, fscale = std::max(1.0, scale), support = 3.0 * fscale;
        ksize = (int) std::ceil(support) * 2 + 1;
        bounds.resize((size_t) outSize * 2);
        weights.resize((size_t) outSize * ksize);
        std::vector<double> pre(ksize);
        auto sinc = [](double v) {
            if (v == 0.0) return 1.0;
            const double pv = v * 3.141592653589793238462643383279502884;
            return std::sin(pv) / pv;
        };
        auto filt = [&](double x) { return -3.0 <= x && x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0; };
        for (int xx = 0; xx < outSize; ++xx) {
            const double center = (xx + 0.5) * scale;
            int xmin = (int) (center - support + 0.5); if (xmin < 0) xmin = 0;
            int xmax = (int) (center + support + 0.5); if (xmax > inSize) xmax = inSize;
            xmax -= xmin;
            double ww = 0;
            for (int x = 0; x < xmax; ++x) { pre[x] = filt((x + xmin - center + 0.5) / fscale); ww += pre[x]; }
            for (int x = 0; x < ksize; ++x) {
                const double w = x < xmax ? (ww != 0.0 ? pre[x] / ww : pre[x]) : 0.0;
                weights[(size_t) xx * ksize + x] = (int32_t) (w * 4194304.0 + (w < 0 ? -0.5 : 0.5));
            }
            bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
        }
    }
};

inline uint8_t clip8(int v) { return (uint8_t) (v < 0 ? 0 : v > 255 ? 255 : v); }

std::vector<uint8_t> resize_lanczos(const uint8_t * src, int w, int h, int ow, int oh) {
    const Resampler rx(w, ow), ry(h, oh);
    std::vector<uint8_t> tmp((size_t) ow * h * 3), out((size_t) ow * oh * 3);
    const uint8_t * tp = tmp.data();
    uint8_t * tw = tmp.data(), * op = out.data();
    if (ow == w) memcpy(tw, src, tmp.size());
    else dispatch_apply((size_t) h, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t yy) {
        const uint8_t * row = src + yy * (size_t) w * 3;
        for (int xx = 0; xx < ow; ++xx) {
            const int32_t * k = &rx.weights[(size_t) xx * rx.ksize];
            const uint8_t * p = row + (size_t) rx.bounds[xx * 2] * 3;
            int32_t s0 = 1 << 21, s1 = 1 << 21, s2 = 1 << 21;
            for (int x = 0; x < rx.bounds[xx * 2 + 1]; ++x, p += 3) { s0 += p[0] * k[x]; s1 += p[1] * k[x]; s2 += p[2] * k[x]; }
            uint8_t * o = tw + (yy * (size_t) ow + xx) * 3;
            o[0] = clip8(s0 >> 22); o[1] = clip8(s1 >> 22); o[2] = clip8(s2 >> 22);
        }
    });
    if (oh == h) return tmp;
    dispatch_apply((size_t) oh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t yy) {
        const int32_t * k = &ry.weights[yy * (size_t) ry.ksize];
        const int ymin = ry.bounds[yy * 2], ycnt = ry.bounds[yy * 2 + 1];
        for (int xx = 0; xx < ow; ++xx) {
            int32_t s0 = 1 << 21, s1 = 1 << 21, s2 = 1 << 21;
            for (int y = 0; y < ycnt; ++y) {
                const uint8_t * p = tp + ((size_t) (ymin + y) * ow + xx) * 3;
                s0 += p[0] * k[y]; s1 += p[1] * k[y]; s2 += p[2] * k[y];
            }
            uint8_t * o = op + (yy * (size_t) ow + xx) * 3;
            o[0] = clip8(s0 >> 22); o[1] = clip8(s1 >> 22); o[2] = clip8(s2 >> 22);
        }
    });
    return out;
}

struct LayerV {
    id<MTLBuffer> qkv, out, up, down;     // FP16 weights; qkv = the rows of q, k and v
    size_t oLn1w, oLn1b, oLn2w, oLn2b, oQkvB, oOutB, oUpB, oDownB;   // float offsets into `small`
};

class VisionImpl : public Vision {
public:
    VisionImpl(const std::string & path, const VisionOptions & o);
    int dim() const override { return OUT; }
    int n_tokens(int w, int h) const override { int tw, th; target_size(w, h, &tw, &th); return (tw / (PS * MG)) * (th / (PS * MG)); }
    ImageEmbedding encode(const uint8_t * rgb, int w, int h) override;
    std::vector<uint8_t> decode(const uint8_t * data, size_t len, int * w, int * h) const override { return decode_image(data, len, w, h); }

private:
    VisionOptions opt;
    int VD = 0, VH = 0, VDH = 0, VF = 0, NL = 0, PS = 0, MG = 0, OUT = 0, GRID = 0, MMH = 0;
    static constexpr int SPARSE = 4;                    // blocks l with (l + 1) % SPARSE == 0, and the last, attend globally
    float eps = 1e-6f, mean[3] = {0.5f, 0.5f, 0.5f}, stdv[3] = {0.5f, 0.5f, 0.5f};
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;

    std::vector<LayerV> layers;
    id<MTLBuffer> wMM0, wMM1, wMM2, small;
    size_t oPreW = 0, oPreB = 0, oPostW = 0, oPostB = 0, oZeros = 0;
    std::vector<float> posEmbd, wPatch;                 // [GRID * GRID][VD], [VD][3 * PS * PS]

    int cap = 0, capS = 0;                              // positions the work buffers hold; side of the score buffers
    id<MTLBuffer> bX, bY, bP, bQ, bK, bVt, bS, bPr, bInv, bO, bT, bF, bFh, bRope, bPerm, bG, bG2, bG3, bOut;

    id<MTLBuffer> new_buf(size_t bytes);
    id<MTLBuffer> weight_f16(const GGUF & g, std::initializer_list<const char *> names, size_t rows, size_t K);
    id<MTLComputePipelineState> pipe(const char * name);
    void begin();
    void flush();
    template <typename T> void setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out);
    template <typename T> void groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t nthreads);
    template <typename T> void threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty);
    void gemm(B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc, uint32_t lda);
    void ensure(int N, int S);
    void target_size(int w, int h, int * tw, int * th) const;
    // MG_VPROF=1: time per stage (forces a GPU sync at each stage boundary)
    bool profOn = getenv("MG_VPROF") != nullptr;
    // MG_VDUMP=file: write the activations of an image, [i32 name length][name][i32 rows][i32 cols][floats] each
    // (rows in window order unless noted), for comparison with llama.cpp's
    FILE * dumpF = nullptr;
    void dump(const char * name, id<MTLBuffer> b, size_t rows, size_t cols, bool half = false) {
        if (!dumpF) return;
        flush();
        const int32_t nl = (int32_t) strlen(name), r = (int32_t) rows, c = (int32_t) cols;
        fwrite(&nl, 4, 1, dumpF); fwrite(name, 1, nl, dumpF); fwrite(&r, 4, 1, dumpF); fwrite(&c, 4, 1, dumpF);
        if (!half) { fwrite(b.contents, 4, rows * cols, dumpF); return; }
        std::vector<float> f(rows * cols);
        const __fp16 * h = (const __fp16 *) b.contents;
        for (size_t i = 0; i < f.size(); ++i) f[i] = (float) h[i];
        fwrite(f.data(), 4, f.size(), dumpF);
    }
    double profT = 0;
    std::map<std::string, double> profAcc;
    void prof(const char * label) {
        if (!profOn) return;
        flush();
        const double t = now_ms();
        profAcc[label] += t - profT;
        profT = t;
    }
};

id<MTLBuffer> VisionImpl::new_buf(size_t bytes) {
    bytes = (bytes + 16383) & ~(size_t) 16383;
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("vision: failed to allocate a " + std::to_string(bytes >> 20) + " MiB Metal buffer");
    return b;
}

// rows of one or more [rows_i][K] tensors, concatenated, as FP16
id<MTLBuffer> VisionImpl::weight_f16(const GGUF & g, std::initializer_list<const char *> names, size_t rows, size_t K) {
    id<MTLBuffer> b = new_buf(rows * K * 2);
    uint16_t * dst = (uint16_t *) b.contents;
    size_t at = 0;
    for (const char * nm : names) {
        const GGTensor & t = g.get(nm);
        const size_t n = t.nelements();
        if (t.dims.size() != 2 || t.dims[0] != K || n % 256 || at + n > rows * K) throw std::runtime_error(std::string("vision: unexpected shape for ") + nm);
        if (!dequant_supported(t.type))
            throw std::runtime_error("vision: unsupported tensor type " + std::to_string(t.type) + " for " + t.name);
        if (t.type == GG_F16) memcpy(dst + at, t.data, n * 2);
        else {
            const uint32_t type = t.type;
            const uint8_t * src = t.data;
            uint16_t * d = dst + at;
            const size_t chunk = 1 << 16;
            dispatch_apply((n + chunk - 1) / chunk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
                const size_t i0 = c * chunk, i1 = std::min(n, i0 + chunk);
                std::vector<float> f(i1 - i0);
                dequant_range(type, src, i0, i1, f.data());
                for (size_t i = i0; i < i1; ++i) d[i] = f32_to_f16(f[i - i0]);
            });
        }
        at += n;
    }
    if (at != rows * K) throw std::runtime_error("vision: unexpected weight size");
    return b;
}

VisionImpl::VisionImpl(const std::string & path, const VisionOptions & o) : opt(o) {
    const GGUF g(path);
    const std::string ptype = g.str("clip.vision.projector_type", g.str("clip.projector_type", ""));
    if (g.str("general.architecture", "") != "clip" || ptype != "muse-glimmer-1.5")
        throw std::runtime_error("vision: " + path + " is not a Muse-Glimmer 1.5 image encoder (projector type muse-glimmer-1.5)");
    VD = (int) g.u64("clip.vision.embedding_length");
    VF = (int) g.u64("clip.vision.feed_forward_length");
    VH = (int) g.u64("clip.vision.attention.head_count");
    NL = (int) g.u64("clip.vision.block_count");
    PS = (int) g.u64("clip.vision.patch_size");
    MG = (int) g.u64("clip.vision.spatial_merge_size", 2);
    OUT = (int) g.u64("clip.vision.projection_dim");
    eps = (float) g.f64("clip.vision.attention.layer_norm_epsilon", 1e-6);
    VDH = VD / VH;
    if (VD % VH || VDH % 4 || VD % 256 || VF % 256 || MG != 2 || PS <= 0 || NL <= 0) throw std::runtime_error("vision: unsupported encoder dimensions");
    for (int c = 0; c < 3; ++c) {
        if (g.has("clip.vision.image_mean")) mean[c] = (float) g.f64_array("clip.vision.image_mean").at(c);
        if (g.has("clip.vision.image_std")) stdv[c] = (float) g.f64_array("clip.vision.image_std").at(c);
    }
    opt.max_tokens = std::max(1, std::min(opt.max_tokens, 4096));

    dev = MTLCreateSystemDefaultDevice();
    if (!dev) throw std::runtime_error("vision: no Metal device");
    queue = [dev newCommandQueue];
    NSString * src = [[NSString alloc] initWithBytes:kernels_vision_metal_src length:kernels_vision_metal_src_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions * co = [MTLCompileOptions new];
    co.languageVersion = MTLLanguageVersion4_0;
    co.mathMode = MTLMathModeSafe;
    co.preprocessorMacros = @{@"VD": @(VD), @"VH": @(VH), @"VDH": @(VDH), @"VF": @(VF), @"VMG": @(MG)};
    NSError * err = nil;
    lib = [dev newLibraryWithSource:src options:co error:&err];
    if (!lib) throw std::runtime_error(std::string("vision: GPU kernel compilation failed: ") + err.localizedDescription.UTF8String);

    // the adapter: mm.0 -> gelu -> mm.1 -> gelu -> mm.2, no biases
    const GGTensor & m0 = g.get("mm.0.weight"), & m1 = g.get("mm.1.weight"), & m2 = g.get("mm.2.weight");
    const size_t MIN = (size_t) MG * MG * VD;
    if (m0.dims.size() != 2 || m0.dims[0] != MIN || m1.dims.size() != 2 || m1.dims[0] != m0.dims[1] || m1.dims[1] != m0.dims[1] ||
        m2.dims.size() != 2 || m2.dims[0] != m1.dims[1] || m2.dims[1] != (uint64_t) OUT || m0.dims[1] % 4 || OUT % 4 ||
        g.find("mm.0.bias") || g.find("mm.1.bias") || g.find("mm.2.bias") || g.find("v.patch_embd.bias"))
        throw std::runtime_error("vision: unexpected projector shape");
    MMH = (int) m0.dims[1];

    // small float tensors
    std::vector<float> sm;
    auto put = [&](const std::string & name, size_t n) {
        const size_t at = sm.size();
        sm.resize(at + n, 0.0f);
        if (name.empty()) return at;
        const GGTensor & t = g.get(name);
        if (t.nelements() != n) throw std::runtime_error("vision: unexpected shape for " + name);
        to_f32(t, sm.data() + at);
        return at;
    };
    oPreW = put("v.pre_ln.weight", VD); oPreB = put("v.pre_ln.bias", VD);
    oPostW = put("v.post_ln.weight", VD); oPostB = put("v.post_ln.bias", VD);
    oZeros = put("", (size_t) std::max(VD, MMH));
    layers.resize(NL);
    for (int l = 0; l < NL; ++l) {
        LayerV & L = layers[l];
        const std::string p = "v.blk." + std::to_string(l) + ".";
        L.oLn1w = put(p + "ln1.weight", VD); L.oLn1b = put(p + "ln1.bias", VD);
        L.oLn2w = put(p + "ln2.weight", VD); L.oLn2b = put(p + "ln2.bias", VD);
        L.oQkvB = put(p + "attn_q.bias", VD); put(p + "attn_k.bias", VD); put(p + "attn_v.bias", VD);
        L.oOutB = put(p + "attn_out.bias", VD);
        L.oUpB = put(p + "ffn_up.bias", VF); L.oDownB = put(p + "ffn_down.bias", VD);
        const std::string q = p + "attn_q.weight", k = p + "attn_k.weight", v = p + "attn_v.weight";
        const std::string ow = p + "attn_out.weight", up = p + "ffn_up.weight", dn = p + "ffn_down.weight";
        L.qkv = weight_f16(g, {q.c_str(), k.c_str(), v.c_str()}, 3 * (size_t) VD, VD);
        L.out = weight_f16(g, {ow.c_str()}, VD, VD);
        L.up = weight_f16(g, {up.c_str()}, VF, VD);
        L.down = weight_f16(g, {dn.c_str()}, VD, VF);
    }
    wMM0 = weight_f16(g, {"mm.0.weight"}, MMH, MIN);
    wMM1 = weight_f16(g, {"mm.1.weight"}, MMH, MMH);
    wMM2 = weight_f16(g, {"mm.2.weight"}, OUT, MMH);
    small = new_buf(sm.size() * 4);
    memcpy(small.contents, sm.data(), sm.size() * 4);

    // A still image is the same frame twice, so the two temporal slices of the patch kernel are summed.  The
    // patch embedding runs on the CPU in single precision (it is small, and its error would pass through every block).
    {
        const size_t n = (size_t) VD * 3 * PS * PS;
        const GGTensor & p0 = g.get("v.patch_embd.weight"), & p1 = g.get("v.patch_embd.weight.1");
        if (p0.nelements() != n || p1.nelements() != n) throw std::runtime_error("vision: unexpected patch embedding shape");
        std::vector<float> b(n);
        wPatch.resize(n);
        to_f32(p0, wPatch.data()); to_f32(p1, b.data());
        for (size_t i = 0; i < n; ++i) wPatch[i] += b[i];
    }
    const GGTensor & pos = g.get("v.position_embd.weight");
    GRID = (int) std::lround(std::sqrt((double) (pos.nelements() / VD)));
    if (pos.nelements() != (size_t) GRID * GRID * VD || GRID < 1) throw std::runtime_error("vision: unexpected position embedding shape");
    posEmbd.resize(pos.nelements());
    to_f32(pos, posEmbd.data());
    if (getenv("MG_VDUMP")) dumpF = fopen(getenv("MG_VDUMP"), "wb");
    if (opt.verbose) fprintf(stderr, "vision: %d-block encoder loaded (%d wide, %d-pixel patches, up to %d tokens per image)\n", NL, VD, PS, opt.max_tokens);
}

id<MTLComputePipelineState> VisionImpl::pipe(const char * name) {
    auto it = pipes.find(name);
    if (it != pipes.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) throw std::runtime_error(std::string("vision: missing kernel ") + name);
    NSError * err = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) throw std::runtime_error(std::string("vision: pipeline ") + name + ": " + err.localizedDescription.UTF8String);
    pipes[name] = ps;
    return ps;
}

void VisionImpl::begin() {
    if (!cb) { cb = [queue commandBuffer]; enc = [cb computeCommandEncoder]; }
}

void VisionImpl::flush() {
    if (!cb) return;
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const bool bad = cb.status == MTLCommandBufferStatusError;
    const std::string msg = bad && cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
    cb = nil; enc = nil;
    if (bad) throw std::runtime_error("vision: GPU command buffer failed: " + msg);
}

template <typename T>
void VisionImpl::setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out) {
    begin();
    id<MTLComputePipelineState> ps = pipe(name);
    [enc setComputePipelineState:ps];
    [enc setBytes:&args length:sizeof(T) atIndex:0];
    int i = 1;
    for (const B & b : bufs) [enc setBuffer:b.buf offset:b.off atIndex:i++];
    *out = ps;
}

template <typename T>
void VisionImpl::groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t nthreads) {
    if (gx == 0 || gy == 0) return;
    id<MTLComputePipelineState> ps;
    setup(name, args, bufs, &ps);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
}

template <typename T>
void VisionImpl::threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty) {
    if (tx == 0 || ty == 0) return;
    id<MTLComputePipelineState> ps;
    setup(name, args, bufs, &ps);
    const size_t w = ps.threadExecutionWidth, h = std::max<size_t>(1, ps.maxTotalThreadsPerThreadgroup / w);
    [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(std::min(w, tx), std::min(h, ty), 1)];
}

void VisionImpl::gemm(B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc, uint32_t lda) {
    GemmArgs a{N, M, K, ldb, ldc, lda, 0, 0};
    groups("v_gemm_hh", a, {bB, bA, bC}, (M + 63) / 64, (N + 63) / 64, 128);
}

// work buffers for N patches; S = the largest number of patches that attend to each other
void VisionImpl::ensure(int N, int S) {
    if (S > capS) {
        capS = 0;
        bS = nil; bPr = nil;
        bS = new_buf((size_t) S * S * 4); bPr = new_buf((size_t) S * S * 2);
        capS = S;
    }
    if (N <= cap) return;
    cap = 0;
    const size_t n = (size_t) N, T = n / ((size_t) MG * MG) + 1, MIN = (size_t) MG * MG * VD;
    bX = new_buf(n * VD * 4);
    bY = new_buf(n * VD * 2); bP = new_buf(n * 3 * VD * 4);
    bQ = new_buf(n * VD * 2); bK = new_buf(n * VD * 2); bVt = new_buf(n * VD * 2);
    bInv = new_buf(n * VH * 4);
    bO = new_buf(n * VD * 4); bT = new_buf(n * VD * 4); bF = new_buf(n * VF * 4); bFh = new_buf(n * VF * 2);
    bRope = new_buf(n * VDH * 4); bPerm = new_buf(n * 4);
    bG = new_buf(T * MIN * 2); bG2 = new_buf(T * MMH * 4); bG3 = new_buf(T * MMH * 2); bOut = new_buf(T * OUT * 4);
    cap = N;
}

// The size an image is resized to (a stretch): a grid of whole output tokens (PS * MG pixels a side) of at most
// max_tokens cells whose aspect ratio is the closest to the image's, as the reference preprocessing chooses it
// (transformers' get_aspect_ratio_preserving_size).  Small images are not scaled up.
void VisionImpl::target_size(int w, int h, int * tw, int * th) const {
    const int cell = PS * MG, maxTok = opt.max_tokens;
    double nph = (double) h / cell, npw = (double) w / cell;
    const double ratio = nph > 0.0 ? npw / nph : 1.0;
    if (nph * npw > (double) maxTok) {
        nph = std::sqrt((double) maxTok / ratio);
        npw = nph * ratio;
    }
    const int hs[2] = {(int) std::floor(nph), (int) std::ceil(nph)}, ws[2] = {(int) std::floor(npw), (int) std::ceil(npw)};
    const double ar = (double) h / (double) w;
    int bh = -1, bw = -1;
    double bd = 0.0;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            const int ph = hs[a], pw = ws[b];
            if (ph < 1 || pw < 1 || (int64_t) ph * pw > maxTok) continue;
            const double d = std::fabs((double) ph / (double) pw - ar);
            if (bh < 0 || d < bd || (d == bd && ph * pw > bh * bw)) { bh = ph; bw = pw; bd = d; }
        }
    if (bh < 0) { bh = std::max(1, (int) std::lround(nph)); bw = std::max(1, (int) std::lround(npw)); }
    *tw = bw * cell; *th = bh * cell;
}

ImageEmbedding VisionImpl::encode(const uint8_t * rgb, int w, int h) {
    const double t0 = now_ms();
    if (w <= 0 || h <= 0) throw std::runtime_error("vision: empty image");
    int W, H;
    target_size(w, h, &W, &H);
    std::vector<uint8_t> resized;
    if (W != w || H != h) { resized = resize_lanczos(rgb, w, h, W, H); rgb = resized.data(); }
    w = W; h = H;
    const int gw = W / PS, gh = H / PS, N = gw * gh, PK = 3 * PS * PS;
    const int tw = gw / MG, thh = gh / MG, T = tw * thh;
    if (N > 4096 * MG * MG) throw std::runtime_error("vision: image too large");

    // Window order: the patches of each GRID x GRID window of the patch grid are contiguous (row-major inside a
    // window, windows row-major); the whole encoder runs in this order.
    std::vector<int32_t> perm; perm.reserve(N);
    std::vector<std::pair<int, int>> wins;               // (first row, rows) of each window
    for (int wy = 0; wy * GRID < gh; ++wy)
        for (int wx = 0; wx * GRID < gw; ++wx) {
            const int first = (int) perm.size();
            for (int y = wy * GRID; y < std::min(gh, (wy + 1) * GRID); ++y)
                for (int x = wx * GRID; x < std::min(gw, (wx + 1) * GRID); ++x) perm.push_back(y * gw + x);
            wins.push_back({first, (int) perm.size() - first});
        }
    const std::vector<std::pair<int, int>> whole{{0, N}};
    // global attention needs N x N scores; with a single window every block is the same
    ensure(N, N);
    {
        uint32_t * inv = (uint32_t *) bPerm.contents;
        for (int i = 0; i < N; ++i) inv[perm[i]] = (uint32_t) i;
    }
    const int32_t * permp = perm.data();

    // patches: normalised pixels
    std::vector<float> patches((size_t) N * PK);
    {
        float * pp = patches.data();
        const int ps = PS;
        const float * meanp = mean, * stdp = stdv;
        dispatch_apply((size_t) N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            const int px = permp[i] % gw, py = permp[i] / gw;
            float * o = pp + i * (size_t) PK;
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < ps; ++ky)
                    for (int kx = 0; kx < ps; ++kx) {
                        const int x = px * ps + kx, y = py * ps + ky;
                        o[(c * ps + ky) * ps + kx] = ((float) rgb[((size_t) y * w + x) * 3 + c] / 255.0f - meanp[c]) / stdp[c];
                    }
        });
    }
    // x starts as the position embeddings resized to the patch grid (bilinear, pixel centres aligned, as ggml's
    // interpolation); the patch embeddings are added to them.  (The reference swaps the two axes for the older "muse-glimmer" encoder
    // only, not for 1.5.)
    {
        float * pos = (float *) bX.contents;
        const int G = GRID, VDl = VD;
        const float * pe = posEmbd.data();
        const float sf0 = (float) gw / (float) G, sf1 = (float) gh / (float) G;
        dispatch_apply((size_t) N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            const int i0 = permp[i] % gw, i1 = permp[i] / gw;
            const float fy = ((float) i1 + 0.5f) / sf1 - 0.5f;
            int y0 = (int) std::floor(fy), y1 = y0 + 1;
            y0 = std::max(0, std::min(y0, G - 1)); y1 = std::max(0, std::min(y1, G - 1));
            const float dy = std::max(0.0f, std::min(fy - (float) y0, 1.0f));
            const float fx = ((float) i0 + 0.5f) / sf0 - 0.5f;
            int x0 = (int) std::floor(fx), x1 = x0 + 1;
            x0 = std::max(0, std::min(x0, G - 1)); x1 = std::max(0, std::min(x1, G - 1));
            const float dx = std::max(0.0f, std::min(fx - (float) x0, 1.0f));
            const float * a = pe + ((size_t) y0 * G + x0) * VDl, * b = pe + ((size_t) y0 * G + x1) * VDl;
            const float * c = pe + ((size_t) y1 * G + x0) * VDl, * d = pe + ((size_t) y1 * G + x1) * VDl;
            float * o = pos + i * (size_t) VDl;
            for (int k = 0; k < VDl; ++k)
                o[k] = a[k] * (1 - dx) * (1 - dy) + b[k] * dx * (1 - dy) + c[k] * (1 - dx) * dy + d[k] * dx * dy;
        });
    }
    // rotary table: dims (2j, 2j + 1) of a head are pair j; the first half of the pairs turns with the column,
    // the second half with the row, both counted from 1
    {
        float * r = (float *) bRope.contents;
        const int half = VDH / 2, nf = half / 2;
        std::vector<float> freq(nf);
        const float scale = std::pow(10000.0f, -2.0f / (float) half);
        float th = 1.0f;
        for (int i = 0; i < nf; ++i) { freq[i] = th; th *= scale; }
        for (int n = 0; n < N; ++n) {
            const float posx = (float) (perm[n] % gw + 1), posy = (float) (perm[n] / gw + 1);
            for (int j = 0; j < half; ++j) {
                const float ang = (j < nf ? posx : posy) * freq[j % nf];
                r[(size_t) n * VDH + 2 * j] = std::cos(ang);
                r[(size_t) n * VDH + 2 * j + 1] = std::sin(ang);
            }
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, VD, PK, 1.0f, patches.data(), PK, wPatch.data(), PK, 1.0f,
                (float *) bX.contents, VD);
    if (profOn) { profAcc.clear(); profAcc["cpu prep"] = now_ms() - t0; profT = now_ms(); }

    const uint32_t uN = (uint32_t) N, uD = (uint32_t) VD;
    const CvtArgs cD{uN, uD, 0, 0}, cF{uN, (uint32_t) VF, 0, 0};
    B zeros(small, oZeros * 4);
    dump("after_sp_perm", bX, N, VD);
    LnArgs lnIn{uN, 0, 1, eps};
    groups("v_ln", lnIn, {B(bX), B(bX), B(small, oPreW * 4), B(small, oPreB * 4), B(bY)}, N, 1, 32);
    dump("pre_ln", bX, N, VD);
    prof("norm");
    for (int l = 0; l < NL; ++l) {
        const LayerV & L = layers[l];
        const bool global = l == NL - 1 || (l + 1) % SPARSE == 0;
        const std::vector<std::pair<int, int>> & segs = global ? whole : wins;
        LnArgs ln{uN, 0, 0, eps};
        groups("v_ln", ln, {B(bX), B(bX), B(small, L.oLn1w * 4), B(small, L.oLn1b * 4), B(bY)}, N, 1, 32);
        prof("norm");
        gemm(B(bY), B(L.qkv), B(bP), uN, 3 * uD, uD, uD, 3 * uD, uD);
        prof("gemm qkv");
        QkvArgs qa{uN, uN, 1.0f / std::sqrt((float) VDH), 0};
        threads("v_qkv", qa, {B(bP), B(small, L.oQkvB * 4), B(bRope), B(bQ), B(bK), B(bVt)}, (size_t) VD / 4, N);
        prof("qkv prep");
        // a segment's patches attend to each other: scores, softmax and the product with the values per head
        for (int hd = 0; hd < VH; ++hd)
            for (const auto & sg : segs) {
                const uint32_t n = (uint32_t) sg.second;
                const size_t ho = ((size_t) hd * N + sg.first) * VDH * 2;
                gemm(B(bQ, ho), B(bK, ho), B(bS), n, n, (uint32_t) VDH, (uint32_t) VDH, n, (uint32_t) VDH);
                prof("attn scores");
                SmArgs sa{n, n, (uint32_t) (hd * N + sg.first), 0};
                groups("v_softmax", sa, {B(bS), B(bPr), B(bInv)}, n, 1, 32);
                prof("attn softmax");
                gemm(B(bPr), B(bVt, ((size_t) hd * VDH * N + sg.first) * 2), B(bO, ((size_t) sg.first * VD + (size_t) hd * VDH) * 4),
                     n, (uint32_t) VDH, n, n, uD, uN);
                prof("attn values");
            }
        threads("v_attn_out", cD, {B(bO), B(bInv), B(bY)}, (size_t) VD / 4, N);
        gemm(B(bY), B(L.out), B(bT), uN, uD, uD, uD, uD, uD);
        threads("v_res", cD, {B(bT), B(small, L.oOutB * 4), B(bX)}, (size_t) VD / 4, N);
        prof("attn out");
        groups("v_ln", ln, {B(bX), B(bX), B(small, L.oLn2w * 4), B(small, L.oLn2b * 4), B(bY)}, N, 1, 32);
        prof("norm");
        gemm(B(bY), B(L.up), B(bF), uN, (uint32_t) VF, uD, uD, (uint32_t) VF, uD);
        prof("ffn up");
        threads("v_gelu", cF, {B(bF), B(small, L.oUpB * 4), B(bFh)}, (size_t) VF / 4, N);
        prof("ffn gelu");
        gemm(B(bFh), B(L.down), B(bT), uN, uD, (uint32_t) VF, (uint32_t) VF, uD, (uint32_t) VF);
        threads("v_res", cD, {B(bT), B(small, L.oDownB * 4), B(bX)}, (size_t) VD / 4, N);
        prof("ffn down");
        if (dumpF) { const std::string nm = "layer_out-" + std::to_string(l); dump(nm.c_str(), bX, N, VD); }
        // keep the command buffers of a big image short
        if (N > 4096 && l % 2 == 1) flush();
    }
    const uint32_t MIN = (uint32_t) (MG * MG * VD), uT = (uint32_t) T, uH = (uint32_t) MMH;
    groups("v_ln", lnIn, {B(bX), B(bX), B(small, oPostW * 4), B(small, oPostB * 4), B(bY)}, N, 1, 32);
    dump("post_ln", bX, N, VD);
    MergeArgs ma{(uint32_t) gw, (uint32_t) gh, 0, 0};
    threads("v_merge", ma, {B(bX), B(bPerm), B(bG)}, (size_t) VD, T);
    dump("encoder_out", bG, T, MIN, true);
    const CvtArgs cM{uT, uH, 1, 0};
    gemm(B(bG), B(wMM0), B(bG2), uT, uH, MIN, MIN, uH, MIN);
    threads("v_gelu", cM, {B(bG2), zeros, B(bG3)}, (size_t) MMH / 4, T);
    gemm(B(bG3), B(wMM1), B(bG2), uT, uH, uH, uH, uH, uH);
    threads("v_gelu", cM, {B(bG2), zeros, B(bG3)}, (size_t) MMH / 4, T);
    gemm(B(bG3), B(wMM2), B(bOut), uT, (uint32_t) OUT, uH, uH, (uint32_t) OUT, uH);
    flush();
    if (dumpF) fflush(dumpF);
    if (profOn) {
        profAcc["projector"] += now_ms() - profT;
        for (auto & kv : profAcc) fprintf(stderr, "[vprof] %-14s %8.1f ms\n", kv.first.c_str(), kv.second);
    }

    ImageEmbedding e;
    e.nx = tw; e.ny = thh; e.dim = OUT;
    e.data.resize((size_t) T * OUT);
    memcpy(e.data.data(), bOut.contents, e.data.size() * 4);
    e.ms = now_ms() - t0;
    if (opt.verbose) fprintf(stderr, "vision: %d x %d image -> %d x %d tokens in %.0f ms\n", w, h, tw, thh, e.ms);
    return e;
}

}  // namespace

std::unique_ptr<Vision> Vision::create(const std::string & mmproj_path, const VisionOptions & opt) {
    @autoreleasepool { return std::make_unique<VisionImpl>(mmproj_path, opt); }
}

std::vector<uint8_t> decode_image(const uint8_t * data, size_t len, int * width, int * height) {
    @autoreleasepool {
        CFDataRef cf = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data, (CFIndex) len, kCFAllocatorNull);
        CGImageSourceRef src = cf ? CGImageSourceCreateWithData(cf, nullptr) : nullptr;
        CGImageRef img = src ? CGImageSourceCreateImageAtIndex(src, 0, nullptr) : nullptr;
        if (src) CFRelease(src);
        if (cf) CFRelease(cf);
        if (!img) throw std::runtime_error("could not decode the image");
        const size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
        if (w == 0 || h == 0 || w > 32768 || h > 32768 || w * h > ((size_t) 1 << 26)) { CGImageRelease(img); throw std::runtime_error("unsupported image size"); }
        std::vector<uint8_t> rgba(w * h * 4, 255);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = CGBitmapContextCreate(rgba.data(), w, h, 8, w * 4, cs, (CGBitmapInfo) kCGImageAlphaNoneSkipLast | kCGBitmapByteOrderDefault);
        CGColorSpaceRelease(cs);
        if (!ctx) { CGImageRelease(img); throw std::runtime_error("could not decode the image"); }
        CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
        CGContextFillRect(ctx, CGRectMake(0, 0, (CGFloat) w, (CGFloat) h));
        CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat) w, (CGFloat) h), img);
        CGContextRelease(ctx);
        CGImageRelease(img);
        std::vector<uint8_t> rgb(w * h * 3);
        for (size_t i = 0; i < w * h; ++i) { rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2]; }
        *width = (int) w; *height = (int) h;
        return rgb;
    }
}

}  // namespace mg
