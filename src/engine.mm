// Muse-Glimmer-1.5-30B inference engine for Apple silicon (Metal).
//
// Two execution paths share one set of weights and one attention cache:
//   * prefill - batched prompt processing built on Metal Performance Primitives GEMM.  The packed weights of
//               a layer are expanded to FP16 into a scratch buffer right before the layer runs.
//   * decode  - generation with bandwidth-bound mat-vec kernels straight from the packed weights.  A pass
//               evaluates up to 16 tokens while reading the weights once, which is used for speculative
//               decoding: the model's DFlash drafter proposes the following tokens and the pass verifies them.
//               append() only consumes a draft when the caller's token equals it, so the output is exactly
//               what token-by-token decoding would produce.
//
// Architecture (GGUF arch "muse-glimmer"): 52 blocks of attention + dense SwiGLU FFN, width 6656.  Attention has
// 32 query heads and 2 KV heads of 128, q/k rmsnorm, a sigmoid gate on its output, and a norm after each
// sub-layer.  Three of every four blocks see only the last 2048 positions and use rotary positions; every
// fourth sees everything and has no positional signal.  The embeddings are normalized, the logits scaled and
// soft-capped.
//
// The drafter (GGUF arch "dflash", DFlash2 variant) is a 5-block non-causal model of the same width.  Its
// attention cache holds, for every position, keys and values computed from the hidden states the target had
// at 5 of its layers.  One pass over [last token, MASK x n] yields 16 candidates per position, and a low-rank
// pairwise "selector" picks a chain through them.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>

#include "engine.h"
#include "gguf.h"
#include "weights.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mach/mach.h>
#include <mach/task_info.h>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>
#include <queue>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "kernels_metal.h"   // generated: kernels_metal_src[] / kernels_metal_src_len

namespace mg {

namespace {

// some files store every tensor with four dimensions
bool is2d(const GGTensor & t) {
    if (t.dims.size() < 2) return false;
    for (size_t i = 2; i < t.dims.size(); ++i) if (t.dims[i] != 1) return false;
    return true;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- argument structs (must match kernels.metal) -------------------------------------------------
struct XArgs { uint32_t rows, K, dstRow0, dstStep; };
struct XHadArgs { uint32_t rows, K, ks, row0; };
struct GemmArgs { uint32_t N, M, K, ldb, ldc, pad0, pad1, pad2; };
struct GemmSArgs { uint32_t N, M, K, ldb, ldc, k0, ks, acc; };
struct GemmI8Args { uint32_t N, M, K, ldc, k0, ks, nb, acc; };
struct QuantHQ8Args { uint32_t N, K, KS, pad; };
struct NormArgs { uint32_t N; float eps; uint32_t addMode; float eps2; uint32_t wantF, ldo, tapLd, pad; };
struct ActArgs { uint32_t N, pad0, pad1, pad2; };
struct CapArgs { uint32_t n; float scale, cap; uint32_t pad; };
struct APrepArgs { uint32_t N, pos0, ldp, u0, qOff, kOff, vOff, nKV, rope; float qscale, eps; uint32_t pad; };
struct AttnArgs { uint32_t N, pos0, ldp, gateOff, nKV, win, pad0, pad1; };
struct DAttnArgs { uint32_t pos0, nChunks, chunkKeys, kBase, nKV, win, causal, ldp, ldo, gateOff, hasGate, tree; };
struct MvArgs { uint32_t K, ldx, ldy, Bn; };
struct ConvArgs { uint32_t N, side, group, kernel, ldd, ldo, wantH, wantF; };
struct TopKArgs { uint32_t vocab, K, pad0, pad1; };
struct CompactMove { uint32_t srcPos, dstPos; };
struct CompactHdr { uint32_t nMoves, width, layerStride, pad; CompactMove mv[32]; };

struct B {
    id<MTLBuffer> buf;
    size_t off = 0;
    B(id<MTLBuffer> b, size_t o = 0) : buf(b), off(o) {}
};

#ifndef MG_BMAX
#define MG_BMAX 32
#endif
const int BMAX = MG_BMAX;  // max tokens per generation pass
const int CHUNK_KEYS = 1024;
const float POST_EPS = 1e-8f;   // epsilon of the norms after attention and after the FFN

static inline const char * mm_kname(int fmt, int Bn) {
    if (fmt == F_Q4KT) {
        if (Bn <= 8) return "d_mm4k_8";
        if (Bn <= 16) return "d_mm4k_16";
        if (Bn <= 24) return "d_mm4k_24";
        return "d_mm4k_32";
    }
    const bool n4 = (fmt == F_N4L);
    if (Bn <= 8) return n4 ? "d_mm4_8" : "d_mm8_8";
    if (Bn <= 16) return n4 ? "d_mm4_16" : "d_mm8_16";
    if (Bn <= 24) return n4 ? "d_mm4_24" : "d_mm8_24";
    return n4 ? "d_mm4_32" : "d_mm8_32";
}

// ---- Host-side 2-pass Butterfly-Hadamard INT8 quantizer (bit-exact match to kernels.metal) ----------
static inline float rad_sign_cpu(uint32_t idx, uint32_t salt) {
    uint32_t h = (idx ^ salt) * 2654435761u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

static inline void fwht128_cpu(float * v) {
    for (int i = 0; i < 128; i += 4) {
        const float a0 = v[i] + v[i + 1], a1 = v[i] - v[i + 1];
        const float a2 = v[i + 2] + v[i + 3], a3 = v[i + 2] - v[i + 3];
        v[i] = a0 + a2; v[i + 1] = a1 + a3; v[i + 2] = a0 - a2; v[i + 3] = a1 - a3;
    }
    for (int h = 4; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += h << 1)
            for (int j = i; j < i + h; ++j) {
                const float p = v[j], q = v[j + h];
                v[j] = p + q; v[j + h] = p - q;
            }
    const float sc = 0.08838834764831845f; // 1 / sqrt(128)
    for (int i = 0; i < 128; ++i) v[i] *= sc;
}

static inline void had2_quant_slice_cpu(const float * in, uint32_t KS, int8_t * out_q, float * out_sc, float * t1, float * t2) {
    const uint32_t B = KS / 128;
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t j = 0; j < 128; ++j) t1[b * 128 + j] = in[b * 128 + j] * rad_sign_cpu(b * 128 + j, 0u);
        fwht128_cpu(t1 + b * 128);
    }
    for (uint32_t b = 0; b < B; ++b)
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const uint32_t bp = (b + 17u * lane) % B;
            memcpy(t2 + bp * 128 + lane * 4, t1 + b * 128 + lane * 4, 16);
        }
    float mx = 0.0f;
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t j = 0; j < 128; ++j) t2[b * 128 + j] *= rad_sign_cpu(b * 128 + j, 0x9E3779B9u);
        fwht128_cpu(t2 + b * 128);
        for (uint32_t j = 0; j < 128; ++j) mx = std::max(mx, fabsf(t2[b * 128 + j]));
    }
    const float sc = mx * (1.0f / 127.0f);
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    *out_sc = sc;
    for (uint32_t i = 0; i < KS; ++i)
        out_q[i] = (int8_t) std::max(-127.0f, std::min(127.0f, nearbyintf(t2[i] * inv)));
}

static inline void sel_decode_mul_q8(const uint8_t * src, size_t tok, int R, const float * gate, float * pv) {
    const int nb = R / 32;
    const uint8_t * blk = src + tok * (size_t) nb * 34;
#if defined(__aarch64__)
    for (int b = 0; b < nb; ++b, blk += 34) {
        const float32x4_t vd = vdupq_n_f32(half_at(blk));
        const int8_t * q = (const int8_t *) (blk + 2);
        for (int g = 0; g < 32; g += 8) {
            const int8x8_t q8 = vld1_s8(q + g);
            const int16x8_t q16 = vmovl_s8(q8);
            const float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), vd);
            const float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q16)), vd);
            vst1q_f32(pv + b * 32 + g, vmulq_f32(f0, vld1q_f32(gate + b * 32 + g)));
            vst1q_f32(pv + b * 32 + g + 4, vmulq_f32(f1, vld1q_f32(gate + b * 32 + g + 4)));
        }
    }
#else
    for (int b = 0; b < nb; ++b, blk += 34) {
        const float d = half_at(blk);
        const int8_t * q = (const int8_t *) (blk + 2);
        for (int k = 0; k < 32; ++k) pv[b * 32 + k] = d * (float) q[k] * gate[b * 32 + k];
    }
#endif
}

static inline float sel_dot_q8(const uint8_t * src, size_t tok, int R, const float * pv) {
    const int nb = R / 32;
    const uint8_t * blk = src + tok * (size_t) nb * 34;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b, blk += 34) {
        const float d = half_at(blk);
        const int8_t * q = (const int8_t *) (blk + 2);
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        for (int g = 0; g < 32; g += 8) {
            const int16x8_t q16 = vmovl_s8(vld1_s8(q + g));
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), vld1q_f32(pv + b * 32 + g));
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_high_s16(q16)), vld1q_f32(pv + b * 32 + g + 4));
        }
        const float32x4_t vd = vdupq_n_f32(d);
        acc0 = vfmaq_f32(acc0, s0, vd);
        acc1 = vfmaq_f32(acc1, s1, vd);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b, blk += 34) {
        const float d = half_at(blk);
        const int8_t * q = (const int8_t *) (blk + 2);
        float bs = 0.0f;
        for (int k = 0; k < 32; ++k) bs += (float) q[k] * pv[b * 32 + k];
        sum += d * bs;
    }
    return sum;
#endif
}

static inline void sel_decode_mul_bf16(const uint8_t * src, size_t tok, int R, const float * gate, float * pv) {
    const uint16_t * q = (const uint16_t *) (src + tok * (size_t) R * 2);
#if defined(__aarch64__)
    for (int i = 0; i < R; i += 4) {
        const float32x4_t vf = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(q + i), 16));
        vst1q_f32(pv + i, vmulq_f32(vf, vld1q_f32(gate + i)));
    }
#else
    for (int i = 0; i < R; ++i) { uint32_t u = (uint32_t) q[i] << 16; float f; memcpy(&f, &u, 4); pv[i] = f * gate[i]; }
#endif
}

static inline float sel_dot_bf16(const uint8_t * src, size_t tok, int R, const float * pv) {
    const uint16_t * q = (const uint16_t *) (src + tok * (size_t) R * 2);
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < R; i += 8) {
        const float32x4_t v0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(q + i), 16));
        const float32x4_t v1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(q + i + 4), 16));
        acc0 = vfmaq_f32(acc0, v0, vld1q_f32(pv + i));
        acc1 = vfmaq_f32(acc1, v1, vld1q_f32(pv + i + 4));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float sum = 0.0f;
    for (int i = 0; i < R; ++i) { uint32_t u = (uint32_t) q[i] << 16; float f; memcpy(&f, &u, 4); sum += f * pv[i]; }
    return sum;
#endif
}

// ---- model description -----------------------------------------------------------------------------
struct HParams {
    int D = 0, FF = 0, NH = 0, NKV = 0, DH = 0;
    int nLayers = 0, vocab = 0, win = 0;
    float eps = 1e-6f, ropeBase = 10000.0f, logitScale = 1.0f, softcap = 0.0f;
    std::vector<bool> swa;           // per layer: windowed attention (and rotary positions)
};

struct DParams {                     // the drafter
    int nLayers = 0, NKV = 0, win = 0, block = 16, convK = 2, convG = 16, rank = 0, topK = 0;
    int maskId = -1;
    float eps = 1e-6f, ropeBase = 10000.0f;
    std::vector<int> taps;           // target layers whose input the drafter reads
};

// A matrix: rows of K weights in one buffer, as runs of rows ("segments") that share a row format.
struct Seg {
    int fmt = F_H;
    uint32_t rows = 0, row0 = 0;     // row0: first row of the segment in the matrix
    size_t off = 0;                  // byte offset in the buffer
};
struct Mat {
    id<MTLBuffer> buf;
    std::vector<Seg> segs;
    uint32_t rows = 0, K = 0;
};

struct PMat {
    id<MTLBuffer> q;
    id<MTLBuffer> sc;
    uint32_t rows = 0, K = 0, ks = 0, nb = 0;
};

struct LayerW {
    bool swa = false;
    Mat IN;                          // [q | gate | k | v] x D        (drafter: [q | k | v])
    Mat OUT, GU, DN;                 // output projection, FFN [gate | up], FFN down
    Mat CA, CF;                      // drafter: projections to the convolution coefficients (attention, FFN)
    PMat pIN, pOUT, pGU, pDN;        // Hadamard-rotated INT8 prefill matrices (fastPrefill)
    id<MTLBuffer> small;             // f32 parameters, element offsets below
    size_t oN1 = 0, oPA = 0, oN2 = 0, oPF = 0, oQN = 0, oKN = 0, oCA = 0, oCF = 0;
};

}  // namespace

// ====================================================================================================
class EngineImpl final : public Engine {
public:
    EngineImpl(const GGUF & gguf, const EngineOptions & opt);
    ~EngineImpl() override;

    int n_vocab() const override { return hp.vocab; }
    int max_ctx() const override { return opt.max_ctx; }
    int n_embd() const override { return hp.D; }
    void set_image(int image, int nx, int ny, std::vector<float> rows) override;
    void drop_image(int image) override;
    bool set_prompt(const std::vector<int32_t> & tokens, const std::function<bool(int, int)> & progress) override;
    void append(int32_t token) override;
    void mark_finish(bool stop) override;
    void expire_stash() override;
    int max_slots() const override { return maxSlots; }
    int acquire_slot(const std::vector<int32_t> & tokens) override;
    void select_slot(int slot) override;
    void settle_slot(int slot) override;
    void release_slot(int slot, bool finished_stop) override;
    void step_batch(const int * sids, const int32_t * tokens, int n) override;
    const float * batch_logits(int batch_idx) override {
        return lastStepBatched ? ((const float *) bLogits.contents + (size_t) batch_idx * hp.vocab) : logits();
    }
    int draft_turns() const override { return hasDraft && opt.draft > 0 ? draftTurns : 0; }
    bool has_drafted(int32_t token) const override { return drafted_row(token) >= 0; }
    const float * logits() override { return (const float *) bLogits.contents + (size_t) slots[activeSlot].curRow * hp.vocab; }
    int n_ctx_used() const override { return (int) slots[activeSlot].seq.size(); }
    const std::vector<int32_t> & tokens() const override { return slots[activeSlot].seq; }
    void reset() override;
    EngineTimings timings() const override { return tm; }
    EngineMemoryStats memory_stats() const override;
    int slot_ctx_used(int slot) const override {
        return (slot >= 0 && slot < maxSlots) ? (int) slots[slot].seq.size() : 0;
    }

private:
    // ---- setup
    void load_hparams(const GGUF & g);
    void build_library();
    void load_weights(const GGUF & g);
    void load_drafter();
    void alloc_state();
    id<MTLBuffer> new_buf(size_t bytes, bool touch = false) __attribute__((ns_returns_retained));
    id<MTLComputePipelineState> pipe(const char * name, int fcB = -1, int fcMode = 0, int fcFmt = 0);
    Mat load_mat(const std::vector<const GGTensor *> & ts, uint32_t K, PMat * outP = nullptr, uint32_t pKs = 0, bool force4 = false);
    id<MTLBuffer> expand_copy(const Mat & M);

    // ---- dispatch helpers
    void begin();
    void flush(bool wait);
    void par() { noBarrier = true; }
    template <typename T>
    void enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out);
    template <typename T>
    void groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t threads);
    template <typename T>
    void threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty);
    void gemm(B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc);
    void gemm_sliced(B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldc, uint32_t slice);
    void gemm_i8(const PMat & W, B xQ, B xS, B bC, uint32_t N, uint32_t ldc, bool halfOut = false);
    void xhad(const Mat & M, uint32_t ks, PMat & dst);
    int AQ = 32, AC = 128, ANSG = 4;   // attention tile: query rows, keys, SIMD groups (kernels.metal)
    int mvr = 2;                        // weight rows per SIMD group of the generation mat-vec (kernels.metal MVR)
    int m8t = 64;                       // rows per tile of the tiled formats
    int m8sg = 2;                       // d_mm8: SIMD groups per threadgroup
    bool tiled = true;                  // store 8-bit rows tiled (F_Q8T), which d_mm8 needs
    int fakePos = 0;                    // profiling aid: pretend prompt batches start this much later
    int fcB = -1, fcMode = 0, fcFmt = 0;   // function constants for the next dispatch
    void fc(int b, int mode = 0, int fmt = 0) { fcB = b; fcMode = mode; fcFmt = fmt; }

    // ---- forward
    void ensure_kv_slot(int s, int upto);
    void ensure_kv(int upto) { ensure_kv_slot(activeSlot, upto); }
    void embed_rows(const int32_t * toks, int n, float * dst, bool normalize);
    void fill_rope(id<MTLBuffer> buf, int pos0, int n, float base, const int * depth = nullptr);
    void fill_rope_rows(id<MTLBuffer> buf, const int * positions, int n, float base);
    struct Image { int nx = 0, ny = 0; std::shared_ptr<const std::vector<float>> rows; };
    std::mutex imgMu;
    std::map<int, Image> images;
    void expand(const Mat & M, id<MTLBuffer> dst, size_t dstOff, uint32_t row0 = 0, uint32_t step = 1);
    void dequant(const LayerW & L, id<MTLBuffer> dst);
    void resnorm(int N, B cur, int addMode, B add, B w2, B w, float eps, B outH, uint32_t ldo, B outF = B(nil), B tap = B(nil), uint32_t tapLd = 0, bool emitXS = false);
    void forward_batch(const int32_t * toks, int N, int pos0, bool wantLogits);
    // generation
    void mv(int Bn, int mode, const Mat & W, B x, uint32_t ldx, B y, uint32_t ldy, bool xsReady = false, B xsBuf = B(nil));
    bool dec_attention(int nKV, B K, B V, B KS, B VS, int Bn, int pos0, B P, uint32_t ldp, bool hasGate, uint32_t gateOff,
                       int win, bool causal, B outH, uint32_t ldo, bool tree = false);
    void run_pass(const int32_t * toks, int Bn, int pos, const int * parent = nullptr);
    void forward_slots_batch(const int * sids, const int32_t * toks, int Bn);
    void compact_slot(int s);
    void compact() { compact_slot(activeSlot); }
    // drafter
    void inject_kv_slot(int s, int N, int pos0, B P, uint32_t ldp, B rope);
    void inject_kv(int N, int pos0, B P, uint32_t ldp, id<MTLBuffer> rope) { inject_kv_slot(activeSlot, N, pos0, P, ldp, B(rope)); }
    int draft_block(int32_t anchor, int pos, int nb, int32_t * out, float * prob);
    struct TNode { int32_t tok; int parent, depth, rank; float prob; };
    void build_tree(int32_t anchor, int budget, std::vector<TNode> & nodes, int off = 0);

    // the lattice of the last draft_block(): candidates and logits per masked row, and the selector's gates
    std::vector<int32_t> latCand; std::vector<float> latUnary, latGate; int latN = 0;
    struct DryTree { std::vector<TNode> nodes; int cur = -1, chain = 0, d15 = 0, d31 = 0, d63 = 0; bool chainAlive = true, alive = true; };
    std::vector<DryTree> dry; bool dryOn = false; long dryCnt = 0; double drySum[4] = {};

    // optional stage profiler (MG_PROF=1): forces a GPU sync after each stage
    bool profOn = false, profFine = false, statOn = false;
    double profT = 0;
    std::map<std::string, double> profAcc;
    void prof(const char * label) {
        if (!profOn) return;
        flush(true);
        const double t = now_s();
        profAcc[label] += t - profT;
        profT = t;
    }
    void prof_report(const char * what, int n);
    // debugging aid (MG_DUMP=FILE): activations of prompt batches as records for tools/cmp_dump
    FILE * dumpF = nullptr;
    void dump(const std::string & name, id<MTLBuffer> buf, size_t rows, size_t cols, size_t ld, bool isHalf, size_t byteOff = 0) {
        if (!dumpF) return;
        flush(true);
        const int32_t nl = (int32_t) name.size(), nd = 2;
        const int64_t d[4] = {(int64_t) cols, (int64_t) rows, 1, 1};
        fwrite(&nl, 4, 1, dumpF); fwrite(name.data(), 1, nl, dumpF); fwrite(&nd, 4, 1, dumpF); fwrite(d, 8, 4, dumpF);
        std::vector<float> row(cols);
        const char * base = (const char *) buf.contents + byteOff;
        for (size_t r = 0; r < rows; ++r) {
            if (isHalf) { const __fp16 * h = (const __fp16 *) base + r * ld; for (size_t i = 0; i < cols; ++i) row[i] = h[i]; }
            else memcpy(row.data(), (const float *) base + r * ld, cols * 4);
            fwrite(row.data(), 4, cols, dumpF);
        }
        fflush(dumpF);
    }

    // Residency set: without it macOS un-wires idle GPU buffers within a second or two and the next
    // large batch pays hundreds of milliseconds to map the weights again.
    id<MTLResidencySet> rset;
    std::mutex rsetMu;
    bool rsetDirty = false;
    std::thread heartbeat;
    std::atomic<bool> hbStop{false};
    std::atomic<double> lastUse{0};
    void rset_commit();
    void drop_buf(id<MTLBuffer> b);
    void touch_use() { lastUse.store(now_s()); }

    EngineOptions opt;
    HParams hp;
    DParams dp;
    EngineTimings tm;
    const GGTensor * tokEmbd = nullptr;
    std::unique_ptr<GGUF> dfile;          // the drafter's file
    bool hasDraft = false;
    const GGTensor * selPrev = nullptr, * selNext = nullptr;
    std::vector<uint8_t> selPrevBuf, selNextBuf;  // resident RAM copies of selector tables (avoids mmap page-fault spikes)
    bool force8 = false;                  // MG_FORCE_Q8: store every quantized tensor as 8-bit rows
    size_t fmtBytes[F_COUNT] = {};

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
    bool useSerial = false;               // MG_SERIAL=1: force serial compute encoders
    bool noBarrier = true;                // par(): skip the next buffer barrier on concurrent encoder

    // dimensions
    uint32_t D = 0, FF = 0, DQ = 0, DKV = 0, AIN = 0, LDX = 0;
    uint32_t dDKV = 0, dAIN = 0, dKVALL = 0, FD = 0, NCO = 0, PW = 0;   // drafter: KV width, [q|k|v] rows, k/v rows of all layers, feature width, conv coefficients; P row width

    // weights
    bool fastPrefill = false;
    bool onTheFlyI8 = false;              // --low-mem: on-the-fly packed -> Hadamard INT8 into single scratch PMat
    bool useFast = false;                 // --fast: 4-bit decode copies of higher-precision layer matrices & output head
    bool kv8 = false;                     // --kv8: INT8 attention KV cache
    bool skAttn = true;                   // MG_SK_ATTN=0/1: Split-K=2 on L.OUT / L.IN (default on)
    bool draft4 = true;
    PMat scratchP;                        // reusable INT8 Hadamard scratch for onTheFlyI8
    std::vector<LayerW> layers;
    Mat head, dHead;
    id<MTLBuffer> bOutNorm;
    id<MTLBuffer> bWf;               // FP16 scratch (MG_DUMP or non-tiled fallback): [IN | OUT | GU | DN]
    size_t wfIN = 0, wfOUT = 0, wfGU = 0, wfDN = 0;      // byte offsets
    // drafter weights
    std::vector<LayerW> dlayers;
    Mat dFC, dKV, dSel;              // feature fusion [D x FD], k|v rows of all layers [dKVALL x D], selector gate [rank x D]
    PMat pDFC, pDKV;                 // Hadamard-rotated INT8 prefill copies of dFC and dKV
    id<MTLBuffer> dFCh, dKVh;        // FP16 copies of dFC and dKV for FP16 fallback prompt processing
    id<MTLBuffer> bDNorms;           // drafter: encoder norm, output norm
    std::vector<int> tapOf;          // per target layer: index among the drafter's taps, or -1

    // Multi-slot GPU KV caches & per-request state (pure attention — no checkpoints needed)
    static constexpr int NG_BUCKETS = 1 << 16;
    struct Slot {
        int kvCap = 0;
        id<MTLBuffer> bKVK, bKVV, bKVKS, bKVVS;
        id<MTLBuffer> bDKK, bDKV, bDKKS, bDKVS;
        std::vector<int32_t> seq;
        std::vector<std::array<int32_t, 2>> ngTab;
        int ngIndexed = 0;
        int lastPassAcc = 0, curPassAcc = 0;
        int passPos = 0, passN = 0, curRow = 0;
        int32_t passTok[BMAX] = {};
        int passPar[BMAX] = {}, passDep[BMAX] = {};
        std::vector<int> pathRows;
        bool passIsTree = false;
        float passProb[BMAX] = {};
        bool allocated = false;
        bool inUse = false;
        bool finishedStop = false;
        double lastUsed = 0;

        size_t gpu_bytes() const {
            size_t s = 0;
            if (bKVK) s += bKVK.length;
            if (bKVV) s += bKVV.length;
            if (bKVKS) s += bKVKS.length;
            if (bKVVS) s += bKVVS.length;
            if (bDKK) s += bDKK.length;
            if (bDKV) s += bDKV.length;
            if (bDKKS) s += bDKKS.length;
            if (bDKVS) s += bDKVS.length;
            return s;
        }
    };
    std::vector<Slot> slots;
    int maxSlots = 1;
    int activeSlot = 0;
    bool lastStepBatched = false;
    int draftTurns = 3;               // MG_DRAFT_TURNS: up to this many requests take turns with drafts instead of batching
    int drafted_row(int32_t token) const {   // row of the active slot's last pass that already evaluated `token` next, or -1
        const Slot & sl = slots[activeSlot];
        if (sl.passN <= 0 || (int) sl.seq.size() != sl.passPos + sl.passDep[sl.curRow] + 1) return -1;
        for (int j = sl.curRow + 1; j < sl.passN; ++j) if (sl.passPar[j] == sl.curRow && sl.passTok[j] == token) return j;
        return -1;
    }
    size_t weightGpuBytes = 0;
    void alloc_slot_buffers(int s);
    void free_slot_buffers(int s);
    void clear_slot_state(int s);
    void fork_from_slot(int dstSlot, int srcSlot, int keepLen);

    size_t kvElemBytes() const { return kv8 ? 1u : 2u; }
    B kv_k_slot(int s, int l) const { return B(slots[s].bKVK, (size_t) l * slots[s].kvCap * DKV * kvElemBytes()); }
    B kv_v_slot(int s, int l) const { return B(slots[s].bKVV, (size_t) l * slots[s].kvCap * DKV * kvElemBytes()); }
    B kv_ks_slot(int s, int l) const { return kv8 ? B(slots[s].bKVKS, (size_t) l * slots[s].kvCap * hp.NKV * 2) : B(nil); }
    B kv_vs_slot(int s, int l) const { return kv8 ? B(slots[s].bKVVS, (size_t) l * slots[s].kvCap * hp.NKV * 2) : B(nil); }
    B dk_k_slot(int s, int l) const { return B(slots[s].bDKK, (size_t) l * slots[s].kvCap * dDKV * kvElemBytes()); }
    B dk_v_slot(int s, int l) const { return B(slots[s].bDKV, (size_t) l * slots[s].kvCap * dDKV * kvElemBytes()); }
    B dk_ks_slot(int s, int l) const { return kv8 ? B(slots[s].bDKKS, (size_t) l * slots[s].kvCap * dp.NKV * 2) : B(nil); }
    B dk_vs_slot(int s, int l) const { return kv8 ? B(slots[s].bDKVS, (size_t) l * slots[s].kvCap * dp.NKV * 2) : B(nil); }

    B kv_k(int l) const { return kv_k_slot(activeSlot, l); }
    B kv_v(int l) const { return kv_v_slot(activeSlot, l); }
    B kv_ks(int l) const { return kv_ks_slot(activeSlot, l); }
    B kv_vs(int l) const { return kv_vs_slot(activeSlot, l); }
    B dk_k(int l) const { return dk_k_slot(activeSlot, l); }
    B dk_v(int l) const { return dk_v_slot(activeSlot, l); }
    B dk_ks(int l) const { return dk_ks_slot(activeSlot, l); }
    B dk_vs(int l) const { return dk_vs_slot(activeSlot, l); }

    // Multi-session KV cache stash (LRU in RAM for instant switch-back on side requests)
    struct StashedSession {
        std::vector<int32_t> tokens;
        int len = 0;
        std::vector<uint8_t> kvk, kvv, kvks, kvvs;
        std::vector<uint8_t> dkk, dkv, dkks, dkvs;
        uint64_t lru = 0;
        double savedAt = 0;
        bool finishedStop = false;
        size_t bytes() const { return kvk.size() + kvv.size() + kvks.size() + kvvs.size() + dkk.size() + dkv.size() + dkks.size() + dkvs.size(); }
    };
    std::vector<StashedSession> stash;
    uint64_t stashClock = 0;
    double stashTtlS = 300.0;         // MG_STASH_TTL_S: idle TTL for unfinished sessions
    double stashStopTtlS = 120.0;     // MG_STASH_STOP_TTL_S: shorter TTL for finish=stop sessions
    void stash_slot(int s);
    void stash_current() { stash_slot(activeSlot); }
    void restore_session(StashedSession && s, int keepLen);
    void stash_make_room(size_t need);
    size_t stash_budget() const;

    // Context 4-gram index for zero-cost coding suffix lookup & DFlash tree grafting
    bool lookupOn = true;
    static uint32_t ng_hash(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint32_t h = (uint32_t) a * 2654435761u ^ (uint32_t) b * 2246822519u ^ (uint32_t) c * 3266489917u ^ (uint32_t) d * 668265263u;
        return (h ^ (h >> 16)) & (NG_BUCKETS - 1);
    }
    void ng_advance();
    int ng_lookup(const int32_t * tail, int tailLen, int maxPos, int * outLen) const;

    // Speculation stats & cost model
    bool treeOn = true;
    id<MTLBuffer> bTree;
    long statPasses = 0, statDrafted = 0, statAccepted = 0;
    long statDr[BMAX] = {}, statAc[BMAX] = {};
    // Cost model, measured at start-up: time of a pass over n tokens with either mat-vec kernel, and of a draft.
    // The number of drafts verified in a pass is the one that maximizes expected tokens per second.
    float passCost[BMAX + 1] = {}, draftCost = 0;
    bool passMm8[BMAX + 1] = {};     // per pass size: multiply with d_mm8 (Metal Performance Primitives on 8-bit rows)
    int mm8Force = -1;               // MG_MM8=0/1: never / always (for passes of 2+ tokens)
    bool useMm8 = false;             // for the pass being encoded
    float draftBias = 1.0f;          // MG_DRAFT_BIAS: scales the drafter's confidence (>1 drafts more)
    double tDraft = 0, tPass = 0;

    // scratch
    int NB_ = 0;
    id<MTLBuffer> bCur, bXh, bP, bOh, bA, bH, bAct, bQG, bQGS, bRope, bRope2, bFeat, bLogits, bDummy;
    id<MTLBuffer> bXQ, bXSPf, bFeatQ;
    id<MTLBuffer> bDCur, bDXh, bDAct, bDP, bDA, bDQG, bDRope, bDRope2, bDGU, bDFeat, bPart;
    id<MTLBuffer> bXS, bXS2;
    id<MTLBuffer> bBXf, bBA, bBDyn, bBGate, bBLogits, bTopIdx, bTopVal;
    int partChunks = 0;
};

// ----------------------------------------------------------------------------------------------------
id<MTLBuffer> EngineImpl::new_buf(size_t bytes, bool touch) {
    bytes = (bytes + 16383) & ~(size_t) 16383;
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("engine: failed to allocate a " + std::to_string(bytes >> 20) + " MiB Metal buffer");
    if (rset) {
        std::lock_guard<std::mutex> lk(rsetMu);
        [rset addAllocation:b];
        rsetDirty = true;
    }
    // fault the pages in from the CPU: first-touch faults taken by GPU writes are far slower
    if (touch) {
        char * p = (char *) b.contents;
        const size_t chunk = 16u << 20, nch = (bytes + chunk - 1) / chunk;
        dispatch_apply(nch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            memset(p + i * chunk, 0, std::min(chunk, bytes - i * chunk));
        });
    }
    return b;
}

void EngineImpl::rset_commit() {
    if (!rset) return;
    std::lock_guard<std::mutex> lk(rsetMu);
    if (rsetDirty) {
        [rset commit];
        [rset requestResidency];
        rsetDirty = false;
    }
}

void EngineImpl::drop_buf(id<MTLBuffer> b) {
    if (!rset || !b) return;
    std::lock_guard<std::mutex> lk(rsetMu);
    [rset removeAllocation:b];
    rsetDirty = true;
}

EngineImpl::~EngineImpl() {
    hbStop.store(true);
    if (heartbeat.joinable()) heartbeat.join();
    if (rset) [rset endResidency];
}

id<MTLComputePipelineState> EngineImpl::pipe(const char * name, int b, int mode, int fmt) {
    char key[96];
    snprintf(key, sizeof key, "%s/%d/%d/%d", name, b, mode, fmt);
    auto it = pipes.find(key);
    if (it != pipes.end()) return it->second;
    NSError * err = nil;
    id<MTLFunction> fn;
    if (b >= 0) {
        MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
        const uint32_t vals[3] = {(uint32_t) b, (uint32_t) mode, (uint32_t) fmt};
        for (int i = 0; i < 3; ++i) [cv setConstantValue:&vals[i] type:MTLDataTypeUInt atIndex:i];
        fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:cv error:&err];
    } else {
        fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    }
    if (!fn) throw std::runtime_error(std::string("engine: missing kernel ") + name);
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) throw std::runtime_error(std::string("engine: pipeline ") + name + ": " + err.localizedDescription.UTF8String);
    pipes[key] = ps;
    return ps;
}

void EngineImpl::begin() {
    if (!cb) {
        rset_commit();
        cb = [queue commandBuffer];
        enc = [cb computeCommandEncoderWithDispatchType:(useSerial ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent)];
        noBarrier = true;
    }
}

void EngineImpl::flush(bool wait) {
    if (!cb) return;
    [enc endEncoding];
    [cb commit];
    if (wait) {
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
            cb = nil; enc = nil;
            throw std::runtime_error("engine: GPU command buffer failed: " + msg);
        }
    }
    cb = nil;
    enc = nil;
    noBarrier = true;
}

template <typename T>
void EngineImpl::enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out) {
    begin();
    if (!useSerial && !noBarrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    noBarrier = false;
    id<MTLComputePipelineState> ps = pipe(name, fcB, fcMode, fcFmt);
    fcB = -1; fcMode = 0; fcFmt = 0;
    [enc setComputePipelineState:ps];
    [enc setBytes:&args length:sizeof(T) atIndex:0];
    int i = 1;
    for (const B & b : bufs) [enc setBuffer:(b.buf ? b.buf : bDummy) offset:(b.buf ? b.off : 0) atIndex:i++];
    *out = ps;
}

template <typename T>
void EngineImpl::groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t nthreads) {
    if (gx == 0 || gy == 0) { fcB = -1; noBarrier = false; return; }
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
}

template <typename T>
void EngineImpl::threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty) {
    if (tx == 0 || ty == 0) { fcB = -1; noBarrier = false; return; }
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    const size_t w = ps.threadExecutionWidth;
    const size_t h = std::max<size_t>(1, ps.maxTotalThreadsPerThreadgroup / w);
    [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(std::min(w, tx), std::min(h, ty), 1)];
}

void EngineImpl::gemm(B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc) {
    GemmArgs a{N, M, K, ldb, ldc, 0, 0, 0};
    groups("k_gemm_hh_f", a, {bB, bA, bC}, (M + 63) / 64, (N + 63) / 64, 128);
}

// the same with the inner dimension cut into slices (the operand tiles of a long K do not stay cached)
void EngineImpl::gemm_sliced(B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldc, uint32_t slice) {
    for (uint32_t k0 = 0; k0 < K; k0 += slice) {
        GemmSArgs sa{N, M, K, K, ldc, k0, std::min(slice, K - k0), k0 > 0 ? 1u : 0u};
        groups("k_gemm_hh_f_s", sa, {bB, bA, bC}, (M + 63) / 64, (N + 63) / 64, 128);
    }
}

void EngineImpl::gemm_i8(const PMat & W, B xQ, B xS, B bC, uint32_t N, uint32_t ldc, bool halfOut) {
    const size_t gx = (W.rows + 127) / 128;
    if (N <= 64) {
        const char * kn = N <= 32 ? (halfOut ? "k_gemm_i8_h32" : "k_gemm_i8_32")
                                  : (halfOut ? "k_gemm_i8_h64" : "k_gemm_i8_64");
        for (uint32_t u = 0; u < W.nb; ++u) {
            GemmI8Args a{N, W.rows, W.K, ldc, u * W.ks, W.ks, W.nb, u > 0 ? 1u : 0u};
            groups(kn, a, {xQ, xS, B(W.q), B(W.sc), bC}, gx, 1, 128);
        }
        return;
    }
    const size_t gy = (N + 127) / 128;
    const char * kn = halfOut ? "k_gemm_i8_h" : "k_gemm_i8";
    for (uint32_t u = 0; u < W.nb; ++u) {
        GemmI8Args a{N, W.rows, W.K, ldc, u * W.ks, W.ks, W.nb, u > 0 ? 1u : 0u};
        groups(kn, a, {xQ, xS, B(W.q), B(W.sc), bC}, gx, gy, 256);
    }
}

void EngineImpl::xhad(const Mat & M, uint32_t ks, PMat & dst) {
    dst.rows = M.rows;
    dst.K = M.K;
    dst.ks = ks;
    dst.nb = M.K / ks;
    for (size_t i = 0; i < M.segs.size(); ++i) {
        const Seg & sg = M.segs[i];
        if (i > 0) par();
        XHadArgs a{sg.rows, M.K, ks, sg.row0};
        const char * kn = (sg.fmt == F_Q4KT) ? "k_xhad_q4kt" : (sg.fmt == F_N4L) ? "k_xhad_n4l" : "k_xhad_q8t";
        groups(kn, a, {B(M.buf, sg.off), B(dst.q), B(dst.sc)}, sg.rows, 1, 256);
    }
}

// ----------------------------------------------------------------------------------------------------
void EngineImpl::load_hparams(const GGUF & g) {
    const std::string arch = g.str("general.architecture");
    if (arch != "muse-glimmer") throw std::runtime_error("engine: unsupported architecture " + arch);
    auto key = [&](const char * k) { return arch + "." + k; };
    hp.D = (int) g.u64(key("embedding_length"));
    hp.FF = (int) g.u64(key("feed_forward_length"));
    hp.NH = (int) g.u64(key("attention.head_count"));
    hp.NKV = (int) g.u64(key("attention.head_count_kv"));
    hp.DH = (int) g.u64(key("attention.key_length"));
    hp.ropeBase = (float) g.f64(key("rope.freq_base"));
    hp.eps = (float) g.f64(key("attention.layer_norm_rms_epsilon"));
    hp.nLayers = (int) g.u64(key("block_count"));
    hp.win = (int) g.u64(key("attention.sliding_window"));
    hp.logitScale = (float) g.f64(key("logit_scale"));
    hp.softcap = (float) g.f64(key("final_logit_softcapping"), 0.0);
    hp.vocab = (int) g.get("token_embd.weight").dims[1];
    const std::vector<int64_t> pat = g.int_array(key("attention.sliding_window_pattern"));
    if ((int) pat.size() != hp.nLayers) throw std::runtime_error("engine: unexpected sliding_window_pattern");
    for (int64_t v : pat) hp.swa.push_back(v != 0);

    if (hp.D % 256 || hp.FF % 256 || hp.DH != 128 || hp.NH % hp.NKV || hp.NH * hp.DH % 256 || hp.D / 8 > 1024 || hp.win <= 0 ||
        g.u64(key("attention.value_length")) != (uint64_t) hp.DH || g.has(key("rope.dimension_count")) || g.has(key("rope.freq_base_swa")))
        throw std::runtime_error("engine: this build is specialised for Muse-Glimmer-1.5-30B; unexpected model dimensions");
    D = hp.D; FF = hp.FF;
    DQ = hp.NH * hp.DH; DKV = hp.NKV * hp.DH;
    AIN = 2 * DQ + 2 * DKV;
    LDX = FF;
    PW = AIN;
    // what the kernels assume: norms and quantizers walk a row in blocks of 128 held by 8 SIMD groups (at most 7
    // blocks each), the int8 GEMMs work on tiles of 128 rows and slices of D columns
    if (D % 128 || D / 128 > 56 || DQ % 128 || DQ > D || AIN % 128 || FF % 128 || FF % D || FF / D > 8)
        throw std::runtime_error("engine: this build is specialised for Muse-Glimmer-1.5-30B; unexpected model dimensions");

    if (dfile) {
        const GGUF & d = *dfile;
        if (d.str("general.architecture") != "dflash" || !d.find("selector_hidden.weight") || !d.find("fc.weight") || d.find("token_embd.weight") ||
            d.find("output.weight") || d.find("fc_norm.weight") || d.find("blk.0.attn_gate.weight") || d.find("blk.0.post_attention_norm.weight"))
            throw std::runtime_error("engine: " + d.path() + " is not a DFlash2 drafter this engine knows");
        dp.nLayers = (int) d.u64("dflash.block_count");
        dp.NKV = (int) d.u64("dflash.attention.head_count_kv");
        dp.win = (int) d.u64("dflash.attention.sliding_window");
        dp.block = (int) d.u64("dflash.block_size");
        dp.convK = (int) d.u64("dflash.conv_kernel_size");
        dp.convG = (int) d.u64("dflash.conv_group_size");
        dp.rank = (int) d.u64("dflash.selector_rank");
        dp.topK = (int) d.u64("dflash.selector_top_k");
        dp.maskId = (int) d.u64("tokenizer.ggml.mask_token_id");
        dp.eps = (float) d.f64("dflash.attention.layer_norm_rms_epsilon");
        dp.ropeBase = (float) d.f64("dflash.rope.freq_base");
        for (int64_t v : d.int_array("dflash.target_layers")) dp.taps.push_back((int) v);
        bool swaAll = true;
        for (int64_t v : d.int_array("dflash.attention.sliding_window_pattern")) swaAll = swaAll && v != 0;
        if ((int) d.u64("dflash.embedding_length") != hp.D || (int) d.u64("dflash.feed_forward_length") != hp.FF ||
            (int) d.u64("dflash.attention.head_count") != hp.NH || (int) d.u64("dflash.attention.key_length") != hp.DH ||
            hp.NH % dp.NKV || d.boolean("dflash.attention.causal", true) || !swaAll || dp.win <= 0 || dp.block < 2 || dp.block > 16 || BMAX < 16 ||
            dp.convG % 4 || hp.D % dp.convG || dp.rank % 256 || dp.topK < 1 || dp.topK > 64 || dp.maskId < 0 || dp.maskId >= hp.vocab ||
            dp.taps.empty() || d.has("dflash.logit_scale") || d.has("dflash.final_logit_softcapping") || d.has("dflash.embedding_scale") ||
            d.has("dflash.target_feature_tap") || d.has("dflash.attention.rope_pattern"))
            throw std::runtime_error("engine: the drafter in " + d.path() + " does not fit this model or this engine");
        tapOf.assign(hp.nLayers, -1);
        for (size_t k = 0; k < dp.taps.size(); ++k) {
            if (dp.taps[k] < 0 || dp.taps[k] >= hp.nLayers || (k && dp.taps[k] <= dp.taps[k - 1])) throw std::runtime_error("engine: bad dflash.target_layers");
            tapOf[dp.taps[k]] = (int) k;
        }
        dDKV = dp.NKV * hp.DH;
        dAIN = DQ + 2 * dDKV;
        dKVALL = dp.nLayers * 2 * dDKV;
        FD = (uint32_t) dp.taps.size() * D;
        NCO = 2 * dp.convK * (D / dp.convG);
        PW = std::max(PW, std::max(dAIN, dKVALL));
        if (dKVALL % 128 || dp.taps.size() > 8)
            throw std::runtime_error("engine: unexpected dimensions in the drafter");
        hasDraft = true;
    }
}

void EngineImpl::build_library() {
    NSString * src = [[NSString alloc] initWithBytes:kernels_metal_src length:kernels_metal_src_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions * o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion4_1;      // (macOS 27: the int8 x int8 matmul of prompt processing)
    o.preprocessorMacros = @{
        @"D": @(hp.D), @"FF": @(hp.FF), @"NH": @(hp.NH), @"DH": @(hp.DH),
        @"AQ": @(AQ), @"AC": @(AC), @"ANSG": @(ANSG), @"MVR": @(mvr), @"M8SG": @(m8sg), @"M8T": @(m8t), @"BMAX": @(BMAX),
    };
    NSError * err = nil;
    lib = [dev newLibraryWithSource:src options:o error:&err];
    if (!lib) throw std::runtime_error(std::string("engine: kernel compilation failed: ") + err.localizedDescription.UTF8String);
}

// ----------------------------------------------------------------------------------------------------
// Load the rows of several tensors (all K wide) as one matrix; adjacent tensors of one format share a segment.
// Optionally builds a persistent 2-pass Hadamard-rotated INT8 prefill copy `outP` (sliced by `pKs`) in the same pass.
Mat EngineImpl::load_mat(const std::vector<const GGTensor *> & ts, uint32_t K, PMat * outP, uint32_t pKs, bool force4) {
    Mat M;
    M.K = K;
    struct Part { const GGTensor * t; int fmt; size_t off; uint32_t row0; };
    std::vector<Part> parts;
    size_t off = 0;
    for (const GGTensor * t : ts) {
        if (!is2d(*t) || t->dims[0] != K || K % 256 || t->dims[1] % 8)
            throw std::runtime_error("engine: unexpected shape for tensor " + t->name);
        const uint32_t rows = (uint32_t) t->dims[1];
        const int nat = native_fmt(t->type, K, force8);
        int fmt = (force4 && nat != F_T2 && nat != F_N4X && nat != F_N4D) ? F_N4 : nat;
        if (fmt == F_Q8 && tiled && rows % m8t == 0) fmt = F_Q8T;
        if (fmt == F_N4 && tiled && rows % m8t == 0) fmt = (t->type == GG_Q4_K && K % 256 == 0) ? F_Q4KT : F_N4L;
        if (M.segs.empty() || M.segs.back().fmt != fmt) {
            off = (off + 15) & ~(size_t) 15;
            Seg sg;
            sg.fmt = fmt; sg.row0 = M.rows; sg.off = off;
            M.segs.push_back(sg);
        }
        M.segs.back().rows += rows;
        parts.push_back({t, fmt, off, M.rows});
        off += (size_t) rows * fmt_row_bytes(fmt, K);
        fmtBytes[fmt] += (size_t) rows * fmt_row_bytes(fmt, K);
        M.rows += rows;
    }
    M.buf = new_buf(off + 65536);
    uint8_t * base = (uint8_t *) M.buf.contents;
    int8_t * pqBase = nullptr;
    float * psBase = nullptr;
    uint32_t pNb = 0;
    if (outP && pKs > 0) {
        pNb = K / pKs;
        outP->rows = M.rows; outP->K = K; outP->ks = pKs; outP->nb = pNb;
        outP->q = new_buf((size_t) M.rows * K + 4096);
        outP->sc = new_buf((size_t) M.rows * pNb * 4 + 4096);
        pqBase = (int8_t *) outP->q.contents;
        psBase = (float *) outP->sc.contents;
    }
    for (const Part & pt : parts) {
        const size_t rows = pt.t->dims[1], rowB = fmt_row_bytes(pt.fmt, K), per = 16;
        const uint8_t * src = pt.t->data;
        const uint32_t type = pt.t->type, row0 = pt.row0;
        const float tscale = pt.t->scale;
        const int fmt = pt.fmt;
        uint8_t * dst = base + pt.off;
        dispatch_apply((rows + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            std::vector<float> tmp(K), t1(pqBase ? pKs : 0), t2(pqBase ? pKs : 0);
            std::vector<uint8_t> rowbuf(fmt == F_Q8T || fmt == F_N4L ? rowB : 0);
            for (size_t r = ci * per; r < std::min(rows, (ci + 1) * per); ++r) {
                if (pqBase) {
                    dequant_range(type, src, r * K, (r + 1) * K, tmp.data(), tscale);
                    const size_t gr = (size_t) row0 + r;
                    for (uint32_t u = 0; u < pNb; ++u) {
                        had2_quant_slice_cpu(tmp.data() + (size_t) u * pKs, pKs,
                                             pqBase + gr * K + (size_t) u * pKs,
                                             psBase + gr * pNb + u,
                                             t1.data(), t2.data());
                    }
                }
                if (fmt == F_Q4KT) {
                    // Compact 4.625 bpw tiled Q4_K: per super-block {64 x half2(d, -dmin), 8 x {64 x uchar2(s6, m6), 64 x 16B nibbles}}
                    const size_t T = (size_t) m8t, nsb = K / 256;
                    const size_t unitB = T * 18, sbB = T * 4 + 8 * unitB;
                    uint8_t * tile = dst + (r / T) * (nsb * sbB);
                    const size_t ri = r % T;
                    for (size_t sb = 0; sb < nsb; ++sb) {
                        const uint8_t * blk = src + ((r * K) / 256 + sb) * 144;
                        uint8_t * sbDst = tile + sb * sbB;
                        put_half(sbDst + ri * 4, half_at(blk));
                        put_half(sbDst + ri * 4 + 2, -half_at(blk + 2));
                        const uint8_t * sc = blk + 4;
                        const uint8_t * ql = blk + 16;
                        for (int j = 0; j < 4; ++j) {
                            for (int h = 0; h < 2; ++h) {
                                const int iu = j * 2 + h;
                                uint8_t s6, m6;
                                k4_scale_min(iu, sc, &s6, &m6);
                                uint8_t * uDst = sbDst + 4 * T + (size_t) iu * unitB;
                                uDst[ri * 2] = s6;
                                uDst[ri * 2 + 1] = m6;
                                uint8_t nib[16];
                                pack_nibbles32(ql + j * 32, h * 4, nib);
                                uint8_t * o = uDst + 2 * T + ri * 16;
                                for (int l = 0; l < 8; ++l) {
                                    o[l] = (uint8_t) ((nib[2 * l] & 15) | ((nib[2 * l + 1] & 15) << 4));
                                    o[8 + l] = (uint8_t) ((nib[2 * l] >> 4) | ((nib[2 * l + 1] >> 4) << 4));
                                }
                            }
                        }
                    }
                    continue;
                }
                if (fmt == F_N4L) {
                    // tiled 4-bit: per unit {64 x (a, b), 64 x 16 bytes}, nibbles re-packed in element order
                    if (pqBase && type != GG_Q4_0 && type != GG_Q4_K && type != GG_IQ3_S) encode_f32(tmp.data(), K, F_N4, rowbuf.data());
                    else encode_row(type, src, r, K, F_N4, rowbuf.data(), tmp.data(), tscale);
                    const size_t T = (size_t) m8t, ub = T * 20;
                    uint8_t * tile = dst + (r / T) * T * rowB;
                    const size_t ri = r % T, nu = K / 32;
                    for (size_t u = 0; u < nu; ++u) {
                        memcpy(tile + u * ub + ri * 4, rowbuf.data() + u * 4, 4);
                        const uint8_t * in = rowbuf.data() + nu * 4 + u * 16;     // byte l = weight l | weight l+16 << 4
                        uint8_t * o = tile + u * ub + 4 * T + ri * 16;
                        for (int l = 0; l < 8; ++l) {
                            o[l] = (uint8_t) ((in[2 * l] & 15) | ((in[2 * l + 1] & 15) << 4));
                            o[8 + l] = (uint8_t) ((in[2 * l] >> 4) | ((in[2 * l + 1] >> 4) << 4));
                        }
                    }
                    continue;
                }
                if (fmt != F_Q8T) { encode_row(type, src, r, K, fmt, dst + r * rowB, tmp.data(), tscale); continue; }
                // tiled: unit u of the 64 rows of a tile is one block {64 scales, 64 x 32 codes}
                encode_row(type, src, r, K, F_Q8, rowbuf.data(), tmp.data(), tscale);
                const size_t T = (size_t) m8t, ub = T * 34;
                uint8_t * tile = dst + (r / T) * T * rowB;
                const size_t ri = r % T, nu = K / 32;
                for (size_t u = 0; u < nu; ++u) {
                    memcpy(tile + u * ub + ri * 2, rowbuf.data() + u * 2, 2);
                    memcpy(tile + u * ub + 2 * T + ri * 32, rowbuf.data() + nu * 2 + u * 32, 32);
                }
            }
        });
    }
    return M;
}

// a permanent FP16 copy of a (small) matrix, for prompt processing
id<MTLBuffer> EngineImpl::expand_copy(const Mat & M) {
    id<MTLBuffer> b = new_buf((size_t) M.rows * M.K * 2 + 65536, true);
    expand(M, b, 0);
    return b;
}

void EngineImpl::load_weights(const GGUF & g) {
    const double t0 = now_s();
    auto copy_f32 = [&](const GGUF & s, const std::string & name, float * dst, size_t n) {
        const GGTensor & t = s.get(name);
        if (t.type != GG_F32 || t.nelements() != n) throw std::runtime_error("engine: unexpected type/shape for tensor " + t.name);
        memcpy(dst, t.data, n * 4);
    };
    auto check = [&](const Mat & M, uint32_t rows, const std::string & what) {
        if (M.rows != rows) throw std::runtime_error("engine: unexpected shape for " + what);
    };

    tokEmbd = &g.get("token_embd.weight");
    if (!is2d(*tokEmbd) || tokEmbd->dims[0] != D || !dequant_supported(tokEmbd->type))
        throw std::runtime_error("engine: unsupported token embedding tensor");
    head = load_mat({&g.get("output.weight")}, D, nullptr, 0, useFast);
    check(head, hp.vocab, "output.weight");
    if (hasDraft) {
        if (draft4 && head.segs.size() == 1 && head.segs[0].fmt != F_N4L && head.segs[0].fmt != F_Q4KT && tiled && (hp.vocab % m8t == 0))
            dHead = load_mat({&g.get("output.weight")}, D, nullptr, 0, /*force4=*/true);
        else
            dHead = head;
    }
    bOutNorm = new_buf(D * 4);
    copy_f32(g, "output_norm.weight", (float *) bOutNorm.contents, D);

    layers.resize(hp.nLayers);
    for (int il = 0; il < hp.nLayers; ++il) {
        LayerW & L = layers[il];
        L.swa = hp.swa[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        auto T = [&](const char * n) { return &g.get(p + n); };
        L.small = new_buf((4 * D + 2 * hp.DH) * 4);
        float * sm = (float *) L.small.contents;
        L.oN1 = 0; L.oPA = D; L.oN2 = 2 * D; L.oPF = 3 * D; L.oQN = 4 * D; L.oKN = 4 * D + hp.DH;
        copy_f32(g, p + "attn_norm.weight", sm + L.oN1, D);
        copy_f32(g, p + "post_attention_norm.weight", sm + L.oPA, D);
        copy_f32(g, p + "ffn_norm.weight", sm + L.oN2, D);
        copy_f32(g, p + "post_ffw_norm.weight", sm + L.oPF, D);
        copy_f32(g, p + "attn_q_norm.weight", sm + L.oQN, hp.DH);
        copy_f32(g, p + "attn_k_norm.weight", sm + L.oKN, hp.DH);
        L.IN = load_mat({T("attn_q.weight"), T("attn_gate.weight"), T("attn_k.weight"), T("attn_v.weight")}, D,
                        fastPrefill ? &L.pIN : nullptr, D, useFast);
        check(L.IN, AIN, p + "attn_q/attn_gate/attn_k/attn_v");
        L.OUT = load_mat({T("attn_output.weight")}, DQ, fastPrefill ? &L.pOUT : nullptr, DQ, useFast);
        check(L.OUT, D, p + "attn_output.weight");
        L.GU = load_mat({T("ffn_gate.weight"), T("ffn_up.weight")}, D, fastPrefill ? &L.pGU : nullptr, D, useFast);
        check(L.GU, 2 * FF, p + "ffn_gate/ffn_up");
        L.DN = load_mat({T("ffn_down.weight")}, FF, fastPrefill ? &L.pDN : nullptr, D, useFast); // FF = 3 * D slices!
        check(L.DN, D, p + "ffn_down.weight");
    }

    wfIN = 0;
    wfOUT = wfIN + (size_t) AIN * D * 2;
    wfGU = wfOUT + (size_t) D * DQ * 2;
    wfDN = wfGU + (size_t) 2 * FF * D * 2;
    if (hasDraft) load_drafter();

    // In --low-mem (without MG_DUMP), if every prefill matrix is tiled (F_N4L/F_Q8T), use on-the-fly
    // Hadamard INT8 into a single ~266 MB scratch buffer instead of 968 MB FP16 expansion + FP16 GEMMs.
    if (!fastPrefill && !opt.precise && !getenv("MG_DUMP")) {
        auto allTiledMat = [](const Mat & M) {
            if (M.segs.empty()) return false;
            for (const Seg & sg : M.segs) if (sg.fmt != F_N4L && sg.fmt != F_Q4KT && sg.fmt != F_Q8T) return false;
            return true;
        };
        bool ok = true;
        for (const LayerW & L : layers)
            if (!allTiledMat(L.IN) || !allTiledMat(L.OUT) || !allTiledMat(L.GU) || !allTiledMat(L.DN)) { ok = false; break; }
        if (ok && hasDraft && (!allTiledMat(dFC) || !allTiledMat(dKV))) ok = false;
        onTheFlyI8 = ok;
    }
    if (onTheFlyI8) {
        const size_t maxQ = std::max({(size_t) AIN * D, (size_t) D * DQ, (size_t) 2 * FF * D, (size_t) D * FF, hasDraft ? (size_t) D * FD : (size_t) 0, hasDraft ? (size_t) dKVALL * D : (size_t) 0});
        const size_t maxS = std::max({(size_t) 2 * FF, (size_t) D * 8, hasDraft ? (size_t) dKVALL : (size_t) 0}) * 4;
        scratchP.q = new_buf(maxQ + 4096, true);
        scratchP.sc = new_buf(maxS + 4096, true);
    } else if (!fastPrefill || getenv("MG_DUMP")) {
        bWf = new_buf(wfDN + (size_t) D * FF * 2 + 65536, true);
        if (hasDraft) {
            dFCh = expand_copy(dFC);
            dKVh = expand_copy(dKV);
            flush(true);
        }
    }
    if (opt.verbose) {
        fprintf(stderr, "engine: weights loaded in %.2fs:", now_s() - t0);
        for (int f = 0; f < F_COUNT; ++f)
            if (fmtBytes[f]) fprintf(stderr, " %s %.2f GB;", fmt_name(f), (double) fmtBytes[f] / 1e9);
        if (fastPrefill) fprintf(stderr, " prefill i8-had %.2f GB;", (double) hp.nLayers * (AIN * D + D * DQ + 3 * FF * D) / 1e9);
        else if (onTheFlyI8) fprintf(stderr, " prefill i8-had on-the-fly (0.27 GB scratch);");
        if (useFast) fprintf(stderr, " fast-4bit;");
        if (kv8) fprintf(stderr, " kv8;");
        fprintf(stderr, " drafter: %s\n", hasDraft ? dfile->path().c_str() : "none");
    }
}

void EngineImpl::load_drafter() {
    const GGUF & d = *dfile;
    auto copy_f32 = [&](const std::string & name, float * dst, size_t n) {
        const GGTensor & t = d.get(name);
        if (t.type != GG_F32 || t.nelements() != n) throw std::runtime_error("engine: unexpected type/shape for tensor " + t.name);
        memcpy(dst, t.data, n * 4);
    };
    auto check = [&](const Mat & M, uint32_t rows, const std::string & what) {
        if (M.rows != rows) throw std::runtime_error("engine: unexpected shape for " + what + " in the drafter");
    };
    dFC = load_mat({&d.get("fc.weight")}, FD, fastPrefill ? &pDFC : nullptr, D, draft4);
    check(dFC, D, "fc.weight");
    dSel = load_mat({&d.get("selector_hidden.weight")}, D, nullptr, 0, draft4);
    check(dSel, dp.rank, "selector_hidden.weight");
    selPrev = &d.get("selector_predecessor.weight");
    selNext = &d.get("selector_successor.weight");
    for (const GGTensor * t : {selPrev, selNext})
        if (!is2d(*t) || (int) t->dims[0] != dp.rank || (int) t->dims[1] != hp.vocab || !dequant_supported(t->type))
            throw std::runtime_error("engine: unexpected selector table " + t->name);
    // Copy selector tables into resident RAM so random token lookups in build_tree() never take SSD page faults.
    auto copy_resident = [](const GGTensor * t, std::vector<uint8_t> & dst) {
        dst.resize((size_t) t->nbytes);
        const size_t chunk = 4u << 20, nch = (dst.size() + chunk - 1) / chunk;
        uint8_t * out = dst.data();
        const uint8_t * in = t->data;
        const size_t total = dst.size();
        dispatch_apply(nch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            const size_t off = i * chunk;
            memcpy(out + off, in + off, std::min(chunk, total - off));
        });
    };
    copy_resident(selPrev, selPrevBuf);
    copy_resident(selNext, selNextBuf);
    bDNorms = new_buf(2 * D * 4);
    copy_f32("enc.output_norm.weight", (float *) bDNorms.contents, D);
    copy_f32("output_norm.weight", (float *) bDNorms.contents + D, D);

    dlayers.resize(dp.nLayers);
    std::vector<const GGTensor *> kv;
    const size_t cb = (size_t) D * dp.convK * 2;
    for (int il = 0; il < dp.nLayers; ++il) {
        LayerW & L = dlayers[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        auto T = [&](const char * n) { return &d.get(p + n); };
        L.small = new_buf((2 * D + 2 * hp.DH + 2 * cb) * 4);
        float * sm = (float *) L.small.contents;
        L.oN1 = 0; L.oN2 = D; L.oQN = 2 * D; L.oKN = 2 * D + hp.DH; L.oCA = 2 * D + 2 * hp.DH; L.oCF = L.oCA + cb;
        copy_f32(p + "attn_norm.weight", sm + L.oN1, D);
        copy_f32(p + "ffn_norm.weight", sm + L.oN2, D);
        copy_f32(p + "attn_q_norm.weight", sm + L.oQN, hp.DH);
        copy_f32(p + "attn_k_norm.weight", sm + L.oKN, hp.DH);
        copy_f32(p + "attn_conv_base", sm + L.oCA, cb);
        copy_f32(p + "ffn_conv_base", sm + L.oCF, cb);
        L.IN = load_mat({T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight")}, D, nullptr, 0, draft4);
        check(L.IN, dAIN, p + "attn_q/attn_k/attn_v");
        L.CA = load_mat({T("attn_conv_proj.weight")}, D, nullptr, 0, draft4);
        L.CF = load_mat({T("ffn_conv_proj.weight")}, D, nullptr, 0, draft4);
        check(L.CA, NCO, p + "attn_conv_proj.weight");
        check(L.CF, NCO, p + "ffn_conv_proj.weight");
        L.OUT = load_mat({T("attn_output.weight")}, DQ, nullptr, 0, draft4);
        check(L.OUT, D, p + "attn_output.weight");
        L.GU = load_mat({T("ffn_gate.weight"), T("ffn_up.weight")}, D, nullptr, 0, draft4);
        check(L.GU, 2 * FF, p + "ffn_gate/ffn_up");
        L.DN = load_mat({T("ffn_down.weight")}, FF, nullptr, 0, draft4);
        check(L.DN, D, p + "ffn_down.weight");
        kv.push_back(T("attn_k.weight"));
        kv.push_back(T("attn_v.weight"));
    }
    dKV = load_mat(kv, D, fastPrefill ? &pDKV : nullptr, D, draft4);
    check(dKV, dKVALL, "attn_k/attn_v");
}

void EngineImpl::alloc_state() {
    const bool useI8Prefill = fastPrefill || onTheFlyI8;
    const int effBatch = (!useI8Prefill && opt.batch > 4096) ? 4096 : opt.batch;
    NB_ = (std::max(128, effBatch) + 127) & ~127;
    const size_t N = NB_;
    const bool needFp16Fallback = !useI8Prefill;

    bCur = new_buf(N * D * 4, true);
    bXh = new_buf((N + 32) * D * 2, true);
    bP = new_buf(N * PW * 4, true);
    bOh = new_buf(N * DQ * 2, true);
    bA = new_buf(N * D * 4, true);
    bH = new_buf(N * 2 * FF * (needFp16Fallback ? 4 : 2), true);
    if (needFp16Fallback) bAct = new_buf(N * FF * 2, true);
    if (useI8Prefill) {
        bXQ = new_buf(N * FF, true);
        bXSPf = new_buf(N * 8 * 4, true);
        if (hasDraft) bFeatQ = new_buf(N * FD, true);
    }
    bQG = new_buf((N + std::max(AQ, 64)) * DQ * 2, true);
    if (kv8) bQGS = new_buf((N + std::max(AQ, 64)) * hp.NH * 2, true);
    bRope = new_buf(N * hp.DH * 4, true);
    if (hasDraft && dp.ropeBase != hp.ropeBase) bRope2 = new_buf(N * hp.DH * 4, true);
    if (hasDraft) bFeat = new_buf(N * FD * 2, true);
    bLogits = new_buf((size_t) BMAX * hp.vocab * 4, true);

    bDCur = new_buf(BMAX * D * 4, true);
    bDXh = new_buf((size_t) (BMAX + 8) * LDX * 2, true);
    bDAct = new_buf((size_t) (BMAX + 8) * FF * 2, true);
    bDP = new_buf((size_t) BMAX * PW * 4, true);
    bDA = new_buf(BMAX * D * 4, true);
    bDQG = new_buf((size_t) BMAX * DQ * 2, true);
    bDRope = new_buf(BMAX * hp.DH * 4, true);
    if (hasDraft && dp.ropeBase != hp.ropeBase) bDRope2 = new_buf(BMAX * hp.DH * 4, true);
    bTree = new_buf(BMAX * 2 * 4, true);
    bDGU = new_buf((size_t) BMAX * 2 * FF * 4, true);
    const size_t xsUnits = std::max(FF, FD) / 32;
    bXS = new_buf((xsUnits + 8) * BMAX * 4, true);
    bXS2 = new_buf((xsUnits + 8) * BMAX * 4, true);
    if (hasDraft) {
        bDFeat = new_buf((size_t) BMAX * FD * 2, true);
        bBXf = new_buf(BMAX * D * 4, true);
        bBA = new_buf(BMAX * D * 4, true);
        bBDyn = new_buf((size_t) BMAX * NCO * 4, true);
        bBGate = new_buf((size_t) BMAX * dp.rank * 4, true);
        bBLogits = new_buf((size_t) BMAX * hp.vocab * 4, true);
        bTopIdx = new_buf((size_t) BMAX * 4 * 16 * 4, true);
        bTopVal = new_buf((size_t) BMAX * 4 * 16 * 4, true);
    }
    slots.resize((size_t) maxSlots);
    activeSlot = 0;
    alloc_slot_buffers(0);
    reset();
}

void EngineImpl::alloc_slot_buffers(int s) {
    @autoreleasepool {
        Slot & sl = slots[s];
        if (sl.allocated) return;
        sl.ngTab.assign(NG_BUCKETS, {-1, -1});
        sl.ngIndexed = 0;
        sl.allocated = true;
        sl.lastUsed = now_s();
    }
}

void EngineImpl::free_slot_buffers(int s) {
    @autoreleasepool {
        Slot & sl = slots[s];
        if (!sl.allocated && sl.kvCap == 0) return;
        flush(true);
        auto drop_reset = [&](id<MTLBuffer> __strong & b) {
            if (b) { drop_buf(b); b = nil; }
        };
        drop_reset(sl.bKVK);
        drop_reset(sl.bKVV);
        drop_reset(sl.bKVKS);
        drop_reset(sl.bKVVS);
        drop_reset(sl.bDKK);
        drop_reset(sl.bDKV);
        drop_reset(sl.bDKKS);
        drop_reset(sl.bDKVS);
        sl.kvCap = 0;
        sl.seq.clear(); sl.seq.shrink_to_fit();
        sl.ngTab.clear(); sl.ngTab.shrink_to_fit();
        sl.ngIndexed = 0;
        sl.lastPassAcc = 0; sl.curPassAcc = 0;
        sl.passPos = 0; sl.passN = 0; sl.curRow = 0;
        sl.passIsTree = false; sl.pathRows.clear();
        sl.inUse = false;
        sl.finishedStop = false;
        sl.allocated = false;
        rset_commit();
    }
}

void EngineImpl::clear_slot_state(int s) {
    Slot & sl = slots[s];
    sl.seq.clear();
    if (sl.ngTab.size() == NG_BUCKETS) std::fill(sl.ngTab.begin(), sl.ngTab.end(), std::array<int32_t, 2>{-1, -1});
    sl.ngIndexed = 0;
    sl.lastPassAcc = 0; sl.curPassAcc = 0;
    sl.passPos = 0; sl.passN = 0; sl.curRow = 0;
    sl.passIsTree = false; sl.pathRows.clear();
    sl.finishedStop = false;
}

void EngineImpl::reset() {
    @autoreleasepool {
        flush(true);
        stash.clear();
        for (int s = 1; s < maxSlots; ++s) free_slot_buffers(s);
        clear_slot_state(0);
        slots[0].inUse = false;
        activeSlot = 0;
        lastStepBatched = false;
        rset_commit();
    }
}

void EngineImpl::ng_advance() {
    Slot & sl = slots[activeSlot];
    if (sl.ngTab.size() != NG_BUCKETS) sl.ngTab.assign(NG_BUCKETS, {-1, -1});
    const int n = (int) sl.seq.size();
    if (sl.ngIndexed > n) sl.ngIndexed = n;
    for (int i = std::max(3, sl.ngIndexed); i < n; ++i) {
        const int32_t a = sl.seq[i - 3], b = sl.seq[i - 2], c = sl.seq[i - 1], d = sl.seq[i];
        if ((a | b | c | d) < 0) continue;
        const uint32_t h = ng_hash(a, b, c, d);
        if (sl.ngTab[h][0] < 0 || i - sl.ngTab[h][0] >= 4) sl.ngTab[h][1] = sl.ngTab[h][0];
        sl.ngTab[h][0] = i;
    }
    sl.ngIndexed = n;
}

int EngineImpl::ng_lookup(const int32_t * tail, int tailLen, int maxPos, int * outLen) const {
    *outLen = 0;
    const Slot & sl = slots[activeSlot];
    if (tailLen < 4 || sl.ngTab.size() != NG_BUCKETS) return -1;
    const int32_t a = tail[tailLen - 4], b = tail[tailLen - 3], c = tail[tailLen - 2], d = tail[tailLen - 1];
    if ((a | b | c | d) < 0) return -1;
    const uint32_t h = ng_hash(a, b, c, d);
    int bestP = -1, bestL = 0;
    const int lim = std::min(maxPos, (int) sl.seq.size());
    for (int slot = 0; slot < 2; ++slot) {
        const int p = sl.ngTab[h][slot];
        if (p < 3 || p + 1 >= lim) continue;
        if (sl.seq[p] != d || sl.seq[p - 1] != c || sl.seq[p - 2] != b || sl.seq[p - 3] != a) continue;
        if (sl.seq[p + 1] < 0 || sl.seq[p + 1] >= hp.vocab) continue;
        int L = 4;
        while (L < tailLen && p >= L && sl.seq[p - L] == tail[tailLen - 1 - L]) ++L;
        if (L > bestL) { bestL = L; bestP = p; }
    }
    *outLen = bestL;
    return bestP;
}

void EngineImpl::ensure_kv_slot(int s, int upto) {
    Slot & sl = slots[s];
    if (!sl.allocated) alloc_slot_buffers(s);
    if (upto <= sl.kvCap) return;
    int cap = std::max(sl.kvCap, 8192);
    while (cap < upto + 256) {
        if (cap < 16384) cap *= 2;
        else if (cap < 65536) cap += 8192;
        else cap += 16384;
    }
    cap = std::min(cap, (opt.max_ctx + 1024 + 256 + 127) & ~127);
    if (cap < upto + 256) throw std::runtime_error("engine: attention cache request beyond the context limit");
    const size_t eb = kvElemBytes();
    {
        const size_t need = (size_t) cap * eb * std::max((size_t) hp.nLayers * DKV, hasDraft ? (size_t) dp.nLayers * dDKV : (size_t) 0);
        if (need > (size_t) dev.maxBufferLength)
            throw std::runtime_error("engine: a context of " + std::to_string(upto) + " tokens needs an attention cache buffer of " +
                                     std::to_string(need >> 30) + " GB, more than this GPU allows; lower --ctx");
    }
    flush(true);
    const int oldCap = sl.kvCap;
    auto grow_one = [&](id<MTLBuffer> __strong & b, int nL, size_t width, size_t elemBytes) {
        if (nL <= 0) return;
        @autoreleasepool {
            id<MTLBuffer> n = new_buf((size_t) nL * cap * width * elemBytes, true);
            if (oldCap > 0 && b) {
                char * dst = (char *) n.contents;
                const char * src = (const char *) b.contents;
                const size_t copyBytes = (size_t) oldCap * width * elemBytes;
                const size_t newStride = (size_t) cap * width * elemBytes;
                const size_t oldStride = (size_t) oldCap * width * elemBytes;
                dispatch_apply((size_t) nL, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t l) {
                    memcpy(dst + l * newStride, src + l * oldStride, copyBytes);
                });
            }
            drop_buf(b);
            b = n;
            rset_commit();
        }
    };
    grow_one(sl.bKVK, hp.nLayers, DKV, eb);
    grow_one(sl.bKVV, hp.nLayers, DKV, eb);
    if (kv8) {
        grow_one(sl.bKVKS, hp.nLayers, hp.NKV, 2);
        grow_one(sl.bKVVS, hp.nLayers, hp.NKV, 2);
    }
    if (hasDraft) {
        grow_one(sl.bDKK, dp.nLayers, dDKV, eb);
        grow_one(sl.bDKV, dp.nLayers, dDKV, eb);
        if (kv8) {
            grow_one(sl.bDKKS, dp.nLayers, dp.NKV, 2);
            grow_one(sl.bDKVS, dp.nLayers, dp.NKV, 2);
        }
    }
    sl.kvCap = cap;
    const int needChunks = std::max(66, cap / CHUNK_KEYS + 2);
    if (needChunks > partChunks) {
        @autoreleasepool {
            partChunks = needChunks;
            drop_buf(bPart);
            bPart = new_buf((size_t) partChunks * BMAX * hp.NH * (hp.DH + 4) * 4, true);
            rset_commit();
        }
    }
}

// Memory for stashed sessions (about 73 KB per token, 38 with kv8): an eighth of the RAM, at most 16 GB, 4 with --low-mem
size_t EngineImpl::stash_budget() const {
    const size_t ram = (size_t) [NSProcessInfo processInfo].physicalMemory;
    return std::min(ram / 8, (size_t) (opt.low_mem ? 4 : 16) << 30);
}

// Evict sessions until one more of `need` bytes fits: evict finish=stop leaves first (oldest LRU), then unfinished (oldest LRU)
void EngineImpl::stash_make_room(size_t need) {
    const size_t budget = stash_budget();
    size_t total = need;
    for (const auto & s : stash) total += s.bytes();
    while (!stash.empty() && ((int) stash.size() >= opt.kv_sessions || total > budget)) {
        auto it = std::min_element(stash.begin(), stash.end(), [](const StashedSession & a, const StashedSession & b) {
            if (a.finishedStop != b.finishedStop) return a.finishedStop > b.finishedStop;
            return a.lru < b.lru;
        });
        total -= it->bytes();
        stash.erase(it);
    }
}

void EngineImpl::stash_slot(int sidx) {
    Slot & sl = slots[sidx];
    if (opt.kv_sessions <= 0 || sl.seq.size() < 64 || sl.kvCap <= 0) return;
    flush(true);
    compact_slot(sidx);
    flush(true);
    const int len = (int) sl.seq.size();
    const size_t eb = kvElemBytes();
    const double now = now_s();
    for (auto & s : stash) {
        if (s.tokens == sl.seq) {
            s.lru = ++stashClock;
            s.savedAt = now;
            s.finishedStop = sl.finishedStop;
            return;
        }
    }
    const size_t rowK = (size_t) len * DKV * eb;
    const size_t rowKS = kv8 ? (size_t) len * hp.NKV * 2 : 0;
    const size_t rowDK = hasDraft ? (size_t) len * dDKV * eb : 0;
    const size_t rowDKS = (hasDraft && kv8) ? (size_t) len * dp.NKV * 2 : 0;
    const size_t need = (size_t) hp.nLayers * 2 * (rowK + rowKS) + (hasDraft ? (size_t) dp.nLayers * 2 * (rowDK + rowDKS) : 0);
    if (need > stash_budget()) return;
    stash_make_room(need);
    StashedSession s;
    s.tokens = sl.seq;
    s.len = len;
    s.lru = ++stashClock;
    s.savedAt = now;
    s.finishedStop = sl.finishedStop;
    const int cap = sl.kvCap;
    auto save_buf = [&](id<MTLBuffer> src, int nL, size_t width, size_t elemBytes, std::vector<uint8_t> & dst) {
        const size_t rowBytes = (size_t) len * width * elemBytes;
        const size_t strideBytes = (size_t) cap * width * elemBytes;
        dst.resize((size_t) nL * rowBytes);
        const uint8_t * in = (const uint8_t *) src.contents;
        uint8_t * out = dst.data();
        dispatch_apply((size_t) nL, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t l) {
            memcpy(out + l * rowBytes, in + l * strideBytes, rowBytes);
        });
    };
    save_buf(sl.bKVK, hp.nLayers, DKV, eb, s.kvk);
    save_buf(sl.bKVV, hp.nLayers, DKV, eb, s.kvv);
    if (kv8) {
        save_buf(sl.bKVKS, hp.nLayers, hp.NKV, 2, s.kvks);
        save_buf(sl.bKVVS, hp.nLayers, hp.NKV, 2, s.kvvs);
    }
    if (hasDraft) {
        save_buf(sl.bDKK, dp.nLayers, dDKV, eb, s.dkk);
        save_buf(sl.bDKV, dp.nLayers, dDKV, eb, s.dkv);
        if (kv8) {
            save_buf(sl.bDKKS, dp.nLayers, dp.NKV, 2, s.dkks);
            save_buf(sl.bDKVS, dp.nLayers, dp.NKV, 2, s.dkvs);
        }
    }
    if (opt.verbose) fprintf(stderr, "engine: stashed session (%d tokens, %.1f MB; %zu in stash)\n", len, (double) s.bytes() / 1e6, stash.size() + 1);
    stash.push_back(std::move(s));
}

// Load the first keepLen tokens of a session that was taken out of the stash into activeSlot.
void EngineImpl::restore_session(StashedSession && s, int keepLen) {
    ensure_kv_slot(activeSlot, keepLen + 1024);
    Slot & sl = slots[activeSlot];
    const size_t eb = kvElemBytes();
    const int slen = s.len;
    const int cap = sl.kvCap;
    auto load_buf = [&](const std::vector<uint8_t> & src, int nL, size_t width, size_t elemBytes, id<MTLBuffer> dst) {
        const size_t srcRow = (size_t) slen * width * elemBytes;
        const size_t copyBytes = (size_t) keepLen * width * elemBytes;
        const size_t dstStride = (size_t) cap * width * elemBytes;
        const uint8_t * in = src.data();
        uint8_t * out = (uint8_t *) dst.contents;
        dispatch_apply((size_t) nL, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t l) {
            memcpy(out + l * dstStride, in + l * srcRow, copyBytes);
        });
    };
    load_buf(s.kvk, hp.nLayers, DKV, eb, sl.bKVK);
    load_buf(s.kvv, hp.nLayers, DKV, eb, sl.bKVV);
    if (kv8) {
        load_buf(s.kvks, hp.nLayers, hp.NKV, 2, sl.bKVKS);
        load_buf(s.kvvs, hp.nLayers, hp.NKV, 2, sl.bKVVS);
    }
    if (hasDraft) {
        load_buf(s.dkk, dp.nLayers, dDKV, eb, sl.bDKK);
        load_buf(s.dkv, dp.nLayers, dDKV, eb, sl.bDKV);
        if (kv8) {
            load_buf(s.dkks, dp.nLayers, dp.NKV, 2, sl.bDKKS);
            load_buf(s.dkvs, dp.nLayers, dp.NKV, 2, sl.bDKVS);
        }
    }
    sl.seq.assign(s.tokens.begin(), s.tokens.begin() + keepLen);
    if (sl.ngTab.size() == NG_BUCKETS) std::fill(sl.ngTab.begin(), sl.ngTab.end(), std::array<int32_t, 2>{-1, -1});
    sl.ngIndexed = 0;
    sl.passPos = 0; sl.passN = 0; sl.curRow = 0;
    sl.passIsTree = false; sl.pathRows.clear();
    if (opt.verbose) fprintf(stderr, "engine: restored stashed session (%d / %d tokens)\n", keepLen, slen);
    if (keepLen < slen / 2) {
        stash_make_room(s.bytes());
        s.lru = ++stashClock;
        s.savedAt = now_s();
        stash.push_back(std::move(s));
    }
}

// Read-only GPU-to-GPU prefix fork from another allocated slot (even an active/inUse slot).
void EngineImpl::fork_from_slot(int dstSlot, int srcSlot, int keepLen) {
    const double t0 = now_s();
    Slot & src = slots[srcSlot];
    flush(true);
    if (src.passIsTree && !src.pathRows.empty()) {
        compact_slot(srcSlot);
        flush(true);
    }
    ensure_kv_slot(dstSlot, keepLen + 1024);
    Slot & dst = slots[dstSlot];
    const size_t eb = kvElemBytes();
    const int srcCap = src.kvCap;
    const int dstCap = dst.kvCap;
    auto copy_buf = [&](id<MTLBuffer> sbuf, id<MTLBuffer> dbuf, int nL, size_t width, size_t elemBytes) {
        const size_t copyBytes = (size_t) keepLen * width * elemBytes;
        const size_t sStride = (size_t) srcCap * width * elemBytes;
        const size_t dStride = (size_t) dstCap * width * elemBytes;
        const uint8_t * in = (const uint8_t *) sbuf.contents;
        uint8_t * out = (uint8_t *) dbuf.contents;
        dispatch_apply((size_t) nL, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t l) {
            memcpy(out + l * dStride, in + l * sStride, copyBytes);
        });
    };
    copy_buf(src.bKVK, dst.bKVK, hp.nLayers, DKV, eb);
    copy_buf(src.bKVV, dst.bKVV, hp.nLayers, DKV, eb);
    if (kv8) {
        copy_buf(src.bKVKS, dst.bKVKS, hp.nLayers, hp.NKV, 2);
        copy_buf(src.bKVVS, dst.bKVVS, hp.nLayers, hp.NKV, 2);
    }
    if (hasDraft) {
        copy_buf(src.bDKK, dst.bDKK, dp.nLayers, dDKV, eb);
        copy_buf(src.bDKV, dst.bDKV, dp.nLayers, dDKV, eb);
        if (kv8) {
            copy_buf(src.bDKKS, dst.bDKKS, dp.nLayers, dp.NKV, 2);
            copy_buf(src.bDKVS, dst.bDKVS, dp.nLayers, dp.NKV, 2);
        }
    }
    dst.seq.assign(src.seq.begin(), src.seq.begin() + keepLen);
    if (dst.ngTab.size() == NG_BUCKETS) std::fill(dst.ngTab.begin(), dst.ngTab.end(), std::array<int32_t, 2>{-1, -1});
    dst.ngIndexed = 0;
    dst.passPos = 0; dst.passN = 0; dst.curRow = 0;
    dst.passIsTree = false; dst.pathRows.clear();
    if (opt.verbose) fprintf(stderr, "engine: forked prefix (%d / %zu tokens) from GPU slot in %.1f ms\n", keepLen, src.seq.size(), (now_s() - t0) * 1e3);
}

void EngineImpl::mark_finish(bool stop) {
    slots[activeSlot].finishedStop = stop;
    slots[activeSlot].lastUsed = now_s();
}

void EngineImpl::expire_stash() {
    @autoreleasepool {
        const double now = now_s();
        if (stashTtlS > 0.0 || stashStopTtlS > 0.0) {
            for (auto it = stash.begin(); it != stash.end();) {
                const double ttl = it->finishedStop ? stashStopTtlS : stashTtlS;
                if (ttl > 0.0 && now - it->savedAt >= ttl) {
                    if (opt.verbose) fprintf(stderr, "engine: expired stashed session (%d tokens, %.1f MB, %s)\n",
                                             it->len, (double) it->bytes() / 1e6, it->finishedStop ? "finish=stop" : "idle");
                    it = stash.erase(it);
                } else {
                    ++it;
                }
            }
            for (int s = 0; s < maxSlots; ++s) {
                Slot & sl = slots[s];
                if (sl.inUse || !sl.allocated) continue;
                const double ttl = sl.finishedStop ? stashStopTtlS : stashTtlS;
                if (ttl > 0.0 && sl.lastUsed > 0.0 && now - sl.lastUsed >= ttl) {
                    if (s == 0 && sl.kvCap == 0 && sl.seq.empty()) continue;
                    const size_t freed = sl.gpu_bytes();
                    const size_t toks = sl.seq.size();
                    const bool wasStop = sl.finishedStop;
                    free_slot_buffers(s);
                    if (s == 0) alloc_slot_buffers(0);
                    if (opt.verbose && freed > 0)
                        fprintf(stderr, "engine: freed idle GPU slot %d (%zu tokens, %.1f MB, %s)\n",
                                s, toks, (double) freed / 1e6, wasStop ? "finish=stop" : "idle");
                }
            }
        }
    }
}

int EngineImpl::acquire_slot(const std::vector<int32_t> & tokens) {
    @autoreleasepool {
        // 1. Free allocated slot with longest matching prefix >= 64
        int best = -1;
        size_t bestCommon = 63;
        for (int s = 0; s < maxSlots; ++s) {
            const Slot & sl = slots[s];
            if (sl.inUse || !sl.allocated || sl.seq.empty()) continue;
            size_t c = 0;
            const size_t lim = std::min(sl.seq.size(), tokens.size());
            while (c < lim && sl.seq[c] == tokens[c]) ++c;
            if (c > bestCommon || (c == bestCommon && best >= 0 && !sl.finishedStop && slots[best].finishedStop)) {
                bestCommon = c;
                best = s;
            }
        }
        // 2. Otherwise prefer an empty/unallocated free slot
        if (best < 0) {
            for (int s = 0; s < maxSlots; ++s) {
                if (!slots[s].inUse && (!slots[s].allocated || slots[s].seq.empty())) { best = s; break; }
            }
        }
        // 3. Otherwise evict an idle slot: finish=stop first (oldest), then oldest unfinished
        if (best < 0) {
            for (int s = 0; s < maxSlots; ++s) {
                if (slots[s].inUse) continue;
                if (best < 0) { best = s; continue; }
                const Slot & a = slots[s], & b = slots[best];
                if (a.finishedStop != b.finishedStop) {
                    if (a.finishedStop) best = s;
                } else if (a.lastUsed < b.lastUsed) {
                    best = s;
                }
            }
        }
        if (best < 0) throw std::runtime_error("engine: no free GPU slots available");
        if (!slots[best].allocated) alloc_slot_buffers(best);
        slots[best].inUse = true;
        slots[best].finishedStop = false;
        slots[best].lastUsed = now_s();
        activeSlot = best;
        return best;
    }
}

void EngineImpl::select_slot(int slot) {
    @autoreleasepool {
        if (slot < 0 || slot >= maxSlots) throw std::runtime_error("engine: invalid slot index");
        if (!slots[slot].allocated) alloc_slot_buffers(slot);
        activeSlot = slot;
    }
}

void EngineImpl::settle_slot(int slot) {
    @autoreleasepool {
        if (slot < 0 || slot >= maxSlots) return;
        Slot & sl = slots[slot];
        flush(true);
        if (sl.passIsTree && !sl.pathRows.empty()) {
            compact_slot(slot);
            flush(true);
        }
        sl.passN = 0;
        sl.curRow = 0;
        sl.lastPassAcc = 0;
        sl.curPassAcc = 0;
    }
}

void EngineImpl::release_slot(int slot, bool finished_stop) {
    @autoreleasepool {
        if (slot < 0 || slot >= maxSlots) return;
        Slot & sl = slots[slot];
        if (sl.passIsTree && !sl.pathRows.empty()) {
            compact_slot(slot);
            flush(true);
        }
        sl.inUse = false;
        sl.finishedStop = finished_stop;
        sl.lastUsed = now_s();
    }
}

EngineMemoryStats EngineImpl::memory_stats() const {
    @autoreleasepool {
        EngineMemoryStats ms;
        ms.gpu_bytes = (size_t) [dev currentAllocatedSize];
        task_vm_info_data_t vm{};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &vm, &count) == KERN_SUCCESS) {
            ms.process_bytes = (size_t) vm.phys_footprint;
        }
        ms.total_ram_bytes = (size_t) [NSProcessInfo processInfo].physicalMemory;
        {
            vm_statistics64_data_t vms{};
            mach_msg_type_number_t vcount = HOST_VM_INFO64_COUNT;
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vms, &vcount) == KERN_SUCCESS) {
                vm_size_t ps = 0;
                host_page_size(mach_host_self(), &ps);
                ms.avail_ram_bytes = (size_t) (vms.free_count + vms.inactive_count + vms.speculative_count) * (size_t) ps;
            }
        }
        ms.model_bytes = weightGpuBytes;
        for (int s = 0; s < maxSlots; ++s) {
            const Slot & sl = slots[s];
            if (sl.inUse) ++ms.active_slots;
            if (sl.allocated) {
                ++ms.alloc_slots;
                ms.kv_bytes += sl.gpu_bytes();
                ms.total_ctx_tokens += (int) sl.seq.size();
            }
        }
        ms.stash_count = (int) stash.size();
        for (const auto & st : stash) ms.stash_bytes += st.bytes();
        const size_t accounted = ms.model_bytes + ms.kv_bytes;
        ms.working_bytes = ms.gpu_bytes > accounted ? (ms.gpu_bytes - accounted) : 0;
        return ms;
    }
}

// ----------------------------------------------------------------------------------------------------
// small host-side helpers
// ----------------------------------------------------------------------------------------------------
// Input embeddings of n tokens.  The model normalizes them (rmsnorm without weights); the drafter reads them raw.
void EngineImpl::embed_rows(const int32_t * toks, int n, float * dst, bool normalize) {
    const uint8_t * base = tokEmbd->data;
    const uint32_t type = tokEmbd->type;
    const float tscale = tokEmbd->scale;
    const uint32_t d = D;
    const int vocab = hp.vocab;
    const float eps = hp.eps;
    bool anyImg = false;
    for (int i = 0; i < n; ++i) if (toks[i] < 0) { anyImg = true; break; }
    if (!anyImg && n <= BMAX) {
        for (int i = 0; i < n; ++i) {
            const int32_t t = toks[i];
            float * o = dst + (size_t) i * d;
            if (i > 0 && t == toks[i - 1]) {
                memcpy(o, dst + (size_t) (i - 1) * d, d * 4);
                continue;
            }
            if (t >= vocab) memset(o, 0, d * 4);
            else dequant_range(type, base, (size_t) t * d, (size_t) (t + 1) * d, o, tscale);
            if (normalize) {
                float ss = 0;
                vDSP_svesq(o, 1, &ss, d);
                const float inv = 1.0f / sqrtf(ss / (float) d + eps);
                vDSP_vsmul(o, 1, &inv, o, 1, d);
            }
        }
        return;
    }
    // rows of image embeddings are used as they are
    std::vector<const float *> rowv(anyImg ? n : 0, nullptr);
    std::vector<std::shared_ptr<const std::vector<float>>> hold;
    if (anyImg) {
        std::lock_guard<std::mutex> lk(imgMu);
        for (int i = 0; i < n; ++i) {
            if (toks[i] >= 0) continue;
            const int code = -1 - toks[i], image = code / kMaxImageRows, row = code % kMaxImageRows;
            auto it = images.find(image);
            if (it == images.end() || (size_t) (row + 1) * d > it->second.rows->size())
                throw std::runtime_error("engine: the prompt refers to an image that is not loaded");
            hold.push_back(it->second.rows);
            rowv[i] = it->second.rows->data() + (size_t) row * d;
        }
    }
    const float * const * imgRow = anyImg ? rowv.data() : nullptr;
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const int32_t t = toks[i];
        float * o = dst + i * d;
        if (t < 0 && imgRow && imgRow[i]) memcpy(o, imgRow[i], d * 4);
        else if (t < 0 || t >= vocab) memset(o, 0, d * 4);
        else dequant_range(type, base, (size_t) t * d, (size_t) (t + 1) * d, o, tscale);
        if (normalize) {
            float ss = 0;
            vDSP_svesq(o, 1, &ss, d);
            const float inv = 1.0f / sqrtf(ss / (float) d + eps);
            vDSP_vsmul(o, 1, &inv, o, 1, d);
        }
    });
}

void EngineImpl::set_image(int image, int nx, int ny, std::vector<float> rows) {
    if (image < 0 || image >= kMaxImages || nx <= 0 || ny <= 0 || (size_t) nx * ny > (size_t) kMaxImageRows || rows.size() != (size_t) nx * ny * D)
        throw std::runtime_error("engine: bad image embedding");
    std::lock_guard<std::mutex> lk(imgMu);
    images[image] = Image{nx, ny, std::make_shared<const std::vector<float>>(std::move(rows))};
}

void EngineImpl::drop_image(int image) {
    std::lock_guard<std::mutex> lk(imgMu);
    images.erase(image);
}

// rope[t] = (cos, sin) of the DH / 2 rotary pairs at position pos0 + t
void EngineImpl::fill_rope(id<MTLBuffer> buf, int pos0, int n, float base, const int * depth) {
    float * r = (float *) buf.contents;
    const int half = hp.DH / 2;
    double freq[256];
    for (int i = 0; i < half; ++i) freq[i] = pow((double) base, -(double) i / half);
    if (n >= 128 && !depth) {
        const double * fq = freq;
        const size_t per = 64, nch = (size_t) (n + per - 1) / per;
        dispatch_apply(nch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            const int t0 = (int) (ci * per), t1 = std::min(n, t0 + (int) per);
            for (int t = t0; t < t1; ++t) {
                float * row = r + (size_t) t * 2 * half;
                const double p = (double) (pos0 + t);
                for (int i = 0; i < half; ++i) {
                    double s, c;
                    __sincos(p * fq[i], &s, &c);
                    row[2 * i] = (float) c;
                    row[2 * i + 1] = (float) s;
                }
            }
        });
        return;
    }
    for (int t = 0; t < n; ++t) {
        float * row = r + (size_t) t * 2 * half;
        const double p = (double) (pos0 + (depth ? depth[t] : t));
        for (int i = 0; i < half; ++i) {
            double s, c;
            __sincos(p * freq[i], &s, &c);
            row[2 * i] = (float) c;
            row[2 * i + 1] = (float) s;
        }
    }
}

void EngineImpl::fill_rope_rows(id<MTLBuffer> buf, const int * positions, int n, float base) {
    float * r = (float *) buf.contents;
    const int half = hp.DH / 2;
    double freq[256];
    for (int i = 0; i < half; ++i) freq[i] = pow((double) base, -(double) i / half);
    for (int t = 0; t < n; ++t) {
        float * row = r + (size_t) t * 2 * half;
        const double p = (double) positions[t];
        for (int i = 0; i < half; ++i) {
            double s, c;
            __sincos(p * freq[i], &s, &c);
            row[2 * i] = (float) c;
            row[2 * i + 1] = (float) s;
        }
    }
}

// rows of a matrix -> FP16 rows row0, row0 + step, .. of dst
void EngineImpl::expand(const Mat & M, id<MTLBuffer> dst, size_t dstOff, uint32_t row0, uint32_t step) {
    for (const Seg & sg : M.segs) {
        XArgs a{sg.rows, M.K, row0 + sg.row0 * step, step};
        fc(0, 0, sg.fmt);
        threads("k_expand", a, {B(M.buf, sg.off), B(dst, dstOff)}, M.K / 32, sg.rows);
    }
}

// expand the weights of a layer into an FP16 buffer laid out [IN | OUT | GU | DN]
void EngineImpl::dequant(const LayerW & L, id<MTLBuffer> dst) {
    expand(L.IN, dst, wfIN);
    par(); expand(L.OUT, dst, wfOUT);
    par(); expand(L.GU, dst, wfGU);
    par(); expand(L.DN, dst, wfDN);
}

// cur (+)= add (see k_resnorm); out = rmsnorm(cur) * w
void EngineImpl::resnorm(int N, B cur, int addMode, B add, B w2, B w, float eps, B outH, uint32_t ldo, B outF, B tap, uint32_t tapLd, bool emitXS) {
    NormArgs a{(uint32_t) N, eps, (uint32_t) addMode, POST_EPS, outF.buf ? 1u : 0u, ldo, tap.buf ? tapLd : 0u, emitXS ? 1u : 0u};
    if (N <= BMAX) groups("d_resnorm", a, {cur, add, w2, w, outH, outF, tap, B(bXS)}, N, 1, 256);
    else groups("k_resnorm", a, {cur, add, w2, w, outH, outF, tap}, N, 1, 32);
}

// the drafter's keys and values of N positions from P rows holding [k | v] of every drafter layer
void EngineImpl::inject_kv_slot(int s, int N, int pos0, B P, uint32_t ldp, B rope) {
    for (int l = 0; l < dp.nLayers; ++l) {
        if (l > 0) par();
        const LayerW & L = dlayers[l];
        APrepArgs a{(uint32_t) N, (uint32_t) pos0, ldp, (uint32_t) hp.NH, 0, (uint32_t) l * 2 * dDKV, (uint32_t) l * 2 * dDKV + dDKV,
                    (uint32_t) dp.NKV, 1, 1.0f, dp.eps, 0};
        if (kv8) groups("k_attn_prep8", a, {P, B(nil), B(L.small, L.oKN * 4), rope, B(nil), dk_k_slot(s, l), dk_v_slot(s, l), dk_ks_slot(s, l), dk_vs_slot(s, l), B(nil)}, 2 * dp.NKV, N, 32);
        else groups("k_attn_prep", a, {P, B(nil), B(L.small, L.oKN * 4), rope, B(nil), dk_k_slot(s, l), dk_v_slot(s, l)}, 2 * dp.NKV, N, 32);
    }
}

// ----------------------------------------------------------------------------------------------------
// prompt processing: N tokens at positions pos0.., a few command buffers
// ----------------------------------------------------------------------------------------------------
void EngineImpl::forward_batch(const int32_t * toks, int N, int pos0, bool wantLogits) {
    pos0 += fakePos;
    ensure_kv(pos0 + N);
    profT = now_s();
    embed_rows(toks, N, (float *) bCur.contents, true);
    fill_rope(bRope, pos0, N, hp.ropeBase);
    if (hasDraft && dp.ropeBase != hp.ropeBase) fill_rope(bRope2, pos0, N, dp.ropeBase);
    prof("embed");
    dump("embd_norm", bCur, N, D, D, false);

    const uint32_t pQt = (kv8 ? 32u : 64u) / (hp.NH / hp.NKV);
    const size_t pAttnGx = (N + pQt - 1) / pQt;

    if ((fastPrefill || onTheFlyI8) && !dumpF) {
        for (int il = 0; il < hp.nLayers; ++il) {
            const LayerW & L = layers[il];
            const int tk = hasDraft ? tapOf[il] : -1;
            NormArgs na1{(uint32_t) N, hp.eps, il > 0 ? 1u : 0u, POST_EPS, 0u, D, tk >= 0 ? FD : 0u, 0u};
            groups("k_resnorm_q8", na1,
                   {B(bCur), B(bA), il > 0 ? B(layers[il - 1].small, layers[il - 1].oPF * 4) : B(nil),
                    B(L.small, L.oN1 * 4), B(bXQ), B(bXSPf), tk >= 0 ? B(bFeat, (size_t) tk * D * 2) : B(nil)},
                   N, 1, 256);
            prof("norm");
            if (onTheFlyI8) { if (!profOn) par(); xhad(L.IN, D, scratchP); prof("xhad"); }
            gemm_i8(onTheFlyI8 ? scratchP : L.pIN, B(bXQ), B(bXSPf), B(bP), N, AIN);
            prof("gemm in");
            APrepArgs pa{(uint32_t) N, (uint32_t) pos0, AIN, 0, 0, 2 * DQ, 2 * DQ + DKV, (uint32_t) hp.NKV, L.swa ? 2u : 0u, 1.0f / sqrtf((float) hp.DH), hp.eps, kv8 ? 1u : 0u};
            if (kv8) groups("k_attn_prep8", pa, {B(bP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bRope), B(bQG), kv_k(il), kv_v(il), kv_ks(il), kv_vs(il), B(bQGS)}, hp.NH + 2 * hp.NKV, N, 32);
            else groups("k_attn_prep", pa, {B(bP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bRope), B(bQG), kv_k(il), kv_v(il)}, hp.NH + 2 * hp.NKV, N, 32);
            AttnArgs aa{(uint32_t) N, (uint32_t) pos0, AIN, DQ, (uint32_t) hp.NKV, L.swa ? (uint32_t) hp.win : 0u, 0, 0};
            if (kv8) groups("k_attn_mpp8", aa, {B(bQG), B(bQGS), kv_k(il), kv_v(il), kv_ks(il), kv_vs(il), B(bP), B(bOh)}, pAttnGx, hp.NKV, 128);
            else groups("k_attn_mpp", aa, {B(bQG), kv_k(il), kv_v(il), B(bP), B(bOh)}, pAttnGx, hp.NKV, 256);
            prof("attention");
            groups("k_quant_h_q8", QuantHQ8Args{(uint32_t) N, DQ, DQ, 0}, {B(bOh), B(bXQ), B(bXSPf)}, N, 1, 256);
            if (onTheFlyI8) { par(); xhad(L.OUT, DQ, scratchP); prof("xhad"); }
            gemm_i8(onTheFlyI8 ? scratchP : L.pOUT, B(bXQ), B(bXSPf), B(bA), N, D);
            prof("gemm out");
            NormArgs na2{(uint32_t) N, hp.eps, 1u, POST_EPS, 0u, D, 0u, 0u};
            groups("k_resnorm_q8", na2, {B(bCur), B(bA), B(L.small, L.oPA * 4), B(L.small, L.oN2 * 4), B(bXQ), B(bXSPf), B(nil)}, N, 1, 256);
            prof("norm");
            if (onTheFlyI8) { if (!profOn) par(); xhad(L.GU, D, scratchP); prof("xhad"); }
            gemm_i8(onTheFlyI8 ? scratchP : L.pGU, B(bXQ), B(bXSPf), B(bH), N, 2 * FF, /*halfOut=*/true);
            prof("gemm gate/up");
            groups("k_act_q8", ActArgs{(uint32_t) N, 0, 0, 0}, {B(bH), B(bXQ), B(bXSPf)}, N, 1, 256);
            prof("act");
            if (onTheFlyI8) { if (!profOn) par(); xhad(L.DN, D, scratchP); prof("xhad"); }
            gemm_i8(onTheFlyI8 ? scratchP : L.pDN, B(bXQ), B(bXSPf), B(bA), N, D);
            prof("gemm down");
            if (il == 1 || (il & 7) == 7) flush(false);
        }
        if (wantLogits) {
            resnorm(1, B(bCur, (size_t) (N - 1) * D * 4), 1, B(bA, (size_t) (N - 1) * D * 4),
                    B(layers.back().small, layers.back().oPF * 4), B(bOutNorm), hp.eps, B(bXh), D, B(nil), B(nil), 0, /*emitXS=*/true);
            useMm8 = passMm8[1];
            mv(1, 0, head, B(bXh), D, B(bLogits), hp.vocab, /*xsReady=*/true);
            CapArgs cp{(uint32_t) hp.vocab, hp.logitScale, hp.softcap, 0};
            threads("k_softcap", cp, {B(bLogits)}, hp.vocab, 1);
        }
        prof("head");
        if (hasDraft) {
            groups("k_quant_h_q8", QuantHQ8Args{(uint32_t) N, FD, D, 0}, {B(bFeat), B(bFeatQ), B(bXSPf)}, N, 1, 256);
            if (onTheFlyI8) { par(); xhad(dFC, D, scratchP); }
            gemm_i8(onTheFlyI8 ? scratchP : pDFC, B(bFeatQ), B(bXSPf), B(bA), N, D);
            NormArgs dna{(uint32_t) N, dp.eps, 0u, POST_EPS, 0u, D, 0u, 0u};
            groups("k_resnorm_q8", dna, {B(bA), B(nil), B(nil), B(bDNorms), B(bXQ), B(bXSPf), B(nil)}, N, 1, 256);
            if (onTheFlyI8) { par(); xhad(dKV, D, scratchP); }
            gemm_i8(onTheFlyI8 ? scratchP : pDKV, B(bXQ), B(bXSPf), B(bP), N, dKVALL);
            inject_kv(N, pos0, B(bP), dKVALL, dp.ropeBase != hp.ropeBase ? bRope2 : bRope);
            prof("drafter cache");
        }
    } else {
        for (int il = 0; il < hp.nLayers; ++il) {
            const LayerW & L = layers[il];
            dequant(L, bWf);
            prof("dequant");
            const int tk = hasDraft ? tapOf[il] : -1;
            resnorm(N, B(bCur), il > 0 ? 1 : 0, B(bA), il > 0 ? B(layers[il - 1].small, layers[il - 1].oPF * 4) : B(nil), B(L.small, L.oN1 * 4), hp.eps,
                    B(bXh), D, B(nil), tk >= 0 ? B(bFeat, (size_t) tk * D * 2) : B(nil), FD);
            prof("norm");
            if (dumpF) {
                if (il > 0) dump("l_out-" + std::to_string(il - 1), bCur, N, D, D, false);
                dump("attn_norm-" + std::to_string(il), bXh, N, D, D, true);
            }
            gemm(B(bXh), B(bWf, wfIN), B(bP), N, AIN, D, D, AIN);
            prof("gemm in");
            APrepArgs pa{(uint32_t) N, (uint32_t) pos0, AIN, 0, 0, 2 * DQ, 2 * DQ + DKV, (uint32_t) hp.NKV, L.swa ? 2u : 0u, 1.0f / sqrtf((float) hp.DH), hp.eps, kv8 ? 1u : 0u};
            if (kv8) groups("k_attn_prep8", pa, {B(bP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bRope), B(bQG), kv_k(il), kv_v(il), kv_ks(il), kv_vs(il), B(bQGS)}, hp.NH + 2 * hp.NKV, N, 32);
            else groups("k_attn_prep", pa, {B(bP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bRope), B(bQG), kv_k(il), kv_v(il)}, hp.NH + 2 * hp.NKV, N, 32);
            AttnArgs aa{(uint32_t) N, (uint32_t) pos0, AIN, DQ, (uint32_t) hp.NKV, L.swa ? (uint32_t) hp.win : 0u, 0, 0};
            if (kv8) groups("k_attn_mpp8", aa, {B(bQG), B(bQGS), kv_k(il), kv_v(il), kv_ks(il), kv_vs(il), B(bP), B(bOh)}, pAttnGx, hp.NKV, 128);
            else groups("k_attn_mpp", aa, {B(bQG), kv_k(il), kv_v(il), B(bP), B(bOh)}, pAttnGx, hp.NKV, 256);
            prof("attention");
            if (dumpF) {
                flush(true);
                dump("Kcur_rope-" + std::to_string(il), kv_k(il).buf, N, DKV, DKV, true, kv_k(il).off);
                const uint32_t gqa = hp.NH / hp.NKV;
                id<MTLBuffer> t = new_buf((size_t) N * DQ * 2);
                for (int n = 0; n < N; ++n)
                    for (int h = 0; h < hp.NH; ++h)
                        memcpy((char *) t.contents + ((size_t) n * hp.NH + h) * hp.DH * 2,
                               (char *) bQG.contents + (((size_t) (h / gqa) * N + n) * gqa + h % gqa) * hp.DH * 2, hp.DH * 2);
                dump("Qcur_rope-" + std::to_string(il), t, N, DQ, DQ, true);
                drop_buf(t);
            }
            dump("attn_gated-" + std::to_string(il), bOh, N, DQ, DQ, true);
            gemm(B(bOh), B(bWf, wfOUT), B(bA), N, D, DQ, DQ, D);
            prof("gemm out");
            dump("attn_o_proj-" + std::to_string(il), bA, N, D, D, false);
            resnorm(N, B(bCur), 1, B(bA), B(L.small, L.oPA * 4), B(L.small, L.oN2 * 4), hp.eps, B(bXh), D);
            prof("norm");
            gemm(B(bXh), B(bWf, wfGU), B(bH), N, 2 * FF, D, D, 2 * FF);
            prof("gemm gate/up");
            ActArgs ca{(uint32_t) N, 0, 0, 0};
            threads("k_act", ca, {B(bH), B(bAct)}, FF / 4, N);
            prof("act");
            gemm_sliced(B(bAct), B(bWf, wfDN), B(bA), N, D, FF, D, FF / 4);
            prof("gemm down");
            dump("ffn_out-" + std::to_string(il), bA, N, D, D, false);
            if ((il & 7) == 7) flush(false);
        }
        resnorm(N, B(bCur), 1, B(bA), B(layers.back().small, layers.back().oPF * 4), B(bOutNorm), hp.eps, B(bXh), D);
        if (dumpF) {
            dump("l_out-" + std::to_string(hp.nLayers - 1), bCur, N, D, D, false);
            dump("result_norm", bXh, N, D, D, true);
        }
        if (wantLogits) {
            useMm8 = passMm8[1];
            mv(1, 0, head, B(bXh, (size_t) (N - 1) * D * 2), D, B(bLogits), hp.vocab);
            CapArgs cp{(uint32_t) hp.vocab, hp.logitScale, hp.softcap, 0};
            threads("k_softcap", cp, {B(bLogits)}, hp.vocab, 1);
        }
        prof("head");
        if (hasDraft) {
            gemm_sliced(B(bFeat), B(dFCh), B(bA), N, D, FD, D, D);
            resnorm(N, B(bA), 0, B(nil), B(nil), B(bDNorms), dp.eps, B(bXh), D);
            gemm(B(bXh), B(dKVh), B(bP), N, dKVALL, D, D, dKVALL);
            inject_kv(N, pos0, B(bP), dKVALL, dp.ropeBase != hp.ropeBase ? bRope2 : bRope);
            prof("drafter cache");
        }
    }
    flush(true);

    pos0 -= fakePos;
    Slot & sl = slots[activeSlot];
    sl.passPos = pos0 + N - 1; sl.passN = 1; sl.curRow = 0;
    sl.passDep[0] = 0; sl.passPar[0] = -1; sl.passIsTree = false; sl.pathRows.clear();
    sl.passTok[0] = toks[N - 1];
    lastStepBatched = false;
}

// ----------------------------------------------------------------------------------------------------
// generation
// ----------------------------------------------------------------------------------------------------
// y[b][r] (op)= <W_r, x_b> for the rows of W and Bn right-hand sides.  mode 0 stores f32, 1 adds.  xsReady: bXS
// already holds the unit sums of x (from d_resnorm or d_swiglu_xs), which 4-bit rows need.
void EngineImpl::mv(int Bn, int mode, const Mat & W, B x, uint32_t ldx, B y, uint32_t ldy, bool xsReady, B xsBuf) {
    MvArgs a{W.K, ldx, ldy, (uint32_t) Bn};
    const B xsb = xsBuf.buf ? xsBuf : B(bXS);
    for (const Seg & sg : W.segs) {
        const B w(W.buf, sg.off);
        const bool canSplit = W.segs.size() == 1 && y.off == 0 && Bn <= BMAX && y.buf != bDGU;
        const bool split3 = canSplit && (W.K == FF || W.K == FD) && W.rows == D;
        const bool split2 = canSplit && !split3 && ((W.rows <= 2048 && W.K >= D) || (skAttn && ((W.rows == D && W.K == DQ) || (W.rows == AIN && W.K == D))));
        if (Bn == 1 && mode == 0 && !useMm8 && sg.rows % 32 == 0) {
            const char * k1 = (sg.fmt == F_Q4KT) ? "d_mv1_q4kt" : (sg.fmt == F_N4L) ? "d_mv1_n4l" : (sg.fmt == F_Q8T) ? "d_mv1_q8t" : nullptr;
            if (k1) {
                if (split3 || split2) {
                    const uint32_t sk = split3 ? 3u : 2u;
                    MvArgs sa{W.K, ldx, ldy, 1u | (sk << 16)};
                    groups(k1, sa, {w, x, B(bDGU)}, sg.rows / 32, sk, 128);
                    const uint32_t n4f = ldy / 4;
                    threads(split3 ? "d_reduce3" : "d_reduce2", ActArgs{n4f, n4f, 0, 0}, {B(bDGU), y}, n4f, 1);
                } else {
                    const B out(y.buf, y.off + (size_t) sg.row0 * 4);
                    groups(k1, a, {w, x, out}, sg.rows / 32, 1, 128);
                }
                continue;
            }
        }
        if (useMm8 && mode == 0 && (sg.fmt == F_Q8T || sg.fmt == F_N4L || sg.fmt == F_Q4KT)) {
            const bool needXS = (sg.fmt == F_N4L || sg.fmt == F_Q4KT);
            if (needXS && !xsReady && &sg == &W.segs[0]) {
                fc(Bn);
                threads("d_xsum", a, {x, xsb}, W.K / 32, Bn);
            }
            const char * kn = mm_kname(sg.fmt, Bn);
            if (split3) {
                MvArgs sa{W.K, ldx, ldy, (uint32_t) Bn | (3u << 16)};
                groups(kn, sa, {w, x, B(bDGU), xsb}, sg.rows / m8t, 3, Bn > 16 ? 128 : 64);
                const uint32_t n4f = (uint32_t) (Bn * ldy / 4);
                threads("d_reduce3", ActArgs{n4f, n4f, 0, 0}, {B(bDGU), y}, n4f, 1);
            } else if (split2) {
                MvArgs sa{W.K, ldx, ldy, (uint32_t) Bn | (2u << 16)};
                groups(kn, sa, {w, x, B(bDGU), xsb}, sg.rows / m8t, 2, Bn > 16 ? 128 : 64);
                const uint32_t n4f = (uint32_t) (Bn * ldy / 4);
                threads("d_reduce2", ActArgs{n4f, n4f, 0, 0}, {B(bDGU), y}, n4f, 1);
            } else {
                const B out(y.buf, y.off + (size_t) sg.row0 * 4);
                groups(kn, a, {w, x, out, xsb}, sg.rows / m8t, 1, Bn > 16 ? 128 : 64);
            }
            continue;
        }
        fc(Bn, mode, sg.fmt);
        groups("d_mv", a, {w, x, B(y.buf, y.off + (size_t) sg.row0 * 4)}, sg.rows / mvr, 1, 32);
    }
}

// attention of Bn tokens at pos0.. over a cache (their own keys and values are already in it); queries in bDQG.
// Returns true if d_attn_merge ran and already populated transposed bXS for outH.
bool EngineImpl::dec_attention(int nKV, B K, B V, B KS, B VS, int Bn, int pos0, B P, uint32_t ldp, bool hasGate, uint32_t gateOff,
                               int win, bool causal, B outH, uint32_t ldo, bool tree) {
    const int kBase = win && pos0 + 1 > win ? (pos0 + 1 - win) / AC * AC : 0;
    const int totalKeys = pos0 + Bn - kBase;
    const int rows = Bn * (hp.NH / nKV), nTiles = (rows + AQ - 1) / AQ;
    const int qGroups = nKV * nTiles;
    const int targetChunks = std::max(1, (64 + qGroups - 1) / qGroups);
    int ck = ((totalKeys + targetChunks - 1) / targetChunks + AC - 1) / AC * AC;
    ck = std::max(256, std::min(CHUNK_KEYS, ck));
    const int nChunks = std::min(partChunks, std::max(1, (totalKeys + ck - 1) / ck));
    if (nChunks * ck < totalKeys) ck = ((totalKeys + nChunks - 1) / nChunks + AC - 1) / AC * AC;
    DAttnArgs a{(uint32_t) pos0, (uint32_t) nChunks, (uint32_t) ck, (uint32_t) kBase, (uint32_t) nKV, (uint32_t) win, causal ? 1u : 0u, ldp, ldo,
                gateOff, hasGate ? 1u : 0u, tree ? 1u : 0u};
    fc(Bn);
    if (kv8) groups("d_attn_chunk8", a, {B(bDQG), K, V, KS, VS, B(bPart), B(bTree), P, outH}, nChunks, qGroups, 32 * ANSG);
    else groups("d_attn_chunk", a, {B(bDQG), K, V, B(bPart), B(bTree), P, outH}, nChunks, qGroups, 32 * ANSG);
    if (nChunks > 1) {
        fc(Bn);
        groups("d_attn_merge", a, {B(bPart), P, outH, B(bXS)}, hp.NH, Bn, 32);
        return true;
    }
    return false;
}

// Evaluate Bn tokens at positions pos..: the first is certain, the rest are drafts.  Every row writes its keys and
// values (and the drafter's) at its position; rows of rejected drafts are overwritten when the position is
// evaluated again.
void EngineImpl::run_pass(const int32_t * toks, int Bn, int pos, const int * parent) {
    Slot & sl = slots[activeSlot];
    compact();
    ensure_kv(pos + Bn);
    profT = now_s();
    useMm8 = passMm8[Bn];
    embed_rows(toks, Bn, (float *) bDCur.contents, true);
    sl.passIsTree = false;
    uint32_t * tr = (uint32_t *) bTree.contents;
    for (int i = 0; i < Bn; ++i) {
        sl.passPar[i] = parent ? parent[i] : i - 1;
        sl.passDep[i] = i ? sl.passDep[sl.passPar[i]] + 1 : 0;
        if (sl.passDep[i] != i) sl.passIsTree = true;
        tr[2 * i] = (uint32_t) sl.passDep[i];
        tr[2 * i + 1] = (i ? tr[2 * sl.passPar[i] + 1] : 0u) | (1u << i);
    }
    const bool tree = sl.passIsTree;
    fill_rope(bDRope, pos, Bn, hp.ropeBase, sl.passDep);
    if (hasDraft && dp.ropeBase != hp.ropeBase) fill_rope(bDRope2, pos, Bn, dp.ropeBase, sl.passDep);

    for (int il = 0; il < hp.nLayers; ++il) {
        const LayerW & L = layers[il];
        const int tk = hasDraft ? tapOf[il] : -1;
        resnorm(Bn, B(bDCur), il > 0 ? 1 : 0, B(bDA), il > 0 ? B(layers[il - 1].small, layers[il - 1].oPF * 4) : B(nil), B(L.small, L.oN1 * 4), hp.eps,
                B(bDXh), LDX, B(nil), tk >= 0 ? B(bDFeat, (size_t) tk * D * 2) : B(nil), FD, /*emitXS=*/true);
        if (profFine) prof("d norm");
        mv(Bn, 0, L.IN, B(bDXh), LDX, B(bDP), AIN, /*xsReady=*/true);
        if (profFine) prof("d mv in");
        APrepArgs pa{(uint32_t) Bn, (uint32_t) pos, AIN, 0, 0, 2 * DQ, 2 * DQ + DKV, (uint32_t) hp.NKV, L.swa ? 2u : 0u, 1.0f / sqrtf((float) hp.DH), hp.eps, 0};
        if (kv8) groups("k_attn_prep8", pa, {B(bDP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bDRope), B(bDQG), kv_k(il), kv_v(il), kv_ks(il), kv_vs(il), B(nil)}, hp.NH + 2 * hp.NKV, Bn, 32);
        else groups("k_attn_prep", pa, {B(bDP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bDRope), B(bDQG), kv_k(il), kv_v(il)}, hp.NH + 2 * hp.NKV, Bn, 32);
        const bool outXs = dec_attention(hp.NKV, kv_k(il), kv_v(il), kv_ks(il), kv_vs(il), Bn, pos, B(bDP), AIN, true, DQ, L.swa ? hp.win : 0, true, B(bDXh), LDX, tree);
        if (profFine) prof("d attention");
        mv(Bn, 0, L.OUT, B(bDXh), LDX, B(bDA), D, /*xsReady=*/outXs);
        if (profFine) prof("d mv out");
        resnorm(Bn, B(bDCur), 1, B(bDA), B(L.small, L.oPA * 4), B(L.small, L.oN2 * 4), hp.eps, B(bDXh), LDX, B(nil), B(nil), 0, /*emitXS=*/true);
        if (profFine) prof("d norm");
        mv(Bn, 0, L.GU, B(bDXh), LDX, B(bDGU), 2 * FF, /*xsReady=*/true);
        if (profFine) prof("d mv gu");
        groups("d_swiglu_xs", ActArgs{(uint32_t) Bn, 0, 0, 0}, {B(bDGU), B(bDAct), B(bXS)}, FF / 128, Bn, 32);
        if (profFine) prof("d act");
        mv(Bn, 0, L.DN, B(bDAct), FF, B(bDA), D, /*xsReady=*/true);
        if (profFine) prof("d mv down");
        else if (profOn) prof(L.swa ? "local layer" : "global layer");
        else if (il == 1 || il == 17 || il == 35) flush(false);
    }
    resnorm(Bn, B(bDCur), 1, B(bDA), B(layers.back().small, layers.back().oPF * 4), B(bOutNorm), hp.eps, B(bDXh), LDX, B(nil), B(nil), 0, /*emitXS=*/true);
    if (hasDraft && !profOn) {
        // Overlap drafter feature fusion (bDFeat -> bXS2 -> bDA) with head (bDXh, bXS -> bLogits) + k_softcap.
        const bool dfcN4 = useMm8 && !dFC.segs.empty() && (dFC.segs[0].fmt == F_N4L || dFC.segs[0].fmt == F_Q4KT);
        if (dfcN4) {
            par();
            fc(Bn);
            threads("d_xsum", MvArgs{FD, FD, D, (uint32_t) Bn}, {B(bDFeat), B(bXS2)}, FD / 32, Bn);
        }
        mv(Bn, 0, head, B(bDXh), LDX, B(bLogits), hp.vocab, /*xsReady=*/true);
        par();
        mv(Bn, 0, dFC, B(bDFeat), FD, B(bDA), D, /*xsReady=*/dfcN4, B(bXS2));
        CapArgs cp{(uint32_t) (Bn * hp.vocab), hp.logitScale, hp.softcap, 0};
        threads("k_softcap", cp, {B(bLogits)}, (size_t) Bn * hp.vocab, 1);
        par();
        resnorm(Bn, B(bDA), 0, B(nil), B(nil), B(bDNorms), dp.eps, B(bDXh), LDX, B(nil), B(nil), 0, /*emitXS=*/true);
        mv(Bn, 0, dKV, B(bDXh), LDX, B(bDP), dKVALL, /*xsReady=*/true);
        inject_kv(Bn, pos, B(bDP), dKVALL, dp.ropeBase != hp.ropeBase ? bDRope2 : bDRope);
        flush(true);
    } else {
        mv(Bn, 0, head, B(bDXh), LDX, B(bLogits), hp.vocab, /*xsReady=*/true);
        CapArgs cp{(uint32_t) (Bn * hp.vocab), hp.logitScale, hp.softcap, 0};
        threads("k_softcap", cp, {B(bLogits)}, (size_t) Bn * hp.vocab, 1);
        prof("head");
        if (hasDraft) {
            mv(Bn, 0, dFC, B(bDFeat), FD, B(bDA), D);
            resnorm(Bn, B(bDA), 0, B(nil), B(nil), B(bDNorms), dp.eps, B(bDXh), LDX, B(nil), B(nil), 0, /*emitXS=*/true);
            mv(Bn, 0, dKV, B(bDXh), LDX, B(bDP), dKVALL, /*xsReady=*/true);
            inject_kv(Bn, pos, B(bDP), dKVALL, dp.ropeBase != hp.ropeBase ? bDRope2 : bDRope);
        }
        flush(true);
        prof("drafter cache");
    }

    sl.passPos = pos; sl.passN = Bn; sl.curRow = 0;
    sl.pathRows.clear();
    for (int i = 0; i < Bn; ++i) sl.passTok[i] = toks[i];
    lastStepBatched = false;
}

// Batched multi-slot decode step: evaluates 1 token per slot across Bn independent GPU slots
// (2 <= Bn <= kMaxParallel <= BMAX), reading all dense projection, FFN, head, and DFlash weights once.
void EngineImpl::forward_slots_batch(const int * sids, const int32_t * toks, int Bn) {
    int pos[EngineOptions::kMaxParallel];
    for (int b = 0; b < Bn; ++b) {
        Slot & sl = slots[sids[b]];
        if ((int) sl.seq.size() >= opt.max_ctx) throw std::runtime_error("engine: context is full");
        if (toks[b] < 0 || toks[b] >= hp.vocab) throw std::runtime_error("engine: step_batch() takes vocabulary tokens only");
        if (sl.passIsTree && !sl.pathRows.empty()) compact_slot(sids[b]);
        pos[b] = (int) sl.seq.size();
    }
    for (int b = 0; b < Bn; ++b) ensure_kv_slot(sids[b], pos[b] + 1);

    useMm8 = passMm8[Bn];
    embed_rows(toks, Bn, (float *) bDCur.contents, true);
    fill_rope_rows(bDRope, pos, Bn, hp.ropeBase);
    if (hasDraft && dp.ropeBase != hp.ropeBase) fill_rope_rows(bDRope2, pos, Bn, dp.ropeBase);

    const size_t slotPartBytes = (size_t) partChunks * hp.NH * (hp.DH + 4) * 4;
    const int rows1 = hp.NH / hp.NKV;
    const int nTiles1 = (rows1 + AQ - 1) / AQ;
    const int qGroups1 = hp.NKV * nTiles1;
    const int targetChunks1 = std::max(1, (64 + qGroups1 - 1) / qGroups1);

    DAttnArgs slotArgs[EngineOptions::kMaxParallel];
    int slotNChunks[EngineOptions::kMaxParallel];

    for (int il = 0; il < hp.nLayers; ++il) {
        const LayerW & L = layers[il];
        const int tk = hasDraft ? tapOf[il] : -1;
        resnorm(Bn, B(bDCur), il > 0 ? 1 : 0, B(bDA),
                il > 0 ? B(layers[il - 1].small, layers[il - 1].oPF * 4) : B(nil),
                B(L.small, L.oN1 * 4), hp.eps,
                B(bDXh), LDX, B(nil), tk >= 0 ? B(bDFeat, (size_t) tk * D * 2) : B(nil), FD, /*emitXS=*/true);
        mv(Bn, 0, L.IN, B(bDXh), LDX, B(bDP), AIN, /*xsReady=*/true);

        // Per-slot Q/K/V prep into each slot's KV cache (concurrent across slots)
        for (int b = 0; b < Bn; ++b) {
            if (b > 0) par();
            const int s = sids[b];
            APrepArgs pa{1u, (uint32_t) pos[b], AIN, 0, 0, 2 * DQ, 2 * DQ + DKV, (uint32_t) hp.NKV,
                         L.swa ? 2u : 0u, 1.0f / sqrtf((float) hp.DH), hp.eps, 0};
            const B pRow(bDP, (size_t) b * AIN * 4);
            const B rRow(bDRope, (size_t) b * hp.DH * 4);
            const B qRow(bDQG, (size_t) b * DQ * 2);
            if (kv8) groups("k_attn_prep8", pa, {pRow, B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), rRow, qRow, kv_k_slot(s, il), kv_v_slot(s, il), kv_ks_slot(s, il), kv_vs_slot(s, il), B(nil)}, hp.NH + 2 * hp.NKV, 1, 32);
            else groups("k_attn_prep", pa, {pRow, B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), rRow, qRow, kv_k_slot(s, il), kv_v_slot(s, il)}, hp.NH + 2 * hp.NKV, 1, 32);
        }

        // Per-slot attention chunks (concurrent across slots, disjoint slices of bPart)
        const int win = L.swa ? hp.win : 0;
        for (int b = 0; b < Bn; ++b) {
            if (b > 0) par();
            const int s = sids[b];
            const int p0 = pos[b];
            const int kBase = win && p0 + 1 > win ? (p0 + 1 - win) / AC * AC : 0;
            const int totalKeys = p0 + 1 - kBase;
            int ck = ((totalKeys + targetChunks1 - 1) / targetChunks1 + AC - 1) / AC * AC;
            ck = std::max(256, std::min(CHUNK_KEYS, ck));
            const int nChunks = std::min(partChunks, std::max(1, (totalKeys + ck - 1) / ck));
            if (nChunks * ck < totalKeys) ck = ((totalKeys + nChunks - 1) / nChunks + AC - 1) / AC * AC;
            slotNChunks[b] = nChunks;
            slotArgs[b] = DAttnArgs{(uint32_t) p0, (uint32_t) nChunks, (uint32_t) ck, (uint32_t) kBase, (uint32_t) hp.NKV,
                                    (uint32_t) win, 1u, AIN, LDX, DQ, 1u, 0u};
            fc(1);
            const B qRow(bDQG, (size_t) b * DQ * 2);
            const B partSlice(bPart, (size_t) b * slotPartBytes);
            const B pRow(bDP, (size_t) b * AIN * 4);
            const B oRow(bDXh, (size_t) b * LDX * 2);
            if (kv8) groups("d_attn_chunk8", slotArgs[b], {qRow, kv_k_slot(s, il), kv_v_slot(s, il), kv_ks_slot(s, il), kv_vs_slot(s, il), partSlice, B(bTree), pRow, oRow}, nChunks, qGroups1, 32 * ANSG);
            else groups("d_attn_chunk", slotArgs[b], {qRow, kv_k_slot(s, il), kv_v_slot(s, il), partSlice, B(bTree), pRow, oRow}, nChunks, qGroups1, 32 * ANSG);
        }

        // Per-slot attention merge for slots with nChunks > 1 (offset bXS by b floats so parallel merges never collide)
        bool firstMerge = true;
        bool allMerged = true;
        for (int b = 0; b < Bn; ++b) {
            if (slotNChunks[b] <= 1) { allMerged = false; continue; }
            if (!firstMerge) par();
            firstMerge = false;
            fc(1);
            groups("d_attn_merge", slotArgs[b],
                   {B(bPart, (size_t) b * slotPartBytes), B(bDP, (size_t) b * AIN * 4),
                    B(bDXh, (size_t) b * LDX * 2), B(bXS, (size_t) b * 4)},
                   hp.NH, 1, 32);
        }

        mv(Bn, 0, L.OUT, B(bDXh), LDX, B(bDA), D, /*xsReady=*/allMerged);
        resnorm(Bn, B(bDCur), 1, B(bDA), B(L.small, L.oPA * 4), B(L.small, L.oN2 * 4), hp.eps, B(bDXh), LDX, B(nil), B(nil), 0, /*emitXS=*/true);
        mv(Bn, 0, L.GU, B(bDXh), LDX, B(bDGU), 2 * FF, /*xsReady=*/true);
        groups("d_swiglu_xs", ActArgs{(uint32_t) Bn, 0, 0, 0}, {B(bDGU), B(bDAct), B(bXS)}, FF / 128, Bn, 32);
        mv(Bn, 0, L.DN, B(bDAct), FF, B(bDA), D, /*xsReady=*/true);
        if (il == 1 || il == 17 || il == 35) flush(false);
    }

    resnorm(Bn, B(bDCur), 1, B(bDA), B(layers.back().small, layers.back().oPF * 4), B(bOutNorm), hp.eps, B(bDXh), LDX, B(nil), B(nil), 0, /*emitXS=*/true);
    if (hasDraft) {
        const bool dfcN4 = useMm8 && !dFC.segs.empty() && (dFC.segs[0].fmt == F_N4L || dFC.segs[0].fmt == F_Q4KT);
        if (dfcN4) {
            par();
            fc(Bn);
            threads("d_xsum", MvArgs{FD, FD, D, (uint32_t) Bn}, {B(bDFeat), B(bXS2)}, FD / 32, Bn);
        }
        mv(Bn, 0, head, B(bDXh), LDX, B(bLogits), hp.vocab, /*xsReady=*/true);
        par();
        mv(Bn, 0, dFC, B(bDFeat), FD, B(bDA), D, /*xsReady=*/dfcN4, B(bXS2));
        CapArgs cp{(uint32_t) (Bn * hp.vocab), hp.logitScale, hp.softcap, 0};
        threads("k_softcap", cp, {B(bLogits)}, (size_t) Bn * hp.vocab, 1);
        par();
        resnorm(Bn, B(bDA), 0, B(nil), B(nil), B(bDNorms), dp.eps, B(bDXh), LDX, B(nil), B(nil), 0, /*emitXS=*/true);
        mv(Bn, 0, dKV, B(bDXh), LDX, B(bDP), dKVALL, /*xsReady=*/true);
        id<MTLBuffer> dRope = dp.ropeBase != hp.ropeBase ? bDRope2 : bDRope;
        for (int b = 0; b < Bn; ++b) {
            if (b > 0) par();
            inject_kv_slot(sids[b], 1, pos[b], B(bDP, (size_t) b * dKVALL * 4), dKVALL, B(dRope, (size_t) b * hp.DH * 4));
        }
    } else {
        mv(Bn, 0, head, B(bDXh), LDX, B(bLogits), hp.vocab, /*xsReady=*/true);
        CapArgs cp{(uint32_t) (Bn * hp.vocab), hp.logitScale, hp.softcap, 0};
        threads("k_softcap", cp, {B(bLogits)}, (size_t) Bn * hp.vocab, 1);
    }
    flush(true);

    const double now = now_s();
    for (int b = 0; b < Bn; ++b) {
        Slot & sl = slots[sids[b]];
        sl.seq.push_back(toks[b]);
        sl.passPos = pos[b]; sl.passN = 1; sl.curRow = 0;
        sl.passTok[0] = toks[b]; sl.passPar[0] = -1; sl.passDep[0] = 0;
        sl.passIsTree = false; sl.pathRows.clear();
        sl.lastPassAcc = 0; sl.curPassAcc = 0;
        sl.lastUsed = now;
    }
    lastStepBatched = true;
}

void EngineImpl::step_batch(const int * sids, const int32_t * tokens, int n) {
    if (n <= 0) return;
    @autoreleasepool {
        touch_use();
        if (n == 1) {
            select_slot(sids[0]);
            append(tokens[0]);
            lastStepBatched = false;
            return;
        }
        if (n > maxSlots || n > EngineOptions::kMaxParallel) throw std::runtime_error("engine: step_batch exceeds parallel limit");
        forward_slots_batch(sids, tokens, n);
    }
}

// Move the keys and values of the accepted path of a tree pass from their rows to their positions on the GPU.
void EngineImpl::compact_slot(int s) {
    Slot & sl = slots[s];
    if (sl.passIsTree && !sl.pathRows.empty()) {
        CompactHdr hdr{};
        for (size_t d = 1; d <= sl.pathRows.size() && hdr.nMoves < 32; ++d) {
            const size_t r = (size_t) sl.pathRows[d - 1];
            if (r == d) continue;
            hdr.mv[hdr.nMoves++] = {(uint32_t) (sl.passPos + r), (uint32_t) (sl.passPos + d)};
        }
        if (hdr.nMoves > 0) {
            hdr.width = DKV;
            hdr.layerStride = (uint32_t) ((size_t) sl.kvCap * DKV);
            if (kv8) {
                groups("k_compact8", hdr, {B(sl.bKVK), B(sl.bKVKS)}, hp.nLayers, 1, 64);
                par(); groups("k_compact8", hdr, {B(sl.bKVV), B(sl.bKVVS)}, hp.nLayers, 1, 64);
            } else {
                groups("k_compact", hdr, {B(sl.bKVK)}, hp.nLayers, 1, 64);
                par(); groups("k_compact", hdr, {B(sl.bKVV)}, hp.nLayers, 1, 64);
            }
            if (hasDraft) {
                hdr.width = dDKV;
                hdr.layerStride = (uint32_t) ((size_t) sl.kvCap * dDKV);
                if (kv8) {
                    par(); groups("k_compact8", hdr, {B(sl.bDKK), B(sl.bDKKS)}, dp.nLayers, 1, 64);
                    par(); groups("k_compact8", hdr, {B(sl.bDKV), B(sl.bDKVS)}, dp.nLayers, 1, 64);
                } else {
                    par(); groups("k_compact", hdr, {B(sl.bDKK)}, dp.nLayers, 1, 64);
                    par(); groups("k_compact", hdr, {B(sl.bDKV)}, dp.nLayers, 1, 64);
                }
            }
        }
    }
    sl.passIsTree = false;
    sl.pathRows.clear();
}

// The drafter on the block [anchor, MASK x (nb - 1)] at positions pos..: the anchor is the token about to be
// evaluated, the cache holds the positions before it.  When out/prob are non-null, writes the chain the selector
// picks for the masked positions; always populates the top-K lattice for build_tree().
int EngineImpl::draft_block(int32_t anchor, int pos, int nb, int32_t * out, float * prob) {
    compact();
    ensure_kv(pos + nb);
    int32_t toks[BMAX];
    toks[0] = anchor;
    for (int i = 1; i < nb; ++i) toks[i] = dp.maskId;
    useMm8 = passMm8[nb];
    embed_rows(toks, nb, (float *) bDCur.contents, false);
    fill_rope(bDRope, pos, nb, dp.ropeBase);
    auto conv = [&](int side, B in, const LayerW & L, size_t base, B outH, B outF) {
        ConvArgs a{(uint32_t) nb, (uint32_t) side, (uint32_t) dp.convG, (uint32_t) dp.convK, NCO, LDX, outH.buf ? 1u : 0u, outF.buf ? 1u : 0u};
        groups("k_conv", a, {in, B(bBDyn), B(L.small, base * 4), outH, outF, B(bXS)}, D / 128, nb, 32);
    };
    for (int il = 0; il < dp.nLayers; ++il) {
        const LayerW & L = dlayers[il];
        resnorm(nb, B(bDCur), il > 0 ? 2 : 0, B(bBA), B(nil), B(L.small, L.oN1 * 4), dp.eps, B(bDXh), LDX, B(bBXf), B(nil), 0, /*emitXS=*/true);
        mv(nb, 0, L.CA, B(bDXh), LDX, B(bBDyn), NCO, /*xsReady=*/true);
        conv(0, B(bBXf), L, L.oCA, B(bDXh), B(nil));
        mv(nb, 0, L.IN, B(bDXh), LDX, B(bDP), dAIN, /*xsReady=*/true);
        APrepArgs pa{(uint32_t) nb, (uint32_t) pos, dAIN, 0, 0, DQ, DQ + dDKV, (uint32_t) dp.NKV, 1, 1.0f / sqrtf((float) hp.DH), dp.eps, 0};
        if (kv8) groups("k_attn_prep8", pa, {B(bDP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bDRope), B(bDQG), dk_k(il), dk_v(il), dk_ks(il), dk_vs(il), B(nil)}, hp.NH + 2 * dp.NKV, nb, 32);
        else groups("k_attn_prep", pa, {B(bDP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bDRope), B(bDQG), dk_k(il), dk_v(il)}, hp.NH + 2 * dp.NKV, nb, 32);
        const bool outXs = dec_attention(dp.NKV, dk_k(il), dk_v(il), dk_ks(il), dk_vs(il), nb, pos, B(bDP), dAIN, false, 0, dp.win, false, B(bDXh), LDX);
        mv(nb, 0, L.OUT, B(bDXh), LDX, B(bDA), D, /*xsReady=*/outXs);
        conv(1, B(bDA), L, L.oCA, B(nil), B(bBA));
        resnorm(nb, B(bDCur), 2, B(bBA), B(nil), B(L.small, L.oN2 * 4), dp.eps, B(bDXh), LDX, B(bBXf), B(nil), 0, /*emitXS=*/true);
        mv(nb, 0, L.CF, B(bDXh), LDX, B(bBDyn), NCO, /*xsReady=*/true);
        conv(0, B(bBXf), L, L.oCF, B(bDXh), B(nil));
        mv(nb, 0, L.GU, B(bDXh), LDX, B(bDGU), 2 * FF, /*xsReady=*/true);
        groups("d_swiglu_xs", ActArgs{(uint32_t) nb, 0, 0, 0}, {B(bDGU), B(bDAct), B(bXS)}, FF / 128, nb, 32);
        mv(nb, 0, L.DN, B(bDAct), FF, B(bDA), D, /*xsReady=*/true);
        conv(1, B(bDA), L, L.oCF, B(nil), B(bBA));
        if (!profOn && il == 0) flush(false);
    }
    resnorm(nb, B(bDCur), 2, B(bBA), B(nil), B(bDNorms, (size_t) D * 4), dp.eps, B(bDXh), LDX, B(nil), B(nil), 0, /*emitXS=*/true);
    // candidates and the selector's gate for the masked rows (rows 1..nb-1) only; bXS + 4 bytes shifts token index by 1.
    const int nm = nb - 1;
    useMm8 = passMm8[nm];
    mv(nm, 0, dSel, B(bDXh, (size_t) LDX * 2), LDX, B(bBGate), dp.rank, /*xsReady=*/true, B(bXS, 4));
    par();
    mv(nm, 0, dHead, B(bDXh, (size_t) LDX * 2), LDX, B(bBLogits), hp.vocab, /*xsReady=*/true, B(bXS, 4));
    const int K = dp.topK, R = dp.rank, V = hp.vocab;
    const uint32_t kSplits = 4;
    if (K <= 16)
        groups("k_topk16", TopKArgs{(uint32_t) V, (uint32_t) K, kSplits, 0}, {B(bBLogits), B(bTopIdx), B(bTopVal)}, nm, kSplits, 256);
    flush(true);
    if (profFine) prof("draft gpu");

    latN = nm;
    latCand.resize((size_t) nm * K);
    latUnary.resize((size_t) nm * K);
    if (K <= 16) {
        const int32_t * ti = (const int32_t *) bTopIdx.contents;
        const float * tv = (const float *) bTopVal.contents;
        for (int r = 0; r < nm; ++r) {
            int cur[4] = {0, 0, 0, 0};
            for (int k = 0; k < K; ++k) {
                int bestS = 0;
                float bestV = -INFINITY;
                for (int s = 0; s < (int) kSplits; ++s) {
                    const float v = tv[(r * kSplits + s) * K + cur[s]];
                    if (v > bestV) { bestV = v; bestS = s; }
                }
                latCand[(size_t) r * K + k] = ti[(r * kSplits + bestS) * K + cur[bestS]];
                latUnary[(size_t) r * K + k] = bestV;
                ++cur[bestS];
            }
        }
    } else {
        int32_t * candp = latCand.data();
        float * unaryp = latUnary.data();
        const float * lg = (const float *) bBLogits.contents;
        dispatch_apply(nm, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            const float * l = lg + i * V;
            int32_t * c = candp + i * K;
            float * u = unaryp + i * K;
            int n = 0; float thr = -INFINITY; int at = 0;
            for (int t = 0; t < V; ++t) {
                const float v = l[t];
                if (n == K && !(v > thr)) continue;
                if (n < K) { c[n] = t; u[n] = v; ++n; }
                else { c[at] = t; u[at] = v; }
                if (n == K) { at = 0; for (int k = 1; k < K; ++k) if (u[k] < u[at]) at = k; thr = u[at]; }
            }
        });
    }
    if (profFine) prof("draft topk");
    const float * gate = (const float *) bBGate.contents;
    latGate.assign(gate, gate + (size_t) nm * R);

    if (out && prob) {
        const uint8_t * prevData = selPrevBuf.empty() ? selPrev->data : selPrevBuf.data();
        const uint8_t * nextData = selNextBuf.empty() ? selNext->data : selNextBuf.data();
        const bool fastQ8 = selPrev->type == GG_Q8_0 && selNext->type == GG_Q8_0 && (R % 32 == 0);
        const bool fastBF16 = selPrev->type == GG_BF16 && selNext->type == GG_BF16 && (R % 8 == 0);
        std::vector<float> pv(R), sv((fastQ8 || fastBF16) ? 0 : R), sc(K);
        int32_t pred = anchor;
        for (int i = 0; i < nm; ++i) {
            if (fastQ8) {
                sel_decode_mul_q8(prevData, (size_t) pred, R, gate + (size_t) i * R, pv.data());
            } else if (fastBF16) {
                sel_decode_mul_bf16(prevData, (size_t) pred, R, gate + (size_t) i * R, pv.data());
            } else {
                dequant_range(selPrev->type, prevData, (size_t) pred * R, (size_t) (pred + 1) * R, pv.data(), selPrev->scale);
                vDSP_vmul(pv.data(), 1, gate + (size_t) i * R, 1, pv.data(), 1, R);
            }
            int best = 0;
            for (int k = 0; k < K; ++k) {
                const int32_t c = latCand[(size_t) i * K + k];
                float dot = 0;
                if (fastQ8) dot = sel_dot_q8(nextData, (size_t) c, R, pv.data());
                else if (fastBF16) dot = sel_dot_bf16(nextData, (size_t) c, R, pv.data());
                else {
                    dequant_range(selNext->type, nextData, (size_t) c * R, (size_t) (c + 1) * R, sv.data(), selNext->scale);
                    vDSP_dotpr(sv.data(), 1, pv.data(), 1, &dot, R);
                }
                sc[k] = dot + latUnary[(size_t) i * K + k];
                if (sc[k] > sc[best]) best = k;
            }
            float z = 0;
            for (int k = 0; k < K; ++k) z += expf(sc[k] - sc[best]);
            pred = latCand[(size_t) i * K + best];
            out[i] = pred;
            prob[i] = 1.0f / z;
        }
    }
    return nm;
}

// Best-first tree over the last draft's lattice: node 0 is the anchor, every other node a candidate for the
// position at its depth given its parent, with the probability of the whole path.  Nodes come out in order of
// decreasing probability, so every prefix of the list is itself the best tree of its size.
void EngineImpl::build_tree(int32_t anchor, int budget, std::vector<TNode> & nodes, int off) {
    const int K = dp.topK, R = dp.rank;
    const uint8_t * prevData = selPrevBuf.empty() ? selPrev->data : selPrevBuf.data();
    const uint8_t * nextData = selNextBuf.empty() ? selNext->data : selNextBuf.data();
    const bool fastQ8 = selPrev->type == GG_Q8_0 && selNext->type == GG_Q8_0 && (R % 32 == 0);
    const bool fastBF16 = selPrev->type == GG_BF16 && selNext->type == GG_BF16 && (R % 8 == 0);
    struct Kids { int32_t tok[16]; float p[16]; };
    std::vector<Kids> kids;
    std::vector<float> pv(R), sv((fastQ8 || fastBF16) ? 0 : R);
    auto expand = [&](int node) {
        const TNode nd = nodes[node];
        Kids k{};
        const int i = nd.depth + off;      // row of the lattice the children come from
        if (fastQ8) {
            sel_decode_mul_q8(prevData, (size_t) nd.tok, R, latGate.data() + (size_t) i * R, pv.data());
        } else if (fastBF16) {
            sel_decode_mul_bf16(prevData, (size_t) nd.tok, R, latGate.data() + (size_t) i * R, pv.data());
        } else {
            dequant_range(selPrev->type, prevData, (size_t) nd.tok * R, (size_t) (nd.tok + 1) * R, pv.data(), selPrev->scale);
            vDSP_vmul(pv.data(), 1, latGate.data() + (size_t) i * R, 1, pv.data(), 1, R);
        }
        float sc[16], mx = -INFINITY;
        for (int c = 0; c < K; ++c) {
            const int32_t t = latCand[(size_t) i * K + c];
            float dot = 0;
            if (fastQ8) dot = sel_dot_q8(nextData, (size_t) t, R, pv.data());
            else if (fastBF16) dot = sel_dot_bf16(nextData, (size_t) t, R, pv.data());
            else {
                dequant_range(selNext->type, nextData, (size_t) t * R, (size_t) (t + 1) * R, sv.data(), selNext->scale);
                vDSP_dotpr(sv.data(), 1, pv.data(), 1, &dot, R);
            }
            sc[c] = dot + latUnary[(size_t) i * K + c];
            mx = std::max(mx, sc[c]);
        }
        float z = 0;
        for (int c = 0; c < K; ++c) z += expf(sc[c] - mx);
        int ord[16];
        for (int c = 0; c < K; ++c) ord[c] = c;
        std::sort(ord, ord + K, [&](int a, int b) { return sc[a] > sc[b]; });
        for (int c = 0; c < K; ++c) { k.tok[c] = latCand[(size_t) i * K + ord[c]]; k.p[c] = nd.prob * expf(sc[ord[c]] - mx) / z; }
        kids.resize(nodes.size());
        kids[node] = k;
    };
    struct Ent { float p; int parent, rank; bool operator<(const Ent & o) const { return p < o.p; } };
    std::priority_queue<Ent> pq;
    nodes.clear();
    nodes.push_back({anchor, -1, 0, 0, 1.0f});
    if (latN > off && K <= 16) { expand(0); pq.push({kids[0].p[0], 0, 0}); }
    while ((int) nodes.size() < budget && !pq.empty()) {
        const Ent e = pq.top(); pq.pop();
        const int id = (int) nodes.size();
        nodes.push_back({kids[e.parent].tok[e.rank], e.parent, nodes[e.parent].depth + 1, e.rank, e.p});
        if (e.rank + 1 < K) pq.push({kids[e.parent].p[e.rank + 1], e.parent, e.rank + 1});
        if (nodes[id].depth + off < latN) { expand(id); pq.push({kids[id].p[0], id, 0}); }
    }
}

void EngineImpl::prof_report(const char * what, int n) {
    if (!profOn) return;
    double tot = 0;
    for (auto & kv : profAcc) tot += kv.second;
    fprintf(stderr, "[prof] %s: %d tokens, %.1f ms\n", what, n, tot * 1e3);
    std::vector<std::pair<double, std::string>> v;
    for (auto & kv : profAcc) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    for (auto & e : v) fprintf(stderr, "[prof]   %-14s %8.2f ms  %5.1f%%\n", e.second.c_str(), e.first * 1e3, 100 * e.first / tot);
    profAcc.clear();
}

// ----------------------------------------------------------------------------------------------------
bool EngineImpl::set_prompt(const std::vector<int32_t> & tokens, const std::function<bool(int, int)> & progress) {
    if (tokens.empty()) throw std::runtime_error("engine: empty prompt");
    if ((int) tokens.size() > opt.max_ctx) throw std::runtime_error("engine: prompt exceeds the context limit");
    @autoreleasepool {
    touch_use();
    const double t0 = now_s();
    Slot & sl = slots[activeSlot];
    if (!sl.allocated) alloc_slot_buffers(activeSlot);
    sl.lastUsed = t0;
    sl.finishedStop = false;
    size_t common = 0;
    while (common < sl.seq.size() && common < tokens.size() && sl.seq[common] == tokens[common]) ++common;
    flush(true);
    compact();

    // Cross-slot GPU prefix fork (pure attention: any prefix length forks cleanly from any allocated GPU slot)
    int bestGpuSlot = -1;
    size_t bestGpuCommon = common;
    for (int s = 0; s < maxSlots; ++s) {
        if (s == activeSlot || !slots[s].allocated || slots[s].seq.empty()) continue;
        size_t c = 0;
        const size_t lim = std::min(slots[s].seq.size(), tokens.size());
        while (c < lim && slots[s].seq[c] == tokens[c]) ++c;
        if (c > bestGpuCommon && c >= 64) { bestGpuCommon = c; bestGpuSlot = s; }
    }

    // Check CPU stash too (prefer GPU slot if tied)
    size_t bestStashIdx = SIZE_MAX, bestStashCommon = bestGpuCommon;
    if (opt.kv_sessions > 0) {
        for (size_t i = 0; i < stash.size(); ++i) {
            size_t c = 0;
            while (c < stash[i].tokens.size() && c < tokens.size() && stash[i].tokens[c] == tokens[c]) ++c;
            if (c > bestStashCommon && c >= 64) { bestStashCommon = c; bestStashIdx = i; }
        }
    }

    if (bestStashIdx != SIZE_MAX) {
        StashedSession chosen = std::move(stash[bestStashIdx]);
        stash.erase(stash.begin() + (ptrdiff_t) bestStashIdx);
        if (sl.seq.size() >= 64) stash_current();
        const size_t keepS = std::min(bestStashCommon, tokens.size() - 1);
        restore_session(std::move(chosen), (int) keepS);
        common = bestStashCommon;
    } else if (bestGpuSlot >= 0) {
        if (sl.seq.size() >= 256 && common < sl.seq.size() / 2) stash_current();
        const size_t keepG = std::min(bestGpuCommon, tokens.size() - 1);
        fork_from_slot(activeSlot, bestGpuSlot, (int) keepG);
        common = bestGpuCommon;
    } else if (opt.kv_sessions > 0 && sl.seq.size() >= 256 && common < sl.seq.size() / 2) {
        stash_current();
    }

    ensure_kv((int) tokens.size() + 1024);
    tm = EngineTimings{};
    // The caches are indexed by position, so going back is free.  At least the last prompt token is
    // evaluated (again) to produce logits.
    const size_t keep = std::min(common, tokens.size() - 1);
    if (opt.verbose && keep < sl.seq.size())
        fprintf(stderr, "engine: rollback %zu -> %zu tokens (common prefix %zu)\n", sl.seq.size(), keep, common);
    sl.seq.resize(keep);
    sl.ngIndexed = std::min(sl.ngIndexed, (int) keep);     // positions after the kept prefix get new tokens: index them again
    sl.passN = 0;
    sl.lastPassAcc = 0;
    sl.curPassAcc = 0;
    const size_t start = keep;
    const int total = (int) (tokens.size() - start);
    tm.prompt_cached = (int) start;
    int done = 0;
    while (done < total) {
        const int left = total - done;
        const bool viaDecode = dumpF ? false : fastPrefill
            ? (left <= BMAX)
            : (left <= (onTheFlyI8 ? BMAX : 2 * BMAX) || (passCost[BMAX] > 0 && (float) ((left + BMAX - 1) / BMAX) * passCost[BMAX] < (onTheFlyI8 ? 160.0f : 300.0f)));
        const int n = viaDecode ? std::min(BMAX, left) : std::min(NB_, left);
        const bool last = done + n == total;
        const double tb = now_s();
        const int pos = (int) sl.seq.size();
        if (viaDecode) {
            run_pass(tokens.data() + start + done, n, pos);
            sl.curRow = n - 1;     // every row is a prompt token
        } else {
            forward_batch(tokens.data() + start + done, n, pos, last);
        }
        sl.seq.insert(sl.seq.end(), tokens.begin() + start + done, tokens.begin() + start + done + n);
        done += n;
        prof_report(viaDecode ? "decode (prompt tail)" : "prefill batch", n);
        if (opt.verbose) fprintf(stderr, "engine: %s %d tokens in %.1f ms\n", viaDecode ? "decoded" : "batch of", n, (now_s() - tb) * 1e3);
        tm.prompt_tokens = done;
        tm.prompt_ms = (now_s() - t0) * 1e3;
        if (!last && progress && !progress(done, total)) return false;
    }
    ng_advance();
    tm.prompt_ms = (now_s() - t0) * 1e3;
    lastStepBatched = false;
    return true;
    }
}

void EngineImpl::append(int32_t token) {
    Slot & sl = slots[activeSlot];
    if ((int) sl.seq.size() >= opt.max_ctx) throw std::runtime_error("engine: context is full");
    if (token < 0 || token >= hp.vocab) throw std::runtime_error("engine: append() takes vocabulary tokens only");
    touch_use();
    sl.lastUsed = now_s();
    ng_advance();
    const int pos = (int) sl.seq.size();
    if (dryOn) {
        for (DryTree & t : dry) {
            if (!t.alive) continue;
            int hit = -1;
            for (int j = t.cur + 1; j < (int) t.nodes.size(); ++j) if (t.nodes[j].parent == t.cur && t.nodes[j].tok == token) { hit = j; break; }
            if (hit < 0) { t.alive = false; ++dryCnt; drySum[0] += t.chain; drySum[1] += t.d15; drySum[2] += t.d31; drySum[3] += t.d63; continue; }
            if (t.chainAlive && t.nodes[hit].rank == 0 && t.nodes[hit].depth <= 15) ++t.chain; else t.chainAlive = false;
            if (hit < 16 && t.d15 == t.nodes[hit].depth - 1) ++t.d15;
            if (hit < 32 && t.d31 == t.nodes[hit].depth - 1) ++t.d31;
            if (hit < 64 && t.d63 == t.nodes[hit].depth - 1) ++t.d63;
            t.cur = hit;
        }
        dry.erase(std::remove_if(dry.begin(), dry.end(), [](const DryTree & t) { return !t.alive; }), dry.end());
    }
    // a verified draft: its logits are already there
    if (sl.passN > 0 && pos == sl.passPos + sl.passDep[sl.curRow] + 1) {
        const int hit = drafted_row(token);
        if (hit >= 0) {
            sl.curRow = hit;
            sl.pathRows.push_back(hit);
            ++sl.curPassAcc;
            ++statAccepted;
            ++statAc[sl.passDep[hit]];
            if (statOn) fprintf(stderr, "[draft] row %d depth %d p=%.3f accepted\n", hit, sl.passDep[hit], sl.passProb[hit]);
            sl.seq.push_back(token);
            lastStepBatched = false;
            return;
        }
        if (statOn) fprintf(stderr, "[draft] no node for the token after row %d (depth %d)\n", sl.curRow, sl.passDep[sl.curRow]);
    }
    sl.lastPassAcc = sl.curPassAcc;
    sl.curPassAcc = 0;
    @autoreleasepool {
        int32_t toks[BMAX];
        int par[BMAX];
        toks[0] = token; par[0] = -1;
        int n = 1;
        const int room = std::min(opt.max_ctx - pos, BMAX);
        // the drafter always sees a whole block, as in training (a shorter one only at the end of the context)
        const int nb = hasDraft && opt.draft > 0 ? std::min(dp.block, room) : 1;
        const double td = now_s();
        if (nb > 1) {
            std::vector<TNode> nodes;
            const int budget = std::min(std::min(opt.draft + 1, room), BMAX);
            auto choose = [&](float cost0, float * rateOut) {
                float expect = 1.0f, bestRate = 1.0f / (cost0 + passCost[1]);
                int take = 0;
                for (int i = 1; i < (int) nodes.size(); ++i) {
                    const float cal = (nodes[i].rank == 0 || nodes[i].rank >= 16) ? 1.0f : powf(0.85f, (float) nodes[i].depth);
                    expect += std::min(1.0f, nodes[i].prob * cal * draftBias);
                    const float rate = expect / (cost0 + passCost[i + 1]);
                    if (rate > bestRate) { bestRate = rate; take = i; }
                }
                *rateOut = bestRate;
                return take;
            };

            int32_t tail[32];
            int tailLen = 0;
            const int tStart = std::max(0, pos - 31);
            for (int i = tStart; i < pos; ++i) tail[tailLen++] = sl.seq[i];
            tail[tailLen++] = token;
            int matchLen = 0;
            const int matchPos = lookupOn ? ng_lookup(tail, tailLen, pos, &matchLen) : -1;

            int take = -1;
            float rate = 0;
            // Zero-drafter-cost burst when actively copying verbatim multi-line code spans from context
            if (treeOn && lookupOn && !dryOn && matchPos >= 0 && matchLen >= 16 && sl.lastPassAcc >= 10 && matchPos + 4 < pos) {
                nodes.clear();
                nodes.push_back({token, -1, 0, 0, 1.0f});
                float pJoint = 1.0f;
                for (int k = 0; (int) nodes.size() < budget && matchPos + 1 + k < pos; ++k) {
                    const int32_t ct = sl.seq[matchPos + 1 + k];
                    if (ct < 0 || ct >= hp.vocab) break;
                    pJoint *= 0.93f;
                    nodes.push_back({ct, k, k + 1, 0, pJoint});
                }
                if ((int) nodes.size() >= 8) take = choose(0.0f, &rate);
            }
            if (take < 0) {
                int32_t d[16];
                float p[16];
                const int nd = draft_block(token, pos, nb, treeOn ? nullptr : d, treeOn ? nullptr : p);
                if (dryOn) { dry.emplace_back(); build_tree(token, 64, dry.back().nodes); dry.back().cur = 0; }
                if (treeOn) {
                    build_tree(token, budget, nodes);
                    if (lookupOn && budget > 8) {
                        bool grafted = false;
                        // 1) Extend DFlash's deepest high-confidence chain leaf beyond depth 15 up to budget - 1
                        int bestLeaf = -1;
                        for (int i = 1; i < (int) nodes.size(); ++i) {
                            if (nodes[i].depth == latN && nodes[i].prob >= 0.12f) {
                                if (bestLeaf < 0 || nodes[i].prob > nodes[bestLeaf].prob) bestLeaf = i;
                            }
                        }
                        if (bestLeaf > 0) {
                            int path[32], plen = 0;
                            for (int u = bestLeaf; u >= 0 && plen < 32; u = nodes[u].parent) path[plen++] = u;
                            int32_t cTail[32];
                            int cLen = 0;
                            const int ctxNeed = std::min(pos, 32 - plen);
                            for (int i = pos - ctxNeed; i < pos; ++i) cTail[cLen++] = sl.seq[i];
                            for (int i = plen - 1; i >= 0; --i) cTail[cLen++] = nodes[path[i]].tok;
                            int cMatchLen = 0;
                            const int cPos = ng_lookup(cTail, cLen, pos, &cMatchLen);
                            if (cPos >= 0 && cMatchLen >= 6) {
                                const float pStep = cMatchLen >= 10 ? 0.94f : 0.85f;
                                int cur = bestLeaf;
                                float curP = nodes[cur].prob;
                                for (int k = 0; nodes[cur].depth + 1 < budget && cPos + 1 + k < pos; ++k) {
                                    const int32_t ct = sl.seq[cPos + 1 + k];
                                    if (ct < 0 || ct >= hp.vocab) break;
                                    curP = std::min(curP * pStep, nodes[cur].prob * 0.99f);
                                    if (curP < 0.04f) break;
                                    const int nid = (int) nodes.size();
                                    nodes.push_back({ct, cur, nodes[cur].depth + 1, 16, curP});
                                    cur = nid;
                                    grafted = true;
                                }
                            }
                        }
                        // 2) Graft context suffix continuation from the root only on strong multi-token matches (>= 8 tokens)
                        if (matchPos >= 0 && matchLen >= 8) {
                            const float pStep = matchLen >= 16 ? 0.93f : (matchLen >= 12 ? 0.86f : 0.72f);
                            int cur = 0;
                            float curP = matchLen >= 16 ? 0.96f : (matchLen >= 12 ? 0.85f : 0.60f);
                            const int maxSteps = matchLen >= 16 ? std::min(budget - 1, 24) : std::min(budget - 1, 10);
                            for (int k = 0; k < maxSteps && nodes[cur].depth + 1 < budget && matchPos + 1 + k < pos; ++k) {
                                const int32_t ct = sl.seq[matchPos + 1 + k];
                                if (ct < 0 || ct >= hp.vocab) break;
                                curP *= pStep;
                                int found = -1;
                                for (int j = cur + 1; j < (int) nodes.size(); ++j) {
                                    if (nodes[j].parent == cur && nodes[j].tok == ct) { found = j; break; }
                                }
                                if (found >= 0) {
                                    cur = found;
                                    curP = std::max(curP, nodes[found].prob);
                                } else {
                                    const float np = std::min(curP, nodes[cur].prob * 0.99f);
                                    if (np < 0.04f) break;
                                    const int nid = (int) nodes.size();
                                    nodes.push_back({ct, cur, nodes[cur].depth + 1, 16, np});
                                    cur = nid;
                                    curP = np;
                                    grafted = true;
                                }
                            }
                        }
                        if (grafted) {
                            const int sz = (int) nodes.size();
                            std::vector<int> ord(sz - 1);
                            for (int i = 0; i < sz - 1; ++i) ord[i] = i + 1;
                            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                                if (nodes[a].prob != nodes[b].prob) return nodes[a].prob > nodes[b].prob;
                                if (nodes[a].depth != nodes[b].depth) return nodes[a].depth < nodes[b].depth;
                                return a < b;
                            });
                            const int keepN = std::min(sz, budget);
                            std::vector<int> remap(sz, -1);
                            remap[0] = 0;
                            std::vector<TNode> out;
                            out.reserve(keepN);
                            out.push_back(nodes[0]);
                            for (int i = 0; i < keepN - 1; ++i) {
                                const int old = ord[i];
                                TNode nd = nodes[old];
                                nd.parent = remap[nd.parent];
                                remap[old] = (int) out.size();
                                out.push_back(nd);
                            }
                            nodes.swap(out);
                        }
                    }
                } else {
                    nodes.clear();
                    nodes.push_back({token, -1, 0, 0, 1.0f});
                    float joint = 1.0f;
                    for (int i = 0; i < nd && (int) nodes.size() < budget; ++i) { joint *= p[i]; nodes.push_back({d[i], i, i + 1, 0, joint}); }
                }
                take = choose(draftCost, &rate);
            }
            for (int i = 1; i <= take; ++i) {
                sl.passProb[n] = nodes[i].prob;
                if (nodes[i].depth < BMAX) ++statDr[nodes[i].depth];
                par[n] = nodes[i].parent;
                toks[n++] = nodes[i].tok;
            }
        }
        const double tp = now_s();
        prof("draft");
        run_pass(toks, n, pos, par);
        tDraft += tp - td;
        tPass += now_s() - tp;
        ++statPasses;
        statDrafted += n - 1;
        prof_report("pass", n);
    }
    sl.seq.push_back(token);
}

EngineImpl::EngineImpl(const GGUF & gguf, const EngineOptions & o) : opt(o) {
    profOn = getenv("MG_PROF") != nullptr;
    statOn = getenv("MG_STATS") != nullptr;
    dryOn = getenv("MG_TREE_DRY") != nullptr;
    if (getenv("MG_TREE")) treeOn = atoi(getenv("MG_TREE")) != 0;
    profFine = profOn && atoi(getenv("MG_PROF")) > 1;
    if (getenv("MG_AQ")) AQ = atoi(getenv("MG_AQ"));
    if (getenv("MG_AC")) AC = atoi(getenv("MG_AC"));
    if (getenv("MG_ASG")) ANSG = atoi(getenv("MG_ASG"));
    if (getenv("MG_MVR")) mvr = atoi(getenv("MG_MVR"));
    if (getenv("MG_MM8")) mm8Force = atoi(getenv("MG_MM8"));
    if (getenv("MG_DRAFT_BIAS")) draftBias = (float) atof(getenv("MG_DRAFT_BIAS"));
    if (getenv("MG_TILED")) tiled = atoi(getenv("MG_TILED")) != 0;
    if (getenv("MG_M8SG")) m8sg = atoi(getenv("MG_M8SG"));
    if (getenv("MG_M8T")) m8t = atoi(getenv("MG_M8T"));
    if (getenv("MG_FAKEPOS")) fakePos = atoi(getenv("MG_FAKEPOS"));
    if (getenv("MG_DRAFT_Q8")) draft4 = atoi(getenv("MG_DRAFT_Q8")) == 0;
    if (getenv("MG_LOOKUP")) lookupOn = atoi(getenv("MG_LOOKUP")) != 0;
    if (getenv("MG_SERIAL")) useSerial = atoi(getenv("MG_SERIAL")) != 0;
    if (getenv("MG_SK_ATTN")) skAttn = atoi(getenv("MG_SK_ATTN")) != 0;
    kv8 = opt.kv8 || (getenv("MG_KV8") && atoi(getenv("MG_KV8")) != 0);
    if (getenv("MG_DUMP")) kv8 = false;   // the dump reads the caches as FP16
    if (getenv("MG_SESSIONS")) opt.kv_sessions = atoi(getenv("MG_SESSIONS"));
    if (const char * v = getenv("MG_STASH_TTL_S")) stashTtlS = std::max(0.0, atof(v));
    if (const char * v = getenv("MG_DRAFT_TURNS")) draftTurns = std::max(0, atoi(v));
    if (const char * v = getenv("MG_STASH_STOP_TTL_S")) stashStopTtlS = std::max(0.0, atof(v));
    const uint64_t physMem = [NSProcessInfo processInfo].physicalMemory;
    if (getenv("MG_LOW_MEM")) opt.low_mem = true;
    if (getenv("MG_PRECISE") && atoi(getenv("MG_PRECISE")) != 0) { opt.precise = true; opt.fast = false; }
    useFast = (opt.fast || (getenv("MG_FAST") && atoi(getenv("MG_FAST")) != 0)) && !opt.precise && !getenv("MG_DUMP");
    fastPrefill = !opt.low_mem && !opt.precise && !getenv("MG_DUMP") && physMem >= (80ull << 30);
    if (opt.parallel == 0 && getenv("MG_PARALLEL")) opt.parallel = atoi(getenv("MG_PARALLEL"));
    if (opt.parallel > 0) maxSlots = std::clamp(opt.parallel, 1, EngineOptions::kMaxParallel);
    else maxSlots = (physMem >= (96ull << 30) && !opt.low_mem) ? 8 : (physMem >= (64ull << 30) ? 6 : 4);

    dev = MTLCreateSystemDefaultDevice();
    if (!dev) throw std::runtime_error("engine: no Metal device");
    queue = [dev newCommandQueue];
    {
        MTLResidencySetDescriptor * d = [MTLResidencySetDescriptor new];
        d.label = @"muse";
        d.initialCapacity = 512;
        NSError * err = nil;
        rset = [dev newResidencySetWithDescriptor:d error:&err];
        if (rset) [queue addResidencySet:rset];
        else if (opt.verbose) fprintf(stderr, "engine: no residency set (%s)\n", err.localizedDescription.UTF8String);
    }
    bDummy = new_buf(65536, true);
    force8 = getenv("MG_FORCE_Q8") != nullptr;
    opt.draft = std::max(0, std::min(opt.draft, BMAX - 1));
    if (!opt.draft_model.empty()) dfile = std::make_unique<GGUF>(opt.draft_model);
    load_hparams(gguf);
    build_library();
    @autoreleasepool {
        load_weights(gguf);
        rset_commit();
    }
    weightGpuBytes = (size_t) [dev currentAllocatedSize];
    alloc_state();
    // warm up: build every pipeline and fault in the scratch buffers so the first request is not slow
    {
        const double t0 = now_s();
        std::vector<int32_t> warm(2112);
        for (size_t i = 0; i < warm.size(); ++i) warm[i] = (int32_t) (1000 + (37 * i) % 30000);
        const bool p = profOn;
        profOn = false;
        const size_t tiledBytes = fmtBytes[F_Q8T] + fmtBytes[F_N4L] + fmtBytes[F_Q4KT];
        size_t totalBytes = 0;
        for (int f = 0; f < F_COUNT; ++f) totalBytes += fmtBytes[f];
        const bool anyQ8 = tiledBytes > 0;
        const bool allTiled = anyQ8 && tiledBytes == totalBytes;
        const bool tryMm8 = anyQ8 && mm8Force != 0;

        // Pre-compile all compute pipelines in parallel across CPU cores
        struct PipeSpec { const char * name; int b, mode, fmt; };
        std::vector<PipeSpec> specs = {
            {"d_resnorm", -1, 0, 0}, {"d_swiglu_xs", -1, 0, 0}, {"d_reduce2", -1, 0, 0}, {"d_reduce3", -1, 0, 0},
            {kv8 ? "k_compact8" : "k_compact", -1, 0, 0},
            {kv8 ? "k_attn_prep8" : "k_attn_prep", -1, 0, 0},
            {kv8 ? "k_attn_mpp8" : "k_attn_mpp", -1, 0, 0},
            {"k_softcap", -1, 0, 0},
        };
        if (fastPrefill || onTheFlyI8) {
            specs.push_back({"k_gemm_i8", -1, 0, 0});
            specs.push_back({"k_gemm_i8_64", -1, 0, 0});
            specs.push_back({"k_gemm_i8_32", -1, 0, 0});
            specs.push_back({"k_gemm_i8_h", -1, 0, 0});
            specs.push_back({"k_gemm_i8_h64", -1, 0, 0});
            specs.push_back({"k_gemm_i8_h32", -1, 0, 0});
            specs.push_back({"k_resnorm_q8", -1, 0, 0});
            specs.push_back({"k_quant_h_q8", -1, 0, 0});
            specs.push_back({"k_act_q8", -1, 0, 0});
        }
        if (onTheFlyI8) {
            if (fmtBytes[F_N4L]) specs.push_back({"k_xhad_n4l", -1, 0, 0});
            if (fmtBytes[F_Q4KT]) specs.push_back({"k_xhad_q4kt", -1, 0, 0});
            if (fmtBytes[F_Q8T]) specs.push_back({"k_xhad_q8t", -1, 0, 0});
        }
        if (hasDraft) {
            specs.push_back({"k_topk16", -1, 0, 0});
            specs.push_back({"k_conv", -1, 0, 0});
        }
        if (fmtBytes[F_Q4KT]) specs.push_back({"d_mv1_q4kt", -1, 0, 0});
        if (fmtBytes[F_N4L]) specs.push_back({"d_mv1_n4l", -1, 0, 0});
        if (fmtBytes[F_Q8T]) specs.push_back({"d_mv1_q8t", -1, 0, 0});
        if (tryMm8) {
            if (fmtBytes[F_Q8T]) {
                specs.push_back({"d_mm8_8", -1, 0, 0});
                specs.push_back({"d_mm8_16", -1, 0, 0});
                specs.push_back({"d_mm8_24", -1, 0, 0});
                specs.push_back({"d_mm8_32", -1, 0, 0});
            }
            if (fmtBytes[F_N4L]) {
                specs.push_back({"d_mm4_8", -1, 0, 0});
                specs.push_back({"d_mm4_16", -1, 0, 0});
                specs.push_back({"d_mm4_24", -1, 0, 0});
                specs.push_back({"d_mm4_32", -1, 0, 0});
            }
            if (fmtBytes[F_Q4KT]) {
                specs.push_back({"d_mm4k_8", -1, 0, 0});
                specs.push_back({"d_mm4k_16", -1, 0, 0});
                specs.push_back({"d_mm4k_24", -1, 0, 0});
                specs.push_back({"d_mm4k_32", -1, 0, 0});
            }
        }
        for (int n = 1; n <= BMAX; ++n) {
            specs.push_back({kv8 ? "d_attn_chunk8" : "d_attn_chunk", n, 0, 0});
            specs.push_back({"d_attn_merge", n, 0, 0});
            if (tryMm8 && (fmtBytes[F_N4L] || fmtBytes[F_Q4KT])) specs.push_back({"d_xsum", n, 0, 0});
            if (!tryMm8 || !allTiled || n <= 2) {
                for (int f = 0; f < F_COUNT; ++f)
                    if (fmtBytes[f]) specs.push_back({"d_mv", n, 0, f});
            }
        }
        std::vector<id<MTLComputePipelineState>> built(specs.size());
        std::vector<std::string> errs(specs.size());
        const PipeSpec * spData = specs.data();
        id<MTLComputePipelineState> __strong * builtData = built.data();
        std::string * errData = errs.data();
        id<MTLDevice> devLocal = dev;
        id<MTLLibrary> libLocal = lib;
        dispatch_apply(specs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
            @autoreleasepool {
                const PipeSpec s = spData[idx];
                NSError * err = nil;
                id<MTLFunction> fn;
                if (s.b >= 0) {
                    MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
                    const uint32_t vals[3] = {(uint32_t) s.b, (uint32_t) s.mode, (uint32_t) s.fmt};
                    for (int i = 0; i < 3; ++i) [cv setConstantValue:&vals[i] type:MTLDataTypeUInt atIndex:i];
                    fn = [libLocal newFunctionWithName:[NSString stringWithUTF8String:s.name] constantValues:cv error:&err];
                } else {
                    fn = [libLocal newFunctionWithName:[NSString stringWithUTF8String:s.name]];
                }
                if (!fn) { errData[idx] = std::string("engine: missing kernel ") + s.name; return; }
                id<MTLComputePipelineState> ps = [devLocal newComputePipelineStateWithFunction:fn error:&err];
                if (!ps) { errData[idx] = std::string("engine: pipeline ") + s.name + ": " + (err ? err.localizedDescription.UTF8String : "error"); return; }
                builtData[idx] = ps;
            }
        });
        for (const std::string & e : errs) if (!e.empty()) throw std::runtime_error(e);
        for (size_t idx = 0; idx < specs.size(); ++idx) {
            char key[96];
            snprintf(key, sizeof key, "%s/%d/%d/%d", specs[idx].name, specs[idx].b, specs[idx].mode, specs[idx].fmt);
            pipes[key] = built[idx];
        }

        const int wPos = 2048;
        set_prompt(std::vector<int32_t>(warm.begin(), warm.begin() + wPos), nullptr);
        for (int i = 0; i < 2; ++i) append(warm[i]);

        const int userDraft = opt.draft;
        auto time_pass = [&](int n, bool mm) {
            passMm8[n] = mm;
            double best = 1e9;
            for (int r = 0; r < 2; ++r) {
                const double t1 = now_s();
                run_pass(warm.data() + wPos, n, wPos);
                best = std::min(best, now_s() - t1);
            }
            return (float) (best * 1e3);
        };
        reset();
        set_prompt(std::vector<int32_t>(warm.begin(), warm.begin() + wPos), nullptr);
        // Measure at the ends of the matmul kernels' buckets (1-8, 9-16, 17-24, 25-BMAX).  With every matrix
        // tiled a pass costs what its bucket costs.  A file that also has rows for the plain kernel (IQ2, IQ3)
        // pays for those per token, so its cost rises within a bucket: measure both ends of the buckets a
        // draft can use and interpolate.
        const std::vector<int> at = allTiled ? std::vector<int>{1, 2, 8, 16, 24, BMAX} : std::vector<int>{1, 2, 8, 9, 16, 17, 24, BMAX};
        float cMv[BMAX + 1] = {}, cMm[BMAX + 1] = {};
        for (size_t k = 0; k < at.size(); ++k) {
            const int n = at[k];
            if (n > 0 && k > 0 && n <= at[k - 1]) continue;
            const bool skipMv = tryMm8 && allTiled && n > 2 && cMm[2] <= cMv[2] * 1.15f;
            cMv[n] = skipMv ? 1e9f : time_pass(n, false);
            cMm[n] = tryMm8 ? time_pass(n, true) : cMv[n];
            if (k == 0) continue;
            for (int m = at[k - 1] + 1; m < n; ++m) {
                const float f = (float) (m - at[k - 1]) / (float) (n - at[k - 1]);
                cMv[m] = cMv[at[k - 1]] + f * (cMv[n] - cMv[at[k - 1]]);
                // Bucketed d_mm8/d_mm4 pays the bucket step immediately upon crossing 2->3, 8->9, 16->17, 24->25
                if (allTiled && n >= 8) cMm[m] = std::max(cMm[at[k - 1]], cMm[n] - 0.05f * (float) (n - m));
                else cMm[m] = cMm[at[k - 1]] + f * (cMm[n] - cMm[at[k - 1]]);
            }
        }
        for (int n = 1; n <= BMAX; ++n) {
            passMm8[n] = tryMm8 && (cMm[n] < cMv[n] || mm8Force > 0);
            passCost[n] = passMm8[n] ? cMm[n] : cMv[n];
            if (n > 1) passCost[n] = std::max(passCost[n], passCost[n - 1]);
        }
        if (hasDraft) {
            draft_block(warm[wPos], wPos, dp.block, nullptr, nullptr);
            double best = 1e9;
            for (int r = 0; r < 3; ++r) {
                const double t1 = now_s();
                draft_block(warm[wPos], wPos, dp.block, nullptr, nullptr);
                best = std::min(best, now_s() - t1);
            }
            draftCost = (float) (best * 1e3);
        }
        opt.draft = userDraft;
        if (opt.verbose) {
            fprintf(stderr, "engine: pass of 1..%d tokens (ms):", BMAX);
            for (int n = 1; n <= BMAX; ++n) fprintf(stderr, " %.0f%s", passCost[n], passMm8[n] ? "*" : "");
            fprintf(stderr, "; draft %.1f ms\n", draftCost);
        }
        reset();
        statPasses = statDrafted = statAccepted = 0;
        for (int i = 0; i < BMAX; ++i) statDr[i] = statAc[i] = 0;
        tDraft = tPass = 0;
        profOn = p;
        if (opt.verbose) fprintf(stderr, "engine: warm-up %.2fs\n", now_s() - t0);
    }
    if (getenv("MG_DUMP")) dumpF = fopen(getenv("MG_DUMP"), "wb");
    touch_use();
    if (rset) {
        // warm-keeping workload: a small GEMM on its own queue and buffers
        id<MTLCommandQueue> hbQueue = [dev newCommandQueue];
        id<MTLComputePipelineState> hbPipe = pipe("k_gemm_hh_f");
        static const uint32_t hn = 256, hm = 512, hk = 2304;
        id<MTLBuffer> hbB = [dev newBufferWithLength:hn * hk * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> hbA = [dev newBufferWithLength:hm * hk * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> hbC = [dev newBufferWithLength:hn * hm * 4 options:MTLResourceStorageModeShared];
        heartbeat = std::thread([this, hbQueue, hbPipe, hbB, hbA, hbC] {
            int tick = 0;
            while (!hbStop.load()) {
                const double idle = now_s() - lastUse.load();
                const bool active = opt.keep_wired_s <= 0 || idle < (double) opt.keep_wired_s;
                if (active && tick % 5 == 0) {
                    std::lock_guard<std::mutex> lk(rsetMu);
                    [rset requestResidency];
                }
                // after idling the GPU drops to a low power state and the next batch runs ~2x slower for a
                // few hundred milliseconds; a tiny periodic workload prevents that
                if (idle > 0.05 && idle < (double) opt.keep_warm_s) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> c = [hbQueue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                        [e setComputePipelineState:hbPipe];
                        GemmArgs a{hn, hm, hk, hk, hm, 0, 0, 0};
                        [e setBytes:&a length:sizeof(a) atIndex:0];
                        [e setBuffer:hbB offset:0 atIndex:1];
                        [e setBuffer:hbA offset:0 atIndex:2];
                        [e setBuffer:hbC offset:0 atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(hm / 64, hn / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                        [c commit];
                    }
                }
                ++tick;
                usleep(100 * 1000);
            }
            if (opt.verbose && statPasses) {
                fprintf(stderr, "engine: %ld passes, %ld drafted, %ld accepted; drafting %.1f ms and evaluation %.1f ms per pass\n  accepted/drafted by position:",
                        statPasses, statDrafted, statAccepted, tDraft / statPasses * 1e3, tPass / statPasses * 1e3);
                for (int i = 1; i < BMAX; ++i) if (statDr[i]) fprintf(stderr, " %ld/%ld", statAc[i], statDr[i]);
                fprintf(stderr, "\n");
            }
            if (dryCnt) fprintf(stderr, "engine: tree dry run over %ld drafts: tokens matched per draft: chain %.2f, tree of 15 %.2f, 31 %.2f, 63 %.2f\n",
                                dryCnt, drySum[0] / dryCnt, drySum[1] / dryCnt, drySum[2] / dryCnt, drySum[3] / dryCnt);
        });
    }
}

std::unique_ptr<Engine> Engine::create(const GGUF & gguf, const EngineOptions & opt) {
    @autoreleasepool {
        return std::make_unique<EngineImpl>(gguf, opt);
    }
}

}  // namespace mg
