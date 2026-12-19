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
#include <atomic>
#include <mutex>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>
#include <queue>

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
struct GemmArgs { uint32_t N, M, K, ldb, ldc, pad0, pad1, pad2; };
struct GemmSArgs { uint32_t N, M, K, ldb, ldc, k0, ks, acc; };
struct NormArgs { uint32_t N; float eps; uint32_t addMode; float eps2; uint32_t wantF, ldo, tapLd, pad; };
struct ActArgs { uint32_t N, pad0, pad1, pad2; };
struct CapArgs { uint32_t n; float scale, cap; uint32_t pad; };
struct APrepArgs { uint32_t N, pos0, ldp, u0, qOff, kOff, vOff, nKV, rope; float qscale, eps; uint32_t pad; };
struct AttnArgs { uint32_t N, pos0, ldp, gateOff, nKV, win, pad0, pad1; };
struct DAttnArgs { uint32_t pos0, nChunks, chunkKeys, kBase, nKV, win, causal, ldp, ldo, gateOff, hasGate, tree; };
struct MvArgs { uint32_t K, ldx, ldy, pad; };
struct ConvArgs { uint32_t N, side, group, kernel, ldd, ldo, wantH, wantF; };

struct B {
    id<MTLBuffer> buf;
    size_t off = 0;
    B(id<MTLBuffer> b, size_t o = 0) : buf(b), off(o) {}
};

#ifndef MG_BMAX
#define MG_BMAX 16
#endif
const int BMAX = MG_BMAX;  // max tokens per generation pass
const int CHUNK_KEYS = 1024;
const float POST_EPS = 1e-8f;   // epsilon of the norms after attention and after the FFN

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

struct LayerW {
    bool swa = false;
    Mat IN;                          // [q | gate | k | v] x D        (drafter: [q | k | v])
    Mat OUT, G, U, DN;               // output projection, FFN gate / up / down
    Mat CA, CF;                      // drafter: projections to the convolution coefficients (attention, FFN)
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
    const float * logits() override { return (const float *) bLogits.contents + (size_t) curRow * hp.vocab; }
    int n_ctx_used() const override { return (int) seq.size(); }
    const std::vector<int32_t> & tokens() const override { return seq; }
    void reset() override;
    EngineTimings timings() const override { return tm; }

private:
    // ---- setup
    void load_hparams(const GGUF & g);
    void build_library();
    void load_weights(const GGUF & g);
    void load_drafter();
    void alloc_state();
    id<MTLBuffer> new_buf(size_t bytes, bool touch = false);
    id<MTLComputePipelineState> pipe(const char * name, int fcB = -1, int fcMode = 0, int fcFmt = 0);
    Mat load_mat(const std::vector<const GGTensor *> & ts, uint32_t K);
    id<MTLBuffer> expand_copy(const Mat & M);

    // ---- dispatch helpers
    void begin();
    void flush(bool wait);
    template <typename T>
    void enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out);
    template <typename T>
    void groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t threads);
    template <typename T>
    void threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty);
    void gemm(B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc);
    void gemm_sliced(B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldc, uint32_t slice);
    int AQ = 32, AC = 128, ANSG = 4;   // attention tile: query rows, keys, SIMD groups (kernels.metal)
    int mvr = 2;                        // weight rows per SIMD group of the generation mat-vec (kernels.metal MVR)
    int m8t = 64;                       // rows per tile of the tiled formats
    int m8sg = 2;                       // d_mm8: SIMD groups per threadgroup
    bool tiled = true;                  // store 8-bit rows tiled (F_Q8T), which d_mm8 needs
    int fakePos = 0;                    // profiling aid: pretend prompt batches start this much later
    int fcB = -1, fcMode = 0, fcFmt = 0;   // function constants for the next dispatch
    void fc(int b, int mode = 0, int fmt = 0) { fcB = b; fcMode = mode; fcFmt = fmt; }

    // ---- forward
    void ensure_kv(int upto);
    void embed_rows(const int32_t * toks, int n, float * dst, bool normalize);
    void fill_rope(id<MTLBuffer> buf, int pos0, int n, float base, const int * depth = nullptr);
    struct Image { int nx = 0, ny = 0; std::shared_ptr<const std::vector<float>> rows; };
    std::mutex imgMu;
    std::map<int, Image> images;
    void expand(const Mat & M, id<MTLBuffer> dst, size_t dstOff, uint32_t row0 = 0, uint32_t step = 1);
    void dequant(const LayerW & L, id<MTLBuffer> dst);
    void resnorm(int N, B cur, int addMode, B add, B w2, B w, float eps, B outH, uint32_t ldo, B outF = B(nil), B tap = B(nil), uint32_t tapLd = 0);
    void forward_batch(const int32_t * toks, int N, int pos0, bool wantLogits);
    // generation
    void mv(int Bn, int mode, const Mat & W, B x, uint32_t ldx, B y, uint32_t ldy, id<MTLBuffer> gate = nil);
    void dec_attention(int nKV, id<MTLBuffer> K, id<MTLBuffer> V, int Bn, int pos0, B P, uint32_t ldp, bool hasGate, uint32_t gateOff,
                       int win, bool causal, B outH, uint32_t ldo, bool tree = false);
    void run_pass(const int32_t * toks, int Bn, int pos, const int * parent = nullptr);
    void compact();
    // drafter
    void inject_kv(int N, int pos0, B P, uint32_t ldp, id<MTLBuffer> rope);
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
    void dump(const std::string & name, id<MTLBuffer> buf, size_t rows, size_t cols, size_t ld, bool isHalf) {
        if (!dumpF) return;
        flush(true);
        const int32_t nl = (int32_t) name.size(), nd = 2;
        const int64_t d[4] = {(int64_t) cols, (int64_t) rows, 1, 1};
        fwrite(&nl, 4, 1, dumpF); fwrite(name.data(), 1, nl, dumpF); fwrite(&nd, 4, 1, dumpF); fwrite(d, 8, 4, dumpF);
        std::vector<float> row(cols);
        for (size_t r = 0; r < rows; ++r) {
            if (isHalf) { const __fp16 * h = (const __fp16 *) buf.contents + r * ld; for (size_t i = 0; i < cols; ++i) row[i] = h[i]; }
            else memcpy(row.data(), (const float *) buf.contents + r * ld, cols * 4);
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
    bool force8 = false;                  // MG_FORCE_Q8: store every quantized tensor as 8-bit rows
    size_t fmtBytes[F_COUNT] = {};

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;

    // dimensions
    uint32_t D = 0, FF = 0, DQ = 0, DKV = 0, AIN = 0, LDX = 0;
    uint32_t dDKV = 0, dAIN = 0, dKVALL = 0, FD = 0, NCO = 0, PW = 0;   // drafter: KV width, [q|k|v] rows, k/v rows of all layers, feature width, conv coefficients; P row width

    // weights
    std::vector<LayerW> layers;
    Mat head;
    id<MTLBuffer> bOutNorm;
    id<MTLBuffer> bWf;               // FP16 scratch: [IN | OUT | GU | DN] of the layer being processed
    size_t wfIN = 0, wfOUT = 0, wfGU = 0, wfDN = 0;      // byte offsets
    // drafter weights
    std::vector<LayerW> dlayers;
    Mat dFC, dKV, dSel;              // feature fusion [D x FD], k|v rows of all layers [dKVALL x D], selector gate [rank x D]
    id<MTLBuffer> dFCh, dKVh;        // FP16 copies of dFC and dKV for prompt processing
    id<MTLBuffer> bDNorms;           // drafter: encoder norm, output norm
    std::vector<int> tapOf;          // per target layer: index among the drafter's taps, or -1

    // attention caches: one row of keys and one of values per position
    int kvCap = 0;
    std::vector<id<MTLBuffer>> kvK, kvV;     // per layer
    std::vector<id<MTLBuffer>> dkK, dkV;     // per drafter layer
    std::vector<int32_t> seq;

    // speculation: the last pass evaluated passN tokens starting at position passPos
    int passPos = 0, passN = 0, curRow = 0;
    int32_t passTok[BMAX] = {};
    // the rows of a pass form a tree (a chain for prompt tokens): parent row, depth; position = passPos + depth.
    // Rows are stored in the caches at passPos + row; compact() moves the accepted path to its positions.
    int passPar[BMAX] = {}, passDep[BMAX] = {};
    std::vector<int> pathRows;      // accepted rows after row 0, by depth
    bool passIsTree = false, treeOn = true;
    id<MTLBuffer> bTree;
    float passProb[BMAX] = {};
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
    id<MTLBuffer> bCur, bXh, bP, bOh, bA, bH, bAct, bQG, bRope, bFeat, bLogits, bDummy;
    id<MTLBuffer> bDCur, bDXh, bDAct, bDP, bDA, bDQG, bDRope, bDG, bDFeat, bPart;
    id<MTLBuffer> bDU, bXS;
    id<MTLBuffer> bBXf, bBA, bBDyn, bBGate, bBLogits;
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
        enc = [cb computeCommandEncoder];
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
}

template <typename T>
void EngineImpl::enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out) {
    begin();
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
    if (gx == 0 || gy == 0) { fcB = -1; return; }
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
}

template <typename T>
void EngineImpl::threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty) {
    if (tx == 0 || ty == 0) { fcB = -1; return; }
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
        hasDraft = true;
    }
}

void EngineImpl::build_library() {
    NSString * src = [[NSString alloc] initWithBytes:kernels_metal_src length:kernels_metal_src_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions * o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion4_0;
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
Mat EngineImpl::load_mat(const std::vector<const GGTensor *> & ts, uint32_t K) {
    Mat M;
    M.K = K;
    struct Part { const GGTensor * t; int fmt; size_t off; };
    std::vector<Part> parts;
    size_t off = 0;
    for (const GGTensor * t : ts) {
        if (!is2d(*t) || t->dims[0] != K || K % 256 || t->dims[1] % 8)
            throw std::runtime_error("engine: unexpected shape for tensor " + t->name);
        const uint32_t rows = (uint32_t) t->dims[1];
        int fmt = native_fmt(t->type, K, force8);
        if (fmt == F_Q8 && tiled && rows % m8t == 0) fmt = F_Q8T;
        if (fmt == F_N4 && tiled && rows % m8t == 0) fmt = F_N4L;
        if (M.segs.empty() || M.segs.back().fmt != fmt) {
            off = (off + 15) & ~(size_t) 15;
            Seg sg;
            sg.fmt = fmt; sg.row0 = M.rows; sg.off = off;
            M.segs.push_back(sg);
        }
        M.segs.back().rows += rows;
        parts.push_back({t, fmt, off});
        off += (size_t) rows * fmt_row_bytes(fmt, K);
        fmtBytes[fmt] += (size_t) rows * fmt_row_bytes(fmt, K);
        M.rows += rows;
    }
    M.buf = new_buf(off + 65536);
    uint8_t * base = (uint8_t *) M.buf.contents;
    for (const Part & pt : parts) {
        const size_t rows = pt.t->dims[1], rowB = fmt_row_bytes(pt.fmt, K), per = 16;
        const uint8_t * src = pt.t->data;
        const uint32_t type = pt.t->type;
        const int fmt = pt.fmt;
        uint8_t * dst = base + pt.off;
        dispatch_apply((rows + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            std::vector<float> tmp(K);
            std::vector<uint8_t> rowbuf(fmt == F_Q8T || fmt == F_N4L ? rowB : 0);
            for (size_t r = ci * per; r < std::min(rows, (ci + 1) * per); ++r) {
                if (fmt == F_N4L) {
                    // tiled 4-bit: per unit {64 x (a, b), 64 x 16 bytes}, nibbles re-packed in element order
                    encode_row(type, src, r, K, F_N4, rowbuf.data(), tmp.data());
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
                if (fmt != F_Q8T) { encode_row(type, src, r, K, fmt, dst + r * rowB, tmp.data()); continue; }
                // tiled: unit u of the 64 rows of a tile is one block {64 scales, 64 x 32 codes}
                encode_row(type, src, r, K, F_Q8, rowbuf.data(), tmp.data());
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
    head = load_mat({&g.get("output.weight")}, D);
    check(head, hp.vocab, "output.weight");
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
        L.IN = load_mat({T("attn_q.weight"), T("attn_gate.weight"), T("attn_k.weight"), T("attn_v.weight")}, D);
        check(L.IN, AIN, p + "attn_q/attn_gate/attn_k/attn_v");
        L.OUT = load_mat({T("attn_output.weight")}, DQ);
        check(L.OUT, D, p + "attn_output.weight");
        L.G = load_mat({T("ffn_gate.weight")}, D);
        L.U = load_mat({T("ffn_up.weight")}, D);
        check(L.G, FF, p + "ffn_gate.weight");
        check(L.U, FF, p + "ffn_up.weight");
        L.DN = load_mat({T("ffn_down.weight")}, FF);
        check(L.DN, D, p + "ffn_down.weight");
    }

    wfIN = 0;
    wfOUT = wfIN + (size_t) AIN * D * 2;
    wfGU = wfOUT + (size_t) D * DQ * 2;
    wfDN = wfGU + (size_t) 2 * FF * D * 2;
    bWf = new_buf(wfDN + (size_t) D * FF * 2 + 65536, true);
    if (hasDraft) load_drafter();
    if (opt.verbose) {
        fprintf(stderr, "engine: weights loaded in %.2fs:", now_s() - t0);
        for (int f = 0; f < F_COUNT; ++f)
            if (fmtBytes[f]) fprintf(stderr, " %s %.2f GB;", fmt_name(f), (double) fmtBytes[f] / 1e9);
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
    dFC = load_mat({&d.get("fc.weight")}, FD);
    check(dFC, D, "fc.weight");
    dSel = load_mat({&d.get("selector_hidden.weight")}, D);
    check(dSel, dp.rank, "selector_hidden.weight");
    selPrev = &d.get("selector_predecessor.weight");
    selNext = &d.get("selector_successor.weight");
    for (const GGTensor * t : {selPrev, selNext})
        if (!is2d(*t) || (int) t->dims[0] != dp.rank || (int) t->dims[1] != hp.vocab || !dequant_supported(t->type))
            throw std::runtime_error("engine: unexpected selector table " + t->name);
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
        L.IN = load_mat({T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight")}, D);
        check(L.IN, dAIN, p + "attn_q/attn_k/attn_v");
        L.CA = load_mat({T("attn_conv_proj.weight")}, D);
        L.CF = load_mat({T("ffn_conv_proj.weight")}, D);
        check(L.CA, NCO, p + "attn_conv_proj.weight");
        check(L.CF, NCO, p + "ffn_conv_proj.weight");
        L.OUT = load_mat({T("attn_output.weight")}, DQ);
        check(L.OUT, D, p + "attn_output.weight");
        L.G = load_mat({T("ffn_gate.weight")}, D);
        L.U = load_mat({T("ffn_up.weight")}, D);
        check(L.G, FF, p + "ffn_gate.weight");
        check(L.U, FF, p + "ffn_up.weight");
        L.DN = load_mat({T("ffn_down.weight")}, FF);
        check(L.DN, D, p + "ffn_down.weight");
        kv.push_back(T("attn_k.weight"));
        kv.push_back(T("attn_v.weight"));
    }
    dKV = load_mat(kv, D);
    check(dKV, dKVALL, "attn_k/attn_v");
    dFCh = expand_copy(dFC);
    dKVh = expand_copy(dKV);
    flush(true);
}

void EngineImpl::alloc_state() {
    NB_ = std::max(64, opt.batch);
    const size_t N = NB_;
    kvK.resize(hp.nLayers);
    kvV.resize(hp.nLayers);
    dkK.resize(dp.nLayers);
    dkV.resize(dp.nLayers);

    bCur = new_buf(N * D * 4, true);
    bXh = new_buf(N * D * 2, true);
    bP = new_buf(N * PW * 4, true);
    bOh = new_buf(N * DQ * 2, true);
    bA = new_buf(N * D * 4, true);
    bH = new_buf(N * 2 * FF * 4, true);
    bAct = new_buf(N * FF * 2, true);
    bQG = new_buf(N * DQ * 2, true);
    bRope = new_buf(N * hp.DH * 4, true);
    if (hasDraft) bFeat = new_buf(N * FD * 2, true);
    bLogits = new_buf((size_t) BMAX * hp.vocab * 4, true);

    bDCur = new_buf(BMAX * D * 4, true);
    bDXh = new_buf((size_t) BMAX * LDX * 2, true);
    bDAct = new_buf((size_t) BMAX * FF * 2, true);
    bDP = new_buf((size_t) BMAX * PW * 4, true);
    bDA = new_buf(BMAX * D * 4, true);
    bDQG = new_buf((size_t) BMAX * DQ * 2, true);
    bDRope = new_buf(BMAX * hp.DH * 4, true);
    bTree = new_buf(BMAX * 2 * 4, true);
    bDG = new_buf((size_t) BMAX * FF * 4, true);
    bDU = new_buf((size_t) BMAX * FF * 4, true);
    bXS = new_buf((size_t) BMAX * (FF / 32) * 4, true);
    if (hasDraft) {
        bDFeat = new_buf((size_t) BMAX * FD * 2, true);
        bBXf = new_buf(BMAX * D * 4, true);
        bBA = new_buf(BMAX * D * 4, true);
        bBDyn = new_buf((size_t) BMAX * NCO * 4, true);
        bBGate = new_buf((size_t) BMAX * dp.rank * 4, true);
        bBLogits = new_buf((size_t) BMAX * hp.vocab * 4, true);
    }
    reset();
}

void EngineImpl::reset() {
    flush(true);
    seq.clear();
    passPos = 0; passN = 0; curRow = 0;
}

void EngineImpl::ensure_kv(int upto) {
    if (upto <= kvCap) return;
    int cap = std::max(kvCap, 8192);
    while (cap < upto + 256) cap *= 2;   // slack: attention reads whole key tiles
    flush(true);
    auto grow = [&](id<MTLBuffer> __strong & b, size_t width) {
        id<MTLBuffer> n = new_buf((size_t) cap * width * 2, true);
        if (kvCap > 0) memcpy(n.contents, b.contents, (size_t) kvCap * width * 2);
        drop_buf(b);
        b = n;
    };
    for (int l = 0; l < hp.nLayers; ++l) { grow(kvK[l], DKV); grow(kvV[l], DKV); }
    for (int l = 0; l < dp.nLayers; ++l) { grow(dkK[l], dDKV); grow(dkV[l], dDKV); }
    kvCap = cap;
    partChunks = cap / CHUNK_KEYS + 1;
    drop_buf(bPart);
    // per chunk: the rows of all KV heads of a pass (BMAX * NH), each [max, sum, 0, 0, acc (DH)]
    bPart = new_buf((size_t) partChunks * BMAX * hp.NH * (hp.DH + 4) * 4, true);
}

// ----------------------------------------------------------------------------------------------------
// small host-side helpers
// ----------------------------------------------------------------------------------------------------
// Input embeddings of n tokens.  The model normalizes them (rmsnorm without weights); the drafter reads them raw.
void EngineImpl::embed_rows(const int32_t * toks, int n, float * dst, bool normalize) {
    const uint8_t * base = tokEmbd->data;
    const uint32_t type = tokEmbd->type;
    const uint32_t d = D;
    const int vocab = hp.vocab;
    const float eps = hp.eps;
    // rows of image embeddings are used as they are
    std::vector<const float *> rowv(n, nullptr);
    std::vector<std::shared_ptr<const std::vector<float>>> hold;
    {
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
    const float * const * imgRow = rowv.data();
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const int32_t t = toks[i];
        float * o = dst + i * d;
        if (t < 0 && imgRow[i]) memcpy(o, imgRow[i], d * 4);
        else if (t < 0 || t >= vocab) memset(o, 0, d * 4);
        else dequant_range(type, base, (size_t) t * d, (size_t) (t + 1) * d, o);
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
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < half; ++i) {
            const double th = (double) (pos0 + (depth ? depth[t] : t)) * freq[i];
            r[(size_t) t * 2 * half + 2 * i] = (float) cos(th);
            r[(size_t) t * 2 * half + 2 * i + 1] = (float) sin(th);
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

// expand the weights of a layer into an FP16 buffer laid out [IN | OUT | gate/up interleaved | DN]
void EngineImpl::dequant(const LayerW & L, id<MTLBuffer> dst) {
    expand(L.IN, dst, wfIN);
    expand(L.OUT, dst, wfOUT);
    expand(L.G, dst, wfGU, 0, 2);
    expand(L.U, dst, wfGU, 1, 2);
    expand(L.DN, dst, wfDN);
}

// cur (+)= add (see k_resnorm); out = rmsnorm(cur) * w
void EngineImpl::resnorm(int N, B cur, int addMode, B add, B w2, B w, float eps, B outH, uint32_t ldo, B outF, B tap, uint32_t tapLd) {
    NormArgs a{(uint32_t) N, eps, (uint32_t) addMode, POST_EPS, outF.buf ? 1u : 0u, ldo, tap.buf ? tapLd : 0u, 0};
    if (N <= BMAX) groups("d_resnorm", a, {cur, add, w2, w, outH, outF, tap}, N, 1, 1024);
    else groups("k_resnorm", a, {cur, add, w2, w, outH, outF, tap}, N, 1, 32);
}

// the drafter's keys and values of N positions from P rows holding [k | v] of every drafter layer
void EngineImpl::inject_kv(int N, int pos0, B P, uint32_t ldp, id<MTLBuffer> rope) {
    for (int l = 0; l < dp.nLayers; ++l) {
        const LayerW & L = dlayers[l];
        APrepArgs a{(uint32_t) N, (uint32_t) pos0, ldp, (uint32_t) hp.NH, 0, (uint32_t) l * 2 * dDKV, (uint32_t) l * 2 * dDKV + dDKV,
                    (uint32_t) dp.NKV, 1, 1.0f, dp.eps, 0};
        groups("k_attn_prep", a, {P, B(nil), B(L.small, L.oKN * 4), B(rope), B(nil), B(dkK[l]), B(dkV[l])}, 2 * dp.NKV, N, 32);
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
    prof("embed");
    dump("embd_norm", bCur, N, D, D, false);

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
        APrepArgs pa{(uint32_t) N, (uint32_t) pos0, AIN, 0, 0, 2 * DQ, 2 * DQ + DKV, (uint32_t) hp.NKV, L.swa ? 2u : 0u, 1.0f / sqrtf((float) hp.DH), hp.eps, 0};
        groups("k_attn_prep", pa, {B(bP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bRope), B(bQG), B(kvK[il]), B(kvV[il])}, hp.NH + 2 * hp.NKV, N, 32);
        AttnArgs aa{(uint32_t) N, (uint32_t) pos0, AIN, DQ, (uint32_t) hp.NKV, L.swa ? (uint32_t) hp.win : 0u, 0, 0};
        groups("k_attn_mpp", aa, {B(bQG), B(kvK[il]), B(kvV[il]), B(bP), B(bOh)}, (N + AQ - 1) / AQ, hp.NH, 32 * ANSG);
        prof("attention");
        if (dumpF) {
            flush(true);
            dump("Kcur_rope-" + std::to_string(il), kvK[il], N, DKV, DKV, true);     // (prompt at position 0)
            const uint32_t gqa = hp.NH / hp.NKV;
            id<MTLBuffer> t = new_buf((size_t) N * DQ * 2);
            for (int n = 0; n < N; ++n)
                for (int h = 0; h < hp.NH; ++h)
                    memcpy((char *) t.contents + ((size_t) n * hp.NH + h) * hp.DH * 2,
                           (char *) bQG.contents + (((size_t) (h / gqa) * N + n) * gqa + h % gqa) * hp.DH * 2, hp.DH * 2);
            dump("Qcur_rope-" + std::to_string(il), t, N, DQ, DQ, true);             // (pre-scaled by 1/sqrt(DH))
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
        mv(1, 0, head, B(bXh, (size_t) (N - 1) * D * 2), D, B(bLogits), hp.vocab);
        CapArgs cp{(uint32_t) hp.vocab, hp.logitScale, hp.softcap, 0};
        threads("k_softcap", cp, {B(bLogits)}, hp.vocab, 1);
    }
    prof("head");
    if (hasDraft) {
        // the drafter's cache: fuse the hidden states, then keys and values of every drafter layer
        gemm_sliced(B(bFeat), B(dFCh), B(bA), N, D, FD, D, D);
        resnorm(N, B(bA), 0, B(nil), B(nil), B(bDNorms), dp.eps, B(bXh), D);
        gemm(B(bXh), B(dKVh), B(bP), N, dKVALL, D, D, dKVALL);
        if (dp.ropeBase != hp.ropeBase) { flush(true); fill_rope(bRope, pos0, N, dp.ropeBase); }
        inject_kv(N, pos0, B(bP), dKVALL, bRope);
        prof("drafter cache");
    }
    flush(true);

    pos0 -= fakePos;
    passPos = pos0 + N - 1; passN = 1; curRow = 0;
    passDep[0] = 0; passPar[0] = -1; passIsTree = false; pathRows.clear();
    passTok[0] = toks[N - 1];
}

// ----------------------------------------------------------------------------------------------------
// generation
// ----------------------------------------------------------------------------------------------------
// y[b][r] (op)= <W_r, x_b> for the rows of W and Bn right-hand sides.  mode 0 stores f32, 1 adds,
// 3 stores silu(gate[b][r]) * <W_r, x_b> as halves.
void EngineImpl::mv(int Bn, int mode, const Mat & W, B x, uint32_t ldx, B y, uint32_t ldy, id<MTLBuffer> gate) {
    MvArgs a{W.K, ldx, ldy, 0};
    for (const Seg & sg : W.segs) {
        const B w(W.buf, sg.off);
        if (useMm8 && (sg.fmt == F_Q8T || sg.fmt == F_N4L)) {
            const bool n4 = sg.fmt == F_N4L;
            if (n4 && &sg == &W.segs[0]) {
                fc(Bn);
                threads("d_xsum", a, {x, B(bXS)}, W.K / 32, Bn);
            }
            const B out = mode == 0 ? B(y.buf, y.off + (size_t) sg.row0 * 4) : B(bDU, (size_t) sg.row0 * 4);
            fc(Bn, 0, sg.fmt);
            groups(n4 ? "d_mm4" : "d_mm8", a, {w, x, out, B(bXS)}, sg.rows / m8t, 1, 32 * m8sg);
            if (mode != 0) {
                ActArgs ca{(uint32_t) (Bn * ldy / 4), 0, 0, 0};     // (whole rows; a matrix is one segment here)
                threads("d_act", ca, {B(gate), B(bDU), y}, (size_t) Bn * ldy / 4, 1);
            }
            continue;
        }
        fc(Bn, mode, sg.fmt);
        if (mode == 3) groups("d_mv", a, {w, x, B(gate, (size_t) sg.row0 * 4), B(y.buf, y.off + (size_t) sg.row0 * 2)}, sg.rows / mvr, 1, 32);
        else groups("d_mv", a, {w, x, B(y.buf, y.off + (size_t) sg.row0 * 4), B(nil)}, sg.rows / mvr, 1, 32);
    }
}

// attention of Bn tokens at pos0.. over a cache (their own keys and values are already in it); queries in bDQG
void EngineImpl::dec_attention(int nKV, id<MTLBuffer> K, id<MTLBuffer> V, int Bn, int pos0, B P, uint32_t ldp, bool hasGate, uint32_t gateOff,
                               int win, bool causal, B outH, uint32_t ldo, bool tree) {
    const int kBase = win && pos0 + 1 > win ? (pos0 + 1 - win) / AC * AC : 0;
    const int nChunks = (pos0 + Bn - kBase + CHUNK_KEYS - 1) / CHUNK_KEYS;
    const int rows = Bn * (hp.NH / nKV), nTiles = (rows + AQ - 1) / AQ;
    DAttnArgs a{(uint32_t) pos0, (uint32_t) nChunks, CHUNK_KEYS, (uint32_t) kBase, (uint32_t) nKV, (uint32_t) win, causal ? 1u : 0u, ldp, ldo,
                gateOff, hasGate ? 1u : 0u, tree ? 1u : 0u};
    fc(Bn);
    groups("d_attn_chunk", a, {B(bDQG), B(K), B(V), B(bPart), B(bTree)}, nChunks, nKV * nTiles, 32 * ANSG);
    fc(Bn);
    groups("d_attn_merge", a, {B(bPart), P, outH}, hp.NH, Bn, 32);
}

// Evaluate Bn tokens at positions pos..: the first is certain, the rest are drafts.  Every row writes its keys and
// values (and the drafter's) at its position; rows of rejected drafts are overwritten when the position is
// evaluated again.
void EngineImpl::run_pass(const int32_t * toks, int Bn, int pos, const int * parent) {
    compact();
    ensure_kv(pos + Bn);
    profT = now_s();
    useMm8 = passMm8[Bn];
    embed_rows(toks, Bn, (float *) bDCur.contents, true);
    passIsTree = false;
    uint32_t * tr = (uint32_t *) bTree.contents;
    for (int i = 0; i < Bn; ++i) {
        passPar[i] = parent ? parent[i] : i - 1;
        passDep[i] = i ? passDep[passPar[i]] + 1 : 0;
        if (passDep[i] != i) passIsTree = true;
        tr[2 * i] = (uint32_t) passDep[i];
        tr[2 * i + 1] = (i ? tr[2 * passPar[i] + 1] : 0u) | (1u << i);
    }
    const bool tree = passIsTree;
    fill_rope(bDRope, pos, Bn, hp.ropeBase, passDep);

    for (int il = 0; il < hp.nLayers; ++il) {
        const LayerW & L = layers[il];
        const int tk = hasDraft ? tapOf[il] : -1;
        resnorm(Bn, B(bDCur), il > 0 ? 1 : 0, B(bDA), il > 0 ? B(layers[il - 1].small, layers[il - 1].oPF * 4) : B(nil), B(L.small, L.oN1 * 4), hp.eps,
                B(bDXh), LDX, B(nil), tk >= 0 ? B(bDFeat, (size_t) tk * D * 2) : B(nil), FD);
        if (profFine) prof("d norm");
        mv(Bn, 0, L.IN, B(bDXh), LDX, B(bDP), AIN);
        if (profFine) prof("d mv in");
        APrepArgs pa{(uint32_t) Bn, (uint32_t) pos, AIN, 0, 0, 2 * DQ, 2 * DQ + DKV, (uint32_t) hp.NKV, L.swa ? 2u : 0u, 1.0f / sqrtf((float) hp.DH), hp.eps, 0};
        groups("k_attn_prep", pa, {B(bDP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bDRope), B(bDQG), B(kvK[il]), B(kvV[il])}, hp.NH + 2 * hp.NKV, Bn, 32);
        dec_attention(hp.NKV, kvK[il], kvV[il], Bn, pos, B(bDP), AIN, true, DQ, L.swa ? hp.win : 0, true, B(bDXh), LDX, tree);
        if (profFine) prof("d attention");
        mv(Bn, 0, L.OUT, B(bDXh), LDX, B(bDA), D);
        if (profFine) prof("d mv out");
        resnorm(Bn, B(bDCur), 1, B(bDA), B(L.small, L.oPA * 4), B(L.small, L.oN2 * 4), hp.eps, B(bDXh), LDX);
        if (profFine) prof("d norm");
        mv(Bn, 0, L.G, B(bDXh), LDX, B(bDG), FF);
        if (profFine) prof("d mv gate");
        mv(Bn, 3, L.U, B(bDXh), LDX, B(bDAct), FF, bDG);
        if (profFine) prof("d mv up");
        mv(Bn, 0, L.DN, B(bDAct), FF, B(bDA), D);
        if (profFine) prof("d mv down");
        else if (profOn) prof(L.swa ? "local layer" : "global layer");
    }
    resnorm(Bn, B(bDCur), 1, B(bDA), B(layers.back().small, layers.back().oPF * 4), B(bOutNorm), hp.eps, B(bDXh), LDX);
    mv(Bn, 0, head, B(bDXh), LDX, B(bLogits), hp.vocab);
    CapArgs cp{(uint32_t) (Bn * hp.vocab), hp.logitScale, hp.softcap, 0};
    threads("k_softcap", cp, {B(bLogits)}, (size_t) Bn * hp.vocab, 1);
    prof("head");
    if (hasDraft) {
        mv(Bn, 0, dFC, B(bDFeat), FD, B(bDA), D);
        resnorm(Bn, B(bDA), 0, B(nil), B(nil), B(bDNorms), dp.eps, B(bDXh), LDX);
        mv(Bn, 0, dKV, B(bDXh), LDX, B(bDP), dKVALL);
        if (dp.ropeBase != hp.ropeBase) { flush(true); fill_rope(bDRope, pos, Bn, dp.ropeBase, passDep); }
        inject_kv(Bn, pos, B(bDP), dKVALL, bDRope);
    }
    flush(true);
    prof("drafter cache");

    passPos = pos; passN = Bn; curRow = 0;
    pathRows.clear();
    for (int i = 0; i < Bn; ++i) passTok[i] = toks[i];
}

// Move the keys and values of the accepted path of a tree pass from their rows to their positions.
void EngineImpl::compact() {
    if (passIsTree) {
        for (size_t d = 1; d <= pathRows.size(); ++d) {
            const size_t r = (size_t) pathRows[d - 1];
            if (r == d) continue;
            auto mv_row = [&](id<MTLBuffer> b, size_t w) {
                memcpy((char *) b.contents + ((size_t) passPos + d) * w * 2, (char *) b.contents + ((size_t) passPos + r) * w * 2, w * 2);
            };
            for (int l = 0; l < hp.nLayers; ++l) { mv_row(kvK[l], DKV); mv_row(kvV[l], DKV); }
            if (hasDraft) for (int l = 0; l < dp.nLayers; ++l) { mv_row(dkK[l], dDKV); mv_row(dkV[l], dDKV); }
        }
    }
    passIsTree = false;
    pathRows.clear();
}

// The drafter on the block [anchor, MASK x (nb - 1)] at positions pos..: the anchor is the token about to be
// evaluated, the cache holds the positions before it.  Writes the chain the selector picks for the masked
// positions to out[] with the probability it gave each choice; returns their number (nb - 1).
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
        threads("k_conv", a, {in, B(bBDyn), B(L.small, base * 4), outH, outF}, D / 4, nb);
    };
    for (int il = 0; il < dp.nLayers; ++il) {
        const LayerW & L = dlayers[il];
        resnorm(nb, B(bDCur), il > 0 ? 2 : 0, B(bBA), B(nil), B(L.small, L.oN1 * 4), dp.eps, B(bDXh), LDX, B(bBXf));
        mv(nb, 0, L.CA, B(bDXh), LDX, B(bBDyn), NCO);
        conv(0, B(bBXf), L, L.oCA, B(bDXh), B(nil));
        mv(nb, 0, L.IN, B(bDXh), LDX, B(bDP), dAIN);
        APrepArgs pa{(uint32_t) nb, (uint32_t) pos, dAIN, 0, 0, DQ, DQ + dDKV, (uint32_t) dp.NKV, 1, 1.0f / sqrtf((float) hp.DH), dp.eps, 0};
        groups("k_attn_prep", pa, {B(bDP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bDRope), B(bDQG), B(dkK[il]), B(dkV[il])}, hp.NH + 2 * dp.NKV, nb, 32);
        dec_attention(dp.NKV, dkK[il], dkV[il], nb, pos, B(bDP), dAIN, false, 0, dp.win, false, B(bDXh), LDX);
        mv(nb, 0, L.OUT, B(bDXh), LDX, B(bDA), D);
        conv(1, B(bDA), L, L.oCA, B(nil), B(bBA));
        resnorm(nb, B(bDCur), 2, B(bBA), B(nil), B(L.small, L.oN2 * 4), dp.eps, B(bDXh), LDX, B(bBXf));
        mv(nb, 0, L.CF, B(bDXh), LDX, B(bBDyn), NCO);
        conv(0, B(bBXf), L, L.oCF, B(bDXh), B(nil));
        mv(nb, 0, L.G, B(bDXh), LDX, B(bDG), FF);
        mv(nb, 3, L.U, B(bDXh), LDX, B(bDAct), FF, bDG);
        mv(nb, 0, L.DN, B(bDAct), FF, B(bDA), D);
        conv(1, B(bDA), L, L.oCF, B(nil), B(bBA));
    }
    resnorm(nb, B(bDCur), 2, B(bBA), B(nil), B(bDNorms, (size_t) D * 4), dp.eps, B(bDXh), LDX);
    // candidates and the selector's gate for the masked rows only
    const int nm = nb - 1;
    mv(nm, 0, dSel, B(bDXh, (size_t) LDX * 2), LDX, B(bBGate), dp.rank);
    mv(nm, 0, head, B(bDXh, (size_t) LDX * 2), LDX, B(bBLogits), hp.vocab);
    flush(true);
    if (profFine) prof("draft gpu");

    // the topK largest logits of every row
    const int K = dp.topK, R = dp.rank, V = hp.vocab;
    std::vector<int32_t> cand((size_t) nm * K);
    std::vector<float> unary((size_t) nm * K);
    int32_t * candp = cand.data();
    float * unaryp = unary.data();
    const float * lg = (const float *) bBLogits.contents;
    dispatch_apply(nm, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const float * l = lg + i * V;
        int32_t * c = candp + i * K;
        float * u = unaryp + i * K;
        int n = 0;
        float thr = -INFINITY;       // smallest kept value once K are kept
        int at = 0;
        for (int t = 0; t < V; ++t) {
            const float v = l[t];
            if (n == K && !(v > thr)) continue;
            if (n < K) { c[n] = t; u[n] = v; ++n; }
            else { c[at] = t; u[at] = v; }
            if (n == K) {
                at = 0;
                for (int k = 1; k < K; ++k) if (u[k] < u[at]) at = k;
                thr = u[at];
            }
        }
    });
    if (profFine) prof("draft topk");
    // walk the chain: score(k | predecessor) = <next[cand k], prev[predecessor] * gate> + logit(cand k)
    const float * gate = (const float *) bBGate.contents;
    latN = nm; latCand = cand; latUnary = unary; latGate.assign(gate, gate + (size_t) nm * R);
    std::vector<float> pv(R), sv(R), sc(K);
    int32_t pred = anchor;
    for (int i = 0; i < nm; ++i) {
        dequant_range(selPrev->type, selPrev->data, (size_t) pred * R, (size_t) (pred + 1) * R, pv.data());
        vDSP_vmul(pv.data(), 1, gate + (size_t) i * R, 1, pv.data(), 1, R);
        int best = 0;
        for (int k = 0; k < K; ++k) {
            const int32_t c = cand[(size_t) i * K + k];
            dequant_range(selNext->type, selNext->data, (size_t) c * R, (size_t) (c + 1) * R, sv.data());
            float dot = 0;
            vDSP_dotpr(sv.data(), 1, pv.data(), 1, &dot, R);
            sc[k] = dot + unary[(size_t) i * K + k];
            if (sc[k] > sc[best]) best = k;
        }
        float z = 0;
        for (int k = 0; k < K; ++k) z += expf(sc[k] - sc[best]);
        pred = cand[(size_t) i * K + best];
        out[i] = pred;
        prob[i] = 1.0f / z;
    }
    return nm;
}

// Best-first tree over the last draft's lattice: node 0 is the anchor, every other node a candidate for the
// position at its depth given its parent, with the probability of the whole path.  Nodes come out in order of
// decreasing probability, so every prefix of the list is itself the best tree of its size.
void EngineImpl::build_tree(int32_t anchor, int budget, std::vector<TNode> & nodes, int off) {
    const int K = dp.topK, R = dp.rank;
    struct Kids { int32_t tok[16]; float p[16]; };
    std::vector<Kids> kids;
    std::vector<float> pv(R), sv(R);
    auto expand = [&](int node) {
        const TNode nd = nodes[node];
        Kids k{};
        const int i = nd.depth + off;      // row of the lattice the children come from
        dequant_range(selPrev->type, selPrev->data, (size_t) nd.tok * R, (size_t) (nd.tok + 1) * R, pv.data());
        vDSP_vmul(pv.data(), 1, latGate.data() + (size_t) i * R, 1, pv.data(), 1, R);
        float sc[16], mx = -INFINITY;
        for (int c = 0; c < K; ++c) {
            const int32_t t = latCand[(size_t) i * K + c];
            dequant_range(selNext->type, selNext->data, (size_t) t * R, (size_t) (t + 1) * R, sv.data());
            float dot = 0;
            vDSP_dotpr(sv.data(), 1, pv.data(), 1, &dot, R);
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
    size_t common = 0;
    while (common < seq.size() && common < tokens.size() && seq[common] == tokens[common]) ++common;
    flush(true);
    compact();
    tm = EngineTimings{};
    // The caches are indexed by position, so going back is free.  At least the last prompt token is
    // evaluated (again) to produce logits.
    const size_t keep = std::min(common, tokens.size() - 1);
    if (opt.verbose && keep < seq.size())
        fprintf(stderr, "engine: rollback %zu -> %zu tokens (common prefix %zu)\n", seq.size(), keep, common);
    seq.resize(keep);
    passN = 0;
    const size_t start = keep;
    const int total = (int) (tokens.size() - start);
    tm.prompt_cached = (int) start;
    int done = 0;
    while (done < total) {
        const int left = total - done;
        // A batch costs ~0.3 s before its first token (the layer weights are expanded to FP16): short tails go
        // through generation passes instead.
        const bool viaDecode = left <= 2 * BMAX || (passCost[BMAX] > 0 && (float) ((left + BMAX - 1) / BMAX) * passCost[BMAX] < 300.0f);
        const int n = viaDecode ? std::min(BMAX, left) : std::min(NB_, left);
        const bool last = done + n == total;
        const double tb = now_s();
        const int pos = (int) seq.size();
        if (viaDecode) {
            run_pass(tokens.data() + start + done, n, pos);
            curRow = n - 1;     // every row is a prompt token
        } else {
            forward_batch(tokens.data() + start + done, n, pos, last);
        }
        seq.insert(seq.end(), tokens.begin() + start + done, tokens.begin() + start + done + n);
        done += n;
        prof_report(viaDecode ? "decode (prompt tail)" : "prefill batch", n);
        if (opt.verbose) fprintf(stderr, "engine: %s %d tokens in %.1f ms\n", viaDecode ? "decoded" : "batch of", n, (now_s() - tb) * 1e3);
        tm.prompt_tokens = done;
        tm.prompt_ms = (now_s() - t0) * 1e3;
        if (!last && progress && !progress(done, total)) return false;
    }
    tm.prompt_ms = (now_s() - t0) * 1e3;
    return true;
    }
}

void EngineImpl::append(int32_t token) {
    if ((int) seq.size() >= opt.max_ctx) throw std::runtime_error("engine: context is full");
    if (token < 0 || token >= hp.vocab) throw std::runtime_error("engine: append() takes vocabulary tokens only");
    touch_use();
    const int pos = (int) seq.size();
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
    if (passN > 0 && pos == passPos + passDep[curRow] + 1) {
        int hit = -1;
        for (int j = curRow + 1; j < passN; ++j) if (passPar[j] == curRow && passTok[j] == token) { hit = j; break; }
        if (hit >= 0) {
            curRow = hit;
            pathRows.push_back(hit);
            ++statAccepted;
            ++statAc[passDep[hit]];
            if (statOn) fprintf(stderr, "[draft] row %d depth %d p=%.3f accepted\n", hit, passDep[hit], passProb[hit]);
            seq.push_back(token);
            return;
        }
        if (statOn) fprintf(stderr, "[draft] no node for the token after row %d (depth %d)\n", curRow, passDep[curRow]);
    }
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
            // The candidates to verify: the most probable nodes of the tree the selector's scores define over the
            // drafter's candidates, or (MG_TREE=0) its best chain.  A node is consumed only if the tokens on its
            // whole path are right; verify the number of nodes that maximizes expected tokens per second, every
            // size of pass having its measured cost.
            std::vector<TNode> nodes;
            const int budget = std::min(std::min(opt.draft + 1, room), BMAX);
            auto choose = [&](float cost0, float * rateOut) {
                float expect = 1.0f, bestRate = 1.0f / (cost0 + passCost[1]);
                int take = 0;
                for (int i = 1; i < (int) nodes.size(); ++i) {
                    expect += std::min(1.0f, nodes[i].prob * draftBias);
                    const float rate = expect / (cost0 + passCost[i + 1]);
                    if (rate > bestRate) { bestRate = rate; take = i; }
                }
                *rateOut = bestRate;
                return take;
            };
            int take = -1;
            float rate = 0;
            if (take < 0) {
                int32_t d[16];
                float p[16];
                const int nd = draft_block(token, pos, nb, d, p);
                if (dryOn) { dry.emplace_back(); build_tree(token, 64, dry.back().nodes); dry.back().cur = 0; }
                if (treeOn) build_tree(token, budget, nodes);
                else {
                    nodes.clear();
                    nodes.push_back({token, -1, 0, 0, 1.0f});
                    float joint = 1.0f;
                    for (int i = 0; i < nd && (int) nodes.size() < budget; ++i) { joint *= p[i]; nodes.push_back({d[i], i, i + 1, 0, joint}); }
                }
                take = choose(draftCost, &rate);
            }
            for (int i = 1; i <= take; ++i) {
                passProb[n] = nodes[i].prob;
                ++statDr[nodes[i].depth];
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
    seq.push_back(token);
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
    load_weights(gguf);
    alloc_state();
    // warm up: build every pipeline and fault in the scratch buffers so the first request is not slow
    {
        const double t0 = now_s();
        std::vector<int32_t> warm(96);
        for (size_t i = 0; i < warm.size(); ++i) warm[i] = (int32_t) (1000 + 37 * i);
        const bool p = profOn;
        profOn = false;
        set_prompt(warm, nullptr);
        for (int i = 0; i < 4; ++i) append(warm[i]);
        // every size of pass and of draft block: builds the pipelines, then measures what each costs
        const int userDraft = opt.draft;
        const bool anyQ8 = fmtBytes[F_Q8T] + fmtBytes[F_N4L] > 0;
        auto time_pass = [&](int n, bool mm) {
            passMm8[n] = mm;
            double best = 1e9;
            for (int r = 0; r < 2; ++r) {
                const double t1 = now_s();
                run_pass(warm.data() + 40, n, 40);
                best = std::min(best, now_s() - t1);
            }
            return (float) (best * 1e3);
        };
        reset();
        set_prompt(std::vector<int32_t>(warm.begin(), warm.begin() + 40), nullptr);
        const bool tryMm8 = anyQ8 && mm8Force != 0;
        for (int n = 1; n <= BMAX; ++n) {                // (the first run of a size builds its pipelines)
            passMm8[n] = false;
            run_pass(warm.data() + 40, n, 40);
            if (tryMm8) { passMm8[n] = true; run_pass(warm.data() + 40, n, 40); }
        }
        // measured at a few sizes, interpolated between them
        const int at[] = {1, 2, 4, 6, 8, BMAX};
        float cMv[BMAX + 1] = {}, cMm[BMAX + 1] = {};
        for (size_t k = 0; k < sizeof at / sizeof *at; ++k) {
            const int n = at[k];
            cMv[n] = time_pass(n, false);
            cMm[n] = tryMm8 ? time_pass(n, true) : cMv[n];
            if (k == 0) continue;
            for (int m = at[k - 1] + 1; m < n; ++m) {
                const float f = (float) (m - at[k - 1]) / (float) (n - at[k - 1]);
                cMv[m] = cMv[at[k - 1]] + f * (cMv[n] - cMv[at[k - 1]]);
                cMm[m] = cMm[at[k - 1]] + f * (cMm[n] - cMm[at[k - 1]]);
            }
        }
        for (int n = 1; n <= BMAX; ++n) {
            passMm8[n] = tryMm8 && (cMm[n] < cMv[n] || mm8Force > 0);
            passCost[n] = passMm8[n] ? cMm[n] : cMv[n];
            if (n > 1) passCost[n] = std::max(passCost[n], passCost[n - 1]);
        }
        if (hasDraft) {
            int32_t d[BMAX]; float pr[BMAX];
            for (int nb = 2; nb <= dp.block; ++nb) draft_block(warm[40], 40, nb, d, pr);
            double best = 1e9;
            for (int r = 0; r < 3; ++r) {
                const double t1 = now_s();
                draft_block(warm[40], 40, dp.block, d, pr);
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
