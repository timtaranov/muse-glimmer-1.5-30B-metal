// Metal kernels for the Muse-Glimmer-1.5-30B engine.
// Model dimensions are injected as preprocessor macros by the host (see engine.mm):
//   D (6656)  FF (19968)  NH (32)  DH (128)
// The number of KV heads is a run-time argument: the model has 2, its DFlash drafter 8.
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_packed_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define SW 32                      // threads per SIMD group
#define DQ (NH * DH)               // attention output width (4096)
#ifndef BMAX
#define BMAX 32                    // max tokens per generation pass (set by the host)
#endif

// all float4 accesses are 16-byte aligned by construction (row lengths and offsets are multiples of 4 floats)
static inline float4 ld4(device const float * p) { return *(device const float4 *) p; }
static inline void st4(device float * p, float4 v) { *(device float4 *) p = v; }
static inline float4 silu4(float4 x) { return x / (1.0f + exp(-x)); }
static inline float silu1(float x) { return x / (1.0f + exp(-x)); }
static inline half4 toh4(float4 v) { return half4(clamp(v, -65000.0f, 65000.0f)); }

// ------------------------------------------------------------------------------------------------
// weight formats
// ------------------------------------------------------------------------------------------------

// Function constants (generation kernels and the format readers): loop counts and formats are compiled in.
constant uint FC_B [[function_constant(0)]];      // tokens in the pass
constant uint FC_MODE [[function_constant(1)]];   // mat-vec epilogue: 0 store, 1 add
constant uint FC_FMT [[function_constant(2)]];    // weight row format (weights.h)

// Row formats: a row of K weights is [per-unit headers][codes], a unit being 32 weights (see weights.h).
#define F_H 0      // K halves
#define F_Q8 1     // K/32 half scales, K int8
#define F_N4 2     // K/32 x (half a, half b), K nibbles: w = a * n + b
#define F_N4T 3    // same layout: w = a * kIQ4NL[n]
#define F_N5 4     // K/32 x (a, b), K/32 uints of high bits, K nibbles: w = a * n + b
#define F_T2 5     // K/64 half scales, K 2-bit codes: w = s * (c - 1)
#define F_Q8S 6    // K/16 half scales, K int8
#define F_N4X 7    // layout of F_N4, (a, b) = scales of the unit's two halves: w = s * (+-(4, 12, .. 52, 62))[n]
#define F_N4D 8    // the same with magnitudes +-(8, 25, 43)
#define F_Q8T 9    // F_Q8 rows interleaved in tiles of 64 rows: per unit {64 half scales, 64 x 32 int8}
#ifndef M8T
#define M8T 64                     // rows per tile of the tiled formats
#endif
#define Q8T_UNIT (M8T * 34)
#define F_N4L 10   // F_N4 rows tiled the same way: per unit {64 x (half a, half b), 64 x 16 bytes of nibbles in element order}
#define N4L_UNIT (M8T * 20)
#define F_Q4KT 11  // Q4_K rows tiled by 256-weight super-block: {64 x half2(d, -dmin), 8 x {64 x uchar2(s6, m6), 64 x 16B nibbles}}
#define Q4KT_UNIT (M8T * 18)
#define Q4KT_SB (M8T * 4 + 8 * Q4KT_UNIT)

constant float kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline uint fmt_row_bytes(const uint K) {
    if (FC_FMT == F_H) return K * 2;
    if (FC_FMT == F_Q8 || FC_FMT == F_Q8T) return K + K / 16;
    if (FC_FMT == F_N5) return K / 2 + K / 4;
    if (FC_FMT == F_T2) return K / 4 + K / 32;
    if (FC_FMT == F_Q8S) return K + K / 8;
    if (FC_FMT == F_Q4KT) return (K / 256) * 148;
    return K / 2 + K / 8;
}

// the 32 weights of unit u of a row (nb = K / 32 units) as 8 float4
static inline void unit_w(device const uchar * row, const uint nb, const uint u, thread float4 * w) {
    if (FC_FMT == F_H) {
        device const half4 * q = (device const half4 *) row + u * 8;
        for (uint i = 0; i < 8; ++i) w[i] = float4(q[i]);
    } else if (FC_FMT == F_Q8) {
        const float s = float(((device const half *) row)[u]);
        device const packed_char4 * q = (device const packed_char4 *) (row + nb * 2) + u * 8;
        for (uint i = 0; i < 8; ++i) w[i] = float4(char4(q[i])) * s;
    } else if (FC_FMT == F_Q8S) {
        const float2 s = float2(((device const half2 *) row)[u]);
        device const packed_char4 * q = (device const packed_char4 *) (row + nb * 4) + u * 8;
        for (uint i = 0; i < 4; ++i) w[i] = float4(char4(q[i])) * s.x;
        for (uint i = 4; i < 8; ++i) w[i] = float4(char4(q[i])) * s.y;
    } else if (FC_FMT == F_T2) {
        const float s = float(((device const half *) row)[u >> 1]);
        device const packed_uchar4 * q = (device const packed_uchar4 *) (row + nb) + u * 2;
        for (uint c = 0; c < 2; ++c) {
            const uint4 by = uint4(uchar4(q[c]));
            w[c * 4 + 0] = (float4((uint4(by.x) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
            w[c * 4 + 1] = (float4((uint4(by.y) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
            w[c * 4 + 2] = (float4((uint4(by.z) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
            w[c * 4 + 3] = (float4((uint4(by.w) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
        }
    } else {
        const float2 ab = float2(((device const half2 *) row)[u]);
        device const uchar * codes = row + nb * 4 + (FC_FMT == F_N5 ? nb * 4 : 0);
        device const packed_uchar4 * q = (device const packed_uchar4 *) codes + u * 4;
        uint hb = 0;
        if (FC_FMT == F_N5) hb = ((device const uint *) (row + nb * 4))[u];
        for (uint c = 0; c < 4; ++c) {
            const uint4 by = uint4(uchar4(q[c]));
            uint4 lo = by & 15u, hi = by >> 4;
            if (FC_FMT == F_N5) {
                lo |= ((uint4(hb) >> (c * 4 + uint4(0, 1, 2, 3))) & 1u) << 4;
                hi |= ((uint4(hb) >> (16 + c * 4 + uint4(0, 1, 2, 3))) & 1u) << 4;
            }
            if (FC_FMT == F_N4T) {
                w[c] = float4(kIQ4NL[lo.x], kIQ4NL[lo.y], kIQ4NL[lo.z], kIQ4NL[lo.w]) * ab.x;
                w[4 + c] = float4(kIQ4NL[hi.x], kIQ4NL[hi.y], kIQ4NL[hi.z], kIQ4NL[hi.w]) * ab.x;
            } else if (FC_FMT == F_N4X) {       // t = n - 7.5: 8 t, the largest magnitude 62 instead of 60
                const float4 tl = float4(lo) - 7.5f, th = float4(hi) - 7.5f;
                w[c] = (8.0f * tl + select(float4(0), 2.0f * sign(tl), abs(tl) > 7.0f)) * ab.x;
                w[4 + c] = (8.0f * th + select(float4(0), 2.0f * sign(th), abs(th) > 7.0f)) * ab.y;
            } else if (FC_FMT == F_N4D) {       // t = n - 2.5: |t| = 0.5, 1.5, 2.5 -> 8, 25, 43
                const float4 tl = float4(lo) - 2.5f, th = float4(hi) - 2.5f;
                w[c] = (tl * (0.5f * abs(tl) + 16.0f) - 0.125f * sign(tl)) * ab.x;
                w[4 + c] = (th * (0.5f * abs(th) + 16.0f) - 0.125f * sign(th)) * ab.y;
            } else {
                w[c] = float4(lo) * ab.x + ab.y;
                w[4 + c] = float4(hi) * ab.x + ab.y;
            }
        }
    }
}

// the same by row number: W is the first row of a matrix segment
static inline void unit_w_at(device const uchar * W, const uint r, const uint K, const uint u, thread float4 * w) {
    if (FC_FMT == F_Q8T) {
        device const uchar * t = W + (ulong) (r / M8T) * (M8T * (K + K / 16)) + (ulong) u * Q8T_UNIT;
        const float s = float(((device const half *) t)[r % M8T]);
        device const packed_char4 * q = (device const packed_char4 *) (t + 2 * M8T + (r % M8T) * 32);
        for (uint i = 0; i < 8; ++i) w[i] = float4(char4(q[i])) * s;
    } else if (FC_FMT == F_N4L) {
        device const uchar * t = W + (ulong) (r / M8T) * (M8T * (K / 2 + K / 8)) + (ulong) u * N4L_UNIT;
        const float2 ab = float2(((device const half2 *) t)[r % M8T]);
        device const packed_uchar4 * q = (device const packed_uchar4 *) (t + 4 * M8T + (r % M8T) * 16);
        for (uint c = 0; c < 4; ++c) {
            const uint4 by = uint4(uchar4(q[c]));
            w[2 * c] = float4(float(by.x & 15u), float(by.x >> 4), float(by.y & 15u), float(by.y >> 4)) * ab.x + ab.y;
            w[2 * c + 1] = float4(float(by.z & 15u), float(by.z >> 4), float(by.w & 15u), float(by.w >> 4)) * ab.x + ab.y;
        }
    } else if (FC_FMT == F_Q4KT) {
        const uint sb = u >> 3, iu = u & 7u, ri = r % M8T;
        device const uchar * sbBase = W + (ulong) (r / M8T) * ((ulong) (K / 256) * Q4KT_SB) + (ulong) sb * Q4KT_SB;
        const float2 dm = float2(((device const half2 *) sbBase)[ri]);
        device const uchar * t = sbBase + 4 * M8T + (ulong) iu * Q4KT_UNIT;
        const uchar2 sm = ((device const uchar2 *) t)[ri];
        const float a = dm.x * float(sm.x), b = dm.y * float(sm.y);
        device const packed_uchar4 * q = (device const packed_uchar4 *) (t + 2 * M8T + ri * 16);
        for (uint c = 0; c < 4; ++c) {
            const uint4 by = uint4(uchar4(q[c]));
            w[2 * c] = float4(float(by.x & 15u), float(by.x >> 4), float(by.y & 15u), float(by.y >> 4)) * a + b;
            w[2 * c + 1] = float4(float(by.z & 15u), float(by.z >> 4), float(by.w & 15u), float(by.w >> 4)) * a + b;
        }
    } else {
        unit_w(W + (ulong) r * fmt_row_bytes(K), K / 32, u, w);
    }
}

// rows of any format -> FP16 rows (prompt processing weights).  One thread per unit; source row r goes to
// destination row dstRow0 + r * dstStep.
struct XArgs { uint rows; uint K; uint dstRow0; uint dstStep; };

kernel void k_expand(constant XArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    const uint nb = a.K / 32;
    if (gid.x >= nb || gid.y >= a.rows) return;
    float4 w[8];
    unit_w_at(src, gid.y, a.K, gid.x, w);
    device half4 * o = (device half4 *) (dst + (ulong) (a.dstRow0 + gid.y * a.dstStep) * a.K + gid.x * 32);
    for (uint i = 0; i < 8; ++i) o[i] = half4(w[i]);
}

// ------------------------------------------------------------------------------------------------
// GEMM (prompt processing): C[n, m] = sum_k B[n, k] * A[m, k]
// ------------------------------------------------------------------------------------------------

struct GemmArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint pad0; uint pad1; uint pad2; };

#define TILE 64

// grid x (fastest) walks the weight tiles, so neighbouring threadgroups share the activation tile
kernel void k_gemm_hh_f(constant GemmArgs & a, device const half * Bp, device const half * Ap, device float * Cp,
                        uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * TILE, m0 = tg.x * TILE;
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cT);
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cT.store(tD);
}

// K-sliced variant for a long inner dimension: one dispatch per slice [k0, k0 + ks), accumulating into C
// (slices keep the operand tiles small enough to stay cached)
struct GemmSArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint k0; uint ks; uint acc; };

kernel void k_gemm_hh_f_s(constant GemmSArgs & a, device const half * Bp, device const half * Ap, device float * Cp,
                          uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * TILE, m0 = tg.x * TILE;
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb + a.k0, dextents<int32_t, 2>( (int) a.ks, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + (ulong) m0 * a.K + a.k0, dextents<int32_t, 2>((int) a.ks, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    if (a.acc) {
        cT.load(tD);
    } else {
        for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    mm.run(tB, tA, cT);
    cT.store(tD);
}

// ------------------------------------------------------------------------------------------------
// Fast INT8 GEMM (Metal 4 Neural Accelerators, ~120 TOPS on M5 Max) + 2-pass Orthogonal Hadamard
// ------------------------------------------------------------------------------------------------

static inline float4 rad4_sign(uint base_idx, uint salt) {
    uint4 idx = uint4(base_idx) + uint4(0, 1, 2, 3);
    uint4 h = (idx ^ salt) * 2654435761u;
    h ^= h >> 16;
    return select(float4(1.0f), float4(-1.0f), (h & 1u) != 0u);
}

static inline float4 fwht128_sg(float4 v, ushort lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (ushort d = 1; d < 32; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = (lane & d) ? (o - v) : (v + o);
    }
    return v * 0.08838834764831845f; // 1 / sqrt(128)
}

// Orthogonal 2-pass Butterfly-Hadamard + INT8 quantizer over one slice of KS floats (KS = B * 128, KS <= D).
// Executed cooperatively by 256 threads (8 SIMD groups) holding `vals[0..cnt-1]` for blocks b = sg, sg + 8, .. < B.
// Uses half4 threadgroup storage (13.3 KB) so 2 threadgroups run concurrently per GPU core.
static inline void had2_quant_from_regs(thread float4 * vals, uint B, ushort sg, ushort lane,
                                        threadgroup half4 * smem, threadgroup float * smx,
                                        device int8_t * dstQ, device float * dstS) {
    uint cnt = 0;
    for (uint b = sg; b < B; b += 8, ++cnt) {
        float4 v = fwht128_sg(vals[cnt] * rad4_sign(b * 128u + uint(lane) * 4u, 0u), lane);
        uint bp = (b + 17u * uint(lane)) % B;
        smem[bp * 32u + uint(lane)] = toh4(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = 0.0f;
    cnt = 0;
    for (uint b = sg; b < B; b += 8, ++cnt) {
        float4 v = float4(smem[b * 32u + uint(lane)]);
        v = fwht128_sg(v * rad4_sign(b * 128u + uint(lane) * 4u, 0x9E3779B9u), lane);
        vals[cnt] = v;
        float4 av = abs(v);
        mx = max(mx, max(max(av.x, av.y), max(av.z, av.w)));
    }
    mx = simd_max(mx);
    if (lane == 0) smx[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmx = max(max(max(smx[0], smx[1]), max(smx[2], smx[3])),
                    max(max(smx[4], smx[5]), max(smx[6], smx[7])));
    const float sc = gmx * (1.0f / 127.0f);
    const float inv = gmx > 0.0f ? (127.0f / gmx) : 0.0f;
    if (sg == 0 && lane == 0) *dstS = sc;
    cnt = 0;
    for (uint b = sg; b < B; b += 8, ++cnt) {
        int4 qi = int4(rint(clamp(vals[cnt] * inv, -127.0f, 127.0f)));
        *(device char4 *)(dstQ + b * 128u + uint(lane) * 4u) = char4(qi);
    }
}

struct XHadArgs { uint rows; uint K; uint ks; uint row0; };

// On-the-fly tiled F_Q8T -> 2-pass Hadamard INT8 into scratch buffer (for --low-mem prefill).
kernel void k_xhad_q8t(constant XHadArgs & a, device const uchar * W, device int8_t * outQ, device float * outS,
                       uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 smem[D / 4];
    threadgroup float smx[8];
    const uint r = tg.x;
    if (r >= a.rows) return;
    const uint nb = a.K / a.ks, B = a.ks / 128, uPerSlice = a.ks / 32;
    const uint tile = r / M8T, ri = r % M8T, sub = lane & 7u, uOff = lane >> 3;
    device const uchar * tileBase = W + (ulong) tile * (M8T * (a.K + a.K / 16));
    for (uint u = 0; u < nb; ++u) {
        if (u > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 vals[7];
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint unit = u * uPerSlice + b * 4u + uOff;
            device const uchar * t = tileBase + (ulong) unit * Q8T_UNIT;
            const float s = float(((device const half *) t)[ri]);
            const char4 q = char4(((device const packed_char4 *)(t + 2 * M8T + ri * 32))[sub]);
            vals[cnt] = float4(q) * s;
        }
        had2_quant_from_regs(vals, B, sg, lane, smem, smx,
                             outQ + (ulong) (a.row0 + r) * a.K + u * a.ks,
                             outS + (ulong) (a.row0 + r) * nb + u);
    }
}

// On-the-fly tiled F_N4L -> 2-pass Hadamard INT8 into scratch buffer (for --low-mem prefill).
kernel void k_xhad_n4l(constant XHadArgs & a, device const uchar * W, device int8_t * outQ, device float * outS,
                       uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 smem[D / 4];
    threadgroup float smx[8];
    const uint r = tg.x;
    if (r >= a.rows) return;
    const uint nb = a.K / a.ks, B = a.ks / 128, uPerSlice = a.ks / 32;
    const uint tile = r / M8T, ri = r % M8T, sub = lane & 7u, uOff = lane >> 3;
    device const uchar * tileBase = W + (ulong) tile * (M8T * (a.K / 2 + a.K / 8));
    for (uint u = 0; u < nb; ++u) {
        if (u > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 vals[7];
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint unit = u * uPerSlice + b * 4u + uOff;
            device const uchar * t = tileBase + (ulong) unit * N4L_UNIT;
            const float2 ab = float2(((device const half2 *) t)[ri]);
            device const uchar * p = t + 4 * M8T + ri * 16 + sub * 2;
            const uint b0 = p[0], b1 = p[1];
            vals[cnt] = float4(float(b0 & 15u), float(b0 >> 4), float(b1 & 15u), float(b1 >> 4)) * ab.x + ab.y;
        }
        had2_quant_from_regs(vals, B, sg, lane, smem, smx,
                             outQ + (ulong) (a.row0 + r) * a.K + u * a.ks,
                             outS + (ulong) (a.row0 + r) * nb + u);
    }
}

// On-the-fly tiled F_Q4KT -> Hadamard INT8 into scratch buffer (for --low-mem prefill on Q4_K models).
kernel void k_xhad_q4kt(constant XHadArgs & a, device const uchar * W, device int8_t * outQ, device float * outS,
                        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 smem[D / 4];
    threadgroup float smx[8];
    const uint r = tg.x;
    if (r >= a.rows) return;
    const uint nb = a.K / a.ks, B = a.ks / 128, uPerSlice = a.ks / 32;
    const uint tile = r / M8T, ri = r % M8T, sub = lane & 7u, uOff = lane >> 3;
    device const uchar * tileBase = W + (ulong) tile * ((ulong) (a.K / 256) * Q4KT_SB);
    for (uint u = 0; u < nb; ++u) {
        if (u > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 vals[7];
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint unit = u * uPerSlice + b * 4u + uOff;
            const uint sb = unit >> 3, iu = unit & 7u;
            device const uchar * sbBase = tileBase + (ulong) sb * Q4KT_SB;
            const float2 dm = float2(((device const half2 *) sbBase)[ri]);
            device const uchar * t = sbBase + 4 * M8T + (ulong) iu * Q4KT_UNIT;
            const uchar2 sm = ((device const uchar2 *) t)[ri];
            const float aScale = dm.x * float(sm.x), bOff = dm.y * float(sm.y);
            device const uchar * p = t + 2 * M8T + ri * 16 + sub * 2;
            const uint b0 = p[0], b1 = p[1];
            vals[cnt] = float4(float(b0 & 15u), float(b0 >> 4), float(b1 & 15u), float(b1 >> 4)) * aScale + bOff;
        }
        had2_quant_from_regs(vals, B, sg, lane, smem, smx,
                             outQ + (ulong) (a.row0 + r) * a.K + u * a.ks,
                             outS + (ulong) (a.row0 + r) * nb + u);
    }
}

struct GemmI8Args { uint N; uint M; uint K; uint ldc; uint k0; uint ks; uint nb; uint acc; };

// C[n, m] (+)= sum_{k in [k0, k0+ks)} B_q[n, k] * A_q[m, k] * sx[n, u] * sw[m, u]
// Templated by tile height TN (128 interior, 64 or 32 tail) so non-multiple-of-128 prompts pay zero 128-row padding penalty.
template <typename OutT, int TN, int NSG>
static inline void run_gemm_i8(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                               device int8_t * Ap, device const float * sw, device OutT * Cp,
                               uint3 tg, ushort tid, threadgroup float * tsw, threadgroup float * tsx) {
    const int n0 = tg.y * TN, m0 = tg.x * 128;
    const int K = (int) a.K, ks = (int) a.ks;
    const uint u = a.k0 / a.ks;
    if (tid < 128) tsw[tid] = sw[(ulong)(m0 + tid) * a.nb + u];
    if (tid < TN) tsx[tid] = (n0 + (int) tid < (int) a.N) ? sx[(ulong)(n0 + tid) * a.nb + u] : 0.0f;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TN, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<NSG>> mm;
    auto tB = tensor(Bp + (ulong) n0 * K + a.k0, extents<int32_t, dynamic_extent, TN>(ks), array<int, 2>({1, K}));
    auto tA = tensor(Ap + (ulong) m0 * K + a.k0, extents<int32_t, dynamic_extent, 128>(ks), array<int, 2>({1, K}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();
    mm.run(tB, tA, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto cF = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), OutT>();
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, extents<int32_t, 128, TN>(), array<int, 2>({1, (int) a.ldc}));
    if (a.acc) {
        cF.load(tD);
        #pragma unroll
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            auto idx = cT.get_multidimensional_index(i);
            cF[i] = OutT(float(cF[i]) + float(cT[i]) * (tsw[idx[0]] * tsx[idx[1]]));
        }
    } else {
        #pragma unroll
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            auto idx = cT.get_multidimensional_index(i);
            float v = float(cT[i]) * (tsw[idx[0]] * tsx[idx[1]]);
            cF[i] = OutT(sizeof(OutT) == 2 ? clamp(v, -65000.0f, 65000.0f) : v);
        }
    }
    cF.store(tD);
}

kernel void k_gemm_i8(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                      device int8_t * Ap, device const float * sw, device float * Cp,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[128];
    run_gemm_i8<float, 128, 8>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}
kernel void k_gemm_i8_64(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                         device int8_t * Ap, device const float * sw, device float * Cp,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[64];
    run_gemm_i8<float, 64, 4>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}
kernel void k_gemm_i8_32(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                         device int8_t * Ap, device const float * sw, device float * Cp,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[32];
    run_gemm_i8<float, 32, 4>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}

kernel void k_gemm_i8_h(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                        device int8_t * Ap, device const float * sw, device half * Cp,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[128];
    run_gemm_i8<half, 128, 8>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}
kernel void k_gemm_i8_h64(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                          device int8_t * Ap, device const float * sw, device half * Cp,
                          uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[64];
    run_gemm_i8<half, 64, 4>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}
kernel void k_gemm_i8_h32(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                          device int8_t * Ap, device const float * sw, device half * Cp,
                          uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[32];
    run_gemm_i8<half, 32, 4>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}

// ------------------------------------------------------------------------------------------------
// per-token kernels shared by prompt processing (N = batch) and generation (N <= BMAX)
// ------------------------------------------------------------------------------------------------

// The residual update and the next sub-layer's input norm in one kernel.  One SIMD group per token.
//   addMode 1: cur += rmsnorm(add, eps2) * w2     (the model's post-norm of a sub-layer output)
//   addMode 2: cur += add
//   out = rmsnorm(cur, eps) * w  as half (ldo apart) and, with wantF, as float
//   tapLd > 0: cur is also copied, as half, to tap rows tapLd apart (hidden states for the drafter)
struct NormArgs { uint N; float eps; uint addMode; float eps2; uint wantF; uint ldo; uint tapLd; uint pad; };

kernel void k_resnorm(constant NormArgs & a, device float * cur, device const float * add, device const float * w2,
                      device const float * w, device half * outH, device float * outF, device half * tap,
                      uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const uint n = tg.x;
    device float * c = cur + (ulong) n * D;
    float ss = 0;
    if (a.addMode == 1) {
        device const float * ad = add + (ulong) n * D;
        float s2 = 0;
        for (uint i = ti; i < D; i += SW) s2 += ad[i] * ad[i];
        s2 = simd_sum(s2);
        const float inv2 = 1.0f / sqrt(s2 / D + a.eps2);
        for (uint i = ti; i < D; i += SW) { const float v = c[i] + ad[i] * inv2 * w2[i]; c[i] = v; ss += v * v; }
    } else if (a.addMode == 2) {
        device const float * ad = add + (ulong) n * D;
        for (uint i = ti; i < D; i += SW) { const float v = c[i] + ad[i]; c[i] = v; ss += v * v; }
    } else {
        for (uint i = ti; i < D; i += SW) { const float v = c[i]; ss += v * v; }
    }
    ss = simd_sum(ss);
    const float inv = 1.0f / sqrt(ss / D + a.eps);
    device half * o = outH + (ulong) n * a.ldo;
    for (uint i = ti; i < D; i += SW) {
        const float v = c[i] * inv * w[i];
        o[i] = half(clamp(v, -65000.0f, 65000.0f));
        if (a.wantF) outF[(ulong) n * D + i] = v;
        if (a.tapLd) tap[(ulong) n * a.tapLd + i] = half(clamp(c[i], -65000.0f, 65000.0f));
    }
}

// Fused prefill residual + RMSNorm + optional tap + 2-pass Hadamard INT8 quantization (256 threads = 8 SG per token).
kernel void k_resnorm_q8(constant NormArgs & a, device float * cur, device const float * add, device const float * w2,
                         device const float * w, device int8_t * outQ, device float * outS, device half * tap,
                         uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 smem[D / 4];
    threadgroup float smx[8];
    threadgroup float smx2[8];
    const uint n = tg.x;
    const uint B = D / 128; // 52
    device float * c = cur + (ulong) n * D;
    float4 vals[7];
    if (a.addMode == 1) {
        device const float * ad = add + (ulong) n * D;
        float s2 = 0.0f;
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            float4 av = ld4(ad + b * 128u + uint(lane) * 4u);
            vals[cnt] = av;
            s2 += dot(av, av);
        }
        s2 = simd_sum(s2);
        if (lane == 0) smx2[sg] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot2 = smx2[0] + smx2[1] + smx2[2] + smx2[3] + smx2[4] + smx2[5] + smx2[6] + smx2[7];
        const float inv2 = rsqrt(tot2 * (1.0f / float(D)) + a.eps2);
        float ss = 0.0f;
        cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = b * 128u + uint(lane) * 4u;
            float4 cv = ld4(c + off) + vals[cnt] * inv2 * ld4(w2 + off);
            st4(c + off, cv);
            vals[cnt] = cv;
            ss += dot(cv, cv);
        }
        ss = simd_sum(ss);
        if (lane == 0) smx[sg] = ss;
    } else if (a.addMode == 2) {
        device const float * ad = add + (ulong) n * D;
        float ss = 0.0f;
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = b * 128u + uint(lane) * 4u;
            float4 cv = ld4(c + off) + ld4(ad + off);
            st4(c + off, cv);
            vals[cnt] = cv;
            ss += dot(cv, cv);
        }
        ss = simd_sum(ss);
        if (lane == 0) smx[sg] = ss;
    } else {
        float ss = 0.0f;
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = b * 128u + uint(lane) * 4u;
            float4 cv = ld4(c + off);
            vals[cnt] = cv;
            ss += dot(cv, cv);
        }
        ss = simd_sum(ss);
        if (lane == 0) smx[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = smx[0] + smx[1] + smx[2] + smx[3] + smx[4] + smx[5] + smx[6] + smx[7];
    const float inv = rsqrt(tot * (1.0f / float(D)) + a.eps);
    uint cnt = 0;
    for (uint b = sg; b < B; b += 8, ++cnt) {
        const uint off = b * 128u + uint(lane) * 4u;
        if (a.tapLd) *(device half4 *)(tap + (ulong) n * a.tapLd + off) = toh4(vals[cnt]);
        vals[cnt] = vals[cnt] * inv * ld4(w + off);
    }
    had2_quant_from_regs(vals, B, sg, lane, smem, smx, outQ + (ulong) n * D, outS + n);
}

// Quantize half rows [N, K] into nb = K / KS slices of 2-pass Hadamard INT8 (256 threads = 8 SG per token).
struct QuantHQ8Args { uint N; uint K; uint KS; uint pad; };
kernel void k_quant_h_q8(constant QuantHQ8Args & a, device const half * src, device int8_t * outQ, device float * outS,
                         uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 smem[D / 4];
    threadgroup float smx[8];
    const uint n = tg.x, nb = a.K / a.KS, B = a.KS / 128;
    device const half * row = src + (ulong) n * a.K;
    for (uint u = 0; u < nb; ++u) {
        if (u > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 vals[7];
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            vals[cnt] = float4(*(device const half4 *)(row + u * a.KS + b * 128u + uint(lane) * 4u));
        }
        had2_quant_from_regs(vals, B, sg, lane, smem, smx, outQ + (ulong) n * a.K + u * a.KS, outS + (ulong) n * nb + u);
    }
}

// Vectorized single-read generation resnorm: 256 threads (8 SIMD groups) per token, float4 register-cached,
// with optional fused 32-element unit sums `xs` (eliminating d_xsum launches for 4-bit matrices!).
#define DRNT 256
kernel void d_resnorm(constant NormArgs & a, device float * cur, device const float * add, device const float * w2,
                      device const float * w, device half * outH, device float * outF, device half * tap,
                      device float * xs,
                      uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[DRNT / SW];
    threadgroup float part2[DRNT / SW];
    const uint n = tg.x;
    const uint B = D / 128; // 52 blocks of 128 floats (32 float4s per block)
    device float * c = cur + (ulong) n * D;
    float4 vals[7];
    if (a.addMode == 1) {
        device const float * ad = add + (ulong) n * D;
        float s2 = 0.0f;
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            float4 av = ld4(ad + b * 128u + uint(lane) * 4u);
            vals[cnt] = av;
            s2 += dot(av, av);
        }
        s2 = simd_sum(s2);
        if (lane == 0) part2[sg] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot2 = part2[0] + part2[1] + part2[2] + part2[3] + part2[4] + part2[5] + part2[6] + part2[7];
        const float inv2 = 1.0f / sqrt(tot2 / float(D) + a.eps2);
        float ss = 0.0f;
        cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = b * 128u + uint(lane) * 4u;
            float4 cv = ld4(c + off) + vals[cnt] * inv2 * ld4(w2 + off);
            st4(c + off, cv);
            vals[cnt] = cv;
            ss += dot(cv, cv);
        }
        ss = simd_sum(ss);
        if (lane == 0) part[sg] = ss;
    } else if (a.addMode == 2) {
        device const float * ad = add + (ulong) n * D;
        float ss = 0.0f;
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = b * 128u + uint(lane) * 4u;
            float4 cv = ld4(c + off) + ld4(ad + off);
            st4(c + off, cv);
            vals[cnt] = cv;
            ss += dot(cv, cv);
        }
        ss = simd_sum(ss);
        if (lane == 0) part[sg] = ss;
    } else {
        float ss = 0.0f;
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = b * 128u + uint(lane) * 4u;
            float4 cv = ld4(c + off);
            vals[cnt] = cv;
            ss += dot(cv, cv);
        }
        ss = simd_sum(ss);
        if (lane == 0) part[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
    const float inv = 1.0f / sqrt(tot / float(D) + a.eps);
    device half * o = outH + (ulong) n * a.ldo;
    uint cnt = 0;
    for (uint b = sg; b < B; b += 8, ++cnt) {
        const uint off = b * 128u + uint(lane) * 4u;
        if (a.tapLd) *(device half4 *)(tap + (ulong) n * a.tapLd + off) = toh4(vals[cnt]);
        float4 v = vals[cnt] * inv * ld4(w + off);
        half4 h = toh4(v);
        *(device half4 *)(o + off) = h;
        if (a.wantF) st4(outF + (ulong) n * D + off, v);
        if (a.pad) { // a.pad == 1 -> emit transposed unit sums xs[unit * BMAX + token]
            float us = float(h.x) + float(h.y) + float(h.z) + float(h.w);
            us += simd_shuffle_xor(us, 1);
            us += simd_shuffle_xor(us, 2);
            us += simd_shuffle_xor(us, 4);
            if ((lane & 7) == 0) xs[(b * 4u + (uint(lane) >> 3)) * BMAX + n] = us;
        }
    }
}

// FFN activation: H rows hold contiguous [gate (FF) | up (FF)]; A = silu(gate) * up
struct ActArgs { uint N; uint pad0; uint pad1; uint pad2; };

kernel void k_act(constant ActArgs & a, device const float * H, device half * Ah, uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.N || gid.x >= FF / 4) return;
    device const float * h = H + (ulong) gid.y * 2 * FF;
    const float4 g = ld4(h + gid.x * 4), u = ld4(h + FF + gid.x * 4);
    ((device half4 *) (Ah + (ulong) gid.y * FF))[gid.x] = toh4(silu4(g) * u);
}

// Fused prefill FFN SwiGLU + 3-slice (3 x D = FF) 2-pass Hadamard INT8 quantization (256 threads = 8 SG per token).
kernel void k_act_q8(constant ActArgs & a, device const half * H, device int8_t * outQ, device float * outS,
                     uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 smem[D / 4];
    threadgroup float smx[8];
    const uint n = tg.x, nb = FF / D, B = D / 128; // FF = 3 * D = 19968, B = 52
    device const half * h = H + (ulong) n * 2 * FF;
    for (uint u = 0; u < nb; ++u) {
        if (u > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 vals[7];
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = u * D + b * 128u + uint(lane) * 4u;
            const float4 g = float4(*(device const half4 *)(h + off));
            const float4 up = float4(*(device const half4 *)(h + FF + off));
            vals[cnt] = silu4(g) * up;
        }
        had2_quant_from_regs(vals, B, sg, lane, smem, smx, outQ + (ulong) n * FF + u * D, outS + (ulong) n * nb + u);
    }
}

// logits = cap * tanh(x * scale / cap), in place
struct CapArgs { uint n; float scale; float cap; uint pad; };

kernel void k_softcap(constant CapArgs & a, device float * x, uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    const float v = x[gid] * a.scale;
    x[gid] = a.cap > 0.0f ? a.cap * tanh(clamp(v / a.cap, -15.0f, 15.0f)) : v;
}

// Attention inputs.  A row of P holds the projections of one token: nH query heads at qOff, nKV key heads at kOff,
// nKV value heads at vOff (DH each).  One SIMD group per (unit, token): units are the query heads, then the key
// heads, then the value heads (u0 skips units, e.g. the query heads).
// Q and K: rmsnorm * w and, with `rope`, the rotary embedding over all DH dims: rope 1 pairs dims (i, i + DH/2),
// rope 2 pairs (2 i, 2 i + 1).  rope[n] = DH/2 x (cos, sin).
// Q is stored pre-scaled, grouped by KV head: QG[hk][n][g][DH].  K and V go to the cache rows pos0 + n.
struct APrepArgs { uint N; uint pos0; uint ldp; uint u0; uint qOff; uint kOff; uint vOff; uint nKV; uint rope; float qscale; float eps; uint pad; };

kernel void k_attn_prep(constant APrepArgs & a, device const float * P, device const float * qn, device const float * kn,
                        device const float * rope, device half * QG, device half * Kc, device half * Vc,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint u = tg.x + a.u0, n = tg.y;
    const ulong pos = a.pos0 + n;
    const uint gqa = NH / a.nKV, dkv = a.nKV * DH;
    device const float * row = P + (ulong) n * a.ldp;
    if (u < NH + a.nKV) {
        const bool isq = u < NH;
        const uint h = isq ? u : u - NH;
        device const float * src = row + (isq ? a.qOff : a.kOff) + h * DH;
        device const float * w = isq ? qn : kn;
        // dims held by this thread: {tis + 32 m} (rope 0, 1) or {4 tis + m} (rope 2), so that a rotary pair is local
        const uint d0 = a.rope == 2 ? 4 * tis : tis, ds = a.rope == 2 ? 1 : SW;
        float x[DH / SW];
        float ss = 0;
        for (uint m = 0; m < DH / SW; ++m) { x[m] = src[d0 + ds * m]; ss += x[m] * x[m]; }
        ss = simd_sum(ss);
        const float inv = 1.0f / sqrt(ss / DH + a.eps) * (isq ? a.qscale : 1.0f);
        for (uint m = 0; m < DH / SW; ++m) x[m] *= inv * w[d0 + ds * m];
        if (a.rope) {
            device const float * r = rope + (ulong) n * DH;
            for (uint m = 0; m < DH / SW / 2; ++m) {
                // rope 1: pairs (i, i + DH / 2); rope 2: pairs (2 i, 2 i + 1); pair i turns by pos * base^(-2 i / DH)
                const uint f = a.rope == 2 ? 2 * tis + m : tis + SW * m;
                const uint ia = a.rope == 2 ? 2 * m : m, ib = a.rope == 2 ? 2 * m + 1 : m + DH / SW / 2;
                const float c = r[2 * f], s = r[2 * f + 1];
                const float x0 = x[ia], x1 = x[ib];
                x[ia] = x0 * c - x1 * s;
                x[ib] = x0 * s + x1 * c;
            }
        }
        device half * o = isq ? QG + (((ulong) (h / gqa) * a.N + n) * gqa + (h % gqa)) * DH
                              : Kc + pos * dkv + h * DH;
        for (uint m = 0; m < DH / SW; ++m) o[d0 + ds * m] = half(x[m]);
    } else {
        const uint h = u - NH - a.nKV;
        device const float * src = row + a.vOff + h * DH;
        device half * o = Vc + pos * dkv + h * DH;
        for (uint m = 0; m < DH / SW; ++m) o[tis + SW * m] = half(clamp(src[tis + SW * m], -65000.0f, 65000.0f));
    }
}

// INT8 KV cache variant of k_attn_prep: writes signed char K/V with per-(pos, head) half scales.
// When a.pad == 1 (prefill), also quantizes Q to signed char in QG (with per-(hk, n, g) half scales in Qs)
// so k_attn_mpp8 can run Q*K^T on Metal 4.1 INT8 NAX (int8 x int8 -> int32) with full AC = 128 key tiles.
kernel void k_attn_prep8(constant APrepArgs & a, device const float * P, device const float * qn, device const float * kn,
                         device const float * rope, device half * QG, device signed char * Kc, device signed char * Vc,
                         device half * Ks, device half * Vs, device half * Qs,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint u = tg.x + a.u0, n = tg.y;
    const ulong pos = a.pos0 + n;
    const uint gqa = NH / a.nKV, dkv = a.nKV * DH;
    device const float * row = P + (ulong) n * a.ldp;
    if (u < NH + a.nKV) {
        const bool isq = u < NH;
        const uint h = isq ? u : u - NH;
        device const float * src = row + (isq ? a.qOff : a.kOff) + h * DH;
        device const float * w = isq ? qn : kn;
        const uint d0 = a.rope == 2 ? 4 * tis : tis, ds = a.rope == 2 ? 1 : SW;
        float x[DH / SW];
        float ss = 0;
        for (uint m = 0; m < DH / SW; ++m) { x[m] = src[d0 + ds * m]; ss += x[m] * x[m]; }
        ss = simd_sum(ss);
        const float inv = 1.0f / sqrt(ss / DH + a.eps) * (isq ? a.qscale : 1.0f);
        for (uint m = 0; m < DH / SW; ++m) x[m] *= inv * w[d0 + ds * m];
        if (a.rope) {
            device const float * r = rope + (ulong) n * DH;
            for (uint m = 0; m < DH / SW / 2; ++m) {
                const uint f = a.rope == 2 ? 2 * tis + m : tis + SW * m;
                const uint ia = a.rope == 2 ? 2 * m : m, ib = a.rope == 2 ? 2 * m + 1 : m + DH / SW / 2;
                const float c = r[2 * f], s = r[2 * f + 1];
                const float x0 = x[ia], x1 = x[ib];
                x[ia] = x0 * c - x1 * s;
                x[ib] = x0 * s + x1 * c;
            }
        }
        if (isq) {
            const ulong qrow = ((ulong) (h / gqa) * a.N + n) * gqa + (h % gqa);
            if (a.pad == 1) {
                float mx = 0.0f;
                for (uint m = 0; m < DH / SW; ++m) mx = max(mx, abs(x[m]));
                mx = simd_max(mx);
                const float sc = mx * (1.0f / 127.0f);
                const float qi = mx > 0.0f ? (127.0f / mx) : 0.0f;
                if (tis == 0) Qs[qrow] = half(sc);
                device signed char * o = ((device signed char *) QG) + qrow * DH;
                for (uint m = 0; m < DH / SW; ++m) o[d0 + ds * m] = (signed char) int(rint(clamp(x[m] * qi, -127.0f, 127.0f)));
            } else {
                device half * o = QG + qrow * DH;
                for (uint m = 0; m < DH / SW; ++m) o[d0 + ds * m] = half(x[m]);
            }
        } else {
            float mx = 0.0f;
            for (uint m = 0; m < DH / SW; ++m) mx = max(mx, abs(x[m]));
            mx = simd_max(mx);
            const float sc = mx * (1.0f / 127.0f);
            const float qi = mx > 0.0f ? (127.0f / mx) : 0.0f;
            if (tis == 0) Ks[pos * a.nKV + h] = half(sc);
            device signed char * o = Kc + pos * dkv + h * DH;
            for (uint m = 0; m < DH / SW; ++m) o[d0 + ds * m] = (signed char) int(rint(clamp(x[m] * qi, -127.0f, 127.0f)));
        }
    } else {
        const uint h = u - NH - a.nKV;
        device const float * src = row + a.vOff + h * DH;
        float x[DH / SW];
        float mx = 0.0f;
        for (uint m = 0; m < DH / SW; ++m) { x[m] = src[tis + SW * m]; mx = max(mx, abs(x[m])); }
        mx = simd_max(mx);
        const float sc = mx * (1.0f / 127.0f);
        const float qi = mx > 0.0f ? (127.0f / mx) : 0.0f;
        if (tis == 0) Vs[pos * a.nKV + h] = half(sc);
        device signed char * o = Vc + pos * dkv + h * DH;
        for (uint m = 0; m < DH / SW; ++m) o[tis + SW * m] = (signed char) int(rint(clamp(x[m] * qi, -127.0f, 127.0f)));
    }
}

// ------------------------------------------------------------------------------------------------
// attention (prompt processing): GQA-packed flash attention on Metal Performance Primitives matmul.
// Packs (PAQ / gqa) consecutive tokens x gqa query heads = PAQ (64) contiguous rows from QG[hk][n][g][DH]
// into one threadgroup (8 SIMD groups = 256 threads), sharing K/V loads across all 16 GQA heads x 4 tokens
// (2x fewer K/V reads, L2-friendly grid (nQTile, nKV), in-place 16 KB half sp, branch-free interior loop,
// and fast::exp2).
// ------------------------------------------------------------------------------------------------

struct AttnArgs { uint N; uint pos0; uint ldp; uint gateOff; uint nKV; uint win; uint pad0; uint pad1; };

#ifndef AQ
#define AQ 32
#endif
#ifndef AC
#define AC 128
#endif
#ifndef ANSG
#define ANSG 4
#endif
#define ANQ (AQ / ANSG)
#define PAQ 64
#define PANSG 8
#define PANQ (PAQ / PANSG)

kernel void k_attn_mpp(constant AttnArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                       device const float * P, device half * Out,
                       uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                       ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sp[PAQ * AC];
    threadgroup float sr[PAQ];
    threadgroup int sf[1];

    const uint gqa = NH / a.nKV, dkv = a.nKV * DH;
    const uint qt = PAQ / gqa;                       // 4 tokens per TG for 16:1 GQA
    const uint q0 = tg.x * qt, hk = tg.y;
    const ushort tiitg = sgitg * SW + tiisg;
    const uint nqTok = min(qt, a.N - q0);
    const uint nq = nqTok * gqa;
    const uint pFirst = a.pos0 + q0, pLast = pFirst + nqTok - 1;

    float M[PANQ], S[PANQ];
    for (uint jj = 0; jj < PANQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0; }

    auto tq = tensor((device half *) QG + ((ulong) hk * a.N + q0) * (gqa * DH),
                     extents<int32_t, DH, PAQ>(), array<int, 2>({1, DH}));
    auto tp = tensor(sp, extents<int32_t, AC, PAQ>(), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(PAQ, AC, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<PANSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(PAQ, DH, AC, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<PANSG>> mm_pv;

    auto tv0 = tensor((device half *) Vc, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }
    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kLo = a.win && pFirst + 1 > a.win ? ((pFirst + 1 - a.win) / AC) * AC : 0;
    int it = 0;
    for (uint kb = kLo; kb <= pLast; kb += AC) {
        ++it;
        {
            auto tk = tensor((device half *) Kc + (ulong) kb * dkv + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
            mm_qk.run(tq, tk, tp);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool interior = (nq == PAQ) && (kb + AC <= pFirst) && (a.win == 0 || kb + a.win > pLast);
        if (interior) {
            for (uint jj = 0; jj < PANQ; ++jj) {
                const uint j = jj * PANSG + sgitg;
                float s[AC / SW];
                float m = M[jj];
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    s[ii] = float(sp[j * AC + c]) * M_LOG2E_F;
                    m = max(m, s[ii]);
                }
                m = simd_max(m);
                float ms = 1.0f;
                if (m > M[jj] + 11.5f) {
                    ms = fast::exp2(M[jj] - m);
                    M[jj] = m;
                    if (tiisg == 0) sf[0] = it;
                }
                float sum = 0;
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const half pr = half(fast::exp2(s[ii] - M[jj]));
                    sp[j * AC + ii * SW + tiisg] = pr;
                    sum += float(pr);
                }
                S[jj] = S[jj] * ms + simd_sum(sum);
                if (tiisg == 0) sr[j] = ms;
            }
        } else {
            for (uint jj = 0; jj < PANQ; ++jj) {
                const uint j = jj * PANSG + sgitg;
                const uint p = pFirst + (j / gqa);
                float s[AC / SW];
                bool ok[AC / SW];
                float m = M[jj];
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    const uint kp = kb + c;
                    ok[ii] = j < nq && kp <= p && (a.win == 0 || kp + a.win > p);
                    s[ii] = -FLT_MAX / 2;
                    if (ok[ii]) {
                        s[ii] = float(sp[j * AC + c]) * M_LOG2E_F;
                        m = max(m, s[ii]);
                    }
                }
                m = simd_max(m);
                float ms = 1.0f;
                if (m > M[jj] + 11.5f) {
                    ms = fast::exp2(M[jj] - m);
                    M[jj] = m;
                    if (tiisg == 0) sf[0] = it;
                }
                float sum = 0;
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const half pr = ok[ii] ? half(fast::exp2(s[ii] - M[jj])) : half(0);
                    sp[j * AC + ii * SW + tiisg] = pr;
                    sum += float(pr);
                }
                S[jj] = S[jj] * ms + simd_sum(sum);
                if (tiisg == 0) sr[j] = ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            for (ushort i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
            }
        }
        {
            auto tv = tensor((device half *) Vc + (ulong) kb * dkv + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint jj = 0; jj < PANQ; ++jj) {
        const uint j = jj * PANSG + sgitg;
        if (tiisg == 0) sr[j] = j < nq ? 1.0f / S[jj] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint j = idx[1];
            if (j < nq) {
                const uint tok = q0 + (j / gqa);
                const uint h = hk * gqa + (j % gqa);
                const float g = P[(ulong) tok * a.ldp + a.gateOff + h * DH + idx[0]];
                Out[(ulong) tok * DQ + h * DH + idx[0]] = half(clamp(co[i] * sr[j] / (1.0f + exp(-g)), -65000.0f, 65000.0f));
            }
        }
    }
}

// Hybrid INT8 prefill flash attention (--kv8): Q*K^T runs on Metal 4.1 INT8 NAX (signed char x signed char -> int32)
// with full AC = 128 key tiles (PAQ8 = 32 = 16 GQA heads x 2 tokens, 4 SG, 16 KB si + 8 KB sp = 24 KB smem),
// and P*V accumulates directly via multiply_accumulate (half x signed char -> float, zero coI register spill).
#define PAQ8 32
#define PANSG8 4
#define PANQ8 (PAQ8 / PANSG8)
kernel void k_attn_mpp8(constant AttnArgs & a, device const signed char * QG, device const half * Qs,
                        device const signed char * Kc, device const signed char * Vc,
                        device const half * Ks, device const half * Vs, device const float * P, device half * Out,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int32_t si[PAQ8 * AC];
    threadgroup half sp[PAQ8 * AC];
    threadgroup float sqs[PAQ8];
    threadgroup float sks[AC];
    threadgroup float svs[AC];
    threadgroup float sr[PAQ8];
    threadgroup int sf[1];

    const uint gqa = NH / a.nKV, dkv = a.nKV * DH;
    const uint qt = PAQ8 / gqa;                      // 2 tokens x 16 GQA heads = 32 rows
    const uint q0 = tg.x * qt, hk = tg.y;
    const ushort tiitg = sgitg * SW + tiisg;
    const uint nqTok = min(qt, a.N - q0);
    const uint nq = nqTok * gqa;
    const uint pFirst = a.pos0 + q0, pLast = pFirst + nqTok - 1;

    if (tiitg < PAQ8) {
        sqs[tiitg] = tiitg < nq ? float(Qs[((ulong) hk * a.N + q0) * gqa + tiitg]) * M_LOG2E_F : 0.0f;
    }

    float M[PANQ8], S[PANQ8];
    for (uint jj = 0; jj < PANQ8; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0; }

    auto tq = tensor((device signed char *) QG + ((ulong) hk * a.N + q0) * (gqa * DH),
                     extents<int32_t, DH, PAQ8>(), array<int, 2>({1, DH}));
    auto ti = tensor(si, extents<int32_t, AC, PAQ8>(), array<int, 2>({1, AC}));
    auto tp = tensor(sp, extents<int32_t, AC, PAQ8>(), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(PAQ8, AC, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<PANSG8>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(PAQ8, DH, AC, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<PANSG8>> mm_pv;

    auto tv0 = tensor((device signed char *) Vc, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }
    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qsc[PANQ8];
    for (uint jj = 0; jj < PANQ8; ++jj) qsc[jj] = sqs[jj * PANSG8 + sgitg];

    const uint kLo = a.win && pFirst + 1 > a.win ? ((pFirst + 1 - a.win) / AC) * AC : 0;
    int it = 0;
    for (uint kb = kLo; kb <= pLast; kb += AC) {
        ++it;
        if (tiitg < AC) {
            sks[tiitg] = float(Ks[(ulong) (kb + tiitg) * a.nKV + hk]);
            svs[tiitg] = float(Vs[(ulong) (kb + tiitg) * a.nKV + hk]);
        }
        {
            auto tk = tensor((device signed char *) Kc + (ulong) kb * dkv + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
            mm_qk.run(tq, tk, ti);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool interior = (nq == PAQ8) && (kb + AC <= pFirst) && (a.win == 0 || kb + a.win > pLast);
        if (interior) {
            for (uint jj = 0; jj < PANQ8; ++jj) {
                const uint j = jj * PANSG8 + sgitg;
                const float qs = qsc[jj];
                float s[AC / SW];
                float m = M[jj];
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    s[ii] = float(si[j * AC + c]) * (qs * sks[c]);
                    m = max(m, s[ii]);
                }
                m = simd_max(m);
                float ms = 1.0f;
                if (m > M[jj] + 8.0f) {
                    ms = fast::exp2(M[jj] - m);
                    M[jj] = m;
                    if (tiisg == 0) sf[0] = it;
                }
                float sum = 0;
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    const float pr = fast::exp2(s[ii] - M[jj]);
                    sp[j * AC + c] = half(clamp(pr * svs[c], 0.0f, 65000.0f));
                    sum += pr;
                }
                S[jj] = S[jj] * ms + simd_sum(sum);
                if (tiisg == 0) sr[j] = ms;
            }
        } else {
            for (uint jj = 0; jj < PANQ8; ++jj) {
                const uint j = jj * PANSG8 + sgitg;
                const uint p = pFirst + (j / gqa);
                const float qs = qsc[jj];
                float s[AC / SW];
                bool ok[AC / SW];
                float m = M[jj];
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    const uint kp = kb + c;
                    ok[ii] = j < nq && kp <= p && (a.win == 0 || kp + a.win > p);
                    s[ii] = -FLT_MAX / 2;
                    if (ok[ii]) {
                        s[ii] = float(si[j * AC + c]) * (qs * sks[c]);
                        m = max(m, s[ii]);
                    }
                }
                m = simd_max(m);
                float ms = 1.0f;
                if (m > M[jj] + 8.0f) {
                    ms = fast::exp2(M[jj] - m);
                    M[jj] = m;
                    if (tiisg == 0) sf[0] = it;
                }
                float sum = 0;
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    const float pr = ok[ii] ? fast::exp2(s[ii] - M[jj]) : 0.0f;
                    sp[j * AC + c] = ok[ii] ? half(clamp(pr * svs[c], 0.0f, 65000.0f)) : half(0);
                    sum += pr;
                }
                S[jj] = S[jj] * ms + simd_sum(sum);
                if (tiisg == 0) sr[j] = ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            for (ushort i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
            }
        }
        {
            auto tv = tensor((device signed char *) Vc + (ulong) kb * dkv + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint jj = 0; jj < PANQ8; ++jj) {
        const uint j = jj * PANSG8 + sgitg;
        if (tiisg == 0) sr[j] = j < nq ? 1.0f / S[jj] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint j = idx[1];
            if (j < nq) {
                const uint tok = q0 + (j / gqa);
                const uint h = hk * gqa + (j % gqa);
                const float g = P[(ulong) tok * a.ldp + a.gateOff + h * DH + idx[0]];
                Out[(ulong) tok * DQ + h * DH + idx[0]] = half(clamp(co[i] * sr[j] / (1.0f + exp(-g)), -65000.0f, 65000.0f));
            }
        }
    }
}

// ================================================================================================
// generation path (1..BMAX tokens per pass).  Loop counts are function constants so that everything
// unrolls into registers.
// ================================================================================================

// ---- attention over the cache, split over key chunks.  The FC_B * gqa query rows that share a KV head are
// handled AQ at a time: one threadgroup per (chunk, KV head x query tile).  Row r belongs to token r / gqa.
// Token b sees keys kp <= pos0 + b (causal) or kp < pos0 + FC_B (the drafter's block), and with a window only
// kp > pos0 + b - win.  Chunk c covers keys [kBase + c * chunkKeys, ..).
// With `tree` the tokens of the pass form a tree stored in cache rows pos0 + b: tree[2 b] is the depth of token b
// (its position is pos0 + depth) and tree[2 b + 1] the set of pass rows it sees (its ancestors and itself).
// Partial per row: [max, sum, 0, 0, acc (DH)], merged by d_attn_merge.
#define PSZ (DH + 4)
struct DAttnArgs { uint pos0; uint nChunks; uint chunkKeys; uint kBase; uint nKV; uint win; uint causal; uint ldp; uint ldo; uint gateOff; uint hasGate; uint tree; };

kernel void d_attn_chunk(constant DAttnArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                         device float * part, device const uint * tree, device const float * P, device half * Out,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                         ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sp[AQ * AC];
    threadgroup float sr[AQ];
    threadgroup int sf[1];

    const uint gqa = NH / a.nKV, dkv = a.nKV * DH;
    const uint rows = FC_B * gqa, nTiles = (rows + AQ - 1) / AQ;
    const uint chunk = tg.x, hk = tg.y / nTiles, r0 = (tg.y % nTiles) * AQ;
    const ushort tiitg = sgitg * SW + tiisg;
    const uint nq = min((uint) AQ, rows - r0);
    const uint pEnd = a.pos0 + FC_B;                 // one past the last position of the pass

    float M[ANQ], S[ANQ];
    for (uint jj = 0; jj < ANQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0; }

    auto tq = tensor((device half *) QG + ((ulong) hk * rows + r0) * DH, dextents<int32_t, 2>(DH, (int) nq), array<int, 2>({1, DH}));
    auto tp = tensor(sp, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, AC, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<ANSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, DH, AC, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<ANSG>> mm_pv;

    auto tv0 = tensor((device half *) Vc, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }
    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kEnd = min(a.kBase + (chunk + 1) * a.chunkKeys, pEnd);
    const uint pMaxPos = a.pos0 + FC_B - 1;
    int it = 0;
    for (uint kb = a.kBase + chunk * a.chunkKeys; kb < kEnd; kb += AC) {
        ++it;
        {
            auto tk = tensor((device half *) Kc + (ulong) kb * dkv + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
            mm_qk.run(tq, tk, tp);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool interior = (nq == AQ) && (kb + AC <= a.pos0) && (a.win == 0 || kb + a.win > pMaxPos);
        if (interior) {
            for (uint jj = 0; jj < ANQ; ++jj) {
                const uint j = jj * ANSG + sgitg;
                float s[AC / SW];
                float m = M[jj];
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    s[ii] = float(sp[j * AC + c]) * M_LOG2E_F;
                    m = max(m, s[ii]);
                }
                m = simd_max(m);
                float ms = 1.0f;
                if (m > M[jj] + 11.5f) {
                    ms = fast::exp2(M[jj] - m);
                    M[jj] = m;
                    if (tiisg == 0) sf[0] = it;
                }
                float sum = 0;
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const half pr = half(fast::exp2(s[ii] - M[jj]));
                    sp[j * AC + ii * SW + tiisg] = pr;
                    sum += float(pr);
                }
                S[jj] = S[jj] * ms + simd_sum(sum);
                if (tiisg == 0) sr[j] = ms;
            }
        } else {
            for (uint jj = 0; jj < ANQ; ++jj) {
                const uint j = jj * ANSG + sgitg;
                const uint tk = min((r0 + j) / gqa, (uint) FC_B - 1);
                const uint p = a.pos0 + (a.tree ? tree[2 * tk] : tk);
                const uint pmax = a.causal ? p : pEnd - 1;
                const uint seen = a.tree ? tree[2 * tk + 1] : 0;
                float s[AC / SW];
                bool ok[AC / SW];
                float m = M[jj];
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    const uint kp = kb + c;
                    ok[ii] = j < nq && (a.tree && kp >= a.pos0 ? ((seen >> min(kp - a.pos0, 31u)) & 1) != 0 && kp - a.pos0 < 32 : kp <= pmax) && (a.win == 0 || kp + a.win > p || kp >= a.pos0);
                    s[ii] = -FLT_MAX / 2;
                    if (ok[ii]) {
                        s[ii] = float(sp[j * AC + c]) * M_LOG2E_F;
                        m = max(m, s[ii]);
                    }
                }
                m = simd_max(m);
                float ms = 1.0f;
                if (m > M[jj] + 11.5f) {
                    ms = fast::exp2(M[jj] - m);
                    M[jj] = m;
                    if (tiisg == 0) sf[0] = it;
                }
                float sum = 0;
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const half pr = ok[ii] ? half(fast::exp2(s[ii] - M[jj])) : half(0);
                    sp[j * AC + ii * SW + tiisg] = pr;
                    sum += float(pr);
                }
                S[jj] = S[jj] * ms + simd_sum(sum);
                if (tiisg == 0) sr[j] = ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            for (ushort i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
            }
        }
        {
            auto tv = tensor((device half *) Vc + (ulong) kb * dkv + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.nChunks == 1) {
        for (uint jj = 0; jj < ANQ; ++jj) {
            const uint j = jj * ANSG + sgitg;
            if (tiisg == 0) sr[j] = j < nq ? 1.0f / S[jj] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < co.get_capacity(); ++i) {
            if (co.is_valid_element(i)) {
                const auto idx = co.get_multidimensional_index(i);
                const uint j = idx[1];
                if (j < nq) {
                    const uint r = r0 + j;
                    const uint b = r / gqa, h = hk * gqa + (r % gqa);
                    float val = co[i] * sr[j];
                    if (a.hasGate) val /= 1.0f + exp(-P[(ulong) b * a.ldp + a.gateOff + h * DH + idx[0]]);
                    Out[(ulong) b * a.ldo + h * DH + idx[0]] = half(clamp(val, -65000.0f, 65000.0f));
                }
            }
        }
        return;
    }

    device float * base = part + (((ulong) hk * a.nChunks + chunk) * rows + r0) * PSZ;
    for (uint jj = 0; jj < ANQ; ++jj) {
        const uint j = jj * ANSG + sgitg;
        if (tiisg == 0 && j < nq) { base[(ulong) j * PSZ] = M[jj]; base[(ulong) j * PSZ + 1] = S[jj]; }
    }
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint j = idx[1];
            if (j < nq) base[(ulong) j * PSZ + 4 + idx[0]] = co[i];
        }
    }
}

// INT8 KV cache variant of decode attention chunk (half x signed char MPP matmul2d).
kernel void d_attn_chunk8(constant DAttnArgs & a, device const half * QG, device const signed char * Kc, device const signed char * Vc,
                          device const half * Ks, device const half * Vs, device float * part, device const uint * tree,
                          device const float * P, device half * Out,
                          uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                          ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sp[AQ * AC];
    threadgroup float sks[AC];
    threadgroup float svs[AC];
    threadgroup float sr[AQ];
    threadgroup int sf[1];

    const uint gqa = NH / a.nKV, dkv = a.nKV * DH;
    const uint rows = FC_B * gqa, nTiles = (rows + AQ - 1) / AQ;
    const uint chunk = tg.x, hk = tg.y / nTiles, r0 = (tg.y % nTiles) * AQ;
    const ushort tiitg = sgitg * SW + tiisg;
    const uint nq = min((uint) AQ, rows - r0);
    const uint pEnd = a.pos0 + FC_B;

    float M[ANQ], S[ANQ];
    for (uint jj = 0; jj < ANQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0; }

    auto tq = tensor((device half *) QG + ((ulong) hk * rows + r0) * DH, dextents<int32_t, 2>(DH, (int) nq), array<int, 2>({1, DH}));
    auto tp = tensor(sp, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, AC, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<ANSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, DH, AC, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<ANSG>> mm_pv;

    auto tv0 = tensor((device signed char *) Vc, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }
    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kEnd = min(a.kBase + (chunk + 1) * a.chunkKeys, pEnd);
    const uint pMaxPos = a.pos0 + FC_B - 1;
    int it = 0;
    for (uint kb = a.kBase + chunk * a.chunkKeys; kb < kEnd; kb += AC) {
        ++it;
        if (tiitg < AC) {
            sks[tiitg] = float(Ks[(ulong) (kb + tiitg) * a.nKV + hk]) * M_LOG2E_F;
            svs[tiitg] = float(Vs[(ulong) (kb + tiitg) * a.nKV + hk]);
        }
        {
            auto tk = tensor((device signed char *) Kc + (ulong) kb * dkv + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
            mm_qk.run(tq, tk, tp);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool interior = (nq == AQ) && (kb + AC <= a.pos0) && (a.win == 0 || kb + a.win > pMaxPos);
        if (interior) {
            for (uint jj = 0; jj < ANQ; ++jj) {
                const uint j = jj * ANSG + sgitg;
                float s[AC / SW];
                float m = M[jj];
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    s[ii] = float(sp[j * AC + c]) * sks[c];
                    m = max(m, s[ii]);
                }
                m = simd_max(m);
                float ms = 1.0f;
                if (m > M[jj] + 8.0f) {
                    ms = fast::exp2(M[jj] - m);
                    M[jj] = m;
                    if (tiisg == 0) sf[0] = it;
                }
                float sum = 0;
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    const float pr = fast::exp2(s[ii] - M[jj]);
                    sp[j * AC + c] = half(clamp(pr * svs[c], 0.0f, 65000.0f));
                    sum += pr;
                }
                S[jj] = S[jj] * ms + simd_sum(sum);
                if (tiisg == 0) sr[j] = ms;
            }
        } else {
            for (uint jj = 0; jj < ANQ; ++jj) {
                const uint j = jj * ANSG + sgitg;
                const uint tk = min((r0 + j) / gqa, (uint) FC_B - 1);
                const uint p = a.pos0 + (a.tree ? tree[2 * tk] : tk);
                const uint pmax = a.causal ? p : pEnd - 1;
                const uint seen = a.tree ? tree[2 * tk + 1] : 0;
                float s[AC / SW];
                bool ok[AC / SW];
                float m = M[jj];
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    const uint kp = kb + c;
                    ok[ii] = j < nq && (a.tree && kp >= a.pos0 ? ((seen >> min(kp - a.pos0, 31u)) & 1) != 0 && kp - a.pos0 < 32 : kp <= pmax) && (a.win == 0 || kp + a.win > p || kp >= a.pos0);
                    s[ii] = -FLT_MAX / 2;
                    if (ok[ii]) {
                        s[ii] = float(sp[j * AC + c]) * sks[c];
                        m = max(m, s[ii]);
                    }
                }
                m = simd_max(m);
                float ms = 1.0f;
                if (m > M[jj] + 8.0f) {
                    ms = fast::exp2(M[jj] - m);
                    M[jj] = m;
                    if (tiisg == 0) sf[0] = it;
                }
                float sum = 0;
                #pragma unroll
                for (uint ii = 0; ii < AC / SW; ++ii) {
                    const uint c = ii * SW + tiisg;
                    const float pr = ok[ii] ? fast::exp2(s[ii] - M[jj]) : 0.0f;
                    sp[j * AC + c] = ok[ii] ? half(clamp(pr * svs[c], 0.0f, 65000.0f)) : half(0);
                    sum += pr;
                }
                S[jj] = S[jj] * ms + simd_sum(sum);
                if (tiisg == 0) sr[j] = ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            for (ushort i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
            }
        }
        {
            auto tv = tensor((device signed char *) Vc + (ulong) kb * dkv + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, (int) dkv}));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.nChunks == 1) {
        for (uint jj = 0; jj < ANQ; ++jj) {
            const uint j = jj * ANSG + sgitg;
            if (tiisg == 0) sr[j] = j < nq ? 1.0f / S[jj] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < co.get_capacity(); ++i) {
            if (co.is_valid_element(i)) {
                const auto idx = co.get_multidimensional_index(i);
                const uint j = idx[1];
                if (j < nq) {
                    const uint r = r0 + j;
                    const uint b = r / gqa, h = hk * gqa + (r % gqa);
                    float val = co[i] * sr[j];
                    if (a.hasGate) val /= 1.0f + exp(-P[(ulong) b * a.ldp + a.gateOff + h * DH + idx[0]]);
                    Out[(ulong) b * a.ldo + h * DH + idx[0]] = half(clamp(val, -65000.0f, 65000.0f));
                }
            }
        }
        return;
    }

    device float * base = part + (((ulong) hk * a.nChunks + chunk) * rows + r0) * PSZ;
    for (uint jj = 0; jj < ANQ; ++jj) {
        const uint j = jj * ANSG + sgitg;
        if (tiisg == 0 && j < nq) { base[(ulong) j * PSZ] = M[jj]; base[(ulong) j * PSZ + 1] = S[jj]; }
    }
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint j = idx[1];
            if (j < nq) base[(ulong) j * PSZ + 4 + idx[0]] = co[i];
        }
    }
}

// merge the chunk partials of one (head, token) row, normalize, apply the output gate, and emit transposed xs.
kernel void d_attn_merge(constant DAttnArgs & a, device const float * part, device const float * P, device half * O,
                         device float * xs,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint gqa = NH / a.nKV;
    const uint rows = FC_B * gqa;
    const uint h = tg.x, b = tg.y;
    const uint hk = h / gqa, r = b * gqa + (h % gqa);
    device const float * base = part + ((ulong) hk * a.nChunks * rows + r) * PSZ;
    const ulong cs = (ulong) rows * PSZ;
    float M = -FLT_MAX / 2;
    for (uint c = 0; c < a.nChunks; ++c) M = max(M, base[c * cs]);
    float S = 0;
    float4 acc = 0;
    const uint d = tis * 4;
    for (uint c = 0; c < a.nChunks; ++c) {
        device const float * p = base + c * cs;
        const float f = fast::exp2(max(p[0] - M, -115.0f));
        S += f * p[1];
        acc += f * ld4(p + 4 + d);
    }
    float4 r4 = acc / S;
    if (a.hasGate) r4 /= 1.0f + exp(-ld4(P + (ulong) b * a.ldp + a.gateOff + h * DH + d));
    const half4 h4 = toh4(r4);
    *(device half4 *) (O + (ulong) b * a.ldo + h * DH + d) = h4;
    float us = float(h4.x) + float(h4.y) + float(h4.z) + float(h4.w);
    us += simd_shuffle_xor(us, 1);
    us += simd_shuffle_xor(us, 2);
    us += simd_shuffle_xor(us, 4);
    if ((tis & 7) == 0) xs[(h * 4u + (uint(tis) >> 3)) * BMAX + b] = us;
}

// ---- mat-vec with FC_B right-hand sides; weight rows in format FC_FMT, x rows are halves, ldx apart.
// One SIMD group per MVR weight rows.
//   FC_MODE 0: y[b * ldy + r]  = <w_r, x_b>
//   FC_MODE 1: y[b * ldy + r] += <w_r, x_b>
struct MvArgs { uint K; uint ldx; uint ldy; uint Bn; };

#ifndef MVR
#define MVR 2                      // weight rows per SIMD group
#endif

// (The right-hand sides are read from memory inside the row loop on purpose: holding FC_B x 32 of them in
// registers next to the decoded weights spills, which is an order of magnitude slower.)
kernel void d_mv(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * MVR;
    const uint nb = a.K / 32;
    float acc[MVR][BMAX];
    for (uint r = 0; r < MVR; ++r) {
        for (uint b = 0; b < FC_B; ++b) acc[r][b] = 0;
        for (uint u = tis; u < nb; u += SW) {
            float4 w[8];
            unit_w_at(W, r0 + r, a.K, u, w);
            if (FC_B > 1) {
                // Several right-hand sides: multiply in half precision, 8 products per sum, and
                // accumulate in float.  This is where a drafted pass spends its extra time, and
                // half products run markedly faster.  With one right-hand side the weights are
                // the cost and float is as fast.
                half4 wh[8];
                for (uint i = 0; i < 8; ++i) wh[i] = half4(w[i]);
                for (uint b = 0; b < FC_B; ++b) {
                    device const half4 * xv = (device const half4 *) (x + (ulong) b * a.ldx) + u * 8;
                    const half4 t0 = wh[0] * xv[0] + wh[1] * xv[1], t1 = wh[2] * xv[2] + wh[3] * xv[3];
                    const half4 t2 = wh[4] * xv[4] + wh[5] * xv[5], t3 = wh[6] * xv[6] + wh[7] * xv[7];
                    const float4 t = float4((t0 + t1) + (t2 + t3));
                    acc[r][b] += t.x + t.y + t.z + t.w;
                }
            } else {
                device const half4 * xv = (device const half4 *) x + u * 8;
                float4 t = 0;
                for (uint i = 0; i < 8; ++i) t += w[i] * float4(xv[i]);
                acc[r][0] += t.x + t.y + t.z + t.w;
            }
        }
    }
    for (uint b = 0; b < FC_B; ++b)
        for (uint r = 0; r < MVR; ++r) {
            const float v = simd_sum(acc[r][b]);
            if (tis != 0) continue;
            const ulong o = (ulong) b * a.ldy + r0 + r;
            if (FC_MODE == 0) y[o] = v;
            else y[o] += v;
        }
}

// ---- the same product on Metal Performance Primitives matmul, straight from 8-bit weights, for passes of
// several tokens, where the arithmetic and not the weights is the cost.  A row is sum_u s[u] * <q_u, x_u> over
// units of 32 weights with a scale each, so there is one matmul with K = 32 per unit, whose products are added,
// scaled, to sums held in registers.  The weights are stored tiled (F_Q8T): a unit of a 64-row tile is one
// contiguous block, read once.  One threadgroup per tile.  y[b * ldy + r] = <w_r, x_b>.
// Bucketed d_mm8 / d_mm4: separate kernel entry points per bucket (8, 16 with 2 SG; 24, 32 with 4 SG), static
// operand extents (extents<32, BDESC> x extents<32, M8T>), relaxed_precision=true, and optional Split-K (tg.y).
template <uint BDESC, uint SG>
static inline void run_d_mm8(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, uint3 tg) {
    const uint bn = a.Bn & 0xFFFFu, sk = max(1u, a.Bn >> 16);
    const uint m0 = tg.x * M8T;
    const uint nb = a.K / 32, per = nb / sk, u0 = tg.y * per, u1 = (tg.y + 1 == sk) ? nb : (u0 + per);
    device const uchar * base = W + (ulong) tg.x * (M8T * (a.K + a.K / 16));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BDESC, M8T, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<SG>> mm;
    auto tX0 = tensor((device half *) x, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
    auto tQ0 = tensor((device signed char *) (base + 2 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
    auto co = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(tQ0), float>();
    constexpr ushort CAP = (BDESC * M8T) / (32 * SG) * 2;
    float acc[CAP];
    ushort row[CAP];
    const ushort cap = min((ushort) co.get_capacity(), CAP);
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        acc[i] = 0.0f;
        row[i] = min((ushort) co.get_multidimensional_index(i)[0], (ushort) (M8T - 1));
    }
    for (uint u = u0; u < u1; ++u) {
        device const uchar * t = base + (ulong) u * Q8T_UNIT;
        auto tX = tensor((device half *) x + u * 32, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
        auto tQ = tensor((device signed char *) (t + 2 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
        mm.run(tX, tQ, co);
        device const half * sc = (device const half *) t;
        #pragma unroll
        for (ushort i = 0; i < cap; ++i) acc[i] += float(sc[row[i]]) * co[i];
    }
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) co[i] = acc[i];
    device float * dst = y + (ulong) tg.y * ((ulong) bn * a.ldy) + m0;
    auto tD = tensor(dst, dextents<int32_t, 2>(M8T, (int) bn), array<int, 2>({1, (int) a.ldy}));
    co.store(tD);
}

kernel void d_mm8_8(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                    uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm8<8, 2>(a, W, x, y, tg); }
kernel void d_mm8_16(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                     uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm8<16, 2>(a, W, x, y, tg); }
kernel void d_mm8_24(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                     uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm8<24, 4>(a, W, x, y, tg); }
kernel void d_mm8_32(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                     uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm8<32, 4>(a, W, x, y, tg); }

template <uint BDESC, uint SG>
static inline void run_d_mm4(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs, uint3 tg) {
    const uint bn = a.Bn & 0xFFFFu, sk = max(1u, a.Bn >> 16);
    const uint m0 = tg.x * M8T;
    const uint nb = a.K / 32, per = nb / sk, u0 = tg.y * per, u1 = (tg.y + 1 == sk) ? nb : (u0 + per);
    device const uchar * base = W + (ulong) tg.x * (M8T * (a.K / 2 + a.K / 8));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BDESC, M8T, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<SG>> mm;
    auto tX0 = tensor((device half *) x, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
    auto tQ0 = tensor<device uint4b_format, extents<int32_t, 32, M8T>, tensor_inline>((device uchar *) (base + 4 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
    auto co = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(tQ0), float>();
    constexpr ushort CAP = (BDESC * M8T) / (32 * SG) * 2;
    float acc[CAP];
    ushort row[CAP], tok[CAP];
    const ushort cap = min((ushort) co.get_capacity(), CAP);
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        acc[i] = 0.0f;
        row[i] = min((ushort) co.get_multidimensional_index(i)[0], (ushort) (M8T - 1));
        tok[i] = min((ushort) co.get_multidimensional_index(i)[1], (ushort) (BDESC - 1));
    }
    for (uint u = u0; u < u1; ++u) {
        device const uchar * t = base + (ulong) u * N4L_UNIT;
        auto tX = tensor((device half *) x + u * 32, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
        auto tQ = tensor<device uint4b_format, extents<int32_t, 32, M8T>, tensor_inline>((device uchar *) (t + 4 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
        mm.run(tX, tQ, co);
        device const half2 * ab = (device const half2 *) t;
        device const float * xsu = xs + u * BMAX;
        #pragma unroll
        for (ushort i = 0; i < cap; ++i) {
            const float2 s = float2(ab[row[i]]);
            acc[i] += s.x * co[i] + s.y * xsu[tok[i]];
        }
    }
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) co[i] = acc[i];
    device float * dst = y + (ulong) tg.y * ((ulong) bn * a.ldy) + m0;
    auto tD = tensor(dst, dextents<int32_t, 2>(M8T, (int) bn), array<int, 2>({1, (int) a.ldy}));
    co.store(tD);
}

kernel void d_mm4_8(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                    uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm4<8, 2>(a, W, x, y, xs, tg); }
kernel void d_mm4_16(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                     uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm4<16, 2>(a, W, x, y, xs, tg); }
kernel void d_mm4_24(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                     uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm4<24, 4>(a, W, x, y, xs, tg); }
kernel void d_mm4_32(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                     uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm4<32, 4>(a, W, x, y, xs, tg); }

// Compact 4.625 bpw tiled Q4_K matmul (F_Q4KT).
// Row scales are read straight from the weights: staging them in threadgroup memory was no faster at any width.
template <uint BDESC, uint SG>
static inline void run_d_mm4k(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs, uint3 tg) {
    const uint bn = a.Bn & 0xFFFFu, sk = max(1u, a.Bn >> 16);
    const uint m0 = tg.x * M8T;
    const uint nsb = a.K / 256, per = nsb / sk, sb0 = tg.y * per, sb1 = (tg.y + 1 == sk) ? nsb : (sb0 + per);
    device const uchar * base = W + (ulong) tg.x * ((ulong) nsb * Q4KT_SB);
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BDESC, M8T, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<SG>> mm;
    auto tX0 = tensor((device half *) x, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
    auto tQ0 = tensor<device uint4b_format, extents<int32_t, 32, M8T>, tensor_inline>((device uchar *) (base + 6 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
    auto co = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(tQ0), float>();
    constexpr ushort CAP = (BDESC * M8T) / (32 * SG) * 2;
    float acc[CAP];
    ushort row[CAP], tok[CAP];
    const ushort cap = min((ushort) co.get_capacity(), CAP);
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        acc[i] = 0.0f;
        row[i] = min((ushort) co.get_multidimensional_index(i)[0], (ushort) (M8T - 1));
        tok[i] = min((ushort) co.get_multidimensional_index(i)[1], (ushort) (BDESC - 1));
    }
    for (uint sb = sb0; sb < sb1; ++sb) {
        device const uchar * sbBase = base + (ulong) sb * Q4KT_SB;
        device const half2 * dmPtr = (device const half2 *) sbBase;
        for (uint iu = 0; iu < 8; ++iu) {
            const uint u = sb * 8 + iu;
            device const uchar * t = sbBase + 4 * M8T + (ulong) iu * Q4KT_UNIT;
            auto tX = tensor((device half *) x + u * 32, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
            auto tQ = tensor<device uint4b_format, extents<int32_t, 32, M8T>, tensor_inline>((device uchar *) (t + 2 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
            mm.run(tX, tQ, co);
            device const uchar2 * smPtr = (device const uchar2 *) t;
            device const float * xsu = xs + u * BMAX;
            #pragma unroll
            for (ushort i = 0; i < cap; ++i) {
                const float2 dm = float2(dmPtr[row[i]]);
                const uchar2 sm = smPtr[row[i]];
                acc[i] += (dm.x * float(sm.x)) * co[i] + (dm.y * float(sm.y)) * xsu[tok[i]];
            }
        }
    }
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) co[i] = acc[i];
    device float * dst = y + (ulong) tg.y * ((ulong) bn * a.ldy) + m0;
    auto tD = tensor(dst, dextents<int32_t, 2>(M8T, (int) bn), array<int, 2>({1, (int) a.ldy}));
    co.store(tD);
}

kernel void d_mm4k_8(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                     uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm4k<8, 2>(a, W, x, y, xs, tg); }
kernel void d_mm4k_16(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                      uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm4k<16, 2>(a, W, x, y, xs, tg); }
kernel void d_mm4k_24(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                      uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm4k<24, 4>(a, W, x, y, xs, tg); }
kernel void d_mm4k_32(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                      uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm4k<32, 4>(a, W, x, y, xs, tg); }

// Dedicated bandwidth-bound Bn == 1 SIMD mat-vec kernels (4 SG = 32 rows/TG, 8 rows/SG, 4 threads/row, optional Split-K via tg.y).
kernel void d_mv1_q8t(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                      uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint rowInSg = lane >> 2, qLane = lane & 3u;
    const uint r = tg.x * 32u + uint(sg) * 8u + rowInSg;
    const uint tile = r / M8T, ri = r % M8T;
    const uint sk = max(1u, a.Bn >> 16), nb = a.K / 32, per = nb / sk, u0 = tg.y * per, u1 = (tg.y + 1 == sk) ? nb : (u0 + per);
    device const uchar * base = W + (ulong) tile * (M8T * (a.K + a.K / 16));
    float acc = 0.0f;
    for (uint u = u0; u < u1; ++u) {
        device const uchar * t = base + (ulong) u * Q8T_UNIT;
        const float s = float(((device const half *) t)[ri]);
        device const char4 * qp = (device const char4 *) (t + 2 * M8T + ri * 32) + qLane * 2;
        device const half4 * xv = (device const half4 *) (x + u * 32 + qLane * 8);
        acc += s * (dot(float4(qp[0]), float4(xv[0])) + dot(float4(qp[1]), float4(xv[1])));
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    if (qLane == 0) y[(ulong) tg.y * a.ldy + r] = acc;
}

kernel void d_mv1_n4l(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                      uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint rowInSg = lane >> 2, qLane = lane & 3u;
    const uint r = tg.x * 32u + uint(sg) * 8u + rowInSg;
    const uint tile = r / M8T, ri = r % M8T;
    const uint sk = max(1u, a.Bn >> 16), nb = a.K / 32, per = nb / sk, u0 = tg.y * per, u1 = (tg.y + 1 == sk) ? nb : (u0 + per);
    device const uchar * base = W + (ulong) tile * (M8T * (a.K / 2 + a.K / 8));
    float acc = 0.0f;
    for (uint u = u0; u < u1; ++u) {
        device const uchar * t = base + (ulong) u * N4L_UNIT;
        const float2 ab = float2(((device const half2 *) t)[ri]);
        const uint by = ((device const uint *) (t + 4 * M8T + ri * 16))[qLane];
        device const half4 * xv = (device const half4 *) (x + u * 32 + qLane * 8);
        const float4 x0 = float4(xv[0]), x1 = float4(xv[1]);
        const float4 w0 = float4(float(by & 15u), float((by >> 4) & 15u), float((by >> 8) & 15u), float((by >> 12) & 15u));
        const float4 w1 = float4(float((by >> 16) & 15u), float((by >> 20) & 15u), float((by >> 24) & 15u), float(by >> 28));
        acc += ab.x * (dot(w0, x0) + dot(w1, x1)) + ab.y * ((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w));
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    if (qLane == 0) y[(ulong) tg.y * a.ldy + r] = acc;
}

kernel void d_mv1_q4kt(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                       uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint rowInSg = lane >> 2, qLane = lane & 3u;
    const uint r = tg.x * 32u + uint(sg) * 8u + rowInSg;
    const uint tile = r / M8T, ri = r % M8T;
    const uint sk = max(1u, a.Bn >> 16), nsb = a.K / 256, per = nsb / sk, sb0 = tg.y * per, sb1 = (tg.y + 1 == sk) ? nsb : (sb0 + per);
    device const uchar * base = W + (ulong) tile * ((ulong) nsb * Q4KT_SB);
    float acc = 0.0f;
    for (uint sb = sb0; sb < sb1; ++sb) {
        device const uchar * sbBase = base + (ulong) sb * Q4KT_SB;
        const float2 dm = float2(((device const half2 *) sbBase)[ri]);
        #pragma unroll
        for (uint iu = 0; iu < 8; ++iu) {
            const uint u = sb * 8 + iu;
            device const uchar * t = sbBase + 4 * M8T + (ulong) iu * Q4KT_UNIT;
            const uchar2 sm = ((device const uchar2 *) t)[ri];
            const uint by = ((device const uint *) (t + 2 * M8T + ri * 16))[qLane];
            device const half4 * xv = (device const half4 *) (x + u * 32 + qLane * 8);
            const float4 x0 = float4(xv[0]), x1 = float4(xv[1]);
            const float4 w0 = float4(float(by & 15u), float((by >> 4) & 15u), float((by >> 8) & 15u), float((by >> 12) & 15u));
            const float4 w1 = float4(float((by >> 16) & 15u), float((by >> 20) & 15u), float((by >> 24) & 15u), float(by >> 28));
            const float qdot = dot(w0, x0) + dot(w1, x1);
            const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            acc += (dm.x * float(sm.x)) * qdot + (dm.y * float(sm.y)) * xsum;
        }
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    if (qLane == 0) y[(ulong) tg.y * a.ldy + r] = acc;
}

kernel void d_reduce2(constant ActArgs & a, device const float4 * src, device float4 * dst, uint gid [[thread_position_in_grid]]) {
    if (gid >= a.N) return;
    const ulong s = a.pad0;
    dst[gid] = src[gid] + src[gid + s];
}

kernel void d_reduce3(constant ActArgs & a, device const float4 * src, device float4 * dst, uint gid [[thread_position_in_grid]]) {
    if (gid >= a.N) return;
    const ulong s = a.pad0;
    dst[gid] = src[gid] + src[gid + s] + src[gid + 2 * s];
}

// xs[u * BMAX + b] = sum of the 32 activations of unit u of token b (transposed for 1-cache-line access in d_mm4)
kernel void d_xsum(constant MvArgs & a, device const half * x, device float * xs, uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.K / 32 || gid.y >= FC_B) return;
    device const half4 * v = (device const half4 *) (x + (ulong) gid.y * a.ldx) + gid.x * 8;
    float4 t = 0;
    for (uint i = 0; i < 8; ++i) t += float4(v[i]);
    xs[gid.x * BMAX + gid.y] = t.x + t.y + t.z + t.w;
}

// Fused decode SwiGLU on contiguous [gate (FF) | up (FF)] rows + transposed unit sums `xs` (1 SG per 128 elements).
kernel void d_swiglu_xs(constant ActArgs & a, device const float * gu, device half * yh, device float * xs,
                        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.y, off = tg.x * 128u + uint(lane) * 4u;
    device const float * row = gu + (ulong) b * (2 * FF);
    half4 h = toh4(silu4(ld4(row + off)) * ld4(row + FF + off));
    *(device half4 *)(yh + (ulong) b * FF + off) = h;
    float us = float(h.x) + float(h.y) + float(h.z) + float(h.w);
    us += simd_shuffle_xor(us, 1);
    us += simd_shuffle_xor(us, 2);
    us += simd_shuffle_xor(us, 4);
    if ((lane & 7) == 0) xs[(tg.x * 4u + (uint(lane) >> 3)) * BMAX + b] = us;
}

// Split-vocabulary GPU top-K (K <= 16) reducer: grid = (nm, nSplits), 256 threads per (row, split) so all 40 GPU cores run in parallel.
struct TopKArgs { uint vocab; uint K; uint nSplits; uint pad1; };
kernel void k_topk16(constant TopKArgs & a, device const float * logits, device int * outIdx, device float * outVal,
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sVal[2048];
    threadgroup int sIdx[2048];
    threadgroup float rVal[8];
    threadgroup int rPos[8];
    const uint row = tg.x, sp = tg.y, nSp = max(1u, a.nSplits);
    const uint chunk = (a.vocab + nSp - 1) / nSp;
    const uint i0 = sp * chunk, i1 = min(a.vocab, i0 + chunk);
    device const float * l = logits + (ulong) row * a.vocab;
    float topV[8];
    int topI[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { topV[k] = -FLT_MAX; topI[k] = 0; }
    float thr = -FLT_MAX;
    int minAt = 0;
    for (uint i = i0 + tid; i < i1; i += 256) {
        const float v = l[i];
        if (v > thr) {
            topV[minAt] = v;
            topI[minAt] = (int) i;
            minAt = 0;
            #pragma unroll
            for (int k = 1; k < 8; ++k) if (topV[k] < topV[minAt]) minAt = k;
            thr = topV[minAt];
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        sVal[tid * 8 + k] = topV[k];
        sIdx[tid * 8 + k] = topI[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint outBase = (row * nSp + sp) * a.K;
    for (uint step = 0; step < a.K; ++step) {
        float bestV = -FLT_MAX;
        int bestP = (int) (tid * 8);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int p = (int) (tid * 8 + k);
            float v = sVal[p];
            if (v > bestV) { bestV = v; bestP = p; }
        }
        // SIMD-group argmax
        for (ushort d = 16; d >= 1; d >>= 1) {
            float ov = simd_shuffle_xor(bestV, d);
            int op = simd_shuffle_xor(bestP, d);
            if (ov > bestV || (ov == bestV && op < bestP)) { bestV = ov; bestP = op; }
        }
        if (lane == 0) { rVal[sg] = bestV; rPos[sg] = bestP; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float gv = rVal[0]; int gp = rPos[0];
            for (int s = 1; s < 8; ++s) {
                if (rVal[s] > gv || (rVal[s] == gv && rPos[s] < gp)) { gv = rVal[s]; gp = rPos[s]; }
            }
            outIdx[outBase + step] = sIdx[gp];
            outVal[outBase + step] = gv;
            sVal[gp] = -FLT_MAX;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Moves the cache rows of the accepted path of a tree pass to their positions, in all layers: buf is
// [layers][layerStride halves], a row is `width` halves.  One threadgroup per layer does the moves in order (a
// destination may be the source of an earlier move, never of a later one).
struct CompactMove { uint srcPos; uint dstPos; };
struct CompactHdr { uint nMoves; uint width; uint layerStride; uint pad; CompactMove mv[32]; };
kernel void k_compact(constant CompactHdr & h, device half4 * buf,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint w4 = h.width / 4;
    device half4 * layer = buf + (ulong) tg.x * (h.layerStride / 4);
    for (uint s = 0; s < h.nMoves; ++s) {
        const ulong src = (ulong) h.mv[s].srcPos * w4;
        const ulong dst = (ulong) h.mv[s].dstPos * w4;
        for (uint i = tid; i < w4; i += 64) layer[dst + i] = layer[src + i];
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// INT8 KV compaction: moves both signed char rows (width elements) and half scales (nKV = width / DH elements).
kernel void k_compact8(constant CompactHdr & h, device char4 * buf, device half * sc,
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint w4 = h.width / 4;
    const uint nKV = h.width / DH;
    const ulong sStride = (ulong) h.layerStride / DH;
    device char4 * layer = buf + (ulong) tg.x * (h.layerStride / 4);
    device half * sLayer = sc + (ulong) tg.x * sStride;
    for (uint s = 0; s < h.nMoves; ++s) {
        const ulong src = (ulong) h.mv[s].srcPos * w4;
        const ulong dst = (ulong) h.mv[s].dstPos * w4;
        for (uint i = tid; i < w4; i += 64) layer[dst + i] = layer[src + i];
        if (tid < nKV) sLayer[(ulong) h.mv[s].dstPos * nKV + tid] = sLayer[(ulong) h.mv[s].srcPos * nKV + tid];
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ------------------------------------------------------------------------------------------------
// DFlash drafter: local convolution inside the block (1 SG per 128 elements, emitting transposed xs when wantH).
// ------------------------------------------------------------------------------------------------
struct ConvArgs { uint N; uint side; uint group; uint ntap; uint ldd; uint ldo; uint wantH; uint wantF; };

kernel void k_conv(constant ConvArgs & a, device const float * in, device const float * dyn, device const float * base,
                   device half * outH, device float * outF, device float * xs,
                   uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint e = tg.x * 128u + uint(lane) * 4u, j = tg.y;
    const uint ng = D / a.group, g = e / a.group;       // 4 consecutive elements share a group (group % 4 == 0)
    float4 r = 0;
    for (uint tap = 0; tap < a.ntap && tap <= j; ++tap) {
        const uint o = tap + a.ntap * a.side;
        const float4 w = dyn[(ulong) j * a.ldd + g + ng * o] + ld4(base + (ulong) D * o + e);
        r += w * ld4(in + (ulong) (j - tap) * D + e);
    }
    if (a.wantH) {
        const half4 h = toh4(r);
        *(device half4 *) (outH + (ulong) j * a.ldo + e) = h;
        float us = float(h.x) + float(h.y) + float(h.z) + float(h.w);
        us += simd_shuffle_xor(us, 1);
        us += simd_shuffle_xor(us, 2);
        us += simd_shuffle_xor(us, 4);
        if ((lane & 7) == 0) xs[(tg.x * 4u + (uint(lane) >> 3)) * BMAX + j] = us;
    }
    if (a.wantF) st4(outF + (ulong) j * D + e, r);
}
