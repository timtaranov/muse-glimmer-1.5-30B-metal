// Metal kernels of the image encoder of Muse-Glimmer 1.5 (GGUF projector type "muse-glimmer-1.5").
// Dimensions are injected as preprocessor macros by the host (see vision.mm):
//   VD (1536) width  VH (16) heads  VDH (96) head size  VF (8960) feed-forward width  VMG (2) patch merge
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define SW 32                      // threads per SIMD group

// C[n, m] = sum_k B[n, k] * A[m, k]
struct GemmArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint lda; uint pad1; uint pad2; };

#define TILE 64
#define GEMM_KERNEL(NAME, TB, TA, TC) \
kernel void NAME(constant GemmArgs & a, device const TB * Bp, device const TA * Ap, device TC * Cp, \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
    const int n0 = tg.y * TILE, m0 = tg.x * TILE; \
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0); \
    auto tB = tensor((device TB *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb})); \
    auto tA = tensor((device TA *) Ap + (ulong) m0 * a.lda, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.lda})); \
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, false, \
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm; \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), TC>(); \
    mm.run(tB, tA, cT); \
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc})); \
    cT.store(tD); \
}

GEMM_KERNEL(v_gemm_hh, half, half, float)

// layernorm(src[n] (+ add[n])) * w + b -> half dst[n], or with a.inPlace back into src[n] as floats.
// One SIMD group per row.
struct LnArgs { uint N; uint useAdd; uint inPlace; float eps; };

kernel void v_ln(constant LnArgs & a, device float * src, device const float * add, device const float * w, device const float * b,
                 device half * dst, uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    device float * x = src + (ulong) tg.x * VD;
    device const float * ad = add + (ulong) tg.x * VD;
    float s = 0;
    for (uint i = ti; i < VD; i += SW) s += x[i] + (a.useAdd ? ad[i] : 0.0f);
    const float mean = simd_sum(s) / VD;
    float ss = 0;
    for (uint i = ti; i < VD; i += SW) { const float v = x[i] + (a.useAdd ? ad[i] : 0.0f) - mean; ss += v * v; }
    const float inv = 1.0f / sqrt(simd_sum(ss) / VD + a.eps);
    device half * o = dst + (ulong) tg.x * VD;
    for (uint i = ti; i < VD; i += SW) {
        const float v = (x[i] + (a.useAdd ? ad[i] : 0.0f) - mean) * inv * w[i] + b[i];
        if (a.inPlace) x[i] = v; else o[i] = half(v);
    }
}

// Q / K / V of one layer from P[n] = [q | k | v] (before bias).  One thread per (4 dims of a head, position).
// Q and K get the 2-D rotary embedding: adjacent dims (2i, 2i + 1) of a head form a pair; rope[n] = VDH/2 x (cos, sin)
// (the host fills the first half of the pairs from the column and the second half from the row).  Q is stored
// pre-scaled.
//   Q[h][n][VDH], K[h][n][VDH], Vt[h][VDH][ldv] (transposed, for the second product)
struct QkvArgs { uint N; uint ldv; float qscale; uint pad; };

kernel void v_qkv(constant QkvArgs & a, device const float * P, device const float * bias, device const float * rope,
                  device half * Q, device half * K, device half * Vt, uint2 gid [[thread_position_in_grid]]) {
    const uint n = gid.y, c = gid.x * 4;
    if (n >= a.N || c >= VD) return;
    const uint h = c / VDH, d = c % VDH;
    device const float * p = P + (ulong) n * 3 * VD;
    const float4 r = *(device const packed_float4 *) (rope + (ulong) n * VDH + d);     // cos0 sin0 cos1 sin1
    const float4 co = r.xxzz, si = r.yyww;
    const ulong o = ((ulong) h * a.N + n) * VDH + d;
    {
        const float4 x = *(device const packed_float4 *) (p + c) + *(device const packed_float4 *) (bias + c);
        const float4 y = x * co + float4(-x.y, x.x, -x.w, x.z) * si;
        *(device packed_half4 *) (Q + o) = half4(y * a.qscale);
    }
    {
        const float4 x = *(device const packed_float4 *) (p + VD + c) + *(device const packed_float4 *) (bias + VD + c);
        const float4 y = x * co + float4(-x.y, x.x, -x.w, x.z) * si;
        *(device packed_half4 *) (K + o) = half4(y);
    }
    const float4 v = *(device const packed_float4 *) (p + 2 * VD + c) + *(device const packed_float4 *) (bias + 2 * VD + c);
    for (uint t = 0; t < 4; ++t) Vt[((ulong) h * VDH + d + t) * a.ldv + n] = half(v[t]);
}

struct CvtArgs { uint N; uint K; uint pad0; uint pad1; };

// Unnormalised softmax of a row of N scores: Pr[i] = half(exp(s[i] - max)), inv[a.invOff + row] = 1 / sum.  The
// division is left to v_attn_out, which saves a pass over the scores.  One SIMD group per row.
struct SmArgs { uint N; uint ldS; uint invOff; uint pad1; };

kernel void v_softmax(constant SmArgs & a, device const float * S, device half * Pr, device float * inv,
                      uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    device const float * s = S + (ulong) tg.x * a.ldS;
    float mx = -INFINITY;
    for (uint i = ti; i < a.N; i += SW) mx = max(mx, s[i]);
    mx = simd_max(mx);
    device half * o = Pr + (ulong) tg.x * a.ldS;
    float sum = 0;
    for (uint i = ti; i < a.N; i += SW) {
        const half e = half(exp(s[i] - mx));
        o[i] = e;
        sum += float(e);
    }
    sum = simd_sum(sum);
    if (ti == 0) inv[(ulong) a.invOff + tg.x] = 1.0f / sum;
}

// attention output of all heads O[n][VD] (unnormalised) * inv[head][n] -> half.  One thread per 4 elements.
kernel void v_attn_out(constant CvtArgs & a, device const float * src, device const float * inv, device half * dst,
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.N || gid.x * 4 >= a.K) return;
    const ulong o = (ulong) gid.y * a.K + gid.x * 4;
    const float sc = inv[(ulong) (gid.x * 4 / VDH) * a.N + gid.y];
    *(device packed_half4 *) (dst + o) = half4(*(device const packed_float4 *) (src + o) * sc);
}

// x[n] += y[n] + b.  One thread per 4 elements.
kernel void v_res(constant CvtArgs & a, device const float * y, device const float * b, device float * x,
                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.N || gid.x * 4 >= a.K) return;
    const uint i = gid.x * 4;
    const ulong o = (ulong) gid.y * a.K + i;
    *(device packed_float4 *) (x + o) = *(device const packed_float4 *) (x + o) + *(device const packed_float4 *) (y + o)
                                      + *(device const packed_float4 *) (b + i);
}

// dst[n] = half(gelu(y[n] + b)), the exact (erf) form: gelu(v) = v * Phi(v), Phi(v) = erfc(-v / sqrt(2)) / 2.
// There is no erf in Metal: erfc(z), z >= 0, is Abramowitz & Stegun 7.1.26, poly(t) * exp(-z * z) with
// t = 1 / (1 + p z), absolute error below 1.5e-7 (so Phi is within 1e-7, about the rounding of a float); the
// negative side uses erfc directly, without cancellation.  a.pad0 = 1: no bias.  One thread per 4 elements.
kernel void v_gelu(constant CvtArgs & a, device const float * y, device const float * b, device half * dst,
                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.N || gid.x * 4 >= a.K) return;
    const uint i = gid.x * 4;
    const ulong o = (ulong) gid.y * a.K + i;
    float4 v = *(device const packed_float4 *) (y + o);
    if (a.pad0 == 0) v += *(device const packed_float4 *) (b + i);
    // (the argument is clamped: exp of a large value is not reliable on the GPU)
    const float4 z = min(fabs(v) * 0.70710678118654752440f, 8.0f);
    const float4 t = 1.0f / (1.0f + 0.3275911f * z);
    const float4 poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    const float4 hc = 0.5f * poly * exp(-z * z);                 // erfc(|v| / sqrt(2)) / 2
    const float4 phi = select(hc, 1.0f - hc, v >= 0.0f);
    *(device packed_half4 *) (dst + o) = half4(clamp(v * phi, -65000.0f, 65000.0f));
}

// pixel shuffle: the VMG x VMG patches of an output token, channels interleaved:
//   G[ty * gw/VMG + tx][c * VMG * VMG + s] = x[inv[(ty * VMG + s / VMG) * gw + tx * VMG + s % VMG]][c]
// inv maps a patch of the grid (row-major) to its row of x (the rows are in window order).  One thread per channel.
struct MergeArgs { uint gw; uint gh; uint pad0; uint pad1; };

kernel void v_merge(constant MergeArgs & a, device const float * x, device const uint * inv, device half * G,
                    uint2 gid [[thread_position_in_grid]]) {
    const uint tw = a.gw / VMG, t = gid.y, c = gid.x;
    if (t >= tw * (a.gh / VMG) || c >= VD) return;
    const uint px = (t % tw) * VMG, py = (t / tw) * VMG;
    device half * o = G + ((ulong) t * VD + c) * (VMG * VMG);
    for (uint s = 0; s < VMG * VMG; ++s)
        o[s] = half(x[(ulong) inv[(py + s / VMG) * a.gw + px + s % VMG] * VD + c]);
}
