#ifndef QWEN4_COMMON_H
#define QWEN4_COMMON_H

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// 1. Qwen4-35B-A3B Model & Quantization Constants
// ============================================================================

// Bit 8 of QLinear, QLinearFused4, Zinc and HC flags.
constant constexpr uint Q4_INDEPENDENT_ROWS = 256u;
constant constexpr uint Q4_VOCAB_SIZE       = 248320u;
constant constexpr uint Q4_HIDDEN_SIZE      = 2048u;
constant constexpr uint Q4_HC_COUNT         = 4u;
constant constexpr uint Q4_STREAM_WIDTH     = 8192u;
constant constexpr uint Q4_HC_LOWRANK       = 256u;

constant constexpr uint Q4_GDN_HK           = 16u;
constant constexpr uint Q4_GDN_HV           = 32u;
constant constexpr uint Q4_GDN_DK           = 128u;
constant constexpr uint Q4_GDN_DV           = 128u;
constant constexpr uint Q4_GDN_CONV_K       = 4u;
constant constexpr uint Q4_GDN_QKV_DIM      = 8192u;
constant constexpr uint Q4_GDN_Z_DIM        = 4096u;
constant constexpr uint Q4_GDN_TOTAL_PROJ   = 12352u;
constant constexpr uint Q4_GDN_SOL_FLOATS   = 544u;

constant constexpr uint Q4_QSA_HQ           = 16u;
constant constexpr uint Q4_QSA_HKV          = 2u;
constant constexpr uint Q4_QSA_D            = 256u;
constant constexpr uint Q4_QSA_GQA          = 8u;
constant constexpr uint Q4_QSA_ROT          = 64u;
constant constexpr uint Q4_QSA_IDX_HQ       = 4u;
constant constexpr uint Q4_QSA_IDX_HKV      = 1u;
constant constexpr uint Q4_QSA_IDX_D        = 128u;
constant constexpr uint Q4_QSA_IDX_RATIO    = 4u;
constant constexpr uint Q4_QSA_IDX_BUDGET   = 2048u;
constant constexpr uint Q4_QSA_IDX_TOPK     = 512u;

constant constexpr uint Q4_MOE_EXPERTS      = 256u;
constant constexpr uint Q4_MOE_TOPK         = 8u;
constant constexpr uint Q4_MOE_INTER        = 512u;
constant constexpr uint Q4_MOE_SHARED_INTER = 512u;

constant constexpr float Q4_RMS_EPS         = 1e-6f;
constant constexpr float Q4_LOG2E           = 1.4426950408889634f;

// KV cache quantization modes (matching Architecture Spec)
constant constexpr uint Q4_KV_MODE_BF16     = 0u;
constant constexpr uint Q4_KV_MODE_Q4       = 4u;
constant constexpr uint Q4_KV_MODE_Q8       = 8u;
constant constexpr uint Q4_KV_MODE_Q84      = 84u;

// GPU checkpoint affine quantization format IDs
constant constexpr uint Q4_FMT_Q4_G64       = 0u;
constant constexpr uint Q4_FMT_Q6_G64       = 1u;
constant constexpr uint Q4_FMT_Q8_G64       = 2u;
constant constexpr uint Q4_FMT_Q8_G128      = 3u;

// ============================================================================
// 2. BF16 Conversion, Fast Math, Activations & Simdgroup Reductions
// ============================================================================

// Fast 64-bit coalesced load of 4 BF16 values into float4 (caller guarantees 8B alignment).
static inline float4 q4_ld_bf16x4(const device bfloat* p) {
    const ushort4 h = *reinterpret_cast<const device ushort4*>(p);
    return float4(
        as_type<float>(uint(h.x) << 16u),
        as_type<float>(uint(h.y) << 16u),
        as_type<float>(uint(h.z) << 16u),
        as_type<float>(uint(h.w) << 16u)
    );
}

// Fast 64-bit coalesced store of float4 into 4 BF16 values (caller guarantees 8B alignment).
static inline void q4_st_bf16x4(device bfloat* p, float4 v) {
    *reinterpret_cast<device vec<bfloat, 4>*>(p) = vec<bfloat, 4>(
        bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w)
    );
}

// MLX evaluates each arithmetic step of sigmoid in the input dtype.
static inline bfloat q4_sigmoid_bf16(bfloat x) {
    #pragma clang fp contract(off)
    const bfloat e = bfloat(precise::exp(abs(float(x))));
    const bfloat y = bfloat(precise::divide(1.0f, float(bfloat(1.0f + float(e)))));
    return float(x) < 0.0f ? y : bfloat(1.0f - float(y));
}

static inline bfloat q4_silu_bf16(bfloat x) {
    #pragma clang fp contract(off)
    return bfloat(float(x) * float(q4_sigmoid_bf16(x)));
}

// Fast-math sigmoid for bandwidth-bound epilogues where fast::exp suffices.
static inline float q4_sigmoid_fast(float x) {
    return 1.0f / (1.0f + fast::exp(-x));
}

// ============================================================================
// 3. Exact MLX Little-Endian Affine Dequantization & Dot Helpers
// ============================================================================

// Fast 4-element Q8 dequant helper (used by Zinc shared-expert router gate).
static inline float4 q4_dequant_q8_x4(uint32_t w, float sc, float bi) {
    return fma(float4(as_type<uchar4>(w)), sc, bi);
}

// ---- 3e. Fast 16-element affine dot-product helpers (Zinc / M1 QMV) ----

// Pre-scale 16 BF16 activations by exact powers of two (1, 1/16, 1/256, 1/4096) for
// shift-free Q4 nibble masking; returns sum(x[0..15]) for the affine bias term.
static inline float q4_q4_load16(const device bfloat* x, thread float* xt) {
    #pragma clang fp reassociate(off)
    float s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float4 v = q4_ld_bf16x4(x + 4u * i);
        s += (v.x + v.y) + (v.z + v.w);
        xt[4u * i + 0u] = v.x;
        xt[4u * i + 1u] = v.y * 0.0625f;
        xt[4u * i + 2u] = v.z * 0.00390625f;
        xt[4u * i + 3u] = v.w * 0.000244140625f;
    }
    return s;
}

// Each routed projection can independently retain BF16 scales/biases or
// use the lossless two-plane encoding from scripts/pack_affine24.py.
constant constexpr uint Q4_GATE = 32u, Q4_UP = 64u, Q4_DOWN = 128u;

static inline bool q4_packed(uint flags, uint projection) {
#ifdef Q4_EXPERT_MASK
    return (Q4_EXPERT_MASK & projection) != 0u;
#else
    return (flags & projection) != 0u;
#endif
}

struct Q4Affine {
    const device bfloat *s;
    const device bfloat *b;
    bool packed;

    inline float2 load(ulong i) const thread {
        if (!packed) return float2(float(s[i]), float(b[i]));
        const uint code = reinterpret_cast<const device ushort*>(s)[i];
        const uint lo = reinterpret_cast<const device uchar*>(b)[i];
        const uint scale = (code & 0x8000u) | (0x3a80u + (code & 0x3ffu));
        const uint bias = ((code & 0x4000u) << 1u) | (0x3400u + ((code >> 2u) & 0xf00u) + lo);
        return as_type<float2>(uint2(scale, bias) << 16u);
    }
};

// Single-token shift-free Q4 dot16: sc * dot(q, x) + bi * sx.
static inline float q4_q4_dot16(
    uint2 p,
    const thread float* xt,
    float2 sb,
    float sx
) {
    const float sc = sb.x, bi = sb.y;
    const ushort4 w = as_type<ushort4>(p);
    float acc = 0.0f;
    acc = fma(float(w.x & 0x000Fu), xt[0],  acc);
    acc = fma(float(w.x & 0x00F0u), xt[1],  acc);
    acc = fma(float(w.x & 0x0F00u), xt[2],  acc);
    acc = fma(float(w.x & 0xF000u), xt[3],  acc);
    acc = fma(float(w.y & 0x000Fu), xt[4],  acc);
    acc = fma(float(w.y & 0x00F0u), xt[5],  acc);
    acc = fma(float(w.y & 0x0F00u), xt[6],  acc);
    acc = fma(float(w.y & 0xF000u), xt[7],  acc);
    acc = fma(float(w.z & 0x000Fu), xt[8],  acc);
    acc = fma(float(w.z & 0x00F0u), xt[9],  acc);
    acc = fma(float(w.z & 0x0F00u), xt[10], acc);
    acc = fma(float(w.z & 0xF000u), xt[11], acc);
    acc = fma(float(w.w & 0x000Fu), xt[12], acc);
    acc = fma(float(w.w & 0x00F0u), xt[13], acc);
    acc = fma(float(w.w & 0x0F00u), xt[14], acc);
    acc = fma(float(w.w & 0xF000u), xt[15], acc);
    return fma(sc, acc, bi * sx);
}

// Plain 16-element BF16 -> float4 load + sum for zero-I2F half2 SWAR Q4 dot products.
static inline float q4_q4_load16_swar(const device bfloat* x, thread float4* xv) {
    #pragma clang fp reassociate(off)
    const float4 v0 = q4_ld_bf16x4(x +  0u);
    const float4 v1 = q4_ld_bf16x4(x +  4u);
    const float4 v2 = q4_ld_bf16x4(x +  8u);
    const float4 v3 = q4_ld_bf16x4(x + 12u);
    xv[0] = v0; xv[1] = v1; xv[2] = v2; xv[3] = v3;
    float s = (v0.x + v0.y) + (v0.z + v0.w);
    s += (v1.x + v1.y) + (v1.z + v1.w);
    s += (v2.x + v2.y) + (v2.z + v2.w);
    s += (v3.x + v3.y) + (v3.z + v3.w);
    return s;
}

static inline void q4_q4_unpack16_swar(uint2 p, thread half4& q0, thread half4& q1, thread half4& q2, thread half4& q3) {
    const uint w0 = p.x, w1 = p.y;
    const half2 p04 = as_type<half2>((w0 & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p15 = as_type<half2>(((w0 >>  4u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p26 = as_type<half2>(((w0 >>  8u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p37 = as_type<half2>(((w0 >> 12u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    q0 = half4(p04.x, p15.x, p26.x, p37.x);
    q1 = half4(p04.y, p15.y, p26.y, p37.y);
    const half2 r04 = as_type<half2>((w1 & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 r15 = as_type<half2>(((w1 >>  4u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 r26 = as_type<half2>(((w1 >>  8u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 r37 = as_type<half2>(((w1 >> 12u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    q2 = half4(r04.x, r15.x, r26.x, r37.x);
    q3 = half4(r04.y, r15.y, r26.y, r37.y);
}

// Single-token zero-I2F half2 SWAR Q4 dot16: sc * dot(q, x) + bi * sx.
// Preserves exact sequential 0..15 FMA order of q4_q4_dot16 for 0-ULP MLX parity.
static inline float q4_q4_dot16_swar(uint2 p, const thread float4* xv, float2 sb, float sx) {
    half4 q0, q1, q2, q3;
    q4_q4_unpack16_swar(p, q0, q1, q2, q3);
    float acc = 0.0f;
    acc = fma(float(q0.x), xv[0].x, acc);
    acc = fma(float(q0.y), xv[0].y, acc);
    acc = fma(float(q0.z), xv[0].z, acc);
    acc = fma(float(q0.w), xv[0].w, acc);
    acc = fma(float(q1.x), xv[1].x, acc);
    acc = fma(float(q1.y), xv[1].y, acc);
    acc = fma(float(q1.z), xv[1].z, acc);
    acc = fma(float(q1.w), xv[1].w, acc);
    acc = fma(float(q2.x), xv[2].x, acc);
    acc = fma(float(q2.y), xv[2].y, acc);
    acc = fma(float(q2.z), xv[2].z, acc);
    acc = fma(float(q2.w), xv[2].w, acc);
    acc = fma(float(q3.x), xv[3].x, acc);
    acc = fma(float(q3.y), xv[3].y, acc);
    acc = fma(float(q3.z), xv[3].z, acc);
    acc = fma(float(q3.w), xv[3].w, acc);
    return fma(sb.x, acc, sb.y * sx);
}

// Paired-token zero-I2F half2 SWAR Q4 dot16 (1 weight load + 1 SWAR unpack amortized across 2 tokens).
// Preserves exact sequential 0..15 FMA order of q4_q4_dot16_x2 for 0-ULP MLX parity.
static inline void q4_q4_dot16_x2_swar(
    uint2 p,
    const thread float4* xv0, float s0,
    const thread float4* xv1, float s1,
    float2 sb,
    thread float& o0, thread float& o1
) {
    half4 q0, q1, q2, q3;
    q4_q4_unpack16_swar(p, q0, q1, q2, q3);
    const float4 f0 = float4(q0), f1 = float4(q1), f2 = float4(q2), f3 = float4(q3);
    float a0 = 0.0f, a1 = 0.0f;
    a0 = fma(f0.x, xv0[0].x, a0); a1 = fma(f0.x, xv1[0].x, a1);
    a0 = fma(f0.y, xv0[0].y, a0); a1 = fma(f0.y, xv1[0].y, a1);
    a0 = fma(f0.z, xv0[0].z, a0); a1 = fma(f0.z, xv1[0].z, a1);
    a0 = fma(f0.w, xv0[0].w, a0); a1 = fma(f0.w, xv1[0].w, a1);
    a0 = fma(f1.x, xv0[1].x, a0); a1 = fma(f1.x, xv1[1].x, a1);
    a0 = fma(f1.y, xv0[1].y, a0); a1 = fma(f1.y, xv1[1].y, a1);
    a0 = fma(f1.z, xv0[1].z, a0); a1 = fma(f1.z, xv1[1].z, a1);
    a0 = fma(f1.w, xv0[1].w, a0); a1 = fma(f1.w, xv1[1].w, a1);
    a0 = fma(f2.x, xv0[2].x, a0); a1 = fma(f2.x, xv1[2].x, a1);
    a0 = fma(f2.y, xv0[2].y, a0); a1 = fma(f2.y, xv1[2].y, a1);
    a0 = fma(f2.z, xv0[2].z, a0); a1 = fma(f2.z, xv1[2].z, a1);
    a0 = fma(f2.w, xv0[2].w, a0); a1 = fma(f2.w, xv1[2].w, a1);
    a0 = fma(f3.x, xv0[3].x, a0); a1 = fma(f3.x, xv1[3].x, a1);
    a0 = fma(f3.y, xv0[3].y, a0); a1 = fma(f3.y, xv1[3].y, a1);
    a0 = fma(f3.z, xv0[3].z, a0); a1 = fma(f3.z, xv1[3].z, a1);
    a0 = fma(f3.w, xv0[3].w, a0); a1 = fma(f3.w, xv1[3].w, a1);
    o0 += fma(sb.x, a0, sb.y * s0);
    o1 += fma(sb.x, a1, sb.y * s1);
}

// Paired-token shift-free Q4 dot16 (1 weight load amortized across 2 tokens).
static inline void q4_q4_dot16_x2(
    uint2 p,
    const thread float* xt0, float s0,
    const thread float* xt1, float s1,
    float2 sb,
    thread float& o0, thread float& o1
) {
    const float sc = sb.x, bi = sb.y;
    const ushort4 w = as_type<ushort4>(p);
    const float w00 = float(w.x & 0x000Fu), w01 = float(w.x & 0x00F0u),
                w02 = float(w.x & 0x0F00u), w03 = float(w.x & 0xF000u);
    const float w10 = float(w.y & 0x000Fu), w11 = float(w.y & 0x00F0u),
                w12 = float(w.y & 0x0F00u), w13 = float(w.y & 0xF000u);
    const float w20 = float(w.z & 0x000Fu), w21 = float(w.z & 0x00F0u),
                w22 = float(w.z & 0x0F00u), w23 = float(w.z & 0xF000u);
    const float w30 = float(w.w & 0x000Fu), w31 = float(w.w & 0x00F0u),
                w32 = float(w.w & 0x0F00u), w33 = float(w.w & 0xF000u);
    float a0 = 0.0f, a1 = 0.0f;
    a0 = fma(w00, xt0[0],  a0); a1 = fma(w00, xt1[0],  a1);
    a0 = fma(w01, xt0[1],  a0); a1 = fma(w01, xt1[1],  a1);
    a0 = fma(w02, xt0[2],  a0); a1 = fma(w02, xt1[2],  a1);
    a0 = fma(w03, xt0[3],  a0); a1 = fma(w03, xt1[3],  a1);
    a0 = fma(w10, xt0[4],  a0); a1 = fma(w10, xt1[4],  a1);
    a0 = fma(w11, xt0[5],  a0); a1 = fma(w11, xt1[5],  a1);
    a0 = fma(w12, xt0[6],  a0); a1 = fma(w12, xt1[6],  a1);
    a0 = fma(w13, xt0[7],  a0); a1 = fma(w13, xt1[7],  a1);
    a0 = fma(w20, xt0[8],  a0); a1 = fma(w20, xt1[8],  a1);
    a0 = fma(w21, xt0[9],  a0); a1 = fma(w21, xt1[9],  a1);
    a0 = fma(w22, xt0[10], a0); a1 = fma(w22, xt1[10], a1);
    a0 = fma(w23, xt0[11], a0); a1 = fma(w23, xt1[11], a1);
    a0 = fma(w30, xt0[12], a0); a1 = fma(w30, xt1[12], a1);
    a0 = fma(w31, xt0[13], a0); a1 = fma(w31, xt1[13], a1);
    a0 = fma(w32, xt0[14], a0); a1 = fma(w32, xt1[14], a1);
    a0 = fma(w33, xt0[15], a0); a1 = fma(w33, xt1[15], a1);
    o0 += fma(sc, a0, bi * s0);
    o1 += fma(sc, a1, bi * s1);
}

// Generic affine dot16 from pre-unpacked half4[4] tile (matches m1_verify_qmv.py).
static inline float q4_dot16_half4(
    const thread half4*  wf,
    const thread float4* xv,
    float sc,
    float bi,
    float xsum
) {
    float acc = dot(xv[0], float4(wf[0]));
    acc += dot(xv[1], float4(wf[1]));
    acc += dot(xv[2], float4(wf[2]));
    acc += dot(xv[3], float4(wf[3]));
    return fma(sc, acc, bi * xsum);
}

// ============================================================================
// 4. 16-Byte-Aligned @repr(C) Kernel Parameter Structs
//    Every struct uses strictly 4-byte scalar fields (uint32_t / float) padded
//    to a 16-byte multiple so Blood `@repr(C)` structs match 1:1 with zero
//    implicit padding or alignment divergence.
// ============================================================================

// Quantized / BF16 linear projection: Y[M, N] = X[M, K] @ W[N, K]^T
// Exact size: 32 bytes (align 16)
struct alignas(16) QLinearParams {
    uint32_t M;           // [0]  Batch * seq rows
    uint32_t N;           // [4]  Output features (rows of W)
    uint32_t K;           // [8]  Input features (unpacked cols of W)
    uint32_t bits;        // [12] 4, 6, 8 (affine quantized) or 16 (dense BF16)
    uint32_t group_size;  // [16] 64 or 128 (0 for dense BF16)
    uint32_t w_stride;    // [20] u32 words per row of W: (K * bits) / 32 (or K for BF16)
    uint32_t g_stride;    // [24] Scale/bias entries per row: K / group_size
    uint32_t flags;       // [28] bit0: accumulate into Y, bit1: SiLU epilogue
};
static_assert(sizeof(QLinearParams) == 32u, "QLinearParams must be 32 bytes");

// Fused up-to-4-way quantized projection sharing 1 pass over X[M, K]
// (GDN QKVZBA: 8192/4096/32/32; QSA QKVI: 8192/512/512/640; Shared GU: 512/512/0/0)
// Exact size: 48 bytes (align 16)
struct alignas(16) QLinearFused4Params {
    uint32_t M;           // [0]  Batch * seq rows
    uint32_t K;           // [4]  Input features
    uint32_t N0;          // [8]  Output rows of projection 0
    uint32_t N1;          // [12] Output rows of projection 1
    uint32_t N2;          // [16] Output rows of projection 2 (0 if unused)
    uint32_t N3;          // [20] Output rows of projection 3 (0 if unused)
    uint32_t bits;        // [24] 4, 6, or 8
    uint32_t group_size;  // [28] 64 or 128
    uint32_t w_stride;    // [32] u32 words per row of W: (K * bits) / 32
    uint32_t g_stride;    // [36] Scale/bias entries per row: K / group_size
    uint32_t n_total;     // [40] Total output rows: N0 + N1 + N2 + N3
    uint32_t flags;       // [44] bit0: split outputs vs packed, bit1: SwiGLU(0, 1)
};
static_assert(sizeof(QLinearFused4Params) == 48u, "QLinearFused4Params must be 48 bytes");

// Zinc v3_pairs pure-Q4 fused MoE (router, topk_pairs, gu_pairs, down_pairs)
// Exact size: 32 bytes (align 16)
struct alignas(16) ZincParams {
    uint32_t num_tokens;  // [0]  T (active rows)
    uint32_t hidden_size; // [4]  2048
    uint32_t inter_size;  // [8]  512 (moe_intermediate_size)
    uint32_t num_experts; // [12] 256
    uint32_t top_k;       // [16] 8
    uint32_t group_size;  // [20] 64 (switch_mlp Q4 group size)
    uint32_t num_pairs;   // [24] (num_tokens + 1) / 2
    uint32_t flags;       // [28] bits 0..4: routing/shared options, bits 5..7: packed gate/up/down
};
static_assert(sizeof(ZincParams) == 32u, "ZincParams must be 32 bytes");

// Multi-row Hyper-Connections (stream norm, down/inject, up/mix, residual write)
// Exact size: 48 bytes (align 16)
struct alignas(16) HcParams {
    uint32_t rows;        // [0]  Batch * seq rows T
    uint32_t hidden_size; // [4]  H = 2048
    uint32_t hc_count;    // [8]  HC = 4 (stream width K = HC * H = 8192)
    uint32_t hc_lowrank;  // [12] R = 256
    uint32_t bits_down;   // [16] Bit-width of down_proj / inject_proj (8, 6, or 4)
    uint32_t gs_down;     // [20] Group size of down_proj / inject_proj (64 or 128)
    uint32_t bits_up;     // [24] Bit-width of up_proj (8, 6, or 4)
    uint32_t gs_up;       // [28] Group size of up_proj (64 or 128)
    float    eps;         // [32] RMSNorm epsilon (1e-6f)
    uint32_t has_inject;  // [36] 1 for decoder layer HC, 0 for final mixer
    uint32_t has_write;   // [40] 1 if fusing pending (branch, gate) residual write
    uint32_t flags;       // [44] bit0: zero-centered norm weights (1 = 1+w)
};
static_assert(sizeof(HcParams) == 48u, "HcParams must be 48 bytes");

// Gated Delta Net decode (S=1), speculative verify (S=2..16), batched verify, & prefill prework/norm-gate
// Exact size: 48 bytes (align 16)
struct alignas(16) GdnVerifyParams {
    uint32_t batch;       // [0]  Batch size B (>= 1)
    uint32_t steps;       // [4]  Sequence steps S (1=decode, 2..16=verify, L=prefill prework)
    uint32_t hk;          // [8]  Key heads (16)
    uint32_t hv;          // [12] Value heads (32)
    uint32_t dk;          // [16] Key head dim (128)
    uint32_t dv;          // [20] Value head dim (128)
    uint32_t conv_dim;    // [24] Conv channels C = 2*HK*DK + HV*DV (8192)
    uint32_t proj_stride; // [28] Stride per token in fused proj buffer (12352)
    float    q_scale;     // [32] Query scale = 1 / sqrt(dk) (0.0883883476f)
    float    norm_eps;    // [36] Gated RMSNorm epsilon (1e-6f)
    float    l2_eps;      // [40] Q/K L2 normalization epsilon (1e-6f)
    uint32_t flags;       // [44] bit0: write conv window, bit1: write step states, bit2: SiLU gate (0=sigmoid)
};
static_assert(sizeof(GdnVerifyParams) == 48u, "GdnVerifyParams must be 48 bytes");

// OXIL WY Block-16 GDN Prefill (solve16 & scan16 with simdgroup_float8x8)
// Exact size: 32 bytes (align 16)
struct alignas(16) GdnWyParams {
    uint32_t batch;       // [0]  Batch size B
    uint32_t seq_len;     // [4]  Prefill length L
    uint32_t hk;          // [8]  Key heads (16)
    uint32_t hv;          // [12] Value heads (32)
    uint32_t head_dim;    // [16] Head dim D = DK = DV (128)
    uint32_t num_blocks;  // [20] (seq_len + 15) / 16
    uint32_t sol_stride;  // [24] Floats per block solution (544 = Q4_GDN_SOL_FLOATS)
    uint32_t flags;       // [28] bit0: has_init_state (1 = load state_in, 0 = zero init)
};
static_assert(sizeof(GdnWyParams) == 32u, "GdnWyParams must be 32 bytes");

// Qwen Sparse Attention (prep_qk + MRoPE + KV quantize + indexer score/radix + Split-K SDPA + gate)
// Exact size: 80 bytes (align 16)
struct alignas(16) QsaParams {
    uint32_t seq_len;        // [0]  Query rows L
    uint32_t past_len;       // [4]  Cached KV token count prior to this step
    uint32_t hq;             // [8]  Query heads (16)
    uint32_t hkv;            // [12] KV heads (2; GQA = hq / hkv = 8)
    uint32_t head_dim;       // [16] Attention head dim (256)
    uint32_t rot_dim;        // [20] Partial RoPE rotary dim (64)
    uint32_t idx_hq;         // [24] Indexer query heads (4)
    uint32_t idx_head_dim;   // [28] Indexer head dim (128)
    uint32_t compress_ratio; // [32] Indexer block compression ratio (4)
    uint32_t block_topk;     // [36] Selected complete blocks (512 = 2048 / 4)
    uint32_t max_blocks;     // [40] Pooled indexer blocks stride (need_blocks)
    uint32_t max_sel;        // [44] Selected token stride (block_topk * ratio + ratio - 1 = 2051)
    uint32_t kv_capacity;    // [48] Physical KV cache sequence stride (tokens per KV head)
    uint32_t n_splits;       // [52] Split-K partition count (1, 2, 8, or 16)
    uint32_t kv_mode;        // [56] 0=BF16, 4=Q4g64, 8=Q8g64, 84=K8/V4g64
    uint32_t flags;          // [60] bit0: sparse, bit1: causal, bit2: 3D mRoPE
    float    attn_scale;     // [64] 1 / sqrt(head_dim) = 0.0625f
    float    idx_divisor;    // [68] sqrt(idx_head_dim) = 11.3137085f
    float    rms_eps;        // [72] Q/K RMSNorm epsilon (1e-6f)
    float    rope_theta;     // [76] RoPE base frequency (1e7f)
};
static_assert(sizeof(QsaParams) == 80u, "QsaParams must be 80 bytes");

// Exact 0-ULP half2 SWAR unpack of 4 unsigned Q8 bytes into float4 (zero uint->float SFU stalls).
static inline float4 q4_q8_unpack_swar(uint word) {
    const half2 lo = as_type<half2>((word & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    const half2 hi = as_type<half2>(((word >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    return float4(lo.x, hi.x, lo.y, hi.y);
}

// Q8 decode reuses the weights across requests without changing the
// eight-value lane traversal or FP32 sum order of an isolated request.
// Keeps BF16 activations packed in ushort4 (-24 regs vs float4) and interleaves
// the ROWS independent token FMA chains across elements 0..7 to hide Apple7 latency.
template<uint GS_SH, uint ROWS>
static inline void q4_q8_rows4(
    const device bfloat* x, const device uint* w,
    const device bfloat* scales, const device bfloat* biases,
    uint K, ulong Kw, ulong Kg, uint out_row, uint lane, thread float4* accum
) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    for (uint k = lane * 8u; k < K; k += 256u) {
        ushort4 h0_r[ROWS], h1_r[ROWS];
        float sx[ROWS];
        #pragma unroll
        for (uint t = 0u; t < ROWS; ++t) {
            const device ushort4* xt = reinterpret_cast<const device ushort4*>(x + ulong(t) * K + k);
            const ushort4 h0 = xt[0], h1 = xt[1];
            h0_r[t] = h0;
            h1_r[t] = h1;
            const float4 v0 = as_type<float4>(uint4(h0) << 16u);
            const float4 v1 = as_type<float4>(uint4(h1) << 16u);
            float s = 0.0f;
            s += v0.x; s += v0.y; s += v0.z; s += v0.w;
            s += v1.x; s += v1.y; s += v1.z; s += v1.w;
            sx[t] = s;
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const ulong row = ulong(out_row + r);
            const ulong off = row * Kg + ulong(k >> GS_SH);
            const uint2 c = *reinterpret_cast<const device uint2*>(w + row * Kw + (k >> 2u));
            const float4 flo = q4_q8_unpack_swar(c.x);
            const float4 fhi = q4_q8_unpack_swar(c.y);
            const float sc = float(scales[off]);
            const float bi = float(biases[off]);
            float dq[ROWS] = {};
            #pragma unroll
            for (uint t = 0u; t < ROWS; ++t) {
                const float4 v0 = as_type<float4>(uint4(h0_r[t]) << 16u);
                dq[t] = fma(v0.x, flo.x, dq[t]);
                dq[t] = fma(v0.y, flo.y, dq[t]);
                dq[t] = fma(v0.z, flo.z, dq[t]);
                dq[t] = fma(v0.w, flo.w, dq[t]);
            }
            #pragma unroll
            for (uint t = 0u; t < ROWS; ++t) {
                const float4 v1 = as_type<float4>(uint4(h1_r[t]) << 16u);
                dq[t] = fma(v1.x, fhi.x, dq[t]);
                dq[t] = fma(v1.y, fhi.y, dq[t]);
                dq[t] = fma(v1.z, fhi.z, dq[t]);
                dq[t] = fma(v1.w, fhi.w, dq[t]);
            }
            #pragma unroll
            for (uint t = 0u; t < ROWS; ++t) {
                accum[t][r] += fma(sc, dq[t], sx[t] * bi);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < ROWS; ++t) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) accum[t][r] = simd_sum(accum[t][r]);
    }
}

template<uint GS_SH>
static inline void q4_q8_decode4(
    const device bfloat* x, const device uint* w,
    const device bfloat* scales, const device bfloat* biases,
    uint K, ulong Kw, ulong Kg, uint row, uint lane, uint n, thread float4* out
) {
    if (n == 1u) q4_q8_rows4<GS_SH, 1u>(x, w, scales, biases, K, Kw, Kg, row, lane, out);
    else if (n == 2u) q4_q8_rows4<GS_SH, 2u>(x, w, scales, biases, K, Kw, Kg, row, lane, out);
    else if (n == 3u) q4_q8_rows4<GS_SH, 3u>(x, w, scales, biases, K, Kw, Kg, row, lane, out);
    else q4_q8_rows4<GS_SH, 4u>(x, w, scales, biases, K, Kw, Kg, row, lane, out);
}

// Gate/up use two weight banks. Down uses two adjacent rows of one bank.
// In both cases each lane reuses its eight input values for both dot products.
template<uint ROWS, bool GU>
static inline void q4_shared_dual(
    const device bfloat* x,
    const device uint* wa, const device bfloat* sa, const device bfloat* ba,
    const device uint* wb, const device bfloat* sb, const device bfloat* bb,
    device bfloat* y, uint rows, uint K, uint N, uint lane, bool add
) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    float a[ROWS] = {}, b[ROWS] = {};
    for (uint k = lane * 8u; k < K; k += 256u) {
        const uint i = k >> 2u, j = k >> 7u;
        const uint2 pa = *reinterpret_cast<const device uint2*>(wa + i);
        const uint2 pb = *reinterpret_cast<const device uint2*>(wb + i);
        const float4 qa0 = q4_q8_unpack_swar(pa.x), qa1 = q4_q8_unpack_swar(pa.y);
        const float4 qb0 = q4_q8_unpack_swar(pb.x), qb1 = q4_q8_unpack_swar(pb.y);
        const float saj = float(sa[j]), baj = float(ba[j]);
        const float sbj = float(sb[j]), bbj = float(bb[j]);
        #pragma unroll
        for (uint t = 0u; t < ROWS; ++t) {
            if (t >= rows) continue;
            const device bfloat* xt = x + ulong(t) * K + k;
            const float4 x0 = q4_ld_bf16x4(xt);
            const float4 x1 = q4_ld_bf16x4(xt + 4u);
            float sx = 0.0f, da = 0.0f, db = 0.0f;
            sx += x0.x; da = fma(x0.x, qa0.x, da); db = fma(x0.x, qb0.x, db);
            sx += x0.y; da = fma(x0.y, qa0.y, da); db = fma(x0.y, qb0.y, db);
            sx += x0.z; da = fma(x0.z, qa0.z, da); db = fma(x0.z, qb0.z, db);
            sx += x0.w; da = fma(x0.w, qa0.w, da); db = fma(x0.w, qb0.w, db);
            sx += x1.x; da = fma(x1.x, qa1.x, da); db = fma(x1.x, qb1.x, db);
            sx += x1.y; da = fma(x1.y, qa1.y, da); db = fma(x1.y, qb1.y, db);
            sx += x1.z; da = fma(x1.z, qa1.z, da); db = fma(x1.z, qb1.z, db);
            sx += x1.w; da = fma(x1.w, qa1.w, da); db = fma(x1.w, qb1.w, db);
            a[t] += fma(saj, da, sx * baj);
            b[t] += fma(sbj, db, sx * bbj);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < ROWS; ++t) {
        if (t >= rows) continue;
        const float u = simd_sum(a[t]), v = simd_sum(b[t]);
        if (lane != 0u) continue;
        if (GU) {
            float value = float(q4_silu_bf16(bfloat(u))) * float(bfloat(v));
            if (add) value += float(y[t * N]);
            y[t * N] = bfloat(value);
        } else {
            y[t * N] = bfloat(u);
            y[t * N + 1u] = bfloat(v);
        }
    }
}

#endif // QWEN4_COMMON_H
