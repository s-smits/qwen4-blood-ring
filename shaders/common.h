#ifndef QWEN4_COMMON_H
#define QWEN4_COMMON_H

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// 1. Qwen4-35B-A3B Model & Quantization Constants
// ============================================================================

// Bit 8 of QLinear, QLinearFused4, Zinc and HC flags.
constant constexpr uint Q4_INDEPENDENT_ROWS        = 256u;
// Shared OXIL / Zinc / HC-reduce flag bits (single source of truth matching params.blood).
constant constexpr uint Q4_OX_FLAG_NORM_TOPK       = 1u << 0u;   // 1u
constant constexpr uint Q4_OX_FLAG_ADD_SHARED      = 1u << 1u;   // 2u
constant constexpr uint Q4_OX_FLAG_SHARED_PREGATED = 1u << 3u;   // 8u
constant constexpr uint Q4_OX_FLAG_GU_PACKED       = 1u << 9u;   // 512u
constant constexpr uint Q4_OX_FLAG_DN_PACKED       = 1u << 10u;  // 1024u
constant constexpr uint Q4_OX_FLAG_XPANEL          = 1u << 11u;  // 2048u
constant constexpr uint Q4_OX_FLAG_ANE_S32_OUT     = 1u << 13u;  // 8192u
constant constexpr uint Q4_HIDDEN_SIZE      = 2048u;
constant constexpr uint Q4_HC_COUNT         = 4u;
constant constexpr uint Q4_STREAM_WIDTH     = 8192u;
constant constexpr uint Q4_HC_LOWRANK       = 256u;

#ifndef Q4_GDN_HK
#define Q4_GDN_HK 16u
#endif
#ifndef Q4_GDN_HV
#define Q4_GDN_HV 32u
#endif
constant constexpr uint Q4_GDN_DK           = 128u;
constant constexpr uint Q4_GDN_DV           = 128u;
constant constexpr uint Q4_GDN_CONV_K       = 4u;
constant constexpr uint Q4_GDN_QKV_DIM      = (2u * Q4_GDN_HK * Q4_GDN_DK + Q4_GDN_HV * Q4_GDN_DV);
constant constexpr uint Q4_GDN_Z_DIM        = (Q4_GDN_HV * Q4_GDN_DV);
constant constexpr uint Q4_GDN_TOTAL_PROJ   = (Q4_GDN_QKV_DIM + Q4_GDN_Z_DIM + 2u * Q4_GDN_HV);
constant constexpr uint Q4_GDN_SOL_FLOATS   = 544u;

constant constexpr uint Q4_QSA_HQ           = 16u;
constant constexpr uint Q4_QSA_HKV          = 2u;
constant constexpr uint Q4_QSA_D            = 256u;
constant constexpr uint Q4_QSA_GQA          = 8u;
constant constexpr uint Q4_QSA_ROT          = 64u;
constant constexpr uint Q4_QSA_IDX_HQ       = 4u;
constant constexpr uint Q4_QSA_IDX_D        = 128u;
constant constexpr uint Q4_QSA_IDX_RATIO    = 4u;
constant constexpr uint Q4_QSA_IDX_TOPK     = 512u;

constant constexpr uint Q4_MOE_EXPERTS      = 256u;
constant constexpr uint Q4_MOE_TOPK         = 8u;
constant constexpr uint Q4_MOE_INTER        = 512u;

constant constexpr float Q4_RMS_EPS         = 1e-6f;
constant constexpr float Q4_LOG2E           = 1.4426950408889634f;

// KV cache quantization modes
constant constexpr uint Q4_KV_MODE_BF16     = 0u;
constant constexpr uint Q4_KV_MODE_Q84      = 84u;

// ============================================================================
// 2. BF16 Load/Store/Rounding & Activations
// ============================================================================

static inline float q4_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

static inline float4 q4_u16x4_to_f4(ushort4 h) {
    return as_type<float4>(uint4(h) << 16u);
}

// Fast 64-bit coalesced load of 4 BF16 values into float4 (caller guarantees 8B alignment).
static inline float4 q4_ld_bf16x4(const device bfloat* p) {
    return q4_u16x4_to_f4(*reinterpret_cast<const device ushort4*>(p));
}

// Fast 64-bit coalesced store of float4 into 4 BF16 values (caller guarantees 8B alignment).
static inline void q4_st_bf16x4(device bfloat* p, float4 v) {
    *reinterpret_cast<device bfloat4*>(p) = bfloat4(v);
}

static inline void q4_uint4_to_f32x2(uint4 raw, thread float4& lo, thread float4& hi) {
    lo = q4_u16x4_to_f4(as_type<ushort4>(raw.xy));
    hi = q4_u16x4_to_f4(as_type<ushort4>(raw.zw));
}

static inline void q4_ld_bf16x8(const device bfloat* p, thread float4& lo, thread float4& hi) {
    q4_uint4_to_f32x2(*reinterpret_cast<const device uint4*>(p), lo, hi);
}

static inline uint4 q4_pack_bf16x8(float4 lo, float4 hi) {
    return uint4(as_type<uint2>(bfloat4(lo)), as_type<uint2>(bfloat4(hi)));
}

static inline void q4_st_bf16x8(device bfloat* p, float4 lo, float4 hi) {
    *reinterpret_cast<device uint4*>(p) = q4_pack_bf16x8(lo, hi);
}

// Force exact IEEE-754 RNE BF16 round-trip without fast-math fpext(fptrunc(x)) elision.
static inline float q4_round_bf16(float x) {
    return q4_bf16_to_f32(as_type<ushort>(bfloat(x)));
}

static inline float4 q4_round_bf16x4(float4 v) {
    return q4_u16x4_to_f4(as_type<ushort4>(bfloat4(v)));
}

static inline float q4_sum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

static inline half4 q4_clamp_h4(float4 v) {
    return half4(clamp(v, -65504.0f, 65504.0f));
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

static inline bfloat q4_bf16_swiglu(float g, float u) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const float gr = float(bfloat(g));
    const float ur = float(bfloat(u));
    return bfloat((gr * precise::divide(1.0f, 1.0f + precise::exp(-gr))) * ur);
}

// Fast-math sigmoid for bandwidth-bound epilogues where fast::exp suffices.
static inline float q4_sigmoid_fast(float x) {
    return 1.0f / (1.0f + fast::exp(-x));
}

// ============================================================================
// 3. Exact MLX Little-Endian Affine Dequantization & Dot Helpers
// ============================================================================

// Exact 0-ULP half2 SWAR unpack of 4 unsigned Q8 bytes into half4 / float4 (zero SFU I2F stalls).
static inline half4 q4_q8_unpack4_h4(uint word) {
    const half2 lo = as_type<half2>((word & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    const half2 hi = as_type<half2>(((word >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    return half4(lo.x, hi.x, lo.y, hi.y);
}

// Exact 0-ULP centered Q8 SWAR unpack: q_c = q - 128 in [-128, +127] (0 extra ALU vs unsigned unpack).
static inline half4 q4_q8_unpack4_centered_h4(uint word) {
    const half2 lo = as_type<half2>((word & 0x00FF00FFu) | 0x64006400u) - 1152.0h;
    const half2 hi = as_type<half2>(((word >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1152.0h;
    return half4(lo.x, hi.x, lo.y, hi.y);
}

static inline float4 q4_q8_unpack_swar(uint word) {
    return float4(q4_q8_unpack4_h4(word));
}

// Fast 4-element Q8 dequant helper (used by Zinc shared-expert router gate).
static inline float4 q4_dequant_q8_x4(uint32_t w, float sc, float bi) {
    return fma(float4(as_type<uchar4>(w)), sc, bi);
}

// Each routed projection can independently retain BF16 scales/biases or
// use the lossless two-plane encoding from scripts/pack_affine24.py.
constant constexpr uint Q4_GATE = 32u, Q4_UP = 64u, Q4_DOWN = 128u;
constant constexpr uint Q4_GU_PACKED_BLK_BYTES = 4480u;      // 2 rows x (1024 Wg + 1024 Wu + 96 Sg/Bg + 96 Su/Bu) = 35 x 128 B
constant constexpr uint Q4_DN_PACKED_BLK_BYTES = 4480u;      // 16 rows x (256 Wd + 16 Sd + 8 Bd) = 35 x 128 B
constant constexpr ulong Q4_GU_PACKED_EXP_BYTES = 1146880ul; // 256 x 4480 B = 70 x 16 KiB
constant constexpr ulong Q4_DN_PACKED_EXP_BYTES = 573440ul;  // 128 x 4480 B = 35 x 16 KiB

static inline bool q4_packed(uint flags, uint projection) {
#ifdef Q4_EXPERT_MASK
    return (Q4_EXPERT_MASK & projection) != 0u;
#else
    return (flags & projection) != 0u;
#endif
}

static inline bool q4_gu_packed(uint flags) {
#ifdef Q4_EXPERT_MASK
    return (Q4_EXPERT_MASK & Q4_OX_FLAG_GU_PACKED) != 0u;
#else
    return (flags & Q4_OX_FLAG_GU_PACKED) != 0u;
#endif
}

static inline bool q4_dn_packed(uint flags) {
#ifdef Q4_EXPERT_MASK
    return (Q4_EXPERT_MASK & Q4_OX_FLAG_DN_PACKED) != 0u;
#else
    return (flags & Q4_OX_FLAG_DN_PACKED) != 0u;
#endif
}

static inline float2 q4_decode_affine24(uint code, uint lo) {
    const uint scale = (code & 0x8000u) | (0x3a80u + (code & 0x3ffu));
    const uint bias  = ((code & 0x4000u) << 1u) | (0x3400u + ((code >> 2u) & 0xf00u) + lo);
    return as_type<float2>(uint2(scale << 16u, bias << 16u));
}

struct Q4Affine {
    const device bfloat *s;
    const device bfloat *b;
    bool packed;

    inline uint load_pair(ulong i) const thread {
        if (!packed) {
            return uint(as_type<ushort>(s[i])) | (uint(as_type<ushort>(b[i])) << 16u);
        }
        const uint code = reinterpret_cast<const device ushort*>(s)[i];
        const uint lo = reinterpret_cast<const device uchar*>(b)[i];
        const uint scale = (code & 0x8000u) | (0x3a80u + (code & 0x3ffu));
        const uint bias = ((code & 0x4000u) << 1u) | (0x3400u + ((code >> 2u) & 0xf00u) + lo);
        return scale | (bias << 16u);
    }

    inline float2 load(ulong i) const thread {
        const uint p = load_pair(i);
        return as_type<float2>(uint2(p << 16u, p & 0xFFFF0000u));
    }
};

// Plain 16-element 128-bit BF16 -> float4 load + left-associative sum for zero-I2F half2 SWAR Q4 dots.
static inline float q4_q4_load16_swar(const device bfloat* x, thread float4* xv) {
    #pragma clang fp reassociate(off)
    q4_ld_bf16x8(x + 0u, xv[0], xv[1]);
    q4_ld_bf16x8(x + 8u, xv[2], xv[3]);
    float s = (xv[0].x + xv[0].y) + (xv[0].z + xv[0].w);
    s += (xv[1].x + xv[1].y) + (xv[1].z + xv[1].w);
    s += (xv[2].x + xv[2].y) + (xv[2].z + xv[2].w);
    s += (xv[3].x + xv[3].y) + (xv[3].z + xv[3].w);
    return s;
}

// 1-shift zero-I2F Apple7 half2 SWAR unpack of 8 Q4 nibbles into 2 half4 vectors (0-ULP exact).
// Uses `fma((w & 0x00F000F0u) | 0x64006400u, 0.0625h, -64.0h)` to eliminate 2 integer shifts per word.
static inline void q4_q4_unpack8_swar(uint w, thread half4& q0, thread half4& q1) {
    const uint w8 = w >> 8u;
    const half2 p04 = as_type<half2>((w  & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p15 = fma(as_type<half2>((w  & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h);
    const half2 p26 = as_type<half2>((w8 & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p37 = fma(as_type<half2>((w8 & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h);
    q0 = half4(p04.x, p15.x, p26.x, p37.x);
    q1 = half4(p04.y, p15.y, p26.y, p37.y);
}

static inline void q4_q4_unpack16_swar(uint2 p, thread half4& q0, thread half4& q1, thread half4& q2, thread half4& q3) {
    q4_q4_unpack8_swar(p.x, q0, q1);
    q4_q4_unpack8_swar(p.y, q2, q3);
}

// Zero-I2F half4 SWAR unpack of 16 packed Q6 weights (3 uint32 words, 0-ULP exact).
static inline void q4_q6_unpack16_h4(
    uint w0, uint w1, uint w2,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
) {
    const ushort s0 = ushort(w0), s1 = ushort(w0 >> 16u);
    const ushort s2 = ushort(w1), s3 = ushort(w1 >> 16u);
    const ushort s4 = ushort(w2), s5 = ushort(w2 >> 16u);
    const ushort4 u0 = ushort4(s0, s0 >> 6u, (s0 >> 12u) | (s1 << 4u), s1 >> 2u) & 63u;
    const ushort4 u1 = ushort4(s1 >> 8u, (s1 >> 14u) | (s2 << 2u), s2 >> 4u, s2 >> 10u) & 63u;
    const ushort4 u2 = ushort4(s3, s3 >> 6u, (s3 >> 12u) | (s4 << 4u), s4 >> 2u) & 63u;
    const ushort4 u3 = ushort4(s4 >> 8u, (s4 >> 14u) | (s5 << 2u), s5 >> 4u, s5 >> 10u) & 63u;
    o0 = as_type<half4>(u0 | 0x6400u) - 1024.0h;
    o1 = as_type<half4>(u1 | 0x6400u) - 1024.0h;
    o2 = as_type<half4>(u2 | 0x6400u) - 1024.0h;
    o3 = as_type<half4>(u3 | 0x6400u) - 1024.0h;
}

// Single-token zero-I2F half2 SWAR Q4 dot16: sc * dot(q, x) + bi * sx.
// Preserves exact sequential 0..15 FMA order for 0-ULP MLX parity.
static inline float q4_q4_dot16_swar(uint2 p, const thread float4* xv, float2 sb, float sx) {
    half4 q[4];
    q4_q4_unpack16_swar(p, q[0], q[1], q[2], q[3]);
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc = fma(float(q[i].x), xv[i].x, acc);
        acc = fma(float(q[i].y), xv[i].y, acc);
        acc = fma(float(q[i].z), xv[i].z, acc);
        acc = fma(float(q[i].w), xv[i].w, acc);
    }
    return fma(sb.x, acc, sb.y * sx);
}

// Paired-token zero-I2F half2 SWAR Q4 dot16 (1 weight load + 1 SWAR unpack amortized across 2 tokens).
// Preserves exact sequential 0..15 FMA order for 0-ULP MLX parity.
static inline void q4_q4_dot16_x2_swar(
    uint2 p,
    const thread float4* xv0, float s0,
    const thread float4* xv1, float s1,
    float2 sb,
    thread float& o0, thread float& o1
) {
    half4 q[4];
    q4_q4_unpack16_swar(p, q[0], q[1], q[2], q[3]);
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float4 f = float4(q[i]);
        a0 = fma(f.x, xv0[i].x, a0);
        a1 = fma(f.x, xv1[i].x, a1);
        a0 = fma(f.y, xv0[i].y, a0);
        a1 = fma(f.y, xv1[i].y, a1);
        a0 = fma(f.z, xv0[i].z, a0);
        a1 = fma(f.z, xv1[i].z, a1);
        a0 = fma(f.w, xv0[i].w, a0);
        a1 = fma(f.w, xv1[i].w, a1);
    }
    o0 += fma(sb.x, a0, sb.y * s0);
    o1 += fma(sb.x, a1, sb.y * s1);
}

// ============================================================================
// 4. 16-Byte-Aligned @repr(C) Kernel Parameter Structs
// ============================================================================

struct alignas(16) QLinearParams {
    uint32_t M, N, K, bits, group_size, w_stride, g_stride, flags;
};
static_assert(sizeof(QLinearParams) == 32u, "QLinearParams must be 32 bytes");

struct alignas(16) QLinearFused4Params {
    uint32_t M, K, N0, N1, N2, N3, bits, group_size, w_stride, g_stride, n_total, flags;
};
static_assert(sizeof(QLinearFused4Params) == 48u, "QLinearFused4Params must be 48 bytes");

struct alignas(16) ZincParams {
    uint32_t num_tokens, hidden_size, inter_size, num_experts, top_k, group_size, num_pairs, flags;
};
static_assert(sizeof(ZincParams) == 32u, "ZincParams must be 32 bytes");

// Zinc flags bit 15 enables [lo, hi). Bits 16..23 hold lo, 24..31 hold hi-1.
static inline uint2 q4_expert_range(uint flags) {
    return (flags & 0x8000u) ? uint2((flags >> 16u) & 255u, (flags >> 24u) + 1u)
                             : uint2(0u, Q4_MOE_EXPERTS);
}
static inline bool q4_owns(uint2 range, uint e) {
    return e >= range.x && e < range.y;
}
static inline void q4_load_part(const device bfloat* p, float score, thread float4& a, thread float4& b) {
    if (score == 0.0f) { a = float4(0.0f); b = float4(0.0f); return; }
    q4_ld_bf16x8(p, a, b);
}

// Exact MLX BF16 softmax + top-8 selection (register-only, 1 simdgroup over 256 logits).
static inline void q4_exact_topk8(
    const device bfloat* row_logits, uint lane, thread uint* sel_i, thread float* sel_p
) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    float ld[2][4];
    bool fin[2][4];
    bool lane_any_fin = false;
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
        const ushort4 raw = *reinterpret_cast<const device ushort4*>(row_logits + (s * 32u + lane) * 4u);
        const float4 v = q4_u16x4_to_f4(raw);
        ld[s][0] = v.x; ld[s][1] = v.y; ld[s][2] = v.z; ld[s][3] = v.w;
        fin[s][0] = (raw.x & 0x7F80u) != 0x7F80u;
        fin[s][1] = (raw.y & 0x7F80u) != 0x7F80u;
        fin[s][2] = (raw.z & 0x7F80u) != 0x7F80u;
        fin[s][3] = (raw.w & 0x7F80u) != 0x7F80u;
        lane_any_fin = lane_any_fin || fin[s][0] || fin[s][1] || fin[s][2] || fin[s][3];
    }
    if (!simd_any(lane_any_fin)) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) { sel_p[j] = 0.0f; sel_i[j] = Q4_MOE_EXPERTS; }
        return;
    }
    float lane_max = -INFINITY;
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
        float m = -numeric_limits<float>::max();
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) if (fin[s][i] && m < ld[s][i]) m = ld[s][i];
        m = simd_max(m);
        lane_max = (lane == s) ? m : lane_max;
    }
    const float maxval = simd_max(lane_max);

    float lane_sum = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
        float n = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float e = fin[s][i] ? fast::exp(ld[s][i] - maxval) : 0.0f;
            ld[s][i] = e;
            n += e;
        }
        n = simd_sum(n);
        lane_sum = (lane == s) ? n : lane_sum;
    }
    const float sum_all = simd_sum(lane_sum);
    const float normalizer = (sum_all > 0.0f) ? precise::divide(1.0f, sum_all) : 0.0f;

    uint key[8];
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s)
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint expert = (s * 32u + lane) * 4u + i;
            const float val = fin[s][i] ? float(bfloat(ld[s][i] * normalizer)) : 0.0f;
            const uint bits = as_type<uint>(val);
            key[s * 4u + i] = (!fin[s][i] || ((bits & 0x7fffffffu) > 0x7f800000u)) ? 0u : ((((bits >> 16u) + 1u) << 16u) | expert);
        }

    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint best = 0u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) best = max(best, key[k]);
        const uint sel = simd_max(best);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) key[k] = (key[k] == sel) ? 0u : key[k];
        sel_p[j] = (sel == 0u) ? 0.0f : as_type<float>(((sel >> 16u) - 1u) << 16u);
        sel_i[j] = (sel == 0u) ? Q4_MOE_EXPERTS : (sel & 0xffffu);
    }
}

struct alignas(16) GdnVerifyParams {
    uint32_t batch, steps, hk, hv, dk, dv, conv_dim, proj_stride;
    float    q_scale, norm_eps, l2_eps;
    uint32_t flags;
};
static_assert(sizeof(GdnVerifyParams) == 48u, "GdnVerifyParams must be 48 bytes");

struct alignas(16) GdnWyParams {
    uint32_t batch, seq_len, hk, hv, head_dim, num_blocks, sol_stride, flags;
};
static_assert(sizeof(GdnWyParams) == 32u, "GdnWyParams must be 32 bytes");

struct alignas(16) QsaParams {
    uint32_t seq_len, past_len, hq, hkv, head_dim, rot_dim, idx_hq, idx_head_dim;
    uint32_t compress_ratio, block_topk, max_blocks, max_sel, kv_capacity, n_splits, kv_mode, flags;
    float    attn_scale, idx_divisor, rms_eps, rope_theta;
};
static_assert(sizeof(QsaParams) == 80u, "QsaParams must be 80 bytes");

// ============================================================================
// 5. Shared Centered-Q8 MMA, OXIL 8-Expert Reduce & Q8 Multi-Row Primitives
// ============================================================================

static inline void q4_mma_h2(half2 w, const threadgroup half* xp, uint ld, thread simdgroup_float8x8& acc) {
    simdgroup_half8x8 wf, xf;
    wf.thread_elements()[0] = w.x; wf.thread_elements()[1] = w.y;
    simdgroup_load(xf, xp, ld, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(acc, wf, xf, acc);
}

static inline void q4_mma_h2_tm2(
    half2 w, const threadgroup half* xp, uint ld, thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1
) {
    simdgroup_half8x8 wf, x0, x1;
    wf.thread_elements()[0] = w.x; wf.thread_elements()[1] = w.y;
    simdgroup_load(x0, xp,            ld, ulong2(0, 0), true);
    simdgroup_load(x1, xp + 8u * ld,  ld, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(a0, wf, x0, a0);
    simdgroup_multiply_accumulate(a1, wf, x1, a1);
}

static inline void q4_mma_q8c_u4_c1(
    uint4 pw, const threadgroup half* Xs, uint ld, uint xoff, thread simdgroup_float8x8& acc
) {
    half4 h0 = q4_q8_unpack4_centered_h4(pw.x), h1 = q4_q8_unpack4_centered_h4(pw.y);
    q4_mma_h2(h0.xy, Xs + xoff + 0u,  ld, acc); q4_mma_h2(h0.zw, Xs + xoff + 8u,  ld, acc);
    q4_mma_h2(h1.xy, Xs + xoff + 16u, ld, acc); q4_mma_h2(h1.zw, Xs + xoff + 24u, ld, acc);
    h0 = q4_q8_unpack4_centered_h4(pw.z); h1 = q4_q8_unpack4_centered_h4(pw.w);
    q4_mma_h2(h0.xy, Xs + xoff + 32u, ld, acc); q4_mma_h2(h0.zw, Xs + xoff + 40u, ld, acc);
    q4_mma_h2(h1.xy, Xs + xoff + 48u, ld, acc); q4_mma_h2(h1.zw, Xs + xoff + 56u, ld, acc);
}

static inline void q4_u4_to_eo_h4(uint4 raw, thread half4& he, thread half4& ho) {
    he = q4_clamp_h4(as_type<float4>(raw << 16u));
    ho = q4_clamp_h4(as_type<float4>(raw & 0xFFFF0000u));
}

static inline void q4_mma_q8c_eo_c1(
    uint4 w, const threadgroup half* Xs, uint ld, uint xoff, thread simdgroup_float8x8& acc
) {
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint u = w[i];
        q4_mma_h2(as_type<half2>((u & 0x00FF00FFu) | 0x64006400u) - 1152.0h,         Xs + xoff + i * 16u,      ld, acc);
        q4_mma_h2(as_type<half2>(((u >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1152.0h, Xs + xoff + i * 16u + 8u, ld, acc);
    }
}

static inline void q4_mma_q8c_eo_c2(
    uint4 w, const threadgroup half* Xs, uint ld, uint xoff,
    thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1
) {
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint u = w[i];
        q4_mma_h2_tm2(as_type<half2>((u & 0x00FF00FFu) | 0x64006400u) - 1152.0h,         Xs + xoff + i * 16u,      ld, a0, a1);
        q4_mma_h2_tm2(as_type<half2>(((u >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1152.0h, Xs + xoff + i * 16u + 8u, ld, a0, a1);
    }
}

// 0-ULP 8-expert pair-streaming weighted reduction + optional ANE S32 / shared-expert add.
// Shared between qwen4_oxil_reduce_bf16, qwen4_hc_oxil_norm, and qwen4_hc_write.
static inline void q4_oxil_br8(
    const device bfloat* dp_row, const device float* sc, const device bfloat* shared_y_base,
    const device float* shgate, uint row, ulong k8, uint ox_flags, thread float4& lo, thread float4& hi
) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    float4 a0, b0, a1, b1;
    q4_load_part(dp_row + 0ul * Q4_HIDDEN_SIZE + k8, sc[0], a0, b0);
    q4_load_part(dp_row + 1ul * Q4_HIDDEN_SIZE + k8, sc[1], a1, b1);
    lo = a0 * sc[0] + a1 * sc[1]; hi = b0 * sc[0] + b1 * sc[1];
    #pragma unroll
    for (uint e = 2u; e < 8u; e += 2u) {
        q4_load_part(dp_row + ulong(e)      * Q4_HIDDEN_SIZE + k8, sc[e],      a0, b0);
        q4_load_part(dp_row + ulong(e + 1u) * Q4_HIDDEN_SIZE + k8, sc[e + 1u], a1, b1);
        lo += (a0 * sc[e] + a1 * sc[e + 1u]);
        hi += (b0 * sc[e] + b1 * sc[e + 1u]);
    }
    if ((ox_flags & Q4_OX_FLAG_ANE_S32_OUT) != 0u) {
        const device half* ane_s32 = reinterpret_cast<const device half*>(shared_y_base);
        lo = q4_round_bf16x4(lo) + q4_round_bf16x4(float4(
            float(ane_s32[(k8 + 0ul) * 32ul + row]), float(ane_s32[(k8 + 1ul) * 32ul + row]),
            float(ane_s32[(k8 + 2ul) * 32ul + row]), float(ane_s32[(k8 + 3ul) * 32ul + row])));
        hi = q4_round_bf16x4(hi) + q4_round_bf16x4(float4(
            float(ane_s32[(k8 + 4ul) * 32ul + row]), float(ane_s32[(k8 + 5ul) * 32ul + row]),
            float(ane_s32[(k8 + 6ul) * 32ul + row]), float(ane_s32[(k8 + 7ul) * 32ul + row])));
    } else if ((ox_flags & Q4_OX_FLAG_ADD_SHARED) != 0u) {
        float4 sy0, sy1;
        q4_ld_bf16x8(shared_y_base + ulong(row) * Q4_HIDDEN_SIZE + k8, sy0, sy1);
        if ((ox_flags & Q4_OX_FLAG_SHARED_PREGATED) != 0u) { lo += sy0; hi += sy1; }
        else { const float g = shgate[row]; lo = fma(g, sy0, lo); hi = fma(g, sy1, hi); }
    }
    lo = q4_round_bf16x4(lo); hi = q4_round_bf16x4(hi);
}

// Q8 decode reuses weights across requests without changing the eight-value lane
// traversal or FP32 sum order of an isolated request. Keeps BF16 activations packed
// in ushort4 (-24 regs vs float4) and interleaves ROWS independent FMA chains.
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
            const uint4 xq = *reinterpret_cast<const device uint4*>(x + ulong(t) * K + k);
            const ushort4 h0 = as_type<ushort4>(xq.xy), h1 = as_type<ushort4>(xq.zw);
            h0_r[t] = h0;
            h1_r[t] = h1;
            const float4 v0 = q4_u16x4_to_f4(h0), v1 = q4_u16x4_to_f4(h1);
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
            const float sc = float(scales[off]), bi = float(biases[off]);
            const float4 flo = q4_q8_unpack_swar(c.x);
            const float4 fhi = q4_q8_unpack_swar(c.y);
            float dq[ROWS] = {};
            #pragma unroll
            for (uint t = 0u; t < ROWS; ++t) {
                const float4 v0 = q4_u16x4_to_f4(h0_r[t]);
                dq[t] = fma(v0.x, flo.x, dq[t]);
                dq[t] = fma(v0.y, flo.y, dq[t]);
                dq[t] = fma(v0.z, flo.z, dq[t]);
                dq[t] = fma(v0.w, flo.w, dq[t]);
            }
            #pragma unroll
            for (uint t = 0u; t < ROWS; ++t) {
                const float4 v1 = q4_u16x4_to_f4(h1_r[t]);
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

// Gate/up use two weight banks; down uses two adjacent rows of one bank.
// Each lane reuses its eight input values for both dot products.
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
        const float saj = float(sa[j]), baj = float(ba[j]);
        const float sbj = float(sb[j]), bbj = float(bb[j]);
        const float4 qa[2] = { q4_q8_unpack_swar(pa.x), q4_q8_unpack_swar(pa.y) };
        const float4 qb[2] = { q4_q8_unpack_swar(pb.x), q4_q8_unpack_swar(pb.y) };
        #pragma unroll
        for (uint t = 0u; t < ROWS; ++t) {
            if (t >= rows) continue;
            float4 x2[2];
            q4_ld_bf16x8(x + ulong(t) * K + k, x2[0], x2[1]);
            float sx = 0.0f, da = 0.0f, db = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                const float4 xv = x2[h];
                sx += xv.x;
                da = fma(xv.x, qa[h].x, da);
                db = fma(xv.x, qb[h].x, db);
                sx += xv.y;
                da = fma(xv.y, qa[h].y, da);
                db = fma(xv.y, qb[h].y, db);
                sx += xv.z;
                da = fma(xv.z, qa[h].z, da);
                db = fma(xv.z, qb[h].z, db);
                sx += xv.w;
                da = fma(xv.w, qa[h].w, da);
                db = fma(xv.w, qb[h].w, db);
            }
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
