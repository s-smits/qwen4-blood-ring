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

static inline float q4_bf16_to_f32(bfloat x) {
    return float(x);
}

static inline bfloat q4_f32_to_bf16(float x) {
    return bfloat(x);
}

static inline float q4_bf16_bits_to_f32(uint16_t bits) {
    return as_type<float>(uint(bits) << 16u);
}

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

// Numerically stable sigmoid matching MLX's Sigmoid functor (overflow-free for all finite x).
static inline float q4_sigmoid(float x) {
    const float y = 1.0f / (1.0f + precise::exp(abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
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

// Numerically stable SiLU: x * sigmoid(x).
static inline float q4_silu(float x) {
    return x * q4_sigmoid(x);
}

// Accurate log1p(x) for x >= 0 matching MLX's LogAddExp / GDN softplus path.
static inline float q4_log1p(float x) {
    const float xp1 = 1.0f + x;
    if (xp1 == numeric_limits<float>::max()) {
        return numeric_limits<float>::max();
    }
    if (xp1 == 1.0f) {
        return x;
    }
    return x * (precise::log(xp1) / (xp1 - 1.0f));
}

// Numerically stable softplus: log(1 + exp(x)) = max(x, 0) + log1p(exp(-|x|)).
static inline float q4_softplus(float x) {
    const float pos = max(x, 0.0f);
    const float neg_abs = -abs(x);
    return pos + q4_log1p(precise::exp(neg_abs));
}

// BF16-rounded softplus matching MLX's BF16 nn.softplus for 0-ULP GDN gate parity.
static inline bfloat q4_softplus_bf16(bfloat x) {
    const float fx = float(x);
    const float neg_abs = -abs(fx);
    const float pos = max(fx, 0.0f);
    const bfloat exp_term = bfloat(precise::exp(neg_abs));
    const bfloat log_term = bfloat(q4_log1p(float(exp_term)));
    return bfloat(pos + float(log_term));
}

// Simdgroup reductions (wrappers around Metal 3.1 builtins + butterfly / TG helpers).
static inline float q4_simd_sum(float v) {
    return simd_sum(v);
}

static inline uint q4_simd_sum_u32(uint v) {
    return simd_sum(v);
}

static inline float q4_simd_max(float v) {
    return simd_max(v);
}

static inline uint q4_simd_max_u32(uint v) {
    return simd_max(v);
}

// Deterministic 5-stage XOR butterfly sum matching MLX's BF16 L2-norm lane reduction.
static inline float q4_simd_sum_butterfly(float v) {
    v += simd_shuffle_xor(v, ushort(16u));
    v += simd_shuffle_xor(v, ushort(8u));
    v += simd_shuffle_xor(v, ushort(4u));
    v += simd_shuffle_xor(v, ushort(2u));
    v += simd_shuffle_xor(v, ushort(1u));
    return v;
}

// Threadgroup-wide FP32 sum broadcast to all threads (scratch must hold >= num_sg floats, num_sg <= 32).
static inline float q4_tg_sum(
    float v,
    threadgroup float* scratch,
    uint sg,
    uint lane,
    uint num_sg
) {
    v = simd_sum(v);
    if (lane == 0u) {
        scratch[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float lv = (lane < num_sg) ? scratch[lane] : 0.0f;
        const float tot = simd_sum(lv);
        if (lane == 0u) {
            scratch[0] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

// Threadgroup-wide FP32 max broadcast to all threads (scratch must hold >= num_sg floats, num_sg <= 32).
static inline float q4_tg_max(
    float v,
    threadgroup float* scratch,
    uint sg,
    uint lane,
    uint num_sg
) {
    v = simd_max(v);
    if (lane == 0u) {
        scratch[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float lv = (lane < num_sg) ? scratch[lane] : -INFINITY;
        const float mx = simd_max(lv);
        if (lane == 0u) {
            scratch[0] = mx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

// ============================================================================
// 3. Exact MLX Little-Endian Affine Dequantization Helpers
//    All 4 GPU checkpoint formats:
//      (bits=4, gs=64), (bits=6, gs=64), (bits=8, gs=64), (bits=8, gs=128)
//    Formula: w = q * scale + bias, BF16 scales/biases, u32 little-endian pack.
// ============================================================================

static inline uint q4_packed_words_per_row(uint K, uint bits) {
    return (K * bits) >> 5u;
}

static inline uint q4_groups_per_row(uint K, uint group_size) {
    return K / group_size;
}

// ---- 3a. Raw 16-element unpack into half4[4] (bit-exact with m1_verify_qmv.py) ----
// Integers in [0, 15], [0, 63], and [0, 255] are exact in IEEE 754 binary16 (half).

// 4-bit: 16 elements = 2 u32 words (64 bits).
static inline void q4_unpack_q4_words_half4(
    uint32_t w0, uint32_t w1,
    thread half4* o
) {
    o[0] = half4(
        half((w0 >>  0u) & 0xFu),
        half((w0 >>  4u) & 0xFu),
        half((w0 >>  8u) & 0xFu),
        half((w0 >> 12u) & 0xFu)
    );
    o[1] = half4(
        half((w0 >> 16u) & 0xFu),
        half((w0 >> 20u) & 0xFu),
        half((w0 >> 24u) & 0xFu),
        half((w0 >> 28u) & 0xFu)
    );
    o[2] = half4(
        half((w1 >>  0u) & 0xFu),
        half((w1 >>  4u) & 0xFu),
        half((w1 >>  8u) & 0xFu),
        half((w1 >> 12u) & 0xFu)
    );
    o[3] = half4(
        half((w1 >> 16u) & 0xFu),
        half((w1 >> 20u) & 0xFu),
        half((w1 >> 24u) & 0xFu),
        half((w1 >> 28u) & 0xFu)
    );
}

static inline void q4_unpack_q4_x16_half4(const device uint32_t* w, thread half4* o) {
    q4_unpack_q4_words_half4(w[0], w[1], o);
}

// 6-bit: 16 elements = 3 u32 words (96 bits).
// Bit layout verified bit-for-bit against m1_verify_qmv.py & MLX quantized.h:
//   v=0..4  : w0 bits [0..5], [6..11], [12..17], [18..23], [24..29]
//   v=5     : (w0 >> 30) | (w1 << 2)   [straddles w0/w1]
//   v=6..9  : w1 bits [4..9], [10..15], [16..21], [22..27]
//   v=10    : (w1 >> 28) | (w2 << 4)   [straddles w1/w2]
//   v=11..15: w2 bits [2..7], [8..13], [14..19], [20..25], [26..31]
static inline void q4_unpack_q6_words_half4(
    uint32_t w0, uint32_t w1, uint32_t w2,
    thread half4* o
) {
    o[0] = half4(
        half((w0 >>  0u) & 0x3Fu),
        half((w0 >>  6u) & 0x3Fu),
        half((w0 >> 12u) & 0x3Fu),
        half((w0 >> 18u) & 0x3Fu)
    );
    o[1] = half4(
        half((w0 >> 24u) & 0x3Fu),
        half(((w0 >> 30u) | (w1 << 2u)) & 0x3Fu),
        half((w1 >>  4u) & 0x3Fu),
        half((w1 >> 10u) & 0x3Fu)
    );
    o[2] = half4(
        half((w1 >> 16u) & 0x3Fu),
        half((w1 >> 22u) & 0x3Fu),
        half(((w1 >> 28u) | (w2 << 4u)) & 0x3Fu),
        half((w2 >>  2u) & 0x3Fu)
    );
    o[3] = half4(
        half((w2 >>  8u) & 0x3Fu),
        half((w2 >> 14u) & 0x3Fu),
        half((w2 >> 20u) & 0x3Fu),
        half((w2 >> 26u) & 0x3Fu)
    );
}

static inline void q4_unpack_q6_x16_half4(const device uint32_t* w, thread half4* o) {
    q4_unpack_q6_words_half4(w[0], w[1], w[2], o);
}

// 8-bit: 16 elements = 4 u32 words (128 bits).
static inline void q4_unpack_q8_words_half4(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    thread half4* o
) {
    o[0] = half4(as_type<uchar4>(w0));
    o[1] = half4(as_type<uchar4>(w1));
    o[2] = half4(as_type<uchar4>(w2));
    o[3] = half4(as_type<uchar4>(w3));
}

static inline void q4_unpack_q8_x16_half4(const device uint32_t* w, thread half4* o) {
    q4_unpack_q8_words_half4(w[0], w[1], w[2], w[3], o);
}

// ---- 3b. Raw 16-element unpack into float4[4] ----

static inline void q4_unpack_q4_words_f32(
    uint32_t w0, uint32_t w1,
    thread float4* o
) {
    o[0] = float4(
        float((w0 >>  0u) & 0xFu),
        float((w0 >>  4u) & 0xFu),
        float((w0 >>  8u) & 0xFu),
        float((w0 >> 12u) & 0xFu)
    );
    o[1] = float4(
        float((w0 >> 16u) & 0xFu),
        float((w0 >> 20u) & 0xFu),
        float((w0 >> 24u) & 0xFu),
        float((w0 >> 28u) & 0xFu)
    );
    o[2] = float4(
        float((w1 >>  0u) & 0xFu),
        float((w1 >>  4u) & 0xFu),
        float((w1 >>  8u) & 0xFu),
        float((w1 >> 12u) & 0xFu)
    );
    o[3] = float4(
        float((w1 >> 16u) & 0xFu),
        float((w1 >> 20u) & 0xFu),
        float((w1 >> 24u) & 0xFu),
        float((w1 >> 28u) & 0xFu)
    );
}

static inline void q4_unpack_q6_words_f32(
    uint32_t w0, uint32_t w1, uint32_t w2,
    thread float4* o
) {
    o[0] = float4(
        float((w0 >>  0u) & 0x3Fu),
        float((w0 >>  6u) & 0x3Fu),
        float((w0 >> 12u) & 0x3Fu),
        float((w0 >> 18u) & 0x3Fu)
    );
    o[1] = float4(
        float((w0 >> 24u) & 0x3Fu),
        float(((w0 >> 30u) | (w1 << 2u)) & 0x3Fu),
        float((w1 >>  4u) & 0x3Fu),
        float((w1 >> 10u) & 0x3Fu)
    );
    o[2] = float4(
        float((w1 >> 16u) & 0x3Fu),
        float((w1 >> 22u) & 0x3Fu),
        float(((w1 >> 28u) | (w2 << 4u)) & 0x3Fu),
        float((w2 >>  2u) & 0x3Fu)
    );
    o[3] = float4(
        float((w2 >>  8u) & 0x3Fu),
        float((w2 >> 14u) & 0x3Fu),
        float((w2 >> 20u) & 0x3Fu),
        float((w2 >> 26u) & 0x3Fu)
    );
}

static inline void q4_unpack_q8_words_f32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    thread float4* o
) {
    o[0] = float4(as_type<uchar4>(w0));
    o[1] = float4(as_type<uchar4>(w1));
    o[2] = float4(as_type<uchar4>(w2));
    o[3] = float4(as_type<uchar4>(w3));
}

// ---- 3c. Single-element affine dequantization (all 4 GPU formats) ----

static inline float q4_dequant_q4_g64(
    const device uint32_t* row_w,
    const device bfloat*   row_s,
    const device bfloat*   row_b,
    uint k
) {
    const uint q = (row_w[k >> 3u] >> ((k & 7u) << 2u)) & 0xFu;
    const uint g = k >> 6u;
    return fma(float(q), float(row_s[g]), float(row_b[g]));
}

static inline float q4_dequant_q6_g64(
    const device uint32_t* row_w,
    const device bfloat*   row_s,
    const device bfloat*   row_b,
    uint k
) {
    const uint bit_pos = k * 6u;
    const uint word = bit_pos >> 5u;
    const uint sh = bit_pos & 31u;
    uint q = row_w[word] >> sh;
    if (sh > 26u) {
        q |= (row_w[word + 1u] << (32u - sh));
    }
    q &= 0x3Fu;
    const uint g = k >> 6u;
    return fma(float(q), float(row_s[g]), float(row_b[g]));
}

static inline float q4_dequant_q8_g64(
    const device uint32_t* row_w,
    const device bfloat*   row_s,
    const device bfloat*   row_b,
    uint k
) {
    const uint q = (row_w[k >> 2u] >> ((k & 3u) << 3u)) & 0xFFu;
    const uint g = k >> 6u;
    return fma(float(q), float(row_s[g]), float(row_b[g]));
}

static inline float q4_dequant_q8_g128(
    const device uint32_t* row_w,
    const device bfloat*   row_s,
    const device bfloat*   row_b,
    uint k
) {
    const uint q = (row_w[k >> 2u] >> ((k & 3u) << 3u)) & 0xFFu;
    const uint g = k >> 7u;
    return fma(float(q), float(row_s[g]), float(row_b[g]));
}

// Runtime-dispatched single-element affine dequant covering all 4 GPU formats.
static inline float q4_dequant_elem(
    const device uint32_t* row_w,
    const device bfloat*   row_s,
    const device bfloat*   row_b,
    uint k,
    uint bits,
    uint group_size
) {
    if (bits == 4u) {
        return q4_dequant_q4_g64(row_w, row_s, row_b, k);
    }
    if (bits == 6u) {
        return q4_dequant_q6_g64(row_w, row_s, row_b, k);
    }
    if (group_size == 128u) {
        return q4_dequant_q8_g128(row_w, row_s, row_b, k);
    }
    return q4_dequant_q8_g64(row_w, row_s, row_b, k);
}

// ---- 3d. 16-element aligned block affine dequantization (all 4 GPU formats) ----
// Precondition: k0 is a multiple of 16 (every 16-element block lies within one gs=64 or gs=128 group).

static inline void q4_dequant_q4_g64_x16(
    const device uint32_t* row_w,
    const device bfloat*   row_s,
    const device bfloat*   row_b,
    uint k0,
    thread float4* out
) {
    const uint woff = k0 >> 3u;
    const uint g = k0 >> 6u;
    const float sc = float(row_s[g]);
    const float bi = float(row_b[g]);
    q4_unpack_q4_words_f32(row_w[woff], row_w[woff + 1u], out);
    out[0] = fma(out[0], sc, bi);
    out[1] = fma(out[1], sc, bi);
    out[2] = fma(out[2], sc, bi);
    out[3] = fma(out[3], sc, bi);
}

static inline void q4_dequant_q6_g64_x16(
    const device uint32_t* row_w,
    const device bfloat*   row_s,
    const device bfloat*   row_b,
    uint k0,
    thread float4* out
) {
    const uint woff = (k0 >> 4u) * 3u;
    const uint g = k0 >> 6u;
    const float sc = float(row_s[g]);
    const float bi = float(row_b[g]);
    q4_unpack_q6_words_f32(row_w[woff], row_w[woff + 1u], row_w[woff + 2u], out);
    out[0] = fma(out[0], sc, bi);
    out[1] = fma(out[1], sc, bi);
    out[2] = fma(out[2], sc, bi);
    out[3] = fma(out[3], sc, bi);
}

static inline void q4_dequant_q8_g64_x16(
    const device uint32_t* row_w,
    const device bfloat*   row_s,
    const device bfloat*   row_b,
    uint k0,
    thread float4* out
) {
    const uint woff = k0 >> 2u;
    const uint g = k0 >> 6u;
    const float sc = float(row_s[g]);
    const float bi = float(row_b[g]);
    q4_unpack_q8_words_f32(row_w[woff], row_w[woff + 1u], row_w[woff + 2u], row_w[woff + 3u], out);
    out[0] = fma(out[0], sc, bi);
    out[1] = fma(out[1], sc, bi);
    out[2] = fma(out[2], sc, bi);
    out[3] = fma(out[3], sc, bi);
}

static inline void q4_dequant_q8_g128_x16(
    const device uint32_t* row_w,
    const device bfloat*   row_s,
    const device bfloat*   row_b,
    uint k0,
    thread float4* out
) {
    const uint woff = k0 >> 2u;
    const uint g = k0 >> 7u;
    const float sc = float(row_s[g]);
    const float bi = float(row_b[g]);
    q4_unpack_q8_words_f32(row_w[woff], row_w[woff + 1u], row_w[woff + 2u], row_w[woff + 3u], out);
    out[0] = fma(out[0], sc, bi);
    out[1] = fma(out[1], sc, bi);
    out[2] = fma(out[2], sc, bi);
    out[3] = fma(out[3], sc, bi);
}

// Fast 4- and 8-element Q8 dequant helpers (used by hc_multi_row / Q8 QMV hot loops).
static inline float4 q4_dequant_q8_x4(uint32_t w, float sc, float bi) {
    return fma(float4(as_type<uchar4>(w)), sc, bi);
}

static inline void q4_dequant_q8_x8(
    uint2 p, float sc, float bi,
    thread float4& lo, thread float4& hi
) {
    lo = fma(float4(as_type<uchar4>(p.x)), sc, bi);
    hi = fma(float4(as_type<uchar4>(p.y)), sc, bi);
}

// ---- 3e. Fast 16-element affine dot-product helpers (Zinc / M1 QMV) ----

// Pre-scale 16 BF16 activations by exact powers of two (1, 1/16, 1/256, 1/4096) for
// shift-free Q4 nibble masking; returns sum(x[0..15]) for the affine bias term.
static inline float q4_q4_load16(const device bfloat* x, thread float* xt) {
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

// Standalone / grouped / gated RMSNorm
// Exact size: 32 bytes (align 16)
struct alignas(16) RmsNormParams {
    uint32_t rows;          // [0]  Number of rows to normalize
    uint32_t dim;           // [4]  Full row width (e.g. 2048, 8192, 256, 128)
    uint32_t group_size;    // [8]  Norm group width (= dim if ungrouped; 2048 for 4-stream norm)
    float    eps;           // [12] Epsilon (1e-6f)
    uint32_t zero_centered; // [16] 1 -> scale = 1.0f + w (Qwen4 default), 0 -> scale = w (GDN norm)
    uint32_t weight_stride; // [20] Weight repeat period (dim or group_size)
    uint32_t flags;         // [24] bit0: sigmoid gate, bit1: SiLU gate, bit2: residual add
    uint32_t _pad0;         // [28] Reserved (must be 0)
};
static_assert(sizeof(RmsNormParams) == 32u, "RmsNormParams must be 32 bytes");

// Token embedding lookup (affine Q4/Q6/Q8 or BF16) with optional HC stream tiling
// Exact size: 32 bytes (align 16)
struct alignas(16) EmbedParams {
    uint32_t num_tokens;   // [0]  T (number of token IDs)
    uint32_t hidden_size;  // [4]  H = 2048
    uint32_t vocab_size;   // [8]  248320
    uint32_t bits;         // [12] 4, 6, 8 (affine quantized) or 16 (dense BF16)
    uint32_t group_size;   // [16] 64 or 128 (0 for dense BF16)
    uint32_t w_stride;     // [20] u32 words per row: (hidden_size * bits) / 32 (or H for BF16)
    uint32_t g_stride;     // [24] Scale/bias entries per row: hidden_size / group_size
    uint32_t tile_streams; // [28] 1 for [T, H] (MTP), 4 for [T, 4*H] (model entry)
};
static_assert(sizeof(EmbedParams) == 32u, "EmbedParams must be 32 bytes");

// Per-Layer Embedding (PLE) gating & dilated depthwise Conv1d + SiLU + residual
// Exact size: 32 bytes (align 16)
struct alignas(16) PleParams {
    uint32_t batch;         // [0]  Batch size B
    uint32_t seq_len;       // [4]  Sequence length T
    uint32_t hidden_size;   // [8]  H = 2048
    uint32_t hc_count;      // [12] HC = 4 (conv channels = HC * H = 8192)
    uint32_t conv_kernel;   // [16] Depthwise conv kernel size (4)
    uint32_t conv_dilation; // [20] Depthwise conv dilation (= ngram_size = 3; state_len = 9)
    float    rms_eps;       // [24] Epsilon (1e-6f; also gate clamp floor)
    uint32_t flags;         // [28] bit0: add hidden_states residual, bit1: write next_conv_state, bit2: mask
};
static_assert(sizeof(PleParams) == 32u, "PleParams must be 32 bytes");

// Lightning MTP input fusion (pre_fc_norm_embedding + pre_fc_norm_hidden + stream broadcast add)
// Exact size: 32 bytes (align 16)
struct alignas(16) MtpFuseParams {
    uint32_t rows;        // [0]  Batch * seq rows T
    uint32_t hidden_size; // [4]  H = 2048
    uint32_t hc_count;    // [8]  HC = 4 (stream width = HC * H = 8192)
    float    eps;         // [12] RMSNorm epsilon (1e-6f)
    uint32_t bits;        // [16] Quantization bits if fused with fc_embedding/fc_hidden (4/6/8/16)
    uint32_t group_size;  // [20] Quantization group size (64/128/0)
    uint32_t flags;       // [24] bit0: zero-centered norm weights (1 = 1+w), bit1: in-place
    uint32_t _pad0;       // [28] Reserved (must be 0)
};
static_assert(sizeof(MtpFuseParams) == 32u, "MtpFuseParams must be 32 bytes");

// Q8 decode reuses the weights across requests without changing the
// eight-value lane traversal or FP32 sum order of an isolated request.
template<uint GS_SH, uint ROWS>
static inline void q4_q8_rows4(
    const device bfloat* x, const device uint* w,
    const device bfloat* scales, const device bfloat* biases,
    uint K, ulong Kw, ulong Kg, uint out_row, uint lane, thread float4* accum
) {
    #pragma clang fp contract(off)
    for (uint k = lane * 8u; k < K; k += 256u) {
        float xv[ROWS][8], sx[ROWS] = {};
        #pragma unroll
        for (uint t = 0u; t < ROWS; ++t) {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                xv[t][i] = float(x[t * K + k + i]);
                sx[t] += xv[t][i];
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const ulong row = ulong(out_row + r);
            const ulong off = row * Kg + ulong(k >> GS_SH);
            const device uint* codes = w + row * Kw + (k >> 2u);
            const uchar4 lo = as_type<uchar4>(codes[0]), hi = as_type<uchar4>(codes[1]);
            #pragma unroll
            for (uint t = 0u; t < ROWS; ++t) {
                float dot_q = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) dot_q = fma(xv[t][i], float(lo[i]), dot_q);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) dot_q = fma(xv[t][4u + i], float(hi[i]), dot_q);
                accum[t][r] += fma(float(scales[off]), dot_q, sx[t] * float(biases[off]));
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
// In both cases each lane reuses its 16 input values for both dot products.
template<uint ROWS, bool GU>
static inline void q4_shared_dual(
    const device bfloat* x,
    const device uint* wa, const device bfloat* sa, const device bfloat* ba,
    const device uint* wb, const device bfloat* sb, const device bfloat* bb,
    device bfloat* y, uint rows, uint K, uint N, uint lane, bool add
) {
    float a[ROWS] = {}, b[ROWS] = {};
    for (uint k = lane * 16u; k < K; k += 512u) {
        const uint i = k >> 2u, j = k >> 7u;
        #pragma unroll
        for (uint t = 0u; t < ROWS; ++t) {
            if (t >= rows) continue;
            const device bfloat4* xv = reinterpret_cast<const device bfloat4*>(x + t * K + k);
            const float4 x0 = float4(xv[0]), x1 = float4(xv[1]), x2 = float4(xv[2]), x3 = float4(xv[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float sx = (xs.x + xs.y) + (xs.z + xs.w);
            const float da = dot(x0, float4(as_type<uchar4>(wa[i]))) + dot(x1, float4(as_type<uchar4>(wa[i+1])))
                           + dot(x2, float4(as_type<uchar4>(wa[i+2]))) + dot(x3, float4(as_type<uchar4>(wa[i+3])));
            const float db = dot(x0, float4(as_type<uchar4>(wb[i]))) + dot(x1, float4(as_type<uchar4>(wb[i+1])))
                           + dot(x2, float4(as_type<uchar4>(wb[i+2]))) + dot(x3, float4(as_type<uchar4>(wb[i+3])));
            a[t] = fma(float(sa[j]), da, fma(float(ba[j]), sx, a[t]));
            b[t] = fma(float(sb[j]), db, fma(float(bb[j]), sx, b[t]));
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
