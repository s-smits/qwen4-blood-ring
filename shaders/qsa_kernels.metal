#include "common.h"

// ============================================================================
// Qwen4-35B-A3B Standalone Metal 3.1 QSA Attention, RingTail Indexer,
// Online KV Quantization, 4-Pass Radix Top-512, and Sparse/Dense SDPA Kernels
//
// Zero MLX dependencies. All internal helpers/constants are prefixed `qsa_` /
// `QSA_` so this file compiles cleanly both standalone (with common.h) and
// concatenated into a single unified Metal library with all other shaders.
// ============================================================================

#include <metal_atomic>
#include <metal_simdgroup>

// Optional QsaParams.flags bit masks (bits 0..2 are defined in common.h):
//   bit 3 (0x08): RMSNorm weights are already ones-centered (scale = w; default 0 -> 1 + w)
//   bit 4 (0x10): q_raw / Gate point directly into interleaved q_proj [L, HQ, 2, 256]
//                 (Q at +0..255, Gate at +256..511, head stride = 512; default 0 -> contiguous 256)
//   bit 5 (0x20): idx_q_raw / idx_k_raw point directly into packed index_qk_proj [L, 5, 128]
//                 (idx_q at heads 0..3, idx_k at head 4, row stride = 640; default 0 -> contiguous)
//   bit 6 (0x40): Batched multi-sequence dispatch (B=2..4) via QsaBatchMeta / extra buffers
//   bit 7 (0x80): Force decode/L<=2 gate rounding in P2 when batched B*L > 2
//   bit 8 (0x100): Fuse append_idx_k into qwen4_attn_prep_qk (extra TG slice x = hq + hkv)
//   bit 9 (0x200): Fuse prep_idx_q into qwen4_attn_prep_qk (extra TG slices x = hq+hkv+1..+idx_hq)
//   bit 10 (0x400): Fuse K+V quantization in qwen4_kv_quantize_g64_{q8,q4} (gx = 2*hkv)
constant constexpr uint QSA_FLAG_NORM_ONES_CENTERED = 0x08u;
constant constexpr uint QSA_FLAG_Q_INTERLEAVED_GATE = 0x10u;
constant constexpr uint QSA_FLAG_IDX_PACKED_QK      = 0x20u;
constant constexpr uint QSA_FLAG_BATCH_MULTI        = 0x40u;
constant constexpr uint QSA_FLAG_DECODE_GATE        = 0x80u;
constant constexpr uint QSA_FLAG_FUSE_APPEND_IDX_K  = 0x100u;
constant constexpr uint QSA_FLAG_FUSE_PREP_IDX_Q    = 0x200u;
constant constexpr uint QSA_FLAG_FUSE_KV            = 0x400u;
constant constexpr uint QSA_FLAG_QUEST_SCORE_PAGES  = 0x800u;
constant constexpr uint QSA_FLAG_QUEST_SCORE_CAND   = 0x1000u;
constant constexpr uint QSA_FLAG_QUEST_PAGE_TOPK    = 0x2000u;
constant constexpr uint QSA_FLAG_QUEST_CAND_TOPK    = 0x4000u;
constant constexpr uint QSA_POOL_FLAG_BUILD_PAGE_BOUNDS = 0x100u;
constant constexpr uint QSA_QUEST_PAGE_BLOCKS       = 16u;
constant constexpr uint QSA_QUEST_PAGE_ELEMS        = 288u;
constant constexpr uint QSA_KV_MODE_TQ4             = 44u;

// Exact 16-level symmetric Lloyd-Max centroids for N(0, 1) (Max 1960, SQNR = 20.22 dB)
// packed as a 256-entry byte->half2 LUT (1 KiB constant cache: 4 loads/word, 0 shuffles, 0 SRAM).
#define QSA_TQ4_P(HI) \
    half2(-2.73259h, HI), half2(-2.06902h, HI), half2(-1.61805h, HI), half2(-1.25623h, HI), \
    half2(-0.94234h, HI), half2(-0.65676h, HI), half2(-0.38805h, HI), half2(-0.12840h, HI), \
    half2( 0.12840h, HI), half2( 0.38805h, HI), half2( 0.65676h, HI), half2( 0.94234h, HI), \
    half2( 1.25623h, HI), half2( 1.61805h, HI), half2( 2.06902h, HI), half2( 2.73259h, HI)
constant half2 QSA_TQ4_PAIR_H[256] = {
    QSA_TQ4_P(-2.73259h), QSA_TQ4_P(-2.06902h), QSA_TQ4_P(-1.61805h), QSA_TQ4_P(-1.25623h),
    QSA_TQ4_P(-0.94234h), QSA_TQ4_P(-0.65676h), QSA_TQ4_P(-0.38805h), QSA_TQ4_P(-0.12840h),
    QSA_TQ4_P( 0.12840h), QSA_TQ4_P( 0.38805h), QSA_TQ4_P( 0.65676h), QSA_TQ4_P( 0.94234h),
    QSA_TQ4_P( 1.25623h), QSA_TQ4_P( 1.61805h), QSA_TQ4_P( 2.06902h), QSA_TQ4_P( 2.73259h)
};
#undef QSA_TQ4_P

// 48-byte @repr(C) multi-sequence batch metadata (B = 1..4) for in-place batched QSA kernels.
struct alignas(16) QsaBatchMeta {
    uint32_t batch;        // [0]  Number of sequences B (1..4)
    uint32_t seq_len;      // [4]  Uniform tokens per sequence L
    uint32_t past_lens[4]; // [8..23]  Per-sequence past_len (or index_offset)
    uint32_t kv_caps[4];   // [24..39] Per-sequence kv_capacity (or raw_cap / need_blocks)
    uint32_t _pad0;        // [40]
    uint32_t _pad1;        // [44]
};
static_assert(sizeof(QsaBatchMeta) == 48u, "QsaBatchMeta must be 48 bytes");

// MLX evaluates power and reciprocal in FP32 on the M1. Rounding the
// double-precision formula once changes 13 entries in the default table.
constant float QSA_INV_FREQ_64_1E7[32] = {
    1.000000000e+0f, 6.042964458e-1f, 3.651741445e-1f, 2.206733972e-1f,
    1.333521456e-1f, 8.058422059e-2f, 4.869675264e-2f, 2.942727320e-2f,
    1.778279431e-2f, 1.074607857e-2f, 6.493816152e-3f, 3.924189601e-3f,
    2.371373819e-3f, 1.433012658e-3f, 8.659643354e-4f, 5.232990952e-4f,
    3.162277862e-4f, 1.910952997e-4f, 1.154782076e-4f, 6.978305464e-5f,
    4.216964953e-5f, 2.548296652e-5f, 1.539926416e-5f, 9.305720596e-6f,
    5.623413472e-6f, 3.398208264e-6f, 2.053524895e-6f, 1.240937763e-6f,
    7.498942409e-7f, 4.531583215e-7f, 2.738419767e-7f, 1.654817083e-7f
};

// Dedicated 48-byte @repr(C) parameter struct for RingTail completed-block pooling.
// Supports both circular ring buffers (raw_capacity > 0) and compacted linear buffers (raw_capacity == 0).
struct alignas(16) QsaPoolIdxKParams {
    uint32_t num_new_blocks;  // [0]  Number of newly completed blocks to pool
    uint32_t dst_block_start; // [4]  First destination block index in pooled_cache
    uint32_t raw_start_idx;   // [8]  First raw token index in raw_k / raw_pos
    uint32_t raw_capacity;    // [12] Ring-buffer wrap capacity (0 = linear, >0 = modulo wrap)
    uint32_t compress_ratio;  // [16] Block compression ratio (4)
    uint32_t idx_head_dim;    // [20] Indexer head dim (128)
    uint32_t rot_dim;         // [24] Partial RoPE rotary dim (64)
    uint32_t flags;           // [28] bit3 (0x08): ones-centered norm weight (0 = 1+w)
    float    rms_eps;         // [32] k_layernorm epsilon (1e-6f)
    float    rope_theta;      // [36] RoPE base frequency (1e7f)
    uint32_t _pad0;           // [40] Reserved (0)
    uint32_t _pad1;           // [44] Reserved (0)
};
static_assert(sizeof(QsaPoolIdxKParams) == 48u, "QsaPoolIdxKParams must be 48 bytes");

// 64-byte @repr(C) multi-sequence batch metadata (B = 1..4) for batched qwen4_qsa_pool_idx_k.
struct alignas(16) QsaPoolBatchMeta {
    uint32_t num_new[4];   // [0..15]  Per-sequence newly completed block count
    uint32_t dst_start[4]; // [16..31] Per-sequence destination block offset
    uint32_t raw_start[4]; // [32..47] Per-sequence raw token start index
    uint32_t raw_cap[4];   // [48..63] Per-sequence raw ring wrap capacity (0 = linear)
};
static_assert(sizeof(QsaPoolBatchMeta) == 64u, "QsaPoolBatchMeta must be 64 bytes");

// ============================================================================
// Internal `qsa_` Helpers
// ============================================================================

static inline float qsa_inv_freq(uint freq_idx, uint rot_dim, float rope_theta) {
    if (rot_dim == 64u && rope_theta == 1e7f) {
        return QSA_INV_FREQ_64_1E7[freq_idx];
    }
    return 1.0f / metal::precise::pow(rope_theta, float(2u * freq_idx) / float(rot_dim));
}

static inline half4 qsa_ld_bf16x4_h(const device bfloat* p) {
    return half4(q4_ld_bf16x4(p));
}

template <bool DENSE>
static inline half4 qsa_tile_kv(float4 values) {
    #pragma clang fp contract(off)
    // Dense prefill dequantizes the K/V prefix to the query dtype first.
    return DENSE ? half4(bfloat4(values)) : half4(values);
}

template <typename T>
static inline T qsa_pick4(uint b, T a0, T a1, T a2, T a3) {
    return (b == 0u) ? a0 : (b == 1u) ? a1 : (b == 2u) ? a2 : a3;
}

static inline void qsa_unpack_q4_swar(uint word, thread float4& lo_f, thread float4& hi_f) {
    const half2 p04 = as_type<half2>((word & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p15 = as_type<half2>(((word >>  4u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p26 = as_type<half2>(((word >>  8u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p37 = as_type<half2>(((word >> 12u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    lo_f = float4(p04.x, p15.x, p26.x, p37.x);
    hi_f = float4(p04.y, p15.y, p26.y, p37.y);
}

template <bool DENSE>
static inline void qsa_unpack_q4_h(uint word, float sc, float bi, threadgroup half* dst) {
    float4 lo_f, hi_f;
    qsa_unpack_q4_swar(word, lo_f, hi_f);
    *reinterpret_cast<threadgroup half4*>(dst)      = qsa_tile_kv<DENSE>(fma(lo_f, sc, bi));
    *reinterpret_cast<threadgroup half4*>(dst + 4u) = qsa_tile_kv<DENSE>(fma(hi_f, sc, bi));
}

static inline float4 qsa_unpack_q4_half_swar(uint word, uint hi) {
    const uint h16 = word >> (hi << 4u);
    const half2 q02 = as_type<half2>(((h16 & 0x000Fu) | ((h16 & 0x0F00u) << 8u)) | 0x64006400u) - 1024.0h;
    const half2 q13 = as_type<half2>((((h16 >> 4u) & 0x000Fu) | (((h16 >> 4u) & 0x0F00u) << 8u)) | 0x64006400u) - 1024.0h;
    return float4(q02.x, q13.x, q02.y, q13.y);
}

// Zero-SRAM 6-stage normalized Walsh-Hadamard transform + fixed balanced Rademacher signs D
// (R_64 = H_64 * D, R_64^T * R_64 = I_64): eliminates both channel outliers and DC-mode spikes.
constant constexpr ulong QSA_TQ4_RADEMACHER = 0xD2A9634E5C1B8735ul;

static inline void qsa_fwht64(thread float& a, thread float& b, uint lane) {
    float t0 = a + b;
    float t1 = a - b;
    a = t0;
    b = t1;
    #pragma unroll
    for (uint bit = 1u; bit <= 16u; bit <<= 1u) {
        const float pa = simd_shuffle_xor(a, bit);
        const float pb = simd_shuffle_xor(b, bit);
        const bool hi = (lane & bit) != 0u;
        a = hi ? (pa - a) : (a + pa);
        b = hi ? (pb - b) : (b + pb);
    }
    a *= 0.125f;
    b *= 0.125f;
}

static inline void qsa_tq4_fwd64(thread float& a, thread float& b, uint lane) {
    const uint idx = lane * 2u;
    if (((QSA_TQ4_RADEMACHER >> idx) & 1ul) != 0ul) a = -a;
    if (((QSA_TQ4_RADEMACHER >> (idx + 1u)) & 1ul) != 0ul) b = -b;
    qsa_fwht64(a, b, lane);
}

static inline void qsa_tq4_inv64(thread float& a, thread float& b, uint lane) {
    qsa_fwht64(a, b, lane);
    const uint idx = lane * 2u;
    if (((QSA_TQ4_RADEMACHER >> idx) & 1ul) != 0ul) a = -a;
    if (((QSA_TQ4_RADEMACHER >> (idx + 1u)) & 1ul) != 0ul) b = -b;
}

// Branchless 4-bit Lloyd-Max quantizer for N(0, 1) (3 comparisons + sign bit -> code 0..15).
static inline uint qsa_tq4_quantize_scalar(float z) {
    const float az = metal::abs(z);
    uint mag;
    if (az < 1.09929f) {
        mag = (az < 0.52241f) ? ((az < 0.25823f) ? 0u : 1u) : ((az < 0.79955f) ? 2u : 3u);
    } else {
        mag = (az < 1.84354f) ? ((az < 1.43714f) ? 4u : 5u) : ((az < 2.40081f) ? 6u : 7u);
    }
    return (z >= 0.0f) ? (8u + mag) : (7u - mag);
}

// Constant-cache byte-pair LUT unpackers (1 KiB constant table -> 4 loads/word, 0 shuffles, 0 SRAM).
static inline float4 qsa_unpack_tq4_half_f(uint word, uint hi, float sc) {
    const uint h16 = word >> (hi << 4u);
    const half2 p0 = QSA_TQ4_PAIR_H[h16 & 0xFFu];
    const half2 p1 = QSA_TQ4_PAIR_H[(h16 >> 8u) & 0xFFu];
    return float4(half4(p0, p1)) * sc;
}

template <bool DENSE>
static inline void qsa_unpack_tq4_h(uint word, float sc, threadgroup half* dst) {
    const half sh = half(sc);
    const half4 lo_h = half4(QSA_TQ4_PAIR_H[word & 0xFFu], QSA_TQ4_PAIR_H[(word >> 8u) & 0xFFu]) * sh;
    const half4 hi_h = half4(QSA_TQ4_PAIR_H[(word >> 16u) & 0xFFu], QSA_TQ4_PAIR_H[word >> 24u]) * sh;
    *reinterpret_cast<threadgroup half4*>(dst)      = DENSE ? half4(bfloat4(float4(lo_h))) : lo_h;
    *reinterpret_cast<threadgroup half4*>(dst + 4u) = DENSE ? half4(bfloat4(float4(hi_h))) : hi_h;
}

// Helper for FP32 MMA64: unpack 8 tokens x 16 dims into threadgroup float[8][16].
template <uint BITS, bool IS_TQ4 = false>
static inline void qsa_load_tile8x16_f(
    const device uint* words, const device bfloat* bf,
    size_t h_base_tok, uint t_base, uint t_cnt, uint dk, uint lane,
    float sc, float bi, threadgroup float (*dst)[16]
) {
    const uint u = lane >> 2u;
    const uint c = (lane & 3u) << 2u;
    const bool ok = (u < t_cnt);
    if (BITS == 16u) {
        *reinterpret_cast<threadgroup float4*>(&dst[u][c]) =
            ok ? q4_ld_bf16x4(bf + (h_base_tok + t_base + u) * Q4_QSA_D + dk + c) : float4(0.0f);
    } else if (BITS == 8u) {
        const uint w = lane & 3u;
        *reinterpret_cast<threadgroup float4*>(&dst[u][c]) =
            ok ? fma(q4_q8_unpack_swar(words[(h_base_tok + t_base + u) * 64ul + (dk >> 2u) + w]), sc, bi) : float4(0.0f);
    } else if (IS_TQ4) {
        const uint w  = (lane >> 1u) & 1u;
        const uint hi = lane & 1u;
        *reinterpret_cast<threadgroup float4*>(&dst[u][c]) =
            ok ? qsa_unpack_tq4_half_f(words[(h_base_tok + t_base + u) * 32ul + (dk >> 3u) + w], hi, sc) : float4(0.0f);
    } else {
        const uint w  = (lane >> 1u) & 1u;
        const uint hi = lane & 1u;
        *reinterpret_cast<threadgroup float4*>(&dst[u][c]) =
            ok ? fma(qsa_unpack_q4_half_swar(words[(h_base_tok + t_base + u) * 32ul + (dk >> 3u) + w], hi), sc, bi) : float4(0.0f);
    }
}

static inline uint qsa_order_key(float score) {
    return metal::isnan(score) ? 0xFFFFFFFFu : as_type<uint>(score);
}

static inline float qsa_relu_nan(float v) {
    return metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f);
}

template <bool USE_FMA>
static inline void qsa_apply_mrope(
    const threadgroup bfloat* normed, device bfloat* out_ptr,
    float pos, uint dim, uint rot_dim, float theta, uint lid, uint stride
) {
    const uint half_dim = rot_dim >> 1u;
    const uint total_slots = half_dim + (dim - rot_dim);
    for (uint slot = lid; slot < total_slots; slot += stride) {
        if (slot >= half_dim) {
            const uint pass_d = rot_dim + (slot - half_dim);
            out_ptr[pass_d] = normed[pass_d];
        } else {
            #pragma clang fp contract(off)
            const uint d0 = slot;
            const uint d1 = slot + half_dim;
            const float angle = pos * qsa_inv_freq(slot, rot_dim, theta);
            const float c = metal::cos(angle);
            const float s = metal::sin(angle);
            const float xv = float(normed[d0]);
            const float xp = float(normed[d1]);
            out_ptr[d0] = bfloat(USE_FMA ? fma(xv, c, -xp * s) : (xv * c - xp * s));
            out_ptr[d1] = bfloat(USE_FMA ? fma(xp, c,  xv * s) : (xp * c + xv * s));
        }
    }
}

// ============================================================================
// 1. qwen4_attn_prep_qk
//    Fused Q/K RMSNorm (1+w, D=256, eps=1e-6) + partial MRoPE (ROT=64, theta=1e7,
//    single-axis text via per-row pos_ids[L] supporting single-seq & batched [B,S]).
//
//    Buffers:
//      [0] q_raw    : [L, HQ, 256] bf16  (or [L, HQ, 2, 256] if flags & 0x10)
//      [1] k_raw    : [L, HKV, 256] bf16
//      [2] q_norm_w : [256] bf16
//      [3] k_norm_w : [256] bf16
//      [4] pos_ids  : [L] int32
//      [5] q_out    : [L, HQ, 256] bf16
//      [6] k_out    : [L, HKV, 256] bf16
//      [7] params   : constant QsaParams
//    Dispatch:
//      threadgroups          = (hq + hkv, seq_len, 1)  // (18, L, 1)
//      threadsPerThreadgroup = (64, 1, 1)
// ============================================================================

kernel void qwen4_attn_prep_qk(
    const device bfloat* q_raw        [[buffer(0)]],
    const device bfloat* k_raw        [[buffer(1)]],
    const device bfloat* q_norm_w     [[buffer(2)]],
    const device bfloat* k_norm_w     [[buffer(3)]],
    const device int*    pos_ids      [[buffer(4)]],
    device bfloat*       q_out        [[buffer(5)]],
    device bfloat*       k_out        [[buffer(6)]],
    constant QsaParams&  p            [[buffer(7)]],
    const device bfloat* idx_qk       [[buffer(8)]],
    device bfloat*       raw_k0       [[buffer(9)]],
    device int*          raw_p0       [[buffer(10)]],
    device bfloat*       raw_k1       [[buffer(11)]],
    device int*          raw_p1       [[buffer(12)]],
    device bfloat*       raw_k2       [[buffer(13)]],
    device int*          raw_p2       [[buffer(14)]],
    device bfloat*       raw_k3       [[buffer(15)]],
    device int*          raw_p3       [[buffer(16)]],
    constant QsaBatchMeta& bm         [[buffer(17)]],
    const device bfloat* idx_q_norm_w [[buffer(18)]],
    device bfloat*       iq_out       [[buffer(19)]],
    uint2                lid2         [[thread_position_in_threadgroup]],
    uint                 lane         [[thread_index_in_simdgroup]],
    uint                 sg           [[simdgroup_index_in_threadgroup]],
    uint2                tg_pos       [[threadgroup_position_in_grid]]
) {
    const uint lid = lid2.x;
    constexpr uint D = Q4_QSA_D; // 256
    constexpr uint N_READS = 4u;

    const uint hq      = (p.hq > 0u) ? p.hq : Q4_QSA_HQ;
    const uint hkv     = (p.hkv > 0u) ? p.hkv : Q4_QSA_HKV;
    const uint idx_hq  = (p.idx_hq > 0u) ? p.idx_hq : Q4_QSA_IDX_HQ;
    const uint rot_dim = (p.rot_dim > 0u) ? p.rot_dim : Q4_QSA_ROT;
    const float eps    = (p.rms_eps > 0.0f) ? p.rms_eps : Q4_RMS_EPS;
    const float theta  = (p.rope_theta > 0.0f) ? p.rope_theta : 1e7f;
    const float w_off  = (p.flags & QSA_FLAG_NORM_ONES_CENTERED) ? 0.0f : 1.0f;

    const uint h = tg_pos.x;
    const uint t = tg_pos.y;
    const bool fuse_app = (p.flags & QSA_FLAG_FUSE_APPEND_IDX_K) != 0u;
    const bool fuse_iq  = (p.flags & QSA_FLAG_FUSE_PREP_IDX_Q) != 0u;
    const uint iq_start = hq + hkv + (fuse_app ? 1u : 0u);
    const uint h_total  = iq_start + (fuse_iq ? idx_hq : 0u);
    if (t >= p.seq_len || h >= h_total) return;

    // Optional fused append_idx_k slice (1 TG per token, 64-bit coalesced copy of 128 bf16).
    if (fuse_app && h == (hq + hkv)) {
        constexpr uint D_IDX = Q4_QSA_IDX_D; // 128
        const bool multi  = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
        const uint seq_l  = multi ? bm.seq_len : p.seq_len;
        const uint b      = multi ? (t / seq_l) : 0u;
        const uint l      = multi ? (t % seq_l) : t;
        if (multi && b >= bm.batch) return;
        const uint past   = multi ? bm.past_lens[b] : p.past_len;
        const uint cap    = multi ? bm.kv_caps[b]   : p.kv_capacity;
        uint dst_slot     = past + l;
        if (cap > 0u) dst_slot = dst_slot % cap;
        const bool packed = (p.flags & QSA_FLAG_IDX_PACKED_QK) != 0u;
        const size_t src_row = packed
            ? (size_t(t) * (idx_hq + 1u) + idx_hq) * D_IDX
            : size_t(t) * D_IDX;
        device bfloat* rk = multi ? qsa_pick4(b, raw_k0, raw_k1, raw_k2, raw_k3) : raw_k0;
        device int*    rp = multi ? qsa_pick4(b, raw_p0, raw_p1, raw_p2, raw_p3) : raw_p0;
        if (lid < 32u) {
            *reinterpret_cast<device ushort4*>(rk + size_t(dst_slot) * D_IDX + lid * 4u) =
                *reinterpret_cast<const device ushort4*>(idx_qk + src_row + lid * 4u);
        }
        if (lid == 0u) {
            rp[dst_slot] = pos_ids[t];
        }
        return;
    }

    threadgroup float  local_sums[2];
    threadgroup bfloat normed[D];

    // Optional fused prep_idx_q slices (4 TGs per token, 64 threads x 2 elems = 128 dims, uniform barriers).
    if (fuse_iq && h >= iq_start) {
        constexpr uint D_IDX = Q4_QSA_IDX_D; // 128
        const uint iq_h     = h - iq_start;
        const uint in_heads = (p.flags & QSA_FLAG_IDX_PACKED_QK) ? (idx_hq + 1u) : idx_hq;
        const device bfloat* x_ptr = idx_qk + (size_t(t) * in_heads + iq_h) * D_IDX;
        device bfloat* out_ptr     = iq_out + (size_t(t) * idx_hq   + iq_h) * D_IDX;
        const uint base_d = lid * 2u;
        const float x0 = float(x_ptr[base_d]);
        const float x1 = float(x_ptr[base_d + 1u]);
        const float ssum = simd_sum(x0 * x0 + x1 * x1);
        if (lane == 0u) local_sums[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = metal::precise::rsqrt((local_sums[0] + local_sums[1]) / float(D_IDX) + eps);
        normed[base_d]      = bfloat((float(idx_q_norm_w[base_d])      + w_off) * (x0 * inv_rms));
        normed[base_d + 1u] = bfloat((float(idx_q_norm_w[base_d + 1u]) + w_off) * (x1 * inv_rms));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_apply_mrope<false>(normed, out_ptr, float(pos_ids[t]), D_IDX, rot_dim, theta, lid, 64u);
        return;
    }

    const bool is_q = (h < hq);
    const uint q_head_stride = (p.flags & QSA_FLAG_Q_INTERLEAVED_GATE) ? (2u * D) : D;
    const device bfloat* x_ptr = is_q
        ? (q_raw + (size_t(t) * hq + h) * q_head_stride)
        : (k_raw + (size_t(t) * hkv + (h - hq)) * D);
    const device bfloat* w_ptr = is_q ? q_norm_w : k_norm_w;

    // Step 1: RMSNorm in FP32 matching MLX's rms_single_row lane reduction, cast to BF16.
    const uint base_d = lid * N_READS;
    const float4 tx = q4_ld_bf16x4(x_ptr + base_d);
    float acc = tx.x * tx.x;
    acc += tx.y * tx.y;
    acc += tx.z * tx.z;
    acc += tx.w * tx.w;
    acc = simd_sum(acc);
    if (lane == 0u) {
        local_sums[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = metal::precise::rsqrt((local_sums[0] + local_sums[1]) / float(D) + eps);
    const float4 wv = q4_ld_bf16x4(w_ptr + base_d) + w_off;
    *reinterpret_cast<threadgroup bfloat4*>(&normed[base_d]) = bfloat4(wv * (tx * inv_rms));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Partial MRoPE (half-split pairs over [0..rot_dim), pass-through [rot_dim..256)).
    device bfloat* out_ptr = is_q
        ? (q_out + (size_t(t) * hq + h) * D)
        : (k_out + (size_t(t) * hkv + (h - hq)) * D);
    qsa_apply_mrope<true>(normed, out_ptr, float(pos_ids[t]), D, rot_dim, theta, lid, 64u);
}

// ============================================================================
// 2. qwen4_qsa_prep_idx_q
//    Indexer Q RMSNorm (1+w, D=128, eps=1e-6) + partial MRoPE (ROT=64, theta=1e7).
//
//    Buffers:
//      [0] idx_q_raw : [L, 4, 128] bf16 (or packed index_qk_proj [L, 5, 128] if flags & 0x20)
//      [1] q_norm_w  : [128] bf16
//      [2] pos_ids   : [L] int32
//      [3] iq_out    : [L, 4, 128] bf16
//      [4] params    : constant QsaParams
//    Dispatch:
//      threadgroups          = (idx_hq, seq_len, 1)  // (4, L, 1)
//      threadsPerThreadgroup = (32, 1, 1)
// ============================================================================

kernel void qwen4_qsa_prep_idx_q(
    const device bfloat* idx_q_raw [[buffer(0)]],
    const device bfloat* q_norm_w  [[buffer(1)]],
    const device int*    pos_ids   [[buffer(2)]],
    device bfloat*       iq_out    [[buffer(3)]],
    constant QsaParams&  p         [[buffer(4)]],
    uint                 lane      [[thread_index_in_simdgroup]],
    uint2                tg_pos    [[threadgroup_position_in_grid]]
) {
    constexpr uint D_IDX = Q4_QSA_IDX_D; // 128
    constexpr uint N_READS = 4u;

    const uint idx_hq  = (p.idx_hq > 0u) ? p.idx_hq : Q4_QSA_IDX_HQ;
    const uint rot_dim = (p.rot_dim > 0u) ? p.rot_dim : Q4_QSA_ROT;
    const float eps    = (p.rms_eps > 0.0f) ? p.rms_eps : Q4_RMS_EPS;
    const float theta  = (p.rope_theta > 0.0f) ? p.rope_theta : 1e7f;
    const float w_off  = (p.flags & QSA_FLAG_NORM_ONES_CENTERED) ? 0.0f : 1.0f;

    const uint h = tg_pos.x;
    const uint t = tg_pos.y;
    if (t >= p.seq_len || h >= idx_hq) return;

    const uint in_heads = (p.flags & QSA_FLAG_IDX_PACKED_QK) ? (idx_hq + 1u) : idx_hq;
    const device bfloat* x_ptr = idx_q_raw + (size_t(t) * in_heads + h) * D_IDX;
    device bfloat* out_ptr     = iq_out    + (size_t(t) * idx_hq   + h) * D_IDX;

    threadgroup bfloat normed[D_IDX];

    float acc = 0.0f;
    float tx[N_READS];
    const uint base_d = lane * N_READS;
    #pragma unroll
    for (uint i = 0u; i < N_READS; ++i) {
        tx[i] = float(x_ptr[base_d + i]);
        acc += tx[i] * tx[i];
    }
    const float tot = simd_sum(acc);
    const float inv_rms = metal::precise::rsqrt(tot / float(D_IDX) + eps);
    #pragma unroll
    for (uint i = 0u; i < N_READS; ++i) {
        const float sc = float(q_norm_w[base_d + i]) + w_off;
        normed[base_d + i] = bfloat(sc * (tx[i] * inv_rms));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_apply_mrope<false>(normed, out_ptr, float(pos_ids[t]), D_IDX, rot_dim, theta, lane, 32u);
}

// ============================================================================
// 3a. qwen4_qsa_append_idx_k (RingTail helper)
//     Appends raw indexer keys [L, 128] (or head 4 of packed index_qk_proj [L, 5, 128]
//     when flags & 0x20) and pos_ids [L] into the raw indexer ring/linear buffer at
//     slot (past_len + l) [% kv_capacity if kv_capacity > 0].
//
//    Buffers:
//      [0] idx_k_src : [L, 128] bf16 (or [L, 5, 128] if flags & 0x20)
//      [1] pos_ids   : [L] int32
//      [2] raw_k_buf : [raw_cap, 128] bf16
//      [3] raw_p_buf : [raw_cap] int32
//      [4] params    : constant QsaParams (past_len=write_pos, kv_capacity=raw_cap or 0)
//    Dispatch:
//      threadgroups          = ((seq_len * 128 + 255) / 256, 1, 1)
//      threadsPerThreadgroup = (256, 1, 1)
// ============================================================================

kernel void qwen4_qsa_append_idx_k(
    const device bfloat* idx_k_src [[buffer(0)]], const device int* pos_ids [[buffer(1)]],
    device bfloat* raw_k_buf [[buffer(2)]], device int* raw_p_buf [[buffer(3)]],
    constant QsaParams& p [[buffer(4)]],
    device bfloat* raw_k1 [[buffer(5)]],  device int* raw_p1 [[buffer(6)]],
    device bfloat* raw_k2 [[buffer(7)]],  device int* raw_p2 [[buffer(8)]],
    device bfloat* raw_k3 [[buffer(9)]],  device int* raw_p3 [[buffer(10)]],
    constant QsaBatchMeta& bm [[buffer(11)]],
    uint2 tid2 [[thread_position_in_threadgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    constexpr uint D_IDX = Q4_QSA_IDX_D; // 128
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b     = multi ? tg_pos.y : 0u;
    if (multi && b >= bm.batch) return;
    const uint seq_l = multi ? bm.seq_len : p.seq_len;
    const uint gid   = tg_pos.x * 256u + tid2.x;
    if (gid >= seq_l * D_IDX) return;

    const uint l      = gid / D_IDX;
    const uint d      = gid % D_IDX;
    const uint src_l  = b * seq_l + l;
    const uint idx_hq = (p.idx_hq > 0u) ? p.idx_hq : Q4_QSA_IDX_HQ;
    const bool packed = (p.flags & QSA_FLAG_IDX_PACKED_QK) != 0u;
    const size_t src_off = packed
        ? (size_t(src_l) * (idx_hq + 1u) + idx_hq) * D_IDX + d
        : size_t(src_l) * D_IDX + d;

    const uint past = multi ? bm.past_lens[b] : p.past_len;
    const uint cap  = multi ? bm.kv_caps[b]   : p.kv_capacity;
    uint dst_slot   = past + l;
    if (cap > 0u) {
        dst_slot = dst_slot % cap;
    }
    device bfloat* rk = multi ? qsa_pick4(b, raw_k_buf, raw_k1, raw_k2, raw_k3) : raw_k_buf;
    device int*    rp = multi ? qsa_pick4(b, raw_p_buf, raw_p1, raw_p2, raw_p3) : raw_p_buf;
    rk[size_t(dst_slot) * D_IDX + d] = idx_k_src[src_off];
    if (d == 0u) {
        rp[dst_slot] = pos_ids[src_l];
    }
}

// ============================================================================
// 3b. qwen4_qsa_pool_idx_k
//     RingTail mean-4 pool (FP32 accum -> BF16) + k_layernorm (1+w, D=128) +
//     partial MRoPE (pos[block_start], ROT=64, theta=1e7), writing newly completed
//     pooled index keys directly into pooled_cache[dst_block_start + blk].
//
//    Buffers:
//      [0] raw_k        : [raw_cap, 128] bf16
//      [1] raw_pos      : [raw_cap] int32
//      [2] k_norm_w     : [128] bf16
//      [3] pooled_cache : [pooled_cap, 128] bf16
//      [4] params       : constant QsaPoolIdxKParams
//    Dispatch:
//      threadgroups          = (num_new_blocks, 1, 1)
//      threadsPerThreadgroup = (32, 1, 1)
// ============================================================================

kernel void qwen4_qsa_pool_idx_k(
    const device bfloat*        raw_k0        [[buffer(0)]],
    const device int*           raw_pos0      [[buffer(1)]],
    const device bfloat*        k_norm_w      [[buffer(2)]],
    device bfloat*              pooled_cache0 [[buffer(3)]],
    constant QsaPoolIdxKParams& p             [[buffer(4)]],
    const device bfloat*        raw_k1        [[buffer(5)]],
    const device int*           raw_pos1      [[buffer(6)]],
    device bfloat*              pooled_cache1 [[buffer(7)]],
    const device bfloat*        raw_k2        [[buffer(8)]],
    const device int*           raw_pos2      [[buffer(9)]],
    device bfloat*              pooled_cache2 [[buffer(10)]],
    const device bfloat*        raw_k3        [[buffer(11)]],
    const device int*           raw_pos3      [[buffer(12)]],
    device bfloat*              pooled_cache3 [[buffer(13)]],
    constant QsaPoolBatchMeta&  pbm           [[buffer(14)]],
    uint                        lane          [[thread_index_in_simdgroup]],
    uint2                       tg_pos        [[threadgroup_position_in_grid]]
) {
    constexpr uint D_IDX = Q4_QSA_IDX_D; // 128
    constexpr uint N_READS = 4u;
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = multi ? tg_pos.y : 0u;
    const uint blk_rel = tg_pos.x;
    if (multi && b >= p._pad0) return;

    // Optional Quest-RoPE super-page bounds builder (P = 16 blocks -> [mn(128), mx(128), rmax(32)]).
    // 1 simdgroup (32 lanes) per super-page, zero TG memory, zero barriers, strict ceiling BF16 rmax.
    if ((p.flags & QSA_POOL_FLAG_BUILD_PAGE_BOUNDS) != 0u) {
        const uint num_pages = multi ? pbm.num_new[b] : p.num_new_blocks;
        if (blk_rel >= num_pages) return;
        const uint page_blk  = (p.compress_ratio > 0u) ? p.compress_ratio : QSA_QUEST_PAGE_BLOCKS;
        const uint start_pg  = multi ? pbm.dst_start[b] : p.dst_block_start;
        const uint total_blk = multi ? pbm.raw_start[b] : p.raw_start_idx;
        const uint pg        = start_pg + blk_rel;
        const uint b_begin   = pg * page_blk;
        if (b_begin >= total_blk) return;
        const uint b_cnt     = min(page_blk, total_blk - b_begin);

        const device bfloat* pk = multi ? qsa_pick4(b, raw_k0, raw_k1, raw_k2, raw_k3) : raw_k0;
        device bfloat*       pb = multi ? qsa_pick4(b, pooled_cache0, pooled_cache1, pooled_cache2, pooled_cache3) : pooled_cache0;

        const device bfloat* kp0 = pk + size_t(b_begin) * D_IDX;
        float k0 = float(kp0[lane]);
        float k1 = float(kp0[lane + 32u]);
        float k2 = float(kp0[lane + 64u]);
        float k3 = float(kp0[lane + 96u]);
        float mn0 = k0, mn1 = k1, mn2 = k2, mn3 = k3;
        float mx0 = k0, mx1 = k1, mx2 = k2, mx3 = k3;
        float rmax2 = fma(k0, k0, k1 * k1);

        for (uint j = 1u; j < b_cnt; ++j) {
            const device bfloat* kp = pk + size_t(b_begin + j) * D_IDX;
            k0 = float(kp[lane]);
            k1 = float(kp[lane + 32u]);
            k2 = float(kp[lane + 64u]);
            k3 = float(kp[lane + 96u]);
            mn0 = min(mn0, k0); mx0 = max(mx0, k0);
            mn1 = min(mn1, k1); mx1 = max(mx1, k1);
            mn2 = min(mn2, k2); mx2 = max(mx2, k2);
            mn3 = min(mn3, k3); mx3 = max(mx3, k3);
            rmax2 = max(rmax2, fma(k0, k0, k1 * k1));
        }

        const float rmax = metal::sqrt(rmax2);
        const uint rbits = as_type<uint>(rmax);
        const ushort rmax_ceil_u16 = (rbits == 0u || (rbits & 0x7F800000u) == 0x7F800000u)
            ? ushort(rbits >> 16u)
            : ushort((rbits + 0xFFFFu) >> 16u);

        device bfloat* dst = pb + size_t(pg) * QSA_QUEST_PAGE_ELEMS;
        dst[lane]        = bfloat(mn0);
        dst[lane + 32u]  = bfloat(mn1);
        dst[lane + 64u]  = bfloat(mn2);
        dst[lane + 96u]  = bfloat(mn3);
        dst[lane + 128u] = bfloat(mx0);
        dst[lane + 160u] = bfloat(mx1);
        dst[lane + 192u] = bfloat(mx2);
        dst[lane + 224u] = bfloat(mx3);
        dst[lane + 256u] = as_type<bfloat>(rmax_ceil_u16);
        return;
    }

    const uint num_new = multi ? pbm.num_new[b] : p.num_new_blocks;
    if (blk_rel >= num_new) return;

    const device bfloat* raw_k        = multi ? qsa_pick4(b, raw_k0, raw_k1, raw_k2, raw_k3) : raw_k0;
    const device int*    raw_pos      = multi ? qsa_pick4(b, raw_pos0, raw_pos1, raw_pos2, raw_pos3) : raw_pos0;
    device bfloat*       pooled_cache = multi ? qsa_pick4(b, pooled_cache0, pooled_cache1, pooled_cache2, pooled_cache3) : pooled_cache0;
    const uint dst_start = multi ? pbm.dst_start[b] : p.dst_block_start;
    const uint raw_start = multi ? pbm.raw_start[b] : p.raw_start_idx;
    const uint raw_cap   = multi ? pbm.raw_cap[b]   : p.raw_capacity;

    const uint ratio   = (p.compress_ratio > 0u) ? p.compress_ratio : Q4_QSA_IDX_RATIO;
    const uint rot_dim = (p.rot_dim > 0u) ? p.rot_dim : Q4_QSA_ROT;
    const float eps    = (p.rms_eps > 0.0f) ? p.rms_eps : Q4_RMS_EPS;
    const float theta  = (p.rope_theta > 0.0f) ? p.rope_theta : 1e7f;
    const float w_off  = (p.flags & QSA_FLAG_NORM_ONES_CENTERED) ? 0.0f : 1.0f;

    const uint blk_raw_start = raw_start + blk_rel * ratio;
    const uint base_d = lane * N_READS;

    // Step 1: Mean-pool `ratio` (4) raw keys in FP32, then round to BF16 (matches qsa_fast.py).
    float tx[N_READS];
    float acc = 0.0f;
    const float inv_ratio = 1.0f / float(ratio);
    #pragma unroll
    for (uint i = 0u; i < N_READS; ++i) {
        const uint d = base_d + i;
        float s = 0.0f;
        for (uint c = 0u; c < ratio; ++c) {
            uint raw_t = blk_raw_start + c;
            if (raw_cap > 0u) raw_t = raw_t % raw_cap;
            s += float(raw_k[size_t(raw_t) * D_IDX + d]);
        }
        // Match MLX: mean in FP32 -> cast to BF16 -> cast back to FP32 in k_layernorm.
        const bfloat mean_bf = bfloat(s * inv_ratio);
        const float mv = float(mean_bf);
        tx[i] = mv;
        acc += mv * mv;
    }

    // Step 2: k_layernorm (1+w, D=128, eps=1e-6) -> BF16 in threadgroup memory.
    threadgroup bfloat normed[D_IDX];
    const float tot = simd_sum(acc);
    const float inv_rms = metal::precise::rsqrt(tot / float(D_IDX) + eps);
    #pragma unroll
    for (uint i = 0u; i < N_READS; ++i) {
        const float sc = float(k_norm_w[base_d + i]) + w_off;
        normed[base_d + i] = bfloat(sc * (tx[i] * inv_rms));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Partial MRoPE using pos[block_start], write directly into pooled_cache.
    const uint pos_slot = (raw_cap > 0u) ? (blk_raw_start % raw_cap) : blk_raw_start;
    device bfloat* dst = pooled_cache + size_t(dst_start + blk_rel) * D_IDX;
    qsa_apply_mrope<false>(normed, dst, float(raw_pos[pos_slot]), D_IDX, rot_dim, theta, lane, 32u);
}

// ============================================================================
// 4. Online Affine Group-64 KV Cache Quantization & BF16 KV Slab Write
//    - qwen4_kv_quantize_g64_q8 : [L, HKV, 256] bf16 -> W[HKV, cap, 64] u32 + S/B[HKV, cap, 4] bf16
//    - qwen4_kv_quantize_g64_q4 : [L, HKV, 256] bf16 -> W[HKV, cap, 32] u32 + S/B[HKV, cap, 4] bf16
//    - qwen4_kv_write_bf16      : K/V [L, HKV, 256] bf16 -> K/V_cache[HKV, cap, 256] bf16
//    Handles kv_bits = 8 (q8+q8), 4 (q4+q4), 84 (K=q8, V=q4), and 0 (bf16) cleanly.
//    Write offset in preallocated slab is `p.past_len + l`.
//
//    Buffers (quantize):
//      [0] src    : [L, HKV, 256] bf16
//      [1] dst_w  : [HKV, kv_capacity, 64 or 32] uint32
//      [2] dst_s  : [HKV, kv_capacity, 4] bf16
//      [3] dst_b  : [HKV, kv_capacity, 4] bf16
//      [4] params : constant QsaParams (seq_len=L, past_len=write_pos, kv_capacity=max_seq)
//    Dispatch (quantize):
//      threadgroups          = (hkv, seq_len, 1)  // (2, L, 1)
//      threadsPerThreadgroup = (128, 1, 1)        // 4 simdgroups = 4 groups of 64
// ============================================================================

template <uint BITS>
static inline void qsa_kv_quantize_g64_impl(
    const device bfloat* src,
    device uint*         dst_w,
    device bfloat*       dst_s,
    device bfloat*       dst_b,
    uint                 seq_l,
    uint                 src_l,
    uint                 dst_l,
    uint                 past_len,
    uint                 kv_cap,
    uint                 hkv,
    uint                 h_kv,
    uint                 sg,
    uint                 lane
) {
    constexpr uint N_BINS = (1u << BITS) - 1u;
    constexpr uint W_PER_GROUP = (BITS == 8u) ? 16u : 8u;
    constexpr uint W_PER_TOK   = W_PER_GROUP * 4u; // 64 for Q8, 32 for Q4
    if (dst_l >= seq_l || h_kv >= hkv || sg >= 4u) return;

    const size_t src_base = (size_t(src_l) * hkv + h_kv) * 256ul + size_t(sg) * 64ul;
    const float x0 = float(src[src_base + lane * 2u]);
    const float x1 = float(src[src_base + lane * 2u + 1u]);

    const float lo = simd_min(min(x0, x1));
    const float hi = simd_max(max(x0, x1));

    // Exact MLX affine_quantize grid (quantized.h): pick the larger-magnitude endpoint,
    // snap 0.0f onto an exact integer code, compute codes in FP32 with round(), then
    // narrow scale & bias to BF16 only on store.
    float scale_f = max(precise::divide(hi - lo, float(N_BINS)), 1e-7f);
    const bool side = metal::abs(lo) > metal::abs(hi);
    scale_f = side ? scale_f : -scale_f;
    const float edge = side ? lo : hi;
    const float qzero = metal::round(precise::divide(edge, scale_f));
    const bool at_zero = (qzero == 0.0f);
    scale_f = at_zero ? scale_f : precise::divide(edge, qzero);
    const float bias_f = at_zero ? 0.0f : edge;

    const bfloat scale_bf = bfloat(scale_f);
    const bfloat bias_bf  = bfloat(bias_f);

    const uint q0 = uint(clamp(metal::round(metal::precise::divide(x0 - bias_f, scale_f)), 0.0f, float(N_BINS)));
    const uint q1 = uint(clamp(metal::round(metal::precise::divide(x1 - bias_f, scale_f)), 0.0f, float(N_BINS)));

    const size_t tok_slot = size_t(h_kv) * kv_cap + size_t(past_len + dst_l);
    const size_t w_base   = tok_slot * W_PER_TOK + size_t(sg) * W_PER_GROUP;

    if (BITS == 8u) {
        const uint pair = q0 | (q1 << 8u);
        const uint hi   = simd_shuffle_down(pair, 1u);
        if ((lane & 1u) == 0u) {
            dst_w[w_base + (lane >> 1u)] = pair | (hi << 16u);
        }
    } else {
        const uint p0 = q0 | (q1 << 4u);
        const uint p1 = simd_shuffle_down(p0, 1u);
        const uint p2 = simd_shuffle_down(p0, 2u);
        const uint p3 = simd_shuffle_down(p0, 3u);
        if ((lane & 3u) == 0u) {
            dst_w[w_base + (lane >> 2u)] = p0 | (p1 << 8u) | (p2 << 16u) | (p3 << 24u);
        }
    }

    if (lane == 0u) {
        const size_t sb_idx = tok_slot * 4ul + sg;
        dst_s[sb_idx] = scale_bf;
        dst_b[sb_idx] = bias_bf;
    }
}

// OXIL TQ4 (kv_mode == 44): Group-64 FWHT + 16-centroid Lloyd-Max 4-bit quantization (544 B/tok, zero bias).
static inline void qsa_kv_quantize_tq4_impl(
    const device bfloat* src,
    device uint*         dst_w,
    device bfloat*       dst_s,
    uint                 seq_l,
    uint                 src_l,
    uint                 dst_l,
    uint                 past_len,
    uint                 kv_cap,
    uint                 hkv,
    uint                 h_kv,
    uint                 sg,
    uint                 lane
) {
    if (dst_l >= seq_l || h_kv >= hkv || sg >= 4u) return;
    const size_t src_base = (size_t(src_l) * hkv + h_kv) * 256ul + size_t(sg) * 64ul;
    float x0 = float(src[src_base + lane * 2u]);
    float x1 = float(src[src_base + lane * 2u + 1u]);
    qsa_tq4_fwd64(x0, x1, lane);

    const float sigma = metal::sqrt(simd_sum(x0 * x0 + x1 * x1) * 0.015625f);
    const bfloat scale_bf = bfloat(sigma);
    const float sc_f = float(scale_bf);
    const float inv_s = (sc_f > 1e-7f) ? precise::divide(1.0f, sc_f) : 0.0f;

    const uint q0 = qsa_tq4_quantize_scalar(x0 * inv_s);
    const uint q1 = qsa_tq4_quantize_scalar(x1 * inv_s);

    const uint p0 = q0 | (q1 << 4u);
    const uint p1 = simd_shuffle_down(p0, 1u);
    const uint p2 = simd_shuffle_down(p0, 2u);
    const uint p3 = simd_shuffle_down(p0, 3u);

    const size_t tok_slot = size_t(h_kv) * kv_cap + size_t(past_len + dst_l);
    if ((lane & 3u) == 0u) {
        dst_w[tok_slot * 32ul + size_t(sg) * 8ul + (lane >> 2u)] = p0 | (p1 << 8u) | (p2 << 16u) | (p3 << 24u);
    }
    if (lane == 0u) {
        dst_s[tok_slot * 4ul + sg] = scale_bf;
    }
}

template <uint BITS>
kernel void qwen4_kv_quantize_g64_entry(
    const device bfloat* src [[buffer(0)]],
    device uint* dst_w0 [[buffer(1)]],  device bfloat* dst_s0 [[buffer(2)]],  device bfloat* dst_b0 [[buffer(3)]],
    constant QsaParams& p [[buffer(4)]],
    device uint* dst_w1 [[buffer(5)]],  device bfloat* dst_s1 [[buffer(6)]],  device bfloat* dst_b1 [[buffer(7)]],
    device uint* dst_w2 [[buffer(8)]],  device bfloat* dst_s2 [[buffer(9)]],  device bfloat* dst_b2 [[buffer(10)]],
    device uint* dst_w3 [[buffer(11)]], device bfloat* dst_s3 [[buffer(12)]], device bfloat* dst_b3 [[buffer(13)]],
    constant QsaBatchMeta& bm [[buffer(14)]],
    const device bfloat* v_src [[buffer(15)]],
    device uint* v_w0 [[buffer(16)]],   device bfloat* v_s0 [[buffer(17)]],   device bfloat* v_b0 [[buffer(18)]],
    device uint* v_w1 [[buffer(19)]],   device bfloat* v_s1 [[buffer(20)]],   device bfloat* v_b1 [[buffer(21)]],
    device uint* v_w2 [[buffer(22)]],   device bfloat* v_s2 [[buffer(23)]],   device bfloat* v_b2 [[buffer(24)]],
    device uint* v_w3 [[buffer(25)]],   device bfloat* v_s3 [[buffer(26)]],   device bfloat* v_b3 [[buffer(27)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]
) {
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = multi ? tg_pos.z : 0u;
    if (multi && b >= bm.batch) return;
    const uint seq_l = multi ? bm.seq_len : p.seq_len;
    const uint hkv   = (p.hkv > 0u) ? p.hkv : Q4_QSA_HKV;
    const uint past  = multi ? bm.past_lens[b] : p.past_len;
    const uint cap   = multi ? bm.kv_caps[b]   : p.kv_capacity;
    if ((p.flags & QSA_FLAG_FUSE_KV) != 0u && tg_pos.x >= hkv) {
        const uint h_kv = tg_pos.x - hkv;
        device uint*   vw = multi ? qsa_pick4(b, v_w0, v_w1, v_w2, v_w3) : v_w0;
        device bfloat* vs = multi ? qsa_pick4(b, v_s0, v_s1, v_s2, v_s3) : v_s0;
        device bfloat* vb = multi ? qsa_pick4(b, v_b0, v_b1, v_b2, v_b3) : v_b0;
        if (BITS == 4u && p.kv_mode == QSA_KV_MODE_TQ4) {
            qsa_kv_quantize_tq4_impl(v_src, vw, vs, seq_l, b * seq_l + tg_pos.y, tg_pos.y, past, cap, hkv, h_kv, sg, lane);
        } else if (BITS == 8u && p.kv_mode == Q4_KV_MODE_Q84) {
            qsa_kv_quantize_g64_impl<4u>(v_src, vw, vs, vb, seq_l, b * seq_l + tg_pos.y, tg_pos.y, past, cap, hkv, h_kv, sg, lane);
        } else {
            qsa_kv_quantize_g64_impl<BITS>(v_src, vw, vs, vb, seq_l, b * seq_l + tg_pos.y, tg_pos.y, past, cap, hkv, h_kv, sg, lane);
        }
        return;
    }
    device uint*   dw = multi ? qsa_pick4(b, dst_w0, dst_w1, dst_w2, dst_w3) : dst_w0;
    device bfloat* ds = multi ? qsa_pick4(b, dst_s0, dst_s1, dst_s2, dst_s3) : dst_s0;
    if (BITS == 4u && p.kv_mode == QSA_KV_MODE_TQ4) {
        qsa_kv_quantize_tq4_impl(src, dw, ds, seq_l, b * seq_l + tg_pos.y, tg_pos.y, past, cap, hkv, tg_pos.x, sg, lane);
        return;
    }
    qsa_kv_quantize_g64_impl<BITS>(
        src, dw, ds,
        multi ? qsa_pick4(b, dst_b0, dst_b1, dst_b2, dst_b3) : dst_b0,
        seq_l, b * seq_l + tg_pos.y, tg_pos.y, past, cap, hkv, tg_pos.x, sg, lane
    );
}

#define QSA_KV_QUANT(NAME, BITS) \
    template [[host_name(#NAME)]] kernel void qwen4_kv_quantize_g64_entry<BITS>( \
        const device bfloat*, device uint*, device bfloat*, device bfloat*, constant QsaParams&, \
        device uint*, device bfloat*, device bfloat*, device uint*, device bfloat*, device bfloat*, \
        device uint*, device bfloat*, device bfloat*, constant QsaBatchMeta&, \
        const device bfloat*, device uint*, device bfloat*, device bfloat*, \
        device uint*, device bfloat*, device bfloat*, device uint*, device bfloat*, device bfloat*, \
        device uint*, device bfloat*, device bfloat*, uint, uint, uint3);
QSA_KV_QUANT(qwen4_kv_quantize_g64_q8, 8u)
QSA_KV_QUANT(qwen4_kv_quantize_g64_q4, 4u)
#undef QSA_KV_QUANT

// BF16 KV slab append for Layer 39 & MTP (kv_mode == 0).
// Dispatch: threadgroups = (hkv, seq_len, batch), threadsPerThreadgroup = (256, 1, 1)
kernel void qwen4_kv_write_bf16(
    const device bfloat* k_in [[buffer(0)]], const device bfloat* v_in [[buffer(1)]],
    device bfloat* k_cache0 [[buffer(2)]], device bfloat* v_cache0 [[buffer(3)]],
    constant QsaParams& p [[buffer(4)]],
    device bfloat* k_cache1 [[buffer(5)]], device bfloat* v_cache1 [[buffer(6)]],
    device bfloat* k_cache2 [[buffer(7)]], device bfloat* v_cache2 [[buffer(8)]],
    device bfloat* k_cache3 [[buffer(9)]], device bfloat* v_cache3 [[buffer(10)]],
    constant QsaBatchMeta& bm [[buffer(11)]],
    uint3 d2 [[thread_position_in_threadgroup]], uint3 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint d     = d2.x;
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b     = multi ? tg_pos.z : 0u;
    if (multi && b >= bm.batch) return;
    const uint seq_l = multi ? bm.seq_len : p.seq_len;
    const uint hkv   = (p.hkv > 0u) ? p.hkv : Q4_QSA_HKV;
    const uint h_kv  = tg_pos.x;
    const uint l     = tg_pos.y;
    if (l >= seq_l || h_kv >= hkv || d >= Q4_QSA_D) return;
    const uint past  = multi ? bm.past_lens[b] : p.past_len;
    const uint cap   = multi ? bm.kv_caps[b]   : p.kv_capacity;
    const size_t src_idx = (size_t(b * seq_l + l) * hkv + h_kv) * 256ul + d;
    const size_t dst_idx = (size_t(h_kv) * cap + size_t(past + l)) * 256ul + d;
    device bfloat* kc = multi ? qsa_pick4(b, k_cache0, k_cache1, k_cache2, k_cache3) : k_cache0;
    device bfloat* vc = multi ? qsa_pick4(b, v_cache0, v_cache1, v_cache2, v_cache3) : v_cache0;
    kc[dst_idx] = k_in[src_idx];
    vc[dst_idx] = v_in[src_idx];
}

// ============================================================================
// 5a. qwen4_qsa_score_small_l (L <= 4)
//     Hybrid single-PK-load multi-row indexer scorer (8 KiB TG mem = 4 TGs/core
//     on Apple7):
//       - L <= 2: vectorized 64-bit bf16x4 loads + FP32 dot4 (1.8-2.2x faster)
//       - L >= 3: coalesced simdgroup_half8x8 -> FP32 MMA with per-sg k_sh/c_sh
//                 aliasing (2.2x faster at L=4 @ 65K, 0-ULP exact on BF16).
//
//    Buffers:
//      [0] iq         : [L, 4, 128] bf16
//      [1] pk         : [NB, 128] bf16
//      [2] order_keys : [L, NB] uint32
//      [3] params     : constant QsaParams (seq_len=L <= 4, max_blocks=NB, idx_divisor=sqrt(128))
//    Dispatch:
//      threadgroups          = ((max_blocks + 255) / 256, 1, 1)
//      threadsPerThreadgroup = (256, 1, 1)
// ============================================================================

kernel void qwen4_qsa_score_small_l(
    const device bfloat*   iq         [[buffer(0)]],
    const device bfloat*   pk0        [[buffer(1)]],
    device uint*           order_keys [[buffer(2)]],
    constant QsaParams&    p          [[buffer(3)]],
    const device bfloat*   pk1        [[buffer(4)]],
    const device bfloat*   pk2        [[buffer(5)]],
    const device bfloat*   pk3        [[buffer(6)]],
    constant QsaBatchMeta& bm         [[buffer(7)]],
    uint2                  tid2       [[thread_position_in_threadgroup]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]],
    uint2                  tg_pos     [[threadgroup_position_in_grid]]
) {
    constexpr uint H     = Q4_QSA_IDX_HQ; // 4
    constexpr uint D_IDX = Q4_QSA_IDX_D;  // 128
    constexpr uint MAX_L = 4u;

    const uint tid   = tid2.x;
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint seq_b = multi ? tg_pos.y : 0u;
    if (multi && seq_b >= bm.batch) return;
    const uint rows  = min(multi ? bm.seq_len : p.seq_len, MAX_L);
    const uint stride_b = p.max_blocks;
    const uint max_b = multi ? bm.kv_caps[seq_b] : p.max_blocks;
    if (rows == 0u || max_b == 0u) return;
    const float div  = (p.idx_divisor > 0.0f) ? p.idx_divisor : 11.313708498984761f;

    const device bfloat* iq_s = iq + size_t(seq_b) * rows * H * D_IDX;
    const device bfloat* pk   = multi ? qsa_pick4(seq_b, pk0, pk1, pk2, pk3) : pk0;
    device uint* ok_s         = order_keys + size_t(seq_b) * rows * stride_b;

    threadgroup half q_sh[MAX_L * H][D_IDX]; // 4 KiB (aliases float[8][128] for L <= 2)
    threadgroup half k_sh[2][8][8][32];      // 8 KiB double-buffered (total 12 KiB <= 16 KiB)

    if (rows <= 2u) {
        threadgroup float (*tq)[D_IDX] = reinterpret_cast<threadgroup float (*)[D_IDX]>(q_sh);
        const uint tot_q4 = (rows * H * D_IDX) >> 2u;
        for (uint i = tid; i < tot_q4; i += 256u) {
            const uint m  = i >> 5u;
            const uint c4 = (i & 31u) << 2u;
            *reinterpret_cast<threadgroup float4*>(&tq[m][c4]) = q4_ld_bf16x4(iq_s + size_t(m) * D_IDX + c4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b = tg_pos.x * 256u + tid;
        if (b >= max_b) return;

        const device bfloat* kp = pk + size_t(b) * D_IDX;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (uint d = 0u; d < D_IDX; d += 4u) {
            const float4 kv = q4_ld_bf16x4(kp + d);
            a0 += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[0][d]));
            a1 += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[1][d]));
            a2 += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[2][d]));
            a3 += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[3][d]));
            if (rows == 2u) {
                b0 += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[4][d]));
                b1 += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[5][d]));
                b2 += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[6][d]));
                b3 += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[7][d]));
            }
        }
        const float tot0 = qsa_relu_nan(a0) + qsa_relu_nan(a1) + qsa_relu_nan(a2) + qsa_relu_nan(a3);
        ok_s[b] = qsa_order_key(metal::precise::divide(tot0, div));
        if (rows == 2u) {
            const float tot1 = qsa_relu_nan(b0) + qsa_relu_nan(b1) + qsa_relu_nan(b2) + qsa_relu_nan(b3);
            ok_s[size_t(stride_b) + b] = qsa_order_key(metal::precise::divide(tot1, div));
        }
        return;
    }

    // L = 3 or 4: coalesced 8-block hardware MMA (16 heads x 8 blocks per chunk).
    const uint tot_q4 = (rows * H * D_IDX) >> 2u;
    const uint max_q4 = (MAX_L * H * D_IDX) >> 2u;
    for (uint i = tid; i < max_q4; i += 256u) {
        const uint m  = i >> 5u;
        const uint c4 = (i & 31u) << 2u;
        *reinterpret_cast<threadgroup half4*>(&q_sh[m][c4]) =
            (i < tot_q4) ? qsa_ld_bf16x4_h(iq_s + size_t(m) * D_IDX + c4) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // c_sh aliases k_sh[0] (free immediately after step 3 reads k_sh[1]).
    threadgroup float (*c_sh)[16][8] = reinterpret_cast<threadgroup float (*)[16][8]>(&k_sh[0][0][0][0]);
    const uint b_sg   = tg_pos.x * 256u + sg * 32u;
    const uint u_base = lane >> 3u;
    const uint c4     = (lane & 7u) << 2u;

    for (uint chunk = 0u; chunk < 4u; ++chunk) {
        const uint b0    = b_sg + chunk * 8u;
        const uint b_cnt = (b0 < max_b) ? min(8u, max_b - b0) : 0u;
        const bool ok0   = (u_base < b_cnt);
        const bool ok1   = (u_base + 4u < b_cnt);

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint step = 0u; step < 4u; ++step) {
            const uint dk   = step * 32u;
            const uint slot = step & 1u;
            *reinterpret_cast<threadgroup half4*>(&k_sh[slot][sg][u_base][c4]) =
                ok0 ? qsa_ld_bf16x4_h(pk + size_t(b0 + u_base) * D_IDX + dk + c4) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&k_sh[slot][sg][u_base + 4u][c4]) =
                ok1 ? qsa_ld_bf16x4_h(pk + size_t(b0 + u_base + 4u) * D_IDX + dk + c4) : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 kf, qf0, qf1;
                simdgroup_load(kf,  &k_sh[slot][sg][0][j * 8u], 32ul, ulong2(0ul, 0ul), true);
                simdgroup_load(qf0, &q_sh[0][dk + j * 8u], D_IDX);
                simdgroup_multiply_accumulate(acc0, qf0, kf, acc0);
                simdgroup_load(qf1, &q_sh[8][dk + j * 8u], D_IDX);
                simdgroup_multiply_accumulate(acc1, qf1, kf, acc1);
            }
        }
        // Step 3's barrier already fenced all reads of k_sh[0]; store directly into c_sh (= k_sh[0]).
        simdgroup_store(acc0, &c_sh[sg][0][0], 8ul);
        simdgroup_store(acc1, &c_sh[sg][8][0], 8ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint r  = lane >> 3u;
        const uint bi = lane & 7u;
        if (r < rows && bi < b_cnt) {
            float total = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < H; ++h) {
                total = qsa_relu_nan(c_sh[sg][r * H + h][bi]) + total;
            }
            ok_s[size_t(r) * stride_b + (b0 + bi)] = qsa_order_key(metal::precise::divide(total, div));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 5b. qwen4_qsa_tiled_score_matmul (L > 4)
//     Single-pass hardware simdgroup_float8x8 tiled FP32 iq @ pk^T fused directly
//     with ReLU-head-sum + precise divide + IEEE uint32 order-key emission!
//     Zero intermediate [L, 4, NB] DRAM buffer.
//
//     Tile: 8 rows (32 Q vectors = 4 simdgroups x 8) x 32 blocks x K=128 (step 16).
//     Each simdgroup owns 2 rows (8 M-entries) x 32 blocks (4 x 8x8 accumulators).
//
//    Buffers:
//      [0] iq         : [L, 4, 128] bf16
//      [1] pk         : [NB, 128] bf16
//      [2] order_keys : [L, NB] uint32
//      [3] params     : constant QsaParams (seq_len=L, max_blocks=NB, idx_divisor=sqrt(128))
//    Dispatch:
//      threadgroups          = ((max_blocks + 31) / 32, (seq_len + 7) / 8, 1)
//      threadsPerThreadgroup = (128, 1, 1)
// ============================================================================

kernel void qwen4_qsa_tiled_score_matmul(
    const device bfloat*   iq         [[buffer(0)]],
    const device bfloat*   pk0        [[buffer(1)]],
    device uint*           order_keys [[buffer(2)]],
    constant QsaParams&    p          [[buffer(3)]],
    const device bfloat*   pk1        [[buffer(4)]],
    const device bfloat*   pk2        [[buffer(5)]],
    const device bfloat*   pk3        [[buffer(6)]],
    constant QsaBatchMeta& bm         [[buffer(7)]],
    const device int*      page_ids   [[buffer(8)]],
    uint2                  tid2       [[thread_position_in_threadgroup]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]],
    uint2                  tg_pos     [[threadgroup_position_in_grid]]
) {
    const uint tid = tid2.x;
    constexpr uint H      = Q4_QSA_IDX_HQ; // 4
    constexpr uint D_IDX  = Q4_QSA_IDX_D;  // 128
    constexpr uint TILE_L = 8u;
    constexpr uint TILE_B = 32u;
    constexpr uint TILE_K = 16u;

    // 6 KiB unified TG workspace shared across Quest-RoPE Stage 1/2 and linear tiled matmul.
    threadgroup uint tg_mem[1536];

    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;

    // Quest-RoPE Stage 1: Score super-pages via exact RoPE-aware upper bound (box_r + qr*rmax).
    // Dispatch: TG = (128, 1, 1), gx = ceil(max_pages / 4), gy = multi ? B : ceil(L / 4).
    if ((p.flags & QSA_FLAG_QUEST_SCORE_PAGES) != 0u) {
        const uint seq_b       = multi ? tg_pos.y : 0u;
        if (multi && seq_b >= bm.batch) return;
        const uint row_base    = multi ? 0u : (tg_pos.y * 4u);
        const uint total_l     = multi ? bm.seq_len : p.seq_len;
        if (!multi && row_base >= total_l) return;
        const uint tile_rows   = multi ? min(4u, bm.seq_len) : min(4u, total_l - row_base);
        const uint iq_base_row = multi ? (seq_b * bm.seq_len) : row_base;
        const uint stride_p    = p.max_blocks;
        const uint n_pages_seq = multi
            ? ((bm.kv_caps[seq_b] + QSA_QUEST_PAGE_BLOCKS - 1u) / QSA_QUEST_PAGE_BLOCKS)
            : stride_p;
        const uint page        = tg_pos.x * 4u + sg;
        const bool valid_p     = (page < n_pages_seq);
        const device bfloat* pb = multi ? qsa_pick4(seq_b, pk0, pk1, pk2, pk3) : pk0;

        float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;
        float mx0 = 0.0f, mx1 = 0.0f, mx2 = 0.0f, mx3 = 0.0f;
        float rmax = 0.0f;
        if (valid_p) {
            const device bfloat* bp = pb + size_t(page) * QSA_QUEST_PAGE_ELEMS;
            mn0  = float(bp[lane]);        mn1  = float(bp[lane + 32u]);
            mn2  = float(bp[lane + 64u]);  mn3  = float(bp[lane + 96u]);
            mx0  = float(bp[128u + lane]); mx1  = float(bp[160u + lane]);
            mx2  = float(bp[192u + lane]); mx3  = float(bp[224u + lane]);
            rmax = float(bp[256u + lane]);
        }

        // Precompute box midpoint + half-span once per super-page:
        //   rotary pair (d, d+32): c_r + 0.15 * (min(box_r, qr*rmax) - c_r)
        //   pass-through (64..127): q*mid + |q|*(0.15*rad)
        // Eliminates d=128 L_inf hypercube corner inflation while preserving 1-block needle sensitivity.
        const float mid0  = 0.5f * (mn0 + mx0), mid1  = 0.5f * (mn1 + mx1);
        const float mid2  = 0.5f * (mn2 + mx2), mid3  = 0.5f * (mn3 + mx3);
        const float rad0  = 0.5f * (mx0 - mn0), rad1  = 0.5f * (mx1 - mn1);
        const float rad2s = 0.075f * (mx2 - mn2), rad3s = 0.075f * (mx3 - mn3);

        threadgroup half4* q_s  = reinterpret_cast<threadgroup half4*>(tg_mem);
        threadgroup float* qr_s = reinterpret_cast<threadgroup float*>(tg_mem + 1024u);
        const uint tot_q = tile_rows * H * 32u;
        for (uint idx = tid; idx < tot_q; idx += 128u) {
            const uint mh = idx >> 5u;
            const uint dl = idx & 31u;
            const device bfloat* qp = iq + size_t(iq_base_row * H + mh) * D_IDX;
            const float f0 = float(qp[dl]), f1 = float(qp[dl + 32u]);
            const float f2 = float(qp[dl + 64u]), f3 = float(qp[dl + 96u]);
            q_s[idx] = half4(f0, f1, f2, f3);
            qr_s[idx] = metal::sqrt(fma(f0, f0, f1 * f1));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!valid_p) return;
        const float div = (p.idx_divisor > 0.0f) ? p.idx_divisor : 11.313708498984761f;
        for (uint ql = 0u; ql < tile_rows; ++ql) {
            float total = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < H; ++h) {
                const uint si   = (ql * H + h) * 32u + lane;
                const float4 qf = float4(q_s[si]);
                const float qr  = qr_s[si];
                const float c_r   = fma(qf.x, mid0, qf.y * mid1);
                const float box_r = fma(metal::abs(qf.x), rad0, fma(metal::abs(qf.y), rad1, c_r));
                const float u_r   = min(box_r, qr * rmax);
                const float rot_s = fma(0.15f, u_r - c_r, c_r);
                const float p2_s  = fma(qf.z, mid2, metal::abs(qf.z) * rad2s);
                const float p3_s  = fma(qf.w, mid3, metal::abs(qf.w) * rad3s);
                const float d     = simd_sum(rot_s + p2_s + p3_s);
                total += qsa_relu_nan(d);
            }
            if (lane == 0u) {
                order_keys[size_t(iq_base_row + ql) * stride_p + page] =
                    qsa_order_key(metal::precise::divide(total, div));
            }
        }
        return;
    }

    // Quest-RoPE Stage 2: Exact dot scoring over k_pages * 16 candidate blocks per query row.
    // Dispatch: TG = (128, 1, 1), gx = ceil(n_cand / 16), gy = total_rows.
    if ((p.flags & QSA_FLAG_QUEST_SCORE_CAND) != 0u) {
        const uint row        = tg_pos.y;
        const uint total_rows = multi ? (bm.batch * bm.seq_len) : p.seq_len;
        if (row >= total_rows) return;
        const uint seq_b      = multi ? (row / bm.seq_len) : 0u;
        const uint local_r    = multi ? (row % bm.seq_len) : row;
        const uint past       = multi ? bm.past_lens[seq_b] : p.past_len;
        const uint R          = (p.compress_ratio > 0u) ? p.compress_ratio : Q4_QSA_IDX_RATIO;
        const uint n_blk_row  = (past + local_r + 1u) / R;
        const uint k_pages    = (p.block_topk > 0u) ? p.block_topk : 128u;
        const uint n_cand     = p.max_blocks;
        const device bfloat* pk = multi ? qsa_pick4(seq_b, pk0, pk1, pk2, pk3) : pk0;

        threadgroup float4* q_s = reinterpret_cast<threadgroup float4*>(tg_mem);
        const uint qh = tid >> 5u;
        const uint ql = tid & 31u;
        q_s[tid] = q4_ld_bf16x4(iq + (size_t(row) * H + qh) * D_IDX + ql * 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint c0 = tg_pos.x * 16u + sg * 4u;
        if (c0 >= n_cand) return;
        const int  raw_pid    = page_ids[size_t(row) * k_pages + (c0 >> 4u)];
        const bool page_ok    = (raw_pid >= 0);
        const uint pid        = page_ok ? uint(raw_pid) : 0u;
        const uint in_pg_base = c0 & 15u;

        float4 kv[4];
        bool ok[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint ci  = c0 + j;
            const uint blk = (pid << 4u) | (in_pg_base + j);
            ok[j] = page_ok && (ci < n_cand) && (blk < n_blk_row);
            kv[j] = ok[j] ? q4_ld_bf16x4(pk + size_t(blk) * D_IDX + lane * 4u) : float4(0.0f);
        }

        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (uint h = 0u; h < H; ++h) {
            const float4 qf = q_s[h * 32u + lane];
            t0 += qsa_relu_nan(simd_sum(dot(qf, kv[0])));
            t1 += qsa_relu_nan(simd_sum(dot(qf, kv[1])));
            t2 += qsa_relu_nan(simd_sum(dot(qf, kv[2])));
            t3 += qsa_relu_nan(simd_sum(dot(qf, kv[3])));
        }
        if (lane == 0u) {
            const float div = (p.idx_divisor > 0.0f) ? p.idx_divisor : 11.313708498984761f;
            const float ts[4] = { t0, t1, t2, t3 };
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint ci = c0 + j;
                if (ci < n_cand) {
                    uint key = 0u;
                    if (ok[j]) {
                        const uint raw_k = qsa_order_key(metal::precise::divide(ts[j], div));
                        key = (raw_k == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (raw_k + 1u);
                    }
                    order_keys[size_t(row) * n_cand + ci] = key;
                }
            }
        }
        return;
    }

    const uint rows     = p.seq_len;
    const uint max_b    = p.max_blocks;
    const uint blk_base = tg_pos.x * TILE_B;
    const uint row_base = tg_pos.y * TILE_L;
    if (blk_base >= max_b || row_base >= rows) return;

    const float div = (p.idx_divisor > 0.0f) ? p.idx_divisor : 11.313708498984761f;

    threadgroup half  (*q_sh)[TILE_K] = reinterpret_cast<threadgroup half  (*)[TILE_K]>(tg_mem);
    threadgroup half  (*k_sh)[TILE_K] = reinterpret_cast<threadgroup half  (*)[TILE_K]>(tg_mem + 256u);
    threadgroup float (*c_sh)[TILE_B] = reinterpret_cast<threadgroup float (*)[TILE_B]>(tg_mem + 512u);

    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint nb = 0u; nb < 4u; ++nb) {
        acc[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint total_m = rows * H;
    const uint m_base_tg = row_base * H;

    // 128 threads load 32 x 16 = 512 halfs (4 contiguous BF16->half per thread).
    const uint load_row = tid >> 2u;         // 0..31
    const uint load_col = (tid & 3u) << 2u;  // 0, 4, 8, 12
    const uint m_abs = m_base_tg + load_row;
    const uint b_abs_load = blk_base + load_row;
    const bool m_valid = (m_abs < total_m);
    const bool b_valid = (b_abs_load < max_b);

    for (uint k0 = 0u; k0 < D_IDX; k0 += TILE_K) {
        *reinterpret_cast<threadgroup half4*>(&q_sh[load_row][load_col]) =
            m_valid ? qsa_ld_bf16x4_h(iq + size_t(m_abs) * D_IDX + k0 + load_col) : half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(&k_sh[load_row][load_col]) =
            b_valid ? qsa_ld_bf16x4_h(pk0 + size_t(b_abs_load) * D_IDX + k0 + load_col) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < TILE_K; kk += 8u) {
            simdgroup_half8x8 a_frag;
            simdgroup_load(a_frag, &q_sh[sg * 8u][kk], TILE_K);
            #pragma unroll
            for (uint nb = 0u; nb < 4u; ++nb) {
                simdgroup_half8x8 b_frag;
                simdgroup_load(b_frag, &k_sh[nb * 8u][kk], TILE_K, ulong2(0ul, 0ul), true);
                simdgroup_multiply_accumulate(acc[nb], a_frag, b_frag, acc[nb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store simdgroup 8x32 partial block scores into c_sh and fuse ReLU + head-sum + order_key.
    #pragma unroll
    for (uint nb = 0u; nb < 4u; ++nb) {
        simdgroup_store(acc[nb], &c_sh[sg * 8u][nb * 8u], TILE_B);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b_out = blk_base + lane;
    if (b_out < max_b) {
        #pragma unroll
        for (uint lr = 0u; lr < 2u; ++lr) {
            const uint r_out = row_base + sg * 2u + lr;
            if (r_out < rows) {
                const uint m_local = sg * 8u + lr * H;
                float total = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < H; ++h) {
                    total = qsa_relu_nan(c_sh[m_local + h][lane]) + total;
                }
                const float sc = metal::precise::divide(total, div);
                order_keys[size_t(r_out) * max_b + b_out] = qsa_order_key(sc);
            }
        }
    }
}

// ============================================================================
// 5c. qwen4_qsa_radix_keys
//     TG=1024 3-pass (11+11+10 bit) radix top-512 selector with MLX-exact
//     high-index tie-breaking + early exit + 1-barrier contiguous-chunk bitmask
//     emission + causal tail tokens (safe dense guard when n <= K).
//     2.3-2.9x faster than 4-pass 8-bit at 65K with 100% bit-exact parity.
//
//    Buffers:
//      [0] order_keys : [L, max_blocks] uint32
//      [1] tokens     : [L, max_sel] int32   (max_sel = 2051)
//      [2] row_lens   : [L] int32
//      [3] params     : constant QsaParams
//    Dispatch:
//      threadgroups          = (1, seq_len, 1)
//      threadsPerThreadgroup = (1024, 1, 1)
// ============================================================================

kernel void qwen4_qsa_radix_keys(
    const device uint*     order_keys [[buffer(0)]],
    device int*            tokens     [[buffer(1)]],
    device int*            row_lens   [[buffer(2)]],
    constant QsaParams&    p          [[buffer(3)]],
    constant QsaBatchMeta& bm         [[buffer(4)]],
    const device int*      page_ids   [[buffer(5)]],
    uint2                  tid2       [[thread_position_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint2                  tg_pos     [[threadgroup_position_in_grid]]
) {
    const uint tid   = tid2.x;
    constexpr uint TG = 1024u;
    const uint row   = tg_pos.y;
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const bool is_page_topk = (p.flags & QSA_FLAG_QUEST_PAGE_TOPK) != 0u;
    const bool is_cand_topk = (p.flags & QSA_FLAG_QUEST_CAND_TOPK) != 0u;
    const uint total_rows = multi ? (bm.batch * bm.seq_len) : p.seq_len;
    if (row >= total_rows) return;

    const uint R       = (p.compress_ratio > 0u) ? p.compress_ratio : Q4_QSA_IDX_RATIO;
    const uint K       = (p.block_topk > 0u) ? p.block_topk : Q4_QSA_IDX_TOPK;
    const uint max_sel = (p.max_sel > 0u) ? p.max_sel : (K * R + R - 1u);
    const uint max_b   = p.max_blocks;

    const uint seq_b   = multi ? (row / bm.seq_len) : 0u;
    const uint local_r = multi ? (row % bm.seq_len) : row;
    const uint past    = multi ? bm.past_lens[seq_b] : p.past_len;

    const uint key_tokens = past + local_r + 1u;
    const uint n_blk_row  = key_tokens / R;
    const uint tail       = is_page_topk ? 0u : (key_tokens - n_blk_row * R);
    const uint n          = is_page_topk
        ? ((n_blk_row + QSA_QUEST_PAGE_BLOCKS - 1u) / QSA_QUEST_PAGE_BLOCKS)
        : (is_cand_topk ? max_b : n_blk_row);

    device int* out_row = tokens + size_t(row) * max_sel;

    // Safe dense fallback if a mixed chunk row has <= K complete blocks (or <= K super-pages).
    if (n <= K) {
        if (is_page_topk) {
            for (uint t = tid; t < K; t += TG) {
                out_row[t] = (t < n) ? int(t) : -1;
            }
            return;
        }
        if (!is_cand_topk) {
            const uint lim = min(key_tokens, max_sel);
            for (uint t = tid; t < lim; t += TG) {
                out_row[t] = int(t);
            }
            if (tid == 0u) {
                row_lens[row] = int(lim);
            }
            return;
        }
    }

    const device uint* rkeys = order_keys + size_t(row) * max_b;
    threadgroup atomic_uint hist[2048];
    threadgroup uint sg_totals[32];
    threadgroup uint decided[3];

    uint prefix     = 0u;
    uint remaining  = K;
    uint shift_done = 0u;
    uint bucket_cnt = n;

    constexpr uint SHIFTS[3] = { 21u, 10u, 0u };
    constexpr uint BITS[3]   = { 11u, 11u, 10u };

    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint shift  = SHIFTS[pass];
        const uint bits   = BITS[pass];
        const uint n_bins = 1u << bits;
        const uint mask   = n_bins - 1u;

        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        if (n_bins > 1024u) {
            atomic_store_explicit(&hist[tid + 1024u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pass == 0u) {
            for (uint base = 0u; base < n; base += TG) {
                const uint e    = base + tid;
                const bool in_b = (e < n);
                const uint bkt  = in_b ? (rkeys[e] >> 21u) : 0xFFFFu;
                const uint b0   = simd_broadcast_first(bkt);
                if (simd_all(in_b && bkt == b0)) {
                    if (lane == 0u) {
                        atomic_fetch_add_explicit(&hist[b0], 32u, memory_order_relaxed);
                    }
                } else if (in_b) {
                    atomic_fetch_add_explicit(&hist[bkt], 1u, memory_order_relaxed);
                }
            }
        } else {
            const uint p_shift = shift + bits;
            for (uint e = tid; e < n; e += TG) {
                const uint kv = rkeys[e];
                if ((kv >> p_shift) == prefix) {
                    atomic_fetch_add_explicit(&hist[(kv >> shift) & mask], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel 2-level descending bucket scan across all 32 simdgroups.
        const uint per_lane = (n_bins > 1024u) ? 2u : 1u;
        const uint b_lo     = (sg * 32u + lane) * per_lane;
        const uint v0       = atomic_load_explicit(&hist[b_lo], memory_order_relaxed);
        const uint v1       = (per_lane == 2u) ? atomic_load_explicit(&hist[b_lo + 1u], memory_order_relaxed) : 0u;
        const uint owned_l  = v0 + v1;
        const uint sg_sum   = simd_sum(owned_l);
        if (lane == 0u) {
            sg_totals[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tv          = sg_totals[lane];
        const uint sg_above    = simd_sum(tv) - simd_prefix_inclusive_sum(tv);
        const uint my_sg_above = simd_shuffle(sg_above, sg);
        if (my_sg_above < remaining && remaining <= my_sg_above + sg_sum) {
            const uint lane_above = my_sg_above + (sg_sum - simd_prefix_inclusive_sum(owned_l));
            if (lane_above < remaining && remaining <= lane_above + owned_l) {
                if (per_lane == 2u && lane_above + v1 >= remaining) {
                    decided[0] = (prefix << bits) | (b_lo + 1u);
                    decided[1] = remaining - lane_above;
                    decided[2] = v1;
                } else {
                    const uint acc_hi = (per_lane == 2u) ? (lane_above + v1) : lane_above;
                    decided[0] = (prefix << bits) | b_lo;
                    decided[1] = remaining - acc_hi;
                    decided[2] = v0;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix     = decided[0];
        remaining  = decided[1];
        bucket_cnt = decided[2];
        shift_done = shift;
        if (bucket_cnt == remaining) break;
    }

    const uint threshold = prefix << shift_done;
    const uint skip      = bucket_cnt - remaining;

    // Contiguous-chunk bitmask emission: 1 TG barrier (skip == 0) or 2 (skip > 0) up to 131K ctx!
    uint tie_carry = 0u;
    uint out_carry = 0u;
    constexpr uint MACRO_SPAN = TG * 32u;
    for (uint m_base = 0u; m_base < n; m_base += MACRO_SPAN) {
        const uint m_n    = min(MACRO_SPAN, n - m_base);
        const uint chunk  = (m_n + TG - 1u) / TG;
        const uint e_beg  = m_base + tid * chunk;
        const uint e_end  = min(e_beg + chunk, m_base + m_n);
        const uint my_len = (e_beg < e_end) ? (e_end - e_beg) : 0u;

        uint hit_mask = 0u;
        if (skip == 0u) {
            for (uint k = 0u; k < my_len; ++k) {
                if (rkeys[e_beg + k] >= threshold) {
                    hit_mask |= (1u << k);
                }
            }
        } else {
            uint gt_mask = 0u;
            uint eq_mask = 0u;
            for (uint k = 0u; k < my_len; ++k) {
                const uint kv = rkeys[e_beg + k];
                if (kv > threshold) {
                    gt_mask |= (1u << k);
                } else if (kv == threshold) {
                    eq_mask |= (1u << k);
                }
            }
            const uint my_ties = popcount(eq_mask);
            const uint st      = simd_sum(my_ties);
            if (lane == 0u) sg_totals[sg] = st;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint tv = sg_totals[lane];
            const uint t_start = tie_carry
                + simd_shuffle(simd_prefix_exclusive_sum(tv), sg)
                + simd_prefix_exclusive_sum(my_ties);
            tie_carry += simd_sum(tv);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (t_start >= skip) {
                hit_mask = gt_mask | eq_mask;
            } else if (t_start + my_ties <= skip) {
                hit_mask = gt_mask;
            } else {
                uint drop = skip - t_start;
                uint tm   = eq_mask;
                while (drop > 0u) {
                    tm &= (tm - 1u);
                    --drop;
                }
                hit_mask = gt_mask | tm;
            }
        }

        const uint my_hits = popcount(hit_mask);
        const uint sh      = simd_sum(my_hits);
        if (lane == 0u) sg_totals[sg] = sh;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hv = sg_totals[lane];
        uint h_rank = out_carry
            + simd_shuffle(simd_prefix_exclusive_sum(hv), sg)
            + simd_prefix_exclusive_sum(my_hits);
        out_carry += simd_sum(hv);

        while (hit_mask != 0u) {
            const uint k     = ctz(hit_mask);
            hit_mask        &= (hit_mask - 1u);
            const uint idx_e = e_beg + k;
            if (is_page_topk) {
                out_row[h_rank] = int(idx_e);
            } else {
                uint blk_id = idx_e;
                if (is_cand_topk) {
                    const uint k_pages = (bm._pad0 > 0u) ? bm._pad0 : 128u;
                    const uint pid     = uint(page_ids[size_t(row) * k_pages + (idx_e >> 4u)]);
                    blk_id             = (pid << 4u) | (idx_e & 15u);
                }
                const uint base_t = blk_id * R;
                const uint out_p  = h_rank * R;
                for (uint r = 0u; r < R; ++r) {
                    out_row[out_p + r] = int(base_t + r);
                }
            }
            h_rank += 1u;
        }
        if (m_base + MACRO_SPAN < n) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!is_page_topk) {
        if (tid < tail) {
            out_row[K * R + tid] = int(n_blk_row * R + tid);
        }
        if (tid == 0u) {
            row_lens[row] = int(K * R + tail);
        }
    }
}

// ============================================================================
// 6 & 7. Universal TILE_T=64 Zero-Extra-Barrier Mixed-Precision MMA64 SDPA
//        Kernels (Quantized Q8, Q4, Asymmetric K8/V4, and BF16)
//        + Split-K P1 / Single-Pass Sparse / Direct / Dense Prefill + Gate
//
// Design (Apple7+ 3x-occupancy decode/verify & prefill architecture):
//   - Dispatch grid unchanged: (n_splits, L * hkv, 1) for P1, (L, hkv, 1) for SP/Dense,
//     TG = (256, 1, 1) = 8 simdgroups.
//   - Mixed-precision simdgroup_half8x8 inputs -> simdgroup_float8x8 FP32 accumulators
//     (BF16's 7 mantissa bits embed 0-ULP exactly into FP16's 10 mantissa bits).
//   - Self-local bank-swizzled s_acc store into private sg_buf[sg] (512 B) eliminates
//     separate s_sh[8][64] (2 KiB) with ZERO extra threadgroup_barriers (3 total / 64 keys)
//     and ZERO bank conflicts in Phase 2 Softmax.
//   - Padded probability rows avoid bank conflicts during Phase 3. Coalesced
//     64-bit K_s/K_b loads + ushort4 Q4 unpack cut quant ALU; 2-half epilogue aliases q_sh.
//   - The dense prefill kernels reserve 520 half words per query head.
//     Split-K and sparse kernels reserve just one 72-word tile per head.
// ============================================================================

template <bool DENSE, bool IS_P1, uint K_BITS, uint V_BITS, bool IS_TQ4 = false>
static inline void qsa_sdpa_mma64_impl(
    const device bfloat* Q,
    const device uint*   K_w,
    const device bfloat* K_s,
    const device bfloat* K_b,
    const device uint*   V_w,
    const device bfloat* V_s,
    const device bfloat* V_b,
    const device bfloat* K_bf,
    const device bfloat* V_bf,
    const device int*    idx,
    const device int*    row_lens,
    const device bfloat* Gate,
    device bfloat*       Out,
    device float*        O_part,
    device float*        M_part,
    device float*        L_part,
    constant QsaParams&  p,
    uint                 q_row_off,
    uint                 seq_l,
    uint                 past_len,
    uint                 kv_cap,
    threadgroup half     (*q_sh)[256],
    threadgroup half     (*sg_buf)[8][8][32],
    threadgroup half     (*p_sh)[DENSE ? 512u : 72u],
    threadgroup float    (*a_diag)[8],
    threadgroup uint*    src_t_sh,
    threadgroup uint*    rescale_sh,
    uint                 tid,
    uint                 sg,
    uint                 lane,
    uint2                tg_pos,
    uint2                tg_cnt
) {
    #pragma clang fp contract(off)
    constexpr uint D        = Q4_QSA_D;   // 256
    constexpr uint GQA      = Q4_QSA_GQA; // 8
    constexpr uint TILE_T   = 64u;
    constexpr bool DB_SG    = !DENSE;     // Double-buffered sg_buf[2] (13.98 KiB <= 16 KiB) halves barriers!
    constexpr uint P_STRIDE = DENSE ? 512u : 72u;
    constexpr uint KW_STR   = (K_BITS == 8u) ? 64u : 32u;
    constexpr uint VW_STR   = (V_BITS == 8u) ? 64u : 32u;

    const uint hkv  = (p.hkv > 0u) ? p.hkv : Q4_QSA_HKV;
    const uint sp   = IS_P1 ? tg_pos.x : 0u;
    const uint n_sp = IS_P1 ? tg_cnt.x : 1u;
    const uint l    = IS_P1 ? (tg_pos.y / hkv) : tg_pos.x;
    const uint h_kv = IS_P1 ? (tg_pos.y % hkv) : tg_pos.y;
    if (l >= seq_l || h_kv >= hkv) return;

    const uint hq      = hkv * GQA;
    const float sc_raw = (p.attn_scale > 0.0f) ? p.attn_scale : 0.0625f;
    // Round dense scores before converting from natural to base-2 exponentials.
    constexpr float exp_scale = DENSE ? Q4_LOG2E : 1.0f;
    const float sc_q = DENSE ? sc_raw : sc_raw * Q4_LOG2E;

    const uint abs_l = q_row_off + l;
    if (IS_TQ4) {
        // Rotate Q in-place per 64-dim group via zero-SRAM FWHT-64 (H^T = H -> dot(Hq, Hk) = dot(q, k)).
        const device bfloat* qp = Q + (size_t(abs_l) * hq + (h_kv * GQA + sg)) * D;
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint base = g * 64u + lane * 2u;
            float a = float(qp[base]) * sc_q;
            float b = float(qp[base + 1u]) * sc_q;
            qsa_tq4_fwd64(a, b, lane);
            q_sh[sg][base]      = half(a);
            q_sh[sg][base + 1u] = half(b);
        }
    } else {
        const uint qh  = tid >> 5u;         // 0..7
        const uint col = (tid & 31u) << 3u; // 0, 8, .., 248
        const device bfloat* qp = Q + (size_t(abs_l) * hq + (h_kv * GQA + qh)) * D + col;
        *reinterpret_cast<threadgroup half4*>(&q_sh[qh][col])      = half4(q4_ld_bf16x4(qp)      * sc_q);
        *reinterpret_cast<threadgroup half4*>(&q_sh[qh][col + 4u]) = half4(q4_ld_bf16x4(qp + 4u) * sc_q);
    }

    simdgroup_float8x8 o_frag[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        o_frag[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint t_beg = 0u;
    uint lim   = 0u;
    const uint N_sel = p.max_sel;
    if (DENSE) {
        uint rlen = past_len + l + 1u;
        if (kv_cap > 0u) rlen = min(rlen, kv_cap);
        lim = rlen;
    } else {
        const uint rlen = min(N_sel, uint(row_lens[abs_l]));
        if (IS_P1) {
            const uint chunk = (N_sel + n_sp - 1u) / n_sp;
            t_beg = sp * chunk;
            lim   = min(t_beg + chunk, rlen);
        } else {
            lim = rlen;
        }
    }

    const size_t h_off_tok = size_t(h_kv) * kv_cap;
    const size_t kh_w_base = h_off_tok * KW_STR;
    const size_t vh_w_base = h_off_tok * VW_STR;
    const size_t sb_base   = h_off_tok * 4ul;
    const size_t bf_base   = h_off_tok * D;

    float m_i = -INFINITY;
    float l_i = 0.0f;

    // Self-local bank-swizzled s_acc pointer inside sg_buf[0][sg] (free after step 7 reads sg_buf[1] when DB_SG).
    threadgroup float* my_s_dst = reinterpret_cast<threadgroup float*>(&sg_buf[0][sg][0][0]) + (sg & 3u) * 8u;
    const uint kb0 = lane >> 3u;
    const uint kb1 = kb0 + 4u;
    const uint ko  = lane & 7u;
    const threadgroup float* s_rd0 = reinterpret_cast<const threadgroup float*>(&sg_buf[0][kb0][0][0]) + (kb0 & 3u) * 8u + sg * 8u + ko;
    const threadgroup float* s_rd1 = reinterpret_cast<const threadgroup float*>(&sg_buf[0][kb1][0][0]) + (kb1 & 3u) * 8u + sg * 8u + ko;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = t_beg; pos < lim; pos += TILE_T) {
        const uint cnt = min(TILE_T, lim - pos);

        if (!DENSE) {
            if (tid < TILE_T) {
                src_t_sh[tid] = (tid < cnt) ? uint(idx[size_t(abs_l) * N_sel + pos + tid]) : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ---- Phase 1: QK^T (uniform threadgroup_barrier required on Apple7) ----
        const uint k_off = sg * 8u;
        const bool sg_active = (k_off < cnt);
        const uint k_cnt = sg_active ? min(8u, cnt - k_off) : 0u;
        {
            simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            if (K_BITS == 16u) {
                const uint u_base = lane >> 3u;        // 0..3
                const uint c4     = (lane & 7u) << 2u; // 0,4,..,28
                const bool u0_ok  = (u_base < k_cnt);
                const bool u1_ok  = (u_base + 4u < k_cnt);
                const uint t0 = u0_ok ? (DENSE ? (pos + k_off + u_base)      : src_t_sh[k_off + u_base])      : 0u;
                const uint t1 = u1_ok ? (DENSE ? (pos + k_off + u_base + 4u) : src_t_sh[k_off + u_base + 4u]) : 0u;
                const size_t k0_base = bf_base + size_t(t0) * D;
                const size_t k1_base = bf_base + size_t(t1) * D;
                for (uint step = 0u; step < 8u; ++step) {
                    const uint dk   = step * 32u;
                    const uint slot = DB_SG ? (step & 1u) : 0u;
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base][c4]) =
                        u0_ok ? qsa_ld_bf16x4_h(K_bf + k0_base + dk + c4) : half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base + 4u][c4]) =
                        u1_ok ? qsa_ld_bf16x4_h(K_bf + k1_base + dk + c4) : half4(0.0h);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_half8x8 qf, kf;
                        simdgroup_load(qf, &q_sh[0][dk + j * 8u], D);
                        simdgroup_load(kf, &sg_buf[slot][sg][0][j * 8u], 32ul, ulong2(0ul, 0ul), true);
                        simdgroup_multiply_accumulate(s_acc, qf, kf, s_acc);
                    }
                    if (!DB_SG) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else if (K_BITS == 8u) {
                const uint u_base = lane >> 3u;
                const uint w_loc  = lane & 7u;
                const bool u0_ok  = (u_base < k_cnt);
                const bool u1_ok  = (u_base + 4u < k_cnt);
                const uint t0 = u0_ok ? (DENSE ? (pos + k_off + u_base)      : src_t_sh[k_off + u_base])      : 0u;
                const uint t1 = u1_ok ? (DENSE ? (pos + k_off + u_base + 4u) : src_t_sh[k_off + u_base + 4u]) : 0u;
                const size_t w0_base  = kh_w_base + size_t(t0) * 64ul;
                const size_t w1_base  = kh_w_base + size_t(t1) * 64ul;
                const float4 ks0  = u0_ok ? q4_ld_bf16x4(K_s + sb_base + size_t(t0) * 4ul) : float4(0.0f);
                const float4 kb0v = u0_ok ? q4_ld_bf16x4(K_b + sb_base + size_t(t0) * 4ul) : float4(0.0f);
                const float4 ks1  = u1_ok ? q4_ld_bf16x4(K_s + sb_base + size_t(t1) * 4ul) : float4(0.0f);
                const float4 kb1v = u1_ok ? q4_ld_bf16x4(K_b + sb_base + size_t(t1) * 4ul) : float4(0.0f);
                #pragma unroll
                for (uint g = 0u; g < 4u; ++g) {
                    const float sc0 = ks0[g], bi0 = kb0v[g];
                    const float sc1 = ks1[g], bi1 = kb1v[g];
                    #pragma unroll
                    for (uint sub = 0u; sub < 2u; ++sub) {
                        const uint dk    = g * 64u + sub * 32u;
                        const uint w_idx = g * 16u + sub * 8u + w_loc;
                        const uint slot  = DB_SG ? sub : 0u;
                        *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base][w_loc * 4u]) =
                            u0_ok ? qsa_tile_kv<DENSE>(fma(q4_q8_unpack_swar(K_w[w0_base + w_idx]), sc0, bi0)) : half4(0.0h);
                        *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base + 4u][w_loc * 4u]) =
                            u1_ok ? qsa_tile_kv<DENSE>(fma(q4_q8_unpack_swar(K_w[w1_base + w_idx]), sc1, bi1)) : half4(0.0h);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            simdgroup_half8x8 qf, kf;
                            simdgroup_load(qf, &q_sh[0][dk + j * 8u], D);
                            simdgroup_load(kf, &sg_buf[slot][sg][0][j * 8u], 32ul, ulong2(0ul, 0ul), true);
                            simdgroup_multiply_accumulate(s_acc, qf, kf, s_acc);
                        }
                        if (!DB_SG) threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            } else {
                const uint u_loc = lane >> 2u;
                const uint w_loc = lane & 3u;
                const bool u_ok  = (u_loc < k_cnt);
                const uint t0 = u_ok ? (DENSE ? (pos + k_off + u_loc) : src_t_sh[k_off + u_loc]) : 0u;
                const size_t w0_base = kh_w_base + size_t(t0) * 32ul;
                const float4 ks0  = u_ok ? q4_ld_bf16x4(K_s + sb_base + size_t(t0) * 4ul) : float4(0.0f);
                const float4 kb0v = (!IS_TQ4 && u_ok) ? q4_ld_bf16x4(K_b + sb_base + size_t(t0) * 4ul) : float4(0.0f);
                #pragma unroll
                for (uint g = 0u; g < 4u; ++g) {
                    const float sc0 = ks0[g], bi0 = kb0v[g];
                    #pragma unroll
                    for (uint sub = 0u; sub < 2u; ++sub) {
                        const uint dk    = g * 64u + sub * 32u;
                        const uint w_idx = g * 8u + sub * 4u + w_loc;
                        const uint slot  = DB_SG ? sub : 0u;
                        if (u_ok) {
                            if (IS_TQ4) {
                                qsa_unpack_tq4_h<DENSE>(K_w[w0_base + w_idx], sc0, &sg_buf[slot][sg][u_loc][w_loc * 8u]);
                            } else {
                                qsa_unpack_q4_h<DENSE>(K_w[w0_base + w_idx], sc0, bi0, &sg_buf[slot][sg][u_loc][w_loc * 8u]);
                            }
                        } else {
                            *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_loc][w_loc * 8u])      = half4(0.0h);
                            *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_loc][w_loc * 8u + 4u]) = half4(0.0h);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            simdgroup_half8x8 qf, kf;
                            simdgroup_load(qf, &q_sh[0][dk + j * 8u], D);
                            simdgroup_load(kf, &sg_buf[slot][sg][0][j * 8u], 32ul, ulong2(0ul, 0ul), true);
                            simdgroup_multiply_accumulate(s_acc, qf, kf, s_acc);
                        }
                        if (!DB_SG) threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            // When DB_SG is true, step 7's barrier already fenced sg_buf[0] reads; store directly.
            if (sg_active) {
                simdgroup_store(s_acc, my_s_dst, 8ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Dense rows up to 512 keys fit in the padded probability buffer.
        // Longer rows, sparse attention and split-K use online softmax.
        const bool full = DENSE && lim <= 512u;
        if (full) {
            #pragma clang fp reassociate(off)
            threadgroup bfloat* row = reinterpret_cast<threadgroup bfloat*>(p_sh[sg]);
            row[pos + lane] = lane < cnt ? bfloat(*s_rd0) : bfloat(-INFINITY);
            row[pos + lane + 32u] = lane + 32u < cnt ? bfloat(*s_rd1) : bfloat(-INFINITY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (pos + TILE_T < lim) continue;
            constexpr uint stride = 128u;
            float top = -INFINITY;
            for (uint j = 4u * lane; j < lim; j += stride) {
                const float4 v = float4(*reinterpret_cast<threadgroup bfloat4*>(row + j));
                top = max(top, max(max(v.x, v.y), max(v.z, v.w)));
            }
            top = simd_max(top);
            float partial = 0.0f;
            for (uint base = 0u; base < lim; base += stride) {
                const uint j = base + lane * 4u;
                const float4 v = j < lim ? float4(*reinterpret_cast<threadgroup bfloat4*>(row + j)) : float4(-INFINITY);
                const float4 w = fast::exp(v - top);
                const float block = simd_sum(((w.x + w.y) + w.z) + w.w);
                if (lane == base / stride) partial = block;
            }
            const float inv = precise::divide(1.0f, simd_sum(partial));
            for (uint j = 4u * lane; j < ((lim + 7u) & ~7u); j += stride) {
                threadgroup bfloat4* p4 = reinterpret_cast<threadgroup bfloat4*>(row + j);
                *p4 = bfloat4(fast::exp(float4(*p4) - top) * inv);
            }
            l_i = 1.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const float sc0 = lane < cnt ? (DENSE ? float(bfloat(*s_rd0)) : *s_rd0) : -INFINITY;
            const float sc1 = lane + 32u < cnt ? (DENSE ? float(bfloat(*s_rd1)) : *s_rd1) : -INFINITY;
            const float m_blk = max(m_i, simd_max(max(sc0, sc1)));
            const bool need_scale = (m_i != -INFINITY) && (m_blk != m_i);
            const float alpha = (m_i == -INFINITY) ? 0.0f : (need_scale ? metal::fast::exp2((m_i - m_blk) * exp_scale) : 1.0f);
            const float w0 = (lane < cnt)       ? metal::fast::exp2((sc0 - m_blk) * exp_scale) : 0.0f;
            const float w1 = (lane + 32u < cnt) ? metal::fast::exp2((sc1 - m_blk) * exp_scale) : 0.0f;
            l_i = l_i * alpha + simd_sum(w0 + w1);
            m_i = m_blk;
            p_sh[sg][lane] = half(w0);
            p_sh[sg][lane + 32u] = half(w1);
            if (lane < 8u)  a_diag[sg][lane] = (lane == sg) ? alpha : 0.0f;
            if (lane == 0u) rescale_sh[sg]   = uint(need_scale);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ---- Phase 3: PV (double-buffered sg_buf halves uniform barriers when DB_SG) ----
        const uint any_rescale = full ? 0u : simd_or((lane < 8u) ? rescale_sh[lane] : 0u);
        if (any_rescale != 0u) {
            simdgroup_float8x8 df;
            simdgroup_load(df, &a_diag[0][0], 8ul);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, df, o_frag[j]);
                o_frag[j] = tmp;
            }
        }

        const uint d0    = sg * 32u;
        const uint g_v   = sg >> 1u;
        const uint sub_v = sg & 1u;

        const uint pv_count = full ? lim : cnt;
        const uint pv_base  = full ? 0u : pos;
        for (uint t = 0u; t < pv_count; t += 8u) {
            const uint t_cnt = min(8u, pv_count - t);
            const uint slot  = DB_SG ? ((t >> 3u) & 1u) : 0u;
            if (V_BITS == 16u) {
                const uint u_base = lane >> 3u;
                const uint c4     = (lane & 7u) << 2u;
                if (u_base < t_cnt) {
                    const uint st = DENSE ? (pv_base + t + u_base) : src_t_sh[t + u_base];
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base][c4]) =
                        full
                            ? *reinterpret_cast<const device half4*>(V_bf + bf_base + size_t(st) * D + d0 + c4)
                            : qsa_ld_bf16x4_h(V_bf + bf_base + size_t(st) * D + d0 + c4);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base][c4]) = half4(0.0h);
                }
                if (u_base + 4u < t_cnt) {
                    const uint st = DENSE ? (pv_base + t + u_base + 4u) : src_t_sh[t + u_base + 4u];
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base + 4u][c4]) =
                        full
                            ? *reinterpret_cast<const device half4*>(V_bf + bf_base + size_t(st) * D + d0 + c4)
                            : qsa_ld_bf16x4_h(V_bf + bf_base + size_t(st) * D + d0 + c4);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base + 4u][c4]) = half4(0.0h);
                }
            } else if (V_BITS == 8u) {
                const uint u_base = lane >> 3u;
                const uint w_loc  = lane & 7u;
                const uint w_idx  = g_v * 16u + sub_v * 8u + w_loc;
                if (u_base < t_cnt) {
                    const uint st   = DENSE ? (pv_base + t + u_base) : src_t_sh[t + u_base];
                    const uint word = V_w[vh_w_base + size_t(st) * 64ul + w_idx];
                    const size_t sbi = sb_base + size_t(st) * 4ul + g_v;
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base][w_loc * 4u]) =
                        qsa_tile_kv<DENSE>(fma(q4_q8_unpack_swar(word), float(V_s[sbi]), float(V_b[sbi])));
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base][w_loc * 4u]) = half4(0.0h);
                }
                if (u_base + 4u < t_cnt) {
                    const uint st   = DENSE ? (pv_base + t + u_base + 4u) : src_t_sh[t + u_base + 4u];
                    const uint word = V_w[vh_w_base + size_t(st) * 64ul + w_idx];
                    const size_t sbi = sb_base + size_t(st) * 4ul + g_v;
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base + 4u][w_loc * 4u]) =
                        qsa_tile_kv<DENSE>(fma(q4_q8_unpack_swar(word), float(V_s[sbi]), float(V_b[sbi])));
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_base + 4u][w_loc * 4u]) = half4(0.0h);
                }
            } else {
                const uint u_loc = lane >> 2u;
                const uint w_loc = lane & 3u;
                const uint w_idx = g_v * 8u + sub_v * 4u + w_loc;
                if (u_loc < t_cnt) {
                    const uint st   = DENSE ? (pv_base + t + u_loc) : src_t_sh[t + u_loc];
                    const uint word = V_w[vh_w_base + size_t(st) * 32ul + w_idx];
                    const size_t sbi = sb_base + size_t(st) * 4ul + g_v;
                    if (IS_TQ4) {
                        qsa_unpack_tq4_h<DENSE>(word, float(V_s[sbi]), &sg_buf[slot][sg][u_loc][w_loc * 8u]);
                    } else {
                        qsa_unpack_q4_h<DENSE>(word, float(V_s[sbi]), float(V_b[sbi]), &sg_buf[slot][sg][u_loc][w_loc * 8u]);
                    }
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_loc][w_loc * 8u])      = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u_loc][w_loc * 8u + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 pf;
            simdgroup_load(pf, &p_sh[0][t], P_STRIDE);
            if (full) {
                simdgroup_float8x8 p32;
                p32.thread_elements()[0] = as_type<float>(uint(as_type<ushort>(pf.thread_elements()[0])) << 16u);
                p32.thread_elements()[1] = as_type<float>(uint(as_type<ushort>(pf.thread_elements()[1])) << 16u);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 vf;
                    simdgroup_load(vf, &sg_buf[slot][sg][0][j * 8u], 32ul);
                    simdgroup_float8x8 v32;
                    v32.thread_elements()[0] = V_BITS == 16u
                        ? as_type<float>(uint(as_type<ushort>(vf.thread_elements()[0])) << 16u)
                        : float(vf.thread_elements()[0]);
                    v32.thread_elements()[1] = V_BITS == 16u
                        ? as_type<float>(uint(as_type<ushort>(vf.thread_elements()[1])) << 16u)
                        : float(vf.thread_elements()[1]);
                    simdgroup_multiply_accumulate(o_frag[j], p32, v32, o_frag[j]);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 vf;
                    simdgroup_load(vf, &sg_buf[slot][sg][0][j * 8u], 32ul);
                    simdgroup_multiply_accumulate(o_frag[j], pf, vf, o_frag[j]);
                }
            }
            if (!DB_SG) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: 2-half FP32 staging aliasing q_sh (4 KiB = float[8][128]).
    const uint h_q = h_kv * GQA + sg;
    const size_t lhq = size_t(abs_l) * hq + h_q;
    if (lane == 0u) {
        a_diag[sg][0] = m_i;
        a_diag[sg][1] = l_i;
    }
    threadgroup float* o_half = reinterpret_cast<threadgroup float*>(&q_sh[0][0]);
    if (sg < 4u) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(o_frag[j], o_half + sg * 32u + j * 8u, 128ul);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (IS_P1) {
        const size_t out_idx = lhq * n_sp + sp;
        if (IS_TQ4) {
            #pragma unroll
            for (uint g = 0u; g < 2u; ++g) {
                const uint off = g * 64u + lane * 2u;
                float a = o_half[sg * 128u + off], b = o_half[sg * 128u + off + 1u];
                qsa_tq4_inv64(a, b, lane);
                O_part[out_idx * D + off]      = a;
                O_part[out_idx * D + off + 1u] = b;
            }
        } else {
            device float4* o_dst4 = reinterpret_cast<device float4*>(O_part + out_idx * D);
            o_dst4[lane] = *reinterpret_cast<const threadgroup float4*>(o_half + sg * 128u + lane * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 4u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(o_frag[j], o_half + (sg - 4u) * 32u + j * 8u, 128ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (IS_TQ4) {
            #pragma unroll
            for (uint g = 0u; g < 2u; ++g) {
                const uint off = g * 64u + lane * 2u;
                float a = o_half[sg * 128u + off], b = o_half[sg * 128u + off + 1u];
                qsa_tq4_inv64(a, b, lane);
                O_part[out_idx * D + 128u + off]      = a;
                O_part[out_idx * D + 128u + off + 1u] = b;
            }
        } else {
            device float4* o_dst4 = reinterpret_cast<device float4*>(O_part + out_idx * D);
            o_dst4[lane + 32u] = *reinterpret_cast<const threadgroup float4*>(o_half + sg * 128u + lane * 4u);
        }
        if (lane == 0u) {
            M_part[out_idx] = a_diag[sg][0];
            L_part[out_idx] = a_diag[sg][1];
        }
    } else {
        const float lv    = a_diag[sg][1];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        const size_t q_base = lhq * D;
        const size_t g_base = (p.flags & QSA_FLAG_Q_INTERLEAVED_GATE)
            ? (lhq * (2ul * D) + D)
            : q_base;
        if (IS_TQ4) {
            #pragma unroll
            for (uint g = 0u; g < 2u; ++g) {
                const uint off = g * 64u + lane * 2u;
                float a = o_half[sg * 128u + off], b = o_half[sg * 128u + off + 1u];
                qsa_tq4_inv64(a, b, lane);
                const float s0 = DENSE ? float(q4_sigmoid_bf16(Gate[g_base + off]))      : q4_sigmoid_fast(float(Gate[g_base + off]));
                const float s1 = DENSE ? float(q4_sigmoid_bf16(Gate[g_base + off + 1u])) : q4_sigmoid_fast(float(Gate[g_base + off + 1u]));
                Out[q_base + off]      = bfloat(a * inv_l) * bfloat(s0);
                Out[q_base + off + 1u] = bfloat(b * inv_l) * bfloat(s1);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = (i << 5u) + lane;
                const float sig_g = DENSE ? float(q4_sigmoid_bf16(Gate[g_base + d])) : q4_sigmoid_fast(float(Gate[g_base + d]));
                Out[q_base + d] = bfloat(o_half[sg * 128u + d] * inv_l) * bfloat(sig_g);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 4u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(o_frag[j], o_half + (sg - 4u) * 32u + j * 8u, 128ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (IS_TQ4) {
            #pragma unroll
            for (uint g = 0u; g < 2u; ++g) {
                const uint off = g * 64u + lane * 2u;
                float a = o_half[sg * 128u + off], b = o_half[sg * 128u + off + 1u];
                qsa_tq4_inv64(a, b, lane);
                const uint d0 = 128u + off;
                const float s0 = DENSE ? float(q4_sigmoid_bf16(Gate[g_base + d0]))      : q4_sigmoid_fast(float(Gate[g_base + d0]));
                const float s1 = DENSE ? float(q4_sigmoid_bf16(Gate[g_base + d0 + 1u])) : q4_sigmoid_fast(float(Gate[g_base + d0 + 1u]));
                Out[q_base + d0]      = bfloat(a * inv_l) * bfloat(s0);
                Out[q_base + d0 + 1u] = bfloat(b * inv_l) * bfloat(s1);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = (i << 5u) + lane;
                const float sig_g = DENSE ? float(q4_sigmoid_bf16(Gate[g_base + 128u + d])) : q4_sigmoid_fast(float(Gate[g_base + 128u + d]));
                Out[q_base + 128u + d] = bfloat(o_half[sg * 128u + d] * inv_l) * bfloat(sig_g);
            }
        }
    }
}

// ============================================================================
// 6b-impl. Pure-FP32 Direct Split-K P1 with Multi-Row KV Reuse (R = 1, 2, 3, 4)
//          Uses static 16 KiB `tg_mem[4096]` (2 TGs/core on Apple7) & lean 8x16 FP32 tiles.
//          Supports BF16, Q8, Q4, Q84, and OXIL TQ4 (FWHT-64 + 0-SRAM simd_shuffle LUT).
// ============================================================================

template <uint R, uint K_BITS, uint V_BITS, bool IS_TQ4 = false>
static inline void qsa_direct_sdpa_p1_impl(
    const device bfloat* Q,
    const device uint*   K_w,
    const device bfloat* K_s,
    const device bfloat* K_b,
    const device uint*   V_w,
    const device bfloat* V_s,
    const device bfloat* V_b,
    const device bfloat* K_bf,
    const device bfloat* V_bf,
    device float*        O_part,
    device float*        M_part,
    device float*        L_part,
    constant QsaParams&  p,
    uint                 q_row_off,
    uint                 seq_l,
    uint                 past_len,
    uint                 kv_cap,
    threadgroup uint*    tg_mem,
    uint                 tid,
    uint                 sg,
    uint                 lane,
    uint2                tg_pos,
    uint2                tg_cnt
) {
    #pragma clang fp contract(off)
    constexpr uint D        = Q4_QSA_D;   // 256
    constexpr uint GQA      = Q4_QSA_GQA; // 8
    constexpr uint TILE_T   = 64u;
    constexpr bool TILED_Q  = (R >= 3u);
    constexpr uint Q_STRIDE = TILED_Q ? 64u : D;

    const uint hkv    = (p.hkv > 0u) ? p.hkv : Q4_QSA_HKV;
    const uint sp     = tg_pos.x;
    const uint n_sp   = tg_cnt.x;
    const uint l_base = (tg_pos.y / hkv) * R;
    const uint h_kv   = tg_pos.y % hkv;
    if (l_base + R > seq_l || h_kv >= hkv) return;

    const uint hq      = hkv * GQA;
    const float sc_raw = (p.attn_scale > 0.0f) ? p.attn_scale : 0.0625f;
    const float sc_q   = sc_raw * Q4_LOG2E;

    // 16 KiB tg_mem[4096] layout (lean 8x16 FP32 tiles avoid Apple7 R=4 register spills):
    //   R=1: q_sh[1][8][256] @0 | sg_f[8][8][16] @1024 | p_f[1][8][68] @2048 | a_diag @2592 | rescale @2656
    //   R=2: q_sh[2][8][256] @0 | sg_f[8][8][16] @2048 | p_f[2][8][64] @3072 | a_diag/rescale @2048
    //   R=3,4: q_sh[R][8][64] @0 | sg_f[8][8][16] @1024 | p_f[R][8][64] @2048 | a_diag/rescale @1024
    constexpr uint P_COLS_EFF = (R == 1u) ? 68u : 64u;
    constexpr uint SG_OFF     = (R == 2u) ? 2048u : 1024u;
    constexpr uint P_OFF      = (R == 2u) ? 3072u : 2048u;
    constexpr uint AD_OFF     = (R == 1u) ? 2592u : SG_OFF;
    constexpr uint RS_OFF     = (R == 1u) ? 2656u : (SG_OFF + R * 64u);

    threadgroup half  (*q_sh)[8][Q_STRIDE]   = reinterpret_cast<threadgroup half  (*)[8][Q_STRIDE]>(&tg_mem[0]);
    threadgroup float (*sg_f)[8][16]         = reinterpret_cast<threadgroup float (*)[8][16]>(&tg_mem[SG_OFF]);
    threadgroup float (*p_f)[8][P_COLS_EFF]  = reinterpret_cast<threadgroup float (*)[8][P_COLS_EFF]>(&tg_mem[P_OFF]);
    threadgroup float (*a_diag)[8][8]        = reinterpret_cast<threadgroup float (*)[8][8]>(&tg_mem[AD_OFF]);
    threadgroup uint  (*rescale_sh)[8]       = reinterpret_cast<threadgroup uint  (*)[8]>(&tg_mem[RS_OFF]);

    // Preload resident Q[R][8][256] once for R = 1, 2 (raw BF16 bits for 0-ULP FP32 MMA; FWHT-64 half for TQ4).
    if (!TILED_Q) {
        if (IS_TQ4) {
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const device bfloat* qp = Q + (size_t(q_row_off + l_base + r) * hq + (h_kv * GQA + sg)) * D;
                #pragma unroll
                for (uint g = 0u; g < 4u; ++g) {
                    const uint base = g * 64u + lane * 2u;
                    float a = float(qp[base]), b = float(qp[base + 1u]);
                    qsa_tq4_fwd64(a, b, lane);
                    q_sh[r][sg][base]      = half(a);
                    q_sh[r][sg][base + 1u] = half(b);
                }
            }
        } else {
            const uint qh  = tid >> 5u;
            const uint col = (tid & 31u) << 3u;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                const device bfloat* qp = Q + (size_t(q_row_off + l_base + r) * hq + (h_kv * GQA + qh)) * D + col;
                *reinterpret_cast<threadgroup ushort4*>(&q_sh[r][qh][col])      = *reinterpret_cast<const device ushort4*>(qp);
                *reinterpret_cast<threadgroup ushort4*>(&q_sh[r][qh][col + 4u]) = *reinterpret_cast<const device ushort4*>(qp + 4u);
            }
        }
    }

    const uint qt_r   = tid >> 6u;
    const uint qt_h   = (tid >> 3u) & 7u;
    const uint qt_col = (tid & 7u) << 3u;
    const device bfloat* qt_ptr = (TILED_Q && !IS_TQ4 && qt_r < R)
        ? (Q + (size_t(q_row_off + l_base + qt_r) * hq + (h_kv * GQA + qt_h)) * D + qt_col)
        : nullptr;

    simdgroup_float8x8 o_frag[R][4];
    float m_i[R], l_i[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        m_i[r] = -INFINITY;
        l_i[r] = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) o_frag[r][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint lim_r[R];
    uint rlen_max = 0u;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        uint rl = past_len + (l_base + r) + 1u;
        if (kv_cap > 0u) rl = min(rl, kv_cap);
        lim_r[r] = rl;
        rlen_max = max(rlen_max, rl);
    }
    const uint chunk   = (rlen_max + n_sp - 1u) / n_sp;
    const uint t_beg   = sp * chunk;
    const uint lim_max = min(t_beg + chunk, rlen_max);
    #pragma unroll
    for (uint r = 0u; r < R; ++r) lim_r[r] = min(t_beg + chunk, lim_r[r]);

    const size_t h_off_tok = size_t(h_kv) * kv_cap;
    const size_t sb_base   = h_off_tok * 4ul;

    threadgroup float* my_s_dst = &sg_f[sg][0][0] + (sg & 3u) * 8u;
    const uint kb0 = lane >> 3u, kb1 = kb0 + 4u, ko = lane & 7u;
    const threadgroup float* s_rd0 = &sg_f[kb0][0][0] + (kb0 & 3u) * 8u + sg * 8u + ko;
    const threadgroup float* s_rd1 = &sg_f[kb1][0][0] + (kb1 & 3u) * 8u + sg * 8u + ko;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = t_beg; pos < lim_max; pos += TILE_T) {
        const uint cnt_max   = min(TILE_T, lim_max - pos);
        const uint k_off     = sg * 8u;
        const bool sg_active = (k_off < cnt_max);
        const uint k_cnt     = sg_active ? min(8u, cnt_max - k_off) : 0u;

        // ---- Phase 1: QK^T (K loaded & dequantized ONCE across R rows) ----
        simdgroup_float8x8 s_acc[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) s_acc[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint u_sb = lane >> 2u;
        const bool sb_ok = (K_BITS != 16u) && (u_sb < k_cnt);
        const size_t sb_off = sb_base + size_t(pos + k_off + u_sb) * 4ul;
        const float4 ks = sb_ok ? q4_ld_bf16x4(K_s + sb_off) : float4(0.0f);
        const float4 kb = (!IS_TQ4 && sb_ok) ? q4_ld_bf16x4(K_b + sb_off) : float4(0.0f);

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            if (TILED_Q) {
                if (IS_TQ4) {
                    #pragma unroll
                    for (uint r = 0u; r < R; ++r) {
                        const device bfloat* qp = Q + (size_t(q_row_off + l_base + r) * hq + (h_kv * GQA + sg)) * D + g * 64u;
                        float a = float(qp[lane * 2u]), b = float(qp[lane * 2u + 1u]);
                        qsa_tq4_fwd64(a, b, lane);
                        q_sh[r][sg][lane * 2u]      = half(a);
                        q_sh[r][sg][lane * 2u + 1u] = half(b);
                    }
                } else if (qt_r < R) {
                    const device bfloat* qp = qt_ptr + g * 64u;
                    *reinterpret_cast<threadgroup ushort4*>(&q_sh[qt_r][qt_h][qt_col])      = *reinterpret_cast<const device ushort4*>(qp);
                    *reinterpret_cast<threadgroup ushort4*>(&q_sh[qt_r][qt_h][qt_col + 4u]) = *reinterpret_cast<const device ushort4*>(qp + 4u);
                }
            }
            const float sc = ks[g], bi = kb[g];
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint dk = g * 64u + sub * 16u;
                qsa_load_tile8x16_f<K_BITS, IS_TQ4>(K_w, K_bf, h_off_tok, pos + k_off, k_cnt, dk, lane, sc, bi, sg_f[sg]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_float8x8 kf;
                    simdgroup_load(kf, &sg_f[sg][0][j * 8u], 16ul, ulong2(0ul, 0ul), true);
                    const uint q_c = TILED_Q ? (sub * 16u + j * 8u) : (dk + j * 8u);
                    #pragma unroll
                    for (uint r = 0u; r < R; ++r) {
                        simdgroup_half8x8 qh;
                        simdgroup_load(qh, &q_sh[r][0][q_c], Q_STRIDE);
                        simdgroup_float8x8 qf;
                        if (IS_TQ4) {
                            qf.thread_elements()[0] = float(qh.thread_elements()[0]);
                            qf.thread_elements()[1] = float(qh.thread_elements()[1]);
                        } else {
                            qf.thread_elements()[0] = as_type<float>(uint(as_type<ushort>(qh.thread_elements()[0])) << 16u);
                            qf.thread_elements()[1] = as_type<float>(uint(as_type<ushort>(qh.thread_elements()[1])) << 16u);
                        }
                        simdgroup_multiply_accumulate(s_acc[r], qf, kf, s_acc[r]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // ---- Phase 2: Online Softmax across R rows ----
        float my_alpha[R];
        uint  my_need[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            s_acc[r].thread_elements()[0] *= sc_q;
            s_acc[r].thread_elements()[1] *= sc_q;
            if (sg_active) simdgroup_store(s_acc[r], my_s_dst, 8ul);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint cnt_r = (pos < lim_r[r]) ? min(TILE_T, lim_r[r] - pos) : 0u;
            const float sc0 = (lane < cnt_r)       ? *s_rd0 : -INFINITY;
            const float sc1 = (lane + 32u < cnt_r) ? *s_rd1 : -INFINITY;
            const float m_blk = max(m_i[r], simd_max(max(sc0, sc1)));
            const bool ns = (m_i[r] != -INFINITY) && (m_blk != m_i[r]);
            const float al = (m_i[r] == -INFINITY) ? 0.0f : (ns ? metal::fast::exp2(m_i[r] - m_blk) : 1.0f);
            const float w0 = (lane < cnt_r)       ? metal::fast::exp2(sc0 - m_blk) : 0.0f;
            const float w1 = (lane + 32u < cnt_r) ? metal::fast::exp2(sc1 - m_blk) : 0.0f;
            l_i[r] = l_i[r] * al + simd_sum(w0 + w1);
            m_i[r] = m_blk;
            p_f[r][sg][lane]       = w0;
            p_f[r][sg][lane + 32u] = w1;
            my_alpha[r] = al;
            my_need[r]  = uint(ns);
            if (R > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (lane < 8u)  a_diag[r][sg][lane] = (lane == sg) ? my_alpha[r] : 0.0f;
            if (lane == 0u) rescale_sh[r][sg]   = my_need[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- Phase 3: PV (V loaded & dequantized ONCE across R rows) ----
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            const uint any_r = simd_or((lane < 8u) ? rescale_sh[r][lane] : 0u);
            if (any_r != 0u) {
                simdgroup_float8x8 df;
                simdgroup_load(df, &a_diag[r][0][0], 8ul);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_float8x8 tmp;
                    simdgroup_multiply(tmp, df, o_frag[r][j]);
                    o_frag[r][j] = tmp;
                }
            }
        }
        if (R > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint d0  = sg * 32u;
        const uint g_v = sg >> 1u;
        for (uint t = 0u; t < cnt_max; t += 8u) {
            const uint t_cnt = min(8u, cnt_max - t);
            simdgroup_float8x8 pf[R];
            #pragma unroll
            for (uint r = 0u; r < R; ++r) simdgroup_load(pf[r], &p_f[r][0][t], P_COLS_EFF);
            const bool sb_ok_v = (V_BITS != 16u) && (u_sb < t_cnt);
            const size_t sbi = sb_base + size_t(pos + t + u_sb) * 4ul + g_v;
            const float vsc = sb_ok_v ? float(V_s[sbi]) : 0.0f;
            const float vbi = (!IS_TQ4 && sb_ok_v) ? float(V_b[sbi]) : 0.0f;
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                qsa_load_tile8x16_f<V_BITS, IS_TQ4>(V_w, V_bf, h_off_tok, pos + t, t_cnt, d0 + h * 16u, lane, vsc, vbi, sg_f[sg]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 vf0, vf1;
                simdgroup_load(vf0, &sg_f[sg][0][0], 16ul);
                simdgroup_load(vf1, &sg_f[sg][0][8], 16ul);
                #pragma unroll
                for (uint r = 0u; r < R; ++r) {
                    simdgroup_multiply_accumulate(o_frag[r][h * 2u],      pf[r], vf0, o_frag[r][h * 2u]);
                    simdgroup_multiply_accumulate(o_frag[r][h * 2u + 1u], pf[r], vf1, o_frag[r][h * 2u + 1u]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: single-pass full 8x256 FP32 staging (8,192 B @ tg_mem[0]) + coalesced float4 stores
    // (or inverse FWHT-64 per 64-dim group when IS_TQ4).
    threadgroup float (*o_full)[256] = reinterpret_cast<threadgroup float (*)[256]>(&tg_mem[0]);
    threadgroup float (*ml_sh)[2]    = reinterpret_cast<threadgroup float (*)[2]>(&tg_mem[2048]);
    const uint h_q = h_kv * GQA + sg;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (lane == 0u) {
            ml_sh[sg][0] = m_i[r];
            ml_sh[sg][1] = l_i[r];
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(o_frag[r][j], &o_full[0][sg * 32u + j * 8u], 256ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t out_idx = (size_t(q_row_off + l_base + r) * hq + h_q) * n_sp + sp;
        if (IS_TQ4) {
            device float* op = O_part + out_idx * D;
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const uint off = g * 64u + lane * 2u;
                float a = o_full[sg][off], b = o_full[sg][off + 1u];
                qsa_tq4_inv64(a, b, lane);
                op[off]      = a;
                op[off + 1u] = b;
            }
        } else {
            device float4* o_dst4 = reinterpret_cast<device float4*>(O_part + out_idx * D);
            o_dst4[lane]       = *reinterpret_cast<const threadgroup float4*>(&o_full[sg][lane * 4u]);
            o_dst4[lane + 32u] = *reinterpret_cast<const threadgroup float4*>(&o_full[sg][128u + lane * 4u]);
        }
        if (lane == 0u) {
            M_part[out_idx] = ml_sh[sg][0];
            L_part[out_idx] = ml_sh[sg][1];
        }
        if (r + 1u < R) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Helper to dispatch direct SDPA across R = 4, 3, 2, 1 cleanly without duplicating wrappers.
template <uint KB, uint VB, bool IS_TQ4>
static inline void qsa_direct_dispatch_r(
    const device bfloat* Q,
    const device uint* kw, const device bfloat* ks, const device bfloat* kb,
    const device uint* vw, const device bfloat* vs, const device bfloat* vb,
    const device bfloat* k_bf, const device bfloat* v_bf,
    device float* O_part, device float* M_part, device float* L_part,
    constant QsaParams& p, uint q_row_off, uint seq_l, uint past, uint cap, uint hkv,
    threadgroup uint* tg_mem, uint tid, uint sg, uint lane, uint2 tg_pos, uint2 tg_cnt
) {
    if (tg_cnt.y * 4u == seq_l * hkv) {
        qsa_direct_sdpa_p1_impl<4u, KB, VB, IS_TQ4>(Q, kw, ks, kb, vw, vs, vb, k_bf, v_bf, O_part, M_part, L_part, p, q_row_off, seq_l, past, cap, tg_mem, tid, sg, lane, tg_pos, tg_cnt);
    } else if (seq_l == 3u && tg_cnt.y == hkv) {
        qsa_direct_sdpa_p1_impl<3u, KB, VB, IS_TQ4>(Q, kw, ks, kb, vw, vs, vb, k_bf, v_bf, O_part, M_part, L_part, p, q_row_off, seq_l, past, cap, tg_mem, tid, sg, lane, tg_pos, tg_cnt);
    } else if (tg_cnt.y * 2u == seq_l * hkv) {
        qsa_direct_sdpa_p1_impl<2u, KB, VB, IS_TQ4>(Q, kw, ks, kb, vw, vs, vb, k_bf, v_bf, O_part, M_part, L_part, p, q_row_off, seq_l, past, cap, tg_mem, tid, sg, lane, tg_pos, tg_cnt);
    } else {
        qsa_direct_sdpa_p1_impl<1u, KB, VB, IS_TQ4>(Q, kw, ks, kb, vw, vs, vb, k_bf, v_bf, O_part, M_part, L_part, p, q_row_off, seq_l, past, cap, tg_mem, tid, sg, lane, tg_pos, tg_cnt);
    }
}

// ----------------------------------------------------------------------------
// 6a. Sparse Split-K P1 Kernels: qwen4_qsa_fused_sdpa_p1_{q8,q4,q84,bf16}
//     Dispatch: threadgroups = (n_splits, seq_len * hkv, batch), TG = (256, 1, 1)
//     When QSA_FLAG_BATCH_MULTI is set: batch = p.block_topk (2..4),
//     per-seq kv_caps packed in (p.rot_dim, p.idx_hq, p.idx_head_dim, p.compress_ratio).
// ----------------------------------------------------------------------------

template <uint KB, uint VB>
kernel void qwen4_qsa_fused_sdpa_p1(
    const device bfloat* Q [[buffer(0)]],
    const device uint* K_w0 [[buffer(1)]],  const device bfloat* K_s0 [[buffer(2)]],  const device bfloat* K_b0 [[buffer(3)]],
    const device uint* V_w0 [[buffer(4)]],  const device bfloat* V_s0 [[buffer(5)]],  const device bfloat* V_b0 [[buffer(6)]],
    const device int* idx [[buffer(7)]],    const device int* row_lens [[buffer(8)]],
    device float* O_part [[buffer(9)]],     device float* M_part [[buffer(10)]],      device float* L_part [[buffer(11)]],
    constant QsaParams& p [[buffer(12)]],
    const device uint* K_w1 [[buffer(13)]], const device bfloat* K_s1 [[buffer(14)]], const device bfloat* K_b1 [[buffer(15)]],
    const device uint* V_w1 [[buffer(16)]], const device bfloat* V_s1 [[buffer(17)]], const device bfloat* V_b1 [[buffer(18)]],
    const device uint* K_w2 [[buffer(19)]], const device bfloat* K_s2 [[buffer(20)]], const device bfloat* K_b2 [[buffer(21)]],
    const device uint* V_w2 [[buffer(22)]], const device bfloat* V_s2 [[buffer(23)]], const device bfloat* V_b2 [[buffer(24)]],
    const device uint* K_w3 [[buffer(25)]], const device bfloat* K_s3 [[buffer(26)]], const device bfloat* K_b3 [[buffer(27)]],
    const device uint* V_w3 [[buffer(28)]], const device bfloat* V_s3 [[buffer(29)]], const device bfloat* V_b3 [[buffer(30)]],
    uint3 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg_pos [[threadgroup_position_in_grid]], uint3 tg_cnt [[threadgroups_per_grid]]
) {
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = multi ? tg_pos.z : 0u;
    if (multi && b >= p.block_topk) return;
    const uint cap = multi ? qsa_pick4(b, p.rot_dim, p.idx_hq, p.idx_head_dim, p.compress_ratio) : p.kv_capacity;

    threadgroup half  q_sh[8][256];
    threadgroup half  sg_buf[2][8][8][32];
    threadgroup half  p_sh[8][72];
    threadgroup float a_diag[8][8];
    threadgroup uint  src_t_sh[64];
    threadgroup uint  rescale_sh[8];
    const device uint*   kw = multi ? qsa_pick4(b, K_w0, K_w1, K_w2, K_w3) : K_w0;
    const device bfloat* ks = multi ? qsa_pick4(b, K_s0, K_s1, K_s2, K_s3) : K_s0;
    const device bfloat* kb = multi ? qsa_pick4(b, K_b0, K_b1, K_b2, K_b3) : K_b0;
    const device uint*   vw = multi ? qsa_pick4(b, V_w0, V_w1, V_w2, V_w3) : V_w0;
    const device bfloat* vs = multi ? qsa_pick4(b, V_s0, V_s1, V_s2, V_s3) : V_s0;
    const device bfloat* vb = multi ? qsa_pick4(b, V_b0, V_b1, V_b2, V_b3) : V_b0;
    if (KB == 4u && VB == 4u && p.kv_mode == QSA_KV_MODE_TQ4) {
        qsa_sdpa_mma64_impl<false, true, 4u, 4u, true>(
            Q, kw, ks, kb, vw, vs, vb, nullptr, nullptr, idx, row_lens,
            nullptr, nullptr, O_part, M_part, L_part, p, b * p.seq_len, p.seq_len, p.past_len, cap,
            q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy
        );
    } else {
        qsa_sdpa_mma64_impl<false, true, KB, VB, false>(
            Q, kw, ks, kb, vw, vs, vb, nullptr, nullptr, idx, row_lens,
            nullptr, nullptr, O_part, M_part, L_part, p, b * p.seq_len, p.seq_len, p.past_len, cap,
            q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy
        );
    }
}

#define QSA_FUSED_SDPA_P1(NAME, KB, VB) \
    template [[host_name(#NAME)]] kernel void qwen4_qsa_fused_sdpa_p1<KB, VB>( \
        const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device int*, const device int*, device float*, device float*, device float*, \
        constant QsaParams&, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        uint3, uint, uint, uint3, uint3);
QSA_FUSED_SDPA_P1(qwen4_qsa_fused_sdpa_p1_q8, 8, 8)
QSA_FUSED_SDPA_P1(qwen4_qsa_fused_sdpa_p1_q4, 4, 4)
QSA_FUSED_SDPA_P1(qwen4_qsa_fused_sdpa_p1_q84, 8, 4)
#undef QSA_FUSED_SDPA_P1

kernel void qwen4_qsa_fused_sdpa_p1_bf16(
    const device bfloat* Q        [[buffer(0)]],
    const device bfloat* K0       [[buffer(1)]],
    const device bfloat* V0       [[buffer(2)]],
    const device int*    idx      [[buffer(3)]],
    const device int*    row_lens [[buffer(4)]],
    device float*        O_part   [[buffer(5)]],
    device float*        M_part   [[buffer(6)]],
    device float*        L_part   [[buffer(7)]],
    constant QsaParams&  p        [[buffer(8)]],
    const device bfloat* K1       [[buffer(9)]],
    const device bfloat* V1       [[buffer(10)]],
    const device bfloat* K2       [[buffer(11)]],
    const device bfloat* V2       [[buffer(12)]],
    const device bfloat* K3       [[buffer(13)]],
    const device bfloat* V3       [[buffer(14)]],
    uint3                tid2     [[thread_position_in_threadgroup]],
    uint                 sg       [[simdgroup_index_in_threadgroup]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint3                tg_pos   [[threadgroup_position_in_grid]],
    uint3                tg_cnt   [[threadgroups_per_grid]]
) {
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = multi ? tg_pos.z : 0u;
    if (multi && b >= p.block_topk) return;
    const uint cap = multi ? qsa_pick4(b, p.rot_dim, p.idx_hq, p.idx_head_dim, p.compress_ratio) : p.kv_capacity;

    threadgroup half  q_sh[8][256];
    threadgroup half  sg_buf[2][8][8][32];
    threadgroup half  p_sh[8][72];
    threadgroup float a_diag[8][8];
    threadgroup uint  src_t_sh[64];
    threadgroup uint  rescale_sh[8];
    qsa_sdpa_mma64_impl<false, true, 16u, 16u>(
        Q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        multi ? qsa_pick4(b, K0, K1, K2, K3) : K0,
        multi ? qsa_pick4(b, V0, V1, V2, V3) : V0,
        idx, row_lens,
        nullptr, nullptr, O_part, M_part, L_part,
        p, b * p.seq_len, p.seq_len, p.past_len, cap,
        q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh,
        tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy
    );
}

// ----------------------------------------------------------------------------
// 6b. Direct Causal Split-K P1 Kernels: qwen4_qsa_direct_sdpa_p1_{q8,q4,q84,bf16}
//     Eliminates the past_len <= 2051 dense cliff for decode / verify (L <= 8).
//     Auto-selects R = 4 (fused4), R = 2 (fused2), or R = 1 from tg_cnt.y vs seq_l * hkv.
//     Dispatch: threadgroups = (n_splits, (seq_len / R) * hkv, batch), TG = (256, 1, 1)
// ----------------------------------------------------------------------------

template <uint KB, uint VB>
kernel void qwen4_qsa_direct_sdpa_p1(
    const device bfloat* Q [[buffer(0)]],
    const device uint* K_w0 [[buffer(1)]],  const device bfloat* K_s0 [[buffer(2)]],  const device bfloat* K_b0 [[buffer(3)]],
    const device uint* V_w0 [[buffer(4)]],  const device bfloat* V_s0 [[buffer(5)]],  const device bfloat* V_b0 [[buffer(6)]],
    device float* O_part [[buffer(7)]],     device float* M_part [[buffer(8)]],       device float* L_part [[buffer(9)]],
    constant QsaParams& p [[buffer(10)]],
    const device uint* K_w1 [[buffer(11)]], const device bfloat* K_s1 [[buffer(12)]], const device bfloat* K_b1 [[buffer(13)]],
    const device uint* V_w1 [[buffer(14)]], const device bfloat* V_s1 [[buffer(15)]], const device bfloat* V_b1 [[buffer(16)]],
    const device uint* K_w2 [[buffer(17)]], const device bfloat* K_s2 [[buffer(18)]], const device bfloat* K_b2 [[buffer(19)]],
    const device uint* V_w2 [[buffer(20)]], const device bfloat* V_s2 [[buffer(21)]], const device bfloat* V_b2 [[buffer(22)]],
    const device uint* K_w3 [[buffer(23)]], const device bfloat* K_s3 [[buffer(24)]], const device bfloat* K_b3 [[buffer(25)]],
    const device uint* V_w3 [[buffer(26)]], const device bfloat* V_s3 [[buffer(27)]], const device bfloat* V_b3 [[buffer(28)]],
    constant QsaBatchMeta& bm [[buffer(29)]],
    uint3 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg_pos [[threadgroup_position_in_grid]], uint3 tg_cnt [[threadgroups_per_grid]]
) {
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = multi ? tg_pos.z : 0u;
    if (multi && b >= bm.batch) return;
    const uint seq_l = multi ? bm.seq_len : p.seq_len;
    const uint past  = multi ? bm.past_lens[b] : p.past_len;
    const uint cap   = multi ? bm.kv_caps[b]   : p.kv_capacity;
    const uint hkv   = (p.hkv > 0u) ? p.hkv : Q4_QSA_HKV;

    const device uint*   kw = multi ? qsa_pick4(b, K_w0, K_w1, K_w2, K_w3) : K_w0;
    const device bfloat* ks = multi ? qsa_pick4(b, K_s0, K_s1, K_s2, K_s3) : K_s0;
    const device bfloat* kb = multi ? qsa_pick4(b, K_b0, K_b1, K_b2, K_b3) : K_b0;
    const device uint*   vw = multi ? qsa_pick4(b, V_w0, V_w1, V_w2, V_w3) : V_w0;
    const device bfloat* vs = multi ? qsa_pick4(b, V_s0, V_s1, V_s2, V_s3) : V_s0;
    const device bfloat* vb = multi ? qsa_pick4(b, V_b0, V_b1, V_b2, V_b3) : V_b0;

    threadgroup uint tg_mem[4096];
    if (KB == 4u && VB == 4u && p.kv_mode == QSA_KV_MODE_TQ4) {
        qsa_direct_dispatch_r<4u, 4u, true>(Q, kw, ks, kb, vw, vs, vb, nullptr, nullptr, O_part, M_part, L_part, p, b * seq_l, seq_l, past, cap, hkv, tg_mem, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
    } else {
        qsa_direct_dispatch_r<KB, VB, false>(Q, kw, ks, kb, vw, vs, vb, nullptr, nullptr, O_part, M_part, L_part, p, b * seq_l, seq_l, past, cap, hkv, tg_mem, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
    }
}

#define QSA_DIRECT_SDPA_P1(NAME, KB, VB) \
    template [[host_name(#NAME)]] kernel void qwen4_qsa_direct_sdpa_p1<KB, VB>( \
        const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        device float*, device float*, device float*, constant QsaParams&, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, \
        constant QsaBatchMeta&, uint3, uint, uint, uint3, uint3);
QSA_DIRECT_SDPA_P1(qwen4_qsa_direct_sdpa_p1_q8, 8, 8)
QSA_DIRECT_SDPA_P1(qwen4_qsa_direct_sdpa_p1_q4, 4, 4)
QSA_DIRECT_SDPA_P1(qwen4_qsa_direct_sdpa_p1_q84, 8, 4)
#undef QSA_DIRECT_SDPA_P1

kernel void qwen4_qsa_direct_sdpa_p1_bf16(
    const device bfloat*   Q      [[buffer(0)]],
    const device bfloat*   K0     [[buffer(1)]],
    const device bfloat*   V0     [[buffer(2)]],
    device float*          O_part [[buffer(3)]],
    device float*          M_part [[buffer(4)]],
    device float*          L_part [[buffer(5)]],
    constant QsaParams&    p      [[buffer(6)]],
    const device bfloat*   K1     [[buffer(7)]],
    const device bfloat*   V1     [[buffer(8)]],
    const device bfloat*   K2     [[buffer(9)]],
    const device bfloat*   V2     [[buffer(10)]],
    const device bfloat*   K3     [[buffer(11)]],
    const device bfloat*   V3     [[buffer(12)]],
    constant QsaBatchMeta& bm     [[buffer(13)]],
    uint3                  tid2   [[thread_position_in_threadgroup]],
    uint                   sg     [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]],
    uint3                  tg_pos [[threadgroup_position_in_grid]],
    uint3                  tg_cnt [[threadgroups_per_grid]]
) {
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = multi ? tg_pos.z : 0u;
    if (multi && b >= bm.batch) return;
    const uint seq_l = multi ? bm.seq_len : p.seq_len;
    const uint past  = multi ? bm.past_lens[b] : p.past_len;
    const uint cap   = multi ? bm.kv_caps[b]   : p.kv_capacity;
    const uint hkv   = (p.hkv > 0u) ? p.hkv : Q4_QSA_HKV;
    const device bfloat* K = multi ? qsa_pick4(b, K0, K1, K2, K3) : K0;
    const device bfloat* V = multi ? qsa_pick4(b, V0, V1, V2, V3) : V0;

    // MLX vector attention below 1024 keys uses 32 interleaved chains.
    // Coalesced 64-bit loads + fused 2-row (L=2) KV reuse keep 0-ULP parity at 2x less traffic.
    if (tg_cnt.x == 32u) {
        #pragma clang fp reassociate(off)
        constexpr uint D = Q4_QSA_D;
        const uint sp = tg_pos.x;
        const uint hq  = hkv * Q4_QSA_GQA;
        const bool fused2 = (seq_l == 2u && tg_cnt.y == hkv);
        const uint kv  = fused2 ? tg_pos.y : (tg_pos.y % hkv);
        const uint row = fused2 ? 0u : (tg_pos.y / hkv);
        const uint head0 = (b * seq_l + row) * hq + kv * Q4_QSA_GQA + sg;
        const uint head1 = head0 + hq;
        const uint base0 = head0 * D + lane * 8u;
        const uint base1 = head1 * D + lane * 8u;
        const uint len0  = min(cap, past + row + 1u);
        const uint len1  = fused2 ? min(cap, past + 2u) : len0;
        const float scale = p.attn_scale > 0.0f ? p.attn_scale : 0.0625f;

        const float4 q0a = q4_ld_bf16x4(Q + base0)      * scale;
        const float4 q0b = q4_ld_bf16x4(Q + base0 + 4u) * scale;
        float4 q1a = float4(0.0f), q1b = float4(0.0f);
        if (fused2) {
            q1a = q4_ld_bf16x4(Q + base1)      * scale;
            q1b = q4_ld_bf16x4(Q + base1 + 4u) * scale;
        }
        float4 o0a = float4(0.0f), o0b = float4(0.0f);
        float4 o1a = float4(0.0f), o1b = float4(0.0f);
        float m0 = -FLT_MAX, sum0 = 0.0f;
        float m1 = -FLT_MAX, sum1 = 0.0f;

        for (uint i = sp; i < len1; i += 32u) {
            const size_t off = (size_t(kv) * cap + i) * D + lane * 8u;
            const float4 ka = q4_ld_bf16x4(K + off);
            const float4 kb = q4_ld_bf16x4(K + off + 4u);
            const float4 va = q4_ld_bf16x4(V + off);
            const float4 vb = q4_ld_bf16x4(V + off + 4u);
            if (i < len0) {
                float score = 0.0f;
                score += q0a.x * ka.x; score += q0a.y * ka.y; score += q0a.z * ka.z; score += q0a.w * ka.w;
                score += q0b.x * kb.x; score += q0b.y * kb.y; score += q0b.z * kb.z; score += q0b.w * kb.w;
                score = simd_sum(score);
                const float top = max(m0, score);
                const float factor = fast::exp(m0 - top);
                const float weight = fast::exp(score - top);
                m0 = top;
                sum0 = sum0 * factor + weight;
                o0a = o0a * factor + weight * va;
                o0b = o0b * factor + weight * vb;
            }
            if (fused2) {
                float score = 0.0f;
                score += q1a.x * ka.x; score += q1a.y * ka.y; score += q1a.z * ka.z; score += q1a.w * ka.w;
                score += q1b.x * kb.x; score += q1b.y * kb.y; score += q1b.z * kb.z; score += q1b.w * kb.w;
                score = simd_sum(score);
                const float top = max(m1, score);
                const float factor = fast::exp(m1 - top);
                const float weight = fast::exp(score - top);
                m1 = top;
                sum1 = sum1 * factor + weight;
                o1a = o1a * factor + weight * va;
                o1b = o1b * factor + weight * vb;
            }
        }
        // Coalesced 128-bit float4 O_part stores in [head, chain, dim] layout (eliminates 32-stride scatter).
        device float4* op0 = reinterpret_cast<device float4*>(O_part + (size_t(head0) * 32ul + sp) * D);
        op0[lane * 2u]      = o0a;
        op0[lane * 2u + 1u] = o0b;
        if (lane == 0u) {
            M_part[head0 * 32u + sp] = m0;
            L_part[head0 * 32u + sp] = sum0;
        }
        if (fused2) {
            device float4* op1 = reinterpret_cast<device float4*>(O_part + (size_t(head1) * 32ul + sp) * D);
            op1[lane * 2u]      = o1a;
            op1[lane * 2u + 1u] = o1b;
            if (lane == 0u) {
                M_part[head1 * 32u + sp] = m1;
                L_part[head1 * 32u + sp] = sum1;
            }
        }
        return;
    }

    threadgroup uint tg_mem[4096];
    qsa_direct_dispatch_r<16u, 16u, false>(Q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, K, V, O_part, M_part, L_part, p, b * seq_l, seq_l, past, cap, hkv, tg_mem, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
}

// ----------------------------------------------------------------------------
// 6c. Single-Pass Sparse SDPA + Sigmoid Gate: qwen4_qsa_fused_sdpa_sp_{q8,q4,q84,bf16}
//     Used for prefill L >= 16 where L * H_kv already saturates all GPU cores.
//     Dispatch: threadgroups = (seq_len, hkv, 1), TG = (256, 1, 1)
// ----------------------------------------------------------------------------

template <uint KB, uint VB>
kernel void qwen4_qsa_fused_sdpa_sp(
    const device bfloat* Q        [[buffer(0)]],
    const device uint*   K_w      [[buffer(1)]],
    const device bfloat* K_s      [[buffer(2)]],
    const device bfloat* K_b      [[buffer(3)]],
    const device uint*   V_w      [[buffer(4)]],
    const device bfloat* V_s      [[buffer(5)]],
    const device bfloat* V_b      [[buffer(6)]],
    const device int*    idx      [[buffer(7)]],
    const device int*    row_lens [[buffer(8)]],
    const device bfloat* Gate     [[buffer(9)]],
    device bfloat*       Out      [[buffer(10)]],
    constant QsaParams&  p        [[buffer(11)]],
    uint2                tid2     [[thread_position_in_threadgroup]],
    uint                 sg       [[simdgroup_index_in_threadgroup]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint2                tg_pos   [[threadgroup_position_in_grid]]
) {
    threadgroup half  q_sh[8][256];
    threadgroup half  sg_buf[2][8][8][32];
    threadgroup half  p_sh[8][72];
    threadgroup float a_diag[8][8];
    threadgroup uint  src_t_sh[64];
    threadgroup uint  rescale_sh[8];
    if (KB == 4u && VB == 4u && p.kv_mode == QSA_KV_MODE_TQ4) {
        qsa_sdpa_mma64_impl<false, false, 4u, 4u, true>(
            Q, K_w, K_s, K_b, V_w, V_s, V_b, nullptr, nullptr, idx, row_lens,
            Gate, Out, nullptr, nullptr, nullptr, p, 0u, p.seq_len, p.past_len, p.kv_capacity,
            q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh, tid2.x, sg, lane, tg_pos, uint2(1u, 1u)
        );
    } else {
        qsa_sdpa_mma64_impl<false, false, KB, VB, false>(
            Q, K_w, K_s, K_b, V_w, V_s, V_b, nullptr, nullptr, idx, row_lens,
            Gate, Out, nullptr, nullptr, nullptr, p, 0u, p.seq_len, p.past_len, p.kv_capacity,
            q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh, tid2.x, sg, lane, tg_pos, uint2(1u, 1u)
        );
    }
}

#define QSA_FUSED_SDPA_SP(NAME, KB, VB) \
    template [[host_name(#NAME)]] kernel void qwen4_qsa_fused_sdpa_sp<KB, VB>( \
        const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, const device int*, \
        const device int*, const device bfloat*, device bfloat*, constant QsaParams&, \
        uint2, uint, uint, uint2);
QSA_FUSED_SDPA_SP(qwen4_qsa_fused_sdpa_sp_q8, 8, 8)
QSA_FUSED_SDPA_SP(qwen4_qsa_fused_sdpa_sp_q4, 4, 4)
QSA_FUSED_SDPA_SP(qwen4_qsa_fused_sdpa_sp_q84, 8, 4)
#undef QSA_FUSED_SDPA_SP

kernel void qwen4_qsa_fused_sdpa_sp_bf16(
    const device bfloat* Q        [[buffer(0)]],
    const device bfloat* K        [[buffer(1)]],
    const device bfloat* V        [[buffer(2)]],
    const device int*    idx      [[buffer(3)]],
    const device int*    row_lens [[buffer(4)]],
    const device bfloat* Gate     [[buffer(5)]],
    device bfloat*       Out      [[buffer(6)]],
    constant QsaParams&  p        [[buffer(7)]],
    uint2                tid2     [[thread_position_in_threadgroup]],
    uint                 sg       [[simdgroup_index_in_threadgroup]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint2                tg_pos   [[threadgroup_position_in_grid]]
) {
    threadgroup half  q_sh[8][256];
    threadgroup half  sg_buf[2][8][8][32];
    threadgroup half  p_sh[8][72];
    threadgroup float a_diag[8][8];
    threadgroup uint  src_t_sh[64];
    threadgroup uint  rescale_sh[8];
    qsa_sdpa_mma64_impl<false, false, 16u, 16u>(
        Q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, K, V, idx, row_lens,
        Gate, Out, nullptr, nullptr, nullptr,
        p, 0u, p.seq_len, p.past_len, p.kv_capacity,
        q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh,
        tid2.x, sg, lane, tg_pos, uint2(1u, 1u)
    );
}

// ----------------------------------------------------------------------------
// 6d. Split-K P2 Combine + Sigmoid Gate: qwen4_qsa_fused_sdpa_p2_gated
//     Combines partial (O_part, M_part, L_part) from ANY P1 kernel and applies
//     bf16(O) * bf16(sigmoid(Gate)).
//     Uses simdgroup reductions for n_splits <= 32 + vectorized float4 path
//     when dispatched with TG = (64, 1, 1) (keeps TG = (256, 1, 1) for 32-chain BF16).
// ----------------------------------------------------------------------------

static inline float qsa_gate_sig(bfloat g, bool fast_gate, uint kv_mode) {
    return fast_gate ? q4_sigmoid_fast(float(g))
        : kv_mode == 0u ? float(q4_sigmoid_bf16(g))
        : precise::divide(1.0f, 1.0f + fast::exp(-float(g)));
}

kernel void qwen4_qsa_fused_sdpa_p2_gated(
    const device float*  O_part [[buffer(0)]],
    const device float*  M_part [[buffer(1)]],
    const device float*  L_part [[buffer(2)]],
    const device bfloat* Gate   [[buffer(3)]],
    device bfloat*       Out    [[buffer(4)]],
    constant QsaParams&  p      [[buffer(5)]],
    uint2                d2     [[thread_position_in_threadgroup]],
    uint2                tg_sz  [[threads_per_threadgroup]],
    uint2                tg_pos [[threadgroup_position_in_grid]]
) {
    #pragma clang fp contract(off)
    const uint d    = d2.x;
    constexpr uint D = Q4_QSA_D; // 256
    const uint hq   = (p.hq > 0u) ? p.hq : Q4_QSA_HQ;
    const uint lhq  = tg_pos.y;
    const uint n_sp = p.n_splits;
    if (lhq >= p.seq_len * hq || d >= D) return;

    // The 32-chain BF16 path stores O_part coalesced as [head, chain, dim].
    // 100% coalesced 128B loads across all 32 lanes -> 4 KiB bank-free o_tile[32][33] transpose
    // -> exact 0-ULP simd_sum + 64-bit bfloat4 stores.
    if (p.kv_mode == Q4_KV_MODE_BF16 && n_sp == 32u) {
        threadgroup float o_tile[32][33];
        const uint lane = d & 31u;
        const uint sg = d >> 5u;
        const uint ml = lhq * 32u + lane;
        const float m = M_part[ml];
        const float weight = fast::exp(m - simd_max(m));
        const float sum = simd_sum(L_part[ml] * weight);
        const uint gate_base = (p.flags & QSA_FLAG_Q_INTERLEAVED_GATE)
            ? (2u * lhq + 1u) * D : lhq * D;
        const size_t o_head_base = size_t(lhq) * 32ul * D;
        for (uint blk = 0u; blk < 8u; ++blk) {
            const uint col_blk = blk * 32u;
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint s = sub * 8u + sg;
                o_tile[s][lane] = O_part[o_head_base + size_t(s) * D + col_blk + lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint col_base = col_blk + sg * 4u;
            const float r0 = precise::divide(simd_sum(o_tile[lane][sg * 4u + 0u] * weight), sum);
            const float r1 = precise::divide(simd_sum(o_tile[lane][sg * 4u + 1u] * weight), sum);
            const float r2 = precise::divide(simd_sum(o_tile[lane][sg * 4u + 2u] * weight), sum);
            const float r3 = precise::divide(simd_sum(o_tile[lane][sg * 4u + 3u] * weight), sum);
            if (lane == 0u) {
                const device bfloat* gp = Gate + gate_base + col_base;
                *reinterpret_cast<device bfloat4*>(Out + size_t(lhq) * D + col_base) = bfloat4(
                    bfloat(r0) * q4_sigmoid_bf16(gp[0]),
                    bfloat(r1) * q4_sigmoid_bf16(gp[1]),
                    bfloat(r2) * q4_sigmoid_bf16(gp[2]),
                    bfloat(r3) * q4_sigmoid_bf16(gp[3])
                );
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const size_t ml_base = size_t(lhq) * n_sp;
    const uint lane = d & 31u;
    float ws = 0.0f;
    float l_tot = 0.0f;
    if (n_sp <= 32u) {
        const float ms = (lane < n_sp) ? M_part[ml_base + lane] : -INFINITY;
        const float ls = (lane < n_sp) ? L_part[ml_base + lane] : 0.0f;
        const float m_max = simd_max(ms);
        ws = (lane < n_sp && ls > 0.0f) ? metal::fast::exp2(ms - m_max) : 0.0f;
        l_tot = simd_sum(ls * ws);
    } else {
        float m_max = -INFINITY;
        for (uint s = 0u; s < n_sp; ++s) m_max = max(m_max, M_part[ml_base + s]);
        for (uint s = 0u; s < n_sp; ++s) {
            const float ls = L_part[ml_base + s];
            if (ls > 0.0f) l_tot = fma(ls, metal::fast::exp2(M_part[ml_base + s] - m_max), l_tot);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? precise::divide(1.0f, l_tot) : 0.0f;
    const bool fast_gate = (p.seq_len > 2u) && !(p.flags & QSA_FLAG_DECODE_GATE);
    const size_t out_row  = size_t(lhq) * D;
    const size_t gate_row = (p.flags & QSA_FLAG_Q_INTERLEAVED_GATE) ? (size_t(lhq) * (2ul * D) + D) : out_row;

    // Fast vectorized 64-thread float4 path (128-bit O_part loads, 64-bit Gate load & Out store).
    if (tg_sz.x == 64u && n_sp <= 32u) {
        if (d >= 64u) return;
        const uint d4 = d << 2u;
        float4 o_tot = float4(0.0f);
        for (uint s = 0u; s < n_sp; ++s) {
            const float w = simd_shuffle(ws, s);
            if (w != 0.0f) {
                const float4 ov = *reinterpret_cast<const device float4*>(O_part + (ml_base + s) * D + d4);
                o_tot = fma(ov, w, o_tot);
            }
        }
        const device bfloat* gp = Gate + gate_row + d4;
        const vec<bfloat, 4> gv = *reinterpret_cast<const device vec<bfloat, 4>*>(gp);
        const float4 scaled = o_tot * inv_l;
        *reinterpret_cast<device vec<bfloat, 4>*>(Out + out_row + d4) = vec<bfloat, 4>(
            bfloat(scaled.x) * bfloat(qsa_gate_sig(gv.x, fast_gate, p.kv_mode)),
            bfloat(scaled.y) * bfloat(qsa_gate_sig(gv.y, fast_gate, p.kv_mode)),
            bfloat(scaled.z) * bfloat(qsa_gate_sig(gv.z, fast_gate, p.kv_mode)),
            bfloat(scaled.w) * bfloat(qsa_gate_sig(gv.w, fast_gate, p.kv_mode))
        );
        return;
    }

    float o_tot = 0.0f;
    if (n_sp <= 32u) {
        for (uint s = 0u; s < n_sp; ++s) {
            const float w = simd_shuffle(ws, s);
            if (w != 0.0f) o_tot = fma(O_part[(ml_base + s) * D + d], w, o_tot);
        }
    } else {
        float m_max = -INFINITY;
        for (uint s = 0u; s < n_sp; ++s) m_max = max(m_max, M_part[ml_base + s]);
        for (uint s = 0u; s < n_sp; ++s) {
            if (L_part[ml_base + s] > 0.0f) {
                o_tot = fma(O_part[(ml_base + s) * D + d], metal::fast::exp2(M_part[ml_base + s] - m_max), o_tot);
            }
        }
    }
    const float sig_g = qsa_gate_sig(Gate[gate_row + d], fast_gate, p.kv_mode);
    Out[out_row + d] = bfloat(o_tot * inv_l) * bfloat(sig_g);
}

// ----------------------------------------------------------------------------
// 7. Single-Pass Causal Dense Prefill SDPA + Sigmoid Gate:
//    qwen4_qsa_dense_prefill_sdpa_{q8,q4,q84,bf16}
//    Replaces mx.fast.scaled_dot_product_attention completely for prefill L > 8
//    when past_len + L <= 2051 AND for BF16 Layer 39 & MTP prefill.
//    Each row `l` attends causally to keys 0 .. (past_len + l).
//    Dispatch: threadgroups = (seq_len, hkv, 1), TG = (256, 1, 1)
// ----------------------------------------------------------------------------

template <uint KB, uint VB>
kernel void qwen4_qsa_dense_prefill_sdpa(
    const device bfloat* Q      [[buffer(0)]],
    const device uint*   K_w    [[buffer(1)]],
    const device bfloat* K_s    [[buffer(2)]],
    const device bfloat* K_b    [[buffer(3)]],
    const device uint*   V_w    [[buffer(4)]],
    const device bfloat* V_s    [[buffer(5)]],
    const device bfloat* V_b    [[buffer(6)]],
    const device bfloat* Gate   [[buffer(7)]],
    device bfloat*       Out    [[buffer(8)]],
    constant QsaParams&  p      [[buffer(9)]],
    uint2                tid2   [[thread_position_in_threadgroup]],
    uint                 sg     [[simdgroup_index_in_threadgroup]],
    uint                 lane   [[thread_index_in_simdgroup]],
    uint2                tg_pos [[threadgroup_position_in_grid]]
) {
    // Exact 16,384 B static TG memory (2 TGs/core on 32 KiB Apple7!): alias a_diag & rescale_sh
    // into p_sh[0][64..207] (unused when !full; dead before epilogue when full <= 512).
    threadgroup half  q_sh[8][256];
    threadgroup half  sg_buf[1][8][8][32];
    threadgroup half  p_sh[8][512];
    threadgroup float (*a_diag)[8] = reinterpret_cast<threadgroup float (*)[8]>(&p_sh[0][64]);
    threadgroup uint* rescale_sh   = reinterpret_cast<threadgroup uint*>(&p_sh[0][192]);
    if (KB == 4u && VB == 4u && p.kv_mode == QSA_KV_MODE_TQ4) {
        qsa_sdpa_mma64_impl<true, false, 4u, 4u, true>(
            Q, K_w, K_s, K_b, V_w, V_s, V_b, nullptr, nullptr, nullptr, nullptr,
            Gate, Out, nullptr, nullptr, nullptr, p, 0u, p.seq_len, p.past_len, p.kv_capacity,
            q_sh, sg_buf, p_sh, a_diag, nullptr, rescale_sh, tid2.x, sg, lane, tg_pos, uint2(1u, 1u)
        );
    } else {
        qsa_sdpa_mma64_impl<true, false, KB, VB, false>(
            Q, K_w, K_s, K_b, V_w, V_s, V_b, nullptr, nullptr, nullptr, nullptr,
            Gate, Out, nullptr, nullptr, nullptr, p, 0u, p.seq_len, p.past_len, p.kv_capacity,
            q_sh, sg_buf, p_sh, a_diag, nullptr, rescale_sh, tid2.x, sg, lane, tg_pos, uint2(1u, 1u)
        );
    }
}

#define QSA_DENSE_PREFILL_SDPA(NAME, KB, VB) \
    template [[host_name(#NAME)]] kernel void qwen4_qsa_dense_prefill_sdpa<KB, VB>( \
        const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, \
        const device uint*, const device bfloat*, const device bfloat*, const device bfloat*, \
        device bfloat*, constant QsaParams&, uint2, uint, \
        uint, uint2);
QSA_DENSE_PREFILL_SDPA(qwen4_qsa_dense_prefill_sdpa_q8, 8, 8)
QSA_DENSE_PREFILL_SDPA(qwen4_qsa_dense_prefill_sdpa_q4, 4, 4)
QSA_DENSE_PREFILL_SDPA(qwen4_qsa_dense_prefill_sdpa_q84, 8, 4)
#undef QSA_DENSE_PREFILL_SDPA

kernel void qwen4_qsa_dense_prefill_sdpa_bf16(
    const device bfloat* Q      [[buffer(0)]],
    const device bfloat* K      [[buffer(1)]],
    const device bfloat* V      [[buffer(2)]],
    const device bfloat* Gate   [[buffer(3)]],
    device bfloat*       Out    [[buffer(4)]],
    constant QsaParams&  p      [[buffer(5)]],
    uint2                tid2   [[thread_position_in_threadgroup]],
    uint                 sg     [[simdgroup_index_in_threadgroup]],
    uint                 lane   [[thread_index_in_simdgroup]],
    uint2                tg_pos [[threadgroup_position_in_grid]]
) {
    threadgroup half  q_sh[8][256];
    threadgroup half  sg_buf[1][8][8][32];
    threadgroup half  p_sh[8][512];
    threadgroup float (*a_diag)[8] = reinterpret_cast<threadgroup float (*)[8]>(&p_sh[0][64]);
    threadgroup uint* rescale_sh   = reinterpret_cast<threadgroup uint*>(&p_sh[0][192]);
    qsa_sdpa_mma64_impl<true, false, 16u, 16u>(
        Q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, K, V, nullptr, nullptr,
        Gate, Out, nullptr, nullptr, nullptr,
        p, 0u, p.seq_len, p.past_len, p.kv_capacity,
        q_sh, sg_buf, p_sh, a_diag, nullptr, rescale_sh,
        tid2.x, sg, lane, tg_pos, uint2(1u, 1u)
    );
}
