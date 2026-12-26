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
constant constexpr uint QSA_FLAG_NORM_ONES_CENTERED = 0x08u;
constant constexpr uint QSA_FLAG_Q_INTERLEAVED_GATE = 0x10u;
constant constexpr uint QSA_FLAG_IDX_PACKED_QK      = 0x20u;
constant constexpr uint QSA_FLAG_BATCH_MULTI        = 0x40u;
constant constexpr uint QSA_FLAG_DECODE_GATE        = 0x80u;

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

// Helper for FP32 MMA64: unpack 8 tokens x 16 dims into threadgroup float[8][16] via zero-I2F SWAR.
template <uint BITS>
static inline void qsa_load_tile8x16_f(
    const device uint* words, const device bfloat* bf,
    size_t h_base_tok, uint t_base, uint t_cnt, uint dk, uint lane,
    float sc, float bi, threadgroup float (*dst)[16]
) {
    if (BITS == 16u) {
        const uint u = lane >> 2u, c = (lane & 3u) << 2u;
        *reinterpret_cast<threadgroup float4*>(&dst[u][c]) =
            (u < t_cnt) ? q4_ld_bf16x4(bf + (h_base_tok + t_base + u) * Q4_QSA_D + dk + c) : float4(0.0f);
    } else if (BITS == 8u) {
        const uint u = lane >> 2u, w = lane & 3u;
        *reinterpret_cast<threadgroup float4*>(&dst[u][w << 2u]) =
            (u < t_cnt) ? fma(q4_q8_unpack_swar(words[(h_base_tok + t_base + u) * 64ul + (dk >> 2u) + w]), sc, bi) : float4(0.0f);
    } else if (lane < 16u) {
        const uint u = lane >> 1u, w = lane & 1u;
        if (u < t_cnt) {
            float4 lo_f, hi_f;
            qsa_unpack_q4_swar(words[(h_base_tok + t_base + u) * 32ul + (dk >> 3u) + w], lo_f, hi_f);
            *reinterpret_cast<threadgroup float4*>(&dst[u][w << 3u])      = fma(lo_f, sc, bi);
            *reinterpret_cast<threadgroup float4*>(&dst[u][(w << 3u) + 4u]) = fma(hi_f, sc, bi);
        } else {
            *reinterpret_cast<threadgroup float4*>(&dst[u][w << 3u])      = float4(0.0f);
            *reinterpret_cast<threadgroup float4*>(&dst[u][(w << 3u) + 4u]) = float4(0.0f);
        }
    }
}

static inline void qsa_st_bf16_chain8(device float* O_part, uint base, uint sp, float4 a, float4 b) {
    O_part[(base + 0u) * 32u + sp] = a.x; O_part[(base + 1u) * 32u + sp] = a.y;
    O_part[(base + 2u) * 32u + sp] = a.z; O_part[(base + 3u) * 32u + sp] = a.w;
    O_part[(base + 4u) * 32u + sp] = b.x; O_part[(base + 5u) * 32u + sp] = b.y;
    O_part[(base + 6u) * 32u + sp] = b.z; O_part[(base + 7u) * 32u + sp] = b.w;
}

static inline uint qsa_order_key(float score) {
    return metal::isnan(score) ? 0xFFFFFFFFu : as_type<uint>(score);
}

static inline float qsa_relu_nan(float v) {
    return metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f);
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
    const device bfloat* q_raw     [[buffer(0)]],
    const device bfloat* k_raw     [[buffer(1)]],
    const device bfloat* q_norm_w  [[buffer(2)]],
    const device bfloat* k_norm_w  [[buffer(3)]],
    const device int*    pos_ids   [[buffer(4)]],
    device bfloat*       q_out     [[buffer(5)]],
    device bfloat*       k_out     [[buffer(6)]],
    constant QsaParams&  p         [[buffer(7)]],
    uint2                lid2      [[thread_position_in_threadgroup]],
    uint                 lane      [[thread_index_in_simdgroup]],
    uint                 sg        [[simdgroup_index_in_threadgroup]],
    uint2                tg_pos    [[threadgroup_position_in_grid]]
) {
    const uint lid = lid2.x;
    constexpr uint D = Q4_QSA_D; // 256
    constexpr uint N_READS = 4u;

    const uint hq      = (p.hq > 0u) ? p.hq : Q4_QSA_HQ;
    const uint hkv     = (p.hkv > 0u) ? p.hkv : Q4_QSA_HKV;
    const uint rot_dim = (p.rot_dim > 0u) ? p.rot_dim : Q4_QSA_ROT;
    const float eps    = (p.rms_eps > 0.0f) ? p.rms_eps : Q4_RMS_EPS;
    const float theta  = (p.rope_theta > 0.0f) ? p.rope_theta : 1e7f;
    const float w_off  = (p.flags & QSA_FLAG_NORM_ONES_CENTERED) ? 0.0f : 1.0f;

    const uint h = tg_pos.x;
    const uint t = tg_pos.y;
    if (t >= p.seq_len || h >= (hq + hkv)) return;

    const bool is_q = (h < hq);
    const uint q_head_stride = (p.flags & QSA_FLAG_Q_INTERLEAVED_GATE) ? (2u * D) : D;
    const device bfloat* x_ptr = is_q
        ? (q_raw + (size_t(t) * hq + h) * q_head_stride)
        : (k_raw + (size_t(t) * hkv + (h - hq)) * D);
    const device bfloat* w_ptr = is_q ? q_norm_w : k_norm_w;

    threadgroup float  local_sums[2];
    threadgroup bfloat normed[D];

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
    const uint half_dim = rot_dim >> 1u;
    const float pos = float(pos_ids[t]);
    device bfloat* out_ptr = is_q
        ? (q_out + (size_t(t) * hq + h) * D)
        : (k_out + (size_t(t) * hkv + (h - hq)) * D);

    const uint total_slots = half_dim + (D - rot_dim);
    for (uint slot = lid; slot < total_slots; slot += 64u) {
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
            out_ptr[d0] = bfloat(fma(xv, c, -xp * s));
            out_ptr[d1] = bfloat(fma(xp, c, xv * s));
        }
    }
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

    const uint half_dim = rot_dim >> 1u;
    const float pos = float(pos_ids[t]);
    const uint total_slots = half_dim + (D_IDX - rot_dim);
    for (uint slot = lane; slot < total_slots; slot += 32u) {
        if (slot >= half_dim) {
            const uint pass_d = rot_dim + (slot - half_dim);
            out_ptr[pass_d] = normed[pass_d];
        } else {
            const uint d0 = slot;
            const uint d1 = slot + half_dim;
            const float angle = pos * qsa_inv_freq(slot, rot_dim, theta);
            const float c = metal::cos(angle);
            const float s = metal::sin(angle);
            const float xv = float(normed[d0]);
            const float xp = float(normed[d1]);
            out_ptr[d0] = bfloat(xv * c - xp * s);
            out_ptr[d1] = bfloat(xp * c + xv * s);
        }
    }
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
    const device bfloat*        raw_k        [[buffer(0)]],
    const device int*           raw_pos      [[buffer(1)]],
    const device bfloat*        k_norm_w     [[buffer(2)]],
    device bfloat*              pooled_cache [[buffer(3)]],
    constant QsaPoolIdxKParams& p            [[buffer(4)]],
    uint                        lane         [[thread_index_in_simdgroup]],
    uint                        blk_rel      [[threadgroup_position_in_grid]]
) {
    constexpr uint D_IDX = Q4_QSA_IDX_D; // 128
    constexpr uint N_READS = 4u;
    if (blk_rel >= p.num_new_blocks) return;

    const uint ratio   = (p.compress_ratio > 0u) ? p.compress_ratio : Q4_QSA_IDX_RATIO;
    const uint rot_dim = (p.rot_dim > 0u) ? p.rot_dim : Q4_QSA_ROT;
    const float eps    = (p.rms_eps > 0.0f) ? p.rms_eps : Q4_RMS_EPS;
    const float theta  = (p.rope_theta > 0.0f) ? p.rope_theta : 1e7f;
    const float w_off  = (p.flags & QSA_FLAG_NORM_ONES_CENTERED) ? 0.0f : 1.0f;
    const uint raw_cap = p.raw_capacity;

    const uint blk_raw_start = p.raw_start_idx + blk_rel * ratio;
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
    const float pos = float(raw_pos[pos_slot]);
    const uint half_dim = rot_dim >> 1u;
    const uint total_slots = half_dim + (D_IDX - rot_dim);
    device bfloat* dst = pooled_cache + size_t(p.dst_block_start + blk_rel) * D_IDX;

    for (uint slot = lane; slot < total_slots; slot += 32u) {
        if (slot >= half_dim) {
            const uint pass_d = rot_dim + (slot - half_dim);
            dst[pass_d] = normed[pass_d];
        } else {
            const uint d0 = slot;
            const uint d1 = slot + half_dim;
            const float angle = pos * qsa_inv_freq(slot, rot_dim, theta);
            const float c = metal::cos(angle);
            const float s = metal::sin(angle);
            const float xv = float(normed[d0]);
            const float xp = float(normed[d1]);
            dst[d0] = bfloat(xv * c - xp * s);
            dst[d1] = bfloat(xp * c + xv * s);
        }
    }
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

template <uint BITS>
kernel void qwen4_kv_quantize_g64_entry(
    const device bfloat* src [[buffer(0)]],
    device uint* dst_w0 [[buffer(1)]],  device bfloat* dst_s0 [[buffer(2)]],  device bfloat* dst_b0 [[buffer(3)]],
    constant QsaParams& p [[buffer(4)]],
    device uint* dst_w1 [[buffer(5)]],  device bfloat* dst_s1 [[buffer(6)]],  device bfloat* dst_b1 [[buffer(7)]],
    device uint* dst_w2 [[buffer(8)]],  device bfloat* dst_s2 [[buffer(9)]],  device bfloat* dst_b2 [[buffer(10)]],
    device uint* dst_w3 [[buffer(11)]], device bfloat* dst_s3 [[buffer(12)]], device bfloat* dst_b3 [[buffer(13)]],
    constant QsaBatchMeta& bm [[buffer(14)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]
) {
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = multi ? tg_pos.z : 0u;
    if (multi && b >= bm.batch) return;
    const uint seq_l = multi ? bm.seq_len : p.seq_len;
    const uint hkv   = (p.hkv > 0u) ? p.hkv : Q4_QSA_HKV;
    qsa_kv_quantize_g64_impl<BITS>(
        src,
        multi ? qsa_pick4(b, dst_w0, dst_w1, dst_w2, dst_w3) : dst_w0,
        multi ? qsa_pick4(b, dst_s0, dst_s1, dst_s2, dst_s3) : dst_s0,
        multi ? qsa_pick4(b, dst_b0, dst_b1, dst_b2, dst_b3) : dst_b0,
        seq_l, b * seq_l + tg_pos.y, tg_pos.y,
        multi ? bm.past_lens[b] : p.past_len,
        multi ? bm.kv_caps[b]   : p.kv_capacity,
        hkv, tg_pos.x, sg, lane
    );
}

#define QSA_KV_QUANT(NAME, BITS) \
    template [[host_name(#NAME)]] kernel void qwen4_kv_quantize_g64_entry<BITS>( \
        const device bfloat*, device uint*, device bfloat*, device bfloat*, constant QsaParams&, \
        device uint*, device bfloat*, device bfloat*, device uint*, device bfloat*, device bfloat*, \
        device uint*, device bfloat*, device bfloat*, constant QsaBatchMeta&, uint, uint, uint3);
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
    threadgroup half k_sh[8][8][32];         // 4 KiB (aliases float[8][16][8] for L >= 3)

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

    threadgroup float (*c_sh)[16][8] = reinterpret_cast<threadgroup float (*)[16][8]>(k_sh);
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
        for (uint dk = 0u; dk < D_IDX; dk += 32u) {
            *reinterpret_cast<threadgroup half4*>(&k_sh[sg][u_base][c4]) =
                ok0 ? qsa_ld_bf16x4_h(pk + size_t(b0 + u_base) * D_IDX + dk + c4) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(&k_sh[sg][u_base + 4u][c4]) =
                ok1 ? qsa_ld_bf16x4_h(pk + size_t(b0 + u_base + 4u) * D_IDX + dk + c4) : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 kf, qf0, qf1;
                simdgroup_load(kf,  &k_sh[sg][0][j * 8u], 32ul, ulong2(0ul, 0ul), true);
                simdgroup_load(qf0, &q_sh[0][dk + j * 8u], D_IDX);
                simdgroup_multiply_accumulate(acc0, qf0, kf, acc0);
                simdgroup_load(qf1, &q_sh[8][dk + j * 8u], D_IDX);
                simdgroup_multiply_accumulate(acc1, qf1, kf, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Per-simdgroup reuse of k_sh[sg] (512 B) as c_sh[sg][16][8] (512 B).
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
    const device bfloat* iq         [[buffer(0)]],
    const device bfloat* pk         [[buffer(1)]],
    device uint*         order_keys [[buffer(2)]],
    constant QsaParams&  p          [[buffer(3)]],
    uint2                tid2       [[thread_position_in_threadgroup]],
    uint                 sg         [[simdgroup_index_in_threadgroup]],
    uint                 lane       [[thread_index_in_simdgroup]],
    uint2                tg_pos     [[threadgroup_position_in_grid]]
) {
    const uint tid = tid2.x;
    constexpr uint H      = Q4_QSA_IDX_HQ; // 4
    constexpr uint D_IDX  = Q4_QSA_IDX_D;  // 128
    constexpr uint TILE_L = 8u;
    constexpr uint TILE_M = TILE_L * H;    // 32
    constexpr uint TILE_B = 32u;
    constexpr uint TILE_K = 16u;

    const uint rows     = p.seq_len;
    const uint max_b    = p.max_blocks;
    const uint blk_base = tg_pos.x * TILE_B;
    const uint row_base = tg_pos.y * TILE_L;
    if (blk_base >= max_b || row_base >= rows) return;

    const float div = (p.idx_divisor > 0.0f) ? p.idx_divisor : 11.313708498984761f;

    threadgroup half  q_sh[TILE_M][TILE_K];
    threadgroup half  k_sh[TILE_B][TILE_K];
    threadgroup float c_sh[TILE_M][TILE_B];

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
            b_valid ? qsa_ld_bf16x4_h(pk + size_t(b_abs_load) * D_IDX + k0 + load_col) : half4(0.0h);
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
    uint2                  tid2       [[thread_position_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint2                  tg_pos     [[threadgroup_position_in_grid]]
) {
    const uint tid   = tid2.x;
    constexpr uint TG = 1024u;
    const uint row   = tg_pos.y;
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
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
    const uint n          = key_tokens / R;
    const uint tail       = key_tokens - n * R;

    device int* out_row = tokens + size_t(row) * max_sel;

    // Safe dense fallback if a mixed chunk row has <= K complete blocks.
    if (n <= K) {
        const uint lim = min(key_tokens, max_sel);
        for (uint t = tid; t < lim; t += TG) {
            out_row[t] = int(t);
        }
        if (tid == 0u) {
            row_lens[row] = int(lim);
        }
        return;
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
            const uint k      = ctz(hit_mask);
            hit_mask         &= (hit_mask - 1u);
            const uint base_t = (e_beg + k) * R;
            const uint out_p  = h_rank * R;
            for (uint r = 0u; r < R; ++r) {
                out_row[out_p + r] = int(base_t + r);
            }
            h_rank += 1u;
        }
        if (m_base + MACRO_SPAN < n) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < tail) {
        out_row[K * R + tid] = int(n * R + tid);
    }
    if (tid == 0u) {
        row_lens[row] = int(K * R + tail);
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

template <bool IS_DIRECT, bool IS_P1, uint K_BITS, uint V_BITS>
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
    threadgroup half     (*sg_buf)[8][32],
    threadgroup half     (*p_sh)[(IS_DIRECT && !IS_P1) ? 512u : (IS_DIRECT && IS_P1) ? 136u : 72u],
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
    constexpr bool DENSE    = IS_DIRECT && !IS_P1;
    constexpr bool FP32_MMA = IS_DIRECT && IS_P1;
    constexpr uint P_STRIDE = DENSE ? 512u : FP32_MMA ? 136u : 72u;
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
    // Cooperative load Q[8, 256]: raw BF16 bits for FP32_MMA (0-ULP exact), scaled half otherwise.
    {
        const uint qh  = tid >> 5u;         // 0..7
        const uint col = (tid & 31u) << 3u; // 0, 8, .., 248
        const device bfloat* qp = Q + (size_t(abs_l) * hq + (h_kv * GQA + qh)) * D + col;
        if (FP32_MMA) {
            *reinterpret_cast<threadgroup ushort4*>(&q_sh[qh][col])      = *reinterpret_cast<const device ushort4*>(qp);
            *reinterpret_cast<threadgroup ushort4*>(&q_sh[qh][col + 4u]) = *reinterpret_cast<const device ushort4*>(qp + 4u);
        } else {
            *reinterpret_cast<threadgroup half4*>(&q_sh[qh][col])      = half4(q4_ld_bf16x4(qp)      * sc_q);
            *reinterpret_cast<threadgroup half4*>(&q_sh[qh][col + 4u]) = half4(q4_ld_bf16x4(qp + 4u) * sc_q);
        }
    }

    // Persistent FP32 O accumulators: simdgroup `sg` owns d = sg*32 .. sg*32+31 across 8 heads.
    simdgroup_float8x8 o_frag[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        o_frag[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint t_beg = 0u;
    uint lim   = 0u;
    const uint N_sel = p.max_sel;
    if (IS_DIRECT) {
        uint rlen = past_len + l + 1u;
        if (kv_cap > 0u) rlen = min(rlen, kv_cap);
        if (IS_P1) {
            const uint chunk = (rlen + n_sp - 1u) / n_sp;
            t_beg = sp * chunk;
            lim   = min(t_beg + chunk, rlen);
        } else {
            lim = rlen;
        }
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

    // Self-local bank-swizzled s_acc pointer inside private sg_buf[sg] (512 B >= 352 B max).
    threadgroup float* my_s_dst = reinterpret_cast<threadgroup float*>(&sg_buf[sg][0][0]) + (sg & 3u) * 8u;
    const uint kb0 = lane >> 3u;
    const uint kb1 = kb0 + 4u;
    const uint ko  = lane & 7u;
    const threadgroup float* s_rd0 = reinterpret_cast<const threadgroup float*>(&sg_buf[kb0][0][0]) + (kb0 & 3u) * 8u + sg * 8u + ko;
    const threadgroup float* s_rd1 = reinterpret_cast<const threadgroup float*>(&sg_buf[kb1][0][0]) + (kb1 & 3u) * 8u + sg * 8u + ko;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = t_beg; pos < lim; pos += TILE_T) {
        const uint cnt = min(TILE_T, lim - pos);

        // Cache up to 64 gathered token indices once per tile for sparse attention.
        if (!IS_DIRECT) {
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

            if (FP32_MMA) {
                threadgroup float (*sg_f)[16] = reinterpret_cast<threadgroup float (*)[16]>(&sg_buf[sg][0][0]);
                const uint u_sb = (K_BITS == 4u) ? (lane >> 1u) : (lane >> 2u);
                const bool sb_ok = (K_BITS != 16u) && ((K_BITS != 4u) || (lane < 16u)) && (u_sb < k_cnt);
                const size_t sb_off = sb_base + size_t(pos + k_off + u_sb) * 4ul;
                const float4 ks = sb_ok ? q4_ld_bf16x4(K_s + sb_off) : float4(0.0f);
                const float4 kb = sb_ok ? q4_ld_bf16x4(K_b + sb_off) : float4(0.0f);
                #pragma unroll
                for (uint g = 0u; g < 4u; ++g) {
                    const float sc = ks[g], bi = kb[g];
                    #pragma unroll
                    for (uint sub = 0u; sub < 4u; ++sub) {
                        const uint dk = g * 64u + sub * 16u;
                        qsa_load_tile8x16_f<K_BITS>(K_w, K_bf, h_off_tok, pos + k_off, k_cnt, dk, lane, sc, bi, sg_f);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint j = 0u; j < 2u; ++j) {
                            simdgroup_half8x8 qh;
                            simdgroup_load(qh, &q_sh[0][dk + j * 8u], D);
                            simdgroup_float8x8 qf, kf;
                            qf.thread_elements()[0] = as_type<float>(uint(as_type<ushort>(qh.thread_elements()[0])) << 16u);
                            qf.thread_elements()[1] = as_type<float>(uint(as_type<ushort>(qh.thread_elements()[1])) << 16u);
                            simdgroup_load(kf, &sg_f[0][j * 8u], 16ul, ulong2(0ul, 0ul), true);
                            simdgroup_multiply_accumulate(s_acc, qf, kf, s_acc);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                s_acc.thread_elements()[0] *= sc_q;
                s_acc.thread_elements()[1] *= sc_q;
            } else if (K_BITS == 16u) {
                const uint u_base = lane >> 3u;        // 0..3
                const uint c4     = (lane & 7u) << 2u; // 0,4,..,28
                const bool u0_ok  = (u_base < k_cnt);
                const bool u1_ok  = (u_base + 4u < k_cnt);
                const uint t0 = u0_ok ? (IS_DIRECT ? (pos + k_off + u_base)      : src_t_sh[k_off + u_base])      : 0u;
                const uint t1 = u1_ok ? (IS_DIRECT ? (pos + k_off + u_base + 4u) : src_t_sh[k_off + u_base + 4u]) : 0u;
                const size_t k0_base = bf_base + size_t(t0) * D;
                const size_t k1_base = bf_base + size_t(t1) * D;
                for (uint dk = 0u; dk < D; dk += 32u) {
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base][c4]) =
                        u0_ok ? qsa_ld_bf16x4_h(K_bf + k0_base + dk + c4) : half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base + 4u][c4]) =
                        u1_ok ? qsa_ld_bf16x4_h(K_bf + k1_base + dk + c4) : half4(0.0h);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_half8x8 qf, kf;
                        simdgroup_load(qf, &q_sh[0][dk + j * 8u], D);
                        simdgroup_load(kf, &sg_buf[sg][0][j * 8u], 32ul, ulong2(0ul, 0ul), true);
                        simdgroup_multiply_accumulate(s_acc, qf, kf, s_acc);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else if (K_BITS == 8u) {
                const uint u_base = lane >> 3u; // 0..3
                const uint w_loc  = lane & 7u;  // 0..7 (4 elems/word -> 32 dims)
                const bool u0_ok  = (u_base < k_cnt);
                const bool u1_ok  = (u_base + 4u < k_cnt);
                const uint t0 = u0_ok ? (IS_DIRECT ? (pos + k_off + u_base)      : src_t_sh[k_off + u_base])      : 0u;
                const uint t1 = u1_ok ? (IS_DIRECT ? (pos + k_off + u_base + 4u) : src_t_sh[k_off + u_base + 4u]) : 0u;
                const size_t w0_base  = kh_w_base + size_t(t0) * 64ul;
                const size_t w1_base  = kh_w_base + size_t(t1) * 64ul;
                const float4 ks0 = u0_ok ? q4_ld_bf16x4(K_s + sb_base + size_t(t0) * 4ul) : float4(0.0f);
                const float4 kb0v = u0_ok ? q4_ld_bf16x4(K_b + sb_base + size_t(t0) * 4ul) : float4(0.0f);
                const float4 ks1 = u1_ok ? q4_ld_bf16x4(K_s + sb_base + size_t(t1) * 4ul) : float4(0.0f);
                const float4 kb1v = u1_ok ? q4_ld_bf16x4(K_b + sb_base + size_t(t1) * 4ul) : float4(0.0f);
                #pragma unroll
                for (uint g = 0u; g < 4u; ++g) {
                    const float sc0 = ks0[g];
                    const float bi0 = kb0v[g];
                    const float sc1 = ks1[g];
                    const float bi1 = kb1v[g];
                    #pragma unroll
                    for (uint sub = 0u; sub < 2u; ++sub) {
                        const uint dk    = g * 64u + sub * 32u;
                        const uint w_idx = g * 16u + sub * 8u + w_loc;
                        *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base][w_loc * 4u]) =
                            u0_ok ? qsa_tile_kv<DENSE>(fma(q4_q8_unpack_swar(K_w[w0_base + w_idx]), sc0, bi0)) : half4(0.0h);
                        *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base + 4u][w_loc * 4u]) =
                            u1_ok ? qsa_tile_kv<DENSE>(fma(q4_q8_unpack_swar(K_w[w1_base + w_idx]), sc1, bi1)) : half4(0.0h);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            simdgroup_half8x8 qf, kf;
                            simdgroup_load(qf, &q_sh[0][dk + j * 8u], D);
                            simdgroup_load(kf, &sg_buf[sg][0][j * 8u], 32ul, ulong2(0ul, 0ul), true);
                            simdgroup_multiply_accumulate(s_acc, qf, kf, s_acc);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            } else {
                // K_BITS == 4: 8 keys x 4 u32 words (32 dims) = 32 u32 words -> 1 word/lane.
                const uint u_loc = lane >> 2u; // 0..7
                const uint w_loc = lane & 3u;  // 0..3 (8 elems/word -> 32 dims)
                const bool u_ok  = (u_loc < k_cnt);
                const uint t0 = u_ok ? (IS_DIRECT ? (pos + k_off + u_loc) : src_t_sh[k_off + u_loc]) : 0u;
                const size_t w0_base = kh_w_base + size_t(t0) * 32ul;
                const float4 ks0 = u_ok ? q4_ld_bf16x4(K_s + sb_base + size_t(t0) * 4ul) : float4(0.0f);
                const float4 kb0v = u_ok ? q4_ld_bf16x4(K_b + sb_base + size_t(t0) * 4ul) : float4(0.0f);
                #pragma unroll
                for (uint g = 0u; g < 4u; ++g) {
                    const float sc0 = ks0[g];
                    const float bi0 = kb0v[g];
                    #pragma unroll
                    for (uint sub = 0u; sub < 2u; ++sub) {
                        const uint dk    = g * 64u + sub * 32u;
                        const uint w_idx = g * 8u + sub * 4u + w_loc;
                        if (u_ok) {
                            qsa_unpack_q4_h<DENSE>(K_w[w0_base + w_idx], sc0, bi0, &sg_buf[sg][u_loc][w_loc * 8u]);
                        } else {
                            *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_loc][w_loc * 8u])      = half4(0.0h);
                            *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_loc][w_loc * 8u + 4u]) = half4(0.0h);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            simdgroup_half8x8 qf, kf;
                            simdgroup_load(qf, &q_sh[0][dk + j * 8u], D);
                            simdgroup_load(kf, &sg_buf[sg][0][j * 8u], 32ul, ulong2(0ul, 0ul), true);
                            simdgroup_multiply_accumulate(s_acc, qf, kf, s_acc);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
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
            // Complete the score row before rounding softmax probabilities.
            // Each SIMD group owns one query head across all 64-key tiles.
            threadgroup bfloat* row = reinterpret_cast<threadgroup bfloat*>(p_sh[sg]);
            row[pos + lane] = lane < cnt ? bfloat(*s_rd0) : bfloat(-INFINITY);
            row[pos + lane + 32u] = lane + 32u < cnt ? bfloat(*s_rd1) : bfloat(-INFINITY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (pos + TILE_T < lim) continue;
            // Four adjacent scores per lane, then one partial sum per
            // 128 keys. Round the probabilities before multiplying by V.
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
            // Clear the masked columns of the last 8-wide matrix tile too.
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
            if (FP32_MMA) {
                threadgroup float (*p_f)[68] = reinterpret_cast<threadgroup float (*)[68]>(p_sh);
                p_f[sg][lane] = w0;
                p_f[sg][lane + 32u] = w1;
            } else {
                p_sh[sg][lane] = half(w0);
                p_sh[sg][lane + 32u] = half(w1);
            }
            if (lane < 8u)  a_diag[sg][lane] = (lane == sg) ? alpha : 0.0f;
            if (lane == 0u) rescale_sh[sg]   = uint(need_scale);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ---- Phase 3: Simdgroup-local PV (ZERO threadgroup_barrier inside loop!) ----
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
        const uint g_v   = sg >> 1u; // 0..3 (2 simdgroups per 64-dim group)
        const uint sub_v = sg & 1u;  // 0 or 1

        const uint pv_count = full ? lim : cnt;
        const uint pv_base = full ? 0u : pos;
        for (uint t = 0u; t < pv_count; t += 8u) {
            const uint t_cnt = min(8u, pv_count - t);
            if (FP32_MMA) {
                threadgroup float (*p_f)[68]  = reinterpret_cast<threadgroup float (*)[68]>(p_sh);
                threadgroup float (*sg_f)[16] = reinterpret_cast<threadgroup float (*)[16]>(&sg_buf[sg][0][0]);
                simdgroup_float8x8 pf;
                simdgroup_load(pf, &p_f[0][t], 68ul);
                const uint u_sb = (V_BITS == 4u) ? (lane >> 1u) : (lane >> 2u);
                const bool sb_ok = (V_BITS != 16u) && ((V_BITS != 4u) || (lane < 16u)) && (u_sb < t_cnt);
                const size_t sbi = sb_base + size_t(pv_base + t + u_sb) * 4ul + g_v;
                const float vsc = sb_ok ? float(V_s[sbi]) : 0.0f;
                const float vbi = sb_ok ? float(V_b[sbi]) : 0.0f;
                #pragma unroll
                for (uint h = 0u; h < 2u; ++h) {
                    qsa_load_tile8x16_f<V_BITS>(V_w, V_bf, h_off_tok, pv_base + t, t_cnt, d0 + h * 16u, lane, vsc, vbi, sg_f);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_float8x8 vf0, vf1;
                    simdgroup_load(vf0, &sg_f[0][0], 16ul);
                    simdgroup_multiply_accumulate(o_frag[h * 2u],      pf, vf0, o_frag[h * 2u]);
                    simdgroup_load(vf1, &sg_f[0][8], 16ul);
                    simdgroup_multiply_accumulate(o_frag[h * 2u + 1u], pf, vf1, o_frag[h * 2u + 1u]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                continue;
            }
            if (V_BITS == 16u) {
                const uint u_base = lane >> 3u;
                const uint c4     = (lane & 7u) << 2u;
                if (u_base < t_cnt) {
                    const uint st = IS_DIRECT ? (pv_base + t + u_base) : src_t_sh[t + u_base];
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base][c4]) =
                        full
                            ? *reinterpret_cast<const device half4*>(V_bf + bf_base + size_t(st) * D + d0 + c4)
                            : qsa_ld_bf16x4_h(V_bf + bf_base + size_t(st) * D + d0 + c4);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base][c4]) = half4(0.0h);
                }
                if (u_base + 4u < t_cnt) {
                    const uint st = IS_DIRECT ? (pv_base + t + u_base + 4u) : src_t_sh[t + u_base + 4u];
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base + 4u][c4]) =
                        full
                            ? *reinterpret_cast<const device half4*>(V_bf + bf_base + size_t(st) * D + d0 + c4)
                            : qsa_ld_bf16x4_h(V_bf + bf_base + size_t(st) * D + d0 + c4);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base + 4u][c4]) = half4(0.0h);
                }
            } else if (V_BITS == 8u) {
                const uint u_base = lane >> 3u;
                const uint w_loc  = lane & 7u;
                const uint w_idx  = g_v * 16u + sub_v * 8u + w_loc;
                if (u_base < t_cnt) {
                    const uint st   = IS_DIRECT ? (pv_base + t + u_base) : src_t_sh[t + u_base];
                    const uint word = V_w[vh_w_base + size_t(st) * 64ul + w_idx];
                    const size_t sbi = sb_base + size_t(st) * 4ul + g_v;
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base][w_loc * 4u]) =
                        qsa_tile_kv<DENSE>(fma(q4_q8_unpack_swar(word), float(V_s[sbi]), float(V_b[sbi])));
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base][w_loc * 4u]) = half4(0.0h);
                }
                if (u_base + 4u < t_cnt) {
                    const uint st   = IS_DIRECT ? (pv_base + t + u_base + 4u) : src_t_sh[t + u_base + 4u];
                    const uint word = V_w[vh_w_base + size_t(st) * 64ul + w_idx];
                    const size_t sbi = sb_base + size_t(st) * 4ul + g_v;
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base + 4u][w_loc * 4u]) =
                        qsa_tile_kv<DENSE>(fma(q4_q8_unpack_swar(word), float(V_s[sbi]), float(V_b[sbi])));
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_base + 4u][w_loc * 4u]) = half4(0.0h);
                }
            } else {
                // V_BITS == 4: 1 u32 word/lane -> 8 elems
                const uint u_loc = lane >> 2u;
                const uint w_loc = lane & 3u;
                const uint w_idx = g_v * 8u + sub_v * 4u + w_loc;
                if (u_loc < t_cnt) {
                    const uint st   = IS_DIRECT ? (pv_base + t + u_loc) : src_t_sh[t + u_loc];
                    const uint word = V_w[vh_w_base + size_t(st) * 32ul + w_idx];
                    const size_t sbi = sb_base + size_t(st) * 4ul + g_v;
                    qsa_unpack_q4_h<DENSE>(word, float(V_s[sbi]), float(V_b[sbi]), &sg_buf[sg][u_loc][w_loc * 8u]);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_loc][w_loc * 8u])      = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(&sg_buf[sg][u_loc][w_loc * 8u + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 pf;
            simdgroup_load(pf, &p_sh[0][t], P_STRIDE);
            // Preserve small BF16 probabilities outside the FP16 range.
            if (full) {
                simdgroup_float8x8 p32;
                p32.thread_elements()[0] = as_type<float>(uint(as_type<ushort>(pf.thread_elements()[0])) << 16u);
                p32.thread_elements()[1] = as_type<float>(uint(as_type<ushort>(pf.thread_elements()[1])) << 16u);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 vf;
                    simdgroup_load(vf, &sg_buf[sg][0][j * 8u], 32ul);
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
                    simdgroup_load(vf, &sg_buf[sg][0][j * 8u], 32ul);
                    simdgroup_multiply_accumulate(o_frag[j], pf, vf, o_frag[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
        const size_t o_base  = out_idx * D;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = (i << 5u) + lane;
            O_part[o_base + d] = o_half[sg * 128u + d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 4u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(o_frag[j], o_half + (sg - 4u) * 32u + j * 8u, 128ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = (i << 5u) + lane;
            O_part[o_base + 128u + d] = o_half[sg * 128u + d];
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
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = (i << 5u) + lane;
            const float sig_g = DENSE ? float(q4_sigmoid_bf16(Gate[g_base + d])) : q4_sigmoid_fast(float(Gate[g_base + d]));
            Out[q_base + d] = bfloat(o_half[sg * 128u + d] * inv_l) * bfloat(sig_g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 4u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(o_frag[j], o_half + (sg - 4u) * 32u + j * 8u, 128ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = (i << 5u) + lane;
            const float sig_g = DENSE ? float(q4_sigmoid_bf16(Gate[g_base + 128u + d])) : q4_sigmoid_fast(float(Gate[g_base + 128u + d]));
            Out[q_base + 128u + d] = bfloat(o_half[sg * 128u + d] * inv_l) * bfloat(sig_g);
        }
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
    threadgroup half  sg_buf[8][8][32];
    threadgroup half  p_sh[8][72];
    threadgroup float a_diag[8][8];
    threadgroup uint  src_t_sh[64];
    threadgroup uint  rescale_sh[8];
    qsa_sdpa_mma64_impl<false, true, KB, VB>(
        Q,
        multi ? qsa_pick4(b, K_w0, K_w1, K_w2, K_w3) : K_w0,
        multi ? qsa_pick4(b, K_s0, K_s1, K_s2, K_s3) : K_s0,
        multi ? qsa_pick4(b, K_b0, K_b1, K_b2, K_b3) : K_b0,
        multi ? qsa_pick4(b, V_w0, V_w1, V_w2, V_w3) : V_w0,
        multi ? qsa_pick4(b, V_s0, V_s1, V_s2, V_s3) : V_s0,
        multi ? qsa_pick4(b, V_b0, V_b1, V_b2, V_b3) : V_b0,
        nullptr, nullptr, idx, row_lens,
        nullptr, nullptr, O_part, M_part, L_part,
        p, b * p.seq_len, p.seq_len, p.past_len, cap,
        q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh,
        tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy
    );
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
    threadgroup half  sg_buf[8][8][32];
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
//     Each row `l` attends causally to keys 0 .. (past_len + l) without idx/row_lens.
//     Dispatch: threadgroups = (n_splits, (fused2 ? hkv : seq_len * hkv), batch), TG = (256, 1, 1)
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

    threadgroup half  q_sh[8][256];
    threadgroup half  sg_buf[8][8][32];
    threadgroup half  p_sh[8][136];
    threadgroup float a_diag[8][8];
    threadgroup uint  src_t_sh[1];
    threadgroup uint  rescale_sh[8];
    qsa_sdpa_mma64_impl<true, true, KB, VB>(
        Q,
        multi ? qsa_pick4(b, K_w0, K_w1, K_w2, K_w3) : K_w0,
        multi ? qsa_pick4(b, K_s0, K_s1, K_s2, K_s3) : K_s0,
        multi ? qsa_pick4(b, K_b0, K_b1, K_b2, K_b3) : K_b0,
        multi ? qsa_pick4(b, V_w0, V_w1, V_w2, V_w3) : V_w0,
        multi ? qsa_pick4(b, V_s0, V_s1, V_s2, V_s3) : V_s0,
        multi ? qsa_pick4(b, V_b0, V_b1, V_b2, V_b3) : V_b0,
        nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, O_part, M_part, L_part,
        p, b * seq_l, seq_l, past, cap,
        q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh,
        tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy
    );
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
    const device bfloat* K = multi ? qsa_pick4(b, K0, K1, K2, K3) : K0;
    const device bfloat* V = multi ? qsa_pick4(b, V0, V1, V2, V3) : V0;

    // MLX vector attention below 1024 keys uses 32 interleaved chains.
    // Coalesced 64-bit loads + fused 2-row (L=2) KV reuse keep 0-ULP parity at 2x less traffic.
    if (tg_cnt.x == 32u) {
        #pragma clang fp reassociate(off)
        constexpr uint D = Q4_QSA_D;
        const uint sp = tg_pos.x;
        const uint hkv = p.hkv ? p.hkv : Q4_QSA_HKV;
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
        // Keep chains contiguous for the SIMD reduction in the second pass.
        qsa_st_bf16_chain8(O_part, base0, sp, o0a, o0b);
        if (lane == 0u) {
            M_part[head0 * 32u + sp] = m0;
            L_part[head0 * 32u + sp] = sum0;
        }
        if (fused2) {
            qsa_st_bf16_chain8(O_part, base1, sp, o1a, o1b);
            if (lane == 0u) {
                M_part[head1 * 32u + sp] = m1;
                L_part[head1 * 32u + sp] = sum1;
            }
        }
        return;
    }
    threadgroup half  q_sh[8][256];
    threadgroup half  sg_buf[8][8][32];
    threadgroup half  p_sh[8][136];
    threadgroup float a_diag[8][8];
    threadgroup uint  src_t_sh[1];
    threadgroup uint  rescale_sh[8];
    qsa_sdpa_mma64_impl<true, true, 16u, 16u>(
        Q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, K, V, nullptr, nullptr,
        nullptr, nullptr, O_part, M_part, L_part,
        p, b * seq_l, seq_l, past, cap,
        q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh,
        tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy
    );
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
    threadgroup half  sg_buf[8][8][32];
    threadgroup half  p_sh[8][72];
    threadgroup float a_diag[8][8];
    threadgroup uint  src_t_sh[64];
    threadgroup uint  rescale_sh[8];
    qsa_sdpa_mma64_impl<false, false, KB, VB>(
        Q, K_w, K_s, K_b, V_w, V_s, V_b, nullptr, nullptr, idx, row_lens,
        Gate, Out, nullptr, nullptr, nullptr,
        p, 0u, p.seq_len, p.past_len, p.kv_capacity,
        q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh,
        tid2.x, sg, lane, tg_pos, uint2(1u, 1u)
    );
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
    threadgroup half  sg_buf[8][8][32];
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
//
//    Buffers:
//      [0] O_part : [B*L, HQ, n_splits, 256] fp32
//      [1] M_part : [B*L, HQ, n_splits] fp32
//      [2] L_part : [B*L, HQ, n_splits] fp32
//      [3] Gate   : [B*L, HQ, 256] bf16 (or interleaved q_proj [B*L, HQ, 2, 256] if flags & 0x10)
//      [4] Out    : [B*L, HQ, 256] bf16
//      [5] params : constant QsaParams (seq_len=B*L, hq=16, n_splits=n_sp)
//    Dispatch:
//      threadgroups          = (1, B * L * hq, 1)
//      threadsPerThreadgroup = (256, 1, 1)
// ----------------------------------------------------------------------------

kernel void qwen4_qsa_fused_sdpa_p2_gated(
    const device float*  O_part [[buffer(0)]],
    const device float*  M_part [[buffer(1)]],
    const device float*  L_part [[buffer(2)]],
    const device bfloat* Gate   [[buffer(3)]],
    device bfloat*       Out    [[buffer(4)]],
    constant QsaParams&  p      [[buffer(5)]],
    uint2                d2     [[thread_position_in_threadgroup]],
    uint2                tg_pos [[threadgroup_position_in_grid]]
) {
    #pragma clang fp contract(off)
    const uint d    = d2.x;
    constexpr uint D = Q4_QSA_D; // 256
    const uint hq   = (p.hq > 0u) ? p.hq : Q4_QSA_HQ;
    const uint lhq  = tg_pos.y;
    const uint n_sp = p.n_splits;
    if (lhq >= p.seq_len * hq || d >= D) return;

    // The 32-chain BF16 path stores O_part as [head, dim, chain].
    if (p.kv_mode == Q4_KV_MODE_BF16 && n_sp == 32u) {
        const uint lane = d & 31u;
        const uint sg = d >> 5u;
        const uint ml = lhq * 32u + lane;
        const float m = M_part[ml];
        const float weight = fast::exp(m - simd_max(m));
        const float sum = simd_sum(L_part[ml] * weight);
        const uint gate_base = (p.flags & QSA_FLAG_Q_INTERLEAVED_GATE)
            ? (2u * lhq + 1u) * D : lhq * D;
        for (uint j = 0u; j < 32u; ++j) {
            const uint col = sg * 32u + j;
            const uint out = lhq * D + col;
            const float value = precise::divide(simd_sum(O_part[out * 32u + lane] * weight), sum);
            if (lane == 0u) {
                Out[out] = bfloat(value) * q4_sigmoid_bf16(Gate[gate_base + col]);
            }
        }
        return;
    }

    const size_t ml_base = size_t(lhq) * n_sp;
    float m_max = -INFINITY;
    for (uint s = 0u; s < n_sp; ++s) {
        m_max = max(m_max, M_part[ml_base + s]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        const float ls = L_part[ml_base + s];
        if (ls > 0.0f) {
            const float w = metal::fast::exp2(M_part[ml_base + s] - m_max);
            l_tot = fma(ls, w, l_tot);
            o_tot = fma(O_part[(ml_base + s) * D + d], w, o_tot);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? precise::divide(1.0f, l_tot) : 0.0f;
    const size_t out_idx = size_t(lhq) * D + d;
    const size_t gate_idx = (p.flags & QSA_FLAG_Q_INTERLEAVED_GATE)
        ? (size_t(lhq) * (2ul * D) + D + d)
        : out_idx;
    // Decode and two-token verification share the same gate rounding (also when batched B*L > 2).
    const bool fast_gate = (p.seq_len > 2u) && !(p.flags & QSA_FLAG_DECODE_GATE);
    const float sig_g = fast_gate ? q4_sigmoid_fast(float(Gate[gate_idx]))
        : p.kv_mode == 0u ? float(q4_sigmoid_bf16(Gate[gate_idx]))
        : precise::divide(1.0f, 1.0f + fast::exp(-float(Gate[gate_idx])));
    Out[out_idx] = bfloat(o_tot * inv_l) * bfloat(sig_g);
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
    threadgroup half  sg_buf[8][8][32];
    threadgroup half  p_sh[8][512];
    threadgroup float (*a_diag)[8] = reinterpret_cast<threadgroup float (*)[8]>(&p_sh[0][64]);
    threadgroup uint* rescale_sh   = reinterpret_cast<threadgroup uint*>(&p_sh[0][192]);
    qsa_sdpa_mma64_impl<true, false, KB, VB>(
        Q, K_w, K_s, K_b, V_w, V_s, V_b, nullptr, nullptr, nullptr, nullptr,
        Gate, Out, nullptr, nullptr, nullptr,
        p, 0u, p.seq_len, p.past_len, p.kv_capacity,
        q_sh, sg_buf, p_sh, a_diag, nullptr, rescale_sh,
        tid2.x, sg, lane, tg_pos, uint2(1u, 1u)
    );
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
    threadgroup half  sg_buf[8][8][32];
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
