#include "common.h"
#include <metal_atomic>
#include <metal_simdgroup>

// Qwen4-35B-A3B Standalone Metal 4 (Apple7) QSA Attention, RingTail Indexer, Quest-RoPE,
// Online Affine/TQ4 KV Quantization, 2-Pass fast_bin Top-512, Union-Block 4-Token SRAM
// Verify SDPA, and Dense/Direct/Sparse MMA64 SDPA.
// All internal helpers/constants use `qsa_`/`QSA_`; uniform threadgroup_barrier only.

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
constant constexpr uint QSA_FLAG_CASCADE_PREFIX     = 0x8000u;
constant constexpr uint QSA_FLAG_SPLIT_OFFSET       = 0x10000u;
constant constexpr uint QSA_FLAG_SPARSE_PFX_ONLY    = 0x20000u;
constant constexpr uint QSA_FLAG_SPARSE_SFX_ONLY    = 0x40000u;
constant constexpr uint QSA_FLAG_UNION_VERIFY_BLOCKS = 0x80000u;
constant constexpr uint QSA_FLAG_SPARSE_UNION4       = 0x100000u;
constant constexpr uint QSA_FLAG_PREP_FUSE_KV        = 0x400000u;
constant constexpr uint QSA_POOL_FLAG_BUILD_PAGE_BOUNDS = 0x100u;
constant constexpr uint QSA_QUEST_PAGE_BLOCKS       = 16u;
constant constexpr uint QSA_QUEST_PAGE_ELEMS        = 288u;
constant constexpr uint QSA_KV_MODE_Q8              = 8u;
constant constexpr uint QSA_KV_MODE_TQ4             = 44u;
constant constexpr ulong QSA_TQ4_RADEMACHER         = 0xD2A9634E5C1B8735ul;

// Exact 16-level symmetric Lloyd-Max N(0,1) centroids packed as a 1 KiB constant-cache byte->half2 LUT.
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

constant float QSA_TQ4_CENT[16] = {
    -2.73259f, -2.06902f, -1.61805f, -1.25623f,
    -0.94234f, -0.65676f, -0.38805f, -0.12840f,
     0.12840f,  0.38805f,  0.65676f,  0.94234f,
     1.25623f,  1.61805f,  2.06902f,  2.73259f
};

// FP32 inverse-frequency table matching MLX's M1 pow/reciprocal rounding for rot_dim=64, theta=1e7.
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

struct alignas(16) QsaBatchMeta {
    uint32_t batch; uint32_t seq_len; uint32_t past_lens[4]; uint32_t kv_caps[4]; uint32_t _pad0; uint32_t _pad1;
};
static_assert(sizeof(QsaBatchMeta) == 48u, "QsaBatchMeta must be 48 bytes");

struct alignas(16) QsaPoolIdxKParams {
    uint32_t num_new_blocks; uint32_t dst_block_start; uint32_t raw_start_idx; uint32_t raw_capacity;
    uint32_t compress_ratio; uint32_t idx_head_dim; uint32_t rot_dim; uint32_t flags;
    float rms_eps; float rope_theta; uint32_t _pad0; uint32_t _pad1;
};
static_assert(sizeof(QsaPoolIdxKParams) == 48u, "QsaPoolIdxKParams must be 48 bytes");

struct alignas(16) QsaPoolBatchMeta {
    uint32_t num_new[4]; uint32_t dst_start[4]; uint32_t raw_start[4]; uint32_t raw_cap[4];
};
static_assert(sizeof(QsaPoolBatchMeta) == 64u, "QsaPoolBatchMeta must be 64 bytes");

// ============================================================================
// Internal Helpers: RoPE, FWHT-64 / TQ4, SWAR Q4/Q8 Unpackers, Score Keys
// ============================================================================

static inline float qsa_inv_freq(uint freq_idx, uint rot_dim, float rope_theta) {
    return (rot_dim == 64u && rope_theta == 1e7f)
        ? QSA_INV_FREQ_64_1E7[freq_idx]
        : (1.0f / metal::precise::pow(rope_theta, float(2u * freq_idx) / float(rot_dim)));
}

static inline half4 qsa_ld_bf16x4_h(const device bfloat* p) { return half4(q4_ld_bf16x4(p)); }
template <bool DENSE> static inline half4 qsa_tile_kv(float4 v) {
#pragma clang fp contract(off)
    return DENSE ? half4(bfloat4(v)) : half4(v);
}
template <typename T> static inline T qsa_pick4(uint b, T a0, T a1, T a2, T a3) { return (b == 0u) ? a0 : (b == 1u) ? a1 : (b == 2u) ? a2 : a3; }
static inline uint qsa_order_key(float score) { return metal::isnan(score) ? 0xFFFFFFFFu : as_type<uint>(score); }
static inline float qsa_relu_nan(float v) { return metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f); }

#define QSA_P4(M, A, B, C, D) ((M) ? qsa_pick4(b, A, B, C, D) : (A))
#define QSA_KV_PAIR(N, B0, B1, B2, B3, B4, B5) \
    const device uint* K_w##N [[buffer(B0)]], const device bfloat* K_s##N [[buffer(B1)]], const device bfloat* K_b##N [[buffer(B2)]], \
    const device uint* V_w##N [[buffer(B3)]], const device bfloat* V_s##N [[buffer(B4)]], const device bfloat* V_b##N [[buffer(B5)]]
#define QSA_KV_PAIR_T const device uint*, const device bfloat*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*

struct QsaKvPtrs {
    const device uint* kw; const device bfloat* ks; const device bfloat* kb;
    const device uint* vw; const device bfloat* vs; const device bfloat* vb;
    const device bfloat* k_bf; const device bfloat* v_bf;
};

static inline void qsa_unpack_q4_swar(uint word, thread float4& lo_f, thread float4& hi_f) {
    half4 q0, q1;
    q4_q4_unpack8_swar(word, q0, q1);
    lo_f = float4(q0);
    hi_f = float4(q1);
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

static inline void qsa_fwht64(thread float& a, thread float& b, uint lane) {
    const float t0 = a + b, t1 = a - b;
    a = t0; b = t1;
    #pragma unroll
    for (uint bit = 1u; bit <= 16u; bit <<= 1u) {
        const float pa = simd_shuffle_xor(a, bit), pb = simd_shuffle_xor(b, bit);
        const bool hi = (lane & bit) != 0u;
        a = hi ? (pa - a) : (a + pa);
        b = hi ? (pb - b) : (b + pb);
    }
    a *= 0.125f; b *= 0.125f;
}

static inline void qsa_tq4_rademacher(thread float& a, thread float& b, uint lane) {
    const uint idx = lane * 2u;
    if (((QSA_TQ4_RADEMACHER >> idx) & 1ul) != 0ul) a = -a;
    if (((QSA_TQ4_RADEMACHER >> (idx + 1u)) & 1ul) != 0ul) b = -b;
}
static inline void qsa_tq4_fwd64(thread float& a, thread float& b, uint lane) { qsa_tq4_rademacher(a, b, lane); qsa_fwht64(a, b, lane); }
static inline void qsa_tq4_inv64(thread float& a, thread float& b, uint lane) { qsa_fwht64(a, b, lane); qsa_tq4_rademacher(a, b, lane); }

static inline uint qsa_tq4_quantize_scalar(float z) {
    const float az = metal::abs(z);
    const uint mag = (az < 1.09929f)
        ? ((az < 0.52241f) ? ((az < 0.25823f) ? 0u : 1u) : ((az < 0.79955f) ? 2u : 3u))
        : ((az < 1.84354f) ? ((az < 1.43714f) ? 4u : 5u) : ((az < 2.40081f) ? 6u : 7u));
    return (z >= 0.0f) ? (8u + mag) : (7u - mag);
}

static inline float4 qsa_unpack_tq4_half_f(uint word, uint hi, float sc) {
    const uint h16 = word >> (hi << 4u);
    return float4(half4(QSA_TQ4_PAIR_H[h16 & 0xFFu], QSA_TQ4_PAIR_H[(h16 >> 8u) & 0xFFu])) * sc;
}

template <bool DENSE>
static inline void qsa_unpack_tq4_h(uint word, float sc, threadgroup half* dst) {
    const float4 lo_f = float4(half4(QSA_TQ4_PAIR_H[word & 0xFFu], QSA_TQ4_PAIR_H[(word >> 8u) & 0xFFu])) * sc;
    const float4 hi_f = float4(half4(QSA_TQ4_PAIR_H[(word >> 16u) & 0xFFu], QSA_TQ4_PAIR_H[word >> 24u])) * sc;
    *reinterpret_cast<threadgroup half4*>(dst)      = qsa_tile_kv<DENSE>(clamp(lo_f, -65504.0f, 65504.0f));
    *reinterpret_cast<threadgroup half4*>(dst + 4u) = qsa_tile_kv<DENSE>(clamp(hi_f, -65504.0f, 65504.0f));
}

template <uint BITS, bool IS_TQ4 = false>
static inline void qsa_load_tile8x16_f(
    const device uint* words, const device bfloat* bf, size_t h_base_tok, uint t_base,
    uint t_cnt, uint dk, uint lane, float sc, float bi, threadgroup float (*dst)[16]
) {
    const uint u = lane >> 2u, c = (lane & 3u) << 2u;
    const bool ok = (u < t_cnt);
    float4 val = float4(0.0f);
    if (ok) {
        const size_t tok = h_base_tok + t_base + u;
        if (BITS == 16u) {
            val = q4_ld_bf16x4(bf + tok * Q4_QSA_D + dk + c);
        } else if (BITS == 8u) {
            val = fma(q4_q8_unpack_swar(words[tok * 64ul + (dk >> 2u) + (lane & 3u)]), sc, bi);
        } else {
            const uint word = words[tok * 32ul + (dk >> 3u) + ((lane >> 1u) & 1u)];
            val = IS_TQ4 ? qsa_unpack_tq4_half_f(word, lane & 1u, sc)
                         : fma(qsa_unpack_q4_half_swar(word, lane & 1u), sc, bi);
        }
    }
    *reinterpret_cast<threadgroup float4*>(&dst[u][c]) = val;
}

template <bool USE_FMA>
static inline void qsa_apply_mrope(
    const threadgroup bfloat* normed, device bfloat* out_ptr,
    float pos, uint dim, uint rot_dim, float theta, uint lid, uint stride
) {
    const uint half_dim = rot_dim >> 1u, total_slots = half_dim + (dim - rot_dim);
    for (uint slot = lid; slot < total_slots; slot += stride) {
        if (slot >= half_dim) {
            const uint pass_d = rot_dim + (slot - half_dim);
            out_ptr[pass_d] = normed[pass_d];
        } else {
            #pragma clang fp contract(off)
            const uint d0 = slot, d1 = slot + half_dim;
            const float angle = pos * qsa_inv_freq(slot, rot_dim, theta);
            const float c = metal::cos(angle), s = metal::sin(angle);
            const float xv = float(normed[d0]), xp = float(normed[d1]);
            out_ptr[d0] = bfloat(USE_FMA ? fma(xv, c, -xp * s) : (xv * c - xp * s));
            out_ptr[d1] = bfloat(USE_FMA ? fma(xp, c,  xv * s) : (xp * c + xv * s));
        }
    }
}

static inline void qsa_store_q4_packed(device uint* dst_w, size_t tok_slot, uint sg, uint lane, uint q0, uint q1) {
    const uint p0 = q0 | (q1 << 4u);
    const uint p1 = simd_shuffle_down(p0, 1u), p2 = simd_shuffle_down(p0, 2u), p3 = simd_shuffle_down(p0, 3u);
    if ((lane & 3u) == 0u) dst_w[tok_slot * 32ul + size_t(sg) * 8ul + (lane >> 2u)] = p0 | (p1 << 8u) | (p2 << 16u) | (p3 << 24u);
}

template <uint BITS, bool IS_TQ4 = false>
static inline void qsa_kv_quantize_g64_vals(
    float x0, float x1, device uint* dst_w, device bfloat* dst_s, device bfloat* dst_b,
    size_t tok_slot, uint g, uint lane
) {
    if (IS_TQ4) {
        x0 = ((as_type<uint>(x0) & 0x7f800000u) == 0x7f800000u) ? 0.0f : x0;
        x1 = ((as_type<uint>(x1) & 0x7f800000u) == 0x7f800000u) ? 0.0f : x1;
        qsa_tq4_fwd64(x0, x1, lane);
        const float max_a = simd_max(max(metal::abs(x0), metal::abs(x1)));
        if (max_a <= 1e-30f) {
            qsa_store_q4_packed(dst_w, tok_slot, g, lane, 8u, 8u);
            if (lane == 0u) dst_s[tok_slot * 4ul + g] = bfloat(0.0f);
            return;
        }
        const bool huge = (max_a > 1e30f);
        const float prescale = huge ? 1.52587890625e-5f : 1.0f;
        const float postscale = huge ? 65536.0f : 1.0f;
        const float max_s = max_a * prescale;
        const float inv_max = precise::divide(1.0f, max_s);
        const float u0 = (x0 * prescale) * inv_max, u1 = (x1 * prescale) * inv_max;
        const float sigma_u = metal::sqrt(simd_sum(fma(u0, u0, u1 * u1)) * 0.015625f);
        const float cands[4] = { sigma_u * 0.88f, sigma_u, 0.36595318f, 0.30769231f };
        float best_score = 0.0f;
        uint best_q0 = 8u, best_q1 = 8u;
        bfloat best_sc_bf = bfloat(0.0f);
        #pragma unroll
        for (uint ci = 0u; ci < 4u; ++ci) {
            const float inv_c = precise::divide(1.0f, max(cands[ci], 1e-6f));
            const uint q0 = qsa_tq4_quantize_scalar(u0 * inv_c);
            const uint q1 = qsa_tq4_quantize_scalar(u1 * inv_c);
            const float c0 = QSA_TQ4_CENT[q0], c1 = QSA_TQ4_CENT[q1];
            const float uc = simd_sum(fma(u0, c0, u1 * c1));
            const float cc = simd_sum(fma(c0, c0, c1 * c1));
            const float sc_opt = (cc > 0.0f) ? ((precise::divide(uc, cc) * max_s) * postscale) : 0.0f;
            const bfloat sc_bf = bfloat(sc_opt);
            const float sc_u = (float(sc_bf) * prescale) * inv_max;
            const float score = sc_u * fma(-sc_u, cc, 2.0f * uc);
            if (ci == 0u || score > best_score) {
                best_score = score; best_q0 = q0; best_q1 = q1; best_sc_bf = sc_bf;
            }
        }
        qsa_store_q4_packed(dst_w, tok_slot, g, lane, best_q0, best_q1);
        if (lane == 0u) dst_s[tok_slot * 4ul + g] = best_sc_bf;
        return;
    }

    constexpr uint N_BINS = (1u << BITS) - 1u;
    const float lo = simd_min(min(x0, x1)), hi = simd_max(max(x0, x1));
    float scale_f = max(precise::divide(hi - lo, float(N_BINS)), 1e-7f);
    const bool side = metal::abs(lo) > metal::abs(hi);
    scale_f = side ? scale_f : -scale_f;
    const float edge = side ? lo : hi, qzero = metal::round(precise::divide(edge, scale_f));
    const bool at_zero = (qzero == 0.0f);
    scale_f = at_zero ? scale_f : precise::divide(edge, qzero);
    const float bias_f = at_zero ? 0.0f : edge;
    const uint q0 = uint(clamp(metal::round(metal::precise::divide(x0 - bias_f, scale_f)), 0.0f, float(N_BINS)));
    const uint q1 = uint(clamp(metal::round(metal::precise::divide(x1 - bias_f, scale_f)), 0.0f, float(N_BINS)));

    if (BITS == 8u) {
        const uint pair = q0 | (q1 << 8u), hi_p = simd_shuffle_down(pair, 1u);
        if ((lane & 1u) == 0u) dst_w[tok_slot * 64ul + size_t(g) * 16ul + (lane >> 1u)] = pair | (hi_p << 16u);
    } else {
        qsa_store_q4_packed(dst_w, tok_slot, g, lane, q0, q1);
    }
    if (lane == 0u) { dst_s[tok_slot * 4ul + g] = bfloat(scale_f); dst_b[tok_slot * 4ul + g] = bfloat(bias_f); }
}

static inline void qsa_kv_quantize_dispatch_vals(
    uint kv_mode, bool is_v, float x0, float x1,
    device uint* dst_w, device bfloat* dst_s, device bfloat* dst_b,
    size_t tok_slot, uint g, uint lane
) {
    if (kv_mode == QSA_KV_MODE_TQ4) {
        qsa_kv_quantize_g64_vals<4u, true>(x0, x1, dst_w, dst_s, dst_b, tok_slot, g, lane);
    } else if (kv_mode == QSA_KV_MODE_Q8 || (!is_v && kv_mode == Q4_KV_MODE_Q84)) {
        qsa_kv_quantize_g64_vals<8u, false>(x0, x1, dst_w, dst_s, dst_b, tok_slot, g, lane);
    } else {
        qsa_kv_quantize_g64_vals<4u, false>(x0, x1, dst_w, dst_s, dst_b, tok_slot, g, lane);
    }
}

// ============================================================================
// 1-3. Q/K & Indexer Prep, Append, RingTail Block Pooling, Quest Page Bounds
// ============================================================================

kernel void qwen4_attn_prep_qk(
    const device bfloat* q_raw [[buffer(0)]],  const device bfloat* k_raw [[buffer(1)]],
    const device bfloat* q_norm_w [[buffer(2)]], const device bfloat* k_norm_w [[buffer(3)]],
    const device int* pos_ids [[buffer(4)]],   device bfloat* q_out [[buffer(5)]],
    device bfloat* k_out [[buffer(6)]],        constant QsaParams& p [[buffer(7)]],
    const device bfloat* idx_qk [[buffer(8)]],
    device bfloat* raw_k0 [[buffer(9)]],  device int* raw_p0 [[buffer(10)]],
    device bfloat* raw_k1 [[buffer(11)]], device int* raw_p1 [[buffer(12)]],
    device bfloat* raw_k2 [[buffer(13)]], device int* raw_p2 [[buffer(14)]],
    device bfloat* raw_k3 [[buffer(15)]], device int* raw_p3 [[buffer(16)]],
    constant QsaBatchMeta& bm [[buffer(17)]],
    const device bfloat* idx_q_norm_w [[buffer(18)]], device bfloat* iq_out [[buffer(19)]],
    device bfloat* kv_v_b0 [[buffer(20)]],
    device uint*   kv_k_w1 [[buffer(21)]], device bfloat* kv_k_s1 [[buffer(22)]], device bfloat* kv_k_b1 [[buffer(23)]],
    device uint*   kv_v_w1 [[buffer(24)]], device bfloat* kv_v_s1 [[buffer(25)]], device bfloat* kv_v_b1 [[buffer(26)]],
    constant QsaBatchMeta& kv_bm [[buffer(27)]],
    uint2 lid2 [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    constexpr uint D = Q4_QSA_D, D_IDX = Q4_QSA_IDX_D;
    const uint lid = lid2.x, h = tg_pos.x, t = tg_pos.y;
    const uint hq = p.hq ? p.hq : Q4_QSA_HQ, hkv = p.hkv ? p.hkv : Q4_QSA_HKV;
    const uint idx_hq = p.idx_hq ? p.idx_hq : Q4_QSA_IDX_HQ, rot_dim = p.rot_dim ? p.rot_dim : Q4_QSA_ROT;
    const float eps = (p.rms_eps > 0.0f) ? p.rms_eps : Q4_RMS_EPS;
    const float theta = (p.rope_theta > 0.0f) ? p.rope_theta : 1e7f;
    const float w_off = (p.flags & QSA_FLAG_NORM_ONES_CENTERED) ? 0.0f : 1.0f;
    const bool fuse_app = (p.flags & QSA_FLAG_FUSE_APPEND_IDX_K) != 0u;
    const bool fuse_iq  = (p.flags & QSA_FLAG_FUSE_PREP_IDX_Q) != 0u;
    const bool fuse_kv  = (p.flags & QSA_FLAG_PREP_FUSE_KV) != 0u;
    const uint iq_start = hq + hkv + (fuse_app ? 1u : 0u);
    const uint v_start  = iq_start + (fuse_iq ? idx_hq : 0u);
    if (t >= p.seq_len || h >= v_start + (fuse_kv ? hkv : 0u)) return;

    if (fuse_kv && h >= v_start) {
        // Fused V quantization directly from v_raw (reuses buffer(18) = idx_q_norm_w as v_raw;
        // buffers 16,19,20 = v_w0,v_s0,v_b0; buffers 24,25,26 = v_w1,v_s1,v_b1).
        const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
        const uint seq_l = multi ? kv_bm.seq_len : p.seq_len;
        const uint b = multi ? (t / seq_l) : 0u, dst_l = multi ? (t % seq_l) : t;
        if (multi && b >= kv_bm.batch) return;
        const uint h_kv = h - v_start;
        const uint past = kv_bm.past_lens[b], cap = kv_bm.kv_caps[b];
        const size_t tok_slot = size_t(h_kv) * cap + size_t(past + dst_l);
        const device bfloat* v_src = idx_q_norm_w + (size_t(t) * hkv + h_kv) * D;
        device uint*   vw = (b == 0u) ? reinterpret_cast<device uint*>(raw_p3) : kv_v_w1;
        device bfloat* vs = (b == 0u) ? iq_out : kv_v_s1;
        device bfloat* vb = (b == 0u) ? kv_v_b0 : kv_v_b1;
        #pragma unroll
        for (uint iter = 0u; iter < 2u; ++iter) {
            const uint g = sg + iter * 2u;
            const vec<bfloat, 2> x01 = *reinterpret_cast<const device vec<bfloat, 2>*>(v_src + size_t(g) * 64ul + lane * 2u);
            qsa_kv_quantize_dispatch_vals(p.kv_mode, true, float(x01.x), float(x01.y), vw, vs, vb, tok_slot, g, lane);
        }
        return;
    }

    if (fuse_app && h == hq + hkv) {
        const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
        const uint seq_l = multi ? bm.seq_len : p.seq_len;
        const uint b = multi ? (t / seq_l) : 0u, l = multi ? (t % seq_l) : t;
        if (multi && b >= bm.batch) return;
        const uint past = multi ? bm.past_lens[b] : p.past_len, cap = multi ? bm.kv_caps[b] : p.kv_capacity;
        uint dst_slot = past + l;
        if (cap > 0u) dst_slot %= cap;
        const size_t src_row = ((p.flags & QSA_FLAG_IDX_PACKED_QK)
            ? (size_t(t) * (idx_hq + 1u) + idx_hq) : size_t(t)) * D_IDX;
        device bfloat* rk = multi ? qsa_pick4(b, raw_k0, raw_k1, raw_k2, raw_k3) : raw_k0;
        device int*    rp = multi ? qsa_pick4(b, raw_p0, raw_p1, raw_p2, raw_p3) : raw_p0;
        if (lid < 32u) {
            *reinterpret_cast<device ushort4*>(rk + size_t(dst_slot) * D_IDX + lid * 4u) =
                *reinterpret_cast<const device ushort4*>(idx_qk + src_row + lid * 4u);
        }
        if (lid == 0u) rp[dst_slot] = pos_ids[t];
        return;
    }

    threadgroup float local_sums[2];
    threadgroup bfloat normed[D];
    if (fuse_iq && h >= iq_start) {
        const uint iq_h = h - iq_start;
        const uint in_heads = (p.flags & QSA_FLAG_IDX_PACKED_QK) ? (idx_hq + 1u) : idx_hq;
        const device bfloat* xp = idx_qk + (size_t(t) * in_heads + iq_h) * D_IDX;
        const uint d0 = lid * 2u;
        const float x0 = float(xp[d0]), x1 = float(xp[d0 + 1u]);
        const float ssum = simd_sum(x0 * x0 + x1 * x1);
        if (lane == 0u) local_sums[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = metal::precise::rsqrt((local_sums[0] + local_sums[1]) / float(D_IDX) + eps);
        normed[d0]      = bfloat((float(idx_q_norm_w[d0])      + w_off) * (x0 * inv_rms));
        normed[d0 + 1u] = bfloat((float(idx_q_norm_w[d0 + 1u]) + w_off) * (x1 * inv_rms));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_apply_mrope<false>(normed, iq_out + (size_t(t) * idx_hq + iq_h) * D_IDX, float(pos_ids[t]), D_IDX, rot_dim, theta, lid, 64u);
        return;
    }

    const bool is_q = (h < hq);
    const uint q_str = (p.flags & QSA_FLAG_Q_INTERLEAVED_GATE) ? (2u * D) : D;
    const device bfloat* x_ptr = is_q ? (q_raw + (size_t(t) * hq + h) * q_str)
                                      : (k_raw + (size_t(t) * hkv + (h - hq)) * D);
    const uint base_d = lid * 4u;
    const float4 tx = q4_ld_bf16x4(x_ptr + base_d);
    const float ssum = simd_sum(((tx.x * tx.x + tx.y * tx.y) + tx.z * tx.z) + tx.w * tx.w);
    if (lane == 0u) local_sums[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = metal::precise::rsqrt((local_sums[0] + local_sums[1]) / float(D) + eps);
    *reinterpret_cast<threadgroup bfloat4*>(&normed[base_d]) = bfloat4((q4_ld_bf16x4((is_q ? q_norm_w : k_norm_w) + base_d) + w_off) * (tx * inv_rms));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!is_q && fuse_kv) {
        // In-place mRoPE on normed[0..rot_dim) in SRAM, then quantize K directly to KV cache (0 k_out DRAM traffic!).
        const uint half_dim = rot_dim >> 1u;
        const float pos = float(pos_ids[t]);
        for (uint slot = lid; slot < half_dim; slot += 64u) {
            #pragma clang fp contract(off)
            const uint d0 = slot, d1 = slot + half_dim;
            const float angle = pos * qsa_inv_freq(slot, rot_dim, theta);
            const float c = metal::cos(angle), s = metal::sin(angle);
            const float xv = float(normed[d0]), xp = float(normed[d1]);
            normed[d0] = bfloat(fma(xv, c, -xp * s));
            normed[d1] = bfloat(fma(xp, c,  xv * s));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
        const uint seq_l = multi ? kv_bm.seq_len : p.seq_len;
        const uint b = multi ? (t / seq_l) : 0u, dst_l = multi ? (t % seq_l) : t;
        if (multi && b >= kv_bm.batch) return;
        const uint h_kv = h - hq;
        const uint past = kv_bm.past_lens[b], cap = kv_bm.kv_caps[b];
        const size_t tok_slot = size_t(h_kv) * cap + size_t(past + dst_l);
        device uint*   kw = (b == 0u) ? reinterpret_cast<device uint*>(raw_p2) : kv_k_w1;
        device bfloat* ks = (b == 0u) ? raw_k2 : kv_k_s1;
        device bfloat* kb = (b == 0u) ? raw_k3 : kv_k_b1;
        #pragma unroll
        for (uint iter = 0u; iter < 2u; ++iter) {
            const uint g = sg + iter * 2u;
            const uint off = g * 64u + lane * 2u;
            qsa_kv_quantize_dispatch_vals(p.kv_mode, false, float(normed[off]), float(normed[off + 1u]), kw, ks, kb, tok_slot, g, lane);
        }
        return;
    }
    qsa_apply_mrope<true>(normed, is_q ? (q_out + (size_t(t) * hq + h) * D) : (k_out + (size_t(t) * hkv + (h - hq)) * D),
        float(pos_ids[t]), D, rot_dim, theta, lid, 64u);
}

static inline void qsa_norm_mrope_128(
    const thread float (&tx)[4], float acc, const device bfloat* norm_w,
    threadgroup bfloat* normed, device bfloat* out_ptr, float pos, uint rot_dim, float eps, float theta, float w_off, uint lane
) {
    constexpr uint D_IDX = Q4_QSA_IDX_D;
    const float inv_rms = metal::precise::rsqrt(simd_sum(acc) / float(D_IDX) + eps);
    const uint base_d = lane * 4u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) normed[base_d + i] = bfloat((float(norm_w[base_d + i]) + w_off) * (tx[i] * inv_rms));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_apply_mrope<false>(normed, out_ptr, pos, D_IDX, rot_dim, theta, lane, 32u);
}

kernel void qwen4_qsa_prep_idx_q(
    const device bfloat* idx_q_raw [[buffer(0)]], const device bfloat* q_norm_w [[buffer(1)]],
    const device int* pos_ids [[buffer(2)]], device bfloat* iq_out [[buffer(3)]], constant QsaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    constexpr uint D_IDX = Q4_QSA_IDX_D;
    const uint idx_hq = p.idx_hq ? p.idx_hq : Q4_QSA_IDX_HQ, h = tg_pos.x, t = tg_pos.y;
    if (t >= p.seq_len || h >= idx_hq) return;
    const device bfloat* xp = idx_q_raw + (size_t(t) * ((p.flags & QSA_FLAG_IDX_PACKED_QK) ? (idx_hq + 1u) : idx_hq) + h) * D_IDX + lane * 4u;
    float tx[4], acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { tx[i] = float(xp[i]); acc += tx[i] * tx[i]; }
    threadgroup bfloat normed[D_IDX];
    qsa_norm_mrope_128(tx, acc, q_norm_w, normed, iq_out + (size_t(t) * idx_hq + h) * D_IDX, float(pos_ids[t]),
        p.rot_dim ? p.rot_dim : Q4_QSA_ROT, (p.rms_eps > 0.0f) ? p.rms_eps : Q4_RMS_EPS,
        (p.rope_theta > 0.0f) ? p.rope_theta : 1e7f, (p.flags & QSA_FLAG_NORM_ONES_CENTERED) ? 0.0f : 1.0f, lane);
}

kernel void qwen4_qsa_append_idx_k(
    const device bfloat* idx_k_src [[buffer(0)]], const device int* pos_ids [[buffer(1)]],
    device bfloat* raw_k0 [[buffer(2)]], device int* raw_p0 [[buffer(3)]], constant QsaParams& p [[buffer(4)]],
    device bfloat* raw_k1 [[buffer(5)]], device int* raw_p1 [[buffer(6)]], device bfloat* raw_k2 [[buffer(7)]],
    device int* raw_p2 [[buffer(8)]], device bfloat* raw_k3 [[buffer(9)]], device int* raw_p3 [[buffer(10)]],
    constant QsaBatchMeta& bm [[buffer(11)]], uint2 tid2 [[thread_position_in_threadgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    constexpr uint D_IDX = Q4_QSA_IDX_D;
    const bool m = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = m ? tg_pos.y : 0u;
    if (m && b >= bm.batch) return;
    const uint seq_l = m ? bm.seq_len : p.seq_len, gid = tg_pos.x * 256u + tid2.x;
    if (gid >= seq_l * D_IDX) return;
    const uint l = gid / D_IDX, d = gid % D_IDX, src_l = b * seq_l + l, idx_hq = p.idx_hq ? p.idx_hq : Q4_QSA_IDX_HQ;
    const size_t src_off = ((p.flags & QSA_FLAG_IDX_PACKED_QK) ? (size_t(src_l) * (idx_hq + 1u) + idx_hq) : size_t(src_l)) * D_IDX + d;
    const uint cap = m ? bm.kv_caps[b] : p.kv_capacity;
    uint dst_slot = (m ? bm.past_lens[b] : p.past_len) + l;
    if (cap > 0u) dst_slot %= cap;
    QSA_P4(m, raw_k0, raw_k1, raw_k2, raw_k3)[size_t(dst_slot) * D_IDX + d] = idx_k_src[src_off];
    if (d == 0u) QSA_P4(m, raw_p0, raw_p1, raw_p2, raw_p3)[dst_slot] = pos_ids[src_l];
}

static inline bfloat qsa_page_bounds(const device bfloat* kp0, uint b_cnt, uint lane,
    thread float (&mn)[4], thread float (&mx)[4]) {
    constexpr uint D_IDX = Q4_QSA_IDX_D;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { mn[i] = mx[i] = float(kp0[lane + i * 32u]); }
    float rmax2 = fma(mn[0], mn[0], mn[1] * mn[1]);
    for (uint j = 1u; j < b_cnt; ++j) {
        const device bfloat* kp = kp0 + size_t(j) * D_IDX;
        float kv[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) { kv[i] = float(kp[lane + i * 32u]); mn[i] = min(mn[i], kv[i]); mx[i] = max(mx[i], kv[i]); }
        rmax2 = max(rmax2, fma(kv[0], kv[0], kv[1] * kv[1]));
    }
    const uint rbits = as_type<uint>(metal::sqrt(rmax2));
    const ushort rmax_ceil = (rbits == 0u || (rbits & 0x7F800000u) == 0x7F800000u) ? ushort(rbits >> 16u) : ushort((rbits + 0xFFFFu) >> 16u);
    return as_type<bfloat>(rmax_ceil);
}

kernel void qwen4_qsa_pool_idx_k(
    const device bfloat* raw_k0 [[buffer(0)]], const device int* raw_pos0 [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]], device bfloat* pooled0 [[buffer(3)]], constant QsaPoolIdxKParams& p [[buffer(4)]],
    const device bfloat* raw_k1 [[buffer(5)]], const device int* raw_pos1 [[buffer(6)]], device bfloat* pooled1 [[buffer(7)]],
    const device bfloat* raw_k2 [[buffer(8)]], const device int* raw_pos2 [[buffer(9)]], device bfloat* pooled2 [[buffer(10)]],
    const device bfloat* raw_k3 [[buffer(11)]], const device int* raw_pos3 [[buffer(12)]], device bfloat* pooled3 [[buffer(13)]],
    constant QsaPoolBatchMeta& pbm [[buffer(14)]], uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    constexpr uint D_IDX = Q4_QSA_IDX_D;
    const bool m = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = m ? tg_pos.y : 0u, blk_rel = tg_pos.x;
    if (m && b >= p._pad0) return;
    const device bfloat* raw_k = QSA_P4(m, raw_k0, raw_k1, raw_k2, raw_k3);
    device bfloat* pooled = QSA_P4(m, pooled0, pooled1, pooled2, pooled3);
    if (blk_rel >= (m ? pbm.num_new[b] : p.num_new_blocks)) return;
    const uint dst_start = m ? pbm.dst_start[b] : p.dst_block_start, raw_start = m ? pbm.raw_start[b] : p.raw_start_idx;

    if ((p.flags & QSA_POOL_FLAG_BUILD_PAGE_BOUNDS) != 0u) {
        const uint page_blk = p.compress_ratio ? p.compress_ratio : QSA_QUEST_PAGE_BLOCKS;
        const uint pg = dst_start + blk_rel, b_begin = pg * page_blk;
        if (b_begin >= raw_start) return;
        const uint b_cnt = min(page_blk, raw_start - b_begin);
        float mn[4], mx[4];
        const device bfloat* kp0 = raw_k + size_t(b_begin) * D_IDX;
        const bfloat rmax = qsa_page_bounds(kp0, b_cnt, lane, mn, mx);
        device bfloat* dst = pooled + size_t(pg) * QSA_QUEST_PAGE_ELEMS;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) { dst[lane + i * 32u] = bfloat(mn[i]); dst[128u + lane + i * 32u] = bfloat(mx[i]); }
        dst[256u + lane] = rmax;
        return;
    }

    const device int* raw_pos = QSA_P4(m, raw_pos0, raw_pos1, raw_pos2, raw_pos3);
    const uint raw_cap = m ? pbm.raw_cap[b] : p.raw_capacity, ratio = p.compress_ratio ? p.compress_ratio : Q4_QSA_IDX_RATIO;
    const uint blk_raw_start = raw_start + blk_rel * ratio, base_d = lane * 4u;
    const float inv_ratio = 1.0f / float(ratio);
    float tx[4], acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        float s = 0.0f;
        for (uint c = 0u; c < ratio; ++c) { uint rt = blk_raw_start + c; if (raw_cap > 0u) rt %= raw_cap; s += float(raw_k[size_t(rt) * D_IDX + base_d + i]); }
        const float mv = float(bfloat(s * inv_ratio)); tx[i] = mv; acc += mv * mv;
    }
    threadgroup bfloat normed[D_IDX];
    qsa_norm_mrope_128(tx, acc, k_norm_w, normed, pooled + size_t(dst_start + blk_rel) * D_IDX,
        float(raw_pos[(raw_cap > 0u) ? (blk_raw_start % raw_cap) : blk_raw_start]),
        p.rot_dim ? p.rot_dim : Q4_QSA_ROT, (p.rms_eps > 0.0f) ? p.rms_eps : Q4_RMS_EPS,
        (p.rope_theta > 0.0f) ? p.rope_theta : 1e7f, (p.flags & QSA_FLAG_NORM_ONES_CENTERED) ? 0.0f : 1.0f, lane);
}

// ============================================================================
// 4. Online Affine G64 (Q8/Q4/Q84), TQ4 (kv_mode=44), and BF16 KV Write
// ============================================================================

template <uint BITS, bool IS_TQ4 = false>
static inline void qsa_kv_quantize_g64_impl(
    const device bfloat* src, device uint* dst_w, device bfloat* dst_s, device bfloat* dst_b,
    uint seq_l, uint src_l, uint dst_l, uint past_len, uint kv_cap, uint hkv, uint h_kv, uint sg, uint lane
) {
    if (dst_l >= seq_l || h_kv >= hkv || sg >= 4u) return;
    const size_t src_base = (size_t(src_l) * hkv + h_kv) * 256ul + size_t(sg) * 64ul;
    const size_t tok_slot = size_t(h_kv) * kv_cap + size_t(past_len + dst_l);
    const vec<bfloat, 2> x01 = *reinterpret_cast<const device vec<bfloat, 2>*>(src + src_base + lane * 2u);
    qsa_kv_quantize_g64_vals<BITS, IS_TQ4>(float(x01.x), float(x01.y), dst_w, dst_s, dst_b, tok_slot, sg, lane);
}

template <uint BITS>
kernel void qwen4_kv_quantize_g64_entry(
    const device bfloat* src [[buffer(0)]],
    device uint* dst_w0 [[buffer(1)]],  device bfloat* dst_s0 [[buffer(2)]],  device bfloat* dst_b0 [[buffer(3)]],
    constant QsaParams& p [[buffer(4)]],
    device uint* dst_w1 [[buffer(5)]],  device bfloat* dst_s1 [[buffer(6)]],  device bfloat* dst_b1 [[buffer(7)]],
    device uint* dst_w2 [[buffer(8)]],  device bfloat* dst_s2 [[buffer(9)]],  device bfloat* dst_b2 [[buffer(10)]],
    device uint* dst_w3 [[buffer(11)]], device bfloat* dst_s3 [[buffer(12)]], device bfloat* dst_b3 [[buffer(13)]],
    constant QsaBatchMeta& bm [[buffer(14)]], const device bfloat* v_src [[buffer(15)]],
    device uint* v_w0 [[buffer(16)]],   device bfloat* v_s0 [[buffer(17)]],   device bfloat* v_b0 [[buffer(18)]],
    device uint* v_w1 [[buffer(19)]],   device bfloat* v_s1 [[buffer(20)]],   device bfloat* v_b1 [[buffer(21)]],
    device uint* v_w2 [[buffer(22)]],   device bfloat* v_s2 [[buffer(23)]],   device bfloat* v_b2 [[buffer(24)]],
    device uint* v_w3 [[buffer(25)]],   device bfloat* v_s3 [[buffer(26)]],   device bfloat* v_b3 [[buffer(27)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tg_pos [[threadgroup_position_in_grid]]
) {
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = multi ? tg_pos.z : 0u;
    if (multi && b >= bm.batch) return;
    const uint seq_l = multi ? bm.seq_len : p.seq_len, hkv = p.hkv ? p.hkv : Q4_QSA_HKV;
    const uint past = multi ? bm.past_lens[b] : p.past_len, cap = multi ? bm.kv_caps[b] : p.kv_capacity;
    const bool is_v = ((p.flags & QSA_FLAG_FUSE_KV) != 0u) && (tg_pos.x >= hkv);
    const uint h_kv = is_v ? (tg_pos.x - hkv) : tg_pos.x, src_l = b * seq_l + tg_pos.y;
    const device bfloat* in_p = is_v ? v_src : src;
    device uint*   dw = is_v ? QSA_P4(multi, v_w0, v_w1, v_w2, v_w3) : QSA_P4(multi, dst_w0, dst_w1, dst_w2, dst_w3);
    device bfloat* ds = is_v ? QSA_P4(multi, v_s0, v_s1, v_s2, v_s3) : QSA_P4(multi, dst_s0, dst_s1, dst_s2, dst_s3);
    device bfloat* db = is_v ? QSA_P4(multi, v_b0, v_b1, v_b2, v_b3) : QSA_P4(multi, dst_b0, dst_b1, dst_b2, dst_b3);
    if (BITS == 4u && p.kv_mode == QSA_KV_MODE_TQ4)      qsa_kv_quantize_g64_impl<4u, true>(in_p, dw, ds, db, seq_l, src_l, tg_pos.y, past, cap, hkv, h_kv, sg, lane);
    else if (is_v && BITS == 8u && p.kv_mode == Q4_KV_MODE_Q84) qsa_kv_quantize_g64_impl<4u, false>(in_p, dw, ds, db, seq_l, src_l, tg_pos.y, past, cap, hkv, h_kv, sg, lane);
    else                                                  qsa_kv_quantize_g64_impl<BITS, false>(in_p, dw, ds, db, seq_l, src_l, tg_pos.y, past, cap, hkv, h_kv, sg, lane);
}
#define QSA_W3 device uint*, device bfloat*, device bfloat*
#define QSA_KV_QUANT(NAME, BITS) template [[host_name(#NAME)]] kernel void qwen4_kv_quantize_g64_entry<BITS>( \
    const device bfloat*, QSA_W3, constant QsaParams&, QSA_W3, QSA_W3, QSA_W3, constant QsaBatchMeta&, const device bfloat*, QSA_W3, QSA_W3, QSA_W3, QSA_W3, uint, uint, uint3);
QSA_KV_QUANT(qwen4_kv_quantize_g64_q8, 8u)
QSA_KV_QUANT(qwen4_kv_quantize_g64_q4, 4u)
#undef QSA_KV_QUANT
#undef QSA_W3

kernel void qwen4_kv_write_bf16(
    const device bfloat* k_in [[buffer(0)]], const device bfloat* v_in [[buffer(1)]],
    device bfloat* k_cache0 [[buffer(2)]], device bfloat* v_cache0 [[buffer(3)]], constant QsaParams& p [[buffer(4)]],
    device bfloat* k_cache1 [[buffer(5)]], device bfloat* v_cache1 [[buffer(6)]],
    device bfloat* k_cache2 [[buffer(7)]], device bfloat* v_cache2 [[buffer(8)]],
    device bfloat* k_cache3 [[buffer(9)]], device bfloat* v_cache3 [[buffer(10)]],
    constant QsaBatchMeta& bm [[buffer(11)]],
    uint3 d2 [[thread_position_in_threadgroup]], uint3 tg_pos [[threadgroup_position_in_grid]]
) {
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = multi ? tg_pos.z : 0u;
    if (multi && b >= bm.batch) return;
    const uint seq_l = multi ? bm.seq_len : p.seq_len, hkv = p.hkv ? p.hkv : Q4_QSA_HKV;
    if (tg_pos.y >= seq_l || tg_pos.x >= hkv || d2.x >= Q4_QSA_D) return;
    const size_t src_i = (size_t(b * seq_l + tg_pos.y) * hkv + tg_pos.x) * 256ul + d2.x;
    const size_t dst_i = (size_t(tg_pos.x) * (multi ? bm.kv_caps[b] : p.kv_capacity) + size_t((multi ? bm.past_lens[b] : p.past_len) + tg_pos.y)) * 256ul + d2.x;
    QSA_P4(multi, k_cache0, k_cache1, k_cache2, k_cache3)[dst_i] = k_in[src_i];
    QSA_P4(multi, v_cache0, v_cache1, v_cache2, v_cache3)[dst_i] = v_in[src_i];
}

// ============================================================================
// 5. Indexer Scorers (small_l, tiled_score_matmul + Quest-RoPE) & 3-Pass Radix
// ============================================================================

kernel void qwen4_qsa_score_small_l(
    const device bfloat* iq [[buffer(0)]], const device bfloat* pk0 [[buffer(1)]],
    device uint* order_keys [[buffer(2)]], constant QsaParams& p [[buffer(3)]],
    const device bfloat* pk1 [[buffer(4)]], const device bfloat* pk2 [[buffer(5)]],
    const device bfloat* pk3 [[buffer(6)]], constant QsaBatchMeta& bm [[buffer(7)]],
    uint2 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    constexpr uint H = Q4_QSA_IDX_HQ, D_IDX = Q4_QSA_IDX_D, MAX_L = 4u;
    const uint tid = tid2.x;
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint seq_b = multi ? tg_pos.y : 0u;
    if (multi && seq_b >= bm.batch) return;
    const uint rows = min(multi ? bm.seq_len : p.seq_len, MAX_L);
    const uint stride_b = p.max_blocks, max_b = multi ? bm.kv_caps[seq_b] : p.max_blocks;
    if (rows == 0u || max_b == 0u) return;
    const float div = (p.idx_divisor > 0.0f) ? p.idx_divisor : 11.313708498984761f;
    const device bfloat* iq_s = iq + size_t(seq_b) * rows * H * D_IDX;
    const device bfloat* pk = multi ? qsa_pick4(seq_b, pk0, pk1, pk2, pk3) : pk0;
    device uint* ok_s = order_keys + size_t(seq_b) * rows * stride_b;

    threadgroup half q_sh[MAX_L * H][D_IDX];
    threadgroup half k_sh[2][8][8][32];

    if (rows <= 2u) {
        threadgroup float (*tq)[D_IDX] = reinterpret_cast<threadgroup float (*)[D_IDX]>(q_sh);
        const uint tot_q4 = (rows * H * D_IDX) >> 2u;
        for (uint i = tid; i < tot_q4; i += 256u) {
            *reinterpret_cast<threadgroup float4*>(&tq[i >> 5u][(i & 31u) << 2u]) = q4_ld_bf16x4(iq_s + size_t(i >> 5u) * D_IDX + ((i & 31u) << 2u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b = tg_pos.x * 256u + tid;
        if (b >= max_b) return;
        const device bfloat* kp = pk + size_t(b) * D_IDX;
        float a[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        for (uint d = 0u; d < D_IDX; d += 4u) {
            const float4 kv = q4_ld_bf16x4(kp + d);
            #pragma unroll
            for (uint h = 0u; h < 4u; ++h) {
                a[0][h] += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[h][d]));
                if (rows == 2u) a[1][h] += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[4u + h][d]));
            }
        }
        for (uint r = 0u; r < rows; ++r) {
            const float tot = qsa_relu_nan(a[r][0]) + qsa_relu_nan(a[r][1]) + qsa_relu_nan(a[r][2]) + qsa_relu_nan(a[r][3]);
            ok_s[size_t(r) * stride_b + b] = qsa_order_key(metal::precise::divide(tot, div));
        }
        return;
    }

    const uint tot_q4 = (rows * H * D_IDX) >> 2u, max_q4 = (MAX_L * H * D_IDX) >> 2u;
    for (uint i = tid; i < max_q4; i += 256u) {
        const uint m = i >> 5u, c4 = (i & 31u) << 2u;
        *reinterpret_cast<threadgroup half4*>(&q_sh[m][c4]) = (i < tot_q4) ? qsa_ld_bf16x4_h(iq_s + size_t(m) * D_IDX + c4) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float (*c_sh)[16][8] = reinterpret_cast<threadgroup float (*)[16][8]>(&k_sh[0][0][0][0]);
    const uint b_sg = tg_pos.x * 256u + sg * 32u, u_base = lane >> 3u, c4 = (lane & 7u) << 2u;
    for (uint chunk = 0u; chunk < 4u; ++chunk) {
        const uint b0 = b_sg + chunk * 8u, b_cnt = (b0 < max_b) ? min(8u, max_b - b0) : 0u;
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint step = 0u; step < 4u; ++step) {
            const uint dk = step * 32u, slot = step & 1u;
            #pragma unroll
            for (uint r2 = 0u; r2 < 2u; ++r2) {
                const uint u = u_base + r2 * 4u;
                *reinterpret_cast<threadgroup half4*>(&k_sh[slot][sg][u][c4]) = (u < b_cnt) ? qsa_ld_bf16x4_h(pk + size_t(b0 + u) * D_IDX + dk + c4) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 kf, qf0, qf1;
                simdgroup_load(kf, &k_sh[slot][sg][0][j * 8u], 32ul, ulong2(0ul, 0ul), true);
                simdgroup_load(qf0, &q_sh[0][dk + j * 8u], D_IDX); simdgroup_multiply_accumulate(acc0, qf0, kf, acc0);
                simdgroup_load(qf1, &q_sh[8][dk + j * 8u], D_IDX); simdgroup_multiply_accumulate(acc1, qf1, kf, acc1);
            }
        }
        simdgroup_store(acc0, &c_sh[sg][0][0], 8ul); simdgroup_store(acc1, &c_sh[sg][8][0], 8ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint r = lane >> 3u, bi = lane & 7u;
        if (r < rows && bi < b_cnt) {
            float total = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < H; ++h) total = qsa_relu_nan(c_sh[sg][r * H + h][bi]) + total;
            ok_s[size_t(r) * stride_b + (b0 + bi)] = qsa_order_key(metal::precise::divide(total, div));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_qsa_tiled_score_matmul(
    const device bfloat* iq [[buffer(0)]], const device bfloat* pk0 [[buffer(1)]],
    device uint* order_keys [[buffer(2)]], constant QsaParams& p [[buffer(3)]],
    const device bfloat* pk1 [[buffer(4)]], const device bfloat* pk2 [[buffer(5)]],
    const device bfloat* pk3 [[buffer(6)]], constant QsaBatchMeta& bm [[buffer(7)]],
    const device int* page_ids [[buffer(8)]],
    const device bfloat* pool0 [[buffer(9)]], const device bfloat* pool1 [[buffer(10)]],
    const device bfloat* pool2 [[buffer(11)]], const device bfloat* pool3 [[buffer(12)]],
    uint2 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    constexpr uint H = Q4_QSA_IDX_HQ, D_IDX = Q4_QSA_IDX_D, TILE_L = 8u, TILE_B = 32u, TILE_K = 16u;
    const uint tid = tid2.x;
    const bool m = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const float div = (p.idx_divisor > 0.0f) ? p.idx_divisor : 11.313708498984761f;
    threadgroup uint tg_mem[1536];

    if ((p.flags & QSA_FLAG_QUEST_SCORE_PAGES) != 0u) {
        const uint b = m ? tg_pos.y : 0u;
        if (m && b >= bm.batch) return;
        const uint row_base = m ? 0u : (tg_pos.y * 4u), total_l = m ? bm.seq_len : p.seq_len;
        if (!m && row_base >= total_l) return;
        const uint tile_rows = m ? min(4u, bm.seq_len) : min(4u, total_l - row_base);
        const uint iq_base_row = m ? (b * bm.seq_len) : row_base, stride_p = p.max_blocks;
        const uint n_pages_seq = m ? ((bm.kv_caps[b] + QSA_QUEST_PAGE_BLOCKS - 1u) / QSA_QUEST_PAGE_BLOCKS) : stride_p;
        const uint page = tg_pos.x * 4u + sg;
        const bool valid_p = (page < n_pages_seq);
        const device bfloat* pb = QSA_P4(m, pk0, pk1, pk2, pk3);
        float mn[4] = {0.0f, 0.0f, 0.0f, 0.0f}, mx[4] = {0.0f, 0.0f, 0.0f, 0.0f}, rmax = 0.0f;
        if (valid_p) {
            const device bfloat* bp = pb + size_t(page) * QSA_QUEST_PAGE_ELEMS;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) { mn[i] = float(bp[lane + i * 32u]); mx[i] = float(bp[128u + lane + i * 32u]); }
            rmax = float(bp[256u + lane]);
        }
        float mid0 = 0.5f * (mn[0] + mx[0]), mid1 = 0.5f * (mn[1] + mx[1]), mid2 = 0.5f * (mn[2] + mx[2]), mid3 = 0.5f * (mn[3] + mx[3]);
        float rad0 = 0.5f * (mx[0] - mn[0]), rad1 = 0.5f * (mx[1] - mn[1]), rad2s = 0.075f * (mx[2] - mn[2]), rad3s = 0.075f * (mx[3] - mn[3]);
        threadgroup half4* q_s = reinterpret_cast<threadgroup half4*>(tg_mem);
        threadgroup float* qr_s = reinterpret_cast<threadgroup float*>(tg_mem + 1024u);
        for (uint idx = tid; idx < tile_rows * H * 32u; idx += 128u) {
            const device bfloat* qp = iq + size_t(iq_base_row * H + (idx >> 5u)) * D_IDX;
            const uint dl = idx & 31u;
            const float f0 = float(qp[dl]), f1 = float(qp[dl + 32u]);
            q_s[idx] = half4(f0, f1, float(qp[dl + 64u]), float(qp[dl + 96u]));
            qr_s[idx] = metal::sqrt(fma(f0, f0, f1 * f1));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!valid_p) return;
        const uint first = page * QSA_QUEST_PAGE_BLOCKS;
        const uint ratio = p.compress_ratio ? p.compress_ratio : Q4_QSA_IDX_RATIO;
        const uint past_b = (m ? bm.past_lens[b] : p.past_len) + row_base;
        uint cur_cnt = QSA_QUEST_PAGE_BLOCKS;
        // Walk backwards so a partial tail page recomputes bounds only when its causal block count shrinks.
        for (uint end = tile_rows; end > 0u; --end) {
            const uint ql = end - 1u;
            const uint visible = (past_b + end) / ratio;
            if (first >= visible) break;
            const uint b_cnt = visible - first;
            if (b_cnt < cur_cnt) {
                const device bfloat* pool = QSA_P4(m, pool0, pool1, pool2, pool3);
                rmax = float(qsa_page_bounds(pool + size_t(first) * D_IDX, b_cnt, lane, mn, mx));
                mid0 = 0.5f * (mn[0] + mx[0]); mid1 = 0.5f * (mn[1] + mx[1]); mid2 = 0.5f * (mn[2] + mx[2]); mid3 = 0.5f * (mn[3] + mx[3]);
                rad0 = 0.5f * (mx[0] - mn[0]); rad1 = 0.5f * (mx[1] - mn[1]); rad2s = 0.075f * (mx[2] - mn[2]); rad3s = 0.075f * (mx[3] - mn[3]);
                cur_cnt = b_cnt;
            }
            float total = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < H; ++h) {
                const uint si = (ql * H + h) * 32u + lane;
                const float4 qf = float4(q_s[si]);
                const float c_r = fma(qf.x, mid0, qf.y * mid1);
                const float u_r = min(fma(metal::abs(qf.x), rad0, fma(metal::abs(qf.y), rad1, c_r)), qr_s[si] * rmax);
                total += qsa_relu_nan(simd_sum(fma(0.15f, u_r - c_r, c_r) + fma(qf.z, mid2, metal::abs(qf.z) * rad2s) + fma(qf.w, mid3, metal::abs(qf.w) * rad3s)));
            }
            if (lane == 0u) order_keys[size_t(iq_base_row + ql) * stride_p + page] = qsa_order_key(metal::precise::divide(total, div));
        }
        return;
    }

    if ((p.flags & QSA_FLAG_QUEST_SCORE_CAND) != 0u) {
        const uint row = tg_pos.y;
        if (row >= (m ? (bm.batch * bm.seq_len) : p.seq_len)) return;
        const uint b = m ? (row / bm.seq_len) : 0u, local_r = m ? (row % bm.seq_len) : row;
        const uint n_blk_row = ((m ? bm.past_lens[b] : p.past_len) + local_r + 1u) / (p.compress_ratio ? p.compress_ratio : Q4_QSA_IDX_RATIO);
        const uint k_pages = p.block_topk ? p.block_topk : 128u, n_cand = p.max_blocks;
        const device bfloat* pk = QSA_P4(m, pk0, pk1, pk2, pk3);
        threadgroup float4* q_s = reinterpret_cast<threadgroup float4*>(tg_mem);
        q_s[tid] = q4_ld_bf16x4(iq + (size_t(row) * H + (tid >> 5u)) * D_IDX + (tid & 31u) * 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c0 = tg_pos.x * 16u + sg * 4u;
        if (c0 >= n_cand) return;
        const int raw_pid = page_ids[size_t(row) * k_pages + (c0 >> 4u)];
        const bool page_ok = (raw_pid >= 0);
        const uint pid = page_ok ? uint(raw_pid) : 0u, in_pg_base = c0 & 15u;
        float4 kv[4]; bool ok[4]; float ts[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint blk = (pid << 4u) | (in_pg_base + j);
            ok[j] = page_ok && (c0 + j < n_cand) && (blk < n_blk_row);
            kv[j] = ok[j] ? q4_ld_bf16x4(pk + size_t(blk) * D_IDX + lane * 4u) : float4(0.0f);
        }
        #pragma unroll
        for (uint h = 0u; h < H; ++h) {
            const float4 qf = q_s[h * 32u + lane];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) ts[j] += qsa_relu_nan(simd_sum(dot(qf, kv[j])));
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) if (c0 + j < n_cand) {
                uint key = 0u;
                if (ok[j]) { const uint rk = qsa_order_key(metal::precise::divide(ts[j], div)); key = (rk == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (rk + 1u); }
                order_keys[size_t(row) * n_cand + c0 + j] = key;
            }
        }
        return;
    }

    const uint rows = p.seq_len, max_b = p.max_blocks, blk_base = tg_pos.x * TILE_B, row_base = tg_pos.y * TILE_L;
    if (blk_base >= max_b || row_base >= rows) return;
    threadgroup half  (*q_sh)[TILE_K] = reinterpret_cast<threadgroup half  (*)[TILE_K]>(tg_mem);
    threadgroup half  (*k_sh)[TILE_K] = reinterpret_cast<threadgroup half  (*)[TILE_K]>(tg_mem + 256u);
    threadgroup float (*c_sh)[TILE_B] = reinterpret_cast<threadgroup float (*)[TILE_B]>(tg_mem + 512u);
    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint nb = 0u; nb < 4u; ++nb) acc[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint load_row = tid >> 2u, load_col = (tid & 3u) << 2u, m_abs = row_base * H + load_row, b_abs = blk_base + load_row;
    const bool m_valid = (m_abs < rows * H), b_valid = (b_abs < max_b);
    for (uint k0 = 0u; k0 < D_IDX; k0 += TILE_K) {
        *reinterpret_cast<threadgroup half4*>(&q_sh[load_row][load_col]) = m_valid ? qsa_ld_bf16x4_h(iq + size_t(m_abs) * D_IDX + k0 + load_col) : half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(&k_sh[load_row][load_col]) = b_valid ? qsa_ld_bf16x4_h(pk0 + size_t(b_abs) * D_IDX + k0 + load_col) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < TILE_K; kk += 8u) {
            simdgroup_half8x8 a_frag; simdgroup_load(a_frag, &q_sh[sg * 8u][kk], TILE_K);
            #pragma unroll
            for (uint nb = 0u; nb < 4u; ++nb) {
                simdgroup_half8x8 b_frag; simdgroup_load(b_frag, &k_sh[nb * 8u][kk], TILE_K, ulong2(0ul, 0ul), true);
                simdgroup_multiply_accumulate(acc[nb], a_frag, b_frag, acc[nb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint nb = 0u; nb < 4u; ++nb) simdgroup_store(acc[nb], &c_sh[sg * 8u][nb * 8u], TILE_B);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b_out = blk_base + lane;
    if (b_out < max_b) {
        #pragma unroll
        for (uint lr = 0u; lr < 2u; ++lr) {
            const uint r_out = row_base + sg * 2u + lr;
            if (r_out < rows) {
                float total = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < H; ++h) total = qsa_relu_nan(c_sh[sg * 8u + lr * H + h][lane]) + total;
                order_keys[size_t(r_out) * max_b + b_out] = qsa_order_key(metal::precise::divide(total, div));
            }
        }
    }
}

// Monotonic 2048-bin bucketizer for non-negative FP32 order keys (qsa_order_key = as_type<uint>(score),
// 128 sub-bins per octave across [2^-7 = 0x3C000000 .. ~508 = 0x43FE0000)).
// Cuts QSA top-K score-array DRAM traffic by 33% (2 passes vs 3) with 0-DRAM SRAM tie-break.
static inline uint qsa_fast_bin(uint ord) {
    if (ord < 0x3C000000u) return 0u;
    if (ord >= 0x43FE0000u) return 2047u;
    return 1u + ((ord - 0x3C000000u) >> 16u);
}

static inline void qsa_emit_topk_idx(
    device int* out_row, uint pos, uint idx_e, uint R, bool is_page_topk, bool is_cand_topk,
    const device int* page_ids, uint row, uint k_pages
) {
    if (is_page_topk) {
        out_row[pos] = int(idx_e);
    } else {
        const uint blk_id = is_cand_topk
            ? ((uint(page_ids[size_t(row) * k_pages + (idx_e >> 4u)]) << 4u) | (idx_e & 15u))
            : idx_e;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < R) out_row[pos * R + r] = int(blk_id * R + r);
        }
    }
}

// Deduplicate top-K blocks across span (2..=16) verify tokens into strictly ascending
// uint2(block_id, tok_mask16) entries via chunked 16-bit SRAM bitmap (BM_WORDS=4096 = 16 KiB SRAM).
static inline void qsa_union_verify_blocks_impl(
    const device int* sel_tokens, device uint2* union_entries, device uint* union_counts,
    constant QsaParams& p, constant QsaBatchMeta& bm,
    threadgroup atomic_uint* ht, threadgroup uint* sg_cnt, threadgroup uint& tg_base_out,
    uint tid, uint lane, uint sg, uint b_idx
) {
    constexpr uint BM_WORDS = 4096u; // 16 KiB SRAM -> 8,192 blocks (32,768 tokens) per chunk
    constexpr uint CHUNK_BLKS = BM_WORDS * 2u;
    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint span = p.seq_len;
    const uint R = p.compress_ratio ? p.compress_ratio : Q4_QSA_IDX_RATIO;
    const uint K = p.block_topk ? p.block_topk : Q4_QSA_IDX_TOPK;
    const uint max_sel = p.max_sel ? p.max_sel : (K * R + R - 1u);
    const uint past = multi ? bm.past_lens[b_idx] : p.past_len;
    const uint max_cb = (past + span) / R;
    const uint max_u = p.max_blocks;

    device uint2* out_entries = union_entries + size_t(b_idx) * max_u;
    if (tid == 0u) tg_base_out = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c_start = 0u; c_start < max_cb; c_start += CHUNK_BLKS) {
        const uint c_len = min(CHUNK_BLKS, max_cb - c_start);
        const uint n_words = (c_len + 1u) >> 1u;
        for (uint i = tid; i < n_words; i += 256u) {
            atomic_store_explicit(&ht[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < span; ++t) {
            const uint complete_blocks = (past + t + 1u) / R;
            const bool use_sparse = (complete_blocks > K);
            const uint n_blks = use_sparse ? K : complete_blocks;
            const device int* tok_row = sel_tokens + size_t(b_idx * span + t) * max_sel;
            const uint bit = 1u << t;
            for (uint bk = tid; bk < n_blks; bk += 256u) {
                const uint blk = use_sparse ? (uint(tok_row[bk * R]) >> 2u) : bk;
                if (blk >= c_start && blk < c_start + c_len) {
                    const uint rel = blk - c_start;
                    atomic_fetch_or_explicit(&ht[rel >> 1u], bit << ((rel & 1u) << 4u), memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint per_t = (n_words + 255u) >> 8u;
        const uint w_beg = tid * per_t;
        const uint w_end = min(w_beg + per_t, n_words);
        uint my_cnt = 0u;
        for (uint w = w_beg; w < w_end; ++w) {
            const uint word = atomic_load_explicit(&ht[w], memory_order_relaxed);
            my_cnt += uint((word & 0xFFFFu) != 0u) + uint((word >> 16u) != 0u);
        }
        const uint sg_sum = simd_sum(my_cnt);
        if (lane == 0u) sg_cnt[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_before = 0u, chunk_tot = 0u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            if (k < sg) sg_before += sg_cnt[k];
            chunk_tot += sg_cnt[k];
        }
        uint pos = tg_base_out + sg_before + simd_prefix_exclusive_sum(my_cnt);
        for (uint w = w_beg; w < w_end; ++w) {
            const uint word = atomic_load_explicit(&ht[w], memory_order_relaxed);
            const uint lo = word & 0xFFFFu;
            const uint hi = word >> 16u;
            if (lo != 0u && pos < max_u) out_entries[pos++] = uint2(c_start + (w << 1u), lo);
            if (hi != 0u && pos < max_u) out_entries[pos++] = uint2(c_start + (w << 1u) + 1u, hi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) tg_base_out = min(tg_base_out + chunk_tot, max_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        union_counts[b_idx] = tg_base_out;
        union_counts[4u + b_idx] = past;
    }
}

// Exact 2-pass 2048-bin FP32 order-key top-K (256 threads, 17.1 KiB SRAM) +
// optional union-block deduplication mode (`QSA_FLAG_UNION_VERIFY_BLOCKS`).
kernel void qwen4_qsa_radix_keys(
    const device uint* order_keys [[buffer(0)]], device int* tokens [[buffer(1)]],
    device int* row_lens [[buffer(2)]],          constant QsaParams& p [[buffer(3)]],
    constant QsaBatchMeta& bm [[buffer(4)]],     const device int* page_ids [[buffer(5)]],
    uint2 tid2 [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    constexpr uint TG = 256u;
    const uint tid = tid2.x, row = tg_pos.y;
    threadgroup uint smem[4096];
    threadgroup atomic_uint h256[256];
    threadgroup uint tg_sg[8];
    threadgroup uint tg_p0, tg_cp0, tg_rem, tg_pfx;
    threadgroup atomic_uint out_cnt, cand_cnt;

    if ((p.flags & QSA_FLAG_UNION_VERIFY_BLOCKS) != 0u) {
        const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
        if (row >= (multi ? bm.batch : 1u)) return;
        qsa_union_verify_blocks_impl(
            reinterpret_cast<const device int*>(order_keys),
            reinterpret_cast<device uint2*>(tokens),
            reinterpret_cast<device uint*>(row_lens),
            p, bm, reinterpret_cast<threadgroup atomic_uint*>(smem), tg_sg, tg_p0,
            tid, lane, sg, row
        );
        return;
    }

    const bool multi = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const bool is_page_topk = (p.flags & QSA_FLAG_QUEST_PAGE_TOPK) != 0u;
    const bool is_cand_topk = (p.flags & QSA_FLAG_QUEST_CAND_TOPK) != 0u;
    if (row >= (multi ? (bm.batch * bm.seq_len) : p.seq_len)) return;

    const uint R = p.compress_ratio ? p.compress_ratio : Q4_QSA_IDX_RATIO;
    const uint K = p.block_topk ? p.block_topk : Q4_QSA_IDX_TOPK;
    const uint max_sel = p.max_sel ? p.max_sel : (K * R + R - 1u), max_b = p.max_blocks;
    const uint seq_b = multi ? (row / bm.seq_len) : 0u, local_r = multi ? (row % bm.seq_len) : row;
    const uint key_tokens = (multi ? bm.past_lens[seq_b] : p.past_len) + local_r + 1u;
    const uint n_blk_row = key_tokens / R, tail = is_page_topk ? 0u : (key_tokens - n_blk_row * R);
    const uint n = is_page_topk ? ((n_blk_row + QSA_QUEST_PAGE_BLOCKS - 1u) / QSA_QUEST_PAGE_BLOCKS)
                                : (is_cand_topk ? max_b : n_blk_row);
    const uint k_pages = bm._pad0 ? bm._pad0 : 128u;
    device int* out_row = tokens + size_t(row) * max_sel;

    if (n <= K) {
        if (is_page_topk) { for (uint t = tid; t < K; t += TG) out_row[t] = (t < n) ? int(t) : -1; return; }
        if (!is_cand_topk) {
            const uint lim = min(key_tokens, max_sel);
            for (uint t = tid; t < lim; t += TG) out_row[t] = int(t);
            if (tid == 0u) row_lens[row] = int(lim);
            return;
        }
    }

    const device uint* rkeys = order_keys + size_t(row) * max_b;
    threadgroup atomic_uint* hist2048 = reinterpret_cast<threadgroup atomic_uint*>(smem);

    for (uint i = tid; i < 2048u; i += TG) {
        atomic_store_explicit(&hist2048[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: 2048-bin monotonic histogram (uint4 coalesced when 16B aligned).
    const bool aligned4 = ((max_b & 3u) == 0u);
    const uint n4 = aligned4 ? (n >> 2u) : 0u;
    if (aligned4) {
        const device uint4* rk4 = reinterpret_cast<const device uint4*>(rkeys);
        for (uint i4 = tid; i4 < n4; i4 += TG) {
            const uint4 v = rk4[i4];
            atomic_fetch_add_explicit(&hist2048[qsa_fast_bin(v.x)], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&hist2048[qsa_fast_bin(v.y)], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&hist2048[qsa_fast_bin(v.z)], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&hist2048[qsa_fast_bin(v.w)], 1u, memory_order_relaxed);
        }
    }
    for (uint e = (n4 << 2u) + tid; e < n; e += TG) {
        atomic_fetch_add_explicit(&hist2048[qsa_fast_bin(rkeys[e])], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Descending prefix sum over 2048 bins to locate cutoff bin p0.
    const uint my_top = 2047u - tid * 8u;
    uint my_sum = 0u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        my_sum += atomic_load_explicit(&hist2048[my_top - j], memory_order_relaxed);
    }
    const uint sg_tot = simd_sum(my_sum);
    if (lane == 0u) tg_sg[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_before = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        if (k < sg) sg_before += tg_sg[k];
    }
    const uint lane_before = sg_before + simd_prefix_exclusive_sum(my_sum);
    if (lane_before < K && lane_before + my_sum >= K) {
        uint rem = K - lane_before;
        for (uint j = 0u; j < 8u; ++j) {
            const uint bin = my_top - j;
            const uint c = atomic_load_explicit(&hist2048[bin], memory_order_relaxed);
            if (c >= rem) {
                tg_p0 = bin;
                tg_cp0 = c;
                tg_rem = rem;
                break;
            }
            rem -= c;
        }
    }
    if (tid == 0u) {
        atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint p0 = tg_p0;
    const uint cp0 = tg_cp0;
    const bool mid_bin = (p0 >= 1u && p0 <= 2046u);

    if (cp0 <= 1792u && K <= 512u) {
        // Pass 2: Collect bin > p0 into out_blks[512] and bin == p0 candidates in 16 KiB SRAM.
        threadgroup uint* tg_k = smem;
        threadgroup uint* tg_b = smem + 1792u;
        threadgroup uint* out_blks = smem + 3584u;
        if (aligned4) {
            const device uint4* rk4 = reinterpret_cast<const device uint4*>(rkeys);
            for (uint i4 = tid; i4 < n4; i4 += TG) {
                const uint4 v = rk4[i4];
                const uint b0 = i4 << 2u;
                const uint ks[4] = { v.x, v.y, v.z, v.w };
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const uint bin = qsa_fast_bin(ks[j]);
                    if (bin > p0) {
                        const uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (pos < K) out_blks[pos] = b0 + j;
                    } else if (bin == p0) {
                        const uint ci = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                        if (ci < 1792u) { tg_k[ci] = ks[j]; tg_b[ci] = b0 + j; }
                    }
                }
            }
        }
        for (uint e = (n4 << 2u) + tid; e < n; e += TG) {
            const uint k = rkeys[e];
            const uint bin = qsa_fast_bin(k);
            if (bin > p0) {
                const uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (pos < K) out_blks[pos] = e;
            } else if (bin == p0) {
                const uint ci = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (ci < 1792u) { tg_k[ci] = k; tg_b[ci] = e; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 0-DRAM SRAM tie-break over cutoff bin p0 (<= 1792 candidates).
        const uint n_cand = min(atomic_load_explicit(&cand_cnt, memory_order_relaxed), 1792u);
        const uint first_pass = mid_bin ? 2u : 0u;
        if (tid == 0u) tg_pfx = mid_bin ? (0x3C00u + (p0 - 1u)) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = first_pass; pass < 4u; ++pass) {
            atomic_store_explicit(&h256[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sh = 24u - pass * 8u;
            const uint pfx = tg_pfx;
            for (uint ci = tid; ci < n_cand; ci += TG) {
                const uint k = tg_k[ci];
                if (pass == first_pass || (k >> (sh + 8u)) == pfx) {
                    atomic_fetch_add_explicit(&h256[(k >> sh) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint rem = tg_rem;
                uint chosen = 0u;
                for (int bi = 255; bi >= 0; --bi) {
                    const uint c = atomic_load_explicit(&h256[bi], memory_order_relaxed);
                    if (c >= rem) { chosen = uint(bi); break; }
                    rem -= c;
                }
                tg_pfx = (pfx << 8u) | chosen;
                tg_rem = rem;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint thresh = tg_pfx;
        uint my_eq = 0u;
        for (uint ci = tid; ci < n_cand; ci += TG) {
            if (tg_k[ci] > thresh) {
                const uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (pos < K) out_blks[pos] = tg_b[ci];
            } else if (tg_k[ci] == thresh) {
                my_eq += 1u;
            }
        }
        const uint sg_eq = simd_sum(my_eq);
        if (lane == 0u) tg_sg[sg] = sg_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot_eq = 0u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) tot_eq += tg_sg[k];
        const uint have_gt = atomic_load_explicit(&out_cnt, memory_order_relaxed);
        const uint ties_need = (K > have_gt) ? (K - have_gt) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ties_need > 0u) {
            uint tie_b_max = 0xFFFFFFFFu;
            if (tot_eq > ties_need) {
                // Deterministic lowest-block-index tie-breaker via 0-DRAM SRAM radix over distinct tg_b.
                if (tid == 0u) { tg_pfx = 0u; tg_rem = ties_need; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pass = 0u; pass < 4u; ++pass) {
                    atomic_store_explicit(&h256[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint sh = 24u - pass * 8u;
                    const uint pfx = tg_pfx;
                    for (uint ci = tid; ci < n_cand; ci += TG) {
                        if (tg_k[ci] == thresh) {
                            const uint b_id = tg_b[ci];
                            if (pass == 0u || (b_id >> (sh + 8u)) == pfx) {
                                atomic_fetch_add_explicit(&h256[(b_id >> sh) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint rem = tg_rem;
                        uint chosen = 0u;
                        for (uint bi = 0u; bi < 256u; ++bi) {
                            const uint c = atomic_load_explicit(&h256[bi], memory_order_relaxed);
                            if (c >= rem) { chosen = bi; break; }
                            rem -= c;
                        }
                        tg_pfx = (pfx << 8u) | chosen;
                        tg_rem = rem;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                tie_b_max = tg_pfx;
            }
            for (uint ci = tid; ci < n_cand; ci += TG) {
                if (tg_k[ci] == thresh && tg_b[ci] <= tie_b_max) {
                    const uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                    if (pos < K) out_blks[pos] = tg_b[ci];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 0-DRAM 512-element in-SRAM bitonic sort so out_row is strictly ascending!
        for (uint i = K + tid; i < 512u; i += TG) out_blks[i] = 0xFFFFFFFFu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sz = 2u; sz <= 512u; sz <<= 1u) {
            for (uint st = sz >> 1u; st > 0u; st >>= 1u) {
                const uint ix = (tid & ~(st - 1u)) * 2u + (tid & (st - 1u));
                const uint jx = ix + st;
                const bool asc = ((ix & sz) == 0u);
                const uint a = out_blks[ix], b = out_blks[jx];
                if ((a > b) == asc) { out_blks[ix] = b; out_blks[jx] = a; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint pos = tid; pos < K; pos += TG) {
            qsa_emit_topk_idx(out_row, pos, out_blks[pos], R, is_page_topk, is_cand_topk, page_ids, row, k_pages);
        }
    } else {
        // Rare degenerate fallback (> 1792 items in cutoff bin p0 or K > 512): exact byte passes + deterministic ascending emit.
        const uint first_pass = mid_bin ? 2u : 0u;
        if (tid == 0u) tg_pfx = mid_bin ? (0x3C00u + (p0 - 1u)) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = first_pass; pass < 4u; ++pass) {
            atomic_store_explicit(&h256[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sh = 24u - pass * 8u;
            const uint pfx = tg_pfx;
            for (uint e = tid; e < n; e += TG) {
                const uint k = rkeys[e];
                if (qsa_fast_bin(k) == p0 && (pass == first_pass || (k >> (sh + 8u)) == pfx)) {
                    atomic_fetch_add_explicit(&h256[(k >> sh) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint rem = tg_rem;
                uint chosen = 0u;
                for (int bi = 255; bi >= 0; --bi) {
                    const uint c = atomic_load_explicit(&h256[bi], memory_order_relaxed);
                    if (c >= rem) { chosen = uint(bi); break; }
                    rem -= c;
                }
                tg_pfx = (pfx << 8u) | chosen;
                tg_rem = rem;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint thresh = tg_pfx;
        uint my_gt = 0u;
        for (uint e = tid; e < n; e += TG) { if (rkeys[e] > thresh) my_gt += 1u; }
        const uint sg_gt = simd_sum(my_gt);
        if (lane == 0u) tg_sg[sg] = sg_gt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot_gt = 0u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) tot_gt += tg_sg[k];
        const uint ties_need = (K > tot_gt) ? (K - tot_gt) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Deterministic ascending chunked prefix-sum emit (strictly ascending block order + lowest-index ties).
        uint carry_out = 0u, carry_eq = 0u;
        for (uint base = 0u; base < n; base += TG) {
            const uint e = base + tid;
            const bool valid = (e < n);
            const uint k = valid ? rkeys[e] : 0u;
            const bool is_gt = valid && (k > thresh);
            const bool is_eq = valid && (k == thresh);
            const uint eq_sg = simd_sum(uint(is_eq));
            if (lane == 0u) tg_sg[sg] = eq_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_before = 0u, eq_tot = 0u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 8u; ++s) { if (s < sg) eq_before += tg_sg[s]; eq_tot += tg_sg[s]; }
            const uint eq_rank = carry_eq + eq_before + simd_prefix_exclusive_sum(uint(is_eq));
            carry_eq += eq_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool take = is_gt || (is_eq && eq_rank < ties_need);
            const uint tk_sg = simd_sum(uint(take));
            if (lane == 0u) tg_sg[sg] = tk_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tk_before = 0u, tk_tot = 0u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 8u; ++s) { if (s < sg) tk_before += tg_sg[s]; tk_tot += tg_sg[s]; }
            const uint pos = carry_out + tk_before + simd_prefix_exclusive_sum(uint(take));
            carry_out += tk_tot;
            if (take && pos < K) {
                qsa_emit_topk_idx(out_row, pos, e, R, is_page_topk, is_cand_topk, page_ids, row, k_pages);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!is_page_topk) {
        if (tid < tail) out_row[K * R + tid] = int(n_blk_row * R + tid);
        if (tid == 0u) row_lens[row] = int(K * R + tail);
    }
}

// ============================================================================
// 6. Universal Mixed-Precision MMA64 SDPA (Sparse P1, Single-Pass SP, Dense)
// ============================================================================

template <bool DENSE, uint V_BITS, bool IS_TQ4>
static inline void qsa_load_v_tile8x32_h(
    QsaKvPtrs kv, const threadgroup uint* src_t_sh, size_t vh_w_base, size_t sb_base, size_t bf_base,
    uint pv_base, uint t, uint t_cnt, uint sg, uint lane, bool full, threadgroup half (*dst)[32]
) {
    constexpr uint D = Q4_QSA_D;
    const uint d0 = sg * 32u, g_v = sg >> 1u, sub_v = sg & 1u;
    if (V_BITS == 16u || V_BITS == 8u) {
        const uint u_base = lane >> 3u, loc = lane & 7u, w_idx = g_v * 16u + sub_v * 8u + loc;
        #pragma unroll
        for (uint r2 = 0u; r2 < 2u; ++r2) {
            const uint u = u_base + r2 * 4u; half4 val = half4(0.0h);
            if (u < t_cnt) {
                const uint st = DENSE ? (pv_base + t + u) : src_t_sh[t + u];
                if (V_BITS == 16u) { const device bfloat* vp = kv.v_bf + bf_base + size_t(st) * D + d0 + loc * 4u; val = full ? *reinterpret_cast<const device half4*>(vp) : qsa_ld_bf16x4_h(vp); }
                else { const size_t sbi = sb_base + size_t(st) * 4ul + g_v; val = qsa_tile_kv<DENSE>(fma(q4_q8_unpack_swar(kv.vw[vh_w_base + size_t(st) * 64ul + w_idx]), float(kv.vs[sbi]), float(kv.vb[sbi]))); }
            }
            *reinterpret_cast<threadgroup half4*>(&dst[u][loc * 4u]) = val;
        }
    } else {
        const uint u = lane >> 2u, w_loc = lane & 3u, w_idx = g_v * 8u + sub_v * 4u + w_loc;
        if (u < t_cnt) {
            const uint st = DENSE ? (pv_base + t + u) : src_t_sh[t + u], word = kv.vw[vh_w_base + size_t(st) * 32ul + w_idx];
            const size_t sbi = sb_base + size_t(st) * 4ul + g_v;
            if (IS_TQ4) qsa_unpack_tq4_h<DENSE>(word, float(kv.vs[sbi]), &dst[u][w_loc * 8u]);
            else        qsa_unpack_q4_h<DENSE>(word, float(kv.vs[sbi]), float(kv.vb[sbi]), &dst[u][w_loc * 8u]);
        } else { *reinterpret_cast<threadgroup half4*>(&dst[u][w_loc * 8u]) = half4(0.0h); *reinterpret_cast<threadgroup half4*>(&dst[u][w_loc * 8u + 4u]) = half4(0.0h); }
    }
}

template <bool AS_BF16>
static inline void qsa_tq4_rot_q_row(const device bfloat* qp, threadgroup half* dst, float sc_q, uint g_start, uint g_cnt, uint lane) {
    #pragma unroll
    for (uint g = 0u; g < g_cnt; ++g) {
        const uint base = g * 64u + lane * 2u;
        const vec<bfloat, 2> q01 = *reinterpret_cast<const device vec<bfloat, 2>*>(qp + g_start * 64u + base);
        float a = float(q01.x) * sc_q, b = float(q01.y) * sc_q;
        qsa_tq4_fwd64(a, b, lane);
        if (AS_BF16) {
            *reinterpret_cast<threadgroup vec<bfloat, 2>*>(&dst[base]) = vec<bfloat, 2>(bfloat(a), bfloat(b));
        } else {
            *reinterpret_cast<threadgroup half2*>(&dst[base]) = half2(half(clamp(a, -65504.0f, 65504.0f)), half(clamp(b, -65504.0f, 65504.0f)));
        }
    }
}

static inline void qsa_tq4_inv_store_o(const threadgroup float* src, device float* dst, uint n_groups, uint lane) {
    #pragma unroll
    for (uint g = 0u; g < n_groups; ++g) {
        const uint off = g * 64u + lane * 2u;
        const float2 ab = *reinterpret_cast<const threadgroup float2*>(src + off);
        float a = ab.x, b = ab.y;
        qsa_tq4_inv64(a, b, lane);
        *reinterpret_cast<device float2*>(dst + off) = float2(a, b);
    }
}

template <bool USE_LOG2E, bool ROUND_BF16>
static inline void qsa_online_softmax_step(
    const threadgroup float* s_rd0, const threadgroup float* s_rd1, uint cnt, uint lane,
    thread float& m_i, thread float& l_i, thread float& alpha, thread uint& need_scale,
    thread float& w0, thread float& w1
) {
    constexpr float exp_scale = USE_LOG2E ? Q4_LOG2E : 1.0f;
    const float sc0 = (lane < cnt)       ? (ROUND_BF16 ? float(bfloat(*s_rd0)) : *s_rd0) : -INFINITY;
    const float sc1 = (lane + 32u < cnt) ? (ROUND_BF16 ? float(bfloat(*s_rd1)) : *s_rd1) : -INFINITY;
    const float m_blk = max(m_i, simd_max(max(sc0, sc1)));
    const bool ns = (m_i != -INFINITY) && (m_blk != m_i);
    alpha = (m_i == -INFINITY) ? 0.0f : (ns ? metal::fast::exp2((m_i - m_blk) * exp_scale) : 1.0f);
    w0 = (lane < cnt)       ? metal::fast::exp2((sc0 - m_blk) * exp_scale) : 0.0f;
    w1 = (lane + 32u < cnt) ? metal::fast::exp2((sc1 - m_blk) * exp_scale) : 0.0f;
    l_i = l_i * alpha + simd_sum(w0 + w1);
    m_i = m_blk;
    need_scale = uint(ns);
}

static inline void qsa_rescale_o_frags(thread simdgroup_float8x8 (&o_frag)[4], const threadgroup float (*a_diag)[8]) {
    simdgroup_float8x8 df; simdgroup_load(df, &a_diag[0][0], 8ul);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) { simdgroup_float8x8 tmp; simdgroup_multiply(tmp, df, o_frag[j]); o_frag[j] = tmp; }
}

template <bool AS_HALF>
static inline simdgroup_float8x8 qsa_hfrag_to_f32(simdgroup_half8x8 h) {
    simdgroup_float8x8 f;
    f.thread_elements()[0] = AS_HALF ? float(h.thread_elements()[0]) : as_type<float>(uint(as_type<ushort>(h.thread_elements()[0])) << 16u);
    f.thread_elements()[1] = AS_HALF ? float(h.thread_elements()[1]) : as_type<float>(uint(as_type<ushort>(h.thread_elements()[1])) << 16u);
    return f;
}

template <bool DENSE, bool IS_P1, uint K_BITS, uint V_BITS, bool IS_TQ4 = false>
static inline void qsa_sdpa_mma64_impl(
    const device bfloat* Q, QsaKvPtrs kv, const device int* idx, const device int* row_lens,
    const device bfloat* Gate, device bfloat* Out, device float* O_part, device float* M_part, device float* L_part,
    constant QsaParams& p, uint q_row_off, uint seq_l, uint past_len, uint kv_cap,
    threadgroup half (*q_sh)[256], threadgroup half (*sg_buf)[8][8][32],
    threadgroup half (*p_sh)[DENSE ? 512u : 72u], threadgroup float (*a_diag)[8],
    threadgroup uint* src_t_sh, threadgroup uint* rescale_sh,
    uint tid, uint sg, uint lane, uint2 tg_pos, uint2 tg_cnt
) {
    #pragma clang fp contract(off)
    constexpr uint D = Q4_QSA_D, GQA = Q4_QSA_GQA, TILE_T = 64u;
    constexpr bool DB_SG = !DENSE;
    constexpr uint P_STRIDE = DENSE ? 512u : 72u, KW_STR = (K_BITS == 8u) ? 64u : 32u, VW_STR = (V_BITS == 8u) ? 64u : 32u;

    const uint hkv = p.hkv ? p.hkv : Q4_QSA_HKV, sp = IS_P1 ? tg_pos.x : 0u, n_sp = IS_P1 ? tg_cnt.x : 1u;
    const uint l = IS_P1 ? (tg_pos.y / hkv) : tg_pos.x, h_kv = IS_P1 ? (tg_pos.y % hkv) : tg_pos.y;
    if (l >= seq_l || h_kv >= hkv) return;

    const uint hq = hkv * GQA, abs_l = q_row_off + l;
    const float sc_q = ((p.attn_scale > 0.0f) ? p.attn_scale : 0.0625f) * (DENSE ? 1.0f : Q4_LOG2E);
    if (IS_TQ4) {
        qsa_tq4_rot_q_row<false>(Q + (size_t(abs_l) * hq + h_kv * GQA + sg) * D, q_sh[sg], sc_q, 0u, 4u, lane);
    } else {
        const uint qh = tid >> 5u, col = (tid & 31u) << 3u;
        const device bfloat* qp = Q + (size_t(abs_l) * hq + h_kv * GQA + qh) * D + col;
        *reinterpret_cast<threadgroup half4*>(&q_sh[qh][col])      = half4(q4_ld_bf16x4(qp)      * sc_q);
        *reinterpret_cast<threadgroup half4*>(&q_sh[qh][col + 4u]) = half4(q4_ld_bf16x4(qp + 4u) * sc_q);
    }

    simdgroup_float8x8 o_frag[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) o_frag[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint t_beg = 0u, lim = 0u;
    const uint N_sel = p.max_sel;
    if (DENSE) { lim = past_len + l + 1u; if (kv_cap > 0u) lim = min(lim, kv_cap); }
    else {
        const uint rlen = min(N_sel, uint(row_lens[abs_l]));
        if (IS_P1) { const uint chunk = (N_sel + n_sp - 1u) / n_sp; t_beg = sp * chunk; lim = min(t_beg + chunk, rlen); }
        else       { lim = rlen; }
    }

    const size_t h_off_tok = size_t(h_kv) * kv_cap;
    const size_t kh_w_base = h_off_tok * KW_STR, vh_w_base = h_off_tok * VW_STR, sb_base = h_off_tok * 4ul, bf_base = h_off_tok * D;
    float m_i = -INFINITY, l_i = 0.0f;
    threadgroup float* my_s_dst = reinterpret_cast<threadgroup float*>(&sg_buf[0][sg][0][0]) + (sg & 3u) * 8u;
    const uint kb0 = lane >> 3u, kb1 = kb0 + 4u, ko = lane & 7u;
    const threadgroup float* s_rd0 = reinterpret_cast<const threadgroup float*>(&sg_buf[0][kb0][0][0]) + (kb0 & 3u) * 8u + sg * 8u + ko;
    const threadgroup float* s_rd1 = reinterpret_cast<const threadgroup float*>(&sg_buf[0][kb1][0][0]) + (kb1 & 3u) * 8u + sg * 8u + ko;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool pfx_only = !DENSE && IS_P1 && ((p.flags & QSA_FLAG_SPARSE_PFX_ONLY) != 0u);
    const bool sfx_only = !DENSE && IS_P1 && ((p.flags & QSA_FLAG_SPARSE_SFX_ONLY) != 0u);
    const bool split_part = pfx_only || sfx_only;
    const uint split_t = p.past_len;
    const uint out_n_sp = split_part ? p.n_splits : n_sp;
    const uint out_sp   = sp + (sfx_only ? p.max_blocks : 0u);

    for (uint pos = t_beg; pos < lim; pos += TILE_T) {
        uint cnt = min(TILE_T, lim - pos);
        if (!DENSE) {
            if (split_part) {
                const bool in_tile = (tid < cnt);
                const uint raw_t = in_tile ? uint(idx[size_t(abs_l) * N_sel + pos + tid]) : 0u;
                const bool keep = in_tile && (pfx_only ? (raw_t < split_t) : (raw_t >= split_t));
                const uint off_in_sg = simd_prefix_exclusive_sum(uint(keep));
                const uint sg_c = simd_sum(uint(keep));
                if (sg < 2u && lane == 0u) rescale_sh[sg] = sg_c;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (keep) {
                    const uint dst_i = (sg == 0u) ? off_in_sg : (rescale_sh[0] + off_in_sg);
                    src_t_sh[dst_i] = pfx_only ? raw_t : (raw_t - split_t);
                }
                cnt = rescale_sh[0] + rescale_sh[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (cnt == 0u) continue;
            } else {
                if (tid < TILE_T) src_t_sh[tid] = (tid < cnt) ? uint(idx[size_t(abs_l) * N_sel + pos + tid]) : 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        const uint k_off = sg * 8u;
        const bool sg_active = (k_off < cnt);
        const uint k_cnt = sg_active ? min(8u, cnt - k_off) : 0u;
        {
            simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            const uint u0 = (K_BITS == 4u) ? (lane >> 2u) : (lane >> 3u), loc = (K_BITS == 4u) ? (lane & 3u) : (lane & 7u);
            const bool u0_ok = (u0 < k_cnt), u1_ok = (K_BITS != 4u) && (u0 + 4u < k_cnt);
            const uint t0 = u0_ok ? (DENSE ? (pos + k_off + u0)      : src_t_sh[k_off + u0])      : 0u;
            const uint t1 = u1_ok ? (DENSE ? (pos + k_off + u0 + 4u) : src_t_sh[k_off + u0 + 4u]) : 0u;
            const size_t k0_b = (K_BITS == 16u) ? (bf_base + size_t(t0) * D) : (kh_w_base + size_t(t0) * KW_STR);
            const size_t k1_b = (K_BITS == 16u) ? (bf_base + size_t(t1) * D) : (kh_w_base + size_t(t1) * KW_STR);
            const float4 ks0  = (K_BITS != 16u && u0_ok) ? q4_ld_bf16x4(kv.ks + sb_base + size_t(t0) * 4ul) : float4(0.0f);
            const float4 kb0v = (K_BITS != 16u && !IS_TQ4 && u0_ok) ? q4_ld_bf16x4(kv.kb + sb_base + size_t(t0) * 4ul) : float4(0.0f);
            const float4 ks1  = (K_BITS == 8u && u1_ok) ? q4_ld_bf16x4(kv.ks + sb_base + size_t(t1) * 4ul) : float4(0.0f);
            const float4 kb1v = (K_BITS == 8u && u1_ok) ? q4_ld_bf16x4(kv.kb + sb_base + size_t(t1) * 4ul) : float4(0.0f);

            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const float sc0 = ks0[g], bi0 = kb0v[g], sc1 = ks1[g], bi1 = kb1v[g];
                #pragma unroll
                for (uint sub = 0u; sub < 2u; ++sub) {
                    const uint dk = g * 64u + sub * 32u, slot = DB_SG ? sub : 0u;
                    if (K_BITS == 16u) {
                        *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u0][loc * 4u])      = u0_ok ? qsa_ld_bf16x4_h(kv.k_bf + k0_b + dk + loc * 4u) : half4(0.0h);
                        *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u0 + 4u][loc * 4u]) = u1_ok ? qsa_ld_bf16x4_h(kv.k_bf + k1_b + dk + loc * 4u) : half4(0.0h);
                    } else if (K_BITS == 8u) {
                        const uint wi = g * 16u + sub * 8u + loc;
                        *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u0][loc * 4u])      = u0_ok ? qsa_tile_kv<DENSE>(fma(q4_q8_unpack_swar(kv.kw[k0_b + wi]), sc0, bi0)) : half4(0.0h);
                        *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u0 + 4u][loc * 4u]) = u1_ok ? qsa_tile_kv<DENSE>(fma(q4_q8_unpack_swar(kv.kw[k1_b + wi]), sc1, bi1)) : half4(0.0h);
                    } else {
                        const uint wi = g * 8u + sub * 4u + loc;
                        if (u0_ok) {
                            if (IS_TQ4) qsa_unpack_tq4_h<DENSE>(kv.kw[k0_b + wi], sc0, &sg_buf[slot][sg][u0][loc * 8u]);
                            else        qsa_unpack_q4_h<DENSE>(kv.kw[k0_b + wi], sc0, bi0, &sg_buf[slot][sg][u0][loc * 8u]);
                        } else {
                            *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u0][loc * 8u])      = half4(0.0h);
                            *reinterpret_cast<threadgroup half4*>(&sg_buf[slot][sg][u0][loc * 8u + 4u]) = half4(0.0h);
                        }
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
            if (sg_active) simdgroup_store(s_acc, my_s_dst, 8ul);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full = DENSE && lim <= 512u;
        if (full) {
            #pragma clang fp reassociate(off)
            threadgroup bfloat* row = reinterpret_cast<threadgroup bfloat*>(p_sh[sg]);
            row[pos + lane] = (lane < cnt) ? bfloat(*s_rd0) : bfloat(-INFINITY);
            row[pos + lane + 32u] = (lane + 32u < cnt) ? bfloat(*s_rd1) : bfloat(-INFINITY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (pos + TILE_T < lim) continue;
            constexpr uint stride = 128u; float top = -INFINITY, partial = 0.0f;
            for (uint j = 4u * lane; j < lim; j += stride) { const float4 v = float4(*reinterpret_cast<threadgroup bfloat4*>(row + j)); top = max(top, max(max(v.x, v.y), max(v.z, v.w))); }
            top = simd_max(top);
            for (uint base = 0u; base < lim; base += stride) {
                const uint j = base + lane * 4u;
                const float4 w = fast::exp((j < lim ? float4(*reinterpret_cast<threadgroup bfloat4*>(row + j)) : float4(-INFINITY)) - top);
                const float blk = simd_sum(((w.x + w.y) + w.z) + w.w);
                if (lane == base / stride) partial = blk;
            }
            const float inv = precise::divide(1.0f, simd_sum(partial));
            for (uint j = 4u * lane; j < ((lim + 7u) & ~7u); j += stride) { threadgroup bfloat4* p4 = reinterpret_cast<threadgroup bfloat4*>(row + j); *p4 = bfloat4(fast::exp(float4(*p4) - top) * inv); }
            l_i = 1.0f; threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            float alpha, w0, w1; uint ns;
            qsa_online_softmax_step<DENSE, DENSE>(s_rd0, s_rd1, cnt, lane, m_i, l_i, alpha, ns, w0, w1);
            p_sh[sg][lane] = half(w0); p_sh[sg][lane + 32u] = half(w1);
            if (lane < 8u) a_diag[sg][lane] = (lane == sg) ? alpha : 0.0f;
            if (lane == 0u) rescale_sh[sg] = ns;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!full && simd_or((lane < 8u) ? rescale_sh[lane] : 0u) != 0u) qsa_rescale_o_frags(o_frag, a_diag);
        const uint pv_count = full ? lim : cnt, pv_base = full ? 0u : pos;
        for (uint t = 0u; t < pv_count; t += 8u) {
            const uint slot = DB_SG ? ((t >> 3u) & 1u) : 0u;
            qsa_load_v_tile8x32_h<DENSE, V_BITS, IS_TQ4>(kv, src_t_sh, vh_w_base, sb_base, bf_base, pv_base, t, min(8u, pv_count - t), sg, lane, full, sg_buf[slot][sg]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 pf; simdgroup_load(pf, &p_sh[0][t], P_STRIDE);
            if (full) {
                const simdgroup_float8x8 p32 = qsa_hfrag_to_f32<false>(pf);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { simdgroup_half8x8 vf; simdgroup_load(vf, &sg_buf[slot][sg][0][j * 8u], 32ul); simdgroup_multiply_accumulate(o_frag[j], p32, qsa_hfrag_to_f32<(V_BITS != 16u)>(vf), o_frag[j]); }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { simdgroup_half8x8 vf; simdgroup_load(vf, &sg_buf[slot][sg][0][j * 8u], 32ul); simdgroup_multiply_accumulate(o_frag[j], pf, vf, o_frag[j]); }
            }
            if (!DB_SG) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t lhq = size_t(abs_l) * hq + h_kv * GQA + sg, out_idx = lhq * out_n_sp + out_sp, q_base = lhq * D;
    const size_t g_base = (p.flags & QSA_FLAG_Q_INTERLEAVED_GATE) ? (lhq * (2ul * D) + D) : q_base;
    threadgroup float* o_half = reinterpret_cast<threadgroup float*>(&q_sh[0][0]);
    // l_i and m_i are already uniform across all 32 lanes (from simd_sum / full branch);
    // reading l_i directly avoids an unsynchronized threadgroup write->read race on a_diag.
    const float inv_l = (!IS_P1 && l_i > 0.0f) ? (1.0f / l_i) : 0.0f;

    #pragma unroll
    for (uint hi = 0u; hi < 2u; ++hi) {
        if ((hi == 0u && sg < 4u) || (hi == 1u && sg >= 4u)) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_store(o_frag[j], o_half + (sg - hi * 4u) * 32u + j * 8u, 128ul);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint d_off = hi * 128u;
        if (IS_P1) {
            if (IS_TQ4) qsa_tq4_inv_store_o(o_half + sg * 128u, O_part + out_idx * D + d_off, 2u, lane);
            else reinterpret_cast<device float4*>(O_part + out_idx * D)[hi * 32u + lane] = *reinterpret_cast<const threadgroup float4*>(o_half + sg * 128u + lane * 4u);
        } else if (IS_TQ4) {
            #pragma unroll
            for (uint g = 0u; g < 2u; ++g) {
                const uint off = g * 64u + lane * 2u, d0 = d_off + off;
                float a = o_half[sg * 128u + off], b = o_half[sg * 128u + off + 1u];
                qsa_tq4_inv64(a, b, lane);
                const float s0 = DENSE ? float(q4_sigmoid_bf16(Gate[g_base + d0]))      : q4_sigmoid_fast(float(Gate[g_base + d0]));
                const float s1 = DENSE ? float(q4_sigmoid_bf16(Gate[g_base + d0 + 1u])) : q4_sigmoid_fast(float(Gate[g_base + d0 + 1u]));
                Out[q_base + d0] = bfloat(a * inv_l) * bfloat(s0); Out[q_base + d0 + 1u] = bfloat(b * inv_l) * bfloat(s1);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = (i << 5u) + lane;
                const float sig_g = DENSE ? float(q4_sigmoid_bf16(Gate[g_base + d_off + d])) : q4_sigmoid_fast(float(Gate[g_base + d_off + d]));
                Out[q_base + d_off + d] = bfloat(o_half[sg * 128u + d] * inv_l) * bfloat(sig_g);
            }
        }
        if (hi == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (IS_P1 && lane == 0u) { M_part[out_idx] = m_i; L_part[out_idx] = l_i; }
}

// ============================================================================
// 6b. Pure-FP32 Direct Split-K P1 with Multi-Row KV Reuse (R = 1, 2)
//     Static 16 KiB tg_mem[4096] (2 TGs/core on Apple7); BF16/Q8/Q4/Q84/TQ4.
//     Capped at R <= 2 so o_frag[R][4] + s_acc[R] stays register-clean with
//     zero stack spills and zero global Q reloads across KV tiles.
// ============================================================================

template <uint R, uint K_BITS, uint V_BITS, bool IS_TQ4 = false>
static inline void qsa_direct_sdpa_p1_impl(
    const device bfloat* Q, QsaKvPtrs kv, device float* O_part, device float* M_part, device float* L_part,
    constant QsaParams& p, uint q_row_off, uint seq_l, uint past_len, uint kv_cap, uint sp_off,
    threadgroup uint* tg_mem, uint tid, uint sg, uint lane, uint2 tg_pos, uint2 tg_cnt
) {
    #pragma clang fp contract(off)
    constexpr uint D = Q4_QSA_D, GQA = Q4_QSA_GQA, TILE_T = 64u;
    constexpr uint P_COLS_EFF = (R == 1u) ? 68u : 64u;
    constexpr uint SG_OFF = (R == 2u) ? 2048u : 1024u, P_OFF = (R == 2u) ? 3072u : 2048u;
    constexpr uint AD_OFF = (R == 1u) ? 2592u : SG_OFF, RS_OFF = (R == 1u) ? 2656u : (SG_OFF + R * 64u);

    const bool is_cascade = (p.flags & QSA_FLAG_CASCADE_PREFIX) != 0u;
    const bool has_sp_off = (p.flags & QSA_FLAG_SPLIT_OFFSET) != 0u;
    const uint hkv = p.hkv ? p.hkv : Q4_QSA_HKV;
    const uint sp = is_cascade ? (tg_pos.y / hkv) : tg_pos.x;
    const uint n_sp = is_cascade ? (tg_cnt.y / hkv) : tg_cnt.x;
    const uint l_base = (is_cascade ? tg_pos.x : (tg_pos.y / hkv)) * R;
    const uint h_kv = tg_pos.y % hkv;
    if (l_base >= seq_l || h_kv >= hkv) return;
    const uint r_valid = min(R, seq_l - l_base);
    const uint out_n_sp = (is_cascade || has_sp_off) ? p.n_splits : n_sp;
    const uint out_sp = sp + (has_sp_off ? sp_off : 0u);

    const uint hq = hkv * GQA;
    const float sc_q = ((p.attn_scale > 0.0f) ? p.attn_scale : 0.0625f) * Q4_LOG2E;
    threadgroup half  (*q_sh)[8][D]         = reinterpret_cast<threadgroup half  (*)[8][D]>(&tg_mem[0]);
    threadgroup float (*sg_f)[8][16]        = reinterpret_cast<threadgroup float (*)[8][16]>(&tg_mem[SG_OFF]);
    threadgroup float (*p_f)[8][P_COLS_EFF] = reinterpret_cast<threadgroup float (*)[8][P_COLS_EFF]>(&tg_mem[P_OFF]);
    threadgroup float (*a_diag)[8][8]       = reinterpret_cast<threadgroup float (*)[8][8]>(&tg_mem[AD_OFF]);
    threadgroup uint  (*rescale_sh)[8]      = reinterpret_cast<threadgroup uint  (*)[8]>(&tg_mem[RS_OFF]);

    const uint qh = tid >> 5u, col = (tid & 31u) << 3u;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r < r_valid) {
            if (IS_TQ4) {
                qsa_tq4_rot_q_row<true>(Q + (size_t(q_row_off + l_base + r) * hq + h_kv * GQA + sg) * D, q_sh[r][sg], 1.0f, 0u, 4u, lane);
            } else {
                const device bfloat* qp = Q + (size_t(q_row_off + l_base + r) * hq + h_kv * GQA + qh) * D + col;
                *reinterpret_cast<threadgroup ushort4*>(&q_sh[r][qh][col])      = *reinterpret_cast<const device ushort4*>(qp);
                *reinterpret_cast<threadgroup ushort4*>(&q_sh[r][qh][col + 4u]) = *reinterpret_cast<const device ushort4*>(qp + 4u);
            }
        }
    }

    simdgroup_float8x8 o_frag[R][4];
    float m_i[R], l_i[R];
    uint lim_r[R], rlen_max = 0u;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        m_i[r] = -INFINITY; l_i[r] = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) o_frag[r][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint rl = (r < r_valid) ? (is_cascade ? past_len : (past_len + l_base + r + 1u)) : 0u;
        if (kv_cap > 0u) rl = min(rl, kv_cap);
        lim_r[r] = rl; rlen_max = max(rlen_max, rl);
    }
    const uint chunk = (rlen_max + n_sp - 1u) / n_sp, t_beg = sp * chunk, lim_max = min(t_beg + chunk, rlen_max);
    #pragma unroll
    for (uint r = 0u; r < R; ++r) lim_r[r] = min(t_beg + chunk, lim_r[r]);

    const size_t h_off_tok = size_t(h_kv) * kv_cap, sb_base = h_off_tok * 4ul;
    threadgroup float* my_s_dst = &sg_f[sg][0][0] + (sg & 3u) * 8u;
    const uint kb0 = lane >> 3u, kb1 = kb0 + 4u, ko = lane & 7u, u_sb = lane >> 2u;
    const threadgroup float* s_rd0 = &sg_f[kb0][0][0] + (kb0 & 3u) * 8u + sg * 8u + ko;
    const threadgroup float* s_rd1 = &sg_f[kb1][0][0] + (kb1 & 3u) * 8u + sg * 8u + ko;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = t_beg; pos < lim_max; pos += TILE_T) {
        const uint cnt_max = min(TILE_T, lim_max - pos), k_off = sg * 8u;
        const bool sg_active = (k_off < cnt_max);
        const uint k_cnt = sg_active ? min(8u, cnt_max - k_off) : 0u;

        simdgroup_float8x8 s_acc[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) s_acc[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const bool sb_ok = (K_BITS != 16u) && (u_sb < k_cnt);
        const size_t sb_off = sb_base + size_t(pos + k_off + u_sb) * 4ul;
        const float4 ks = sb_ok ? q4_ld_bf16x4(kv.ks + sb_off) : float4(0.0f);
        const float4 kb = (!IS_TQ4 && sb_ok) ? q4_ld_bf16x4(kv.kb + sb_off) : float4(0.0f);

        const uint c4 = lane & 3u;
        const size_t k_tok = h_off_tok + size_t(pos + k_off + u_sb);
        const device uint2* kw2 = reinterpret_cast<const device uint2*>(kv.kw);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const float sc = ks[g], bi = kb[g];
            // Coalesced 64-bit uint2 load once per 64-dim group for Q4/TQ4 (4x fewer K loads, 2x less L1 traffic).
            const uint2 k_g = (K_BITS == 4u && u_sb < k_cnt) ? kw2[k_tok * 16ul + g * 4u + c4] : uint2(0u);
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint dk = g * 64u + sub * 16u;
                if (K_BITS == 4u) {
                    const ushort src_l = ushort((u_sb << 2u) | sub);
                    const uint wx = simd_shuffle(k_g.x, src_l);
                    const uint wy = simd_shuffle(k_g.y, src_l);
                    const uint word = ((lane & 2u) == 0u) ? wx : wy;
                    const float4 val = (u_sb < k_cnt)
                        ? (IS_TQ4 ? qsa_unpack_tq4_half_f(word, lane & 1u, sc)
                                  : fma(qsa_unpack_q4_half_swar(word, lane & 1u), sc, bi))
                        : float4(0.0f);
                    *reinterpret_cast<threadgroup float4*>(&sg_f[sg][u_sb][c4 << 2u]) = val;
                } else {
                    qsa_load_tile8x16_f<K_BITS, IS_TQ4>(kv.kw, kv.k_bf, h_off_tok, pos + k_off, k_cnt, dk, lane, sc, bi, sg_f[sg]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_float8x8 kf; simdgroup_load(kf, &sg_f[sg][0][j * 8u], 16ul, ulong2(0ul, 0ul), true);
                    const uint q_c = dk + j * 8u;
                    #pragma unroll
                    for (uint r = 0u; r < R; ++r) {
                        if (r < r_valid) {
                            simdgroup_half8x8 qh; simdgroup_load(qh, &q_sh[r][0][q_c], D);
                            simdgroup_multiply_accumulate(s_acc[r], qsa_hfrag_to_f32<false>(qh), kf, s_acc[r]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        float my_alpha[R]; uint my_need[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r < r_valid) {
                s_acc[r].thread_elements()[0] *= sc_q; s_acc[r].thread_elements()[1] *= sc_q;
                if (sg_active) simdgroup_store(s_acc[r], my_s_dst, 8ul);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint cnt_r = (pos < lim_r[r]) ? min(TILE_T, lim_r[r] - pos) : 0u;
                float w0, w1;
                qsa_online_softmax_step<false, false>(s_rd0, s_rd1, cnt_r, lane, m_i[r], l_i[r], my_alpha[r], my_need[r], w0, w1);
                p_f[r][sg][lane] = w0; p_f[r][sg][lane + 32u] = w1;
                if (R > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            if (r < r_valid) {
                if (lane < 8u)  a_diag[r][sg][lane] = (lane == sg) ? my_alpha[r] : 0.0f;
                if (lane == 0u) rescale_sh[r][sg] = my_need[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = 0u; r < R; ++r)
            if (r < r_valid && simd_or((lane < 8u) ? rescale_sh[r][lane] : 0u) != 0u) qsa_rescale_o_frags(o_frag[r], a_diag[r]);
        if (R > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint d0 = sg * 32u, g_v = sg >> 1u;
        for (uint t = 0u; t < cnt_max; t += 8u) {
            const uint t_cnt = min(8u, cnt_max - t);
            simdgroup_float8x8 pf[R];
            #pragma unroll
            for (uint r = 0u; r < R; ++r) if (r < r_valid) simdgroup_load(pf[r], &p_f[r][0][t], P_COLS_EFF);
            const bool sb_ok_v = (V_BITS != 16u) && (u_sb < t_cnt);
            const size_t sbi = sb_base + size_t(pos + t + u_sb) * 4ul + g_v;
            const float vsc = sb_ok_v ? float(kv.vs[sbi]) : 0.0f, vbi = (!IS_TQ4 && sb_ok_v) ? float(kv.vb[sbi]) : 0.0f;
            // Coalesced 1-load/lane across 32 V dims for Q4/TQ4 (2x fewer V loads, 0 duplicate fetches).
            const uint v_w = (V_BITS == 4u && u_sb < t_cnt)
                ? kv.vw[(h_off_tok + size_t(pos + t + u_sb)) * 32ul + (d0 >> 3u) + c4] : 0u;
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                if (V_BITS == 4u) {
                    const uint word = simd_shuffle(v_w, ushort((u_sb << 2u) | (h * 2u + ((lane >> 1u) & 1u))));
                    const float4 val = (u_sb < t_cnt)
                        ? (IS_TQ4 ? qsa_unpack_tq4_half_f(word, lane & 1u, vsc)
                                  : fma(qsa_unpack_q4_half_swar(word, lane & 1u), vsc, vbi))
                        : float4(0.0f);
                    *reinterpret_cast<threadgroup float4*>(&sg_f[sg][u_sb][c4 << 2u]) = val;
                } else {
                    qsa_load_tile8x16_f<V_BITS, IS_TQ4>(kv.vw, kv.v_bf, h_off_tok, pos + t, t_cnt, d0 + h * 16u, lane, vsc, vbi, sg_f[sg]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 vf0, vf1;
                simdgroup_load(vf0, &sg_f[sg][0][0], 16ul); simdgroup_load(vf1, &sg_f[sg][0][8], 16ul);
                #pragma unroll
                for (uint r = 0u; r < R; ++r) {
                    if (r < r_valid) {
                        simdgroup_multiply_accumulate(o_frag[r][h * 2u],      pf[r], vf0, o_frag[r][h * 2u]);
                        simdgroup_multiply_accumulate(o_frag[r][h * 2u + 1u], pf[r], vf1, o_frag[r][h * 2u + 1u]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float (*o_full)[256] = reinterpret_cast<threadgroup float (*)[256]>(&tg_mem[0]);
    threadgroup float (*ml_sh)[2]    = reinterpret_cast<threadgroup float (*)[2]>(&tg_mem[2048]);
    const uint h_q = h_kv * GQA + sg;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        if (r >= r_valid) break;
        if (lane == 0u) { ml_sh[sg][0] = m_i[r]; ml_sh[sg][1] = l_i[r]; }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(o_frag[r][j], &o_full[0][sg * 32u + j * 8u], 256ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t out_idx = (size_t(q_row_off + l_base + r) * hq + h_q) * out_n_sp + out_sp;
        if (IS_TQ4) { qsa_tq4_inv_store_o(o_full[sg], O_part + out_idx * D, 4u, lane); }
        else {
            device float4* o_dst4 = reinterpret_cast<device float4*>(O_part + out_idx * D);
            o_dst4[lane] = *reinterpret_cast<const threadgroup float4*>(&o_full[sg][lane * 4u]);
            o_dst4[lane + 32u] = *reinterpret_cast<const threadgroup float4*>(&o_full[sg][128u + lane * 4u]);
        }
        if (lane == 0u) { M_part[out_idx] = ml_sh[sg][0]; L_part[out_idx] = ml_sh[sg][1]; }
        if (r + 1u < r_valid) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint KB, uint VB, bool IS_TQ4>
static inline void qsa_direct_dispatch_r(
    const device bfloat* Q, QsaKvPtrs kv, device float* O_part, device float* M_part, device float* L_part,
    constant QsaParams& p, uint q_row_off, uint seq_l, uint past, uint cap, uint hkv, uint sp_off,
    threadgroup uint* tg_mem, uint tid, uint sg, uint lane, uint2 tg_pos, uint2 tg_cnt
) {
    const bool is_cascade = (p.flags & QSA_FLAG_CASCADE_PREFIX) != 0u;
    const uint n_tiles = is_cascade ? tg_cnt.x : (tg_cnt.y / hkv);
    const uint r_eff = (n_tiles > 0u) ? ((seq_l + n_tiles - 1u) / n_tiles) : 1u;
    if (r_eff >= 2u) qsa_direct_sdpa_p1_impl<2u, KB, VB, IS_TQ4>(Q, kv, O_part, M_part, L_part, p, q_row_off, seq_l, past, cap, sp_off, tg_mem, tid, sg, lane, tg_pos, tg_cnt);
    else             qsa_direct_sdpa_p1_impl<1u, KB, VB, IS_TQ4>(Q, kv, O_part, M_part, L_part, p, q_row_off, seq_l, past, cap, sp_off, tg_mem, tid, sg, lane, tg_pos, tg_cnt);
}

template <bool DENSE, bool IS_P1, uint KB, uint VB>
static inline void qsa_sdpa_mma64_dispatch(
    const device bfloat* Q, QsaKvPtrs kv, const device int* idx, const device int* row_lens,
    const device bfloat* Gate, device bfloat* Out, device float* O_part, device float* M_part, device float* L_part,
    constant QsaParams& p, uint q_row_off, uint seq_l, uint past, uint cap,
    threadgroup half (*q_sh)[256], threadgroup half (*sg_buf)[8][8][32],
    threadgroup half (*p_sh)[DENSE ? 512u : 72u], threadgroup float (*a_diag)[8],
    threadgroup uint* src_t_sh, threadgroup uint* rescale_sh,
    uint tid, uint sg, uint lane, uint2 tg_pos, uint2 tg_cnt
) {
    if (KB == 4u && VB == 4u && p.kv_mode == QSA_KV_MODE_TQ4)
        qsa_sdpa_mma64_impl<DENSE, IS_P1, 4u, 4u, true>(Q, kv, idx, row_lens, Gate, Out, O_part, M_part, L_part, p, q_row_off, seq_l, past, cap, q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh, tid, sg, lane, tg_pos, tg_cnt);
    else
        qsa_sdpa_mma64_impl<DENSE, IS_P1, KB, VB, false>(Q, kv, idx, row_lens, Gate, Out, O_part, M_part, L_part, p, q_row_off, seq_l, past, cap, q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh, tid, sg, lane, tg_pos, tg_cnt);
}

// ============================================================================
// 6c. Shared-SRAM 8-Q-Head x 4-Token Union-Block Split-K QSA Sparse Verify
//     Preserves ALL 5 KV modes (BF16/Q8/Q4/Q84/TQ4), streams each deduplicated
//     4-token KV block ONCE into 4 KiB TG SRAM across 8 Q heads x 4 tokens
//     (32 queries/TG), and emits base-2 log-space partials directly into
//     qwen4_qsa_fused_sdpa_p2_gated.
//     Grid = (n_splits, hkv * ceil(seq_len / 4), batch), TG = (256, 1, 1).
// ============================================================================
template <uint BITS, bool IS_TQ4>
static inline void qsa_union_load_kv8_reg(
    const device uint* w_ptr, const device bfloat* s_ptr, const device bfloat* b_ptr,
    const device bfloat* bf_ptr, size_t w_base, size_t sb_base, size_t bf_base,
    uint tok, uint lane, thread half4& out_a, thread half4& out_b
) {
    if (BITS == 16u) {
        float4 f0, f1;
        q4_ld_bf16x8(bf_ptr + bf_base + size_t(tok) * Q4_QSA_D + lane * 8u, f0, f1);
        out_a = q4_clamp_h4(f0);
        out_b = q4_clamp_h4(f1);
    } else if (BITS == 8u) {
        const uint g = lane >> 3u;
        const size_t sbi = sb_base + size_t(tok) * 4ul + g;
        const float sc = float(s_ptr[sbi]), bi = float(b_ptr[sbi]);
        const uint2 w2 = *reinterpret_cast<const device uint2*>(w_ptr + w_base + size_t(tok) * 64ul + lane * 2u);
        out_a = q4_clamp_h4(fma(q4_q8_unpack_swar(w2.x), sc, bi));
        out_b = q4_clamp_h4(fma(q4_q8_unpack_swar(w2.y), sc, bi));
    } else {
        const uint g = lane >> 3u;
        const size_t sbi = sb_base + size_t(tok) * 4ul + g;
        const float sc = float(s_ptr[sbi]);
        const uint word = w_ptr[w_base + size_t(tok) * 32ul + lane];
        if (IS_TQ4) {
            const half sh = half(sc);
            const half2 p0 = QSA_TQ4_PAIR_H[word & 0xFFu] * sh;
            const half2 p1 = QSA_TQ4_PAIR_H[(word >> 8u) & 0xFFu] * sh;
            const half2 p2 = QSA_TQ4_PAIR_H[(word >> 16u) & 0xFFu] * sh;
            const half2 p3 = QSA_TQ4_PAIR_H[(word >> 24u) & 0xFFu] * sh;
            out_a = half4(p0.x, p0.y, p1.x, p1.y);
            out_b = half4(p2.x, p2.y, p3.x, p3.y);
        } else {
            const float bi = float(b_ptr[sbi]);
            float4 lo_f, hi_f;
            qsa_unpack_q4_swar(word, lo_f, hi_f);
            out_a = q4_clamp_h4(fma(lo_f, sc, bi));
            out_b = q4_clamp_h4(fma(hi_f, sc, bi));
        }
    }
}

template <uint K_BITS, uint V_BITS, bool IS_TQ4>
static inline void qsa_sdpa_union4_impl(
    const device bfloat* Q, QsaKvPtrs kv, const device uint2* union_entries, const device uint* union_counts,
    device float* O_part, device float* M_part, device float* L_part,
    constant QsaParams& p, uint b, uint q_row_off, uint seq_l, uint past_len, uint kv_cap,
    threadgroup half (*q_sh)[256], threadgroup half (*sg_buf)[8][8][32],
    uint tid, uint sg, uint lane, uint2 tg_pos, uint2 tg_cnt
) {
    #pragma clang fp contract(off)
    constexpr uint D = Q4_QSA_D, GQA = Q4_QSA_GQA;
    constexpr uint KW_STR = (K_BITS == 8u) ? 64u : 32u, VW_STR = (V_BITS == 8u) ? 64u : 32u;

    const uint hkv = p.hkv ? p.hkv : Q4_QSA_HKV;
    const uint sp = tg_pos.x, n_sp = tg_cnt.x;
    const uint h_kv = tg_pos.y % hkv;
    const uint t0 = (tg_pos.y / hkv) * 4u;
    if (h_kv >= hkv || sp >= n_sp || t0 >= seq_l) return;

    const uint hq = hkv * GQA;
    const uint h = h_kv * GQA + sg;
    const uint n_tok = min(4u, seq_l - t0);
    const uint tile_bits = (1u << n_tok) - 1u;
    const float sc_q = ((p.attn_scale > 0.0f) ? p.attn_scale : 0.0625f) * Q4_LOG2E;

    float4 qa[4], qb[4];
    float4 aa[4], ab[4];
    float m[4], l[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        if (j < n_tok) {
            const device bfloat* qp = Q + (size_t(q_row_off + t0 + j) * hq + h) * D;
            if (IS_TQ4) {
                qsa_tq4_rot_q_row<false>(qp, &sg_buf[0][sg][0][0], sc_q, 0u, 4u, lane);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const threadgroup half4* qs4 = reinterpret_cast<const threadgroup half4*>(&sg_buf[0][sg][0][0]);
                qa[j] = float4(qs4[lane * 2u]);
                qb[j] = float4(qs4[lane * 2u + 1u]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                float4 f0, f1;
                q4_ld_bf16x8(qp + lane * 8u, f0, f1);
                qa[j] = f0 * sc_q;
                qb[j] = f1 * sc_q;
            }
        } else {
            qa[j] = float4(0.0f); qb[j] = float4(0.0f);
            if (IS_TQ4) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        aa[j] = float4(0.0f); ab[j] = float4(0.0f);
        m[j] = -INFINITY; l[j] = 0.0f;
    }

    // Alias 4 KiB tg_k[4][256] + tg_v[4][256] onto q_sh[8][256] (zero extra TG SRAM).
    threadgroup half (*tg_k)[256] = &q_sh[0];
    threadgroup half (*tg_v)[256] = &q_sh[4];

    const size_t h_off_tok = size_t(h_kv) * kv_cap;
    const size_t kh_w_base = h_off_tok * KW_STR, vh_w_base = h_off_tok * VW_STR;
    const size_t sb_base = h_off_tok * 4ul, bf_base = h_off_tok * D;

    const device uint2* u_ent = union_entries + size_t(b) * p.max_blocks;
    const uint U = union_counts[b];
    const uint u0 = (U * sp) / n_sp;
    const uint u1 = (U * (sp + 1u)) / n_sp;
    const bool last_sp = (sp + 1u == n_sp);

    const uint tk = (tid & 127u) >> 5u;
    const uint l_kv = tid & 31u;
    const bool load_v = (tid >= 128u);

    for (uint u = u0; u < u1; ++u) {
        const uint2 ent = u_ent[u];
        const uint my_mask = (ent.y >> t0) & tile_bits;
        if (my_mask == 0u) continue;
        const uint bpos = ent.x << 2u;
        half4 ha, hb;
        if (!load_v) {
            qsa_union_load_kv8_reg<K_BITS, IS_TQ4>(kv.kw, kv.ks, kv.kb, kv.k_bf, kh_w_base, sb_base, bf_base, bpos + tk, l_kv, ha, hb);
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(tg_k[tk]);
            dst[l_kv * 2u] = ha; dst[l_kv * 2u + 1u] = hb;
        } else {
            qsa_union_load_kv8_reg<V_BITS, IS_TQ4>(kv.vw, kv.vs, kv.vb, kv.v_bf, vh_w_base, sb_base, bf_base, bpos + tk, l_kv, ha, hb);
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(tg_v[tk]);
            dst[l_kv * 2u] = ha; dst[l_kv * 2u + 1u] = hb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const half4 ka0 = reinterpret_cast<const threadgroup half4*>(tg_k[0])[lane * 2u];
        const half4 kb0 = reinterpret_cast<const threadgroup half4*>(tg_k[0])[lane * 2u + 1u];
        const half4 ka1 = reinterpret_cast<const threadgroup half4*>(tg_k[1])[lane * 2u];
        const half4 kb1 = reinterpret_cast<const threadgroup half4*>(tg_k[1])[lane * 2u + 1u];
        const half4 ka2 = reinterpret_cast<const threadgroup half4*>(tg_k[2])[lane * 2u];
        const half4 kb2 = reinterpret_cast<const threadgroup half4*>(tg_k[2])[lane * 2u + 1u];
        const half4 ka3 = reinterpret_cast<const threadgroup half4*>(tg_k[3])[lane * 2u];
        const half4 kb3 = reinterpret_cast<const threadgroup half4*>(tg_k[3])[lane * 2u + 1u];

        float p0[4], p1[4], p2[4], p3[4];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if ((my_mask & (1u << j)) == 0u) continue;
            const float s0 = simd_sum(dot(qa[j], float4(ka0)) + dot(qb[j], float4(kb0)));
            const float s1 = simd_sum(dot(qa[j], float4(ka1)) + dot(qb[j], float4(kb1)));
            const float s2 = simd_sum(dot(qa[j], float4(ka2)) + dot(qb[j], float4(kb2)));
            const float s3 = simd_sum(dot(qa[j], float4(ka3)) + dot(qb[j], float4(kb3)));
            const float mt = max(max(s0, s1), max(s2, s3));
            const float mn = (l[j] == 0.0f) ? mt : max(m[j], mt);
            const float al = (l[j] == 0.0f) ? 0.0f : metal::fast::exp2(m[j] - mn);
            p0[j] = metal::fast::exp2(s0 - mn);
            p1[j] = metal::fast::exp2(s1 - mn);
            p2[j] = metal::fast::exp2(s2 - mn);
            p3[j] = metal::fast::exp2(s3 - mn);
            m[j] = mn;
            l[j] = fma(l[j], al, (p0[j] + p1[j]) + (p2[j] + p3[j]));
            aa[j] *= al; ab[j] *= al;
        }
        #pragma clang loop unroll(full)
        for (uint vi = 0u; vi < 4u; ++vi) {
            const float4 va = float4(reinterpret_cast<const threadgroup half4*>(tg_v[vi])[lane * 2u]);
            const float4 vb = float4(reinterpret_cast<const threadgroup half4*>(tg_v[vi])[lane * 2u + 1u]);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                if ((my_mask & (1u << j)) != 0u) {
                    const float pv = (vi == 0u) ? p0[j] : ((vi == 1u) ? p1[j] : ((vi == 2u) ? p2[j] : p3[j]));
                    aa[j] = fma(pv, va, aa[j]);
                    ab[j] = fma(pv, vb, ab[j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Last split attends to the trailing incomplete block tokens [tail_start .. past + t0 + j + 1).
    if (last_sp) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (j >= n_tok) break;
            const uint length = min(kv_cap, past_len + t0 + j + 1u);
            const uint tail_start = (length >> 2u) << 2u;
            for (uint tpos = tail_start; tpos < length; ++tpos) {
                half4 ka, kb, vah, vbh;
                qsa_union_load_kv8_reg<K_BITS, IS_TQ4>(kv.kw, kv.ks, kv.kb, kv.k_bf, kh_w_base, sb_base, bf_base, tpos, lane, ka, kb);
                qsa_union_load_kv8_reg<V_BITS, IS_TQ4>(kv.vw, kv.vs, kv.vb, kv.v_bf, vh_w_base, sb_base, bf_base, tpos, lane, vah, vbh);
                const float sc = simd_sum(dot(qa[j], float4(ka)) + dot(qb[j], float4(kb)));
                const float mn = (l[j] == 0.0f) ? sc : max(m[j], sc);
                const float al = (l[j] == 0.0f) ? 0.0f : metal::fast::exp2(m[j] - mn);
                const float pv = metal::fast::exp2(sc - mn);
                m[j] = mn;
                l[j] = fma(l[j], al, pv);
                aa[j] = fma(pv, float4(vah), aa[j] * al);
                ab[j] = fma(pv, float4(vbh), ab[j] * al);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        if (j >= n_tok) break;
        const size_t lhq = size_t(q_row_off + t0 + j) * hq + h;
        const size_t out_idx = lhq * n_sp + sp;
        if (IS_TQ4) {
            threadgroup float* o_stg = reinterpret_cast<threadgroup float*>(&sg_buf[0][sg][0][0]);
            #pragma clang loop unroll(full)
            for (uint hi = 0u; hi < 2u; ++hi) {
                const bool my_half = (hi == 0u) ? (lane < 16u) : (lane >= 16u);
                if (my_half) {
                    const uint lo_lane = lane & 15u;
                    reinterpret_cast<threadgroup float4*>(o_stg)[lo_lane * 2u] = aa[j];
                    reinterpret_cast<threadgroup float4*>(o_stg)[lo_lane * 2u + 1u] = ab[j];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qsa_tq4_inv_store_o(o_stg, O_part + out_idx * D + hi * 128u, 2u, lane);
                if (hi == 0u || j + 1u < n_tok) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            device float4* op4 = reinterpret_cast<device float4*>(O_part + out_idx * D);
            op4[lane * 2u] = aa[j];
            op4[lane * 2u + 1u] = ab[j];
        }
        if (lane == 0u) {
            M_part[out_idx] = (l[j] > 0.0f) ? m[j] : -INFINITY;
            L_part[out_idx] = l[j];
        }
    }
}

// ============================================================================
// 7. Public SDPA Entry Points (P1, Direct P1 + 32-Chain BF16, SP, P2, Dense)
// ============================================================================

template <uint KB, uint VB>
kernel void qwen4_qsa_fused_sdpa_p1(
    const device bfloat* Q [[buffer(0)]], QSA_KV_PAIR(0, 1, 2, 3, 4, 5, 6),
    const device int* idx [[buffer(7)]], const device int* row_lens [[buffer(8)]],
    device float* O_part [[buffer(9)]], device float* M_part [[buffer(10)]], device float* L_part [[buffer(11)]],
    constant QsaParams& p [[buffer(12)]],
    QSA_KV_PAIR(1, 13, 14, 15, 16, 17, 18), QSA_KV_PAIR(2, 19, 20, 21, 22, 23, 24), QSA_KV_PAIR(3, 25, 26, 27, 28, 29, 30),
    uint3 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg_pos [[threadgroup_position_in_grid]], uint3 tg_cnt [[threadgroups_per_grid]]
) {
    const bool m = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = m ? tg_pos.z : 0u;
    if (m && b >= p.block_topk) return;
    const QsaKvPtrs kv = { QSA_P4(m, K_w0, K_w1, K_w2, K_w3), QSA_P4(m, K_s0, K_s1, K_s2, K_s3), QSA_P4(m, K_b0, K_b1, K_b2, K_b3),
                           QSA_P4(m, V_w0, V_w1, V_w2, V_w3), QSA_P4(m, V_s0, V_s1, V_s2, V_s3), QSA_P4(m, V_b0, V_b1, V_b2, V_b3), nullptr, nullptr };
    threadgroup half q_sh[8][256], sg_buf[2][8][8][32], p_sh[8][72];
    threadgroup float a_diag[8][8]; threadgroup uint src_t_sh[64], rescale_sh[8];
    const uint cap = m ? qsa_pick4(b, p.rot_dim, p.idx_hq, p.idx_head_dim, p.compress_ratio) : p.kv_capacity;
    if ((p.flags & QSA_FLAG_SPARSE_UNION4) != 0u) {
        const device uint* uc = reinterpret_cast<const device uint*>(row_lens);
        const uint b_past = m ? uc[4u + b] : p.past_len;
        if (KB == 4u && VB == 4u && p.kv_mode == QSA_KV_MODE_TQ4) {
            qsa_sdpa_union4_impl<4u, 4u, true>(Q, kv, reinterpret_cast<const device uint2*>(idx), uc,
                O_part, M_part, L_part, p, b, b * p.seq_len, p.seq_len, b_past, cap, q_sh, sg_buf, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
        } else {
            qsa_sdpa_union4_impl<KB, VB, false>(Q, kv, reinterpret_cast<const device uint2*>(idx), uc,
                O_part, M_part, L_part, p, b, b * p.seq_len, p.seq_len, b_past, cap, q_sh, sg_buf, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
        }
        return;
    }
    qsa_sdpa_mma64_dispatch<false, true, KB, VB>(Q, kv, idx, row_lens, nullptr, nullptr, O_part, M_part, L_part,
        p, b * p.seq_len, p.seq_len, p.past_len, cap,
        q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
}
#define QSA_FUSED_P1(NAME, KB, VB) template [[host_name(#NAME)]] kernel void qwen4_qsa_fused_sdpa_p1<KB, VB>( \
    const device bfloat*, QSA_KV_PAIR_T, const device int*, const device int*, device float*, device float*, device float*, constant QsaParams&, \
    QSA_KV_PAIR_T, QSA_KV_PAIR_T, QSA_KV_PAIR_T, uint3, uint, uint, uint3, uint3);
QSA_FUSED_P1(qwen4_qsa_fused_sdpa_p1_q8, 8, 8)
QSA_FUSED_P1(qwen4_qsa_fused_sdpa_p1_q4, 4, 4)
QSA_FUSED_P1(qwen4_qsa_fused_sdpa_p1_q84, 8, 4)
#undef QSA_FUSED_P1

kernel void qwen4_qsa_fused_sdpa_p1_bf16(
    const device bfloat* Q [[buffer(0)]], const device bfloat* K0 [[buffer(1)]], const device bfloat* V0 [[buffer(2)]],
    const device int* idx [[buffer(3)]], const device int* row_lens [[buffer(4)]],
    device float* O_part [[buffer(5)]], device float* M_part [[buffer(6)]], device float* L_part [[buffer(7)]],
    constant QsaParams& p [[buffer(8)]],
    const device bfloat* K1 [[buffer(9)]], const device bfloat* V1 [[buffer(10)]], const device bfloat* K2 [[buffer(11)]],
    const device bfloat* V2 [[buffer(12)]], const device bfloat* K3 [[buffer(13)]], const device bfloat* V3 [[buffer(14)]],
    uint3 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg_pos [[threadgroup_position_in_grid]], uint3 tg_cnt [[threadgroups_per_grid]]
) {
    const bool m = (p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = m ? tg_pos.z : 0u;
    if (m && b >= p.block_topk) return;
    const QsaKvPtrs kv = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, QSA_P4(m, K0, K1, K2, K3), QSA_P4(m, V0, V1, V2, V3) };
    threadgroup half q_sh[8][256], sg_buf[2][8][8][32], p_sh[8][72];
    threadgroup float a_diag[8][8]; threadgroup uint src_t_sh[64], rescale_sh[8];
    const uint cap = m ? qsa_pick4(b, p.rot_dim, p.idx_hq, p.idx_head_dim, p.compress_ratio) : p.kv_capacity;
    if ((p.flags & QSA_FLAG_SPARSE_UNION4) != 0u) {
        const device uint* uc = reinterpret_cast<const device uint*>(row_lens);
        const uint b_past = m ? uc[4u + b] : p.past_len;
        qsa_sdpa_union4_impl<16u, 16u, false>(Q, kv, reinterpret_cast<const device uint2*>(idx), uc,
            O_part, M_part, L_part, p, b, b * p.seq_len, p.seq_len, b_past, cap, q_sh, sg_buf, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
        return;
    }
    qsa_sdpa_mma64_impl<false, true, 16u, 16u>(Q, kv, idx, row_lens, nullptr, nullptr, O_part, M_part, L_part,
        p, b * p.seq_len, p.seq_len, p.past_len, cap,
        q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
}

template <uint KB, uint VB>
kernel void qwen4_qsa_direct_sdpa_p1(
    const device bfloat* Q [[buffer(0)]], QSA_KV_PAIR(0, 1, 2, 3, 4, 5, 6),
    device float* O_part [[buffer(7)]], device float* M_part [[buffer(8)]], device float* L_part [[buffer(9)]],
    constant QsaParams& p [[buffer(10)]],
    QSA_KV_PAIR(1, 11, 12, 13, 14, 15, 16), QSA_KV_PAIR(2, 17, 18, 19, 20, 21, 22), QSA_KV_PAIR(3, 23, 24, 25, 26, 27, 28),
    constant QsaBatchMeta& bm [[buffer(29)]],
    uint3 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg_pos [[threadgroup_position_in_grid]], uint3 tg_cnt [[threadgroups_per_grid]]
) {
    const bool is_cascade = (p.flags & QSA_FLAG_CASCADE_PREFIX) != 0u;
    const bool has_sp_off = (p.flags & QSA_FLAG_SPLIT_OFFSET) != 0u;
    const bool m = !is_cascade && ((p.flags & QSA_FLAG_BATCH_MULTI) != 0u);
    const uint b = m ? tg_pos.z : 0u;
    if (m && b >= bm.batch) return;
    const uint seq_l = m ? bm.seq_len : p.seq_len, past = m ? bm.past_lens[b] : p.past_len;
    const uint cap = m ? bm.kv_caps[b] : p.kv_capacity, hkv = p.hkv ? p.hkv : Q4_QSA_HKV;
    const uint sp_off = has_sp_off ? bm._pad0 : 0u;
    const QsaKvPtrs kv = { QSA_P4(m, K_w0, K_w1, K_w2, K_w3), QSA_P4(m, K_s0, K_s1, K_s2, K_s3), QSA_P4(m, K_b0, K_b1, K_b2, K_b3),
                           QSA_P4(m, V_w0, V_w1, V_w2, V_w3), QSA_P4(m, V_s0, V_s1, V_s2, V_s3), QSA_P4(m, V_b0, V_b1, V_b2, V_b3), nullptr, nullptr };
    threadgroup uint tg_mem[4096];
    if (KB == 4u && VB == 4u && p.kv_mode == QSA_KV_MODE_TQ4)
        qsa_direct_dispatch_r<4u, 4u, true>(Q, kv, O_part, M_part, L_part, p, b * seq_l, seq_l, past, cap, hkv, sp_off, tg_mem, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
    else
        qsa_direct_dispatch_r<KB, VB, false>(Q, kv, O_part, M_part, L_part, p, b * seq_l, seq_l, past, cap, hkv, sp_off, tg_mem, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
}
#define QSA_DIRECT_P1(NAME, KB, VB) template [[host_name(#NAME)]] kernel void qwen4_qsa_direct_sdpa_p1<KB, VB>( \
    const device bfloat*, QSA_KV_PAIR_T, device float*, device float*, device float*, constant QsaParams&, \
    QSA_KV_PAIR_T, QSA_KV_PAIR_T, QSA_KV_PAIR_T, constant QsaBatchMeta&, uint3, uint, uint, uint3, uint3);
QSA_DIRECT_P1(qwen4_qsa_direct_sdpa_p1_q8, 8, 8)
QSA_DIRECT_P1(qwen4_qsa_direct_sdpa_p1_q4, 4, 4)
QSA_DIRECT_P1(qwen4_qsa_direct_sdpa_p1_q84, 8, 4)
#undef QSA_DIRECT_P1

// Coalesced 32-chain BF16 step helper (exact 0-ULP non-reassociated dot + online softmax).
static inline void qsa_chain32_accum(
    float4 qa, float4 qb, float4 ka, float4 kb, float4 va, float4 vb,
    thread float& m, thread float& sum, thread float4& oa, thread float4& ob
) {
    #pragma clang fp reassociate(off)
    float score = 0.0f;
    score += qa.x * ka.x; score += qa.y * ka.y; score += qa.z * ka.z; score += qa.w * ka.w;
    score += qb.x * kb.x; score += qb.y * kb.y; score += qb.z * kb.z; score += qb.w * kb.w;
    score = simd_sum(score);
    const float top = max(m, score), factor = fast::exp(m - top), weight = fast::exp(score - top);
    m = top; sum = sum * factor + weight;
    oa = oa * factor + weight * va; ob = ob * factor + weight * vb;
}

static inline void qsa_chain32_store(
    device float* O_part, device float* M_part, device float* L_part,
    uint head, uint sp, uint lane, float4 oa, float4 ob, float m, float sum
) {
    device float4* op = reinterpret_cast<device float4*>(O_part + (size_t(head) * 32ul + sp) * Q4_QSA_D);
    op[lane * 2u] = oa; op[lane * 2u + 1u] = ob;
    if (lane == 0u) { M_part[head * 32u + sp] = m; L_part[head * 32u + sp] = sum; }
}

kernel void qwen4_qsa_direct_sdpa_p1_bf16(
    const device bfloat* Q [[buffer(0)]], const device bfloat* K0 [[buffer(1)]], const device bfloat* V0 [[buffer(2)]],
    device float* O_part [[buffer(3)]],   device float* M_part [[buffer(4)]],    device float* L_part [[buffer(5)]],
    constant QsaParams& p [[buffer(6)]],
    const device bfloat* K1 [[buffer(7)]],  const device bfloat* V1 [[buffer(8)]],
    const device bfloat* K2 [[buffer(9)]],  const device bfloat* V2 [[buffer(10)]],
    const device bfloat* K3 [[buffer(11)]], const device bfloat* V3 [[buffer(12)]],
    constant QsaBatchMeta& bm [[buffer(13)]],
    uint3 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg_pos [[threadgroup_position_in_grid]], uint3 tg_cnt [[threadgroups_per_grid]]
) {
    const bool is_cascade = (p.flags & QSA_FLAG_CASCADE_PREFIX) != 0u;
    const bool has_sp_off = (p.flags & QSA_FLAG_SPLIT_OFFSET) != 0u;
    const bool multi = !is_cascade && ((p.flags & QSA_FLAG_BATCH_MULTI) != 0u);
    const uint b = multi ? tg_pos.z : 0u;
    if (multi && b >= bm.batch) return;
    const uint seq_l = multi ? bm.seq_len : p.seq_len, past = multi ? bm.past_lens[b] : p.past_len;
    const uint cap = multi ? bm.kv_caps[b] : p.kv_capacity, hkv = p.hkv ? p.hkv : Q4_QSA_HKV;
    const uint sp_off = has_sp_off ? bm._pad0 : 0u;
    const device bfloat* K = multi ? qsa_pick4(b, K0, K1, K2, K3) : K0;
    const device bfloat* V = multi ? qsa_pick4(b, V0, V1, V2, V3) : V0;

    if (!is_cascade && !has_sp_off && tg_cnt.x == 32u) {
        constexpr uint D = Q4_QSA_D;
        const uint sp = tg_pos.x, hq = hkv * Q4_QSA_GQA;
        const bool fused2 = (seq_l == 2u && tg_cnt.y == hkv);
        const uint kv = fused2 ? tg_pos.y : (tg_pos.y % hkv), row = fused2 ? 0u : (tg_pos.y / hkv);
        const uint head0 = (b * seq_l + row) * hq + kv * Q4_QSA_GQA + sg, head1 = head0 + hq;
        const uint len0 = min(cap, past + row + 1u), len1 = fused2 ? min(cap, past + 2u) : len0;
        const float scale = (p.attn_scale > 0.0f) ? p.attn_scale : 0.0625f;
        const float4 q0a = q4_ld_bf16x4(Q + head0 * D + lane * 8u) * scale, q0b = q4_ld_bf16x4(Q + head0 * D + lane * 8u + 4u) * scale;
        const float4 q1a = fused2 ? (q4_ld_bf16x4(Q + head1 * D + lane * 8u) * scale) : float4(0.0f), q1b = fused2 ? (q4_ld_bf16x4(Q + head1 * D + lane * 8u + 4u) * scale) : float4(0.0f);
        float4 o0a = float4(0.0f), o0b = float4(0.0f), o1a = float4(0.0f), o1b = float4(0.0f);
        float m0 = -FLT_MAX, sum0 = 0.0f, m1 = -FLT_MAX, sum1 = 0.0f;
        for (uint i = sp; i < len1; i += 32u) {
            const size_t off = (size_t(kv) * cap + i) * D + lane * 8u;
            const float4 ka = q4_ld_bf16x4(K + off), kb = q4_ld_bf16x4(K + off + 4u), va = q4_ld_bf16x4(V + off), vb = q4_ld_bf16x4(V + off + 4u);
            if (i < len0) qsa_chain32_accum(q0a, q0b, ka, kb, va, vb, m0, sum0, o0a, o0b);
            if (fused2)   qsa_chain32_accum(q1a, q1b, ka, kb, va, vb, m1, sum1, o1a, o1b);
        }
        qsa_chain32_store(O_part, M_part, L_part, head0, sp, lane, o0a, o0b, m0, sum0);
        if (fused2) qsa_chain32_store(O_part, M_part, L_part, head1, sp, lane, o1a, o1b, m1, sum1);
        return;
    }

    threadgroup uint tg_mem[4096];
    const QsaKvPtrs kv = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, K, V };
    qsa_direct_dispatch_r<16u, 16u, false>(Q, kv, O_part, M_part, L_part, p, b * seq_l, seq_l, past, cap, hkv, sp_off, tg_mem, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
}

template <uint KB, uint VB>
kernel void qwen4_qsa_fused_sdpa_sp(
    const device bfloat* Q [[buffer(0)]], QSA_KV_PAIR(0, 1, 2, 3, 4, 5, 6),
    const device int* idx [[buffer(7)]], const device int* row_lens [[buffer(8)]],
    const device bfloat* Gate [[buffer(9)]], device bfloat* Out [[buffer(10)]], constant QsaParams& p [[buffer(11)]],
    uint2 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const QsaKvPtrs kv = { K_w0, K_s0, K_b0, V_w0, V_s0, V_b0, nullptr, nullptr };
    threadgroup half q_sh[8][256], sg_buf[2][8][8][32], p_sh[8][72];
    threadgroup float a_diag[8][8]; threadgroup uint src_t_sh[64], rescale_sh[8];
    qsa_sdpa_mma64_dispatch<false, false, KB, VB>(Q, kv, idx, row_lens, Gate, Out, nullptr, nullptr, nullptr,
        p, 0u, p.seq_len, p.past_len, p.kv_capacity, q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh, tid2.x, sg, lane, tg_pos, uint2(1u, 1u));
}
#define QSA_FUSED_SP(NAME, KB, VB) template [[host_name(#NAME)]] kernel void qwen4_qsa_fused_sdpa_sp<KB, VB>( \
    const device bfloat*, QSA_KV_PAIR_T, const device int*, const device int*, const device bfloat*, device bfloat*, constant QsaParams&, uint2, uint, uint, uint2);
QSA_FUSED_SP(qwen4_qsa_fused_sdpa_sp_q8, 8, 8)
QSA_FUSED_SP(qwen4_qsa_fused_sdpa_sp_q4, 4, 4)
QSA_FUSED_SP(qwen4_qsa_fused_sdpa_sp_q84, 8, 4)
#undef QSA_FUSED_SP

kernel void qwen4_qsa_fused_sdpa_sp_bf16(
    const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]], const device bfloat* V [[buffer(2)]],
    const device int* idx [[buffer(3)]], const device int* row_lens [[buffer(4)]],
    const device bfloat* Gate [[buffer(5)]], device bfloat* Out [[buffer(6)]], constant QsaParams& p [[buffer(7)]],
    uint2 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const QsaKvPtrs kv = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, K, V };
    threadgroup half q_sh[8][256], sg_buf[2][8][8][32], p_sh[8][72];
    threadgroup float a_diag[8][8]; threadgroup uint src_t_sh[64], rescale_sh[8];
    qsa_sdpa_mma64_impl<false, false, 16u, 16u>(Q, kv, idx, row_lens, Gate, Out, nullptr, nullptr, nullptr,
        p, 0u, p.seq_len, p.past_len, p.kv_capacity, q_sh, sg_buf, p_sh, a_diag, src_t_sh, rescale_sh, tid2.x, sg, lane, tg_pos, uint2(1u, 1u));
}

static inline float qsa_gate_sig(bfloat g, bool fast_gate, uint kv_mode) {
    return fast_gate ? q4_sigmoid_fast(float(g))
        : (kv_mode == 0u ? float(q4_sigmoid_bf16(g)) : precise::divide(1.0f, 1.0f + fast::exp(-float(g))));
}

kernel void qwen4_qsa_fused_sdpa_p2_gated(
    const device float* O_part [[buffer(0)]], const device float* M_part [[buffer(1)]],
    const device float* L_part [[buffer(2)]], const device bfloat* Gate [[buffer(3)]],
    device bfloat* Out [[buffer(4)]],         constant QsaParams& p [[buffer(5)]],
    uint2 d2 [[thread_position_in_threadgroup]], uint2 tg_sz [[threads_per_threadgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    #pragma clang fp contract(off)
    constexpr uint D = Q4_QSA_D;
    const uint d = d2.x, hq = p.hq ? p.hq : Q4_QSA_HQ, lhq = tg_pos.y, n_sp = p.n_splits;
    if (lhq >= p.seq_len * hq || d >= D) return;
    const size_t out_row = size_t(lhq) * D, gate_row = (p.flags & QSA_FLAG_Q_INTERLEAVED_GATE) ? (size_t(lhq) * (2ul * D) + D) : out_row;

    if (p.kv_mode == Q4_KV_MODE_BF16 && n_sp == 32u) {
        threadgroup float o_tile[32][33];
        const uint lane = d & 31u, sg = d >> 5u, ml = lhq * 32u + lane;
        const float m = M_part[ml], weight = fast::exp(m - simd_max(m)), sum = simd_sum(L_part[ml] * weight);
        const size_t o_head_base = size_t(lhq) * 32ul * D;
        for (uint blk = 0u; blk < 8u; ++blk) {
            const uint col_blk = blk * 32u;
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) o_tile[sub * 8u + sg][lane] = O_part[o_head_base + size_t(sub * 8u + sg) * D + col_blk + lane];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rv[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) rv[i] = precise::divide(simd_sum(o_tile[lane][sg * 4u + i] * weight), sum);
            if (lane == 0u) {
                const uint cb = col_blk + sg * 4u; const device bfloat* gp = Gate + gate_row + cb;
                *reinterpret_cast<device bfloat4*>(Out + out_row + cb) = bfloat4(
                    bfloat(rv[0]) * q4_sigmoid_bf16(gp[0]), bfloat(rv[1]) * q4_sigmoid_bf16(gp[1]),
                    bfloat(rv[2]) * q4_sigmoid_bf16(gp[2]), bfloat(rv[3]) * q4_sigmoid_bf16(gp[3]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const size_t ml_base = size_t(lhq) * n_sp;
    const uint lane = d & 31u;
    float ws = 0.0f, l_tot = 0.0f, m_max = -INFINITY;
    if (n_sp <= 32u) {
        const float ms = (lane < n_sp) ? M_part[ml_base + lane] : -INFINITY, ls = (lane < n_sp) ? L_part[ml_base + lane] : 0.0f;
        m_max = simd_max(ms); ws = (lane < n_sp && ls > 0.0f) ? metal::fast::exp2(ms - m_max) : 0.0f; l_tot = simd_sum(ls * ws);
    } else {
        for (uint s = 0u; s < n_sp; ++s) m_max = max(m_max, M_part[ml_base + s]);
        for (uint s = 0u; s < n_sp; ++s) if (L_part[ml_base + s] > 0.0f) l_tot = fma(L_part[ml_base + s], metal::fast::exp2(M_part[ml_base + s] - m_max), l_tot);
    }
    const float inv_l = (l_tot > 0.0f) ? precise::divide(1.0f, l_tot) : 0.0f;
    const bool fast_gate = (p.seq_len > 2u) && !(p.flags & QSA_FLAG_DECODE_GATE);
    if (tg_sz.x == 64u && n_sp <= 32u) {
        if (d >= 64u) return;
        const uint d4 = d << 2u; float4 o_tot = float4(0.0f);
        for (uint s = 0u; s < n_sp; ++s) { const float w = simd_shuffle(ws, s); if (w != 0.0f) o_tot = fma(*reinterpret_cast<const device float4*>(O_part + (ml_base + s) * D + d4), w, o_tot); }
        const vec<bfloat, 4> gv = *reinterpret_cast<const device vec<bfloat, 4>*>(Gate + gate_row + d4);
        const float4 sc = o_tot * inv_l;
        *reinterpret_cast<device vec<bfloat, 4>*>(Out + out_row + d4) = vec<bfloat, 4>(
            bfloat(sc.x) * bfloat(qsa_gate_sig(gv.x, fast_gate, p.kv_mode)), bfloat(sc.y) * bfloat(qsa_gate_sig(gv.y, fast_gate, p.kv_mode)),
            bfloat(sc.z) * bfloat(qsa_gate_sig(gv.z, fast_gate, p.kv_mode)), bfloat(sc.w) * bfloat(qsa_gate_sig(gv.w, fast_gate, p.kv_mode)));
        return;
    }
    float o_tot = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        const float w = (n_sp <= 32u) ? simd_shuffle(ws, s) : ((L_part[ml_base + s] > 0.0f) ? metal::fast::exp2(M_part[ml_base + s] - m_max) : 0.0f);
        if (w != 0.0f) o_tot = fma(O_part[(ml_base + s) * D + d], w, o_tot);
    }
    Out[out_row + d] = bfloat(o_tot * inv_l) * bfloat(qsa_gate_sig(Gate[gate_row + d], fast_gate, p.kv_mode));
}

template <uint KB, uint VB>
kernel void qwen4_qsa_dense_prefill_sdpa(
    const device bfloat* Q [[buffer(0)]], QSA_KV_PAIR(0, 1, 2, 3, 4, 5, 6),
    const device bfloat* Gate [[buffer(7)]], device bfloat* Out [[buffer(8)]], constant QsaParams& p [[buffer(9)]],
    uint2 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const QsaKvPtrs kv = { K_w0, K_s0, K_b0, V_w0, V_s0, V_b0, nullptr, nullptr };
    threadgroup half q_sh[8][256], sg_buf[1][8][8][32], p_sh[8][512];
    qsa_sdpa_mma64_dispatch<true, false, KB, VB>(Q, kv, nullptr, nullptr, Gate, Out, nullptr, nullptr, nullptr,
        p, 0u, p.seq_len, p.past_len, p.kv_capacity, q_sh, sg_buf, p_sh,
        reinterpret_cast<threadgroup float (*)[8]>(&p_sh[0][64]), nullptr, reinterpret_cast<threadgroup uint*>(&p_sh[0][192]),
        tid2.x, sg, lane, tg_pos, uint2(1u, 1u));
}
#define QSA_DENSE_SDPA(NAME, KB, VB) template [[host_name(#NAME)]] kernel void qwen4_qsa_dense_prefill_sdpa<KB, VB>( \
    const device bfloat*, QSA_KV_PAIR_T, const device bfloat*, device bfloat*, constant QsaParams&, uint2, uint, uint, uint2);
QSA_DENSE_SDPA(qwen4_qsa_dense_prefill_sdpa_q8, 8, 8)
QSA_DENSE_SDPA(qwen4_qsa_dense_prefill_sdpa_q4, 4, 4)
QSA_DENSE_SDPA(qwen4_qsa_dense_prefill_sdpa_q84, 8, 4)
#undef QSA_DENSE_SDPA

kernel void qwen4_qsa_dense_prefill_sdpa_bf16(
    const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]], const device bfloat* V [[buffer(2)]],
    const device bfloat* Gate [[buffer(3)]], device bfloat* Out [[buffer(4)]], constant QsaParams& p [[buffer(5)]],
    uint2 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const QsaKvPtrs kv = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, K, V };
    threadgroup half q_sh[8][256], sg_buf[1][8][8][32], p_sh[8][512];
    qsa_sdpa_mma64_impl<true, false, 16u, 16u>(Q, kv, nullptr, nullptr, Gate, Out, nullptr, nullptr, nullptr,
        p, 0u, p.seq_len, p.past_len, p.kv_capacity, q_sh, sg_buf, p_sh,
        reinterpret_cast<threadgroup float (*)[8]>(&p_sh[0][64]), nullptr, reinterpret_cast<threadgroup uint*>(&p_sh[0][192]),
        tid2.x, sg, lane, tg_pos, uint2(1u, 1u));
}
#undef QSA_P4
#undef QSA_KV_PAIR
#undef QSA_KV_PAIR_T
