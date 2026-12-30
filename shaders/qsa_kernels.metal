#include "common.h"
#include <metal_atomic>
#include <metal_simdgroup>

// Unified Metal 4.0 (Apple7) QSA Kernels — 9 PSOs, set_bytes(0) GPU-Address Args:
//   1. qwen4_qsa_prep            : Q/K/V/IdxK/IdxQ prep + fused online KV quantize/write (all 5 modes, B=1..4)
//   2. qwen4_qsa_pool            : RingTail 4-tok block pooling + Quest 16-block page_bounds
//   3. qwen4_qsa_score           : Indexer scoring (small_l, tiled MMA, Quest pages/cands, dynamic SRAM)
//   4. qwen4_qsa_radix           : 2-pass 2048-bin top-K + union_verify_blocks dedup
//   5. qwen4_qsa_sdpa_direct_q8  : Apple7 padded-R1 Q8 Direct SDPA (exact FP32 MMA, split-K + cascade)
//   6. qwen4_qsa_sdpa_direct_tq4 : Apple7 padded-R1 TQ4 Direct SDPA (exact FP32 MMA, split-K + cascade)
//   7. qwen4_qsa_sdpa_prefill    : Dedicated double-buffered Dense Prefill SDPA (20 KiB SRAM, all 5 modes)
//   8. qwen4_qsa_sdpa_general    : Direct Q4/Q84/BF16 (+ 32-chain) + Sparse P1/Union4/SP (all 5 modes)
//   9. qwen4_qsa_sdpa_p2         : Split-K P2 online softmax merge + 128-bit output gate (+ BF16 32-chain)
// Hard invariants: uniform threadgroup_barrier only, FP32 accumulators everywhere, no *64 scaling, no NAX.

constant constexpr uint QSA_FLAG_NORM_ONES_CENTERED = 0x08u, QSA_FLAG_Q_INTERLEAVED_GATE = 0x10u;
constant constexpr uint QSA_FLAG_IDX_PACKED_QK = 0x20u, QSA_FLAG_BATCH_MULTI = 0x40u, QSA_FLAG_DECODE_GATE = 0x80u;
constant constexpr uint QSA_PREP_Q = 0x100u, QSA_PREP_K = 0x200u, QSA_PREP_KV_ONLY = 0x400u;
constant constexpr uint QSA_PREP_FUSE_KV = 0x800u, QSA_PREP_IDX_K = 0x1000u, QSA_PREP_IDX_Q = 0x2000u;
constant constexpr uint QSA_POOL_FLAG_PAGE_BOUNDS = 0x100u;
constant constexpr uint QSA_FLAG_SCORE_SMALL_L = 0x400u, QSA_FLAG_QUEST_SCORE_PAGES = 0x800u;
constant constexpr uint QSA_FLAG_QUEST_SCORE_CAND = 0x1000u, QSA_FLAG_QUEST_PAGE_TOPK = 0x2000u, QSA_FLAG_QUEST_CAND_TOPK = 0x4000u;
constant constexpr uint QSA_FLAG_CASCADE_PREFIX = 0x8000u, QSA_FLAG_SPLIT_OFFSET = 0x10000u;
constant constexpr uint QSA_FLAG_SPARSE_PFX_ONLY = 0x20000u, QSA_FLAG_SPARSE_SFX_ONLY = 0x40000u, QSA_FLAG_UNION_VERIFY_BLOCKS = 0x80000u;
constant constexpr uint QSA_FLAG_TREE_RAGGED = 0x100000u, QSA_FLAG_DIRECT_R2 = 0x200000u;
constant constexpr uint QSA_SDPA_MODE_DIRECT = 0u, QSA_SDPA_MODE_SPARSE_P1 = 1u, QSA_SDPA_MODE_SPARSE_UNION4 = 2u, QSA_SDPA_MODE_SPARSE_SP = 3u;
constant constexpr uint QSA_QUEST_PAGE_BLOCKS = 16u, QSA_QUEST_PAGE_ELEMS = 288u;
constant constexpr uint QSA_KV_MODE_Q4 = 4u, QSA_KV_MODE_Q8 = 8u, QSA_KV_MODE_TQ4 = 44u;
constant constexpr ulong QSA_TQ4_RADEMACHER = 0xD2A9634E5C1B8735ul;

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
    -2.73259f, -2.06902f, -1.61805f, -1.25623f, -0.94234f, -0.65676f, -0.38805f, -0.12840f,
     0.12840f,  0.38805f,  0.65676f,  0.94234f,  1.25623f,  1.61805f,  2.06902f,  2.73259f
};

constant float QSA_INV_FREQ_64_1E7[32] = {
    1.000000000e+0f, 6.042964458e-1f, 3.651741445e-1f, 2.206733972e-1f, 1.333521456e-1f, 8.058422059e-2f, 4.869675264e-2f, 2.942727320e-2f,
    1.778279431e-2f, 1.074607857e-2f, 6.493816152e-3f, 3.924189601e-3f, 2.371373819e-3f, 1.433012658e-3f, 8.659643354e-4f, 5.232990952e-4f,
    3.162277862e-4f, 1.910952997e-4f, 1.154782076e-4f, 6.978305464e-5f, 4.216964953e-5f, 2.548296652e-5f, 1.539926416e-5f, 9.305720596e-6f,
    5.623413472e-6f, 3.398208264e-6f, 2.053524895e-6f, 1.240937763e-6f, 7.498942409e-7f, 4.531583215e-7f, 2.738419767e-7f, 1.654817083e-7f
};

// --- 16-Byte-Aligned Metal 4 GPU-Address-in-Params Argument Structs ---

struct alignas(16) QsaBatchMeta      { uint32_t batch, seq_len, past_lens[4], kv_caps[4], aux0, aux1; };
struct alignas(16) QsaPoolIdxKParams { uint32_t num_new_blocks, dst_block_start, raw_start_idx, raw_capacity, compress_ratio, idx_head_dim, rot_dim, flags; float rms_eps, rope_theta; uint32_t batch_cnt, _pad1; };
struct alignas(16) QsaPoolBatchMeta  { uint32_t num_new[4], dst_start[4], raw_start[4], raw_cap[4]; };

struct alignas(16) QsaPrepArgs {
    const device bfloat *q_raw, *k_raw, *v_raw, *q_norm_w, *k_norm_w, *idx_q_norm_w;
    const device int* pos_ids; device bfloat *q_out, *k_out; const device bfloat* idx_qk; device bfloat* iq_out; uint64_t _rsv0;
    device bfloat* raw_k[4]; device int* raw_p[4]; device uint* k_w[4]; device bfloat *k_s[4], *k_b[4];
    device uint* v_w[4]; device bfloat *v_s[4], *v_b[4]; QsaBatchMeta kv_bm, idx_bm; QsaParams p; uint32_t row_offs[4], lane_lens[4];
};
struct alignas(16) QsaPoolArgs { const device bfloat* raw_k[4]; const device int* raw_p[4]; device bfloat* dst[4]; const device bfloat* k_norm_w; uint64_t _rsv0; QsaPoolIdxKParams p; QsaPoolBatchMeta pbm; };
struct alignas(16) QsaScoreArgs { const device bfloat* iq; device uint* order_keys; const device int* page_ids; uint64_t _rsv0; const device bfloat *pk[4], *pool[4]; QsaBatchMeta bm; QsaParams p; };
struct alignas(16) QsaRadixArgs { const device uint* order_keys; device int *tokens, *row_lens; const device int* page_ids; QsaBatchMeta bm; QsaParams p; };
struct alignas(16) QsaSdpaArgs {
    const device bfloat* Q; const device int *idx, *row_lens; const device bfloat* Gate; device bfloat* Out;
    device float *O_part, *M_part, *L_part; const device uint* k_w[4]; const device bfloat *k_s[4], *k_b[4];
    const device uint* v_w[4]; const device bfloat *v_s[4], *v_b[4]; QsaBatchMeta bm; QsaParams p;
    uint32_t row_offs[4], lane_lens[4]; uint64_t tree_masks[4];
};
struct alignas(16) QsaP2Args { const device float *O_part, *M_part, *L_part; const device bfloat* Gate; device bfloat* Out; uint64_t _rsv0; QsaParams p; };
static_assert(sizeof(QsaBatchMeta) == 48u && sizeof(QsaPoolIdxKParams) == 48u && sizeof(QsaPoolBatchMeta) == 64u, "QSA meta size");
static_assert(sizeof(QsaPrepArgs) == 560u && sizeof(QsaPoolArgs) == 224u && sizeof(QsaScoreArgs) == 224u, "QSA args size 1");
static_assert(sizeof(QsaRadixArgs) == 160u && sizeof(QsaSdpaArgs) == 448u && sizeof(QsaP2Args) == 128u, "QSA args size 2");

struct QsaKvPtrs {
    const device uint* kw; const device bfloat *ks, *kb; const device uint* vw; const device bfloat *vs, *vb;
    const device bfloat *k_bf, *v_bf;
};
static inline QsaKvPtrs qsa_kv_ptrs_lane(constant QsaSdpaArgs& a, uint b) {
    return { a.k_w[b], a.k_s[b], a.k_b[b], a.v_w[b], a.v_s[b], a.v_b[b],
             reinterpret_cast<const device bfloat*>(a.k_w[b]), reinterpret_cast<const device bfloat*>(a.v_w[b]) };
}

// --- Shared Math Primitives: RoPE, FWHT-64 / TQ4, Quantizer, Gate, KV Dequant ---

static inline float qsa_inv_freq(uint idx, uint rot_dim, float theta) {
    return (rot_dim == 64u && theta == 1e7f) ? QSA_INV_FREQ_64_1E7[idx] : (1.0f / metal::precise::pow(theta, float(2u * idx) / float(rot_dim)));
}
static inline half4 qsa_ld_bf16x4_h(const device bfloat* p) { return q4_clamp_h4(q4_ld_bf16x4(p)); }
template <bool DENSE> static inline half4 qsa_tile_kv(float4 v) {
#pragma clang fp contract(off)
    return DENSE ? q4_clamp_h4(float4(bfloat4(v))) : q4_clamp_h4(v);
}
static inline uint  qsa_order_key(float score) { return ((as_type<uint>(score) & 0x7FFFFFFFu) > 0x7F800000u) ? 0xFFFFFFFFu : as_type<uint>(score); }
static inline float qsa_relu_nan(float v) { return ((as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u) ? v : (v > 0.0f ? v : 0.0f); }
static inline float qsa_gate_sig(bfloat g, bool fast_gate, uint kv_mode) {
    return fast_gate ? q4_sigmoid_fast(float(g)) : (kv_mode == 0u ? float(q4_sigmoid_bf16(g)) : precise::divide(1.0f, 1.0f + fast::exp(-float(g))));
}

static inline void qsa_apply_gate8_st(float4 s0, float4 s1, const device bfloat* gp, device bfloat* op, bool fast_g, uint kv_mode) {
    const uint4 graw = *reinterpret_cast<const device uint4*>(gp);
    const vec<bfloat, 4> g0 = as_type<vec<bfloat, 4>>(graw.xy), g1 = as_type<vec<bfloat, 4>>(graw.zw);
    const vec<bfloat, 4> o0(bfloat(s0.x) * bfloat(qsa_gate_sig(g0.x, fast_g, kv_mode)), bfloat(s0.y) * bfloat(qsa_gate_sig(g0.y, fast_g, kv_mode)),
                            bfloat(s0.z) * bfloat(qsa_gate_sig(g0.z, fast_g, kv_mode)), bfloat(s0.w) * bfloat(qsa_gate_sig(g0.w, fast_g, kv_mode)));
    const vec<bfloat, 4> o1(bfloat(s1.x) * bfloat(qsa_gate_sig(g1.x, fast_g, kv_mode)), bfloat(s1.y) * bfloat(qsa_gate_sig(g1.y, fast_g, kv_mode)),
                            bfloat(s1.z) * bfloat(qsa_gate_sig(g1.z, fast_g, kv_mode)), bfloat(s1.w) * bfloat(qsa_gate_sig(g1.w, fast_g, kv_mode)));
    *reinterpret_cast<device uint4*>(op) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
}

static inline void qsa_fwht64(thread float& a, thread float& b, uint lane) {
    const float t0 = a + b, t1 = a - b; a = t0; b = t1;
    #pragma unroll
    for (uint bit = 1u; bit <= 16u; bit <<= 1u) {
        const float pa = simd_shuffle_xor(a, bit), pb = simd_shuffle_xor(b, bit);
        const bool hi = (lane & bit) != 0u;
        a = hi ? (pa - a) : (a + pa); b = hi ? (pb - b) : (b + pb);
    }
    a *= 0.125f; b *= 0.125f;
}
static inline void qsa_tq4_rad(thread float& a, thread float& b, uint lane) {
    if (((QSA_TQ4_RADEMACHER >> (lane * 2u)) & 1ul) != 0ul) a = -a;
    if (((QSA_TQ4_RADEMACHER >> (lane * 2u + 1u)) & 1ul) != 0ul) b = -b;
}
static inline void qsa_tq4_fwd64(thread float& a, thread float& b, uint lane) { qsa_tq4_rad(a, b, lane); qsa_fwht64(a, b, lane); }
static inline void qsa_tq4_inv64(thread float& a, thread float& b, uint lane) { qsa_fwht64(a, b, lane); qsa_tq4_rad(a, b, lane); }

static inline uint qsa_tq4_quant_scalar(float z) {
    const float az = metal::abs(z);
    const uint mag = (az < 1.09929f) ? ((az < 0.52241f) ? ((az < 0.25823f) ? 0u : 1u) : ((az < 0.79955f) ? 2u : 3u))
                                     : ((az < 1.84354f) ? ((az < 1.43714f) ? 4u : 5u) : ((az < 2.40081f) ? 6u : 7u));
    return (z >= 0.0f) ? (8u + mag) : (7u - mag);
}
static inline void qsa_store_q4_packed(device uint* dst_w, size_t tok_slot, uint g, uint lane, uint q0, uint q1) {
    const uint p0 = q0 | (q1 << 4u), p1 = simd_shuffle_down(p0, 1u), p2 = simd_shuffle_down(p0, 2u), p3 = simd_shuffle_down(p0, 3u);
    if ((lane & 3u) == 0u) dst_w[tok_slot * 32ul + size_t(g) * 8ul + (lane >> 2u)] = p0 | (p1 << 8u) | (p2 << 16u) | (p3 << 24u);
}

template <uint BITS, bool IS_TQ4 = false>
static inline void qsa_kv_quant_g64(float x0, float x1, device uint* dst_w, device bfloat* dst_s, device bfloat* dst_b, size_t tok_slot, uint g, uint lane) {
    x0 = ((as_type<uint>(x0) & 0x7f800000u) == 0x7f800000u) ? 0.0f : x0;
    x1 = ((as_type<uint>(x1) & 0x7f800000u) == 0x7f800000u) ? 0.0f : x1;
    if (IS_TQ4) {
        qsa_tq4_fwd64(x0, x1, lane);
        const float max_a = simd_max(max(metal::abs(x0), metal::abs(x1)));
        if (max_a <= 1e-30f) { qsa_store_q4_packed(dst_w, tok_slot, g, lane, 8u, 8u); if (lane == 0u) dst_s[tok_slot * 4ul + g] = bfloat(0.0f); return; }
        const bool huge = (max_a > 1e30f);
        const float pre = huge ? 1.52587890625e-5f : 1.0f, post = huge ? 65536.0f : 1.0f;
        const float max_s = max_a * pre, inv_max = precise::divide(1.0f, max_s);
        const float u0 = (x0 * pre) * inv_max, u1 = (x1 * pre) * inv_max;
        const float sigma_u = metal::sqrt(simd_sum(fma(u0, u0, u1 * u1)) * 0.015625f);
        const float cands[4] = { sigma_u * 0.88f, sigma_u, 0.36595318f, 0.30769231f };
        float best_sc = 0.0f; uint bq0 = 8u, bq1 = 8u; bfloat bsc_bf = bfloat(0.0f);
        #pragma unroll
        for (uint ci = 0u; ci < 4u; ++ci) {
            const float inv_c = precise::divide(1.0f, max(cands[ci], 1e-6f));
            const uint q0 = qsa_tq4_quant_scalar(u0 * inv_c), q1 = qsa_tq4_quant_scalar(u1 * inv_c);
            const float c0 = QSA_TQ4_CENT[q0], c1 = QSA_TQ4_CENT[q1];
            const float uc = simd_sum(fma(u0, c0, u1 * c1)), cc = simd_sum(fma(c0, c0, c1 * c1));
            const bfloat sbf = bfloat((cc > 0.0f) ? ((precise::divide(uc, cc) * max_s) * post) : 0.0f);
            const float su = (float(sbf) * pre) * inv_max, score = su * fma(-su, cc, 2.0f * uc);
            if (ci == 0u || score > best_sc) { best_sc = score; bq0 = q0; bq1 = q1; bsc_bf = sbf; }
        }
        qsa_store_q4_packed(dst_w, tok_slot, g, lane, bq0, bq1);
        if (lane == 0u) dst_s[tok_slot * 4ul + g] = bsc_bf;
        return;
    }
    constexpr uint N_BINS = (1u << BITS) - 1u;
    const float lo = simd_min(min(x0, x1)), hi = simd_max(max(x0, x1));
    const bfloat sc_bf = bfloat(max(precise::divide(0.5f * hi - 0.5f * lo, 0.5f * float(N_BINS)), 1e-7f)), bi_bf = bfloat(lo);
    const float sc = q4_bf16_to_f32(as_type<ushort>(sc_bf)), bi = q4_bf16_to_f32(as_type<ushort>(bi_bf));
    const uint q0 = uint(clamp(metal::round(metal::precise::divide(0.5f * x0 - 0.5f * bi, 0.5f * sc)), 0.0f, float(N_BINS))) & N_BINS;
    const uint q1 = uint(clamp(metal::round(metal::precise::divide(0.5f * x1 - 0.5f * bi, 0.5f * sc)), 0.0f, float(N_BINS))) & N_BINS;
    if (BITS == 8u) {
        const uint pair = q0 | (q1 << 8u), hi_p = simd_shuffle_down(pair, 1u);
        if ((lane & 1u) == 0u) dst_w[tok_slot * 64ul + size_t(g) * 16ul + (lane >> 1u)] = pair | (hi_p << 16u);
    } else { qsa_store_q4_packed(dst_w, tok_slot, g, lane, q0, q1); }
    if (lane == 0u) { dst_s[tok_slot * 4ul + g] = sc_bf; dst_b[tok_slot * 4ul + g] = bi_bf; }
}

static inline void qsa_kv_quant_u2(uint kv_mode, bool is_v, uint2 u2, device uint* dw, device bfloat* ds, device bfloat* db, size_t slot, uint lid, uint sg, uint lane) {
    if (kv_mode == Q4_KV_MODE_BF16) { *reinterpret_cast<device uint2*>(reinterpret_cast<device bfloat*>(dw) + slot * Q4_QSA_D + lid * 4u) = u2; return; }
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        const uint g = sg * 2u + it;
        const uint2 p2 = simd_shuffle(u2, ushort(it * 16u + (lane >> 1u)));
        const vec<bfloat, 2> x01 = as_type<vec<bfloat, 2>>((lane & 1u) ? p2.y : p2.x);
        if (kv_mode == QSA_KV_MODE_TQ4) qsa_kv_quant_g64<4u, true>(float(x01.x), float(x01.y), dw, ds, db, slot, g, lane);
        else if (kv_mode == QSA_KV_MODE_Q8 || (!is_v && kv_mode == Q4_KV_MODE_Q84)) qsa_kv_quant_g64<8u, false>(float(x01.x), float(x01.y), dw, ds, db, slot, g, lane);
        else qsa_kv_quant_g64<4u, false>(float(x01.x), float(x01.y), dw, ds, db, slot, g, lane);
    }
}

template <bool USE_FMA>
static inline bfloat4 qsa_reg_mrope64_x4(bfloat4 bn, float pos, uint rot_dim, float theta, uint lane) {
    const uint2 pt_u2 = simd_shuffle_xor(as_type<uint2>(bn), 8u);
    if (lane >= 16u) return bn;
    {
        #pragma clang fp contract(off)
        const bool hi_h = (lane >= 8u); const uint slot0 = (lane & 7u) * 4u;
        const float4 mv = float4(bn), pv = float4(as_type<bfloat4>(pt_u2)); float4 out_f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const float ang = pos * qsa_inv_freq(slot0 + k, rot_dim, theta), c = metal::cos(ang), s = metal::sin(ang);
            out_f[k] = hi_h ? (USE_FMA ? fma(mv[k], c, pv[k] * s) : (mv[k] * c + pv[k] * s))
                            : (USE_FMA ? fma(mv[k], c, -pv[k] * s) : (mv[k] * c - pv[k] * s));
        }
        return bfloat4(out_f);
    }
}

static inline bool qsa_prep_locate_lane(constant QsaPrepArgs& a, uint flags, uint t, constant QsaBatchMeta& bm, thread uint& b, thread uint& dst_l) {
    if ((flags & QSA_FLAG_TREE_RAGGED) != 0u) {
        for (uint i = 0u, nb = min(bm.batch, 4u); i < nb; ++i)
            if (t >= a.row_offs[i] && t < a.row_offs[i] + a.lane_lens[i]) { b = i; dst_l = t - a.row_offs[i]; return true; }
        return false;
    }
    const bool m = (flags & QSA_FLAG_BATCH_MULTI) != 0u; const uint sl = m ? bm.seq_len : a.p.seq_len;
    b = m ? (t / sl) : 0u; dst_l = m ? (t % sl) : t; return !m || (b < bm.batch);
}

// --- PSO 1: qwen4_qsa_prep (TG=64, 8 B SRAM, 1 barrier, all 5 KV modes, B=1..4) ---

kernel void qwen4_qsa_prep(
    constant QsaPrepArgs& a [[buffer(0)]], uint2 lid2 [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    constexpr uint D = Q4_QSA_D, D_IDX = Q4_QSA_IDX_D;
    const uint lid = lid2.x, h = tg_pos.x, t = tg_pos.y, flags = a.p.flags;
    if (t >= a.p.seq_len) return;
    const uint hq = a.p.hq ? a.p.hq : Q4_QSA_HQ, hkv = a.p.hkv ? a.p.hkv : Q4_QSA_HKV;
    const uint idx_hq = a.p.idx_hq ? a.p.idx_hq : Q4_QSA_IDX_HQ, rot_dim = a.p.rot_dim ? a.p.rot_dim : Q4_QSA_ROT;
    const float eps = (a.p.rms_eps > 0.0f) ? a.p.rms_eps : Q4_RMS_EPS, theta = (a.p.rope_theta > 0.0f) ? a.p.rope_theta : 1e7f;
    const float w_off = (flags & QSA_FLAG_NORM_ONES_CENTERED) ? 0.0f : 1.0f;
    const bool do_q = (flags & QSA_PREP_Q) != 0u, do_k = (flags & QSA_PREP_K) != 0u, kv_only = (flags & QSA_PREP_KV_ONLY) != 0u;
    const bool fuse_kv = (flags & QSA_PREP_FUSE_KV) != 0u, do_ik = (flags & QSA_PREP_IDX_K) != 0u, do_iq = (flags & QSA_PREP_IDX_Q) != 0u;
    const uint k_beg = do_q ? hq : 0u, v_beg = k_beg + ((do_k || kv_only) ? hkv : 0u);
    const uint ik_beg = v_beg + ((fuse_kv || kv_only) ? hkv : 0u), iq_beg = ik_beg + (do_ik ? 1u : 0u);
    if (h >= iq_beg + (do_iq ? idx_hq : 0u)) return;

    if ((kv_only && h >= k_beg && h < ik_beg) || (fuse_kv && h >= v_beg && h < ik_beg)) {
        const bool is_v = (h >= v_beg); const uint h_kv = is_v ? (h - v_beg) : (h - k_beg); uint b = 0u, dst_l = 0u;
        if (!qsa_prep_locate_lane(a, flags, t, a.kv_bm, b, dst_l)) return;
        const size_t slot = size_t(h_kv) * a.kv_bm.kv_caps[b] + size_t(a.kv_bm.past_lens[b] + dst_l);
        const uint2 u2 = *reinterpret_cast<const device uint2*>((is_v ? a.v_raw : a.k_raw) + (size_t(t) * hkv + h_kv) * D + lid * 4u);
        qsa_kv_quant_u2(a.p.kv_mode, is_v, u2, is_v ? a.v_w[b] : a.k_w[b], is_v ? a.v_s[b] : a.k_s[b], is_v ? a.v_b[b] : a.k_b[b], slot, lid, sg, lane);
        return;
    }
    if (do_ik && h == ik_beg) {
        uint b = 0u, dst_l = 0u; if (!qsa_prep_locate_lane(a, flags, t, a.idx_bm, b, dst_l)) return;
        uint dst_slot = a.idx_bm.past_lens[b] + dst_l; if (a.idx_bm.kv_caps[b] > 0u) dst_slot %= a.idx_bm.kv_caps[b];
        const size_t src_row = ((flags & QSA_FLAG_IDX_PACKED_QK) ? (size_t(t) * (idx_hq + 1u) + idx_hq) : size_t(t)) * D_IDX;
        if (lid < 32u) *reinterpret_cast<device ushort4*>(a.raw_k[b] + size_t(dst_slot) * D_IDX + lid * 4u) = *reinterpret_cast<const device ushort4*>(a.idx_qk + src_row + lid * 4u);
        if (lid == 0u) a.raw_p[b][dst_slot] = a.pos_ids[t];
        return;
    }
    threadgroup float local_sums[2];
    if (do_iq && h >= iq_beg) {
        const uint iq_h = h - iq_beg, in_h = (flags & QSA_FLAG_IDX_PACKED_QK) ? (idx_hq + 1u) : idx_hq, d0 = lid * 2u;
        const vec<bfloat, 2> x01 = *reinterpret_cast<const device vec<bfloat, 2>*>(a.idx_qk + (size_t(t) * in_h + iq_h) * D_IDX + d0);
        const float x0 = float(x01.x), x1 = float(x01.y);
        const float ssum = simd_sum(x0 * x0 + x1 * x1);
        if (lane == 0u) local_sums[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = metal::precise::rsqrt((local_sums[0] + local_sums[1]) / float(D_IDX) + eps);
        const vec<bfloat, 2> w01 = *reinterpret_cast<const device vec<bfloat, 2>*>(a.idx_q_norm_w + d0);
        vec<bfloat, 2> bn(bfloat((float(w01.x) + w_off) * (x0 * inv_rms)), bfloat((float(w01.y) + w_off) * (x1 * inv_rms)));
        if (sg == 0u) {
            #pragma clang fp contract(off)
            const uint pt_u = simd_shuffle_xor(as_type<uint>(bn), 16u);
            const bool hi_h = (lane >= 16u); const uint slot0 = (lane & 15u) * 2u;
            const vec<bfloat, 2> pv = as_type<vec<bfloat, 2>>(pt_u); const float pos = float(a.pos_ids[t]);
            const float a0 = pos * qsa_inv_freq(slot0, rot_dim, theta), a1 = pos * qsa_inv_freq(slot0 + 1u, rot_dim, theta);
            const float c0 = metal::cos(a0), s0 = metal::sin(a0), c1 = metal::cos(a1), s1 = metal::sin(a1);
            const float m0 = float(bn.x), m1 = float(bn.y), p0 = float(pv.x), p1 = float(pv.y);
            bn = vec<bfloat, 2>(bfloat(hi_h ? (m0 * c0 + p0 * s0) : (m0 * c0 - p0 * s0)), bfloat(hi_h ? (m1 * c1 + p1 * s1) : (m1 * c1 - p1 * s1)));
        }
        *reinterpret_cast<device vec<bfloat, 2>*>(a.iq_out + (size_t(t) * idx_hq + iq_h) * D_IDX + d0) = bn;
        return;
    }
    const bool is_q = (do_q && h < k_beg); const uint h_kv = h - k_beg, base_d = lid * 4u;
    const uint q_str = (flags & QSA_FLAG_Q_INTERLEAVED_GATE) ? (2u * D) : D;
    const float4 tx = q4_ld_bf16x4((is_q ? (a.q_raw + (size_t(t) * hq + h) * q_str) : (a.k_raw + (size_t(t) * hkv + h_kv) * D)) + base_d);
    const float ssum = simd_sum(((tx.x * tx.x + tx.y * tx.y) + tx.z * tx.z) + tx.w * tx.w);
    if (lane == 0u) local_sums[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = metal::precise::rsqrt((local_sums[0] + local_sums[1]) / float(D) + eps);
    bfloat4 bn = bfloat4((q4_ld_bf16x4((is_q ? a.q_norm_w : a.k_norm_w) + base_d) + w_off) * (tx * inv_rms));
    if (sg == 0u) bn = qsa_reg_mrope64_x4<true>(bn, float(a.pos_ids[t]), rot_dim, theta, lane);
    if (!is_q && fuse_kv) {
        uint b = 0u, dst_l = 0u;
        if (!qsa_prep_locate_lane(a, flags, t, a.kv_bm, b, dst_l)) return;
        const size_t slot = size_t(h_kv) * a.kv_bm.kv_caps[b] + size_t(a.kv_bm.past_lens[b] + dst_l);
        qsa_kv_quant_u2(a.p.kv_mode, false, as_type<uint2>(bn), a.k_w[b], a.k_s[b], a.k_b[b], slot, lid, sg, lane);
        return;
    }
    *reinterpret_cast<device bfloat4*>((is_q ? (a.q_out + (size_t(t) * hq + h) * D) : (a.k_out + (size_t(t) * hkv + h_kv) * D)) + base_d) = bn;
}

// --- PSO 2: qwen4_qsa_pool (TG=32, 0 SRAM, 0 barriers) ---

static inline bfloat qsa_page_bounds(const device bfloat* kp0, uint b_cnt, uint lane, thread float (&mn)[4], thread float (&mx)[4]) {
    constexpr uint D_IDX = Q4_QSA_IDX_D;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) mn[i] = mx[i] = float(kp0[lane + i * 32u]);
    float rmax2 = fma(mn[0], mn[0], mn[1] * mn[1]);
    for (uint j = 1u; j < b_cnt; ++j) {
        const device bfloat* kp = kp0 + size_t(j) * D_IDX; float kv[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) { kv[i] = float(kp[lane + i * 32u]); mn[i] = min(mn[i], kv[i]); mx[i] = max(mx[i], kv[i]); }
        rmax2 = max(rmax2, fma(kv[0], kv[0], kv[1] * kv[1]));
    }
    const uint rb = as_type<uint>(metal::sqrt(rmax2));
    return as_type<bfloat>((rb == 0u || (rb & 0x7F800000u) == 0x7F800000u) ? ushort(rb >> 16u) : ushort((rb + 0xFFFFu) >> 16u));
}

kernel void qwen4_qsa_pool(constant QsaPoolArgs& a [[buffer(0)]], uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]) {
    constexpr uint D_IDX = Q4_QSA_IDX_D;
    const bool m = (a.p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint b = m ? tg_pos.y : 0u, blk_rel = tg_pos.x;
    if ((m && b >= a.p.batch_cnt) || blk_rel >= (m ? a.pbm.num_new[b] : a.p.num_new_blocks)) return;
    const uint dst_s = m ? a.pbm.dst_start[b] : a.p.dst_block_start, raw_s = m ? a.pbm.raw_start[b] : a.p.raw_start_idx;
    if ((a.p.flags & QSA_POOL_FLAG_PAGE_BOUNDS) != 0u) {
        const uint pblk = a.p.compress_ratio ? a.p.compress_ratio : QSA_QUEST_PAGE_BLOCKS, pg = dst_s + blk_rel, bb = pg * pblk;
        if (bb >= raw_s) return;
        float mn[4], mx[4];
        const bfloat rmax = qsa_page_bounds(a.raw_k[b] + size_t(bb) * D_IDX, min(pblk, raw_s - bb), lane, mn, mx);
        device bfloat* dst = a.dst[b] + size_t(pg) * QSA_QUEST_PAGE_ELEMS;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) { dst[lane + i * 32u] = bfloat(mn[i]); dst[128u + lane + i * 32u] = bfloat(mx[i]); }
        dst[256u + lane] = rmax;
        return;
    }
    const uint rcap = m ? a.pbm.raw_cap[b] : a.p.raw_capacity, ratio = a.p.compress_ratio ? a.p.compress_ratio : Q4_QSA_IDX_RATIO;
    const uint brs = raw_s + blk_rel * ratio, base_d = lane * 4u; float4 s(0.0f);
    for (uint c = 0u; c < ratio; ++c) { uint rt = brs + c; if (rcap > 0u) rt %= rcap; s += q4_ld_bf16x4(a.raw_k[b] + size_t(rt) * D_IDX + base_d); }
    const float4 mv = float4(bfloat4(s * (1.0f / float(ratio))));
    const float acc = ((mv.x * mv.x + mv.y * mv.y) + mv.z * mv.z) + mv.w * mv.w;
    const float inv_rms = metal::precise::rsqrt(simd_sum(acc) / float(D_IDX) + ((a.p.rms_eps > 0.0f) ? a.p.rms_eps : Q4_RMS_EPS));
    bfloat4 bn = bfloat4((q4_ld_bf16x4(a.k_norm_w + base_d) + ((a.p.flags & QSA_FLAG_NORM_ONES_CENTERED) ? 0.0f : 1.0f)) * (mv * inv_rms));
    bn = qsa_reg_mrope64_x4<false>(bn, float(a.raw_p[b][(rcap > 0u) ? (brs % rcap) : brs]),
        a.p.rot_dim ? a.p.rot_dim : Q4_QSA_ROT, (a.p.rope_theta > 0.0f) ? a.p.rope_theta : 1e7f, lane);
    *reinterpret_cast<device bfloat4*>(a.dst[b] + size_t(dst_s + blk_rel) * D_IDX + base_d) = bn;
}

// --- PSO 3: qwen4_qsa_score (Dynamic [[threadgroup(0)]] SRAM, all 4 scoring modes) ---

static inline void qsa_quest_mid_rad(const thread float (&mn)[4], const thread float (&mx)[4], thread float (&mid)[4], thread float (&rad)[4]) {
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { mid[i] = 0.5f * (mn[i] + mx[i]); rad[i] = ((i < 2u) ? 0.5f : 0.075f) * (mx[i] - mn[i]); }
}
static inline uint qsa_score_key4(float a0, float a1, float a2, float a3, float div) {
    return qsa_order_key(metal::precise::divide(((qsa_relu_nan(a0) + qsa_relu_nan(a1)) + qsa_relu_nan(a2)) + qsa_relu_nan(a3), div));
}

kernel void qwen4_qsa_score(
    constant QsaScoreArgs& a [[buffer(0)]], threadgroup uint* tg_mem [[threadgroup(0)]],
    uint2 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    constexpr uint H = Q4_QSA_IDX_HQ, D_IDX = Q4_QSA_IDX_D;
    const uint tid = tid2.x, flags = a.p.flags; const bool m = (flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const float div = (a.p.idx_divisor > 0.0f) ? a.p.idx_divisor : 11.313708498984761f;

    if ((flags & QSA_FLAG_SCORE_SMALL_L) != 0u) {
        const uint sb = m ? tg_pos.y : 0u; if (m && sb >= a.bm.batch) return;
        const uint rows = min(m ? a.bm.seq_len : a.p.seq_len, 4u), str_b = a.p.max_blocks, max_b = m ? a.bm.kv_caps[sb] : str_b;
        if (!rows || !max_b) return;
        const device bfloat *iq_s = a.iq + size_t(sb) * rows * H * D_IDX, *pk = a.pk[sb];
        device uint* ok_s = a.order_keys + size_t(sb) * rows * str_b;
        if (rows <= 2u) {
            threadgroup float (*tq)[D_IDX] = reinterpret_cast<threadgroup float (*)[D_IDX]>(tg_mem);
            for (uint i = tid; i < ((rows * H * D_IDX) >> 2u); i += 256u)
                *reinterpret_cast<threadgroup float4*>(&tq[i >> 5u][(i & 31u) << 2u]) = q4_ld_bf16x4(iq_s + size_t(i >> 5u) * D_IDX + ((i & 31u) << 2u));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint b = tg_pos.x * 256u + tid; if (b >= max_b) return;
            const device bfloat* kp = pk + size_t(b) * D_IDX; float ac[2][4] = {{0,0,0,0},{0,0,0,0}};
            for (uint d = 0u; d < D_IDX; d += 4u) {
                const float4 kv = q4_ld_bf16x4(kp + d);
                #pragma unroll
                for (uint h = 0u; h < 4u; ++h) { ac[0][h] += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[h][d])); if (rows == 2u) ac[1][h] += dot(kv, *reinterpret_cast<const threadgroup float4*>(&tq[4u + h][d])); }
            }
            for (uint r = 0u; r < rows; ++r) ok_s[size_t(r) * str_b + b] = qsa_score_key4(ac[r][0], ac[r][1], ac[r][2], ac[r][3], div);
            return;
        }
        threadgroup half (*q_sh)[D_IDX] = reinterpret_cast<threadgroup half (*)[D_IDX]>(tg_mem);
        threadgroup half (*k_sh)[8][8][32] = reinterpret_cast<threadgroup half (*)[8][8][32]>(tg_mem + 1024u);
        const uint tot_q4 = (rows * H * D_IDX) >> 2u;
        for (uint i = tid; i < ((4u * H * D_IDX) >> 2u); i += 256u)
            *reinterpret_cast<threadgroup half4*>(&q_sh[i >> 5u][(i & 31u) << 2u]) = (i < tot_q4) ? qsa_ld_bf16x4_h(iq_s + size_t(i >> 5u) * D_IDX + ((i & 31u) << 2u)) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float (*c_sh)[16][8] = reinterpret_cast<threadgroup float (*)[16][8]>(&k_sh[0][0][0][0]);
        const uint b_sg = tg_pos.x * 256u + sg * 32u, ub = lane >> 3u, c4 = (lane & 7u) << 2u;
        for (uint ch = 0u; ch < 4u; ++ch) {
            const uint b0 = b_sg + ch * 8u, b_cnt = (b0 < max_b) ? min(8u, max_b - b0) : 0u;
            simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint st = 0u; st < 4u; ++st) {
                const uint dk = st * 32u, sl = st & 1u;
                #pragma unroll
                for (uint r2 = 0u; r2 < 2u; ++r2) { const uint u = ub + r2 * 4u; *reinterpret_cast<threadgroup half4*>(&k_sh[sl][sg][u][c4]) = (u < b_cnt) ? qsa_ld_bf16x4_h(pk + size_t(b0 + u) * D_IDX + dk + c4) : half4(0.0h); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 kf, q0, q1; simdgroup_load(kf, &k_sh[sl][sg][0][j * 8u], 32ul, ulong2(0ul, 0ul), true);
                    simdgroup_load(q0, &q_sh[0][dk + j * 8u], D_IDX); simdgroup_multiply_accumulate(a0, q0, kf, a0);
                    simdgroup_load(q1, &q_sh[8][dk + j * 8u], D_IDX); simdgroup_multiply_accumulate(a1, q1, kf, a1);
                }
            }
            simdgroup_store(a0, &c_sh[sg][0][0], 8ul); simdgroup_store(a1, &c_sh[sg][8][0], 8ul); threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint r = lane >> 3u, bi = lane & 7u;
            if (r < rows && bi < b_cnt) ok_s[size_t(r) * str_b + b0 + bi] = qsa_score_key4(c_sh[sg][r*H][bi], c_sh[sg][r*H+1u][bi], c_sh[sg][r*H+2u][bi], c_sh[sg][r*H+3u][bi], div);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    if ((flags & QSA_FLAG_QUEST_SCORE_PAGES) != 0u) {
        const uint b = m ? tg_pos.y : 0u; if (m && b >= a.bm.batch) return;
        const uint rb = m ? 0u : (tg_pos.y * 4u), tot_l = m ? a.bm.seq_len : a.p.seq_len; if (!m && rb >= tot_l) return;
        const uint t_rows = min(4u, m ? a.bm.seq_len : (tot_l - rb)), iq_base = m ? (b * a.bm.seq_len) : rb, str_p = a.p.max_blocks;
        const uint np_seq = m ? ((a.bm.kv_caps[b] + QSA_QUEST_PAGE_BLOCKS - 1u) / QSA_QUEST_PAGE_BLOCKS) : str_p, page = tg_pos.x * 4u + sg;
        const bool vp = (page < np_seq); float mn[4] = {0,0,0,0}, mx[4] = {0,0,0,0}, rmax = 0.0f;
        if (vp) {
            const device bfloat* bp = a.pk[b] + size_t(page) * QSA_QUEST_PAGE_ELEMS;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) { mn[i] = float(bp[lane + i * 32u]); mx[i] = float(bp[128u + lane + i * 32u]); }
            rmax = float(bp[256u + lane]);
        }
        float mid[4], rad[4]; qsa_quest_mid_rad(mn, mx, mid, rad);
        threadgroup half4* q_s = reinterpret_cast<threadgroup half4*>(tg_mem); threadgroup float* qr_s = reinterpret_cast<threadgroup float*>(tg_mem + 1024u);
        for (uint idx = tid; idx < t_rows * H * 32u; idx += 128u) {
            const device bfloat* qp = a.iq + size_t(iq_base * H + (idx >> 5u)) * D_IDX; const uint dl = idx & 31u;
            const float f0 = float(qp[dl]), f1 = float(qp[dl + 32u]);
            q_s[idx] = q4_clamp_h4(float4(f0, f1, float(qp[dl + 64u]), float(qp[dl + 96u]))); qr_s[idx] = metal::sqrt(fma(f0, f0, f1 * f1));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!vp) return;
        const uint first = page * QSA_QUEST_PAGE_BLOCKS, ratio = a.p.compress_ratio ? a.p.compress_ratio : Q4_QSA_IDX_RATIO, past_b = (m ? a.bm.past_lens[b] : a.p.past_len) + rb;
        uint cur_cnt = QSA_QUEST_PAGE_BLOCKS;
        for (uint end = t_rows; end > 0u; --end) {
            const uint ql = end - 1u, vis_raw = (past_b + end) / ratio, vis = a.bm.kv_caps[b] ? min(vis_raw, a.bm.kv_caps[b]) : vis_raw; if (first >= vis) break;
            if (vis - first < cur_cnt) { rmax = float(qsa_page_bounds(a.pool[b] + size_t(first) * D_IDX, vis - first, lane, mn, mx)); qsa_quest_mid_rad(mn, mx, mid, rad); cur_cnt = vis - first; }
            float tot = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < H; ++h) {
                const uint si = (ql * H + h) * 32u + lane; const float4 qf = float4(q_s[si]);
                const float cr = fma(qf.x, mid[0], qf.y * mid[1]), ur = min(fma(metal::abs(qf.x), rad[0], fma(metal::abs(qf.y), rad[1], cr)), qr_s[si] * rmax);
                tot += qsa_relu_nan(simd_sum(fma(0.15f, ur - cr, cr) + fma(qf.z, mid[2], metal::abs(qf.z) * rad[2]) + fma(qf.w, mid[3], metal::abs(qf.w) * rad[3])));
            }
            if (lane == 0u) a.order_keys[size_t(iq_base + ql) * str_p + page] = qsa_order_key(metal::precise::divide(tot, div));
        }
        return;
    }

    if ((flags & QSA_FLAG_QUEST_SCORE_CAND) != 0u) {
        const uint row = tg_pos.y; if (row >= (m ? (a.bm.batch * a.bm.seq_len) : a.p.seq_len)) return;
        const uint b = m ? (row / a.bm.seq_len) : 0u, lr = m ? (row % a.bm.seq_len) : row;
        const uint n_blk_raw = ((m ? a.bm.past_lens[b] : a.p.past_len) + lr + 1u) / (a.p.compress_ratio ? a.p.compress_ratio : Q4_QSA_IDX_RATIO);
        const uint n_blk = a.bm.kv_caps[b] ? min(n_blk_raw, a.bm.kv_caps[b]) : n_blk_raw, k_pg = a.p.block_topk ? a.p.block_topk : 128u, n_cand = a.p.max_blocks;
        threadgroup float4* q_s = reinterpret_cast<threadgroup float4*>(tg_mem);
        q_s[tid] = q4_ld_bf16x4(a.iq + (size_t(row) * H + (tid >> 5u)) * D_IDX + (tid & 31u) * 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c0 = tg_pos.x * 16u + sg * 4u; if (c0 >= n_cand) return;
        const int rpid = a.page_ids[size_t(row) * k_pg + (c0 >> 4u)]; const bool pok = (rpid >= 0);
        const uint pid = pok ? uint(rpid) : 0u, ipb = c0 & 15u;
        float4 kv[4]; bool ok[4]; float ts[4] = {0,0,0,0};
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) { const uint blk = (pid << 4u) | (ipb + j); ok[j] = pok && (c0 + j < n_cand) && (blk < n_blk); kv[j] = ok[j] ? q4_ld_bf16x4(a.pk[b] + size_t(blk) * D_IDX + lane * 4u) : float4(0.0f); }
        #pragma unroll
        for (uint h = 0u; h < H; ++h) { const float4 qf = q_s[h * 32u + lane]; for (uint j = 0u; j < 4u; ++j) ts[j] += qsa_relu_nan(simd_sum(dot(qf, kv[j]))); }
        if (lane == 0u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) if (c0 + j < n_cand) { const uint rk = ok[j] ? qsa_order_key(metal::precise::divide(ts[j], div)) : 0u; a.order_keys[size_t(row) * n_cand + c0 + j] = ok[j] ? ((rk == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (rk + 1u)) : 0u; }
        }
        return;
    }

    constexpr uint TILE_L = 8u, TILE_B = 32u, TILE_K = 16u;
    const uint rows = a.p.seq_len, max_b = a.p.max_blocks, rb = tg_pos.y * TILE_L, bb = tg_pos.x * TILE_B;
    if (rb >= rows || bb >= max_b) return;
    threadgroup half (*q_sh)[TILE_K] = reinterpret_cast<threadgroup half (*)[TILE_K]>(tg_mem), (*k_sh)[TILE_K] = reinterpret_cast<threadgroup half (*)[TILE_K]>(tg_mem + 256u);
    threadgroup float (*c_sh)[TILE_B] = reinterpret_cast<threadgroup float (*)[TILE_B]>(tg_mem + 512u);
    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint nb = 0u; nb < 4u; ++nb) acc[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint lr = tid >> 2u, lc = (tid & 3u) << 2u, ma = rb * H + lr, ba = bb + lr;
    for (uint k0 = 0u; k0 < D_IDX; k0 += TILE_K) {
        *reinterpret_cast<threadgroup half4*>(&q_sh[lr][lc]) = (ma < rows * H) ? qsa_ld_bf16x4_h(a.iq + size_t(ma) * D_IDX + k0 + lc) : half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(&k_sh[lr][lc]) = (ba < max_b)    ? qsa_ld_bf16x4_h(a.pk[0] + size_t(ba) * D_IDX + k0 + lc) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < TILE_K; kk += 8u) {
            simdgroup_half8x8 af; simdgroup_load(af, &q_sh[sg * 8u][kk], TILE_K);
            #pragma unroll
            for (uint nb = 0u; nb < 4u; ++nb) { simdgroup_half8x8 bf; simdgroup_load(bf, &k_sh[nb * 8u][kk], TILE_K, ulong2(0ul, 0ul), true); simdgroup_multiply_accumulate(acc[nb], af, bf, acc[nb]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint nb = 0u; nb < 4u; ++nb) simdgroup_store(acc[nb], &c_sh[sg * 8u][nb * 8u], TILE_B);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bb + lane < max_b) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) if (rb + sg * 2u + j < rows) {
            const uint r0 = sg * 8u + j * H;
            a.order_keys[size_t(rb + sg * 2u + j) * max_b + bb + lane] = qsa_score_key4(c_sh[r0][lane], c_sh[r0+1u][lane], c_sh[r0+2u][lane], c_sh[r0+3u][lane], div);
        }
    }
}

// --- PSO 4: qwen4_qsa_radix (2-Pass 2048-Bin Top-K + Union-Block Dedup) ---

static inline uint qsa_fast_bin(uint ord) { return (ord < 0x3C000000u) ? 0u : ((ord >= 0x43FE0000u) ? 2047u : (1u + ((ord - 0x3C000000u) >> 16u))); }

static inline uint qsa_tg_prefix_sum8(uint v, uint sg, uint lane, threadgroup uint* tg_sg, thread uint& tot) {
    const uint s = simd_sum(v); if (lane == 0u) tg_sg[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
    uint bef = 0u; tot = 0u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) { if (k < sg) bef += tg_sg[k]; tot += tg_sg[k]; }
    return bef + simd_prefix_exclusive_sum(v);
}

static inline void qsa_radix_classify(uint k, uint e, uint p0, uint K, threadgroup atomic_uint& out_cnt, threadgroup atomic_uint& cand_cnt, threadgroup uint* out_blks, threadgroup uint* tg_k, threadgroup uint* tg_b) {
    const uint bin = qsa_fast_bin(k);
    if (bin > p0) { const uint p = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed); if (p < K) out_blks[p] = e; }
    else if (bin == p0) { const uint ci = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed); if (ci < 1792u) { tg_k[ci] = k; tg_b[ci] = e; } }
}

static inline void qsa_radix_pick_byte(threadgroup atomic_uint* h256, threadgroup uint& tg_pfx, threadgroup uint& tg_rem, bool desc, uint tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint rem = tg_rem, chosen = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            const uint bi = desc ? (255u - i) : i, c = atomic_load_explicit(&h256[bi], memory_order_relaxed);
            if (c >= rem) { chosen = bi; break; }
            rem -= c;
        }
        tg_pfx = (tg_pfx << 8u) | chosen; tg_rem = rem;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <bool BY_KEY, bool DESC>
static inline void qsa_radix_narrow_tg(
    const threadgroup uint* tg_k, const threadgroup uint* tg_b, uint nc, uint fp, uint thresh,
    threadgroup atomic_uint* h256, threadgroup uint& tg_pfx, threadgroup uint& tg_rem, uint tid
) {
    for (uint pass = fp; pass < 4u; ++pass) {
        atomic_store_explicit(&h256[tid], 0u, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sh = 24u - pass * 8u, pfx = tg_pfx;
        for (uint ci = tid; ci < nc; ci += 256u) {
            const uint v = BY_KEY ? tg_k[ci] : tg_b[ci];
            if ((BY_KEY || tg_k[ci] == thresh) && (pass == fp || (v >> (sh + 8u)) == pfx))
                atomic_fetch_add_explicit(&h256[(v >> sh) & 255u], 1u, memory_order_relaxed);
        }
        qsa_radix_pick_byte(h256, tg_pfx, tg_rem, DESC, tid);
    }
}

static inline void qsa_emit_topk(device int* out_row, uint pos, uint idx_e, uint R, bool is_pg, bool is_cand, const device int* pids, uint row, uint k_pg) {
    if (is_pg) { out_row[pos] = int(idx_e); return; }
    const uint bid = is_cand ? ((uint(pids[size_t(row) * k_pg + (idx_e >> 4u)]) << 4u) | (idx_e & 15u)) : idx_e;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) if (r < R) out_row[pos * R + r] = int(bid * R + r);
}

kernel void qwen4_qsa_radix(
    constant QsaRadixArgs& a [[buffer(0)]], uint2 tid2 [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    constexpr uint TG = 256u;
    const uint tid = tid2.x, row = tg_pos.y; const bool multi = (a.p.flags & QSA_FLAG_BATCH_MULTI) != 0u;
    const uint R = a.p.compress_ratio ? a.p.compress_ratio : Q4_QSA_IDX_RATIO, K = a.p.block_topk ? a.p.block_topk : Q4_QSA_IDX_TOPK;
    const uint max_sel = a.p.max_sel ? a.p.max_sel : (K * R + R - 1u), max_b = a.p.max_blocks;
    threadgroup uint smem[4096], tg_sg[8], tg_p0, tg_cp0, tg_rem, tg_pfx;
    threadgroup atomic_uint h256[256], out_cnt, cand_cnt;

    if ((a.p.flags & QSA_FLAG_UNION_VERIFY_BLOCKS) != 0u) {
        if (row >= (multi ? a.bm.batch : 1u)) return;
        const uint span = a.p.seq_len, past = multi ? a.bm.past_lens[row] : a.p.past_len, max_cb = (past + span) / R;
        const device int* stoks = reinterpret_cast<const device int*>(a.order_keys);
        device uint2* uent = reinterpret_cast<device uint2*>(a.tokens) + size_t(row) * max_b;
        device uint* ucnt = reinterpret_cast<device uint*>(a.row_lens);
        threadgroup atomic_uint* ht = reinterpret_cast<threadgroup atomic_uint*>(smem);
        if (tid == 0u) tg_p0 = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cs = 0u; cs < max_cb; cs += 8192u) {
            const uint cl = min(8192u, max_cb - cs), nw = (cl + 1u) >> 1u;
            for (uint i = tid; i < nw; i += TG) atomic_store_explicit(&ht[i], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t = 0u; t < span; ++t) {
                const uint cb = (past + t + 1u) / R; const bool sp = (cb > K); const uint nb = sp ? K : cb, bit = 1u << t;
                const device int* trow = stoks + size_t(row * span + t) * max_sel;
                for (uint bk = tid; bk < nb; bk += TG) {
                    const uint blk = sp ? (uint(trow[bk * R]) >> 2u) : bk;
                    if (blk >= cs && blk < cs + cl) atomic_fetch_or_explicit(&ht[(blk - cs) >> 1u], bit << (((blk - cs) & 1u) << 4u), memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint pt = (nw + 255u) >> 8u, wb = tid * pt, we = min(wb + pt, nw); uint mc = 0u, ctot = 0u;
            for (uint w = wb; w < we; ++w) { const uint wd = atomic_load_explicit(&ht[w], memory_order_relaxed); mc += uint((wd & 0xFFFFu) != 0u) + uint((wd >> 16u) != 0u); }
            uint pos = tg_p0 + qsa_tg_prefix_sum8(mc, sg, lane, tg_sg, ctot);
            for (uint w = wb; w < we; ++w) {
                const uint wd = atomic_load_explicit(&ht[w], memory_order_relaxed);
                if ((wd & 0xFFFFu) != 0u && pos < max_b) uent[pos++] = uint2(cs + (w << 1u), wd & 0xFFFFu);
                if ((wd >> 16u) != 0u    && pos < max_b) uent[pos++] = uint2(cs + (w << 1u) + 1u, wd >> 16u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) tg_p0 = min(tg_p0 + ctot, max_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) { ucnt[row] = tg_p0; ucnt[4u + row] = past; }
        return;
    }

    const bool is_pg = (a.p.flags & QSA_FLAG_QUEST_PAGE_TOPK) != 0u, is_cand = (a.p.flags & QSA_FLAG_QUEST_CAND_TOPK) != 0u;
    if (row >= (multi ? (a.bm.batch * a.bm.seq_len) : a.p.seq_len)) return;
    const uint sb = multi ? (row / a.bm.seq_len) : 0u, lr = multi ? (row % a.bm.seq_len) : row;
    const uint ktok = (multi ? a.bm.past_lens[sb] : a.p.past_len) + lr + 1u, n_blk_raw = ktok / R;
    const uint blk_cap = a.bm.kv_caps[sb] ? a.bm.kv_caps[sb] : ((is_pg || is_cand) ? n_blk_raw : max_b);
    const uint n_blk = min(n_blk_raw, (is_pg || is_cand) ? blk_cap : min(blk_cap, max_b));
    const uint tail = is_pg ? 0u : min(ktok - n_blk * R, (max_sel > K * R) ? (max_sel - K * R) : 0u);
    const uint n = is_pg ? min((n_blk + QSA_QUEST_PAGE_BLOCKS - 1u) / QSA_QUEST_PAGE_BLOCKS, max_b) : (is_cand ? max_b : n_blk);
    const uint k_pg = a.bm.aux0 ? a.bm.aux0 : 128u; device int* out_row = a.tokens + size_t(row) * max_sel;
    if (n <= K) {
        if (is_pg) { for (uint t = tid; t < K; t += TG) out_row[t] = (t < n) ? int(t) : -1; return; }
        if (!is_cand) { const uint lim = min(ktok, max_sel); for (uint t = tid; t < lim; t += TG) out_row[t] = int(t); if (tid == 0u) a.row_lens[row] = int(lim); return; }
    }

    const device uint* rkeys = a.order_keys + size_t(row) * max_b;
    threadgroup atomic_uint* hist = reinterpret_cast<threadgroup atomic_uint*>(smem);
    for (uint i = tid; i < 2048u; i += TG) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    if (tid == 0u) { tg_p0 = 0u; tg_cp0 = 0u; tg_rem = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n4 = ((max_b & 3u) == 0u) ? (n >> 2u) : 0u;
    const device uint4* rk4 = reinterpret_cast<const device uint4*>(rkeys);
    for (uint i4 = tid; i4 < n4; i4 += TG) {
        const uint4 v = rk4[i4];
        atomic_fetch_add_explicit(&hist[qsa_fast_bin(v.x)], 1u, memory_order_relaxed); atomic_fetch_add_explicit(&hist[qsa_fast_bin(v.y)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[qsa_fast_bin(v.z)], 1u, memory_order_relaxed); atomic_fetch_add_explicit(&hist[qsa_fast_bin(v.w)], 1u, memory_order_relaxed);
    }
    for (uint e = (n4 << 2u) + tid; e < n; e += TG) atomic_fetch_add_explicit(&hist[qsa_fast_bin(rkeys[e])], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_top = 2047u - tid * 8u; uint my_sum = 0u, d_tot = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) my_sum += atomic_load_explicit(&hist[my_top - j], memory_order_relaxed);
    const uint lb = qsa_tg_prefix_sum8(my_sum, sg, lane, tg_sg, d_tot);
    if (lb < K && lb + my_sum >= K) {
        uint rem = K - lb;
        for (uint j = 0u; j < 8u; ++j) { const uint bin = my_top - j, c = atomic_load_explicit(&hist[bin], memory_order_relaxed); if (c >= rem) { tg_p0 = bin; tg_cp0 = c; tg_rem = rem; break; } rem -= c; }
    }
    if (tid == 0u) { atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed); atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint p0 = tg_p0, cp0 = tg_cp0; const bool mid = (p0 >= 1u && p0 <= 2046u); const uint fp = mid ? 2u : 0u;
    if (tid == 0u) tg_pfx = mid ? (0x3C00u + (p0 - 1u)) : 0u;

    if (cp0 <= 1792u && K <= 512u) {
        threadgroup uint *tg_k = smem, *tg_b = smem + 1792u, *out_blks = smem + 3584u;
        for (uint i4 = tid; i4 < n4; i4 += TG) {
            const uint4 v = rk4[i4]; const uint e0 = i4 << 2u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) qsa_radix_classify(v[j], e0 + j, p0, K, out_cnt, cand_cnt, out_blks, tg_k, tg_b);
        }
        for (uint e = (n4 << 2u) + tid; e < n; e += TG) qsa_radix_classify(rkeys[e], e, p0, K, out_cnt, cand_cnt, out_blks, tg_k, tg_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nc = min(atomic_load_explicit(&cand_cnt, memory_order_relaxed), 1792u);
        qsa_radix_narrow_tg<true, true>(tg_k, tg_b, nc, fp, 0u, h256, tg_pfx, tg_rem, tid);
        const uint thresh = tg_pfx; uint my_eq = 0u, tot_eq = 0u;
        for (uint ci = tid; ci < nc; ci += TG) {
            if (tg_k[ci] > thresh) { const uint p = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed); if (p < K) out_blks[p] = tg_b[ci]; }
            else if (tg_k[ci] == thresh) my_eq += 1u;
        }
        (void)qsa_tg_prefix_sum8(my_eq, sg, lane, tg_sg, tot_eq);
        const uint have = atomic_load_explicit(&out_cnt, memory_order_relaxed), ties = (K > have) ? (K - have) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ties > 0u) {
            uint tb_max = 0xFFFFFFFFu;
            if (tot_eq > ties) { if (tid == 0u) { tg_pfx = 0u; tg_rem = ties; } threadgroup_barrier(mem_flags::mem_threadgroup); qsa_radix_narrow_tg<false, false>(tg_k, tg_b, nc, 0u, thresh, h256, tg_pfx, tg_rem, tid); tb_max = tg_pfx; }
            for (uint ci = tid; ci < nc; ci += TG) if (tg_k[ci] == thresh && tg_b[ci] <= tb_max) { const uint p = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed); if (p < K) out_blks[p] = tg_b[ci]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = K + tid; i < 512u; i += TG) out_blks[i] = 0xFFFFFFFFu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sz = 2u; sz <= 512u; sz <<= 1u)
            for (uint st = sz >> 1u; st > 0u; st >>= 1u) {
                const uint ix = (tid & ~(st - 1u)) * 2u + (tid & (st - 1u)), jx = ix + st, va = out_blks[ix], vb = out_blks[jx];
                if ((va > vb) == ((ix & sz) == 0u)) { out_blks[ix] = vb; out_blks[jx] = va; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        for (uint p = tid; p < K; p += TG) qsa_emit_topk(out_row, p, out_blks[p], R, is_pg, is_cand, a.page_ids, row, k_pg);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = fp; pass < 4u; ++pass) {
            atomic_store_explicit(&h256[tid], 0u, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sh = 24u - pass * 8u, pfx = tg_pfx;
            for (uint e = tid; e < n; e += TG) if (qsa_fast_bin(rkeys[e]) == p0 && (pass == fp || (rkeys[e] >> (sh + 8u)) == pfx)) atomic_fetch_add_explicit(&h256[(rkeys[e] >> sh) & 255u], 1u, memory_order_relaxed);
            qsa_radix_pick_byte(h256, tg_pfx, tg_rem, true, tid);
        }
        const uint thresh = tg_pfx; uint mgt = 0u, tgt = 0u, cout = 0u, ceq = 0u;
        for (uint e = tid; e < n; e += TG) if (rkeys[e] > thresh) mgt += 1u;
        (void)qsa_tg_prefix_sum8(mgt, sg, lane, tg_sg, tgt);
        const uint ties = (K > tgt) ? (K - tgt) : 0u; threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = 0u; base < n; base += TG) {
            const uint e = base + tid; const bool v = (e < n); const uint k = v ? rkeys[e] : 0u; uint eqt = 0u, tkt = 0u;
            const uint eqr = ceq + qsa_tg_prefix_sum8(uint(v && k == thresh), sg, lane, tg_sg, eqt); ceq += eqt; threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool take = (v && k > thresh) || (v && k == thresh && eqr < ties);
            const uint pos = cout + qsa_tg_prefix_sum8(uint(take), sg, lane, tg_sg, tkt); cout += tkt;
            if (take && pos < K) qsa_emit_topk(out_row, pos, e, R, is_pg, is_cand, a.page_ids, row, k_pg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!is_pg) { if (tid < tail) out_row[K * R + tid] = int(n_blk * R + tid); if (tid == 0u) a.row_lens[row] = int(K * R + tail); }
}

// --- Unified SDPA Core (Direct FP32 Padded-R1 + Sparse P1/SP + Dense Prefill) ---

template <bool AS_HALF>
static inline simdgroup_float8x8 qsa_hfrag_to_f32(simdgroup_half8x8 h) {
    simdgroup_float8x8 f;
    f.thread_elements()[0] = AS_HALF ? float(h.thread_elements()[0]) : as_type<float>(uint(as_type<ushort>(h.thread_elements()[0])) << 16u);
    f.thread_elements()[1] = AS_HALF ? float(h.thread_elements()[1]) : as_type<float>(uint(as_type<ushort>(h.thread_elements()[1])) << 16u);
    return f;
}
static inline void qsa_rescale_o(thread simdgroup_float8x8 (&o)[4], const threadgroup float (*ad)[8]) {
    simdgroup_float8x8 df; simdgroup_load(df, &ad[0][0], 8ul);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) { simdgroup_float8x8 t; simdgroup_multiply(t, df, o[j]); o[j] = t; }
}
template <bool USE_LOG2E, bool ROUND_BF16>
static inline void qsa_online_softmax_masked(const threadgroup float* r0, const threadgroup float* r1, bool ok0, bool ok1, float scm, thread float& m, thread float& l, thread float& al, thread uint& ns, thread float& w0, thread float& w1) {
    constexpr float es = USE_LOG2E ? Q4_LOG2E : 1.0f;
    const float raw0 = ok0 ? ((*r0) * scm) : -INFINITY, raw1 = ok1 ? ((*r1) * scm) : -INFINITY;
    const float sc0 = ok0 ? (ROUND_BF16 ? float(bfloat(raw0)) : raw0) : -INFINITY;
    const float sc1 = ok1 ? (ROUND_BF16 ? float(bfloat(raw1)) : raw1) : -INFINITY;
    const float mb = max(m, simd_max(max(sc0, sc1))); const bool ch = (m != -INFINITY) && (mb != m);
    al = (m == -INFINITY) ? 0.0f : (ch ? metal::fast::exp2((m - mb) * es) : 1.0f);
    w0 = ok0 ? metal::fast::exp2((sc0 - mb) * es) : 0.0f; w1 = ok1 ? metal::fast::exp2((sc1 - mb) * es) : 0.0f;
    l = l * al + simd_sum(w0 + w1); m = mb; ns = uint(ch);
}
static inline bool qsa_tmask_allow(uint tok, uint past_len, uint tmask) {
    return (tok < past_len) || (((tmask >> min(tok - past_len, 7u)) & 1u) != 0u);
}
template <bool AS_BF16>
static inline void qsa_tq4_rot_q(const device bfloat* qp, threadgroup half* dst, float pre, uint lane) {
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uint b = g * 64u + lane * 2u; const vec<bfloat, 2> q = *reinterpret_cast<const device vec<bfloat, 2>*>(qp + b);
        float va = float(q.x) * pre, vb = float(q.y) * pre; qsa_tq4_fwd64(va, vb, lane);
        if (AS_BF16) *reinterpret_cast<threadgroup vec<bfloat, 2>*>(&dst[b]) = vec<bfloat, 2>(bfloat(va), bfloat(vb));
        else *reinterpret_cast<threadgroup half2*>(&dst[b]) = half2(half(clamp(va, -65504.0f, 65504.0f)), half(clamp(vb, -65504.0f, 65504.0f)));
    }
}
static inline void qsa_tq4_inv_o(const threadgroup float* src, device float* dst, uint ng, uint lane) {
    #pragma unroll
    for (uint g = 0u; g < ng; ++g) {
        const uint o = g * 64u + lane * 2u; const float2 ab = *reinterpret_cast<const threadgroup float2*>(src + o);
        float va = ab.x, vb = ab.y; qsa_tq4_inv64(va, vb, lane); *reinterpret_cast<device float2*>(dst + o) = float2(va, vb);
    }
}
template <bool TQ4_C>
static inline void qsa_unpack_q4_f32(uint w, float sc, float bi, thread float4& f0, thread float4& f1) {
    if (TQ4_C) {
        f0 = float4(half4(QSA_TQ4_PAIR_H[w & 0xFFu], QSA_TQ4_PAIR_H[(w >> 8u) & 0xFFu])) * sc;
        f1 = float4(half4(QSA_TQ4_PAIR_H[(w >> 16u) & 0xFFu], QSA_TQ4_PAIR_H[w >> 24u])) * sc;
    } else {
        half4 q0, q1; q4_q4_unpack8_swar(w, q0, q1); f0 = fma(float4(q0), sc, bi); f1 = fma(float4(q1), sc, bi);
    }
}
template <bool DENSE_BF16>
static inline void qsa_dequant_q4_word(uint w, bool is_tq4, float sc, float bi, thread half4& ha, thread half4& hb) {
    float4 f0, f1;
    if (is_tq4) qsa_unpack_q4_f32<true>(w, sc, 0.0f, f0, f1); else qsa_unpack_q4_f32<false>(w, sc, bi, f0, f1);
    ha = qsa_tile_kv<DENSE_BF16>(f0); hb = qsa_tile_kv<DENSE_BF16>(f1);
}

template <uint BITS, bool TQ4_C, bool DENSE_BF16>
static inline void qsa_load_kv8_h4(
    uint kv_mode, bool is_v, QsaKvPtrs kv, size_t h_tok, size_t sb_base, uint st, uint dk, uint c4, bool raw_bf16,
    thread half4& ha, thread half4& hb
) {
    const size_t tok = h_tok + size_t(st);
    const uint eb = (BITS != 0u) ? BITS : ((kv_mode == Q4_KV_MODE_BF16) ? 16u : ((kv_mode == QSA_KV_MODE_Q8 || (!is_v && kv_mode == Q4_KV_MODE_Q84)) ? 8u : 4u));
    const bool tq = (BITS != 0u) ? TQ4_C : (kv_mode == QSA_KV_MODE_TQ4);
    if (eb == 16u) {
        const device bfloat* bp = (is_v ? kv.v_bf : kv.k_bf) + tok * Q4_QSA_D + dk + (c4 << 3u);
        if (raw_bf16) { const uint4 r = *reinterpret_cast<const device uint4*>(bp); ha = as_type<half4>(r.xy); hb = as_type<half4>(r.zw); }
        else { float4 f0, f1; q4_ld_bf16x8(bp, f0, f1); ha = q4_clamp_h4(f0); hb = q4_clamp_h4(f1); }
        return;
    }
    const size_t sbi = sb_base + size_t(st) * 4ul + (dk >> 6u); const device uint* wp = is_v ? kv.vw : kv.kw;
    const float sc = float((is_v ? kv.vs : kv.ks)[sbi]), bi = tq ? 0.0f : float((is_v ? kv.vb : kv.kb)[sbi]);
    if (eb == 8u) {
        const uint2 w2 = *reinterpret_cast<const device uint2*>(wp + tok * 64ul + (dk >> 2u) + (c4 << 1u));
        ha = qsa_tile_kv<DENSE_BF16>(fma(q4_q8_unpack_swar(w2.x), sc, bi)); hb = qsa_tile_kv<DENSE_BF16>(fma(q4_q8_unpack_swar(w2.y), sc, bi));
    } else { qsa_dequant_q4_word<DENSE_BF16>(wp[tok * 32ul + (dk >> 3u) + c4], tq, sc, bi, ha, hb); }
}

template <uint BITS, bool TQ4_C, uint STR, bool DENSE_BF16>
static inline void qsa_load_tile8x32(
    uint kv_mode, bool is_v, QsaKvPtrs kv, const threadgroup uint* src_t, bool use_idx,
    size_t h_tok, size_t sb_base, uint t_base, uint t_cnt, uint dk, uint lane, bool raw_bf16, threadgroup half (*dst)[STR]
) {
    const uint u = lane >> 2u, c4 = lane & 3u, c8 = c4 << 3u; half4 ha(0.0h), hb(0.0h);
    if (u < t_cnt) qsa_load_kv8_h4<BITS, TQ4_C, DENSE_BF16>(kv_mode, is_v, kv, h_tok, sb_base, use_idx ? src_t[t_base + u] : (t_base + u), dk, c4, raw_bf16, ha, hb);
    *reinterpret_cast<threadgroup half4*>(&dst[u][c8]) = ha; *reinterpret_cast<threadgroup half4*>(&dst[u][c8 + 4u]) = hb;
}

template <uint BITS, bool TQ4_C, uint STR>
static inline void qsa_load_tile_f32(
    bool is_v, QsaKvPtrs kv, size_t h_tok, uint t_base, uint t_cnt, uint dk, uint lane, float sc, float bi, threadgroup float (*dst)[STR]
) {
    const uint u = lane >> 2u, c4 = lane & 3u, c8 = c4 << 3u;
    float4 f0(0.0f), f1(0.0f);
    if (u < t_cnt) {
        const size_t tok = h_tok + size_t(t_base + u); const device uint* wp = is_v ? kv.vw : kv.kw;
        if (BITS == 16u) { q4_ld_bf16x8((is_v ? kv.v_bf : kv.k_bf) + tok * Q4_QSA_D + dk + c8, f0, f1); }
        else if (BITS == 8u) {
            const uint2 w2 = *reinterpret_cast<const device uint2*>(wp + tok * 64ul + (dk >> 2u) + (c4 << 1u));
            f0 = fma(q4_q8_unpack_swar(w2.x), sc, bi); f1 = fma(q4_q8_unpack_swar(w2.y), sc, bi);
        } else { qsa_unpack_q4_f32<TQ4_C>(wp[tok * 32ul + (dk >> 3u) + c4], sc, bi, f0, f1); }
    }
    *reinterpret_cast<threadgroup float4*>(&dst[u][c8]) = f0; *reinterpret_cast<threadgroup float4*>(&dst[u][c8 + 4u]) = f1;
}

template <uint K_BITS, bool TQ4_C, uint SG_STR>
static inline void qsa_load_k_sub_f32(
    QsaKvPtrs kv, size_t h_off_tok, uint pos_k, uint k_cnt, uint dk, uint sub,
    uint u_sb, uint c4, uint c8, uint lane, float sc, float bi, uint2 k_g, threadgroup float (*dst)[SG_STR]
) {
    if (K_BITS == 4u) {
        const ushort src_l = ushort((u_sb << 2u) | (sub * 2u + (c4 >> 1u)));
        const uint wx = simd_shuffle(k_g.x, src_l), wy = simd_shuffle(k_g.y, src_l);
        float4 f0(0.0f), f1(0.0f);
        if (u_sb < k_cnt) qsa_unpack_q4_f32<TQ4_C>(((c4 & 1u) == 0u) ? wx : wy, sc, bi, f0, f1);
        *reinterpret_cast<threadgroup float4*>(&dst[u_sb][c8]) = f0;
        *reinterpret_cast<threadgroup float4*>(&dst[u_sb][c8 + 4u]) = f1;
    } else { qsa_load_tile_f32<K_BITS, TQ4_C, SG_STR>(false, kv, h_off_tok, pos_k, k_cnt, dk, lane, sc, bi, dst); }
}

template <uint V_BITS, bool TQ4_C, uint SG_STR>
static inline void qsa_load_v_sub_f32(QsaKvPtrs kv, size_t h_off_tok, size_t sb_base, uint pos_v, uint tc, uint d0, uint g_v, uint u_sb, uint lane, threadgroup float (*dst)[SG_STR]) {
    const bool sbv = (V_BITS != 16u) && (u_sb < tc);
    const size_t sbi = sb_base + size_t(pos_v + u_sb) * 4ul + g_v;
    qsa_load_tile_f32<V_BITS, TQ4_C, SG_STR>(true, kv, h_off_tok, pos_v, tc, d0, lane, sbv ? float(kv.vs[sbi]) : 0.0f, (sbv && !TQ4_C) ? float(kv.vb[sbi]) : 0.0f, dst);
}

static inline void qsa_sdpa_store_o_row(
    constant QsaSdpaArgs& a, threadgroup float (*o_full)[256], bool is_tq4, bool single_out, bool fast_g, uint g_mode,
    size_t lhq, uint out_n_sp, uint out_sp, float m_r, float l_r, uint flags, uint sg, uint lane
) {
    constexpr uint D = Q4_QSA_D;
    if (single_out) {
        const float inv_l = (l_r > 0.0f) ? precise::divide(1.0f, l_r) : 0.0f;
        const size_t out_row = lhq * D, gate_row = (flags & QSA_FLAG_Q_INTERLEAVED_GATE) ? (lhq * (2ul * D) + D) : out_row;
        if (is_tq4) {
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const uint o = g * 64u + lane * 2u; const float2 ab = *reinterpret_cast<const threadgroup float2*>(o_full[sg] + o);
                float va = ab.x, vb = ab.y; qsa_tq4_inv64(va, vb, lane);
                const vec<bfloat, 2> gv = *reinterpret_cast<const device vec<bfloat, 2>*>(a.Gate + gate_row + o);
                *reinterpret_cast<device vec<bfloat, 2>*>(a.Out + out_row + o) = vec<bfloat, 2>(bfloat(va * inv_l) * bfloat(qsa_gate_sig(gv.x, fast_g, g_mode)), bfloat(vb * inv_l) * bfloat(qsa_gate_sig(gv.y, fast_g, g_mode)));
            }
        } else {
            const uint d8 = lane * 8u;
            qsa_apply_gate8_st((*reinterpret_cast<const threadgroup float4*>(o_full[sg] + d8)) * inv_l, (*reinterpret_cast<const threadgroup float4*>(o_full[sg] + d8 + 4u)) * inv_l, a.Gate + gate_row + d8, a.Out + out_row + d8, fast_g, g_mode);
        }
        return;
    }
    const size_t oi = lhq * out_n_sp + out_sp;
    if (is_tq4) qsa_tq4_inv_o(o_full[sg], a.O_part + oi * D, 4u, lane);
    else {
        device float4* od4 = reinterpret_cast<device float4*>(a.O_part + oi * D);
        od4[lane] = *reinterpret_cast<const threadgroup float4*>(&o_full[sg][lane * 4u]);
        od4[lane + 32u] = *reinterpret_cast<const threadgroup float4*>(&o_full[sg][128u + lane * 4u]);
    }
    if (lane == 0u) { a.M_part[oi] = m_r; a.L_part[oi] = l_r; }
}

// Apple7-tuned R=1 SDPA core: zero-bank-conflict padding (Q_STR=264, SG_STR=36, P_STR=68/72),
// pure FP32 MMA for ALL 5 Direct KV modes (15,904 B), double-buffered FP16 MMA for Sparse (15,136 B),
// and double-buffered 2-pass exact BF16 Dense Prefill (20,480 B).
template <uint K_BITS, uint V_BITS, bool TQ4_C, bool IS_SPARSE, bool IS_DENSE_PF>
static inline void qsa_sdpa_core(
    constant QsaSdpaArgs& a, QsaKvPtrs kv, uint q_row_off, uint seq_l, uint past_len, uint kv_cap, uint sp_off,
    threadgroup uint* tg_mem, uint tid, uint sg, uint lane, uint2 tg_pos, uint2 tg_cnt, uint64_t lane_tmask = 0ul
) {
    #pragma clang fp contract(off)
    constexpr uint D = Q4_QSA_D, GQA = Q4_QSA_GQA, TILE_T = 64u;
    constexpr bool HALF_MMA = IS_SPARSE || IS_DENSE_PF;
    constexpr uint Q_STR = IS_DENSE_PF ? 256u : 264u, SG_STR = IS_DENSE_PF ? 32u : 36u, P_COLS = IS_DENSE_PF ? 512u : (IS_SPARSE ? 72u : 68u);
    constexpr uint SG_OFF = IS_DENSE_PF ? 1024u : 1056u, P_OFF = IS_DENSE_PF ? 3072u : 3360u;
    constexpr uint AD_OFF = IS_DENSE_PF ? 3104u : (P_OFF + (HALF_MMA ? (4u * P_COLS) : (8u * P_COLS)));
    constexpr uint ST_OFF = AD_OFF + 64u, RS_OFF = IS_SPARSE ? (ST_OFF + 64u) : ST_OFF;

    const uint flags = a.p.flags, kv_mode = a.p.kv_mode;
    const bool is_tq4 = (K_BITS != 0u) ? TQ4_C : (kv_mode == QSA_KV_MODE_TQ4);
    const bool is_cascade = !HALF_MMA && ((flags & QSA_FLAG_CASCADE_PREFIX) != 0u);
    const bool has_sp_off = !HALF_MMA && ((flags & QSA_FLAG_SPLIT_OFFSET) != 0u);
    const bool single_out = IS_DENSE_PF || (a.O_part == nullptr);
    const bool pfx_only = IS_SPARSE && !single_out && ((flags & QSA_FLAG_SPARSE_PFX_ONLY) != 0u);
    const bool sfx_only = IS_SPARSE && !single_out && ((flags & QSA_FLAG_SPARSE_SFX_ONLY) != 0u);
    const uint hkv = a.p.hkv ? a.p.hkv : Q4_QSA_HKV, hq = hkv * GQA;
    const uint sp = single_out ? 0u : (is_cascade ? (tg_pos.y / hkv) : tg_pos.x);
    const uint n_sp = single_out ? 1u : (is_cascade ? (tg_cnt.y / hkv) : tg_cnt.x);
    const uint l_base = (single_out || is_cascade) ? tg_pos.x : (tg_pos.y / hkv);
    const uint h_kv = single_out ? tg_pos.y : (tg_pos.y % hkv);
    if (l_base >= seq_l || h_kv >= hkv) return;
    const uint out_n_sp = (is_cascade || has_sp_off || pfx_only || sfx_only) ? a.p.n_splits : n_sp;
    const uint out_sp = sp + ((has_sp_off || sfx_only) ? sp_off : 0u);
    const float sc_q = ((a.p.attn_scale > 0.0f) ? a.p.attn_scale : 0.0625f) * (IS_DENSE_PF ? 1.0f : Q4_LOG2E);

    threadgroup half  (*q_sh)[Q_STR]        = reinterpret_cast<threadgroup half  (*)[Q_STR]>(&tg_mem[0]);
    threadgroup half  (*sg_h)[8][8][SG_STR] = reinterpret_cast<threadgroup half  (*)[8][8][SG_STR]>(&tg_mem[SG_OFF]);
    threadgroup float (*sg_s)[8][16]        = reinterpret_cast<threadgroup float (*)[8][16]>(&tg_mem[SG_OFF]);
    threadgroup float (*sg_f)[8][SG_STR]    = reinterpret_cast<threadgroup float (*)[8][SG_STR]>(&tg_mem[SG_OFF]);
    threadgroup half  (*p_h)[P_COLS]        = reinterpret_cast<threadgroup half  (*)[P_COLS]>(&tg_mem[P_OFF]);
    threadgroup float (*p_f)[P_COLS]        = reinterpret_cast<threadgroup float (*)[P_COLS]>(&tg_mem[P_OFF]);
    threadgroup float (*a_diag)[8]          = reinterpret_cast<threadgroup float (*)[8]>(&tg_mem[AD_OFF]);
    threadgroup uint *src_t_sh = &tg_mem[ST_OFF], *rescale_sh = &tg_mem[RS_OFF];

    const device bfloat* qp = a.Q + (size_t(q_row_off + l_base) * hq + h_kv * GQA + sg) * D;
    if (HALF_MMA) {
        if (is_tq4) qsa_tq4_rot_q<false>(qp, q_sh[sg], sc_q, lane);
        else { float4 f0, f1; q4_ld_bf16x8(qp + lane * 8u, f0, f1); *reinterpret_cast<threadgroup half4*>(&q_sh[sg][lane * 8u]) = q4_clamp_h4(f0 * sc_q); *reinterpret_cast<threadgroup half4*>(&q_sh[sg][lane * 8u + 4u]) = q4_clamp_h4(f1 * sc_q); }
    } else if (TQ4_C) { qsa_tq4_rot_q<true>(qp, q_sh[sg], 1.0f, lane); }
    else { *reinterpret_cast<threadgroup uint4*>(&q_sh[sg][lane * 8u]) = *reinterpret_cast<const device uint4*>(qp + lane * 8u); }

    simdgroup_float8x8 o_frag[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) o_frag[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;
    const uint N_sel = a.p.max_sel;
    uint rl = IS_SPARSE ? min(N_sel, uint(a.row_lens[q_row_off + l_base])) : (is_cascade ? past_len : (past_len + l_base + 1u));
    if (!IS_SPARSE && kv_cap > 0u) rl = min(rl, kv_cap);
    const uint span_lim = IS_SPARSE ? N_sel : rl, chunk = (n_sp > 1u) ? ((span_lim + n_sp - 1u) / n_sp) : span_lim;
    const uint t_beg = sp * chunk, lim_max = min(t_beg + chunk, rl);

    const size_t h_off_tok = size_t(h_kv) * kv_cap, sb_base = h_off_tok * 4ul;
    threadgroup float* my_s_dst = &sg_s[sg][0][0] + (sg & 3u) * 8u;
    const uint kb0 = lane >> 3u, kb1 = kb0 + 4u, ko = lane & 7u, u_sb = lane >> 2u, c4 = lane & 3u, c8 = c4 << 3u;
    const threadgroup float *s_rd0 = &sg_s[kb0][0][0] + (kb0 & 3u) * 8u + sg * 8u + ko, *s_rd1 = &sg_s[kb1][0][0] + (kb1 & 3u) * 8u + sg * 8u + ko;
    const device uint2* kw2 = reinterpret_cast<const device uint2*>(kv.kw);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = t_beg; pos < lim_max; pos += TILE_T) {
        uint cnt_max = min(TILE_T, lim_max - pos);
        if (IS_SPARSE) {
            if (pfx_only || sfx_only) {
                const bool in_t = (tid < cnt_max); const uint raw_t = in_t ? uint(a.idx[size_t(q_row_off + l_base) * N_sel + pos + tid]) : 0u;
                const bool keep = in_t && (pfx_only ? (raw_t < a.p.past_len) : (raw_t >= a.p.past_len));
                const uint o_sg = simd_prefix_exclusive_sum(uint(keep)), c_sg = simd_sum(uint(keep));
                if (sg < 2u && lane == 0u) rescale_sh[sg] = c_sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (keep) src_t_sh[(sg == 0u) ? o_sg : (rescale_sh[0] + o_sg)] = pfx_only ? raw_t : (raw_t - a.p.past_len);
                cnt_max = rescale_sh[0] + rescale_sh[1]; threadgroup_barrier(mem_flags::mem_threadgroup);
                if (cnt_max == 0u) continue;
            } else {
                if (tid < TILE_T) src_t_sh[tid] = (tid < cnt_max) ? uint(a.idx[size_t(q_row_off + l_base) * N_sel + pos + tid]) : 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        const uint k_off = sg * 8u; const bool sg_active = (k_off < cnt_max); const uint k_cnt = sg_active ? min(8u, cnt_max - k_off) : 0u;
        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const bool sb_ok = (!HALF_MMA && K_BITS != 16u) && (u_sb < k_cnt);
        const size_t sb_off = sb_base + size_t(pos + k_off + u_sb) * 4ul;
        const float4 ks = sb_ok ? q4_ld_bf16x4(kv.ks + sb_off) : float4(0.0f);
        const float4 kb = (sb_ok && !TQ4_C) ? q4_ld_bf16x4(kv.kb + sb_off) : float4(0.0f);

        for (uint g = 0u; g < 4u; ++g) {
            const float sc = ks[g], bi = kb[g];
            const uint2 k_g = (!HALF_MMA && K_BITS == 4u && u_sb < k_cnt) ? kw2[(h_off_tok + size_t(pos + k_off + u_sb)) * 16ul + g * 4u + c4] : uint2(0u);
            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint dk = g * 64u + sub * 32u;
                if (HALF_MMA) {
                    qsa_load_tile8x32<K_BITS, TQ4_C, SG_STR, IS_DENSE_PF>(kv_mode, false, kv, src_t_sh, IS_SPARSE, h_off_tok, sb_base,
                        IS_SPARSE ? k_off : (pos + k_off), k_cnt, dk, lane, false, sg_h[sub][sg]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg_active) {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            simdgroup_half8x8 kh, qh; simdgroup_load(kh, &sg_h[sub][sg][0][j * 8u], SG_STR, ulong2(0ul, 0ul), true);
                            simdgroup_load(qh, &q_sh[0][dk + j * 8u], Q_STR); simdgroup_multiply_accumulate(s_acc, qh, kh, s_acc);
                        }
                    }
                } else {
                    qsa_load_k_sub_f32<K_BITS, TQ4_C, SG_STR>(kv, h_off_tok, pos + k_off, k_cnt, dk, sub, u_sb, c4, c8, lane, sc, bi, k_g, sg_f[sg]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg_active) {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            simdgroup_float8x8 kf; simdgroup_load(kf, &sg_f[sg][0][j * 8u], SG_STR, ulong2(0ul, 0ul), true);
                            simdgroup_half8x8 qh;  simdgroup_load(qh, &q_sh[0][dk + j * 8u], Q_STR);
                            simdgroup_multiply_accumulate(s_acc, qsa_hfrag_to_f32<false>(qh), kf, s_acc);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        const bool full = IS_DENSE_PF && (lim_max <= 512u);
        if (full) {
            #pragma clang fp reassociate(off)
            if (sg_active) simdgroup_store(s_acc, my_s_dst, 8ul);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup bfloat* row = reinterpret_cast<threadgroup bfloat*>(p_h[sg]);
            row[pos + lane] = (lane < cnt_max) ? bfloat(*s_rd0) : bfloat(-INFINITY);
            row[pos + lane + 32u] = (lane + 32u < cnt_max) ? bfloat(*s_rd1) : bfloat(-INFINITY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (pos + TILE_T < lim_max) continue;
            float top = -INFINITY, partial = 0.0f;
            for (uint j = 4u * lane; j < lim_max; j += 128u) { const float4 v = float4(*reinterpret_cast<threadgroup bfloat4*>(row + j)); top = max(top, max(max(v.x, v.y), max(v.z, v.w))); }
            top = simd_max(top);
            for (uint base = 0u; base < lim_max; base += 128u) {
                const uint j = base + lane * 4u;
                const float4 w = fast::exp((j < lim_max ? float4(*reinterpret_cast<threadgroup bfloat4*>(row + j)) : float4(-INFINITY)) - top);
                const float blk = simd_sum(((w.x + w.y) + w.z) + w.w); if (lane == base / 128u) partial = blk;
            }
            const float inv = precise::divide(1.0f, simd_sum(partial));
            for (uint j = 4u * lane; j < ((lim_max + 7u) & ~7u); j += 128u) { threadgroup bfloat4* p4 = reinterpret_cast<threadgroup bfloat4*>(row + j); *p4 = bfloat4(fast::exp(float4(*p4) - top) * inv); }
            l_i = 1.0f; threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (sg_active) simdgroup_store(s_acc, my_s_dst, 8ul);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float my_al, w0, w1; uint my_ns;
            bool ok0 = (lane < cnt_max), ok1 = (lane + 32u < cnt_max);
            if (!IS_DENSE_PF && lane_tmask != 0ul) {
                const uint tm = uint((lane_tmask >> (l_base * 8u)) & 0xFFul);
                if (ok0) ok0 = qsa_tmask_allow(IS_SPARSE ? src_t_sh[lane] : (pos + lane), past_len, tm);
                if (ok1) ok1 = qsa_tmask_allow(IS_SPARSE ? src_t_sh[lane + 32u] : (pos + lane + 32u), past_len, tm);
            }
            qsa_online_softmax_masked<IS_DENSE_PF, IS_DENSE_PF>(s_rd0, s_rd1, ok0, ok1, HALF_MMA ? 1.0f : sc_q, m_i, l_i, my_al, my_ns, w0, w1);
            if (HALF_MMA) { p_h[sg][lane] = half(w0); p_h[sg][lane + 32u] = half(w1); }
            else          { p_f[sg][lane] = w0;       p_f[sg][lane + 32u] = w1; }
            if (lane < 8u) a_diag[sg][lane] = (lane == sg) ? my_al : 0.0f;
            if (lane == 0u) rescale_sh[sg] = my_ns;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_or((lane < 8u) ? rescale_sh[lane] : 0u) != 0u) qsa_rescale_o(o_frag, a_diag);
        }

        const uint pv_cnt = full ? lim_max : cnt_max, pv_base = full ? 0u : (IS_SPARSE ? 0u : pos), d0 = sg * 32u, g_v = sg >> 1u;
        for (uint t = 0u; t < pv_cnt; t += 8u) {
            const uint tc = min(8u, pv_cnt - t);
            if (HALF_MMA) {
                const uint slot = (t >> 3u) & 1u;
                qsa_load_tile8x32<V_BITS, TQ4_C, SG_STR, IS_DENSE_PF>(kv_mode, true, kv, src_t_sh, IS_SPARSE, h_off_tok, sb_base, pv_base + t, tc, d0, lane, full, sg_h[slot][sg]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_half8x8 ph; simdgroup_load(ph, &p_h[0][t], P_COLS);
                const simdgroup_float8x8 p32 = full ? qsa_hfrag_to_f32<false>(ph) : simdgroup_float8x8();
                const bool v_as_h = (kv_mode != Q4_KV_MODE_BF16);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 vh; simdgroup_load(vh, &sg_h[slot][sg][0][j * 8u], SG_STR);
                    if (full) simdgroup_multiply_accumulate(o_frag[j], p32, v_as_h ? qsa_hfrag_to_f32<true>(vh) : qsa_hfrag_to_f32<false>(vh), o_frag[j]);
                    else      simdgroup_multiply_accumulate(o_frag[j], ph, vh, o_frag[j]);
                }
            } else {
                qsa_load_v_sub_f32<V_BITS, TQ4_C, SG_STR>(kv, h_off_tok, sb_base, pv_base + t, tc, d0, g_v, u_sb, lane, sg_f[sg]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 pf; simdgroup_load(pf, &p_f[0][t], P_COLS);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { simdgroup_float8x8 vf; simdgroup_load(vf, &sg_f[sg][0][j * 8u], SG_STR); simdgroup_multiply_accumulate(o_frag[j], pf, vf, o_frag[j]); }
                if (t + 8u < pv_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float (*o_full)[256] = reinterpret_cast<threadgroup float (*)[256]>(&tg_mem[0]);
    const uint h_q = h_kv * GQA + sg;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(o_frag[j], &o_full[0][sg * 32u + j * 8u], 256ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool fast_g = IS_SPARSE || (!IS_DENSE_PF && (flags & QSA_FLAG_DECODE_GATE) == 0u);
    qsa_sdpa_store_o_row(a, o_full, is_tq4, single_out, fast_g, IS_DENSE_PF ? 0u : kv_mode,
        size_t(q_row_off + l_base) * hq + h_q, out_n_sp, out_sp, m_i, l_i, flags, sg, lane);
}

// Apple7 2-Q-Row SSA Direct SDPA core (31,808 B SRAM, 2x fewer K/V loads, dequants & barriers, 0-ULP).
static inline void qsa_r2_softmax_row(
    const threadgroup float (*sg_s_r)[8][16], uint pos, uint cnt_max, uint rl_r, uint past_len, uint64_t lane_tmask, uint l_idx,
    float sc_q, uint kb0, uint kb1, uint ko, uint sg, uint lane,
    thread float& m_r, thread float& l_r, threadgroup float (*p_r)[68], threadgroup float (*ad_r)[8], threadgroup uint* rs_r
) {
    const uint cr = (pos < rl_r) ? min(cnt_max, rl_r - pos) : 0u;
    bool ok0 = (lane < cr), ok1 = (lane + 32u < cr);
    if (lane_tmask != 0ul && cr > 0u) {
        const uint tm = uint((lane_tmask >> (l_idx * 8u)) & 0xFFul);
        if (ok0) ok0 = qsa_tmask_allow(pos + lane, past_len, tm);
        if (ok1) ok1 = qsa_tmask_allow(pos + lane + 32u, past_len, tm);
    }
    float my_al, w0, w1; uint my_ns;
    qsa_online_softmax_masked<false, false>(&sg_s_r[kb0][0][0] + (kb0 & 3u) * 8u + sg * 8u + ko, &sg_s_r[kb1][0][0] + (kb1 & 3u) * 8u + sg * 8u + ko, ok0, ok1, sc_q, m_r, l_r, my_al, my_ns, w0, w1);
    p_r[sg][lane] = w0; p_r[sg][lane + 32u] = w1;
    if (lane < 8u) ad_r[sg][lane] = (lane == sg) ? my_al : 0.0f;
    if (lane == 0u) rs_r[sg] = my_ns;
}

template <uint K_BITS, uint V_BITS, bool TQ4_C>
static inline void qsa_sdpa_r2_core(
    constant QsaSdpaArgs& a, QsaKvPtrs kv, uint q_row_off, uint seq_l, uint past_len, uint kv_cap,
    threadgroup uint* tg_mem, uint sg, uint lane, uint2 tg_pos, uint2 tg_cnt, uint64_t lane_tmask = 0ul
) {
    #pragma clang fp contract(off)
    constexpr uint D = Q4_QSA_D, GQA = Q4_QSA_GQA, TILE_T = 64u, Q_STR = 264u, SG_STR = 36u, P_COLS = 68u;
    const uint flags = a.p.flags, kv_mode = a.p.kv_mode, hkv = a.p.hkv ? a.p.hkv : Q4_QSA_HKV, hq = hkv * GQA;
    const bool single_out = (a.O_part == nullptr);
    const uint sp = single_out ? 0u : tg_pos.x, n_sp = single_out ? 1u : tg_cnt.x;
    const uint l_base = (single_out ? tg_pos.x : (tg_pos.y / hkv)) * 2u, h_kv = single_out ? tg_pos.y : (tg_pos.y % hkv);
    if (l_base >= seq_l || h_kv >= hkv) return;
    const bool has_r1 = (l_base + 1u < seq_l);
    const float sc_q = ((a.p.attn_scale > 0.0f) ? a.p.attn_scale : 0.0625f) * Q4_LOG2E;
    threadgroup half  (*q_sh)[8][Q_STR]     = reinterpret_cast<threadgroup half  (*)[8][Q_STR]>(&tg_mem[0]);
    threadgroup float (*sg_s)[8][8][16]     = reinterpret_cast<threadgroup float (*)[8][8][16]>(&tg_mem[2112]);
    threadgroup float (*sg_f)[8][8][SG_STR] = reinterpret_cast<threadgroup float (*)[8][8][SG_STR]>(&tg_mem[2112]);
    threadgroup float (*p_f)[8][P_COLS]     = reinterpret_cast<threadgroup float (*)[8][P_COLS]>(&tg_mem[6720]);
    threadgroup float (*a_diag)[8][8]       = reinterpret_cast<threadgroup float (*)[8][8]>(&tg_mem[7808]);
    threadgroup uint  (*rescale_sh)[8]      = reinterpret_cast<threadgroup uint  (*)[8]>(&tg_mem[7936]);

    const device bfloat *qp0 = a.Q + (size_t(q_row_off + l_base) * hq + h_kv * GQA + sg) * D;
    const device bfloat *qp1 = a.Q + (size_t(q_row_off + l_base + (has_r1 ? 1u : 0u)) * hq + h_kv * GQA + sg) * D;
    if (TQ4_C) { qsa_tq4_rot_q<true>(qp0, q_sh[0][sg], 1.0f, lane); qsa_tq4_rot_q<true>(qp1, q_sh[1][sg], 1.0f, lane); }
    else { *reinterpret_cast<threadgroup uint4*>(&q_sh[0][sg][lane * 8u]) = *reinterpret_cast<const device uint4*>(qp0 + lane * 8u); *reinterpret_cast<threadgroup uint4*>(&q_sh[1][sg][lane * 8u]) = *reinterpret_cast<const device uint4*>(qp1 + lane * 8u); }

    simdgroup_float8x8 o0[4], o1[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) { o0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); o1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    uint rl0 = past_len + l_base + 1u, rl1 = has_r1 ? (past_len + l_base + 2u) : 0u;
    if (kv_cap > 0u) { rl0 = min(rl0, kv_cap); rl1 = min(rl1, kv_cap); }
    const uint rl_max = max(rl0, rl1);
    uint t_beg = 0u, lim_max = rl_max;
    if (n_sp > 1u) {
        const uint n_tiles = (rl_max + TILE_T - 1u) / TILE_T;
        t_beg = ((sp * n_tiles) / n_sp) * TILE_T;
        lim_max = min((((sp + 1u) * n_tiles) / n_sp) * TILE_T, rl_max);
    }
    const size_t h_off_tok = size_t(h_kv) * kv_cap, sb_base = h_off_tok * 4ul;
    const uint kb0 = lane >> 3u, kb1 = kb0 + 4u, ko = lane & 7u, u_sb = lane >> 2u, c4 = lane & 3u, c8 = c4 << 3u;
    const device uint2* kw2 = reinterpret_cast<const device uint2*>(kv.kw);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = t_beg; pos < lim_max; pos += TILE_T) {
        const uint cnt_max = min(TILE_T, lim_max - pos), k_off = sg * 8u;
        const bool sg_active = (k_off < cnt_max); const uint k_cnt = sg_active ? min(8u, cnt_max - k_off) : 0u;
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const bool sb_ok = (u_sb < k_cnt); const size_t sb_off = sb_base + size_t(pos + k_off + u_sb) * 4ul;
        const float4 ks = sb_ok ? q4_ld_bf16x4(kv.ks + sb_off) : float4(0.0f), kb = (sb_ok && !TQ4_C) ? q4_ld_bf16x4(kv.kb + sb_off) : float4(0.0f);
        for (uint g = 0u; g < 4u; ++g) {
            const uint2 k_g = (K_BITS == 4u && sb_ok) ? kw2[(h_off_tok + size_t(pos + k_off + u_sb)) * 16ul + g * 4u + c4] : uint2(0u);
            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint dk = g * 64u + sub * 32u;
                qsa_load_k_sub_f32<K_BITS, TQ4_C, SG_STR>(kv, h_off_tok, pos + k_off, k_cnt, dk, sub, u_sb, c4, c8, lane, ks[g], kb[g], k_g, sg_f[sub][sg]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_active) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_float8x8 kf; simdgroup_load(kf, &sg_f[sub][sg][0][j * 8u], SG_STR, ulong2(0ul, 0ul), true);
                        simdgroup_half8x8 qh;
                        simdgroup_load(qh, &q_sh[0][0][dk + j * 8u], Q_STR); simdgroup_multiply_accumulate(s0, qsa_hfrag_to_f32<false>(qh), kf, s0);
                        simdgroup_load(qh, &q_sh[1][0][dk + j * 8u], Q_STR); simdgroup_multiply_accumulate(s1, qsa_hfrag_to_f32<false>(qh), kf, s1);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) { simdgroup_store(s0, &sg_s[0][sg][0][0] + (sg & 3u) * 8u, 8ul); simdgroup_store(s1, &sg_s[1][sg][0][0] + (sg & 3u) * 8u, 8ul); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_r2_softmax_row(sg_s[0], pos, cnt_max, rl0, past_len, lane_tmask, l_base,      sc_q, kb0, kb1, ko, sg, lane, m0, l0, p_f[0], a_diag[0], rescale_sh[0]);
        qsa_r2_softmax_row(sg_s[1], pos, cnt_max, rl1, past_len, lane_tmask, l_base + 1u, sc_q, kb0, kb1, ko, sg, lane, m1, l1, p_f[1], a_diag[1], rescale_sh[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_or((lane < 8u) ? rescale_sh[0][lane] : 0u) != 0u) qsa_rescale_o(o0, a_diag[0]);
        if (simd_or((lane < 8u) ? rescale_sh[1][lane] : 0u) != 0u) qsa_rescale_o(o1, a_diag[1]);
        const uint d0 = sg * 32u, g_v = sg >> 1u;
        for (uint t = 0u; t < cnt_max; t += 8u) {
            const uint sl = (t >> 3u) & 1u;
            qsa_load_v_sub_f32<V_BITS, TQ4_C, SG_STR>(kv, h_off_tok, sb_base, pos + t, min(8u, cnt_max - t), d0, g_v, u_sb, lane, sg_f[sl][sg]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 pf0, pf1; simdgroup_load(pf0, &p_f[0][0][t], P_COLS); simdgroup_load(pf1, &p_f[1][0][t], P_COLS);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_float8x8 vf; simdgroup_load(vf, &sg_f[sl][sg][0][j * 8u], SG_STR);
                simdgroup_multiply_accumulate(o0[j], pf0, vf, o0[j]); simdgroup_multiply_accumulate(o1[j], pf1, vf, o1[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float (*o_full)[256] = reinterpret_cast<threadgroup float (*)[256]>(&tg_mem[0]);
    const uint h_q = h_kv * GQA + sg; const bool fast_g = (flags & QSA_FLAG_DECODE_GATE) == 0u;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(o0[j], &o_full[0][sg * 32u + j * 8u], 256ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_sdpa_store_o_row(a, o_full, TQ4_C, single_out, fast_g, kv_mode, size_t(q_row_off + l_base) * hq + h_q, n_sp, sp, m0, l0, flags, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (has_r1) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(o1[j], &o_full[0][sg * 32u + j * 8u], 256ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (has_r1) qsa_sdpa_store_o_row(a, o_full, TQ4_C, single_out, fast_g, kv_mode, size_t(q_row_off + l_base + 1u) * hq + h_q, n_sp, sp, m1, l1, flags, sg, lane);
}

static inline bool qsa_lane_span(
    constant QsaSdpaArgs& a, uint flags, uint tgz, bool allow_cas,
    thread uint& b, thread uint& ro, thread uint& sl, thread uint& past, thread uint& cap, thread uint64_t& tmask
) {
    const bool is_cas = allow_cas && ((flags & QSA_FLAG_CASCADE_PREFIX) != 0u);
    const bool is_tr = !is_cas && ((flags & QSA_FLAG_TREE_RAGGED) != 0u);
    const bool m = !is_cas && (is_tr || ((flags & QSA_FLAG_BATCH_MULTI) != 0u));
    b = m ? tgz : 0u;
    if (m && b >= a.bm.batch) return false;
    ro = is_tr ? a.row_offs[b] : (b * (m ? a.bm.seq_len : a.p.seq_len));
    sl = is_tr ? a.lane_lens[b] : (m ? a.bm.seq_len : a.p.seq_len);
    past = m ? a.bm.past_lens[b] : a.p.past_len;
    cap = m ? a.bm.kv_caps[b] : a.p.kv_capacity;
    tmask = is_tr ? a.tree_masks[b] : 0ul;
    return true;
}

template <uint KB, uint VB, bool TQ4_C, bool ALLOW_R2 = false>
static inline void qsa_direct_dispatch(constant QsaSdpaArgs& a, threadgroup uint* tg_mem, uint3 tid2, uint sg, uint lane, uint3 tg_pos, uint3 tg_cnt) {
    uint b, ro, sl, past, cap; uint64_t tmask;
    if (!qsa_lane_span(a, a.p.flags, tg_pos.z, true, b, ro, sl, past, cap, tmask)) return;
    if (ALLOW_R2 && ((a.p.flags & QSA_FLAG_DIRECT_R2) != 0u)) {
        qsa_sdpa_r2_core<KB, VB, TQ4_C>(a, qsa_kv_ptrs_lane(a, b), ro, sl, past, cap, tg_mem, sg, lane, tg_pos.xy, tg_cnt.xy, tmask);
        return;
    }
    const uint sp_off = ((a.p.flags & QSA_FLAG_SPLIT_OFFSET) != 0u) ? a.bm.aux0 : 0u;
    qsa_sdpa_core<KB, VB, TQ4_C, false, false>(a, qsa_kv_ptrs_lane(a, b), ro, sl, past, cap, sp_off, tg_mem, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy, tmask);
}

// --- PSO 5 & 6: Dedicated Apple7 Direct SDPA Hot Paths (Q8 & TQ4, R=1 + 2-Q-Row R=2) ---
#define QSA_DIRECT_KERNEL(NAME, KB, VB, TQ4) \
    kernel void NAME(constant QsaSdpaArgs& a [[buffer(0)]], threadgroup uint* tg_mem [[threadgroup(0)]], uint3 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tg_pos [[threadgroup_position_in_grid]], uint3 tg_cnt [[threadgroups_per_grid]]) { qsa_direct_dispatch<KB, VB, TQ4, true>(a, tg_mem, tid2, sg, lane, tg_pos, tg_cnt); }
QSA_DIRECT_KERNEL(qwen4_qsa_sdpa_direct_q8,  8u, 8u, false)
QSA_DIRECT_KERNEL(qwen4_qsa_sdpa_direct_tq4, 4u, 4u, true)
#undef QSA_DIRECT_KERNEL

// --- PSO 7: qwen4_qsa_sdpa_prefill (Dedicated Double-Buffered Dense Prefill, 20 KiB SRAM) ---

kernel void qwen4_qsa_sdpa_prefill(
    constant QsaSdpaArgs& a [[buffer(0)]], threadgroup uint* tg_mem [[threadgroup(0)]],
    uint3 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg_pos [[threadgroup_position_in_grid]]
) {
    const QsaKvPtrs kv = qsa_kv_ptrs_lane(a, 0u); const uint m = a.p.kv_mode;
    if (m == QSA_KV_MODE_Q8)       qsa_sdpa_core<8u, 8u, false, false, true>(a, kv, 0u, a.p.seq_len, a.p.past_len, a.p.kv_capacity, 0u, tg_mem, tid2.x, sg, lane, tg_pos.xy, uint2(1u, 1u));
    else if (m == QSA_KV_MODE_TQ4) qsa_sdpa_core<4u, 4u, true,  false, true>(a, kv, 0u, a.p.seq_len, a.p.past_len, a.p.kv_capacity, 0u, tg_mem, tid2.x, sg, lane, tg_pos.xy, uint2(1u, 1u));
    else                           qsa_sdpa_core<0u, 0u, false, false, true>(a, kv, 0u, a.p.seq_len, a.p.past_len, a.p.kv_capacity, 0u, tg_mem, tid2.x, sg, lane, tg_pos.xy, uint2(1u, 1u));
}

// --- PSO 8: qwen4_qsa_sdpa_general (Direct Other + BF16 32-Chain + Sparse P1/Union4/SP) ---

static inline void qsa_chain32_accum(float4 qa, float4 qb, float4 ka, float4 kb, float4 va, float4 vb, thread float& m, thread float& sum, thread float4& oa, thread float4& ob) {
    #pragma clang fp reassociate(off)
    float s = 0.0f; s += qa.x*ka.x; s += qa.y*ka.y; s += qa.z*ka.z; s += qa.w*ka.w; s += qb.x*kb.x; s += qb.y*kb.y; s += qb.z*kb.z; s += qb.w*kb.w;
    s = simd_sum(s); const float top = max(m, s), fac = fast::exp(m - top), w = fast::exp(s - top);
    m = top; sum = sum * fac + w; oa = oa * fac + w * va; ob = ob * fac + w * vb;
}

static inline void qsa_load_kv8_union(uint kv_mode, bool is_v, QsaKvPtrs kv, size_t h_tok, size_t sb_base, uint tok, uint lane, thread half4& ha, thread half4& hb) {
    qsa_load_kv8_h4<0u, false, false>(kv_mode, is_v, kv, h_tok, sb_base, tok, (lane >> 2u) * 32u, lane & 3u, false, ha, hb);
}
static inline void qsa_tg_ld_h4x2(const threadgroup half* row, uint lane, thread float4& a, thread float4& b) {
    const threadgroup half4* r4 = reinterpret_cast<const threadgroup half4*>(row); a = float4(r4[lane * 2u]); b = float4(r4[lane * 2u + 1u]);
}
static inline void qsa_st_part32(constant QsaSdpaArgs& a, uint h, uint sp, uint lane, float4 oa, float4 ob, float m, float s) {
    device float4* p = reinterpret_cast<device float4*>(a.O_part + (size_t(h) * 32ul + sp) * Q4_QSA_D);
    p[lane * 2u] = oa; p[lane * 2u + 1u] = ob; if (lane == 0u) { a.M_part[h * 32u + sp] = m; a.L_part[h * 32u + sp] = s; }
}

static inline void qsa_sdpa_union4_impl(
    constant QsaSdpaArgs& a, QsaKvPtrs kv, uint b, uint q_row_off, uint seq_l, uint past_len, uint kv_cap,
    threadgroup uint* tg_mem, uint tid, uint sg, uint lane, uint2 tg_pos, uint2 tg_cnt
) {
    #pragma clang fp contract(off)
    constexpr uint D = Q4_QSA_D, GQA = Q4_QSA_GQA;
    const uint kv_mode = a.p.kv_mode, hkv = a.p.hkv ? a.p.hkv : Q4_QSA_HKV; const bool is_tq4 = (kv_mode == QSA_KV_MODE_TQ4);
    const uint sp = tg_pos.x, n_sp = tg_cnt.x, h_kv = tg_pos.y % hkv, t0 = (tg_pos.y / hkv) * 4u;
    if (h_kv >= hkv || sp >= n_sp || t0 >= seq_l) return;
    const uint hq = hkv * GQA, h = h_kv * GQA + sg, n_tok = min(4u, seq_l - t0), tbits = (1u << n_tok) - 1u;
    const float sc_q = ((a.p.attn_scale > 0.0f) ? a.p.attn_scale : 0.0625f) * Q4_LOG2E;
    threadgroup half (*tg_k)[256] = reinterpret_cast<threadgroup half (*)[256]>(&tg_mem[0]), (*tg_v)[256] = reinterpret_cast<threadgroup half (*)[256]>(&tg_mem[512]), (*tq_s)[256] = reinterpret_cast<threadgroup half (*)[256]>(&tg_mem[1024]);
    float4 qa[4], qb[4], aa[4], ab[4]; float m[4], l[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        if (j < n_tok) {
            const device bfloat* qp = a.Q + (size_t(q_row_off + t0 + j) * hq + h) * D;
            if (is_tq4) { qsa_tq4_rot_q<false>(qp, tq_s[sg], sc_q, lane); threadgroup_barrier(mem_flags::mem_threadgroup); qsa_tg_ld_h4x2(tq_s[sg], lane, qa[j], qb[j]); threadgroup_barrier(mem_flags::mem_threadgroup); }
            else { float4 f0, f1; q4_ld_bf16x8(qp + lane * 8u, f0, f1); qa[j] = f0 * sc_q; qb[j] = f1 * sc_q; }
        } else { qa[j] = qb[j] = float4(0.0f); if (is_tq4) { threadgroup_barrier(mem_flags::mem_threadgroup); threadgroup_barrier(mem_flags::mem_threadgroup); } }
        aa[j] = ab[j] = float4(0.0f); m[j] = -INFINITY; l[j] = 0.0f;
    }
    const size_t h_tok = size_t(h_kv) * kv_cap, sb_base = h_tok * 4ul;
    const device uint2* uent = reinterpret_cast<const device uint2*>(a.idx) + size_t(b) * a.p.max_blocks;
    const uint U = reinterpret_cast<const device uint*>(a.row_lens)[b], u0 = (U * sp) / n_sp, u1 = (U * (sp + 1u)) / n_sp, tk = (tid & 127u) >> 5u, l_kv = tid & 31u;
    const bool lv = (tid >= 128u);
    for (uint u = u0; u < u1; ++u) {
        const uint2 ent = uent[u]; const uint mm = (ent.y >> t0) & tbits; if (!mm) continue;
        half4 ha, hb; qsa_load_kv8_union(kv_mode, lv, kv, h_tok, sb_base, (ent.x << 2u) + tk, l_kv, ha, hb);
        threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(lv ? tg_v[tk] : tg_k[tk]); d4[l_kv * 2u] = ha; d4[l_kv * 2u + 1u] = hb;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half4 ka[4], kb[4];
        #pragma unroll
        for (uint ki = 0u; ki < 4u; ++ki) { ka[ki] = reinterpret_cast<const threadgroup half4*>(tg_k[ki])[lane * 2u]; kb[ki] = reinterpret_cast<const threadgroup half4*>(tg_k[ki])[lane * 2u + 1u]; }
        float pv[4][4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) if ((mm & (1u << j)) != 0u) {
            float sc[4];
            #pragma unroll
            for (uint ki = 0u; ki < 4u; ++ki) sc[ki] = simd_sum(dot(qa[j], float4(ka[ki])) + dot(qb[j], float4(kb[ki])));
            const float mt = max(max(sc[0], sc[1]), max(sc[2], sc[3])), mn = (l[j] == 0.0f) ? mt : max(m[j], mt), al = (l[j] == 0.0f) ? 0.0f : metal::fast::exp2(m[j] - mn);
            #pragma unroll
            for (uint ki = 0u; ki < 4u; ++ki) pv[j][ki] = metal::fast::exp2(sc[ki] - mn);
            m[j] = mn; l[j] = fma(l[j], al, (pv[j][0] + pv[j][1]) + (pv[j][2] + pv[j][3])); aa[j] *= al; ab[j] *= al;
        }
        #pragma unroll
        for (uint vi = 0u; vi < 4u; ++vi) {
            float4 va, vb; qsa_tg_ld_h4x2(tg_v[vi], lane, va, vb);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) if ((mm & (1u << j)) != 0u) { aa[j] = fma(pv[j][vi], va, aa[j]); ab[j] = fma(pv[j][vi], vb, ab[j]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sp + 1u == n_sp) {
        #pragma unroll
        for (uint j = 0u; j < 4u && j < n_tok; ++j) {
            const uint len = min(kv_cap, past_len + t0 + j + 1u);
            for (uint tp = (len >> 2u) << 2u; tp < len; ++tp) {
                half4 ka, kb, vah, vbh;
                qsa_load_kv8_union(kv_mode, false, kv, h_tok, sb_base, tp, lane, ka, kb); qsa_load_kv8_union(kv_mode, true, kv, h_tok, sb_base, tp, lane, vah, vbh);
                const float sc = simd_sum(dot(qa[j], float4(ka)) + dot(qb[j], float4(kb))), mn = (l[j] == 0.0f) ? sc : max(m[j], sc);
                const float al = (l[j] == 0.0f) ? 0.0f : metal::fast::exp2(m[j] - mn), p = metal::fast::exp2(sc - mn);
                m[j] = mn; l[j] = fma(l[j], al, p); aa[j] = fma(p, float4(vah), aa[j] * al); ab[j] = fma(p, float4(vbh), ab[j] * al);
            }
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u && j < n_tok; ++j) {
        const size_t oi = (size_t(q_row_off + t0 + j) * hq + h) * n_sp + sp;
        if (is_tq4) {
            threadgroup float* ostg = reinterpret_cast<threadgroup float*>(tq_s[sg]);
            #pragma unroll
            for (uint hi = 0u; hi < 2u; ++hi) {
                if ((hi == 0u) ? (lane < 16u) : (lane >= 16u)) { reinterpret_cast<threadgroup float4*>(ostg)[(lane & 15u) * 2u] = aa[j]; reinterpret_cast<threadgroup float4*>(ostg)[(lane & 15u) * 2u + 1u] = ab[j]; }
                threadgroup_barrier(mem_flags::mem_threadgroup); qsa_tq4_inv_o(ostg, a.O_part + oi * D + hi * 128u, 2u, lane);
                if (hi == 0u || j + 1u < n_tok) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else { device float4* op4 = reinterpret_cast<device float4*>(a.O_part + oi * D); op4[lane * 2u] = aa[j]; op4[lane * 2u + 1u] = ab[j]; }
        if (lane == 0u) { a.M_part[oi] = (l[j] > 0.0f) ? m[j] : -INFINITY; a.L_part[oi] = l[j]; }
    }
}

kernel void qwen4_qsa_sdpa_general(
    constant QsaSdpaArgs& a [[buffer(0)]], threadgroup uint* tg_mem [[threadgroup(0)]],
    uint3 tid2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg_pos [[threadgroup_position_in_grid]], uint3 tg_cnt [[threadgroups_per_grid]]
) {
    const uint op = a.bm.aux1, flags = a.p.flags, kv_mode = a.p.kv_mode;
    if (op == QSA_SDPA_MODE_DIRECT) {
        if (kv_mode == Q4_KV_MODE_BF16) {
            uint b, ro, sl, past, cap; uint64_t tmask;
            if (!qsa_lane_span(a, flags, tg_pos.z, true, b, ro, sl, past, cap, tmask)) return;
            if ((flags & (QSA_FLAG_CASCADE_PREFIX | QSA_FLAG_SPLIT_OFFSET | QSA_FLAG_TREE_RAGGED)) == 0u && tg_cnt.x == 32u) {
                constexpr uint D = Q4_QSA_D; const uint hkv = a.p.hkv ? a.p.hkv : Q4_QSA_HKV, sp = tg_pos.x, hq = hkv * Q4_QSA_GQA;
                const bool f2 = (sl == 2u && tg_cnt.y == hkv); const uint kvh = f2 ? tg_pos.y : (tg_pos.y % hkv), row = f2 ? 0u : (tg_pos.y / hkv);
                const uint h0 = (ro + row) * hq + kvh * Q4_QSA_GQA + sg, h1 = h0 + hq, l0 = min(cap, past + row + 1u), l1 = f2 ? min(cap, past + 2u) : l0;
                const float scale = (a.p.attn_scale > 0.0f) ? a.p.attn_scale : 0.0625f;
                const device bfloat *K = reinterpret_cast<const device bfloat*>(a.k_w[b]), *V = reinterpret_cast<const device bfloat*>(a.v_w[b]);
                float4 q0a, q0b, q1a(0.0f), q1b(0.0f), o0a(0.0f), o0b(0.0f), o1a(0.0f), o1b(0.0f);
                q4_ld_bf16x8(a.Q + size_t(h0) * D + lane * 8u, q0a, q0b); q0a *= scale; q0b *= scale;
                if (f2) { q4_ld_bf16x8(a.Q + size_t(h1) * D + lane * 8u, q1a, q1b); q1a *= scale; q1b *= scale; }
                float m0 = -FLT_MAX, s0 = 0.0f, m1 = -FLT_MAX, s1 = 0.0f;
                for (uint i = sp; i < l1; i += 32u) {
                    const size_t off = (size_t(kvh) * cap + i) * D + lane * 8u; float4 ka, kb, va, vb;
                    q4_ld_bf16x8(K + off, ka, kb); q4_ld_bf16x8(V + off, va, vb);
                    if (i < l0) qsa_chain32_accum(q0a, q0b, ka, kb, va, vb, m0, s0, o0a, o0b);
                    if (f2)     qsa_chain32_accum(q1a, q1b, ka, kb, va, vb, m1, s1, o1a, o1b);
                }
                qsa_st_part32(a, h0, sp, lane, o0a, o0b, m0, s0); if (f2) qsa_st_part32(a, h1, sp, lane, o1a, o1b, m1, s1);
                return;
            }
            qsa_direct_dispatch<16u, 16u, false>(a, tg_mem, tid2, sg, lane, tg_pos, tg_cnt);
        } else if (kv_mode == Q4_KV_MODE_Q84) qsa_direct_dispatch<8u, 4u, false>(a, tg_mem, tid2, sg, lane, tg_pos, tg_cnt);
        else                                  qsa_direct_dispatch<4u, 4u, false>(a, tg_mem, tid2, sg, lane, tg_pos, tg_cnt);
        return;
    }
    uint b, ro, sl, past, cap; uint64_t tmask;
    if (!qsa_lane_span(a, flags, tg_pos.z, false, b, ro, sl, past, cap, tmask)) return;
    const QsaKvPtrs kv = qsa_kv_ptrs_lane(a, b);
    if (op == QSA_SDPA_MODE_SPARSE_UNION4)
        qsa_sdpa_union4_impl(a, kv, b, ro, sl, ((flags & (QSA_FLAG_TREE_RAGGED | QSA_FLAG_BATCH_MULTI)) != 0u) ? reinterpret_cast<const device uint*>(a.row_lens)[4u + b] : a.p.past_len, cap, tg_mem, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy);
    else qsa_sdpa_core<0u, 0u, false, true, false>(a, kv, ro, sl, past, cap, a.bm.aux0, tg_mem, tid2.x, sg, lane, tg_pos.xy, tg_cnt.xy, tmask);
}

// --- PSO 9: qwen4_qsa_sdpa_p2 (4 Q Heads / TG, 128-bit Gate/Out + BF16 32-Chain) ---

kernel void qwen4_qsa_sdpa_p2(
    constant QsaP2Args& a [[buffer(0)]], uint2 tid2 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg_sz [[threads_per_threadgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    #pragma clang fp contract(off)
    constexpr uint D = Q4_QSA_D;
    const uint hq = a.p.hq ? a.p.hq : Q4_QSA_HQ, total_heads = a.p.seq_len * hq, n_sp = a.p.n_splits;
    if (a.p.kv_mode == Q4_KV_MODE_BF16 && n_sp == 32u) {
        const uint d = tid2.x, lhq = tg_pos.y; if (lhq >= total_heads || d >= D) return;
        const size_t orow = size_t(lhq) * D, grow = (a.p.flags & QSA_FLAG_Q_INTERLEAVED_GATE) ? (size_t(lhq) * (2ul * D) + D) : orow;
        threadgroup float ot[32][33]; const uint ml = lhq * 32u + lane;
        const float m = a.M_part[ml], w = fast::exp(m - simd_max(m)), sum = simd_sum(a.L_part[ml] * w);
        const size_t obase = size_t(lhq) * 32ul * D;
        for (uint blk = 0u; blk < 8u; ++blk) {
            const uint cb = blk * 32u;
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) ot[sub * 8u + sg][lane] = a.O_part[obase + size_t(sub * 8u + sg) * D + cb + lane];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rv[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) rv[i] = precise::divide(simd_sum(ot[lane][sg * 4u + i] * w), sum);
            if (lane == 0u) {
                const uint c4 = cb + sg * 4u; const device bfloat* gp = a.Gate + grow + c4;
                *reinterpret_cast<device bfloat4*>(a.Out + orow + c4) = bfloat4(
                    bfloat(rv[0]) * q4_sigmoid_bf16(gp[0]), bfloat(rv[1]) * q4_sigmoid_bf16(gp[1]),
                    bfloat(rv[2]) * q4_sigmoid_bf16(gp[2]), bfloat(rv[3]) * q4_sigmoid_bf16(gp[3]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    const uint lhq = tg_pos.y * (tg_sz.x >> 5u) + sg; if (lhq >= total_heads) return;
    const size_t orow = size_t(lhq) * D, grow = (a.p.flags & QSA_FLAG_Q_INTERLEAVED_GATE) ? (size_t(lhq) * (2ul * D) + D) : orow, mlb = size_t(lhq) * n_sp;
    float ws = 0.0f, l_tot = 0.0f, m_max = -INFINITY;
    if (n_sp <= 32u) {
        const float ms = (lane < n_sp) ? a.M_part[mlb + lane] : -INFINITY, ls = (lane < n_sp) ? a.L_part[mlb + lane] : 0.0f;
        m_max = simd_max(ms); ws = (lane < n_sp && ls > 0.0f) ? metal::fast::exp2(ms - m_max) : 0.0f; l_tot = simd_sum(ls * ws);
    } else {
        for (uint s = 0u; s < n_sp; ++s) m_max = max(m_max, a.M_part[mlb + s]);
        for (uint s = 0u; s < n_sp; ++s) if (a.L_part[mlb + s] > 0.0f) l_tot = fma(a.L_part[mlb + s], metal::fast::exp2(a.M_part[mlb + s] - m_max), l_tot);
    }
    const float inv_l = (l_tot > 0.0f) ? precise::divide(1.0f, l_tot) : 0.0f;
    const bool fast_g = (a.p.seq_len > 2u) && !(a.p.flags & QSA_FLAG_DECODE_GATE);
    const uint d8 = lane * 8u; float4 o0(0.0f), o1(0.0f);
    for (uint s = 0u; s < n_sp; ++s) {
        const float w = (n_sp <= 32u) ? simd_shuffle(ws, s) : ((a.L_part[mlb + s] > 0.0f) ? metal::fast::exp2(a.M_part[mlb + s] - m_max) : 0.0f);
        if (w != 0.0f) { const device float4* op4 = reinterpret_cast<const device float4*>(a.O_part + (mlb + s) * D + d8); o0 = fma(op4[0], w, o0); o1 = fma(op4[1], w, o1); }
    }
    qsa_apply_gate8_st(o0 * inv_l, o1 * inv_l, a.Gate + grow + d8, a.Out + orow + d8, fast_g, a.p.kv_mode);
}
