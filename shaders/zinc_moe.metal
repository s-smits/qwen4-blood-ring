#include "common.h"

// ============================================================================
// Qwen4-35B-A3B Standalone Metal 3.2 MoE Kernels (Zero MLX)
//   1. Zinc v3_pairs Decode / Verify (T <= 16)
//   2. Prefill MoE Direct (arbitrary T)
//   3. Prefill MoE Grouped MMA (T >= 128) & 3-Tier LPT Indirect QMV (33..127)
// ============================================================================

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
constant constexpr uint ZN_FLAG_NORM_TOPK       = 1u << 0u;
constant constexpr uint ZN_FLAG_ADD_SHARED      = 1u << 1u;
constant constexpr uint ZN_FLAG_SHGATE_Q8       = 1u << 2u;
constant constexpr uint ZN_FLAG_SHARED_PREGATED = 1u << 3u;
constant constexpr uint ZN_FLAG_SKIP_SHGATE     = 1u << 4u;

// ============================================================================
// File-Local Helpers (all prefixed zn_)
// ============================================================================

static inline bfloat zn_bf16_swiglu(float g, float u) {
    const float gr = float(bfloat(g));
    const float ur = float(bfloat(u));
    return bfloat((gr * precise::divide(1.0f, 1.0f + precise::exp(-gr))) * ur);
}

static inline bfloat zn_prefill_swiglu(float g, float u) {
    return bfloat(float(q4_silu_bf16(bfloat(g))) * float(bfloat(u)));
}

static inline float4 zn_load_shgate_w4(
    const device uint32_t* W_shgate, const device bfloat* W_shgate_s, const device bfloat* W_shgate_b,
    uint vi, bool is_q8
) {
    if (is_q8) return q4_dequant_q8_x4(W_shgate[vi], float(W_shgate_s[vi >> 4u]), float(W_shgate_b[vi >> 4u]));
    return float4(reinterpret_cast<const device bfloat4*>(W_shgate)[vi]);
}

// Exact MLX BF16 softmax + top-8 selection (1 simdgroup over row_logits[256]).
static inline void zn_exact_topk8(
    const device bfloat* row_logits, uint lane, thread uint* sel_i, thread float* sel_p
) {
    float ld[2][4];
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s)
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i)
            ld[s][i] = float(row_logits[(s * 32u + lane) * 4u + i]);

    float lane_max = -INFINITY;
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
        float m = -numeric_limits<float>::max();
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) m = (m < ld[s][i]) ? ld[s][i] : m;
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
            const float e = fast::exp(ld[s][i] - maxval);
            ld[s][i] = e;
            n += e;
        }
        n = simd_sum(n);
        lane_sum = (lane == s) ? n : lane_sum;
    }
    const float normalizer = precise::divide(1.0f, simd_sum(lane_sum));

    uint key[8];
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s)
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint expert = (s * 32u + lane) * 4u + i;
            const float val = float(bfloat(ld[s][i] * normalizer));
            key[s * 4u + i] = isnan(val) ? 0u : ((((as_type<uint>(val) >> 16u) + 1u) << 16u) | expert);
        }

    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint best = 0u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) best = max(best, key[k]);
        const uint sel = simd_max(best);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) key[k] = (key[k] == sel) ? 0u : key[k];
        sel_p[j] = (sel == 0u) ? -INFINITY : as_type<float>(((sel >> 16u) - 1u) << 16u);
        sel_i[j] = (sel == 0u) ? Q4_MOE_EXPERTS : (sel & 0xffffu);
    }
}

template <uint MAX_T, bool IS_SHGATE>
static inline void zn_rtr_row_block(
    const device ushort4* X4,
    const device ushort4* Wr4,
    const device uint32_t* W_shgate, const device bfloat* W_shgate_s, const device bfloat* W_shgate_b,
    device bfloat* logits, device float* out_shgate,
    uint expert, uint lane, uint t_base, uint n_tok, bool is_q8
) {
    float acc[MAX_T] = {};
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const uint vi = lane + i * 32u;
        const float4 w = IS_SHGATE
            ? float4(bfloat4(zn_load_shgate_w4(W_shgate, W_shgate_s, W_shgate_b, vi, is_q8)))
            : q4_u16x4_to_f4(Wr4[vi]);
        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            if (t < n_tok) acc[t] += dot(w, q4_u16x4_to_f4(X4[(t_base + t) * 512u + vi]));
        }
    }
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        if (t < n_tok) {
            const float s = simd_sum(acc[t]);
            if (lane == 0u) {
                if (IS_SHGATE) out_shgate[t_base + t] = float(q4_sigmoid_bf16(bfloat(s)));
                else           logits[(t_base + t) * Q4_MOE_EXPERTS + expert] = bfloat(s);
            }
        }
    }
}

template <bool IS_SHGATE>
static inline void zn_rtr_dispatch_t(
    const device ushort4* X4, const device ushort4* Wr4,
    const device uint32_t* W_shgate, const device bfloat* W_shgate_s, const device bfloat* W_shgate_b,
    device bfloat* logits, device float* out_shgate,
    uint expert, uint lane, uint T, bool is_q8
) {
    if (T == 1u)       zn_rtr_row_block<1u,  IS_SHGATE>(X4, Wr4, W_shgate, W_shgate_s, W_shgate_b, logits, out_shgate, expert, lane, 0u, 1u, is_q8);
    else if (T <= 4u)  zn_rtr_row_block<4u,  IS_SHGATE>(X4, Wr4, W_shgate, W_shgate_s, W_shgate_b, logits, out_shgate, expert, lane, 0u, T, is_q8);
    else if (T <= 8u)  zn_rtr_row_block<8u,  IS_SHGATE>(X4, Wr4, W_shgate, W_shgate_s, W_shgate_b, logits, out_shgate, expert, lane, 0u, T, is_q8);
    else if (T <= 16u) zn_rtr_row_block<16u, IS_SHGATE>(X4, Wr4, W_shgate, W_shgate_s, W_shgate_b, logits, out_shgate, expert, lane, 0u, T, is_q8);
    else {
        for (uint tb = 0u; tb < T; tb += 16u)
            zn_rtr_row_block<16u, IS_SHGATE>(X4, Wr4, W_shgate, W_shgate_s, W_shgate_b, logits, out_shgate, expert, lane, tb, min(16u, T - tb), is_q8);
    }
}

static inline void zn_dequant_q4_x16_to_tg_half4(uint2 p, float sc, float bi, threadgroup half4* dst) {
    half4 q0, q1, q2, q3;
    q4_q4_unpack16_swar(p, q0, q1, q2, q3);
    dst[0] = q4_clamp_h4(fma(float4(q0), sc, bi));
    dst[1] = q4_clamp_h4(fma(float4(q1), sc, bi));
    dst[2] = q4_clamp_h4(fma(float4(q2), sc, bi));
    dst[3] = q4_clamp_h4(fma(float4(q3), sc, bi));
}

// Shared 12.5 KiB TG memory layout for hot expert-grouped Q4 MMA kernels (2 TGs/core on Apple7 & Apple9).
union ZnGroupedSmem {
    struct {
        half Xs[32][40];
        half Ws[128][40];
    } hot;
    float stage[16][132];
};

template <bool IS_GU>
static inline void zn_grouped_store_stage(
    threadgroup float (*stage)[132], const device uint32_t* sorted_ts, device bfloat* out_buf,
    uint pos, uint row_base, uint cnt_tile, uint row_off, uint er, uint ec
) {
    constexpr uint OUT_STRIDE = IS_GU ? Q4_MOE_INTER : Q4_HIDDEN_SIZE;
    if (row_off + er >= cnt_tile) return;
    const uint ts_e = sorted_ts[pos + row_off + er];
    if (IS_GU) {
        const uint ec4 = ec << 2u;
        const float4 gv = *reinterpret_cast<const threadgroup float4*>(&stage[er][ec4]);
        const float4 uv = *reinterpret_cast<const threadgroup float4*>(&stage[er][64u + ec4]);
        *reinterpret_cast<device bfloat4*>(out_buf + ulong(ts_e) * OUT_STRIDE + row_base + ec4) = bfloat4(
            zn_prefill_swiglu(gv.x, uv.x), zn_prefill_swiglu(gv.y, uv.y),
            zn_prefill_swiglu(gv.z, uv.z), zn_prefill_swiglu(gv.w, uv.w)
        );
    } else {
        const uint ec8 = ec << 3u;
        device bfloat* ddst = out_buf + ulong(ts_e) * OUT_STRIDE + row_base + ec8;
        const threadgroup float4* src4 = reinterpret_cast<const threadgroup float4*>(&stage[er][ec8]);
        q4_st_bf16x4(ddst + 0u, src4[0]);
        q4_st_bf16x4(ddst + 4u, src4[1]);
    }
}

template <uint N_M8, uint K_STEPS, bool IS_GU>
static inline void zn_grouped_mma_tile(
    threadgroup ZnGroupedSmem& smem,
    const device bfloat* X_in, const device uint32_t* sorted_ts,
    const device uint2* w2_ptr, Q4Affine meta, ulong first_group,
    device bfloat* out_buf, uint pos, uint cnt_tile, uint row_base, uint sg, uint tid
) {
    constexpr uint K = K_STEPS * 32u, BK = 32u, BK_PAD = 40u, STAGE_LD = 132u;
    constexpr uint M_LIM = N_M8 * 8u;
    constexpr uint TM = (N_M8 <= 3u) ? N_M8 : 2u;
    constexpr uint TN = (N_M8 <= 3u) ? 2u : 4u;

    const uint x_row = tid >> 3u, x_col = (tid & 7u) << 2u;
    const uint wr = tid >> 1u, w_half = tid & 1u;
    const uint er = tid >> 4u, ec = tid & 15u;
    const uint my_ts = (x_row < cnt_tile) ? sorted_ts[pos + x_row] : 0u;
    const uint my_in_row = IS_GU ? (my_ts >> 3u) : my_ts;

    const uint sg_m = sg >> 2u, sg_n = sg & 3u;
    const uint m0_sg = (N_M8 <= 3u) ? 0u : (sg_m * 16u);
    const uint w_sg_row = (N_M8 <= 3u) ? (sg << 4u) : (sg_n << 5u);

    simdgroup_float8x8 acc[TM][TN];
    #pragma unroll
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma unroll
        for (uint tn = 0u; tn < TN; ++tn)
            acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device ushort4* x_row_ptr = reinterpret_cast<const device ushort4*>(X_in + ulong(my_in_row) * K + x_col);
    ushort4 x_cur = (x_row < cnt_tile) ? x_row_ptr[0] : ushort4(0u);
    uint2 w_cur = w2_ptr[0];
    float2 sb = meta.load(first_group);

    for (uint k_step = 0u; k_step < K_STEPS; ++k_step) {
        if (x_row < M_LIM) {
            *reinterpret_cast<threadgroup half4*>(&smem.hot.Xs[x_row][x_col]) =
                (x_row < cnt_tile) ? q4_clamp_h4(q4_u16x4_to_f4(x_cur)) : half4(0.0h);
        }
        zn_dequant_q4_x16_to_tg_half4(w_cur, sb.x, sb.y, reinterpret_cast<threadgroup half4*>(&smem.hot.Ws[wr][w_half << 4u]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_step + 1u < K_STEPS) {
            const uint nk = k_step + 1u;
            if (x_row < cnt_tile) x_cur = x_row_ptr[nk << 3u];
            w_cur = w2_ptr[nk << 1u];
            if ((k_step & 1u) == 1u) sb = meta.load(first_group + (nk >> 1u));
        }

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 A[TM];
            #pragma unroll
            for (uint tm = 0u; tm < TM; ++tm)
                simdgroup_load(A[tm], &smem.hot.Xs[m0_sg + tm * 8u][kk], BK_PAD, ulong2(0ul, 0ul), false);
            #pragma unroll
            for (uint tn = 0u; tn < TN; ++tn) {
                simdgroup_half8x8 B;
                simdgroup_load(B, &smem.hot.Ws[w_sg_row + tn * 8u][kk], BK_PAD, ulong2(0ul, 0ul), true);
                #pragma unroll
                for (uint tm = 0u; tm < TM; ++tm)
                    simdgroup_multiply_accumulate(acc[tm][tn], A[tm], B, acc[tm][tn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (N_M8 <= 3u || sg_m == 0u) {
        constexpr uint P0_TM = (N_M8 == 1u) ? 1u : 2u;
        #pragma unroll
        for (uint tm = 0u; tm < P0_TM; ++tm)
            #pragma unroll
            for (uint tn = 0u; tn < TN; ++tn)
                simdgroup_store(acc[tm][tn], &smem.stage[tm * 8u][w_sg_row + tn * 8u], STAGE_LD, ulong2(0ul, 0ul), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    zn_grouped_store_stage<IS_GU>(smem.stage, sorted_ts, out_buf, pos, row_base, cnt_tile, 0u, er, ec);

    if (N_M8 >= 3u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (N_M8 == 3u) {
            constexpr uint P1_IDX = (N_M8 == 3u) ? 2u : 0u;
            #pragma unroll
            for (uint tn = 0u; tn < TN; ++tn)
                simdgroup_store(acc[P1_IDX][tn], &smem.stage[0u][w_sg_row + tn * 8u], STAGE_LD, ulong2(0ul, 0ul), false);
        } else if (sg_m == 1u) {
            constexpr uint P1_TM = (N_M8 == 4u) ? 2u : 0u;
            #pragma unroll
            for (uint tm = 0u; tm < P1_TM; ++tm)
                #pragma unroll
                for (uint tn = 0u; tn < TN; ++tn)
                    simdgroup_store(acc[tm][tn], &smem.stage[tm * 8u][w_sg_row + tn * 8u], STAGE_LD, ulong2(0ul, 0ul), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        zn_grouped_store_stage<IS_GU>(smem.stage, sorted_ts, out_buf, pos, row_base, cnt_tile, 16u, er, ec);
    }
}

template <uint K_STEPS, bool IS_GU>
static inline void zn_grouped_mma_run(
    threadgroup ZnGroupedSmem& smem,
    const device bfloat* X_in, const device uint32_t* sorted_ts,
    const device uint2* w2_ptr, Q4Affine meta, ulong first_group,
    device bfloat* out_buf, uint start, uint end, uint row_base, uint sg, uint tid
) {
    for (uint pos = start; pos < end; pos += 32u) {
        const uint cnt_tile = min(32u, end - pos);
        const uint n_m8 = (cnt_tile + 7u) >> 3u;
        if (n_m8 == 1u)      zn_grouped_mma_tile<1u, K_STEPS, IS_GU>(smem, X_in, sorted_ts, w2_ptr, meta, first_group, out_buf, pos, cnt_tile, row_base, sg, tid);
        else if (n_m8 == 2u) zn_grouped_mma_tile<2u, K_STEPS, IS_GU>(smem, X_in, sorted_ts, w2_ptr, meta, first_group, out_buf, pos, cnt_tile, row_base, sg, tid);
        else if (n_m8 == 3u) zn_grouped_mma_tile<3u, K_STEPS, IS_GU>(smem, X_in, sorted_ts, w2_ptr, meta, first_group, out_buf, pos, cnt_tile, row_base, sg, tid);
        else                 zn_grouped_mma_tile<4u, K_STEPS, IS_GU>(smem, X_in, sorted_ts, w2_ptr, meta, first_group, out_buf, pos, cnt_tile, row_base, sg, tid);
        if (pos + 32u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline float zn_prefill_dot16(uint2 p, const thread float* xt, float2 sb, float sx) {
    const ushort4 codes = as_type<ushort4>(p);
    float d = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        d += xt[4u * j] * (codes[j] & 15u) + xt[4u * j + 1u] * (codes[j] & 240u)
           + xt[4u * j + 2u] * (codes[j] & 3840u) + xt[4u * j + 3u] * (codes[j] & 61440u);
    }
    return fma(sb.x, d, sx * sb.y);
}

// ============================================================================
// PART 1: Zinc v3_pairs Decode / Verify Kernels (T <= 16)
// ============================================================================

// Fast 4-SG (128-thread) split-K single-row Q8/BF16 shared_expert_gate [n_tok] (1 uint4 weight load/thread).
// Uses caller's existing TG scratch (`stage`, >= 32 floats) so TG mem stays unchanged.
static inline void zn_shgate_4sg(
    const device bfloat* x_tile,
    const device uint32_t* w0, const device bfloat* s0, const device bfloat* b0,
    device float* out_shgate, threadgroup float* stage,
    uint t_base, uint n_tok, bool is_q8, uint tid, uint sg, uint lane
) {
    float4 d0, d1, d2, d3;
    if (is_q8) {
        const uint4 wv = reinterpret_cast<const device uint4*>(w0)[tid];
        const uint g = tid >> 2u;
        const float sc = float(s0[g]), bi = float(b0[g]);
        d0 = float4(bfloat4(fma(q4_q8_unpack_swar(wv.x), sc, bi)));
        d1 = float4(bfloat4(fma(q4_q8_unpack_swar(wv.y), sc, bi)));
        d2 = float4(bfloat4(fma(q4_q8_unpack_swar(wv.z), sc, bi)));
        d3 = float4(bfloat4(fma(q4_q8_unpack_swar(wv.w), sc, bi)));
    } else {
        const device uint4* wb = reinterpret_cast<const device uint4*>(w0) + tid * 2u;
        q4_uint4_to_f32x2(wb[0], d0, d1);
        q4_uint4_to_f32x2(wb[1], d2, d3);
    }
    const uint x_col = tid * 16u;
    for (uint t = 0u; t < n_tok; ++t) {
        const device bfloat* xp = x_tile + ulong(t) * Q4_HIDDEN_SIZE + x_col;
        float4 x0, x1, x2, x3;
        q4_ld_bf16x8(xp + 0u, x0, x1);
        q4_ld_bf16x8(xp + 8u, x2, x3);
        const float s = simd_sum((dot(d0, x0) + dot(d1, x1)) + (dot(d2, x2) + dot(d3, x3)));
        if (lane == 0u) stage[t * 4u + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n_tok) {
        const uint o = tid * 4u;
        const float tot = (stage[o + 0u] + stage[o + 1u]) + (stage[o + 2u] + stage[o + 3u]);
        out_shgate[t_base + tid] = float(q4_sigmoid_bf16(bfloat(tot)));
    }
}

// Fast 8-SG (256-thread) split-K single-row Q8/BF16 shared_expert_gate [T] (1 uint2 weight load/thread).
static inline void zn_shgate_8sg(
    const device bfloat* X,
    const device uint32_t* w0, const device bfloat* s0, const device bfloat* b0,
    device float* out_shgate, threadgroup float* stage,
    uint T, bool is_q8, uint tid, uint sg, uint lane
) {
    float4 d0, d1;
    if (is_q8) {
        const uint2 wv = reinterpret_cast<const device uint2*>(w0)[tid];
        const uint g = tid >> 3u;
        const float sc = float(s0[g]), bi = float(b0[g]);
        d0 = float4(bfloat4(fma(q4_q8_unpack_swar(wv.x), sc, bi)));
        d1 = float4(bfloat4(fma(q4_q8_unpack_swar(wv.y), sc, bi)));
    } else {
        q4_ld_bf16x8(reinterpret_cast<const device bfloat*>(w0) + tid * 8u, d0, d1);
    }
    const uint x_col = tid * 8u;
    for (uint tb = 0u; tb < T; tb += 16u) {
        const uint n_tok = min(16u, T - tb);
        for (uint t = 0u; t < n_tok; ++t) {
            float4 x0, x1;
            q4_ld_bf16x8(X + ulong(tb + t) * Q4_HIDDEN_SIZE + x_col, x0, x1);
            const float s = simd_sum(dot(d0, x0) + dot(d1, x1));
            if (lane == 0u) stage[t * 8u + sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < n_tok) {
            const uint o = tid * 8u;
            const float tot = ((stage[o + 0u] + stage[o + 1u]) + (stage[o + 2u] + stage[o + 3u]))
                            + ((stage[o + 4u] + stage[o + 5u]) + (stage[o + 6u] + stage[o + 7u]));
            out_shgate[tb + tid] = float(q4_sigmoid_bf16(bfloat(tot)));
        }
        if (tb + 16u < T) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#pragma clang fp contract(fast)
kernel void qwen4_zinc_v3_rtr_multi(
    const device bfloat*   X          [[buffer(0)]],
    const device bfloat*   W_router   [[buffer(1)]],
    const device uint32_t* W_shgate   [[buffer(2)]],
    const device bfloat*   W_shgate_s [[buffer(3)]],
    const device bfloat*   W_shgate_b [[buffer(4)]],
    device bfloat*         logits     [[buffer(5)]],
    device float*          out_shgate [[buffer(6)]],
    constant ZincParams&   params     [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint T = params.num_tokens, gy = tgpig.y;
    if (T == 0u || gy >= 32u) return;
    const device ushort4* X4 = reinterpret_cast<const device ushort4*>(X);

    const uint expert = gy * 8u + sg;
    const device ushort4* Wr4 = reinterpret_cast<const device ushort4*>(W_router) + ulong(expert) * 512ul;
    zn_rtr_dispatch_t<false>(X4, Wr4, nullptr, nullptr, nullptr, logits, out_shgate, expert, lane, T, false);

    threadgroup float shg_stage[128];
    if (gy == 0u && ((params.flags & ZN_FLAG_SKIP_SHGATE) == 0u)) {
        zn_shgate_8sg(X, W_shgate, W_shgate_s, W_shgate_b, out_shgate, shg_stage,
                      T, (params.flags & ZN_FLAG_SHGATE_Q8) != 0u, sg * 32u + lane, sg, lane);
    }
}

static inline void zn_topk_pair(
    const device bfloat* logits, device uint* out_inds, device float* out_scores,
    device uint* pair_masks, constant ZincParams& params, uint pair, uint sg, uint lane,
    threadgroup uint (*tg_i)[8], threadgroup float (*tg_s)[8]
) {
    const uint T = params.num_tokens, t0 = pair * 2u;
    if (t0 >= T) return;

    const uint tok = t0 + sg;
    const bool norm_topk = (params.flags & ZN_FLAG_NORM_TOPK) != 0u;
    const bool solo = t0 + 1u == T;
    if (tok < T) {
        uint sel_i[8];
        float sel_p[8];
        zn_exact_topk8(logits + ulong(tok) * Q4_MOE_EXPERTS, lane, sel_i, sel_p);
        if (lane == 0u) {
            if (norm_topk) {
                float total = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) total += sel_p[j];
                const float denom = float(bfloat(total));
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sel_p[j] = float(bfloat(precise::divide(sel_p[j], denom)));
            }
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (solo) {
                    out_inds[t0 * 8u + j] = sel_i[j];
                    out_scores[t0 * 8u + j] = sel_p[j];
                } else {
                    tg_i[sg][j] = sel_i[j];
                    tg_s[sg][j] = sel_p[j];
                }
            }
            if (solo) pair_masks[pair] = 0u;
        }
    }
    if (solo) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    const uint j = lane & 7u;
    const uint first = tg_i[0][j];
    if (lane < 8u) {
        out_inds[t0 * 8u + j] = first;
        out_scores[t0 * 8u + j] = tg_s[0][j];
    }
    uint pmask = 0u, original = j, second = tg_i[1][j];
    float score = tg_s[1][j];
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        const uint e = simd_shuffle(first, ushort(s));
        const uint match = simd_min(second == e ? j : 8u);
        if (match < 8u) {
            const ushort src = ushort(j == s ? match : j == match ? s : j);
            second = simd_shuffle(second, src);
            score = simd_shuffle(score, src);
            original = simd_shuffle(original, src);
            pmask |= 1u << s;
        }
    }
    if (lane < 8u) {
        out_inds[(t0 + 1u) * 8u + j] = second;
        out_scores[(t0 + 1u) * 8u + j] = score;
    }
    const uint order = simd_or(original << (8u + 3u * j));
    if (lane == 0u) pair_masks[pair] = pmask | order;
}

kernel void qwen4_zinc_v3_topk_pairs(
    const device bfloat* logits [[buffer(0)]], device uint32_t* out_inds [[buffer(1)]],
    device float* out_scores [[buffer(2)]], device uint32_t* pair_masks [[buffer(3)]],
    constant ZincParams& params [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint ids[2][8];
    threadgroup float weights[2][8];
    zn_topk_pair(logits, out_inds, out_scores, pair_masks, params, tgpig.y, sg, lane, ids, weights);
}

kernel void qwen4_zinc_route_gu(
    const device bfloat* x [[buffer(0)]], const device ushort4* router [[buffer(1)]],
    const device uint* w0 [[buffer(2)]], const device bfloat* s0 [[buffer(3)]], const device bfloat* b0 [[buffer(4)]],
    device bfloat* logits [[buffer(5)]], device float* shgate [[buffer(6)]],
    const device uint* wg [[buffer(7)]], const device bfloat* gs [[buffer(8)]], const device bfloat* gb [[buffer(9)]],
    const device uint* wu [[buffer(10)]], const device bfloat* us [[buffer(11)]], const device bfloat* ub [[buffer(12)]],
    device bfloat* h [[buffer(13)]], constant ZincParams& params [[buffer(14)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint id = group.x * 2u + sg, n = params.num_tokens;
    const device ushort4* x4 = reinterpret_cast<const device ushort4*>(x);
    if (id < 256u) {
        if (n <= 4u) zn_rtr_row_block<4u, false>(x4, router + id * 512u, nullptr, nullptr, nullptr, logits, shgate, id, lane, 0u, n, false);
        else         zn_rtr_row_block<8u, false>(x4, router + id * 512u, nullptr, nullptr, nullptr, logits, shgate, id, lane, 0u, n, false);
        if (id == 0u && ((params.flags & ZN_FLAG_SKIP_SHGATE) == 0u)) {
            if (n <= 4u) zn_rtr_row_block<4u, true>(x4, nullptr, w0, s0, b0, logits, shgate, 0u, lane, 0u, n, true);
            else         zn_rtr_row_block<8u, true>(x4, nullptr, w0, s0, b0, logits, shgate, 0u, lane, 0u, n, true);
        }
    } else if (id < 512u) {
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint row = (id - 256u) * 2u + r, w = row * 512u, g = row * 16u;
            if (n == 1u)     q4_shared_dual<1u, true>(x, wg + w, gs + g, gb + g, wu + w, us + g, ub + g, h + row, 1u, 2048u, 512u, lane, false);
            else if (n <= 4u) q4_shared_dual<4u, true>(x, wg + w, gs + g, gb + g, wu + w, us + g, ub + g, h + row, n, 2048u, 512u, lane, false);
            else              q4_shared_dual<8u, true>(x, wg + w, gs + g, gb + g, wu + w, us + g, ub + g, h + row, n, 2048u, 512u, lane, false);
        }
    }
}

kernel void qwen4_zinc_route_gu_mma(
    const device bfloat* x [[buffer(0)]], const device ushort4* router [[buffer(1)]],
    const device uint* w0 [[buffer(2)]], const device bfloat* s0 [[buffer(3)]], const device bfloat* b0 [[buffer(4)]],
    device bfloat* logits [[buffer(5)]], device float* shgate [[buffer(6)]],
    const device uint* wg [[buffer(7)]], const device bfloat* gs [[buffer(8)]], const device bfloat* gb [[buffer(9)]],
    const device uint* wu [[buffer(10)]], const device bfloat* us [[buffer(11)]], const device bfloat* ub [[buffer(12)]],
    device bfloat* h [[buffer(13)]], constant ZincParams& params [[buffer(14)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t_base = group.y * 8u;
    if (t_base >= params.num_tokens || group.x >= 40u) return;
    const uint n = min(8u, params.num_tokens - t_base);

    const device bfloat* x_tile = x + ulong(t_base) * Q4_HIDDEN_SIZE;
    device bfloat* logits_tile  = logits + ulong(t_base) * Q4_MOE_EXPERTS;
    device bfloat* h_tile       = h + ulong(t_base) * Q4_MOE_INTER;

    constexpr uint BK = 64u, BK_PAD = 72u;
    const uint tid = sg * 32u + lane;
    threadgroup half smem_h[40u * BK_PAD];
    threadgroup half* Xs = smem_h;
    const uint xr = tid >> 4u, xc = (tid & 15u) << 2u;

    if (group.x < 8u) {
        const uint col0 = group.x * 32u;
        threadgroup half* Ws = smem_h + 8u * BK_PAD;
        const uint wr = tid >> 2u, wc = (tid & 3u) << 4u;
        const device uint4* wr_row4 = reinterpret_cast<const device uint4*>(router + ulong(col0 + wr) * 512ul);
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0u; k < Q4_HIDDEN_SIZE; k += BK) {
            *reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc) =
                (xr < n) ? q4_clamp_h4(q4_ld_bf16x4(x_tile + ulong(xr) * Q4_HIDDEN_SIZE + k + xc)) : half4(0.0h);
            const device uint4* wsrc = wr_row4 + ((k + wc) >> 3u);
            threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wc);
            float4 f0, f1, f2, f3;
            q4_uint4_to_f32x2(wsrc[0], f0, f1);
            q4_uint4_to_f32x2(wsrc[1], f2, f3);
            wdst[0] = q4_clamp_h4(f0); wdst[1] = q4_clamp_h4(f1);
            wdst[2] = q4_clamp_h4(f2); wdst[3] = q4_clamp_h4(f3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, Xs + kk, BK_PAD, ulong2(0, 0), false);
                simdgroup_load(b, Ws + (sg * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* stage = reinterpret_cast<threadgroup float*>(smem_h);
        simdgroup_store(acc, stage + sg * 8u, 32u, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint idx = tid + p * 128u, r = idx >> 5u, c = idx & 31u;
            if (r < n) logits_tile[ulong(r) * Q4_MOE_EXPERTS + col0 + c] = bfloat(stage[r * 32u + c]);
        }
        return;
    }

    const uint col0 = (group.x - 8u) * 16u;
    threadgroup half* Wgs = smem_h + 8u * BK_PAD;
    threadgroup half* Wus = Wgs + 16u * BK_PAD;
    const bool is_up = (tid >= 64u);
    const uint lt = tid & 63u, wr = lt >> 2u, wc = (lt & 3u) << 4u, gn = col0 + wr;
    const device uint4* w_src4 = reinterpret_cast<const device uint4*>((is_up ? wu : wg) + ulong(gn) * 512ul);
    const device bfloat* s_src = (is_up ? us : gs) + ulong(gn) * 16ul;
    const device bfloat* b_src = (is_up ? ub : gb) + ulong(gn) * 16ul;
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>((is_up ? Wus : Wgs) + wr * BK_PAD + wc);

    threadgroup half* my_W = (sg < 2u) ? Wgs : Wus;
    const uint sg_col = (sg & 1u) * 8u;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0u; k < Q4_HIDDEN_SIZE; k += BK) {
        *reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc) =
            (xr < n) ? q4_clamp_h4(q4_ld_bf16x4(x_tile + ulong(xr) * Q4_HIDDEN_SIZE + k + xc)) : half4(0.0h);
        const uint g_idx = k >> 7u;
        const float sc = float(s_src[g_idx]), bi = float(b_src[g_idx]);
        const uint4 wv = w_src4[(k + wc) >> 4u];
        wdst[0] = q4_clamp_h4(float4(bfloat4(fma(q4_q8_unpack_swar(wv.x), sc, bi))));
        wdst[1] = q4_clamp_h4(float4(bfloat4(fma(q4_q8_unpack_swar(wv.y), sc, bi))));
        wdst[2] = q4_clamp_h4(float4(bfloat4(fma(q4_q8_unpack_swar(wv.z), sc, bi))));
        wdst[3] = q4_clamp_h4(float4(bfloat4(fma(q4_q8_unpack_swar(wv.w), sc, bi))));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, Xs + kk, BK_PAD, ulong2(0, 0), false);
            simdgroup_load(b, my_W + sg_col * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stage_g = reinterpret_cast<threadgroup float*>(smem_h);
    threadgroup float* stage_u = stage_g + 128u;
    simdgroup_store(acc, ((sg < 2u) ? stage_g : stage_u) + sg_col, 16u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = tid >> 4u, c = tid & 15u;
    if (r < n) {
        const uint off = r * 16u + c;
        h_tile[ulong(r) * Q4_MOE_INTER + col0 + c] = zn_prefill_swiglu(stage_g[off], stage_u[off]);
    }
    // Fold single-row Q8 shgate (2 KB) across all 4 SGs of GU TG #8 (1 uint4 weight load/thread)
    // so grid is exact 40 TGs = 1 Apple7 wave (5 TGs/core x 8 cores, zero 41st straggler).
    if (group.x == 8u && ((params.flags & ZN_FLAG_SKIP_SHGATE) == 0u)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        zn_shgate_4sg(x_tile, w0, s0, b0, shgate, stage_g, t_base, n, true, tid, sg, lane);
    }
}

kernel void qwen4_zinc_topk_down(
    const device bfloat* logits [[buffer(0)]], device uint* inds [[buffer(1)]],
    device float* scores [[buffer(2)]], device uint* masks [[buffer(3)]],
    const device bfloat* h [[buffer(4)]], const device uint* wd [[buffer(5)]],
    const device bfloat* ds [[buffer(6)]], const device bfloat* db [[buffer(7)]],
    device bfloat* y [[buffer(8)]], constant ZincParams& params [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint ids[2][8];
    threadgroup float weights[2][8];
    if (group.x < params.num_pairs) {
        zn_topk_pair(logits, inds, scores, masks, params, group.x, sg, lane, ids, weights);
        return;
    }
    const uint base = (group.x - params.num_pairs) * 8u + sg * 4u, n = params.num_tokens;
    if (n == 1u || (params.flags & Q4_INDEPENDENT_ROWS)) {
        float4 v[4] = {};
        q4_q8_decode4<7u>(h, wd, ds, db, 512u, 128ul, 4ul, base, lane, n, v);
        if (lane == 0u) {
            #pragma unroll
            for (uint t = 0u; t < 4u; ++t) if (t < n) q4_st_bf16x4(y + t * 2048u + base, v[t]);
        }
    } else {
        #pragma unroll
        for (uint r = 0u; r < 4u; r += 2u) {
            const uint row = base + r, w = row * 128u, g = row * 4u;
            q4_shared_dual<4u, false>(h, wd + w, ds + g, db + g, wd + w + 128u, ds + g + 4u, db + g + 4u,
                                      y + row, params.num_tokens, 512u, 2048u, lane, false);
        }
    }
}

kernel void qwen4_zinc_gu_pairs_affine(
    const device bfloat*   X          [[buffer(0)]], const device uint32_t* inds [[buffer(1)]],
    const device uint32_t* pair_masks [[buffer(2)]],
    const device uint32_t* Wg [[buffer(3)]], const device bfloat* Sg [[buffer(4)]], const device bfloat* Bg [[buffer(5)]],
    const device uint32_t* Wu [[buffer(6)]], const device bfloat* Su [[buffer(7)]], const device bfloat* Bu [[buffer(8)]],
    device bfloat* H [[buffer(9)]], constant ZincParams& params [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const Q4Affine gate_meta{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(params.flags, Q4_UP)};
    constexpr uint K = Q4_HIDDEN_SIZE, M = Q4_MOE_INTER, GROUPS = 32u;

    const uint row0 = tgpig.y * 4u + sg * 2u, ts = tgpig.z, tok = ts >> 3u;
    if (tok >= params.num_tokens || row0 >= M) return;

    const bool paired = ((pair_masks[tok >> 1u] >> (ts & 7u)) & 1u) != 0u;
    if (paired && ((tok & 1u) == 1u)) return;

    const uint exp_id = inds[ts];
    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    const ulong base_r0 = ulong(exp_id) * M + row0, base_r1 = base_r0 + 1ul;

    if (paired) {
        float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
        float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;
        const device bfloat* x0p = X + ulong(tok) * K + lane * 16u;
        const device bfloat* x1p = X + ulong(tok + 1u) * K + lane * 16u;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            float4 xt0[4], xt1[4];
            const float s0 = q4_q4_load16_swar(x0p + kb * 512u, xt0);
            const float s1 = q4_q4_load16_swar(x1p + kb * 512u, xt1);
            const uint w_off = kb * 32u + lane, s_off = kb * 8u + (lane >> 2u);
            const ulong wo0 = base_r0 * 128ul + w_off, so0 = base_r0 * GROUPS + s_off;
            const ulong wo1 = base_r1 * 128ul + w_off, so1 = base_r1 * GROUPS + s_off;
            q4_q4_dot16_x2_swar(Wg2[wo0], xt0, s0, xt1, s1, gate_meta.load(so0), g0_0, g0_1);
            q4_q4_dot16_x2_swar(Wu2[wo0], xt0, s0, xt1, s1, up_meta.load(so0),   u0_0, u0_1);
            q4_q4_dot16_x2_swar(Wg2[wo1], xt0, s0, xt1, s1, gate_meta.load(so1), g1_0, g1_1);
            q4_q4_dot16_x2_swar(Wu2[wo1], xt0, s0, xt1, s1, up_meta.load(so1),   u1_0, u1_1);
        }
        g0_0 = simd_sum(g0_0); u0_0 = simd_sum(u0_0); g1_0 = simd_sum(g1_0); u1_0 = simd_sum(u1_0);
        g0_1 = simd_sum(g0_1); u0_1 = simd_sum(u0_1); g1_1 = simd_sum(g1_1); u1_1 = simd_sum(u1_1);
        if (lane == 0u) {
            const ulong ob0 = ulong(ts) * M + row0, ob1 = ulong(ts + 8u) * M + row0;
            H[ob0] = zn_bf16_swiglu(g0_0, u0_0); H[ob0 + 1u] = zn_bf16_swiglu(g1_0, u1_0);
            H[ob1] = zn_bf16_swiglu(g0_1, u0_1); H[ob1 + 1u] = zn_bf16_swiglu(g1_1, u1_1);
        }
    } else {
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        const device bfloat* xp = X + ulong(tok) * K + lane * 16u;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            float4 xt[4];
            const float sx = q4_q4_load16_swar(xp + kb * 512u, xt);
            const uint w_off = kb * 32u + lane, s_off = kb * 8u + (lane >> 2u);
            const ulong wo0 = base_r0 * 128ul + w_off, so0 = base_r0 * GROUPS + s_off;
            const ulong wo1 = base_r1 * 128ul + w_off, so1 = base_r1 * GROUPS + s_off;
            g0 += q4_q4_dot16_swar(Wg2[wo0], xt, gate_meta.load(so0), sx);
            u0 += q4_q4_dot16_swar(Wu2[wo0], xt, up_meta.load(so0),   sx);
            g1 += q4_q4_dot16_swar(Wg2[wo1], xt, gate_meta.load(so1), sx);
            u1 += q4_q4_dot16_swar(Wu2[wo1], xt, up_meta.load(so1),   sx);
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0u) {
            const ulong ob = ulong(ts) * M + row0;
            H[ob] = zn_bf16_swiglu(g0, u0); H[ob + 1u] = zn_bf16_swiglu(g1, u1);
        }
    }
}

kernel void qwen4_zinc_v3_down_pairs(
    const device bfloat* H [[buffer(0)]], const device uint32_t* inds [[buffer(1)]],
    const device float* scores [[buffer(2)]], const device uint32_t* pair_masks [[buffer(3)]],
    const device uint32_t* Wd [[buffer(4)]], const device bfloat* Sd [[buffer(5)]], const device bfloat* Bd [[buffer(6)]],
    const device bfloat* shared_y [[buffer(7)]], const device float* shgate [[buffer(8)]],
    device bfloat* Y [[buffer(9)]], constant ZincParams& params [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint slot [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    constexpr uint K = Q4_MOE_INTER, N = Q4_HIDDEN_SIZE, GROUPS = 8u, RPS = 16u;
    const uint T = params.num_tokens, row0 = tgpig.x * RPS, pair = tgpig.z, t0 = pair * 2u;
    if (t0 >= T || row0 >= N) return;

    const bool has_pair = (t0 + 1u) < T;
    const uint g = lane >> 2u;
    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);
    threadgroup float part[2][8][RPS + 1u];

    float4 xt0[4];
    const float sx0 = q4_q4_load16_swar(H + ulong(t0 * 8u + slot) * K + lane * 16u, xt0);
    const uint e0 = inds[t0 * 8u + slot];
    const float sc0 = scores[t0 * 8u + slot];
    const ulong base0 = ulong(e0) * N + row0;

    if (!has_pair) {
        for (uint r = 0u; r < RPS; r += 4u) {
            uint2 w[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) w[j] = Wd2[(base0 + r + j) * 32ul + lane];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const float d = simd_sum(q4_q4_dot16_swar(w[j], xt0, down_meta.load((base0 + r + j) * GROUPS + g), sx0));
                if (lane == 0u) part[0][slot][r + j] = float(bfloat(d)) * sc0;
            }
        }
    } else {
        float4 xt1[4];
        const float sx1 = q4_q4_load16_swar(H + ulong((t0 + 1u) * 8u + slot) * K + lane * 16u, xt1);
        const uint e1 = inds[(t0 + 1u) * 8u + slot];
        const float sc1 = scores[(t0 + 1u) * 8u + slot];
        const uint mask = pair_masks[pair];
        const uint dst = (params.flags & Q4_INDEPENDENT_ROWS) ? (mask >> (8u + 3u * slot)) & 7u : slot;
        if ((mask >> slot) & 1u) {
            for (uint r = 0u; r < RPS; r += 4u) {
                uint2 w[4];
                float a[4] = {}, b[4] = {};
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) w[j] = Wd2[(base0 + r + j) * 32ul + lane];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    q4_q4_dot16_x2_swar(w[j], xt0, sx0, xt1, sx1, down_meta.load((base0 + r + j) * GROUPS + g), a[j], b[j]);
                    a[j] = simd_sum(a[j]);
                    b[j] = simd_sum(b[j]);
                }
                if (lane == 0u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        part[0][slot][r + j] = float(bfloat(a[j])) * sc0;
                        part[1][dst][r + j]  = float(bfloat(b[j])) * sc1;
                    }
                }
            }
        } else {
            const ulong base1 = ulong(e1) * N + row0;
            for (uint r = 0u; r < RPS; r += 2u) {
                const uint2 w00 = Wd2[(base0 + r + 0u) * 32ul + lane], w01 = Wd2[(base0 + r + 1u) * 32ul + lane];
                const uint2 w10 = Wd2[(base1 + r + 0u) * 32ul + lane], w11 = Wd2[(base1 + r + 1u) * 32ul + lane];
                const float d00 = simd_sum(q4_q4_dot16_swar(w00, xt0, down_meta.load((base0 + r + 0u) * GROUPS + g), sx0));
                const float d01 = simd_sum(q4_q4_dot16_swar(w01, xt0, down_meta.load((base0 + r + 1u) * GROUPS + g), sx0));
                const float d10 = simd_sum(q4_q4_dot16_swar(w10, xt1, down_meta.load((base1 + r + 0u) * GROUPS + g), sx1));
                const float d11 = simd_sum(q4_q4_dot16_swar(w11, xt1, down_meta.load((base1 + r + 1u) * GROUPS + g), sx1));
                if (lane == 0u) {
                    part[0][slot][r + 0u] = float(bfloat(d00)) * sc0;
                    part[0][slot][r + 1u] = float(bfloat(d01)) * sc0;
                    part[1][dst][r + 0u]  = float(bfloat(d10)) * sc1;
                    part[1][dst][r + 1u]  = float(bfloat(d11)) * sc1;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slot < (has_pair ? 2u : 1u) && lane < RPS) {
        const uint tok = t0 + slot;
        float tot = (part[slot][0][lane] + part[slot][1][lane]) + (part[slot][2][lane] + part[slot][3][lane])
                  + (part[slot][4][lane] + part[slot][5][lane]) + (part[slot][6][lane] + part[slot][7][lane]);
        const ulong y_idx = ulong(tok) * N + row0 + lane;
        if ((params.flags & ZN_FLAG_ADD_SHARED) != 0u) {
            tot = ((params.flags & ZN_FLAG_SHARED_PREGATED) != 0u)
                ? (tot + float(shared_y[y_idx]))
                : fma(shgate[tok], float(shared_y[y_idx]), tot);
        }
        Y[y_idx] = bfloat(tot);
    }
}

// ============================================================================
// PART 2: Prefill MoE Kernels (T > 16, ZERO MLX)
// ============================================================================

#pragma clang fp contract(off)
kernel void qwen4_moe_prefill_router_bf16(
    const device bfloat*   X          [[buffer(0)]], const device bfloat* W_router [[buffer(1)]],
    const device uint32_t* W_shgate   [[buffer(2)]], const device bfloat* W_shgate_s [[buffer(3)]],
    const device bfloat*   W_shgate_b [[buffer(4)]], device bfloat* logits [[buffer(5)]],
    device float*          out_shgate [[buffer(6)]], constant ZincParams& params [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint T = params.num_tokens, t_base = tgpig.y * 32u;
    if (t_base >= T || tgpig.x > 8u) return;
    const device ushort4* X4 = reinterpret_cast<const device ushort4*>(X);

    if (tgpig.x == 8u) {
        if ((params.flags & ZN_FLAG_SKIP_SHGATE) != 0u) return;
        const uint tok0 = t_base + sg * 8u;
        if (tok0 >= T) return;
        zn_rtr_row_block<8u, true>(X4, nullptr, W_shgate, W_shgate_s, W_shgate_b, logits, out_shgate,
                                   0u, lane, tok0, min(8u, T - tok0), (params.flags & ZN_FLAG_SHGATE_Q8) != 0u);
        return;
    }

    constexpr uint BM = 32u, BN = 32u, BK = 32u, H_STRIDE = 40u, F_STRIDE = 36u;
    const uint n_base = tgpig.x * BN, tid = sg * 32u + lane, sg_m = sg >> 1u, sg_n = sg & 1u;
    const device ushort4* Wr4 = reinterpret_cast<const device ushort4*>(W_router);

    threadgroup half smem_h[2u * BM * H_STRIDE];
    threadgroup half* As = smem_h;
    threadgroup half* Bs = smem_h + BM * H_STRIDE;

    const uint segment = T <= 32u ? 128u : T <= 96u ? 256u :
                         T <= 160u ? 512u : T <= 1024u ? 1024u : 2048u;
    simdgroup_float8x8 C[2][2], total[2][2];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi)
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni)
            total[mi][ni] = C[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kb = 0u; kb < Q4_HIDDEN_SIZE; kb += BK) {
        const uint k4_base = kb >> 2u;
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint idx = tid + p * 128u, row = idx >> 3u, col4 = idx & 7u, col = col4 << 2u;
            *reinterpret_cast<threadgroup half4*>(As + row * H_STRIDE + col) = (t_base + row < T)
                ? q4_clamp_h4(q4_u16x4_to_f4(X4[ulong(t_base + row) * 512ul + k4_base + col4])) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(Bs + row * H_STRIDE + col) =
                q4_clamp_h4(q4_u16x4_to_f4(Wr4[ulong(n_base + row) * 512ul + k4_base + col4]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, As + (sg_m * 16u + 0u) * H_STRIDE + kk, H_STRIDE, ulong2(0ul, 0ul), false);
            simdgroup_load(A1, As + (sg_m * 16u + 8u) * H_STRIDE + kk, H_STRIDE, ulong2(0ul, 0ul), false);
            simdgroup_load(B0, Bs + (sg_n * 16u + 0u) * H_STRIDE + kk, H_STRIDE, ulong2(0ul, 0ul), true);
            simdgroup_load(B1, Bs + (sg_n * 16u + 8u) * H_STRIDE + kk, H_STRIDE, ulong2(0ul, 0ul), true);
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
        }
        if (((kb + BK) & (segment - 1u)) == 0u) {
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    total[i][j].thread_elements() += C[i][j].thread_elements();
                    C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stage = reinterpret_cast<threadgroup float*>(smem_h);
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi)
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni)
            simdgroup_store(total[mi][ni], stage + (sg_m * 16u + mi * 8u) * F_STRIDE + sg_n * 16u + ni * 8u, F_STRIDE);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint idx = tid + p * 128u, row = idx >> 3u, col = (idx & 7u) << 2u;
        if (t_base + row < T) {
            q4_st_bf16x4(logits + ulong(t_base + row) * Q4_MOE_EXPERTS + n_base + col,
                         *reinterpret_cast<const threadgroup float4*>(stage + row * F_STRIDE + col));
        }
    }
}

kernel void qwen4_moe_prefill_topk(
    const device bfloat* logits [[buffer(0)]], device uint32_t* out_inds [[buffer(1)]],
    device float* out_scores [[buffer(2)]], constant ZincParams& params [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint tok = tgpig.x;
    if (tok >= params.num_tokens) return;
    uint sel_i[8];
    float sel_p[8];
    zn_exact_topk8(logits + ulong(tok) * Q4_MOE_EXPERTS, lane, sel_i, sel_p);
    if (lane == 0u) {
        bfloat denom = bfloat(1.0f);
        if ((params.flags & ZN_FLAG_NORM_TOPK) != 0u) {
            denom = bfloat(0.0f);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) denom = bfloat(float(denom) + sel_p[7u - j]);
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            out_inds[tok * 8u + j] = sel_i[7u - j];
            out_scores[tok * 8u + j] = float(bfloat(sel_p[7u - j] / float(denom)));
        }
    }
}

// Shared exact prefill Q4 g64 Gate+Up+SwiGLU for 1 or 2 routed tokens (2 output rows/SG).
template <uint CNT>
static inline void zn_prefill_gu_2rows(
    const device bfloat* X, const device uint2* Wg2, const device uint2* Wu2,
    Q4Affine gate_meta, Q4Affine up_meta, device bfloat* H,
    uint exp_id, uint row0, const thread uint* ts, uint lane
) {
    constexpr uint K = Q4_HIDDEN_SIZE, M = Q4_MOE_INTER, GROUPS = 32u;
    const ulong base_r0 = ulong(exp_id) * M + row0, base_r1 = base_r0 + 1ul;
    float g0[CNT] = {}, u0[CNT] = {}, g1[CNT] = {}, u1[CNT] = {};
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint w_off = kb * 32u + lane, s_off = kb * 8u + (lane >> 2u);
        const ulong wo0 = base_r0 * 128ul + w_off, so0 = base_r0 * GROUPS + s_off;
        const ulong wo1 = base_r1 * 128ul + w_off, so1 = base_r1 * GROUPS + s_off;
        const uint2 wg0 = Wg2[wo0], wu0 = Wu2[wo0], wg1 = Wg2[wo1], wu1 = Wu2[wo1];
        const float2 sbg0 = gate_meta.load(so0), sbu0 = up_meta.load(so0);
        const float2 sbg1 = gate_meta.load(so1), sbu1 = up_meta.load(so1);
        #pragma unroll
        for (uint c = 0u; c < CNT; ++c) {
            float xt[16];
            const float sx = q4_q4_load16(X + ulong(ts[c] >> 3u) * K + kb * 512u + lane * 16u, xt);
            g0[c] += zn_prefill_dot16(wg0, xt, sbg0, sx);
            u0[c] += zn_prefill_dot16(wu0, xt, sbu0, sx);
            g1[c] += zn_prefill_dot16(wg1, xt, sbg1, sx);
            u1[c] += zn_prefill_dot16(wu1, xt, sbu1, sx);
        }
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        const float vg0 = simd_sum(g0[c]), vu0 = simd_sum(u0[c]);
        const float vg1 = simd_sum(g1[c]), vu1 = simd_sum(u1[c]);
        if (lane == 0u) {
            const ulong ob = ulong(ts[c]) * M + row0;
            H[ob]      = zn_prefill_swiglu(vg0, vu0);
            H[ob + 1u] = zn_prefill_swiglu(vg1, vu1);
        }
    }
}

kernel void qwen4_moe_prefill_gu_q4(
    const device bfloat* X [[buffer(0)]], const device uint32_t* inds [[buffer(1)]],
    const device uint32_t* Wg [[buffer(2)]], const device bfloat* Sg [[buffer(3)]], const device bfloat* Bg [[buffer(4)]],
    const device uint32_t* Wu [[buffer(5)]], const device bfloat* Su [[buffer(6)]], const device bfloat* Bu [[buffer(7)]],
    device bfloat* H [[buffer(8)]], constant ZincParams& params [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgpig.x * 4u + sg * 2u, ts = tgpig.y;
    if ((ts >> 3u) >= params.num_tokens || row0 >= Q4_MOE_INTER) return;
    const uint ts_arr[1] = { ts };
    zn_prefill_gu_2rows<1u>(
        X, reinterpret_cast<const device uint2*>(Wg), reinterpret_cast<const device uint2*>(Wu),
        Q4Affine{Sg, Bg, q4_packed(params.flags, Q4_GATE)}, Q4Affine{Su, Bu, q4_packed(params.flags, Q4_UP)},
        H, inds[ts], row0, ts_arr, lane);
}

kernel void qwen4_moe_prefill_down_q4(
    const device bfloat* H [[buffer(0)]], const device uint32_t* inds [[buffer(1)]],
    const device float* scores [[buffer(2)]],
    const device uint32_t* Wd [[buffer(3)]], const device bfloat* Sd [[buffer(4)]], const device bfloat* Bd [[buffer(5)]],
    const device bfloat* shared_y [[buffer(6)]], const device float* shgate [[buffer(7)]],
    device bfloat* Y [[buffer(8)]], constant ZincParams& params [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint slot [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    constexpr uint K = Q4_MOE_INTER, N = Q4_HIDDEN_SIZE, GROUPS = 8u, RPS = 16u;
    const uint row0 = tgpig.x * RPS, tok = tgpig.y;
    if (tok >= params.num_tokens || row0 >= N) return;

    const uint g = lane >> 2u, ts = tok * 8u + slot;
    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);
    threadgroup float part[8][RPS];

    float xt[16];
    const float sx = q4_q4_load16(H + ulong(ts) * K + lane * 16u, xt);
    const uint exp_id = inds[ts];
    const float sc = scores[ts];
    for (uint r = 0u; r < RPS; ++r) {
        const ulong ri = ulong(exp_id) * N + (row0 + r);
        const float d = simd_sum(zn_prefill_dot16(Wd2[ri * 32ul + lane], xt, down_meta.load(ri * GROUPS + g), sx));
        if (lane == 0u) part[slot][r] = float(bfloat(d)) * sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slot == 0u && lane < RPS) {
        bfloat routed = bfloat(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) routed = bfloat(float(routed) + float(bfloat(part[j][lane])));
        float tot = float(routed);
        const ulong y_idx = ulong(tok) * N + row0 + lane;
        if ((params.flags & ZN_FLAG_ADD_SHARED) != 0u) {
            tot += ((params.flags & ZN_FLAG_SHARED_PREGATED) != 0u)
                ? float(shared_y[y_idx])
                : float(bfloat(shgate[tok] * float(shared_y[y_idx])));
        }
        Y[y_idx] = bfloat(tot);
    }
}

kernel void qwen4_moe_add_shared_bf16(
    const device bfloat* Y_routed [[buffer(0)]], const device bfloat* shared_y [[buffer(1)]],
    const device float* shgate [[buffer(2)]], device bfloat* Y_out [[buffer(3)]],
    constant ZincParams& params [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint tok = tgpig.y, col4 = tgpig.x * 256u + tid;
    if (tok >= params.num_tokens || col4 >= 512u) return;
    const ulong off = ulong(tok) * Q4_HIDDEN_SIZE + ulong(col4) * 4ul;
    const float4 yr = q4_ld_bf16x4(Y_routed + off), sy = q4_ld_bf16x4(shared_y + off);
    q4_st_bf16x4(Y_out + off, ((params.flags & ZN_FLAG_SHARED_PREGATED) != 0u) ? (yr + sy) : fma(shgate[tok], sy, yr));
}

// ============================================================================
// PART 3 & 4: Expert-Grouped Prefill MoE (MMA for T>=128, LPT QMV for 33..127)
// ============================================================================

struct ZnGroupSmem {
    atomic_uint counts[Q4_MOE_EXPERTS];
    atomic_uint cursors[Q4_MOE_EXPERTS];
    uint sg_totals[8];
    uint sg_offsets[8];
    uint sg_h_tot[8];
    uint sg_h_off[8];
    uint sg_m_tot[8];
    uint sg_m_off[8];
    uint sg_l_tot[8];
    uint sg_l_off[8];
    uint tot_h;
    uint tot_hm;
};

template <bool LPT_ACTIVE>
static inline void zn_group_experts_impl(
    threadgroup ZnGroupSmem& sm,
    const device uint32_t* inds, device uint32_t* exp_offsets, device uint32_t* sorted_ts,
    device uint32_t* active_experts, device uint32_t* indirect_args,
    constant ZincParams& params, uint tid, uint sg, uint lane
) {
    atomic_store_explicit(&sm.counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_ts = params.num_tokens * Q4_MOE_TOPK;
    for (uint ts = tid; ts < total_ts; ts += 256u) {
        const uint e = inds[ts];
        if (e < Q4_MOE_EXPERTS) atomic_fetch_add_explicit(&sm.counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&sm.counts[tid], memory_order_relaxed);
    const uint intra_excl = simd_prefix_exclusive_sum(c);
    const uint is_h = LPT_ACTIVE ? uint(c >= 4u) : 0u;
    const uint is_m = LPT_ACTIVE ? uint(c == 2u || c == 3u) : 0u;
    const uint is_l = LPT_ACTIVE ? uint(c == 1u) : 0u;
    const uint h_excl = LPT_ACTIVE ? simd_prefix_exclusive_sum(is_h) : 0u;
    const uint m_excl = LPT_ACTIVE ? simd_prefix_exclusive_sum(is_m) : 0u;
    const uint l_excl = LPT_ACTIVE ? simd_prefix_exclusive_sum(is_l) : 0u;
    if (lane == 31u) {
        sm.sg_totals[sg] = intra_excl + c;
        if (LPT_ACTIVE) {
            sm.sg_h_tot[sg] = h_excl + is_h;
            sm.sg_m_tot[sg] = m_excl + is_m;
            sm.sg_l_tot[sg] = l_excl + is_l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint st = (lane < 8u) ? sm.sg_totals[lane] : 0u;
        const uint sp = simd_prefix_exclusive_sum(st);
        const uint ht = (LPT_ACTIVE && lane < 8u) ? sm.sg_h_tot[lane] : 0u;
        const uint hp = LPT_ACTIVE ? simd_prefix_exclusive_sum(ht) : 0u;
        const uint mt = (LPT_ACTIVE && lane < 8u) ? sm.sg_m_tot[lane] : 0u;
        const uint mp = LPT_ACTIVE ? simd_prefix_exclusive_sum(mt) : 0u;
        const uint lt = (LPT_ACTIVE && lane < 8u) ? sm.sg_l_tot[lane] : 0u;
        const uint lp = LPT_ACTIVE ? simd_prefix_exclusive_sum(lt) : 0u;
        if (lane < 8u) {
            sm.sg_offsets[lane] = sp;
            if (LPT_ACTIVE) { sm.sg_h_off[lane] = hp; sm.sg_m_off[lane] = mp; sm.sg_l_off[lane] = lp; }
        }
        if (lane == 7u) {
            exp_offsets[Q4_MOE_EXPERTS] = sp + st;
            if (LPT_ACTIVE) {
                const uint nh = hp + ht, nm = mp + mt, n_act = nh + nm + lp + lt;
                sm.tot_h = nh;
                sm.tot_hm = nh + nm;
                indirect_args[0] = (n_act > 0u) ? 128u : 0u; indirect_args[1] = n_act; indirect_args[2] = 1u;
                indirect_args[3] = (n_act > 0u) ? 64u  : 0u; indirect_args[4] = n_act; indirect_args[5] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_off = sm.sg_offsets[sg] + intra_excl;
    exp_offsets[tid] = base_off;
    atomic_store_explicit(&sm.cursors[tid], base_off, memory_order_relaxed);
    if (LPT_ACTIVE) {
        if (is_h != 0u)      active_experts[sm.sg_h_off[sg] + h_excl] = tid;
        else if (is_m != 0u) active_experts[sm.tot_h + sm.sg_m_off[sg] + m_excl] = tid;
        else if (is_l != 0u) active_experts[sm.tot_hm + sm.sg_l_off[sg] + l_excl] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ts = tid; ts < total_ts; ts += 256u) {
        const uint e = inds[ts];
        if (e < Q4_MOE_EXPERTS) sorted_ts[atomic_fetch_add_explicit(&sm.cursors[e], 1u, memory_order_relaxed)] = ts;
    }
}

kernel void qwen4_moe_prefill_group_experts(
    const device uint32_t* inds [[buffer(0)]], device uint32_t* exp_offsets [[buffer(1)]],
    device uint32_t* sorted_ts [[buffer(2)]], constant ZincParams& params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup ZnGroupSmem sm;
    zn_group_experts_impl<false>(sm, inds, exp_offsets, sorted_ts, nullptr, nullptr, params, tid, sg, lane);
}

kernel void qwen4_moe_prefill_group_active(
    const device uint32_t* inds [[buffer(0)]], device uint32_t* exp_offsets [[buffer(1)]],
    device uint32_t* sorted_ts [[buffer(2)]], device uint32_t* active_experts [[buffer(3)]],
    device uint32_t* indirect_args [[buffer(4)]], constant ZincParams& params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup ZnGroupSmem sm;
    zn_group_experts_impl<true>(sm, inds, exp_offsets, sorted_ts, active_experts, indirect_args, params, tid, sg, lane);
}

kernel void qwen4_moe_prefill_gu_grouped_q4(
    const device bfloat* X [[buffer(0)]], const device uint32_t* exp_offsets [[buffer(1)]],
    const device uint32_t* sorted_ts [[buffer(2)]],
    const device uint32_t* Wg [[buffer(3)]], const device bfloat* Sg [[buffer(4)]], const device bfloat* Bg [[buffer(5)]],
    const device uint32_t* Wu [[buffer(6)]], const device bfloat* Su [[buffer(7)]], const device bfloat* Bu [[buffer(8)]],
    device bfloat* H [[buffer(9)]], constant ZincParams& params [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint exp_id = tgpig.y;
    if (exp_id >= Q4_MOE_EXPERTS || params.num_tokens == 0u || tgpig.x >= 8u) return;
    const uint start = exp_offsets[exp_id], end = exp_offsets[exp_id + 1u];
    if (start >= end) return;

    threadgroup ZnGroupedSmem smem;
    const uint row_base = tgpig.x * 64u, tid = sg * 32u + lane, wr = tid >> 1u, w_half = tid & 1u;
    const bool is_up = (wr >= 64u);
    const ulong w_row_idx = ulong(exp_id) * Q4_MOE_INTER + row_base + (wr & 63u);
    const device uint2* w2_ptr = reinterpret_cast<const device uint2*>(is_up ? Wu : Wg) + w_row_idx * 128ul + w_half;
    const Q4Affine row_meta = is_up ? Q4Affine{Su, Bu, q4_packed(params.flags, Q4_UP)}
                                    : Q4Affine{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    zn_grouped_mma_run<64u, true>(smem, X, sorted_ts, w2_ptr, row_meta, w_row_idx * 32u, H, start, end, row_base, sg, tid);
}

kernel void qwen4_moe_prefill_down_grouped_q4(
    const device bfloat* H [[buffer(0)]], const device uint32_t* exp_offsets [[buffer(1)]],
    const device uint32_t* sorted_ts [[buffer(2)]],
    const device uint32_t* Wd [[buffer(3)]], const device bfloat* Sd [[buffer(4)]], const device bfloat* Bd [[buffer(5)]],
    device bfloat* D_part [[buffer(6)]], constant ZincParams& params [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint exp_id = tgpig.y;
    if (exp_id >= Q4_MOE_EXPERTS || params.num_tokens == 0u || tgpig.x >= 16u) return;
    const uint start = exp_offsets[exp_id], end = exp_offsets[exp_id + 1u];
    if (start >= end) return;

    threadgroup ZnGroupedSmem smem;
    const uint row_base = tgpig.x * 128u, tid = sg * 32u + lane, wr = tid >> 1u, w_half = tid & 1u;
    const ulong w_row_idx = ulong(exp_id) * Q4_HIDDEN_SIZE + row_base + wr;
    const device uint2* w2_ptr = reinterpret_cast<const device uint2*>(Wd) + w_row_idx * 32ul + w_half;
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    zn_grouped_mma_run<16u, false>(smem, H, sorted_ts, w2_ptr, down_meta, w_row_idx * 8u, D_part, start, end, row_base, sg, tid);
}

kernel void qwen4_moe_prefill_reduce_bf16(
    const device bfloat* D_part [[buffer(0)]], const device float* scores [[buffer(1)]],
    const device bfloat* shared_y [[buffer(2)]], const device float* shgate [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant ZincParams& params [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint tok = tgpig.y, col4 = tgpig.x * 256u + tid;
    if (tok >= params.num_tokens || col4 >= 512u) return;
    const ulong col_off = ulong(col4) * 4ul, base_ts = ulong(tok) * 8ul;
    bfloat4 routed = bfloat4(float4(0.0f));
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const float4 y = q4_ld_bf16x4(D_part + (base_ts + j) * Q4_HIDDEN_SIZE + col_off);
        routed = bfloat4(float4(routed) + float4(bfloat4(y * scores[tok * 8u + j])));
    }
    float4 tot = float4(routed);
    const ulong y_off = ulong(tok) * Q4_HIDDEN_SIZE + col_off;
    if ((params.flags & ZN_FLAG_ADD_SHARED) != 0u) {
        const float4 sy = q4_ld_bf16x4(shared_y + y_off);
        tot += ((params.flags & ZN_FLAG_SHARED_PREGATED) != 0u) ? sy : float4(bfloat4(shgate[tok] * sy));
    }
    q4_st_bf16x4(Y + y_off, tot);
}

kernel void qwen4_moe_prefill_gu_qmv_q4(
    const device bfloat* X [[buffer(0)]], const device uint32_t* exp_offsets [[buffer(1)]],
    const device uint32_t* sorted_ts [[buffer(2)]], const device uint32_t* active_experts [[buffer(3)]],
    const device uint32_t* Wg [[buffer(4)]], const device bfloat* Sg [[buffer(5)]], const device bfloat* Bg [[buffer(6)]],
    const device uint32_t* Wu [[buffer(7)]], const device bfloat* Su [[buffer(8)]], const device bfloat* Bu [[buffer(9)]],
    device bfloat* H [[buffer(10)]], constant ZincParams& params [[buffer(11)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const Q4Affine gate_meta{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(params.flags, Q4_UP)};
    constexpr uint K = Q4_HIDDEN_SIZE, M = Q4_MOE_INTER, GROUPS = 32u;

    const uint exp_id = active_experts[tgpig.y], row0 = tgpig.x * 4u + sg * 2u;
    if (row0 >= M) return;
    const uint start = exp_offsets[exp_id], end = exp_offsets[exp_id + 1u], cnt_tot = end - start;
    if (cnt_tot == 0u) return;

    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    if (cnt_tot == 1u) {
        const uint ts[1] = { sorted_ts[start] };
        zn_prefill_gu_2rows<1u>(X, Wg2, Wu2, gate_meta, up_meta, H, exp_id, row0, ts, lane);
        return;
    }
    if (cnt_tot == 2u) {
        const uint ts[2] = { sorted_ts[start], sorted_ts[start + 1u] };
        zn_prefill_gu_2rows<2u>(X, Wg2, Wu2, gate_meta, up_meta, H, exp_id, row0, ts, lane);
        return;
    }

    const ulong base_r0 = ulong(exp_id) * M + row0;
    for (uint rr = 0u; rr < 2u; ++rr) {
        const ulong base_r = base_r0 + ulong(rr);
        for (uint first = start; first < end; first += 8u) {
            const uint cnt = min(8u, end - first);
            float g[8] = {}, u[8] = {};
            #pragma unroll
            for (uint kb = 0u; kb < 4u; ++kb) {
                const ulong wo = base_r * 128ul + (kb * 32u + lane);
                const ulong so = base_r * GROUPS + (kb * 8u + (lane >> 2u));
                const uint2 wgv = Wg2[wo], wuv = Wu2[wo];
                const float2 sbg = gate_meta.load(so), sbu = up_meta.load(so);
                for (uint c = 0u; c < cnt; ++c) {
                    float xt[16];
                    const float sx = q4_q4_load16(X + ulong(sorted_ts[first + c] >> 3u) * K + kb * 512u + lane * 16u, xt);
                    g[c] += zn_prefill_dot16(wgv, xt, sbg, sx);
                    u[c] += zn_prefill_dot16(wuv, xt, sbu, sx);
                }
            }
            for (uint c = 0u; c < cnt; ++c) {
                const float vg = simd_sum(g[c]), vu = simd_sum(u[c]);
                if (lane == 0u) H[ulong(sorted_ts[first + c]) * M + row0 + rr] = zn_prefill_swiglu(vg, vu);
            }
        }
    }
}

template <uint CNT>
static inline void zn_prefill_down_qmv_small(
    const device bfloat* H, const device uint2* Wd2, Q4Affine down_meta, device bfloat* D_part,
    uint exp_id, uint row_base, const thread uint* ts, uint lane
) {
    constexpr uint K = Q4_MOE_INTER, N = Q4_HIDDEN_SIZE, GROUPS = 8u;
    const uint g = lane >> 2u;
    float xt[CNT][16], sx[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) sx[c] = q4_q4_load16(H + ulong(ts[c]) * K + lane * 16u, xt[c]);

    for (uint grp = 0u; grp < 16u; grp += 4u) {
        float4 res[CNT];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const ulong ri = ulong(exp_id) * N + row_base + grp + r;
            const uint2 wv = Wd2[ri * 32ul + lane];
            const float2 sb = down_meta.load(ri * GROUPS + g);
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) res[c][r] = simd_sum(zn_prefill_dot16(wv, xt[c], sb, sx[c]));
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) q4_st_bf16x4(D_part + ulong(ts[c]) * N + row_base + grp, res[c]);
        }
    }
}

kernel void qwen4_moe_prefill_down_qmv_q4(
    const device bfloat* H [[buffer(0)]], const device uint32_t* exp_offsets [[buffer(1)]],
    const device uint32_t* sorted_ts [[buffer(2)]], const device uint32_t* active_experts [[buffer(3)]],
    const device uint32_t* Wd [[buffer(4)]], const device bfloat* Sd [[buffer(5)]], const device bfloat* Bd [[buffer(6)]],
    device bfloat* D_part [[buffer(7)]], constant ZincParams& params [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    constexpr uint K = Q4_MOE_INTER, N = Q4_HIDDEN_SIZE, GROUPS = 8u;
    const uint exp_id = active_experts[tgpig.y], row_base = tgpig.x * 32u + sg * 16u;
    if (row_base >= N) return;
    const uint start = exp_offsets[exp_id], end = exp_offsets[exp_id + 1u], cnt = end - start;
    if (cnt == 0u) return;

    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);
    if (cnt == 1u) {
        const uint ts[1] = { sorted_ts[start] };
        zn_prefill_down_qmv_small<1u>(H, Wd2, down_meta, D_part, exp_id, row_base, ts, lane);
        return;
    }
    if (cnt == 2u) {
        const uint ts[2] = { sorted_ts[start], sorted_ts[start + 1u] };
        zn_prefill_down_qmv_small<2u>(H, Wd2, down_meta, D_part, exp_id, row_base, ts, lane);
        return;
    }

    const uint g = lane >> 2u, cnt_even = cnt & ~1u;
    for (uint r = 0u; r < 16u; ++r) {
        const ulong ri = ulong(exp_id) * N + row_base + r;
        const uint2 wv = Wd2[ri * 32ul + lane];
        const float2 sb = down_meta.load(ri * GROUPS + g);
        for (uint t = 0u; t < cnt_even; t += 2u) {
            const uint ts0 = sorted_ts[start + t], ts1 = sorted_ts[start + t + 1u];
            float xt0[16], xt1[16];
            const float s0 = q4_q4_load16(H + ulong(ts0) * K + lane * 16u, xt0);
            const float s1 = q4_q4_load16(H + ulong(ts1) * K + lane * 16u, xt1);
            const float d0 = simd_sum(zn_prefill_dot16(wv, xt0, sb, s0));
            const float d1 = simd_sum(zn_prefill_dot16(wv, xt1, sb, s1));
            if (lane == 0u) {
                D_part[ulong(ts0) * N + row_base + r] = bfloat(d0);
                D_part[ulong(ts1) * N + row_base + r] = bfloat(d1);
            }
        }
        if ((cnt & 1u) != 0u) {
            const uint ts = sorted_ts[start + cnt_even];
            float xt[16];
            const float sx = q4_q4_load16(H + ulong(ts) * K + lane * 16u, xt);
            const float d = simd_sum(zn_prefill_dot16(wv, xt, sb, sx));
            if (lane == 0u) D_part[ulong(ts) * N + row_base + r] = bfloat(d);
        }
    }
}
