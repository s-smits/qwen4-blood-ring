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
    const device ushort4* X4, const device ushort4* Wr4,
    const device uint32_t* W_shgate, const device bfloat* W_shgate_s, const device bfloat* W_shgate_b,
    device bfloat* logits, device float* out_shgate,
    uint expert, uint lane, uint t_base, uint n_tok, bool is_q8
) {
    float acc[MAX_T] = {};
    if (!IS_SHGATE) {
        const device uint4* X8 = reinterpret_cast<const device uint4*>(X4);
        const device uint4* Wr8 = reinterpret_cast<const device uint4*>(Wr4);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint vi8 = lane + i * 32u;
            const uint4 wr = Wr8[vi8];
            const float4 w0 = q4_u16x4_to_f4(as_type<ushort4>(wr.xy));
            const float4 w1 = q4_u16x4_to_f4(as_type<ushort4>(wr.zw));
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < n_tok) {
                    const uint4 xr = X8[(t_base + t) * 256u + vi8];
                    acc[t] += dot(w0, q4_u16x4_to_f4(as_type<ushort4>(xr.xy)));
                    acc[t] += dot(w1, q4_u16x4_to_f4(as_type<ushort4>(xr.zw)));
                }
            }
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint vi = lane + i * 32u;
            const float4 w = float4(bfloat4(zn_load_shgate_w4(W_shgate, W_shgate_s, W_shgate_b, vi, is_q8)));
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < n_tok) acc[t] += dot(w, q4_u16x4_to_f4(X4[(t_base + t) * 512u + vi]));
            }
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

static inline float zn_load16_swar_u4(const device bfloat* x, thread float4* xv) {
    #pragma clang fp reassociate(off)
    const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
    const uint4 r0 = x8[0], r1 = x8[1];
    q4_uint4_to_f32x2(r0, xv[0], xv[1]);
    q4_uint4_to_f32x2(r1, xv[2], xv[3]);
    float s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) s += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
    return s;
}

static inline float zn_load16_packed_u4(const device bfloat* x, thread ushort4* h) {
    #pragma clang fp reassociate(off)
    const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
    const uint4 r0 = x8[0], r1 = x8[1];
    h[0] = as_type<ushort4>(r0.xy);
    h[1] = as_type<ushort4>(r0.zw);
    h[2] = as_type<ushort4>(r1.xy);
    h[3] = as_type<ushort4>(r1.zw);
    float s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float4 v = q4_u16x4_to_f4(h[i]);
        s += (v.x + v.y) + (v.z + v.w);
    }
    return s;
}

static inline float zn_dot16_from_q(const thread half4* q, const thread float4* xv, float2 sb, float sx) {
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

// 2x-rate Apple7 FP16-pipe Q4x32 dequant (sc*64 keeps small Q4 scales out of FP16 subnormals).
static inline void zn_dequant_q4_x32_to_tg_half4(uint4 p, float2 sb, threadgroup half4* dst) {
    const half sc_h = half(sb.x * 64.0f), bi_h = half(sb.y * 64.0f);
    half4 q0, q1, q2, q3;
    q4_q4_unpack16_swar(p.xy, q0, q1, q2, q3);
    dst[0] = fma(q0, sc_h, bi_h);
    dst[1] = fma(q1, sc_h, bi_h);
    dst[2] = fma(q2, sc_h, bi_h);
    dst[3] = fma(q3, sc_h, bi_h);
    q4_q4_unpack16_swar(p.zw, q0, q1, q2, q3);
    dst[4] = fma(q0, sc_h, bi_h);
    dst[5] = fma(q1, sc_h, bi_h);
    dst[6] = fma(q2, sc_h, bi_h);
    dst[7] = fma(q3, sc_h, bi_h);
}

// Shared 22.5 KiB TG memory layout for BK=64 expert-grouped Q4 MMA kernels (matches gs=64, 128-bit uint4 loads).
union ZnGroupedSmem {
    struct {
        half Xs[32][72];
        half Ws[128][72];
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
        const float4 gv = (*reinterpret_cast<const threadgroup float4*>(&stage[er][ec4])) * 0.015625f;
        const float4 uv = (*reinterpret_cast<const threadgroup float4*>(&stage[er][64u + ec4])) * 0.015625f;
        *reinterpret_cast<device bfloat4*>(out_buf + ulong(ts_e) * OUT_STRIDE + row_base + ec4) = bfloat4(
            zn_prefill_swiglu(gv.x, uv.x), zn_prefill_swiglu(gv.y, uv.y),
            zn_prefill_swiglu(gv.z, uv.z), zn_prefill_swiglu(gv.w, uv.w)
        );
    } else {
        const uint ec8 = ec << 3u;
        device bfloat* ddst = out_buf + ulong(ts_e) * OUT_STRIDE + row_base + ec8;
        const threadgroup float4* src4 = reinterpret_cast<const threadgroup float4*>(&stage[er][ec8]);
        q4_st_bf16x4(ddst + 0u, src4[0] * 0.015625f);
        q4_st_bf16x4(ddst + 4u, src4[1] * 0.015625f);
    }
}

template <uint TM, uint TN>
static inline void zn_grouped_store_acc(
    thread const simdgroup_float8x8 (*acc)[TN], threadgroup float (*stage)[132],
    uint row_idx0, uint n_rows, uint w_sg_row
) {
    #pragma unroll
    for (uint r = 0u; r < n_rows; ++r)
        #pragma unroll
        for (uint tn = 0u; tn < TN; ++tn)
            simdgroup_store(acc[row_idx0 + r][tn], &stage[r * 8u][w_sg_row + tn * 8u], 132u, ulong2(0ul, 0ul), false);
}

template <uint N_M8, uint K_STEPS, bool IS_GU>
static inline void zn_grouped_mma_tile(
    threadgroup ZnGroupedSmem& smem,
    const device bfloat* X_in, const device uint32_t* sorted_ts,
    const device uint4* w4_ptr, Q4Affine meta, ulong first_group,
    device bfloat* out_buf, uint pos, uint cnt_tile, uint row_base, uint sg, uint tid
) {
    constexpr uint K = K_STEPS * 64u, BK = 64u, BK_PAD = 72u;
    constexpr uint M_LIM = N_M8 * 8u;
    constexpr uint TM = (N_M8 <= 3u) ? N_M8 : 2u;
    constexpr uint TN = (N_M8 <= 3u) ? 2u : 4u;

    const uint x_row = tid >> 3u, x_col = (tid & 7u) << 3u;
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

    const device uint4* x_row_ptr = reinterpret_cast<const device uint4*>(X_in + ulong(my_in_row) * K + x_col);
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&smem.hot.Xs[x_row][x_col]);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&smem.hot.Ws[wr][w_half << 5u]);

    uint4 x_cur = (x_row < cnt_tile) ? x_row_ptr[0] : uint4(0u);
    uint4 w_cur = w4_ptr[0];
    float2 sb = meta.load(first_group);

    for (uint k_step = 0u; k_step < K_STEPS; ++k_step) {
        if (x_row < M_LIM) {
            if (x_row < cnt_tile) {
                xdst[0] = half4(q4_u16x4_to_f4(as_type<ushort4>(x_cur.xy)));
                xdst[1] = half4(q4_u16x4_to_f4(as_type<ushort4>(x_cur.zw)));
            } else {
                xdst[0] = half4(0.0h);
                xdst[1] = half4(0.0h);
            }
        }
        zn_dequant_q4_x32_to_tg_half4(w_cur, sb, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_step + 1u < K_STEPS) {
            const uint nk = k_step + 1u;
            if (x_row < cnt_tile) x_cur = x_row_ptr[nk << 3u];
            w_cur = w4_ptr[nk << 1u];
            sb = meta.load(first_group + nk);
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
        zn_grouped_store_acc<TM, TN>(acc, smem.stage, 0u, (N_M8 == 1u) ? 1u : 2u, w_sg_row);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    zn_grouped_store_stage<IS_GU>(smem.stage, sorted_ts, out_buf, pos, row_base, cnt_tile, 0u, er, ec);

    if (N_M8 >= 3u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (N_M8 == 3u) {
            zn_grouped_store_acc<TM, TN>(acc, smem.stage, 2u, 1u, w_sg_row);
        } else if (sg_m == 1u) {
            zn_grouped_store_acc<TM, TN>(acc, smem.stage, 0u, 2u, w_sg_row);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        zn_grouped_store_stage<IS_GU>(smem.stage, sorted_ts, out_buf, pos, row_base, cnt_tile, 16u, er, ec);
    }
}

template <uint K_STEPS, bool IS_GU>
static inline void zn_grouped_mma_run(
    threadgroup ZnGroupedSmem& smem,
    const device bfloat* X_in, const device uint32_t* sorted_ts,
    const device uint4* w4_ptr, Q4Affine meta, ulong first_group,
    device bfloat* out_buf, uint start, uint end, uint row_base, uint sg, uint tid
) {
    for (uint pos = start; pos < end; pos += 32u) {
        const uint cnt_tile = min(32u, end - pos);
        const uint n_m8 = (cnt_tile + 7u) >> 3u;
        if (n_m8 == 1u)      zn_grouped_mma_tile<1u, K_STEPS, IS_GU>(smem, X_in, sorted_ts, w4_ptr, meta, first_group, out_buf, pos, cnt_tile, row_base, sg, tid);
        else if (n_m8 == 2u) zn_grouped_mma_tile<2u, K_STEPS, IS_GU>(smem, X_in, sorted_ts, w4_ptr, meta, first_group, out_buf, pos, cnt_tile, row_base, sg, tid);
        else if (n_m8 == 3u) zn_grouped_mma_tile<3u, K_STEPS, IS_GU>(smem, X_in, sorted_ts, w4_ptr, meta, first_group, out_buf, pos, cnt_tile, row_base, sg, tid);
        else                 zn_grouped_mma_tile<4u, K_STEPS, IS_GU>(smem, X_in, sorted_ts, w4_ptr, meta, first_group, out_buf, pos, cnt_tile, row_base, sg, tid);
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
    if (T == 0u || gy > 32u) return;
    const device ushort4* X4 = reinterpret_cast<const device ushort4*>(X);

    if (gy == 32u) {
        if (sg != 0u || ((params.flags & ZN_FLAG_SKIP_SHGATE) != 0u)) return;
        zn_rtr_dispatch_t<true>(X4, nullptr, W_shgate, W_shgate_s, W_shgate_b, logits, out_shgate,
                                0u, lane, T, (params.flags & ZN_FLAG_SHGATE_Q8) != 0u);
        return;
    }
    const uint expert = gy * 8u + sg;
    const device ushort4* Wr4 = reinterpret_cast<const device ushort4*>(W_router) + ulong(expert) * 512ul;
    zn_rtr_dispatch_t<false>(X4, Wr4, nullptr, nullptr, nullptr, logits, out_shgate, expert, lane, T, false);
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
        zn_rtr_dispatch_t<false>(x4, router + id * 512u, nullptr, nullptr, nullptr, logits, shgate, id, lane, n, false);
    } else if (id == 512u) {
        zn_rtr_dispatch_t<true>(x4, nullptr, w0, s0, b0, logits, shgate, 0u, lane, n, true);
    } else if (id < 512u) {
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint row = (id - 256u) * 2u + r, w = row * 512u, g = row * 16u;
            if (n == 1u)      q4_shared_dual<1u, true>(x, wg + w, gs + g, gb + g, wu + w, us + g, ub + g, h + row, 1u, Q4_HIDDEN_SIZE, Q4_MOE_INTER, lane, false);
            else if (n <= 4u) q4_shared_dual<4u, true>(x, wg + w, gs + g, gb + g, wu + w, us + g, ub + g, h + row, n, Q4_HIDDEN_SIZE, Q4_MOE_INTER, lane, false);
            else              q4_shared_dual<8u, true>(x, wg + w, gs + g, gb + g, wu + w, us + g, ub + g, h + row, n, Q4_HIDDEN_SIZE, Q4_MOE_INTER, lane, false);
        }
    }
}

template <uint NM, uint BK, uint BK_PAD>
static inline void zn_route_gu_mma_kstep_acc(
    threadgroup half* Xs, threadgroup half* my_W, uint sg_col, thread simdgroup_float8x8* acc
) {
    #pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
        simdgroup_half8x8 b;
        simdgroup_load(b, my_W + sg_col * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
        #pragma unroll
        for (uint m = 0u; m < NM; ++m) {
            simdgroup_half8x8 a;
            simdgroup_load(a, Xs + (m * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(acc[m], a, b, acc[m]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TILE_M>
static inline void zn_route_gu_mma_impl(
    threadgroup half* smem_h,
    const device bfloat* x, const device ushort4* router,
    const device uint* w0, const device bfloat* s0, const device bfloat* b0,
    device bfloat* logits, device float* shgate,
    const device uint* wg, const device bfloat* gs, const device bfloat* gb,
    const device uint* wu, const device bfloat* us, const device bfloat* ub,
    device bfloat* h, constant ZincParams& params,
    uint3 group, uint sg, uint lane
) {
    constexpr uint NM = TILE_M / 8u;
    const uint t_base = group.y * TILE_M;
    if (t_base >= params.num_tokens || group.x > 40u) return;
    const uint n = min(TILE_M, params.num_tokens - t_base);

    if (group.x == 40u) {
        // Split shgate across all 4 simdgroups (max 4 tokens/SG -> acc[4] instead of acc[16]).
        const uint sg_t0 = sg * 4u;
        if (sg_t0 < n)
            zn_rtr_row_block<4u, true>(reinterpret_cast<const device ushort4*>(x), nullptr, w0, s0, b0, logits, shgate, 0u, lane, t_base + sg_t0, min(4u, n - sg_t0), true);
        return;
    }

    // BK=64 keeps smem <= 6.9 KiB (4-5 TGs/core on Apple7 -> minimal waves for 41 TGs),
    // with branchless uint4 X loads, uint4 weight prefetch, and 2x-rate FP16-pipe Q8 dequant (sc*64).
    constexpr uint BK = 64u, BK_PAD = 72u;
    const device bfloat* x_tile = x + ulong(t_base) * Q4_HIDDEN_SIZE;
    device bfloat* h_tile = h + ulong(t_base) * Q4_MOE_INTER;
    const uint tid = sg * 32u + lane;
    const uint xr = (TILE_M == 8u) ? (tid >> 4u) : (tid >> 3u);
    const uint xc = (TILE_M == 8u) ? ((tid & 15u) << 2u) : ((tid & 7u) << 3u);
    const uint xm32 = (xr < n) ? 0xFFFFFFFFu : 0u;
    const device ushort* x_row = reinterpret_cast<const device ushort*>(
        x_tile + ulong(min(xr, n - 1u)) * Q4_HIDDEN_SIZE + xc);
    threadgroup half* Xs = smem_h;
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);

    if (group.x < 8u) {
        const uint col0 = group.x * 32u;
        threadgroup half* Ws = smem_h + TILE_M * BK_PAD;
        const uint wr = tid >> 2u, wc = (tid & 3u) << 4u;
        const device uint4* wr8_row = reinterpret_cast<const device uint4*>(router + ulong(col0 + wr) * 512ul) + (wc >> 3u);
        threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wc);
        simdgroup_float8x8 acc[NM];
        #pragma unroll
        for (uint m = 0u; m < NM; ++m) acc[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint4 pf_q0 = wr8_row[0], pf_q1 = wr8_row[1];
        for (uint k = 0u; k < Q4_HIDDEN_SIZE; k += BK) {
            if (TILE_M == 8u) {
                const ushort4 raw = (*reinterpret_cast<const device ushort4*>(x_row + k)) & ushort(xm32);
                xdst[0] = half4(q4_u16x4_to_f4(raw));
            } else {
                float4 f0, f1;
                q4_uint4_to_f32x2((*reinterpret_cast<const device uint4*>(x_row + k)) & xm32, f0, f1);
                xdst[0] = half4(f0); xdst[1] = half4(f1);
            }
            wdst[0] = half4(q4_u16x4_to_f4(as_type<ushort4>(pf_q0.xy)));
            wdst[1] = half4(q4_u16x4_to_f4(as_type<ushort4>(pf_q0.zw)));
            wdst[2] = half4(q4_u16x4_to_f4(as_type<ushort4>(pf_q1.xy)));
            wdst[3] = half4(q4_u16x4_to_f4(as_type<ushort4>(pf_q1.zw)));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nk = k + BK;
            if (nk < Q4_HIDDEN_SIZE) {
                const device uint4* wn = wr8_row + (nk >> 3u);
                pf_q0 = wn[0]; pf_q1 = wn[1];
            }
            zn_route_gu_mma_kstep_acc<NM, BK, BK_PAD>(Xs, Ws, sg * 8u, acc);
        }
        threadgroup float* stage = reinterpret_cast<threadgroup float*>(smem_h);
        #pragma unroll
        for (uint m = 0u; m < NM; ++m) {
            simdgroup_store(acc[m], stage + (m * 8u) * 32u + sg * 8u, 32u, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* logits_tile = logits + ulong(t_base) * Q4_MOE_EXPERTS;
        #pragma unroll
        for (uint p = 0u; p < 2u * NM; ++p) {
            const uint idx = tid + p * 128u, r = idx >> 5u, c = idx & 31u;
            if (r < n) logits_tile[ulong(r) * Q4_MOE_EXPERTS + col0 + c] = bfloat(stage[r * 32u + c]);
        }
        return;
    }

    const uint col0 = (group.x - 8u) * 16u;
    threadgroup half* Wgs = smem_h + TILE_M * BK_PAD;
    threadgroup half* Wus = Wgs + 16u * BK_PAD;
    const bool is_up = (tid >= 64u);
    const uint lt = tid & 63u, wr = lt >> 2u, wc = (lt & 3u) << 4u, gn = col0 + wr;
    const device uint4* w_src4 = reinterpret_cast<const device uint4*>((is_up ? wu : wg) + ulong(gn) * 512ul) + (wc >> 4u);
    const device bfloat* s_src = (is_up ? us : gs) + ulong(gn) * 16ul;
    const device bfloat* b_src = (is_up ? ub : gb) + ulong(gn) * 16ul;
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>((is_up ? Wus : Wgs) + wr * BK_PAD + wc);
    const uint sg_col = (sg & 1u) * 8u;
    simdgroup_float8x8 acc[NM];
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) acc[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 2-step unrolled double-prefetch matching gs=128 (zero modulo branches, 2x weight MLP, same 5.76/6.91 KiB SRAM).
    uint4 pf_w0 = w_src4[0], pf_w1 = w_src4[4];
    half pf_sc_h = half(float(s_src[0]) * 64.0f), pf_bi_h = half(float(b_src[0]) * 64.0f);

    for (uint k = 0u; k < Q4_HIDDEN_SIZE; k += 128u) {
        if (TILE_M == 8u) {
            const ushort4 raw = (*reinterpret_cast<const device ushort4*>(x_row + k)) & ushort(xm32);
            xdst[0] = half4(q4_u16x4_to_f4(raw));
        } else {
            float4 f0, f1;
            q4_uint4_to_f32x2((*reinterpret_cast<const device uint4*>(x_row + k)) & xm32, f0, f1);
            xdst[0] = half4(f0); xdst[1] = half4(f1);
        }
        wdst[0] = fma(q4_q8_unpack4_h4(pf_w0.x), pf_sc_h, pf_bi_h);
        wdst[1] = fma(q4_q8_unpack4_h4(pf_w0.y), pf_sc_h, pf_bi_h);
        wdst[2] = fma(q4_q8_unpack4_h4(pf_w0.z), pf_sc_h, pf_bi_h);
        wdst[3] = fma(q4_q8_unpack4_h4(pf_w0.w), pf_sc_h, pf_bi_h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k + 128u < Q4_HIDDEN_SIZE) pf_w0 = w_src4[(k + 128u) >> 4u];
        zn_route_gu_mma_kstep_acc<NM, BK, BK_PAD>(Xs, (sg < 2u) ? Wgs : Wus, sg_col, acc);

        const uint k1 = k + 64u;
        if (TILE_M == 8u) {
            const ushort4 raw = (*reinterpret_cast<const device ushort4*>(x_row + k1)) & ushort(xm32);
            xdst[0] = half4(q4_u16x4_to_f4(raw));
        } else {
            float4 f0, f1;
            q4_uint4_to_f32x2((*reinterpret_cast<const device uint4*>(x_row + k1)) & xm32, f0, f1);
            xdst[0] = half4(f0); xdst[1] = half4(f1);
        }
        wdst[0] = fma(q4_q8_unpack4_h4(pf_w1.x), pf_sc_h, pf_bi_h);
        wdst[1] = fma(q4_q8_unpack4_h4(pf_w1.y), pf_sc_h, pf_bi_h);
        wdst[2] = fma(q4_q8_unpack4_h4(pf_w1.z), pf_sc_h, pf_bi_h);
        wdst[3] = fma(q4_q8_unpack4_h4(pf_w1.w), pf_sc_h, pf_bi_h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k + 128u < Q4_HIDDEN_SIZE) {
            const uint ng = (k + 128u) >> 7u;
            pf_w1 = w_src4[(k + 192u) >> 4u];
            pf_sc_h = half(float(s_src[ng]) * 64.0f);
            pf_bi_h = half(float(b_src[ng]) * 64.0f);
        }
        zn_route_gu_mma_kstep_acc<NM, BK, BK_PAD>(Xs, (sg < 2u) ? Wgs : Wus, sg_col, acc);
    }

    threadgroup float* stage_g = reinterpret_cast<threadgroup float*>(smem_h);
    threadgroup float* stage_u = stage_g + TILE_M * 16u;
    threadgroup float* my_stage = (sg < 2u) ? stage_g : stage_u;
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) {
        simdgroup_store(acc[m], my_stage + (m * 8u) * 16u + sg_col, 16u, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint p = 0u; p < NM; ++p) {
        const uint idx = tid + p * 128u, r = idx >> 4u, c = idx & 15u;
        if (r < n) h_tile[ulong(r) * Q4_MOE_INTER + col0 + c] = zn_prefill_swiglu(stage_g[idx] * 0.015625f, stage_u[idx] * 0.015625f);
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
    alignas(16) threadgroup half smem_h[40u * 72u]; // 5,760 B -> 5 TGs/core on Apple7
    zn_route_gu_mma_impl<8u>(smem_h, x, router, w0, s0, b0, logits, shgate, wg, gs, gb, wu, us, ub, h, params, group, sg, lane);
}

kernel void qwen4_zinc_route_gu_mma16(
    const device bfloat* x [[buffer(0)]], const device ushort4* router [[buffer(1)]],
    const device uint* w0 [[buffer(2)]], const device bfloat* s0 [[buffer(3)]], const device bfloat* b0 [[buffer(4)]],
    device bfloat* logits [[buffer(5)]], device float* shgate [[buffer(6)]],
    const device uint* wg [[buffer(7)]], const device bfloat* gs [[buffer(8)]], const device bfloat* gb [[buffer(9)]],
    const device uint* wu [[buffer(10)]], const device bfloat* us [[buffer(11)]], const device bfloat* ub [[buffer(12)]],
    device bfloat* h [[buffer(13)]], constant ZincParams& params [[buffer(14)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup half smem_h[48u * 72u]; // 6,912 B -> 4 TGs/core on Apple7
    zn_route_gu_mma_impl<16u>(smem_h, x, router, w0, s0, b0, logits, shgate, wg, gs, gb, wu, us, ub, h, params, group, sg, lane);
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
        q4_q8_decode4<7u>(h, wd, ds, db, Q4_MOE_INTER, 128ul, 4ul, base, lane, n, v);
        if (lane == 0u) {
            #pragma unroll
            for (uint t = 0u; t < 4u; ++t) if (t < n) q4_st_bf16x4(y + t * Q4_HIDDEN_SIZE + base, v[t]);
        }
    } else {
        #pragma unroll
        for (uint r = 0u; r < 4u; r += 2u) {
            const uint row = base + r, w = row * 128u, g = row * 4u;
            q4_shared_dual<4u, false>(h, wd + w, ds + g, db + g, wd + w + 128u, ds + g + 4u, db + g + 4u,
                                      y + row, n, Q4_MOE_INTER, Q4_HIDDEN_SIZE, lane, false);
        }
    }
}

template <bool PAIRED>
static inline void zn_gu_pairs_2rows(
    const device bfloat* X, const device uint2* Wg2, const device uint2* Wu2,
    Q4Affine gate_meta, Q4Affine up_meta, device bfloat* H,
    ulong base_r0, uint tok, uint ts, uint row0, uint lane
) {
    const ulong base_r1 = base_r0 + 1ul;
    const device bfloat* x0p = X + ulong(tok) * Q4_HIDDEN_SIZE + lane * 16u;
    const device bfloat* x1p = PAIRED ? (X + ulong(tok + 1u) * Q4_HIDDEN_SIZE + lane * 16u) : nullptr;
    float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
    float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint w_off = kb * 32u + lane, s_off = kb * 8u + (lane >> 2u);
        const ulong wo0 = base_r0 * 128ul + w_off, so0 = base_r0 * 32ul + s_off;
        const ulong wo1 = base_r1 * 128ul + w_off, so1 = base_r1 * 32ul + s_off;
        // Issue all 4 weight + 4 affine-meta loads together (4x MLP) before SWAR dots; 0-ULP FP order unchanged.
        const uint2 wg0 = Wg2[wo0], wu0 = Wu2[wo0], wg1 = Wg2[wo1], wu1 = Wu2[wo1];
        const float2 sbg0 = gate_meta.load(so0), sbu0 = up_meta.load(so0);
        const float2 sbg1 = gate_meta.load(so1), sbu1 = up_meta.load(so1);
        float4 xt0[4], xt1[4];
        const float s0 = zn_load16_swar_u4(x0p + kb * 512u, xt0);
        const float s1 = PAIRED ? zn_load16_swar_u4(x1p + kb * 512u, xt1) : 0.0f;
        if (PAIRED) {
            q4_q4_dot16_x2_swar(wg0, xt0, s0, xt1, s1, sbg0, g0_0, g0_1);
            q4_q4_dot16_x2_swar(wu0, xt0, s0, xt1, s1, sbu0, u0_0, u0_1);
            q4_q4_dot16_x2_swar(wg1, xt0, s0, xt1, s1, sbg1, g1_0, g1_1);
            q4_q4_dot16_x2_swar(wu1, xt0, s0, xt1, s1, sbu1, u1_0, u1_1);
        } else {
            g0_0 += q4_q4_dot16_swar(wg0, xt0, sbg0, s0);
            u0_0 += q4_q4_dot16_swar(wu0, xt0, sbu0, s0);
            g1_0 += q4_q4_dot16_swar(wg1, xt0, sbg1, s0);
            u1_0 += q4_q4_dot16_swar(wu1, xt0, sbu1, s0);
        }
    }
    g0_0 = simd_sum(g0_0); u0_0 = simd_sum(u0_0); g1_0 = simd_sum(g1_0); u1_0 = simd_sum(u1_0);
    if (PAIRED) {
        g0_1 = simd_sum(g0_1); u0_1 = simd_sum(u0_1); g1_1 = simd_sum(g1_1); u1_1 = simd_sum(u1_1);
    }
    if (lane == 0u) {
        const ulong ob0 = ulong(ts) * Q4_MOE_INTER + row0;
        H[ob0] = zn_bf16_swiglu(g0_0, u0_0);
        H[ob0 + 1u] = zn_bf16_swiglu(g1_0, u1_0);
        if (PAIRED) {
            const ulong ob1 = ulong(ts + 8u) * Q4_MOE_INTER + row0;
            H[ob1] = zn_bf16_swiglu(g0_1, u0_1);
            H[ob1 + 1u] = zn_bf16_swiglu(g1_1, u1_1);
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
    const uint row0 = tgpig.y * 4u + sg * 2u, ts = tgpig.z, tok = ts >> 3u;
    if (tok >= params.num_tokens || row0 >= Q4_MOE_INTER) return;

    const bool paired = ((pair_masks[tok >> 1u] >> (ts & 7u)) & 1u) != 0u;
    if (paired && ((tok & 1u) == 1u)) return;

    const Q4Affine gate_meta{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(params.flags, Q4_UP)};
    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    const ulong base_r0 = ulong(inds[ts]) * Q4_MOE_INTER + row0;

    if (paired) zn_gu_pairs_2rows<true> (X, Wg2, Wu2, gate_meta, up_meta, H, base_r0, tok, ts, row0, lane);
    else        zn_gu_pairs_2rows<false>(X, Wg2, Wu2, gate_meta, up_meta, H, base_r0, tok, ts, row0, lane);
}

static inline void zn_down_rows_single(
    const device uint2* Wd2, Q4Affine down_meta, ulong base,
    const thread float4* xt, float sx, float sc, uint g, uint lane, threadgroup float* part_dst
) {
    for (uint r = 0u; r < 16u; r += 4u) {
        uint2 w[4];
        float2 sb[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            w[j] = Wd2[(base + r + j) * 32ul + lane];
            sb[j] = down_meta.load((base + r + j) * 8ul + g);
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float d = simd_sum(q4_q4_dot16_swar(w[j], xt, sb[j], sx));
            if (lane == 0u) part_dst[r + j] = float(bfloat(d)) * sc;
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
    constexpr uint RPS = 16u;
    const uint T = params.num_tokens, row0 = tgpig.x * RPS, pair = tgpig.z, t0 = pair * 2u;
    if (t0 >= T || row0 >= Q4_HIDDEN_SIZE) return;

    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    const bool has_pair = (t0 + 1u) < T;
    const uint g = lane >> 2u;
    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);
    threadgroup float part[2][8][RPS + 1u];

    float4 xt0[4];
    const float sx0 = zn_load16_swar_u4(H + ulong(t0 * 8u + slot) * Q4_MOE_INTER + lane * 16u, xt0);
    const float sc0 = scores[t0 * 8u + slot];
    const ulong base0 = ulong(inds[t0 * 8u + slot]) * Q4_HIDDEN_SIZE + row0;

    if (!has_pair) {
        zn_down_rows_single(Wd2, down_meta, base0, xt0, sx0, sc0, g, lane, part[0][slot]);
    } else {
        float4 xt1[4];
        const float sx1 = zn_load16_swar_u4(H + ulong((t0 + 1u) * 8u + slot) * Q4_MOE_INTER + lane * 16u, xt1);
        const float sc1 = scores[(t0 + 1u) * 8u + slot];
        const uint mask = pair_masks[pair];
        const uint dst = (params.flags & Q4_INDEPENDENT_ROWS) ? (mask >> (8u + 3u * slot)) & 7u : slot;
        if ((mask >> slot) & 1u) {
            for (uint r = 0u; r < RPS; r += 4u) {
                uint2 w[4];
                float2 sb[4];
                float a[4] = {}, b[4] = {};
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    w[j] = Wd2[(base0 + r + j) * 32ul + lane];
                    sb[j] = down_meta.load((base0 + r + j) * 8ul + g);
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    q4_q4_dot16_x2_swar(w[j], xt0, sx0, xt1, sx1, sb[j], a[j], b[j]);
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
            const ulong base1 = ulong(inds[(t0 + 1u) * 8u + slot]) * Q4_HIDDEN_SIZE + row0;
            zn_down_rows_single(Wd2, down_meta, base0, xt0, sx0, sc0, g, lane, part[0][slot]);
            zn_down_rows_single(Wd2, down_meta, base1, xt1, sx1, sc1, g, lane, part[1][dst]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slot < (has_pair ? 2u : 1u) && lane < RPS) {
        const uint tok = t0 + slot;
        float tot = (part[slot][0][lane] + part[slot][1][lane]) + (part[slot][2][lane] + part[slot][3][lane])
                  + (part[slot][4][lane] + part[slot][5][lane]) + (part[slot][6][lane] + part[slot][7][lane]);
        const ulong y_idx = ulong(tok) * Q4_HIDDEN_SIZE + row0 + lane;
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

    constexpr uint BM = 32u, BN = 32u, BK = 64u, H_STRIDE = 72u, F_STRIDE = 36u;
    const uint n_base = tgpig.x * BN, tid = sg * 32u + lane, sg_m = sg >> 1u, sg_n = sg & 1u;
    const device uint4* X8 = reinterpret_cast<const device uint4*>(X);
    const device uint4* Wr8 = reinterpret_cast<const device uint4*>(W_router);

    threadgroup half smem_h[2u * BM * H_STRIDE]; // 9,216 B -> 3 TGs/core on Apple7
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

    const uint r0 = tid >> 3u, r1 = (tid + 128u) >> 3u, col8 = tid & 7u, col = col8 << 3u;
    const bool r0_ok = (t_base + r0) < T, r1_ok = (t_base + r1) < T;
    const device uint4* xp0 = X8 + ulong(min(t_base + r0, T - 1u)) * 256ul + col8;
    const device uint4* xp1 = X8 + ulong(min(t_base + r1, T - 1u)) * 256ul + col8;
    const device uint4* wp0 = Wr8 + ulong(n_base + r0) * 256ul + col8;
    const device uint4* wp1 = Wr8 + ulong(n_base + r1) * 256ul + col8;
    threadgroup half4* ad0 = reinterpret_cast<threadgroup half4*>(As + r0 * H_STRIDE + col);
    threadgroup half4* ad1 = reinterpret_cast<threadgroup half4*>(As + r1 * H_STRIDE + col);
    threadgroup half4* bd0 = reinterpret_cast<threadgroup half4*>(Bs + r0 * H_STRIDE + col);
    threadgroup half4* bd1 = reinterpret_cast<threadgroup half4*>(Bs + r1 * H_STRIDE + col);

    uint4 x_pf0 = r0_ok ? xp0[0] : uint4(0u);
    uint4 x_pf1 = r1_ok ? xp1[0] : uint4(0u);
    uint4 w_pf0 = wp0[0], w_pf1 = wp1[0];

    for (uint kb = 0u; kb < Q4_HIDDEN_SIZE; kb += BK) {
        if (r0_ok) {
            ad0[0] = half4(q4_u16x4_to_f4(as_type<ushort4>(x_pf0.xy)));
            ad0[1] = half4(q4_u16x4_to_f4(as_type<ushort4>(x_pf0.zw)));
        } else { ad0[0] = half4(0.0h); ad0[1] = half4(0.0h); }
        if (r1_ok) {
            ad1[0] = half4(q4_u16x4_to_f4(as_type<ushort4>(x_pf1.xy)));
            ad1[1] = half4(q4_u16x4_to_f4(as_type<ushort4>(x_pf1.zw)));
        } else { ad1[0] = half4(0.0h); ad1[1] = half4(0.0h); }
        bd0[0] = half4(q4_u16x4_to_f4(as_type<ushort4>(w_pf0.xy)));
        bd0[1] = half4(q4_u16x4_to_f4(as_type<ushort4>(w_pf0.zw)));
        bd1[0] = half4(q4_u16x4_to_f4(as_type<ushort4>(w_pf1.xy)));
        bd1[1] = half4(q4_u16x4_to_f4(as_type<ushort4>(w_pf1.zw)));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nk = kb + BK;
        if (nk < Q4_HIDDEN_SIZE) {
            const uint k8 = nk >> 3u;
            if (r0_ok) x_pf0 = xp0[k8];
            if (r1_ok) x_pf1 = xp1[k8];
            w_pf0 = wp0[k8];
            w_pf1 = wp1[k8];
        }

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
        if ((nk & (segment - 1u)) == 0u) {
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

// Shared exact prefill Q4 g64 Gate+Up+SwiGLU for ROWS output rows and up to MAX_C tokens (zero-I2F SWAR, low register pressure).
template <uint ROWS, uint MAX_C>
static inline void zn_prefill_gu_block(
    const device bfloat* X, const device uint2* Wg2, const device uint2* Wu2,
    Q4Affine gate_meta, Q4Affine up_meta, device bfloat* H,
    uint exp_id, uint row0, const thread uint* ts, uint cnt, uint lane
) {
    const ulong base_r0 = ulong(exp_id) * Q4_MOE_INTER + row0;
    const uint n_c = (MAX_C <= 2u) ? MAX_C : cnt;
    float g[ROWS][MAX_C] = {}, u[ROWS][MAX_C] = {};
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint w_off = kb * 32u + lane, s_off = kb * 8u + (lane >> 2u);
        uint2 wgv[ROWS], wuv[ROWS];
        float2 sbg[ROWS], sbu[ROWS];
        #pragma unroll
        for (uint rr = 0u; rr < ROWS; ++rr) {
            const ulong br = base_r0 + ulong(rr);
            const ulong wo = br * 128ul + w_off, so = br * 32ul + s_off;
            wgv[rr] = Wg2[wo]; wuv[rr] = Wu2[wo];
            sbg[rr] = gate_meta.load(so); sbu[rr] = up_meta.load(so);
        }
        if (MAX_C == 1u) {
            float4 xt[4];
            const float sx = zn_load16_swar_u4(X + ulong(ts[0] >> 3u) * Q4_HIDDEN_SIZE + kb * 512u + lane * 16u, xt);
            #pragma unroll
            for (uint rr = 0u; rr < ROWS; ++rr) {
                g[rr][0] += q4_q4_dot16_swar(wgv[rr], xt, sbg[rr], sx);
                u[rr][0] += q4_q4_dot16_swar(wuv[rr], xt, sbu[rr], sx);
            }
        } else if (MAX_C == 2u) {
            float4 xt0[4], xt1[4];
            const float s0 = zn_load16_swar_u4(X + ulong(ts[0] >> 3u) * Q4_HIDDEN_SIZE + kb * 512u + lane * 16u, xt0);
            const float s1 = zn_load16_swar_u4(X + ulong(ts[1] >> 3u) * Q4_HIDDEN_SIZE + kb * 512u + lane * 16u, xt1);
            #pragma unroll
            for (uint rr = 0u; rr < ROWS; ++rr) {
                q4_q4_dot16_x2_swar(wgv[rr], xt0, s0, xt1, s1, sbg[rr], g[rr][0], g[rr][1]);
                q4_q4_dot16_x2_swar(wuv[rr], xt0, s0, xt1, s1, sbu[rr], u[rr][0], u[rr][1]);
            }
        } else {
            ushort4 x_tok[MAX_C][4];
            float sx[MAX_C];
            #pragma unroll
            for (uint c = 0u; c < MAX_C; ++c) {
                if (c < n_c) sx[c] = zn_load16_packed_u4(X + ulong(ts[c] >> 3u) * Q4_HIDDEN_SIZE + kb * 512u + lane * 16u, x_tok[c]);
            }
            #pragma unroll
            for (uint rr = 0u; rr < ROWS; ++rr) {
                half4 q[4];
                q4_q4_unpack16_swar(wgv[rr], q[0], q[1], q[2], q[3]);
                const float4 fg0 = float4(q[0]), fg1 = float4(q[1]), fg2 = float4(q[2]), fg3 = float4(q[3]);
                #pragma unroll
                for (uint c = 0u; c < MAX_C; ++c) {
                    if (c < n_c) {
                        const float4 x0 = q4_u16x4_to_f4(x_tok[c][0]);
                        const float4 x1 = q4_u16x4_to_f4(x_tok[c][1]);
                        const float4 x2 = q4_u16x4_to_f4(x_tok[c][2]);
                        const float4 x3 = q4_u16x4_to_f4(x_tok[c][3]);
                        float d = (fg0.x * x0.x + fg0.y * x0.y + fg0.z * x0.z + fg0.w * x0.w)
                                + (fg1.x * x1.x + fg1.y * x1.y + fg1.z * x1.z + fg1.w * x1.w)
                                + (fg2.x * x2.x + fg2.y * x2.y + fg2.z * x2.z + fg2.w * x2.w)
                                + (fg3.x * x3.x + fg3.y * x3.y + fg3.z * x3.z + fg3.w * x3.w);
                        g[rr][c] += fma(sbg[rr].x, d, sbg[rr].y * sx[c]);
                    }
                }
                q4_q4_unpack16_swar(wuv[rr], q[0], q[1], q[2], q[3]);
                const float4 fu0 = float4(q[0]), fu1 = float4(q[1]), fu2 = float4(q[2]), fu3 = float4(q[3]);
                #pragma unroll
                for (uint c = 0u; c < MAX_C; ++c) {
                    if (c < n_c) {
                        const float4 x0 = q4_u16x4_to_f4(x_tok[c][0]);
                        const float4 x1 = q4_u16x4_to_f4(x_tok[c][1]);
                        const float4 x2 = q4_u16x4_to_f4(x_tok[c][2]);
                        const float4 x3 = q4_u16x4_to_f4(x_tok[c][3]);
                        float d = (fu0.x * x0.x + fu0.y * x0.y + fu0.z * x0.z + fu0.w * x0.w)
                                + (fu1.x * x1.x + fu1.y * x1.y + fu1.z * x1.z + fu1.w * x1.w)
                                + (fu2.x * x2.x + fu2.y * x2.y + fu2.z * x2.z + fu2.w * x2.w)
                                + (fu3.x * x3.x + fu3.y * x3.y + fu3.z * x3.z + fu3.w * x3.w);
                        u[rr][c] += fma(sbu[rr].x, d, sbu[rr].y * sx[c]);
                    }
                }
            }
        }
    }
    for (uint c = 0u; c < n_c; ++c) {
        #pragma unroll
        for (uint rr = 0u; rr < ROWS; ++rr) {
            const float vg = simd_sum(g[rr][c]), vu = simd_sum(u[rr][c]);
            if (lane == 0u) H[ulong(ts[c]) * Q4_MOE_INTER + row0 + rr] = zn_prefill_swiglu(vg, vu);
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
    zn_prefill_gu_block<2u, 1u>(
        X, reinterpret_cast<const device uint2*>(Wg), reinterpret_cast<const device uint2*>(Wu),
        Q4Affine{Sg, Bg, q4_packed(params.flags, Q4_GATE)}, Q4Affine{Su, Bu, q4_packed(params.flags, Q4_UP)},
        H, inds[ts], row0, ts_arr, 1u, lane);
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
    constexpr uint RPS = 16u;
    const uint row0 = tgpig.x * RPS, tok = tgpig.y;
    if (tok >= params.num_tokens || row0 >= Q4_HIDDEN_SIZE) return;

    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    const uint g = lane >> 2u, ts = tok * 8u + slot;
    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);
    threadgroup float part[8][RPS];

    float xt[16];
    const float sx = q4_q4_load16(H + ulong(ts) * Q4_MOE_INTER + lane * 16u, xt);
    const uint exp_id = inds[ts];
    const float sc = scores[ts];
    for (uint r = 0u; r < RPS; ++r) {
        const ulong ri = ulong(exp_id) * Q4_HIDDEN_SIZE + (row0 + r);
        const float d = simd_sum(zn_prefill_dot16(Wd2[ri * 32ul + lane], xt, down_meta.load(ri * 8ul + g), sx));
        if (lane == 0u) part[slot][r] = float(bfloat(d)) * sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slot == 0u && lane < RPS) {
        bfloat routed = bfloat(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) routed = bfloat(float(routed) + float(bfloat(part[j][lane])));
        float tot = float(routed);
        const ulong y_idx = ulong(tok) * Q4_HIDDEN_SIZE + row0 + lane;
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
    uint sg_tier_tot[3][8];
    uint sg_tier_off[3][8];
    uint tier_base[3];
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
    uint is_t[3] = { 0u, 0u, 0u };
    uint t_excl[3] = { 0u, 0u, 0u };
    if (LPT_ACTIVE) {
        is_t[0] = uint(c >= 4u);
        is_t[1] = uint(c == 2u || c == 3u);
        is_t[2] = uint(c == 1u);
        #pragma unroll
        for (uint k = 0u; k < 3u; ++k) t_excl[k] = simd_prefix_exclusive_sum(is_t[k]);
    }
    if (lane == 31u) {
        sm.sg_totals[sg] = intra_excl + c;
        if (LPT_ACTIVE) {
            #pragma unroll
            for (uint k = 0u; k < 3u; ++k) sm.sg_tier_tot[k][sg] = t_excl[k] + is_t[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint st = (lane < 8u) ? sm.sg_totals[lane] : 0u;
        const uint sp = simd_prefix_exclusive_sum(st);
        if (lane < 8u) sm.sg_offsets[lane] = sp;
        if (lane == 7u) exp_offsets[Q4_MOE_EXPERTS] = sp + st;
        if (LPT_ACTIVE) {
            uint tot[3];
            #pragma unroll
            for (uint k = 0u; k < 3u; ++k) {
                const uint tt = (lane < 8u) ? sm.sg_tier_tot[k][lane] : 0u;
                const uint tp = simd_prefix_exclusive_sum(tt);
                if (lane < 8u) sm.sg_tier_off[k][lane] = tp;
                tot[k] = tp + tt;
            }
            if (lane == 7u) {
                const uint n_act = tot[0] + tot[1] + tot[2];
                sm.tier_base[0] = 0u;
                sm.tier_base[1] = tot[0];
                sm.tier_base[2] = tot[0] + tot[1];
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
        #pragma unroll
        for (uint k = 0u; k < 3u; ++k) {
            if (is_t[k] != 0u) active_experts[sm.tier_base[k] + sm.sg_tier_off[k][sg] + t_excl[k]] = tid;
        }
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
    const device uint4* w4_ptr = reinterpret_cast<const device uint4*>(is_up ? Wu : Wg) + w_row_idx * 64ul + w_half;
    const Q4Affine row_meta = is_up ? Q4Affine{Su, Bu, q4_packed(params.flags, Q4_UP)}
                                    : Q4Affine{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    zn_grouped_mma_run<32u, true>(smem, X, sorted_ts, w4_ptr, row_meta, w_row_idx * 32u, H, start, end, row_base, sg, tid);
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
    const device uint4* w4_ptr = reinterpret_cast<const device uint4*>(Wd) + w_row_idx * 16ul + w_half;
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    zn_grouped_mma_run<8u, false>(smem, H, sorted_ts, w4_ptr, down_meta, w_row_idx * 8u, D_part, start, end, row_base, sg, tid);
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
    const uint exp_id = active_experts[tgpig.y], row0 = tgpig.x * 4u + sg * 2u;
    if (row0 >= Q4_MOE_INTER) return;
    const uint start = exp_offsets[exp_id], end = exp_offsets[exp_id + 1u], cnt_tot = end - start;
    if (cnt_tot == 0u) return;

    const Q4Affine gate_meta{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(params.flags, Q4_UP)};
    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    if (cnt_tot <= 2u) {
        const uint ts[2] = { sorted_ts[start], sorted_ts[min(start + 1u, end - 1u)] };
        if (cnt_tot == 1u) zn_prefill_gu_block<2u, 1u>(X, Wg2, Wu2, gate_meta, up_meta, H, exp_id, row0, ts, 1u, lane);
        else               zn_prefill_gu_block<2u, 2u>(X, Wg2, Wu2, gate_meta, up_meta, H, exp_id, row0, ts, 2u, lane);
        return;
    }

    for (uint first = start; first < end; first += 4u) {
        const uint cnt = min(4u, end - first);
        uint ts[4];
        for (uint c = 0u; c < cnt; ++c) ts[c] = sorted_ts[first + c];
        zn_prefill_gu_block<2u, 4u>(X, Wg2, Wu2, gate_meta, up_meta, H, exp_id, row0, ts, cnt, lane);
    }
}

template <uint CNT>
static inline void zn_prefill_down_qmv_chunk(
    const device bfloat* H, const device uint2* Wd2, Q4Affine down_meta, device bfloat* D_part,
    uint exp_id, uint row_base, const thread uint* ts, uint n_c, uint lane
) {
    const uint g = lane >> 2u;
    ushort4 h_tok[CNT][4];
    float sx[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        if (CNT <= 2u || c < n_c) {
            sx[c] = zn_load16_packed_u4(H + ulong(ts[c]) * Q4_MOE_INTER + lane * 16u, h_tok[c]);
        }
    }

    for (uint grp = 0u; grp < 16u; grp += 4u) {
        uint2 wv[4];
        float2 sb[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const ulong ri = ulong(exp_id) * Q4_HIDDEN_SIZE + row_base + grp + r;
            wv[r] = Wd2[ri * 32ul + lane];
            sb[r] = down_meta.load(ri * 8ul + g);
        }
        float4 res[CNT];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            half4 q[4];
            q4_q4_unpack16_swar(wv[r], q[0], q[1], q[2], q[3]);
            const float4 f0 = float4(q[0]), f1 = float4(q[1]), f2 = float4(q[2]), f3 = float4(q[3]);
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) {
                if (CNT <= 2u || c < n_c) {
                    const float4 x0 = q4_u16x4_to_f4(h_tok[c][0]);
                    const float4 x1 = q4_u16x4_to_f4(h_tok[c][1]);
                    const float4 x2 = q4_u16x4_to_f4(h_tok[c][2]);
                    const float4 x3 = q4_u16x4_to_f4(h_tok[c][3]);
                    float a = fma(f0.x, x0.x, 0.0f);
                    a = fma(f0.y, x0.y, a); a = fma(f0.z, x0.z, a); a = fma(f0.w, x0.w, a);
                    a = fma(f1.x, x1.x, a); a = fma(f1.y, x1.y, a); a = fma(f1.z, x1.z, a); a = fma(f1.w, x1.w, a);
                    a = fma(f2.x, x2.x, a); a = fma(f2.y, x2.y, a); a = fma(f2.z, x2.z, a); a = fma(f2.w, x2.w, a);
                    a = fma(f3.x, x3.x, a); a = fma(f3.y, x3.y, a); a = fma(f3.z, x3.z, a); a = fma(f3.w, x3.w, a);
                    res[c][r] = simd_sum(fma(sb[r].x, a, sb[r].y * sx[c]));
                }
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) {
                if (CNT <= 2u || c < n_c) q4_st_bf16x4(D_part + ulong(ts[c]) * Q4_HIDDEN_SIZE + row_base + grp, res[c]);
            }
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
    const uint exp_id = active_experts[tgpig.y], row_base = tgpig.x * 32u + sg * 16u;
    if (row_base >= Q4_HIDDEN_SIZE) return;
    const uint start = exp_offsets[exp_id], end = exp_offsets[exp_id + 1u], cnt = end - start;
    if (cnt == 0u) return;

    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);
    if (cnt <= 2u) {
        const uint ts[2] = { sorted_ts[start], sorted_ts[min(start + 1u, end - 1u)] };
        if (cnt == 1u) zn_prefill_down_qmv_chunk<1u>(H, Wd2, down_meta, D_part, exp_id, row_base, ts, 1u, lane);
        else           zn_prefill_down_qmv_chunk<2u>(H, Wd2, down_meta, D_part, exp_id, row_base, ts, 2u, lane);
        return;
    }

    for (uint first = start; first < end; first += 4u) {
        const uint n_c = min(4u, end - first);
        uint ts[4];
        for (uint c = 0u; c < n_c; ++c) ts[c] = sorted_ts[first + c];
        zn_prefill_down_qmv_chunk<4u>(H, Wd2, down_meta, D_part, exp_id, row_base, ts, n_c, lane);
    }
}
