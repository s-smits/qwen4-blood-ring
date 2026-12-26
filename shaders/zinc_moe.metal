#include "common.h"

// ============================================================================
// Qwen4-35B-A3B Standalone Metal 3.1 MoE Kernels (Zero MLX)
//   1. Zinc v3_pairs Decode / Verify (T <= 16, supports any T >= 1):
//      - qwen4_zinc_route_gu and qwen4_zinc_topk_down (Q8 shared expert, T <= 4)
//      - qwen4_zinc_v3_rtr_multi
//      - qwen4_zinc_v3_topk_pairs
//      - qwen4_zinc_gu_pairs_affine
//      - qwen4_zinc_v3_down_pairs
//   2. Prefill MoE Direct (arbitrary T, zero extra scratch, GPU||ANE overlap):
//      - qwen4_moe_prefill_router_bf16   (tiled simdgroup_float8x8 BF16 + shgate)
//      - qwen4_moe_prefill_topk          (1 TG/token exact BF16 softmax + top-8)
//      - qwen4_moe_prefill_gu_q4         (direct zero-SRAM Q4 g64 gate+up+SwiGLU)
//      - qwen4_moe_prefill_down_q4       (direct Q4 g64 down + 8-expert sum + optional shared)
//      - qwen4_moe_add_shared_bf16       (post-ane_wait shared_y add, in-place safe)
//   3. Prefill MoE grouped by expert (T >= 33, matrix tiles from T = 128):
//      - qwen4_moe_prefill_group_experts (1-TG 256-bin histogram + prefix sum + scatter)
//      - qwen4_moe_prefill_gu_grouped_q4 (8-token SRAM-batched Q4 g64 gate+up+SwiGLU)
//      - qwen4_moe_prefill_down_grouped_q4 (8-token SRAM-batched Q4 g64 down -> D_part)
//      - qwen4_moe_prefill_reduce_bf16   (vectorized 8-expert weighted sum + optional shared)
//
// ZincParams (32 bytes, align 16, defined in shaders/common.h):
//   [0]  num_tokens  : T (active tokens)
//   [4]  hidden_size : 2048
//   [8]  inter_size  : 512
//   [12] num_experts : 256
//   [16] top_k       : 8
//   [20] group_size  : 64
//   [24] num_pairs   : (T + 1) / 2
//   [28] flags       :
//        bit 0 (0x01) ZN_FLAG_NORM_TOPK       : normalize top-8 probabilities in BF16
//        bit 1 (0x02) ZN_FLAG_ADD_SHARED      : add shared_y in down/reduce kernels (0 = routed only for GPU||ANE overlap)
//        bit 2 (0x04) ZN_FLAG_SHGATE_Q8       : W_shgate is raw affine Q8 g64 u32[512] + bf16 scales/biases[32] (0 = bfloat[2048])
//        bit 3 (0x08) ZN_FLAG_SHARED_PREGATED : shared_y already includes sigmoid(shared_expert_gate(x)) (e.g. fused ANE)
//        bit 4 (0x10) ZN_FLAG_SKIP_SHGATE     : skip out_shgate computation in router kernels
//        bits 5..7   Q4_GATE, Q4_UP, Q4_DOWN : per-projection packed scale and bias planes
// ============================================================================

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
constant constexpr uint ZN_FLAG_NORM_TOPK       = 1u << 0u;
constant constexpr uint ZN_FLAG_ADD_SHARED      = 1u << 1u;
constant constexpr uint ZN_FLAG_SHGATE_Q8       = 1u << 2u;
constant constexpr uint ZN_FLAG_SHARED_PREGATED = 1u << 3u;
constant constexpr uint ZN_FLAG_SKIP_SHGATE     = 1u << 4u;

// ============================================================================
// File-Local Helpers (all prefixed with zn_)
// ============================================================================

static inline float4 zn_u16x4_to_f4(ushort4 h) {
    return float4(
        as_type<float>(uint(h.x) << 16u),
        as_type<float>(uint(h.y) << 16u),
        as_type<float>(uint(h.z) << 16u),
        as_type<float>(uint(h.w) << 16u)
    );
}

// Exact MLX BF16 sigmoid matching zinc_kernels.py bit-for-bit.
static inline float zn_bf16_sigmoid(float tot) {
    const float g_rd = float(bfloat(tot));
    const bfloat e = bfloat(1.0f + float(bfloat(precise::exp(abs(g_rd)))));
    const bfloat y = bfloat(precise::divide(1.0f, float(e)));
    const bfloat s = (g_rd < 0.0f) ? y : bfloat(1.0f - float(y));
    return float(s);
}

// Exact Zinc v3 BF16 SwiGLU epilogue matching zinc_kernels.py bit-for-bit.
static inline bfloat zn_bf16_swiglu(float g, float u) {
    const float gr = float(bfloat(g));
    const float ur = float(bfloat(u));
    return bfloat((gr * precise::divide(1.0f, 1.0f + precise::exp(-gr))) * ur);
}

// Compiled prefill rounds sigmoid, SiLU and the product separately.
static inline bfloat zn_prefill_swiglu(float g, float u) {
    return bfloat(float(q4_silu_bf16(bfloat(g))) * float(bfloat(u)));
}

// Load 4 weights of shared_expert_gate at vec4 index vi in [0..511].
// Supports both raw affine Q8 g64 (ZN_FLAG_SHGATE_Q8) and pre-dequantized float[2048].
static inline float4 zn_load_shgate_w4(
    const device uint32_t* W_shgate,
    const device bfloat*   W_shgate_s,
    const device bfloat*   W_shgate_b,
    uint vi,
    bool is_q8
) {
    if (is_q8) {
        const uint g = vi >> 4u;
        return q4_dequant_q8_x4(W_shgate[vi], float(W_shgate_s[g]), float(W_shgate_b[g]));
    }
    const device bfloat4* Wsg4 = reinterpret_cast<const device bfloat4*>(W_shgate);
    return float4(Wsg4[vi]);
}

// Exact MLX BF16 softmax + top-8 selection (verbatim port of zinc_exact_topk8).
// Executed by a single 32-lane simdgroup over row_logits[256].
static inline void zn_exact_topk8(
    const device bfloat* row_logits,
    uint lane,
    thread uint* sel_i,
    thread float* sel_p
) {
    float ld[2][4];
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            ld[s][i] = float(row_logits[(s * 32u + lane) * 4u + i]);
        }
    }
    float lane_max = -INFINITY;
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
        float m = -numeric_limits<float>::max();
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            m = (m < ld[s][i]) ? ld[s][i] : m;
        }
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
    for (uint s = 0u; s < 2u; ++s) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint k = s * 4u + i;
            const uint expert = (s * 32u + lane) * 4u + i;
            const float val = float(bfloat(ld[s][i] * normalizer));
            key[k] = isnan(val) ? 0u : ((((as_type<uint>(val) >> 16u) + 1u) << 16u) | expert);
        }
    }

    // The low bits of every nonzero key contain the expert ID, so the
    // winner is unique even when BF16 probabilities tie.
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint best = 0u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            best = max(best, key[k]);
        }
        const uint sel = simd_max(best);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            key[k] = (key[k] == sel) ? 0u : key[k];
        }
        sel_p[j] = (sel == 0u) ? -INFINITY : as_type<float>(((sel >> 16u) - 1u) << 16u);
        sel_i[j] = (sel == 0u) ? Q4_MOE_EXPERTS : (sel & 0xffffu);
    }
}

// Compile-time unrolled register accumulator block for Zinc v3 router expert row.
// Reads W_router[expert] ONCE across up to MAX_T tokens with zero stack spill.
template <uint MAX_T>
static inline void zn_rtr_expert_block(
    const device ushort4* X4,
    const device ushort4* Wr4,
    device bfloat* logits,
    uint expert,
    uint lane,
    uint t_base,
    uint n_tok
) {
    float acc[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        acc[t] = 0.0f;
    }
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const uint vi = lane + i * 32u;
        const float4 w = zn_u16x4_to_f4(Wr4[vi]);
        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            if (t < n_tok) {
                const float4 xv = zn_u16x4_to_f4(X4[(t_base + t) * 512u + vi]);
                acc[t] += dot(w, xv);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        if (t < n_tok) {
            const float s = simd_sum(acc[t]);
            if (lane == 0u) {
                logits[(t_base + t) * Q4_MOE_EXPERTS + expert] = bfloat(s);
            }
        }
    }
}

// Compile-time unrolled register accumulator block for shared_expert_gate row.
// Reads W_shgate ONCE across up to MAX_T tokens with zero stack spill.
template <uint MAX_T>
static inline void zn_rtr_shgate_block(
    const device ushort4* X4,
    const device uint32_t* W_shgate,
    const device bfloat* W_shgate_s,
    const device bfloat* W_shgate_b,
    device float* out_shgate,
    uint lane,
    uint t_base,
    uint n_tok,
    bool is_q8
) {
    float acc[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        acc[t] = 0.0f;
    }
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const uint vi = lane + i * 32u;
        const float4 w_raw = zn_load_shgate_w4(W_shgate, W_shgate_s, W_shgate_b, vi, is_q8);
        const float4 w = float4(bfloat4(w_raw));
        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            if (t < n_tok) {
                const float4 xv = zn_u16x4_to_f4(X4[(t_base + t) * 512u + vi]);
                acc[t] += dot(w, xv);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        if (t < n_tok) {
            const float tot = simd_sum(acc[t]);
            if (lane == 0u) {
                out_shgate[t_base + t] = zn_bf16_sigmoid(tot);
            }
        }
    }
}

// Unpack 16 packed Q4 weights (uint2) via zero-I2F packed half2 magic-exponent trick
// (as_type<half2>(nib | 0x64006400) - 1024.0h == exact q in 0..15), then exact FP32
// affine fma(q, sc, bi) -> FP16 into TG memory for native Apple7 simdgroup_half8x8 MMA.
static inline void zn_dequant_q4_x16_to_tg_half4(
    uint2 p,
    float sc,
    float bi,
    threadgroup half4* dst
) {
    const uint w0 = p.x;
    const uint w1 = p.y;
    const half2 a04 = as_type<half2>((w0 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 a15 = as_type<half2>(((w0 >>  4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 a26 = as_type<half2>(((w0 >>  8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 a37 = as_type<half2>(((w0 >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    dst[0] = half4(clamp(fma(float4(a04.x, a15.x, a26.x, a37.x), sc, bi), -65504.0f, 65504.0f));
    dst[1] = half4(clamp(fma(float4(a04.y, a15.y, a26.y, a37.y), sc, bi), -65504.0f, 65504.0f));

    const half2 b04 = as_type<half2>((w1 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 b15 = as_type<half2>(((w1 >>  4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 b26 = as_type<half2>(((w1 >>  8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 b37 = as_type<half2>(((w1 >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    dst[2] = half4(clamp(fma(float4(b04.x, b15.x, b26.x, b37.x), sc, bi), -65504.0f, 65504.0f));
    dst[3] = half4(clamp(fma(float4(b04.y, b15.y, b26.y, b37.y), sc, bi), -65504.0f, 65504.0f));
}

// Shared 12.5 KiB TG memory layout for hot expert-grouped Q4 MMA kernels (2 TGs/core on Apple7 & Apple9!).
union ZnGroupedSmem {
    struct {
        half Xs[32][40];      // 32 * 40 * 2 =  2,560 B (16B aligned, bank-conflict free)
        half Ws[128][40];     // 128 * 40 * 2 = 10,240 B -> 12,800 B total (12.5 KiB)
    } hot;
    float stage[16][132];     // 16 * 132 * 4 =  8,448 B <= 12,800 B (16B aligned, zero 8-way conflict)
};

// Compile-time specialized hot-bin MMA tile (BM <= 32, BN = 128, BK = 32) with:
//   - N_M8 == 1 (cnt 1..8)  : WM=1 x WN=8, 8x16/sg  (2 MMAs/kk, 2 accs/sg)
//   - N_M8 == 2 (cnt 9..16) : WM=1 x WN=8, 16x16/sg (4 MMAs/kk, 4 accs/sg, 1.00 loads/MMA)
//   - N_M8 == 3 (cnt 17..24): WM=1 x WN=8, 24x16/sg (6 MMAs/kk, 6 accs/sg, 0.83 loads/MMA — 100% balanced!)
//   - N_M8 == 4 (cnt 25..32): WM=2 x WN=4, 16x32/sg (8 MMAs/kk, 8 accs/sg, 0.75 loads/MMA = qlinear class!)
// Hoisting N_M8 outside the K-loop eliminates per-step branching and minimizes per-mode register pressure.
template <uint N_M8, uint K_STEPS, bool IS_GU>
static inline void zn_grouped_mma_tile(
    threadgroup ZnGroupedSmem& smem,
    const device bfloat*   X_in,
    const device uint32_t* sorted_ts,
    const device uint2*    w2_ptr,
    Q4Affine               meta,
    ulong                  first_group,
    device bfloat*         out_buf,
    uint pos,
    uint cnt_tile,
    uint row_base,
    uint sg,
    uint tid
) {
    constexpr uint K = K_STEPS * 32u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 40u;
    constexpr uint STAGE_LD = 132u;
    constexpr uint OUT_STRIDE = IS_GU ? Q4_MOE_INTER : Q4_HIDDEN_SIZE;
    constexpr uint M_LIM = N_M8 * 8u;
    constexpr uint TM = (N_M8 <= 3u) ? N_M8 : 2u;
    constexpr uint TN = (N_M8 <= 3u) ? 2u : 4u;

    const uint x_row = tid >> 3u;            // 0..31
    const uint x_col = (tid & 7u) << 2u;     // 0, 4, ..., 28
    const uint wr = tid >> 1u;               // 0..127
    const uint w_half = tid & 1u;            // 0 or 1 -> cols 0..15 or 16..31
    const uint er = tid >> 4u;               // 0..15
    const uint ec = tid & 15u;               // 0..15

    const uint my_ts = (x_row < cnt_tile) ? sorted_ts[pos + x_row] : 0u;
    const uint my_in_row = IS_GU ? (my_ts >> 3u) : my_ts;

    const uint sg_m = sg >> 2u;
    const uint sg_n = sg & 3u;
    const uint m0_sg = (N_M8 <= 3u) ? 0u : (sg_m * 16u);
    const uint w_sg_row = (N_M8 <= 3u) ? (sg << 4u) : (sg_n << 5u);

    simdgroup_float8x8 acc[TM][TN];
    #pragma unroll
    for (uint tm = 0u; tm < TM; ++tm) {
        #pragma unroll
        for (uint tn = 0u; tn < TN; ++tn) {
            acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // Software-pipelined BK=32 K-loop: prefetch tile k+1 BEFORE MMA!
    const device ushort4* x_row_ptr = reinterpret_cast<const device ushort4*>(X_in + ulong(my_in_row) * K + x_col);
    ushort4 x_cur = (x_row < cnt_tile) ? x_row_ptr[0] : ushort4(0u);
    uint2 w_cur = w2_ptr[0];
    float2 sb = meta.load(first_group);

    for (uint k_step = 0u; k_step < K_STEPS; ++k_step) {
        if (x_row < M_LIM) {
            *reinterpret_cast<threadgroup half4*>(&smem.hot.Xs[x_row][x_col]) =
                (x_row < cnt_tile) ? half4(clamp(zn_u16x4_to_f4(x_cur), -65504.0f, 65504.0f)) : half4(0.0h);
        }
        zn_dequant_q4_x16_to_tg_half4(
            w_cur, sb.x, sb.y,
            reinterpret_cast<threadgroup half4*>(&smem.hot.Ws[wr][w_half << 4u])
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_step + 1u < K_STEPS) {
            const uint nk = k_step + 1u;
            if (x_row < cnt_tile) {
                x_cur = x_row_ptr[nk << 3u];
            }
            w_cur = w2_ptr[nk << 1u];
            if ((k_step & 1u) == 1u) {
                const uint ng = nk >> 1u;
                sb = meta.load(first_group + ng);
            }
        }

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 A[TM];
            #pragma unroll
            for (uint tm = 0u; tm < TM; ++tm) {
                simdgroup_load(A[tm], &smem.hot.Xs[m0_sg + tm * 8u][kk], BK_PAD, ulong2(0ul, 0ul), false);
            }
            #pragma unroll
            for (uint tn = 0u; tn < TN; ++tn) {
                simdgroup_half8x8 B;
                simdgroup_load(B, &smem.hot.Ws[w_sg_row + tn * 8u][kk], BK_PAD, ulong2(0ul, 0ul), true);
                #pragma unroll
                for (uint tm = 0u; tm < TM; ++tm) {
                    simdgroup_multiply_accumulate(acc[tm][tn], A[tm], B, acc[tm][tn]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue Pass 0: rows [0 .. min(16, cnt_tile))
    if (N_M8 <= 3u || sg_m == 0u) {
        constexpr uint P0_TM = (N_M8 == 1u) ? 1u : 2u;
        #pragma unroll
        for (uint tm = 0u; tm < P0_TM; ++tm) {
            #pragma unroll
            for (uint tn = 0u; tn < TN; ++tn) {
                simdgroup_store(acc[tm][tn], &smem.stage[tm * 8u][w_sg_row + tn * 8u], STAGE_LD, ulong2(0ul, 0ul), false);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (er < cnt_tile) {
        const uint ts_e = sorted_ts[pos + er];
        if (IS_GU) {
            const uint ec4 = ec << 2u;
            const float4 gv = *reinterpret_cast<const threadgroup float4*>(&smem.stage[er][ec4]);
            const float4 uv = *reinterpret_cast<const threadgroup float4*>(&smem.stage[er][64u + ec4]);
            *reinterpret_cast<device vec<bfloat, 4>*>(out_buf + ulong(ts_e) * OUT_STRIDE + row_base + ec4) = vec<bfloat, 4>(
                zn_prefill_swiglu(gv.x, uv.x), zn_prefill_swiglu(gv.y, uv.y),
                zn_prefill_swiglu(gv.z, uv.z), zn_prefill_swiglu(gv.w, uv.w)
            );
        } else {
            const uint ec8 = ec << 3u;
            device bfloat* ddst = out_buf + ulong(ts_e) * OUT_STRIDE + row_base + ec8;
            const threadgroup float4* src4 = reinterpret_cast<const threadgroup float4*>(&smem.stage[er][ec8]);
            q4_st_bf16x4(ddst + 0u, src4[0]);
            q4_st_bf16x4(ddst + 4u, src4[1]);
        }
    }

    // Epilogue Pass 1 (only when N_M8 >= 3): rows [16 .. cnt_tile)
    if (N_M8 >= 3u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (N_M8 == 3u) {
            constexpr uint P1_TM_IDX = (N_M8 == 3u) ? 2u : 0u;
            #pragma unroll
            for (uint tn = 0u; tn < TN; ++tn) {
                simdgroup_store(acc[P1_TM_IDX][tn], &smem.stage[0u][w_sg_row + tn * 8u], STAGE_LD, ulong2(0ul, 0ul), false);
            }
        } else if (sg_m == 1u) {
            constexpr uint P1_TM = (N_M8 == 4u) ? 2u : 0u;
            #pragma unroll
            for (uint tm = 0u; tm < P1_TM; ++tm) {
                #pragma unroll
                for (uint tn = 0u; tn < TN; ++tn) {
                    simdgroup_store(acc[tm][tn], &smem.stage[tm * 8u][w_sg_row + tn * 8u], STAGE_LD, ulong2(0ul, 0ul), false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (16u + er < cnt_tile) {
            const uint ts_e = sorted_ts[pos + 16u + er];
            if (IS_GU) {
                const uint ec4 = ec << 2u;
                const float4 gv = *reinterpret_cast<const threadgroup float4*>(&smem.stage[er][ec4]);
                const float4 uv = *reinterpret_cast<const threadgroup float4*>(&smem.stage[er][64u + ec4]);
                *reinterpret_cast<device vec<bfloat, 4>*>(out_buf + ulong(ts_e) * OUT_STRIDE + row_base + ec4) = vec<bfloat, 4>(
                    zn_prefill_swiglu(gv.x, uv.x), zn_prefill_swiglu(gv.y, uv.y),
                    zn_prefill_swiglu(gv.z, uv.z), zn_prefill_swiglu(gv.w, uv.w)
                );
            } else {
                const uint ec8 = ec << 3u;
                device bfloat* ddst = out_buf + ulong(ts_e) * OUT_STRIDE + row_base + ec8;
                const threadgroup float4* src4 = reinterpret_cast<const threadgroup float4*>(&smem.stage[er][ec8]);
                q4_st_bf16x4(ddst + 0u, src4[0]);
                q4_st_bf16x4(ddst + 4u, src4[1]);
            }
        }
    }
}

// Sum the four nibbles per packed word before combining the four words.
// The affine scale and bias use one final fused multiply-add.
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

// PART 1: Zinc v3_pairs Decode / Verify Kernels (T <= 16, verbatim port)
// ============================================================================

// 1. Multi-token BF16 Router [256, 2048] + folded shared_expert_gate [2048]
// Dispatch: threadgroups = (1, 32, 1), threadsPerThreadgroup = (32, 8, 1) (1 exact wave on 8-core M1!)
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
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint T = params.num_tokens;
    const uint gy = tgpig.y;
    if (T == 0u || gy >= 32u) {
        return;
    }

    const device ushort4* X4 = reinterpret_cast<const device ushort4*>(X);
    const uint expert = gy * 8u + sg;
    const device ushort4* Wr4 = reinterpret_cast<const device ushort4*>(W_router) + ulong(expert) * 512ul;
    if (T == 1u) {
        zn_rtr_expert_block<1u>(X4, Wr4, logits, expert, lane, 0u, 1u);
    } else if (T <= 4u) {
        zn_rtr_expert_block<4u>(X4, Wr4, logits, expert, lane, 0u, T);
    } else if (T <= 8u) {
        zn_rtr_expert_block<8u>(X4, Wr4, logits, expert, lane, 0u, T);
    } else if (T <= 16u) {
        zn_rtr_expert_block<16u>(X4, Wr4, logits, expert, lane, 0u, T);
    } else {
        for (uint tb = 0u; tb < T; tb += 16u) {
            zn_rtr_expert_block<16u>(X4, Wr4, logits, expert, lane, tb, min(16u, T - tb));
        }
    }

    if (gy == 0u && sg == 0u && ((params.flags & ZN_FLAG_SKIP_SHGATE) == 0u)) {
        const bool is_q8 = (params.flags & ZN_FLAG_SHGATE_Q8) != 0u;
        if (T == 1u) {
            zn_rtr_shgate_block<1u>(X4, W_shgate, W_shgate_s, W_shgate_b, out_shgate, lane, 0u, 1u, is_q8);
        } else if (T <= 4u) {
            zn_rtr_shgate_block<4u>(X4, W_shgate, W_shgate_s, W_shgate_b, out_shgate, lane, 0u, T, is_q8);
        } else if (T <= 8u) {
            zn_rtr_shgate_block<8u>(X4, W_shgate, W_shgate_s, W_shgate_b, out_shgate, lane, 0u, T, is_q8);
        } else if (T <= 16u) {
            zn_rtr_shgate_block<16u>(X4, W_shgate, W_shgate_s, W_shgate_b, out_shgate, lane, 0u, T, is_q8);
        } else {
            for (uint tb = 0u; tb < T; tb += 16u) {
                zn_rtr_shgate_block<16u>(X4, W_shgate, W_shgate_s, W_shgate_b, out_shgate, lane, tb, min(16u, T - tb), is_q8);
            }
        }
    }
}

static inline void zn_topk_pair(
    const device bfloat* logits, device uint* out_inds, device float* out_scores,
    device uint* pair_masks, constant ZincParams& params, uint pair, uint sg, uint lane,
    threadgroup uint (*tg_i)[8], threadgroup float (*tg_s)[8]
) {
    const uint T = params.num_tokens;
    const uint t0 = pair * 2u;
    if (t0 >= T) {
        return;
    }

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
    // Each group of eight lanes holds a copy of the slots. Only the first writes.
    const uint j = lane & 7u;
    const uint first = tg_i[0][j];
    if (lane < 8u) {
        out_inds[t0 * 8u + j] = first;
        out_scores[t0 * 8u + j] = tg_s[0][j];
    }
    uint pmask = 0u;
    // The mask also carries each second-row expert's original slot so
    // pairing cannot change its order in the final FP32 sum.
    uint original = j;
    uint second = tg_i[1][j];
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

// 2. Exact BF16 Softmax + Top-8 + Pair-Aligned Slot Permutation
// Dispatch: threadgroups = (1, P, 1) where P = (T + 1) / 2, threadsPerThreadgroup = (64, 1, 1)
kernel void qwen4_zinc_v3_topk_pairs(
    const device bfloat* logits     [[buffer(0)]],
    device uint32_t*     out_inds   [[buffer(1)]],
    device float*        out_scores [[buffer(2)]],
    device uint32_t*     pair_masks [[buffer(3)]],
    constant ZincParams& params     [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    threadgroup uint ids[2][8];
    threadgroup float weights[2][8];
    zn_topk_pair(logits, out_inds, out_scores, pair_masks, params, tgpig.y, sg, lane, ids, weights);
}

// On decode the shared expert and router consume the same activations.
// They meet only in the routed down projection. Use the first 128 groups
// for router rows, the next 128 for shared gate/up and the last for its gate.
kernel void qwen4_zinc_route_gu(
    const device bfloat* x [[buffer(0)]],
    const device ushort4* router [[buffer(1)]],
    const device uint* w0 [[buffer(2)]],
    const device bfloat* s0 [[buffer(3)]],
    const device bfloat* b0 [[buffer(4)]],
    device bfloat* logits [[buffer(5)]],
    device float* shgate [[buffer(6)]],
    const device uint* wg [[buffer(7)]],
    const device bfloat* gs [[buffer(8)]],
    const device bfloat* gb [[buffer(9)]],
    const device uint* wu [[buffer(10)]],
    const device bfloat* us [[buffer(11)]],
    const device bfloat* ub [[buffer(12)]],
    device bfloat* h [[buffer(13)]],
    constant ZincParams& params [[buffer(14)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint id = group.x * 2u + sg;
    const uint n = params.num_tokens;
    const device ushort4* x4 = reinterpret_cast<const device ushort4*>(x);
    if (id < 256u) {
        if (n <= 4u) {
            zn_rtr_expert_block<4u>(x4, router + id * 512u, logits, id, lane, 0u, n);
        } else {
            zn_rtr_expert_block<8u>(x4, router + id * 512u, logits, id, lane, 0u, n);
        }
    } else if (id == 512u) {
        if (n <= 4u) {
            zn_rtr_shgate_block<4u>(x4, w0, s0, b0, shgate, lane, 0u, n, true);
        } else {
            zn_rtr_shgate_block<8u>(x4, w0, s0, b0, shgate, lane, 0u, n, true);
        }
    } else if (id < 512u) {
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint row = (id - 256u) * 2u + r;
            const uint w = row * 512u, g = row * 16u;
            if (n == 1u) {
                q4_shared_dual<1u, true>(x, wg + w, gs + g, gb + g, wu + w, us + g, ub + g,
                                         h + row, 1u, 2048u, 512u, lane, false);
            } else if (n <= 4u) {
                q4_shared_dual<4u, true>(x, wg + w, gs + g, gb + g, wu + w, us + g, ub + g,
                                         h + row, n, 2048u, 512u, lane, false);
            } else {
                q4_shared_dual<8u, true>(x, wg + w, gs + g, gb + g, wu + w, us + g, ub + g,
                                         h + row, n, 2048u, 512u, lane, false);
            }
        }
    }
}

// Native Apple7 simdgroup_half8x8 fused router + shared expert gate/up/SwiGLU for T = 5..16:
//   - group.x in 0..7  : router logits [T_tile, 256] (8 TGs x BN=32, BM=8, BK=64)
//   - group.x in 8..39 : shared gate+up+SwiGLU [T_tile, 512] (32 TGs x BN=16, BM=8, BK=64, 1 acc/SG)
//   - group.x == 8     : also computes single-row shared_expert_gate [T_tile] (Q8 g64, sg 0) after epilogue
//   - group.y          : row tile of 8 tokens (gy = ceil(T / 8): 1 for T<=8, 2 for T=9..16)
// 5,760 B TG SRAM (5 TGs/core x 8 cores = 40 concurrent TGs), 40*gy TGs = 1 exact wave on M1!
kernel void qwen4_zinc_route_gu_mma(
    const device bfloat* x [[buffer(0)]],
    const device ushort4* router [[buffer(1)]],
    const device uint* w0 [[buffer(2)]],
    const device bfloat* s0 [[buffer(3)]],
    const device bfloat* b0 [[buffer(4)]],
    device bfloat* logits [[buffer(5)]],
    device float* shgate [[buffer(6)]],
    const device uint* wg [[buffer(7)]],
    const device bfloat* gs [[buffer(8)]],
    const device bfloat* gb [[buffer(9)]],
    const device uint* wu [[buffer(10)]],
    const device bfloat* us [[buffer(11)]],
    const device bfloat* ub [[buffer(12)]],
    device bfloat* h [[buffer(13)]],
    constant ZincParams& params [[buffer(14)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t_base = group.y * 8u;
    if (t_base >= params.num_tokens || group.x >= 40u) return;
    const uint n = min(8u, params.num_tokens - t_base);

    const device bfloat* x_tile = x + ulong(t_base) * Q4_HIDDEN_SIZE;
    device bfloat* logits_tile  = logits + ulong(t_base) * Q4_MOE_EXPERTS;
    device bfloat* h_tile       = h + ulong(t_base) * Q4_MOE_INTER;

    constexpr uint BK = 64u;
    constexpr uint BK_PAD = 72u;
    const uint tid = sg * 32u + lane;
    threadgroup half smem_h[40u * BK_PAD]; // 5,760 B (5.625 KiB -> 5 TGs/core)
    threadgroup half* Xs = smem_h;

    const uint xr = tid >> 4u;            // 0..7
    const uint xc = (tid & 15u) << 2u;    // 0, 4, .., 60

    if (group.x < 8u) {
        const uint col0 = group.x * 32u;
        threadgroup half* Ws = smem_h + 8u * BK_PAD; // [32][72]
        const uint wr = tid >> 2u;            // 0..31
        const uint wc = (tid & 3u) << 4u;     // 0, 16, 32, 48
        const device ushort4* wr_row = router + ulong(col0 + wr) * 512ul;

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0u; k < Q4_HIDDEN_SIZE; k += BK) {
            *reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc) =
                (xr < n) ? half4(clamp(q4_ld_bf16x4(x_tile + ulong(xr) * Q4_HIDDEN_SIZE + k + xc), -65504.0f, 65504.0f))
                         : half4(0.0h);
            const device ushort4* wsrc = wr_row + ((k + wc) >> 2u);
            threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wc);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                wdst[j] = half4(clamp(zn_u16x4_to_f4(wsrc[j]), -65504.0f, 65504.0f));
            }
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
            const uint idx = tid + p * 128u;
            const uint r = idx >> 5u;
            const uint c = idx & 31u;
            if (r < n) {
                logits_tile[ulong(r) * Q4_MOE_EXPERTS + col0 + c] = bfloat(stage[r * 32u + c]);
            }
        }
        return;
    }

    if (group.x >= 40u) return;

    // group.x in 8..39: shared expert gate + up + SwiGLU (BN = 16, 4 SGs = 2 gate + 2 up)
    const uint col0 = (group.x - 8u) * 16u;
    threadgroup half* Wgs = smem_h + 8u * BK_PAD;  // [16][72]
    threadgroup half* Wus = Wgs + 16u * BK_PAD;    // [16][72]

    const bool is_up = (tid >= 64u);
    const uint lt = tid & 63u;
    const uint wr = lt >> 2u;             // 0..15
    const uint wc = (lt & 3u) << 4u;      // 0, 16, 32, 48
    const uint gn = col0 + wr;
    const device uint* w_src = (is_up ? wu : wg) + ulong(gn) * 512ul;
    const device bfloat* s_src = (is_up ? us : gs) + ulong(gn) * 16ul;
    const device bfloat* b_src = (is_up ? ub : gb) + ulong(gn) * 16ul;
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>((is_up ? Wus : Wgs) + wr * BK_PAD + wc);

    threadgroup half* my_W = (sg < 2u) ? Wgs : Wus;
    const uint sg_col = (sg & 1u) * 8u;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0u; k < Q4_HIDDEN_SIZE; k += BK) {
        *reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc) =
            (xr < n) ? half4(clamp(q4_ld_bf16x4(x_tile + ulong(xr) * Q4_HIDDEN_SIZE + k + xc), -65504.0f, 65504.0f))
                     : half4(0.0h);
        const uint g_idx = k >> 7u;
        const float sc = float(s_src[g_idx]);
        const float bi = float(b_src[g_idx]);
        const device uint* wp = w_src + ((k + wc) >> 2u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            wdst[j] = half4(clamp(float4(bfloat4(fma(q4_q8_unpack_swar(wp[j]), sc, bi))), -65504.0f, 65504.0f));
        }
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
    threadgroup float* my_stage = (sg < 2u) ? stage_g : stage_u;
    simdgroup_store(acc, my_stage + sg_col, 16u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = tid >> 4u;
    const uint c = tid & 15u;
    if (r < n) {
        const uint off = r * 16u + c;
        h_tile[ulong(r) * Q4_MOE_INTER + col0 + c] =
            bfloat(float(q4_silu_bf16(bfloat(stage_g[off]))) * float(bfloat(stage_u[off])));
    }
    if (group.x == 8u && sg == 0u) {
        zn_rtr_shgate_block<8u>(reinterpret_cast<const device ushort4*>(x), w0, s0, b0, shgate, lane, t_base, n, true);
    }
}

// One group per pair selects experts. Each remaining group writes eight
// shared down features. Single-row Q8 uses the eight-value reduction.
kernel void qwen4_zinc_topk_down(
    const device bfloat* logits [[buffer(0)]],
    device uint* inds [[buffer(1)]],
    device float* scores [[buffer(2)]],
    device uint* masks [[buffer(3)]],
    const device bfloat* h [[buffer(4)]],
    const device uint* wd [[buffer(5)]],
    const device bfloat* ds [[buffer(6)]],
    const device bfloat* db [[buffer(7)]],
    device bfloat* y [[buffer(8)]],
    constant ZincParams& params [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint ids[2][8];
    threadgroup float weights[2][8];
    if (group.x < params.num_pairs) {
        zn_topk_pair(logits, inds, scores, masks, params, group.x, sg, lane, ids, weights);
        return;
    }
    const uint base = (group.x - params.num_pairs) * 8u + sg * 4u;
    const uint n = params.num_tokens;
    if (n == 1u || (params.flags & Q4_INDEPENDENT_ROWS)) {
        float4 v[4] = {};
        q4_q8_decode4<7u>(h, wd, ds, db, 512u, 128ul, 4ul, base, lane, n, v);
        if (lane == 0u) {
            #pragma unroll
            for (uint t = 0u; t < 4u; ++t)
                if (t < n) q4_st_bf16x4(y + t * 2048u + base, v[t]);
        }
    } else {
        #pragma unroll
        for (uint r = 0u; r < 4u; r += 2u) {
            const uint row = base + r;
            const uint w = row * 128u, g = row * 4u;
            q4_shared_dual<4u, false>(h, wd + w, ds + g, db + g,
                                      wd + w + 128u, ds + g + 4u, db + g + 4u,
                                      y + row, params.num_tokens, 512u, 2048u, lane, false);
        }
    }
}

// 3. Zero-SRAM Paired Q4 g64 Gate + Up + SwiGLU (4 rows/SG, 8 rows/TG, 4-way SWAR + coalesced bf16x4 stores)
// Dispatch: threadgroups = (1, 64, T * 8), threadsPerThreadgroup = (32, 2, 1)
kernel void qwen4_zinc_gu_pairs_affine(
    const device bfloat*   X          [[buffer(0)]],
    const device uint32_t* inds       [[buffer(1)]],
    const device uint32_t* pair_masks [[buffer(2)]],
    const device uint32_t* Wg         [[buffer(3)]],
    const device bfloat*   Sg         [[buffer(4)]],
    const device bfloat*   Bg         [[buffer(5)]],
    const device uint32_t* Wu         [[buffer(6)]],
    const device bfloat*   Su         [[buffer(7)]],
    const device bfloat*   Bu         [[buffer(8)]],
    device bfloat*         H          [[buffer(9)]],
    constant ZincParams&   params     [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const Q4Affine gate_meta{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(params.flags, Q4_UP)};
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    const uint row0 = tgpig.y * 8u + sg * 4u;
    const uint ts = tgpig.z;
    const uint tok = ts >> 3u;
    if (tok >= params.num_tokens || row0 >= M) {
        return;
    }

    const uint slot = ts & 7u;
    const uint pair = tok >> 1u;
    const bool paired = ((pair_masks[pair] >> slot) & 1u) != 0u;
    if (paired && ((tok & 1u) == 1u)) {
        return;
    }

    const uint exp_id = inds[ts];
    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    const ulong base_r0 = ulong(exp_id) * M + row0;

    if (paired) {
        float g0[4] = {}, u0[4] = {}, g1[4] = {}, u1[4] = {};
        const device bfloat* x0p = X + ulong(tok) * K + lane * 16u;
        const device bfloat* x1p = X + ulong(tok + 1u) * K + lane * 16u;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            float4 xt0[4], xt1[4];
            const float s0 = q4_q4_load16_swar(x0p + kb * 512u, xt0);
            const float s1 = q4_q4_load16_swar(x1p + kb * 512u, xt1);
            const uint w_off = kb * 32u + lane;
            const uint s_off = kb * 8u + (lane >> 2u);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const ulong br = base_r0 + ulong(r);
                const ulong wo = br * 128ul + w_off;
                const ulong so = br * GROUPS + s_off;
                q4_q4_dot16_x2_swar(Wg2[wo], xt0, s0, xt1, s1, gate_meta.load(so), g0[r], g1[r]);
                q4_q4_dot16_x2_swar(Wu2[wo], xt0, s0, xt1, s1, up_meta.load(so),   u0[r], u1[r]);
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            g0[r] = simd_sum(g0[r]); u0[r] = simd_sum(u0[r]);
            g1[r] = simd_sum(g1[r]); u1[r] = simd_sum(u1[r]);
        }
        if (lane == 0u) {
            const ulong ob0 = ulong(ts) * M + row0;
            const ulong ob1 = ulong(ts + 8u) * M + row0;
            *reinterpret_cast<device vec<bfloat, 4>*>(H + ob0) = vec<bfloat, 4>(
                zn_bf16_swiglu(g0[0], u0[0]), zn_bf16_swiglu(g0[1], u0[1]),
                zn_bf16_swiglu(g0[2], u0[2]), zn_bf16_swiglu(g0[3], u0[3]));
            *reinterpret_cast<device vec<bfloat, 4>*>(H + ob1) = vec<bfloat, 4>(
                zn_bf16_swiglu(g1[0], u1[0]), zn_bf16_swiglu(g1[1], u1[1]),
                zn_bf16_swiglu(g1[2], u1[2]), zn_bf16_swiglu(g1[3], u1[3]));
        }
    } else {
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        const device bfloat* xp = X + ulong(tok) * K + lane * 16u;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            float4 xt[4];
            const float sx = q4_q4_load16_swar(xp + kb * 512u, xt);
            const uint w_off = kb * 32u + lane;
            const uint s_off = kb * 8u + (lane >> 2u);
            const ulong wo0 = (base_r0 + 0ul) * 128ul + w_off, so0 = (base_r0 + 0ul) * GROUPS + s_off;
            const ulong wo1 = (base_r0 + 1ul) * 128ul + w_off, so1 = (base_r0 + 1ul) * GROUPS + s_off;
            const ulong wo2 = (base_r0 + 2ul) * 128ul + w_off, so2 = (base_r0 + 2ul) * GROUPS + s_off;
            const ulong wo3 = (base_r0 + 3ul) * 128ul + w_off, so3 = (base_r0 + 3ul) * GROUPS + s_off;
            q4_q4_dot16_4way_swar(
                Wg2[wo0], Wg2[wo1], Wg2[wo2], Wg2[wo3], xt,
                gate_meta.load(so0), gate_meta.load(so1), gate_meta.load(so2), gate_meta.load(so3),
                sx, g0, g1, g2, g3);
            q4_q4_dot16_4way_swar(
                Wu2[wo0], Wu2[wo1], Wu2[wo2], Wu2[wo3], xt,
                up_meta.load(so0), up_meta.load(so1), up_meta.load(so2), up_meta.load(so3),
                sx, u0, u1, u2, u3);
        }
        g0 = simd_sum(g0); g1 = simd_sum(g1); g2 = simd_sum(g2); g3 = simd_sum(g3);
        u0 = simd_sum(u0); u1 = simd_sum(u1); u2 = simd_sum(u2); u3 = simd_sum(u3);
        if (lane == 0u) {
            *reinterpret_cast<device vec<bfloat, 4>*>(H + ulong(ts) * M + row0) = vec<bfloat, 4>(
                zn_bf16_swiglu(g0, u0), zn_bf16_swiglu(g1, u1),
                zn_bf16_swiglu(g2, u2), zn_bf16_swiglu(g3, u3));
        }
    }
}

// 4. Paired Q4 g64 Down + 8-Expert Weighted Sum + Optional Shared Expert Add
// Dispatch: threadgroups = (128, 1, P) where P = (T + 1) / 2, threadsPerThreadgroup = (32, 8, 1)
kernel void qwen4_zinc_v3_down_pairs(
    const device bfloat*   H          [[buffer(0)]],
    const device uint32_t* inds       [[buffer(1)]],
    const device float*    scores     [[buffer(2)]],
    const device uint32_t* pair_masks [[buffer(3)]],
    const device uint32_t* Wd         [[buffer(4)]],
    const device bfloat*   Sd         [[buffer(5)]],
    const device bfloat*   Bd         [[buffer(6)]],
    const device bfloat*   shared_y   [[buffer(7)]],
    const device float*    shgate     [[buffer(8)]],
    device bfloat*         Y          [[buffer(9)]],
    constant ZincParams&   params     [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  slot  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    constexpr uint K = Q4_MOE_INTER;
    constexpr uint N = Q4_HIDDEN_SIZE;
    constexpr uint GROUPS = 8u;
    constexpr uint RPS = 16u;

    const uint T = params.num_tokens;
    const uint row0 = tgpig.x * RPS;
    const uint pair = tgpig.z;
    const uint t0 = pair * 2u;
    if (t0 >= T || row0 >= N) {
        return;
    }

    const bool has_pair = (t0 + 1u) < T;
    const uint g = lane >> 2u;
    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);

    threadgroup float part[2][8][RPS + 1u];

    float4 xt0[4];
    const float sx0 = q4_q4_load16_swar(H + ulong(t0 * 8u + slot) * K + lane * 16u, xt0);
    const uint e0 = inds[t0 * 8u + slot];
    const float sc0 = scores[t0 * 8u + slot];

    if (!has_pair) {
        const ulong base0 = ulong(e0) * N + row0;
        for (uint r = 0u; r < RPS; r += 4u) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            q4_q4_dot16_4way_swar(
                Wd2[(base0 + r + 0u) * 32ul + lane], Wd2[(base0 + r + 1u) * 32ul + lane],
                Wd2[(base0 + r + 2u) * 32ul + lane], Wd2[(base0 + r + 3u) * 32ul + lane],
                xt0,
                down_meta.load((base0 + r + 0u) * GROUPS + g), down_meta.load((base0 + r + 1u) * GROUPS + g),
                down_meta.load((base0 + r + 2u) * GROUPS + g), down_meta.load((base0 + r + 3u) * GROUPS + g),
                sx0, d0, d1, d2, d3);
            d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
            if (lane == 0u) {
                part[0][slot][r + 0u] = float(bfloat(d0)) * sc0;
                part[0][slot][r + 1u] = float(bfloat(d1)) * sc0;
                part[0][slot][r + 2u] = float(bfloat(d2)) * sc0;
                part[0][slot][r + 3u] = float(bfloat(d3)) * sc0;
            }
        }
    } else {
        float4 xt1[4];
        const float sx1 = q4_q4_load16_swar(H + ulong((t0 + 1u) * 8u + slot) * K + lane * 16u, xt1);
        const uint e1 = inds[(t0 + 1u) * 8u + slot];
        const float sc1 = scores[(t0 + 1u) * 8u + slot];
        const uint mask = pair_masks[pair];
        const uint dst = (params.flags & Q4_INDEPENDENT_ROWS) ? (mask >> (8u + 3u * slot)) & 7u : slot;
        const ulong base0 = ulong(e0) * N + row0;
        if ((mask >> slot) & 1u) {
            for (uint r = 0u; r < RPS; r += 4u) {
                const uint2 w0 = Wd2[(base0 + r + 0u) * 32ul + lane];
                const uint2 w1 = Wd2[(base0 + r + 1u) * 32ul + lane];
                const uint2 w2 = Wd2[(base0 + r + 2u) * 32ul + lane];
                const uint2 w3 = Wd2[(base0 + r + 3u) * 32ul + lane];
                float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, a2 = 0.0f, b2 = 0.0f, a3 = 0.0f, b3 = 0.0f;
                q4_q4_dot16_x2_swar(w0, xt0, sx0, xt1, sx1, down_meta.load((base0 + r + 0u) * GROUPS + g), a0, b0);
                q4_q4_dot16_x2_swar(w1, xt0, sx0, xt1, sx1, down_meta.load((base0 + r + 1u) * GROUPS + g), a1, b1);
                q4_q4_dot16_x2_swar(w2, xt0, sx0, xt1, sx1, down_meta.load((base0 + r + 2u) * GROUPS + g), a2, b2);
                q4_q4_dot16_x2_swar(w3, xt0, sx0, xt1, sx1, down_meta.load((base0 + r + 3u) * GROUPS + g), a3, b3);
                a0 = simd_sum(a0); b0 = simd_sum(b0); a1 = simd_sum(a1); b1 = simd_sum(b1);
                a2 = simd_sum(a2); b2 = simd_sum(b2); a3 = simd_sum(a3); b3 = simd_sum(b3);
                if (lane == 0u) {
                    part[0][slot][r + 0u] = float(bfloat(a0)) * sc0; part[1][dst][r + 0u] = float(bfloat(b0)) * sc1;
                    part[0][slot][r + 1u] = float(bfloat(a1)) * sc0; part[1][dst][r + 1u] = float(bfloat(b1)) * sc1;
                    part[0][slot][r + 2u] = float(bfloat(a2)) * sc0; part[1][dst][r + 2u] = float(bfloat(b2)) * sc1;
                    part[0][slot][r + 3u] = float(bfloat(a3)) * sc0; part[1][dst][r + 3u] = float(bfloat(b3)) * sc1;
                }
            }
        } else {
            const ulong base1 = ulong(e1) * N + row0;
            for (uint r = 0u; r < RPS; r += 4u) {
                float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
                float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
                q4_q4_dot16_4way_swar(
                    Wd2[(base0 + r + 0u) * 32ul + lane], Wd2[(base0 + r + 1u) * 32ul + lane],
                    Wd2[(base0 + r + 2u) * 32ul + lane], Wd2[(base0 + r + 3u) * 32ul + lane],
                    xt0,
                    down_meta.load((base0 + r + 0u) * GROUPS + g), down_meta.load((base0 + r + 1u) * GROUPS + g),
                    down_meta.load((base0 + r + 2u) * GROUPS + g), down_meta.load((base0 + r + 3u) * GROUPS + g),
                    sx0, d00, d01, d02, d03);
                q4_q4_dot16_4way_swar(
                    Wd2[(base1 + r + 0u) * 32ul + lane], Wd2[(base1 + r + 1u) * 32ul + lane],
                    Wd2[(base1 + r + 2u) * 32ul + lane], Wd2[(base1 + r + 3u) * 32ul + lane],
                    xt1,
                    down_meta.load((base1 + r + 0u) * GROUPS + g), down_meta.load((base1 + r + 1u) * GROUPS + g),
                    down_meta.load((base1 + r + 2u) * GROUPS + g), down_meta.load((base1 + r + 3u) * GROUPS + g),
                    sx1, d10, d11, d12, d13);
                d00 = simd_sum(d00); d01 = simd_sum(d01); d02 = simd_sum(d02); d03 = simd_sum(d03);
                d10 = simd_sum(d10); d11 = simd_sum(d11); d12 = simd_sum(d12); d13 = simd_sum(d13);
                if (lane == 0u) {
                    part[0][slot][r + 0u] = float(bfloat(d00)) * sc0; part[1][dst][r + 0u] = float(bfloat(d10)) * sc1;
                    part[0][slot][r + 1u] = float(bfloat(d01)) * sc0; part[1][dst][r + 1u] = float(bfloat(d11)) * sc1;
                    part[0][slot][r + 2u] = float(bfloat(d02)) * sc0; part[1][dst][r + 2u] = float(bfloat(d12)) * sc1;
                    part[0][slot][r + 3u] = float(bfloat(d03)) * sc0; part[1][dst][r + 3u] = float(bfloat(d13)) * sc1;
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
            if ((params.flags & ZN_FLAG_SHARED_PREGATED) != 0u) {
                tot += float(shared_y[y_idx]);
            } else {
                tot = fma(shgate[tok], float(shared_y[y_idx]), tot);
            }
        }
        Y[y_idx] = bfloat(tot);
    }
}

// ============================================================================
// PART 2: Prefill MoE Kernels (T > 16, up to T = 512+, ZERO MLX)
// ============================================================================

// 5. Tiled simdgroup_float8x8 BF16 Router [T, 2048] @ [256, 2048]^T + shgate [T]
// Dispatch: threadgroups = (9, (T + 31) / 32, 1), threadsPerThreadgroup = (32, 4, 1)
//           (or threadgroups = (8, (T + 31) / 32, 1) when ZN_FLAG_SKIP_SHGATE is set)
// Buffer bindings 0..7 match qwen4_zinc_v3_rtr_multi 1:1.
#pragma clang fp contract(off)
kernel void qwen4_moe_prefill_router_bf16(
    const device bfloat*   X          [[buffer(0)]],
    const device bfloat*   W_router   [[buffer(1)]],
    const device uint32_t* W_shgate   [[buffer(2)]],
    const device bfloat*   W_shgate_s [[buffer(3)]],
    const device bfloat*   W_shgate_b [[buffer(4)]],
    device bfloat*         logits     [[buffer(5)]],
    device float*          out_shgate [[buffer(6)]],
    constant ZincParams&   params     [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint T = params.num_tokens;
    const uint t_base = tgpig.y * 32u;
    if (t_base >= T) {
        return;
    }

    const device ushort4* X4 = reinterpret_cast<const device ushort4*>(X);

    // Column block 8 computes shared_expert_gate for tokens [t_base .. min(T, t_base + 32)).
    if (tgpig.x == 8u) {
        if ((params.flags & ZN_FLAG_SKIP_SHGATE) != 0u) {
            return;
        }
        const uint tok0 = t_base + sg * 8u;
        if (tok0 >= T) {
            return;
        }
        const uint n_tok = min(8u, T - tok0);
        const bool is_q8 = (params.flags & ZN_FLAG_SHGATE_Q8) != 0u;
        zn_rtr_shgate_block<8u>(X4, W_shgate, W_shgate_s, W_shgate_b, out_shgate, lane, tok0, n_tok, is_q8);
        return;
    }

    if (tgpig.x > 8u) {
        return;
    }

    // Column blocks 0..7 compute 32x32 tiles of logits[t_base..+32, n_base..+32] via native Apple7 simdgroup_half8x8.
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint H_STRIDE = 40u; // 32 + 8 halfs padding (16B aligned, bank-conflict free)
    constexpr uint F_STRIDE = 36u; // 32 + 4 floats padding for FP32 output staging

    const uint n_base = tgpig.x * BN;
    const uint tid = sg * 32u + lane;
    const uint sg_m = sg >> 1u; // 0 or 1 (owns 16 rows)
    const uint sg_n = sg & 1u;  // 0 or 1 (owns 16 cols)
    const device ushort4* Wr4 = reinterpret_cast<const device ushort4*>(W_router);

    // 5,120 B TG SRAM (vs 9,216 B float -> 6 TGs/core + 2x Apple7 MMA rate; >= 4,608 B float stage).
    threadgroup half smem_h[2u * BM * H_STRIDE];
    threadgroup half* As = smem_h;
    threadgroup half* Bs = smem_h + BM * H_STRIDE;

    // Match the M1 split-K reduction without storing partial tiles in device memory.
    // Rounding a single 2048-wide dot can change an expert's softmax weight.
    const uint segment = T <= 32u ? 128u : T <= 96u ? 256u :
                         T <= 160u ? 512u : T <= 1024u ? 1024u : 2048u;
    simdgroup_float8x8 C[2][2], total[2][2];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            total[mi][ni] = C[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint kb = 0u; kb < Q4_HIDDEN_SIZE; kb += BK) {
        const uint k4_base = kb >> 2u;
        // 128 threads load 32x32 BF16 = 256 ushort4 (2 per thread) for both X and W_router.
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint idx = tid + p * 128u;
            const uint row = idx >> 3u;     // 0..31
            const uint col4 = idx & 7u;     // 0..7
            const uint col = col4 << 2u;    // 0, 4, ..., 28

            half4 xv = half4(0.0h);
            if (t_base + row < T) {
                xv = half4(clamp(zn_u16x4_to_f4(X4[ulong(t_base + row) * 512ul + k4_base + col4]), -65504.0f, 65504.0f));
            }
            *reinterpret_cast<threadgroup half4*>(As + row * H_STRIDE + col) = xv;

            const half4 wv = half4(clamp(zn_u16x4_to_f4(Wr4[ulong(n_base + row) * 512ul + k4_base + col4]), -65504.0f, 65504.0f));
            *reinterpret_cast<threadgroup half4*>(Bs + row * H_STRIDE + col) = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, As + (sg_m * 16u + 0u) * H_STRIDE + kk, H_STRIDE, ulong2(0ul, 0ul), false);
            simdgroup_load(A1, As + (sg_m * 16u + 8u) * H_STRIDE + kk, H_STRIDE, ulong2(0ul, 0ul), false);
            // Bs stores W_router[n, k]; transpose=true loads W_router^T[k, n].
            simdgroup_load(B0, Bs + (sg_n * 16u + 0u) * H_STRIDE + kk, H_STRIDE, ulong2(0ul, 0ul), true);
            simdgroup_load(B1, Bs + (sg_n * 16u + 8u) * H_STRIDE + kk, H_STRIDE, ulong2(0ul, 0ul), true);

            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
        }
        if (((kb + BK) & (segment - 1u)) == 0u) {
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    total[i][j].thread_elements() += C[i][j].thread_elements();
                    C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse smem_h (5,120 B) as a 32x36 FP32 output staging tile (4,608 B) for bounds-checked BF16 writes.
    threadgroup float* stage = reinterpret_cast<threadgroup float*>(smem_h);
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            simdgroup_store(total[mi][ni], stage + (sg_m * 16u + mi * 8u) * F_STRIDE + sg_n * 16u + ni * 8u, F_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads store 32x32 = 256 bf16x4 (2 vec4 stores per thread).
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint idx = tid + p * 128u;
        const uint row = idx >> 3u;
        const uint col = (idx & 7u) << 2u;
        if (t_base + row < T) {
            const float4 ov = *reinterpret_cast<const threadgroup float4*>(stage + row * F_STRIDE + col);
            q4_st_bf16x4(logits + ulong(t_base + row) * Q4_MOE_EXPERTS + n_base + col, ov);
        }
    }
}

// 6. Exact BF16 Softmax + Top-8 for Arbitrary T (1 TG = 1 simdgroup per token)
// Dispatch: threadgroups = (T, 1, 1), threadsPerThreadgroup = (32, 1, 1)
kernel void qwen4_moe_prefill_topk(
    const device bfloat* logits     [[buffer(0)]],
    device uint32_t*     out_inds   [[buffer(1)]],
    device float*        out_scores [[buffer(2)]],
    constant ZincParams& params     [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint tok = tgpig.x;
    if (tok >= params.num_tokens) {
        return;
    }

    uint sel_i[8];
    float sel_p[8];
    zn_exact_topk8(logits + ulong(tok) * Q4_MOE_EXPERTS, lane, sel_i, sel_p);

    if (lane == 0u) {
        // The last eight entries of MLX argpartition run in ascending score order.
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

// 7. Direct Zero-SRAM Q4 g64 Gate + Up + SwiGLU for Arbitrary T
// Dispatch: threadgroups = (128, T * 8, 1), threadsPerThreadgroup = (32, 2, 1)
kernel void qwen4_moe_prefill_gu_q4(
    const device bfloat*   X      [[buffer(0)]],
    const device uint32_t* inds   [[buffer(1)]],
    const device uint32_t* Wg     [[buffer(2)]],
    const device bfloat*   Sg     [[buffer(3)]],
    const device bfloat*   Bg     [[buffer(4)]],
    const device uint32_t* Wu     [[buffer(5)]],
    const device bfloat*   Su     [[buffer(6)]],
    const device bfloat*   Bu     [[buffer(7)]],
    device bfloat*         H      [[buffer(8)]],
    constant ZincParams&   params [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const Q4Affine gate_meta{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(params.flags, Q4_UP)};
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    const uint row0 = tgpig.x * 4u + sg * 2u;
    const uint ts = tgpig.y;
    const uint tok = ts >> 3u;
    if (tok >= params.num_tokens || row0 >= M) {
        return;
    }

    const uint exp_id = inds[ts];
    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    const ulong base_r0 = ulong(exp_id) * M + row0;
    const ulong base_r1 = base_r0 + 1ul;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    const device bfloat* xp = X + ulong(tok) * K + lane * 16u;
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        float xt[16];
        const float sx = q4_q4_load16(xp + kb * 512u, xt);
        const uint w_off = kb * 32u + lane;
        const uint s_off = kb * 8u + (lane >> 2u);
        const ulong wo0 = base_r0 * 128ul + w_off;
        const ulong so0 = base_r0 * GROUPS + s_off;
        const ulong wo1 = base_r1 * 128ul + w_off;
        const ulong so1 = base_r1 * GROUPS + s_off;
        g0 += zn_prefill_dot16(Wg2[wo0], xt, gate_meta.load(so0), sx);
        u0 += zn_prefill_dot16(Wu2[wo0], xt, up_meta.load(so0), sx);
        g1 += zn_prefill_dot16(Wg2[wo1], xt, gate_meta.load(so1), sx);
        u1 += zn_prefill_dot16(Wu2[wo1], xt, up_meta.load(so1), sx);
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0u) {
        const ulong ob = ulong(ts) * M + row0;
        H[ob]      = zn_prefill_swiglu(g0, u0);
        H[ob + 1u] = zn_prefill_swiglu(g1, u1);
    }
}

// 8. Direct Q4 g64 Down + 8-Expert Weighted Sum + Optional Shared Expert Add (Zero Intermediate)
// Dispatch: threadgroups = (128, T, 1), threadsPerThreadgroup = (32, 8, 1)
// Set ZN_FLAG_ADD_SHARED = 0 during GPU||ANE prefill overlap, then run qwen4_moe_add_shared_bf16 after ane_wait.
kernel void qwen4_moe_prefill_down_q4(
    const device bfloat*   H        [[buffer(0)]],
    const device uint32_t* inds     [[buffer(1)]],
    const device float*    scores   [[buffer(2)]],
    const device uint32_t* Wd       [[buffer(3)]],
    const device bfloat*   Sd       [[buffer(4)]],
    const device bfloat*   Bd       [[buffer(5)]],
    const device bfloat*   shared_y [[buffer(6)]],
    const device float*    shgate   [[buffer(7)]],
    device bfloat*         Y        [[buffer(8)]],
    constant ZincParams&   params   [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  slot  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    constexpr uint K = Q4_MOE_INTER;
    constexpr uint N = Q4_HIDDEN_SIZE;
    constexpr uint GROUPS = 8u;
    constexpr uint RPS = 16u;

    const uint row0 = tgpig.x * RPS;
    const uint tok = tgpig.y;
    if (tok >= params.num_tokens || row0 >= N) {
        return;
    }

    const uint g = lane >> 2u;
    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);
    threadgroup float part[8][RPS];

    float xt[16];
    const uint ts = tok * 8u + slot;
    const float sx = q4_q4_load16(H + ulong(ts) * K + lane * 16u, xt);
    const uint exp_id = inds[ts];
    const float sc = scores[ts];

    for (uint r = 0u; r < RPS; ++r) {
        const ulong ri = ulong(exp_id) * N + (row0 + r);
        const ulong so = ri * GROUPS + g;
        const float d = simd_sum(zn_prefill_dot16(Wd2[ri * 32ul + lane], xt, down_meta.load(so), sx));
        if (lane == 0u) {
            part[slot][r] = float(bfloat(d)) * sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slot == 0u && lane < RPS) {
        bfloat routed = bfloat(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) routed = bfloat(float(routed) + float(bfloat(part[j][lane])));
        float tot = float(routed);
        const ulong y_idx = ulong(tok) * N + row0 + lane;
        if ((params.flags & ZN_FLAG_ADD_SHARED) != 0u) {
            if ((params.flags & ZN_FLAG_SHARED_PREGATED) != 0u) {
                tot += float(shared_y[y_idx]);
            } else {
                tot += float(bfloat(shgate[tok] * float(shared_y[y_idx])));
            }
        }
        Y[y_idx] = bfloat(tot);
    }
}

// 9. Post-ane_wait Shared Expert Add (in-place safe: Y_out may alias Y_routed)
// Dispatch: threadgroups = (2, T, 1), threadsPerThreadgroup = (256, 1, 1)
// flags & ZN_FLAG_SHARED_PREGATED ? (Y_routed + shared_y) : fma(shgate[tok], shared_y, Y_routed)
kernel void qwen4_moe_add_shared_bf16(
    const device bfloat* Y_routed [[buffer(0)]],
    const device bfloat* shared_y [[buffer(1)]],
    const device float*  shgate   [[buffer(2)]],
    device bfloat*       Y_out    [[buffer(3)]],
    constant ZincParams& params   [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    const uint tok = tgpig.y;
    const uint col4 = tgpig.x * 256u + tid;
    if (tok >= params.num_tokens || col4 >= 512u) {
        return;
    }

    const ulong off = ulong(tok) * Q4_HIDDEN_SIZE + ulong(col4) * 4ul;
    const float4 yr = q4_ld_bf16x4(Y_routed + off);
    const float4 sy = q4_ld_bf16x4(shared_y + off);

    float4 out;
    if ((params.flags & ZN_FLAG_SHARED_PREGATED) != 0u) {
        out = yr + sy;
    } else {
        out = fma(shgate[tok], sy, yr);
    }
    q4_st_bf16x4(Y_out + off, out);
}

// ============================================================================
// PART 3: Expert-grouped prefill MoE (T >= 33)
//   Reads each active expert's Q4 weights ONCE from DRAM across all tokens
//   routed to that expert (up to 8x DRAM bandwidth reduction at T = 256).
//   MLX chooses QMV or MMA by the total route count across the batch.
// ============================================================================

// 10. Single-TG 256-Expert Bucket Grouping (Histogram + Prefix Sum + Scatter)
// Dispatch: threadgroups = (1, 1, 1), threadsPerThreadgroup = (256, 1, 1)
// Scratch: exp_offsets[257] u32, sorted_ts[T * 8] u32.
kernel void qwen4_moe_prefill_group_experts(
    const device uint32_t* inds        [[buffer(0)]],
    device uint32_t*       exp_offsets [[buffer(1)]],
    device uint32_t*       sorted_ts   [[buffer(2)]],
    constant ZincParams&   params      [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[Q4_MOE_EXPERTS];
    threadgroup atomic_uint cursors[Q4_MOE_EXPERTS];
    threadgroup uint sg_totals[8];
    threadgroup uint sg_offsets[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_ts = params.num_tokens * Q4_MOE_TOPK;
    for (uint ts = tid; ts < total_ts; ts += 256u) {
        const uint e = inds[ts];
        if (e < Q4_MOE_EXPERTS) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint intra_excl = simd_prefix_exclusive_sum(c);
    if (lane == 31u) {
        sg_totals[sg] = intra_excl + c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint st = (lane < 8u) ? sg_totals[lane] : 0u;
        const uint sp = simd_prefix_exclusive_sum(st);
        if (lane < 8u) {
            sg_offsets[lane] = sp;
        }
        if (lane == 7u) {
            exp_offsets[Q4_MOE_EXPERTS] = sp + st;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_off = sg_offsets[sg] + intra_excl;
    exp_offsets[tid] = base_off;
    atomic_store_explicit(&cursors[tid], base_off, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ts = tid; ts < total_ts; ts += 256u) {
        const uint e = inds[ts];
        if (e < Q4_MOE_EXPERTS) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_ts[pos] = ts;
        }
    }
}

// 11. Expert-Grouped Q4 g64 Gate + Up + SwiGLU
// Dispatch: (64, 256, 1) for QMV or (8, 256, 1) for MMA, with (32, 8, 1) threads.
kernel void qwen4_moe_prefill_gu_grouped_q4(
    const device bfloat*   X           [[buffer(0)]],
    const device uint32_t* exp_offsets [[buffer(1)]],
    const device uint32_t* sorted_ts   [[buffer(2)]],
    const device uint32_t* Wg          [[buffer(3)]],
    const device bfloat*   Sg          [[buffer(4)]],
    const device bfloat*   Bg          [[buffer(5)]],
    const device uint32_t* Wu          [[buffer(6)]],
    const device bfloat*   Su          [[buffer(7)]],
    const device bfloat*   Bu          [[buffer(8)]],
    device bfloat*         H           [[buffer(9)]],
    constant ZincParams&   params      [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const Q4Affine gate_meta{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(params.flags, Q4_UP)};
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;
    constexpr uint BM = 32u;
    constexpr uint BN_HALF = 64u;

    const uint exp_id = tgpig.y;
    if (exp_id >= Q4_MOE_EXPERTS || params.num_tokens == 0u) {
        return;
    }

    const uint start = exp_offsets[exp_id];
    const uint end = exp_offsets[exp_id + 1u];
    if (start >= end) {
        return;
    }
    // 8 super-TGs per expert (tgpig.x in 0..7), each owning
    // 64 rows Wg + 64 rows Wu = 128 weight rows. Total TG mem = 12.5 KiB -> 2 TGs/core on Apple7!
    if (tgpig.x >= 8u) {
        return;
    }

    threadgroup ZnGroupedSmem smem;

    const uint row_base = tgpig.x * BN_HALF; // 0, 64, ..., 448
    const uint tid = sg * 32u + lane;
    const uint wr = tid >> 1u;               // 0..127 (0..63 = Wg, 64..127 = Wu)
    const uint w_half = tid & 1u;            // 0 or 1 -> cols 0..15 or 16..31
    const bool is_up = (wr >= BN_HALF);
    const ulong w_row_idx = ulong(exp_id) * M + row_base + (wr & (BN_HALF - 1u));
    const device uint2*  w2_ptr = reinterpret_cast<const device uint2*>(is_up ? Wu : Wg) + w_row_idx * 128ul + w_half;
    const Q4Affine row_meta = is_up ? up_meta : gate_meta;

    for (uint pos = start; pos < end; pos += BM) {
        const uint cnt_tile = min(BM, end - pos);
        const uint n_m8 = (cnt_tile + 7u) >> 3u;
        if (n_m8 == 1u) {
            zn_grouped_mma_tile<1u, 64u, true>(smem, X, sorted_ts, w2_ptr, row_meta, w_row_idx * GROUPS, H, pos, cnt_tile, row_base, sg, tid);
        } else if (n_m8 == 2u) {
            zn_grouped_mma_tile<2u, 64u, true>(smem, X, sorted_ts, w2_ptr, row_meta, w_row_idx * GROUPS, H, pos, cnt_tile, row_base, sg, tid);
        } else if (n_m8 == 3u) {
            zn_grouped_mma_tile<3u, 64u, true>(smem, X, sorted_ts, w2_ptr, row_meta, w_row_idx * GROUPS, H, pos, cnt_tile, row_base, sg, tid);
        } else {
            zn_grouped_mma_tile<4u, 64u, true>(smem, X, sorted_ts, w2_ptr, row_meta, w_row_idx * GROUPS, H, pos, cnt_tile, row_base, sg, tid);
        }
        if (pos + BM < end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 12. Expert-Grouped Q4 g64 Down Projection -> D_part[T, 8, 2048]
// Dispatch: (64, 256, 1) for QMV or (16, 256, 1) for MMA, with (32, 8, 1) threads.
kernel void qwen4_moe_prefill_down_grouped_q4(
    const device bfloat*   H           [[buffer(0)]],
    const device uint32_t* exp_offsets [[buffer(1)]],
    const device uint32_t* sorted_ts   [[buffer(2)]],
    const device uint32_t* Wd          [[buffer(3)]],
    const device bfloat*   Sd          [[buffer(4)]],
    const device bfloat*   Bd          [[buffer(5)]],
    device bfloat*         D_part      [[buffer(6)]],
    constant ZincParams&   params      [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    constexpr uint K = Q4_MOE_INTER;
    constexpr uint N = Q4_HIDDEN_SIZE;
    constexpr uint GROUPS = 8u;
    constexpr uint RPS_SG = 4u;
    constexpr uint BM = 32u;
    constexpr uint BN = 128u;

    const uint exp_id = tgpig.y;
    if (exp_id >= Q4_MOE_EXPERTS || params.num_tokens == 0u) {
        return;
    }

    const uint start = exp_offsets[exp_id];
    const uint end = exp_offsets[exp_id + 1u];
    if (start >= end) {
        return;
    }
    // 16 super-TGs per expert (tgpig.x in 0..15), each owning
    // 128 output rows! Total TG mem = 12.5 KiB -> 2 TGs/core on Apple7, zero Split-K!
    if (tgpig.x >= 16u) {
        return;
    }

    threadgroup ZnGroupedSmem smem;

    const uint row_base = tgpig.x * BN; // 0, 128, ..., 1920
    const uint tid = sg * 32u + lane;
    const uint wr = tid >> 1u;          // 0..127
    const uint w_half = tid & 1u;       // 0 or 1 -> cols 0..15 or 16..31
    const ulong w_row_idx = ulong(exp_id) * N + row_base + wr;
    const device uint2*  w2_ptr = reinterpret_cast<const device uint2*>(Wd) + w_row_idx * 32ul + w_half;

    for (uint pos = start; pos < end; pos += BM) {
        const uint cnt_tile = min(BM, end - pos);
        const uint n_m8 = (cnt_tile + 7u) >> 3u;
        if (n_m8 == 1u) {
            zn_grouped_mma_tile<1u, 16u, false>(smem, H, sorted_ts, w2_ptr, down_meta, w_row_idx * GROUPS, D_part, pos, cnt_tile, row_base, sg, tid);
        } else if (n_m8 == 2u) {
            zn_grouped_mma_tile<2u, 16u, false>(smem, H, sorted_ts, w2_ptr, down_meta, w_row_idx * GROUPS, D_part, pos, cnt_tile, row_base, sg, tid);
        } else if (n_m8 == 3u) {
            zn_grouped_mma_tile<3u, 16u, false>(smem, H, sorted_ts, w2_ptr, down_meta, w_row_idx * GROUPS, D_part, pos, cnt_tile, row_base, sg, tid);
        } else {
            zn_grouped_mma_tile<4u, 16u, false>(smem, H, sorted_ts, w2_ptr, down_meta, w_row_idx * GROUPS, D_part, pos, cnt_tile, row_base, sg, tid);
        }
        if (pos + BM < end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 13. Vectorized 8-Expert Weighted Sum + Optional Shared Expert Add (for Expert-Grouped Prefill)
// Dispatch: threadgroups = (2, T, 1), threadsPerThreadgroup = (256, 1, 1)
// Match MLX prefill with a BF16 product and sequential BF16 addition per route.
kernel void qwen4_moe_prefill_reduce_bf16(
    const device bfloat* D_part   [[buffer(0)]],
    const device float*  scores   [[buffer(1)]],
    const device bfloat* shared_y [[buffer(2)]],
    const device float*  shgate   [[buffer(3)]],
    device bfloat*       Y        [[buffer(4)]],
    constant ZincParams& params   [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    const uint tok = tgpig.y;
    const uint col4 = tgpig.x * 256u + tid;
    if (tok >= params.num_tokens || col4 >= 512u) {
        return;
    }

    const ulong col_off = ulong(col4) * 4ul;
    const ulong base_ts = ulong(tok) * 8ul;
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
        if ((params.flags & ZN_FLAG_SHARED_PREGATED) != 0u) {
            tot += sy;
        } else {
            tot += float4(bfloat4(shgate[tok] * sy));
        }
    }
    q4_st_bf16x4(Y + y_off, tot);
}

// ============================================================================
// PART 4: Zero-SRAM 3-Tier LPT Active-Expert Indirect-Dispatch MoE QMV (33 <= T < 128)
//   Exact zn_prefill_dot16 / q4_q4_load16 arithmetic (0-ULP to MLX prefill),
//   single-pass cnt<=8 GU, 1 indirect GU dispatch, 2-token unrolled Down.
// ============================================================================

#pragma clang fp contract(off)

// 14. Single-TG 256-Expert Histogram + Prefix Sum + Scatter + 3-Tier LPT Active Compaction
// Dispatch: threadgroups = (1, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void qwen4_moe_prefill_group_active(
    const device uint32_t* inds           [[buffer(0)]],
    device uint32_t*       exp_offsets    [[buffer(1)]],
    device uint32_t*       sorted_ts      [[buffer(2)]],
    device uint32_t*       active_experts [[buffer(3)]],
    device uint32_t*       indirect_args  [[buffer(4)]],
    constant ZincParams&   params         [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[Q4_MOE_EXPERTS];
    threadgroup atomic_uint cursors[Q4_MOE_EXPERTS];
    threadgroup uint sg_totals[8], sg_offsets[8];
    threadgroup uint sg_h_tot[8], sg_h_off[8];
    threadgroup uint sg_m_tot[8], sg_m_off[8];
    threadgroup uint sg_l_tot[8], sg_l_off[8];
    threadgroup uint tot_h, tot_hm;

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_ts = params.num_tokens * Q4_MOE_TOPK;
    for (uint ts = tid; ts < total_ts; ts += 256u) {
        const uint e = inds[ts];
        if (e < Q4_MOE_EXPERTS) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint intra_excl = simd_prefix_exclusive_sum(c);
    const uint is_h = (c >= 4u) ? 1u : 0u;
    const uint is_m = (c == 2u || c == 3u) ? 1u : 0u;
    const uint is_l = (c == 1u) ? 1u : 0u;
    const uint h_excl = simd_prefix_exclusive_sum(is_h);
    const uint m_excl = simd_prefix_exclusive_sum(is_m);
    const uint l_excl = simd_prefix_exclusive_sum(is_l);
    if (lane == 31u) {
        sg_totals[sg] = intra_excl + c;
        sg_h_tot[sg] = h_excl + is_h;
        sg_m_tot[sg] = m_excl + is_m;
        sg_l_tot[sg] = l_excl + is_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint st = (lane < 8u) ? sg_totals[lane] : 0u;
        const uint sp = simd_prefix_exclusive_sum(st);
        const uint ht = (lane < 8u) ? sg_h_tot[lane] : 0u;
        const uint hp = simd_prefix_exclusive_sum(ht);
        const uint mt = (lane < 8u) ? sg_m_tot[lane] : 0u;
        const uint mp = simd_prefix_exclusive_sum(mt);
        const uint lt = (lane < 8u) ? sg_l_tot[lane] : 0u;
        const uint lp = simd_prefix_exclusive_sum(lt);
        if (lane < 8u) {
            sg_offsets[lane] = sp;
            sg_h_off[lane] = hp;
            sg_m_off[lane] = mp;
            sg_l_off[lane] = lp;
        }
        if (lane == 7u) {
            exp_offsets[Q4_MOE_EXPERTS] = sp + st;
            const uint nh = hp + ht;
            const uint nm = mp + mt;
            const uint nl = lp + lt;
            const uint n_act = nh + nm + nl;
            tot_h = nh;
            tot_hm = nh + nm;
            indirect_args[0] = (n_act > 0u) ? 128u : 0u;
            indirect_args[1] = n_act;
            indirect_args[2] = 1u;
            indirect_args[3] = (n_act > 0u) ? 64u : 0u;
            indirect_args[4] = n_act;
            indirect_args[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_off = sg_offsets[sg] + intra_excl;
    exp_offsets[tid] = base_off;
    atomic_store_explicit(&cursors[tid], base_off, memory_order_relaxed);
    if (is_h != 0u) {
        active_experts[sg_h_off[sg] + h_excl] = tid;
    } else if (is_m != 0u) {
        active_experts[tot_h + sg_m_off[sg] + m_excl] = tid;
    } else if (is_l != 0u) {
        active_experts[tot_hm + sg_l_off[sg] + l_excl] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ts = tid; ts < total_ts; ts += 256u) {
        const uint e = inds[ts];
        if (e < Q4_MOE_EXPERTS) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_ts[pos] = ts;
        }
    }
}

// 15. Single-Dispatch 3-Tier LPT Active-Expert Q4 g64 Gate+Up+SwiGLU QMV
// Exact zn_prefill_dot16 arithmetic; single-pass cnt<=8 via 1-row chunking.
kernel void qwen4_moe_prefill_gu_qmv_q4(
    const device bfloat*   X              [[buffer(0)]],
    const device uint32_t* exp_offsets    [[buffer(1)]],
    const device uint32_t* sorted_ts      [[buffer(2)]],
    const device uint32_t* active_experts [[buffer(3)]],
    const device uint32_t* Wg             [[buffer(4)]],
    const device bfloat*   Sg             [[buffer(5)]],
    const device bfloat*   Bg             [[buffer(6)]],
    const device uint32_t* Wu             [[buffer(7)]],
    const device bfloat*   Su             [[buffer(8)]],
    const device bfloat*   Bu             [[buffer(9)]],
    device bfloat*         H              [[buffer(10)]],
    constant ZincParams&   params         [[buffer(11)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const Q4Affine gate_meta{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(params.flags, Q4_UP)};
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    const uint exp_id = active_experts[tgpig.y];
    const uint row0 = tgpig.x * 4u + sg * 2u;
    if (row0 >= M) return;

    const uint start = exp_offsets[exp_id];
    const uint end = exp_offsets[exp_id + 1u];
    const uint cnt_tot = end - start;
    if (cnt_tot == 0u) return;

    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    const ulong base_r0 = ulong(exp_id) * M + row0;
    const ulong base_r1 = base_r0 + 1ul;

    if (cnt_tot == 1u) {
        const uint ts0 = sorted_ts[start];
        const device bfloat* xp0 = X + ulong(ts0 >> 3u) * K + lane * 16u;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            float xt[16];
            const float s0 = q4_q4_load16(xp0 + kb * 512u, xt);
            const uint w_off = kb * 32u + lane;
            const uint s_off = kb * 8u + (lane >> 2u);
            const ulong wo0 = base_r0 * 128ul + w_off, so0 = base_r0 * GROUPS + s_off;
            const ulong wo1 = base_r1 * 128ul + w_off, so1 = base_r1 * GROUPS + s_off;
            g0 += zn_prefill_dot16(Wg2[wo0], xt, gate_meta.load(so0), s0);
            u0 += zn_prefill_dot16(Wu2[wo0], xt, up_meta.load(so0), s0);
            g1 += zn_prefill_dot16(Wg2[wo1], xt, gate_meta.load(so1), s0);
            u1 += zn_prefill_dot16(Wu2[wo1], xt, up_meta.load(so1), s0);
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0u) {
            const ulong ob = ulong(ts0) * M + row0;
            H[ob]      = zn_prefill_swiglu(g0, u0);
            H[ob + 1u] = zn_prefill_swiglu(g1, u1);
        }
        return;
    }

    if (cnt_tot == 2u) {
        const uint ts0 = sorted_ts[start], ts1 = sorted_ts[start + 1u];
        const device bfloat* xp0 = X + ulong(ts0 >> 3u) * K + lane * 16u;
        const device bfloat* xp1 = X + ulong(ts1 >> 3u) * K + lane * 16u;
        float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
        float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            float xt0[16], xt1[16];
            const float s0 = q4_q4_load16(xp0 + kb * 512u, xt0);
            const float s1 = q4_q4_load16(xp1 + kb * 512u, xt1);
            const uint w_off = kb * 32u + lane;
            const uint s_off = kb * 8u + (lane >> 2u);
            const ulong wo0 = base_r0 * 128ul + w_off, so0 = base_r0 * GROUPS + s_off;
            const ulong wo1 = base_r1 * 128ul + w_off, so1 = base_r1 * GROUPS + s_off;
            const uint2 wg0 = Wg2[wo0], wu0 = Wu2[wo0], wg1 = Wg2[wo1], wu1 = Wu2[wo1];
            const float2 sbg0 = gate_meta.load(so0), sbu0 = up_meta.load(so0);
            const float2 sbg1 = gate_meta.load(so1), sbu1 = up_meta.load(so1);
            g0_0 += zn_prefill_dot16(wg0, xt0, sbg0, s0);
            g0_1 += zn_prefill_dot16(wg0, xt1, sbg0, s1);
            u0_0 += zn_prefill_dot16(wu0, xt0, sbu0, s0);
            u0_1 += zn_prefill_dot16(wu0, xt1, sbu0, s1);
            g1_0 += zn_prefill_dot16(wg1, xt0, sbg1, s0);
            g1_1 += zn_prefill_dot16(wg1, xt1, sbg1, s1);
            u1_0 += zn_prefill_dot16(wu1, xt0, sbu1, s0);
            u1_1 += zn_prefill_dot16(wu1, xt1, sbu1, s1);
        }
        g0_0 = simd_sum(g0_0); u0_0 = simd_sum(u0_0); g1_0 = simd_sum(g1_0); u1_0 = simd_sum(u1_0);
        g0_1 = simd_sum(g0_1); u0_1 = simd_sum(u0_1); g1_1 = simd_sum(g1_1); u1_1 = simd_sum(u1_1);
        if (lane == 0u) {
            const ulong ob0 = ulong(ts0) * M + row0;
            const ulong ob1 = ulong(ts1) * M + row0;
            H[ob0]      = zn_prefill_swiglu(g0_0, u0_0);
            H[ob0 + 1u] = zn_prefill_swiglu(g1_0, u1_0);
            H[ob1]      = zn_prefill_swiglu(g0_1, u0_1);
            H[ob1 + 1u] = zn_prefill_swiglu(g1_1, u1_1);
        }
        return;
    }

    // cnt >= 3: single-pass up to 8 tokens per chunk, 1 output row at a time (1x DRAM weight read for cnt<=8).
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
                    const uint t = sorted_ts[first + c];
                    float xt[16];
                    const float sx = q4_q4_load16(X + ulong(t >> 3u) * K + kb * 512u + lane * 16u, xt);
                    g[c] += zn_prefill_dot16(wgv, xt, sbg, sx);
                    u[c] += zn_prefill_dot16(wuv, xt, sbu, sx);
                }
            }
            for (uint c = 0u; c < cnt; ++c) {
                const float vg = simd_sum(g[c]), vu = simd_sum(u[c]);
                if (lane == 0u) {
                    H[ulong(sorted_ts[first + c]) * M + row0 + rr] = zn_prefill_swiglu(vg, vu);
                }
            }
        }
    }
}

// 16. Zero-SRAM Active-Expert Q4 g64 Down QMV (16 rows/SG, TG=(32,2,1))
kernel void qwen4_moe_prefill_down_qmv_q4(
    const device bfloat*   H              [[buffer(0)]],
    const device uint32_t* exp_offsets    [[buffer(1)]],
    const device uint32_t* sorted_ts      [[buffer(2)]],
    const device uint32_t* active_experts [[buffer(3)]],
    const device uint32_t* Wd             [[buffer(4)]],
    const device bfloat*   Sd             [[buffer(5)]],
    const device bfloat*   Bd             [[buffer(6)]],
    device bfloat*         D_part         [[buffer(7)]],
    constant ZincParams&   params         [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    constexpr uint K = Q4_MOE_INTER;
    constexpr uint N = Q4_HIDDEN_SIZE;
    constexpr uint GROUPS = 8u;

    const uint exp_id = active_experts[tgpig.y];
    const uint row_base = tgpig.x * 32u + sg * 16u;
    if (row_base >= N) return;

    const uint start = exp_offsets[exp_id];
    const uint end = exp_offsets[exp_id + 1u];
    const uint cnt = end - start;
    if (cnt == 0u) return;

    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);
    const uint g = lane >> 2u;

    if (cnt == 1u) {
        const uint ts = sorted_ts[start];
        float xt[16];
        const float sx = q4_q4_load16(H + ulong(ts) * K + lane * 16u, xt);
        device bfloat* dst = D_part + ulong(ts) * N + row_base;
        for (uint grp = 0u; grp < 16u; grp += 4u) {
            float4 result;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const ulong ri = ulong(exp_id) * N + row_base + grp + r;
                result[r] = simd_sum(zn_prefill_dot16(Wd2[ri * 32ul + lane], xt, down_meta.load(ri * GROUPS + g), sx));
            }
            if (lane == 0u) q4_st_bf16x4(dst + grp, result);
        }
        return;
    }

    if (cnt == 2u) {
        const uint ts0 = sorted_ts[start], ts1 = sorted_ts[start + 1u];
        float xt0[16], xt1[16];
        const float s0 = q4_q4_load16(H + ulong(ts0) * K + lane * 16u, xt0);
        const float s1 = q4_q4_load16(H + ulong(ts1) * K + lane * 16u, xt1);
        device bfloat* dst0 = D_part + ulong(ts0) * N + row_base;
        device bfloat* dst1 = D_part + ulong(ts1) * N + row_base;
        for (uint grp = 0u; grp < 16u; grp += 4u) {
            float4 r0, r1;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const ulong ri = ulong(exp_id) * N + row_base + grp + r;
                const uint2 wv = Wd2[ri * 32ul + lane];
                const float2 sb = down_meta.load(ri * GROUPS + g);
                r0[r] = simd_sum(zn_prefill_dot16(wv, xt0, sb, s0));
                r1[r] = simd_sum(zn_prefill_dot16(wv, xt1, sb, s1));
            }
            if (lane == 0u) {
                q4_st_bf16x4(dst0 + grp, r0);
                q4_st_bf16x4(dst1 + grp, r1);
            }
        }
        return;
    }

    const uint cnt_even = cnt & ~1u;
    for (uint r = 0u; r < 16u; ++r) {
        const ulong ri = ulong(exp_id) * N + row_base + r;
        const uint2 wv = Wd2[ri * 32ul + lane];
        const float2 sb = down_meta.load(ri * GROUPS + g);
        for (uint t = 0u; t < cnt_even; t += 2u) {
            const uint ts0 = sorted_ts[start + t];
            const uint ts1 = sorted_ts[start + t + 1u];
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
            if (lane == 0u) {
                D_part[ulong(ts) * N + row_base + r] = bfloat(d);
            }
        }
    }
}
