#include "common.h"

// ============================================================================
// Qwen4-35B-A3B Standalone Metal 3.1 MoE Kernels (Zero MLX)
//   1. Zinc v3_pairs Decode / Verify (T <= 16, supports any T >= 1):
//      - qwen4_zinc_v3_rtr_multi
//      - qwen4_zinc_v3_topk_pairs
//      - qwen4_zinc_v3_gu_pairs
//      - qwen4_zinc_v3_down_pairs
//   2. Prefill MoE Direct (arbitrary T, zero extra scratch, GPU||ANE overlap):
//      - qwen4_moe_prefill_router_bf16   (tiled simdgroup_float8x8 BF16 + shgate)
//      - qwen4_moe_prefill_topk          (1 TG/token exact BF16 softmax + top-8)
//      - qwen4_moe_prefill_gu_q4         (direct zero-SRAM Q4 g64 gate+up+SwiGLU)
//      - qwen4_moe_prefill_down_q4       (direct Q4 g64 down + 8-expert sum + optional shared)
//      - qwen4_moe_add_shared_bf16       (post-ane_wait shared_y add, in-place safe)
//   3. Prefill MoE Expert-Grouped (T >= 32..512+, 1x DRAM weight read per active expert):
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
// ============================================================================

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
    return bfloat((gr * (1.0f / (1.0f + precise::exp(-gr)))) * ur);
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
    const float normalizer = 1.0f / simd_sum(lane_sum);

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

    uint head[3] = {0u, 0u, 0u};
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint v = key[k];
        const bool ga = v > head[0], gb = v > head[1], gc = v > head[2];
        head[2] = gb ? head[1] : (gc ? v : head[2]);
        head[1] = ga ? head[0] : (gb ? v : head[1]);
        head[0] = ga ? v : head[0];
    }

    int left = 3;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint sel = simd_max(head[0]);
        if (sel != 0u && head[0] == sel) {
            head[0] = head[1];
            head[1] = head[2];
            head[2] = 0u;
            if (--left == 0) {
                uint a = 0u, b = 0u, c = 0u;
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) {
                    const uint v = (key[k] < sel) ? key[k] : 0u;
                    const bool ga = v > a, gb = v > b, gc = v > c;
                    c = gb ? b : (gc ? v : c);
                    b = ga ? a : (gb ? v : b);
                    a = ga ? v : a;
                }
                head[0] = a;
                head[1] = b;
                head[2] = c;
                left = 3;
            }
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
        const float4 w = zn_load_shgate_w4(W_shgate, W_shgate_s, W_shgate_b, vi, is_q8);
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
// affine fma(q, sc, bi) -> half4 into TG mem (prevents FP16 subnormal scale underflow).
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
    dst[0] = half4(bfloat4(fma(float4(a04.x, a15.x, a26.x, a37.x), sc, bi)));
    dst[1] = half4(bfloat4(fma(float4(a04.y, a15.y, a26.y, a37.y), sc, bi)));

    const half2 b04 = as_type<half2>((w1 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 b15 = as_type<half2>(((w1 >>  4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 b26 = as_type<half2>(((w1 >>  8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 b37 = as_type<half2>(((w1 >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    dst[2] = half4(bfloat4(fma(float4(b04.x, b15.x, b26.x, b37.x), sc, bi)));
    dst[3] = half4(bfloat4(fma(float4(b04.y, b15.y, b26.y, b37.y), sc, bi)));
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
//   - N_M8 == 1 (cnt 4..8)  : WM=1 x WN=8, 8x16/sg  (2 MMAs/kk, 2 accs/sg)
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
    const device bfloat*   s_ptr,
    const device bfloat*   b_ptr,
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
    float sc_cur = float(s_ptr[0]);
    float bi_cur = float(b_ptr[0]);

    for (uint k_step = 0u; k_step < K_STEPS; ++k_step) {
        if (x_row < M_LIM) {
            *reinterpret_cast<threadgroup half4*>(&smem.hot.Xs[x_row][x_col]) =
                (x_row < cnt_tile) ? half4(zn_u16x4_to_f4(x_cur)) : half4(0.0h);
        }
        zn_dequant_q4_x16_to_tg_half4(
            w_cur, sc_cur, bi_cur,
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
                sc_cur = float(s_ptr[ng]);
                bi_cur = float(b_ptr[ng]);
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
                zn_bf16_swiglu(gv.x, uv.x), zn_bf16_swiglu(gv.y, uv.y),
                zn_bf16_swiglu(gv.z, uv.z), zn_bf16_swiglu(gv.w, uv.w)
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
                    zn_bf16_swiglu(gv.x, uv.x), zn_bf16_swiglu(gv.y, uv.y),
                    zn_bf16_swiglu(gv.z, uv.z), zn_bf16_swiglu(gv.w, uv.w)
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

// ============================================================================
// PART 1: Zinc v3_pairs Decode / Verify Kernels (T <= 16, verbatim port)
// ============================================================================

// 1. Multi-token BF16 Router [256, 2048] + shared_expert_gate [2048]
// Dispatch: threadgroups = (1, 33, 1), threadsPerThreadgroup = (32, 8, 1)
//           (or threadgroups = (1, 32, 1) when ZN_FLAG_SKIP_SHGATE is set)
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
    if (T == 0u || gy > 32u) {
        return;
    }

    const device ushort4* X4 = reinterpret_cast<const device ushort4*>(X);

    if (gy == 32u) {
        if (sg != 0u || ((params.flags & ZN_FLAG_SKIP_SHGATE) != 0u)) {
            return;
        }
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
        return;
    }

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
    const uint T = params.num_tokens;
    const uint pair = tgpig.y;
    const uint t0 = pair * 2u;
    if (t0 >= T) {
        return;
    }

    const uint tok = t0 + sg;
    const bool norm_topk = (params.flags & ZN_FLAG_NORM_TOPK) != 0u;
    threadgroup uint  tg_i[2][8];
    threadgroup float tg_s[2][8];

    if (tok < T) {
        uint sel_i[8];
        float sel_p[8];
        zn_exact_topk8(logits + ulong(tok) * Q4_MOE_EXPERTS, lane, sel_i, sel_p);
        if (lane == 0u) {
            if (norm_topk) {
                float total = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    total += sel_p[j];
                }
                const float denom = float(bfloat(total));
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    tg_i[sg][j] = sel_i[j];
                    tg_s[sg][j] = float(bfloat(sel_p[j] / denom));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    tg_i[sg][j] = sel_i[j];
                    tg_s[sg][j] = sel_p[j];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        const bool has_pair = (t0 + 1u) < T;
        uint pmask = 0u;
        if (has_pair) {
            for (uint s0 = 0u; s0 < 8u; ++s0) {
                const uint e0 = tg_i[0][s0];
                for (uint s1 = 0u; s1 < 8u; ++s1) {
                    if (tg_i[1][s1] == e0) {
                        if (s1 != s0) {
                            const uint ti = tg_i[1][s0];
                            tg_i[1][s0] = tg_i[1][s1];
                            tg_i[1][s1] = ti;
                            const float ts = tg_s[1][s0];
                            tg_s[1][s0] = tg_s[1][s1];
                            tg_s[1][s1] = ts;
                        }
                        pmask |= (1u << s0);
                        break;
                    }
                }
            }
        }
        pair_masks[pair] = pmask;
        for (uint j = 0u; j < 8u; ++j) {
            out_inds[t0 * 8u + j] = tg_i[0][j];
            out_scores[t0 * 8u + j] = tg_s[0][j];
        }
        if (has_pair) {
            for (uint j = 0u; j < 8u; ++j) {
                out_inds[(t0 + 1u) * 8u + j] = tg_i[1][j];
                out_scores[(t0 + 1u) * 8u + j] = tg_s[1][j];
            }
        }
    }
}

// 3. Zero-SRAM Paired Q4 g64 Gate + Up + SwiGLU
// Dispatch: threadgroups = (1, 128, T * 8), threadsPerThreadgroup = (32, 2, 1)
kernel void qwen4_zinc_v3_gu_pairs(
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
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    const uint row0 = tgpig.y * 4u + sg * 2u;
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
    const ulong base_r1 = base_r0 + 1ul;

    if (paired) {
        float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
        float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;
        const device bfloat* x0p = X + ulong(tok) * K + lane * 16u;
        const device bfloat* x1p = X + ulong(tok + 1u) * K + lane * 16u;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            float xt0[16], xt1[16];
            const float s0 = q4_q4_load16(x0p + kb * 512u, xt0);
            const float s1 = q4_q4_load16(x1p + kb * 512u, xt1);
            const uint w_off = kb * 32u + lane;
            const uint s_off = kb * 8u + (lane >> 2u);
            const ulong wo0 = base_r0 * 128ul + w_off;
            const ulong so0 = base_r0 * GROUPS + s_off;
            const ulong wo1 = base_r1 * 128ul + w_off;
            const ulong so1 = base_r1 * GROUPS + s_off;
            q4_q4_dot16_x2(Wg2[wo0], xt0, s0, xt1, s1, float(Sg[so0]), float(Bg[so0]), g0_0, g0_1);
            q4_q4_dot16_x2(Wu2[wo0], xt0, s0, xt1, s1, float(Su[so0]), float(Bu[so0]), u0_0, u0_1);
            q4_q4_dot16_x2(Wg2[wo1], xt0, s0, xt1, s1, float(Sg[so1]), float(Bg[so1]), g1_0, g1_1);
            q4_q4_dot16_x2(Wu2[wo1], xt0, s0, xt1, s1, float(Su[so1]), float(Bu[so1]), u1_0, u1_1);
        }
        g0_0 = simd_sum(g0_0); u0_0 = simd_sum(u0_0); g1_0 = simd_sum(g1_0); u1_0 = simd_sum(u1_0);
        g0_1 = simd_sum(g0_1); u0_1 = simd_sum(u0_1); g1_1 = simd_sum(g1_1); u1_1 = simd_sum(u1_1);
        if (lane == 0u) {
            const ulong ob0 = ulong(ts) * M + row0;
            const ulong ob1 = ulong(ts + 8u) * M + row0;
            H[ob0]      = zn_bf16_swiglu(g0_0, u0_0);
            H[ob0 + 1u] = zn_bf16_swiglu(g1_0, u1_0);
            H[ob1]      = zn_bf16_swiglu(g0_1, u0_1);
            H[ob1 + 1u] = zn_bf16_swiglu(g1_1, u1_1);
        }
    } else {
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
            g0 += q4_q4_dot16(Wg2[wo0], xt, float(Sg[so0]), float(Bg[so0]), sx);
            u0 += q4_q4_dot16(Wu2[wo0], xt, float(Su[so0]), float(Bu[so0]), sx);
            g1 += q4_q4_dot16(Wg2[wo1], xt, float(Sg[so1]), float(Bg[so1]), sx);
            u1 += q4_q4_dot16(Wu2[wo1], xt, float(Su[so1]), float(Bu[so1]), sx);
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0u) {
            const ulong ob = ulong(ts) * M + row0;
            H[ob]      = zn_bf16_swiglu(g0, u0);
            H[ob + 1u] = zn_bf16_swiglu(g1, u1);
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

    threadgroup float part[2][8][RPS];

    float xt0[16];
    const float sx0 = q4_q4_load16(H + ulong(t0 * 8u + slot) * K + lane * 16u, xt0);
    const uint e0 = inds[t0 * 8u + slot];
    const float sc0 = scores[t0 * 8u + slot];

    if (!has_pair) {
        for (uint r = 0u; r < RPS; ++r) {
            const ulong ri = ulong(e0) * N + (row0 + r);
            const ulong so = ri * GROUPS + g;
            const float d = simd_sum(q4_q4_dot16(Wd2[ri * 32ul + lane], xt0, float(Sd[so]), float(Bd[so]), sx0));
            if (lane == 0u) {
                part[0][slot][r] = float(bfloat(d)) * sc0;
            }
        }
    } else {
        float xt1[16];
        const float sx1 = q4_q4_load16(H + ulong((t0 + 1u) * 8u + slot) * K + lane * 16u, xt1);
        const uint e1 = inds[(t0 + 1u) * 8u + slot];
        const float sc1 = scores[(t0 + 1u) * 8u + slot];
        const bool paired = ((pair_masks[pair] >> slot) & 1u) != 0u;
        if (paired) {
            for (uint r = 0u; r < RPS; ++r) {
                const ulong ri = ulong(e0) * N + (row0 + r);
                const ulong so = ri * GROUPS + g;
                float a0 = 0.0f, a1 = 0.0f;
                q4_q4_dot16_x2(Wd2[ri * 32ul + lane], xt0, sx0, xt1, sx1, float(Sd[so]), float(Bd[so]), a0, a1);
                a0 = simd_sum(a0);
                a1 = simd_sum(a1);
                if (lane == 0u) {
                    part[0][slot][r] = float(bfloat(a0)) * sc0;
                    part[1][slot][r] = float(bfloat(a1)) * sc1;
                }
            }
        } else {
            for (uint r = 0u; r < RPS; ++r) {
                const ulong ri0 = ulong(e0) * N + (row0 + r);
                const ulong so0 = ri0 * GROUPS + g;
                const float d0 = simd_sum(q4_q4_dot16(Wd2[ri0 * 32ul + lane], xt0, float(Sd[so0]), float(Bd[so0]), sx0));
                const ulong ri1 = ulong(e1) * N + (row0 + r);
                const ulong so1 = ri1 * GROUPS + g;
                const float d1 = simd_sum(q4_q4_dot16(Wd2[ri1 * 32ul + lane], xt1, float(Sd[so1]), float(Bd[so1]), sx1));
                if (lane == 0u) {
                    part[0][slot][r] = float(bfloat(d0)) * sc0;
                    part[1][slot][r] = float(bfloat(d1)) * sc1;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slot < (has_pair ? 2u : 1u) && lane < RPS) {
        const uint tok = t0 + slot;
        float tot = ((part[slot][0][lane] + part[slot][1][lane]) + (part[slot][2][lane] + part[slot][3][lane]))
                  + ((part[slot][4][lane] + part[slot][5][lane]) + (part[slot][6][lane] + part[slot][7][lane]));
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

    // Column blocks 0..7 compute 32x32 tiles of logits[t_base..+32, n_base..+32] via simdgroup_float8x8.
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint STRIDE = 36u; // 32 + 4 floats padding (16B aligned, bank-conflict free)

    const uint n_base = tgpig.x * BN;
    const uint tid = sg * 32u + lane;
    const uint sg_m = sg >> 1u; // 0 or 1 (owns 16 rows)
    const uint sg_n = sg & 1u;  // 0 or 1 (owns 16 cols)
    const device ushort4* Wr4 = reinterpret_cast<const device ushort4*>(W_router);

    threadgroup float As[BM][STRIDE];
    threadgroup float Bs[BN][STRIDE];

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            C[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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

            float4 xv = float4(0.0f);
            if (t_base + row < T) {
                xv = zn_u16x4_to_f4(X4[ulong(t_base + row) * 512ul + k4_base + col4]);
            }
            *reinterpret_cast<threadgroup float4*>(&As[row][col]) = xv;

            const float4 wv = zn_u16x4_to_f4(Wr4[ulong(n_base + row) * 512ul + k4_base + col4]);
            *reinterpret_cast<threadgroup float4*>(&Bs[row][col]) = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A0, A1, B0, B1;
            simdgroup_load(A0, &As[sg_m * 16u + 0u][kk], STRIDE, ulong2(0ul, 0ul), false);
            simdgroup_load(A1, &As[sg_m * 16u + 8u][kk], STRIDE, ulong2(0ul, 0ul), false);
            // Bs stores W_router[n, k]; transpose=true loads W_router^T[k, n].
            simdgroup_load(B0, &Bs[sg_n * 16u + 0u][kk], STRIDE, ulong2(0ul, 0ul), true);
            simdgroup_load(B1, &Bs[sg_n * 16u + 8u][kk], STRIDE, ulong2(0ul, 0ul), true);

            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse As as a 32x32 FP32 output staging tile for bounds-checked BF16 writes (any T).
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            simdgroup_store(C[mi][ni], &As[sg_m * 16u + mi * 8u][sg_n * 16u + ni * 8u], STRIDE);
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
            const float4 ov = *reinterpret_cast<const threadgroup float4*>(&As[row][col]);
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
        const bool norm_topk = (params.flags & ZN_FLAG_NORM_TOPK) != 0u;
        if (norm_topk) {
            float total = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                total += sel_p[j];
            }
            const float denom = float(bfloat(total));
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                out_inds[tok * 8u + j] = sel_i[j];
                out_scores[tok * 8u + j] = float(bfloat(sel_p[j] / denom));
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                out_inds[tok * 8u + j] = sel_i[j];
                out_scores[tok * 8u + j] = sel_p[j];
            }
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
        g0 += q4_q4_dot16(Wg2[wo0], xt, float(Sg[so0]), float(Bg[so0]), sx);
        u0 += q4_q4_dot16(Wu2[wo0], xt, float(Su[so0]), float(Bu[so0]), sx);
        g1 += q4_q4_dot16(Wg2[wo1], xt, float(Sg[so1]), float(Bg[so1]), sx);
        u1 += q4_q4_dot16(Wu2[wo1], xt, float(Su[so1]), float(Bu[so1]), sx);
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0u) {
        const ulong ob = ulong(ts) * M + row0;
        H[ob]      = zn_bf16_swiglu(g0, u0);
        H[ob + 1u] = zn_bf16_swiglu(g1, u1);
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
        const float d = simd_sum(q4_q4_dot16(Wd2[ri * 32ul + lane], xt, float(Sd[so]), float(Bd[so]), sx));
        if (lane == 0u) {
            part[slot][r] = float(bfloat(d)) * sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slot == 0u && lane < RPS) {
        float tot = ((part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane]))
                  + ((part[4][lane] + part[5][lane]) + (part[6][lane] + part[7][lane]));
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
// PART 3: High-Throughput Expert-Grouped Prefill MoE (T >= 32..512+)
//   Reads each active expert's Q4 weights ONCE from DRAM across all tokens
//   routed to that expert (up to 8x DRAM bandwidth reduction at T = 256).
//   0-ULP bit-identical output to zinc_v3_pairs and direct prefill kernels.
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
//     Apple7-tuned low-register hybrid (~36 regs/thread, 12.5 KiB TG mem -> 2 TGs/core on M1!):
//     - Cold bins (cnt < 4): zero-SRAM low-register q4_q4_dot16 loop (all 64 TGs active, 100% DRAM BW).
//     - Hot bins (cnt >= 4): 8 super-TGs/expert (tgpig.x < 8 -> 8x fewer X loads!), BM=32 x BN=128
//       (64 Wg + 64 Wu) x BK=32 mixed-precision simdgroup_half8x8 -> simdgroup_float8x8 (FP32 accum!)
//       with qlinear-class TM=2 x TN=4 = 8 MMAs/kk (0.75 loads/MMA!), software prefetch, zero Split-K!
// Dispatch: threadgroups = (64, 256, 1), threadsPerThreadgroup = (32, 8, 1) (unchanged!)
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
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;
    constexpr uint BM = 32u;
    constexpr uint BN_HALF = 64u;
    constexpr uint HOT_THRESH = 4u;

    const uint exp_id = tgpig.y;
    if (exp_id >= Q4_MOE_EXPERTS || params.num_tokens == 0u) {
        return;
    }

    // Uniform across all 64 TGs of this expert: every TG agrees on hot vs cold path.
    const uint start = exp_offsets[exp_id];
    const uint end = exp_offsets[exp_id + 1u];
    if (start >= end) {
        return;
    }
    const uint cnt = end - start;

    // Cold bins (cnt = 1..3): ultra-low-register (~34 regs) zero-SRAM 1x-weight-read loop!
    // Reads Wg, Wu from DRAM ONCE even for cnt = 2..3 (eliminating SLC misses on Apple7!).
    if (cnt < HOT_THRESH) {
        const uint row = tgpig.x * 8u + sg;
        if (row >= M) {
            return;
        }
        const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
        const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
        const ulong base_r = ulong(exp_id) * M + row;

        const uint ts0 = sorted_ts[start];
        const uint ts1 = (cnt > 1u) ? sorted_ts[start + 1u] : ts0;
        const uint ts2 = (cnt > 2u) ? sorted_ts[start + 2u] : ts0;
        const device bfloat* xp0 = X + ulong(ts0 >> 3u) * K + lane * 16u;
        const device bfloat* xp1 = X + ulong(ts1 >> 3u) * K + lane * 16u;
        const device bfloat* xp2 = X + ulong(ts2 >> 3u) * K + lane * 16u;

        float g0 = 0.0f, u0 = 0.0f;
        float g1 = 0.0f, u1 = 0.0f;
        float g2 = 0.0f, u2 = 0.0f;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            const ulong wo = base_r * 128ul + (kb * 32u + lane);
            const ulong so = base_r * GROUPS + (kb * 8u + (lane >> 2u));
            const uint2 wgv = Wg2[wo];
            const uint2 wuv = Wu2[wo];
            const float sgv = float(Sg[so]), bgv = float(Bg[so]);
            const float suv = float(Su[so]), buv = float(Bu[so]);

            float xt[16];
            const float s0 = q4_q4_load16(xp0 + kb * 512u, xt);
            g0 += q4_q4_dot16(wgv, xt, sgv, bgv, s0);
            u0 += q4_q4_dot16(wuv, xt, suv, buv, s0);
            if (cnt > 1u) {
                const float s1 = q4_q4_load16(xp1 + kb * 512u, xt);
                g1 += q4_q4_dot16(wgv, xt, sgv, bgv, s1);
                u1 += q4_q4_dot16(wuv, xt, suv, buv, s1);
            }
            if (cnt > 2u) {
                const float s2 = q4_q4_load16(xp2 + kb * 512u, xt);
                g2 += q4_q4_dot16(wgv, xt, sgv, bgv, s2);
                u2 += q4_q4_dot16(wuv, xt, suv, buv, s2);
            }
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0);
        if (lane == 0u) H[ulong(ts0) * M + row] = zn_bf16_swiglu(g0, u0);
        if (cnt > 1u) {
            g1 = simd_sum(g1); u1 = simd_sum(u1);
            if (lane == 0u) H[ulong(ts1) * M + row] = zn_bf16_swiglu(g1, u1);
        }
        if (cnt > 2u) {
            g2 = simd_sum(g2); u2 = simd_sum(u2);
            if (lane == 0u) H[ulong(ts2) * M + row] = zn_bf16_swiglu(g2, u2);
        }
        return;
    }

    // Hot bins (cnt >= 4): 8 super-TGs per expert (tgpig.x in 0..7), each owning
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
    const device bfloat* s_ptr  = (is_up ? Su : Sg) + w_row_idx * GROUPS;
    const device bfloat* b_ptr  = (is_up ? Bu : Bg) + w_row_idx * GROUPS;

    for (uint pos = start; pos < end; pos += BM) {
        const uint cnt_tile = min(BM, end - pos);
        const uint n_m8 = (cnt_tile + 7u) >> 3u;
        if (n_m8 == 1u) {
            zn_grouped_mma_tile<1u, 64u, true>(smem, X, sorted_ts, w2_ptr, s_ptr, b_ptr, H, pos, cnt_tile, row_base, sg, tid);
        } else if (n_m8 == 2u) {
            zn_grouped_mma_tile<2u, 64u, true>(smem, X, sorted_ts, w2_ptr, s_ptr, b_ptr, H, pos, cnt_tile, row_base, sg, tid);
        } else if (n_m8 == 3u) {
            zn_grouped_mma_tile<3u, 64u, true>(smem, X, sorted_ts, w2_ptr, s_ptr, b_ptr, H, pos, cnt_tile, row_base, sg, tid);
        } else {
            zn_grouped_mma_tile<4u, 64u, true>(smem, X, sorted_ts, w2_ptr, s_ptr, b_ptr, H, pos, cnt_tile, row_base, sg, tid);
        }
        if (pos + BM < end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 12. Expert-Grouped Q4 g64 Down Projection -> D_part[T, 8, 2048]
//     Apple7-tuned low-register hybrid (~36 regs/thread, 12.5 KiB TG mem -> 2 TGs/core on M1!):
//     - Cold bins (cnt < 4): zero-SRAM low-register 1x-weight-read q4_q4_dot16 + coalesced bf16x4 D_part stores.
//     - Hot bins (cnt >= 4): 16 super-TGs/expert (tgpig.x < 16 -> 4x fewer H loads!), BM=32 x BN=128
//       x BK=32 mixed-precision simdgroup_half8x8 -> simdgroup_float8x8 (FP32 accum!)
//       with qlinear-class TM=2 x TN=4 = 8 MMAs/kk (0.75 loads/MMA!), 256B coalesced D_part stores!
// Dispatch: threadgroups = (64, 256, 1), threadsPerThreadgroup = (32, 8, 1) (unchanged!)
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
    constexpr uint K = Q4_MOE_INTER;
    constexpr uint N = Q4_HIDDEN_SIZE;
    constexpr uint GROUPS = 8u;
    constexpr uint RPS_SG = 4u;
    constexpr uint BM = 32u;
    constexpr uint BN = 128u;
    constexpr uint HOT_THRESH = 4u;

    const uint exp_id = tgpig.y;
    if (exp_id >= Q4_MOE_EXPERTS || params.num_tokens == 0u) {
        return;
    }

    // Uniform across all 64 TGs of this expert: every TG agrees on hot vs cold path.
    const uint start = exp_offsets[exp_id];
    const uint end = exp_offsets[exp_id + 1u];
    if (start >= end) {
        return;
    }
    const uint cnt = end - start;

    // Cold bins (cnt = 1..3): ultra-low-register (~36 regs) zero-SRAM 1x-weight-read + coalesced bf16x4 store!
    if (cnt < HOT_THRESH) {
        const uint row0 = tgpig.x * 32u + sg * RPS_SG;
        if (row0 >= N) {
            return;
        }
        const uint g = lane >> 2u;
        const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);
        const uint ts0 = sorted_ts[start];

        if (cnt == 1u) {
            float xt0[16];
            const float s0 = q4_q4_load16(H + ulong(ts0) * K + lane * 16u, xt0);
            float dv[4];
            #pragma unroll
            for (uint r = 0u; r < RPS_SG; ++r) {
                const ulong ri = ulong(exp_id) * N + (row0 + r);
                const ulong so = ri * GROUPS + g;
                dv[r] = simd_sum(q4_q4_dot16(Wd2[ri * 32ul + lane], xt0, float(Sd[so]), float(Bd[so]), s0));
            }
            if (lane == 0u) {
                q4_st_bf16x4(D_part + ulong(ts0) * N + row0, float4(dv[0], dv[1], dv[2], dv[3]));
            }
            return;
        }

        const uint ts1 = sorted_ts[start + 1u];
        const uint ts2 = (cnt > 2u) ? sorted_ts[start + 2u] : ts1;
        const device bfloat* hp0 = H + ulong(ts0) * K + lane * 16u;
        const device bfloat* hp1 = H + ulong(ts1) * K + lane * 16u;
        const device bfloat* hp2 = H + ulong(ts2) * K + lane * 16u;

        float dv0[4], dv1[4], dv2[4];
        #pragma unroll
        for (uint r = 0u; r < RPS_SG; ++r) {
            const ulong ri = ulong(exp_id) * N + (row0 + r);
            const ulong so = ri * GROUPS + g;
            const uint2 wdv = Wd2[ri * 32ul + lane];
            const float sdv = float(Sd[so]);
            const float bdv = float(Bd[so]);
            float xt[16];
            const float s0 = q4_q4_load16(hp0, xt);
            dv0[r] = simd_sum(q4_q4_dot16(wdv, xt, sdv, bdv, s0));
            const float s1 = q4_q4_load16(hp1, xt);
            dv1[r] = simd_sum(q4_q4_dot16(wdv, xt, sdv, bdv, s1));
            if (cnt > 2u) {
                const float s2 = q4_q4_load16(hp2, xt);
                dv2[r] = simd_sum(q4_q4_dot16(wdv, xt, sdv, bdv, s2));
            }
        }
        if (lane == 0u) {
            q4_st_bf16x4(D_part + ulong(ts0) * N + row0, float4(dv0[0], dv0[1], dv0[2], dv0[3]));
            q4_st_bf16x4(D_part + ulong(ts1) * N + row0, float4(dv1[0], dv1[1], dv1[2], dv1[3]));
            if (cnt > 2u) {
                q4_st_bf16x4(D_part + ulong(ts2) * N + row0, float4(dv2[0], dv2[1], dv2[2], dv2[3]));
            }
        }
        return;
    }

    // Hot bins (cnt >= 4): 16 super-TGs per expert (tgpig.x in 0..15), each owning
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
    const device bfloat* s_ptr  = Sd + w_row_idx * GROUPS;
    const device bfloat* b_ptr  = Bd + w_row_idx * GROUPS;

    for (uint pos = start; pos < end; pos += BM) {
        const uint cnt_tile = min(BM, end - pos);
        const uint n_m8 = (cnt_tile + 7u) >> 3u;
        if (n_m8 == 1u) {
            zn_grouped_mma_tile<1u, 16u, false>(smem, H, sorted_ts, w2_ptr, s_ptr, b_ptr, D_part, pos, cnt_tile, row_base, sg, tid);
        } else if (n_m8 == 2u) {
            zn_grouped_mma_tile<2u, 16u, false>(smem, H, sorted_ts, w2_ptr, s_ptr, b_ptr, D_part, pos, cnt_tile, row_base, sg, tid);
        } else if (n_m8 == 3u) {
            zn_grouped_mma_tile<3u, 16u, false>(smem, H, sorted_ts, w2_ptr, s_ptr, b_ptr, D_part, pos, cnt_tile, row_base, sg, tid);
        } else {
            zn_grouped_mma_tile<4u, 16u, false>(smem, H, sorted_ts, w2_ptr, s_ptr, b_ptr, D_part, pos, cnt_tile, row_base, sg, tid);
        }
        if (pos + BM < end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 13. Vectorized 8-Expert Weighted Sum + Optional Shared Expert Add (for Expert-Grouped Prefill)
// Dispatch: threadgroups = (2, T, 1), threadsPerThreadgroup = (256, 1, 1)
// Exact binary-tree reduction matching qwen4_zinc_v3_down_pairs & qwen4_moe_prefill_down_q4 bit-for-bit.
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
    const float4 p0 = q4_ld_bf16x4(D_part + (base_ts + 0ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 0u];
    const float4 p1 = q4_ld_bf16x4(D_part + (base_ts + 1ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 1u];
    const float4 p2 = q4_ld_bf16x4(D_part + (base_ts + 2ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 2u];
    const float4 p3 = q4_ld_bf16x4(D_part + (base_ts + 3ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 3u];
    const float4 p4 = q4_ld_bf16x4(D_part + (base_ts + 4ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 4u];
    const float4 p5 = q4_ld_bf16x4(D_part + (base_ts + 5ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 5u];
    const float4 p6 = q4_ld_bf16x4(D_part + (base_ts + 6ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 6u];
    const float4 p7 = q4_ld_bf16x4(D_part + (base_ts + 7ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 7u];

    float4 tot = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
    const ulong y_off = ulong(tok) * Q4_HIDDEN_SIZE + col_off;
    if ((params.flags & ZN_FLAG_ADD_SHARED) != 0u) {
        const float4 sy = q4_ld_bf16x4(shared_y + y_off);
        if ((params.flags & ZN_FLAG_SHARED_PREGATED) != 0u) {
            tot += sy;
        } else {
            tot = fma(shgate[tok], sy, tot);
        }
    }
    q4_st_bf16x4(Y + y_off, tot);
}
