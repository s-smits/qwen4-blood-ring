#include "common.h"

// ============================================================================
// OXIL 1-TG Cross-Stream MoE Route-Pack & Deduplicated Q4 g64 Kernels
// Metal 3.1, Apple7-compatible (zero Apple9-only bfloat MMA or Metal 4 ops).
//
// Targets M_tot = T <= 32 (T * 8 <= 256 active slots) for Qwen4-35B-A3B:
//   H = 2048, NI = 512, NE = 256, TOPK = 8, Q4 g64 (GROUPS_GU=32, GROUPS_DN=8).
//
// Architecture (Zero-SRAM, Zero-Barrier, LPT-Scheduled, 100% Occupancy):
//   1. `qwen4_oxil_route_pack_256`:
//        1-TG (256 threads = 8 SGs), register-only exact BF16 softmax + top-8
//        + parallel 256-bin histogram / LPT-ordered prefix-sum / scatter across
//        ALL T tokens (heavy cnt>=3 experts first, then cnt==2, then cnt==1 to
//        eliminate GPU tail-wave stragglers!)
//        -> active_experts[], exp_offsets[], sorted_slots[], num_active_experts,
//           out_scores[], indirect_args[].
//   2. `qwen4_oxil_gu_pack256_affine`:
//        0 B SRAM, 0 barriers, TG=(32, 2, 1), Grid=(1, 128, min(T*8, 256)) or indirect.
//        Compile-time unrolled register accumulators (zero stack spill!) for
//        cnt=1, cnt=2, cnt=3..4, and cnt=5..8+ — reads each active expert's
//        Wg & Wu ONCE from DRAM across all matching tokens in the batch.
//   3. `qwen4_oxil_down_pack256_q4`:
//        0 B SRAM, 0 barriers, TG=(32, 2, 1), Grid=(64, min(T*8, 256), 1) or indirect.
//        Reads each active expert's Wd ONCE across ALL 1..32 matching tokens
//        (register-cached H[512] across 16 rows/SG for cnt=1..2; 2-token unrolled
//        L1-reused H for cnt>=3).
//   4. `qwen4_oxil_reduce_bf16`:
//        Vectorized float4 8-expert binary-tree weighted sum + optional shared_y add.
//
// File-local helper prefix: `ox_` (zero collisions with `zinc_moe.metal`).
// Reuses `ZincParams` from `common.h` directly.
// ============================================================================

constant constexpr uint OX_FLAG_NORM_TOPK       = 1u << 0u;
constant constexpr uint OX_FLAG_ADD_SHARED      = 1u << 1u;
constant constexpr uint OX_FLAG_SHARED_PREGATED = 1u << 3u;

// ============================================================================
// File-Local Helpers (`ox_*`)
// ============================================================================

static inline float4 ox_u16x4_to_f4(ushort4 h) {
    return float4(
        as_type<float>(uint(h.x) << 16u),
        as_type<float>(uint(h.y) << 16u),
        as_type<float>(uint(h.z) << 16u),
        as_type<float>(uint(h.w) << 16u)
    );
}

static inline bfloat ox_bf16_swiglu(float g, float u) {
    const float gr = float(bfloat(g));
    const float ur = float(bfloat(u));
    return bfloat((gr * (1.0f / (1.0f + precise::exp(-gr)))) * ur);
}

// Fast Apple7-compatible FP16-trick 8-nibble unpack (zero I2F instructions).
static inline void ox_unpack8_q4_fp16(uint32_t w, thread float4& q0, thread float4& q1) {
    const half2 h04 = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h15 = as_type<half2>(((w >> 4u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h26 = as_type<half2>(((w >> 8u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h37 = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    q0 = float4(h04.x, h15.x, h26.x, h37.x);
    q1 = float4(h04.y, h15.y, h26.y, h37.y);
}

// Compile-time unrolled register-only Q4 GU chunk (1 row, up to MAX_C tokens, ZERO stack spill).
template <uint MAX_C>
static inline void ox_gu_row_chunk(
    const device ushort4*  X4,
    const device uint2*    Wg2,
    Q4Affine               gate_meta,
    const device uint2*    Wu2,
    Q4Affine               up_meta,
    const device uint32_t* sorted_slots,
    device bfloat*         H,
    ulong base_r,
    uint  row_out,
    uint  pos_base,
    uint  chunk,
    uint  lane
) {
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    uint  toks[MAX_C];
    float ga[MAX_C];
    float ua[MAX_C];
    #pragma unroll
    for (uint t = 0u; t < MAX_C; ++t) {
        toks[t] = (t < chunk) ? (sorted_slots[pos_base + t] >> 3u) : 0u;
        ga[t] = 0.0f;
        ua[t] = 0.0f;
    }

    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint w_off = kb * 32u + lane;
        const uint s_off = kb * 8u + (lane >> 2u);
        const ulong wo = base_r * 128ul + w_off;
        const ulong so = base_r * GROUPS + s_off;

        const uint2 wg = Wg2[wo];
        const uint2 wu = Wu2[wo];
        const float2 g = gate_meta.load(so);
        const float2 u = up_meta.load(so);
        const uint x_col4 = kb * 128u + lane * 4u;

        // Low 8 elements (wg.x, wu.x)
        float4 wg0, wg1, wu0, wu1;
        ox_unpack8_q4_fp16(wg.x, wg0, wg1);
        ox_unpack8_q4_fp16(wu.x, wu0, wu1);
        #pragma unroll
        for (uint t = 0u; t < MAX_C; ++t) {
            if (t < chunk) {
                const device ushort4* xp = X4 + ulong(toks[t]) * 512ul + x_col4;
                const float4 x0 = ox_u16x4_to_f4(xp[0]);
                const float4 x1 = ox_u16x4_to_f4(xp[1]);
                const float4 xs = x0 + x1;
                const float sx = (xs.x + xs.y) + (xs.z + xs.w);
                ga[t] += fma(g.x, dot(wg0, x0) + dot(wg1, x1), g.y * sx);
                ua[t] += fma(u.x, dot(wu0, x0) + dot(wu1, x1), u.y * sx);
            }
        }

        // High 8 elements (wg.y, wu.y)
        ox_unpack8_q4_fp16(wg.y, wg0, wg1);
        ox_unpack8_q4_fp16(wu.y, wu0, wu1);
        #pragma unroll
        for (uint t = 0u; t < MAX_C; ++t) {
            if (t < chunk) {
                const device ushort4* xp = X4 + ulong(toks[t]) * 512ul + x_col4 + 2u;
                const float4 x0 = ox_u16x4_to_f4(xp[0]);
                const float4 x1 = ox_u16x4_to_f4(xp[1]);
                const float4 xs = x0 + x1;
                const float sx = (xs.x + xs.y) + (xs.z + xs.w);
                ga[t] += fma(g.x, dot(wg0, x0) + dot(wg1, x1), g.y * sx);
                ua[t] += fma(u.x, dot(wu0, x0) + dot(wu1, x1), u.y * sx);
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < MAX_C; ++t) {
        if (t < chunk) {
            const float g = simd_sum(ga[t]);
            const float u = simd_sum(ua[t]);
            if (lane == 0u) {
                H[ulong(pos_base + t) * M + row_out] = ox_bf16_swiglu(g, u);
            }
        }
    }
}

// Exact MLX/Zinc BF16 softmax + top-8 selection (register-only, 1 simdgroup over 256 logits).
// Matches `zn_exact_topk8` in `zinc_moe.metal` bit-for-bit.
static inline void ox_exact_topk8(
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

// ============================================================================
// 1. Single-TG Cross-Stream Route + LPT Expert-ID Bucketing (`T <= 32`)
//    Dispatch: grid = (1, 1, 1), TG = (256, 1, 1) (8 SGs)
//
//    Orders active_experts[] Longest-Processing-Time-First (cnt>=3 first,
//    then cnt==2, then cnt==1) so heavy multi-token experts launch first
//    and never cause GPU tail-wave stalls!
//
//    Outputs:
//      active_experts[0..num_active-1] : unique active expert IDs (LPT-ordered)
//      exp_offsets[0..num_active]      : CSR start/end offsets in sorted_slots[]
//      sorted_slots[0..T*8-1]          : original ts = tok * 8 + k_slot
//      out_scores[0..T*8-1]            : BF16-normalized prob indexed by original ts
//      num_active_experts[0]           : unique active expert count
//      indirect_args[0..5]             : 2 MTLDispatchThreadgroupsIndirectArguments:
//        [0..2] gu_pack256             (1, 128, num_active)
//        [3..5] down_pack256           (64, num_active, 1)
// ============================================================================
kernel void qwen4_oxil_route_pack_256(
    const device bfloat* logits             [[buffer(0)]],
    device uint32_t*     active_experts     [[buffer(1)]],
    device uint32_t*     exp_offsets        [[buffer(2)]],
    device uint32_t*     sorted_slots       [[buffer(3)]],
    device float*        out_scores         [[buffer(4)]],
    device uint32_t*     num_active_experts [[buffer(5)]],
    device uint32_t*     indirect_args      [[buffer(6)]],
    constant ZincParams& params             [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint T = params.num_tokens;
    if (T == 0u || T > 32u) {
        if (tid == 0u) {
            num_active_experts[0] = 0u;
            exp_offsets[0] = 0u;
            #pragma unroll
            for (uint i = 0u; i < 6u; ++i) {
                indirect_args[i] = 0u;
            }
        }
        return;
    }

    const uint total_slots = T * Q4_MOE_TOPK; // <= 256
    const bool norm_topk = (params.flags & OX_FLAG_NORM_TOPK) != 0u;

    threadgroup uint raw_exp[256];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    // 3 LPT tiers: tier 0 = (cnt >= 3), tier 1 = (cnt == 2), tier 2 = (cnt == 1)
    threadgroup uint sg_ae_tot[3][8],  sg_ae_off[3][8];
    threadgroup uint sg_sl_tot[3][8],  sg_sl_off[3][8];
    threadgroup uint tier_ae_base[3],  tier_sl_base[3];

    // Step 1: Register-only exact BF16 softmax + top-8 across all T tokens.
    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    for (uint tok = sg; tok < T; tok += 8u) {
        uint sel_i[8];
        float sel_p[8];
        ox_exact_topk8(logits + ulong(tok) * Q4_MOE_EXPERTS, lane, sel_i, sel_p);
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
                    raw_exp[tok * 8u + j] = sel_i[j];
                    out_scores[tok * 8u + j] = float(bfloat(sel_p[j] / denom));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    raw_exp[tok * 8u + j] = sel_i[j];
                    out_scores[tok * 8u + j] = sel_p[j];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Parallel 256-bin histogram over all T * 8 active slots.
    if (tid < total_slots) {
        const uint e = raw_exp[tid];
        if (e < Q4_MOE_EXPERTS) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Parallel LPT-ordered prefix sums (tier0: cnt>=3, tier1: cnt==2, tier2: cnt==1).
    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint a0 = (c >= 3u) ? 1u : 0u;
    const uint a1 = (c == 2u) ? 1u : 0u;
    const uint a2 = (c == 1u) ? 1u : 0u;
    const uint s0 = (c >= 3u) ? c  : 0u;
    const uint s1 = (c == 2u) ? 2u : 0u;
    const uint s2 = (c == 1u) ? 1u : 0u;

    const uint a0_ex = simd_prefix_exclusive_sum(a0);
    const uint a1_ex = simd_prefix_exclusive_sum(a1);
    const uint a2_ex = simd_prefix_exclusive_sum(a2);
    const uint s0_ex = simd_prefix_exclusive_sum(s0);
    const uint s1_ex = simd_prefix_exclusive_sum(s1);
    const uint s2_ex = simd_prefix_exclusive_sum(s2);

    if (lane == 31u) {
        sg_ae_tot[0][sg] = a0_ex + a0;
        sg_ae_tot[1][sg] = a1_ex + a1;
        sg_ae_tot[2][sg] = a2_ex + a2;
        sg_sl_tot[0][sg] = s0_ex + s0;
        sg_sl_tot[1][sg] = s1_ex + s1;
        sg_sl_tot[2][sg] = s2_ex + s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint at0 = (lane < 8u) ? sg_ae_tot[0][lane] : 0u;
        const uint at1 = (lane < 8u) ? sg_ae_tot[1][lane] : 0u;
        const uint at2 = (lane < 8u) ? sg_ae_tot[2][lane] : 0u;
        const uint st0 = (lane < 8u) ? sg_sl_tot[0][lane] : 0u;
        const uint st1 = (lane < 8u) ? sg_sl_tot[1][lane] : 0u;
        const uint st2 = (lane < 8u) ? sg_sl_tot[2][lane] : 0u;

        const uint ap0 = simd_prefix_exclusive_sum(at0);
        const uint ap1 = simd_prefix_exclusive_sum(at1);
        const uint ap2 = simd_prefix_exclusive_sum(at2);
        const uint sp0 = simd_prefix_exclusive_sum(st0);
        const uint sp1 = simd_prefix_exclusive_sum(st1);
        const uint sp2 = simd_prefix_exclusive_sum(st2);

        if (lane < 8u) {
            sg_ae_off[0][lane] = ap0;
            sg_ae_off[1][lane] = ap1;
            sg_ae_off[2][lane] = ap2;
            sg_sl_off[0][lane] = sp0;
            sg_sl_off[1][lane] = sp1;
            sg_sl_off[2][lane] = sp2;
        }
        if (lane == 7u) {
            const uint tot_a0 = ap0 + at0;
            const uint tot_a1 = ap1 + at1;
            const uint tot_a2 = ap2 + at2;
            const uint tot_s0 = sp0 + st0;
            const uint tot_s1 = sp1 + st1;
            const uint tot_s2 = sp2 + st2;

            tier_ae_base[0] = 0u;
            tier_ae_base[1] = tot_a0;
            tier_ae_base[2] = tot_a0 + tot_a1;
            tier_sl_base[0] = 0u;
            tier_sl_base[1] = tot_s0;
            tier_sl_base[2] = tot_s0 + tot_s1;

            const uint tot_act = tot_a0 + tot_a1 + tot_a2;
            const uint tot_cnt = tot_s0 + tot_s1 + tot_s2;
            num_active_experts[0] = tot_act;
            exp_offsets[tot_act]  = tot_cnt;
            indirect_args[0] = 1u;  indirect_args[1] = 64u;     indirect_args[2] = tot_act;
            indirect_args[3] = 64u; indirect_args[4] = tot_act; indirect_args[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c > 0u) {
        uint ae, slot_base;
        if (c >= 3u) {
            ae        = tier_ae_base[0] + sg_ae_off[0][sg] + a0_ex;
            slot_base = tier_sl_base[0] + sg_sl_off[0][sg] + s0_ex;
        } else if (c == 2u) {
            ae        = tier_ae_base[1] + sg_ae_off[1][sg] + a1_ex;
            slot_base = tier_sl_base[1] + sg_sl_off[1][sg] + s1_ex;
        } else {
            ae        = tier_ae_base[2] + sg_ae_off[2][sg] + a2_ex;
            slot_base = tier_sl_base[2] + sg_sl_off[2][sg] + s2_ex;
        }
        active_experts[ae] = tid;
        exp_offsets[ae]    = slot_base;
        atomic_store_explicit(&cursors[tid], slot_base, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: Parallel scatter of original slot IDs `ts = tok * 8 + k_slot` into sorted_slots[].
    if (tid < total_slots) {
        const uint e = raw_exp[tid];
        if (e < Q4_MOE_EXPERTS) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = tid;
        }
    }
}

// ============================================================================
// 2. Zero-SRAM Cross-Stream Q4 g64 Gate + Up + SwiGLU (`cnt = 1..32`)
//    Dispatch (Direct):   grid = (1, 128, min(T * 8, 256)), TG = (32, 2, 1)
//    Dispatch (Indirect): indirect_args[0..2],              TG = (32, 2, 1)
//
//    0 B SRAM, 0 barriers, 100% occupancy on Apple7 & Apple9!
//    Compile-time unrolled register accumulators (zero stack spill!).
// ============================================================================
kernel void qwen4_oxil_gu_pack256_affine(
    const device bfloat*   X                  [[buffer(0)]],
    const device uint32_t* active_experts     [[buffer(1)]],
    const device uint32_t* exp_offsets        [[buffer(2)]],
    const device uint32_t* sorted_slots       [[buffer(3)]],
    const device uint32_t* num_active_experts [[buffer(4)]],
    const device uint32_t* Wg                 [[buffer(5)]],
    const device bfloat*   Sg                 [[buffer(6)]],
    const device bfloat*   Bg                 [[buffer(7)]],
    const device uint32_t* Wu                 [[buffer(8)]],
    const device bfloat*   Su                 [[buffer(9)]],
    const device bfloat*   Bu                 [[buffer(10)]],
    device bfloat*         H                  [[buffer(11)]],
    constant ZincParams&   params             [[buffer(12)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const Q4Affine gate_meta{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(params.flags, Q4_UP)};
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    const uint ae = tgpig.z;
    if (ae >= num_active_experts[0]) {
        return;
    }
    const uint row0 = tgpig.y * 8u + sg * 4u;
    if (row0 >= M) {
        return;
    }

    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];
    const uint end    = exp_offsets[ae + 1u];
    const uint cnt    = end - start;

    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    const ulong base_r0 = ulong(exp_id) * M + row0;

    if (cnt == 1u) {
        const uint tok0 = sorted_slots[start] >> 3u;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        float g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
        const device bfloat* xp = X + ulong(tok0) * K + lane * 16u;
        #pragma unroll
        for (uint kb = 0u; kb < 4u; ++kb) {
            float4 xt[4];
            const float sx = q4_q4_load16_swar(xp + kb * 512u, xt);
            const uint w_off = kb * 32u + lane;
            const uint s_off = kb * 8u + (lane >> 2u);
            const ulong wo0 = (base_r0 + 0ul) * 128ul + w_off;
            const ulong so0 = (base_r0 + 0ul) * GROUPS + s_off;
            const ulong wo1 = (base_r0 + 1ul) * 128ul + w_off;
            const ulong so1 = (base_r0 + 1ul) * GROUPS + s_off;
            q4_q4_dot16_4way_swar(
                Wg2[wo0], Wu2[wo0], Wg2[wo1], Wu2[wo1], xt,
                gate_meta.load(so0), up_meta.load(so0),
                gate_meta.load(so1), up_meta.load(so1),
                sx, g0, u0, g1, u1
            );
            const ulong wo2 = (base_r0 + 2ul) * 128ul + w_off;
            const ulong so2 = (base_r0 + 2ul) * GROUPS + s_off;
            const ulong wo3 = (base_r0 + 3ul) * 128ul + w_off;
            const ulong so3 = (base_r0 + 3ul) * GROUPS + s_off;
            q4_q4_dot16_4way_swar(
                Wg2[wo2], Wu2[wo2], Wg2[wo3], Wu2[wo3], xt,
                gate_meta.load(so2), up_meta.load(so2),
                gate_meta.load(so3), up_meta.load(so3),
                sx, g2, u2, g3, u3
            );
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
        g2 = simd_sum(g2); u2 = simd_sum(u2); g3 = simd_sum(g3); u3 = simd_sum(u3);
        if (lane == 0u) {
            const ulong ob = ulong(start) * M + row0;
            H[ob + 0u] = ox_bf16_swiglu(g0, u0);
            H[ob + 1u] = ox_bf16_swiglu(g1, u1);
            H[ob + 2u] = ox_bf16_swiglu(g2, u2);
            H[ob + 3u] = ox_bf16_swiglu(g3, u3);
        }
        return;
    }

    if (cnt == 2u) {
        const uint tok0 = sorted_slots[start]      >> 3u;
        const uint tok1 = sorted_slots[start + 1u] >> 3u;
        const device bfloat* x0p = X + ulong(tok0) * K + lane * 16u;
        const device bfloat* x1p = X + ulong(tok1) * K + lane * 16u;
        for (uint rp = 0u; rp < 4u; rp += 2u) {
            const ulong br0 = base_r0 + ulong(rp);
            const ulong br1 = br0 + 1ul;
            float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
            float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;
            #pragma unroll
            for (uint kb = 0u; kb < 4u; ++kb) {
                float4 xt0[4], xt1[4];
                const float s0 = q4_q4_load16_swar(x0p + kb * 512u, xt0);
                const float s1 = q4_q4_load16_swar(x1p + kb * 512u, xt1);
                const uint w_off = kb * 32u + lane;
                const uint s_off = kb * 8u + (lane >> 2u);
                const ulong wo0 = br0 * 128ul + w_off;
                const ulong so0 = br0 * GROUPS + s_off;
                const ulong wo1 = br1 * 128ul + w_off;
                const ulong so1 = br1 * GROUPS + s_off;
                const uint2 wg0 = Wg2[wo0], wu0 = Wu2[wo0], wg1 = Wg2[wo1], wu1 = Wu2[wo1];
                q4_q4_dot16_x2_swar(wg0, xt0, s0, xt1, s1, gate_meta.load(so0), g0_0, g0_1);
                q4_q4_dot16_x2_swar(wu0, xt0, s0, xt1, s1, up_meta.load(so0),   u0_0, u0_1);
                q4_q4_dot16_x2_swar(wg1, xt0, s0, xt1, s1, gate_meta.load(so1), g1_0, g1_1);
                q4_q4_dot16_x2_swar(wu1, xt0, s0, xt1, s1, up_meta.load(so1),   u1_0, u1_1);
            }
            g0_0 = simd_sum(g0_0); u0_0 = simd_sum(u0_0); g1_0 = simd_sum(g1_0); u1_0 = simd_sum(u1_0);
            g0_1 = simd_sum(g0_1); u0_1 = simd_sum(u0_1); g1_1 = simd_sum(g1_1); u1_1 = simd_sum(u1_1);
            if (lane == 0u) {
                const ulong ob0 = ulong(start)      * M + row0 + rp;
                const ulong ob1 = ulong(start + 1u) * M + row0 + rp;
                H[ob0]      = ox_bf16_swiglu(g0_0, u0_0);
                H[ob0 + 1u] = ox_bf16_swiglu(g1_0, u1_0);
                H[ob1]      = ox_bf16_swiglu(g0_1, u0_1);
                H[ob1 + 1u] = ox_bf16_swiglu(g1_1, u1_1);
            }
        }
        return;
    }

    // cnt >= 3: Compile-time unrolled register accumulators (ZERO stack spill!).
    // Specializes cnt <= 4 (8 accum regs) and chunks larger cnt by 8 (16 accum regs;
    // 2 KiB row stays 100% L1-resident across chunks -> 1.00x DRAM reads for cnt=1..32!).
    const device ushort4* X4 = reinterpret_cast<const device ushort4*>(X);
    if (cnt <= 4u) {
        for (uint rr = 0u; rr < 4u; ++rr) {
            ox_gu_row_chunk<4u>(X4, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0 + ulong(rr), row0 + rr, start, cnt, lane);
        }
    } else {
        for (uint rr = 0u; rr < 4u; ++rr) {
            const ulong base_r = base_r0 + ulong(rr);
            for (uint base = 0u; base < cnt; base += 8u) {
                const uint chunk = min(8u, cnt - base);
                if (chunk <= 4u) {
                    ox_gu_row_chunk<4u>(X4, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r, row0 + rr, start + base, chunk, lane);
                } else {
                    ox_gu_row_chunk<8u>(X4, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r, row0 + rr, start + base, chunk, lane);
                }
            }
        }
    }
}

// ============================================================================
// 3. Zero-SRAM Cross-Stream Q4 g64 Down Projection (`cnt = 1..32`)
//    Dispatch (Direct):   grid = (64, min(T * 8, 256), 1), TG = (32, 2, 1)
//    Dispatch (Indirect): indirect_args[3..5],             TG = (32, 2, 1)
//
//    0 B SRAM, 0 barriers, 16 rows/SG (32 rows/TG), 100% occupancy!
//    - cnt == 1..2: loads H[512] ONCE into registers, reuses across 16 rows/SG.
//    - cnt >= 3: loads Wd[row] ONCE into registers, 2-token unrolled loop over
//                contiguous H[start..start+cnt] in L1 cache (hides simd_sum latency!).
// ============================================================================
kernel void qwen4_oxil_down_pack256_q4(
    const device bfloat*   H                  [[buffer(0)]],
    const device uint32_t* active_experts     [[buffer(1)]],
    const device uint32_t* exp_offsets        [[buffer(2)]],
    const device uint32_t* sorted_slots       [[buffer(3)]],
    const device uint32_t* num_active_experts [[buffer(4)]],
    const device uint32_t* Wd                 [[buffer(5)]],
    const device bfloat*   Sd                 [[buffer(6)]],
    const device bfloat*   Bd                 [[buffer(7)]],
    device bfloat*         D_part             [[buffer(8)]],
    constant ZincParams&   params             [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    constexpr uint K = Q4_MOE_INTER;
    constexpr uint N = Q4_HIDDEN_SIZE;
    constexpr uint GROUPS = 8u;
    constexpr uint RPS = 16u;

    const uint ae = tgpig.y;
    if (ae >= num_active_experts[0]) {
        return;
    }
    const uint row0 = tgpig.x * 32u + sg * RPS;
    if (row0 >= N) {
        return;
    }

    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];
    const uint end    = exp_offsets[ae + 1u];
    const uint cnt    = end - start;

    const uint g = lane >> 2u;
    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);

    if (cnt == 1u) {
        const uint ts0 = sorted_slots[start];
        float4 xt0[4];
        const float sx0 = q4_q4_load16_swar(H + ulong(start) * K + lane * 16u, xt0);
        device bfloat* dst0 = D_part + ulong(ts0) * N + row0;
        const ulong base0 = ulong(exp_id) * N + row0;
        for (uint r = 0u; r < RPS; r += 4u) {
            const uint2 w0 = Wd2[(base0 + r + 0u) * 32ul + lane];
            const uint2 w1 = Wd2[(base0 + r + 1u) * 32ul + lane];
            const uint2 w2 = Wd2[(base0 + r + 2u) * 32ul + lane];
            const uint2 w3 = Wd2[(base0 + r + 3u) * 32ul + lane];
            const float2 sb0 = down_meta.load((base0 + r + 0u) * GROUPS + g);
            const float2 sb1 = down_meta.load((base0 + r + 1u) * GROUPS + g);
            const float2 sb2 = down_meta.load((base0 + r + 2u) * GROUPS + g);
            const float2 sb3 = down_meta.load((base0 + r + 3u) * GROUPS + g);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            q4_q4_dot16_4way_swar(w0, w1, w2, w3, xt0, sb0, sb1, sb2, sb3, sx0, d0, d1, d2, d3);
            d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
            if (lane == 0u) {
                q4_st_bf16x4(dst0 + r, float4(d0, d1, d2, d3));
            }
        }
        return;
    }

    if (cnt == 2u) {
        const uint ts0 = sorted_slots[start];
        const uint ts1 = sorted_slots[start + 1u];
        float4 xt0[4], xt1[4];
        const float sx0 = q4_q4_load16_swar(H + ulong(start)      * K + lane * 16u, xt0);
        const float sx1 = q4_q4_load16_swar(H + ulong(start + 1u) * K + lane * 16u, xt1);
        device bfloat* dst0 = D_part + ulong(ts0) * N + row0;
        device bfloat* dst1 = D_part + ulong(ts1) * N + row0;
        const ulong base0 = ulong(exp_id) * N + row0;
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
                q4_st_bf16x4(dst0 + r, float4(a0, a1, a2, a3));
                q4_st_bf16x4(dst1 + r, float4(b0, b1, b2, b3));
            }
        }
        return;
    }

    // cnt >= 3: Reads Wd[row] STRICTLY ONCE across ALL cnt tokens (1..32!) with 0 B SRAM & 0 barriers!
    // 2-token unrolled inner loop hides simd_sum latency and dual-issues FMA/dot ops.
    const device ushort4* H4 = reinterpret_cast<const device ushort4*>(H);
    const uint cnt_even = cnt & ~1u;
    for (uint r = 0u; r < RPS; ++r) {
        const ulong ri = ulong(exp_id) * N + (row0 + r);
        const ulong so = ri * GROUPS + g;
        const uint2 wv = Wd2[ri * 32ul + lane];
        const float2 sb = down_meta.load(so);
        const float sc = sb.x, bi = sb.y;

        float4 w0, w1, w2, w3;
        ox_unpack8_q4_fp16(wv.x, w0, w1);
        ox_unpack8_q4_fp16(wv.y, w2, w3);

        for (uint t = 0u; t < cnt_even; t += 2u) {
            const device ushort4* hp0 = H4 + ulong(start + t)      * 128ul + lane * 4u;
            const device ushort4* hp1 = H4 + ulong(start + t + 1u) * 128ul + lane * 4u;

            const float4 u0 = ox_u16x4_to_f4(hp0[0]), u1 = ox_u16x4_to_f4(hp0[1]);
            const float4 u2 = ox_u16x4_to_f4(hp0[2]), u3 = ox_u16x4_to_f4(hp0[3]);
            const float4 us = (u0 + u1) + (u2 + u3);
            const float sx0 = (us.x + us.y) + (us.z + us.w);
            const float q0  = (dot(w0, u0) + dot(w1, u1)) + (dot(w2, u2) + dot(w3, u3));

            const float4 v0 = ox_u16x4_to_f4(hp1[0]), v1 = ox_u16x4_to_f4(hp1[1]);
            const float4 v2 = ox_u16x4_to_f4(hp1[2]), v3 = ox_u16x4_to_f4(hp1[3]);
            const float4 vs = (v0 + v1) + (v2 + v3);
            const float sx1 = (vs.x + vs.y) + (vs.z + vs.w);
            const float q1  = (dot(w0, v0) + dot(w1, v1)) + (dot(w2, v2) + dot(w3, v3));

            const float d0 = simd_sum(fma(sc, q0, bi * sx0));
            const float d1 = simd_sum(fma(sc, q1, bi * sx1));
            if (lane == 0u) {
                const uint ts0 = sorted_slots[start + t];
                const uint ts1 = sorted_slots[start + t + 1u];
                D_part[ulong(ts0) * N + row0 + r] = bfloat(d0);
                D_part[ulong(ts1) * N + row0 + r] = bfloat(d1);
            }
        }
        if ((cnt & 1u) != 0u) {
            const uint t = cnt_even;
            const device ushort4* hp = H4 + ulong(start + t) * 128ul + lane * 4u;
            const float4 x0 = ox_u16x4_to_f4(hp[0]), x1 = ox_u16x4_to_f4(hp[1]);
            const float4 x2 = ox_u16x4_to_f4(hp[2]), x3 = ox_u16x4_to_f4(hp[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float sx = (xs.x + xs.y) + (xs.z + xs.w);
            const float qdot = (dot(w0, x0) + dot(w1, x1)) + (dot(w2, x2) + dot(w3, x3));
            const float d = simd_sum(fma(sc, qdot, bi * sx));
            if (lane == 0u) {
                const uint ts = sorted_slots[start + t];
                D_part[ulong(ts) * N + row0 + r] = bfloat(d);
            }
        }
    }
}

// ============================================================================
// 4. Vectorized 8-Expert Weighted Sum + Optional Shared Expert Add
//    Dispatch: grid = (2, T, 1), TG = (256, 1, 1)
//    Exact binary-tree sum matching `qwen4_zinc_v3_down_pairs` bit-for-bit.
// ============================================================================
kernel void qwen4_oxil_reduce_bf16(
    const device bfloat* D_part   [[buffer(0)]],
    const device float*  scores   [[buffer(1)]],
    const device bfloat* shared_y [[buffer(2)]],
    const device float*  shgate   [[buffer(3)]],
    device bfloat*       Y        [[buffer(4)]],
    constant ZincParams& params   [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]]
) {
    const uint tok  = tgpig.y;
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
    if ((params.flags & OX_FLAG_ADD_SHARED) != 0u) {
        const float4 sy = q4_ld_bf16x4(shared_y + y_off);
        if ((params.flags & OX_FLAG_SHARED_PREGATED) != 0u) {
            tot += sy;
        } else {
            tot = fma(shgate[tok], sy, tot);
        }
    }
    q4_st_bf16x4(Y + y_off, tot);
}
