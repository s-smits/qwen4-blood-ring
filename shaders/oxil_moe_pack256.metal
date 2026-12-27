#include "common.h"

#pragma clang fp reassociate(off)

// ============================================================================
// OXIL 1-TG Cross-Stream MoE Route-Pack & Count-Specialized Q4 g64 Kernels
// Metal 3.2, Apple7-compatible (zero Apple9-only bfloat MMA or Metal 4 ops).
//
// Targets M_tot = T <= 32 (T * 8 <= 256 active slots) for Qwen4-35B-A3B:
//   H = 2048, NI = 512, NE = 256, TOPK = 8, Q4 g64 (GROUPS_GU=32, GROUPS_DN=8).
//
// Architecture (Zero-SRAM, Zero-Barrier, LPT-Ordered, Count-Specialized PSOs):
//   1. `qwen4_oxil_route_pack_256`:
//        1-TG (256 threads = 8 SGs), register-only exact BF16 softmax + top-8
//        + parallel 256-bin histogram / 3-tier LPT prefix-sum / scatter:
//          Tier 0 (cnt >= 3): active_experts[0 .. base1-1]
//          Tier 1 (cnt == 2): active_experts[base1 .. base2-1]
//          Tier 2 (cnt == 1): active_experts[base2 .. tot_act-1]
//        Emits per-tier indirect dispatch args (18 uints = 72 B) and tier bases
//        in num_active_experts[0..3] with zero extra GPU sync.
//   2. `qwen4_oxil_gu_pack256_{m3,c2,c1}`:
//        1-row/SG fused Wg+Wu (2 DRAM streams/SG, 1x X loads, ~20-32 regs,
//        1-reg early raw affine24 prefetch, zero mid-kernel simd_sum drain,
//        1 weight pass for cnt <= 4), TG=(32,2,1).
//   3. `qwen4_oxil_down_pack256_{m3,c2,c1}`:
//        4-row/SG 4-way interleaved SWAR FMA (`maxTG=1024`, 1-reg early raw
//        affine24 prefetch, single-unpack m3 loop across arbitrary cnt),
//        TG=(32,4,1) for c1 (16 rows/TG) and TG=(32,2,1) for c2/m3 (8 rows/TG).
//   4. `qwen4_oxil_reduce_bf16`:
//        Vectorized float4 8-expert binary-tree weighted sum + optional shared_y add.
//
// Apple7 safety: all TG fences use uniform `threadgroup_barrier(mem_flags::mem_threadgroup)`.
// ============================================================================

constant constexpr uint OX_FLAG_NORM_TOPK       = 1u << 0u;
constant constexpr uint OX_FLAG_ADD_SHARED      = 1u << 1u;
constant constexpr uint OX_FLAG_SHARED_PREGATED = 1u << 3u;

// ============================================================================
// File-Local Helpers (`ox_*`)
// ============================================================================

static inline bfloat ox_bf16_swiglu(float g, float u) {
    #pragma clang fp contract(off)
    const float gr = float(bfloat(g));
    const float ur = float(bfloat(u));
    return bfloat((gr * precise::divide(1.0f, 1.0f + precise::exp(-gr))) * ur);
}

// 128-bit aligned load of 8 BF16 elements -> two float4 vectors (halves LDG instructions on Apple7).
static inline void ox_ld_bf16x8(const device bfloat* p, thread float4& v0, thread float4& v1) {
    const uint4 q = *reinterpret_cast<const device uint4*>(p);
    v0 = q4_u16x4_to_f4(as_type<ushort4>(q.xy));
    v1 = q4_u16x4_to_f4(as_type<ushort4>(q.zw));
}

static inline float ox_load16_swar(const device bfloat* p, thread float4* xv) {
    #pragma clang fp reassociate(off)
    ox_ld_bf16x8(p + 0u, xv[0], xv[1]);
    ox_ld_bf16x8(p + 8u, xv[2], xv[3]);
    float s = (xv[0].x + xv[0].y) + (xv[0].z + xv[0].w);
    s += (xv[1].x + xv[1].y) + (xv[1].z + xv[1].w);
    s += (xv[2].x + xv[2].y) + (xv[2].z + xv[2].w);
    s += (xv[3].x + xv[3].y) + (xv[3].z + xv[3].w);
    return s;
}

// Zero-I2F Apple7 half2 SWAR unpack of 8 Q4 nibbles into 2 half4 vectors (half the regs of float4).
static inline void ox_unpack8_half(uint32_t w, thread half4& q0, thread half4& q1) {
    const half2 h04 = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 h15 = as_type<half2>(((w >> 4u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 h26 = as_type<half2>(((w >> 8u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 h37 = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    q0 = half4(h04.x, h15.x, h26.x, h37.x);
    q1 = half4(h04.y, h15.y, h26.y, h37.y);
}

// 1-register raw affine metadata prefetch (issues s+b DRAM loads alongside w, decodes just-in-time).
struct OxAffineRaw {
    uint raw;
};

static inline OxAffineRaw ox_meta_prefetch(Q4Affine meta, ulong i) {
    if (!meta.packed) {
        const uint s = reinterpret_cast<const device ushort*>(meta.s)[i];
        const uint b = reinterpret_cast<const device ushort*>(meta.b)[i];
        return OxAffineRaw{s | (b << 16u)};
    }
    const uint code = reinterpret_cast<const device ushort*>(meta.s)[i];
    const uint lo = reinterpret_cast<const device uchar*>(meta.b)[i];
    return OxAffineRaw{code | (lo << 16u)};
}

static inline float2 ox_meta_decode(Q4Affine meta, OxAffineRaw r) {
    if (!meta.packed) {
        return as_type<float2>(uint2(r.raw & 0xFFFFu, r.raw >> 16u) << 16u);
    }
    const uint code = r.raw & 0xFFFFu;
    const uint lo = (r.raw >> 16u) & 0xFFu;
    const uint scale = (code & 0x8000u) | (0x3a80u + (code & 0x3ffu));
    const uint bias = ((code & 0x4000u) << 1u) | (0x3400u + ((code >> 2u) & 0xf00u) + lo);
    return as_type<float2>(uint2(scale, bias) << 16u);
}

// 2-way interleaved 8-element SWAR dot from pre-unpacked half4 weights (0-ULP sequential order).
static inline void ox_dot8_2way_u(
    half4 a0, half4 a1, half4 b0, half4 b1,
    float4 x0, float4 x1,
    thread float& s0, thread float& s1
) {
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float x = x0[i];
        s0 = fma(float(a0[i]), x, s0); s1 = fma(float(b0[i]), x, s1);
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float x = x1[i];
        s0 = fma(float(a1[i]), x, s0); s1 = fma(float(b1[i]), x, s1);
    }
}

// 2-way interleaved 8-element SWAR dot (0-ULP sequential order, 8 live unpack regs).
static inline void ox_dot8_2way(
    uint32_t wa, uint32_t wb, float4 x0, float4 x1,
    thread float& s0, thread float& s1
) {
    half4 a0, a1, b0, b1;
    ox_unpack8_half(wa, a0, a1);
    ox_unpack8_half(wb, b0, b1);
    ox_dot8_2way_u(a0, a1, b0, b1, x0, x1, s0, s1);
}

// 4-way interleaved 8-element SWAR dot (0-ULP sequential order, 16 live unpack regs).
static inline void ox_dot8_4way(
    half4 a0, half4 a1, half4 b0, half4 b1, half4 c0, half4 c1, half4 d0, half4 d1,
    float4 x0, float4 x1,
    thread float& s0, thread float& s1, thread float& s2, thread float& s3
) {
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float x = x0[i];
        s0 = fma(float(a0[i]), x, s0); s1 = fma(float(b0[i]), x, s1);
        s2 = fma(float(c0[i]), x, s2); s3 = fma(float(d0[i]), x, s3);
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float x = x1[i];
        s0 = fma(float(a1[i]), x, s0); s1 = fma(float(b1[i]), x, s1);
        s2 = fma(float(c1[i]), x, s2); s3 = fma(float(d1[i]), x, s3);
    }
}

// Singleton (cnt == 1) 1-row/SG fused Wg+Wu Q4 GU:
// 2 DRAM streams/SG (Wg + Wu), 1x X loads, 1-reg early affine24 prefetch, ~20 live regs (maxTG=1024),
// zero mid-kernel simd_sum drain, 0-ULP exact.
static inline void ox_gu_1row_c1(
    const device bfloat*   X,
    const device uint2*    Wg2, Q4Affine gate_meta,
    const device uint2*    Wu2, Q4Affine up_meta,
    const device uint32_t* sorted_slots,
    device bfloat*         H,
    ulong base_r, uint row, uint pos_base, uint lane
) {
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    const uint tok = sorted_slots[pos_base] >> 3u;
    const uint x_off = tok * K + lane * 16u;
    const device uint2* wg_p = Wg2 + base_r * 128ul + lane;
    const device uint2* wu_p = Wu2 + base_r * 128ul + lane;
    const ulong s0_base = base_r * GROUPS + (lane >> 2u);

    float g = 0.0f, u = 0.0f;
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint k32 = kb * 32u;
        const uint2 wg = wg_p[k32], wu = wu_p[k32];
        const ulong so = s0_base + kb * 8u;
        const OxAffineRaw rg = ox_meta_prefetch(gate_meta, so);
        const OxAffineRaw ru = ox_meta_prefetch(up_meta,   so);
        const uint k_off = kb * 512u;

        float4 x0, x1;
        ox_ld_bf16x8(X + (x_off + k_off), x0, x1);
        float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
        float qg = 0.0f, qu = 0.0f;
        ox_dot8_2way(wg.x, wu.x, x0, x1, qg, qu);

        float4 x2, x3;
        ox_ld_bf16x8(X + (x_off + k_off + 8u), x2, x3);
        sx += (x2.x + x2.y) + (x2.z + x2.w);
        sx += (x3.x + x3.y) + (x3.z + x3.w);
        ox_dot8_2way(wg.y, wu.y, x2, x3, qg, qu);

        const float2 sbg = ox_meta_decode(gate_meta, rg);
        const float2 sbu = ox_meta_decode(up_meta,   ru);
        g += fma(sbg.x, qg, sbg.y * sx);
        u += fma(sbu.x, qu, sbu.y * sx);
    }
    const float vg = simd_sum(g), vu = simd_sum(u);
    if (lane == 0u) {
        H[ulong(pos_base) * M + row] = ox_bf16_swiglu(vg, vu);
    }
}

// 1-row/SG fused Wg+Wu Q4 GU for `c2` and `m3` (`cnt <= 4` in one weight pass, unrolled for zero spill):
// half the live registers of 2-row/SG + 2x threadgroup parallelism for small expert counts.
template <uint MAX_C, bool EXACT = true>
static inline void ox_gu_1row_multi(
    const device bfloat*   X,
    const device uint2*    Wg2, Q4Affine gate_meta,
    const device uint2*    Wu2, Q4Affine up_meta,
    const device uint32_t* sorted_slots,
    device bfloat*         H,
    ulong base_r, uint row, uint pos_base, uint chunk, uint lane
) {
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    uint  x_off[MAX_C];
    float g[MAX_C], u[MAX_C];
    #pragma unroll
    for (uint t = 0u; t < MAX_C; ++t) {
        const uint tok = (EXACT || t < chunk) ? (sorted_slots[pos_base + t] >> 3u) : 0u;
        x_off[t] = tok * K + lane * 16u;
        g[t] = 0.0f; u[t] = 0.0f;
    }

    const device uint2* wg_p = Wg2 + base_r * 128ul + lane;
    const device uint2* wu_p = Wu2 + base_r * 128ul + lane;
    const ulong s0_base = base_r * GROUPS + (lane >> 2u);

    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint k32 = kb * 32u;
        const uint2 wg = wg_p[k32], wu = wu_p[k32];
        const ulong so = s0_base + kb * 8u;
        const OxAffineRaw rg = ox_meta_prefetch(gate_meta, so);
        const OxAffineRaw ru = ox_meta_prefetch(up_meta,   so);
        const uint k_off = kb * 512u;

        half4 gx0, gx1, ux0, ux1, gy0, gy1, uy0, uy1;
        ox_unpack8_half(wg.x, gx0, gx1); ox_unpack8_half(wu.x, ux0, ux1);
        ox_unpack8_half(wg.y, gy0, gy1); ox_unpack8_half(wu.y, uy0, uy1);
        const float2 sbg = ox_meta_decode(gate_meta, rg);
        const float2 sbu = ox_meta_decode(up_meta,   ru);

        #pragma unroll
        for (uint t = 0u; t < MAX_C; ++t) {
            if (!EXACT && t >= chunk) break;
            float4 xt[4];
            const float sx = ox_load16_swar(X + (x_off[t] + k_off), xt);
            float qg = 0.0f, qu = 0.0f;
            ox_dot8_2way_u(gx0, gx1, ux0, ux1, xt[0], xt[1], qg, qu);
            ox_dot8_2way_u(gy0, gy1, uy0, uy1, xt[2], xt[3], qg, qu);
            g[t] += fma(sbg.x, qg, sbg.y * sx);
            u[t] += fma(sbu.x, qu, sbu.y * sx);
        }
    }

    #pragma unroll
    for (uint t = 0u; t < MAX_C; ++t) {
        if (!EXACT && t >= chunk) break;
        const float vg = simd_sum(g[t]), vu = simd_sum(u[t]);
        if (lane == 0u) {
            H[ulong(pos_base + t) * M + row] = ox_bf16_swiglu(vg, vu);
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
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    float ld[2][4];
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
        const float4 v = q4_ld_bf16x4(row_logits + (s * 32u + lane) * 4u);
        ld[s][0] = v.x; ld[s][1] = v.y; ld[s][2] = v.z; ld[s][3] = v.w;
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
// 1. Single-TG Cross-Stream Route + 3-Tier LPT Expert Bucketing (`T <= 32`)
//    Dispatch: grid = (1, 1, 1), TG = (256, 1, 1) (8 SGs)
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
    #pragma clang fp contract(off)
    const uint T = params.num_tokens;
    if (T == 0u || T > 32u) {
        if (tid == 0u) {
            num_active_experts[0] = 0u;
            num_active_experts[1] = 0u;
            num_active_experts[2] = 0u;
            num_active_experts[3] = 0u;
            exp_offsets[0] = 0u;
            #pragma unroll
            for (uint i = 0u; i < 18u; ++i) indirect_args[i] = 0u;
        }
        return;
    }

    const uint total_slots = T * Q4_MOE_TOPK;
    const bool norm_topk = (params.flags & OX_FLAG_NORM_TOPK) != 0u;

    threadgroup uint raw_exp[256];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_ae_tot[3][8], sg_ae_off[3][8];
    threadgroup uint sg_sl_tot[3][8], sg_sl_off[3][8];
    threadgroup uint tier_ae_base[3], tier_sl_base[3];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    for (uint tok = sg; tok < T; tok += 8u) {
        uint sel_i[8];
        float sel_p[8];
        ox_exact_topk8(logits + ulong(tok) * Q4_MOE_EXPERTS, lane, sel_i, sel_p);
        if (lane == 0u) {
            if (norm_topk) {
                float total = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) total += sel_p[j];
                const float denom = float(bfloat(total));
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    raw_exp[tok * 8u + j] = sel_i[j];
                    out_scores[tok * 8u + j] = float(bfloat(precise::divide(sel_p[j], denom)));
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

    if (tid < total_slots) {
        const uint e = raw_exp[tid];
        if (e < Q4_MOE_EXPERTS) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
        sg_ae_tot[0][sg] = a0_ex + a0; sg_ae_tot[1][sg] = a1_ex + a1; sg_ae_tot[2][sg] = a2_ex + a2;
        sg_sl_tot[0][sg] = s0_ex + s0; sg_sl_tot[1][sg] = s1_ex + s1; sg_sl_tot[2][sg] = s2_ex + s2;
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
            sg_ae_off[0][lane] = ap0; sg_ae_off[1][lane] = ap1; sg_ae_off[2][lane] = ap2;
            sg_sl_off[0][lane] = sp0; sg_sl_off[1][lane] = sp1; sg_sl_off[2][lane] = sp2;
        }
        if (lane == 7u) {
            const uint tot_a0 = ap0 + at0, tot_a1 = ap1 + at1, tot_a2 = ap2 + at2;
            const uint tot_s0 = sp0 + st0, tot_s1 = sp1 + st1, tot_s2 = sp2 + st2;
            const uint base1 = tot_a0;
            const uint base2 = tot_a0 + tot_a1;
            tier_ae_base[0] = 0u; tier_ae_base[1] = base1; tier_ae_base[2] = base2;
            tier_sl_base[0] = 0u; tier_sl_base[1] = tot_s0; tier_sl_base[2] = tot_s0 + tot_s1;

            const uint tot_act = base2 + tot_a2;
            num_active_experts[0] = tot_act;
            num_active_experts[1] = base1;
            num_active_experts[2] = base2;
            num_active_experts[3] = tot_a0;
            exp_offsets[tot_act]  = tot_s0 + tot_s1 + tot_s2;

            // GU m3/c2/c1: 1 row/SG (256 TGs x 2 SGs = 512 rows)
            // Down m3/c2 : 4 rows/SG (256 TGs x 2 SGs x 4 = 2048 rows)
            // Down c1    : 4 rows/SG (128 TGs x 4 SGs x 4 = 2048 rows)
            indirect_args[0]  = 1u;   indirect_args[1]  = 256u;   indirect_args[2]  = tot_a0;
            indirect_args[3]  = 256u; indirect_args[4]  = tot_a0; indirect_args[5]  = 1u;
            indirect_args[6]  = 1u;   indirect_args[7]  = 256u;   indirect_args[8]  = tot_a1;
            indirect_args[9]  = 256u; indirect_args[10] = tot_a1; indirect_args[11] = 1u;
            indirect_args[12] = 1u;   indirect_args[13] = 256u;   indirect_args[14] = tot_a2;
            indirect_args[15] = 128u; indirect_args[16] = tot_a2; indirect_args[17] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c > 0u) {
        const uint tier = (c >= 3u) ? 0u : ((c == 2u) ? 1u : 2u);
        const uint a_ex = (c >= 3u) ? a0_ex : ((c == 2u) ? a1_ex : a2_ex);
        const uint s_ex = (c >= 3u) ? s0_ex : ((c == 2u) ? s1_ex : s2_ex);
        const uint ae = tier_ae_base[tier] + sg_ae_off[tier][sg] + a_ex;
        const uint slot_base = tier_sl_base[tier] + sg_sl_off[tier][sg] + s_ex;
        active_experts[ae] = tid;
        exp_offsets[ae]    = slot_base;
        atomic_store_explicit(&cursors[tid], slot_base, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < total_slots) {
        const uint e = raw_exp[tid];
        if (e < Q4_MOE_EXPERTS) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = tid;
        }
    }
}

// ============================================================================
// 2. Count-Specialized Zero-SRAM Q4 g64 Gate + Up + SwiGLU (`c1`, `c2`, `m3`)
//    Dispatch (Indirect): indirect_args[{48,24,0}B], TG = (32, 2, 1) (1 row/SG, 2 rows/TG)
// ============================================================================
template <uint TIER>
static inline void ox_gu_entry(
    const device bfloat*   X,
    const device uint32_t* active_experts,
    const device uint32_t* exp_offsets,
    const device uint32_t* sorted_slots,
    const device uint32_t* num_active_experts,
    const device uint32_t* Wg,
    const device bfloat*   Sg,
    const device bfloat*   Bg,
    const device uint32_t* Wu,
    const device bfloat*   Su,
    const device bfloat*   Bu,
    device bfloat*         H,
    uint flags,
    uint3 tgpig, uint sg, uint lane
) {
    const Q4Affine gate_meta{Sg, Bg, q4_packed(flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(flags, Q4_UP)};
    constexpr uint M = Q4_MOE_INTER;

    const uint ae_base = (TIER == 0u) ? 0u : ((TIER == 2u) ? num_active_experts[1] : num_active_experts[2]);
    const uint ae = ae_base + tgpig.z;
    const uint row = tgpig.y * 2u + sg;
    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];
    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    const ulong base_r = ulong(exp_id) * M + row;

    if (TIER == 1u) {
        ox_gu_1row_c1(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r, row, start, lane);
    } else if (TIER == 2u) {
        ox_gu_1row_multi<2u, true>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r, row, start, 2u, lane);
    } else {
        const uint cnt = exp_offsets[ae + 1u] - start;
        if (cnt == 3u) {
            ox_gu_1row_multi<3u, true>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r, row, start, 3u, lane);
        } else if (cnt == 4u) {
            ox_gu_1row_multi<4u, true>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r, row, start, 4u, lane);
        } else {
            for (uint base = 0u; base < cnt; base += 4u) {
                ox_gu_1row_multi<4u, false>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r, row, start + base, min(4u, cnt - base), lane);
            }
        }
    }
}

#define OX_GU_KERNEL(NAME, TIER)                                                              \
kernel void NAME(                                                                             \
    const device bfloat*   X                  [[buffer(0)]],                                  \
    const device uint32_t* active_experts     [[buffer(1)]],                                  \
    const device uint32_t* exp_offsets        [[buffer(2)]],                                  \
    const device uint32_t* sorted_slots       [[buffer(3)]],                                  \
    const device uint32_t* num_active_experts [[buffer(4)]],                                  \
    const device uint32_t* Wg                 [[buffer(5)]],                                  \
    const device bfloat*   Sg                 [[buffer(6)]],                                  \
    const device bfloat*   Bg                 [[buffer(7)]],                                  \
    const device uint32_t* Wu                 [[buffer(8)]],                                  \
    const device bfloat*   Su                 [[buffer(9)]],                                  \
    const device bfloat*   Bu                 [[buffer(10)]],                                 \
    device bfloat*         H                  [[buffer(11)]],                                 \
    constant ZincParams&   params             [[buffer(12)]],                                 \
    uint3 tgpig [[threadgroup_position_in_grid]],                                             \
    uint  sg    [[simdgroup_index_in_threadgroup]],                                           \
    uint  lane  [[thread_index_in_simdgroup]]                                                 \
) {                                                                                           \
    ox_gu_entry<TIER>(X, active_experts, exp_offsets, sorted_slots, num_active_experts,       \
                      Wg, Sg, Bg, Wu, Su, Bu, H, params.flags, tgpig, sg, lane);              \
}

OX_GU_KERNEL(qwen4_oxil_gu_pack256_c1, 1u)
OX_GU_KERNEL(qwen4_oxil_gu_pack256_c2, 2u)
OX_GU_KERNEL(qwen4_oxil_gu_pack256_m3, 0u)

// ============================================================================
// 3. Count-Specialized Zero-SRAM Q4 g64 Down Projection (`c1`, `c2`, `m3`)
//    Dispatch (Indirect): indirect_args[{60,36,12}B]
//      c1   : TG = (32, 4, 1) (4 rows/SG, 16 rows/TG, 128 TGs/expert)
//      c2/m3: TG = (32, 2, 1) (4 rows/SG,  8 rows/TG, 256 TGs/expert)
// ============================================================================
template <uint TIER>
static inline void ox_down_entry(
    const device bfloat*   H,
    const device uint32_t* active_experts,
    const device uint32_t* exp_offsets,
    const device uint32_t* sorted_slots,
    const device uint32_t* num_active_experts,
    const device uint32_t* Wd,
    const device bfloat*   Sd,
    const device bfloat*   Bd,
    device bfloat*         D_part,
    uint flags,
    uint3 tgpig, uint sg, uint lane
) {
    const Q4Affine down_meta{Sd, Bd, q4_packed(flags, Q4_DOWN)};
    constexpr uint K = Q4_MOE_INTER;
    constexpr uint N = Q4_HIDDEN_SIZE;
    constexpr uint GROUPS = 8u;

    const uint ae_base = (TIER == 0u) ? 0u : ((TIER == 2u) ? num_active_experts[1] : num_active_experts[2]);
    const uint ae = ae_base + tgpig.y;
    const uint row0 = (TIER == 1u) ? (tgpig.x * 16u + sg * 4u) : (tgpig.x * 8u + sg * 4u);
    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];
    const ulong base0 = ulong(exp_id) * N + row0;
    const device uint2* wd_p = reinterpret_cast<const device uint2*>(Wd) + base0 * 32ul + lane;
    const ulong s0_base = base0 * GROUPS + (lane >> 2u);

    const uint2 w0 = wd_p[0u], w1 = wd_p[32u], w2 = wd_p[64u], w3 = wd_p[96u];
    const OxAffineRaw rm0 = ox_meta_prefetch(down_meta, s0_base +  0ul);
    const OxAffineRaw rm1 = ox_meta_prefetch(down_meta, s0_base +  8ul);
    const OxAffineRaw rm2 = ox_meta_prefetch(down_meta, s0_base + 16ul);
    const OxAffineRaw rm3 = ox_meta_prefetch(down_meta, s0_base + 24ul);

    if (TIER == 1u) {
        const uint ts0 = sorted_slots[start];
        float4 xt0[4];
        const float sx0 = ox_load16_swar(H + ulong(start) * K + lane * 16u, xt0);
        half4 a0, a1, b0, b1, c0, c1, d0, d1;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        ox_unpack8_half(w0.x, a0, a1); ox_unpack8_half(w1.x, b0, b1);
        ox_unpack8_half(w2.x, c0, c1); ox_unpack8_half(w3.x, d0, d1);
        ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, xt0[0], xt0[1], s0, s1, s2, s3);

        ox_unpack8_half(w0.y, a0, a1); ox_unpack8_half(w1.y, b0, b1);
        ox_unpack8_half(w2.y, c0, c1); ox_unpack8_half(w3.y, d0, d1);
        ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, xt0[2], xt0[3], s0, s1, s2, s3);

        const float2 sb0 = ox_meta_decode(down_meta, rm0), sb1 = ox_meta_decode(down_meta, rm1);
        const float2 sb2 = ox_meta_decode(down_meta, rm2), sb3 = ox_meta_decode(down_meta, rm3);
        const float v0 = simd_sum(fma(sb0.x, s0, sb0.y * sx0));
        const float v1 = simd_sum(fma(sb1.x, s1, sb1.y * sx0));
        const float v2 = simd_sum(fma(sb2.x, s2, sb2.y * sx0));
        const float v3 = simd_sum(fma(sb3.x, s3, sb3.y * sx0));
        if (lane == 0u) {
            q4_st_bf16x4(D_part + ulong(ts0) * N + row0, float4(v0, v1, v2, v3));
        }
    } else if (TIER == 2u) {
        const uint ts0 = sorted_slots[start];
        const uint ts1 = sorted_slots[start + 1u];
        float4 xt0[4], xt1[4];
        const float sx0 = ox_load16_swar(H + ulong(start)      * K + lane * 16u, xt0);
        const float sx1 = ox_load16_swar(H + ulong(start + 1u) * K + lane * 16u, xt1);
        half4 p0, p1, q0, q1, r0, r1, t0, t1;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        ox_unpack8_half(w0.x, p0, p1); ox_unpack8_half(w1.x, q0, q1);
        ox_unpack8_half(w2.x, r0, r1); ox_unpack8_half(w3.x, t0, t1);
        ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, xt0[0], xt0[1], u0, u1, u2, u3);
        ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, xt1[0], xt1[1], v0, v1, v2, v3);

        ox_unpack8_half(w0.y, p0, p1); ox_unpack8_half(w1.y, q0, q1);
        ox_unpack8_half(w2.y, r0, r1); ox_unpack8_half(w3.y, t0, t1);
        ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, xt0[2], xt0[3], u0, u1, u2, u3);
        ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, xt1[2], xt1[3], v0, v1, v2, v3);

        const float2 sb0 = ox_meta_decode(down_meta, rm0), sb1 = ox_meta_decode(down_meta, rm1);
        const float2 sb2 = ox_meta_decode(down_meta, rm2), sb3 = ox_meta_decode(down_meta, rm3);
        const float a0 = simd_sum(fma(sb0.x, u0, sb0.y * sx0)), b0 = simd_sum(fma(sb0.x, v0, sb0.y * sx1));
        const float a1 = simd_sum(fma(sb1.x, u1, sb1.y * sx0)), b1 = simd_sum(fma(sb1.x, v1, sb1.y * sx1));
        const float a2 = simd_sum(fma(sb2.x, u2, sb2.y * sx0)), b2 = simd_sum(fma(sb2.x, v2, sb2.y * sx1));
        const float a3 = simd_sum(fma(sb3.x, u3, sb3.y * sx0)), b3 = simd_sum(fma(sb3.x, v3, sb3.y * sx1));
        if (lane == 0u) {
            q4_st_bf16x4(D_part + ulong(ts0) * N + row0, float4(a0, a1, a2, a3));
            q4_st_bf16x4(D_part + ulong(ts1) * N + row0, float4(b0, b1, b2, b3));
        }
    } else {
        const uint cnt = exp_offsets[ae + 1u] - start;
        half4 ax0, ax1, bx0, bx1, cx0, cx1, dx0, dx1;
        half4 ay0, ay1, by0, by1, cy0, cy1, dy0, dy1;
        ox_unpack8_half(w0.x, ax0, ax1); ox_unpack8_half(w1.x, bx0, bx1);
        ox_unpack8_half(w2.x, cx0, cx1); ox_unpack8_half(w3.x, dx0, dx1);
        ox_unpack8_half(w0.y, ay0, ay1); ox_unpack8_half(w1.y, by0, by1);
        ox_unpack8_half(w2.y, cy0, cy1); ox_unpack8_half(w3.y, dy0, dy1);
        const float2 sb0 = ox_meta_decode(down_meta, rm0), sb1 = ox_meta_decode(down_meta, rm1);
        const float2 sb2 = ox_meta_decode(down_meta, rm2), sb3 = ox_meta_decode(down_meta, rm3);
        for (uint t = 0u; t < cnt; ++t) {
            float4 xt[4];
            const float sx = ox_load16_swar(H + ulong(start + t) * K + lane * 16u, xt);
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            ox_dot8_4way(ax0, ax1, bx0, bx1, cx0, cx1, dx0, dx1, xt[0], xt[1], q0, q1, q2, q3);
            ox_dot8_4way(ay0, ay1, by0, by1, cy0, cy1, dy0, dy1, xt[2], xt[3], q0, q1, q2, q3);
            const float v0 = simd_sum(fma(sb0.x, q0, sb0.y * sx));
            const float v1 = simd_sum(fma(sb1.x, q1, sb1.y * sx));
            const float v2 = simd_sum(fma(sb2.x, q2, sb2.y * sx));
            const float v3 = simd_sum(fma(sb3.x, q3, sb3.y * sx));
            if (lane == 0u) {
                q4_st_bf16x4(D_part + ulong(sorted_slots[start + t]) * N + row0, float4(v0, v1, v2, v3));
            }
        }
    }
}

#define OX_DOWN_KERNEL(NAME, TIER)                                                            \
kernel void NAME(                                                                             \
    const device bfloat*   H                  [[buffer(0)]],                                  \
    const device uint32_t* active_experts     [[buffer(1)]],                                  \
    const device uint32_t* exp_offsets        [[buffer(2)]],                                  \
    const device uint32_t* sorted_slots       [[buffer(3)]],                                  \
    const device uint32_t* num_active_experts [[buffer(4)]],                                  \
    const device uint32_t* Wd                 [[buffer(5)]],                                  \
    const device bfloat*   Sd                 [[buffer(6)]],                                  \
    const device bfloat*   Bd                 [[buffer(7)]],                                  \
    device bfloat*         D_part             [[buffer(8)]],                                  \
    constant ZincParams&   params             [[buffer(9)]],                                  \
    uint3 tgpig [[threadgroup_position_in_grid]],                                             \
    uint  sg    [[simdgroup_index_in_threadgroup]],                                           \
    uint  lane  [[thread_index_in_simdgroup]]                                                 \
) {                                                                                           \
    ox_down_entry<TIER>(H, active_experts, exp_offsets, sorted_slots, num_active_experts,     \
                        Wd, Sd, Bd, D_part, params.flags, tgpig, sg, lane);                   \
}

OX_DOWN_KERNEL(qwen4_oxil_down_pack256_c1, 1u)
OX_DOWN_KERNEL(qwen4_oxil_down_pack256_c2, 2u)
OX_DOWN_KERNEL(qwen4_oxil_down_pack256_m3, 0u)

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
    #pragma clang fp contract(off)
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
    float4 tot = (((p0 + p1) + (p2 + p3)) + (p4 + p5)) + (p6 + p7);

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
