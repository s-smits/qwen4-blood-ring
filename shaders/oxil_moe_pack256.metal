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
//        0 B SRAM, 0 barriers, TG=(32, 2, 1), indirect grid (1, 128, tier_cnt).
//        Dedicated ultra-lean PSOs for singletons (cnt==1), pairs (cnt==2), and
//        multi-token experts (cnt>=3) so 75-95% of decode experts hit maximum
//        Apple7 register occupancy without paying cnt>=3 array/loop registers.
//   3. `qwen4_oxil_down_pack256_{m3,c2,c1}`:
//        0 B SRAM, 0 barriers, TG=(32, 2, 1), indirect grid (128, tier_cnt, 1).
//        8 rows/SG; dedicated PSOs isolate cnt==1 (1-token register cache),
//        cnt==2 (2-token register cache), and cnt>=3 (4-row grouped SWAR).
//   4. `qwen4_oxil_reduce_bf16`:
//        Vectorized float4 8-expert binary-tree weighted sum + optional shared_y add.
//
// Apple7 safety: all TG fences use uniform `threadgroup_barrier(mem_flags::mem_threadgroup)`.
// File-local helper prefix: `ox_` (zero collisions with `zinc_moe.metal`).
// ============================================================================

constant constexpr uint OX_FLAG_NORM_TOPK       = 1u << 0u;
constant constexpr uint OX_FLAG_ADD_SHARED      = 1u << 1u;
constant constexpr uint OX_FLAG_SHARED_PREGATED = 1u << 3u;

// ============================================================================
// File-Local Helpers (`ox_*`)
// ============================================================================

static inline float ox_decode_tau(uint flags) {
    const uint q = (flags >> OX_EXP_TAU_SHIFT) & 0x7Fu;
    return (q <= 100u) ? (float(q) * 0.002f) : (0.200f + float(q - 100u) * 0.030f);
}

static inline float ox_decode_beta(uint flags) {
    const uint q = (flags >> OX_EXP_BETA_SHIFT) & 0x1Fu;
    return float(q) * 0.05f;
}

constant constexpr float OX_GATESKIP_EPS[8] = {
    0.005f, 0.01f, 0.02f, 0.05f, 0.10f, 0.20f, 0.35f, 0.50f
};

static inline float ox_decode_gateskip_eps(uint flags) {
    return OX_GATESKIP_EPS[(flags >> OX_EXP_TOPF_SHIFT) & 7u];
}

// 2b-MSB MMSE simulation: replace each 4-bit nibble q with q_hi = (q >> 2) & 3
// and affine-shrunk reconstruction 3.65 * q_hi + 2.025 (mean 7.5, symmetric).
static inline uint2 ox_q4_to_msb2_u2(uint2 w) {
    return uint2((w.x >> 2u) & 0x33333333u, (w.y >> 2u) & 0x33333333u);
}

static inline float2 ox_msb2_sb(float2 sb) {
    return float2(3.65f * sb.x, fma(2.025f, sb.x, sb.y));
}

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

// Single-token 4-way interleaved 16-element SWAR dot.
static inline void ox_dot16_4way_swar(
    uint2 w0, uint2 w1, uint2 w2, uint2 w3, const thread float4* xv,
    float2 sb0, float2 sb1, float2 sb2, float2 sb3, float sx,
    thread float& o0, thread float& o1, thread float& o2, thread float& o3
) {
    half4 a0, a1, b0, b1, c0, c1, d0, d1;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    ox_unpack8_half(w0.x, a0, a1); ox_unpack8_half(w1.x, b0, b1);
    ox_unpack8_half(w2.x, c0, c1); ox_unpack8_half(w3.x, d0, d1);
    ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, xv[0], xv[1], s0, s1, s2, s3);
    ox_unpack8_half(w0.y, a0, a1); ox_unpack8_half(w1.y, b0, b1);
    ox_unpack8_half(w2.y, c0, c1); ox_unpack8_half(w3.y, d0, d1);
    ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, xv[2], xv[3], s0, s1, s2, s3);
    o0 += fma(sb0.x, s0, sb0.y * sx); o1 += fma(sb1.x, s1, sb1.y * sx);
    o2 += fma(sb2.x, s2, sb2.y * sx); o3 += fma(sb3.x, s3, sb3.y * sx);
}

// 4-weight x 2-token SWAR dot: unpacks w0..w3 once across both tokens, 4-way interleaved FMAs.
static inline void ox_dot16_4x2_swar(
    uint2 w0, uint2 w1, uint2 w2, uint2 w3,
    const thread float4* x0, float sx0, const thread float4* x1, float sx1,
    float2 sb0, float2 sb1, float2 sb2, float2 sb3,
    thread float& a0, thread float& a1, thread float& a2, thread float& a3,
    thread float& b0, thread float& b1, thread float& b2, thread float& b3
) {
    half4 p0, p1, q0, q1, r0, r1, t0, t1;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    ox_unpack8_half(w0.x, p0, p1); ox_unpack8_half(w1.x, q0, q1);
    ox_unpack8_half(w2.x, r0, r1); ox_unpack8_half(w3.x, t0, t1);
    ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, x0[0], x0[1], u0, u1, u2, u3);
    ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, x1[0], x1[1], v0, v1, v2, v3);
    ox_unpack8_half(w0.y, p0, p1); ox_unpack8_half(w1.y, q0, q1);
    ox_unpack8_half(w2.y, r0, r1); ox_unpack8_half(w3.y, t0, t1);
    ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, x0[2], x0[3], u0, u1, u2, u3);
    ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, x1[2], x1[3], v0, v1, v2, v3);
    a0 += fma(sb0.x, u0, sb0.y * sx0); b0 += fma(sb0.x, v0, sb0.y * sx1);
    a1 += fma(sb1.x, u1, sb1.y * sx0); b1 += fma(sb1.x, v1, sb1.y * sx1);
    a2 += fma(sb2.x, u2, sb2.y * sx0); b2 += fma(sb2.x, v2, sb2.y * sx1);
    a3 += fma(sb3.x, u3, sb3.y * sx0); b3 += fma(sb3.x, v3, sb3.y * sx1);
}

// 2-row x MAX_C-token Q4 GU chunk: unpacks Wg0/Wu0/Wg1/Wu1 once across all tokens in chunk,
// shares every X load across all 4 weights, 4-way interleaved FMAs, coalesced bf16x2 store.
// Pre-computes 32-bit X offsets + constant-offset row pointers and defers metadata loads
// until the 2nd half to keep 8 float metadata registers dead during the 1st half.
template <uint MAX_C, bool EXACT = true, bool MSB2 = false>
static inline void ox_gu_2rows(
    const device bfloat*   X,
    const device uint2*    Wg2,
    Q4Affine               gate_meta,
    const device uint2*    Wu2,
    Q4Affine               up_meta,
    const device uint32_t* sorted_slots,
    device bfloat*         H,
    ulong base_r0,
    uint  row0,
    uint  pos_base,
    uint  chunk,
    uint  lane
) {
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    uint  x_off[MAX_C];
    float g0[MAX_C], u0[MAX_C], g1[MAX_C], u1[MAX_C];
    #pragma unroll
    for (uint t = 0u; t < MAX_C; ++t) {
        const uint tok = (EXACT || t < chunk) ? (sorted_slots[pos_base + t] >> 3u) : 0u;
        x_off[t] = tok * K + lane * 16u;
        g0[t] = 0.0f; u0[t] = 0.0f; g1[t] = 0.0f; u1[t] = 0.0f;
    }

    const device uint2* wg_p = Wg2 + base_r0 * 128ul + lane;
    const device uint2* wu_p = Wu2 + base_r0 * 128ul + lane;
    const ulong s0_base = base_r0 * GROUPS + (lane >> 2u);

    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint k32 = kb * 32u;
        uint2 wg0 = wg_p[k32], wu0 = wu_p[k32], wg1 = wg_p[128u + k32], wu1 = wu_p[128u + k32];
        if (MSB2) {
            wg0 = ox_q4_to_msb2_u2(wg0); wu0 = ox_q4_to_msb2_u2(wu0);
            wg1 = ox_q4_to_msb2_u2(wg1); wu1 = ox_q4_to_msb2_u2(wu1);
        }
        const uint k_off = kb * 512u;

        float qg0[MAX_C], qu0[MAX_C], qg1[MAX_C], qu1[MAX_C], sx[MAX_C];
        #pragma unroll
        for (uint t = 0u; t < MAX_C; ++t) {
            qg0[t] = 0.0f; qu0[t] = 0.0f; qg1[t] = 0.0f; qu1[t] = 0.0f; sx[t] = 0.0f;
        }

        half4 a0, a1, b0, b1, c0, c1, d0, d1;
        ox_unpack8_half(wg0.x, a0, a1); ox_unpack8_half(wu0.x, b0, b1);
        ox_unpack8_half(wg1.x, c0, c1); ox_unpack8_half(wu1.x, d0, d1);
        #pragma unroll
        for (uint t = 0u; t < MAX_C; ++t) {
            if (EXACT || t < chunk) {
                float4 x0, x1;
                ox_ld_bf16x8(X + (x_off[t] + k_off), x0, x1);
                float s = (x0.x + x0.y) + (x0.z + x0.w);
                s += (x1.x + x1.y) + (x1.z + x1.w);
                sx[t] = s;
                ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x0, x1, qg0[t], qu0[t], qg1[t], qu1[t]);
            }
        }

        // Apple L1 hardware coalesces same-address 4-lane reads at 0 crossbar cost;
        // issuing metadata loads here overlaps DRAM latency with w.y unpack+dot while
        // keeping 8 float metadata regs dead during the 1st half.
        const ulong so0 = s0_base + kb * 8u;
        float2 sbg0 = gate_meta.load(so0),          sbu0 = up_meta.load(so0);
        float2 sbg1 = gate_meta.load(so0 + GROUPS), sbu1 = up_meta.load(so0 + GROUPS);
        if (MSB2) {
            sbg0 = ox_msb2_sb(sbg0); sbu0 = ox_msb2_sb(sbu0);
            sbg1 = ox_msb2_sb(sbg1); sbu1 = ox_msb2_sb(sbu1);
        }

        ox_unpack8_half(wg0.y, a0, a1); ox_unpack8_half(wu0.y, b0, b1);
        ox_unpack8_half(wg1.y, c0, c1); ox_unpack8_half(wu1.y, d0, d1);
        #pragma unroll
        for (uint t = 0u; t < MAX_C; ++t) {
            if (EXACT || t < chunk) {
                float4 x2, x3;
                ox_ld_bf16x8(X + (x_off[t] + k_off + 8u), x2, x3);
                float s = sx[t];
                s += (x2.x + x2.y) + (x2.z + x2.w);
                s += (x3.x + x3.y) + (x3.z + x3.w);
                sx[t] = s;
                ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x2, x3, qg0[t], qu0[t], qg1[t], qu1[t]);
                g0[t] += fma(sbg0.x, qg0[t], sbg0.y * sx[t]);
                u0[t] += fma(sbu0.x, qu0[t], sbu0.y * sx[t]);
                g1[t] += fma(sbg1.x, qg1[t], sbg1.y * sx[t]);
                u1[t] += fma(sbu1.x, qu1[t], sbu1.y * sx[t]);
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < MAX_C; ++t) {
        if (EXACT || t < chunk) {
            const float vg0 = simd_sum(g0[t]), vu0 = simd_sum(u0[t]);
            const float vg1 = simd_sum(g1[t]), vu1 = simd_sum(u1[t]);
            if (lane == 0u) {
                *reinterpret_cast<device vec<bfloat, 2>*>(H + ulong(pos_base + t) * M + row0) = vec<bfloat, 2>(
                    ox_bf16_swiglu(vg0, vu0), ox_bf16_swiglu(vg1, vu1)
                );
            }
        }
    }
}

// Gate-First Wu-Skip for c1 singletons: dot Wg0/Wg1 first (X stays hot in 4 KB L1),
// then skip reading Wu0 and/or Wu1 DRAM entirely whenever |silu(g)| < eps!
static inline void ox_gu_2rows_c1_gateskip(
    const device bfloat*   X,
    const device uint2*    Wg2,
    Q4Affine               gate_meta,
    const device uint2*    Wu2,
    Q4Affine               up_meta,
    const device uint32_t* sorted_slots,
    device bfloat*         H,
    ulong base_r0,
    uint  row0,
    uint  pos_base,
    uint  lane,
    float eps
) {
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    const uint tok = sorted_slots[pos_base] >> 3u;
    const uint x_off = tok * K + lane * 16u;
    const device uint2* wg_p = Wg2 + base_r0 * 128ul + lane;
    const ulong s0_base = base_r0 * GROUPS + (lane >> 2u);

    float g0 = 0.0f, g1 = 0.0f;
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint k32 = kb * 32u;
        const uint2 wg0 = wg_p[k32], wg1 = wg_p[128u + k32];
        const device bfloat* xp = X + (x_off + kb * 512u);
        float4 xv[4];
        const float sx = q4_q4_load16_swar(xp, xv);
        const ulong so0 = s0_base + kb * 8u;
        const float2 sbg0 = gate_meta.load(so0), sbg1 = gate_meta.load(so0 + GROUPS);
        g0 += q4_q4_dot16_swar(wg0, xv, sbg0, sx);
        g1 += q4_q4_dot16_swar(wg1, xv, sbg1, sx);
    }

    const float vg0 = simd_sum(g0), vg1 = simd_sum(g1);
    const float gr0 = float(bfloat(vg0)), gr1 = float(bfloat(vg1));
    const float sg0 = gr0 * precise::divide(1.0f, 1.0f + precise::exp(-gr0));
    const float sg1 = gr1 * precise::divide(1.0f, 1.0f + precise::exp(-gr1));
    const bool need0 = fabs(sg0) >= eps;
    const bool need1 = fabs(sg1) >= eps;

    if (!need0 && !need1) {
        if (lane == 0u) {
            *reinterpret_cast<device vec<bfloat, 2>*>(H + ulong(pos_base) * M + row0) = vec<bfloat, 2>(bfloat(0.0f), bfloat(0.0f));
        }
        return;
    }

    const device uint2* wu_p = Wu2 + base_r0 * 128ul + lane;
    float u0 = 0.0f, u1 = 0.0f;
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint k32 = kb * 32u;
        const device bfloat* xp = X + (x_off + kb * 512u);
        float4 xv[4];
        const float sx = q4_q4_load16_swar(xp, xv);
        const ulong so0 = s0_base + kb * 8u;
        if (need0) {
            u0 += q4_q4_dot16_swar(wu_p[k32], xv, up_meta.load(so0), sx);
        }
        if (need1) {
            u1 += q4_q4_dot16_swar(wu_p[128u + k32], xv, up_meta.load(so0 + GROUPS), sx);
        }
    }
    const float vu0 = need0 ? simd_sum(u0) : 0.0f;
    const float vu1 = need1 ? simd_sum(u1) : 0.0f;
    if (lane == 0u) {
        const bfloat o0 = need0 ? bfloat(sg0 * float(bfloat(vu0))) : bfloat(0.0f);
        const bfloat o1 = need1 ? bfloat(sg1 * float(bfloat(vu1))) : bfloat(0.0f);
        *reinterpret_cast<device vec<bfloat, 2>*>(H + ulong(pos_base) * M + row0) = vec<bfloat, 2>(o0, o1);
    }
}

// 4-row x MAX_C-token Q4 Down chunk: unpacks w0..w3 once across all tokens in chunk,
// 4-way interleaved FMAs, coalesced bf16x4 store per token.
template <uint MAX_C, bool EXACT = true>
static inline void ox_down_4rows(
    const device bfloat*   H,
    const device uint32_t* sorted_slots,
    device bfloat*         D_part,
    uint2 w0, uint2 w1, uint2 w2, uint2 w3,
    float2 sb0, float2 sb1, float2 sb2, float2 sb3,
    uint pos_base, uint chunk, uint row, uint lane
) {
    constexpr uint K = Q4_MOE_INTER;
    constexpr uint N = Q4_HIDDEN_SIZE;
    float q0[MAX_C], q1[MAX_C], q2[MAX_C], q3[MAX_C], sx[MAX_C];
    #pragma unroll
    for (uint t = 0u; t < MAX_C; ++t) {
        q0[t] = 0.0f; q1[t] = 0.0f; q2[t] = 0.0f; q3[t] = 0.0f; sx[t] = 0.0f;
    }

    half4 a0, a1, b0, b1, c0, c1, d0, d1;
    ox_unpack8_half(w0.x, a0, a1); ox_unpack8_half(w1.x, b0, b1);
    ox_unpack8_half(w2.x, c0, c1); ox_unpack8_half(w3.x, d0, d1);
    #pragma unroll
    for (uint t = 0u; t < MAX_C; ++t) {
        if (EXACT || t < chunk) {
            float4 x0, x1;
            ox_ld_bf16x8(H + ulong(pos_base + t) * K + lane * 16u, x0, x1);
            float s = (x0.x + x0.y) + (x0.z + x0.w);
            s += (x1.x + x1.y) + (x1.z + x1.w);
            sx[t] = s;
            ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x0, x1, q0[t], q1[t], q2[t], q3[t]);
        }
    }

    ox_unpack8_half(w0.y, a0, a1); ox_unpack8_half(w1.y, b0, b1);
    ox_unpack8_half(w2.y, c0, c1); ox_unpack8_half(w3.y, d0, d1);
    #pragma unroll
    for (uint t = 0u; t < MAX_C; ++t) {
        if (EXACT || t < chunk) {
            float4 x2, x3;
            ox_ld_bf16x8(H + ulong(pos_base + t) * K + lane * 16u + 8u, x2, x3);
            float s = sx[t];
            s += (x2.x + x2.y) + (x2.z + x2.w);
            s += (x3.x + x3.y) + (x3.z + x3.w);
            sx[t] = s;
            ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x2, x3, q0[t], q1[t], q2[t], q3[t]);
            const float v0 = simd_sum(fma(sb0.x, q0[t], sb0.y * sx[t]));
            const float v1 = simd_sum(fma(sb1.x, q1[t], sb1.y * sx[t]));
            const float v2 = simd_sum(fma(sb2.x, q2[t], sb2.y * sx[t]));
            const float v3 = simd_sum(fma(sb3.x, q3[t], sb3.y * sx[t]));
            if (lane == 0u) {
                q4_st_bf16x4(D_part + ulong(sorted_slots[pos_base + t]) * N + row, float4(v0, v1, v2, v3));
            }
        }
    }
}

// Experimental 4-row Down helper supporting half-width tail (active_k = lane < 16) + 2b-MSB.
// Never loads H when !active_k, keeping simd_sum uniform across all 32 lanes.
static inline void ox_down_4rows_exp(
    const device bfloat*   H,
    const device uint32_t* sorted_slots,
    device bfloat*         D_part,
    uint2 w0, uint2 w1, uint2 w2, uint2 w3,
    float2 sb0, float2 sb1, float2 sb2, float2 sb3,
    uint pos_base, uint chunk, uint row, uint lane, bool active_k
) {
    constexpr uint K = Q4_MOE_INTER;
    constexpr uint N = Q4_HIDDEN_SIZE;
    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sx[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (active_k) {
        half4 a0, a1, b0, b1, c0, c1, d0, d1;
        ox_unpack8_half(w0.x, a0, a1); ox_unpack8_half(w1.x, b0, b1);
        ox_unpack8_half(w2.x, c0, c1); ox_unpack8_half(w3.x, d0, d1);
        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            if (t < chunk) {
                const device bfloat* hp = H + ulong(pos_base + t) * K + lane * 16u;
                const float4 x0 = q4_ld_bf16x4(hp + 0u), x1 = q4_ld_bf16x4(hp + 4u);
                float s = (x0.x + x0.y) + (x0.z + x0.w);
                s += (x1.x + x1.y) + (x1.z + x1.w);
                sx[t] = s;
                ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x0, x1, q0[t], q1[t], q2[t], q3[t]);
            }
        }
        ox_unpack8_half(w0.y, a0, a1); ox_unpack8_half(w1.y, b0, b1);
        ox_unpack8_half(w2.y, c0, c1); ox_unpack8_half(w3.y, d0, d1);
        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            if (t < chunk) {
                const device bfloat* hp = H + ulong(pos_base + t) * K + lane * 16u;
                const float4 x2 = q4_ld_bf16x4(hp + 8u), x3 = q4_ld_bf16x4(hp + 12u);
                float s = sx[t];
                s += (x2.x + x2.y) + (x2.z + x2.w);
                s += (x3.x + x3.y) + (x3.z + x3.w);
                sx[t] = s;
                ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x2, x3, q0[t], q1[t], q2[t], q3[t]);
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < 4u; ++t) {
        if (t < chunk) {
            const float v0 = simd_sum(active_k ? fma(sb0.x, q0[t], sb0.y * sx[t]) : 0.0f);
            const float v1 = simd_sum(active_k ? fma(sb1.x, q1[t], sb1.y * sx[t]) : 0.0f);
            const float v2 = simd_sum(active_k ? fma(sb2.x, q2[t], sb2.y * sx[t]) : 0.0f);
            const float v3 = simd_sum(active_k ? fma(sb3.x, q3[t], sb3.y * sx[t]) : 0.0f);
            if (lane == 0u) {
                q4_st_bf16x4(D_part + ulong(sorted_slots[pos_base + t]) * N + row, float4(v0, v1, v2, v3));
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
    thread float* sel_p,
    thread float& out_maxval,
    thread float& out_normalizer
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
    out_maxval = maxval;
    out_normalizer = normalizer;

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
//
//    Outputs:
//      active_experts[0..tot_act-1] : unique active expert IDs (LPT tiers: m3, c2, c1)
//      exp_offsets[0..tot_act]      : CSR start/end offsets in sorted_slots[]
//      sorted_slots[0..T*8-1]       : original ts = tok * 8 + k_slot
//      out_scores[0..T*8-1]         : BF16-normalized prob indexed by original ts
//      num_active_experts[0..3]     : [tot_act, base_c2, base_c1, cnt_m3]
//      indirect_args[0..17] (72 B)  : 6 MTLDispatchThreadgroupsIndirectArguments:
//        [ 0.. 2] gu_m3   (1, 128, tot_a0)   [ 3.. 5] down_m3 (128, tot_a0, 1)
//        [ 6.. 8] gu_c2   (1, 128, tot_a1)   [ 9..11] down_c2 (128, tot_a1, 1)
//        [12..14] gu_c1   (1, 128, tot_a2)   [15..17] down_c1 (128, tot_a2, 1)
// ============================================================================
template <bool EXP>
struct OxRouteSmem {
    uint raw_exp[256];
    float raw_p[EXP ? 256 : 1];
    float raw_w[EXP ? 256 : 1];
    float tok_maxval[EXP ? 32 : 1];
    float tok_norm[EXP ? 32 : 1];
    uchar slot_prunable[EXP ? 256 : 1];
    atomic_uint counts[256];
    atomic_uint surviving[EXP ? 256 : 1];
    atomic_uint is_core_tg[EXP ? 256 : 1];
    atomic_uint cursors[256];
    uint sg_ae_tot[3][8], sg_ae_off[3][8];
    uint sg_sl_tot[3][8], sg_sl_off[3][8];
    uint tier_ae_base[3], tier_sl_base[3];
};

template <bool EXP>
static inline void ox_route_pack_256_impl(
    threadgroup OxRouteSmem<EXP>& sm,
    const device bfloat* logits,
    device uint32_t*     active_experts,
    device uint32_t*     exp_offsets,
    device uint32_t*     sorted_slots,
    device float*        out_scores,
    device uint32_t*     num_active_experts,
    device uint32_t*     indirect_args,
    constant ZincParams& params,
    uint tid, uint sg, uint lane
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
            for (uint i = 0u; i < 18u; ++i) {
                indirect_args[i] = 0u;
            }
        }
        return;
    }

    const uint total_slots = T * Q4_MOE_TOPK;
    const bool norm_topk = (params.flags & OX_FLAG_NORM_TOPK) != 0u;
    const uint exp_flags = EXP ? (params.flags & OX_EXP_MASK) : 0u;
    const uint prune_mode = EXP ? ((params.flags >> OX_EXP_PRUNE_SHIFT) & 3u) : 0u;
    const uint msb2_mode = EXP ? ((params.flags >> OX_EXP_MSB2_SHIFT) & 3u) : 0u;
    const bool want_core = EXP && (msb2_mode == 1u || msb2_mode == 2u || ((params.flags & OX_EXP_HALF_BIT) != 0u));

    threadgroup uint* raw_exp = sm.raw_exp;
    threadgroup float* raw_p = sm.raw_p;
    threadgroup float* raw_w = sm.raw_w;
    threadgroup float* tok_maxval = sm.tok_maxval;
    threadgroup float* tok_norm = sm.tok_norm;
    threadgroup uchar* slot_prunable = sm.slot_prunable;
    threadgroup atomic_uint* counts = sm.counts;
    threadgroup atomic_uint* surviving = sm.surviving;
    threadgroup atomic_uint* is_core_tg = sm.is_core_tg;
    threadgroup atomic_uint* cursors = sm.cursors;
    // 3 LPT tiers: tier 0 = (cnt >= 3), tier 1 = (cnt == 2), tier 2 = (cnt == 1)
    threadgroup uint (&sg_ae_tot)[3][8] = sm.sg_ae_tot;
    threadgroup uint (&sg_ae_off)[3][8] = sm.sg_ae_off;
    threadgroup uint (&sg_sl_tot)[3][8] = sm.sg_sl_tot;
    threadgroup uint (&sg_sl_off)[3][8] = sm.sg_sl_off;
    threadgroup uint* tier_ae_base = sm.tier_ae_base;
    threadgroup uint* tier_sl_base = sm.tier_sl_base;

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    if (EXP && exp_flags != 0u) {
        atomic_store_explicit(&surviving[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&is_core_tg[tid], 0u, memory_order_relaxed);
        slot_prunable[tid] = 0u;
    }
    for (uint tok = sg; tok < T; tok += 8u) {
        uint sel_i[8];
        float sel_p[8];
        float mv = 0.0f, nrm = 1.0f;
        ox_exact_topk8(logits + ulong(tok) * Q4_MOE_EXPERTS, lane, sel_i, sel_p, mv, nrm);
        if (lane == 0u) {
            if (EXP && prune_mode != 0u) {
                tok_maxval[tok] = mv;
                tok_norm[tok] = nrm;
            }
            if (norm_topk) {
                float total = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) total += sel_p[j];
                const float denom = float(bfloat(total));
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const float w = float(bfloat(precise::divide(sel_p[j], denom)));
                    raw_exp[tok * 8u + j] = sel_i[j];
                    if (EXP && prune_mode != 0u) {
                        raw_p[tok * 8u + j] = sel_p[j];
                        raw_w[tok * 8u + j] = w;
                    } else {
                        out_scores[tok * 8u + j] = w;
                    }
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    raw_exp[tok * 8u + j] = sel_i[j];
                    if (EXP && prune_mode != 0u) {
                        raw_p[tok * 8u + j] = sel_p[j];
                        raw_w[tok * 8u + j] = sel_p[j];
                    } else {
                        out_scores[tok * 8u + j] = sel_p[j];
                    }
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

    // Breakthrough #1: Opt-in FSTP / batch-invariant drop / runner-up snap.
    if (EXP && prune_mode != 0u) {
        const uint min_k = (params.flags >> OX_EXP_MINK_SHIFT) & 7u;
        const float tau = ox_decode_tau(params.flags);
        const float beta = ox_decode_beta(params.flags);

        // Pass 1: Identify prunable slots and guaranteed-surviving experts.
        if (tid < total_slots) {
            const uint j = tid & 7u;
            const uint e = raw_exp[tid];
            if (e < Q4_MOE_EXPERTS) {
                const uint cnt_e = atomic_load_explicit(&counts[e], memory_order_relaxed);
                const bool singleton_ok = (prune_mode == 2u) || (cnt_e == 1u);
                const bool prunable = (j >= min_k) && singleton_ok && (raw_w[tid] < tau);
                slot_prunable[tid] = prunable ? 1u : 0u;
                if (!prunable) {
                    atomic_store_explicit(&surviving[e], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: Drop weak tail slots or snap singleton tails to active surviving runner-up.
        if (prune_mode == 1u || prune_mode == 2u) {
            if (tid < total_slots && slot_prunable[tid] != 0u) {
                const uint e = raw_exp[tid];
                raw_exp[tid] = Q4_MOE_EXPERTS;
                raw_p[tid] = 0.0f;
                atomic_fetch_sub_explicit(&counts[e], 1u, memory_order_relaxed);
            }
        } else {
            for (uint tok = sg; tok < T; tok += 8u) {
                bool any_p = false;
                uint cur_exp[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    cur_exp[j] = raw_exp[tok * 8u + j];
                    if (slot_prunable[tok * 8u + j] != 0u) any_p = true;
                }
                if (!any_p) continue;

                const float mv = tok_maxval[tok];
                const float nrm = tok_norm[tok];
                const device bfloat* row_logits = logits + ulong(tok) * Q4_MOE_EXPERTS;
                uint cand_key[8];
                #pragma unroll
                for (uint s = 0u; s < 2u; ++s) {
                    const float4 lv = q4_ld_bf16x4(row_logits + (s * 32u + lane) * 4u);
                    const float vals[4] = { lv.x, lv.y, lv.z, lv.w };
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint k = s * 4u + i;
                        const uint e = (s * 32u + lane) * 4u + i;
                        bool eligible = (atomic_load_explicit(&surviving[e], memory_order_relaxed) != 0u);
                        if (eligible) {
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                if (cur_exp[j] == e) eligible = false;
                            }
                        }
                        if (eligible) {
                            const float p = float(bfloat(fast::exp(vals[i] - mv) * nrm));
                            cand_key[k] = isnan(p) ? 0u : ((((as_type<uint>(p) >> 16u) + 1u) << 16u) | e);
                        } else {
                            cand_key[k] = 0u;
                        }
                    }
                }

                for (uint j = min_k; j < 8u; ++j) {
                    if (slot_prunable[tok * 8u + j] == 0u) continue;
                    uint best_local = 0u;
                    #pragma unroll
                    for (uint k = 0u; k < 8u; ++k) {
                        if (cand_key[k] > best_local) best_local = cand_key[k];
                    }
                    const uint sel = simd_max(best_local);
                    const float p_sub = (sel == 0u) ? 0.0f : as_type<float>(((sel >> 16u) - 1u) << 16u);
                    const uint e_sub = sel & 0xFFFFu;
                    const float p_old = raw_p[tok * 8u + j];
                    const bool do_snap = (sel != 0u) && (p_sub > 0.0f) && (p_sub >= beta * p_old);
                    if (do_snap) {
                        #pragma unroll
                        for (uint k = 0u; k < 8u; ++k) {
                            if (cand_key[k] == sel) cand_key[k] = 0u;
                        }
                        if (lane == 0u) {
                            const uint old_e = raw_exp[tok * 8u + j];
                            atomic_fetch_sub_explicit(&counts[old_e], 1u, memory_order_relaxed);
                            atomic_fetch_add_explicit(&counts[e_sub], 1u, memory_order_relaxed);
                            raw_exp[tok * 8u + j] = e_sub;
                            raw_p[tok * 8u + j] = p_sub;
                        }
                    } else {
                        if (lane == 0u) {
                            const uint old_e = raw_exp[tok * 8u + j];
                            atomic_fetch_sub_explicit(&counts[old_e], 1u, memory_order_relaxed);
                            raw_exp[tok * 8u + j] = Q4_MOE_EXPERTS;
                            raw_p[tok * 8u + j] = 0.0f;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: Renormalize surviving scores to sum to 1.0 (matching baseline BF16 rounding).
        if (tid < T) {
            float new_total = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) new_total += raw_p[tid * 8u + j];
            if (norm_topk && new_total > 0.0f) {
                const float new_denom = float(bfloat(new_total));
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const float p = raw_p[tid * 8u + j];
                    out_scores[tid * 8u + j] = (p == 0.0f) ? 0.0f : float(bfloat(precise::divide(p, new_denom)));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    out_scores[tid * 8u + j] = raw_p[tid * 8u + j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Breakthroughs #2 & #3: Mark core experts (selected at rank j < top_full by any token).
    if (EXP && want_core) {
        const uint top_full = (params.flags >> OX_EXP_TOPF_SHIFT) & 7u;
        if (tid < total_slots) {
            const uint j = tid & 7u;
            const uint e = raw_exp[tid];
            if (j < top_full && e < Q4_MOE_EXPERTS) {
                atomic_store_explicit(&is_core_tg[e], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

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

            const uint base1 = tot_a0;
            const uint base2 = tot_a0 + tot_a1;
            tier_ae_base[0] = 0u;
            tier_ae_base[1] = base1;
            tier_ae_base[2] = base2;
            tier_sl_base[0] = 0u;
            tier_sl_base[1] = tot_s0;
            tier_sl_base[2] = tot_s0 + tot_s1;

            const uint tot_act = base2 + tot_a2;
            const uint tot_cnt = tot_s0 + tot_s1 + tot_s2;
            num_active_experts[0] = tot_act;
            num_active_experts[1] = base1;
            num_active_experts[2] = base2;
            num_active_experts[3] = tot_a0;
            exp_offsets[tot_act]  = tot_cnt;

            indirect_args[0]  = 1u;   indirect_args[1]  = 128u;   indirect_args[2]  = tot_a0;
            indirect_args[3]  = 128u; indirect_args[4]  = tot_a0; indirect_args[5]  = 1u;
            indirect_args[6]  = 1u;   indirect_args[7]  = 128u;   indirect_args[8]  = tot_a1;
            indirect_args[9]  = 128u; indirect_args[10] = tot_a1; indirect_args[11] = 1u;
            indirect_args[12] = 1u;   indirect_args[13] = 128u;   indirect_args[14] = tot_a2;
            indirect_args[15] = 128u; indirect_args[16] = tot_a2; indirect_args[17] = 1u;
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
        const uint core_bit = (EXP && want_core && atomic_load_explicit(&is_core_tg[tid], memory_order_relaxed) != 0u)
            ? 0x80000000u : 0u;
        active_experts[ae] = tid | core_bit;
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
    threadgroup OxRouteSmem<false> sm;
    ox_route_pack_256_impl<false>(sm, logits, active_experts, exp_offsets, sorted_slots, out_scores, num_active_experts, indirect_args, params, tid, sg, lane);
}

kernel void qwen4_oxil_route_pack_256_exp(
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
    threadgroup OxRouteSmem<true> sm;
    ox_route_pack_256_impl<true>(sm, logits, active_experts, exp_offsets, sorted_slots, out_scores, num_active_experts, indirect_args, params, tid, sg, lane);
}

// ============================================================================
// 2. Count-Specialized Zero-SRAM Q4 g64 Gate + Up + SwiGLU (`c1`, `c2`, `m3`)
//    Dispatch (Indirect): indirect_args[{48,24,0}B], TG = (32, 2, 1)
//    TIER: 1 = singleton (cnt==1), 2 = pair (cnt==2), 0 = multi (cnt>=3)
//    EXP: false = pure lean production PSO; true = opt-in experimental modes
// ============================================================================
template <uint TIER, bool EXP>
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
    const uint row0 = tgpig.y * 4u + sg * 2u;
    const uint ae_word = active_experts[ae];
    const uint exp_id = EXP ? (ae_word & 0x7FFFFFFFu) : ae_word;
    const bool is_core = EXP && ((ae_word >> 31u) != 0u);
    const bool half_tail = EXP && ((flags & OX_EXP_HALF_BIT) != 0u) && !is_core;
    if (EXP && half_tail && row0 >= 256u) {
        return;
    }
    const uint msb2_mode = EXP ? ((flags >> OX_EXP_MSB2_SHIFT) & 3u) : 0u;
    const bool msb2_gu = EXP && (msb2_mode == 1u || msb2_mode == 2u) && !is_core;
    const uint start  = exp_offsets[ae];
    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    const ulong base_r0 = ulong(exp_id) * M + row0;

    // Optional Gate-First Wu-Skip on c1 singletons (msb2_mode == 3u).
    if (EXP && TIER == 1u && msb2_mode == 3u) {
        ox_gu_2rows_c1_gateskip(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, lane, ox_decode_gateskip_eps(flags));
        return;
    }

    if (!EXP || !msb2_gu) {
        if (TIER == 1u) {
            ox_gu_2rows<1u, true, false>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, 1u, lane);
        } else if (TIER == 2u) {
            ox_gu_2rows<2u, true, false>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, 2u, lane);
        } else {
            const uint cnt = exp_offsets[ae + 1u] - start;
            if (cnt == 3u) {
                ox_gu_2rows<3u, true, false>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, 3u, lane);
            } else if (cnt == 4u) {
                ox_gu_2rows<4u, true, false>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, 4u, lane);
            } else {
                for (uint base = 0u; base < cnt; base += 4u) {
                    ox_gu_2rows<4u, false, false>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start + base, min(4u, cnt - base), lane);
                }
            }
        }
    } else {
        if (TIER == 1u) {
            ox_gu_2rows<1u, true, true>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, 1u, lane);
        } else if (TIER == 2u) {
            ox_gu_2rows<2u, true, true>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, 2u, lane);
        } else {
            const uint cnt = exp_offsets[ae + 1u] - start;
            for (uint base = 0u; base < cnt; base += 4u) {
                ox_gu_2rows<4u, false, true>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start + base, min(4u, cnt - base), lane);
            }
        }
    }
}

#define OX_GU_KERNEL(NAME, TIER, EXP)                                                         \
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
    ox_gu_entry<TIER, EXP>(X, active_experts, exp_offsets, sorted_slots, num_active_experts,  \
                           Wg, Sg, Bg, Wu, Su, Bu, H, params.flags, tgpig, sg, lane);         \
}

OX_GU_KERNEL(qwen4_oxil_gu_pack256_c1,     1u, false)
OX_GU_KERNEL(qwen4_oxil_gu_pack256_c2,     2u, false)
OX_GU_KERNEL(qwen4_oxil_gu_pack256_m3,     0u, false)
OX_GU_KERNEL(qwen4_oxil_gu_pack256_c1_exp, 1u, true)
OX_GU_KERNEL(qwen4_oxil_gu_pack256_c2_exp, 2u, true)
OX_GU_KERNEL(qwen4_oxil_gu_pack256_m3_exp, 0u, true)

// ============================================================================
// 3. Count-Specialized Zero-SRAM Q4 g64 Down Projection (`c1`, `c2`, `m3`)
//    Dispatch (Indirect): indirect_args[{60,36,12}B], TG = (32, 2, 1)
//    0 B SRAM, 0 barriers, 8 rows/SG (16 rows/TG).
// ============================================================================
template <uint TIER, bool EXP>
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
    constexpr uint RPS = 8u;

    const uint ae_base = (TIER == 0u) ? 0u : ((TIER == 2u) ? num_active_experts[1] : num_active_experts[2]);
    const uint ae = ae_base + tgpig.y;
    const uint row0 = tgpig.x * 16u + sg * RPS;
    const uint ae_word = active_experts[ae];
    const uint exp_id = EXP ? (ae_word & 0x7FFFFFFFu) : ae_word;
    const bool is_core = EXP && ((ae_word >> 31u) != 0u);
    const bool half_tail = EXP && ((flags & OX_EXP_HALF_BIT) != 0u) && !is_core;
    const bool msb2_down = EXP && (((flags >> OX_EXP_MSB2_SHIFT) & 3u) == 2u) && !is_core;
    const uint start  = exp_offsets[ae];
    const ulong base0 = ulong(exp_id) * N + row0;
    const device uint2* wd_p = reinterpret_cast<const device uint2*>(Wd) + base0 * 32ul + lane;
    const ulong s0_base = base0 * GROUPS + (lane >> 2u);

    if (EXP && (half_tail || msb2_down)) {
        const bool active_k = !half_tail || (lane < 16u);
        if (TIER == 1u) {
            const uint ts0 = sorted_slots[start];
            float4 xt0[4];
            const float sx0 = active_k ? q4_q4_load16_swar(H + ulong(start) * K + lane * 16u, xt0) : 0.0f;
            device bfloat* dst0 = D_part + ulong(ts0) * N + row0;
            for (uint r = 0u; r < RPS; r += 4u) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                if (active_k) {
                    const uint ro = r * 32u;
                    uint2 w0 = wd_p[ro + 0u], w1 = wd_p[ro + 32u], w2 = wd_p[ro + 64u], w3 = wd_p[ro + 96u];
                    const ulong sb_r = s0_base + r * GROUPS;
                    float2 sb0 = down_meta.load(sb_r +  0ul), sb1 = down_meta.load(sb_r +  8ul);
                    float2 sb2 = down_meta.load(sb_r + 16ul), sb3 = down_meta.load(sb_r + 24ul);
                    if (msb2_down) {
                        w0 = ox_q4_to_msb2_u2(w0); w1 = ox_q4_to_msb2_u2(w1);
                        w2 = ox_q4_to_msb2_u2(w2); w3 = ox_q4_to_msb2_u2(w3);
                        sb0 = ox_msb2_sb(sb0); sb1 = ox_msb2_sb(sb1);
                        sb2 = ox_msb2_sb(sb2); sb3 = ox_msb2_sb(sb3);
                    }
                    ox_dot16_4way_swar(w0, w1, w2, w3, xt0, sb0, sb1, sb2, sb3, sx0, d0, d1, d2, d3);
                }
                d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
                if (lane == 0u) {
                    q4_st_bf16x4(dst0 + r, float4(d0, d1, d2, d3));
                }
            }
        } else if (TIER == 2u) {
            const uint ts0 = sorted_slots[start];
            const uint ts1 = sorted_slots[start + 1u];
            float4 xt0[4], xt1[4];
            const float sx0 = active_k ? q4_q4_load16_swar(H + ulong(start)      * K + lane * 16u, xt0) : 0.0f;
            const float sx1 = active_k ? q4_q4_load16_swar(H + ulong(start + 1u) * K + lane * 16u, xt1) : 0.0f;
            device bfloat* dst0 = D_part + ulong(ts0) * N + row0;
            device bfloat* dst1 = D_part + ulong(ts1) * N + row0;
            for (uint r = 0u; r < RPS; r += 4u) {
                float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, a2 = 0.0f, b2 = 0.0f, a3 = 0.0f, b3 = 0.0f;
                if (active_k) {
                    const uint ro = r * 32u;
                    uint2 w0 = wd_p[ro + 0u], w1 = wd_p[ro + 32u], w2 = wd_p[ro + 64u], w3 = wd_p[ro + 96u];
                    const ulong sb_r = s0_base + r * GROUPS;
                    float2 sb0 = down_meta.load(sb_r +  0ul), sb1 = down_meta.load(sb_r +  8ul);
                    float2 sb2 = down_meta.load(sb_r + 16ul), sb3 = down_meta.load(sb_r + 24ul);
                    if (msb2_down) {
                        w0 = ox_q4_to_msb2_u2(w0); w1 = ox_q4_to_msb2_u2(w1);
                        w2 = ox_q4_to_msb2_u2(w2); w3 = ox_q4_to_msb2_u2(w3);
                        sb0 = ox_msb2_sb(sb0); sb1 = ox_msb2_sb(sb1);
                        sb2 = ox_msb2_sb(sb2); sb3 = ox_msb2_sb(sb3);
                    }
                    ox_dot16_4x2_swar(w0, w1, w2, w3, xt0, sx0, xt1, sx1, sb0, sb1, sb2, sb3, a0, a1, a2, a3, b0, b1, b2, b3);
                }
                a0 = simd_sum(a0); b0 = simd_sum(b0); a1 = simd_sum(a1); b1 = simd_sum(b1);
                a2 = simd_sum(a2); b2 = simd_sum(b2); a3 = simd_sum(a3); b3 = simd_sum(b3);
                if (lane == 0u) {
                    q4_st_bf16x4(dst0 + r, float4(a0, a1, a2, a3));
                    q4_st_bf16x4(dst1 + r, float4(b0, b1, b2, b3));
                }
            }
        } else {
            const uint cnt = exp_offsets[ae + 1u] - start;
            for (uint r = 0u; r < RPS; r += 4u) {
                uint2 w0 = uint2(0u), w1 = uint2(0u), w2 = uint2(0u), w3 = uint2(0u);
                float2 sb0 = float2(0.0f), sb1 = float2(0.0f), sb2 = float2(0.0f), sb3 = float2(0.0f);
                if (active_k) {
                    const uint ro = r * 32u;
                    w0 = wd_p[ro + 0u]; w1 = wd_p[ro + 32u]; w2 = wd_p[ro + 64u]; w3 = wd_p[ro + 96u];
                    const ulong sb_r = s0_base + r * GROUPS;
                    sb0 = down_meta.load(sb_r +  0ul); sb1 = down_meta.load(sb_r +  8ul);
                    sb2 = down_meta.load(sb_r + 16ul); sb3 = down_meta.load(sb_r + 24ul);
                    if (msb2_down) {
                        w0 = ox_q4_to_msb2_u2(w0); w1 = ox_q4_to_msb2_u2(w1);
                        w2 = ox_q4_to_msb2_u2(w2); w3 = ox_q4_to_msb2_u2(w3);
                        sb0 = ox_msb2_sb(sb0); sb1 = ox_msb2_sb(sb1);
                        sb2 = ox_msb2_sb(sb2); sb3 = ox_msb2_sb(sb3);
                    }
                }
                for (uint base = 0u; base < cnt; base += 4u) {
                    ox_down_4rows_exp(H, sorted_slots, D_part, w0, w1, w2, w3, sb0, sb1, sb2, sb3, start + base, min(4u, cnt - base), row0 + r, lane, active_k);
                }
            }
        }
        return;
    }

    if (TIER == 1u) {
        const uint ts0 = sorted_slots[start];
        float4 xt0[4];
        const float sx0 = ox_load16_swar(H + ulong(start) * K + lane * 16u, xt0);
        device bfloat* dst0 = D_part + ulong(ts0) * N + row0;
        for (uint r = 0u; r < RPS; r += 4u) {
            const uint ro = r * 32u;
            const uint2 w0 = wd_p[ro + 0u], w1 = wd_p[ro + 32u], w2 = wd_p[ro + 64u], w3 = wd_p[ro + 96u];
            half4 a0, a1, b0, b1, c0, c1, d0, d1;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            ox_unpack8_half(w0.x, a0, a1); ox_unpack8_half(w1.x, b0, b1);
            ox_unpack8_half(w2.x, c0, c1); ox_unpack8_half(w3.x, d0, d1);
            ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, xt0[0], xt0[1], s0, s1, s2, s3);

            const ulong sb_r = s0_base + r * GROUPS;
            const float2 sb0 = down_meta.load(sb_r +  0ul), sb1 = down_meta.load(sb_r +  8ul);
            const float2 sb2 = down_meta.load(sb_r + 16ul), sb3 = down_meta.load(sb_r + 24ul);

            ox_unpack8_half(w0.y, a0, a1); ox_unpack8_half(w1.y, b0, b1);
            ox_unpack8_half(w2.y, c0, c1); ox_unpack8_half(w3.y, d0, d1);
            ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, xt0[2], xt0[3], s0, s1, s2, s3);

            const float v0 = simd_sum(fma(sb0.x, s0, sb0.y * sx0));
            const float v1 = simd_sum(fma(sb1.x, s1, sb1.y * sx0));
            const float v2 = simd_sum(fma(sb2.x, s2, sb2.y * sx0));
            const float v3 = simd_sum(fma(sb3.x, s3, sb3.y * sx0));
            if (lane == 0u) {
                q4_st_bf16x4(dst0 + r, float4(v0, v1, v2, v3));
            }
        }
    } else if (TIER == 2u) {
        const uint ts0 = sorted_slots[start];
        const uint ts1 = sorted_slots[start + 1u];
        float4 xt0[4], xt1[4];
        const float sx0 = ox_load16_swar(H + ulong(start)      * K + lane * 16u, xt0);
        const float sx1 = ox_load16_swar(H + ulong(start + 1u) * K + lane * 16u, xt1);
        device bfloat* dst0 = D_part + ulong(ts0) * N + row0;
        device bfloat* dst1 = D_part + ulong(ts1) * N + row0;
        for (uint r = 0u; r < RPS; r += 4u) {
            const uint ro = r * 32u;
            const uint2 w0 = wd_p[ro + 0u], w1 = wd_p[ro + 32u], w2 = wd_p[ro + 64u], w3 = wd_p[ro + 96u];
            half4 p0, p1, q0, q1, r0, r1, t0, t1;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            ox_unpack8_half(w0.x, p0, p1); ox_unpack8_half(w1.x, q0, q1);
            ox_unpack8_half(w2.x, r0, r1); ox_unpack8_half(w3.x, t0, t1);
            ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, xt0[0], xt0[1], u0, u1, u2, u3);
            ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, xt1[0], xt1[1], v0, v1, v2, v3);

            const ulong sb_r = s0_base + r * GROUPS;
            const float2 sb0 = down_meta.load(sb_r +  0ul), sb1 = down_meta.load(sb_r +  8ul);
            const float2 sb2 = down_meta.load(sb_r + 16ul), sb3 = down_meta.load(sb_r + 24ul);

            ox_unpack8_half(w0.y, p0, p1); ox_unpack8_half(w1.y, q0, q1);
            ox_unpack8_half(w2.y, r0, r1); ox_unpack8_half(w3.y, t0, t1);
            ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, xt0[2], xt0[3], u0, u1, u2, u3);
            ox_dot8_4way(p0, p1, q0, q1, r0, r1, t0, t1, xt1[2], xt1[3], v0, v1, v2, v3);

            const float a0 = simd_sum(fma(sb0.x, u0, sb0.y * sx0)), b0 = simd_sum(fma(sb0.x, v0, sb0.y * sx1));
            const float a1 = simd_sum(fma(sb1.x, u1, sb1.y * sx0)), b1 = simd_sum(fma(sb1.x, v1, sb1.y * sx1));
            const float a2 = simd_sum(fma(sb2.x, u2, sb2.y * sx0)), b2 = simd_sum(fma(sb2.x, v2, sb2.y * sx1));
            const float a3 = simd_sum(fma(sb3.x, u3, sb3.y * sx0)), b3 = simd_sum(fma(sb3.x, v3, sb3.y * sx1));
            if (lane == 0u) {
                q4_st_bf16x4(dst0 + r, float4(a0, a1, a2, a3));
                q4_st_bf16x4(dst1 + r, float4(b0, b1, b2, b3));
            }
        }
    } else {
        const uint cnt = exp_offsets[ae + 1u] - start;
        for (uint r = 0u; r < RPS; r += 4u) {
            const uint ro = r * 32u;
            const uint2 w0 = wd_p[ro + 0u], w1 = wd_p[ro + 32u], w2 = wd_p[ro + 64u], w3 = wd_p[ro + 96u];
            const ulong sb_r = s0_base + r * GROUPS;
            const float2 sb0 = down_meta.load(sb_r +  0ul), sb1 = down_meta.load(sb_r +  8ul);
            const float2 sb2 = down_meta.load(sb_r + 16ul), sb3 = down_meta.load(sb_r + 24ul);
            if (cnt == 3u) {
                ox_down_4rows<3u>(H, sorted_slots, D_part, w0, w1, w2, w3, sb0, sb1, sb2, sb3, start, 3u, row0 + r, lane);
            } else if (cnt == 4u) {
                ox_down_4rows<4u>(H, sorted_slots, D_part, w0, w1, w2, w3, sb0, sb1, sb2, sb3, start, 4u, row0 + r, lane);
            } else {
                for (uint base = 0u; base < cnt; base += 4u) {
                    ox_down_4rows<4u, false>(H, sorted_slots, D_part, w0, w1, w2, w3, sb0, sb1, sb2, sb3, start + base, min(4u, cnt - base), row0 + r, lane);
                }
            }
        }
    }
}

#define OX_DOWN_KERNEL(NAME, TIER, EXP)                                                       \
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
    ox_down_entry<TIER, EXP>(H, active_experts, exp_offsets, sorted_slots, num_active_experts,\
                             Wd, Sd, Bd, D_part, params.flags, tgpig, sg, lane);              \
}

OX_DOWN_KERNEL(qwen4_oxil_down_pack256_c1,     1u, false)
OX_DOWN_KERNEL(qwen4_oxil_down_pack256_c2,     2u, false)
OX_DOWN_KERNEL(qwen4_oxil_down_pack256_m3,     0u, false)
OX_DOWN_KERNEL(qwen4_oxil_down_pack256_c1_exp, 1u, true)
OX_DOWN_KERNEL(qwen4_oxil_down_pack256_c2_exp, 2u, true)
OX_DOWN_KERNEL(qwen4_oxil_down_pack256_m3_exp, 0u, true)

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
    float4 tot;
    if ((params.flags & OX_EXP_PRUNE_MASK) != 0u) {
        // Guard against unzeroed ScratchArena NaNs (NaN * 0.0f = NaN) and save DRAM bandwidth on pruned slots.
        const float s0 = scores[tok * 8u + 0u], s1 = scores[tok * 8u + 1u];
        const float s2 = scores[tok * 8u + 2u], s3 = scores[tok * 8u + 3u];
        const float s4 = scores[tok * 8u + 4u], s5 = scores[tok * 8u + 5u];
        const float s6 = scores[tok * 8u + 6u], s7 = scores[tok * 8u + 7u];
        const float4 p0 = (s0 != 0.0f) ? (q4_ld_bf16x4(D_part + (base_ts + 0ul) * Q4_HIDDEN_SIZE + col_off) * s0) : float4(0.0f);
        const float4 p1 = (s1 != 0.0f) ? (q4_ld_bf16x4(D_part + (base_ts + 1ul) * Q4_HIDDEN_SIZE + col_off) * s1) : float4(0.0f);
        const float4 p2 = (s2 != 0.0f) ? (q4_ld_bf16x4(D_part + (base_ts + 2ul) * Q4_HIDDEN_SIZE + col_off) * s2) : float4(0.0f);
        const float4 p3 = (s3 != 0.0f) ? (q4_ld_bf16x4(D_part + (base_ts + 3ul) * Q4_HIDDEN_SIZE + col_off) * s3) : float4(0.0f);
        const float4 p4 = (s4 != 0.0f) ? (q4_ld_bf16x4(D_part + (base_ts + 4ul) * Q4_HIDDEN_SIZE + col_off) * s4) : float4(0.0f);
        const float4 p5 = (s5 != 0.0f) ? (q4_ld_bf16x4(D_part + (base_ts + 5ul) * Q4_HIDDEN_SIZE + col_off) * s5) : float4(0.0f);
        const float4 p6 = (s6 != 0.0f) ? (q4_ld_bf16x4(D_part + (base_ts + 6ul) * Q4_HIDDEN_SIZE + col_off) * s6) : float4(0.0f);
        const float4 p7 = (s7 != 0.0f) ? (q4_ld_bf16x4(D_part + (base_ts + 7ul) * Q4_HIDDEN_SIZE + col_off) * s7) : float4(0.0f);
        tot = (((p0 + p1) + (p2 + p3)) + (p4 + p5)) + (p6 + p7);
    } else {
        const float4 p0 = q4_ld_bf16x4(D_part + (base_ts + 0ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 0u];
        const float4 p1 = q4_ld_bf16x4(D_part + (base_ts + 1ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 1u];
        const float4 p2 = q4_ld_bf16x4(D_part + (base_ts + 2ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 2u];
        const float4 p3 = q4_ld_bf16x4(D_part + (base_ts + 3ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 3u];
        const float4 p4 = q4_ld_bf16x4(D_part + (base_ts + 4ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 4u];
        const float4 p5 = q4_ld_bf16x4(D_part + (base_ts + 5ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 5u];
        const float4 p6 = q4_ld_bf16x4(D_part + (base_ts + 6ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 6u];
        const float4 p7 = q4_ld_bf16x4(D_part + (base_ts + 7ul) * Q4_HIDDEN_SIZE + col_off) * scores[tok * 8u + 7u];
        tot = (((p0 + p1) + (p2 + p3)) + (p4 + p5)) + (p6 + p7);
    }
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
