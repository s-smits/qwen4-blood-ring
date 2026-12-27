#include "common.h"

#pragma clang fp reassociate(off)

// ============================================================================
// OXIL 1-TG Cross-Stream MoE Route-Pack & 4-Tier Count-Specialized Q4 g64 Kernels
// Metal 3.2, Apple7-compatible (zero Apple9-only bfloat MMA or Metal 4 ops).
//
// Targets M_tot = T <= 32 (T * 8 <= 256 active slots) for Qwen4-35B-A3B:
//   H = 2048, NI = 512, NE = 256, TOPK = 8, Q4 g64 (GROUPS_GU=32, GROUPS_DN=8).
//
// Architecture (LPT-Ordered, 4-Tier Count-Specialized PSOs):
//   1. `qwen4_oxil_route_pack_256`:
//        1-TG (256 threads = 8 SGs), register-only exact BF16 softmax + top-8
//        + parallel 256-bin histogram / 4-tier LPT prefix-sum / scatter:
//          Tier 0 (cnt >= 5): active_experts[0     .. base1-1] -> `m5` (4-SG half8x8 MMA)
//          Tier 1 (cnt 3..4): active_experts[base1 .. base2-1] -> `m3` (0-SRAM 0-ULP scalar)
//          Tier 2 (cnt == 2): active_experts[base2 .. base3-1] -> `c2` (0-SRAM 0-ULP scalar)
//          Tier 3 (cnt == 1): active_experts[base3 .. tot-1]   -> `c1` (0-SRAM 0-ULP scalar)
//        Emits per-tier indirect dispatch args (24 uints = 96 B) and tier bases
//        in num_active_experts[0..4] with zero extra GPU sync.
//   2. `qwen4_oxil_gu_pack256_{m5,m3,c2,c1}`:
//        - `m5`: 4-SG simdgroup_half8x8 MMA, BN=16 (32 TGs/exp), BK=64 (=gs), BM=8/16,
//                2-step double-prefetch, 6,912 B SRAM (<= 8 KiB -> >= 4 TGs/core on Apple7),
//                branchless masked X loads, no *64 overflow hazard, TG=(32,4,1)
//        - `m3`/`c2`: 0-SRAM 2-row/SG fused 4-way FMA (`X` loaded once/4 weights), TG=(32,2,1)
//        - `c1`: 0-SRAM 2-row/SG split Wg-then-Wu (`maxTG=1024`, 2 DRAM streams/pass), TG=(32,2,1)
//   3. `qwen4_oxil_down_pack256_{m5,m3,c2,c1}`:
//        - `m5`: 4-SG simdgroup_half8x8 MMA, BN=32 (64 TGs/exp), BK=64 (=gs), BM=8/16,
//                2-step double-prefetch, 6,912 B SRAM (<= 8 KiB), branchless masked H loads, TG=(32,4,1)
//        - `m3`: 0-SRAM 4-row/SG single-unpack loop (`RPS=4`, 16 rows/TG, `maxTG=1024`), TG=(32,4,1)
//        - `c2`: 0-SRAM 8-row/SG 4-way FMA reuse (`RPS=8`, 16 rows/TG, `maxTG=1024`), TG=(32,2,1)
//        - `c1`: 0-SRAM 4-row/SG (`RPS=4`, 16 rows/TG, `maxTG=1024`), TG=(32,4,1)
//   4. `qwen4_oxil_reduce_bf16`:
//        Vectorized 128-bit pair-streaming 8-expert binary-tree weighted sum + optional shared_y add.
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

// 1-shift zero-I2F Apple7 half2 SWAR unpack of 8 Q4 nibbles into 2 half4 vectors (0-ULP exact).
// Uses `fma((w & 0x00F000F0) | 0x64006400, 0.0625h, -64.0h)` to eliminate 2 integer shifts per word.
static inline void ox_unpack8_half(uint32_t w, thread half4& q0, thread half4& q1) {
    const uint32_t w8 = w >> 8u;
    const half2 h04 = as_type<half2>((w  & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 h15 = fma(as_type<half2>((w  & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h);
    const half2 h26 = as_type<half2>((w8 & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 h37 = fma(as_type<half2>((w8 & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h);
    q0 = half4(h04.x, h15.x, h26.x, h37.x);
    q1 = half4(h04.y, h15.y, h26.y, h37.y);
}

// 2-way interleaved 8-element SWAR dot (0-ULP sequential order, 8 live unpack regs).
static inline void ox_dot8_2way(
    uint32_t wa, uint32_t wb, float4 x0, float4 x1,
    thread float& s0, thread float& s1
) {
    half4 a0, a1, b0, b1;
    ox_unpack8_half(wa, a0, a1);
    ox_unpack8_half(wb, b0, b1);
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

// Dequantize 16 Q4 nibbles to FP16 on the 2x-rate FP16 pipe (unscaled, zero *64 overflow hazard).
static inline void ox_dequant16_to_smem(uint2 pw, float2 sb, threadgroup half4* dst) {
    const half sc = half(sb.x), bi = half(sb.y);
    half4 q0, q1, q2, q3;
    ox_unpack8_half(pw.x, q0, q1);
    ox_unpack8_half(pw.y, q2, q3);
    dst[0] = fma(q0, sc, bi);
    dst[1] = fma(q1, sc, bi);
    dst[2] = fma(q2, sc, bi);
    dst[3] = fma(q3, sc, bi);
}

template <uint NM, uint BK, uint BK_PAD>
static inline void ox_mma_kstep_acc(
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

// Singleton (cnt == 1) 2-row/SG Q4 GU: split Wg-then-Wu cuts active DRAM streams
// from 4 -> 2 and live registers into maxTG=1024 on Apple7 while staying 0-ULP exact.
static inline void ox_gu_c1_gthenu(
    const device bfloat* X,
    const device uint2*  Wg2,
    Q4Affine             gate_meta,
    const device uint2*  Wu2,
    Q4Affine             up_meta,
    const device uint32_t* sorted_slots,
    device bfloat*       H,
    ulong base_r0,
    uint  row0,
    uint  pos_base,
    uint  lane
) {
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    const uint tok = sorted_slots[pos_base] >> 3u;
    const uint x_off = tok * K + lane * 16u;
    const ulong s0_base = base_r0 * GROUPS + (lane >> 2u);

    float g0 = 0.0f, g1 = 0.0f;
    {
        const device uint2* wg_p = Wg2 + base_r0 * 128ul + lane;
        for (uint kb = 0u; kb < 4u; ++kb) {
            const uint k32 = kb * 32u;
            const uint2 w0 = wg_p[k32], w1 = wg_p[128u + k32];
            const uint k_off = kb * 512u;
            float4 x0, x1;
            ox_ld_bf16x8(X + (x_off + k_off), x0, x1);
            float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
            float q0 = 0.0f, q1 = 0.0f;
            ox_dot8_2way(w0.x, w1.x, x0, x1, q0, q1);
            const ulong so0 = s0_base + kb * 8u;
            const float2 sb0 = gate_meta.load(so0), sb1 = gate_meta.load(so0 + GROUPS);
            float4 x2, x3;
            ox_ld_bf16x8(X + (x_off + k_off + 8u), x2, x3);
            sx += (x2.x + x2.y) + (x2.z + x2.w);
            sx += (x3.x + x3.y) + (x3.z + x3.w);
            ox_dot8_2way(w0.y, w1.y, x2, x3, q0, q1);
            g0 += fma(sb0.x, q0, sb0.y * sx);
            g1 += fma(sb1.x, q1, sb1.y * sx);
        }
    }
    const float vg0 = simd_sum(g0), vg1 = simd_sum(g1);

    float u0 = 0.0f, u1 = 0.0f;
    {
        const device uint2* wu_p = Wu2 + base_r0 * 128ul + lane;
        for (uint kb = 0u; kb < 4u; ++kb) {
            const uint k32 = kb * 32u;
            const uint2 w0 = wu_p[k32], w1 = wu_p[128u + k32];
            const uint k_off = kb * 512u;
            float4 x0, x1;
            ox_ld_bf16x8(X + (x_off + k_off), x0, x1);
            float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
            float q0 = 0.0f, q1 = 0.0f;
            ox_dot8_2way(w0.x, w1.x, x0, x1, q0, q1);
            const ulong so0 = s0_base + kb * 8u;
            const float2 sb0 = up_meta.load(so0), sb1 = up_meta.load(so0 + GROUPS);
            float4 x2, x3;
            ox_ld_bf16x8(X + (x_off + k_off + 8u), x2, x3);
            sx += (x2.x + x2.y) + (x2.z + x2.w);
            sx += (x3.x + x3.y) + (x3.z + x3.w);
            ox_dot8_2way(w0.y, w1.y, x2, x3, q0, q1);
            u0 += fma(sb0.x, q0, sb0.y * sx);
            u1 += fma(sb1.x, q1, sb1.y * sx);
        }
    }
    const float vu0 = simd_sum(u0), vu1 = simd_sum(u1);

    if (lane == 0u) {
        *reinterpret_cast<device vec<bfloat, 2>*>(H + ulong(pos_base) * M + row0) = vec<bfloat, 2>(
            ox_bf16_swiglu(vg0, vu0), ox_bf16_swiglu(vg1, vu1)
        );
    }
}

// 2-row x MAX_C-token Q4 GU chunk for `c2` and `m3` (cnt=2..4; 4-way FMA, 1x X loads, 0-ULP exact).
template <uint MAX_C>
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
    uint  lane
) {
    constexpr uint K = Q4_HIDDEN_SIZE;
    constexpr uint M = Q4_MOE_INTER;
    constexpr uint GROUPS = 32u;

    uint  x_off[MAX_C];
    float g0[MAX_C], u0[MAX_C], g1[MAX_C], u1[MAX_C];
    #pragma unroll
    for (uint t = 0u; t < MAX_C; ++t) {
        const uint tok = sorted_slots[pos_base + t] >> 3u;
        x_off[t] = tok * K + lane * 16u;
        g0[t] = 0.0f; u0[t] = 0.0f; g1[t] = 0.0f; u1[t] = 0.0f;
    }

    const device uint2* wg_p = Wg2 + base_r0 * 128ul + lane;
    const device uint2* wu_p = Wu2 + base_r0 * 128ul + lane;
    const ulong s0_base = base_r0 * GROUPS + (lane >> 2u);

    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint k32 = kb * 32u;
        const uint2 wg0 = wg_p[k32], wu0 = wu_p[k32], wg1 = wg_p[128u + k32], wu1 = wu_p[128u + k32];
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
            float4 x0, x1;
            ox_ld_bf16x8(X + (x_off[t] + k_off), x0, x1);
            float s = (x0.x + x0.y) + (x0.z + x0.w);
            s += (x1.x + x1.y) + (x1.z + x1.w);
            sx[t] = s;
            ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x0, x1, qg0[t], qu0[t], qg1[t], qu1[t]);
        }

        // Overlap deferred metadata DRAM loads with w.y unpack+dot while keeping 8 float regs dead in 1st half.
        const ulong so0 = s0_base + kb * 8u;
        const float2 sbg0 = gate_meta.load(so0),          sbu0 = up_meta.load(so0);
        const float2 sbg1 = gate_meta.load(so0 + GROUPS), sbu1 = up_meta.load(so0 + GROUPS);

        ox_unpack8_half(wg0.y, a0, a1); ox_unpack8_half(wu0.y, b0, b1);
        ox_unpack8_half(wg1.y, c0, c1); ox_unpack8_half(wu1.y, d0, d1);
        #pragma unroll
        for (uint t = 0u; t < MAX_C; ++t) {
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

    #pragma unroll
    for (uint t = 0u; t < MAX_C; ++t) {
        const float vg0 = simd_sum(g0[t]), vu0 = simd_sum(u0[t]);
        const float vg1 = simd_sum(g1[t]), vu1 = simd_sum(u1[t]);
        if (lane == 0u) {
            *reinterpret_cast<device vec<bfloat, 2>*>(H + ulong(pos_base + t) * M + row0) = vec<bfloat, 2>(
                ox_bf16_swiglu(vg0, vu0), ox_bf16_swiglu(vg1, vu1)
            );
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
// 1. Single-TG Cross-Stream Route + 4-Tier LPT Expert Bucketing (`T <= 32`)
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
            #pragma unroll
            for (uint i = 0u; i < 5u; ++i) num_active_experts[i] = 0u;
            exp_offsets[0] = 0u;
            #pragma unroll
            for (uint i = 0u; i < 24u; ++i) indirect_args[i] = 0u;
        }
        return;
    }

    const uint total_slots = T * Q4_MOE_TOPK;
    const bool norm_topk = (params.flags & OX_FLAG_NORM_TOPK) != 0u;

    threadgroup uint raw_exp[256];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_ae_tot[4][8], sg_ae_off[4][8];
    threadgroup uint sg_sl_tot[4][8], sg_sl_off[4][8];
    threadgroup uint tier_ae_base[4], tier_sl_base[4];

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
    const uint a0 = (c >= 5u)            ? 1u : 0u;
    const uint a1 = (c == 3u || c == 4u) ? 1u : 0u;
    const uint a2 = (c == 2u)            ? 1u : 0u;
    const uint a3 = (c == 1u)            ? 1u : 0u;
    const uint s0 = (c >= 5u)            ? c  : 0u;
    const uint s1 = (c == 3u || c == 4u) ? c  : 0u;
    const uint s2 = (c == 2u)            ? 2u : 0u;
    const uint s3 = (c == 1u)            ? 1u : 0u;

    const uint a0_ex = simd_prefix_exclusive_sum(a0);
    const uint a1_ex = simd_prefix_exclusive_sum(a1);
    const uint a2_ex = simd_prefix_exclusive_sum(a2);
    const uint a3_ex = simd_prefix_exclusive_sum(a3);
    const uint s0_ex = simd_prefix_exclusive_sum(s0);
    const uint s1_ex = simd_prefix_exclusive_sum(s1);
    const uint s2_ex = simd_prefix_exclusive_sum(s2);
    const uint s3_ex = simd_prefix_exclusive_sum(s3);

    if (lane == 31u) {
        sg_ae_tot[0][sg] = a0_ex + a0; sg_ae_tot[1][sg] = a1_ex + a1;
        sg_ae_tot[2][sg] = a2_ex + a2; sg_ae_tot[3][sg] = a3_ex + a3;
        sg_sl_tot[0][sg] = s0_ex + s0; sg_sl_tot[1][sg] = s1_ex + s1;
        sg_sl_tot[2][sg] = s2_ex + s2; sg_sl_tot[3][sg] = s3_ex + s3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint at0 = (lane < 8u) ? sg_ae_tot[0][lane] : 0u;
        const uint at1 = (lane < 8u) ? sg_ae_tot[1][lane] : 0u;
        const uint at2 = (lane < 8u) ? sg_ae_tot[2][lane] : 0u;
        const uint at3 = (lane < 8u) ? sg_ae_tot[3][lane] : 0u;
        const uint st0 = (lane < 8u) ? sg_sl_tot[0][lane] : 0u;
        const uint st1 = (lane < 8u) ? sg_sl_tot[1][lane] : 0u;
        const uint st2 = (lane < 8u) ? sg_sl_tot[2][lane] : 0u;
        const uint st3 = (lane < 8u) ? sg_sl_tot[3][lane] : 0u;

        const uint ap0 = simd_prefix_exclusive_sum(at0);
        const uint ap1 = simd_prefix_exclusive_sum(at1);
        const uint ap2 = simd_prefix_exclusive_sum(at2);
        const uint ap3 = simd_prefix_exclusive_sum(at3);
        const uint sp0 = simd_prefix_exclusive_sum(st0);
        const uint sp1 = simd_prefix_exclusive_sum(st1);
        const uint sp2 = simd_prefix_exclusive_sum(st2);
        const uint sp3 = simd_prefix_exclusive_sum(st3);

        if (lane < 8u) {
            sg_ae_off[0][lane] = ap0; sg_ae_off[1][lane] = ap1;
            sg_ae_off[2][lane] = ap2; sg_ae_off[3][lane] = ap3;
            sg_sl_off[0][lane] = sp0; sg_sl_off[1][lane] = sp1;
            sg_sl_off[2][lane] = sp2; sg_sl_off[3][lane] = sp3;
        }
        if (lane == 7u) {
            const uint tot_a0 = ap0 + at0, tot_a1 = ap1 + at1, tot_a2 = ap2 + at2, tot_a3 = ap3 + at3;
            const uint tot_s0 = sp0 + st0, tot_s1 = sp1 + st1, tot_s2 = sp2 + st2, tot_s3 = sp3 + st3;
            const uint base1 = tot_a0;
            const uint base2 = base1 + tot_a1;
            const uint base3 = base2 + tot_a2;
            const uint tot_act = base3 + tot_a3;
            tier_ae_base[0] = 0u; tier_ae_base[1] = base1; tier_ae_base[2] = base2; tier_ae_base[3] = base3;
            tier_sl_base[0] = 0u; tier_sl_base[1] = tot_s0; tier_sl_base[2] = tot_s0 + tot_s1; tier_sl_base[3] = tot_s0 + tot_s1 + tot_s2;

            num_active_experts[0] = tot_act;
            num_active_experts[1] = base1;
            num_active_experts[2] = base2;
            num_active_experts[3] = base3;
            num_active_experts[4] = tot_a0;
            exp_offsets[tot_act]  = tot_s0 + tot_s1 + tot_s2 + tot_s3;

            // Tier 0 (m5, cnt>=5): GU MMA (1, 32, tot_a0) TG=(32,4,1), Down MMA (64, tot_a0, 1) TG=(32,4,1)
            indirect_args[0]  = 1u;   indirect_args[1]  = 32u;    indirect_args[2]  = tot_a0;
            indirect_args[3]  = 64u;  indirect_args[4]  = tot_a0; indirect_args[5]  = 1u;
            // Tier 1 (m3, cnt=3..4): GU (1, 128, tot_a1) TG=(32,2,1), Down (128, tot_a1, 1) TG=(32,4,1)
            indirect_args[6]  = 1u;   indirect_args[7]  = 128u;   indirect_args[8]  = tot_a1;
            indirect_args[9]  = 128u; indirect_args[10] = tot_a1; indirect_args[11] = 1u;
            // Tier 2 (c2, cnt==2): GU (1, 128, tot_a2) TG=(32,2,1), Down (128, tot_a2, 1) TG=(32,2,1)
            indirect_args[12] = 1u;   indirect_args[13] = 128u;   indirect_args[14] = tot_a2;
            indirect_args[15] = 128u; indirect_args[16] = tot_a2; indirect_args[17] = 1u;
            // Tier 3 (c1, cnt==1): GU (1, 128, tot_a3) TG=(32,2,1), Down (128, tot_a3, 1) TG=(32,4,1)
            indirect_args[18] = 1u;   indirect_args[19] = 128u;   indirect_args[20] = tot_a3;
            indirect_args[21] = 128u; indirect_args[22] = tot_a3; indirect_args[23] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c > 0u) {
        const uint tier = (c >= 5u) ? 0u : ((c >= 3u) ? 1u : ((c == 2u) ? 2u : 3u));
        const uint a_ex = (c >= 5u) ? a0_ex : ((c >= 3u) ? a1_ex : ((c == 2u) ? a2_ex : a3_ex));
        const uint s_ex = (c >= 5u) ? s0_ex : ((c >= 3u) ? s1_ex : ((c == 2u) ? s2_ex : s3_ex));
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
// 2. Count-Specialized Q4 g64 Gate + Up + SwiGLU (`c1`, `c2`, `m3`, `m5`)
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

    const uint ae_base = (TIER == 3u) ? num_active_experts[1]
                       : (TIER == 2u) ? num_active_experts[2]
                                      : num_active_experts[3];
    const uint ae = ae_base + tgpig.z;
    const uint row0 = tgpig.y * 4u + sg * 2u;
    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];
    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    const ulong base_r0 = ulong(exp_id) * M + row0;

    if (TIER == 1u) {
        ox_gu_c1_gthenu(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, lane);
    } else if (TIER == 2u) {
        ox_gu_2rows<2u>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, lane);
    } else {
        const uint cnt = exp_offsets[ae + 1u] - start;
        if (cnt == 3u) {
            ox_gu_2rows<3u>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, lane);
        } else {
            ox_gu_2rows<4u>(X, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, lane);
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
OX_GU_KERNEL(qwen4_oxil_gu_pack256_m3, 3u)

// Tier 0 (`m5`, cnt >= 5): 4-SG simdgroup_half8x8 MMA, BN=16 (32 TGs/exp), BK=64, BM=8/16, 6.75 KiB SRAM.
template <uint TILE_M>
static inline void ox_gu_m5_mma_tile(
    threadgroup half*      smem_h,
    const device bfloat*   X,
    const device uint32_t* sorted_slots,
    const device uint2*    w_src2,
    Q4Affine               w_meta,
    ulong                  w_sbase,
    device bfloat*         H,
    uint row0, uint pos_base, uint chunk,
    uint tid, uint sg,
    bool is_up, uint wr, uint wc
) {
    constexpr uint NM = TILE_M / 8u;
    constexpr uint BK = 64u, BK_PAD = 72u;
    threadgroup half* Xs  = smem_h;
    threadgroup half* Wgs = smem_h + 16u * BK_PAD;
    threadgroup half* Wus = Wgs + 16u * BK_PAD;

    const uint xr = (TILE_M == 8u) ? (tid >> 4u) : (tid >> 3u);
    const uint xc = (TILE_M == 8u) ? ((tid & 15u) << 2u) : ((tid & 7u) << 3u);
    const uint xm32 = (xr < chunk) ? 0xFFFFFFFFu : 0u;
    const uint tok = (xr < chunk) ? (sorted_slots[pos_base + xr] >> 3u) : 0u;
    const device ushort* x_row = reinterpret_cast<const device ushort*>(X + ulong(tok) * Q4_HIDDEN_SIZE + xc);
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>((is_up ? Wus : Wgs) + wr * BK_PAD + wc);
    const uint sg_col = (sg & 1u) * 8u;

    simdgroup_float8x8 acc[NM];
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) acc[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint2 pf_w0 = w_src2[0u];
    uint2 pf_w1 = w_src2[4u];
    float2 pf_sb0 = w_meta.load(w_sbase + 0ul);
    float2 pf_sb1 = w_meta.load(w_sbase + 1ul);

    for (uint g = 0u; g < 32u; g += 2u) {
        const uint k0 = g * 64u;
        if (TILE_M == 8u) {
            const ushort4 raw = (*reinterpret_cast<const device ushort4*>(x_row + k0)) & ushort(xm32);
            xdst[0] = q4_clamp_h4(q4_u16x4_to_f4(raw));
        } else {
            float4 f0, f1;
            q4_uint4_to_f32x2((*reinterpret_cast<const device uint4*>(x_row + k0)) & xm32, f0, f1);
            xdst[0] = q4_clamp_h4(f0); xdst[1] = q4_clamp_h4(f1);
        }
        ox_dequant16_to_smem(pf_w0, pf_sb0, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g + 2u < 32u) {
            pf_w0  = w_src2[(g + 2u) * 4u];
            pf_sb0 = w_meta.load(w_sbase + ulong(g + 2u));
        }
        ox_mma_kstep_acc<NM, BK, BK_PAD>(Xs, (sg < 2u) ? Wgs : Wus, sg_col, acc);

        const uint k1 = k0 + 64u;
        if (TILE_M == 8u) {
            const ushort4 raw = (*reinterpret_cast<const device ushort4*>(x_row + k1)) & ushort(xm32);
            xdst[0] = q4_clamp_h4(q4_u16x4_to_f4(raw));
        } else {
            float4 f0, f1;
            q4_uint4_to_f32x2((*reinterpret_cast<const device uint4*>(x_row + k1)) & xm32, f0, f1);
            xdst[0] = q4_clamp_h4(f0); xdst[1] = q4_clamp_h4(f1);
        }
        ox_dequant16_to_smem(pf_w1, pf_sb1, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g + 3u < 32u) {
            pf_w1  = w_src2[(g + 3u) * 4u];
            pf_sb1 = w_meta.load(w_sbase + ulong(g + 3u));
        }
        ox_mma_kstep_acc<NM, BK, BK_PAD>(Xs, (sg < 2u) ? Wgs : Wus, sg_col, acc);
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
        const uint idx = tid + p * 128u;
        const uint r = idx >> 4u, c = idx & 15u;
        if (r < chunk) {
            H[ulong(pos_base + r) * Q4_MOE_INTER + row0 + c] = ox_bf16_swiglu(stage_g[idx], stage_u[idx]);
        }
    }
    if (TILE_M == 16u) threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void qwen4_oxil_gu_pack256_m5(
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
    alignas(16) threadgroup half smem_h[48u * 72u]; // 6,912 B <= 8 KiB
    const uint tid = sg * 32u + lane;
    const uint ae = tgpig.z;
    const uint row0 = tgpig.y * 16u;
    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];
    const uint cnt    = exp_offsets[ae + 1u] - start;

    const bool is_up = (tid >= 64u);
    const uint lt = tid & 63u;
    const uint wr = lt >> 2u;
    const uint wc_blk = lt & 3u;
    const ulong gn = ulong(exp_id) * Q4_MOE_INTER + row0 + wr;
    const device uint2* w_src2 = reinterpret_cast<const device uint2*>(is_up ? Wu : Wg) + gn * 128ul + wc_blk;
    const Q4Affine w_meta = is_up
        ? Q4Affine{Su, Bu, q4_packed(params.flags, Q4_UP)}
        : Q4Affine{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    const ulong w_sbase = gn * 32ul;

    if (cnt <= 8u) {
        ox_gu_m5_mma_tile<8u>(smem_h, X, sorted_slots, w_src2, w_meta, w_sbase, H, row0, start, cnt, tid, sg, is_up, wr, wc_blk << 4u);
    } else {
        for (uint base = 0u; base < cnt; base += 16u) {
            ox_gu_m5_mma_tile<16u>(smem_h, X, sorted_slots, w_src2, w_meta, w_sbase, H, row0, start + base, min(16u, cnt - base), tid, sg, is_up, wr, wc_blk << 4u);
        }
    }
}

// ============================================================================
// 3. Count-Specialized Q4 g64 Down Projection (`c1`, `c2`, `m3`, `m5`)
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
    constexpr uint RPS = (TIER == 2u) ? 8u : 4u;

    const uint ae_base = (TIER == 3u) ? num_active_experts[1]
                       : (TIER == 2u) ? num_active_experts[2]
                                      : num_active_experts[3];
    const uint ae = ae_base + tgpig.y;
    const uint row0 = tgpig.x * 16u + sg * RPS;
    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];
    const ulong base0 = ulong(exp_id) * N + row0;
    const device uint2* wd_p = reinterpret_cast<const device uint2*>(Wd) + base0 * 32ul + lane;
    const ulong s0_base = base0 * GROUPS + (lane >> 2u);

    if (TIER == 1u) {
        const uint ts0 = sorted_slots[start];
        const uint2 w0 = wd_p[0u], w1 = wd_p[32u], w2 = wd_p[64u], w3 = wd_p[96u];
        float4 xt0[4];
        const float sx0 = ox_load16_swar(H + ulong(start) * K + lane * 16u, xt0);
        half4 a0, a1, b0, b1, c0, c1, d0, d1;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        ox_unpack8_half(w0.x, a0, a1); ox_unpack8_half(w1.x, b0, b1);
        ox_unpack8_half(w2.x, c0, c1); ox_unpack8_half(w3.x, d0, d1);
        ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, xt0[0], xt0[1], s0, s1, s2, s3);

        const float2 sb0 = down_meta.load(s0_base +  0ul), sb1 = down_meta.load(s0_base +  8ul);
        const float2 sb2 = down_meta.load(s0_base + 16ul), sb3 = down_meta.load(s0_base + 24ul);

        ox_unpack8_half(w0.y, a0, a1); ox_unpack8_half(w1.y, b0, b1);
        ox_unpack8_half(w2.y, c0, c1); ox_unpack8_half(w3.y, d0, d1);
        ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, xt0[2], xt0[3], s0, s1, s2, s3);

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
        // Tier 1 (`m3`, cnt=3..4): 4-SG single-unpack loop (RPS=4, 16 rows/TG, 0 q[]/sx[] arrays, 0-ULP).
        const uint cnt = exp_offsets[ae + 1u] - start;
        const uint2 w0 = wd_p[0u], w1 = wd_p[32u], w2 = wd_p[64u], w3 = wd_p[96u];
        const float2 sb0 = down_meta.load(s0_base +  0ul), sb1 = down_meta.load(s0_base +  8ul);
        const float2 sb2 = down_meta.load(s0_base + 16ul), sb3 = down_meta.load(s0_base + 24ul);
        half4 ax0, ax1, bx0, bx1, cx0, cx1, dx0, dx1;
        half4 ay0, ay1, by0, by1, cy0, cy1, dy0, dy1;
        ox_unpack8_half(w0.x, ax0, ax1); ox_unpack8_half(w1.x, bx0, bx1);
        ox_unpack8_half(w2.x, cx0, cx1); ox_unpack8_half(w3.x, dx0, dx1);
        ox_unpack8_half(w0.y, ay0, ay1); ox_unpack8_half(w1.y, by0, by1);
        ox_unpack8_half(w2.y, cy0, cy1); ox_unpack8_half(w3.y, dy0, dy1);
        for (uint t = 0u; t < cnt; ++t) {
            float4 x0, x1, x2, x3;
            const device bfloat* hp = H + ulong(start + t) * K + lane * 16u;
            ox_ld_bf16x8(hp, x0, x1);
            float sx = (x0.x + x0.y) + (x0.z + x0.w);
            sx += (x1.x + x1.y) + (x1.z + x1.w);
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            ox_dot8_4way(ax0, ax1, bx0, bx1, cx0, cx1, dx0, dx1, x0, x1, q0, q1, q2, q3);
            ox_ld_bf16x8(hp + 8u, x2, x3);
            sx += (x2.x + x2.y) + (x2.z + x2.w);
            sx += (x3.x + x3.y) + (x3.z + x3.w);
            ox_dot8_4way(ay0, ay1, by0, by1, cy0, cy1, dy0, dy1, x2, x3, q0, q1, q2, q3);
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
OX_DOWN_KERNEL(qwen4_oxil_down_pack256_m3, 3u)

// Tier 0 (`m5`, cnt >= 5): 4-SG simdgroup_half8x8 MMA, BN=32 (64 TGs/exp), BK=64, BM=8/16, 6.75 KiB SRAM.
template <uint TILE_M>
static inline void ox_down_m5_mma_tile(
    threadgroup half*      smem_h,
    const device bfloat*   H,
    const device uint32_t* sorted_slots,
    const device uint2*    wd_src2,
    Q4Affine               down_meta,
    ulong                  w_sbase,
    device bfloat*         D_part,
    uint row0, uint pos_base, uint chunk,
    uint tid, uint sg, uint wr, uint wc
) {
    constexpr uint NM = TILE_M / 8u;
    constexpr uint BK = 64u, BK_PAD = 72u;
    threadgroup half* Hs  = smem_h;
    threadgroup half* Wds = smem_h + 16u * BK_PAD;

    const uint xr = (TILE_M == 8u) ? (tid >> 4u) : (tid >> 3u);
    const uint xc = (TILE_M == 8u) ? ((tid & 15u) << 2u) : ((tid & 7u) << 3u);
    const uint xm32 = (xr < chunk) ? 0xFFFFFFFFu : 0u;
    const device ushort* h_row = reinterpret_cast<const device ushort*>(
        H + ulong(pos_base + min(xr, chunk - 1u)) * Q4_MOE_INTER + xc);
    threadgroup half4* hdst = reinterpret_cast<threadgroup half4*>(Hs + xr * BK_PAD + xc);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Wds + wr * BK_PAD + wc);
    const uint sg_col = sg * 8u;

    simdgroup_float8x8 acc[NM];
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) acc[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint2 pf_w0 = wd_src2[0u];
    uint2 pf_w1 = wd_src2[4u];
    float2 pf_sb0 = down_meta.load(w_sbase + 0ul);
    float2 pf_sb1 = down_meta.load(w_sbase + 1ul);

    #pragma unroll
    for (uint g = 0u; g < 8u; g += 2u) {
        const uint k0 = g * 64u;
        if (TILE_M == 8u) {
            const ushort4 raw = (*reinterpret_cast<const device ushort4*>(h_row + k0)) & ushort(xm32);
            hdst[0] = q4_clamp_h4(q4_u16x4_to_f4(raw));
        } else {
            float4 f0, f1;
            q4_uint4_to_f32x2((*reinterpret_cast<const device uint4*>(h_row + k0)) & xm32, f0, f1);
            hdst[0] = q4_clamp_h4(f0); hdst[1] = q4_clamp_h4(f1);
        }
        ox_dequant16_to_smem(pf_w0, pf_sb0, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g + 2u < 8u) {
            pf_w0  = wd_src2[(g + 2u) * 4u];
            pf_sb0 = down_meta.load(w_sbase + ulong(g + 2u));
        }
        ox_mma_kstep_acc<NM, BK, BK_PAD>(Hs, Wds, sg_col, acc);

        const uint k1 = k0 + 64u;
        if (TILE_M == 8u) {
            const ushort4 raw = (*reinterpret_cast<const device ushort4*>(h_row + k1)) & ushort(xm32);
            hdst[0] = q4_clamp_h4(q4_u16x4_to_f4(raw));
        } else {
            float4 f0, f1;
            q4_uint4_to_f32x2((*reinterpret_cast<const device uint4*>(h_row + k1)) & xm32, f0, f1);
            hdst[0] = q4_clamp_h4(f0); hdst[1] = q4_clamp_h4(f1);
        }
        ox_dequant16_to_smem(pf_w1, pf_sb1, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g + 3u < 8u) {
            pf_w1  = wd_src2[(g + 3u) * 4u];
            pf_sb1 = down_meta.load(w_sbase + ulong(g + 3u));
        }
        ox_mma_kstep_acc<NM, BK, BK_PAD>(Hs, Wds, sg_col, acc);
    }

    threadgroup float* stage = reinterpret_cast<threadgroup float*>(smem_h);
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) {
        simdgroup_store(acc[m], stage + (m * 8u) * 32u + sg_col, 32u, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = tid >> 3u;
    const uint c4 = (tid & 7u) * 4u;
    if (r < chunk) {
        const uint ts = sorted_slots[pos_base + r];
        const threadgroup float* sp = stage + r * 32u + c4;
        q4_st_bf16x4(D_part + ulong(ts) * Q4_HIDDEN_SIZE + row0 + c4, float4(sp[0], sp[1], sp[2], sp[3]));
    }
    if (TILE_M == 16u) threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void qwen4_oxil_down_pack256_m5(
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
    alignas(16) threadgroup half smem_h[48u * 72u]; // 6,912 B <= 8 KiB
    const uint tid = sg * 32u + lane;
    const uint ae = tgpig.y;
    const uint row0 = tgpig.x * 32u;
    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];
    const uint cnt    = exp_offsets[ae + 1u] - start;

    const uint wr = tid >> 2u;
    const uint wc_blk = tid & 3u;
    const ulong gn = ulong(exp_id) * Q4_HIDDEN_SIZE + row0 + wr;
    const device uint2* wd_src2 = reinterpret_cast<const device uint2*>(Wd) + gn * 32ul + wc_blk;
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    const ulong w_sbase = gn * 8ul;

    if (cnt <= 8u) {
        ox_down_m5_mma_tile<8u>(smem_h, H, sorted_slots, wd_src2, down_meta, w_sbase, D_part, row0, start, cnt, tid, sg, wr, wc_blk << 4u);
    } else {
        for (uint base = 0u; base < cnt; base += 16u) {
            ox_down_m5_mma_tile<16u>(smem_h, H, sorted_slots, wd_src2, down_meta, w_sbase, D_part, row0, start + base, min(16u, cnt - base), tid, sg, wr, wc_blk << 4u);
        }
    }
}

// ============================================================================
// 4. Vectorized 128-bit Pair-Streaming 8-Expert Weighted Sum + Optional Shared Add
//    Dispatch: grid = (2, T, 1), TG = (128, 1, 1) (128 threads x 8 BF16 = 1024/TG)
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
    const uint col8 = tgpig.x * 128u + tid;
    if (tok >= params.num_tokens || col8 >= 256u) {
        return;
    }

    const ulong col_off = ulong(col8) * 8ul;
    const ulong base_ts = ulong(tok) * 8ul;
    const device float* sc = scores + tok * 8u;

    float4 a0, b0, a1, b1;
    q4_ld_bf16x8(D_part + (base_ts + 0ul) * Q4_HIDDEN_SIZE + col_off, a0, b0);
    q4_ld_bf16x8(D_part + (base_ts + 1ul) * Q4_HIDDEN_SIZE + col_off, a1, b1);
    float4 lo = a0 * sc[0] + a1 * sc[1];
    float4 hi = b0 * sc[0] + b1 * sc[1];

    q4_ld_bf16x8(D_part + (base_ts + 2ul) * Q4_HIDDEN_SIZE + col_off, a0, b0);
    q4_ld_bf16x8(D_part + (base_ts + 3ul) * Q4_HIDDEN_SIZE + col_off, a1, b1);
    lo += (a0 * sc[2] + a1 * sc[3]);
    hi += (b0 * sc[2] + b1 * sc[3]);

    q4_ld_bf16x8(D_part + (base_ts + 4ul) * Q4_HIDDEN_SIZE + col_off, a0, b0);
    q4_ld_bf16x8(D_part + (base_ts + 5ul) * Q4_HIDDEN_SIZE + col_off, a1, b1);
    lo += (a0 * sc[4] + a1 * sc[5]);
    hi += (b0 * sc[4] + b1 * sc[5]);

    q4_ld_bf16x8(D_part + (base_ts + 6ul) * Q4_HIDDEN_SIZE + col_off, a0, b0);
    q4_ld_bf16x8(D_part + (base_ts + 7ul) * Q4_HIDDEN_SIZE + col_off, a1, b1);
    lo += (a0 * sc[6] + a1 * sc[7]);
    hi += (b0 * sc[6] + b1 * sc[7]);

    const ulong y_off = ulong(tok) * Q4_HIDDEN_SIZE + col_off;
    if ((params.flags & OX_FLAG_ADD_SHARED) != 0u) {
        float4 sy0, sy1;
        q4_ld_bf16x8(shared_y + y_off, sy0, sy1);
        if ((params.flags & OX_FLAG_SHARED_PREGATED) != 0u) {
            lo += sy0; hi += sy1;
        } else {
            const float g = shgate[tok];
            lo = fma(g, sy0, lo); hi = fma(g, sy1, hi);
        }
    }
    q4_st_bf16x8(Y + y_off, lo, hi);
}
