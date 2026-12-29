#include "common.h"

#pragma clang fp reassociate(off)

// ============================================================================
// OXIL 1-TG Cross-Stream MoE Route-Pack & 4-Tier Count-Specialized Q4 g64 Kernels
// Metal 3.2, Apple7-compatible (zero Apple9-only bfloat MMA or Metal 4 ops).
//
// Targets M_tot = T <= 32 (T * 8 <= 256 active slots) for Qwen4-35B-A3B:
//   H = 2048, NI = 512, NE = 256, TOPK = 8, Q4 g64 (GROUPS_GU=32, GROUPS_DN=8).
//   Supports both unpacked (BF16 / affine24) and Tier 1A expert-major contiguous
//   `gu_packed` ([E, 256, 4480]) / `down_packed` ([E, 128, 4480]) layouts via
//   compile-time `Q4_EXPERT_MASK` specialization (single base pointer, 0-ULP).
//
// Architecture (LPT-Ordered, 4-Tier Count-Specialized PSOs):
//   1. `qwen4_oxil_route_pack_256`:
//        1-TG (256 threads = 8 SGs), register-only exact BF16 softmax + top-8
//        + parallel 256-bin histogram / 4-tier LPT prefix-sum / scatter:
//          Tier 0 (cnt >= 3 when T >= 5): active_experts[0     .. base1-1] -> `m5` (Zero-Shuffle K-Permuted FP32 Group-Scale MMA, 2,368 B SRAM -> 8 TGs/core)
//          Tier 1 (cnt 3..4 when T <= 4): active_experts[base1 .. base2-1] -> `m3` (0-SRAM 0-ULP scalar)
//          Tier 2 (cnt == 2):             active_experts[base2 .. base3-1] -> `c2` (0-SRAM 0-ULP hoisted-float4 TG4 scalar)
//          Tier 3 (cnt == 1):             active_experts[base3 .. tot-1]   -> `c1` (0-SRAM 0-ULP scalar)
//   2. `qwen4_oxil_gu_pack256_{m5,m3,c2,c1}`
//   3. `qwen4_oxil_down_pack256_{m5,m3,c2,c1}`
//   4. `qwen4_oxil_reduce_bf16`
//
// Apple7 safety: all TG fences use uniform `threadgroup_barrier(mem_flags::mem_threadgroup)`.
// ============================================================================

// ============================================================================
// File-Local Helpers (`ox_*`)
// ============================================================================

// 4-way interleaved 8-element SWAR dot (0-ULP sequential FP32 FMA order).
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

// Hoisted float4 SWAR unpack + sequential 8-element dot (0-ULP exact FP32 FMA order).
static inline void ox_q4_unpack8_f4(uint w, thread float4& f0, thread float4& f1) {
    half4 a0, a1;
    q4_q4_unpack8_swar(w, a0, a1);
    f0 = float4(a0);
    f1 = float4(a1);
}

static inline float ox_dot8_f4_1(float4 w0, float4 w1, float4 x0, float4 x1, float s) {
    s = fma(w0.x, x0.x, s); s = fma(w0.y, x0.y, s); s = fma(w0.z, x0.z, s); s = fma(w0.w, x0.w, s);
    s = fma(w1.x, x1.x, s); s = fma(w1.y, x1.y, s); s = fma(w1.z, x1.z, s); s = fma(w1.w, x1.w, s);
    return s;
}

// Single-base-pointer affine24 metadata decode inside a 4,480 B contiguous block.
static inline float2 ox_packed_sb(const device uchar* blk, uint s_off, uint b_off, uint grp) {
    const uint code = reinterpret_cast<const device ushort*>(blk + s_off)[grp];
    const uint lo   = (blk + b_off)[grp];
    return q4_decode_affine24(code, lo);
}

static inline float2 ox_dn_load_sb(bool dn_pk, const device uchar* dn_blk, Q4Affine down_meta, ulong idx) {
    if (dn_pk) {
        return ox_packed_sb(dn_blk, 4096u, 4352u, uint(idx));
    }
    return down_meta.load(idx);
}

// Dual-matrix simdgroup_half8x8 MMA sharing one TG-SRAM operand load (2x fewer Xs/Hs loads).
static inline void ox_mma_h2_2x_tm1(
    half2 v0, half2 v1, const threadgroup half* xp, uint ld,
    thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1
) {
    simdgroup_half8x8 xf, f0, f1;
    simdgroup_load(xf, xp, ld, ulong2(0, 0), true);
    f0.thread_elements()[0] = v0.x; f0.thread_elements()[1] = v0.y;
    f1.thread_elements()[0] = v1.x; f1.thread_elements()[1] = v1.y;
    simdgroup_multiply_accumulate(a0, f0, xf, a0);
    simdgroup_multiply_accumulate(a1, f1, xf, a1);
}

// Exact integer Q4 [0..15] MMA over one 64-element group (2 uint32 words per lane, zero FP16 scale/bias rounding).
static inline void ox_q4_mma_grp64_tm1(
    uint2 ca, uint2 cb, const threadgroup half* xs, uint ld,
    thread simdgroup_float8x8& g0, thread simdgroup_float8x8& g1
) {
    const uint32_t wa[2] = { ca.x, ca.y };
    const uint32_t wb[2] = { cb.x, cb.y };
    #pragma unroll
    for (uint wi = 0u; wi < 2u; ++wi) {
        const uint a = wa[wi], a8 = a >> 8u, b = wb[wi], b8 = b >> 8u, xb = wi * 32u;
        ox_mma_h2_2x_tm1(as_type<half2>((a  & 0x000F000Fu) | 0x64006400u) - 1024.0h,
                         as_type<half2>((b  & 0x000F000Fu) | 0x64006400u) - 1024.0h, xs + xb +  0u, ld, g0, g1);
        ox_mma_h2_2x_tm1(fma(as_type<half2>((a  & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h),
                         fma(as_type<half2>((b  & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h), xs + xb +  8u, ld, g0, g1);
        ox_mma_h2_2x_tm1(as_type<half2>((a8 & 0x000F000Fu) | 0x64006400u) - 1024.0h,
                         as_type<half2>((b8 & 0x000F000Fu) | 0x64006400u) - 1024.0h, xs + xb + 16u, ld, g0, g1);
        ox_mma_h2_2x_tm1(fma(as_type<half2>((a8 & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h),
                         fma(as_type<half2>((b8 & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h), xs + xb + 24u, ld, g0, g1);
    }
}

// Four rows per SIMD, single token (`c1`), 0-ULP exact.
// When `GU_PK`: 2 sequential 2-row passes over contiguous 4,480 B blocks (`maxTG=832`, 1 base ptr).
// When `!GU_PK`: 4-row-live single pass over X (`maxTG=640`, maximizes DRAM MLP on scattered shards).
template <bool GU_PK>
static inline void ox_gu_c1_4rows(
    const device bfloat*   X,
    const device uchar*    blk0,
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

    const uint tok = sorted_slots[pos_base] >> 3u;
    const uint x_off = tok * K + lane * 16u;

    if (GU_PK) {
        vec<bfloat, 2> out_lo = vec<bfloat, 2>(bfloat(0.0f));
        for (uint bi = 0u; bi < 2u; ++bi) {
            const device uchar* blk = blk0 + bi * Q4_GU_PACKED_BLK_BYTES;
            const device uint2* wg_p = reinterpret_cast<const device uint2*>(blk) + lane;
            const uint s0_base = lane >> 2u;
            float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

            for (uint kb = 0u; kb < 4u; ++kb) {
                const uint k32 = kb * 32u;
                const uint k_off = kb * 512u;
                const uint2 wg0 = wg_p[k32],        wu0 = wg_p[256u + k32];
                const uint2 wg1 = wg_p[128u + k32], wu1 = wg_p[384u + k32];

                float4 x0, x1;
                q4_ld_bf16x8(X + (x_off + k_off), x0, x1);
                float sx = (x0.x + x0.y) + (x0.z + x0.w);
                sx += (x1.x + x1.y) + (x1.z + x1.w);

                float qg0 = 0.0f, qu0 = 0.0f, qg1 = 0.0f, qu1 = 0.0f;
                half4 a0, a1, b0, b1, c0, c1, d0, d1;
                q4_q4_unpack8_swar(wg0.x, a0, a1); q4_q4_unpack8_swar(wu0.x, b0, b1);
                q4_q4_unpack8_swar(wg1.x, c0, c1); q4_q4_unpack8_swar(wu1.x, d0, d1);
                ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x0, x1, qg0, qu0, qg1, qu1);

                const uint so0 = s0_base + kb * 8u;
                const float2 sbg0 = ox_packed_sb(blk, 4096u, 4352u, so0);
                const float2 sbu0 = ox_packed_sb(blk, 4224u, 4416u, so0);
                const float2 sbg1 = ox_packed_sb(blk, 4160u, 4384u, so0);
                const float2 sbu1 = ox_packed_sb(blk, 4288u, 4448u, so0);

                float4 x2, x3;
                q4_ld_bf16x8(X + (x_off + k_off + 8u), x2, x3);
                sx += (x2.x + x2.y) + (x2.z + x2.w);
                sx += (x3.x + x3.y) + (x3.z + x3.w);

                q4_q4_unpack8_swar(wg0.y, a0, a1); q4_q4_unpack8_swar(wu0.y, b0, b1);
                q4_q4_unpack8_swar(wg1.y, c0, c1); q4_q4_unpack8_swar(wu1.y, d0, d1);
                ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x2, x3, qg0, qu0, qg1, qu1);

                g0 += fma(sbg0.x, qg0, sbg0.y * sx); u0 += fma(sbu0.x, qu0, sbu0.y * sx);
                g1 += fma(sbg1.x, qg1, sbg1.y * sx); u1 += fma(sbu1.x, qu1, sbu1.y * sx);
            }
            const float vg0 = simd_sum(g0), vu0 = simd_sum(u0);
            const float vg1 = simd_sum(g1), vu1 = simd_sum(u1);
            if (bi == 0u) {
                out_lo = vec<bfloat, 2>(q4_bf16_swiglu(vg0, vu0), q4_bf16_swiglu(vg1, vu1));
            } else if (lane == 0u) {
                *reinterpret_cast<device vec<bfloat, 4>*>(H + ulong(pos_base) * M + row0) = vec<bfloat, 4>(
                    out_lo.x, out_lo.y, q4_bf16_swiglu(vg0, vu0), q4_bf16_swiglu(vg1, vu1)
                );
            }
        }
        return;
    }

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    float g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
    const device uint2* wg_p = Wg2 + base_r0 * 128ul + lane;
    const device uint2* wu_p = Wu2 + base_r0 * 128ul + lane;
    const ulong s0_base = base_r0 * GROUPS + (lane >> 2u);

    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint k32 = kb * 32u;
        const uint k_off = kb * 512u;
        const uint2 wg0 = wg_p[k32],        wu0 = wu_p[k32];
        const uint2 wg1 = wg_p[128u + k32], wu1 = wu_p[128u + k32];
        const uint2 wg2 = wg_p[256u + k32], wu2 = wu_p[256u + k32];
        const uint2 wg3 = wg_p[384u + k32], wu3 = wu_p[384u + k32];

        float4 x0, x1;
        q4_ld_bf16x8(X + (x_off + k_off), x0, x1);
        float sx = (x0.x + x0.y) + (x0.z + x0.w);
        sx += (x1.x + x1.y) + (x1.z + x1.w);

        float qg0 = 0.0f, qu0 = 0.0f, qg1 = 0.0f, qu1 = 0.0f;
        float qg2 = 0.0f, qu2 = 0.0f, qg3 = 0.0f, qu3 = 0.0f;
        half4 a0, a1, b0, b1, c0, c1, d0, d1;
        q4_q4_unpack8_swar(wg0.x, a0, a1); q4_q4_unpack8_swar(wu0.x, b0, b1);
        q4_q4_unpack8_swar(wg1.x, c0, c1); q4_q4_unpack8_swar(wu1.x, d0, d1);
        ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x0, x1, qg0, qu0, qg1, qu1);
        q4_q4_unpack8_swar(wg2.x, a0, a1); q4_q4_unpack8_swar(wu2.x, b0, b1);
        q4_q4_unpack8_swar(wg3.x, c0, c1); q4_q4_unpack8_swar(wu3.x, d0, d1);
        ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x0, x1, qg2, qu2, qg3, qu3);

        const ulong so0 = s0_base + kb * 8u;
        const float2 sbg0 = gate_meta.load(so0),               sbu0 = up_meta.load(so0);
        const float2 sbg1 = gate_meta.load(so0 + GROUPS),      sbu1 = up_meta.load(so0 + GROUPS);
        const float2 sbg2 = gate_meta.load(so0 + 2u * GROUPS), sbu2 = up_meta.load(so0 + 2u * GROUPS);
        const float2 sbg3 = gate_meta.load(so0 + 3u * GROUPS), sbu3 = up_meta.load(so0 + 3u * GROUPS);

        float4 x2, x3;
        q4_ld_bf16x8(X + (x_off + k_off + 8u), x2, x3);
        sx += (x2.x + x2.y) + (x2.z + x2.w);
        sx += (x3.x + x3.y) + (x3.z + x3.w);

        q4_q4_unpack8_swar(wg0.y, a0, a1); q4_q4_unpack8_swar(wu0.y, b0, b1);
        q4_q4_unpack8_swar(wg1.y, c0, c1); q4_q4_unpack8_swar(wu1.y, d0, d1);
        ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x2, x3, qg0, qu0, qg1, qu1);
        q4_q4_unpack8_swar(wg2.y, a0, a1); q4_q4_unpack8_swar(wu2.y, b0, b1);
        q4_q4_unpack8_swar(wg3.y, c0, c1); q4_q4_unpack8_swar(wu3.y, d0, d1);
        ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x2, x3, qg2, qu2, qg3, qu3);

        g0 += fma(sbg0.x, qg0, sbg0.y * sx); u0 += fma(sbu0.x, qu0, sbu0.y * sx);
        g1 += fma(sbg1.x, qg1, sbg1.y * sx); u1 += fma(sbu1.x, qu1, sbu1.y * sx);
        g2 += fma(sbg2.x, qg2, sbg2.y * sx); u2 += fma(sbu2.x, qu2, sbu2.y * sx);
        g3 += fma(sbg3.x, qg3, sbg3.y * sx); u3 += fma(sbu3.x, qu3, sbu3.y * sx);
    }

    const float vg0 = simd_sum(g0), vu0 = simd_sum(u0);
    const float vg1 = simd_sum(g1), vu1 = simd_sum(u1);
    const float vg2 = simd_sum(g2), vu2 = simd_sum(u2);
    const float vg3 = simd_sum(g3), vu3 = simd_sum(u3);
    if (lane == 0u) {
        *reinterpret_cast<device vec<bfloat, 4>*>(H + ulong(pos_base) * M + row0) = vec<bfloat, 4>(
            q4_bf16_swiglu(vg0, vu0), q4_bf16_swiglu(vg1, vu1),
            q4_bf16_swiglu(vg2, vu2), q4_bf16_swiglu(vg3, vu3)
        );
    }
}

// Two rows per SIMD, two tokens (`c2`), hoisted-float4 single-pass over X (0-ULP exact).
template <bool GU_PK>
static inline void ox_gu_c2_2rows(
    const device bfloat*   X,
    const device uchar*    blk,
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

    const uint x_off0 = (sorted_slots[pos_base]      >> 3u) * K + lane * 16u;
    const uint x_off1 = (sorted_slots[pos_base + 1u] >> 3u) * K + lane * 16u;
    const device uint2* wg_p = GU_PK ? (reinterpret_cast<const device uint2*>(blk) + lane)
                                     : (Wg2 + base_r0 * 128ul + lane);
    const device uint2* wu_p = GU_PK ? nullptr : (Wu2 + base_r0 * 128ul + lane);
    const ulong s0_base = GU_PK ? ulong(lane >> 2u) : (base_r0 * GROUPS + (lane >> 2u));

    float g00 = 0.0f, u00 = 0.0f, g10 = 0.0f, u10 = 0.0f;
    float g01 = 0.0f, u01 = 0.0f, g11 = 0.0f, u11 = 0.0f;
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint k32 = kb * 32u, k_off = kb * 512u;
        const uint2 wg0 = wg_p[k32];
        const uint2 wu0 = GU_PK ? wg_p[256u + k32] : wu_p[k32];
        const uint2 wg1 = wg_p[128u + k32];
        const uint2 wu1 = GU_PK ? wg_p[384u + k32] : wu_p[128u + k32];

        const uint4 r00 = *reinterpret_cast<const device uint4*>(X + (x_off0 + k_off));
        const uint4 r10 = *reinterpret_cast<const device uint4*>(X + (x_off1 + k_off));
        const float4 x00 = q4_u16x4_to_f4(as_type<ushort4>(r00.xy));
        const float4 x01 = q4_u16x4_to_f4(as_type<ushort4>(r00.zw));
        const float4 x10 = q4_u16x4_to_f4(as_type<ushort4>(r10.xy));
        const float4 x11 = q4_u16x4_to_f4(as_type<ushort4>(r10.zw));
        float sx0 = (x00.x + x00.y) + (x00.z + x00.w);
        sx0 += (x01.x + x01.y) + (x01.z + x01.w);
        float sx1 = (x10.x + x10.y) + (x10.z + x10.w);
        sx1 += (x11.x + x11.y) + (x11.z + x11.w);

        float4 f0, f1;
        ox_q4_unpack8_f4(wg0.x, f0, f1);
        float qg00 = ox_dot8_f4_1(f0, f1, x00, x01, 0.0f);
        float qg01 = ox_dot8_f4_1(f0, f1, x10, x11, 0.0f);
        ox_q4_unpack8_f4(wu0.x, f0, f1);
        float qu00 = ox_dot8_f4_1(f0, f1, x00, x01, 0.0f);
        float qu01 = ox_dot8_f4_1(f0, f1, x10, x11, 0.0f);
        ox_q4_unpack8_f4(wg1.x, f0, f1);
        float qg10 = ox_dot8_f4_1(f0, f1, x00, x01, 0.0f);
        float qg11 = ox_dot8_f4_1(f0, f1, x10, x11, 0.0f);
        ox_q4_unpack8_f4(wu1.x, f0, f1);
        float qu10 = ox_dot8_f4_1(f0, f1, x00, x01, 0.0f);
        float qu11 = ox_dot8_f4_1(f0, f1, x10, x11, 0.0f);

        const ulong so0 = s0_base + kb * 8u;
        const float2 sbg0 = GU_PK ? ox_packed_sb(blk, 4096u, 4352u, uint(so0)) : gate_meta.load(so0);
        const float2 sbu0 = GU_PK ? ox_packed_sb(blk, 4224u, 4416u, uint(so0)) : up_meta.load(so0);
        const float2 sbg1 = GU_PK ? ox_packed_sb(blk, 4160u, 4384u, uint(so0)) : gate_meta.load(so0 + GROUPS);
        const float2 sbu1 = GU_PK ? ox_packed_sb(blk, 4288u, 4448u, uint(so0)) : up_meta.load(so0 + GROUPS);

        const uint4 r01 = *reinterpret_cast<const device uint4*>(X + (x_off0 + k_off + 8u));
        const uint4 r11 = *reinterpret_cast<const device uint4*>(X + (x_off1 + k_off + 8u));
        const float4 y00 = q4_u16x4_to_f4(as_type<ushort4>(r01.xy));
        const float4 y01 = q4_u16x4_to_f4(as_type<ushort4>(r01.zw));
        const float4 y10 = q4_u16x4_to_f4(as_type<ushort4>(r11.xy));
        const float4 y11 = q4_u16x4_to_f4(as_type<ushort4>(r11.zw));
        sx0 += (y00.x + y00.y) + (y00.z + y00.w);
        sx0 += (y01.x + y01.y) + (y01.z + y01.w);
        sx1 += (y10.x + y10.y) + (y10.z + y10.w);
        sx1 += (y11.x + y11.y) + (y11.z + y11.w);

        ox_q4_unpack8_f4(wg0.y, f0, f1);
        qg00 = ox_dot8_f4_1(f0, f1, y00, y01, qg00);
        qg01 = ox_dot8_f4_1(f0, f1, y10, y11, qg01);
        ox_q4_unpack8_f4(wu0.y, f0, f1);
        qu00 = ox_dot8_f4_1(f0, f1, y00, y01, qu00);
        qu01 = ox_dot8_f4_1(f0, f1, y10, y11, qu01);
        ox_q4_unpack8_f4(wg1.y, f0, f1);
        qg10 = ox_dot8_f4_1(f0, f1, y00, y01, qg10);
        qg11 = ox_dot8_f4_1(f0, f1, y10, y11, qg11);
        ox_q4_unpack8_f4(wu1.y, f0, f1);
        qu10 = ox_dot8_f4_1(f0, f1, y00, y01, qu10);
        qu11 = ox_dot8_f4_1(f0, f1, y10, y11, qu11);

        g00 += fma(sbg0.x, qg00, sbg0.y * sx0); u00 += fma(sbu0.x, qu00, sbu0.y * sx0);
        g10 += fma(sbg1.x, qg10, sbg1.y * sx0); u10 += fma(sbu1.x, qu10, sbu1.y * sx0);
        g01 += fma(sbg0.x, qg01, sbg0.y * sx1); u01 += fma(sbu0.x, qu01, sbu0.y * sx1);
        g11 += fma(sbg1.x, qg11, sbg1.y * sx1); u11 += fma(sbu1.x, qu11, sbu1.y * sx1);
    }

    const float vg00 = simd_sum(g00), vu00 = simd_sum(u00), vg10 = simd_sum(g10), vu10 = simd_sum(u10);
    const float vg01 = simd_sum(g01), vu01 = simd_sum(u01), vg11 = simd_sum(g11), vu11 = simd_sum(u11);
    if (lane == 0u) {
        *reinterpret_cast<device vec<bfloat, 2>*>(H + ulong(pos_base)      * M + row0) = vec<bfloat, 2>(q4_bf16_swiglu(vg00, vu00), q4_bf16_swiglu(vg10, vu10));
        *reinterpret_cast<device vec<bfloat, 2>*>(H + ulong(pos_base + 1u) * M + row0) = vec<bfloat, 2>(q4_bf16_swiglu(vg01, vu01), q4_bf16_swiglu(vg11, vu11));
    }
}

// Two rows per SIMD, three to four tokens (`m3`, T <= 4 only), one pass over X (0-ULP exact).
template <uint MAX_C, bool GU_PK>
static inline void ox_gu_2rows(
    const device bfloat*   X,
    const device uchar*    blk,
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

    const device uint2* wg_p = GU_PK ? (reinterpret_cast<const device uint2*>(blk) + lane)
                                     : (Wg2 + base_r0 * 128ul + lane);
    const device uint2* wu_p = GU_PK ? nullptr : (Wu2 + base_r0 * 128ul + lane);
    const ulong s0_base = GU_PK ? ulong(lane >> 2u) : (base_r0 * GROUPS + (lane >> 2u));

    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint k32 = kb * 32u;
        const uint2 wg0 = wg_p[k32];
        const uint2 wu0 = GU_PK ? wg_p[256u + k32] : wu_p[k32];
        const uint2 wg1 = wg_p[128u + k32];
        const uint2 wu1 = GU_PK ? wg_p[384u + k32] : wu_p[128u + k32];
        const uint k_off = kb * 512u;

        float qg0[MAX_C], qu0[MAX_C], qg1[MAX_C], qu1[MAX_C], sx[MAX_C];
        #pragma unroll
        for (uint t = 0u; t < MAX_C; ++t) {
            qg0[t] = 0.0f; qu0[t] = 0.0f; qg1[t] = 0.0f; qu1[t] = 0.0f; sx[t] = 0.0f;
        }

        half4 a0, a1, b0, b1, c0, c1, d0, d1;
        q4_q4_unpack8_swar(wg0.x, a0, a1); q4_q4_unpack8_swar(wu0.x, b0, b1);
        q4_q4_unpack8_swar(wg1.x, c0, c1); q4_q4_unpack8_swar(wu1.x, d0, d1);
        #pragma unroll
        for (uint t = 0u; t < MAX_C; ++t) {
            float4 x0, x1;
            q4_ld_bf16x8(X + (x_off[t] + k_off), x0, x1);
            float s = (x0.x + x0.y) + (x0.z + x0.w);
            s += (x1.x + x1.y) + (x1.z + x1.w);
            sx[t] = s;
            ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x0, x1, qg0[t], qu0[t], qg1[t], qu1[t]);
        }

        const ulong so0 = s0_base + kb * 8u;
        const float2 sbg0 = GU_PK ? ox_packed_sb(blk, 4096u, 4352u, uint(so0)) : gate_meta.load(so0);
        const float2 sbu0 = GU_PK ? ox_packed_sb(blk, 4224u, 4416u, uint(so0)) : up_meta.load(so0);
        const float2 sbg1 = GU_PK ? ox_packed_sb(blk, 4160u, 4384u, uint(so0)) : gate_meta.load(so0 + GROUPS);
        const float2 sbu1 = GU_PK ? ox_packed_sb(blk, 4288u, 4448u, uint(so0)) : up_meta.load(so0 + GROUPS);

        q4_q4_unpack8_swar(wg0.y, a0, a1); q4_q4_unpack8_swar(wu0.y, b0, b1);
        q4_q4_unpack8_swar(wg1.y, c0, c1); q4_q4_unpack8_swar(wu1.y, d0, d1);
        #pragma unroll
        for (uint t = 0u; t < MAX_C; ++t) {
            float4 x2, x3;
            q4_ld_bf16x8(X + (x_off[t] + k_off + 8u), x2, x3);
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
                q4_bf16_swiglu(vg0, vu0), q4_bf16_swiglu(vg1, vu1)
            );
        }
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
    const bool norm_topk = (params.flags & Q4_OX_FLAG_NORM_TOPK) != 0u;
    const uint2 range = q4_expert_range(params.flags);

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
        q4_exact_topk8(logits + ulong(tok) * Q4_MOE_EXPERTS, lane, sel_i, sel_p);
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
                const bool owned = q4_owns(range, sel_i[j]);
                raw_exp[tok * 8u + j] = owned ? sel_i[j] : Q4_MOE_EXPERTS;
                out_scores[tok * 8u + j] = owned ? sel_p[j] : 0.0f;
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
    // When T >= 5, route cnt >= 3 directly to FP32-group-scale MMA (`m5`), eliminating the scalar `m3` tier.
    // For T <= 4, keep all experts strictly on 0-ULP scalar tiers (`c1`/`c2`/`m3`) for bit-exact small-batch parity.
    const uint mma_min = (T >= 5u) ? 3u : 5u;
    const uint a0 = (c >= mma_min)           ? 1u : 0u;
    const uint a1 = (c >= 3u && c < mma_min) ? 1u : 0u;
    const uint a2 = (c == 2u)                ? 1u : 0u;
    const uint a3 = (c == 1u)                ? 1u : 0u;
    const uint s0 = (c >= mma_min)           ? c  : 0u;
    const uint s1 = (c >= 3u && c < mma_min) ? c  : 0u;
    const uint s2 = (c == 2u)                ? 2u : 0u;
    const uint s3 = (c == 1u)                ? 1u : 0u;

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

            // Tier 0 (m5, cnt>=3 when T>=5): GU Dual-Tile BN=32 (1, 16, tot_a0) TG=(32,4,1), Down TN=2 BN=64 (32, tot_a0, 1) TG=(32,4,1)
            indirect_args[0]  = 1u;   indirect_args[1]  = 16u;    indirect_args[2]  = tot_a0;
            indirect_args[3]  = 32u;  indirect_args[4]  = tot_a0; indirect_args[5]  = 1u;
            // Tier 1 (m3, cnt=3..4 when T<=4): GU (1, 128, tot_a1) TG=(32,2,1), Down (128, tot_a1, 1) TG=(32,4,1)
            indirect_args[6]  = 1u;   indirect_args[7]  = 128u;   indirect_args[8]  = tot_a1;
            indirect_args[9]  = 128u; indirect_args[10] = tot_a1; indirect_args[11] = 1u;
            // Tier 2 (c2, cnt==2): GU (1, 64, tot_a2) TG=(32,4,1), Down (64, tot_a2, 1) TG=(32,4,1)
            indirect_args[12] = 1u;   indirect_args[13] = 64u;    indirect_args[14] = tot_a2;
            indirect_args[15] = 64u;  indirect_args[16] = tot_a2; indirect_args[17] = 1u;
            // Tier 3 (c1, cnt==1): GU (1, 64, tot_a3) TG=(32,2,1), Down (64, tot_a3, 1) TG=(32,4,1)
            indirect_args[18] = 1u;   indirect_args[19] = 64u;    indirect_args[20] = tot_a3;
            indirect_args[21] = 64u;  indirect_args[22] = tot_a3; indirect_args[23] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c > 0u) {
        const uint tier = (c >= mma_min) ? 0u : ((c >= 3u) ? 1u : ((c == 2u) ? 2u : 3u));
        const uint a_ex = (c >= mma_min) ? a0_ex : ((c >= 3u) ? a1_ex : ((c == 2u) ? a2_ex : a3_ex));
        const uint s_ex = (c >= mma_min) ? s0_ex : ((c >= 3u) ? s1_ex : ((c == 2u) ? s2_ex : s3_ex));
        const uint ae = tier_ae_base[tier] + sg_ae_off[tier][sg] + a_ex;
        const uint slot_base = tier_sl_base[tier] + sg_sl_off[tier][sg] + s_ex;
        active_experts[ae] = tid - range.x;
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
    constexpr uint M = Q4_MOE_INTER;
    const uint ae_base = (TIER == 3u) ? num_active_experts[1]
                       : (TIER == 2u) ? num_active_experts[2]
                                      : num_active_experts[3];
    const uint ae = ae_base + tgpig.z;
    const uint row0 = (TIER == 1u) ? (tgpig.y * 8u + sg * 4u)
                    : (TIER == 2u) ? (tgpig.y * 8u + sg * 2u)
                                   : (tgpig.y * 4u + sg * 2u);
    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];

    if (q4_gu_packed(flags)) {
        const device uchar* blk = reinterpret_cast<const device uchar*>(Wg)
            + ulong(exp_id) * Q4_GU_PACKED_EXP_BYTES + ulong(row0 >> 1u) * Q4_GU_PACKED_BLK_BYTES;
        const Q4Affine zmeta{nullptr, nullptr, true};
        if (TIER == 1u) {
            ox_gu_c1_4rows<true>(X, blk, nullptr, zmeta, nullptr, zmeta, sorted_slots, H, 0ul, row0, start, lane);
        } else if (TIER == 2u) {
            ox_gu_c2_2rows<true>(X, blk, nullptr, zmeta, nullptr, zmeta, sorted_slots, H, 0ul, row0, start, lane);
        } else {
            const uint cnt = exp_offsets[ae + 1u] - start;
            if (cnt == 3u) ox_gu_2rows<3u, true>(X, blk, nullptr, zmeta, nullptr, zmeta, sorted_slots, H, 0ul, row0, start, lane);
            else           ox_gu_2rows<4u, true>(X, blk, nullptr, zmeta, nullptr, zmeta, sorted_slots, H, 0ul, row0, start, lane);
        }
        return;
    }

    const Q4Affine gate_meta{Sg, Bg, q4_packed(flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(flags, Q4_UP)};
    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);
    const ulong base_r0 = ulong(exp_id) * M + row0;

    if (TIER == 1u) {
        ox_gu_c1_4rows<false>(X, nullptr, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, lane);
    } else if (TIER == 2u) {
        ox_gu_c2_2rows<false>(X, nullptr, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, lane);
    } else {
        const uint cnt = exp_offsets[ae + 1u] - start;
        if (cnt == 3u) ox_gu_2rows<3u, false>(X, nullptr, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, lane);
        else           ox_gu_2rows<4u, false>(X, nullptr, Wg2, gate_meta, Wu2, up_meta, sorted_slots, H, base_r0, row0, start, lane);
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
#undef OX_GU_KERNEL

// Tier 0 (`m5`, cnt >= 3 when T >= 5): Zero-Shuffle K-Permuted Dual-GU-per-SG FP32 Group-Scale MMA,
// BN=32 (16 TGs/exp), 2,368 B TG SRAM (<= 4 KiB -> maxTG=832 on Apple7), single base pointer when packed.
template <bool GU_PK>
static inline void ox_gu_m5_grp_tm8(
    threadgroup half*      smem_h,
    threadgroup float*     sx_smem,
    const device bfloat*   X,
    const device uint32_t* sorted_slots,
    const device uchar*    blk,
    uint                   sub,
    const device uint32_t* wg_base,
    Q4Affine               gate_meta,
    const device uint32_t* wu_base,
    Q4Affine               up_meta,
    ulong                  w_sbase,
    device bfloat*         H,
    uint row0, uint pos_base, uint chunk,
    uint tid, uint sg, uint lane
) {
    constexpr uint BK_PAD = 72u;
    const uint xr = tid >> 4u, grp_hi = (tid >> 3u) & 1u, lc_in8 = (tid & 7u) << 3u;
    const uint tok = (xr < chunk) ? (sorted_slots[pos_base + xr] >> 3u) : 0u;
    const uint xm32 = (xr < chunk) ? 0xFFFFFFFFu : 0u;
    const device uint4* xp = reinterpret_cast<const device uint4*>(X + ulong(tok) * Q4_HIDDEN_SIZE + grp_hi * 64u + lc_in8);
    const uint x_dst = grp_hi * (8u * BK_PAD) + xr * BK_PAD + (((lc_in8 & 15u) >> 1u) << 3u) + ((lc_in8 >> 4u) << 1u);
    threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(smem_h + x_dst);

    const uint qid = lane >> 2u;
    const uint col = (qid & 2u) | (lane & 1u);
    const uint tok_c0 = col * 2u, tok_c1 = tok_c0 + 1u;
    const device uint2* wg2 = GU_PK ? (reinterpret_cast<const device uint2*>(blk + sub * 1024u) + col)
                                    : (reinterpret_cast<const device uint2*>(wg_base) + col);
    const device uint2* wu2 = GU_PK ? (reinterpret_cast<const device uint2*>(blk + 2048u + sub * 1024u) + col)
                                    : (reinterpret_cast<const device uint2*>(wu_base) + col);

    simdgroup_float8x8 ag = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ks = 0u; ks < 16u; ++ks) {
        const uint gi0 = ks * 2u, gi1 = gi0 + 1u;
        const uint2 cg0 = wg2[gi0 * 4u], cu0 = wu2[gi0 * 4u];
        const uint2 cg1 = wg2[gi1 * 4u], cu1 = wu2[gi1 * 4u];
        const float2 sg0 = GU_PK ? ox_packed_sb(blk, 4096u + sub * 64u, 4352u + sub * 32u, gi0) : gate_meta.load(w_sbase + ulong(gi0));
        const float2 su0 = GU_PK ? ox_packed_sb(blk, 4224u + sub * 64u, 4416u + sub * 32u, gi0) : up_meta.load(w_sbase + ulong(gi0));
        const float2 sg1 = GU_PK ? ox_packed_sb(blk, 4096u + sub * 64u, 4352u + sub * 32u, gi1) : gate_meta.load(w_sbase + ulong(gi1));
        const float2 su1 = GU_PK ? ox_packed_sb(blk, 4224u + sub * 64u, 4416u + sub * 32u, gi1) : up_meta.load(w_sbase + ulong(gi1));

        float4 f0, f1;
        q4_uint4_to_f32x2(xp[ks * 16u] & xm32, f0, f1);
        float s = ((f0.x + f0.y) + (f0.z + f0.w)) + ((f1.x + f1.y) + (f1.z + f1.w));
        s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u); s += simd_shuffle_xor(s, 4u);
        if ((tid & 7u) == 0u) sx_smem[grp_hi * 8u + xr] = s;
        const half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
        xd2[0] = half2(h0.x, h1.x); xd2[4] = half2(h0.y, h1.y);
        xd2[8] = half2(h0.z, h1.z); xd2[12] = half2(h0.w, h1.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 tg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 tu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ox_q4_mma_grp64_tm1(cg0, cu0, smem_h, BK_PAD, tg, tu);
            const float sx0 = sx_smem[tok_c0], sx1 = sx_smem[tok_c1];
            ag.thread_elements()[0] += fma(sg0.x, tg.thread_elements()[0], sg0.y * sx0);
            ag.thread_elements()[1] += fma(sg0.x, tg.thread_elements()[1], sg0.y * sx1);
            au.thread_elements()[0] += fma(su0.x, tu.thread_elements()[0], su0.y * sx0);
            au.thread_elements()[1] += fma(su0.x, tu.thread_elements()[1], su0.y * sx1);
        }
        {
            simdgroup_float8x8 tg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 tu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ox_q4_mma_grp64_tm1(cg1, cu1, smem_h + 8u * BK_PAD, BK_PAD, tg, tu);
            const float sx0 = sx_smem[8u + tok_c0], sx1 = sx_smem[8u + tok_c1];
            ag.thread_elements()[0] += fma(sg1.x, tg.thread_elements()[0], sg1.y * sx0);
            ag.thread_elements()[1] += fma(sg1.x, tg.thread_elements()[1], sg1.y * sx1);
            au.thread_elements()[0] += fma(su1.x, tu.thread_elements()[0], su1.y * sx0);
            au.thread_elements()[1] += fma(su1.x, tu.thread_elements()[1], su1.y * sx1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stage_g = reinterpret_cast<threadgroup float*>(smem_h);
    threadgroup float* stage_u = stage_g + 8u * 32u;
    simdgroup_store(ag, stage_g + sg * 8u, 32u, ulong2(0, 0), true);
    simdgroup_store(au, stage_u + sg * 8u, 32u, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint idx = tid + p * 128u;
        const uint r = idx >> 5u, c = idx & 31u;
        if (r < chunk) {
            H[ulong(pos_base + r) * Q4_MOE_INTER + row0 + c] = q4_bf16_swiglu(stage_g[idx], stage_u[idx]);
        }
    }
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
    alignas(16) threadgroup half smem_h[2u * 8u * 72u]; // 2,304 B
    alignas(16) threadgroup float sx_smem[16u];         // 64 B -> 2,368 B (<= 4 KiB -> maxTG=832 on Apple7)
    const uint tid = sg * 32u + lane;
    const uint ae = tgpig.z;
    const uint row0 = tgpig.y * 32u;
    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];
    const uint end    = exp_offsets[ae + 1u];

    const uint qid = lane >> 2u;
    const uint sm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint row = row0 + sg * 8u + sm;

    if (q4_gu_packed(params.flags)) {
        const device uchar* blk = reinterpret_cast<const device uchar*>(Wg)
            + ulong(exp_id) * Q4_GU_PACKED_EXP_BYTES + ulong(row >> 1u) * Q4_GU_PACKED_BLK_BYTES;
        const uint sub = row & 1u;
        const Q4Affine zmeta{nullptr, nullptr, true};
        for (uint pos = start; pos < end; pos += 8u) {
            ox_gu_m5_grp_tm8<true>(smem_h, sx_smem, X, sorted_slots, blk, sub, nullptr, zmeta, nullptr, zmeta, 0ul,
                                   H, row0, pos, min(8u, end - pos), tid, sg, lane);
            if (pos + 8u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const ulong gn = ulong(exp_id) * Q4_MOE_INTER + row;
    const device uint32_t* wg_base = Wg + gn * 256ul;
    const device uint32_t* wu_base = Wu + gn * 256ul;
    const Q4Affine gate_meta{Sg, Bg, q4_packed(params.flags, Q4_GATE)};
    const Q4Affine up_meta{Su, Bu, q4_packed(params.flags, Q4_UP)};
    const ulong w_sbase = gn * 32ul;
    for (uint pos = start; pos < end; pos += 8u) {
        ox_gu_m5_grp_tm8<false>(smem_h, sx_smem, X, sorted_slots, nullptr, 0u, wg_base, gate_meta, wu_base, up_meta, w_sbase,
                                H, row0, pos, min(8u, end - pos), tid, sg, lane);
        if (pos + 8u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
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
    constexpr uint K = Q4_MOE_INTER;
    constexpr uint N = Q4_HIDDEN_SIZE;
    constexpr uint GROUPS = 8u;
    constexpr uint RPS = (TIER == 1u || TIER == 2u) ? 8u : 4u;

    const uint ae_base = (TIER == 3u) ? num_active_experts[1]
                       : (TIER == 2u) ? num_active_experts[2]
                                      : num_active_experts[3];
    const uint ae = ae_base + tgpig.y;
    const uint row0 = tgpig.x * ((TIER == 1u || TIER == 2u) ? 32u : 16u) + sg * RPS;
    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];

    const bool dn_pk = q4_dn_packed(flags);
    const device uchar* dn_blk = dn_pk
        ? (reinterpret_cast<const device uchar*>(Wd)
           + ulong(exp_id) * Q4_DN_PACKED_EXP_BYTES + ulong(row0 >> 4u) * Q4_DN_PACKED_BLK_BYTES)
        : nullptr;
    const Q4Affine down_meta{Sd, Bd, q4_packed(flags, Q4_DOWN)};
    const ulong base0 = dn_pk ? ulong(row0 & 15u) : (ulong(exp_id) * N + row0);
    const device uint2* wd_p = (dn_pk ? reinterpret_cast<const device uint2*>(dn_blk)
                                      : reinterpret_cast<const device uint2*>(Wd))
                               + base0 * 32ul + lane;
    const ulong s0_base = base0 * GROUPS + (lane >> 2u);

    if (TIER == 1u) {
        const uint ts0 = sorted_slots[start];
        float4 xt0[4];
        const float sx0 = q4_q4_load16_swar(H + ulong(start) * K + lane * 16u, xt0);
        device bfloat* dst0 = D_part + ulong(ts0) * N + row0;
        #pragma unroll
        for (uint r = 0u; r < RPS; r += 4u) {
            const uint ro = r * 32u;
            const uint2 w0 = wd_p[ro + 0u], w1 = wd_p[ro + 32u], w2 = wd_p[ro + 64u], w3 = wd_p[ro + 96u];
            half4 a0, a1, b0, b1, c0, c1, d0, d1;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            q4_q4_unpack8_swar(w0.x, a0, a1); q4_q4_unpack8_swar(w1.x, b0, b1);
            q4_q4_unpack8_swar(w2.x, c0, c1); q4_q4_unpack8_swar(w3.x, d0, d1);
            ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, xt0[0], xt0[1], s0, s1, s2, s3);

            const ulong sb_r = s0_base + r * GROUPS;
            const float2 sb0 = ox_dn_load_sb(dn_pk, dn_blk, down_meta, sb_r +  0ul);
            const float2 sb1 = ox_dn_load_sb(dn_pk, dn_blk, down_meta, sb_r +  8ul);
            const float2 sb2 = ox_dn_load_sb(dn_pk, dn_blk, down_meta, sb_r + 16ul);
            const float2 sb3 = ox_dn_load_sb(dn_pk, dn_blk, down_meta, sb_r + 24ul);

            q4_q4_unpack8_swar(w0.y, a0, a1); q4_q4_unpack8_swar(w1.y, b0, b1);
            q4_q4_unpack8_swar(w2.y, c0, c1); q4_q4_unpack8_swar(w3.y, d0, d1);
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
        const device uint4* hp0 = reinterpret_cast<const device uint4*>(H + ulong(start)      * K + lane * 16u);
        const device uint4* hp1 = reinterpret_cast<const device uint4*>(H + ulong(start + 1u) * K + lane * 16u);
        const uint4 r00 = hp0[0], r01 = hp0[1], r10 = hp1[0], r11 = hp1[1];
        const ushort4 a00 = as_type<ushort4>(r00.xy), a01 = as_type<ushort4>(r00.zw);
        const ushort4 a02 = as_type<ushort4>(r01.xy), a03 = as_type<ushort4>(r01.zw);
        const ushort4 a10 = as_type<ushort4>(r10.xy), a11 = as_type<ushort4>(r10.zw);
        const ushort4 a12 = as_type<ushort4>(r11.xy), a13 = as_type<ushort4>(r11.zw);
        float4 t0 = q4_u16x4_to_f4(a00), t1 = q4_u16x4_to_f4(a01), t2 = q4_u16x4_to_f4(a02), t3 = q4_u16x4_to_f4(a03);
        float sx0 = (t0.x + t0.y) + (t0.z + t0.w);
        sx0 += (t1.x + t1.y) + (t1.z + t1.w);
        sx0 += (t2.x + t2.y) + (t2.z + t2.w);
        sx0 += (t3.x + t3.y) + (t3.z + t3.w);
        t0 = q4_u16x4_to_f4(a10); t1 = q4_u16x4_to_f4(a11); t2 = q4_u16x4_to_f4(a12); t3 = q4_u16x4_to_f4(a13);
        float sx1 = (t0.x + t0.y) + (t0.z + t0.w);
        sx1 += (t1.x + t1.y) + (t1.z + t1.w);
        sx1 += (t2.x + t2.y) + (t2.z + t2.w);
        sx1 += (t3.x + t3.y) + (t3.z + t3.w);
        device bfloat* dst0 = D_part + ulong(ts0) * N + row0;
        device bfloat* dst1 = D_part + ulong(ts1) * N + row0;
        #pragma unroll
        for (uint r = 0u; r < RPS; r += 4u) {
            float oa[4], ob[4];
            #pragma unroll
            for (uint ri = 0u; ri < 4u; ri += 2u) {
                const uint2 w0 = wd_p[(r + ri) * 32u], w1 = wd_p[(r + ri + 1u) * 32u];
                const ulong sb_r = s0_base + (r + ri) * GROUPS;
                const float2 sb0 = ox_dn_load_sb(dn_pk, dn_blk, down_meta, sb_r);
                const float2 sb1 = ox_dn_load_sb(dn_pk, dn_blk, down_meta, sb_r + GROUPS);
                float4 w00, w01, w02, w03, w10, w11, w12, w13;
                ox_q4_unpack8_f4(w0.x, w00, w01); ox_q4_unpack8_f4(w1.x, w10, w11);
                ox_q4_unpack8_f4(w0.y, w02, w03); ox_q4_unpack8_f4(w1.y, w12, w13);
                float q00 = ox_dot8_f4_1(w00, w01, q4_u16x4_to_f4(a00), q4_u16x4_to_f4(a01), 0.0f);
                float q10 = ox_dot8_f4_1(w10, w11, q4_u16x4_to_f4(a00), q4_u16x4_to_f4(a01), 0.0f);
                q00 = ox_dot8_f4_1(w02, w03, q4_u16x4_to_f4(a02), q4_u16x4_to_f4(a03), q00);
                q10 = ox_dot8_f4_1(w12, w13, q4_u16x4_to_f4(a02), q4_u16x4_to_f4(a03), q10);
                float q01 = ox_dot8_f4_1(w00, w01, q4_u16x4_to_f4(a10), q4_u16x4_to_f4(a11), 0.0f);
                float q11 = ox_dot8_f4_1(w10, w11, q4_u16x4_to_f4(a10), q4_u16x4_to_f4(a11), 0.0f);
                q01 = ox_dot8_f4_1(w02, w03, q4_u16x4_to_f4(a12), q4_u16x4_to_f4(a13), q01);
                q11 = ox_dot8_f4_1(w12, w13, q4_u16x4_to_f4(a12), q4_u16x4_to_f4(a13), q11);
                oa[ri + 0u] = simd_sum(fma(sb0.x, q00, sb0.y * sx0));
                oa[ri + 1u] = simd_sum(fma(sb1.x, q10, sb1.y * sx0));
                ob[ri + 0u] = simd_sum(fma(sb0.x, q01, sb0.y * sx1));
                ob[ri + 1u] = simd_sum(fma(sb1.x, q11, sb1.y * sx1));
            }
            if (lane == 0u) {
                q4_st_bf16x4(dst0 + r, float4(oa[0], oa[1], oa[2], oa[3]));
                q4_st_bf16x4(dst1 + r, float4(ob[0], ob[1], ob[2], ob[3]));
            }
        }
    } else {
        const uint cnt = exp_offsets[ae + 1u] - start;
        const uint2 w0 = wd_p[0u], w1 = wd_p[32u], w2 = wd_p[64u], w3 = wd_p[96u];
        const float2 sb0 = ox_dn_load_sb(dn_pk, dn_blk, down_meta, s0_base +  0ul);
        const float2 sb1 = ox_dn_load_sb(dn_pk, dn_blk, down_meta, s0_base +  8ul);
        const float2 sb2 = ox_dn_load_sb(dn_pk, dn_blk, down_meta, s0_base + 16ul);
        const float2 sb3 = ox_dn_load_sb(dn_pk, dn_blk, down_meta, s0_base + 24ul);
        for (uint t = 0u; t < cnt; ++t) {
            float4 x0, x1, x2, x3;
            const device bfloat* hp = H + ulong(start + t) * K + lane * 16u;
            q4_ld_bf16x8(hp, x0, x1);
            float sx = (x0.x + x0.y) + (x0.z + x0.w);
            sx += (x1.x + x1.y) + (x1.z + x1.w);
            half4 a0, a1, b0, b1, c0, c1, d0, d1;
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            q4_q4_unpack8_swar(w0.x, a0, a1); q4_q4_unpack8_swar(w1.x, b0, b1);
            q4_q4_unpack8_swar(w2.x, c0, c1); q4_q4_unpack8_swar(w3.x, d0, d1);
            ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x0, x1, q0, q1, q2, q3);
            q4_ld_bf16x8(hp + 8u, x2, x3);
            sx += (x2.x + x2.y) + (x2.z + x2.w);
            sx += (x3.x + x3.y) + (x3.z + x3.w);
            q4_q4_unpack8_swar(w0.y, a0, a1); q4_q4_unpack8_swar(w1.y, b0, b1);
            q4_q4_unpack8_swar(w2.y, c0, c1); q4_q4_unpack8_swar(w3.y, d0, d1);
            ox_dot8_4way(a0, a1, b0, b1, c0, c1, d0, d1, x2, x3, q0, q1, q2, q3);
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
#undef OX_DOWN_KERNEL

// Tier 0 (`m5`, cnt >= 3 when T >= 5): Zero-Shuffle K-Permuted TN=2 FP32 Group-Scale Down MMA,
// BN=64 (32 TGs/exp), 2,368 B TG SRAM (<= 4 KiB -> maxTG=832 on Apple7), single base pointer when packed.
template <bool DN_PK>
static inline void ox_down_m5_grp_tm8(
    threadgroup half*      smem_h,
    threadgroup float*     sx_smem,
    const device bfloat*   H,
    const device uint32_t* sorted_slots,
    const device uchar*    blk,
    uint                   sm,
    const device uint32_t* wda_base,
    const device uint32_t* wdb_base,
    Q4Affine               down_meta,
    ulong                  sa_base,
    ulong                  sb_base,
    device bfloat*         D_part,
    uint row0, uint pos_base, uint chunk,
    uint tid, uint sg, uint lane
) {
    constexpr uint BK_PAD = 72u;
    const uint xr = tid >> 4u, grp_hi = (tid >> 3u) & 1u, lc_in8 = (tid & 7u) << 3u;
    const uint xm32 = (xr < chunk) ? 0xFFFFFFFFu : 0u;
    const device uint4* hp = reinterpret_cast<const device uint4*>(
        H + ulong(pos_base + min(xr, chunk - 1u)) * Q4_MOE_INTER + grp_hi * 64u + lc_in8);
    const uint x_dst = grp_hi * (8u * BK_PAD) + xr * BK_PAD + (((lc_in8 & 15u) >> 1u) << 3u) + ((lc_in8 >> 4u) << 1u);
    threadgroup half2* hd2 = reinterpret_cast<threadgroup half2*>(smem_h + x_dst);

    const uint qid = lane >> 2u;
    const uint col = (qid & 2u) | (lane & 1u);
    const uint tok_c0 = col * 2u, tok_c1 = tok_c0 + 1u;
    const uint sub0 = sm, sub1 = sm + 8u;
    const device uint2* w2a = DN_PK ? (reinterpret_cast<const device uint2*>(blk + sub0 * 256u) + col)
                                    : (reinterpret_cast<const device uint2*>(wda_base) + col);
    const device uint2* w2b = DN_PK ? (reinterpret_cast<const device uint2*>(blk + sub1 * 256u) + col)
                                    : (reinterpret_cast<const device uint2*>(wdb_base) + col);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ks = 0u; ks < 4u; ++ks) {
        const uint gi0 = ks * 2u, gi1 = gi0 + 1u;
        const uint2 ca0 = w2a[gi0 * 4u], cb0 = w2b[gi0 * 4u];
        const uint2 ca1 = w2a[gi1 * 4u], cb1 = w2b[gi1 * 4u];
        const float2 sa0 = DN_PK ? ox_packed_sb(blk, 4096u + sub0 * 16u, 4352u + sub0 * 8u, gi0) : down_meta.load(sa_base + ulong(gi0));
        const float2 sb0 = DN_PK ? ox_packed_sb(blk, 4096u + sub1 * 16u, 4352u + sub1 * 8u, gi0) : down_meta.load(sb_base + ulong(gi0));
        const float2 sa1 = DN_PK ? ox_packed_sb(blk, 4096u + sub0 * 16u, 4352u + sub0 * 8u, gi1) : down_meta.load(sa_base + ulong(gi1));
        const float2 sb1 = DN_PK ? ox_packed_sb(blk, 4096u + sub1 * 16u, 4352u + sub1 * 8u, gi1) : down_meta.load(sb_base + ulong(gi1));

        float4 f0, f1;
        q4_uint4_to_f32x2(hp[ks * 16u] & xm32, f0, f1);
        float s = ((f0.x + f0.y) + (f0.z + f0.w)) + ((f1.x + f1.y) + (f1.z + f1.w));
        s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u); s += simd_shuffle_xor(s, 4u);
        if ((tid & 7u) == 0u) sx_smem[grp_hi * 8u + xr] = s;
        const half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
        hd2[0] = half2(h0.x, h1.x); hd2[4] = half2(h0.y, h1.y);
        hd2[8] = half2(h0.z, h1.z); hd2[12] = half2(h0.w, h1.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ox_q4_mma_grp64_tm1(ca0, cb0, smem_h, BK_PAD, g0, g1);
            const float sx0 = sx_smem[tok_c0], sx1 = sx_smem[tok_c1];
            acc0.thread_elements()[0] += fma(sa0.x, g0.thread_elements()[0], sa0.y * sx0);
            acc0.thread_elements()[1] += fma(sa0.x, g0.thread_elements()[1], sa0.y * sx1);
            acc1.thread_elements()[0] += fma(sb0.x, g1.thread_elements()[0], sb0.y * sx0);
            acc1.thread_elements()[1] += fma(sb0.x, g1.thread_elements()[1], sb0.y * sx1);
        }
        {
            simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ox_q4_mma_grp64_tm1(ca1, cb1, smem_h + 8u * BK_PAD, BK_PAD, g0, g1);
            const float sx0 = sx_smem[8u + tok_c0], sx1 = sx_smem[8u + tok_c1];
            acc0.thread_elements()[0] += fma(sa1.x, g0.thread_elements()[0], sa1.y * sx0);
            acc0.thread_elements()[1] += fma(sa1.x, g0.thread_elements()[1], sa1.y * sx1);
            acc1.thread_elements()[0] += fma(sb1.x, g1.thread_elements()[0], sb1.y * sx0);
            acc1.thread_elements()[1] += fma(sb1.x, g1.thread_elements()[1], sb1.y * sx1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stage = reinterpret_cast<threadgroup float*>(smem_h);
    const uint r = tid >> 3u, c4 = (tid & 7u) * 4u, sg_out = c4 >> 3u, col_in8 = c4 & 7u;
    simdgroup_store(acc0, stage + sg * 8u, 32u, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r < chunk) {
        q4_st_bf16x4(D_part + ulong(sorted_slots[pos_base + r]) * Q4_HIDDEN_SIZE + row0 + sg_out * 16u + col_in8,
                     *reinterpret_cast<const threadgroup float4*>(stage + r * 32u + c4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc1, stage + sg * 8u, 32u, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r < chunk) {
        q4_st_bf16x4(D_part + ulong(sorted_slots[pos_base + r]) * Q4_HIDDEN_SIZE + row0 + sg_out * 16u + 8u + col_in8,
                     *reinterpret_cast<const threadgroup float4*>(stage + r * 32u + c4));
    }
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
    alignas(16) threadgroup half smem_h[2u * 8u * 72u]; // 2,304 B
    alignas(16) threadgroup float sx_smem[16u];         // 64 B -> 2,368 B (<= 4 KiB -> maxTG=832 on Apple7)
    const uint tid = sg * 32u + lane;
    const uint ae = tgpig.y;
    const uint row0 = tgpig.x * 64u;
    const uint exp_id = active_experts[ae];
    const uint start  = exp_offsets[ae];
    const uint end    = exp_offsets[ae + 1u];

    const uint qid = lane >> 2u;
    const uint sm  = (qid & 4u) + ((lane >> 1u) & 3u);

    if (q4_dn_packed(params.flags)) {
        const device uchar* blk = reinterpret_cast<const device uchar*>(Wd)
            + ulong(exp_id) * Q4_DN_PACKED_EXP_BYTES + ulong((row0 >> 4u) + sg) * Q4_DN_PACKED_BLK_BYTES;
        const Q4Affine zmeta{nullptr, nullptr, true};
        for (uint pos = start; pos < end; pos += 8u) {
            ox_down_m5_grp_tm8<true>(smem_h, sx_smem, H, sorted_slots, blk, sm, nullptr, nullptr, zmeta, 0ul, 0ul,
                                     D_part, row0, pos, min(8u, end - pos), tid, sg, lane);
            if (pos + 8u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const ulong gna = ulong(exp_id) * Q4_HIDDEN_SIZE + row0 + sg * 16u + sm;
    const ulong gnb = gna + 8ul;
    const device uint32_t* wda_base = Wd + gna * 64ul;
    const device uint32_t* wdb_base = Wd + gnb * 64ul;
    const Q4Affine down_meta{Sd, Bd, q4_packed(params.flags, Q4_DOWN)};
    for (uint pos = start; pos < end; pos += 8u) {
        ox_down_m5_grp_tm8<false>(smem_h, sx_smem, H, sorted_slots, nullptr, 0u, wda_base, wdb_base, down_meta, gna * 8ul, gnb * 8ul,
                                  D_part, row0, pos, min(8u, end - pos), tid, sg, lane);
        if (pos + 8u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 4. Vectorized 128-bit Pair-Streaming 8-Expert Weighted Sum + Optional Shared Add
//    Dispatch: grid = (2, T, 1), TG = (128, 1, 1) (128 threads x 8 BF16 = 1024/TG)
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
    q4_load_part(D_part + (base_ts + 0ul) * Q4_HIDDEN_SIZE + col_off, sc[0], a0, b0);
    q4_load_part(D_part + (base_ts + 1ul) * Q4_HIDDEN_SIZE + col_off, sc[1], a1, b1);
    float4 lo = a0 * sc[0] + a1 * sc[1];
    float4 hi = b0 * sc[0] + b1 * sc[1];

    q4_load_part(D_part + (base_ts + 2ul) * Q4_HIDDEN_SIZE + col_off, sc[2], a0, b0);
    q4_load_part(D_part + (base_ts + 3ul) * Q4_HIDDEN_SIZE + col_off, sc[3], a1, b1);
    lo += (a0 * sc[2] + a1 * sc[3]);
    hi += (b0 * sc[2] + b1 * sc[3]);

    q4_load_part(D_part + (base_ts + 4ul) * Q4_HIDDEN_SIZE + col_off, sc[4], a0, b0);
    q4_load_part(D_part + (base_ts + 5ul) * Q4_HIDDEN_SIZE + col_off, sc[5], a1, b1);
    lo += (a0 * sc[4] + a1 * sc[5]);
    hi += (b0 * sc[4] + b1 * sc[5]);

    q4_load_part(D_part + (base_ts + 6ul) * Q4_HIDDEN_SIZE + col_off, sc[6], a0, b0);
    q4_load_part(D_part + (base_ts + 7ul) * Q4_HIDDEN_SIZE + col_off, sc[7], a1, b1);
    lo += (a0 * sc[6] + a1 * sc[7]);
    hi += (b0 * sc[6] + b1 * sc[7]);

    const ulong y_off = ulong(tok) * Q4_HIDDEN_SIZE + col_off;
    if ((params.flags & Q4_OX_FLAG_ANE_S32_OUT) != 0u) {
        const device half* ane_s32 = reinterpret_cast<const device half*>(shared_y);
        lo = q4_round_bf16x4(lo) + q4_round_bf16x4(float4(
            float(ane_s32[(col_off + 0ul) * 32ul + tok]),
            float(ane_s32[(col_off + 1ul) * 32ul + tok]),
            float(ane_s32[(col_off + 2ul) * 32ul + tok]),
            float(ane_s32[(col_off + 3ul) * 32ul + tok])
        ));
        hi = q4_round_bf16x4(hi) + q4_round_bf16x4(float4(
            float(ane_s32[(col_off + 4ul) * 32ul + tok]),
            float(ane_s32[(col_off + 5ul) * 32ul + tok]),
            float(ane_s32[(col_off + 6ul) * 32ul + tok]),
            float(ane_s32[(col_off + 7ul) * 32ul + tok])
        ));
    } else if ((params.flags & Q4_OX_FLAG_ADD_SHARED) != 0u) {
        float4 sy0, sy1;
        q4_ld_bf16x8(shared_y + y_off, sy0, sy1);
        if ((params.flags & Q4_OX_FLAG_SHARED_PREGATED) != 0u) {
            lo += sy0; hi += sy1;
        } else {
            const float g = shgate[tok];
            lo = fma(g, sy0, lo); hi = fma(g, sy1, hi);
        }
    }
    q4_st_bf16x8(Y + y_off, lo, hi);
}
