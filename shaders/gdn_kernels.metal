// SPDX-License-Identifier: Apache-2.0
//
// Unified Metal 4.0 Gated DeltaNet (GDN) kernels for Qwen4-35B-A3B (FP16 + FP32 SSM):
//   - qwen4_gdn_step_{s1,s4,s8}{,_f16} : Single unified Metal 4 GPU-address-in-params
//     kernel covering S=1 decode, S=1..8 in-place/legacy speculative verify, fused
//     rollback-replay prologue (k_rep=0..8), short prefill (<16), and standalone replay (S=0).
//     Apple7-optimal 16-lane half-warp (128-bit coalesced uint4, 2 pairs = 4 rows/iter,
//     interleaved simd_shuffle_xor, sliding-window Stage 1, adaptive 2/4 SG/TG occupancy).
//   - qwen4_gdn_prefill_prework, qwen4_gdn_wy_solve16, qwen4_gdn_wy_scan16,
//     qwen4_gdn_prefill_norm_gate : Chunked OXIL WY Block-16 prefill (FP16 + FP32 SSM).
//
// Copyright (c) 2026 David Dalcu. The Qwen4 decode/verify/prefill prework and
// norm-gate kernels below are adapted from ddalcu/mlx-serve's MIT-licensed
// `src/transformer.zig` at tag `v26.8.11-pre-release.1`.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "common.h"

constant constexpr uint kGdnHK             = Q4_GDN_HK;          // 16u (8u TP2)
constant constexpr uint kGdnHV             = Q4_GDN_HV;          // 32u (16u TP2)
constant constexpr uint kGdnHvPerHk        = kGdnHV / kGdnHK;    // 2u
constant constexpr uint kGdnDK             = Q4_GDN_DK;          // 128u
constant constexpr uint kGdnDV             = Q4_GDN_DV;          // 128u
constant constexpr uint kGdnConvKeep       = Q4_GDN_CONV_K - 1u; // 3u
constant constexpr uint kGdnC              = Q4_GDN_QKV_DIM;     // 8192u (4096u TP2)
constant constexpr uint kGdnZDim           = Q4_GDN_Z_DIM;       // 4096u (2048u TP2)
constant constexpr uint kGdnZOff           = kGdnC;
constant constexpr uint kGdnBOff           = kGdnZOff + kGdnZDim;
constant constexpr uint kGdnAOff           = kGdnBOff + kGdnHV;
constant constexpr uint kGdnProjDim        = Q4_GDN_TOTAL_PROJ;  // 12352u
constant constexpr uint kGdnCompactProjDim = kGdnC + 2u * kGdnHV;// 8256u
constant constexpr uint kGdnSolFloats      = Q4_GDN_SOL_FLOATS;  // 544u
constant constexpr uint kGdnSmallStride    = 20u;

constant constexpr uint GDN_SSM_MODE_FP32          = 0u;
constant constexpr uint GDN_SSM_MODE_FP16          = 2u;
constant constexpr uint GDN_FLAG_SILU_GATE         = 0x04u;
constant constexpr uint GDN_FLAG_BA_CONTIGUOUS     = 0x08u;
constant constexpr uint GDN_FLAG_A_LOG_F32         = 0x10u;
constant constexpr uint GDN_WY_FLAG_HAS_INIT_STATE = 0x01u;
constant constexpr uint GDN_WY_FLAG_SSM_FP16       = 0x04u;

struct alignas(16) GdnStepArgs {
    const device bfloat* proj;
    const device bfloat* conv_w;
    const device bfloat* A_log;
    const device bfloat* dt_bias;
    const device bfloat* norm_w;
    device bfloat*       out;
    const device bfloat* conv_in[4];
    const device float*  ssm_in[4];
    device bfloat*       conv_commit[4];
    device float*        ssm_commit[4];
    device bfloat*       conv_out[4];
    device float*        ssm_out[4];
    const device bfloat* rproj[4];
    device bfloat*       saved_proj[4];
    uint32_t             lane_meta[4];   // bits 0..7 = k_rep, bits 8..15 = save_rows; [0] bits 16..23 = smem_s, 24..31 = smem_r
    uint32_t             row_off[4];     // per-lane flat row offset in proj/out (ragged)
    uint32_t             lane_steps[4];  // per-lane S_b (0 -> fallback to p.steps)
    uint32_t             tree_parent[4]; // 4-bit parent[t] per node (0xF=root); 0 => linear
    uint32_t             rep_map[4];     // 4-bit rproj index per replay step; 0 => linear identity
    GdnVerifyParams      p;
};
static_assert(sizeof(GdnStepArgs) == 432u, "GdnStepArgs must be 432 bytes");

union GdnScanSmem {
    float q_s[16u][128u];
    struct {
        float c_s[16u][kGdnSmallStride];
        float y_s[16u][kGdnSmallStride];
        float work0[4u][8u * 16u];
        float work1[4u][8u * 16u];
    } cyw;
};

// ============================================================================
// 1. Exact MLX-Order Scalar & Stage-1/Stage-3 Primitives (0-ULP)
// ============================================================================

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

static inline float gdn_log1p(float x) {
    const float xp1 = 1.0f + x;
    if (xp1 == numeric_limits<float>::max()) return numeric_limits<float>::max();
    if (xp1 == 1.0f) return x;
    return x * precise::divide(fast::log(xp1), xp1 - 1.0f);
}

static inline bfloat gdn_softplus_bf16(bfloat x, bool prefill) {
    const float xf = float(x);
    const bfloat neg_abs = bfloat(-abs(xf));
    const bfloat positive = bfloat(max(xf, 0.0f));
    const bfloat exp_term = bfloat(prefill ? fast::exp(float(neg_abs)) : precise::exp(float(neg_abs)));
    return bfloat(float(positive) + float(bfloat(gdn_log1p(float(exp_term)))));
}

static inline float gdn_sigmoid_f32(float x) {
    const float sy = precise::divide(1.0f, 1.0f + precise::exp(abs(x)));
    return (x < 0.0f) ? sy : (1.0f - sy);
}

static inline float gdn_load_a_log(const device bfloat* A_log, uint hv, uint flags) {
    return ((flags & GDN_FLAG_A_LOG_F32) != 0u) ? reinterpret_cast<const device float*>(A_log)[hv] : float(A_log[hv]);
}

static inline float gdn_compute_g(bfloat a_val, bfloat dt_bias_val, float a_log_f32, bool prefill = false) {
    const bfloat sp = gdn_softplus_bf16(bfloat(float(a_val) + float(dt_bias_val)), prefill);
    return precise::exp(-(precise::exp(a_log_f32) * float(sp)));
}

static inline float gdn_l2_row_sum_bf16(bfloat partial) {
    float tv = float(partial);
    tv += simd_shuffle_xor(tv, ushort(16u));
    tv += simd_shuffle_xor(tv, ushort(8u));
    tv += simd_shuffle_xor(tv, ushort(4u));
    tv += simd_shuffle_xor(tv, ushort(2u));
    tv += simd_shuffle_xor(tv, ushort(1u));
    return tv;
}

static inline uint gdn_channel_base(uint kind, uint hk, uint hv) {
    return (kind == 0u) ? (hk * kGdnDK)
         : ((kind == 1u) ? (kGdnHK * kGdnDK + hk * kGdnDK) : (2u * kGdnHK * kGdnDK + hv * kGdnDV));
}

static inline vec<bfloat, 4> gdn_l2_norm4(const thread bfloat* act, bfloat l2acc, float l2_eps_f, bool scale_q, float q_scale) {
    const bfloat inv = bfloat(precise::rsqrt(float(bfloat(float(bfloat(gdn_l2_row_sum_bf16(l2acc))) + float(bfloat(l2_eps_f))))));
    vec<bfloat, 4> out4;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const bfloat l2 = bfloat(float(act[i]) * float(inv));
        out4[i] = scale_q ? bfloat(float(l2) * float(bfloat(q_scale))) : l2;
    }
    return out4;
}

static inline void gdn_conv4_tap_step(
    vec<bfloat, 4> x0, vec<bfloat, 4> x1, vec<bfloat, 4> x2, vec<bfloat, 4> x3,
    const thread vec<bfloat, 4> ws[4], thread bfloat* act_out, thread bfloat& l2acc
) {
    l2acc = bfloat(0.0f);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        float acc = 0.0f;
        acc += float(x0[i]) * float(ws[i].x);
        acc += float(x1[i]) * float(ws[i].y);
        acc += float(x2[i]) * float(ws[i].z);
        acc += float(x3[i]) * float(ws[i].w);
        const bfloat act = q4_silu_bf16(bfloat(acc));
        act_out[i] = act;
        l2acc = bfloat(float(l2acc) + float(bfloat(float(act) * float(act))));
    }
}

static inline void gdn_store_conv3(device bfloat* dst, uint ch4, vec<bfloat, 4> x0, vec<bfloat, 4> x1, vec<bfloat, 4> x2) {
    *reinterpret_cast<device vec<bfloat, 4>*>(dst + 0u * size_t(kGdnC) + ch4) = x0;
    *reinterpret_cast<device vec<bfloat, 4>*>(dst + 1u * size_t(kGdnC) + ch4) = x1;
    *reinterpret_cast<device vec<bfloat, 4>*>(dst + 2u * size_t(kGdnC) + ch4) = x2;
}

static inline vec<bfloat, 4> gdn_seq_ld4(
    const device bfloat* conv_in, const device bfloat* rproj, const device bfloat* proj_row,
    size_t p_stride, uint k_rep, uint rep_map, uint ch4, uint idx
) {
    if (idx < 3u) return *reinterpret_cast<const device vec<bfloat, 4>*>(conv_in + size_t(idx) * size_t(kGdnC) + ch4);
    if (idx < 3u + k_rep) {
        const uint tr = idx - 3u;
        const uint r_src = (rep_map != 0u) ? ((rep_map >> (tr * 4u)) & 0xFu) : tr;
        return *reinterpret_cast<const device vec<bfloat, 4>*>(rproj + size_t(r_src) * size_t(kGdnCompactProjDim) + ch4);
    }
    return *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(idx - 3u - k_rep) * p_stride + ch4);
}

static inline void gdn_save_compact_proj_step(
    const device bfloat* proj_row, device bfloat* saved_proj_row, size_t p_stride, uint t, uint hv, uint lane
) {
    const uint qkv_u4_off = hv * 32u + lane;
    const device uint4* src_qkv = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride);
    device uint4* dst_row = reinterpret_cast<device uint4*>(saved_proj_row + size_t(t) * size_t(kGdnCompactProjDim));
    dst_row[qkv_u4_off] = src_qkv[qkv_u4_off];
    constexpr uint QKV_VEC = kGdnC / 8u;
    constexpr uint BA_VEC  = (2u * kGdnHV) / 8u;
    static_assert(kGdnC == kGdnHV * 32u * 8u && kGdnHV % 4u == 0u && BA_VEC <= 32u,
                  "one SIMD per value head, vector-aligned BA tail");
    if (hv == 0u && lane < BA_VEC) {
        dst_row[QKV_VEC + lane] = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride + size_t(kGdnBOff))[lane];
    }
}

static inline void gdn_load_gb_step(
    const device bfloat* proj_row, size_t p_stride, size_t b_off, size_t a_off,
    const device bfloat* A_log, const device bfloat* dt_bias,
    uint hv, uint flags, uint src_t, uint dst_t, threadgroup float* tg_g, threadgroup float* tg_beta
) {
    tg_beta[dst_t] = float(q4_sigmoid_bf16(proj_row[size_t(src_t) * p_stride + b_off + hv]));
    tg_g[dst_t] = gdn_compute_g(proj_row[size_t(src_t) * p_stride + a_off + hv], dt_bias[hv], gdn_load_a_log(A_log, hv, flags));
}

static inline void gdn_norm_gate_v4(
    vec<bfloat, 4> yv4, vec<bfloat, 4> zv4, vec<bfloat, 4> nw, device bfloat* out_ptr, float norm_eps, bool use_silu
) {
    float xs[4], sumsq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { xs[i] = float(yv4[i]); sumsq += xs[i] * xs[i]; }
    const float inv = precise::rsqrt(simd_sum(sumsq) / float(kGdnDV) + norm_eps);
    vec<bfloat, 4> ov;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const bfloat normed = bfloat(float(nw[i]) * float(bfloat(xs[i] * inv)));
        const float zv = float(zv4[i]), sig = gdn_sigmoid_f32(zv);
        ov[i] = bfloat(float(normed) * (use_silu ? (zv * sig) : sig));
    }
    *reinterpret_cast<device vec<bfloat, 4>*>(out_ptr) = ov;
}

// ============================================================================
// 2. Half-Warp (16-lane x 8-elem, 128-bit Coalesced uint4) FP16/FP32 Engine
//    2 rows per half-warp x 2 pairs/iter = 4 contiguous DV rows per loop iter.
//    Interleaved simd_shuffle_xor hides shuffle latency while keeping 0-ULP order.
// ============================================================================

struct GdnHw8 { float4 lo, hi; };

static inline float gdn_dot4(float4 a, float4 b) {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)));
}

static inline float gdn_dot_hw8(GdnHw8 a, GdnHw8 b) {
    return gdn_dot4(a.lo, b.lo) + gdn_dot4(a.hi, b.hi);
}

static inline float2 gdn_hw16_sum2(float a, float b) {
    a += simd_shuffle_xor(a, ushort(1u)); b += simd_shuffle_xor(b, ushort(1u));
    a += simd_shuffle_xor(a, ushort(2u)); b += simd_shuffle_xor(b, ushort(2u));
    a += simd_shuffle_xor(a, ushort(4u)); b += simd_shuffle_xor(b, ushort(4u));
    a += simd_shuffle_xor(a, ushort(8u)); b += simd_shuffle_xor(b, ushort(8u));
    return float2(a, b);
}

static inline GdnHw8 gdn_ld_tg_hw8(const threadgroup bfloat* p) {
    const uint4 u = *reinterpret_cast<const threadgroup uint4*>(p);
    return { q4_u16x4_to_f4(as_type<ushort4>(u.xy)), q4_u16x4_to_f4(as_type<ushort4>(u.zw)) };
}

template <uint MODE>
static inline GdnHw8 gdn_ssm_ld_hw8(const device float* base, size_t elem_off) {
    if (MODE == GDN_SSM_MODE_FP16) {
        const uint4 u = *reinterpret_cast<const device uint4*>(reinterpret_cast<const device half*>(base) + elem_off);
        return { float4(as_type<half4>(u.xy)), float4(as_type<half4>(u.zw)) };
    }
    const device float* fp = base + elem_off;
    return { *reinterpret_cast<const device float4*>(fp), *reinterpret_cast<const device float4*>(fp + 4u) };
}

template <uint MODE>
static inline void gdn_ssm_st_hw8(device float* dst, size_t elem_off, GdnHw8 s) {
    if (MODE == GDN_SSM_MODE_FP16) {
        *reinterpret_cast<device uint4*>(reinterpret_cast<device half*>(dst) + elem_off) =
            uint4(as_type<uint2>(q4_clamp_h4(s.lo)), as_type<uint2>(q4_clamp_h4(s.hi)));
    } else {
        device float* fp = dst + elem_off;
        *reinterpret_cast<device float4*>(fp)      = s.lo;
        *reinterpret_cast<device float4*>(fp + 4u) = s.hi;
    }
}

template <uint MODE>
static inline GdnHw8 gdn_carry_hw8(GdnHw8 s) {
    if (MODE == GDN_SSM_MODE_FP16) return { float4(q4_clamp_h4(s.lo)), float4(q4_clamp_h4(s.hi)) };
    return s;
}

template <bool WRITE_Y>
static inline void gdn_step_hw8_pair(
    thread GdnHw8& s0, thread GdnHw8& s1, float gt, float bt,
    uint col8, uint dv0, uint dv1, uint l16,
    const threadgroup bfloat* tk_row, const threadgroup bfloat* tq_row, threadgroup bfloat* tvy_row
) {
    const GdnHw8 kv = gdn_ld_tg_hw8(tk_row + col8);
    s0.lo *= gt; s0.hi *= gt;
    s1.lo *= gt; s1.hi *= gt;
    const float2 dots = gdn_hw16_sum2(gdn_dot_hw8(s0, kv), gdn_dot_hw8(s1, kv));
    const float d0 = (float(tvy_row[dv0]) - dots.x) * bt;
    const float d1 = (float(tvy_row[dv1]) - dots.y) * bt;
    s0.lo = fma(kv.lo, d0, s0.lo); s0.hi = fma(kv.hi, d0, s0.hi);
    s1.lo = fma(kv.lo, d1, s1.lo); s1.hi = fma(kv.hi, d1, s1.hi);
    if (WRITE_Y) {
        const GdnHw8 qv = gdn_ld_tg_hw8(tq_row + col8);
        const float2 outs = gdn_hw16_sum2(gdn_dot_hw8(s0, qv), gdn_dot_hw8(s1, qv));
        if (l16 == 0u) {
            tvy_row[dv0] = bfloat(outs.x);
            tvy_row[dv1] = bfloat(outs.y);
        }
    }
}

template <uint SSM_MODE, uint K_MODE, uint N_S>
static inline void gdn_s4_inplace_loop(
    const device float* ssm_in, device float* ssm_commit, size_t head_off,
    uint sg, uint dv_stride, uint hw, uint l16, uint col8, uint k_rep,
    const threadgroup bfloat* tk_rep, threadgroup bfloat* tv_rep,
    const threadgroup float* tg_g_rep, const threadgroup float* tg_b_rep,
    const threadgroup bfloat* tk, const threadgroup bfloat* tq, threadgroup bfloat* tvy,
    const threadgroup float* tg_g, const threadgroup float* tg_beta
) {
    const float g0 = tg_g[0], g1 = tg_g[1], g2 = tg_g[2], g3 = (N_S >= 4u) ? tg_g[3] : 0.0f;
    const float b0 = tg_beta[0], b1 = tg_beta[1], b2 = tg_beta[2], b3 = (N_S >= 4u) ? tg_beta[3] : 0.0f;
    for (uint dv_blk = sg * 4u; dv_blk < kGdnDV; dv_blk += dv_stride) {
        const uint dv0 = dv_blk + hw, dv1 = dv0 + 2u;
        const size_t o0 = head_off + size_t(dv0) * size_t(kGdnDK);
        const size_t o1 = head_off + size_t(dv1) * size_t(kGdnDK);
        GdnHw8 s0 = gdn_ssm_ld_hw8<SSM_MODE>(ssm_in, o0);
        GdnHw8 s1 = gdn_ssm_ld_hw8<SSM_MODE>(ssm_in, o1);
        if (K_MODE == 1u) {
            gdn_step_hw8_pair<false>(s0, s1, tg_g_rep[0], tg_b_rep[0], col8, dv0, dv1, l16, tk_rep, nullptr, tv_rep);
        } else if (K_MODE == 2u) {
            gdn_step_hw8_pair<false>(s0, s1, tg_g_rep[0], tg_b_rep[0], col8, dv0, dv1, l16, tk_rep + 0u * kGdnDK, nullptr, tv_rep + 0u * kGdnDV);
            s0 = gdn_carry_hw8<SSM_MODE>(s0); s1 = gdn_carry_hw8<SSM_MODE>(s1);
            gdn_step_hw8_pair<false>(s0, s1, tg_g_rep[1], tg_b_rep[1], col8, dv0, dv1, l16, tk_rep + 1u * kGdnDK, nullptr, tv_rep + 1u * kGdnDV);
        } else if (K_MODE == 3u) {
            for (uint tr = 0u; tr < k_rep; ++tr) {
                if (tr != 0u) { s0 = gdn_carry_hw8<SSM_MODE>(s0); s1 = gdn_carry_hw8<SSM_MODE>(s1); }
                gdn_step_hw8_pair<false>(s0, s1, tg_g_rep[tr], tg_b_rep[tr], col8, dv0, dv1, l16, tk_rep + tr * kGdnDK, nullptr, tv_rep + tr * kGdnDV);
            }
        }
        if (K_MODE > 0u) {
            gdn_ssm_st_hw8<SSM_MODE>(ssm_commit, o0, s0);
            gdn_ssm_st_hw8<SSM_MODE>(ssm_commit, o1, s1);
            s0 = gdn_carry_hw8<SSM_MODE>(s0); s1 = gdn_carry_hw8<SSM_MODE>(s1);
        }
        gdn_step_hw8_pair<true>(s0, s1, g0, b0, col8, dv0, dv1, l16, tk + 0u * kGdnDK, tq + 0u * kGdnDK, tvy + 0u * kGdnDV);
        s0 = gdn_carry_hw8<SSM_MODE>(s0); s1 = gdn_carry_hw8<SSM_MODE>(s1);
        gdn_step_hw8_pair<true>(s0, s1, g1, b1, col8, dv0, dv1, l16, tk + 1u * kGdnDK, tq + 1u * kGdnDK, tvy + 1u * kGdnDV);
        s0 = gdn_carry_hw8<SSM_MODE>(s0); s1 = gdn_carry_hw8<SSM_MODE>(s1);
        gdn_step_hw8_pair<true>(s0, s1, g2, b2, col8, dv0, dv1, l16, tk + 2u * kGdnDK, tq + 2u * kGdnDK, tvy + 2u * kGdnDV);
        if (N_S >= 4u) {
            s0 = gdn_carry_hw8<SSM_MODE>(s0); s1 = gdn_carry_hw8<SSM_MODE>(s1);
            gdn_step_hw8_pair<true>(s0, s1, g3, b3, col8, dv0, dv1, l16, tk + 3u * kGdnDK, tq + 3u * kGdnDK, tvy + 3u * kGdnDV);
        }
    }
}

// ============================================================================
// 3. Unified Metal 4 GDN Step Core (Sliding-Window Stage 1 + Adaptive 2/4 SG)
// ============================================================================

template <uint MAX_S, uint MAX_REP, uint SSM_MODE, uint MAX_BR>
static inline void gdn_step_core(
    constant GdnStepArgs& a, uint batch_row, uint hv, uint sg, uint n_sg, uint lane,
    threadgroup bfloat* tq, threadgroup bfloat* tk, threadgroup bfloat* tvy,
    threadgroup float* tg_g, threadgroup float* tg_beta,
    threadgroup bfloat* tk_rep, threadgroup bfloat* tv_rep,
    threadgroup float* tg_g_rep, threadgroup float* tg_b_rep
) {
    constexpr bool ALLOW_TREE = (MAX_BR > 0u);
    const uint lane_s = (MAX_S == 1u && MAX_REP == 0u) ? 1u : a.lane_steps[batch_row];
    const uint S = (MAX_S == 1u && MAX_REP == 0u) ? 1u : ((lane_s != 0u) ? lane_s : a.p.steps);
    const uint r_off = (MAX_S > 1u && lane_s != 0u) ? a.row_off[batch_row] : (batch_row * S);
    const uint tp = (ALLOW_TREE && MAX_S > 1u) ? a.tree_parent[batch_row] : 0u;
    const uint rm = (MAX_REP > 0u) ? a.rep_map[batch_row] : 0u;
    const bool has_tree = ALLOW_TREE && (tp != 0u);
    const uint meta = a.lane_meta[batch_row];
    const uint k_rep = (MAX_REP > 0u) ? (meta & 0xFFu) : 0u;
    const uint save_rows = (MAX_S > 0u) ? ((meta >> 8u) & 0xFFu) : 0u;
    if ((S == 0u && k_rep == 0u) || S > MAX_S || k_rep > MAX_REP) return;

    const uint hk = hv / kGdnHvPerHk;
    const bool owns_qk = ((hv % kGdnHvPerHk) == 0u);
    const size_t p_stride = size_t((a.p.proj_stride != 0u) ? a.p.proj_stride : kGdnProjDim);
    const float l2_eps_f = (a.p.l2_eps > 0.0f) ? a.p.l2_eps : 1e-6f;

    const device bfloat* proj_row = (S > 0u) ? (a.proj + size_t(r_off) * p_stride) : nullptr;
    device bfloat* out_row = (S > 0u) ? (a.out + size_t(r_off) * size_t(kGdnZDim)) : nullptr;
    const device bfloat* conv_in = a.conv_in[batch_row];
    const device float*  ssm_in = a.ssm_in[batch_row];
    device bfloat*       conv_commit = (MAX_REP > 0u) ? a.conv_commit[batch_row] : nullptr;
    device float*        ssm_commit = (MAX_REP > 0u) ? a.ssm_commit[batch_row] : nullptr;
    device bfloat*       conv_out = a.conv_out[batch_row];
    device float*        ssm_out = a.ssm_out[batch_row];
    const device bfloat* rproj = (MAX_REP > 0u) ? a.rproj[batch_row] : nullptr;
    device bfloat*       saved_proj = a.saved_proj[batch_row];

    // Stage 1: Sliding-Window (or Tree-Ancestor) Conv1d + save_compact_proj + g/beta.
    for (uint job = sg; job < 4u; job += n_sg) {
        if (job < 3u) {
            const uint kind = job; // 0=Q, 1=K, 2=V
            const bool is_q = (kind == 0u), is_k = (kind == 1u);
            const uint ch4 = gdn_channel_base(kind, hk, hv) + lane * 4u;
            const uint4 w01 = *reinterpret_cast<const device uint4*>(a.conv_w + ch4 * 4u);
            const uint4 w23 = *reinterpret_cast<const device uint4*>(a.conv_w + ch4 * 4u + 8u);
            const vec<bfloat, 4> ws[4] = {
                as_type<vec<bfloat, 4>>(w01.xy), as_type<vec<bfloat, 4>>(w01.zw),
                as_type<vec<bfloat, 4>>(w23.xy), as_type<vec<bfloat, 4>>(w23.zw),
            };
            if (is_q) {
                vec<bfloat, 4> x0 = gdn_seq_ld4(conv_in, rproj, proj_row, p_stride, k_rep, rm, ch4, k_rep);
                vec<bfloat, 4> x1 = gdn_seq_ld4(conv_in, rproj, proj_row, p_stride, k_rep, rm, ch4, k_rep + 1u);
                vec<bfloat, 4> x2 = gdn_seq_ld4(conv_in, rproj, proj_row, p_stride, k_rep, rm, ch4, k_rep + 2u);
                if (MAX_REP > 0u && k_rep > 0u && conv_commit != nullptr && owns_qk) gdn_store_conv3(conv_commit, ch4, x0, x1, x2);
                if (ALLOW_TREE && has_tree) {
                    const vec<bfloat, 4> c0 = x0, c1 = x1, c2 = x2;
                    vec<bfloat, 4> th[MAX_S];
                    for (uint t = 0u; t < S; ++t) {
                        const vec<bfloat, 4> x3 = *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(t) * p_stride + ch4);
                        th[t] = x3;
                        const uint p1 = (tp >> (t * 4u)) & 0xFu;
                        const uint p2 = (p1 < t) ? ((tp >> (p1 * 4u)) & 0xFu) : 0xFu;
                        const uint p3 = (p2 < p1) ? ((tp >> (p2 * 4u)) & 0xFu) : 0xFu;
                        vec<bfloat, 4> w0, w1, w2;
                        if (p1 >= t)       { w0 = c0;     w1 = c1;     w2 = c2; }
                        else if (p2 >= p1) { w0 = c1;     w1 = c2;     w2 = th[p1]; }
                        else if (p3 >= p2) { w0 = c2;     w1 = th[p2]; w2 = th[p1]; }
                        else               { w0 = th[p3]; w1 = th[p2]; w2 = th[p1]; }
                        bfloat act[4], l2acc;
                        gdn_conv4_tap_step(w0, w1, w2, x3, ws, act, l2acc);
                        *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tq + t * kGdnDK + lane * 4u) = gdn_l2_norm4(act, l2acc, l2_eps_f, true, a.p.q_scale);
                    }
                } else {
                    for (uint t = 0u; t < S; ++t) {
                        const vec<bfloat, 4> x3 = *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(t) * p_stride + ch4);
                        bfloat act[4], l2acc;
                        gdn_conv4_tap_step(x0, x1, x2, x3, ws, act, l2acc);
                        *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tq + t * kGdnDK + lane * 4u) = gdn_l2_norm4(act, l2acc, l2_eps_f, true, a.p.q_scale);
                        x0 = x1; x1 = x2; x2 = x3;
                    }
                    if (S > 0u && conv_out != nullptr && owns_qk) gdn_store_conv3(conv_out, ch4, x0, x1, x2);
                }
            } else {
                vec<bfloat, 4> x0 = *reinterpret_cast<const device vec<bfloat, 4>*>(conv_in + 0u * size_t(kGdnC) + ch4);
                vec<bfloat, 4> x1 = *reinterpret_cast<const device vec<bfloat, 4>*>(conv_in + 1u * size_t(kGdnC) + ch4);
                vec<bfloat, 4> x2 = *reinterpret_cast<const device vec<bfloat, 4>*>(conv_in + 2u * size_t(kGdnC) + ch4);
                if (MAX_REP > 0u) {
                    for (uint tr = 0u; tr < k_rep; ++tr) {
                        const uint r_src = (rm != 0u) ? ((rm >> (tr * 4u)) & 0xFu) : tr;
                        const vec<bfloat, 4> x3 = *reinterpret_cast<const device vec<bfloat, 4>*>(rproj + size_t(r_src) * size_t(kGdnCompactProjDim) + ch4);
                        bfloat act[4], l2acc;
                        gdn_conv4_tap_step(x0, x1, x2, x3, ws, act, l2acc);
                        if (is_k) *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tk_rep + tr * kGdnDK + lane * 4u) = gdn_l2_norm4(act, l2acc, l2_eps_f, false, 1.0f);
                        else      *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tv_rep + tr * kGdnDV + lane * 4u) = vec<bfloat, 4>(act[0], act[1], act[2], act[3]);
                        x0 = x1; x1 = x2; x2 = x3;
                    }
                    if (k_rep > 0u && conv_commit != nullptr && (!is_k || owns_qk)) gdn_store_conv3(conv_commit, ch4, x0, x1, x2);
                }
                if (ALLOW_TREE && has_tree) {
                    const vec<bfloat, 4> c0 = x0, c1 = x1, c2 = x2;
                    vec<bfloat, 4> th[MAX_S];
                    for (uint t = 0u; t < S; ++t) {
                        const vec<bfloat, 4> x3 = *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(t) * p_stride + ch4);
                        th[t] = x3;
                        const uint p1 = (tp >> (t * 4u)) & 0xFu;
                        const uint p2 = (p1 < t) ? ((tp >> (p1 * 4u)) & 0xFu) : 0xFu;
                        const uint p3 = (p2 < p1) ? ((tp >> (p2 * 4u)) & 0xFu) : 0xFu;
                        vec<bfloat, 4> w0, w1, w2;
                        if (p1 >= t)       { w0 = c0;     w1 = c1;     w2 = c2; }
                        else if (p2 >= p1) { w0 = c1;     w1 = c2;     w2 = th[p1]; }
                        else if (p3 >= p2) { w0 = c2;     w1 = th[p2]; w2 = th[p1]; }
                        else               { w0 = th[p3]; w1 = th[p2]; w2 = th[p1]; }
                        bfloat act[4], l2acc;
                        gdn_conv4_tap_step(w0, w1, w2, x3, ws, act, l2acc);
                        if (is_k) *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u) = gdn_l2_norm4(act, l2acc, l2_eps_f, false, 1.0f);
                        else      *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tvy + t * kGdnDV + lane * 4u) = vec<bfloat, 4>(act[0], act[1], act[2], act[3]);
                    }
                } else {
                    for (uint t = 0u; t < S; ++t) {
                        const vec<bfloat, 4> x3 = *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(t) * p_stride + ch4);
                        bfloat act[4], l2acc;
                        gdn_conv4_tap_step(x0, x1, x2, x3, ws, act, l2acc);
                        if (is_k) *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u) = gdn_l2_norm4(act, l2acc, l2_eps_f, false, 1.0f);
                        else      *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tvy + t * kGdnDV + lane * 4u) = vec<bfloat, 4>(act[0], act[1], act[2], act[3]);
                        x0 = x1; x1 = x2; x2 = x3;
                    }
                    if (S > 0u && conv_out != nullptr && (!is_k || owns_qk)) gdn_store_conv3(conv_out, ch4, x0, x1, x2);
                }
            }
        } else {
            if (MAX_REP > 0u && k_rep > 0u && lane < k_rep) {
                const uint r_src = (rm != 0u) ? ((rm >> (lane * 4u)) & 0xFu) : lane;
                gdn_load_gb_step(rproj, size_t(kGdnCompactProjDim), size_t(kGdnC), size_t(kGdnC + kGdnHV),
                                 a.A_log, a.dt_bias, hv, a.p.flags, r_src, lane, tg_g_rep, tg_b_rep);
            }
            if (S > 0u && lane < S) {
                gdn_load_gb_step(proj_row, p_stride, size_t(kGdnBOff), size_t(kGdnAOff),
                                 a.A_log, a.dt_bias, hv, a.p.flags, lane, lane, tg_g, tg_beta);
            }
            if (saved_proj != nullptr && save_rows > 0u && S > 0u) {
                for (uint t = 0u; t < save_rows; ++t) gdn_save_compact_proj_step(proj_row, saved_proj, p_stride, t, hv, lane);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: Half-Warp SSM recurrence (4 contiguous DV rows/iter, strided across n_sg).
    const uint hw = lane >> 4u, l16 = lane & 15u, col8 = l16 * 8u;
    const size_t head_off = size_t(hv) * size_t(kGdnDV) * size_t(kGdnDK) + size_t(col8);
    const bool do_commit = (MAX_REP > 0u) && (k_rep > 0u) && (ssm_commit != nullptr);
    const bool do_out = (S > 0u) && (ssm_out != nullptr);
    const uint dv_stride = n_sg * 4u;

    if (MAX_S == 1u && MAX_REP == 0u) {
        // Dedicated S=1 decode fast path: hoists kv & qv into registers once per head!
        const float gt = tg_g[0], bt = tg_beta[0];
        const GdnHw8 kv = gdn_ld_tg_hw8(tk + col8);
        const GdnHw8 qv = gdn_ld_tg_hw8(tq + col8);
        for (uint dv_blk = sg * 4u; dv_blk < kGdnDV; dv_blk += dv_stride) {
            const uint dv0 = dv_blk + hw, dv1 = dv0 + 2u;
            const size_t o0 = head_off + size_t(dv0) * size_t(kGdnDK);
            const size_t o1 = head_off + size_t(dv1) * size_t(kGdnDK);
            GdnHw8 s0 = gdn_ssm_ld_hw8<SSM_MODE>(ssm_in, o0);
            GdnHw8 s1 = gdn_ssm_ld_hw8<SSM_MODE>(ssm_in, o1);
            s0.lo *= gt; s0.hi *= gt; s1.lo *= gt; s1.hi *= gt;
            const float2 dots = gdn_hw16_sum2(gdn_dot_hw8(s0, kv), gdn_dot_hw8(s1, kv));
            const float d0 = (float(tvy[dv0]) - dots.x) * bt, d1 = (float(tvy[dv1]) - dots.y) * bt;
            s0.lo = fma(kv.lo, d0, s0.lo); s0.hi = fma(kv.hi, d0, s0.hi);
            s1.lo = fma(kv.lo, d1, s1.lo); s1.hi = fma(kv.hi, d1, s1.hi);
            const float2 outs = gdn_hw16_sum2(gdn_dot_hw8(s0, qv), gdn_dot_hw8(s1, qv));
            if (l16 == 0u) { tvy[dv0] = bfloat(outs.x); tvy[dv1] = bfloat(outs.y); }
            if (do_out) { gdn_ssm_st_hw8<SSM_MODE>(ssm_out, o0, s0); gdn_ssm_st_hw8<SSM_MODE>(ssm_out, o1, s1); }
        }
    } else if (MAX_S == 4u && (S == 4u || S == 3u) && !has_tree && !do_out && (k_rep == 0u || do_commit)) {
        // Production zero-state_out in-place speculative verify fast path (S=3 & S=4, branch hoisted outside dv loop).
        if (S == 4u) {
            if (k_rep == 0u)      gdn_s4_inplace_loop<SSM_MODE, 0u, 4u>(ssm_in, ssm_commit, head_off, sg, dv_stride, hw, l16, col8, k_rep, tk_rep, tv_rep, tg_g_rep, tg_b_rep, tk, tq, tvy, tg_g, tg_beta);
            else if (k_rep == 1u) gdn_s4_inplace_loop<SSM_MODE, 1u, 4u>(ssm_in, ssm_commit, head_off, sg, dv_stride, hw, l16, col8, k_rep, tk_rep, tv_rep, tg_g_rep, tg_b_rep, tk, tq, tvy, tg_g, tg_beta);
            else if (k_rep == 2u) gdn_s4_inplace_loop<SSM_MODE, 2u, 4u>(ssm_in, ssm_commit, head_off, sg, dv_stride, hw, l16, col8, k_rep, tk_rep, tv_rep, tg_g_rep, tg_b_rep, tk, tq, tvy, tg_g, tg_beta);
            else                  gdn_s4_inplace_loop<SSM_MODE, 3u, 4u>(ssm_in, ssm_commit, head_off, sg, dv_stride, hw, l16, col8, k_rep, tk_rep, tv_rep, tg_g_rep, tg_b_rep, tk, tq, tvy, tg_g, tg_beta);
        } else {
            if (k_rep == 0u)      gdn_s4_inplace_loop<SSM_MODE, 0u, 3u>(ssm_in, ssm_commit, head_off, sg, dv_stride, hw, l16, col8, k_rep, tk_rep, tv_rep, tg_g_rep, tg_b_rep, tk, tq, tvy, tg_g, tg_beta);
            else if (k_rep == 1u) gdn_s4_inplace_loop<SSM_MODE, 1u, 3u>(ssm_in, ssm_commit, head_off, sg, dv_stride, hw, l16, col8, k_rep, tk_rep, tv_rep, tg_g_rep, tg_b_rep, tk, tq, tvy, tg_g, tg_beta);
            else if (k_rep == 2u) gdn_s4_inplace_loop<SSM_MODE, 2u, 3u>(ssm_in, ssm_commit, head_off, sg, dv_stride, hw, l16, col8, k_rep, tk_rep, tv_rep, tg_g_rep, tg_b_rep, tk, tq, tvy, tg_g, tg_beta);
            else                  gdn_s4_inplace_loop<SSM_MODE, 3u, 3u>(ssm_in, ssm_commit, head_off, sg, dv_stride, hw, l16, col8, k_rep, tk_rep, tv_rep, tg_g_rep, tg_b_rep, tk, tq, tvy, tg_g, tg_beta);
        }
    } else if (ALLOW_TREE && MAX_S > 1u && has_tree) {
        // 0-ULP register-saved speculative tree verify (zero DRAM checkpoints!).
        constexpr uint ARR_BR = (MAX_BR > 0u) ? MAX_BR : 1u;
        uint8_t br_slot[MAX_S];
        for (uint t = 0u; t < MAX_S; ++t) br_slot[t] = 0xFFu;
        uint n_br = 0u;
        for (uint t = 1u; t < S; ++t) {
            const uint par = (tp >> (t * 4u)) & 0xFu;
            if (par < t && t > par + 1u && br_slot[par] == 0xFFu && n_br < ARR_BR) {
                br_slot[par] = uint8_t(n_br++);
            }
        }
        for (uint dv_blk = sg * 4u; dv_blk < kGdnDV; dv_blk += dv_stride) {
            const uint dv0 = dv_blk + hw, dv1 = dv0 + 2u;
            const size_t o0 = head_off + size_t(dv0) * size_t(kGdnDK);
            const size_t o1 = head_off + size_t(dv1) * size_t(kGdnDK);
            GdnHw8 s0 = gdn_ssm_ld_hw8<SSM_MODE>(ssm_in, o0);
            GdnHw8 s1 = gdn_ssm_ld_hw8<SSM_MODE>(ssm_in, o1);
            if (MAX_REP > 0u && k_rep > 0u) {
                for (uint tr = 0u; tr < k_rep; ++tr) {
                    if (tr != 0u) { s0 = gdn_carry_hw8<SSM_MODE>(s0); s1 = gdn_carry_hw8<SSM_MODE>(s1); }
                    gdn_step_hw8_pair<false>(s0, s1, tg_g_rep[tr], tg_b_rep[tr], col8, dv0, dv1, l16, tk_rep + tr * kGdnDK, nullptr, tv_rep + tr * kGdnDV);
                }
                if (do_commit) { gdn_ssm_st_hw8<SSM_MODE>(ssm_commit, o0, s0); gdn_ssm_st_hw8<SSM_MODE>(ssm_commit, o1, s1); }
            }
            GdnHw8 br0[ARR_BR], br1[ARR_BR];
            int cur_node = -1;
            for (uint t = 0u; t < S; ++t) {
                const uint par = (tp >> (t * 4u)) & 0xFu;
                if (t == 0u) {
                    if (MAX_REP > 0u && k_rep > 0u) { s0 = gdn_carry_hw8<SSM_MODE>(s0); s1 = gdn_carry_hw8<SSM_MODE>(s1); }
                } else if (int(par) == cur_node) {
                    s0 = gdn_carry_hw8<SSM_MODE>(s0); s1 = gdn_carry_hw8<SSM_MODE>(s1);
                } else if (par < S && br_slot[par] < ARR_BR) {
                    const uint bs = uint(br_slot[par]);
                    s0 = br0[bs]; s1 = br1[bs];
                }
                gdn_step_hw8_pair<true>(s0, s1, tg_g[t], tg_beta[t], col8, dv0, dv1, l16, tk + t * kGdnDK, tq + t * kGdnDK, tvy + t * kGdnDV);
                cur_node = int(t);
                if (br_slot[t] < ARR_BR) {
                    const uint bs = uint(br_slot[t]);
                    br0[bs] = gdn_carry_hw8<SSM_MODE>(s0);
                    br1[bs] = gdn_carry_hw8<SSM_MODE>(s1);
                }
            }
        }
    } else {
        for (uint dv_blk = sg * 4u; dv_blk < kGdnDV; dv_blk += dv_stride) {
            const uint dv0 = dv_blk + hw, dv1 = dv0 + 2u;
            const size_t o0 = head_off + size_t(dv0) * size_t(kGdnDK);
            const size_t o1 = head_off + size_t(dv1) * size_t(kGdnDK);
            GdnHw8 s0 = gdn_ssm_ld_hw8<SSM_MODE>(ssm_in, o0);
            GdnHw8 s1 = gdn_ssm_ld_hw8<SSM_MODE>(ssm_in, o1);
            if (MAX_REP > 0u && k_rep > 0u) {
                for (uint tr = 0u; tr < k_rep; ++tr) {
                    if (tr != 0u) { s0 = gdn_carry_hw8<SSM_MODE>(s0); s1 = gdn_carry_hw8<SSM_MODE>(s1); }
                    gdn_step_hw8_pair<false>(s0, s1, tg_g_rep[tr], tg_b_rep[tr], col8, dv0, dv1, l16, tk_rep + tr * kGdnDK, nullptr, tv_rep + tr * kGdnDV);
                }
                if (do_commit) { gdn_ssm_st_hw8<SSM_MODE>(ssm_commit, o0, s0); gdn_ssm_st_hw8<SSM_MODE>(ssm_commit, o1, s1); }
            }
            if (S > 0u) {
                for (uint t = 0u; t < S; ++t) {
                    if (t != 0u || (MAX_REP > 0u && k_rep > 0u)) { s0 = gdn_carry_hw8<SSM_MODE>(s0); s1 = gdn_carry_hw8<SSM_MODE>(s1); }
                    gdn_step_hw8_pair<true>(s0, s1, tg_g[t], tg_beta[t], col8, dv0, dv1, l16, tk + t * kGdnDK, tq + t * kGdnDK, tvy + t * kGdnDV);
                }
                if (do_out) { gdn_ssm_st_hw8<SSM_MODE>(ssm_out, o0, s0); gdn_ssm_st_hw8<SSM_MODE>(ssm_out, o1, s1); }
            }
        }
    }

    if (S == 0u) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: RMSNorm + gate across all S output steps.
    for (uint t = sg; t < S; t += n_sg) {
        const size_t base = (size_t(t) * size_t(kGdnHV) + size_t(hv)) * size_t(kGdnDV) + size_t(lane) * 4u;
        const size_t z_base = size_t(t) * p_stride + size_t(kGdnZOff) + size_t(hv) * size_t(kGdnDV) + size_t(lane) * 4u;
        gdn_norm_gate_v4(
            *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tvy + t * kGdnDV + lane * 4u),
            *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + z_base),
            *reinterpret_cast<const device vec<bfloat, 4>*>(a.norm_w + lane * 4u),
            out_row + base, a.p.norm_eps, (a.p.flags & GDN_FLAG_SILU_GATE) != 0u);
    }
}

template <uint SSM_MODE>
kernel void gdn_step_s1_t(
    constant GdnStepArgs& a [[buffer(0)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint B = (a.p.batch != 0u) ? a.p.batch : 1u, batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV;
    if (batch_row >= B || batch_row >= 4u) return;
    alignas(16) threadgroup bfloat tq[kGdnDK], tk[kGdnDK], tvy[kGdnDV];
    threadgroup float tg_g[1], tg_beta[1];
    gdn_step_core<1u, 0u, SSM_MODE, 0u>(a, batch_row, hv, sg, n_sg, lane, tq, tk, tvy, tg_g, tg_beta, nullptr, nullptr, nullptr, nullptr);
}

template <uint MAX_S, uint MAX_REP, uint SSM_MODE, uint MAX_BR>
kernel void gdn_step_multi_t(
    constant GdnStepArgs& a [[buffer(0)]],
    threadgroup uchar* tg_raw [[threadgroup(0)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint B = (a.p.batch != 0u) ? a.p.batch : 1u, batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV;
    if (batch_row >= B || batch_row >= 4u) return;
    const uint m0 = a.lane_meta[0];
    const uint smem_s = ((m0 >> 16u) & 0xFFu) ? ((m0 >> 16u) & 0xFFu) : MAX_S;
    const uint smem_r = ((m0 >> 16u) & 0xFFu) ? ((m0 >> 24u) & 0xFFu) : MAX_REP;
    threadgroup bfloat* tq      = reinterpret_cast<threadgroup bfloat*>(tg_raw);
    threadgroup bfloat* tk      = tq + smem_s * kGdnDK;
    threadgroup bfloat* tvy     = tk + smem_s * kGdnDK;
    threadgroup bfloat* tk_rep  = tvy + smem_s * kGdnDV;
    threadgroup bfloat* tv_rep  = tk_rep + smem_r * kGdnDK;
    threadgroup float*  tg_g    = reinterpret_cast<threadgroup float*>(tv_rep + smem_r * kGdnDV);
    threadgroup float*  tg_beta = tg_g + smem_s;
    threadgroup float*  tg_g_rep = tg_beta + smem_s;
    threadgroup float*  tg_b_rep = tg_g_rep + smem_r;
    gdn_step_core<MAX_S, MAX_REP, SSM_MODE, MAX_BR>(a, batch_row, hv, sg, n_sg, lane, tq, tk, tvy, tg_g, tg_beta, tk_rep, tv_rep, tg_g_rep, tg_b_rep);
}

#define GDN_INST2(MACRO, BASE) \
    MACRO(BASE, 0u) \
    MACRO(BASE##_f16, 2u)

#define GDN_S1(NAME, MODE) \
    template [[host_name(#NAME)]] kernel void gdn_step_s1_t<MODE>(constant GdnStepArgs&, uint, uint, uint, uint3);
#define GDN_S4(NAME, MODE) \
    template [[host_name(#NAME)]] kernel void gdn_step_multi_t<4u, 4u, MODE, 0u>(constant GdnStepArgs&, threadgroup uchar*, uint, uint, uint, uint3);
#define GDN_S8(NAME, MODE) \
    template [[host_name(#NAME)]] kernel void gdn_step_multi_t<8u, 8u, MODE, 0u>(constant GdnStepArgs&, threadgroup uchar*, uint, uint, uint, uint3);
#define GDN_S8_T1(NAME, MODE) \
    template [[host_name(#NAME)]] kernel void gdn_step_multi_t<8u, 8u, MODE, 1u>(constant GdnStepArgs&, threadgroup uchar*, uint, uint, uint, uint3);
#define GDN_S8_T3(NAME, MODE) \
    template [[host_name(#NAME)]] kernel void gdn_step_multi_t<8u, 8u, MODE, 3u>(constant GdnStepArgs&, threadgroup uchar*, uint, uint, uint, uint3);

GDN_INST2(GDN_S1, qwen4_gdn_step_s1)
GDN_INST2(GDN_S4, qwen4_gdn_step_s4)
GDN_INST2(GDN_S8, qwen4_gdn_step_s8)
GDN_INST2(GDN_S8_T1, qwen4_gdn_step_s8_t1)
GDN_INST2(GDN_S8_T3, qwen4_gdn_step_s8_t3)

#undef GDN_S1
#undef GDN_S4
#undef GDN_S8
#undef GDN_S8_T1
#undef GDN_S8_T3
#undef GDN_INST2

// ============================================================================
// 4. Prefill Prework (Sliding-Window Conv1d + SiLU + L2 Norm + g/beta)
// ============================================================================

kernel void qwen4_gdn_prefill_prework(
    const device bfloat* qkv [[buffer(0)]], const device bfloat* conv_state [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]], const device bfloat* b_in [[buffer(3)]],
    const device bfloat* a_in [[buffer(4)]], const device bfloat* A_log [[buffer(5)]],
    const device bfloat* dt_bias [[buffer(6)]], device bfloat* q_out [[buffer(7)]],
    device bfloat* k_out [[buffer(8)]], device bfloat* v_out [[buffer(9)]],
    device bfloat* conv_out [[buffer(10)]], device float* g_out [[buffer(11)]],
    device bfloat* beta_out [[buffer(12)]], constant GdnVerifyParams& p [[buffer(13)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint t_start = tgid.y * 32u + sg * 8u, logical_head = tgid.z, L = p.steps;
    if (t_start >= L || logical_head >= (2u * kGdnHK + kGdnHV)) return;

    const bool is_q = (logical_head < kGdnHK);
    const bool is_k = (logical_head >= kGdnHK && logical_head < 2u * kGdnHK);
    const uint head = is_q ? logical_head : (is_k ? logical_head - kGdnHK : logical_head - 2u * kGdnHK);
    const uint ch4 = gdn_channel_base(is_q ? 0u : (is_k ? 1u : 2u), head, head) + lane * 4u;
    const uint qkv_stride_u = (p.proj_stride != 0u) ? p.proj_stride : kGdnC;
    const size_t qkv_stride = size_t(qkv_stride_u);
    const size_t ba_stride = size_t(((p.flags & GDN_FLAG_BA_CONTIGUOUS) != 0u) ? kGdnHV : ((qkv_stride_u >= kGdnProjDim) ? qkv_stride_u : kGdnHV));
    const float l2_eps_f = (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f;
    const float a_log_f = (!is_q && !is_k && lane == 0u) ? gdn_load_a_log(A_log, head, p.flags) : 0.0f;
    const bfloat dt_b = (!is_q && !is_k && lane == 0u) ? dt_bias[head] : bfloat(0.0f);

    const uint4 w01 = *reinterpret_cast<const device uint4*>(conv_w + ch4 * 4u);
    const uint4 w23 = *reinterpret_cast<const device uint4*>(conv_w + ch4 * 4u + 8u);
    const vec<bfloat, 4> ws[4] = {
        as_type<vec<bfloat, 4>>(w01.xy), as_type<vec<bfloat, 4>>(w01.zw),
        as_type<vec<bfloat, 4>>(w23.xy), as_type<vec<bfloat, 4>>(w23.zw),
    };

    vec<bfloat, 4> x0 = gdn_seq_ld4(conv_state, nullptr, qkv, qkv_stride, 0u, 0u, ch4, t_start);
    vec<bfloat, 4> x1 = gdn_seq_ld4(conv_state, nullptr, qkv, qkv_stride, 0u, 0u, ch4, t_start + 1u);
    vec<bfloat, 4> x2 = gdn_seq_ld4(conv_state, nullptr, qkv, qkv_stride, 0u, 0u, ch4, t_start + 2u);

    if (L < kGdnConvKeep && t_start == 0u) {
        for (uint old_row = 0u; old_row < (kGdnConvKeep - L); ++old_row) {
            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out + size_t(old_row) * size_t(kGdnC) + ch4) =
                *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state + size_t(old_row + L) * size_t(kGdnC) + ch4);
        }
    }

    const uint t_end = min(L, t_start + 8u);
    for (uint row = t_start; row < t_end; ++row) {
        const vec<bfloat, 4> x3 = *reinterpret_cast<const device vec<bfloat, 4>*>(qkv + size_t(row) * qkv_stride + ch4);
        bfloat act[4], l2acc;
        gdn_conv4_tap_step(x0, x1, x2, x3, ws, act, l2acc);
        x0 = x1; x1 = x2; x2 = x3;

        if (is_q || is_k) {
            const size_t out_base = (size_t(row) * size_t(kGdnHK) + size_t(head)) * size_t(kGdnDK) + size_t(lane) * 4u;
            *reinterpret_cast<device vec<bfloat, 4>*>((is_q ? q_out : k_out) + out_base) =
                gdn_l2_norm4(act, l2acc, l2_eps_f, is_q, p.q_scale);
        } else {
            const size_t out_base = (size_t(row) * size_t(kGdnHV) + size_t(head)) * size_t(kGdnDV) + size_t(lane) * 4u;
            *reinterpret_cast<device vec<bfloat, 4>*>(v_out + out_base) = vec<bfloat, 4>(act[0], act[1], act[2], act[3]);
            if (lane == 0u) {
                const size_t ba_off = size_t(row) * ba_stride + size_t(head);
                const size_t gb_off = size_t(row) * size_t(kGdnHV) + size_t(head);
                beta_out[gb_off] = q4_sigmoid_bf16(b_in[ba_off]);
                g_out[gb_off] = gdn_compute_g(a_in[ba_off], dt_b, a_log_f, true);
            }
        }
        if (row + kGdnConvKeep >= L) {
            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out + size_t(row + kGdnConvKeep - L) * size_t(kGdnC) + ch4) = x3;
        }
    }
}

// ============================================================================
// 5 & 6. OXIL WY Block-16 Solve & FP32 simdgroup_float8x8 Scan
// ============================================================================

#pragma clang fp contract(fast)
kernel void qwen4_gdn_wy_solve16(
    const device bfloat* q [[buffer(0)]], const device bfloat* k [[buffer(1)]],
    const device float* g [[buffer(2)]], const device bfloat* beta [[buffer(3)]],
    device float* sol_out [[buffer(4)]], constant GdnWyParams& p [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint batch = (p.batch != 0u) ? p.batch : 1u, L = p.seq_len;
    const uint kh = tgid.x, blk = tgid.y, b_idx = tgid.z, t0 = blk * 16u;
    if (b_idx >= batch || kh >= kGdnHK || t0 >= L) return;

    const uint B = min(16u, L - t0), tid = sg * 32u + lane;
    const uint n_blks = (p.num_blocks != 0u) ? p.num_blocks : ((L + 15u) / 16u);
    const size_t sol_stride = size_t((p.sol_stride != 0u) ? p.sol_stride : kGdnSolFloats);

    const device bfloat* q_b    = q + size_t(b_idx) * size_t(L) * size_t(kGdnHK) * size_t(kGdnDK);
    const device bfloat* k_b    = k + size_t(b_idx) * size_t(L) * size_t(kGdnHK) * size_t(kGdnDK);
    const device float*  g_b    = g + size_t(b_idx) * size_t(L) * size_t(kGdnHV);
    const device bfloat* beta_b = beta + size_t(b_idx) * size_t(L) * size_t(kGdnHV);
    device float*        sol_b  = sol_out + size_t(b_idx) * size_t(kGdnHV) * size_t(n_blks) * sol_stride;

    union GdnSolveSmem {
        ushort4 k_s[16u * 32u];
        float c_s[2u][16u][16u];
    };
    alignas(16) threadgroup GdnSolveSmem sm;
    threadgroup float kk_s[16u][16u], kq_s[16u][16u];

    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint idx = tid + pass * 128u;
        const uint r = idx >> 4u, l8 = idx & 15u;
        threadgroup uint4* kd = reinterpret_cast<threadgroup uint4*>(&sm.k_s[r * 32u + (l8 << 1u)]);
        if (r < B) {
            const size_t ko = (size_t(t0 + r) * size_t(kGdnHK) + size_t(kh)) * size_t(kGdnDK) + size_t(l8) * 8u;
            *kd = *reinterpret_cast<const device uint4*>(k_b + ko);
        } else {
            *kd = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rows4[4] = { sg, 15u - sg, sg + 4u, 11u - sg };
    #pragma unroll
    for (uint ri = 0u; ri < 4u; ++ri) {
        const uint t = rows4[ri];
        if (t < B) {
            const float4 kt = q4_u16x4_to_f4(sm.k_s[t * 32u + lane]);
            const size_t qo = (size_t(t0 + t) * size_t(kGdnHK) + size_t(kh)) * size_t(kGdnDK) + size_t(lane) * 4u;
            const float4 qt = q4_ld_bf16x4(q_b + qo);
            uint i = 0u;
            for (; i + 1u < t; i += 2u) {
                const float4 k0 = q4_u16x4_to_f4(sm.k_s[i * 32u + lane]);
                const float4 k1 = q4_u16x4_to_f4(sm.k_s[(i + 1u) * 32u + lane]);
                const float dq0 = simd_sum(dot(qt, k0)), dk0 = simd_sum(dot(kt, k0));
                const float dq1 = simd_sum(dot(qt, k1)), dk1 = simd_sum(dot(kt, k1));
                if (lane == 0u) {
                    kq_s[t][i] = dq0; kk_s[t][i] = dk0;
                    kq_s[t][i + 1u] = dq1; kk_s[t][i + 1u] = dk1;
                }
            }
            for (; i <= t; ++i) {
                const float4 ki = q4_u16x4_to_f4(sm.k_s[i * 32u + lane]);
                const float dq = simd_sum(dot(qt, ki));
                const float dk = (i < t) ? simd_sum(dot(kt, ki)) : 0.0f;
                if (lane == 0u) {
                    kq_s[t][i] = dq;
                    if (i < t) kk_s[t][i] = dk;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < kGdnHvPerHk) {
        const uint hv = kh * kGdnHvPerHk + sg;
        const float g_lane = (lane < B) ? g_b[size_t(t0 + lane) * size_t(kGdnHV) + size_t(hv)] : 1.0f;
        const float b_lane = (lane < B) ? float(beta_b[size_t(t0 + lane) * size_t(kGdnHV) + size_t(hv)]) : 0.0f;
        device float* dst = sol_b + (size_t(hv) * size_t(n_blks) + size_t(blk)) * sol_stride;

        float d_run = 1.0f, gam_i = 1.0f;
        for (uint t = 0u; t < 16u; ++t) {
            d_run = (t < B) ? (d_run * simd_shuffle(g_lane, ushort(t))) : 0.0f;
            if (lane == t) dst[512u + t] = d_run;
            if (t + 1u == B && lane == 0u) dst[528u] = d_run;
        }
        if (lane >= 1u && lane < 16u) dst[528u + lane] = 0.0f;

        for (uint t = 0u; t < B; ++t) {
            const float gt = simd_shuffle(g_lane, ushort(t)), bt = simd_shuffle(b_lane, ushort(t));
            if (lane < t) gam_i *= gt;
            const float a_val = (lane < t) ? (bt * gam_i * kk_s[t][lane]) : 0.0f;
            const float w_val = (lane <= t) ? (gam_i * kq_s[t][lane]) : 0.0f;
            float acc_c = 0.0f, acc_y = 0.0f;
            for (uint i = 0u; i < t; ++i) {
                const float ci = (lane < 16u) ? sm.c_s[sg][i][lane] : 0.0f;
                acc_c = fma(-simd_shuffle(a_val, ushort(i)), ci, acc_c);
                acc_y = fma(simd_shuffle(w_val, ushort(i)), ci, acc_y);
            }
            const float ct = (lane < t) ? acc_c : ((lane == t) ? bt : 0.0f);
            if (lane < 16u) sm.c_s[sg][t][lane] = ct;
            acc_y = fma(simd_shuffle(w_val, ushort(t)), ct, acc_y);
            if (lane < 16u) dst[256u + t * 16u + lane] = (lane <= t) ? acc_y : 0.0f;
        }
        for (uint i = 0u; i < 16u; ++i) {
            const float e_i = (i < B) ? simd_shuffle(gam_i, ushort(i)) : 0.0f;
            if (lane < 16u) {
                dst[i * 16u + lane] = (i < B && lane < B) ? (e_i * sm.c_s[sg][i][lane]) : 0.0f;
                if (i >= B) dst[256u + i * 16u + lane] = 0.0f;
            }
        }
    }
}

#pragma clang fp contract(off)
static inline void gdn_wy_tri_mma(
    simdgroup_float8x8 r0, simdgroup_float8x8 r1, const threadgroup float mat_s[16u][kGdnSmallStride],
    thread simdgroup_float8x8& o0, thread simdgroup_float8x8& o1
) {
    simdgroup_float8x8 t00, t10, t11;
    simdgroup_load(t00, &mat_s[0][0], kGdnSmallStride, ulong2(0, 0), true);
    simdgroup_load(t10, &mat_s[8][0], kGdnSmallStride, ulong2(0, 0), true);
    simdgroup_load(t11, &mat_s[8][8], kGdnSmallStride, ulong2(0, 0), true);
    o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_multiply_accumulate(o0, r0, t00, o0);
    simdgroup_multiply_accumulate(o1, r0, t10, o1);
    simdgroup_multiply_accumulate(o1, r1, t11, o1);
}

static inline void gdn_wy_smat_dot16_dual(
    const thread simdgroup_float8x8 s_mat[16],
    const threadgroup float q_s[16u][128u], const threadgroup float k_s[16u][128u],
    thread simdgroup_float8x8& o0, thread simdgroup_float8x8& o1,
    thread simdgroup_float8x8& m0, thread simdgroup_float8x8& m1
) {
    o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    m0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    m1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) {
        simdgroup_float8x8 q0, q1, k0, k1;
        simdgroup_load(q0, &q_s[0][c * 8u], 128u, ulong2(0, 0), true);
        simdgroup_load(k0, &k_s[0][c * 8u], 128u, ulong2(0, 0), true);
        simdgroup_load(q1, &q_s[8][c * 8u], 128u, ulong2(0, 0), true);
        simdgroup_load(k1, &k_s[8][c * 8u], 128u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(o0, s_mat[c], q0, o0);
        simdgroup_multiply_accumulate(m0, s_mat[c], k0, m0);
        simdgroup_multiply_accumulate(o1, s_mat[c], q1, o1);
        simdgroup_multiply_accumulate(m1, s_mat[c], k1, m1);
    }
}

static inline void gdn_wy_store_pair16(simdgroup_float8x8 a0, simdgroup_float8x8 a1, threadgroup float* work) {
    simdgroup_store(a0, work, 16u);
    simdgroup_store(a1, work + 8u, 16u);
}

kernel void qwen4_gdn_wy_scan16(
    const device bfloat* q [[buffer(0)]], const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]], const device float* sol_in [[buffer(3)]],
    const device float* state_in [[buffer(4)]], device bfloat* y_raw [[buffer(5)]],
    device float* state_out [[buffer(6)]], constant GdnWyParams& p [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint batch = (p.batch != 0u) ? p.batch : 1u, L = p.seq_len;
    const uint tile = tgid.x, hv = tgid.y, b_idx = tgid.z;
    if (b_idx >= batch || tile >= 4u || hv >= kGdnHV || L == 0u) return;

    const uint tid = sg * 32u + lane, dv_sg = tile * 32u + sg * 8u, kh = hv / kGdnHvPerHk;
    const uint n_blks = (p.num_blocks != 0u) ? p.num_blocks : ((L + 15u) / 16u);
    const size_t sol_stride = size_t((p.sol_stride != 0u) ? p.sol_stride : kGdnSolFloats);

    const device bfloat* q_b   = q + size_t(b_idx) * size_t(L) * size_t(kGdnHK) * size_t(kGdnDK);
    const device bfloat* k_b   = k + size_t(b_idx) * size_t(L) * size_t(kGdnHK) * size_t(kGdnDK);
    const device bfloat* v_b   = v + size_t(b_idx) * size_t(L) * size_t(kGdnHV) * size_t(kGdnDK);
    const device float*  sol_b = sol_in + size_t(b_idx) * size_t(kGdnHV) * size_t(n_blks) * sol_stride;
    device bfloat*       y_b   = y_raw + size_t(b_idx) * size_t(L) * size_t(kGdnHV) * size_t(kGdnDK);

    alignas(16) threadgroup float k_s[16u][128u];
    alignas(16) threadgroup GdnScanSmem smem;
    threadgroup float* my_w0 = smem.cyw.work0[sg];
    threadgroup float* my_w1 = smem.cyw.work1[sg];
    threadgroup float* tg_ssm_rows = (sg < 2u) ? &k_s[sg * 8u][0u] : &smem.q_s[(sg - 2u) * 8u][0u];

    const size_t s_head = (size_t(b_idx) * size_t(kGdnHV) + size_t(hv)) * size_t(kGdnDK) * size_t(kGdnDK);
    const bool ssm_f16 = (p.flags & GDN_WY_FLAG_SSM_FP16) != 0u;
    simdgroup_float8x8 s_mat[16];

    if ((p.flags & GDN_WY_FLAG_HAS_INIT_STATE) != 0u) {
        if (ssm_f16) {
            const device half* h_in = reinterpret_cast<const device half*>(state_in) + s_head + size_t(dv_sg) * size_t(kGdnDK);
            for (uint r = 0u; r < 8u; ++r) {
                *reinterpret_cast<threadgroup float4*>(tg_ssm_rows + r * 128u + lane * 4u) =
                    float4(*reinterpret_cast<const device half4*>(h_in + size_t(r) * size_t(kGdnDK) + size_t(lane) * 4u));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint c = 0u; c < 16u; ++c) simdgroup_load(s_mat[c], tg_ssm_rows + c * 8u, kGdnDK);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const device float* st_in = state_in + s_head + size_t(dv_sg) * size_t(kGdnDK);
            #pragma unroll
            for (uint c = 0u; c < 16u; ++c) simdgroup_load(s_mat[c], st_in + size_t(c) * 8u, kGdnDK);
        }
    } else {
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) s_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint blk = 0u; blk < n_blks; ++blk) {
        const uint t0 = blk * 16u, B = min(16u, L - t0);
        const bool cold = blk == 0u && (p.flags & GDN_WY_FLAG_HAS_INIT_STATE) == 0u;
        const device float* sol = sol_b + (size_t(hv) * size_t(n_blks) + size_t(blk)) * sol_stride;

        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint idx = tid + pass * 128u;
            const uint r = idx >> 4u, l8 = idx & 15u;
            threadgroup float4* kd = reinterpret_cast<threadgroup float4*>(&k_s[r][l8 << 3u]);
            threadgroup float4* qd = reinterpret_cast<threadgroup float4*>(&smem.q_s[r][l8 << 3u]);
            if (r < B) {
                const size_t qko = (size_t(t0 + r) * size_t(kGdnHK) + size_t(kh)) * size_t(kGdnDK) + size_t(l8) * 8u;
                const uint4 kr = *reinterpret_cast<const device uint4*>(k_b + qko);
                kd[0] = q4_u16x4_to_f4(as_type<ushort4>(kr.xy));
                kd[1] = q4_u16x4_to_f4(as_type<ushort4>(kr.zw));
                if (!cold) {
                    const uint4 qr = *reinterpret_cast<const device uint4*>(q_b + qko);
                    qd[0] = q4_u16x4_to_f4(as_type<ushort4>(qr.xy));
                    qd[1] = q4_u16x4_to_f4(as_type<ushort4>(qr.zw));
                }
            } else {
                kd[0] = float4(0.0f); kd[1] = float4(0.0f);
                qd[0] = float4(0.0f); qd[1] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 o0, o1, m0, m1;
        if (cold) {
            const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            o0 = zero; o1 = zero; m0 = zero; m1 = zero;
        } else {
            gdn_wy_smat_dot16_dual(s_mat, smem.q_s, k_s, o0, o1, m0, m1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 256u; idx += 128u) {
            smem.cyw.c_s[idx >> 4u][idx & 15u] = sol[idx];
            smem.cyw.y_s[idx >> 4u][idx & 15u] = sol[256u + idx];
        }
        gdn_wy_store_pair16(o0, o1, my_w0);
        gdn_wy_store_pair16(m0, m1, my_w1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint t_l = lane >> 1u, r4 = (lane & 1u) << 2u;
        const float d_t = sol[512u + t_l];
        const float4 vv = (t_l < B)
            ? q4_ld_bf16x4(v_b + (size_t(t0 + t_l) * size_t(kGdnHV) + size_t(hv)) * size_t(kGdnDK) + size_t(dv_sg + r4))
            : float4(0.0f);
        float4 op_reg;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint w_idx = (r4 + j) * 16u + t_l;
            op_reg[j] = my_w0[w_idx] * d_t;
            my_w0[w_idx] = (t_l < B) ? fma(-d_t, my_w1[w_idx], vv[j]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 r0, r1, oa0, oa1, u0, u1;
        simdgroup_load(r0, my_w0, 16u);
        simdgroup_load(r1, my_w0 + 8u, 16u);
        gdn_wy_tri_mma(r0, r1, smem.cyw.y_s, oa0, oa1);
        gdn_wy_tri_mma(r0, r1, smem.cyw.c_s, u0, u1);
        gdn_wy_store_pair16(oa0, oa1, my_w1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t_l < B) {
            float4 yv;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) yv[j] = op_reg[j] + my_w1[(r4 + j) * 16u + t_l];
            q4_st_bf16x4(y_b + (size_t(t0 + t_l) * size_t(kGdnHV) + size_t(hv)) * size_t(kGdnDK) + size_t(dv_sg + r4), yv);
        }

        const float d_blk = sol[528u];
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            s_mat[c].thread_elements()[0] *= d_blk;
            s_mat[c].thread_elements()[1] *= d_blk;
            simdgroup_float8x8 k0, k1;
            simdgroup_load(k0, &k_s[0][c * 8u], 128u);
            simdgroup_load(k1, &k_s[8][c * 8u], 128u);
            simdgroup_multiply_accumulate(s_mat[c], u0, k0, s_mat[c]);
            simdgroup_multiply_accumulate(s_mat[c], u1, k1, s_mat[c]);
        }
        if (blk + 1u < n_blks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (ssm_f16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) simdgroup_store(s_mat[c], tg_ssm_rows + c * 8u, kGdnDK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device half* h_out = reinterpret_cast<device half*>(state_out) + s_head + size_t(dv_sg) * size_t(kGdnDK);
        for (uint r = 0u; r < 8u; ++r) {
            const float4 s = *reinterpret_cast<const threadgroup float4*>(tg_ssm_rows + r * 128u + lane * 4u);
            *reinterpret_cast<device half4*>(h_out + size_t(r) * size_t(kGdnDK) + size_t(lane) * 4u) = q4_clamp_h4(s);
        }
    } else {
        device float* st_out = state_out + s_head + size_t(dv_sg) * size_t(kGdnDK);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) simdgroup_store(s_mat[c], st_out + size_t(c) * 8u, kGdnDK);
    }
}

// ============================================================================
// 7. qwen4_gdn_prefill_norm_gate
// ============================================================================

#pragma clang fp contract(off)
kernel void qwen4_gdn_prefill_norm_gate(
    const device bfloat* y [[buffer(0)]], const device bfloat* z [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant GdnVerifyParams& p [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint t_start = tgid.y * 16u + sg * 4u, head = tgid.z, L = p.steps;
    if (t_start >= L || head >= kGdnHV) return;
    const size_t z_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnZDim);
    const vec<bfloat, 4> nw = *reinterpret_cast<const device vec<bfloat, 4>*>(norm_w + lane * 4u);
    const bool use_silu = (p.flags & GDN_FLAG_SILU_GATE) != 0u;
    const uint t_end = min(L, t_start + 4u);
    for (uint row = t_start; row < t_end; ++row) {
        const size_t y_base = (size_t(row) * size_t(kGdnHV) + size_t(head)) * size_t(kGdnDV) + size_t(lane) * 4u;
        const size_t z_base = size_t(row) * z_stride + size_t(head) * size_t(kGdnDV) + size_t(lane) * 4u;
        gdn_norm_gate_v4(
            *reinterpret_cast<const device vec<bfloat, 4>*>(y + y_base),
            *reinterpret_cast<const device vec<bfloat, 4>*>(z + z_base),
            nw, out + y_base, p.norm_eps, use_silu);
    }
}
