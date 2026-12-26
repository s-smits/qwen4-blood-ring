// SPDX-License-Identifier: Apache-2.0
//
// Standalone Metal 3.2 Gated DeltaNet (GDN) kernels for Qwen4-35B-A3B:
//   qwen4_gdn_batch_decode_step{_multi}, qwen4_gdn_batch_verify_step{_multi,_multi_s2,_multi_s4},
//   qwen4_gdn_batch_verify_step_replay_prologue{_i16},
//   qwen4_gdn_verify_replay_single, qwen4_gdn_prefill_prework, qwen4_gdn_compute_g_beta,
//   qwen4_gdn_wy_solve16, qwen4_gdn_wy_scan16, qwen4_gdn_prefill_norm_gate.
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

constant constexpr uint kGdnHK             = Q4_GDN_HK;          // 16u
constant constexpr uint kGdnHV             = Q4_GDN_HV;          // 32u
constant constexpr uint kGdnHvPerHk        = kGdnHV / kGdnHK;    // 2u
constant constexpr uint kGdnDK             = Q4_GDN_DK;          // 128u
constant constexpr uint kGdnDV             = Q4_GDN_DV;          // 128u
constant constexpr uint kGdnConvKeep       = Q4_GDN_CONV_K - 1u; // 3u
constant constexpr uint kGdnC              = Q4_GDN_QKV_DIM;     // 8192u
constant constexpr uint kGdnZDim           = Q4_GDN_Z_DIM;       // 4096u
constant constexpr uint kGdnZOff           = kGdnC;              // 8192u
constant constexpr uint kGdnBOff           = kGdnZOff + kGdnZDim;// 12288u
constant constexpr uint kGdnAOff           = kGdnBOff + kGdnHV;  // 12320u
constant constexpr uint kGdnProjDim        = Q4_GDN_TOTAL_PROJ;  // 12352u
constant constexpr uint kGdnCompactProjDim = kGdnC + 2u * kGdnHV;// 8256u (QKV + b + a, drops Z[4096])
constant constexpr uint kGdnSimdgroups     = kGdnDV / 8u;        // 16u (512 threads)
constant constexpr uint kGdnMaxVerifySteps = 8u;
constant constexpr uint kGdnSolFloats      = Q4_GDN_SOL_FLOATS;  // 544u
constant constexpr size_t kGdnSsmInt16QElems = size_t(kGdnHV) * size_t(kGdnDV) * size_t(kGdnDK); // 524288
constant constexpr size_t kGdnSsmInt16Bytes  = kGdnSsmInt16QElems * sizeof(short) + size_t(kGdnHV) * size_t(kGdnDV) * sizeof(float); // 1064960

constant constexpr uint GDN_FLAG_WRITE_CONV_WINDOW = 0x01u;
constant constexpr uint GDN_FLAG_SILU_GATE         = 0x04u;
constant constexpr uint GDN_FLAG_BA_CONTIGUOUS     = 0x08u;
constant constexpr uint GDN_FLAG_SKIP_SAVED_PROJ   = 0x20u;
constant constexpr uint GDN_FLAG_WRITE_COMMIT_STATE = 0x40u;
constant constexpr uint GDN_WY_FLAG_HAS_INIT_STATE = 0x01u;
constant constexpr uint GDN_WY_FLAG_SSM_INT16      = 0x02u;
constant constexpr uint kGdnSmallStride            = 20u;

union GdnScanSmem {
    float q_s[16u][128u];
    struct {
        float c_s[16u][kGdnSmallStride];
        float y_s[16u][kGdnSmallStride];
        float work_s[4u][8u * kGdnSmallStride];
    } cyw;
};

// ============================================================================
// Internal Helpers (all gdn_-prefixed static inline)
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
    const bfloat log_term = bfloat(gdn_log1p(float(exp_term)));
    return bfloat(float(positive) + float(log_term));
}

static inline float gdn_sigmoid_f32(float x) {
    const float sy = precise::divide(1.0f, 1.0f + precise::exp(abs(x)));
    return (x < 0.0f) ? sy : (1.0f - sy);
}

static inline float gdn_load_a_log(const device bfloat* A_log, uint hv, uint flags) {
    return ((flags & 16u) != 0u) ? reinterpret_cast<const device float*>(A_log)[hv] : float(A_log[hv]);
}

static inline float gdn_compute_g(bfloat a_val, bfloat dt_bias_val, float a_log_f32, bool prefill = false) {
    const bfloat apd = bfloat(float(a_val) + float(dt_bias_val));
    const bfloat sp = gdn_softplus_bf16(apd, prefill);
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

static inline float4 gdn_tg_ld4(vec<bfloat, 4> v) {
    return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}

static inline float gdn_dot4(float4 a, float4 b) {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)));
}

static inline uint gdn_channel_base(uint kind, uint hk, uint hv) {
    if (kind == 0u) return hk * kGdnDK;
    if (kind == 1u) return kGdnHK * kGdnDK + hk * kGdnDK;
    return 2u * kGdnHK * kGdnDK + hv * kGdnDV;
}

template <typename Ptr>
static inline Ptr gdn_pick4(uint idx, Ptr p0, Ptr p1, Ptr p2, Ptr p3) {
    return (idx == 0u) ? p0 : ((idx == 1u) ? p1 : ((idx == 2u) ? p2 : p3));
}

// Compute 4 channels of depthwise K=4 conv1d + SiLU at step `t` for a lane, accumulating L2 sum.
// Uses 64-bit aligned vec<bfloat,4> loads while preserving exact scalar FP32/BF16 arithmetic order (0-ULP).
static inline bfloat gdn_conv4_silu_lane(
    const device bfloat* conv_state_row, const device bfloat* proj_row,
    const device bfloat* conv_w, size_t p_stride, uint channel_base, uint t, uint lane,
    thread bfloat* activated
) {
    const uint ch4 = channel_base + lane * 4u;
    const vec<bfloat, 4> x0 = (t < 3u)
        ? *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_row + size_t(t) * size_t(kGdnC) + ch4)
        : *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(t - 3u) * p_stride + ch4);
    const vec<bfloat, 4> x1 = (t + 1u < 3u)
        ? *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_row + size_t(t + 1u) * size_t(kGdnC) + ch4)
        : *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(t - 2u) * p_stride + ch4);
    const vec<bfloat, 4> x2 = (t + 2u < 3u)
        ? *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_row + size_t(t + 2u) * size_t(kGdnC) + ch4)
        : *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(t - 1u) * p_stride + ch4);
    const vec<bfloat, 4> x3 = *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(t) * p_stride + ch4);

    bfloat l2acc = bfloat(0.0f);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const vec<bfloat, 4> w = *reinterpret_cast<const device vec<bfloat, 4>*>(conv_w + (ch4 + i) * 4u);
        float acc = 0.0f;
        acc += float(x0[i]) * float(w.x);
        acc += float(x1[i]) * float(w.y);
        acc += float(x2[i]) * float(w.z);
        acc += float(x3[i]) * float(w.w);
        const bfloat act = q4_silu_bf16(bfloat(acc));
        activated[i] = act;
        l2acc = bfloat(float(l2acc) + float(bfloat(float(act) * float(act))));
    }
    return l2acc;
}

// 1-centered RMSNorm * FP32 sigmoid(z) (or SiLU when use_silu) for one 128-dim value head.
template <typename YPtr>
static inline void gdn_norm_gate_lane(
    YPtr y_ptr, const device bfloat* z_ptr, const device bfloat* norm_w,
    device bfloat* out_ptr, uint lane, float norm_eps, bool use_silu
) {
    float xs[4];
    float sumsq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        xs[i] = float(y_ptr[i]);
        sumsq += xs[i] * xs[i];
    }
    const float inv = precise::rsqrt(simd_sum(sumsq) / float(kGdnDV) + norm_eps);
    const vec<bfloat, 4> nw = *reinterpret_cast<const device vec<bfloat, 4>*>(norm_w + lane * 4u);
    const vec<bfloat, 4> zv4 = *reinterpret_cast<const device vec<bfloat, 4>*>(z_ptr);
    vec<bfloat, 4> ov;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const bfloat normed = bfloat(float(nw[i]) * float(bfloat(xs[i] * inv)));
        const float zv = float(zv4[i]);
        const float sig = gdn_sigmoid_f32(zv);
        ov[i] = bfloat(float(normed) * (use_silu ? (zv * sig) : sig));
    }
    *reinterpret_cast<device vec<bfloat, 4>*>(out_ptr) = ov;
}

// ============================================================================
// 1 & 2. Unified Batched Decode (S=1) & Verify (S=1..8) Core (sg=16, 512 threads)
// ============================================================================

static inline short4 gdn_quantize_row_i16(float4 s, thread float& sc_out) {
    const float4 as = abs(s);
    const float2 m2 = max(as.xy, as.zw);
    const float row_max = simd_max(max(m2.x, m2.y));
    const bool nz = (row_max > 1e-30f);
    sc_out = nz ? (row_max * (1.0f / 32767.0f)) : 0.0f;
    const float inv_sc = nz ? fast::divide(32767.0f, row_max) : 0.0f;
    return short4(clamp(rint(s * inv_sc), -32767.0f, 32767.0f));
}

// Single FP32 GDN recurrence step preserving exact 0-ULP arithmetic order.
static inline void gdn_step_f32(
    thread float4& s, float gt, float bt, float4 kv, float4 qv,
    float v_val, threadgroup bfloat* ty_dst, uint lane
) {
    s *= gt;
    const float delta = (v_val - simd_sum(gdn_dot4(s, kv))) * bt;
    s = fma(kv, delta, s);
    const float out_v = simd_sum(gdn_dot4(s, qv));
    if (lane == 0u) *ty_dst = bfloat(out_v);
}

// Unified logical sequence loader across [conv_snap(3), replay_proj(k_rep), proj_row(S)].
static inline vec<bfloat, 4> gdn_replay_seq_ld4(
    const device bfloat* conv_snap, const device bfloat* replay_proj, const device bfloat* proj_row,
    size_t p_stride, uint k_rep, uint ch4, uint idx
) {
    if (idx < 3u) {
        return *reinterpret_cast<const device vec<bfloat, 4>*>(conv_snap + size_t(idx) * size_t(kGdnC) + ch4);
    }
    if (idx < 3u + k_rep) {
        return *reinterpret_cast<const device vec<bfloat, 4>*>(replay_proj + size_t(idx - 3u) * size_t(kGdnCompactProjDim) + ch4);
    }
    return *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(idx - 3u - k_rep) * p_stride + ch4);
}

// Depthwise K=4 conv1d + SiLU at logical step `step_idx` across [conv_snap, replay_proj, proj_row] (0-ULP).
static inline bfloat gdn_replay_conv4_silu_lane(
    const device bfloat* conv_snap, const device bfloat* replay_proj, const device bfloat* proj_row,
    const device bfloat* conv_w, size_t p_stride, uint k_rep, uint channel_base, uint step_idx, uint lane,
    thread bfloat* activated
) {
    const uint ch4 = channel_base + lane * 4u;
    const vec<bfloat, 4> x0 = gdn_replay_seq_ld4(conv_snap, replay_proj, proj_row, p_stride, k_rep, ch4, step_idx);
    const vec<bfloat, 4> x1 = gdn_replay_seq_ld4(conv_snap, replay_proj, proj_row, p_stride, k_rep, ch4, step_idx + 1u);
    const vec<bfloat, 4> x2 = gdn_replay_seq_ld4(conv_snap, replay_proj, proj_row, p_stride, k_rep, ch4, step_idx + 2u);
    const vec<bfloat, 4> x3 = gdn_replay_seq_ld4(conv_snap, replay_proj, proj_row, p_stride, k_rep, ch4, step_idx + 3u);

    bfloat l2acc = bfloat(0.0f);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const vec<bfloat, 4> w = *reinterpret_cast<const device vec<bfloat, 4>*>(conv_w + (ch4 + i) * 4u);
        float acc = 0.0f;
        acc += float(x0[i]) * float(w.x);
        acc += float(x1[i]) * float(w.y);
        acc += float(x2[i]) * float(w.z);
        acc += float(x3[i]) * float(w.w);
        const bfloat act = q4_silu_bf16(bfloat(acc));
        activated[i] = act;
        l2acc = bfloat(float(l2acc) + float(bfloat(float(act) * float(act))));
    }
    return l2acc;
}

template <bool SINGLE_STEP, bool WRITE_WINDOW, bool SSM_INT16, bool SAVE_COMPACT_PROJ, uint MAX_S_HINT>
static inline void gdn_recurrent_step_impl(
    const device bfloat*      proj_row,
    const device bfloat*      conv_state_row,
    const device bfloat*      conv_w,
    const device bfloat*      A_log,
    const device bfloat*      dt_bias,
    const device float*       state_in_row,
    const device bfloat*      norm_w,
    device bfloat*            conv_out_row,
    device bfloat*            window_row,
    device float*             state_out_row,
    device bfloat*            out_row,
    device bfloat*            saved_proj_row,
    constant GdnVerifyParams& p,
    threadgroup bfloat*       tq,
    threadgroup bfloat*       tk,
    threadgroup bfloat*       tv,
    threadgroup bfloat*       ty,
    threadgroup float*        tg_g,
    threadgroup bfloat*       tg_beta,
    uint hv, uint lane, uint sg
) {
    const uint S = SINGLE_STEP ? 1u : p.steps;
    const uint hk = hv / kGdnHvPerHk;
    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const float l2_eps_f = (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f;
    const bool do_write_win = WRITE_WINDOW && ((p.flags & GDN_FLAG_WRITE_CONV_WINDOW) != 0u);

    const size_t sg_state_base =
        (size_t(hv) * size_t(kGdnDV) + size_t(sg * 8u)) * size_t(kGdnDK) + size_t(lane * 4u);
    const size_t sg_sc_base = size_t(hv) * size_t(kGdnDV) + size_t(sg * 8u);

    const device float* i_state_sg = state_in_row + sg_state_base;
    device float*       o_state_sg = state_out_row + sg_state_base;
    const device short* i_q_sg     = reinterpret_cast<const device short*>(state_in_row) + sg_state_base;
    device short*       o_q_sg     = reinterpret_cast<device short*>(state_out_row) + sg_state_base;
    const device float* i_sc_sg    = reinterpret_cast<const device float*>(
        reinterpret_cast<const device short*>(state_in_row) + kGdnSsmInt16QElems) + sg_sc_base;
    device float*       o_sc_sg    = reinterpret_cast<device float*>(
        reinterpret_cast<device short*>(state_out_row) + kGdnSsmInt16QElems) + sg_sc_base;

    float4 s_cur = float4(0.0f), s_nxt = float4(0.0f);
    short4 q_cur = short4(0),    q_nxt = short4(0);
    float  sc_lane = 0.0f;
    if (SSM_INT16) {
        q_cur = *reinterpret_cast<const device short4*>(i_q_sg);
        q_nxt = *reinterpret_cast<const device short4*>(i_q_sg + size_t(kGdnDK));
        if (lane < 8u) sc_lane = i_sc_sg[lane];
    } else {
        s_cur = *reinterpret_cast<const device float4*>(i_state_sg);
        s_nxt = *reinterpret_cast<const device float4*>(i_state_sg + size_t(kGdnDK));
    }

    // Stage 1: conv1d + SiLU + L2 Q/K + conv_out (+ optional window / compact saved_proj) + g/beta
    // For MAX_S_HINT <= 4u (3*S <= 12 < 16), each simdgroup handles at most 1 conv task and sg=12..14
    // copy up to 3 compact rollback projections in parallel.
    if (MAX_S_HINT <= 4u) {
        if (sg < 3u * S) {
            const uint t = SINGLE_STEP ? 0u : (sg / 3u);
            const uint kind = SINGLE_STEP ? sg : (sg % 3u);
            const bool is_q = (kind == 0u), is_k = (kind == 1u);
            const uint channel_base = gdn_channel_base(kind, hk, hv);
            const bool write_conv = !(is_q || is_k) || ((hv % kGdnHvPerHk) == 0u);
            const uint ch4 = channel_base + lane * 4u;

            bfloat activated[4];
            const bfloat l2acc = gdn_conv4_silu_lane(conv_state_row, proj_row, conv_w, p_stride, channel_base, t, lane, activated);

            if (write_conv) {
                if (do_write_win) {
                    *reinterpret_cast<device vec<bfloat, 4>*>(window_row + size_t(3u + t) * size_t(kGdnC) + ch4) =
                        *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(t) * p_stride + ch4);
                }
                if (t == 0u) {
                    #pragma unroll
                    for (uint row = 0u; row < 3u; ++row) {
                        if (do_write_win) {
                            *reinterpret_cast<device vec<bfloat, 4>*>(window_row + size_t(row) * size_t(kGdnC) + ch4) =
                                *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_row + size_t(row) * size_t(kGdnC) + ch4);
                        }
                        const uint src = S + row;
                        const vec<bfloat, 4> cv = (src < 3u)
                            ? *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_row + size_t(src) * size_t(kGdnC) + ch4)
                            : *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(src - 3u) * p_stride + ch4);
                        *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_row + size_t(row) * size_t(kGdnC) + ch4) = cv;
                    }
                }
            }

            if (is_q || is_k) {
                const float tv_sum = gdn_l2_row_sum_bf16(l2acc);
                const bfloat inv = bfloat(precise::rsqrt(float(bfloat(float(bfloat(tv_sum)) + float(bfloat(l2_eps_f))))));
                vec<bfloat, 4> out4;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const bfloat l2 = bfloat(float(activated[i]) * float(inv));
                    out4[i] = is_q ? bfloat(float(l2) * float(bfloat(p.q_scale))) : l2;
                }
                if (is_q) *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tq + t * kGdnDK + lane * 4u) = out4;
                else      *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u) = out4;
            } else {
                vec<bfloat, 4> v4(activated[0], activated[1], activated[2], activated[3]);
                *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tv + t * kGdnDV + lane * 4u) = v4;
            }
        }
        if (SINGLE_STEP) {
            if (sg == 3u && lane == 0u) {
                tg_beta[0] = q4_sigmoid_bf16(proj_row[kGdnBOff + hv]);
                tg_g[0] = gdn_compute_g(proj_row[kGdnAOff + hv], dt_bias[hv], gdn_load_a_log(A_log, hv, p.flags));
            }
        } else if (sg == (kGdnSimdgroups - 1u) && lane < S) {
            const uint t = lane;
            tg_beta[t] = q4_sigmoid_bf16(proj_row[size_t(t) * p_stride + kGdnBOff + hv]);
            tg_g[t] = gdn_compute_g(proj_row[size_t(t) * p_stride + kGdnAOff + hv], dt_bias[hv], gdn_load_a_log(A_log, hv, p.flags));
        } else if (SAVE_COMPACT_PROJ && ((p.flags & GDN_FLAG_SKIP_SAVED_PROJ) == 0u) && S > 1u
                   && sg >= 12u && sg < 12u + (S - 1u)) {
            const uint t = sg - 12u;
            const uint qkv_u4_off = hv * 32u + lane;
            const device uint4* src_qkv = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride);
            device uint4*       dst_row = reinterpret_cast<device uint4*>(saved_proj_row + size_t(t) * size_t(kGdnCompactProjDim));
            dst_row[qkv_u4_off] = src_qkv[qkv_u4_off];
            if (hv == 0u && lane < 8u) {
                const device uint4* src_ba = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride + size_t(kGdnBOff));
                dst_row[1024u + lane] = src_ba[lane];
            }
        }
    } else {
        for (uint task = sg; task < 3u * S; task += kGdnSimdgroups) {
            const uint t = task / 3u;
            const uint kind = task % 3u;
            const bool is_q = (kind == 0u), is_k = (kind == 1u);
            const uint channel_base = gdn_channel_base(kind, hk, hv);
            const bool write_conv = !(is_q || is_k) || ((hv % kGdnHvPerHk) == 0u);
            const uint ch4 = channel_base + lane * 4u;

            bfloat activated[4];
            const bfloat l2acc = gdn_conv4_silu_lane(conv_state_row, proj_row, conv_w, p_stride, channel_base, t, lane, activated);

            if (write_conv) {
                if (do_write_win) {
                    *reinterpret_cast<device vec<bfloat, 4>*>(window_row + size_t(3u + t) * size_t(kGdnC) + ch4) =
                        *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(t) * p_stride + ch4);
                }
                if (t == 0u) {
                    #pragma unroll
                    for (uint row = 0u; row < 3u; ++row) {
                        if (do_write_win) {
                            *reinterpret_cast<device vec<bfloat, 4>*>(window_row + size_t(row) * size_t(kGdnC) + ch4) =
                                *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_row + size_t(row) * size_t(kGdnC) + ch4);
                        }
                        const uint src = S + row;
                        const vec<bfloat, 4> cv = (src < 3u)
                            ? *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_row + size_t(src) * size_t(kGdnC) + ch4)
                            : *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + size_t(src - 3u) * p_stride + ch4);
                        *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_row + size_t(row) * size_t(kGdnC) + ch4) = cv;
                    }
                }
            }

            if (is_q || is_k) {
                const float tv_sum = gdn_l2_row_sum_bf16(l2acc);
                const bfloat inv = bfloat(precise::rsqrt(float(bfloat(float(bfloat(tv_sum)) + float(bfloat(l2_eps_f))))));
                vec<bfloat, 4> out4;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const bfloat l2 = bfloat(float(activated[i]) * float(inv));
                    out4[i] = is_q ? bfloat(float(l2) * float(bfloat(p.q_scale))) : l2;
                }
                if (is_q) *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tq + t * kGdnDK + lane * 4u) = out4;
                else      *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u) = out4;
            } else {
                vec<bfloat, 4> v4(activated[0], activated[1], activated[2], activated[3]);
                *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tv + t * kGdnDV + lane * 4u) = v4;
            }
        }
        if (sg == (kGdnSimdgroups - 1u) && lane < S) {
            const uint t = lane;
            tg_beta[t] = q4_sigmoid_bf16(proj_row[size_t(t) * p_stride + kGdnBOff + hv]);
            tg_g[t] = gdn_compute_g(proj_row[size_t(t) * p_stride + kGdnAOff + hv], dt_bias[hv], gdn_load_a_log(A_log, hv, p.flags));
        }
        if (SAVE_COMPACT_PROJ && ((p.flags & GDN_FLAG_SKIP_SAVED_PROJ) == 0u) && S > 1u && sg == 14u) {
            const uint save_steps = S - 1u;
            const uint qkv_u4_off = hv * 32u + lane; // 32 heads * 32 lanes = 1024 uint4s = 8192 BF16
            for (uint t = 0u; t < save_steps; ++t) {
                const device uint4* src_qkv = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride);
                device uint4*       dst_row = reinterpret_cast<device uint4*>(saved_proj_row + size_t(t) * size_t(kGdnCompactProjDim));
                dst_row[qkv_u4_off] = src_qkv[qkv_u4_off];
                if (hv == 0u && lane < 8u) {
                    const device uint4* src_ba = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride + size_t(kGdnBOff));
                    dst_row[1024u + lane] = src_ba[lane];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: FP32 recurrence in registers (optional Scaled-INT16 256B/row coalesced DRAM I/O)
    if (SINGLE_STEP) {
        const float g0 = tg_g[0], b0 = float(tg_beta[0]);
        const float4 k0 = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk + lane * 4u));
        const float4 q0 = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tq + lane * 4u));
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            float4 s;
            if (SSM_INT16) {
                s = float4(q_cur) * simd_shuffle(sc_lane, ushort(r));
                q_cur = q_nxt;
                if (r + 2u < 8u) q_nxt = *reinterpret_cast<const device short4*>(i_q_sg + size_t(r + 2u) * size_t(kGdnDK));
            } else {
                s = s_cur;
                s_cur = s_nxt;
                if (r + 2u < 8u) s_nxt = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 2u) * size_t(kGdnDK));
            }
            const uint dv = sg * 8u + r;
            gdn_step_f32(s, g0, b0, k0, q0, float(tv[dv]), &ty[dv], lane);
            if (SSM_INT16) {
                float sc_out;
                *reinterpret_cast<device short4*>(o_q_sg + size_t(r) * size_t(kGdnDK)) = gdn_quantize_row_i16(s, sc_out);
                if (lane == r) sc_lane = sc_out;
            } else {
                *reinterpret_cast<device float4*>(o_state_sg + size_t(r) * size_t(kGdnDK)) = s;
            }
        }
    } else if (MAX_S_HINT == 2u) {
        const float g0 = tg_g[0], b0 = float(tg_beta[0]);
        const float4 k0 = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk + lane * 4u));
        const float4 q0 = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tq + lane * 4u));
        const float g1 = (S > 1u) ? tg_g[1] : 0.0f;
        const float b1 = (S > 1u) ? float(tg_beta[1]) : 0.0f;
        const float4 k1 = (S > 1u) ? gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk + kGdnDK + lane * 4u)) : float4(0.0f);
        const float4 q1 = (S > 1u) ? gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tq + kGdnDK + lane * 4u)) : float4(0.0f);
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            float4 s;
            if (SSM_INT16) {
                s = float4(q_cur) * simd_shuffle(sc_lane, ushort(r));
                q_cur = q_nxt;
                if (r + 2u < 8u) q_nxt = *reinterpret_cast<const device short4*>(i_q_sg + size_t(r + 2u) * size_t(kGdnDK));
            } else {
                s = s_cur;
                s_cur = s_nxt;
                if (r + 2u < 8u) s_nxt = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 2u) * size_t(kGdnDK));
            }
            const uint dv = sg * 8u + r;
            gdn_step_f32(s, g0, b0, k0, q0, float(tv[dv]), &ty[dv], lane);
            if (S > 1u) gdn_step_f32(s, g1, b1, k1, q1, float(tv[kGdnDV + dv]), &ty[kGdnDV + dv], lane);
            if (SSM_INT16) {
                float sc_out;
                *reinterpret_cast<device short4*>(o_q_sg + size_t(r) * size_t(kGdnDK)) = gdn_quantize_row_i16(s, sc_out);
                if (lane == r) sc_lane = sc_out;
            } else {
                *reinterpret_cast<device float4*>(o_state_sg + size_t(r) * size_t(kGdnDK)) = s;
            }
        }
    } else if (MAX_S_HINT == 4u) {
        // Pack all 4 steps' (k, q) in ushort4 (16 regs total = same footprint as s2's float4 hoist)
        // to preserve 1024-thread occupancy on Apple7 while eliminating all 8x redundant TG loads.
        const float g0 = tg_g[0], b0 = float(tg_beta[0]);
        const ushort4 k0 = *reinterpret_cast<const threadgroup ushort4*>(tk + lane * 4u);
        const ushort4 q0 = *reinterpret_cast<const threadgroup ushort4*>(tq + lane * 4u);
        const float g1 = (S > 1u) ? tg_g[1] : 0.0f, b1 = (S > 1u) ? float(tg_beta[1]) : 0.0f;
        const ushort4 k1 = (S > 1u) ? *reinterpret_cast<const threadgroup ushort4*>(tk + kGdnDK + lane * 4u) : ushort4(0);
        const ushort4 q1 = (S > 1u) ? *reinterpret_cast<const threadgroup ushort4*>(tq + kGdnDK + lane * 4u) : ushort4(0);
        const float g2 = (S > 2u) ? tg_g[2] : 0.0f, b2 = (S > 2u) ? float(tg_beta[2]) : 0.0f;
        const ushort4 k2 = (S > 2u) ? *reinterpret_cast<const threadgroup ushort4*>(tk + 2u * kGdnDK + lane * 4u) : ushort4(0);
        const ushort4 q2 = (S > 2u) ? *reinterpret_cast<const threadgroup ushort4*>(tq + 2u * kGdnDK + lane * 4u) : ushort4(0);
        const float g3 = (S > 3u) ? tg_g[3] : 0.0f, b3 = (S > 3u) ? float(tg_beta[3]) : 0.0f;
        const ushort4 k3 = (S > 3u) ? *reinterpret_cast<const threadgroup ushort4*>(tk + 3u * kGdnDK + lane * 4u) : ushort4(0);
        const ushort4 q3 = (S > 3u) ? *reinterpret_cast<const threadgroup ushort4*>(tq + 3u * kGdnDK + lane * 4u) : ushort4(0);
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            float4 s;
            if (SSM_INT16) {
                s = float4(q_cur) * simd_shuffle(sc_lane, ushort(r));
                q_cur = q_nxt;
                if (r + 2u < 8u) q_nxt = *reinterpret_cast<const device short4*>(i_q_sg + size_t(r + 2u) * size_t(kGdnDK));
            } else {
                s = s_cur;
                s_cur = s_nxt;
                if (r + 2u < 8u) s_nxt = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 2u) * size_t(kGdnDK));
            }
            const uint dv = sg * 8u + r;
            gdn_step_f32(s, g0, b0, q4_u16x4_to_f4(k0), q4_u16x4_to_f4(q0), float(tv[dv]), &ty[dv], lane);
            if (S > 1u) gdn_step_f32(s, g1, b1, q4_u16x4_to_f4(k1), q4_u16x4_to_f4(q1), float(tv[kGdnDV + dv]), &ty[kGdnDV + dv], lane);
            if (S > 2u) gdn_step_f32(s, g2, b2, q4_u16x4_to_f4(k2), q4_u16x4_to_f4(q2), float(tv[2u * kGdnDV + dv]), &ty[2u * kGdnDV + dv], lane);
            if (S > 3u) gdn_step_f32(s, g3, b3, q4_u16x4_to_f4(k3), q4_u16x4_to_f4(q3), float(tv[3u * kGdnDV + dv]), &ty[3u * kGdnDV + dv], lane);
            if (SSM_INT16) {
                float sc_out;
                *reinterpret_cast<device short4*>(o_q_sg + size_t(r) * size_t(kGdnDK)) = gdn_quantize_row_i16(s, sc_out);
                if (lane == r) sc_lane = sc_out;
            } else {
                *reinterpret_cast<device float4*>(o_state_sg + size_t(r) * size_t(kGdnDK)) = s;
            }
        }
    } else {
        for (uint r = 0u; r < 8u; ++r) {
            float4 s;
            if (SSM_INT16) {
                s = float4(q_cur) * simd_shuffle(sc_lane, ushort(r));
                q_cur = q_nxt;
                if (r + 2u < 8u) q_nxt = *reinterpret_cast<const device short4*>(i_q_sg + size_t(r + 2u) * size_t(kGdnDK));
            } else {
                s = s_cur;
                s_cur = s_nxt;
                if (r + 2u < 8u) s_nxt = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 2u) * size_t(kGdnDK));
            }
            const uint dv = sg * 8u + r;
            for (uint t = 0u; t < S; ++t) {
                const float gt = tg_g[t], bt = float(tg_beta[t]);
                const float4 kv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u));
                const float4 qv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tq + t * kGdnDK + lane * 4u));
                gdn_step_f32(s, gt, bt, kv, qv, float(tv[t * kGdnDV + dv]), &ty[t * kGdnDV + dv], lane);
            }
            if (SSM_INT16) {
                float sc_out;
                *reinterpret_cast<device short4*>(o_q_sg + size_t(r) * size_t(kGdnDK)) = gdn_quantize_row_i16(s, sc_out);
                if (lane == r) sc_lane = sc_out;
            } else {
                *reinterpret_cast<device float4*>(o_state_sg + size_t(r) * size_t(kGdnDK)) = s;
            }
        }
    }
    if (SSM_INT16 && lane < 8u) o_sc_sg[lane] = sc_lane;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: 1-centered RMSNorm * FP32 sigmoid(z) (or SiLU)
    if (sg < S) {
        const uint t = SINGLE_STEP ? 0u : sg;
        const size_t base = (size_t(t) * size_t(kGdnHV) + size_t(hv)) * size_t(kGdnDV) + size_t(lane) * 4u;
        const size_t z_base = size_t(t) * p_stride + size_t(kGdnZOff) + size_t(hv) * size_t(kGdnDV) + size_t(lane) * 4u;
        gdn_norm_gate_lane(ty + t * kGdnDV + lane * 4u, proj_row + z_base, norm_w, out_row + base,
                           lane, p.norm_eps, (p.flags & GDN_FLAG_SILU_GATE) != 0u);
    }
}

template <bool SSM_INT16>
kernel void gdn_batch_decode_step_t(
    const device bfloat* proj [[buffer(0)]], const device bfloat* conv_state [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]], const device bfloat* A_log [[buffer(3)]],
    const device bfloat* dt_bias [[buffer(4)]], const device float* state_in [[buffer(5)]],
    const device bfloat* norm_w [[buffer(6)]], device bfloat* conv_out [[buffer(7)]],
    device float* state_out [[buffer(8)]], device bfloat* out [[buffer(9)]],
    constant GdnVerifyParams& p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint B = (p.batch != 0u) ? p.batch : 1u;
    const uint batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV;
    if (batch_row >= B) return;

    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const size_t ssm_f32_stride = SSM_INT16
        ? (kGdnSsmInt16Bytes / sizeof(float))
        : (size_t(kGdnHV) * size_t(kGdnDV) * size_t(kGdnDK));
    alignas(16) threadgroup bfloat tq[kGdnDK], tk[kGdnDK];
    threadgroup bfloat tv[kGdnDV], ty[kGdnDV], tg_beta[1];
    threadgroup float tg_g[1];
    gdn_recurrent_step_impl<true, false, SSM_INT16, false, 1u>(
        proj + size_t(batch_row) * p_stride,
        conv_state + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC),
        conv_w, A_log, dt_bias,
        state_in + size_t(batch_row) * ssm_f32_stride,
        norm_w,
        conv_out + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC), nullptr,
        state_out + size_t(batch_row) * ssm_f32_stride,
        out + size_t(batch_row) * size_t(kGdnZDim), nullptr,
        p, tq, tk, tv, ty, tg_g, tg_beta, hv, lane, sg);
}

#define GDN_DECODE_STEP(NAME, I16) \
    template [[host_name(#NAME)]] kernel void gdn_batch_decode_step_t<I16>( \
        const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*, \
        const device bfloat*, const device float*, const device bfloat*, device bfloat*, \
        device float*, device bfloat*, constant GdnVerifyParams&, uint, uint, uint3);
GDN_DECODE_STEP(qwen4_gdn_batch_decode_step, false)
GDN_DECODE_STEP(qwen4_gdn_batch_decode_step_i16, true)
#undef GDN_DECODE_STEP

template <bool SSM_INT16>
kernel void gdn_batch_decode_step_multi_t(
    const device bfloat* proj [[buffer(0)]], const device bfloat* conv_w [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]], const device bfloat* dt_bias [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]], device bfloat* out [[buffer(5)]],
    const device bfloat* conv_in0 [[buffer(6)]], const device bfloat* conv_in1 [[buffer(7)]],
    const device bfloat* conv_in2 [[buffer(8)]], const device bfloat* conv_in3 [[buffer(9)]],
    device bfloat* conv_out0 [[buffer(10)]], device bfloat* conv_out1 [[buffer(11)]],
    device bfloat* conv_out2 [[buffer(12)]], device bfloat* conv_out3 [[buffer(13)]],
    device float* ssm0 [[buffer(14)]], device float* ssm1 [[buffer(15)]],
    device float* ssm2 [[buffer(16)]], device float* ssm3 [[buffer(17)]],
    constant GdnVerifyParams& p [[buffer(18)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint B = (p.batch != 0u) ? p.batch : 1u;
    const uint batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV;
    if (batch_row >= B || batch_row >= 4u) return;

    const device bfloat* c_in  = gdn_pick4(batch_row, conv_in0, conv_in1, conv_in2, conv_in3);
    device bfloat*       c_out = gdn_pick4(batch_row, conv_out0, conv_out1, conv_out2, conv_out3);
    device float*        ssm   = gdn_pick4(batch_row, ssm0, ssm1, ssm2, ssm3);
    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    alignas(16) threadgroup bfloat tq[kGdnDK], tk[kGdnDK];
    threadgroup bfloat tv[kGdnDV], ty[kGdnDV], tg_beta[1];
    threadgroup float tg_g[1];
    gdn_recurrent_step_impl<true, false, SSM_INT16, false, 1u>(
        proj + size_t(batch_row) * p_stride, c_in, conv_w, A_log, dt_bias, ssm, norm_w,
        c_out, nullptr, ssm, out + size_t(batch_row) * size_t(kGdnZDim), nullptr,
        p, tq, tk, tv, ty, tg_g, tg_beta, hv, lane, sg);
}

#define GDN_DECODE_MULTI(NAME, I16) \
    template [[host_name(#NAME)]] kernel void gdn_batch_decode_step_multi_t<I16>( \
        const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*, \
        const device bfloat*, device bfloat*, \
        const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*, \
        device bfloat*, device bfloat*, device bfloat*, device bfloat*, \
        device float*, device float*, device float*, device float*, \
        constant GdnVerifyParams&, uint, uint, uint3);
GDN_DECODE_MULTI(qwen4_gdn_batch_decode_step_multi, false)
GDN_DECODE_MULTI(qwen4_gdn_batch_decode_step_multi_i16, true)
#undef GDN_DECODE_MULTI

template <bool SSM_INT16>
kernel void gdn_batch_verify_step_t(
    const device bfloat* proj [[buffer(0)]], const device bfloat* conv_state [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]], const device bfloat* A_log [[buffer(3)]],
    const device bfloat* dt_bias [[buffer(4)]], const device float* state_in [[buffer(5)]],
    const device bfloat* norm_w [[buffer(6)]], device bfloat* conv_out [[buffer(7)]],
    device bfloat* window [[buffer(8)]], device float* state_out [[buffer(9)]],
    device bfloat* out [[buffer(10)]], constant GdnVerifyParams& p [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint B = (p.batch != 0u) ? p.batch : 1u;
    const uint batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV, S = p.steps;
    if (batch_row >= B || S == 0u || S > kGdnMaxVerifySteps) return;

    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const size_t ssm_f32_stride = SSM_INT16
        ? (kGdnSsmInt16Bytes / sizeof(float))
        : (size_t(kGdnHV) * size_t(kGdnDV) * size_t(kGdnDK));
    alignas(16) threadgroup bfloat tq[kGdnMaxVerifySteps * kGdnDK], tk[kGdnMaxVerifySteps * kGdnDK];
    threadgroup bfloat tv[kGdnMaxVerifySteps * kGdnDV], ty[kGdnMaxVerifySteps * kGdnDV], tg_beta[kGdnMaxVerifySteps];
    threadgroup float tg_g[kGdnMaxVerifySteps];
    gdn_recurrent_step_impl<false, true, SSM_INT16, false, 8u>(
        proj + size_t(batch_row) * size_t(S) * p_stride,
        conv_state + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC),
        conv_w, A_log, dt_bias,
        state_in + size_t(batch_row) * ssm_f32_stride,
        norm_w,
        conv_out + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC),
        window + size_t(batch_row) * size_t(kGdnConvKeep + S) * size_t(kGdnC),
        state_out + size_t(batch_row) * ssm_f32_stride,
        out + size_t(batch_row) * size_t(S) * size_t(kGdnZDim), nullptr,
        p, tq, tk, tv, ty, tg_g, tg_beta, hv, lane, sg);
}

#define GDN_VERIFY_STEP(NAME, I16) \
    template [[host_name(#NAME)]] kernel void gdn_batch_verify_step_t<I16>( \
        const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*, \
        const device bfloat*, const device float*, const device bfloat*, device bfloat*, \
        device bfloat*, device float*, device bfloat*, constant GdnVerifyParams&, uint, uint, uint3);
GDN_VERIFY_STEP(qwen4_gdn_batch_verify_step, false)
GDN_VERIFY_STEP(qwen4_gdn_batch_verify_step_i16, true)
#undef GDN_VERIFY_STEP

template <uint MAX_S, bool SSM_INT16>
kernel void gdn_batch_verify_step_multi(
    const device bfloat* proj [[buffer(0)]], const device bfloat* conv_w [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]], const device bfloat* dt_bias [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]], device bfloat* out [[buffer(5)]],
    const device bfloat* conv_in0 [[buffer(6)]], const device bfloat* conv_in1 [[buffer(7)]],
    const device bfloat* conv_in2 [[buffer(8)]], const device bfloat* conv_in3 [[buffer(9)]],
    const device float* ssm_in0 [[buffer(10)]], const device float* ssm_in1 [[buffer(11)]],
    const device float* ssm_in2 [[buffer(12)]], const device float* ssm_in3 [[buffer(13)]],
    device bfloat* conv_out0 [[buffer(14)]], device bfloat* conv_out1 [[buffer(15)]],
    device bfloat* conv_out2 [[buffer(16)]], device bfloat* conv_out3 [[buffer(17)]],
    device bfloat* win_out0 [[buffer(18)]], device bfloat* win_out1 [[buffer(19)]],
    device bfloat* win_out2 [[buffer(20)]], device bfloat* win_out3 [[buffer(21)]],
    device float* ssm_out0 [[buffer(22)]], device float* ssm_out1 [[buffer(23)]],
    device float* ssm_out2 [[buffer(24)]], device float* ssm_out3 [[buffer(25)]],
    device bfloat* saved0 [[buffer(26)]], device bfloat* saved1 [[buffer(27)]],
    device bfloat* saved2 [[buffer(28)]], device bfloat* saved3 [[buffer(29)]],
    constant GdnVerifyParams& p [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint B = (p.batch != 0u) ? p.batch : 1u;
    const uint batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV, S = p.steps;
    if (batch_row >= B || batch_row >= 4u || S == 0u || S > MAX_S) return;

    const device bfloat* c_in  = gdn_pick4(batch_row, conv_in0, conv_in1, conv_in2, conv_in3);
    const device float*  s_in  = gdn_pick4(batch_row, ssm_in0, ssm_in1, ssm_in2, ssm_in3);
    device bfloat*       c_out = gdn_pick4(batch_row, conv_out0, conv_out1, conv_out2, conv_out3);
    device bfloat*       w_out = gdn_pick4(batch_row, win_out0, win_out1, win_out2, win_out3);
    device float*        s_out = gdn_pick4(batch_row, ssm_out0, ssm_out1, ssm_out2, ssm_out3);
    device bfloat*       sv_p  = gdn_pick4(batch_row, saved0, saved1, saved2, saved3);

    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const device bfloat* proj_row = proj + size_t(batch_row) * size_t(S) * p_stride;

    alignas(16) threadgroup bfloat tq[MAX_S * kGdnDK], tk[MAX_S * kGdnDK];
    threadgroup bfloat tv[MAX_S * kGdnDV], ty[MAX_S * kGdnDV], tg_beta[MAX_S];
    threadgroup float tg_g[MAX_S];
    // Skip redundant win_out writes (WRITE_WINDOW=false); compact saved_proj [S-1, 8256] is written during Stage 1.
    gdn_recurrent_step_impl<false, false, SSM_INT16, true, MAX_S>(
        proj_row, c_in, conv_w, A_log, dt_bias, s_in, norm_w, c_out, w_out, s_out,
        out + size_t(batch_row) * size_t(S) * size_t(kGdnZDim), sv_p,
        p, tq, tk, tv, ty, tg_g, tg_beta, hv, lane, sg);
}

#define GDN_VERIFY_MULTI(NAME, MAX_S, I16) \
    template [[host_name(#NAME)]] kernel void gdn_batch_verify_step_multi<MAX_S, I16>( \
        const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*, \
        const device bfloat*, device bfloat*, \
        const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*, \
        const device float*, const device float*, const device float*, const device float*, \
        device bfloat*, device bfloat*, device bfloat*, device bfloat*, \
        device bfloat*, device bfloat*, device bfloat*, device bfloat*, \
        device float*, device float*, device float*, device float*, \
        device bfloat*, device bfloat*, device bfloat*, device bfloat*, \
        constant GdnVerifyParams&, uint, uint, uint3);
GDN_VERIFY_MULTI(qwen4_gdn_batch_verify_step_multi_s2, 2u, false)
GDN_VERIFY_MULTI(qwen4_gdn_batch_verify_step_multi_s4, 4u, false)
GDN_VERIFY_MULTI(qwen4_gdn_batch_verify_step_multi, 8u, false)
GDN_VERIFY_MULTI(qwen4_gdn_batch_verify_step_multi_s2_i16, 2u, true)
GDN_VERIFY_MULTI(qwen4_gdn_batch_verify_step_multi_s4_i16, 4u, true)
GDN_VERIFY_MULTI(qwen4_gdn_batch_verify_step_multi_i16, 8u, true)
#undef GDN_VERIFY_MULTI

// ============================================================================
// 2b. Fused Rollback-Replay-Prologue + Verify/Decode (`B=1..4`, `k_rep=0..8`, `S=1..8`)
// Reads ssm_in ONCE into registers, replays `k_rep` compact saved projections
// (optionally writing committed post-replay state when GDN_FLAG_WRITE_COMMIT_STATE),
// and immediately runs `S` verify/decode steps on the SAME register-resident `s`.
// ============================================================================

template <bool SSM_INT16>
kernel void gdn_batch_verify_step_replay_prologue_t(
    const device bfloat* proj [[buffer(0)]], const device bfloat* conv_w [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]], const device bfloat* dt_bias [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]], device bfloat* out [[buffer(5)]],
    const device bfloat* conv_in0 [[buffer(6)]], const device bfloat* conv_in1 [[buffer(7)]],
    const device bfloat* conv_in2 [[buffer(8)]], const device bfloat* conv_in3 [[buffer(9)]],
    const device float* ssm_in0 [[buffer(10)]], const device float* ssm_in1 [[buffer(11)]],
    const device float* ssm_in2 [[buffer(12)]], const device float* ssm_in3 [[buffer(13)]],
    device float* ssm_commit0 [[buffer(14)]], device float* ssm_commit1 [[buffer(15)]],
    device float* ssm_commit2 [[buffer(16)]], device float* ssm_commit3 [[buffer(17)]],
    device float* ssm_out0 [[buffer(18)]], device float* ssm_out1 [[buffer(19)]],
    device float* ssm_out2 [[buffer(20)]], device float* ssm_out3 [[buffer(21)]],
    const device bfloat* rproj0 [[buffer(22)]], const device bfloat* rproj1 [[buffer(23)]],
    const device bfloat* rproj2 [[buffer(24)]], const device bfloat* rproj3 [[buffer(25)]],
    device bfloat* conv_commit_all [[buffer(26)]],
    device bfloat* conv_out_all [[buffer(27)]],
    device bfloat* saved_proj_all [[buffer(28)]],
    constant uint4& replay_keeps [[buffer(29)]],
    constant GdnVerifyParams& p [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint B = (p.batch != 0u) ? p.batch : 1u;
    const uint batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV, S = p.steps;
    if (batch_row >= B || batch_row >= 4u || S == 0u || S > kGdnMaxVerifySteps) return;

    const uint k_rep = replay_keeps[batch_row];
    if (k_rep > kGdnMaxVerifySteps) return;

    const bool write_commit = ((p.flags & GDN_FLAG_WRITE_COMMIT_STATE) != 0u) && (k_rep > 0u);
    const uint hk = hv / kGdnHvPerHk;
    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const float l2_eps_f = (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f;

    const device bfloat* c_in       = gdn_pick4(batch_row, conv_in0, conv_in1, conv_in2, conv_in3);
    const device float*  s_in       = gdn_pick4(batch_row, ssm_in0, ssm_in1, ssm_in2, ssm_in3);
    device float*        s_commit   = gdn_pick4(batch_row, ssm_commit0, ssm_commit1, ssm_commit2, ssm_commit3);
    device float*        s_out      = gdn_pick4(batch_row, ssm_out0, ssm_out1, ssm_out2, ssm_out3);
    const device bfloat* r_proj     = gdn_pick4(batch_row, rproj0, rproj1, rproj2, rproj3);
    const device bfloat* proj_row   = proj + size_t(batch_row) * size_t(S) * p_stride;
    device bfloat*       out_row    = out + size_t(batch_row) * size_t(S) * size_t(kGdnZDim);
    device bfloat*       c_commit   = conv_commit_all + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC);
    device bfloat*       c_out      = conv_out_all + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC);
    device bfloat*       sv_p       = saved_proj_all + size_t(batch_row) * size_t(S > 1u ? (S - 1u) : 0u) * size_t(kGdnCompactProjDim);

    const size_t sg_state_base =
        (size_t(hv) * size_t(kGdnDV) + size_t(sg * 8u)) * size_t(kGdnDK) + size_t(lane * 4u);
    const size_t sg_sc_base = size_t(hv) * size_t(kGdnDV) + size_t(sg * 8u);

    const device float* i_state_sg  = s_in + sg_state_base;
    device float*       oc_state_sg = s_commit + sg_state_base;
    device float*       o_state_sg  = s_out + sg_state_base;
    const device short* i_q_sg      = reinterpret_cast<const device short*>(s_in) + sg_state_base;
    device short*       oc_q_sg     = reinterpret_cast<device short*>(s_commit) + sg_state_base;
    device short*       o_q_sg      = reinterpret_cast<device short*>(s_out) + sg_state_base;
    const device float* i_sc_sg     = reinterpret_cast<const device float*>(
        reinterpret_cast<const device short*>(s_in) + kGdnSsmInt16QElems) + sg_sc_base;
    device float*       oc_sc_sg    = reinterpret_cast<device float*>(
        reinterpret_cast<device short*>(s_commit) + kGdnSsmInt16QElems) + sg_sc_base;
    device float*       o_sc_sg     = reinterpret_cast<device float*>(
        reinterpret_cast<device short*>(s_out) + kGdnSsmInt16QElems) + sg_sc_base;

    float4 s_cur = float4(0.0f), s_nxt = float4(0.0f);
    short4 q_cur = short4(0),    q_nxt = short4(0);
    float  sc_in_lane = 0.0f;
    if (SSM_INT16) {
        q_cur = *reinterpret_cast<const device short4*>(i_q_sg);
        q_nxt = *reinterpret_cast<const device short4*>(i_q_sg + size_t(kGdnDK));
        if (lane < 8u) sc_in_lane = i_sc_sg[lane];
    } else {
        s_cur = *reinterpret_cast<const device float4*>(i_state_sg);
        s_nxt = *reinterpret_cast<const device float4*>(i_state_sg + size_t(kGdnDK));
    }

    alignas(16) threadgroup bfloat tk_rep[kGdnMaxVerifySteps * kGdnDK];
    threadgroup bfloat tv_rep[kGdnMaxVerifySteps * kGdnDV], tg_b_rep[kGdnMaxVerifySteps];
    threadgroup float  tg_g_rep[kGdnMaxVerifySteps];
    alignas(16) threadgroup bfloat tq[kGdnMaxVerifySteps * kGdnDK], tk[kGdnMaxVerifySteps * kGdnDK];
    threadgroup bfloat tv[kGdnMaxVerifySteps * kGdnDV], ty[kGdnMaxVerifySteps * kGdnDV], tg_beta[kGdnMaxVerifySteps];
    threadgroup float  tg_g[kGdnMaxVerifySteps];

    // Stage 1a: Replay conv1d + SiLU + L2 K + committed conv_commit_out + replay g/beta (uniform on k_rep)
    if (k_rep > 0u) {
        if (write_commit && sg == 0u && ((hv % kGdnHvPerHk) == 0u)) {
            const uint ch4 = hk * kGdnDK + lane * 4u;
            #pragma unroll
            for (uint row = 0u; row < 3u; ++row) {
                *reinterpret_cast<device vec<bfloat, 4>*>(c_commit + size_t(row) * size_t(kGdnC) + ch4) =
                    gdn_replay_seq_ld4(c_in, r_proj, proj_row, p_stride, k_rep, ch4, k_rep + row);
            }
        }
        for (uint task = sg; task < 2u * k_rep; task += kGdnSimdgroups) {
            const uint t = task >> 1u;
            const bool is_k = ((task & 1u) == 0u);
            const uint channel_base = gdn_channel_base(is_k ? 1u : 2u, hk, hv);
            const bool write_conv = (!is_k) || ((hv % kGdnHvPerHk) == 0u);
            const uint ch4 = channel_base + lane * 4u;

            bfloat activated[4];
            const bfloat l2acc = gdn_replay_conv4_silu_lane(
                c_in, r_proj, proj_row, conv_w, p_stride, k_rep, channel_base, t, lane, activated);

            if (write_commit && t == 0u && write_conv) {
                #pragma unroll
                for (uint row = 0u; row < 3u; ++row) {
                    *reinterpret_cast<device vec<bfloat, 4>*>(c_commit + size_t(row) * size_t(kGdnC) + ch4) =
                        gdn_replay_seq_ld4(c_in, r_proj, proj_row, p_stride, k_rep, ch4, k_rep + row);
                }
            }
            if (is_k) {
                const float tv_sum = gdn_l2_row_sum_bf16(l2acc);
                const bfloat inv = bfloat(precise::rsqrt(float(bfloat(float(bfloat(tv_sum)) + float(bfloat(l2_eps_f))))));
                vec<bfloat, 4> k4;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) k4[i] = bfloat(float(activated[i]) * float(inv));
                *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tk_rep + t * kGdnDK + lane * 4u) = k4;
            } else {
                *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tv_rep + t * kGdnDV + lane * 4u) =
                    vec<bfloat, 4>(activated[0], activated[1], activated[2], activated[3]);
            }
        }
        if (sg == (kGdnSimdgroups - 1u) && lane < k_rep) {
            const uint t = lane;
            tg_b_rep[t] = q4_sigmoid_bf16(r_proj[size_t(t) * size_t(kGdnCompactProjDim) + size_t(kGdnC) + hv]);
            tg_g_rep[t] = gdn_compute_g(
                r_proj[size_t(t) * size_t(kGdnCompactProjDim) + size_t(kGdnC + kGdnHV) + hv],
                dt_bias[hv], gdn_load_a_log(A_log, hv, p.flags));
        }
    }

    // Stage 1b: New verify/decode conv1d (bridging conv_snap -> replay_proj -> proj_row) + conv_out + saved_proj + g/beta
    for (uint task = sg; task < 3u * S; task += kGdnSimdgroups) {
        const uint t = task / 3u;
        const uint kind = task % 3u;
        const bool is_q = (kind == 0u), is_k = (kind == 1u);
        const uint channel_base = gdn_channel_base(kind, hk, hv);
        const bool write_conv = !(is_q || is_k) || ((hv % kGdnHvPerHk) == 0u);
        const uint ch4 = channel_base + lane * 4u;

        bfloat activated[4];
        const bfloat l2acc = gdn_replay_conv4_silu_lane(
            c_in, r_proj, proj_row, conv_w, p_stride, k_rep, channel_base, k_rep + t, lane, activated);

        if (write_conv && t == 0u) {
            #pragma unroll
            for (uint row = 0u; row < 3u; ++row) {
                *reinterpret_cast<device vec<bfloat, 4>*>(c_out + size_t(row) * size_t(kGdnC) + ch4) =
                    gdn_replay_seq_ld4(c_in, r_proj, proj_row, p_stride, k_rep, ch4, k_rep + S + row);
            }
        }
        if (is_q || is_k) {
            const float tv_sum = gdn_l2_row_sum_bf16(l2acc);
            const bfloat inv = bfloat(precise::rsqrt(float(bfloat(float(bfloat(tv_sum)) + float(bfloat(l2_eps_f))))));
            vec<bfloat, 4> out4;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const bfloat l2 = bfloat(float(activated[i]) * float(inv));
                out4[i] = is_q ? bfloat(float(l2) * float(bfloat(p.q_scale))) : l2;
            }
            if (is_q) *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tq + t * kGdnDK + lane * 4u) = out4;
            else      *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u) = out4;
        } else {
            *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tv + t * kGdnDV + lane * 4u) =
                vec<bfloat, 4>(activated[0], activated[1], activated[2], activated[3]);
        }
    }
    if (sg == (kGdnSimdgroups - 1u) && lane < S) {
        const uint t = lane;
        tg_beta[t] = q4_sigmoid_bf16(proj_row[size_t(t) * p_stride + kGdnBOff + hv]);
        tg_g[t] = gdn_compute_g(proj_row[size_t(t) * p_stride + kGdnAOff + hv], dt_bias[hv], gdn_load_a_log(A_log, hv, p.flags));
    }
    if (((p.flags & GDN_FLAG_SKIP_SAVED_PROJ) == 0u) && S > 1u) {
        const uint qkv_u4_off = hv * 32u + lane;
        if (S <= 4u) {
            if (sg >= 12u && sg < 12u + (S - 1u)) {
                const uint t = sg - 12u;
                const device uint4* src_qkv = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride);
                device uint4*       dst_row = reinterpret_cast<device uint4*>(sv_p + size_t(t) * size_t(kGdnCompactProjDim));
                dst_row[qkv_u4_off] = src_qkv[qkv_u4_off];
                if (hv == 0u && lane < 8u) {
                    const device uint4* src_ba = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride + size_t(kGdnBOff));
                    dst_row[1024u + lane] = src_ba[lane];
                }
            }
        } else if (sg == 14u) {
            for (uint t = 0u; t < S - 1u; ++t) {
                const device uint4* src_qkv = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride);
                device uint4*       dst_row = reinterpret_cast<device uint4*>(sv_p + size_t(t) * size_t(kGdnCompactProjDim));
                dst_row[qkv_u4_off] = src_qkv[qkv_u4_off];
                if (hv == 0u && lane < 8u) {
                    const device uint4* src_ba = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride + size_t(kGdnBOff));
                    dst_row[1024u + lane] = src_ba[lane];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: Single-pass register-resident replay (0..k_rep) -> optional committed write -> verify (0..S)
    float sc_commit_lane = 0.0f, sc_out_lane = 0.0f;
    if (S <= 4u) {
        const float g0 = tg_g[0], b0 = float(tg_beta[0]);
        const ushort4 k0 = *reinterpret_cast<const threadgroup ushort4*>(tk + lane * 4u);
        const ushort4 q0 = *reinterpret_cast<const threadgroup ushort4*>(tq + lane * 4u);
        const float g1 = (S > 1u) ? tg_g[1] : 0.0f, b1 = (S > 1u) ? float(tg_beta[1]) : 0.0f;
        const ushort4 k1 = (S > 1u) ? *reinterpret_cast<const threadgroup ushort4*>(tk + kGdnDK + lane * 4u) : ushort4(0);
        const ushort4 q1 = (S > 1u) ? *reinterpret_cast<const threadgroup ushort4*>(tq + kGdnDK + lane * 4u) : ushort4(0);
        const float g2 = (S > 2u) ? tg_g[2] : 0.0f, b2 = (S > 2u) ? float(tg_beta[2]) : 0.0f;
        const ushort4 k2 = (S > 2u) ? *reinterpret_cast<const threadgroup ushort4*>(tk + 2u * kGdnDK + lane * 4u) : ushort4(0);
        const ushort4 q2 = (S > 2u) ? *reinterpret_cast<const threadgroup ushort4*>(tq + 2u * kGdnDK + lane * 4u) : ushort4(0);
        const float g3 = (S > 3u) ? tg_g[3] : 0.0f, b3 = (S > 3u) ? float(tg_beta[3]) : 0.0f;
        const ushort4 k3 = (S > 3u) ? *reinterpret_cast<const threadgroup ushort4*>(tk + 3u * kGdnDK + lane * 4u) : ushort4(0);
        const ushort4 q3 = (S > 3u) ? *reinterpret_cast<const threadgroup ushort4*>(tq + 3u * kGdnDK + lane * 4u) : ushort4(0);

        for (uint r = 0u; r < 8u; ++r) {
            float4 s;
            if (SSM_INT16) {
                s = float4(q_cur) * simd_shuffle(sc_in_lane, ushort(r));
                q_cur = q_nxt;
                if (r + 2u < 8u) q_nxt = *reinterpret_cast<const device short4*>(i_q_sg + size_t(r + 2u) * size_t(kGdnDK));
            } else {
                s = s_cur;
                s_cur = s_nxt;
                if (r + 2u < 8u) s_nxt = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 2u) * size_t(kGdnDK));
            }
            const uint dv = sg * 8u + r;
            if (k_rep > 0u) {
                for (uint tr = 0u; tr < k_rep; ++tr) {
                    const float4 kv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk_rep + tr * kGdnDK + lane * 4u));
                    s *= tg_g_rep[tr];
                    const float delta = (float(tv_rep[tr * kGdnDV + dv]) - simd_sum(gdn_dot4(s, kv))) * float(tg_b_rep[tr]);
                    s = fma(kv, delta, s);
                }
                if (write_commit) {
                    if (SSM_INT16) {
                        float sc_c;
                        *reinterpret_cast<device short4*>(oc_q_sg + size_t(r) * size_t(kGdnDK)) = gdn_quantize_row_i16(s, sc_c);
                        if (lane == r) sc_commit_lane = sc_c;
                    } else {
                        *reinterpret_cast<device float4*>(oc_state_sg + size_t(r) * size_t(kGdnDK)) = s;
                    }
                }
            }
            gdn_step_f32(s, g0, b0, q4_u16x4_to_f4(k0), q4_u16x4_to_f4(q0), float(tv[dv]), &ty[dv], lane);
            if (S > 1u) gdn_step_f32(s, g1, b1, q4_u16x4_to_f4(k1), q4_u16x4_to_f4(q1), float(tv[kGdnDV + dv]), &ty[kGdnDV + dv], lane);
            if (S > 2u) gdn_step_f32(s, g2, b2, q4_u16x4_to_f4(k2), q4_u16x4_to_f4(q2), float(tv[2u * kGdnDV + dv]), &ty[2u * kGdnDV + dv], lane);
            if (S > 3u) gdn_step_f32(s, g3, b3, q4_u16x4_to_f4(k3), q4_u16x4_to_f4(q3), float(tv[3u * kGdnDV + dv]), &ty[3u * kGdnDV + dv], lane);
            if (SSM_INT16) {
                float sc_o;
                *reinterpret_cast<device short4*>(o_q_sg + size_t(r) * size_t(kGdnDK)) = gdn_quantize_row_i16(s, sc_o);
                if (lane == r) sc_out_lane = sc_o;
            } else {
                *reinterpret_cast<device float4*>(o_state_sg + size_t(r) * size_t(kGdnDK)) = s;
            }
        }
    } else {
        for (uint r = 0u; r < 8u; ++r) {
            float4 s;
            if (SSM_INT16) {
                s = float4(q_cur) * simd_shuffle(sc_in_lane, ushort(r));
                q_cur = q_nxt;
                if (r + 2u < 8u) q_nxt = *reinterpret_cast<const device short4*>(i_q_sg + size_t(r + 2u) * size_t(kGdnDK));
            } else {
                s = s_cur;
                s_cur = s_nxt;
                if (r + 2u < 8u) s_nxt = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 2u) * size_t(kGdnDK));
            }
            const uint dv = sg * 8u + r;
            if (k_rep > 0u) {
                for (uint tr = 0u; tr < k_rep; ++tr) {
                    const float4 kv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk_rep + tr * kGdnDK + lane * 4u));
                    s *= tg_g_rep[tr];
                    const float delta = (float(tv_rep[tr * kGdnDV + dv]) - simd_sum(gdn_dot4(s, kv))) * float(tg_b_rep[tr]);
                    s = fma(kv, delta, s);
                }
                if (write_commit) {
                    if (SSM_INT16) {
                        float sc_c;
                        *reinterpret_cast<device short4*>(oc_q_sg + size_t(r) * size_t(kGdnDK)) = gdn_quantize_row_i16(s, sc_c);
                        if (lane == r) sc_commit_lane = sc_c;
                    } else {
                        *reinterpret_cast<device float4*>(oc_state_sg + size_t(r) * size_t(kGdnDK)) = s;
                    }
                }
            }
            for (uint t = 0u; t < S; ++t) {
                const float gt = tg_g[t], bt = float(tg_beta[t]);
                const float4 kv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u));
                const float4 qv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tq + t * kGdnDK + lane * 4u));
                gdn_step_f32(s, gt, bt, kv, qv, float(tv[t * kGdnDV + dv]), &ty[t * kGdnDV + dv], lane);
            }
            if (SSM_INT16) {
                float sc_o;
                *reinterpret_cast<device short4*>(o_q_sg + size_t(r) * size_t(kGdnDK)) = gdn_quantize_row_i16(s, sc_o);
                if (lane == r) sc_out_lane = sc_o;
            } else {
                *reinterpret_cast<device float4*>(o_state_sg + size_t(r) * size_t(kGdnDK)) = s;
            }
        }
    }
    if (SSM_INT16 && lane < 8u) {
        if (write_commit) oc_sc_sg[lane] = sc_commit_lane;
        o_sc_sg[lane] = sc_out_lane;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: 1-centered RMSNorm * FP32 sigmoid(z) (or SiLU)
    if (sg < S) {
        const uint t = sg;
        const size_t base = (size_t(t) * size_t(kGdnHV) + size_t(hv)) * size_t(kGdnDV) + size_t(lane) * 4u;
        const size_t z_base = size_t(t) * p_stride + size_t(kGdnZOff) + size_t(hv) * size_t(kGdnDV) + size_t(lane) * 4u;
        gdn_norm_gate_lane(ty + t * kGdnDV + lane * 4u, proj_row + z_base, norm_w, out_row + base,
                           lane, p.norm_eps, (p.flags & GDN_FLAG_SILU_GATE) != 0u);
    }
}

#define GDN_VERIFY_REPLAY_PROLOGUE(NAME, I16) \
    template [[host_name(#NAME)]] kernel void gdn_batch_verify_step_replay_prologue_t<I16>( \
        const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*, \
        const device bfloat*, device bfloat*, \
        const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*, \
        const device float*, const device float*, const device float*, const device float*, \
        device float*, device float*, device float*, device float*, \
        device float*, device float*, device float*, device float*, \
        const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*, \
        device bfloat*, device bfloat*, device bfloat*, constant uint4&, \
        constant GdnVerifyParams&, uint, uint, uint3);
GDN_VERIFY_REPLAY_PROLOGUE(qwen4_gdn_batch_verify_step_replay_prologue, false)
GDN_VERIFY_REPLAY_PROLOGUE(qwen4_gdn_batch_verify_step_replay_prologue_i16, true)
#undef GDN_VERIFY_REPLAY_PROLOGUE

// ============================================================================
// 3. qwen4_gdn_verify_replay_single{_i16} (sg=16, 512 threads)
// ============================================================================

template <bool SSM_INT16>
kernel void gdn_verify_replay_single_t(
    const device bfloat* proj [[buffer(0)]], const device bfloat* conv_snap [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]], const device bfloat* A_log [[buffer(3)]],
    const device bfloat* dt_bias [[buffer(4)]], const device float* state_snap [[buffer(5)]],
    device bfloat* conv_out [[buffer(6)]], device float* state_out [[buffer(7)]],
    constant GdnVerifyParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint hv = tgid.z, keep = p.steps;
    if (hv >= kGdnHV || keep > kGdnMaxVerifySteps) return;

    const uint hk = hv / kGdnHvPerHk;
    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const size_t b_off = (p_stride == size_t(kGdnCompactProjDim)) ? size_t(kGdnC) : size_t(kGdnBOff);
    const size_t a_off = b_off + size_t(kGdnHV);
    const float l2_eps_f = (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f;
    const size_t sg_state_base =
        (size_t(hv) * size_t(kGdnDV) + size_t(sg * 8u)) * size_t(kGdnDK) + size_t(lane * 4u);
    const size_t sg_sc_base = size_t(hv) * size_t(kGdnDV) + size_t(sg * 8u);

    const device float* i_state_sg = state_snap + sg_state_base;
    device float*       o_state_sg = state_out + sg_state_base;
    const device short* i_q_sg     = reinterpret_cast<const device short*>(state_snap) + sg_state_base;
    device short*       o_q_sg     = reinterpret_cast<device short*>(state_out) + sg_state_base;
    const device float* i_sc_sg    = reinterpret_cast<const device float*>(
        reinterpret_cast<const device short*>(state_snap) + kGdnSsmInt16QElems) + sg_sc_base;
    device float*       o_sc_sg    = reinterpret_cast<device float*>(
        reinterpret_cast<device short*>(state_out) + kGdnSsmInt16QElems) + sg_sc_base;

    float4 s_cur = float4(0.0f), s_nxt = float4(0.0f);
    short4 q_cur = short4(0),    q_nxt = short4(0);
    float  sc_lane = 0.0f;
    if (SSM_INT16) {
        q_cur = *reinterpret_cast<const device short4*>(i_q_sg);
        q_nxt = *reinterpret_cast<const device short4*>(i_q_sg + size_t(kGdnDK));
        if (lane < 8u) sc_lane = i_sc_sg[lane];
    } else {
        s_cur = *reinterpret_cast<const device float4*>(i_state_sg);
        s_nxt = *reinterpret_cast<const device float4*>(i_state_sg + size_t(kGdnDK));
    }

    if (keep == 0u) {
        if (sg < 3u) {
            const bool write_conv = (sg == 2u) || ((hv % kGdnHvPerHk) == 0u);
            if (write_conv) {
                const uint ch4 = gdn_channel_base(sg, hk, hv) + lane * 4u;
                #pragma unroll
                for (uint row = 0u; row < 3u; ++row)
                    *reinterpret_cast<device vec<bfloat, 4>*>(conv_out + size_t(row) * size_t(kGdnC) + ch4) =
                        *reinterpret_cast<const device vec<bfloat, 4>*>(conv_snap + size_t(row) * size_t(kGdnC) + ch4);
            }
        }
        if (SSM_INT16) {
            *reinterpret_cast<device short4*>(o_q_sg) = q_cur;
            *reinterpret_cast<device short4*>(o_q_sg + size_t(kGdnDK)) = q_nxt;
            for (uint r = 2u; r < 8u; ++r)
                *reinterpret_cast<device short4*>(o_q_sg + size_t(r) * size_t(kGdnDK)) =
                    *reinterpret_cast<const device short4*>(i_q_sg + size_t(r) * size_t(kGdnDK));
            if (lane < 8u) o_sc_sg[lane] = sc_lane;
        } else {
            *reinterpret_cast<device float4*>(o_state_sg) = s_cur;
            *reinterpret_cast<device float4*>(o_state_sg + size_t(kGdnDK)) = s_nxt;
            for (uint r = 2u; r < 8u; ++r)
                *reinterpret_cast<device float4*>(o_state_sg + size_t(r) * size_t(kGdnDK)) =
                    *reinterpret_cast<const device float4*>(i_state_sg + size_t(r) * size_t(kGdnDK));
        }
        return;
    }

    alignas(16) threadgroup bfloat tk[kGdnMaxVerifySteps * kGdnDK];
    threadgroup bfloat tv[kGdnMaxVerifySteps * kGdnDV], tg_beta[kGdnMaxVerifySteps];
    threadgroup float tg_g[kGdnMaxVerifySteps];

    if (sg == 0u && ((hv % kGdnHvPerHk) == 0u)) {
        const uint ch4 = hk * kGdnDK + lane * 4u;
        #pragma unroll
        for (uint row = 0u; row < 3u; ++row) {
            const uint src = keep + row;
            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out + size_t(row) * size_t(kGdnC) + ch4) = (src < 3u)
                ? *reinterpret_cast<const device vec<bfloat, 4>*>(conv_snap + size_t(src) * size_t(kGdnC) + ch4)
                : *reinterpret_cast<const device vec<bfloat, 4>*>(proj + size_t(src - 3u) * p_stride + ch4);
        }
    }

    for (uint task = sg; task < 2u * keep; task += kGdnSimdgroups) {
        const uint t = task >> 1u;
        const bool is_k = ((task & 1u) == 0u);
        const uint channel_base = gdn_channel_base(is_k ? 1u : 2u, hk, hv);
        const bool write_conv = (!is_k) || ((hv % kGdnHvPerHk) == 0u);
        const uint ch4 = channel_base + lane * 4u;

        bfloat activated[4];
        const bfloat l2acc = gdn_conv4_silu_lane(conv_snap, proj, conv_w, p_stride, channel_base, t, lane, activated);

        if (t == 0u && write_conv) {
            #pragma unroll
            for (uint row = 0u; row < 3u; ++row) {
                const uint src = keep + row;
                *reinterpret_cast<device vec<bfloat, 4>*>(conv_out + size_t(row) * size_t(kGdnC) + ch4) = (src < 3u)
                    ? *reinterpret_cast<const device vec<bfloat, 4>*>(conv_snap + size_t(src) * size_t(kGdnC) + ch4)
                    : *reinterpret_cast<const device vec<bfloat, 4>*>(proj + size_t(src - 3u) * p_stride + ch4);
            }
        }

        if (is_k) {
            const float tv_sum = gdn_l2_row_sum_bf16(l2acc);
            const bfloat inv = bfloat(precise::rsqrt(float(bfloat(float(bfloat(tv_sum)) + float(bfloat(l2_eps_f))))));
            vec<bfloat, 4> k4;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) k4[i] = bfloat(float(activated[i]) * float(inv));
            *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u) = k4;
        } else {
            *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tv + t * kGdnDV + lane * 4u) =
                vec<bfloat, 4>(activated[0], activated[1], activated[2], activated[3]);
        }
    }
    if (sg == (kGdnSimdgroups - 1u) && lane < keep) {
        const uint t = lane;
        tg_beta[t] = q4_sigmoid_bf16(proj[size_t(t) * p_stride + b_off + hv]);
        tg_g[t] = gdn_compute_g(proj[size_t(t) * p_stride + a_off + hv], dt_bias[hv], gdn_load_a_log(A_log, hv, p.flags));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < 8u; ++r) {
        float4 s;
        if (SSM_INT16) {
            s = float4(q_cur) * simd_shuffle(sc_lane, ushort(r));
            q_cur = q_nxt;
            if (r + 2u < 8u) q_nxt = *reinterpret_cast<const device short4*>(i_q_sg + size_t(r + 2u) * size_t(kGdnDK));
        } else {
            s = s_cur;
            s_cur = s_nxt;
            if (r + 2u < 8u) s_nxt = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 2u) * size_t(kGdnDK));
        }
        const uint dv = sg * 8u + r;
        for (uint t = 0u; t < keep; ++t) {
            const float4 kv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u));
            s *= tg_g[t];
            const float delta = (float(tv[t * kGdnDV + dv]) - simd_sum(gdn_dot4(s, kv))) * float(tg_beta[t]);
            s = fma(kv, delta, s);
        }
        if (SSM_INT16) {
            float sc_out;
            *reinterpret_cast<device short4*>(o_q_sg + size_t(r) * size_t(kGdnDK)) = gdn_quantize_row_i16(s, sc_out);
            if (lane == r) sc_lane = sc_out;
        } else {
            *reinterpret_cast<device float4*>(o_state_sg + size_t(r) * size_t(kGdnDK)) = s;
        }
    }
    if (SSM_INT16 && lane < 8u) o_sc_sg[lane] = sc_lane;
}

#define GDN_VERIFY_REPLAY(NAME, I16) \
    template [[host_name(#NAME)]] kernel void gdn_verify_replay_single_t<I16>( \
        const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*, \
        const device bfloat*, const device float*, device bfloat*, device float*, \
        constant GdnVerifyParams&, uint, uint, uint3);
GDN_VERIFY_REPLAY(qwen4_gdn_verify_replay_single, false)
GDN_VERIFY_REPLAY(qwen4_gdn_verify_replay_single_i16, true)
#undef GDN_VERIFY_REPLAY

// ============================================================================
// 4 & 4b. Prefill Prework & Standalone g/beta
// ============================================================================

kernel void qwen4_gdn_prefill_prework(
    const device bfloat* qkv [[buffer(0)]], const device bfloat* conv_state [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]], const device bfloat* b_in [[buffer(3)]],
    const device bfloat* a_in [[buffer(4)]], const device bfloat* A_log [[buffer(5)]],
    const device bfloat* dt_bias [[buffer(6)]], device bfloat* q_out [[buffer(7)]],
    device bfloat* k_out [[buffer(8)]], device bfloat* v_out [[buffer(9)]],
    device bfloat* conv_out [[buffer(10)]], device float* g_out [[buffer(11)]],
    device bfloat* beta_out [[buffer(12)]], constant GdnVerifyParams& p [[buffer(13)]],
    uint lane [[thread_index_in_simdgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint row = tgid.y, logical_head = tgid.z, L = p.steps;
    if (row >= L || logical_head >= (2u * kGdnHK + kGdnHV)) return;

    const bool is_q = (logical_head < kGdnHK);
    const bool is_k = (logical_head >= kGdnHK && logical_head < 2u * kGdnHK);
    const uint head = is_q ? logical_head : (is_k ? logical_head - kGdnHK : logical_head - 2u * kGdnHK);
    const uint channel_base = gdn_channel_base(is_q ? 0u : (is_k ? 1u : 2u), head, head);
    const uint qkv_stride_u = (p.proj_stride != 0u) ? p.proj_stride : kGdnC;
    const uint ba_stride_u = ((p.flags & GDN_FLAG_BA_CONTIGUOUS) != 0u)
        ? kGdnHV : ((qkv_stride_u >= kGdnProjDim) ? qkv_stride_u : kGdnHV);
    const size_t qkv_stride = size_t(qkv_stride_u), ba_stride = size_t(ba_stride_u);
    const float l2_eps_f = (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f;

    bfloat activated[4];
    const bfloat l2acc = gdn_conv4_silu_lane(conv_state, qkv, conv_w, qkv_stride, channel_base, row, lane, activated);

    if (is_q || is_k) {
        const size_t out_base = (size_t(row) * size_t(kGdnHK) + size_t(head)) * size_t(kGdnDK) + size_t(lane) * 4u;
        const float tv_sum = gdn_l2_row_sum_bf16(l2acc);
        const bfloat inv = bfloat(precise::rsqrt(float(bfloat(float(bfloat(tv_sum)) + float(bfloat(l2_eps_f))))));
        for (uint i = 0u; i < 4u; ++i) {
            const bfloat l2 = bfloat(float(activated[i]) * float(inv));
            if (is_q) q_out[out_base + i] = bfloat(float(l2) * float(bfloat(p.q_scale)));
            else      k_out[out_base + i] = l2;
        }
    } else {
        const size_t out_base = (size_t(row) * size_t(kGdnHV) + size_t(head)) * size_t(kGdnDV) + size_t(lane) * 4u;
        for (uint i = 0u; i < 4u; ++i) v_out[out_base + i] = activated[i];
        if (lane == 0u) {
            const size_t ba_off = size_t(row) * ba_stride + size_t(head);
            const size_t gb_off = size_t(row) * size_t(kGdnHV) + size_t(head);
            beta_out[gb_off] = q4_sigmoid_bf16(b_in[ba_off]);
            g_out[gb_off] = gdn_compute_g(a_in[ba_off], dt_bias[head], gdn_load_a_log(A_log, head, p.flags), true);
        }
    }

    if (L < kGdnConvKeep && row == 0u) {
        for (uint old_row = 0u; old_row < (kGdnConvKeep - L); ++old_row) {
            const size_t dst = size_t(old_row) * size_t(kGdnC) + channel_base + lane * 4u;
            const size_t src = size_t(old_row + L) * size_t(kGdnC) + channel_base + lane * 4u;
            for (uint i = 0u; i < 4u; ++i) conv_out[dst + i] = conv_state[src + i];
        }
    }
    if (row + kGdnConvKeep >= L) {
        const size_t raw_base = size_t(row) * qkv_stride + channel_base + lane * 4u;
        const size_t state_base = size_t(row + kGdnConvKeep - L) * size_t(kGdnC) + channel_base + lane * 4u;
        for (uint i = 0u; i < 4u; ++i) conv_out[state_base + i] = qkv[raw_base + i];
    }
}

kernel void qwen4_gdn_compute_g_beta(
    const device bfloat* b_in [[buffer(0)]], const device bfloat* a_in [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]], const device bfloat* dt_bias [[buffer(3)]],
    device float* g_out [[buffer(4)]], device bfloat* beta_out [[buffer(5)]],
    constant GdnVerifyParams& p [[buffer(6)]],
    uint hv [[thread_index_in_simdgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint row = tgid.y;
    if (row >= p.steps || hv >= kGdnHV) return;
    const size_t ba_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnHV);
    const size_t ba_off = size_t(row) * ba_stride + size_t(hv);
    const size_t gb_off = size_t(row) * size_t(kGdnHV) + size_t(hv);
    beta_out[gb_off] = q4_sigmoid_bf16(b_in[ba_off]);
    g_out[gb_off] = gdn_compute_g(a_in[ba_off], dt_bias[hv], gdn_load_a_log(A_log, hv, p.flags));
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
    constexpr uint D_FIX = kGdnDK;
    const uint batch = (p.batch != 0u) ? p.batch : 1u, L = p.seq_len;
    const uint kh = tgid.x, blk = tgid.y, b_idx = tgid.z, t0 = blk * 16u;
    if (b_idx >= batch || kh >= kGdnHK || t0 >= L) return;

    const uint B = min(16u, L - t0), tid = sg * 32u + lane;
    const uint n_blks = (p.num_blocks != 0u) ? p.num_blocks : ((L + 15u) / 16u);
    const size_t sol_stride = size_t((p.sol_stride != 0u) ? p.sol_stride : kGdnSolFloats);

    const device bfloat* q_b    = q + size_t(b_idx) * size_t(L) * size_t(kGdnHK) * size_t(D_FIX);
    const device bfloat* k_b    = k + size_t(b_idx) * size_t(L) * size_t(kGdnHK) * size_t(D_FIX);
    const device float*  g_b    = g + size_t(b_idx) * size_t(L) * size_t(kGdnHV);
    const device bfloat* beta_b = beta + size_t(b_idx) * size_t(L) * size_t(kGdnHV);
    device float*        sol_b  = sol_out + size_t(b_idx) * size_t(kGdnHV) * size_t(n_blks) * sol_stride;

    alignas(16) threadgroup vec<bfloat, 4> k_s[16u * 32u], q_s[16u * 32u];
    threadgroup float kk_s[16u][16u], kq_s[16u][16u];

    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        const uint r = idx >> 5u, l = idx & 31u;
        if (r < B) {
            const size_t qk_off = (size_t(t0 + r) * size_t(kGdnHK) + size_t(kh)) * size_t(D_FIX) + size_t(l) * 4u;
            k_s[idx] = reinterpret_cast<const device vec<bfloat, 4>*>(k_b + qk_off)[0];
            q_s[idx] = reinterpret_cast<const device vec<bfloat, 4>*>(q_b + qk_off)[0];
        } else {
            k_s[idx] = vec<bfloat, 4>(bfloat(0.0f));
            q_s[idx] = vec<bfloat, 4>(bfloat(0.0f));
        }
    }
    if (tid < 128u) {
        kk_s[tid >> 4u][tid & 15u] = 0.0f;
        kq_s[tid >> 4u][tid & 15u] = 0.0f;
        kk_s[(tid + 128u) >> 4u][(tid + 128u) & 15u] = 0.0f;
        kq_s[(tid + 128u) >> 4u][(tid + 128u) & 15u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = sg; t < B; t += 4u) {
        const float4 kt = gdn_tg_ld4(k_s[t * 32u + lane]), qt = gdn_tg_ld4(q_s[t * 32u + lane]);
        for (uint i = 0u; i <= t; ++i) {
            const float4 ki = gdn_tg_ld4(k_s[i * 32u + lane]);
            const float dq = simd_sum(dot(qt, ki));
            const float dk = (i < t) ? simd_sum(dot(kt, ki)) : 0.0f;
            if (lane == 0u) { kq_s[t][i] = dq; if (i < t) kk_s[t][i] = dk; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint vo = sg; vo < kGdnHvPerHk; vo += 4u) {
        const uint hv = kh * kGdnHvPerHk + vo;
        const float g_lane = (lane < B) ? g_b[size_t(t0 + lane) * size_t(kGdnHV) + size_t(hv)] : 1.0f;
        const float b_lane = (lane < B) ? float(beta_b[size_t(t0 + lane) * size_t(kGdnHV) + size_t(hv)]) : 0.0f;

        float d_arr[16], c_row[16] = {}, y_row[16] = {};
        float d_run = 1.0f;
        for (uint t = 0u; t < 16u; ++t) {
            d_run = (t < B) ? (d_run * simd_shuffle(g_lane, ushort(t))) : 0.0f;
            d_arr[t] = d_run;
        }

        float gam_i = 1.0f;
        for (uint t = 0u; t < B; ++t) {
            const float gt = simd_shuffle(g_lane, ushort(t));
            const float bt = simd_shuffle(b_lane, ushort(t));
            if (lane < t) gam_i *= gt;
            const float a_val = (lane < t) ? (bt * gam_i * kk_s[t][lane]) : 0.0f;
            const float w_val = (lane <= t) ? (gam_i * kq_s[t][lane]) : 0.0f;

            float acc_c = 0.0f;
            for (uint i = 0u; i < t; ++i) acc_c = fma(-simd_shuffle(a_val, ushort(i)), c_row[i], acc_c);
            c_row[t] = (lane < t) ? acc_c : ((lane == t) ? bt : 0.0f);

            float acc_y = 0.0f;
            for (uint i = 0u; i <= t; ++i) acc_y = fma(simd_shuffle(w_val, ushort(i)), c_row[i], acc_y);
            y_row[t] = (lane <= t) ? acc_y : 0.0f;
        }

        device float* dst = sol_b + (size_t(hv) * size_t(n_blks) + size_t(blk)) * sol_stride;
        for (uint i = 0u; i < 16u; ++i) {
            const float e_i = (i < B) ? simd_shuffle(gam_i, ushort(i)) : 0.0f;
            if (lane < 16u) {
                dst[i * 16u + lane]        = (i < B && lane < B) ? (e_i * c_row[i]) : 0.0f;
                dst[256u + i * 16u + lane] = (i < B && lane < B) ? y_row[i] : 0.0f;
            }
        }
        if (lane < 16u) {
            dst[512u + lane] = (lane < B) ? d_arr[lane] : 0.0f;
            dst[528u + lane] = (lane == 0u) ? d_arr[B - 1u] : 0.0f;
        }
    }
}

// Keep all threadgroup_barrier()s exact for cos=1.000000 on gdn_prefill64.
#pragma clang fp contract(off)
kernel void qwen4_gdn_wy_scan16(
    const device bfloat* q [[buffer(0)]], const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]], const device float* sol_in [[buffer(3)]],
    const device float* state_in [[buffer(4)]], device bfloat* y_raw [[buffer(5)]],
    device float* state_out [[buffer(6)]], constant GdnWyParams& p [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint D_FIX = kGdnDK;
    const uint batch = (p.batch != 0u) ? p.batch : 1u, L = p.seq_len;
    const uint tile = tgid.x, hv = tgid.y, b_idx = tgid.z;
    if (b_idx >= batch || tile >= 4u || hv >= kGdnHV || L == 0u) return;

    const uint tid = sg * 32u + lane, dv_sg = tile * 32u + sg * 8u, kh = hv / kGdnHvPerHk;
    const uint n_blks = (p.num_blocks != 0u) ? p.num_blocks : ((L + 15u) / 16u);
    const size_t sol_stride = size_t((p.sol_stride != 0u) ? p.sol_stride : kGdnSolFloats);

    const device bfloat* q_b   = q + size_t(b_idx) * size_t(L) * size_t(kGdnHK) * size_t(D_FIX);
    const device bfloat* k_b   = k + size_t(b_idx) * size_t(L) * size_t(kGdnHK) * size_t(D_FIX);
    const device bfloat* v_b   = v + size_t(b_idx) * size_t(L) * size_t(kGdnHV) * size_t(D_FIX);
    const device float*  sol_b = sol_in + size_t(b_idx) * size_t(kGdnHV) * size_t(n_blks) * sol_stride;
    device bfloat*       y_b   = y_raw + size_t(b_idx) * size_t(L) * size_t(kGdnHV) * size_t(D_FIX);

    alignas(16) threadgroup float k_s[16u][128u];
    alignas(16) threadgroup GdnScanSmem smem;
    threadgroup float* my_work = smem.cyw.work_s[sg];

    const size_t s_head = (size_t(b_idx) * size_t(kGdnHV) + size_t(hv)) * size_t(D_FIX) * size_t(D_FIX);
    const bool ssm_i16 = (p.flags & GDN_WY_FLAG_SSM_INT16) != 0u;
    threadgroup float* tg_ssm_rows = (sg < 2u) ? &k_s[sg * 8u][0u] : &smem.q_s[(sg - 2u) * 8u][0u];
    simdgroup_float8x8 s_mat[16];
    if ((p.flags & GDN_WY_FLAG_HAS_INIT_STATE) != 0u) {
        if (ssm_i16) {
            const device uchar* st_base_in = reinterpret_cast<const device uchar*>(state_in)
                + size_t(b_idx) * kGdnSsmInt16Bytes;
            const device short* q_in = reinterpret_cast<const device short*>(st_base_in)
                + (size_t(hv) * size_t(kGdnDV) + size_t(dv_sg)) * size_t(D_FIX);
            const device float* sc_in = reinterpret_cast<const device float*>(
                st_base_in + kGdnSsmInt16QElems * sizeof(short))
                + size_t(hv) * size_t(kGdnDV) + size_t(dv_sg);
            const float sc_lane = (lane < 8u) ? sc_in[lane] : 0.0f;
            for (uint r = 0u; r < 8u; ++r) {
                const float sc = simd_shuffle(sc_lane, ushort(r));
                const short4 qv = *reinterpret_cast<const device short4*>(q_in + size_t(r) * size_t(D_FIX) + size_t(lane) * 4u);
                *reinterpret_cast<threadgroup float4*>(tg_ssm_rows + r * 128u + lane * 4u) = float4(qv) * sc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint c = 0u; c < 16u; ++c) simdgroup_load(s_mat[c], tg_ssm_rows + c * 8u, D_FIX);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const device float* st_in = state_in + s_head + size_t(dv_sg) * size_t(D_FIX);
            #pragma unroll
            for (uint c = 0u; c < 16u; ++c) simdgroup_load(s_mat[c], st_in + size_t(c) * 8u, D_FIX);
        }
    } else {
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) s_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint blk = 0u; blk < n_blks; ++blk) {
        const uint t0 = blk * 16u, B = min(16u, L - t0);
        const device float* sol = sol_b + (size_t(hv) * size_t(n_blks) + size_t(blk)) * sol_stride;

        for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
            const uint r = idx >> 5u, l = idx & 31u;
            float4 kv = float4(0.0f), qv = float4(0.0f);
            if (r < B) {
                const size_t qko = (size_t(t0 + r) * size_t(kGdnHK) + size_t(kh)) * size_t(D_FIX) + size_t(l) * 4u;
                kv = q4_ld_bf16x4(k_b + qko);
                qv = q4_ld_bf16x4(q_b + qko);
            }
            *reinterpret_cast<threadgroup float4*>(&k_s[r][l * 4u]) = kv;
            *reinterpret_cast<threadgroup float4*>(&smem.q_s[r][l * 4u]) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            simdgroup_float8x8 q0, q1;
            simdgroup_load(q0, &smem.q_s[0][c * 8u], 128u, ulong2(0, 0), true);
            simdgroup_load(q1, &smem.q_s[8][c * 8u], 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(o0, s_mat[c], q0, o0);
            simdgroup_multiply_accumulate(o1, s_mat[c], q1, o1);
        }
        simdgroup_float8x8 m0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 m1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            simdgroup_float8x8 k0, k1;
            simdgroup_load(k0, &k_s[0][c * 8u], 128u, ulong2(0, 0), true);
            simdgroup_load(k1, &k_s[8][c * 8u], 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(m0, s_mat[c], k0, m0);
            simdgroup_multiply_accumulate(m1, s_mat[c], k1, m1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 256u; idx += 128u) {
            const uint r = idx >> 4u, c = idx & 15u;
            smem.cyw.c_s[r][c] = sol[idx];
            smem.cyw.y_s[r][c] = sol[256u + idx];
        }
        simdgroup_store(o0, my_work, kGdnSmallStride);
        simdgroup_store(o1, my_work + 8u, kGdnSmallStride);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float d_t = sol[512u + (lane & 15u)];
        float op_reg[4];
        #pragma unroll
        for (uint p4 = 0u; p4 < 4u; ++p4) {
            const uint idx = p4 * 32u + lane;
            op_reg[p4] = my_work[(idx >> 4u) * kGdnSmallStride + (idx & 15u)] * d_t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(m0, my_work, kGdnSmallStride);
        simdgroup_store(m1, my_work + 8u, kGdnSmallStride);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p4 = 0u; p4 < 4u; ++p4) {
            const uint idx = p4 * 32u + lane, r = idx >> 4u, t = idx & 15u, w_idx = r * kGdnSmallStride + t;
            if (t < B) {
                const float vv = float(v_b[(size_t(t0 + t) * size_t(kGdnHV) + size_t(hv)) * size_t(D_FIX) + size_t(dv_sg + r)]);
                my_work[w_idx] = fma(-d_t, my_work[w_idx], vv);
            } else {
                my_work[w_idx] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 r0, r1, t00, t10, t11;
        simdgroup_load(r0, my_work, kGdnSmallStride);
        simdgroup_load(r1, my_work + 8u, kGdnSmallStride);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_load(t00, &smem.cyw.y_s[0][0], kGdnSmallStride, ulong2(0, 0), true);
        simdgroup_load(t10, &smem.cyw.y_s[8][0], kGdnSmallStride, ulong2(0, 0), true);
        simdgroup_load(t11, &smem.cyw.y_s[8][8], kGdnSmallStride, ulong2(0, 0), true);
        simdgroup_float8x8 oa0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 oa1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(oa0, r0, t00, oa0);
        simdgroup_multiply_accumulate(oa1, r0, t10, oa1);
        simdgroup_multiply_accumulate(oa1, r1, t11, oa1);
        simdgroup_store(oa0, my_work, kGdnSmallStride);
        simdgroup_store(oa1, my_work + 8u, kGdnSmallStride);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p4 = 0u; p4 < 4u; ++p4) {
            const uint idx = p4 * 32u + lane, r = idx >> 4u, t = idx & 15u;
            if (t < B) {
                y_b[(size_t(t0 + t) * size_t(kGdnHV) + size_t(hv)) * size_t(D_FIX) + size_t(dv_sg + r)] =
                    bfloat(op_reg[p4] + my_work[r * kGdnSmallStride + t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_load(t00, &smem.cyw.c_s[0][0], kGdnSmallStride, ulong2(0, 0), true);
        simdgroup_load(t10, &smem.cyw.c_s[8][0], kGdnSmallStride, ulong2(0, 0), true);
        simdgroup_load(t11, &smem.cyw.c_s[8][8], kGdnSmallStride, ulong2(0, 0), true);
        simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(u0, r0, t00, u0);
        simdgroup_multiply_accumulate(u1, r0, t10, u1);
        simdgroup_multiply_accumulate(u1, r1, t11, u1);

        const float d_blk = sol[528u];
        for (uint idx = lane; idx < 64u; idx += 32u) my_work[idx] = ((idx >> 3u) == (idx & 7u)) ? d_blk : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 d_mat;
        simdgroup_load(d_mat, my_work, 8u);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            simdgroup_float8x8 s_sc, k0, k1;
            simdgroup_multiply(s_sc, d_mat, s_mat[c]);
            simdgroup_load(k0, &k_s[0][c * 8u], 128u);
            simdgroup_load(k1, &k_s[8][c * 8u], 128u);
            simdgroup_multiply_accumulate(s_sc, u0, k0, s_sc);
            simdgroup_multiply_accumulate(s_mat[c], u1, k1, s_sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (ssm_i16) {
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) simdgroup_store(s_mat[c], tg_ssm_rows + c * 8u, D_FIX);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device uchar* st_base_out = reinterpret_cast<device uchar*>(state_out)
            + size_t(b_idx) * kGdnSsmInt16Bytes;
        device short* q_out = reinterpret_cast<device short*>(st_base_out)
            + (size_t(hv) * size_t(kGdnDV) + size_t(dv_sg)) * size_t(D_FIX);
        device float* sc_out_ptr = reinterpret_cast<device float*>(
            st_base_out + kGdnSsmInt16QElems * sizeof(short))
            + size_t(hv) * size_t(kGdnDV) + size_t(dv_sg);
        float sc_lane = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            const float4 s = *reinterpret_cast<const threadgroup float4*>(tg_ssm_rows + r * 128u + lane * 4u);
            float sc_val;
            *reinterpret_cast<device short4*>(q_out + size_t(r) * size_t(D_FIX) + size_t(lane) * 4u) =
                gdn_quantize_row_i16(s, sc_val);
            if (lane == r) sc_lane = sc_val;
        }
        if (lane < 8u) sc_out_ptr[lane] = sc_lane;
    } else {
        device float* st_out = state_out + s_head + size_t(dv_sg) * size_t(D_FIX);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) simdgroup_store(s_mat[c], st_out + size_t(c) * 8u, D_FIX);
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
    uint lane [[thread_index_in_simdgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint row = tgid.y, head = tgid.z;
    if (row >= p.steps || head >= kGdnHV) return;
    const size_t z_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnZDim);
    const size_t y_base = (size_t(row) * size_t(kGdnHV) + size_t(head)) * size_t(kGdnDV) + size_t(lane) * 4u;
    const size_t z_base = size_t(row) * z_stride + size_t(head) * size_t(kGdnDV) + size_t(lane) * 4u;
    gdn_norm_gate_lane(y + y_base, z + z_base, norm_w, out + y_base, lane, p.norm_eps, (p.flags & GDN_FLAG_SILU_GATE) != 0u);
}
