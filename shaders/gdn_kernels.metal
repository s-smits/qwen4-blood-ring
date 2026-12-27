// SPDX-License-Identifier: Apache-2.0
//
// Standalone Metal 3.2 Gated DeltaNet (GDN) kernels for Qwen4-35B-A3B:
//   qwen4_gdn_batch_decode_step{_multi}, qwen4_gdn_batch_verify_step{_multi,_multi_s2,_multi_s4,_multi_s6},
//   qwen4_gdn_batch_verify_step_replay_prologue{_i16,_f16},
//   qwen4_gdn_verify_replay_single{_i16,_f16}, qwen4_gdn_prefill_prework,
//   qwen4_gdn_compute_g_beta, qwen4_gdn_wy_solve16, qwen4_gdn_wy_scan16,
//   qwen4_gdn_prefill_norm_gate.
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
constant constexpr uint kGdnCompactProjDim = kGdnC + 2u * kGdnHV;// 8256u
constant constexpr uint kGdnSimdgroups     = kGdnDV / 8u;        // 16u (512 threads)
constant constexpr uint kGdnMaxVerifySteps = 8u;
constant constexpr uint kGdnSolFloats      = Q4_GDN_SOL_FLOATS;  // 544u
constant constexpr size_t kGdnSsmInt16QElems = size_t(kGdnHV) * size_t(kGdnDV) * size_t(kGdnDK);
constant constexpr size_t kGdnSsmInt16Bytes  = kGdnSsmInt16QElems * sizeof(short) + size_t(kGdnHV) * size_t(kGdnDV) * sizeof(float);
constant constexpr size_t kGdnSsmFp16Bytes   = kGdnSsmInt16QElems * sizeof(half);

constant constexpr uint GDN_SSM_MODE_FP32  = 0u;
constant constexpr uint GDN_SSM_MODE_INT16 = 1u;
constant constexpr uint GDN_SSM_MODE_FP16  = 2u;

constant constexpr uint GDN_FLAG_WRITE_CONV_WINDOW  = 0x01u;
constant constexpr uint GDN_FLAG_SILU_GATE          = 0x04u;
constant constexpr uint GDN_FLAG_BA_CONTIGUOUS      = 0x08u;
constant constexpr uint GDN_FLAG_SKIP_SAVED_PROJ    = 0x20u;
constant constexpr uint GDN_FLAG_WRITE_COMMIT_STATE = 0x40u;
constant constexpr uint GDN_WY_FLAG_HAS_INIT_STATE  = 0x01u;
constant constexpr uint GDN_WY_FLAG_SSM_INT16       = 0x02u;
constant constexpr uint GDN_WY_FLAG_SSM_FP16        = 0x04u;
constant constexpr uint kGdnSmallStride             = 20u;

union GdnScanSmem {
    float q_s[16u][128u];
    struct {
        float c_s[16u][kGdnSmallStride];
        float y_s[16u][kGdnSmallStride];
        float work0[4u][8u * 16u];
        float work1[4u][8u * 16u];
    } cyw;
};

#define GDN_P4(T) T, T, T, T
#define GDN_INST3(MACRO, BASE) \
    MACRO(BASE, 0u) \
    MACRO(BASE##_i16, 1u) \
    MACRO(BASE##_f16, 2u)

// ============================================================================
// Internal Helpers (strict 0-ULP FP order)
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
    return ((flags & 16u) != 0u) ? reinterpret_cast<const device float*>(A_log)[hv] : float(A_log[hv]);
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

static inline float4 gdn_tg_ld4(vec<bfloat, 4> v) { return float4(float(v.x), float(v.y), float(v.z), float(v.w)); }
static inline float gdn_dot4(float4 a, float4 b) { return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, a.x * b.x))); }
static inline float4 gdn_as_f4(float4 v) { return v; }
static inline float4 gdn_as_f4(ushort4 v) { return q4_u16x4_to_f4(v); }

template <typename V> static inline V gdn_ld_tg_v4(const threadgroup bfloat* p);
template <> inline float4 gdn_ld_tg_v4<float4>(const threadgroup bfloat* p) {
    return gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(p));
}
template <> inline ushort4 gdn_ld_tg_v4<ushort4>(const threadgroup bfloat* p) {
    return *reinterpret_cast<const threadgroup ushort4*>(p);
}

static inline uint gdn_channel_base(uint kind, uint hk, uint hv) {
    return (kind == 0u) ? (hk * kGdnDK) : ((kind == 1u) ? (kGdnHK * kGdnDK + hk * kGdnDK) : (2u * kGdnHK * kGdnDK + hv * kGdnDV));
}

template <typename Ptr>
static inline Ptr gdn_pick4(uint idx, Ptr p0, Ptr p1, Ptr p2, Ptr p3) {
    return (idx == 0u) ? p0 : ((idx == 1u) ? p1 : ((idx == 2u) ? p2 : p3));
}

// Unified logical view across [conv_snap(3), optional replay_proj(k_rep), proj_row(S)].
struct GdnSeqView {
    const device bfloat* conv;
    const device bfloat* rep;
    const device bfloat* proj;
    size_t p_stride;
    uint k_rep;

    template <bool HAS_REPLAY>
    inline vec<bfloat, 4> ld4(uint ch4, uint idx) const thread {
        if (idx < 3u) return *reinterpret_cast<const device vec<bfloat, 4>*>(conv + size_t(idx) * size_t(kGdnC) + ch4);
        if (HAS_REPLAY && idx < 3u + k_rep) {
            return *reinterpret_cast<const device vec<bfloat, 4>*>(rep + size_t(idx - 3u) * size_t(kGdnCompactProjDim) + ch4);
        }
        const uint p_idx = HAS_REPLAY ? (idx - 3u - k_rep) : (idx - 3u);
        return *reinterpret_cast<const device vec<bfloat, 4>*>(proj + size_t(p_idx) * p_stride + ch4);
    }

    template <bool HAS_REPLAY>
    inline bfloat conv4_silu(const device bfloat* conv_w, uint ch4, uint step_idx, thread bfloat* act_out) const thread {
        const vec<bfloat, 4> x0 = ld4<HAS_REPLAY>(ch4, step_idx);
        const vec<bfloat, 4> x1 = ld4<HAS_REPLAY>(ch4, step_idx + 1u);
        const vec<bfloat, 4> x2 = ld4<HAS_REPLAY>(ch4, step_idx + 2u);
        const vec<bfloat, 4> x3 = HAS_REPLAY
            ? ld4<true>(ch4, step_idx + 3u)
            : *reinterpret_cast<const device vec<bfloat, 4>*>(proj + size_t(step_idx) * p_stride + ch4);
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
            act_out[i] = act;
            l2acc = bfloat(float(l2acc) + float(bfloat(float(act) * float(act))));
        }
        return l2acc;
    }

    template <bool HAS_REPLAY>
    inline void copy_conv_rows(device bfloat* conv_out, uint start_idx, uint ch4) const thread {
        #pragma unroll
        for (uint row = 0u; row < 3u; ++row) {
            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out + size_t(row) * size_t(kGdnC) + ch4) =
                ld4<HAS_REPLAY>(ch4, start_idx + row);
        }
    }
};

static inline vec<bfloat, 4> gdn_l2_norm4(const thread bfloat* act, bfloat l2acc, float l2_eps_f, bool scale_q, float q_scale) {
    const float tv_sum = gdn_l2_row_sum_bf16(l2acc);
    const bfloat inv = bfloat(precise::rsqrt(float(bfloat(float(bfloat(tv_sum)) + float(bfloat(l2_eps_f))))));
    vec<bfloat, 4> out4;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const bfloat l2 = bfloat(float(act[i]) * float(inv));
        out4[i] = scale_q ? bfloat(float(l2) * float(bfloat(q_scale))) : l2;
    }
    return out4;
}

static inline void gdn_save_compact_proj_step(
    const device bfloat* proj_row, device bfloat* saved_proj_row, size_t p_stride, uint t, uint hv, uint lane
) {
    const uint qkv_u4_off = hv * 32u + lane;
    const device uint4* src_qkv = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride);
    device uint4* dst_row = reinterpret_cast<device uint4*>(saved_proj_row + size_t(t) * size_t(kGdnCompactProjDim));
    dst_row[qkv_u4_off] = src_qkv[qkv_u4_off];
    if (hv == 0u && lane < 8u) {
        dst_row[1024u + lane] = reinterpret_cast<const device uint4*>(proj_row + size_t(t) * p_stride + size_t(kGdnBOff))[lane];
    }
}

static inline void gdn_load_gb_step(
    const device bfloat* proj_row, size_t p_stride, size_t b_off, size_t a_off,
    const device bfloat* A_log, const device bfloat* dt_bias,
    uint hv, uint flags, uint t, threadgroup float* tg_g, threadgroup bfloat* tg_beta
) {
    tg_beta[t] = q4_sigmoid_bf16(proj_row[size_t(t) * p_stride + b_off + hv]);
    tg_g[t] = gdn_compute_g(proj_row[size_t(t) * p_stride + a_off + hv], dt_bias[hv], gdn_load_a_log(A_log, hv, flags));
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
// 1 & 2. Unified SSM Storage (FP32 / Scaled-INT16 / Native-FP16) & Recurrence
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

template <uint SSM_MODE>
static inline size_t gdn_ssm_f32_stride() {
    return (SSM_MODE == GDN_SSM_MODE_INT16) ? (kGdnSsmInt16Bytes / sizeof(float))
         : (SSM_MODE == GDN_SSM_MODE_FP16)  ? (kGdnSsmFp16Bytes / sizeof(float))
         : (size_t(kGdnHV) * size_t(kGdnDV) * size_t(kGdnDK));
}

static inline const device float* gdn_i16_scale_ptr(const device float* base, size_t sc_off) {
    return reinterpret_cast<const device float*>(reinterpret_cast<const device short*>(base) + kGdnSsmInt16QElems) + sc_off;
}
static inline device float* gdn_i16_scale_ptr_mut(device float* base, size_t sc_off) {
    return reinterpret_cast<device float*>(reinterpret_cast<device short*>(base) + kGdnSsmInt16QElems) + sc_off;
}

template <uint MODE> struct GdnSsmType { using T = float; using V4 = float4; };
template <> struct GdnSsmType<GDN_SSM_MODE_INT16> { using T = short; using V4 = short4; };
template <> struct GdnSsmType<GDN_SSM_MODE_FP16>  { using T = half;  using V4 = half4;  };

template <uint SSM_MODE>
struct GdnSsmReader {
    using T = typename GdnSsmType<SSM_MODE>::T;
    using V4 = typename GdnSsmType<SSM_MODE>::V4;
    V4 cur, nxt;
    float sc;

    inline void init(const device float* base, size_t off, size_t sc_off, uint lane) thread {
        const device T* p = reinterpret_cast<const device T*>(base) + off;
        cur = *reinterpret_cast<const device V4*>(p);
        nxt = *reinterpret_cast<const device V4*>(p + size_t(kGdnDK));
        if (SSM_MODE == GDN_SSM_MODE_INT16) sc = (lane < 8u) ? gdn_i16_scale_ptr(base, sc_off)[lane] : 0.0f;
    }

    inline float4 next(const device float* base, size_t off, uint r) thread {
        const float4 s = (SSM_MODE == GDN_SSM_MODE_INT16) ? (float4(cur) * simd_shuffle(sc, ushort(r))) : float4(cur);
        cur = nxt;
        if (r + 2u < 8u) nxt = *reinterpret_cast<const device V4*>(reinterpret_cast<const device T*>(base) + off + size_t(r + 2u) * size_t(kGdnDK));
        return s;
    }

    inline void copy_all(const device float* src, device float* dst, size_t off, size_t sc_off, uint lane) thread {
        const device T* ip = reinterpret_cast<const device T*>(src) + off;
        device T* op = reinterpret_cast<device T*>(dst) + off;
        *reinterpret_cast<device V4*>(op) = cur;
        *reinterpret_cast<device V4*>(op + size_t(kGdnDK)) = nxt;
        for (uint r = 2u; r < 8u; ++r) {
            *reinterpret_cast<device V4*>(op + size_t(r) * size_t(kGdnDK)) =
                *reinterpret_cast<const device V4*>(ip + size_t(r) * size_t(kGdnDK));
        }
        if (SSM_MODE == GDN_SSM_MODE_INT16 && lane < 8u) gdn_i16_scale_ptr_mut(dst, sc_off)[lane] = sc;
    }
};

template <uint SSM_MODE>
static inline void gdn_ssm_store_row(device float* dst, size_t off, uint r, uint lane, float4 s, thread float& sc_lane) {
    if (SSM_MODE == GDN_SSM_MODE_INT16) {
        float sc_out;
        *reinterpret_cast<device short4*>(reinterpret_cast<device short*>(dst) + off + size_t(r) * size_t(kGdnDK)) = gdn_quantize_row_i16(s, sc_out);
        if (lane == r) sc_lane = sc_out;
    } else if (SSM_MODE == GDN_SSM_MODE_FP16) {
        *reinterpret_cast<device half4*>(reinterpret_cast<device half*>(dst) + off + size_t(r) * size_t(kGdnDK)) = q4_clamp_h4(s);
    } else {
        *reinterpret_cast<device float4*>(dst + off + size_t(r) * size_t(kGdnDK)) = s;
    }
}

template <uint SSM_MODE>
static inline void gdn_ssm_flush_scale(device float* dst, size_t sc_off, uint lane, float sc_lane) {
    if (SSM_MODE == GDN_SSM_MODE_INT16 && lane < 8u) gdn_i16_scale_ptr_mut(dst, sc_off)[lane] = sc_lane;
}

static inline void gdn_step_f32(
    thread float4& s, float gt, float bt, float4 kv, float4 qv, threadgroup bfloat* tvy_slot, uint lane
) {
    const float v_val = float(*tvy_slot);
    s *= gt;
    const float delta = (v_val - simd_sum(gdn_dot4(s, kv))) * bt;
    s = fma(kv, delta, s);
    const float out_v = simd_sum(gdn_dot4(s, qv));
    if (lane == 0u) *tvy_slot = bfloat(out_v);
}

template <uint N, typename V>
struct GdnHoist {
    float g[N], b[N];
    V k[N], q[N];

    inline void load(uint S, uint lane, const threadgroup float* tg_g, const threadgroup bfloat* tg_beta,
                     const threadgroup bfloat* tk, const threadgroup bfloat* tq) thread {
        #pragma unroll
        for (uint t = 0u; t < N; ++t) {
            const bool active = (t == 0u) || (t < S);
            g[t] = active ? tg_g[t] : 0.0f;
            b[t] = active ? float(tg_beta[t]) : 0.0f;
            k[t] = active ? gdn_ld_tg_v4<V>(tk + t * kGdnDK + lane * 4u) : V(0);
            q[t] = active ? gdn_ld_tg_v4<V>(tq + t * kGdnDK + lane * 4u) : V(0);
        }
    }

    inline void apply(thread float4& s, uint S, uint dv, uint lane, threadgroup bfloat* tvy) const thread {
        #pragma unroll
        for (uint t = 0u; t < N; ++t) {
            if (t == 0u || t < S) {
                gdn_step_f32(s, g[t], b[t], gdn_as_f4(k[t]), gdn_as_f4(q[t]), &tvy[t * kGdnDV + dv], lane);
            }
        }
    }
};

template <bool SINGLE_STEP, bool WRITE_WINDOW, bool HAS_REPLAY>
static inline void gdn_stage1_qkv_task(
    uint task, uint S, uint hk, uint hv, uint lane, float l2_eps_f, float q_scale, bool do_write_win,
    const thread GdnSeqView& seq, const device bfloat* conv_w, device bfloat* conv_out, device bfloat* window_row,
    threadgroup bfloat* tq, threadgroup bfloat* tk, threadgroup bfloat* tv
) {
    const uint t = SINGLE_STEP ? 0u : (task / 3u);
    const uint kind = SINGLE_STEP ? task : (task % 3u);
    const bool is_q = (kind == 0u), is_k = (kind == 1u);
    const bool write_conv = !(is_q || is_k) || ((hv % kGdnHvPerHk) == 0u);
    const uint ch4 = gdn_channel_base(kind, hk, hv) + lane * 4u;

    bfloat activated[4];
    const bfloat l2acc = seq.conv4_silu<HAS_REPLAY>(conv_w, ch4, seq.k_rep + t, activated);

    if (write_conv) {
        if (WRITE_WINDOW && do_write_win) {
            *reinterpret_cast<device vec<bfloat, 4>*>(window_row + size_t(3u + t) * size_t(kGdnC) + ch4) =
                *reinterpret_cast<const device vec<bfloat, 4>*>(seq.proj + size_t(t) * seq.p_stride + ch4);
        }
        if (t == 0u) {
            if (WRITE_WINDOW && do_write_win) seq.copy_conv_rows<false>(window_row, 0u, ch4);
            seq.copy_conv_rows<HAS_REPLAY>(conv_out, seq.k_rep + S, ch4);
        }
    }

    if (is_q || is_k) {
        const vec<bfloat, 4> out4 = gdn_l2_norm4(activated, l2acc, l2_eps_f, is_q, q_scale);
        *reinterpret_cast<threadgroup vec<bfloat, 4>*>((is_q ? tq : tk) + t * kGdnDK + lane * 4u) = out4;
    } else {
        *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tv + t * kGdnDV + lane * 4u) =
            vec<bfloat, 4>(activated[0], activated[1], activated[2], activated[3]);
    }
}

static inline void gdn_stage1_replay_kv(
    uint keep, uint hk, uint hv, uint sg, uint lane, size_t r_stride, size_t b_off, size_t a_off,
    float l2_eps_f, uint flags, bool write_conv_out,
    const device bfloat* conv_snap, const device bfloat* r_proj, const device bfloat* conv_w,
    const device bfloat* A_log, const device bfloat* dt_bias, device bfloat* conv_out,
    threadgroup bfloat* tk, threadgroup bfloat* tv, threadgroup float* tg_g, threadgroup bfloat* tg_beta
) {
    const GdnSeqView seq = { conv_snap, nullptr, r_proj, r_stride, 0u };
    if (write_conv_out && sg == 0u && ((hv % kGdnHvPerHk) == 0u)) seq.copy_conv_rows<false>(conv_out, keep, hk * kGdnDK + lane * 4u);
    for (uint task = sg; task < 2u * keep; task += kGdnSimdgroups) {
        const uint t = task >> 1u;
        const bool is_k = ((task & 1u) == 0u);
        const bool write_conv = (!is_k) || ((hv % kGdnHvPerHk) == 0u);
        const uint ch4 = gdn_channel_base(is_k ? 1u : 2u, hk, hv) + lane * 4u;
        bfloat activated[4];
        const bfloat l2acc = seq.conv4_silu<false>(conv_w, ch4, t, activated);
        if (write_conv_out && t == 0u && write_conv) seq.copy_conv_rows<false>(conv_out, keep, ch4);
        if (is_k) *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u) = gdn_l2_norm4(activated, l2acc, l2_eps_f, false, 1.0f);
        else      *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tv + t * kGdnDV + lane * 4u) = vec<bfloat, 4>(activated[0], activated[1], activated[2], activated[3]);
    }
    if (sg == (kGdnSimdgroups - 1u) && lane < keep) gdn_load_gb_step(r_proj, r_stride, b_off, a_off, A_log, dt_bias, hv, flags, lane, tg_g, tg_beta);
}

static inline void gdn_stage1_save_compact_proj(
    uint S, uint sg, uint hv, uint lane, uint flags, size_t p_stride,
    const device bfloat* proj_row, device bfloat* saved_proj_row
) {
    if (((flags & GDN_FLAG_SKIP_SAVED_PROJ) != 0u) || S <= 1u) return;
    if (S <= 4u) {
        if (sg >= 12u && sg < 12u + (S - 1u)) gdn_save_compact_proj_step(proj_row, saved_proj_row, p_stride, sg - 12u, hv, lane);
    } else {
        // Assign from sg=14 downward so sg=0..1 (which handle 2 QKV tasks when S=6) are not double-loaded.
        if (sg <= 14u && (14u - sg) < (S - 1u)) {
            gdn_save_compact_proj_step(proj_row, saved_proj_row, p_stride, 14u - sg, hv, lane);
        }
    }
}

// 4-row interleaved FP32 SSM replay/verify helpers (0-ULP bit-exact, 4x simd_sum ILP, 4x fewer TG loads).
static inline void gdn_replay4_f32(
    thread float4& s0, thread float4& s1, thread float4& s2, thread float4& s3,
    uint k_rep, uint dv0, uint lane,
    const threadgroup bfloat* tk, const threadgroup bfloat* tv,
    const threadgroup float* tg_g, const threadgroup bfloat* tg_beta
) {
    for (uint tr = 0u; tr < k_rep; ++tr) {
        const float gt = tg_g[tr], bt = float(tg_beta[tr]);
        const float4 kv = q4_u16x4_to_f4(*reinterpret_cast<const threadgroup ushort4*>(tk + tr * kGdnDK + lane * 4u));
        const float4 vv = q4_u16x4_to_f4(*reinterpret_cast<const threadgroup ushort4*>(tv + tr * kGdnDV + dv0));
        s0 *= gt; s1 *= gt; s2 *= gt; s3 *= gt;
        const float d0 = (vv.x - simd_sum(gdn_dot4(s0, kv))) * bt;
        const float d1 = (vv.y - simd_sum(gdn_dot4(s1, kv))) * bt;
        const float d2 = (vv.z - simd_sum(gdn_dot4(s2, kv))) * bt;
        const float d3 = (vv.w - simd_sum(gdn_dot4(s3, kv))) * bt;
        s0 = fma(kv, d0, s0); s1 = fma(kv, d1, s1); s2 = fma(kv, d2, s2); s3 = fma(kv, d3, s3);
    }
}

static inline void gdn_verify4_f32(
    thread float4& s0, thread float4& s1, thread float4& s2, thread float4& s3,
    uint S, uint dv0, uint lane,
    const threadgroup float* tg_g, const threadgroup bfloat* tg_beta,
    const threadgroup bfloat* tk, const threadgroup bfloat* tq, threadgroup bfloat* tvy
) {
    for (uint t = 0u; t < S; ++t) {
        const float gt = tg_g[t], bt = float(tg_beta[t]);
        const float4 kv = q4_u16x4_to_f4(*reinterpret_cast<const threadgroup ushort4*>(tk + t * kGdnDK + lane * 4u));
        const float4 qv = q4_u16x4_to_f4(*reinterpret_cast<const threadgroup ushort4*>(tq + t * kGdnDK + lane * 4u));
        threadgroup bfloat* row = tvy + t * kGdnDV + dv0;
        const float4 vv = q4_u16x4_to_f4(*reinterpret_cast<const threadgroup ushort4*>(row));
        s0 *= gt; s1 *= gt; s2 *= gt; s3 *= gt;
        const float d0 = (vv.x - simd_sum(gdn_dot4(s0, kv))) * bt;
        const float d1 = (vv.y - simd_sum(gdn_dot4(s1, kv))) * bt;
        const float d2 = (vv.z - simd_sum(gdn_dot4(s2, kv))) * bt;
        const float d3 = (vv.w - simd_sum(gdn_dot4(s3, kv))) * bt;
        s0 = fma(kv, d0, s0); s1 = fma(kv, d1, s1); s2 = fma(kv, d2, s2); s3 = fma(kv, d3, s3);
        const float o0 = simd_sum(gdn_dot4(s0, qv)), o1 = simd_sum(gdn_dot4(s1, qv));
        const float o2 = simd_sum(gdn_dot4(s2, qv)), o3 = simd_sum(gdn_dot4(s3, qv));
        if (lane == 0u) {
            *reinterpret_cast<threadgroup bfloat4*>(row) = bfloat4(bfloat(o0), bfloat(o1), bfloat(o2), bfloat(o3));
        }
    }
}

// 4-row interleaved FP32-register SSM recurrence for FP16 storage (S=1..8):
// preloads all 8 half4 rows upfront, converts FP16->FP32 ONCE before the S-loop and
// clamps/converts FP32->FP16 ONCE at store (eliminates Sx per-step FP16 round-trips).
static inline void gdn_stage2_stream4_f16(
    thread GdnSsmReader<GDN_SSM_MODE_FP16>& rdr, uint S, uint sg, uint lane,
    const device float* state_in, device float* state_out, size_t sg_state_base,
    const threadgroup float* tg_g, const threadgroup bfloat* tg_beta,
    const threadgroup bfloat* tk, const threadgroup bfloat* tq, threadgroup bfloat* tvy
) {
    const device half* src_h = reinterpret_cast<const device half*>(state_in) + sg_state_base;
    device half* dst_h = reinterpret_cast<device half*>(state_out) + sg_state_base;
    const half4 h0 = rdr.cur, h1 = rdr.nxt;
    const half4 h2 = *reinterpret_cast<const device half4*>(src_h + 2ul * size_t(kGdnDK));
    const half4 h3 = *reinterpret_cast<const device half4*>(src_h + 3ul * size_t(kGdnDK));
    const half4 h4 = *reinterpret_cast<const device half4*>(src_h + 4ul * size_t(kGdnDK));
    const half4 h5 = *reinterpret_cast<const device half4*>(src_h + 5ul * size_t(kGdnDK));
    const half4 h6 = *reinterpret_cast<const device half4*>(src_h + 6ul * size_t(kGdnDK));
    const half4 h7 = *reinterpret_cast<const device half4*>(src_h + 7ul * size_t(kGdnDK));

    float4 s0 = float4(h0), s1 = float4(h1), s2 = float4(h2), s3 = float4(h3);
    gdn_verify4_f32(s0, s1, s2, s3, S, sg * 8u, lane, tg_g, tg_beta, tk, tq, tvy);
    *reinterpret_cast<device half4*>(dst_h + 0ul * size_t(kGdnDK)) = q4_clamp_h4(s0);
    *reinterpret_cast<device half4*>(dst_h + 1ul * size_t(kGdnDK)) = q4_clamp_h4(s1);
    *reinterpret_cast<device half4*>(dst_h + 2ul * size_t(kGdnDK)) = q4_clamp_h4(s2);
    *reinterpret_cast<device half4*>(dst_h + 3ul * size_t(kGdnDK)) = q4_clamp_h4(s3);

    s0 = float4(h4); s1 = float4(h5); s2 = float4(h6); s3 = float4(h7);
    gdn_verify4_f32(s0, s1, s2, s3, S, sg * 8u + 4u, lane, tg_g, tg_beta, tk, tq, tvy);
    *reinterpret_cast<device half4*>(dst_h + 4ul * size_t(kGdnDK)) = q4_clamp_h4(s0);
    *reinterpret_cast<device half4*>(dst_h + 5ul * size_t(kGdnDK)) = q4_clamp_h4(s1);
    *reinterpret_cast<device half4*>(dst_h + 6ul * size_t(kGdnDK)) = q4_clamp_h4(s2);
    *reinterpret_cast<device half4*>(dst_h + 7ul * size_t(kGdnDK)) = q4_clamp_h4(s3);
}

template <uint SSM_MODE, uint N, typename V>
static inline void gdn_stage2_hoist(
    thread GdnSsmReader<SSM_MODE>& rdr, uint S, uint sg, uint lane,
    const device float* state_in, device float* state_out, size_t sg_state_base,
    const threadgroup float* tg_g, const threadgroup bfloat* tg_beta,
    const threadgroup bfloat* tk, const threadgroup bfloat* tq, threadgroup bfloat* tvy, thread float& sc_out_lane
) {
    if (SSM_MODE == GDN_SSM_MODE_FP16) {
        gdn_stage2_stream4_f16(reinterpret_cast<thread GdnSsmReader<GDN_SSM_MODE_FP16>&>(rdr),
                               S, sg, lane, state_in, state_out, sg_state_base, tg_g, tg_beta, tk, tq, tvy);
        return;
    }
    if (N <= 4u) {
        GdnHoist<N, V> h;
        h.load(S, lane, tg_g, tg_beta, tk, tq);
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            float4 s = rdr.next(state_in, sg_state_base, r);
            h.apply(s, S, sg * 8u + r, lane, tvy);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r, lane, s, sc_out_lane);
        }
    } else {
        // 4-row streaming for S=5..8 in FP32/INT16: 0-ULP bit-exact, 4x ILP, 4x fewer TG loads.
        for (uint r = 0u; r < 8u; r += 4u) {
            float4 s0 = rdr.next(state_in, sg_state_base, r + 0u);
            float4 s1 = rdr.next(state_in, sg_state_base, r + 1u);
            float4 s2 = rdr.next(state_in, sg_state_base, r + 2u);
            float4 s3 = rdr.next(state_in, sg_state_base, r + 3u);
            gdn_verify4_f32(s0, s1, s2, s3, S, sg * 8u + r, lane, tg_g, tg_beta, tk, tq, tvy);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 0u, lane, s0, sc_out_lane);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 1u, lane, s1, sc_out_lane);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 2u, lane, s2, sc_out_lane);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 3u, lane, s3, sc_out_lane);
        }
    }
}

template <bool SINGLE_STEP, bool WRITE_WINDOW, uint SSM_MODE, bool SAVE_COMPACT_PROJ, uint MAX_S_HINT, bool HAS_REPLAY>
static inline void gdn_recurrent_core(
    const device bfloat* proj_row, const device bfloat* conv_in, const device bfloat* conv_w,
    const device bfloat* A_log, const device bfloat* dt_bias, const device float* state_in,
    const device bfloat* norm_w, device bfloat* conv_out, device bfloat* window_row,
    device float* state_out, device bfloat* out_row, device bfloat* saved_proj_row,
    const device bfloat* r_proj, device bfloat* conv_commit, device float* state_commit, uint k_rep,
    constant GdnVerifyParams& p,
    threadgroup bfloat* tq, threadgroup bfloat* tk, threadgroup bfloat* tvy,
    threadgroup float* tg_g, threadgroup bfloat* tg_beta,
    threadgroup bfloat* tk_rep, threadgroup bfloat* tv_rep, threadgroup float* tg_g_rep, threadgroup bfloat* tg_b_rep,
    uint hv, uint lane, uint sg
) {
    const uint S = SINGLE_STEP ? 1u : p.steps;
    const uint hk = hv / kGdnHvPerHk;
    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const float l2_eps_f = (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f;
    const bool do_write_win = WRITE_WINDOW && ((p.flags & GDN_FLAG_WRITE_CONV_WINDOW) != 0u);
    const bool write_commit = HAS_REPLAY && ((p.flags & GDN_FLAG_WRITE_COMMIT_STATE) != 0u) && (k_rep > 0u);
    const size_t sg_state_base = (size_t(hv) * size_t(kGdnDV) + size_t(sg * 8u)) * size_t(kGdnDK) + size_t(lane * 4u);
    const size_t sg_sc_base = size_t(hv) * size_t(kGdnDV) + size_t(sg * 8u);
    const GdnSeqView seq = { conv_in, r_proj, proj_row, p_stride, HAS_REPLAY ? k_rep : 0u };

    GdnSsmReader<SSM_MODE> rdr;
    rdr.init(state_in, sg_state_base, sg_sc_base, lane);

    if (HAS_REPLAY && k_rep > 0u) {
        gdn_stage1_replay_kv(
            k_rep, hk, hv, sg, lane, size_t(kGdnCompactProjDim), size_t(kGdnC), size_t(kGdnC + kGdnHV),
            l2_eps_f, p.flags, write_commit, conv_in, r_proj, conv_w, A_log, dt_bias, conv_commit,
            tk_rep, tv_rep, tg_g_rep, tg_b_rep);
    }

    if (!HAS_REPLAY && MAX_S_HINT <= 4u) {
        if (sg < 3u * S) gdn_stage1_qkv_task<SINGLE_STEP, WRITE_WINDOW, false>(sg, S, hk, hv, lane, l2_eps_f, p.q_scale, do_write_win, seq, conv_w, conv_out, window_row, tq, tk, tvy);
        if (SINGLE_STEP) {
            if (sg == 3u && lane == 0u) gdn_load_gb_step(proj_row, p_stride, kGdnBOff, kGdnAOff, A_log, dt_bias, hv, p.flags, 0u, tg_g, tg_beta);
        } else if (sg == (kGdnSimdgroups - 1u) && lane < S) {
            gdn_load_gb_step(proj_row, p_stride, kGdnBOff, kGdnAOff, A_log, dt_bias, hv, p.flags, lane, tg_g, tg_beta);
        } else if (SAVE_COMPACT_PROJ) {
            gdn_stage1_save_compact_proj(S, sg, hv, lane, p.flags, p_stride, proj_row, saved_proj_row);
        }
    } else {
        for (uint task = sg; task < 3u * S; task += kGdnSimdgroups) {
            gdn_stage1_qkv_task<false, WRITE_WINDOW, HAS_REPLAY>(task, S, hk, hv, lane, l2_eps_f, p.q_scale, do_write_win, seq, conv_w, conv_out, window_row, tq, tk, tvy);
        }
        if (sg == (kGdnSimdgroups - 1u) && lane < S) gdn_load_gb_step(proj_row, p_stride, kGdnBOff, kGdnAOff, A_log, dt_bias, hv, p.flags, lane, tg_g, tg_beta);
        if (SAVE_COMPACT_PROJ) gdn_stage1_save_compact_proj(S, sg, hv, lane, p.flags, p_stride, proj_row, saved_proj_row);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc_commit_lane = 0.0f, sc_out_lane = 0.0f;
    if (!HAS_REPLAY && SINGLE_STEP)           gdn_stage2_hoist<SSM_MODE, 1u, float4>(rdr, 1u, sg, lane, state_in, state_out, sg_state_base, tg_g, tg_beta, tk, tq, tvy, sc_out_lane);
    else if (!HAS_REPLAY && MAX_S_HINT == 2u) gdn_stage2_hoist<SSM_MODE, 2u, float4>(rdr, S, sg, lane, state_in, state_out, sg_state_base, tg_g, tg_beta, tk, tq, tvy, sc_out_lane);
    else if (!HAS_REPLAY && MAX_S_HINT == 4u) gdn_stage2_hoist<SSM_MODE, 4u, ushort4>(rdr, S, sg, lane, state_in, state_out, sg_state_base, tg_g, tg_beta, tk, tq, tvy, sc_out_lane);
    else if (!HAS_REPLAY)                     gdn_stage2_hoist<SSM_MODE, 8u, ushort4>(rdr, S, sg, lane, state_in, state_out, sg_state_base, tg_g, tg_beta, tk, tq, tvy, sc_out_lane);
    else if (SSM_MODE == GDN_SSM_MODE_FP16) {
        const device half* src_h = reinterpret_cast<const device half*>(state_in) + sg_state_base;
        device half* dst_h = reinterpret_cast<device half*>(state_out) + sg_state_base;
        device half* com_h = write_commit ? (reinterpret_cast<device half*>(state_commit) + sg_state_base) : nullptr;
        const half4 h0 = reinterpret_cast<thread GdnSsmReader<GDN_SSM_MODE_FP16>&>(rdr).cur;
        const half4 h1 = reinterpret_cast<thread GdnSsmReader<GDN_SSM_MODE_FP16>&>(rdr).nxt;
        const half4 h2 = *reinterpret_cast<const device half4*>(src_h + 2ul * size_t(kGdnDK));
        const half4 h3 = *reinterpret_cast<const device half4*>(src_h + 3ul * size_t(kGdnDK));
        const half4 h4 = *reinterpret_cast<const device half4*>(src_h + 4ul * size_t(kGdnDK));
        const half4 h5 = *reinterpret_cast<const device half4*>(src_h + 5ul * size_t(kGdnDK));
        const half4 h6 = *reinterpret_cast<const device half4*>(src_h + 6ul * size_t(kGdnDK));
        const half4 h7 = *reinterpret_cast<const device half4*>(src_h + 7ul * size_t(kGdnDK));

        float4 s0 = float4(h0), s1 = float4(h1), s2 = float4(h2), s3 = float4(h3);
        if (k_rep > 0u) {
            gdn_replay4_f32(s0, s1, s2, s3, k_rep, sg * 8u, lane, tk_rep, tv_rep, tg_g_rep, tg_b_rep);
            if (write_commit) {
                *reinterpret_cast<device half4*>(com_h + 0ul * size_t(kGdnDK)) = q4_clamp_h4(s0);
                *reinterpret_cast<device half4*>(com_h + 1ul * size_t(kGdnDK)) = q4_clamp_h4(s1);
                *reinterpret_cast<device half4*>(com_h + 2ul * size_t(kGdnDK)) = q4_clamp_h4(s2);
                *reinterpret_cast<device half4*>(com_h + 3ul * size_t(kGdnDK)) = q4_clamp_h4(s3);
            }
        }
        gdn_verify4_f32(s0, s1, s2, s3, S, sg * 8u, lane, tg_g, tg_beta, tk, tq, tvy);
        *reinterpret_cast<device half4*>(dst_h + 0ul * size_t(kGdnDK)) = q4_clamp_h4(s0);
        *reinterpret_cast<device half4*>(dst_h + 1ul * size_t(kGdnDK)) = q4_clamp_h4(s1);
        *reinterpret_cast<device half4*>(dst_h + 2ul * size_t(kGdnDK)) = q4_clamp_h4(s2);
        *reinterpret_cast<device half4*>(dst_h + 3ul * size_t(kGdnDK)) = q4_clamp_h4(s3);

        s0 = float4(h4); s1 = float4(h5); s2 = float4(h6); s3 = float4(h7);
        if (k_rep > 0u) {
            gdn_replay4_f32(s0, s1, s2, s3, k_rep, sg * 8u + 4u, lane, tk_rep, tv_rep, tg_g_rep, tg_b_rep);
            if (write_commit) {
                *reinterpret_cast<device half4*>(com_h + 4ul * size_t(kGdnDK)) = q4_clamp_h4(s0);
                *reinterpret_cast<device half4*>(com_h + 5ul * size_t(kGdnDK)) = q4_clamp_h4(s1);
                *reinterpret_cast<device half4*>(com_h + 6ul * size_t(kGdnDK)) = q4_clamp_h4(s2);
                *reinterpret_cast<device half4*>(com_h + 7ul * size_t(kGdnDK)) = q4_clamp_h4(s3);
            }
        }
        gdn_verify4_f32(s0, s1, s2, s3, S, sg * 8u + 4u, lane, tg_g, tg_beta, tk, tq, tvy);
        *reinterpret_cast<device half4*>(dst_h + 4ul * size_t(kGdnDK)) = q4_clamp_h4(s0);
        *reinterpret_cast<device half4*>(dst_h + 5ul * size_t(kGdnDK)) = q4_clamp_h4(s1);
        *reinterpret_cast<device half4*>(dst_h + 6ul * size_t(kGdnDK)) = q4_clamp_h4(s2);
        *reinterpret_cast<device half4*>(dst_h + 7ul * size_t(kGdnDK)) = q4_clamp_h4(s3);
    } else {
        for (uint r = 0u; r < 8u; r += 4u) {
            float4 s0 = rdr.next(state_in, sg_state_base, r + 0u);
            float4 s1 = rdr.next(state_in, sg_state_base, r + 1u);
            float4 s2 = rdr.next(state_in, sg_state_base, r + 2u);
            float4 s3 = rdr.next(state_in, sg_state_base, r + 3u);
            const uint dv0 = sg * 8u + r;
            if (HAS_REPLAY && k_rep > 0u) {
                gdn_replay4_f32(s0, s1, s2, s3, k_rep, dv0, lane, tk_rep, tv_rep, tg_g_rep, tg_b_rep);
                if (write_commit) {
                    gdn_ssm_store_row<SSM_MODE>(state_commit, sg_state_base, r + 0u, lane, s0, sc_commit_lane);
                    gdn_ssm_store_row<SSM_MODE>(state_commit, sg_state_base, r + 1u, lane, s1, sc_commit_lane);
                    gdn_ssm_store_row<SSM_MODE>(state_commit, sg_state_base, r + 2u, lane, s2, sc_commit_lane);
                    gdn_ssm_store_row<SSM_MODE>(state_commit, sg_state_base, r + 3u, lane, s3, sc_commit_lane);
                }
            }
            gdn_verify4_f32(s0, s1, s2, s3, S, dv0, lane, tg_g, tg_beta, tk, tq, tvy);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 0u, lane, s0, sc_out_lane);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 1u, lane, s1, sc_out_lane);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 2u, lane, s2, sc_out_lane);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 3u, lane, s3, sc_out_lane);
        }
    }
    if (write_commit) gdn_ssm_flush_scale<SSM_MODE>(state_commit, sg_sc_base, lane, sc_commit_lane);
    gdn_ssm_flush_scale<SSM_MODE>(state_out, sg_sc_base, lane, sc_out_lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < S) {
        const uint t = SINGLE_STEP ? 0u : sg;
        const size_t base = (size_t(t) * size_t(kGdnHV) + size_t(hv)) * size_t(kGdnDV) + size_t(lane) * 4u;
        const size_t z_base = size_t(t) * p_stride + size_t(kGdnZOff) + size_t(hv) * size_t(kGdnDV) + size_t(lane) * 4u;
        gdn_norm_gate_v4(
            *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tvy + t * kGdnDV + lane * 4u),
            *reinterpret_cast<const device vec<bfloat, 4>*>(proj_row + z_base),
            *reinterpret_cast<const device vec<bfloat, 4>*>(norm_w + lane * 4u),
            out_row + base, p.norm_eps, (p.flags & GDN_FLAG_SILU_GATE) != 0u);
    }
}

template <uint SSM_MODE>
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
    const uint B = (p.batch != 0u) ? p.batch : 1u, batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV;
    if (batch_row >= B) return;
    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const size_t ssm_stride = gdn_ssm_f32_stride<SSM_MODE>();
    alignas(16) threadgroup bfloat tq[kGdnDK], tk[kGdnDK], tvy[kGdnDV];
    threadgroup bfloat tg_beta[1];
    threadgroup float tg_g[1];
    gdn_recurrent_core<true, false, SSM_MODE, false, 1u, false>(
        proj + size_t(batch_row) * p_stride, conv_state + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC),
        conv_w, A_log, dt_bias, state_in + size_t(batch_row) * ssm_stride, norm_w,
        conv_out + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC), nullptr,
        state_out + size_t(batch_row) * ssm_stride, out + size_t(batch_row) * size_t(kGdnZDim), nullptr,
        nullptr, nullptr, nullptr, 0u, p, tq, tk, tvy, tg_g, tg_beta, nullptr, nullptr, nullptr, nullptr, hv, lane, sg);
}

#define GDN_DECODE_STEP(NAME, MODE) \
    template [[host_name(#NAME)]] kernel void gdn_batch_decode_step_t<MODE>( \
        GDN_P4(const device bfloat*), const device bfloat*, const device float*, const device bfloat*, \
        device bfloat*, device float*, device bfloat*, constant GdnVerifyParams&, uint, uint, uint3);
GDN_INST3(GDN_DECODE_STEP, qwen4_gdn_batch_decode_step)
#undef GDN_DECODE_STEP

template <uint SSM_MODE>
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
    const uint B = (p.batch != 0u) ? p.batch : 1u, batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV;
    if (batch_row >= B || batch_row >= 4u) return;
    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    device float* ssm = gdn_pick4(batch_row, ssm0, ssm1, ssm2, ssm3);
    alignas(16) threadgroup bfloat tq[kGdnDK], tk[kGdnDK], tvy[kGdnDV];
    threadgroup bfloat tg_beta[1];
    threadgroup float tg_g[1];
    gdn_recurrent_core<true, false, SSM_MODE, false, 1u, false>(
        proj + size_t(batch_row) * p_stride, gdn_pick4(batch_row, conv_in0, conv_in1, conv_in2, conv_in3),
        conv_w, A_log, dt_bias, ssm, norm_w, gdn_pick4(batch_row, conv_out0, conv_out1, conv_out2, conv_out3), nullptr,
        ssm, out + size_t(batch_row) * size_t(kGdnZDim), nullptr,
        nullptr, nullptr, nullptr, 0u, p, tq, tk, tvy, tg_g, tg_beta, nullptr, nullptr, nullptr, nullptr, hv, lane, sg);
}

#define GDN_DECODE_MULTI(NAME, MODE) \
    template [[host_name(#NAME)]] kernel void gdn_batch_decode_step_multi_t<MODE>( \
        GDN_P4(const device bfloat*), const device bfloat*, device bfloat*, \
        GDN_P4(const device bfloat*), GDN_P4(device bfloat*), GDN_P4(device float*), \
        constant GdnVerifyParams&, uint, uint, uint3);
GDN_INST3(GDN_DECODE_MULTI, qwen4_gdn_batch_decode_step_multi)
#undef GDN_DECODE_MULTI

template <uint SSM_MODE>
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
    const uint B = (p.batch != 0u) ? p.batch : 1u, batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV, S = p.steps;
    if (batch_row >= B || S == 0u || S > kGdnMaxVerifySteps) return;
    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const size_t ssm_stride = gdn_ssm_f32_stride<SSM_MODE>();
    alignas(16) threadgroup bfloat tq[kGdnMaxVerifySteps * kGdnDK], tk[kGdnMaxVerifySteps * kGdnDK], tvy[kGdnMaxVerifySteps * kGdnDV];
    threadgroup bfloat tg_beta[kGdnMaxVerifySteps];
    threadgroup float tg_g[kGdnMaxVerifySteps];
    gdn_recurrent_core<false, true, SSM_MODE, false, 8u, false>(
        proj + size_t(batch_row) * size_t(S) * p_stride,
        conv_state + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC),
        conv_w, A_log, dt_bias, state_in + size_t(batch_row) * ssm_stride, norm_w,
        conv_out + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC),
        window + size_t(batch_row) * size_t(kGdnConvKeep + S) * size_t(kGdnC),
        state_out + size_t(batch_row) * ssm_stride, out + size_t(batch_row) * size_t(S) * size_t(kGdnZDim), nullptr,
        nullptr, nullptr, nullptr, 0u, p, tq, tk, tvy, tg_g, tg_beta, nullptr, nullptr, nullptr, nullptr, hv, lane, sg);
}

#define GDN_VERIFY_STEP(NAME, MODE) \
    template [[host_name(#NAME)]] kernel void gdn_batch_verify_step_t<MODE>( \
        GDN_P4(const device bfloat*), const device bfloat*, const device float*, const device bfloat*, \
        device bfloat*, device bfloat*, device float*, device bfloat*, constant GdnVerifyParams&, uint, uint, uint3);
GDN_INST3(GDN_VERIFY_STEP, qwen4_gdn_batch_verify_step)
#undef GDN_VERIFY_STEP

template <uint MAX_S, uint SSM_MODE>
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
    const uint B = (p.batch != 0u) ? p.batch : 1u, batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV, S = p.steps;
    if (batch_row >= B || batch_row >= 4u || S == 0u || S > MAX_S) return;
    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    alignas(16) threadgroup bfloat tq[MAX_S * kGdnDK], tk[MAX_S * kGdnDK], tvy[MAX_S * kGdnDV];
    threadgroup bfloat tg_beta[MAX_S];
    threadgroup float tg_g[MAX_S];
    gdn_recurrent_core<false, false, SSM_MODE, true, MAX_S, false>(
        proj + size_t(batch_row) * size_t(S) * p_stride,
        gdn_pick4(batch_row, conv_in0, conv_in1, conv_in2, conv_in3), conv_w, A_log, dt_bias,
        gdn_pick4(batch_row, ssm_in0, ssm_in1, ssm_in2, ssm_in3), norm_w,
        gdn_pick4(batch_row, conv_out0, conv_out1, conv_out2, conv_out3),
        gdn_pick4(batch_row, win_out0, win_out1, win_out2, win_out3),
        gdn_pick4(batch_row, ssm_out0, ssm_out1, ssm_out2, ssm_out3),
        out + size_t(batch_row) * size_t(S) * size_t(kGdnZDim),
        gdn_pick4(batch_row, saved0, saved1, saved2, saved3),
        nullptr, nullptr, nullptr, 0u, p, tq, tk, tvy, tg_g, tg_beta, nullptr, nullptr, nullptr, nullptr, hv, lane, sg);
}

#define GDN_VERIFY_MULTI_S(NAME, MAX_S, MODE) \
    template [[host_name(#NAME)]] kernel void gdn_batch_verify_step_multi<MAX_S, MODE>( \
        GDN_P4(const device bfloat*), const device bfloat*, device bfloat*, \
        GDN_P4(const device bfloat*), GDN_P4(const device float*), GDN_P4(device bfloat*), \
        GDN_P4(device bfloat*), GDN_P4(device float*), GDN_P4(device bfloat*), \
        constant GdnVerifyParams&, uint, uint, uint3);
#define GDN_VM2(NAME, MODE) GDN_VERIFY_MULTI_S(NAME, 2u, MODE)
#define GDN_VM4(NAME, MODE) GDN_VERIFY_MULTI_S(NAME, 4u, MODE)
#define GDN_VM6(NAME, MODE) GDN_VERIFY_MULTI_S(NAME, 6u, MODE)
#define GDN_VM8(NAME, MODE) GDN_VERIFY_MULTI_S(NAME, 8u, MODE)
GDN_INST3(GDN_VM2, qwen4_gdn_batch_verify_step_multi_s2)
GDN_INST3(GDN_VM4, qwen4_gdn_batch_verify_step_multi_s4)
GDN_INST3(GDN_VM6, qwen4_gdn_batch_verify_step_multi_s6)
GDN_INST3(GDN_VM8, qwen4_gdn_batch_verify_step_multi)
#undef GDN_VM2
#undef GDN_VM4
#undef GDN_VM6
#undef GDN_VM8
#undef GDN_VERIFY_MULTI_S

// ============================================================================
// 2b. Fused Rollback-Replay-Prologue + Verify/Decode (`B=1..4`, `k_rep=0..8`, `S=1..8`)
// ============================================================================

template <uint SSM_MODE>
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
    device bfloat* conv_commit_all [[buffer(26)]], device bfloat* conv_out_all [[buffer(27)]],
    device bfloat* saved_proj_all [[buffer(28)]], constant uint4& replay_keeps [[buffer(29)]],
    constant GdnVerifyParams& p [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint B = (p.batch != 0u) ? p.batch : 1u, batch_row = tgid.z / kGdnHV, hv = tgid.z % kGdnHV, S = p.steps;
    if (batch_row >= B || batch_row >= 4u || S == 0u || S > kGdnMaxVerifySteps) return;
    const uint k_rep = replay_keeps[batch_row];
    if (k_rep > kGdnMaxVerifySteps) return;

    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    alignas(16) threadgroup bfloat tk_rep[kGdnMaxVerifySteps * kGdnDK];
    alignas(16) threadgroup bfloat tv_rep[kGdnMaxVerifySteps * kGdnDV];
    threadgroup bfloat tg_b_rep[kGdnMaxVerifySteps];
    threadgroup float tg_g_rep[kGdnMaxVerifySteps];
    alignas(16) threadgroup bfloat tq[kGdnMaxVerifySteps * kGdnDK], tk[kGdnMaxVerifySteps * kGdnDK], tvy[kGdnMaxVerifySteps * kGdnDV];
    threadgroup bfloat tg_beta[kGdnMaxVerifySteps];
    threadgroup float tg_g[kGdnMaxVerifySteps];

    gdn_recurrent_core<false, false, SSM_MODE, true, 8u, true>(
        proj + size_t(batch_row) * size_t(S) * p_stride,
        gdn_pick4(batch_row, conv_in0, conv_in1, conv_in2, conv_in3), conv_w, A_log, dt_bias,
        gdn_pick4(batch_row, ssm_in0, ssm_in1, ssm_in2, ssm_in3), norm_w,
        conv_out_all + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC), nullptr,
        gdn_pick4(batch_row, ssm_out0, ssm_out1, ssm_out2, ssm_out3),
        out + size_t(batch_row) * size_t(S) * size_t(kGdnZDim),
        saved_proj_all + size_t(batch_row) * size_t(S > 1u ? (S - 1u) : 0u) * size_t(kGdnCompactProjDim),
        gdn_pick4(batch_row, rproj0, rproj1, rproj2, rproj3),
        conv_commit_all + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC),
        gdn_pick4(batch_row, ssm_commit0, ssm_commit1, ssm_commit2, ssm_commit3), k_rep,
        p, tq, tk, tvy, tg_g, tg_beta, tk_rep, tv_rep, tg_g_rep, tg_b_rep, hv, lane, sg);
}

#define GDN_VERIFY_REPLAY_PROLOGUE(NAME, MODE) \
    template [[host_name(#NAME)]] kernel void gdn_batch_verify_step_replay_prologue_t<MODE>( \
        GDN_P4(const device bfloat*), const device bfloat*, device bfloat*, \
        GDN_P4(const device bfloat*), GDN_P4(const device float*), GDN_P4(device float*), \
        GDN_P4(device float*), GDN_P4(const device bfloat*), \
        device bfloat*, device bfloat*, device bfloat*, constant uint4&, constant GdnVerifyParams&, uint, uint, uint3);
GDN_INST3(GDN_VERIFY_REPLAY_PROLOGUE, qwen4_gdn_batch_verify_step_replay_prologue)
#undef GDN_VERIFY_REPLAY_PROLOGUE

// ============================================================================
// 3. qwen4_gdn_verify_replay_single{,_i16,_f16} (sg=16, 512 threads)
// ============================================================================

template <uint SSM_MODE>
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
    const size_t sg_state_base = (size_t(hv) * size_t(kGdnDV) + size_t(sg * 8u)) * size_t(kGdnDK) + size_t(lane * 4u);
    const size_t sg_sc_base = size_t(hv) * size_t(kGdnDV) + size_t(sg * 8u);

    GdnSsmReader<SSM_MODE> rdr;
    rdr.init(state_snap, sg_state_base, sg_sc_base, lane);

    if (keep == 0u) {
        if (sg < 3u && ((sg == 2u) || ((hv % kGdnHvPerHk) == 0u))) {
            const GdnSeqView seq = { conv_snap, nullptr, proj, p_stride, 0u };
            seq.copy_conv_rows<false>(conv_out, 0u, gdn_channel_base(sg, hk, hv) + lane * 4u);
        }
        rdr.copy_all(state_snap, state_out, sg_state_base, sg_sc_base, lane);
        return;
    }

    alignas(16) threadgroup bfloat tk[kGdnMaxVerifySteps * kGdnDK];
    alignas(16) threadgroup bfloat tv[kGdnMaxVerifySteps * kGdnDV];
    threadgroup bfloat tg_beta[kGdnMaxVerifySteps];
    threadgroup float tg_g[kGdnMaxVerifySteps];
    gdn_stage1_replay_kv(
        keep, hk, hv, sg, lane, p_stride, b_off, b_off + size_t(kGdnHV),
        (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f, p.flags, true,
        conv_snap, proj, conv_w, A_log, dt_bias, conv_out, tk, tv, tg_g, tg_beta);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc_out_lane = 0.0f;
    if (SSM_MODE == GDN_SSM_MODE_FP16) {
        const device half* src_h = reinterpret_cast<const device half*>(state_snap) + sg_state_base;
        device half* dst_h = reinterpret_cast<device half*>(state_out) + sg_state_base;
        const half4 h0 = reinterpret_cast<thread GdnSsmReader<GDN_SSM_MODE_FP16>&>(rdr).cur;
        const half4 h1 = reinterpret_cast<thread GdnSsmReader<GDN_SSM_MODE_FP16>&>(rdr).nxt;
        const half4 h2 = *reinterpret_cast<const device half4*>(src_h + 2ul * size_t(kGdnDK));
        const half4 h3 = *reinterpret_cast<const device half4*>(src_h + 3ul * size_t(kGdnDK));
        const half4 h4 = *reinterpret_cast<const device half4*>(src_h + 4ul * size_t(kGdnDK));
        const half4 h5 = *reinterpret_cast<const device half4*>(src_h + 5ul * size_t(kGdnDK));
        const half4 h6 = *reinterpret_cast<const device half4*>(src_h + 6ul * size_t(kGdnDK));
        const half4 h7 = *reinterpret_cast<const device half4*>(src_h + 7ul * size_t(kGdnDK));

        float4 s0 = float4(h0), s1 = float4(h1), s2 = float4(h2), s3 = float4(h3);
        gdn_replay4_f32(s0, s1, s2, s3, keep, sg * 8u, lane, tk, tv, tg_g, tg_beta);
        *reinterpret_cast<device half4*>(dst_h + 0ul * size_t(kGdnDK)) = q4_clamp_h4(s0);
        *reinterpret_cast<device half4*>(dst_h + 1ul * size_t(kGdnDK)) = q4_clamp_h4(s1);
        *reinterpret_cast<device half4*>(dst_h + 2ul * size_t(kGdnDK)) = q4_clamp_h4(s2);
        *reinterpret_cast<device half4*>(dst_h + 3ul * size_t(kGdnDK)) = q4_clamp_h4(s3);

        s0 = float4(h4); s1 = float4(h5); s2 = float4(h6); s3 = float4(h7);
        gdn_replay4_f32(s0, s1, s2, s3, keep, sg * 8u + 4u, lane, tk, tv, tg_g, tg_beta);
        *reinterpret_cast<device half4*>(dst_h + 4ul * size_t(kGdnDK)) = q4_clamp_h4(s0);
        *reinterpret_cast<device half4*>(dst_h + 5ul * size_t(kGdnDK)) = q4_clamp_h4(s1);
        *reinterpret_cast<device half4*>(dst_h + 6ul * size_t(kGdnDK)) = q4_clamp_h4(s2);
        *reinterpret_cast<device half4*>(dst_h + 7ul * size_t(kGdnDK)) = q4_clamp_h4(s3);
    } else {
        for (uint r = 0u; r < 8u; r += 4u) {
            float4 s0 = rdr.next(state_snap, sg_state_base, r + 0u);
            float4 s1 = rdr.next(state_snap, sg_state_base, r + 1u);
            float4 s2 = rdr.next(state_snap, sg_state_base, r + 2u);
            float4 s3 = rdr.next(state_snap, sg_state_base, r + 3u);
            gdn_replay4_f32(s0, s1, s2, s3, keep, sg * 8u + r, lane, tk, tv, tg_g, tg_beta);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 0u, lane, s0, sc_out_lane);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 1u, lane, s1, sc_out_lane);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 2u, lane, s2, sc_out_lane);
            gdn_ssm_store_row<SSM_MODE>(state_out, sg_state_base, r + 3u, lane, s3, sc_out_lane);
        }
    }
    gdn_ssm_flush_scale<SSM_MODE>(state_out, sg_sc_base, lane, sc_out_lane);
}

// ============================================================================
// 3b. Zero-Blit 128-bit Compute Copy of GDN Conv/Saved-Proj States (`B <= 4`)
//     Runs inside the active compute encoder (overlapping with `out_proj`),
//     eliminating Compute <-> Blit encoder breaks on all 30 GDN layers.
// ============================================================================

struct alignas(16) GdnCopyParams {
    uint32_t batch, commit_mask, out_mask, saved_u4;
};
static_assert(sizeof(GdnCopyParams) == 16u, "GdnCopyParams must be 16 bytes");

kernel void qwen4_gdn_copy_states(
    const device uint4* src_commit [[buffer(0)]],
    const device uint4* src_out    [[buffer(1)]],
    const device uint4* src_saved  [[buffer(2)]],
    device uint4* dc0 [[buffer(3)]],  device uint4* dc1 [[buffer(4)]],
    device uint4* dc2 [[buffer(5)]],  device uint4* dc3 [[buffer(6)]],
    device uint4* do0 [[buffer(7)]],  device uint4* do1 [[buffer(8)]],
    device uint4* do2 [[buffer(9)]],  device uint4* do3 [[buffer(10)]],
    device uint4* ds0 [[buffer(11)]], device uint4* ds1 [[buffer(12)]],
    device uint4* ds2 [[buffer(13)]], device uint4* ds3 [[buffer(14)]],
    constant GdnCopyParams& p [[buffer(15)]],
    uint2 gid [[thread_position_in_grid]]
) {
    constexpr uint CONV_U4 = (kGdnConvKeep * kGdnC * 2u) / 16u; // 3072
    const uint lane = gid.y;
    if (lane >= p.batch || lane >= 4u) return;
    const uint idx = gid.x;
    const uint bit = 1u << lane;
    if (idx < CONV_U4) {
        const size_t src_off = size_t(lane) * size_t(CONV_U4) + size_t(idx);
        if ((p.commit_mask & bit) != 0u) gdn_pick4(lane, dc0, dc1, dc2, dc3)[idx] = src_commit[src_off];
        if ((p.out_mask    & bit) != 0u) gdn_pick4(lane, do0, do1, do2, do3)[idx] = src_out[src_off];
    }
    if (idx < p.saved_u4) {
        const size_t src_off = size_t(lane) * size_t(p.saved_u4) + size_t(idx);
        gdn_pick4(lane, ds0, ds1, ds2, ds3)[idx] = src_saved[src_off];
    }
}

#define GDN_VERIFY_REPLAY(NAME, MODE) \
    template [[host_name(#NAME)]] kernel void gdn_verify_replay_single_t<MODE>( \
        GDN_P4(const device bfloat*), const device bfloat*, const device float*, \
        device bfloat*, device float*, constant GdnVerifyParams&, uint, uint, uint3);
GDN_INST3(GDN_VERIFY_REPLAY, qwen4_gdn_verify_replay_single)
#undef GDN_VERIFY_REPLAY
#undef GDN_INST3
#undef GDN_P4

// ============================================================================
// 4 & 4b. Prefill Prework & Standalone g/beta
// ============================================================================

// Sliding-window prefill prework: 4 SGs/TG x 8 tokens/SG = 32 tokens/TG (0-ULP bit-exact, ~3x fewer qkv loads, 8x fewer conv_w loads).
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
    const GdnSeqView seq = { conv_state, nullptr, qkv, qkv_stride, 0u };
    const float l2_eps_f = (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f;
    const float a_log_f = (!is_q && !is_k && lane == 0u) ? gdn_load_a_log(A_log, head, p.flags) : 0.0f;
    const bfloat dt_b = (!is_q && !is_k && lane == 0u) ? dt_bias[head] : bfloat(0.0f);

    vec<bfloat, 4> w[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) w[i] = *reinterpret_cast<const device vec<bfloat, 4>*>(conv_w + (ch4 + i) * 4u);

    vec<bfloat, 4> x0 = seq.ld4<false>(ch4, t_start);
    vec<bfloat, 4> x1 = seq.ld4<false>(ch4, t_start + 1u);
    vec<bfloat, 4> x2 = seq.ld4<false>(ch4, t_start + 2u);

    if (L < kGdnConvKeep && t_start == 0u) {
        for (uint old_row = 0u; old_row < (kGdnConvKeep - L); ++old_row) {
            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out + size_t(old_row) * size_t(kGdnC) + ch4) =
                *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state + size_t(old_row + L) * size_t(kGdnC) + ch4);
        }
    }

    const uint t_end = min(L, t_start + 8u);
    for (uint row = t_start; row < t_end; ++row) {
        const vec<bfloat, 4> x3 = *reinterpret_cast<const device vec<bfloat, 4>*>(qkv + size_t(row) * qkv_stride + ch4);
        bfloat activated[4];
        bfloat l2acc = bfloat(0.0f);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            float acc = 0.0f;
            acc += float(x0[i]) * float(w[i].x);
            acc += float(x1[i]) * float(w[i].y);
            acc += float(x2[i]) * float(w[i].z);
            acc += float(x3[i]) * float(w[i].w);
            const bfloat act = q4_silu_bf16(bfloat(acc));
            activated[i] = act;
            l2acc = bfloat(float(l2acc) + float(bfloat(float(act) * float(act))));
        }
        x0 = x1; x1 = x2; x2 = x3;

        if (is_q || is_k) {
            const size_t out_base = (size_t(row) * size_t(kGdnHK) + size_t(head)) * size_t(kGdnDK) + size_t(lane) * 4u;
            *reinterpret_cast<device vec<bfloat, 4>*>((is_q ? q_out : k_out) + out_base) =
                gdn_l2_norm4(activated, l2acc, l2_eps_f, is_q, p.q_scale);
        } else {
            const size_t out_base = (size_t(row) * size_t(kGdnHV) + size_t(head)) * size_t(kGdnDV) + size_t(lane) * 4u;
            *reinterpret_cast<device vec<bfloat, 4>*>(v_out + out_base) = vec<bfloat, 4>(activated[0], activated[1], activated[2], activated[3]);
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

kernel void qwen4_gdn_compute_g_beta(
    const device bfloat* b_in [[buffer(0)]], const device bfloat* a_in [[buffer(1)]],
    const device bfloat* A_log [[buffer(2)]], const device bfloat* dt_bias [[buffer(3)]],
    device float* g_out [[buffer(4)]], device bfloat* beta_out [[buffer(5)]],
    constant GdnVerifyParams& p [[buffer(6)]],
    uint hv [[thread_index_in_simdgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint row = tgid.y;
    if (row >= p.steps || hv >= kGdnHV) return;
    const size_t ba_off = size_t(row) * size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnHV) + size_t(hv);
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

    // 6 KiB total TG memory (5 TGs/core on Apple7): k_s is reused for c_s in Phase 2, zero stack spills, fast compile.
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

    // Load-balanced row assignment across 4 SGs (34 dots each), 2x unrolled for simd_sum ILP.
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

// Keep all threadgroup_barrier()s exact for cos=1.000000 on gdn_prefill64.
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
    const size_t row_off = (size_t(hv) * size_t(kGdnDV) + size_t(dv_sg)) * size_t(kGdnDK);
    const size_t sc_off = size_t(hv) * size_t(kGdnDV) + size_t(dv_sg);
    const bool ssm_i16 = (p.flags & GDN_WY_FLAG_SSM_INT16) != 0u;
    const bool ssm_f16 = (p.flags & GDN_WY_FLAG_SSM_FP16) != 0u;
    simdgroup_float8x8 s_mat[16];

    if ((p.flags & GDN_WY_FLAG_HAS_INIT_STATE) != 0u) {
        if (ssm_i16 || ssm_f16) {
            if (ssm_i16) {
                const device float* st_b = state_in + size_t(b_idx) * gdn_ssm_f32_stride<GDN_SSM_MODE_INT16>();
                const device short* q_in = reinterpret_cast<const device short*>(st_b) + row_off;
                const float sc_lane = (lane < 8u) ? gdn_i16_scale_ptr(st_b, sc_off)[lane] : 0.0f;
                for (uint r = 0u; r < 8u; ++r) {
                    *reinterpret_cast<threadgroup float4*>(tg_ssm_rows + r * 128u + lane * 4u) =
                        float4(*reinterpret_cast<const device short4*>(q_in + size_t(r) * size_t(kGdnDK) + size_t(lane) * 4u)) * simd_shuffle(sc_lane, ushort(r));
                }
            } else {
                const device half* h_in = reinterpret_cast<const device half*>(state_in) + s_head + size_t(dv_sg) * size_t(kGdnDK);
                for (uint r = 0u; r < 8u; ++r) {
                    *reinterpret_cast<threadgroup float4*>(tg_ssm_rows + r * 128u + lane * 4u) =
                        float4(*reinterpret_cast<const device half4*>(h_in + size_t(r) * size_t(kGdnDK) + size_t(lane) * 4u));
                }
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
                const uint4 qr = *reinterpret_cast<const device uint4*>(q_b + qko);
                kd[0] = q4_u16x4_to_f4(as_type<ushort4>(kr.xy));
                kd[1] = q4_u16x4_to_f4(as_type<ushort4>(kr.zw));
                qd[0] = q4_u16x4_to_f4(as_type<ushort4>(qr.xy));
                qd[1] = q4_u16x4_to_f4(as_type<ushort4>(qr.zw));
            } else {
                kd[0] = float4(0.0f); kd[1] = float4(0.0f);
                qd[0] = float4(0.0f); qd[1] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 o0, o1, m0, m1;
        gdn_wy_smat_dot16_dual(s_mat, smem.q_s, k_s, o0, o1, m0, m1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 256u; idx += 128u) {
            smem.cyw.c_s[idx >> 4u][idx & 15u] = sol[idx];
            smem.cyw.y_s[idx >> 4u][idx & 15u] = sol[256u + idx];
        }
        gdn_wy_store_pair16(o0, o1, my_w0);
        gdn_wy_store_pair16(m0, m1, my_w1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced 64-bit bfloat4 V reads: 2 lanes per token t read dv_sg + 0..3 and dv_sg + 4..7.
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

    if (ssm_i16 || ssm_f16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) simdgroup_store(s_mat[c], tg_ssm_rows + c * 8u, kGdnDK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float* st_b = state_out + size_t(b_idx) * (ssm_i16 ? gdn_ssm_f32_stride<GDN_SSM_MODE_INT16>() : gdn_ssm_f32_stride<GDN_SSM_MODE_FP16>());
        float sc_lane = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            const float4 s = *reinterpret_cast<const threadgroup float4*>(tg_ssm_rows + r * 128u + lane * 4u);
            if (ssm_i16) gdn_ssm_store_row<GDN_SSM_MODE_INT16>(st_b, row_off + size_t(lane) * 4u, r, lane, s, sc_lane);
            else         gdn_ssm_store_row<GDN_SSM_MODE_FP16>(st_b, row_off + size_t(lane) * 4u, r, lane, s, sc_lane);
        }
        if (ssm_i16) gdn_ssm_flush_scale<GDN_SSM_MODE_INT16>(st_b, sc_off, lane, sc_lane);
    } else {
        device float* st_out = state_out + s_head + size_t(dv_sg) * size_t(kGdnDK);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) simdgroup_store(s_mat[c], st_out + size_t(c) * 8u, kGdnDK);
    }
}

// ============================================================================
// 7. qwen4_gdn_prefill_norm_gate
// ============================================================================

// 4 SGs/TG x 4 tokens/SG = 16 tokens/TG, hoisting norm_w once per SG (0-ULP bit-exact).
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
