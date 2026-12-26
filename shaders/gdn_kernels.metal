// SPDX-License-Identifier: Apache-2.0
//
// Standalone Metal 3.1 Gated DeltaNet (GDN) kernels for Qwen4-35B-A3B:
//   1. qwen4_gdn_batch_decode_step    - 1-launch batched decode (B >= 1, S = 1)
//   2. qwen4_gdn_batch_verify_step    - 1-launch batched verify (B >= 1, S = 1..8) + conv window
//   3. qwen4_gdn_verify_replay_single - single-sequence deferred rollback replay (keep = 0..8)
//   4. qwen4_gdn_prefill_prework      - prefill conv1d + SiLU + L2 Q/K + V + conv_out + fused g/beta
//   4b. qwen4_gdn_compute_g_beta      - standalone FP32 decay g & BF16 beta gate computation
//   5. qwen4_gdn_wy_solve16           - OXIL WY Block-16 intra-block triangular solve
//   6. qwen4_gdn_wy_scan16            - OXIL WY Block-16 FP32 simdgroup_float8x8 state scan
//   7. qwen4_gdn_prefill_norm_gate    - 1-centered RMSNorm * FP32 sigmoid(z)
//
// Uses canonical `GdnVerifyParams` (48 B) and `GdnWyParams` (32 B) from `common.h`.
// All file-local helpers, constants, and types are `gdn_`/`kGdn`/`GDN_`/`Gdn`-prefixed
// so this file compiles both standalone (with `common.h`) and concatenated into a single
// unified MSL compilation unit alongside all sibling `.metal` shaders.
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

// ============================================================================
// Qwen4-35B-A3B GDN Constants & Flag Extensions (aligned with common.h)
// ============================================================================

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
constant constexpr uint kGdnSimdgroups     = 8u;                 // 8 SGs (256 threads, 16 rows/SG)
constant constexpr uint kGdnRowsPerSg      = kGdnDV / kGdnSimdgroups; // 16u
constant constexpr uint kGdnThreads        = kGdnSimdgroups * 32u;    // 256u
constant constexpr uint kGdnMaxVerifySteps = 8u;
constant constexpr uint kGdnSolFloats      = Q4_GDN_SOL_FLOATS;  // 544u

// GdnVerifyParams.flags bit masks (bits 0..2 defined in common.h):
//   bit 2 (0x04): SiLU gate instead of sigmoid (0 = Qwen4 sigmoid default)
//   bit 3 (0x08): prefill prework b_in/a_in are contiguous [L, 32] even if proj_stride >= 12352
constant constexpr uint GDN_FLAG_SILU_GATE     = 0x04u;
constant constexpr uint GDN_FLAG_BA_CONTIGUOUS = 0x08u;

// GdnWyParams.flags bit masks (defined in common.h):
//   bit 0 (0x01): has_init_state (1 = load state_in, 0 = zero-initialize state)
constant constexpr uint GDN_WY_FLAG_HAS_INIT_STATE = 0x01u;

// Bank-conflict-free padded row stride for WY Block-16 scan16 small matrices (c_s, y_s, work_s):
//   20 floats = 80 B (+20 mod 32 = +4 banks/row -> 0 bank conflicts on 8-row transpose/work).
// Union fits in 8,192 B alongside k_s[16][128] (8,192 B) = EXACTLY 16,384 B (16 KiB -> 2 TGs/core
// on 32 KiB Apple7 M1 SRAM!) while staging full q_s[16][128] in a single pass.
constant constexpr uint kGdnSmallStride = 20u;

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

// Keep the BF16 intermediates of softplus, L2 normalisation and the output
// gate. On Apple7, contraction across these casts changes the recurrent state.
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
static inline float gdn_log1p(float x) {
    const float xp1 = 1.0f + x;
    if (xp1 == metal::numeric_limits<float>::max()) {
        return metal::numeric_limits<float>::max();
    }
    if (xp1 == 1.0f) {
        return x;
    }
    return x * (precise::divide(metal::fast::log(xp1), xp1 - 1.0f));
}

// nn.softplus(x) = logaddexp(x, 0) in bf16: rounds exp and log1p to bf16.
static inline bfloat gdn_softplus_bf16(bfloat x, bool prefill) {
    const float xf = float(x);
    const bfloat neg_abs = bfloat(-metal::abs(xf));
    const bfloat positive = bfloat(metal::max(xf, 0.0f));
    const bfloat exp_term = bfloat(prefill ? fast::exp(float(neg_abs)) : precise::exp(float(neg_abs)));
    const bfloat log_term = bfloat(gdn_log1p(float(exp_term)));
    return bfloat(float(positive) + float(log_term));
}

static inline float gdn_sigmoid_f32(float x) {
    const float sy = precise::divide(1.0f, 1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? sy : (1.0f - sy);
}

// Load A_log[hv] supporting BOTH real-checkpoint F32 (flags & 16u) and BF16 (unit tests).
static inline float gdn_load_a_log(const device bfloat* A_log, uint hv, uint flags) {
    if ((flags & 16u) != 0u) {
        return reinterpret_cast<const device float*>(A_log)[hv];
    }
    return float(A_log[hv]);
}

// FP32 decay gate: exp(-exp(a_log_f32) * f32(softplus_bf16(a + dt_bias))).
static inline float gdn_compute_g(bfloat a_val, bfloat dt_bias_val, float a_log_f32, bool prefill = false) {
    const bfloat apd = bfloat(float(a_val) + float(dt_bias_val));
    const bfloat sp = gdn_softplus_bf16(apd, prefill);
    const float ea = metal::precise::exp(a_log_f32);
    return metal::precise::exp(-(ea * float(sp)));
}

// Deterministic 5-stage XOR butterfly reduction matching MLX mx.sum over 32 bf16 lane partials.
static inline float gdn_l2_row_sum_bf16(bfloat partial) {
    float tv = float(partial);
    tv += simd_shuffle_xor(tv, ushort(16u));
    tv += simd_shuffle_xor(tv, ushort(8u));
    tv += simd_shuffle_xor(tv, ushort(4u));
    tv += simd_shuffle_xor(tv, ushort(2u));
    tv += simd_shuffle_xor(tv, ushort(1u));
    return tv;
}

static inline vec<bfloat, 4> gdn_ld_bf4(const device bfloat* p) {
    return *reinterpret_cast<const device vec<bfloat, 4>*>(p);
}

static inline void gdn_st_bf4(device bfloat* p, vec<bfloat, 4> v) {
    *reinterpret_cast<device vec<bfloat, 4>*>(p) = v;
}

static inline float4 gdn_ld4(const device bfloat* p) {
    const vec<bfloat, 4> v = gdn_ld_bf4(p);
    return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}

static inline float4 gdn_tg_ld4(vec<bfloat, 4> v) {
    return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}

// Explicit-FMA float4 dot product: 4 ALU ops and contraction-invariant under fastMathEnabled=true.
static inline float gdn_dot4(float4 a, float4 b) {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)));
}

// Load 4 consecutive conv1d tap vec<bfloat, 4> rows at time `t` from `(conv_state, seq_in)`.
static inline void gdn_ld_conv_taps(
    const device bfloat* conv_state, const device bfloat* seq_in,
    size_t seq_stride, uint t, uint ch0,
    thread vec<bfloat, 4>& x0, thread vec<bfloat, 4>& x1,
    thread vec<bfloat, 4>& x2, thread vec<bfloat, 4>& x3
) {
    x0 = (t < 3u)      ? gdn_ld_bf4(conv_state + size_t(t)      * kGdnC + ch0) : gdn_ld_bf4(seq_in + size_t(t - 3u) * seq_stride + ch0);
    x1 = (t + 1u < 3u) ? gdn_ld_bf4(conv_state + size_t(t + 1u) * kGdnC + ch0) : gdn_ld_bf4(seq_in + size_t(t - 2u) * seq_stride + ch0);
    x2 = (t + 2u < 3u) ? gdn_ld_bf4(conv_state + size_t(t + 2u) * kGdnC + ch0) : gdn_ld_bf4(seq_in + size_t(t - 1u) * seq_stride + ch0);
    x3 = gdn_ld_bf4(seq_in + size_t(t) * seq_stride + ch0);
}

// Vectorized 4-channel depthwise conv1d + SiLU + BF16 L2 partial sum (0-ULP identical to scalar loop).
static inline void gdn_conv4_act(
    vec<bfloat, 4> x0, vec<bfloat, 4> x1, vec<bfloat, 4> x2, vec<bfloat, 4> x3,
    const device bfloat* conv_w, uint ch0,
    thread vec<bfloat, 4>& act_out, thread bfloat& l2acc
) {
    l2acc = bfloat(0.0f);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const vec<bfloat, 4> w = gdn_ld_bf4(conv_w + (ch0 + i) * 4u);
        float acc = 0.0f;
        acc += float(x0[i]) * float(w[0]);
        acc += float(x1[i]) * float(w[1]);
        acc += float(x2[i]) * float(w[2]);
        acc += float(x3[i]) * float(w[3]);
        const bfloat act = q4_silu_bf16(bfloat(acc));
        act_out[i] = act;
        l2acc = bfloat(float(l2acc) + float(bfloat(float(act) * float(act))));
    }
}

// 2-row interleaved FP32 GDN recurrence step (0-ULP exact, doubles MLP & hides simd_sum latency).
static inline void gdn_recur_2rows_step(
    thread float4& s0, thread float4& s1,
    float4 kv, float4 qv, float gt, float bt,
    float v0, float v1,
    threadgroup bfloat* ty_row, uint lane
) {
    s0 *= gt; s1 *= gt;
    const float kv0 = simd_sum(gdn_dot4(s0, kv));
    const float kv1 = simd_sum(gdn_dot4(s1, kv));
    s0 = fma(kv, (v0 - kv0) * bt, s0);
    s1 = fma(kv, (v1 - kv1) * bt, s1);
    const float ro0 = simd_sum(gdn_dot4(s0, qv));
    const float ro1 = simd_sum(gdn_dot4(s1, qv));
    if (lane == 0u) {
        ty_row[0] = bfloat(ro0);
        ty_row[1] = bfloat(ro1);
    }
}

// Vectorized 1-centered RMSNorm * FP32 sigmoid(z) (or SiLU if use_silu), 0-ULP exact.
static inline void gdn_norm_gate4(
    vec<bfloat, 4> yv, const device bfloat* z_ptr, const device bfloat* nw_ptr,
    device bfloat* out_ptr, float norm_eps, bool use_silu
) {
    const float4 xs = float4(float(yv.x), float(yv.y), float(yv.z), float(yv.w));
    const float sumsq = simd_sum(xs.x * xs.x + xs.y * xs.y + xs.z * xs.z + xs.w * xs.w);
    const float inv = metal::precise::rsqrt(sumsq / float(kGdnDV) + norm_eps);
    const vec<bfloat, 4> nw = gdn_ld_bf4(nw_ptr);
    const vec<bfloat, 4> zv = gdn_ld_bf4(z_ptr);
    vec<bfloat, 4> ov;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const bfloat normed = bfloat(float(nw[i]) * float(bfloat(xs[i] * inv)));
        const float zf = float(zv[i]);
        const float sig = gdn_sigmoid_f32(zf);
        ov[i] = bfloat(float(normed) * (use_silu ? (zf * sig) : sig));
    }
    gdn_st_bf4(out_ptr, ov);
}

// ============================================================================
// 1. qwen4_gdn_batch_decode_step
//
// 1-launch batched decode (B >= 1, S = 1):
//   conv1d + SiLU + L2 Q/K + g/beta + FP32 recurrence + 1-centered RMSNorm*sigmoid(z).
//
// Params (`GdnVerifyParams`, 48 B from common.h):
//   batch >= 1, steps = 1, proj_stride = 12352 (or 0 -> 12352),
//   q_scale = 128^-0.5, norm_eps = 1e-6f, l2_eps = 1e-6f, flags = 0.
//
// Dispatch:
//   threadgroups_per_grid   = (1, 1, 32 * B)
//   threads_per_threadgroup = (32, 8, 1)     [256 threads = 8 simdgroups, 16 rows/SG]
//
// Aliasing:
//   state_out MAY alias state_in (in-place update is race-free).
//   conv_out MUST NOT alias conv_state (2 value heads share each key head's conv).
// ============================================================================

static inline void gdn_decode_step_impl(
    const device bfloat*      proj_row,
    const device bfloat*      conv_state_row,
    const device bfloat*      conv_w,
    const device bfloat*      A_log,
    const device bfloat*      dt_bias,
    const device float*       state_in_row,
    const device bfloat*      norm_w,
    device bfloat*            conv_out_row,
    device float*             state_out_row,
    device bfloat*            out_row,
    constant GdnVerifyParams& p,
    threadgroup bfloat*       tq,
    threadgroup bfloat*       tk,
    threadgroup bfloat*       tv,
    threadgroup bfloat*       ty,
    threadgroup float*        tg_g,
    threadgroup bfloat*       tg_beta,
    uint                      hv,
    uint                      lane,
    uint                      sg
) {
    const uint hk = hv / kGdnHvPerHk;
    const float l2_eps_f = (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f;

    const device bfloat* qkv  = proj_row;
    const device bfloat* z    = proj_row + kGdnZOff;
    const device bfloat* b_in = proj_row + kGdnBOff;
    const device bfloat* a_in = proj_row + kGdnAOff;

    // Recurrence geometry: all 32 lanes cooperate on each dv row (32 x float4 = 512B contiguous
    // bursts). Each simdgroup streams its kGdnRowsPerSg rows 2 at a time with 2-row prefetch
    // to double MLP and hide Apple7 simd_sum latency.
    const size_t sg_state_base =
        (size_t(hv) * size_t(kGdnDV) + size_t(sg * kGdnRowsPerSg)) * size_t(kGdnDK) + size_t(lane * 4u);
    const device float* i_state_sg = state_in_row + sg_state_base;
    device float*       o_state_sg = state_out_row + sg_state_base;

    float4 s_cur0 = *reinterpret_cast<const device float4*>(i_state_sg);
    float4 s_cur1 = *reinterpret_cast<const device float4*>(i_state_sg + size_t(kGdnDK));

    // Stage 1: vectorized conv1d + SiLU + L2 Q/K + conv_out update + g/beta
    if (sg < 3u) {
        const bool is_q = (sg == 0u);
        const bool is_k = (sg == 1u);
        const uint head = (is_q || is_k) ? hk : hv;
        const uint channel_base = is_q ? head * kGdnDK
                                : (is_k ? kGdnHK * kGdnDK + head * kGdnDK
                                        : 2u * kGdnHK * kGdnDK + head * kGdnDV);
        const bool write_conv = !(is_q || is_k) || ((hv % kGdnHvPerHk) == 0u);
        const uint ch0 = channel_base + lane * 4u;

        const vec<bfloat, 4> x0 = gdn_ld_bf4(conv_state_row + ch0);
        const vec<bfloat, 4> x1 = gdn_ld_bf4(conv_state_row + kGdnC + ch0);
        const vec<bfloat, 4> x2 = gdn_ld_bf4(conv_state_row + 2u * kGdnC + ch0);
        const vec<bfloat, 4> x3 = gdn_ld_bf4(qkv + ch0);
        if (write_conv) {
            gdn_st_bf4(conv_out_row + ch0, x1);
            gdn_st_bf4(conv_out_row + kGdnC + ch0, x2);
            gdn_st_bf4(conv_out_row + 2u * kGdnC + ch0, x3);
        }

        vec<bfloat, 4> act;
        bfloat l2acc;
        gdn_conv4_act(x0, x1, x2, x3, conv_w, ch0, act, l2acc);

        if (is_q || is_k) {
            const float tv_sum = gdn_l2_row_sum_bf16(l2acc);
            const bfloat eps_l2 = bfloat(float(bfloat(tv_sum)) + float(bfloat(l2_eps_f)));
            const bfloat inv = bfloat(metal::precise::rsqrt(float(eps_l2)));
            vec<bfloat, 4> outv;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const bfloat l2 = bfloat(float(act[i]) * float(inv));
                outv[i] = is_q ? bfloat(float(l2) * float(bfloat(p.q_scale))) : l2;
            }
            *reinterpret_cast<threadgroup vec<bfloat, 4>*>((is_q ? tq : tk) + lane * 4u) = outv;
        } else {
            *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tv + lane * 4u) = act;
        }
    } else if (sg == 3u && lane == 0u) {
        tg_beta[0] = q4_sigmoid_bf16(b_in[hv]);
        tg_g[0] = gdn_compute_g(a_in[hv], dt_bias[hv], gdn_load_a_log(A_log, hv, p.flags));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: FP32 GDN state recurrence (2-row interleaved 512B coalesced float4 streaming)
    {
        const float gt = tg_g[0];
        const float bt = float(tg_beta[0]);
        const float4 kv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk + lane * 4u));
        const float4 qv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tq + lane * 4u));

        for (uint r = 0u; r < kGdnRowsPerSg; r += 2u) {
            float4 s0 = s_cur0;
            float4 s1 = s_cur1;
            if (r + 2u < kGdnRowsPerSg) {
                s_cur0 = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 2u) * size_t(kGdnDK));
                s_cur1 = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 3u) * size_t(kGdnDK));
            }
            const uint dv0 = sg * kGdnRowsPerSg + r;
            gdn_recur_2rows_step(s0, s1, kv, qv, gt, bt, float(tv[dv0]), float(tv[dv0 + 1u]), ty + dv0, lane);
            *reinterpret_cast<device float4*>(o_state_sg + size_t(r)      * size_t(kGdnDK)) = s0;
            *reinterpret_cast<device float4*>(o_state_sg + size_t(r + 1u) * size_t(kGdnDK)) = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: 1-centered RMSNorm * FP32 sigmoid(z) (or SiLU if GDN_FLAG_SILU_GATE)
    if (sg == 0u) {
        const uint base = hv * kGdnDV + lane * 4u;
        gdn_norm_gate4(
            *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(ty + lane * 4u),
            z + base, norm_w + lane * 4u, out_row + base,
            p.norm_eps, (p.flags & GDN_FLAG_SILU_GATE) != 0u
        );
    }
}

kernel void qwen4_gdn_batch_decode_step(
    const device bfloat*      proj       [[buffer(0)]],   // [B, 12352]
    const device bfloat*      conv_state [[buffer(1)]],   // [B, 3, 8192]
    const device bfloat*      conv_w     [[buffer(2)]],   // [8192, 4]
    const device bfloat*      A_log      [[buffer(3)]],   // [32]
    const device bfloat*      dt_bias    [[buffer(4)]],   // [32]
    const device float*       state_in   [[buffer(5)]],   // [B, 32, 128, 128]
    const device bfloat*      norm_w     [[buffer(6)]],   // [128] (1-centered!)
    device bfloat*            conv_out   [[buffer(7)]],   // [B, 3, 8192]
    device float*             state_out  [[buffer(8)]],   // [B, 32, 128, 128]
    device bfloat*            out        [[buffer(9)]],   // [B, 4096]
    constant GdnVerifyParams& p          [[buffer(10)]],
    uint  lane                           [[thread_index_in_simdgroup]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint3 tgid                           [[threadgroup_position_in_grid]]
) {
    const uint B = (p.batch != 0u) ? p.batch : 1u;
    const uint batch_row = tgid.z / kGdnHV;
    const uint hv = tgid.z % kGdnHV;
    if (batch_row >= B) return;

    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    alignas(16) threadgroup bfloat tq[kGdnDK];
    alignas(16) threadgroup bfloat tk[kGdnDK];
    threadgroup bfloat tv[kGdnDV];
    threadgroup bfloat ty[kGdnDV];
    threadgroup float  tg_g[1];
    threadgroup bfloat tg_beta[1];
    gdn_decode_step_impl(
        proj + size_t(batch_row) * p_stride,
        conv_state + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC),
        conv_w, A_log, dt_bias,
        state_in + size_t(batch_row) * size_t(kGdnHV) * size_t(kGdnDV) * size_t(kGdnDK),
        norm_w,
        conv_out + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC),
        state_out + size_t(batch_row) * size_t(kGdnHV) * size_t(kGdnDV) * size_t(kGdnDK),
        out + size_t(batch_row) * size_t(kGdnZDim),
        p, tq, tk, tv, ty, tg_g, tg_beta, hv, lane, sg
    );
}

// Single-launch batched decode across 1..4 sequences with independent per-sequence
// persistent state buffers (eliminates B-1 GPU barriers and raises Apple7 occupancy).
kernel void qwen4_gdn_batch_decode_step_multi(
    const device bfloat*      proj      [[buffer(0)]],   // [B, 12352]
    const device bfloat*      conv_w    [[buffer(1)]],   // [8192, 4]
    const device bfloat*      A_log     [[buffer(2)]],   // [32]
    const device bfloat*      dt_bias   [[buffer(3)]],   // [32]
    const device bfloat*      norm_w    [[buffer(4)]],   // [128]
    device bfloat*            out       [[buffer(5)]],   // [B, 4096]
    const device bfloat*      conv_in0  [[buffer(6)]],
    const device bfloat*      conv_in1  [[buffer(7)]],
    const device bfloat*      conv_in2  [[buffer(8)]],
    const device bfloat*      conv_in3  [[buffer(9)]],
    device bfloat*            conv_out0 [[buffer(10)]],
    device bfloat*            conv_out1 [[buffer(11)]],
    device bfloat*            conv_out2 [[buffer(12)]],
    device bfloat*            conv_out3 [[buffer(13)]],
    device float*             ssm0      [[buffer(14)]],
    device float*             ssm1      [[buffer(15)]],
    device float*             ssm2      [[buffer(16)]],
    device float*             ssm3      [[buffer(17)]],
    constant GdnVerifyParams& p         [[buffer(18)]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint3 tgid                          [[threadgroup_position_in_grid]]
) {
    const uint B = (p.batch != 0u) ? p.batch : 1u;
    const uint batch_row = tgid.z / kGdnHV;
    const uint hv = tgid.z % kGdnHV;
    if (batch_row >= B || batch_row >= 4u) return;

    const device bfloat* c_in  = (batch_row == 0u) ? conv_in0  : (batch_row == 1u ? conv_in1  : (batch_row == 2u ? conv_in2  : conv_in3));
    device bfloat*       c_out = (batch_row == 0u) ? conv_out0 : (batch_row == 1u ? conv_out1 : (batch_row == 2u ? conv_out2 : conv_out3));
    device float*        ssm   = (batch_row == 0u) ? ssm0      : (batch_row == 1u ? ssm1      : (batch_row == 2u ? ssm2      : ssm3));

    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    alignas(16) threadgroup bfloat tq[kGdnDK];
    alignas(16) threadgroup bfloat tk[kGdnDK];
    threadgroup bfloat tv[kGdnDV];
    threadgroup bfloat ty[kGdnDV];
    threadgroup float  tg_g[1];
    threadgroup bfloat tg_beta[1];
    gdn_decode_step_impl(
        proj + size_t(batch_row) * p_stride,
        c_in, conv_w, A_log, dt_bias, ssm, norm_w, c_out, ssm,
        out + size_t(batch_row) * size_t(kGdnZDim),
        p, tq, tk, tv, ty, tg_g, tg_beta, hv, lane, sg
    );
}

// ============================================================================
// 2. qwen4_gdn_batch_verify_step
//
// 1-launch batched verify (B >= 1, S = 1..8, typically 2..8):
//   verbatim port of gdn_kernels.py `qwen4_gdn_batch_verify_step`.
//   Emits `window [B, 3+S, 8192]` so lazy deferred rollback can slice
//   `window[b, keep : keep+3, :]` for any keep in 0..S without recomputing conv.
//
// Params (`GdnVerifyParams`, 48 B from common.h):
//   batch >= 1, steps = S (1..8), proj_stride = 12352 (or 0 -> 12352),
//   q_scale = 128^-0.5, norm_eps = 1e-6f, l2_eps = 1e-6f, flags = 0 (or 1).
//
// Dispatch:
//   threadgroups_per_grid   = (1, 1, 32 * B)
//   threads_per_threadgroup = (32, 8, 1)     [256 threads = 8 simdgroups, 16 rows/SG]
//
// Aliasing:
//   state_out MAY alias state_in.
//   conv_out and window MUST NOT alias conv_state.
// ============================================================================

static inline void gdn_verify_step_impl(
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
    constant GdnVerifyParams& p,
    threadgroup bfloat*       tq,
    threadgroup bfloat*       tk,
    threadgroup bfloat*       tv,
    threadgroup bfloat*       ty,
    threadgroup float*        tg_g,
    threadgroup bfloat*       tg_beta,
    uint                      hv,
    uint                      lane,
    uint                      sg
) {
    const uint S = p.steps;
    const uint hk = hv / kGdnHvPerHk;
    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const float l2_eps_f = (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f;

    const size_t sg_state_base =
        (size_t(hv) * size_t(kGdnDV) + size_t(sg * kGdnRowsPerSg)) * size_t(kGdnDK) + size_t(lane * 4u);
    const device float* i_state_sg = state_in_row + sg_state_base;
    device float*       o_state_sg = state_out_row + sg_state_base;

    float4 s_cur0 = *reinterpret_cast<const device float4*>(i_state_sg);
    float4 s_cur1 = *reinterpret_cast<const device float4*>(i_state_sg + size_t(kGdnDK));

    // Stage 1: vectorized conv1d + SiLU + L2 Q/K + window + conv_out + g/beta for all S steps
    for (uint task = sg; task < 3u * S; task += kGdnSimdgroups) {
        const uint t = task / 3u;
        const bool is_q = (task % 3u == 0u);
        const bool is_k = (task % 3u == 1u);
        const uint head = (is_q || is_k) ? hk : hv;
        const uint channel_base = is_q ? head * kGdnDK
                                : (is_k ? kGdnHK * kGdnDK + head * kGdnDK
                                        : 2u * kGdnHK * kGdnDK + head * kGdnDV);
        const bool write_conv = !(is_q || is_k) || ((hv % kGdnHvPerHk) == 0u);
        const uint ch0 = channel_base + lane * 4u;

        vec<bfloat, 4> x0, x1, x2, x3;
        gdn_ld_conv_taps(conv_state_row, proj_row, p_stride, t, ch0, x0, x1, x2, x3);

        if (write_conv) {
            gdn_st_bf4(window_row + size_t(3u + t) * kGdnC + ch0, x3);
            if (t == 0u) {
                gdn_st_bf4(window_row + ch0, x0);
                gdn_st_bf4(window_row + kGdnC + ch0, x1);
                gdn_st_bf4(window_row + 2u * kGdnC + ch0, x2);
                #pragma unroll
                for (uint row = 0u; row < 3u; ++row) {
                    const uint src = S + row;
                    const vec<bfloat, 4> cv = (src == 1u) ? x1
                        : (src == 2u ? x2 : (src == 3u ? x3 : gdn_ld_bf4(proj_row + size_t(src - 3u) * p_stride + ch0)));
                    gdn_st_bf4(conv_out_row + size_t(row) * kGdnC + ch0, cv);
                }
            }
        }

        vec<bfloat, 4> act;
        bfloat l2acc;
        gdn_conv4_act(x0, x1, x2, x3, conv_w, ch0, act, l2acc);

        if (is_q || is_k) {
            const float tv_sum = gdn_l2_row_sum_bf16(l2acc);
            const bfloat eps_l2 = bfloat(float(bfloat(tv_sum)) + float(bfloat(l2_eps_f)));
            const bfloat inv = bfloat(metal::precise::rsqrt(float(eps_l2)));
            vec<bfloat, 4> outv;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const bfloat l2 = bfloat(float(act[i]) * float(inv));
                outv[i] = is_q ? bfloat(float(l2) * float(bfloat(p.q_scale))) : l2;
            }
            *reinterpret_cast<threadgroup vec<bfloat, 4>*>((is_q ? tq : tk) + t * kGdnDK + lane * 4u) = outv;
        } else {
            *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tv + t * kGdnDV + lane * 4u) = act;
        }
    }
    if (sg == (kGdnSimdgroups - 1u) && lane < S) {
        const uint t = lane;
        const bfloat bv = proj_row[size_t(t) * p_stride + kGdnBOff + hv];
        tg_beta[t] = q4_sigmoid_bf16(bv);
        const bfloat av = proj_row[size_t(t) * p_stride + kGdnAOff + hv];
        tg_g[t] = gdn_compute_g(av, dt_bias[hv], gdn_load_a_log(A_log, hv, p.flags));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: FP32 recurrence for t = 0..S-1 (2-row interleaved streaming + hoisted S=1,2 q/k/g/b)
    if (S <= 2u) {
        const float g0 = tg_g[0], b0 = float(tg_beta[0]);
        const float4 k0 = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk + lane * 4u));
        const float4 q0 = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tq + lane * 4u));
        const float g1 = (S == 2u) ? tg_g[1] : 0.0f;
        const float b1 = (S == 2u) ? float(tg_beta[1]) : 0.0f;
        const float4 k1 = (S == 2u) ? gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk + kGdnDK + lane * 4u)) : float4(0.0f);
        const float4 q1 = (S == 2u) ? gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tq + kGdnDK + lane * 4u)) : float4(0.0f);
        for (uint r = 0u; r < kGdnRowsPerSg; r += 2u) {
            float4 s0 = s_cur0, s1 = s_cur1;
            if (r + 2u < kGdnRowsPerSg) {
                s_cur0 = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 2u) * size_t(kGdnDK));
                s_cur1 = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 3u) * size_t(kGdnDK));
            }
            const uint dv0 = sg * kGdnRowsPerSg + r;
            gdn_recur_2rows_step(s0, s1, k0, q0, g0, b0, float(tv[dv0]), float(tv[dv0 + 1u]), ty + dv0, lane);
            if (S == 2u) {
                gdn_recur_2rows_step(s0, s1, k1, q1, g1, b1, float(tv[kGdnDV + dv0]), float(tv[kGdnDV + dv0 + 1u]), ty + kGdnDV + dv0, lane);
            }
            *reinterpret_cast<device float4*>(o_state_sg + size_t(r)      * size_t(kGdnDK)) = s0;
            *reinterpret_cast<device float4*>(o_state_sg + size_t(r + 1u) * size_t(kGdnDK)) = s1;
        }
    } else {
        for (uint r = 0u; r < kGdnRowsPerSg; r += 2u) {
            float4 s0 = s_cur0, s1 = s_cur1;
            if (r + 2u < kGdnRowsPerSg) {
                s_cur0 = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 2u) * size_t(kGdnDK));
                s_cur1 = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 3u) * size_t(kGdnDK));
            }
            const uint dv0 = sg * kGdnRowsPerSg + r;
            for (uint t = 0u; t < S; ++t) {
                const float gt = tg_g[t], bt = float(tg_beta[t]);
                const float4 kv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u));
                const float4 qv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tq + t * kGdnDK + lane * 4u));
                gdn_recur_2rows_step(s0, s1, kv, qv, gt, bt, float(tv[t * kGdnDV + dv0]), float(tv[t * kGdnDV + dv0 + 1u]), ty + t * kGdnDV + dv0, lane);
            }
            *reinterpret_cast<device float4*>(o_state_sg + size_t(r)      * size_t(kGdnDK)) = s0;
            *reinterpret_cast<device float4*>(o_state_sg + size_t(r + 1u) * size_t(kGdnDK)) = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: 1-centered RMSNorm * FP32 sigmoid(z) (step t on simdgroup t)
    for (uint t = sg; t < S; t += kGdnSimdgroups) {
        const size_t base = (size_t(t) * size_t(kGdnHV) + size_t(hv)) * size_t(kGdnDV) + size_t(lane) * 4u;
        const size_t z_base = size_t(t) * p_stride + size_t(kGdnZOff) + size_t(hv) * size_t(kGdnDV) + size_t(lane) * 4u;
        gdn_norm_gate4(
            *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(ty + t * kGdnDV + lane * 4u),
            proj_row + z_base, norm_w + lane * 4u, out_row + base,
            p.norm_eps, (p.flags & GDN_FLAG_SILU_GATE) != 0u
        );
    }
}

kernel void qwen4_gdn_batch_verify_step(
    const device bfloat*      proj       [[buffer(0)]],   // [B, S, 12352]
    const device bfloat*      conv_state [[buffer(1)]],   // [B, 3, 8192]
    const device bfloat*      conv_w     [[buffer(2)]],   // [8192, 4]
    const device bfloat*      A_log      [[buffer(3)]],   // [32]
    const device bfloat*      dt_bias    [[buffer(4)]],   // [32]
    const device float*       state_in   [[buffer(5)]],   // [B, 32, 128, 128]
    const device bfloat*      norm_w     [[buffer(6)]],   // [128] (1-centered!)
    device bfloat*            conv_out   [[buffer(7)]],   // [B, 3, 8192]
    device bfloat*            window     [[buffer(8)]],   // [B, 3 + S, 8192]
    device float*             state_out  [[buffer(9)]],   // [B, 32, 128, 128]
    device bfloat*            out        [[buffer(10)]],  // [B, S, 4096]
    constant GdnVerifyParams& p          [[buffer(11)]],
    uint  lane                           [[thread_index_in_simdgroup]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint3 tgid                           [[threadgroup_position_in_grid]]
) {
    const uint B = (p.batch != 0u) ? p.batch : 1u;
    const uint batch_row = tgid.z / kGdnHV;
    const uint hv = tgid.z % kGdnHV;
    const uint S = p.steps;
    if (batch_row >= B || S == 0u || S > kGdnMaxVerifySteps) return;

    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    alignas(16) threadgroup bfloat tq[kGdnMaxVerifySteps * kGdnDK];
    alignas(16) threadgroup bfloat tk[kGdnMaxVerifySteps * kGdnDK];
    threadgroup bfloat tv[kGdnMaxVerifySteps * kGdnDV];
    threadgroup bfloat ty[kGdnMaxVerifySteps * kGdnDV];
    threadgroup float  tg_g[kGdnMaxVerifySteps];
    threadgroup bfloat tg_beta[kGdnMaxVerifySteps];
    gdn_verify_step_impl(
        proj + size_t(batch_row) * size_t(S) * p_stride,
        conv_state + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC),
        conv_w, A_log, dt_bias,
        state_in + size_t(batch_row) * size_t(kGdnHV) * size_t(kGdnDV) * size_t(kGdnDK),
        norm_w,
        conv_out + size_t(batch_row) * size_t(kGdnConvKeep) * size_t(kGdnC),
        window + size_t(batch_row) * size_t(kGdnConvKeep + S) * size_t(kGdnC),
        state_out + size_t(batch_row) * size_t(kGdnHV) * size_t(kGdnDV) * size_t(kGdnDK),
        out + size_t(batch_row) * size_t(S) * size_t(kGdnZDim),
        p, tq, tk, tv, ty, tg_g, tg_beta, hv, lane, sg
    );
}

// Single-launch batched verify (B = 2..4) directly against per-sequence state
// buffers, also saving each lane's `proj` into `saved_proj[b]` inline with zero
// Compute->Blit->Compute encoder splits.
template <uint MAX_S>
kernel void gdn_batch_verify_step_multi(
    const device bfloat*      proj       [[buffer(0)]],
    const device bfloat*      conv_w     [[buffer(1)]],
    const device bfloat*      A_log      [[buffer(2)]],
    const device bfloat*      dt_bias    [[buffer(3)]],
    const device bfloat*      norm_w     [[buffer(4)]],
    device bfloat*            out        [[buffer(5)]],
    const device bfloat*      conv_in0   [[buffer(6)]],
    const device bfloat*      conv_in1   [[buffer(7)]],
    const device bfloat*      conv_in2   [[buffer(8)]],
    const device bfloat*      conv_in3   [[buffer(9)]],
    const device float*       ssm_in0    [[buffer(10)]],
    const device float*       ssm_in1    [[buffer(11)]],
    const device float*       ssm_in2    [[buffer(12)]],
    const device float*       ssm_in3    [[buffer(13)]],
    device bfloat*            conv_out0  [[buffer(14)]],
    device bfloat*            conv_out1  [[buffer(15)]],
    device bfloat*            conv_out2  [[buffer(16)]],
    device bfloat*            conv_out3  [[buffer(17)]],
    device bfloat*            win_out0   [[buffer(18)]],
    device bfloat*            win_out1   [[buffer(19)]],
    device bfloat*            win_out2   [[buffer(20)]],
    device bfloat*            win_out3   [[buffer(21)]],
    device float*             ssm_out0   [[buffer(22)]],
    device float*             ssm_out1   [[buffer(23)]],
    device float*             ssm_out2   [[buffer(24)]],
    device float*             ssm_out3   [[buffer(25)]],
    device bfloat*            saved0     [[buffer(26)]],
    device bfloat*            saved1     [[buffer(27)]],
    device bfloat*            saved2     [[buffer(28)]],
    device bfloat*            saved3     [[buffer(29)]],
    constant GdnVerifyParams& p          [[buffer(30)]],
    uint  lane                           [[thread_index_in_simdgroup]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint3 tgid                           [[threadgroup_position_in_grid]]
) {
    const uint B = (p.batch != 0u) ? p.batch : 1u;
    const uint batch_row = tgid.z / kGdnHV;
    const uint hv = tgid.z % kGdnHV;
    const uint S = p.steps;
    if (batch_row >= B || batch_row >= 4u || S == 0u || S > MAX_S) return;

    const device bfloat* c_in  = (batch_row == 0u) ? conv_in0  : (batch_row == 1u ? conv_in1  : (batch_row == 2u ? conv_in2  : conv_in3));
    const device float*  s_in  = (batch_row == 0u) ? ssm_in0   : (batch_row == 1u ? ssm_in1   : (batch_row == 2u ? ssm_in2   : ssm_in3));
    device bfloat*       c_out = (batch_row == 0u) ? conv_out0 : (batch_row == 1u ? conv_out1 : (batch_row == 2u ? conv_out2 : conv_out3));
    device bfloat*       w_out = (batch_row == 0u) ? win_out0  : (batch_row == 1u ? win_out1  : (batch_row == 2u ? win_out2  : win_out3));
    device float*        s_out = (batch_row == 0u) ? ssm_out0  : (batch_row == 1u ? ssm_out1  : (batch_row == 2u ? ssm_out2  : ssm_out3));
    device bfloat*       sv_p  = (batch_row == 0u) ? saved0    : (batch_row == 1u ? saved1    : (batch_row == 2u ? saved2    : saved3));

    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const device bfloat* proj_row = proj + size_t(batch_row) * size_t(S) * p_stride;

    alignas(16) threadgroup bfloat tq[MAX_S * kGdnDK];
    alignas(16) threadgroup bfloat tk[MAX_S * kGdnDK];
    threadgroup bfloat tv[MAX_S * kGdnDV];
    threadgroup bfloat ty[MAX_S * kGdnDV];
    threadgroup float  tg_g[MAX_S];
    threadgroup bfloat tg_beta[MAX_S];
    gdn_verify_step_impl(
        proj_row, c_in, conv_w, A_log, dt_bias, s_in, norm_w, c_out, w_out, s_out,
        out + size_t(batch_row) * size_t(S) * size_t(kGdnZDim),
        p, tq, tk, tv, ty, tg_g, tg_beta, hv, lane, sg
    );

    // Inline 128-bit coalesced copy of proj_row -> saved_proj (zero blit encoder break).
    const uint n_u4 = uint((size_t(S) * p_stride) >> 3u);
    const device uint4* src_u4 = reinterpret_cast<const device uint4*>(proj_row);
    device uint4* dst_u4 = reinterpret_cast<device uint4*>(sv_p);
    const uint tid = sg * 32u + lane;
    for (uint idx = hv * kGdnThreads + tid; idx < n_u4; idx += kGdnHV * kGdnThreads) {
        dst_u4[idx] = src_u4[idx];
    }
}

template [[host_name("qwen4_gdn_batch_verify_step_multi_s2")]] kernel void gdn_batch_verify_step_multi<2u>(
    const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*,
    const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*,
    const device float*, const device float*, const device float*, const device float*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    device float*, device float*, device float*, device float*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    constant GdnVerifyParams&, uint, uint, uint3);

template [[host_name("qwen4_gdn_batch_verify_step_multi")]] kernel void gdn_batch_verify_step_multi<8u>(
    const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*,
    const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*,
    const device float*, const device float*, const device float*, const device float*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    device float*, device float*, device float*, device float*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    constant GdnVerifyParams&, uint, uint, uint3);

// ============================================================================
// 3. qwen4_gdn_verify_replay_single
//
// Single-sequence deferred rollback replay (`keep = p.steps` in 0..8, typically
// 1..7) used by `commit_speculative(keep)` to reconstruct `(conv_out, state_out)`
// from the saved pre-verify snapshot `(conv_snap, state_snap)` and `proj`.
//
// For a batched verify snapshot `[B, S_orig, 12352]`, slice `proj`, `conv_snap`,
// `state_snap` to batch row `bi` via `BufferRef.slice` (byte offsets are all
// >= 64B aligned). Skips Q conv/L2, output dot-product, and norm-gate while
// staying 0-ULP bit-identical to step `keep-1` of `qwen4_gdn_batch_verify_step`.
//
// Params (`GdnVerifyParams`, 48 B from common.h):
//   steps = keep (0..8), proj_stride = 12352 (or 0 -> 12352), l2_eps = 1e-6f.
//
// Dispatch:
//   threadgroups_per_grid   = (1, 1, 32)
//   threads_per_threadgroup = (32, 8, 1)     [256 threads = 8 simdgroups, 16 rows/SG]
//
// Aliasing:
//   state_out MAY alias state_snap.
//   conv_out MUST NOT alias conv_snap.
// ============================================================================

kernel void qwen4_gdn_verify_replay_single(
    const device bfloat*      proj       [[buffer(0)]],  // [keep, 12352] (sliced to sequence bi)
    const device bfloat*      conv_snap  [[buffer(1)]],  // [3, 8192]
    const device bfloat*      conv_w     [[buffer(2)]],  // [8192, 4]
    const device bfloat*      A_log      [[buffer(3)]],  // [32]
    const device bfloat*      dt_bias    [[buffer(4)]],  // [32]
    const device float*       state_snap [[buffer(5)]],  // [32, 128, 128]
    device bfloat*            conv_out   [[buffer(6)]],  // [3, 8192]
    device float*             state_out  [[buffer(7)]],  // [32, 128, 128]
    constant GdnVerifyParams& p          [[buffer(8)]],
    uint  lane                           [[thread_index_in_simdgroup]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint3 tgid                           [[threadgroup_position_in_grid]]
) {
    const uint hv = tgid.z;
    const uint keep = p.steps;
    if (hv >= kGdnHV || keep > kGdnMaxVerifySteps) return;

    const uint hk = hv / kGdnHvPerHk;
    const size_t p_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnProjDim);
    const float l2_eps_f = (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f;

    const size_t sg_state_base =
        (size_t(hv) * size_t(kGdnDV) + size_t(sg * kGdnRowsPerSg)) * size_t(kGdnDK) + size_t(lane * 4u);
    const device float* i_state_sg = state_snap + sg_state_base;
    device float*       o_state_sg = state_out + sg_state_base;

    float4 s_cur0 = *reinterpret_cast<const device float4*>(i_state_sg);
    float4 s_cur1 = *reinterpret_cast<const device float4*>(i_state_sg + size_t(kGdnDK));

    // Handle keep == 0 cleanly: restore snapshot verbatim.
    if (keep == 0u) {
        if (sg < 3u) {
            const bool is_q = (sg == 0u);
            const bool is_k = (sg == 1u);
            const uint head = (is_q || is_k) ? hk : hv;
            const uint channel_base = is_q ? head * kGdnDK
                                    : (is_k ? kGdnHK * kGdnDK + head * kGdnDK
                                            : 2u * kGdnHK * kGdnDK + head * kGdnDV);
            const bool write_conv = !(is_q || is_k) || ((hv % kGdnHvPerHk) == 0u);
            if (write_conv) {
                const uint ch0 = channel_base + lane * 4u;
                #pragma unroll
                for (uint row = 0u; row < 3u; ++row) {
                    gdn_st_bf4(conv_out + size_t(row) * kGdnC + ch0, gdn_ld_bf4(conv_snap + size_t(row) * kGdnC + ch0));
                }
            }
        }
        *reinterpret_cast<device float4*>(o_state_sg) = s_cur0;
        *reinterpret_cast<device float4*>(o_state_sg + size_t(kGdnDK)) = s_cur1;
        for (uint r = 2u; r < kGdnRowsPerSg; ++r) {
            *reinterpret_cast<device float4*>(o_state_sg + size_t(r) * size_t(kGdnDK)) =
                *reinterpret_cast<const device float4*>(i_state_sg + size_t(r) * size_t(kGdnDK));
        }
        return;
    }

    alignas(16) threadgroup bfloat tk[kGdnMaxVerifySteps * kGdnDK];
    threadgroup bfloat tv[kGdnMaxVerifySteps * kGdnDV];
    threadgroup float  tg_g[kGdnMaxVerifySteps];
    threadgroup bfloat tg_beta[kGdnMaxVerifySteps];

    // Copy updated conv_out for Q channels (no Q conv/SiLU/L2 math needed).
    if (sg == 0u && ((hv % kGdnHvPerHk) == 0u)) {
        const uint ch0 = hk * kGdnDK + lane * 4u;
        #pragma unroll
        for (uint row = 0u; row < 3u; ++row) {
            const uint src = keep + row;
            const vec<bfloat, 4> cv = (src < 3u)
                ? gdn_ld_bf4(conv_snap + size_t(src) * kGdnC + ch0)
                : gdn_ld_bf4(proj + size_t(src - 3u) * p_stride + ch0);
            gdn_st_bf4(conv_out + size_t(row) * kGdnC + ch0, cv);
        }
    }

    // Compute K (with L2 norm) and V conv1d + SiLU for steps 0..keep-1, and update K/V conv_out.
    for (uint task = sg; task < 2u * keep; task += kGdnSimdgroups) {
        const uint t = task >> 1u;
        const bool is_k = ((task & 1u) == 0u);
        const uint head = is_k ? hk : hv;
        const uint channel_base = is_k
            ? (kGdnHK * kGdnDK + head * kGdnDK)
            : (2u * kGdnHK * kGdnDK + head * kGdnDV);
        const bool write_conv = (!is_k) || ((hv % kGdnHvPerHk) == 0u);
        const uint ch0 = channel_base + lane * 4u;

        vec<bfloat, 4> x0, x1, x2, x3;
        gdn_ld_conv_taps(conv_snap, proj, p_stride, t, ch0, x0, x1, x2, x3);

        if (t == 0u && write_conv) {
            #pragma unroll
            for (uint row = 0u; row < 3u; ++row) {
                const uint src = keep + row;
                const vec<bfloat, 4> cv = (src == 1u) ? x1
                    : (src == 2u ? x2 : (src == 3u ? x3 : gdn_ld_bf4(proj + size_t(src - 3u) * p_stride + ch0)));
                gdn_st_bf4(conv_out + size_t(row) * kGdnC + ch0, cv);
            }
        }

        vec<bfloat, 4> act;
        bfloat l2acc;
        gdn_conv4_act(x0, x1, x2, x3, conv_w, ch0, act, l2acc);

        if (is_k) {
            const float tv_sum = gdn_l2_row_sum_bf16(l2acc);
            const bfloat eps_l2 = bfloat(float(bfloat(tv_sum)) + float(bfloat(l2_eps_f)));
            const bfloat inv = bfloat(metal::precise::rsqrt(float(eps_l2)));
            vec<bfloat, 4> outv;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                outv[i] = bfloat(float(act[i]) * float(inv));
            }
            *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u) = outv;
        } else {
            *reinterpret_cast<threadgroup vec<bfloat, 4>*>(tv + t * kGdnDV + lane * 4u) = act;
        }
    }
    if (sg == (kGdnSimdgroups - 1u) && lane < keep) {
        const uint t = lane;
        const bfloat bv = proj[size_t(t) * p_stride + kGdnBOff + hv];
        tg_beta[t] = q4_sigmoid_bf16(bv);
        const bfloat av = proj[size_t(t) * p_stride + kGdnAOff + hv];
        tg_g[t] = gdn_compute_g(av, dt_bias[hv], gdn_load_a_log(A_log, hv, p.flags));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Replay FP32 state recurrence for t = 0..keep-1 (0-ULP bit-identical to decode/verify_step).
    for (uint r = 0u; r < kGdnRowsPerSg; r += 2u) {
        float4 s0 = s_cur0, s1 = s_cur1;
        if (r + 2u < kGdnRowsPerSg) {
            s_cur0 = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 2u) * size_t(kGdnDK));
            s_cur1 = *reinterpret_cast<const device float4*>(i_state_sg + size_t(r + 3u) * size_t(kGdnDK));
        }
        const uint dv0 = sg * kGdnRowsPerSg + r;
        for (uint t = 0u; t < keep; ++t) {
            const float gt = tg_g[t], bt = float(tg_beta[t]);
            const float4 kv = gdn_tg_ld4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(tk + t * kGdnDK + lane * 4u));
            s0 *= gt; s1 *= gt;
            const float kv0 = simd_sum(gdn_dot4(s0, kv)), kv1 = simd_sum(gdn_dot4(s1, kv));
            s0 = fma(kv, (float(tv[t * kGdnDV + dv0])      - kv0) * bt, s0);
            s1 = fma(kv, (float(tv[t * kGdnDV + dv0 + 1u]) - kv1) * bt, s1);
        }
        *reinterpret_cast<device float4*>(o_state_sg + size_t(r)      * size_t(kGdnDK)) = s0;
        *reinterpret_cast<device float4*>(o_state_sg + size_t(r + 1u) * size_t(kGdnDK)) = s1;
    }
}

// ============================================================================
// 4. qwen4_gdn_prefill_prework
//
// Prefill (L >= 1) depthwise conv1d (C=8192, K=4) + SiLU + L2-normalized Q/K
// (Q scaled by q_scale = 128^-0.5) + V + updated conv_out [3, 8192] + fused
// g [L, 32] f32 & beta [L, 32] bf16.
//
// Params (`GdnVerifyParams`, 48 B from common.h):
//   steps = L (>= 1), q_scale = 128^-0.5, l2_eps = 1e-6f.
//   proj_stride:
//     - 8192 (or 0): standalone qkv [L, 8192] + standalone b_in [L, 32], a_in [L, 32].
//     - 12352:       fused proj [L, 12352] (qkv = proj, b_in = proj + 12288*2,
//                    a_in = proj + 12320*2; set GDN_FLAG_BA_CONTIGUOUS if b/a are [L, 32]).
//
// Dispatch:
//   threadgroups_per_grid   = (1, L, 64)     [64 = 2 * HK + HV]
//   threads_per_threadgroup = (32, 1, 1)
//
// Aliasing:
//   conv_out MUST NOT alias conv_state.
// ============================================================================

kernel void qwen4_gdn_prefill_prework(
    const device bfloat*      qkv        [[buffer(0)]],   // [L, qkv_stride] (reads 0..8191)
    const device bfloat*      conv_state [[buffer(1)]],   // [3, 8192]
    const device bfloat*      conv_w     [[buffer(2)]],   // [8192, 4]
    const device bfloat*      b_in       [[buffer(3)]],   // [L, ba_stride] (reads 0..31)
    const device bfloat*      a_in       [[buffer(4)]],   // [L, ba_stride] (reads 0..31)
    const device bfloat*      A_log      [[buffer(5)]],   // [32]
    const device bfloat*      dt_bias    [[buffer(6)]],   // [32]
    device bfloat*            q_out      [[buffer(7)]],   // [L, 16, 128]
    device bfloat*            k_out      [[buffer(8)]],   // [L, 16, 128]
    device bfloat*            v_out      [[buffer(9)]],   // [L, 32, 128]
    device bfloat*            conv_out   [[buffer(10)]],  // [3, 8192]
    device float*             g_out      [[buffer(11)]],  // [L, 32]
    device bfloat*            beta_out   [[buffer(12)]],  // [L, 32]
    constant GdnVerifyParams& p          [[buffer(13)]],
    uint  lane                           [[thread_index_in_simdgroup]],
    uint3 tgid                           [[threadgroup_position_in_grid]]
) {
    const uint row = tgid.y;
    const uint logical_head = tgid.z;
    const uint L = p.steps;
    if (row >= L || logical_head >= (2u * kGdnHK + kGdnHV)) return;

    const bool is_q = (logical_head < kGdnHK);
    const bool is_k = (logical_head >= kGdnHK && logical_head < 2u * kGdnHK);
    const uint head = is_q ? logical_head
                    : (is_k ? logical_head - kGdnHK
                            : logical_head - 2u * kGdnHK);
    const uint channel_base = is_q ? head * kGdnDK
                            : (is_k ? kGdnHK * kGdnDK + head * kGdnDK
                                    : 2u * kGdnHK * kGdnDK + head * kGdnDV);
    const uint qkv_stride_u = (p.proj_stride != 0u) ? p.proj_stride : kGdnC;
    const uint ba_stride_u = ((p.flags & GDN_FLAG_BA_CONTIGUOUS) != 0u)
        ? kGdnHV
        : ((qkv_stride_u >= kGdnProjDim) ? qkv_stride_u : kGdnHV);
    const size_t qkv_stride = size_t(qkv_stride_u);
    const size_t ba_stride = size_t(ba_stride_u);
    const float l2_eps_f = (p.l2_eps > 0.0f) ? p.l2_eps : 1e-6f;

    const uint ch0 = channel_base + lane * 4u;
    vec<bfloat, 4> x0, x1, x2, x3;
    gdn_ld_conv_taps(conv_state, qkv, qkv_stride, row, ch0, x0, x1, x2, x3);

    vec<bfloat, 4> act;
    bfloat l2acc;
    gdn_conv4_act(x0, x1, x2, x3, conv_w, ch0, act, l2acc);

    if (is_q || is_k) {
        const size_t out_base = (size_t(row) * size_t(kGdnHK) + size_t(head)) * size_t(kGdnDK) + size_t(lane) * 4u;
        const float tv_sum = gdn_l2_row_sum_bf16(l2acc);
        const bfloat eps_l2 = bfloat(float(bfloat(tv_sum)) + float(bfloat(l2_eps_f)));
        const bfloat inv = bfloat(metal::precise::rsqrt(float(eps_l2)));
        vec<bfloat, 4> outv;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const bfloat l2 = bfloat(float(act[i]) * float(inv));
            outv[i] = is_q ? bfloat(float(l2) * float(bfloat(p.q_scale))) : l2;
        }
        gdn_st_bf4((is_q ? q_out : k_out) + out_base, outv);
    } else {
        const size_t out_base = (size_t(row) * size_t(kGdnHV) + size_t(head)) * size_t(kGdnDV) + size_t(lane) * 4u;
        gdn_st_bf4(v_out + out_base, act);
        if (lane == 0u) {
            const size_t ba_off = size_t(row) * ba_stride + size_t(head);
            const size_t gb_off = size_t(row) * size_t(kGdnHV) + size_t(head);
            beta_out[gb_off] = q4_sigmoid_bf16(b_in[ba_off]);
            g_out[gb_off] = gdn_compute_g(a_in[ba_off], dt_bias[head], gdn_load_a_log(A_log, head, p.flags), true);
        }
    }

    if (L < kGdnConvKeep && row == 0u) {
        for (uint old_row = 0u; old_row < (kGdnConvKeep - L); ++old_row) {
            gdn_st_bf4(
                conv_out + size_t(old_row) * size_t(kGdnC) + ch0,
                gdn_ld_bf4(conv_state + size_t(old_row + L) * size_t(kGdnC) + ch0)
            );
        }
    }
    if (row + kGdnConvKeep >= L) {
        const uint state_row = row + kGdnConvKeep - L;
        gdn_st_bf4(conv_out + size_t(state_row) * size_t(kGdnC) + ch0, x3);
    }
}

// ============================================================================
// 4b. qwen4_gdn_compute_g_beta
//
// Standalone g (FP32) and beta (BF16) gate computation when prework is run
// separately or for unit tests.
//
// Params (`GdnVerifyParams`, 48 B from common.h):
//   steps = L (>= 1), proj_stride = ba_stride (32 or 0 -> 32; 12352 for fused proj).
//
// Dispatch:
//   threadgroups_per_grid   = (1, L, 1)
//   threads_per_threadgroup = (32, 1, 1)
// ============================================================================

kernel void qwen4_gdn_compute_g_beta(
    const device bfloat*      b_in     [[buffer(0)]],  // [L, ba_stride]
    const device bfloat*      a_in     [[buffer(1)]],  // [L, ba_stride]
    const device bfloat*      A_log    [[buffer(2)]],  // [32]
    const device bfloat*      dt_bias  [[buffer(3)]],  // [32]
    device float*             g_out    [[buffer(4)]],  // [L, 32]
    device bfloat*            beta_out [[buffer(5)]],  // [L, 32]
    constant GdnVerifyParams& p        [[buffer(6)]],
    uint  hv                           [[thread_index_in_simdgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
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
// 5. qwen4_gdn_wy_solve16
//
// Verbatim port of OXIL WY Block-16 intra-block triangular solve.
// Produces `sol_out [B, 32, ceil(L/16), 544]` f32 (B = 1 -> `[32, ceil(L/16), 544]`):
//   [0..255]   C = diag(e) * M^-1 * diag(beta)      (16x16 lower-triangular)
//   [256..511] Y = (Gamma * KQ) * M^-1 * diag(beta) (16x16 lower-triangular)
//   [512..527] d_t = prod_{s=0..t} g_s
//   [528]      d_blk = prod_{s=0..B-1} g_s
//
// Params (`GdnWyParams`, 32 B from common.h):
//   batch = B (0 -> 1), seq_len = L (>= 1), num_blocks = (L+15)/16 (or 0),
//   sol_stride = 544 (or 0).
//
// Dispatch:
//   n_blks                  = (L + 15) / 16
//   threadgroups_per_grid   = (16, n_blks, B)
//   threads_per_threadgroup = (128, 1, 1)    [4 simdgroups]
// ============================================================================

// The WY block solve and scan accumulate in FP32.
#pragma clang fp contract(fast)
kernel void qwen4_gdn_wy_solve16(
    const device bfloat*  q       [[buffer(0)]],  // [B, L, 16, 128]
    const device bfloat*  k       [[buffer(1)]],  // [B, L, 16, 128]
    const device float*   g       [[buffer(2)]],  // [B, L, 32]
    const device bfloat*  beta    [[buffer(3)]],  // [B, L, 32]
    device float*         sol_out [[buffer(4)]],  // [B, 32, ceil(L/16), 544]
    constant GdnWyParams& p       [[buffer(5)]],
    uint  sg                      [[simdgroup_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]]
) {
    constexpr uint D_FIX = kGdnDK;
    const uint batch = (p.batch != 0u) ? p.batch : 1u;
    const uint L = p.seq_len;
    const uint kh = tgid.x;
    const uint blk = tgid.y;
    const uint b_idx = tgid.z;
    const uint t0 = blk * 16u;
    if (b_idx >= batch || kh >= kGdnHK || t0 >= L) return;

    const uint B = min(16u, L - t0);
    const uint tid = sg * 32u + lane;
    const uint n_blks = (p.num_blocks != 0u) ? p.num_blocks : ((L + 15u) / 16u);
    const size_t sol_stride = size_t((p.sol_stride != 0u) ? p.sol_stride : kGdnSolFloats);

    const device bfloat* q_b    = q + size_t(b_idx) * size_t(L) * size_t(kGdnHK) * size_t(D_FIX);
    const device bfloat* k_b    = k + size_t(b_idx) * size_t(L) * size_t(kGdnHK) * size_t(D_FIX);
    const device float*  g_b    = g + size_t(b_idx) * size_t(L) * size_t(kGdnHV);
    const device bfloat* beta_b = beta + size_t(b_idx) * size_t(L) * size_t(kGdnHV);
    device float*        sol_b  = sol_out + size_t(b_idx) * size_t(kGdnHV) * size_t(n_blks) * sol_stride;

    alignas(16) threadgroup vec<bfloat, 4> k_s[16u * 32u];
    alignas(16) threadgroup vec<bfloat, 4> q_s[16u * 32u];
    threadgroup float kk_s[16u][16u];
    threadgroup float kq_s[16u][16u];

    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        const uint r = idx >> 5u;
        const uint l = idx & 31u;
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
        const uint r = tid >> 4u, c = tid & 15u;
        kk_s[r][c] = 0.0f;
        kq_s[r][c] = 0.0f;
        const uint r2 = (tid + 128u) >> 4u, c2 = (tid + 128u) & 15u;
        kk_s[r2][c2] = 0.0f;
        kq_s[r2][c2] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Folded triangular assignment balances work equally across all 4 SGs (34 dots each vs 28..40).
    for (uint slot = 0u; slot < 4u; ++slot) {
        const uint t = ((slot & 1u) == 0u) ? (slot * 4u + sg) : (slot * 4u + 3u - sg);
        if (t >= B) continue;
        const float4 kt = gdn_tg_ld4(k_s[t * 32u + lane]);
        const float4 qt = gdn_tg_ld4(q_s[t * 32u + lane]);
        for (uint i = 0u; i <= t; ++i) {
            const float4 ki = gdn_tg_ld4(k_s[i * 32u + lane]);
            const float dq = simd_sum(dot(qt, ki));
            const float dk = (i < t) ? simd_sum(dot(kt, ki)) : 0.0f;
            if (lane == 0u) {
                kq_s[t][i] = dq;
                if (i < t) kk_s[t][i] = dk;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint vo = sg; vo < kGdnHvPerHk; vo += 4u) {
        const uint hv = kh * kGdnHvPerHk + vo;
        const float g_lane = (lane < B) ? g_b[size_t(t0 + lane) * size_t(kGdnHV) + size_t(hv)] : 1.0f;
        const float b_lane = (lane < B) ? float(beta_b[size_t(t0 + lane) * size_t(kGdnHV) + size_t(hv)]) : 0.0f;

        float d_arr[16];
        float d_run = 1.0f;
        for (uint t = 0u; t < 16u; ++t) {
            const float gt = simd_shuffle(g_lane, ushort(t));
            d_run = (t < B) ? (d_run * gt) : 0.0f;
            d_arr[t] = d_run;
        }

        float c_row[16], y_row[16];
        for (uint t = 0u; t < 16u; ++t) {
            c_row[t] = 0.0f;
            y_row[t] = 0.0f;
        }

        float gam_i = 1.0f;
        for (uint t = 0u; t < B; ++t) {
            const float gt = simd_shuffle(g_lane, ushort(t));
            const float bt = simd_shuffle(b_lane, ushort(t));
            if (lane < t) gam_i *= gt;
            const float a_val = (lane < t) ? (bt * gam_i * kk_s[t][lane]) : 0.0f;
            const float w_val = (lane <= t) ? (gam_i * kq_s[t][lane]) : 0.0f;

            float acc_c = 0.0f;
            for (uint i = 0u; i < t; ++i) {
                const float a_ti = simd_shuffle(a_val, ushort(i));
                acc_c = fma(-a_ti, c_row[i], acc_c);
            }
            c_row[t] = (lane < t) ? acc_c : ((lane == t) ? bt : 0.0f);

            float acc_y = 0.0f;
            for (uint i = 0u; i <= t; ++i) {
                const float w_ti = simd_shuffle(w_val, ushort(i));
                acc_y = fma(w_ti, c_row[i], acc_y);
            }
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

// ============================================================================
// 6. qwen4_gdn_wy_scan16
//
// Verbatim port of OXIL WY Block-16 FP32 `simdgroup_float8x8` inter-block
// state scan.
//
// Params (`GdnWyParams`, 32 B from common.h):
//   batch = B (0 -> 1), seq_len = L (>= 1), num_blocks = (L+15)/16 (or 0),
//   sol_stride = 544 (or 0), flags bit0 = has_init_state (1 = load state_in, 0 = zero init).
//
// Dispatch:
//   threadgroups_per_grid   = (4, 32, B)     [tile in 0..3, hv in 0..31, batch in 0..B-1]
//   threads_per_threadgroup = (128, 1, 1)    [4 simdgroups]
//
// Aliasing:
//   state_out MAY alias state_in (in-place update is race-free).
// ============================================================================

// Preserve the rounded state contribution before adding the block output.
#pragma clang fp contract(off)
kernel void qwen4_gdn_wy_scan16(
    const device bfloat*  q         [[buffer(0)]],  // [B, L, 16, 128]
    const device bfloat*  k         [[buffer(1)]],  // [B, L, 16, 128]
    const device bfloat*  v         [[buffer(2)]],  // [B, L, 32, 128]
    const device float*   sol_in    [[buffer(3)]],  // [B, 32, ceil(L/16), 544]
    const device float*   state_in  [[buffer(4)]],  // [B, 32, 128, 128] (read if flags & 1)
    device bfloat*        y_raw     [[buffer(5)]],  // [B, L, 32, 128]
    device float*         state_out [[buffer(6)]],  // [B, 32, 128, 128]
    constant GdnWyParams& p         [[buffer(7)]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]],
    uint3 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr uint D_FIX = kGdnDK;
    const uint batch = (p.batch != 0u) ? p.batch : 1u;
    const uint L = p.seq_len;
    const uint tile = tgid.x;
    const uint hv = tgid.y;
    const uint b_idx = tgid.z;
    if (b_idx >= batch || tile >= 4u || hv >= kGdnHV || L == 0u) return;

    const uint tid = sg * 32u + lane;
    const uint dv_sg = tile * 32u + sg * 8u;
    const uint kh = hv / kGdnHvPerHk;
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
    simdgroup_float8x8 s_mat[16];
    if ((p.flags & GDN_WY_FLAG_HAS_INIT_STATE) != 0u) {
        const device float* st_in = state_in + s_head + size_t(dv_sg) * size_t(D_FIX);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            simdgroup_load(s_mat[c], st_in + size_t(c) * 8u, D_FIX);
        }
    } else {
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            s_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint blk = 0u; blk < n_blks; ++blk) {
        const uint t0 = blk * 16u;
        const uint B = min(16u, L - t0);
        const device float* sol = sol_b + (size_t(hv) * size_t(n_blks) + size_t(blk)) * sol_stride;

        // Single-pass cooperative staging of full k_s[16][128] and q_s[16][128]
        // (16,384 B exact TG SRAM -> 2 concurrent TGs/core on 32 KiB Apple7 M1!).
        for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
            const uint r = idx >> 5u, l = idx & 31u;
            float4 kv = float4(0.0f);
            float4 qv = float4(0.0f);
            if (r < B) {
                const size_t qko = (size_t(t0 + r) * size_t(kGdnHK) + size_t(kh)) * size_t(D_FIX) + size_t(l) * 4u;
                kv = gdn_ld4(k_b + qko);
                qv = gdn_ld4(q_b + qko);
            }
            *reinterpret_cast<threadgroup float4*>(&k_s[r][l * 4u]) = kv;
            *reinterpret_cast<threadgroup float4*>(&smem.q_s[r][l * 4u]) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Single-pass S @ Q^T then S @ K^T (separate loops avoid spilling s_mat[16] registers).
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

        // q_s is now dead: reuse union for padded c_s[16][20], y_s[16][20], work_s[4][160].
        // Vectorized 128-bit float4 staging of c_s and y_s (64 float4s each across 128 threads).
        if (tid < 64u) {
            const uint r = tid >> 2u, c4 = (tid & 3u) << 2u;
            *reinterpret_cast<threadgroup float4*>(&smem.cyw.c_s[r][c4]) =
                *reinterpret_cast<const device float4*>(sol + tid * 4u);
        } else {
            const uint j = tid - 64u;
            const uint r = j >> 2u, c4 = (j & 3u) << 2u;
            *reinterpret_cast<threadgroup float4*>(&smem.cyw.y_s[r][c4]) =
                *reinterpret_cast<const device float4*>(sol + 256u + j * 4u);
        }
        simdgroup_store(o0, my_work, kGdnSmallStride);
        simdgroup_store(o1, my_work + 8u, kGdnSmallStride);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Read d_t directly from L1-cached sol[512 + t] (1 reg -> avoids s_mat[16] register cliff).
        const float d_t = sol[512u + (lane & 15u)];
        float op_reg[4];
        #pragma unroll
        for (uint p4 = 0u; p4 < 4u; ++p4) {
            const uint idx = p4 * 32u + lane;
            const uint r = idx >> 4u, t = idx & 15u;
            op_reg[p4] = my_work[r * kGdnSmallStride + t] * d_t;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(m0, my_work, kGdnSmallStride);
        simdgroup_store(m1, my_work + 8u, kGdnSmallStride);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p4 = 0u; p4 < 4u; ++p4) {
            const uint idx = p4 * 32u + lane;
            const uint r = idx >> 4u, t = idx & 15u;
            const uint w_idx = r * kGdnSmallStride + t;
            if (t < B) {
                const float vv = float(v_b[(size_t(t0 + t) * size_t(kGdnHV) + size_t(hv)) * size_t(D_FIX) + size_t(dv_sg + r)]);
                my_work[w_idx] = fma(-d_t, my_work[w_idx], vv);
            } else {
                my_work[w_idx] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 r0, r1, t00, t10, t11;
        simdgroup_load(r0, my_work, kGdnSmallStride);
        simdgroup_load(r1, my_work + 8u, kGdnSmallStride);
        simdgroup_barrier(mem_flags::mem_threadgroup);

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
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p4 = 0u; p4 < 4u; ++p4) {
            const uint idx = p4 * 32u + lane;
            const uint r = idx >> 4u, t = idx & 15u;
            if (t < B) {
                y_b[(size_t(t0 + t) * size_t(kGdnHV) + size_t(hv)) * size_t(D_FIX) + size_t(dv_sg + r)] =
                    bfloat(op_reg[p4] + my_work[r * kGdnSmallStride + t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_load(t00, &smem.cyw.c_s[0][0], kGdnSmallStride, ulong2(0, 0), true);
        simdgroup_load(t10, &smem.cyw.c_s[8][0], kGdnSmallStride, ulong2(0, 0), true);
        simdgroup_load(t11, &smem.cyw.c_s[8][8], kGdnSmallStride, ulong2(0, 0), true);
        simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(u0, r0, t00, u0);
        simdgroup_multiply_accumulate(u1, r0, t10, u1);
        simdgroup_multiply_accumulate(u1, r1, t11, u1);

        // Apple7-safe diagonal scale multiply via simdgroup_multiply (reuses my_work, 0 extra SRAM).
        const float d_blk = sol[528u];
        for (uint idx = lane; idx < 64u; idx += 32u) {
            my_work[idx] = ((idx >> 3u) == (idx & 7u)) ? d_blk : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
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

    device float* st_out = state_out + s_head + size_t(dv_sg) * size_t(D_FIX);
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) {
        simdgroup_store(s_mat[c], st_out + size_t(c) * 8u, D_FIX);
    }
}

// ============================================================================
// 7. qwen4_gdn_prefill_norm_gate
//
// 1-centered RMSNorm (`norm_w [128]`, NOT `1 + w`) * FP32 sigmoid(z) -> `out [L, 4096]` bf16.
// Works with BOTH standalone z [L, 4096] (proj_stride = 4096 or 0) AND fused
// proj [L, 12352] (bind z = proj + 8192*2 bytes, proj_stride = 12352).
//
// Params (`GdnVerifyParams`, 48 B from common.h):
//   steps = L (>= 1), proj_stride = z_stride (4096 or 0 -> 4096; 12352 for fused proj),
//   norm_eps = 1e-6f, flags = 0 (or GDN_FLAG_SILU_GATE).
//
// Dispatch:
//   threadgroups_per_grid   = (1, L, 32)
//   threads_per_threadgroup = (32, 1, 1)
//
// Aliasing:
//   out MAY alias y (in-place update is race-free).
// ============================================================================

#pragma clang fp contract(off)
kernel void qwen4_gdn_prefill_norm_gate(
    const device bfloat*      y      [[buffer(0)]],  // [L, 32, 128]
    const device bfloat*      z      [[buffer(1)]],  // [L, z_stride] (reads 0..4095)
    const device bfloat*      norm_w [[buffer(2)]],  // [128] (1-centered!)
    device bfloat*            out    [[buffer(3)]],  // [L, 4096]
    constant GdnVerifyParams& p      [[buffer(4)]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint3 tgid                       [[threadgroup_position_in_grid]]
) {
    const uint row = tgid.y;
    const uint head = tgid.z;
    if (row >= p.steps || head >= kGdnHV) return;

    const size_t z_stride = size_t((p.proj_stride != 0u) ? p.proj_stride : kGdnZDim);
    const size_t y_base = (size_t(row) * size_t(kGdnHV) + size_t(head)) * size_t(kGdnDV) + size_t(lane) * 4u;
    const size_t z_base = size_t(row) * z_stride + size_t(head) * size_t(kGdnDV) + size_t(lane) * 4u;
    gdn_norm_gate4(
        gdn_ld_bf4(y + y_base), z + z_base, norm_w + lane * 4u, out + y_base,
        p.norm_eps, (p.flags & GDN_FLAG_SILU_GATE) != 0u
    );
}
