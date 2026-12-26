#include "common.h"

// ============================================================================
// Qwen4-35B-A3B Hyper-Connection Kernels (Metal 3.2, ZERO MLX)
//   H = 2048, S = 4, K = 8192, R_low = 256, Q8 g64 weights.
//   HcParams.flags: bit0 = zero-centered (1+w), bit1 = precise::rsqrt,
//                   bit2 = precomputed BF16 inj_raw at buffer(2).
// ============================================================================

constant constexpr uint HC_FLAG_ZERO_CENTERED = 1u;
constant constexpr uint HC_FLAG_PRECISE_RSQRT = 2u;
constant constexpr uint HC_FLAG_INJ_RAW       = 4u;
constant constexpr uint HC_FLAG_INJ_PART      = 8u;

constant constexpr uint HC_H        = Q4_HIDDEN_SIZE;   // 2048
constant constexpr uint HC_S        = Q4_HC_COUNT;      // 4
constant constexpr uint HC_K        = Q4_STREAM_WIDTH;  // 8192
constant constexpr uint HC_LOWRANK  = Q4_HC_LOWRANK;    // 256
constant constexpr uint HC_NORM_PER = HC_H / 256u;      // 8

// ============================================================================
// Internal Helpers (all prefixed hc_)
// ============================================================================

static inline float hc_inv_rms(float tot, constant HcParams& params) {
    const float denom = tot / float(HC_H) + params.eps;
    if (params.flags & HC_FLAG_PRECISE_RSQRT) return precise::rsqrt(denom);
    if (params.rows == 1u || (params.flags & Q4_INDEPENDENT_ROWS)) return 1.0f / precise::sqrt(denom);
    return metal::rsqrt(denom);
}

static inline float hc_load_vector_tg_q8(const threadgroup bfloat* x, thread float* xt) {
    #pragma clang fp reassociate(off)
    float sum = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float v = float(x[i]);
        sum += v;
        xt[i] = v;
    }
    return sum;
}

static inline float hc_qdot_q8(
    const device uint8_t* w, const thread float* xt, float scale, float bias, float sum
) {
    #pragma clang fp reassociate(off)
    float accum = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) accum += xt[i] * float(w[i]);
    return fma(scale, accum, sum * bias);
}

// ============================================================================
// 1 & 2. qwen4_hc_fused_norm / qwen4_hc_fused_write_norm (+ _inj fused variants)
//    Dispatch: grid=(1, 4, R), TG=(256, 1, 1). In-place safe.
//    128-bit uint4 BF16x8 loads/stores; _inj variants project inject_w [4, 8192]
//    while xn is hot in registers so hc_down drops its 33rd/65th straggler TG.
// ============================================================================
template<bool WITH_WRITE, bool WITH_INJ>
static inline void hc_norm_impl(
    const device bfloat*   h,
    const device bfloat*   branch,
    const device bfloat*   prev_inj,
    const device bfloat*   w,
    device bfloat*         h_out,
    device bfloat*         xn,
    const device uint32_t* inject_w,
    const device bfloat*   inject_s,
    const device bfloat*   inject_b,
    device float*          inj_part,
    constant HcParams&     params,
    threadgroup float*     part_ss,
    threadgroup float*     part_inj,
    uint3 tg_pos, uint t, uint sg, uint lane
) {
    const uint row = tg_pos.z, s = tg_pos.y;
    if (row >= params.rows || s >= HC_S) return;

    const size_t base = (size_t)row * HC_K + (size_t)s * HC_H;
    const uint   k    = t * 8u;
    const device bfloat* xp = h + base + k;
    const device bfloat* wp = w + (size_t)s * HC_H + k;

    float4 v0, v1;
    q4_ld_bf16x8(xp, v0, v1);
    if (WITH_WRITE) {
        const float g = float(prev_inj[(size_t)row * HC_S + s]);
        float4 b0, b1;
        q4_ld_bf16x8(branch + (size_t)row * HC_H + k, b0, b1);
        v0 = q4_round_bf16x4(v0 + q4_round_bf16x4(b0 * g));
        v1 = q4_round_bf16x4(v1 + q4_round_bf16x4(b1 * g));
    }
    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    if (lane == 0u) part_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = ((part_ss[0] + part_ss[1]) + (part_ss[2] + part_ss[3]))
              + ((part_ss[4] + part_ss[5]) + (part_ss[6] + part_ss[7]));

    const float inv = hc_inv_rms(tot, params);
    const bool zero_centered = (params.flags & HC_FLAG_ZERO_CENTERED) != 0u;
    float4 w0, w1;
    q4_ld_bf16x8(wp, w0, w1);
    const float4 sc0 = zero_centered ? (1.0f + w0) : w0;
    const float4 sc1 = zero_centered ? (1.0f + w1) : w1;
    if (WITH_WRITE) q4_st_bf16x8(h_out + base + k, v0, v1);
    const float4 x0_raw = v0 * inv * sc0;
    const float4 x1_raw = v1 * inv * sc1;
    q4_st_bf16x8(xn + base + k, x0_raw, x1_raw);

    if (WITH_INJ) {
        const float4 x0 = q4_round_bf16x4(x0_raw);
        const float4 x1 = q4_round_bf16x4(x1_raw);
        const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
        const uint g_idx = s * 32u + (t >> 3u);
        const uint w_off = s * 256u + t;
        const device uint2* IW2 = reinterpret_cast<const device uint2*>(inject_w);
        const uint2 p0 = IW2[0u * 1024u + w_off];
        const uint2 p1 = IW2[1u * 1024u + w_off];
        const uint2 p2 = IW2[2u * 1024u + w_off];
        const uint2 p3 = IW2[3u * 1024u + w_off];
        const float s0 = float(inject_s[0u * 128u + g_idx]), b0 = float(inject_b[0u * 128u + g_idx]);
        const float s1 = float(inject_s[1u * 128u + g_idx]), b1 = float(inject_b[1u * 128u + g_idx]);
        const float s2 = float(inject_s[2u * 128u + g_idx]), b2 = float(inject_b[2u * 128u + g_idx]);
        const float s3 = float(inject_s[3u * 128u + g_idx]), b3 = float(inject_b[3u * 128u + g_idx]);
        const float a0 = simd_sum(fma(s0, dot(q4_q8_unpack_swar(p0.x), x0) + dot(q4_q8_unpack_swar(p0.y), x1), b0 * sx));
        const float a1 = simd_sum(fma(s1, dot(q4_q8_unpack_swar(p1.x), x0) + dot(q4_q8_unpack_swar(p1.y), x1), b1 * sx));
        const float a2 = simd_sum(fma(s2, dot(q4_q8_unpack_swar(p2.x), x0) + dot(q4_q8_unpack_swar(p2.y), x1), b2 * sx));
        const float a3 = simd_sum(fma(s3, dot(q4_q8_unpack_swar(p3.x), x0) + dot(q4_q8_unpack_swar(p3.y), x1), b3 * sx));
        if (lane == 0u) {
            part_inj[0u * 8u + sg] = a0;
            part_inj[1u * 8u + sg] = a1;
            part_inj[2u * 8u + sg] = a2;
            part_inj[3u * 8u + sg] = a3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < HC_S) {
            const uint b = t * 8u;
            const float s_tot = ((part_inj[b + 0u] + part_inj[b + 1u]) + (part_inj[b + 2u] + part_inj[b + 3u]))
                              + ((part_inj[b + 4u] + part_inj[b + 5u]) + (part_inj[b + 6u] + part_inj[b + 7u]));
            inj_part[((size_t)row * HC_S + s) * HC_S + t] = s_tot;
        }
    }
}

kernel void qwen4_hc_fused_norm(
    const device bfloat* h      [[buffer(0)]],
    const device bfloat* w      [[buffer(1)]],
    device bfloat*       xn     [[buffer(2)]],
    constant HcParams&   params [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part_ss[8];
    hc_norm_impl<false, false>(
        h, nullptr, nullptr, w, nullptr, xn,
        nullptr, nullptr, nullptr, nullptr, params, part_ss, nullptr, tg_pos, t, sg, lane
    );
}

kernel void qwen4_hc_fused_write_norm(
    const device bfloat* h        [[buffer(0)]],
    const device bfloat* branch   [[buffer(1)]],
    const device bfloat* prev_inj [[buffer(2)]],
    const device bfloat* w        [[buffer(3)]],
    device bfloat*       h_out    [[buffer(4)]],
    device bfloat*       xn       [[buffer(5)]],
    constant HcParams&   params   [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part_ss[8];
    hc_norm_impl<true, false>(
        h, branch, prev_inj, w, h_out, xn,
        nullptr, nullptr, nullptr, nullptr, params, part_ss, nullptr, tg_pos, t, sg, lane
    );
}

kernel void qwen4_hc_fused_norm_inj(
    const device bfloat*   h        [[buffer(0)]],
    const device bfloat*   w        [[buffer(1)]],
    device bfloat*         xn       [[buffer(2)]],
    const device uint32_t* inject_w [[buffer(3)]],
    const device bfloat*   inject_s [[buffer(4)]],
    const device bfloat*   inject_b [[buffer(5)]],
    device float*          inj_part [[buffer(6)]],
    constant HcParams&     params   [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part_ss[8];
    threadgroup float part_inj[32];
    hc_norm_impl<false, true>(
        h, nullptr, nullptr, w, nullptr, xn,
        inject_w, inject_s, inject_b, inj_part, params, part_ss, part_inj, tg_pos, t, sg, lane
    );
}

kernel void qwen4_hc_fused_write_norm_inj(
    const device bfloat*   h        [[buffer(0)]],
    const device bfloat*   branch   [[buffer(1)]],
    const device bfloat*   prev_inj [[buffer(2)]],
    const device bfloat*   w        [[buffer(3)]],
    device bfloat*         h_out    [[buffer(4)]],
    device bfloat*         xn       [[buffer(5)]],
    const device uint32_t* inject_w [[buffer(6)]],
    const device bfloat*   inject_s [[buffer(7)]],
    const device bfloat*   inject_b [[buffer(8)]],
    device float*          inj_part [[buffer(9)]],
    constant HcParams&     params   [[buffer(10)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part_ss[8];
    threadgroup float part_inj[32];
    hc_norm_impl<true, true>(
        h, branch, prev_inj, w, h_out, xn,
        inject_w, inject_s, inject_b, inj_part, params, part_ss, part_inj, tg_pos, t, sg, lane
    );
}

// ============================================================================
// 3. qwen4_hc_write_only (standalone deferred residual flush, in-place safe)
// ============================================================================
kernel void qwen4_hc_write_only(
    const device bfloat* h        [[buffer(0)]],
    const device bfloat* branch   [[buffer(1)]],
    const device bfloat* prev_inj [[buffer(2)]],
    device bfloat*       h_out    [[buffer(3)]],
    constant HcParams&   params   [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    const uint row = tg_pos.z, s = tg_pos.y;
    if (row >= params.rows || s >= HC_S) return;

    const size_t base = (size_t)row * HC_K + (size_t)s * HC_H;
    const uint   k    = t * 8u;
    const float  g    = float(prev_inj[(size_t)row * HC_S + s]);
    float4 h0, h1, b0, b1;
    q4_ld_bf16x8(h + base + k, h0, h1);
    q4_ld_bf16x8(branch + (size_t)row * HC_H + k, b0, b1);
    q4_st_bf16x8(h_out + base + k, h0 + q4_round_bf16x4(b0 * g), h1 + q4_round_bf16x4(b1 * g));
}

// ============================================================================
// 4. qwen4_hc_down_v5_q8 & qwen4_hc_down_mma_q8
// ============================================================================
template <uint ROWS>
static inline void hc_down_v5_rps2(
    const device bfloat*   xn,
    const device uint32_t* down_w, const device bfloat* down_s, const device bfloat* down_b,
    const device uint32_t* inject_w, const device bfloat* inject_s, const device bfloat* inject_b,
    device bfloat* act, device bfloat* inj, threadgroup float* part,
    bool has_inject, bool inj_part_mode, uint tg, uint sg, uint lane
) {
    #pragma clang fp reassociate(off)
    constexpr uint K = HC_K, R_LOW = HC_LOWRANK, HC = HC_S;
    constexpr uint SLICE = K / 4u, GROUPS = K / 64u, S_GROUPS = SLICE / 64u;
    constexpr uint ROW_U2 = K / 8u, S_U2 = SLICE / 8u, ROWS_PER_TG = 4u;
    constexpr uint N_DOWN_TGS = R_LOW / ROWS_PER_TG;

    const bool extra_inj_tg = has_inject && !inj_part_mode;
    if (tg >= N_DOWN_TGS + (extra_inj_tg ? (HC / ROWS_PER_TG) : 0u)) return;

    const bool is_down = tg < N_DOWN_TGS;
    const uint rg = sg & 1u, ks = sg >> 1u;
    const uint row0 = (is_down ? tg : (tg - N_DOWN_TGS)) * ROWS_PER_TG + rg * 2u;

    const device uint2* W2_0 = reinterpret_cast<const device uint2*>(is_down ? down_w : inject_w)
                             + row0 * ROW_U2 + ks * S_U2 + lane;
    const device bfloat* Sp0 = (is_down ? down_s : inject_s) + row0 * GROUPS + ks * S_GROUPS;
    const device bfloat* Bp0 = (is_down ? down_b : inject_b) + row0 * GROUPS + ks * S_GROUPS;
    const device uint2*  W2_1 = W2_0 + ROW_U2;
    const device bfloat* Sp1  = Sp0 + GROUPS;
    const device bfloat* Bp1  = Bp0 + GROUPS;

    const uint lane_g = lane >> 3u;
    const uint lane_x = ks * SLICE + lane * 8u;

    float acc0[ROWS] = {}, acc1[ROWS] = {};
    for (uint k = 0u, g0 = 0u, woff = 0u; k < SLICE; k += 256u, g0 += 4u, woff += 32u) {
        const uint2  p0  = W2_0[woff], p1 = W2_1[woff];
        const float  sc0 = float(Sp0[g0 + lane_g]), bi0 = float(Bp0[g0 + lane_g]);
        const float  sc1 = float(Sp1[g0 + lane_g]), bi1 = float(Bp1[g0 + lane_g]);
        const float4 w0a = fma(q4_q8_unpack_swar(p0.x), sc0, bi0);
        const float4 w0b = fma(q4_q8_unpack_swar(p0.y), sc0, bi0);
        const float4 w1a = fma(q4_q8_unpack_swar(p1.x), sc1, bi1);
        const float4 w1b = fma(q4_q8_unpack_swar(p1.y), sc1, bi1);

        #pragma unroll
        for (uint m = 0u; m < ROWS; ++m) {
            float4 x0, x1;
            q4_ld_bf16x8(xn + m * K + lane_x + k, x0, x1);
            acc0[m] += dot(w0a, x0) + dot(w0b, x1);
            acc1[m] += dot(w1a, x0) + dot(w1b, x1);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < ROWS; ++m) {
        const float v0 = simd_sum(acc0[m]), v1 = simd_sum(acc1[m]);
        if (lane == 0u) {
            part[(ks * ROWS_PER_TG + rg * 2u + 0u) * ROWS + m] = v0;
            part[(ks * ROWS_PER_TG + rg * 2u + 1u) * ROWS + m] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sg * 32u + lane;
    if (tid < ROWS_PER_TG * ROWS) {
        const uint r_loc = tid / ROWS, m = tid - r_loc * ROWS;
        const float p0 = part[(0u * ROWS_PER_TG + r_loc) * ROWS + m];
        const float p1 = part[(1u * ROWS_PER_TG + r_loc) * ROWS + m];
        const float p2 = part[(2u * ROWS_PER_TG + r_loc) * ROWS + m];
        const float p3 = part[(3u * ROWS_PER_TG + r_loc) * ROWS + m];
        const float v = ((p0 + p1) + (p2 + p3)) * 0.25f;
        if (is_down) {
            act[m * R_LOW + tg * ROWS_PER_TG + r_loc] = bfloat(precise::divide(v, 1.0f + fast::exp(-v)));
        } else {
            const uint ir = (tg - N_DOWN_TGS) * ROWS_PER_TG + r_loc;
            if (ir < HC) inj[m * HC + ir] = bfloat(precise::divide(2.0f, 1.0f + fast::exp(-v)));
        }
    } else if (inj_part_mode && tg == 0u && tid >= 16u && tid < 16u + ROWS * HC) {
        const uint idx = tid - 16u;
        const uint m = idx / HC, r = idx - m * HC;
        const device float* ip = reinterpret_cast<const device float*>(inject_w) + (size_t)m * (HC * HC);
        const float v = ((ip[0u * HC + r] + ip[1u * HC + r]) + (ip[2u * HC + r] + ip[3u * HC + r])) * 0.25f;
        inj[m * HC + r] = bfloat(precise::divide(2.0f, 1.0f + fast::exp(-v)));
    }
}

static inline void hc_mma_stage_q8(
    threadgroup half* x_sg, threadgroup half* w_sg, uint off,
    bool x_ok, half4 nx0, half4 nx1, bool w_ok, uint2 np, float sc, float bi
) {
    if (x_ok) {
        *reinterpret_cast<threadgroup half4*>(x_sg + off + 0u) = nx0;
        *reinterpret_cast<threadgroup half4*>(x_sg + off + 4u) = nx1;
    }
    if (w_ok) {
        *reinterpret_cast<threadgroup half4*>(w_sg + off + 0u) = half4(fma(q4_q8_unpack_swar(np.x), sc, bi));
        *reinterpret_cast<threadgroup half4*>(w_sg + off + 4u) = half4(fma(q4_q8_unpack_swar(np.y), sc, bi));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void hc_mma_accum32(threadgroup half* x_sg, threadgroup half* w_sg, thread simdgroup_float8x8& acc) {
    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_half8x8 a_mat, b_mat;
        simdgroup_load(a_mat, x_sg + kk, 32u);
        simdgroup_load(b_mat, w_sg + kk, 32u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
    }
}

// Pipelined native Apple7 simdgroup_half8x8 MMA path for R = 5..8 (8192 B TG mem -> 4 TGs/core).
template <bool DOWN_ONLY>
static inline void hc_down_v5_mma(
    const device bfloat*   xn,
    const device uint32_t* down_w, const device bfloat* down_s, const device bfloat* down_b,
    const device uint32_t* inject_w, const device bfloat* inject_s, const device bfloat* inject_b,
    device bfloat* act, device bfloat* inj, threadgroup half* tg_h,
    uint rows, bool has_inject, bool inj_part_mode, uint tg, uint sg, uint lane
) {
    constexpr uint N_DOWN_MMA = HC_LOWRANK / 8u;
    if (DOWN_ONLY) {
        if (tg >= N_DOWN_MMA) return;
    } else {
        if (tg >= N_DOWN_MMA + (has_inject ? 1u : 0u)) return;
    }

    const bool is_down = DOWN_ONLY || (tg < N_DOWN_MMA);
    const uint row0 = is_down ? (tg * 8u) : 0u;
    const uint n_rows = is_down ? 8u : HC_S;

    threadgroup half* x_sg = tg_h + sg * 256u;
    threadgroup half* w_sg = tg_h + 2048u + sg * 256u;
    const uint k_slice = sg * 1024u;
    const uint r_load = lane >> 2u, sub4 = lane & 3u, c_load = sub4 * 8u;
    const uint sg_off = r_load * 32u + c_load;

    const device uint2*  W2 = reinterpret_cast<const device uint2*>(is_down ? down_w : inject_w)
                            + (row0 + r_load) * 1024u + (k_slice >> 3u) + sub4;
    const device bfloat* Sp = (is_down ? down_s : inject_s) + (row0 + r_load) * 128u + (k_slice >> 6u);
    const device bfloat* Bp = (is_down ? down_b : inject_b) + (row0 + r_load) * 128u + (k_slice >> 6u);
    const device bfloat* Xp = xn + r_load * HC_K + k_slice + c_load;

    const bool x_ok = (r_load < rows), w_ok = DOWN_ONLY || (r_load < n_rows);
    if (!x_ok) {
        *reinterpret_cast<threadgroup half4*>(x_sg + sg_off + 0u) = half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(x_sg + sg_off + 4u) = half4(0.0h);
    }
    if (!w_ok) {
        *reinterpret_cast<threadgroup half4*>(w_sg + sg_off + 0u) = half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(w_sg + sg_off + 4u) = half4(0.0h);
    }

    half4 nx0 = half4(0.0h), nx1 = half4(0.0h);
    if (x_ok) {
        float4 fx0, fx1;
        q4_ld_bf16x8(Xp, fx0, fx1);
        nx0 = q4_clamp_h4(fx0);
        nx1 = q4_clamp_h4(fx1);
    }
    uint2 np0 = w_ok ? W2[0u] : uint2(0u), np1 = w_ok ? W2[4u] : uint2(0u);
    float sc  = w_ok ? float(Sp[0u]) : 0.0f, bi = w_ok ? float(Bp[0u]) : 0.0f;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0u; g < 16u; ++g) {
        hc_mma_stage_q8(x_sg, w_sg, sg_off, x_ok, nx0, nx1, w_ok, np0, sc, bi);
        if (x_ok) {
            float4 fx0, fx1;
            q4_ld_bf16x8(Xp + g * 64u + 32u, fx0, fx1);
            nx0 = q4_clamp_h4(fx0);
            nx1 = q4_clamp_h4(fx1);
        }
        hc_mma_accum32(x_sg, w_sg, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        hc_mma_stage_q8(x_sg, w_sg, sg_off, x_ok, nx0, nx1, w_ok, np1, sc, bi);
        const uint gn = g + 1u;
        if (gn < 16u) {
            if (x_ok) {
                float4 fx0, fx1;
                q4_ld_bf16x8(Xp + gn * 64u, fx0, fx1);
                nx0 = q4_clamp_h4(fx0);
                nx1 = q4_clamp_h4(fx1);
            }
            if (w_ok) { np0 = W2[gn * 8u]; np1 = W2[gn * 8u + 4u]; sc = float(Sp[gn]); bi = float(Bp[gn]); }
        }
        hc_mma_accum32(x_sg, w_sg, acc);
        if (gn < 16u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red_buf = reinterpret_cast<threadgroup float*>(tg_h);
    simdgroup_store(acc, red_buf + sg * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sg * 32u + lane;
    if (tid < rows * n_rows) {
        const uint m = tid / n_rows, r = tid - m * n_rows, off = m * 8u + r;
        const float v = (((red_buf[0u * 64u + off] + red_buf[1u * 64u + off])
                        + (red_buf[2u * 64u + off] + red_buf[3u * 64u + off]))
                       + ((red_buf[4u * 64u + off] + red_buf[5u * 64u + off])
                        + (red_buf[6u * 64u + off] + red_buf[7u * 64u + off]))) * 0.25f;
        if (is_down) act[m * HC_LOWRANK + row0 + r] = bfloat(v / (1.0f + metal::exp(-v)));
        else         inj[m * HC_S + r]              = bfloat(2.0f / (1.0f + metal::exp(-v)));
    } else if (inj_part_mode && tg == 0u && tid >= 64u && tid < 64u + rows * HC_S) {
        const uint idx = tid - 64u;
        const uint m = idx / HC_S, r = idx - m * HC_S;
        const device float* ip = reinterpret_cast<const device float*>(inject_w) + (size_t)m * (HC_S * HC_S);
        const float v = ((ip[0u * HC_S + r] + ip[1u * HC_S + r]) + (ip[2u * HC_S + r] + ip[3u * HC_S + r])) * 0.25f;
        inj[m * HC_S + r] = bfloat(2.0f / (1.0f + metal::exp(-v)));
    }
}

kernel void qwen4_hc_down_v5_q8(
    const device bfloat*   xn       [[buffer(0)]],
    const device uint32_t* down_w   [[buffer(1)]],
    const device bfloat*   down_s   [[buffer(2)]],
    const device bfloat*   down_b   [[buffer(3)]],
    const device uint32_t* inject_w [[buffer(4)]],
    const device bfloat*   inject_s [[buffer(5)]],
    const device bfloat*   inject_b [[buffer(6)]],
    device bfloat*         act      [[buffer(7)]],
    device bfloat*         inj      [[buffer(8)]],
    constant HcParams&     params   [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    if (rows == 0u || rows > 4u) return;
    threadgroup float tg_buf[64];
    const bool has_inject = (params.has_inject != 0u);
    const bool inj_part_mode = has_inject && ((params.flags & HC_FLAG_INJ_PART) != 0u);
    const uint tg = tg_pos.y + tg_pos.x;
    if (rows == 1u)      hc_down_v5_rps2<1u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b, act, inj, tg_buf, has_inject, inj_part_mode, tg, sg, lane);
    else if (rows == 2u) hc_down_v5_rps2<2u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b, act, inj, tg_buf, has_inject, inj_part_mode, tg, sg, lane);
    else if (rows == 3u) hc_down_v5_rps2<3u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b, act, inj, tg_buf, has_inject, inj_part_mode, tg, sg, lane);
    else                 hc_down_v5_rps2<4u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b, act, inj, tg_buf, has_inject, inj_part_mode, tg, sg, lane);
}

kernel void qwen4_hc_down_mma_q8(
    const device bfloat*   xn       [[buffer(0)]],
    const device uint32_t* down_w   [[buffer(1)]],
    const device bfloat*   down_s   [[buffer(2)]],
    const device bfloat*   down_b   [[buffer(3)]],
    const device uint32_t* inject_w [[buffer(4)]],
    const device bfloat*   inject_s [[buffer(5)]],
    const device bfloat*   inject_b [[buffer(6)]],
    device bfloat*         act      [[buffer(7)]],
    device bfloat*         inj      [[buffer(8)]],
    constant HcParams&     params   [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row_base = tg_pos.z * 8u;
    if (row_base >= params.rows) return;
    threadgroup half4 tg_buf4[1024];
    const bool has_inject = (params.has_inject != 0u);
    const bool inj_part_mode = has_inject && ((params.flags & HC_FLAG_INJ_PART) != 0u);
    const uint n_rows = min(8u, params.rows - row_base);
    const uint tg = tg_pos.y + tg_pos.x;
    if (inj_part_mode || !has_inject) {
        const device uint32_t* inj_arg = inj_part_mode
            ? reinterpret_cast<const device uint32_t*>(reinterpret_cast<const device float*>(inject_w) + ulong(row_base) * (HC_S * HC_S))
            : inject_w;
        hc_down_v5_mma<true>(
            xn + ulong(row_base) * HC_K, down_w, down_s, down_b, inj_arg, inject_s, inject_b,
            act + ulong(row_base) * HC_LOWRANK, inj + ulong(row_base) * HC_S,
            reinterpret_cast<threadgroup half*>(tg_buf4),
            n_rows, has_inject, inj_part_mode, tg, sg, lane
        );
    } else {
        hc_down_v5_mma<false>(
            xn + ulong(row_base) * HC_K, down_w, down_s, down_b, inject_w, inject_s, inject_b,
            act + ulong(row_base) * HC_LOWRANK, inj + ulong(row_base) * HC_S,
            reinterpret_cast<threadgroup half*>(tg_buf4),
            n_rows, true, false, tg, sg, lane
        );
    }
}

// ============================================================================
// 5. qwen4_hc_up_v5_q8 & qwen4_hc_up_mma_q8
// ============================================================================
template <uint ROWS>
static inline void hc_up_v5_impl(
    const threadgroup float4* acts4_flat, const device bfloat* xn,
    const device uint32_t* up_w, const device bfloat* up_s, const device bfloat* up_b,
    device bfloat* mixed, uint tg, uint sg, uint lane
) {
    #pragma clang fp reassociate(off)
    constexpr uint ROW_U2 = HC_LOWRANK / 8u;
    const uint s = lane >> 3u, sub = lane & 7u, gq = sub >> 1u;

    #pragma unroll
    for (uint hi = 0u; hi < 4u; ++hi) {
        const uint h = tg * 16u + sg * 4u + hi;
        const uint n = s * HC_H + h;
        const device uint2* W2 = reinterpret_cast<const device uint2*>(up_w) + n * ROW_U2 + sub * 4u;
        const float sc = float(up_s[n * 4u + gq]), bi = float(up_b[n * 4u + gq]);
        float acc[ROWS] = {};

        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint2  p  = W2[c];
            const float4 w0 = fma(q4_q8_unpack_swar(p.x), sc, bi);
            const float4 w1 = fma(q4_q8_unpack_swar(p.y), sc, bi);
            #pragma unroll
            for (uint m = 0u; m < ROWS; ++m) {
                const uint a_base = (m * 8u + sub) * 9u + c * 2u;
                acc[m] += dot(w0, acts4_flat[a_base]) + dot(w1, acts4_flat[a_base + 1u]);
            }
        }
        #pragma unroll
        for (uint m = 0u; m < ROWS; ++m) {
            float v = acc[m];
            v += simd_shuffle_xor(v, ushort(1u));
            v += simd_shuffle_xor(v, ushort(2u));
            v += simd_shuffle_xor(v, ushort(4u));
            float gv = (sub == 0u) ? (precise::divide(1.0f, 1.0f + fast::exp(-v)) * float(xn[m * HC_K + n])) : 0.0f;
            gv += simd_shuffle_down(gv, ushort(8u));
            gv += simd_shuffle_down(gv, ushort(16u));
            if (lane == 0u) mixed[m * HC_H + h] = bfloat(gv * 0.25f);
        }
    }
}

static inline void hc_up_v5_mma(
    threadgroup half* tg_h, const device bfloat* xn, const device bfloat* act,
    const device uint32_t* up_w, const device bfloat* up_s, const device bfloat* up_b,
    device bfloat* mixed, uint rows, uint tg, uint sg, uint lane
) {
    threadgroup half* act_s = tg_h;
    threadgroup half* w_sg  = tg_h + 2048u + sg * 512u;

    const uint tid = sg * 32u + lane, tot_v4 = rows * 64u;
    for (uint i = tid; i < 8u * 64u; i += 128u) {
        const uint m = i >> 6u, c = (i & 63u) << 2u;
        *reinterpret_cast<threadgroup half4*>(act_s + m * 256u + c) =
            (i < tot_v4) ? q4_clamp_h4(q4_ld_bf16x4(act + (i << 2u))) : half4(0.0h);
    }

    const uint h0 = tg * 16u, n0 = sg * HC_H + h0;
    const uint r_half = lane >> 2u, c_off = (lane & 3u) * 8u;
    const device uint2* W2_a = reinterpret_cast<const device uint2*>(up_w) + (n0 + r_half) * 32u + (lane & 3u);
    const device uint2* W2_b = W2_a + 8u * 32u;
    const float4 sc_a = q4_ld_bf16x4(up_s + (n0 + r_half) * 4u);
    const float4 bi_a = q4_ld_bf16x4(up_b + (n0 + r_half) * 4u);
    const float4 sc_b = q4_ld_bf16x4(up_s + (n0 + r_half + 8u) * 4u);
    const float4 bi_b = q4_ld_bf16x4(up_b + (n0 + r_half + 8u) * 4u);

    uint2 pa = W2_a[0u], pb = W2_b[0u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
        const uint g = t >> 1u;
        const float sa = sc_a[g], ba = bi_a[g], sb = sc_b[g], bb = bi_b[g];
        *reinterpret_cast<threadgroup half4*>(w_sg + r_half * 32u + c_off + 0u)        = half4(fma(q4_q8_unpack_swar(pa.x), sa, ba));
        *reinterpret_cast<threadgroup half4*>(w_sg + r_half * 32u + c_off + 4u)        = half4(fma(q4_q8_unpack_swar(pa.y), sa, ba));
        *reinterpret_cast<threadgroup half4*>(w_sg + (r_half + 8u) * 32u + c_off + 0u) = half4(fma(q4_q8_unpack_swar(pb.x), sb, bb));
        *reinterpret_cast<threadgroup half4*>(w_sg + (r_half + 8u) * 32u + c_off + 4u) = half4(fma(q4_q8_unpack_swar(pb.y), sb, bb));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t < 7u) { pa = W2_a[(t + 1u) * 4u]; pb = W2_b[(t + 1u) * 4u]; }
        const uint k_base = t * 32u;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_mat, b0_mat, b1_mat;
            simdgroup_load(a_mat,  act_s + k_base + kk, 256u);
            simdgroup_load(b0_mat, w_sg + kk, 32u, ulong2(0, 0), true);
            simdgroup_load(b1_mat, w_sg + 8u * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, a_mat, b0_mat, acc0);
            simdgroup_multiply_accumulate(acc1, a_mat, b1_mat, acc1);
        }
        if (t < 7u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* out_all = reinterpret_cast<threadgroup float*>(tg_h);
    threadgroup float* out_sg  = out_all + sg * 128u;
    simdgroup_store(acc0, out_sg + 0u, 16u);
    simdgroup_store(acc1, out_sg + 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < rows * 16u) {
        const uint m = tid >> 4u, hl = tid & 15u, h = h0 + hl, off = m * 16u + hl;
        const device bfloat* xnr = xn + m * HC_K + h;
        const float g0 = (1.0f / (1.0f + metal::exp(-out_all[0u * 128u + off]))) * float(xnr[0u * HC_H]);
        const float g1 = (1.0f / (1.0f + metal::exp(-out_all[1u * 128u + off]))) * float(xnr[1u * HC_H]);
        const float g2 = (1.0f / (1.0f + metal::exp(-out_all[2u * 128u + off]))) * float(xnr[2u * HC_H]);
        const float g3 = (1.0f / (1.0f + metal::exp(-out_all[3u * 128u + off]))) * float(xnr[3u * HC_H]);
        mixed[m * HC_H + h] = bfloat(((g0 + g1) + (g2 + g3)) * 0.25f);
    }
}

kernel void qwen4_hc_up_v5_q8(
    const device bfloat*   xn     [[buffer(0)]],
    const device bfloat*   act    [[buffer(1)]],
    const device uint32_t* up_w   [[buffer(2)]],
    const device bfloat*   up_s   [[buffer(3)]],
    const device bfloat*   up_b   [[buffer(4)]],
    device bfloat*         mixed  [[buffer(5)]],
    constant HcParams&     params [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows, tg = tg_pos.y + tg_pos.x;
    if (rows == 0u || rows > 4u || tg >= 128u) return;

    threadgroup float4 tg_buf4[288];
    const uint tid = sg * 32u + lane, tot_v4 = rows * 64u;
    for (uint i = tid; i < tot_v4; i += 128u) {
        tg_buf4[((i >> 6u) * 8u + ((i >> 3u) & 7u)) * 9u + (i & 7u)] = q4_ld_bf16x4(act + (i << 2u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rows == 1u)      hc_up_v5_impl<1u>(tg_buf4, xn, up_w, up_s, up_b, mixed, tg, sg, lane);
    else if (rows == 2u) hc_up_v5_impl<2u>(tg_buf4, xn, up_w, up_s, up_b, mixed, tg, sg, lane);
    else if (rows == 3u) hc_up_v5_impl<3u>(tg_buf4, xn, up_w, up_s, up_b, mixed, tg, sg, lane);
    else                 hc_up_v5_impl<4u>(tg_buf4, xn, up_w, up_s, up_b, mixed, tg, sg, lane);
}

kernel void qwen4_hc_up_mma_q8(
    const device bfloat*   xn     [[buffer(0)]],
    const device bfloat*   act    [[buffer(1)]],
    const device uint32_t* up_w   [[buffer(2)]],
    const device bfloat*   up_s   [[buffer(3)]],
    const device bfloat*   up_b   [[buffer(4)]],
    device bfloat*         mixed  [[buffer(5)]],
    constant HcParams&     params [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row_base = tg_pos.z * 8u, tg = tg_pos.y + tg_pos.x;
    if (row_base >= params.rows || tg >= 128u) return;
    threadgroup half4 tg_buf4[1024];
    hc_up_v5_mma(
        reinterpret_cast<threadgroup half*>(tg_buf4),
        xn + ulong(row_base) * HC_K, act + ulong(row_base) * HC_LOWRANK,
        up_w, up_s, up_b, mixed + ulong(row_base) * HC_H,
        min(8u, params.rows - row_base), tg, sg, lane
    );
}

// ============================================================================
// 6 & 7. Prefill HC Activation & Tail/Inject (R > 16)
// ============================================================================
#pragma clang fp contract(off)
kernel void qwen4_hc_prefill_silu_div4(
    const device bfloat* raw_down [[buffer(0)]],
    device bfloat*       act      [[buffer(1)]],
    constant HcParams&   params   [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint lowrank = (params.hc_lowrank != 0u) ? params.hc_lowrank : HC_LOWRANK;
    if (idx >= params.rows * lowrank) return;
    const float inv_hc = (params.hc_count == 0u || params.hc_count == HC_S) ? 0.25f : (1.0f / float(params.hc_count));
    act[idx] = q4_silu_bf16(bfloat(float(raw_down[idx]) * inv_hc));
}

kernel void qwen4_hc_prefill_tail_inject(
    const device bfloat*   xn       [[buffer(0)]],
    const device bfloat*   up_raw   [[buffer(1)]],
    const device uint32_t* inject_w [[buffer(2)]],
    const device bfloat*   inject_s [[buffer(3)]],
    const device bfloat*   inject_b [[buffer(4)]],
    device bfloat*         mixed    [[buffer(5)]],
    device bfloat*         inj      [[buffer(6)]],
    constant HcParams&     params   [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    #pragma clang fp reassociate(off)
    const uint row = tg_pos.z;
    if (row >= params.rows) return;

    constexpr uint ROW_BYTES = HC_K, GROUPS = HC_K / 64u, PER = HC_K / 256u, VT = HC_H / PER;
    const bool has_inject = (params.has_inject != 0u);
    const bool use_raw    = (params.flags & HC_FLAG_INJ_RAW) != 0u;
    const bool do_q8_inj  = has_inject && !use_raw;

    threadgroup bfloat xs[HC_H];
    threadgroup float  part[HC_S][8];
    const device bfloat*  xn_r           = xn + (size_t)row * HC_K;
    const device bfloat*  up_r           = up_raw + (size_t)row * HC_K;
    const device uint8_t* inject_w_bytes = reinterpret_cast<const device uint8_t*>(inject_w);

    float acc[HC_NORM_PER];
    for (uint s = 0u; s < HC_S; ++s) {
        #pragma unroll
        for (uint i = 0u; i < HC_NORM_PER; ++i) {
            const uint h = t + i * 256u, n = s * HC_H + h;
            const bfloat x = xn_r[n];
            if (do_q8_inj) xs[h] = x;
            const float g = q4_round_bf16(precise::divide(1.0f, 1.0f + fast::exp(-float(up_r[n]))));
            const float p = q4_round_bf16(g * float(x));
            acc[i] = (s == 0u) ? p : q4_round_bf16(acc[i] + p);
        }
        if (do_q8_inj) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < VT) {
                float res[HC_S] = {};
                float xv[4];
                const uint e0 = t * PER;
                for (uint e = e0; e < e0 + PER; e += 4u) {
                    const float sum = hc_load_vector_tg_q8(xs + e, xv);
                    const uint ge = s * HC_H + e, g = ge >> 6u;
                    #pragma unroll
                    for (uint r = 0u; r < HC_S; ++r) {
                        res[r] += hc_qdot_q8(inject_w_bytes + r * ROW_BYTES + ge, xv,
                                             float(inject_s[r * GROUPS + g]), float(inject_b[r * GROUPS + g]), sum);
                    }
                }
                #pragma unroll
                for (uint r = 0u; r < HC_S; ++r) {
                    const float v = simd_sum(res[r]);
                    if (lane == 0u) part[r][s * (VT / 32u) + sg] = v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device bfloat* mixed_r = mixed + (size_t)row * HC_H;
    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) mixed_r[t + i * 256u] = bfloat(acc[i] * 0.25f);

    if (has_inject && t < HC_S) {
        float v = 0.0f;
        if (use_raw) {
            v = float(reinterpret_cast<const device bfloat*>(inject_w)[(size_t)row * HC_S + t]);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) v += part[t][i];
        }
        const float q    = q4_round_bf16(q4_round_bf16(v) * 0.25f);
        const float gate = q4_round_bf16(precise::divide(1.0f, 1.0f + fast::exp(-q)));
        inj[(size_t)row * HC_S + t] = bfloat(2.0f * gate);
    }
}
