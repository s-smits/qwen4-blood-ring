#include "common.h"

// ============================================================================
// Qwen4-35B-A3B Hyper-Connection Kernels (Metal 4 Apple7, ZERO MLX)
//   H = 2048, S = 4, K = 8192, R_low = 256, Q8 g64 weights.
//   HcParams.flags: bit0 = zero-centered (1+w), bit1 = precise::rsqrt,
//                   bit2 = precomputed BF16 inj_raw at buffer(2).
// ============================================================================

constant constexpr uint HC_FLAG_ZERO_CENTERED = 1u;
constant constexpr uint HC_FLAG_PRECISE_RSQRT = 2u;
constant constexpr uint HC_FLAG_INJ_RAW       = 4u;
constant constexpr uint HC_FLAG_WRITE_ANE_S32 = 8u;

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
    return precise::rsqrt(denom);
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
// 1 & 2. qwen4_hc_fused_norm / qwen4_hc_fused_write_norm / qwen4_hc_oxil_reduce_write_{norm,only}
//    Dispatch: grid=(1, 4, R), TG=(256, 1, 1) for all variants (1 stream/TG -> 32 TGs at R=8,
//    eliminating the 8-TG wave-2 cliff on 7-core Apple7 and 7 serial barriers/TG).
// ============================================================================
template<bool WITH_NORM>
static inline void hc_oxil_reduce_write_impl(
    const device bfloat* h,
    const device bfloat* d_part,
    const device float*  scores,
    const device bfloat* shared_y,
    const device float*  shgate,
    const device bfloat* prev_inj,
    const device bfloat* w,
    device bfloat*       h_out,
    device bfloat*       xn,
    constant HcParams&   params,
    threadgroup float*   part,
    uint3 tg_pos, uint t, uint sg, uint lane
) {
    const uint row = tg_pos.z, s = tg_pos.y;
    if (row >= params.rows || s >= HC_S) return;

    const uint ox_flags = params.bits_down;
    const ulong base_ts = ulong(row) * 8ul;
    const device float* sc = scores + ulong(row) * 8ul;
    const float s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
    const float s4 = sc[4], s5 = sc[5], s6 = sc[6], s7 = sc[7];
    const bool is_ane = (ox_flags & Q4_OX_FLAG_ANE_S32_OUT) != 0u;
    const bool add_sh = !is_ane && ((ox_flags & Q4_OX_FLAG_ADD_SHARED) != 0u);
    const bool preg   = (ox_flags & Q4_OX_FLAG_SHARED_PREGATED) != 0u;
    const float shg   = (add_sh && !preg) ? shgate[row] : 1.0f;
    const device half* ane_s32 = reinterpret_cast<const device half*>(shared_y);

    const size_t base = size_t(row) * HC_K + size_t(s) * HC_H;
    const float g = float(prev_inj[size_t(row) * HC_S + s]);

    if (!WITH_NORM) {
        // Vectorized 128-bit path (zero simd_sum order sensitivity, 0-ULP bit-exact, 0 barriers).
        #pragma clang fp contract(off)
        const ulong k8 = ulong(t) << 3ul;
        float4 a0, b0, a1, b1;
        q4_load_part(d_part + (base_ts + 0ul) * HC_H + k8, s0, a0, b0);
        q4_load_part(d_part + (base_ts + 1ul) * HC_H + k8, s1, a1, b1);
        float4 lo = a0 * s0 + a1 * s1;
        float4 hi = b0 * s0 + b1 * s1;

        q4_load_part(d_part + (base_ts + 2ul) * HC_H + k8, s2, a0, b0);
        q4_load_part(d_part + (base_ts + 3ul) * HC_H + k8, s3, a1, b1);
        lo += (a0 * s2 + a1 * s3);
        hi += (b0 * s2 + b1 * s3);

        q4_load_part(d_part + (base_ts + 4ul) * HC_H + k8, s4, a0, b0);
        q4_load_part(d_part + (base_ts + 5ul) * HC_H + k8, s5, a1, b1);
        lo += (a0 * s4 + a1 * s5);
        hi += (b0 * s4 + b1 * s5);

        q4_load_part(d_part + (base_ts + 6ul) * HC_H + k8, s6, a0, b0);
        q4_load_part(d_part + (base_ts + 7ul) * HC_H + k8, s7, a1, b1);
        lo += (a0 * s6 + a1 * s7);
        hi += (b0 * s6 + b1 * s7);

        if (is_ane) {
            lo = q4_round_bf16x4(lo) + q4_round_bf16x4(float4(
                float(ane_s32[(k8 + 0ul) * 32ul + row]),
                float(ane_s32[(k8 + 1ul) * 32ul + row]),
                float(ane_s32[(k8 + 2ul) * 32ul + row]),
                float(ane_s32[(k8 + 3ul) * 32ul + row])));
            hi = q4_round_bf16x4(hi) + q4_round_bf16x4(float4(
                float(ane_s32[(k8 + 4ul) * 32ul + row]),
                float(ane_s32[(k8 + 5ul) * 32ul + row]),
                float(ane_s32[(k8 + 6ul) * 32ul + row]),
                float(ane_s32[(k8 + 7ul) * 32ul + row])));
        } else if (add_sh) {
            float4 sy0, sy1;
            q4_ld_bf16x8(shared_y + ulong(row) * HC_H + k8, sy0, sy1);
            if (preg) { lo += sy0; hi += sy1; }
            else      { lo = fma(shg, sy0, lo); hi = fma(shg, sy1, hi); }
        }
        lo = q4_round_bf16x4(lo);
        hi = q4_round_bf16x4(hi);
        float4 h0, h1;
        q4_ld_bf16x8(h + base + k8, h0, h1);
        q4_st_bf16x8(h_out + base + k8, h0 + q4_round_bf16x4(lo * g), h1 + q4_round_bf16x4(hi * g));
        return;
    }

    // Keep strided `k = t + i * 256` for 0-ULP exact `simd_sum` order matching `hc_norm_impl`,
    // streaming `br` directly into `v[i]` (eliminates `vbr[8]` register array & 6 of 7 barriers).
    // Scope `fp contract(off)` strictly to `br` so `ss += y * y` and `hc_inv_rms` match `hc_norm_impl` to 0 ULP.
    const device bfloat* xp = h + base;
    const device bfloat* wp = w + size_t(s) * HC_H;
    device bfloat* op_h = h_out + base;
    device bfloat* op_x = xn + base;
    float v[HC_NORM_PER];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) {
        const uint k = t + i * 256u;
        float br;
        {
            #pragma clang fp contract(off)
            const float a0 = (s0 != 0.0f) ? float(d_part[(base_ts + 0ul) * HC_H + k]) * s0 : 0.0f;
            const float a1 = (s1 != 0.0f) ? float(d_part[(base_ts + 1ul) * HC_H + k]) * s1 : 0.0f;
            const float a2 = (s2 != 0.0f) ? float(d_part[(base_ts + 2ul) * HC_H + k]) * s2 : 0.0f;
            const float a3 = (s3 != 0.0f) ? float(d_part[(base_ts + 3ul) * HC_H + k]) * s3 : 0.0f;
            const float a4 = (s4 != 0.0f) ? float(d_part[(base_ts + 4ul) * HC_H + k]) * s4 : 0.0f;
            const float a5 = (s5 != 0.0f) ? float(d_part[(base_ts + 5ul) * HC_H + k]) * s5 : 0.0f;
            const float a6 = (s6 != 0.0f) ? float(d_part[(base_ts + 6ul) * HC_H + k]) * s6 : 0.0f;
            const float a7 = (s7 != 0.0f) ? float(d_part[(base_ts + 7ul) * HC_H + k]) * s7 : 0.0f;
            br = a0 + a1;
            br += (a2 + a3);
            br += (a4 + a5);
            br += (a6 + a7);
            if (is_ane) {
                br = q4_round_bf16(br) + q4_round_bf16(float(ane_s32[ulong(k) * 32ul + row]));
            } else if (add_sh) {
                const float sy = float(shared_y[ulong(row) * HC_H + k]);
                br = preg ? (br + sy) : fma(shg, sy, br);
            }
            br = q4_round_bf16(br);
        }
        const float y = q4_round_bf16(float(xp[k]) + q4_round_bf16(br * g));
        v[i] = y;
        ss += y * y;
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((part[0] + part[1]) + (part[2] + part[3]))
                    + ((part[4] + part[5]) + (part[6] + part[7]));
    const float inv = hc_inv_rms(tot, params);
    const bool zero_centered = (params.flags & HC_FLAG_ZERO_CENTERED) != 0u;
    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) {
        const uint k = t + i * 256u;
        const float sc_w = zero_centered ? (1.0f + float(wp[k])) : float(wp[k]);
        op_h[k] = bfloat(v[i]);
        op_x[k] = bfloat(v[i] * inv * sc_w);
    }
}

kernel void qwen4_hc_oxil_reduce_write_norm(
    const device bfloat* h        [[buffer(0)]],
    const device bfloat* d_part   [[buffer(1)]],
    const device float*  scores   [[buffer(2)]],
    const device bfloat* shared_y [[buffer(3)]],
    const device float*  shgate   [[buffer(4)]],
    const device bfloat* prev_inj [[buffer(5)]],
    const device bfloat* w        [[buffer(6)]],
    device bfloat*       h_out    [[buffer(7)]],
    device bfloat*       xn       [[buffer(8)]],
    constant HcParams&   params   [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part[8];
    hc_oxil_reduce_write_impl<true>(h, d_part, scores, shared_y, shgate, prev_inj, w, h_out, xn, params, part, tg_pos, t, sg, lane);
}

kernel void qwen4_hc_oxil_reduce_write_only(
    const device bfloat* h        [[buffer(0)]],
    const device bfloat* d_part   [[buffer(1)]],
    const device float*  scores   [[buffer(2)]],
    const device bfloat* shared_y [[buffer(3)]],
    const device float*  shgate   [[buffer(4)]],
    const device bfloat* prev_inj [[buffer(5)]],
    device bfloat*       h_out    [[buffer(6)]],
    constant HcParams&   params   [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part[8];
    hc_oxil_reduce_write_impl<false>(h, d_part, scores, shared_y, shgate, prev_inj, nullptr, h_out, nullptr, params, part, tg_pos, t, sg, lane);
}
template<bool WITH_WRITE, bool PAIR = false>
static inline void hc_norm_impl(
    const device bfloat* h,
    const device bfloat* branch,
    const device bfloat* prev_inj,
    const device bfloat* w,
    device bfloat*       h_out,
    device bfloat*       xn,
    constant HcParams&   params,
    threadgroup float*   part,
    uint3 tg_pos, uint t, uint sg, uint lane, const device bfloat* peer
) {
    const uint row = tg_pos.z, s = tg_pos.y;
    if (row >= params.rows || s >= HC_S) return;

    const size_t base = (size_t)row * HC_K + (size_t)s * HC_H;
    const device bfloat* xp = h + base;
    const device bfloat* bp = WITH_WRITE ? (branch + (size_t)row * HC_H) : nullptr;
    const float          g  = WITH_WRITE ? float(prev_inj[(size_t)row * HC_S + s]) : 0.0f;
    const device bfloat* wp = w + (size_t)s * HC_H;

    // Keep strided `k = t + i * 256` to match MLX's exact simd_sum reduction order (0-ULP
    // parity on `inv`, avoiding near-tie top-8 MoE router flips across 10-layer prefill64).
    float v[HC_NORM_PER];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) {
        const uint k = t + i * 256u;
        float y = float(xp[k]);
        if (WITH_WRITE) {
            float vbr = float(bp[k]);
            if (PAIR) vbr = q4_round_bf16(vbr + float(peer[size_t(row) * HC_H + k]));
            y = q4_round_bf16(y + q4_round_bf16(vbr * g));
        }
        v[i] = y;
        ss += y * y;
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot = ((part[0] + part[1]) + (part[2] + part[3]))
                    + ((part[4] + part[5]) + (part[6] + part[7]));
    const float inv = hc_inv_rms(tot, params);
    const bool zero_centered = (params.flags & HC_FLAG_ZERO_CENTERED) != 0u;
    device bfloat* op_h = WITH_WRITE ? (h_out + base) : nullptr;
    device bfloat* op_x = xn + base;

    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) {
        const uint k = t + i * 256u;
        const float sc = zero_centered ? (1.0f + float(wp[k])) : float(wp[k]);
        if (WITH_WRITE) op_h[k] = bfloat(v[i]);
        op_x[k] = bfloat(v[i] * inv * sc);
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
    threadgroup float part[8];
    hc_norm_impl<false>(h, nullptr, nullptr, w, nullptr, xn, params, part, tg_pos, t, sg, lane, nullptr);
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
    threadgroup float part[8];
    hc_norm_impl<true>(h, branch, prev_inj, w, h_out, xn, params, part, tg_pos, t, sg, lane, nullptr);
}

kernel void qwen4_hc_fused_pair_write_norm(
    const device bfloat* h        [[buffer(0)]],
    const device bfloat* branch   [[buffer(1)]],
    const device bfloat* peer     [[buffer(2)]],
    const device bfloat* prev_inj [[buffer(3)]],
    const device bfloat* w        [[buffer(4)]],
    device bfloat*       h_out    [[buffer(5)]],
    device bfloat*       xn       [[buffer(6)]],
    constant HcParams&   params   [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part[8];
    hc_norm_impl<true, true>(h, branch, prev_inj, w, h_out, xn, params, part, tg_pos, t, sg, lane, peer);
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
    const uint k8 = t << 3u;
    const float g = float(prev_inj[(size_t)row * HC_S + s]);
    float4 h0, h1, b0, b1;
    q4_ld_bf16x8(h + base + k8, h0, h1);
    q4_ld_bf16x8(branch + (size_t)row * HC_H + k8, b0, b1);
    q4_st_bf16x8(h_out + base + k8, h0 + q4_round_bf16x4(b0 * g), h1 + q4_round_bf16x4(b1 * g));
}

kernel void qwen4_hc_pair_write_only(
    const device bfloat* h        [[buffer(0)]],
    const device bfloat* branch   [[buffer(1)]],
    const device bfloat* peer     [[buffer(2)]],
    const device bfloat* prev_inj [[buffer(3)]],
    device bfloat*       h_out    [[buffer(4)]],
    constant HcParams&   params   [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    const uint row = tg_pos.z, s = tg_pos.y;
    if (row >= params.rows || s >= HC_S) return;

    const size_t base = (size_t)row * HC_K + (size_t)s * HC_H;
    const uint k8 = t << 3u;
    const float g = float(prev_inj[(size_t)row * HC_S + s]);
    float4 h0, h1, b0, b1;
    q4_ld_bf16x8(h + base + k8, h0, h1);
    q4_ld_bf16x8(branch + (size_t)row * HC_H + k8, b0, b1);
    float4 p0, p1;
    q4_ld_bf16x8(peer + size_t(row) * HC_H + k8, p0, p1);
    b0 = q4_round_bf16x4(b0 + p0);
    b1 = q4_round_bf16x4(b1 + p1);
    q4_st_bf16x8(h_out + base + k8, h0 + q4_round_bf16x4(b0 * g), h1 + q4_round_bf16x4(b1 * g));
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
    bool has_inject, uint tg, uint sg, uint lane
) {
    #pragma clang fp reassociate(off)
    constexpr uint K = HC_K, R_LOW = HC_LOWRANK, HC = HC_S;
    constexpr uint SLICE = K / 4u, GROUPS = K / 64u, S_GROUPS = SLICE / 64u;
    constexpr uint ROW_U2 = K / 8u, S_U2 = SLICE / 8u, ROWS_PER_TG = 4u;
    constexpr uint N_DOWN_TGS = R_LOW / ROWS_PER_TG;

    if (tg >= N_DOWN_TGS + (has_inject ? (HC / ROWS_PER_TG) : 0u)) return;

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
    const uint tg = tg_pos.y + tg_pos.x;
    if (rows == 1u)      hc_down_v5_rps2<1u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b, act, inj, tg_buf, has_inject, tg, sg, lane);
    else if (rows == 2u) hc_down_v5_rps2<2u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b, act, inj, tg_buf, has_inject, tg, sg, lane);
    else if (rows == 3u) hc_down_v5_rps2<3u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b, act, inj, tg_buf, has_inject, tg, sg, lane);
    else                 hc_down_v5_rps2<4u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b, act, inj, tg_buf, has_inject, tg, sg, lane);
}

// Split-K (K_SPLIT=16) BN=32 BK=64 half8x8 MMA down + inject projection:
//   8 down N-tiles (+1 inject N-tile) x 16 K-splits = 128/144 TGs, 5.76 KiB (M<=8) / 6.91 KiB (M<=16)
//   TG SRAM (5 / 4 TGs/core on Apple7 -> full occupancy & balanced waves).
//   All 4 SGs share one Xs[TILE_M][72] tile (3.7x less xn L2 traffic, 15 uniform TG barriers vs 63).
template <uint TILE_M>
static inline void hc_down_split16_impl(
    const device bfloat*   xn,
    const device uint32_t* down_w, const device bfloat* down_s, const device bfloat* down_b,
    const device uint32_t* inject_w, const device bfloat* inject_s, const device bfloat* inject_b,
    device float* partials, threadgroup half* tg_h,
    uint rows, bool has_inject, uint tg_k, uint tg_n, uint sg, uint lane
) {
    constexpr uint N_DOWN_TGS = HC_LOWRANK / 32u; // 8
    constexpr uint K_SLICE    = HC_K / 16u;       // 512
    constexpr uint BK         = 64u;
    constexpr uint K_ITERS    = K_SLICE / BK;     // 8
    constexpr uint BK_PAD     = BK + 8u;
    constexpr uint NM         = TILE_M / 8u;
    constexpr uint PART_N     = HC_LOWRANK + HC_S; // 260
    if (tg_k >= 16u || tg_n >= N_DOWN_TGS + (has_inject ? 1u : 0u)) return;

    const bool is_down      = tg_n < N_DOWN_TGS;
    const uint col_base     = is_down ? (tg_n * 32u) : 0u;
    const uint valid_n      = is_down ? 32u : HC_S;
    const uint out_col_base = is_down ? (tg_n * 32u) : HC_LOWRANK;

    const uint tid = sg * 32u + lane;
    threadgroup half* Xs = tg_h;
    threadgroup half* Ws = tg_h + TILE_M * BK_PAD;

    const uint xr = (TILE_M == 8u) ? (tid >> 4u) : (tid >> 3u);
    const uint xc = (TILE_M == 8u) ? ((tid & 15u) << 2u) : ((tid & 7u) << 3u);
    const uint xm32 = (xr < rows) ? 0xFFFFFFFFu : 0u;
    const device ushort4* x_row4 = reinterpret_cast<const device ushort4*>(
        xn + ulong(min(xr, rows - 1u)) * HC_K + ulong(tg_k) * K_SLICE + xc);
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);

    const uint wr = tid >> 2u, wc_q = tid & 3u;
    const uint wc = wc_q << 4u;
    const bool w_ok = wr < valid_n;
    const uint w_row_s = col_base + (w_ok ? wr : 0u);
    const ushort wm = w_ok ? ushort(0xFFFFu) : ushort(0u);
    const device uint4* W4 = reinterpret_cast<const device uint4*>(is_down ? down_w : inject_w)
                           + ulong(w_row_s) * 512ul + ulong(tg_k) * 32ul + ulong(wc_q);
    const device ushort* Sp = reinterpret_cast<const device ushort*>(is_down ? down_s : inject_s)
                            + ulong(w_row_s) * 128ul + ulong(tg_k) * 8ul;
    const device ushort* Bp = reinterpret_cast<const device ushort*>(is_down ? down_b : inject_b)
                            + ulong(w_row_s) * 128ul + ulong(tg_k) * 8ul;
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wc);

    uint4 pf_w0 = W4[0u];
    ushort2 pf_sb = ushort2(Sp[0u], Bp[0u]) & wm;

    simdgroup_float8x8 acc[NM];
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < NM; ++mb) acc[mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_n = sg * 8u;
    for (uint t = 0u; t < K_ITERS; ++t) {
        if (TILE_M == 8u) {
            const ushort4 raw = x_row4[t * 16u] & ushort(xm32);
            xdst[0u] = q4_clamp_h4(q4_u16x4_to_f4(raw));
        } else {
            const uint4 raw = (*reinterpret_cast<const device uint4*>(x_row4 + t * 16u)) & xm32;
            float4 f0, f1;
            q4_uint4_to_f32x2(raw, f0, f1);
            xdst[0u] = q4_clamp_h4(f0);
            xdst[1u] = q4_clamp_h4(f1);
        }

        const float2 sbf = as_type<float2>(uint2(pf_sb) << 16u);
        wdst[0u] = q4_clamp_h4(fma(q4_q8_unpack_swar(pf_w0.x), sbf.x, sbf.y));
        wdst[1u] = q4_clamp_h4(fma(q4_q8_unpack_swar(pf_w0.y), sbf.x, sbf.y));
        wdst[2u] = q4_clamp_h4(fma(q4_q8_unpack_swar(pf_w0.z), sbf.x, sbf.y));
        wdst[3u] = q4_clamp_h4(fma(q4_q8_unpack_swar(pf_w0.w), sbf.x, sbf.y));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t + 1u < K_ITERS) {
            pf_w0 = W4[(t + 1u) * 4u];
            pf_sb = ushort2(Sp[t + 1u], Bp[t + 1u]) & wm;
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 b_mat;
            simdgroup_load(b_mat, Ws + sg_n * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint mb = 0u; mb < NM; ++mb) {
                simdgroup_half8x8 a_mat;
                simdgroup_load(a_mat, Xs + (mb * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[mb], a_mat, b_mat, acc[mb]);
            }
        }
        if (t + 1u < K_ITERS) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* p_base = partials + ulong(tg_k) * ulong(rows) * PART_N;
    if (is_down && rows == TILE_M) {
        #pragma clang loop unroll(full)
        for (uint mb = 0u; mb < NM; ++mb) {
            simdgroup_store(acc[mb], p_base + ulong(mb * 8u) * PART_N + out_col_base + sg_n, PART_N, ulong2(0, 0), false);
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint STAGE_LD = 36u;
    threadgroup float* stage = reinterpret_cast<threadgroup float*>(tg_h);
    #pragma clang loop unroll(full)
    for (uint mb = 0u; mb < NM; ++mb) {
        simdgroup_store(acc[mb], stage + (mb * 8u) * STAGE_LD + sg_n, STAGE_LD, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_down) {
        const uint m = tid >> 3u, c4 = tid & 7u;
        if (m < rows) {
            *reinterpret_cast<device float4*>(p_base + ulong(m) * PART_N + out_col_base + (c4 << 2u)) =
                *reinterpret_cast<const threadgroup float4*>(stage + m * STAGE_LD + (c4 << 2u));
        }
    } else if (tid < rows) {
        *reinterpret_cast<device float4*>(p_base + ulong(tid) * PART_N + HC_LOWRANK) =
            *reinterpret_cast<const threadgroup float4*>(stage + tid * STAGE_LD);
    }
}

kernel void qwen4_hc_down_mma_q8(
    const device bfloat*   xn       [[buffer(0)]],
    const device uint32_t* down_w   [[buffer(1)]],
    const device bfloat*   down_s   [[buffer(2)]],
    const device bfloat*   down_b   [[buffer(3)]],
    const device uint32_t* inject_w [[buffer(4)]],
    const device bfloat*   inject_s [[buffer(5)]],
    const device bfloat*   inject_b [[buffer(6)]],
    device float*          partials [[buffer(7)]],
    constant HcParams&     params   [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (params.rows == 0u || params.rows > 8u) return;
    alignas(16) threadgroup half tg_h[(8u + 32u) * 72u]; // 5,760 B -> 5 TGs/core on Apple7
    hc_down_split16_impl<8u>(
        xn, down_w, down_s, down_b, inject_w, inject_s, inject_b, partials, tg_h,
        params.rows, params.has_inject != 0u, tg_pos.x, tg_pos.y, sg, lane
    );
}

kernel void qwen4_hc_down_m16_q8(
    const device bfloat*   xn       [[buffer(0)]],
    const device uint32_t* down_w   [[buffer(1)]],
    const device bfloat*   down_s   [[buffer(2)]],
    const device bfloat*   down_b   [[buffer(3)]],
    const device uint32_t* inject_w [[buffer(4)]],
    const device bfloat*   inject_s [[buffer(5)]],
    const device bfloat*   inject_b [[buffer(6)]],
    device float*          partials [[buffer(7)]],
    constant HcParams&     params   [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (params.rows == 0u || params.rows > 16u) return;
    alignas(16) threadgroup half tg_h[(16u + 32u) * 72u]; // 6,912 B -> 4 TGs/core on Apple7
    hc_down_split16_impl<16u>(
        xn, down_w, down_s, down_b, inject_w, inject_s, inject_b, partials, tg_h,
        params.rows, params.has_inject != 0u, tg_pos.x, tg_pos.y, sg, lane
    );
}

// Grid = (2, 1, rows), TG = (64, 1, 1) -> 16 TGs at R=8 (eliminates 8-TG wave-2 cliff on 7-core M1).
kernel void qwen4_hc_down_reduce(
    const device float* partials [[buffer(0)]],
    device bfloat*      act      [[buffer(1)]],
    device bfloat*      inj      [[buffer(2)]],
    constant HcParams&  params   [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint PART_N4 = (HC_LOWRANK + HC_S) / 4u; // 65
    const uint m = tg_pos.z;
    const uint col4 = tg_pos.x * 33u + tid;
    if (m >= params.rows || tid >= 33u || col4 >= PART_N4 || (col4 == 64u && params.has_inject == 0u)) return;
    const device float4* p4 = reinterpret_cast<const device float4*>(partials);
    const ulong split_stride4 = ulong(params.rows) * PART_N4;
    const ulong off4 = ulong(m) * PART_N4 + col4;
    float4 t0 = float4(0.0f), t1 = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; k += 2u) {
        t0 += p4[ulong(k) * split_stride4 + off4];
        t1 += p4[ulong(k + 1u) * split_stride4 + off4];
    }
    const float4 v = (t0 + t1) * 0.25f;
    if (col4 < 64u) {
        q4_st_bf16x4(act + ulong(m) * HC_LOWRANK + (col4 << 2u), float4(
            v.x * q4_sigmoid_fast(v.x),
            v.y * q4_sigmoid_fast(v.y),
            v.z * q4_sigmoid_fast(v.z),
            v.w * q4_sigmoid_fast(v.w)));
    } else {
        q4_st_bf16x4(inj + ulong(m) * HC_S, float4(
            2.0f * q4_sigmoid_fast(v.x),
            2.0f * q4_sigmoid_fast(v.y),
            2.0f * q4_sigmoid_fast(v.z),
            2.0f * q4_sigmoid_fast(v.w)));
    }
}

// ============================================================================
// 5. qwen4_hc_up_v5_q8, qwen4_hc_up_mma_q8 & qwen4_hc_up_m16_q8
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

template <uint TILE_M, uint BK, uint BK_PAD>
static inline void hc_up_v5_mma(
    threadgroup half* tg_h, const device bfloat* xn, const device bfloat* act,
    const device uint32_t* up_w, const device bfloat* up_s, const device bfloat* up_b,
    device bfloat* mixed, device half* ane_out,
    uint row_base, uint total_rows, uint flags,
    uint rows, uint tg, uint sg, uint lane
) {
    constexpr uint K_ITERS = HC_LOWRANK / BK;
    constexpr uint NM = TILE_M / 8u;
    constexpr uint SG_STRIDE = TILE_M * 8u;
    threadgroup half* act_s = tg_h;
    threadgroup half* w_sg  = tg_h + TILE_M * BK_PAD + sg * (8u * BK_PAD);

    const uint tid = sg * 32u + lane;
    const uint h0 = tg * 8u, n0 = sg * HC_H + h0;
    const uint r = lane >> 2u, c = lane & 3u;
    const device uint4* W4 = reinterpret_cast<const device uint4*>(up_w)
                           + ulong(n0 + r) * 16ul + ulong((BK == 128u) ? (c * 2u) : c);
    const float4 sc_f = q4_ld_bf16x4(up_s + ulong(n0 + r) * 4ul);
    const float4 bi_f = q4_ld_bf16x4(up_b + ulong(n0 + r) * 4ul);

    uint4 p0 = W4[0u];
    uint4 p1 = (BK == 128u) ? W4[1u] : W4[4u];

    simdgroup_float8x8 acc[NM];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < NM; ++m) acc[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ar0 = (BK == 128u) ? (tid >> 4u) : (tid >> 3u);
    const uint ac  = (BK == 128u) ? ((tid & 15u) << 3u) : ((tid & 7u) << 3u);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(w_sg + r * BK_PAD + ((BK == 128u) ? (c * 32u) : (c * 16u)));

    for (uint t = 0u; t < K_ITERS; ++t) {
        const uint k_base = t * BK;
        if (BK == 128u) {
            #pragma clang loop unroll(full)
            for (uint mb = 0u; mb < NM; ++mb) {
                const uint ar = mb * 8u + ar0;
                threadgroup half4* adst = reinterpret_cast<threadgroup half4*>(act_s + ar * BK_PAD + ac);
                if (ar < rows) {
                    const uint4 raw = *reinterpret_cast<const device uint4*>(act + ulong(ar) * HC_LOWRANK + k_base + ac);
                    float4 f0, f1;
                    q4_uint4_to_f32x2(raw, f0, f1);
                    adst[0u] = q4_clamp_h4(f0);
                    adst[1u] = q4_clamp_h4(f1);
                } else {
                    adst[0u] = half4(0.0h);
                    adst[1u] = half4(0.0h);
                }
            }
        } else {
            threadgroup half4* adst = reinterpret_cast<threadgroup half4*>(act_s + ar0 * BK_PAD + ac);
            if (ar0 < rows) {
                const uint4 raw = *reinterpret_cast<const device uint4*>(act + ulong(ar0) * HC_LOWRANK + k_base + ac);
                float4 f0, f1;
                q4_uint4_to_f32x2(raw, f0, f1);
                adst[0u] = q4_clamp_h4(f0);
                adst[1u] = q4_clamp_h4(f1);
            } else {
                adst[0u] = half4(0.0h);
                adst[1u] = half4(0.0h);
            }
        }

        const uint g = (BK == 128u) ? (t * 2u + (c >> 1u)) : t;
        const float sa = sc_f[g], ba = bi_f[g];
        const uint4 pw = (BK == 64u && (t & 1u) != 0u) ? p1 : p0;
        wdst[0u] = q4_clamp_h4(fma(q4_q8_unpack_swar(pw.x), sa, ba));
        wdst[1u] = q4_clamp_h4(fma(q4_q8_unpack_swar(pw.y), sa, ba));
        wdst[2u] = q4_clamp_h4(fma(q4_q8_unpack_swar(pw.z), sa, ba));
        wdst[3u] = q4_clamp_h4(fma(q4_q8_unpack_swar(pw.w), sa, ba));
        if (BK == 128u) {
            wdst[4u] = q4_clamp_h4(fma(q4_q8_unpack_swar(p1.x), sa, ba));
            wdst[5u] = q4_clamp_h4(fma(q4_q8_unpack_swar(p1.y), sa, ba));
            wdst[6u] = q4_clamp_h4(fma(q4_q8_unpack_swar(p1.z), sa, ba));
            wdst[7u] = q4_clamp_h4(fma(q4_q8_unpack_swar(p1.w), sa, ba));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (BK == 128u) {
            if (t == 0u) { p0 = W4[8u]; p1 = W4[9u]; }
        } else {
            if (t == 0u)      p0 = W4[8u];
            else if (t == 1u) p1 = W4[12u];
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 b_mat;
            simdgroup_load(b_mat, w_sg + kk, BK_PAD, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < NM; ++m) {
                simdgroup_half8x8 a_mat;
                simdgroup_load(a_mat, act_s + (m * 8u) * BK_PAD + kk, BK_PAD);
                simdgroup_multiply_accumulate(acc[m], a_mat, b_mat, acc[m]);
            }
        }
        if (t + 1u < K_ITERS) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* out_all = reinterpret_cast<threadgroup float*>(tg_h);
    threadgroup float* out_sg  = out_all + sg * SG_STRIDE;
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < NM; ++m) {
        simdgroup_store(acc[m], out_sg + m * 64u, 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < rows * 8u) {
        const uint m = tid >> 3u, hl = tid & 7u, h = h0 + hl, off = m * 8u + hl;
        const device bfloat* xnr = xn + ulong(m) * HC_K + h;
        const float g0 = q4_sigmoid_fast(out_all[0u * SG_STRIDE + off]) * float(xnr[0u * HC_H]);
        const float g1 = q4_sigmoid_fast(out_all[1u * SG_STRIDE + off]) * float(xnr[1u * HC_H]);
        const float g2 = q4_sigmoid_fast(out_all[2u * SG_STRIDE + off]) * float(xnr[2u * HC_H]);
        const float g3 = q4_sigmoid_fast(out_all[3u * SG_STRIDE + off]) * float(xnr[3u * HC_H]);
        const float res = ((g0 + g1) + (g2 + g3)) * 0.25f;
        mixed[ulong(m) * HC_H + h] = bfloat(res);
        if ((flags & HC_FLAG_WRITE_ANE_S32) != 0u) {
            ane_out[ulong(h) * 32ul + (row_base + m)] = half(q4_round_bf16(res));
        }
    }
    if ((flags & HC_FLAG_WRITE_ANE_S32) != 0u && row_base == 0u && total_rows < 32u) {
        const uint pad_rows = 32u - total_rows;
        for (uint p = tid; p < pad_rows * 8u; p += 128u) {
            const uint pm = total_rows + (p >> 3u);
            const uint ph = h0 + (p & 7u);
            ane_out[ulong(ph) * 32ul + pm] = half(0.0h);
        }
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
    const device bfloat*   xn       [[buffer(0)]],
    const device bfloat*   act      [[buffer(1)]],
    const device uint32_t* up_w     [[buffer(2)]],
    const device bfloat*   up_s     [[buffer(3)]],
    const device bfloat*   up_b     [[buffer(4)]],
    device bfloat*         mixed    [[buffer(5)]],
    device half*           ane_out  [[buffer(6)]],
    constant HcParams&     params   [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row_base = tg_pos.z * 8u, tg = tg_pos.y + tg_pos.x;
    if (row_base >= params.rows || tg >= 256u) return;
    alignas(16) threadgroup half tg_h[(8u + 32u) * 136u]; // 10,880 B -> 3 TGs/core on Apple7
    hc_up_v5_mma<8u, 128u, 136u>(
        tg_h,
        xn + ulong(row_base) * HC_K, act + ulong(row_base) * HC_LOWRANK,
        up_w, up_s, up_b, mixed + ulong(row_base) * HC_H,
        ane_out, row_base, params.rows, params.flags,
        min(8u, params.rows - row_base), tg, sg, lane
    );
}

kernel void qwen4_hc_up_m16_q8(
    const device bfloat*   xn       [[buffer(0)]],
    const device bfloat*   act      [[buffer(1)]],
    const device uint32_t* up_w     [[buffer(2)]],
    const device bfloat*   up_s     [[buffer(3)]],
    const device bfloat*   up_b     [[buffer(4)]],
    device bfloat*         mixed    [[buffer(5)]],
    device half*           ane_out  [[buffer(6)]],
    constant HcParams&     params   [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row_base = tg_pos.z * 16u, tg = tg_pos.y + tg_pos.x;
    if (row_base >= params.rows || tg >= 256u) return;
    alignas(16) threadgroup half tg_h[(16u + 32u) * 72u]; // 6,912 B -> 4 TGs/core on Apple7
    hc_up_v5_mma<16u, 64u, 72u>(
        tg_h,
        xn + ulong(row_base) * HC_K, act + ulong(row_base) * HC_LOWRANK,
        up_w, up_s, up_b, mixed + ulong(row_base) * HC_H,
        ane_out, row_base, params.rows, params.flags,
        min(16u, params.rows - row_base), tg, sg, lane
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

struct alignas(16) CopyTapRowParams {
    uint32_t rows;
    uint32_t src_cols;
    uint32_t dst_cols;
    uint32_t dst_col_off;
};

// 128-bit strided compute copy of BF16 rows (zero Compute<->Blit encoder break).
// Grid = (ceil(src_cols / 2048), rows, 1), TG = (256, 1, 1); 8 BF16 (16 B) per thread.
kernel void qwen4_copy_tap_row(
    const device bfloat* src [[buffer(0)]],
    device bfloat*       dst [[buffer(1)]],
    constant CopyTapRowParams& p [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    const uint row = gid.y;
    const uint c0  = (gid.x * 256u + tid) * 8u;
    if (row >= p.rows || c0 + 8u > p.src_cols) return;
    const ulong s_off = ulong(row) * ulong(p.src_cols) + ulong(c0);
    const ulong d_off = ulong(row) * ulong(p.dst_cols) + ulong(p.dst_col_off + c0);
    *reinterpret_cast<device uint4*>(dst + d_off) = *reinterpret_cast<const device uint4*>(src + s_off);
}
