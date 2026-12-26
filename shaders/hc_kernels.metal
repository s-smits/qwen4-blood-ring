#include "common.h"

// ============================================================================
// Qwen4-35B-A3B Hyper-Connection Kernels (Metal 3.1, ZERO MLX)
//
// Exact 0-ULP port of:
//   - hc_multi_row.py (`hc_v5` multi-row Q8 g64 down/inject + up/mix, 1 <= R <= 8)
//   - hc_fused.py (`omlx_qwen4_hc_fused_norm`, `omlx_qwen4_hc_fused_write_norm`,
//                  `omlx_qwen4_hc_prefill_tail_inject`, deferred residual flush)
//
// All kernels operate on Qwen4 BF16 activations (H=2048, S=4, K=8192, R_low=256)
// and affine Q8 group_size=64 weights (packed u32 little-endian, BF16 scales/biases).
//
// HcParams.flags bit layout (extends common.h HcParams):
//   bit 0 (HC_FLAG_ZERO_CENTERED = 1u): 1 -> norm scale = 1.0f + w (Qwen4 default),
//                                       0 -> norm scale = w (ones-centered checkpoint)
//   bit 1 (HC_FLAG_PRECISE_RSQRT = 2u): 0 -> decode (use sqrt then reciprocal for independent rows),
//                                       1 -> metal::precise::rsqrt (prefill, _NP_SOURCE)
//   bit 2 (HC_FLAG_INJ_RAW       = 4u): for qwen4_hc_prefill_tail_inject with has_inject=1:
//                                       0 -> compute inject directly from Q8 block_inject_weight,
//                                       1 -> read precomputed BF16 inj_raw [R, 4] at buffer(2)
// ============================================================================

constant constexpr uint HC_FLAG_ZERO_CENTERED = 1u;
constant constexpr uint HC_FLAG_PRECISE_RSQRT = 2u;
constant constexpr uint HC_FLAG_INJ_RAW       = 4u;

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

// Force exact IEEE-754 RNE rounding to BF16 without fast-math fpext(fptrunc(x)) elision
// or FMA contraction (preserves 0-ULP parity with eager BF16 multiply + add under any mathMode).
static inline float hc_round_bf16(float x) {
    const ushort bits = as_type<ushort>(bfloat(x));
    return as_type<float>(uint(bits) << 16u);
}

// 64-bit coalesced load of 4 BF16 values into float4 (matches hc_multi_row.py ld_hc_x4).
static inline float4 hc_ld_bf16x4(const device bfloat* p) {
    const ushort4 h = *reinterpret_cast<const device ushort4*>(p);
    return float4(
        as_type<float>(uint(h.x) << 16u),
        as_type<float>(uint(h.y) << 16u),
        as_type<float>(uint(h.z) << 16u),
        as_type<float>(uint(h.w) << 16u)
    );
}

// Threadgroup Q8 vector load (exact port of hc_fused.py hc_load_vector_tg<bfloat, 4, 8>).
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

// Q8 affine 4-element dot (exact port of hc_projection.py hc_qdot<4, 8>).
static inline float hc_qdot_q8(
    const device uint8_t* w,
    const thread float*   xt,
    float                 scale,
    float                 bias,
    float                 sum
) {
    #pragma clang fp reassociate(off)
    float accum = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        accum += xt[i] * float(w[i]);
    }
    return fma(scale, accum, sum * bias);
}

// ============================================================================
// 1. qwen4_hc_fused_norm
//    Grouped per-stream RMSNorm (H=2048, S=4, scale = 1+w or w, eps) for R >= 1.
//    Supports in-place (xn == h) safely.
//
//    Buffers:
//      buffer(0): h      const device bfloat*  [R, 8192]
//      buffer(1): w      const device bfloat*  [8192]
//      buffer(2): xn     device bfloat*        [R, 8192]
//      buffer(3): params constant HcParams&
//
//    Dispatch:
//      threadgroups:          (1, 4, R)
//      threadsPerThreadgroup: (256, 1, 1)
// ============================================================================
kernel void qwen4_hc_fused_norm(
    const device bfloat* h      [[buffer(0)]],
    const device bfloat* w      [[buffer(1)]],
    device bfloat*       xn     [[buffer(2)]],
    constant HcParams&   params [[buffer(3)]],
    uint3 tg_pos                [[threadgroup_position_in_grid]],
    uint  t                     [[thread_index_in_threadgroup]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    const uint row = tg_pos.z;
    const uint s   = tg_pos.y;
    if (row >= params.rows || s >= HC_S) return;

    threadgroup float part[8];
    const size_t base = (size_t)row * HC_K + (size_t)s * HC_H;
    const device bfloat* xp = h + base;
    const device bfloat* wp = w + (size_t)s * HC_H;
    device bfloat*       op = xn + base;

    float v[HC_NORM_PER];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) {
        const uint k = t + i * 256u;
        v[i] = float(xp[k]);
        ss += v[i] * v[i];
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += part[i];

    const float inv = hc_inv_rms(tot, params);
    const bool zero_centered = (params.flags & HC_FLAG_ZERO_CENTERED) != 0u;

    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) {
        const uint k = t + i * 256u;
        const float sc = zero_centered ? (1.0f + float(wp[k])) : float(wp[k]);
        op[k] = bfloat(v[i] * inv * sc);
    }
}

// ============================================================================
// 2. qwen4_hc_fused_write_norm
//    Fused deferred residual write:
//      y = bfloat(float(h[r, s, k]) + float(bfloat(float(branch[r, k]) * float(prev_inj[r, s]))))
//    followed by grouped per-stream RMSNorm (H=2048, S=4, scale = 1+w or w, eps).
//    Outputs BOTH h_out [R, 8192] and xn [R, 8192].
//    Supports in-place h_out == h cleanly (all reads of h finish before any store).
//
//    Buffers:
//      buffer(0): h        const device bfloat*  [R, 8192]
//      buffer(1): branch   const device bfloat*  [R, 2048]
//      buffer(2): prev_inj const device bfloat*  [R, 4]
//      buffer(3): w        const device bfloat*  [8192]
//      buffer(4): h_out    device bfloat*        [R, 8192] (may alias h)
//      buffer(5): xn       device bfloat*        [R, 8192]
//      buffer(6): params   constant HcParams&
//
//    Dispatch:
//      threadgroups:          (1, 4, R)
//      threadsPerThreadgroup: (256, 1, 1)
// ============================================================================
kernel void qwen4_hc_fused_write_norm(
    const device bfloat* h        [[buffer(0)]],
    const device bfloat* branch   [[buffer(1)]],
    const device bfloat* prev_inj [[buffer(2)]],
    const device bfloat* w        [[buffer(3)]],
    device bfloat*       h_out    [[buffer(4)]],
    device bfloat*       xn       [[buffer(5)]],
    constant HcParams&   params   [[buffer(6)]],
    uint3 tg_pos                  [[threadgroup_position_in_grid]],
    uint  t                       [[thread_index_in_threadgroup]],
    uint  sg                      [[simdgroup_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]]
) {
    const uint row = tg_pos.z;
    const uint s   = tg_pos.y;
    if (row >= params.rows || s >= HC_S) return;

    threadgroup float part[8];
    const size_t base = (size_t)row * HC_K + (size_t)s * HC_H;
    const device bfloat* xp = h + base;
    const device bfloat* bp = branch + (size_t)row * HC_H;
    const float          g  = float(prev_inj[(size_t)row * HC_S + s]);
    const device bfloat* wp = w + (size_t)s * HC_H;

    float v[HC_NORM_PER];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) {
        const uint k = t + i * 256u;
        const float prod = hc_round_bf16(float(bp[k]) * g);
        const float y    = hc_round_bf16(float(xp[k]) + prod);
        v[i] = y;
        ss += y * y;
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += part[i];

    const float inv = hc_inv_rms(tot, params);
    const bool zero_centered = (params.flags & HC_FLAG_ZERO_CENTERED) != 0u;

    device bfloat* op_h = h_out + base;
    device bfloat* op_x = xn + base;
    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) {
        const uint k = t + i * 256u;
        const float sc = zero_centered ? (1.0f + float(wp[k])) : float(wp[k]);
        op_h[k] = bfloat(v[i]);
        op_x[k] = bfloat(v[i] * inv * sc);
    }
}

// ============================================================================
// 3. qwen4_hc_write_only
//    Standalone deferred residual flush (for Layer 1 PLE and stage boundaries):
//      h_out[r, s, k] = bfloat(float(h[r, s, k]) + float(bfloat(float(branch[r, k]) * float(prev_inj[r, s]))))
//    Supports in-place h_out == h cleanly; uses 64-bit coalesced vector loads/stores.
//
//    Buffers:
//      buffer(0): h        const device bfloat*  [R, 8192]
//      buffer(1): branch   const device bfloat*  [R, 2048]
//      buffer(2): prev_inj const device bfloat*  [R, 4]
//      buffer(3): h_out    device bfloat*        [R, 8192] (may alias h)
//      buffer(4): params   constant HcParams&
//
//    Dispatch:
//      threadgroups:          (1, 4, R)
//      threadsPerThreadgroup: (256, 1, 1)
// ============================================================================
kernel void qwen4_hc_write_only(
    const device bfloat* h        [[buffer(0)]],
    const device bfloat* branch   [[buffer(1)]],
    const device bfloat* prev_inj [[buffer(2)]],
    device bfloat*       h_out    [[buffer(3)]],
    constant HcParams&   params   [[buffer(4)]],
    uint3 tg_pos                  [[threadgroup_position_in_grid]],
    uint  t                       [[thread_index_in_threadgroup]]
) {
    const uint row = tg_pos.z;
    const uint s   = tg_pos.y;
    if (row >= params.rows || s >= HC_S) return;

    const size_t base = (size_t)row * HC_K + (size_t)s * HC_H;
    const device bfloat* xp = h + base;
    const device bfloat* bp = branch + (size_t)row * HC_H;
    device bfloat*       op = h_out + base;
    const float          g  = float(prev_inj[(size_t)row * HC_S + s]);

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint k = t * 4u + i * 1024u;
        const float4 hv = hc_ld_bf16x4(xp + k);
        const float4 bv = hc_ld_bf16x4(bp + k);
        const vec<bfloat, 4> out_v(
            bfloat(hv.x + hc_round_bf16(bv.x * g)),
            bfloat(hv.y + hc_round_bf16(bv.y * g)),
            bfloat(hv.z + hc_round_bf16(bv.z * g)),
            bfloat(hv.w + hc_round_bf16(bv.w * g))
        );
        *reinterpret_cast<device vec<bfloat, 4>*>(op + k) = out_v;
    }
}

// ============================================================================
// 4. qwen4_hc_down_v5_q8
//    Exact 0-ULP port of hc_multi_row.py `_K_HC_DOWN_V5` (1 <= R <= 8):
//      - KS = 4 K-sliced Q8 g64 down_proj [256, 2048] + optional inject [4, 2048]
//      - RPS = 2 for R <= 4 (ROWS_PER_TG = 4; 64 down TGs + 1 inject TG if has_inject)
//      - RPS = 1 for R > 4  (ROWS_PER_TG = 2; 128 down TGs + 2 inject TGs if has_inject)
//      - Controlled by params.has_inject (0 for final hyper_connection_mixer)
//
//    Buffers:
//      buffer(0): xn       const device bfloat*    [R, 8192]
//      buffer(1): down_w   const device uint32_t*  [256, 2048] (Q8 g64 packed)
//      buffer(2): down_s   const device bfloat*    [256, 128]
//      buffer(3): down_b   const device bfloat*    [256, 128]
//      buffer(4): inject_w const device uint32_t*  [4, 2048]   (unused if has_inject==0)
//      buffer(5): inject_s const device bfloat*    [4, 128]    (unused if has_inject==0)
//      buffer(6): inject_b const device bfloat*    [4, 128]    (unused if has_inject==0)
//      buffer(7): act      device bfloat*          [R, 256]
//      buffer(8): inj      device bfloat*          [R, 4]      (unused if has_inject==0)
//      buffer(9): params   constant HcParams&
//
//    Dispatch:
//      rows_per_tg = (R <= 4) ? 4 : 2
//      n_tgs       = (256 / rows_per_tg) + (has_inject ? (4 / rows_per_tg) : 0)
//      threadgroups:          (1, n_tgs, 1)    [64 or 65 for R<=4; 128 or 130 for R>4]
//      threadsPerThreadgroup: (32, 8, 1)
// ============================================================================
template <uint ROWS>
static inline void hc_down_v5_rps2(
    const device bfloat*   xn,
    const device uint32_t* down_w,
    const device bfloat*   down_s,
    const device bfloat*   down_b,
    const device uint32_t* inject_w,
    const device bfloat*   inject_s,
    const device bfloat*   inject_b,
    device bfloat*         act,
    device bfloat*         inj,
    threadgroup float*     part,
    bool                   has_inject,
    uint                   tg,
    uint                   sg,
    uint                   lane
) {
    #pragma clang fp reassociate(off)
    constexpr uint K           = HC_K;          // 8192
    constexpr uint R_LOW       = HC_LOWRANK;    // 256
    constexpr uint HC          = HC_S;          // 4
    constexpr uint KS          = 4u;
    constexpr uint SLICE       = K / KS;        // 2048
    constexpr uint GROUPS      = K / 64u;       // 128
    constexpr uint S_GROUPS    = SLICE / 64u;   // 32
    constexpr uint BLOCK       = 256u;
    constexpr uint ROW_U2      = K / 8u;        // 1024
    constexpr uint S_U2        = SLICE / 8u;    // 256
    constexpr uint RPS         = 2u;
    constexpr uint ROWS_PER_TG = 4u;
    constexpr uint N_DOWN_TGS  = R_LOW / ROWS_PER_TG; // 64 (exact multiple of 8/16/32)
    if (tg >= N_DOWN_TGS) return;

    const uint rg   = sg & 1u;
    const uint ks   = sg >> 1u;
    const uint row0 = tg * ROWS_PER_TG + rg * RPS;

    const device uint2* W2_0 = reinterpret_cast<const device uint2*>(down_w)
                             + row0 * ROW_U2 + ks * S_U2 + lane;
    const device bfloat* Sp0 = down_s + row0 * GROUPS + ks * S_GROUPS;
    const device bfloat* Bp0 = down_b + row0 * GROUPS + ks * S_GROUPS;
    const device uint2*  W2_1 = W2_0 + ROW_U2;
    const device bfloat* Sp1  = Sp0 + GROUPS;
    const device bfloat* Bp1  = Bp0 + GROUPS;

    // Fold the 4 inject_w rows into TGs 0..3 (rg==0, 1 row/TG) to avoid a 65th straggler TG.
    const bool do_inj = has_inject && (tg < HC) && (rg == 0u);
    const device uint2*  IW2 = reinterpret_cast<const device uint2*>(inject_w) + tg * ROW_U2 + ks * S_U2 + lane;
    const device bfloat* ISp = inject_s + tg * GROUPS + ks * S_GROUPS;
    const device bfloat* IBp = inject_b + tg * GROUPS + ks * S_GROUPS;

    const uint lane_g = lane >> 3u;
    const uint lane_x = ks * SLICE + lane * 8u;

    float acc0[ROWS], acc1[ROWS], acc_inj[ROWS];
    #pragma unroll
    for (uint m = 0u; m < ROWS; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc_inj[m] = 0.0f;
    }

    for (uint k = 0u, g0 = 0u, woff = 0u; k < SLICE; k += BLOCK, g0 += 4u, woff += 32u) {
        const uint2  p0  = W2_0[woff];
        const uint2  p1  = W2_1[woff];
        const float  sc0 = float(Sp0[g0 + lane_g]), bi0 = float(Bp0[g0 + lane_g]);
        const float  sc1 = float(Sp1[g0 + lane_g]), bi1 = float(Bp1[g0 + lane_g]);
        const float4 w0a = fma(q4_q8_unpack_swar(p0.x), sc0, bi0);
        const float4 w0b = fma(q4_q8_unpack_swar(p0.y), sc0, bi0);
        const float4 w1a = fma(q4_q8_unpack_swar(p1.x), sc1, bi1);
        const float4 w1b = fma(q4_q8_unpack_swar(p1.y), sc1, bi1);
        float4 wia = float4(0.0f), wib = float4(0.0f);
        if (do_inj) {
            const uint2 pi = IW2[woff];
            const float sci = float(ISp[g0 + lane_g]), bii = float(IBp[g0 + lane_g]);
            wia = fma(q4_q8_unpack_swar(pi.x), sci, bii);
            wib = fma(q4_q8_unpack_swar(pi.y), sci, bii);
        }

        #pragma unroll
        for (uint m = 0u; m < ROWS; ++m) {
            const device bfloat* xp = xn + m * K + lane_x + k;
            const float4 x0 = hc_ld_bf16x4(xp);
            const float4 x1 = hc_ld_bf16x4(xp + 4u);
            acc0[m] += dot(w0a, x0) + dot(w0b, x1);
            acc1[m] += dot(w1a, x0) + dot(w1b, x1);
            if (do_inj) {
                acc_inj[m] += dot(wia, x0) + dot(wib, x1);
            }
        }
    }
    #pragma unroll
    for (uint m = 0u; m < ROWS; ++m) {
        const float v0 = simd_sum(acc0[m]);
        const float v1 = simd_sum(acc1[m]);
        if (lane == 0u) {
            part[(ks * ROWS_PER_TG + rg * 2u + 0u) * ROWS + m] = v0;
            part[(ks * ROWS_PER_TG + rg * 2u + 1u) * ROWS + m] = v1;
        }
        if (do_inj) {
            const float vi = simd_sum(acc_inj[m]);
            if (lane == 0u) part[64u + ks * ROWS + m] = vi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sg * 32u + lane;
    if (tid < ROWS_PER_TG * ROWS) {
        const uint r_loc = tid / ROWS;
        const uint m     = tid - r_loc * ROWS;
        const float p0 = part[(0u * ROWS_PER_TG + r_loc) * ROWS + m];
        const float p1 = part[(1u * ROWS_PER_TG + r_loc) * ROWS + m];
        const float p2 = part[(2u * ROWS_PER_TG + r_loc) * ROWS + m];
        const float p3 = part[(3u * ROWS_PER_TG + r_loc) * ROWS + m];
        const float v = ((p0 + p1) + (p2 + p3)) * 0.25f;
        act[m * R_LOW + tg * ROWS_PER_TG + r_loc] = bfloat(metal::precise::divide(v, 1.0f + metal::fast::exp(-v)));
    }
    if (has_inject && tg < HC && tid < ROWS) {
        const float vi = ((part[64u + 0u * ROWS + tid] + part[64u + 1u * ROWS + tid])
                        + (part[64u + 2u * ROWS + tid] + part[64u + 3u * ROWS + tid])) * 0.25f;
        inj[tid * HC + tg] = bfloat(metal::precise::divide(2.0f, 1.0f + metal::fast::exp(-vi)));
    }
}

// Pipelined native Apple7 simdgroup_half8x8 MMA path for R = 5..16 (8192 B TG mem -> 4 TGs/core = 32 TGs = 1 wave!).
// Uses exactly 32 TGs (8 down rows/TG = 256 rows); folds the 4 inject_w rows into TGs 0..3 (1 row/TG,
// reusing xn registers already loaded in each half-step — 0 extra DRAM reads, 0 extra waves!).
static inline void hc_down_v5_mma(
    const device bfloat*   xn,
    const device uint32_t* down_w,
    const device bfloat*   down_s,
    const device bfloat*   down_b,
    const device uint32_t* inject_w,
    const device bfloat*   inject_s,
    const device bfloat*   inject_b,
    device bfloat*         act,
    device bfloat*         inj,
    threadgroup half*      tg_h,
    uint                   rows,
    bool                   has_inject,
    uint                   tg,
    uint                   sg,
    uint                   lane
) {
    constexpr uint N_DOWN_MMA = HC_LOWRANK / 8u; // 32 active down TGs (exact 1 wave on 8-core M1!)
    if (tg >= N_DOWN_MMA) return;

    const uint row0   = tg * 8u;
    const bool do_inj = has_inject && (tg < HC_S);

    // Partition shared 8192 B TG buffer: x_s [8][8][32] half (4096 B) + w_s [8][8][32] half (4096 B)
    threadgroup half* x_sg = tg_h + sg * 256u;
    threadgroup half* w_sg = tg_h + 2048u + sg * 256u;

    const uint k_slice = sg * 1024u;
    const uint r_load  = lane >> 2u;       // 0..7 (8 rows)
    const uint sub4    = lane & 3u;        // 0..3
    const uint c_load  = sub4 * 8u;        // 0, 8, 16, 24

    const device uint2*  W2 = reinterpret_cast<const device uint2*>(down_w)
                            + (row0 + r_load) * 1024u + (k_slice >> 3u) + sub4;
    const device bfloat* Sp = down_s + (row0 + r_load) * 128u + (k_slice >> 6u);
    const device bfloat* Bp = down_b + (row0 + r_load) * 128u + (k_slice >> 6u);
    const device uint2*  IW2 = reinterpret_cast<const device uint2*>(inject_w) + tg * 1024u + (k_slice >> 3u) + sub4;
    const device bfloat* ISp = inject_s + tg * 128u + (k_slice >> 6u);
    const device bfloat* IBp = inject_b + tg * 128u + (k_slice >> 6u);
    const device bfloat* Xp = xn + r_load * HC_K + k_slice + c_load;

    const bool x_ok = (r_load < rows);
    if (!x_ok) {
        *reinterpret_cast<threadgroup half4*>(x_sg + r_load * 32u + c_load + 0u) = half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(x_sg + r_load * 32u + c_load + 4u) = half4(0.0h);
    }

    // Prologue: prefetch group 0 (both halves np0/np1 + scale/bias + half 0 xn + optional inject row)
    half4 nx0 = x_ok ? half4(clamp(hc_ld_bf16x4(Xp), -65504.0f, 65504.0f)) : half4(0.0h);
    half4 nx1 = x_ok ? half4(clamp(hc_ld_bf16x4(Xp + 4u), -65504.0f, 65504.0f)) : half4(0.0h);
    uint2 np0 = W2[0u];
    uint2 np1 = W2[4u];
    float sc  = float(Sp[0u]);
    float bi  = float(Bp[0u]);
    uint2 ip0 = do_inj ? IW2[0u] : uint2(0u);
    uint2 ip1 = do_inj ? IW2[4u] : uint2(0u);
    float isc = do_inj ? float(ISp[0u]) : 0.0f;
    float ibi = do_inj ? float(IBp[0u]) : 0.0f;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float inj_acc = 0.0f;

    // 16 Q8 groups of 64 cols = 32 tiles of 32 cols; all 32 lanes unpack both halves without divergence
    for (uint g = 0u; g < 16u; ++g) {
        // ---- Half 0 (cols g*64 + 0..31) ----
        if (x_ok) {
            *reinterpret_cast<threadgroup half4*>(x_sg + r_load * 32u + c_load + 0u) = nx0;
            *reinterpret_cast<threadgroup half4*>(x_sg + r_load * 32u + c_load + 4u) = nx1;
            if (do_inj) {
                inj_acc += dot(fma(q4_q8_unpack_swar(ip0.x), isc, ibi), float4(nx0))
                         + dot(fma(q4_q8_unpack_swar(ip0.y), isc, ibi), float4(nx1));
            }
        }
        *reinterpret_cast<threadgroup half4*>(w_sg + r_load * 32u + c_load + 0u) = half4(fma(q4_q8_unpack_swar(np0.x), sc, bi));
        *reinterpret_cast<threadgroup half4*>(w_sg + r_load * 32u + c_load + 4u) = half4(fma(q4_q8_unpack_swar(np0.y), sc, bi));
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Prefetch half 1 xn while half 0 MMAs execute (half 1 W is already in np1!)
        const uint k_off1 = g * 64u + 32u;
        if (x_ok) {
            nx0 = half4(clamp(hc_ld_bf16x4(Xp + k_off1), -65504.0f, 65504.0f));
            nx1 = half4(clamp(hc_ld_bf16x4(Xp + k_off1 + 4u), -65504.0f, 65504.0f));
        }

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_mat, b_mat;
            simdgroup_load(a_mat, x_sg + kk, 32u);
            simdgroup_load(b_mat, w_sg + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // ---- Half 1 (cols g*64 + 32..63) ----
        if (x_ok) {
            *reinterpret_cast<threadgroup half4*>(x_sg + r_load * 32u + c_load + 0u) = nx0;
            *reinterpret_cast<threadgroup half4*>(x_sg + r_load * 32u + c_load + 4u) = nx1;
            if (do_inj) {
                inj_acc += dot(fma(q4_q8_unpack_swar(ip1.x), isc, ibi), float4(nx0))
                         + dot(fma(q4_q8_unpack_swar(ip1.y), isc, ibi), float4(nx1));
            }
        }
        *reinterpret_cast<threadgroup half4*>(w_sg + r_load * 32u + c_load + 0u) = half4(fma(q4_q8_unpack_swar(np1.x), sc, bi));
        *reinterpret_cast<threadgroup half4*>(w_sg + r_load * 32u + c_load + 4u) = half4(fma(q4_q8_unpack_swar(np1.y), sc, bi));
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Prefetch next group's np0/np1 + scale/bias + half 0 xn while half 1 MMAs execute
        const uint gn = g + 1u;
        if (gn < 16u) {
            const uint k_off0 = gn * 64u;
            if (x_ok) {
                nx0 = half4(clamp(hc_ld_bf16x4(Xp + k_off0), -65504.0f, 65504.0f));
                nx1 = half4(clamp(hc_ld_bf16x4(Xp + k_off0 + 4u), -65504.0f, 65504.0f));
            }
            np0 = W2[gn * 8u + 0u];
            np1 = W2[gn * 8u + 4u];
            sc  = float(Sp[gn]);
            bi  = float(Bp[gn]);
            if (do_inj) {
                ip0 = IW2[gn * 8u + 0u];
                ip1 = IW2[gn * 8u + 4u];
                isc = float(ISp[gn]);
                ibi = float(IBp[gn]);
            }
        }

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_mat, b_mat;
            simdgroup_load(a_mat, x_sg + kk, 32u);
            simdgroup_load(b_mat, w_sg + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
        }
        if (gn < 16u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (do_inj) {
        inj_acc += simd_shuffle_xor(inj_acc, ushort(1u));
        inj_acc += simd_shuffle_xor(inj_acc, ushort(2u));
    }

    // Reuse 8192 B TG buffer: red_buf[512] (2048 B) + inj_red[64] (256 B) — zero extra SRAM or barriers!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red_buf = reinterpret_cast<threadgroup float*>(tg_h);
    threadgroup float* inj_red = red_buf + 512u;
    simdgroup_store(acc, red_buf + sg * 64u, 8u);
    if (do_inj && sub4 == 0u) {
        inj_red[sg * 8u + r_load] = inj_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sg * 32u + lane;
    if (tid < rows * 8u) {
        const uint m = tid >> 3u;
        const uint r = tid & 7u;
        const uint off = m * 8u + r;
        const float v = (((red_buf[0u * 64u + off] + red_buf[1u * 64u + off])
                        + (red_buf[2u * 64u + off] + red_buf[3u * 64u + off]))
                       + ((red_buf[4u * 64u + off] + red_buf[5u * 64u + off])
                        + (red_buf[6u * 64u + off] + red_buf[7u * 64u + off]))) * 0.25f;
        act[m * HC_LOWRANK + row0 + r] = bfloat(v / (1.0f + metal::fast::exp(-v)));
    }
    if (do_inj && tid < rows) {
        const float vi = (((inj_red[0u * 8u + tid] + inj_red[1u * 8u + tid])
                         + (inj_red[2u * 8u + tid] + inj_red[3u * 8u + tid]))
                        + ((inj_red[4u * 8u + tid] + inj_red[5u * 8u + tid])
                         + (inj_red[6u * 8u + tid] + inj_red[7u * 8u + tid]))) * 0.25f;
        inj[tid * HC_S + tg] = bfloat(2.0f / (1.0f + metal::fast::exp(-vi)));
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
    uint2 tg_pos                    [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    if (rows == 0u || rows > 4u) return;

    // 320 B TG workspace (64 down + 16 folded inject partials): full occupancy on 32 KiB Apple7 cores.
    threadgroup float tg_buf[80];
    const bool has_inject = (params.has_inject != 0u);
    const uint tg         = tg_pos.y + tg_pos.x;

    switch (rows) {
        case 1u:
            hc_down_v5_rps2<1u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b,
                                act, inj, tg_buf, has_inject, tg, sg, lane);
            break;
        case 2u:
            hc_down_v5_rps2<2u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b,
                                act, inj, tg_buf, has_inject, tg, sg, lane);
            break;
        case 3u:
            hc_down_v5_rps2<3u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b,
                                act, inj, tg_buf, has_inject, tg, sg, lane);
            break;
        default:
            hc_down_v5_rps2<4u>(xn, down_w, down_s, down_b, inject_w, inject_s, inject_b,
                                act, inj, tg_buf, has_inject, tg, sg, lane);
            break;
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
    device bfloat*         act      [[buffer(7)]],
    device bfloat*         inj      [[buffer(8)]],
    constant HcParams&     params   [[buffer(9)]],
    uint3 tg_pos                    [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]
) {
    const uint row_base = tg_pos.z * 8u;
    if (row_base >= params.rows) return;
    const uint rows_tile = min(8u, params.rows - row_base);
    threadgroup half4 tg_buf4[1024];
    threadgroup half* tg_h = reinterpret_cast<threadgroup half*>(tg_buf4);
    const bool has_inject  = (params.has_inject != 0u);
    const uint tg          = tg_pos.y + tg_pos.x;
    hc_down_v5_mma(
        xn + ulong(row_base) * HC_K, down_w, down_s, down_b, inject_w, inject_s, inject_b,
        act + ulong(row_base) * HC_LOWRANK, inj + ulong(row_base) * HC_S,
        tg_h, rows_tile, has_inject, tg, sg, lane
    );
}

// ============================================================================
// 5. qwen4_hc_up_v5_q8
//    High-BW multi-row Q8 g64 up_proj [8192, 64] + sigmoid(v) * xn + 4-stream mean:
//      - R = 1..2: exact 0-ULP hc_multi_row.py `_K_HC_UP_V5` with stride-9 `acts4[2][8][9]`
//      - R = 3..8: stream-per-SG (s = sg) pipelined `simdgroup_float8x8` MMA (`16 KB` TG mem,
//                  2 TGs/core), 100% coalesced W2/xn/mixed, zero lane divergence in epilogue!
//
//    Buffers:
//      buffer(0): xn     const device bfloat*    [R, 8192]
//      buffer(1): act    const device bfloat*    [R, 256]
//      buffer(2): up_w   const device uint32_t*  [8192, 64] (Q8 g64 packed)
//      buffer(3): up_s   const device bfloat*    [8192, 4]
//      buffer(4): up_b   const device bfloat*    [8192, 4]
//      buffer(5): mixed  device bfloat*          [R, 2048]
//      buffer(6): params constant HcParams&
//
//    Dispatch:
//      threadgroups:          (1, 128, 1)
//      threadsPerThreadgroup: (32, 4, 1)
// ============================================================================
template <uint ROWS>
static inline void hc_up_v5_impl(
    const threadgroup float4* acts4_flat,
    const device bfloat*      xn,
    const device uint32_t*    up_w,
    const device bfloat*      up_s,
    const device bfloat*      up_b,
    device bfloat*            mixed,
    uint                      tg,
    uint                      sg,
    uint                      lane
) {
    #pragma clang fp reassociate(off)
    constexpr uint H      = HC_H;            // 2048
    constexpr uint K      = HC_K;            // 8192
    constexpr uint ROW_U2 = HC_LOWRANK / 8u; // 32

    const uint s   = lane >> 3u;
    const uint sub = lane & 7u;
    const uint gq  = sub >> 1u;

    #pragma unroll
    for (uint hi = 0u; hi < 4u; ++hi) {
        const uint h = tg * 16u + sg * 4u + hi;
        const uint n = s * H + h;
        const device uint2* W2 = reinterpret_cast<const device uint2*>(up_w)
                               + n * ROW_U2 + sub * 4u;
        const float sc = float(up_s[n * 4u + gq]);
        const float bi = float(up_b[n * 4u + gq]);

        float acc[ROWS];
        #pragma unroll
        for (uint m = 0u; m < ROWS; ++m) {
            acc[m] = 0.0f;
        }

        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint2  p  = W2[c];
            const float4 w0 = fma(q4_q8_unpack_swar(p.x), sc, bi);
            const float4 w1 = fma(q4_q8_unpack_swar(p.y), sc, bi);
            #pragma unroll
            for (uint m = 0u; m < ROWS; ++m) {
                const uint a_base = (m * 8u + sub) * 9u + c * 2u;
                acc[m] += dot(w0, acts4_flat[a_base])
                        + dot(w1, acts4_flat[a_base + 1u]);
            }
        }
        #pragma unroll
        for (uint m = 0u; m < ROWS; ++m) {
            float v = acc[m];
            v += simd_shuffle_xor(v, ushort(1u));
            v += simd_shuffle_xor(v, ushort(2u));
            v += simd_shuffle_xor(v, ushort(4u));
            float gv = 0.0f;
            if (sub == 0u) {
                gv = (metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-v))) * float(xn[m * K + n]);
            }
            gv += simd_shuffle_down(gv, ushort(8u));
            gv += simd_shuffle_down(gv, ushort(16u));
            if (lane == 0u) {
                mixed[m * H + h] = bfloat(gv * 0.25f);
            }
        }
    }
}

static inline void hc_up_v5_mma(
    threadgroup half*      tg_h,
    const device bfloat*   xn,
    const device bfloat*   act,
    const device uint32_t* up_w,
    const device bfloat*   up_s,
    const device bfloat*   up_b,
    device bfloat*         mixed,
    uint                   rows,
    uint                   tg,
    uint                   sg,
    uint                   lane
) {
    // Partition shared 8192 B TG buffer (4 TGs/core = 2x occupancy!):
    // act_s [8][256] half (4096 B) + w_all [4][16][32] half (4096 B)
    threadgroup half* act_s = tg_h;
    threadgroup half* w_all = tg_h + 2048u;
    threadgroup half* w_sg  = w_all + sg * 512u;

    const uint tid    = sg * 32u + lane;
    const uint tot_v4 = rows * 64u;
    for (uint i = tid; i < 8u * 64u; i += 128u) {
        const uint m = i >> 6u;
        const uint c = (i & 63u) << 2u;
        *reinterpret_cast<threadgroup half4*>(act_s + m * 256u + c) =
            (i < tot_v4) ? half4(clamp(hc_ld_bf16x4(act + (i << 2u)), -65504.0f, 65504.0f)) : half4(0.0h);
    }

    const uint s      = sg;
    const uint h0     = tg * 16u;
    const uint n0     = s * HC_H + h0;
    const uint r_half = lane >> 2u;       // 0..7
    const uint c_off  = (lane & 3u) * 8u; // 0, 8, 16, 24

    const device uint2* W2_a = reinterpret_cast<const device uint2*>(up_w)
                             + (n0 + r_half) * 32u + (lane & 3u);
    const device uint2* W2_b = W2_a + 8u * 32u;
    const float4 sc_a = hc_ld_bf16x4(up_s + (n0 + r_half) * 4u);
    const float4 bi_a = hc_ld_bf16x4(up_b + (n0 + r_half) * 4u);
    const float4 sc_b = hc_ld_bf16x4(up_s + (n0 + r_half + 8u) * 4u);
    const float4 bi_b = hc_ld_bf16x4(up_b + (n0 + r_half + 8u) * 4u);

    // Prefetch first weight tile while waiting for act_s barrier
    uint2 pa = W2_a[0u];
    uint2 pb = W2_b[0u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
        const uint  g  = t >> 1u;
        const float sa = sc_a[g], ba = bi_a[g];
        const float sb = sc_b[g], bb = bi_b[g];
        *reinterpret_cast<threadgroup half4*>(w_sg + r_half * 32u + c_off + 0u)        = half4(fma(q4_q8_unpack_swar(pa.x), sa, ba));
        *reinterpret_cast<threadgroup half4*>(w_sg + r_half * 32u + c_off + 4u)        = half4(fma(q4_q8_unpack_swar(pa.y), sa, ba));
        *reinterpret_cast<threadgroup half4*>(w_sg + (r_half + 8u) * 32u + c_off + 0u) = half4(fma(q4_q8_unpack_swar(pb.x), sb, bb));
        *reinterpret_cast<threadgroup half4*>(w_sg + (r_half + 8u) * 32u + c_off + 4u) = half4(fma(q4_q8_unpack_swar(pb.y), sb, bb));
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (t < 7u) {
            pa = W2_a[(t + 1u) * 4u];
            pb = W2_b[(t + 1u) * 4u];
        }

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
        if (t < 7u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse 8192 B TG buffer as float[4][8][16] (2048 B) for per-stream pre-sigmoid logits.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* out_all = reinterpret_cast<threadgroup float*>(tg_h);
    threadgroup float* out_sg  = out_all + sg * 128u;
    simdgroup_store(acc0, out_sg + 0u, 16u);
    simdgroup_store(acc1, out_sg + 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads = up to 8 rows x 16 hidden cols -> zero divergence, 100% coalesced xn & mixed
    if (tid < rows * 16u) {
        const uint m   = tid >> 4u;
        const uint hl  = tid & 15u;
        const uint h   = h0 + hl;
        const uint off = m * 16u + hl;
        const device bfloat* xnr = xn + m * HC_K + h;
        const float g0 = (1.0f / (1.0f + metal::fast::exp(-out_all[0u * 128u + off]))) * float(xnr[0u * HC_H]);
        const float g1 = (1.0f / (1.0f + metal::fast::exp(-out_all[1u * 128u + off]))) * float(xnr[1u * HC_H]);
        const float g2 = (1.0f / (1.0f + metal::fast::exp(-out_all[2u * 128u + off]))) * float(xnr[2u * HC_H]);
        const float g3 = (1.0f / (1.0f + metal::fast::exp(-out_all[3u * 128u + off]))) * float(xnr[3u * HC_H]);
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
    uint2 tg_pos                  [[threadgroup_position_in_grid]],
    uint  sg                      [[simdgroup_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]]
) {
    const uint rows = params.rows;
    const uint tg   = tg_pos.y + tg_pos.x;
    if (rows == 0u || rows > 4u || tg >= 128u) return;

    // Compact 4608 B TG workspace (acts4[4][8][9]): 6+ TGs/core (75% occupancy vs 25%!).
    threadgroup float4 tg_buf4[288];
    const uint tid    = sg * 32u + lane;
    const uint tot_v4 = rows * 64u;
    for (uint i = tid; i < tot_v4; i += 128u) {
        const uint m   = i >> 6u;
        const uint sub = (i >> 3u) & 7u;
        const uint idx = i & 7u;
        tg_buf4[(m * 8u + sub) * 9u + idx] = hc_ld_bf16x4(act + (i << 2u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rows == 1u) {
        hc_up_v5_impl<1u>(tg_buf4, xn, up_w, up_s, up_b, mixed, tg, sg, lane);
    } else if (rows == 3u) {
        hc_up_v5_impl<3u>(tg_buf4, xn, up_w, up_s, up_b, mixed, tg, sg, lane);
    } else if (rows == 4u) {
        hc_up_v5_impl<4u>(tg_buf4, xn, up_w, up_s, up_b, mixed, tg, sg, lane);
    } else {
        hc_up_v5_impl<2u>(tg_buf4, xn, up_w, up_s, up_b, mixed, tg, sg, lane);
    }
}

kernel void qwen4_hc_up_mma_q8(
    const device bfloat*   xn     [[buffer(0)]],
    const device bfloat*   act    [[buffer(1)]],
    const device uint32_t* up_w   [[buffer(2)]],
    const device bfloat*   up_s   [[buffer(3)]],
    const device bfloat*   up_b   [[buffer(4)]],
    device bfloat*         mixed  [[buffer(5)]],
    constant HcParams&     params [[buffer(6)]],
    uint3 tg_pos                  [[threadgroup_position_in_grid]],
    uint  sg                      [[simdgroup_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]]
) {
    const uint row_base = tg_pos.z * 8u;
    const uint tg       = tg_pos.y + tg_pos.x;
    if (row_base >= params.rows || tg >= 128u) return;
    const uint rows_tile = min(8u, params.rows - row_base);
    threadgroup half4 tg_buf4[1024];
    threadgroup half* tg_h = reinterpret_cast<threadgroup half*>(tg_buf4);
    hc_up_v5_mma(
        tg_h, xn + ulong(row_base) * HC_K, act + ulong(row_base) * HC_LOWRANK,
        up_w, up_s, up_b, mixed + ulong(row_base) * HC_H, rows_tile, tg, sg, lane
    );
}

// ============================================================================
// 6. qwen4_hc_prefill_silu_div4
//    Prefill (R > 8) activation after tiled qwen4_qmm_q8_g64 down projection:
//      v = float(raw_down[r, j]) * 0.25f
//      act[r, j] = bfloat(v * sigmoid_bf16(v))
//    Supports in-place (act == raw_down) safely.
//
//    Buffers:
//      buffer(0): raw_down const device bfloat*  [R, 256]
//      buffer(1): act      device bfloat*        [R, 256] (may alias raw_down)
//      buffer(2): params   constant HcParams&
//
//    Dispatch:
//      threadgroups:          ((R * lowrank + 255) / 256, 1, 1)   [= (R, 1, 1) for lowrank=256]
//      threadsPerThreadgroup: (256, 1, 1)
// ============================================================================
// Match the materialised BF16 activation before the up projection.
#pragma clang fp contract(off)
kernel void qwen4_hc_prefill_silu_div4(
    const device bfloat* raw_down [[buffer(0)]],
    device bfloat*       act      [[buffer(1)]],
    constant HcParams&   params   [[buffer(2)]],
    uint idx                      [[thread_position_in_grid]]
) {
    const uint lowrank = (params.hc_lowrank != 0u) ? params.hc_lowrank : HC_LOWRANK;
    const uint total   = params.rows * lowrank;
    if (idx >= total) return;

    const float inv_hc = (params.hc_count == 0u || params.hc_count == HC_S)
        ? 0.25f
        : (1.0f / float(params.hc_count));
    const float v = float(raw_down[idx]) * inv_hc;
    act[idx] = q4_silu_bf16(bfloat(v));
}

// ============================================================================
// 7. qwen4_hc_prefill_tail_inject
//    Exact 0-ULP port of hc_fused.py `omlx_qwen4_hc_prefill_tail_inject` (R > 8):
//      - mixed[r, h] = mean_{s=0..3} (bfloat(sigmoid(up_raw[r, s*H+h])) * xn[r, s*H+h])
//        with BF16 rounding after each gate, product, and partial stream sum.
//      - When has_inject == 1 and (flags & HC_FLAG_INJ_RAW) == 0 (default):
//          stages each stream of xn in threadgroup memory (`xs[2048]`) and computes
//          exact Q8 g64 `block_inject_weight` dot product + `2 * sigmoid(v / 4)` in 1 pass
//          (reading xn ONCE from DRAM!).
//      - When has_inject == 1 and (flags & HC_FLAG_INJ_RAW) != 0:
//          reads precomputed BF16 `inj_raw [R, 4]` from buffer(2) and computes
//          `2 * sigmoid(inj_raw / 4)` with identical BF16 rounding.
//      - When has_inject == 0 (final hyper_connection_mixer):
//          skips inject computation and never accesses buffers 2, 3, 4, 6.
//
//    Buffers:
//      buffer(0): xn       const device bfloat*    [R, 8192]
//      buffer(1): up_raw   const device bfloat*    [R, 8192]
//      buffer(2): inject_w const device uint32_t*  [4, 2048] Q8 g64 (or BF16 inj_raw [R, 4] if HC_FLAG_INJ_RAW)
//      buffer(3): inject_s const device bfloat*    [4, 128]  (unused if has_inject==0 or HC_FLAG_INJ_RAW)
//      buffer(4): inject_b const device bfloat*    [4, 128]  (unused if has_inject==0 or HC_FLAG_INJ_RAW)
//      buffer(5): mixed    device bfloat*          [R, 2048]
//      buffer(6): inj      device bfloat*          [R, 4]    (unused if has_inject==0)
//      buffer(7): params   constant HcParams&
//
//    Dispatch:
//      threadgroups:          (1, 1, R)
//      threadsPerThreadgroup: (256, 1, 1)
// ============================================================================
kernel void qwen4_hc_prefill_tail_inject(
    const device bfloat*   xn       [[buffer(0)]],
    const device bfloat*   up_raw   [[buffer(1)]],
    const device uint32_t* inject_w [[buffer(2)]],
    const device bfloat*   inject_s [[buffer(3)]],
    const device bfloat*   inject_b [[buffer(4)]],
    device bfloat*         mixed    [[buffer(5)]],
    device bfloat*         inj      [[buffer(6)]],
    constant HcParams&     params   [[buffer(7)]],
    uint3 tg_pos                    [[threadgroup_position_in_grid]],
    uint  t                         [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]
) {
    #pragma clang fp reassociate(off)
    const uint row = tg_pos.z;
    if (row >= params.rows) return;

    constexpr uint ROW_BYTES = HC_K;       // Q8: 8192 bytes/row
    constexpr uint GROUPS    = HC_K / 64u; // 128
    constexpr uint PER       = HC_K / 256u;// 32
    constexpr uint VT        = HC_H / PER; // 64 (2 simdgroups)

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
            const uint   h = t + i * 256u;
            const uint   n = s * HC_H + h;
            const bfloat x = xn_r[n];
            if (do_q8_inj) xs[h] = x;
            const float g = hc_round_bf16(precise::divide(1.0f, 1.0f + fast::exp(-float(up_r[n]))));
            const float p = hc_round_bf16(g * float(x));
            acc[i] = (s == 0u) ? p : hc_round_bf16(acc[i] + p);
        }
        if (do_q8_inj) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < VT) {
                float res[HC_S] = {0.0f, 0.0f, 0.0f, 0.0f};
                float xv[4];
                const uint e0 = t * PER;
                for (uint e = e0; e < e0 + PER; e += 4u) {
                    const float sum = hc_load_vector_tg_q8(xs + e, xv);
                    const uint  ge  = s * HC_H + e;
                    const uint  g   = ge >> 6u;
                    #pragma unroll
                    for (uint r = 0u; r < HC_S; ++r) {
                        res[r] += hc_qdot_q8(
                            inject_w_bytes + r * ROW_BYTES + ge,
                            xv,
                            float(inject_s[r * GROUPS + g]),
                            float(inject_b[r * GROUPS + g]),
                            sum
                        );
                    }
                }
                #pragma unroll
                for (uint r = 0u; r < HC_S; ++r) {
                    const float v = simd_sum(res[r]);
                    if (lane == 0u) {
                        part[r][s * (VT / 32u) + sg] = v;
                    }
                }
            }
            // Stream s + 1 overwrites xs only after every inject read of stream s.
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device bfloat* mixed_r = mixed + (size_t)row * HC_H;
    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) {
        const uint h = t + i * 256u;
        mixed_r[h] = bfloat(acc[i] * 0.25f);
    }

    if (has_inject && t < HC_S) {
        float v = 0.0f;
        if (use_raw) {
            const device bfloat* inj_raw = reinterpret_cast<const device bfloat*>(inject_w);
            v = float(inj_raw[(size_t)row * HC_S + t]);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) v += part[t][i];
        }
        const float q    = hc_round_bf16(hc_round_bf16(v) * 0.25f);
        const float gate = hc_round_bf16(precise::divide(1.0f, 1.0f + fast::exp(-q)));
        inj[(size_t)row * HC_S + t] = bfloat(2.0f * gate);
    }
}
