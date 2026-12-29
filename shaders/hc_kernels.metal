#include "common.h"

// ============================================================================
// Qwen4-35B-A3B Hyper-Connection Kernels (Metal 4.0 Apple7, Unified set_bytes(0))
//   H = 2048, S = 4, K = 8192, R_low = 256, Q8 g64 weights.
//   11 PSOs (down from 17):
//     qwen4_hc_norm                (norm / write_norm / pair_write_norm, in-place h)
//     qwen4_hc_oxil_norm           (128-bit adaptive 1/2/4-stream oxil_reduce+write+norm, 0-ULP)
//     qwen4_hc_write               (write_only / pair_write_only / 4-stream oxil_write_only)
//     qwen4_hc_down_v5_q8          (rows<=4 QMV down + inject)
//     qwen4_hc_down_mma_q8         (M<=8  split16 zero-shuffle RegW BK=128, 2,176 B = 8 TGs/core)
//     qwen4_hc_down_m16_q8         (M<=16 split16 zero-shuffle RegW BK=128, 4,352 B = 7 TGs/core)
//     qwen4_hc_up_v5_q8            (rows<=4 QMV up + optional fused tap_dst)
//     qwen4_hc_up_mma_q8           (M<=8  H=8 zero-shuffle RegW BK=256 + 4-group W4 prefetch, 4,224 B = 7 TGs/core)
//     qwen4_hc_up_m16_q8           (M<=16 H=8 zero-shuffle RegW BK=256 + 4-group W4 prefetch, 8,448 B = 3 TGs/core)
//     qwen4_hc_prefill_tail_inject (R>16 prefill tail + Q8/raw inject + optional tap_dst)
//     qwen4_hc_aux                 (down_reduce TG=33 / prefill_silu_div4 / copy_tap_row)
// ============================================================================

constant constexpr uint HC_FLAG_ZERO_CENTERED = 1u, HC_FLAG_PRECISE_RSQRT = 2u;
constant constexpr uint HC_FLAG_INJ_RAW = 4u, HC_FLAG_WRITE_ANE_S32 = 8u, HC_FLAG_WRITE_TAP = 16u;
constant constexpr uint HC_H = Q4_HIDDEN_SIZE, HC_S = Q4_HC_COUNT, HC_K = Q4_STREAM_WIDTH;
constant constexpr uint HC_LR = Q4_HC_LOWRANK, HC_NORM_PER = HC_H / 256u;

// Unified Metal 4 GPU-Address-in-Params Structs (single in-place device bfloat* h: zero MSL §5.2 aliasing)
struct alignas(16) HcNormArgs { device bfloat *h, *xn; const device bfloat *branch, *peer, *prev_inj, *w; uint32_t rows, flags, mode, _pad; };
struct alignas(16) HcOxilArgs { device bfloat *h, *xn; const device bfloat *d_part, *shared_y, *prev_inj, *w; const device float *scores, *shgate; uint32_t rows, flags, ox_flags, mode_spt; };
struct alignas(16) HcDownArgs { const device bfloat *xn, *down_s, *down_b, *inj_s, *inj_b; const device uint32_t *down_w, *inj_w; device void *out0; device bfloat *out1; uint32_t rows, has_inject; };
struct alignas(16) HcUpArgs { const device bfloat *xn, *act, *up_s, *up_b; const device uint32_t *up_w; device bfloat *mixed; device half *ane_out; device bfloat *tap_dst; uint32_t rows, flags, tap_stride, tap_col_off; };
struct alignas(16) HcPrefillTailArgs { const device bfloat *xn, *up_raw, *inj_s, *inj_b; const device uint32_t *inj_w; device bfloat *mixed, *inj, *tap_dst; uint32_t rows, has_inject, flags, tap_stride, tap_col_off, _pad[3]; };
struct alignas(16) HcAuxArgs { const device void *src; device bfloat *dst0, *dst1; uint32_t mode, p0, p1, p2, p3, _pad; };
static_assert(sizeof(HcNormArgs) == 64u && sizeof(HcOxilArgs) == 80u && sizeof(HcDownArgs) == 80u && sizeof(HcUpArgs) == 80u && sizeof(HcPrefillTailArgs) == 96u && sizeof(HcAuxArgs) == 48u, "HC args size");

// ============================================================================
// Internal Helpers
// ============================================================================

static inline float hc_inv_rms(float tot, uint rows, uint flags) {
    const float denom = tot / float(HC_H) + Q4_RMS_EPS;
    if (flags & HC_FLAG_PRECISE_RSQRT) return precise::rsqrt(denom);
    if (rows == 1u || (flags & Q4_INDEPENDENT_ROWS)) return 1.0f / precise::sqrt(denom);
    return precise::rsqrt(denom);
}

#define hc_mma_u4_c1 q4_mma_q8c_u4_c1
#define hc_mma_u4_c2 q4_mma_q8c_u4_c2

// ============================================================================
// 1. qwen4_hc_norm (lightweight PSO: norm / write+norm / pair_write+norm)
// 2. qwen4_hc_oxil_norm (dedicated PSO: oxil_reduce+write+norm, grid=(1,4,R))
// 3. qwen4_hc_write (write-only: plain / pair / 4-stream oxil)
// ============================================================================

static inline void hc_add_scaled8(device bfloat* hp, float4 blo, float4 bhi, float gv, thread float4& y0, thread float4& y1) {
    float4 h0, h1; q4_ld_bf16x8(hp, h0, h1);
    y0 = q4_round_bf16x4(h0 + q4_round_bf16x4(blo * gv)); y1 = q4_round_bf16x4(h1 + q4_round_bf16x4(bhi * gv));
    q4_st_bf16x8(hp, y0, y1);
}

kernel void qwen4_hc_norm(constant HcNormArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = g.z, s = g.y; if (row >= a.rows || s >= HC_S) return;
    alignas(16) threadgroup bfloat y_bf[HC_H]; threadgroup float part[8];
    const size_t base = size_t(row) * HC_K + size_t(s) * HC_H;
    const uint k8 = t << 3u;
    device bfloat* hp = a.h + base + k8;
    const device bfloat* wp = a.w + size_t(s) * HC_H + k8;
    const bool do_w = (a.mode > 0u), is_pair = (a.mode == 2u);
    const uint4 raw_h = *reinterpret_cast<const device uint4*>(hp);
    float4 y0, y1; q4_uint4_to_f32x2(raw_h, y0, y1);
    uint4 y_pk = raw_h;
    if (do_w) {
        const float gv = float(a.prev_inj[size_t(row) * HC_S + s]);
        float4 b0, b1; q4_ld_bf16x8(a.branch + size_t(row) * HC_H + k8, b0, b1);
        if (is_pair) {
            float4 p0, p1; q4_ld_bf16x8(a.peer + size_t(row) * HC_H + k8, p0, p1);
            b0 = q4_round_bf16x4(b0 + p0); b1 = q4_round_bf16x4(b1 + p1);
        }
        y0 = q4_round_bf16x4(y0 + q4_round_bf16x4(b0 * gv));
        y1 = q4_round_bf16x4(y1 + q4_round_bf16x4(b1 * gv));
        y_pk = q4_pack_bf16x8(y0, y1);
        *reinterpret_cast<device uint4*>(hp) = y_pk;
    }
    *reinterpret_cast<threadgroup uint4*>(y_bf + k8) = y_pk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) { const float yv = float(y_bf[t + i * 256u]); ss += yv * yv; }
    ss = simd_sum(ss); if (lane == 0u) part[sg] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = hc_inv_rms(((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])), a.rows, a.flags);
    float4 w0, w1; q4_ld_bf16x8(wp, w0, w1);
    if ((a.flags & HC_FLAG_ZERO_CENTERED) != 0u) { w0 += 1.0f; w1 += 1.0f; }
    q4_st_bf16x8(a.xn + base + k8, y0 * inv * w0, y1 * inv * w1);
}

kernel void qwen4_hc_oxil_norm(constant HcOxilArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = g.z, spt = max(1u, a.mode_spt >> 8u), s_base = g.y * spt, s_end = min(HC_S, s_base + spt);
    if (row >= a.rows || s_base >= HC_S) return;
    alignas(16) threadgroup bfloat y_bf[HC_H]; threadgroup float part[8];
    const ulong k8 = ulong(t) << 3ul; float4 blo, bhi;
    q4_oxil_br8(a.d_part + ulong(row) * 8ul * HC_H, a.scores + ulong(row) * 8ul, a.shared_y, a.shgate, row, k8, a.ox_flags, blo, bhi);
    const bool zc = (a.flags & HC_FLAG_ZERO_CENTERED) != 0u;
    for (uint s = s_base; s < s_end; ++s) {
        const size_t base = size_t(row) * HC_K + size_t(s) * HC_H;
        device bfloat* hp = a.h + base + size_t(k8);
        float4 h0, h1; q4_ld_bf16x8(hp, h0, h1);
        const float gv = float(a.prev_inj[size_t(row) * HC_S + s]);
        const float4 y0 = q4_round_bf16x4(h0 + q4_round_bf16x4(blo * gv));
        const float4 y1 = q4_round_bf16x4(h1 + q4_round_bf16x4(bhi * gv));
        const uint4 y_pk = q4_pack_bf16x8(y0, y1);
        *reinterpret_cast<device uint4*>(hp) = y_pk;
        *reinterpret_cast<threadgroup uint4*>(y_bf + k8) = y_pk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < HC_NORM_PER; ++i) { const float yv = float(y_bf[t + i * 256u]); ss += yv * yv; }
        ss = simd_sum(ss); if (lane == 0u) part[sg] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = hc_inv_rms(((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])), a.rows, a.flags);
        float4 w0, w1; q4_ld_bf16x8(a.w + size_t(s) * HC_H + size_t(k8), w0, w1); if (zc) { w0 += 1.0f; w1 += 1.0f; }
        q4_st_bf16x8(a.xn + base + size_t(k8), y0 * inv * w0, y1 * inv * w1);
        if (s + 1u < s_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_hc_write(constant HcOxilArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    const uint row = g.z, mode = a.mode_spt & 255u, spt = a.mode_spt >> 8u; if (row >= a.rows) return;
    float4 y0, y1;
    if (mode == 3u) {
        const ulong k8 = (spt == 4u) ? (ulong(g.x * 128u + t) << 3ul) : (ulong(t) << 3ul); if (k8 >= HC_H) return;
        float4 lo, hi; q4_oxil_br8(a.d_part + ulong(row) * 8ul * HC_H, a.scores + ulong(row) * 8ul, a.shared_y, a.shgate, row, k8, a.ox_flags, lo, hi);
        if (spt == 4u) {
            const float4 gv = q4_ld_bf16x4(a.prev_inj + size_t(row) * HC_S);
            #pragma unroll
            for (uint s = 0u; s < HC_S; ++s) hc_add_scaled8(a.h + size_t(row) * HC_K + size_t(s) * HC_H + size_t(k8), lo, hi, gv[s], y0, y1);
        } else if (g.y < HC_S) hc_add_scaled8(a.h + size_t(row) * HC_K + size_t(g.y) * HC_H + size_t(k8), lo, hi, float(a.prev_inj[size_t(row) * HC_S + g.y]), y0, y1);
        return;
    }
    if (g.y >= HC_S) return;
    const uint k8 = t << 3u; float4 b0, b1; q4_ld_bf16x8(a.d_part + size_t(row) * HC_H + k8, b0, b1);
    if (mode == 2u) { float4 p0, p1; q4_ld_bf16x8(a.shared_y + size_t(row) * HC_H + k8, p0, p1); b0 = q4_round_bf16x4(b0 + p0); b1 = q4_round_bf16x4(b1 + p1); }
    hc_add_scaled8(a.h + size_t(row) * HC_K + size_t(g.y) * HC_H + k8, b0, b1, float(a.prev_inj[size_t(row) * HC_S + g.y]), y0, y1);
}

// ============================================================================
// 4. HC Down + Inject (v5 QMV for rows<=4; split16 zero-shuffle RegW BK=128 MMA for M<=16)
// ============================================================================

template <uint ROWS>
static inline void hc_down_v5_rps2(constant HcDownArgs& a, threadgroup float* part, uint tg, uint sg, uint lane) {
    #pragma clang fp reassociate(off)
    constexpr uint SLICE = HC_K / 4u, GROUPS = HC_K / 64u, S_GROUPS = SLICE / 64u, ROW_U2 = HC_K / 8u, S_U2 = SLICE / 8u;
    constexpr uint N_DOWN_TGS = HC_LR / 4u;
    if (tg >= N_DOWN_TGS + ((a.has_inject != 0u) ? 1u : 0u)) return;
    const bool is_down = tg < N_DOWN_TGS;
    const uint rg = sg & 1u, ks = sg >> 1u, row0 = (is_down ? tg : (tg - N_DOWN_TGS)) * 4u + rg * 2u;
    const device uint2* W2 = reinterpret_cast<const device uint2*>(is_down ? a.down_w : a.inj_w) + row0 * ROW_U2 + ks * S_U2 + lane;
    const device bfloat *Sp = (is_down ? a.down_s : a.inj_s) + row0 * GROUPS + ks * S_GROUPS;
    const device bfloat *Bp = (is_down ? a.down_b : a.inj_b) + row0 * GROUPS + ks * S_GROUPS;
    const uint lane_g = lane >> 3u, lane_x = ks * SLICE + lane * 8u;
    float acc0[ROWS] = {}, acc1[ROWS] = {};
    for (uint k = 0u, g0 = 0u, woff = 0u; k < SLICE; k += 256u, g0 += 4u, woff += 32u) {
        const uint2 p0 = W2[woff], p1 = W2[ROW_U2 + woff];
        const float sc0 = float(Sp[g0 + lane_g]), bi0 = float(Bp[g0 + lane_g]);
        const float sc1 = float(Sp[GROUPS + g0 + lane_g]), bi1 = float(Bp[GROUPS + g0 + lane_g]);
        const float4 w0a = fma(q4_q8_unpack_swar(p0.x), sc0, bi0), w0b = fma(q4_q8_unpack_swar(p0.y), sc0, bi0);
        const float4 w1a = fma(q4_q8_unpack_swar(p1.x), sc1, bi1), w1b = fma(q4_q8_unpack_swar(p1.y), sc1, bi1);
        #pragma unroll
        for (uint m = 0u; m < ROWS; ++m) {
            float4 x0, x1; q4_ld_bf16x8(a.xn + m * HC_K + lane_x + k, x0, x1);
            acc0[m] += dot(w0a, x0) + dot(w0b, x1); acc1[m] += dot(w1a, x0) + dot(w1b, x1);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < ROWS; ++m) {
        const float v0 = simd_sum(acc0[m]), v1 = simd_sum(acc1[m]);
        if (lane == 0u) { part[(ks * 4u + rg * 2u) * ROWS + m] = v0; part[(ks * 4u + rg * 2u + 1u) * ROWS + m] = v1; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32u + lane;
    if (tid < 4u * ROWS) {
        const uint rl = tid / ROWS, m = tid - rl * ROWS;
        const float v = ((part[rl * ROWS + m] + part[(4u + rl) * ROWS + m]) + (part[(8u + rl) * ROWS + m] + part[(12u + rl) * ROWS + m])) * 0.25f;
        if (is_down) reinterpret_cast<device bfloat*>(a.out0)[m * HC_LR + tg * 4u + rl] = bfloat(precise::divide(v, 1.0f + fast::exp(-v)));
        else { const uint ir = (tg - N_DOWN_TGS) * 4u + rl; if (ir < HC_S) a.out1[m * HC_S + ir] = bfloat(precise::divide(2.0f, 1.0f + fast::exp(-v))); }
    }
}

kernel void qwen4_hc_down_v5_q8(
    constant HcDownArgs& a [[buffer(0)]], uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (a.rows == 0u || a.rows > 4u) return;
    threadgroup float buf[64];
    const uint tg = g.y + g.x;
    if (a.rows == 1u)      hc_down_v5_rps2<1u>(a, buf, tg, sg, lane);
    else if (a.rows == 2u) hc_down_v5_rps2<2u>(a, buf, tg, sg, lane);
    else if (a.rows == 3u) hc_down_v5_rps2<3u>(a, buf, tg, sg, lane);
    else                   hc_down_v5_rps2<4u>(a, buf, tg, sg, lane);
}

// Split-K (K_SPLIT=16) zero-shuffle centered-integer-Q8 BK=128 BK_PAD=136 (Y^T = W * X^T):
// 2,176 B (8 TGs/core, M<=8) / 4,352 B (7 TGs/core, M<=16), sx packed in free Xs row padding, maxThr=1024!
template <uint TILE_M>
static inline void hc_down_split16_impl(
    constant HcDownArgs& a, threadgroup half* Xs, uint tg_k, uint tg_n, uint sg, uint lane
) {
    constexpr uint N_DOWN_TGS = HC_LR / 32u, K_SLICE = HC_K / 16u, BK = 128u, K_ITERS = K_SLICE / BK, BK_PAD = 136u, ROW_F = BK_PAD / 2u;
    constexpr uint NM = TILE_M / 8u, PART_N = HC_LR + HC_S;
    const uint rows = a.rows;
    if (tg_k >= 16u || tg_n >= N_DOWN_TGS + ((a.has_inject != 0u) ? 1u : 0u)) return;

    threadgroup float* xf_smem = reinterpret_cast<threadgroup float*>(Xs);
    const bool is_down = tg_n < N_DOWN_TGS;
    const uint col_base = is_down ? (tg_n * 32u) : 0u, valid_n = is_down ? 32u : HC_S, out_col = is_down ? (tg_n * 32u) : HC_LR;
    const uint tid = sg * 32u + lane;
    const uint xr0 = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint x_perm = (xc & 64u) + (((xc & 15u) >> 1u) << 3u) + (((xc & 63u) >> 4u) << 1u);
    const device bfloat* x_slice = a.xn + ulong(tg_k) * K_SLICE + xc;

    const uint qid = lane >> 2u, sm = (qid & 4u) + ((lane >> 1u) & 3u), col = (qid & 2u) | (lane & 1u);
    const uint tok0 = col * 2u, tok1 = tok0 + 1u;
    const uint wr = sg * 8u + sm;
    const bool w_ok = wr < valid_n;
    const uint w_row = col_base + (w_ok ? wr : 0u);
    const ushort wm = w_ok ? ushort(0xFFFFu) : ushort(0u);
    const device uint4*  W4 = reinterpret_cast<const device uint4*>(is_down ? a.down_w : a.inj_w) + ulong(w_row) * 512ul + ulong(tg_k) * 32ul + ulong(col);
    const device ushort* Sp = reinterpret_cast<const device ushort*>(is_down ? a.down_s : a.inj_s) + ulong(w_row) * 128ul + ulong(tg_k) * 8ul;
    const device ushort* Bp = reinterpret_cast<const device ushort*>(is_down ? a.down_b : a.inj_b) + ulong(w_row) * 128ul + ulong(tg_k) * 8ul;

    simdgroup_float8x8 acc[NM];
    #pragma unroll
    for (uint mb = 0u; mb < NM; ++mb) acc[mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint t = 0u; t < K_ITERS; ++t) {
        const uint4 c0 = W4[t * 8u];
        const uint4 c1_pre = (NM == 1u) ? W4[t * 8u + 4u] : uint4(0u);
        const ushort2 sb0 = ushort2(Sp[t * 2u], Bp[t * 2u]) & wm;
        const ushort2 sb1_pre = (NM == 1u) ? (ushort2(Sp[t * 2u + 1u], Bp[t * 2u + 1u]) & wm) : sb0;
        const ulong kb = ulong(t) * BK;
        #pragma clang loop unroll(disable)
        for (uint mb = 0u; mb < NM; ++mb) {
            const uint xr = mb * 8u + xr0, xm32 = (xr < rows) ? 0xFFFFFFFFu : 0u;
            const uint4 raw = (*reinterpret_cast<const device uint4*>(x_slice + ulong(min(xr, rows - 1u)) * HC_K + kb)) & xm32;
            float4 f0, f1; q4_uint4_to_f32x2(raw, f0, f1);
            const half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
            threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(Xs + xr * BK_PAD + x_perm);
            xd2[0] = h0.xy; xd2[4] = h0.zw; xd2[8] = h1.xy; xd2[12] = h1.zw;
            const float4 s4 = float4(h0) + float4(h1);
            float sv = (s4.x + s4.y) + (s4.z + s4.w);
            sv += simd_shuffle_xor(sv, ushort(1u));
            sv += simd_shuffle_xor(sv, ushort(2u));
            sv += simd_shuffle_xor(sv, ushort(4u));
            if ((lane & 7u) == 0u) xf_smem[xr * ROW_F + 64u + ((lane >> 3u) & 1u)] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (NM == 1u) {
            const float2 sf0 = as_type<float2>(uint2(sb0) << 16u);
            const float bi0 = fma(128.0f, sf0.x, sf0.y);
            simdgroup_float8x8 tg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            hc_mma_u4_c1(c0, Xs, BK_PAD, 0u, tg0);
            acc[0].thread_elements()[0] += fma(sf0.x, tg0.thread_elements()[0], bi0 * xf_smem[tok0 * ROW_F + 64u]);
            acc[0].thread_elements()[1] += fma(sf0.x, tg0.thread_elements()[1], bi0 * xf_smem[tok1 * ROW_F + 64u]);

            const float2 sf1 = as_type<float2>(uint2(sb1_pre) << 16u);
            const float bi1 = fma(128.0f, sf1.x, sf1.y);
            tg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            hc_mma_u4_c1(c1_pre, Xs, BK_PAD, 64u, tg0);
            acc[0].thread_elements()[0] += fma(sf1.x, tg0.thread_elements()[0], bi1 * xf_smem[tok0 * ROW_F + 65u]);
            acc[0].thread_elements()[1] += fma(sf1.x, tg0.thread_elements()[1], bi1 * xf_smem[tok1 * ROW_F + 65u]);
        } else {
            const uint4 c1 = W4[t * 8u + 4u];
            const float2 sf0 = as_type<float2>(uint2(sb0) << 16u);
            const float bi0 = fma(128.0f, sf0.x, sf0.y);
            simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            hc_mma_u4_c2(c0, Xs, BK_PAD, 0u, t0, t1);
            acc[0].thread_elements()[0] += fma(sf0.x, t0.thread_elements()[0], bi0 * xf_smem[tok0 * ROW_F + 64u]);
            acc[0].thread_elements()[1] += fma(sf0.x, t0.thread_elements()[1], bi0 * xf_smem[tok1 * ROW_F + 64u]);
            acc[NM - 1u].thread_elements()[0] += fma(sf0.x, t1.thread_elements()[0], bi0 * xf_smem[(8u + tok0) * ROW_F + 64u]);
            acc[NM - 1u].thread_elements()[1] += fma(sf0.x, t1.thread_elements()[1], bi0 * xf_smem[(8u + tok1) * ROW_F + 64u]);

            const float2 sf1 = as_type<float2>(uint2(ushort2(Sp[t * 2u + 1u], Bp[t * 2u + 1u]) & wm) << 16u);
            const float bi1 = fma(128.0f, sf1.x, sf1.y);
            t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            hc_mma_u4_c2(c1, Xs, BK_PAD, 64u, t0, t1);
            acc[0].thread_elements()[0] += fma(sf1.x, t0.thread_elements()[0], bi1 * xf_smem[tok0 * ROW_F + 65u]);
            acc[0].thread_elements()[1] += fma(sf1.x, t0.thread_elements()[1], bi1 * xf_smem[tok1 * ROW_F + 65u]);
            acc[NM - 1u].thread_elements()[0] += fma(sf1.x, t1.thread_elements()[0], bi1 * xf_smem[(8u + tok0) * ROW_F + 65u]);
            acc[NM - 1u].thread_elements()[1] += fma(sf1.x, t1.thread_elements()[1], bi1 * xf_smem[(8u + tok1) * ROW_F + 65u]);
        }
        if (t + 1u < K_ITERS) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* p_base = reinterpret_cast<device float*>(a.out0) + ulong(tg_k) * ulong(TILE_M) * PART_N;
    if (is_down) {
        #pragma unroll
        for (uint mb = 0u; mb < NM; ++mb) simdgroup_store(acc[mb], p_base + ulong(mb * 8u) * PART_N + out_col + sg * 8u, PART_N, ulong2(0, 0), true);
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint STAGE_LD = 36u;
    threadgroup float* stage = reinterpret_cast<threadgroup float*>(Xs);
    #pragma unroll
    for (uint mb = 0u; mb < NM; ++mb) simdgroup_store(acc[mb], stage + (mb * 8u) * STAGE_LD + sg * 8u, STAGE_LD, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rows) {
        *reinterpret_cast<device float4*>(p_base + ulong(tid) * PART_N + HC_LR) = *reinterpret_cast<const threadgroup float4*>(stage + tid * STAGE_LD);
    }
}

kernel void qwen4_hc_down_mma_q8(constant HcDownArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (a.rows == 0u || a.rows > 8u) return;
    alignas(16) threadgroup half Xs[8u * 136u]; // 2,176 B -> 8 TGs/core (maxThr=1024)!
    hc_down_split16_impl<8u>(a, Xs, g.x, g.y, sg, lane);
}

kernel void qwen4_hc_down_m16_q8(constant HcDownArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (a.rows == 0u || a.rows > 16u) return;
    alignas(16) threadgroup half Xs[16u * 136u]; // 4,352 B -> 7 TGs/core!
    hc_down_split16_impl<16u>(a, Xs, g.x, g.y, sg, lane);
}

// ============================================================================
// 5. HC Up (v5 QMV for rows<=4; H=8 zero-shuffle RegW BK=256 MMA for M<=16)
// ============================================================================

template <uint ROWS>
static inline void hc_up_v5_impl(const threadgroup float4* acts4, constant HcUpArgs& a, uint tg, uint sg, uint lane) {
    #pragma clang fp reassociate(off)
    const uint s = lane >> 3u, sub = lane & 7u, gq = sub >> 1u;
    #pragma unroll
    for (uint hi = 0u; hi < 4u; ++hi) {
        const uint h = tg * 16u + sg * 4u + hi, n = s * HC_H + h;
        const device uint2* W2 = reinterpret_cast<const device uint2*>(a.up_w) + n * 32u + sub * 4u;
        const float sc = float(a.up_s[n * 4u + gq]), bi = float(a.up_b[n * 4u + gq]);
        float acc[ROWS] = {};
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint2 p = W2[c];
            const float4 w0 = fma(q4_q8_unpack_swar(p.x), sc, bi), w1 = fma(q4_q8_unpack_swar(p.y), sc, bi);
            #pragma unroll
            for (uint m = 0u; m < ROWS; ++m) { const uint ab = (m * 8u + sub) * 9u + c * 2u; acc[m] += dot(w0, acts4[ab]) + dot(w1, acts4[ab + 1u]); }
        }
        #pragma unroll
        for (uint m = 0u; m < ROWS; ++m) {
            float v = acc[m]; v += simd_shuffle_xor(v, ushort(1u)); v += simd_shuffle_xor(v, ushort(2u)); v += simd_shuffle_xor(v, ushort(4u));
            float gv = (sub == 0u) ? (precise::divide(1.0f, 1.0f + fast::exp(-v)) * float(a.xn[m * HC_K + n])) : 0.0f;
            gv += simd_shuffle_down(gv, ushort(8u)); gv += simd_shuffle_down(gv, ushort(16u));
            if (lane == 0u) {
                const bfloat res_bf = bfloat(gv * 0.25f);
                a.mixed[m * HC_H + h] = res_bf;
                if ((a.flags & HC_FLAG_WRITE_TAP) != 0u) a.tap_dst[ulong(m) * ulong(a.tap_stride) + ulong(a.tap_col_off + h)] = res_bf;
            }
        }
    }
}

kernel void qwen4_hc_up_v5_q8(constant HcUpArgs& a [[buffer(0)]], uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = a.rows, tg = g.y + g.x;
    if (rows == 0u || rows > 4u || tg >= 128u) return;
    threadgroup float4 buf4[288];
    for (uint i = sg * 32u + lane; i < rows * 64u; i += 128u)
        buf4[((i >> 6u) * 8u + ((i >> 3u) & 7u)) * 9u + (i & 7u)] = q4_ld_bf16x4(a.act + (i << 2u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rows == 1u)      hc_up_v5_impl<1u>(buf4, a, tg, sg, lane);
    else if (rows == 2u) hc_up_v5_impl<2u>(buf4, a, tg, sg, lane);
    else if (rows == 3u) hc_up_v5_impl<3u>(buf4, a, tg, sg, lane);
    else                 hc_up_v5_impl<4u>(buf4, a, tg, sg, lane);
}

// Zero-shuffle centered-integer-Q8 H=8 BK=256 (256 TGs, 0 inner barriers, 4-group W4 prefetch,
// sx packed into the 4 free padding floats per row at Xs[ar*264+256] -> 4,224 B M<=8 / 8,448 B M<=16, maxThr=1024!).
template <uint TILE_M>
static inline void hc_up_mma_impl(threadgroup half* Xs, constant HcUpArgs& a, uint row_base, uint tg, uint sg, uint lane) {
    constexpr uint BK_PAD = 264u, ROW_F = BK_PAD / 2u, NM = TILE_M / 8u, SG_STRIDE = TILE_M * 8u;
    threadgroup float* xf_smem = reinterpret_cast<threadgroup float*>(Xs);
    const uint rows = min(TILE_M, a.rows - row_base), tid = sg * 32u + lane, h_base = tg * 8u;

    const uint qid = lane >> 2u, sm = (qid & 4u) + ((lane >> 1u) & 3u), col = (qid & 2u) | (lane & 1u);
    const uint tok0 = col * 2u, tok1 = tok0 + 1u;
    const uint n0 = sg * HC_H + h_base + sm;
    const device uint4* W4 = reinterpret_cast<const device uint4*>(a.up_w) + ulong(n0) * 16ul + ulong(col);
    const uint4 w0 = W4[0];
    const uint4 w1 = (NM == 1u) ? W4[4u] : uint4(0u); // issue g=0(,1) cold DRAM reads BEFORE Xs load & barrier

    const device bfloat* act_tile = a.act + ulong(row_base) * HC_LR;
    const uint ar0 = tid >> 4u, ac0 = (tid & 15u) << 4u;
    const uint gx = ac0 >> 6u, col_x = (ac0 & 63u) >> 4u;
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) {
        const uint ar = m * 8u + ar0, am32 = (ar < rows) ? 0xFFFFFFFFu : 0u;
        const device uint4* A8 = reinterpret_cast<const device uint4*>(act_tile + ulong(min(ar, rows - 1u)) * HC_LR + ac0);
        float sv = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            float4 f0, f1; q4_uint4_to_f32x2(A8[j] & am32, f0, f1);
            const half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
            threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(Xs + ar * BK_PAD + gx * 64u + j * 32u + (col_x << 1u));
            xd2[0] = h0.xy; xd2[4] = h0.zw; xd2[8] = h1.xy; xd2[12] = h1.zw;
            const float4 s4 = float4(h0) + float4(h1);
            sv += (s4.x + s4.y) + (s4.z + s4.w);
        }
        sv += simd_shuffle_xor(sv, ushort(1u));
        sv += simd_shuffle_xor(sv, ushort(2u));
        if ((lane & 3u) == 0u) xf_smem[ar * ROW_F + 128u + gx] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device ushort* Sp = reinterpret_cast<const device ushort*>(a.up_s + ulong(n0) * 4ul);
    const device ushort* Bp = reinterpret_cast<const device ushort*>(a.up_b + ulong(n0) * 4ul);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (NM == 1u) {
        const uint4 w2 = W4[8u], w3 = W4[12u];
        const uint4 ws[4] = { w0, w1, w2, w3 };
        #pragma unroll
        for (uint gi = 0u; gi < 4u; ++gi) {
            const float2 sf = as_type<float2>(uint2(ushort2(Sp[gi], Bp[gi])) << 16u);
            const float bi = fma(128.0f, sf.x, sf.y);
            simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            hc_mma_u4_c1(ws[gi], Xs, BK_PAD, gi * 64u, t0);
            acc0.thread_elements()[0] += fma(sf.x, t0.thread_elements()[0], bi * xf_smem[tok0 * ROW_F + 128u + gi]);
            acc0.thread_elements()[1] += fma(sf.x, t0.thread_elements()[1], bi * xf_smem[tok1 * ROW_F + 128u + gi]);
        }
    } else {
        uint4 pw = w0;
        #pragma clang loop unroll(disable)
        for (uint gi = 0u; gi < 4u; ++gi) {
            const uint4 cur = pw;
            if (gi + 1u < 4u) pw = W4[(gi + 1u) * 4u];
            const float2 sf = as_type<float2>(uint2(ushort2(Sp[gi], Bp[gi])) << 16u);
            const float bi = fma(128.0f, sf.x, sf.y);
            simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            hc_mma_u4_c2(cur, Xs, BK_PAD, gi * 64u, t0, t1);
            acc0.thread_elements()[0] += fma(sf.x, t0.thread_elements()[0], bi * xf_smem[tok0 * ROW_F + 128u + gi]);
            acc0.thread_elements()[1] += fma(sf.x, t0.thread_elements()[1], bi * xf_smem[tok1 * ROW_F + 128u + gi]);
            acc1.thread_elements()[0] += fma(sf.x, t1.thread_elements()[0], bi * xf_smem[(8u + tok0) * ROW_F + 128u + gi]);
            acc1.thread_elements()[1] += fma(sf.x, t1.thread_elements()[1], bi * xf_smem[(8u + tok1) * ROW_F + 128u + gi]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* oa = reinterpret_cast<threadgroup float*>(Xs);
    simdgroup_store(acc0, oa + sg * SG_STRIDE, 8u, ulong2(0, 0), true);
    if (NM == 2u) simdgroup_store(acc1, oa + sg * SG_STRIDE + 64u, 8u, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device bfloat* xn_tile = a.xn + ulong(row_base) * HC_K;
    device bfloat* mix_tile = a.mixed + ulong(row_base) * HC_H;
    const bool write_ane = (a.flags & HC_FLAG_WRITE_ANE_S32) != 0u;
    const bool write_tap = (a.flags & HC_FLAG_WRITE_TAP) != 0u;
    if (tid < rows * 8u) {
        const uint m = tid >> 3u, h = h_base + (tid & 7u);
        const device bfloat* xnr = xn_tile + ulong(m) * HC_K + h;
        const float g0 = q4_sigmoid_fast(oa[0u * SG_STRIDE + tid]) * float(xnr[0u * HC_H]);
        const float g1 = q4_sigmoid_fast(oa[1u * SG_STRIDE + tid]) * float(xnr[1u * HC_H]);
        const float g2 = q4_sigmoid_fast(oa[2u * SG_STRIDE + tid]) * float(xnr[2u * HC_H]);
        const float g3 = q4_sigmoid_fast(oa[3u * SG_STRIDE + tid]) * float(xnr[3u * HC_H]);
        const float res = ((g0 + g1) + (g2 + g3)) * 0.25f;
        const bfloat res_bf = bfloat(res);
        mix_tile[ulong(m) * HC_H + h] = res_bf;
        if (write_tap) a.tap_dst[ulong(row_base + m) * ulong(a.tap_stride) + ulong(a.tap_col_off + h)] = res_bf;
        if (write_ane) a.ane_out[ulong(h) * 32ul + (row_base + m)] = half(clamp(q4_round_bf16(res), -65504.0f, 65504.0f));
    }
    if (write_ane && row_base == 0u && a.rows < 32u) {
        const uint pad_rows = 32u - a.rows;
        for (uint p = tid; p < pad_rows * 8u; p += 128u) a.ane_out[ulong(h_base + (p & 7u)) * 32ul + (a.rows + (p >> 3u))] = half(0.0h);
    }
}

kernel void qwen4_hc_up_mma_q8(constant HcUpArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row_base = g.z * 8u, tg = g.y + g.x;
    if (row_base >= a.rows || tg >= 256u) return;
    alignas(16) threadgroup half Xs[8u * 264u]; // 4,224 B -> 7 TGs/core (maxThr=1024), 0 inner barriers!
    hc_up_mma_impl<8u>(Xs, a, row_base, tg, sg, lane);
}

// 2-pass BK=128 centered-int-Q8 HC Up for M=9..16: cuts TG SRAM 8,448 B -> 4,352 B (3 -> 7 TGs/core, maxThr=1024!).
static inline void hc_up_m16_bk128_impl(threadgroup half* Xs, constant HcUpArgs& a, uint row_base, uint tg, uint sg, uint lane) {
    constexpr uint TILE_M = 16u, BK_PAD = 136u, ROW_F = BK_PAD / 2u, SG_STRIDE = TILE_M * 8u;
    threadgroup float* xf_smem = reinterpret_cast<threadgroup float*>(Xs);
    const uint rows = min(TILE_M, a.rows - row_base), tid = sg * 32u + lane, h_base = tg * 8u;

    const uint qid = lane >> 2u, sm = (qid & 4u) + ((lane >> 1u) & 3u), col = (qid & 2u) | (lane & 1u);
    const uint tok0 = col * 2u, tok1 = tok0 + 1u;
    const uint n0 = sg * HC_H + h_base + sm;
    const device uint4* W4 = reinterpret_cast<const device uint4*>(a.up_w) + ulong(n0) * 16ul + ulong(col);
    const device ushort* Sp = reinterpret_cast<const device ushort*>(a.up_s + ulong(n0) * 4ul);
    const device ushort* Bp = reinterpret_cast<const device ushort*>(a.up_b + ulong(n0) * 4ul);

    const device bfloat* act_tile = a.act + ulong(row_base) * HC_LR;
    const uint ar0 = tid >> 4u, ac = (tid & 15u) << 3u;
    const uint x_perm = (ac & 64u) + (((ac & 15u) >> 1u) << 3u) + (((ac & 63u) >> 4u) << 1u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    #pragma clang loop unroll(disable)
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint g0 = pass * 2u;
        const uint4 c0 = W4[pass * 8u];
        #pragma unroll
        for (uint m = 0u; m < 2u; ++m) {
            const uint ar = m * 8u + ar0, am32 = (ar < rows) ? 0xFFFFFFFFu : 0u;
            const uint4 raw = (*reinterpret_cast<const device uint4*>(act_tile + ulong(min(ar, rows - 1u)) * HC_LR + pass * 128u + ac)) & am32;
            float4 f0, f1; q4_uint4_to_f32x2(raw, f0, f1);
            const half4 h0 = half4(clamp(f0, -65504.0f, 65504.0f));
            const half4 h1 = half4(clamp(f1, -65504.0f, 65504.0f));
            threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(Xs + ar * BK_PAD + x_perm);
            xd2[0] = h0.xy; xd2[4] = h0.zw; xd2[8] = h1.xy; xd2[12] = h1.zw;
            const float4 s4 = float4(h0) + float4(h1);
            float sv = (s4.x + s4.y) + (s4.z + s4.w);
            sv += simd_shuffle_xor(sv, ushort(1u));
            sv += simd_shuffle_xor(sv, ushort(2u));
            sv += simd_shuffle_xor(sv, ushort(4u));
            if ((lane & 7u) == 0u) xf_smem[ar * ROW_F + 64u + ((lane >> 3u) & 1u)] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint4 c1 = W4[pass * 8u + 4u];
        {
            const float2 sf0 = as_type<float2>(uint2(ushort2(Sp[g0], Bp[g0])) << 16u);
            const float bi0 = fma(128.0f, sf0.x, sf0.y);
            simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            hc_mma_u4_c2(c0, Xs, BK_PAD, 0u, t0, t1);
            acc0.thread_elements()[0] += fma(sf0.x, t0.thread_elements()[0], bi0 * xf_smem[tok0 * ROW_F + 64u]);
            acc0.thread_elements()[1] += fma(sf0.x, t0.thread_elements()[1], bi0 * xf_smem[tok1 * ROW_F + 64u]);
            acc1.thread_elements()[0] += fma(sf0.x, t1.thread_elements()[0], bi0 * xf_smem[(8u + tok0) * ROW_F + 64u]);
            acc1.thread_elements()[1] += fma(sf0.x, t1.thread_elements()[1], bi0 * xf_smem[(8u + tok1) * ROW_F + 64u]);
        }
        {
            const float2 sf1 = as_type<float2>(uint2(ushort2(Sp[g0 + 1u], Bp[g0 + 1u])) << 16u);
            const float bi1 = fma(128.0f, sf1.x, sf1.y);
            simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            hc_mma_u4_c2(c1, Xs, BK_PAD, 64u, t0, t1);
            acc0.thread_elements()[0] += fma(sf1.x, t0.thread_elements()[0], bi1 * xf_smem[tok0 * ROW_F + 65u]);
            acc0.thread_elements()[1] += fma(sf1.x, t0.thread_elements()[1], bi1 * xf_smem[tok1 * ROW_F + 65u]);
            acc1.thread_elements()[0] += fma(sf1.x, t1.thread_elements()[0], bi1 * xf_smem[(8u + tok0) * ROW_F + 65u]);
            acc1.thread_elements()[1] += fma(sf1.x, t1.thread_elements()[1], bi1 * xf_smem[(8u + tok1) * ROW_F + 65u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* oa = reinterpret_cast<threadgroup float*>(Xs);
    simdgroup_store(acc0, oa + sg * SG_STRIDE, 8u, ulong2(0, 0), true);
    simdgroup_store(acc1, oa + sg * SG_STRIDE + 64u, 8u, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device bfloat* xn_tile = a.xn + ulong(row_base) * HC_K;
    device bfloat* mix_tile = a.mixed + ulong(row_base) * HC_H;
    const bool write_ane = (a.flags & HC_FLAG_WRITE_ANE_S32) != 0u;
    const bool write_tap = (a.flags & HC_FLAG_WRITE_TAP) != 0u;
    if (tid < rows * 8u) {
        const uint m = tid >> 3u, h = h_base + (tid & 7u);
        const device bfloat* xnr = xn_tile + ulong(m) * HC_K + h;
        const float g0 = q4_sigmoid_fast(oa[0u * SG_STRIDE + tid]) * float(xnr[0u * HC_H]);
        const float g1 = q4_sigmoid_fast(oa[1u * SG_STRIDE + tid]) * float(xnr[1u * HC_H]);
        const float g2 = q4_sigmoid_fast(oa[2u * SG_STRIDE + tid]) * float(xnr[2u * HC_H]);
        const float g3 = q4_sigmoid_fast(oa[3u * SG_STRIDE + tid]) * float(xnr[3u * HC_H]);
        const float res = ((g0 + g1) + (g2 + g3)) * 0.25f;
        const bfloat res_bf = bfloat(res);
        mix_tile[ulong(m) * HC_H + h] = res_bf;
        if (write_tap) a.tap_dst[ulong(row_base + m) * ulong(a.tap_stride) + ulong(a.tap_col_off + h)] = res_bf;
        if (write_ane) a.ane_out[ulong(h) * 32ul + (row_base + m)] = half(clamp(q4_round_bf16(res), -65504.0f, 65504.0f));
    }
    if (write_ane && row_base == 0u && a.rows < 32u) {
        const uint pad_rows = 32u - a.rows;
        for (uint p = tid; p < pad_rows * 8u; p += 128u) a.ane_out[ulong(h_base + (p & 7u)) * 32ul + (a.rows + (p >> 3u))] = half(0.0h);
    }
}

kernel void qwen4_hc_up_m16_q8(constant HcUpArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row_base = g.z * 16u, tg = g.y + g.x;
    if (row_base >= a.rows || tg >= 256u) return;
    alignas(16) threadgroup half Xs[16u * 136u]; // 4,352 B (oa=2,048 B reuses Xs) -> 7 TGs/core, maxThr=1024!
    hc_up_m16_bk128_impl(Xs, a, row_base, tg, sg, lane);
}

// ============================================================================
// 6. Prefill Tail/Inject (R>16) & Zero-SRAM Utility Kernel
// ============================================================================

kernel void qwen4_hc_prefill_tail_inject(
    constant HcPrefillTailArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const uint row = g.z;
    if (row >= a.rows) return;
    constexpr uint GROUPS = HC_K / 64u, PER = HC_K / 256u, VT = HC_H / PER;
    const bool has_inj = (a.has_inject != 0u), use_raw = (a.flags & HC_FLAG_INJ_RAW) != 0u, do_q8 = has_inj && !use_raw;
    threadgroup bfloat xs[HC_H]; threadgroup float part[HC_S][8];
    const device bfloat *xn_r = a.xn + size_t(row) * HC_K, *up_r = a.up_raw + size_t(row) * HC_K;
    const device uint8_t* iw_b = reinterpret_cast<const device uint8_t*>(a.inj_w);

    float acc[HC_NORM_PER];
    for (uint s = 0u; s < HC_S; ++s) {
        #pragma unroll
        for (uint i = 0u; i < HC_NORM_PER; ++i) {
            const uint h = t + i * 256u, n = s * HC_H + h;
            const bfloat x = xn_r[n]; if (do_q8) xs[h] = x;
            const float p = q4_round_bf16(q4_round_bf16(precise::divide(1.0f, 1.0f + fast::exp(-float(up_r[n])))) * float(x));
            acc[i] = (s == 0u) ? p : q4_round_bf16(acc[i] + p);
        }
        if (do_q8) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < VT) {
                float res[HC_S] = {};
                for (uint e = t * PER; e < (t + 1u) * PER; e += 4u) {
                    float xv[4], sum = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { const float v = float(xs[e + j]); sum += v; xv[j] = v; }
                    const uint ge = s * HC_H + e, gq = ge >> 6u;
                    #pragma unroll
                    for (uint r = 0u; r < HC_S; ++r) {
                        const device uint8_t* wb = iw_b + r * HC_K + ge;
                        float dv = 0.0f;
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) dv += xv[j] * float(wb[j]);
                        res[r] += fma(float(a.inj_s[r * GROUPS + gq]), dv, sum * float(a.inj_b[r * GROUPS + gq]));
                    }
                }
                #pragma unroll
                for (uint r = 0u; r < HC_S; ++r) { const float v = simd_sum(res[r]); if (lane == 0u) part[r][s * (VT / 32u) + sg] = v; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    device bfloat* mr = a.mixed + size_t(row) * HC_H;
    const bool write_tap = (a.flags & HC_FLAG_WRITE_TAP) != 0u;
    device bfloat* tr = write_tap ? (a.tap_dst + ulong(row) * ulong(a.tap_stride) + ulong(a.tap_col_off)) : nullptr;
    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) {
        const uint h = t + i * 256u;
        const bfloat res_bf = bfloat(acc[i] * 0.25f);
        mr[h] = res_bf;
        if (write_tap) tr[h] = res_bf;
    }
    if (has_inj && t < HC_S) {
        float v = use_raw ? float(reinterpret_cast<const device bfloat*>(a.inj_w)[size_t(row) * HC_S + t]) : 0.0f;
        if (!use_raw) {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) v += part[t][i];
        }
        const float q = q4_round_bf16(q4_round_bf16(v) * 0.25f);
        a.inj[size_t(row) * HC_S + t] = bfloat(2.0f * q4_round_bf16(precise::divide(1.0f, 1.0f + fast::exp(-q))));
    }
}

kernel void qwen4_hc_aux(constant HcAuxArgs& a [[buffer(0)]], uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (a.mode == 0u) {
        constexpr uint PART_N4 = (HC_LR + HC_S) / 4u;
        const uint m = gid.z, col4 = gid.x * 33u + tid;
        if (m >= a.p0 || tid >= 33u || col4 >= PART_N4 || (col4 == 64u && a.p1 == 0u)) return;
        const device float4* p4 = reinterpret_cast<const device float4*>(a.src);
        const uint stride_m = (a.p2 != 0u) ? a.p2 : a.p0;
        const ulong s4 = ulong(stride_m) * PART_N4, off4 = ulong(m) * PART_N4 + col4;
        float4 t0 = float4(0.0f), t1 = float4(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 16u; k += 2u) { t0 += p4[ulong(k) * s4 + off4]; t1 += p4[ulong(k + 1u) * s4 + off4]; }
        const float4 v = (t0 + t1) * 0.25f;
        if (col4 < 64u) q4_st_bf16x4(a.dst0 + ulong(m) * HC_LR + (col4 << 2u), float4(v.x * q4_sigmoid_fast(v.x), v.y * q4_sigmoid_fast(v.y), v.z * q4_sigmoid_fast(v.z), v.w * q4_sigmoid_fast(v.w)));
        else            q4_st_bf16x4(a.dst1 + ulong(m) * HC_S, float4(2.0f * q4_sigmoid_fast(v.x), 2.0f * q4_sigmoid_fast(v.y), 2.0f * q4_sigmoid_fast(v.z), 2.0f * q4_sigmoid_fast(v.w)));
    } else if (a.mode == 1u) {
        #pragma clang fp contract(off)
        const uint idx = gid.x * 256u + tid, lr = (a.p1 != 0u) ? a.p1 : HC_LR;
        if (idx >= a.p0 * lr) return;
        const float inv_hc = (a.p2 == 0u || a.p2 == HC_S) ? 0.25f : (1.0f / float(a.p2));
        a.dst0[idx] = q4_silu_bf16(bfloat(float(reinterpret_cast<const device bfloat*>(a.src)[idx]) * inv_hc));
    } else {
        const uint row = gid.y, c0 = (gid.x * 256u + tid) * 8u;
        if (row >= a.p0 || c0 + 8u > a.p1) return;
        const device bfloat* sp = reinterpret_cast<const device bfloat*>(a.src);
        *reinterpret_cast<device uint4*>(a.dst0 + ulong(row) * a.p2 + ulong(a.p3 + c0)) = *reinterpret_cast<const device uint4*>(sp + ulong(row) * a.p1 + ulong(c0));
    }
}
