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
//     qwen4_hc_up_m16_q8           (M<=16 H=16 8-SG zero-swizzle RegW BK=256 1-pass, 8,448 B = 3 TGs/core = 768 thr/core, maxThr=1024)
//     qwen4_hc_prefill_tail_inject (R>16 prefill tail + Q8/raw inject + optional tap_dst)
//     qwen4_hc_aux                 (down_reduce TG=33 / prefill_silu_div4 / copy_tap_row)
// ============================================================================

constant constexpr uint HC_FLAG_ZERO_CENTERED = 1u, HC_FLAG_PRECISE_RSQRT = 2u;
constant constexpr uint HC_FLAG_INJ_RAW = 4u, HC_FLAG_WRITE_TAP = 16u;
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

static inline void hc_u4_to_eo_h4(uint4 raw, thread half4& he, thread half4& ho) {
    he = q4_clamp_h4(as_type<float4>(raw << 16u));
    ho = q4_clamp_h4(as_type<float4>(raw & 0xFFFF0000u));
}

static inline void hc_mma_q8c_eo_c1(uint4 w, const threadgroup half* Xs, uint ld, uint xoff, thread simdgroup_float8x8& acc) {
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint u = w[i];
        q4_mma_h2(as_type<half2>((u & 0x00FF00FFu) | 0x64006400u) - 1152.0h,         Xs + xoff + i * 16u,      ld, acc);
        q4_mma_h2(as_type<half2>(((u >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1152.0h, Xs + xoff + i * 16u + 8u, ld, acc);
    }
}

static inline void hc_mma_q8c_eo_c2(uint4 w, const threadgroup half* Xs, uint ld, uint xoff, thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1) {
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint u = w[i];
        q4_mma_h2_tm2(as_type<half2>((u & 0x00FF00FFu) | 0x64006400u) - 1152.0h,         Xs + xoff + i * 16u,      ld, a0, a1);
        q4_mma_h2_tm2(as_type<half2>(((u >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1152.0h, Xs + xoff + i * 16u + 8u, ld, a0, a1);
    }
}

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

static inline void hc_norm_finish(
    threadgroup bfloat* y_bf, threadgroup float* part, uint4 y_pk, float4 y0, float4 y1,
    const device bfloat* wp, device bfloat* xnp, uint rows, uint flags, uint t, uint sg, uint lane
) {
    *reinterpret_cast<threadgroup uint4*>(y_bf + (t << 3u)) = y_pk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < HC_NORM_PER; ++i) { const float yv = float(y_bf[t + i * 256u]); ss += yv * yv; }
    ss = simd_sum(ss); if (lane == 0u) part[sg] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = hc_inv_rms(((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])), rows, flags);
    float4 w0, w1; q4_ld_bf16x8(wp, w0, w1);
    if ((flags & HC_FLAG_ZERO_CENTERED) != 0u) { w0 += 1.0f; w1 += 1.0f; }
    q4_st_bf16x8(xnp, y0 * inv * w0, y1 * inv * w1);
}

kernel void qwen4_hc_norm(constant HcNormArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = g.z, s = g.y; if (row >= a.rows || s >= HC_S) return;
    alignas(16) threadgroup bfloat y_bf[HC_H]; threadgroup float part[8];
    const size_t base = size_t(row) * HC_K + size_t(s) * HC_H; const uint k8 = t << 3u;
    device bfloat* hp = a.h + base + k8;
    float4 y0, y1; uint4 y_pk;
    if (a.mode > 0u) {
        float4 b0, b1; q4_ld_bf16x8(a.branch + size_t(row) * HC_H + k8, b0, b1);
        hc_add_scaled8(hp, b0, b1, float(a.prev_inj[size_t(row) * HC_S + s]), y0, y1);
        y_pk = q4_pack_bf16x8(y0, y1);
    } else { y_pk = *reinterpret_cast<const device uint4*>(hp); q4_uint4_to_f32x2(y_pk, y0, y1); }
    hc_norm_finish(y_bf, part, y_pk, y0, y1, a.w + size_t(s) * HC_H + k8, a.xn + base + k8, a.rows, a.flags, t, sg, lane);
}

kernel void qwen4_hc_oxil_norm(constant HcOxilArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = g.z, spt = max(1u, a.mode_spt >> 8u), s_base = g.y * spt, s_end = min(HC_S, s_base + spt);
    if (row >= a.rows || s_base >= HC_S) return;
    alignas(16) threadgroup bfloat y_bf[HC_H]; threadgroup float part[8];
    const ulong k8 = ulong(t) << 3ul; float4 blo, bhi;
    q4_oxil_br8(a.d_part + ulong(row) * 8ul * HC_H, a.scores + ulong(row) * 8ul, a.shared_y, a.shgate, row, k8, a.ox_flags, blo, bhi);
    for (uint s = s_base; s < s_end; ++s) {
        const size_t base = size_t(row) * HC_K + size_t(s) * HC_H;
        float4 y0, y1; hc_add_scaled8(a.h + base + size_t(k8), blo, bhi, float(a.prev_inj[size_t(row) * HC_S + s]), y0, y1);
        hc_norm_finish(y_bf, part, q4_pack_bf16x8(y0, y1), y0, y1, a.w + size_t(s) * HC_H + size_t(k8), a.xn + base + size_t(k8), a.rows, a.flags, t, sg, lane);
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

static inline void hc_load_xs128_row(const device bfloat* x_ptr, uint row_idx, uint rows, uint x_perm, uint lane, threadgroup half* Xs, threadgroup float* xf_smem) {
    constexpr uint BK_PAD = 136u, ROW_F = BK_PAD / 2u;
    const uint xm32 = (row_idx < rows) ? 0xFFFFFFFFu : 0u;
    half4 he, ho; hc_u4_to_eo_h4((*reinterpret_cast<const device uint4*>(x_ptr)) & xm32, he, ho);
    threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(Xs + row_idx * BK_PAD + x_perm);
    xd2[0] = he.xy; xd2[4] = ho.xy; xd2[8] = he.zw; xd2[12] = ho.zw;
    const float4 s4 = float4(he) + float4(ho);
    float sv = (s4.x + s4.y) + (s4.z + s4.w);
    sv += simd_shuffle_xor(sv, ushort(1u)); sv += simd_shuffle_xor(sv, ushort(2u)); sv += simd_shuffle_xor(sv, ushort(4u));
    if ((lane & 7u) == 0u) xf_smem[row_idx * ROW_F + 64u + ((lane >> 3u) & 1u)] = sv;
}

static inline void hc_q8_accum_c1(uint4 w, ushort2 sb, const threadgroup half* Xs, const threadgroup float* xf_smem, uint bk_pad, uint k_off, uint sx_off, uint tok0, uint tok1, thread simdgroup_float8x8& acc) {
    const float2 sf = as_type<float2>(uint2(sb) << 16u);
    const float bi = fma(128.0f, sf.x, sf.y);
    simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    hc_mma_q8c_eo_c1(w, Xs, bk_pad, k_off, t0);
    const uint row_f = bk_pad >> 1u;
    acc.thread_elements()[0] += fma(sf.x, t0.thread_elements()[0], bi * xf_smem[tok0 * row_f + sx_off]);
    acc.thread_elements()[1] += fma(sf.x, t0.thread_elements()[1], bi * xf_smem[tok1 * row_f + sx_off]);
}

static inline void hc_q8_accum_c2(uint4 w, ushort2 sb, const threadgroup half* Xs, const threadgroup float* xf_smem, uint bk_pad, uint k_off, uint sx_off, uint tok0, uint tok1, thread simdgroup_float8x8& acc0, thread simdgroup_float8x8& acc1) {
    const uint row_f = bk_pad >> 1u;
    const float2 sf = as_type<float2>(uint2(sb) << 16u);
    const float bi = fma(128.0f, sf.x, sf.y);
    simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    hc_mma_q8c_eo_c2(w, Xs, bk_pad, k_off, t0, t1);
    acc0.thread_elements()[0] += fma(sf.x, t0.thread_elements()[0], bi * xf_smem[tok0 * row_f + sx_off]);
    acc0.thread_elements()[1] += fma(sf.x, t0.thread_elements()[1], bi * xf_smem[tok1 * row_f + sx_off]);
    acc1.thread_elements()[0] += fma(sf.x, t1.thread_elements()[0], bi * xf_smem[(8u + tok0) * row_f + sx_off]);
    acc1.thread_elements()[1] += fma(sf.x, t1.thread_elements()[1], bi * xf_smem[(8u + tok1) * row_f + sx_off]);
}

// Split-K (K_SPLIT=16) zero-shuffle centered-integer-Q8 BK=128 BK_PAD=136 (Y^T = W * X^T):
// 2,176 B (8 TGs/core, M<=8) / 4,352 B (7 TGs/core, M<=16), sx packed in free Xs row padding, maxThr=1024!
template <uint TILE_M>
static inline void hc_down_split16_impl(
    constant HcDownArgs& a, threadgroup half* Xs, uint tg_k, uint tg_n, uint sg, uint lane
) {
    constexpr uint N_DOWN_TGS = HC_LR / 32u, K_SLICE = HC_K / 16u, BK = 128u, K_ITERS = K_SLICE / BK, BK_PAD = 136u;
    constexpr uint NM = TILE_M / 8u, PART_N = HC_LR + HC_S;
    const uint rows = a.rows;
    if (tg_k >= 16u || tg_n >= N_DOWN_TGS + ((a.has_inject != 0u) ? 1u : 0u)) return;

    threadgroup float* xf_smem = reinterpret_cast<threadgroup float*>(Xs);
    const bool is_down = tg_n < N_DOWN_TGS;
    const uint col_base = is_down ? (tg_n * 32u) : 0u, valid_n = is_down ? 32u : HC_S, out_col = is_down ? (tg_n * 32u) : HC_LR;
    const uint tid = sg * 32u + lane, xr0 = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint x_perm = (xc & 64u) + (((xc & 15u) >> 1u) << 3u) + (((xc & 63u) >> 4u) << 1u);
    const device bfloat* x_slice = a.xn + ulong(tg_k) * K_SLICE + xc;

    const uint qid = lane >> 2u, sm = (qid & 4u) + ((lane >> 1u) & 3u), col = (qid & 2u) | (lane & 1u);
    const uint tok0 = col * 2u, tok1 = tok0 + 1u, wr = sg * 8u + sm;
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
        const uint4 c0 = W4[t * 8u], c1 = W4[t * 8u + 4u];
        const ushort2 sb0 = ushort2(Sp[t * 2u], Bp[t * 2u]) & wm;
        const ushort2 sb1 = ushort2(Sp[t * 2u + 1u], Bp[t * 2u + 1u]) & wm;
        const ulong kb = ulong(t) * BK;
        #pragma unroll
        for (uint mb = 0u; mb < NM; ++mb) {
            const uint xr = mb * 8u + xr0;
            hc_load_xs128_row(x_slice + ulong(min(xr, rows - 1u)) * HC_K + kb, xr, rows, x_perm, lane, Xs, xf_smem);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (NM == 1u) {
            hc_q8_accum_c1(c0, sb0, Xs, xf_smem, BK_PAD, 0u, 64u, tok0, tok1, acc[0]);
            hc_q8_accum_c1(c1, sb1, Xs, xf_smem, BK_PAD, 64u, 65u, tok0, tok1, acc[0]);
        } else {
            hc_q8_accum_c2(c0, sb0, Xs, xf_smem, BK_PAD, 0u, 64u, tok0, tok1, acc[0], acc[NM - 1u]);
            hc_q8_accum_c2(c1, sb1, Xs, xf_smem, BK_PAD, 64u, 65u, tok0, tok1, acc[0], acc[NM - 1u]);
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

template <uint H_TILE>
static inline void hc_up_store_mixed(const threadgroup float* oa, constant HcUpArgs& a, uint row_base, uint rows, uint h_base, uint sg_stride, uint tid) {
    if (tid >= rows * H_TILE) return;
    const uint m = tid / H_TILE, h = h_base + (tid & (H_TILE - 1u));
    const device bfloat* xnr = a.xn + ulong(row_base + m) * HC_K + h;
    const float g0 = q4_sigmoid_fast(oa[0u * sg_stride + tid]) * float(xnr[0u * HC_H]);
    const float g1 = q4_sigmoid_fast(oa[1u * sg_stride + tid]) * float(xnr[1u * HC_H]);
    const float g2 = q4_sigmoid_fast(oa[2u * sg_stride + tid]) * float(xnr[2u * HC_H]);
    const float g3 = q4_sigmoid_fast(oa[3u * sg_stride + tid]) * float(xnr[3u * HC_H]);
    const bfloat res_bf = bfloat(((g0 + g1) + (g2 + g3)) * 0.25f);
    a.mixed[ulong(row_base + m) * HC_H + h] = res_bf;
    if ((a.flags & HC_FLAG_WRITE_TAP) != 0u) a.tap_dst[ulong(row_base + m) * ulong(a.tap_stride) + ulong(a.tap_col_off + h)] = res_bf;
}

static inline void hc_load_act256_row(const device bfloat* act, uint row_base, uint rows, uint tid, uint lane, threadgroup half* Xs, threadgroup float* xf_smem) {
    constexpr uint BK_PAD = 264u, ROW_F = BK_PAD / 2u;
    const uint ar = tid >> 4u, ac0 = (tid & 15u) << 4u, gx = ac0 >> 6u, col_x = (ac0 & 63u) >> 4u;
    const uint am32 = (ar < rows) ? 0xFFFFFFFFu : 0u;
    const device uint4* A8 = reinterpret_cast<const device uint4*>(act + ulong(row_base + min(ar, rows - 1u)) * HC_LR + ac0);
    float sv = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        half4 he, ho; hc_u4_to_eo_h4(A8[j] & am32, he, ho);
        threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(Xs + ar * BK_PAD + gx * 64u + j * 32u + (col_x << 1u));
        xd2[0] = he.xy; xd2[4] = ho.xy; xd2[8] = he.zw; xd2[12] = ho.zw;
        const float4 s4 = float4(he) + float4(ho);
        sv += (s4.x + s4.y) + (s4.z + s4.w);
    }
    sv += simd_shuffle_xor(sv, ushort(1u)); sv += simd_shuffle_xor(sv, ushort(2u));
    if ((lane & 3u) == 0u) xf_smem[ar * ROW_F + 128u + gx] = sv;
}

// Zero-swizzle centered-integer-Q8 H=8 BK=256 (M<=8: 256 TGs, 0 inner barriers, 4-group W4 prefetch, 4,224 B -> 7 TGs/core, maxThr=1024!).
kernel void qwen4_hc_up_mma_q8(constant HcUpArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TILE_M = 8u, BK_PAD = 264u, SG_STRIDE = TILE_M * 8u;
    const uint row_base = g.z * 8u, tg = g.y + g.x;
    if (row_base >= a.rows || tg >= 256u) return;
    alignas(16) threadgroup half Xs[8u * BK_PAD]; // 4,224 B -> 7 TGs/core (maxThr=1024), 0 inner barriers!
    threadgroup float* xf_smem = reinterpret_cast<threadgroup float*>(Xs);
    const uint rows = min(TILE_M, a.rows - row_base), tid = sg * 32u + lane, h_base = tg * 8u;

    const uint qid = lane >> 2u, sm = (qid & 4u) + ((lane >> 1u) & 3u), col = (qid & 2u) | (lane & 1u);
    const uint tok0 = col * 2u, tok1 = tok0 + 1u;
    const uint n0 = sg * HC_H + h_base + sm;
    const device uint4* W4 = reinterpret_cast<const device uint4*>(a.up_w) + ulong(n0) * 16ul + ulong(col);
    const uint4 w0 = W4[0], w1 = W4[4u]; // issue g=0,1 cold DRAM reads BEFORE Xs load & barrier
    hc_load_act256_row(a.act, row_base, rows, tid, lane, Xs, xf_smem);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device ushort* Sp = reinterpret_cast<const device ushort*>(a.up_s + ulong(n0) * 4ul);
    const device ushort* Bp = reinterpret_cast<const device ushort*>(a.up_b + ulong(n0) * 4ul);
    const uint4 ws[4] = { w0, w1, W4[8u], W4[12u] };
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint gi = 0u; gi < 4u; ++gi)
        hc_q8_accum_c1(ws[gi], ushort2(Sp[gi], Bp[gi]), Xs, xf_smem, BK_PAD, gi * 64u, 128u + gi, tok0, tok1, acc0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* oa = reinterpret_cast<threadgroup float*>(Xs);
    simdgroup_store(acc0, oa + sg * SG_STRIDE, 8u, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hc_up_store_mixed<8u>(oa, a, row_base, rows, h_base, SG_STRIDE, tid);
}

// 1-pass BK=256 8-SG (256 thr, H=16, 128 TGs) 0-ULP centered-int-Q8 HC Up for M=9..16:
// 0 inner barriers, streaming W4 prefetch, 8,448 B -> 3 TGs/core x 256 = 768 thr/core, maxThr=1024!
kernel void qwen4_hc_up_m16_q8(constant HcUpArgs& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TILE_M = 16u, BK_PAD = 264u, SG_STRIDE = TILE_M * 16u;
    const uint row_base = g.z * 16u, tg = g.y + g.x;
    if (row_base >= a.rows || tg >= 128u) return;
    alignas(16) threadgroup half Xs[16u * BK_PAD];
    threadgroup float* xf_smem = reinterpret_cast<threadgroup float*>(Xs);
    const uint rows = min(TILE_M, a.rows - row_base), tid = sg * 32u + lane, h_base = tg * 16u;
    const uint stream = sg >> 1u, half_h = sg & 1u;

    const uint qid = lane >> 2u, sm = (qid & 4u) + ((lane >> 1u) & 3u), col = (qid & 2u) | (lane & 1u);
    const uint tok0 = col * 2u, tok1 = tok0 + 1u;
    const uint n0 = stream * HC_H + h_base + half_h * 8u + sm;
    const device uint4* W4 = reinterpret_cast<const device uint4*>(a.up_w) + ulong(n0) * 16ul + ulong(col);
    uint4 wcur = W4[0];
    hc_load_act256_row(a.act, row_base, rows, tid, lane, Xs, xf_smem);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device ushort* Sp = reinterpret_cast<const device ushort*>(a.up_s + ulong(n0) * 4ul);
    const device ushort* Bp = reinterpret_cast<const device ushort*>(a.up_b + ulong(n0) * 4ul);
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint gi = 0u; gi < 4u; ++gi) {
        const uint4 wn = (gi < 3u) ? W4[(gi + 1u) * 4u] : uint4(0u);
        hc_q8_accum_c2(wcur, ushort2(Sp[gi], Bp[gi]), Xs, xf_smem, BK_PAD, gi * 64u, 128u + gi, tok0, tok1, acc0, acc1);
        wcur = wn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* oa = reinterpret_cast<threadgroup float*>(Xs);
    simdgroup_store(acc0, oa + stream * SG_STRIDE + half_h * 8u,        16u, ulong2(0, 0), true);
    simdgroup_store(acc1, oa + stream * SG_STRIDE + 128u + half_h * 8u, 16u, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hc_up_store_mixed<16u>(oa, a, row_base, rows, h_base, SG_STRIDE, tid);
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
