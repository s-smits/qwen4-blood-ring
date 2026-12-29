// =============================================================================
// qlinear.metal — Apple7 (M1) Tuned Standalone Metal 4 Quantized Linear Kernels
// =============================================================================
// Affine formats (w = q * scale + bias): Q4 g64, Q6 g64, Q8 g64, Q8 g128.
// Decode (M=1..4) uses FP32 QMV; M=5..16 uses skinny 8x32 / 16x32 half8x8 QMM;
// M>16 uses 32x64 QMM with adaptive tail tiles.

#include "common.h"

// =============================================================================
// Bit-Exact 16-Weight Unpack, Dequant & Epilogue Helpers (ql_*)
// =============================================================================

template <uint BITS>
static inline constexpr uint ql_words_per_16() {
    return (16u * BITS) / 32u; // Q4 -> 2, Q6 -> 3, Q8 -> 4
}

template <uint GS>
static inline constexpr uint ql_gs_shift() {
    return (GS == 128u) ? 7u : 6u;
}

static inline void ql_unpack16_q8_h4_words(
    uint w0, uint w1, uint w2, uint w3,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
) {
    o0 = q4_q8_unpack4_h4(w0);
    o1 = q4_q8_unpack4_h4(w1);
    o2 = q4_q8_unpack4_h4(w2);
    o3 = q4_q8_unpack4_h4(w3);
}

template <uint BITS>
static inline void ql_unpack16_h4(
    const device uint32_t* w,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
) {
    if (BITS == 4u) {
        q4_q4_unpack16_swar(*reinterpret_cast<const device uint2*>(w), o0, o1, o2, o3);
    } else if (BITS == 6u) {
        q4_q6_unpack16_h4(w[0], w[1], w[2], o0, o1, o2, o3);
    } else {
        const uint4 v = *reinterpret_cast<const device uint4*>(w);
        ql_unpack16_q8_h4_words(v.x, v.y, v.z, v.w, o0, o1, o2, o3);
    }
}

template <uint BITS>
static inline void ql_dequant16_f4(
    const device uint32_t* w, float sc, float bi,
    thread float4& o0, thread float4& o1, thread float4& o2, thread float4& o3
) {
    half4 h0, h1, h2, h3;
    ql_unpack16_h4<BITS>(w, h0, h1, h2, h3);
    o0 = fma(float4(h0), sc, bi);
    o1 = fma(float4(h1), sc, bi);
    o2 = fma(float4(h2), sc, bi);
    o3 = fma(float4(h3), sc, bi);
}

template <uint BITS>
static inline void ql_load_w16_words(const device uint32_t* wp, thread uint32_t* dst);

template <>
inline void ql_load_w16_words<4u>(const device uint32_t* wp, thread uint32_t* dst) {
    const uint2 v = *reinterpret_cast<const device uint2*>(wp);
    dst[0] = v.x; dst[1] = v.y;
}

template <>
inline void ql_load_w16_words<6u>(const device uint32_t* wp, thread uint32_t* dst) {
    dst[0] = wp[0]; dst[1] = wp[1]; dst[2] = wp[2];
}

static inline void ql_load_w32_q4_words(const device uint32_t* wp, thread uint32_t* dst) {
    const uint4 v = *reinterpret_cast<const device uint4*>(wp);
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}

static inline void ql_load_w32_q6_words(const device uint32_t* wp, thread uint32_t* dst) {
    // 24 bytes (6 uint32s) at 8-byte aligned offset (K/16 * 3 = 384 words/row, wc in {0, 32} -> 0 or 6 words).
    const device uint2* wp2 = reinterpret_cast<const device uint2*>(wp);
    const uint2 a = wp2[0], b = wp2[1], c = wp2[2];
    dst[0] = a.x; dst[1] = a.y; dst[2] = b.x; dst[3] = b.y; dst[4] = c.x; dst[5] = c.y;
}

template <>
inline void ql_load_w16_words<8u>(const device uint32_t* wp, thread uint32_t* dst) {
    const uint4 v = *reinterpret_cast<const device uint4*>(wp);
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}

template <uint BITS>
static inline void ql_unpack_w16_words(
    const thread uint32_t* src,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
);

template <>
inline void ql_unpack_w16_words<4u>(
    const thread uint32_t* src,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
) {
    q4_q4_unpack16_swar(uint2(src[0], src[1]), o0, o1, o2, o3);
}

template <>
inline void ql_unpack_w16_words<6u>(
    const thread uint32_t* src,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
) {
    q4_q6_unpack16_h4(src[0], src[1], src[2], o0, o1, o2, o3);
}

template <>
inline void ql_unpack_w16_words<8u>(
    const thread uint32_t* src,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
) {
    ql_unpack16_q8_h4_words(src[0], src[1], src[2], src[3], o0, o1, o2, o3);
}

// Fast 3-op exact RNE float4->BF16->half4 rounding (avoids software bfloat4 library calls on Apple7).
static inline half4 ql_f4_rne_bf16_to_h4(float4 v) {
    uint4 u = as_type<uint4>(v);
    u = (u + 0x7FFFu + ((u >> 16u) & 1u)) & 0xFFFF0000u;
    return half4(as_type<float4>(u));
}

static inline void ql_swizzle_tiles(uint2 tgid, uint grid_n, uint grid_m, thread uint& n_tile, thread uint& m_tile) {
    constexpr uint SW = 4u;
    const uint lin = tgid.y * grid_n + tgid.x;
    const uint grp = lin / (SW * grid_n);
    const uint rem = lin - grp * (SW * grid_n);
    const uint sw_m = min(SW, grid_m - grp * SW);
    m_tile = grp * SW + (rem % sw_m);
    n_tile = rem / sw_m;
}

static inline void ql_store_elem(device bfloat* dst, float v, uint flags) {
    if ((flags & 1u) != 0u) v += float(*dst);
    *dst = bfloat(v);
}

static inline void ql_store_vec4(device bfloat* dst, float4 v, uint flags, bool aligned4) {
    if ((flags & 1u) != 0u) {
        v += aligned4 ? float4(*reinterpret_cast<const device bfloat4*>(dst))
                      : float4(float(dst[0]), float(dst[1]), float(dst[2]), float(dst[3]));
    }
    if (aligned4) {
        *reinterpret_cast<device bfloat4*>(dst) = bfloat4(v);
    } else {
        dst[0] = bfloat(v.x); dst[1] = bfloat(v.y); dst[2] = bfloat(v.z); dst[3] = bfloat(v.w);
    }
}

static inline void ql_argmax_update(float v, int idx, thread float& best_v, thread int& best_i) {
    if ((as_type<uint>(v) & 0x7fffffffu) <= 0x7f800000u &&
        (best_i < 0 || v > best_v || (v == best_v && idx < best_i))) {
        best_v = v;
        best_i = idx;
    }
}

// Shared 4-way projection input/output selectors for QMV and zero-spill QMM fused4 kernels.
static inline bool ql_select_fused4_in(
    uint unit_idx, uint unit_size,
    constant QLinearFused4Params& p,
    const device uint32_t* w0, const device bfloat* s0, const device bfloat* b0,
    const device uint32_t* w1, const device bfloat* s1, const device bfloat* b1,
    const device uint32_t* w2, const device bfloat* s2, const device bfloat* b2,
    const device uint32_t* w3, const device bfloat* s3, const device bfloat* b3,
    thread const device uint32_t*& w_sel, thread const device bfloat*& s_sel, thread const device bfloat*& b_sel,
    thread uint& local_off, thread uint& proj_N
) {
    const uint skip = (p.flags >> 12u) & 0xFu;
    const uint c0 = ((skip & 1u) != 0u) ? 0u : ((p.N0 + unit_size - 1u) / unit_size);
    const uint c1 = ((skip & 2u) != 0u) ? 0u : ((p.N1 + unit_size - 1u) / unit_size);
    const uint c2 = ((skip & 4u) != 0u) ? 0u : ((p.N2 + unit_size - 1u) / unit_size);
    const uint c3 = ((skip & 8u) != 0u) ? 0u : ((p.N3 + unit_size - 1u) / unit_size);
    if (unit_idx < c0) {
        w_sel = w0; s_sel = s0; b_sel = b0;
        local_off = unit_idx * unit_size;
        proj_N = p.N0;
    } else if (unit_idx < c0 + c1) {
        w_sel = w1; s_sel = s1; b_sel = b1;
        local_off = (unit_idx - c0) * unit_size;
        proj_N = p.N1;
    } else if (unit_idx < c0 + c1 + c2) {
        w_sel = w2; s_sel = s2; b_sel = b2;
        local_off = (unit_idx - c0 - c1) * unit_size;
        proj_N = p.N2;
    } else if (unit_idx < c0 + c1 + c2 + c3) {
        w_sel = w3; s_sel = s3; b_sel = b3;
        local_off = (unit_idx - c0 - c1 - c2) * unit_size;
        proj_N = p.N3;
    } else {
        return false;
    }
    return true;
}

static inline void ql_select_fused4_out(
    uint unit_idx, uint unit_size,
    constant QLinearFused4Params& p,
    device bfloat* y0, device bfloat* y1, device bfloat* y2, device bfloat* y3,
    thread device bfloat*& y_base, thread uint& local_off, thread uint& proj_N,
    thread uint& out_stride, thread uint& out_col_off
) {
    const uint skip = (p.flags >> 12u) & 0xFu;
    const uint c0 = ((skip & 1u) != 0u) ? 0u : ((p.N0 + unit_size - 1u) / unit_size);
    const uint c1 = ((skip & 2u) != 0u) ? 0u : ((p.N1 + unit_size - 1u) / unit_size);
    const uint c2 = ((skip & 4u) != 0u) ? 0u : ((p.N2 + unit_size - 1u) / unit_size);
    device bfloat* y_sel;
    uint global_off;
    if (unit_idx < c0) {
        y_sel = y0; local_off = unit_idx * unit_size; proj_N = p.N0; global_off = 0u;
    } else if (unit_idx < c0 + c1) {
        y_sel = y1; local_off = (unit_idx - c0) * unit_size; proj_N = p.N1; global_off = p.N0;
    } else if (unit_idx < c0 + c1 + c2) {
        y_sel = y2; local_off = (unit_idx - c0 - c1) * unit_size; proj_N = p.N2; global_off = p.N0 + p.N1;
    } else {
        y_sel = y3; local_off = (unit_idx - c0 - c1 - c2) * unit_size; proj_N = p.N3; global_off = p.N0 + p.N1 + p.N2;
    }
    const bool split_out = (p.flags & 1u) != 0u;
    const uint n_total = (p.n_total != 0u) ? p.n_total : (p.N0 + p.N1 + p.N2 + p.N3);
    y_base = split_out ? y_sel : y0;
    out_stride = split_out ? proj_N : n_total;
    out_col_off = split_out ? 0u : global_off;
}

static inline bool ql_select_fused4(
    uint unit_idx, uint unit_size,
    constant QLinearFused4Params& p,
    const device uint32_t* w0, const device bfloat* s0, const device bfloat* b0, device bfloat* y0,
    const device uint32_t* w1, const device bfloat* s1, const device bfloat* b1, device bfloat* y1,
    const device uint32_t* w2, const device bfloat* s2, const device bfloat* b2, device bfloat* y2,
    const device uint32_t* w3, const device bfloat* s3, const device bfloat* b3, device bfloat* y3,
    thread const device uint32_t*& w_sel, thread const device bfloat*& s_sel, thread const device bfloat*& b_sel,
    thread device bfloat*& y_base, thread uint& local_off, thread uint& proj_N,
    thread uint& out_stride, thread uint& out_col_off
) {
    if (!ql_select_fused4_in(unit_idx, unit_size, p, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3,
                             w_sel, s_sel, b_sel, local_off, proj_N)) return false;
    ql_select_fused4_out(unit_idx, unit_size, p, y0, y1, y2, y3, y_base, local_off, proj_N, out_stride, out_col_off);
    return true;
}

// =============================================================================
// SECTION 1: Decode / Verify Multi-Row QMV (Apple7 M1 d2 — 0 B SRAM, ~46 regs)
// =============================================================================

template <uint BITS, uint GS, uint ROWS>
static inline void ql_accum_pair(
    const device bfloat* x, const device uint* w0_base,
    const device bfloat* s0_base, const device bfloat* b0_base,
    uint M_rem, uint K, ulong Kw_c, ulong Kg_c,
    uint simd_lid, thread float* a, thread float* c
) {
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    const uint lk = simd_lid << 4;

    for (uint k = 0u; k < K; k += 512u) {
        if (k + lk >= K) break;
        const uint g = (k + lk) >> GS_SH;
        const ulong kw = ulong(k >> 4) * ulong(WORDS);
        uint32_t wa_raw[WORDS], wc_raw[WORDS];
        ql_load_w16_words<BITS>(w0_base + kw,        wa_raw);
        ql_load_w16_words<BITS>(w0_base + Kw_c + kw, wc_raw);
        const float sa = float(s0_base[g]), ba = float(b0_base[g]);
        const float sc = float(s0_base[Kg_c + g]), bc = float(b0_base[Kg_c + g]);
        half4 wa0, wa1, wa2, wa3, wc0, wc1, wc2, wc3;
        ql_unpack_w16_words<BITS>(wa_raw, wa0, wa1, wa2, wa3);
        ql_unpack_w16_words<BITS>(wc_raw, wc0, wc1, wc2, wc3);

        const device bfloat* xk = x + k + lk;
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            if (r && r >= M_rem) continue;
            float4 x0, x1, x2, x3;
            const device bfloat* xr = xk + ulong(r) * ulong(K);
            q4_ld_bf16x8(xr,      x0, x1);
            q4_ld_bf16x8(xr + 8u, x2, x3);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float sx = (xs.x + xs.y) + (xs.z + xs.w);
            const float da = dot(x0, float4(wa0)) + dot(x1, float4(wa1)) + dot(x2, float4(wa2)) + dot(x3, float4(wa3));
            const float dc = dot(x0, float4(wc0)) + dot(x1, float4(wc1)) + dot(x2, float4(wc2)) + dot(x3, float4(wc3));
            a[r] = fma(sa, da, fma(ba, sx, a[r]));
            c[r] = fma(sc, dc, fma(bc, sx, c[r]));
        }
    }
}

template <uint BITS, uint GS, uint ROWS>
static inline void ql_qmv_d2_pair(
    const device bfloat* x, const device uint* w0_base,
    const device bfloat* s0_base, const device bfloat* b0_base,
    device bfloat* y_base, uint M_rem, uint K, ulong Kw_c, ulong Kg_c,
    uint out_stride, uint out_col_off, uint out_row, bool has_c,
    uint epilogue_flags, uint simd_lid
) {
    float a[ROWS] = {}, c[ROWS] = {};
    ql_accum_pair<BITS, GS, ROWS>(x, w0_base, s0_base, b0_base, M_rem, K, Kw_c, Kg_c, simd_lid, a, c);
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        if (r && r >= M_rem) continue;
        const ulong col = ulong(out_col_off + out_row) + ulong(r) * out_stride;
        const float ax = simd_sum(a[r]), cx = simd_sum(c[r]);
        if (simd_lid == 0u) {
            ql_store_elem(y_base + col, ax, epilogue_flags);
            if (has_c) ql_store_elem(y_base + col + 1ul, cx, epilogue_flags);
        }
    }
}

template <uint BITS, uint GS, uint ROWS>
static inline void ql_full4(
    const device bfloat* x, const device uint* w,
    const device bfloat* scales, const device bfloat* biases,
    device bfloat* y, uint K, ulong Kw, ulong Kg, uint stride,
    uint out_col, uint out_row, uint flags, uint lane
) {
    #pragma unroll
    for (uint r = 0u; r < 4u; r += 2u) {
        const ulong row = ulong(out_row + r);
        ql_qmv_d2_pair<BITS, GS, ROWS>(
            x, w + row * Kw + lane * ql_words_per_16<BITS>(),
            scales + row * Kg, biases + row * Kg,
            y, ROWS, K, Kw, Kg, stride, out_col, out_row + r, true, flags, lane);
    }
}

template <uint BITS, uint GS>
static inline void ql_qmv_dispatch(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases, device bfloat* y_base,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint out_stride, uint out_col_off, uint out_row, uint epilogue_flags, uint simd_lid
) {
    if (M == 0u || out_row >= N) return;

    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : (ulong(K >> 4) * ulong(WORDS));
    const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);
    const uint valid_r = min(4u, N - out_row);

    if (BITS == 8u && M <= 4u && (M == 1u || (epilogue_flags & Q4_INDEPENDENT_ROWS)) &&
        (K & 255u) == 0u && valid_r == 4u) {
        float4 out[4] = {};
        q4_q8_decode4<GS_SH>(x, w, scales, biases, K, Kw, Kg, out_row, simd_lid, M, out);
        if (simd_lid == 0u) {
            #pragma unroll
            for (uint t = 0u; t < 4u; ++t) {
                if (t >= M) continue;
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r)
                    ql_store_elem(y_base + t * out_stride + out_col_off + out_row + r, out[t][r], epilogue_flags);
            }
        }
        return;
    }

    if ((BITS == 8u || BITS == 6u || BITS == 4u) && M >= 2u && M <= 4u && valid_r == 4u) {
        if (BITS == 8u && M == 2u && GS == 64u && K == 2048u && Kw == 512ul && Kg == 32ul)
            ql_full4<8u, 64u, 2u>(x, w, scales, biases, y_base, 2048u, 512ul, 32ul, out_stride, out_col_off, out_row, epilogue_flags, simd_lid);
        else if (M == 2u)
            ql_full4<BITS, GS, 2u>(x, w, scales, biases, y_base, K, Kw, Kg, out_stride, out_col_off, out_row, epilogue_flags, simd_lid);
        else if (M == 3u)
            ql_full4<BITS, GS, 3u>(x, w, scales, biases, y_base, K, Kw, Kg, out_stride, out_col_off, out_row, epilogue_flags, simd_lid);
        else
            ql_full4<BITS, GS, 4u>(x, w, scales, biases, y_base, K, Kw, Kg, out_stride, out_col_off, out_row, epilogue_flags, simd_lid);
        return;
    }

    if (M == 1u) {
        for (uint rb = 0u; rb < valid_r; rb += 2u) {
            const bool has_c = (rb + 1u) < valid_r;
            const ulong r_base = ulong(out_row + rb);
            ql_qmv_d2_pair<BITS, GS, 1u>(
                x, w + r_base * Kw + ulong(simd_lid) * ulong(WORDS),
                scales + r_base * Kg, biases + r_base * Kg,
                y_base, 1u, K, has_c ? Kw : 0ul, has_c ? Kg : 0ul,
                out_stride, out_col_off, out_row + rb, has_c, epilogue_flags, simd_lid);
        }
        return;
    }

    for (uint m0 = 0u; m0 < M; m0 += 4u) {
        const uint m_rem = min(4u, M - m0);
        const device bfloat* xm = x + ulong(m0) * ulong(K);
        device bfloat* ym = y_base + ulong(m0) * ulong(out_stride);
        for (uint rb = 0u; rb < valid_r; rb += 2u) {
            const bool has_c = (rb + 1u) < valid_r;
            const ulong r_base = ulong(out_row + rb);
            ql_qmv_d2_pair<BITS, GS, 4u>(
                xm, w + r_base * Kw + ulong(simd_lid) * ulong(WORDS),
                scales + r_base * Kg, biases + r_base * Kg,
                ym, m_rem, K, has_c ? Kw : 0ul, has_c ? Kg : 0ul,
                out_stride, out_col_off, out_row + rb, has_c, epilogue_flags, simd_lid);
        }
    }
}

template <uint BITS, uint GS>
kernel void ql_qmv(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]], constant QLinearParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    const uint out_row = tgid.x * 8u + simd_gid * 4u;
    if (BITS == 6u && GS == 64u && (p.M == 3u || p.M == 4u) && p.K == 2048u && p.N == 248320u &&
        p.w_stride == 384u && p.g_stride == 32u && p.flags == 0u) {
        if (p.M == 3u)
            ql_full4<6u, 64u, 3u>(x, w, scales, biases, y, 2048u, 384ul, 32ul, 248320u, 0u, out_row, 0u, simd_lid);
        else
            ql_full4<6u, 64u, 4u>(x, w, scales, biases, y, 2048u, 384ul, 32ul, 248320u, 0u, out_row, 0u, simd_lid);
        return;
    }
    ql_qmv_dispatch<BITS, GS>(
        x, w, scales, biases, y, p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u, out_row, p.flags, simd_lid);
}

#define QL_QMV(NAME, BITS, GS) \
    template [[host_name(#NAME)]] kernel void ql_qmv<BITS, GS>( \
        const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*, \
        device bfloat*, constant QLinearParams&, uint3, uint, uint);
QL_QMV(qwen4_qmv_q4_g64, 4u, 64u)
QL_QMV(qwen4_qmv_q6_g64, 6u, 64u)
QL_QMV(qwen4_qmv_q8_g64, 8u, 64u)
QL_QMV(qwen4_qmv_q8_g128, 8u, 128u)
#undef QL_QMV

// Reuse Q6 row-pair for single and multi-row greedy decode (M = 1..3).
// M=1,2: TG=(32,2,1); M=3: TG=(32,4,1) (1 pair/SG eliminates best[M]/id[M] spills).
template <uint M>
kernel void ql_greedy(
    const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* values [[buffer(4)]], device int* ids [[buffer(5)]],
    constant QLinearParams& p [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint NSG = (M >= 3u) ? 4u : 2u;
    constexpr uint RPS = 8u / NSG;
    threadgroup float vs[M][NSG];
    threadgroup int is[M][NSG];

    float best[M];
    int id[M];
    #pragma unroll
    for (uint r = 0u; r < M; ++r) { best[r] = -INFINITY; id[r] = -1; }

    const uint first = group.x * 8u + sg * RPS;
    for (uint row = first; row < min(first + RPS, p.N); row += 2u) {
        float a[M] = {}, c[M] = {};
        const bool pair = row + 1u < p.N;
        const ulong g = ulong(row) * p.g_stride;
        ql_accum_pair<6u, 64u, M>(
            x, w + ulong(row) * p.w_stride + lane * 3u, scales + g, biases + g,
            M, p.K, pair ? p.w_stride : 0u, pair ? p.g_stride : 0u, lane, a, c);
        #pragma unroll
        for (uint r = 0u; r < M; ++r) {
            const float av = float(bfloat(simd_sum(a[r])));
            const float cv = float(bfloat(simd_sum(c[r])));
            if (lane == 0u) {
                ql_argmax_update(av, int(row), best[r], id[r]);
                if (pair) ql_argmax_update(cv, int(row + 1u), best[r], id[r]);
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < M; ++r) { vs[r][sg] = best[r]; is[r][sg] = id[r]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float bv = -INFINITY;
        int bi = -1;
        #pragma unroll
        for (uint s = 0u; s < NSG; ++s) {
            if (is[lane][s] >= 0 && (bi < 0 || vs[lane][s] > bv)) {
                bv = vs[lane][s];
                bi = is[lane][s];
            }
        }
        const uint index = lane * ((p.N + 7u) / 8u) + group.x;
        values[index] = bv;
        ids[index] = bi;
    }
}

#define QL_GREEDY(NAME, M) \
    template [[host_name(#NAME)]] kernel void ql_greedy<M>( \
        const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, \
        device float*, device int*, constant QLinearParams&, uint3, uint, uint);
QL_GREEDY(qwen4_q6_greedy, 1)
QL_GREEDY(qwen4_q6_greedy_pair, 2)
QL_GREEDY(qwen4_q6_greedy_3, 3)
#undef QL_GREEDY

// =============================================================================
// SECTION 2: Zero-Copy Fused 4-Output Q8/Q6 g64 Projection (Decode/Verify QMV)
// =============================================================================

template <uint BITS>
kernel void ql_qmv_fused4(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w0 [[buffer(1)]], const device bfloat* s0 [[buffer(2)]], const device bfloat* b0 [[buffer(3)]],
    const device uint32_t* w1 [[buffer(4)]], const device bfloat* s1 [[buffer(5)]], const device bfloat* b1 [[buffer(6)]],
    const device uint32_t* w2 [[buffer(7)]], const device bfloat* s2 [[buffer(8)]], const device bfloat* b2 [[buffer(9)]],
    const device uint32_t* w3 [[buffer(10)]], const device bfloat* s3 [[buffer(11)]], const device bfloat* b3 [[buffer(12)]],
    device bfloat* y0 [[buffer(13)]], device bfloat* y1 [[buffer(14)]], device bfloat* y2 [[buffer(15)]], device bfloat* y3 [[buffer(16)]],
    constant QLinearFused4Params& p [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    const device uint32_t* w_sel;
    const device bfloat *s_sel, *b_sel;
    device bfloat* y_base;
    uint local_row, proj_N, out_stride, out_col_off;
    if (!ql_select_fused4(tgid.x * 2u + simd_gid, 4u, p, w0, s0, b0, y0, w1, s1, b1, y1,
                          w2, s2, b2, y2, w3, s3, b3, y3,
                          w_sel, s_sel, b_sel, y_base, local_row, proj_N, out_stride, out_col_off)) return;

    ql_qmv_dispatch<BITS, 64u>(
        x, w_sel, s_sel, b_sel, y_base, p.M, p.K, proj_N, p.w_stride, p.g_stride,
        out_stride, out_col_off, local_row, p.flags & Q4_INDEPENDENT_ROWS, simd_lid);
}

#define QL_QMV_FUSED4(NAME, BITS) \
    template [[host_name(#NAME)]] kernel void ql_qmv_fused4<BITS>( \
        const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        device bfloat*, device bfloat*, device bfloat*, device bfloat*, \
        constant QLinearFused4Params&, uint3, uint, uint);
QL_QMV_FUSED4(qwen4_qmv_fused4_q8_g64, 8u)
QL_QMV_FUSED4(qwen4_qmv_fused4_q6_g64, 6u)
#undef QL_QMV_FUSED4

// =============================================================================
// SECTION 3: Four simdgroups per QMM tile, BK = 64 / 128
// =============================================================================

template <uint BM, uint BN>
static inline void ql_qmm_store_rows(
    threadgroup float* smem, device bfloat* y_base,
    uint M, uint N, uint out_stride, uint out_col_off,
    uint y_row, uint y_col, uint epilogue_flags, uint tid
) {
    constexpr uint STAGE_LD = BN + 4u;
    if (BM == 8u && BN == 32u && epilogue_flags == 0u && y_row + 8u <= M && y_col + 32u <= N &&
        ((out_stride | out_col_off) & 3u) == 0u) {
        const uint r = tid >> 3u, c = (tid & 7u) << 2u;
        if (r < 8u) {
            *reinterpret_cast<device bfloat4*>(y_base + ulong(y_row + r) * out_stride + out_col_off + y_col + c) =
                bfloat4(*reinterpret_cast<const threadgroup float4*>(smem + r * STAGE_LD + c));
        }
        return;
    }
    constexpr uint ROWS_PER_PASS = 128u / (BN / 4u);
    const uint c = (tid % (BN / 4u)) * 4u;
    const uint gn = y_col + c;
    if (gn >= N) return;
    const bool aligned4 = ((out_stride | out_col_off) & 3u) == 0u;
    for (uint r = tid / (BN / 4u); r < BM && y_row + r < M; r += ROWS_PER_PASS) {
        const threadgroup float* sp = smem + r * STAGE_LD + c;
        device bfloat* yp = y_base + ulong(y_row + r) * out_stride + out_col_off + gn;
        if (gn + 4u <= N) {
            ql_store_vec4(yp, *reinterpret_cast<const threadgroup float4*>(sp), epilogue_flags, aligned4);
        } else {
            for (uint j = 0u; j < N - gn; ++j) ql_store_elem(yp + j, sp[j], epilogue_flags);
        }
    }
}

template <uint GS>
static inline uint ql_partition_width(uint M, uint N, uint K) {
    if (M <= 16u) return K;
    const uint tiles = ((M + 31u) / 32u) * ((N + 31u) / 32u);
    const uint groups = K / GS;
    uint parts = max(1u, min(groups, 512u / tiles));
    while (groups % parts != 0u) --parts;
    return K / parts;
}

// Rare FP32 fallback when |x| > 65504, |w| > 65504, or K is not BK-aligned (BM <= 16, BN = 32).
template <uint BITS, uint GS, uint BM, uint BN, bool MSB4_Q6 = false>
static __attribute__((noinline)) void ql_qmm_fallback_fp32(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    uint M, uint K, uint N, ulong Kw, ulong Kg,
    uint y_row, uint y_col, uint tid, threadgroup float* smem,
    uint ovf_band_mask = 0xFFFFFFFFu
) {
    constexpr uint STAGE_LD = BN + 4u;
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint r = idx / BN, c = idx % BN;
        if (((ovf_band_mask >> (r >> 3u)) & 1u) == 0u) continue;
        const uint gm = y_row + r, gn = y_col + c;
        float sum = 0.0f;
        if (gm < M && gn < N) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + ulong(gm) * K);
            const device uint32_t* wp = w + ulong(gn) * Kw;
            const device bfloat* sp = scales + ulong(gn) * Kg;
            const device bfloat* bp = biases + ulong(gn) * Kg;
            for (uint k = 0u; k < K; k += 16u) {
                const uint g = k >> GS_SH;
                const float sc_raw = float(sp[g]), bi_raw = float(bp[g]);
                const float sc = MSB4_Q6 ? (sc_raw * 4.0f) : sc_raw;
                const float bi = MSB4_Q6 ? fma(1.5f, sc_raw, bi_raw) : bi_raw;
                float4 w0, w1, w2, w3;
                ql_dequant16_f4<BITS>(wp + ulong(k >> 4) * WORDS, sc, bi, w0, w1, w2, w3);
                const uint k4 = k >> 2u;
                sum += dot(float4(xp[k4 + 0u]), float4(bfloat4(w0)))
                     + dot(float4(xp[k4 + 1u]), float4(bfloat4(w1)))
                     + dot(float4(xp[k4 + 2u]), float4(bfloat4(w2)))
                     + dot(float4(xp[k4 + 3u]), float4(bfloat4(w3)));
            }
        }
        smem[r * STAGE_LD + c] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint BITS, uint BM, uint BN, uint GS = 64u>
static inline constexpr uint ql_half_bk() {
    // Direct register-W tiles (BM <= 16):
    //   - skinny8 Q8 (BN=32, g64 & g128): BK=256 (4,224 B = 7 TGs/core, half K-loop barriers, 2-uint4 in flight)
    //   - skinny8 Q4/Q6 & BM=8 BN=64 & skinny16 Q8_g128: BK=128 (2,176-4,352 B = 7-8 TGs/core)
    //   - skinny16 Q8_g64 & BM=32: BK=64 (2,304 B = 8 TGs/core for skinny16 Q8_g64)
    return (BM == 8u && BITS == 8u && BN == 32u) ? 256u
        : (BM == 8u || (BM == 16u && BITS == 8u && BN == 32u && GS == 128u)) ? 128u
        : 64u;
}

template <uint BITS, uint BM, uint BN, uint GS = 64u>
static inline constexpr uint ql_half_smem_floats() {
    if (BM <= 16u) {
        constexpr uint XS_FLOATS = (BM * (ql_half_bk<BITS, BM, BN, GS>() + 8u)) / 2u;
        constexpr uint OUT_FLOATS = BM * (BN + 4u) + 4u;
        return (XS_FLOATS > OUT_FLOATS) ? XS_FLOATS : OUT_FLOATS;
    }
    return (BM + BN) * ((ql_half_bk<BITS, BM, BN, GS>() + 8u) / 2u);
}

static inline void ql_mma_h2_tm(
    half2 w_h2, const threadgroup half* x_ptr, uint x_ld,
    thread simdgroup_float8x8& acc0
) {
    simdgroup_half8x8 wf, xf;
    wf.thread_elements()[0] = w_h2.x;
    wf.thread_elements()[1] = w_h2.y;
    simdgroup_load(xf, x_ptr, x_ld, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
}

static inline void ql_mma_h2_tm2(
    half2 w_h2, const threadgroup half* x_ptr, uint x_ld,
    thread simdgroup_float8x8& acc0, thread simdgroup_float8x8& acc1
) {
    simdgroup_half8x8 wf, x0, x1;
    wf.thread_elements()[0] = w_h2.x;
    wf.thread_elements()[1] = w_h2.y;
    simdgroup_load(x0, x_ptr,            x_ld, ulong2(0, 0), true);
    simdgroup_load(x1, x_ptr + 8u * x_ld, x_ld, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(acc0, wf, x0, acc0);
    simdgroup_multiply_accumulate(acc1, wf, x1, acc1);
}

static inline void ql_mma_q8c_u4_tm(
    uint4 w, const threadgroup half* Xs, uint ld, uint xoff, thread simdgroup_float8x8& acc
) {
    half4 h0 = q4_q8_unpack4_centered_h4(w.x), h1 = q4_q8_unpack4_centered_h4(w.y);
    ql_mma_h2_tm(h0.xy, Xs + xoff + 0u,  ld, acc); ql_mma_h2_tm(h0.zw, Xs + xoff + 8u,  ld, acc);
    ql_mma_h2_tm(h1.xy, Xs + xoff + 16u, ld, acc); ql_mma_h2_tm(h1.zw, Xs + xoff + 24u, ld, acc);
    h0 = q4_q8_unpack4_centered_h4(w.z); h1 = q4_q8_unpack4_centered_h4(w.w);
    ql_mma_h2_tm(h0.xy, Xs + xoff + 32u, ld, acc); ql_mma_h2_tm(h0.zw, Xs + xoff + 40u, ld, acc);
    ql_mma_h2_tm(h1.xy, Xs + xoff + 48u, ld, acc); ql_mma_h2_tm(h1.zw, Xs + xoff + 56u, ld, acc);
}

static inline void ql_mma_q8c_u4_tm2(
    uint4 w, const threadgroup half* Xs, uint ld, uint xoff,
    thread simdgroup_float8x8& acc0, thread simdgroup_float8x8& acc1
) {
    half4 h0 = q4_q8_unpack4_centered_h4(w.x), h1 = q4_q8_unpack4_centered_h4(w.y);
    ql_mma_h2_tm2(h0.xy, Xs + xoff + 0u,  ld, acc0, acc1); ql_mma_h2_tm2(h0.zw, Xs + xoff + 8u,  ld, acc0, acc1);
    ql_mma_h2_tm2(h1.xy, Xs + xoff + 16u, ld, acc0, acc1); ql_mma_h2_tm2(h1.zw, Xs + xoff + 24u, ld, acc0, acc1);
    h0 = q4_q8_unpack4_centered_h4(w.z); h1 = q4_q8_unpack4_centered_h4(w.w);
    ql_mma_h2_tm2(h0.xy, Xs + xoff + 32u, ld, acc0, acc1); ql_mma_h2_tm2(h0.zw, Xs + xoff + 40u, ld, acc0, acc1);
    ql_mma_h2_tm2(h1.xy, Xs + xoff + 48u, ld, acc0, acc1); ql_mma_h2_tm2(h1.zw, Xs + xoff + 56u, ld, acc0, acc1);
}

template <uint BITS, uint BK>
static inline void ql_regw_load_slice(
    const device uint32_t* wp_row, uint k_cur, thread uint32_t* dst
) {
    constexpr uint WORDS = ql_words_per_16<BITS>();
    const device uint32_t* wp_k = wp_row + ulong(k_cur >> 4u) * WORDS;
    if (BK == 128u && BITS == 4u) {
        ql_load_w32_q4_words(wp_k, dst);
    } else if (BK == 128u && BITS == 6u) {
        ql_load_w32_q6_words(wp_k, dst);
    } else {
        ql_load_w16_words<BITS>(wp_k, dst);
    }
}

// Direct-to-Apple7 zero-shuffle register-W tile (BM <= 16, BN in {32, 64}):
// Computes Y^T = W * X^T by K-quarter-permuting Xs once per tile so each lane's contiguous
// weight slice maps straight into simdgroup_half8x8::thread_elements() with 0 Ws TG SRAM,
// 0 simd_shuffle_xor, FP32 dequant FMA (preserves tiny scales < 2^-14 and |w| > 65504 rescue),
// and 2,176-4,368 B TG SRAM (7-8 TGs/core = 87.5-100% Apple7 occupancy, maxThr = 1024).
template <uint BITS, uint GS, uint BM, uint BN, bool MSB4_Q6 = false>
static inline uint ql_qmm_regw_tile(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint y_row, uint y_col, uint tile_idx, uint sg, uint lane, threadgroup float* smem
) {
    constexpr uint BK = ql_half_bk<BITS, BM, BN>();
    constexpr uint BK_PAD = BK + 8u;
    constexpr uint STAGE_LD = BN + 4u;
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    constexpr uint TM = BM / 8u;
    constexpr uint TN = BN / 32u;
    const uint sg_n = sg * (TN * 8u);

    threadgroup half* Xs = reinterpret_cast<threadgroup half*>(smem);
    const uint tid = sg * 32u + lane;
    const uint xr = (BM == 8u) ? (tid >> 4u) : (tid >> 3u);
    const uint xc = (BM == 8u) ? ((tid & 15u) << 3u) : ((tid & 7u) << 3u);
    const uint gm = y_row + xr;
    const uint xm32 = (gm < M) ? 0xFFFFFFFFu : 0u;
    const uint gm_s = min(gm, M - 1u);

    // Permute K quarters (BK/4 elements/lane) so lane col=(qid&2)|(lane&1) consumes its own
    // contiguous weights at (sm, sn..sn+1) with zero shuffles.
    const uint x_dst_off = (BK == 128u)
        ? (xr * BK_PAD + (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u))
        : (xr * BK_PAD + (((xc & 15u) >> 1u) << 3u) + ((xc >> 4u) << 1u));
    threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(Xs + x_dst_off);

    const uint qid = lane >> 2u;
    const uint sm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint col = (qid & 2u) | (lane & 1u);
    const uint b3  = (lane >> 3u) & 1u;

    const uint gn0 = y_col + sg_n + sm;
    const uint gn1 = gn0 + 8u;
    const ushort wm0 = (gn0 < N) ? ushort(0xFFFFu) : ushort(0u);
    const ushort wm1 = (gn1 < N) ? ushort(0xFFFFu) : ushort(0u);
    const uint gn0_s = min(gn0, N - 1u);
    const uint gn1_s = min(gn1, N - 1u);

    const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : (ulong(K >> 4u) * WORDS);
    const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);
    const uint g_lane_off = (BK == 128u && GS == 64u) ? b3 : 0u;
    const uint w_lane_off = col * ((BK == 128u) ? (WORDS * 2u) : WORDS);

    const device uint4* xp = reinterpret_cast<const device uint4*>(x + ulong(gm_s) * K + xc);
    const device uint32_t* w_base = w + ulong(gn0_s) * Kw + w_lane_off;
    const device ushort* sp = reinterpret_cast<const device ushort*>(scales + ulong(gn0_s) * Kg + g_lane_off);
    const device ushort* bp = reinterpret_cast<const device ushort*>(biases + ulong(gn0_s) * Kg + g_lane_off);
    const ulong dw1 = ulong(gn1_s - gn0_s) * Kw;
    const ulong dg1 = ulong(gn1_s - gn0_s) * Kg;

    simdgroup_float8x8 acc[TM][TN];
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn)
            acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool pow2 = (BM == 8u) && ((K & (K - 1u)) == 0u);
    const uint k_mask = pow2 ? (K - 1u) : 0xFFFFFFFFu;
    const uint k0 = pow2 ? ((tile_idx * BK) & k_mask) : 0u;

    constexpr uint PW_WORDS = (BK == 128u && BITS != 8u) ? (WORDS * 2u) : WORDS;
    uint32_t pw[PW_WORDS];
    ql_regw_load_slice<BITS, BK>(w_base, k0, pw);
    ushort2 psb = ushort2(sp[k0 >> GS_SH], bp[k0 >> GS_SH]) & wm0;

    for (uint ki = 0u; ki < K; ki += BK) {
        const uint k = (ki + k0) & k_mask;
        float4 f0, f1;
        q4_uint4_to_f32x2(xp[k >> 3u] & xm32, f0, f1);
        xd2[0] = half2(f0.xy); xd2[4] = half2(f0.zw); xd2[8] = half2(f1.xy); xd2[12] = half2(f1.zw);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nki = ki + BK;
        const uint nk = (nki + k0) & k_mask;

        if (TN == 2u && TM == 1u && BK == 128u && BITS == 4u) {
            // Interleaved TN=2 for skinny8 Q4/MSB4 (BN=64): shares every simdgroup_load(xf)
            // across both acc[0][0] and acc[0][1] without keeping a 3rd uint4 live (maxThr=1024).
            uint32_t cw1[4];
            ql_load_w32_q4_words(w_base + dw1 + ulong(k >> 4u) * 2ul, cw1);
            const float2 sf0 = as_type<float2>(uint2(psb) << 16u);
            const ushort2 psb1 = ushort2(sp[dg1 + (k >> GS_SH)], bp[dg1 + (k >> GS_SH)]) & wm1;
            const float2 sf1 = as_type<float2>(uint2(psb1) << 16u);
            const float sc0 = MSB4_Q6 ? (sf0.x * 4.0f) : sf0.x;
            const float bi0 = MSB4_Q6 ? fma(1.5f, sf0.x, sf0.y) : sf0.y;
            const float sc1 = MSB4_Q6 ? (sf1.x * 4.0f) : sf1.x;
            const float bi1 = MSB4_Q6 ? fma(1.5f, sf1.x, sf1.y) : sf1.y;
            #pragma clang loop unroll(full)
            for (uint w_i = 0u; w_i < 4u; ++w_i) {
                half4 a0, a1, b0, b1;
                q4_q4_unpack8_swar(pw[w_i], a0, a1);
                q4_q4_unpack8_swar(cw1[w_i], b0, b1);
                const uint xbase = w_i * 32u;
                {
                    const half4 ha = half4(fma(float4(a0), sc0, bi0));
                    const half4 hb = half4(fma(float4(b0), sc1, bi1));
                    simdgroup_half8x8 xf, wf;
                    simdgroup_load(xf, Xs + xbase, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0] = ha.x; wf.thread_elements()[1] = ha.y;
                    simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0] = hb.x; wf.thread_elements()[1] = hb.y;
                    simdgroup_multiply_accumulate(acc[0][TN - 1u], wf, xf, acc[0][TN - 1u]);
                    simdgroup_load(xf, Xs + xbase + 8u, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0] = ha.z; wf.thread_elements()[1] = ha.w;
                    simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0] = hb.z; wf.thread_elements()[1] = hb.w;
                    simdgroup_multiply_accumulate(acc[0][TN - 1u], wf, xf, acc[0][TN - 1u]);
                }
                {
                    const half4 ha = half4(fma(float4(a1), sc0, bi0));
                    const half4 hb = half4(fma(float4(b1), sc1, bi1));
                    simdgroup_half8x8 xf, wf;
                    simdgroup_load(xf, Xs + xbase + 16u, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0] = ha.x; wf.thread_elements()[1] = ha.y;
                    simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0] = hb.x; wf.thread_elements()[1] = hb.y;
                    simdgroup_multiply_accumulate(acc[0][TN - 1u], wf, xf, acc[0][TN - 1u]);
                    simdgroup_load(xf, Xs + xbase + 24u, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0] = ha.z; wf.thread_elements()[1] = ha.w;
                    simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0] = hb.z; wf.thread_elements()[1] = hb.w;
                    simdgroup_multiply_accumulate(acc[0][TN - 1u], wf, xf, acc[0][TN - 1u]);
                }
            }
            if (nki < K) {
                ql_load_w32_q4_words(w_base + ulong(nk >> 4u) * 2ul, pw);
                psb = ushort2(sp[nk >> GS_SH], bp[nk >> GS_SH]) & wm0;
            }
        } else {
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn) {
            uint32_t cw[PW_WORDS];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < PW_WORDS; ++i) cw[i] = pw[i];
            const float2 sf = as_type<float2>(uint2(psb) << 16u);
            const float sc = MSB4_Q6 ? (sf.x * 4.0f) : sf.x;
            const float bi = MSB4_Q6 ? fma(1.5f, sf.x, sf.y) : sf.y;

            if (BK == 128u && BITS == 8u) {
                // First 16 weights/lane -> prefetch second 16 weights/lane immediately.
                const device uint32_t* wp_cur = (tn == 0u) ? w_base : (w_base + dw1);
                ql_load_w16_words<8u>(wp_cur + ulong(k >> 4u) * 4ul + 4ul, pw);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; j += 2u) {
                    const half4 h0 = half4(fma(float4(q4_q8_unpack4_h4(cw[j])), sc, bi));
                    const half4 h1 = half4(fma(float4(q4_q8_unpack4_h4(cw[j + 1u])), sc, bi));
                    ql_mma_h2_tm(h0.xy, Xs + j * 16u,       BK_PAD, acc[0][tn]);
                    ql_mma_h2_tm(h0.zw, Xs + j * 16u + 8u,  BK_PAD, acc[0][tn]);
                    ql_mma_h2_tm(h1.xy, Xs + j * 16u + 16u, BK_PAD, acc[0][tn]);
                    ql_mma_h2_tm(h1.zw, Xs + j * 16u + 24u, BK_PAD, acc[0][tn]);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) cw[i] = pw[i];
                if (tn + 1u < TN) {
                    ql_load_w16_words<8u>(w_base + dw1 + ulong(k >> 4u) * 4ul, pw);
                    psb = ushort2(sp[dg1 + (k >> GS_SH)], bp[dg1 + (k >> GS_SH)]) & wm1;
                } else if (nki < K) {
                    ql_load_w16_words<8u>(w_base + ulong(nk >> 4u) * 4ul, pw);
                    psb = ushort2(sp[nk >> GS_SH], bp[nk >> GS_SH]) & wm0;
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; j += 2u) {
                    const half4 h0 = half4(fma(float4(q4_q8_unpack4_h4(cw[j])), sc, bi));
                    const half4 h1 = half4(fma(float4(q4_q8_unpack4_h4(cw[j + 1u])), sc, bi));
                    ql_mma_h2_tm(h0.xy, Xs + 64u + j * 16u,       BK_PAD, acc[0][tn]);
                    ql_mma_h2_tm(h0.zw, Xs + 64u + j * 16u + 8u,  BK_PAD, acc[0][tn]);
                    ql_mma_h2_tm(h1.xy, Xs + 64u + j * 16u + 16u, BK_PAD, acc[0][tn]);
                    ql_mma_h2_tm(h1.zw, Xs + 64u + j * 16u + 24u, BK_PAD, acc[0][tn]);
                }
            } else {
                if (tn + 1u < TN) {
                    ql_regw_load_slice<BITS, BK>(w_base + dw1, k, pw);
                    psb = ushort2(sp[dg1 + (k >> GS_SH)], bp[dg1 + (k >> GS_SH)]) & wm1;
                } else if (nki < K) {
                    ql_regw_load_slice<BITS, BK>(w_base, nk, pw);
                    psb = ushort2(sp[nk >> GS_SH], bp[nk >> GS_SH]) & wm0;
                }

                constexpr uint CHUNKS = (BK == 128u && BITS != 8u) ? 2u : 1u;
                #pragma clang loop unroll(full)
                for (uint ch = 0u; ch < CHUNKS; ++ch) {
                    half4 q[4];
                    ql_unpack_w16_words<BITS>(cw + ch * WORDS, q[0], q[1], q[2], q[3]);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; j += 2u) {
                        const half4 h0 = half4(fma(float4(q[j]), sc, bi));
                        const half4 h1 = half4(fma(float4(q[j + 1u]), sc, bi));
                        const uint xoff = ch * 64u + j * 16u;
                        if (TM == 1u) {
                            ql_mma_h2_tm(h0.xy, Xs + xoff,       BK_PAD, acc[0][tn]);
                            ql_mma_h2_tm(h0.zw, Xs + xoff + 8u,  BK_PAD, acc[0][tn]);
                            ql_mma_h2_tm(h1.xy, Xs + xoff + 16u, BK_PAD, acc[0][tn]);
                            ql_mma_h2_tm(h1.zw, Xs + xoff + 24u, BK_PAD, acc[0][tn]);
                        } else {
                            ql_mma_h2_tm2(h0.xy, Xs + xoff,       BK_PAD, acc[0][tn], acc[TM - 1u][tn]);
                            ql_mma_h2_tm2(h0.zw, Xs + xoff + 8u,  BK_PAD, acc[0][tn], acc[TM - 1u][tn]);
                            ql_mma_h2_tm2(h1.xy, Xs + xoff + 16u, BK_PAD, acc[0][tn], acc[TM - 1u][tn]);
                            ql_mma_h2_tm2(h1.zw, Xs + xoff + 24u, BK_PAD, acc[0][tn], acc[TM - 1u][tn]);
                        }
                    }
                }
            }
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint local_ovf_mask = 0u;
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        uint tm_ovf = 0u;
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn) {
            const thread auto& frag = acc[tm][tn].thread_elements();
            const uint u0 = as_type<uint>(frag[0]), u1 = as_type<uint>(frag[1]);
            tm_ovf |= uint(((u0 & 0x7F800000u) == 0x7F800000u) | ((u1 & 0x7F800000u) == 0x7F800000u));
            simdgroup_store(acc[tm][tn], smem + (tm * 8u) * STAGE_LD + sg_n + tn * 8u,
                            STAGE_LD, ulong2(0, 0), true);
        }
        if (simd_any(tm_ovf != 0u)) local_ovf_mask |= (1u << tm);
    }
    threadgroup uint* tg_ovf_arr = reinterpret_cast<threadgroup uint*>(smem + BM * STAGE_LD);
    if (lane == 0u) tg_ovf_arr[sg] = local_ovf_mask;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tg_ovf_arr[0] | tg_ovf_arr[1] | tg_ovf_arr[2] | tg_ovf_arr[3];
}

// Native Apple7 simdgroup_half8x8 tile: delegates BM<=16 to zero-shuffle register-W tile
// and runs Ws-staged BF16-rounded FP32 dequant for BM=32 (0-ULP MLX prefill parity).
template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false, bool MSB4_Q6 = false,
          uint BK = ql_half_bk<BITS, BM, BN>()>
static inline uint ql_qmm_compute_tile_half(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint y_row, uint y_col, uint tile_idx, uint simd_gid, uint simd_lid, threadgroup float* smem
) {
    if (BM <= 16u) {
        return ql_qmm_regw_tile<BITS, GS, BM, BN, MSB4_Q6>(
            x, w, scales, biases, M, K, N, w_stride_in, g_stride_in, y_row, y_col, tile_idx, simd_gid, simd_lid, smem);
    }
    constexpr uint BK_PAD = BK + 8u;
    constexpr uint STAGE_LD = BN + 4u;
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    constexpr uint X_PER_LANE = BM * BK / 128u;
    constexpr uint W_PER_LANE = BN * BK / 128u;
    constexpr uint W_CHUNKS = W_PER_LANE / 16u;
    constexpr uint W_WORDS = W_CHUNKS * WORDS;
    constexpr bool MAY_SPLIT_K = (BN == 64u && BITS == 8u && !FUSED);

    const uint tid = simd_gid * 32u + simd_lid;
    const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : (ulong(K >> 4) * WORDS);
    const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);

    threadgroup half* Xs = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* Ws = Xs + BM * BK_PAD;
    const uint xr = tid / (BK / X_PER_LANE), xc = (tid * X_PER_LANE) % BK;
    const uint wr = tid / (BK / W_PER_LANE), wc = (tid * W_PER_LANE) % BK;
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wc);
    const uint gm = y_row + xr, gn = y_col + wr;
    const uint xw_mask = ((gm < M) ? 0x0000FFFFu : 0u) | ((gn < N) ? 0xFFFF0000u : 0u);
    const uint gm_s = min(gm, M - 1u), gn_s = min(gn, N - 1u);

    constexpr uint SG_ROWS = (BM == 32u) ? 2u : 1u;
    constexpr uint TM = BM / (8u * SG_ROWS);
    constexpr uint TN = BN / (8u * (4u / SG_ROWS));
    const uint sg_m = (simd_gid / (4u / SG_ROWS)) * (TM * 8u);
    const uint sg_n = (simd_gid % (4u / SG_ROWS)) * (TN * 8u);
    const uint part = MAY_SPLIT_K ? ql_partition_width<GS>(M, N, K) : K;
    uint next_boundary = part;

    simdgroup_float8x8 acc[TM][TN];
    float2 running[MAY_SPLIT_K ? TM : 1u][MAY_SPLIT_K ? TN : 1u] = {};
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn)
            acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device ushort* x_row = reinterpret_cast<const device ushort*>(x + ulong(gm_s) * K + xc);
    const device uint32_t* w_row = w + ulong(gn_s) * Kw;
    const device ushort* s_row = reinterpret_cast<const device ushort*>(scales + ulong(gn_s) * Kg);
    const device ushort* b_row = reinterpret_cast<const device ushort*>(biases + ulong(gn_s) * Kg);

    uint32_t pf_w[W_WORDS];
    ushort2 pf_sb;
    {
        const uint g0 = wc >> GS_SH;
        const ushort wm = ushort(xw_mask >> 16u);
        pf_sb = ushort2(s_row[g0], b_row[g0]) & wm;
        const device uint32_t* wp0 = w_row + ulong(wc >> 4) * WORDS;
        if (BITS == 4u && W_CHUNKS == 2u) {
            ql_load_w32_q4_words(wp0, pf_w);
        } else if (BITS == 6u && W_CHUNKS == 2u) {
            ql_load_w32_q6_words(wp0, pf_w);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < W_CHUNKS; ++j)
                ql_load_w16_words<BITS>(wp0 + j * WORDS, pf_w + j * WORDS);
        }
    }

    for (uint ki = 0u; ki < K; ki += BK) {
        const device uint4* xsrc8 = reinterpret_cast<const device uint4*>(x_row + ki);
        const uint xm32 = ((xw_mask & 1u) != 0u) ? 0xFFFFFFFFu : 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < X_PER_LANE / 8u; ++j) {
            float4 f0, f1;
            q4_uint4_to_f32x2(xsrc8[j] & xm32, f0, f1);
            xdst[j * 2u + 0u] = half4(f0);
            xdst[j * 2u + 1u] = half4(f1);
        }

        const float2 sbf = as_type<float2>(uint2(pf_sb) << 16u);
        const float pf_sc = MSB4_Q6 ? (sbf.x * 4.0f) : sbf.x;
        const float pf_bi = MSB4_Q6 ? fma(1.5f, sbf.x, sbf.y) : sbf.y;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < W_CHUNKS; ++j) {
            half4 q0, q1, q2, q3;
            ql_unpack_w16_words<BITS>(pf_w + j * WORDS, q0, q1, q2, q3);
            wdst[j * 4u + 0u] = ql_f4_rne_bf16_to_h4(fma(float4(q0), pf_sc, pf_bi));
            wdst[j * 4u + 1u] = ql_f4_rne_bf16_to_h4(fma(float4(q1), pf_sc, pf_bi));
            wdst[j * 4u + 2u] = ql_f4_rne_bf16_to_h4(fma(float4(q2), pf_sc, pf_bi));
            wdst[j * 4u + 3u] = ql_f4_rne_bf16_to_h4(fma(float4(q3), pf_sc, pf_bi));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nki = ki + BK;
        if (nki < K) {
            const uint ng = (nki + wc) >> GS_SH;
            const ushort wm = ushort(xw_mask >> 16u);
            pf_sb = ushort2(s_row[ng], b_row[ng]) & wm;
            const device uint32_t* wpn = w_row + ulong((nki + wc) >> 4) * WORDS;
            if (BITS == 4u && W_CHUNKS == 2u) {
                ql_load_w32_q4_words(wpn, pf_w);
            } else if (BITS == 6u && W_CHUNKS == 2u) {
                ql_load_w32_q6_words(wpn, pf_w);
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < W_CHUNKS; ++j)
                    ql_load_w16_words<BITS>(wpn + j * WORDS, pf_w + j * WORDS);
            }
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a[TM];
            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < TM; ++tm)
                simdgroup_load(a[tm], Xs + (sg_m + tm * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
            #pragma clang loop unroll(full)
            for (uint tn = 0u; tn < TN; ++tn) {
                simdgroup_half8x8 b;
                simdgroup_load(b, Ws + (sg_n + tn * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint tm = 0u; tm < TM; ++tm)
                    simdgroup_multiply_accumulate(acc[tm][tn], a[tm], b, acc[tm][tn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (MAY_SPLIT_K && part < K && nki == next_boundary) {
            next_boundary += part;
            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < TM; ++tm)
                #pragma clang loop unroll(full)
                for (uint tn = 0u; tn < TN; ++tn) {
                    thread auto& frag = acc[tm][tn].thread_elements();
                    running[tm][tn] += float2(frag[0], frag[1]);
                    frag[0] = nki == K ? running[tm][tn].x : 0.0f;
                    frag[1] = nki == K ? running[tm][tn].y : 0.0f;
                }
        }
    }

    uint local_ovf_mask = 0u;
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        uint tm_ovf = 0u;
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn) {
            const thread auto& frag = acc[tm][tn].thread_elements();
            const uint u0 = as_type<uint>(frag[0]), u1 = as_type<uint>(frag[1]);
            tm_ovf |= uint(((u0 & 0x7F800000u) == 0x7F800000u) | ((u1 & 0x7F800000u) == 0x7F800000u));
            simdgroup_store(acc[tm][tn], smem + (sg_m + tm * 8u) * STAGE_LD + sg_n + tn * 8u,
                            STAGE_LD, ulong2(0, 0), false);
        }
        if (simd_any(tm_ovf != 0u)) local_ovf_mask |= (1u << ((sg_m >> 3u) + tm));
    }
    threadgroup uint* tg_ovf_arr = reinterpret_cast<threadgroup uint*>(smem + BM * STAGE_LD);
    if (simd_lid == 0u) tg_ovf_arr[simd_gid] = local_ovf_mask;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tg_ovf_arr[0] | tg_ovf_arr[1] | tg_ovf_arr[2] | tg_ovf_arr[3];
}

// Dedicated Apple7 zero-shuffle centered-integer-Q8 skinny8 tile (BM=8, BN=32, BK=256):
// 4,224 B TG SRAM (sx sums packed into the 4 free padding floats per row at Xs[xr*264+256] -> 7 TGs/core,
// half K-loop barriers vs BK=128), 100% coalesced uint4 loads, exact centered (q-128) integer MMA + FP32
// group-scale fma(sc, tg, (128*sc+bi)*sx), and raw IEEE-754 overflow rescue.
// CROSS_ITER_PF=true hides DRAM latency on 64-TG standalone g64 projections; false keeps 2-uint4 in-iter load on fused4 & g128.
template <uint GS, bool CROSS_ITER_PF>
static inline uint ql_qmm_skinny8_q8_core(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint y_row, uint y_col, uint tile_idx, uint sg, uint lane, threadgroup float* smem
) {
    constexpr uint BM = 8u, BK = 256u, BK_PAD = 264u, ROW_F = BK_PAD / 2u, STAGE_LD = 36u;
    constexpr uint GS_SH = ql_gs_shift<GS>();
    constexpr uint W_STEP = (GS == 64u) ? 4u : 1u;
    threadgroup half* Xs = reinterpret_cast<threadgroup half*>(smem);
    const uint tid = sg * 32u + lane;
    const uint xr = tid >> 4u, xc0 = (tid & 15u) << 4u;
    const uint gm = y_row + xr;
    const uint xm32 = (gm < M) ? 0xFFFFFFFFu : 0u;
    const uint gm_s = min(gm, M - 1u);
    const uint gx = xc0 >> 6u, col_x = (xc0 & 63u) >> 4u;

    const uint qid = lane >> 2u;
    const uint sm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint col = (qid & 2u) | (lane & 1u);

    const uint gn = y_col + sg * 8u + sm;
    const ushort wm = (gn < N) ? ushort(0xFFFFu) : ushort(0u);
    const uint gn_s = min(gn, N - 1u);
    const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : ulong(K >> 2u);
    const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);

    const device uint4* xp = reinterpret_cast<const device uint4*>(x + ulong(gm_s) * K + xc0);
    const device uint4* wp = reinterpret_cast<const device uint4*>(w + ulong(gn_s) * Kw + ((GS == 64u) ? (col << 2u) : (col << 3u)));
    const device ushort* sp = reinterpret_cast<const device ushort*>(scales + ulong(gn_s) * Kg);
    const device ushort* bp = reinterpret_cast<const device ushort*>(biases + ulong(gn_s) * Kg);

    (void)tile_idx;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sx0_off = (col * 2u) * ROW_F + 128u;

    uint4 pw0 = CROSS_ITER_PF ? wp[0] : uint4(0u);
    uint4 pw1 = CROSS_ITER_PF ? wp[W_STEP] : uint4(0u);

    for (uint ki = 0u; ki < K; ki += BK) {
        const device uint4* xk = xp + (ki >> 3u);
        float sv = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            float4 f0, f1;
            q4_uint4_to_f32x2(xk[j] & xm32, f0, f1);
            const uint xoff = (GS == 64u)
                ? (xr * BK_PAD + gx * 64u + j * 32u + (col_x << 1u))
                : (xr * BK_PAD + (xc0 & 128u) + ((((xc0 + j * 8u) & 31u) >> 1u) << 3u) + ((((xc0 + j * 8u) & 127u) >> 5u) << 1u));
            threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(Xs + xoff);
            xd2[0] = half2(f0.xy); xd2[4] = half2(f0.zw); xd2[8] = half2(f1.xy); xd2[12] = half2(f1.zw);
            const float4 s4 = f0 + f1;
            sv += (s4.x + s4.y) + (s4.z + s4.w);
        }
        sv += simd_shuffle_xor(sv, ushort(1u));
        sv += simd_shuffle_xor(sv, ushort(2u));
        if (GS == 128u) {
            sv += simd_shuffle_xor(sv, ushort(4u));
            if ((lane & 7u) == 0u) smem[xr * ROW_F + 128u + ((lane >> 3u) & 1u)] = sv;
        } else {
            if ((lane & 3u) == 0u) smem[xr * ROW_F + 128u + gx] = sv;
        }
        const uint kw0 = ki >> 4u;
        const uint4 pre0 = CROSS_ITER_PF ? uint4(0u) : wp[kw0];
        const uint4 pre1 = CROSS_ITER_PF ? uint4(0u) : wp[kw0 + W_STEP];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nki = ki + BK;
        const uint4 c0 = CROSS_ITER_PF ? pw0 : pre0;
        const uint4 c1 = CROSS_ITER_PF ? pw1 : pre1;
        const uint4 c2 = wp[kw0 + 8u];
        const uint4 c3 = wp[kw0 + 8u + W_STEP];
        if (GS == 64u) {
            const uint g0 = ki >> 6u;
            {
                const float2 sf = as_type<float2>(uint2(ushort2(sp[g0 + 0u], bp[g0 + 0u]) & wm) << 16u);
                const float bi = fma(128.0f, sf.x, sf.y);
                simdgroup_float8x8 tg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                ql_mma_q8c_u4_tm(c0, Xs, BK_PAD, 0u, tg0);
                acc.thread_elements()[0] += fma(sf.x, tg0.thread_elements()[0], bi * smem[sx0_off + 0u]);
                acc.thread_elements()[1] += fma(sf.x, tg0.thread_elements()[1], bi * smem[sx0_off + ROW_F + 0u]);
            }
            {
                const float2 sf = as_type<float2>(uint2(ushort2(sp[g0 + 1u], bp[g0 + 1u]) & wm) << 16u);
                const float bi = fma(128.0f, sf.x, sf.y);
                simdgroup_float8x8 tg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                ql_mma_q8c_u4_tm(c1, Xs, BK_PAD, 64u, tg0);
                acc.thread_elements()[0] += fma(sf.x, tg0.thread_elements()[0], bi * smem[sx0_off + 1u]);
                acc.thread_elements()[1] += fma(sf.x, tg0.thread_elements()[1], bi * smem[sx0_off + ROW_F + 1u]);
            }
            if (CROSS_ITER_PF && nki < K) {
                pw0 = wp[nki >> 4u];
                pw1 = wp[(nki >> 4u) + 4u];
            }
            {
                const float2 sf = as_type<float2>(uint2(ushort2(sp[g0 + 2u], bp[g0 + 2u]) & wm) << 16u);
                const float bi = fma(128.0f, sf.x, sf.y);
                simdgroup_float8x8 tg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                ql_mma_q8c_u4_tm(c2, Xs, BK_PAD, 128u, tg0);
                acc.thread_elements()[0] += fma(sf.x, tg0.thread_elements()[0], bi * smem[sx0_off + 2u]);
                acc.thread_elements()[1] += fma(sf.x, tg0.thread_elements()[1], bi * smem[sx0_off + ROW_F + 2u]);
            }
            {
                const float2 sf = as_type<float2>(uint2(ushort2(sp[g0 + 3u], bp[g0 + 3u]) & wm) << 16u);
                const float bi = fma(128.0f, sf.x, sf.y);
                simdgroup_float8x8 tg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                ql_mma_q8c_u4_tm(c3, Xs, BK_PAD, 192u, tg0);
                acc.thread_elements()[0] += fma(sf.x, tg0.thread_elements()[0], bi * smem[sx0_off + 3u]);
                acc.thread_elements()[1] += fma(sf.x, tg0.thread_elements()[1], bi * smem[sx0_off + ROW_F + 3u]);
            }
        } else {
            const uint g0 = ki >> 7u;
            {
                const float2 sf = as_type<float2>(uint2(ushort2(sp[g0 + 0u], bp[g0 + 0u]) & wm) << 16u);
                const float bi = fma(128.0f, sf.x, sf.y);
                simdgroup_float8x8 tg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                ql_mma_q8c_u4_tm(c0, Xs, BK_PAD, 0u,  tg0);
                ql_mma_q8c_u4_tm(c1, Xs, BK_PAD, 64u, tg0);
                acc.thread_elements()[0] += fma(sf.x, tg0.thread_elements()[0], bi * smem[sx0_off + 0u]);
                acc.thread_elements()[1] += fma(sf.x, tg0.thread_elements()[1], bi * smem[sx0_off + ROW_F + 0u]);
            }
            {
                const float2 sf = as_type<float2>(uint2(ushort2(sp[g0 + 1u], bp[g0 + 1u]) & wm) << 16u);
                const float bi = fma(128.0f, sf.x, sf.y);
                simdgroup_float8x8 tg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                ql_mma_q8c_u4_tm(c2, Xs, BK_PAD, 128u, tg0);
                ql_mma_q8c_u4_tm(c3, Xs, BK_PAD, 192u, tg0);
                acc.thread_elements()[0] += fma(sf.x, tg0.thread_elements()[0], bi * smem[sx0_off + 1u]);
                acc.thread_elements()[1] += fma(sf.x, tg0.thread_elements()[1], bi * smem[sx0_off + ROW_F + 1u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const thread auto& frag = acc.thread_elements();
    const uint u0 = as_type<uint>(frag[0]), u1 = as_type<uint>(frag[1]);
    const uint lo = simd_any(((u0 & 0x7F800000u) == 0x7F800000u) | ((u1 & 0x7F800000u) == 0x7F800000u)) ? 1u : 0u;
    simdgroup_store(acc, smem + sg * 8u, STAGE_LD, ulong2(0, 0), true);
    threadgroup uint* tg_ovf = reinterpret_cast<threadgroup uint*>(smem + BM * STAGE_LD);
    if (lane == 0u) tg_ovf[sg] = lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tg_ovf[0] | tg_ovf[1] | tg_ovf[2] | tg_ovf[3];
}

// Dedicated Apple7 zero-shuffle centered-integer-Q8 skinny16 tile (BM=16, BN=32):
//   - GS=64:  BK=64  -> 2,304 B TG SRAM (8 TGs/core), 1-shot 16-row Xs load, 1 group/iter -> maxThr=1024 (>=832 fused4)!
//   - GS=128: BK=128 -> 4,352 B TG SRAM (7 TGs/core), 1-uint4 cross-group prefetch -> maxThr=1024!
// Both pack sx into the free 8-half Xs row padding (0 extra SRAM), use exact centered (q-128) integer MMA + FP32 group scale,
// and preserve raw IEEE-754 overflow rescue.
template <uint GS>
static inline uint ql_qmm_skinny16_q8_core(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint y_row, uint y_col, uint tile_idx, uint sg, uint lane, threadgroup float* smem
) {
    (void)tile_idx;
    constexpr uint BM = 16u, STAGE_LD = 36u;
    constexpr uint GS_SH = ql_gs_shift<GS>();
    threadgroup half* Xs = reinterpret_cast<threadgroup half*>(smem);
    const uint tid = sg * 32u + lane;
    const uint qid = lane >> 2u;
    const uint sm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint col = (qid & 2u) | (lane & 1u);

    const uint gn = y_col + sg * 8u + sm;
    const ushort wm = (gn < N) ? ushort(0xFFFFu) : ushort(0u);
    const uint gn_s = min(gn, N - 1u);
    const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : ulong(K >> 2u);
    const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);

    const device uint4* wp = reinterpret_cast<const device uint4*>(w + ulong(gn_s) * Kw + ((GS == 64u) ? (col << 2u) : (col << 3u)));
    const device ushort* sp = reinterpret_cast<const device ushort*>(scales + ulong(gn_s) * Kg);
    const device ushort* bp = reinterpret_cast<const device ushort*>(biases + ulong(gn_s) * Kg);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (GS == 64u) {
        constexpr uint BK = 64u, BK_PAD = 72u, ROW_F = BK_PAD / 2u;
        const uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
        const uint gm = y_row + xr;
        const uint xm32 = (gm < M) ? 0xFFFFFFFFu : 0u;
        const device uint4* xp = reinterpret_cast<const device uint4*>(x + ulong(min(gm, M - 1u)) * K + xc);
        const uint x_dst_off = xr * BK_PAD + (((xc & 15u) >> 1u) << 3u) + ((xc >> 4u) << 1u);
        threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(Xs + x_dst_off);
        const uint sx0_off = (col * 2u) * ROW_F + 32u;

        for (uint ki = 0u; ki < K; ki += BK) {
            const uint4 w0 = wp[ki >> 4u];
            const ushort2 sb0 = ushort2(sp[ki >> 6u], bp[ki >> 6u]) & wm;
            float4 f0, f1;
            q4_uint4_to_f32x2(xp[ki >> 3u] & xm32, f0, f1);
            xd2[0] = half2(f0.xy); xd2[4] = half2(f0.zw); xd2[8] = half2(f1.xy); xd2[12] = half2(f1.zw);
            const float4 s4 = f0 + f1;
            float sx = (s4.x + s4.y) + (s4.z + s4.w);
            sx += simd_shuffle_xor(sx, ushort(1u));
            sx += simd_shuffle_xor(sx, ushort(2u));
            sx += simd_shuffle_xor(sx, ushort(4u));
            if ((lane & 7u) == 0u) smem[xr * ROW_F + 32u] = sx;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float2 sf = as_type<float2>(uint2(sb0) << 16u);
            const float bi = fma(128.0f, sf.x, sf.y);
            simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ql_mma_q8c_u4_tm2(w0, Xs, BK_PAD, 0u, t0, t1);
            acc0.thread_elements()[0] += fma(sf.x, t0.thread_elements()[0], bi * smem[sx0_off]);
            acc0.thread_elements()[1] += fma(sf.x, t0.thread_elements()[1], bi * smem[sx0_off + ROW_F]);
            acc1.thread_elements()[0] += fma(sf.x, t1.thread_elements()[0], bi * smem[sx0_off + 8u * ROW_F]);
            acc1.thread_elements()[1] += fma(sf.x, t1.thread_elements()[1], bi * smem[sx0_off + 9u * ROW_F]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        constexpr uint BK = 128u, BK_PAD = 136u, ROW_F = BK_PAD / 2u;
        const uint xr0 = tid >> 4u, xc = (tid & 15u) << 3u;
        const uint xd0_off = xr0 * BK_PAD + (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
        const uint sx0_off = (col * 2u) * ROW_F + 64u;
        uint4 pw = wp[0];

        for (uint ki = 0u; ki < K; ki += BK) {
            #pragma unroll
            for (uint rr = 0u; rr < 2u; ++rr) {
                const uint xr = rr * 8u + xr0, gm = y_row + xr;
                const uint xm = (gm < M) ? 0xFFFFFFFFu : 0u;
                float4 f0, f1;
                q4_uint4_to_f32x2((*reinterpret_cast<const device uint4*>(x + ulong(min(gm, M - 1u)) * K + ki + xc)) & xm, f0, f1);
                threadgroup half2* xd = reinterpret_cast<threadgroup half2*>(Xs + xd0_off + rr * 8u * BK_PAD);
                xd[0] = half2(f0.xy); xd[4] = half2(f0.zw); xd[8] = half2(f1.xy); xd[12] = half2(f1.zw);
                const float4 s4 = f0 + f1;
                float sv = (s4.x + s4.y) + (s4.z + s4.w);
                sv += simd_shuffle_xor(sv, ushort(1u));
                sv += simd_shuffle_xor(sv, ushort(2u));
                sv += simd_shuffle_xor(sv, ushort(4u));
                sv += simd_shuffle_xor(sv, ushort(8u));
                if ((lane & 15u) == 0u) smem[xr * ROW_F + 64u] = sv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            {
                const uint4 cur = pw;
                pw = wp[(ki >> 4u) + 1u];
                ql_mma_q8c_u4_tm2(cur, Xs, BK_PAD, 0u, t0, t1);
            }
            {
                const uint4 cur = pw;
                if (ki + BK < K) pw = wp[(ki + BK) >> 4u];
                ql_mma_q8c_u4_tm2(cur, Xs, BK_PAD, 64u, t0, t1);
            }
            const uint g0 = ki >> GS_SH;
            const float2 sf0 = as_type<float2>(uint2(ushort2(sp[g0], bp[g0]) & wm) << 16u);
            const float bi0 = fma(128.0f, sf0.x, sf0.y);
            acc0.thread_elements()[0] += fma(sf0.x, t0.thread_elements()[0], bi0 * smem[sx0_off]);
            acc0.thread_elements()[1] += fma(sf0.x, t0.thread_elements()[1], bi0 * smem[sx0_off + ROW_F]);
            acc1.thread_elements()[0] += fma(sf0.x, t1.thread_elements()[0], bi0 * smem[sx0_off + 8u * ROW_F]);
            acc1.thread_elements()[1] += fma(sf0.x, t1.thread_elements()[1], bi0 * smem[sx0_off + 9u * ROW_F]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const thread auto& f0 = acc0.thread_elements();
    const thread auto& f1 = acc1.thread_elements();
    const uint o0 = simd_any(((as_type<uint>(f0[0]) & 0x7F800000u) == 0x7F800000u) | ((as_type<uint>(f0[1]) & 0x7F800000u) == 0x7F800000u)) ? 1u : 0u;
    const uint o1 = simd_any(((as_type<uint>(f1[0]) & 0x7F800000u) == 0x7F800000u) | ((as_type<uint>(f1[1]) & 0x7F800000u) == 0x7F800000u)) ? 2u : 0u;
    simdgroup_store(acc0, smem + sg * 8u,                 STAGE_LD, ulong2(0, 0), true);
    simdgroup_store(acc1, smem + 8u * STAGE_LD + sg * 8u, STAGE_LD, ulong2(0, 0), true);
    threadgroup uint* tg_ovf = reinterpret_cast<threadgroup uint*>(smem + BM * STAGE_LD);
    if (lane == 0u) tg_ovf[sg] = o0 | o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tg_ovf[0] | tg_ovf[1] | tg_ovf[2] | tg_ovf[3];
}

template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false, bool MSB4_Q6 = false>
static inline void ql_qmm_compute_tile(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint y_row, uint y_col, uint tile_idx, uint simd_gid, uint simd_lid, threadgroup float* smem
) {
    constexpr uint BK = ql_half_bk<BITS, BM, BN, GS>();
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    if (K == 0u || (K & (BK - 1u)) != 0u) {
        const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : (ulong(K >> 4) * WORDS);
        const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);
        ql_qmm_fallback_fp32<BITS, GS, BM, BN, MSB4_Q6>(
            x, w, scales, biases, M, K, N, Kw, Kg, y_row, y_col, simd_gid * 32u + simd_lid, smem);
        return;
    }
    const uint ovf_band_mask = (BITS == 8u && BM == 8u && BN == 32u && !MSB4_Q6)
        ? ql_qmm_skinny8_q8_core<GS, (GS == 64u && !FUSED)>(
            x, w, scales, biases, M, K, N, w_stride_in, g_stride_in, y_row, y_col, tile_idx, simd_gid, simd_lid, smem)
        : (BITS == 8u && BM == 16u && BN == 32u && !MSB4_Q6)
        ? ql_qmm_skinny16_q8_core<GS>(
            x, w, scales, biases, M, K, N, w_stride_in, g_stride_in, y_row, y_col, tile_idx, simd_gid, simd_lid, smem)
        : ql_qmm_compute_tile_half<BITS, GS, BM, BN, FUSED, MSB4_Q6>(
            x, w, scales, biases, M, K, N, w_stride_in, g_stride_in, y_row, y_col, tile_idx, simd_gid, simd_lid, smem);
    if (ovf_band_mask != 0u) {
        const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : (ulong(K >> 4) * WORDS);
        const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ql_qmm_fallback_fp32<BITS, GS, BM, BN, MSB4_Q6>(
            x, w, scales, biases, M, K, N, Kw, Kg, y_row, y_col, simd_gid * 32u + simd_lid, smem, ovf_band_mask);
    }
}

// Direct-register Apple7 simdgroup_half8x8 MMA greedy head (BM=8, BN=64, BK=128, 2,240 B SRAM ->
// 5+ TGs/core, zero Ws SRAM, zero simdgroup_store on fast path, clamped FP32 dequant + FP32 fallback).
template <uint BITS, bool MSB4_Q6>
static inline void ql_qmm_skinny8_reg_greedy_impl(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    device float* partial_vals, device int* partial_idxs,
    constant QLinearParams& p, threadgroup float* smem,
    uint3 tgid, uint3 num_tgs, uint sg, uint lane
) {
    constexpr uint BM = 8u, BN = 64u, NT = 2u, NR_SG = 16u, STAGE_LD = 68u;
    constexpr uint WORDS = ql_words_per_16<BITS>();
    const uint y_row = tgid.y * BM, y_col = tgid.x * BN;
    if (y_row >= p.M || y_col >= p.N) return;
    const uint M_eff = min(BM, p.M - y_row);
    const uint tid = sg * 32u + lane;
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * WORDS);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);

    bool use_fb = (p.K == 0u || (p.K & 127u) != 0u);
    simdgroup_float8x8 acc[NT];
    const uint sm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);

    if (!use_fb) {
        constexpr uint BK_PAD = 136u;
        threadgroup half* xs = reinterpret_cast<threadgroup half*>(smem);
        const uint g_off = sib >> 1u;
        const uint xr = tid >> 4u, xc = (tid & 15u) << 3u;
        const uint xm32 = (xr < M_eff) ? 0xFFFFFFFFu : 0u;
        const device uint4* x_src = reinterpret_cast<const device uint4*>(
            x + ulong(y_row + min(xr, M_eff - 1u)) * ulong(p.K) + xc);
        threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(
            xs + xr * BK_PAD + (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u));

        const uint gn0 = y_col + sg * NR_SG + sm;
        const uint gn1 = gn0 + 8u;
        const ushort wm0 = (gn0 < p.N) ? ushort(0xFFFFu) : ushort(0u);
        const ushort wm1 = (gn1 < p.N) ? ushort(0xFFFFu) : ushort(0u);
        const uint gn0_s = (gn0 < p.N) ? gn0 : (p.N - 1u);
        const uint gn1_s = (gn1 < p.N) ? gn1 : (p.N - 1u);
        const device uint32_t* w_base = w + ulong(gn0_s) * Kw + ulong(sib) * (WORDS * 2ul);
        const device ushort*   s_base = reinterpret_cast<const device ushort*>(scales + ulong(gn0_s) * Kg + g_off);
        const device ushort*   b_base = reinterpret_cast<const device ushort*>(biases + ulong(gn0_s) * Kg + g_off);
        const ulong dw1 = ulong(gn1_s - gn0_s) * Kw;
        const ulong dg1 = ulong(gn1_s - gn0_s) * Kg;

        acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint4 pw4 = uint4(0u);
        uint2 pw60 = uint2(0u), pw61 = uint2(0u), pw62 = uint2(0u);
        if (BITS == 4u) {
            pw4 = *reinterpret_cast<const device uint4*>(w_base);
        } else {
            const device uint2* wp = reinterpret_cast<const device uint2*>(w_base);
            pw60 = wp[0]; pw61 = wp[1]; pw62 = wp[2];
        }
        ushort2 psb = ushort2(s_base[0u], b_base[0u]) & wm0;

        for (uint k = 0u; k < p.K; k += 128u) {
            float4 f0, f1;
            q4_uint4_to_f32x2(x_src[k >> 3u] & xm32, f0, f1);
            xd2[0] = half2(f0.xy); xd2[4] = half2(f0.zw); xd2[8] = half2(f1.xy); xd2[12] = half2(f1.zw);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nk = k + 128u;
            const ulong kw_cur = ulong(k >> 4u) * WORDS;
            const uint  kg_cur = k >> 6u;
            if (BITS == 4u) {
                const uint4 cw1 = *reinterpret_cast<const device uint4*>(w_base + dw1 + kw_cur);
                const float2 sf0 = as_type<float2>(uint2(psb) << 16u);
                const ushort2 psb1 = ushort2(s_base[dg1 + kg_cur], b_base[dg1 + kg_cur]) & wm1;
                const float2 sf1 = as_type<float2>(uint2(psb1) << 16u);
                const float sc0 = MSB4_Q6 ? (4.0f * sf0.x) : sf0.x;
                const float bi0 = MSB4_Q6 ? fma(1.5f, sf0.x, sf0.y) : sf0.y;
                const float sc1 = MSB4_Q6 ? (4.0f * sf1.x) : sf1.x;
                const float bi1 = MSB4_Q6 ? fma(1.5f, sf1.x, sf1.y) : sf1.y;
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    half4 a0, a1, b0, b1;
                    q4_q4_unpack8_swar(pw4[wi], a0, a1);
                    q4_q4_unpack8_swar(cw1[wi], b0, b1);
                    const uint xbase = wi * 32u;
                    {
                        const half4 ha = half4(fma(float4(a0), sc0, bi0));
                        const half4 hb = half4(fma(float4(b0), sc1, bi1));
                        simdgroup_half8x8 xf, wf;
                        simdgroup_load(xf, xs + xbase, BK_PAD, ulong2(0, 0), true);
                        wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc[0], wf, xf, acc[0]);
                        wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc[1], wf, xf, acc[1]);
                        simdgroup_load(xf, xs + xbase + 8u, BK_PAD, ulong2(0, 0), true);
                        wf.thread_elements()[0]=ha.z; wf.thread_elements()[1]=ha.w; simdgroup_multiply_accumulate(acc[0], wf, xf, acc[0]);
                        wf.thread_elements()[0]=hb.z; wf.thread_elements()[1]=hb.w; simdgroup_multiply_accumulate(acc[1], wf, xf, acc[1]);
                    }
                    {
                        const half4 ha = half4(fma(float4(a1), sc0, bi0));
                        const half4 hb = half4(fma(float4(b1), sc1, bi1));
                        simdgroup_half8x8 xf, wf;
                        simdgroup_load(xf, xs + xbase + 16u, BK_PAD, ulong2(0, 0), true);
                        wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc[0], wf, xf, acc[0]);
                        wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc[1], wf, xf, acc[1]);
                        simdgroup_load(xf, xs + xbase + 24u, BK_PAD, ulong2(0, 0), true);
                        wf.thread_elements()[0]=ha.z; wf.thread_elements()[1]=ha.w; simdgroup_multiply_accumulate(acc[0], wf, xf, acc[0]);
                        wf.thread_elements()[0]=hb.z; wf.thread_elements()[1]=hb.w; simdgroup_multiply_accumulate(acc[1], wf, xf, acc[1]);
                    }
                }
                if (nk < p.K) {
                    pw4 = *reinterpret_cast<const device uint4*>(w_base + ulong(nk >> 4u) * WORDS);
                    psb = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]) & wm0;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < NT; ++t) {
                    const uint2 c0 = pw60, c1 = pw61, c2 = pw62;
                    const float2 sf = as_type<float2>(uint2(psb) << 16u);
                    if (t == 0u) {
                        const device uint2* wp1 = reinterpret_cast<const device uint2*>(w_base + dw1 + kw_cur);
                        pw60 = wp1[0]; pw61 = wp1[1]; pw62 = wp1[2];
                        psb  = ushort2(s_base[dg1 + kg_cur], b_base[dg1 + kg_cur]) & wm1;
                    } else if (nk < p.K) {
                        const device uint2* wpn = reinterpret_cast<const device uint2*>(w_base + ulong(nk >> 4u) * WORDS);
                        pw60 = wpn[0]; pw61 = wpn[1]; pw62 = wpn[2];
                        psb  = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]) & wm0;
                    }
                    const float sc_f = sf.x, bi_f = sf.y;
                    #pragma clang loop unroll(full)
                    for (uint ch = 0u; ch < 2u; ++ch) {
                        half4 q[4];
                        if (ch == 0u) q4_q6_unpack16_h4(c0.x, c0.y, c1.x, q[0], q[1], q[2], q[3]);
                        else          q4_q6_unpack16_h4(c1.y, c2.x, c2.y, q[0], q[1], q[2], q[3]);
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < 4u; j += 2u) {
                            const half4 h0 = half4(fma(float4(q[j]),      sc_f, bi_f));
                            const half4 h1 = half4(fma(float4(q[j + 1u]), sc_f, bi_f));
                            const uint xoff = ch * 64u + j * 16u;
                            simdgroup_half8x8 wf, xf;
                            simdgroup_load(xf, xs + xoff,       BK_PAD, ulong2(0, 0), true);
                            wf.thread_elements()[0]=h0.x; wf.thread_elements()[1]=h0.y; simdgroup_multiply_accumulate(acc[t], wf, xf, acc[t]);
                            simdgroup_load(xf, xs + xoff + 8u,  BK_PAD, ulong2(0, 0), true);
                            wf.thread_elements()[0]=h0.z; wf.thread_elements()[1]=h0.w; simdgroup_multiply_accumulate(acc[t], wf, xf, acc[t]);
                            simdgroup_load(xf, xs + xoff + 16u, BK_PAD, ulong2(0, 0), true);
                            wf.thread_elements()[0]=h1.x; wf.thread_elements()[1]=h1.y; simdgroup_multiply_accumulate(acc[t], wf, xf, acc[t]);
                            simdgroup_load(xf, xs + xoff + 24u, BK_PAD, ulong2(0, 0), true);
                            wf.thread_elements()[0]=h1.z; wf.thread_elements()[1]=h1.w; simdgroup_multiply_accumulate(acc[t], wf, xf, acc[t]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint local_ovf = 0u;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < NT; ++t) {
            const thread auto& f = acc[t].thread_elements();
            local_ovf |= uint(((as_type<uint>(f[0]) & 0x7F800000u) == 0x7F800000u)
                            | ((as_type<uint>(f[1]) & 0x7F800000u) == 0x7F800000u));
        }
        threadgroup uint* tg_ovf = reinterpret_cast<threadgroup uint*>(smem + BM * STAGE_LD);
        const uint sg_ovf = simd_any(local_ovf != 0u) ? 1u : 0u;
        if (lane == 0u) tg_ovf[sg] = sg_ovf;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        use_fb = ((tg_ovf[0] | tg_ovf[1] | tg_ovf[2] | tg_ovf[3]) != 0u);
    }

    const uint num_blocks = num_tgs.x;
    if (!use_fb) {
        // Zero-simdgroup_store register argmax: reduce across sm=0..7 via ^2,^4,^16, then 4 SGs via smem[0..31].
        const uint m0 = sib * 2u, m1 = m0 + 1u;
        uint k0 = 0u, k1 = 0u;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < NT; ++t) {
            const uint c = sg * NR_SG + t * 8u + sm;
            if (y_col + c < p.N) {
                const thread auto& f = acc[t].thread_elements();
                if (m0 < M_eff) {
                    const ushort raw = as_type<ushort>(bfloat(f[0]));
                    if ((raw & 0x7FFFu) <= 0x7F80u) {
                        const ushort norm = (raw == 0x8000u) ? 0u : raw;
                        const ushort ord  = (norm & 0x8000u) ? ushort(~norm) : ushort(norm ^ 0x8000u);
                        k0 = max(k0, (uint(ord) << 8u) | (0xFFu - c));
                    }
                }
                if (m1 < M_eff) {
                    const ushort raw = as_type<ushort>(bfloat(f[1]));
                    if ((raw & 0x7FFFu) <= 0x7F80u) {
                        const ushort norm = (raw == 0x8000u) ? 0u : raw;
                        const ushort ord  = (norm & 0x8000u) ? ushort(~norm) : ushort(norm ^ 0x8000u);
                        k1 = max(k1, (uint(ord) << 8u) | (0xFFu - c));
                    }
                }
            }
        }
        k0 = max(k0, simd_shuffle_xor(k0, 2u));  k1 = max(k1, simd_shuffle_xor(k1, 2u));
        k0 = max(k0, simd_shuffle_xor(k0, 4u));  k1 = max(k1, simd_shuffle_xor(k1, 4u));
        k0 = max(k0, simd_shuffle_xor(k0, 16u)); k1 = max(k1, simd_shuffle_xor(k1, 16u));

        threadgroup uint* tg_k = reinterpret_cast<threadgroup uint*>(smem);
        if (sm == 0u) { tg_k[m0 * 4u + sg] = k0; tg_k[m1 * 4u + sg] = k1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < M_eff) {
            const uint bk = max(max(tg_k[lane * 4u + 0u], tg_k[lane * 4u + 1u]),
                                max(tg_k[lane * 4u + 2u], tg_k[lane * 4u + 3u]));
            const ulong idx = ulong(y_row + lane) * ulong(num_blocks) + ulong(tgid.x);
            if (bk != 0u) {
                const uint best_c = 0xFFu - (bk & 0xFFu);
                const ushort ord  = ushort(bk >> 8u);
                const ushort raw  = (ord & 0x8000u) ? ushort(ord ^ 0x8000u) : ushort(~ord);
                partial_vals[idx] = float(as_type<bfloat>(raw));
                partial_idxs[idx] = int(y_col + best_c);
            } else {
                partial_vals[idx] = as_type<float>(0xFF800000u);
                partial_idxs[idx] = -1;
            }
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    ql_qmm_fallback_fp32<BITS, 64u, BM, BN, MSB4_Q6>(
        x, w, scales, biases, p.M, p.K, p.N, Kw, Kg, y_row, y_col, tid, smem);
    #pragma unroll
    for (uint dr = 0u; dr < 2u; ++dr) {
        const uint r = sg * 2u + dr, gm = y_row + r;
        if (gm >= p.M) continue;
        uint best_key = 0u;
        #pragma unroll
        for (uint c_off = 0u; c_off < BN; c_off += 32u) {
            const uint c = c_off + lane, gn = y_col + c;
            if (gn < p.N) {
                const ushort raw = as_type<ushort>(bfloat(smem[r * STAGE_LD + c]));
                if ((raw & 0x7FFFu) <= 0x7F80u) {
                    const ushort norm = (raw == 0x8000u) ? 0u : raw;
                    const ushort ord  = (norm & 0x8000u) ? ushort(~norm) : ushort(norm ^ 0x8000u);
                    best_key = max(best_key, (uint(ord) << 8u) | (0xFFu - c));
                }
            }
        }
        best_key = simd_max(best_key);
        if (lane == 0u) {
            const ulong idx = ulong(gm) * ulong(num_blocks) + ulong(tgid.x);
            if (best_key != 0u) {
                const uint best_c = 0xFFu - (best_key & 0xFFu);
                const ushort ord  = ushort(best_key >> 8u);
                const ushort raw  = (ord & 0x8000u) ? ushort(ord ^ 0x8000u) : ushort(~ord);
                partial_vals[idx] = float(as_type<bfloat>(raw));
                partial_idxs[idx] = int(y_col + best_c);
            } else {
                partial_vals[idx] = as_type<float>(0xFF800000u);
                partial_idxs[idx] = -1;
            }
        }
    }
}

kernel void qwen4_qmm_skinny8_q6_greedy(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device int* partial_idxs [[buffer(5)]],
    constant QLinearParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 num_tgs [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup float smem[560u];
    ql_qmm_skinny8_reg_greedy_impl<6u, false>(x, w, scales, biases, partial_vals, partial_idxs, p, smem, tgid, num_tgs, sg, lane);
}

kernel void qwen4_qmm_skinny8_msb4_greedy(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device int* partial_idxs [[buffer(5)]],
    constant QLinearParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 num_tgs [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup float smem[560u];
    ql_qmm_skinny8_reg_greedy_impl<4u, true>(x, w, scales, biases, partial_vals, partial_idxs, p, smem, tgid, num_tgs, sg, lane);
}

template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false>
static inline void ql_qmm_tile(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases, device bfloat* y_base,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint out_stride, uint out_col_off, uint y_row, uint y_col, uint tile_idx, uint epilogue_flags,
    uint simd_gid, uint simd_lid, threadgroup float* smem
) {
    ql_qmm_compute_tile<BITS, GS, BM, BN, FUSED>(
        x, w, scales, biases, M, K, N, w_stride_in, g_stride_in, y_row, y_col, tile_idx, simd_gid, simd_lid, smem);
    ql_qmm_store_rows<BM, BN>(smem, y_base, M, N, out_stride, out_col_off, y_row, y_col, epilogue_flags, simd_gid * 32u + simd_lid);
}

template <uint BM, uint BN, uint BITS = 6u, bool MSB4_Q6 = false>
kernel void ql_qmm_skinny_q6_greedy(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]], device int* partial_idxs [[buffer(5)]],
    constant QLinearParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 num_tgs [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint STAGE_LD = BN + 4u, ROWS_PER_SG = BM / 4u;
    const uint y_row = tgid.y * BM, y_col = tgid.x * BN;
    if (y_row >= p.M || y_col >= p.N) return;

    threadgroup float smem[ql_half_smem_floats<BITS, BM, BN>()];
    ql_qmm_compute_tile<BITS, 64u, BM, BN, false, MSB4_Q6>(
        x, w, scales, biases, p.M, p.K, p.N, p.w_stride, p.g_stride, y_row, y_col, tgid.x, simd_gid, simd_lid, smem);

    const uint num_blocks = num_tgs.x;
    #pragma unroll
    for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
        const uint r = simd_gid * ROWS_PER_SG + dr, gm = y_row + r;
        if (gm >= p.M) continue;
        // Pack ordered BF16 value + inverted local column into one u32 so a single hardware simd_max
        // yields 0-ULP bit-exact argmax (including NaN skip, -0.0 == +0.0, and lowest-index ties).
        uint best_key = 0u;
        #pragma unroll
        for (uint c_off = 0u; c_off < BN; c_off += 32u) {
            const uint c = c_off + simd_lid, gn = y_col + c;
            if (gn < p.N) {
                const ushort raw = as_type<ushort>(bfloat(smem[r * STAGE_LD + c]));
                if ((raw & 0x7FFFu) <= 0x7F80u) {
                    const ushort norm = (raw == 0x8000u) ? 0u : raw;
                    const ushort ord = (norm & 0x8000u) ? ushort(~norm) : ushort(norm ^ 0x8000u);
                    best_key = max(best_key, (uint(ord) << 8u) | (0xFFu - c));
                }
            }
        }
        best_key = simd_max(best_key);
        if (simd_lid == 0u) {
            const ulong idx = ulong(gm) * ulong(num_blocks) + ulong(tgid.x);
            if (best_key != 0u) {
                const uint best_c = 0xFFu - (best_key & 0xFFu);
                const ushort ord = ushort(best_key >> 8u);
                const ushort raw = (ord & 0x8000u) ? ushort(ord ^ 0x8000u) : ushort(~ord);
                partial_vals[idx] = float(as_type<bfloat>(raw));
                partial_idxs[idx] = int(y_col + best_c);
            } else {
                partial_vals[idx] = as_type<float>(0xFF800000u);
                partial_idxs[idx] = -1;
            }
        }
    }
}

template [[host_name("qwen4_qmm_skinny16_q6_greedy")]] kernel void ql_qmm_skinny_q6_greedy<16u, 64u, 6u, false>(
    const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*,
    device float*, device int*, constant QLinearParams&, uint3, uint3, uint, uint);

template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false>
static inline void ql_qmm_dispatch(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases, device bfloat* y,
    uint M, uint K, uint N, uint ws, uint gs, uint stride, uint offset,
    uint row, uint col, uint tile_idx, uint flags, uint sg, uint lane, threadgroup float* smem
) {
    if (row >= M || col >= N) return;
    constexpr uint BM_TAIL8  = (BM == 32u) ? 8u  : BM;
    constexpr uint BM_TAIL16 = (BM == 32u) ? 16u : BM;
    if (BM == 32u && M - row <= 8u)       ql_qmm_tile<BITS, GS, BM_TAIL8,  BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset, row, col, tile_idx, flags, sg, lane, smem);
    else if (BM == 32u && M - row <= 16u) ql_qmm_tile<BITS, GS, BM_TAIL16, BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset, row, col, tile_idx, flags, sg, lane, smem);
    else                                  ql_qmm_tile<BITS, GS, BM,        BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset, row, col, tile_idx, flags, sg, lane, smem);
}

template <uint BITS, uint GS, uint BM, uint BN>
kernel void ql_qmm(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]], constant QLinearParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[ql_half_smem_floats<BITS, BM, BN, GS>()];
    ql_qmm_dispatch<BITS, GS, BM, BN>(
        x, w, scales, biases, y, p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u,
        tgid.y * BM, tgid.x * BN, tgid.x, p.flags, simd_gid, simd_lid, smem);
}

template <uint BM, uint BN, uint BITS = 8u>
kernel void ql_qmm_fused4(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w0 [[buffer(1)]], const device bfloat* s0 [[buffer(2)]], const device bfloat* b0 [[buffer(3)]],
    const device uint32_t* w1 [[buffer(4)]], const device bfloat* s1 [[buffer(5)]], const device bfloat* b1 [[buffer(6)]],
    const device uint32_t* w2 [[buffer(7)]], const device bfloat* s2 [[buffer(8)]], const device bfloat* b2 [[buffer(9)]],
    const device uint32_t* w3 [[buffer(10)]], const device bfloat* s3 [[buffer(11)]], const device bfloat* b3 [[buffer(12)]],
    device bfloat* y0 [[buffer(13)]], device bfloat* y1 [[buffer(14)]], device bfloat* y2 [[buffer(15)]], device bfloat* y3 [[buffer(16)]],
    constant QLinearFused4Params& p [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[ql_half_smem_floats<BITS, BM, BN, 64u>()];
    const uint y_row = tgid.y * BM;
    if (y_row >= p.M) return;

    const device uint32_t* w_sel;
    const device bfloat *s_sel, *b_sel;
    uint local_col, proj_N;
    if (!ql_select_fused4_in(tgid.x, BN, p, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3,
                             w_sel, s_sel, b_sel, local_col, proj_N)) return;
    if (local_col >= proj_N) return;

    if (BM <= 16u) {
        constexpr uint BK = ql_half_bk<BITS, BM, BN, 64u>();
        constexpr uint WORDS = ql_words_per_16<BITS>();
        if (p.K == 0u || (p.K & (BK - 1u)) != 0u) {
            const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4) * WORDS);
            const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
            ql_qmm_fallback_fp32<BITS, 64u, BM, BN, false>(
                x, w_sel, s_sel, b_sel, p.M, p.K, proj_N, Kw, Kg, y_row, local_col, simd_gid * 32u + simd_lid, smem);
            device bfloat* y_base; uint out_col, out_N, out_stride, out_col_off;
            ql_select_fused4_out(tgid.x, BN, p, y0, y1, y2, y3, y_base, out_col, out_N, out_stride, out_col_off);
            ql_qmm_store_rows<BM, BN>(smem, y_base, p.M, out_N, out_stride, out_col_off, y_row, out_col, 0u, simd_gid * 32u + simd_lid);
            return;
        }
        const uint ovf_mask = (BITS == 8u && BM == 8u && BN == 32u)
            ? ql_qmm_skinny8_q8_core<64u, false>(
                x, w_sel, s_sel, b_sel, p.M, p.K, proj_N, p.w_stride, p.g_stride,
                y_row, local_col, local_col / BN, simd_gid, simd_lid, smem)
            : (BITS == 8u && BM == 16u && BN == 32u)
            ? ql_qmm_skinny16_q8_core<64u>(
                x, w_sel, s_sel, b_sel, p.M, p.K, proj_N, p.w_stride, p.g_stride,
                y_row, local_col, local_col / BN, simd_gid, simd_lid, smem)
            : ql_qmm_compute_tile_half<BITS, 64u, BM, BN, true, false>(
                x, w_sel, s_sel, b_sel, p.M, p.K, proj_N, p.w_stride, p.g_stride,
                y_row, local_col, local_col / BN, simd_gid, simd_lid, smem);
        if (ovf_mask != 0u) {
            const device uint32_t* fw; const device bfloat *fs, *fb;
            uint fcol, fN;
            ql_select_fused4_in(tgid.x, BN, p, w0, s0, b0, w1, s1, b1, w2, s2, b2, w3, s3, b3,
                                fw, fs, fb, fcol, fN);
            const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4) * WORDS);
            const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ql_qmm_fallback_fp32<BITS, 64u, BM, BN, false>(
                x, fw, fs, fb, p.M, p.K, fN, Kw, Kg, y_row, fcol, simd_gid * 32u + simd_lid, smem, ovf_mask);
        }
        device bfloat* y_base;
        uint out_col, out_N, out_stride, out_col_off;
        ql_select_fused4_out(tgid.x, BN, p, y0, y1, y2, y3, y_base, out_col, out_N, out_stride, out_col_off);
        ql_qmm_store_rows<BM, BN>(smem, y_base, p.M, out_N, out_stride, out_col_off, y_row, out_col, 0u, simd_gid * 32u + simd_lid);
        return;
    }

    device bfloat* y_base;
    uint out_stride, out_col_off;
    ql_select_fused4_out(tgid.x, BN, p, y0, y1, y2, y3, y_base, local_col, proj_N, out_stride, out_col_off);
    ql_qmm_dispatch<BITS, 64u, BM, BN, true>(
        x, w_sel, s_sel, b_sel, y_base, p.M, p.K, proj_N, p.w_stride, p.g_stride,
        out_stride, out_col_off, y_row, local_col, tgid.x, 0u, simd_gid, simd_lid, smem);
}

#define QL_QMM(NAME, BITS, GS, BM, BN) \
    template [[host_name(#NAME)]] kernel void ql_qmm<BITS, GS, BM, BN>( \
        const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*, \
        device bfloat*, constant QLinearParams&, uint3, uint, uint);
#define QL_FUSED4(NAME, BM, BN, BITS) \
    template [[host_name(#NAME)]] kernel void ql_qmm_fused4<BM, BN, BITS>( \
        const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        device bfloat*, device bfloat*, device bfloat*, device bfloat*, \
        constant QLinearFused4Params&, uint3, uint, uint);

QL_QMM(qwen4_qmm_skinny8_q4_g64, 4, 64, 8, 32)
QL_QMM(qwen4_qmm_skinny8_q6_g64, 6, 64, 8, 32)
QL_QMM(qwen4_qmm_skinny8_q8_g64, 8, 64, 8, 32)
QL_QMM(qwen4_qmm_skinny8_q8_g128, 8, 128, 8, 32)
QL_FUSED4(qwen4_qmm_skinny8_fused4_q8_g64, 8, 32, 8)
QL_FUSED4(qwen4_qmm_skinny8_fused4_q6_g64, 8, 32, 6)
QL_FUSED4(qwen4_qmm_skinny8_fused4_q4_g64, 8, 32, 4)

QL_QMM(qwen4_qmm_skinny16_q4_g64, 4, 64, 16, 32)
QL_QMM(qwen4_qmm_skinny16_q6_g64, 6, 64, 16, 32)
QL_QMM(qwen4_qmm_skinny16_q8_g64, 8, 64, 16, 32)
QL_QMM(qwen4_qmm_skinny16_q8_g128, 8, 128, 16, 32)
QL_FUSED4(qwen4_qmm_skinny16_fused4_q8_g64, 16, 32, 8)
QL_FUSED4(qwen4_qmm_skinny16_fused4_q6_g64, 16, 32, 6)
QL_FUSED4(qwen4_qmm_skinny16_fused4_q4_g64, 16, 32, 4)

QL_QMM(qwen4_qmm_q4_g64, 4, 64, 32, 64)
QL_QMM(qwen4_qmm_q6_g64, 6, 64, 32, 64)
QL_QMM(qwen4_qmm_q8_g64, 8, 64, 32, 64)
QL_QMM(qwen4_qmm_q8_g128, 8, 128, 32, 64)
QL_FUSED4(qwen4_qmm_fused4_q8_g64, 32, 64, 8)
QL_FUSED4(qwen4_qmm_fused4_q6_g64, 32, 64, 6)
QL_FUSED4(qwen4_qmm_fused4_q4_g64, 32, 64, 4)
#undef QL_FUSED4
#undef QL_QMM

// =============================================================================
// SECTION 3B: Apple7 Native half8x8 Prefill QMM (BM=64, BN=64, BK=32, SW=4)
//             10.24 KiB TG SRAM (3 TGs/core), FP32-pipe dequant FMA (1:1 on M1 G13G)
//             and zero-spill tail-call per-band overflow rescue.
// =============================================================================

template <uint BITS, uint GS>
static __attribute__((noinline)) void ql_qmm64_fallback_masked(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    device bfloat* y_base, uint M, uint K, uint N, ulong Kw, ulong Kg,
    uint out_stride, uint out_col_off, uint m_tg, uint n_tg,
    uint epilogue_flags, uint band_mask, uint tid
) {
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    for (uint b = 0u; b < 8u; ++b) {
        if ((band_mask & (1u << b)) == 0u) continue;
        const uint m_band0 = m_tg + b * 8u;
        for (uint idx = tid; idx < 8u * 64u; idx += 128u) {
            const uint r = idx >> 6u, c = idx & 63u;
            const uint gm = m_band0 + r, gn = n_tg + c;
            if (gm >= M || gn >= N) continue;
            float sum = 0.0f;
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + ulong(gm) * K);
            const device uint32_t* wp = w + ulong(gn) * Kw;
            const device bfloat* sp = scales + ulong(gn) * Kg;
            const device bfloat* bp = biases + ulong(gn) * Kg;
            for (uint k = 0u; k < K; k += 16u) {
                const uint g = k >> GS_SH;
                float4 w0, w1, w2, w3;
                ql_dequant16_f4<BITS>(wp + ulong(k >> 4) * WORDS, float(sp[g]), float(bp[g]), w0, w1, w2, w3);
                const uint k4 = k >> 2u;
                sum += dot(float4(xp[k4 + 0u]), float4(bfloat4(w0)))
                     + dot(float4(xp[k4 + 1u]), float4(bfloat4(w1)))
                     + dot(float4(xp[k4 + 2u]), float4(bfloat4(w2)))
                     + dot(float4(xp[k4 + 3u]), float4(bfloat4(w3)));
            }
            ql_store_elem(y_base + ulong(gm) * out_stride + out_col_off + gn, sum, epilogue_flags);
        }
    }
}

template <uint BITS, uint GS>
static inline void ql_qmm64_tile(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases, device bfloat* y_base,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint out_stride, uint out_col_off, uint m_tg, uint n_tg, uint epilogue_flags,
    uint simd_gid, uint simd_lid, threadgroup half* smem_h
) {
    if (m_tg >= M || n_tg >= N) return;
    constexpr uint BK = 32u, STRIDE = 40u, TILE_SZ = 64u * STRIDE;
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    const uint tid = simd_gid * 32u + simd_lid;
    const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : (ulong(K >> 4) * WORDS);
    const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);

    if (K == 0u || (K & 31u) != 0u) {
        ql_qmm64_fallback_masked<BITS, GS>(
            x, w, scales, biases, y_base, M, K, N, Kw, Kg, out_stride, out_col_off, m_tg, n_tg, epilogue_flags, 0xFFu, tid);
        return;
    }

    threadgroup half* x_s = smem_h;
    threadgroup half* w_s = smem_h + TILE_SZ;
    const uint sg_m = (simd_gid >> 1u) * 32u, sg_n = (simd_gid & 1u) * 32u;
    const uint m_sg = m_tg + sg_m, n_sg = n_tg + sg_n;

    const uint xr0 = tid >> 2u, xc8 = (tid & 3u) << 3u;
    const uint wr = tid >> 1u, wc16 = tid & 1u;
    const uint gn = n_tg + wr;
    const bool w_ok = (gn < N);
    const ulong sr = w_ok ? ulong(gn) : 0ul;
    const device uint32_t* wp = w + sr * Kw + ulong(wc16) * WORDS;
    const device bfloat* sp = scales + sr * Kg;
    const device bfloat* bp = biases + sr * Kg;
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(w_s + wr * STRIDE + wc16 * 16u);

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint32_t pf_w[WORDS];
    float pf_sc_f = 0.0f, pf_bi_f = 0.0f;
    if (w_ok) {
        ql_load_w16_words<BITS>(wp, pf_w);
        pf_sc_f = float(sp[0]);
        pf_bi_f = float(bp[0]);
        wp += WORDS * 2ul;
    }

    for (uint k = 0u; k < K; k += BK) {
        #pragma unroll
        for (uint s = 0u; s < 2u; ++s) {
            const uint r = s * 32u + xr0;
            threadgroup half4* xd = reinterpret_cast<threadgroup half4*>(x_s + r * STRIDE + xc8);
            if (m_tg + r < M) {
                float4 f0, f1;
                q4_ld_bf16x8(x + ulong(m_tg + r) * K + k + xc8, f0, f1);
                xd[0] = half4(f0); xd[1] = half4(f1);
            } else {
                xd[0] = half4(0.0h); xd[1] = half4(0.0h);
            }
        }
        if (w_ok) {
            half4 q0, q1, q2, q3;
            ql_unpack_w16_words<BITS>(pf_w, q0, q1, q2, q3);
            wdst[0] = half4(fma(float4(q0), pf_sc_f, pf_bi_f));
            wdst[1] = half4(fma(float4(q1), pf_sc_f, pf_bi_f));
            wdst[2] = half4(fma(float4(q2), pf_sc_f, pf_bi_f));
            wdst[3] = half4(fma(float4(q3), pf_sc_f, pf_bi_f));
        } else {
            wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nk = k + BK;
        if (w_ok && nk < K) {
            ql_load_w16_words<BITS>(wp, pf_w);
            wp += WORDS * 2ul;
            if ((nk & (GS - 1u)) == 0u) {
                const uint ng = nk >> GS_SH;
                pf_sc_f = float(sp[ng]);
                pf_bi_f = float(bp[ng]);
            }
        }

        const threadgroup half* xs_sg = x_s + sg_m * STRIDE;
        const threadgroup half* ws_sg = w_s + sg_n * STRIDE;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            simdgroup_half8x8 xm[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                simdgroup_load(xm[i], xs_sg + uint(i * 8) * STRIDE + uint(c) * 8u, STRIDE);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_half8x8 wm;
                simdgroup_load(wm, ws_sg + uint(j * 8) * STRIDE + uint(c) * 8u, STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    simdgroup_multiply_accumulate(acc[i][j], xm[i], wm, acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* out_s = reinterpret_cast<threadgroup float*>(smem_h) + simd_gid * 256u;
    threadgroup uint* ovf_s = reinterpret_cast<threadgroup uint*>(smem_h) + 1024u;
    uint ovf_mask = 0u;
    for (uint im = 0u; im < 4u; ++im) {
        const uint m_row_base = m_sg + im * 8u;
        const bool sg_ok = (m_row_base < M);
        if (sg_ok) {
            simdgroup_store(acc[im][0], out_s + 0u,   8u);
            simdgroup_store(acc[im][1], out_s + 64u,  8u);
            simdgroup_store(acc[im][2], out_s + 128u, 8u);
            simdgroup_store(acc[im][3], out_s + 192u, 8u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint local_ovf = 0u;
        if (sg_ok) {
            const threadgroup uint4* ou4 = reinterpret_cast<const threadgroup uint4*>(out_s);
            const uint4 v0 = ou4[simd_lid];
            const uint4 v1 = ou4[32u + simd_lid];
            local_ovf = uint(((v0.x & 0x7F800000u) == 0x7F800000u) | ((v0.y & 0x7F800000u) == 0x7F800000u)
                           | ((v0.z & 0x7F800000u) == 0x7F800000u) | ((v0.w & 0x7F800000u) == 0x7F800000u)
                           | ((v1.x & 0x7F800000u) == 0x7F800000u) | ((v1.y & 0x7F800000u) == 0x7F800000u)
                           | ((v1.z & 0x7F800000u) == 0x7F800000u) | ((v1.w & 0x7F800000u) == 0x7F800000u));
        }
        const uint sg_ovf = simd_any(local_ovf != 0u) ? 1u : 0u;
        if (simd_lid == 0u) ovf_s[simd_gid] = sg_ovf;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint top_ovf = (ovf_s[0] | ovf_s[1]);
        const uint bot_ovf = (ovf_s[2] | ovf_s[3]);
        ovf_mask |= (top_ovf << im) | (bot_ovf << (im + 4u));
        const bool my_ovf = (((simd_gid >> 1u) == 0u) ? top_ovf : bot_ovf) != 0u;
        if (sg_ok && !my_ovf) {
            const uint m_cnt = min(8u, M - m_row_base);
            for (uint e = simd_lid; e < 64u; e += 32u) {
                const uint r = e >> 3u, c = e & 7u;
                if (r < m_cnt) {
                    device bfloat* rp = y_base + ulong(m_row_base + r) * out_stride + out_col_off + n_sg + c;
                    if (n_sg + 0u  + c < N) ql_store_elem(rp + 0u,  out_s[0u   + e], epilogue_flags);
                    if (n_sg + 8u  + c < N) ql_store_elem(rp + 8u,  out_s[64u  + e], epilogue_flags);
                    if (n_sg + 16u + c < N) ql_store_elem(rp + 16u, out_s[128u + e], epilogue_flags);
                    if (n_sg + 24u + c < N) ql_store_elem(rp + 24u, out_s[192u + e], epilogue_flags);
                }
            }
        }
        if (im < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ovf_mask != 0u) {
        ql_qmm64_fallback_masked<BITS, GS>(
            x, w, scales, biases, y_base, M, K, N, Kw, Kg, out_stride, out_col_off, m_tg, n_tg, epilogue_flags, ovf_mask, tid);
    }
}

template <uint BITS, uint GS>
kernel void ql_qmm64(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]], constant QLinearParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup half smem_h[2u * 64u * 40u]; // 10,240 B -> 3 TGs/core on Apple7
    const uint grid_n = (p.N + 63u) >> 6u, grid_m = (p.M + 63u) >> 6u;
    uint n_tile, m_tile;
    ql_swizzle_tiles(tgid.xy, grid_n, grid_m, n_tile, m_tile);
    ql_qmm64_tile<BITS, GS>(
        x, w, scales, biases, y, p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u,
        m_tile * 64u, n_tile * 64u, p.flags, simd_gid, simd_lid, smem_h);
}

template <uint BITS>
kernel void ql_qmm64_fused4(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w0 [[buffer(1)]], const device bfloat* s0 [[buffer(2)]], const device bfloat* b0 [[buffer(3)]],
    const device uint32_t* w1 [[buffer(4)]], const device bfloat* s1 [[buffer(5)]], const device bfloat* b1 [[buffer(6)]],
    const device uint32_t* w2 [[buffer(7)]], const device bfloat* s2 [[buffer(8)]], const device bfloat* b2 [[buffer(9)]],
    const device uint32_t* w3 [[buffer(10)]], const device bfloat* s3 [[buffer(11)]], const device bfloat* b3 [[buffer(12)]],
    device bfloat* y0 [[buffer(13)]], device bfloat* y1 [[buffer(14)]], device bfloat* y2 [[buffer(15)]], device bfloat* y3 [[buffer(16)]],
    constant QLinearFused4Params& p [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup half smem_h[2u * 64u * 40u]; // 10,240 B -> 3 TGs/core on Apple7
    const uint skip = (p.flags >> 12u) & 0xFu;
    const uint grid_n = (((skip & 1u) != 0u) ? 0u : ((p.N0 + 63u) >> 6u))
                      + (((skip & 2u) != 0u) ? 0u : ((p.N1 + 63u) >> 6u))
                      + (((skip & 4u) != 0u) ? 0u : ((p.N2 + 63u) >> 6u))
                      + (((skip & 8u) != 0u) ? 0u : ((p.N3 + 63u) >> 6u));
    const uint grid_m = (p.M + 63u) >> 6u;
    uint n_tile, m_tile;
    ql_swizzle_tiles(tgid.xy, grid_n, grid_m, n_tile, m_tile);
    const device uint32_t* w_sel;
    const device bfloat *s_sel, *b_sel;
    device bfloat* y_base;
    uint local_col, proj_N, out_stride, out_col_off;
    if (!ql_select_fused4(n_tile, 64u, p, w0, s0, b0, y0, w1, s1, b1, y1,
                          w2, s2, b2, y2, w3, s3, b3, y3,
                          w_sel, s_sel, b_sel, y_base, local_col, proj_N, out_stride, out_col_off)) return;
    ql_qmm64_tile<BITS, 64u>(
        x, w_sel, s_sel, b_sel, y_base, p.M, p.K, proj_N, p.w_stride, p.g_stride,
        out_stride, out_col_off, m_tile * 64u, local_col, 0u, simd_gid, simd_lid, smem_h);
}

#define QL_QMM64_FUSED4(NAME, BITS) \
    template [[host_name(#NAME)]] kernel void ql_qmm64_fused4<BITS>( \
        const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        device bfloat*, device bfloat*, device bfloat*, device bfloat*, \
        constant QLinearFused4Params&, uint3, uint, uint);
QL_QMM64_FUSED4(qwen4_qmm64_fused4_q8_g64, 8u)
QL_QMM64_FUSED4(qwen4_qmm64_fused4_q6_g64, 6u)
#undef QL_QMM64_FUSED4

#define QL_QMM64(NAME, BITS, GS) \
    template [[host_name(#NAME)]] kernel void ql_qmm64<BITS, GS>( \
        const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*, \
        device bfloat*, constant QLinearParams&, uint3, uint, uint);
QL_QMM64(qwen4_qmm64_q4_g64, 4, 64)
QL_QMM64(qwen4_qmm64_q6_g64, 6, 64)
QL_QMM64(qwen4_qmm64_q8_g64, 8, 64)
QL_QMM64(qwen4_qmm64_q8_g128, 8, 128)
#undef QL_QMM64

// =============================================================================
// SECTION 4: Fused Shared Expert SwiGLU (Q8 g128 gate_proj + up_proj)
// =============================================================================

kernel void qwen4_se_gu_swiglu_q8_g128(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* wg [[buffer(1)]], const device bfloat* sg [[buffer(2)]], const device bfloat* bg [[buffer(3)]],
    const device uint32_t* wu [[buffer(4)]], const device bfloat* su [[buffer(5)]], const device bfloat* bu [[buffer(6)]],
    device bfloat* y [[buffer(7)]], constant QLinearParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    const uint base = tgid.x * 4u + simd_gid * 2u;
    if (p.M == 0u || base >= p.N) return;

    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4) * 4ul);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 7);
    if (p.M <= 8u && p.M > 4u) {
        for (uint r = base; r < min(base + 2u, p.N); ++r) {
            const ulong wi = r * Kw, gi = r * Kg;
            q4_shared_dual<8u, true>(x, wg + wi, sg + gi, bg + gi, wu + wi, su + gi, bu + gi,
                                     y + r, p.M, p.K, p.N, simd_lid, (p.flags & 1u) != 0u);
        }
        return;
    }
    for (uint m = 0u; m < p.M; m += 4u) {
        for (uint r = base; r < min(base + 2u, p.N); ++r) {
            const ulong wi = r * Kw, gi = r * Kg;
            q4_shared_dual<4u, true>(x + ulong(m) * p.K, wg + wi, sg + gi, bg + gi, wu + wi, su + gi, bu + gi,
                                     y + ulong(m) * p.N + r, p.M - m, p.K, p.N, simd_lid, (p.flags & 1u) != 0u);
        }
    }
}

#pragma clang fp contract(off)
static inline void ql_se_swiglu_store_rows(
    threadgroup float* stage_g, threadgroup float* stage_u, device bfloat* y,
    uint M, uint N, uint y_row, uint y_col, uint acc_flag, uint bm_rows, uint tid
) {
    constexpr uint STAGE_LD = 36u;
    const uint c_base = (tid & 7u) << 2, r_base = tid >> 3, gn = y_col + c_base;
    if (gn >= N) return;
    const bool aligned4 = ((N & 3u) == 0u);
    for (uint rp = 0u; rp < bm_rows; rp += 16u) {
        const uint r = r_base + rp, gm = y_row + r;
        if (r >= bm_rows || gm >= M) continue;
        const uint off = r * STAGE_LD + c_base;
        device bfloat* yp = y + ulong(gm) * ulong(N) + gn;
        if (gn + 4u <= N) {
            const float4 gv = float4(bfloat4(*reinterpret_cast<const threadgroup float4*>(stage_g + off)));
            const float4 uv = float4(bfloat4(*reinterpret_cast<const threadgroup float4*>(stage_u + off)));
            const float4 outv = float4(
                float(q4_silu_bf16(bfloat(gv.x))) * uv.x, float(q4_silu_bf16(bfloat(gv.y))) * uv.y,
                float(q4_silu_bf16(bfloat(gv.z))) * uv.z, float(q4_silu_bf16(bfloat(gv.w))) * uv.w
            );
            ql_store_vec4(yp, outv, acc_flag, aligned4);
        } else {
            for (uint j = 0u; j < N - gn; ++j)
                ql_store_elem(yp + j, float(q4_silu_bf16(bfloat(stage_g[off + j]))) * float(bfloat(stage_u[off + j])), acc_flag);
        }
    }
}

template <uint BM_EFF>
static __attribute__((noinline)) void ql_se_gu_swiglu_fallback_fp32(
    const device bfloat* x,
    const device uint32_t* wg, const device bfloat* sg, const device bfloat* bg,
    const device uint32_t* wu, const device bfloat* su, const device bfloat* bu,
    uint M, uint K, uint N, ulong Kw, ulong Kg, uint y_row, uint y_col, uint tid,
    threadgroup float* stage_g, threadgroup float* stage_u
) {
    constexpr uint BN = 32u, STAGE_LD = 36u;
    for (uint idx = tid; idx < BM_EFF * BN; idx += 128u) {
        const uint r = idx / BN, c = idx % BN;
        const uint gm = y_row + r, gn = y_col + c;
        float sum_g = 0.0f, sum_u = 0.0f;
        if (gm < M && gn < N) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + ulong(gm) * K);
            const device uint32_t* wgp = wg + ulong(gn) * Kw;
            const device uint32_t* wup = wu + ulong(gn) * Kw;
            const device bfloat* sgp = sg + ulong(gn) * Kg;
            const device bfloat* bgp = bg + ulong(gn) * Kg;
            const device bfloat* sup = su + ulong(gn) * Kg;
            const device bfloat* bup = bu + ulong(gn) * Kg;
            for (uint k = 0u; k < K; k += 16u) {
                const uint g = k >> 7u, k4 = k >> 2u;
                const float4 x0 = float4(xp[k4 + 0u]), x1 = float4(xp[k4 + 1u]);
                const float4 x2 = float4(xp[k4 + 2u]), x3 = float4(xp[k4 + 3u]);
                float4 g0, g1, g2, g3, u0, u1, u2, u3;
                ql_dequant16_f4<8u>(wgp + ulong(k >> 4) * 4ul, float(sgp[g]), float(bgp[g]), g0, g1, g2, g3);
                ql_dequant16_f4<8u>(wup + ulong(k >> 4) * 4ul, float(sup[g]), float(bup[g]), u0, u1, u2, u3);
                sum_g += dot(x0, float4(bfloat4(g0))) + dot(x1, float4(bfloat4(g1)))
                       + dot(x2, float4(bfloat4(g2))) + dot(x3, float4(bfloat4(g3)));
                sum_u += dot(x0, float4(bfloat4(u0))) + dot(x1, float4(bfloat4(u1)))
                       + dot(x2, float4(bfloat4(u2))) + dot(x3, float4(bfloat4(u3)));
            }
        }
        stage_g[r * STAGE_LD + c] = sum_g;
        stage_u[r * STAGE_LD + c] = sum_u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint BM_EFF>
static inline void ql_se_gu_swiglu_tile(
    const device bfloat* x,
    const device uint32_t* wg, const device bfloat* sg, const device bfloat* bg,
    const device uint32_t* wu, const device bfloat* su, const device bfloat* bu,
    const device uint32_t* w_src, const device bfloat* s_src, const device bfloat* b_src,
    device bfloat* y, constant QLinearParams& p,
    uint y_row, uint y_col, uint wr, uint wk0, uint gn_w, bool is_up,
    ulong Kw, ulong Kg, uint simd_gid, uint simd_lid, uint tid,
    threadgroup float* smem
) {
    constexpr uint BN = 32u, BK = 64u, BK_PAD = 72u, STAGE_LD = 36u;
    constexpr uint TM = (BM_EFF == 8u) ? 1u : 2u;
    constexpr uint TN = (BM_EFF == 8u) ? 1u : 2u;

    threadgroup float* stage_g = smem;
    threadgroup float* stage_u = smem + BM_EFF * STAGE_LD;
    if (p.K == 0u || (p.K & 63u) != 0u) {
        ql_se_gu_swiglu_fallback_fp32<BM_EFF>(
            x, wg, sg, bg, wu, su, bu, p.M, p.K, p.N, Kw, Kg, y_row, y_col, tid, stage_g, stage_u);
        ql_se_swiglu_store_rows(stage_g, stage_u, y, p.M, p.N, y_row, y_col, p.flags & 1u, BM_EFF, tid);
        return;
    }

    threadgroup half* Xs  = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* Wgs = Xs + BM_EFF * BK_PAD;
    threadgroup half* Wus = Wgs + BN * BK_PAD;
    threadgroup half* wbuf = is_up ? Wus : Wgs;

    const uint sg_m = (BM_EFF == 8u) ? 0u : ((simd_gid >> 1) * 16u);
    const uint sg_n = (BM_EFF == 8u) ? (simd_gid * 8u) : ((simd_gid & 1u) * 16u);
    const uint xr   = (BM_EFF == 8u) ? (tid >> 4) : (tid >> 2);
    const uint xc   = (BM_EFF == 8u) ? ((tid & 15u) << 2) : ((tid & 3u) << 4);
    const uint gm_x = y_row + xr;
    const uint gm_s = min(gm_x, p.M - 1u), gn_s = min(gn_w, p.N - 1u);
    const ushort xm = (gm_x < p.M) ? ushort(0xFFFFu) : ushort(0u);
    const ushort wm = (gn_w < p.N) ? ushort(0xFFFFu) : ushort(0u);

    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk0);
    const device ushort* x_row   = reinterpret_cast<const device ushort*>(x + ulong(gm_s) * ulong(p.K) + xc);
    const device uint32_t* w_row = w_src + ulong(gn_s) * Kw;
    const device ushort* s_row   = reinterpret_cast<const device ushort*>(s_src + ulong(gn_s) * Kg);
    const device ushort* b_row   = reinterpret_cast<const device ushort*>(b_src + ulong(gn_s) * Kg);

    simdgroup_float8x8 acc_g[TM][TN], acc_u[TM][TN];
    float2 g_run[TM][TN] = {}, u_run[TM][TN] = {};
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn) {
            acc_g[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    const uint part = (BM_EFF == 32u) ? ql_partition_width<128u>(p.M, p.N, p.K) : p.K;
    uint boundary = part;

    ushort2 pf_sb = ushort2(s_row[0], b_row[0]) & wm;
    const device uint32_t* wp0 = w_row + ulong(wk0 >> 4) * 4ul;
    uint4 pf_w0 = *reinterpret_cast<const device uint4*>(wp0);
    uint4 pf_w1 = *reinterpret_cast<const device uint4*>(wp0 + 4u);

    for (uint k = 0u; k < p.K; k += BK) {
        if (BM_EFF == 32u) {
            const device uint4* xsrc8 = reinterpret_cast<const device uint4*>(x_row + k);
            const uint xm32 = (gm_x < p.M) ? 0xFFFFFFFFu : 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                float4 f0, f1;
                q4_uint4_to_f32x2(xsrc8[j] & xm32, f0, f1);
                xdst[j * 2u + 0u] = half4(f0);
                xdst[j * 2u + 1u] = half4(f1);
            }
        } else {
            const device ushort4* xsrc = reinterpret_cast<const device ushort4*>(x_row + k);
            xdst[0] = half4(q4_u16x4_to_f4(xsrc[0] & xm));
        }

        const float2 sbf = as_type<float2>(uint2(pf_sb) << 16u);
        const float pf_sc = sbf.x, pf_bi = sbf.y;
        half4 q0, q1, q2, q3;
        ql_unpack16_q8_h4_words(pf_w0.x, pf_w0.y, pf_w0.z, pf_w0.w, q0, q1, q2, q3);
        wdst[0] = half4(bfloat4(fma(float4(q0), pf_sc, pf_bi)));
        wdst[1] = half4(bfloat4(fma(float4(q1), pf_sc, pf_bi)));
        wdst[2] = half4(bfloat4(fma(float4(q2), pf_sc, pf_bi)));
        wdst[3] = half4(bfloat4(fma(float4(q3), pf_sc, pf_bi)));
        ql_unpack16_q8_h4_words(pf_w1.x, pf_w1.y, pf_w1.z, pf_w1.w, q0, q1, q2, q3);
        wdst[4] = half4(bfloat4(fma(float4(q0), pf_sc, pf_bi)));
        wdst[5] = half4(bfloat4(fma(float4(q1), pf_sc, pf_bi)));
        wdst[6] = half4(bfloat4(fma(float4(q2), pf_sc, pf_bi)));
        wdst[7] = half4(bfloat4(fma(float4(q3), pf_sc, pf_bi)));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nk = k + BK;
        if (nk < p.K) {
            if ((nk & 127u) == 0u) {
                const uint ng = nk >> 7u;
                pf_sb = ushort2(s_row[ng], b_row[ng]) & wm;
            }
            const device uint32_t* wpn = w_row + ulong((nk + wk0) >> 4) * 4ul;
            pf_w0 = *reinterpret_cast<const device uint4*>(wpn);
            pf_w1 = *reinterpret_cast<const device uint4*>(wpn + 4u);
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a[TM];
            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < TM; ++tm)
                simdgroup_load(a[tm], Xs + (sg_m + tm * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
            #pragma clang loop unroll(full)
            for (uint tn = 0u; tn < TN; ++tn) {
                simdgroup_half8x8 bg_m, bu_m;
                simdgroup_load(bg_m, Wgs + (sg_n + tn * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(bu_m, Wus + (sg_n + tn * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint tm = 0u; tm < TM; ++tm) {
                    simdgroup_multiply_accumulate(acc_g[tm][tn], a[tm], bg_m, acc_g[tm][tn]);
                    simdgroup_multiply_accumulate(acc_u[tm][tn], a[tm], bu_m, acc_u[tm][tn]);
                }
            }
        }
        if (BM_EFF == 32u && part < p.K && k + BK == boundary) {
            boundary += part;
            #pragma unroll
            for (uint tm = 0u; tm < TM; ++tm)
                #pragma unroll
                for (uint tn = 0u; tn < TN; ++tn) {
                    thread auto& g_frag = acc_g[tm][tn].thread_elements();
                    thread auto& u_frag = acc_u[tm][tn].thread_elements();
                    g_run[tm][tn] += float2(g_frag[0], g_frag[1]);
                    u_run[tm][tn] += float2(u_frag[0], u_frag[1]);
                    g_frag[0] = (k + BK == p.K) ? g_run[tm][tn].x : 0.0f;
                    g_frag[1] = (k + BK == p.K) ? g_run[tm][tn].y : 0.0f;
                    u_frag[0] = (k + BK == p.K) ? u_run[tm][tn].x : 0.0f;
                    u_frag[1] = (k + BK == p.K) ? u_run[tm][tn].y : 0.0f;
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn) {
            const uint off = (sg_m + tm * 8u) * STAGE_LD + (sg_n + tn * 8u);
            simdgroup_store(acc_g[tm][tn], stage_g + off, STAGE_LD, ulong2(0, 0), false);
            simdgroup_store(acc_u[tm][tn], stage_u + off, STAGE_LD, ulong2(0, 0), false);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Zero-overhead post-loop raw-IEEE exponent check (immune to MTLMathModeFast nnan/ninf).
    const threadgroup uint* g_u = reinterpret_cast<const threadgroup uint*>(stage_g);
    const threadgroup uint* u_u = reinterpret_cast<const threadgroup uint*>(stage_u);
    uint local_ovf = 0u;
    constexpr uint VEC_CNT = (BM_EFF * BN) >> 2u;
    constexpr uint BN4 = BN >> 2u;
    #pragma clang loop unroll(full)
    for (uint idx4 = tid; idx4 < VEC_CNT; idx4 += 128u) {
        const uint off = (idx4 / BN4) * STAGE_LD + ((idx4 % BN4) << 2u);
        const uint4 vg = *reinterpret_cast<const threadgroup uint4*>(g_u + off);
        const uint4 vu = *reinterpret_cast<const threadgroup uint4*>(u_u + off);
        local_ovf |= uint(((vg.x & 0x7F800000u) == 0x7F800000u) | ((vg.y & 0x7F800000u) == 0x7F800000u)
                        | ((vg.z & 0x7F800000u) == 0x7F800000u) | ((vg.w & 0x7F800000u) == 0x7F800000u)
                        | ((vu.x & 0x7F800000u) == 0x7F800000u) | ((vu.y & 0x7F800000u) == 0x7F800000u)
                        | ((vu.z & 0x7F800000u) == 0x7F800000u) | ((vu.w & 0x7F800000u) == 0x7F800000u));
    }
    threadgroup uint* tg_ovf_arr = reinterpret_cast<threadgroup uint*>(smem + 2u * BM_EFF * STAGE_LD);
    const uint sg_ovf = simd_any(local_ovf != 0u) ? 1u : 0u;
    if (simd_lid == 0u) tg_ovf_arr[simd_gid] = sg_ovf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_ovf_arr[0] | tg_ovf_arr[1] | tg_ovf_arr[2] | tg_ovf_arr[3]) != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ql_se_gu_swiglu_fallback_fp32<BM_EFF>(
            x, wg, sg, bg, wu, su, bu, p.M, p.K, p.N, Kw, Kg, y_row, y_col, tid, stage_g, stage_u);
    }
    ql_se_swiglu_store_rows(stage_g, stage_u, y, p.M, p.N, y_row, y_col, p.flags & 1u, BM_EFF, tid);
}

kernel void qwen4_se_gu_swiglu_qmm_q8_g128(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* wg [[buffer(1)]], const device bfloat* sg [[buffer(2)]], const device bfloat* bg [[buffer(3)]],
    const device uint32_t* wu [[buffer(4)]], const device bfloat* su [[buffer(5)]], const device bfloat* bu [[buffer(6)]],
    device bfloat* y [[buffer(7)]], constant QLinearParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    const uint y_row = tgid.y * 32u, y_col = tgid.x * 32u;
    if (y_row >= p.M || y_col >= p.N) return;

    threadgroup float smem[3456u];
    const uint tid = simd_gid * 32u + simd_lid;
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4) * 4ul);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 7u);
    const bool is_up = (tid >= 64u);
    const uint local_t = tid & 63u, wr = local_t >> 1, wk0 = (local_t & 1u) << 5, gn_w = y_col + wr;
    const device uint32_t* w_src = is_up ? wu : wg;
    const device bfloat *s_src = is_up ? su : sg, *b_src = is_up ? bu : bg;

    if (p.M - y_row <= 8u) {
        ql_se_gu_swiglu_tile<8u>(x, wg, sg, bg, wu, su, bu, w_src, s_src, b_src, y, p, y_row, y_col, wr, wk0, gn_w, is_up,
                                 Kw, Kg, simd_gid, simd_lid, tid, smem);
    } else {
        ql_se_gu_swiglu_tile<32u>(x, wg, sg, bg, wu, su, bu, w_src, s_src, b_src, y, p, y_row, y_col, wr, wk0, gn_w, is_up,
                                  Kw, Kg, simd_gid, simd_lid, tid, smem);
    }
}

// =============================================================================
// SECTION 5: Q6 -> MSB-4 Repacker (`qwen4_head_pack_msb4`)
//   Stores upper 4 bits (hi = q >> 2) in standard Q4_g64 layout (1,024 B/row).
//   All M=1..8 block-pruned exact MSB-4+Q6 head kernels live in `embed_ple_mtp.metal`.
// =============================================================================

kernel void qwen4_head_pack_msb4(
    const device uint* w [[buffer(0)]], device uint2* packed [[buffer(1)]],
    constant uint4& p [[buffer(2)]], uint id [[thread_position_in_grid]]
) {
    if (id >= p.x) return;
    const ulong base = ulong(id) * 3ul;
    const uint w0 = w[base], w1 = w[base + 1ul], w2 = w[base + 2ul];
    const uint p0 = ((w0 >>  2u) & 0xFu)
                  | (((w0 >>  8u) & 0xFu) <<  4u)
                  | (((w0 >> 14u) & 0xFu) <<  8u)
                  | (((w0 >> 20u) & 0xFu) << 12u)
                  | (((w0 >> 26u) & 0xFu) << 16u)
                  | (( w1         & 0xFu) << 20u)
                  | (((w1 >>  6u) & 0xFu) << 24u)
                  | (((w1 >> 12u) & 0xFu) << 28u);
    const uint p1 = ((w1 >> 18u) & 0xFu)
                  | (((w1 >> 24u) & 0xFu) <<  4u)
                  | ((((w1 >> 30u) | (w2 << 2u)) & 0xFu) <<  8u)
                  | (((w2 >>  4u) & 0xFu) << 12u)
                  | (((w2 >> 10u) & 0xFu) << 16u)
                  | (((w2 >> 16u) & 0xFu) << 20u)
                  | (((w2 >> 22u) & 0xFu) << 24u)
                  | (((w2 >> 28u) & 0xFu) << 28u);
    packed[id] = uint2(p0, p1);
}
