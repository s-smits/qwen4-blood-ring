// =============================================================================
// qlinear.metal — Apple7 (M1) Tuned Standalone Metal 3.2 Quantized Linear Kernels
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

static inline void ql_unpack16_q6_h4_words(
    uint w0, uint w1, uint w2,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
) {
    const ushort s0 = ushort(w0), s1 = ushort(w0 >> 16u);
    const ushort s2 = ushort(w1), s3 = ushort(w1 >> 16u);
    const ushort s4 = ushort(w2), s5 = ushort(w2 >> 16u);
    const ushort4 u0 = ushort4(s0, s0 >> 6u, (s0 >> 12u) | (s1 << 4u), s1 >> 2u) & 63u;
    const ushort4 u1 = ushort4(s1 >> 8u, (s1 >> 14u) | (s2 << 2u), s2 >> 4u, s2 >> 10u) & 63u;
    const ushort4 u2 = ushort4(s3, s3 >> 6u, (s3 >> 12u) | (s4 << 4u), s4 >> 2u) & 63u;
    const ushort4 u3 = ushort4(s4 >> 8u, (s4 >> 14u) | (s5 << 2u), s5 >> 4u, s5 >> 10u) & 63u;
    o0 = as_type<half4>(u0 | 0x6400u) - 1024.0h;
    o1 = as_type<half4>(u1 | 0x6400u) - 1024.0h;
    o2 = as_type<half4>(u2 | 0x6400u) - 1024.0h;
    o3 = as_type<half4>(u3 | 0x6400u) - 1024.0h;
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
        ql_unpack16_q6_h4_words(w[0], w[1], w[2], o0, o1, o2, o3);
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
static inline void ql_dequant16_to_tg_bfloat4(const device uint32_t* w, float sc, float bi, threadgroup bfloat4* dst) {
    float4 f0, f1, f2, f3;
    ql_dequant16_f4<BITS>(w, sc, bi, f0, f1, f2, f3);
    dst[0] = bfloat4(f0);
    dst[1] = bfloat4(f1);
    dst[2] = bfloat4(f2);
    dst[3] = bfloat4(f3);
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
    ql_unpack16_q6_h4_words(src[0], src[1], src[2], o0, o1, o2, o3);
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

// Shared 4-way projection selector for both QMV and QMM fused4 kernels.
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
    const uint c0 = (p.N0 + unit_size - 1u) / unit_size;
    const uint c1 = (p.N1 + unit_size - 1u) / unit_size;
    const uint c2 = (p.N2 + unit_size - 1u) / unit_size;
    const uint c3 = (p.N3 + unit_size - 1u) / unit_size;
    device bfloat* y_sel;
    uint global_off;
    if (unit_idx < c0) {
        w_sel = w0;
        s_sel = s0;
        b_sel = b0;
        y_sel = y0;
        local_off = unit_idx * unit_size;
        proj_N = p.N0;
        global_off = 0u;
    } else if (unit_idx < c0 + c1) {
        w_sel = w1;
        s_sel = s1;
        b_sel = b1;
        y_sel = y1;
        local_off = (unit_idx - c0) * unit_size;
        proj_N = p.N1;
        global_off = p.N0;
    } else if (unit_idx < c0 + c1 + c2) {
        w_sel = w2;
        s_sel = s2;
        b_sel = b2;
        y_sel = y2;
        local_off = (unit_idx - c0 - c1) * unit_size;
        proj_N = p.N2;
        global_off = p.N0 + p.N1;
    } else if (unit_idx < c0 + c1 + c2 + c3) {
        w_sel = w3;
        s_sel = s3;
        b_sel = b3;
        y_sel = y3;
        local_off = (unit_idx - c0 - c1 - c2) * unit_size;
        proj_N = p.N3;
        global_off = p.N0 + p.N1 + p.N2;
    } else {
        return false;
    }
    const bool split_out = (p.flags & 1u) != 0u;
    const uint n_total = (p.n_total != 0u) ? p.n_total : (p.N0 + p.N1 + p.N2 + p.N3);
    y_base = split_out ? y_sel : y0;
    out_stride = split_out ? proj_N : n_total;
    out_col_off = split_out ? 0u : global_off;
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
        const float sa = float(s0_base[g]), ba = float(b0_base[g]);
        const float sc = float(s0_base[Kg_c + g]), bc = float(b0_base[Kg_c + g]);
        half4 wa0, wa1, wa2, wa3, wc0, wc1, wc2, wc3;
        ql_unpack16_h4<BITS>(w0_base + kw,        wa0, wa1, wa2, wa3);
        ql_unpack16_h4<BITS>(w0_base + Kw_c + kw, wc0, wc1, wc2, wc3);

        const device bfloat* xk = x + k + lk;
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            if (r && r >= M_rem) continue;
            const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(xk + r * K);
            const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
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

    if ((BITS == 8u || BITS == 4u) && M >= 2u && M <= 4u && valid_r == 4u) {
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
// SECTION 2: Zero-Copy Fused 4-Output Q8 g64 Projection (Decode/Verify QMV)
// =============================================================================

kernel void qwen4_qmv_fused4_q8_g64(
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

    ql_qmv_dispatch<8u, 64u>(
        x, w_sel, s_sel, b_sel, y_base, p.M, p.K, proj_N, p.w_stride, p.g_stride,
        out_stride, out_col_off, local_row, p.flags & Q4_INDEPENDENT_ROWS, simd_lid);
}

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
template <uint BITS, uint GS, uint BM, uint BN>
static __attribute__((noinline)) void ql_qmm_fallback_fp32(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    uint M, uint K, uint N, ulong Kw, ulong Kg,
    uint y_row, uint y_col, uint tid, threadgroup float* smem
) {
    constexpr uint STAGE_LD = BN + 4u;
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint r = idx / BN, c = idx % BN;
        const uint gm = y_row + r, gn = y_col + c;
        float sum = 0.0f;
        if (gm < M && gn < N) {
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
        }
        smem[r * STAGE_LD + c] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint BITS, uint BM, uint BN>
static inline constexpr uint ql_half_bk() {
    // Only Q8 skinny8 (BM=8, BN=32) uses BK=128 (10,880 B -> 3 TGs/core on Apple7);
    // BM=16 BN=32 stays at BK=64 (6,912 B -> 4 TGs/core, avoiding Apple7 2-TG occupancy drop).
    return (BM == 8u && BN == 32u && BITS == 8u) ? 128u : 64u;
}

template <uint BITS, uint BM, uint BN>
static inline constexpr uint ql_half_smem_floats() {
    if (BM == 16u && BN == 64u) return (BM + BN) * 34u;
    return (BM + BN) * ((ql_half_bk<BITS, BM, BN>() + 8u) / 2u);
}

// Native Apple7 simdgroup_half8x8 tile for BM=8/16.
// Fully branchless clamped+masked K-loop, vectorized uint4 loads, software-prefetched weights,
// and zero-overhead post-loop FP16 overflow/NaN/Inf detection via accumulator exponent bitmask.
template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false>
static inline bool ql_qmm_compute_tile_half(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint y_row, uint y_col, uint simd_gid, uint simd_lid, threadgroup float* smem
) {
    constexpr uint BK = ql_half_bk<BITS, BM, BN>();
    constexpr uint BK_PAD = (BM == 16u && BN == 64u) ? (BK + 4u) : (BK + 8u);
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

    constexpr uint SG_ROWS = BM == 32u ? 2u : 1u;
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
        if (BITS == 6u && W_CHUNKS == 2u) {
            ql_load_w32_q6_words(wp0, pf_w);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < W_CHUNKS; ++j)
                ql_load_w16_words<BITS>(wp0 + j * WORDS, pf_w + j * WORDS);
        }
    }

    const uint k_last = (K >= BK) ? (K - BK) : 0u;
    for (uint k = 0u; k < K; k += BK) {
        if ((X_PER_LANE & 7u) == 0u) {
            const device uint4* xsrc8 = reinterpret_cast<const device uint4*>(x_row + k);
            const uint xm32 = ((xw_mask & 1u) != 0u) ? 0xFFFFFFFFu : 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < X_PER_LANE / 8u; ++j) {
                float4 f0, f1;
                q4_uint4_to_f32x2(xsrc8[j] & xm32, f0, f1);
                xdst[j * 2u + 0u] = half4(f0);
                xdst[j * 2u + 1u] = half4(f1);
            }
        } else {
            const device ushort4* xsrc = reinterpret_cast<const device ushort4*>(x_row + k);
            const ushort xm = ushort(xw_mask);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < X_PER_LANE / 4u; ++j) {
                const ushort4 raw = xsrc[j] & xm;
                xdst[j] = half4(q4_u16x4_to_f4(raw));
            }
        }

        const float2 sbf = as_type<float2>(uint2(pf_sb) << 16u);
        const float pf_sc = sbf.x, pf_bi = sbf.y;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < W_CHUNKS; ++j) {
            half4 q0, q1, q2, q3;
            ql_unpack_w16_words<BITS>(pf_w + j * WORDS, q0, q1, q2, q3);
            if (BM <= 16u) {
                wdst[j * 4u + 0u] = half4(fma(float4(q0), pf_sc, pf_bi));
                wdst[j * 4u + 1u] = half4(fma(float4(q1), pf_sc, pf_bi));
                wdst[j * 4u + 2u] = half4(fma(float4(q2), pf_sc, pf_bi));
                wdst[j * 4u + 3u] = half4(fma(float4(q3), pf_sc, pf_bi));
            } else {
                wdst[j * 4u + 0u] = ql_f4_rne_bf16_to_h4(fma(float4(q0), pf_sc, pf_bi));
                wdst[j * 4u + 1u] = ql_f4_rne_bf16_to_h4(fma(float4(q1), pf_sc, pf_bi));
                wdst[j * 4u + 2u] = ql_f4_rne_bf16_to_h4(fma(float4(q2), pf_sc, pf_bi));
                wdst[j * 4u + 3u] = ql_f4_rne_bf16_to_h4(fma(float4(q3), pf_sc, pf_bi));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nk = k + BK;
        const uint nk_s = min(nk, k_last);
        {
            const uint ng = (nk_s + wc) >> GS_SH;
            const ushort wm = ushort(xw_mask >> 16u);
            pf_sb = ushort2(s_row[ng], b_row[ng]) & wm;
            const device uint32_t* wpn = w_row + ulong((nk_s + wc) >> 4) * WORDS;
            if (BITS == 6u && W_CHUNKS == 2u) {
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
        if (MAY_SPLIT_K && part < K && nk == next_boundary) {
            next_boundary += part;
            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < TM; ++tm)
                #pragma clang loop unroll(full)
                for (uint tn = 0u; tn < TN; ++tn) {
                    thread auto& frag = acc[tm][tn].thread_elements();
                    running[tm][tn] += float2(frag[0], frag[1]);
                    frag[0] = nk == K ? running[tm][tn].x : 0.0f;
                    frag[1] = nk == K ? running[tm][tn].y : 0.0f;
                }
        }
    }

    // Store accumulators first, then inspect raw IEEE-754 exponent bits in TG memory (immune to
    // MTLMathModeFast nnan/ninf SSA constant-folding) with zero hot-loop ALU or register overhead.
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn)
            simdgroup_store(acc[tm][tn], smem + (sg_m + tm * 8u) * STAGE_LD + sg_n + tn * 8u,
                            STAGE_LD, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup uint* smem_u = reinterpret_cast<const threadgroup uint*>(smem);
    uint local_ovf = 0u;
    #pragma clang loop unroll(full)
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint r = idx / BN, c = idx % BN;
        local_ovf |= uint((smem_u[r * STAGE_LD + c] & 0x7F800000u) == 0x7F800000u);
    }
    threadgroup uint* tg_ovf_arr = reinterpret_cast<threadgroup uint*>(smem + BM * STAGE_LD);
    const uint sg_ovf = simd_any(local_ovf != 0u) ? 1u : 0u;
    if (simd_lid == 0u) tg_ovf_arr[simd_gid] = sg_ovf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_ovf_arr[0] | tg_ovf_arr[1] | tg_ovf_arr[2] | tg_ovf_arr[3]) != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (BM <= 16u) {
            ql_qmm_fallback_fp32<BITS, GS, BM, BN>(x, w, scales, biases, M, K, N, Kw, Kg, y_row, y_col, tid, smem);
            return true;
        }
        return false;
    }
    return true;
}

template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false>
static inline void ql_qmm_compute_tile(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint y_row, uint y_col, uint simd_gid, uint simd_lid, threadgroup float* smem
) {
    {
        constexpr uint BK = ql_half_bk<BITS, BM, BN>();
        if (K == 0u || (K & (BK - 1u)) != 0u) {
            constexpr uint WORDS = ql_words_per_16<BITS>();
            constexpr uint GS_SH = ql_gs_shift<GS>();
            const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : (ulong(K >> 4) * WORDS);
            const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);
            ql_qmm_fallback_fp32<BITS, GS, BM, BN>(
                x, w, scales, biases, M, K, N, Kw, Kg, y_row, y_col, simd_gid * 32u + simd_lid, smem);
            return;
        }
        if (ql_qmm_compute_tile_half<BITS, GS, BM, BN, FUSED>(
                x, w, scales, biases, M, K, N, w_stride_in, g_stride_in, y_row, y_col, simd_gid, simd_lid, smem)) {
            return;
        }
        if (BM <= 16u) return;
    }

    constexpr uint BK = 64u, BK_PAD = BK + 8u, STAGE_LD = BN + 4u;
    constexpr uint WORDS = ql_words_per_16<BITS>(), GS_SH = ql_gs_shift<GS>();
    constexpr uint X_PER_LANE = BM * BK / 128u, W_PER_LANE = BN * BK / 128u;
    static_assert(BM * STAGE_LD <= (BM + BN) * BK_PAD / 2u, "output tile exceeds input storage");

    const uint tid = simd_gid * 32u + simd_lid;
    const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : (ulong(K >> 4) * WORDS);
    const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);
    threadgroup bfloat* Xs = reinterpret_cast<threadgroup bfloat*>(smem);
    threadgroup bfloat* Ws = Xs + BM * BK_PAD;
    const uint xr = tid / (BK / X_PER_LANE), xc = (tid * X_PER_LANE) % BK;
    const uint wr = tid / (BK / W_PER_LANE), wc = (tid * W_PER_LANE) % BK;
    threadgroup bfloat4* xdst = reinterpret_cast<threadgroup bfloat4*>(Xs + xr * BK_PAD + xc);
    threadgroup bfloat4* wdst = reinterpret_cast<threadgroup bfloat4*>(Ws + wr * BK_PAD + wc);
    const uint gm = y_row + xr, gn = y_col + wr;

    constexpr uint SG_ROWS = BM == 32u ? 2u : 1u;
    constexpr uint TM = BM / (8u * SG_ROWS), TN = BN / (8u * (4u / SG_ROWS));
    const uint sg_m = (simd_gid / (4u / SG_ROWS)) * (TM * 8u);
    const uint sg_n = (simd_gid % (4u / SG_ROWS)) * (TN * 8u);
    const uint part = (BITS == 8u && !FUSED) ? ql_partition_width<GS>(M, N, K) : K;
    uint next_boundary = part;
    simdgroup_float8x8 acc[TM][TN];
    float2 running[TM][TN] = {};
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn)
            acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0u; k < K; k += BK) {
        if (gm < M) {
            const device bfloat4* src = reinterpret_cast<const device bfloat4*>(x + ulong(gm) * K + k + xc);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < X_PER_LANE / 4u; ++j) xdst[j] = src[j];
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < X_PER_LANE / 4u; ++j) xdst[j] = bfloat4(bfloat(0.0f));
        }
        if (gn < N) {
            const ulong g = ulong(gn) * Kg + (k >> GS_SH);
            const float sc = float(scales[g]), bi = float(biases[g]);
            const device uint32_t* wp = w + ulong(gn) * Kw + ulong((k + wc) >> 4) * WORDS;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < W_PER_LANE / 16u; ++j)
                ql_dequant16_to_tg_bfloat4<BITS>(wp + j * WORDS, sc, bi, wdst + j * 4u);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < W_PER_LANE / 4u; ++j) wdst[j] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a[TM];
            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < TM; ++tm)
                simdgroup_load(a[tm], Xs + (sg_m + tm * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
            #pragma clang loop unroll(full)
            for (uint tn = 0u; tn < TN; ++tn) {
                simdgroup_matrix<bfloat, 8, 8> b;
                simdgroup_load(b, Ws + (sg_n + tn * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint tm = 0u; tm < TM; ++tm)
                    simdgroup_multiply_accumulate(acc[tm][tn], a[tm], b, acc[tm][tn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part < K && k + BK == next_boundary) {
            next_boundary += part;
            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < TM; ++tm)
                #pragma clang loop unroll(full)
                for (uint tn = 0u; tn < TN; ++tn) {
                    thread auto& frag = acc[tm][tn].thread_elements();
                    running[tm][tn] += float2(frag[0], frag[1]);
                    frag[0] = k + BK == K ? running[tm][tn].x : 0.0f;
                    frag[1] = k + BK == K ? running[tm][tn].y : 0.0f;
                }
        }
    }

    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn)
            simdgroup_store(acc[tm][tn], smem + (sg_m + tm * 8u) * STAGE_LD + sg_n + tn * 8u,
                            STAGE_LD, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false>
static inline void ql_qmm_tile(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases, device bfloat* y_base,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint out_stride, uint out_col_off, uint y_row, uint y_col, uint epilogue_flags,
    uint simd_gid, uint simd_lid, threadgroup float* smem
) {
    ql_qmm_compute_tile<BITS, GS, BM, BN, FUSED>(
        x, w, scales, biases, M, K, N, w_stride_in, g_stride_in, y_row, y_col, simd_gid, simd_lid, smem);
    ql_qmm_store_rows<BM, BN>(smem, y_base, M, N, out_stride, out_col_off, y_row, y_col, epilogue_flags, simd_gid * 32u + simd_lid);
}

template <uint BM, uint BN>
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

    threadgroup float smem[ql_half_smem_floats<6u, BM, BN>()];
    ql_qmm_compute_tile<6u, 64u, BM, BN, false>(
        x, w, scales, biases, p.M, p.K, p.N, p.w_stride, p.g_stride, y_row, y_col, simd_gid, simd_lid, smem);

    const uint num_blocks = num_tgs.x;
    #pragma unroll
    for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
        const uint r = simd_gid * ROWS_PER_SG + dr, gm = y_row + r;
        if (gm >= p.M) continue;
        float bv = 0.0f;
        int bi = -1;
        #pragma unroll
        for (uint c_off = 0u; c_off < BN; c_off += 32u) {
            const uint c = c_off + simd_lid, gn = y_col + c;
            if (gn < p.N) ql_argmax_update(float(bfloat(smem[r * STAGE_LD + c])), int(gn), bv, bi);
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const int   oi = simd_shuffle_xor(bi, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        if (simd_lid == 0u) {
            const ulong idx = ulong(gm) * ulong(num_blocks) + ulong(tgid.x);
            partial_vals[idx] = (bi >= 0) ? bv : as_type<float>(0xFF800000u);
            partial_idxs[idx] = bi;
        }
    }
}

template [[host_name("qwen4_qmm_skinny8_q6_greedy")]] kernel void ql_qmm_skinny_q6_greedy<8u, 32u>(
    const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*,
    device float*, device int*, constant QLinearParams&, uint3, uint3, uint, uint);
template [[host_name("qwen4_qmm_skinny16_q6_greedy")]] kernel void ql_qmm_skinny_q6_greedy<16u, 32u>(
    const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*,
    device float*, device int*, constant QLinearParams&, uint3, uint3, uint, uint);

template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false>
static inline void ql_qmm_dispatch(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases, device bfloat* y,
    uint M, uint K, uint N, uint ws, uint gs, uint stride, uint offset,
    uint row, uint col, uint flags, uint sg, uint lane, threadgroup float* smem
) {
    if (row >= M || col >= N) return;
    constexpr uint BM_TAIL8  = (BM == 32u) ? 8u  : BM;
    constexpr uint BM_TAIL16 = (BM == 32u) ? 16u : BM;
    if (BM == 32u && M - row <= 8u)       ql_qmm_tile<BITS, GS, BM_TAIL8,  BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset, row, col, flags, sg, lane, smem);
    else if (BM == 32u && M - row <= 16u) ql_qmm_tile<BITS, GS, BM_TAIL16, BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset, row, col, flags, sg, lane, smem);
    else                                  ql_qmm_tile<BITS, GS, BM,        BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset, row, col, flags, sg, lane, smem);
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
    threadgroup float smem[ql_half_smem_floats<BITS, BM, BN>()];
    ql_qmm_dispatch<BITS, GS, BM, BN>(
        x, w, scales, biases, y, p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u,
        tgid.y * BM, tgid.x * BN, p.flags, simd_gid, simd_lid, smem);
}

template <uint BM, uint BN>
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
    threadgroup float smem[ql_half_smem_floats<8u, BM, BN>()];
    const device uint32_t* w_sel;
    const device bfloat *s_sel, *b_sel;
    device bfloat* y_base;
    uint local_col, proj_N, out_stride, out_col_off;
    if (!ql_select_fused4(tgid.x, BN, p, w0, s0, b0, y0, w1, s1, b1, y1,
                          w2, s2, b2, y2, w3, s3, b3, y3,
                          w_sel, s_sel, b_sel, y_base, local_col, proj_N, out_stride, out_col_off)) return;

    ql_qmm_dispatch<8u, 64u, BM, BN, true>(
        x, w_sel, s_sel, b_sel, y_base, p.M, p.K, proj_N, p.w_stride, p.g_stride,
        out_stride, out_col_off, tgid.y * BM, local_col, 0u, simd_gid, simd_lid, smem);
}

#define QL_QMM(NAME, BITS, GS, BM, BN) \
    template [[host_name(#NAME)]] kernel void ql_qmm<BITS, GS, BM, BN>( \
        const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*, \
        device bfloat*, constant QLinearParams&, uint3, uint, uint);
#define QL_FUSED4(NAME, BM, BN) \
    template [[host_name(#NAME)]] kernel void ql_qmm_fused4<BM, BN>( \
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
QL_FUSED4(qwen4_qmm_skinny8_fused4_q8_g64, 8, 32)

QL_QMM(qwen4_qmm_skinny16_q4_g64, 4, 64, 16, 32)
QL_QMM(qwen4_qmm_skinny16_q6_g64, 6, 64, 16, 32)
QL_QMM(qwen4_qmm_skinny16_q8_g64, 8, 64, 16, 32)
QL_QMM(qwen4_qmm_skinny16_q8_g128, 8, 128, 16, 32)
QL_FUSED4(qwen4_qmm_skinny16_fused4_q8_g64, 16, 32)

QL_QMM(qwen4_qmm_q4_g64, 4, 64, 32, 64)
QL_QMM(qwen4_qmm_q6_g64, 6, 64, 32, 64)
QL_QMM(qwen4_qmm_q8_g64, 8, 64, 32, 64)
QL_QMM(qwen4_qmm_q8_g128, 8, 128, 32, 64)
QL_FUSED4(qwen4_qmm_fused4_q8_g64, 32, 64)
#undef QL_FUSED4
#undef QL_QMM

// =============================================================================
// SECTION 3B: Apple7 Native half8x8 Prefill QMM (BM=64, BN=64, BK=32, SW=4)
//             10.24 KiB TG SRAM (3 TGs/core), 2x-rate FP16-pipe dequant (sc*64)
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

    const uint xr0 = tid >> 3u, xc4 = (tid & 7u) * 4u;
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

    for (uint k = 0u; k < K; k += BK) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r = s * 16u + xr0;
            reinterpret_cast<threadgroup half4*>(x_s + r * STRIDE + xc4)[0] =
                (m_tg + r < M) ? half4(q4_ld_bf16x4(x + ulong(m_tg + r) * K + k + xc4)) : half4(0.0h);
        }
        if (w_ok) {
            const uint g = k >> GS_SH;
            const half sc_h = half(float(sp[g]) * 64.0f), bi_h = half(float(bp[g]) * 64.0f);
            uint32_t w_raw[WORDS];
            ql_load_w16_words<BITS>(wp, w_raw);
            half4 q0, q1, q2, q3;
            ql_unpack_w16_words<BITS>(w_raw, q0, q1, q2, q3);
            wdst[0] = fma(q0, sc_h, bi_h);
            wdst[1] = fma(q1, sc_h, bi_h);
            wdst[2] = fma(q2, sc_h, bi_h);
            wdst[3] = fma(q3, sc_h, bi_h);
            wp += WORDS * 2ul;
        } else {
            wdst[0] = half4(0.0h); wdst[1] = half4(0.0h); wdst[2] = half4(0.0h); wdst[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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
            const threadgroup uint* ou = reinterpret_cast<const threadgroup uint*>(out_s);
            for (uint e = simd_lid; e < 64u; e += 32u) {
                local_ovf |= uint((ou[0u + e] & 0x7F800000u) == 0x7F800000u)
                           | uint((ou[64u + e] & 0x7F800000u) == 0x7F800000u)
                           | uint((ou[128u + e] & 0x7F800000u) == 0x7F800000u)
                           | uint((ou[192u + e] & 0x7F800000u) == 0x7F800000u);
            }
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
                    if (n_sg + 0u  + c < N) ql_store_elem(rp + 0u,  out_s[0u   + e] * 0.015625f, epilogue_flags);
                    if (n_sg + 8u  + c < N) ql_store_elem(rp + 8u,  out_s[64u  + e] * 0.015625f, epilogue_flags);
                    if (n_sg + 16u + c < N) ql_store_elem(rp + 16u, out_s[128u + e] * 0.015625f, epilogue_flags);
                    if (n_sg + 24u + c < N) ql_store_elem(rp + 24u, out_s[192u + e] * 0.015625f, epilogue_flags);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

kernel void qwen4_qmm64_fused4_q8_g64(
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
    const uint grid_n = ((p.N0 + 63u) >> 6u) + ((p.N1 + 63u) >> 6u) + ((p.N2 + 63u) >> 6u) + ((p.N3 + 63u) >> 6u);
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
    ql_qmm64_tile<8u, 64u>(
        x, w_sel, s_sel, b_sel, y_base, p.M, p.K, proj_N, p.w_stride, p.g_stride,
        out_stride, out_col_off, m_tile * 64u, local_col, 0u, simd_gid, simd_lid, smem_h);
}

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
    constexpr uint X_V4 = (BM_EFF == 8u) ? 1u : 4u;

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
    const uint k_last = p.K - BK;

    ushort2 pf_sb = ushort2(s_row[0], b_row[0]) & wm;
    const device uint32_t* wp0 = w_row + ulong(wk0 >> 4) * 4ul;
    uint4 pf_w0 = *reinterpret_cast<const device uint4*>(wp0);
    uint4 pf_w1 = *reinterpret_cast<const device uint4*>(wp0 + 4u);

    for (uint k = 0u; k < p.K; k += BK) {
        const device ushort4* xsrc = reinterpret_cast<const device ushort4*>(x_row + k);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < X_V4; ++j) {
            xdst[j] = half4(q4_u16x4_to_f4(xsrc[j] & xm));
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

        const uint nk = min(k + BK, k_last);
        const uint ng = nk >> 7u;
        pf_sb = ushort2(s_row[ng], b_row[ng]) & wm;
        const device uint32_t* wpn = w_row + ulong((nk + wk0) >> 4) * 4ul;
        pf_w0 = *reinterpret_cast<const device uint4*>(wpn);
        pf_w1 = *reinterpret_cast<const device uint4*>(wpn + 4u);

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
    #pragma clang loop unroll(full)
    for (uint idx = tid; idx < BM_EFF * BN; idx += 128u) {
        const uint off = (idx / BN) * STAGE_LD + (idx % BN);
        local_ovf |= uint((g_u[off] & 0x7F800000u) == 0x7F800000u)
                   | uint((u_u[off] & 0x7F800000u) == 0x7F800000u);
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
// SECTION 5: Exact MSB-4 + Q6-Refine Multi-Row Accelerator for 248,320 Q6 Head
// =============================================================================
// Stores upper 4 bits (hi = q >> 2) in standard Q4_g64 layout (1,024 B/row = 254.3 MB,
// -31% DRAM vs Q6 and -31.8 MB vs 5,5,4,4). For q = 4*hi + lo (lo in 0..3):
//   y_mid = sum_g (4*s_g * dot(x, hi) + (b_g + 1.5*s_g) * sum(x))
//   |y - y_mid| <= sum_g (1.5 * |s_g| * sum(|x|) + fp_guard_g)
// Multi-row M=1..4 (FP32 QMV), M=5..8 (half8x8 MMA 8x32x128), M=9..16 (half8x8 MMA 16x16x128),
// followed by exact Q6 seed + filter + refine for 0-ULP bit-exact greedy argmax.

constant constexpr uint QL_HEAD_VOCAB = 248320u;

static inline uint ql_f32_to_ordered_u32(float v) {
    const uint u = as_type<uint>((v == 0.0f) ? 0.0f : v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static inline float ql_ordered_u32_to_f32(uint o) {
    const uint u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return as_type<float>(u);
}

static inline bfloat ql_f32_to_bf16_ceil(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) >= 0x7F800000u) {
        return as_type<bfloat>(ushort((u == 0xFF800000u) ? 0xFF80u : 0x7F80u));
    }
    if ((u & 0x80000000u) == 0u) u = (u + 0xFFFFu) & 0xFFFF0000u;
    else                         u = u & 0xFFFF0000u;
    return as_type<bfloat>(ushort(u >> 16u));
}

static inline bfloat ql_bf16_pos_inf() {
    return as_type<bfloat>(ushort(0x7F80u));
}

// Packs Q6_g64 weights (3 uint32 / 16 weights) -> standard Q4_g64 MSB-4 (1 uint2 / 16 weights).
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

static inline float qwen4_head_value(const device bfloat* x, const device uint* w, const device bfloat* s,
                                     const device bfloat* b, uint row, uint lane) {
    const uint lk = lane << 4u;
    const device uint* wr = w + ulong(row) * 384ul + lane * 3u;
    const device bfloat* sr = s + ulong(row) * 32ul;
    const device bfloat* br = b + ulong(row) * 32ul;
    float a = 0.0f;
    for (uint k = 0u; k < 2048u; k += 512u) {
        const uint g = (k + lk) >> 6u;
        const ulong kw = ulong(k >> 4u) * 3ul;
        const float sa = float(sr[g]), ba = float(br[g]);
        half4 w0, w1, w2, w3;
        ql_unpack16_q6_h4_words(wr[kw], wr[kw + 1ul], wr[kw + 2ul], w0, w1, w2, w3);
        const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + k + lk);
        const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float sx = (xs.x + xs.y) + (xs.z + xs.w);
        const float da = dot(x0, float4(w0)) + dot(x1, float4(w1)) + dot(x2, float4(w2)) + dot(x3, float4(w3));
        a = fma(sa, da, fma(ba, sx, a));
    }
    return float(bfloat(simd_sum(a)));
}

static inline void qwen4_head_value_pair(
    const device bfloat* x, const device uint* w, const device bfloat* s, const device bfloat* b,
    uint row0, uint row1, uint lane, thread float& v0, thread float& v1
) {
    const uint lk = lane << 4u;
    const device uint* w0r = w + ulong(row0) * 384ul + lane * 3u;
    const device uint* w1r = w + ulong(row1) * 384ul + lane * 3u;
    const device bfloat* s0r = s + ulong(row0) * 32ul;
    const device bfloat* b0r = b + ulong(row0) * 32ul;
    const device bfloat* s1r = s + ulong(row1) * 32ul;
    const device bfloat* b1r = b + ulong(row1) * 32ul;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = 0u; k < 2048u; k += 512u) {
        const uint g = (k + lk) >> 6u;
        const ulong kw = ulong(k >> 4u) * 3ul;
        const float sa0 = float(s0r[g]), ba0 = float(b0r[g]);
        const float sa1 = float(s1r[g]), ba1 = float(b1r[g]);
        half4 wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
        ql_unpack16_q6_h4_words(w0r[kw], w0r[kw + 1ul], w0r[kw + 2ul], wa0, wa1, wa2, wa3);
        ql_unpack16_q6_h4_words(w1r[kw], w1r[kw + 1ul], w1r[kw + 2ul], wb0, wb1, wb2, wb3);
        const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + k + lk);
        const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float sx = (xs.x + xs.y) + (xs.z + xs.w);
        const float d0 = dot(x0, float4(wa0)) + dot(x1, float4(wa1)) + dot(x2, float4(wa2)) + dot(x3, float4(wa3));
        const float d1 = dot(x0, float4(wb0)) + dot(x1, float4(wb1)) + dot(x2, float4(wb2)) + dot(x3, float4(wb3));
        a0 = fma(sa0, d0, fma(ba0, sx, a0));
        a1 = fma(sa1, d1, fma(ba1, sx, a1));
    }
    v0 = float(bfloat(simd_sum(a0)));
    v1 = float(bfloat(simd_sum(a1)));
}

// Per-row activation prep for MSB-4 coarse bounds (1 simdgroup = 32 groups of 64 per row).
// p.x = M, p.y = use_mma (0 for FP32 QMV M=1, 1 for half8x8 MMA M=2..16).
// When use_mma != 0, sx_out stores ax_eff[g * 16 + r] = 1540 * dx_g + ax_g (2 KiB, 1 cache line/group).
kernel void qwen4_head_prep_x_msb4(
    const device bfloat* x [[buffer(0)]],
    device float* sx_out [[buffer(1)]],
    device float2* es_eb_out [[buffer(2)]],
    device float* guard_out [[buffer(3)]],
    device uint* threshold [[buffer(4)]],
    device uint* count [[buffer(5)]],
    device uint* seed_keys [[buffer(6)]],
    constant uint4& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = tgid.y, M = p.x;
    if (r >= M) return;
    const bool use_mma = (p.y != 0u);
    const uint ovf_thresh = use_mma ? 0x477FE000u : 0x78000000u; // > 65504.0f (MMA) or >= ~1e34 (QMV)

    if (lane == 0u) {
        threshold[r] = 0u;
        count[r] = 0u;
    }
    if (!use_mma) {
        seed_keys[ulong(r) * 64ul + lane]       = 0u;
        seed_keys[ulong(r) * 64ul + lane + 32u] = 0u;
    }

    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + ulong(r) * 2048ul + ulong(lane) * 64ul);
    float sx = 0.0f, ax = 0.0f, dx = 0.0f;
    uint bad_lane = 0u;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const float4 v = float4(xr[i]);
        const float4 av = abs(v);
        const uint4 au = as_type<uint4>(av);
        bad_lane |= uint((au.x > ovf_thresh) | (au.y > ovf_thresh) | (au.z > ovf_thresh) | (au.w > ovf_thresh));
        sx += (v.x + v.y) + (v.z + v.w);
        ax += (av.x + av.y) + (av.z + av.w);
        if (use_mma) {
            const float4 dv = abs(float4(half4(v)) - v);
            dx += (dv.x + dv.y) + (dv.z + dv.w);
        }
    }
    // Guard against MTL_MATH_MODE_FAST FTZ on tiny normal BF16 activations where 0.0005f * ax < FLT_MIN.
    bad_lane |= uint(ax > 0.0f && as_type<uint>(ax) < 0x06000000u);
    if (use_mma) {
        sx_out[ulong(lane) * 16ul + r] = fma(840.0f, dx, ax);
        device half4* xh_dst = reinterpret_cast<device half4*>(es_eb_out) + ulong(r) * 512ul + ulong(lane) * 16ul;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) xh_dst[i] = half4(float4(xr[i]));
        if (r == 0u) {
            for (uint rr = M; rr < 16u; ++rr) {
                sx_out[ulong(lane) * 16ul + rr] = 0.0f;
                device half4* xh_z = reinterpret_cast<device half4*>(es_eb_out) + ulong(rr) * 512ul + ulong(lane) * 16ul;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) xh_z[i] = half4(0.0h);
            }
        }
    } else {
        const ulong g_idx = ulong(r) * 32ul + lane;
        sx_out[g_idx] = sx;
        es_eb_out[g_idx] = float2(1.51f * ax, 0.0005f * ax);
    }

    const float tot_ax = simd_sum(ax);
    const bool any_bad = simd_any(bad_lane != 0u) || (as_type<uint>(tot_ax) >= 0x78000000u);
    if (lane == 0u) {
        guard_out[r] = any_bad ? as_type<float>(0x7F800000u)
                               : (use_mma ? fma(tot_ax, 2e-6f, 1e-5f) : fma(tot_ax, 5.9604645e-8f, 1e-6f));
        if (use_mma && r == 0u) {
            for (uint rr = M; rr < 16u; ++rr) guard_out[rr] = 0.0f;
        }
    }
}

// Fast streaming FP32 QMV coarse over MSB-4 (M = 1..4). Grid=(256,1,1), TG=(32,4,1).
template <uint M>
kernel void ql_head_coarse_msb4_qmv(
    const device bfloat* x [[buffer(0)]],
    const device float* sx_in [[buffer(1)]],
    const device float2* es_eb_in [[buffer(2)]],
    const device float* guard_in [[buffer(3)]],
    const device uint2* w_msb4 [[buffer(4)]],
    const device bfloat* s [[buffer(5)]],
    const device bfloat* b [[buffer(6)]],
    device bfloat* ub [[buffer(7)]],
    device atomic_uint* seed_keys [[buffer(8)]],
    constant uint4& p [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)p;
    constexpr uint RPS = (M == 1u) ? 4u : 2u;
    threadgroup float tg_bv[M][4u];
    threadgroup uint  tg_bi[M][4u];

    const uint i = group * 4u + sg;
    const bool grp_lead = (lane & 3u) == 0u;
    const uint lk = lane << 4u;

    float best[M];
    uint  bestID[M];
    float gd_r[M];
    #pragma unroll
    for (uint r = 0u; r < M; ++r) {
        best[r]   = 0.0f;
        bestID[r] = 0xFFFFFFFFu;
        gd_r[r]   = guard_in[r];
    }

    for (uint row = i * RPS; row < QL_HEAD_VOCAB; row += 1024u * RPS) {
        float a[M][RPS] = {}, e[M][RPS] = {};
        for (uint k = 0u; k < 2048u; k += 512u) {
            const uint g = (k + lk) >> 6u;
            const uint blk = (k + lk) >> 4u;
            float s_v[RPS], b_v[RPS];
            half4 q0[RPS], q1[RPS], q2[RPS], q3[RPS];
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < RPS; ++t) {
                const uint r_id = row + t;
                q4_q4_unpack16_swar(w_msb4[ulong(r_id) * 128ul + blk], q0[t], q1[t], q2[t], q3[t]);
                const ulong g_off = ulong(r_id) * 32ul + g;
                s_v[t] = float(s[g_off]);
                b_v[t] = float(b[g_off]);
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < M; ++r) {
                const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + ulong(r) * 2048ul + k + lk);
                const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
                const float  sx_g = grp_lead ? sx_in[ulong(r) * 32ul + g] : 0.0f;
                const float2 ee_g = grp_lead ? es_eb_in[ulong(r) * 32ul + g] : float2(0.0f);
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < RPS; ++t) {
                    const float d = dot(x0, float4(q0[t])) + dot(x1, float4(q1[t]))
                                  + dot(x2, float4(q2[t])) + dot(x3, float4(q3[t]));
                    a[r][t] = fma(s_v[t], 4.0f * d, a[r][t]);
                    if (grp_lead) {
                        a[r][t] = fma(s_v[t], 1.5f * sx_g, fma(b_v[t], sx_g, a[r][t]));
                        e[r][t] = fma(ee_g.x, abs(s_v[t]), fma(ee_g.y, abs(b_v[t]), e[r][t]));
                    }
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < M; ++r) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < RPS; ++t) {
                const float v = simd_sum(a[r][t]), err = simd_sum(e[r][t]);
                if (lane == 0u) {
                    const bool bad = ((as_type<uint>(gd_r[r]) & 0x7F800000u) == 0x7F800000u)
                                  || ((as_type<uint>(v) & 0x7F800000u) == 0x7F800000u)
                                  || (as_type<uint>(err) >= as_type<uint>(1e28f));
                    ub[ulong(r) * QL_HEAD_VOCAB + row + t] = bad ? ql_bf16_pos_inf() : ql_f32_to_bf16_ceil(v + err + gd_r[r]);
                    if (!bad && (bestID[r] == 0xFFFFFFFFu || v > best[r])) { best[r] = v; bestID[r] = row + t; }
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < M; ++r) { tg_bv[r][sg] = best[r]; tg_bi[r][sg] = bestID[r]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float bv = tg_bv[lane][0u];
        uint  bi = tg_bi[lane][0u];
        #pragma clang loop unroll(full)
        for (uint s_i = 1u; s_i < 4u; ++s_i) {
            const uint ci = tg_bi[lane][s_i];
            if (ci != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || tg_bv[lane][s_i] > bv)) {
                bv = tg_bv[lane][s_i];
                bi = ci;
            }
        }
        if (bi != 0xFFFFFFFFu && (as_type<uint>(bv) & 0x7FFFFFFFu) < 0x7F800000u) {
            const uint key = ((ql_f32_to_ordered_u32(bv) >> 18u) << 18u) | bi;
            atomic_fetch_max_explicit(seed_keys + ulong(lane) * 64ul + (group & 63u), key, memory_order_relaxed);
        }
    }
}

#define QL_HEAD_MSB4_QMV(NAME, M) \
    template [[host_name(#NAME)]] kernel void ql_head_coarse_msb4_qmv<M>( \
        const device bfloat*, const device float*, const device float2*, const device float*, \
        const device uint2*, const device bfloat*, const device bfloat*, device bfloat*, \
        device atomic_uint*, constant uint4&, uint, uint, uint);
QL_HEAD_MSB4_QMV(qwen4_head_coarse_msb4_qmv_m1, 1u)
#undef QL_HEAD_MSB4_QMV

// Native Apple7 simdgroup_half8x8 MSB-4 coarse kernel:
// - Pre-converted x_half[16, 2048] copied into TG Xs via raw uint4/ushort4 loads (ZERO BF16->FP16 convs!).
// - Native half4 affine dequant (fma(q, half(4*s), half(b+1.5*s))), 2x ALU rate vs float4.
// - Inline FP32 error bound accumulation during K-loop (ZERO epilogue scale/bias re-reads).
// - Tile-major ub[tile32][r][0..31] coalesced 64B bursts + ZERO-atomic per-tile seed keys.
template <uint BM, uint BN, uint BK, uint SG_ROWS>
kernel void ql_head_coarse_msb4_mma(
    const device half* x_half [[buffer(0)]],
    const device float* ax_eff [[buffer(1)]],
    const device float* guard_in [[buffer(2)]],
    const device uint2* w_msb4 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    device bfloat* ub [[buffer(6)]],
    device uint* tg_seed_keys [[buffer(7)]],
    constant uint4& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 num_tgs [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BK_PAD = (BN == 64u) ? (BK + 4u) : (BK + 8u);
    constexpr uint STAGE_LD = BN + 4u;
    constexpr uint X_PER_LANE = BM * BK / 128u;   // 4 (8x64) or 8 (8x128 / 16x64)
    constexpr uint W_PER_LANE = BN * BK / 128u;   // 16 (32x64) or 32 (32x128 / 64x64)
    constexpr uint W_CHUNKS   = W_PER_LANE / 16u; // 1 or 2
    constexpr uint TM         = BM / (8u * SG_ROWS);
    constexpr uint TN         = BN / (8u * (4u / SG_ROWS));
    constexpr uint TPC        = BK / W_PER_LANE;  // threads per weight column: 4 (32x64/32x128) or 2 (64x64)
    constexpr uint Q_STRIDE   = (BK == 64u) ? TPC : 2u;
    constexpr uint ROWS_PER_Q = BM / Q_STRIDE;

    const uint M = p.x;
    const uint y_col = tgid.x * BN;
    if (M == 0u || y_col >= QL_HEAD_VOCAB) return;

    alignas(16) threadgroup float smem[(BM + BN) * (BK_PAD / 2u)];
    threadgroup half* Xs = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* Ws = Xs + BM * BK_PAD;

    const uint tid = simd_gid * 32u + simd_lid;
    const uint xr = tid / (BK / X_PER_LANE), xc = (tid * X_PER_LANE) % BK;
    const uint wr = tid / TPC, q = tid % TPC, wc = q * W_PER_LANE;
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wc);
    const uint gn_s = y_col + wr;

    const uint sg_m = (simd_gid / (4u / SG_ROWS)) * (TM * 8u);
    const uint sg_n = (simd_gid % (4u / SG_ROWS)) * (TN * 8u);
    simdgroup_float8x8 acc[TM][TN];
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn)
            acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float err[ROWS_PER_Q] = {};
    uint  w_bad = 0u;
    const uint q_base = (BK == 64u) ? q : (q & 1u);

    const device half*   x_row = x_half + ulong(xr) * 2048ul + xc;
    const device uint2*  w_row = w_msb4 + ulong(gn_s) * 128ul + ulong(wc >> 4u);
    const device ushort* s_row = reinterpret_cast<const device ushort*>(scales + ulong(gn_s) * 32ul);
    const device ushort* b_row = reinterpret_cast<const device ushort*>(biases + ulong(gn_s) * 32ul);

    uint2 pf_w[W_CHUNKS];
    ushort2 pf_sb = ushort2(s_row[wc >> 6u], b_row[wc >> 6u]);
    if (W_CHUNKS == 2u) {
        const uint4 v4 = *reinterpret_cast<const device uint4*>(w_row);
        pf_w[0] = v4.xy; pf_w[1] = v4.zw;
    } else {
        pf_w[0] = w_row[0];
    }

    for (uint k = 0u; k < 2048u; k += BK) {
        if (X_PER_LANE == 8u) {
            *reinterpret_cast<threadgroup uint4*>(xdst) = *reinterpret_cast<const device uint4*>(x_row + k);
        } else {
            *reinterpret_cast<threadgroup uint2*>(xdst) = *reinterpret_cast<const device uint2*>(x_row + k);
        }

        const float2 sbf = as_type<float2>(uint2(pf_sb) << 16u);
        const float as = abs(sbf.x), ab = abs(sbf.y);
        w_bad |= uint(as_type<uint>(fma(62.0f, as, ab)) > 0x477FE000u);
        const float w_err = fma(1.58f, as, 0.0012f * ab);
        const device float* ax_g = ax_eff + ulong((k + wc) >> 6u) * 16ul;
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < ROWS_PER_Q; ++rr) {
            err[rr] = fma(ax_g[q_base + rr * Q_STRIDE], w_err, err[rr]);
        }

        const half hs4 = half(4.0f * sbf.x);
        const half hb4 = half(fma(1.5f, sbf.x, sbf.y));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < W_CHUNKS; ++j) {
            half4 q0, q1, q2, q3;
            q4_q4_unpack16_swar(pf_w[j], q0, q1, q2, q3);
            wdst[j * 4u + 0u] = fma(q0, hs4, hb4);
            wdst[j * 4u + 1u] = fma(q1, hs4, hb4);
            wdst[j * 4u + 2u] = fma(q2, hs4, hb4);
            wdst[j * 4u + 3u] = fma(q3, hs4, hb4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nk = min(k + BK, 2048u - BK);
        const uint ng = (nk + wc) >> 6u;
        pf_sb = ushort2(s_row[ng], b_row[ng]);
        const device uint2* wpn = w_row + ulong(nk >> 4u);
        if (W_CHUNKS == 2u) {
            const uint4 v4 = *reinterpret_cast<const device uint4*>(wpn);
            pf_w[0] = v4.xy; pf_w[1] = v4.zw;
        } else {
            pf_w[0] = wpn[0];
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a_m[TM];
            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < TM; ++tm)
                simdgroup_load(a_m[tm], Xs + (sg_m + tm * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
            #pragma clang loop unroll(full)
            for (uint tn = 0u; tn < TN; ++tn) {
                simdgroup_half8x8 b_m;
                simdgroup_load(b_m, Ws + (sg_n + tn * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint tm = 0u; tm < TM; ++tm)
                    simdgroup_multiply_accumulate(acc[tm][tn], a_m[tm], b_m, acc[tm][tn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (BK == 128u) {
        w_bad |= simd_shuffle_xor(w_bad, 2u);
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < ROWS_PER_Q; ++rr) err[rr] += simd_shuffle_xor(err[rr], 2u);
    }

    constexpr uint UB_LD = BN + 2u;
    threadgroup float*  smem_y  = smem;
    threadgroup bfloat* smem_ub = reinterpret_cast<threadgroup bfloat*>(smem + BM * STAGE_LD);
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn)
            simdgroup_store(acc[tm][tn], smem_y + (sg_m + tm * 8u) * STAGE_LD + sg_n + tn * 8u, STAGE_LD, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (BK == 64u || q < 2u) {
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < ROWS_PER_Q; ++rr) {
            const uint r = q_base + rr * Q_STRIDE;
            if (r < M) {
                const float y_mid = smem_y[r * STAGE_LD + wr];
                const float gd    = guard_in[r];
                const bool bad = (w_bad != 0u)
                              || ((as_type<uint>(y_mid) & 0x7F800000u) == 0x7F800000u)
                              || ((as_type<uint>(gd) & 0x7F800000u) == 0x7F800000u)
                              || (as_type<uint>(err[rr]) >= as_type<uint>(1e28f));
                smem_ub[r * UB_LD + wr] = bad ? ql_bf16_pos_inf() : ql_f32_to_bf16_ceil(y_mid + err[rr] + gd);
                if (bad) smem_y[r * STAGE_LD + wr] = as_type<float>(0x7FC00000u);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_tile32 = y_col >> 5u;
    for (uint r = simd_gid; r < M; r += 4u) {
        float v = 0.0f;
        uint id = 0xFFFFFFFFu;
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < BN / 32u; ++sub) {
            const uint c = sub * 32u + simd_lid;
            const ulong tile_ub_base = ulong(base_tile32 + sub) * ulong(M) * 32ul;
            ub[tile_ub_base + ulong(r) * 32ul + simd_lid] = smem_ub[r * UB_LD + c];
            const float cv = smem_y[r * STAGE_LD + c];
            const uint cid = ((as_type<uint>(cv) & 0x7F800000u) != 0x7F800000u) ? (y_col + c) : 0xFFFFFFFFu;
            if (cid != 0xFFFFFFFFu && (id == 0xFFFFFFFFu || cv > v || (cv == v && cid < id))) { v = cv; id = cid; }
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(v, off);
            const uint  oi = simd_shuffle_xor(id, off);
            if (oi != 0xFFFFFFFFu && (id == 0xFFFFFFFFu || ov > v || (ov == v && oi < id))) { v = ov; id = oi; }
        }
        if (simd_lid == 0u) {
            const uint key = (id != 0xFFFFFFFFu) ? (((ql_f32_to_ordered_u32(v) >> 18u) << 18u) | id) : 0u;
            tg_seed_keys[ulong(tgid.x) * 16ul + ulong(r)] = key;
        }
    }
    (void)num_tgs;
}

template [[host_name("qwen4_head_coarse_msb4_m8")]] kernel void ql_head_coarse_msb4_mma<8u, 32u, 128u, 1u>(
    const device half*, const device float*, const device float*, const device uint2*,
    const device bfloat*, const device bfloat*, device bfloat*, device uint*,
    constant uint4&, uint3, uint3, uint, uint);
template [[host_name("qwen4_head_coarse_msb4_m16")]] kernel void ql_head_coarse_msb4_mma<16u, 32u, 64u, 1u>(
    const device half*, const device float*, const device float*, const device uint2*,
    const device bfloat*, const device bfloat*, device bfloat*, device uint*,
    constant uint4&, uint3, uint3, uint, uint);

static inline void qwen4_head_value_multi4(
    const device bfloat* x, const device uint* w, const device bfloat* s, const device bfloat* b,
    uint row, uint nr, uint r0, uint r1, uint r2, uint r3, uint lane,
    thread float& v0, thread float& v1, thread float& v2, thread float& v3
) {
    const uint lk = lane << 4u;
    const device uint* wr = w + ulong(row) * 384ul + lane * 3u;
    const device bfloat* sr = s + ulong(row) * 32ul;
    const device bfloat* br = b + ulong(row) * 32ul;
    const device bfloat* x0p = x + ulong(r0) * 2048ul + lk;
    const device bfloat* x1p = x + ulong(r1) * 2048ul + lk;
    const device bfloat* x2p = x + ulong(r2) * 2048ul + lk;
    const device bfloat* x3p = x + ulong(r3) * 2048ul + lk;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = 0u; k < 2048u; k += 512u) {
        const uint g = (k + lk) >> 6u;
        const ulong kw = ulong(k >> 4u) * 3ul;
        const float sa = float(sr[g]), ba = float(br[g]);
        half4 w0, w1, w2, w3;
        ql_unpack16_q6_h4_words(wr[kw], wr[kw + 1ul], wr[kw + 2ul], w0, w1, w2, w3);
        const float4 fw0 = float4(w0), fw1 = float4(w1), fw2 = float4(w2), fw3 = float4(w3);
        {
            const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x0p + k);
            const float4 u0 = float4(xr[0]), u1 = float4(xr[1]), u2 = float4(xr[2]), u3 = float4(xr[3]);
            const float4 us = (u0 + u1) + (u2 + u3);
            a0 = fma(sa, dot(u0, fw0) + dot(u1, fw1) + dot(u2, fw2) + dot(u3, fw3), fma(ba, (us.x + us.y) + (us.z + us.w), a0));
        }
        {
            const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x1p + k);
            const float4 u0 = float4(xr[0]), u1 = float4(xr[1]), u2 = float4(xr[2]), u3 = float4(xr[3]);
            const float4 us = (u0 + u1) + (u2 + u3);
            a1 = fma(sa, dot(u0, fw0) + dot(u1, fw1) + dot(u2, fw2) + dot(u3, fw3), fma(ba, (us.x + us.y) + (us.z + us.w), a1));
        }
        if (nr >= 3u) {
            const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x2p + k);
            const float4 u0 = float4(xr[0]), u1 = float4(xr[1]), u2 = float4(xr[2]), u3 = float4(xr[3]);
            const float4 us = (u0 + u1) + (u2 + u3);
            a2 = fma(sa, dot(u0, fw0) + dot(u1, fw1) + dot(u2, fw2) + dot(u3, fw3), fma(ba, (us.x + us.y) + (us.z + us.w), a2));
        }
        if (nr >= 4u) {
            const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x3p + k);
            const float4 u0 = float4(xr[0]), u1 = float4(xr[1]), u2 = float4(xr[2]), u3 = float4(xr[3]);
            const float4 us = (u0 + u1) + (u2 + u3);
            a3 = fma(sa, dot(u0, fw0) + dot(u1, fw1) + dot(u2, fw2) + dot(u3, fw3), fma(ba, (us.x + us.y) + (us.z + us.w), a3));
        }
    }
    v0 = float(bfloat(simd_sum(a0)));
    v1 = float(bfloat(simd_sum(a1)));
    if (nr >= 3u) v2 = float(bfloat(simd_sum(a2)));
    if (nr >= 4u) v3 = float(bfloat(simd_sum(a3)));
}

// Batched exact Q6 seed evaluator (16 SGs/row reduce zero-atomic tg_seed_keys[r, 0..num_tiles),
// then evaluate exact Q6 on the 16 top slice winners; grid=(4, M, 1), TG=(32, 4, 1)).
kernel void qwen4_head_seed_batch(
    const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
    const device bfloat* s [[buffer(2)]], const device bfloat* b [[buffer(3)]],
    const device uint* tg_seed_keys [[buffer(4)]], device atomic_uint* threshold [[buffer(5)]],
    constant uint4& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = group.y, g = group.x * 4u + sg;
    const uint num_tiles = p.x;
    const uint chunk = (num_tiles + 15u) >> 4u;
    const uint start = g * chunk;
    const uint end   = min(start + chunk, num_tiles);
    uint best_key = 0u;
    for (uint i = start + lane; i < end; i += 32u) {
        best_key = max(best_key, tg_seed_keys[ulong(i) * 16ul + ulong(r)]);
    }
    best_key = simd_max(best_key);
    const uint row = min(best_key & 0x3FFFFu, QL_HEAD_VOCAB - 1u);
    const float v = qwen4_head_value(x + ulong(r) * 2048ul, w, s, b, row, lane);
    if (lane == 0u && (as_type<uint>(v) & 0x7FFFFFFFu) < 0x7F800000u)
        atomic_fetch_max_explicit(threshold + r, ql_f32_to_ordered_u32(v), memory_order_relaxed);
}

// Fused multi-row union filter over tile-major ub[7760, M, 32] (grid=(1940, 1, 1), TG=(32, 4, 1)).
// Emits deduplicated (vocab_id, 16-bit row_mask) pairs; max possible count == 248,320 (cannot overflow).
kernel void qwen4_head_filter_batch(
    const device bfloat* ub [[buffer(0)]],
    const device uint* threshold [[buffer(1)]],
    device uint* union_ids [[buffer(2)]],
    device ushort* union_masks [[buffer(3)]],
    device atomic_uint* union_count [[buffer(4)]],
    constant uint4& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint M = p.x;
    threadgroup uint  tg_tord[16u];
    threadgroup float tg_tf[16u];
    if (sg == 0u && lane < M) {
        const uint t = threshold[lane];
        tg_tord[lane] = t;
        tg_tf[lane]   = ql_ordered_u32_to_f32(t);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile = group.x * 4u + sg;
    const uint v = tile * 32u + lane;
    const device bfloat* ub_tile = ub + ulong(tile) * ulong(M) * 32ul + lane;

    uint mask = 0u;
    for (uint r = 0u; r < M; ++r) {
        const float u_val = float(ub_tile[ulong(r) * 32ul]);
        const uint t_ord = tg_tord[r];
        const bool keep = (t_ord == 0u)
                       || ((as_type<uint>(u_val) & 0x7FFFFFFFu) >= 0x7F800000u)
                       || (u_val >= tg_tf[r]);
        if (keep) mask |= (1u << r);
    }
    const uint any_keep = uint(mask != 0u);
    const uint n = simd_sum(any_keep);
    const uint off = simd_prefix_exclusive_sum(any_keep);
    uint out_pos = 0u;
    if (lane == 0u && n != 0u) out_pos = atomic_fetch_add_explicit(union_count, n, memory_order_relaxed);
    out_pos = simd_broadcast_first(out_pos);
    if (any_keep != 0u) {
        union_ids[out_pos + off]   = v;
        union_masks[out_pos + off] = ushort(mask);
    }
}

// Deduplicated exact Q6 multi-row refine over union_ids/union_masks (grid=(64, 1, 1), TG=(32, 4, 1)).
kernel void qwen4_head_refine_batch(
    const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
    const device bfloat* s [[buffer(2)]], const device bfloat* b [[buffer(3)]],
    const device uint* union_ids [[buffer(4)]], const device ushort* union_masks [[buffer(5)]],
    const device uint* union_count [[buffer(6)]],
    device float* values [[buffer(7)]], device int* out_ids [[buffer(8)]],
    constant uint4& p [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint M = p.x, num_blocks = p.y;
    const uint g = group.x * 4u + sg;
    threadgroup float tg_bv[4u][16u];
    threadgroup int   tg_bi[4u][16u];
    if (lane < M) {
        tg_bv[sg][lane] = 0.0f;
        tg_bi[sg][lane] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = union_count[0];
    uint idx = g;
    while (idx < cnt) {
        const uint row0 = union_ids[idx];
        uint m0 = uint(union_masks[idx]);
        if (idx + num_blocks < cnt && popcount(m0) == 1u && uint(union_masks[idx + num_blocks]) == m0) {
            const uint r = ctz(m0);
            const uint row1 = union_ids[idx + num_blocks];
            float v0, v1;
            qwen4_head_value_pair(x + ulong(r) * 2048ul, w, s, b, row0, row1, lane, v0, v1);
            if (lane == 0u) {
                float bv = tg_bv[sg][r];
                int   bi = tg_bi[sg][r];
                ql_argmax_update(v0, int(row0), bv, bi);
                ql_argmax_update(v1, int(row1), bv, bi);
                tg_bv[sg][r] = bv;
                tg_bi[sg][r] = bi;
            }
            idx += num_blocks * 2u;
        } else {
            while (m0 != 0u) {
                const uint r0 = ctz(m0); m0 &= m0 - 1u;
                if (m0 == 0u) {
                    const float v0 = qwen4_head_value(x + ulong(r0) * 2048ul, w, s, b, row0, lane);
                    if (lane == 0u) {
                        float bv = tg_bv[sg][r0];
                        int   bi = tg_bi[sg][r0];
                        ql_argmax_update(v0, int(row0), bv, bi);
                        tg_bv[sg][r0] = bv;
                        tg_bi[sg][r0] = bi;
                    }
                    break;
                }
                const uint r1 = ctz(m0); m0 &= m0 - 1u;
                uint nr = 2u, r2 = r1, r3 = r1;
                if (m0 != 0u) { r2 = ctz(m0); m0 &= m0 - 1u; nr = 3u; }
                if (m0 != 0u) { r3 = ctz(m0); m0 &= m0 - 1u; nr = 4u; }
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                qwen4_head_value_multi4(x, w, s, b, row0, nr, r0, r1, r2, r3, lane, v0, v1, v2, v3);
                if (lane == 0u) {
                    float bv0 = tg_bv[sg][r0]; int bi0 = tg_bi[sg][r0];
                    ql_argmax_update(v0, int(row0), bv0, bi0);
                    tg_bv[sg][r0] = bv0; tg_bi[sg][r0] = bi0;
                    float bv1 = tg_bv[sg][r1]; int bi1 = tg_bi[sg][r1];
                    ql_argmax_update(v1, int(row0), bv1, bi1);
                    tg_bv[sg][r1] = bv1; tg_bi[sg][r1] = bi1;
                    if (nr >= 3u) {
                        float bv2 = tg_bv[sg][r2]; int bi2 = tg_bi[sg][r2];
                        ql_argmax_update(v2, int(row0), bv2, bi2);
                        tg_bv[sg][r2] = bv2; tg_bi[sg][r2] = bi2;
                    }
                    if (nr >= 4u) {
                        float bv3 = tg_bv[sg][r3]; int bi3 = tg_bi[sg][r3];
                        ql_argmax_update(v3, int(row0), bv3, bi3);
                        tg_bv[sg][r3] = bv3; tg_bi[sg][r3] = bi3;
                    }
                }
            }
            idx += num_blocks;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < M) {
        const ulong out_i = ulong(lane) * ulong(num_blocks) + ulong(g);
        const int bi = tg_bi[sg][lane];
        values[out_i]  = (bi >= 0) ? tg_bv[sg][lane] : as_type<float>(0xFF800000u);
        out_ids[out_i] = bi;
    }
}

kernel void qwen4_head_seed(
    const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
    const device bfloat* s [[buffer(2)]], const device bfloat* b [[buffer(3)]],
    const device uint* seed_keys [[buffer(4)]], device atomic_uint* threshold [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = group.y, g = group.x * 4u + sg;
    const uint row = min(seed_keys[ulong(r) * 64ul + g] & 0x3FFFFu, QL_HEAD_VOCAB - 1u);
    const float v = qwen4_head_value(x + ulong(r) * 2048ul, w, s, b, row, lane);
    if (lane == 0u && (as_type<uint>(v) & 0x7FFFFFFFu) < 0x7F800000u)
        atomic_fetch_max_explicit(threshold + r, ql_f32_to_ordered_u32(v), memory_order_relaxed);
}

kernel void qwen4_head_filter(
    const device bfloat* ub [[buffer(0)]], const device uint* threshold [[buffer(1)]],
    device uint* ids [[buffer(2)]], device atomic_uint* count [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint idx = gid.x, r = gid.y;
    const ulong off_r = ulong(r) * QL_HEAD_VOCAB;
    const float u_val = float(ub[off_r + idx]);
    const uint t_ord = threshold[r];
    const uint keep = (t_ord == 0u)
                   || ((as_type<uint>(u_val) & 0x7FFFFFFFu) >= 0x7F800000u)
                   || (u_val >= ql_ordered_u32_to_f32(t_ord));
    const uint n = simd_sum(keep), off = simd_prefix_exclusive_sum(keep);
    uint p = 0u;
    if (lane == 0u && n) p = atomic_fetch_add_explicit(count + r, n, memory_order_relaxed);
    p = simd_broadcast_first(p);
    if (keep) ids[off_r + p + off] = idx;
}

kernel void qwen4_head_refine(
    const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
    const device bfloat* s [[buffer(2)]], const device bfloat* b [[buffer(3)]],
    const device uint* ids [[buffer(4)]], const device uint* count [[buffer(5)]],
    device float* values [[buffer(6)]], device int* out_ids [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = group.y, g = group.x * 4u + sg;
    const device bfloat* xr = x + ulong(r) * 2048ul;
    const device uint* ids_r = ids + ulong(r) * QL_HEAD_VOCAB;
    const uint cnt = count[r];
    float best = 0.0f;
    int bestID = -1;
    uint p = g;
    for (; p + 1024u < cnt; p += 2048u) {
        const uint row0 = ids_r[p], row1 = ids_r[p + 1024u];
        float v0, v1;
        qwen4_head_value_pair(xr, w, s, b, row0, row1, lane, v0, v1);
        ql_argmax_update(v0, int(row0), best, bestID);
        ql_argmax_update(v1, int(row1), best, bestID);
    }
    if (p < cnt) {
        const uint row0 = ids_r[p];
        ql_argmax_update(qwen4_head_value(xr, w, s, b, row0, lane), int(row0), best, bestID);
    }
    if (lane == 0u) {
        const ulong out_i = ulong(r) * 1024ul + g;
        values[out_i] = (bestID >= 0) ? best : as_type<float>(0xFF800000u);
        out_ids[out_i] = bestID;
    }
}
