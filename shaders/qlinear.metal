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
    // Q8 BM=8 uses BK=128 (full 128B Apple7 cache line per row via 2x uint4);
    // Q6 BM=8 and all BM=16/BN=64 use BK=64 (5,760 B / 6,912 B TG mem -> 1024 maxThreads).
    return (BM == 8u && BN == 32u && BITS == 8u) ? 128u : 64u;
}

// Native Apple7 simdgroup_half8x8 tile for BM=8/16.
// Fully branchless clamped+masked K-loop, vectorized uint4 Q8 loads, software-prefetched weights,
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
        const device ushort4* xsrc = reinterpret_cast<const device ushort4*>(x_row + k);
        const ushort xm = ushort(xw_mask);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < X_PER_LANE / 4u; ++j) {
            const ushort4 raw = xsrc[j] & xm;
            xdst[j] = half4(q4_u16x4_to_f4(raw));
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
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint STAGE_LD = BN + 4u, ROWS_PER_SG = BM / 4u;
    const uint y_row = tgid.y * BM, y_col = tgid.x * BN;
    if (y_row >= p.M || y_col >= p.N) return;

    threadgroup float smem[(BM + BN) * ((BM == 16u && BN == 64u) ? 34u : 36u)];
    ql_qmm_compute_tile<6u, 64u, BM, BN, false>(
        x, w, scales, biases, p.M, p.K, p.N, p.w_stride, p.g_stride, y_row, y_col, simd_gid, simd_lid, smem);

    const uint num_blocks = (p.N + BN - 1u) / BN;
    #pragma unroll
    for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
        const uint r = simd_gid * ROWS_PER_SG + dr, gm = y_row + r;
        if (gm >= p.M) continue;
        float bv = -INFINITY;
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
            partial_vals[idx] = bv;
            partial_idxs[idx] = bi;
        }
    }
}

template [[host_name("qwen4_qmm_skinny8_q6_greedy")]] kernel void ql_qmm_skinny_q6_greedy<8u, 32u>(
    const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*,
    device float*, device int*, constant QLinearParams&, uint3, uint, uint);
template [[host_name("qwen4_qmm_skinny16_q6_greedy")]] kernel void ql_qmm_skinny_q6_greedy<16u, 64u>(
    const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*,
    device float*, device int*, constant QLinearParams&, uint3, uint, uint);

template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false>
static inline void ql_qmm_dispatch(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases, device bfloat* y,
    uint M, uint K, uint N, uint ws, uint gs, uint stride, uint offset,
    uint row, uint col, uint flags, uint sg, uint lane, threadgroup float* smem
) {
    if (row >= M || col >= N) return;
    if (BM == 32u && M - row <= 8u)       ql_qmm_tile<BITS, GS, 8u,  BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset, row, col, flags, sg, lane, smem);
    else if (BM == 32u && M - row <= 16u) ql_qmm_tile<BITS, GS, 16u, BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset, row, col, flags, sg, lane, smem);
    else                                  ql_qmm_tile<BITS, GS, BM,  BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset, row, col, flags, sg, lane, smem);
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
    threadgroup float smem[(BM + BN) * ((BM == 8u && BN == 32u && BITS == 8u) ? 68u : 36u)];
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
    threadgroup float smem[(BM + BN) * ((BM == 8u && BN == 32u) ? 68u : 36u)];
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
// SECTION 5: Optional 5,5,4,4 Branch-and-Bound Accelerator for 248,320 Q6 Head
// =============================================================================
// Contiguous 16-byte-aligned 256-weight super-blocks (144 B = 9 x uint4 per 256 weights,
// 8 super-blocks = 1,152 B/row): bytes 0..127 hold 16 x uint2 low codes, bytes 128..143
// hold 16 x uchar extra bits (2x coalesced stream, zero 254 MB extra-plane stride).
// M=1..3: streaming QMV coarse; M=4..8 / M=9..16: BN=64 BK=64 half8x8 MMA coarse with
// inline s/b error accumulation (zero s/b re-read) and directed-+inf bfloat upper bounds.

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
    if ((u & 0x7FFFFFFFu) >= 0x7F800000u) return (u == 0xFF800000u) ? bfloat(-INFINITY) : bfloat(INFINITY);
    if ((u & 0x80000000u) == 0u) u = (u + 0xFFFFu) & 0xFFFF0000u;
    else                         u = u & 0xFFFF0000u;
    return bfloat(as_type<float>(u));
}

kernel void qwen4_head_pack(const device uint* w [[buffer(0)]], device uint* packed [[buffer(1)]],
                            uint id [[thread_position_in_grid]]) {
    const uint a = w[3u * id], b = w[3u * id + 1u], c = w[3u * id + 2u];
    const uint4 v = uint4(a, (a >> 24u) | (b << 8u), (b >> 16u) | (c << 16u), c >> 8u);
    const uint4 q = ((v >> 1u) & 31u) | ((v >> 2u) & 992u) | ((v >> 4u) & 15360u) | ((v >> 6u) & 245760u);
    const uint row = id >> 7u, blk = id & 127u;
    const uint sb = blk >> 4u, lb = blk & 15u;
    device uint* sb_u32 = packed + (ulong(row) * 8ul + ulong(sb)) * 36ul;
    reinterpret_cast<device uint2*>(sb_u32)[lb] = as_type<uint2>(ushort4(q));
    reinterpret_cast<device uchar*>(sb_u32 + 32u)[lb] =
        uchar((q.x >> 16u) | ((q.y >> 16u) << 2u) | ((q.z >> 16u) << 4u) | ((q.w >> 16u) << 6u));
}

static inline half4 ql_unpack_5544_h4_s2(uint v) {
    const half2 p01 = as_type<half2>((v & 31u) | (((v >> 5u) & 31u) << 16u) | 0x64006400u) - 1024.0h;
    const half2 p23 = as_type<half2>(((v >> 10u) & 15u) | (((v >> 14u) & 15u) << 16u) | 0x64006400u) - 1024.0h;
    return half4(p01, p23 + p23);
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

kernel void qwen4_head_prep_x(
    const device bfloat* x [[buffer(0)]], device float4* stats_out [[buffer(1)]],
    device float* guard_out [[buffer(2)]], device half* grp_err_out [[buffer(3)]],
    device uint* threshold [[buffer(4)]], device uint* count [[buffer(5)]],
    device uint* seed_keys [[buffer(6)]], constant uint4& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    // grp_err_out layout: 3 planes (eb, bg, sg) of [32 groups][8 rows] half = 3 * 256 halfs = 1,536 B.
    const uint r = tgid.y, blk = tid, M = p.x;
    if (r >= M) {
        if ((tid & 3u) == 0u) {
            const uint g = tid >> 2u;
            grp_err_out[0u * 256u + g * 8u + r] = 0.0h;
            grp_err_out[1u * 256u + g * 8u + r] = 0.0h;
            grp_err_out[2u * 256u + g * 8u + r] = 0.0h;
        }
        return;
    }
    if (tid == 0u) {
        threshold[r] = 0u;
        count[r] = 0u;
    }
    if (tid < 64u) seed_keys[ulong(r) * 64ul + tid] = 0u;

    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + ulong(r) * 2048ul + blk * 16u);
    const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
    const float4 xs = (x0 + x1) + (x2 + x3);
    const float sx = (xs.x + xs.y) + (xs.z + xs.w);
    const float4 a0 = abs(x0), a1 = abs(x1), a2 = abs(x2), a3 = abs(x3);
    const float4 av = (a0 + a1) + (a2 + a3);
    const float ax = dot(av, float4(1.0f));
    const float eb = dot(av, float4(0.525f, 0.525f, 1.525f, 1.525f)) + 1e-27f;
    const float bias_guard = ax * 0.0004f + 1e-27f;
    const float guard = as_type<uint>(ax) >= as_type<uint>(1e34f) ? INFINITY : ax * 1e-28f;
    const ulong s_idx = ulong(r) * 128ul + blk;
    stats_out[s_idx] = float4(sx, xs.z + xs.w, eb, bias_guard);
    guard_out[s_idx] = guard;

    const float4 am = max(max(a0, a1), max(a2, a3));
    const uint max_u = max(max(as_type<uint>(am.x), as_type<uint>(am.y)),
                           max(as_type<uint>(am.z), as_type<uint>(am.w)));
    uint x_ovf = uint(max_u >= as_type<uint>(65000.0f))
        | uint(any(x0 != float4(half4(x0))) || any(x1 != float4(half4(x1)))
               || any(x2 != float4(half4(x2))) || any(x3 != float4(half4(x3))));
    float eb_m = dot(av, float4(0.60f, 0.60f, 1.60f, 1.60f)) + 1e-27f;
    float bg_m = ax * 0.0012f + 1e-27f;
    float sg_m = ax * 1e-7f + 1e-27f;
    eb_m += simd_shuffle_xor(eb_m, 1u); eb_m += simd_shuffle_xor(eb_m, 2u);
    bg_m += simd_shuffle_xor(bg_m, 1u); bg_m += simd_shuffle_xor(bg_m, 2u);
    sg_m += simd_shuffle_xor(sg_m, 1u); sg_m += simd_shuffle_xor(sg_m, 2u);
    x_ovf |= simd_shuffle_xor(x_ovf, 1u); x_ovf |= simd_shuffle_xor(x_ovf, 2u);
    if ((tid & 3u) == 0u) {
        const uint g = tid >> 2u;
        const bool ovf = (x_ovf != 0u) || (eb_m >= 60000.0f) || (bg_m >= 60000.0f) || (sg_m >= 60000.0f);
        grp_err_out[0u * 256u + g * 8u + r] = ovf ? 0.0h : half(eb_m);
        grp_err_out[1u * 256u + g * 8u + r] = ovf ? 0.0h : half(bg_m);
        grp_err_out[2u * 256u + g * 8u + r] = ovf ? half(INFINITY) : half(sg_m);
    }
}

template <uint M, uint RPS>
static inline void ql_head_coarse_qmv_impl(
    const device bfloat* x, const device float4* stats_in, const device float* guard_in,
    const device uint* w_packed, const device bfloat* s, const device bfloat* b,
    device bfloat* ub, device atomic_uint* seed_keys,
    uint group, uint sg, uint lane,
    threadgroup float* tg_bv, threadgroup uint* tg_bi
) {
    const uint i = group * 4u + sg;
    float best[M];
    uint bestID[M];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < M; ++r) { best[r] = -INFINITY; bestID[r] = 0u; }

    for (uint row = i * RPS; row < QL_HEAD_VOCAB; row += 1024u * RPS) {
        float a[M][RPS] = {}, e[M][RPS] = {};
        for (uint blk = lane; blk < 128u; blk += 32u) {
            const uint sb = blk >> 4u, lb = blk & 15u;
            float4 fq0[RPS], fq1[RPS], fq2[RPS], fq3[RPS];
            float sc[RPS], sc2[RPS], beff[RPS], asc[RPS], abi[RPS];
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < RPS; ++t) {
                const uint r_id = row + t;
                const device uint* sb_u32 = w_packed + (ulong(r_id) * 8ul + ulong(sb)) * 36ul;
                const ushort4 codes = as_type<ushort4>(reinterpret_cast<const device uint2*>(sb_u32)[lb]);
                const uint extra = reinterpret_cast<const device uchar*>(sb_u32 + 32u)[lb];
                fq0[t] = float4(ql_unpack_5544_h4_s2(uint(codes[0]) | ((extra & 3u) << 16u)));
                fq1[t] = float4(ql_unpack_5544_h4_s2(uint(codes[1]) | (((extra >> 2u) & 3u) << 16u)));
                fq2[t] = float4(ql_unpack_5544_h4_s2(uint(codes[2]) | (((extra >> 4u) & 3u) << 16u)));
                fq3[t] = float4(ql_unpack_5544_h4_s2(uint(codes[3]) | (((extra >> 6u) & 3u) << 16u)));
                const uint g = r_id * 32u + (blk >> 2u);
                const float s_v = float(s[g]), b_v = float(b[g]);
                sc[t] = s_v; sc2[t] = 2.0f * s_v; beff[t] = fma(0.5f, s_v, b_v);
                asc[t] = abs(s_v); abi[t] = abs(b_v);
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < M; ++r) {
                const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + ulong(r) * 2048ul + blk * 16u);
                const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
                const ulong b_idx = ulong(r) * 128ul + blk;
                const float4 st = stats_in[b_idx];
                const float gd = guard_in[b_idx];
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < RPS; ++t) {
                    const float d = dot(x0, fq0[t]) + dot(x1, fq1[t]) + dot(x2, fq2[t]) + dot(x3, fq3[t]);
                    a[r][t] = fma(sc2[t], d, fma(sc[t], st.y, fma(beff[t], st.x, a[r][t])));
                    e[r][t] += fma(st.z, asc[t], fma(st.w, abi[t], gd));
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < M; ++r) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < RPS; ++t) {
                const float v = simd_sum(a[r][t]), err = simd_sum(e[r][t]);
                if (lane == 0u) {
                    const bool bad = as_type<uint>(err) >= as_type<uint>(1e28f)
                                  || (as_type<uint>(v) & 0x7FFFFFFFu) >= 0x7F800000u;
                    ub[ulong(r) * QL_HEAD_VOCAB + row + t] = bad ? bfloat(INFINITY) : ql_f32_to_bf16_ceil(v + err + 0.0002f);
                    if (!bad && v > best[r]) { best[r] = v; bestID[r] = row + t; }
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < M; ++r) { tg_bv[r * 4u + sg] = best[r]; tg_bi[r * 4u + sg] = bestID[r]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float bv = tg_bv[lane * 4u + 0u];
        uint  bi = tg_bi[lane * 4u + 0u];
        #pragma clang loop unroll(full)
        for (uint s_i = 1u; s_i < 4u; ++s_i) {
            if (tg_bv[lane * 4u + s_i] > bv) { bv = tg_bv[lane * 4u + s_i]; bi = tg_bi[lane * 4u + s_i]; }
        }
        if ((as_type<uint>(bv) & 0x7FFFFFFFu) < 0x7F800000u) {
            const uint key = ((ql_f32_to_ordered_u32(bv) >> 18u) << 18u) | bi;
            atomic_fetch_max_explicit(seed_keys + ulong(lane) * 64ul + (group & 63u), key, memory_order_relaxed);
        }
    }
}

template <uint M, uint RPS>
kernel void ql_head_coarse_k(
    const device bfloat* x [[buffer(0)]], const device float4* stats_in [[buffer(1)]],
    const device float* guard_in [[buffer(2)]], const device uint* w_packed [[buffer(3)]],
    const device bfloat* s [[buffer(4)]], const device bfloat* b [[buffer(5)]],
    device bfloat* ub [[buffer(6)]], device atomic_uint* seed_keys [[buffer(7)]],
    constant uint4& p [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)p;
    threadgroup float tg_bv[M * 4u];
    threadgroup uint  tg_bi[M * 4u];
    ql_head_coarse_qmv_impl<M, RPS>(x, stats_in, guard_in, w_packed, s, b, ub, seed_keys, group, sg, lane, tg_bv, tg_bi);
}

#define QL_HEAD_COARSE(NAME, M, RPS) \
    template [[host_name(#NAME)]] kernel void ql_head_coarse_k<M, RPS>( \
        const device bfloat*, const device float4*, const device float*, const device uint*, \
        const device bfloat*, const device bfloat*, device bfloat*, device atomic_uint*, constant uint4&, uint, uint, uint);
QL_HEAD_COARSE(qwen4_head_coarse,    1u, 4u)
QL_HEAD_COARSE(qwen4_head_coarse_m2, 2u, 2u)
QL_HEAD_COARSE(qwen4_head_coarse_m3, 3u, 2u)
#undef QL_HEAD_COARSE

// BN=64 BK=64 half8x8 MMA coarse scan for M=4..8 (9.79 KB -> 3 TGs/core on Apple7).
// Pre-transposed half4 err planes + split-row err accumulation -> zero s/b re-read & zero spills.
kernel void qwen4_head_coarse_mma8(
    const device bfloat* x [[buffer(0)]], const device half4* grp_err4 [[buffer(1)]],
    const device uint* w_packed [[buffer(2)]], const device bfloat* s [[buffer(3)]],
    const device bfloat* b [[buffer(4)]], device bfloat* ub [[buffer(5)]],
    device atomic_uint* seed_keys [[buffer(6)]], constant uint4& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 8u, BN = 64u, BK = 64u, BK_PAD = 68u, STAGE_LD = 68u;

    const uint M = p.x;
    const uint y_col = tgid * BN;
    if (y_col >= QL_HEAD_VOCAB) return;

    alignas(16) threadgroup float smem[(BM + BN) * 34u]; // 9,792 B -> 3 TGs/core on Apple7
    threadgroup half* Xs = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* Ws = Xs + BM * BK_PAD;

    const uint tid = simd_gid * 32u + simd_lid;
    const uint xr = tid >> 4u, xc = (tid & 15u) << 2u;
    const ushort xm = (xr < M) ? ushort(0xFFFFu) : ushort(0u);
    const device ushort* x_row = reinterpret_cast<const device ushort*>(x + ulong(min(xr, M - 1u)) * 2048ul + xc);
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);

    const uint wr = tid >> 1u, half_g = tid & 1u;
    const uint gn = y_col + wr;
    const device uint* w_row = w_packed + ulong(gn) * 288ul;
    const device ushort* s_row = reinterpret_cast<const device ushort*>(s + ulong(gn) * 32ul);
    const device ushort* b_row = reinterpret_cast<const device ushort*>(b + ulong(gn) * 32ul);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + half_g * 32u);

    const uint sg_n = simd_gid * 16u;
    const uint r_base = half_g * 4u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    half4 err0 = half4(0.0h);
    uint col_ovf = 0u;

    uint4 pf_lo = *reinterpret_cast<const device uint4*>(w_row + half_g * 4u);
    ushort pf_ex = reinterpret_cast<const device ushort*>(w_row + 32u)[half_g];
    ushort2 pf_sb = ushort2(s_row[0], b_row[0]);

    for (uint g = 0u; g < 32u; ++g) {
        const device ushort4* xsrc = reinterpret_cast<const device ushort4*>(x_row + g * BK);
        xdst[0] = half4(q4_u16x4_to_f4(xsrc[0] & xm));

        const float2 sbf = as_type<float2>(uint2(pf_sb) << 16u);
        const float pf_sc = sbf.x, pf_bi = sbf.y;
        const float asc = abs(pf_sc), abi = abs(pf_bi);
        col_ovf |= uint(!(asc <= 12.0f && abi <= 256.0f));
        const half sc_h = half(pf_sc * 128.0f);
        const half4 bi_h = half4(half2(fma(pf_sc, 32.0f, pf_bi * 64.0f)), half2(fma(pf_sc, 96.0f, pf_bi * 64.0f)));
        const ushort4 c0 = as_type<ushort4>(pf_lo.xy);
        const ushort4 c1 = as_type<ushort4>(pf_lo.zw);
        const uint ex = uint(pf_ex);
        wdst[0] = fma(ql_unpack_5544_h4_s2(uint(c0[0]) | ((ex & 3u) << 16u)), sc_h, bi_h);
        wdst[1] = fma(ql_unpack_5544_h4_s2(uint(c0[1]) | (((ex >> 2u) & 3u) << 16u)), sc_h, bi_h);
        wdst[2] = fma(ql_unpack_5544_h4_s2(uint(c0[2]) | (((ex >> 4u) & 3u) << 16u)), sc_h, bi_h);
        wdst[3] = fma(ql_unpack_5544_h4_s2(uint(c0[3]) | (((ex >> 6u) & 3u) << 16u)), sc_h, bi_h);
        wdst[4] = fma(ql_unpack_5544_h4_s2(uint(c1[0]) | (((ex >> 8u) & 3u) << 16u)), sc_h, bi_h);
        wdst[5] = fma(ql_unpack_5544_h4_s2(uint(c1[1]) | (((ex >> 10u) & 3u) << 16u)), sc_h, bi_h);
        wdst[6] = fma(ql_unpack_5544_h4_s2(uint(c1[2]) | (((ex >> 12u) & 3u) << 16u)), sc_h, bi_h);
        wdst[7] = fma(ql_unpack_5544_h4_s2(uint(c1[3]) | (((ex >> 14u) & 3u) << 16u)), sc_h, bi_h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g < 31u) {
            const uint ng = g + 1u, nsb = ng >> 2u, nlg = ng & 3u;
            const device uint* sb_ptr = w_row + nsb * 36u;
            pf_lo = *reinterpret_cast<const device uint4*>(sb_ptr + (nlg * 2u + half_g) * 4u);
            pf_ex = reinterpret_cast<const device ushort*>(sb_ptr + 32u)[nlg * 2u + half_g];
            pf_sb = ushort2(s_row[ng], b_row[ng]);
        }

        const half asc_h = half(asc * 1.02f), abi_h = half(abi * 1.02f);
        const uint ge_off = g * 2u + half_g;
        err0 = fma(asc_h, grp_err4[0u * 64u + ge_off], fma(abi_h, grp_err4[1u * 64u + ge_off], err0 + grp_err4[2u * 64u + ge_off]));

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a_m, w0, w1;
            simdgroup_load(a_m, Xs + kk, BK_PAD, ulong2(0, 0), false);
            simdgroup_load(w0, Ws + (sg_n + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(w1, Ws + (sg_n + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, a_m, w0, acc0);
            simdgroup_multiply_accumulate(acc1, a_m, w1, acc1);
        }
        if (g < 31u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc0, smem + sg_n + 0u, STAGE_LD, ulong2(0, 0), false);
    simdgroup_store(acc1, smem + sg_n + 8u, STAGE_LD, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint bucket = tgid & 63u;
    #pragma clang loop unroll(full)
    for (uint dr = 0u; dr < 4u; ++dr) {
        const uint r = r_base + dr;
        if (r >= M) continue;
        const float v = smem[r * STAGE_LD + wr] * 0.015625f;
        const float e = float(err0[dr]);
        const bool bad = (col_ovf != 0u)
                      || ((as_type<uint>(v) & 0x7FFFFFFFu) >= 0x7F800000u)
                      || ((as_type<uint>(e) & 0x7FFFFFFFu) >= 0x7F800000u);
        ub[ulong(r) * QL_HEAD_VOCAB + gn] = bad ? bfloat(INFINITY) : ql_f32_to_bf16_ceil(v + e + 0.001f);

        float sv = bad ? -INFINITY : v;
        uint sid = gn;
        #pragma clang loop unroll(full)
        for (uint off = 16u; off >= 2u; off >>= 1u) {
            const float ov = simd_shuffle_xor(sv, off);
            const uint oid = simd_shuffle_xor(sid, off);
            if (ov > sv) { sv = ov; sid = oid; }
        }
        if (simd_lid == half_g && (as_type<uint>(sv) & 0x7FFFFFFFu) < 0x7F800000u) {
            const uint key = ((ql_f32_to_ordered_u32(sv) >> 18u) << 18u) | sid;
            atomic_fetch_max_explicit(seed_keys + ulong(r) * 64ul + bucket, key, memory_order_relaxed);
        }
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
    const float thresh = (t_ord == 0u) ? -INFINITY : ql_ordered_u32_to_f32(t_ord);
    const uint keep = u_val >= thresh || (as_type<uint>(u_val) & 0x7FFFFFFFu) >= 0x7F800000u;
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
    float best = -INFINITY;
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
        values[out_i] = best;
        out_ids[out_i] = bestID;
    }
}
