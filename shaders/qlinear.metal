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
    const half2 a01 = as_type<half2>((w0 & 63u) | (((w0 >> 6u) & 63u) << 16u) | 0x64006400u) - 1024.0h;
    const half2 a23 = as_type<half2>(((w0 >> 12u) & 63u) | (((w0 >> 18u) & 63u) << 16u) | 0x64006400u) - 1024.0h;
    o0 = half4(a01, a23);
    const uint q5 = ((w0 >> 30u) | (w1 << 2u)) & 63u;
    const half2 b01 = as_type<half2>(((w0 >> 24u) & 63u) | (q5 << 16u) | 0x64006400u) - 1024.0h;
    const half2 b23 = as_type<half2>(((w1 >> 4u) & 63u) | (((w1 >> 10u) & 63u) << 16u) | 0x64006400u) - 1024.0h;
    o1 = half4(b01, b23);
    const uint q10 = ((w1 >> 28u) | (w2 << 4u)) & 63u;
    const half2 c01 = as_type<half2>(((w1 >> 16u) & 63u) | (((w1 >> 22u) & 63u) << 16u) | 0x64006400u) - 1024.0h;
    const half2 c23 = as_type<half2>(q10 | (((w2 >> 2u) & 63u) << 16u) | 0x64006400u) - 1024.0h;
    o2 = half4(c01, c23);
    const half2 d01 = as_type<half2>(((w2 >> 8u) & 63u) | (((w2 >> 14u) & 63u) << 16u) | 0x64006400u) - 1024.0h;
    const half2 d23 = as_type<half2>(((w2 >> 20u) & 63u) | (((w2 >> 26u) & 63u) << 16u) | 0x64006400u) - 1024.0h;
    o3 = half4(d01, d23);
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
    if (BITS == 4u)      q4_q4_unpack16_swar(uint2(w[0], w[1]), o0, o1, o2, o3);
    else if (BITS == 6u) ql_unpack16_q6_h4_words(w[0], w[1], w[2], o0, o1, o2, o3);
    else                 ql_unpack16_q8_h4_words(w[0], w[1], w[2], w[3], o0, o1, o2, o3);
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
static inline void ql_dequant16_to_tg_half4(const device uint32_t* w, float sc, float bi, threadgroup half4* dst) {
    float4 f0, f1, f2, f3;
    ql_dequant16_f4<BITS>(w, sc, bi, f0, f1, f2, f3);
    dst[0] = q4_clamp_h4(float4(bfloat4(f0)));
    dst[1] = q4_clamp_h4(float4(bfloat4(f1)));
    dst[2] = q4_clamp_h4(float4(bfloat4(f2)));
    dst[3] = q4_clamp_h4(float4(bfloat4(f3)));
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

    if (BITS == 8u && M >= 2u && M <= 4u && valid_r == 4u) {
        if (M == 2u && GS == 64u && K == 2048u && Kw == 512ul && Kg == 32ul)
            ql_full4<8u, 64u, 2u>(x, w, scales, biases, y_base, 2048u, 512ul, 32ul, out_stride, out_col_off, out_row, epilogue_flags, simd_lid);
        else if (M == 2u)
            ql_full4<8u, GS, 2u>(x, w, scales, biases, y_base, K, Kw, Kg, out_stride, out_col_off, out_row, epilogue_flags, simd_lid);
        else if (M == 3u)
            ql_full4<8u, GS, 3u>(x, w, scales, biases, y_base, K, Kw, Kg, out_stride, out_col_off, out_row, epilogue_flags, simd_lid);
        else
            ql_full4<8u, GS, 4u>(x, w, scales, biases, y_base, K, Kw, Kg, out_stride, out_col_off, out_row, epilogue_flags, simd_lid);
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
static inline void ql_qmm_fallback_fp32(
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

// Native Apple7 simdgroup_half8x8 tile for BM=8/16, BK=128 (BM=8,BN=32) or BK=64 (BM=16,BN=32).
// Software-prefetches next K-tile weights during MMA; lean overflow fallback.
template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false>
static inline bool ql_qmm_compute_tile_half(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint y_row, uint y_col, uint simd_gid, uint simd_lid, threadgroup float* smem
) {
    constexpr uint BK = (BM == 8u && BN == 32u) ? 128u : 64u;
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

    const device uint32_t* w_row = w + ulong(gn) * Kw;
    const device bfloat* s_row = scales + ulong(gn) * Kg;
    const device bfloat* b_row = biases + ulong(gn) * Kg;
    uint32_t pf_w[W_WORDS];
    float pf_sc = 0.0f, pf_bi = 0.0f;
    if (gn < N) {
        const uint g0 = wc >> GS_SH;
        pf_sc = float(s_row[g0]);
        pf_bi = float(b_row[g0]);
        const device uint32_t* wp0 = w_row + ulong(wc >> 4) * WORDS;
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < W_WORDS; ++wi) pf_w[wi] = wp0[wi];
    }

    uint local_ovf = 0u;
    for (uint k = 0u; k < K; k += BK) {
        if (gm < M) {
            const device bfloat4* src = reinterpret_cast<const device bfloat4*>(x + ulong(gm) * K + k + xc);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < X_PER_LANE / 4u; ++j) {
                const float4 xf = float4(src[j]);
                local_ovf |= uint(any(abs(xf) > 65504.0f));
                xdst[j] = half4(xf);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < X_PER_LANE / 4u; ++j) xdst[j] = half4(0.0h);
        }
        if (gn < N) {
            const float max_w = max(abs(pf_bi), abs(fma(pf_sc, float((1u << BITS) - 1u), pf_bi)));
            local_ovf |= uint(max_w > 65504.0f || !isfinite(max_w));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < W_CHUNKS; ++j) {
                half4 q0, q1, q2, q3;
                if (BITS == 6u) ql_unpack16_q6_h4_words(pf_w[j * 3u], pf_w[j * 3u + 1u], pf_w[j * 3u + 2u], q0, q1, q2, q3);
                else            ql_unpack16_q8_h4_words(pf_w[j * 4u], pf_w[j * 4u + 1u], pf_w[j * 4u + 2u], pf_w[j * 4u + 3u], q0, q1, q2, q3);
                wdst[j * 4u + 0u] = half4(fma(float4(q0), pf_sc, pf_bi));
                wdst[j * 4u + 1u] = half4(fma(float4(q1), pf_sc, pf_bi));
                wdst[j * 4u + 2u] = half4(fma(float4(q2), pf_sc, pf_bi));
                wdst[j * 4u + 3u] = half4(fma(float4(q3), pf_sc, pf_bi));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < W_PER_LANE / 4u; ++j) wdst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nk = k + BK;
        if (nk < K && gn < N) {
            const uint ng = (nk + wc) >> GS_SH;
            pf_sc = float(s_row[ng]);
            pf_bi = float(b_row[ng]);
            const device uint32_t* wpn = w_row + ulong((nk + wc) >> 4) * WORDS;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < W_WORDS; ++wi) pf_w[wi] = wpn[wi];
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

    threadgroup uint* tg_ovf_arr = reinterpret_cast<threadgroup uint*>(smem);
    const uint sg_ovf = simd_any(local_ovf != 0u) ? 1u : 0u;
    if (simd_lid == 0u) tg_ovf_arr[simd_gid] = sg_ovf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint any_ovf = tg_ovf_arr[0] | tg_ovf_arr[1] | tg_ovf_arr[2] | tg_ovf_arr[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any_ovf != 0u) {
        if (BN == 32u) {
            ql_qmm_fallback_fp32<BITS, GS, BM, BN>(x, w, scales, biases, M, K, N, Kw, Kg, y_row, y_col, tid, smem);
            return true;
        }
        return false;
    }

    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn)
            simdgroup_store(acc[tm][tn], smem + (sg_m + tm * 8u) * STAGE_LD + sg_n + tn * 8u,
                            STAGE_LD, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
}

template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false>
static inline void ql_qmm_compute_tile(
    const device bfloat* x, const device uint32_t* w,
    const device bfloat* scales, const device bfloat* biases,
    uint M, uint K, uint N, uint w_stride_in, uint g_stride_in,
    uint y_row, uint y_col, uint simd_gid, uint simd_lid, threadgroup float* smem
) {
    if (BM <= 16u && (BITS == 6u || BITS == 8u)) {
        if (BN == 32u && BM == 8u && (K & 127u) != 0u) {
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

    threadgroup float smem[(BM + BN) * ((BM == 8u && BN == 32u) ? 68u : 36u)];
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
template [[host_name("qwen4_qmm_skinny16_q6_greedy")]] kernel void ql_qmm_skinny_q6_greedy<16u, 32u>(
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
    threadgroup float smem[(BM + BN) * ((BM == 8u && BN == 32u) ? 68u : 36u)];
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

static inline void ql_se_load_w_tile(
    threadgroup half* wbuf, const device uint32_t* w_src, const device bfloat* s_src, const device bfloat* b_src,
    uint gn_w, uint N, uint k, uint wr, uint wk0, ulong Kw, ulong Kg
) {
    constexpr uint BK_PAD = 72u;
    if (gn_w < N) {
        const uint g = k >> 7u;
        const device uint32_t* wptr = w_src + ulong(gn_w) * Kw;
        const float sc = float(s_src[ulong(gn_w) * Kg + g]), bi = float(b_src[ulong(gn_w) * Kg + g]);
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint wk = wk0 + (sub << 4);
            ql_dequant16_to_tg_half4<8u>(
                wptr + ulong((k + wk) >> 4) * 4ul, sc, bi,
                reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk));
        }
    } else {
        threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) wdst[j] = half4(0.0h);
    }
}

template <uint BM_EFF>
static inline void ql_se_gu_swiglu_tile(
    const device bfloat* x,
    const device uint32_t* w_src, const device bfloat* s_src, const device bfloat* b_src,
    device bfloat* y, constant QLinearParams& p,
    uint y_row, uint y_col, uint wr, uint wk0, uint gn_w, bool is_up,
    ulong Kw, ulong Kg, uint simd_gid, uint simd_lid, uint tid,
    threadgroup float* smem, threadgroup atomic_uint& tg_ovf
) {
    constexpr uint BN = 32u, BK = 64u, BK_PAD = 72u, STAGE_LD = 36u;
    constexpr uint TM = (BM_EFF == 8u) ? 1u : 2u;
    constexpr uint TN = (BM_EFF == 8u) ? 1u : 2u;
    constexpr uint X_V4 = (BM_EFF == 8u) ? 1u : 4u;

    threadgroup half* Xs  = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* Wgs = Xs + BM_EFF * BK_PAD;
    threadgroup half* Wus = Wgs + BN * BK_PAD;
    threadgroup half* wbuf = is_up ? Wus : Wgs;

    const uint sg_m = (BM_EFF == 8u) ? 0u : ((simd_gid >> 1) * 16u);
    const uint sg_n = (BM_EFF == 8u) ? (simd_gid * 8u) : ((simd_gid & 1u) * 16u);
    const uint xr   = (BM_EFF == 8u) ? (tid >> 4) : (tid >> 2);
    const uint xc   = (BM_EFF == 8u) ? ((tid & 15u) << 2) : ((tid & 3u) << 4);
    const uint gm_x = y_row + xr;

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

    for (uint k = 0u; k < p.K; k += BK) {
        threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
        uint ov = 0u;
        if (gm_x < p.M) {
            const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(x + ulong(gm_x) * ulong(p.K) + k + xc);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < X_V4; ++j) {
                const float4 xf = float4(xsrc[j]);
                ov |= uint(any(abs(xf) > 65504.0f));
                xdst[j] = q4_clamp_h4(xf);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < X_V4; ++j) xdst[j] = half4(0.0h);
        }
        if (simd_any(ov != 0u) && simd_lid == 0u) atomic_store_explicit(&tg_ovf, 1u, memory_order_relaxed);
        ql_se_load_w_tile(wbuf, w_src, s_src, b_src, gn_w, p.N, k, wr, wk0, Kw, Kg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&tg_ovf, memory_order_relaxed) != 0u) {
            if (gm_x < p.M) {
                const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(x + ulong(gm_x) * ulong(p.K) + k + xc);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < X_V4; ++j) xdst[j] = q4_clamp_h4(float4(xsrc[j]) * 0.00390625f);
            }
            threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk0);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) wdst[j] = q4_clamp_h4(float4(wdst[j]) * 256.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) atomic_store_explicit(&tg_ovf, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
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

    threadgroup float* stage_g = smem;
    threadgroup float* stage_u = smem + BM_EFF * STAGE_LD;
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < TN; ++tn) {
            const uint off = (sg_m + tm * 8u) * STAGE_LD + (sg_n + tn * 8u);
            simdgroup_store(acc_g[tm][tn], stage_g + off, STAGE_LD, ulong2(0, 0), false);
            simdgroup_store(acc_u[tm][tn], stage_u + off, STAGE_LD, ulong2(0, 0), false);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    threadgroup atomic_uint tg_ovf;
    const uint tid = simd_gid * 32u + simd_lid;
    if (tid == 0u) atomic_store_explicit(&tg_ovf, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4) * 4ul);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 7u);
    const bool is_up = (tid >= 64u);
    const uint local_t = tid & 63u, wr = local_t >> 1, wk0 = (local_t & 1u) << 5, gn_w = y_col + wr;
    const device uint32_t* w_src = is_up ? wu : wg;
    const device bfloat *s_src = is_up ? su : sg, *b_src = is_up ? bu : bg;

    if (p.M - y_row <= 8u) {
        ql_se_gu_swiglu_tile<8u>(x, w_src, s_src, b_src, y, p, y_row, y_col, wr, wk0, gn_w, is_up,
                                 Kw, Kg, simd_gid, simd_lid, tid, smem, tg_ovf);
    } else {
        ql_se_gu_swiglu_tile<32u>(x, w_src, s_src, b_src, y, p, y_row, y_col, wr, wk0, gn_w, is_up,
                                  Kw, Kg, simd_gid, simd_lid, tid, smem, tg_ovf);
    }
}

// =============================================================================
// SECTION 5: Multi-Row Exact Cauchy-Schwarz Q4-g256 Pruner for 248,320 Q6 Head
// =============================================================================
// Compact packed layout (264,212,480 B = 251.97 MiB total, 64B-aligned planes):
//   [0           .. 254,279,680) : q4_data  [248320, 256] uint32  (SWAR zero-swizzle nibbles)
//   [254,279,680 .. 262,225,920) : sb_data  [248320,   8] half2   (g256 affine scale, bias)
//   [262,225,920 .. 264,212,480) : err_data [248320]      float2  (row_err_l2, row_w_l2)

constant constexpr uint QL_HEAD_V        = 248320u;
constant constexpr uint QL_HEAD_Q4_WORDS = QL_HEAD_V * 256u;
constant constexpr uint QL_HEAD_SB_OFF   = QL_HEAD_Q4_WORDS * 4u;
constant constexpr uint QL_HEAD_ERR_OFF  = QL_HEAD_SB_OFF + QL_HEAD_V * 8u * 4u;
constant constexpr uint QL_HEAD_N_SEEDS  = 256u;

static inline int ql_float_to_ordered_int(float v) {
    const uint u = as_type<uint>(v);
    return int(u ^ ((int(u) >> 31) & 0x7fffffff));
}

static inline float ql_ordered_int_to_float(int ord) {
    return as_type<float>(uint(ord ^ ((ord >> 31) & 0x7fffffff)));
}

static inline void ql_head_eval_cand(
    const thread float* wv, half s_h, half b_h, bool g_bad,
    thread uint* q_out, thread float& e2_f, thread float& e2_h,
    thread float& max_err, thread bool& ovf
) {
    const float sc_f = float(s_h), bi_f = float(b_h);
    const half top_h = fma(15.0h, s_h, b_h);
    const bool bad = g_bad || !isfinite(sc_f) || !isfinite(bi_f) || sc_f < 0.0f
        || abs(bi_f) > 65504.0f || abs(fma(15.0f, sc_f, bi_f)) > 65504.0f
        || !isfinite(float(top_h));
    ovf = simd_any(bad);
    const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    float lf = 0.0f, lh = 0.0f, lmax = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint q = (sc_f > 0.0f) ? uint(clamp(rint((wv[j] - bi_f) * inv_s), 0.0f, 15.0f)) : 0u;
        q_out[j] = q;
        const float wf = fma(float(q), sc_f, bi_f);
        const float wh = float(fma(half(q), s_h, b_h));
        const float df = wv[j] - wf, dh = wv[j] - wh;
        lf = fma(df, df, lf);
        lh = fma(dh, dh, lh);
        lmax = max(lmax, max(abs(df), abs(dh)));
    }
    e2_f = simd_sum(lf);
    e2_h = simd_sum(lh);
    max_err = simd_max(lmax);
    if (!isfinite(e2_f) || !isfinite(e2_h) || !isfinite(max_err)) ovf = true;
}

// 1 threadgroup of 256 threads (8 simdgroups of 32 lanes) packs 1 vocab row:
// simdgroup g256 in 0..7 owns one 256-element group; each lane owns 8 weights.
kernel void qwen4_head_pack(
    const device uint* w [[buffer(0)]], const device bfloat* s [[buffer(1)]],
    const device bfloat* b [[buffer(2)]], device uchar* packed_bytes [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid;
    if (row >= QL_HEAD_V) return;

    const uint g64 = sg * 4u + (lane >> 3u);
    const float sc64 = float(s[ulong(row) * 32ul + g64]);
    const float bi64 = float(b[ulong(row) * 32ul + g64]);
    const uint blk16 = sg * 16u + (lane >> 1u);
    const device uint* wp = w + ulong(row) * 384ul + ulong(blk16) * 3ul;
    half4 h0, h1, h2, h3;
    ql_unpack16_q6_h4_words(wp[0], wp[1], wp[2], h0, h1, h2, h3);
    const float4 flo = fma(float4((lane & 1u) == 0u ? h0 : h2), sc64, bi64);
    const float4 fhi = fma(float4((lane & 1u) == 0u ? h1 : h3), sc64, bi64);
    float wv[8] = { flo.x, flo.y, flo.z, flo.w, fhi.x, fhi.y, fhi.z, fhi.w };

    bool bad = false;
    float l_min = wv[0], l_max = wv[0], l_sum = 0.0f, l_w2 = 0.0f, l_max_abs = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const float v = wv[j];
        if (!isfinite(v) || abs(v) > 1e15f) bad = true;
        l_min = min(l_min, v);
        l_max = max(l_max, v);
        l_sum += v;
        l_w2 = fma(v, v, l_w2);
        l_max_abs = max(l_max_abs, abs(v));
    }
    const bool g_bad = simd_any(bad);
    const float g_min = simd_min(l_min), g_max = simd_max(l_max);
    const float g_sum = simd_sum(l_sum), g_w2 = simd_sum(l_w2);
    const float g_max_abs = simd_max(l_max_abs);

    // Candidate 0: exact min-max affine Q4
    const half s0_h = half((g_max - g_min) * (1.0f / 15.0f));
    const half b0_h = half(g_min);
    uint q0[8];
    float e0_f, e0_h, max_e0;
    bool ovf0;
    ql_head_eval_cand(wv, s0_h, b0_h, g_bad, q0, e0_f, e0_h, max_e0, ovf0);

    // Candidate 1: clipped +/-2.5*std + 2-step closed-form OLS refit (~1.8x tighter L2 residual on Gaussian weights)
    const float mean = g_sum * (1.0f / 256.0f);
    float l_var = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const float d = wv[j] - mean;
        l_var = fma(d, d, l_var);
    }
    const float stdev = sqrt(simd_sum(l_var) * (1.0f / 256.0f));
    const float c_lo = max(g_min, mean - 2.5f * stdev);
    const float c_hi = min(g_max, mean + 2.5f * stdev);
    half s1_h = half((c_hi - c_lo) * (1.0f / 15.0f));
    half b1_h = half(c_lo);
    #pragma unroll
    for (uint iter = 0u; iter < 2u; ++iter) {
        const float sc_f = float(s1_h), bi_f = float(b1_h);
        const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        float lq = 0.0f, lqq = 0.0f, lqw = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float qf = (sc_f > 0.0f) ? clamp(rint((wv[j] - bi_f) * inv_s), 0.0f, 15.0f) : 0.0f;
            lq += qf;
            lqq = fma(qf, qf, lqq);
            lqw = fma(qf, wv[j], lqw);
        }
        const float sq = simd_sum(lq), sqq = simd_sum(lqq), sqw = simd_sum(lqw);
        const float denom = 256.0f * sqq - sq * sq;
        if (denom > 1e-4f) {
            const float sn = (256.0f * sqw - sq * g_sum) / denom;
            const float bn = (g_sum - sn * sq) * (1.0f / 256.0f);
            if (isfinite(sn) && isfinite(bn) && sn >= 0.0f && abs(bn) <= 65504.0f && abs(fma(15.0f, sn, bn)) <= 65504.0f) {
                s1_h = half(sn);
                b1_h = half(bn);
            }
        }
    }
    uint q1[8];
    float e1_f, e1_h, max_e1;
    bool ovf1;
    ql_head_eval_cand(wv, s1_h, b1_h, g_bad, q1, e1_f, e1_h, max_e1, ovf1);

    const float score0 = ovf0 ? INFINITY : max(e0_f, e0_h);
    const float score1 = ovf1 ? INFINITY : max(e1_f, e1_h);
    const bool use1 = score1 < score0;
    const half best_s = use1 ? s1_h : s0_h;
    const half best_b = use1 ? b1_h : b0_h;
    const float best_e2 = use1 ? max(e1_f, e1_h) : max(e0_f, e0_h);
    const float best_max_e = use1 ? max_e1 : max_e0;
    const bool best_ovf = use1 ? ovf1 : ovf0;
    uint q[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) q[j] = use1 ? q1[j] : q0[j];

    // Zero-swizzle SWAR nibble layout: (q0,q1) at bits (0,16), (q2,q3) at (4,20), (q4,q5) at (8,24), (q6,q7) at (12,28)
    const uint packed_w =
        (q[0])        | (q[2] <<  4u) | (q[4] <<  8u) | (q[6] << 12u) |
        (q[1] << 16u) | (q[3] << 20u) | (q[5] << 24u) | (q[7] << 28u);

    device uint* q4_out = reinterpret_cast<device uint*>(packed_bytes);
    device half2* sb_out = reinterpret_cast<device half2*>(packed_bytes + QL_HEAD_SB_OFF);
    device float2* err_out = reinterpret_cast<device float2*>(packed_bytes + QL_HEAD_ERR_OFF);
    q4_out[ulong(row) * 256ul + sg * 32u + lane] = packed_w;

    threadgroup float tg_e2[8], tg_w2[8], tg_me[8], tg_mw[8];
    threadgroup uint  tg_bad[8];
    if (lane == 0u) {
        sb_out[ulong(row) * 8ul + sg] = half2(best_s, best_b);
        tg_e2[sg] = best_e2;
        tg_w2[sg] = g_w2;
        tg_me[sg] = best_max_e;
        tg_mw[sg] = g_max_abs;
        tg_bad[sg] = uint(best_ovf || !isfinite(g_w2));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float te2 = 0.0f, tw2 = 0.0f, tme = 0.0f, tmw = 0.0f;
        uint any_bad = 0u;
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            te2 += tg_e2[g];
            tw2 += tg_w2[g];
            tme = max(tme, tg_me[g]);
            tmw = max(tmw, tg_mw[g]);
            any_bad |= tg_bad[g];
        }
        if (any_bad != 0u || !isfinite(te2) || !isfinite(tw2)) {
            err_out[row] = float2(INFINITY, INFINITY);
        } else {
            const float e_l2 = (te2 == 0.0f && tme > 0.0f) ? (tme * 46.0f) : (sqrt(te2) * 1.002f);
            const float w_l2 = (tw2 == 0.0f && tmw > 0.0f) ? (tmw * 46.0f) : (sqrt(tw2) * 1.002f);
            err_out[row] = float2(e_l2, w_l2);
        }
    }
}

static inline float qwen4_head_value(const device bfloat* x, const device uint* w, const device bfloat* s,
                                     const device bfloat* b, uint row, uint lane) {
    float a[1] = {}, c[1] = {};
    ql_accum_pair<6u, 64u, 1u>(x, w + ulong(row) * 384ul + lane * 3u, s + ulong(row) * 32ul, b + ulong(row) * 32ul,
                               1u, 2048u, 0ul, 0ul, lane, a, c);
    return float(bfloat(simd_sum(a[0])));
}

// Computes per-row (x_l2, x_w_coeff), initializes threshold[r] = ordered(-INF), count[r] = 0,
// and clears the 256 per-row seed buckets ids[r * QL_HEAD_V + 0..255].
// Dispatch: (1, M, 1) TGs of 128 threads (4 simdgroups).
kernel void qwen4_head_prep_x(
    const device bfloat* x [[buffer(0)]], device float2* x_stats [[buffer(1)]],
    device int* threshold [[buffer(2)]], device uint* count [[buffer(3)]],
    device uint* ids [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = tgid.y, tid = sg * 32u + lane;
    const ulong id_base = ulong(r) * QL_HEAD_V;
    ids[id_base + tid] = 0u;
    ids[id_base + tid + 128u] = 0u;

    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + ulong(r) * 2048ul + tid * 16u);
    float l_sq = 0.0f, l_sub_sq = 0.0f, l_max_abs = 0.0f, l_max_sub = 0.0f;
    bool bad = false;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float4 xv = float4(xr[j]);
        const float4 ax = abs(xv);
        if (any(!isfinite(xv)) || any(ax > 65504.0f)) bad = true;
        l_sq += dot(xv, xv);
        const float4 dv = xv - float4(q4_clamp_h4(xv));
        l_sub_sq += dot(dv, dv);
        const float4 adv = abs(dv);
        l_max_abs = max(l_max_abs, max(max(ax.x, ax.y), max(ax.z, ax.w)));
        l_max_sub = max(l_max_sub, max(max(adv.x, adv.y), max(adv.z, adv.w)));
    }
    const float s_sq = simd_sum(l_sq), s_sub = simd_sum(l_sub_sq);
    const float s_ma = simd_max(l_max_abs), s_ms = simd_max(l_max_sub);
    const uint s_bad = uint(simd_any(bad));

    threadgroup float tg_sq[4], tg_sub[4], tg_ma[4], tg_ms[4];
    threadgroup uint  tg_bad[4];
    if (lane == 0u) {
        tg_sq[sg] = s_sq; tg_sub[sg] = s_sub;
        tg_ma[sg] = s_ma; tg_ms[sg] = s_ms;
        tg_bad[sg] = s_bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        const float tot_sq = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]);
        const float tot_sub = (tg_sub[0] + tg_sub[1]) + (tg_sub[2] + tg_sub[3]);
        const float tot_ma = max(max(tg_ma[0], tg_ma[1]), max(tg_ma[2], tg_ma[3]));
        const float tot_ms = max(max(tg_ms[0], tg_ms[1]), max(tg_ms[2], tg_ms[3]));
        const uint any_bad = tg_bad[0] | tg_bad[1] | tg_bad[2] | tg_bad[3];
        if (any_bad != 0u || !isfinite(tot_sq) || (tot_ma > 0.0f && (tot_sq == 0.0f || tot_ma < 1e-15f))) {
            x_stats[r] = float2(INFINITY, INFINITY);
        } else {
            const float x_l2 = sqrt(tot_sq) * 1.002f;
            const float x_sub_l2 = (tot_sub == 0.0f && tot_ms > 0.0f) ? (tot_ms * 46.0f) : (sqrt(tot_sub) * 1.002f);
            x_stats[r] = float2(x_l2, x_sub_l2 + 2e-4f * x_l2);
        }
        threshold[r] = int(0x807fffffu); // ordered(-INFINITY)
        count[r] = 0u;
    }
}

static inline uint ql_head_pack_seed_key(float v, uint tgid, uint local_col) {
    const uint u = as_type<uint>(v);
    const uint ord_u = (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    const uint local_id = ((tgid >> 8u) << 5u) | (local_col & 31u);
    return (ord_u & 0xfffffc00u) | local_id;
}

static inline float ql_head_dot8_swar(uint w, float4 xlo, float4 xhi) {
    const half2 p01 = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p23 = as_type<half2>(((w >>  4u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p45 = as_type<half2>(((w >>  8u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p67 = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    return dot(xlo, float4(half4(p01, p23))) + dot(xhi, float4(half4(p45, p67)));
}

static inline void ql_head_dequant8_swar_tg(uint w, half2 sc2, half2 bi2, threadgroup half4* dst) {
    const half2 p01 = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p23 = as_type<half2>(((w >>  4u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p45 = as_type<half2>(((w >>  8u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p67 = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    dst[0] = half4(fma(p01, sc2, bi2), fma(p23, sc2, bi2));
    dst[1] = half4(fma(p45, sc2, bi2), fma(p67, sc2, bi2));
}

template <uint BM>
static inline void ql_head_coarse_mma(
    const device bfloat* x, const device float2* x_stats, const device uchar* packed_bytes,
    device bfloat* ub, device atomic_uint* ids, uint M,
    uint tgid, uint sg, uint lane, threadgroup float* smem
) {
    constexpr uint BN = 32u, BK = 128u, BK_PAD = 136u, STAGE_LD = 36u;
    constexpr uint TM = BM / 8u, ROWS_PER_SG = BM / 4u;

    const uint y_col = tgid * BN;
    const uint tid = sg * 32u + lane;
    const device uint4* q4_u4 = reinterpret_cast<const device uint4*>(packed_bytes);
    const device half2* sb_ptr = reinterpret_cast<const device half2*>(packed_bytes + QL_HEAD_SB_OFF);
    const device float2* err_ptr = reinterpret_cast<const device float2*>(packed_bytes + QL_HEAD_ERR_OFF);

    threadgroup half* Xs = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* Ws = Xs + BM * BK_PAD;

    const uint xr = (BM == 8u) ? (tid >> 4u) : (tid >> 3u);
    const uint xc = (BM == 8u) ? ((tid & 15u) << 3u) : ((tid & 7u) << 4u);
    const uint wr = tid >> 2u;
    const uint wc_blk = tid & 3u;
    const uint wc = wc_blk << 5u;
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wc);

    simdgroup_float8x8 acc[TM];
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        acc[tm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const ulong w_row = ulong(y_col + wr);
    uint4 pf_w4 = q4_u4[w_row * 64ul + wc_blk];
    half2 pf_sb = sb_ptr[w_row * 8ul];

    for (uint k = 0u; k < 2048u; k += BK) {
        if (xr < M) {
            const device uint4* xp = reinterpret_cast<const device uint4*>(x + ulong(xr) * 2048ul + k + xc);
            const uint4 r0 = xp[0];
            xdst[0] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(r0.xy)));
            xdst[1] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(r0.zw)));
            if (BM == 16u) {
                const uint4 r1 = xp[1];
                xdst[2] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(r1.xy)));
                xdst[3] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(r1.zw)));
            }
        } else {
            xdst[0] = half4(0.0h);
            xdst[1] = half4(0.0h);
            if (BM == 16u) {
                xdst[2] = half4(0.0h);
                xdst[3] = half4(0.0h);
            }
        }
        const half2 sc2 = half2(pf_sb.x), bi2 = half2(pf_sb.y);
        ql_head_dequant8_swar_tg(pf_w4.x, sc2, bi2, wdst + 0u);
        ql_head_dequant8_swar_tg(pf_w4.y, sc2, bi2, wdst + 2u);
        ql_head_dequant8_swar_tg(pf_w4.z, sc2, bi2, wdst + 4u);
        ql_head_dequant8_swar_tg(pf_w4.w, sc2, bi2, wdst + 6u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nk = k + BK;
        if (nk < 2048u) {
            pf_w4 = q4_u4[w_row * 64ul + (nk >> 5u) + wc_blk];
            if ((nk & 128u) == 0u) pf_sb = sb_ptr[w_row * 8ul + (nk >> 8u)];
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 b_mat;
            simdgroup_load(b_mat, Ws + (sg * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < TM; ++tm) {
                simdgroup_half8x8 a_mat;
                simdgroup_load(a_mat, Xs + (tm * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[tm], a_mat, b_mat, acc[tm]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm)
        simdgroup_store(acc[tm], smem + (tm * 8u) * STAGE_LD + sg * 8u, STAGE_LD, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gn = y_col + lane;
    const float2 re = err_ptr[gn];
    const uint bucket = tgid & 255u;
    #pragma unroll
    for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
        const uint r = sg * ROWS_PER_SG + dr;
        if (r >= M) continue;
        const float2 xs = x_stats[r];
        const float approx = smem[r * STAGE_LD + lane];
        const float ub_raw = approx + fma(xs.x, re.x, fma(xs.y, re.y, 1e-5f));
        ub[ulong(r) * QL_HEAD_V + gn] = isfinite(ub_raw) ? bfloat(ub_raw) : bfloat(INFINITY);

        float bv = isfinite(approx) ? approx : -INFINITY;
        uint bi = lane;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u && isfinite(bv)) {
            atomic_fetch_max_explicit(ids + ulong(r) * QL_HEAD_V + bucket,
                                      ql_head_pack_seed_key(bv, tgid, bi), memory_order_relaxed);
        }
    }
}

// Non-persistent coarse Q4-g256 scan + exact Cauchy-Schwarz upper bound for M = 1..16.
// Dispatch: (7760, 1, 1) TGs of 128 threads with dynamic threadgroup(0) smem:
//   M=1 -> 4,160 B (4 KB x-cache, zero register bloat!), M=2..8 -> 10,880 B (BM=8 BK=128), M=9..16 -> 13,056 B (BM=16 BK=128).
kernel void qwen4_head_coarse(
    const device bfloat* x [[buffer(0)]], const device float2* x_stats [[buffer(1)]],
    const device uchar* packed_bytes [[buffer(2)]], device bfloat* ub [[buffer(3)]],
    device atomic_uint* ids [[buffer(4)]], constant uint& M [[buffer(5)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (M > 1u) {
        if (M <= 8u) ql_head_coarse_mma<8u>(x, x_stats, packed_bytes, ub, ids, M, tgid, sg, lane, smem);
        else         ql_head_coarse_mma<16u>(x, x_stats, packed_bytes, ub, ids, M, tgid, sg, lane, smem);
        return;
    }

    // M == 1 fast path: 1 TG = 32 vocab rows (4 SGs x 8 rows/SG); cache x[0..2047] in 4 KB threadgroup mem
    // so register count stays low across the entire kernel (improving occupancy for BM=8 and BM=16 too!).
    const device uint4* q4_u4 = reinterpret_cast<const device uint4*>(packed_bytes);
    const device half2* sb_ptr = reinterpret_cast<const device half2*>(packed_bytes + QL_HEAD_SB_OFF);
    const device float2* err_ptr = reinterpret_cast<const device float2*>(packed_bytes + QL_HEAD_ERR_OFF);

    const uint tid = sg * 32u + lane;
    threadgroup uint4* x_tg_u4 = reinterpret_cast<threadgroup uint4*>(smem);
    const device uint4* x_in_u4 = reinterpret_cast<const device uint4*>(x);
    x_tg_u4[tid]        = x_in_u4[tid];
    x_tg_u4[tid + 128u] = x_in_u4[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup ushort4* xp0 = reinterpret_cast<const threadgroup ushort4*>(smem) + lane * 8u;
    const threadgroup ushort4* xp1 = xp0 + 256u;
    float sx0 = 0.0f, sx1 = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const float4 f0 = q4_u16x4_to_f4(xp0[j]);
        sx0 += (f0.x + f0.y) + (f0.z + f0.w);
        const float4 f1 = q4_u16x4_to_f4(xp1[j]);
        sx1 += (f1.x + f1.y) + (f1.z + f1.w);
    }

    const float2 xs = x_stats[0];
    const uint g0 = lane >> 3u, g1 = 4u + g0;
    const uint row_base = tgid * 32u + sg * 8u;
    float best = -INFINITY;
    uint best_col = sg * 8u;

    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
        const uint r_id = row_base + t;
        const uint4 w0 = q4_u4[ulong(r_id) * 64ul + lane];
        const half2 sb0 = sb_ptr[ulong(r_id) * 8ul + g0];
        const float d0 =
            ql_head_dot8_swar(w0.x, q4_u16x4_to_f4(xp0[0]), q4_u16x4_to_f4(xp0[1])) +
            ql_head_dot8_swar(w0.y, q4_u16x4_to_f4(xp0[2]), q4_u16x4_to_f4(xp0[3])) +
            ql_head_dot8_swar(w0.z, q4_u16x4_to_f4(xp0[4]), q4_u16x4_to_f4(xp0[5])) +
            ql_head_dot8_swar(w0.w, q4_u16x4_to_f4(xp0[6]), q4_u16x4_to_f4(xp0[7]));
        float acc = fma(float(sb0.x), d0, float(sb0.y) * sx0);

        const uint4 w1 = q4_u4[ulong(r_id) * 64ul + 32u + lane];
        const half2 sb1 = sb_ptr[ulong(r_id) * 8ul + g1];
        const float d1 =
            ql_head_dot8_swar(w1.x, q4_u16x4_to_f4(xp1[0]), q4_u16x4_to_f4(xp1[1])) +
            ql_head_dot8_swar(w1.y, q4_u16x4_to_f4(xp1[2]), q4_u16x4_to_f4(xp1[3])) +
            ql_head_dot8_swar(w1.z, q4_u16x4_to_f4(xp1[4]), q4_u16x4_to_f4(xp1[5])) +
            ql_head_dot8_swar(w1.w, q4_u16x4_to_f4(xp1[6]), q4_u16x4_to_f4(xp1[7]));
        acc = fma(float(sb1.x), d1, fma(float(sb1.y), sx1, acc));

        const float v = simd_sum(acc);
        if (lane == 0u) {
            const float2 re = err_ptr[r_id];
            const float ub_raw = v + fma(xs.x, re.x, fma(xs.y, re.y, 1e-5f));
            ub[r_id] = isfinite(ub_raw) ? bfloat(ub_raw) : bfloat(INFINITY);
            if (isfinite(v) && v > best) { best = v; best_col = sg * 8u + t; }
        }
    }

    threadgroup float* tg_bv = smem + 1024u;
    threadgroup uint*  tg_bc = reinterpret_cast<threadgroup uint*>(smem + 1028u);
    if (lane == 0u) { tg_bv[sg] = best; tg_bc[sg] = best_col; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = tg_bv[0];
        uint bc = tg_bc[0];
        #pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            if (tg_bv[s] > bv || (tg_bv[s] == bv && tg_bc[s] < bc)) { bv = tg_bv[s]; bc = tg_bc[s]; }
        }
        if (isfinite(bv)) {
            atomic_fetch_max_explicit(ids + (tgid & 255u),
                                      ql_head_pack_seed_key(bv, tgid, bc), memory_order_relaxed);
        }
    }
}

// Evaluates 256 exact Q6 seed rows per batch item; updates order-preserving atomic_max threshold[r].
// Dispatch: (64, M, 1) TGs of 128 threads (4 simdgroups).
kernel void qwen4_head_seed(
    const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
    const device bfloat* s [[buffer(2)]], const device bfloat* b [[buffer(3)]],
    const device uint* ids [[buffer(4)]], device atomic_int* threshold [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = group.y, g = group.x * 4u + sg;
    const uint key = ids[ulong(r) * QL_HEAD_V + g];
    const uint local_id = key & 1023u;
    const uint row = ((((local_id >> 5u) << 8u) | g) << 5u) | (local_id & 31u);
    if (row >= QL_HEAD_V) return;
    const float v = qwen4_head_value(x + ulong(r) * 2048ul, w, s, b, row, lane);
    if (lane == 0u && (as_type<uint>(v) & 0x7fffffffu) <= 0x7f800000u)
        atomic_fetch_max_explicit(threshold + r, ql_float_to_ordered_int(v), memory_order_relaxed);
}

kernel void qwen4_head_filter(
    const device bfloat* ub [[buffer(0)]], const device int* threshold [[buffer(1)]],
    device uint* ids [[buffer(2)]], device atomic_uint* count [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint idx = gid.x, r = gid.y;
    const ulong off_r = ulong(r) * QL_HEAD_V;
    const float u_val = float(ub[off_r + idx]);
    const float thr = ql_ordered_int_to_float(threshold[r]);
    const uint keep = uint(u_val >= thr || (as_type<uint>(u_val) & 0x7fffffffu) >= 0x7f800000u);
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
    const device uint* ids_r = ids + ulong(r) * QL_HEAD_V;
    const uint cnt = count[r];
    float best = -INFINITY;
    int bestID = -1;
    for (uint p = g; p < cnt; p += 1024u) {
        const int row = ids_r[p];
        ql_argmax_update(qwen4_head_value(xr, w, s, b, row, lane), row, best, bestID);
    }
    if (lane == 0u) {
        const ulong out_i = ulong(r) * 1024ul + g;
        values[out_i] = best;
        out_ids[out_i] = bestID;
    }
}
