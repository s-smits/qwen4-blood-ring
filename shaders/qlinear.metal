// =============================================================================
// qlinear.metal — Apple7 (M1) Tuned Standalone Metal 3.1 Quantized Linear Kernels
// =============================================================================
// Replaces ALL MLX mx.quantized_matmul / nn.QuantizedLinear calls in
// Qwen4-35B-A3B-oQ4e-mtp with zero-copy mmap weight slices and BF16 I/O.
//
// Supported affine quantization formats (w = q * scale + bias):
//   - Q4 g64  : 4-bit unsigned packed LE uint32_t, group_size=64,  scales/biases BF16
//   - Q6 g64  : 6-bit unsigned packed LE uint32_t, group_size=64,  scales/biases BF16
//   - Q8 g64  : 8-bit unsigned packed LE uint32_t, group_size=64,  scales/biases BF16
//   - Q8 g128 : 8-bit unsigned packed LE uint32_t, group_size=128, scales/biases BF16
//
// Decode uses FP32 QMV with exact integer unpack for M=1..4. QMM uses
// BF16-rounded affine weights, BF16 matrix inputs and FP32 accumulation.
// The 8x32 and 16x32 specialisations cover M=5..16. Larger prefill batches
// keep 32x64 tiles and adapt the final tile to the remaining rows.
//
#include "common.h"

// Bit-Exact 16-Weight Dequant & Epilogue Helpers (all prefixed ql_)
// -----------------------------------------------------------------------------
// All packed weights use scalar uint32_t reads (4-byte alignment requirement),
// remaining 100% safe for zero-copy mmap safetensors slices (min_align = 8)
// and 6-bit 3-word (12-byte) lane strides.

template <uint BITS>
static inline constexpr uint ql_words_per_16() {
    return (16u * BITS) / 32u; // Q4 -> 2, Q6 -> 3, Q8 -> 4
}

template <uint GS>
static inline constexpr uint ql_gs_shift() {
    return (GS == 128u) ? 7u : 6u;
}

// Shift-free Q4 dequant into 4 float4s using power-of-two nibble-mask scaling
// (folds sc * {1, 1/16, 1/256, 1/4096} + bi into 1 FMA per float4).
static inline void ql_dequant16_q4_f4(
    const device uint32_t* w,
    float sc,
    float bi,
    thread float4& o0,
    thread float4& o1,
    thread float4& o2,
    thread float4& o3
) {
    const ushort4 u = as_type<ushort4>(uint2(w[0], w[1]));
    const float4 ks = float4(sc, sc * 0.0625f, sc * 0.00390625f, sc * 0.000244140625f);
    o0 = fma(float4(u.x & 0x000Fu, u.x & 0x00F0u, u.x & 0x0F00u, u.x & 0xF000u), ks, bi);
    o1 = fma(float4(u.y & 0x000Fu, u.y & 0x00F0u, u.y & 0x0F00u, u.y & 0xF000u), ks, bi);
    o2 = fma(float4(u.z & 0x000Fu, u.z & 0x00F0u, u.z & 0x0F00u, u.z & 0xF000u), ks, bi);
    o3 = fma(float4(u.w & 0x000Fu, u.w & 0x00F0u, u.w & 0x0F00u, u.w & 0xF000u), ks, bi);
}

// Bit-for-bit identical to m1_verify_qmv.py _unpack_source(bits=6, vpt=16)
// and MLX affine_quantized.h 3-byte/4-weight little-endian 6-bit packing.
// Exact integer q unpack into half4 (0..15 / 0..63 / 0..255 are 100% EXACT in FP16!).
// Q4, Q6 and Q8 all use SWAR 0x64006400u bit-packing (FP16 1024.0h + q - 1024.0h) to avoid
// 32-wide uint->float SFU conversions on Apple7.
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

static inline void ql_unpack16_q6_h4(
    const device uint32_t* w,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
) {
    ql_unpack16_q6_h4_words(w[0], w[1], w[2], o0, o1, o2, o3);
}

static inline void ql_dequant16_q6_f4(
    const device uint32_t* w,
    float sc,
    float bi,
    thread float4& o0,
    thread float4& o1,
    thread float4& o2,
    thread float4& o3
) {
    half4 h0, h1, h2, h3;
    ql_unpack16_q6_h4(w, h0, h1, h2, h3);
    o0 = fma(float4(h0), sc, bi);
    o1 = fma(float4(h1), sc, bi);
    o2 = fma(float4(h2), sc, bi);
    o3 = fma(float4(h3), sc, bi);
}

static inline float4 ql_unpack4_q8_swar(uint32_t w) {
    const half2 lo = as_type<half2>((w & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    const half2 hi = as_type<half2>(((w >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    return float4(lo.x, hi.x, lo.y, hi.y);
}

static inline void ql_dequant16_q8_f4(
    const device uint32_t* w,
    float sc,
    float bi,
    thread float4& o0,
    thread float4& o1,
    thread float4& o2,
    thread float4& o3
) {
    o0 = fma(ql_unpack4_q8_swar(w[0]), sc, bi);
    o1 = fma(ql_unpack4_q8_swar(w[1]), sc, bi);
    o2 = fma(ql_unpack4_q8_swar(w[2]), sc, bi);
    o3 = fma(ql_unpack4_q8_swar(w[3]), sc, bi);
}

// Exact integer q unpack into half4 (0..15 / 0..63 / 0..255 are 100% EXACT in FP16!).
// Q4 and Q8 use SWAR 0x64006400u bit-packing (FP16 1024.0h + q - 1024.0h) to avoid
// 32-wide uint->float SFU conversions on Apple7; Q6 uses direct exact bit extraction.
static inline void ql_unpack16_q4_h4(
    const device uint32_t* w,
    thread half4& o0,
    thread half4& o1,
    thread half4& o2,
    thread half4& o3
) {
    const uint w0 = w[0];
    const uint w1 = w[1];
    const half2 p04 = as_type<half2>((w0 & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p15 = as_type<half2>(((w0 >>  4u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p26 = as_type<half2>(((w0 >>  8u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 p37 = as_type<half2>(((w0 >> 12u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    o0 = half4(p04.x, p15.x, p26.x, p37.x);
    o1 = half4(p04.y, p15.y, p26.y, p37.y);
    const half2 q04 = as_type<half2>((w1 & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 q15 = as_type<half2>(((w1 >>  4u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 q26 = as_type<half2>(((w1 >>  8u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    const half2 q37 = as_type<half2>(((w1 >> 12u) & 0x000F000Fu) | 0x64006400u) - 1024.0h;
    o2 = half4(q04.x, q15.x, q26.x, q37.x);
    o3 = half4(q04.y, q15.y, q26.y, q37.y);
}

static inline void ql_unpack16_q8_h4_words(
    uint w0, uint w1, uint w2, uint w3,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
) {
    const half2 a02 = as_type<half2>((w0 & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    const half2 a13 = as_type<half2>(((w0 >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    o0 = half4(a02.x, a13.x, a02.y, a13.y);
    const half2 b02 = as_type<half2>((w1 & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    const half2 b13 = as_type<half2>(((w1 >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    o1 = half4(b02.x, b13.x, b02.y, b13.y);
    const half2 c02 = as_type<half2>((w2 & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    const half2 c13 = as_type<half2>(((w2 >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    o2 = half4(c02.x, c13.x, c02.y, c13.y);
    const half2 d02 = as_type<half2>((w3 & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    const half2 d13 = as_type<half2>(((w3 >> 8u) & 0x00FF00FFu) | 0x64006400u) - 1024.0h;
    o3 = half4(d02.x, d13.x, d02.y, d13.y);
}

static inline void ql_unpack16_q8_h4(
    const device uint32_t* w,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
) {
    ql_unpack16_q8_h4_words(w[0], w[1], w[2], w[3], o0, o1, o2, o3);
}

template <uint BITS>
static inline void ql_unpack16_h4(
    const device uint32_t* w,
    thread half4& o0,
    thread half4& o1,
    thread half4& o2,
    thread half4& o3
) {
    if (BITS == 4u) {
        ql_unpack16_q4_h4(w, o0, o1, o2, o3);
    } else if (BITS == 6u) {
        ql_unpack16_q6_h4(w, o0, o1, o2, o3);
    } else {
        ql_unpack16_q8_h4(w, o0, o1, o2, o3);
    }
}

// Dequantize 16 weights in exact FP32 (preventing FP16 subnormal underflow on tiny
// Q8 scales) and clamp to finite FP16 before storing to threadgroup half4 tiles.
template <uint BITS>
static inline void ql_dequant16_to_tg_half4(
    const device uint32_t* w,
    float sc,
    float bi,
    threadgroup half4* dst
) {
    float4 f0, f1, f2, f3;
    if (BITS == 4u) {
        ql_dequant16_q4_f4(w, sc, bi, f0, f1, f2, f3);
    } else if (BITS == 6u) {
        ql_dequant16_q6_f4(w, sc, bi, f0, f1, f2, f3);
    } else {
        ql_dequant16_q8_f4(w, sc, bi, f0, f1, f2, f3);
    }
    dst[0] = half4(clamp(float4(bfloat4(f0)), -65504.0f, 65504.0f));
    dst[1] = half4(clamp(float4(bfloat4(f1)), -65504.0f, 65504.0f));
    dst[2] = half4(clamp(float4(bfloat4(f2)), -65504.0f, 65504.0f));
    dst[3] = half4(clamp(float4(bfloat4(f3)), -65504.0f, 65504.0f));
}

// Keep BF16 input range through matrix multiplication.
template <uint BITS>
static inline void ql_dequant16_to_tg_bfloat4(
    const device uint32_t* w,
    float sc,
    float bi,
    threadgroup bfloat4* dst
) {
    float4 f0, f1, f2, f3;
    if (BITS == 4u) {
        ql_dequant16_q4_f4(w, sc, bi, f0, f1, f2, f3);
    } else if (BITS == 6u) {
        ql_dequant16_q6_f4(w, sc, bi, f0, f1, f2, f3);
    } else {
        ql_dequant16_q8_f4(w, sc, bi, f0, f1, f2, f3);
    }
    dst[0] = bfloat4(f0);
    dst[1] = bfloat4(f1);
    dst[2] = bfloat4(f2);
    dst[3] = bfloat4(f3);
}

static inline void ql_store_elem(device bfloat* dst, float v, uint flags) {
    if ((flags & 1u) != 0u) {
        v += float(*dst);
    }
    *dst = bfloat(v);
}

static inline void ql_store_vec4(device bfloat* dst, float4 v, uint flags, bool aligned4) {
    if ((flags & 1u) != 0u) {
        if (aligned4) {
            v += float4(*reinterpret_cast<const device bfloat4*>(dst));
        } else {
            v += float4(float(dst[0]), float(dst[1]), float(dst[2]), float(dst[3]));
        }
    }
    if (aligned4) {
        *reinterpret_cast<device bfloat4*>(dst) = bfloat4(v);
    } else {
        dst[0] = bfloat(v.x);
        dst[1] = bfloat(v.y);
        dst[2] = bfloat(v.z);
        dst[3] = bfloat(v.w);
    }
}

// =============================================================================
// SECTION 1: Decode / Verify Multi-Row QMV (Apple7 M1 d2 — 0 B SRAM, ~46 regs)
// =============================================================================
// Load each activation once for two output columns. Zero strides repeat
// the first column for an odd tail or a single scan candidate.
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
        const float sa = float(s0_base[g]);
        const float ba = float(b0_base[g]);
        const float sc = float(s0_base[Kg_c + g]);
        const float bc = float(b0_base[Kg_c + g]);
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

// Four complete output columns. Fixed row counts avoid per-row bounds
// checks. The canonical Q6 head also supplies constant input strides.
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
    const device bfloat* x,
    const device uint32_t* w,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* y_base,
    uint M,
    uint K,
    uint N,
    uint w_stride_in,
    uint g_stride_in,
    uint out_stride,
    uint out_col_off,
    uint out_row,
    uint epilogue_flags,
    uint simd_lid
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
            const ulong Kw_c = has_c ? Kw : 0ul;
            const ulong Kg_c = has_c ? Kg : 0ul;
            const ulong r_base = ulong(out_row + rb);
            ql_qmv_d2_pair<BITS, GS, 4u>(
                xm,
                w + r_base * Kw + ulong(simd_lid) * ulong(WORDS),
                scales + r_base * Kg,
                biases + r_base * Kg,
                ym,
                m_rem, K, Kw_c, Kg_c, out_stride, out_col_off, out_row + rb, has_c,
                epilogue_flags, simd_lid
            );
        }
    }
}

// QMV Entry Points:
//   Buffer bindings: 0=X, 1=W, 2=S, 3=B, 4=Y, 5=QLinearParams (32B)
//   Threadgroup: (32, 2, 1) or (64, 1, 1)  [2 simdgroups, 8 output rows/TG, 0B SRAM]
//   Grid TGs:    ((N + 7) / 8, 1, 1)

template <uint BITS, uint GS>
kernel void ql_qmv(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant QLinearParams& p [[buffer(5)]],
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
        x, w, scales, biases, y,
        p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u, out_row, p.flags, simd_lid
    );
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

// Reuse a Q6 row-pair for single and multi-row decode (M = 1..4).
// Retain the QMV reduction order and round before comparing so a BF16 tie goes to the lowest token.
// M = 1, 2: TG=(32, 2, 1) (2 SGs x 4 rows/SG = 8 rows/TG).
// M = 3, 4: TG=(32, 4, 1) (4 SGs x 2 rows/SG = 8 rows/TG): 1 row-pair per SG eliminates
//           best[M]/id[M] registers completely (-16 regs, zero M1 spills).
template <uint M>
kernel void ql_greedy(
    const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* values [[buffer(4)]], device int* ids [[buffer(5)]],
    constant QLinearParams& p [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (M >= 3u) {
        const uint row = group.x * 8u + sg * 2u;
        threadgroup float vs4[M][4];
        threadgroup int is4[M][4];
        if (row < p.N) {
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
                    float bv = -INFINITY;
                    int bi = -1;
                    if ((as_type<uint>(av) & 0x7fffffffu) <= 0x7f800000u) {
                        bv = av;
                        bi = int(row);
                    }
                    if (pair && (as_type<uint>(cv) & 0x7fffffffu) <= 0x7f800000u && (bi < 0 || cv > bv)) {
                        bv = cv;
                        bi = int(row + 1u);
                    }
                    vs4[r][sg] = bv;
                    is4[r][sg] = bi;
                }
            }
        } else if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < M; ++r) { vs4[r][sg] = -INFINITY; is4[r][sg] = -1; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < M) {
            float bv = -INFINITY;
            int bi = -1;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                if (is4[lane][s] >= 0 && (bi < 0 || vs4[lane][s] > bv)) {
                    bv = vs4[lane][s];
                    bi = is4[lane][s];
                }
            }
            const uint index = lane * ((p.N + 7u) / 8u) + group.x;
            values[index] = bv;
            ids[index] = bi;
        }
        return;
    }

    float best[M];
    int id[M];
    #pragma unroll
    for (uint r = 0u; r < M; ++r) { best[r] = -INFINITY; id[r] = -1; }
    const uint first = group.x * 8u + sg * 4u;
    for (uint row = first; row < min(first + 4u, p.N); row += 2u) {
        float a[M] = {}, c[M] = {};
        const bool pair = row + 1u < p.N;
        const ulong g = ulong(row) * p.g_stride;
        ql_accum_pair<6u, 64u, M>(
            x, w + ulong(row) * p.w_stride + lane * 3u, scales + g, biases + g,
            M, p.K, pair ? p.w_stride : 0u, pair ? p.g_stride : 0u, lane, a, c);
        #pragma unroll
        for (uint r = 0u; r < M; ++r) {
            const float av = float(bfloat(simd_sum(a[r]))), cv = float(bfloat(simd_sum(c[r])));
            if ((as_type<uint>(av) & 0x7fffffffu) <= 0x7f800000u && (id[r] < 0 || av > best[r])) {
                best[r] = av;
                id[r] = int(row);
            }
            if (pair && (as_type<uint>(cv) & 0x7fffffffu) <= 0x7f800000u && (id[r] < 0 || cv > best[r])) {
                best[r] = cv;
                id[r] = int(row + 1u);
            }
        }
    }
    threadgroup float vs[M][2];
    threadgroup int is[M][2];
    if (lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < M; ++r) { vs[r][sg] = best[r]; is[r][sg] = id[r]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        const uint i = is[lane][0] < 0 || vs[lane][1] > vs[lane][0] ? 1u : 0u;
        const uint index = lane * ((p.N + 7u) / 8u) + group.x;
        values[index] = vs[lane][i];
        ids[index] = is[lane][i];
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
// Reads X [M, K] ONCE and computes up to 4 projections directly from 4 separate
// zero-copy mmap'd (W, S, B) weight slices with ZERO weight-fusion RAM copy:
//   - GDN: qkv(8192) + z(4096) + b(32) + a(32)
//   - QSA: q(8192) + k(512) + v(512) + idx(640)
//   - MTP: k(512) + v(512) + idx(640) + unused(N3=0)
//
// QLinearFused4Params.flags:
//   bit0 == 1 -> split outputs into separate contiguous Y0[M,N0], Y1[M,N1], Y2[M,N2], Y3[M,N3]
//   bit0 == 0 -> packed output into single Y0[M, n_total] (Y1..Y3 ignored)
//
// Buffer bindings:
//   0=X, 1..3=(W0,S0,B0), 4..6=(W1,S1,B1), 7..9=(W2,S2,B2), 10..12=(W3,S3,B3),
//   13..16=(Y0,Y1,Y2,Y3), 17=QLinearFused4Params (48B)
// Threadgroup: (32, 2, 1) or (64, 1, 1)
// Grid TGs:    ((s0 + s1 + s2 + s3 + 1) / 2, 1, 1), where si = (Ni + 3) / 4

kernel void qwen4_qmv_fused4_q8_g64(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w0 [[buffer(1)]],
    const device bfloat* s0 [[buffer(2)]],
    const device bfloat* b0 [[buffer(3)]],
    const device uint32_t* w1 [[buffer(4)]],
    const device bfloat* s1 [[buffer(5)]],
    const device bfloat* b1 [[buffer(6)]],
    const device uint32_t* w2 [[buffer(7)]],
    const device bfloat* s2 [[buffer(8)]],
    const device bfloat* b2 [[buffer(9)]],
    const device uint32_t* w3 [[buffer(10)]],
    const device bfloat* s3 [[buffer(11)]],
    const device bfloat* b3 [[buffer(12)]],
    device bfloat* y0 [[buffer(13)]],
    device bfloat* y1 [[buffer(14)]],
    device bfloat* y2 [[buffer(15)]],
    device bfloat* y3 [[buffer(16)]],
    constant QLinearFused4Params& p [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    const uint sg0 = (p.N0 + 3u) >> 2;
    const uint sg1 = (p.N1 + 3u) >> 2;
    const uint sg2 = (p.N2 + 3u) >> 2;
    const uint sg3 = (p.N3 + 3u) >> 2;
    const uint gsg = tgid.x * 2u + simd_gid;

    const device uint32_t* w_sel;
    const device bfloat* s_sel;
    const device bfloat* b_sel;
    device bfloat* y_sel;
    uint local_row;
    uint proj_N;
    uint global_off;

    if (gsg < sg0) {
        w_sel = w0; s_sel = s0; b_sel = b0; y_sel = y0;
        local_row = gsg * 4u; proj_N = p.N0; global_off = 0u;
    } else if (gsg < sg0 + sg1) {
        w_sel = w1; s_sel = s1; b_sel = b1; y_sel = y1;
        local_row = (gsg - sg0) * 4u; proj_N = p.N1; global_off = p.N0;
    } else if (gsg < sg0 + sg1 + sg2) {
        w_sel = w2; s_sel = s2; b_sel = b2; y_sel = y2;
        local_row = (gsg - sg0 - sg1) * 4u; proj_N = p.N2; global_off = p.N0 + p.N1;
    } else if (gsg < sg0 + sg1 + sg2 + sg3) {
        w_sel = w3; s_sel = s3; b_sel = b3; y_sel = y3;
        local_row = (gsg - sg0 - sg1 - sg2) * 4u; proj_N = p.N3; global_off = p.N0 + p.N1 + p.N2;
    } else {
        return;
    }

    const bool split_out = (p.flags & 1u) != 0u;
    const uint n_total = (p.n_total != 0u) ? p.n_total : (p.N0 + p.N1 + p.N2 + p.N3);
    device bfloat* y_base = split_out ? y_sel : y0;
    const uint out_stride = split_out ? proj_N : n_total;
    const uint out_col_off = split_out ? 0u : global_off;

    ql_qmv_dispatch<8u, 64u>(
        x, w_sel, s_sel, b_sel, y_base,
        p.M, p.K, proj_N, p.w_stride, p.g_stride,
        out_stride, out_col_off, local_row, p.flags & Q4_INDEPENDENT_ROWS, simd_lid
    );
}

// =============================================================================
// SECTION 3: Four simdgroups per QMM tile, BK = 64
// =============================================================================
// BM=8/16, BN=32: one 16-weight unpack per lane, 5.625/6.75 KiB of tile storage.
// BM=32, BN=64: two unpacks per lane, 13.5 KiB. Short prefill tails keep BN=64.
// The same storage holds padded BF16 inputs and then the FP32 output tile.

template <uint BM, uint BN>
static inline void ql_qmm_store_rows(
    threadgroup float* smem,
    device bfloat* y_base,
    uint M,
    uint N,
    uint out_stride,
    uint out_col_off,
    uint y_row,
    uint y_col,
    uint epilogue_flags,
    uint tid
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

// MLX uses up to 512 output tiles for the Q8 split-K dispatch on M1.
// Reduce contiguous partitions in order in registers, without another pass.
// Fused projections are one wide matrix, regardless of the output layout.
template <uint GS>
static inline uint ql_partition_width(uint M, uint N, uint K) {
    if (M <= 16u) return K;
    const uint tiles = ((M + 31u) / 32u) * ((N + 31u) / 32u);
    const uint groups = K / GS;
    uint parts = max(1u, min(groups, 512u / tiles));
    while (groups % parts != 0u) --parts;
    return K / parts;
}

// Rare FP32 fallback when |x| > 65504, |w| > 65504, or K is not BK-aligned (BM <= 16, BN = 32):
// computes exact BF16-rounded affine products with zero extra simdgroup_matrix registers.
template <uint BITS, uint GS, uint BM, uint BN>
static inline void ql_qmm_fallback_fp32(
    const device bfloat* x,
    const device uint32_t* w,
    const device bfloat* scales,
    const device bfloat* biases,
    uint M, uint K, uint N,
    ulong Kw, ulong Kg,
    uint y_row, uint y_col,
    uint tid,
    threadgroup float* smem
) {
    constexpr uint STAGE_LD = BN + 4u;
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint r = idx / BN;
        const uint c = idx % BN;
        const uint gm = y_row + r;
        const uint gn = y_col + c;
        float sum = 0.0f;
        if (gm < M && gn < N) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + ulong(gm) * K);
            const device uint32_t* wp = w + ulong(gn) * Kw;
            const device bfloat* sp = scales + ulong(gn) * Kg;
            const device bfloat* bp = biases + ulong(gn) * Kg;
            for (uint k = 0u; k < K; k += 16u) {
                const uint g = k >> GS_SH;
                const float sc = float(sp[g]), bi = float(bp[g]);
                float4 w0, w1, w2, w3;
                if (BITS == 6u) ql_dequant16_q6_f4(wp + ulong(k >> 4) * WORDS, sc, bi, w0, w1, w2, w3);
                else ql_dequant16_q8_f4(wp + ulong(k >> 4) * WORDS, sc, bi, w0, w1, w2, w3);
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

// Native Apple7 simdgroup_half8x8 tile for BM=8/16, BK=128 (BM=8,BN=32: 128B cache-line aligned, 16 K-steps)
// or BK=64 (BM=16,BN=32). Software-prefetches next K-tile weights during MMA; lean overflow fallback.
template <uint BITS, uint GS, uint BM, uint BN, bool FUSED = false>
static inline bool ql_qmm_compute_tile_half(
    const device bfloat* x,
    const device uint32_t* w,
    const device bfloat* scales,
    const device bfloat* biases,
    uint M, uint K, uint N,
    uint w_stride_in, uint g_stride_in,
    uint y_row, uint y_col,
    uint simd_gid, uint simd_lid,
    threadgroup float* smem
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
    const uint xr = tid / (BK / X_PER_LANE);
    const uint xc = (tid * X_PER_LANE) % BK;
    const uint wr = tid / (BK / W_PER_LANE);
    const uint wc = (tid * W_PER_LANE) % BK;
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wc);
    const uint gm = y_row + xr;
    const uint gn = y_col + wr;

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

    // Software-prefetch first K-tile weights + scales/biases before K-loop.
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
            local_ovf |= uint(max_w > 65504.0f || !metal::isfinite(max_w));
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < W_CHUNKS; ++j) {
                half4 q0, q1, q2, q3;
                if (BITS == 6u) {
                    ql_unpack16_q6_h4_words(pf_w[j * 3u + 0u], pf_w[j * 3u + 1u], pf_w[j * 3u + 2u], q0, q1, q2, q3);
                } else {
                    ql_unpack16_q8_h4_words(pf_w[j * 4u + 0u], pf_w[j * 4u + 1u], pf_w[j * 4u + 2u], pf_w[j * 4u + 3u], q0, q1, q2, q3);
                }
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

        // Prefetch next K-tile weights from DRAM while hardware MMAs execute!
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
            for (uint tm = 0u; tm < TM; ++tm) {
                #pragma clang loop unroll(full)
                for (uint tn = 0u; tn < TN; ++tn) {
                    thread auto& frag = acc[tm][tn].thread_elements();
                    running[tm][tn] += float2(frag[0], frag[1]);
                    frag[0] = nk == K ? running[tm][tn].x : 0.0f;
                    frag[1] = nk == K ? running[tm][tn].y : 0.0f;
                }
            }
        }
    }

    // Check if any lane in the threadgroup saw FP16 overflow/non-finite across all K steps
    // (reuses smem[0..3] after the K-loop finishes, adding 0 bytes of threadgroup memory).
    threadgroup uint* tg_ovf_arr = reinterpret_cast<threadgroup uint*>(smem);
    const uint sg_ovf = simd_any(local_ovf != 0u) ? 1u : 0u;
    if (simd_lid == 0u) tg_ovf_arr[simd_gid] = sg_ovf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint any_ovf = tg_ovf_arr[0] | tg_ovf_arr[1] | tg_ovf_arr[2] | tg_ovf_arr[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any_ovf != 0u) {
        if (BN == 32u) {
            ql_qmm_fallback_fp32<BITS, GS, BM, BN>(
                x, w, scales, biases, M, K, N, Kw, Kg, y_row, y_col, tid, smem);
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
    const device bfloat* x,
    const device uint32_t* w,
    const device bfloat* scales,
    const device bfloat* biases,
    uint M, uint K, uint N,
    uint w_stride_in, uint g_stride_in,
    uint y_row, uint y_col,
    uint simd_gid, uint simd_lid,
    threadgroup float* smem
) {
    if (BM <= 16u && BN == 32u && (BITS == 6u || BITS == 8u)) {
        if (BM == 8u && (K & 127u) != 0u) {
            constexpr uint WORDS = ql_words_per_16<BITS>();
            constexpr uint GS_SH = ql_gs_shift<GS>();
            const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : (ulong(K >> 4) * WORDS);
            const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);
            ql_qmm_fallback_fp32<BITS, GS, BM, BN>(
                x, w, scales, biases, M, K, N, Kw, Kg, y_row, y_col, simd_gid * 32u + simd_lid, smem);
        } else {
            ql_qmm_compute_tile_half<BITS, GS, BM, BN, FUSED>(
                x, w, scales, biases, M, K, N, w_stride_in, g_stride_in, y_row, y_col, simd_gid, simd_lid, smem);
        }
        return;
    }
    if (BM <= 16u && (BITS == 6u || BITS == 8u)) {
        if (ql_qmm_compute_tile_half<BITS, GS, BM, BN, FUSED>(
                x, w, scales, biases, M, K, N, w_stride_in, g_stride_in, y_row, y_col, simd_gid, simd_lid, smem)) {
            return;
        }
    }
    constexpr uint BK = 64u;
    constexpr uint BK_PAD = BK + 8u;
    constexpr uint STAGE_LD = BN + 4u;
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    constexpr uint X_PER_LANE = BM * BK / 128u;
    constexpr uint W_PER_LANE = BN * BK / 128u;
    static_assert(BM * STAGE_LD <= (BM + BN) * BK_PAD / 2u, "output tile exceeds input storage");

    const uint tid = simd_gid * 32u + simd_lid;
    const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : (ulong(K >> 4) * WORDS);
    const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);
    threadgroup bfloat* Xs = reinterpret_cast<threadgroup bfloat*>(smem);
    threadgroup bfloat* Ws = Xs + BM * BK_PAD;
    const uint xr = tid / (BK / X_PER_LANE);
    const uint xc = (tid * X_PER_LANE) % BK;
    const uint wr = tid / (BK / W_PER_LANE);
    const uint wc = (tid * W_PER_LANE) % BK;
    threadgroup bfloat4* xdst = reinterpret_cast<threadgroup bfloat4*>(Xs + xr * BK_PAD + xc);
    threadgroup bfloat4* wdst = reinterpret_cast<threadgroup bfloat4*>(Ws + wr * BK_PAD + wc);
    const uint gm = y_row + xr;
    const uint gn = y_col + wr;

    // Four column strips on short tiles, a 2x2 simdgroup grid on full tiles.
    constexpr uint SG_ROWS = BM == 32u ? 2u : 1u;
    constexpr uint TM = BM / (8u * SG_ROWS);
    constexpr uint TN = BN / (8u * (4u / SG_ROWS));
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
            for (uint j = 0u; j < X_PER_LANE / 4u; ++j) {
                xdst[j] = src[j];
            }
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
            for (uint tm = 0u; tm < TM; ++tm) {
                #pragma clang loop unroll(full)
                for (uint tn = 0u; tn < TN; ++tn) {
                    thread auto& frag = acc[tm][tn].thread_elements();
                    running[tm][tn] += float2(frag[0], frag[1]);
                    frag[0] = k + BK == K ? running[tm][tn].x : 0.0f;
                    frag[1] = k + BK == K ? running[tm][tn].y : 0.0f;
                }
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
    const device bfloat* x,
    const device uint32_t* w,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* y_base,
    uint M, uint K, uint N,
    uint w_stride_in, uint g_stride_in,
    uint out_stride, uint out_col_off,
    uint y_row, uint y_col, uint epilogue_flags,
    uint simd_gid, uint simd_lid,
    threadgroup float* smem
) {
    const uint tid = simd_gid * 32u + simd_lid;
    ql_qmm_compute_tile<BITS, GS, BM, BN, FUSED>(
        x, w, scales, biases, M, K, N, w_stride_in, g_stride_in, y_row, y_col, simd_gid, simd_lid, smem
    );
    ql_qmm_store_rows<BM, BN>(smem, y_base, M, N, out_stride, out_col_off, y_row, y_col, epilogue_flags, tid);
}

// Fused Apple7 half8x8 Q6 greedy head for M <= 16 (BM=8 or 16, BN=32, BK=64):
// eliminates writing 2-8 MB BF16 logits to DRAM and reading them back in argmax_stage1.
// Bit-identical to qwen4_qmm_skinny{8,16}_q6_g64 + qwen4_argmax_bf16_248k_stage1.
template <uint BM, uint BN>
kernel void ql_qmm_skinny_q6_greedy(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]],
    device int* partial_idxs [[buffer(5)]],
    constant QLinearParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint STAGE_LD = BN + 4u;
    constexpr uint ROWS_PER_SG = BM / 4u;
    const uint y_row = tgid.y * BM;
    const uint y_col = tgid.x * BN;
    if (y_row >= p.M || y_col >= p.N) return;

    threadgroup float smem[(BM + BN) * ((BM == 8u && BN == 32u) ? 68u : 36u)];
    ql_qmm_compute_tile<6u, 64u, BM, BN, false>(
        x, w, scales, biases, p.M, p.K, p.N, p.w_stride, p.g_stride, y_row, y_col, simd_gid, simd_lid, smem
    );

    const uint num_blocks = (p.N + BN - 1u) / BN;
    #pragma unroll
    for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
        const uint r = simd_gid * ROWS_PER_SG + dr;
        const uint gm = y_row + r;
        if (gm >= p.M) continue;
        float bv = -INFINITY;
        int bi = -1;
        #pragma unroll
        for (uint c_off = 0u; c_off < BN; c_off += 32u) {
            const uint c = c_off + simd_lid;
            const uint gn = y_col + c;
            if (gn < p.N) {
                const float v = float(bfloat(smem[r * STAGE_LD + c]));
                if ((as_type<uint>(v) & 0x7fffffffu) <= 0x7f800000u &&
                    (bi < 0 || v > bv || (v == bv && int(gn) < bi))) {
                    bv = v;
                    bi = int(gn);
                }
            }
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const int   oi = simd_shuffle_xor(bi, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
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
    uint row, uint col, uint flags, uint sg, uint lane,
    threadgroup float* smem
) {
    if (row >= M || col >= N) return;
    if (BM == 32u && M - row <= 8u) {
        ql_qmm_tile<BITS, GS, 8u, BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset,
                                      row, col, flags, sg, lane, smem);
    } else if (BM == 32u && M - row <= 16u) {
        ql_qmm_tile<BITS, GS, 16u, BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset,
                                       row, col, flags, sg, lane, smem);
    } else {
        ql_qmm_tile<BITS, GS, BM, BN, FUSED>(x, w, scales, biases, y, M, K, N, ws, gs, stride, offset,
                                      row, col, flags, sg, lane, smem);
    }
}

// 128 threads per group, grid (ceil(N/BN), ceil(M/BM), 1).
template <uint BITS, uint GS, uint BM, uint BN>
kernel void ql_qmm(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant QLinearParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[(BM + BN) * ((BM == 8u && BN == 32u) ? 68u : 36u)];
    ql_qmm_dispatch<BITS, GS, BM, BN>(
        x, w, scales, biases, y, p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u,
        tgid.y * BM, tgid.x * BN, p.flags, simd_gid, simd_lid, smem
    );
}

// Fused4 rounds each projection up to a whole tile independently.
template <uint BM, uint BN>
kernel void ql_qmm_fused4(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w0 [[buffer(1)]],
    const device bfloat* s0 [[buffer(2)]],
    const device bfloat* b0 [[buffer(3)]],
    const device uint32_t* w1 [[buffer(4)]],
    const device bfloat* s1 [[buffer(5)]],
    const device bfloat* b1 [[buffer(6)]],
    const device uint32_t* w2 [[buffer(7)]],
    const device bfloat* s2 [[buffer(8)]],
    const device bfloat* b2 [[buffer(9)]],
    const device uint32_t* w3 [[buffer(10)]],
    const device bfloat* s3 [[buffer(11)]],
    const device bfloat* b3 [[buffer(12)]],
    device bfloat* y0 [[buffer(13)]],
    device bfloat* y1 [[buffer(14)]],
    device bfloat* y2 [[buffer(15)]],
    device bfloat* y3 [[buffer(16)]],
    constant QLinearFused4Params& p [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[(BM + BN) * ((BM == 8u && BN == 32u) ? 68u : 36u)];

    const uint t0 = (p.N0 + BN - 1u) / BN;
    const uint t1 = (p.N1 + BN - 1u) / BN;
    const uint t2 = (p.N2 + BN - 1u) / BN;
    const uint t3 = (p.N3 + BN - 1u) / BN;
    const uint tx = tgid.x;

    const device uint32_t* w_sel;
    const device bfloat* s_sel;
    const device bfloat* b_sel;
    device bfloat* y_sel;
    uint local_col;
    uint proj_N;
    uint global_off;

    if (tx < t0) {
        w_sel = w0; s_sel = s0; b_sel = b0; y_sel = y0;
        local_col = tx * BN; proj_N = p.N0; global_off = 0u;
    } else if (tx < t0 + t1) {
        w_sel = w1; s_sel = s1; b_sel = b1; y_sel = y1;
        local_col = (tx - t0) * BN; proj_N = p.N1; global_off = p.N0;
    } else if (tx < t0 + t1 + t2) {
        w_sel = w2; s_sel = s2; b_sel = b2; y_sel = y2;
        local_col = (tx - t0 - t1) * BN; proj_N = p.N2; global_off = p.N0 + p.N1;
    } else if (tx < t0 + t1 + t2 + t3) {
        w_sel = w3; s_sel = s3; b_sel = b3; y_sel = y3;
        local_col = (tx - t0 - t1 - t2) * BN; proj_N = p.N3; global_off = p.N0 + p.N1 + p.N2;
    } else {
        return;
    }

    const bool split_out = (p.flags & 1u) != 0u;
    const uint n_total = (p.n_total != 0u) ? p.n_total : (p.N0 + p.N1 + p.N2 + p.N3);
    device bfloat* y_base = split_out ? y_sel : y0;
    const uint out_stride = split_out ? proj_N : n_total;
    const uint out_col_off = split_out ? 0u : global_off;

    ql_qmm_dispatch<8u, 64u, BM, BN, true>(
        x, w_sel, s_sel, b_sel, y_base,
        p.M, p.K, proj_N, p.w_stride, p.g_stride,
        out_stride, out_col_off, tgid.y * BM, local_col, 0u,
        simd_gid, simd_lid, smem
    );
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
// Reads X [M, K] ONCE against separate zero-copy mmap'd gate_proj and up_proj
// Q8 g128 weights and directly writes Y [M, N] = silu(gate(x)) * up(x)
// (Qwen4 shared_expert: K = 2048, N = 512; honors QLinearParams.flags bit0 accumulate).
//
// Two entry points sharing identical buffer bindings (0..8) and QLinearParams (32B):
//   - qwen4_se_gu_swiglu_q8_g128     : Decode/Verify QMV (0B SRAM, outer r=0..1 half4 d1)
//       TG = (32, 2, 1) or (64, 1, 1)  [2 simdgroups, 4 output rows/TG]
//       Grid TGs = ((N + 3) / 4, 1, 1)
//   - qwen4_se_gu_swiglu_qmm_q8_g128 : Adaptive BM_eff=8/32, BN=32, BK=64 half8x8->f32 QMM
//       TG = (128, 1, 1) or (32, 4, 1) [4 simdgroups, tile 32x32]
//       Grid TGs = ((N + 31) / 32, (M + 31) / 32, 1)

kernel void qwen4_se_gu_swiglu_q8_g128(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* wg [[buffer(1)]],
    const device bfloat* sg [[buffer(2)]],
    const device bfloat* bg [[buffer(3)]],
    const device uint32_t* wu [[buffer(4)]],
    const device bfloat* su [[buffer(5)]],
    const device bfloat* bu [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant QLinearParams& p [[buffer(8)]],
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
            q4_shared_dual<8u, true>(x,
                wg + wi, sg + gi, bg + gi, wu + wi, su + gi, bu + gi,
                y + r, p.M, p.K, p.N, simd_lid, (p.flags & 1u) != 0u);
        }
        return;
    }
    for (uint m = 0u; m < p.M; m += 4u) {
        for (uint r = base; r < min(base + 2u, p.N); ++r) {
            const ulong wi = r * Kw, gi = r * Kg;
            q4_shared_dual<4u, true>(x + ulong(m) * p.K,
                wg + wi, sg + gi, bg + gi, wu + wi, su + gi, bu + gi,
                y + ulong(m) * p.N + r, p.M - m, p.K, p.N, simd_lid, (p.flags & 1u) != 0u);
        }
    }
}

#pragma clang fp contract(off)
static inline void ql_se_swiglu_store_rows(
    threadgroup float* stage_g,
    threadgroup float* stage_u,
    device bfloat* y,
    uint M,
    uint N,
    uint y_row,
    uint y_col,
    uint acc_flag,
    uint bm_rows,
    uint tid
) {
    constexpr uint STAGE_LD = 36u;
    // 8 threads across 32 cols (4 cols/thread) x 16 rows per pass
    const uint c_base = (tid & 7u) << 2; // 0, 4, ..., 28
    const uint r_base = tid >> 3;        // 0..15
    const uint gn = y_col + c_base;
    if (gn + 4u <= N) {
        const bool aligned4 = ((N & 3u) == 0u);
        for (uint rp = 0u; rp < bm_rows; rp += 16u) {
            const uint r = r_base + rp;
            if (r < bm_rows) {
                const uint gm = y_row + r;
                if (gm < M) {
                    const uint off = r * STAGE_LD + c_base;
                    const float4 gv = float4(bfloat4(*reinterpret_cast<const threadgroup float4*>(stage_g + off)));
                    const float4 uv = float4(bfloat4(*reinterpret_cast<const threadgroup float4*>(stage_u + off)));
                    const float4 outv = float4(
                        float(q4_silu_bf16(bfloat(gv.x))) * uv.x,
                        float(q4_silu_bf16(bfloat(gv.y))) * uv.y,
                        float(q4_silu_bf16(bfloat(gv.z))) * uv.z,
                        float(q4_silu_bf16(bfloat(gv.w))) * uv.w
                    );
                    ql_store_vec4(y + ulong(gm) * ulong(N) + gn, outv, acc_flag, aligned4);
                }
            }
        }
    } else if (gn < N) {
        const uint rem = N - gn;
        for (uint rp = 0u; rp < bm_rows; rp += 16u) {
            const uint r = r_base + rp;
            if (r < bm_rows) {
                const uint gm = y_row + r;
                if (gm < M) {
                    const uint off = r * STAGE_LD + c_base;
                    device bfloat* yp = y + ulong(gm) * ulong(N) + gn;
                    for (uint j = 0u; j < rem; ++j) {
                        ql_store_elem(yp + j, float(q4_silu_bf16(bfloat(stage_g[off + j]))) * float(bfloat(stage_u[off + j])), acc_flag);
                    }
                }
            }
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
        const float sc = float(s_src[ulong(gn_w) * Kg + g]);
        const float bi = float(b_src[ulong(gn_w) * Kg + g]);
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint wk = wk0 + (sub << 4);
            ql_dequant16_to_tg_half4<8u>(
                wptr + ulong((k + wk) >> 4) * 4ul, sc, bi,
                reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk)
            );
        }
    } else {
        threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) wdst[j] = half4(0.0h);
    }
}

static inline void ql_se_rescale_w_tile(threadgroup half* wbuf, uint wr, uint wk0) {
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(wbuf + wr * 72u + wk0);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        wdst[j] = half4(clamp(float4(wdst[j]) * 256.0f, -65504.0f, 65504.0f));
    }
}

kernel void qwen4_se_gu_swiglu_qmm_q8_g128(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* wg [[buffer(1)]],
    const device bfloat* sg [[buffer(2)]],
    const device bfloat* bg [[buffer(3)]],
    const device uint32_t* wu [[buffer(4)]],
    const device bfloat* su [[buffer(5)]],
    const device bfloat* bu [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant QLinearParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    constexpr uint BK_PAD = 72u;   // 72 halfs = 144 B
    constexpr uint STAGE_LD = 36u; // 32 * 36 = 1152 floats per stage (2304 <= 3456)

    const uint y_row = tgid.y * BM;
    const uint y_col = tgid.x * BN;
    if (y_row >= p.M || y_col >= p.N) return;

    threadgroup float smem[3456u]; // 13824 B
    threadgroup atomic_uint tg_ovf;
    const uint m_rem = p.M - y_row;
    const uint tid = simd_gid * 32u + simd_lid;
    if (tid == 0u) atomic_store_explicit(&tg_ovf, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4) * 4ul);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 7u);
    const uint acc_flag = p.flags & 1u;

    // W loader (shared across BM_eff=8 and BM=32): tid 0..63 -> Wgs, tid 64..127 -> Wus
    const bool is_up = (tid >= 64u);
    const uint local_t = tid & 63u;
    const uint wr = local_t >> 1;         // 0..31
    const uint wk0 = (local_t & 1u) << 5; // 0 or 32
    const uint gn_w = y_col + wr;
    const device uint32_t* w_src = is_up ? wu : wg;
    const device bfloat* s_src = is_up ? su : sg;
    const device bfloat* b_src = is_up ? bu : bg;

    if (m_rem <= 8u) {
        // ---- SKINNY BM_eff = 8 PATH (B=4,K=1 M=8 decode): 4 SGs x 8x8 gate+up ----
        threadgroup half* Xs  = reinterpret_cast<threadgroup half*>(smem);
        threadgroup half* Wgs = Xs + 8u * BK_PAD;
        threadgroup half* Wus = Wgs + BN * BK_PAD;
        threadgroup half* wbuf = is_up ? Wus : Wgs;
        const uint sg_n = simd_gid * 8u;
        const uint xr = tid >> 4;
        const uint xc = (tid & 15u) << 2;
        const uint gm_x = y_row + xr;

        simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = 0u; k < p.K; k += BK) {
            threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
            uint ov = 0u;
            if (gm_x < p.M) {
                const float4 xf = float4(*reinterpret_cast<const device bfloat4*>(x + ulong(gm_x) * ulong(p.K) + k + xc));
                ov = uint(any(abs(xf) > 65504.0f));
                *xdst = half4(clamp(xf, -65504.0f, 65504.0f));
            } else {
                *xdst = half4(0.0h);
            }
            if (simd_any(ov != 0u) && simd_lid == 0u) atomic_store_explicit(&tg_ovf, 1u, memory_order_relaxed);
            ql_se_load_w_tile(wbuf, w_src, s_src, b_src, gn_w, p.N, k, wr, wk0, Kw, Kg);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (atomic_load_explicit(&tg_ovf, memory_order_relaxed) != 0u) {
                if (gm_x < p.M) {
                    const float4 xf = float4(*reinterpret_cast<const device bfloat4*>(x + ulong(gm_x) * ulong(p.K) + k + xc));
                    *xdst = half4(clamp(xf * 0.00390625f, -65504.0f, 65504.0f));
                }
                ql_se_rescale_w_tile(wbuf, wr, wk0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) atomic_store_explicit(&tg_ovf, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a, bg_m, bu_m;
                simdgroup_load(a,    Xs + kk, BK_PAD, ulong2(0, 0), false);
                simdgroup_load(bg_m, Wgs + sg_n * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(bu_m, Wus + sg_n * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_g, a, bg_m, acc_g);
                simdgroup_multiply_accumulate(acc_u, a, bu_m, acc_u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* stage_g = smem;
        threadgroup float* stage_u = smem + 8u * STAGE_LD;
        simdgroup_store(acc_g, stage_g + sg_n, STAGE_LD, ulong2(0, 0), false);
        simdgroup_store(acc_u, stage_u + sg_n, STAGE_LD, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ql_se_swiglu_store_rows(stage_g, stage_u, y, p.M, p.N, y_row, y_col, acc_flag, 8u, tid);
        return;
    }

    // ---- FULL BM = 32, BN = 32, BK = 64 PREFILL PATH ----
    threadgroup half* Xs  = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* Wgs = Xs + BM * BK_PAD;
    threadgroup half* Wus = Wgs + BN * BK_PAD;
    threadgroup half* wbuf = is_up ? Wus : Wgs;

    const uint sg_m = (simd_gid >> 1) * 16u;
    const uint sg_n = (simd_gid & 1u) * 16u;
    const uint xr = tid >> 2;
    const uint xc = (tid & 3u) << 4;
    const uint gm_x = y_row + xr;

    simdgroup_float8x8 acc_g[2][2];
    simdgroup_float8x8 acc_u[2][2];
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < 2u; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < 2u; ++tn) {
            acc_g[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    float2 g_run[2][2] = {};
    float2 u_run[2][2] = {};
    const uint part = ql_partition_width<128u>(p.M, p.N, p.K);
    uint boundary = part;
    for (uint k = 0u; k < p.K; k += BK) {
        threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
        uint ov = 0u;
        if (gm_x < p.M) {
            const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(x + ulong(gm_x) * ulong(p.K) + k + xc);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float4 xf = float4(xsrc[j]);
                ov |= uint(any(abs(xf) > 65504.0f));
                xdst[j] = half4(clamp(xf, -65504.0f, 65504.0f));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) xdst[j] = half4(0.0h);
        }
        if (simd_any(ov != 0u) && simd_lid == 0u) atomic_store_explicit(&tg_ovf, 1u, memory_order_relaxed);
        ql_se_load_w_tile(wbuf, w_src, s_src, b_src, gn_w, p.N, k, wr, wk0, Kw, Kg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&tg_ovf, memory_order_relaxed) != 0u) {
            if (gm_x < p.M) {
                const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(x + ulong(gm_x) * ulong(p.K) + k + xc);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) xdst[j] = half4(clamp(float4(xsrc[j]) * 0.00390625f, -65504.0f, 65504.0f));
            }
            ql_se_rescale_w_tile(wbuf, wr, wk0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) atomic_store_explicit(&tg_ovf, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, Xs + (sg_m + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
            simdgroup_load(a1, Xs + (sg_m + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
            #pragma clang loop unroll(full)
            for (uint tn = 0u; tn < 2u; ++tn) {
                simdgroup_half8x8 bg_m, bu_m;
                simdgroup_load(bg_m, Wgs + (sg_n + tn * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(bu_m, Wus + (sg_n + tn * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_g[0][tn], a0, bg_m, acc_g[0][tn]);
                simdgroup_multiply_accumulate(acc_g[1][tn], a1, bg_m, acc_g[1][tn]);
                simdgroup_multiply_accumulate(acc_u[0][tn], a0, bu_m, acc_u[0][tn]);
                simdgroup_multiply_accumulate(acc_u[1][tn], a1, bu_m, acc_u[1][tn]);
            }
        }
        if (part < p.K && k + BK == boundary) {
            boundary += part;
            #pragma unroll
            for (uint tm = 0u; tm < 2u; ++tm) {
                #pragma unroll
                for (uint tn = 0u; tn < 2u; ++tn) {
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stage_g = smem;
    threadgroup float* stage_u = smem + BM * STAGE_LD;
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < 2u; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < 2u; ++tn) {
            const uint off = (sg_m + tm * 8u) * STAGE_LD + (sg_n + tn * 8u);
            simdgroup_store(acc_g[tm][tn], stage_g + off, STAGE_LD, ulong2(0, 0), false);
            simdgroup_store(acc_u[tm][tn], stage_u + off, STAGE_LD, ulong2(0, 0), false);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ql_se_swiglu_store_rows(stage_g, stage_u, y, p.M, p.N, y_row, y_col, acc_flag, 32u, tid);
}

// Optional accelerator for the 248320 x 2048 Q6 head (rows = 1..16).
// Tile-major BK=128 5-pair half2-native 3-bit + 1-bit packing inside the existing 286.06 MB buffer:
//   - Plane 0 (190.71 MB, bytes 0 .. 190,709,759): 3-bit MSB (q >> 3), tiled by 32 rows x 16 BK=128 slabs:
//       base_u32 = (tile * 16 + kb) * 384
//         [0..127]   u32: p0 for 128 lanes (512 B contiguous: pairs 0..4 + b0 of pair 15)
//         [128..255] u32: p1 for 128 lanes (512 B contiguous: pairs 5..9 + b1 of pair 15)
//         [256..383] u32: p2 for 128 lanes (512 B contiguous: pairs 10..14 + b2 of pair 15)
//   - Plane 1 (63.57 MB, bytes 190,709,760 .. 254,279,679): bit [2] ((q >> 2) & 1), row-major u16[V * 128].
// Exact branch-and-bound: 7,760-TG BK=128 half8x8 3-bit scan (222.5 MB DRAM read ONCE for all M=1..16) ->
// 256-seed Q6 lower bound -> filter -> zero-cost-when-small 4-bit upgrade -> exact Q6 refine.
constant constexpr uint  QL_HEAD_BLOCKS      = 248320u * 128u;
constant constexpr ulong QL_HEAD_PLANE1_U16  = 248320ul * 384ul; // 190,709,760 B / 2 B

kernel void qwen4_head_pack(const device uint* w [[buffer(0)]], device uint* packed [[buffer(1)]],
                            uint id [[thread_position_in_grid]]) {
    if (id >= QL_HEAD_BLOCKS) return;
    const uint w0 = w[3u * id + 0u];
    const uint w1 = w[3u * id + 1u];
    const uint w2 = w[3u * id + 2u];
    uint q[16];
    q[ 0] = (w0 >>  0u) & 63u;
    q[ 1] = (w0 >>  6u) & 63u;
    q[ 2] = (w0 >> 12u) & 63u;
    q[ 3] = (w0 >> 18u) & 63u;
    q[ 4] = (w0 >> 24u) & 63u;
    q[ 5] = ((w0 >> 30u) | (w1 << 2u)) & 63u;
    q[ 6] = (w1 >>  4u) & 63u;
    q[ 7] = (w1 >> 10u) & 63u;
    q[ 8] = (w1 >> 16u) & 63u;
    q[ 9] = (w1 >> 22u) & 63u;
    q[10] = ((w1 >> 28u) | (w2 << 4u)) & 63u;
    q[11] = (w2 >>  2u) & 63u;
    q[12] = (w2 >>  8u) & 63u;
    q[13] = (w2 >> 14u) & 63u;
    q[14] = (w2 >> 20u) & 63u;
    q[15] = (w2 >> 26u) & 63u;

    uint ev = 0u, od = 0u, b2 = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        ev |= (q[2u * j + 0u] >> 3u) << (3u * j);
        od |= (q[2u * j + 1u] >> 3u) << (3u * j);
        b2 |= ((q[2u * j + 0u] >> 2u) & 1u) << (2u * j + 0u);
        b2 |= ((q[2u * j + 1u] >> 2u) & 1u) << (2u * j + 1u);
    }

    // Pair adjacent lanes (hsub=0: q[0..15], hsub=1: q[16..31]) into 3 half2-native u32 words (96 bits).
    const uint ev_hi = simd_shuffle_xor(ev, 1u);
    const uint od_hi = simd_shuffle_xor(od, 1u);
    if ((id & 1u) == 0u) {
        const uint q30 = (ev_hi >> 21u) & 7u;
        const uint q31 = (od_hi >> 21u) & 7u;
        const uint p0 = (ev & 0x7FFFu) | ((q30 & 1u) << 15u)
                      | ((od & 0x7FFFu) << 16u) | ((q31 & 1u) << 31u);
        const uint e1 = (ev >> 15u) | ((ev_hi & 0x3Fu) << 9u);
        const uint o1 = (od >> 15u) | ((od_hi & 0x3Fu) << 9u);
        const uint p1 = (e1 & 0x7FFFu) | (((q30 >> 1u) & 1u) << 15u)
                      | ((o1 & 0x7FFFu) << 16u) | (((q31 >> 1u) & 1u) << 31u);
        const uint e2 = (ev_hi >> 6u) & 0x7FFFu;
        const uint o2 = (od_hi >> 6u) & 0x7FFFu;
        const uint p2 = e2 | (((q30 >> 2u) & 1u) << 15u)
                      | (o2 << 16u) | (((q31 >> 2u) & 1u) << 31u);

        const uint row  = id >> 7u;
        const uint blk  = id & 127u;
        const uint kb   = blk >> 3u;           // 0..15 (BK=128 slab)
        const uint wsub = (blk & 7u) >> 1u;    // 0..3
        const uint tile = row >> 5u;
        const uint r_in = row & 31u;
        const uint elem = (r_in << 2u) | wsub; // 0..127 (1:1 with tid in 128-thread TG)
        const ulong base_u32 = (ulong(tile) * 16ul + ulong(kb)) * 384ul;
        packed[base_u32 + 0ul   + ulong(elem)] = p0;
        packed[base_u32 + 128ul + ulong(elem)] = p1;
        packed[base_u32 + 256ul + ulong(elem)] = p2;
    }
    reinterpret_cast<device ushort*>(packed)[QL_HEAD_PLANE1_U16 + ulong(id)] = ushort(b2);
}

// Order-preserving involution between IEEE-754 float (including negatives & +-Inf) and signed int.
static inline int ql_head_float_to_order(float v) {
    const uint u = as_type<uint>(v);
    return int((u & 0x80000000u) ? (u ^ 0x7fffffffu) : u);
}

static inline float ql_head_order_to_float(int k) {
    const uint u = uint(k);
    return as_type<float>((u & 0x80000000u) ? (u ^ 0x7fffffffu) : u);
}

// Zero-shuffle half2 SWAR unpack of 32 3-bit integers (0..7) from (p0, p1, p2) into 8 half4s.
static inline void ql_unpack32_3bit_h4(uint p0, uint p1, uint p2, thread half4* o) {
    const half2 h0  = as_type<half2>(( p0         & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h1  = as_type<half2>(((p0 >>  3u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h2  = as_type<half2>(((p0 >>  6u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h3  = as_type<half2>(((p0 >>  9u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h4  = as_type<half2>(((p0 >> 12u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h5  = as_type<half2>(( p1         & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h6  = as_type<half2>(((p1 >>  3u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h7  = as_type<half2>(((p1 >>  6u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h8  = as_type<half2>(((p1 >>  9u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h9  = as_type<half2>(((p1 >> 12u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h10 = as_type<half2>(( p2         & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h11 = as_type<half2>(((p2 >>  3u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h12 = as_type<half2>(((p2 >>  6u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h13 = as_type<half2>(((p2 >>  9u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const half2 h14 = as_type<half2>(((p2 >> 12u) & 0x00070007u) | 0x64006400u) - 1024.0h;
    const uint  q30 = ((p0 >> 15u) & 0x00010001u)
                    | ((p1 >> 14u) & 0x00020002u)
                    | ((p2 >> 13u) & 0x00040004u);
    const half2 h15 = as_type<half2>(q30 | 0x64006400u) - 1024.0h;
    o[0] = half4(h0,  h1);  o[1] = half4(h2,  h3);  o[2] = half4(h4,  h5);  o[3] = half4(h6,  h7);
    o[4] = half4(h8,  h9);  o[5] = half4(h10, h11); o[6] = half4(h12, h13); o[7] = half4(h14, h15);
}

static inline void ql_unpack16_1bit_h4(
    ushort b2,
    thread half4& o0, thread half4& o1, thread half4& o2, thread half4& o3
) {
    const uint b2_32 = (uint(b2) & 0x00FFu) | ((uint(b2) & 0xFF00u) << 8u);
    const half2 p0 = as_type<half2>(((b2_32 >> 0u) & 0x00010001u) | 0x64006400u) - 1024.0h;
    const half2 p1 = as_type<half2>(((b2_32 >> 1u) & 0x00010001u) | 0x64006400u) - 1024.0h;
    const half2 p2 = as_type<half2>(((b2_32 >> 2u) & 0x00010001u) | 0x64006400u) - 1024.0h;
    const half2 p3 = as_type<half2>(((b2_32 >> 3u) & 0x00010001u) | 0x64006400u) - 1024.0h;
    const half2 p4 = as_type<half2>(((b2_32 >> 4u) & 0x00010001u) | 0x64006400u) - 1024.0h;
    const half2 p5 = as_type<half2>(((b2_32 >> 5u) & 0x00010001u) | 0x64006400u) - 1024.0h;
    const half2 p6 = as_type<half2>(((b2_32 >> 6u) & 0x00010001u) | 0x64006400u) - 1024.0h;
    const half2 p7 = as_type<half2>(((b2_32 >> 7u) & 0x00010001u) | 0x64006400u) - 1024.0h;
    o0 = half4(p0.x, p1.x, p2.x, p3.x);
    o1 = half4(p4.x, p5.x, p6.x, p7.x);
    o2 = half4(p0.y, p1.y, p2.y, p3.y);
    o3 = half4(p4.y, p5.y, p6.y, p7.y);
}

// Match ql_greedy<1>, including the BF16 conversion before comparison.
static inline float qwen4_head_value(const device bfloat* x, const device uint* w, const device bfloat* s,
                                     const device bfloat* b, uint row, uint lane) {
    float a[1] = {}, c[1] = {};
    ql_accum_pair<6u, 64u, 1u>(x, w + ulong(row) * 384ul + lane * 3u, s + ulong(row) * 32ul, b + ulong(row) * 32ul,
                              1u, 2048u, 0ul, 0ul, lane, a, c);
    return float(bfloat(simd_sum(a[0])));
}

// Precompute power-of-2 scaled FP16 activations x_scaled[M, 2048] (0-ULP exact for normal BF16,
// never overflows/underflows FP16 even at 2^-120 or 2^+123!) and per-group-64 exact error stats.
// Grid: (1, M, 1), TG: (128, 1, 1) -> 1 thread per 16-element block (4 threads per group of 64).
kernel void qwen4_head_prep_x(
    const device bfloat* x [[buffer(0)]],
    device half* x_scaled [[buffer(1)]],
    device float4* grp_stats [[buffer(2)]],
    device float4* row_scale [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = tgid.y;
    const uint blk = tid; // 0..127
    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + ulong(r) * 2048ul + blk * 16u);
    const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
    const float4 a0 = abs(x0), a1 = abs(x1), a2 = abs(x2), a3 = abs(x3);
    const float4 am = max(max(a0, a1), max(a2, a3));
    const float local_max = max(max(am.x, am.y), max(am.z, am.w));
    const bool local_bad = !metal::isfinite(local_max);

    threadgroup float sg_max[4];
    threadgroup uint  sg_bad[4];
    const float sm = simd_max(local_bad ? 0.0f : local_max);
    const uint  sb = simd_any(local_bad) ? 1u : 0u;
    if (lane == 0u) { sg_max[sg] = sm; sg_bad[sg] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool any_bad = (sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3]) != 0u;
    const float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));

    float xs = 1.0f, inv_xs = 1.0f;
    if (!any_bad && rmax > 0.0f) {
        const uint eb = as_type<uint>(rmax) & 0x7F800000u;
        if (eb == 0u) {
            xs = as_type<float>(0x00800000u);     // 2^-126
            inv_xs = as_type<float>(0x7E800000u); // 2^+126
        } else if (eb >= 0x7F000000u) {
            xs = as_type<float>(0x7E800000u);     // 2^+126
            inv_xs = as_type<float>(0x00800000u); // 2^-126
        } else {
            xs = as_type<float>(eb);
            inv_xs = as_type<float>((254u - (eb >> 23u)) << 23u);
        }
    }

    const half4 h0 = any_bad ? half4(0.0h) : half4(x0 * inv_xs);
    const half4 h1 = any_bad ? half4(0.0h) : half4(x1 * inv_xs);
    const half4 h2 = any_bad ? half4(0.0h) : half4(x2 * inv_xs);
    const half4 h3 = any_bad ? half4(0.0h) : half4(x3 * inv_xs);
    device half4* xsd = reinterpret_cast<device half4*>(x_scaled + ulong(r) * 2048ul + blk * 16u);
    xsd[0] = h0; xsd[1] = h1; xsd[2] = h2; xsd[3] = h3;

    const float4 s4 = (x0 + x1) + (x2 + x3);
    float sx = (s4.x + s4.y) + (s4.z + s4.w);
    const float4 av = (a0 + a1) + (a2 + a3);
    float ax = (av.x + av.y) + (av.z + av.w);
    const float4 fl = abs(x0 - float4(h0) * xs) + abs(x1 - float4(h1) * xs)
                    + abs(x2 - float4(h2) * xs) + abs(x3 - float4(h3) * xs);
    float x_flush = (fl.x + fl.y) + (fl.z + fl.w);

    // Reduce 4 consecutive 16-elem blocks (same Q6 group of 64) within simdgroup.
    sx      += simd_shuffle_xor(sx, 1u);      sx      += simd_shuffle_xor(sx, 2u);
    ax      += simd_shuffle_xor(ax, 1u);      ax      += simd_shuffle_xor(ax, 2u);
    x_flush += simd_shuffle_xor(x_flush, 1u); x_flush += simd_shuffle_xor(x_flush, 2u);

    float gd_part = 0.0f;
    if ((blk & 3u) == 0u) {
        const float gd = (any_bad || as_type<uint>(ax) >= as_type<uint>(1e34f))
            ? INFINITY
            : (ax * 1e-28f + 1e-27f);
        gd_part = gd;
        const ulong gi = ulong(r) * 32ul + (blk >> 2u);
        grp_stats[gi] = float4(sx, ax, x_flush, gd);
        device float2* err_c = reinterpret_cast<device float2*>(grp_stats + ulong(M) * 32ul);
        err_c[gi] = float2(fma(3.55f, ax, 63.0f * x_flush), 0.002f * ax);
    }
    const float sg_gd = simd_sum(gd_part);
    if (lane == 0u) sg_max[sg] = sg_gd;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float row_gd = (sg_max[0] + sg_max[1]) + (sg_max[2] + sg_max[3]);
        row_scale[r] = float4(xs, inv_xs, row_gd, 0.0f);
    }
}

static inline bfloat ql_head_pack_ub(float v, float err) {
    if (!metal::isfinite(v) || !metal::isfinite(err) || as_type<uint>(err) >= as_type<uint>(1e28f)) {
        return bfloat(INFINITY);
    }
    return bfloat(v + err + fma(abs(v), 0.0005f, 0.0002f));
}

// Unified 7,760-TG BK=128 native Apple7 simdgroup_half8x8 3-bit coarse scan for ALL rows = 1..16!
//   - Grid: (7760, 1, 1), TG: (128, 1, 1): matches ql_qmm_skinny8_q6_greedy's exact scheduling & 32 barriers,
//     reading 222.5 MB (3-bit Plane-0 + scales/biases) instead of 413.2 MB (Q6) with software prefetching!
//   - Emits coalesced 64B bfloat ub[M, 248320] + per-tile best (tile_vals[M, 7760], tile_ids[M, 7760]).
template <uint BM>
kernel void ql_head_coarse_mma(
    const device half*   x_scaled [[buffer(0)]],
    const device float4* grp_stats [[buffer(1)]],
    const device float4* row_scale [[buffer(2)]],
    const device uint*   packed [[buffer(3)]],
    const device bfloat* s [[buffer(4)]],
    const device bfloat* b [[buffer(5)]],
    device bfloat*       ub [[buffer(6)]],
    device float*        tile_vals [[buffer(7)]],
    device uint*         tile_ids [[buffer(8)]],
    device atomic_int*   threshold [[buffer(9)]],
    device atomic_uint*  count [[buffer(10)]],
    constant uint&       M [[buffer(11)]],
    uint tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint V = 248320u;
    constexpr uint BN = 32u;
    constexpr uint BK = 128u;
    constexpr uint BK_PAD = 132u;
    constexpr uint STAGE_LD = 36u;
    constexpr uint TM = BM / 8u;         // 1 for BM=8, 2 for BM=16
    constexpr uint ROWS_PER_SG = BM / 4u;// 2 for BM=8, 4 for BM=16
    constexpr uint X_PER_LANE = BM * BK / 128u; // 8 for BM=8, 16 for BM=16
    const uint tid = sg * 32u + lane;

    if (tile == 0u && sg == 0u && lane < M) {
        atomic_store_explicit(threshold + lane, INT_MIN, memory_order_relaxed);
        atomic_store_explicit(count + lane, 0u, memory_order_relaxed);
    }
    if (tile >= 7760u) return;

    // 10,816 B for BM=8 (3 TGs/core <= 10,922 B!), 12,928 B for BM=16 (2 TGs/core) — 32 barriers total!
    threadgroup half  Xs[BM * BK_PAD];
    threadgroup half  Ws[BN * BK_PAD];
    threadgroup half2 tg_err[2][BN]; // conservative (abs(sc), abs(bi)) for the 2 groups of 64 inside BK=128

    const uint row_base = tile * BN;
    const uint xr = tid / (BK / X_PER_LANE);
    const uint xc = (tid * X_PER_LANE) % BK;
    const uint wr = tid >> 2u;    // 0..31
    const uint wsub = tid & 3u;   // 0..3 (0,1 -> group 0; 2,3 -> group 1)
    const uint grp_in_kb = wsub >> 1u;
    const uint gn = row_base + wr;

    const device float2* err_c = reinterpret_cast<const device float2*>(grp_stats + ulong(M) * 32ul);

    simdgroup_float8x8 acc[TM];
    #pragma unroll
    for (uint tm = 0u; tm < TM; ++tm) acc[tm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float err_r[ROWS_PER_SG];
    uint  col_bad = 0u;
    float xs_r[ROWS_PER_SG];
    #pragma unroll
    for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
        const uint gr = sg * ROWS_PER_SG + dr;
        const float4 rs = (gr < M) ? row_scale[gr] : float4(0.0f);
        xs_r[dr]  = rs.x;
        err_r[dr] = rs.z; // pre-summed row_gd across all 32 groups!
    }

    // Software-prefetch slab kb = 0 (3 coalesced 512B loads across all 128 threads!)
    const ulong tile_base_u32 = ulong(tile) * 16ul * 384ul;
    uint  nxt_p0 = packed[tile_base_u32 + 0ul   + ulong(tid)];
    uint  nxt_p1 = packed[tile_base_u32 + 128ul + ulong(tid)];
    uint  nxt_p2 = packed[tile_base_u32 + 256ul + ulong(tid)];
    float nxt_sc = float(s[ulong(gn) * 32ul + ulong(grp_in_kb)]);
    float nxt_bi = float(b[ulong(gn) * 32ul + ulong(grp_in_kb)]);

    for (uint kb = 0u; kb < 16u; ++kb) {
        const uint k = kb * BK;
        const uint g0 = kb * 2u;

        // Load Xs[BM, 128]
        if (xr < M) {
            const device half4* xsrc = reinterpret_cast<const device half4*>(x_scaled + ulong(xr) * 2048ul + k + xc);
            threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
            #pragma unroll
            for (uint j = 0u; j < X_PER_LANE / 4u; ++j) xdst[j] = xsrc[j];
        } else {
            threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
            #pragma unroll
            for (uint j = 0u; j < X_PER_LANE / 4u; ++j) xdst[j] = half4(0.0h);
        }

        // Unpack & fold affine 3-bit weight w_hat = 8*sc*q3 + (3.5*sc + bi) directly into Ws!
        const float asc = abs(nxt_sc), abi = abs(nxt_bi);
        const bool ok_w = metal::isfinite(nxt_sc) && metal::isfinite(nxt_bi)
                       && asc <= 1000.0f && abi <= 30000.0f
                       && (nxt_sc == 0.0f || asc >= 1e-4f);
        const float w_sc = ok_w ? (8.0f * nxt_sc) : 0.0f;
        const float w_bi = ok_w ? fma(3.5f, nxt_sc, nxt_bi) : 0.0f;
        // Signal overflow via negative abs_sc (-1.0h) in half2 tg_err (1.001x covers FP16 rounding up)
        if ((wsub & 1u) == 0u) {
            tg_err[grp_in_kb][wr] = ok_w ? half2(asc * 1.001f, abi * 1.001f) : half2(-1.0h, 0.0h);
        }

        const half sc_h = half(w_sc), bi_h = half(w_bi);
        half4 qh[8];
        ql_unpack32_3bit_h4(nxt_p0, nxt_p1, nxt_p2, qh);
        threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wsub * 32u);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) wdst[j] = fma(qh[j], sc_h, bi_h);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Software-prefetch slab kb + 1 while hardware MMAs execute!
        if (kb + 1u < 16u) {
            const ulong n_u32 = tile_base_u32 + ulong(kb + 1u) * 384ul;
            nxt_p0 = packed[n_u32 + 0ul   + ulong(tid)];
            nxt_p1 = packed[n_u32 + 128ul + ulong(tid)];
            nxt_p2 = packed[n_u32 + 256ul + ulong(tid)];
            const ulong sgi = ulong(gn) * 32ul + ulong((kb + 1u) * 2u + grp_in_kb);
            nxt_sc = float(s[sgi]);
            nxt_bi = float(b[sgi]);
        }

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 b_mat;
            simdgroup_load(b_mat, Ws + (sg * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            #pragma unroll
            for (uint tm = 0u; tm < TM; ++tm) {
                simdgroup_half8x8 a_mat;
                simdgroup_load(a_mat, Xs + (tm * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[tm], a_mat, b_mat, acc[tm]);
            }
        }

        // Accumulate exact upper-bound error for both groups using precomputed float2 err_c (8B/group!)
        const float2 e0 = float2(tg_err[0][lane]);
        const float2 e1 = float2(tg_err[1][lane]);
        col_bad |= uint(e0.x < 0.0f || e1.x < 0.0f);
        #pragma unroll
        for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
            const uint gr = sg * ROWS_PER_SG + dr;
            if (gr < M) {
                const float2 c0 = err_c[ulong(gr) * 32ul + g0];
                const float2 c1 = err_c[ulong(gr) * 32ul + g0 + 1u];
                err_r[dr] += fma(e0.x, c0.x, e0.y * c0.y) + fma(e1.x, c1.x, e1.y * c1.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store final accumulated dot products aliasing Ws (8,704 B >= BM * 36 * 4 B).
    threadgroup float* stage = reinterpret_cast<threadgroup float*>(Ws);
    #pragma unroll
    for (uint tm = 0u; tm < TM; ++tm) {
        simdgroup_store(acc[tm], stage + (tm * 8u) * STAGE_LD + sg * 8u, STAGE_LD, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 100% coalesced 64B ub writes + intra-SG tile max reduction -> tile_vals / tile_ids!
    const uint gn_col = row_base + lane;
    #pragma unroll
    for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
        const uint gr = sg * ROWS_PER_SG + dr;
        if (gr < M) {
            const float val = stage[gr * STAGE_LD + lane] * xs_r[dr];
            ub[ulong(gr) * V + gn_col] = col_bad ? bfloat(INFINITY) : ql_head_pack_ub(val, err_r[dr]);
            float bv = col_bad ? -INFINITY : val;
            uint  bi = gn_col;
            #pragma unroll
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_xor(bv, off);
                const uint  oi = simd_shuffle_xor(bi, off);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                const ulong ti = ulong(gr) * 7760ul + ulong(tile);
                tile_vals[ti] = bv;
                tile_ids[ti]  = bi;
            }
        }
    }
}

template [[host_name("qwen4_head_coarse")]] kernel void ql_head_coarse_mma<8u>(
    const device half*, const device float4*, const device float4*,
    const device uint*, const device bfloat*, const device bfloat*,
    device bfloat*, device float*, device uint*, device atomic_int*, device atomic_uint*,
    constant uint&, uint, uint, uint);

template [[host_name("qwen4_head_coarse_mma16")]] kernel void ql_head_coarse_mma<16u>(
    const device half*, const device float4*, const device float4*,
    const device uint*, const device bfloat*, const device bfloat*,
    device bfloat*, device float*, device uint*, device atomic_int*, device atomic_uint*,
    constant uint&, uint, uint, uint);

// Reduce 7,760 tile winners into 256 seeds per row and score each in exact Q6 across M rows (group.y).
// Handles negative, zero, and positive finite floats via order-preserving signed int encoding.
kernel void qwen4_head_seed(const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
                            const device bfloat* s [[buffer(2)]], const device bfloat* b [[buffer(3)]],
                            const device float* tile_vals [[buffer(4)]], const device uint* tile_ids [[buffer(5)]],
                            device atomic_int* threshold [[buffer(6)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint r = group.y;
    const uint g = group.x * 4u + sg; // 0..255
    const ulong t_off = ulong(r) * 7760ul;
    const uint t_beg = (g * 7760u) >> 8u;
    const uint t_end = ((g + 1u) * 7760u) >> 8u;
    const uint ti = t_beg + lane;
    float bv = (ti < t_end) ? tile_vals[t_off + ti] : -INFINITY;
    uint  bi = (ti < t_end) ? tile_ids[t_off + ti]  : 0u;
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint  oi = simd_shuffle_xor(bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    const float v = qwen4_head_value(x + ulong(r) * 2048ul, w, s, b, bi, lane);
    if (lane == 0u && (as_type<uint>(v) & 0x7fffffffu) <= 0x7f800000u)
        atomic_fetch_max_explicit(threshold + r, ql_head_float_to_order(v), memory_order_relaxed);
}

// Filter surviving vocab rows across M rows (gid.y) using compact bfloat upper bounds.
kernel void qwen4_head_filter(const device bfloat* ub [[buffer(0)]],
                              const device int* threshold [[buffer(1)]], device uint* ids [[buffer(2)]],
                              device atomic_uint* count [[buffer(3)]], uint2 gid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint V = 248320u;
    const uint idx = gid.x;
    const uint r = gid.y;
    const ulong off_r = ulong(r) * V;
    const int t_key = threshold[r];
    uint keep = 1u;
    if (t_key != INT_MIN) {
        const float thr = ql_head_order_to_float(t_key);
        const float u_val = float(ub[off_r + idx]);
        keep = u_val >= thr || (as_type<uint>(u_val) & 0x7fffffffu) >= 0x7f800000u;
    }
    const uint n = simd_sum(keep), off = simd_prefix_exclusive_sum(keep);
    uint p = 0u;
    if (lane == 0u && n) p = atomic_fetch_add_explicit(count + r, n, memory_order_relaxed);
    p = simd_broadcast_first(p);
    if (keep) ids[off_r + p + off] = idx;
}

// Optional Stage-2 4-bit upgrade (Plane 0 + Plane 1): zero-cost early return when count[r] <= 1024;
// on flat/uncertain rows (> 1024 survivors), tightens error bound 2.33x (3.5 -> 1.5) in-place with 0 v1 scratch!
kernel void qwen4_head_upgrade4(
    const device half*   x_scaled [[buffer(0)]],
    const device float4* grp_stats [[buffer(1)]],
    const device float4* row_scale [[buffer(2)]],
    const device uint*   packed [[buffer(3)]],
    const device bfloat* s [[buffer(4)]],
    const device bfloat* b [[buffer(5)]],
    const device int*    threshold [[buffer(6)]],
    device uint*         ids [[buffer(7)]],
    const device uint*   count [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint V = 248320u;
    const uint r = group.y;
    const uint cnt = count[r];
    if (cnt <= 1024u) return;
    const int t_key = threshold[r];
    if (t_key == INT_MIN) return;
    const float thr = ql_head_order_to_float(t_key);

    const uint g = group.x * 4u + sg;
    const ulong off_r = ulong(r) * V;
    device uint* ids_r = ids + off_r;
    const device ushort* plane1 = reinterpret_cast<const device ushort*>(packed) + QL_HEAD_PLANE1_U16;
    const float xs = row_scale[r].x;
    const float4 st = grp_stats[ulong(r) * 32ul + lane];
    const float s_term = fma(1.505f, st.y, 63.0f * st.z);
    const float b_term = 0.0005f * st.y;

    const device half4* xgp = reinterpret_cast<const device half4*>(x_scaled + ulong(r) * 2048ul + lane * 64u);
    half4 xh[16];
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) xh[j] = xgp[j];

    const uint kb = lane >> 1u;
    const uint wsub0 = (lane & 1u) << 1u;
    for (uint p = g; p < cnt; p += 1024u) {
        const uint row = ids_r[p];
        const uint tile = row >> 5u;
        const uint r_in = row & 31u;
        const ulong base_u32 = (ulong(tile) * 16ul + ulong(kb)) * 384ul;
        const uint elem0 = (r_in << 2u) | wsub0;
        const uint elem1 = elem0 + 1u;
        const ushort4 b2 = *reinterpret_cast<const device ushort4*>(plane1 + ulong(row) * 128ul + lane * 4u);

        float d4 = 0.0f;
        half4 qh[8], u0, u1, u2, u3;
        ql_unpack32_3bit_h4(packed[base_u32 + elem0], packed[base_u32 + 128ul + elem0], packed[base_u32 + 256ul + elem0], qh);
        ql_unpack16_1bit_h4(b2.x, u0, u1, u2, u3);
        d4 += dot(float4(xh[ 0]), float4(qh[0] + qh[0] + u0)) + dot(float4(xh[ 1]), float4(qh[1] + qh[1] + u1))
            + dot(float4(xh[ 2]), float4(qh[2] + qh[2] + u2)) + dot(float4(xh[ 3]), float4(qh[3] + qh[3] + u3));
        ql_unpack16_1bit_h4(b2.y, u0, u1, u2, u3);
        d4 += dot(float4(xh[ 4]), float4(qh[4] + qh[4] + u0)) + dot(float4(xh[ 5]), float4(qh[5] + qh[5] + u1))
            + dot(float4(xh[ 6]), float4(qh[6] + qh[6] + u2)) + dot(float4(xh[ 7]), float4(qh[7] + qh[7] + u3));

        ql_unpack32_3bit_h4(packed[base_u32 + elem1], packed[base_u32 + 128ul + elem1], packed[base_u32 + 256ul + elem1], qh);
        ql_unpack16_1bit_h4(b2.z, u0, u1, u2, u3);
        d4 += dot(float4(xh[ 8]), float4(qh[0] + qh[0] + u0)) + dot(float4(xh[ 9]), float4(qh[1] + qh[1] + u1))
            + dot(float4(xh[10]), float4(qh[2] + qh[2] + u2)) + dot(float4(xh[11]), float4(qh[3] + qh[3] + u3));
        ql_unpack16_1bit_h4(b2.w, u0, u1, u2, u3);
        d4 += dot(float4(xh[12]), float4(qh[4] + qh[4] + u0)) + dot(float4(xh[13]), float4(qh[5] + qh[5] + u1))
            + dot(float4(xh[14]), float4(qh[6] + qh[6] + u2)) + dot(float4(xh[15]), float4(qh[7] + qh[7] + u3));

        const ulong g_idx = ulong(row) * 32ul + ulong(lane);
        const float sc = float(s[g_idx]), bi = float(b[g_idx]);
        const float a_loc = fma(4.0f * sc * xs, d4, fma(fma(1.5f, sc, bi), st.x, 0.0f));
        const float e_loc = fma(abs(sc), s_term, fma(abs(bi), b_term, st.w));
        const float v2 = simd_sum(a_loc);
        const float err2 = simd_sum(e_loc);
        if (lane == 0u) {
            if (metal::isfinite(v2) && metal::isfinite(err2) && as_type<uint>(err2) < as_type<uint>(1e28f)) {
                const float ub2 = float(bfloat(v2 + err2 + fma(abs(v2), 0.0005f, 0.0002f)));
                if (ub2 < thr) ids_r[p] = 0xFFFFFFFFu;
            }
        }
    }
}

// Atomic compaction is unordered. Break ties by the original token ID across M rows (group.y).
kernel void qwen4_head_refine(const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
                              const device bfloat* s [[buffer(2)]], const device bfloat* b [[buffer(3)]],
                              const device uint* ids [[buffer(4)]], const device uint* count [[buffer(5)]],
                              device float* values [[buffer(6)]], device int* out_ids [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint V = 248320u;
    const uint r = group.y;
    const uint g = group.x * 4u + sg;
    const device bfloat* xr = x + ulong(r) * 2048ul;
    const device uint* ids_r = ids + ulong(r) * V;
    const uint cnt = count[r];
    float best = -INFINITY;
    int bestID = -1;
    for (uint p = g; p < cnt; p += 1024u) {
        const uint row_u = ids_r[p];
        if (row_u == 0xFFFFFFFFu) continue;
        const int row = int(row_u);
        const float v = qwen4_head_value(xr, w, s, b, row_u, lane);
        if ((as_type<uint>(v) & 0x7fffffffu) <= 0x7f800000u &&
            (bestID < 0 || v > best || (v == best && row < bestID))) {
            best = v;
            bestID = row;
        }
    }
    if (lane == 0u) {
        const ulong out_i = ulong(r) * 1024ul + g;
        values[out_i] = best;
        out_ids[out_i] = bestID;
    }
}
