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

// Optional accelerator for the 248320 x 2048 Q6 head. Each block of 16
// codes retains 5,5,4,4 bits per quartet. The low 16 bits of each packed
// quartet occupy a ushort. Its two high bits go into a separate byte plane.
// The original weights remain available for scoring candidates and logits.
constant constexpr uint QL_HEAD_BLOCKS = 248320u * 128u;

kernel void qwen4_head_pack(const device uint* w [[buffer(0)]], device uint2* packed [[buffer(1)]],
                            uint id [[thread_position_in_grid]]) {
    const uint a = w[3 * id], b = w[3 * id + 1], c = w[3 * id + 2];
    const uint4 v = uint4(a, (a >> 24) | (b << 8), (b >> 16) | (c << 16), c >> 8);
    const uint4 q = ((v >> 1) & 31) | ((v >> 2) & 992) | ((v >> 4) & 15360) | ((v >> 6) & 245760);
    packed[id] = as_type<uint2>(ushort4(q));
    reinterpret_cast<device uchar*>(packed + QL_HEAD_BLOCKS)[id] =
        uchar((q.x >> 16) | ((q.y >> 16) << 2) | ((q.z >> 16) << 4) | ((q.w >> 16) << 6));
}

// Zero-I2F half2 SWAR unpack of one 18-bit packed (5,5,4,4) code quartet into exact
// half4(c0, c1, 2*c2, 2*c3) so raw BF16 x needs no prescaled float4 copy.
static inline half4 ql_unpack_5544_h4_s2(uint v) {
    const half2 p01 = as_type<half2>((v & 31u) | (((v >> 5u) & 31u) << 16u) | 0x64006400u) - 1024.0h;
    const half2 p23 = as_type<half2>(((v >> 10u) & 15u) | (((v >> 14u) & 15u) << 16u) | 0x64006400u) - 1024.0h;
    return half4(p01, p23 + p23);
}

// Match ql_greedy<1>, including the BF16 conversion before comparison.
static inline float qwen4_head_value(const device bfloat* x, const device uint* w, const device bfloat* s,
                                     const device bfloat* b, uint row, uint lane) {
    float a[1] = {}, c[1] = {};
    ql_accum_pair<6u, 64u, 1u>(x, w + row * 384u + lane * 3u, s + row * 32u, b + row * 32u,
                              1u, 2048u, 0ul, 0ul, lane, a, c);
    return float(bfloat(simd_sum(a[0])));
}

// Precompute per-16-element activation stats ONCE for all M <= 4 rows (~10 KiB total),
// eliminating all per-row X stats/abs/guard ALU from the 248,320-row scan.
// Grid: (1, M, 1), TG: (128, 1, 1) -> 1 thread per 16-element block (128 * 16 = 2048).
kernel void qwen4_head_prep_x(
    const device bfloat* x [[buffer(0)]],
    device float4* stats_out [[buffer(1)]],
    device float* guard_out [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint r = tgid.y;
    const uint blk = tid; // 0..127
    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + ulong(r) * 2048ul + blk * 16u);
    const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
    const float4 xs = (x0 + x1) + (x2 + x3);
    const float sx = (xs.x + xs.y) + (xs.z + xs.w);
    const float4 av = abs(x0) + abs(x1) + abs(x2) + abs(x3);
    const float ax = dot(av, float4(1.0f));
    const float eb = dot(av, float4(0.525f, 0.525f, 1.525f, 1.525f)) + 1e-27f;
    const float bias_guard = ax * 0.0004f + 1e-27f;
    // Q6 computes the dot before applying its scale. A tiny scale
    // cannot recover a dot that already overflowed in FP32.
    const float guard = as_type<uint>(ax) >= as_type<uint>(1e34f) ? INFINITY : ax * 1e-28f;
    const float extra_bias = xs.z + xs.w;

    const ulong s_idx = ulong(r) * 128ul + blk;
    stats_out[s_idx] = float4(sx, extra_bias, eb, bias_guard);
    guard_out[s_idx] = guard;
}

// Exact B=1 branch-and-bound coarse scan over the 286 MB 5,5,4,4 packed head:
// 4 rows per SG iteration (100% L1-resident BF16 x + precomputed stats, zero I2F unpack).
kernel void qwen4_head_coarse(
    const device bfloat* x [[buffer(0)]],
    const device float4* stats_in [[buffer(1)]],
    const device float* guard_in [[buffer(2)]],
    const device uint2* w [[buffer(3)]],
    const device bfloat* s [[buffer(4)]],
    const device bfloat* b [[buffer(5)]],
    device float* ub [[buffer(6)]],
    device uint* ids [[buffer(7)]],
    device float* threshold [[buffer(8)]],
    device atomic_uint* count [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint V = 248320u;
    const uint i = group * 4u + sg;
    if (i == 0u && lane == 0u) {
        threshold[0] = -INFINITY;
        atomic_store_explicit(count, 0u, memory_order_relaxed);
    }
    float best = -INFINITY;
    uint bestID = 0u;
    const device uchar* extra_plane = reinterpret_cast<const device uchar*>(w + QL_HEAD_BLOCKS);

    for (uint row = i * 4u; row < V; row += 4096u) {
        float a[4] = {}, e[4] = {};
        for (uint blk = lane; blk < 128u; blk += 32u) {
            const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + blk * 16u);
            const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
            const float4 st = stats_in[blk]; // sx, extra_bias, eb, bias_guard
            const float gd = guard_in[blk];
            #pragma unroll
            for (uint t = 0u; t < 4u; ++t) {
                const uint r_id = row + t;
                const uint w_idx = r_id * 128u + blk;
                const ushort4 codes = as_type<ushort4>(w[w_idx]);
                const uint extra = extra_plane[w_idx];
                const half4 q0 = ql_unpack_5544_h4_s2(uint(codes[0]) | ((extra & 3u) << 16u));
                const half4 q1 = ql_unpack_5544_h4_s2(uint(codes[1]) | (((extra >> 2u) & 3u) << 16u));
                const half4 q2 = ql_unpack_5544_h4_s2(uint(codes[2]) | (((extra >> 4u) & 3u) << 16u));
                const half4 q3 = ql_unpack_5544_h4_s2(uint(codes[3]) | (((extra >> 6u) & 3u) << 16u));
                const float d = dot(x0, float4(q0)) + dot(x1, float4(q1))
                              + dot(x2, float4(q2)) + dot(x3, float4(q3));
                const uint g = r_id * 32u + (blk >> 2u);
                const float sc = float(s[g]), bi = float(b[g]);
                a[t] = fma(2.0f * sc, d, fma(sc, st.y, fma(fma(0.5f, sc, bi), st.x, a[t])));
                e[t] += fma(st.z, abs(sc), fma(st.w, abs(bi), gd));
            }
        }
        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            const float v = simd_sum(a[t]), err = simd_sum(e[t]);
            if (lane == 0u) {
                ub[row + t] =
                    as_type<uint>(err) >= as_type<uint>(1e28f) ? INFINITY : float(bfloat(v + err + 0.0002f));
                if (v > best) {
                    best = v;
                    bestID = row + t;
                }
            }
        }
    }
    if (lane == 0u) ids[i] = bestID;
}

// Score one estimate per SIMD group in the original Q6 format across M rows (group.y).
// Positive floats sort by their signed bits. If none qualify, retain every row.
kernel void qwen4_head_seed(const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
                            const device bfloat* s [[buffer(2)]], const device bfloat* b [[buffer(3)]],
                            const device uint* ids [[buffer(4)]], device atomic_int* threshold [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint V = 248320u;
    const uint r = group.y;
    const uint g = group.x * 4u + sg;
    float v = qwen4_head_value(x + ulong(r) * 2048ul, w, s, b, ids[ulong(r) * V + g], lane);
    if (lane == 0u && as_type<int>(v) > 0 && as_type<int>(v) <= 0x7f800000)
        atomic_fetch_max_explicit(threshold + r, as_type<int>(v), memory_order_relaxed);
}

// Reuse the seed buffer across M rows (gid.y). It has space for every row, including tied scores.
kernel void qwen4_head_filter(const device float* ub [[buffer(0)]],
                              const device float* threshold [[buffer(1)]], device uint* ids [[buffer(2)]],
                              device atomic_uint* count [[buffer(3)]], uint2 gid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint V = 248320u;
    const uint idx = gid.x;
    const uint r = gid.y;
    const ulong off_r = ulong(r) * V;
    const float u_val = ub[off_r + idx];
    uint keep = u_val >= threshold[r] || (as_type<uint>(u_val) & 0x7fffffffu) >= 0x7f800000u;
    uint n = simd_sum(keep), off = simd_prefix_exclusive_sum(keep), p = 0u;
    if (lane == 0u && n) p = atomic_fetch_add_explicit(count + r, n, memory_order_relaxed);
    p = simd_broadcast_first(p);
    if (keep) ids[off_r + p + off] = idx;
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
        int row = ids_r[p];
        float v = qwen4_head_value(xr, w, s, b, row, lane);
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
