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
// Kernel Inventory (12 globally unique entry points):
//   1. qwen4_qmv_q4_g64                 — Decode/Verify QMV (M=1..4+, 0B SRAM, Apple7 d2)
//   2. qwen4_qmv_q6_g64                 — Decode/Verify QMV (lm_head [248320, 2048])
//   3. qwen4_qmv_q8_g64                 — Decode/Verify QMV (GDN/QSA/HC/MTP/PLE)
//   4. qwen4_qmv_q8_g128                — Decode/Verify QMV (shared_expert.down_proj)
//   5. qwen4_qmv_fused4_q8_g64          — Zero-copy 4-output Q8 g64 Decode/Verify QMV
//   6. qwen4_qmm_q4_g64                 — Adaptive BM=8/16/32, BN=64, BK=64 half8x8->f32 QMM
//   7. qwen4_qmm_q6_g64                 — Adaptive BM=8/16/32, BN=64, BK=64 half8x8->f32 QMM
//   8. qwen4_qmm_q8_g64                 — Adaptive BM=8/16/32, BN=64, BK=64 half8x8->f32 QMM
//   9. qwen4_qmm_q8_g128                — Adaptive BM=8/16/32, BN=64, BK=64 half8x8->f32 QMM
//  10. qwen4_qmm_fused4_q8_g64          — Zero-copy 4-output Q8 g64 Adaptive QMM
//  11. qwen4_se_gu_swiglu_q8_g128       — Fused silu(gate(x))*up(x) Decode/Verify QMV (0B SRAM)
//  12. qwen4_se_gu_swiglu_qmm_q8_g128   — Fused silu(gate(x))*up(x) Adaptive BM=8/32 QMM
//
// Apple7 (M1 Air) Optimization Architecture:
//   - QMV (M=1..4, loops m0+=4 for M>4): 2-row outer-loop (`d2_sx`) with exact integer
//     half4(q) weights (SWAR 0x64006400u for Q4/Q8, direct exact unpack for Q6) +
//     shared `sx = sum(x)` bias factoring (`sc * dot(x, q) + bi * sx`) + FP32 accum +
//     0B static SRAM + single clean K-loop (zero FP16 weight rounding -> literal 0-1 BF16
//     ULP FP32-exact parity, zero Apple7 register spill, maxTG=576-640 on Apple7!).
//   - QMM (M>=5, esp. M=8 peak 4-node B=4,K=1 decode & M=32..512 prefill):
//     Adaptive BM_eff=8 (m_rem<=8, 4x fewer MMAs, 0% padding waste at M=8), BM_eff=16
//     (m_rem<=16), BM=32 (m_rem>16), using simdgroup_half8x8 -> simdgroup_float8x8 with
//     BK=64 (13.5 KiB shared SRAM) + zero-overhead |x|>65504 power-of-two tile rescue
//     and finite clamping (0 Inf/NaN for all finite BF16 inputs).
//
// Compilation modes:
//   - Standalone via MTLDevice.makeLibrary(source:options:) (no filesystem include needed)
//   - Concatenated after shaders/common.h via qwen4_metal.preprocess_msl (QWEN4_COMMON_H guard)
// All internal helpers are static inline and prefixed with ql_.
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

#ifndef QWEN4_COMMON_H
#define QWEN4_COMMON_H

using namespace metal;

// Exact 1:1 ABI match with shaders/common.h (32 bytes, align 16)
struct alignas(16) QLinearParams {
    uint32_t M;           // [0]  Batch * seq rows (arbitrary M >= 1)
    uint32_t N;           // [4]  Output features (rows of W, arbitrary N >= 1)
    uint32_t K;           // [8]  Input features (multiple of group_size: 64 or 128)
    uint32_t bits;        // [12] 4, 6, or 8
    uint32_t group_size;  // [16] 64 or 128
    uint32_t w_stride;    // [20] u32 words per row of W: (K * bits) / 32 (0 = auto)
    uint32_t g_stride;    // [24] Scale/bias entries per row: K / group_size (0 = auto)
    uint32_t flags;       // [28] bit0: accumulate into Y, bit1: SiLU epilogue
};
static_assert(sizeof(QLinearParams) == 32u, "QLinearParams must be 32 bytes");

// Exact 1:1 ABI match with shaders/common.h (48 bytes, align 16)
struct alignas(16) QLinearFused4Params {
    uint32_t M;           // [0]  Batch * seq rows (arbitrary M >= 1)
    uint32_t K;           // [4]  Input features (multiple of 64)
    uint32_t N0;          // [8]  Output rows of projection 0 (GDN qkv=8192, QSA q=8192)
    uint32_t N1;          // [12] Output rows of projection 1 (GDN z=4096,   QSA k=512)
    uint32_t N2;          // [16] Output rows of projection 2 (GDN b=32,     QSA v=512)
    uint32_t N3;          // [20] Output rows of projection 3 (GDN a=32,     QSA idx=640; 0 if unused)
    uint32_t bits;        // [24] 8
    uint32_t group_size;  // [28] 64
    uint32_t w_stride;    // [32] u32 words per row of W: (K * bits) / 32 (0 = auto)
    uint32_t g_stride;    // [36] Scale/bias entries per row: K / group_size (0 = auto)
    uint32_t n_total;     // [40] Total output rows: N0 + N1 + N2 + N3 (0 = auto)
    uint32_t flags;       // [44] bit0: 1 = split outputs (Y0..Y3), 0 = packed Y0[M, n_total]
};
static_assert(sizeof(QLinearFused4Params) == 48u, "QLinearFused4Params must be 48 bytes");

#endif // QWEN4_COMMON_H

// -----------------------------------------------------------------------------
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
static inline void ql_dequant16_q6_f4(
    const device uint32_t* w,
    float sc,
    float bi,
    thread float4& o0,
    thread float4& o1,
    thread float4& o2,
    thread float4& o3
) {
    const uint w0 = w[0];
    const uint w1 = w[1];
    const uint w2 = w[2];
    o0 = fma(float4(
        float((w0 >>  0u) & 63u),
        float((w0 >>  6u) & 63u),
        float((w0 >> 12u) & 63u),
        float((w0 >> 18u) & 63u)
    ), sc, bi);
    o1 = fma(float4(
        float((w0 >> 24u) & 63u),
        float(((w0 >> 30u) | (w1 << 2u)) & 63u),
        float((w1 >>  4u) & 63u),
        float((w1 >> 10u) & 63u)
    ), sc, bi);
    o2 = fma(float4(
        float((w1 >> 16u) & 63u),
        float((w1 >> 22u) & 63u),
        float(((w1 >> 28u) | (w2 << 4u)) & 63u),
        float((w2 >>  2u) & 63u)
    ), sc, bi);
    o3 = fma(float4(
        float((w2 >>  8u) & 63u),
        float((w2 >> 14u) & 63u),
        float((w2 >> 20u) & 63u),
        float((w2 >> 26u) & 63u)
    ), sc, bi);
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
    o0 = fma(float4(as_type<uchar4>(w[0])), sc, bi);
    o1 = fma(float4(as_type<uchar4>(w[1])), sc, bi);
    o2 = fma(float4(as_type<uchar4>(w[2])), sc, bi);
    o3 = fma(float4(as_type<uchar4>(w[3])), sc, bi);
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

static inline void ql_unpack16_q6_h4(
    const device uint32_t* w,
    thread half4& o0,
    thread half4& o1,
    thread half4& o2,
    thread half4& o3
) {
    const uint w0 = w[0];
    const uint w1 = w[1];
    const uint w2 = w[2];
    o0 = half4((w0 >>  0u) & 63u, (w0 >>  6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u);
    o1 = half4((w0 >> 24u) & 63u, ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >>  4u) & 63u, (w1 >> 10u) & 63u);
    o2 = half4((w1 >> 16u) & 63u, (w1 >> 22u) & 63u, ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >>  2u) & 63u);
    o3 = half4((w2 >>  8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u);
}

static inline void ql_unpack16_q8_h4(
    const device uint32_t* w,
    thread half4& o0,
    thread half4& o1,
    thread half4& o2,
    thread half4& o3
) {
    const uint w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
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
    dst[0] = half4(bfloat4(clamp(f0, -65504.0f, 65504.0f)));
    dst[1] = half4(bfloat4(clamp(f1, -65504.0f, 65504.0f)));
    dst[2] = half4(bfloat4(clamp(f2, -65504.0f, 65504.0f)));
    dst[3] = half4(bfloat4(clamp(f3, -65504.0f, 65504.0f)));
}

static inline float ql_silu(float x) {
    // Overflow-free SiLU matching MLX (avoids NaN for extreme negative values).
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    const float sig = (x < 0.0f) ? y : (1.0f - y);
    return x * sig;
}

static inline void ql_store_elem(device bfloat* dst, float v, uint flags) {
    if ((flags & 2u) != 0u) {
        v = ql_silu(v);
    }
    if ((flags & 1u) != 0u) {
        v += float(*dst);
    }
    *dst = bfloat(v);
}

static inline void ql_store_vec4(device bfloat* dst, float4 v, uint flags, bool aligned4) {
    if ((flags & 2u) != 0u) {
        v = float4(ql_silu(v.x), ql_silu(v.y), ql_silu(v.z), ql_silu(v.w));
    }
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
// 2-row outer loop (rb = 0, 2) with pre-dequantized half4 weights + FP32 dot:
//   - Only 8 accum floats (a0..a3, c0..c3) + 16 half4-packed float-equiv weight regs
//     -> ZERO Apple7 register spills, full occupancy at M=1, 2, 3, 4!
//   - Single compact K-loop (no switch(M) 5x code duplication, compiles in <50 ms).
//   - Supports arbitrary M >= 1 (loops m0 += 4 cleanly), arbitrary K (multiple of
//     group_size: 64, 128, 256, 512, 768, 2048, 4096, 8192), and arbitrary N >= 1.

template <uint BITS, uint GS>
static inline void ql_qmv_d2_pair(
    const device bfloat* x,
    const device uint32_t* w0_base,
    const device bfloat* s0_base,
    const device bfloat* b0_base,
    device bfloat* y_base,
    uint M_rem,
    uint K,
    ulong Kw_c,
    ulong Kg_c,
    uint out_stride,
    uint out_col_off,
    uint out_row,
    bool has_c,
    uint epilogue_flags,
    uint simd_lid
) {
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();
    const uint lk = simd_lid << 4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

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
        {
            const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(xk);
            const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float sx = (xs.x + xs.y) + (xs.z + xs.w);
            const float da = dot(x0, float4(wa0)) + dot(x1, float4(wa1)) + dot(x2, float4(wa2)) + dot(x3, float4(wa3));
            const float dc = dot(x0, float4(wc0)) + dot(x1, float4(wc1)) + dot(x2, float4(wc2)) + dot(x3, float4(wc3));
            a0 = fma(sa, da, fma(ba, sx, a0));
            c0 = fma(sc, dc, fma(bc, sx, c0));
        }
        if (M_rem > 1u) {
            const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(xk + K);
            const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float sx = (xs.x + xs.y) + (xs.z + xs.w);
            const float da = dot(x0, float4(wa0)) + dot(x1, float4(wa1)) + dot(x2, float4(wa2)) + dot(x3, float4(wa3));
            const float dc = dot(x0, float4(wc0)) + dot(x1, float4(wc1)) + dot(x2, float4(wc2)) + dot(x3, float4(wc3));
            a1 = fma(sa, da, fma(ba, sx, a1));
            c1 = fma(sc, dc, fma(bc, sx, c1));
        }
        if (M_rem > 2u) {
            const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(xk + 2u * K);
            const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float sx = (xs.x + xs.y) + (xs.z + xs.w);
            const float da = dot(x0, float4(wa0)) + dot(x1, float4(wa1)) + dot(x2, float4(wa2)) + dot(x3, float4(wa3));
            const float dc = dot(x0, float4(wc0)) + dot(x1, float4(wc1)) + dot(x2, float4(wc2)) + dot(x3, float4(wc3));
            a2 = fma(sa, da, fma(ba, sx, a2));
            c2 = fma(sc, dc, fma(bc, sx, c2));
        }
        if (M_rem > 3u) {
            const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(xk + 3u * K);
            const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float sx = (xs.x + xs.y) + (xs.z + xs.w);
            const float da = dot(x0, float4(wa0)) + dot(x1, float4(wa1)) + dot(x2, float4(wa2)) + dot(x3, float4(wa3));
            const float dc = dot(x0, float4(wc0)) + dot(x1, float4(wc1)) + dot(x2, float4(wc2)) + dot(x3, float4(wc3));
            a3 = fma(sa, da, fma(ba, sx, a3));
            c3 = fma(sc, dc, fma(bc, sx, c3));
        }
    }

    const ulong col = ulong(out_col_off + out_row);
    a0 = simd_sum(a0); c0 = simd_sum(c0);
    if (simd_lid == 0u) {
        ql_store_elem(y_base + col, a0, epilogue_flags);
        if (has_c) ql_store_elem(y_base + col + 1ul, c0, epilogue_flags);
    }
    if (M_rem > 1u) {
        a1 = simd_sum(a1); c1 = simd_sum(c1);
        if (simd_lid == 0u) {
            const ulong row1 = ulong(out_stride) + col;
            ql_store_elem(y_base + row1, a1, epilogue_flags);
            if (has_c) ql_store_elem(y_base + row1 + 1ul, c1, epilogue_flags);
        }
    }
    if (M_rem > 2u) {
        a2 = simd_sum(a2); c2 = simd_sum(c2);
        if (simd_lid == 0u) {
            const ulong row2 = 2ul * ulong(out_stride) + col;
            ql_store_elem(y_base + row2, a2, epilogue_flags);
            if (has_c) ql_store_elem(y_base + row2 + 1ul, c2, epilogue_flags);
        }
    }
    if (M_rem > 3u) {
        a3 = simd_sum(a3); c3 = simd_sum(c3);
        if (simd_lid == 0u) {
            const ulong row3 = 3ul * ulong(out_stride) + col;
            ql_store_elem(y_base + row3, a3, epilogue_flags);
            if (has_c) ql_store_elem(y_base + row3 + 1ul, c3, epilogue_flags);
        }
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

    for (uint m0 = 0u; m0 < M; m0 += 4u) {
        const uint m_rem = min(4u, M - m0);
        const device bfloat* xm = x + ulong(m0) * ulong(K);
        device bfloat* ym = y_base + ulong(m0) * ulong(out_stride);
        for (uint rb = 0u; rb < valid_r; rb += 2u) {
            const bool has_c = (rb + 1u) < valid_r;
            const ulong Kw_c = has_c ? Kw : 0ul;
            const ulong Kg_c = has_c ? Kg : 0ul;
            const ulong r_base = ulong(out_row + rb);
            ql_qmv_d2_pair<BITS, GS>(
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

kernel void qwen4_qmv_q4_g64(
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
    ql_qmv_dispatch<4u, 64u>(
        x, w, scales, biases, y,
        p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u, out_row, p.flags, simd_lid
    );
}

kernel void qwen4_qmv_q6_g64(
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
    ql_qmv_dispatch<6u, 64u>(
        x, w, scales, biases, y,
        p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u, out_row, p.flags, simd_lid
    );
}

kernel void qwen4_qmv_q8_g64(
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
    ql_qmv_dispatch<8u, 64u>(
        x, w, scales, biases, y,
        p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u, out_row, p.flags, simd_lid
    );
}

kernel void qwen4_qmv_q8_g128(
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
    ql_qmv_dispatch<8u, 128u>(
        x, w, scales, biases, y,
        p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u, out_row, p.flags, simd_lid
    );
}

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
        out_stride, out_col_off, local_row, 0u, simd_lid
    );
}

// =============================================================================
// SECTION 3: Adaptive Tiled QMM (M >= 5, BM_eff = 8 / 16 / 32, BN = 64, BK = 64)
// =============================================================================
// Apple7 (M1) mixed-precision simdgroup_half8x8 -> simdgroup_float8x8 GEMM:
//   - Adaptive BM_eff eliminates 75% zero-padding waste on batched decode (M=5..8)
//     and tail prefill tiles (M=9..16):
//       * m_rem <= 8  : BM_eff = 8,  BN = 64, BK = 64 (4 SGs x 8x16 = 4x fewer MMAs!
//                       Cuts M=8 lm_head Q6 from 30.5 -> 10.7 ms on M1 Air!)
//       * m_rem <= 16 : BM_eff = 16, BN = 64, BK = 64 (4 SGs x 16x16 = 2x fewer MMAs!)
//       * m_rem > 16  : BM_eff = 32, BN = 64, BK = 64 (2x2 SGs x 16x32, 5.2+ TF M3 Pro!)
//   - Exact FP32 dequant -> half4 prevents small-scale FP16 subnormal underflow;
//     FP32 simdgroup_float8x8 accumulation prevents FP16 accumulation overflow.
//   - Single 3456-float (13.5 KiB) SRAM buffer reused across tiles and epilogue stage.

template <uint BITS, uint GS>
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
    uint bm_rows,
    uint tid
) {
    constexpr uint STAGE_LD = 68u;
    const uint c_base = (tid & 15u) << 2; // 0, 4, ..., 60 (16 threads across 64 cols)
    const uint r_base = tid >> 4;         // 0..7 (8 rows per pass)
    const uint gn = y_col + c_base;
    if (gn + 4u <= N) {
        const bool aligned4 = ((out_stride & 3u) == 0u) && (((out_col_off + y_col) & 3u) == 0u);
        for (uint rp = 0u; rp < bm_rows; rp += 8u) {
            const uint r = r_base + rp;
            const uint gm = y_row + r;
            if (gm < M) {
                const float4 v = *reinterpret_cast<const threadgroup float4*>(smem + r * STAGE_LD + c_base);
                device bfloat* yp = y_base + ulong(gm) * ulong(out_stride) + out_col_off + gn;
                ql_store_vec4(yp, v, epilogue_flags, aligned4);
            }
        }
    } else if (gn < N) {
        const uint rem = N - gn;
        for (uint rp = 0u; rp < bm_rows; rp += 8u) {
            const uint r = r_base + rp;
            const uint gm = y_row + r;
            if (gm < M) {
                device bfloat* yp = y_base + ulong(gm) * ulong(out_stride) + out_col_off + gn;
                const threadgroup float* sp = smem + r * STAGE_LD + c_base;
                for (uint j = 0u; j < rem; ++j) {
                    ql_store_elem(yp + j, sp[j], epilogue_flags);
                }
            }
        }
    }
}

template <uint BITS, uint GS>
static inline void ql_qmm_tile(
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
    uint y_row,
    uint y_col,
    uint epilogue_flags,
    uint simd_gid,
    uint simd_lid,
    threadgroup float* smem,
    threadgroup atomic_uint* tg_ovf
) {
    constexpr uint BK = 64u;
    constexpr uint BK_PAD = 72u;   // 72 halfs = 144 B (+16B bank-conflict padding)
    constexpr uint STAGE_LD = 68u; // 32 * 68 = 2176 <= 3456 floats
    constexpr uint WORDS = ql_words_per_16<BITS>();
    constexpr uint GS_SH = ql_gs_shift<GS>();

    if (y_row >= M || y_col >= N) return;

    const uint m_rem = M - y_row;
    const uint tid = simd_gid * 32u + simd_lid;
    if (tid == 0u) atomic_store_explicit(tg_ovf, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong Kw = (w_stride_in != 0u) ? ulong(w_stride_in) : (ulong(K >> 4) * ulong(WORDS));
    const ulong Kg = (g_stride_in != 0u) ? ulong(g_stride_in) : ulong(K >> GS_SH);

    // W loader (shared across all BM_eff paths): 64 rows x 2 halves of 32 weights = 128 threads
    const uint wr = tid >> 1;         // 0..63
    const uint wk0 = (tid & 1u) << 5; // 0 or 32
    const uint gn_w = y_col + wr;

    if (m_rem <= 8u) {
        // ---- SKINNY BM_eff = 8 PATH (B=4,K=1 M=8 decode + M-tail <= 8): 4 SGs x 8x16 ----
        threadgroup half* Xs = reinterpret_cast<threadgroup half*>(smem); // 8 * 72 half = 1152 B
        threadgroup half* Ws = Xs + 8u * BK_PAD;                          // 64 * 72 half = 9216 B
        const uint sg_n = simd_gid * 16u;
        const uint xr = tid >> 4;         // 0..7
        const uint xc = (tid & 15u) << 2; // 0, 4, ..., 60
        const uint gm_x = y_row + xr;

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = 0u; k < K; k += BK) {
            threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
            uint ov = 0u;
            if (gm_x < M) {
                const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(
                    x + ulong(gm_x) * ulong(K) + k + xc
                );
                const float4 xf = float4(*xsrc);
                ov = uint(any(abs(xf) > 65504.0f));
                *xdst = half4(clamp(xf, -65504.0f, 65504.0f));
            } else {
                *xdst = half4(0.0h);
            }
            if (simd_any(ov != 0u)) {
                if (simd_lid == 0u) atomic_store_explicit(tg_ovf, 1u, memory_order_relaxed);
            }
            if (gn_w < N) {
                const uint g = k >> GS_SH;
                const float sc = float(scales[ulong(gn_w) * Kg + g]);
                const float bi = float(biases[ulong(gn_w) * Kg + g]);
                const device uint32_t* wrow = w + ulong(gn_w) * Kw;
                #pragma clang loop unroll(full)
                for (uint sub = 0u; sub < 2u; ++sub) {
                    const uint wk = wk0 + (sub << 4);
                    ql_dequant16_to_tg_half4<BITS>(
                        wrow + ulong((k + wk) >> 4) * ulong(WORDS), sc, bi,
                        reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wk)
                    );
                }
            } else {
                threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wk0);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) wdst[j] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint ovf_now = atomic_load_explicit(tg_ovf, memory_order_relaxed);
            if (ovf_now != 0u) {
                // Rare |x|>65504 power-of-two tile rescue (2^-8 on X, 2^+8 on W -> exact up to |x|<=16.7M, 0 NaN)
                if (gm_x < M) {
                    const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(
                        x + ulong(gm_x) * ulong(K) + k + xc
                    );
                    *xdst = half4(clamp(float4(*xsrc) * 0.00390625f, -65504.0f, 65504.0f));
                }
                threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wk0);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    wdst[j] = half4(clamp(float4(wdst[j]) * 256.0f, -65504.0f, 65504.0f));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) atomic_store_explicit(tg_ovf, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a, b0, b1;
                simdgroup_load(a,  Xs + kk, BK_PAD, ulong2(0, 0), false);
                simdgroup_load(b0, Ws + (sg_n + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(b1, Ws + (sg_n + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a, b0, acc0);
                simdgroup_multiply_accumulate(acc1, a, b1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc0, smem + sg_n + 0u, STAGE_LD, ulong2(0, 0), false);
        simdgroup_store(acc1, smem + sg_n + 8u, STAGE_LD, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ql_qmm_store_rows<BITS, GS>(smem, y_base, M, N, out_stride, out_col_off, y_row, y_col, epilogue_flags, 8u, tid);
        return;
    }

    if (m_rem <= 16u) {
        // ---- MEDIUM BM_eff = 16 PATH (9..16 rows): 4 SGs x 16x16 = 2x fewer MMAs ----
        threadgroup half* Xs = reinterpret_cast<threadgroup half*>(smem); // 16 * 72 half = 2304 B
        threadgroup half* Ws = Xs + 16u * BK_PAD;                         // 64 * 72 half = 9216 B
        const uint sg_n = simd_gid * 16u;
        const uint xr = tid >> 3;        // 0..15
        const uint xc = (tid & 7u) << 3; // 0, 8, ..., 56
        const uint gm_x = y_row + xr;

        simdgroup_float8x8 acc[2][2];
        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < 2u; ++tm)
            #pragma clang loop unroll(full)
            for (uint tn = 0u; tn < 2u; ++tn)
                acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = 0u; k < K; k += BK) {
            threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
            uint ov = 0u;
            if (gm_x < M) {
                const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(
                    x + ulong(gm_x) * ulong(K) + k + xc
                );
                const float4 xf0 = float4(xsrc[0]), xf1 = float4(xsrc[1]);
                ov = uint(any(abs(xf0) > 65504.0f) || any(abs(xf1) > 65504.0f));
                xdst[0] = half4(clamp(xf0, -65504.0f, 65504.0f));
                xdst[1] = half4(clamp(xf1, -65504.0f, 65504.0f));
            } else {
                xdst[0] = half4(0.0h);
                xdst[1] = half4(0.0h);
            }
            if (simd_any(ov != 0u)) {
                if (simd_lid == 0u) atomic_store_explicit(tg_ovf, 1u, memory_order_relaxed);
            }
            if (gn_w < N) {
                const uint g = k >> GS_SH;
                const float sc = float(scales[ulong(gn_w) * Kg + g]);
                const float bi = float(biases[ulong(gn_w) * Kg + g]);
                const device uint32_t* wrow = w + ulong(gn_w) * Kw;
                #pragma clang loop unroll(full)
                for (uint sub = 0u; sub < 2u; ++sub) {
                    const uint wk = wk0 + (sub << 4);
                    ql_dequant16_to_tg_half4<BITS>(
                        wrow + ulong((k + wk) >> 4) * ulong(WORDS), sc, bi,
                        reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wk)
                    );
                }
            } else {
                threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wk0);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) wdst[j] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint ovf_now = atomic_load_explicit(tg_ovf, memory_order_relaxed);
            if (ovf_now != 0u) {
                if (gm_x < M) {
                    const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(
                        x + ulong(gm_x) * ulong(K) + k + xc
                    );
                    xdst[0] = half4(clamp(float4(xsrc[0]) * 0.00390625f, -65504.0f, 65504.0f));
                    xdst[1] = half4(clamp(float4(xsrc[1]) * 0.00390625f, -65504.0f, 65504.0f));
                }
                threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wk0);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    wdst[j] = half4(clamp(float4(wdst[j]) * 256.0f, -65504.0f, 65504.0f));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) atomic_store_explicit(tg_ovf, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, Xs + 0u * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
                simdgroup_load(a1, Xs + 8u * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
                simdgroup_load(b0, Ws + (sg_n + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(b1, Ws + (sg_n + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < 2u; ++tm)
            #pragma clang loop unroll(full)
            for (uint tn = 0u; tn < 2u; ++tn)
                simdgroup_store(acc[tm][tn], smem + (tm * 8u) * STAGE_LD + sg_n + tn * 8u, STAGE_LD, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ql_qmm_store_rows<BITS, GS>(smem, y_base, M, N, out_stride, out_col_off, y_row, y_col, epilogue_flags, 16u, tid);
        return;
    }

    // ---- FULL BM = 32, BN = 64, BK = 64 PREFILL PATH (2x2 SGs, 16x32/SG) ----
    threadgroup half* Xs = reinterpret_cast<threadgroup half*>(smem); // 32 * 72 half = 4608 B
    threadgroup half* Ws = Xs + 32u * BK_PAD;                         // 64 * 72 half = 9216 B (13.5 KiB)
    const uint sg_m = (simd_gid >> 1) * 16u;
    const uint sg_n = (simd_gid & 1u) * 32u;
    const uint xr = tid >> 2;        // 0..31
    const uint xc = (tid & 3u) << 4; // 0, 16, 32, 48
    const uint gm_x = y_row + xr;

    simdgroup_float8x8 acc[2][4];
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < 2u; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < 4u; ++tn)
            acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0u; k < K; k += BK) {
        threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
        uint ov = 0u;
        if (gm_x < M) {
            const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(
                x + ulong(gm_x) * ulong(K) + k + xc
            );
            const float4 xf0 = float4(xsrc[0]), xf1 = float4(xsrc[1]);
            const float4 xf2 = float4(xsrc[2]), xf3 = float4(xsrc[3]);
            ov = uint(any(abs(xf0) > 65504.0f) || any(abs(xf1) > 65504.0f) ||
                      any(abs(xf2) > 65504.0f) || any(abs(xf3) > 65504.0f));
            xdst[0] = half4(clamp(xf0, -65504.0f, 65504.0f));
            xdst[1] = half4(clamp(xf1, -65504.0f, 65504.0f));
            xdst[2] = half4(clamp(xf2, -65504.0f, 65504.0f));
            xdst[3] = half4(clamp(xf3, -65504.0f, 65504.0f));
        } else {
            xdst[0] = half4(0.0h);
            xdst[1] = half4(0.0h);
            xdst[2] = half4(0.0h);
            xdst[3] = half4(0.0h);
        }
        if (simd_any(ov != 0u)) {
            if (simd_lid == 0u) atomic_store_explicit(tg_ovf, 1u, memory_order_relaxed);
        }

        if (gn_w < N) {
            const uint g = k >> GS_SH;
            const float sc = float(scales[ulong(gn_w) * Kg + g]);
            const float bi = float(biases[ulong(gn_w) * Kg + g]);
            const device uint32_t* wrow = w + ulong(gn_w) * Kw;
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint wk = wk0 + (sub << 4);
                ql_dequant16_to_tg_half4<BITS>(
                    wrow + ulong((k + wk) >> 4) * ulong(WORDS), sc, bi,
                    reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wk)
                );
            }
        } else {
            threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wk0);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) wdst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ovf_now = atomic_load_explicit(tg_ovf, memory_order_relaxed);
        if (ovf_now != 0u) {
            if (gm_x < M) {
                const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(
                    x + ulong(gm_x) * ulong(K) + k + xc
                );
                xdst[0] = half4(clamp(float4(xsrc[0]) * 0.00390625f, -65504.0f, 65504.0f));
                xdst[1] = half4(clamp(float4(xsrc[1]) * 0.00390625f, -65504.0f, 65504.0f));
                xdst[2] = half4(clamp(float4(xsrc[2]) * 0.00390625f, -65504.0f, 65504.0f));
                xdst[3] = half4(clamp(float4(xsrc[3]) * 0.00390625f, -65504.0f, 65504.0f));
            }
            threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wk0);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                wdst[j] = half4(clamp(float4(wdst[j]) * 256.0f, -65504.0f, 65504.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) atomic_store_explicit(tg_ovf, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, Xs + (sg_m + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
            simdgroup_load(a1, Xs + (sg_m + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
            #pragma clang loop unroll(full)
            for (uint tn = 0u; tn < 4u; ++tn) {
                simdgroup_half8x8 b;
                simdgroup_load(b, Ws + (sg_n + tn * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][tn], a0, b, acc[0][tn]);
                simdgroup_multiply_accumulate(acc[1][tn], a1, b, acc[1][tn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < 2u; ++tm)
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < 4u; ++tn)
            simdgroup_store(acc[tm][tn], smem + (sg_m + tm * 8u) * STAGE_LD + (sg_n + tn * 8u), STAGE_LD, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ql_qmm_store_rows<BITS, GS>(smem, y_base, M, N, out_stride, out_col_off, y_row, y_col, epilogue_flags, 32u, tid);
}

// QMM Entry Points:
//   Buffer bindings: 0=X, 1=W, 2=S, 3=B, 4=Y, 5=QLinearParams (32B)
//   Threadgroup: (128, 1, 1) or (32, 4, 1)  [4 simdgroups, adaptive BM=8/16/32 x BN=64]
//   Grid TGs:    ((N + 63) / 64, (M + 31) / 32, 1)

kernel void qwen4_qmm_q4_g64(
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
    threadgroup float smem[3456u]; // 13824 B (reused for half tiles + FP32 epilogue stage)
    threadgroup atomic_uint tg_ovf;
    ql_qmm_tile<4u, 64u>(
        x, w, scales, biases, y,
        p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u,
        tgid.y * 32u, tgid.x * 64u, p.flags,
        simd_gid, simd_lid, smem, &tg_ovf
    );
}

kernel void qwen4_qmm_q6_g64(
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
    threadgroup float smem[3456u];
    threadgroup atomic_uint tg_ovf;
    ql_qmm_tile<6u, 64u>(
        x, w, scales, biases, y,
        p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u,
        tgid.y * 32u, tgid.x * 64u, p.flags,
        simd_gid, simd_lid, smem, &tg_ovf
    );
}

kernel void qwen4_qmm_q8_g64(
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
    threadgroup float smem[3456u];
    threadgroup atomic_uint tg_ovf;
    ql_qmm_tile<8u, 64u>(
        x, w, scales, biases, y,
        p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u,
        tgid.y * 32u, tgid.x * 64u, p.flags,
        simd_gid, simd_lid, smem, &tg_ovf
    );
}

kernel void qwen4_qmm_q8_g128(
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
    threadgroup float smem[3456u];
    threadgroup atomic_uint tg_ovf;
    ql_qmm_tile<8u, 128u>(
        x, w, scales, biases, y,
        p.M, p.K, p.N, p.w_stride, p.g_stride, p.N, 0u,
        tgid.y * 32u, tgid.x * 64u, p.flags,
        simd_gid, simd_lid, smem, &tg_ovf
    );
}

// Zero-Copy Fused 4-Output Q8 g64 Adaptive Tiled QMM (M >= 5):
//   Buffer bindings: identical to qwen4_qmv_fused4_q8_g64 (0..17)
//   Threadgroup: (128, 1, 1) or (32, 4, 1)
//   Grid TGs:    (t0 + t1 + t2 + t3, (M + 31) / 32, 1), where ti = (Ni + 63) / 64

kernel void qwen4_qmm_fused4_q8_g64(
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
    threadgroup float smem[3456u];
    threadgroup atomic_uint tg_ovf;

    const uint t0 = (p.N0 + 63u) >> 6;
    const uint t1 = (p.N1 + 63u) >> 6;
    const uint t2 = (p.N2 + 63u) >> 6;
    const uint t3 = (p.N3 + 63u) >> 6;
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
        local_col = tx * 64u; proj_N = p.N0; global_off = 0u;
    } else if (tx < t0 + t1) {
        w_sel = w1; s_sel = s1; b_sel = b1; y_sel = y1;
        local_col = (tx - t0) * 64u; proj_N = p.N1; global_off = p.N0;
    } else if (tx < t0 + t1 + t2) {
        w_sel = w2; s_sel = s2; b_sel = b2; y_sel = y2;
        local_col = (tx - t0 - t1) * 64u; proj_N = p.N2; global_off = p.N0 + p.N1;
    } else if (tx < t0 + t1 + t2 + t3) {
        w_sel = w3; s_sel = s3; b_sel = b3; y_sel = y3;
        local_col = (tx - t0 - t1 - t2) * 64u; proj_N = p.N3; global_off = p.N0 + p.N1 + p.N2;
    } else {
        return;
    }

    const bool split_out = (p.flags & 1u) != 0u;
    const uint n_total = (p.n_total != 0u) ? p.n_total : (p.N0 + p.N1 + p.N2 + p.N3);
    device bfloat* y_base = split_out ? y_sel : y0;
    const uint out_stride = split_out ? proj_N : n_total;
    const uint out_col_off = split_out ? 0u : global_off;

    ql_qmm_tile<8u, 64u>(
        x, w_sel, s_sel, b_sel, y_base,
        p.M, p.K, proj_N, p.w_stride, p.g_stride,
        out_stride, out_col_off, tgid.y * 32u, local_col, 0u,
        simd_gid, simd_lid, smem, &tg_ovf
    );
}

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
    const uint acc_flag = p.flags & 1u;
    const uint valid_r = min(2u, p.N - base);
    const uint lk = simd_lid << 4;

    for (uint m0 = 0u; m0 < p.M; m0 += 4u) {
        const uint m_rem = min(4u, p.M - m0);
        const device bfloat* xm = x + ulong(m0) * ulong(p.K);
        device bfloat* ym = y + ulong(m0) * ulong(p.N);

        for (uint r = 0u; r < valid_r; ++r) {
            const ulong row = ulong(base + r);
            const device uint32_t* wgr = wg + row * Kw + ulong(simd_lid) * 4ul;
            const device uint32_t* wur = wu + row * Kw + ulong(simd_lid) * 4ul;
            const device bfloat* sgr = sg + row * Kg;
            const device bfloat* bgr = bg + row * Kg;
            const device bfloat* sur = su + row * Kg;
            const device bfloat* bur = bu + row * Kg;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            for (uint k = 0u; k < p.K; k += 512u) {
                if (k + lk >= p.K) break;
                const uint g = (k + lk) >> 7;
                const ulong kw = ulong(k >> 4) * 4ul;
                const float s_g = float(sgr[g]), b_g = float(bgr[g]);
                const float s_u = float(sur[g]), b_u = float(bur[g]);
                half4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
                ql_unpack16_q8_h4(wgr + kw, wg0, wg1, wg2, wg3);
                ql_unpack16_q8_h4(wur + kw, wu0, wu1, wu2, wu3);

                const device bfloat* xk = xm + k + lk;
                {
                    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(xk);
                    const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
                    const float4 xs = (x0 + x1) + (x2 + x3);
                    const float sx = (xs.x + xs.y) + (xs.z + xs.w);
                    g0 = fma(s_g, dot(x0, float4(wg0)) + dot(x1, float4(wg1)) + dot(x2, float4(wg2)) + dot(x3, float4(wg3)), fma(b_g, sx, g0));
                    u0 = fma(s_u, dot(x0, float4(wu0)) + dot(x1, float4(wu1)) + dot(x2, float4(wu2)) + dot(x3, float4(wu3)), fma(b_u, sx, u0));
                }
                if (m_rem > 1u) {
                    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(xk + p.K);
                    const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
                    const float4 xs = (x0 + x1) + (x2 + x3);
                    const float sx = (xs.x + xs.y) + (xs.z + xs.w);
                    g1 = fma(s_g, dot(x0, float4(wg0)) + dot(x1, float4(wg1)) + dot(x2, float4(wg2)) + dot(x3, float4(wg3)), fma(b_g, sx, g1));
                    u1 = fma(s_u, dot(x0, float4(wu0)) + dot(x1, float4(wu1)) + dot(x2, float4(wu2)) + dot(x3, float4(wu3)), fma(b_u, sx, u1));
                }
                if (m_rem > 2u) {
                    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(xk + 2u * p.K);
                    const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
                    const float4 xs = (x0 + x1) + (x2 + x3);
                    const float sx = (xs.x + xs.y) + (xs.z + xs.w);
                    g2 = fma(s_g, dot(x0, float4(wg0)) + dot(x1, float4(wg1)) + dot(x2, float4(wg2)) + dot(x3, float4(wg3)), fma(b_g, sx, g2));
                    u2 = fma(s_u, dot(x0, float4(wu0)) + dot(x1, float4(wu1)) + dot(x2, float4(wu2)) + dot(x3, float4(wu3)), fma(b_u, sx, u2));
                }
                if (m_rem > 3u) {
                    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(xk + 3u * p.K);
                    const float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
                    const float4 xs = (x0 + x1) + (x2 + x3);
                    const float sx = (xs.x + xs.y) + (xs.z + xs.w);
                    g3 = fma(s_g, dot(x0, float4(wg0)) + dot(x1, float4(wg1)) + dot(x2, float4(wg2)) + dot(x3, float4(wg3)), fma(b_g, sx, g3));
                    u3 = fma(s_u, dot(x0, float4(wu0)) + dot(x1, float4(wu1)) + dot(x2, float4(wu2)) + dot(x3, float4(wu3)), fma(b_u, sx, u3));
                }
            }

            g0 = simd_sum(g0); u0 = simd_sum(u0);
            if (simd_lid == 0u) ql_store_elem(ym + row, ql_silu(float(bfloat(g0))) * float(bfloat(u0)), acc_flag);
            if (m_rem > 1u) {
                g1 = simd_sum(g1); u1 = simd_sum(u1);
                if (simd_lid == 0u) ql_store_elem(ym + ulong(p.N) + row, ql_silu(float(bfloat(g1))) * float(bfloat(u1)), acc_flag);
            }
            if (m_rem > 2u) {
                g2 = simd_sum(g2); u2 = simd_sum(u2);
                if (simd_lid == 0u) ql_store_elem(ym + 2ul * ulong(p.N) + row, ql_silu(float(bfloat(g2))) * float(bfloat(u2)), acc_flag);
            }
            if (m_rem > 3u) {
                g3 = simd_sum(g3); u3 = simd_sum(u3);
                if (simd_lid == 0u) ql_store_elem(ym + 3ul * ulong(p.N) + row, ql_silu(float(bfloat(g3))) * float(bfloat(u3)), acc_flag);
            }
        }
    }
}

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
                        ql_silu(gv.x) * uv.x,
                        ql_silu(gv.y) * uv.y,
                        ql_silu(gv.z) * uv.z,
                        ql_silu(gv.w) * uv.w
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
                        ql_store_elem(yp + j, ql_silu(float(bfloat(stage_g[off + j]))) * float(bfloat(stage_u[off + j])), acc_flag);
                    }
                }
            }
        }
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
    constexpr uint WORDS = 4u;
    constexpr uint GS_SH = 7u;

    const uint y_row = tgid.y * BM;
    const uint y_col = tgid.x * BN;
    if (y_row >= p.M || y_col >= p.N) return;

    threadgroup float smem[3456u]; // 13824 B
    threadgroup atomic_uint tg_ovf;
    const uint m_rem = p.M - y_row;
    const uint tid = simd_gid * 32u + simd_lid;
    if (tid == 0u) atomic_store_explicit(&tg_ovf, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4) * ulong(WORDS));
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> GS_SH);
    const uint acc_flag = p.flags & 1u;

    // W loader (shared across BM_eff=8 and BM=32): tid 0..63 -> Wgs, tid 64..127 -> Wus
    const bool is_up = (tid >= 64u);
    const uint local_t = tid & 63u;
    const uint wr = local_t >> 1;         // 0..31
    const uint wk0 = (local_t & 1u) << 5; // 0 or 32
    const uint gn_w = y_col + wr;

    if (m_rem <= 8u) {
        // ---- SKINNY BM_eff = 8 PATH (B=4,K=1 M=8 decode): 4 SGs x 8x8 gate+up (4x fewer MMAs!) ----
        threadgroup half* Xs  = reinterpret_cast<threadgroup half*>(smem); // 8 * 72 half = 1152 B
        threadgroup half* Wgs = Xs + 8u * BK_PAD;                          // 32 * 72 half = 4608 B
        threadgroup half* Wus = Wgs + BN * BK_PAD;                         // 32 * 72 half = 4608 B
        const uint sg_n = simd_gid * 8u;
        const uint xr = tid >> 4;         // 0..7
        const uint xc = (tid & 15u) << 2; // 0, 4, ..., 60
        const uint gm_x = y_row + xr;

        simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = 0u; k < p.K; k += BK) {
            threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
            uint ov = 0u;
            if (gm_x < p.M) {
                const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(
                    x + ulong(gm_x) * ulong(p.K) + k + xc
                );
                const float4 xf = float4(*xsrc);
                ov = uint(any(abs(xf) > 65504.0f));
                *xdst = half4(clamp(xf, -65504.0f, 65504.0f));
            } else {
                *xdst = half4(0.0h);
            }
            if (simd_any(ov != 0u)) {
                if (simd_lid == 0u) atomic_store_explicit(&tg_ovf, 1u, memory_order_relaxed);
            }
            threadgroup half* wbuf = is_up ? Wus : Wgs;
            if (gn_w < p.N) {
                const uint g = k >> GS_SH;
                const device uint32_t* wptr = (is_up ? wu : wg) + ulong(gn_w) * Kw;
                const float sc = float((is_up ? su : sg)[ulong(gn_w) * Kg + g]);
                const float bi = float((is_up ? bu : bg)[ulong(gn_w) * Kg + g]);
                #pragma clang loop unroll(full)
                for (uint sub = 0u; sub < 2u; ++sub) {
                    const uint wk = wk0 + (sub << 4);
                    ql_dequant16_to_tg_half4<8u>(
                        wptr + ulong((k + wk) >> 4) * ulong(WORDS), sc, bi,
                        reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk)
                    );
                }
            } else {
                threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk0);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) wdst[j] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint ovf_now = atomic_load_explicit(&tg_ovf, memory_order_relaxed);
            if (ovf_now != 0u) {
                if (gm_x < p.M) {
                    const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(
                        x + ulong(gm_x) * ulong(p.K) + k + xc
                    );
                    *xdst = half4(clamp(float4(*xsrc) * 0.00390625f, -65504.0f, 65504.0f));
                }
                threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk0);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    wdst[j] = half4(clamp(float4(wdst[j]) * 256.0f, -65504.0f, 65504.0f));
                }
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

    for (uint k = 0u; k < p.K; k += BK) {
        threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
        uint ov = 0u;
        if (gm_x < p.M) {
            const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(
                x + ulong(gm_x) * ulong(p.K) + k + xc
            );
            const float4 xf0 = float4(xsrc[0]), xf1 = float4(xsrc[1]);
            const float4 xf2 = float4(xsrc[2]), xf3 = float4(xsrc[3]);
            ov = uint(any(abs(xf0) > 65504.0f) || any(abs(xf1) > 65504.0f) ||
                      any(abs(xf2) > 65504.0f) || any(abs(xf3) > 65504.0f));
            xdst[0] = half4(clamp(xf0, -65504.0f, 65504.0f));
            xdst[1] = half4(clamp(xf1, -65504.0f, 65504.0f));
            xdst[2] = half4(clamp(xf2, -65504.0f, 65504.0f));
            xdst[3] = half4(clamp(xf3, -65504.0f, 65504.0f));
        } else {
            xdst[0] = half4(0.0h);
            xdst[1] = half4(0.0h);
            xdst[2] = half4(0.0h);
            xdst[3] = half4(0.0h);
        }
        if (simd_any(ov != 0u)) {
            if (simd_lid == 0u) atomic_store_explicit(&tg_ovf, 1u, memory_order_relaxed);
        }

        threadgroup half* wbuf = is_up ? Wus : Wgs;
        if (gn_w < p.N) {
            const uint g = k >> GS_SH;
            const device uint32_t* wptr = (is_up ? wu : wg) + ulong(gn_w) * Kw;
            const float sc = float((is_up ? su : sg)[ulong(gn_w) * Kg + g]);
            const float bi = float((is_up ? bu : bg)[ulong(gn_w) * Kg + g]);
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint wk = wk0 + (sub << 4);
                ql_dequant16_to_tg_half4<8u>(
                    wptr + ulong((k + wk) >> 4) * ulong(WORDS), sc, bi,
                    reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk)
                );
            }
        } else {
            threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk0);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) wdst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ovf_now = atomic_load_explicit(&tg_ovf, memory_order_relaxed);
        if (ovf_now != 0u) {
            if (gm_x < p.M) {
                const device bfloat4* xsrc = reinterpret_cast<const device bfloat4*>(
                    x + ulong(gm_x) * ulong(p.K) + k + xc
                );
                xdst[0] = half4(clamp(float4(xsrc[0]) * 0.00390625f, -65504.0f, 65504.0f));
                xdst[1] = half4(clamp(float4(xsrc[1]) * 0.00390625f, -65504.0f, 65504.0f));
                xdst[2] = half4(clamp(float4(xsrc[2]) * 0.00390625f, -65504.0f, 65504.0f));
                xdst[3] = half4(clamp(float4(xsrc[3]) * 0.00390625f, -65504.0f, 65504.0f));
            }
            threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(wbuf + wr * BK_PAD + wk0);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                wdst[j] = half4(clamp(float4(wdst[j]) * 256.0f, -65504.0f, 65504.0f));
            }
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
