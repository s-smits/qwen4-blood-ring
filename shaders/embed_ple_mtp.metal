// Standalone Metal 3.1 glue kernels for Qwen4-35B-A3B-oQ4e-mtp (zero MLX dependency):
//   1. qwen4_embed_q8_g64_tile4      - Q8 affine g64 embedding lookup (+ optional 4x stream tiling)
//   2. qwen4_rmsnorm_bf16            - General grouped/ungrouped BF16 RMSNorm (0=1+w, 1=w)
//   3. qwen4_ple_gate_and_gv         - Fused PLE norm_query + norm_key + gate + gv + norm_conv
//   4. qwen4_ple_depthwise_conv1d    - Dilated depthwise conv1d + silu + residual + cache update
//   5. qwen4_mtp_fuse_add            - Broadcast-add proj_e [N,D] + proj_h [N,4,D] -> h_mtp [N,4*D]
//   6. qwen4_gather_rows_bf16        - Gather row subsets from [T,D] BF16 (direct or batched offset)
//      qwen4_scatter_rows_bf16       - Scatter row subsets into [T,D] BF16 (direct or batched offset)
//   7. qwen4_argmax_bf16_248k_stage1 - Two-stage GPU argmax over [B,V] BF16 logits (stage 1)
//      qwen4_argmax_bf16_248k_stage2 - Two-stage GPU argmax over [B,V] BF16 logits (stage 2)
//      qwen4_argmax_bf16_248k        - Single-stage GPU argmax convenience kernel over [B,V] BF16
//   8. qwen4_bf16_add_inplace        - Elementwise dst[i] += src[i]
//      qwen4_bf16_scale_add          - Elementwise out[i] = alpha*a[i] + beta*b[i]
//      qwen4_bf16_copy_strided       - General 3D strided BF16 slice copy
//
// Apple7 (7-core M1 Air, 60.9 GB/s DRAM) decode optimizations (B=1,2,4; L=1..4):
//   - Coalesced ushort2/ushort4/uint4 vector loads & stores (eliminates scalar BF16 I/O)
//   - Single-pass compact register-cached RMSNorm up to group_dim=8192 (no pass-2 DRAM re-read)
//   - Software-pipelined PLE gate+gv overlapping next-stage DRAM loads with TG barriers
//   - Single-pass fused cache-shift PLE depthwise conv1d with 4-channel coalesced vector I/O
//   - Branchless 27-bit packed simd_max 248k argmax (fast-math-safe NaN & -0.0 tie-break exact)
//   - Single-simdgroup zero-barrier fast paths whenever work fits in <= 32 lanes
//
// All file-local helpers are `static inline` prefixed with `epm_`, and all parameter structs
// are prefixed with `Epm` so this file compiles standalone or concatenated with `common.h` and
// sibling `.metal` shaders into a single MSL 3.1 compilation unit.

#include "common.h"
#include <metal_stdlib>
using namespace metal;

// Transpose between Metal BF16 [T,C] and the ANE's FP16 [chunks,C,256].
// A final short block is padded on entry and clipped on return.
kernel void qwen4_ane_layout(
    const device ushort *src [[buffer(0)]], device ushort *dst [[buffer(1)]],
    constant uint4 &p [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
    uint2 l [[thread_position_in_threadgroup]])
{
    threadgroup ushort tile[16][17];
    const uint t = g.y * 16;
    const uint c = g.x * 16;
    const uint base = ((t >> 8) * p.y + c) * 256 + (t & 255);
    if (p.z == 0) {
        const float v = t + l.y < p.x ? as_type<float>(uint(src[(t + l.y) * p.y + c + l.x]) << 16) : 0.0f;
        tile[l.y][l.x] = as_type<ushort>(half(v));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dst[base + l.y * 256 + l.x] = tile[l.x][l.y];
    } else {
        const float v = float(as_type<half>(src[base + l.y * 256 + l.x]));
        const uint bits = as_type<uint>(v);
        tile[l.y][l.x] = ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + l.y < p.x) dst[(t + l.y) * p.y + c + l.x] = tile[l.x][l.y];
    }
}

// ============================================================================
// Internal helpers (epm_*)
// ============================================================================

static inline float epm_bf16_bits_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

static inline float4 epm_ushort4_to_f32(ushort4 h) {
    return float4(
        as_type<float>(uint(h.x) << 16u), as_type<float>(uint(h.y) << 16u),
        as_type<float>(uint(h.z) << 16u), as_type<float>(uint(h.w) << 16u)
    );
}

static inline void epm_uint4_to_f32x2(uint4 raw, thread float4& lo, thread float4& hi) {
    lo = epm_ushort4_to_f32(as_type<ushort4>(raw.xy));
    hi = epm_ushort4_to_f32(as_type<ushort4>(raw.zw));
}

static inline float4 epm_ld_bf16_4(const device bfloat* p) {
    return epm_ushort4_to_f32(*reinterpret_cast<const device ushort4*>(p));
}

static inline void epm_ld_bf16_8(const device bfloat* p, thread float4& lo, thread float4& hi) {
    epm_uint4_to_f32x2(*reinterpret_cast<const device uint4*>(p), lo, hi);
}

static inline bfloat4 epm_f32_to_bf16_4(float4 v) {
    return bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
}

static inline uint4 epm_pack_bf16_8(float4 lo, float4 hi) {
    return uint4(as_type<uint2>(epm_f32_to_bf16_4(lo)), as_type<uint2>(epm_f32_to_bf16_4(hi)));
}

static inline void epm_st_bf16_4(device bfloat* p, float4 v) {
    *reinterpret_cast<device bfloat4*>(p) = epm_f32_to_bf16_4(v);
}

static inline void epm_st_bf16_8(device bfloat* p, float4 lo, float4 hi) {
    *reinterpret_cast<device uint4*>(p) = epm_pack_bf16_8(lo, hi);
}

static inline float epm_round_bf16(float x) {
    return as_type<float>(uint(as_type<ushort>(bfloat(x))) << 16u);
}

static inline float4 epm_round_bf16_4(float4 v) {
    return epm_ushort4_to_f32(as_type<ushort4>(epm_f32_to_bf16_4(v)));
}

static inline float epm_sigmoid(float x) {
    const float e = metal::precise::exp(-metal::fabs(x));
    return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

static inline float epm_silu(float x) {
    return x * epm_sigmoid(x);
}

static inline float epm_ple_gate_sig(float tot_dot, uint H) {
    const float raw_gate = tot_dot / metal::precise::sqrt(float(H));
    const float sgn = (raw_gate > 0.0f) ? 1.0f : ((raw_gate < 0.0f) ? -1.0f : 0.0f);
    return epm_sigmoid(sgn * metal::precise::sqrt(metal::max(metal::fabs(raw_gate), 1e-6f)));
}

static inline float epm_rmsnorm_scale(bfloat w, uint ones_centered) {
    const float wf = float(w);
    return (ones_centered != 0u) ? wf : (1.0f + wf);
}

static inline float4 epm_rmsnorm_scale_4(float4 wf, uint ones_centered) {
    return (ones_centered != 0u) ? wf : (1.0f + wf);
}

static inline float epm_ss4(float4 v) {
    return fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w)));
}

static inline float epm_dot4(float4 a, float4 b) {
    return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, a.w * b.w)));
}

static inline float epm_tg_sum(
    float val, threadgroup float* part, uint lane, uint sg, uint num_sg, uint tg_size
) {
    val = simd_sum(val);
    if (num_sg <= 1u) return val;
    if (lane == 0u) part[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_size & 31u) == 0u) return simd_sum((lane < num_sg) ? part[lane] : 0.0f);
    float tot = 0.0f;
    for (uint i = 0u; i < num_sg; ++i) tot += part[i];
    return tot;
}

static inline float2 epm_tg_sum2(
    float v0, float v1, threadgroup float* part0, threadgroup float* part1,
    uint lane, uint sg, uint num_sg, uint tg_size
) {
    v0 = simd_sum(v0);
    v1 = simd_sum(v1);
    if (num_sg <= 1u) return float2(v0, v1);
    if (lane == 0u) { part0[sg] = v0; part1[sg] = v1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_size & 31u) == 0u) {
        return float2(
            simd_sum((lane < num_sg) ? part0[lane] : 0.0f),
            simd_sum((lane < num_sg) ? part1[lane] : 0.0f)
        );
    }
    float t0 = 0.0f, t1 = 0.0f;
    for (uint i = 0u; i < num_sg; ++i) { t0 += part0[i]; t1 += part1[i]; }
    return float2(t0, t1);
}

// Fast-math-safe NaN / -Inf / qNaN & order-preserving BF16 integer-key argmax helpers.
static inline bool  epm_isnan(float v) { return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u; }
static inline float epm_neg_inf()      { return as_type<float>(0xFF800000u); }
static inline float epm_qnan()         { return as_type<float>(0x7FC00000u); }

static inline bool epm_argmax_better(float va, int ia, float vb, int ib) {
    if (ia < 0 || epm_isnan(va)) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
}

static inline void epm_simd_argmax(thread float& val, thread int& idx) {
    #pragma unroll
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        const float ov = simd_shuffle_down(val, offset);
        const int   oi = simd_shuffle_down(idx, offset);
        if (epm_argmax_better(ov, oi, val, idx)) { val = ov; idx = oi; }
    }
}

// Order-preserving bijection from IEEE-754 BF16 bits to uint16:
//   NaN -> 0x0000; -Inf -> 0x0080; -0.0 & +0.0 -> 0x8000 (exact tie); +Inf -> 0xFF80.
static inline ushort4 epm_bf16_ord4(ushort4 h) {
    const ushort4 mag = h & ushort4(0x7FFFu);
    const ushort4 ord = select(h | ushort4(0x8000u), ushort4(0u) - h, as_type<short4>(h) < short4(0));
    return select(ord, ushort4(0u), mag > ushort4(0x7F80u));
}

static inline ushort epm_bf16_ord1(ushort h) {
    const ushort mag = h & 0x7FFFu;
    if (mag > 0x7F80u) return 0u;
    return (short(h) < 0) ? ushort(0u - h) : ushort(h | 0x8000u);
}

// Reconstruct exact FP32 logit from ord in 2 ALU ops (reads DRAM only on the rare +/-0.0 tie).
static inline float epm_ord_to_f32(uint ord, const device bfloat* row, int idx) {
    if (ord == 0x8000u) return epm_bf16_bits_f32(reinterpret_cast<const device ushort*>(row)[idx]);
    const ushort h = (ord > 0x8000u) ? ushort(ord & 0x7FFFu) : ushort(0u - ord);
    return epm_bf16_bits_f32(h);
}

static inline bool epm_ord_better(uint oa, int ia, uint ob, int ib) {
    return (oa > ob) || (oa == ob && oa != 0u && ia < ib);
}

static inline void epm_simd_argmax_ord(thread uint& ord, thread int& idx) {
    #pragma unroll
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        const uint oo = simd_shuffle_down(ord, offset);
        const int  oi = simd_shuffle_down(idx, offset);
        if (epm_ord_better(oo, oi, ord, idx)) { ord = oo; idx = oi; }
    }
}

static inline void epm_update_oct_ord(
    ushort4 o0, ushort4 o1, int base, thread uint& best_ord, thread int& best_i
) {
    if (uint(o0.x) > best_ord) { best_ord = uint(o0.x); best_i = base + 0; }
    if (uint(o0.y) > best_ord) { best_ord = uint(o0.y); best_i = base + 1; }
    if (uint(o0.z) > best_ord) { best_ord = uint(o0.z); best_i = base + 2; }
    if (uint(o0.w) > best_ord) { best_ord = uint(o0.w); best_i = base + 3; }
    if (uint(o1.x) > best_ord) { best_ord = uint(o1.x); best_i = base + 4; }
    if (uint(o1.y) > best_ord) { best_ord = uint(o1.y); best_i = base + 5; }
    if (uint(o1.z) > best_ord) { best_ord = uint(o1.z); best_i = base + 6; }
    if (uint(o1.w) > best_ord) { best_ord = uint(o1.w); best_i = base + 7; }
}

static inline void epm_update_oct(uint4 raw, int base, thread uint& best_ord, thread int& best_i) {
    const ushort4 o0 = epm_bf16_ord4(as_type<ushort4>(raw.xy));
    const ushort4 o1 = epm_bf16_ord4(as_type<ushort4>(raw.zw));
    const ushort4 m  = max(o0, o1);
    if (uint(max(max(m.x, m.y), max(m.z, m.w))) > best_ord) {
        epm_update_oct_ord(o0, o1, base, best_ord, best_i);
    }
}

static inline void epm_update_quad(ushort4 h, int base, thread uint& best_ord, thread int& best_i) {
    const ushort4 o = epm_bf16_ord4(h);
    if (uint(max(max(o.x, o.y), max(o.z, o.w))) > best_ord) {
        if (uint(o.x) > best_ord) { best_ord = uint(o.x); best_i = base + 0; }
        if (uint(o.y) > best_ord) { best_ord = uint(o.y); best_i = base + 1; }
        if (uint(o.z) > best_ord) { best_ord = uint(o.z); best_i = base + 2; }
        if (uint(o.w) > best_ord) { best_ord = uint(o.w); best_i = base + 3; }
    }
}

// ============================================================================
// Parameter structs (@repr(C) compatible, 4-byte aligned fields only)
// ============================================================================

struct alignas(16) EpmEmbedParams {
    uint32_t n_tokens, vocab_size, hidden_size, group_size, tile4, _pad0, _pad1, _pad2;
};
static_assert(sizeof(EpmEmbedParams) == 32u, "EpmEmbedParams must be 32 bytes");

struct alignas(16) EpmRmsNormParams {
    uint32_t n_rows, dim, groups, ones_centered;
    float    eps;
    uint32_t _pad0, _pad1, _pad2;
};
static_assert(sizeof(EpmRmsNormParams) == 32u, "EpmRmsNormParams must be 32 bytes");

struct alignas(16) EpmPleGateParams {
    uint32_t n_tokens, hidden_size, hc_count, ones_centered;
    float    eps;
    uint32_t _pad0, _pad1, _pad2;
};
static_assert(sizeof(EpmPleGateParams) == 32u, "EpmPleGateParams must be 32 bytes");

struct alignas(16) EpmPleConvParams {
    uint32_t batch, seq_len, channels, kernel_size, dilation, has_cache, update_cache, mode;
};
static_assert(sizeof(EpmPleConvParams) == 32u, "EpmPleConvParams must be 32 bytes");

struct alignas(16) EpmMtpFuseParams {
    uint32_t n_tokens, hidden_size, hc_count, _pad0;
};
static_assert(sizeof(EpmMtpFuseParams) == 16u, "EpmMtpFuseParams must be 16 bytes");

struct alignas(16) EpmRowIndexParams {
    uint32_t num_indices, total_rows, dim, batch_stride;
};
static_assert(sizeof(EpmRowIndexParams) == 16u, "EpmRowIndexParams must be 16 bytes");

struct alignas(16) EpmArgmaxParams {
    uint32_t batch, vocab_size, num_blocks, write_vals;
};
static_assert(sizeof(EpmArgmaxParams) == 16u, "EpmArgmaxParams must be 16 bytes");

struct alignas(16) EpmAddParams {
    uint32_t count, _pad0, _pad1, _pad2;
};
static_assert(sizeof(EpmAddParams) == 16u, "EpmAddParams must be 16 bytes");

struct alignas(16) EpmScaleAddParams {
    uint32_t count;
    float    alpha, beta;
    uint32_t _pad0;
};
static_assert(sizeof(EpmScaleAddParams) == 16u, "EpmScaleAddParams must be 16 bytes");

struct alignas(16) EpmCopyStridedParams {
    uint32_t n0, n1, n2;
    uint32_t src_offset, src_s0, src_s1, src_s2;
    uint32_t dst_offset, dst_s0, dst_s1, dst_s2, _pad0;
};
static_assert(sizeof(EpmCopyStridedParams) == 48u, "EpmCopyStridedParams must be 48 bytes");

// ============================================================================
// 1. qwen4_embed_q8_g64_tile4
//    Grid: threads = (hidden_size / 4, n_tokens, 1), TG = (min(256, D/4), 1, 1)
// ============================================================================

kernel void qwen4_embed_q8_g64_tile4(
    const device int32_t*  tokens   [[buffer(0)]],
    const device uint32_t* weight   [[buffer(1)]],
    const device bfloat*   scales   [[buffer(2)]],
    const device bfloat*   biases   [[buffer(3)]],
    device bfloat*         out      [[buffer(4)]],
    constant EpmEmbedParams& p      [[buffer(5)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    const uint col4 = gid.x;
    const uint n    = gid.y;
    const uint D    = p.hidden_size;
    const uint row_u32 = D >> 2u;
    if (n >= p.n_tokens || col4 >= row_u32) return;

    const int32_t tok = tokens[n];
    bfloat4 out_v = bfloat4(bfloat(0.0f));

    if (tok >= 0 && uint(tok) < p.vocab_size) {
        const size_t t = size_t(tok);
        const uint32_t packed = weight[t * size_t(row_u32) + size_t(col4)];
        const bool gs64 = (p.group_size == 64u);
        const uint gpr = gs64 ? (D >> 6u) : (D / p.group_size);
        const uint g   = gs64 ? (col4 >> 4u) : ((col4 << 2u) / p.group_size);
        const size_t sb_idx = t * size_t(gpr) + size_t(g);
        const float sc = epm_bf16_bits_f32(reinterpret_cast<const device ushort*>(scales)[sb_idx]);
        const float bi = epm_bf16_bits_f32(reinterpret_cast<const device ushort*>(biases)[sb_idx]);
        out_v = epm_f32_to_bf16_4(fma(float4(as_type<uchar4>(packed)), sc, bi));
    }

    if (p.tile4 == 0u) {
        reinterpret_cast<device bfloat4*>(out + size_t(n) * size_t(D))[col4] = out_v;
    } else {
        const size_t base = size_t(n) * 4ul * size_t(D);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            reinterpret_cast<device bfloat4*>(out + base + size_t(s) * size_t(D))[col4] = out_v;
        }
    }
}

// ============================================================================
// 2. qwen4_rmsnorm_bf16
//    Grid: threadgroups = (groups, n_rows, 1), TG = (tg_size, 1, 1)
//          Safe in-place (out == x) for all D including D = 8192, groups = 1.
// ============================================================================

kernel void qwen4_rmsnorm_bf16(
    const device bfloat*      x      [[buffer(0)]],
    const device bfloat*      weight [[buffer(1)]],
    device bfloat*            out    [[buffer(2)]],
    constant EpmRmsNormParams& p     [[buffer(3)]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  num_sg                     [[simdgroups_per_threadgroup]],
    uint2 tg_dim                     [[threads_per_threadgroup]]
) {
    const uint g   = tg_pos.x;
    const uint row = tg_pos.y;
    if (row >= p.n_rows || g >= p.groups) return;

    const uint tg_size   = tg_dim.x;
    const uint group_dim = (p.groups == 1u) ? p.dim : (p.dim / p.groups);
    const size_t w_base  = size_t(g) * size_t(group_dim);
    const size_t x_base  = size_t(row) * size_t(p.dim) + w_base;

    const device bfloat* xp = x + x_base;
    const device bfloat* wp = weight + w_base;
    device bfloat*       op = out + x_base;
    threadgroup float part[32];

    if ((group_dim & 7u) == 0u) {
        const uint n_octs = group_dim >> 3u;
        const device uint4* x8 = reinterpret_cast<const device uint4*>(xp);
        // Safe for 8-byte (8 mod 16) mmap safetensors offsets: load weights as two uint2s.
        const device uint2* w4 = reinterpret_cast<const device uint2*>(wp);
        device uint4*       o8 = reinterpret_cast<device uint4*>(op);

        if (n_octs <= 32u && tg_size >= 32u) {
            if (sg != 0u) return;
            float4 x0 = 0.0f, x1 = 0.0f;
            float ss = 0.0f;
            if (lane < n_octs) {
                epm_uint4_to_f32x2(x8[lane], x0, x1);
                ss = epm_ss4(x0) + epm_ss4(x1);
            }
            const float inv = metal::precise::rsqrt(simd_sum(ss) / float(group_dim) + p.eps);
            if (lane < n_octs) {
                float4 w0, w1;
                const uint4 w_raw = uint4(w4[lane * 2u], w4[lane * 2u + 1u]);
                epm_uint4_to_f32x2(w_raw, w0, w1);
                o8[lane] = epm_pack_bf16_8(
                    (x0 * inv) * epm_rmsnorm_scale_4(w0, p.ones_centered),
                    (x1 * inv) * epm_rmsnorm_scale_4(w1, p.ones_centered)
                );
            }
            return;
        }

        if (n_octs == tg_size) {
            float4 x0, x1, w0, w1;
            epm_uint4_to_f32x2(x8[tid], x0, x1);
            const uint4 w_raw = uint4(w4[tid * 2u], w4[tid * 2u + 1u]);
            const float tot = epm_tg_sum(epm_ss4(x0) + epm_ss4(x1), part, lane, sg, num_sg, tg_size);
            const float inv = metal::precise::rsqrt(tot / float(group_dim) + p.eps);
            epm_uint4_to_f32x2(w_raw, w0, w1);
            o8[tid] = epm_pack_bf16_8(
                (x0 * inv) * epm_rmsnorm_scale_4(w0, p.ones_centered),
                (x1 * inv) * epm_rmsnorm_scale_4(w1, p.ones_centered)
            );
            return;
        }

        if (n_octs <= tg_size * 4u) {
            uint4 x_raw[4];
            float4 ss4 = 0.0f;
            uint cnt = 0u;
            for (uint q = tid; q < n_octs; q += tg_size) {
                const uint4 raw = x8[q];
                x_raw[cnt++] = raw;
                float4 lo, hi;
                epm_uint4_to_f32x2(raw, lo, hi);
                ss4 = fma(lo, lo, ss4);
                ss4 = fma(hi, hi, ss4);
            }
            const float tot = epm_tg_sum((ss4.x + ss4.y) + (ss4.z + ss4.w), part, lane, sg, num_sg, tg_size);
            const float inv = metal::precise::rsqrt(tot / float(group_dim) + p.eps);
            uint idx = 0u;
            for (uint q = tid; q < n_octs; q += tg_size) {
                float4 x0, x1, w0, w1;
                epm_uint4_to_f32x2(x_raw[idx++], x0, x1);
                epm_uint4_to_f32x2(uint4(w4[q * 2u], w4[q * 2u + 1u]), w0, w1);
                o8[q] = epm_pack_bf16_8(
                    (x0 * inv) * epm_rmsnorm_scale_4(w0, p.ones_centered),
                    (x1 * inv) * epm_rmsnorm_scale_4(w1, p.ones_centered)
                );
            }
            return;
        }

        float4 ss4 = 0.0f;
        for (uint q = tid; q < n_octs; q += tg_size) {
            float4 lo, hi;
            epm_uint4_to_f32x2(x8[q], lo, hi);
            ss4 = fma(lo, lo, ss4);
            ss4 = fma(hi, hi, ss4);
        }
        const float tot = epm_tg_sum((ss4.x + ss4.y) + (ss4.z + ss4.w), part, lane, sg, num_sg, tg_size);
        const float inv = metal::precise::rsqrt(tot / float(group_dim) + p.eps);
        for (uint q = tid; q < n_octs; q += tg_size) {
            float4 x0, x1, w0, w1;
            epm_uint4_to_f32x2(x8[q], x0, x1);
            epm_uint4_to_f32x2(uint4(w4[q * 2u], w4[q * 2u + 1u]), w0, w1);
            o8[q] = epm_pack_bf16_8(
                (x0 * inv) * epm_rmsnorm_scale_4(w0, p.ones_centered),
                (x1 * inv) * epm_rmsnorm_scale_4(w1, p.ones_centered)
            );
        }
        return;
    }

    float ss = 0.0f;
    for (uint k = tid; k < group_dim; k += tg_size) {
        const float xf = float(xp[k]);
        ss = fma(xf, xf, ss);
    }
    const float inv = metal::precise::rsqrt(epm_tg_sum(ss, part, lane, sg, num_sg, tg_size) / float(group_dim) + p.eps);
    for (uint k = tid; k < group_dim; k += tg_size) {
        op[k] = bfloat((float(xp[k]) * inv) * epm_rmsnorm_scale(wp[k], p.ones_centered));
    }
}

// ============================================================================
// 3. qwen4_ple_gate_and_gv
//    Fused norm_query + norm_key + gate + gv + norm_conv.
//    Grid: threadgroups = (hc_count, n_tokens, 1), TG = (256, 1, 1)
// ============================================================================

kernel void qwen4_ple_gate_and_gv(
    const device bfloat*     h            [[buffer(0)]],
    const device bfloat*     key_raw      [[buffer(1)]],
    const device bfloat*     values       [[buffer(2)]],
    const device bfloat*     norm_query_w [[buffer(3)]],
    const device bfloat*     norm_key_w   [[buffer(4)]],
    const device bfloat*     norm_conv_w  [[buffer(5)]],
    device bfloat*           gv_out       [[buffer(6)]],
    device bfloat*           normed_out   [[buffer(7)]],
    constant EpmPleGateParams& p          [[buffer(8)]],
    uint2 tg_pos                          [[threadgroup_position_in_grid]],
    uint  tid                             [[thread_index_in_threadgroup]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sg                              [[simdgroup_index_in_threadgroup]],
    uint  num_sg                          [[simdgroups_per_threadgroup]],
    uint2 tg_dim                          [[threads_per_threadgroup]]
) {
    const uint s = tg_pos.x;
    const uint n = tg_pos.y;
    if (n >= p.n_tokens || s >= p.hc_count) return;

    const uint H       = p.hidden_size;
    const uint tg_size = tg_dim.x;
    const size_t w_off = size_t(s) * size_t(H);
    const size_t s_off = (size_t(n) * size_t(p.hc_count) + size_t(s)) * size_t(H);
    const size_t v_off = size_t(n) * size_t(H);

    const device bfloat* hp   = h + s_off;
    const device bfloat* krp  = key_raw + s_off;
    const device bfloat* vp   = values + v_off;
    const device bfloat* nqw  = norm_query_w + w_off;
    const device bfloat* nkw  = norm_key_w + w_off;
    const device bfloat* ncw  = norm_conv_w + w_off;
    device bfloat*       gvp  = gv_out + s_off;
    device bfloat*       nrmp = normed_out + s_off;

    threadgroup float part_q[32], part_k[32], part_dot[32], part_gv[32];
    const float inv_h = 1.0f / float(H);

    if ((H & 7u) == 0u) {
        const uint n_octs = H >> 3u;
        const device uint4* h8   = reinterpret_cast<const device uint4*>(hp);
        const device uint4* kr8  = reinterpret_cast<const device uint4*>(krp);
        const device uint4* v8   = reinterpret_cast<const device uint4*>(vp);
        // Safe for 8-byte (8 mod 16) mmap safetensors offsets: load weights as two uint2s.
        const device uint2* nqw4 = reinterpret_cast<const device uint2*>(nqw);
        const device uint2* nkw4 = reinterpret_cast<const device uint2*>(nkw);
        const device uint2* ncw4 = reinterpret_cast<const device uint2*>(ncw);
        device uint4*       gv8  = reinterpret_cast<device uint4*>(gvp);
        device uint4*       nrm8 = reinterpret_cast<device uint4*>(nrmp);

        if (n_octs == tg_size) {
            float4 h0, h1, k0, k1, sq0, sq1, sk0, sk1, v0, v1, sc0, sc1;
            epm_uint4_to_f32x2(h8[tid], h0, h1);
            epm_uint4_to_f32x2(kr8[tid], k0, k1);
            const uint4 nqw_raw = uint4(nqw4[tid * 2u], nqw4[tid * 2u + 1u]);
            const uint4 nkw_raw = uint4(nkw4[tid * 2u], nkw4[tid * 2u + 1u]);

            const float2 tot_qk = epm_tg_sum2(
                epm_ss4(h0) + epm_ss4(h1), epm_ss4(k0) + epm_ss4(k1),
                part_q, part_k, lane, sg, num_sg, tg_size
            );
            const float inv_q = metal::precise::rsqrt(tot_qk.x * inv_h + p.eps);
            const float inv_k = metal::precise::rsqrt(tot_qk.y * inv_h + p.eps);

            epm_uint4_to_f32x2(nqw_raw, sq0, sq1);
            epm_uint4_to_f32x2(nkw_raw, sk0, sk1);
            const float dot_kq =
                epm_dot4(epm_round_bf16_4((k0 * inv_k) * epm_rmsnorm_scale_4(sk0, p.ones_centered)),
                         epm_round_bf16_4((h0 * inv_q) * epm_rmsnorm_scale_4(sq0, p.ones_centered))) +
                epm_dot4(epm_round_bf16_4((k1 * inv_k) * epm_rmsnorm_scale_4(sk1, p.ones_centered)),
                         epm_round_bf16_4((h1 * inv_q) * epm_rmsnorm_scale_4(sq1, p.ones_centered)));

            const uint4 v_raw = v8[tid];
            const float sig = epm_ple_gate_sig(epm_tg_sum(dot_kq, part_dot, lane, sg, num_sg, tg_size), H);

            epm_uint4_to_f32x2(v_raw, v0, v1);
            const bfloat4 gv0_bf = epm_f32_to_bf16_4(sig * v0);
            const bfloat4 gv1_bf = epm_f32_to_bf16_4(sig * v1);
            gv8[tid] = uint4(as_type<uint2>(gv0_bf), as_type<uint2>(gv1_bf));
            const float4 gv0 = epm_ushort4_to_f32(as_type<ushort4>(gv0_bf));
            const float4 gv1 = epm_ushort4_to_f32(as_type<ushort4>(gv1_bf));

            const uint4 ncw_raw = uint4(ncw4[tid * 2u], ncw4[tid * 2u + 1u]);
            const float inv_gv = metal::precise::rsqrt(
                epm_tg_sum(epm_ss4(gv0) + epm_ss4(gv1), part_gv, lane, sg, num_sg, tg_size) * inv_h + p.eps
            );

            epm_uint4_to_f32x2(ncw_raw, sc0, sc1);
            nrm8[tid] = epm_pack_bf16_8(
                (gv0 * inv_gv) * epm_rmsnorm_scale_4(sc0, p.ones_centered),
                (gv1 * inv_gv) * epm_rmsnorm_scale_4(sc1, p.ones_centered)
            );
            return;
        }

        if (n_octs <= 32u && tg_size >= 32u) {
            if (sg != 0u) return;
            const bool active = (lane < n_octs);
            float4 h0 = 0.0f, h1 = 0.0f, k0 = 0.0f, k1 = 0.0f;
            float ss_q = 0.0f, ss_k = 0.0f;
            if (active) {
                epm_uint4_to_f32x2(h8[lane], h0, h1);
                epm_uint4_to_f32x2(kr8[lane], k0, k1);
                ss_q = epm_ss4(h0) + epm_ss4(h1);
                ss_k = epm_ss4(k0) + epm_ss4(k1);
            }
            const float inv_q = metal::precise::rsqrt(simd_sum(ss_q) * inv_h + p.eps);
            const float inv_k = metal::precise::rsqrt(simd_sum(ss_k) * inv_h + p.eps);

            float dot_kq = 0.0f;
            if (active) {
                float4 sq0, sq1, sk0, sk1;
                epm_uint4_to_f32x2(uint4(nqw4[lane * 2u], nqw4[lane * 2u + 1u]), sq0, sq1);
                epm_uint4_to_f32x2(uint4(nkw4[lane * 2u], nkw4[lane * 2u + 1u]), sk0, sk1);
                dot_kq = epm_dot4(epm_round_bf16_4((k0 * inv_k) * epm_rmsnorm_scale_4(sk0, p.ones_centered)),
                                  epm_round_bf16_4((h0 * inv_q) * epm_rmsnorm_scale_4(sq0, p.ones_centered)))
                       + epm_dot4(epm_round_bf16_4((k1 * inv_k) * epm_rmsnorm_scale_4(sk1, p.ones_centered)),
                                  epm_round_bf16_4((h1 * inv_q) * epm_rmsnorm_scale_4(sq1, p.ones_centered)));
            }
            const float sig = epm_ple_gate_sig(simd_sum(dot_kq), H);

            float4 gv0 = 0.0f, gv1 = 0.0f;
            float ss_gv = 0.0f;
            if (active) {
                float4 v0, v1;
                epm_uint4_to_f32x2(v8[lane], v0, v1);
                const bfloat4 gv0_bf = epm_f32_to_bf16_4(sig * v0);
                const bfloat4 gv1_bf = epm_f32_to_bf16_4(sig * v1);
                gv8[lane] = uint4(as_type<uint2>(gv0_bf), as_type<uint2>(gv1_bf));
                gv0 = epm_ushort4_to_f32(as_type<ushort4>(gv0_bf));
                gv1 = epm_ushort4_to_f32(as_type<ushort4>(gv1_bf));
                ss_gv = epm_ss4(gv0) + epm_ss4(gv1);
            }
            const float inv_gv = metal::precise::rsqrt(simd_sum(ss_gv) * inv_h + p.eps);
            if (active) {
                float4 sc0, sc1;
                epm_uint4_to_f32x2(uint4(ncw4[lane * 2u], ncw4[lane * 2u + 1u]), sc0, sc1);
                nrm8[lane] = epm_pack_bf16_8(
                    (gv0 * inv_gv) * epm_rmsnorm_scale_4(sc0, p.ones_centered),
                    (gv1 * inv_gv) * epm_rmsnorm_scale_4(sc1, p.ones_centered)
                );
            }
            return;
        }
    }

    float ss_q = 0.0f, ss_k = 0.0f;
    for (uint k = tid; k < H; k += tg_size) {
        const float hf = float(hp[k]), krf = float(krp[k]);
        ss_q = fma(hf, hf, ss_q);
        ss_k = fma(krf, krf, ss_k);
    }
    const float2 tot_qk = epm_tg_sum2(ss_q, ss_k, part_q, part_k, lane, sg, num_sg, tg_size);
    const float inv_q = metal::precise::rsqrt(tot_qk.x * inv_h + p.eps);
    const float inv_k = metal::precise::rsqrt(tot_qk.y * inv_h + p.eps);

    float dot_kq = 0.0f;
    for (uint k = tid; k < H; k += tg_size) {
        const float q_bf = epm_round_bf16((float(hp[k])  * inv_q) * epm_rmsnorm_scale(nqw[k], p.ones_centered));
        const float k_bf = epm_round_bf16((float(krp[k]) * inv_k) * epm_rmsnorm_scale(nkw[k], p.ones_centered));
        dot_kq = fma(k_bf, q_bf, dot_kq);
    }
    const float sig = epm_ple_gate_sig(epm_tg_sum(dot_kq, part_dot, lane, sg, num_sg, tg_size), H);

    float ss_gv = 0.0f;
    for (uint k = tid; k < H; k += tg_size) {
        const bfloat gv_bf = bfloat(sig * float(vp[k]));
        gvp[k] = gv_bf;
        const float gvf = epm_bf16_bits_f32(as_type<ushort>(gv_bf));
        ss_gv = fma(gvf, gvf, ss_gv);
    }
    const float inv_gv = metal::precise::rsqrt(
        epm_tg_sum(ss_gv, part_gv, lane, sg, num_sg, tg_size) * inv_h + p.eps
    );
    for (uint k = tid; k < H; k += tg_size) {
        nrmp[k] = bfloat((float(gvp[k]) * inv_gv) * epm_rmsnorm_scale(ncw[k], p.ones_centered));
    }
}

// ============================================================================
// 4. qwen4_ple_depthwise_conv1d
//    Exact port of omlx_qwen4_depthwise_conv1d (C=8192, K=4, dilation=3, S=9).
//    Grid: threads = (channels, seq_len, batch), TG = (min(256, C), 1, 1)
// ============================================================================

kernel void qwen4_ple_depthwise_conv1d(
    device bfloat*           h              [[buffer(0)]],
    const device bfloat*     gv             [[buffer(1)]],
    const device bfloat*     normed         [[buffer(2)]],
    const device bfloat*     conv_w         [[buffer(3)]],
    const device bfloat*     conv_cache_in  [[buffer(4)]],
    device bfloat*           conv_cache_out [[buffer(5)]],
    constant EpmPleConvParams& p            [[buffer(6)]],
    uint3 gid                               [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    const uint C = p.channels;
    const uint L = p.seq_len;
    const uint K = p.kernel_size;
    const uint DIL = p.dilation;
    const uint S = (K - 1u) * DIL;
    if (c >= C || t >= L || b >= p.batch) return;

    const size_t Cs = size_t(C);
    const size_t cache_b_base = size_t(b) * size_t(S) * Cs + size_t(c);
    const size_t norm_b_base  = size_t(b) * size_t(L) * Cs + size_t(c);
    const device ushort* cin1  = reinterpret_cast<const device ushort*>(conv_cache_in);
    device ushort*       cout1 = reinterpret_cast<device ushort*>(conv_cache_out);
    const device ushort* norm1 = reinterpret_cast<const device ushort*>(normed);

    // Fast path for K == 4: single coalesced ushort4 load of conv_w[c, 0..3] (256 B/warp)
    // and single-pass fused register-staged cache shift for L == 1, DIL == 3 (zero duplicate reads).
    if (K == 4u) {
        const float4 w = epm_ld_bf16_4(conv_w + size_t(c) * 4ul);

        if (L == 1u && DIL == 3u && p.update_cache != 0u) {
            const ushort n0 = norm1[norm_b_base];
            ushort st[9];
            if (p.has_cache != 0u) {
                #pragma unroll
                for (uint j = 0u; j < 9u; ++j) st[j] = cin1[cache_b_base + size_t(j) * Cs];
            } else {
                #pragma unroll
                for (uint j = 0u; j < 9u; ++j) st[j] = 0u;
            }

            float acc = 0.0f;
            acc += epm_bf16_bits_f32(st[0]) * w.x;
            acc += epm_bf16_bits_f32(st[3]) * w.y;
            acc += epm_bf16_bits_f32(st[6]) * w.z;
            acc += epm_bf16_bits_f32(n0)    * w.w;

            const bfloat conv_bf = bfloat(acc);
            if (p.mode == 0u) {
                const float cf = epm_bf16_bits_f32(as_type<ushort>(conv_bf));
                const float ple_f = epm_round_bf16(float(gv[norm_b_base]) + epm_round_bf16(epm_silu(cf)));
                h[norm_b_base] = bfloat(float(h[norm_b_base]) + ple_f);
            } else if (p.mode == 1u) {
                h[norm_b_base] = bfloat(epm_silu(epm_bf16_bits_f32(as_type<ushort>(conv_bf))));
            } else {
                h[norm_b_base] = conv_bf;
            }

            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) cout1[cache_b_base + size_t(j) * Cs] = st[j + 1u];
            cout1[cache_b_base + 8ul * Cs] = n0;
            return;
        }

        const float ws[4] = { w.x, w.y, w.z, w.w };
        float acc = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint src_t = t + i * DIL;
            float x_val = 0.0f;
            if (src_t < S) {
                if (p.has_cache != 0u) x_val = epm_bf16_bits_f32(cin1[cache_b_base + size_t(src_t) * Cs]);
            } else {
                x_val = epm_bf16_bits_f32(norm1[norm_b_base + size_t(src_t - S) * Cs]);
            }
            acc += x_val * ws[i];
        }

        const bfloat conv_bf = bfloat(acc);
        const size_t out_idx = norm_b_base + size_t(t) * Cs;
        if (p.mode == 0u) {
            const float cf = epm_bf16_bits_f32(as_type<ushort>(conv_bf));
            const float ple_f = epm_round_bf16(float(gv[out_idx]) + epm_round_bf16(epm_silu(cf)));
            h[out_idx] = bfloat(float(h[out_idx]) + ple_f);
        } else if (p.mode == 1u) {
            h[out_idx] = bfloat(epm_silu(epm_bf16_bits_f32(as_type<ushort>(conv_bf))));
        } else {
            h[out_idx] = conv_bf;
        }

        if (p.update_cache != 0u && t == 0u && S > 0u) {
            if (S <= 16u) {
                ushort staged[16];
                for (uint j = 0u; j < S; ++j) {
                    const uint src_t = L + j;
                    staged[j] = (src_t < S)
                        ? ((p.has_cache != 0u) ? cin1[cache_b_base + size_t(src_t) * Cs] : 0u)
                        : norm1[norm_b_base + size_t(src_t - S) * Cs];
                }
                for (uint j = 0u; j < S; ++j) cout1[cache_b_base + size_t(j) * Cs] = staged[j];
            } else {
                for (uint j = 0u; j < S; ++j) {
                    const uint src_t = L + j;
                    cout1[cache_b_base + size_t(j) * Cs] = (src_t < S)
                        ? ((p.has_cache != 0u) ? cin1[cache_b_base + size_t(src_t) * Cs] : 0u)
                        : norm1[norm_b_base + size_t(src_t - S) * Cs];
                }
            }
        }
        return;
    }

    const size_t w_base = size_t(c) * size_t(K);
    float acc = 0.0f;
    for (uint i = 0u; i < K; ++i) {
        const uint src_t = t + i * DIL;
        float x_val = 0.0f;
        if (src_t < S) {
            if (p.has_cache != 0u) x_val = epm_bf16_bits_f32(cin1[cache_b_base + size_t(src_t) * Cs]);
        } else {
            x_val = epm_bf16_bits_f32(norm1[norm_b_base + size_t(src_t - S) * Cs]);
        }
        acc += x_val * float(conv_w[w_base + size_t(i)]);
    }

    const bfloat conv_bf = bfloat(acc);
    const size_t out_idx = norm_b_base + size_t(t) * Cs;
    if (p.mode == 0u) {
        const float cf = epm_bf16_bits_f32(as_type<ushort>(conv_bf));
        const float ple_f = epm_round_bf16(float(gv[out_idx]) + epm_round_bf16(epm_silu(cf)));
        h[out_idx] = bfloat(float(h[out_idx]) + ple_f);
    } else if (p.mode == 1u) {
        h[out_idx] = bfloat(epm_silu(epm_bf16_bits_f32(as_type<ushort>(conv_bf))));
    } else {
        h[out_idx] = conv_bf;
    }

    if (p.update_cache != 0u && t == 0u && S > 0u) {
        ushort staged[16];
        const bool stage_inplace = (L == 1u && S <= 16u);
        for (uint j = 0u; j < S; ++j) {
            const uint src_t = L + j;
            const ushort v = (src_t < S)
                ? ((p.has_cache != 0u) ? cin1[cache_b_base + size_t(src_t) * Cs] : 0u)
                : norm1[norm_b_base + size_t(src_t - S) * Cs];
            if (stage_inplace) staged[j] = v;
            else cout1[cache_b_base + size_t(j) * Cs] = v;
        }
        if (stage_inplace) {
            for (uint j = 0u; j < S; ++j) cout1[cache_b_base + size_t(j) * Cs] = staged[j];
        }
    }
}

// ============================================================================
// 5. qwen4_mtp_fuse_add
//    h_mtp[n, s, d] = proj_e[n, d] + proj_h[n, s, d]
//    Grid: threads = (ceil(hidden_size / 4), n_tokens, 1), TG = (min(256, ceil(D/4)), 1, 1)
// ============================================================================

kernel void qwen4_mtp_fuse_add(
    const device bfloat*     proj_e [[buffer(0)]],
    const device bfloat*     proj_h [[buffer(1)]],
    device bfloat*           h_mtp  [[buffer(2)]],
    constant EpmMtpFuseParams& p    [[buffer(3)]],
    uint2 gid                       [[thread_position_in_grid]],
    uint2 lid                       [[thread_position_in_threadgroup]],
    uint2 tg_dim                    [[threads_per_threadgroup]]
) {
    const uint n  = gid.y;
    const uint D  = p.hidden_size;
    const uint HC = p.hc_count;
    if (n >= p.n_tokens) return;

    const uint base_x = gid.x - lid.x;
    // Per-TG 128-bit coalesced overlapped 4-stream path (keeps both TGs active at N=1).
    if ((D & 7u) == 0u && (base_x & 1u) == 0u && (tg_dim.x & 1u) == 0u && HC == 4u) {
        if (lid.x >= (tg_dim.x >> 1u)) return;
        const uint d0 = (base_x + (lid.x << 1u)) << 2u;
        if (d0 >= D) return;

        const size_t e_base = size_t(n) * size_t(D) + size_t(d0);
        const size_t h_base = size_t(n) * 4ul * size_t(D) + size_t(d0);
        const size_t Ds = size_t(D);

        float4 e0, e1, h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b;
        epm_ld_bf16_8(proj_e + e_base, e0, e1);
        epm_ld_bf16_8(proj_h + h_base + 0ul * Ds, h0a, h0b);
        epm_ld_bf16_8(proj_h + h_base + 1ul * Ds, h1a, h1b);
        epm_ld_bf16_8(proj_h + h_base + 2ul * Ds, h2a, h2b);
        epm_ld_bf16_8(proj_h + h_base + 3ul * Ds, h3a, h3b);

        epm_st_bf16_8(h_mtp + h_base + 0ul * Ds, e0 + h0a, e1 + h0b);
        epm_st_bf16_8(h_mtp + h_base + 1ul * Ds, e0 + h1a, e1 + h1b);
        epm_st_bf16_8(h_mtp + h_base + 2ul * Ds, e0 + h2a, e1 + h2b);
        epm_st_bf16_8(h_mtp + h_base + 3ul * Ds, e0 + h3a, e1 + h3b);
        return;
    }

    const uint d0 = gid.x << 2u;
    if (d0 >= D) return;
    const size_t e_base = size_t(n) * size_t(D) + size_t(d0);
    const size_t h_row  = size_t(n) * size_t(HC) * size_t(D) + size_t(d0);
    if ((D & 3u) == 0u) {
        const float4 ev = epm_ld_bf16_4(proj_e + e_base);
        for (uint s = 0u; s < HC; ++s) {
            const size_t off = h_row + size_t(s) * size_t(D);
            epm_st_bf16_4(h_mtp + off, ev + epm_ld_bf16_4(proj_h + off));
        }
    } else {
        const uint rem = metal::min(4u, D - d0);
        float ev[4];
        for (uint k = 0u; k < rem; ++k) ev[k] = float(proj_e[e_base + k]);
        for (uint s = 0u; s < HC; ++s) {
            const size_t off = h_row + size_t(s) * size_t(D);
            for (uint k = 0u; k < rem; ++k) h_mtp[off + k] = bfloat(ev[k] + float(proj_h[off + k]));
        }
    }
}

// ============================================================================
// 6. qwen4_gather_rows_bf16 & qwen4_scatter_rows_bf16
//    Grid: threads = (ceil(dim / 4), num_indices, 1), TG = (min(256, ceil(dim/4)), 1, 1)
// ============================================================================

kernel void qwen4_gather_rows_bf16(
    const device bfloat*      src     [[buffer(0)]],
    const device int32_t*     indices [[buffer(1)]],
    device bfloat*            dst     [[buffer(2)]],
    constant EpmRowIndexParams& p     [[buffer(3)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    const uint d0 = gid.x << 2u;
    const uint m  = gid.y;
    const uint D  = p.dim;
    if (m >= p.num_indices || d0 >= D) return;

    const int32_t raw_idx = indices[m];
    const long src_row = (p.batch_stride > 0u) ? (long(m) * long(p.batch_stride) + long(raw_idx)) : long(raw_idx);
    const bool valid = (raw_idx >= 0 && src_row >= 0 && ulong(src_row) < ulong(p.total_rows));
    const size_t dst_off = size_t(m) * size_t(D) + size_t(d0);

    if ((D & 3u) == 0u) {
        *reinterpret_cast<device ushort4*>(dst + dst_off) = valid
            ? *reinterpret_cast<const device ushort4*>(src + size_t(src_row) * size_t(D) + size_t(d0))
            : ushort4(0u);
        return;
    }
    const uint rem = metal::min(4u, D - d0);
    if (!valid) { for (uint k = 0u; k < rem; ++k) dst[dst_off + k] = bfloat(0.0f); return; }
    const size_t src_off = size_t(src_row) * size_t(D) + size_t(d0);
    for (uint k = 0u; k < rem; ++k) dst[dst_off + k] = src[src_off + k];
}

kernel void qwen4_scatter_rows_bf16(
    const device bfloat*      src     [[buffer(0)]],
    const device int32_t*     indices [[buffer(1)]],
    device bfloat*            dst     [[buffer(2)]],
    constant EpmRowIndexParams& p     [[buffer(3)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    const uint d0 = gid.x << 2u;
    const uint m  = gid.y;
    const uint D  = p.dim;
    if (m >= p.num_indices || d0 >= D) return;

    const int32_t raw_idx = indices[m];
    const long dst_row = (p.batch_stride > 0u) ? (long(m) * long(p.batch_stride) + long(raw_idx)) : long(raw_idx);
    if (raw_idx < 0 || dst_row < 0 || ulong(dst_row) >= ulong(p.total_rows)) return;

    const size_t src_off = size_t(m) * size_t(D) + size_t(d0);
    const size_t dst_off = size_t(dst_row) * size_t(D) + size_t(d0);
    if ((D & 3u) == 0u) {
        *reinterpret_cast<device ushort4*>(dst + dst_off) = *reinterpret_cast<const device ushort4*>(src + src_off);
        return;
    }
    const uint rem = metal::min(4u, D - d0);
    for (uint k = 0u; k < rem; ++k) dst[dst_off + k] = src[src_off + k];
}

// ============================================================================
// 7. qwen4_argmax_bf16_248k (two-stage + single-stage convenience)
//    Deterministic lowest-index tie-breaking, fast-math-safe NaN & -0.0 exact.
// ============================================================================

kernel void qwen4_argmax_bf16_248k_stage1(
    const device bfloat*    logits       [[buffer(0)]],
    device float*           partial_vals [[buffer(1)]],
    device int32_t*         partial_idxs [[buffer(2)]],
    constant EpmArgmaxParams& p          [[buffer(3)]],
    uint2 tg_pos                         [[threadgroup_position_in_grid]],
    uint  tid                            [[thread_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  num_sg                         [[simdgroups_per_threadgroup]],
    uint2 tg_dim                         [[threads_per_threadgroup]]
) {
    const uint blk = tg_pos.x;
    const uint b   = tg_pos.y;
    if (b >= p.batch || blk >= p.num_blocks) return;

    const uint V       = p.vocab_size;
    const uint tg_size = tg_dim.x;
    const device bfloat* row = logits + size_t(b) * size_t(V);
    const size_t out_off = size_t(b) * size_t(p.num_blocks) + size_t(blk);

    threadgroup uint tg_o[32];
    threadgroup int  tg_i[32];

    // Branchless zero-division 27-bit packed simd_max fast path (no back-read after barrier):
    // Covers V=248320, num_blocks=128/256, TG=256 (1 uint4 load/thread, 1 hardware simd_max).
    if ((V & 7u) == 0u && tg_size <= 256u) {
        const uint n_octs = V >> 3u;
        const uint stride = p.num_blocks * tg_size;
        if (n_octs <= stride) {
            const uint q_blk = blk * tg_size;
            if (q_blk >= n_octs) {
                if (tid == 0u) { partial_vals[out_off] = epm_neg_inf(); partial_idxs[out_off] = -1; }
                return;
            }
            const uint q = q_blk + tid;
            uint best_key = 0u;
            if (q < n_octs) {
                const uint4 raw = reinterpret_cast<const device uint4*>(row)[q];
                const ushort4 o0 = epm_bf16_ord4(as_type<ushort4>(raw.xy));
                const ushort4 o1 = epm_bf16_ord4(as_type<ushort4>(raw.zw));
                const uint inv = 2047u - (tid << 3u);
                const uint4 k0 = (uint4(o0) << 11u) | uint4(inv, inv - 1u, inv - 2u, inv - 3u);
                const uint4 k1 = (uint4(o1) << 11u) | uint4(inv - 4u, inv - 5u, inv - 6u, inv - 7u);
                const uint4 km = max(k0, k1);
                best_key = max(max(km.x, km.y), max(km.z, km.w));
            }
            best_key = simd_max(best_key);
            if (num_sg > 1u) {
                if (lane == 0u) tg_o[sg] = best_key;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg != 0u) return;
                best_key = simd_max((lane < num_sg) ? tg_o[lane] : 0u);
            }
            if (lane == 0u) {
                const uint ord = best_key >> 11u;
                if (ord >= 0x80u) {
                    const int best_i = int((q_blk << 3u) + (2047u - (best_key & 2047u)));
                    partial_vals[out_off] = epm_ord_to_f32(ord, row, best_i);
                    partial_idxs[out_off] = best_i;
                } else {
                    partial_vals[out_off] = epm_neg_inf();
                    partial_idxs[out_off] = -1;
                }
            }
            return;
        }
    }

    uint best_ord = 0u;
    int  best_i   = -1;
    const uint stride = p.num_blocks * tg_size;
    const uint start  = blk * tg_size + tid;

    if ((V & 7u) == 0u) {
        const uint n_octs = V >> 3u;
        const device uint4* row8 = reinterpret_cast<const device uint4*>(row);
        for (uint q = start; q < n_octs; q += stride) epm_update_oct(row8[q], int(q << 3u), best_ord, best_i);
    } else if ((V & 3u) == 0u) {
        const uint n_quads = V >> 2u;
        const device ushort4* row4 = reinterpret_cast<const device ushort4*>(row);
        for (uint q = start; q < n_quads; q += stride) epm_update_quad(row4[q], int(q << 2u), best_ord, best_i);
    } else {
        const device ushort* row1 = reinterpret_cast<const device ushort*>(row);
        for (uint i = start; i < V; i += stride) {
            const uint ord = uint(epm_bf16_ord1(row1[i]));
            if (ord > best_ord) { best_ord = ord; best_i = int(i); }
        }
    }

    epm_simd_argmax_ord(best_ord, best_i);
    if (num_sg > 1u) {
        if (lane == 0u) { tg_o[sg] = best_ord; tg_i[sg] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
        best_ord = (lane < num_sg) ? tg_o[lane] : 0u;
        best_i   = (lane < num_sg) ? tg_i[lane] : -1;
        epm_simd_argmax_ord(best_ord, best_i);
    }
    if (lane == 0u) {
        partial_vals[out_off] = (best_i >= 0) ? epm_ord_to_f32(best_ord, row, best_i) : epm_neg_inf();
        partial_idxs[out_off] = best_i;
    }
}

kernel void qwen4_argmax_bf16_248k_stage2(
    const device float*     partial_vals [[buffer(0)]],
    const device int32_t*   partial_idxs [[buffer(1)]],
    device int32_t*         out_idxs     [[buffer(2)]],
    device float*           out_vals     [[buffer(3)]],
    constant EpmArgmaxParams& p          [[buffer(4)]],
    uint2 tg_pos                         [[threadgroup_position_in_grid]],
    uint  tid                            [[thread_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  num_sg                         [[simdgroups_per_threadgroup]],
    uint2 tg_dim                         [[threads_per_threadgroup]]
) {
    const uint b = tg_pos.y;
    if (b >= p.batch) return;

    const uint tg_size = tg_dim.x;
    const size_t base  = size_t(b) * size_t(p.num_blocks);

    float best_v = epm_neg_inf();
    int   best_i = -1;
    for (uint i = tid; i < p.num_blocks; i += tg_size) {
        const float pv = partial_vals[base + i];
        const int   pi = partial_idxs[base + i];
        if (epm_argmax_better(pv, pi, best_v, best_i)) { best_v = pv; best_i = pi; }
    }
    epm_simd_argmax(best_v, best_i);

    const uint active_sg = metal::min(num_sg, (p.num_blocks + 31u) >> 5u);
    if (active_sg > 1u) {
        threadgroup float tg_v[32];
        threadgroup int   tg_i[32];
        if (lane == 0u && sg < active_sg) { tg_v[sg] = best_v; tg_i[sg] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
        best_v = (lane < active_sg) ? tg_v[lane] : epm_neg_inf();
        best_i = (lane < active_sg) ? tg_i[lane] : -1;
        epm_simd_argmax(best_v, best_i);
    } else if (sg != 0u) {
        return;
    }

    if (lane == 0u) {
        if (best_i < 0) { best_i = 0; best_v = epm_qnan(); }
        out_idxs[b] = best_i;
        if (p.write_vals != 0u) out_vals[b] = best_v;
    }
}

kernel void qwen4_argmax_bf16_248k(
    const device bfloat*    logits   [[buffer(0)]],
    device int32_t*         out_idxs [[buffer(1)]],
    device float*           out_vals [[buffer(2)]],
    constant EpmArgmaxParams& p      [[buffer(3)]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  num_sg                     [[simdgroups_per_threadgroup]],
    uint2 tg_dim                     [[threads_per_threadgroup]]
) {
    const uint b = tg_pos.y;
    if (b >= p.batch) return;

    const uint V       = p.vocab_size;
    const uint tg_size = tg_dim.x;
    const device bfloat* row = logits + size_t(b) * size_t(V);

    uint best_ord = 0u;
    int  best_i   = -1;

    if ((V & 7u) == 0u) {
        const uint n_octs = V >> 3u;
        const device uint4* row8 = reinterpret_cast<const device uint4*>(row);

        if (n_octs <= 32u && tg_size >= 32u) {
            if (sg != 0u) return;
            if (lane < n_octs) epm_update_oct(row8[lane], int(lane << 3u), best_ord, best_i);
            epm_simd_argmax_ord(best_ord, best_i);
            if (lane == 0u) {
                out_idxs[b] = (best_i >= 0) ? best_i : 0;
                if (p.write_vals != 0u) out_vals[b] = (best_i >= 0) ? epm_ord_to_f32(best_ord, row, best_i) : epm_qnan();
            }
            return;
        }

        // 4x-unrolled 128-bit coalesced scan (32 BF16s/iter/thread, single 32-wide max skip).
        uint q = tid;
        const uint s2 = tg_size * 2u, s3 = tg_size * 3u, s4 = tg_size * 4u;
        for (; q + s3 < n_octs; q += s4) {
            const uint4 r0 = row8[q], r1 = row8[q + tg_size], r2 = row8[q + s2], r3 = row8[q + s3];
            const ushort4 o0a = epm_bf16_ord4(as_type<ushort4>(r0.xy));
            const ushort4 o0b = epm_bf16_ord4(as_type<ushort4>(r0.zw));
            const ushort4 o1a = epm_bf16_ord4(as_type<ushort4>(r1.xy));
            const ushort4 o1b = epm_bf16_ord4(as_type<ushort4>(r1.zw));
            const ushort4 o2a = epm_bf16_ord4(as_type<ushort4>(r2.xy));
            const ushort4 o2b = epm_bf16_ord4(as_type<ushort4>(r2.zw));
            const ushort4 o3a = epm_bf16_ord4(as_type<ushort4>(r3.xy));
            const ushort4 o3b = epm_bf16_ord4(as_type<ushort4>(r3.zw));
            const ushort4 m = max(max(max(o0a, o0b), max(o1a, o1b)), max(max(o2a, o2b), max(o3a, o3b)));
            if (uint(max(max(m.x, m.y), max(m.z, m.w))) > best_ord) {
                epm_update_oct_ord(o0a, o0b, int(q << 3u), best_ord, best_i);
                epm_update_oct_ord(o1a, o1b, int((q + tg_size) << 3u), best_ord, best_i);
                epm_update_oct_ord(o2a, o2b, int((q + s2) << 3u), best_ord, best_i);
                epm_update_oct_ord(o3a, o3b, int((q + s3) << 3u), best_ord, best_i);
            }
        }
        for (; q < n_octs; q += tg_size) epm_update_oct(row8[q], int(q << 3u), best_ord, best_i);
    } else if ((V & 3u) == 0u) {
        const uint n_quads = V >> 2u;
        const device ushort4* row4 = reinterpret_cast<const device ushort4*>(row);
        for (uint q = tid; q < n_quads; q += tg_size) epm_update_quad(row4[q], int(q << 2u), best_ord, best_i);
    } else {
        const device ushort* row1 = reinterpret_cast<const device ushort*>(row);
        for (uint i = tid; i < V; i += tg_size) {
            const uint ord = uint(epm_bf16_ord1(row1[i]));
            if (ord > best_ord) { best_ord = ord; best_i = int(i); }
        }
    }

    epm_simd_argmax_ord(best_ord, best_i);
    if (num_sg > 1u) {
        threadgroup uint tg_o[32];
        threadgroup int  tg_i[32];
        if (lane == 0u) { tg_o[sg] = best_ord; tg_i[sg] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
        best_ord = (lane < num_sg) ? tg_o[lane] : 0u;
        best_i   = (lane < num_sg) ? tg_i[lane] : -1;
        epm_simd_argmax_ord(best_ord, best_i);
    }
    if (lane == 0u) {
        out_idxs[b] = (best_i >= 0) ? best_i : 0;
        if (p.write_vals != 0u) out_vals[b] = (best_i >= 0) ? epm_ord_to_f32(best_ord, row, best_i) : epm_qnan();
    }
}

// ============================================================================
// 8. Tiny residual / slice utility kernels
// ============================================================================

// Grid: threads = (count, 1, 1), TG = (min(256, count), 1, 1)
kernel void qwen4_bf16_add_inplace(
    device bfloat*          dst [[buffer(0)]],
    const device bfloat*    src [[buffer(1)]],
    constant EpmAddParams&  p   [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    const float d = epm_bf16_bits_f32(reinterpret_cast<const device ushort*>(dst)[gid]);
    const float s = epm_bf16_bits_f32(reinterpret_cast<const device ushort*>(src)[gid]);
    dst[gid] = bfloat(d + s);
}

// Grid: threads = (count, 1, 1), TG = (min(256, count), 1, 1)
// Safe in-place when out == a or out == b.
kernel void qwen4_bf16_scale_add(
    device bfloat*             out [[buffer(0)]],
    const device bfloat*       a   [[buffer(1)]],
    const device bfloat*       b   [[buffer(2)]],
    constant EpmScaleAddParams& p  [[buffer(3)]],
    uint gid                       [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    const float av = (p.alpha != 0.0f) ? (p.alpha * epm_bf16_bits_f32(reinterpret_cast<const device ushort*>(a)[gid])) : 0.0f;
    const float bv = (p.beta  != 0.0f) ? (p.beta  * epm_bf16_bits_f32(reinterpret_cast<const device ushort*>(b)[gid])) : 0.0f;
    out[gid] = bfloat(av + bv);
}

// Grid: threads = (n2, n1, n0), TG = (min(256, n2), 1, 1)
kernel void qwen4_bf16_copy_strided(
    const device bfloat*          src [[buffer(0)]],
    device bfloat*                dst [[buffer(1)]],
    constant EpmCopyStridedParams& p  [[buffer(2)]],
    uint3 gid                         [[thread_position_in_grid]]
) {
    const uint x = gid.x, y = gid.y, z = gid.z;
    if (x >= p.n2 || y >= p.n1 || z >= p.n0) return;
    const size_t src_idx = size_t(p.src_offset) + size_t(z) * size_t(p.src_s0) + size_t(y) * size_t(p.src_s1) + size_t(x) * size_t(p.src_s2);
    const size_t dst_idx = size_t(p.dst_offset) + size_t(z) * size_t(p.dst_s0) + size_t(y) * size_t(p.dst_s1) + size_t(x) * size_t(p.dst_s2);
    reinterpret_cast<device ushort*>(dst)[dst_idx] = reinterpret_cast<const device ushort*>(src)[src_idx];
}
