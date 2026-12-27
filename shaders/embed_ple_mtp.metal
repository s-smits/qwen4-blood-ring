// Standalone Metal 3.2 glue kernels for Qwen4-35B-A3B-oQ4e-mtp (zero MLX dependency):
//   qwen4_ane_layout, qwen4_embed_q8_g64_tile4, qwen4_rmsnorm_bf16,
//   qwen4_ple_gate_and_gv, qwen4_ple_depthwise_conv1d, qwen4_mtp_fuse_add,
//   qwen4_gather_last_rows, qwen4_argmax_bf16_248k{_stage1,_stage2}.

#include "common.h"

// Transpose between Metal BF16 [T,C] and the ANE's FP16 [chunks,C,256].
// A final short block is padded on entry and clipped on return.
kernel void qwen4_ane_layout(
    const device ushort *src [[buffer(0)]], device ushort *dst [[buffer(1)]],
    constant uint4 &p [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
    uint2 l [[thread_position_in_threadgroup]]
) {
    threadgroup ushort tile[16][17];
    const uint t = g.y * 16, c = g.x * 16;
    const uint base = ((t >> 8) * p.y + c) * 256 + (t & 255);
    if (p.z == 0) {
        const float v = t + l.y < p.x ? q4_bf16_to_f32(src[(t + l.y) * p.y + c + l.x]) : 0.0f;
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

static inline float epm_sigmoid(float x) {
    const float e = precise::exp(-fabs(x));
    return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

static inline float epm_silu(float x) { return x * epm_sigmoid(x); }

static inline float epm_ple_gate_sig(float tot_dot, uint H) {
    const float raw_gate = tot_dot / precise::sqrt(float(H));
    const float sgn = (raw_gate > 0.0f) ? 1.0f : ((raw_gate < 0.0f) ? -1.0f : 0.0f);
    return epm_sigmoid(sgn * precise::sqrt(max(fabs(raw_gate), 1e-6f)));
}

static inline float epm_rmsnorm_scale(bfloat w, uint ones_centered) {
    const float wf = float(w);
    return (ones_centered != 0u) ? wf : (1.0f + wf);
}

static inline float4 epm_rmsnorm_scale_4(float4 wf, uint ones_centered) {
    return (ones_centered != 0u) ? wf : (1.0f + wf);
}

static inline float epm_ss4(float4 v) { return fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w))); }
static inline float epm_dot4(float4 a, float4 b) { return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, a.w * b.w))); }

static inline uint4 epm_ld_w8_safe(const device uint2* w4, uint idx) {
    return uint4(w4[idx * 2u], w4[idx * 2u + 1u]);
}

static inline void epm_rmsnorm_store8(
    device uint4* o8, uint idx, float4 x0, float4 x1, uint4 w_raw, float inv, uint ones_centered
) {
    float4 w0, w1;
    q4_uint4_to_f32x2(w_raw, w0, w1);
    o8[idx] = q4_pack_bf16x8(
        (x0 * inv) * epm_rmsnorm_scale_4(w0, ones_centered),
        (x1 * inv) * epm_rmsnorm_scale_4(w1, ones_centered)
    );
}

static inline float epm_finish_tg_sum(threadgroup float* part, uint lane, uint num_sg, uint tg_size) {
    if ((tg_size & 31u) == 0u) return simd_sum((lane < num_sg) ? part[lane] : 0.0f);
    float tot = 0.0f;
    for (uint i = 0u; i < num_sg; ++i) tot += part[i];
    return tot;
}

static inline float epm_tg_sum(
    float val, threadgroup float* part, uint lane, uint sg, uint num_sg, uint tg_size
) {
    val = simd_sum(val);
    if (num_sg <= 1u) return val;
    if (lane == 0u) part[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return epm_finish_tg_sum(part, lane, num_sg, tg_size);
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
    return float2(epm_finish_tg_sum(part0, lane, num_sg, tg_size), epm_finish_tg_sum(part1, lane, num_sg, tg_size));
}

// Fast-math-safe NaN / -Inf / qNaN & order-preserving BF16 integer-key argmax helpers.
static inline bool  epm_isnan(float v) { return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u; }
static inline float epm_neg_inf()      { return as_type<float>(0xFF800000u); }
static inline float epm_qnan()         { return as_type<float>(0x7FC00000u); }

// Order-preserving bijection from IEEE-754 BF16 bits to uint16:
//   NaN -> 0x0000; -Inf -> 0x0080; -0.0 & +0.0 -> 0x8000 (exact tie); +Inf -> 0xFF80.
static inline ushort4 epm_bf16_ord4(ushort4 h) {
    const ushort4 mag = h & ushort4(0x7FFFu);
    const ushort4 ord = select(h | ushort4(0x8000u), ushort4(0u) - h, as_type<short4>(h) < short4(0));
    return select(ord, ushort4(0u), mag > ushort4(0x7F80u));
}

static inline ushort epm_bf16_ord1(ushort h) {
    if ((h & 0x7FFFu) > 0x7F80u) return 0u;
    return (short(h) < 0) ? ushort(0u - h) : ushort(h | 0x8000u);
}

static inline float epm_ord_to_f32(uint ord, const device bfloat* row, int idx) {
    if (ord == 0x8000u) return q4_bf16_to_f32(reinterpret_cast<const device ushort*>(row)[idx]);
    const ushort h = (ord > 0x8000u) ? ushort(ord & 0x7FFFu) : ushort(0u - ord);
    return q4_bf16_to_f32(h);
}

static inline bool epm_better(float va, int ia, float vb, int ib) {
    if (ia < 0 || epm_isnan(va)) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
}

static inline bool epm_better(uint oa, int ia, uint ob, int ib) {
    return (oa > ob) || (oa == ob && oa != 0u && ia < ib);
}

template <typename T>
static inline void epm_simd_argmax_t(thread T& val, thread int& idx) {
    #pragma unroll
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        const T   ov = simd_shuffle_down(val, offset);
        const int oi = simd_shuffle_down(idx, offset);
        if (epm_better(ov, oi, val, idx)) { val = ov; idx = oi; }
    }
}

template <typename T>
static inline bool epm_tg_argmax_t(
    thread T& best_v, thread int& best_i, T empty_v,
    threadgroup T* tg_v, threadgroup int* tg_i,
    uint lane, uint sg, uint active_sg
) {
    epm_simd_argmax_t(best_v, best_i);
    if (active_sg > 1u) {
        if (lane == 0u && sg < active_sg) { tg_v[sg] = best_v; tg_i[sg] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return false;
        best_v = (lane < active_sg) ? tg_v[lane] : empty_v;
        best_i = (lane < active_sg) ? tg_i[lane] : -1;
        epm_simd_argmax_t(best_v, best_i);
    } else if (sg != 0u) {
        return false;
    }
    return lane == 0u;
}

static inline void epm_update_quad_ord(ushort4 o, int base, thread uint& best_ord, thread int& best_i) {
    if (uint(o.x) > best_ord) { best_ord = uint(o.x); best_i = base + 0; }
    if (uint(o.y) > best_ord) { best_ord = uint(o.y); best_i = base + 1; }
    if (uint(o.z) > best_ord) { best_ord = uint(o.z); best_i = base + 2; }
    if (uint(o.w) > best_ord) { best_ord = uint(o.w); best_i = base + 3; }
}

static inline void epm_update_oct(uint4 raw, int base, thread uint& best_ord, thread int& best_i) {
    const ushort4 o0 = epm_bf16_ord4(as_type<ushort4>(raw.xy));
    const ushort4 o1 = epm_bf16_ord4(as_type<ushort4>(raw.zw));
    const ushort4 m  = max(o0, o1);
    if (uint(max(max(m.x, m.y), max(m.z, m.w))) > best_ord) {
        epm_update_quad_ord(o0, base + 0, best_ord, best_i);
        epm_update_quad_ord(o1, base + 4, best_ord, best_i);
    }
}

static inline void epm_scan_ord_range(
    const device bfloat* row, uint V, uint start, uint stride,
    thread uint& best_ord, thread int& best_i
) {
    if ((V & 7u) == 0u) {
        const uint n_octs = V >> 3u;
        const device uint4* row8 = reinterpret_cast<const device uint4*>(row);
        for (uint q = start; q < n_octs; q += stride) epm_update_oct(row8[q], int(q << 3u), best_ord, best_i);
    } else if ((V & 3u) == 0u) {
        const uint n_quads = V >> 2u;
        const device ushort4* row4 = reinterpret_cast<const device ushort4*>(row);
        for (uint q = start; q < n_quads; q += stride) {
            const ushort4 o = epm_bf16_ord4(row4[q]);
            if (uint(max(max(o.x, o.y), max(o.z, o.w))) > best_ord) epm_update_quad_ord(o, int(q << 2u), best_ord, best_i);
        }
    } else {
        const device ushort* row1 = reinterpret_cast<const device ushort*>(row);
        for (uint i = start; i < V; i += stride) {
            const uint ord = uint(epm_bf16_ord1(row1[i]));
            if (ord > best_ord) { best_ord = ord; best_i = int(i); }
        }
    }
}

static inline void epm_store_argmax_final(
    device int32_t* out_idxs, device float* out_vals, uint b,
    int best_i, uint best_ord, const device bfloat* row, uint write_vals
) {
    out_idxs[b] = (best_i >= 0) ? best_i : 0;
    if (write_vals != 0u) out_vals[b] = (best_i >= 0) ? epm_ord_to_f32(best_ord, row, best_i) : epm_qnan();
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

struct alignas(16) EpmArgmaxParams {
    uint32_t batch, vocab_size, num_blocks, write_vals;
};
static_assert(sizeof(EpmArgmaxParams) == 16u, "EpmArgmaxParams must be 16 bytes");

struct alignas(16) EpmVocabGreedyParams {
    uint32_t M, N, K, w_stride, g_stride, num_blocks, _pad0, _pad1;
};
static_assert(sizeof(EpmVocabGreedyParams) == 32u, "EpmVocabGreedyParams must be 32 bytes");

// ============================================================================
// 1. qwen4_embed_q8_g64_tile4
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
    const uint col4 = gid.x, n = gid.y, D = p.hidden_size, row_u32 = D >> 2u;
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
        const float sc = q4_bf16_to_f32(reinterpret_cast<const device ushort*>(scales)[sb_idx]);
        const float bi = q4_bf16_to_f32(reinterpret_cast<const device ushort*>(biases)[sb_idx]);
        out_v = bfloat4(fma(float4(as_type<uchar4>(packed)), sc, bi));
    }

    const uint copies = (p.tile4 == 0u) ? 1u : 4u;
    const size_t base = size_t(n) * size_t(copies) * size_t(D);
    for (uint s = 0u; s < copies; ++s) {
        reinterpret_cast<device bfloat4*>(out + base + size_t(s) * size_t(D))[col4] = out_v;
    }
}

// ============================================================================
// 2. qwen4_rmsnorm_bf16 (safe in-place out == x for all D)
// ============================================================================

kernel void qwen4_rmsnorm_bf16(
    const device bfloat*      x      [[buffer(0)]],
    const device bfloat*      weight [[buffer(1)]],
    device bfloat*            out    [[buffer(2)]],
    constant EpmRmsNormParams& p     [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]], uint2 tg_dim [[threads_per_threadgroup]]
) {
    const uint g = tg_pos.x, row = tg_pos.y;
    if (row >= p.n_rows || g >= p.groups) return;

    const uint tg_size   = tg_dim.x;
    const uint group_dim = (p.groups == 1u) ? p.dim : (p.dim / p.groups);
    const size_t w_base  = size_t(g) * size_t(group_dim);
    const size_t x_base  = size_t(row) * size_t(p.dim) + w_base;
    const device bfloat *xp = x + x_base, *wp = weight + w_base;
    device bfloat*       op = out + x_base;
    threadgroup float part[32];

    if ((group_dim & 7u) == 0u) {
        const uint n_octs = group_dim >> 3u;
        const device uint4* x8 = reinterpret_cast<const device uint4*>(xp);
        const device uint2* w4 = reinterpret_cast<const device uint2*>(wp);
        device uint4*       o8 = reinterpret_cast<device uint4*>(op);

        const bool single_sg = (n_octs <= 32u && tg_size >= 32u);
        if (single_sg || n_octs == tg_size) {
            if (single_sg && sg != 0u) return;
            const uint idx = single_sg ? lane : tid;
            const bool active = !single_sg || (idx < n_octs);
            float4 x0 = 0.0f, x1 = 0.0f;
            float ss = 0.0f;
            uint4 w_raw = 0u;
            if (active) {
                q4_uint4_to_f32x2(x8[idx], x0, x1);
                ss = epm_ss4(x0) + epm_ss4(x1);
                w_raw = epm_ld_w8_safe(w4, idx);
            }
            const float tot = single_sg ? simd_sum(ss) : epm_tg_sum(ss, part, lane, sg, num_sg, tg_size);
            const float inv = precise::rsqrt(tot / float(group_dim) + p.eps);
            if (active) epm_rmsnorm_store8(o8, idx, x0, x1, w_raw, inv, p.ones_centered);
            return;
        }
        const bool reg_cache = (n_octs <= tg_size * 4u);
        uint4 x_raw[4];
        float4 ss4 = 0.0f;
        uint cnt = 0u;
        for (uint q = tid; q < n_octs; q += tg_size) {
            const uint4 raw = x8[q];
            if (reg_cache) x_raw[cnt++] = raw;
            float4 lo, hi;
            q4_uint4_to_f32x2(raw, lo, hi);
            ss4 = fma(hi, hi, fma(lo, lo, ss4));
        }
        const float inv = precise::rsqrt(epm_tg_sum((ss4.x + ss4.y) + (ss4.z + ss4.w), part, lane, sg, num_sg, tg_size) / float(group_dim) + p.eps);
        uint idx = 0u;
        for (uint q = tid; q < n_octs; q += tg_size) {
            float4 x0, x1;
            q4_uint4_to_f32x2(reg_cache ? x_raw[idx++] : x8[q], x0, x1);
            epm_rmsnorm_store8(o8, q, x0, x1, epm_ld_w8_safe(w4, q), inv, p.ones_centered);
        }
        return;
    }

    float ss = 0.0f;
    for (uint k = tid; k < group_dim; k += tg_size) {
        const float xf = float(xp[k]);
        ss = fma(xf, xf, ss);
    }
    const float inv = precise::rsqrt(epm_tg_sum(ss, part, lane, sg, num_sg, tg_size) / float(group_dim) + p.eps);
    for (uint k = tid; k < group_dim; k += tg_size) {
        op[k] = bfloat((float(xp[k]) * inv) * epm_rmsnorm_scale(wp[k], p.ones_centered));
    }
}

// ============================================================================
// 3. qwen4_ple_gate_and_gv (fused norm_query + norm_key + gate + gv + norm_conv)
// ============================================================================

template<bool SINGLE_SG>
static inline void epm_ple_gate_oct(
    const device uint4* h8, const device uint4* kr8, const device uint4* v8,
    const device uint2* nqw4, const device uint2* nkw4, const device uint2* ncw4,
    device uint4* gv8, device uint4* nrm8,
    threadgroup float* part_q, threadgroup float* part_k,
    threadgroup float* part_dot, threadgroup float* part_gv,
    uint H, uint n_octs, uint oc, float eps,
    uint idx, uint lane, uint sg, uint num_sg, uint tg_size
) {
    const float inv_h = 1.0f / float(H);
    const bool active = !SINGLE_SG || (idx < n_octs);
    float4 h0 = 0.0f, h1 = 0.0f, k0 = 0.0f, k1 = 0.0f;
    float ss_q = 0.0f, ss_k = 0.0f;
    uint4 nqw_raw = 0u, nkw_raw = 0u;
    if (active) {
        q4_uint4_to_f32x2(h8[idx], h0, h1);
        q4_uint4_to_f32x2(kr8[idx], k0, k1);
        ss_q = epm_ss4(h0) + epm_ss4(h1);
        ss_k = epm_ss4(k0) + epm_ss4(k1);
        if (!SINGLE_SG) { nqw_raw = epm_ld_w8_safe(nqw4, idx); nkw_raw = epm_ld_w8_safe(nkw4, idx); }
    }
    const float2 tot_qk = SINGLE_SG
        ? float2(simd_sum(ss_q), simd_sum(ss_k))
        : epm_tg_sum2(ss_q, ss_k, part_q, part_k, lane, sg, num_sg, tg_size);
    const float inv_q = precise::rsqrt(tot_qk.x * inv_h + eps);
    const float inv_k = precise::rsqrt(tot_qk.y * inv_h + eps);

    float dot_kq = 0.0f;
    if (active) {
        float4 sq0, sq1, sk0, sk1;
        q4_uint4_to_f32x2(SINGLE_SG ? epm_ld_w8_safe(nqw4, idx) : nqw_raw, sq0, sq1);
        q4_uint4_to_f32x2(SINGLE_SG ? epm_ld_w8_safe(nkw4, idx) : nkw_raw, sk0, sk1);
        dot_kq = epm_dot4(q4_round_bf16x4((k0 * inv_k) * epm_rmsnorm_scale_4(sk0, oc)),
                          q4_round_bf16x4((h0 * inv_q) * epm_rmsnorm_scale_4(sq0, oc)))
               + epm_dot4(q4_round_bf16x4((k1 * inv_k) * epm_rmsnorm_scale_4(sk1, oc)),
                          q4_round_bf16x4((h1 * inv_q) * epm_rmsnorm_scale_4(sq1, oc)));
    }
    const uint4 v_raw = (!SINGLE_SG) ? v8[idx] : uint4(0u);
    const float tot_dot = SINGLE_SG ? simd_sum(dot_kq) : epm_tg_sum(dot_kq, part_dot, lane, sg, num_sg, tg_size);
    const float sig = epm_ple_gate_sig(tot_dot, H);

    float4 gv0 = 0.0f, gv1 = 0.0f;
    float ss_gv = 0.0f;
    uint4 ncw_raw = 0u;
    if (active) {
        float4 v0, v1;
        q4_uint4_to_f32x2(SINGLE_SG ? v8[idx] : v_raw, v0, v1);
        const bfloat4 gv0_bf = bfloat4(sig * v0), gv1_bf = bfloat4(sig * v1);
        gv8[idx] = uint4(as_type<uint2>(gv0_bf), as_type<uint2>(gv1_bf));
        gv0 = q4_u16x4_to_f4(as_type<ushort4>(gv0_bf));
        gv1 = q4_u16x4_to_f4(as_type<ushort4>(gv1_bf));
        ss_gv = epm_ss4(gv0) + epm_ss4(gv1);
        if (!SINGLE_SG) ncw_raw = epm_ld_w8_safe(ncw4, idx);
    }
    const float tot_gv = SINGLE_SG ? simd_sum(ss_gv) : epm_tg_sum(ss_gv, part_gv, lane, sg, num_sg, tg_size);
    const float inv_gv = precise::rsqrt(tot_gv * inv_h + eps);
    if (active) {
        epm_rmsnorm_store8(nrm8, idx, gv0, gv1, SINGLE_SG ? epm_ld_w8_safe(ncw4, idx) : ncw_raw, inv_gv, oc);
    }
}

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
    uint2 tg_pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]], uint2 tg_dim [[threads_per_threadgroup]]
) {
    const uint s = tg_pos.x, n = tg_pos.y;
    if (n >= p.n_tokens || s >= p.hc_count) return;

    const uint H = p.hidden_size, tg_size = tg_dim.x;
    const size_t w_off = size_t(s) * size_t(H);
    const size_t s_off = (size_t(n) * size_t(p.hc_count) + size_t(s)) * size_t(H);
    const device bfloat *hp = h + s_off, *krp = key_raw + s_off, *vp = values + size_t(n) * size_t(H);
    const device bfloat *nqw = norm_query_w + w_off, *nkw = norm_key_w + w_off, *ncw = norm_conv_w + w_off;
    device bfloat *gvp = gv_out + s_off, *nrmp = normed_out + s_off;
    threadgroup float part_q[32], part_k[32], part_dot[32], part_gv[32];

    if ((H & 7u) == 0u) {
        const uint n_octs = H >> 3u;
        const bool is_full = (n_octs == tg_size), is_single = (n_octs <= 32u && tg_size >= 32u);
        if (is_full || is_single) {
            const device uint4 *h8 = reinterpret_cast<const device uint4*>(hp);
            const device uint4 *kr8 = reinterpret_cast<const device uint4*>(krp);
            const device uint4 *v8 = reinterpret_cast<const device uint4*>(vp);
            const device uint2 *nqw4 = reinterpret_cast<const device uint2*>(nqw);
            const device uint2 *nkw4 = reinterpret_cast<const device uint2*>(nkw);
            const device uint2 *ncw4 = reinterpret_cast<const device uint2*>(ncw);
            device uint4 *gv8 = reinterpret_cast<device uint4*>(gvp);
            device uint4 *nrm8 = reinterpret_cast<device uint4*>(nrmp);
            if (is_full) {
                epm_ple_gate_oct<false>(h8, kr8, v8, nqw4, nkw4, ncw4, gv8, nrm8,
                                        part_q, part_k, part_dot, part_gv, H, n_octs,
                                        p.ones_centered, p.eps, tid, lane, sg, num_sg, tg_size);
            } else if (sg == 0u) {
                epm_ple_gate_oct<true>(h8, kr8, v8, nqw4, nkw4, ncw4, gv8, nrm8,
                                       part_q, part_k, part_dot, part_gv, H, n_octs,
                                       p.ones_centered, p.eps, lane, lane, sg, num_sg, tg_size);
            }
            return;
        }
    }

    const float inv_h = 1.0f / float(H);
    float ss_q = 0.0f, ss_k = 0.0f;
    for (uint k = tid; k < H; k += tg_size) {
        const float hf = float(hp[k]), krf = float(krp[k]);
        ss_q = fma(hf, hf, ss_q);
        ss_k = fma(krf, krf, ss_k);
    }
    const float2 tot_qk = epm_tg_sum2(ss_q, ss_k, part_q, part_k, lane, sg, num_sg, tg_size);
    const float inv_q = precise::rsqrt(tot_qk.x * inv_h + p.eps);
    const float inv_k = precise::rsqrt(tot_qk.y * inv_h + p.eps);

    float dot_kq = 0.0f;
    for (uint k = tid; k < H; k += tg_size) {
        const float q_bf = q4_round_bf16((float(hp[k])  * inv_q) * epm_rmsnorm_scale(nqw[k], p.ones_centered));
        const float k_bf = q4_round_bf16((float(krp[k]) * inv_k) * epm_rmsnorm_scale(nkw[k], p.ones_centered));
        dot_kq = fma(k_bf, q_bf, dot_kq);
    }
    const float sig = epm_ple_gate_sig(epm_tg_sum(dot_kq, part_dot, lane, sg, num_sg, tg_size), H);

    float ss_gv = 0.0f;
    for (uint k = tid; k < H; k += tg_size) {
        const bfloat gv_bf = bfloat(sig * float(vp[k]));
        gvp[k] = gv_bf;
        const float gvf = q4_bf16_to_f32(as_type<ushort>(gv_bf));
        ss_gv = fma(gvf, gvf, ss_gv);
    }
    const float inv_gv = precise::rsqrt(epm_tg_sum(ss_gv, part_gv, lane, sg, num_sg, tg_size) * inv_h + p.eps);
    for (uint k = tid; k < H; k += tg_size) {
        nrmp[k] = bfloat((float(gvp[k]) * inv_gv) * epm_rmsnorm_scale(ncw[k], p.ones_centered));
    }
}

// ============================================================================
// 4. qwen4_ple_depthwise_conv1d
// ============================================================================

static inline ushort epm_ple_conv_tap(
    const device ushort* cin1, const device ushort* norm1,
    size_t cache_base, size_t norm_base, size_t Cs, uint S, uint src_t, uint has_cache
) {
    if (src_t < S) return (has_cache != 0u) ? cin1[cache_base + size_t(src_t) * Cs] : 0u;
    return norm1[norm_base + size_t(src_t - S) * Cs];
}

static inline void epm_ple_conv_store(
    device bfloat* h, const device bfloat* gv, size_t idx, float acc, uint mode
) {
    const bfloat conv_bf = bfloat(acc);
    if (mode == 0u) {
        const float cf = q4_bf16_to_f32(as_type<ushort>(conv_bf));
        const float ple_f = q4_round_bf16(float(gv[idx]) + q4_round_bf16(epm_silu(cf)));
        h[idx] = bfloat(float(h[idx]) + ple_f);
    } else if (mode == 1u) {
        h[idx] = bfloat(epm_silu(q4_bf16_to_f32(as_type<ushort>(conv_bf))));
    } else {
        h[idx] = conv_bf;
    }
}

kernel void qwen4_ple_depthwise_conv1d(
    device bfloat*           h              [[buffer(0)]],
    const device bfloat*     gv             [[buffer(1)]],
    const device bfloat*     normed         [[buffer(2)]],
    const device bfloat*     conv_w         [[buffer(3)]],
    const device bfloat*     conv_cache_in  [[buffer(4)]],
    device bfloat*           conv_cache_out [[buffer(5)]],
    constant EpmPleConvParams& p            [[buffer(6)]],
    device bfloat*           cache1         [[buffer(7)]],
    device bfloat*           cache2         [[buffer(8)]],
    device bfloat*           cache3         [[buffer(9)]],
    device bfloat*           sci0           [[buffer(10)]],
    device bfloat*           sci1           [[buffer(11)]],
    device bfloat*           sci2           [[buffer(12)]],
    device bfloat*           sci3           [[buffer(13)]],
    uint3 gid                               [[thread_position_in_grid]]
) {
    const uint c = gid.x, t = gid.y, b = gid.z;
    const uint C = p.channels, L = p.seq_len, K = p.kernel_size, DIL = p.dilation, S = (K - 1u) * DIL;
    if (c >= C || t >= L || b >= p.batch) return;

    const size_t Cs = size_t(C);
    const size_t norm_b_base = size_t(b) * size_t(L) * Cs + size_t(c);
    const device ushort* norm1 = reinterpret_cast<const device ushort*>(normed);

    // Zero-blit in-place register-staged multi-step fast path for decode/verify (K=4, DIL=3, L<=8, B<=4):
    // bit 4 of has_cache selects direct per-lane caches (cache0=conv_cache_out, cache1..3),
    // bits 0..3 = per-lane has_conv_state, bits 8..11 = per-lane capture_spec into sci0..3.
    if ((p.has_cache & 0x10u) != 0u && K == 4u && DIL == 3u && L <= 8u && b < 4u) {
        if (t != 0u) return;
        const bool has_c = ((p.has_cache >> b) & 1u) != 0u;
        const bool cap_s = ((p.has_cache >> (8u + b)) & 1u) != 0u;
        device ushort* cache_p = reinterpret_cast<device ushort*>(
            (b == 0u) ? conv_cache_out : ((b == 1u) ? cache1 : ((b == 2u) ? cache2 : cache3))) + size_t(c);
        device ushort* sci_p = cap_s ? (reinterpret_cast<device ushort*>(
            (b == 0u) ? sci0 : ((b == 1u) ? sci1 : ((b == 2u) ? sci2 : sci3))) + size_t(c)) : nullptr;

        const float4 w = q4_ld_bf16x4(conv_w + size_t(c) * 4ul);
        ushort st[9];
        #pragma unroll
        for (uint j = 0u; j < 9u; ++j) st[j] = has_c ? cache_p[size_t(j) * Cs] : 0u;

        for (uint ti = 0u; ti < L; ++ti) {
            const size_t n_idx = norm_b_base + size_t(ti) * Cs;
            const ushort nt = norm1[n_idx];
            if (cap_s) sci_p[size_t(ti) * Cs] = nt;
            const float acc = q4_bf16_to_f32(st[0]) * w.x + q4_bf16_to_f32(st[3]) * w.y
                            + q4_bf16_to_f32(st[6]) * w.z + q4_bf16_to_f32(nt)    * w.w;
            epm_ple_conv_store(h, gv, n_idx, acc, p.mode);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) st[j] = st[j + 1u];
            st[8] = nt;
        }
        if (p.update_cache != 0u) {
            #pragma unroll
            for (uint j = 0u; j < 9u; ++j) cache_p[size_t(j) * Cs] = st[j];
        }
        return;
    }

    const size_t cache_b_base = size_t(b) * size_t(S) * Cs + size_t(c);
    const device ushort* cin1  = reinterpret_cast<const device ushort*>(conv_cache_in);
    device ushort*       cout1 = reinterpret_cast<device ushort*>(conv_cache_out);

    // Single-pass fused register-staged cache shift for legacy single-step decode (K=4, L=1, DIL=3).
    if (K == 4u && L == 1u && DIL == 3u && p.update_cache != 0u) {
        const float4 w = q4_ld_bf16x4(conv_w + size_t(c) * 4ul);
        const ushort n0 = norm1[norm_b_base];
        ushort st[9];
        #pragma unroll
        for (uint j = 0u; j < 9u; ++j) st[j] = (p.has_cache != 0u) ? cin1[cache_b_base + size_t(j) * Cs] : 0u;

        float acc = q4_bf16_to_f32(st[0]) * w.x + q4_bf16_to_f32(st[3]) * w.y
                  + q4_bf16_to_f32(st[6]) * w.z + q4_bf16_to_f32(n0)    * w.w;
        epm_ple_conv_store(h, gv, norm_b_base, acc, p.mode);

        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) cout1[cache_b_base + size_t(j) * Cs] = st[j + 1u];
        cout1[cache_b_base + 8ul * Cs] = n0;
        return;
    }

    float acc = 0.0f;
    if (K == 4u) {
        const float4 w = q4_ld_bf16x4(conv_w + size_t(c) * 4ul);
        const float ws[4] = { w.x, w.y, w.z, w.w };
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            acc += q4_bf16_to_f32(epm_ple_conv_tap(cin1, norm1, cache_b_base, norm_b_base, Cs, S, t + i * DIL, p.has_cache)) * ws[i];
        }
    } else {
        const size_t w_base = size_t(c) * size_t(K);
        for (uint i = 0u; i < K; ++i) {
            acc += q4_bf16_to_f32(epm_ple_conv_tap(cin1, norm1, cache_b_base, norm_b_base, Cs, S, t + i * DIL, p.has_cache)) * float(conv_w[w_base + size_t(i)]);
        }
    }
    epm_ple_conv_store(h, gv, norm_b_base + size_t(t) * Cs, acc, p.mode);

    if (p.update_cache != 0u && t == 0u && S > 0u) {
        ushort staged[16];
        const bool stage_inplace = (S <= 16u);
        for (uint j = 0u; j < S; ++j) {
            const ushort v = epm_ple_conv_tap(cin1, norm1, cache_b_base, norm_b_base, Cs, S, L + j, p.has_cache);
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
// ============================================================================

kernel void qwen4_mtp_fuse_add(
    const device bfloat*     proj_e [[buffer(0)]],
    const device bfloat*     proj_h [[buffer(1)]],
    device bfloat*           h_mtp  [[buffer(2)]],
    constant EpmMtpFuseParams& p    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint n = gid.y, D = p.hidden_size, HC = p.hc_count;
    if (n >= p.n_tokens) return;

    if ((D & 7u) == 0u && HC == 4u) {
        const uint d0 = gid.x << 3u;
        if (d0 >= D) return;
        const size_t e_base = size_t(n) * size_t(D) + size_t(d0);
        const size_t h_base = size_t(n) * 4ul * size_t(D) + size_t(d0);
        const size_t Ds = size_t(D);
        float4 e0, e1, ha[4], hb[4];
        q4_ld_bf16x8(proj_e + e_base, e0, e1);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) q4_ld_bf16x8(proj_h + h_base + size_t(s) * Ds, ha[s], hb[s]);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) q4_st_bf16x8(h_mtp + h_base + size_t(s) * Ds, e0 + ha[s], e1 + hb[s]);
        return;
    }

    const uint d0 = gid.x << 2u;
    if (d0 >= D) return;
    const size_t e_base = size_t(n) * size_t(D) + size_t(d0);
    const size_t h_row  = size_t(n) * size_t(HC) * size_t(D) + size_t(d0);
    if ((D & 3u) == 0u) {
        const float4 ev = q4_ld_bf16x4(proj_e + e_base);
        for (uint s = 0u; s < HC; ++s) {
            const size_t off = h_row + size_t(s) * size_t(D);
            q4_st_bf16x4(h_mtp + off, ev + q4_ld_bf16x4(proj_h + off));
        }
    } else {
        const uint rem = min(4u, D - d0);
        float ev[4];
        for (uint k = 0u; k < rem; ++k) ev[k] = float(proj_e[e_base + k]);
        for (uint s = 0u; s < HC; ++s) {
            const size_t off = h_row + size_t(s) * size_t(D);
            for (uint k = 0u; k < rem; ++k) h_mtp[off + k] = bfloat(ev[k] + float(proj_h[off + k]));
        }
    }
}

// ============================================================================
// 5b. qwen4_gather_last_rows (zero-blit 128-bit compute row gather, B <= 4)
// ============================================================================

struct EpmGatherRowsParams {
    uint32_t batch;
    uint32_t row_elems;
    uint32_t src_idx[4];
    uint32_t _pad0;
    uint32_t _pad1;
};

kernel void qwen4_gather_last_rows(
    const device ushort* src [[buffer(0)]],
    device ushort*       dst [[buffer(1)]],
    constant EpmGatherRowsParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint b = gid.y;
    if (b >= p.batch || b >= 4u) return;
    const size_t cols = size_t(p.row_elems);
    const size_t src_base = size_t(p.src_idx[b]) * cols;
    const size_t dst_base = size_t(b) * cols;
    if ((p.row_elems & 7u) == 0u) {
        const uint q = gid.x;
        if (q >= (p.row_elems >> 3u)) return;
        reinterpret_cast<device uint4*>(dst + dst_base)[q] =
            reinterpret_cast<const device uint4*>(src + src_base)[q];
    } else if ((p.row_elems & 3u) == 0u) {
        const uint q = gid.x;
        if (q >= (p.row_elems >> 2u)) return;
        reinterpret_cast<device ushort4*>(dst + dst_base)[q] =
            reinterpret_cast<const device ushort4*>(src + src_base)[q];
    } else {
        const uint c = gid.x;
        if (c >= p.row_elems) return;
        dst[dst_base + c] = src[src_base + c];
    }
}

// ============================================================================
// 6. qwen4_argmax_bf16_248k (two-stage + single-stage)
// ============================================================================

kernel void qwen4_argmax_bf16_248k_stage1(
    const device bfloat*    logits       [[buffer(0)]],
    device float*           partial_vals [[buffer(1)]],
    device int32_t*         partial_idxs [[buffer(2)]],
    constant EpmArgmaxParams& p          [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]], uint2 tg_dim [[threads_per_threadgroup]]
) {
    const uint blk = tg_pos.x, b = tg_pos.y;
    if (b >= p.batch || blk >= p.num_blocks) return;

    const uint V = p.vocab_size, tg_size = tg_dim.x;
    const device bfloat* row = logits + size_t(b) * size_t(V);
    const size_t out_off = size_t(b) * size_t(p.num_blocks) + size_t(blk);
    threadgroup uint tg_o[32];
    threadgroup int  tg_i[32];

    // Branchless 27-bit packed simd_max fast path (covers V=248320, num_blocks=128/256, TG=256).
    if ((V & 7u) == 0u && tg_size <= 256u) {
        const uint n_octs = V >> 3u;
        if (n_octs <= p.num_blocks * tg_size) {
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
                const int best_i = (ord >= 0x80u) ? int((q_blk << 3u) + (2047u - (best_key & 2047u))) : -1;
                partial_vals[out_off] = (best_i >= 0) ? epm_ord_to_f32(ord, row, best_i) : epm_neg_inf();
                partial_idxs[out_off] = best_i;
            }
            return;
        }
    }

    uint best_ord = 0u;
    int  best_i   = -1;
    epm_scan_ord_range(row, V, blk * tg_size + tid, p.num_blocks * tg_size, best_ord, best_i);
    if (epm_tg_argmax_t(best_ord, best_i, 0u, tg_o, tg_i, lane, sg, num_sg)) {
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
    uint2 tg_pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]], uint2 tg_dim [[threads_per_threadgroup]]
) {
    const uint b = tg_pos.y;
    if (b >= p.batch) return;

    const size_t base = size_t(b) * size_t(p.num_blocks);
    float best_v = epm_neg_inf();
    int   best_i = -1;
    for (uint i = tid; i < p.num_blocks; i += tg_dim.x) {
        const float pv = partial_vals[base + i];
        const int   pi = partial_idxs[base + i];
        if (epm_better(pv, pi, best_v, best_i)) { best_v = pv; best_i = pi; }
    }

    threadgroup float tg_v[32];
    threadgroup int   tg_i[32];
    const uint active_sg = min(num_sg, (p.num_blocks + 31u) >> 5u);
    if (epm_tg_argmax_t(best_v, best_i, epm_neg_inf(), tg_v, tg_i, lane, sg, active_sg)) {
        out_idxs[b] = (best_i >= 0) ? best_i : 0;
        if (p.write_vals != 0u) out_vals[b] = (best_i >= 0) ? best_v : epm_qnan();
    }
}

kernel void qwen4_argmax_bf16_248k(
    const device bfloat*    logits   [[buffer(0)]],
    device int32_t*         out_idxs [[buffer(1)]],
    device float*           out_vals [[buffer(2)]],
    constant EpmArgmaxParams& p      [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]], uint2 tg_dim [[threads_per_threadgroup]]
) {
    const uint b = tg_pos.y;
    if (b >= p.batch) return;

    const uint V = p.vocab_size, tg_size = tg_dim.x;
    const device bfloat* row = logits + size_t(b) * size_t(V);
    uint best_ord = 0u;
    int  best_i   = -1;

    if ((V & 7u) == 0u) {
        const uint n_octs = V >> 3u;
        const device uint4* row8 = reinterpret_cast<const device uint4*>(row);
        if (n_octs <= 32u && tg_size >= 32u) {
            if (sg != 0u) return;
            if (lane < n_octs) epm_update_oct(row8[lane], int(lane << 3u), best_ord, best_i);
            epm_simd_argmax_t(best_ord, best_i);
            if (lane == 0u) epm_store_argmax_final(out_idxs, out_vals, b, best_i, best_ord, row, p.write_vals);
            return;
        }
        uint q = tid;
        for (; q + tg_size * 3u < n_octs; q += tg_size * 4u) {
            ushort4 oa[4], ob[4];
            ushort4 m = ushort4(0u);
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                const uint4 raw = row8[q + u * tg_size];
                oa[u] = epm_bf16_ord4(as_type<ushort4>(raw.xy));
                ob[u] = epm_bf16_ord4(as_type<ushort4>(raw.zw));
                m = max(m, max(oa[u], ob[u]));
            }
            if (uint(max(max(m.x, m.y), max(m.z, m.w))) > best_ord) {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    const int base = int((q + u * tg_size) << 3u);
                    epm_update_quad_ord(oa[u], base + 0, best_ord, best_i);
                    epm_update_quad_ord(ob[u], base + 4, best_ord, best_i);
                }
            }
        }
        for (; q < n_octs; q += tg_size) epm_update_oct(row8[q], int(q << 3u), best_ord, best_i);
    } else {
        epm_scan_ord_range(row, V, tid, tg_size, best_ord, best_i);
    }

    threadgroup uint tg_o[32];
    threadgroup int  tg_i[32];
    if (epm_tg_argmax_t(best_ord, best_i, 0u, tg_o, tg_i, lane, sg, num_sg)) {
        epm_store_argmax_final(out_idxs, out_vals, b, best_i, best_ord, row, p.write_vals);
    }
}

// ============================================================================
// 7. Full-Vocabulary Fused Greedy + Exact Online-Softmax Prob (Q6_g64 & MSB-4, M = 1..4)
// ============================================================================

static inline void epm_online_softmax_add(
    float v, int idx, thread float& best_v, thread int& best_i, thread float& sum_exp
) {
    if (epm_isnan(v)) return;
    if (best_i < 0) {
        best_v = v;
        best_i = idx;
        sum_exp = 1.0f;
    } else if (v > best_v) {
        const float scale = (best_v > -1e30f) ? fast::exp(best_v - v) : 0.0f;
        sum_exp = fma(sum_exp, scale, 1.0f);
        best_v = v;
        best_i = idx;
    } else {
        const float term = (v == best_v) ? 1.0f : ((v > -1e30f) ? fast::exp(v - best_v) : 0.0f);
        sum_exp += term;
        if (v == best_v && idx < best_i) best_i = idx;
    }
}

static inline void epm_online_softmax_merge(
    float pv, int pi, float ps, thread float& best_v, thread int& best_i, thread float& sum_exp
) {
    if (pi < 0 || epm_isnan(pv)) return;
    if (best_i < 0) {
        best_v = pv;
        best_i = pi;
        sum_exp = ps;
    } else if (pv > best_v) {
        const float scale = (best_v > -1e30f) ? fast::exp(best_v - pv) : 0.0f;
        sum_exp = fma(sum_exp, scale, ps);
        best_v = pv;
        best_i = pi;
    } else {
        const float scale = (pv == best_v) ? 1.0f : ((pv > -1e30f) ? fast::exp(pv - best_v) : 0.0f);
        sum_exp = fma(ps, scale, sum_exp);
        if (pv == best_v && pi < best_i) best_i = pi;
    }
}

// Stage-2 online-softmax reduction: emits exact argmax token ID (`out_idxs[b]`) and, when
// `p.write_vals != 0`, exact full-vocabulary softmax probability `P(top1) = 1 / sum(exp(z - z_max))`.
kernel void qwen4_argmax_prob_stage2(
    const device float*     partial_vals [[buffer(0)]],
    const device int32_t*   partial_idxs [[buffer(1)]],
    const device float*     partial_sums [[buffer(2)]],
    device int32_t*         out_idxs     [[buffer(3)]],
    device float*           out_probs    [[buffer(4)]],
    constant EpmArgmaxParams& p          [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]], uint2 tg_dim [[threads_per_threadgroup]]
) {
    const uint b = tg_pos.y;
    if (b >= p.batch) return;

    const size_t base = size_t(b) * size_t(p.num_blocks);
    float best_v = epm_neg_inf();
    int   best_i = -1;
    float sum_exp = 0.0f;
    for (uint i = tid; i < p.num_blocks; i += tg_dim.x) {
        epm_online_softmax_merge(partial_vals[base + i], partial_idxs[base + i], partial_sums[base + i], best_v, best_i, sum_exp);
    }

    const float sg_max = simd_max(best_v);
    const float lane_s = (best_i >= 0) ? (sum_exp * ((best_v == sg_max) ? 1.0f : ((best_v > -1e30f) ? fast::exp(best_v - sg_max) : 0.0f))) : 0.0f;
    const float sg_sum = simd_sum(lane_s);
    epm_simd_argmax_t(best_v, best_i);

    threadgroup float tg_v[32];
    threadgroup int   tg_i[32];
    threadgroup float tg_s[32];
    const uint active_sg = min(num_sg, (p.num_blocks + 31u) >> 5u);
    if (active_sg > 1u) {
        if (lane == 0u) {
            tg_v[sg] = best_v;
            tg_i[sg] = best_i;
            tg_s[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
        best_v  = (lane < active_sg) ? tg_v[lane] : epm_neg_inf();
        best_i  = (lane < active_sg) ? tg_i[lane] : -1;
        sum_exp = (lane < active_sg) ? tg_s[lane] : 0.0f;
        const float fin_max = simd_max(best_v);
        const float fin_s   = (best_i >= 0) ? (sum_exp * ((best_v == fin_max) ? 1.0f : ((best_v > -1e30f) ? fast::exp(best_v - fin_max) : 0.0f))) : 0.0f;
        const float fin_sum = simd_sum(fin_s);
        epm_simd_argmax_t(best_v, best_i);
        if (lane == 0u) {
            out_idxs[b] = (best_i >= 0) ? best_i : 0;
            if (p.write_vals != 0u) out_probs[b] = (best_i >= 0 && fin_sum > 0.0f) ? (1.0f / fin_sum) : 0.0f;
        }
    } else if (sg == 0u && lane == 0u) {
        out_idxs[b] = (best_i >= 0) ? best_i : 0;
        if (p.write_vals != 0u) out_probs[b] = (best_i >= 0 && sg_sum > 0.0f) ? (1.0f / sg_sum) : 0.0f;
    }
}

// Scans the complete contiguous vocabulary [0..N) with Q6_g64 (BITS=6) or MSB-4 Q4_g64 midpoint
// (BITS=4: 4*s, b+1.5*s) and emits per-block (max_val, argmax_idx, sum_exp) for qwen4_argmax_prob_stage2.
// All M=1..4 use NSG=4 (TG=(32,4,1), 128 threads/TG) with 64-bit uint2 loads (16 w/lane):
//   - MSB-4 (BITS=4): 1 pair/SG (8 rows/TG, zero register spill on Apple7).
//   - Q6    (BITS=6): 2 pairs/SG (16 rows/TG, half grid & stage2 partials).
template <uint BITS, uint M>
kernel void qwen4_vocab_greedy_prob(
    const device bfloat*   x            [[buffer(0)]],
    const device uint32_t* w            [[buffer(1)]],
    const device bfloat*   scales       [[buffer(2)]],
    const device bfloat*   biases       [[buffer(3)]],
    device float*          partial_vals [[buffer(4)]],
    device int32_t*        partial_idxs [[buffer(5)]],
    device float*          partial_sums [[buffer(6)]],
    constant EpmVocabGreedyParams& p    [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (group.x >= p.num_blocks) return;

    constexpr uint NSG   = 4u;
    constexpr uint PAIRS = (BITS == 6u) ? 2u : 1u;
    constexpr uint RPS   = PAIRS * 2u;
    constexpr ulong WORDS = (BITS == 4u) ? 2ul : 3ul;
    threadgroup float vs[M][NSG];
    threadgroup int   is[M][NSG];
    threadgroup float ss[M][NSG];

    const uint first = group.x * (NSG * RPS) + sg * RPS;
    const ulong Kw   = ulong(p.w_stride);
    const ulong Kg   = ulong(p.g_stride);

    float best[M];
    int   id[M];
    float sexp[M];
    if (PAIRS > 1u) {
        #pragma unroll
        for (uint r = 0u; r < M; ++r) { best[r] = 0.0f; id[r] = -1; sexp[r] = 0.0f; }
    }

    for (uint pi = 0u; pi < PAIRS; ++pi) {
        const uint row_a = first + pi * 2u;
        if (row_a >= p.N) {
            if (PAIRS == 1u && lane == 0u) {
                #pragma unroll
                for (uint r = 0u; r < M; ++r) { vs[r][sg] = 0.0f; is[r][sg] = -1; ss[r][sg] = 0.0f; }
            }
            break;
        }
        const bool valid_c = (row_a + 1u) < p.N;
        const uint row_c   = valid_c ? (row_a + 1u) : row_a;

        const device bfloat* sa_p = scales + ulong(row_a) * Kg;
        const device bfloat* ba_p = biases + ulong(row_a) * Kg;
        const device bfloat* sc_p = scales + ulong(row_c) * Kg;
        const device bfloat* bc_p = biases + ulong(row_c) * Kg;

        float a[M] = {}, c[M] = {};
        const uint lk = lane << 4u;
        const device uint32_t* wa_base = w + ulong(row_a) * Kw + ulong(lane) * WORDS;
        const device uint32_t* wc_base = w + ulong(row_c) * Kw + ulong(lane) * WORDS;
        for (uint k = 0u; k < p.K; k += 512u) {
            if (k + lk >= p.K) break;
            const uint g   = (k + lk) >> 6u;
            const ulong kw = ulong(k >> 4u) * WORDS;
            // Issue both weight rows + affine metadata loads together before SWAR unpack (2x MLP).
            uint2 pwa4, pwc4;
            uint qa0, qa1, qa2, qc0, qc1, qc2;
            if (BITS == 4u) {
                pwa4 = *reinterpret_cast<const device uint2*>(wa_base + kw);
                pwc4 = *reinterpret_cast<const device uint2*>(wc_base + kw);
            } else {
                qa0 = wa_base[kw]; qa1 = wa_base[kw + 1ul]; qa2 = wa_base[kw + 2ul];
                qc0 = wc_base[kw]; qc1 = wc_base[kw + 1ul]; qc2 = wc_base[kw + 2ul];
            }
            const float sa_raw = float(sa_p[g]), ba_raw = float(ba_p[g]);
            const float sc_raw = float(sc_p[g]), bc_raw = float(bc_p[g]);
            const float sa = (BITS == 4u) ? (4.0f * sa_raw) : sa_raw;
            const float ba = (BITS == 4u) ? fma(1.5f, sa_raw, ba_raw) : ba_raw;
            const float sc = (BITS == 4u) ? (4.0f * sc_raw) : sc_raw;
            const float bc = (BITS == 4u) ? fma(1.5f, sc_raw, bc_raw) : bc_raw;
            half4 wa0, wa1, wa2, wa3, wc0, wc1, wc2, wc3;
            if (BITS == 4u) {
                q4_q4_unpack16_swar(pwa4, wa0, wa1, wa2, wa3);
                q4_q4_unpack16_swar(pwc4, wc0, wc1, wc2, wc3);
            } else {
                q4_q6_unpack16_h4(qa0, qa1, qa2, wa0, wa1, wa2, wa3);
                q4_q6_unpack16_h4(qc0, qc1, qc2, wc0, wc1, wc2, wc3);
            }

            const device bfloat* xk = x + k + lk;
            #pragma unroll
            for (uint r = 0u; r < M; ++r) {
                float4 x0, x1, x2, x3;
                const device bfloat* xr = xk + ulong(r) * ulong(p.K);
                q4_ld_bf16x8(xr,      x0, x1);
                q4_ld_bf16x8(xr + 8u, x2, x3);
                const float4 xs = (x0 + x1) + (x2 + x3);
                const float sx  = (xs.x + xs.y) + (xs.z + xs.w);
                const float da  = dot(x0, float4(wa0)) + dot(x1, float4(wa1)) + dot(x2, float4(wa2)) + dot(x3, float4(wa3));
                const float dc  = dot(x0, float4(wc0)) + dot(x1, float4(wc1)) + dot(x2, float4(wc2)) + dot(x3, float4(wc3));
                a[r] = fma(sa, da, fma(ba, sx, a[r]));
                c[r] = fma(sc, dc, fma(bc, sx, c[r]));
            }
        }

        #pragma unroll
        for (uint r = 0u; r < M; ++r) {
            const float av = float(bfloat(simd_sum(a[r])));
            const float cv = float(bfloat(simd_sum(c[r])));
            if (lane == 0u) {
                if (PAIRS == 1u) {
                    float bv = 0.0f;
                    int   bi = -1;
                    float bs = 0.0f;
                    epm_online_softmax_add(av, int(row_a), bv, bi, bs);
                    if (valid_c) epm_online_softmax_add(cv, int(row_c), bv, bi, bs);
                    vs[r][sg] = bv;
                    is[r][sg] = bi;
                    ss[r][sg] = bs;
                } else {
                    epm_online_softmax_add(av, int(row_a), best[r], id[r], sexp[r]);
                    if (valid_c) epm_online_softmax_add(cv, int(row_c), best[r], id[r], sexp[r]);
                }
            }
        }
    }

    if (PAIRS > 1u && lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < M; ++r) { vs[r][sg] = best[r]; is[r][sg] = id[r]; ss[r][sg] = sexp[r]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float bv = 0.0f;
        int   bi = -1;
        float bs = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < NSG; ++s) {
            epm_online_softmax_merge(vs[lane][s], is[lane][s], ss[lane][s], bv, bi, bs);
        }
        const uint idx = lane * p.num_blocks + group.x;
        partial_vals[idx] = (bi >= 0) ? bv : epm_neg_inf();
        partial_idxs[idx] = bi;
        partial_sums[idx] = bs;
    }
}

#define EPM_VOCAB_GREEDY_PROB(NAME, BITS, M) \
    template [[host_name(#NAME)]] kernel void qwen4_vocab_greedy_prob<BITS, M>( \
        const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*, \
        device float*, device int32_t*, device float*, constant EpmVocabGreedyParams&, \
        uint3, uint, uint);
EPM_VOCAB_GREEDY_PROB(qwen4_q6_vocab_greedy_prob_m1,   6u, 1u)
EPM_VOCAB_GREEDY_PROB(qwen4_q6_vocab_greedy_prob_m2,   6u, 2u)
EPM_VOCAB_GREEDY_PROB(qwen4_q6_vocab_greedy_prob_m3,   6u, 3u)
EPM_VOCAB_GREEDY_PROB(qwen4_q6_vocab_greedy_prob_m4,   6u, 4u)
EPM_VOCAB_GREEDY_PROB(qwen4_msb4_vocab_greedy_prob_m1, 4u, 1u)
EPM_VOCAB_GREEDY_PROB(qwen4_msb4_vocab_greedy_prob_m2, 4u, 2u)
EPM_VOCAB_GREEDY_PROB(qwen4_msb4_vocab_greedy_prob_m3, 4u, 3u)
EPM_VOCAB_GREEDY_PROB(qwen4_msb4_vocab_greedy_prob_m4, 4u, 4u)
#undef EPM_VOCAB_GREEDY_PROB
