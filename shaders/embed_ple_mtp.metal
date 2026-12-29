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
    uint32_t row_off[4];       // per-lane flat row offset (used when has_cache & 0x20u)
    uint32_t lane_len[4];      // per-lane node count <= 8 (used when has_cache & 0x20u)
    uint32_t parent_packed[4]; // 4-bit parent[t] per node (0xF = root; used when has_cache & 0x20u)
};
static_assert(sizeof(EpmPleConvParams) == 80u, "EpmPleConvParams must be 80 bytes");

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
    // bit 4 (0x10) of has_cache selects direct per-lane caches (cache0=conv_cache_out, cache1..3),
    // bit 5 (0x20) enables tree + ragged verify using row_off/lane_len/parent_packed (0-ULP exact!),
    // bits 0..3 = per-lane has_conv_state, bits 8..11 = per-lane capture_spec into sci0..3.
    if ((p.has_cache & 0x10u) != 0u && K == 4u && DIL == 3u && L <= 8u && b < 4u) {
        if (t != 0u) return;
        const bool is_tree = (p.has_cache & 0x20u) != 0u;
        const uint lb = is_tree ? p.lane_len[b] : L;
        if (lb == 0u || lb > 8u) return;
        const size_t lane_norm_base = (is_tree ? size_t(p.row_off[b]) : (size_t(b) * size_t(L))) * Cs + size_t(c);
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

        if (is_tree) {
            const uint pp = p.parent_packed[b];
            ushort nt_arr[8];
            uint depth_arr[8];
            for (uint ti = 0u; ti < lb; ++ti) {
                const size_t n_idx = lane_norm_base + size_t(ti) * Cs;
                const ushort nt = norm1[n_idx];
                nt_arr[ti] = nt;
                if (cap_s) sci_p[size_t(ti) * Cs] = nt;
                const uint par = (pp != 0u) ? ((pp >> (ti * 4u)) & 0xFu) : ((ti == 0u) ? 0xFu : (ti - 1u));
                const uint dep = (par == 0xFu || par >= ti) ? 0u : (depth_arr[par] + 1u);
                depth_arr[ti] = dep;
                // Walk ancestors at distance 3 and 6 (for K=4, DIL=3: taps at -9, -6, -3, 0).
                uint cur = ti;
                uint anc3 = 0xFu, anc6 = 0xFu;
                if (dep >= 3u) {
                    for (uint s = 0u; s < 3u; ++s) cur = (pp != 0u) ? ((pp >> (cur * 4u)) & 0xFu) : (cur - 1u);
                    anc3 = cur;
                    if (dep >= 6u) {
                        for (uint s = 0u; s < 3u; ++s) cur = (pp != 0u) ? ((pp >> (cur * 4u)) & 0xFu) : (cur - 1u);
                        anc6 = cur;
                    }
                }
                const ushort t0 = st[dep];
                const ushort t1 = (dep < 6u) ? st[dep + 3u] : nt_arr[anc6];
                const ushort t2 = (dep < 3u) ? st[dep + 6u] : nt_arr[anc3];
                const float acc = q4_bf16_to_f32(t0) * w.x + q4_bf16_to_f32(t1) * w.y
                                + q4_bf16_to_f32(t2) * w.z + q4_bf16_to_f32(nt) * w.w;
                epm_ple_conv_store(h, gv, n_idx, acc, p.mode);
            }
            return;
        }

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
// 5a. qwen4_mtp_embed_and_norm (MTP Front-End Mega-Fusion)
// ============================================================================

struct alignas(16) EpmMtpEmbNormParams {
    uint32_t rows, vocab_size, dim, hc_count, ones_centered;
    float    eps;
    uint32_t _pad0, _pad1;
};
static_assert(sizeof(EpmMtpEmbNormParams) == 32u, "EpmMtpEmbNormParams must be 32 bytes");

// Fused Q8_g64 embed lookup + pre_fc_norm_embed + pre_fc_norm_hidden (0-ULP bit-exact).
// Grid = (2, rows, 1), TG = (256, 1, 1) (dim == 2048, hc_count == 4).
// Eliminates 2 dispatches + 1 barrier + embed_step DRAM round-trip per MTP step.
kernel void qwen4_mtp_embed_and_norm(
    const device int32_t*  tokens   [[buffer(0)]],
    const device uint32_t* emb_w    [[buffer(1)]],
    const device bfloat*   emb_s    [[buffer(2)]],
    const device bfloat*   emb_b    [[buffer(3)]],
    const device bfloat*   hidden   [[buffer(4)]],
    const device bfloat*   w_norm_e [[buffer(5)]],
    const device bfloat*   w_norm_h [[buffer(6)]],
    device bfloat*         norm_e   [[buffer(7)]],
    device bfloat*         norm_h   [[buffer(8)]],
    constant EpmMtpEmbNormParams& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.y;
    if (row >= p.rows) return;
    threadgroup float part[8];
    const uint D = p.dim;

    if (tg_pos.x == 0u) {
        const int32_t tok = tokens[row];
        float4 x0 = 0.0f, x1 = 0.0f;
        if (tok >= 0 && uint(tok) < p.vocab_size) {
            const size_t t = size_t(tok);
            const uint2 packed = reinterpret_cast<const device uint2*>(emb_w + t * size_t(D >> 2u))[tid];
            const size_t sb_idx = t * size_t(D >> 6u) + size_t(tid >> 3u);
            const float sc = q4_bf16_to_f32(reinterpret_cast<const device ushort*>(emb_s)[sb_idx]);
            const float bi = q4_bf16_to_f32(reinterpret_cast<const device ushort*>(emb_b)[sb_idx]);
            // Exact BF16 round-trip matches separate qwen4_embed_q8_g64_tile4 + qwen4_rmsnorm_bf16 at 0-ULP.
            x0 = q4_round_bf16x4(fma(float4(as_type<uchar4>(packed.x)), sc, bi));
            x1 = q4_round_bf16x4(fma(float4(as_type<uchar4>(packed.y)), sc, bi));
        }
        const float ss = epm_ss4(x0) + epm_ss4(x1);
        const uint4 w_raw = epm_ld_w8_safe(reinterpret_cast<const device uint2*>(w_norm_e), tid);
        const float inv = precise::rsqrt(epm_tg_sum(ss, part, lane, sg, 8u, 256u) / float(D) + p.eps);
        epm_rmsnorm_store8(reinterpret_cast<device uint4*>(norm_e + size_t(row) * size_t(D)), tid, x0, x1, w_raw, inv, p.ones_centered);
    } else {
        const uint sw = p.hc_count * D;
        const uint n_octs = sw >> 3u;
        const device uint4* x8 = reinterpret_cast<const device uint4*>(hidden + size_t(row) * size_t(sw));
        const device uint2* w4 = reinterpret_cast<const device uint2*>(w_norm_h);
        device uint4*       o8 = reinterpret_cast<device uint4*>(norm_h + size_t(row) * size_t(sw));
        uint4 x_raw[4];
        float4 ss4 = 0.0f;
        uint cnt = 0u;
        for (uint q = tid; q < n_octs; q += 256u) {
            const uint4 raw = x8[q];
            if (cnt < 4u) x_raw[cnt++] = raw;
            float4 lo, hi;
            q4_uint4_to_f32x2(raw, lo, hi);
            ss4 = fma(hi, hi, fma(lo, lo, ss4));
        }
        const float inv = precise::rsqrt(epm_tg_sum((ss4.x + ss4.y) + (ss4.z + ss4.w), part, lane, sg, 8u, 256u) / float(sw) + p.eps);
        uint idx = 0u;
        for (uint q = tid; q < n_octs; q += 256u) {
            float4 x0, x1;
            q4_uint4_to_f32x2((idx < 4u) ? x_raw[idx++] : x8[q], x0, x1);
            epm_rmsnorm_store8(o8, q, x0, x1, epm_ld_w8_safe(w4, q), inv, p.ones_centered);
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

// ============================================================================
// 8. Exact 0-ULP Block-Pruned MSB-4 + Canonical FP32 Q6 Refine Head (M = 1..16, K = 2048):
//    Load-time packer (`qwen4_head_pack_msb4_v2`): packs contiguous 1,152 B/row
//      ([0..1024) MSB-4 nibbles + [1024..1152) 32x half2(4*s, 1.5*s + b)) +
//      static row_stats[N] = float2(sqrt(s2), sqrt(b2)) (or negative sentinel if row_w_bad != 0).
//    Stage 0 (prep):   Cauchy-Schwarz L2 group bounds for BOTH Stage 1 MSB-4 and Stage 3 Q6 MMA.
//    Stage 1 (coarse): M=1..3  -> zero-shuffle half2 H16-QMV (`bp_qmv_m{1,2,3}`);
//                      M=4..16 -> Direct-Reg BK=128 BN=64 packed half2 FMA (`block_prune_m{8,16}`).
//    Stage 2 (filter): Single-TG 8-SG kernel (supports M=1..16): evaluates 4 exact FP32 Q6
//                      seeds/row -> row_glb[r], compacts union list (blk | (rmask << 16)).
//    Stage 3 (refine): Grid=(128, 1, 1) shared-weight canonical Q6 refine:
//                      - Sparse (cnt <= 128 or M < 4): exact FP32 multi-row dot.
//                      - Dense  (cnt > 128 and M >= 4): BK=128 BN=64 Q6 MMA screen + rigorous
//                        per-column mma_ub >= tg_thresh[r] contender rescore via canonical
//                        epm_head_q6_row_val -> 100% 0-ULP invariant across cnt=1..3880!
// ============================================================================

struct alignas(16) EpmBlockPruneParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t w_stride;
    uint32_t g_stride;
    uint32_t num_blocks;
    uint32_t refine_tgs;
    uint32_t mode_flags; // bit 0: H16-QMV mode (|x| <= 512); bit 1: PACKED_V2; bit 2: 2-level per-row survival
};
static_assert(sizeof(EpmBlockPruneParams) == 32u, "EpmBlockPruneParams must be 32 bytes");

constant uint EPM_HEAD_ROW_CAP = 65536u;

// Rigorous round-toward-+Inf FP32 -> FP16 upper bound (0-ULP fail-closed, MSL §7.4 FTZ-proof!):
// Guarantees float(result) >= v (or +Inf if NaN / > 65504), and never returns a non-zero FP16 subnormal.
static inline half epm_f32_to_half_ceil(float v) {
    const uint u = as_type<uint>(v);
    const uint mag = u & 0x7FFFFFFFu;
    if (mag > 0x477FE000u) {
        return (mag <= 0x7F800000u && (u & 0x80000000u) != 0u)
            ? as_type<half>(ushort(0xFBFFu)) : as_type<half>(ushort(0x7C00u));
    }
    half h = half(v);
    ushort hb = as_type<ushort>(h);
    if ((hb & 0x7FFFu) < 0x0400u) {
        return as_type<half>((mag == 0u || (u & 0x80000000u) != 0u) ? ushort(0x0000u) : ushort(0x0400u));
    }
    if (float(h) < v) {
        hb = ((hb & 0x8000u) != 0u) ? ((hb <= 0x8400u) ? ushort(0x0000u) : ushort(hb - 1u)) : ushort(hb + 1u);
        h = as_type<half>(hb);
    }
    return h;
}

static inline uint epm_f32_to_ordered_u32(float v) {
    const uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Zero-shuffle half2 SWAR unpack of 2 Q4 nibbles: lo = (0,4), hi = (1,5) (call on w >> 8u for (2,6),(3,7)).
static inline half2 epm_q4_lo2_h2(uint w) {
    return as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - 1024.0h;
}
static inline half2 epm_q4_hi2_h2(uint w) {
    return fma(as_type<half2>((w & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h);
}

// Zero-shuffle half2 SWAR unpack of 4 Q4 nibbles -> (0,4) and (1,5) (call on w >> 8u for (2,6),(3,7)).
static inline void epm_q4_unpack4_h2(uint w, thread half2& p_lo, thread half2& p_hi) {
    p_lo = epm_q4_lo2_h2(w);
    p_hi = epm_q4_hi2_h2(w);
}

// Zero-shuffle half2 SWAR unpack of 8 Q4 nibbles -> (0,4), (1,5), (2,6), (3,7).
static inline void epm_q4_unpack8_h2(
    uint w, thread half2& p04, thread half2& p15, thread half2& p26, thread half2& p37
) {
    epm_q4_unpack4_h2(w,       p04, p15);
    epm_q4_unpack4_h2(w >> 8u, p26, p37);
}

// Zero-shuffle half2 SWAR unpack of 8 Q4 nibbles -> (w0,w4,w1,w5), (w2,w6,w3,w7) matching pre-permuted x_h.
static inline void epm_q4_unpack8_noshuf(uint w, thread half4& q0, thread half4& q1) {
    half2 p04, p15, p26, p37;
    epm_q4_unpack8_h2(w, p04, p15, p26, p37);
    q0 = half4(p04, p15);
    q1 = half4(p26, p37);
}

// Load-time packer: builds contiguous 1,152 B/row (1,024 B MSB-4 nibbles + 128 B 32x half2(4*s, 1.5*s + b))
// and static row_stats[N] = float2(sqrt(s2), sqrt(b2)) (or float2(-1.0f, -1.0f) sentinel if any group is
// out-of-range / NaN / Inf / FP16-subnormal < 2^-14).
// Grid = (ceil(N / 4), 1, 1), TG = (128, 1, 1) (4 simdgroups, 1 SG = 32 lanes = 32 groups per row).
kernel void qwen4_head_pack_msb4_v2(
    const device uint32_t* w_q6      [[buffer(0)]],
    const device bfloat*   scales    [[buffer(1)]],
    const device bfloat*   biases    [[buffer(2)]],
    device uint32_t*       pack_out  [[buffer(3)]],
    device float2*         stats_out [[buffer(4)]],
    device atomic_uint*    bad_count [[buffer(5)]],
    constant uint4&        p         [[buffer(6)]], // (N, K=2048, w_stride=384, g_stride=32)
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint row = gid.x * 4u + sg;
    if (row >= p.x) return;

    const device uint32_t* w_row = w_q6 + ulong(row) * ulong(p.z);
    device uint32_t* dst_row     = pack_out + ulong(row) * 288ul;

    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        const uint blk16 = lane * 4u + c;
        const ulong src_i = ulong(blk16) * 3ul;
        const uint w0 = w_row[src_i], w1 = w_row[src_i + 1ul], w2 = w_row[src_i + 2ul];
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
        *reinterpret_cast<device uint2*>(dst_row + ulong(blk16) * 2ul) = uint2(p0, p1);
    }

    const ulong g_idx = ulong(row) * ulong(p.w) + ulong(lane);
    const ushort rs   = as_type<ushort>(scales[g_idx]);
    const ushort rb   = as_type<ushort>(biases[g_idx]);
    const ushort as_s = rs & 0x7FFFu;
    const ushort as_b = rb & 0x7FFFu;
    const float  sf   = as_type<float>(uint(rs) << 16u);
    const float  bf   = as_type<float>(uint(rb) << 16u);
    const float  sc_f = 4.0f * sf;
    const float  bi_f = fma(1.5f, sf, bf);
    const uint   as_bi = as_type<uint>(fabs(bi_f));

    // Reject overflow/Inf/NaN AND any nonzero FP16-subnormal (< 2^-14) in s, b, or 1.5*s + b.
    const uint bad_g = uint((as_s > 0x4440u) | (as_b > 0x467Au)
                          | ((as_s != 0u) & (as_s < 0x3880u))
                          | ((as_b != 0u) & (as_b < 0x3880u))
                          | ((as_bi != 0u) & (as_bi < 0x38800000u)));
    const half2 sb_h = (bad_g != 0u) ? half2(0.0h, 0.0h) : half2(half(sc_f), half(bi_f));
    reinterpret_cast<device half2*>(dst_row + 256ul)[lane] = sb_h;

    const float s2 = simd_sum(sf * sf);
    const float b2 = simd_sum(bf * bf);
    const bool  any_bad = simd_any(bad_g != 0u);
    if (lane == 0u) {
        stats_out[row] = any_bad ? float2(-1.0f, -1.0f) : float2(sqrt(s2), sqrt(b2));
        if (any_bad) atomic_fetch_add_explicit(bad_count, 1u, memory_order_relaxed);
    }
}

// Exact FP32 Q6 single-row dot product (1 simdgroup = 32 lanes, K = 2048).
static inline float epm_head_q6_row_val(
    const device bfloat* xr,
    const device uint32_t* w,
    const device bfloat* scales,
    const device bfloat* biases,
    uint row, ulong Kw, ulong Kg, uint K, uint lane
) {
    const device uint32_t* w_base = w + ulong(row) * Kw + ulong(lane) * 3ul;
    const device bfloat* s_p = scales + ulong(row) * Kg;
    const device bfloat* b_p = biases + ulong(row) * Kg;
    const uint lk = lane << 4u;
    float acc = 0.0f;
    for (uint k = 0u; k < K; k += 512u) {
        const uint g   = (k + lk) >> 6u;
        const ulong kw = ulong(k >> 4u) * 3ul;
        const uint q0 = w_base[kw], q1 = w_base[kw + 1ul], q2 = w_base[kw + 2ul];
        const float sc = float(s_p[g]), bi = float(b_p[g]);
        half4 w0, w1, w2, w3;
        q4_q6_unpack16_h4(q0, q1, q2, w0, w1, w2, w3);
        float4 x0, x1, x2, x3;
        q4_ld_bf16x8(xr + k + lk,      x0, x1);
        q4_ld_bf16x8(xr + k + lk + 8u, x2, x3);
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float  sx = (xs.x + xs.y) + (xs.z + xs.w);
        const float  d  = dot(x0, float4(w0)) + dot(x1, float4(w1)) + dot(x2, float4(w2)) + dot(x3, float4(w3));
        acc = fma(sc, d, fma(bi, sx, acc));
    }
    return float(bfloat(simd_sum(acc)));
}

// ============================================================================
// 7B. Split Contiguous+Dynamic MTP Shortlist Top-2 + Online-Softmax + Fused Top-8 Q6 Rescore:
//     - Scans contiguous [0..static_len) with zero indirection + scattered dyn_ids[0..dyn_len).
//     - PACKED_V2 inline half2(4*s, 1.5*s + b) (flags bit 0) avoids separate scale/bias reads.
//     - Emits (top1_id, top1_prob, top2_id, top2_prob) in one pass for both linear K-step chains
//       and zero-cost Top-2 Free-Sibling JointSeqTrees.
//     - Fused Top-8 exact FP32 Q6 rescore in Stage 2 (flags bit 1, 8 SGs in parallel, ~12 us)
//       eliminates MSB-4 argmax flips with zero extra dispatch or scratch.
// ============================================================================

struct alignas(16) EpmShortlistTop2Params {
    uint32_t M, N, K, w_stride;
    uint32_t g_stride, static_len, dyn_len, num_blocks;
    uint32_t flags, q6_w_stride, _pad0, _pad1;
};
static_assert(sizeof(EpmShortlistTop2Params) == 48u, "EpmShortlistTop2Params must be 48 bytes");

static inline void epm_top2_add(
    float v, int idx, thread float& v1, thread int& i1, thread float& v2, thread int& i2, thread float& sexp
) {
    if (idx < 0 || epm_isnan(v)) return;
    if (i1 < 0) { v1 = v; i1 = idx; sexp = 1.0f; return; }
    if (v > v1) {
        const float d = v1 - v;
        sexp = (d > -80.0f ? sexp * fast::exp(d) : 0.0f) + 1.0f;
        v2 = v1; i2 = i1; v1 = v; i1 = idx;
    } else {
        const float d = v - v1;
        sexp += (d > -80.0f ? fast::exp(d) : 0.0f);
        if (v == v1 && idx < i1) {
            v2 = v1; i2 = i1; i1 = idx;
        } else if (idx != i1 && epm_better(v, idx, v2, i2)) {
            v2 = v; i2 = idx;
        }
    }
}

static inline void epm_top2_merge(
    float av1, int ai1, float av2, int ai2, float asx,
    thread float& v1, thread int& i1, thread float& v2, thread int& i2, thread float& sexp
) {
    if (ai1 < 0 || epm_isnan(av1)) return;
    if (i1 < 0) { v1 = av1; i1 = ai1; v2 = av2; i2 = ai2; sexp = asx; return; }
    if (av1 > v1) {
        const float d = v1 - av1;
        sexp = (d > -80.0f ? sexp * fast::exp(d) : 0.0f) + asx;
        const float ov1 = v1; const int oi1 = i1;
        v1 = av1; i1 = ai1;
        if (ai2 != i1 && epm_better(av2, ai2, ov1, oi1)) { v2 = av2; i2 = ai2; }
        else if (oi1 != i1) { v2 = ov1; i2 = oi1; }
    } else {
        const float d = av1 - v1;
        sexp += (d > -80.0f ? asx * fast::exp(d) : 0.0f);
        if (av1 == v1 && ai1 < i1) {
            const float ov1 = v1; const int oi1 = i1;
            i1 = ai1;
            if (ai2 != i1 && epm_better(av2, ai2, ov1, oi1)) { v2 = av2; i2 = ai2; }
            else { v2 = ov1; i2 = oi1; }
        } else {
            if (ai1 != i1 && epm_better(av1, ai1, v2, i2)) { v2 = av1; i2 = ai1; }
            if (ai2 != i1 && epm_better(av2, ai2, v2, i2)) { v2 = av2; i2 = ai2; }
        }
    }
}

template <uint BITS, uint M>
kernel void qwen4_shortlist_top2_prob(
    const device bfloat*   x         [[buffer(0)]],
    const device uint32_t* w         [[buffer(1)]],
    const device bfloat*   scales    [[buffer(2)]],
    const device bfloat*   biases    [[buffer(3)]],
    const device uint32_t* dyn_ids   [[buffer(4)]],
    device float*          part_v1   [[buffer(5)]],
    device int32_t*        part_i1   [[buffer(6)]],
    device float*          part_v2   [[buffer(7)]],
    device int32_t*        part_i2   [[buffer(8)]],
    device float*          part_sum  [[buffer(9)]],
    constant EpmShortlistTop2Params& p [[buffer(10)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (group.x >= p.num_blocks) return;

    constexpr uint NSG   = 4u;
    constexpr uint PAIRS = (BITS == 6u) ? 2u : 1u;
    constexpr uint RPS   = PAIRS * 2u;
    constexpr ulong WORDS = (BITS == 4u) ? 2ul : 3ul;
    const bool inline_sb = (BITS == 4u) && ((p.flags & 1u) != 0u);
    const uint tot_len = p.static_len + p.dyn_len;
    const uint first = group.x * (NSG * RPS) + sg * RPS;
    const ulong Kw = ulong(p.w_stride);
    const ulong Kg = ulong(p.g_stride);

    threadgroup float vs1[M][NSG], vs2[M][NSG], ss[M][NSG];
    threadgroup int   is1[M][NSG], is2[M][NSG];

    float bv1[M], bv2[M], bsx[M];
    int   bi1[M], bi2[M];
    #pragma unroll
    for (uint r = 0u; r < M; ++r) { bv1[r] = 0.0f; bi1[r] = -1; bv2[r] = 0.0f; bi2[r] = -1; bsx[r] = 0.0f; }

    for (uint pi = 0u; pi < PAIRS; ++pi) {
        const uint idx_a = first + pi * 2u;
        if (idx_a >= tot_len) break;
        const uint raw_a = (idx_a < p.static_len) ? idx_a : dyn_ids[idx_a - p.static_len];
        const bool ok_a  = (raw_a < p.N);
        const uint row_a = ok_a ? raw_a : 0u;

        const uint idx_c = idx_a + 1u;
        const bool has_c = (idx_c < tot_len);
        const uint raw_c = has_c ? ((idx_c < p.static_len) ? idx_c : dyn_ids[idx_c - p.static_len]) : row_a;
        const bool ok_c  = has_c && (raw_c < p.N);
        const uint row_c = ok_c ? raw_c : row_a;

        const device uint32_t* wa_row = w + ulong(row_a) * Kw;
        const device uint32_t* wc_row = w + ulong(row_c) * Kw;
        const device half2* sba_in = reinterpret_cast<const device half2*>(wa_row + ulong(p.K >> 3u));
        const device half2* sbc_in = reinterpret_cast<const device half2*>(wc_row + ulong(p.K >> 3u));
        const device bfloat* sa_p = scales + ulong(row_a) * Kg;
        const device bfloat* ba_p = biases + ulong(row_a) * Kg;
        const device bfloat* sc_p = scales + ulong(row_c) * Kg;
        const device bfloat* bc_p = biases + ulong(row_c) * Kg;

        float a[M] = {}, c[M] = {};
        const uint lk = lane << 4u;
        const device uint32_t* wa_base = wa_row + ulong(lane) * WORDS;
        const device uint32_t* wc_base = wc_row + ulong(lane) * WORDS;
        for (uint k = 0u; k < p.K; k += 512u) {
            if (k + lk >= p.K) break;
            const uint g   = (k + lk) >> 6u;
            const ulong kw = ulong(k >> 4u) * WORDS;
            uint2 pwa4, pwc4;
            uint qa0, qa1, qa2, qc0, qc1, qc2;
            if (BITS == 4u) {
                pwa4 = *reinterpret_cast<const device uint2*>(wa_base + kw);
                pwc4 = *reinterpret_cast<const device uint2*>(wc_base + kw);
            } else {
                qa0 = wa_base[kw]; qa1 = wa_base[kw + 1ul]; qa2 = wa_base[kw + 2ul];
                qc0 = wc_base[kw]; qc1 = wc_base[kw + 1ul]; qc2 = wc_base[kw + 2ul];
            }
            float sa, ba, sc, bc;
            if (inline_sb) {
                const half2 sba = sba_in[g];
                const half2 sbc = sbc_in[g];
                sa = float(sba.x); ba = float(sba.y);
                sc = float(sbc.x); bc = float(sbc.y);
            } else {
                const float sa_raw = float(sa_p[g]), ba_raw = float(ba_p[g]);
                const float sc_raw = float(sc_p[g]), bc_raw = float(bc_p[g]);
                sa = (BITS == 4u) ? (4.0f * sa_raw) : sa_raw;
                ba = (BITS == 4u) ? fma(1.5f, sa_raw, ba_raw) : ba_raw;
                sc = (BITS == 4u) ? (4.0f * sc_raw) : sc_raw;
                bc = (BITS == 4u) ? fma(1.5f, sc_raw, bc_raw) : bc_raw;
            }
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
                if (ok_a) epm_top2_add(av, int(row_a), bv1[r], bi1[r], bv2[r], bi2[r], bsx[r]);
                if (ok_c) epm_top2_add(cv, int(row_c), bv1[r], bi1[r], bv2[r], bi2[r], bsx[r]);
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < M; ++r) {
            vs1[r][sg] = bv1[r]; is1[r][sg] = bi1[r];
            vs2[r][sg] = bv2[r]; is2[r][sg] = bi2[r];
            ss[r][sg]  = bsx[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float v1 = 0.0f, v2 = 0.0f, sx = 0.0f;
        int   i1 = -1,   i2 = -1;
        #pragma unroll
        for (uint s = 0u; s < NSG; ++s) {
            epm_top2_merge(vs1[lane][s], is1[lane][s], vs2[lane][s], is2[lane][s], ss[lane][s], v1, i1, v2, i2, sx);
        }
        const uint idx = lane * p.num_blocks + group.x;
        part_v1[idx]  = (i1 >= 0) ? v1 : epm_neg_inf();
        part_i1[idx]  = i1;
        part_v2[idx]  = (i2 >= 0) ? v2 : epm_neg_inf();
        part_i2[idx]  = i2;
        part_sum[idx] = sx;
    }
}

#define EPM_SHORTLIST_TOP2_PROB(NAME, BITS, M) \
    template [[host_name(#NAME)]] kernel void qwen4_shortlist_top2_prob<BITS, M>( \
        const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, device float*, device int32_t*, device float*, device int32_t*, device float*, \
        constant EpmShortlistTop2Params&, uint3, uint, uint);
EPM_SHORTLIST_TOP2_PROB(qwen4_q6_shortlist_top2_prob_m1,   6u, 1u)
EPM_SHORTLIST_TOP2_PROB(qwen4_q6_shortlist_top2_prob_m2,   6u, 2u)
EPM_SHORTLIST_TOP2_PROB(qwen4_q6_shortlist_top2_prob_m3,   6u, 3u)
EPM_SHORTLIST_TOP2_PROB(qwen4_q6_shortlist_top2_prob_m4,   6u, 4u)
EPM_SHORTLIST_TOP2_PROB(qwen4_msb4_shortlist_top2_prob_m1, 4u, 1u)
EPM_SHORTLIST_TOP2_PROB(qwen4_msb4_shortlist_top2_prob_m2, 4u, 2u)
EPM_SHORTLIST_TOP2_PROB(qwen4_msb4_shortlist_top2_prob_m3, 4u, 3u)
EPM_SHORTLIST_TOP2_PROB(qwen4_msb4_shortlist_top2_prob_m4, 4u, 4u)
#undef EPM_SHORTLIST_TOP2_PROB

// Zero-shuffle half2 H16-TG MTP Shortlist Top-2 Stage 1 (PACKED_V2 inline sb, K = 2048, M = 1..4):
//   - TG = (256, 1, 1) (8 SGs x 32 rows/SG = 256 rows/TG; each SG emits its own 32-row Top-2 directly
//     -> zero final TG barrier, 4x fewer blocks than legacy 8 rows/TG, and 16 Top-8 Q6 rescore candidates
//     across the hot [0..255] high-frequency token slice!).
//   - Lean register footprint (maxThr = 832 @ M=2 -> 3 TGs/core, 54–55.7 GB/s!) with dynamic per-row
//     rescaling stored in TG SRAM when max|x| > 256 (zero FP16 overflow for any finite x).
template <uint M>
kernel void qwen4_msb4_shortlist_top2_h16(
    const device bfloat*   x         [[buffer(0)]],
    const device uint32_t* w         [[buffer(1)]],
    const device uint32_t* dyn_ids   [[buffer(2)]],
    device float*          part_v1   [[buffer(3)]],
    device int32_t*        part_i1   [[buffer(4)]],
    device float*          part_v2   [[buffer(5)]],
    device int32_t*        part_i2   [[buffer(6)]],
    device float*          part_sum  [[buffer(7)]],
    constant EpmShortlistTop2Params& p [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint NSG = 8u;
    const uint n_tg = (p.num_blocks + NSG - 1u) / NSG;
    if (group.x >= n_tg) return;
    const uint tid = sg * 32u + lane;

    alignas(16) threadgroup half4 x_h[M * 512u];
    threadgroup float sx_tg[M * 32u];
    threadgroup float rmax_tg[M][NSG];
    threadgroup float tg_rscale[M];

    // Cooperative 1-shot load & pre-permute [0..7] -> (0,4,1,5), (2,6,3,7) + group sx + dynamic rescaling.
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < M; ++r) {
        float4 f0, f1;
        q4_ld_bf16x8(x + ulong(r) * 2048ul + ulong(tid) * 8ul, f0, f1);
        const float4 a0 = fabs(f0), a1 = fabs(f1);
        const float4 am = max(a0, a1);
        const uint4  u0 = as_type<uint4>(a0), u1 = as_type<uint4>(a1);
        const bool   has_nf = (u0.x >= 0x7F800000u) || (u0.y >= 0x7F800000u) || (u0.z >= 0x7F800000u) || (u0.w >= 0x7F800000u)
                            || (u1.x >= 0x7F800000u) || (u1.y >= 0x7F800000u) || (u1.z >= 0x7F800000u) || (u1.w >= 0x7F800000u);
        float lmax = simd_max(has_nf ? as_type<float>(0x7F800000u) : max(max(am.x, am.y), max(am.z, am.w)));
        if (lane == 0u) rmax_tg[r][sg] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rmax = max(max(max(rmax_tg[r][0], rmax_tg[r][1]), max(rmax_tg[r][2], rmax_tg[r][3])),
                               max(max(rmax_tg[r][4], rmax_tg[r][5]), max(rmax_tg[r][6], rmax_tg[r][7])));
        const bool finite_ok = (as_type<uint>(rmax) & 0x7F800000u) < 0x7F800000u;
        const float sc = (finite_ok && rmax > 256.0f) ? (rmax * 0.00390625f) : 1.0f;
        const float inv_sc = finite_ok ? (1.0f / sc) : 0.0f;
        if (tid == 0u) tg_rscale[r] = finite_ok ? sc : as_type<float>(0x7FC00000u);

        const half4 h0 = half4(f0 * inv_sc);
        const half4 h1 = half4(f1 * inv_sc);
        x_h[r * 512u + tid * 2u + 0u] = half4(h0.x, h1.x, h0.y, h1.y);
        x_h[r * 512u + tid * 2u + 1u] = half4(h0.z, h1.z, h0.w, h1.w);
        const float4 s4 = float4(h0) + float4(h1);
        float sv = (s4.x + s4.y) + (s4.z + s4.w);
        sv += simd_shuffle_xor(sv, ushort(1u));
        sv += simd_shuffle_xor(sv, ushort(2u));
        sv += simd_shuffle_xor(sv, ushort(4u));
        if ((lane & 7u) == 0u) sx_tg[r * 32u + (tid >> 3u)] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tot_len = p.static_len + p.dyn_len;
    const bool grp_lead = (lane & 3u) == 0u;
    const uint lk = lane << 4u;
    const device uint2* w_u2 = reinterpret_cast<const device uint2*>(w);

    float bv1[M], bv2[M], bsx[M];
    int   bi1[M], bi2[M];
    #pragma unroll
    for (uint r = 0u; r < M; ++r) { bv1[r] = 0.0f; bi1[r] = -1; bv2[r] = 0.0f; bi2[r] = -1; bsx[r] = 0.0f; }

    for (uint base = group.x * 256u + sg * 32u; base < tot_len; base += n_tg * 256u) {
        const uint lim = min(base + 32u, tot_len);
        for (uint idx_a = base; idx_a < lim; idx_a += 2u) {
            const uint raw_a = (idx_a < p.static_len) ? idx_a : dyn_ids[idx_a - p.static_len];
            const bool ok_a  = (raw_a < p.N);
            const uint row_a = ok_a ? raw_a : 0u;

            const uint idx_c = idx_a + 1u;
            const bool has_c = (idx_c < lim);
            const uint raw_c = has_c ? ((idx_c < p.static_len) ? idx_c : dyn_ids[idx_c - p.static_len]) : row_a;
            const bool ok_c  = has_c && (raw_c < p.N);
            const uint row_c = ok_c ? raw_c : row_a;

            const device uint2* wr0 = w_u2 + ulong(row_a) * 144ul;
            const device uint2* wr1 = w_u2 + ulong(row_c) * 144ul;
            float a0[M] = {}, a1[M] = {};
            for (uint k = 0u; k < 2048u; k += 512u) {
                const uint g   = (k + lk) >> 6u;
                const uint wbi = (k + lk) >> 4u;
                const uint2 pw0 = wr0[wbi], pw1 = wr1[wbi];
                const half2 hsb0 = reinterpret_cast<const device half2*>(wr0 + 128ul)[g];
                const half2 hsb1 = reinterpret_cast<const device half2*>(wr1 + 128ul)[g];
                const float sc0 = float(hsb0.x), bi0 = float(hsb0.y);
                const float sc1 = float(hsb1.x), bi1_f = float(hsb1.y);
                half4 q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
                epm_q4_unpack8_noshuf(pw0.x, q0_0, q0_1); epm_q4_unpack8_noshuf(pw0.y, q0_2, q0_3);
                epm_q4_unpack8_noshuf(pw1.x, q1_0, q1_1); epm_q4_unpack8_noshuf(pw1.y, q1_2, q1_3);
                const uint xq = (k + lk) >> 2u;
                #pragma unroll
                for (uint r = 0u; r < M; ++r) {
                    const threadgroup half4* xr = x_h + r * 512u + xq;
                    const half4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
                    const half4 h0 = fma(x0, q0_0, fma(x1, q0_1, fma(x2, q0_2, x3 * q0_3)));
                    const half4 h1 = fma(x0, q1_0, fma(x1, q1_1, fma(x2, q1_2, x3 * q1_3)));
                    a0[r] = fma(sc0, (float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w)), a0[r]);
                    a1[r] = fma(sc1, (float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w)), a1[r]);
                    if (grp_lead) {
                        const float sx = sx_tg[r * 32u + g];
                        a0[r] = fma(bi0,   sx, a0[r]);
                        a1[r] = fma(bi1_f, sx, a1[r]);
                    }
                }
            }
            #pragma unroll
            for (uint r = 0u; r < M; ++r) {
                const float rs = tg_rscale[r];
                const float av = float(bfloat(simd_sum(a0[r]) * rs));
                const float cv = float(bfloat(simd_sum(a1[r]) * rs));
                if (lane == 0u) {
                    if (ok_a) epm_top2_add(av, int(row_a), bv1[r], bi1[r], bv2[r], bi2[r], bsx[r]);
                    if (ok_c) epm_top2_add(cv, int(row_c), bv1[r], bi1[r], bv2[r], bi2[r], bsx[r]);
                }
            }
        }
    }

    if (lane == 0u) {
        const uint blk = group.x * NSG + sg;
        if (blk < p.num_blocks) {
            #pragma unroll
            for (uint r = 0u; r < M; ++r) {
                const uint idx = r * p.num_blocks + blk;
                part_v1[idx]  = (bi1[r] >= 0) ? bv1[r] : epm_neg_inf();
                part_i1[idx]  = bi1[r];
                part_v2[idx]  = (bi2[r] >= 0) ? bv2[r] : epm_neg_inf();
                part_i2[idx]  = bi2[r];
                part_sum[idx] = bsx[r];
            }
        }
    }
}

#define EPM_SHORTLIST_TOP2_H16(NAME, M) \
    template [[host_name(#NAME)]] kernel void qwen4_msb4_shortlist_top2_h16<M>( \
        const device bfloat*, const device uint32_t*, const device uint32_t*, \
        device float*, device int32_t*, device float*, device int32_t*, device float*, \
        constant EpmShortlistTop2Params&, uint3, uint, uint);
EPM_SHORTLIST_TOP2_H16(qwen4_msb4_shortlist_top2_h16_m1, 1u)
EPM_SHORTLIST_TOP2_H16(qwen4_msb4_shortlist_top2_h16_m2, 2u)
EPM_SHORTLIST_TOP2_H16(qwen4_msb4_shortlist_top2_h16_m3, 3u)
EPM_SHORTLIST_TOP2_H16(qwen4_msb4_shortlist_top2_h16_m4, 4u)
#undef EPM_SHORTLIST_TOP2_H16

// Stage 2: Reduces shortlist blocks (TG=256 = 8 SGs, Grid=(1, M, 1)) and, when flags bit 1 is set,
// rescores the global Top-8 distinct candidates in parallel with exact FP32 Q6 (1 row/SG, ~12 us).
kernel void qwen4_shortlist_top2_stage2(
    const device float*    part_v1  [[buffer(0)]],
    const device int32_t*  part_i1  [[buffer(1)]],
    const device float*    part_v2  [[buffer(2)]],
    const device int32_t*  part_i2  [[buffer(3)]],
    const device float*    part_sum [[buffer(4)]],
    const device bfloat*   x        [[buffer(5)]],
    const device uint32_t* w_q6     [[buffer(6)]],
    const device bfloat*   scales   [[buffer(7)]],
    const device bfloat*   biases   [[buffer(8)]],
    device int32_t*        out_i1   [[buffer(9)]],
    device float*          out_p1   [[buffer(10)]],
    device int32_t*        out_i2   [[buffer(11)]],
    device float*          out_p2   [[buffer(12)]],
    constant EpmShortlistTop2Params& p [[buffer(13)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]],
    uint sg      [[simdgroup_index_in_threadgroup]]
) {
    const uint b = tg_pos.y;
    if (b >= p.M) return;
    const uint nb = p.num_blocks;
    const uint off = b * nb;
    const bool do_rescore = (p.flags & 2u) != 0u;
    const bool write_probs = (p.flags & 4u) != 0u;

    float v1 = epm_neg_inf(), v2 = epm_neg_inf(), sx = 0.0f;
    int   i1 = -1,            i2 = -1;
    if (nb <= 256u) {
        if (tid < nb) {
            const uint k = off + tid;
            const int ci1 = part_i1[k];
            const float cv1 = part_v1[k];
            if (ci1 >= 0 && !epm_isnan(cv1)) {
                v1 = cv1; i1 = ci1;
                v2 = part_v2[k]; i2 = part_i2[k];
                sx = part_sum[k];
            }
        }
    } else {
        for (uint i = tid; i < nb; i += 256u) {
            epm_top2_merge(part_v1[off + i], part_i1[off + i], part_v2[off + i], part_i2[off + i], part_sum[off + i], v1, i1, v2, i2, sx);
        }
    }

    // Extract per-SG top-4 candidates (for exact Top-8 Q6 rescore) BEFORE destroying per-lane v1/v2.
    threadgroup float sg_cv[8][4], tv1[8], tv2[8], tsx[8];
    threadgroup int   sg_ci[8][4], ti1[8], ti2[8];
    if (do_rescore) {
        float lv1 = v1, lv2 = v2;
        int   li1 = i1, li2 = i2;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            float bv = lv1; int bi = li1;
            if (epm_better(lv2, li2, bv, bi)) { bv = lv2; bi = li2; }
            epm_simd_argmax_t(bv, bi);
            const int win_i = simd_broadcast_first(bi);
            if (lane == 0u) { sg_cv[sg][k] = bv; sg_ci[sg][k] = bi; }
            if (win_i >= 0) {
                if (li1 == win_i) { li1 = -1; lv1 = epm_neg_inf(); }
                if (li2 == win_i) { li2 = -1; lv2 = epm_neg_inf(); }
            }
        }
    }

    #pragma unroll
    for (uint sh = 16u; sh > 0u; sh >>= 1u) {
        epm_top2_merge(
            simd_shuffle_down(v1, sh), simd_shuffle_down(i1, sh),
            simd_shuffle_down(v2, sh), simd_shuffle_down(i2, sh),
            simd_shuffle_down(sx, sh), v1, i1, v2, i2, sx
        );
    }
    if (lane == 0u) { tv1[sg] = v1; ti1[sg] = i1; tv2[sg] = v2; ti2[sg] = i2; tsx[sg] = sx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup int   cand_i[8];
    threadgroup float cand_mv[8], cand_qv[8];
    threadgroup float tg_raw_v1, tg_raw_sx;
    threadgroup uint  tg_ncand;

    if (sg == 0u && lane == 0u) {
        float fv1 = epm_neg_inf(), fv2 = epm_neg_inf(), fsx = 0.0f;
        int   fi1 = -1,            fi2 = -1;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            epm_top2_merge(tv1[s], ti1[s], tv2[s], ti2[s], tsx[s], fv1, fi1, fv2, fi2, fsx);
        }
        tg_raw_v1 = fv1;
        tg_raw_sx = fsx;

        if (!do_rescore) {
            out_i1[b] = (fi1 >= 0) ? fi1 : 0;
            if (write_probs) {
                out_p1[b] = (fi1 >= 0 && fsx > 0.0f) ? (1.0f / fsx) : 0.0f;
                out_i2[b] = (fi2 >= 0) ? fi2 : out_i1[b];
                const float d2 = (fi2 >= 0 && fi1 >= 0) ? (fv2 - fv1) : -100.0f;
                out_p2[b] = (fi2 >= 0 && fsx > 0.0f && d2 > -80.0f) ? (fast::exp(d2) / fsx) : 0.0f;
            }
            tg_ncand = 0u;
        } else {
            uint nc = 0u;
            for (uint k = 0u; k < 8u; ++k) {
                float bv = epm_neg_inf(); int bi = -1;
                for (uint s = 0u; s < 8u; ++s) {
                    for (uint j = 0u; j < 4u; ++j) {
                        const int ci = sg_ci[s][j];
                        if (ci < 0) continue;
                        bool dup = false;
                        for (uint c = 0u; c < nc; ++c) if (cand_i[c] == ci) { dup = true; break; }
                        if (!dup && epm_better(sg_cv[s][j], ci, bv, bi)) { bv = sg_cv[s][j]; bi = ci; }
                    }
                }
                if (bi < 0) break;
                cand_i[nc] = bi;
                cand_mv[nc] = bv;
                nc += 1u;
            }
            for (uint c = nc; c < 8u; ++c) { cand_i[c] = -1; cand_mv[c] = epm_neg_inf(); }
            tg_ncand = nc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!do_rescore) return;

    const uint nc = tg_ncand;
    if (sg < nc && cand_i[sg] >= 0 && uint(cand_i[sg]) < p.N) {
        const float qv = epm_head_q6_row_val(
            x + ulong(b) * ulong(p.K), w_q6, scales, biases,
            uint(cand_i[sg]), ulong(p.q6_w_stride), ulong(p.g_stride), p.K, lane
        );
        if (lane == 0u) cand_qv[sg] = qv;
    } else if (lane == 0u) {
        cand_qv[sg] = epm_neg_inf();
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float fq1 = epm_neg_inf(), fq2 = epm_neg_inf();
        int   fi1 = -1,            fi2 = -1;
        for (uint c = 0u; c < nc; ++c) {
            const float qv = cand_qv[c]; const int ci = cand_i[c];
            if (epm_better(qv, ci, fq1, fi1)) { fq2 = fq1; fi2 = fi1; fq1 = qv; fi1 = ci; }
            else if (ci != fi1 && epm_better(qv, ci, fq2, fi2)) { fq2 = qv; fi2 = ci; }
        }
        out_i1[b] = (fi1 >= 0) ? fi1 : 0;
        if (write_probs) {
            float s_cand_old = 0.0f;
            const float rv1 = tg_raw_v1;
            for (uint c = 0u; c < nc; ++c) {
                const float dm = cand_mv[c] - rv1;
                if (dm > -80.0f && dm < 80.0f) s_cand_old += fast::exp(dm);
            }
            const float s_rest = max(0.0f, tg_raw_sx - s_cand_old);
            const float d_sh = rv1 - fq1;
            float z_new = (d_sh > -80.0f && d_sh < 80.0f) ? (s_rest * fast::exp(d_sh)) : ((d_sh >= 80.0f && s_rest > 0.0f) ? 1e30f : 0.0f);
            for (uint c = 0u; c < nc; ++c) {
                const float dq = cand_qv[c] - fq1;
                if (dq > -80.0f && dq < 80.0f) z_new += fast::exp(dq);
            }
            out_p1[b] = (fi1 >= 0 && z_new > 0.0f) ? (1.0f / z_new) : 0.0f;
            out_i2[b] = (fi2 >= 0) ? fi2 : out_i1[b];
            const float d2 = (fi2 >= 0 && fi1 >= 0) ? (fq2 - fq1) : -100.0f;
            out_p2[b] = (fi2 >= 0 && z_new > 0.0f && d2 > -80.0f) ? (fast::exp(d2) / z_new) : 0.0f;
        }
    }
}

// Stage 0: Grid = (1, M, 1), TG = (32, 1, 1) (1 simdgroup/row, 1 lane per 64-elem group).
kernel void qwen4_head_prep_x_msb4_m8(
    const device bfloat*     x          [[buffer(0)]],
    device half*             x_h_out    [[buffer(1)]],
    device float*            sx_out     [[buffer(2)]],
    device float2*           cs_l2_out  [[buffer(3)]],
    device float*            guard_out  [[buffer(4)]],
    device uint32_t*         surv_count [[buffer(5)]],
    constant EpmBlockPruneParams& p     [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint r = tgid.y;
    if (r >= p.M) return;
    if (r == 0u && lane == 0u) {
        surv_count[0] = 0u;
        if ((p.mode_flags & 4u) != 0u) surv_count[1] = 0u;
    }

    const bool qmv_mode = (p.mode_flags & 1u) != 0u;
    const uint max_bits = qmv_mode ? 0x44000000u : 0x477FE000u; // 512.0f for H16-QMV, 65504.0f for MMA
    const ulong base_off = ulong(r) * 2048ul + ulong(lane) * 64ul;
    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + base_off);
    device half4*         xh = reinterpret_cast<device half4*>(x_h_out + base_off);
    float sx = 0.0f, ax = 0.0f, ftz_ax = 0.0f;
    uint bad_lane = 0u, bad_mma_lane = 0u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float4 f0 = float4(xr[i * 2u + 0u]);
        const float4 f1 = float4(xr[i * 2u + 1u]);
        const float4 a0 = fabs(f0), a1 = fabs(f1);
        const uint4 u0 = as_type<uint4>(a0), u1 = as_type<uint4>(a1);
        bad_lane |= uint((u0.x > max_bits) | (u0.y > max_bits) | (u0.z > max_bits) | (u0.w > max_bits)
                       | (u1.x > max_bits) | (u1.y > max_bits) | (u1.z > max_bits) | (u1.w > max_bits));
        bad_mma_lane |= uint((u0.x > 0x477FE000u) | (u0.y > 0x477FE000u) | (u0.z > 0x477FE000u) | (u0.w > 0x477FE000u)
                           | (u1.x > 0x477FE000u) | (u1.y > 0x477FE000u) | (u1.z > 0x477FE000u) | (u1.w > 0x477FE000u));
        // Bound hypothetical MSL §7.4 FP16 FTZ (|x| < 2^-14 = 0x38800000u) without false-failing normal hidden states!
        ftz_ax += ((u0.x < 0x38800000u) ? a0.x : 0.0f) + ((u0.y < 0x38800000u) ? a0.y : 0.0f)
                + ((u0.z < 0x38800000u) ? a0.z : 0.0f) + ((u0.w < 0x38800000u) ? a0.w : 0.0f)
                + ((u1.x < 0x38800000u) ? a1.x : 0.0f) + ((u1.y < 0x38800000u) ? a1.y : 0.0f)
                + ((u1.z < 0x38800000u) ? a1.z : 0.0f) + ((u1.w < 0x38800000u) ? a1.w : 0.0f);
        if (qmv_mode) {
            const half4 h0 = half4(clamp(f0, -512.0f, 512.0f));
            const half4 h1 = half4(clamp(f1, -512.0f, 512.0f));
            // Pre-permute [0..7] -> (0,4,1,5), (2,6,3,7) for zero-shuffle half2 Q4 unpack!
            xh[i * 2u + 0u] = half4(h0.x, h1.x, h0.y, h1.y);
            xh[i * 2u + 1u] = half4(h0.z, h1.z, h0.w, h1.w);
            const float4 hf0 = float4(h0), hf1 = float4(h1);
            sx += ((hf0.x + hf0.y) + (hf0.z + hf0.w)) + ((hf1.x + hf1.y) + (hf1.z + hf1.w));
        }
        ax += ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
    }
    bad_lane     |= uint(ax > 0.0f && as_type<uint>(ax) < 0x38800000u);
    bad_mma_lane |= uint(ax > 0.0f && as_type<uint>(ax) < 0x38800000u);
    if (qmv_mode) sx_out[ulong(r) * 32ul + ulong(lane)] = sx;

    // Stage 1 MSB-4 Cauchy-Schwarz bounds (1.60 covers 1.5 truncation + half2 FMA + half x rounding).
    const float es_c = qmv_mode ? 1.65f : 1.60f;
    const float es_g = fma(62.0f, ftz_ax, fma(es_c, ax, 5.0e-4f));
    const float eb_g = fma(1.0f,  ftz_ax, fma(0.002f, ax, 1.0e-5f));
    const float es2  = simd_sum(es_g * es_g);
    const float eb2  = simd_sum(eb_g * eb_g);

    // Stage 3 Path B Q6 MMA Cauchy-Schwarz bounds (bounds FP16 w/x rounding + FTZ vs canonical FP32).
    const float mes_g = (ax == 0.0f) ? 0.0f : fma(64.0f, ftz_ax, fma(0.065f, ax, 5.0e-4f));
    const float meb_g = (ax == 0.0f) ? 0.0f : fma(1.05f, ftz_ax, fma(0.0012f, ax, 1.0e-5f));
    const float mes2  = simd_sum(mes_g * mes_g);
    const float meb2  = simd_sum(meb_g * meb_g);

    const float tot_ax      = simd_sum(ax);
    const bool  any_bad     = simd_any(bad_lane != 0u)     || (as_type<uint>(tot_ax) >= 0x4F000000u);
    const bool  any_bad_mma = simd_any(bad_mma_lane != 0u) || (as_type<uint>(tot_ax) >= 0x4F000000u);
    if (lane == 0u) {
        cs_l2_out[r]       = float2(sqrt(es2), sqrt(eb2));
        guard_out[r]       = any_bad ? as_type<float>(0x7F800000u) : fma(tot_ax, 2.0e-6f, 2.0e-4f);
        cs_l2_out[p.M + r] = float2(sqrt(mes2), sqrt(meb2));
        guard_out[p.M + r] = any_bad_mma ? as_type<float>(0x7F800000u) : ((tot_ax == 0.0f) ? 0.0f : fma(tot_ax, 6.5e-5f, 2.0e-4f));
    }
}

// Stage 1B (M = 4..8): 2-SG TG=(64,1,1) TN=4 BN=64 BK=128 PACKED_V2 MSB-4 block pruner!
// Sharing 1 simdgroup_load(xf) across 4 accumulators + 64-bit uint2 loads + 2-SG half barrier
// fan-in hits 12 TGs/core (maxThr=768) and 49.9 GB/s (5.73 ms @ 248k, -1.09 ms vs baseline).
// Grid = (ceil(N / 64), 1, 1), TG = (64, 1, 1).
kernel void qwen4_head_msb4_block_prune_m8(
    const device bfloat*   x          [[buffer(0)]],
    const device uint32_t* w_msb4     [[buffer(1)]],
    const device float2*   row_stats  [[buffer(2)]],
    const device bfloat*   biases     [[buffer(3)]],
    const device float2*   cs_l2      [[buffer(4)]],
    const device float*    guard      [[buffer(5)]],
    device float*          block_ub   [[buffer(6)]],
    device uint32_t*       block_mkey [[buffer(7)]],
    device half*           row_ub_f16 [[buffer(8)]],
    constant EpmBlockPruneParams& p   [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    (void)biases;
    constexpr uint BN = 64u, BK = 128u, BK_PAD = 136u;
    alignas(16) threadgroup half xs[8u * BK_PAD]; // 2,176 B -> 12 TGs/core at TG=64!

    const uint M = min(p.M, 8u);
    if (gid.x >= p.num_blocks || gid.x * BN >= p.N || M == 0u || p.K != 2048u) return;

    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);

    const device uint2* w_row0;
    uint s1, s2, s3;
    {
        const uint sm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
        const uint gn0 = gid.x * BN + sg * 32u + sm;
        const uint g0  = min(gn0,       p.N - 1u);
        const uint g1  = min(gn0 +  8u, p.N - 1u);
        const uint g2  = min(gn0 + 16u, p.N - 1u);
        const uint g3  = min(gn0 + 24u, p.N - 1u);
        w_row0 = reinterpret_cast<const device uint2*>(w_msb4 + ulong(g0) * 288ul);
        s1 = (g1 - g0) * 144u;
        s2 = (g2 - g0) * 144u;
        s3 = (g3 - g0) * 144u;
    }

    const uint tid = sg * 32u + lane;
    const uint xr0 = tid >> 4u, xr1 = xr0 + 4u, xc = (tid & 15u) << 3u;
    const uint xco = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
    const uint xm0 = (xr0 < M) ? 0xFFFFFFFFu : 0u;
    const uint xm1 = (xr1 < M) ? 0xFFFFFFFFu : 0u;
    const uint r0_c = min(xr0, M - 1u), r1_c = min(xr1, M - 1u);
    const device uint4* x_s0 = reinterpret_cast<const device uint4*>(x + ulong(r0_c) * 2048ul + xc);
    const uint dx4 = (r1_c - r0_c) * 256u;
    threadgroup half2*  xd0  = reinterpret_cast<threadgroup half2*>(xs + xr0 * BK_PAD + xco);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k0 = (gid.x * BK) & 2047u;
    for (uint ki = 0u; ki < 2048u; ki += BK) {
        const uint k = (ki + k0) & 2047u;
        float4 f0, f1;
        q4_uint4_to_f32x2(x_s0[k >> 3u] & xm0, f0, f1);
        xd0[0] = half2(f0.x, f1.x); xd0[4] = half2(f0.y, f1.y); xd0[8] = half2(f0.z, f1.z); xd0[12] = half2(f0.w, f1.w);
        q4_uint4_to_f32x2(x_s0[dx4 + (k >> 3u)] & xm1, f0, f1);
        xd0[272] = half2(f0.x, f1.x); xd0[276] = half2(f0.y, f1.y); xd0[280] = half2(f0.z, f1.z); xd0[284] = half2(f0.w, f1.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kg = (k >> 6u) + (sib >> 1u);
        const half2 sb0 = reinterpret_cast<const device half2*>(w_row0 + 128u)[kg];
        const half2 sb1 = reinterpret_cast<const device half2*>(w_row0 + s1 + 128u)[kg];
        const half2 sb2 = reinterpret_cast<const device half2*>(w_row0 + s2 + 128u)[kg];
        const half2 sb3 = reinterpret_cast<const device half2*>(w_row0 + s3 + 128u)[kg];
        const uint kw0 = ((k >> 5u) + sib) * 2u;

        #pragma clang loop unroll(full)
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint2 c0 = w_row0[kw0 + half_i];
            const uint2 c1 = w_row0[s1 + kw0 + half_i];
            const uint2 c2 = w_row0[s2 + kw0 + half_i];
            const uint2 c3 = w_row0[s3 + kw0 + half_i];
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 2u; ++wi) {
                const uint w0 = c0[wi], w1 = c1[wi], w2 = c2[wi], w3 = c3[wi];
                const uint xb = (half_i * 2u + wi) * 32u;
                simdgroup_half8x8 xf, wf;
                half2 h;
                simdgroup_load(xf, xs + xb, BK_PAD, ulong2(0, 0), true);
                h = fma(epm_q4_lo2_h2(w0), sb0.xx, sb0.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(epm_q4_lo2_h2(w1), sb1.xx, sb1.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(epm_q4_lo2_h2(w2), sb2.xx, sb2.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(epm_q4_lo2_h2(w3), sb3.xx, sb3.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 8u, BK_PAD, ulong2(0, 0), true);
                h = fma(epm_q4_hi2_h2(w0), sb0.xx, sb0.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(epm_q4_hi2_h2(w1), sb1.xx, sb1.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(epm_q4_hi2_h2(w2), sb2.xx, sb2.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(epm_q4_hi2_h2(w3), sb3.xx, sb3.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 16u, BK_PAD, ulong2(0, 0), true);
                h = fma(epm_q4_lo2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(epm_q4_lo2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(epm_q4_lo2_h2(w2 >> 8u), sb2.xx, sb2.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(epm_q4_lo2_h2(w3 >> 8u), sb3.xx, sb3.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 24u, BK_PAD, ulong2(0, 0), true);
                h = fma(epm_q4_hi2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(epm_q4_hi2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(epm_q4_hi2_h2(w2 >> 8u), sb2.xx, sb2.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(epm_q4_hi2_h2(w3 >> 8u), sb3.xx, sb3.yy); wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool write_rub = (p.mode_flags & 4u) != 0u;
    const uint sm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint gn0 = gid.x * BN + sg * 32u + sm;
    threadgroup half*  tg_rub = xs; // 8 * 64 = 512 halfs = 1,024 B
    threadgroup float* tg_ub  = reinterpret_cast<threadgroup float*>(xs + 512u);
    threadgroup uint*  tg_mk  = reinterpret_cast<threadgroup uint*>(tg_ub + 16u);

    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint m_idx = sib * 2u + mi;
        float u = epm_neg_inf();
        uint  km = 0u;
        if (m_idx < M) {
            const float  gd = guard[m_idx];
            const float2 cs = cs_l2[m_idx];
            const bool gd_bad = ((as_type<uint>(gd) & 0x7F800000u) == 0x7F800000u);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                const uint gn_cur = gn0 + t * 8u;
                if (gn_cur < p.N) {
                    const float2 st  = row_stats[gn_cur];
                    const float  mid = (t == 0u) ? acc0.thread_elements()[mi]
                                     : (t == 1u) ? acc1.thread_elements()[mi]
                                     : (t == 2u) ? acc2.thread_elements()[mi]
                                                 : acc3.thread_elements()[mi];
                    const float  er  = fma(st.x, cs.x, st.y * cs.y);
                    const bool   bad = ((as_type<uint>(st.x) & 0x80000000u) != 0u)
                                    || gd_bad
                                    || ((as_type<uint>(mid) & 0x7F800000u) == 0x7F800000u)
                                    || (as_type<uint>(er)  >= 0x6E000000u);
                    const float uv = bad ? as_type<float>(0x7F800000u) : (mid + fma(1.005f, er, fma(0.0045f, fabs(mid), gd)));
                    const uint  mk = bad ? 0u : (((epm_f32_to_ordered_u32(mid) >> 18u) << 18u) | (gn_cur & 0x3FFFFu));
                    if (write_rub) tg_rub[m_idx * 64u + sg * 32u + t * 8u + sm] = epm_f32_to_half_ceil(uv);
                    u = max(u, uv); km = max(km, mk);
                }
            }
        }
        u = max(u, simd_shuffle_xor(u, 2u));  km = max(km, simd_shuffle_xor(km, 2u));
        u = max(u, simd_shuffle_xor(u, 4u));  km = max(km, simd_shuffle_xor(km, 4u));
        u = max(u, simd_shuffle_xor(u, 16u)); km = max(km, simd_shuffle_xor(km, 16u));
        if (sm == 0u) {
            tg_ub[m_idx * 2u + sg] = u;
            tg_mk[m_idx * 2u + sg] = km;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < M) {
        const ulong out_off = ulong(lane) * ulong(p.num_blocks) + ulong(gid.x);
        block_ub[out_off]   = max(tg_ub[lane * 2u + 0u], tg_ub[lane * 2u + 1u]);
        block_mkey[out_off] = max(tg_mk[lane * 2u + 0u], tg_mk[lane * 2u + 1u]);
    }
    if (write_rub) {
        if ((p.N & 7u) == 0u && (gid.x * BN + BN) <= p.N) {
            const uint r_w = tid >> 3u, c8 = tid & 7u;
            if (r_w < M) {
                reinterpret_cast<device uint4*>(row_ub_f16 + ulong(r_w) * ulong(p.N) + ulong(gid.x) * 64ul)[c8] =
                    reinterpret_cast<threadgroup uint4*>(tg_rub)[r_w * 8u + c8];
            }
        } else {
            const uint gn = gid.x * BN + tid;
            if (gn < p.N) {
                for (uint r_w = 0u; r_w < M; ++r_w) row_ub_f16[ulong(r_w) * ulong(p.N) + ulong(gn)] = tg_rub[r_w * 64u + tid];
            }
        }
    }
}

// Stage 1B (M = 9..16): Direct-Register Apple7 BK=128 BN=64 BM=16 PACKED_V2 MSB-4 block pruner.
// Grid = (ceil(N / 64), 1, 1), TG = (128, 1, 1).
kernel void qwen4_head_msb4_block_prune_m16(
    const device bfloat*   x          [[buffer(0)]],
    const device uint32_t* w_msb4     [[buffer(1)]],
    const device float2*   row_stats  [[buffer(2)]],
    const device bfloat*   biases     [[buffer(3)]],
    const device float2*   cs_l2      [[buffer(4)]],
    const device float*    guard      [[buffer(5)]],
    device float*          block_ub   [[buffer(6)]],
    device uint32_t*       block_mkey [[buffer(7)]],
    device half*           row_ub_f16 [[buffer(8)]],
    constant EpmBlockPruneParams& p   [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    (void)biases;
    constexpr uint BM = 16u, BN = 64u, BK = 128u, BK_PAD = 136u, NR_SG = 16u, TM = 2u;
    alignas(16) threadgroup half xs[BM * BK_PAD]; // 4,352 B -> 7 TGs/core

    const uint M = min(p.M, BM);
    if (gid.x >= p.num_blocks || gid.x * BN >= p.N || M == 0u || p.K != 2048u) return;

    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);
    const device uint4* w_row0;
    uint dw1_u4;
    {
        const uint sm    = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
        const uint gn0   = gid.x * BN + sg * NR_SG + sm;
        const uint gn0_s = min(gn0, p.N - 1u);
        const uint gn1_s = min(gn0 + 8u, p.N - 1u);
        w_row0 = reinterpret_cast<const device uint4*>(w_msb4 + ulong(gn0_s) * 288ul);
        dw1_u4 = (gn1_s - gn0_s) * 72u;
    }

    simdgroup_float8x8 acc0[TM], acc1[TM];
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        acc0[tm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[tm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint k0 = (gid.x * BK) & 2047u;
    uint4 pw0 = w_row0[(k0 >> 5u) + sib];
    half2 sb0 = reinterpret_cast<const device half2*>(w_row0 + 64u)[(k0 >> 6u) + (sib >> 1u)];

    for (uint ki = 0u; ki < 2048u; ki += BK) {
        const uint k = (ki + k0) & 2047u;
        const uint tid = sg * 32u + lane;
        const uint xr  = tid >> 4u;
        const uint xc  = (tid & 15u) << 3u;
        const uint x_col_off = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < TM; ++tm) {
            const uint r = tm * 8u + xr;
            float4 f0 = float4(0.0f), f1 = float4(0.0f);
            if (r < M) {
                q4_uint4_to_f32x2(*reinterpret_cast<const device uint4*>(x + ulong(r) * 2048ul + k + xc), f0, f1);
            }
            threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(xs + r * BK_PAD + x_col_off);
            xd2[0] = half2(f0.x, f1.x); xd2[4] = half2(f0.y, f1.y);
            xd2[8] = half2(f0.z, f1.z); xd2[12] = half2(f0.w, f1.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint4 cw1 = w_row0[dw1_u4 + (k >> 5u) + sib];
        const half2 sb1 = reinterpret_cast<const device half2*>(w_row0 + dw1_u4 + 64u)[(k >> 6u) + (sib >> 1u)];

        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint wa = pw0[wi], wb = cw1[wi];
            const uint xbase = wi * 32u;
            {
                const half2 ha = fma(epm_q4_lo2_h2(wa), sb0.xx, sb0.yy);
                const half2 hb = fma(epm_q4_lo2_h2(wb), sb1.xx, sb1.yy);
                #pragma clang loop unroll(full)
                for (uint tm = 0u; tm < TM; ++tm) {
                    simdgroup_half8x8 xf, wf;
                    simdgroup_load(xf, xs + tm * 8u * BK_PAD + xbase, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0] = ha.x; wf.thread_elements()[1] = ha.y; simdgroup_multiply_accumulate(acc0[tm], wf, xf, acc0[tm]);
                    wf.thread_elements()[0] = hb.x; wf.thread_elements()[1] = hb.y; simdgroup_multiply_accumulate(acc1[tm], wf, xf, acc1[tm]);
                }
            }
            {
                const half2 ha = fma(epm_q4_hi2_h2(wa), sb0.xx, sb0.yy);
                const half2 hb = fma(epm_q4_hi2_h2(wb), sb1.xx, sb1.yy);
                #pragma clang loop unroll(full)
                for (uint tm = 0u; tm < TM; ++tm) {
                    simdgroup_half8x8 xf, wf;
                    simdgroup_load(xf, xs + tm * 8u * BK_PAD + xbase + 8u, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0] = ha.x; wf.thread_elements()[1] = ha.y; simdgroup_multiply_accumulate(acc0[tm], wf, xf, acc0[tm]);
                    wf.thread_elements()[0] = hb.x; wf.thread_elements()[1] = hb.y; simdgroup_multiply_accumulate(acc1[tm], wf, xf, acc1[tm]);
                }
            }
            {
                const half2 ha = fma(epm_q4_lo2_h2(wa >> 8u), sb0.xx, sb0.yy);
                const half2 hb = fma(epm_q4_lo2_h2(wb >> 8u), sb1.xx, sb1.yy);
                #pragma clang loop unroll(full)
                for (uint tm = 0u; tm < TM; ++tm) {
                    simdgroup_half8x8 xf, wf;
                    simdgroup_load(xf, xs + tm * 8u * BK_PAD + xbase + 16u, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0] = ha.x; wf.thread_elements()[1] = ha.y; simdgroup_multiply_accumulate(acc0[tm], wf, xf, acc0[tm]);
                    wf.thread_elements()[0] = hb.x; wf.thread_elements()[1] = hb.y; simdgroup_multiply_accumulate(acc1[tm], wf, xf, acc1[tm]);
                }
            }
            {
                const half2 ha = fma(epm_q4_hi2_h2(wa >> 8u), sb0.xx, sb0.yy);
                const half2 hb = fma(epm_q4_hi2_h2(wb >> 8u), sb1.xx, sb1.yy);
                #pragma clang loop unroll(full)
                for (uint tm = 0u; tm < TM; ++tm) {
                    simdgroup_half8x8 xf, wf;
                    simdgroup_load(xf, xs + tm * 8u * BK_PAD + xbase + 24u, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0] = ha.x; wf.thread_elements()[1] = ha.y; simdgroup_multiply_accumulate(acc0[tm], wf, xf, acc0[tm]);
                    wf.thread_elements()[0] = hb.x; wf.thread_elements()[1] = hb.y; simdgroup_multiply_accumulate(acc1[tm], wf, xf, acc1[tm]);
                }
            }
        }

        const uint nki = ki + BK;
        if (nki < 2048u) {
            const uint nk = (nki + k0) & 2047u;
            pw0 = w_row0[(nk >> 5u) + sib];
            sb0 = reinterpret_cast<const device half2*>(w_row0 + 64u)[(nk >> 6u) + (sib >> 1u)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool write_rub = (p.mode_flags & 4u) != 0u;
    const uint sm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint gn0 = gid.x * BN + sg * NR_SG + sm;
    threadgroup half*  tg_rub = xs; // 16 * 64 = 1,024 halfs = 2,048 B
    threadgroup float* tg_ub  = reinterpret_cast<threadgroup float*>(xs + 1024u);
    threadgroup uint*  tg_mk  = reinterpret_cast<threadgroup uint*>(tg_ub + BM * 4u);

    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        #pragma clang loop unroll(full)
        for (uint mi = 0u; mi < 2u; ++mi) {
            const uint m_idx = tm * 8u + sib * 2u + mi;
            float u = epm_neg_inf();
            uint  km = 0u;
            if (m_idx < M) {
                const float  gd = guard[m_idx];
                const float2 cs = cs_l2[m_idx];
                const bool gd_bad = ((as_type<uint>(gd) & 0x7F800000u) == 0x7F800000u);
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < 2u; ++t) {
                    const uint gn_cur = gn0 + t * 8u;
                    if (gn_cur < p.N) {
                        const float2 st  = row_stats[gn_cur];
                        const float  mid = (t == 0u) ? acc0[tm].thread_elements()[mi] : acc1[tm].thread_elements()[mi];
                        const float  er  = fma(st.x, cs.x, st.y * cs.y);
                        const bool   bad = ((as_type<uint>(st.x) & 0x80000000u) != 0u)
                                        || gd_bad
                                        || ((as_type<uint>(mid) & 0x7F800000u) == 0x7F800000u)
                                        || (as_type<uint>(er)  >= 0x6E000000u);
                        const float uv = bad ? as_type<float>(0x7F800000u) : (mid + fma(1.005f, er, fma(0.0045f, fabs(mid), gd)));
                        const uint  mk = bad ? 0u : (((epm_f32_to_ordered_u32(mid) >> 18u) << 18u) | (gn_cur & 0x3FFFFu));
                        if (write_rub) tg_rub[m_idx * 64u + sg * NR_SG + t * 8u + sm] = epm_f32_to_half_ceil(uv);
                        u = max(u, uv); km = max(km, mk);
                    }
                }
            }
            u = max(u, simd_shuffle_xor(u, 2u));  km = max(km, simd_shuffle_xor(km, 2u));
            u = max(u, simd_shuffle_xor(u, 4u));  km = max(km, simd_shuffle_xor(km, 4u));
            u = max(u, simd_shuffle_xor(u, 16u)); km = max(km, simd_shuffle_xor(km, 16u));
            if (sm == 0u) {
                tg_ub[m_idx * 4u + sg] = u;
                tg_mk[m_idx * 4u + sg] = km;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < M) {
        const float ub_f = max(max(tg_ub[lane * 4u + 0u], tg_ub[lane * 4u + 1u]),
                               max(tg_ub[lane * 4u + 2u], tg_ub[lane * 4u + 3u]));
        const uint  mk_f = max(max(tg_mk[lane * 4u + 0u], tg_mk[lane * 4u + 1u]),
                               max(tg_mk[lane * 4u + 2u], tg_mk[lane * 4u + 3u]));
        const ulong out_off = ulong(lane) * ulong(p.num_blocks) + ulong(gid.x);
        block_ub[out_off]   = ub_f;
        block_mkey[out_off] = mk_f;
    }
    if (write_rub) {
        const uint tid = sg * 32u + lane;
        if ((p.N & 7u) == 0u && (gid.x * BN + BN) <= p.N) {
            const uint r_w = tid >> 3u, c8 = tid & 7u;
            if (r_w < M) {
                reinterpret_cast<device uint4*>(row_ub_f16 + ulong(r_w) * ulong(p.N) + ulong(gid.x) * 64ul)[c8] =
                    reinterpret_cast<threadgroup uint4*>(tg_rub)[r_w * 8u + c8];
            }
        } else if (tid < 64u) {
            const uint gn = gid.x * BN + tid;
            if (gn < p.N) {
                for (uint r_w = 0u; r_w < M; ++r_w) row_ub_f16[ulong(r_w) * ulong(p.N) + ulong(gn)] = tg_rub[r_w * 64u + tid];
            }
        }
    }
}

// Legacy N*1024 unpacked MSB-4 block pruner (kept separate so PACKED_V2 keeps maxThr=1024 with zero spill!).
kernel void qwen4_head_msb4_block_prune_legacy_m8(
    const device bfloat*   x          [[buffer(0)]],
    const device uint32_t* w_msb4     [[buffer(1)]],
    const device bfloat*   scales     [[buffer(2)]],
    const device bfloat*   biases     [[buffer(3)]],
    const device float2*   cs_l2      [[buffer(4)]],
    const device float*    guard      [[buffer(5)]],
    device float*          block_ub   [[buffer(6)]],
    device uint32_t*       block_mkey [[buffer(7)]],
    device half*           row_ub_f16 [[buffer(8)]],
    constant EpmBlockPruneParams& p   [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 8u, BN = 64u, BK = 128u, BK_PAD = 136u, NT = 2u, NR_SG = 16u;
    alignas(16) threadgroup half xs[BM * BK_PAD];

    const uint blk   = gid.x;
    const uint y_col = blk * BN;
    const uint M     = min(p.M, BM);
    if (blk >= p.num_blocks || y_col >= p.N || M == 0u) return;

    const uint tid   = sg * 32u + lane;
    const ulong Kw4  = ulong(p.K >> 5u);
    const ulong Kg   = ulong(p.g_stride);
    const uint sm    = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint sib   = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint g_off = sib >> 1u;

    const uint xr = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint xm32 = (xr < M) ? 0xFFFFFFFFu : 0u;
    const device uint4* x_src = reinterpret_cast<const device uint4*>(x + ulong(min(xr, M - 1u)) * ulong(p.K) + xc);
    threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(xs + xr * BK_PAD + (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u));

    const uint gn0 = y_col + sg * NR_SG + sm, gn1 = gn0 + 8u;
    const bool ok0 = (gn0 < p.N), ok1 = (gn1 < p.N);
    const uint gn0_s = ok0 ? gn0 : (p.N - 1u), gn1_s = ok1 ? gn1 : (p.N - 1u);
    const ushort wm0 = ok0 ? ushort(0xFFFFu) : ushort(0u), wm1 = ok1 ? ushort(0xFFFFu) : ushort(0u);
    const device uint4*  w_base = reinterpret_cast<const device uint4*>(w_msb4) + ulong(gn0_s) * Kw4 + sib;
    const device ushort* s_base = reinterpret_cast<const device ushort*>(scales + ulong(gn0_s) * Kg + g_off);
    const device ushort* b_base = reinterpret_cast<const device ushort*>(biases + ulong(gn0_s) * Kg + g_off);
    const ulong dw1 = ulong(gn1_s - gn0_s) * Kw4, dg1 = ulong(gn1_s - gn0_s) * Kg;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float s2_0 = 0.0f, b2_0 = 0.0f, s2_1 = 0.0f, b2_1 = 0.0f;
    uint  w_bad0 = 0u, w_bad1 = 0u;

    const uint k_mask = p.K - 1u, k0 = (blk * BK) & k_mask;
    uint4   pw0  = w_base[k0 >> 5u];
    ushort2 psb0 = ushort2(s_base[k0 >> 6u], b_base[k0 >> 6u]) & wm0;

    for (uint ki = 0u; ki < p.K; ki += BK) {
        const uint k = (ki + k0) & k_mask;
        float4 f0, f1;
        q4_uint4_to_f32x2(x_src[k >> 3u] & xm32, f0, f1);
        xd2[0] = half2(f0.x, f1.x); xd2[4] = half2(f0.y, f1.y); xd2[8] = half2(f0.z, f1.z); xd2[12] = half2(f0.w, f1.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kg = k >> 6u;
        const uint4   cw1  = w_base[dw1 + (k >> 5u)];
        const ushort2 psb1 = ushort2(s_base[dg1 + kg], b_base[dg1 + kg]) & wm1;
        const ushort as_x0 = psb0.x & 0x7FFFu, as_y0 = psb0.y & 0x7FFFu;
        const ushort as_x1 = psb1.x & 0x7FFFu, as_y1 = psb1.y & 0x7FFFu;
        w_bad0 |= uint((as_x0 > 0x4440u) | (as_y0 > 0x467Au) | ((as_x0 != 0u) & (as_x0 < 0x3880u)) | ((as_y0 != 0u) & (as_y0 < 0x3880u)));
        w_bad1 |= uint((as_x1 > 0x4440u) | (as_y1 > 0x467Au) | ((as_x1 != 0u) & (as_x1 < 0x3880u)) | ((as_y1 != 0u) & (as_y1 < 0x3880u)));
        const float2 sf0 = as_type<float2>(uint2(psb0) << 16u), sf1 = as_type<float2>(uint2(psb1) << 16u);
        s2_0 = fma(sf0.x, sf0.x, s2_0); b2_0 = fma(sf0.y, sf0.y, b2_0);
        s2_1 = fma(sf1.x, sf1.x, s2_1); b2_1 = fma(sf1.y, sf1.y, b2_1);
        const float sc0 = 4.0f * sf0.x, bi0 = fma(1.5f, sf0.x, sf0.y);
        const float sc1 = 4.0f * sf1.x, bi1 = fma(1.5f, sf1.x, sf1.y);

        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 4u; ++wi) {
            half2 a04, a15, a26, a37, b04, b15, b26, b37;
            epm_q4_unpack8_h2(pw0[wi], a04, a15, a26, a37);
            epm_q4_unpack8_h2(cw1[wi], b04, b15, b26, b37);
            const uint xbase = wi * 32u;
            simdgroup_half8x8 xf, wf;
            {
                const half2 ha = half2(fma(float2(a04), sc0, bi0)), hb = half2(fma(float2(b04), sc1, bi1));
                simdgroup_load(xf, xs + xbase, BK_PAD, ulong2(0, 0), true);
                wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
            }
            {
                const half2 ha = half2(fma(float2(a15), sc0, bi0)), hb = half2(fma(float2(b15), sc1, bi1));
                simdgroup_load(xf, xs + xbase + 8u, BK_PAD, ulong2(0, 0), true);
                wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
            }
            {
                const half2 ha = half2(fma(float2(a26), sc0, bi0)), hb = half2(fma(float2(b26), sc1, bi1));
                simdgroup_load(xf, xs + xbase + 16u, BK_PAD, ulong2(0, 0), true);
                wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
            }
            {
                const half2 ha = half2(fma(float2(a37), sc0, bi0)), hb = half2(fma(float2(b37), sc1, bi1));
                simdgroup_load(xf, xs + xbase + 24u, BK_PAD, ulong2(0, 0), true);
                wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
            }
        }
        const uint nki = ki + BK;
        if (nki < p.K) { const uint nk = (nki + k0) & k_mask; pw0 = w_base[nk >> 5u]; psb0 = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]) & wm0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool write_rub = (p.mode_flags & 4u) != 0u;
    threadgroup half*  tg_rub = xs;
    threadgroup float* tg_ub  = reinterpret_cast<threadgroup float*>(xs + 512u);
    threadgroup uint*  tg_mk  = reinterpret_cast<threadgroup uint*>(tg_ub + 32u);
    const uint m0 = sib * 2u, m1 = m0 + 1u;
    const float  gd0 = (m0 < M) ? guard[m0] : 0.0f, gd1 = (m1 < M) ? guard[m1] : 0.0f;
    const float2 cs0 = (m0 < M) ? cs_l2[m0] : float2(0.0f), cs1 = (m1 < M) ? cs_l2[m1] : float2(0.0f);
    float u0 = epm_neg_inf(), u1 = epm_neg_inf();
    uint  k0_m = 0u, k1_m = 0u;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        const bool ok_t = (t == 0u) ? ok0 : ok1;
        const uint gn_cur = (t == 0u) ? gn0 : gn1;
        const float s2_t = (t == 0u) ? s2_0 : s2_1, b2_t = (t == 0u) ? b2_0 : b2_1;
        const uint  wb_t = (t == 0u) ? w_bad0 : w_bad1;
        const float sn = sqrt(s2_t + simd_shuffle_xor(s2_t, 8u));
        const float bn = sqrt(b2_t + simd_shuffle_xor(b2_t, 8u));
        const uint  wb = wb_t | simd_shuffle_xor(wb_t, 8u);
        if (ok_t) {
            const thread auto& f = (t == 0u) ? acc0.thread_elements() : acc1.thread_elements();
            if (m0 < M) {
                const float mid = f[0], er = fma(sn, cs0.x, bn * cs0.y);
                const bool bad = (wb != 0u) || ((as_type<uint>(gd0) & 0x7F800000u) == 0x7F800000u) || ((as_type<uint>(mid) & 0x7F800000u) == 0x7F800000u) || (as_type<uint>(er) >= 0x6E000000u);
                const float uv0 = bad ? as_type<float>(0x7F800000u) : (mid + fma(1.005f, er, fma(0.0045f, fabs(mid), gd0)));
                if (write_rub) tg_rub[m0 * 64u + sg * NR_SG + t * 8u + sm] = epm_f32_to_half_ceil(uv0);
                u0 = max(u0, uv0);
                k0_m = max(k0_m, bad ? 0u : (((epm_f32_to_ordered_u32(mid) >> 18u) << 18u) | (gn_cur & 0x3FFFFu)));
            }
            if (m1 < M) {
                const float mid = f[1], er = fma(sn, cs1.x, bn * cs1.y);
                const bool bad = (wb != 0u) || ((as_type<uint>(gd1) & 0x7F800000u) == 0x7F800000u) || ((as_type<uint>(mid) & 0x7F800000u) == 0x7F800000u) || (as_type<uint>(er) >= 0x6E000000u);
                const float uv1 = bad ? as_type<float>(0x7F800000u) : (mid + fma(1.005f, er, fma(0.0045f, fabs(mid), gd1)));
                if (write_rub) tg_rub[m1 * 64u + sg * NR_SG + t * 8u + sm] = epm_f32_to_half_ceil(uv1);
                u1 = max(u1, uv1);
                k1_m = max(k1_m, bad ? 0u : (((epm_f32_to_ordered_u32(mid) >> 18u) << 18u) | (gn_cur & 0x3FFFFu)));
            }
        }
    }
    u0 = max(u0, simd_shuffle_xor(u0, 2u));  k0_m = max(k0_m, simd_shuffle_xor(k0_m, 2u));
    u0 = max(u0, simd_shuffle_xor(u0, 4u));  k0_m = max(k0_m, simd_shuffle_xor(k0_m, 4u));
    u0 = max(u0, simd_shuffle_xor(u0, 16u)); k0_m = max(k0_m, simd_shuffle_xor(k0_m, 16u));
    u1 = max(u1, simd_shuffle_xor(u1, 2u));  k1_m = max(k1_m, simd_shuffle_xor(k1_m, 2u));
    u1 = max(u1, simd_shuffle_xor(u1, 4u));  k1_m = max(k1_m, simd_shuffle_xor(k1_m, 4u));
    u1 = max(u1, simd_shuffle_xor(u1, 16u)); k1_m = max(k1_m, simd_shuffle_xor(k1_m, 16u));
    if (sm == 0u) { tg_ub[m0 * 4u + sg] = u0; tg_mk[m0 * 4u + sg] = k0_m; tg_ub[m1 * 4u + sg] = u1; tg_mk[m1 * 4u + sg] = k1_m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        const ulong out_off = ulong(lane) * ulong(p.num_blocks) + ulong(blk);
        block_ub[out_off]   = max(max(tg_ub[lane * 4u + 0u], tg_ub[lane * 4u + 1u]), max(tg_ub[lane * 4u + 2u], tg_ub[lane * 4u + 3u]));
        block_mkey[out_off] = max(max(tg_mk[lane * 4u + 0u], tg_mk[lane * 4u + 1u]), max(tg_mk[lane * 4u + 2u], tg_mk[lane * 4u + 3u]));
    }
    if (write_rub && tid < 64u) {
        if ((p.N & 7u) == 0u && (y_col + BN) <= p.N) {
            const uint r_w = tid >> 3u, c8 = tid & 7u;
            if (r_w < M) {
                reinterpret_cast<device uint4*>(row_ub_f16 + ulong(r_w) * ulong(p.N) + ulong(y_col))[c8] =
                    reinterpret_cast<threadgroup uint4*>(tg_rub)[r_w * 8u + c8];
            }
        } else {
            const uint gn = y_col + tid;
            if (gn < p.N) {
                for (uint r_w = 0u; r_w < M; ++r_w) row_ub_f16[ulong(r_w) * ulong(p.N) + ulong(gn)] = tg_rub[r_w * 64u + tid];
            }
        }
    }
}

// Stage 2: Single-TG 8-SG union-block filter for M = 1..16 (Grid = (1, 1, 1), TG = (256, 1, 1)).
// Evaluates 4 exact FP32 Q6 seeds/row -> tight global_lb[r] (also written to row_glb_out[r] for Stage 3),
// then compacts ONE unified surv_blocks[] entry (blk | (rmask << 16)) per block.
kernel void qwen4_head_filter_blocks_m8(
    const device bfloat*   x           [[buffer(0)]],
    const device uint32_t* w           [[buffer(1)]],
    const device bfloat*   scales      [[buffer(2)]],
    const device bfloat*   biases      [[buffer(3)]],
    const device float*    block_ub    [[buffer(4)]],
    const device uint32_t* block_mkey  [[buffer(5)]],
    device uint32_t*       surv_blocks [[buffer(6)]],
    device uint32_t*       surv_count  [[buffer(7)]],
    device float*          row_glb_out [[buffer(8)]],
    constant EpmBlockPruneParams& p    [[buffer(9)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint M  = min(p.M, 16u);
    const uint NB = p.num_blocks;

    threadgroup float tg_glb[16];
    threadgroup uint  tg_has_glb[16];

    // 1) Each SG evaluates 4 striped coarse winners with exact FP32 Q6 for its row(s) r = sg, sg + 8.
    for (uint r = sg; r < M; r += 8u) {
        const device uint32_t* mk_r = block_mkey + ulong(r) * ulong(NB);
        uint bk[4] = {0u, 0u, 0u, 0u};
        for (uint b = lane; b < NB; b += 32u) {
            const uint q = b & 3u;
            bk[q] = max(bk[q], mk_r[b]);
        }
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) bk[q] = simd_max(bk[q]);

        const device bfloat* xr = x + ulong(r) * ulong(p.K);
        float best_g = epm_neg_inf();
        uint  has_g  = 0u;
        uint  seen[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            if (bk[q] == 0u) continue;
            const uint seed_row = min(bk[q] & 0x3FFFFu, p.N - 1u);
            bool dup = false;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < q; ++j) if (seen[j] == seed_row) dup = true;
            seen[q] = seed_row;
            if (dup) continue;
            const float sv = epm_head_q6_row_val(xr, w, scales, biases, seed_row, ulong(p.w_stride), ulong(p.g_stride), p.K, lane);
            if ((as_type<uint>(sv) & 0x7FFFFFFFu) < 0x7F800000u) {
                if (has_g == 0u || sv > best_g) best_g = sv;
                has_g = 1u;
            }
        }
        if (lane == 0u) {
            tg_glb[r]      = best_g;
            tg_has_glb[r]  = has_g;
            row_glb_out[r] = (has_g != 0u) ? best_g : epm_neg_inf();
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) All 256 threads build the unified union list (blk | (rmask << 16)) via 8-SG prefix sum.
    threadgroup uint sg_cnt[8];
    uint total = 0u;
    for (uint base = 0u; base < NB; base += 256u) {
        const uint b = base + tid;
        uint rmask = 0u;
        if (b < NB) {
            for (uint r = 0u; r < M; ++r) {
                const float ub = block_ub[ulong(r) * ulong(NB) + ulong(b)];
                const bool ub_bad = ((as_type<uint>(ub) & 0x7FFFFFFFu) >= 0x7F800000u);
                if (tg_has_glb[r] == 0u || ub_bad || ub >= tg_glb[r]) rmask |= (1u << r);
            }
        }
        const uint keep  = (rmask != 0u) ? 1u : 0u;
        const uint n_sg  = simd_sum(keep);
        const uint l_off = simd_prefix_exclusive_sum(keep);
        if (lane == 0u) sg_cnt[sg] = n_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_base = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) { if (s < sg) sg_base += sg_cnt[s]; }
        if (keep != 0u) surv_blocks[total + sg_base + l_off] = (b & 0xFFFFu) | (rmask << 16u);
        uint chunk_tot = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) chunk_tot += sg_cnt[s];
        total += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) surv_count[0] = total;
}

// Stage 2B: Parallel 2-level per-row survival filter (Grid = (64, 1, 1), TG = (256, 1, 1)).
// Inspects row_ub_f16 ONLY inside surviving 64-row blocks & active batch rows (128B coalesced),
// compacting exact surviving individual rows (row_id, row_rmask) into surv_row_ids/masks.
// Eliminates 64-row block survival blow-up (e.g. 1.6% row survival -> 64% block survival -> 40x less Q6 work!).
kernel void qwen4_head_filter_rows_m8(
    const device half*     row_ub_f16     [[buffer(0)]],
    const device float*    row_glb        [[buffer(1)]],
    const device uint32_t* surv_blocks    [[buffer(2)]],
    device atomic_uint*    surv_count     [[buffer(3)]],
    device uint32_t*       surv_row_ids   [[buffer(4)]],
    device uint16_t*       surv_row_masks [[buffer(5)]],
    constant EpmBlockPruneParams& p       [[buffer(6)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint bcnt = atomic_load_explicit(surv_count, memory_order_relaxed);
    const uint M    = min(p.M, 16u);
    if (bcnt == 0u || M == 0u) return;

    threadgroup float tg_glb[16];
    threadgroup uint  tg_has_glb[16];
    threadgroup uint  sg_cnt[8];
    threadgroup uint  tg_base;

    if (tid < M) {
        const float g = row_glb[tid];
        const uint gu = as_type<uint>(g);
        tg_glb[tid]     = g;
        tg_has_glb[tid] = ((gu != 0xFF800000u) && ((gu & 0x7FFFFFFFu) < 0x7F800000u)) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint blk_slot   = tid >> 6u;  // 0..3 (4 surviving blocks in parallel per TG!)
    const uint row_in_blk = tid & 63u;  // 0..63 (coalesced 128B line per active batch row!)

    for (uint base_si = gid.x * 4u; base_si < bcnt; base_si += 256u) {
        const uint si = base_si + blk_slot;
        uint row_rmask = 0u;
        uint gn = 0u;
        if (si < bcnt) {
            const uint packed = surv_blocks[si];
            const uint blk    = packed & 0xFFFFu;
            uint bm           = packed >> 16u;
            gn = blk * 64u + row_in_blk;
            if (gn < p.N) {
                while (bm != 0u) {
                    const uint r = ctz(bm);
                    bm &= (bm - 1u);
                    if (r < M) {
                        const half h = row_ub_f16[ulong(r) * ulong(p.N) + ulong(gn)];
                        const ushort hb = as_type<ushort>(h);
                        const bool h_bad = ((hb & 0x7FFFu) >= 0x7C00u);
                        if (tg_has_glb[r] == 0u || h_bad || float(h) >= tg_glb[r]) {
                            row_rmask |= (1u << r);
                        }
                    }
                }
            }
        }
        const uint keep  = (row_rmask != 0u) ? 1u : 0u;
        const uint n_sg  = simd_sum(keep);
        const uint l_off = simd_prefix_exclusive_sum(keep);
        if (lane == 0u) sg_cnt[sg] = n_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_base = 0u, chunk_tot = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) {
            if (s < sg) sg_base += sg_cnt[s];
            chunk_tot += sg_cnt[s];
        }
        if (tid == 0u) {
            tg_base = (chunk_tot > 0u) ? atomic_fetch_add_explicit(surv_count + 1u, chunk_tot, memory_order_relaxed) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (keep != 0u) {
            const uint dst = tg_base + sg_base + l_off;
            if (dst < EPM_HEAD_ROW_CAP) {
                surv_row_ids[dst]   = gn;
                surv_row_masks[dst] = ushort(row_rmask);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stage 3A: Exact canonical FP32 Q6 per-row refine (2x DRAM MLP, zero xs TG mem -> maxThr = 1024!).
// Handles all waves with surv_row_cnt <= EPM_HEAD_ROW_CAP (65,536 rows); early-exits in ~2 us when
// surv_row_cnt > EPM_HEAD_ROW_CAP so qwen4_head_refine_blocks_m{8,16} Path B handles flat worst-case!
// Grid = (refine_tgs, 1, 1) (refine_tgs = 128), TG = (128, 1, 1) (4 SGs/TG = 512 SGs total).
template <uint BM>
static inline void epm_head_refine_rows_impl(
    const device bfloat*   x,
    const device uint32_t* w,
    const device bfloat*   scales,
    const device bfloat*   biases,
    const device uint32_t* surv_row_ids,
    const device uint16_t* surv_row_masks,
    const device uint32_t* surv_count,
    device float*          partial_vals,
    device int32_t*        partial_idxs,
    constant EpmBlockPruneParams& p,
    threadgroup float*     tg_bv,
    threadgroup int*       tg_bi,
    uint3 gid, uint sg, uint lane
) {
    const uint rcnt = surv_count[1];
    if (rcnt > EPM_HEAD_ROW_CAP) return;

    const uint M   = min(p.M, BM);
    const uint tid = sg * 32u + lane;
    if (tid < M * 4u) { tg_bv[tid] = epm_neg_inf(); tg_bi[tid] = -1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rcnt > 0u) {
        const ulong Kw = ulong(p.w_stride);
        const ulong Kg = ulong(p.g_stride);
        const uint lk  = lane << 4u;
        const uint sg_start  = (gid.x * 4u + sg) * 2u;
        const uint sg_stride = p.refine_tgs * 8u;

        for (uint ri = sg_start; ri < rcnt; ri += sg_stride) {
            const uint row_a  = surv_row_ids[ri];
            const uint mask_a = uint(surv_row_masks[ri]);
            const bool has_c  = (ri + 1u) < rcnt;
            const uint row_c  = has_c ? surv_row_ids[ri + 1u] : row_a;
            const uint mask_c = has_c ? uint(surv_row_masks[ri + 1u]) : 0u;
            const uint mask_u = mask_a | mask_c;

            const device uint32_t* wa_base = w + ulong(row_a) * Kw + ulong(lane) * 3ul;
            const device uint32_t* wc_base = w + ulong(row_c) * Kw + ulong(lane) * 3ul;
            const device bfloat* sa_p = scales + ulong(row_a) * Kg;
            const device bfloat* ba_p = biases + ulong(row_a) * Kg;
            const device bfloat* sc_p = scales + ulong(row_c) * Kg;
            const device bfloat* bc_p = biases + ulong(row_c) * Kg;

            for (uint r_base = 0u; r_base < BM; r_base += 8u) {
                const uint rsub_u = (mask_u >> r_base) & 0xFFu;
                if (rsub_u == 0u) continue;
                const uint rsub_a = (mask_a >> r_base) & 0xFFu;
                const uint rsub_c = (mask_c >> r_base) & 0xFFu;

                float aa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float ca[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint k = 0u; k < p.K; k += 512u) {
                    const uint g   = (k + lk) >> 6u;
                    const ulong kw = ulong(k >> 4u) * 3ul;
                    const uint qa0 = wa_base[kw], qa1 = wa_base[kw + 1ul], qa2 = wa_base[kw + 2ul];
                    const uint qc0 = wc_base[kw], qc1 = wc_base[kw + 1ul], qc2 = wc_base[kw + 2ul];
                    const float sa = float(sa_p[g]), ba = float(ba_p[g]);
                    const float sc = float(sc_p[g]), bc = float(bc_p[g]);
                    half4 wa0, wa1, wa2, wa3, wc0, wc1, wc2, wc3;
                    q4_q6_unpack16_h4(qa0, qa1, qa2, wa0, wa1, wa2, wa3);
                    q4_q6_unpack16_h4(qc0, qc1, qc2, wc0, wc1, wc2, wc3);

                    uint rm = rsub_u;
                    while (rm != 0u) {
                        const uint dr = ctz(rm);
                        rm &= (rm - 1u);
                        const device bfloat* xr = x + ulong(r_base + dr) * ulong(p.K) + k + lk;
                        float4 x0, x1, x2, x3;
                        q4_ld_bf16x8(xr,      x0, x1);
                        q4_ld_bf16x8(xr + 8u, x2, x3);
                        const float4 xsum = (x0 + x1) + (x2 + x3);
                        const float  sx   = (xsum.x + xsum.y) + (xsum.z + xsum.w);
                        if (((rsub_a >> dr) & 1u) != 0u) {
                            const float da = dot(x0, float4(wa0)) + dot(x1, float4(wa1)) + dot(x2, float4(wa2)) + dot(x3, float4(wa3));
                            aa[dr] = fma(sa, da, fma(ba, sx, aa[dr]));
                        }
                        if (((rsub_c >> dr) & 1u) != 0u) {
                            const float dc = dot(x0, float4(wc0)) + dot(x1, float4(wc1)) + dot(x2, float4(wc2)) + dot(x3, float4(wc3));
                            ca[dr] = fma(sc, dc, fma(bc, sx, ca[dr]));
                        }
                    }
                }
                uint rm = rsub_u;
                while (rm != 0u) {
                    const uint dr = ctz(rm);
                    rm &= (rm - 1u);
                    const bool do_a = ((rsub_a >> dr) & 1u) != 0u;
                    const bool do_c = ((rsub_c >> dr) & 1u) != 0u;
                    const float av = do_a ? float(bfloat(simd_sum(aa[dr]))) : epm_neg_inf();
                    const float cv = do_c ? float(bfloat(simd_sum(ca[dr]))) : epm_neg_inf();
                    if (lane == 0u) {
                        const uint slot = (r_base + dr) * 4u + sg;
                        float bv = tg_bv[slot];
                        int   bi = tg_bi[slot];
                        if (do_a && epm_better(av, int(row_a), bv, bi)) { bv = av; bi = int(row_a); }
                        if (do_c && epm_better(cv, int(row_c), bv, bi)) { bv = cv; bi = int(row_c); }
                        tg_bv[slot] = bv; tg_bi[slot] = bi;
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float bv = tg_bv[lane * 4u + 0u];
        int   bi = tg_bi[lane * 4u + 0u];
        #pragma clang loop unroll(full)
        for (uint s = 1u; s < 4u; ++s) {
            if (epm_better(tg_bv[lane * 4u + s], tg_bi[lane * 4u + s], bv, bi)) {
                bv = tg_bv[lane * 4u + s]; bi = tg_bi[lane * 4u + s];
            }
        }
        const ulong idx = ulong(lane) * ulong(p.refine_tgs) + ulong(gid.x);
        partial_vals[idx] = bv;
        partial_idxs[idx] = bi;
    }
}

#define EPM_REFINE_ROWS_KERNEL(NAME, BM) \
kernel void NAME( \
    const device bfloat*   x              [[buffer(0)]], \
    const device uint32_t* w              [[buffer(1)]], \
    const device bfloat*   scales         [[buffer(2)]], \
    const device bfloat*   biases         [[buffer(3)]], \
    const device uint32_t* surv_row_ids   [[buffer(4)]], \
    const device uint16_t* surv_row_masks [[buffer(5)]], \
    const device uint32_t* surv_count     [[buffer(6)]], \
    device float*          partial_vals   [[buffer(7)]], \
    device int32_t*        partial_idxs   [[buffer(8)]], \
    constant EpmBlockPruneParams& p       [[buffer(9)]], \
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float tg_bv[BM * 4u]; \
    threadgroup int   tg_bi[BM * 4u]; \
    epm_head_refine_rows_impl<BM>(x, w, scales, biases, surv_row_ids, surv_row_masks, surv_count, partial_vals, partial_idxs, p, tg_bv, tg_bi, gid, sg, lane); \
}

EPM_REFINE_ROWS_KERNEL(qwen4_head_refine_rows_m8,   8u)
EPM_REFINE_ROWS_KERNEL(qwen4_head_refine_rows_m16, 16u)
#undef EPM_REFINE_ROWS_KERNEL

// Stage 3: Shared-weight canonical FP32 Q6 union-block refine for M = 1..16!
// - Sparse (cnt <= 128 or M < 4): exact FP32 multi-row Q6 dot loading each block ONCE.
// - Dense  (cnt > 128 and M >= 4): BK=128 BN=64 Q6 MMA screen + rigorous per-column
//   `mma_ub >= tg_thresh[r]` contender rescore via canonical `epm_head_q6_row_val`!
//   Eliminates the `128 vs 129` MMA rounding discrepancy completely (100% 0-ULP sibling-row invariant!).
// Grid = (refine_tgs, 1, 1) (refine_tgs = 128), TG = (128, 1, 1).
template <uint BM>
static inline void epm_head_refine_blocks_impl(
    const device bfloat*   x,
    const device uint32_t* w,
    const device bfloat*   scales,
    const device bfloat*   biases,
    const device uint32_t* surv_blocks,
    const device uint32_t* surv_count,
    const device float2*   cs_l2,
    const device float*    guard,
    const device float*    row_glb,
    const device bfloat*   stats_or_scales,
    device float*          partial_vals,
    device int32_t*        partial_idxs,
    constant EpmBlockPruneParams& p,
    threadgroup half*      xs,
    threadgroup float*     tg_thresh,
    threadgroup uint*      tg_cand,
    threadgroup float*     tg_bv,
    threadgroup int*       tg_bi,
    uint3 gid, uint sg, uint lane
) {
    constexpr uint BN = 64u, BK_PAD = 136u, NT = 2u, NR_SG = 16u, TM = BM / 8u;

    if ((p.mode_flags & 4u) != 0u && surv_count[1] <= EPM_HEAD_ROW_CAP) return;

    const uint M   = min(p.M, BM);
    const uint tid = sg * 32u + lane;
    const uint cnt = surv_count[0];
    if (gid.x >= cnt) {
        if (tid < M) {
            const ulong idx = ulong(tid) * ulong(p.refine_tgs) + ulong(gid.x);
            partial_vals[idx] = epm_neg_inf();
            partial_idxs[idx] = -1;
        }
        return;
    }

    const ulong Kw = ulong(p.w_stride);
    const ulong Kg = ulong(p.g_stride);

    // Fast Path A (sparse normal peaked tokens OR M < 4): exact FP32 multi-row Q6 loading weights ONCE!
    // Stores best_v/best_i directly in tg_bv/tg_bi and processes 8-row halves (keeps BM=16 lean in regs!).
    if (cnt <= 128u || M < 4u) {
        const uint lk = lane << 4u;
        if (tid < M * 4u) { tg_bv[tid] = epm_neg_inf(); tg_bi[tid] = -1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint si = gid.x; si < cnt; si += p.refine_tgs) {
            const uint packed = surv_blocks[si];
            const uint blk    = packed & 0xFFFFu;
            const uint rmask  = packed >> 16u;
            const uint first  = blk * 64u + sg * 16u;
            const uint lim    = min(first + 16u, p.N);
            for (uint r_base = 0u; r_base < BM; r_base += 8u) {
                const uint rsub = (rmask >> r_base) & 0xFFu;
                if (rsub == 0u) continue;
                for (uint row_a = first; row_a < lim; row_a += 2u) {
                    const bool has_c = (row_a + 1u) < lim;
                    const uint row_c = has_c ? (row_a + 1u) : row_a;
                    const device uint32_t* wa_base = w + ulong(row_a) * Kw + ulong(lane) * 3ul;
                    const device uint32_t* wc_base = w + ulong(row_c) * Kw + ulong(lane) * 3ul;
                    const device bfloat* sa_p = scales + ulong(row_a) * Kg;
                    const device bfloat* ba_p = biases + ulong(row_a) * Kg;
                    const device bfloat* sc_p = scales + ulong(row_c) * Kg;
                    const device bfloat* bc_p = biases + ulong(row_c) * Kg;

                    float aa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    float ca[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint k = 0u; k < p.K; k += 512u) {
                        const uint g   = (k + lk) >> 6u;
                        const ulong kw = ulong(k >> 4u) * 3ul;
                        const uint qa0 = wa_base[kw], qa1 = wa_base[kw + 1ul], qa2 = wa_base[kw + 2ul];
                        const uint qc0 = wc_base[kw], qc1 = wc_base[kw + 1ul], qc2 = wc_base[kw + 2ul];
                        const float sa = float(sa_p[g]), ba = float(ba_p[g]);
                        const float sc = float(sc_p[g]), bc = float(bc_p[g]);
                        half4 wa0, wa1, wa2, wa3, wc0, wc1, wc2, wc3;
                        q4_q6_unpack16_h4(qa0, qa1, qa2, wa0, wa1, wa2, wa3);
                        q4_q6_unpack16_h4(qc0, qc1, qc2, wc0, wc1, wc2, wc3);
                        const float4 fa0 = float4(wa0), fa1 = float4(wa1), fa2 = float4(wa2), fa3 = float4(wa3);
                        const float4 fc0 = float4(wc0), fc1 = float4(wc1), fc2 = float4(wc2), fc3 = float4(wc3);

                        uint rm = rsub;
                        while (rm != 0u) {
                            const uint dr = ctz(rm);
                            rm &= (rm - 1u);
                            const device bfloat* xr = x + ulong(r_base + dr) * ulong(p.K) + k + lk;
                            float4 x0, x1, x2, x3;
                            q4_ld_bf16x8(xr,      x0, x1);
                            q4_ld_bf16x8(xr + 8u, x2, x3);
                            const float4 xsum = (x0 + x1) + (x2 + x3);
                            const float  sx   = (xsum.x + xsum.y) + (xsum.z + xsum.w);
                            const float  da   = dot(x0, fa0) + dot(x1, fa1) + dot(x2, fa2) + dot(x3, fa3);
                            const float  dc   = dot(x0, fc0) + dot(x1, fc1) + dot(x2, fc2) + dot(x3, fc3);
                            aa[dr] = fma(sa, da, fma(ba, sx, aa[dr]));
                            ca[dr] = fma(sc, dc, fma(bc, sx, ca[dr]));
                        }
                    }
                    uint rm = rsub;
                    while (rm != 0u) {
                        const uint dr = ctz(rm);
                        rm &= (rm - 1u);
                        const float av = float(bfloat(simd_sum(aa[dr])));
                        const float cv = float(bfloat(simd_sum(ca[dr])));
                        if (lane == 0u) {
                            const uint slot = (r_base + dr) * 4u + sg;
                            float bv = tg_bv[slot];
                            int   bi = tg_bi[slot];
                            if (epm_better(av, int(row_a), bv, bi)) { bv = av; bi = int(row_a); }
                            if (has_c && epm_better(cv, int(row_c), bv, bi)) { bv = cv; bi = int(row_c); }
                            tg_bv[slot] = bv; tg_bi[slot] = bi;
                        }
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < M) {
            float bv = tg_bv[lane * 4u + 0u];
            int   bi = tg_bi[lane * 4u + 0u];
            #pragma clang loop unroll(full)
            for (uint s = 1u; s < 4u; ++s) {
                if (epm_better(tg_bv[lane * 4u + s], tg_bi[lane * 4u + s], bv, bi)) {
                    bv = tg_bv[lane * 4u + s]; bi = tg_bi[lane * 4u + s];
                }
            }
            const ulong idx = ulong(lane) * ulong(p.refine_tgs) + ulong(gid.x);
            partial_vals[idx] = bv;
            partial_idxs[idx] = bi;
        }
        return;
    }

    // Fast Path B (dense high-entropy / flat worst-case, cnt > 128 && M >= 4):
    // Direct-Register BK=128 BN=64 Q6 MMA screen + rigorous per-column mma_ub >= tg_thresh[r]
    // canonical FP32 rescore via `epm_head_q6_row_val` (100% 0-ULP invariant across cnt=1..3880!).
    const bool packed_v2 = (p.mode_flags & 2u) != 0u;
    const uint sm    = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint sib   = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint g_off = sib >> 1u;
    const uint xr = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint x_col_off = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);

    if (tid < M * 4u) { tg_bv[tid] = epm_neg_inf(); tg_bi[tid] = -1; }
    if (tid < M)      { tg_thresh[tid] = row_glb[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint si = gid.x; si < cnt; si += p.refine_tgs) {
        const uint packed = surv_blocks[si];
        const uint blk    = packed & 0xFFFFu;
        const uint rmask  = packed >> 16u;
        const uint y_col  = blk * BN;
        if (y_col >= p.N) continue;

        const uint gn0 = y_col + sg * NR_SG + sm;
        const uint gn1 = gn0 + 8u;
        const bool ok0 = (gn0 < p.N), ok1 = (gn1 < p.N);
        const ushort wm0 = ok0 ? ushort(0xFFFFu) : ushort(0u);
        const ushort wm1 = ok1 ? ushort(0xFFFFu) : ushort(0u);
        const uint gn0_s = ok0 ? gn0 : (p.N - 1u);
        const uint gn1_s = ok1 ? gn1 : (p.N - 1u);
        const device uint32_t* w_base = w + ulong(gn0_s) * Kw + ulong(sib) * 6ul;
        const device ushort*   s_base = reinterpret_cast<const device ushort*>(scales + ulong(gn0_s) * Kg + g_off);
        const device ushort*   b_base = reinterpret_cast<const device ushort*>(biases + ulong(gn0_s) * Kg + g_off);
        const ulong dw1 = ulong(gn1_s - gn0_s) * Kw;
        const ulong dg1 = ulong(gn1_s - gn0_s) * Kg;

        simdgroup_float8x8 acc[TM][NT];
        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < TM; ++tm) {
            acc[tm][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[tm][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        float s2_0 = 0.0f, b2_0 = 0.0f, s2_1 = 0.0f, b2_1 = 0.0f;
        uint  w_bad0 = 0u, w_bad1 = 0u;

        const device uint2* wp0 = reinterpret_cast<const device uint2*>(w_base);
        uint2 pw0 = wp0[0], pw1 = wp0[1], pw2 = wp0[2];
        ushort2 psb = ushort2(s_base[0u], b_base[0u]) & wm0;

        for (uint k = 0u; k < p.K; k += 128u) {
            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < TM; ++tm) {
                const uint r = tm * 8u + xr;
                float4 f0 = float4(0.0f), f1 = float4(0.0f);
                if (r < M) {
                    q4_uint4_to_f32x2(*reinterpret_cast<const device uint4*>(x + ulong(r) * ulong(p.K) + k + xc), f0, f1);
                }
                threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(xs + r * BK_PAD + x_col_off);
                xd2[0] = half2(f0.xy); xd2[4] = half2(f0.zw); xd2[8] = half2(f1.xy); xd2[12] = half2(f1.zw);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nk = k + 128u;
            const ulong kw_cur = ulong(k >> 4u) * 3ul;
            const uint  kg_cur = k >> 6u;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                const uint2 c0 = pw0, c1 = pw1, c2 = pw2;
                const ushort2 cur_sb = psb;
                const float2 sf = as_type<float2>(uint2(cur_sb) << 16u);
                if (!packed_v2) {
                    const ushort as_x = cur_sb.x & 0x7FFFu, as_y = cur_sb.y & 0x7FFFu;
                    const uint wb_c = uint((as_x > 0x4440u) | (as_y > 0x467Au) | ((as_x != 0u) & (as_x < 0x3880u)) | ((as_y != 0u) & (as_y < 0x3880u)));
                    if (t == 0u) { s2_0 = fma(sf.x, sf.x, s2_0); b2_0 = fma(sf.y, sf.y, b2_0); w_bad0 |= wb_c; }
                    else         { s2_1 = fma(sf.x, sf.x, s2_1); b2_1 = fma(sf.y, sf.y, b2_1); w_bad1 |= wb_c; }
                }
                if (t == 0u) {
                    const device uint2* wp1 = reinterpret_cast<const device uint2*>(w_base + dw1 + kw_cur);
                    pw0 = wp1[0]; pw1 = wp1[1]; pw2 = wp1[2];
                    psb = ushort2(s_base[dg1 + kg_cur], b_base[dg1 + kg_cur]) & wm1;
                } else if (nk < p.K) {
                    const device uint2* wpn = reinterpret_cast<const device uint2*>(w_base + ulong(nk >> 4u) * 3ul);
                    pw0 = wpn[0]; pw1 = wpn[1]; pw2 = wpn[2];
                    psb = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]) & wm0;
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
                        #pragma clang loop unroll(full)
                        for (uint tm = 0u; tm < TM; ++tm) {
                            const threadgroup half* xb = xs + tm * 8u * BK_PAD + xoff;
                            simdgroup_half8x8 wf, xf;
                            simdgroup_load(xf, xb,       BK_PAD, ulong2(0, 0), true);
                            wf.thread_elements()[0]=h0.x; wf.thread_elements()[1]=h0.y; simdgroup_multiply_accumulate(acc[tm][t], wf, xf, acc[tm][t]);
                            simdgroup_load(xf, xb + 8u,  BK_PAD, ulong2(0, 0), true);
                            wf.thread_elements()[0]=h0.z; wf.thread_elements()[1]=h0.w; simdgroup_multiply_accumulate(acc[tm][t], wf, xf, acc[tm][t]);
                            simdgroup_load(xf, xb + 16u, BK_PAD, ulong2(0, 0), true);
                            wf.thread_elements()[0]=h1.x; wf.thread_elements()[1]=h1.y; simdgroup_multiply_accumulate(acc[tm][t], wf, xf, acc[tm][t]);
                            simdgroup_load(xf, xb + 24u, BK_PAD, ulong2(0, 0), true);
                            wf.thread_elements()[0]=h1.z; wf.thread_elements()[1]=h1.w; simdgroup_multiply_accumulate(acc[tm][t], wf, xf, acc[tm][t]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float sn0, bn0, sn1, bn1;
        uint  wb0, wb1;
        if (packed_v2) {
            const device float2* stats = reinterpret_cast<const device float2*>(stats_or_scales);
            const float2 st0 = stats[gn0_s];
            const float2 st1 = stats[gn1_s];
            wb0 = (as_type<uint>(st0.x) >> 31u); sn0 = st0.x; bn0 = st0.y;
            wb1 = (as_type<uint>(st1.x) >> 31u); sn1 = st1.x; bn1 = st1.y;
        } else {
            sn0 = sqrt(s2_0 + simd_shuffle_xor(s2_0, 8u));
            bn0 = sqrt(b2_0 + simd_shuffle_xor(b2_0, 8u));
            wb0 = w_bad0 | simd_shuffle_xor(w_bad0, 8u);
            sn1 = sqrt(s2_1 + simd_shuffle_xor(s2_1, 8u));
            bn1 = sqrt(b2_1 + simd_shuffle_xor(b2_1, 8u));
            wb1 = w_bad1 | simd_shuffle_xor(w_bad1, 8u);
        }

        // Build per-(row, sg) 16-bit contender bitmask of columns with `bad || mma_ub >= tg_thresh[r]`.
        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < TM; ++tm) {
            const uint m0 = tm * 8u + sib * 2u, m1 = m0 + 1u;
            const bool a0 = (m0 < M) && (((rmask >> m0) & 1u) != 0u);
            const bool a1 = (m1 < M) && (((rmask >> m1) & 1u) != 0u);
            const float2 mcs0 = a0 ? cs_l2[p.M + m0] : float2(0.0f);
            const float  mgd0 = a0 ? guard[p.M + m0] : 0.0f;
            const float  thr0 = a0 ? tg_thresh[m0]   : epm_neg_inf();
            const float2 mcs1 = a1 ? cs_l2[p.M + m1] : float2(0.0f);
            const float  mgd1 = a1 ? guard[p.M + m1] : 0.0f;
            const float  thr1 = a1 ? tg_thresh[m1]   : epm_neg_inf();
            uint cm0 = 0u, cm1 = 0u;

            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                const bool  ok_t = (t == 0u) ? ok0 : ok1;
                if (!ok_t) continue;
                const float sn = (t == 0u) ? sn0 : sn1;
                const float bn = (t == 0u) ? bn0 : bn1;
                const uint  wb = (t == 0u) ? wb0 : wb1;
                const uint  bit = 1u << (t * 8u + sm);
                const thread auto& f = acc[tm][t].thread_elements();
                if (a0) {
                    const float mid = f[0];
                    const float er  = fma(sn, mcs0.x, bn * mcs0.y);
                    const bool bad  = (wb != 0u)
                                   || ((as_type<uint>(mgd0) & 0x7F800000u) == 0x7F800000u)
                                   || ((as_type<uint>(mid)  & 0x7F800000u) == 0x7F800000u)
                                   || (as_type<uint>(er)   >= 0x6E000000u);
                    const float mub = bad ? as_type<float>(0x7F800000u) : (mid + fma(1.01f, er, fma(0.0045f, fabs(mid), mgd0)));
                    if (bad || mub >= thr0) cm0 |= bit;
                }
                if (a1) {
                    const float mid = f[1];
                    const float er  = fma(sn, mcs1.x, bn * mcs1.y);
                    const bool bad  = (wb != 0u)
                                   || ((as_type<uint>(mgd1) & 0x7F800000u) == 0x7F800000u)
                                   || ((as_type<uint>(mid)  & 0x7F800000u) == 0x7F800000u)
                                   || (as_type<uint>(er)   >= 0x6E000000u);
                    const float mub = bad ? as_type<float>(0x7F800000u) : (mid + fma(1.01f, er, fma(0.0045f, fabs(mid), mgd1)));
                    if (bad || mub >= thr1) cm1 |= bit;
                }
            }
            cm0 |= simd_shuffle_xor(cm0, 2u);  cm1 |= simd_shuffle_xor(cm1, 2u);
            cm0 |= simd_shuffle_xor(cm0, 4u);  cm1 |= simd_shuffle_xor(cm1, 4u);
            cm0 |= simd_shuffle_xor(cm0, 16u); cm1 |= simd_shuffle_xor(cm1, 16u);
            if (sm == 0u) {
                tg_cand[m0 * 4u + sg] = cm0;
                tg_cand[m1 * 4u + sg] = cm1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescore ONLY flagged contenders with exact canonical FP32 `epm_head_q6_row_val`!
        bool any_hit = false;
        for (uint r = 0u; r < M; ++r) {
            uint mask16 = tg_cand[r * 4u + sg];
            if (mask16 == 0u) continue;
            any_hit = true;
            const device bfloat* xr_p = x + ulong(r) * ulong(p.K);
            float bv = tg_bv[r * 4u + sg];
            int   bi = tg_bi[r * 4u + sg];
            while (mask16 != 0u) {
                const uint lc = ctz(mask16);
                mask16 &= (mask16 - 1u);
                const uint gn = y_col + sg * 16u + lc;
                const float v = epm_head_q6_row_val(xr_p, w, scales, biases, gn, Kw, Kg, p.K, lane);
                if (lane == 0u && epm_better(v, int(gn), bv, bi)) { bv = v; bi = int(gn); }
            }
            if (lane == 0u) { tg_bv[r * 4u + sg] = bv; tg_bi[r * 4u + sg] = bi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < M) {
            float mx = tg_thresh[tid];
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                const float sv = tg_bv[tid * 4u + s];
                if (tg_bi[tid * 4u + s] >= 0 && sv > mx) mx = sv;
            }
            tg_thresh[tid] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        (void)any_hit;
    }

    if (sg == 0u && lane < M) {
        float bv = tg_bv[lane * 4u + 0u];
        int   bi = tg_bi[lane * 4u + 0u];
        #pragma clang loop unroll(full)
        for (uint s = 1u; s < 4u; ++s) {
            if (epm_better(tg_bv[lane * 4u + s], tg_bi[lane * 4u + s], bv, bi)) {
                bv = tg_bv[lane * 4u + s]; bi = tg_bi[lane * 4u + s];
            }
        }
        const ulong idx = ulong(lane) * ulong(p.refine_tgs) + ulong(gid.x);
        partial_vals[idx] = bv;
        partial_idxs[idx] = bi;
    }
}

#define EPM_REFINE_BLOCKS_KERNEL(NAME, BM) \
kernel void NAME( \
    const device bfloat*   x               [[buffer(0)]], \
    const device uint32_t* w               [[buffer(1)]], \
    const device bfloat*   scales          [[buffer(2)]], \
    const device bfloat*   biases          [[buffer(3)]], \
    const device uint32_t* surv_blocks     [[buffer(4)]], \
    const device uint32_t* surv_count      [[buffer(5)]], \
    const device float2*   cs_l2           [[buffer(6)]], \
    const device float*    guard           [[buffer(7)]], \
    const device float*    row_glb         [[buffer(8)]], \
    const device bfloat*   stats_or_scales [[buffer(9)]], \
    device float*          partial_vals    [[buffer(10)]], \
    device int32_t*        partial_idxs    [[buffer(11)]], \
    constant EpmBlockPruneParams& p        [[buffer(12)]], \
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    alignas(16) threadgroup half  xs[BM * 136u]; \
    threadgroup float             tg_thresh[BM]; \
    threadgroup uint              tg_cand[BM * 4u]; \
    threadgroup float             tg_bv[BM * 4u]; \
    threadgroup int               tg_bi[BM * 4u]; \
    epm_head_refine_blocks_impl<BM>(x, w, scales, biases, surv_blocks, surv_count, cs_l2, guard, row_glb, stats_or_scales, partial_vals, partial_idxs, p, xs, tg_thresh, tg_cand, tg_bv, tg_bi, gid, sg, lane); \
}

EPM_REFINE_BLOCKS_KERNEL(qwen4_head_refine_blocks_m8,   8u)
EPM_REFINE_BLOCKS_KERNEL(qwen4_head_refine_blocks_m16, 16u)
#undef EPM_REFINE_BLOCKS_KERNEL

// Stage 1A (M = 2..4): Zero-shuffle pre-permuted FP16-pipe streaming QMV MSB-4 + Cauchy-Schwarz!
// Grid = (ceil(N / 64), 1, 1), TG = (128, 1, 1) (4 SGs x 16 rows/SG, RPS=2). ~6.64 ms @ M=4, 248k!
template <uint BM_Q>
static inline void epm_head_msb4_qmv_h16_impl(
    const device half*     x_h,
    const device float*    sx_in,
    const device float2*   cs_l2,
    const device float*    guard,
    const device uint32_t* w_msb4,
    const device bfloat*   scales,
    const device bfloat*   biases,
    device float*          block_ub,
    device uint32_t*       block_mkey,
    device half*           row_ub_f16,
    constant EpmBlockPruneParams& p,
    threadgroup half*      tg_rub,
    threadgroup float*     tg_ub,
    threadgroup uint*      tg_mk,
    uint3 gid, uint sg, uint lane
) {
    const uint blk   = gid.x;
    const uint y_col = blk * 64u;
    if (blk >= p.num_blocks || y_col >= p.N) return;

    const bool write_rub = (p.mode_flags & 4u) != 0u;
    const bool grp_lead = (lane & 3u) == 0u;
    const uint lk       = lane << 4u;
    const uint first    = y_col + sg * 16u;
    const uint lim      = min(first + 16u, p.N);

    float  best_ub[BM_Q];
    uint   best_mk[BM_Q];
    float2 cs_r[BM_Q];
    float  gd_r[BM_Q];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_Q; ++r) {
        best_ub[r] = epm_neg_inf();
        best_mk[r] = 0u;
        cs_r[r]    = (r < p.M) ? cs_l2[r] : float2(0.0f);
        gd_r[r]    = (r < p.M) ? guard[r] : 0.0f;
    }

    const device uint2* w_u2 = reinterpret_cast<const device uint2*>(w_msb4);
    if ((p.mode_flags & 2u) != 0u) {
        // Dedicated lean PACKED_V2 loop: 0 s2/b2/w_bad live regs, 1 base ptr per row, compile-time stride 144!
        const device float2* stats = reinterpret_cast<const device float2*>(scales);
        for (uint row = first; row < lim; row += 2u) {
            const bool has_b = (row + 1u) < lim;
            const uint r0 = row, r1 = has_b ? (row + 1u) : row;
            const device uint2* w_r0 = w_u2 + ulong(r0) * 144ul;
            const device uint2* w_r1 = w_u2 + ulong(r1) * 144ul;

            float a0[BM_Q], a1[BM_Q];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < BM_Q; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }

            for (uint k = 0u; k < 2048u; k += 512u) {
                const uint g   = (k + lk) >> 6u;
                const uint wbi = (k + lk) >> 4u;
                const uint2 pw0 = w_r0[wbi];
                const uint2 pw1 = w_r1[wbi];
                const half2 hsb0 = reinterpret_cast<const device half2*>(w_r0 + 128ul)[g];
                const half2 hsb1 = reinterpret_cast<const device half2*>(w_r1 + 128ul)[g];
                const float sc0 = float(hsb0.x), bi0 = float(hsb0.y);
                const float sc1 = float(hsb1.x), bi1 = float(hsb1.y);
                half4 q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
                epm_q4_unpack8_noshuf(pw0.x, q0_0, q0_1); epm_q4_unpack8_noshuf(pw0.y, q0_2, q0_3);
                epm_q4_unpack8_noshuf(pw1.x, q1_0, q1_1); epm_q4_unpack8_noshuf(pw1.y, q1_2, q1_3);

                #pragma clang loop unroll(full)
                for (uint r = 0u; r < BM_Q; ++r) {
                    const device half4* xr = reinterpret_cast<const device half4*>(x_h + ulong(r) * 2048ul + k + lk);
                    const half4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
                    const half4 h0 = fma(x0, q0_0, fma(x1, q0_1, fma(x2, q0_2, x3 * q0_3)));
                    const half4 h1 = fma(x0, q1_0, fma(x1, q1_1, fma(x2, q1_2, x3 * q1_3)));
                    const float d0 = (float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w));
                    const float d1 = (float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w));
                    a0[r] = fma(sc0, d0, a0[r]);
                    a1[r] = fma(sc1, d1, a1[r]);
                    if (grp_lead) {
                        const float sx_g = sx_in[ulong(r) * 32ul + g];
                        a0[r] = fma(bi0, sx_g, a0[r]);
                        a1[r] = fma(bi1, sx_g, a1[r]);
                    }
                }
            }
            const float2 st0 = stats[r0], st1 = stats[r1];
            const bool wb0 = (as_type<uint>(st0.x) & 0x80000000u) != 0u;
            const bool wb1 = (as_type<uint>(st1.x) & 0x80000000u) != 0u;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < BM_Q; ++r) {
                if (r >= p.M) continue;
                const float m0 = simd_sum(a0[r]);
                const float m1 = simd_sum(a1[r]);
                if (lane == 0u) {
                    const float er0 = fma(st0.x, cs_r[r].x, st0.y * cs_r[r].y);
                    const bool bad0 = wb0
                                   || ((as_type<uint>(gd_r[r]) & 0x7F800000u) == 0x7F800000u)
                                   || ((as_type<uint>(m0)      & 0x7F800000u) == 0x7F800000u)
                                   || (as_type<uint>(er0) >= 0x6E000000u);
                    const float u0 = bad0 ? as_type<float>(0x7F800000u) : (m0 + fma(1.005f, er0, fma(0.0045f, fabs(m0), gd_r[r])));
                    const uint  k0 = bad0 ? 0u : (((epm_f32_to_ordered_u32(m0) >> 18u) << 18u) | (r0 & 0x3FFFFu));
                    if (write_rub) tg_rub[r * 64u + (r0 - y_col)] = epm_f32_to_half_ceil(u0);
                    best_ub[r] = max(best_ub[r], u0);
                    best_mk[r] = max(best_mk[r], k0);
                    if (has_b) {
                        const float er1 = fma(st1.x, cs_r[r].x, st1.y * cs_r[r].y);
                        const bool bad1 = wb1
                                       || ((as_type<uint>(gd_r[r]) & 0x7F800000u) == 0x7F800000u)
                                       || ((as_type<uint>(m1)      & 0x7F800000u) == 0x7F800000u)
                                       || (as_type<uint>(er1) >= 0x6E000000u);
                        const float u1 = bad1 ? as_type<float>(0x7F800000u) : (m1 + fma(1.005f, er1, fma(0.0045f, fabs(m1), gd_r[r])));
                        const uint  k1 = bad1 ? 0u : (((epm_f32_to_ordered_u32(m1) >> 18u) << 18u) | (r1 & 0x3FFFFu));
                        if (write_rub) tg_rub[r * 64u + (r1 - y_col)] = epm_f32_to_half_ceil(u1);
                        best_ub[r] = max(best_ub[r], u1);
                        best_mk[r] = max(best_mk[r], k1);
                    }
                }
            }
        }
    } else {
        for (uint row = first; row < lim; row += 2u) {
            const bool has_b = (row + 1u) < lim;
            const uint r0 = row, r1 = has_b ? (row + 1u) : row;

            float a0[BM_Q], a1[BM_Q];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < BM_Q; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
            float s2_0 = 0.0f, b2_0 = 0.0f, s2_1 = 0.0f, b2_1 = 0.0f;
            uint w_bad0 = 0u, w_bad1 = 0u;

            for (uint k = 0u; k < 2048u; k += 512u) {
                const uint g   = (k + lk) >> 6u;
                const uint wbi = (k + lk) >> 4u;
                const uint2 pw0 = w_u2[ulong(r0) * 128ul + wbi];
                const uint2 pw1 = w_u2[ulong(r1) * 128ul + wbi];
                half4 q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
                epm_q4_unpack8_noshuf(pw0.x, q0_0, q0_1); epm_q4_unpack8_noshuf(pw0.y, q0_2, q0_3);
                epm_q4_unpack8_noshuf(pw1.x, q1_0, q1_1); epm_q4_unpack8_noshuf(pw1.y, q1_2, q1_3);

                const ushort rs0 = as_type<ushort>(scales[ulong(r0) * 32ul + g]);
                const ushort rb0 = as_type<ushort>(biases[ulong(r0) * 32ul + g]);
                const ushort rs1 = as_type<ushort>(scales[ulong(r1) * 32ul + g]);
                const ushort rb1 = as_type<ushort>(biases[ulong(r1) * 32ul + g]);
                const float s0 = as_type<float>(uint(rs0) << 16u);
                const float b0 = as_type<float>(uint(rb0) << 16u);
                const float s1 = as_type<float>(uint(rs1) << 16u);
                const float b1 = as_type<float>(uint(rb1) << 16u);
                const float sc0 = 4.0f * s0, bi0 = fma(1.5f, s0, b0);
                const float sc1 = 4.0f * s1, bi1 = fma(1.5f, s1, b1);

                if (grp_lead) {
                    const ushort as0 = rs0 & 0x7FFFu, ab0 = rb0 & 0x7FFFu;
                    const ushort as1 = rs1 & 0x7FFFu, ab1 = rb1 & 0x7FFFu;
                    w_bad0 |= uint((as0 > 0x4440u) | (ab0 > 0x467Au) | ((as0 != 0u) & (as0 < 0x3880u)) | ((ab0 != 0u) & (ab0 < 0x3880u)));
                    w_bad1 |= uint((as1 > 0x4440u) | (ab1 > 0x467Au) | ((as1 != 0u) & (as1 < 0x3880u)) | ((ab1 != 0u) & (ab1 < 0x3880u)));
                    s2_0 = fma(s0, s0, s2_0); b2_0 = fma(b0, b0, b2_0);
                    s2_1 = fma(s1, s1, s2_1); b2_1 = fma(b1, b1, b2_1);
                }

                #pragma clang loop unroll(full)
                for (uint r = 0u; r < BM_Q; ++r) {
                    const device half4* xr = reinterpret_cast<const device half4*>(x_h + ulong(r) * 2048ul + k + lk);
                    const half4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
                    const half4 h0 = fma(x0, q0_0, fma(x1, q0_1, fma(x2, q0_2, x3 * q0_3)));
                    const half4 h1 = fma(x0, q1_0, fma(x1, q1_1, fma(x2, q1_2, x3 * q1_3)));
                    const float d0 = (float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w));
                    const float d1 = (float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w));
                    a0[r] = fma(sc0, d0, a0[r]);
                    a1[r] = fma(sc1, d1, a1[r]);
                    if (grp_lead) {
                        const float sx_g = sx_in[ulong(r) * 32ul + g];
                        a0[r] = fma(bi0, sx_g, a0[r]);
                        a1[r] = fma(bi1, sx_g, a1[r]);
                    }
                }
            }
            const float sn0 = sqrt(simd_sum(s2_0)), bn0 = sqrt(simd_sum(b2_0));
            const float sn1 = sqrt(simd_sum(s2_1)), bn1 = sqrt(simd_sum(b2_1));
            const bool wb0 = simd_any(w_bad0 != 0u), wb1 = simd_any(w_bad1 != 0u);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < BM_Q; ++r) {
                if (r >= p.M) continue;
                const float m0 = simd_sum(a0[r]);
                const float m1 = simd_sum(a1[r]);
                if (lane == 0u) {
                    const float er0 = fma(sn0, cs_r[r].x, bn0 * cs_r[r].y);
                    const bool bad0 = wb0
                                   || ((as_type<uint>(gd_r[r]) & 0x7F800000u) == 0x7F800000u)
                                   || ((as_type<uint>(m0)      & 0x7F800000u) == 0x7F800000u)
                                   || (as_type<uint>(er0) >= 0x6E000000u);
                    const float u0 = bad0 ? as_type<float>(0x7F800000u) : (m0 + fma(1.005f, er0, fma(0.0045f, fabs(m0), gd_r[r])));
                    const uint  k0 = bad0 ? 0u : (((epm_f32_to_ordered_u32(m0) >> 18u) << 18u) | (r0 & 0x3FFFFu));
                    if (write_rub) tg_rub[r * 64u + (r0 - y_col)] = epm_f32_to_half_ceil(u0);
                    best_ub[r] = max(best_ub[r], u0);
                    best_mk[r] = max(best_mk[r], k0);
                    if (has_b) {
                        const float er1 = fma(sn1, cs_r[r].x, bn1 * cs_r[r].y);
                        const bool bad1 = wb1
                                       || ((as_type<uint>(gd_r[r]) & 0x7F800000u) == 0x7F800000u)
                                       || ((as_type<uint>(m1)      & 0x7F800000u) == 0x7F800000u)
                                       || (as_type<uint>(er1) >= 0x6E000000u);
                        const float u1 = bad1 ? as_type<float>(0x7F800000u) : (m1 + fma(1.005f, er1, fma(0.0045f, fabs(m1), gd_r[r])));
                        const uint  k1 = bad1 ? 0u : (((epm_f32_to_ordered_u32(m1) >> 18u) << 18u) | (r1 & 0x3FFFFu));
                        if (write_rub) tg_rub[r * 64u + (r1 - y_col)] = epm_f32_to_half_ceil(u1);
                        best_ub[r] = max(best_ub[r], u1);
                        best_mk[r] = max(best_mk[r], k1);
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_Q; ++r) { tg_ub[r * 4u + sg] = best_ub[r]; tg_mk[r * 4u + sg] = best_mk[r]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < min(p.M, BM_Q)) {
        const float u0 = max(tg_ub[lane * 4u + 0u], tg_ub[lane * 4u + 1u]);
        const float u1 = max(tg_ub[lane * 4u + 2u], tg_ub[lane * 4u + 3u]);
        const uint  m0 = max(tg_mk[lane * 4u + 0u], tg_mk[lane * 4u + 1u]);
        const uint  m1 = max(tg_mk[lane * 4u + 2u], tg_mk[lane * 4u + 3u]);
        const ulong out_off = ulong(lane) * ulong(p.num_blocks) + ulong(blk);
        block_ub[out_off]   = max(u0, u1);
        block_mkey[out_off] = max(m0, m1);
    }
    if (write_rub) {
        const uint M_eff = min(p.M, BM_Q);
        const uint tid = sg * 32u + lane;
        if ((p.N & 7u) == 0u && (y_col + 64u) <= p.N) {
            if (tid < M_eff * 8u) {
                const uint r_w = tid >> 3u, c8 = tid & 7u;
                reinterpret_cast<device uint4*>(row_ub_f16 + ulong(r_w) * ulong(p.N) + ulong(y_col))[c8] =
                    reinterpret_cast<threadgroup uint4*>(tg_rub)[r_w * 8u + c8];
            }
        } else if (tid < 64u) {
            const uint gn = y_col + tid;
            if (gn < p.N) {
                for (uint r_w = 0u; r_w < M_eff; ++r_w) row_ub_f16[ulong(r_w) * ulong(p.N) + ulong(gn)] = tg_rub[r_w * 64u + tid];
            }
        }
    }
}

#define EPM_QMV_H16_KERNEL(NAME, BM_Q) \
kernel void NAME( \
    const device half*     x_h        [[buffer(0)]], \
    const device float*    sx_in      [[buffer(1)]], \
    const device float2*   cs_l2      [[buffer(2)]], \
    const device float*    guard      [[buffer(3)]], \
    const device uint32_t* w_msb4     [[buffer(4)]], \
    const device bfloat*   scales     [[buffer(5)]], \
    const device bfloat*   biases     [[buffer(6)]], \
    device float*          block_ub   [[buffer(7)]], \
    device uint32_t*       block_mkey [[buffer(8)]], \
    device half*           row_ub_f16 [[buffer(9)]], \
    constant EpmBlockPruneParams& p   [[buffer(10)]], \
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    alignas(16) threadgroup half tg_rub[BM_Q * 64u]; \
    threadgroup float tg_ub[BM_Q * 4u]; \
    threadgroup uint  tg_mk[BM_Q * 4u]; \
    epm_head_msb4_qmv_h16_impl<BM_Q>(x_h, sx_in, cs_l2, guard, w_msb4, scales, biases, block_ub, block_mkey, row_ub_f16, p, tg_rub, tg_ub, tg_mk, gid, sg, lane); \
}

EPM_QMV_H16_KERNEL(qwen4_head_msb4_bp_qmv_m1, 1u)
EPM_QMV_H16_KERNEL(qwen4_head_msb4_bp_qmv_m2, 2u)
EPM_QMV_H16_KERNEL(qwen4_head_msb4_bp_qmv_m3, 3u)
#undef EPM_QMV_H16_KERNEL
