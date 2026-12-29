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
        tile[l.y][l.x] = as_type<ushort>(half(clamp(v, -65504.0f, 65504.0f)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dst[base + l.y * 256 + l.x] = tile[l.x][l.y];
    } else {
        tile[l.y][l.x] = as_type<ushort>(bfloat(float(as_type<half>(src[base + l.y * 256 + l.x]))));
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
    uint32_t n_tokens, hidden_size, hc_count, flags;
};
static_assert(sizeof(EpmMtpFuseParams) == 16u, "EpmMtpFuseParams must be 16 bytes");

struct alignas(16) EpmArgmaxParams {
    uint32_t batch, vocab_size, num_blocks, write_vals;
};
static_assert(sizeof(EpmArgmaxParams) == 16u, "EpmArgmaxParams must be 16 bytes");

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
    const uint h_n = ((p.flags & 1u) != 0u) ? (n >> 1u) : n;

    if ((D & 7u) == 0u && HC == 4u) {
        const uint d0 = gid.x << 3u;
        if (d0 >= D) return;
        const size_t e_base = size_t(n) * size_t(D) + size_t(d0);
        const size_t h_in   = size_t(h_n) * 4ul * size_t(D) + size_t(d0);
        const size_t h_out  = size_t(n) * 4ul * size_t(D) + size_t(d0);
        const size_t Ds = size_t(D);
        float4 e0, e1, ha[4], hb[4];
        q4_ld_bf16x8(proj_e + e_base, e0, e1);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) q4_ld_bf16x8(proj_h + h_in + size_t(s) * Ds, ha[s], hb[s]);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) q4_st_bf16x8(h_mtp + h_out + size_t(s) * Ds, e0 + ha[s], e1 + hb[s]);
        return;
    }

    const uint d0 = gid.x << 2u;
    if (d0 >= D) return;
    const size_t e_base = size_t(n) * size_t(D) + size_t(d0);
    const size_t h_in   = size_t(h_n) * size_t(HC) * size_t(D) + size_t(d0);
    const size_t h_out  = size_t(n) * size_t(HC) * size_t(D) + size_t(d0);
    if ((D & 3u) == 0u) {
        const float4 ev = q4_ld_bf16x4(proj_e + e_base);
        for (uint s = 0u; s < HC; ++s) {
            const size_t off_i = h_in + size_t(s) * size_t(D);
            const size_t off_o = h_out + size_t(s) * size_t(D);
            q4_st_bf16x4(h_mtp + off_o, ev + q4_ld_bf16x4(proj_h + off_i));
        }
    } else {
        const uint rem = min(4u, D - d0);
        float ev[4];
        for (uint k = 0u; k < rem; ++k) ev[k] = float(proj_e[e_base + k]);
        for (uint s = 0u; s < HC; ++s) {
            const size_t off_i = h_in + size_t(s) * size_t(D);
            const size_t off_o = h_out + size_t(s) * size_t(D);
            for (uint k = 0u; k < rem; ++k) h_mtp[off_o + k] = bfloat(ev[k] + float(proj_h[off_i + k]));
        }
    }
}

// ============================================================================
// 5a. qwen4_mtp_embed_and_norm (MTP Front-End Mega-Fusion)
// ============================================================================

struct alignas(16) EpmMtpEmbNormParams {
    uint32_t rows, vocab_size, dim, hc_count, ones_centered;
    float    eps;
    uint32_t flags, alt_tok_off;
};
static_assert(sizeof(EpmMtpEmbNormParams) == 32u, "EpmMtpEmbNormParams must be 32 bytes");

// Fused Q8_g64 embed lookup + pre_fc_norm_embed + pre_fc_norm_hidden (0-ULP bit-exact).
// Grid = (2, rows, 1), TG = (256, 1, 1) (dim == 2048, hc_count == 4).
// Eliminates 2 dispatches + 1 barrier + embed_step DRAM round-trip per MTP step.
// flags bit 0: beam2_expand (rows = 2*B; even=trunk, odd=alt at +alt_tok_off; norm_h emits B rows only)
// flags bit 1: src_stride2  (input tokens/hidden come from even rows [0, 2, ...] of a prior beam2 step)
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
    const bool beam2 = (p.flags & 1u) != 0u;
    const uint src_stride = ((p.flags & 2u) != 0u) ? 2u : 1u;

    if (tg_pos.x == 0u) {
        const uint tok_idx = beam2
            ? ((row & 1u) * p.alt_tok_off + (row >> 1u) * src_stride)
            : (row * src_stride);
        const int32_t tok = tokens[tok_idx];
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
        if (beam2 && row >= (p.rows >> 1u)) return;
        const uint sw = p.hc_count * D;
        const uint n_octs = sw >> 3u;
        const uint src_row = row * src_stride;
        const device uint4* x8 = reinterpret_cast<const device uint4*>(hidden + size_t(src_row) * size_t(sw));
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

struct EpmGatherRowsParams { uint32_t batch, row_elems, src_idx[4], _pad0, _pad1; };
static_assert(sizeof(EpmGatherRowsParams) == 32u, "EpmGatherRowsParams must be 32 bytes");

kernel void qwen4_gather_last_rows(
    const device ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]],
    constant EpmGatherRowsParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]
) {
    const uint b = gid.y;
    if (b >= p.batch || b >= 4u) return;
    const size_t cols = size_t(p.row_elems), sb = size_t(p.src_idx[b]) * cols, db = size_t(b) * cols;
    if ((p.row_elems & 7u) == 0u) {
        if (gid.x < (p.row_elems >> 3u)) reinterpret_cast<device uint4*>(dst + db)[gid.x] = reinterpret_cast<const device uint4*>(src + sb)[gid.x];
    } else if ((p.row_elems & 3u) == 0u) {
        if (gid.x < (p.row_elems >> 2u)) reinterpret_cast<device ushort4*>(dst + db)[gid.x] = reinterpret_cast<const device ushort4*>(src + sb)[gid.x];
    } else if (gid.x < p.row_elems) {
        dst[db + gid.x] = src[sb + gid.x];
    }
}

// ============================================================================
// 6. qwen4_argmax_bf16_248k (two-stage + single-stage)
// ============================================================================

kernel void qwen4_argmax_bf16_248k_stage1(
    const device bfloat* logits [[buffer(0)]], device float* partial_vals [[buffer(1)]],
    device int32_t* partial_idxs [[buffer(2)]], constant EpmArgmaxParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]], uint2 tg_dim [[threads_per_threadgroup]]
) {
    const uint blk = tg_pos.x, b = tg_pos.y;
    if (b >= p.batch || blk >= p.num_blocks) return;
    const uint V = p.vocab_size, tg_size = tg_dim.x;
    const device bfloat* row = logits + size_t(b) * size_t(V);
    const size_t out_off = size_t(b) * size_t(p.num_blocks) + size_t(blk);
    threadgroup uint tg_o[32]; threadgroup int tg_i[32];

    if ((V & 7u) == 0u && tg_size <= 256u && (V >> 3u) <= p.num_blocks * tg_size) {
        const uint n_octs = V >> 3u, q_blk = blk * tg_size, q = q_blk + tid;
        if (q_blk >= n_octs) { if (tid == 0u) { partial_vals[out_off] = epm_neg_inf(); partial_idxs[out_off] = -1; } return; }
        uint best_key = 0u;
        if (q < n_octs) {
            const uint4 raw = reinterpret_cast<const device uint4*>(row)[q];
            const uint inv = 2047u - (tid << 3u);
            const uint4 k0 = (uint4(epm_bf16_ord4(as_type<ushort4>(raw.xy))) << 11u) | uint4(inv, inv - 1u, inv - 2u, inv - 3u);
            const uint4 k1 = (uint4(epm_bf16_ord4(as_type<ushort4>(raw.zw))) << 11u) | uint4(inv - 4u, inv - 5u, inv - 6u, inv - 7u);
            const uint4 km = max(k0, k1); best_key = max(max(km.x, km.y), max(km.z, km.w));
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
            const int bi = (ord >= 0x80u) ? int((q_blk << 3u) + (2047u - (best_key & 2047u))) : -1;
            partial_vals[out_off] = (bi >= 0) ? epm_ord_to_f32(ord, row, bi) : epm_neg_inf();
            partial_idxs[out_off] = bi;
        }
        return;
    }
    uint best_ord = 0u; int best_i = -1;
    epm_scan_ord_range(row, V, blk * tg_size + tid, p.num_blocks * tg_size, best_ord, best_i);
    if (epm_tg_argmax_t(best_ord, best_i, 0u, tg_o, tg_i, lane, sg, num_sg)) {
        partial_vals[out_off] = (best_i >= 0) ? epm_ord_to_f32(best_ord, row, best_i) : epm_neg_inf();
        partial_idxs[out_off] = best_i;
    }
}

kernel void qwen4_argmax_bf16_248k_stage2(
    const device float* partial_vals [[buffer(0)]], const device int32_t* partial_idxs [[buffer(1)]],
    device int32_t* out_idxs [[buffer(2)]], device float* out_vals [[buffer(3)]], constant EpmArgmaxParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]], uint2 tg_dim [[threads_per_threadgroup]]
) {
    const uint b = tg_pos.y;
    if (b >= p.batch) return;
    const size_t base = size_t(b) * size_t(p.num_blocks);
    float best_v = epm_neg_inf(); int best_i = -1;
    for (uint i = tid; i < p.num_blocks; i += tg_dim.x) {
        const float pv = partial_vals[base + i]; const int pi = partial_idxs[base + i];
        if (epm_better(pv, pi, best_v, best_i)) { best_v = pv; best_i = pi; }
    }
    threadgroup float tg_v[32]; threadgroup int tg_i[32];
    if (epm_tg_argmax_t(best_v, best_i, epm_neg_inf(), tg_v, tg_i, lane, sg, min(num_sg, (p.num_blocks + 31u) >> 5u))) {
        out_idxs[b] = (best_i >= 0) ? best_i : 0;
        if (p.write_vals != 0u) out_vals[b] = (best_i >= 0) ? best_v : epm_qnan();
    }
}

kernel void qwen4_argmax_bf16_248k(
    const device bfloat* logits [[buffer(0)]], device int32_t* out_idxs [[buffer(1)]],
    device float* out_vals [[buffer(2)]], constant EpmArgmaxParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]], uint2 tg_dim [[threads_per_threadgroup]]
) {
    const uint b = tg_pos.y;
    if (b >= p.batch) return;
    const uint V = p.vocab_size, tg_size = tg_dim.x;
    const device bfloat* row = logits + size_t(b) * size_t(V);
    uint best_ord = 0u; int best_i = -1;
    if ((V & 7u) == 0u) {
        const uint n_octs = V >> 3u; const device uint4* row8 = reinterpret_cast<const device uint4*>(row);
        for (uint q = tid; q < n_octs; q += tg_size) epm_update_oct(row8[q], int(q << 3u), best_ord, best_i);
    } else epm_scan_ord_range(row, V, tid, tg_size, best_ord, best_i);
    threadgroup uint tg_o[32]; threadgroup int tg_i[32];
    if (epm_tg_argmax_t(best_ord, best_i, 0u, tg_o, tg_i, lane, sg, num_sg))
        epm_store_argmax_final(out_idxs, out_vals, b, best_i, best_ord, row, p.write_vals);
}

// ============================================================================
// 7. Split Contiguous+Dynamic Shortlist & Full-Vocab Greedy Top-2 + Online-Softmax
//    + Fused Top-8 Exact FP32 Q6 Rescore (`qwen4_shortlist_top2_*`, M = 1..4)
//    - Scans contiguous [0..static_len) with zero indirection + scattered dyn_ids[0..dyn_len).
//    - Strided over blocks (num_blocks <= 2048) -> handles both 32k shortlists and full 248k
//      vocab in <= 163 KiB scratch with 15x less Stage-2 reduction traffic.
//    - PACKED_V2 inline half2(4*s, 1.5*s + b) (flags bit 0) avoids separate scale/bias reads.
// ============================================================================

struct alignas(16) EpmShortlistTop2Params {
    uint32_t M, N, K, w_stride;
    uint32_t g_stride, static_len, dyn_len, num_blocks;
    uint32_t flags, q6_w_stride, _pad0, _pad1;
};
static_assert(sizeof(EpmShortlistTop2Params) == 48u, "EpmShortlistTop2Params must be 48 bytes");

static inline float epm_hsum4(float4 v) { return (v.x + v.y) + (v.z + v.w); }
static inline bool  epm_is_finite(float v) { return (as_type<uint>(v) & 0x7FFFFFFFu) < 0x7F800000u; }

static inline float epm_dot_q16(float4 x0, float4 x1, float4 x2, float4 x3, half4 w0, half4 w1, half4 w2, half4 w3) {
    return dot(x0, float4(w0)) + dot(x1, float4(w1)) + dot(x2, float4(w2)) + dot(x3, float4(w3));
}

// Exact FP32 Q6 single-row dot product (1 simdgroup = 32 lanes, any K % 64 == 0).
static inline float epm_head_q6_row_val(
    const device bfloat* xr, const device uint32_t* w, const device bfloat* scales, const device bfloat* biases,
    uint row, ulong Kw, ulong Kg, uint K, uint lane
) {
    const device uint32_t* w_base = w + ulong(row) * Kw + ulong(lane) * 3ul;
    const device bfloat* s_p = scales + ulong(row) * Kg, *b_p = biases + ulong(row) * Kg;
    const uint lk = lane << 4u;
    float acc = 0.0f;
    for (uint k = 0u; k < K; k += 512u) {
        if (k + lk >= K) break;
        const uint g = (k + lk) >> 6u; const ulong kw = ulong(k >> 4u) * 3ul;
        half4 w0, w1, w2, w3; float4 x0, x1, x2, x3;
        q4_q6_unpack16_h4(w_base[kw], w_base[kw + 1ul], w_base[kw + 2ul], w0, w1, w2, w3);
        q4_ld_bf16x8(xr + k + lk, x0, x1); q4_ld_bf16x8(xr + k + lk + 8u, x2, x3);
        acc = fma(float(s_p[g]), epm_dot_q16(x0, x1, x2, x3, w0, w1, w2, w3), fma(float(b_p[g]), epm_hsum4((x0 + x1) + (x2 + x3)), acc));
    }
    return float(bfloat(simd_sum(acc)));
}

static inline void epm_top2_merge(
    float av1, int ai1, float av2, int ai2, float asx,
    thread float& v1, thread int& i1, thread float& v2, thread int& i2, thread float& sexp
) {
    if (ai1 < 0 || epm_isnan(av1)) return;
    if (i1 < 0) { v1 = av1; i1 = ai1; v2 = av2; i2 = ai2; sexp = asx; return; }
    if (av1 > v1) {
        const float d = (epm_is_finite(av1) && epm_is_finite(v1)) ? (v1 - av1) : -100.0f;
        sexp = (d > -80.0f ? sexp * fast::exp(d) : 0.0f) + asx;
        const float ov1 = v1; const int oi1 = i1; v1 = av1; i1 = ai1;
        if (ai2 != i1 && epm_better(av2, ai2, ov1, oi1)) { v2 = av2; i2 = ai2; }
        else if (oi1 != i1) { v2 = ov1; i2 = oi1; }
    } else {
        const float d = (av1 == v1) ? 0.0f : ((epm_is_finite(av1) && epm_is_finite(v1)) ? (av1 - v1) : -100.0f);
        sexp += (d > -80.0f ? asx * fast::exp(d) : 0.0f);
        if (av1 == v1 && ai1 < i1) {
            const float ov1 = v1; const int oi1 = i1; i1 = ai1;
            if (ai2 != i1 && epm_better(av2, ai2, ov1, oi1)) { v2 = av2; i2 = ai2; }
            else { v2 = ov1; i2 = oi1; }
        } else {
            if (ai1 != i1 && epm_better(av1, ai1, v2, i2)) { v2 = av1; i2 = ai1; }
            if (ai2 != i1 && epm_better(av2, ai2, v2, i2)) { v2 = av2; i2 = ai2; }
        }
    }
}

static inline void epm_top2_add(
    float v, int idx, thread float& v1, thread int& i1, thread float& v2, thread int& i2, thread float& sexp
) {
    epm_top2_merge(v, idx, epm_neg_inf(), -1, 1.0f, v1, i1, v2, i2, sexp);
}

static inline void epm_write_top2_out(
    device int32_t* out_i1, device float* out_p1, device int32_t* out_i2, device float* out_p2,
    uint b, int fi1, int fi2, float fv1, float fv2, float z, bool write_probs
) {
    out_i1[b] = (fi1 >= 0) ? fi1 : 0;
    if (write_probs) {
        out_p1[b] = (fi1 >= 0 && z > 0.0f) ? (1.0f / z) : 0.0f;
        out_i2[b] = (fi2 >= 0) ? fi2 : out_i1[b];
        float p2 = 0.0f;
        if (fi2 >= 0 && fi1 >= 0 && z > 0.0f) {
            if (epm_is_finite(fv1)) { const float d2 = fv2 - fv1; if (epm_is_finite(fv2) && d2 > -80.0f) p2 = fast::exp(d2) / z; }
            else if (fv2 == fv1) p2 = 1.0f / z;
        }
        out_p2[b] = p2;
    }
}

static inline uint epm_shortlist_resolve(
    uint idx, uint static_len, uint N, const device uint32_t* dyn_ids, thread bool& ok, uint fallback
) {
    const uint raw = (idx < static_len) ? idx : dyn_ids[idx - static_len];
    ok = (raw < N);
    return ok ? raw : fallback;
}

static inline void epm_shortlist_store_part(
    device float* part_v1, device int32_t* part_i1, device float* part_v2, device int32_t* part_i2, device float* part_sum,
    uint idx, float v1, int i1, float v2, int i2, float sx
) {
    part_v1[idx] = (i1 >= 0) ? v1 : epm_neg_inf(); part_i1[idx] = i1;
    part_v2[idx] = (i2 >= 0) ? v2 : epm_neg_inf(); part_i2[idx] = i2;
    part_sum[idx] = sx;
}

template <uint BITS, uint M>
kernel void qwen4_shortlist_top2_prob(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device uint32_t* dyn_ids [[buffer(4)]], device float* part_v1 [[buffer(5)]],
    device int32_t* part_i1 [[buffer(6)]], device float* part_v2 [[buffer(7)]],
    device int32_t* part_i2 [[buffer(8)]], device float* part_sum [[buffer(9)]],
    constant EpmShortlistTop2Params& p [[buffer(10)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (group.x >= p.num_blocks) return;
    constexpr uint NSG = 4u, PAIRS = (BITS == 6u) ? 2u : 1u, RPS = PAIRS * 2u, BLK_R = NSG * RPS;
    constexpr ulong WORDS = (BITS == 4u) ? 2ul : 3ul;
    const bool inline_sb = (BITS == 4u) && ((p.flags & 1u) != 0u);
    const uint tot_len = p.static_len + p.dyn_len, lk = lane << 4u;
    const ulong Kw = ulong(p.w_stride), Kg = ulong(p.g_stride);

    threadgroup float vs1[M][NSG], vs2[M][NSG], ss[M][NSG];
    threadgroup int   is1[M][NSG], is2[M][NSG];
    if (lane == 0u) for (uint r = 0u; r < M; ++r) { vs1[r][sg] = epm_neg_inf(); is1[r][sg] = -1; vs2[r][sg] = epm_neg_inf(); is2[r][sg] = -1; ss[r][sg] = 0.0f; }

    for (uint blk_base = group.x * BLK_R; blk_base < tot_len; blk_base += p.num_blocks * BLK_R) {
        for (uint pi = 0u; pi < PAIRS; ++pi) {
            const uint idx_a = blk_base + sg * RPS + pi * 2u;
            if (idx_a >= tot_len) break;
            bool ok_a, ok_c = false;
            const uint row_a = epm_shortlist_resolve(idx_a, p.static_len, p.N, dyn_ids, ok_a, 0u);
            const uint row_c = (idx_a + 1u < tot_len) ? epm_shortlist_resolve(idx_a + 1u, p.static_len, p.N, dyn_ids, ok_c, row_a) : row_a;
            const device uint32_t* wa_row = w + ulong(row_a) * Kw, *wc_row = w + ulong(row_c) * Kw;
            const device bfloat* sa_p = scales + ulong(row_a) * Kg, *ba_p = biases + ulong(row_a) * Kg, *sc_p = scales + ulong(row_c) * Kg, *bc_p = biases + ulong(row_c) * Kg;
            const device uint32_t* wa_base = wa_row + ulong(lane) * WORDS, *wc_base = wc_row + ulong(lane) * WORDS;

            float a[M] = {}, c[M] = {};
            for (uint k = 0u; k < p.K; k += 512u) {
                if (k + lk >= p.K) break;
                const uint g = (k + lk) >> 6u; const ulong kw = ulong(k >> 4u) * WORDS;
                uint2 pwa4, pwc4; uint qa0, qa1, qa2, qc0, qc1, qc2;
                if (BITS == 4u) { pwa4 = *reinterpret_cast<const device uint2*>(wa_base + kw); pwc4 = *reinterpret_cast<const device uint2*>(wc_base + kw); }
                else { qa0 = wa_base[kw]; qa1 = wa_base[kw + 1ul]; qa2 = wa_base[kw + 2ul]; qc0 = wc_base[kw]; qc1 = wc_base[kw + 1ul]; qc2 = wc_base[kw + 2ul]; }
                float sa, ba, sc, bc;
                if (inline_sb) {
                    const half2 sba = reinterpret_cast<const device half2*>(wa_row + ulong(p.K >> 3u))[g];
                    const half2 sbc = reinterpret_cast<const device half2*>(wc_row + ulong(p.K >> 3u))[g];
                    sa = float(sba.x); ba = float(sba.y); sc = float(sbc.x); bc = float(sbc.y);
                } else {
                    const float sa_r = float(sa_p[g]), ba_r = float(ba_p[g]), sc_r = float(sc_p[g]), bc_r = float(bc_p[g]);
                    sa = (BITS == 4u) ? (4.0f * sa_r) : sa_r; ba = (BITS == 4u) ? fma(1.5f, sa_r, ba_r) : ba_r;
                    sc = (BITS == 4u) ? (4.0f * sc_r) : sc_r; bc = (BITS == 4u) ? fma(1.5f, sc_r, bc_r) : bc_r;
                }
                half4 wa0, wa1, wa2, wa3, wc0, wc1, wc2, wc3;
                if (BITS == 4u) { q4_q4_unpack16_swar(pwa4, wa0, wa1, wa2, wa3); q4_q4_unpack16_swar(pwc4, wc0, wc1, wc2, wc3); }
                else            { q4_q6_unpack16_h4(qa0, qa1, qa2, wa0, wa1, wa2, wa3); q4_q6_unpack16_h4(qc0, qc1, qc2, wc0, wc1, wc2, wc3); }
                const device bfloat* xk = x + k + lk;
                #pragma unroll
                for (uint r = 0u; r < M; ++r) {
                    float4 x0, x1, x2, x3; const device bfloat* xr = xk + ulong(r) * ulong(p.K);
                    q4_ld_bf16x8(xr, x0, x1); q4_ld_bf16x8(xr + 8u, x2, x3);
                    const float sx = epm_hsum4((x0 + x1) + (x2 + x3));
                    a[r] = fma(sa, epm_dot_q16(x0, x1, x2, x3, wa0, wa1, wa2, wa3), fma(ba, sx, a[r]));
                    c[r] = fma(sc, epm_dot_q16(x0, x1, x2, x3, wc0, wc1, wc2, wc3), fma(bc, sx, c[r]));
                }
            }
            #pragma unroll
            for (uint r = 0u; r < M; ++r) {
                const float av = float(bfloat(simd_sum(a[r]))), cv = float(bfloat(simd_sum(c[r])));
                if (lane == 0u) {
                    float v1 = vs1[r][sg], v2 = vs2[r][sg], sx = ss[r][sg]; int i1 = is1[r][sg], i2 = is2[r][sg];
                    if (ok_a) epm_top2_add(av, int(row_a), v1, i1, v2, i2, sx);
                    if (ok_c) epm_top2_add(cv, int(row_c), v1, i1, v2, i2, sx);
                    vs1[r][sg] = v1; is1[r][sg] = i1; vs2[r][sg] = v2; is2[r][sg] = i2; ss[r][sg] = sx;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float v1 = epm_neg_inf(), v2 = epm_neg_inf(), sx = 0.0f; int i1 = -1, i2 = -1;
        for (uint s = 0u; s < NSG; ++s) epm_top2_merge(vs1[lane][s], is1[lane][s], vs2[lane][s], is2[lane][s], ss[lane][s], v1, i1, v2, i2, sx);
        epm_shortlist_store_part(part_v1, part_i1, part_v2, part_i2, part_sum, lane * p.num_blocks + group.x, v1, i1, v2, i2, sx);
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

// Zero-shuffle half2 SWAR unpack of Q4 nibbles: lo = (0,4), hi = (1,5) (w >> 8u for (2,6),(3,7)).
static inline half2 epm_q4_lo2_h2(uint w) { return as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - 1024.0h; }
static inline half2 epm_q4_hi2_h2(uint w) { return fma(as_type<half2>((w & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h); }

static inline void epm_q4_unpack8_noshuf(uint w, thread half4& q0, thread half4& q1) {
    q0 = half4(epm_q4_lo2_h2(w),       epm_q4_hi2_h2(w));
    q1 = half4(epm_q4_lo2_h2(w >> 8u), epm_q4_hi2_h2(w >> 8u));
}

static inline __attribute__((always_inline)) float epm_h16_dot4(
    half4 x0, half4 x1, half4 x2, half4 x3, half4 q0, half4 q1, half4 q2, half4 q3
) {
    const half4 h = fma(x0, q0, fma(x1, q1, fma(x2, q2, x3 * q3)));
    return (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
}

// Zero-shuffle half2 H16-TG MTP Shortlist Top-2 Stage 1 (PACKED_V2 inline sb, K = 2048, M = 1..4).
// TG=(256,1,1) (8 SGs x 32 rows/SG; maxThr=832 @ M=2 -> 3 TGs/core, 54-55.7 GB/s) + |x|>256 rescaling.
template <uint M>
kernel void qwen4_msb4_shortlist_top2_h16(
    const device bfloat*   x         [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device uint32_t* dyn_ids   [[buffer(2)]], device float* part_v1 [[buffer(3)]],
    device int32_t*        part_i1   [[buffer(4)]], device float* part_v2 [[buffer(5)]],
    device int32_t*        part_i2   [[buffer(6)]], device float* part_sum [[buffer(7)]],
    constant EpmShortlistTop2Params& p [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint NSG = 8u;
    if (group.x >= (p.num_blocks + NSG - 1u) / NSG) return;
    const uint tid = sg * 32u + lane;
    alignas(16) threadgroup half4 x_h[M * 512u];
    threadgroup float sx_tg[M * 32u], rmax_tg[M][NSG], tg_rscale[M];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < M; ++r) {
        float4 f0, f1;
        q4_ld_bf16x8(x + ulong(r) * 2048ul + ulong(tid) * 8ul, f0, f1);
        const float4 a0 = fabs(f0), a1 = fabs(f1), am = max(a0, a1);
        const bool has_nf = any(as_type<uint4>(a0) >= 0x7F800000u) || any(as_type<uint4>(a1) >= 0x7F800000u);
        const float lmax = simd_max(has_nf ? as_type<float>(0x7F800000u) : max(max(am.x, am.y), max(am.z, am.w)));
        if (lane == 0u) rmax_tg[r][sg] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rmax = max(max(max(rmax_tg[r][0], rmax_tg[r][1]), max(rmax_tg[r][2], rmax_tg[r][3])),
                               max(max(rmax_tg[r][4], rmax_tg[r][5]), max(rmax_tg[r][6], rmax_tg[r][7])));
        const bool ok_fin = epm_is_finite(rmax);
        const float sc = (ok_fin && rmax > 256.0f) ? (rmax * 0.00390625f) : 1.0f, inv_sc = ok_fin ? (1.0f / sc) : 0.0f;
        if (tid == 0u) tg_rscale[r] = ok_fin ? sc : as_type<float>(0x7FC00000u);
        const half4 h0 = half4(f0 * inv_sc), h1 = half4(f1 * inv_sc);
        x_h[r * 512u + tid * 2u] = half4(h0.x, h1.x, h0.y, h1.y); x_h[r * 512u + tid * 2u + 1u] = half4(h0.z, h1.z, h0.w, h1.w);
        const float4 s4 = float4(h0) + float4(h1);
        float sv = (s4.x + s4.y) + (s4.z + s4.w);
        sv += simd_shuffle_xor(sv, ushort(1u)); sv += simd_shuffle_xor(sv, ushort(2u)); sv += simd_shuffle_xor(sv, ushort(4u));
        if ((lane & 7u) == 0u) sx_tg[r * 32u + (tid >> 3u)] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint blk = group.x * NSG + sg;
    if (blk >= p.num_blocks) return;
    const uint tot_len = p.static_len + p.dyn_len, lk = lane << 4u;
    const bool grp_lead = (lane & 3u) == 0u;
    const device uint2* w_u2 = reinterpret_cast<const device uint2*>(w);
    float bv1[M], bv2[M], bsx[M]; int bi1[M], bi2[M];
    #pragma unroll
    for (uint r = 0u; r < M; ++r) { bv1[r] = epm_neg_inf(); bi1[r] = -1; bv2[r] = epm_neg_inf(); bi2[r] = -1; bsx[r] = 0.0f; }

    for (uint base = blk * 32u; base < tot_len; base += p.num_blocks * 32u) {
        const uint lim = min(base + 32u, tot_len);
        for (uint idx_a = base; idx_a < lim; idx_a += 2u) {
            bool ok_a, ok_c = false;
            const uint row_a = epm_shortlist_resolve(idx_a, p.static_len, p.N, dyn_ids, ok_a, 0u);
            const uint row_c = (idx_a + 1u < lim) ? epm_shortlist_resolve(idx_a + 1u, p.static_len, p.N, dyn_ids, ok_c, row_a) : row_a;
            const device uint2* wr0 = w_u2 + ulong(row_a) * 144ul, *wr1 = w_u2 + ulong(row_c) * 144ul;
            float a0[M] = {}, a1[M] = {};
            for (uint k = 0u; k < 2048u; k += 512u) {
                const uint g = (k + lk) >> 6u, wbi = (k + lk) >> 4u, xq = (k + lk) >> 2u;
                const uint2 pw0 = wr0[wbi], pw1 = wr1[wbi];
                const half2 hsb0 = reinterpret_cast<const device half2*>(wr0 + 128ul)[g], hsb1 = reinterpret_cast<const device half2*>(wr1 + 128ul)[g];
                const float sc0 = float(hsb0.x), bi0 = float(hsb0.y), sc1 = float(hsb1.x), bi1_f = float(hsb1.y);
                half4 q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
                epm_q4_unpack8_noshuf(pw0.x, q0_0, q0_1); epm_q4_unpack8_noshuf(pw0.y, q0_2, q0_3);
                epm_q4_unpack8_noshuf(pw1.x, q1_0, q1_1); epm_q4_unpack8_noshuf(pw1.y, q1_2, q1_3);
                #pragma unroll
                for (uint r = 0u; r < M; ++r) {
                    const threadgroup half4* xr = x_h + r * 512u + xq;
                    const half4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
                    a0[r] = fma(sc0, epm_h16_dot4(x0, x1, x2, x3, q0_0, q0_1, q0_2, q0_3), a0[r]);
                    a1[r] = fma(sc1, epm_h16_dot4(x0, x1, x2, x3, q1_0, q1_1, q1_2, q1_3), a1[r]);
                    if (grp_lead) { const float sx = sx_tg[r * 32u + g]; a0[r] = fma(bi0, sx, a0[r]); a1[r] = fma(bi1_f, sx, a1[r]); }
                }
            }
            #pragma unroll
            for (uint r = 0u; r < M; ++r) {
                const float rs = tg_rscale[r], av = float(bfloat(simd_sum(a0[r]) * rs)), cv = float(bfloat(simd_sum(a1[r]) * rs));
                if (lane == 0u) {
                    if (ok_a) epm_top2_add(av, int(row_a), bv1[r], bi1[r], bv2[r], bi2[r], bsx[r]);
                    if (ok_c) epm_top2_add(cv, int(row_c), bv1[r], bi1[r], bv2[r], bi2[r], bsx[r]);
                }
            }
        }
    }
    if (lane == 0u) for (uint r = 0u; r < M; ++r) epm_shortlist_store_part(part_v1, part_i1, part_v2, part_i2, part_sum, r * p.num_blocks + blk, bv1[r], bi1[r], bv2[r], bi2[r], bsx[r]);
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

// Stage 2: Reduces shortlist/full-vocab blocks (TG=256 = 8 SGs, Grid=(1, M, 1)) and, when flags bit 1 is set,
// rescores the global Top-8 distinct candidates in parallel with exact FP32 Q6 (1 row/SG, ~12 us).
kernel void qwen4_shortlist_top2_stage2(
    const device float*    part_v1  [[buffer(0)]], const device int32_t* part_i1 [[buffer(1)]],
    const device float*    part_v2  [[buffer(2)]], const device int32_t* part_i2 [[buffer(3)]],
    const device float*    part_sum [[buffer(4)]], const device bfloat* x [[buffer(5)]],
    const device uint32_t* w_q6     [[buffer(6)]], const device bfloat* scales [[buffer(7)]],
    const device bfloat*   biases   [[buffer(8)]], device int32_t* out_i1 [[buffer(9)]],
    device float*          out_p1   [[buffer(10)]], device int32_t* out_i2 [[buffer(11)]],
    device float*          out_p2   [[buffer(12)]], constant EpmShortlistTop2Params& p [[buffer(13)]],
    uint2 tg_pos [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],    uint sg  [[simdgroup_index_in_threadgroup]]
) {
    const uint b = tg_pos.y, nb = p.num_blocks, off = b * nb;
    if (b >= p.M) return;
    const bool do_rescore = (p.flags & 2u) != 0u, write_probs = (p.flags & 4u) != 0u;

    float v1 = epm_neg_inf(), v2 = epm_neg_inf(), sx = 0.0f; int i1 = -1, i2 = -1;
    for (uint i = tid; i < nb; i += 256u) epm_top2_merge(part_v1[off + i], part_i1[off + i], part_v2[off + i], part_i2[off + i], part_sum[off + i], v1, i1, v2, i2, sx);

    threadgroup float sg_cv[8][4], tv1[8], tv2[8], tsx[8], cand_mv[8], cand_qv[8], tg_raw_v1, tg_raw_sx;
    threadgroup int   sg_ci[8][4], ti1[8], ti2[8], cand_i[8];
    threadgroup uint  tg_ncand;
    if (do_rescore) {
        float lv1 = v1, lv2 = v2; int li1 = i1, li2 = i2;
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
    for (uint sh = 16u; sh > 0u; sh >>= 1u)
        epm_top2_merge(simd_shuffle_down(v1, sh), simd_shuffle_down(i1, sh), simd_shuffle_down(v2, sh), simd_shuffle_down(i2, sh), simd_shuffle_down(sx, sh), v1, i1, v2, i2, sx);
    if (lane == 0u) { tv1[sg] = v1; ti1[sg] = i1; tv2[sg] = v2; ti2[sg] = i2; tsx[sg] = sx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float fv1 = epm_neg_inf(), fv2 = epm_neg_inf(), fsx = 0.0f; int fi1 = -1, fi2 = -1;
        for (uint s = 0u; s < 8u; ++s) epm_top2_merge(tv1[s], ti1[s], tv2[s], ti2[s], tsx[s], fv1, fi1, fv2, fi2, fsx);
        tg_raw_v1 = fv1; tg_raw_sx = fsx;
        if (!do_rescore) { epm_write_top2_out(out_i1, out_p1, out_i2, out_p2, b, fi1, fi2, fv1, fv2, fsx, write_probs); tg_ncand = 0u; }
        else {
            uint nc = 0u;
            for (uint k = 0u; k < 8u; ++k) {
                float bv = epm_neg_inf(); int bi = -1;
                for (uint s = 0u; s < 8u; ++s) for (uint j = 0u; j < 4u; ++j) {
                    const int ci = sg_ci[s][j]; bool dup = (ci < 0);
                    for (uint c = 0u; !dup && c < nc; ++c) if (cand_i[c] == ci) dup = true;
                    if (!dup && epm_better(sg_cv[s][j], ci, bv, bi)) { bv = sg_cv[s][j]; bi = ci; }
                }
                if (bi < 0) break;
                cand_i[nc] = bi; cand_mv[nc] = bv; ++nc;
            }
            for (uint c = nc; c < 8u; ++c) { cand_i[c] = -1; cand_mv[c] = epm_neg_inf(); }
            tg_ncand = nc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!do_rescore) return;

    const uint nc = tg_ncand;
    if (sg < nc && cand_i[sg] >= 0 && uint(cand_i[sg]) < p.N) {
        const float qv = epm_head_q6_row_val(x + ulong(b) * ulong(p.K), w_q6, scales, biases, uint(cand_i[sg]), ulong(p.q6_w_stride), ulong(p.g_stride), p.K, lane);
        if (lane == 0u) cand_qv[sg] = epm_isnan(qv) ? epm_neg_inf() : qv;
    } else if (lane == 0u) cand_qv[sg] = epm_neg_inf();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float fq1 = epm_neg_inf(), fq2 = epm_neg_inf(), z_new = 0.0f; int fi1 = -1, fi2 = -1;
        for (uint c = 0u; c < nc; ++c) {
            const float qv = cand_qv[c]; const int ci = cand_i[c];
            if (epm_better(qv, ci, fq1, fi1)) { fq2 = fq1; fi2 = fi1; fq1 = qv; fi1 = ci; }
            else if (ci != fi1 && epm_better(qv, ci, fq2, fi2)) { fq2 = qv; fi2 = ci; }
        }
        if (write_probs && fi1 >= 0) {
            if (epm_is_finite(fq1)) {
                float s_cand_old = 0.0f; const float rv1 = tg_raw_v1;
                if (epm_is_finite(rv1)) for (uint c = 0u; c < nc; ++c) { const float dm = cand_mv[c] - rv1; if (epm_is_finite(cand_mv[c]) && dm > -80.0f && dm < 80.0f) s_cand_old += fast::exp(dm); }
                const float s_rest = max(0.0f, tg_raw_sx - s_cand_old), d_sh = epm_is_finite(rv1) ? (rv1 - fq1) : -100.0f;
                z_new = (d_sh > -80.0f && d_sh < 80.0f) ? (s_rest * fast::exp(d_sh)) : ((d_sh >= 80.0f && s_rest > 0.0f) ? 1e30f : 0.0f);
                for (uint c = 0u; c < nc; ++c) { const float dq = cand_qv[c] - fq1; if (epm_is_finite(cand_qv[c]) && dq > -80.0f && dq < 80.0f) z_new += fast::exp(dq); }
            } else { for (uint c = 0u; c < nc; ++c) if (cand_qv[c] == fq1) z_new += 1.0f; }
        }
        epm_write_top2_out(out_i1, out_p1, out_i2, out_p2, b, fi1, fi2, fq1, fq2, z_new, write_probs);
    }
}

// ============================================================================
// 8. Exact 0-ULP Block-Pruned MSB-4 + Canonical FP32 Q6 Refine Head (M = 1..16, K = 2048):
//    - Packer (`qwen4_head_pack_msb4_v2`): 1,152 B/row + static row_stats[N].
//    - Stage 0 (`prep_x_msb4_m8`): Cauchy-Schwarz L2 bounds for Stage 1 MSB-4 & Stage 3 Q6 MMA.
//    - Stage 1: M=1..3 -> H16-QMV (`bp_qmv_m{1..3}`); M=4..16 -> Direct-Reg MMA (`block_prune_m{8,16}`).
//    - Stage 2: union-block filter (`filter_blocks_m8`) + per-row survival (`filter_rows_m8`).
//    - Stage 3: canonical FP32 Q6 per-row refine (`refine_rows_m{8,16}`) + union-block fallback (`refine_blocks_m{8,16}`).
// ============================================================================

struct alignas(16) EpmBlockPruneParams {
    uint32_t M, N, K, w_stride;
    uint32_t g_stride, num_blocks, refine_tgs, mode_flags;
};
static_assert(sizeof(EpmBlockPruneParams) == 32u, "EpmBlockPruneParams must be 32 bytes");

constant uint EPM_HEAD_ROW_CAP = 65536u;

static inline uint epm_sb_is_bad(ushort as_s, ushort as_b) {
    return uint((as_s > 0x4440u) | (as_b > 0x467Au)
              | ((as_s != 0u) & (as_s < 0x3880u))
              | ((as_b != 0u) & (as_b < 0x3880u)));
}

// Rigorous round-toward-+Inf FP32 -> FP16 upper bound (0-ULP fail-closed, MSL §7.4 FTZ-proof).
static inline half epm_f32_to_half_ceil(float v) {
    const uint u = as_type<uint>(v), mag = u & 0x7FFFFFFFu;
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

static inline __attribute__((always_inline)) void epm_mma_h2(
    thread simdgroup_float8x8& acc, half2 h, thread const simdgroup_half8x8& xf
) {
    simdgroup_half8x8 wf;
    wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y;
    simdgroup_multiply_accumulate(acc, wf, xf, acc);
}

static inline __attribute__((always_inline)) void epm_bp_eval_ub_mk(
    float mid, float sn, float bn, float2 cs, float gd, bool row_bad, uint gn,
    thread float& uv, thread uint& mk
) {
    const float er = fma(sn, cs.x, bn * cs.y);
    const bool bad = row_bad
        || ((as_type<uint>(gd)  & 0x7F800000u) == 0x7F800000u)
        || ((as_type<uint>(mid) & 0x7F800000u) == 0x7F800000u)
        || (as_type<uint>(er)   >= 0x6E000000u);
    uv = bad ? as_type<float>(0x7F800000u) : (mid + fma(1.005f, er, fma(0.0045f, fabs(mid), gd)));
    mk = bad ? 0u : (((epm_f32_to_ordered_u32(mid) >> 18u) << 18u) | (gn & 0x3FFFFu));
}

static inline __attribute__((always_inline)) void epm_bp_simd_max8(thread float& u, thread uint& km) {
    u = max(u, simd_shuffle_xor(u, 2u));  km = max(km, simd_shuffle_xor(km, 2u));
    u = max(u, simd_shuffle_xor(u, 4u));  km = max(km, simd_shuffle_xor(km, 4u));
    u = max(u, simd_shuffle_xor(u, 16u)); km = max(km, simd_shuffle_xor(km, 16u));
}

static inline __attribute__((always_inline)) void epm_bp_store_block_4sg(
    threadgroup const float* tg_ub, threadgroup const uint* tg_mk,
    device float* block_ub, device uint32_t* block_mkey,
    uint num_blocks, uint blk, uint M, uint sg, uint lane
) {
    if (sg == 0u && lane < M) {
        const ulong out_off = ulong(lane) * ulong(num_blocks) + ulong(blk);
        block_ub[out_off]   = max(max(tg_ub[lane * 4u + 0u], tg_ub[lane * 4u + 1u]),
                                  max(tg_ub[lane * 4u + 2u], tg_ub[lane * 4u + 3u]));
        block_mkey[out_off] = max(max(tg_mk[lane * 4u + 0u], tg_mk[lane * 4u + 1u]),
                                  max(tg_mk[lane * 4u + 2u], tg_mk[lane * 4u + 3u]));
    }
}

static inline __attribute__((always_inline)) void epm_bp_store_row_ub(
    threadgroup half* tg_rub, device half* row_ub_f16, uint y_col, uint N, uint M, uint tid
) {
    if ((N & 7u) == 0u && (y_col + 64u) <= N) {
        const uint r_w = tid >> 3u, c8 = tid & 7u;
        if (r_w < M) {
            reinterpret_cast<device uint4*>(row_ub_f16 + ulong(r_w) * ulong(N) + ulong(y_col))[c8] =
                reinterpret_cast<threadgroup uint4*>(tg_rub)[r_w * 8u + c8];
        }
    } else if (tid < 64u) {
        const uint gn = y_col + tid;
        if (gn < N) {
            for (uint r_w = 0u; r_w < M; ++r_w) row_ub_f16[ulong(r_w) * ulong(N) + ulong(gn)] = tg_rub[r_w * 64u + tid];
        }
    }
}

static inline __attribute__((always_inline)) uint epm_tg_prefix_sum_256(
    uint keep, threadgroup uint* sg_cnt, uint lane, uint sg, thread uint& l_off, thread uint& sg_base
) {
    const uint n_sg = simd_sum(keep);
    l_off = simd_prefix_exclusive_sum(keep);
    if (lane == 0u) sg_cnt[sg] = n_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sg_base = 0u;
    uint chunk_tot = 0u;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) sg_base += sg_cnt[s];
        chunk_tot += sg_cnt[s];
    }
    return chunk_tot;
}

static inline __attribute__((always_inline)) void epm_refine_store_4sg(
    threadgroup const float* tg_bv, threadgroup const int* tg_bi,
    device float* partial_vals, device int32_t* partial_idxs,
    uint M, uint refine_tgs, uint gid_x, uint sg, uint lane
) {
    if (sg == 0u && lane < M) {
        float bv = tg_bv[lane * 4u + 0u];
        int   bi = tg_bi[lane * 4u + 0u];
        #pragma clang loop unroll(full)
        for (uint s = 1u; s < 4u; ++s) {
            if (epm_better(tg_bv[lane * 4u + s], tg_bi[lane * 4u + s], bv, bi)) {
                bv = tg_bv[lane * 4u + s]; bi = tg_bi[lane * 4u + s];
            }
        }
        const ulong idx = ulong(lane) * ulong(refine_tgs) + ulong(gid_x);
        partial_vals[idx] = bv;
        partial_idxs[idx] = bi;
    }
}

static inline uint2 epm_q6_to_msb4_u2(uint w0, uint w1, uint w2) {
    const uint p0 = ((w0 >>  2u) & 0xFu) | (((w0 >>  8u) & 0xFu) <<  4u) | (((w0 >> 14u) & 0xFu) <<  8u) | (((w0 >> 20u) & 0xFu) << 12u)
                  | (((w0 >> 26u) & 0xFu) << 16u) | (( w1         & 0xFu) << 20u) | (((w1 >>  6u) & 0xFu) << 24u) | (((w1 >> 12u) & 0xFu) << 28u);
    const uint p1 = ((w1 >> 18u) & 0xFu) | (((w1 >> 24u) & 0xFu) <<  4u) | ((((w1 >> 30u) | (w2 << 2u)) & 0xFu) << 8u) | (((w2 >> 4u) & 0xFu) << 12u)
                  | (((w2 >> 10u) & 0xFu) << 16u) | (((w2 >> 16u) & 0xFu) << 20u) | (((w2 >> 22u) & 0xFu) << 24u) | (((w2 >> 28u) & 0xFu) << 28u);
    return uint2(p0, p1);
}

// Load-time packer: builds contiguous 1,152 B/row (1,024 B MSB-4 nibbles + 128 B 32x half2(4*s, 1.5*s + b))
// and static row_stats[N] = float2(sqrt(s2), sqrt(b2)) (or float2(-1, -1) sentinel if any group is bad).
kernel void qwen4_head_pack_msb4_v2(
    const device uint32_t* w_q6 [[buffer(0)]], const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]], device uint32_t* pack_out [[buffer(3)]],
    device float2* stats_out [[buffer(4)]], device atomic_uint* bad_count [[buffer(5)]],
    constant uint4& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = gid.x * 4u + sg;
    if (row >= p.x) return;

    const device uint32_t* w_row = w_q6 + ulong(row) * ulong(p.z);
    device uint32_t* dst_row     = pack_out + ulong(row) * 288ul;

    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        const uint blk16 = lane * 4u + c; const ulong src_i = ulong(blk16) * 3ul;
        *reinterpret_cast<device uint2*>(dst_row + ulong(blk16) * 2ul) = epm_q6_to_msb4_u2(w_row[src_i], w_row[src_i + 1ul], w_row[src_i + 2ul]);
    }

    const ulong g_idx = ulong(row) * ulong(p.w) + ulong(lane);
    const ushort rs   = as_type<ushort>(scales[g_idx]), rb = as_type<ushort>(biases[g_idx]);
    const float  sf   = as_type<float>(uint(rs) << 16u), bf = as_type<float>(uint(rb) << 16u);
    const float  sc_f = 4.0f * sf, bi_f = fma(1.5f, sf, bf);
    const uint   as_bi = as_type<uint>(fabs(bi_f));
    const uint   bad_g = epm_sb_is_bad(rs & 0x7FFFu, rb & 0x7FFFu)
                       | uint((as_bi != 0u) & (as_bi < 0x38800000u));
    reinterpret_cast<device half2*>(dst_row + 256ul)[lane] = (bad_g != 0u) ? half2(0.0h, 0.0h) : half2(half(sc_f), half(bi_f));

    const float s2 = simd_sum(sf * sf), b2 = simd_sum(bf * bf);
    const bool  any_bad = simd_any(bad_g != 0u);
    if (lane == 0u) {
        stats_out[row] = any_bad ? float2(-1.0f, -1.0f) : float2(sqrt(s2), sqrt(b2));
        if (any_bad) atomic_fetch_add_explicit(bad_count, 1u, memory_order_relaxed);
    }
}

// Stage 0: Grid = (1, M, 1), TG = (32, 1, 1) (1 simdgroup/row, 1 lane per 64-elem group).
kernel void qwen4_head_prep_x_msb4_m8(
    const device bfloat* x [[buffer(0)]], device half* x_h_out [[buffer(1)]],
    device float* sx_out [[buffer(2)]], device float2* cs_l2_out [[buffer(3)]],
    device float* guard_out [[buffer(4)]], device uint32_t* surv_count [[buffer(5)]],
    constant EpmBlockPruneParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = tgid.y;
    if (r >= p.M) return;
    if (r == 0u && lane == 0u) {
        surv_count[0] = 0u;
        if ((p.mode_flags & 4u) != 0u) surv_count[1] = 0u;
    }

    const bool qmv_mode = (p.mode_flags & 1u) != 0u;
    const uint max_bits = qmv_mode ? 0x44000000u : 0x477FE000u;
    const ulong base_off = ulong(r) * 2048ul + ulong(lane) * 64ul;
    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + base_off);
    device half4*         xh = reinterpret_cast<device half4*>(x_h_out + base_off);
    float sx = 0.0f, ax = 0.0f, ftz_ax = 0.0f;
    uint bad_lane = 0u, bad_mma_lane = 0u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float4 f0 = float4(xr[i * 2u]), f1 = float4(xr[i * 2u + 1u]);
        const float4 a0 = fabs(f0), a1 = fabs(f1);
        const uint4  u0 = as_type<uint4>(a0), u1 = as_type<uint4>(a1);
        bad_lane     |= uint(any(u0 > max_bits) || any(u1 > max_bits));
        bad_mma_lane |= uint(any(u0 > 0x477FE000u) || any(u1 > 0x477FE000u));
        ftz_ax += epm_hsum4(select(float4(0.0f), a0, u0 < 0x38800000u) + select(float4(0.0f), a1, u1 < 0x38800000u));
        if (qmv_mode) {
            const half4 h0 = half4(clamp(f0, -512.0f, 512.0f)), h1 = half4(clamp(f1, -512.0f, 512.0f));
            xh[i * 2u + 0u] = half4(h0.x, h1.x, h0.y, h1.y);
            xh[i * 2u + 1u] = half4(h0.z, h1.z, h0.w, h1.w);
            sx += epm_hsum4(float4(h0) + float4(h1));
        }
        ax += epm_hsum4(a0 + a1);
    }
    const uint ax_sub = uint(ax > 0.0f && as_type<uint>(ax) < 0x38800000u);
    bad_lane |= ax_sub; bad_mma_lane |= ax_sub;
    if (qmv_mode) sx_out[ulong(r) * 32ul + ulong(lane)] = sx;

    const float es_g  = fma(62.0f, ftz_ax, fma(qmv_mode ? 1.65f : 1.60f, ax, 5.0e-4f));
    const float eb_g  = fma(1.0f,  ftz_ax, fma(0.002f, ax, 1.0e-5f));
    const float mes_g = (ax == 0.0f) ? 0.0f : fma(64.0f, ftz_ax, fma(0.065f, ax, 5.0e-4f));
    const float meb_g = (ax == 0.0f) ? 0.0f : fma(1.05f, ftz_ax, fma(0.0012f, ax, 1.0e-5f));
    const float es2 = simd_sum(es_g * es_g), eb2 = simd_sum(eb_g * eb_g), mes2 = simd_sum(mes_g * mes_g), meb2 = simd_sum(meb_g * meb_g);
    const float tot_ax = simd_sum(ax);
    const bool  any_bad     = simd_any(bad_lane != 0u)     || (as_type<uint>(tot_ax) >= 0x4F000000u);
    const bool  any_bad_mma = simd_any(bad_mma_lane != 0u) || (as_type<uint>(tot_ax) >= 0x4F000000u);
    if (lane == 0u) {
        cs_l2_out[r]       = float2(sqrt(es2), sqrt(eb2));
        guard_out[r]       = any_bad ? as_type<float>(0x7F800000u) : fma(tot_ax, 2.0e-6f, 2.0e-4f);
        cs_l2_out[p.M + r] = float2(sqrt(mes2), sqrt(meb2));
        guard_out[p.M + r] = any_bad_mma ? as_type<float>(0x7F800000u) : ((tot_ax == 0.0f) ? 0.0f : fma(tot_ax, 6.5e-5f, 2.0e-4f));
    }
}

static inline __attribute__((always_inline)) void epm_bp_mma_step_tn4(
    threadgroup const half* xs_p, half2 h0, half2 h1, half2 h2, half2 h3,
    thread simdgroup_float8x8& acc0, thread simdgroup_float8x8& acc1,
    thread simdgroup_float8x8& acc2, thread simdgroup_float8x8& acc3
) {
    simdgroup_half8x8 xf;
    simdgroup_load(xf, xs_p, 136u, ulong2(0, 0), true);
    epm_mma_h2(acc0, h0, xf); epm_mma_h2(acc1, h1, xf); epm_mma_h2(acc2, h2, xf); epm_mma_h2(acc3, h3, xf);
}

// Stage 1B (M = 4..8): 2-SG TG=(64,1,1) TN=4 BN=64 BK=128 PACKED_V2 MSB-4 block pruner (maxThr=768, 12 TGs/core).
kernel void qwen4_head_msb4_block_prune_m8(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w_msb4 [[buffer(1)]],
    const device float2* row_stats [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float2* cs_l2 [[buffer(4)]], const device float* guard [[buffer(5)]],
    device float* block_ub [[buffer(6)]], device uint32_t* block_mkey [[buffer(7)]],
    device half* row_ub_f16 [[buffer(8)]], constant EpmBlockPruneParams& p [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    (void)biases;
    constexpr uint BN = 64u, BK = 128u, BK_PAD = 136u;
    alignas(16) threadgroup half xs[8u * BK_PAD];

    const uint M = min(p.M, 8u);
    if (gid.x >= p.num_blocks || gid.x * BN >= p.N || M == 0u || p.K != 2048u) return;

    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);
    const device uint2* w_row0;
    uint s1, s2, s3;
    {
        const uint sm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
        const uint gn0 = gid.x * BN + sg * 32u + sm;
        const uint g0 = min(gn0, p.N - 1u), g1 = min(gn0 + 8u, p.N - 1u);
        const uint g2 = min(gn0 + 16u, p.N - 1u), g3 = min(gn0 + 24u, p.N - 1u);
        w_row0 = reinterpret_cast<const device uint2*>(w_msb4 + ulong(g0) * 288ul);
        s1 = (g1 - g0) * 144u; s2 = (g2 - g0) * 144u; s3 = (g3 - g0) * 144u;
    }

    const uint tid = sg * 32u + lane;
    const uint xr0 = tid >> 4u, xr1 = xr0 + 4u, xc = (tid & 15u) << 3u;
    const uint xco = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
    const uint xm0 = (xr0 < M) ? 0xFFFFFFFFu : 0u, xm1 = (xr1 < M) ? 0xFFFFFFFFu : 0u;
    const uint r0_c = min(xr0, M - 1u), r1_c = min(xr1, M - 1u);
    const device uint4* x_s0 = reinterpret_cast<const device uint4*>(x + ulong(r0_c) * 2048ul + xc);
    const uint dx4 = (r1_c - r0_c) * 256u;
    threadgroup half2* xd0 = reinterpret_cast<threadgroup half2*>(xs + xr0 * BK_PAD + xco);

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
            const uint2 c0 = w_row0[kw0 + half_i], c1 = w_row0[s1 + kw0 + half_i];
            const uint2 c2 = w_row0[s2 + kw0 + half_i], c3 = w_row0[s3 + kw0 + half_i];
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 2u; ++wi) {
                const uint w0 = c0[wi], w1 = c1[wi], w2 = c2[wi], w3 = c3[wi];
                const uint xb = (half_i * 2u + wi) * 32u;
                epm_bp_mma_step_tn4(xs + xb,       fma(epm_q4_lo2_h2(w0),       sb0.xx, sb0.yy), fma(epm_q4_lo2_h2(w1),       sb1.xx, sb1.yy), fma(epm_q4_lo2_h2(w2),       sb2.xx, sb2.yy), fma(epm_q4_lo2_h2(w3),       sb3.xx, sb3.yy), acc0, acc1, acc2, acc3);
                epm_bp_mma_step_tn4(xs + xb + 8u,  fma(epm_q4_hi2_h2(w0),       sb0.xx, sb0.yy), fma(epm_q4_hi2_h2(w1),       sb1.xx, sb1.yy), fma(epm_q4_hi2_h2(w2),       sb2.xx, sb2.yy), fma(epm_q4_hi2_h2(w3),       sb3.xx, sb3.yy), acc0, acc1, acc2, acc3);
                epm_bp_mma_step_tn4(xs + xb + 16u, fma(epm_q4_lo2_h2(w0 >> 8u), sb0.xx, sb0.yy), fma(epm_q4_lo2_h2(w1 >> 8u), sb1.xx, sb1.yy), fma(epm_q4_lo2_h2(w2 >> 8u), sb2.xx, sb2.yy), fma(epm_q4_lo2_h2(w3 >> 8u), sb3.xx, sb3.yy), acc0, acc1, acc2, acc3);
                epm_bp_mma_step_tn4(xs + xb + 24u, fma(epm_q4_hi2_h2(w0 >> 8u), sb0.xx, sb0.yy), fma(epm_q4_hi2_h2(w1 >> 8u), sb1.xx, sb1.yy), fma(epm_q4_hi2_h2(w2 >> 8u), sb2.xx, sb2.yy), fma(epm_q4_hi2_h2(w3 >> 8u), sb3.xx, sb3.yy), acc0, acc1, acc2, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool write_rub = (p.mode_flags & 4u) != 0u;
    const uint sm = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint gn0 = gid.x * BN + sg * 32u + sm;
    threadgroup half*  tg_rub = xs;
    threadgroup float* tg_ub  = reinterpret_cast<threadgroup float*>(xs + 512u);
    threadgroup uint*  tg_mk  = reinterpret_cast<threadgroup uint*>(tg_ub + 16u);

    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint m_idx = sib * 2u + mi;
        float u = epm_neg_inf(); uint km = 0u;
        if (m_idx < M) {
            const float gd = guard[m_idx]; const float2 cs = cs_l2[m_idx];
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                const uint gn_cur = gn0 + t * 8u;
                if (gn_cur < p.N) {
                    const float2 st = row_stats[gn_cur];
                    const float mid = (t == 0u) ? acc0.thread_elements()[mi] : (t == 1u) ? acc1.thread_elements()[mi]
                                    : (t == 2u) ? acc2.thread_elements()[mi] : acc3.thread_elements()[mi];
                    float uv; uint mk;
                    epm_bp_eval_ub_mk(mid, st.x, st.y, cs, gd, (as_type<uint>(st.x) & 0x80000000u) != 0u, gn_cur, uv, mk);
                    if (write_rub) tg_rub[m_idx * 64u + sg * 32u + t * 8u + sm] = epm_f32_to_half_ceil(uv);
                    u = max(u, uv); km = max(km, mk);
                }
            }
        }
        epm_bp_simd_max8(u, km);
        if (sm == 0u) { tg_ub[m_idx * 2u + sg] = u; tg_mk[m_idx * 2u + sg] = km; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < M) {
        const ulong out_off = ulong(lane) * ulong(p.num_blocks) + ulong(gid.x);
        block_ub[out_off]   = max(tg_ub[lane * 2u + 0u], tg_ub[lane * 2u + 1u]);
        block_mkey[out_off] = max(tg_mk[lane * 2u + 0u], tg_mk[lane * 2u + 1u]);
    }
    if (write_rub) epm_bp_store_row_ub(tg_rub, row_ub_f16, gid.x * BN, p.N, M, tid);
}

template <uint TM, bool Q4_PERM>
static inline __attribute__((always_inline)) void epm_load_xs_tile(
    const device bfloat* x, threadgroup half* xs, uint M, uint K, uint k, uint tid
) {
    const uint xr = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint xco = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        const uint r = tm * 8u + xr;
        float4 f0 = float4(0.0f), f1 = float4(0.0f);
        if (r < M) q4_uint4_to_f32x2(*reinterpret_cast<const device uint4*>(x + ulong(r) * ulong(K) + k + xc), f0, f1);
        threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(xs + r * 136u + xco);
        if (Q4_PERM) { xd2[0] = half2(f0.x, f1.x); xd2[4] = half2(f0.y, f1.y); xd2[8] = half2(f0.z, f1.z); xd2[12] = half2(f0.w, f1.w); }
        else         { xd2[0] = half2(f0.xy);      xd2[4] = half2(f0.zw);      xd2[8] = half2(f1.xy);      xd2[12] = half2(f1.zw); }
    }
}

static inline __attribute__((always_inline)) void epm_resolve_row_stats(
    bool packed_v2, const device bfloat* stats_or_scales, uint gn0_s, uint gn1_s,
    float s2_0, float b2_0, uint w_bad0, float s2_1, float b2_1, uint w_bad1,
    thread float sn_t[2], thread float bn_t[2], thread uint wb_t[2]
) {
    if (packed_v2) {
        const device float2* stats = reinterpret_cast<const device float2*>(stats_or_scales);
        const float2 st0 = stats[gn0_s], st1 = stats[gn1_s];
        wb_t[0] = as_type<uint>(st0.x) >> 31u; sn_t[0] = st0.x; bn_t[0] = st0.y;
        wb_t[1] = as_type<uint>(st1.x) >> 31u; sn_t[1] = st1.x; bn_t[1] = st1.y;
    } else {
        sn_t[0] = sqrt(s2_0 + simd_shuffle_xor(s2_0, 8u)); bn_t[0] = sqrt(b2_0 + simd_shuffle_xor(b2_0, 8u)); wb_t[0] = w_bad0 | simd_shuffle_xor(w_bad0, 8u);
        sn_t[1] = sqrt(s2_1 + simd_shuffle_xor(s2_1, 8u)); bn_t[1] = sqrt(b2_1 + simd_shuffle_xor(b2_1, 8u)); wb_t[1] = w_bad1 | simd_shuffle_xor(w_bad1, 8u);
    }
}

// Unified 4-SG TG=(128,1,1) BN=64 BK=128 MSB-4 block pruner:
//   - `<16u, true>`  (`qwen4_head_msb4_block_prune_m16`): PACKED_V2 inline sb + row_stats
//   - `<8u,  false>` (`qwen4_head_msb4_block_prune_legacy_m8`): legacy unpacked scales/biases fallback
template <uint BM, bool PACKED_V2>
kernel void qwen4_head_msb4_block_prune_4sg(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w_msb4 [[buffer(1)]],
    const device bfloat* stats_or_scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float2* cs_l2 [[buffer(4)]], const device float* guard [[buffer(5)]],
    device float* block_ub [[buffer(6)]], device uint32_t* block_mkey [[buffer(7)]],
    device half* row_ub_f16 [[buffer(8)]], constant EpmBlockPruneParams& p [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 64u, BK = 128u, BK_PAD = 136u, NR_SG = 16u, TM = BM / 8u;
    alignas(16) threadgroup half xs[BM * BK_PAD];
    const uint blk = gid.x, y_col = blk * BN, M = min(p.M, BM);
    if (blk >= p.num_blocks || y_col >= p.N || M == 0u || (PACKED_V2 && p.K != 2048u)) return;

    const uint tid = sg * 32u + lane, sm = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u), g_off = sib >> 1u;
    const uint gn0 = y_col + sg * NR_SG + sm, gn1 = gn0 + 8u;
    const bool ok0 = (gn0 < p.N), ok1 = (gn1 < p.N);
    const uint gn0_s = ok0 ? gn0 : (p.N - 1u), gn1_s = ok1 ? gn1 : (p.N - 1u);
    const ushort wm0 = ok0 ? ushort(0xFFFFu) : ushort(0u), wm1 = ok1 ? ushort(0xFFFFu) : ushort(0u);
    const ulong Kw4 = PACKED_V2 ? 72ul : ulong(p.K >> 5u), Kg = ulong(p.g_stride);
    const device uint4* w_row0 = reinterpret_cast<const device uint4*>(w_msb4) + ulong(gn0_s) * Kw4;
    const ulong dw1 = ulong(gn1_s - gn0_s) * Kw4, dg1 = ulong(gn1_s - gn0_s) * Kg;
    const device ushort* s_base = reinterpret_cast<const device ushort*>(stats_or_scales + ulong(gn0_s) * Kg + g_off);
    const device ushort* b_base = reinterpret_cast<const device ushort*>(biases + ulong(gn0_s) * Kg + g_off);

    simdgroup_float8x8 acc0[TM], acc1[TM];
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) { acc0[tm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc1[tm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
    float s2_0 = 0.0f, b2_0 = 0.0f, s2_1 = 0.0f, b2_1 = 0.0f; uint w_bad0 = 0u, w_bad1 = 0u;

    const uint k_mask = p.K - 1u, k0 = (blk * BK) & k_mask;
    uint4 pw0 = w_row0[(k0 >> 5u) + sib];
    half2 sb0 = PACKED_V2 ? reinterpret_cast<const device half2*>(w_row0 + 64u)[(k0 >> 6u) + g_off] : half2(0.0h);
    ushort2 psb0 = PACKED_V2 ? ushort2(0u) : (ushort2(s_base[k0 >> 6u], b_base[k0 >> 6u]) & wm0);

    for (uint ki = 0u; ki < p.K; ki += BK) {
        const uint k = (ki + k0) & k_mask, kg = k >> 6u;
        epm_load_xs_tile<TM, true>(x, xs, M, p.K, k, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 cw1 = w_row0[dw1 + (k >> 5u) + sib];
        half2 sb1 = half2(0.0h); float sc0 = 0.0f, bi0 = 0.0f, sc1 = 0.0f, bi1 = 0.0f;
        if (PACKED_V2) sb1 = reinterpret_cast<const device half2*>(w_row0 + dw1 + 64u)[kg + g_off];
        else {
            const ushort2 psb1 = ushort2(s_base[dg1 + kg], b_base[dg1 + kg]) & wm1;
            const uint b0 = epm_sb_is_bad(psb0.x & 0x7FFFu, psb0.y & 0x7FFFu), b1 = epm_sb_is_bad(psb1.x & 0x7FFFu, psb1.y & 0x7FFFu);
            w_bad0 |= b0; w_bad1 |= b1;
            const float2 sf0 = as_type<float2>(uint2(psb0) << 16u), sf1 = as_type<float2>(uint2(psb1) << 16u);
            s2_0 = fma(sf0.x, sf0.x, s2_0); b2_0 = fma(sf0.y, sf0.y, b2_0); s2_1 = fma(sf1.x, sf1.x, s2_1); b2_1 = fma(sf1.y, sf1.y, b2_1);
            sc0 = b0 ? 0.0f : (4.0f * sf0.x); bi0 = b0 ? 0.0f : fma(1.5f, sf0.x, sf0.y);
            sc1 = b1 ? 0.0f : (4.0f * sf1.x); bi1 = b1 ? 0.0f : fma(1.5f, sf1.x, sf1.y);
        }
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint wa = pw0[wi], wb = cw1[wi], xb = wi * 32u;
            const half2 a[4] = { epm_q4_lo2_h2(wa), epm_q4_hi2_h2(wa), epm_q4_lo2_h2(wa >> 8u), epm_q4_hi2_h2(wa >> 8u) };
            const half2 b[4] = { epm_q4_lo2_h2(wb), epm_q4_hi2_h2(wb), epm_q4_lo2_h2(wb >> 8u), epm_q4_hi2_h2(wb >> 8u) };
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                const half2 ha = PACKED_V2 ? fma(a[s], sb0.xx, sb0.yy) : half2(fma(float2(a[s]), sc0, bi0));
                const half2 hb = PACKED_V2 ? fma(b[s], sb1.xx, sb1.yy) : half2(fma(float2(b[s]), sc1, bi1));
                #pragma clang loop unroll(full)
                for (uint tm = 0u; tm < TM; ++tm) {
                    simdgroup_half8x8 xf; simdgroup_load(xf, xs + tm * 8u * BK_PAD + xb + s * 8u, BK_PAD, ulong2(0, 0), true);
                    epm_mma_h2(acc0[tm], ha, xf); epm_mma_h2(acc1[tm], hb, xf);
                }
            }
        }
        if (ki + BK < p.K) {
            const uint nk = (ki + BK + k0) & k_mask; pw0 = w_row0[(nk >> 5u) + sib];
            if (PACKED_V2) sb0 = reinterpret_cast<const device half2*>(w_row0 + 64u)[(nk >> 6u) + g_off];
            else           psb0 = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]) & wm0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool write_rub = (p.mode_flags & 4u) != 0u;
    threadgroup half* tg_rub = xs; threadgroup float* tg_ub = reinterpret_cast<threadgroup float*>(xs + BM * 64u);
    threadgroup uint* tg_mk = reinterpret_cast<threadgroup uint*>(tg_ub + BM * 4u);
    float sn_t[2], bn_t[2]; uint wb_t[2];
    epm_resolve_row_stats(PACKED_V2, stats_or_scales, gn0_s, gn1_s, s2_0, b2_0, w_bad0, s2_1, b2_1, w_bad1, sn_t, bn_t, wb_t);

    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) for (uint mi = 0u; mi < 2u; ++mi) {
        const uint m_idx = tm * 8u + sib * 2u + mi;
        float u = epm_neg_inf(); uint km = 0u;
        if (m_idx < M) {
            const float gd = guard[m_idx]; const float2 cs = cs_l2[m_idx];
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 2u; ++t) {
                const uint gn_cur = gn0 + t * 8u;
                if (gn_cur < p.N) {
                    float uv; uint mk;
                    epm_bp_eval_ub_mk((t == 0u ? acc0[tm] : acc1[tm]).thread_elements()[mi], sn_t[t], bn_t[t], cs, gd, wb_t[t] != 0u, gn_cur, uv, mk);
                    if (write_rub) tg_rub[m_idx * 64u + sg * NR_SG + t * 8u + sm] = epm_f32_to_half_ceil(uv);
                    u = max(u, uv); km = max(km, mk);
                }
            }
        }
        epm_bp_simd_max8(u, km);
        if (sm == 0u) { tg_ub[m_idx * 4u + sg] = u; tg_mk[m_idx * 4u + sg] = km; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    epm_bp_store_block_4sg(tg_ub, tg_mk, block_ub, block_mkey, p.num_blocks, blk, M, sg, lane);
    if (write_rub) epm_bp_store_row_ub(tg_rub, row_ub_f16, y_col, p.N, M, tid);
}

#define EPM_BP_4SG_INST(NAME, BM, V2) \
    template [[host_name(#NAME)]] kernel void qwen4_head_msb4_block_prune_4sg<BM, V2>( \
        const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device float2*, const device float*, device float*, device uint32_t*, device half*, \
        constant EpmBlockPruneParams&, uint3, uint, uint);
EPM_BP_4SG_INST(qwen4_head_msb4_block_prune_m16,       16u, true)
EPM_BP_4SG_INST(qwen4_head_msb4_block_prune_legacy_m8,  8u, false)
#undef EPM_BP_4SG_INST

// Stage 2: Single-TG 8-SG union-block filter for M = 1..16 (Grid = (1, 1, 1), TG = (256, 1, 1)).
kernel void qwen4_head_filter_blocks_m8(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device float* block_ub [[buffer(4)]], const device uint32_t* block_mkey [[buffer(5)]],
    device uint32_t* surv_blocks [[buffer(6)]], device uint32_t* surv_count [[buffer(7)]],
    device float* row_glb_out [[buffer(8)]], constant EpmBlockPruneParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint M = min(p.M, 16u), NB = p.num_blocks;
    threadgroup float tg_glb[16]; threadgroup uint tg_has_glb[16], sg_cnt[8];

    for (uint r = sg; r < M; r += 8u) {
        const device uint32_t* mk_r = block_mkey + ulong(r) * ulong(NB);
        uint bk[4] = {0u, 0u, 0u, 0u}, seen[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}, has_g = 0u;
        for (uint b = lane; b < NB; b += 32u) bk[b & 3u] = max(bk[b & 3u], mk_r[b]);
        float best_g = epm_neg_inf();
        const device bfloat* xr = x + ulong(r) * ulong(p.K);
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            bk[q] = simd_max(bk[q]);
            if (bk[q] == 0u) continue;
            const uint seed_row = min(bk[q] & 0x3FFFFu, p.N - 1u);
            bool dup = false;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < q; ++j) if (seen[j] == seed_row) dup = true;
            seen[q] = seed_row;
            if (dup) continue;
            const float sv = epm_head_q6_row_val(xr, w, scales, biases, seed_row, ulong(p.w_stride), ulong(p.g_stride), p.K, lane);
            if (epm_is_finite(sv)) { if (has_g == 0u || sv > best_g) best_g = sv; has_g = 1u; }
        }
        if (lane == 0u) { tg_glb[r] = best_g; tg_has_glb[r] = has_g; row_glb_out[r] = (has_g != 0u) ? best_g : epm_neg_inf(); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = 0u;
    for (uint base = 0u; base < NB; base += 256u) {
        const uint b = base + tid; uint rmask = 0u;
        if (b < NB) {
            for (uint r = 0u; r < M; ++r) {
                const float ub = block_ub[ulong(r) * ulong(NB) + ulong(b)];
                if (tg_has_glb[r] == 0u || !epm_is_finite(ub) || ub >= tg_glb[r]) rmask |= (1u << r);
            }
        }
        const uint keep = uint(rmask != 0u); uint l_off, sg_base;
        const uint chunk_tot = epm_tg_prefix_sum_256(keep, sg_cnt, lane, sg, l_off, sg_base);
        if (keep != 0u) surv_blocks[total + sg_base + l_off] = (b & 0xFFFFu) | (rmask << 16u);
        total += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) surv_count[0] = total;
}

// Stage 2B: Parallel 2-level per-row survival filter (Grid = (64, 1, 1), TG = (256, 1, 1)).
kernel void qwen4_head_filter_rows_m8(
    const device half* row_ub_f16 [[buffer(0)]], const device float* row_glb [[buffer(1)]],
    const device uint32_t* surv_blocks [[buffer(2)]], device atomic_uint* surv_count [[buffer(3)]],
    device uint32_t* surv_row_ids [[buffer(4)]], device uint16_t* surv_row_masks [[buffer(5)]],
    constant EpmBlockPruneParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint bcnt = atomic_load_explicit(surv_count, memory_order_relaxed), M = min(p.M, 16u);
    if (bcnt == 0u || M == 0u) return;
    threadgroup float tg_glb[16]; threadgroup uint tg_has_glb[16], sg_cnt[8], tg_base;
    if (tid < M) { const float g = row_glb[tid]; tg_glb[tid] = g; tg_has_glb[tid] = uint(epm_is_finite(g)); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint blk_slot = tid >> 6u, row_in_blk = tid & 63u;
    for (uint base_si = gid.x * 4u; base_si < bcnt; base_si += 256u) {
        const uint si = base_si + blk_slot; uint row_rmask = 0u, gn = 0u;
        if (si < bcnt) {
            const uint packed = surv_blocks[si]; uint bm = packed >> 16u;
            gn = (packed & 0xFFFFu) * 64u + row_in_blk;
            if (gn < p.N) {
                while (bm != 0u) {
                    const uint r = ctz(bm); bm &= (bm - 1u);
                    if (r < M) {
                        const half h = row_ub_f16[ulong(r) * ulong(p.N) + ulong(gn)];
                        if (tg_has_glb[r] == 0u || ((as_type<ushort>(h) & 0x7FFFu) >= 0x7C00u) || float(h) >= tg_glb[r]) row_rmask |= (1u << r);
                    }
                }
            }
        }
        const uint keep = uint(row_rmask != 0u); uint l_off, sg_base;
        const uint chunk_tot = epm_tg_prefix_sum_256(keep, sg_cnt, lane, sg, l_off, sg_base);
        if (tid == 0u) tg_base = (chunk_tot > 0u) ? atomic_fetch_add_explicit(surv_count + 1u, chunk_tot, memory_order_relaxed) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (keep != 0u) { const uint dst = tg_base + sg_base + l_off; if (dst < EPM_HEAD_ROW_CAP) { surv_row_ids[dst] = gn; surv_row_masks[dst] = ushort(row_rmask); } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Shared exact canonical FP32 Q6 2-row dot across up to 8 batch rows (r_base..r_base+7).
template <bool SAME_MASK>
static inline __attribute__((always_inline)) void epm_q6_pair_refine_8(
    const device bfloat* x, const device uint32_t* w, const device bfloat* scales, const device bfloat* biases,
    uint row_a, uint row_c, uint rsub_a, uint rsub_c, uint r_base,
    ulong Kw, ulong Kg, uint K, uint lane, uint sg,
    threadgroup float* tg_bv, threadgroup int* tg_bi
) {
    const uint rsub_u = SAME_MASK ? rsub_a : (rsub_a | rsub_c);
    if (rsub_u == 0u) return;

    const device uint32_t* wa_base = w + ulong(row_a) * Kw + ulong(lane) * 3ul;
    const device uint32_t* wc_base = w + ulong(row_c) * Kw + ulong(lane) * 3ul;
    const device bfloat* sa_p = scales + ulong(row_a) * Kg, *ba_p = biases + ulong(row_a) * Kg;
    const device bfloat* sc_p = scales + ulong(row_c) * Kg, *bc_p = biases + ulong(row_c) * Kg;
    const uint lk = lane << 4u;

    float aa[8] = {}, ca[8] = {};
    for (uint k = 0u; k < K; k += 512u) {
        if (k + lk >= K) break;
        const uint g = (k + lk) >> 6u; const ulong kw = ulong(k >> 4u) * 3ul;
        const float sa = float(sa_p[g]), ba = float(ba_p[g]), sc = float(sc_p[g]), bc = float(bc_p[g]);
        half4 wa0, wa1, wa2, wa3, wc0, wc1, wc2, wc3;
        q4_q6_unpack16_h4(wa_base[kw], wa_base[kw + 1ul], wa_base[kw + 2ul], wa0, wa1, wa2, wa3);
        q4_q6_unpack16_h4(wc_base[kw], wc_base[kw + 1ul], wc_base[kw + 2ul], wc0, wc1, wc2, wc3);
        for (uint rm = rsub_u; rm != 0u; ) {
            const uint dr = ctz(rm); rm &= (rm - 1u);
            const device bfloat* xr = x + ulong(r_base + dr) * ulong(K) + k + lk;
            float4 x0, x1, x2, x3; q4_ld_bf16x8(xr, x0, x1); q4_ld_bf16x8(xr + 8u, x2, x3);
            const float sx = epm_hsum4((x0 + x1) + (x2 + x3));
            if (SAME_MASK || (((rsub_a >> dr) & 1u) != 0u)) aa[dr] = fma(sa, epm_dot_q16(x0, x1, x2, x3, wa0, wa1, wa2, wa3), fma(ba, sx, aa[dr]));
            if (SAME_MASK || (((rsub_c >> dr) & 1u) != 0u)) ca[dr] = fma(sc, epm_dot_q16(x0, x1, x2, x3, wc0, wc1, wc2, wc3), fma(bc, sx, ca[dr]));
        }
    }
    uint rm = rsub_u;
    while (rm != 0u) {
        const uint dr = ctz(rm); rm &= (rm - 1u);
        const bool do_a = SAME_MASK || (((rsub_a >> dr) & 1u) != 0u);
        const bool do_c = SAME_MASK ? (rsub_c != 0u) : (((rsub_c >> dr) & 1u) != 0u);
        const float av = do_a ? float(bfloat(simd_sum(aa[dr]))) : epm_neg_inf();
        const float cv = do_c ? float(bfloat(simd_sum(ca[dr]))) : epm_neg_inf();
        if (lane == 0u) {
            const uint slot = (r_base + dr) * 4u + sg;
            float bv = tg_bv[slot]; int bi = tg_bi[slot];
            if (do_a && epm_better(av, int(row_a), bv, bi)) { bv = av; bi = int(row_a); }
            if (do_c && epm_better(cv, int(row_c), bv, bi)) { bv = cv; bi = int(row_c); }
            tg_bv[slot] = bv; tg_bi[slot] = bi;
        }
    }
}

// Stage 3A: Exact canonical FP32 Q6 per-row refine (maxThr >= 512; early-exits if surv_row_cnt > ROW_CAP).
template <uint BM>
kernel void qwen4_head_refine_rows(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device uint32_t* surv_row_ids [[buffer(4)]], const device uint16_t* surv_row_masks [[buffer(5)]],
    const device uint32_t* surv_count [[buffer(6)]], device float* partial_vals [[buffer(7)]],
    device int32_t* partial_idxs [[buffer(8)]], constant EpmBlockPruneParams& p [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint rcnt = surv_count[1];
    if (rcnt > EPM_HEAD_ROW_CAP) return;

    threadgroup float tg_bv[BM * 4u];
    threadgroup int   tg_bi[BM * 4u];
    const uint M = min(p.M, BM), tid = sg * 32u + lane;
    if (tid < M * 4u) { tg_bv[tid] = epm_neg_inf(); tg_bi[tid] = -1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rcnt > 0u) {
        const ulong Kw = ulong(p.w_stride), Kg = ulong(p.g_stride);
        const uint sg_start = (gid.x * 4u + sg) * 2u, sg_stride = p.refine_tgs * 8u;
        for (uint ri = sg_start; ri < rcnt; ri += sg_stride) {
            const uint row_a = surv_row_ids[ri], mask_a = uint(surv_row_masks[ri]);
            const bool has_c = (ri + 1u) < rcnt;
            const uint row_c = has_c ? surv_row_ids[ri + 1u] : row_a;
            const uint mask_c = has_c ? uint(surv_row_masks[ri + 1u]) : 0u;
            for (uint r_base = 0u; r_base < BM; r_base += 8u) {
                epm_q6_pair_refine_8<false>(
                    x, w, scales, biases, row_a, row_c, (mask_a >> r_base) & 0xFFu, (mask_c >> r_base) & 0xFFu,
                    r_base, Kw, Kg, p.K, lane, sg, tg_bv, tg_bi
                );
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    epm_refine_store_4sg(tg_bv, tg_bi, partial_vals, partial_idxs, M, p.refine_tgs, gid.x, sg, lane);
}

#define EPM_REFINE_ROWS_INST(NAME, BM) \
    template [[host_name(#NAME)]] kernel void qwen4_head_refine_rows<BM>( \
        const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, const device uint16_t*, const device uint32_t*, \
        device float*, device int32_t*, constant EpmBlockPruneParams&, uint3, uint, uint);
EPM_REFINE_ROWS_INST(qwen4_head_refine_rows_m8,   8u)
EPM_REFINE_ROWS_INST(qwen4_head_refine_rows_m16, 16u)
#undef EPM_REFINE_ROWS_INST

static inline __attribute__((always_inline)) bool epm_mma_ub_hit(
    float mid, float sn, float bn, float2 mcs, float mgd, uint wb, float thr
) {
    const float er = fma(sn, mcs.x, bn * mcs.y);
    const bool bad = (wb != 0u)
        || ((as_type<uint>(mgd) & 0x7F800000u) == 0x7F800000u)
        || ((as_type<uint>(mid) & 0x7F800000u) == 0x7F800000u)
        || (as_type<uint>(er)   >= 0x6E000000u);
    return bad || (mid + fma(1.01f, er, fma(0.0045f, fabs(mid), mgd))) >= thr;
}

// Stage 3B: Shared-weight canonical FP32 Q6 union-block refine (Path A sparse / Path B dense Q6 MMA + contender rescore).
template <uint BM>
kernel void qwen4_head_refine_blocks(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device uint32_t* surv_blocks [[buffer(4)]], const device uint32_t* surv_count [[buffer(5)]],
    const device float2* cs_l2 [[buffer(6)]], const device float* guard [[buffer(7)]],
    const device float* row_glb [[buffer(8)]], const device bfloat* stats_or_scales [[buffer(9)]],
    device float* partial_vals [[buffer(10)]], device int32_t* partial_idxs [[buffer(11)]],
    constant EpmBlockPruneParams& p [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 64u, BK_PAD = 136u, NT = 2u, NR_SG = 16u, TM = BM / 8u;
    if ((p.mode_flags & 4u) != 0u && surv_count[1] <= EPM_HEAD_ROW_CAP) return;

    alignas(16) threadgroup half xs[BM * BK_PAD];
    threadgroup float tg_thresh[BM], tg_bv[BM * 4u];
    threadgroup uint  tg_cand[BM * 4u];
    threadgroup int   tg_bi[BM * 4u];
    const uint M = min(p.M, BM), tid = sg * 32u + lane, cnt = surv_count[0];
    if (gid.x >= cnt) {
        if (tid < M) { const ulong idx = ulong(tid) * ulong(p.refine_tgs) + ulong(gid.x); partial_vals[idx] = epm_neg_inf(); partial_idxs[idx] = -1; }
        return;
    }

    const ulong Kw = ulong(p.w_stride), Kg = ulong(p.g_stride);
    if (tid < M * 4u) { tg_bv[tid] = epm_neg_inf(); tg_bi[tid] = -1; }

    // Fast Path A (sparse normal peaked tokens OR M < 4): exact FP32 multi-row Q6.
    if (cnt <= 128u || M < 4u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint si = gid.x; si < cnt; si += p.refine_tgs) {
            const uint packed = surv_blocks[si], first = (packed & 0xFFFFu) * 64u + sg * 16u, lim = min(first + 16u, p.N), rmask = packed >> 16u;
            for (uint r_base = 0u; r_base < BM; r_base += 8u) {
                const uint rsub = (rmask >> r_base) & 0xFFu;
                if (rsub == 0u) continue;
                for (uint row_a = first; row_a < lim; row_a += 2u) {
                    const bool has_c = (row_a + 1u) < lim;
                    epm_q6_pair_refine_8<true>(x, w, scales, biases, row_a, has_c ? (row_a + 1u) : row_a, rsub, has_c ? 1u : 0u, r_base, Kw, Kg, p.K, lane, sg, tg_bv, tg_bi);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        epm_refine_store_4sg(tg_bv, tg_bi, partial_vals, partial_idxs, M, p.refine_tgs, gid.x, sg, lane);
        return;
    }

    // Fast Path B (dense worst-case, cnt > 128 && M >= 4): Q6 MMA screen + canonical FP32 contender rescore.
    const bool packed_v2 = (p.mode_flags & 2u) != 0u;
    const uint sm = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u), sib = ((lane & 8u) >> 2u) | (lane & 1u), g_off = sib >> 1u;
    if (tid < M) tg_thresh[tid] = row_glb[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint si = gid.x; si < cnt; si += p.refine_tgs) {
        const uint packed = surv_blocks[si], y_col = (packed & 0xFFFFu) * BN, rmask = packed >> 16u;
        if (y_col >= p.N) continue;
        const uint gn0 = y_col + sg * NR_SG + sm, gn1 = gn0 + 8u;
        const bool ok0 = (gn0 < p.N), ok1 = (gn1 < p.N);
        const ushort wm0 = ok0 ? ushort(0xFFFFu) : ushort(0u), wm1 = ok1 ? ushort(0xFFFFu) : ushort(0u);
        const uint gn0_s = ok0 ? gn0 : (p.N - 1u), gn1_s = ok1 ? gn1 : (p.N - 1u);
        const device uint32_t* w_base = w + ulong(gn0_s) * Kw + ulong(sib) * 6ul;
        const device ushort* s_base = reinterpret_cast<const device ushort*>(scales + ulong(gn0_s) * Kg + g_off);
        const device ushort* b_base = reinterpret_cast<const device ushort*>(biases + ulong(gn0_s) * Kg + g_off);
        const ulong dw1 = ulong(gn1_s - gn0_s) * Kw, dg1 = ulong(gn1_s - gn0_s) * Kg;

        simdgroup_float8x8 acc[TM][NT];
        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < TM; ++tm) { acc[tm][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[tm][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
        float s2_0 = 0.0f, b2_0 = 0.0f, s2_1 = 0.0f, b2_1 = 0.0f; uint w_bad0 = 0u, w_bad1 = 0u;

        const device uint2* wp0 = reinterpret_cast<const device uint2*>(w_base);
        uint2 pw0 = wp0[0], pw1 = wp0[1], pw2 = wp0[2]; ushort2 psb = ushort2(s_base[0u], b_base[0u]) & wm0;
        for (uint k = 0u; k < p.K; k += 128u) {
            epm_load_xs_tile<TM, false>(x, xs, M, p.K, k, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint nk = k + 128u, kg_cur = k >> 6u; const ulong kw_cur = ulong(k >> 4u) * 3ul;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                const uint2 c0 = pw0, c1 = pw1, c2 = pw2; const ushort2 cur_sb = psb;
                const float2 sf = as_type<float2>(uint2(cur_sb) << 16u);
                if (!packed_v2) {
                    const uint wb_c = epm_sb_is_bad(cur_sb.x & 0x7FFFu, cur_sb.y & 0x7FFFu);
                    if (t == 0u) { s2_0 = fma(sf.x, sf.x, s2_0); b2_0 = fma(sf.y, sf.y, b2_0); w_bad0 |= wb_c; }
                    else         { s2_1 = fma(sf.x, sf.x, s2_1); b2_1 = fma(sf.y, sf.y, b2_1); w_bad1 |= wb_c; }
                }
                if (t == 0u) { const device uint2* wp = reinterpret_cast<const device uint2*>(w_base + dw1 + kw_cur); pw0 = wp[0]; pw1 = wp[1]; pw2 = wp[2]; psb = ushort2(s_base[dg1 + kg_cur], b_base[dg1 + kg_cur]) & wm1; }
                else if (nk < p.K) { const device uint2* wp = reinterpret_cast<const device uint2*>(w_base + ulong(nk >> 4u) * 3ul); pw0 = wp[0]; pw1 = wp[1]; pw2 = wp[2]; psb = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]) & wm0; }
                #pragma clang loop unroll(full)
                for (uint ch = 0u; ch < 2u; ++ch) {
                    half4 q[4];
                    if (ch == 0u) q4_q6_unpack16_h4(c0.x, c0.y, c1.x, q[0], q[1], q[2], q[3]);
                    else          q4_q6_unpack16_h4(c1.y, c2.x, c2.y, q[0], q[1], q[2], q[3]);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        const half4 h = half4(fma(float4(q[j]), sf.x, sf.y));
                        #pragma clang loop unroll(full)
                        for (uint tm = 0u; tm < TM; ++tm) {
                            const threadgroup half* xb = xs + tm * 8u * BK_PAD + ch * 64u + j * 16u; simdgroup_half8x8 xf;
                            simdgroup_load(xf, xb,      BK_PAD, ulong2(0, 0), true); epm_mma_h2(acc[tm][t], h.xy, xf);
                            simdgroup_load(xf, xb + 8u, BK_PAD, ulong2(0, 0), true); epm_mma_h2(acc[tm][t], h.zw, xf);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float sn_t[2], bn_t[2]; uint wb_t[2];
        epm_resolve_row_stats(packed_v2, stats_or_scales, gn0_s, gn1_s, s2_0, b2_0, w_bad0, s2_1, b2_1, w_bad1, sn_t, bn_t, wb_t);
        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < TM; ++tm) for (uint mi = 0u; mi < 2u; ++mi) {
            const uint m_idx = tm * 8u + sib * 2u + mi; uint cm = 0u;
            if (m_idx < M && (((rmask >> m_idx) & 1u) != 0u)) {
                const float2 mcs = cs_l2[p.M + m_idx]; const float mgd = guard[p.M + m_idx], thr = tg_thresh[m_idx];
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < NT; ++t) if ((t == 0u ? ok0 : ok1) && epm_mma_ub_hit(acc[tm][t].thread_elements()[mi], sn_t[t], bn_t[t], mcs, mgd, wb_t[t], thr)) cm |= (1u << (t * 8u + sm));
            }
            cm |= simd_shuffle_xor(cm, 2u); cm |= simd_shuffle_xor(cm, 4u); cm |= simd_shuffle_xor(cm, 16u);
            if (sm == 0u) tg_cand[m_idx * 4u + sg] = cm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < M; ++r) {
            uint mask16 = tg_cand[r * 4u + sg];
            if (mask16 == 0u) continue;
            const device bfloat* xr_p = x + ulong(r) * ulong(p.K);
            float bv = tg_bv[r * 4u + sg]; int bi = tg_bi[r * 4u + sg];
            while (mask16 != 0u) {
                const uint gn = y_col + sg * 16u + ctz(mask16); mask16 &= (mask16 - 1u);
                const float v = epm_head_q6_row_val(xr_p, w, scales, biases, gn, Kw, Kg, p.K, lane);
                if (lane == 0u && epm_better(v, int(gn), bv, bi)) { bv = v; bi = int(gn); }
            }
            if (lane == 0u) { tg_bv[r * 4u + sg] = bv; tg_bi[r * 4u + sg] = bi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < M) {
            float mx = tg_thresh[tid];
            for (uint s = 0u; s < 4u; ++s) if (tg_bi[tid * 4u + s] >= 0 && tg_bv[tid * 4u + s] > mx) mx = tg_bv[tid * 4u + s];
            tg_thresh[tid] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    epm_refine_store_4sg(tg_bv, tg_bi, partial_vals, partial_idxs, M, p.refine_tgs, gid.x, sg, lane);
}

#define EPM_REFINE_BLOCKS_INST(NAME, BM) \
    template [[host_name(#NAME)]] kernel void qwen4_head_refine_blocks<BM>( \
        const device bfloat*, const device uint32_t*, const device bfloat*, const device bfloat*, \
        const device uint32_t*, const device uint32_t*, const device float2*, const device float*, \
        const device float*, const device bfloat*, device float*, device int32_t*, \
        constant EpmBlockPruneParams&, uint3, uint, uint);
EPM_REFINE_BLOCKS_INST(qwen4_head_refine_blocks_m8,   8u)
EPM_REFINE_BLOCKS_INST(qwen4_head_refine_blocks_m16, 16u)
#undef EPM_REFINE_BLOCKS_INST

static inline __attribute__((always_inline)) void epm_qmv_record_row(
    float mid, float sn, float bn, float2 cs, float gd, bool wb, uint gn, uint y_col, uint r, bool write_rub,
    threadgroup half* tg_rub, thread float& best_ub, thread uint& best_mk
) {
    float u; uint k;
    epm_bp_eval_ub_mk(mid, sn, bn, cs, gd, wb, gn, u, k);
    if (write_rub) tg_rub[r * 64u + (gn - y_col)] = epm_f32_to_half_ceil(u);
    best_ub = max(best_ub, u); best_mk = max(best_mk, k);
}

// Stage 1A (M = 1..3): Zero-shuffle pre-permuted FP16-pipe streaming QMV MSB-4 + Cauchy-Schwarz.
// Compile-time PACKED_V2 specialization keeps 0 s2/b2/w_bad live regs on the PACKED_V2 fast path!
template <uint BM_Q, bool PACKED_V2>
static inline __attribute__((always_inline)) void epm_head_msb4_qmv_loop(
    const device half* x_h, const device float* sx_in,
    const device uint2* w_u2, const device bfloat* scales, const device bfloat* biases,
    const thread float2* cs_r, const thread float* gd_r,
    thread float* best_ub, thread uint* best_mk, threadgroup half* tg_rub,
    uint first, uint lim, uint y_col, uint M, bool write_rub, uint lane
) {
    const bool grp_lead = (lane & 3u) == 0u; const uint lk = lane << 4u;
    const device float2* stats = reinterpret_cast<const device float2*>(scales);
    for (uint row = first; row < lim; row += 2u) {
        const bool has_b = (row + 1u) < lim; const uint r0 = row, r1 = has_b ? (row + 1u) : row;
        const device uint2* w_r0 = w_u2 + ulong(r0) * (PACKED_V2 ? 144ul : 128ul), *w_r1 = w_u2 + ulong(r1) * (PACKED_V2 ? 144ul : 128ul);
        float a0[BM_Q] = {}, a1[BM_Q] = {}, s2_0 = 0.0f, b2_0 = 0.0f, s2_1 = 0.0f, b2_1 = 0.0f; uint w_bad0 = 0u, w_bad1 = 0u;
        for (uint k = 0u; k < 2048u; k += 512u) {
            const uint g = (k + lk) >> 6u, wbi = (k + lk) >> 4u;
            const uint2 pw0 = w_r0[wbi], pw1 = w_r1[wbi];
            float sc0, bi0, sc1, bi1;
            if (PACKED_V2) {
                const half2 hsb0 = reinterpret_cast<const device half2*>(w_r0 + 128ul)[g], hsb1 = reinterpret_cast<const device half2*>(w_r1 + 128ul)[g];
                sc0 = float(hsb0.x); bi0 = float(hsb0.y); sc1 = float(hsb1.x); bi1 = float(hsb1.y);
            } else {
                const ushort rs0 = as_type<ushort>(scales[ulong(r0) * 32ul + g]), rb0 = as_type<ushort>(biases[ulong(r0) * 32ul + g]);
                const ushort rs1 = as_type<ushort>(scales[ulong(r1) * 32ul + g]), rb1 = as_type<ushort>(biases[ulong(r1) * 32ul + g]);
                const float s0 = as_type<float>(uint(rs0) << 16u), b0 = as_type<float>(uint(rb0) << 16u), s1 = as_type<float>(uint(rs1) << 16u), b1 = as_type<float>(uint(rb1) << 16u);
                sc0 = 4.0f * s0; bi0 = fma(1.5f, s0, b0); sc1 = 4.0f * s1; bi1 = fma(1.5f, s1, b1);
                if (grp_lead) {
                    w_bad0 |= epm_sb_is_bad(rs0 & 0x7FFFu, rb0 & 0x7FFFu); w_bad1 |= epm_sb_is_bad(rs1 & 0x7FFFu, rb1 & 0x7FFFu);
                    s2_0 = fma(s0, s0, s2_0); b2_0 = fma(b0, b0, b2_0); s2_1 = fma(s1, s1, s2_1); b2_1 = fma(b1, b1, b2_1);
                }
            }
            half4 q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
            epm_q4_unpack8_noshuf(pw0.x, q0_0, q0_1); epm_q4_unpack8_noshuf(pw0.y, q0_2, q0_3);
            epm_q4_unpack8_noshuf(pw1.x, q1_0, q1_1); epm_q4_unpack8_noshuf(pw1.y, q1_2, q1_3);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < BM_Q; ++r) {
                const device half4* xr = reinterpret_cast<const device half4*>(x_h + ulong(r) * 2048ul + k + lk);
                a0[r] = fma(sc0, epm_h16_dot4(xr[0], xr[1], xr[2], xr[3], q0_0, q0_1, q0_2, q0_3), a0[r]);
                a1[r] = fma(sc1, epm_h16_dot4(xr[0], xr[1], xr[2], xr[3], q1_0, q1_1, q1_2, q1_3), a1[r]);
                if (grp_lead) { const float sx_g = sx_in[ulong(r) * 32ul + g]; a0[r] = fma(bi0, sx_g, a0[r]); a1[r] = fma(bi1, sx_g, a1[r]); }
            }
        }
        const float sn0 = PACKED_V2 ? stats[r0].x : sqrt(simd_sum(s2_0)), bn0 = PACKED_V2 ? stats[r0].y : sqrt(simd_sum(b2_0));
        const float sn1 = PACKED_V2 ? stats[r1].x : sqrt(simd_sum(s2_1)), bn1 = PACKED_V2 ? stats[r1].y : sqrt(simd_sum(b2_1));
        const bool  wb0 = PACKED_V2 ? ((as_type<uint>(sn0) & 0x80000000u) != 0u) : simd_any(w_bad0 != 0u);
        const bool  wb1 = PACKED_V2 ? ((as_type<uint>(sn1) & 0x80000000u) != 0u) : simd_any(w_bad1 != 0u);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_Q; ++r) {
            if (r >= M) continue;
            const float m0 = simd_sum(a0[r]), m1 = simd_sum(a1[r]);
            if (lane == 0u) {
                epm_qmv_record_row(m0, sn0, bn0, cs_r[r], gd_r[r], wb0, r0, y_col, r, write_rub, tg_rub, best_ub[r], best_mk[r]);
                if (has_b) epm_qmv_record_row(m1, sn1, bn1, cs_r[r], gd_r[r], wb1, r1, y_col, r, write_rub, tg_rub, best_ub[r], best_mk[r]);
            }
        }
    }
}

template <uint BM_Q>
kernel void qwen4_head_msb4_bp_qmv(
    const device half* x_h [[buffer(0)]], const device float* sx_in [[buffer(1)]],
    const device float2* cs_l2 [[buffer(2)]], const device float* guard [[buffer(3)]],
    const device uint32_t* w_msb4 [[buffer(4)]], const device bfloat* scales [[buffer(5)]],
    const device bfloat* biases [[buffer(6)]], device float* block_ub [[buffer(7)]],
    device uint32_t* block_mkey [[buffer(8)]], device half* row_ub_f16 [[buffer(9)]],
    constant EpmBlockPruneParams& p [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint blk = gid.x, y_col = blk * 64u;
    if (blk >= p.num_blocks || y_col >= p.N) return;
    alignas(16) threadgroup half tg_rub[BM_Q * 64u]; threadgroup float tg_ub[BM_Q * 4u]; threadgroup uint tg_mk[BM_Q * 4u];
    const bool write_rub = (p.mode_flags & 4u) != 0u; const uint first = y_col + sg * 16u, lim = min(first + 16u, p.N);
    float best_ub[BM_Q], gd_r[BM_Q]; uint best_mk[BM_Q]; float2 cs_r[BM_Q];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_Q; ++r) { best_ub[r] = epm_neg_inf(); best_mk[r] = 0u; cs_r[r] = (r < p.M) ? cs_l2[r] : float2(0.0f); gd_r[r] = (r < p.M) ? guard[r] : 0.0f; }
    const device uint2* w_u2 = reinterpret_cast<const device uint2*>(w_msb4);
    if ((p.mode_flags & 2u) != 0u) epm_head_msb4_qmv_loop<BM_Q, true>(x_h, sx_in, w_u2, scales, biases, cs_r, gd_r, best_ub, best_mk, tg_rub, first, lim, y_col, p.M, write_rub, lane);
    else                           epm_head_msb4_qmv_loop<BM_Q, false>(x_h, sx_in, w_u2, scales, biases, cs_r, gd_r, best_ub, best_mk, tg_rub, first, lim, y_col, p.M, write_rub, lane);
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_Q; ++r) { tg_ub[r * 4u + sg] = best_ub[r]; tg_mk[r * 4u + sg] = best_mk[r]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint M_eff = min(p.M, BM_Q);
    epm_bp_store_block_4sg(tg_ub, tg_mk, block_ub, block_mkey, p.num_blocks, blk, M_eff, sg, lane);
    if (write_rub) epm_bp_store_row_ub(tg_rub, row_ub_f16, y_col, p.N, M_eff, sg * 32u + lane);
}

#define EPM_QMV_H16_INST(NAME, BM_Q) \
    template [[host_name(#NAME)]] kernel void qwen4_head_msb4_bp_qmv<BM_Q>( \
        const device half*, const device float*, const device float2*, const device float*, \
        const device uint32_t*, const device bfloat*, const device bfloat*, \
        device float*, device uint32_t*, device half*, constant EpmBlockPruneParams&, uint3, uint, uint);
EPM_QMV_H16_INST(qwen4_head_msb4_bp_qmv_m1, 1u)
EPM_QMV_H16_INST(qwen4_head_msb4_bp_qmv_m2, 2u)
EPM_QMV_H16_INST(qwen4_head_msb4_bp_qmv_m3, 3u)
#undef EPM_QMV_H16_INST

// ============================================================================
// 8B. Tile-Contiguous MSB-4 + Int8 (s,b) + Exact L2 Residual R_n + X_panel
//     (0-SRAM, 0-barrier Stage 1 TN=4 MMA + Parallel Seed + Fused Stage 2, 0-ULP Exact Q6)
//     Layout per 64-row block (`HEAD_BP_BLK_WEIGHT_BYTES = 69,632 B`):
//       16 K-tiles (BK=128 = 2 groups) x 4,352 B:
//         [0..4095]   8 tiles x 32 uint4 nibbles (512B-aligned per tile, .xy = g0, .zw = g1)
//         [4096..4351] 8 tiles x 8 char4 signed int8 (qs0, qb0, qs1, qb1) indexed by `sm`
//     Trailing `row_meta[NB * 64]` (`1,024 B/block`): float4(s_step, b_step, R_n, W_norm_n).
//     Bias-free SWAR unpack: `X_panel` pre-scales odd (`hi`) lanes by 1/16 and stores
//     `sx_base[g*8+t] = float2(sx, 1024*sum(x_panel))`; `R_n` folds `0.06 * ||sc_hat||_2`.
// ============================================================================

constant constexpr uint EPM_BP_KTILE_BYTES     = 4352u;   // 4096 B nibbles + 256 B qsb
constant constexpr uint EPM_BP_BLK_BYTES       = 69632u;  // 16 * 4352 B
constant constexpr uint EPM_BP_XPANEL_SX_OFF   = 32768u;  // 32 * 256 * 4 B
constant constexpr uint EPM_BP_XPANEL_CS_OFF   = 34816u;  // + 32 * 8 * 8 B
constant constexpr uint EPM_BP_XPANEL_GD_OFF   = 34880u;  // + 8 * 8 B

static inline half2 epm_q4_lo2_raw_h2(uint w) { return as_type<half2>((w & 0x000F000Fu) | 0x64006400u); }
static inline half2 epm_q4_hi2_raw_h2(uint w) { return as_type<half2>((w & 0x00F000F0u) | 0x64006400u); }

static inline __attribute__((always_inline)) void epm_bp_mma_h2_4x_reg(
    half2 v0, half2 v1, half2 v2, half2 v3, half2 xh,
    thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1,
    thread simdgroup_float8x8& a2, thread simdgroup_float8x8& a3
) {
    simdgroup_half8x8 xf, f0, f1, f2, f3;
    xf.thread_elements()[0] = xh.x; xf.thread_elements()[1] = xh.y;
    f0.thread_elements()[0] = v0.x; f0.thread_elements()[1] = v0.y;
    f1.thread_elements()[0] = v1.x; f1.thread_elements()[1] = v1.y;
    f2.thread_elements()[0] = v2.x; f2.thread_elements()[1] = v2.y;
    f3.thread_elements()[0] = v3.x; f3.thread_elements()[1] = v3.y;
    simdgroup_multiply_accumulate(a0, f0, xf, a0);
    simdgroup_multiply_accumulate(a1, f1, xf, a1);
    simdgroup_multiply_accumulate(a2, f2, xf, a2);
    simdgroup_multiply_accumulate(a3, f3, xf, a3);
}

static inline half epm_f32_to_half_ftz(float f) {
    const uint mag = as_type<uint>(fabs(f));
    return (mag < 0x38800000u || mag > 0x477FE000u) ? 0.0h : half(f);
}

static inline half epm_f32_to_half_ftz_hi(float f) {
    const uint mag = as_type<uint>(fabs(f));
    if (mag > 0x477FE000u) return 0.0h;
    const float s = f * 0.0625f;
    return (as_type<uint>(fabs(s)) < 0x38800000u) ? 0.0h : half(s);
}

static inline half4 epm_f32x4_to_half4_panel(float4 f) {
    return half4(epm_f32_to_half_ftz(f.x), epm_f32_to_half_ftz_hi(f.y), epm_f32_to_half_ftz(f.z), epm_f32_to_half_ftz_hi(f.w));
}

static inline float4 epm_half4_panel_to_f32x4(half4 h) {
    return float4(float(h.x), float(h.y) * 16.0f, float(h.z), float(h.w) * 16.0f);
}

// Load-time packer: builds 512B-aligned tile-contiguous MSB-4 + int8 (s,b) + exact L2 R_n & W_norm_n.
// Grid = (NB, 1, 1), TG = (128, 1, 1) (4 SGs x 16 rows/SG, 32 lanes = 32 groups/row).
kernel void qwen4_head_pack_bp_i8sb(
    const device uint32_t* w_q6 [[buffer(0)]], const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]], device uchar* w_bp_out [[buffer(3)]],
    device float4* meta_out [[buffer(4)]], constant uint4& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint blk = gid.x, N = p.x, w_stride = p.z, g_stride = p.w;
    if (blk * 64u >= N || p.y != 2048u) return;

    device uchar* blk_out = w_bp_out + ulong(blk) * ulong(EPM_BP_BLK_BYTES);
    const uint g = lane, kt = g >> 1u, g_hi = g & 1u;

    for (uint r_it = 0u; r_it < 16u; ++r_it) {
        const uint row_in_blk = sg * 16u + r_it;
        const uint row = blk * 64u + row_in_blk;
        const uint tile = row_in_blk >> 3u, sm = row_in_blk & 7u;
        device uchar* kt_out  = blk_out + ulong(kt) * ulong(EPM_BP_KTILE_BYTES);
        device uint2* nib_u2  = reinterpret_cast<device uint2*>(kt_out) + ulong(tile) * 64ul;
        device char4* qsb_out = reinterpret_cast<device char4*>(kt_out + 4096u) + ulong(tile) * 8ul;

        if (row >= N) {
            #pragma clang loop unroll(full)
            for (uint sib = 0u; sib < 4u; ++sib) {
                const uint lane_bp = ((sm & 4u) << 2u) | ((sib & 2u) << 2u) | ((sm & 3u) << 1u) | (sib & 1u);
                nib_u2[lane_bp * 2u + g_hi] = uint2(0u, 0u);
            }
            if (g_hi == 0u) qsb_out[sm] = char4(0, 0, 0, 0);
            if (lane == 0u) meta_out[ulong(blk) * 64ul + ulong(row_in_blk)] = float4(0.0f, 0.0f, -1.0f, 0.0f);
            continue;
        }

        const ulong g_idx = ulong(row) * ulong(g_stride) + ulong(g);
        const ushort rs = as_type<ushort>(scales[g_idx]), rb = as_type<ushort>(biases[g_idx]);
        const float sf = as_type<float>(uint(rs) << 16u), bf = as_type<float>(uint(rb) << 16u);
        const uint bad_g = uint(((rs & 0x7FFFu) >= 0x7F80u) || ((rb & 0x7FFFu) >= 0x7F80u)
                              || (fabs(sf) > 1.0e10f) || (fabs(bf) > 1.0e10f));
        const float sc_f = (bad_g != 0u) ? 0.0f : (4.0f * sf);
        const float bi_f = (bad_g != 0u) ? 0.0f : fma(1.5f, sf, bf);

        const float s_max = simd_max(fabs(sc_f)), b_max = simd_max(fabs(bi_f));
        const bool any_bad = simd_any(bad_g != 0u);
        const float s_step = (s_max > 0.0f) ? (s_max / 127.0f) : 0.0f;
        const float b_step = (b_max > 0.0f) ? (b_max / 127.0f) : 0.0f;
        const int qs_i = (any_bad || s_step == 0.0f) ? 0 : clamp(int(rint(sc_f / s_step)), -127, 127);
        const int qb_i = (any_bad || b_step == 0.0f) ? 0 : clamp(int(rint(bi_f / b_step)), -127, 127);
        const int qs_nb = simd_shuffle_xor(qs_i, 1u), qb_nb = simd_shuffle_xor(qb_i, 1u);
        if (g_hi == 0u) qsb_out[sm] = char4(char(qs_i), char(qb_i), char(qs_nb), char(qb_nb));

        const float sc_hat = float(qs_i) * s_step, bi_hat = float(qb_i) * b_step;
        const device uint32_t* w_row = w_q6 + ulong(row) * ulong(w_stride);
        float r2 = 0.0f, wn2 = 0.0f;

        #pragma clang loop unroll(full)
        for (uint sib = 0u; sib < 4u; ++sib) {
            const ulong src_i = ulong(g * 4u + sib) * 3ul;
            const uint w0 = w_row[src_i], w1 = w_row[src_i + 1ul], w2 = w_row[src_i + 2ul];
            const uint2 p4 = epm_q6_to_msb4_u2(w0, w1, w2);
            const uint lane_bp = ((sm & 4u) << 2u) | ((sib & 2u) << 2u) | ((sm & 3u) << 1u) | (sib & 1u);
            nib_u2[lane_bp * 2u + g_hi] = p4;
            if (!any_bad) {
                half4 q6_0, q6_1, q6_2, q6_3, q4_0, q4_1, q4_2, q4_3;
                q4_q6_unpack16_h4(w0, w1, w2, q6_0, q6_1, q6_2, q6_3);
                q4_q4_unpack16_swar(p4, q4_0, q4_1, q4_2, q4_3);
                const float4 wt0 = fma(float4(q4_0), sc_hat, bi_hat), wt1 = fma(float4(q4_1), sc_hat, bi_hat);
                const float4 wt2 = fma(float4(q4_2), sc_hat, bi_hat), wt3 = fma(float4(q4_3), sc_hat, bi_hat);
                r2  += epm_ss4(fma(float4(q6_0), sf, bf) - wt0) + epm_ss4(fma(float4(q6_1), sf, bf) - wt1)
                     + epm_ss4(fma(float4(q6_2), sf, bf) - wt2) + epm_ss4(fma(float4(q6_3), sf, bf) - wt3);
                wn2 += epm_ss4(wt0) + epm_ss4(wt1) + epm_ss4(wt2) + epm_ss4(wt3);
            }
        }

        const float rn = fma(0.06f, sqrt(simd_sum(sc_hat * sc_hat)), sqrt(simd_sum(r2)));
        const float wn = sqrt(simd_sum(wn2));
        if (lane == 0u) {
            const bool rbad = any_bad || !epm_is_finite(rn) || !epm_is_finite(wn) || (rn >= 1.0e15f) || (wn >= 1.0e15f);
            meta_out[ulong(blk) * 64ul + ulong(row_in_blk)] = rbad ? float4(0.0f, 0.0f, -1.0f, 0.0f) : float4(s_step, b_step, rn, wn);
        }
    }
}

// Stage 0: Packs lane-major 32 KiB X_panel (odd lanes pre-scaled by 1/16) + 2 KiB float2(sx, sx_bias) + cs_l2/guard,
// computes exact L2 bounds (Stage 1 & Stage 3B), and resets surv_count[0..1]. Grid = (1, 1, 1), TG = (256, 1, 1).
kernel void qwen4_head_prep_x_panel_m8(
    const device bfloat* x [[buffer(0)]], device uchar* x_panel_out [[buffer(1)]],
    device float2* cs_l2_out [[buffer(2)]], device float* guard_out [[buffer(3)]],
    device uint32_t* surv_count [[buffer(4)]], constant EpmBlockPruneParams& p [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint M = min(p.M, 8u);
    if (sg == 0u && lane < 2u) surv_count[lane] = 0u;

    // Phase A: Build lane-major X_panel (32 KiB) + float2(sx, sx_bias) panel (2 KiB) for bias-free SWAR MMA.
    const uint qid = lane >> 2u;
    const uint sm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint col = (qid & 2u) | (lane & 1u);
    const uint tok0 = col * 2u, tok1 = tok0 + 1u;
    const uint base0 = (sm >> 1u) * 16u + (sm & 1u) * 4u;
    const bool v0 = tok0 < M, v1 = tok1 < M;
    const device bfloat* x0 = x + ulong(v0 ? tok0 : 0u) * 2048ul + base0;
    const device bfloat* x1 = x + ulong(v1 ? tok1 : 0u) * 2048ul + base0;
    device half2*  xp_base = reinterpret_cast<device half2*>(x_panel_out);
    device float2* sx_base = reinterpret_cast<device float2*>(x_panel_out + EPM_BP_XPANEL_SX_OFF);

    for (uint gi = sg; gi < 32u; gi += 8u) {
        const uint goff = gi * 64u;
        const half4 a0 = v0 ? epm_f32x4_to_half4_panel(q4_ld_bf16x4(x0 + goff))      : half4(0.0h);
        const half4 a1 = v0 ? epm_f32x4_to_half4_panel(q4_ld_bf16x4(x0 + goff + 8u)) : half4(0.0h);
        const half4 b0 = v1 ? epm_f32x4_to_half4_panel(q4_ld_bf16x4(x1 + goff))      : half4(0.0h);
        const half4 b1 = v1 ? epm_f32x4_to_half4_panel(q4_ld_bf16x4(x1 + goff + 8u)) : half4(0.0h);
        device half2* dst = xp_base + gi * 256u + lane;
        dst[  0] = half2(a0.x, b0.x); dst[ 32] = half2(a0.y, b0.y);
        dst[ 64] = half2(a0.z, b0.z); dst[ 96] = half2(a0.w, b0.w);
        dst[128] = half2(a1.x, b1.x); dst[160] = half2(a1.y, b1.y);
        dst[192] = half2(a1.z, b1.z); dst[224] = half2(a1.w, b1.w);
        const float4 sa_e = epm_half4_panel_to_f32x4(a0) + epm_half4_panel_to_f32x4(a1);
        const float4 sb_e = epm_half4_panel_to_f32x4(b0) + epm_half4_panel_to_f32x4(b1);
        float sa = epm_hsum4(sa_e), sb = epm_hsum4(sb_e);
        float ba = 1024.0f * epm_hsum4(float4(a0) + float4(a1));
        float bb = 1024.0f * epm_hsum4(float4(b0) + float4(b1));
        sa += simd_shuffle_xor(sa, 2u); sa += simd_shuffle_xor(sa, 4u); sa += simd_shuffle_xor(sa, 16u);
        sb += simd_shuffle_xor(sb, 2u); sb += simd_shuffle_xor(sb, 4u); sb += simd_shuffle_xor(sb, 16u);
        ba += simd_shuffle_xor(ba, 2u); ba += simd_shuffle_xor(ba, 4u); ba += simd_shuffle_xor(ba, 16u);
        bb += simd_shuffle_xor(bb, 2u); bb += simd_shuffle_xor(bb, 4u); bb += simd_shuffle_xor(bb, 16u);
        if (sm == 0u) { sx_base[gi * 8u + tok0] = float2(sa, ba); sx_base[gi * 8u + tok1] = float2(sb, bb); }
    }

    // Phase B: Exact L2 norms for bp_i8sb_m8 ([0..M-1]) and Path-B refine_blocks_m8 ([M..2M-1]).
    if (sg >= M) return;
    const uint r = sg;
    const device bfloat4* xr = reinterpret_cast<const device bfloat4*>(x + ulong(r) * 2048ul + ulong(lane) * 64ul);
    float x_ss = 0.0f, x_err_ss = 0.0f, ax = 0.0f, ftz_ax = 0.0f;
    uint bad_lane = 0u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float4 f0 = float4(xr[i * 2u]), f1 = float4(xr[i * 2u + 1u]);
        const float4 a0 = fabs(f0), a1 = fabs(f1);
        const uint4 u0 = as_type<uint4>(a0), u1 = as_type<uint4>(a1);
        bad_lane |= uint(any(u0 > 0x477FE000u) || any(u1 > 0x477FE000u));
        ftz_ax += epm_hsum4(select(float4(0.0f), a0, u0 < 0x38800000u) + select(float4(0.0f), a1, u1 < 0x38800000u));
        const half4 h0 = epm_f32x4_to_half4_panel(f0), h1 = epm_f32x4_to_half4_panel(f1);
        x_ss     += epm_ss4(f0) + epm_ss4(f1);
        x_err_ss += epm_ss4(f0 - epm_half4_panel_to_f32x4(h0)) + epm_ss4(f1 - epm_half4_panel_to_f32x4(h1));
        ax       += epm_hsum4(a0 + a1);
    }
    const uint ax_sub = uint(ax > 0.0f && as_type<uint>(ax) < 0x38800000u);
    const float mes_g = (ax == 0.0f) ? 0.0f : fma(64.0f, ftz_ax, fma(0.065f, ax, 5.0e-4f));
    const float meb_g = (ax == 0.0f) ? 0.0f : fma(1.05f, ftz_ax, fma(0.0012f, ax, 1.0e-5f));
    const float x_l2 = sqrt(simd_sum(x_ss)), x_err_l2 = sqrt(simd_sum(x_err_ss));
    const float mes2 = simd_sum(mes_g * mes_g), meb2 = simd_sum(meb_g * meb_g), tot_ax = simd_sum(ax);
    const bool any_bad = simd_any(bad_lane != 0u) || !epm_is_finite(x_l2) || !epm_is_finite(x_err_l2)
                       || (as_type<uint>(x_l2) >= 0x58000000u);
    const bool any_bad_mma = simd_any((bad_lane | ax_sub) != 0u) || (as_type<uint>(tot_ax) >= 0x4F000000u);
    if (lane == 0u) {
        const float2 cs0 = float2(x_l2, fma(2.0e-5f, x_l2, x_err_l2));
        const float  gd0 = any_bad ? as_type<float>(0x7F800000u) : 2.0e-4f;
        cs_l2_out[r]       = cs0;
        guard_out[r]       = gd0;
        reinterpret_cast<device float2*>(x_panel_out + EPM_BP_XPANEL_CS_OFF)[r] = cs0;
        reinterpret_cast<device float*>(x_panel_out + EPM_BP_XPANEL_GD_OFF)[r]  = gd0;
        cs_l2_out[p.M + r] = float2(sqrt(mes2), sqrt(meb2));
        guard_out[p.M + r] = any_bad_mma ? as_type<float>(0x7F800000u) : ((tot_ax == 0.0f) ? 0.0f : fma(tot_ax, 6.5e-5f, 2.0e-4f));
    }
}

// Stage 1: 2-SG TG=(64,1,1) BN=64 TN=4 4-buffer 0-atomic bias-free constant-cache X_panel + MSB4_i8sb pruner.
// `bp_buf` holds weights [0..NB*69632) + row_meta [NB*69632..); `out_ws` holds block_ub, block_mkey, and block-major row_ub_f16.
kernel void qwen4_head_bp_i8sb_m8(
    constant uchar* x_panel [[buffer(0)]], const device uchar* bp_buf [[buffer(1)]],
    device uchar* out_ws [[buffer(2)]], constant EpmBlockPruneParams& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint blk = gid.x, M = min(p.M, 8u);
    if (blk >= p.num_blocks || blk * 64u >= p.N || M == 0u || p.K != 2048u) return;

    const uint sm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint tok0 = sib * 2u, tok1 = tok0 + 1u;
    const uint gn0 = blk * 64u + sg * 32u + sm;

    const device float4* row_meta = reinterpret_cast<const device float4*>(bp_buf + ulong(p.num_blocks) * ulong(EPM_BP_BLK_BYTES));
    const float2 st0 = row_meta[gn0 +  0u].xy, st1 = row_meta[gn0 +  8u].xy;
    const float2 st2 = row_meta[gn0 + 16u].xy, st3 = row_meta[gn0 + 24u].xy;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device uchar* blk_ptr = bp_buf + ulong(blk) * ulong(EPM_BP_BLK_BYTES);
    constant half2*  xp_base = reinterpret_cast<constant half2*>(x_panel);
    constant float2* sx_base = reinterpret_cast<constant float2*>(x_panel + EPM_BP_XPANEL_SX_OFF);

    for (uint kt = 0u; kt < 16u; ++kt) {
        const device uchar* kp = blk_ptr + ulong(kt) * ulong(EPM_BP_KTILE_BYTES);
        const device uint4* np = reinterpret_cast<const device uint4*>(kp) + sg * 128u;
        const uint4 w0 = np[ 0u + lane], w1 = np[32u + lane], w2 = np[64u + lane], w3 = np[96u + lane];
        const device char4* qp = reinterpret_cast<const device char4*>(kp + 4096u) + sg * 32u;
        const char4 q0 = qp[0u + sm], q1 = qp[8u + sm], q2 = qp[16u + sm], q3 = qp[24u + sm];
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint g = kt * 2u + sub;
            const uint2 c0 = (sub == 0u) ? w0.xy : w0.zw, c1 = (sub == 0u) ? w1.xy : w1.zw;
            const uint2 c2 = (sub == 0u) ? w2.xy : w2.zw, c3 = (sub == 0u) ? w3.xy : w3.zw;
            constant half2* xp_g = xp_base + g * 256u;
            simdgroup_float8x8 tg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 tg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 tg2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 tg3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 2u; ++wi) {
                const uint a0 = (wi == 0u ? c0.x : c0.y), a1 = (wi == 0u ? c1.x : c1.y);
                const uint a2 = (wi == 0u ? c2.x : c2.y), a3 = (wi == 0u ? c3.x : c3.y);
                const uint xb = wi * 128u + lane;
                epm_bp_mma_h2_4x_reg(epm_q4_lo2_raw_h2(a0),       epm_q4_lo2_raw_h2(a1),       epm_q4_lo2_raw_h2(a2),       epm_q4_lo2_raw_h2(a3),       xp_g[xb +  0u], tg0, tg1, tg2, tg3);
                epm_bp_mma_h2_4x_reg(epm_q4_hi2_raw_h2(a0),       epm_q4_hi2_raw_h2(a1),       epm_q4_hi2_raw_h2(a2),       epm_q4_hi2_raw_h2(a3),       xp_g[xb + 32u], tg0, tg1, tg2, tg3);
                epm_bp_mma_h2_4x_reg(epm_q4_lo2_raw_h2(a0 >> 8u), epm_q4_lo2_raw_h2(a1 >> 8u), epm_q4_lo2_raw_h2(a2 >> 8u), epm_q4_lo2_raw_h2(a3 >> 8u), xp_g[xb + 64u], tg0, tg1, tg2, tg3);
                epm_bp_mma_h2_4x_reg(epm_q4_hi2_raw_h2(a0 >> 8u), epm_q4_hi2_raw_h2(a1 >> 8u), epm_q4_hi2_raw_h2(a2 >> 8u), epm_q4_hi2_raw_h2(a3 >> 8u), xp_g[xb + 96u], tg0, tg1, tg2, tg3);
            }
            const float2 s0 = sx_base[g * 8u + tok0], s1 = sx_base[g * 8u + tok1];
            acc0.thread_elements()[0] += fma(float(sub == 0u ? q0.x : q0.z) * st0.x, tg0.thread_elements()[0] - s0.y, float(sub == 0u ? q0.y : q0.w) * st0.y * s0.x);
            acc0.thread_elements()[1] += fma(float(sub == 0u ? q0.x : q0.z) * st0.x, tg0.thread_elements()[1] - s1.y, float(sub == 0u ? q0.y : q0.w) * st0.y * s1.x);
            acc1.thread_elements()[0] += fma(float(sub == 0u ? q1.x : q1.z) * st1.x, tg1.thread_elements()[0] - s0.y, float(sub == 0u ? q1.y : q1.w) * st1.y * s0.x);
            acc1.thread_elements()[1] += fma(float(sub == 0u ? q1.x : q1.z) * st1.x, tg1.thread_elements()[1] - s1.y, float(sub == 0u ? q1.y : q1.w) * st1.y * s1.x);
            acc2.thread_elements()[0] += fma(float(sub == 0u ? q2.x : q2.z) * st2.x, tg2.thread_elements()[0] - s0.y, float(sub == 0u ? q2.y : q2.w) * st2.y * s0.x);
            acc2.thread_elements()[1] += fma(float(sub == 0u ? q2.x : q2.z) * st2.x, tg2.thread_elements()[1] - s1.y, float(sub == 0u ? q2.y : q2.w) * st2.y * s1.x);
            acc3.thread_elements()[0] += fma(float(sub == 0u ? q3.x : q3.z) * st3.x, tg3.thread_elements()[0] - s0.y, float(sub == 0u ? q3.y : q3.w) * st3.y * s0.x);
            acc3.thread_elements()[1] += fma(float(sub == 0u ? q3.x : q3.z) * st3.x, tg3.thread_elements()[1] - s1.y, float(sub == 0u ? q3.y : q3.w) * st3.y * s1.x);
        }
    }

    alignas(16) threadgroup half tg_rub[8u * 64u];
    threadgroup float tg_ub[16u];
    threadgroup uint  tg_mk[16u];
    constant float2* cs_l2 = reinterpret_cast<constant float2*>(x_panel + EPM_BP_XPANEL_CS_OFF);
    constant float*  guard = reinterpret_cast<constant float*>(x_panel + EPM_BP_XPANEL_GD_OFF);

    #pragma clang loop unroll(full)
    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint m_idx = tok0 + mi;
        float u = epm_neg_inf(); uint km = 0u;
        if (m_idx < M) {
            const float2 cs = cs_l2[m_idx]; const float gd = guard[m_idx];
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                const uint gn_cur = gn0 + t * 8u;
                if (gn_cur < p.N) {
                    const float mid = (t == 0u) ? acc0.thread_elements()[mi] : (t == 1u) ? acc1.thread_elements()[mi]
                                    : (t == 2u) ? acc2.thread_elements()[mi] : acc3.thread_elements()[mi];
                    const float2 rw = row_meta[gn_cur].zw;
                    const float er = fma(rw.x, cs.x, rw.y * cs.y);
                    const bool bad = ((as_type<uint>(rw.x) & 0x80000000u) != 0u)
                                   || ((as_type<uint>(gd) & 0x7F800000u) == 0x7F800000u)
                                   || ((as_type<uint>(mid) & 0x7F800000u) == 0x7F800000u)
                                   || (as_type<uint>(er) >= 0x6E000000u);
                    const float uv = bad ? as_type<float>(0x7F800000u) : (mid + fma(1.005f, er, fma(0.0042f, fabs(mid), gd)));
                    const uint  mk = bad ? 0u : (((epm_f32_to_ordered_u32(mid) >> 18u) << 18u) | (gn_cur & 0x3FFFFu));
                    tg_rub[m_idx * 64u + sg * 32u + t * 8u + sm] = epm_f32_to_half_ceil(uv);
                    u = max(u, uv); km = max(km, mk);
                }
            }
        }
        epm_bp_simd_max8(u, km);
        if (sm == 0u) { tg_ub[m_idx * 2u + sg] = u; tg_mk[m_idx * 2u + sg] = km; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong blk_stride = ((ulong(M) * ulong(p.num_blocks) * 4ul + 255ul) & ~255ul);
    if (sg == 0u && lane < M) {
        const ulong out_off = ulong(lane) * ulong(p.num_blocks) + ulong(blk);
        reinterpret_cast<device float*>(out_ws)[out_off]                 = max(tg_ub[lane * 2u + 0u], tg_ub[lane * 2u + 1u]);
        reinterpret_cast<device uint32_t*>(out_ws + blk_stride)[out_off] = max(tg_mk[lane * 2u + 0u], tg_mk[lane * 2u + 1u]);
    }
    const uint tid = sg * 32u + lane;
    if (tid < M * 8u) {
        const uint r_w = tid >> 3u, c8 = tid & 7u;
        device half* row_ub_f16 = reinterpret_cast<device half*>(out_ws + blk_stride * 2ul);
        reinterpret_cast<device uint4*>(row_ub_f16 + (ulong(blk) * ulong(M) + ulong(r_w)) * 64ul)[c8] =
            reinterpret_cast<threadgroup uint4*>(tg_rub)[r_w * 8u + c8];
    }
}

// Stage 2A: Parallel per-row Q6 seed evaluator. Grid = (M, 1, 1), TG = (128, 1, 1) (4 SGs = 4 quadrant seeds/row).
kernel void qwen4_head_seed_glb_m8(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    const device uint32_t* block_mkey [[buffer(4)]], device float* row_glb_out [[buffer(5)]],
    constant EpmBlockPruneParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = gid.x, NB = p.num_blocks;
    if (r >= p.M) return;

    const device uint32_t* mk_r = block_mkey + ulong(r) * ulong(NB);
    uint bk = 0u;
    for (uint b = sg + lane * 4u; b < NB; b += 128u) bk = max(bk, mk_r[b]);
    bk = simd_max(bk);

    threadgroup float tg_sv[4];
    threadgroup uint  tg_ok[4];
    if (bk != 0u) {
        const uint seed_row = min(bk & 0x3FFFFu, p.N - 1u);
        const float sv = epm_head_q6_row_val(x + ulong(r) * ulong(p.K), w, scales, biases, seed_row, ulong(p.w_stride), ulong(p.g_stride), p.K, lane);
        if (lane == 0u) { tg_sv[sg] = sv; tg_ok[sg] = uint(epm_is_finite(sv)); }
    } else if (lane == 0u) {
        tg_sv[sg] = epm_neg_inf(); tg_ok[sg] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float best_g = epm_neg_inf();
        uint has_g = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_ok[s] != 0u && (has_g == 0u || tg_sv[s] > best_g)) { best_g = tg_sv[s]; has_g = 1u; }
        }
        row_glb_out[r] = (has_g != 0u) ? best_g : epm_neg_inf();
    }
}

// Stage 2B: Direct parallel block + contiguous block-major per-row survival filter.
// Grid = (64, 1, 1), TG = (256, 1, 1) (replaces serial filter_blocks_m8 + strided filter_rows_m8).
kernel void qwen4_head_filter_rows_direct_m8(
    const device float* block_ub [[buffer(0)]], const device half* row_ub_f16 [[buffer(1)]],
    const device float* row_glb [[buffer(2)]], device uint32_t* surv_blocks [[buffer(3)]],
    device atomic_uint* surv_count [[buffer(4)]], device uint32_t* surv_row_ids [[buffer(5)]],
    device uint16_t* surv_row_masks [[buffer(6)]], constant EpmBlockPruneParams& p [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint M = min(p.M, 8u), NB = p.num_blocks;
    if (M == 0u || NB == 0u) return;

    threadgroup float tg_glb[8];
    threadgroup uint  tg_has_glb[8], tg_bmask[4], sg_cnt[8], tg_base;
    if (tid < M) { const float g = row_glb[tid]; tg_glb[tid] = g; tg_has_glb[tid] = uint(epm_is_finite(g)); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint blk_slot = tid >> 6u, row_in_blk = tid & 63u;
    for (uint base_b = gid.x * 4u; base_b < NB; base_b += 256u) {
        if (tid < 4u) {
            const uint bb = base_b + tid;
            uint bm = 0u;
            if (bb < NB) {
                for (uint r = 0u; r < M; ++r) {
                    const float ub = block_ub[ulong(r) * ulong(NB) + ulong(bb)];
                    if (tg_has_glb[r] == 0u || !epm_is_finite(ub) || ub >= tg_glb[r]) bm |= (1u << r);
                }
            }
            tg_bmask[tid] = bm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((tg_bmask[0] | tg_bmask[1] | tg_bmask[2] | tg_bmask[3]) == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        if (tid == 0u) {
            uint nb_alive = 0u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) nb_alive += uint(tg_bmask[k] != 0u);
            if (nb_alive > 0u) {
                uint dst_b = atomic_fetch_add_explicit(surv_count + 0u, nb_alive, memory_order_relaxed);
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    if (tg_bmask[k] != 0u) surv_blocks[dst_b++] = ((base_b + k) & 0xFFFFu) | (tg_bmask[k] << 16u);
                }
            }
        }

        const uint b = base_b + blk_slot;
        const uint gn = b * 64u + row_in_blk;
        uint bm = tg_bmask[blk_slot], row_rmask = 0u;
        if (bm != 0u && gn < p.N) {
            while (bm != 0u) {
                const uint r = ctz(bm); bm &= (bm - 1u);
                const half h = row_ub_f16[(ulong(b) * ulong(M) + ulong(r)) * 64ul + ulong(row_in_blk)];
                if (tg_has_glb[r] == 0u || ((as_type<ushort>(h) & 0x7FFFu) >= 0x7C00u) || float(h) >= tg_glb[r]) row_rmask |= (1u << r);
            }
        }
        const uint keep = uint(row_rmask != 0u); uint l_off, sg_base;
        const uint chunk_tot = epm_tg_prefix_sum_256(keep, sg_cnt, lane, sg, l_off, sg_base);
        if (tid == 0u) tg_base = (chunk_tot > 0u) ? atomic_fetch_add_explicit(surv_count + 1u, chunk_tot, memory_order_relaxed) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (keep != 0u) {
            const uint dst = tg_base + sg_base + l_off;
            if (dst < EPM_HEAD_ROW_CAP) { surv_row_ids[dst] = gn; surv_row_masks[dst] = ushort(row_rmask); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
