#include "common.h"

// ============================================================================
// Qwen4-35B-A3B Standalone Metal 4.0 (Apple7) Zinc Router & MoE Kernels
//   12 PSOs (down from 18):
//     ABI-stable hot-path (called by ops_oxil_moe.blood & ops_linear_hc_moe.blood):
//       qwen4_zinc_v3_rtr_multi, qwen4_zinc_route_gu,
//       qwen4_zinc_route_gu_mma (zero-shuffle RegW BK=128, 2,176 B = 8 TGs/core), qwen4_zinc_route_gu_mma16
//     Unified set_bytes(0) ZincPairs & Prefill MoE:
//       qwen4_zinc_topk_down, qwen4_zinc_gu_pairs_affine, qwen4_zinc_v3_down_pairs,
//       qwen4_moe_prefill_router_bf16, qwen4_moe_prefill_group,
//       qwen4_moe_prefill_grouped_q4, qwen4_moe_prefill_qmv_q4, qwen4_moe_aux
// ============================================================================

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

constant constexpr uint ZN_FLAG_NORM_TOPK = 1u, ZN_FLAG_ADD_SHARED = 2u, ZN_FLAG_SHGATE_Q8 = 4u;
constant constexpr uint ZN_FLAG_SHARED_PREGATED = 8u, ZN_FLAG_SKIP_SHGATE = 16u, ZN_FLAG_SE_HALF = 1u << 14u;

// Unified Metal 4 GPU-Address-in-Params Structs (buffer(0))
struct alignas(16) ZnTopkDownArgs {
    const device bfloat *logits, *h, *ds, *db;
    const device uint32_t *wd;
    device uint32_t *inds, *masks;
    device float *scores;
    device bfloat *y;
    uint32_t num_tokens, flags;
};
static_assert(sizeof(ZnTopkDownArgs) == 80u, "ZnTopkDownArgs must be 80 bytes");

struct alignas(16) ZnPairsArgs {
    const device bfloat *x, *s0, *b0, *p7;
    const device uint32_t *inds, *pair_masks, *w0;
    const device void *p6, *p8;
    device bfloat *out;
    uint32_t num_tokens, flags, _pad[2];
};
static_assert(sizeof(ZnPairsArgs) == 96u, "ZnPairsArgs must be 96 bytes");

struct alignas(16) ZnPrefillRouterArgs {
    const device bfloat *X, *W_router, *W_shgate_s, *W_shgate_b;
    const device uint32_t *W_shgate;
    device bfloat *logits;
    device float *out_shgate;
    uint32_t num_tokens, flags;
};
static_assert(sizeof(ZnPrefillRouterArgs) == 64u, "ZnPrefillRouterArgs must be 64 bytes");

struct alignas(16) ZnGroupArgs {
    const device uint32_t *inds;
    device uint32_t *exp_offsets, *sorted_ts, *active_experts, *indirect_args;
    uint32_t num_tokens, flags;
};
static_assert(sizeof(ZnGroupArgs) == 48u, "ZnGroupArgs must be 48 bytes");

struct alignas(16) ZnGroupedArgs {
    const device bfloat *x, *s0, *b0, *s1, *b1;
    const device uint32_t *exp_offsets, *sorted_ts, *active_experts, *w0, *w1;
    device bfloat *out;
    uint32_t num_tokens, flags, is_gu, _pad[3];
};
static_assert(sizeof(ZnGroupedArgs) == 112u, "ZnGroupedArgs must be 112 bytes");

struct alignas(16) ZnAuxArgs {
    const device bfloat *src0;
    device void *buf1, *buf2, *buf3;
    device bfloat *dst;
    uint32_t num_tokens, flags, mode, _pad[3]; // 0=prefill_topk, 1=add_shared, 2=prefill_reduce
};
static_assert(sizeof(ZnAuxArgs) == 64u, "ZnAuxArgs must be 64 bytes");

// ============================================================================
// Shared Helpers (`zn_*`)
// ============================================================================

static inline bfloat zn_prefill_swiglu(float g, float u) { return bfloat(float(q4_silu_bf16(bfloat(g))) * float(bfloat(u))); }

static inline void zn_emit_local(device uint* ids, device float* scores, uint ts, uint e, float score, uint2 range) {
    const bool own = q4_owns(range, e);
    ids[ts] = own ? e - range.x : Q4_MOE_EXPERTS;
    scores[ts] = own ? score : 0.0f;
}

static inline half4 zn_clamp_h4(float4 v) { return clamp(half4(v), half(-65504.0h), half(65504.0h)); }
static inline half4 zn_dq4_reg(uint w, float sc, float bi) {
    return zn_clamp_h4(fma(q4_q8_unpack_swar(w), sc, bi));
}

static inline void zn_mma_h2(half2 w, const threadgroup half* xp, uint ld, thread simdgroup_float8x8& acc) {
    simdgroup_half8x8 wf, xf;
    wf.thread_elements()[0] = w.x; wf.thread_elements()[1] = w.y;
    simdgroup_load(xf, xp, ld, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(acc, wf, xf, acc);
}

static inline void zn_mma_u4_dual(
    uint4 pw, float sc, float bi, const threadgroup half* Xs, uint ld, uint xoff,
    thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1
) {
    half4 h0 = zn_dq4_reg(pw.x, sc, bi), h1 = zn_dq4_reg(pw.y, sc, bi);
    zn_mma_h2(h0.xy, Xs + xoff + 0u,  ld, a0); zn_mma_h2(h0.zw, Xs + xoff + 8u,  ld, a1);
    zn_mma_h2(h1.xy, Xs + xoff + 16u, ld, a0); zn_mma_h2(h1.zw, Xs + xoff + 24u, ld, a1);
    h0 = zn_dq4_reg(pw.z, sc, bi); h1 = zn_dq4_reg(pw.w, sc, bi);
    zn_mma_h2(h0.xy, Xs + xoff + 32u, ld, a0); zn_mma_h2(h0.zw, Xs + xoff + 40u, ld, a1);
    zn_mma_h2(h1.xy, Xs + xoff + 48u, ld, a0); zn_mma_h2(h1.zw, Xs + xoff + 56u, ld, a1);
}

template <uint NM>
static inline void zn_mma_h2_tm(half2 w, const threadgroup half* xp, uint ld, thread simdgroup_float8x8* acc) {
    simdgroup_half8x8 wf;
    wf.thread_elements()[0] = w.x; wf.thread_elements()[1] = w.y;
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) {
        simdgroup_half8x8 xf;
        simdgroup_load(xf, xp + (m * 8u) * ld, ld, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[m], wf, xf, acc[m]);
    }
}

template <uint NM>
static inline void zn_mma_u4_tm(uint4 pw, float sc, float bi, const threadgroup half* Xs, uint ld, uint xoff, thread simdgroup_float8x8* acc) {
    half4 h0 = zn_dq4_reg(pw.x, sc, bi), h1 = zn_dq4_reg(pw.y, sc, bi);
    zn_mma_h2_tm<NM>(h0.xy, Xs + xoff + 0u,  ld, acc); zn_mma_h2_tm<NM>(h0.zw, Xs + xoff + 8u,  ld, acc);
    zn_mma_h2_tm<NM>(h1.xy, Xs + xoff + 16u, ld, acc); zn_mma_h2_tm<NM>(h1.zw, Xs + xoff + 24u, ld, acc);
    h0 = zn_dq4_reg(pw.z, sc, bi); h1 = zn_dq4_reg(pw.w, sc, bi);
    zn_mma_h2_tm<NM>(h0.xy, Xs + xoff + 32u, ld, acc); zn_mma_h2_tm<NM>(h0.zw, Xs + xoff + 40u, ld, acc);
    zn_mma_h2_tm<NM>(h1.xy, Xs + xoff + 48u, ld, acc); zn_mma_h2_tm<NM>(h1.zw, Xs + xoff + 56u, ld, acc);
}

template <uint MAX_T, bool IS_SHGATE>
static inline void zn_rtr_row_block(
    const device ushort4* X4, const device ushort4* Wr4,
    const device uint32_t* W_shgate, const device bfloat* W_shgate_s, const device bfloat* W_shgate_b,
    device bfloat* logits, device float* out_shgate, uint expert, uint lane, uint t_base, uint n_tok, bool is_q8
) {
    float acc[MAX_T] = {};
    if (!IS_SHGATE) {
        const device uint4 *X8 = reinterpret_cast<const device uint4*>(X4), *Wr8 = reinterpret_cast<const device uint4*>(Wr4);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint vi8 = lane + i * 32u;
            const uint4 wr = Wr8[vi8];
            const float4 w0 = q4_u16x4_to_f4(as_type<ushort4>(wr.xy)), w1 = q4_u16x4_to_f4(as_type<ushort4>(wr.zw));
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) if (t < n_tok) {
                const uint4 xr = X8[(t_base + t) * 256u + vi8];
                acc[t] += dot(w0, q4_u16x4_to_f4(as_type<ushort4>(xr.xy))) + dot(w1, q4_u16x4_to_f4(as_type<ushort4>(xr.zw)));
            }
        }
    } else {
        for (uint i = 0u; i < 16u; ++i) {
            const uint vi = lane + i * 32u;
            const float4 w = float4(bfloat4(is_q8 ? q4_dequant_q8_x4(W_shgate[vi], float(W_shgate_s[vi >> 4u]), float(W_shgate_b[vi >> 4u]))
                                                  : float4(reinterpret_cast<const device bfloat4*>(W_shgate)[vi])));
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) if (t < n_tok) acc[t] += dot(w, q4_u16x4_to_f4(X4[(t_base + t) * 512u + vi]));
        }
    }
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) if (t < n_tok) {
        const float s = simd_sum(acc[t]);
        if (lane == 0u) {
            if (IS_SHGATE) out_shgate[t_base + t] = float(q4_sigmoid_bf16(bfloat(s)));
            else           logits[(t_base + t) * Q4_MOE_EXPERTS + expert] = bfloat(s);
        }
    }
}

template <bool IS_SHGATE>
static inline void zn_rtr_dispatch_t(
    const device ushort4* X4, const device ushort4* Wr4, const device uint32_t* W_sh, const device bfloat* Ws, const device bfloat* Wb,
    device bfloat* logits, device float* out_sh, uint expert, uint lane, uint T, bool is_q8
) {
    if (T == 1u)       zn_rtr_row_block<1u,  IS_SHGATE>(X4, Wr4, W_sh, Ws, Wb, logits, out_sh, expert, lane, 0u, 1u, is_q8);
    else if (T <= 4u)  zn_rtr_row_block<4u,  IS_SHGATE>(X4, Wr4, W_sh, Ws, Wb, logits, out_sh, expert, lane, 0u, T, is_q8);
    else if (T <= 8u)  zn_rtr_row_block<8u,  IS_SHGATE>(X4, Wr4, W_sh, Ws, Wb, logits, out_sh, expert, lane, 0u, T, is_q8);
    else if (T <= 16u) zn_rtr_row_block<16u, IS_SHGATE>(X4, Wr4, W_sh, Ws, Wb, logits, out_sh, expert, lane, 0u, T, is_q8);
    else for (uint tb = 0u; tb < T; tb += 16u) zn_rtr_row_block<16u, IS_SHGATE>(X4, Wr4, W_sh, Ws, Wb, logits, out_sh, expert, lane, tb, min(16u, T - tb), is_q8);
}

static inline float zn_load16_packed_u4(const device bfloat* x, thread ushort4* h) {
    const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
    const uint4 r0 = x8[0], r1 = x8[1];
    h[0] = as_type<ushort4>(r0.xy); h[1] = as_type<ushort4>(r0.zw);
    h[2] = as_type<ushort4>(r1.xy); h[3] = as_type<ushort4>(r1.zw);
    float s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { const float4 v = q4_u16x4_to_f4(h[i]); s += (v.x + v.y) + (v.z + v.w); }
    return s;
}

template <bool FMA_CHAIN>
static inline float zn_dot16_packed(float4 f0, float4 f1, float4 f2, float4 f3, const thread ushort4* x) {
    const float4 x0 = q4_u16x4_to_f4(x[0]), x1 = q4_u16x4_to_f4(x[1]), x2 = q4_u16x4_to_f4(x[2]), x3 = q4_u16x4_to_f4(x[3]);
    if (FMA_CHAIN) {
        float a = fma(f0.x, x0.x, 0.0f);
        a = fma(f0.y, x0.y, a); a = fma(f0.z, x0.z, a); a = fma(f0.w, x0.w, a);
        a = fma(f1.x, x1.x, a); a = fma(f1.y, x1.y, a); a = fma(f1.z, x1.z, a); a = fma(f1.w, x1.w, a);
        a = fma(f2.x, x2.x, a); a = fma(f2.y, x2.y, a); a = fma(f2.z, x2.z, a); a = fma(f2.w, x2.w, a);
        a = fma(f3.x, x3.x, a); a = fma(f3.y, x3.y, a); a = fma(f3.z, x3.z, a); return fma(f3.w, x3.w, a);
    }
    return (f0.x*x0.x + f0.y*x0.y + f0.z*x0.z + f0.w*x0.w) + (f1.x*x1.x + f1.y*x1.y + f1.z*x1.z + f1.w*x1.w)
         + (f2.x*x2.x + f2.y*x2.y + f2.z*x2.z + f2.w*x2.w) + (f3.x*x3.x + f3.y*x3.y + f3.z*x3.z + f3.w*x3.w);
}

// Unified 0-ULP Q4 Gate+Up+SwiGLU 2-row QMV (shared by ZincPairs decode and Prefill T=33..127).
template <uint MAX_C, bool PREFILL>
static inline void zn_q4_gu_2rows(
    const device bfloat* X, const device uint2* Wg2, const device uint2* Wu2,
    Q4Affine gm, Q4Affine um, device bfloat* H, ulong base_r0, uint row0, const thread uint* ts, uint cnt, uint lane
) {
    const uint n_c = (MAX_C <= 2u) ? MAX_C : cnt;
    float g[2][MAX_C] = {}, u[2][MAX_C] = {};
    #pragma unroll
    for (uint kb = 0u; kb < 4u; ++kb) {
        const uint w_off = kb * 32u + lane, s_off = kb * 8u + (lane >> 2u);
        uint2 wgv[2], wuv[2]; float2 sbg[2], sbu[2];
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            const ulong br = base_r0 + ulong(rr);
            wgv[rr] = Wg2[br * 128ul + w_off]; wuv[rr] = Wu2[br * 128ul + w_off];
            sbg[rr] = gm.load(br * 32ul + s_off); sbu[rr] = um.load(br * 32ul + s_off);
        }
        if (MAX_C == 1u) {
            float4 xt[4]; const float sx = q4_q4_load16_swar(X + ulong(ts[0] >> 3u) * Q4_HIDDEN_SIZE + kb * 512u + lane * 16u, xt);
            #pragma unroll
            for (uint rr = 0u; rr < 2u; ++rr) { g[rr][0] += q4_q4_dot16_swar(wgv[rr], xt, sbg[rr], sx); u[rr][0] += q4_q4_dot16_swar(wuv[rr], xt, sbu[rr], sx); }
        } else if (MAX_C == 2u) {
            float4 xt0[4], xt1[4];
            const float s0 = q4_q4_load16_swar(X + ulong(ts[0] >> 3u) * Q4_HIDDEN_SIZE + kb * 512u + lane * 16u, xt0);
            const float s1 = q4_q4_load16_swar(X + ulong(ts[1] >> 3u) * Q4_HIDDEN_SIZE + kb * 512u + lane * 16u, xt1);
            #pragma unroll
            for (uint rr = 0u; rr < 2u; ++rr) { q4_q4_dot16_x2_swar(wgv[rr], xt0, s0, xt1, s1, sbg[rr], g[rr][0], g[rr][1]); q4_q4_dot16_x2_swar(wuv[rr], xt0, s0, xt1, s1, sbu[rr], u[rr][0], u[rr][1]); }
        } else {
            ushort4 x_tok[MAX_C][4]; float sx[MAX_C];
            #pragma unroll
            for (uint c = 0u; c < MAX_C; ++c) if (c < n_c) sx[c] = zn_load16_packed_u4(X + ulong(ts[c] >> 3u) * Q4_HIDDEN_SIZE + kb * 512u + lane * 16u, x_tok[c]);
            #pragma unroll
            for (uint rr = 0u; rr < 2u; ++rr) {
                half4 q[4];
                q4_q4_unpack16_swar(wgv[rr], q[0], q[1], q[2], q[3]);
                const float4 fg0 = float4(q[0]), fg1 = float4(q[1]), fg2 = float4(q[2]), fg3 = float4(q[3]);
                #pragma unroll
                for (uint c = 0u; c < MAX_C; ++c) if (c < n_c) g[rr][c] += fma(sbg[rr].x, zn_dot16_packed<false>(fg0, fg1, fg2, fg3, x_tok[c]), sbg[rr].y * sx[c]);
                q4_q4_unpack16_swar(wuv[rr], q[0], q[1], q[2], q[3]);
                const float4 fu0 = float4(q[0]), fu1 = float4(q[1]), fu2 = float4(q[2]), fu3 = float4(q[3]);
                #pragma unroll
                for (uint c = 0u; c < MAX_C; ++c) if (c < n_c) u[rr][c] += fma(sbu[rr].x, zn_dot16_packed<false>(fu0, fu1, fu2, fu3, x_tok[c]), sbu[rr].y * sx[c]);
            }
        }
    }
    for (uint c = 0u; c < n_c; ++c) {
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            const float vg = simd_sum(g[rr][c]), vu = simd_sum(u[rr][c]);
            if (lane == 0u) H[ulong(ts[c]) * Q4_MOE_INTER + row0 + rr] = PREFILL ? zn_prefill_swiglu(vg, vu) : q4_bf16_swiglu(vg, vu);
        }
    }
}

// ============================================================================
// PART 1: Hot-Path Routers & Zinc v3_pairs Decode / Verify (contract(fast))
// ============================================================================
#pragma clang fp contract(fast)

#define ZN_ROUTE_GU_PARAMS \
    const device bfloat* x [[buffer(0)]], const device ushort4* router [[buffer(1)]], \
    const device uint* w0 [[buffer(2)]], const device bfloat* s0 [[buffer(3)]], const device bfloat* b0 [[buffer(4)]], \
    device bfloat* logits [[buffer(5)]], device float* shgate [[buffer(6)]], \
    const device uint* wg [[buffer(7)]], const device bfloat* gs [[buffer(8)]], const device bfloat* gb [[buffer(9)]], \
    const device uint* wu [[buffer(10)]], const device bfloat* us [[buffer(11)]], const device bfloat* ub [[buffer(12)]], \
    device bfloat* h [[buffer(13)]], constant ZincParams& params [[buffer(14)]], \
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

kernel void qwen4_zinc_v3_rtr_multi(
    const device bfloat* X [[buffer(0)]], const device bfloat* W_router [[buffer(1)]],
    const device uint32_t* W_sh [[buffer(2)]], const device bfloat* Ws [[buffer(3)]], const device bfloat* Wb [[buffer(4)]],
    device bfloat* logits [[buffer(5)]], device float* out_sh [[buffer(6)]], constant ZincParams& params [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint T = params.num_tokens, gy = tgpig.y;
    if (T == 0u || gy > 32u) return;
    const device ushort4* X4 = reinterpret_cast<const device ushort4*>(X);
    if (gy == 32u) {
        if (sg == 0u && ((params.flags & ZN_FLAG_SKIP_SHGATE) == 0u))
            zn_rtr_dispatch_t<true>(X4, nullptr, W_sh, Ws, Wb, logits, out_sh, 0u, lane, T, (params.flags & ZN_FLAG_SHGATE_Q8) != 0u);
        return;
    }
    const uint expert = gy * 8u + sg;
    zn_rtr_dispatch_t<false>(X4, reinterpret_cast<const device ushort4*>(W_router) + ulong(expert) * 512ul, nullptr, nullptr, nullptr, logits, out_sh, expert, lane, T, false);
}

kernel void qwen4_zinc_route_gu(ZN_ROUTE_GU_PARAMS) {
    const uint id = group.x * 2u + sg, n = params.num_tokens;
    const uint se_inter = ((params.flags & ZN_FLAG_SE_HALF) != 0u) ? 256u : Q4_MOE_INTER, shgate_id = 256u + (se_inter >> 1u);
    const device ushort4* x4 = reinterpret_cast<const device ushort4*>(x);
    if (id < 256u)           zn_rtr_dispatch_t<false>(x4, router + id * 512u, nullptr, nullptr, nullptr, logits, shgate, id, lane, n, false);
    else if (id == shgate_id) zn_rtr_dispatch_t<true>(x4, nullptr, w0, s0, b0, logits, shgate, 0u, lane, n, true);
    else if (id < shgate_id) {
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint row = (id - 256u) * 2u + r, w = row * 512u, g = row * 16u;
            if (n == 1u)      q4_shared_dual<1u, true>(x, wg+w, gs+g, gb+g, wu+w, us+g, ub+g, h+row, 1u, Q4_HIDDEN_SIZE, se_inter, lane, false);
            else if (n <= 4u) q4_shared_dual<4u, true>(x, wg+w, gs+g, gb+g, wu+w, us+g, ub+g, h+row, n,  Q4_HIDDEN_SIZE, se_inter, lane, false);
            else              q4_shared_dual<8u, true>(x, wg+w, gs+g, gb+g, wu+w, us+g, ub+g, h+row, n,  Q4_HIDDEN_SIZE, se_inter, lane, false);
        }
    }
}

// Hot-path fused Router + SE Gate+Up+SwiGLU + shgate: zero-shuffle RegW BK=128 (2,176 B = 8 TGs/core M<=8, 4,352 B = 7 TGs/core M<=16, maxThr=1024).
template <uint TILE_M>
static inline void zn_route_gu_mma_impl(
    threadgroup half* Xs,
    const device bfloat* x, const device ushort4* router, const device uint* w0, const device bfloat* s0, const device bfloat* b0,
    device bfloat* logits, device float* shgate,
    const device uint* wg, const device bfloat* gs, const device bfloat* gb,
    const device uint* wu, const device bfloat* us, const device bfloat* ub,
    device bfloat* h, constant ZincParams& params, uint3 group, uint sg, uint lane
) {
    constexpr uint NM = TILE_M / 8u, BK = 128u, BK_PAD = 136u;
    const uint se_inter = ((params.flags & ZN_FLAG_SE_HALF) != 0u) ? 256u : Q4_MOE_INTER, shgate_gx = 8u + (se_inter >> 4u);
    const uint t_base = group.y * TILE_M;
    if (t_base >= params.num_tokens || group.x > shgate_gx) return;
    const uint n = min(TILE_M, params.num_tokens - t_base);

    if (group.x == shgate_gx) {
        const uint sg_t0 = sg * 4u;
        if (sg_t0 < n) zn_rtr_row_block<4u, true>(reinterpret_cast<const device ushort4*>(x), nullptr, w0, s0, b0, logits, shgate, 0u, lane, t_base + sg_t0, min(4u, n - sg_t0), true);
        return;
    }

    const uint tid = sg * 32u + lane;
    const uint xr0 = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint x_perm = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
    const device bfloat* x_tile = x + ulong(t_base) * Q4_HIDDEN_SIZE + xc;
    const uint qid = lane >> 2u, sm = (qid & 4u) + ((lane >> 1u) & 3u), col = (qid & 2u) | (lane & 1u);

    simdgroup_float8x8 acc[NM];
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) acc[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (group.x < 8u) {
        const uint col0 = group.x * 32u, w_row = col0 + sg * 8u + sm;
        const device uint4* wr8 = reinterpret_cast<const device uint4*>(router + ulong(w_row) * 512ul) + ulong(col) * 4ul;
        for (uint k = 0u; k < Q4_HIDDEN_SIZE; k += BK) {
            #pragma unroll
            for (uint m = 0u; m < NM; ++m) {
                const uint xr = m * 8u + xr0, xm32 = (xr < n) ? 0xFFFFFFFFu : 0u;
                const uint4 raw = (*reinterpret_cast<const device uint4*>(x_tile + ulong(min(xr, n - 1u)) * Q4_HIDDEN_SIZE + k)) & xm32;
                float4 f0, f1; q4_uint4_to_f32x2(raw, f0, f1);
                const half4 hh0 = zn_clamp_h4(f0), hh1 = zn_clamp_h4(f1);
                threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(Xs + xr * BK_PAD + x_perm);
                xd2[0] = hh0.xy; xd2[4] = hh0.zw; xd2[8] = hh1.xy; xd2[12] = hh1.zw;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint k8 = k >> 3u;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                float4 w0f, w1f; q4_uint4_to_f32x2(wr8[k8 + c], w0f, w1f);
                const half4 wh0 = half4(w0f), wh1 = half4(w1f);
                zn_mma_h2_tm<NM>(wh0.xy, Xs + c * 32u + 0u,  BK_PAD, acc);
                zn_mma_h2_tm<NM>(wh0.zw, Xs + c * 32u + 8u,  BK_PAD, acc);
                zn_mma_h2_tm<NM>(wh1.xy, Xs + c * 32u + 16u, BK_PAD, acc);
                zn_mma_h2_tm<NM>(wh1.zw, Xs + c * 32u + 24u, BK_PAD, acc);
            }
            if (k + BK < Q4_HIDDEN_SIZE) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* stage = reinterpret_cast<threadgroup float*>(Xs);
        #pragma unroll
        for (uint m = 0u; m < NM; ++m) simdgroup_store(acc[m], stage + (m * 8u) * 32u + sg * 8u, 32u, ulong2(0, 0), true);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* lt = logits + ulong(t_base) * Q4_MOE_EXPERTS;
        #pragma unroll
        for (uint p = 0u; p < 2u * NM; ++p) { const uint idx = tid + p * 128u, r = idx >> 5u; if (r < n) lt[ulong(r) * Q4_MOE_EXPERTS + col0 + (idx & 31u)] = bfloat(stage[idx]); }
        return;
    }

    const uint col0 = (group.x - 8u) * 16u;
    const bool is_up = (sg >= 2u);
    const uint w_row = col0 + (sg & 1u) * 8u + sm;
    const device uint4* W4 = reinterpret_cast<const device uint4*>((is_up ? wu : wg) + ulong(w_row) * 512ul) + ulong(col) * 2ul;
    const device ushort* Sp = reinterpret_cast<const device ushort*>((is_up ? us : gs) + ulong(w_row) * 16ul);
    const device ushort* Bp = reinterpret_cast<const device ushort*>((is_up ? ub : gb) + ulong(w_row) * 16ul);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint t = 0u; t < 16u; ++t) {
        // Overlap 128 B W4 burst + scale/bias load with Xs load & barrier (only 2 uint4s live -> maxThr=1024!).
        const uint4 c0 = W4[t * 8u], c1 = W4[t * 8u + 1u];
        const ushort2 sb = ushort2(Sp[t], Bp[t]);
        const ulong kb = ulong(t) * BK;
        #pragma unroll
        for (uint m = 0u; m < NM; ++m) {
            const uint xr = m * 8u + xr0, xm32 = (xr < n) ? 0xFFFFFFFFu : 0u;
            const uint4 raw = (*reinterpret_cast<const device uint4*>(x_tile + ulong(min(xr, n - 1u)) * Q4_HIDDEN_SIZE + kb)) & xm32;
            float4 f0, f1; q4_uint4_to_f32x2(raw, f0, f1);
            const half4 hh0 = zn_clamp_h4(f0), hh1 = zn_clamp_h4(f1);
            threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(Xs + xr * BK_PAD + x_perm);
            xd2[0] = hh0.xy; xd2[4] = hh0.zw; xd2[8] = hh1.xy; xd2[12] = hh1.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float2 sbf = as_type<float2>(uint2(sb) << 16u);
        if (NM == 1u) {
            zn_mma_u4_dual(c0, sbf.x, sbf.y, Xs, BK_PAD, 0u,  acc[0], acc1);
            zn_mma_u4_dual(c1, sbf.x, sbf.y, Xs, BK_PAD, 64u, acc[0], acc1);
        } else {
            zn_mma_u4_tm<NM>(c0, sbf.x, sbf.y, Xs, BK_PAD, 0u,  acc);
            zn_mma_u4_tm<NM>(c1, sbf.x, sbf.y, Xs, BK_PAD, 64u, acc);
        }
        if (t + 1u < 16u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (NM == 1u) {
        acc[0].thread_elements()[0] += acc1.thread_elements()[0];
        acc[0].thread_elements()[1] += acc1.thread_elements()[1];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *stage_g = reinterpret_cast<threadgroup float*>(Xs), *stage_u = stage_g + TILE_M * 16u;
    threadgroup float *ms = is_up ? stage_u : stage_g;
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) simdgroup_store(acc[m], ms + (m * 8u) * 16u + (sg & 1u) * 8u, 16u, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat* ht = h + ulong(t_base) * se_inter;
    #pragma unroll
    for (uint p = 0u; p < NM; ++p) { const uint idx = tid + p * 128u, r = idx >> 4u; if (r < n) ht[ulong(r) * se_inter + col0 + (idx & 15u)] = zn_prefill_swiglu(stage_g[idx], stage_u[idx]); }
}

kernel void qwen4_zinc_route_gu_mma(ZN_ROUTE_GU_PARAMS)   { alignas(16) threadgroup half s[8u  * 136u]; zn_route_gu_mma_impl<8u> (s, x,router,w0,s0,b0,logits,shgate,wg,gs,gb,wu,us,ub,h,params,group,sg,lane); }
kernel void qwen4_zinc_route_gu_mma16(ZN_ROUTE_GU_PARAMS) { alignas(16) threadgroup half s[16u * 136u]; zn_route_gu_mma_impl<16u>(s, x,router,w0,s0,b0,logits,shgate,wg,gs,gb,wu,us,ub,h,params,group,sg,lane); }

// ============================================================================
// PART 2: Unified set_bytes(0) Zinc v3_pairs Decode Fallback (0-ULP reference)
// ============================================================================

kernel void qwen4_zinc_topk_down(
    constant ZnTopkDownArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint ids[2][8]; threadgroup float weights[2][8];
    const uint T = a.num_tokens, num_pairs = (T + 1u) >> 1u;
    if (group.x < num_pairs) {
        const uint t0 = group.x * 2u, tok = t0 + sg;
        if (t0 >= T) return;
        const uint2 range = q4_expert_range(a.flags);
        const bool norm_topk = (a.flags & ZN_FLAG_NORM_TOPK) != 0u, solo = (t0 + 1u == T);
        if (tok < T) {
            uint sel_i[8]; float sel_p[8]; q4_exact_topk8(a.logits + ulong(tok) * Q4_MOE_EXPERTS, lane, sel_i, sel_p);
            if (lane == 0u) {
                if (norm_topk) {
                    float total = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) total += sel_p[j];
                    const float denom = float(bfloat(total));
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sel_p[j] = float(bfloat(precise::divide(sel_p[j], denom)));
                }
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (solo) zn_emit_local(a.inds, a.scores, t0 * 8u + j, sel_i[j], sel_p[j], range);
                    else { ids[sg][j] = sel_i[j]; weights[sg][j] = sel_p[j]; }
                }
                if (solo) a.masks[group.x] = 0u;
            }
        }
        if (solo) return;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
        const uint j = lane & 7u, first = ids[0][j];
        if (lane < 8u) zn_emit_local(a.inds, a.scores, t0 * 8u + j, first, weights[0][j], range);
        uint pmask = 0u, original = j, second = ids[1][j]; float score = weights[1][j];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            const uint e = simd_shuffle(first, ushort(s)), match = simd_min(second == e ? j : 8u);
            if (match < 8u) {
                const ushort src = ushort(j == s ? match : j == match ? s : j);
                second = simd_shuffle(second, src); score = simd_shuffle(score, src); original = simd_shuffle(original, src);
                if (q4_owns(range, e)) pmask |= 1u << s;
            }
        }
        if (lane < 8u) zn_emit_local(a.inds, a.scores, (t0 + 1u) * 8u + j, second, score, range);
        const uint order = simd_or(original << (8u + 3u * j));
        if (lane == 0u) a.masks[group.x] = pmask | order;
        return;
    }
    const uint base = (group.x - num_pairs) * 8u + sg * 4u;
    const bool se_half = (a.flags & ZN_FLAG_SE_HALF) != 0u;
    const uint se_k = se_half ? 256u : Q4_MOE_INTER;
    const ulong se_kw = se_half ? 64ul : 128ul, se_kg = se_half ? 2ul : 4ul;
    if (T == 1u || (a.flags & Q4_INDEPENDENT_ROWS)) {
        float4 v[4] = {}; q4_q8_decode4<7u>(a.h, a.wd, a.ds, a.db, se_k, se_kw, se_kg, base, lane, T, v);
        if (lane == 0u) {
            #pragma unroll
            for (uint t = 0u; t < 4u; ++t) if (t < T) q4_st_bf16x4(a.y + t * Q4_HIDDEN_SIZE + base, v[t]);
        }
    } else {
        #pragma unroll
        for (uint r = 0u; r < 4u; r += 2u) {
            const uint row = base + r; const ulong w = ulong(row) * se_kw, g = ulong(row) * se_kg;
            q4_shared_dual<4u, false>(a.h, a.wd+w, a.ds+g, a.db+g, a.wd+w+se_kw, a.ds+g+se_kg, a.db+g+se_kg, a.y+row, T, se_k, Q4_HIDDEN_SIZE, lane, false);
        }
    }
}

kernel void qwen4_zinc_gu_pairs_affine(
    constant ZnPairsArgs& a [[buffer(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgpig.y * 4u + sg * 2u, ts = tgpig.z, tok = ts >> 3u;
    if (tok >= a.num_tokens || row0 >= Q4_MOE_INTER || a.inds[ts] >= Q4_MOE_EXPERTS) return;
    const bool paired = ((a.pair_masks[tok >> 1u] >> (ts & 7u)) & 1u) != 0u;
    if (paired && ((tok & 1u) == 1u)) return;
    const Q4Affine gm{a.s0, a.b0, q4_packed(a.flags, Q4_GATE)}, um{a.p7, reinterpret_cast<const device bfloat*>(a.p8), q4_packed(a.flags, Q4_UP)};
    const device uint2 *Wg2 = reinterpret_cast<const device uint2*>(a.w0), *Wu2 = reinterpret_cast<const device uint2*>(a.p6);
    const ulong base_r0 = ulong(a.inds[ts]) * Q4_MOE_INTER + row0;
    const uint tsv[2] = { ts, ts + 8u };
    if (paired) zn_q4_gu_2rows<2u, false>(a.x, Wg2, Wu2, gm, um, a.out, base_r0, row0, tsv, 2u, lane);
    else        zn_q4_gu_2rows<1u, false>(a.x, Wg2, Wu2, gm, um, a.out, base_r0, row0, tsv, 1u, lane);
}

kernel void qwen4_zinc_v3_down_pairs(
    constant ZnPairsArgs& a [[buffer(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
    uint slot [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint RPS = 16u;
    const uint T = a.num_tokens, row0 = tgpig.x * RPS, pair = tgpig.z, t0 = pair * 2u;
    if (t0 >= T || row0 >= Q4_HIDDEN_SIZE) return;
    const Q4Affine dm{a.s0, a.b0, q4_packed(a.flags, Q4_DOWN)};
    const device float *scores = reinterpret_cast<const device float*>(a.p6), *shgate = reinterpret_cast<const device float*>(a.p8);
    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(a.w0);
    const bool has_pair = (t0 + 1u) < T;
    const uint g = lane >> 2u, ts = t0 * 8u + slot, mask = a.pair_masks[pair];
    const uint dst = (a.flags & Q4_INDEPENDENT_ROWS) ? (mask >> (8u + 3u * slot)) & 7u : slot;
    const bool own0 = a.inds[ts] < Q4_MOE_EXPERTS, own1 = has_pair && a.inds[ts + 8u] < Q4_MOE_EXPERTS;
    threadgroup float part[2][8][RPS + 1u];

    if (own0 && own1 && ((mask >> slot) & 1u)) {
        float4 xt0[4], xt1[4];
        const float sx0 = q4_q4_load16_swar(a.x + ulong(ts) * Q4_MOE_INTER + lane * 16u, xt0);
        const float sx1 = q4_q4_load16_swar(a.x + ulong(ts + 8u) * Q4_MOE_INTER + lane * 16u, xt1);
        const float sc0 = scores[ts], sc1 = scores[ts + 8u];
        const ulong base0 = ulong(a.inds[ts]) * Q4_HIDDEN_SIZE + row0;
        for (uint r = 0u; r < RPS; r += 4u) {
            uint2 w[4]; float2 sb[4]; float a0[4] = {}, b0[4] = {};
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { w[j] = Wd2[(base0+r+j)*32ul + lane]; sb[j] = dm.load((base0+r+j)*8ul + g); }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { q4_q4_dot16_x2_swar(w[j], xt0, sx0, xt1, sx1, sb[j], a0[j], b0[j]); a0[j] = simd_sum(a0[j]); b0[j] = simd_sum(b0[j]); }
            if (lane == 0u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { part[0][slot][r+j] = float(bfloat(a0[j]))*sc0; part[1][dst][r+j] = float(bfloat(b0[j]))*sc1; }
            }
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            if (i == 1u && !has_pair) break;
            threadgroup float* out = part[i][i == 0u ? slot : dst];
            const uint t = ts + i * 8u;
            if (i == 0u ? own0 : own1) {
                float4 xt[4]; const float sx = q4_q4_load16_swar(a.x + ulong(t) * Q4_MOE_INTER + lane * 16u, xt), sc = scores[t];
                const ulong base = ulong(a.inds[t]) * Q4_HIDDEN_SIZE + row0;
                for (uint r = 0u; r < RPS; r += 4u) {
                    uint2 w[4]; float2 sb[4];
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { w[j] = Wd2[(base+r+j)*32ul + lane]; sb[j] = dm.load((base+r+j)*8ul + g); }
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { const float d = simd_sum(q4_q4_dot16_swar(w[j], xt, sb[j], sx)); if (lane == 0u) out[r+j] = float(bfloat(d)) * sc; }
                }
            } else if (lane < RPS) { out[lane] = 0.0f; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot < (has_pair ? 2u : 1u) && lane < RPS) {
        const uint tok = t0 + slot;
        float tot = (part[slot][0][lane]+part[slot][1][lane]) + (part[slot][2][lane]+part[slot][3][lane])
                  + (part[slot][4][lane]+part[slot][5][lane]) + (part[slot][6][lane]+part[slot][7][lane]);
        const ulong yi = ulong(tok) * Q4_HIDDEN_SIZE + row0 + lane;
        if ((a.flags & ZN_FLAG_ADD_SHARED) != 0u) tot = ((a.flags & ZN_FLAG_SHARED_PREGATED) != 0u) ? (tot + float(a.p7[yi])) : fma(shgate[tok], float(a.p7[yi]), tot);
        a.out[yi] = bfloat(tot);
    }
}

// ============================================================================
// PART 3: Prefill MoE Kernels (T > 16, contract(off) for exact MLX parity)
// ============================================================================
#pragma clang fp contract(off)

kernel void qwen4_moe_prefill_router_bf16(
    constant ZnPrefillRouterArgs& a [[buffer(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint T = a.num_tokens, t_base = tgpig.y * 32u;
    if (t_base >= T || tgpig.x > 8u) return;
    if (tgpig.x == 8u) {
        const uint tok0 = t_base + sg * 8u;
        if (((a.flags & ZN_FLAG_SKIP_SHGATE) == 0u) && tok0 < T)
            zn_rtr_row_block<8u, true>(reinterpret_cast<const device ushort4*>(a.X), nullptr, a.W_shgate, a.W_shgate_s, a.W_shgate_b, a.logits, a.out_shgate, 0u, lane, tok0, min(8u, T - tok0), (a.flags & ZN_FLAG_SHGATE_Q8) != 0u);
        return;
    }
    constexpr uint BM = 32u, BK = 64u, HS = 72u, FS = 36u;
    const uint n_base = tgpig.x * 32u, tid = sg * 32u + lane, sg_m = sg >> 1u, sg_n = sg & 1u;
    const device uint4 *X8 = reinterpret_cast<const device uint4*>(a.X), *Wr8 = reinterpret_cast<const device uint4*>(a.W_router);
    threadgroup half smem_h[2u * BM * HS]; threadgroup half *As = smem_h, *Bs = smem_h + BM * HS;
    const uint seg = T <= 32u ? 128u : T <= 96u ? 256u : T <= 160u ? 512u : T <= 1024u ? 1024u : 2048u;
    simdgroup_float8x8 C[2][2], tot[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) tot[i][j] = C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint r0 = tid >> 3u, r1 = (tid + 128u) >> 3u, col8 = tid & 7u, col = col8 << 3u;
    const bool r0_ok = (t_base + r0) < T, r1_ok = (t_base + r1) < T;
    const device uint4 *xp0 = X8 + ulong(min(t_base+r0, T-1u))*256ul + col8, *xp1 = X8 + ulong(min(t_base+r1, T-1u))*256ul + col8;
    const device uint4 *wp0 = Wr8 + ulong(n_base+r0)*256ul + col8, *wp1 = Wr8 + ulong(n_base+r1)*256ul + col8;
    threadgroup half4 *ad0 = reinterpret_cast<threadgroup half4*>(As + r0*HS + col), *ad1 = reinterpret_cast<threadgroup half4*>(As + r1*HS + col);
    threadgroup half4 *bd0 = reinterpret_cast<threadgroup half4*>(Bs + r0*HS + col), *bd1 = reinterpret_cast<threadgroup half4*>(Bs + r1*HS + col);
    uint4 x0 = r0_ok ? xp0[0] : uint4(0u), x1 = r1_ok ? xp1[0] : uint4(0u), w0 = wp0[0], w1 = wp1[0];

    for (uint kb = 0u; kb < Q4_HIDDEN_SIZE; kb += BK) {
        ad0[0] = r0_ok ? q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(x0.xy))) : half4(0.0h); ad0[1] = r0_ok ? q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(x0.zw))) : half4(0.0h);
        ad1[0] = r1_ok ? q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(x1.xy))) : half4(0.0h); ad1[1] = r1_ok ? q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(x1.zw))) : half4(0.0h);
        bd0[0] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(w0.xy))); bd0[1] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(w0.zw)));
        bd1[0] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(w1.xy))); bd1[1] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(w1.zw)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nk = kb + BK;
        if (nk < Q4_HIDDEN_SIZE) { const uint k8 = nk >> 3u; if (r0_ok) x0 = xp0[k8]; if (r1_ok) x1 = xp1[k8]; w0 = wp0[k8]; w1 = wp1[k8]; }
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, As + (sg_m*16u+0u)*HS + kk, HS, ulong2(0,0), false); simdgroup_load(A1, As + (sg_m*16u+8u)*HS + kk, HS, ulong2(0,0), false);
            simdgroup_load(B0, Bs + (sg_n*16u+0u)*HS + kk, HS, ulong2(0,0), true);  simdgroup_load(B1, Bs + (sg_n*16u+8u)*HS + kk, HS, ulong2(0,0), true);
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]); simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]); simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
        }
        if ((nk & (seg - 1u)) == 0u) {
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) { tot[i][j].thread_elements() += C[i][j].thread_elements(); C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* stage = reinterpret_cast<threadgroup float*>(smem_h);
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) simdgroup_store(tot[i][j], stage + (sg_m*16u+i*8u)*FS + sg_n*16u+j*8u, FS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint idx = tid + p * 128u, row = idx >> 3u, c = (idx & 7u) << 2u;
        if (t_base + row < T) q4_st_bf16x4(a.logits + ulong(t_base + row) * Q4_MOE_EXPERTS + n_base + c, *reinterpret_cast<const threadgroup float4*>(stage + row * FS + c));
    }
}

kernel void qwen4_moe_prefill_group(
    constant ZnGroupArgs& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup struct { atomic_uint counts[Q4_MOE_EXPERTS], cursors[Q4_MOE_EXPERTS]; uint sg_tot[8], sg_off[8], st_tot[3][8], st_off[3][8], tbase[3]; } sm;
    const bool lpt = (a.active_experts != nullptr);
    atomic_store_explicit(&sm.counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_ts = a.num_tokens * Q4_MOE_TOPK;
    for (uint ts = tid; ts < total_ts; ts += 256u) { const uint e = a.inds[ts]; if (e < Q4_MOE_EXPERTS) atomic_fetch_add_explicit(&sm.counts[e], 1u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = atomic_load_explicit(&sm.counts[tid], memory_order_relaxed), intra = simd_prefix_exclusive_sum(c);
    uint is_t[3] = {0u,0u,0u}, t_ex[3] = {0u,0u,0u};
    if (lpt) {
        is_t[0] = uint(c >= 4u); is_t[1] = uint(c == 2u || c == 3u); is_t[2] = uint(c == 1u);
        #pragma unroll
        for (uint k = 0u; k < 3u; ++k) t_ex[k] = simd_prefix_exclusive_sum(is_t[k]);
    }
    if (lane == 31u) {
        sm.sg_tot[sg] = intra + c;
        if (lpt) {
            #pragma unroll
            for (uint k = 0u; k < 3u; ++k) sm.st_tot[k][sg] = t_ex[k] + is_t[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint st = (lane < 8u) ? sm.sg_tot[lane] : 0u, sp = simd_prefix_exclusive_sum(st);
        if (lane < 8u) sm.sg_off[lane] = sp;
        if (lane == 7u) a.exp_offsets[Q4_MOE_EXPERTS] = sp + st;
        if (lpt) {
            uint tot[3];
            #pragma unroll
            for (uint k = 0u; k < 3u; ++k) { const uint tt = (lane < 8u) ? sm.st_tot[k][lane] : 0u, tp = simd_prefix_exclusive_sum(tt); if (lane < 8u) sm.st_off[k][lane] = tp; tot[k] = tp + tt; }
            if (lane == 7u) {
                const uint na = tot[0] + tot[1] + tot[2];
                sm.tbase[0] = 0u; sm.tbase[1] = tot[0]; sm.tbase[2] = tot[0] + tot[1];
                a.indirect_args[0] = (na > 0u) ? 128u : 0u; a.indirect_args[1] = na; a.indirect_args[2] = 1u;
                a.indirect_args[3] = (na > 0u) ? 64u  : 0u; a.indirect_args[4] = na; a.indirect_args[5] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bo = sm.sg_off[sg] + intra;
    a.exp_offsets[tid] = bo; atomic_store_explicit(&sm.cursors[tid], bo, memory_order_relaxed);
    if (lpt) {
        #pragma unroll
        for (uint k = 0u; k < 3u; ++k) if (is_t[k] != 0u) a.active_experts[sm.tbase[k] + sm.st_off[k][sg] + t_ex[k]] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ts = tid; ts < total_ts; ts += 256u) { const uint e = a.inds[ts]; if (e < Q4_MOE_EXPERTS) a.sorted_ts[atomic_fetch_add_explicit(&sm.cursors[e], 1u, memory_order_relaxed)] = ts; }
}

union ZnGroupedSmem { struct { half Xs[32][72]; half Ws[128][72]; } hot; float stage[16][132]; };

template <bool IS_GU>
static inline void zn_grouped_store_stage(threadgroup float (*stage)[132], const device uint32_t* sorted_ts, device bfloat* out, uint pos, uint rb, uint cnt, uint roff, uint er, uint ec) {
    if (roff + er >= cnt) return;
    const uint ts_e = sorted_ts[pos + roff + er];
    if (IS_GU) {
        const uint ec4 = ec << 2u;
        const float4 gv = *reinterpret_cast<const threadgroup float4*>(&stage[er][ec4]), uv = *reinterpret_cast<const threadgroup float4*>(&stage[er][64u + ec4]);
        *reinterpret_cast<device bfloat4*>(out + ulong(ts_e) * Q4_MOE_INTER + rb + ec4) = bfloat4(zn_prefill_swiglu(gv.x, uv.x), zn_prefill_swiglu(gv.y, uv.y), zn_prefill_swiglu(gv.z, uv.z), zn_prefill_swiglu(gv.w, uv.w));
    } else {
        const uint ec8 = ec << 3u; const threadgroup float4* s4 = reinterpret_cast<const threadgroup float4*>(&stage[er][ec8]);
        q4_st_bf16x8(out + ulong(ts_e) * Q4_HIDDEN_SIZE + rb + ec8, s4[0], s4[1]);
    }
}

template <uint N_M8, uint K_STEPS, bool IS_GU>
static inline void zn_grouped_mma_tile(
    threadgroup ZnGroupedSmem& sm, const device bfloat* X_in, const device uint32_t* sorted_ts, const device uint4* w4_ptr, Q4Affine meta, ulong fg,
    device bfloat* out, uint pos, uint cnt, uint rb, uint sg, uint tid
) {
    constexpr uint K = K_STEPS * 64u, TM = (N_M8 <= 3u) ? N_M8 : 2u, TN = (N_M8 <= 3u) ? 2u : 4u;
    const uint xr = tid >> 3u, xc = (tid & 7u) << 3u, wr = tid >> 1u, wh = tid & 1u, er = tid >> 4u, ec = tid & 15u;
    const uint my_ts = (xr < cnt) ? sorted_ts[pos + xr] : 0u, sg_m = sg >> 2u, m0 = (N_M8 <= 3u) ? 0u : (sg_m * 16u), w_sg = (N_M8 <= 3u) ? (sg << 4u) : ((sg & 3u) << 5u);
    simdgroup_float8x8 acc[TM][TN];
    #pragma unroll
    for (uint tm = 0u; tm < TM; ++tm) {
        #pragma unroll
        for (uint tn = 0u; tn < TN; ++tn) acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const device uint4* xp = reinterpret_cast<const device uint4*>(X_in + ulong(IS_GU ? (my_ts >> 3u) : my_ts) * K + xc);
    threadgroup half4 *xd = reinterpret_cast<threadgroup half4*>(&sm.hot.Xs[xr][xc]), *wd = reinterpret_cast<threadgroup half4*>(&sm.hot.Ws[wr][wh << 5u]);
    uint4 x_cur = (xr < cnt) ? xp[0] : uint4(0u), w_cur = w4_ptr[0]; float2 sb = meta.load(fg);

    for (uint ks = 0u; ks < K_STEPS; ++ks) {
        if (xr < N_M8 * 8u) {
            xd[0] = (xr < cnt) ? q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(x_cur.xy))) : half4(0.0h);
            xd[1] = (xr < cnt) ? q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(x_cur.zw))) : half4(0.0h);
        }
        half4 q0, q1, q2, q3;
        q4_q4_unpack16_swar(w_cur.xy, q0, q1, q2, q3);
        wd[0] = q4_clamp_h4(fma(float4(q0), sb.x, sb.y)); wd[1] = q4_clamp_h4(fma(float4(q1), sb.x, sb.y));
        wd[2] = q4_clamp_h4(fma(float4(q2), sb.x, sb.y)); wd[3] = q4_clamp_h4(fma(float4(q3), sb.x, sb.y));
        q4_q4_unpack16_swar(w_cur.zw, q0, q1, q2, q3);
        wd[4] = q4_clamp_h4(fma(float4(q0), sb.x, sb.y)); wd[5] = q4_clamp_h4(fma(float4(q1), sb.x, sb.y));
        wd[6] = q4_clamp_h4(fma(float4(q2), sb.x, sb.y)); wd[7] = q4_clamp_h4(fma(float4(q3), sb.x, sb.y));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks + 1u < K_STEPS) { const uint nk = ks + 1u; if (xr < cnt) x_cur = xp[nk << 3u]; w_cur = w4_ptr[nk << 1u]; sb = meta.load(fg + nk); }
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 A[TM];
            #pragma unroll
            for (uint tm = 0u; tm < TM; ++tm) simdgroup_load(A[tm], &sm.hot.Xs[m0 + tm * 8u][kk], 72u, ulong2(0,0), false);
            #pragma unroll
            for (uint tn = 0u; tn < TN; ++tn) {
                simdgroup_half8x8 B; simdgroup_load(B, &sm.hot.Ws[w_sg + tn * 8u][kk], 72u, ulong2(0,0), true);
                #pragma unroll
                for (uint tm = 0u; tm < TM; ++tm) simdgroup_multiply_accumulate(acc[tm][tn], A[tm], B, acc[tm][tn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (N_M8 <= 3u || sg_m == 0u) {
        #pragma unroll
        for (uint r = 0u; r < ((N_M8 == 1u) ? 1u : 2u); ++r) {
            #pragma unroll
            for (uint tn = 0u; tn < TN; ++tn) simdgroup_store(acc[r][tn], &sm.stage[r*8u][w_sg+tn*8u], 132u, ulong2(0,0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    zn_grouped_store_stage<IS_GU>(sm.stage, sorted_ts, out, pos, rb, cnt, 0u, er, ec);
    if (N_M8 >= 3u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (N_M8 == 3u || sg_m == 1u) {
            const uint r0 = (N_M8 == 3u) ? 2u : 0u, nr = (N_M8 == 3u) ? 1u : 2u;
            #pragma unroll
            for (uint r = 0u; r < nr; ++r) {
                #pragma unroll
                for (uint tn = 0u; tn < TN; ++tn) simdgroup_store(acc[r0+r][tn], &sm.stage[r*8u][w_sg+tn*8u], 132u, ulong2(0,0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        zn_grouped_store_stage<IS_GU>(sm.stage, sorted_ts, out, pos, rb, cnt, 16u, er, ec);
    }
}

template <uint K_STEPS, bool IS_GU>
static inline void zn_grouped_mma_run(
    threadgroup ZnGroupedSmem& sm, const device bfloat* X, const device uint32_t* sts, const device uint4* w4, Q4Affine meta, ulong fg,
    device bfloat* out, uint start, uint end, uint rb, uint sg, uint tid
) {
    for (uint pos = start; pos < end; pos += 32u) {
        const uint cnt = min(32u, end - pos), nm = (cnt + 7u) >> 3u;
        if (nm == 1u)      zn_grouped_mma_tile<1u, K_STEPS, IS_GU>(sm, X, sts, w4, meta, fg, out, pos, cnt, rb, sg, tid);
        else if (nm == 2u) zn_grouped_mma_tile<2u, K_STEPS, IS_GU>(sm, X, sts, w4, meta, fg, out, pos, cnt, rb, sg, tid);
        else if (nm == 3u) zn_grouped_mma_tile<3u, K_STEPS, IS_GU>(sm, X, sts, w4, meta, fg, out, pos, cnt, rb, sg, tid);
        else               zn_grouped_mma_tile<4u, K_STEPS, IS_GU>(sm, X, sts, w4, meta, fg, out, pos, cnt, rb, sg, tid);
        if (pos + 32u < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_moe_prefill_grouped_q4(
    constant ZnGroupedArgs& a [[buffer(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint exp_id = tgpig.y;
    if (exp_id >= Q4_MOE_EXPERTS || a.num_tokens == 0u) return;
    const uint start = a.exp_offsets[exp_id], end = a.exp_offsets[exp_id + 1u];
    if (start >= end) return;
    threadgroup ZnGroupedSmem sm;
    const uint tid = sg * 32u + lane, wr = tid >> 1u, wh = tid & 1u;
    if (a.is_gu != 0u) {
        if (tgpig.x >= 8u) return;
        const uint rb = tgpig.x * 64u; const bool is_up = (wr >= 64u);
        const ulong w_row = ulong(exp_id) * Q4_MOE_INTER + rb + (wr & 63u);
        const device uint4* w4 = reinterpret_cast<const device uint4*>(is_up ? a.w1 : a.w0) + w_row * 64ul + wh;
        const Q4Affine meta = is_up ? Q4Affine{a.s1, a.b1, q4_packed(a.flags, Q4_UP)} : Q4Affine{a.s0, a.b0, q4_packed(a.flags, Q4_GATE)};
        zn_grouped_mma_run<32u, true>(sm, a.x, a.sorted_ts, w4, meta, w_row * 32ul, a.out, start, end, rb, sg, tid);
    } else {
        if (tgpig.x >= 16u) return;
        const uint rb = tgpig.x * 128u; const ulong w_row = ulong(exp_id) * Q4_HIDDEN_SIZE + rb + wr;
        zn_grouped_mma_run<8u, false>(sm, a.x, a.sorted_ts, reinterpret_cast<const device uint4*>(a.w0) + w_row * 16ul + wh, Q4Affine{a.s0, a.b0, q4_packed(a.flags, Q4_DOWN)}, w_row * 8ul, a.out, start, end, rb, sg, tid);
    }
}

template <uint CNT>
static inline void zn_prefill_down_qmv(const device bfloat* H, const device uint2* Wd2, Q4Affine dm, device bfloat* D, uint exp_id, uint rb, const thread uint* ts, uint nc, uint lane) {
    const uint g = lane >> 2u; ushort4 ht[CNT][4]; float sx[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) if (CNT <= 2u || c < nc) sx[c] = zn_load16_packed_u4(H + ulong(ts[c]) * Q4_MOE_INTER + lane * 16u, ht[c]);
    for (uint grp = 0u; grp < 16u; grp += 4u) {
        uint2 wv[4]; float2 sb[4]; float4 res[CNT];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) { const ulong ri = ulong(exp_id) * Q4_HIDDEN_SIZE + rb + grp + r; wv[r] = Wd2[ri * 32ul + lane]; sb[r] = dm.load(ri * 8ul + g); }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            half4 q[4]; q4_q4_unpack16_swar(wv[r], q[0], q[1], q[2], q[3]);
            const float4 f0 = float4(q[0]), f1 = float4(q[1]), f2 = float4(q[2]), f3 = float4(q[3]);
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) if (CNT <= 2u || c < nc) res[c][r] = simd_sum(fma(sb[r].x, zn_dot16_packed<true>(f0, f1, f2, f3, ht[c]), sb[r].y * sx[c]));
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint c = 0u; c < CNT; ++c) if (CNT <= 2u || c < nc) q4_st_bf16x4(D + ulong(ts[c]) * Q4_HIDDEN_SIZE + rb + grp, res[c]);
        }
    }
}

kernel void qwen4_moe_prefill_qmv_q4(
    constant ZnGroupedArgs& a [[buffer(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint exp_id = a.active_experts[tgpig.y], start = a.exp_offsets[exp_id], end = a.exp_offsets[exp_id + 1u], cnt = end - start;
    if (cnt == 0u) return;
    if (a.is_gu != 0u) {
        const uint row0 = tgpig.x * 4u + sg * 2u; if (row0 >= Q4_MOE_INTER) return;
        const Q4Affine gm{a.s0, a.b0, q4_packed(a.flags, Q4_GATE)}, um{a.s1, a.b1, q4_packed(a.flags, Q4_UP)};
        const device uint2 *Wg2 = reinterpret_cast<const device uint2*>(a.w0), *Wu2 = reinterpret_cast<const device uint2*>(a.w1);
        const ulong base_r0 = ulong(exp_id) * Q4_MOE_INTER + row0;
        if (cnt <= 2u) {
            const uint ts[2] = { a.sorted_ts[start], a.sorted_ts[min(start + 1u, end - 1u)] };
            if (cnt == 1u) zn_q4_gu_2rows<1u, true>(a.x, Wg2, Wu2, gm, um, a.out, base_r0, row0, ts, 1u, lane);
            else           zn_q4_gu_2rows<2u, true>(a.x, Wg2, Wu2, gm, um, a.out, base_r0, row0, ts, 2u, lane);
            return;
        }
        for (uint first = start; first < end; first += 4u) {
            const uint nc = min(4u, end - first); uint ts[4];
            for (uint c = 0u; c < nc; ++c) ts[c] = a.sorted_ts[first + c];
            zn_q4_gu_2rows<4u, true>(a.x, Wg2, Wu2, gm, um, a.out, base_r0, row0, ts, nc, lane);
        }
    } else {
        const uint rb = tgpig.x * 32u + sg * 16u; if (rb >= Q4_HIDDEN_SIZE) return;
        const Q4Affine dm{a.s0, a.b0, q4_packed(a.flags, Q4_DOWN)};
        const device uint2* Wd2 = reinterpret_cast<const device uint2*>(a.w0);
        if (cnt <= 2u) {
            const uint ts[2] = { a.sorted_ts[start], a.sorted_ts[min(start + 1u, end - 1u)] };
            if (cnt == 1u) zn_prefill_down_qmv<1u>(a.x, Wd2, dm, a.out, exp_id, rb, ts, 1u, lane);
            else           zn_prefill_down_qmv<2u>(a.x, Wd2, dm, a.out, exp_id, rb, ts, 2u, lane);
            return;
        }
        for (uint first = start; first < end; first += 4u) {
            const uint nc = min(4u, end - first); uint ts[4];
            for (uint c = 0u; c < nc; ++c) ts[c] = a.sorted_ts[first + c];
            zn_prefill_down_qmv<4u>(a.x, Wd2, dm, a.out, exp_id, rb, ts, nc, lane);
        }
    }
}

kernel void qwen4_moe_aux(constant ZnAuxArgs& a [[buffer(0)]], uint3 tgpig [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (a.mode == 0u) {
        const uint tok = tgpig.x; if (tok >= a.num_tokens) return;
        uint sel_i[8]; float sel_p[8]; q4_exact_topk8(a.src0 + ulong(tok) * Q4_MOE_EXPERTS, tid, sel_i, sel_p);
        if (tid == 0u) {
            bfloat denom = bfloat(1.0f);
            if ((a.flags & ZN_FLAG_NORM_TOPK) != 0u) {
                denom = bfloat(0.0f);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) denom = bfloat(float(denom) + sel_p[7u - j]);
            }
            device uint32_t* oi = reinterpret_cast<device uint32_t*>(a.buf1); device float* os = reinterpret_cast<device float*>(a.buf2);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) zn_emit_local(oi, os, tok * 8u + j, sel_i[7u - j], float(bfloat(sel_p[7u - j] / float(denom))), q4_expert_range(a.flags));
        }
        return;
    }
    const uint tok = tgpig.y, col8 = tgpig.x * 128u + tid;
    if (tok >= a.num_tokens || col8 >= 256u) return;
    const ulong col_off = ulong(col8) * 8ul, y_off = ulong(tok) * Q4_HIDDEN_SIZE + col_off;
    if (a.mode == 1u) {
        float4 yr0, yr1, sy0, sy1; q4_ld_bf16x8(a.src0 + y_off, yr0, yr1); q4_ld_bf16x8(reinterpret_cast<const device bfloat*>(a.buf1) + y_off, sy0, sy1);
        device bfloat* yo = reinterpret_cast<device bfloat*>(a.buf3);
        if ((a.flags & ZN_FLAG_SHARED_PREGATED) != 0u) q4_st_bf16x8(yo + y_off, yr0 + sy0, yr1 + sy1);
        else { const float g = reinterpret_cast<const device float*>(a.buf2)[tok]; q4_st_bf16x8(yo + y_off, fma(g, sy0, yr0), fma(g, sy1, yr1)); }
        return;
    }
    const device float* scores = reinterpret_cast<const device float*>(a.buf1);
    const ulong base_ts = ulong(tok) * 8ul;
    bfloat4 r0 = bfloat4(float4(0.0f)), r1 = bfloat4(float4(0.0f));
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        float4 y0, y1; const float sc = scores[tok * 8u + j];
        q4_load_part(a.src0 + (base_ts + j) * Q4_HIDDEN_SIZE + col_off, sc, y0, y1);
        r0 = bfloat4(float4(r0) + float4(bfloat4(y0 * sc))); r1 = bfloat4(float4(r1) + float4(bfloat4(y1 * sc)));
    }
    float4 t0 = float4(r0), t1 = float4(r1);
    if ((a.flags & ZN_FLAG_ADD_SHARED) != 0u) {
        float4 sy0, sy1; q4_ld_bf16x8(reinterpret_cast<const device bfloat*>(a.buf2) + y_off, sy0, sy1);
        if ((a.flags & ZN_FLAG_SHARED_PREGATED) != 0u) { t0 += sy0; t1 += sy1; }
        else { const float g = reinterpret_cast<const device float*>(a.buf3)[tok]; t0 += float4(bfloat4(g * sy0)); t1 += float4(bfloat4(g * sy1)); }
    }
    q4_st_bf16x8(a.dst + y_off, t0, t1);
}
