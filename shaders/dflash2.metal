// ============================================================================
// DFlash 2 (RadixArk/Qwen4-35B-A3B-Dflash2) — Apple7 Metal 4 Kernels
// Pure Metal 4 SIMD + half8x8->float8x8 MMA (FP32 acc, zero NAX, zero *64 overflow):
//   1. Fused grouped conv + residual + RMSNorm + SwiGLU fallback
//   2. Per-head 128-dim RMSNorm + NeoX RoPE + SWA-2048 ctx KV ring writes
//   3. Apple7 MMA FlashAttention split-K SWA-2048 BF16 SDPA
//   4. Direct-Reg BK=128 BN=64 Q6/MSB-4 Top-16 & Shared-Head MTP Z-Union
//   5. PACKED_V2 Backbone & Mega-Fusions (`M <= 16`, 128-bit uint4, FP32 acc)
// ============================================================================

struct alignas(16) Df2ConvParams       { uint32_t batch, block_size, hidden_size, group_size, side, add_residual, skip_first; float rms_eps; };
struct alignas(16) Df2QkRopeParams     { uint32_t n_rows, n_heads, head_dim, ring_cap, is_ctx_write, _p0, _p1, _p2; float rms_eps, rope_theta; uint32_t _p3, _p4; };
struct alignas(16) Df2GatherTapsParams { uint32_t total_rows, tap_cols, _p0, _p1, src_rows[16]; };
struct alignas(16) Df2CtxBatch5lParams { uint32_t total_keep, n_heads, head_dim, ring_cap, lane_mask, active_mask, _p1, _p2; float rms_eps, rope_theta; uint32_t _p3, _p4; };
struct alignas(16) Df2BlkSdpaParams    { uint32_t batch, block_size, hq, hkv, head_dim, ring_cap, window_size, n_splits; float scale; uint32_t past_lens[4], valid_starts[4], _p0, _p1, _p2; };
struct alignas(16) Df2Top16Params      { uint32_t M, N, K, w_stride, g_stride, num_blocks, subset_prefix, subset_tail_start, band_start, band_end, _p0, _p1; };
struct alignas(16) Df2MtpUnionParams   { uint32_t M, N, K, w_stride, g_stride, num_blocks, n_dyn, extra_stride, extra_off, n_extra, subset_prefix, subset_tail_start, band_start, band_end, _p0, _p1; };
struct alignas(16) Df2PackV2Params     { uint32_t N, K, src_w_stride, src_g_stride, dst_stride, dst_row_off, mode, perm_kproj; };
struct alignas(16) Df2V2GemmParams     { uint32_t M, N, K, stride_u32, split_k, g_shift, out_mode, _pad; };
struct alignas(16) Df2KprojConvParams  { uint32_t M, batch, block_size, hidden_size, stride_u32, g_shift, _p0, _p1; };
struct alignas(16) Df2QkvRopeParams    { uint32_t M, K, stride_u32, g_shift, hq, hkv; float rms_eps, rope_theta; };
struct alignas(16) Df2SplitkNormParams { uint32_t M, hidden_size, split_k; float rms_eps; };

static_assert(sizeof(Df2ConvParams) == 32u && sizeof(Df2QkRopeParams) == 48u && sizeof(Df2GatherTapsParams) == 80u, "DF2 param sizes A");
static_assert(sizeof(Df2CtxBatch5lParams) == 48u && sizeof(Df2BlkSdpaParams) == 80u && sizeof(Df2Top16Params) == 48u, "DF2 param sizes B");
static_assert(sizeof(Df2MtpUnionParams) == 64u && sizeof(Df2PackV2Params) == 32u && sizeof(Df2V2GemmParams) == 32u, "DF2 param sizes C");
static_assert(sizeof(Df2KprojConvParams) == 32u && sizeof(Df2QkvRopeParams) == 32u && sizeof(Df2SplitkNormParams) == 16u, "DF2 param sizes D");

static inline bool df2_not_nan(float v) { return (as_type<uint>(v) & 0x7FFFFFFFu) <= 0x7F800000u; }
static inline bool df2_is_finite(float v) { return (as_type<uint>(v) & 0x7FFFFFFFu) < 0x7F800000u; }
static inline uint df2_lane_sm(uint lane) { return ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u); }
static inline uint df2_lane_sib(uint lane) { return ((lane & 8u) >> 2u) | (lane & 1u); }
static inline uint df2_xco(uint xc) { return (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u); }
static inline uint df2_active_vocab_n(
    uint N, uint prefix, uint tail_start, uint band_start, uint band_end,
    thread bool& use_subset, thread uint& band_len
) {
    use_subset = (prefix > 0u) && (tail_start > prefix) && (tail_start < N);
    band_len = (use_subset && band_end > band_start && band_start >= prefix && band_end <= tail_start)
        ? (band_end - band_start) : 0u;
    return use_subset ? (prefix + band_len + (N - tail_start)) : N;
}
static inline uint df2_subset_gid(
    uint vcol, bool use_subset, uint prefix, uint tail_start, uint band_start, uint band_len
) {
    if (!use_subset || vcol < prefix) return vcol;
    const uint rel = vcol - prefix;
    return (rel < band_len) ? (band_start + rel) : (tail_start + (rel - band_len));
}

// Zero-shuffle half2 SWAR unpack of Q4 nibbles: lo = (0,4), hi = (1,5) (call on w >> 8u for (2,6),(3,7)).
static inline half2 df2_q4_lo2_h2(uint w) { return as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - 1024.0h; }
static inline half2 df2_q4_hi2_h2(uint w) { return fma(as_type<half2>((w & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h); }
static inline void df2_q4_unpack8_h2(uint w, thread half2& p04, thread half2& p15, thread half2& p26, thread half2& p37) {
    p04 = df2_q4_lo2_h2(w); p15 = df2_q4_hi2_h2(w);
    p26 = df2_q4_lo2_h2(w >> 8u); p37 = df2_q4_hi2_h2(w >> 8u);
}
static inline void df2_q4_unpack8_noshuf(uint w, thread half4& q0, thread half4& q1) {
    half2 p04, p15, p26, p37;
    df2_q4_unpack8_h2(w, p04, p15, p26, p37);
    q0 = half4(p04, p15); q1 = half4(p26, p37);
}

static inline __attribute__((always_inline)) void df2_xs_store_q4(threadgroup half2* xd, uint off, uint4 raw) {
    float4 f0, f1;
    q4_uint4_to_f32x2(raw, f0, f1);
    const half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
    xd[off +  0u] = half2(h0.x, h1.x); xd[off +  4u] = half2(h0.y, h1.y);
    xd[off +  8u] = half2(h0.z, h1.z); xd[off + 12u] = half2(h0.w, h1.w);
}

static inline __attribute__((always_inline)) void df2_xs_load_m8_2sg(
    const device uint4* x_s0, uint dx4, uint k4, uint xm0, uint xm1, threadgroup half2* xd0
) {
    df2_xs_store_q4(xd0,   0u, x_s0[k4]       & xm0);
    df2_xs_store_q4(xd0, 272u, x_s0[dx4 + k4] & xm1);
}

static inline __attribute__((always_inline)) void df2_xs_load_m16_2sg(
    const device uint4* x_base, uint k_str4, uint k4, uint xr0, uint M, threadgroup half2* xd0
) {
    #pragma clang loop unroll(full)
    for (uint rm = 0u; rm < 4u; ++rm) {
        const uint xr = xr0 + rm * 4u;
        df2_xs_store_q4(xd0, rm * 272u, x_base[min(xr, M - 1u) * k_str4 + k4] & ((xr < M) ? 0xFFFFFFFFu : 0u));
    }
}

static inline __attribute__((always_inline)) void df2_mma_xf_h2(
    thread simdgroup_float8x8& acc, half2 h, thread const simdgroup_half8x8& xf
) {
    simdgroup_half8x8 wf;
    wf.thread_elements()[0] = h.x; wf.thread_elements()[1] = h.y;
    simdgroup_multiply_accumulate(acc, wf, xf, acc);
}

static inline __attribute__((always_inline)) void df2_v2_store_4acc(
    threadgroup float* st, uint sg,
    thread const simdgroup_float8x8& a0, thread const simdgroup_float8x8& a1,
    thread const simdgroup_float8x8& a2, thread const simdgroup_float8x8& a3
) {
    simdgroup_store(a0, st + sg * 256u +   0u, 8u, ulong2(0, 0), false);
    simdgroup_store(a1, st + sg * 256u +  64u, 8u, ulong2(0, 0), false);
    simdgroup_store(a2, st + sg * 256u + 128u, 8u, ulong2(0, 0), false);
    simdgroup_store(a3, st + sg * 256u + 192u, 8u, ulong2(0, 0), false);
}

// Zero-overhead 4-accumulator PACKED_V2 BK=128 MMA loop (TN=4, BM=8, 64-bit uint2 loads).
static inline __attribute__((always_inline)) void df2_v2_mma_bk128_tn4(
    const device uint2* w_row0, uint s1, uint s2, uint s3, uint kw0,
    half2 sb0, half2 sb1, half2 sb2, half2 sb3, const threadgroup half* xs,
    thread simdgroup_float8x8& acc0, thread simdgroup_float8x8& acc1,
    thread simdgroup_float8x8& acc2, thread simdgroup_float8x8& acc3
) {
    #pragma clang loop unroll(full)
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        const uint2 c0 = w_row0[kw0 + half_i], c1 = w_row0[s1 + kw0 + half_i];
        const uint2 c2 = w_row0[s2 + kw0 + half_i], c3 = w_row0[s3 + kw0 + half_i];
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 2u; ++wi) {
            const uint w0 = c0[wi], w1 = c1[wi], w2 = c2[wi], w3 = c3[wi];
            const threadgroup half* xb = xs + (half_i * 2u + wi) * 32u;
            half2 q0[4], q1[4], q2[4], q3[4];
            df2_q4_unpack8_h2(w0, q0[0], q0[1], q0[2], q0[3]);
            df2_q4_unpack8_h2(w1, q1[0], q1[1], q1[2], q1[3]);
            df2_q4_unpack8_h2(w2, q2[0], q2[1], q2[2], q2[3]);
            df2_q4_unpack8_h2(w3, q3[0], q3[1], q3[2], q3[3]);
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                simdgroup_half8x8 xf;
                simdgroup_load(xf, xb + s * 8u, 136u, ulong2(0, 0), true);
                df2_mma_xf_h2(acc0, fma(q0[s], sb0.xx, sb0.yy), xf);
                df2_mma_xf_h2(acc1, fma(q1[s], sb1.xx, sb1.yy), xf);
                df2_mma_xf_h2(acc2, fma(q2[s], sb2.xx, sb2.yy), xf);
                df2_mma_xf_h2(acc3, fma(q3[s], sb3.xx, sb3.yy), xf);
            }
        }
    }
}

// Zero-overhead 2x2-accumulator PACKED_V2 BK=128 MMA loop (TN=2, BM=16, 64-bit uint2 loads).
static inline __attribute__((always_inline)) void df2_v2_mma_bk128_tn2_m16(
    const device uint2* w_row0, uint s1, uint kw0, half2 sb0, half2 sb1, const threadgroup half* xs,
    thread simdgroup_float8x8& acc0_r0, thread simdgroup_float8x8& acc1_r0,
    thread simdgroup_float8x8& acc0_r1, thread simdgroup_float8x8& acc1_r1
) {
    #pragma clang loop unroll(full)
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        const uint2 c0 = w_row0[kw0 + half_i], c1 = w_row0[s1 + kw0 + half_i];
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 2u; ++wi) {
            const threadgroup half* xb = xs + (half_i * 2u + wi) * 32u;
            half2 q0[4], q1[4];
            df2_q4_unpack8_h2(c0[wi], q0[0], q0[1], q0[2], q0[3]);
            df2_q4_unpack8_h2(c1[wi], q1[0], q1[1], q1[2], q1[3]);
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                simdgroup_half8x8 xf0, xf1;
                simdgroup_load(xf0, xb + s * 8u, 136u, ulong2(0, 0), true);
                simdgroup_load(xf1, xb + 8u * 136u + s * 8u, 136u, ulong2(0, 0), true);
                const half2 h0 = fma(q0[s], sb0.xx, sb0.yy), h1 = fma(q1[s], sb1.xx, sb1.yy);
                df2_mma_xf_h2(acc0_r0, h0, xf0); df2_mma_xf_h2(acc1_r0, h1, xf0);
                df2_mma_xf_h2(acc0_r1, h0, xf1); df2_mma_xf_h2(acc1_r1, h1, xf1);
            }
        }
    }
}

template <uint BM, uint NSG>
static inline __attribute__((always_inline)) void df2_v2_kloop(
    const device bfloat* x, const device uint2* w_row0, uint s1, uint s2, uint s3,
    uint M, uint K, uint k_beg, uint k_end, uint k0, bool swizzle_k, uint g_shift,
    threadgroup half* xs, uint sg, uint lane,
    thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1,
    thread simdgroup_float8x8& a2, thread simdgroup_float8x8& a3
) {
    constexpr uint BK = 128u, BK_PAD = 136u;
    const uint sib = df2_lane_sib(lane), tid = sg * 32u + lane, xr0 = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint xm0 = (xr0 < M) ? 0xFFFFFFFFu : 0u, xm1 = ((xr0 + 4u) < M) ? 0xFFFFFFFFu : 0u;
    const uint r0_c = min(xr0, M - 1u), r1_c = min(xr0 + 4u, M - 1u), k_str4 = K >> 3u, w_u2_len = K >> 4u;
    const device uint4* x_s0 = reinterpret_cast<const device uint4*>(x + ulong(r0_c) * ulong(K) + xc);
    const device uint4* x_base = reinterpret_cast<const device uint4*>(x + xc);
    const uint dx4 = (r1_c - r0_c) * k_str4;
    threadgroup half2* xd0 = reinterpret_cast<threadgroup half2*>(xs + xr0 * BK_PAD + df2_xco(xc));

    a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    a2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); a3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ki = k_beg; ki < k_end; ki += BK) {
        const uint k = swizzle_k ? ((ki + k0) & 2047u) : ki;
        if (NSG == 4u)      df2_xs_store_q4(xd0, 0u, x_s0[k >> 3u] & xm0);
        else if (BM == 8u)  df2_xs_load_m8_2sg(x_s0, dx4, k >> 3u, xm0, xm1, xd0);
        else                df2_xs_load_m16_2sg(x_base, k_str4, k >> 3u, xr0, M, xd0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kg = (g_shift == 5u) ? ((k >> 5u) + sib) : ((k >> 6u) + (sib >> 1u)), kw0 = ((k >> 5u) + sib) * 2u;
        const half2 sb0 = reinterpret_cast<const device half2*>(w_row0 + w_u2_len)[kg];
        const half2 sb1 = reinterpret_cast<const device half2*>(w_row0 + s1 + w_u2_len)[kg];
        if (BM == 8u) {
            const half2 sb2 = reinterpret_cast<const device half2*>(w_row0 + s2 + w_u2_len)[kg];
            const half2 sb3 = reinterpret_cast<const device half2*>(w_row0 + s3 + w_u2_len)[kg];
            df2_v2_mma_bk128_tn4(w_row0, s1, s2, s3, kw0, sb0, sb1, sb2, sb3, xs, a0, a1, a2, a3);
        } else {
            df2_v2_mma_bk128_tn2_m16(w_row0, s1, kw0, sb0, sb1, xs, a0, a1, a2, a3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint TM>
static inline __attribute__((always_inline)) void df2_mma_tm_h2(
    half2 w_h2, const threadgroup half* xp, uint x_ld,
    thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1
) {
    simdgroup_half8x8 xf0;
    simdgroup_load(xf0, xp, x_ld, ulong2(0, 0), true);
    df2_mma_xf_h2(a0, w_h2, xf0);
    if (TM > 1u) {
        simdgroup_half8x8 xf1;
        simdgroup_load(xf1, xp + 8u * x_ld, x_ld, ulong2(0, 0), true);
        df2_mma_xf_h2(a1, w_h2, xf1);
    }
}

// ============================================================================
// 1. Fused Grouped Conv + Residual + 1-Centered RMSNorm & Split-K Reducers
//    Grid = (1, L, B), TG = (256, 1, 1) (8 SGs, 8 channels/thread, 32 B SRAM).
// ============================================================================

static inline void df2_rmsnorm_256(
    float4 val_lo, float4 val_hi, const device bfloat* norm_w, device bfloat* dst,
    threadgroup float* partials, uint c0, uint hidden_size, float rms_eps, uint sg, uint lane, bool in_c
) {
    const float ss_sg = simd_sum(in_c ? (dot(val_lo, val_lo) + dot(val_hi, val_hi)) : 0.0f);
    if (lane == 0u) partials[sg] = ss_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum((lane < 8u) ? partials[lane] : 0.0f);
        if (lane == 0u) partials[0] = rsqrt(tot / float(hidden_size) + rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!in_c) return;
    const float inv = partials[0];
    float4 nw_lo, nw_hi;
    q4_ld_bf16x8(norm_w + c0, nw_lo, nw_hi);
    q4_st_bf16x8(dst + c0, (val_lo * inv) * nw_lo, (val_hi * inv) * nw_hi);
}

static inline void df2_sum_splitk_f32x8(
    const device float* part, ulong sk_str, ulong off, uint split_k,
    thread float4& lo, thread float4& hi
) {
    lo = float4(0.0f); hi = float4(0.0f);
    for (uint sk = 0u; sk < split_k; ++sk) {
        const device float4* p4 = reinterpret_cast<const device float4*>(part + ulong(sk) * sk_str + off);
        lo += p4[0]; hi += p4[1];
    }
    lo = q4_round_bf16x4(lo); hi = q4_round_bf16x4(hi);
}

template <bool SPLIT_K>
static inline void df2_conv_res_norm_impl(
    const device bfloat* branch_bf, const device float* part_f32, const device bfloat* dyn,
    const device bfloat* base, device bfloat* res_io, const device bfloat* norm_w,
    device bfloat* norm_out, constant Df2ConvParams& p, threadgroup float* partials, uint3 gid, uint tid, uint sg, uint lane
) {
    const uint pos = gid.y, b = gid.z, c0 = tid * 8u;
    if (b >= p.batch || pos >= p.block_size) return;
    const bool in_c = (c0 < p.hidden_size);
    const ulong row = ulong(b) * ulong(p.block_size) + ulong(pos);
    float4 val_lo = float4(0.0f), val_hi = float4(0.0f);

    if (in_c) {
        const uint n_groups = p.hidden_size / p.group_size, g = c0 / p.group_size;
        const ulong d_base = row * ulong(4u * n_groups) + ulong(p.side * 2u * n_groups);
        const float d0 = float(dyn[d_base + g]), d1 = float(dyn[d_base + n_groups + g]);
        const ulong b0_off = ulong(p.side * 2u) * ulong(p.hidden_size) + c0, b1_off = b0_off + ulong(p.hidden_size);
        float4 b0_lo, b0_hi, xc_lo, xc_hi;
        q4_ld_bf16x8(base + b0_off, b0_lo, b0_hi);
        const uint split_k = SPLIT_K ? max(p.add_residual, 1u) : 1u;
        const ulong sk_str = ulong(p.batch * p.block_size) * ulong(p.hidden_size), x_off = row * ulong(p.hidden_size) + c0;
        if (SPLIT_K) df2_sum_splitk_f32x8(part_f32, sk_str, x_off, split_k, xc_lo, xc_hi);
        else         q4_ld_bf16x8(branch_bf + x_off, xc_lo, xc_hi);

        float4 y_lo = (b0_lo + d0) * xc_lo, y_hi = (b0_hi + d0) * xc_hi;
        if (pos > 0u) {
            float4 b1_lo, b1_hi, xp_lo, xp_hi;
            q4_ld_bf16x8(base + b1_off, b1_lo, b1_hi);
            const ulong xp_off = (row - 1ul) * ulong(p.hidden_size) + c0;
            if (SPLIT_K) df2_sum_splitk_f32x8(part_f32, sk_str, xp_off, split_k, xp_lo, xp_hi);
            else         q4_ld_bf16x8(branch_bf + xp_off, xp_lo, xp_hi);
            y_lo = fma(b1_lo + d1, xp_lo, y_lo); y_hi = fma(b1_hi + d1, xp_hi, y_hi);
        }
        if (!SPLIT_K && p.add_residual == 0u) { q4_st_bf16x8(norm_out + x_off, y_lo, y_hi); return; }
        float4 r_lo, r_hi;
        q4_ld_bf16x8(res_io + x_off, r_lo, r_hi);
        val_lo = q4_round_bf16x4(q4_round_bf16x4(y_lo) + r_lo);
        val_hi = q4_round_bf16x4(q4_round_bf16x4(y_hi) + r_hi);
        q4_st_bf16x8(res_io + x_off, val_lo, val_hi);
    }
    if ((!SPLIT_K && p.add_residual == 0u) || (p.skip_first != 0u && pos == 0u)) return;
    const ulong dst_row = (p.skip_first != 0u) ? (ulong(b) * ulong(p.block_size - 1u) + ulong(pos - 1u)) : row;
    df2_rmsnorm_256(val_lo, val_hi, norm_w, norm_out + dst_row * ulong(p.hidden_size), partials, c0, p.hidden_size, p.rms_eps, sg, lane, in_c);
}

kernel void dflash_conv_res_norm(
    const device bfloat* branch [[buffer(0)]], const device bfloat* dyn [[buffer(1)]],
    const device bfloat* base   [[buffer(2)]], device bfloat* res_io    [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]], device bfloat* norm_out  [[buffer(5)]],
    constant Df2ConvParams& p   [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { threadgroup float partials[8]; df2_conv_res_norm_impl<false>(branch, nullptr, dyn, base, res_io, norm_w, norm_out, p, partials, gid, tid, sg, lane); }

kernel void dflash_splitk_conv_res_norm(
    const device float*  part   [[buffer(0)]], const device bfloat* dyn [[buffer(1)]],
    const device bfloat* base   [[buffer(2)]], device bfloat* res_io    [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]], device bfloat* norm_out  [[buffer(5)]],
    constant Df2ConvParams& p   [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { threadgroup float partials[8]; df2_conv_res_norm_impl<true>(nullptr, part, dyn, base, res_io, norm_w, norm_out, p, partials, gid, tid, sg, lane); }

kernel void dflash_splitk_rmsnorm(
    const device float* part [[buffer(0)]], const device bfloat* norm_w [[buffer(1)]],
    device bfloat* norm_out  [[buffer(2)]], constant Df2SplitkNormParams& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partials[8];
    const uint row = gid.y, c0 = tid * 8u;
    if (row >= p.M) return;
    const bool in_c = (c0 < p.hidden_size);
    float4 v_lo = float4(0.0f), v_hi = float4(0.0f);
    if (in_c) df2_sum_splitk_f32x8(part, ulong(p.M) * ulong(p.hidden_size), ulong(row) * ulong(p.hidden_size) + c0, max(p.split_k, 1u), v_lo, v_hi);
    df2_rmsnorm_256(v_lo, v_hi, norm_w, norm_out + ulong(row) * ulong(p.hidden_size), partials, c0, p.hidden_size, p.rms_eps, sg, lane, in_c);
}

// Elementwise BF16 SwiGLU (`out[i] = silu(gate[i]) * up[i]`) for rare fail-closed non-V2 fallback.
kernel void dflash2_swiglu_bf16(
    const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
    device bfloat* out        [[buffer(2)]], constant uint4& p       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.x) out[gid] = q4_bf16_swiglu(float(gate[gid]), float(up[gid]));
}

// ============================================================================
// 2. Per-Head 1-Centered 128-Dim RMSNorm + Full NeoX Half-Split RoPE
//    + 1-Dispatch Batched Ragged Tap Gather (`dflash2_gather_taps_batch`)
//    + 1-Dispatch 5-Layer Multi-Lane Ctx KV (`dflash2_qk_norm_rope_ctx_batch_5l`)
// ============================================================================

static inline void df2_head_norm_rope_64(
    float x0, float x1, const device bfloat* nw, threadgroup float* tg_sq, uint head_dim, float rms_eps, float rope_theta,
    int pos, uint tid, uint sg, uint lane, thread bfloat& rx0, thread bfloat& rx1
) {
    const uint half_d = head_dim >> 1u;
    const float s_sg = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) tg_sq[sg] = s_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((tg_sq[0] + tg_sq[1]) / float(head_dim) + rms_eps);
    const float nx0 = float(bfloat(x0 * inv * float(nw[tid])));
    const float nx1 = float(bfloat(x1 * inv * float(nw[tid + half_d])));
    const float ang = ((pos > 0) ? float(pos) : 0.0f) / precise::pow(rope_theta, float(2u * tid) / float(head_dim));
    const float c = precise::cos(ang), s = precise::sin(ang);
    rx0 = bfloat(nx0 * c - nx1 * s);
    rx1 = bfloat(nx1 * c + nx0 * s);
}

kernel void dflash2_qk_norm_rope_ctx_bf16(
    const device bfloat* qk_in [[buffer(0)]], const device bfloat* norm_w [[buffer(1)]],
    const device int* pos_ids  [[buffer(2)]], device bfloat* out_or_k_ring [[buffer(3)]],
    device bfloat* v_in        [[buffer(4)]], device bfloat* v_ring        [[buffer(5)]],
    constant Df2QkRopeParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = gid.y, half_d = p.head_dim >> 1u;
    const bool is_fused_k = (p.is_ctx_write == 0u) && (p._p0 != 0u) && (gid.x >= p.n_heads);
    const uint h = is_fused_k ? (gid.x - p.n_heads) : gid.x;
    const uint nh = is_fused_k ? p._p0 : p.n_heads;
    if (h >= nh || row >= p.n_rows || tid >= half_d) return;

    const device bfloat* qk_src = is_fused_k ? v_in : qk_in;
    const device bfloat* nw_src = is_fused_k ? v_ring : norm_w;
    const ulong base_off = (ulong(row) * ulong(nh) + ulong(h)) * ulong(p.head_dim);
    const int pos = pos_ids[row];
    threadgroup float tg_sq[2];
    bfloat rx0, rx1;
    df2_head_norm_rope_64(float(qk_src[base_off + tid]), float(qk_src[base_off + tid + half_d]),
                          nw_src, tg_sq, p.head_dim, p.rms_eps, p.rope_theta, pos, tid, sg, lane, rx0, rx1);

    if (p.is_ctx_write != 0u) {
        if (pos < 0) return;
        const ulong r_off = (ulong(h) * ulong(p.ring_cap) + ulong(uint(pos) & (p.ring_cap - 1u))) * ulong(p.head_dim);
        out_or_k_ring[r_off + tid] = rx0; out_or_k_ring[r_off + tid + half_d] = rx1;
        v_ring[r_off + tid] = v_in[base_off + tid]; v_ring[r_off + tid + half_d] = v_in[base_off + tid + half_d];
    } else {
        device bfloat* dst = is_fused_k ? v_in : out_or_k_ring;
        dst[base_off + tid] = rx0; dst[base_off + tid + half_d] = rx1;
    }
}

kernel void dflash2_gather_taps_batch(
    const device uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
    constant Df2GatherTapsParams& p [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = gid.y;
    if (row >= p.total_rows || row >= 16u) return;
    const uint n_u4 = p.tap_cols >> 3u;
    const ulong s_base = ulong(p.src_rows[row]) * ulong(n_u4);
    const ulong d_base = ulong(row) * ulong(n_u4);
    for (uint i = tid; i < n_u4; i += 256u) dst[d_base + i] = src[s_base + i];
}

template <typename T>
static inline T df2_pick5(uint i, T p0, T p1, T p2, T p3, T p4) {
    return (i == 0u) ? p0 : ((i == 1u) ? p1 : ((i == 2u) ? p2 : ((i == 3u) ? p3 : p4)));
}

// 1-dispatch 5-layer multi-lane (up to 2 lanes/dispatch) K-norm + RoPE + SWA-2048 ctx KV ring write.
kernel void dflash2_qk_norm_rope_ctx_batch_5l(
    const device bfloat* k_all [[buffer(0)]], const device bfloat* v_all [[buffer(1)]], const device int* pos_ids [[buffer(2)]],
    const device bfloat* kn0 [[buffer(3)]],  const device bfloat* kn1 [[buffer(4)]],  const device bfloat* kn2 [[buffer(5)]],
    const device bfloat* kn3 [[buffer(6)]],  const device bfloat* kn4 [[buffer(7)]],
    device bfloat* l0_k0 [[buffer(8)]],  device bfloat* l0_k1 [[buffer(9)]],  device bfloat* l0_k2 [[buffer(10)]],
    device bfloat* l0_k3 [[buffer(11)]], device bfloat* l0_k4 [[buffer(12)]],
    device bfloat* l0_v0 [[buffer(13)]], device bfloat* l0_v1 [[buffer(14)]], device bfloat* l0_v2 [[buffer(15)]],
    device bfloat* l0_v3 [[buffer(16)]], device bfloat* l0_v4 [[buffer(17)]],
    device bfloat* l1_k0 [[buffer(18)]], device bfloat* l1_k1 [[buffer(19)]], device bfloat* l1_k2 [[buffer(20)]],
    device bfloat* l1_k3 [[buffer(21)]], device bfloat* l1_k4 [[buffer(22)]],
    device bfloat* l1_v0 [[buffer(23)]], device bfloat* l1_v1 [[buffer(24)]], device bfloat* l1_v2 [[buffer(25)]],
    device bfloat* l1_v3 [[buffer(26)]], device bfloat* l1_v4 [[buffer(27)]],
    constant Df2CtxBatch5lParams& p [[buffer(28)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x, row = gid.y, li = gid.z, half_d = p.head_dim >> 1u;
    if (h >= p.n_heads || row >= p.total_keep || li >= 5u || tid >= half_d) return;
    if (p.active_mask != 0u && ((p.active_mask >> row) & 1u) == 0u) return;
    const int pos = pos_ids[row];
    if (pos < 0) return;

    const ulong base_off = ulong(li) * ulong(p.total_keep) * ulong(p.n_heads) * ulong(p.head_dim)
                         + (ulong(row) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    threadgroup float tg_sq[2];
    bfloat rx0, rx1;
    df2_head_norm_rope_64(float(k_all[base_off + tid]), float(k_all[base_off + tid + half_d]),
                          df2_pick5(li, kn0, kn1, kn2, kn3, kn4), tg_sq, p.head_dim, p.rms_eps, p.rope_theta, pos, tid, sg, lane, rx0, rx1);

    const bool is_l1 = ((p.lane_mask >> row) & 1u) != 0u;
    device bfloat* kr = is_l1 ? df2_pick5(li, l1_k0, l1_k1, l1_k2, l1_k3, l1_k4) : df2_pick5(li, l0_k0, l0_k1, l0_k2, l0_k3, l0_k4);
    device bfloat* vr = is_l1 ? df2_pick5(li, l1_v0, l1_v1, l1_v2, l1_v3, l1_v4) : df2_pick5(li, l0_v0, l0_v1, l0_v2, l0_v3, l0_v4);
    const ulong r_off = (ulong(h) * ulong(p.ring_cap) + ulong(uint(pos) & (p.ring_cap - 1u))) * ulong(p.head_dim);
    kr[r_off + tid] = rx0; kr[r_off + tid + half_d] = rx1;
    vr[r_off + tid] = v_all[base_off + tid]; vr[r_off + tid + half_d] = v_all[base_off + tid + half_d];
}

// ============================================================================
// 3. Block-Shared Split-K SWA-2048 GQA=8 FlashAttention MMA (Apple7, 5,888 B SRAM)
//    Grid = (hkv, n_splits, batch * ceil(block_size / 4)), TG = (128, 1, 1) (4 SGs).
// ============================================================================

static inline void df2_sdpa_load_kv_tile(
    const device uint4* blk_u4, const device uint4* ring_u4,
    threadgroup half* kv_s, bool is_blk, uint n_tile,
    ulong blk_b_base, ulong ring_h_u4, uint hkv, uint kv_h,
    uint ctx_lo, uint tile_base, uint cap_mask, uint tid
) {
    constexpr uint TK = 16u, KV_LD = 132u;
    const uint ld_r0 = tid >> 4u, ld_c = (tid & 15u) << 3u;
    #pragma clang loop unroll(full)
    for (uint rp = 0u; rp < TK; rp += 8u) {
        const uint kr = rp + ld_r0;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv_s + kr * KV_LD + ld_c);
        if (kr < n_tile) {
            const uint4 u = is_blk
                ? blk_u4[((blk_b_base + ulong(kr)) * ulong(hkv) + ulong(kv_h)) * 16ul + (tid & 15u)]
                : ring_u4[ring_h_u4 + ulong((ctx_lo + tile_base + kr) & cap_mask) * 16ul + (tid & 15u)];
            dst[0] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(u.xy)));
            dst[1] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(u.zw)));
        } else {
            dst[0] = half4(0.0h); dst[1] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void dflash_attn_128_blk_split(
    const device bfloat* Q      [[buffer(0)]],
    const device bfloat* K_ctx0 [[buffer(1)]],  const device bfloat* V_ctx0 [[buffer(2)]],
    const device bfloat* K_ctx1 [[buffer(3)]],  const device bfloat* V_ctx1 [[buffer(4)]],
    const device bfloat* K_ctx2 [[buffer(5)]],  const device bfloat* V_ctx2 [[buffer(6)]],
    const device bfloat* K_ctx3 [[buffer(7)]],  const device bfloat* V_ctx3 [[buffer(8)]],
    const device bfloat* K_blk  [[buffer(9)]],  const device bfloat* V_blk  [[buffer(10)]],
    device bfloat*       Out    [[buffer(11)]], device float* partial_o     [[buffer(12)]],
    device float2*   partial_ml [[buffer(13)]], constant Df2BlkSdpaParams& p [[buffer(14)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint TK = 16u, TK_PAD = 20u, KV_LD = 132u, P_LD = 20u;
    alignas(16) threadgroup half kv_s[TK * KV_LD], p_s[32u * P_LD];
    threadgroup float tg_m[32u], tg_l[32u], tg_alpha[32u];

    const uint n_tok_tiles = (p.block_size + 3u) >> 2u;
    const uint kv_h = gid.x, sp = gid.y, b = gid.z / n_tok_tiles, tok_base = (gid.z % n_tok_tiles) * 4u;
    if (b >= p.batch || kv_h >= p.hkv || sp >= p.n_splits) return;

    const uint h0 = kv_h * 8u, my_pos = tok_base + sg;
    const bool sg_active = (my_pos < p.block_size);
    const float scale2 = p.scale * Q4_LOG2E;

    // 1) Load Q [4 SGs x 8 Q-heads x 128] into 16 simdgroup_half8x8 registers in 2 passes.
    simdgroup_half8x8 q_mat[16];
    #pragma clang loop unroll(full)
    for (uint half_sg = 0u; half_sg < 2u; ++half_sg) {
        const uint q_row = tid >> 3u, q_col = (tid & 7u) << 4u, pos_r = tok_base + half_sg * 2u + (q_row >> 3u);
        threadgroup half4* qdst = reinterpret_cast<threadgroup half4*>(kv_s + q_row * 128u + q_col);
        if (pos_r < p.block_size) {
            const ulong q_off = ((ulong(b) * ulong(p.block_size) + ulong(pos_r)) * ulong(p.hq) + ulong(h0 + (q_row & 7u))) * 128ul + q_col;
            const device uint4* qsrc = reinterpret_cast<const device uint4*>(Q + q_off);
            const uint4 u0 = qsrc[0], u1 = qsrc[1];
            qdst[0] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(u0.xy)) * scale2);
            qdst[1] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(u0.zw)) * scale2);
            qdst[2] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(u1.xy)) * scale2);
            qdst[3] = q4_clamp_h4(q4_u16x4_to_f4(as_type<ushort4>(u1.zw)) * scale2);
        } else { qdst[0] = half4(0.0h); qdst[1] = half4(0.0h); qdst[2] = half4(0.0h); qdst[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg >> 1u) == half_sg) {
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < 16u; ++d) simdgroup_load(q_mat[d], kv_s + ((sg & 1u) * 8u) * 128u + d * 8u, 128u, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 o_mat[16];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < 16u; ++d) o_mat[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (lane < 8u) { tg_m[sg * 8u + lane] = -INFINITY; tg_l[sg * 8u + lane] = 0.0f; tg_alpha[sg * 8u + lane] = 0.0f; }

    const device uint4* k_ring_u4 = reinterpret_cast<const device uint4*>((b == 0u) ? K_ctx0 : ((b == 1u) ? K_ctx1 : ((b == 2u) ? K_ctx2 : K_ctx3)));
    const device uint4* v_ring_u4 = reinterpret_cast<const device uint4*>((b == 0u) ? V_ctx0 : ((b == 1u) ? V_ctx1 : ((b == 2u) ? V_ctx2 : V_ctx3)));
    const device uint4* k_blk_u4 = reinterpret_cast<const device uint4*>(K_blk), *v_blk_u4 = reinterpret_cast<const device uint4*>(V_blk);

    const uint past_len = p.past_lens[b], v_start = min(p.valid_starts[b], past_len), tile_q0 = past_len + tok_base;
    const uint ctx_lo = min(max(v_start, (tile_q0 + 1u > p.window_size) ? (tile_q0 + 1u - p.window_size) : 0u), past_len);
    const uint ctx_count = past_len - ctx_lo, c_chunk = (ctx_count + p.n_splits - 1u) / p.n_splits;
    const uint c_start = min(ctx_count, sp * c_chunk), c_end = min(ctx_count, c_start + c_chunk), my_q_pos = past_len + my_pos;
    const uint my_min_pos = max(v_start, (my_q_pos + 1u > p.window_size) ? (my_q_pos + 1u - p.window_size) : 0u), cap_mask = p.ring_cap - 1u;
    const ulong ring_h_u4 = ulong(kv_h) * ulong(p.ring_cap) * 16ul, blk_b_base = ulong(b) * ulong(p.block_size);
    const uint n_ctx_tiles = (c_end > c_start) ? ((c_end - c_start + TK - 1u) / TK) : 0u;
    const uint total_tiles = n_ctx_tiles + ((sp + 1u == p.n_splits) ? 1u : 0u), sg_row = df2_lane_sm(lane);

    for (uint ti = 0u; ti < total_tiles; ++ti) {
        const bool is_blk = (ti >= n_ctx_tiles);
        const uint tile_base = c_start + ti * TK, n_tile = is_blk ? min(p.block_size, TK) : min(TK, c_end - tile_base);

        // 2) Load K tile & compute S = Q * K^T
        df2_sdpa_load_kv_tile(k_blk_u4, k_ring_u4, kv_s, is_blk, n_tile, blk_b_base, ring_h_u4, p.hkv, kv_h, ctx_lo, tile_base, cap_mask, tid);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 kb0, kb1;
            simdgroup_load(kb0, kv_s + d * 8u, KV_LD, ulong2(0, 0), true);
            simdgroup_load(kb1, kv_s + 8u * KV_LD + d * 8u, KV_LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[d], kb0, s0); simdgroup_multiply_accumulate(s1, q_mat[d], kb1, s1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Online base-2 softmax per SG
        threadgroup float* s_st = reinterpret_cast<threadgroup float*>(kv_s);
        simdgroup_store(s0, s_st + sg * 8u * TK_PAD, TK_PAD, ulong2(0, 0), false);
        simdgroup_store(s1, s_st + sg * 8u * TK_PAD + 8u, TK_PAD, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint qh = 0u; qh < 8u; ++qh) {
            const uint r_idx = sg * 8u + qh;
            if (sg_active) {
                const bool ok = (lane < n_tile) && (is_blk ? (lane <= my_pos) : (ctx_lo + tile_base + lane >= my_min_pos));
                const float sc = ok ? s_st[r_idx * TK_PAD + lane] : -INFINITY;
                const float mt = simd_max(sc), old_m = tg_m[r_idx], old_l = tg_l[r_idx];
                const bool has_mt = (mt > -1e30f);
                const float mn = has_mt ? ((old_l == 0.0f) ? mt : max(old_m, mt)) : old_m;
                const float alpha = has_mt ? ((old_l == 0.0f) ? 0.0f : exp2(old_m - mn)) : ((old_l == 0.0f) ? 0.0f : 1.0f);
                const float pv = (has_mt && lane < n_tile && sc > -1e30f) ? exp2(sc - mn) : 0.0f;
                const float pl = simd_sum(pv);
                if (lane < TK) p_s[r_idx * P_LD + lane] = half(pv);
                if (lane == 0u) { tg_m[r_idx] = mn; tg_l[r_idx] = fma(old_l, alpha, pl); tg_alpha[r_idx] = alpha; }
            } else if (lane < TK) p_s[r_idx * P_LD + lane] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a_sc = tg_alpha[sg * 8u + sg_row];
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 16u; ++d) { o_mat[d].thread_elements()[0] *= a_sc; o_mat[d].thread_elements()[1] *= a_sc; }

        // 4) Load V tile & accumulate O += P * V
        df2_sdpa_load_kv_tile(v_blk_u4, v_ring_u4, kv_s, is_blk, n_tile, blk_b_base, ring_h_u4, p.hkv, kv_h, ctx_lo, tile_base, cap_mask, tid);
        simdgroup_half8x8 pm0, pm1;
        simdgroup_load(pm0, p_s + sg * 8u * P_LD, P_LD, ulong2(0, 0), false);
        simdgroup_load(pm1, p_s + sg * 8u * P_LD + 8u, P_LD, ulong2(0, 0), false);
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 vm0, vm1;
            simdgroup_load(vm0, kv_s + d * 8u, KV_LD, ulong2(0, 0), false);
            simdgroup_load(vm1, kv_s + 8u * KV_LD + d * 8u, KV_LD, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(o_mat[d], pm0, vm0, o_mat[d]); simdgroup_multiply_accumulate(o_mat[d], pm1, vm1, o_mat[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5) Store O [8, 128] in 4 passes of 8x32
    threadgroup float* o_st = reinterpret_cast<threadgroup float*>(kv_s);
    const ulong base_row_h = (ulong(b) * ulong(p.block_size) + ulong(my_pos)) * ulong(p.hq) + ulong(h0);
    #pragma clang loop unroll(full)
    for (uint q_d = 0u; q_d < 4u; ++q_d) {
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 4u; ++d) simdgroup_store(o_mat[q_d * 4u + d], o_st + sg * 256u + d * 8u, 32u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint qh = 0u; qh < 8u; ++qh) {
                const uint r_idx = sg * 8u + qh; const float v = o_st[r_idx * 32u + lane];
                if (p.n_splits == 1u) {
                    const float inv = (tg_l[r_idx] > 0.0f) ? (1.0f / tg_l[r_idx]) : 0.0f;
                    Out[(base_row_h + ulong(qh)) * 128ul + q_d * 32ul + lane] = bfloat(v * inv);
                } else {
                    const ulong idx = (base_row_h + ulong(qh)) * ulong(p.n_splits) + ulong(sp);
                    partial_o[idx * 128ul + q_d * 32ul + lane] = v;
                    if (q_d == 0u && lane == 0u) partial_ml[idx] = float2(tg_m[r_idx], tg_l[r_idx]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dflash_attn_128_blk_reduce(
    const device float* partial_o [[buffer(0)]], const device float2* partial_ml [[buffer(1)]],
    device bfloat* Out [[buffer(2)]], constant Df2BlkSdpaParams& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x * 4u + sg, pos = gid.y, b = gid.z;
    if (h >= p.hq || pos >= p.block_size || b >= p.batch) return;

    const ulong base_idx = ((ulong(b) * ulong(p.block_size) + ulong(pos)) * ulong(p.hq) + ulong(h)) * ulong(p.n_splits);
    float top = -INFINITY;
    bool has_any = false;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const float2 ml = partial_ml[base_idx + sp];
        if (ml.y > 0.0f) { top = has_any ? max(top, ml.x) : ml.x; has_any = true; }
    }
    float total = 0.0f;
    float4 val  = float4(0.0f);
    if (has_any) {
        const device float4* po4 = reinterpret_cast<const device float4*>(partial_o);
        for (uint sp = 0u; sp < p.n_splits; ++sp) {
            const float2 ml = partial_ml[base_idx + sp];
            if (ml.y > 0.0f) {
                const float w = exp2(ml.x - top);
                total = fma(ml.y, w, total);
                val   = fma(po4[(base_idx + sp) * 32ul + lane], w, val);
            }
        }
    }
    const ulong o_off = ((ulong(b) * ulong(p.block_size) + ulong(pos)) * ulong(p.hq) + ulong(h)) * 128ul + ulong(lane * 4u);
    q4_st_bf16x4(Out + o_off, val * ((total > 0.0f) ? (1.0f / total) : 0.0f));
}

// ============================================================================
// 4. Direct-Register BK=128 BN=64 MSB-4/Q6 Projection & Top-16 Engines
//    Shared tile helper guarantees 0-ULP bit-exact parity between decoupled
//    `msb4_subset_proj_{legacy_m8,m16} + from_logits` and fused `stage1_*`.
// ============================================================================

static inline float df2_clamp_f32(float v, float lim) {
    return df2_is_finite(v) ? clamp(v, -lim, lim) : 0.0f;
}

template <bool H16>
static inline __attribute__((always_inline)) void df2_q4_pair_mma_tm1(
    uint4 cw0, uint4 cw1, half2 sb0, half2 sb1, float sc0, float bi0, float sc1, float bi1,
    const threadgroup half* xs, thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1
) {
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 4u; ++wi) {
        const uint wa = cw0[wi], wb = cw1[wi], xb = wi * 32u;
        #pragma clang loop unroll(full)
        for (uint sh = 0u; sh < 2u; ++sh) {
            const uint sa = wa >> (sh * 8u), sb = wb >> (sh * 8u);
            const half2 a[2] = { df2_q4_lo2_h2(sa), df2_q4_hi2_h2(sa) };
            const half2 b[2] = { df2_q4_lo2_h2(sb), df2_q4_hi2_h2(sb) };
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 2u; ++s) {
                const half2 ha = H16 ? fma(a[s], sb0.xx, sb0.yy) : half2(fma(float2(a[s]), sc0, bi0));
                const half2 hb = H16 ? fma(b[s], sb1.xx, sb1.yy) : half2(fma(float2(b[s]), sc1, bi1));
                simdgroup_half8x8 xf; simdgroup_load(xf, xs + xb + (sh * 2u + s) * 8u, 136u, ulong2(0, 0), true);
                df2_mma_xf_h2(a0, ha, xf); df2_mma_xf_h2(a1, hb, xf);
            }
        }
    }
}

template <uint TM, bool H16>
static inline __attribute__((always_inline)) void df2_q4_single_mma(
    uint4 c4, half2 sb, float sc, float bi, const threadgroup half* xs, thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1
) {
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 4u; ++wi) {
        half2 qp[4]; df2_q4_unpack8_h2(c4[wi], qp[0], qp[1], qp[2], qp[3]);
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s)
            df2_mma_tm_h2<TM>(H16 ? fma(qp[s], sb.xx, sb.yy) : half2(fma(float2(qp[s]), sc, bi)), xs + wi * 32u + s * 8u, 136u, a0, a1);
    }
}

template <uint BITS, uint BM>
static inline void df2_reg_bk128_bn64_tile(
    const device bfloat* x, const device uint32_t* w, const device bfloat* scales, const device bfloat* biases,
    const device float2* row_stats, uint M, uint N, uint K, ulong Kw, ulong Kg,
    uint v_col, uint active_n, bool use_subset, uint subset_prefix, uint subset_tail_start, uint band_start, uint band_len,
    threadgroup half* xs, uint sg, uint lane, thread simdgroup_float8x8 acc[BM / 8u][2]
) {
    constexpr uint BK = 128u, BK_PAD = 136u, NT = 2u, NR_SG = 16u, TM = BM / 8u;
    constexpr uint WORDS = (BITS == 4u) ? 2u : 3u;
    const uint tid = sg * 32u + lane, sm = df2_lane_sm(lane), sib = df2_lane_sib(lane), g_off = sib >> 1u;
    const uint xr = tid >> 4u, xc = (tid & 15u) << 3u, x_col_off = df2_xco(xc);

    const uint vr0 = v_col + sg * NR_SG + sm, vr1 = vr0 + 8u;
    const uint gn0 = df2_subset_gid(vr0, use_subset, subset_prefix, subset_tail_start, band_start, band_len);
    const uint gn1 = df2_subset_gid(vr1, use_subset, subset_prefix, subset_tail_start, band_start, band_len);
    const bool ok0 = (vr0 < active_n) && (gn0 < N), ok1 = (vr1 < active_n) && (gn1 < N);
    const uint gn0_s = ok0 ? gn0 : (N - 1u), gn1_s = ok1 ? gn1 : (N - 1u);
    const ushort wm0 = ok0 ? ushort(0xFFFFu) : ushort(0u), wm1 = ok1 ? ushort(0xFFFFu) : ushort(0u);

    const device uint32_t* w_base = w + ulong(gn0_s) * Kw + ulong(sib) * (WORDS * 2ul);
    const device ushort*   s_base = reinterpret_cast<const device ushort*>(scales + ulong(gn0_s) * Kg + g_off);
    const device ushort*   b_base = reinterpret_cast<const device ushort*>(biases + ulong(gn0_s) * Kg + g_off);
    const ulong dw1 = ulong(gn1_s - gn0_s) * Kw, dg1 = ulong(gn1_s - gn0_s) * Kg;

    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) { acc[tm][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[tm][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }

    const bool packed_v2 = (BITS == 4u && K == 2048u && Kw == 288ul);
    bool safe_v2 = false;
    const device half2* sb_v2_0 = nullptr, *sb_v2_1 = nullptr;
    if (packed_v2) {
        const uint b0 = ok0 ? (as_type<uint>(row_stats[gn0_s].x) & 0x80000000u) : 0u;
        const uint b1 = ok1 ? (as_type<uint>(row_stats[gn1_s].x) & 0x80000000u) : 0u;
        safe_v2 = simd_all((b0 | b1) == 0u);
        sb_v2_0 = reinterpret_cast<const device half2*>(w + ulong(gn0_s) * 288ul + 256ul) + g_off;
        sb_v2_1 = reinterpret_cast<const device half2*>(w + ulong(gn1_s) * 288ul + 256ul) + g_off;
    }

    const bool pow2 = ((K & (K - 1u)) == 0u);
    const uint k_mask = pow2 ? (K - 1u) : 0xFFFFFFFFu, k0 = pow2 ? (((v_col >> 6u) * BK) & k_mask) : 0u;
    uint4 pw4 = uint4(0u); uint2 pw60 = uint2(0u), pw61 = uint2(0u), pw62 = uint2(0u);
    if (BITS == 4u) pw4 = *reinterpret_cast<const device uint4*>(w_base + ulong(k0 >> 4u) * WORDS);
    else { const device uint2* wp = reinterpret_cast<const device uint2*>(w_base + ulong(k0 >> 4u) * WORDS); pw60 = wp[0]; pw61 = wp[1]; pw62 = wp[2]; }
    half2   psb_h2 = (packed_v2 && safe_v2) ? (ok0 ? sb_v2_0[k0 >> 6u] : half2(0.0h)) : half2(0.0h);
    ushort2 psb    = (packed_v2 && safe_v2) ? ushort2(0u) : (ushort2(s_base[k0 >> 6u], b_base[k0 >> 6u]) & wm0);

    for (uint ki = 0u; ki < K; ki += BK) {
        const uint k = (ki + k0) & k_mask;
        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < TM; ++tm) {
            const uint r = tm * 8u + xr; half4 h0 = half4(0.0h), h1 = half4(0.0h);
            if (r < M) {
                float4 f0, f1; q4_uint4_to_f32x2(*reinterpret_cast<const device uint4*>(x + ulong(r) * ulong(K) + k + xc), f0, f1);
                h0 = q4_clamp_h4(f0); h1 = q4_clamp_h4(f1);
            }
            threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(xs + r * BK_PAD + x_col_off);
            if (BITS == 4u) { xd2[0] = half2(h0.x, h1.x); xd2[4] = half2(h0.y, h1.y); xd2[8] = half2(h0.z, h1.z); xd2[12] = half2(h0.w, h1.w); }
            else            { xd2[0] = h0.xy; xd2[4] = h0.zw; xd2[8] = h1.xy; xd2[12] = h1.zw; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nki = ki + BK, nk = (nki + k0) & k_mask, kg_cur = k >> 6u;
        const ulong kw_cur = ulong(k >> 4u) * WORDS;
        if (BITS == 4u && TM == 1u) {
            const uint4 cw1 = *reinterpret_cast<const device uint4*>(w_base + dw1 + kw_cur);
            if (packed_v2 && safe_v2) {
                df2_q4_pair_mma_tm1<true>(pw4, cw1, psb_h2, ok1 ? sb_v2_1[kg_cur] : half2(0.0h), 0.0f, 0.0f, 0.0f, 0.0f, xs, acc[0][0], acc[0][1]);
                if (nki < K) { pw4 = *reinterpret_cast<const device uint4*>(w_base + ulong(nk >> 4u) * WORDS); psb_h2 = ok0 ? sb_v2_0[nk >> 6u] : half2(0.0h); }
            } else {
                const ushort2 psb1 = ushort2(s_base[dg1 + kg_cur], b_base[dg1 + kg_cur]) & wm1;
                const float2 sf0 = as_type<float2>(uint2(psb) << 16u), sf1 = as_type<float2>(uint2(psb1) << 16u);
                const float sc0 = df2_clamp_f32(4.0f * sf0.x, 2048.0f), bi0 = df2_clamp_f32(fma(1.5f, sf0.x, sf0.y), 32768.0f);
                const float sc1 = df2_clamp_f32(4.0f * sf1.x, 2048.0f), bi1 = df2_clamp_f32(fma(1.5f, sf1.x, sf1.y), 32768.0f);
                df2_q4_pair_mma_tm1<false>(pw4, cw1, half2(0.0h), half2(0.0h), sc0, bi0, sc1, bi1, xs, acc[0][0], acc[0][1]);
                if (nki < K) { pw4 = *reinterpret_cast<const device uint4*>(w_base + ulong(nk >> 4u) * WORDS); psb = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]) & wm0; }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                const uint4 c4 = pw4; const uint2 c60 = pw60, c61 = pw61, c62 = pw62;
                const half2 cur_h2 = psb_h2; const float2 sf = as_type<float2>(uint2(psb) << 16u);
                if (t == 0u) {
                    if (BITS == 4u) pw4 = *reinterpret_cast<const device uint4*>(w_base + dw1 + kw_cur);
                    else { const device uint2* wp1 = reinterpret_cast<const device uint2*>(w_base + dw1 + kw_cur); pw60 = wp1[0]; pw61 = wp1[1]; pw62 = wp1[2]; }
                    if (packed_v2 && safe_v2) psb_h2 = ok1 ? sb_v2_1[kg_cur] : half2(0.0h);
                    else psb = ushort2(s_base[dg1 + kg_cur], b_base[dg1 + kg_cur]) & wm1;
                } else if (nki < K) {
                    if (BITS == 4u) pw4 = *reinterpret_cast<const device uint4*>(w_base + ulong(nk >> 4u) * WORDS);
                    else { const device uint2* wpn = reinterpret_cast<const device uint2*>(w_base + ulong(nk >> 4u) * WORDS); pw60 = wpn[0]; pw61 = wpn[1]; pw62 = wpn[2]; }
                    if (packed_v2 && safe_v2) psb_h2 = ok0 ? sb_v2_0[nk >> 6u] : half2(0.0h);
                    else psb = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]) & wm0;
                }
                if (BITS == 4u) {
                    if (packed_v2 && safe_v2) df2_q4_single_mma<TM, true>(c4, cur_h2, 0.0f, 0.0f, xs, acc[0][t], acc[TM - 1u][t]);
                    else df2_q4_single_mma<TM, false>(c4, half2(0.0h), df2_clamp_f32(4.0f * sf.x, 2048.0f), df2_clamp_f32(fma(1.5f, sf.x, sf.y), 32768.0f), xs, acc[0][t], acc[TM - 1u][t]);
                } else {
                    const float sc_f = df2_clamp_f32(sf.x, 512.0f), bi_f = df2_clamp_f32(sf.y, 32768.0f);
                    #pragma clang loop unroll(full)
                    for (uint ch = 0u; ch < 2u; ++ch) {
                        half4 q[4];
                        if (ch == 0u) q4_q6_unpack16_h4(c60.x, c60.y, c61.x, q[0], q[1], q[2], q[3]);
                        else          q4_q6_unpack16_h4(c61.y, c62.x, c62.y, q[0], q[1], q[2], q[3]);
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < 4u; j += 2u) {
                            const half4 h0 = half4(fma(float4(q[j]), sc_f, bi_f)), h1 = half4(fma(float4(q[j + 1u]), sc_f, bi_f));
                            const uint xo = ch * 64u + j * 16u;
                            df2_mma_tm_h2<TM>(h0.xy, xs + xo, BK_PAD, acc[0][t], acc[TM - 1u][t]); df2_mma_tm_h2<TM>(h0.zw, xs + xo + 8u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_tm_h2<TM>(h1.xy, xs + xo + 16u, BK_PAD, acc[0][t], acc[TM - 1u][t]); df2_mma_tm_h2<TM>(h1.zw, xs + xo + 24u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint BM>
static inline void df2_msb4_subset_proj_reg_impl(
    const device bfloat* x, const device uint32_t* w, const device bfloat* scales, const device bfloat* biases,
    device bfloat* logits, const device float2* row_stats, constant Df2Top16Params& p,
    threadgroup half* xs, uint3 gid, uint sg, uint lane
) {
    constexpr uint TM = BM / 8u;
    bool use_subset; uint band_len;
    const uint active_n = df2_active_vocab_n(p.N, p.subset_prefix, p.subset_tail_start, p.band_start, p.band_end, use_subset, band_len);
    const uint v_col = gid.x * 64u, M = min(p.M, BM);
    if (v_col >= active_n || M == 0u || p.K == 0u || (p.K & 127u) != 0u) return;
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : ulong(p.K >> 3u);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
    simdgroup_float8x8 acc[TM][2];
    df2_reg_bk128_bn64_tile<4u, BM>(x, w, scales, biases, row_stats, M, p.N, p.K, Kw, Kg, v_col, active_n, use_subset, p.subset_prefix, p.subset_tail_start, p.band_start, band_len, xs, sg, lane, acc);

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    const uint m_idx = lane & 7u, c_idx = lane >> 3u, r0 = v_col + sg * 16u;
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        simdgroup_store(acc[tm][0], st + (sg * 128u),       8u, ulong2(0, 0), false);
        simdgroup_store(acc[tm][1], st + (sg * 128u + 64u), 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint row = tm * 8u + m_idx;
        if (row < M) {
            const ulong y_row = ulong(row) * ulong(active_n);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 2u; ++t) {
                const uint ca = r0 + t * 8u + c_idx, cb = ca + 4u;
                if (ca < active_n) logits[y_row + ca] = bfloat(st[sg * 128u + t * 64u +  c_idx       * 8u + m_idx]);
                if (cb < active_n) logits[y_row + cb] = bfloat(st[sg * 128u + t * 64u + (c_idx + 4u) * 8u + m_idx]);
            }
        }
        if (TM > 1u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 2-SG TG=(64,1,1) TN=4 BN=64 BK=128 pure PACKED_V2 MSB-4 subset projection (2,176 B SRAM, maxThr>=768).
kernel void dflash2_msb4_subset_proj_m8(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    device bfloat* logits  [[buffer(2)]], constant Df2Top16Params& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup half xs[8u * 136u];
    bool use_subset; uint band_len;
    const uint active_n = df2_active_vocab_n(p.N, p.subset_prefix, p.subset_tail_start, p.band_start, p.band_end, use_subset, band_len), M = min(p.M, 8u);
    if (gid.x * 64u >= active_n || M == 0u || p.K != 2048u) return;

    const uint vr0 = gid.x * 64u + sg * 32u + df2_lane_sm(lane);
    uint gs[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        const uint vr = vr0 + t * 8u, gn = df2_subset_gid(vr, use_subset, p.subset_prefix, p.subset_tail_start, p.band_start, band_len);
        gs[t] = (vr < active_n && gn < p.N) ? gn : (p.N - 1u);
    }
    const device uint2* w_row0 = reinterpret_cast<const device uint2*>(w + ulong(gs[0]) * 288ul);
    simdgroup_float8x8 a0, a1, a2, a3;
    df2_v2_kloop<8u, 2u>(x, w_row0, (gs[1] - gs[0]) * 144u, (gs[2] - gs[0]) * 144u, (gs[3] - gs[0]) * 144u, M, 2048u, 0u, 2048u, (gid.x * 128u) & 2047u, true, 6u, xs, sg, lane, a0, a1, a2, a3);

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    df2_v2_store_4acc(st, sg, a0, a1, a2, a3);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint m_idx = lane & 7u, c_idx = lane >> 3u, r0 = gid.x * 64u + sg * 32u;
    if (m_idx < M) {
        const ulong y_row = ulong(m_idx) * ulong(active_n);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint ca = r0 + t * 8u + c_idx, cb = ca + 4u;
            if (ca < active_n) logits[y_row + ca] = bfloat(st[sg * 256u + t * 64u +  c_idx       * 8u + m_idx]);
            if (cb < active_n) logits[y_row + cb] = bfloat(st[sg * 256u + t * 64u + (c_idx + 4u) * 8u + m_idx]);
        }
    }
}

#define DF2_SUBSET_PROJ_REG_KERNEL(NAME, BM) \
kernel void NAME( \
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device bfloat* logits [[buffer(4)]], const device float2* row_stats [[buffer(5)]], \
    constant Df2Top16Params& p [[buffer(6)]], \
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { alignas(16) threadgroup half xs[BM * 136u]; df2_msb4_subset_proj_reg_impl<BM>(x, w, scales, biases, logits, row_stats, p, xs, gid, sg, lane); }
DF2_SUBSET_PROJ_REG_KERNEL(dflash2_msb4_subset_proj_legacy_m8,  8u)
DF2_SUBSET_PROJ_REG_KERNEL(dflash2_msb4_subset_proj_m16,       16u)
#undef DF2_SUBSET_PROJ_REG_KERNEL

// ============================================================================
// Top-16 / Top-24 Register Insertion, SIMD k-Way Merge & Online Softmax Z
// ============================================================================

template <uint K>
static inline void df2_reg_topk_insert(thread float& tv, thread int& ti, float v, int id, uint lane) {
    if (K == 16u) {
        const float wv = simd_broadcast(tv, 15u);
        const int   wi = simd_broadcast(ti, 15u);
        if (!df2_not_nan(v) || v < wv || (v == wv && (wi >= 0 && id >= wi))) return;
    }
    const float prev_v = simd_shuffle_up(tv, 1u);
    const int   prev_i = simd_shuffle_up(ti, 1u);
    const uint  bmask  = uint(simd_vote::vote_t(simd_ballot((lane < K) && (ti < 0 || v > tv || (v == tv && id < ti)))));
    if (bmask == 0u) return;
    const uint pos = ctz(bmask);
    if (lane == pos) { tv = v; ti = id; }
    else if (lane > pos && lane < K) { tv = prev_v; ti = prev_i; }
}

static inline void df2_top16_ballot_insert(bool ok, float v, int id, thread float& tv, thread int& ti, uint lane) {
    const float fv = simd_broadcast(tv, 15u);
    const int   fi = simd_broadcast(ti, 15u);
    uint m = uint(simd_vote::vote_t(simd_ballot(ok && (v > fv || (v == fv && (fi < 0 || id < fi))))));
    while (m != 0u) {
        const uint l = ctz(m); m &= (m - 1u);
        df2_reg_topk_insert<16u>(tv, ti, simd_broadcast(v, l), simd_broadcast(id, l), lane);
    }
}

static inline void df2_z_accum_val(float v, thread float& bm, thread float& bl) {
    if (!df2_is_finite(v)) return;
    if (v > bm) { bl = (bm > -INFINITY) ? (bl * metal::fast::exp(bm - v) + 1.0f) : 1.0f; bm = v; }
    else if (bm > -INFINITY) { bl += metal::fast::exp(v - bm); }
}

static inline void df2_z_accum_f4(float4 v, thread float& bm, thread float& bl) {
    const float x0 = df2_is_finite(v.x) ? v.x : -INFINITY, x1 = df2_is_finite(v.y) ? v.y : -INFINITY;
    const float x2 = df2_is_finite(v.z) ? v.z : -INFINITY, x3 = df2_is_finite(v.w) ? v.w : -INFINITY;
    const float mx = max(max(x0, x1), max(x2, x3));
    if (mx == -INFINITY) return;
    if (mx > bm) { bl = (bm > -INFINITY) ? (bl * metal::fast::exp(bm - mx)) : 0.0f; bm = mx; }
    bl += ((x0 > -INFINITY) ? metal::fast::exp(x0 - bm) : 0.0f)
        + ((x1 > -INFINITY) ? metal::fast::exp(x1 - bm) : 0.0f)
        + ((x2 > -INFINITY) ? metal::fast::exp(x2 - bm) : 0.0f)
        + ((x3 > -INFINITY) ? metal::fast::exp(x3 - bm) : 0.0f);
}

static inline void df2_simd_merge_z(float bm, float bl, thread float& gm, thread float& gl) {
    gm = simd_max(bm);
    gl = simd_sum((df2_is_finite(bm) && df2_is_finite(gm)) ? (bl * metal::fast::exp(bm - gm)) : 0.0f);
}

template <uint START_OFF, typename OutVPtr, typename OutIPtr>
static inline __attribute__((always_inline)) void df2_simd_merge_top16(
    bool active, thread const float rv[16], thread const int ri[16], uint lane,
    OutVPtr out_v, OutIPtr out_i
) {
    uint ptr = 0u;
    for (uint out_k = 0u; out_k < 16u; ++out_k) {
        float v  = (active && ptr < 16u) ? rv[ptr] : -INFINITY;
        int   id = (active && ptr < 16u) ? ri[ptr] : -1;
        uint  wt = lane;
        #pragma unroll
        for (ushort off = START_OFF; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(v, off);
            const int   oid = simd_shuffle_down(id, off);
            const uint  owt = simd_shuffle_down(wt, off);
            if (oid >= 0 && (id < 0 || ov > v || (ov == v && oid < id))) { v = ov; id = oid; wt = owt; }
        }
        const uint winner = simd_broadcast_first(wt);
        if (lane == 0u) { out_v[out_k] = v; out_i[out_k] = id; }
        if (lane == winner && ptr < 16u) ++ptr;
    }
}

static inline __attribute__((always_inline)) void df2_stage2_merge32_sg0(
    const device float* part_vals, const device int* part_ids, uint row, uint num_blocks, uint nb,
    uint lane, threadgroup float* tg_v, threadgroup int* tg_i
) {
    float rv[16]; int ri[16];
    const bool active = (lane < nb);
    if (active) {
        const ulong src = (ulong(row) * ulong(num_blocks) + ulong(lane)) * 16ul;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) { rv[k] = part_vals[src + k]; ri[k] = part_ids[src + k]; }
    }
    df2_simd_merge_top16<16u>(active, rv, ri, lane, tg_v, tg_i);
}

// Unified Direct-Register BK=128 BN=64 Stage 1 Top-16 for M<=8 and M<=16.
template <uint BITS, uint BM>
static inline void df2_lm_head_top16_stage1_reg_impl(
    const device bfloat* x, const device uint32_t* w, const device bfloat* scales, const device bfloat* biases,
    device float* part_vals, device int* part_ids, const device float2* row_stats,
    constant Df2Top16Params& p, threadgroup float* smem, uint3 gid, uint sg, uint lane
) {
    constexpr uint BN = 64u, TM = BM / 8u, WORDS = (BITS == 4u) ? 2u : 3u, ROWS_PER_SG = BM / 4u;
    const uint M = min(p.M, BM);
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * WORDS);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
    bool use_subset; uint band_len;
    const uint active_n = df2_active_vocab_n(p.N, p.subset_prefix, p.subset_tail_start, p.band_start, p.band_end, use_subset, band_len);

    float tv[ROWS_PER_SG]; int ti[ROWS_PER_SG];
    #pragma clang loop unroll(full)
    for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) { tv[dr] = -INFINITY; ti[dr] = -1; }
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(smem);

    for (uint v_col = gid.x * BN; v_col < active_n; v_col += p.num_blocks * BN) {
        simdgroup_float8x8 acc[TM][2];
        df2_reg_bk128_bn64_tile<BITS, BM>(x, w, scales, biases, row_stats, M, p.N, p.K, Kw, Kg,
            v_col, active_n, use_subset, p.subset_prefix, p.subset_tail_start, p.band_start, band_len, xs, sg, lane, acc);

        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < TM; ++tm) {
            simdgroup_store(acc[tm][0], smem + (sg * 16u + 0u) * 9u, 9u, ulong2(0, 0), false);
            simdgroup_store(acc[tm][1], smem + (sg * 16u + 8u) * 9u, 9u, ulong2(0, 0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint dr_loc = 0u; dr_loc < 2u; ++dr_loc) {
                const uint dr = tm * 2u + dr_loc, r_loc = dr_loc * 4u + sg, r = tm * 8u + r_loc;
                if (r >= M) continue;
                const float fv0 = simd_broadcast(tv[dr], 15u);
                const uint vc0 = v_col + lane, vc1 = v_col + 32u + lane;
                const uint gn0 = df2_subset_gid(vc0, use_subset, p.subset_prefix, p.subset_tail_start, p.band_start, band_len);
                const uint gn1 = df2_subset_gid(vc1, use_subset, p.subset_prefix, p.subset_tail_start, p.band_start, band_len);
                const bool in0 = (vc0 < active_n) && (gn0 < p.N), in1 = (vc1 < active_n) && (gn1 < p.N);
                const float v0 = in0 ? float(bfloat(smem[lane * 9u + r_loc])) : -INFINITY;
                const float v1 = in1 ? float(bfloat(smem[(32u + lane) * 9u + r_loc])) : -INFINITY;
                const bool ok0 = in0 && df2_not_nan(v0), ok1 = in1 && df2_not_nan(v1);
                if (!simd_any((ok0 && v0 >= fv0) || (ok1 && v1 >= fv0))) continue;
                df2_top16_ballot_insert(ok0, v0, int(gn0), tv[dr], ti[dr], lane);
                df2_top16_ballot_insert(ok1, v1, int(gn1), tv[dr], ti[dr], lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (lane < 16u) {
        #pragma unroll
        for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
            const uint r = (dr >> 1u) * 8u + (dr & 1u) * 4u + sg;
            if (r < M) {
                const ulong dst = (ulong(r) * ulong(p.num_blocks) + ulong(gid.x)) * 16ul;
                part_vals[dst + lane] = tv[dr]; part_ids[dst + lane] = ti[dr];
            }
        }
    }
}

#define DF2_TOP16_STAGE1_KERNEL(NAME, BITS, BM, SMEM_F) \
kernel void NAME( \
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device float* part_vals [[buffer(4)]], device int* part_ids [[buffer(5)]], \
    const device float2* row_stats [[buffer(6)]], constant Df2Top16Params& p [[buffer(7)]], \
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { alignas(16) threadgroup float smem[SMEM_F]; df2_lm_head_top16_stage1_reg_impl<BITS, BM>(x, w, scales, biases, part_vals, part_ids, row_stats, p, smem, gid, sg, lane); }
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_q6_m8,    6u,  8u,  576u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_msb4_m8,  4u,  8u,  576u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_q6_m16,   6u, 16u, 1088u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_msb4_m16, 4u, 16u, 1088u)
#undef DF2_TOP16_STAGE1_KERNEL

// Decoupled Pass B: exact Top-16 (+ optional full-subset online softmax Z) from contiguous BF16 logits.
static inline void df2_top16_scan_f4(
    float4 v4, uint col0, bool use_subset, uint subset_prefix, uint subset_tail_start, uint band_start, uint band_len,
    thread float& tv, thread int& ti, uint lane
) {
    const float fv_blk = simd_broadcast(tv, 15u);
    if (!simd_any((df2_not_nan(v4.x) && v4.x >= fv_blk) || (df2_not_nan(v4.y) && v4.y >= fv_blk)
               || (df2_not_nan(v4.z) && v4.z >= fv_blk) || (df2_not_nan(v4.w) && v4.w >= fv_blk))) return;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const float v = v4[j];
        df2_top16_ballot_insert(df2_not_nan(v), v, int(df2_subset_gid(col0 + j, use_subset, subset_prefix, subset_tail_start, band_start, band_len)), tv, ti, lane);
    }
}

template <bool COMPUTE_Z>
static inline void df2_top16_from_logits_impl(
    const device bfloat* logits, device float* part_vals, device int* part_ids, device float* part_z,
    constant Df2Top16Params& p, uint3 gid, uint sg, uint lane
) {
    const uint row = gid.y, blk = gid.x * 4u + sg;
    if (row >= p.M || blk >= p.num_blocks) return;

    bool use_subset; uint band_len;
    (void)df2_active_vocab_n(p.N, p.subset_prefix, p.subset_tail_start, p.band_start, p.band_end, use_subset, band_len);
    const uint active_n = p.K;
    const uint chunk = ((active_n + p.num_blocks - 1u) / p.num_blocks + 31u) & ~31u;
    const uint c_beg = blk * chunk, c_end = min(active_n, c_beg + chunk);
    const ulong zb   = (ulong(row) * ulong(p.num_blocks) + ulong(blk)) * 2ul;
    if (c_beg >= c_end) {
        if (lane < 16u) { const ulong dst = (ulong(row) * ulong(p.num_blocks) + ulong(blk)) * 16ul; part_vals[dst + lane] = -INFINITY; part_ids[dst + lane] = -1; }
        if (COMPUTE_Z && lane == 0u) { part_z[zb] = -INFINITY; part_z[zb + 1u] = 0.0f; }
        return;
    }

    const device bfloat* row_p = logits + ulong(COMPUTE_Z ? (row + p.w_stride) : row) * ulong(active_n);
    float tv = -INFINITY, bm = -INFINITY, bl = 0.0f; int ti = -1;
    uint base = c_beg;
    if ((ulong(row_p + base) & 15ul) == 0ul) {
        for (; base + 256u <= c_end; base += 256u) {
            const uint col0 = base + lane * 8u;
            float4 lo, hi;
            q4_ld_bf16x8(row_p + col0, lo, hi);
            if (COMPUTE_Z) { df2_z_accum_f4(lo, bm, bl); df2_z_accum_f4(hi, bm, bl); }
            df2_top16_scan_f4(lo, col0,      use_subset, p.subset_prefix, p.subset_tail_start, p.band_start, band_len, tv, ti, lane);
            df2_top16_scan_f4(hi, col0 + 4u, use_subset, p.subset_prefix, p.subset_tail_start, p.band_start, band_len, tv, ti, lane);
        }
    }
    if ((ulong(row_p + base) & 7ul) == 0ul) {
        for (; base + 128u <= c_end; base += 128u) {
            const uint col0 = base + lane * 4u;
            const float4 v4 = q4_u16x4_to_f4(*reinterpret_cast<const device ushort4*>(row_p + col0));
            if (COMPUTE_Z) df2_z_accum_f4(v4, bm, bl);
            df2_top16_scan_f4(v4, col0, use_subset, p.subset_prefix, p.subset_tail_start, p.band_start, band_len, tv, ti, lane);
        }
    }
    for (; base < c_end; base += 32u) {
        const uint col = base + lane;
        const bool in_b = (col < c_end);
        const float v = in_b ? float(row_p[col]) : -INFINITY;
        if (COMPUTE_Z && in_b) df2_z_accum_val(v, bm, bl);
        df2_top16_ballot_insert(in_b && df2_not_nan(v), v, int(df2_subset_gid(col, use_subset, p.subset_prefix, p.subset_tail_start, p.band_start, band_len)), tv, ti, lane);
    }
    if (lane < 16u) { const ulong dst = (ulong(row) * ulong(p.num_blocks) + ulong(blk)) * 16ul; part_vals[dst + lane] = tv; part_ids[dst + lane] = ti; }
    if (COMPUTE_Z) { float gm, gl; df2_simd_merge_z(bm, bl, gm, gl); if (lane == 0u) { part_z[zb] = gm; part_z[zb + 1u] = gl; } }
}

kernel void dflash2_lm_head_top16_from_logits(
    const device bfloat* logits [[buffer(0)]], device float* part_vals [[buffer(1)]],
    device int* part_ids [[buffer(2)]], constant Df2Top16Params& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { df2_top16_from_logits_impl<false>(logits, part_vals, part_ids, nullptr, p, gid, sg, lane); }

kernel void dflash2_lm_head_top16_z_from_logits(
    const device bfloat* logits [[buffer(0)]], device float* part_vals [[buffer(1)]],
    device int* part_ids [[buffer(2)]], device float* part_z [[buffer(3)]],
    constant Df2Top16Params& p [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { df2_top16_from_logits_impl<true>(logits, part_vals, part_ids, part_z, p, gid, sg, lane); }

static inline float df2_q6_row_score(
    const device bfloat* xr, const device uint32_t* w_q6, const device bfloat* scales, const device bfloat* biases,
    uint tok_id, uint K, ulong Kw, ulong Kg, uint lk
) {
    const device uint32_t* w_row = w_q6 + ulong(tok_id) * Kw;
    const device bfloat*   s_row = scales + ulong(tok_id) * Kg;
    const device bfloat*   b_row = biases + ulong(tok_id) * Kg;
    float acc = 0.0f;
    for (uint k = 0u; k < K; k += 512u) {
        const uint col = k + lk;
        if (col < K) {
            const uint g = col >> 6u; const ulong kw = ulong(col >> 4u) * 3ul;
            half4 w0, w1, w2, w3; float4 x0, x1, x2, x3;
            q4_q6_unpack16_h4(w_row[kw], w_row[kw + 1ul], w_row[kw + 2ul], w0, w1, w2, w3);
            q4_ld_bf16x8(xr + col, x0, x1); q4_ld_bf16x8(xr + col + 8u, x2, x3);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float  d  = dot(x0, float4(w0)) + dot(x1, float4(w1)) + dot(x2, float4(w2)) + dot(x3, float4(w3));
            acc = fma(float(s_row[g]), d, fma(float(b_row[g]), (xs.x + xs.y) + (xs.z + xs.w), acc));
        }
    }
    return q4_round_bf16(simd_sum(acc));
}

// Stage 2 (Fused): k-way merge + optional exact FP32 Q6 rescore + optional S_dyn (<= 64).
kernel void dflash2_lm_head_top16_stage2(
    const device float* part_vals [[buffer(0)]], const device int* part_ids [[buffer(1)]],
    device int* out_ids [[buffer(2)]], device float* out_vals [[buffer(3)]],
    const device bfloat* x [[buffer(4)]], const device uint32_t* w_q6 [[buffer(5)]],
    const device bfloat* scales [[buffer(6)]], const device bfloat* biases [[buffer(7)]],
    const device int* dyn_ids [[buffer(8)]], constant Df2Top16Params& p [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = gid.y, num_blocks = p.num_blocks;
    if (row >= p.M) return;

    threadgroup float tg_v[16];
    threadgroup int   tg_i[16];

    if (num_blocks <= 32u) {
        if (sg == 0u) df2_stage2_merge32_sg0(part_vals, part_ids, row, num_blocks, num_blocks, lane, tg_v, tg_i);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float rv[16]; int ri[16];
        const bool active = (tid < num_blocks);
        if (active) {
            const ulong src = (ulong(row) * ulong(num_blocks) + ulong(tid)) * 16ul;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) { rv[k] = part_vals[src + k]; ri[k] = part_ids[src + k]; }
        }
        uint ptr = 0u;
        threadgroup float sg_v[4]; threadgroup int sg_i[4]; threadgroup uint sg_t[4], tg_winner;
        for (uint out_k = 0u; out_k < 16u; ++out_k) {
            float v = (active && ptr < 16u) ? rv[ptr] : -INFINITY;
            int  id = (active && ptr < 16u) ? ri[ptr] : -1;
            uint wt = tid;
            #pragma unroll
            for (ushort off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(v, off); const int oid = simd_shuffle_down(id, off); const uint owt = simd_shuffle_down(wt, off);
                if (oid >= 0 && (id < 0 || ov > v || (ov == v && oid < id))) { v = ov; id = oid; wt = owt; }
            }
            if (lane == 0u) { sg_v[sg] = v; sg_i[sg] = id; sg_t[sg] = wt; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float bv = sg_v[0]; int bi = sg_i[0]; uint bt = sg_t[0];
                #pragma unroll
                for (uint s = 1u; s < 4u; ++s)
                    if (sg_i[s] >= 0 && (bi < 0 || sg_v[s] > bv || (sg_v[s] == bv && sg_i[s] < bi))) { bv = sg_v[s]; bi = sg_i[s]; bt = sg_t[s]; }
                tg_v[out_k] = bv; tg_i[out_k] = bi; tg_winner = bt;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == tg_winner && ptr < 16u) ++ptr;
        }
    }

    const ulong out_base = ulong(row) * 16ul;
    if (p.K == 0u || (p.K & 63u) != 0u) {
        if (tid < 16u) { out_ids[out_base + tid] = tg_i[tid]; out_vals[out_base + tid] = tg_v[tid]; }
        return;
    }

    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * 3ul);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
    const device bfloat* xr = x + ulong(row) * ulong(p.K);
    const uint lk = lane << 4u, n_dyn = min(p.subset_prefix, 64u);
    int my_ids[4];
    for (uint step = 0u; step < 4u; ++step) my_ids[step] = tg_i[sg * 4u + step];
    for (uint step = 0u; step < 4u; ++step) {
        const int tok_id = my_ids[step]; float res_v = -INFINITY; int res_i = -1;
        if (tok_id >= 0 && uint(tok_id) < p.N) { const float v = df2_q6_row_score(xr, w_q6, scales, biases, uint(tok_id), p.K, Kw, Kg, lk); if (df2_not_nan(v)) { res_v = v; res_i = tok_id; } }
        if (lane == 0u) { tg_v[sg * 4u + step] = res_v; tg_i[sg * 4u + step] = res_i; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float dyn_v[64]; threadgroup int dyn_i[64];
    for (uint d_idx = sg; d_idx < n_dyn; d_idx += 4u) {
        const int tok_id = dyn_ids[d_idx]; bool ok = (tok_id >= 0 && uint(tok_id) < p.N);
        for (uint k = 0u; ok && k < 16u; ++k) if (tg_i[k] == tok_id) ok = false;
        for (uint j = 0u; ok && j < d_idx; ++j) if (dyn_ids[j] == tok_id) ok = false;
        float res_v = -INFINITY; int res_i = -1;
        if (ok) { const float v = df2_q6_row_score(xr, w_q6, scales, biases, uint(tok_id), p.K, Kw, Kg, lk); if (df2_not_nan(v)) { res_v = v; res_i = tok_id; } }
        if (lane == 0u) { dyn_v[d_idx] = res_v; dyn_i[d_idx] = res_i; }
    }
    if (n_dyn > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float tv = -INFINITY; int ti = -1;
        for (uint k = 0u; k < 16u; ++k) if (tg_i[k] >= 0) df2_reg_topk_insert<16u>(tv, ti, tg_v[k], tg_i[k], lane);
        for (uint k = 0u; k < n_dyn; ++k) if (dyn_i[k] >= 0) df2_reg_topk_insert<16u>(tv, ti, dyn_v[k], dyn_i[k], lane);
        if (lane < 16u) { out_ids[out_base + lane] = ti; out_vals[out_base + lane] = tv; }
    }
}

// ============================================================================
// 4b. Shared-Head DF2 + MTP_1207 Calibrated Z-Union Kernels (maxThr=1024)
// ============================================================================

static inline void df2_union_push_cand(int id, uint vocab_n, threadgroup int* tg_cand, threadgroup uchar* tg_ext, thread uint& n_c, uchar mark_ext) {
    if (id < 0 || uint(id) >= vocab_n) return;
    for (uint j = 0u; j < n_c; ++j) if (tg_cand[j] == id) { if (mark_ext != 0u) tg_ext[j] = 1u; return; }
    if (n_c >= 96u) return;
    tg_ext[n_c] = mark_ext;
    tg_cand[n_c++] = id;
}

kernel void dflash2_mtp_union_q6_stage2(
    const device float* part_vals [[buffer(0)]], const device int* part_ids [[buffer(1)]],
    const device float* part_z    [[buffer(2)]], const device int* extra_ids [[buffer(3)]],
    const device int*   dyn_ids   [[buffer(4)]], const device bfloat* x [[buffer(5)]],
    const device uint32_t* w_q6   [[buffer(6)]], const device bfloat* scales [[buffer(7)]],
    const device bfloat* biases   [[buffer(8)]], device int* out_ids [[buffer(9)]],
    device float* out_probs       [[buffer(10)]], device int* out_top1 [[buffer(11)]],
    constant Df2MtpUnionParams& p [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = gid.y, nb = min(p.num_blocks, 32u);
    if (row >= p.M || nb == 0u) return;

    threadgroup int   tg_i[16], tg_cand[96];
    threadgroup uchar tg_ext[96];
    threadgroup float tg_approx[16], tg_q6[96], tg_z[2];
    threadgroup uint  tg_cnt[2];

    if (sg == 0u) {
        df2_stage2_merge32_sg0(part_vals, part_ids, row, p.num_blocks, nb, lane, tg_approx, tg_i);
        const ulong zb = (ulong(row) * ulong(p.num_blocks) + ulong(lane)) * 2ul;
        float gm, gl;
        df2_simd_merge_z((lane < nb) ? part_z[zb] : -INFINITY, (lane < nb) ? part_z[zb + 1u] : 0.0f, gm, gl);
        if (lane == 0u) { tg_z[0] = gm; tg_z[1] = gl; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint n_c = 0u;
        for (uint k = 0u; k < 16u; ++k) {
            const uint prev_n = n_c;
            df2_union_push_cand(tg_i[k], p.N, tg_cand, tg_ext, n_c, 0u);
            if (n_c > prev_n) tg_approx[prev_n] = tg_approx[k];
        }
        tg_cnt[1] = n_c;
        const ulong eb = ulong(row) * ulong(p.extra_stride) + ulong(p.extra_off);
        for (uint k = 0u; k < min(p.n_extra, 16u); ++k) df2_union_push_cand(extra_ids[eb + k], p.N, tg_cand, tg_ext, n_c, 1u);
        for (uint k = 0u; k < min(p.n_dyn, 64u); ++k)   df2_union_push_cand(dyn_ids[k], p.N, tg_cand, tg_ext, n_c, 0u);
        tg_cnt[0] = n_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_cand = tg_cnt[0], n_mtp = tg_cnt[1], lk = lane << 4u;
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * 3ul);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
    const device bfloat* xr = x + ulong(row) * ulong(p.K);
    for (uint c = sg; c < n_cand; c += 4u) {
        const float v = df2_q6_row_score(xr, w_q6, scales, biases, uint(tg_cand[c]), p.K, Kw, Kg, lk);
        if (lane == 0u) tg_q6[c] = df2_not_nan(v) ? v : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const ulong ob = ulong(row) * 24ul;
        float m_c = -INFINITY;
        for (uint c = lane; c < n_cand; c += 32u) m_c = max(m_c, tg_q6[c]);
        const float z_max = tg_z[0], z_l = tg_z[1], m_final = max(z_max, simd_max(m_c));
        if (n_cand == 0u || m_final == -INFINITY) {
            if (lane < 24u) { out_ids[ob + lane] = -1; out_probs[ob + lane] = 0.0f; }
            if (lane == 0u) out_top1[row] = 0;
            return;
        }
        const bool fin_m = df2_is_finite(m_final);
        const bool use_sub = (p.subset_prefix > 0u) && (p.subset_tail_start > p.subset_prefix) && (p.subset_tail_start < p.N);
        const bool has_band = use_sub && (p.band_end > p.band_start) && (p.band_start >= p.subset_prefix) && (p.band_end <= p.subset_tail_start);
        const float z_sub = (fin_m && df2_is_finite(z_max)) ? (z_l * metal::fast::exp(z_max - m_final)) : 0.0f;
        const float z_mtp_old = simd_sum((fin_m && lane < n_mtp && df2_is_finite(tg_approx[lane]))
            ? metal::fast::exp(tg_approx[lane] - m_final) : 0.0f);
        float z_c_add = 0.0f, z_c_all = 0.0f;
        for (uint c = lane; c < n_cand; c += 32u) {
            const float qv = tg_q6[c];
            const float ew = fin_m ? (df2_is_finite(qv) ? metal::fast::exp(qv - m_final) : 0.0f) : ((qv == m_final) ? 1.0f : 0.0f);
            z_c_all += ew;
            const uint cid = uint(tg_cand[c]);
            const bool in_band = has_band && (cid >= p.band_start && cid < p.band_end);
            const bool out_of_sub = use_sub && (cid >= p.subset_prefix && cid < p.subset_tail_start) && !in_band;
            if (c < n_mtp || out_of_sub || !df2_is_finite(z_max)) z_c_add += ew;
        }
        const float z_tot = max(max(0.0f, z_sub - z_mtp_old) + simd_sum(z_c_add), simd_sum(z_c_all));
        const float inv_z = (z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f;

        float ev = -INFINITY, mv = -INFINITY; int ei = -1, mi = -1;
        uint k_ext = 0u, k_non = 0u;
        for (uint c = 0u; c < n_cand; ++c) {
            const float qv = tg_q6[c];
            if (qv > -INFINITY) {
                const float pr = fin_m ? (df2_is_finite(qv) ? (metal::fast::exp(qv - m_final) * inv_z) : 0.0f) : ((qv == m_final) ? inv_z : 0.0f);
                if (tg_ext[c] != 0u) { df2_reg_topk_insert<16u>(ev, ei, pr, tg_cand[c], lane); ++k_ext; }
                else                 { df2_reg_topk_insert<24u>(mv, mi, pr, tg_cand[c], lane); ++k_non; }
            }
        }
        const uint keep_ext = min(k_ext, 16u), keep_non = min(k_non, 24u - keep_ext);
        if (lane < keep_ext) { tg_cand[lane] = ei; tg_q6[lane] = ev; }
        if (lane < keep_non) { tg_cand[keep_ext + lane] = mi; tg_q6[keep_ext + lane] = mv; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float tv = -INFINITY; int ti = -1;
        for (uint j = 0u; j < keep_ext + keep_non; ++j) df2_reg_topk_insert<24u>(tv, ti, tg_q6[j], tg_cand[j], lane);
        if (lane < 24u) { out_ids[ob + lane] = ti; out_probs[ob + lane] = (ti >= 0) ? tv : 0.0f; }
        if (lane == 0u) out_top1[row] = (ti >= 0) ? ti : 0;
    }
}

// Fused 1-Pass Zero-Logits-Buffer MSB-4 PACKED_V2 Top-16 + Z Stage 1 (M = 1, 2, 4, K = 2048).
template <uint M>
kernel void dflash2_mtp_union_stage1_msb4_h16(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    device float* part_vals [[buffer(2)]], device int* part_ids [[buffer(3)]],
    device float* part_z [[buffer(4)]], constant Df2Top16Params& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint NSG = 8u;
    const uint blk = gid.x, tid = sg * 32u + lane;
    if (blk >= p.num_blocks) return;
    bool use_subset; uint band_len;
    const uint active_n = df2_active_vocab_n(p.N, p.subset_prefix, p.subset_tail_start, p.band_start, p.band_end, use_subset, band_len);
    const uint chunk = ((active_n + p.num_blocks - 1u) / p.num_blocks + 31u) & ~31u;
    const uint c_beg = blk * chunk, c_end = min(active_n, c_beg + chunk);
    if (c_beg >= c_end) {
        if (sg < M) {
            const ulong base_b = ulong(sg) * ulong(p.num_blocks) + ulong(blk);
            if (lane < 16u) { part_vals[base_b * 16ul + lane] = -INFINITY; part_ids[base_b * 16ul + lane] = -1; }
            if (lane == 0u) { part_z[base_b * 2ul] = -INFINITY; part_z[base_b * 2ul + 1ul] = 0.0f; }
        }
        return;
    }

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
        const bool ok_fin = df2_is_finite(rmax);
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

    const bool grp_lead = (lane & 3u) == 0u;
    const uint lk = lane << 4u;
    const device uint2* w_u2 = reinterpret_cast<const device uint2*>(w);
    float tv[M], bm[M], bl[M]; int ti[M];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < M; ++r) { tv[r] = -INFINITY; ti[r] = -1; bm[r] = -INFINITY; bl[r] = 0.0f; }

    for (uint base = c_beg + sg * 32u; base < c_end; base += NSG * 32u) {
        const uint lim = min(base + 32u, c_end);
        for (uint idx_a = base; idx_a < lim; idx_a += 2u) {
            const uint tok_a = df2_subset_gid(idx_a, use_subset, p.subset_prefix, p.subset_tail_start, p.band_start, band_len);
            const bool ok_a = (tok_a < p.N), has_c = (idx_a + 1u < lim);
            const uint row_a = ok_a ? tok_a : 0u;
            const uint tok_c = has_c ? df2_subset_gid(idx_a + 1u, use_subset, p.subset_prefix, p.subset_tail_start, p.band_start, band_len) : row_a;
            const bool ok_c = has_c && (tok_c < p.N); const uint row_c = ok_c ? tok_c : row_a;
            const device uint2* wr0 = w_u2 + ulong(row_a) * 144ul, *wr1 = w_u2 + ulong(row_c) * 144ul;
            float a0[M] = {}, a1[M] = {};
            for (uint k = 0u; k < 2048u; k += 512u) {
                const uint g = (k + lk) >> 6u, wbi = (k + lk) >> 4u, xq = (k + lk) >> 2u;
                const uint2 pw0 = wr0[wbi], pw1 = wr1[wbi];
                const half2 hsb0 = reinterpret_cast<const device half2*>(wr0 + 128ul)[g], hsb1 = reinterpret_cast<const device half2*>(wr1 + 128ul)[g];
                const float sc0 = float(hsb0.x), bi0 = float(hsb0.y), sc1 = float(hsb1.x), bi1_f = float(hsb1.y);
                half4 q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
                df2_q4_unpack8_noshuf(pw0.x, q0_0, q0_1); df2_q4_unpack8_noshuf(pw0.y, q0_2, q0_3);
                df2_q4_unpack8_noshuf(pw1.x, q1_0, q1_1); df2_q4_unpack8_noshuf(pw1.y, q1_2, q1_3);
                #pragma unroll
                for (uint r = 0u; r < M; ++r) {
                    const threadgroup half4* xr = x_h + r * 512u + xq;
                    const half4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
                    const half4 h0 = fma(x0, q0_0, fma(x1, q0_1, fma(x2, q0_2, x3 * q0_3)));
                    const half4 h1 = fma(x0, q1_0, fma(x1, q1_1, fma(x2, q1_2, x3 * q1_3)));
                    a0[r] = fma(sc0, (float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w)), a0[r]);
                    a1[r] = fma(sc1, (float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w)), a1[r]);
                    if (grp_lead) { const float sx = sx_tg[r * 32u + g]; a0[r] = fma(bi0, sx, a0[r]); a1[r] = fma(bi1_f, sx, a1[r]); }
                }
            }
            #pragma unroll
            for (uint r = 0u; r < M; ++r) {
                const float rs = tg_rscale[r], av = float(bfloat(simd_sum(a0[r]) * rs)), cv = float(bfloat(simd_sum(a1[r]) * rs));
                if (ok_a) { if (lane == 0u) df2_z_accum_val(av, bm[r], bl[r]); if (av >= simd_broadcast(tv[r], 15u)) df2_reg_topk_insert<16u>(tv[r], ti[r], av, int(tok_a), lane); }
                if (ok_c) { if (lane == 0u) df2_z_accum_val(cv, bm[r], bl[r]); if (cv >= simd_broadcast(tv[r], 15u)) df2_reg_topk_insert<16u>(tv[r], ti[r], cv, int(tok_c), lane); }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* mg_v = reinterpret_cast<threadgroup float*>(x_h);
    threadgroup int*   mg_i = reinterpret_cast<threadgroup int*>(mg_v + M * NSG * 16u);
    threadgroup float* mg_z = reinterpret_cast<threadgroup float*>(mg_i + M * NSG * 16u);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < M; ++r) {
        if (lane < 16u) { mg_v[(r * NSG + sg) * 16u + lane] = tv[r]; mg_i[(r * NSG + sg) * 16u + lane] = ti[r]; }
        if (lane == 0u) { mg_z[(r * NSG + sg) * 2u] = bm[r]; mg_z[(r * NSG + sg) * 2u + 1u] = bl[r]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < M) {
        float rv[16], gm, gl; int ri[16];
        if (lane < NSG) { const uint base = (sg * NSG + lane) * 16u; for (uint k = 0u; k < 16u; ++k) { rv[k] = mg_v[base + k]; ri[k] = mg_i[base + k]; } }
        const ulong base_b = ulong(sg) * ulong(p.num_blocks) + ulong(blk);
        df2_simd_merge_top16<4u>(lane < NSG, rv, ri, lane, part_vals + base_b * 16ul, part_ids + base_b * 16ul);
        df2_simd_merge_z((lane < NSG) ? mg_z[(sg * NSG + lane) * 2u] : -INFINITY, (lane < NSG) ? mg_z[(sg * NSG + lane) * 2u + 1u] : 0.0f, gm, gl);
        if (lane == 0u) { part_z[base_b * 2ul] = gm; part_z[base_b * 2ul + 1ul] = gl; }
    }
}

template [[host_name("dflash2_mtp_union_stage1_msb4_h16_m1")]] kernel void dflash2_mtp_union_stage1_msb4_h16<1u>(
    const device bfloat*, const device uint32_t*, device float*, device int*, device float*, constant Df2Top16Params&, uint3, uint, uint);
template [[host_name("dflash2_mtp_union_stage1_msb4_h16_m2")]] kernel void dflash2_mtp_union_stage1_msb4_h16<2u>(
    const device bfloat*, const device uint32_t*, device float*, device int*, device float*, constant Df2Top16Params&, uint3, uint, uint);
template [[host_name("dflash2_mtp_union_stage1_msb4_h16_m4")]] kernel void dflash2_mtp_union_stage1_msb4_h16<4u>(
    const device bfloat*, const device uint32_t*, device float*, device int*, device float*, constant Df2Top16Params&, uint3, uint, uint);

// ============================================================================
// 5. PACKED_V2 Backbone & Apple7 Metal 4 Mega-Fusions (M <= 16, FP32 acc)
// ============================================================================

static inline half2 df2_pack_check_sb(float sf, float bf, device atomic_uint* bad_count) {
    const uint us = as_type<uint>(sf) & 0x7FFFFFFFu, ub = as_type<uint>(bf) & 0x7FFFFFFFu;
    const float max_w = fma(15.0f, fabs(sf), fabs(bf));
    const bool bad = (us > 0x477FD800u) || (ub > 0x477FD800u) || ((as_type<uint>(max_w) & 0x7FFFFFFFu) > 0x477FD800u)
                  || (us != 0u && us < 0x38800000u) || (ub != 0u && ub < 0x38800000u);
    if (bad) atomic_fetch_add_explicit(bad_count, 1u, memory_order_relaxed);
    return bad ? half2(0.0h, 0.0h) : half2(half(sf), half(bf));
}

kernel void dflash2_pack_q4_v2(
    const device uint32_t* w_in [[buffer(0)]], const device bfloat* s_in [[buffer(1)]],
    const device bfloat*   b_in [[buffer(2)]], device uint32_t* pack_out [[buffer(3)]],
    device atomic_uint* bad_count [[buffer(4)]], constant Df2PackV2Params& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint src_r = gid.y;
    if (src_r >= p.N) return;
    const uint dst_r_loc = (p.perm_kproj == 1u) ? (((src_r & 127u) << 2u) | (src_r >> 7u))
                         : ((p.perm_kproj == 2u) ? (((src_r >> 5u) << 6u) | (src_r & 31u)) : src_r);
    device uint32_t* dst_row = pack_out + (ulong(p.dst_row_off) + ulong(dst_r_loc)) * ulong(p.dst_stride);
    device uint4* dst_u4 = reinterpret_cast<device uint4*>(dst_row);
    device half2* dst_sb = reinterpret_cast<device half2*>(dst_row + (p.K >> 3u));

    const uint g = gid.x * 32u + tid;
    if (p.mode == 0u) {
        if (g >= (p.K >> 6u)) return;
        const device uint4* src_u4 = reinterpret_cast<const device uint4*>(w_in + ulong(src_r) * ulong(p.src_w_stride));
        dst_u4[g * 2u] = src_u4[g * 2u]; dst_u4[g * 2u + 1u] = src_u4[g * 2u + 1u];
        const ulong gi = ulong(src_r) * ulong(p.src_g_stride) + ulong(g);
        dst_sb[g] = df2_pack_check_sb(float(s_in[gi]), float(b_in[gi]), bad_count);
        return;
    }
    if (g >= (p.K >> 5u)) return;
    const ulong gi = ulong(src_r) * ulong(p.src_g_stride) + ulong(g >> 1u);
    const float s64 = float(s_in[gi]), b64 = float(b_in[gi]);
    if (p.mode == 2u) {
        dst_u4[g] = reinterpret_cast<const device uint4*>(w_in + ulong(src_r) * ulong(p.src_w_stride))[g];
        dst_sb[g] = df2_pack_check_sb(s64, b64, bad_count);
        return;
    }

    const device uint32_t* q8_p = w_in + ulong(src_r) * ulong(p.src_w_stride) + ulong(g) * 8ul;
    if (!df2_is_finite(s64) || !df2_is_finite(b64)) {
        dst_u4[g] = uint4(0u); dst_sb[g] = df2_pack_check_sb(as_type<float>(0x7FC00000u), 0.0f, bad_count);
        return;
    }
    float vals[32], vmin = INFINITY, vmax = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 8u; ++wi) {
        const uint w = q8_p[wi];
        const float4 vf = fma(float4(w & 0xFFu, (w >> 8u) & 0xFFu, (w >> 16u) & 0xFFu, (w >> 24u) & 0xFFu), s64, b64);
        vals[wi * 4u + 0u] = vf.x; vals[wi * 4u + 1u] = vf.y; vals[wi * 4u + 2u] = vf.z; vals[wi * 4u + 3u] = vf.w;
        vmin = min(vmin, min(min(vf.x, vf.y), min(vf.z, vf.w)));
        vmax = max(vmax, max(max(vf.x, vf.y), max(vf.z, vf.w)));
    }
    const float span = vmax - vmin;
    const float sc = (span > 1e-30f) ? (span * (1.0f / 15.0f)) : 0.0f;
    const float bi = vmin, inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint4 packed = uint4(0u);
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 4u; ++wi) {
        uint word = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) word |= (uint(clamp(rint((vals[wi * 8u + j] - bi) * inv_sc), 0.0f, 15.0f)) & 0xFu) << (j * 4u);
        packed[wi] = word;
    }
    dst_u4[g] = packed;
    dst_sb[g] = df2_pack_check_sb(sc, bi, bad_count);
}

static inline void df2_v2_store_elem(
    float v, uint m_idx, uint col, uint M, uint N, uint sk, uint split_k, uint out_mode,
    device float* part, device bfloat* y0, device bfloat* y1, device bfloat* y2
) {
    if (split_k > 1u) part[(ulong(sk) * ulong(M) + ulong(m_idx)) * ulong(N) + col] = v;
    else if (out_mode == 1u) {
        const uint off = (col < 1280u) ? col : (col - 1280u);
        ((col < 1280u) ? y0 : y1)[(ulong(off >> 8u) * ulong(M) + ulong(m_idx)) * 256ul + (off & 255u)] = bfloat(v);
    } else if (out_mode == 2u) {
        if (col < 2048u)      y0[ulong(m_idx) * 2048ul + col]          = bfloat(v);
        else if (col < 2304u) y1[ulong(m_idx) * 256ul + (col - 2048u)] = bfloat(v);
        else                  y2[ulong(m_idx) * 256ul + (col - 2304u)] = bfloat(v);
    } else y0[ulong(m_idx) * ulong(N) + col] = bfloat(v);
}

// Unified 2-SG TG=(64,1,1) PACKED_V2 Q4 SwiGLU (BM=8 BN=32 TN=4; BM=16 BN=16 TN=2).
template <uint BM>
kernel void dflash_q4_swiglu_v2(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w_gu [[buffer(1)]],
    device bfloat* y [[buffer(2)]], constant Df2V2GemmParams& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = (BM == 8u) ? 32u : 16u;
    alignas(16) threadgroup half xs[BM * 136u];
    const uint col0 = gid.x * BN, M = min(p.M, BM);
    if (col0 >= p.N || M == 0u || p.K != 2048u || (p.N & 31u) != 0u) return;

    const uint sm = df2_lane_sm(lane), tid = sg * 32u + lane;
    const uint g0 = (BM == 8u) ? (gid.x * 64u + sg * 32u + sm) : ((gid.x >> 1u) * 64u + sg * 32u + ((gid.x & 1u) << 4u) + sm);
    const device uint2* w_row0 = reinterpret_cast<const device uint2*>(w_gu + ulong(g0) * 288ul);
    simdgroup_float8x8 a0, a1, a2, a3;
    df2_v2_kloop<BM, 2u>(x, w_row0, 8u * 144u, 16u * 144u, 24u * 144u, M, 2048u, 0u, 2048u, (gid.x * 128u) & 2047u, true, 6u, xs, sg, lane, a0, a1, a2, a3);

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    df2_v2_store_4acc(st, sg, a0, a1, a2, a3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_idx = (BM == 8u) ? (tid & 7u) : (tid & 15u), c_base = ((BM == 8u) ? (tid >> 3u) : (tid >> 4u)) * 4u;
    if (m_idx < M) {
        const ulong y_row = ulong(m_idx) * ulong(p.N);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint cl = c_base + j, col = col0 + cl;
            if (col < p.N) {
                const uint off = (BM == 8u) ? (cl * 8u + m_idx) : ((m_idx >> 3u) * 128u + (cl >> 3u) * 64u + (cl & 7u) * 8u + (m_idx & 7u));
                y[y_row + col] = q4_bf16_swiglu(st[off], st[256u + off]);
            }
        }
    }
}

template [[host_name("dflash_q4_swiglu_v2_m8")]]  kernel void dflash_q4_swiglu_v2<8u>(const device bfloat*, const device uint32_t*, device bfloat*, constant Df2V2GemmParams&, uint3, uint, uint);
template [[host_name("dflash_q4_swiglu_v2_m16")]] kernel void dflash_q4_swiglu_v2<16u>(const device bfloat*, const device uint32_t*, device bfloat*, constant Df2V2GemmParams&, uint3, uint, uint);

// Unified 2-SG TG=(64,1,1) PACKED_V2 Q4 GEMM (BM=8 BN=64 TN=4; BM=16 BN=32 TN=2).
template <uint BM>
kernel void dflash_q4_v2_gemm(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
    device float* part [[buffer(2)]], device bfloat* y0 [[buffer(3)]],
    device bfloat* y1  [[buffer(4)]], device bfloat* y2 [[buffer(5)]],
    constant Df2V2GemmParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = (BM == 8u) ? 64u : 32u;
    alignas(16) threadgroup half xs[BM * 136u];
    const uint col0 = gid.x * BN, M = min(p.M, BM), sk = gid.y;
    if (col0 >= p.N || M == 0u || p.K == 0u || (p.K & 127u) != 0u || sk >= p.split_k) return;

    const uint k_per = ((p.K / p.split_k) + 127u) & ~127u, k_beg = sk * k_per, k_end = min(p.K, k_beg + k_per);
    const uint r0 = col0 + sg * (BN >> 1u), sm = df2_lane_sm(lane), g0 = min(r0 + sm, p.N - 1u), st2 = p.stride_u32 >> 1u;
    const device uint2* w_row0 = reinterpret_cast<const device uint2*>(w + ulong(g0) * ulong(p.stride_u32));
    const uint s1 = (min(r0 + 8u + sm, p.N - 1u) - g0) * st2;
    const uint s2 = (BM == 8u) ? ((min(r0 + 16u + sm, p.N - 1u) - g0) * st2) : 0u;
    const uint s3 = (BM == 8u) ? ((min(r0 + 24u + sm, p.N - 1u) - g0) * st2) : 0u;

    simdgroup_float8x8 a0, a1, a2, a3;
    df2_v2_kloop<BM, 2u>(x, w_row0, s1, s2, s3, M, p.K, k_beg, k_end, gid.x * 128u, (p.split_k == 1u && p.K == 2048u), p.g_shift, xs, sg, lane, a0, a1, a2, a3);

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    df2_v2_store_4acc(st, sg, a0, a1, a2, a3);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_loc = lane & 7u, c_idx = lane >> 3u;
    constexpr uint MT = (BM == 8u) ? 1u : 2u, NT = (BM == 8u) ? 4u : 2u;
    #pragma clang loop unroll(full)
    for (uint mt = 0u; mt < MT; ++mt) {
        const uint m_idx = mt * 8u + m_loc;
        if (m_idx >= M) continue;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < NT; ++t) {
            #pragma clang loop unroll(full)
            for (uint hc = 0u; hc < 2u; ++hc) {
                const uint ci = c_idx + hc * 4u, col = r0 + t * 8u + ci;
                if (col < p.N) df2_v2_store_elem(st[sg * 256u + mt * 128u + t * 64u + ci * 8u + m_loc], m_idx, col, M, p.N, sk, p.split_k, p.out_mode, part, y0, y1, y2);
            }
        }
    }
}

template [[host_name("dflash_q4_v2_m8_bn64")]]  kernel void dflash_q4_v2_gemm<8u>(const device bfloat*, const device uint32_t*, device float*, device bfloat*, device bfloat*, device bfloat*, constant Df2V2GemmParams&, uint3, uint, uint);
template [[host_name("dflash_q4_v2_m16_bn32")]] kernel void dflash_q4_v2_gemm<16u>(const device bfloat*, const device uint32_t*, device float*, device bfloat*, device bfloat*, device bfloat*, constant Df2V2GemmParams&, uint3, uint, uint);

// Fused QKV (PACKED_V2 Q4_g32) + Per-Head 128-dim 1-Centered Q/K RMSNorm + Full NeoX RoPE!
kernel void dflash_qkv_qkrope_v2_m8(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w_qkv [[buffer(1)]],
    const device bfloat* q_norm [[buffer(2)]], const device bfloat* k_norm [[buffer(3)]],
    const device int* pos_ids [[buffer(4)]], device bfloat* q_out [[buffer(5)]],
    device bfloat* k_out [[buffer(6)]], device bfloat* v_out [[buffer(7)]],
    constant Df2QkvRopeParams& p [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup float smem[8u * 136u];
    const uint head_blk = gid.x, M = min(p.M, 8u);
    if (head_blk >= p.hq + 2u * p.hkv || M == 0u || p.K != 2048u) return;

    const uint st2 = p.stride_u32 >> 1u;
    const device uint2* w_row0 = reinterpret_cast<const device uint2*>(w_qkv + ulong(head_blk * 128u + sg * 32u + df2_lane_sm(lane)) * ulong(p.stride_u32));
    simdgroup_float8x8 a0, a1, a2, a3;
    df2_v2_kloop<8u, 4u>(x, w_row0, 8u * st2, 16u * st2, 24u * st2, M, 2048u, 0u, 2048u, (head_blk * 128u) & 2047u, true, 5u, reinterpret_cast<threadgroup half*>(smem), sg, lane, a0, a1, a2, a3);

    df2_v2_store_4acc(smem, sg, a0, a1, a2, a3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_v = (head_blk >= p.hq + p.hkv), is_k = (!is_v && head_blk >= p.hq);
    const uint h_loc = is_v ? (head_blk - p.hq - p.hkv) : (is_k ? (head_blk - p.hq) : head_blk), n_h = (is_v || is_k) ? p.hkv : p.hq;
    device bfloat* dst_base = is_v ? v_out : (is_k ? k_out : q_out);

    if (is_v) {
        for (uint r = sg; r < M; r += 4u) {
            const ulong o_off = (ulong(r) * ulong(n_h) + ulong(h_loc)) * 128ul;
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) dst_base[o_off + lane + q * 32u] = bfloat(smem[(lane + q * 32u) * 8u + r]);
        }
        return;
    }

    const device bfloat* nw = is_k ? k_norm : q_norm;
    const float nw0a = float(nw[lane]), nw0b = float(nw[lane + 32u]), nw1a = float(nw[lane + 64u]), nw1b = float(nw[lane + 96u]);
    const float freq_a = 1.0f / precise::pow(p.rope_theta, float(2u * lane) / 128.0f);
    const float freq_b = 1.0f / precise::pow(p.rope_theta, float(2u * (lane + 32u)) / 128.0f);

    for (uint r = sg; r < M; r += 4u) {
        const float x0a = float(bfloat(smem[lane * 8u + r])),         x0b = float(bfloat(smem[(lane + 32u) * 8u + r]));
        const float x1a = float(bfloat(smem[(lane + 64u) * 8u + r])), x1b = float(bfloat(smem[(lane + 96u) * 8u + r]));
        const float inv = rsqrt(simd_sum(x0a * x0a + x0b * x0b + x1a * x1a + x1b * x1b) * (1.0f / 128.0f) + p.rms_eps);
        const float nx0a = float(bfloat(x0a * inv * nw0a)), nx0b = float(bfloat(x0b * inv * nw0b));
        const float nx1a = float(bfloat(x1a * inv * nw1a)), nx1b = float(bfloat(x1b * inv * nw1b));
        const int pos = pos_ids[r]; const float pos_f = (pos > 0) ? float(pos) : 0.0f;
        const float ca = precise::cos(pos_f * freq_a), sa = precise::sin(pos_f * freq_a);
        const float cb = precise::cos(pos_f * freq_b), sb = precise::sin(pos_f * freq_b);
        const ulong o_off = (ulong(r) * ulong(n_h) + ulong(h_loc)) * 128ul;
        dst_base[o_off + lane]       = bfloat(nx0a * ca - nx1a * sa); dst_base[o_off + lane + 64u] = bfloat(nx1a * ca + nx0a * sa);
        dst_base[o_off + lane + 32u] = bfloat(nx0b * cb - nx1b * sb); dst_base[o_off + lane + 96u] = bfloat(nx1b * cb + nx0b * sb);
    }
}

// Unified Fused permuted kproj + grouped_conv(side=0) + side=1 dyn write for BM=8 and BM=16.
template <uint BM>
kernel void dflash_kproj_conv_v2(
    const device bfloat* x [[buffer(0)]], const device uint32_t* w_kp [[buffer(1)]],
    const device bfloat* base [[buffer(2)]], device bfloat* dyn_out [[buffer(3)]],
    device bfloat* u_out [[buffer(4)]], constant Df2KprojConvParams& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 16u, BK = 128u, BK_PAD = 136u, TM = BM / 8u;
    alignas(16) threadgroup half xs[BM * BK_PAD];
    const uint M = min(p.M, BM);
    if (gid.x >= 32u || M == 0u || p.hidden_size != 2048u) return;

    const uint sm = df2_lane_sm(lane), sib = df2_lane_sib(lane), tid = sg * 32u + lane, xr0 = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint xm0 = (xr0 < M) ? 0xFFFFFFFFu : 0u, xm1 = ((xr0 + 4u) < M) ? 0xFFFFFFFFu : 0u;
    const uint r0_c = min(xr0, M - 1u), r1_c = min(xr0 + 4u, M - 1u), dx4 = (r1_c - r0_c) * 256u;
    const device uint4* x_s0 = reinterpret_cast<const device uint4*>(x + ulong(r0_c) * 2048ul + xc), *x_base = reinterpret_cast<const device uint4*>(x + xc);
    threadgroup half2* xd0 = reinterpret_cast<threadgroup half2*>(xs + xr0 * BK_PAD + df2_xco(xc));
    const device uint4* w_row = reinterpret_cast<const device uint4*>(w_kp + ulong(gid.x * BN + sg * 8u + sm) * ulong(p.stride_u32));
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k0 = (gid.x * BK) & 2047u;
    for (uint ki = 0u; ki < 2048u; ki += BK) {
        const uint k = (ki + k0) & 2047u;
        if (TM == 1u) df2_xs_load_m8_2sg(x_s0, dx4, k >> 3u, xm0, xm1, xd0);
        else          df2_xs_load_m16_2sg(x_base, 256u, k >> 3u, xr0, M, xd0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint woff = (k >> 5u) + sib, kg = (p.g_shift == 5u) ? woff : ((k >> 6u) + (sib >> 1u));
        const uint4 cw = w_row[woff]; const half2 sb = reinterpret_cast<const device half2*>(w_row + 64u)[kg];
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 4u; ++wi) {
            half2 qp[4]; df2_q4_unpack8_h2(cw[wi], qp[0], qp[1], qp[2], qp[3]);
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) df2_mma_tm_h2<TM>(fma(qp[s], sb.xx, sb.yy), xs + wi * 32u + s * 8u, BK_PAD, acc0, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    simdgroup_store(acc0, st + sg * 64u, 8u, ulong2(0, 0), false);
    if (TM > 1u) simdgroup_store(acc1, st + 128u + sg * 64u, 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gl = tid >> 4u, is_d1 = (tid >> 3u) & 1u, ml = tid & 7u, g = gid.x * 4u + gl, c = gid.x * 64u + tid;
    #pragma clang loop unroll(full)
    for (uint mt = 0u; mt < TM; ++mt) {
        const uint r = mt * 8u + ml;
        if (r < M) dyn_out[ulong(r) * 512ul + 256ul + ulong(is_d1 * 128u + g)] = bfloat(st[mt * 128u + (gl * 4u + 2u + is_d1) * 8u + ml]);
    }
    const float b0 = float(base[c]), b1 = float(base[2048ul + c]);
    for (uint bi = 0u; bi < p.batch; ++bi) {
        float x_prev = 0.0f;
        for (uint pos = 0u; pos < p.block_size; ++pos) {
            const uint r = bi * p.block_size + pos, mt = (TM > 1u) ? (r >> 3u) : 0u, ml_r = r & 7u;
            const float d0 = float(bfloat(st[mt * 128u + gl * 32u + ml_r])), d1 = float(bfloat(st[mt * 128u + (gl * 4u + 1u) * 8u + ml_r]));
            const float xc_v = float(x[ulong(r) * 2048ul + c]);
            u_out[ulong(r) * 2048ul + c] = bfloat((pos > 0u) ? fma(b1 + d1, x_prev, (b0 + d0) * xc_v) : ((b0 + d0) * xc_v));
            x_prev = xc_v;
        }
    }
}

template [[host_name("dflash_kproj_conv_v2_m8")]]  kernel void dflash_kproj_conv_v2<8u>(const device bfloat*, const device uint32_t*, const device bfloat*, device bfloat*, device bfloat*, constant Df2KprojConvParams&, uint3, uint, uint);
template [[host_name("dflash_kproj_conv_v2_m16")]] kernel void dflash_kproj_conv_v2<16u>(const device bfloat*, const device uint32_t*, const device bfloat*, device bfloat*, device bfloat*, constant Df2KprojConvParams&, uint3, uint, uint);
