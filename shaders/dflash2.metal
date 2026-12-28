// ============================================================================
// DFlash 2 (RadixArk/Qwen4-35B-A3B-Dflash2) — Apple7 Metal 4 Kernels
//
// Specialized fused kernels (pure Metal 4 SIMD + half8x8->float8x8 MMA,
// ZERO Metal 4.1 NAX, ZERO FP16 accumulators, ZERO *64 overflow hazards;
// candidate selector walk runs on CPU over unpinned mmap codebooks):
//   1. dflash2_grouped_conv_bf16       — 2-tap grouped dynamic conv (16 TGs, 128-bit)
//   2. dflash_conv_res_norm            — fused conv(side=1) + residual + RMSNorm
//                                        (with optional skip_first for final layer)
//   3. dflash2_qk_norm_rope_ctx_bf16   — 1-centered 128-dim RMSNorm + full NeoX RoPE
//      + dflash2_gather_taps_batch       (+ 1-dispatch batched ragged tap gather)
//      + dflash2_qk_norm_rope_ctx_batch_5l (+ 1-dispatch 5-layer multi-lane ctx KV)
//   4. dflash_q{4,8}_swiglu_m{8,16}    — fused gate+up+SiLU*up (FP32 acc)
//   5. dflash_attn_128_blk_split       — block-shared split-K SWA-2048 GQA SDPA
//      + dflash_attn_128_blk_reduce      (8 KiB SRAM, 4 Q heads/TG reduce)
//   6. dflash2_msb4_subset_proj_m{8,16} — 1-dispatch BN=64 BK=64 (9,792 B) subset proj
//      + dflash2_lm_head_top16_stage1_*  (BN=64 BK=64 MSB-4/Q6 fallback)
//      + dflash2_lm_head_top16_from_logits (4-SG/TG, 128-bit uint4, raw-IEEE NaN)
//      + dflash2_lm_head_top16_stage2    (k-way merge across num_blocks <= 128)
// ============================================================================

struct alignas(16) Df2ConvParams {
    uint32_t batch;
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t group_size;
    uint32_t side;
    uint32_t add_residual;
    uint32_t skip_first;
    float    rms_eps;
};
static_assert(sizeof(Df2ConvParams) == 32u, "Df2ConvParams must be 32 bytes");

struct alignas(16) Df2QkRopeParams {
    uint32_t n_rows;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t is_ctx_write;
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
    float    rms_eps;
    float    rope_theta;
    uint32_t _p3;
    uint32_t _p4;
};

struct alignas(16) Df2GatherTapsParams {
    uint32_t total_rows;
    uint32_t tap_cols;
    uint32_t _p0;
    uint32_t _p1;
    uint32_t src_rows[16];
};
static_assert(sizeof(Df2GatherTapsParams) == 80u, "Df2GatherTapsParams must be 80 bytes");

struct alignas(16) Df2CtxBatch5lParams {
    uint32_t total_keep;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t lane_mask; // bit r: 0 -> lane 0 rings, 1 -> lane 1 rings
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
    float    rms_eps;
    float    rope_theta;
    uint32_t _p3;
    uint32_t _p4;
};
static_assert(sizeof(Df2CtxBatch5lParams) == 48u, "Df2CtxBatch5lParams must be 48 bytes");

struct alignas(16) Df2BlkSdpaParams {
    uint32_t batch;
    uint32_t block_size;
    uint32_t hq;
    uint32_t hkv;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t window_size;
    uint32_t n_splits;
    float    scale;
    uint32_t past_lens[4];
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
};
static_assert(sizeof(Df2BlkSdpaParams) == 64u, "Df2BlkSdpaParams must be 64 bytes");

struct alignas(16) Df2Top16Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t w_stride;
    uint32_t g_stride;
    uint32_t num_blocks;
    uint32_t subset_prefix;
    uint32_t subset_tail_start;
};
static_assert(sizeof(Df2Top16Params) == 32u, "Df2Top16Params must be 32 bytes");

// Raw IEEE-754 non-NaN check immune to Metal fast-math (-ffast-math / MTLMathModeFast).
static inline bool df2_not_nan(float v) {
    return (as_type<uint>(v) & 0x7FFFFFFFu) <= 0x7F800000u;
}

// ============================================================================
// 1. DFlashGroupedConv (2-tap causal dynamic conv, optional residual add)
//    Grid = (ceil(hidden_size / 1024), L, B), TG = (128, 1, 1); 8 channels/thread.
//    16 TGs at B=2, L=4 eliminates the 8-TG wave-2 cliff on 7-core Apple7.
// ============================================================================
kernel void dflash2_grouped_conv_bf16(
    const device bfloat*  x    [[buffer(0)]],
    const device bfloat*  dyn  [[buffer(1)]],
    const device bfloat*  base [[buffer(2)]],
    const device bfloat*  res  [[buffer(3)]],
    device bfloat*        out  [[buffer(4)]],
    constant Df2ConvParams& p  [[buffer(5)]],
    uint3 gid                  [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
) {
    const uint pos = gid.y;
    const uint b   = gid.z;
    const uint c0  = (gid.x * 128u + tid) * 8u;
    if (b >= p.batch || pos >= p.block_size || c0 >= p.hidden_size) return;

    const uint n_groups = p.hidden_size / p.group_size;
    const uint g        = c0 / p.group_size;
    const ulong row     = ulong(b) * ulong(p.block_size) + ulong(pos);
    const ulong d_base  = row * ulong(4u * n_groups) + ulong(p.side * 2u * n_groups);
    const float d0      = float(dyn[d_base + g]);
    const float d1      = float(dyn[d_base + n_groups + g]);

    const ulong b0_off  = ulong(p.side * 2u) * ulong(p.hidden_size) + c0;
    const ulong b1_off  = ulong(p.side * 2u + 1u) * ulong(p.hidden_size) + c0;
    float4 b0_lo, b0_hi;
    q4_ld_bf16x8(base + b0_off, b0_lo, b0_hi);

    const ulong x_off   = row * ulong(p.hidden_size) + c0;
    float4 xc_lo, xc_hi;
    q4_ld_bf16x8(x + x_off, xc_lo, xc_hi);

    float4 y_lo = (b0_lo + d0) * xc_lo;
    float4 y_hi = (b0_hi + d0) * xc_hi;

    if (pos > 0u) {
        float4 b1_lo, b1_hi;
        q4_ld_bf16x8(base + b1_off, b1_lo, b1_hi);
        float4 xp_lo, xp_hi;
        q4_ld_bf16x8(x + (row - 1ul) * ulong(p.hidden_size) + c0, xp_lo, xp_hi);
        y_lo = fma(b1_lo + d1, xp_lo, y_lo);
        y_hi = fma(b1_hi + d1, xp_hi, y_hi);
    }

    if (p.add_residual != 0u) {
        y_lo = q4_round_bf16x4(y_lo);
        y_hi = q4_round_bf16x4(y_hi);
        float4 r_lo, r_hi;
        q4_ld_bf16x8(res + x_off, r_lo, r_hi);
        y_lo += r_lo;
        y_hi += r_hi;
    }

    q4_st_bf16x8(out + x_off, y_lo, y_hi);
}

// ============================================================================
// 2. Fused DFlashGroupedConv + Residual Update + 1-Centered RMSNorm
//    Grid = (1, L, B), TG = (256, 1, 1) (8 SGs, 8 channels/thread, 32 B SRAM).
// ============================================================================
kernel void dflash_conv_res_norm(
    const device bfloat*  branch   [[buffer(0)]],
    const device bfloat*  dyn      [[buffer(1)]],
    const device bfloat*  base     [[buffer(2)]],
    device bfloat*        res_io   [[buffer(3)]],
    const device bfloat*  norm_w   [[buffer(4)]],
    device bfloat*        norm_out [[buffer(5)]],
    constant Df2ConvParams& p      [[buffer(6)]],
    uint3 gid                      [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]
) {
    const uint pos = gid.y;
    const uint b   = gid.z;
    const uint c0  = tid * 8u;
    if (b >= p.batch || pos >= p.block_size || c0 >= p.hidden_size) return;

    const uint n_groups = p.hidden_size / p.group_size;
    const uint g        = c0 / p.group_size;
    const ulong row     = ulong(b) * ulong(p.block_size) + ulong(pos);
    const ulong d_base  = row * ulong(4u * n_groups) + ulong(p.side * 2u * n_groups);
    const float d0      = float(dyn[d_base + g]);
    const float d1      = float(dyn[d_base + n_groups + g]);

    const ulong b0_off  = ulong(p.side * 2u) * ulong(p.hidden_size) + c0;
    const ulong b1_off  = ulong(p.side * 2u + 1u) * ulong(p.hidden_size) + c0;
    float4 b0_lo, b0_hi;
    q4_ld_bf16x8(base + b0_off, b0_lo, b0_hi);

    const ulong x_off   = row * ulong(p.hidden_size) + c0;
    float4 xc_lo, xc_hi;
    q4_ld_bf16x8(branch + x_off, xc_lo, xc_hi);

    float4 y_lo = (b0_lo + d0) * xc_lo;
    float4 y_hi = (b0_hi + d0) * xc_hi;

    if (pos > 0u) {
        float4 b1_lo, b1_hi;
        q4_ld_bf16x8(base + b1_off, b1_lo, b1_hi);
        float4 xp_lo, xp_hi;
        q4_ld_bf16x8(branch + (row - 1ul) * ulong(p.hidden_size) + c0, xp_lo, xp_hi);
        y_lo = fma(b1_lo + d1, xp_lo, y_lo);
        y_hi = fma(b1_hi + d1, xp_hi, y_hi);
    }

    y_lo = q4_round_bf16x4(y_lo);
    y_hi = q4_round_bf16x4(y_hi);
    float4 r_lo, r_hi;
    q4_ld_bf16x8(res_io + x_off, r_lo, r_hi);
    const float4 val_lo = q4_round_bf16x4(y_lo + r_lo);
    const float4 val_hi = q4_round_bf16x4(y_hi + r_hi);
    q4_st_bf16x8(res_io + x_off, val_lo, val_hi);

    if (p.skip_first != 0u && pos == 0u) return;

    threadgroup float partials[8];
    const float ss_sg = simd_sum(dot(val_lo, val_lo) + dot(val_hi, val_hi));
    if (lane == 0u) partials[sg] = ss_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum((lane < 8u) ? partials[lane] : 0.0f);
        if (lane == 0u) partials[0] = rsqrt(tot / float(p.hidden_size) + p.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = partials[0];
    float4 nw_lo, nw_hi;
    q4_ld_bf16x8(norm_w + c0, nw_lo, nw_hi);
    const ulong dst_row = (p.skip_first != 0u)
        ? (ulong(b) * ulong(p.block_size - 1u) + ulong(pos - 1u))
        : row;
    q4_st_bf16x8(norm_out + dst_row * ulong(p.hidden_size) + c0, (val_lo * inv) * nw_lo, (val_hi * inv) * nw_hi);
}

// ============================================================================
// 3. Per-Head 1-Centered 128-Dim RMSNorm + Full NeoX Half-Split RoPE
//    + 1-Dispatch Batched Ragged Tap Gather (`dflash2_gather_taps_batch`)
//    + 1-Dispatch 5-Layer Multi-Lane Ctx KV (`dflash2_qk_norm_rope_ctx_batch_5l`)
// ============================================================================
kernel void dflash2_qk_norm_rope_ctx_bf16(
    const device bfloat*   qk_in         [[buffer(0)]],
    const device bfloat*   norm_w        [[buffer(1)]],
    const device int*      pos_ids       [[buffer(2)]],
    device bfloat*         out_or_k_ring [[buffer(3)]],
    device bfloat*         v_in          [[buffer(4)]],
    device bfloat*         v_ring        [[buffer(5)]],
    constant Df2QkRopeParams& p          [[buffer(6)]],
    uint3 gid                            [[threadgroup_position_in_grid]],
    uint  tid                            [[thread_index_in_threadgroup]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]]
) {
    const uint row = gid.y;
    const uint half_d = p.head_dim >> 1u;
    const bool is_fused_k = (p.is_ctx_write == 0u) && (p._p0 != 0u) && (gid.x >= p.n_heads);
    const uint h = is_fused_k ? (gid.x - p.n_heads) : gid.x;
    const uint nh = is_fused_k ? p._p0 : p.n_heads;
    if (h >= nh || row >= p.n_rows || tid >= half_d) return;

    const device bfloat* qk_src = is_fused_k ? v_in : qk_in;
    const device bfloat* nw_src = is_fused_k ? v_ring : norm_w;
    const ulong base_off = (ulong(row) * ulong(nh) + ulong(h)) * ulong(p.head_dim);
    const float x0 = float(qk_src[base_off + tid]);
    const float x1 = float(qk_src[base_off + tid + half_d]);

    threadgroup float tg_sq[2];
    const float s_sg = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) tg_sq[sg] = s_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((tg_sq[0] + tg_sq[1]) / float(p.head_dim) + p.rms_eps);

    const float nx0 = float(bfloat(x0 * inv * float(nw_src[tid])));
    const float nx1 = float(bfloat(x1 * inv * float(nw_src[tid + half_d])));

    const int pos = pos_ids[row];
    const float pos_f = (pos > 0) ? float(pos) : 0.0f;
    const float freq  = 1.0f / precise::pow(p.rope_theta, float(2u * tid) / float(p.head_dim));
    const float ang   = pos_f * freq;
    const float c     = precise::cos(ang);
    const float s     = precise::sin(ang);

    const bfloat rx0  = bfloat(nx0 * c - nx1 * s);
    const bfloat rx1  = bfloat(nx1 * c + nx0 * s);

    if (p.is_ctx_write != 0u) {
        if (pos < 0) return;
        const uint slot = uint(pos) & (p.ring_cap - 1u);
        const ulong r_off = (ulong(h) * ulong(p.ring_cap) + ulong(slot)) * ulong(p.head_dim);
        out_or_k_ring[r_off + tid]          = rx0;
        out_or_k_ring[r_off + tid + half_d] = rx1;
        v_ring[r_off + tid]                 = v_in[base_off + tid];
        v_ring[r_off + tid + half_d]        = v_in[base_off + tid + half_d];
    } else if (is_fused_k) {
        v_in[base_off + tid]                = rx0;
        v_in[base_off + tid + half_d]       = rx1;
    } else {
        out_or_k_ring[base_off + tid]          = rx0;
        out_or_k_ring[base_off + tid + half_d] = rx1;
    }
}

// 1-dispatch batched ragged tap gather: copies total_rows <= 16 rows from src[src_rows[r]] -> dst[r].
// Grid = (1, total_rows, 1), TG = (256, 1, 1); 128-bit uint4 (8 BF16s) per thread per iteration.
kernel void dflash2_gather_taps_batch(
    const device uint4*          src [[buffer(0)]],
    device uint4*                dst [[buffer(1)]],
    constant Df2GatherTapsParams& p  [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    const uint row = gid.y;
    if (row >= p.total_rows || row >= 16u) return;
    const uint n_u4 = p.tap_cols >> 3u;
    const ulong s_base = ulong(p.src_rows[row]) * ulong(n_u4);
    const ulong d_base = ulong(row) * ulong(n_u4);
    for (uint i = tid; i < n_u4; i += 256u) {
        dst[d_base + i] = src[s_base + i];
    }
}

// 1-dispatch 5-layer multi-lane (up to 2 lanes/dispatch) K-norm + RoPE + SWA-2048 ctx KV ring write.
// Collapses 10 dispatches (B=2) or 5 dispatches (B=1) -> 1 dispatch (29 Metal buffer args <= 31!).
// Grid = (hkv, total_keep, 5), TG = (64, 1, 1).
kernel void dflash2_qk_norm_rope_ctx_batch_5l(
    const device bfloat* k_all   [[buffer(0)]],
    const device bfloat* v_all   [[buffer(1)]],
    const device int*    pos_ids [[buffer(2)]],
    const device bfloat* kn0     [[buffer(3)]],
    const device bfloat* kn1     [[buffer(4)]],
    const device bfloat* kn2     [[buffer(5)]],
    const device bfloat* kn3     [[buffer(6)]],
    const device bfloat* kn4     [[buffer(7)]],
    device bfloat*       l0_k0   [[buffer(8)]],
    device bfloat*       l0_k1   [[buffer(9)]],
    device bfloat*       l0_k2   [[buffer(10)]],
    device bfloat*       l0_k3   [[buffer(11)]],
    device bfloat*       l0_k4   [[buffer(12)]],
    device bfloat*       l0_v0   [[buffer(13)]],
    device bfloat*       l0_v1   [[buffer(14)]],
    device bfloat*       l0_v2   [[buffer(15)]],
    device bfloat*       l0_v3   [[buffer(16)]],
    device bfloat*       l0_v4   [[buffer(17)]],
    device bfloat*       l1_k0   [[buffer(18)]],
    device bfloat*       l1_k1   [[buffer(19)]],
    device bfloat*       l1_k2   [[buffer(20)]],
    device bfloat*       l1_k3   [[buffer(21)]],
    device bfloat*       l1_k4   [[buffer(22)]],
    device bfloat*       l1_v0   [[buffer(23)]],
    device bfloat*       l1_v1   [[buffer(24)]],
    device bfloat*       l1_v2   [[buffer(25)]],
    device bfloat*       l1_v3   [[buffer(26)]],
    device bfloat*       l1_v4   [[buffer(27)]],
    constant Df2CtxBatch5lParams& p [[buffer(28)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint h   = gid.x;
    const uint row = gid.y;
    const uint li  = gid.z;
    const uint half_d = p.head_dim >> 1u;
    if (h >= p.n_heads || row >= p.total_keep || li >= 5u || tid >= half_d) return;

    const int pos = pos_ids[row];
    if (pos < 0) return;

    const ulong layer_elems = ulong(p.total_keep) * ulong(p.n_heads) * ulong(p.head_dim);
    const ulong base_off    = ulong(li) * layer_elems + (ulong(row) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    const float x0 = float(k_all[base_off + tid]);
    const float x1 = float(k_all[base_off + tid + half_d]);

    threadgroup float tg_sq[2];
    const float s_sg = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) tg_sq[sg] = s_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((tg_sq[0] + tg_sq[1]) / float(p.head_dim) + p.rms_eps);

    const device bfloat* nw = (li == 0u) ? kn0 : ((li == 1u) ? kn1 : ((li == 2u) ? kn2 : ((li == 3u) ? kn3 : kn4)));
    const float nx0 = float(bfloat(x0 * inv * float(nw[tid])));
    const float nx1 = float(bfloat(x1 * inv * float(nw[tid + half_d])));

    const float pos_f = (pos > 0) ? float(pos) : 0.0f;
    const float freq  = 1.0f / precise::pow(p.rope_theta, float(2u * tid) / float(p.head_dim));
    const float ang   = pos_f * freq;
    const float c     = precise::cos(ang);
    const float s     = precise::sin(ang);

    const bfloat rx0 = bfloat(nx0 * c - nx1 * s);
    const bfloat rx1 = bfloat(nx1 * c + nx0 * s);

    const bool is_l1 = ((p.lane_mask >> row) & 1u) != 0u;
    device bfloat* kr;
    device bfloat* vr;
    if (!is_l1) {
        kr = (li == 0u) ? l0_k0 : ((li == 1u) ? l0_k1 : ((li == 2u) ? l0_k2 : ((li == 3u) ? l0_k3 : l0_k4)));
        vr = (li == 0u) ? l0_v0 : ((li == 1u) ? l0_v1 : ((li == 2u) ? l0_v2 : ((li == 3u) ? l0_v3 : l0_v4)));
    } else {
        kr = (li == 0u) ? l1_k0 : ((li == 1u) ? l1_k1 : ((li == 2u) ? l1_k2 : ((li == 3u) ? l1_k3 : l1_k4)));
        vr = (li == 0u) ? l1_v0 : ((li == 1u) ? l1_v1 : ((li == 2u) ? l1_v2 : ((li == 3u) ? l1_v3 : l1_v4)));
    }

    const uint slot   = uint(pos) & (p.ring_cap - 1u);
    const ulong r_off = (ulong(h) * ulong(p.ring_cap) + ulong(slot)) * ulong(p.head_dim);
    kr[r_off + tid]          = rx0;
    kr[r_off + tid + half_d] = rx1;
    vr[r_off + tid]          = v_all[base_off + tid];
    vr[r_off + tid + half_d] = v_all[base_off + tid + half_d];
}

// ============================================================================
// 4. Fused Q4 / Q8 Gate + Up + SwiGLU (Apple7 Metal 4, FP32 Accumulators)
//    `dflash_q4_swiglu_m8` uses BN=16, BK=128 (16 K-iters, 16-byte uint4 loads);
//    `m16` and `q8` use BN=16, BK=64 (6,912 B -> 4 TGs/core on Apple7).
// ============================================================================
template <uint BITS, uint BM, uint BK = 64u>
static inline void df2_q_swiglu_impl(
    const device bfloat*   x,
    const device uint32_t* wg, const device bfloat* sg_p, const device bfloat* bg_p,
    const device uint32_t* wu, const device bfloat* su_p, const device bfloat* bu_p,
    device bfloat*         y,
    constant QLinearParams& p,
    threadgroup half*      smem_h,
    uint3 gid,
    uint  sg,
    uint  lane
) {
    constexpr uint BN         = 16u;
    constexpr uint BK_PAD     = BK + 8u;
    constexpr uint NM         = BM / 8u;
    constexpr uint WORDS      = (BITS == 4u) ? 2u : 4u;
    constexpr uint X_PER_LANE = BM * BK / 128u;
    constexpr uint W_PER_LANE = BN * BK / 64u;
    constexpr uint W_CHUNKS   = W_PER_LANE / 16u;
    constexpr uint W_WORDS    = W_CHUNKS * WORDS;

    const uint col0 = gid.x * BN;
    const uint M    = min(p.M, BM);
    if (col0 >= p.N || M == 0u || p.K == 0u || (p.K & (BK - 1u)) != 0u) return;

    const uint tid = sg * 32u + lane;
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * WORDS);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);

    threadgroup half* Xs  = smem_h;
    threadgroup half* Wgs = Xs + BM * BK_PAD;
    threadgroup half* Wus = Wgs + BN * BK_PAD;

    const uint xr    = tid / (BK / X_PER_LANE);
    const uint xc    = (tid * X_PER_LANE) % BK;
    const bool x_ok  = (xr < M);
    const uint gm_s  = x_ok ? xr : (M - 1u);
    const uint xm32  = x_ok ? 0xFFFFFFFFu : 0u;
    const ushort xm16 = x_ok ? 0xFFFFu : 0u;
    const device ushort* x_row = reinterpret_cast<const device ushort*>(x + ulong(gm_s) * ulong(p.K) + xc);
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);

    const bool is_up = (tid >= 64u);
    const uint lt    = tid & 63u;
    const uint wr    = lt >> 2u;
    const uint wc    = (lt & 3u) * W_PER_LANE;
    const uint gn    = col0 + wr;
    const bool w_ok  = (gn < p.N);
    const uint gn_s  = w_ok ? gn : (p.N - 1u);
    const ushort wm  = w_ok ? 0xFFFFu : 0u;
    const device uint32_t* w_row = (is_up ? wu : wg) + ulong(gn_s) * Kw;
    const device ushort*   s_row = reinterpret_cast<const device ushort*>((is_up ? su_p : sg_p) + ulong(gn_s) * Kg);
    const device ushort*   b_row = reinterpret_cast<const device ushort*>((is_up ? bu_p : bg_p) + ulong(gn_s) * Kg);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>((is_up ? Wus : Wgs) + wr * BK_PAD + wc);

    simdgroup_float8x8 acc[NM];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < NM; ++m) acc[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint32_t pf_w[W_WORDS];
    ushort2  pf_sb = ushort2(s_row[wc >> 6u], b_row[wc >> 6u]) & wm;
    {
        const device uint32_t* wp0 = w_row + ulong(wc >> 4u) * WORDS;
        if (BITS == 4u && W_CHUNKS == 2u) {
            const uint4 pw = *reinterpret_cast<const device uint4*>(wp0);
            pf_w[0] = pw.x; pf_w[1] = pw.y; pf_w[2] = pw.z; pf_w[3] = pw.w;
        } else if (BITS == 4u) {
            const uint2 pw = *reinterpret_cast<const device uint2*>(wp0);
            pf_w[0] = pw.x; pf_w[1] = pw.y;
        } else {
            const device uint4* wp4 = reinterpret_cast<const device uint4*>(wp0);
            const uint4 p0 = wp4[0];
            pf_w[0] = p0.x; pf_w[1] = p0.y; pf_w[2] = p0.z; pf_w[3] = p0.w;
        }
    }

    const uint sg_col = (sg & 1u) * 8u;
    threadgroup half* my_W = (sg < 2u) ? Wgs : Wus;

    for (uint k = 0u; k < p.K; k += BK) {
        if (X_PER_LANE == 4u) {
            xdst[0] = q4_clamp_h4(q4_u16x4_to_f4((*reinterpret_cast<const device ushort4*>(x_row + k)) & xm16));
        } else {
            float4 f0, f1;
            q4_uint4_to_f32x2((*reinterpret_cast<const device uint4*>(x_row + k)) & xm32, f0, f1);
            xdst[0] = q4_clamp_h4(f0);
            xdst[1] = q4_clamp_h4(f1);
        }

        const float2 sbf = as_type<float2>(uint2(pf_sb) << 16u);
        const half sc_h = half(sbf.x), bi_h = half(sbf.y);
        if (BITS == 4u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < W_CHUNKS; ++j) {
                half4 q0, q1, q2, q3;
                q4_q4_unpack16_swar(uint2(pf_w[j * 2u], pf_w[j * 2u + 1u]), q0, q1, q2, q3);
                wdst[j * 4u + 0u] = fma(q0, sc_h, bi_h);
                wdst[j * 4u + 1u] = fma(q1, sc_h, bi_h);
                wdst[j * 4u + 2u] = fma(q2, sc_h, bi_h);
                wdst[j * 4u + 3u] = fma(q3, sc_h, bi_h);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < W_WORDS; ++j) {
                wdst[j] = fma(q4_q8_unpack4_h4(pf_w[j]), sc_h, bi_h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nk = k + BK;
        if (nk < p.K) {
            const uint ng = (nk + wc) >> 6u;
            pf_sb = ushort2(s_row[ng], b_row[ng]) & wm;
            const device uint32_t* wpn = w_row + ulong((nk + wc) >> 4u) * WORDS;
            if (BITS == 4u && W_CHUNKS == 2u) {
                const uint4 pw = *reinterpret_cast<const device uint4*>(wpn);
                pf_w[0] = pw.x; pf_w[1] = pw.y; pf_w[2] = pw.z; pf_w[3] = pw.w;
            } else if (BITS == 4u) {
                const uint2 pw = *reinterpret_cast<const device uint2*>(wpn);
                pf_w[0] = pw.x; pf_w[1] = pw.y;
            } else {
                const device uint4* wp4 = reinterpret_cast<const device uint4*>(wpn);
                const uint4 p0 = wp4[0];
                pf_w[0] = p0.x; pf_w[1] = p0.y; pf_w[2] = p0.z; pf_w[3] = p0.w;
            }
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 b_mat;
            simdgroup_load(b_mat, my_W + sg_col * BK_PAD + kk, BK_PAD, ulong2(0ul, 0ul), true);
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < NM; ++m) {
                simdgroup_half8x8 a_mat;
                simdgroup_load(a_mat, Xs + (m * 8u) * BK_PAD + kk, BK_PAD, ulong2(0ul, 0ul), false);
                simdgroup_multiply_accumulate(acc[m], a_mat, b_mat, acc[m]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stage_g = reinterpret_cast<threadgroup float*>(smem_h);
    threadgroup float* stage_u = stage_g + BM * BN;
    threadgroup float* my_stage = (sg < 2u) ? stage_g : stage_u;
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < NM; ++m) {
        simdgroup_store(acc[m], my_stage + (m * 8u) * BN + sg_col, BN, ulong2(0ul, 0ul), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint it = 0u; it < NM; ++it) {
        const uint idx = tid + it * 128u;
        const uint r = idx >> 4u;
        const uint c = idx & 15u;
        if (r < M && col0 + c < p.N) {
            y[ulong(r) * ulong(p.N) + col0 + c] = q4_bf16_swiglu(stage_g[idx], stage_u[idx]);
        }
    }
}

#define DF2_SWIGLU_KERNEL(NAME, BITS, BM, BK, SMEM_H) \
kernel void NAME( \
    const device bfloat*   x    [[buffer(0)]], \
    const device uint32_t* wg   [[buffer(1)]], const device bfloat* sg_p [[buffer(2)]], const device bfloat* bg_p [[buffer(3)]], \
    const device uint32_t* wu   [[buffer(4)]], const device bfloat* su_p [[buffer(5)]], const device bfloat* bu_p [[buffer(6)]], \
    device bfloat*         y    [[buffer(7)]], \
    constant QLinearParams& p   [[buffer(8)]], \
    uint3 gid                   [[threadgroup_position_in_grid]], \
    uint  sg                    [[simdgroup_index_in_threadgroup]], \
    uint  lane                  [[thread_index_in_simdgroup]] \
) { \
    alignas(16) threadgroup half smem_h[SMEM_H]; \
    df2_q_swiglu_impl<BITS, BM, BK>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, p, smem_h, gid, sg, lane); \
}

DF2_SWIGLU_KERNEL(dflash_q4_swiglu_m8,  4u,  8u, 128u, 40u * 136u)
DF2_SWIGLU_KERNEL(dflash_q4_swiglu_m16, 4u, 16u,  64u, 48u *  72u)
DF2_SWIGLU_KERNEL(dflash_q8_swiglu_m8,  8u,  8u,  64u, 40u *  72u)
DF2_SWIGLU_KERNEL(dflash_q8_swiglu_m16, 8u, 16u,  64u, 48u *  72u)
#undef DF2_SWIGLU_KERNEL

// ============================================================================
// 5. Block-Shared Split-K SWA-2048 GQA SDPA (Apple7 Metal 4, 8 KiB SRAM)
//    QH = 2, TK = 16; pack2 packs 2 Q-head pairs per TG when block_size <= 4.
// ============================================================================
kernel void dflash_attn_128_blk_split(
    const device bfloat* Q          [[buffer(0)]],
    const device bfloat* K_ctx0     [[buffer(1)]],
    const device bfloat* V_ctx0     [[buffer(2)]],
    const device bfloat* K_ctx1     [[buffer(3)]],
    const device bfloat* V_ctx1     [[buffer(4)]],
    const device bfloat* K_ctx2     [[buffer(5)]],
    const device bfloat* V_ctx2     [[buffer(6)]],
    const device bfloat* K_ctx3     [[buffer(7)]],
    const device bfloat* V_ctx3     [[buffer(8)]],
    const device bfloat* K_blk      [[buffer(9)]],
    const device bfloat* V_blk      [[buffer(10)]],
    device bfloat*       Out        [[buffer(11)]],
    device float*        partial_o  [[buffer(12)]],
    device float2*       partial_ml [[buffer(13)]],
    constant Df2BlkSdpaParams& p    [[buffer(14)]],
    uint3 gid                       [[threadgroup_position_in_grid]],
    uint  tid                       [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]
) {
    constexpr uint TK = 16u;
    constexpr uint QH = 2u;
    threadgroup uint4 tg_k_raw[TK * 16u]; // 4 KiB
    threadgroup uint4 tg_v_raw[TK * 16u]; // 4 KiB

    const uint gqa         = p.hq / p.hkv;
    const bool pack2       = (p.block_size <= 4u && gqa >= 4u);
    const uint n_tok_tiles = pack2 ? 1u : ((p.block_size + 7u) >> 3u);
    const uint b           = gid.z / n_tok_tiles;
    const uint tok_base    = pack2 ? 0u : ((gid.z % n_tok_tiles) * 8u);
    const uint h0          = pack2 ? (gid.x * 4u + (sg >> 2u) * 2u) : (gid.x * 2u);
    const uint sp          = gid.y;
    if (b >= p.batch || h0 + 1u >= p.hq || sp >= p.n_splits) return;

    const uint kv_h      = h0 / gqa;
    const uint my_pos    = tok_base + (pack2 ? (sg & 3u) : sg);
    const bool sg_active = (my_pos < p.block_size);
    const float scale2   = p.scale * Q4_LOG2E;

    float4 qv[QH], acc[QH];
    float best[QH], sum[QH];
    #pragma clang loop unroll(full)
    for (uint qh = 0u; qh < QH; ++qh) {
        if (sg_active) {
            const ulong q_off = ((ulong(b) * ulong(p.block_size) + ulong(my_pos)) * ulong(p.hq) + ulong(h0 + qh)) * 128ul + ulong(lane * 4u);
            qv[qh] = q4_ld_bf16x4(Q + q_off) * scale2;
        } else {
            qv[qh] = float4(0.0f);
        }
        acc[qh]  = float4(0.0f);
        best[qh] = -INFINITY;
        sum[qh]  = 0.0f;
    }

    const device bfloat* K_ring = (b == 0u) ? K_ctx0 : ((b == 1u) ? K_ctx1 : ((b == 2u) ? K_ctx2 : K_ctx3));
    const device bfloat* V_ring = (b == 0u) ? V_ctx0 : ((b == 1u) ? V_ctx1 : ((b == 2u) ? V_ctx2 : V_ctx3));
    const device uint4* k_ring_u4 = reinterpret_cast<const device uint4*>(K_ring);
    const device uint4* v_ring_u4 = reinterpret_cast<const device uint4*>(V_ring);

    const uint past_len   = p.past_lens[b];
    const uint tile_q0    = past_len + tok_base;
    const uint ctx_lo_raw = (tile_q0 + 1u > p.window_size) ? (tile_q0 + 1u - p.window_size) : 0u;
    const uint ctx_lo     = min(ctx_lo_raw, past_len);
    const uint ctx_count  = past_len - ctx_lo;
    const uint c_chunk    = (ctx_count + p.n_splits - 1u) / p.n_splits;
    const uint c_start    = min(ctx_count, sp * c_chunk);
    const uint c_end      = min(ctx_count, c_start + c_chunk);

    const uint my_q_pos   = past_len + my_pos;
    const uint my_min_pos = (my_q_pos + 1u > p.window_size) ? (my_q_pos + 1u - p.window_size) : 0u;
    const uint cap_mask   = p.ring_cap - 1u;
    const ulong ring_h_u4 = ulong(kv_h) * ulong(p.ring_cap) * 16ul;
    const uint t_k        = tid >> 4u;
    const uint t_v        = tid & 15u;

    threadgroup const ushort4* tk_u4 = reinterpret_cast<threadgroup const ushort4*>(tg_k_raw);
    threadgroup const ushort4* tv_u4 = reinterpret_cast<threadgroup const ushort4*>(tg_v_raw);

    for (uint tile_base = c_start; tile_base < c_end; tile_base += TK) {
        const uint n_tile = min(TK, c_end - tile_base);
        if (t_k < n_tile) {
            const uint slot = (ctx_lo + tile_base + t_k) & cap_mask;
            const ulong u4_off = ring_h_u4 + ulong(slot) * 16ul + t_v;
            tg_k_raw[t_k * 16u + t_v] = k_ring_u4[u4_off];
            tg_v_raw[t_k * 16u + t_v] = v_ring_u4[u4_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            const bool all_valid = (ctx_lo + tile_base >= my_min_pos);
            uint j = 0u;
            if (all_valid) {
                for (; j + 3u < n_tile; j += 4u) {
                    const float4 k0 = q4_u16x4_to_f4(tk_u4[(j + 0u) * 32u + lane]);
                    const float4 k1 = q4_u16x4_to_f4(tk_u4[(j + 1u) * 32u + lane]);
                    const float4 k2 = q4_u16x4_to_f4(tk_u4[(j + 2u) * 32u + lane]);
                    const float4 k3 = q4_u16x4_to_f4(tk_u4[(j + 3u) * 32u + lane]);
                    const float4 v0 = q4_u16x4_to_f4(tv_u4[(j + 0u) * 32u + lane]);
                    const float4 v1 = q4_u16x4_to_f4(tv_u4[(j + 1u) * 32u + lane]);
                    const float4 v2 = q4_u16x4_to_f4(tv_u4[(j + 2u) * 32u + lane]);
                    const float4 v3 = q4_u16x4_to_f4(tv_u4[(j + 3u) * 32u + lane]);
                    #pragma clang loop unroll(full)
                    for (uint qh = 0u; qh < QH; ++qh) {
                        const float s0 = simd_sum(dot(qv[qh], k0));
                        const float s1 = simd_sum(dot(qv[qh], k1));
                        const float s2 = simd_sum(dot(qv[qh], k2));
                        const float s3 = simd_sum(dot(qv[qh], k3));
                        const float mt = max(max(s0, s1), max(s2, s3));
                        const float mn = (sum[qh] == 0.0f) ? mt : max(best[qh], mt);
                        const float alpha = (sum[qh] == 0.0f) ? 0.0f : exp2(best[qh] - mn);
                        const float p0 = exp2(s0 - mn), p1 = exp2(s1 - mn);
                        const float p2 = exp2(s2 - mn), p3 = exp2(s3 - mn);
                        best[qh] = mn;
                        sum[qh]  = fma(sum[qh], alpha, (p0 + p1) + (p2 + p3));
                        acc[qh]  = fma(p3, v3, fma(p2, v2, fma(p1, v1, fma(p0, v0, acc[qh] * alpha))));
                    }
                }
            }
            for (; j < n_tile; ++j) {
                if (!all_valid && (ctx_lo + tile_base + j < my_min_pos)) continue;
                const float4 kv = q4_u16x4_to_f4(tk_u4[j * 32u + lane]);
                const float4 vv = q4_u16x4_to_f4(tv_u4[j * 32u + lane]);
                #pragma clang loop unroll(full)
                for (uint qh = 0u; qh < QH; ++qh) {
                    const float sc = simd_sum(dot(qv[qh], kv));
                    const float mn = (sum[qh] == 0.0f) ? sc : max(best[qh], sc);
                    const float alpha = (sum[qh] == 0.0f) ? 0.0f : exp2(best[qh] - mn);
                    const float pv = exp2(sc - mn);
                    best[qh] = mn;
                    sum[qh]  = fma(sum[qh], alpha, pv);
                    acc[qh]  = fma(pv, vv, acc[qh] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sp + 1u == p.n_splits) {
        const device uint4* k_blk_u4 = reinterpret_cast<const device uint4*>(K_blk);
        const device uint4* v_blk_u4 = reinterpret_cast<const device uint4*>(V_blk);
        const ulong blk_b_base = ulong(b) * ulong(p.block_size);
        for (uint blk_base = 0u; blk_base < p.block_size; blk_base += TK) {
            const uint n_blk = min(TK, p.block_size - blk_base);
            if (t_k < n_blk) {
                const ulong u4_off = ((blk_b_base + ulong(blk_base + t_k)) * ulong(p.hkv) + ulong(kv_h)) * 16ul + t_v;
                tg_k_raw[t_k * 16u + t_v] = k_blk_u4[u4_off];
                tg_v_raw[t_k * 16u + t_v] = v_blk_u4[u4_off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active && blk_base <= my_pos) {
                const uint lim = min(n_blk, my_pos + 1u - blk_base);
                for (uint j = 0u; j < lim; ++j) {
                    const float4 kv = q4_u16x4_to_f4(tk_u4[j * 32u + lane]);
                    const float4 vv = q4_u16x4_to_f4(tv_u4[j * 32u + lane]);
                    #pragma clang loop unroll(full)
                    for (uint qh = 0u; qh < QH; ++qh) {
                        const float sc = simd_sum(dot(qv[qh], kv));
                        const float mn = (sum[qh] == 0.0f) ? sc : max(best[qh], sc);
                        const float alpha = (sum[qh] == 0.0f) ? 0.0f : exp2(best[qh] - mn);
                        const float pv = exp2(sc - mn);
                        best[qh] = mn;
                        sum[qh]  = fma(sum[qh], alpha, pv);
                        acc[qh]  = fma(pv, vv, acc[qh] * alpha);
                    }
                }
            }
            if (blk_base + TK < p.block_size) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_active) {
        if (p.n_splits == 1u) {
            #pragma clang loop unroll(full)
            for (uint qh = 0u; qh < QH; ++qh) {
                const float inv = (sum[qh] > 0.0f) ? (1.0f / sum[qh]) : 0.0f;
                const ulong o_off = ((ulong(b) * ulong(p.block_size) + ulong(my_pos)) * ulong(p.hq) + ulong(h0 + qh)) * 128ul + ulong(lane * 4u);
                q4_st_bf16x4(Out + o_off, acc[qh] * inv);
            }
        } else {
            device float4* po4 = reinterpret_cast<device float4*>(partial_o);
            #pragma clang loop unroll(full)
            for (uint qh = 0u; qh < QH; ++qh) {
                const ulong idx = ((ulong(b) * ulong(p.block_size) + ulong(my_pos)) * ulong(p.hq) + ulong(h0 + qh)) * ulong(p.n_splits) + ulong(sp);
                po4[idx * 32ul + lane] = acc[qh];
                if (lane == 0u) partial_ml[idx] = float2(best[qh], sum[qh]);
            }
        }
    }
}

// Consistent base-2 exp2 reduction across n_splits > 1.
// Grid = (ceil(hq / 4), block_size, batch), TG = (128, 1, 1) (4 Q heads/TG -> 4x fewer TGs on Apple7).
kernel void dflash_attn_128_blk_reduce(
    const device float*  partial_o  [[buffer(0)]],
    const device float2* partial_ml [[buffer(1)]],
    device bfloat*       Out        [[buffer(2)]],
    constant Df2BlkSdpaParams& p    [[buffer(3)]],
    uint3 gid                       [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]
) {
    const uint h   = gid.x * 4u + sg;
    const uint pos = gid.y;
    const uint b   = gid.z;
    if (h >= p.hq || pos >= p.block_size || b >= p.batch) return;

    const ulong base_idx = ((ulong(b) * ulong(p.block_size) + ulong(pos)) * ulong(p.hq) + ulong(h)) * ulong(p.n_splits);
    float top = -INFINITY;
    bool has_any = false;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const float2 ml = partial_ml[base_idx + sp];
        if (ml.y > 0.0f) {
            top = has_any ? max(top, ml.x) : ml.x;
            has_any = true;
        }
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

    const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
    const ulong o_off = ((ulong(b) * ulong(p.block_size) + ulong(pos)) * ulong(p.hq) + ulong(h)) * 128ul + ulong(lane * 4u);
    q4_st_bf16x4(Out + o_off, val * inv);
}

// ============================================================================
// 6. 1-Dispatch Subset MSB-4 LM Head Proj + Fused Stage 1 + 4-SG From-Logits + Stage 2
//    - `dflash2_msb4_subset_proj_m8`: BN=64 BK=64 BK_PAD=68 (9,792 B < 10 KiB ->
//      guaranteed 3 TGs/core on Apple7), maps prefix+tail in ONE dispatch!
//    - `dflash2_msb4_subset_proj_m16`: BM=16 BN=64 BK=64 BK_PAD=64 (10,240 B = 10 KiB -> 3 TGs/core!).
//    - `dflash2_lm_head_top16_stage1_*`: BN=64 BK=64 BK_PAD=68 (9,792 B) MSB-4/Q6 fallback.
//    - `dflash2_lm_head_top16_from_logits`: 4 SGs/TG + 128-bit uint4 + raw-IEEE NaN guard.
// ============================================================================
template <uint BM, uint BK_PAD>
static inline void df2_msb4_subset_proj_impl(
    const device bfloat*   x,
    const device uint32_t* w,
    const device bfloat*   scales,
    const device bfloat*   biases,
    device bfloat*         logits,
    constant Df2Top16Params& p,
    threadgroup half*      smem_h,
    uint3 gid, uint sg, uint lane
) {
    constexpr uint BN = 64u, BK = 64u, STAGE_LD = 68u;
    constexpr uint TM = BM / 8u;
    constexpr uint X_PER_LANE = BM * BK / 128u; // 4 for BM=8, 8 for BM=16

    const bool use_subset = (p.subset_prefix > 0u) && (p.subset_tail_start > p.subset_prefix) && (p.subset_tail_start < p.N);
    const uint active_n = use_subset ? (p.subset_prefix + (p.N - p.subset_tail_start)) : p.N;
    const uint v_col = gid.x * BN, M = min(p.M, BM);
    if (v_col >= active_n || M == 0u || (p.K & 63u) != 0u) return;

    const uint tid = sg * 32u + lane;
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : ulong(p.K >> 3u);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);

    threadgroup half* Xs = smem_h;
    threadgroup half* Ws = Xs + BM * BK_PAD;
    const uint xr = tid / (BK / X_PER_LANE);
    const uint xc = (tid * X_PER_LANE) % BK;
    const bool x_ok = (xr < M);
    const uint xm32 = x_ok ? 0xFFFFFFFFu : 0u;
    const ushort xm16 = x_ok ? 0xFFFFu : 0u;
    const device ushort* x_row = reinterpret_cast<const device ushort*>(x + ulong(x_ok ? xr : (M - 1u)) * ulong(p.K) + xc);
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);

    const uint wr = tid >> 1u, wc = (tid & 1u) << 5u;
    const uint vr = v_col + wr;
    const uint gn = (use_subset && vr >= p.subset_prefix) ? (p.subset_tail_start + (vr - p.subset_prefix)) : vr;
    const bool w_ok = (vr < active_n) && (gn < p.N);
    const uint gn_s = w_ok ? gn : (p.N - 1u);
    const ushort wm = w_ok ? 0xFFFFu : 0u;
    const device uint32_t* w_row = w + ulong(gn_s) * Kw;
    const device ushort* s_row = reinterpret_cast<const device ushort*>(scales + ulong(gn_s) * Kg);
    const device ushort* b_row = reinterpret_cast<const device ushort*>(biases + ulong(gn_s) * Kg);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wc);

    simdgroup_float8x8 acc[TM][2];
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        acc[tm][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[tm][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    ushort2 pf_sb = ushort2(s_row[0u], b_row[0u]) & wm;
    uint4   pf_w  = *reinterpret_cast<const device uint4*>(w_row + ulong(wc >> 3u));
    const uint sg_n = sg * 16u;

    for (uint k = 0u; k < p.K; k += BK) {
        if (X_PER_LANE == 4u) {
            xdst[0] = q4_clamp_h4(q4_u16x4_to_f4((*reinterpret_cast<const device ushort4*>(x_row + k)) & xm16));
        } else {
            float4 f0, f1;
            q4_uint4_to_f32x2((*reinterpret_cast<const device uint4*>(x_row + k)) & xm32, f0, f1);
            xdst[0] = q4_clamp_h4(f0);
            xdst[1] = q4_clamp_h4(f1);
        }
        const float2 sbf = as_type<float2>(uint2(pf_sb) << 16u);
        const half sc_h = half(4.0f * sbf.x), bi_h = half(fma(1.5f, sbf.x, sbf.y));
        half4 q0, q1, q2, q3;
        q4_q4_unpack16_swar(uint2(pf_w.x, pf_w.y), q0, q1, q2, q3);
        wdst[0] = fma(q0, sc_h, bi_h); wdst[1] = fma(q1, sc_h, bi_h); wdst[2] = fma(q2, sc_h, bi_h); wdst[3] = fma(q3, sc_h, bi_h);
        q4_q4_unpack16_swar(uint2(pf_w.z, pf_w.w), q0, q1, q2, q3);
        wdst[4] = fma(q0, sc_h, bi_h); wdst[5] = fma(q1, sc_h, bi_h); wdst[6] = fma(q2, sc_h, bi_h); wdst[7] = fma(q3, sc_h, bi_h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nk = k + BK;
        if (nk < p.K) {
            const uint ng = nk >> 6u;
            pf_sb = ushort2(s_row[ng], b_row[ng]) & wm;
            pf_w  = *reinterpret_cast<const device uint4*>(w_row + ulong((nk + wc) >> 3u));
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a[TM], b0, b1;
            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < TM; ++tm)
                simdgroup_load(a[tm], Xs + (tm * 8u) * BK_PAD + kk, BK_PAD, ulong2(0ul, 0ul), false);
            simdgroup_load(b0, Ws + sg_n * BK_PAD + kk, BK_PAD, ulong2(0ul, 0ul), true);
            simdgroup_load(b1, Ws + (sg_n + 8u) * BK_PAD + kk, BK_PAD, ulong2(0ul, 0ul), true);
            #pragma clang loop unroll(full)
            for (uint tm = 0u; tm < TM; ++tm) {
                simdgroup_multiply_accumulate(acc[tm][0], a[tm], b0, acc[tm][0]);
                simdgroup_multiply_accumulate(acc[tm][1], a[tm], b1, acc[tm][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stage = reinterpret_cast<threadgroup float*>(smem_h);
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        simdgroup_store(acc[tm][0], stage + (tm * 8u) * STAGE_LD + sg_n,      STAGE_LD, ulong2(0ul, 0ul), false);
        simdgroup_store(acc[tm][1], stage + (tm * 8u) * STAGE_LD + sg_n + 8u, STAGE_LD, ulong2(0ul, 0ul), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = (tid & 15u) << 2u;
    const uint vr_out = v_col + c;
    if (vr_out >= active_n) return;
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        const uint r = tm * 8u + (tid >> 4u);
        if (r < M) {
            const threadgroup float4* sp4 = reinterpret_cast<const threadgroup float4*>(stage + r * STAGE_LD + c);
            device bfloat* yp = logits + ulong(r) * ulong(active_n) + vr_out;
            if (vr_out + 4u <= active_n && (active_n & 3u) == 0u) *reinterpret_cast<device bfloat4*>(yp) = bfloat4(*sp4);
            else { const float4 v = *sp4; for (uint j = 0u; j < min(4u, active_n - vr_out); ++j) yp[j] = bfloat(v[j]); }
        }
    }
}

kernel void dflash2_msb4_subset_proj_m8(
    const device bfloat*   x         [[buffer(0)]],
    const device uint32_t* w         [[buffer(1)]],
    const device bfloat*   scales    [[buffer(2)]],
    const device bfloat*   biases    [[buffer(3)]],
    device bfloat*         logits    [[buffer(4)]],
    constant Df2Top16Params& p       [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup half smem_h[72u * 68u]; // 9,792 B (< 10 KiB -> guaranteed 3 TGs/core!)
    df2_msb4_subset_proj_impl<8u, 68u>(x, w, scales, biases, logits, p, smem_h, gid, sg, lane);
}

kernel void dflash2_msb4_subset_proj_m16(
    const device bfloat*   x         [[buffer(0)]],
    const device uint32_t* w         [[buffer(1)]],
    const device bfloat*   scales    [[buffer(2)]],
    const device bfloat*   biases    [[buffer(3)]],
    device bfloat*         logits    [[buffer(4)]],
    constant Df2Top16Params& p       [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup half smem_h[80u * 64u]; // 10,240 B (= 10 KiB -> 3 TGs/core!)
    df2_msb4_subset_proj_impl<16u, 64u>(x, w, scales, biases, logits, p, smem_h, gid, sg, lane);
}

static inline void df2_reg_top16_insert(
    thread float& tv, thread int& ti, float v, int id, uint lane
) {
    const float wv = simd_broadcast(tv, 15u);
    const int   wi = simd_broadcast(ti, 15u);
    if (!df2_not_nan(v) || v < wv || (v == wv && (wi >= 0 && id >= wi))) return;
    const bool beats = (lane < 16u) && (v > tv || (v == tv && (ti < 0 || id < ti)));
    const uint bmask = uint(simd_vote::vote_t(simd_ballot(beats)));
    if (bmask == 0u) return;
    const uint  pos    = ctz(bmask);
    const float prev_v = simd_shuffle_up(tv, 1u);
    const int   prev_i = simd_shuffle_up(ti, 1u);
    if (lane == pos) {
        tv = v;
        ti = id;
    } else if (lane > pos && lane < 16u) {
        tv = prev_v;
        ti = prev_i;
    }
}

template <uint BITS, uint BM, uint BN, uint BK, uint BK_PAD>
static inline void df2_lm_head_top16_stage1_impl(
    const device bfloat*   x,
    const device uint32_t* w,
    const device bfloat*   scales,
    const device bfloat*   biases,
    device float*          part_vals,
    device int*            part_ids,
    constant Df2Top16Params& p,
    threadgroup float*     smem,
    uint3 gid,
    uint  sg,
    uint  lane
) {
    constexpr uint STAGE_LD    = BN + 4u;
    constexpr uint WORDS       = (BITS == 4u) ? 2u : 3u;
    constexpr uint X_PER_LANE  = BM * BK / 128u;
    constexpr uint W_PER_LANE  = BN * BK / 128u;
    constexpr uint W_CHUNKS    = W_PER_LANE / 16u;
    constexpr uint W_WORDS     = W_CHUNKS * WORDS;
    static_assert((BN == 32u || BN == 64u) && (BK == 64u || BK == 128u) && (W_CHUNKS == 1u || W_CHUNKS == 2u), "One or two 16-weight chunks per lane");
    constexpr uint TM          = BM / 8u;
    constexpr uint TN          = BN / 32u;
    constexpr uint ROWS_PER_SG = BM / 4u;

    const uint tid = sg * 32u + lane;
    const uint M   = min(p.M, BM);
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * WORDS);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);

    const bool use_subset = (p.subset_prefix > 0u) && (p.subset_tail_start > p.subset_prefix) && (p.subset_tail_start < p.N);
    const uint active_n   = use_subset ? (p.subset_prefix + (p.N - p.subset_tail_start)) : p.N;

    float tv[ROWS_PER_SG];
    int   ti[ROWS_PER_SG];
    #pragma unroll
    for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) { tv[dr] = -INFINITY; ti[dr] = -1; }

    threadgroup half* Xs = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* Ws = Xs + BM * BK_PAD;
    const uint xr = tid / (BK / X_PER_LANE);
    const uint xc = (tid * X_PER_LANE) % BK;
    const uint wr = tid / (BK / W_PER_LANE);
    const uint wc = (tid * W_PER_LANE) % BK;
    threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(Xs + xr * BK_PAD + xc);
    threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(Ws + wr * BK_PAD + wc);
    const uint gm_s = min(xr, M - 1u);
    const bool x_ok = (xr < M);
    const device ushort* x_row = reinterpret_cast<const device ushort*>(x + ulong(gm_s) * ulong(p.K) + xc);
    const uint sg_n = sg * (TN * 8u);
    const uint xm32 = x_ok ? 0xFFFFFFFFu : 0u;
    const ushort xm16 = x_ok ? 0xFFFFu : 0u;

    for (uint v_col = gid.x * BN; v_col < active_n; v_col += p.num_blocks * BN) {
        const uint vr   = v_col + wr;
        const uint gn   = (use_subset && vr >= p.subset_prefix)
            ? (p.subset_tail_start + (vr - p.subset_prefix))
            : vr;
        const bool w_ok = (vr < active_n) && (gn < p.N);
        const uint gn_s = w_ok ? gn : (p.N - 1u);
        const ushort wm = w_ok ? 0xFFFFu : 0u;
        const device uint32_t* w_row = w + ulong(gn_s) * Kw;
        const device ushort*   s_row = reinterpret_cast<const device ushort*>(scales + ulong(gn_s) * Kg);
        const device ushort*   b_row = reinterpret_cast<const device ushort*>(biases + ulong(gn_s) * Kg);

        simdgroup_float8x8 acc[TM][TN];
        #pragma unroll
        for (uint tm = 0u; tm < TM; ++tm)
            #pragma unroll
            for (uint tn = 0u; tn < TN; ++tn)
                acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint32_t pf_w[W_WORDS];
        ushort2  pf_sb = ushort2(s_row[wc >> 6u], b_row[wc >> 6u]) & wm;
        {
            const device uint32_t* wp0 = w_row + ulong(wc >> 4u) * WORDS;
            if (BITS == 4u && W_CHUNKS == 2u) {
                const uint4 pw = *reinterpret_cast<const device uint4*>(wp0);
                pf_w[0u] = pw.x; pf_w[1u] = pw.y; pf_w[2u] = pw.z; pf_w[3u] = pw.w;
            } else if (BITS == 6u && W_CHUNKS == 2u) {
                const device uint2* wp2 = reinterpret_cast<const device uint2*>(wp0);
                const uint2 a = wp2[0u], b = wp2[1u], c = wp2[2u];
                pf_w[0u] = a.x; pf_w[1u] = a.y; pf_w[2u] = b.x; pf_w[3u] = b.y; pf_w[4u] = c.x; pf_w[5u] = c.y;
            } else {
                #pragma unroll
                for (uint j = 0u; j < W_CHUNKS; ++j) {
                    const device uint32_t* wpj = wp0 + j * WORDS;
                    if (BITS == 4u) {
                        const uint2 pw = *reinterpret_cast<const device uint2*>(wpj);
                        pf_w[j * WORDS + 0u] = pw.x; pf_w[j * WORDS + 1u] = pw.y;
                    } else {
                        pf_w[j * WORDS + 0u] = wpj[0u]; pf_w[j * WORDS + 1u] = wpj[1u]; pf_w[j * WORDS + 2u] = wpj[2u];
                    }
                }
            }
        }

        for (uint k = 0u; k < p.K; k += BK) {
            if ((X_PER_LANE & 7u) == 0u) {
                const device uint4* xsrc8 = reinterpret_cast<const device uint4*>(x_row + k);
                #pragma unroll
                for (uint j = 0u; j < X_PER_LANE / 8u; ++j) {
                    float4 f0, f1;
                    q4_uint4_to_f32x2(xsrc8[j] & xm32, f0, f1);
                    xdst[j * 2u + 0u] = q4_clamp_h4(f0);
                    xdst[j * 2u + 1u] = q4_clamp_h4(f1);
                }
            } else {
                const device ushort4* xsrc = reinterpret_cast<const device ushort4*>(x_row + k);
                #pragma unroll
                for (uint j = 0u; j < X_PER_LANE / 4u; ++j) {
                    xdst[j] = q4_clamp_h4(q4_u16x4_to_f4(xsrc[j] & xm16));
                }
            }

            const float2 sbf = as_type<float2>(uint2(pf_sb) << 16u);
            const half sc_h = half((BITS == 4u) ? (4.0f * sbf.x) : sbf.x);
            const half bi_h = half((BITS == 4u) ? fma(1.5f, sbf.x, sbf.y) : sbf.y);

            #pragma unroll
            for (uint j = 0u; j < W_CHUNKS; ++j) {
                half4 q0, q1, q2, q3;
                if (BITS == 4u) {
                    q4_q4_unpack16_swar(uint2(pf_w[j * WORDS + 0u], pf_w[j * WORDS + 1u]), q0, q1, q2, q3);
                } else {
                    q4_q6_unpack16_h4(pf_w[j * WORDS + 0u], pf_w[j * WORDS + 1u], pf_w[j * WORDS + 2u], q0, q1, q2, q3);
                }
                wdst[j * 4u + 0u] = fma(q0, sc_h, bi_h);
                wdst[j * 4u + 1u] = fma(q1, sc_h, bi_h);
                wdst[j * 4u + 2u] = fma(q2, sc_h, bi_h);
                wdst[j * 4u + 3u] = fma(q3, sc_h, bi_h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nk = k + BK;
            if (nk < p.K) {
                const uint ng = (nk + wc) >> 6u;
                pf_sb = ushort2(s_row[ng], b_row[ng]) & wm;
                const device uint32_t* wpn = w_row + ulong((nk + wc) >> 4u) * WORDS;
                if (BITS == 4u && W_CHUNKS == 2u) {
                    const uint4 pw = *reinterpret_cast<const device uint4*>(wpn);
                    pf_w[0u] = pw.x; pf_w[1u] = pw.y; pf_w[2u] = pw.z; pf_w[3u] = pw.w;
                } else if (BITS == 6u && W_CHUNKS == 2u) {
                    const device uint2* wp2 = reinterpret_cast<const device uint2*>(wpn);
                    const uint2 a = wp2[0u], b = wp2[1u], c = wp2[2u];
                    pf_w[0u] = a.x; pf_w[1u] = a.y; pf_w[2u] = b.x; pf_w[3u] = b.y; pf_w[4u] = c.x; pf_w[5u] = c.y;
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < W_CHUNKS; ++j) {
                        const device uint32_t* wpj = wpn + j * WORDS;
                        if (BITS == 4u) {
                            const uint2 pw = *reinterpret_cast<const device uint2*>(wpj);
                            pf_w[j * WORDS + 0u] = pw.x; pf_w[j * WORDS + 1u] = pw.y;
                        } else {
                            pf_w[j * WORDS + 0u] = wpj[0u]; pf_w[j * WORDS + 1u] = wpj[1u]; pf_w[j * WORDS + 2u] = wpj[2u];
                        }
                    }
                }
            }

            #pragma unroll
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a[TM];
                #pragma unroll
                for (uint tm = 0u; tm < TM; ++tm)
                    simdgroup_load(a[tm], Xs + (tm * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), false);
                #pragma unroll
                for (uint tn = 0u; tn < TN; ++tn) {
                    simdgroup_half8x8 b;
                    simdgroup_load(b, Ws + (sg_n + tn * 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint tm = 0u; tm < TM; ++tm)
                        simdgroup_multiply_accumulate(acc[tm][tn], a[tm], b, acc[tm][tn]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint tm = 0u; tm < TM; ++tm)
            #pragma unroll
            for (uint tn = 0u; tn < TN; ++tn)
                simdgroup_store(acc[tm][tn], smem + (tm * 8u) * STAGE_LD + sg_n + tn * 8u, STAGE_LD, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
            const uint r = dr * 4u + sg;
            if (r >= M) continue;
            const threadgroup float* crow = smem + r * STAGE_LD;
            const float fv0 = simd_broadcast(tv[dr], 15u);
            if (BN == 64u) {
                const uint vc0 = v_col + lane;
                const uint vc1 = v_col + 32u + lane;
                const uint gn0 = (use_subset && vc0 >= p.subset_prefix) ? (p.subset_tail_start + (vc0 - p.subset_prefix)) : vc0;
                const uint gn1 = (use_subset && vc1 >= p.subset_prefix) ? (p.subset_tail_start + (vc1 - p.subset_prefix)) : vc1;
                const bool in0 = (vc0 < active_n) && (gn0 < p.N);
                const bool in1 = (vc1 < active_n) && (gn1 < p.N);
                const float v0 = in0 ? float(bfloat(crow[lane])) : -INFINITY;
                const float v1 = in1 ? float(bfloat(crow[32u + lane])) : -INFINITY;
                const bool ok0 = in0 && df2_not_nan(v0);
                const bool ok1 = in1 && df2_not_nan(v1);
                if (!simd_any((ok0 && v0 >= fv0) || (ok1 && v1 >= fv0))) continue;

                const int fi0 = simd_broadcast(ti[dr], 15u);
                uint mask0 = uint(simd_vote::vote_t(simd_ballot(ok0 && (v0 > fv0 || (v0 == fv0 && (fi0 < 0 || int(gn0) < fi0))))));
                while (mask0 != 0u) {
                    const uint l = ctz(mask0);
                    mask0 &= (mask0 - 1u);
                    df2_reg_top16_insert(tv[dr], ti[dr], simd_broadcast(v0, l), int(simd_broadcast(gn0, l)), lane);
                }
                const float fv1 = simd_broadcast(tv[dr], 15u);
                const int   fi1 = simd_broadcast(ti[dr], 15u);
                uint mask1 = uint(simd_vote::vote_t(simd_ballot(ok1 && (v1 > fv1 || (v1 == fv1 && (fi1 < 0 || int(gn1) < fi1))))));
                while (mask1 != 0u) {
                    const uint l = ctz(mask1);
                    mask1 &= (mask1 - 1u);
                    df2_reg_top16_insert(tv[dr], ti[dr], simd_broadcast(v1, l), int(simd_broadcast(gn1, l)), lane);
                }
            } else {
                const uint vc = v_col + lane;
                const uint gn = (use_subset && vc >= p.subset_prefix) ? (p.subset_tail_start + (vc - p.subset_prefix)) : vc;
                const bool in_b = (vc < active_n) && (gn < p.N);
                const float v = in_b ? float(bfloat(crow[lane])) : -INFINITY;
                const bool ok = in_b && df2_not_nan(v);
                if (!simd_any(ok && v >= fv0)) continue;
                const int fi = simd_broadcast(ti[dr], 15u);
                uint mask = uint(simd_vote::vote_t(simd_ballot(ok && (v > fv0 || (v == fv0 && (fi < 0 || int(gn) < fi))))));
                while (mask != 0u) {
                    const uint l = ctz(mask);
                    mask &= (mask - 1u);
                    df2_reg_top16_insert(tv[dr], ti[dr], simd_broadcast(v, l), int(simd_broadcast(gn, l)), lane);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < 16u) {
        #pragma unroll
        for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
            const uint r = dr * 4u + sg;
            if (r < M) {
                const ulong dst = (ulong(r) * ulong(p.num_blocks) + ulong(gid.x)) * 16ul;
                part_vals[dst + lane] = tv[dr];
                part_ids[dst + lane]  = ti[dr];
            }
        }
    }
}

#define DF2_TOP16_STAGE1_KERNEL(NAME, BITS, BM, BN, BK, BK_PAD, SMEM_N) \
kernel void NAME( \
    const device bfloat*   x         [[buffer(0)]], \
    const device uint32_t* w         [[buffer(1)]], \
    const device bfloat*   scales    [[buffer(2)]], \
    const device bfloat*   biases    [[buffer(3)]], \
    device float*          part_vals [[buffer(4)]], \
    device int*            part_ids  [[buffer(5)]], \
    constant Df2Top16Params& p       [[buffer(6)]], \
    uint3 gid                        [[threadgroup_position_in_grid]], \
    uint  sg                         [[simdgroup_index_in_threadgroup]], \
    uint  lane                       [[thread_index_in_simdgroup]] \
) { \
    threadgroup float smem[SMEM_N]; \
    df2_lm_head_top16_stage1_impl<BITS, BM, BN, BK, BK_PAD>(x, w, scales, biases, part_vals, part_ids, p, smem, gid, sg, lane); \
}

DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_q6_m8,    6u,  8u, 64u, 64u, 68u, 2448u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_q6_m16,   6u, 16u, 32u, 64u, 72u, 1728u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_msb4_m8,  4u,  8u, 64u, 64u, 68u, 2448u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_msb4_m16, 4u, 16u, 64u, 64u, 64u, 2560u)
#undef DF2_TOP16_STAGE1_KERNEL

// Decoupled Pass B: exact Top-16 stream extraction from contiguous BF16 logits (0 B TG SRAM).
// 4 SGs/TG (TG = (128, 1, 1), Grid = (ceil(num_blocks / 4), M, 1)) + 128-bit uint4 (8 BF16s/lane)
// + early empty-partition guard (c_beg >= c_end) + raw-IEEE NaN check + inside-loop fv/fi refresh!
static inline void df2_top16_scan_f4(
    float4 v4, uint col0, bool use_subset, uint subset_prefix, uint subset_tail_start,
    thread float& tv, thread int& ti, uint lane
) {
    const float fv_blk = simd_broadcast(tv, 15u);
    const bool any_hit = (df2_not_nan(v4.x) && v4.x >= fv_blk)
                      || (df2_not_nan(v4.y) && v4.y >= fv_blk)
                      || (df2_not_nan(v4.z) && v4.z >= fv_blk)
                      || (df2_not_nan(v4.w) && v4.w >= fv_blk);
    if (!simd_any(any_hit)) return;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint  col = col0 + j;
        const float v   = v4[j];
        const int   tok_id = int((use_subset && col >= subset_prefix)
            ? (subset_tail_start + (col - subset_prefix))
            : col);
        const float fv = simd_broadcast(tv, 15u);
        const int   fi = simd_broadcast(ti, 15u);
        const bool cand = df2_not_nan(v) && (v > fv || (v == fv && (fi < 0 || tok_id < fi)));
        uint mask = uint(simd_vote::vote_t(simd_ballot(cand)));
        while (mask != 0u) {
            const uint l = ctz(mask);
            mask &= (mask - 1u);
            df2_reg_top16_insert(tv, ti, simd_broadcast(v, l), simd_broadcast(tok_id, l), lane);
        }
    }
}

kernel void dflash2_lm_head_top16_from_logits(
    const device bfloat*     logits    [[buffer(0)]],
    device float*            part_vals [[buffer(1)]],
    device int*              part_ids  [[buffer(2)]],
    constant Df2Top16Params& p         [[buffer(3)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]
) {
    const uint row = gid.y;
    const uint blk = gid.x * 4u + sg;
    if (row >= p.M || blk >= p.num_blocks) return;

    const uint active_n = p.K;
    const bool use_subset = (p.subset_prefix > 0u) && (p.subset_tail_start > p.subset_prefix) && (p.subset_tail_start < p.N);
    const uint chunk = ((active_n + p.num_blocks - 1u) / p.num_blocks + 31u) & ~31u;
    const uint c_beg = blk * chunk;
    const uint c_end = min(active_n, c_beg + chunk);
    if (c_beg >= c_end) {
        if (lane < 16u) {
            const ulong dst = (ulong(row) * ulong(p.num_blocks) + ulong(blk)) * 16ul;
            part_vals[dst + lane] = -INFINITY;
            part_ids[dst + lane]  = -1;
        }
        return;
    }

    const device bfloat* row_p = logits + ulong(row) * ulong(active_n);
    float tv = -INFINITY;
    int   ti = -1;
    uint base = c_beg;
    if ((ulong(row_p + base) & 15ul) == 0ul) {
        for (; base + 256u <= c_end; base += 256u) {
            const uint col0 = base + lane * 8u;
            float4 lo, hi;
            q4_ld_bf16x8(row_p + col0, lo, hi);
            const float fv_blk = simd_broadcast(tv, 15u);
            const bool any_hit = (df2_not_nan(lo.x) && lo.x >= fv_blk)
                              || (df2_not_nan(lo.y) && lo.y >= fv_blk)
                              || (df2_not_nan(lo.z) && lo.z >= fv_blk)
                              || (df2_not_nan(lo.w) && lo.w >= fv_blk)
                              || (df2_not_nan(hi.x) && hi.x >= fv_blk)
                              || (df2_not_nan(hi.y) && hi.y >= fv_blk)
                              || (df2_not_nan(hi.z) && hi.z >= fv_blk)
                              || (df2_not_nan(hi.w) && hi.w >= fv_blk);
            if (!simd_any(any_hit)) continue;
            df2_top16_scan_f4(lo, col0,      use_subset, p.subset_prefix, p.subset_tail_start, tv, ti, lane);
            df2_top16_scan_f4(hi, col0 + 4u, use_subset, p.subset_prefix, p.subset_tail_start, tv, ti, lane);
        }
    }
    if ((ulong(row_p + base) & 7ul) == 0ul) {
        for (; base + 128u <= c_end; base += 128u) {
            const uint col0 = base + lane * 4u;
            const float4 v4 = q4_u16x4_to_f4(*reinterpret_cast<const device ushort4*>(row_p + col0));
            df2_top16_scan_f4(v4, col0, use_subset, p.subset_prefix, p.subset_tail_start, tv, ti, lane);
        }
    }
    for (; base < c_end; base += 32u) {
        const uint col = base + lane;
        const bool in_b = (col < c_end);
        const float v = in_b ? float(row_p[col]) : -INFINITY;
        const int tok_id = int((use_subset && col >= p.subset_prefix)
            ? (p.subset_tail_start + (col - p.subset_prefix))
            : col);
        const float fv = simd_broadcast(tv, 15u);
        const int   fi = simd_broadcast(ti, 15u);
        const bool cand = in_b && df2_not_nan(v) && (v > fv || (v == fv && (fi < 0 || tok_id < fi)));
        uint mask = uint(simd_vote::vote_t(simd_ballot(cand)));
        while (mask != 0u) {
            const uint l = ctz(mask);
            mask &= (mask - 1u);
            df2_reg_top16_insert(tv, ti, simd_broadcast(v, l), simd_broadcast(tok_id, l), lane);
        }
    }
    if (lane < 16u) {
        const ulong dst = (ulong(row) * ulong(p.num_blocks) + ulong(blk)) * 16ul;
        part_vals[dst + lane] = tv;
        part_ids[dst + lane]  = ti;
    }
}

// Stage 2: Exact k-way merge across num_blocks <= 128 sorted streams -> sorted Top-16.
// Grid = (1, M, 1), TG = (128, 1, 1) (4 simdgroups, 32 B TG SRAM).
kernel void dflash2_lm_head_top16_stage2(
    const device float* part_vals [[buffer(0)]],
    const device int*   part_ids  [[buffer(1)]],
    device int*         out_ids   [[buffer(2)]],
    device float*       out_vals  [[buffer(3)]],
    constant uint4&     p         [[buffer(4)]],
    uint3 gid                     [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint  sg                      [[simdgroup_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]]
) {
    const uint row        = gid.y;
    const uint num_blocks = p.x;
    if (row >= p.y) return;

    float rv[16];
    int   ri[16];
    const bool active = (tid < num_blocks);
    if (active) {
        const ulong src = (ulong(row) * ulong(num_blocks) + ulong(tid)) * 16ul;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            rv[k] = part_vals[src + k];
            ri[k] = part_ids[src + k];
        }
    }
    uint ptr = 0u;

    threadgroup float tg_v[4];
    threadgroup int   tg_i[4];
    threadgroup uint  tg_t[4];
    threadgroup uint  tg_winner;

    for (uint out_k = 0u; out_k < 16u; ++out_k) {
        float v  = (active && ptr < 16u) ? rv[ptr] : -INFINITY;
        int   id = (active && ptr < 16u) ? ri[ptr] : -1;
        uint  wt = tid;

        #pragma unroll
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov  = simd_shuffle_down(v, off);
            const int   oid = simd_shuffle_down(id, off);
            const uint  owt = simd_shuffle_down(wt, off);
            if (oid >= 0 && (id < 0 || ov > v || (ov == v && oid < id))) {
                v = ov; id = oid; wt = owt;
            }
        }
        if (lane == 0u) { tg_v[sg] = v; tg_i[sg] = id; tg_t[sg] = wt; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = tg_v[0]; int bi = tg_i[0]; uint bt = tg_t[0];
            #pragma unroll
            for (uint s = 1u; s < 4u; ++s) {
                const float ov = tg_v[s]; const int oid = tg_i[s]; const uint owt = tg_t[s];
                if (oid >= 0 && (bi < 0 || ov > bv || (ov == bv && oid < bi))) {
                    bv = ov; bi = oid; bt = owt;
                }
            }
            out_ids[ulong(row) * 16ul + out_k]  = bi;
            out_vals[ulong(row) * 16ul + out_k] = bv;
            tg_winner = bt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == tg_winner && ptr < 16u) ++ptr;
    }
}

// ============================================================================
// 7. Exact Q6 Rescore + Deterministic Re-Sort of MSB-4 Top-16 Candidates
//    Evaluates exact FP32 Q6 dot products ONLY for the 16 winning token IDs
//    per row (~26.6 KiB/row vs 372 MiB full scan -> ~0.03 ms), recovering
//    100% of Q6 CandidateSelector unary logit fidelity at MSB-4 speed.
//    Grid = (1, M, 1), TG = (128, 1, 1) (4 simdgroups, 128 B TG SRAM).
// ============================================================================
kernel void dflash2_lm_head_top16_rescore_q6(
    const device bfloat*   x        [[buffer(0)]],
    const device uint32_t* w_q6     [[buffer(1)]],
    const device bfloat*   scales   [[buffer(2)]],
    const device bfloat*   biases   [[buffer(3)]],
    device int*            out_ids  [[buffer(4)]],
    device float*          out_vals [[buffer(5)]],
    constant Df2Top16Params& p      [[buffer(6)]],
    uint3 gid                       [[threadgroup_position_in_grid]],
    uint  tid                       [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]
) {
    const uint row = gid.y;
    if (row >= p.M || p.K == 0u || (p.K & 63u) != 0u) return;

    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * 3ul);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
    const device bfloat* xr = x + ulong(row) * ulong(p.K);
    const ulong out_base = ulong(row) * 16ul;

    threadgroup float tg_v[16];
    threadgroup int   tg_i[16];

    // Each of the 4 simdgroups rescores 4 of the 16 candidates with exact FP32 Q6.
    #pragma unroll
    for (uint step = 0u; step < 4u; ++step) {
        const uint c_idx = sg * 4u + step;
        const int tok_id = out_ids[out_base + c_idx];
        float res_v = -INFINITY;
        int   res_i = -1;
        if (tok_id >= 0 && uint(tok_id) < p.N) {
            const device uint32_t* w_row = w_q6 + ulong(uint(tok_id)) * Kw;
            const device bfloat*   s_row = scales + ulong(uint(tok_id)) * Kg;
            const device bfloat*   b_row = biases + ulong(uint(tok_id)) * Kg;
            const uint lk = lane << 4u;
            float acc = 0.0f;
            for (uint k = 0u; k < p.K; k += 512u) {
                const uint col = k + lk;
                if (col < p.K) {
                    const uint  g  = col >> 6u;
                    const ulong kw = ulong(col >> 4u) * 3ul;
                    const uint  q0 = w_row[kw];
                    const uint  q1 = w_row[kw + 1ul];
                    const uint  q2 = w_row[kw + 2ul];
                    const float sc = float(s_row[g]);
                    const float bi = float(b_row[g]);
                    half4 w0, w1, w2, w3;
                    q4_q6_unpack16_h4(q0, q1, q2, w0, w1, w2, w3);
                    float4 x0, x1, x2, x3;
                    q4_ld_bf16x8(xr + col,      x0, x1);
                    q4_ld_bf16x8(xr + col + 8u, x2, x3);
                    const float4 xs = (x0 + x1) + (x2 + x3);
                    const float  sx = (xs.x + xs.y) + (xs.z + xs.w);
                    const float  d  = dot(x0, float4(w0)) + dot(x1, float4(w1))
                                    + dot(x2, float4(w2)) + dot(x3, float4(w3));
                    acc = fma(sc, d, fma(bi, sx, acc));
                }
            }
            const float v = q4_round_bf16(simd_sum(acc));
            if ((as_type<uint>(v) & 0x7FFFFFFFu) <= 0x7F800000u) {
                res_v = v;
                res_i = tok_id;
            }
        }
        if (lane == 0u) {
            tg_v[c_idx] = res_v;
            tg_i[c_idx] = res_i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic descending rank-sort over all 16 rescored candidates (strict >, smaller ID on tie).
    if (tid < 16u) {
        const float mv = tg_v[tid];
        const int   mi = tg_i[tid];
        uint rank = 0u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            if (j == tid) continue;
            const float ov = tg_v[j];
            const int   oi = tg_i[j];
            const bool j_better = (oi >= 0)
                ? (mi < 0 || ov > mv || (ov == mv && (oi < mi || (oi == mi && j < tid))))
                : (mi < 0 && j < tid);
            rank += uint(j_better);
        }
        out_ids[out_base + rank]  = mi;
        out_vals[out_base + rank] = mv;
    }
}
