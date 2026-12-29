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
//   4. dflash_q4_swiglu_m8            — Direct-Reg BK=128 BN=32 (2,176 B -> 8 TGs/core)
//      + dflash_q4_down_m8            — Direct-Reg BK=128 BN=64 Q4 down_proj (2,176 B)
//      + dflash_q{4,8}_swiglu_m{8,16} — fused gate+up+SiLU*up (FP32 acc)
//   5. dflash_attn_128_blk_split      — Apple7 MMA FlashAttention split-K SWA-2048 BF16 SDPA
//      + dflash_attn_128_blk_reduce     (5,888 B SRAM -> 5 TGs/core, 4 Q heads/TG reduce)
//   6. dflash2_msb4_subset_proj_m8    — 2-SG TG=64 TN=4 BN=64 BK=128 pure PACKED_V2 subset proj
//      + dflash2_msb4_subset_proj_m16   (BM=16 BN=64 BK=64)
//      + dflash2_lm_head_top16_stage1_* (Direct-Reg BK=128 m8 + BN=64/32 m16 fallback)
//      + dflash2_lm_head_top16_from_logits (4-SG/TG, 128-bit uint4, raw-IEEE NaN)
//      + dflash2_lm_head_top16_stage2   (zero-barrier 1-SG nb<=32 merge + fused Q6 rescore + S_dyn)
//   7. PACKED_V2 Backbone + Mega-Fusions (M <= 8 fast path, 128-bit uint4, FP32 acc):
//      + dflash2_pack_q4_v2             (load-time Q4_g64->V2_g64, Q8/Q4->V2_g32, kproj permute)
//      + dflash_q4_swiglu_v2_m8         (2-SG TG=64 TN=4 BN=32 fused gate+up+SwiGLU)
//      + dflash_q4_v2_m8_bn64           (2-SG TG=64 TN=4 BN=64 Split-K + ctx_kv5l + qkv)
//      + dflash_qkv_qkrope_v2_m8        (4-SG TG=128 BN=128 fused QKV + QK-norm + NeoX RoPE)
//      + dflash_kproj_conv_v2_m8        (2-SG TG=64 BN=16 fused permuted kproj + grouped_conv side=0)
//      + dflash_splitk_conv_res_norm    (fused Split-K reduce + conv side=1 + residual + RMSNorm)
//      + dflash_splitk_rmsnorm          (fused Split-K reduce + 1-centered RMSNorm for fc)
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
    uint32_t lane_mask;   // bit r: 0 -> lane 0 rings, 1 -> lane 1 rings
    uint32_t active_mask; // bit r: 1 -> write row r (0 = all 0..total_keep-1 active)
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

// Zero-shuffle half2 SWAR unpack of 2 Q4 nibbles: lo = (0,4), hi = (1,5) (call on w >> 8u for (2,6),(3,7)).
static inline half2 df2_q4_lo2_h2(uint w) {
    return as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - 1024.0h;
}
static inline half2 df2_q4_hi2_h2(uint w) {
    return fma(as_type<half2>((w & 0x00F000F0u) | 0x64006400u), 0.0625h, -64.0h);
}

// Zero-shuffle half2 SWAR unpack of 4 Q4 nibbles -> (0,4),(1,5) (call on w >> 8u for (2,6),(3,7)).
static inline void df2_q4_unpack4_h2(uint w, thread half2& p_lo, thread half2& p_hi) {
    p_lo = df2_q4_lo2_h2(w);
    p_hi = df2_q4_hi2_h2(w);
}

// Zero-shuffle half2 SWAR unpack of 8 Q4 nibbles -> (0,4), (1,5), (2,6), (3,7).
static inline void df2_q4_unpack8_h2(
    uint w, thread half2& p04, thread half2& p15, thread half2& p26, thread half2& p37
) {
    df2_q4_unpack4_h2(w,       p04, p15);
    df2_q4_unpack4_h2(w >> 8u, p26, p37);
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
    if (p.active_mask != 0u && ((p.active_mask >> row) & 1u) == 0u) return;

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

    const uint slot = uint(pos) & (p.ring_cap - 1u);
    const ulong r_off = (ulong(h) * ulong(p.ring_cap) + ulong(slot)) * ulong(p.head_dim);
    kr[r_off + tid]          = rx0;
    kr[r_off + tid + half_d] = rx1;
    vr[r_off + tid]          = v_all[base_off + tid];
    vr[r_off + tid + half_d] = v_all[base_off + tid + half_d];
}

// ============================================================================
// 4. Direct-Register Fused Q4 / Q8 Gate + Up + SwiGLU (Apple7 Metal 4, maxThr=1024)
//    BN=32, BK=128, BK_PAD=136 zero-shuffle half2 Xs, K-stagger, clamped FP32 dequant FMA.
//    2,176 B (BM=8, 8 TGs/core) / 4,352 B (BM=16, 7 TGs/core). Replaces all 4 SwiGLU PSOs!
// ============================================================================
static inline void df2_mma_h2(
    half2 w_h2, const threadgroup half* xp, uint x_ld, thread simdgroup_float8x8& a0
) {
    simdgroup_half8x8 wf, xf;
    wf.thread_elements()[0] = w_h2.x; wf.thread_elements()[1] = w_h2.y;
    simdgroup_load(xf, xp, x_ld, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(a0, wf, xf, a0);
}

static inline void df2_mma_h2_2(
    half2 w_h2, const threadgroup half* xp, uint x_ld,
    thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1
) {
    simdgroup_half8x8 wf, x0, x1;
    wf.thread_elements()[0] = w_h2.x; wf.thread_elements()[1] = w_h2.y;
    simdgroup_load(x0, xp,            x_ld, ulong2(0, 0), true);
    simdgroup_load(x1, xp + 8u * x_ld, x_ld, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(a0, wf, x0, a0);
    simdgroup_multiply_accumulate(a1, wf, x1, a1);
}

template <uint BITS, uint BM>
static inline void df2_reg_swiglu_impl(
    const device bfloat*   x,
    const device uint32_t* wg, const device bfloat* sg_p, const device bfloat* bg_p,
    const device uint32_t* wu, const device bfloat* su_p, const device bfloat* bu_p,
    device bfloat*         y,
    constant QLinearParams& p,
    threadgroup half*      xs,
    uint3 gid, uint sg, uint lane
) {
    constexpr uint BN = 32u, BK = 128u, BK_PAD = 136u, NT = 2u, TM = BM / 8u;
    constexpr uint WORDS = (BITS == 4u) ? 2u : 4u;
    const uint col0 = gid.x * BN, M = min(p.M, BM);
    if (col0 >= p.N || M == 0u || p.K == 0u || (p.K & 127u) != 0u) return;

    const uint tid   = sg * 32u + lane;
    const ulong Kw   = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * WORDS);
    const ulong Kg   = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
    const uint sm    = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint sib   = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint g_off = sib >> 1u;
    const bool is_up = (sg >= 2u);

    const uint gn0 = min(col0 + (sg & 1u) * 16u + sm, p.N - 1u);
    const uint gn1 = min(col0 + (sg & 1u) * 16u + 8u + sm, p.N - 1u);
    const device uint32_t* w_base = (is_up ? wu : wg) + ulong(gn0) * Kw + ulong(sib) * (WORDS * 2ul);
    const device ushort*   s_base = reinterpret_cast<const device ushort*>((is_up ? su_p : sg_p) + ulong(gn0) * Kg + g_off);
    const device ushort*   b_base = reinterpret_cast<const device ushort*>((is_up ? bu_p : bg_p) + ulong(gn0) * Kg + g_off);
    const ulong dw1 = ulong(gn1 - gn0) * Kw;
    const ulong dg1 = ulong(gn1 - gn0) * Kg;

    const uint xr = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint x_col_off = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);

    simdgroup_float8x8 acc[TM][NT];
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        acc[tm][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[tm][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const bool pow2 = ((p.K & (p.K - 1u)) == 0u);
    const uint k_mask = pow2 ? (p.K - 1u) : 0xFFFFFFFFu;
    const uint k0 = pow2 ? ((gid.x * BK) & k_mask) : 0u;

    uint4 pw = *reinterpret_cast<const device uint4*>(w_base + ulong(k0 >> 4u) * WORDS);
    ushort2 psb = ushort2(s_base[k0 >> 6u], b_base[k0 >> 6u]);

    for (uint ki = 0u; ki < p.K; ki += BK) {
        const uint k = (ki + k0) & k_mask;
        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < TM; ++tm) {
            const uint r = tm * 8u + xr;
            half4 h0 = half4(0.0h), h1 = half4(0.0h);
            if (r < M) {
                float4 f0, f1;
                q4_uint4_to_f32x2(*reinterpret_cast<const device uint4*>(x + ulong(r) * ulong(p.K) + k + xc), f0, f1);
                h0 = q4_clamp_h4(f0); h1 = q4_clamp_h4(f1);
            }
            threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(xs + r * BK_PAD + x_col_off);
            xd2[0] = h0.xy; xd2[4] = h0.zw; xd2[8] = h1.xy; xd2[12] = h1.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nki = ki + BK;
        const uint nk = (nki + k0) & k_mask;
        const ulong kw_cur = ulong(k >> 4u) * WORDS;
        const uint  kg_cur = k >> 6u;

        if (BITS == 4u && TM == 1u) {
            const uint4   cw1  = *reinterpret_cast<const device uint4*>(w_base + dw1 + kw_cur);
            const ushort2 psb1 = ushort2(s_base[dg1 + kg_cur], b_base[dg1 + kg_cur]);
            const float2  sf0  = as_type<float2>(uint2(psb)  << 16u);
            const float2  sf1  = as_type<float2>(uint2(psb1) << 16u);
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 4u; ++wi) {
                half4 a0, a1, b0, b1;
                q4_q4_unpack8_swar(pw[wi],  a0, a1);
                q4_q4_unpack8_swar(cw1[wi], b0, b1);
                const uint xbase = wi * 32u;
                {
                    const half4 ha = half4(fma(float4(a0), sf0.x, sf0.y));
                    const half4 hb = half4(fma(float4(b0), sf1.x, sf1.y));
                    simdgroup_half8x8 xf, wf;
                    simdgroup_load(xf, xs + xbase, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                    simdgroup_load(xf, xs + xbase + 8u, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0]=ha.z; wf.thread_elements()[1]=ha.w; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0]=hb.z; wf.thread_elements()[1]=hb.w; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                }
                {
                    const half4 ha = half4(fma(float4(a1), sf0.x, sf0.y));
                    const half4 hb = half4(fma(float4(b1), sf1.x, sf1.y));
                    simdgroup_half8x8 xf, wf;
                    simdgroup_load(xf, xs + xbase + 16u, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                    simdgroup_load(xf, xs + xbase + 24u, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0]=ha.z; wf.thread_elements()[1]=ha.w; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0]=hb.z; wf.thread_elements()[1]=hb.w; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                }
            }
            if (nki < p.K) {
                pw  = *reinterpret_cast<const device uint4*>(w_base + ulong(nk >> 4u) * WORDS);
                psb = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                const uint4 cw0 = pw;
                const ushort2 cur_sb = psb;
                const float2 sf = as_type<float2>(uint2(cur_sb) << 16u);
                if (BITS == 8u) {
                    const device uint32_t* wcur = (t == 0u) ? w_base : (w_base + dw1);
                    pw = *reinterpret_cast<const device uint4*>(wcur + kw_cur + 4ul);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; j += 2u) {
                        const half4 h0 = half4(fma(float4(q4_q8_unpack4_h4(cw0[j])),      sf.x, sf.y));
                        const half4 h1 = half4(fma(float4(q4_q8_unpack4_h4(cw0[j + 1u])), sf.x, sf.y));
                        const uint xo = j * 16u;
                        if (TM == 1u) {
                            df2_mma_h2(h0.xy, xs + xo,       BK_PAD, acc[0][t]);
                            df2_mma_h2(h0.zw, xs + xo + 8u,  BK_PAD, acc[0][t]);
                            df2_mma_h2(h1.xy, xs + xo + 16u, BK_PAD, acc[0][t]);
                            df2_mma_h2(h1.zw, xs + xo + 24u, BK_PAD, acc[0][t]);
                        } else {
                            df2_mma_h2_2(h0.xy, xs + xo,       BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(h0.zw, xs + xo + 8u,  BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(h1.xy, xs + xo + 16u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(h1.zw, xs + xo + 24u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                        }
                    }
                    const uint4 cw1 = pw;
                    if (t == 0u) {
                        pw  = *reinterpret_cast<const device uint4*>(w_base + dw1 + kw_cur);
                        psb = ushort2(s_base[dg1 + kg_cur], b_base[dg1 + kg_cur]);
                    } else if (nki < p.K) {
                        pw  = *reinterpret_cast<const device uint4*>(w_base + ulong(nk >> 4u) * WORDS);
                        psb = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]);
                    }
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; j += 2u) {
                        const half4 h0 = half4(fma(float4(q4_q8_unpack4_h4(cw1[j])),      sf.x, sf.y));
                        const half4 h1 = half4(fma(float4(q4_q8_unpack4_h4(cw1[j + 1u])), sf.x, sf.y));
                        const uint xo = 64u + j * 16u;
                        if (TM == 1u) {
                            df2_mma_h2(h0.xy, xs + xo,       BK_PAD, acc[0][t]);
                            df2_mma_h2(h0.zw, xs + xo + 8u,  BK_PAD, acc[0][t]);
                            df2_mma_h2(h1.xy, xs + xo + 16u, BK_PAD, acc[0][t]);
                            df2_mma_h2(h1.zw, xs + xo + 24u, BK_PAD, acc[0][t]);
                        } else {
                            df2_mma_h2_2(h0.xy, xs + xo,       BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(h0.zw, xs + xo + 8u,  BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(h1.xy, xs + xo + 16u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(h1.zw, xs + xo + 24u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                        }
                    }
                } else {
                    if (t == 0u) {
                        pw  = *reinterpret_cast<const device uint4*>(w_base + dw1 + kw_cur);
                        psb = ushort2(s_base[dg1 + kg_cur], b_base[dg1 + kg_cur]);
                    } else if (nki < p.K) {
                        pw  = *reinterpret_cast<const device uint4*>(w_base + ulong(nk >> 4u) * WORDS);
                        psb = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]);
                    }
                    #pragma clang loop unroll(full)
                    for (uint wi = 0u; wi < 4u; ++wi) {
                        half4 q0, q1;
                        q4_q4_unpack8_swar(cw0[wi], q0, q1);
                        const half4 h0 = half4(fma(float4(q0), sf.x, sf.y));
                        const half4 h1 = half4(fma(float4(q1), sf.x, sf.y));
                        const uint xo = wi * 32u;
                        df2_mma_h2_2(h0.xy, xs + xo,       BK_PAD, acc[0][t], acc[TM - 1u][t]);
                        df2_mma_h2_2(h0.zw, xs + xo + 8u,  BK_PAD, acc[0][t], acc[TM - 1u][t]);
                        df2_mma_h2_2(h1.xy, xs + xo + 16u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                        df2_mma_h2_2(h1.zw, xs + xo + 24u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < NT; ++t) {
            simdgroup_store(acc[tm][t], st + sg * 64u, 8u, ulong2(0, 0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint c_local = tid >> 3u, r_loc = tid & 7u;
            const uint r = tm * 8u + r_loc;
            const uint col = col0 + (c_local >> 3u) * 16u + t * 8u + (c_local & 7u);
            if (r < M && col < p.N) {
                y[ulong(r) * ulong(p.N) + col] = q4_bf16_swiglu(st[c_local * 8u + r_loc], st[128u + c_local * 8u + r_loc]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define DF2_SWIGLU_KERNEL(NAME, BITS, BM) \
kernel void NAME( \
    const device bfloat*   x    [[buffer(0)]], \
    const device uint32_t* wg   [[buffer(1)]], const device bfloat* sg_p [[buffer(2)]], const device bfloat* bg_p [[buffer(3)]], \
    const device uint32_t* wu   [[buffer(4)]], const device bfloat* su_p [[buffer(5)]], const device bfloat* bu_p [[buffer(6)]], \
    device bfloat*         y    [[buffer(7)]], \
    constant QLinearParams& p   [[buffer(8)]], \
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    alignas(16) threadgroup half xs[BM * 136u]; \
    df2_reg_swiglu_impl<BITS, BM>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, p, xs, gid, sg, lane); \
}

DF2_SWIGLU_KERNEL(dflash_q4_swiglu_m8,  4u,  8u)
DF2_SWIGLU_KERNEL(dflash_q4_swiglu_m16, 4u, 16u)
DF2_SWIGLU_KERNEL(dflash_q8_swiglu_m8,  8u,  8u)
DF2_SWIGLU_KERNEL(dflash_q8_swiglu_m16, 8u, 16u)
#undef DF2_SWIGLU_KERNEL

// ============================================================================
// 5. Block-Shared Split-K SWA-2048 GQA=8 FlashAttention MMA (Apple7, 5,888 B SRAM)
//    Grid = (hkv, n_splits, batch * ceil(block_size / 4)), TG = (128, 1, 1) (4 SGs).
//    Each SG owns 1 token position (my_pos = tok_base + sg) x ALL 8 Q-heads for kv_h,
//    eliminating 2x-4x duplicate KV reads and running Q*K^T + P*V on simdgroup_half8x8
//    MMA (FP32 accumulators, 5 TGs/core -> 2.15x faster at ctx=1024!).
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
    constexpr uint TK = 16u, TK_PAD = 20u, KV_LD = 132u, P_LD = 20u;
    alignas(16) threadgroup half  kv_s[TK * KV_LD];  // 4,224 B (reused for Q load, K/V tile, S/O staging)
    alignas(16) threadgroup half  p_s[32u * P_LD];   // 1,280 B
    threadgroup float tg_m[32u];
    threadgroup float tg_l[32u];
    threadgroup float tg_alpha[32u];

    const uint n_tok_tiles = (p.block_size + 3u) >> 2u;
    const uint kv_h        = gid.x;
    const uint sp          = gid.y;
    const uint b           = gid.z / n_tok_tiles;
    const uint tok_base    = (gid.z % n_tok_tiles) * 4u;
    if (b >= p.batch || kv_h >= p.hkv || sp >= p.n_splits) return;

    const uint h0        = kv_h * 8u;
    const uint my_pos    = tok_base + sg;
    const bool sg_active = (my_pos < p.block_size);
    const float scale2   = p.scale * Q4_LOG2E;

    // 1) Load Q [4 SGs x 8 Q-heads x 128] into 16 simdgroup_half8x8 registers in 2 passes of 16 rows.
    simdgroup_half8x8 q_mat[16];
    #pragma clang loop unroll(full)
    for (uint half_sg = 0u; half_sg < 2u; ++half_sg) {
        const uint q_row  = tid >> 3u;        // 0..15 -> sg_local = q_row >> 3, qh = q_row & 7
        const uint q_col  = (tid & 7u) << 4u; // 0..112 step 16 (2x uint4 = 16 BF16s)
        const uint sg_idx = half_sg * 2u + (q_row >> 3u);
        const uint pos_r  = tok_base + sg_idx;
        const uint qh_r   = q_row & 7u;
        threadgroup half4* qdst = reinterpret_cast<threadgroup half4*>(kv_s + q_row * 128u + q_col);
        if (pos_r < p.block_size) {
            const ulong q_off = ((ulong(b) * ulong(p.block_size) + ulong(pos_r)) * ulong(p.hq) + ulong(h0 + qh_r)) * 128ul + q_col;
            const device uint4* qsrc = reinterpret_cast<const device uint4*>(Q + q_off);
            const uint4 u0 = qsrc[0], u1 = qsrc[1];
            qdst[0] = half4(q4_u16x4_to_f4(as_type<ushort4>(u0.xy)) * scale2);
            qdst[1] = half4(q4_u16x4_to_f4(as_type<ushort4>(u0.zw)) * scale2);
            qdst[2] = half4(q4_u16x4_to_f4(as_type<ushort4>(u1.xy)) * scale2);
            qdst[3] = half4(q4_u16x4_to_f4(as_type<ushort4>(u1.zw)) * scale2);
        } else {
            qdst[0] = half4(0.0h); qdst[1] = half4(0.0h); qdst[2] = half4(0.0h); qdst[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg >> 1u) == half_sg) {
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_load(q_mat[d], kv_s + ((sg & 1u) * 8u) * 128u + d * 8u, 128u, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 o_mat[16];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < 16u; ++d) o_mat[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (lane < 8u) {
        tg_m[sg * 8u + lane]     = -INFINITY;
        tg_l[sg * 8u + lane]     = 0.0f;
        tg_alpha[sg * 8u + lane] = 0.0f;
    }

    const device bfloat* K_ring = (b == 0u) ? K_ctx0 : ((b == 1u) ? K_ctx1 : ((b == 2u) ? K_ctx2 : K_ctx3));
    const device bfloat* V_ring = (b == 0u) ? V_ctx0 : ((b == 1u) ? V_ctx1 : ((b == 2u) ? V_ctx2 : V_ctx3));
    const device uint4* k_ring_u4 = reinterpret_cast<const device uint4*>(K_ring);
    const device uint4* v_ring_u4 = reinterpret_cast<const device uint4*>(V_ring);
    const device uint4* k_blk_u4  = reinterpret_cast<const device uint4*>(K_blk);
    const device uint4* v_blk_u4  = reinterpret_cast<const device uint4*>(V_blk);

    const uint past_len   = p.past_lens[b];
    const uint tile_q0    = past_len + tok_base;
    const uint ctx_lo     = min((tile_q0 + 1u > p.window_size) ? (tile_q0 + 1u - p.window_size) : 0u, past_len);
    const uint ctx_count  = past_len - ctx_lo;
    const uint c_chunk    = (ctx_count + p.n_splits - 1u) / p.n_splits;
    const uint c_start    = min(ctx_count, sp * c_chunk);
    const uint c_end      = min(ctx_count, c_start + c_chunk);
    const uint my_q_pos   = past_len + my_pos;
    const uint my_min_pos = (my_q_pos + 1u > p.window_size) ? (my_q_pos + 1u - p.window_size) : 0u;
    const uint cap_mask   = p.ring_cap - 1u;
    const ulong ring_h_u4 = ulong(kv_h) * ulong(p.ring_cap) * 16ul;
    const ulong blk_b_base = ulong(b) * ulong(p.block_size);

    const uint n_ctx_tiles = (c_end > c_start) ? ((c_end - c_start + TK - 1u) / TK) : 0u;
    const uint total_tiles = n_ctx_tiles + ((sp + 1u == p.n_splits) ? 1u : 0u);
    const uint ld_r0 = tid >> 4u;
    const uint ld_c  = (tid & 15u) << 3u;
    // Exact Apple7 simdgroup_float8x8 thread_elements row index (both elements lie on the same row!).
    const uint sg_row = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);

    for (uint ti = 0u; ti < total_tiles; ++ti) {
        const bool is_blk    = (ti >= n_ctx_tiles);
        const uint tile_base = c_start + ti * TK;
        const uint n_tile    = is_blk ? min(p.block_size, TK) : min(TK, c_end - tile_base);

        // 2) Load K tile [n_tile, 128] -> kv_s
        #pragma clang loop unroll(full)
        for (uint rp = 0u; rp < TK; rp += 8u) {
            const uint kr = rp + ld_r0;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv_s + kr * KV_LD + ld_c);
            if (kr < n_tile) {
                uint4 u;
                if (is_blk) {
                    u = k_blk_u4[((blk_b_base + ulong(kr)) * ulong(p.hkv) + ulong(kv_h)) * 16ul + (tid & 15u)];
                } else {
                    const uint slot = (ctx_lo + tile_base + kr) & cap_mask;
                    u = k_ring_u4[ring_h_u4 + ulong(slot) * 16ul + (tid & 15u)];
                }
                dst[0] = half4(q4_u16x4_to_f4(as_type<ushort4>(u.xy)));
                dst[1] = half4(q4_u16x4_to_f4(as_type<ushort4>(u.zw)));
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) S [8, 16] = Q [8, 128] * K^T [128, 16] via simdgroup_half8x8 MMA
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 kb0, kb1;
            simdgroup_load(kb0, kv_s + 0u * KV_LD + d * 8u, KV_LD, ulong2(0, 0), true);
            simdgroup_load(kb1, kv_s + 8u * KV_LD + d * 8u, KV_LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[d], kb0, s0);
            simdgroup_multiply_accumulate(s1, q_mat[d], kb1, s1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4) Stage S [32, 20] into kv_s (2,560 B <= 4,224 B) & run online base-2 softmax per SG
        threadgroup float* s_st = reinterpret_cast<threadgroup float*>(kv_s);
        simdgroup_store(s0, s_st + (sg * 8u) * TK_PAD + 0u, TK_PAD, ulong2(0, 0), false);
        simdgroup_store(s1, s_st + (sg * 8u) * TK_PAD + 8u, TK_PAD, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint qh = 0u; qh < 8u; ++qh) {
            const uint r_idx = sg * 8u + qh;
            if (sg_active) {
                float sc = -INFINITY;
                if (lane < n_tile) {
                    const bool valid = is_blk ? (lane <= my_pos) : (ctx_lo + tile_base + lane >= my_min_pos);
                    if (valid) sc = s_st[r_idx * TK_PAD + lane];
                }
                const float mt    = simd_max(sc);
                const float old_m = tg_m[r_idx];
                const float old_l = tg_l[r_idx];
                float mn, alpha, pv;
                if (mt > -1e30f) {
                    mn    = (old_l == 0.0f) ? mt : max(old_m, mt);
                    alpha = (old_l == 0.0f) ? 0.0f : exp2(old_m - mn);
                    pv    = (lane < n_tile && sc > -1e30f) ? exp2(sc - mn) : 0.0f;
                } else {
                    mn    = old_m;
                    alpha = (old_l == 0.0f) ? 0.0f : 1.0f;
                    pv    = 0.0f;
                }
                const float pl = simd_sum(pv);
                if (lane < TK) p_s[r_idx * P_LD + lane] = half(pv);
                if (lane == 0u) {
                    tg_m[r_idx]     = mn;
                    tg_l[r_idx]     = fma(old_l, alpha, pl);
                    tg_alpha[r_idx] = alpha;
                }
            } else if (lane < TK) {
                p_s[r_idx * P_LD + lane] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale O [8, 128] rows by per-row alpha before accumulating P * V!
        const float a_sc = tg_alpha[sg * 8u + sg_row];
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 16u; ++d) {
            o_mat[d].thread_elements()[0] *= a_sc;
            o_mat[d].thread_elements()[1] *= a_sc;
        }

        // 5) Load V tile [n_tile, 128] -> kv_s
        #pragma clang loop unroll(full)
        for (uint rp = 0u; rp < TK; rp += 8u) {
            const uint kr = rp + ld_r0;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv_s + kr * KV_LD + ld_c);
            if (kr < n_tile) {
                uint4 u;
                if (is_blk) {
                    u = v_blk_u4[((blk_b_base + ulong(kr)) * ulong(p.hkv) + ulong(kv_h)) * 16ul + (tid & 15u)];
                } else {
                    const uint slot = (ctx_lo + tile_base + kr) & cap_mask;
                    u = v_ring_u4[ring_h_u4 + ulong(slot) * 16ul + (tid & 15u)];
                }
                dst[0] = half4(q4_u16x4_to_f4(as_type<ushort4>(u.xy)));
                dst[1] = half4(q4_u16x4_to_f4(as_type<ushort4>(u.zw)));
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6) O [8, 128] += P [8, 16] * V [16, 128]
        simdgroup_half8x8 pm0, pm1;
        simdgroup_load(pm0, p_s + (sg * 8u) * P_LD + 0u, P_LD, ulong2(0, 0), false);
        simdgroup_load(pm1, p_s + (sg * 8u) * P_LD + 8u, P_LD, ulong2(0, 0), false);
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 vm0, vm1;
            simdgroup_load(vm0, kv_s + 0u * KV_LD + d * 8u, KV_LD, ulong2(0, 0), false);
            simdgroup_load(vm1, kv_s + 8u * KV_LD + d * 8u, KV_LD, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(o_mat[d], pm0, vm0, o_mat[d]);
            simdgroup_multiply_accumulate(o_mat[d], pm1, vm1, o_mat[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7) Store O [8, 128] in 4 passes of 8x32 (32 * 32 * 4 = 4,096 B <= 4,224 B!)
    threadgroup float* o_st = reinterpret_cast<threadgroup float*>(kv_s);
    #pragma clang loop unroll(full)
    for (uint q_d = 0u; q_d < 4u; ++q_d) {
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 4u; ++d) {
            simdgroup_store(o_mat[q_d * 4u + d], o_st + (sg * 8u) * 32u + d * 8u, 32u, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint qh = 0u; qh < 8u; ++qh) {
                const uint  r_idx = sg * 8u + qh;
                const float v     = o_st[r_idx * 32u + lane];
                if (p.n_splits == 1u) {
                    const float inv = (tg_l[r_idx] > 0.0f) ? (1.0f / tg_l[r_idx]) : 0.0f;
                    const ulong o_off = ((ulong(b) * ulong(p.block_size) + ulong(my_pos)) * ulong(p.hq) + ulong(h0 + qh)) * 128ul + q_d * 32ul + lane;
                    Out[o_off] = bfloat(v * inv);
                } else {
                    const ulong idx = ((ulong(b) * ulong(p.block_size) + ulong(my_pos)) * ulong(p.hq) + ulong(h0 + qh)) * ulong(p.n_splits) + ulong(sp);
                    partial_o[idx * 128ul + q_d * 32ul + lane] = v;
                    if (q_d == 0u && lane == 0u) partial_ml[idx] = float2(tg_m[r_idx], tg_l[r_idx]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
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
// 6. Direct-Register BK=128 BN=64 Q4/MSB-4/Q6 Projection & Top-16 Engines (2,048 B SRAM)
//    Shared inner MMA helper guarantees 0-ULP bit-exact parity between decoupled
//    `dflash2_msb4_subset_proj_m8 + from_logits` and fused `stage1_msb4_m8`!
// ============================================================================
template <uint BITS, bool MSB4_Q6, uint BM, bool STAGGER = false>
static inline void df2_reg_bk128_bn64_tile(
    const device bfloat*   x,
    const device uint32_t* w,
    const device bfloat*   scales,
    const device bfloat*   biases,
    const device float2*   row_stats,
    uint M, uint N, uint K, ulong Kw, ulong Kg,
    uint v_col, uint active_n, bool use_subset, uint subset_prefix, uint subset_tail_start,
    threadgroup half* xs, uint sg, uint lane,
    thread simdgroup_float8x8 acc[BM / 8u][2]
) {
    constexpr uint BK = 128u, BK_PAD = 136u, NT = 2u, NR_SG = 16u, TM = BM / 8u;
    constexpr uint WORDS = (BITS == 4u) ? 2u : 3u;
    const uint tid   = sg * 32u + lane;
    const uint sm    = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint sib   = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint g_off = sib >> 1u;

    const uint xr = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint x_col_off = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);

    const uint vr0 = v_col + sg * NR_SG + sm;
    const uint vr1 = vr0 + 8u;
    const uint gn0 = (use_subset && vr0 >= subset_prefix) ? (subset_tail_start + (vr0 - subset_prefix)) : vr0;
    const uint gn1 = (use_subset && vr1 >= subset_prefix) ? (subset_tail_start + (vr1 - subset_prefix)) : vr1;
    const bool ok0 = (vr0 < active_n) && (gn0 < N);
    const bool ok1 = (vr1 < active_n) && (gn1 < N);
    const uint gn0_s = ok0 ? gn0 : (N - 1u);
    const uint gn1_s = ok1 ? gn1 : (N - 1u);
    const ushort wm0 = ok0 ? ushort(0xFFFFu) : ushort(0u);
    const ushort wm1 = ok1 ? ushort(0xFFFFu) : ushort(0u);

    const device uint32_t* w_base = w + ulong(gn0_s) * Kw + ulong(sib) * (WORDS * 2ul);
    const device ushort*   s_base = reinterpret_cast<const device ushort*>(scales + ulong(gn0_s) * Kg + g_off);
    const device ushort*   b_base = reinterpret_cast<const device ushort*>(biases + ulong(gn0_s) * Kg + g_off);
    const ulong dw1 = ulong(gn1_s - gn0_s) * Kw;
    const ulong dg1 = ulong(gn1_s - gn0_s) * Kg;

    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        acc[tm][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[tm][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const bool packed_v2 = (BITS == 4u && MSB4_Q6 && K == 2048u && Kw == 288ul);
    bool safe_v2 = false;
    const device half2* sb_v2_0 = nullptr;
    const device half2* sb_v2_1 = nullptr;
    if (packed_v2) {
        const uint b0 = ok0 ? (as_type<uint>(row_stats[gn0_s].x) & 0x80000000u) : 0u;
        const uint b1 = ok1 ? (as_type<uint>(row_stats[gn1_s].x) & 0x80000000u) : 0u;
        safe_v2 = simd_all((b0 | b1) == 0u);
        sb_v2_0 = reinterpret_cast<const device half2*>(w + ulong(gn0_s) * 288ul + 256ul) + g_off;
        sb_v2_1 = reinterpret_cast<const device half2*>(w + ulong(gn1_s) * 288ul + 256ul) + g_off;
    }

    const bool pow2 = STAGGER && ((K & (K - 1u)) == 0u);
    const uint k_mask = pow2 ? (K - 1u) : 0xFFFFFFFFu;
    const uint k0 = pow2 ? (((v_col >> 6u) * BK) & k_mask) : 0u;

    uint4 pw4 = uint4(0u);
    uint2 pw60 = uint2(0u), pw61 = uint2(0u), pw62 = uint2(0u);
    if (BITS == 4u) {
        pw4 = *reinterpret_cast<const device uint4*>(w_base + ulong(k0 >> 4u) * WORDS);
    } else {
        const device uint2* wp = reinterpret_cast<const device uint2*>(w_base + ulong(k0 >> 4u) * WORDS);
        pw60 = wp[0]; pw61 = wp[1]; pw62 = wp[2];
    }
    half2   psb_h2 = (packed_v2 && safe_v2) ? (ok0 ? sb_v2_0[k0 >> 6u] : half2(0.0h)) : half2(0.0h);
    ushort2 psb    = (packed_v2 && safe_v2) ? ushort2(0u) : (ushort2(s_base[k0 >> 6u], b_base[k0 >> 6u]) & wm0);

    for (uint ki = 0u; ki < K; ki += BK) {
        const uint k = (ki + k0) & k_mask;
        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < TM; ++tm) {
            const uint r = tm * 8u + xr;
            half4 h0 = half4(0.0h), h1 = half4(0.0h);
            if (r < M) {
                float4 f0, f1;
                q4_uint4_to_f32x2(*reinterpret_cast<const device uint4*>(x + ulong(r) * ulong(K) + k + xc), f0, f1);
                h0 = q4_clamp_h4(f0); h1 = q4_clamp_h4(f1);
            }
            threadgroup half2* xd2 = reinterpret_cast<threadgroup half2*>(xs + r * BK_PAD + x_col_off);
            if (BITS == 4u) {
                xd2[0] = half2(h0.x, h1.x); xd2[4] = half2(h0.y, h1.y);
                xd2[8] = half2(h0.z, h1.z); xd2[12] = half2(h0.w, h1.w);
            } else {
                xd2[0] = h0.xy; xd2[4] = h0.zw; xd2[8] = h1.xy; xd2[12] = h1.zw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nki = ki + BK;
        const uint nk = (nki + k0) & k_mask;
        const ulong kw_cur = ulong(k >> 4u) * WORDS;
        const uint  kg_cur = k >> 6u;

        if (BITS == 4u && TM == 1u) {
            const uint4 cw1 = *reinterpret_cast<const device uint4*>(w_base + dw1 + kw_cur);
            if (packed_v2 && safe_v2) {
                const half2 sb1 = ok1 ? sb_v2_1[kg_cur] : half2(0.0h);
                const half2 sc0 = half2(psb_h2.x), bi0 = half2(psb_h2.y);
                const half2 sc1 = half2(sb1.x),    bi1 = half2(sb1.y);
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    half2 a04, a15, a26, a37, b04, b15, b26, b37;
                    df2_q4_unpack8_h2(pw4[wi], a04, a15, a26, a37);
                    df2_q4_unpack8_h2(cw1[wi], b04, b15, b26, b37);
                    const uint xbase = wi * 32u;
                    simdgroup_half8x8 xf, wf;
                    const half2 ha0 = fma(a04, sc0, bi0), hb0 = fma(b04, sc1, bi1);
                    simdgroup_load(xf, xs + xbase,       BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0]=ha0.x; wf.thread_elements()[1]=ha0.y; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0]=hb0.x; wf.thread_elements()[1]=hb0.y; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                    const half2 ha1 = fma(a15, sc0, bi0), hb1 = fma(b15, sc1, bi1);
                    simdgroup_load(xf, xs + xbase + 8u,  BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0]=ha1.x; wf.thread_elements()[1]=ha1.y; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0]=hb1.x; wf.thread_elements()[1]=hb1.y; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                    const half2 ha2 = fma(a26, sc0, bi0), hb2 = fma(b26, sc1, bi1);
                    simdgroup_load(xf, xs + xbase + 16u, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0]=ha2.x; wf.thread_elements()[1]=ha2.y; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0]=hb2.x; wf.thread_elements()[1]=hb2.y; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                    const half2 ha3 = fma(a37, sc0, bi0), hb3 = fma(b37, sc1, bi1);
                    simdgroup_load(xf, xs + xbase + 24u, BK_PAD, ulong2(0, 0), true);
                    wf.thread_elements()[0]=ha3.x; wf.thread_elements()[1]=ha3.y; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                    wf.thread_elements()[0]=hb3.x; wf.thread_elements()[1]=hb3.y; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                }
                if (nki < K) {
                    pw4    = *reinterpret_cast<const device uint4*>(w_base + ulong(nk >> 4u) * WORDS);
                    psb_h2 = ok0 ? sb_v2_0[nk >> 6u] : half2(0.0h);
                }
            } else {
                const ushort2 psb1 = ushort2(s_base[dg1 + kg_cur], b_base[dg1 + kg_cur]) & wm1;
                const float2  sf0  = as_type<float2>(uint2(psb)  << 16u);
                const float2  sf1  = as_type<float2>(uint2(psb1) << 16u);
                const float sc0 = MSB4_Q6 ? (4.0f * sf0.x) : sf0.x;
                const float bi0 = MSB4_Q6 ? fma(1.5f, sf0.x, sf0.y) : sf0.y;
                const float sc1 = MSB4_Q6 ? (4.0f * sf1.x) : sf1.x;
                const float bi1 = MSB4_Q6 ? fma(1.5f, sf1.x, sf1.y) : sf1.y;
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 4u; ++wi) {
                    const uint wa = pw4[wi], wb = cw1[wi];
                    const uint xbase = wi * 32u;
                    half2 a0, a1, b0, b1;
                    simdgroup_half8x8 xf, wf;
                    df2_q4_unpack4_h2(wa, a0, a1); df2_q4_unpack4_h2(wb, b0, b1);
                    {
                        const half2 ha = half2(fma(float2(a0), sc0, bi0)), hb = half2(fma(float2(b0), sc1, bi1));
                        simdgroup_load(xf, xs + xbase, BK_PAD, ulong2(0, 0), true);
                        wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                        wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                    }
                    {
                        const half2 ha = half2(fma(float2(a1), sc0, bi0)), hb = half2(fma(float2(b1), sc1, bi1));
                        simdgroup_load(xf, xs + xbase + 8u, BK_PAD, ulong2(0, 0), true);
                        wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                        wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                    }
                    df2_q4_unpack4_h2(wa >> 8u, a0, a1); df2_q4_unpack4_h2(wb >> 8u, b0, b1);
                    {
                        const half2 ha = half2(fma(float2(a0), sc0, bi0)), hb = half2(fma(float2(b0), sc1, bi1));
                        simdgroup_load(xf, xs + xbase + 16u, BK_PAD, ulong2(0, 0), true);
                        wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                        wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                    }
                    {
                        const half2 ha = half2(fma(float2(a1), sc0, bi0)), hb = half2(fma(float2(b1), sc1, bi1));
                        simdgroup_load(xf, xs + xbase + 24u, BK_PAD, ulong2(0, 0), true);
                        wf.thread_elements()[0]=ha.x; wf.thread_elements()[1]=ha.y; simdgroup_multiply_accumulate(acc[0][0], wf, xf, acc[0][0]);
                        wf.thread_elements()[0]=hb.x; wf.thread_elements()[1]=hb.y; simdgroup_multiply_accumulate(acc[0][1], wf, xf, acc[0][1]);
                    }
                }
                if (nki < K) {
                    pw4 = *reinterpret_cast<const device uint4*>(w_base + ulong(nk >> 4u) * WORDS);
                    psb = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]) & wm0;
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                const uint4 c4 = pw4;
                const uint2 c60 = pw60, c61 = pw61, c62 = pw62;
                const half2 cur_h2 = psb_h2;
                const float2 sf = as_type<float2>(uint2(psb) << 16u);
                if (t == 0u) {
                    if (BITS == 4u) {
                        pw4 = *reinterpret_cast<const device uint4*>(w_base + dw1 + kw_cur);
                    } else {
                        const device uint2* wp1 = reinterpret_cast<const device uint2*>(w_base + dw1 + kw_cur);
                        pw60 = wp1[0]; pw61 = wp1[1]; pw62 = wp1[2];
                    }
                    if (packed_v2 && safe_v2) psb_h2 = ok1 ? sb_v2_1[kg_cur] : half2(0.0h);
                    else psb = ushort2(s_base[dg1 + kg_cur], b_base[dg1 + kg_cur]) & wm1;
                } else if (nki < K) {
                    if (BITS == 4u) {
                        pw4 = *reinterpret_cast<const device uint4*>(w_base + ulong(nk >> 4u) * WORDS);
                    } else {
                        const device uint2* wpn = reinterpret_cast<const device uint2*>(w_base + ulong(nk >> 4u) * WORDS);
                        pw60 = wpn[0]; pw61 = wpn[1]; pw62 = wpn[2];
                    }
                    if (packed_v2 && safe_v2) psb_h2 = ok0 ? sb_v2_0[nk >> 6u] : half2(0.0h);
                    else psb = ushort2(s_base[nk >> 6u], b_base[nk >> 6u]) & wm0;
                }
                const float sc_f = (BITS == 4u && MSB4_Q6) ? (4.0f * sf.x) : sf.x;
                const float bi_f = (BITS == 4u && MSB4_Q6) ? fma(1.5f, sf.x, sf.y) : sf.y;
                if (BITS == 4u) {
                    if (packed_v2 && safe_v2) {
                        const half2 sc_h = half2(cur_h2.x), bi_h = half2(cur_h2.y);
                        #pragma clang loop unroll(full)
                        for (uint wi = 0u; wi < 4u; ++wi) {
                            half2 p04, p15, p26, p37;
                            df2_q4_unpack8_h2(c4[wi], p04, p15, p26, p37);
                            const uint xo = wi * 32u;
                            df2_mma_h2_2(fma(p04, sc_h, bi_h), xs + xo,       BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(fma(p15, sc_h, bi_h), xs + xo + 8u,  BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(fma(p26, sc_h, bi_h), xs + xo + 16u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(fma(p37, sc_h, bi_h), xs + xo + 24u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint wi = 0u; wi < 4u; ++wi) {
                            half2 p04, p15, p26, p37;
                            df2_q4_unpack8_h2(c4[wi], p04, p15, p26, p37);
                            const uint xo = wi * 32u;
                            df2_mma_h2_2(half2(fma(float2(p04), sc_f, bi_f)), xs + xo,       BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(half2(fma(float2(p15), sc_f, bi_f)), xs + xo + 8u,  BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(half2(fma(float2(p26), sc_f, bi_f)), xs + xo + 16u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            df2_mma_h2_2(half2(fma(float2(p37), sc_f, bi_f)), xs + xo + 24u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint ch = 0u; ch < 2u; ++ch) {
                        half4 q[4];
                        if (ch == 0u) q4_q6_unpack16_h4(c60.x, c60.y, c61.x, q[0], q[1], q[2], q[3]);
                        else          q4_q6_unpack16_h4(c61.y, c62.x, c62.y, q[0], q[1], q[2], q[3]);
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < 4u; j += 2u) {
                            const half4 h0 = half4(fma(float4(q[j]),      sc_f, bi_f));
                            const half4 h1 = half4(fma(float4(q[j + 1u]), sc_f, bi_f));
                            const uint xo = ch * 64u + j * 16u;
                            if (TM == 1u) {
                                df2_mma_h2(h0.xy, xs + xo,       BK_PAD, acc[0][t]);
                                df2_mma_h2(h0.zw, xs + xo + 8u,  BK_PAD, acc[0][t]);
                                df2_mma_h2(h1.xy, xs + xo + 16u, BK_PAD, acc[0][t]);
                                df2_mma_h2(h1.zw, xs + xo + 24u, BK_PAD, acc[0][t]);
                            } else {
                                df2_mma_h2_2(h0.xy, xs + xo,       BK_PAD, acc[0][t], acc[TM - 1u][t]);
                                df2_mma_h2_2(h0.zw, xs + xo + 8u,  BK_PAD, acc[0][t], acc[TM - 1u][t]);
                                df2_mma_h2_2(h1.xy, xs + xo + 16u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                                df2_mma_h2_2(h1.zw, xs + xo + 24u, BK_PAD, acc[0][t], acc[TM - 1u][t]);
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint BM>
static inline void df2_reg_store_bf16_tile(
    thread simdgroup_float8x8 acc[BM / 8u][2],
    threadgroup float* st, device bfloat* dst,
    uint M, uint out_n, uint v_col, uint sg, uint lane
) {
    constexpr uint TM = BM / 8u;
    const uint m_idx = lane & 7u, c_idx = lane >> 3u;
    const uint r0 = v_col + sg * 16u;
    #pragma clang loop unroll(full)
    for (uint tm = 0u; tm < TM; ++tm) {
        simdgroup_store(acc[tm][0], st + (sg * 128u),       8u, ulong2(0, 0), false);
        simdgroup_store(acc[tm][1], st + (sg * 128u + 64u), 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint row = tm * 8u + m_idx;
        if (row < M) {
            const ulong y_row = ulong(row) * ulong(out_n);
            if (r0 + c_idx       < out_n) dst[y_row + r0 + c_idx]       = bfloat(st[sg * 128u       +  c_idx       * 8u + m_idx]);
            if (r0 + c_idx + 4u  < out_n) dst[y_row + r0 + c_idx + 4u]  = bfloat(st[sg * 128u       + (c_idx + 4u) * 8u + m_idx]);
            if (r0 + c_idx + 8u  < out_n) dst[y_row + r0 + c_idx + 8u]  = bfloat(st[sg * 128u + 64u +  c_idx       * 8u + m_idx]);
            if (r0 + c_idx + 12u < out_n) dst[y_row + r0 + c_idx + 12u] = bfloat(st[sg * 128u + 64u + (c_idx + 4u) * 8u + m_idx]);
        }
        if (TM > 1u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Direct-Register BK=128 BN=64 Q4 down_proj (2,176 B SRAM -> 8 TGs/core, TG=128).
kernel void dflash_q4_down_m8(
    const device bfloat*   x         [[buffer(0)]],
    const device uint32_t* w         [[buffer(1)]],
    const device bfloat*   scales    [[buffer(2)]],
    const device bfloat*   biases    [[buffer(3)]],
    device bfloat*         y         [[buffer(4)]],
    constant QLinearParams& p        [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup half xs[8u * 136u]; // 2,176 B
    const uint v_col = gid.x * 64u, M = min(p.M, 8u);
    if (v_col >= p.N || M == 0u || p.K == 0u || (p.K & 127u) != 0u) return;
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : ulong(p.K >> 3u);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
    simdgroup_float8x8 acc[1][2];
    df2_reg_bk128_bn64_tile<4u, false, 8u, true>(x, w, scales, biases, nullptr, M, p.N, p.K, Kw, Kg, v_col, p.N, false, 0u, 0u, xs, sg, lane, acc);
    df2_reg_store_bf16_tile<8u>(acc, reinterpret_cast<threadgroup float*>(xs), y, M, p.N, v_col, sg, lane);
}

// Direct-Register BK=128 BN=64 MSB-4 subset LM head proj for M = 1..8 (legacy/subnormal fallback) and M = 9..16!
template <uint BM>
static inline void df2_msb4_subset_proj_reg_impl(
    const device bfloat*   x,
    const device uint32_t* w,
    const device bfloat*   scales,
    const device bfloat*   biases,
    device bfloat*         logits,
    const device float2*   row_stats,
    constant Df2Top16Params& p,
    threadgroup half*      xs,
    uint3 gid, uint sg, uint lane
) {
    const bool use_subset = (p.subset_prefix > 0u) && (p.subset_tail_start > p.subset_prefix) && (p.subset_tail_start < p.N);
    const uint active_n = use_subset ? (p.subset_prefix + (p.N - p.subset_tail_start)) : p.N;
    const uint v_col = gid.x * 64u, M = min(p.M, BM);
    if (v_col >= active_n || M == 0u || p.K == 0u || (p.K & 127u) != 0u) return;
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : ulong(p.K >> 3u);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
    simdgroup_float8x8 acc[BM / 8u][2];
    df2_reg_bk128_bn64_tile<4u, true, BM, true>(x, w, scales, biases, row_stats, M, p.N, p.K, Kw, Kg, v_col, active_n, use_subset, p.subset_prefix, p.subset_tail_start, xs, sg, lane, acc);
    df2_reg_store_bf16_tile<BM>(acc, reinterpret_cast<threadgroup float*>(xs), logits, M, active_n, v_col, sg, lane);
}

// 2-SG TG=(64,1,1) TN=4 BN=64 BK=128 pure PACKED_V2 MSB-4 subset projection (2,176 B SRAM, maxThr=768 = 12 TGs/core!).
// Dispatched ONLY when load-time packer certified bad_count == 0 across all rows; otherwise host routes
// fail-closed to dflash2_msb4_subset_proj_legacy_m8 with per-TG row_stats exact FP32 fallback.
// Grid = (ceil(active_n / 64), 1, 1), TG = (64, 1, 1).
kernel void dflash2_msb4_subset_proj_m8(
    const device bfloat*   x         [[buffer(0)]],
    const device uint32_t* w         [[buffer(1)]],
    device bfloat*         logits    [[buffer(2)]],
    constant Df2Top16Params& p       [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 64u, BK = 128u, BK_PAD = 136u;
    alignas(16) threadgroup half xs[8u * BK_PAD]; // 2,176 B

    const bool use_subset = (p.subset_prefix > 0u) && (p.subset_tail_start > p.subset_prefix) && (p.subset_tail_start < p.N);
    const uint active_n   = use_subset ? (p.subset_prefix + (p.N - p.subset_tail_start)) : p.N;
    const uint M = min(p.M, 8u);
    if (gid.x * BN >= active_n || M == 0u || p.K != 2048u) return;

    const device uint2* w_row0;
    uint s1, s2, s3;
    {
        const uint sm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
        const uint vr0 = gid.x * BN + sg * 32u + sm;
        const uint vr1 = vr0 + 8u, vr2 = vr0 + 16u, vr3 = vr0 + 24u;
        const uint gn0 = (use_subset && vr0 >= p.subset_prefix) ? (p.subset_tail_start + (vr0 - p.subset_prefix)) : vr0;
        const uint gn1 = (use_subset && vr1 >= p.subset_prefix) ? (p.subset_tail_start + (vr1 - p.subset_prefix)) : vr1;
        const uint gn2 = (use_subset && vr2 >= p.subset_prefix) ? (p.subset_tail_start + (vr2 - p.subset_prefix)) : vr2;
        const uint gn3 = (use_subset && vr3 >= p.subset_prefix) ? (p.subset_tail_start + (vr3 - p.subset_prefix)) : vr3;
        const uint g0  = (vr0 < active_n && gn0 < p.N) ? gn0 : (p.N - 1u);
        const uint g1  = (vr1 < active_n && gn1 < p.N) ? gn1 : (p.N - 1u);
        const uint g2  = (vr2 < active_n && gn2 < p.N) ? gn2 : (p.N - 1u);
        const uint g3  = (vr3 < active_n && gn3 < p.N) ? gn3 : (p.N - 1u);
        w_row0 = reinterpret_cast<const device uint2*>(w + ulong(g0) * 288ul);
        s1 = (g1 - g0) * 144u;
        s2 = (g2 - g0) * 144u;
        s3 = (g3 - g0) * 144u;
    }

    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);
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
        half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
        xd0[0] = half2(h0.x, h1.x); xd0[4] = half2(h0.y, h1.y); xd0[8] = half2(h0.z, h1.z); xd0[12] = half2(h0.w, h1.w);
        q4_uint4_to_f32x2(x_s0[dx4 + (k >> 3u)] & xm1, f0, f1);
        h0 = q4_clamp_h4(f0); h1 = q4_clamp_h4(f1);
        xd0[272] = half2(h0.x, h1.x); xd0[276] = half2(h0.y, h1.y); xd0[280] = half2(h0.z, h1.z); xd0[284] = half2(h0.w, h1.w);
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
                h = fma(df2_q4_lo2_h2(w0), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_lo2_h2(w1), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_lo2_h2(w2), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_lo2_h2(w3), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 8u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_hi2_h2(w1), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_hi2_h2(w2), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_hi2_h2(w3), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 16u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_lo2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_lo2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_lo2_h2(w2 >> 8u), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_lo2_h2(w3 >> 8u), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 24u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_hi2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_hi2_h2(w2 >> 8u), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_hi2_h2(w3 >> 8u), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    simdgroup_store(acc0, st + sg * 256u +   0u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc1, st + sg * 256u +  64u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc2, st + sg * 256u + 128u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc3, st + sg * 256u + 192u, 8u, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint m_idx = lane & 7u, c_idx = lane >> 3u;
    const uint r0 = gid.x * BN + sg * 32u;
    if (m_idx < M) {
        const ulong y_row = ulong(m_idx) * ulong(active_n);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint col_a = r0 + t * 8u + c_idx;
            const uint col_b = col_a + 4u;
            if (col_a < active_n) logits[y_row + col_a] = bfloat(st[sg * 256u + t * 64u +  c_idx       * 8u + m_idx]);
            if (col_b < active_n) logits[y_row + col_b] = bfloat(st[sg * 256u + t * 64u + (c_idx + 4u) * 8u + m_idx]);
        }
    }
}

kernel void dflash2_msb4_subset_proj_legacy_m8(
    const device bfloat*   x         [[buffer(0)]],
    const device uint32_t* w         [[buffer(1)]],
    const device bfloat*   scales    [[buffer(2)]],
    const device bfloat*   biases    [[buffer(3)]],
    device bfloat*         logits    [[buffer(4)]],
    const device float2*   row_stats [[buffer(5)]],
    constant Df2Top16Params& p       [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup half xs[8u * 136u]; // 2,176 B -> 8 TGs/core
    df2_msb4_subset_proj_reg_impl<8u>(x, w, scales, biases, logits, row_stats, p, xs, gid, sg, lane);
}

kernel void dflash2_msb4_subset_proj_m16(
    const device bfloat*   x         [[buffer(0)]],
    const device uint32_t* w         [[buffer(1)]],
    const device bfloat*   scales    [[buffer(2)]],
    const device bfloat*   biases    [[buffer(3)]],
    device bfloat*         logits    [[buffer(4)]],
    const device float2*   row_stats [[buffer(5)]],
    constant Df2Top16Params& p       [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup half xs[16u * 136u]; // 4,352 B -> 7 TGs/core
    df2_msb4_subset_proj_reg_impl<16u>(x, w, scales, biases, logits, row_stats, p, xs, gid, sg, lane);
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

// Unified Direct-Register BK=128 BN=64 Stage 1 Top-16 for BOTH M<=8 (2,304 B) and M<=16 (4,352 B).
// 0-ULP bit-identical to `dflash2_msb4_subset_proj_m{8,16} + from_logits`!
template <uint BITS, bool MSB4_Q6, uint BM>
static inline void df2_lm_head_top16_stage1_reg_impl(
    const device bfloat*   x,
    const device uint32_t* w,
    const device bfloat*   scales,
    const device bfloat*   biases,
    device float*          part_vals,
    device int*            part_ids,
    const device float2*   row_stats,
    constant Df2Top16Params& p,
    threadgroup float*     smem,
    uint3 gid, uint sg, uint lane
) {
    constexpr uint BN = 64u, TM = BM / 8u, WORDS = (BITS == 4u) ? 2u : 3u;
    constexpr uint ROWS_PER_SG = BM / 4u;
    const uint M = min(p.M, BM);
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * WORDS);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
    const bool use_subset = (p.subset_prefix > 0u) && (p.subset_tail_start > p.subset_prefix) && (p.subset_tail_start < p.N);
    const uint active_n   = use_subset ? (p.subset_prefix + (p.N - p.subset_tail_start)) : p.N;

    float tv[ROWS_PER_SG];
    int   ti[ROWS_PER_SG];
    #pragma clang loop unroll(full)
    for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) { tv[dr] = -INFINITY; ti[dr] = -1; }
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(smem);

    for (uint v_col = gid.x * BN; v_col < active_n; v_col += p.num_blocks * BN) {
        simdgroup_float8x8 acc[TM][2];
        df2_reg_bk128_bn64_tile<BITS, MSB4_Q6, BM, true>(
            x, w, scales, biases, row_stats, M, p.N, p.K, Kw, Kg,
            v_col, active_n, use_subset, p.subset_prefix, p.subset_tail_start,
            xs, sg, lane, acc);

        #pragma clang loop unroll(full)
        for (uint tm = 0u; tm < TM; ++tm) {
            simdgroup_store(acc[tm][0], smem + (sg * 16u + 0u) * 9u, 9u, ulong2(0, 0), false);
            simdgroup_store(acc[tm][1], smem + (sg * 16u + 8u) * 9u, 9u, ulong2(0, 0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint dr_loc = 0u; dr_loc < 2u; ++dr_loc) {
                const uint dr = tm * 2u + dr_loc;
                const uint r_loc = dr_loc * 4u + sg;
                const uint r = tm * 8u + r_loc;
                if (r >= M) continue;
                const float fv0 = simd_broadcast(tv[dr], 15u);
                const uint vc0 = v_col + lane, vc1 = v_col + 32u + lane;
                const uint gn0 = (use_subset && vc0 >= p.subset_prefix) ? (p.subset_tail_start + (vc0 - p.subset_prefix)) : vc0;
                const uint gn1 = (use_subset && vc1 >= p.subset_prefix) ? (p.subset_tail_start + (vc1 - p.subset_prefix)) : vc1;
                const bool in0 = (vc0 < active_n) && (gn0 < p.N);
                const bool in1 = (vc1 < active_n) && (gn1 < p.N);
                const float v0 = in0 ? float(bfloat(smem[lane * 9u + r_loc])) : -INFINITY;
                const float v1 = in1 ? float(bfloat(smem[(32u + lane) * 9u + r_loc])) : -INFINITY;
                const bool ok0 = in0 && df2_not_nan(v0);
                const bool ok1 = in1 && df2_not_nan(v1);
                if (!simd_any((ok0 && v0 >= fv0) || (ok1 && v1 >= fv0))) continue;

                const int fi0 = simd_broadcast(ti[dr], 15u);
                uint mask0 = uint(simd_vote::vote_t(simd_ballot(ok0 && (v0 > fv0 || (v0 == fv0 && (fi0 < 0 || int(gn0) < fi0))))));
                while (mask0 != 0u) {
                    const uint l = ctz(mask0); mask0 &= (mask0 - 1u);
                    df2_reg_top16_insert(tv[dr], ti[dr], simd_broadcast(v0, l), int(simd_broadcast(gn0, l)), lane);
                }
                const float fv1 = simd_broadcast(tv[dr], 15u);
                const int   fi1 = simd_broadcast(ti[dr], 15u);
                uint mask1 = uint(simd_vote::vote_t(simd_ballot(ok1 && (v1 > fv1 || (v1 == fv1 && (fi1 < 0 || int(gn1) < fi1))))));
                while (mask1 != 0u) {
                    const uint l = ctz(mask1); mask1 &= (mask1 - 1u);
                    df2_reg_top16_insert(tv[dr], ti[dr], simd_broadcast(v1, l), int(simd_broadcast(gn1, l)), lane);
                }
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
                part_vals[dst + lane] = tv[dr];
                part_ids[dst + lane]  = ti[dr];
            }
        }
    }
}

#define DF2_TOP16_STAGE1_KERNEL(NAME, BITS, MSB4_Q6, BM, SMEM_F) \
kernel void NAME( \
    const device bfloat*   x         [[buffer(0)]], \
    const device uint32_t* w         [[buffer(1)]], \
    const device bfloat*   scales    [[buffer(2)]], \
    const device bfloat*   biases    [[buffer(3)]], \
    device float*          part_vals [[buffer(4)]], \
    device int*            part_ids  [[buffer(5)]], \
    const device float2*   row_stats [[buffer(6)]], \
    constant Df2Top16Params& p       [[buffer(7)]], \
    uint3 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    alignas(16) threadgroup float smem[SMEM_F]; \
    df2_lm_head_top16_stage1_reg_impl<BITS, MSB4_Q6, BM>(x, w, scales, biases, part_vals, part_ids, row_stats, p, smem, gid, sg, lane); \
}

DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_q6_m8,    6u, false,  8u,  576u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_msb4_m8,  4u, true,   8u,  576u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_q6_m16,   6u, false, 16u, 1088u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_msb4_m16, 4u, true,  16u, 1088u)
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

// Stage 2 (Fused): Exact k-way merge (zero-barrier 1-SG fast path for num_blocks <= 32,
// 4-SG path for 33..128) + optional exact FP32 Q6 rescore & optional S_dyn (<= 64 extra
// per-request high-ID history tokens scored in exact FP32 Q6) + deterministic re-sort!
// Eliminates the separate rescore_q6 PSO, dispatch, GPU barrier, and 32 merge barriers.
// Grid = (1, M, 1), TG = (128, 1, 1) (4 simdgroups).
static inline float df2_q6_row_score(
    const device bfloat*   xr,
    const device uint32_t* w_q6,
    const device bfloat*   scales,
    const device bfloat*   biases,
    uint tok_id, uint K, ulong Kw, ulong Kg, uint lk
) {
    const device uint32_t* w_row = w_q6 + ulong(tok_id) * Kw;
    const device bfloat*   s_row = scales + ulong(tok_id) * Kg;
    const device bfloat*   b_row = biases + ulong(tok_id) * Kg;
    float acc = 0.0f;
    for (uint k = 0u; k < K; k += 512u) {
        const uint col = k + lk;
        if (col < K) {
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
    return q4_round_bf16(simd_sum(acc));
}

kernel void dflash2_lm_head_top16_stage2(
    const device float*    part_vals [[buffer(0)]],
    const device int*      part_ids  [[buffer(1)]],
    device int*            out_ids   [[buffer(2)]],
    device float*          out_vals  [[buffer(3)]],
    const device bfloat*   x         [[buffer(4)]],
    const device uint32_t* w_q6      [[buffer(5)]],
    const device bfloat*   scales    [[buffer(6)]],
    const device bfloat*   biases    [[buffer(7)]],
    const device int*      dyn_ids   [[buffer(8)]],
    constant Df2Top16Params& p       [[buffer(9)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]]
) {
    const uint row        = gid.y;
    const uint num_blocks = p.num_blocks;
    if (row >= p.M) return;

    threadgroup float tg_v[16];
    threadgroup int   tg_i[16];

    if (num_blocks <= 32u) {
        // Zero-barrier 1-SG 32-way merge: all 16 rounds run purely via simd_shuffle_down!
        if (sg == 0u) {
            float rv[16];
            int   ri[16];
            const bool active = (lane < num_blocks);
            if (active) {
                const ulong src = (ulong(row) * ulong(num_blocks) + ulong(lane)) * 16ul;
                #pragma unroll
                for (uint k = 0u; k < 16u; ++k) {
                    rv[k] = part_vals[src + k];
                    ri[k] = part_ids[src + k];
                }
            }
            uint ptr = 0u;
            for (uint out_k = 0u; out_k < 16u; ++out_k) {
                float v  = (active && ptr < 16u) ? rv[ptr] : -INFINITY;
                int   id = (active && ptr < 16u) ? ri[ptr] : -1;
                uint  wt = lane;
                #pragma unroll
                for (ushort off = 16u; off > 0u; off >>= 1u) {
                    const float ov  = simd_shuffle_down(v, off);
                    const int   oid = simd_shuffle_down(id, off);
                    const uint  owt = simd_shuffle_down(wt, off);
                    if (oid >= 0 && (id < 0 || ov > v || (ov == v && oid < id))) {
                        v = ov; id = oid; wt = owt;
                    }
                }
                const uint winner = simd_broadcast_first(wt);
                if (lane == 0u) { tg_v[out_k] = v; tg_i[out_k] = id; }
                if (lane == winner && ptr < 16u) ++ptr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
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
        threadgroup float sg_v[4];
        threadgroup int   sg_i[4];
        threadgroup uint  sg_t[4];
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
            if (lane == 0u) { sg_v[sg] = v; sg_i[sg] = id; sg_t[sg] = wt; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float bv = sg_v[0]; int bi = sg_i[0]; uint bt = sg_t[0];
                #pragma unroll
                for (uint s = 1u; s < 4u; ++s) {
                    const float ov = sg_v[s]; const int oid = sg_i[s]; const uint owt = sg_t[s];
                    if (oid >= 0 && (bi < 0 || ov > bv || (ov == bv && oid < bi))) {
                        bv = ov; bi = oid; bt = owt;
                    }
                }
                tg_v[out_k] = bv;
                tg_i[out_k] = bi;
                tg_winner   = bt;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == tg_winner && ptr < 16u) ++ptr;
        }
    }

    const ulong out_base = ulong(row) * 16ul;
    if (p.K == 0u || (p.K & 63u) != 0u) {
        if (tid < 16u) {
            out_ids[out_base + tid]  = tg_i[tid];
            out_vals[out_base + tid] = tg_v[tid];
        }
        return;
    }

    // Fused exact FP32 Q6 rescore + optional S_dyn shortlist (p.subset_prefix = n_dyn <= 64).
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * 3ul);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
    const device bfloat* xr = x + ulong(row) * ulong(p.K);
    const uint lk = lane << 4u;

    int my_ids[4];
    #pragma unroll
    for (uint step = 0u; step < 4u; ++step) my_ids[step] = tg_i[sg * 4u + step];

    #pragma unroll
    for (uint step = 0u; step < 4u; ++step) {
        const uint c_idx = sg * 4u + step;
        const int tok_id = my_ids[step];
        float res_v = -INFINITY;
        int   res_i = -1;
        if (tok_id >= 0 && uint(tok_id) < p.N) {
            const float v = df2_q6_row_score(xr, w_q6, scales, biases, uint(tok_id), p.K, Kw, Kg, lk);
            if (df2_not_nan(v)) {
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

    const uint n_dyn = min(p.subset_prefix, 64u);
    if (n_dyn == 0u) {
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
        return;
    }

    threadgroup float dyn_v[64];
    threadgroup int   dyn_i[64];
    for (uint d_idx = sg; d_idx < n_dyn; d_idx += 4u) {
        const int tok_id = dyn_ids[d_idx];
        bool ok = (tok_id >= 0 && uint(tok_id) < p.N);
        if (ok) {
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                if (tg_i[k] == tok_id) { ok = false; break; }
            }
        }
        if (ok) {
            for (uint j = 0u; j < d_idx; ++j) {
                if (dyn_ids[j] == tok_id) { ok = false; break; }
            }
        }
        float res_v = -INFINITY;
        int   res_i = -1;
        if (ok) {
            const float v = df2_q6_row_score(xr, w_q6, scales, biases, uint(tok_id), p.K, Kw, Kg, lk);
            if (df2_not_nan(v)) {
                res_v = v;
                res_i = tok_id;
            }
        }
        if (lane == 0u) {
            dyn_v[d_idx] = res_v;
            dyn_i[d_idx] = res_i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float tv = -INFINITY;
        int   ti = -1;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            if (tg_i[k] >= 0) df2_reg_top16_insert(tv, ti, tg_v[k], tg_i[k], lane);
        }
        for (uint k = 0u; k < n_dyn; ++k) {
            if (dyn_i[k] >= 0) df2_reg_top16_insert(tv, ti, dyn_v[k], dyn_i[k], lane);
        }
        if (lane < 16u) {
            out_ids[out_base + lane]  = ti;
            out_vals[out_base + lane] = tv;
        }
    }
}

// ============================================================================
// 6b. Shared-Head DF2 + MTP_1207 Calibrated Z-Union Kernels (maxThr=1024)
//     Piggybacks MTP d1 rows (6..7) inside DF2's M=8 MSB-4 lm_head tile at
//     0.00 MB extra weight reads, then deduplicates MTP Top-16 U DF2 Top-16 U S_dyn,
//     scores in exact FP32 Q6 across 4 SGs, normalizes against full-subset Z,
//     and emits sorted Top-24 (out_ids, out_probs) + out_top1 for 0-sync GPU chain!
// ============================================================================

struct alignas(16) Df2MtpUnionParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t w_stride;
    uint32_t g_stride;
    uint32_t num_blocks;
    uint32_t n_dyn;
    uint32_t extra_stride;
    uint32_t extra_off;
    uint32_t n_extra;
    uint32_t flags;
    uint32_t _pad;
};
static_assert(sizeof(Df2MtpUnionParams) == 48u, "Df2MtpUnionParams must be 48 bytes");

static inline void df2_z_accum_val(float v, thread float& bm, thread float& bl) {
    if (!df2_not_nan(v)) return;
    if (v > bm) {
        bl = (bm > -INFINITY) ? (bl * metal::fast::exp(bm - v) + 1.0f) : 1.0f;
        bm = v;
    } else if (bm > -INFINITY) {
        bl += metal::fast::exp(v - bm);
    }
}

static inline void df2_z_accum_f4(float4 v, thread float& bm, thread float& bl) {
    const float x0 = df2_not_nan(v.x) ? v.x : -INFINITY;
    const float x1 = df2_not_nan(v.y) ? v.y : -INFINITY;
    const float x2 = df2_not_nan(v.z) ? v.z : -INFINITY;
    const float x3 = df2_not_nan(v.w) ? v.w : -INFINITY;
    const float mx = max(max(x0, x1), max(x2, x3));
    if (mx == -INFINITY) return;
    if (mx > bm) {
        bl = (bm > -INFINITY) ? (bl * metal::fast::exp(bm - mx)) : 0.0f;
        bm = mx;
    }
    bl += ((x0 > -INFINITY) ? metal::fast::exp(x0 - bm) : 0.0f)
        + ((x1 > -INFINITY) ? metal::fast::exp(x1 - bm) : 0.0f)
        + ((x2 > -INFINITY) ? metal::fast::exp(x2 - bm) : 0.0f)
        + ((x3 > -INFINITY) ? metal::fast::exp(x3 - bm) : 0.0f);
}

static inline void df2_reg_top24_insert(thread float& tv, thread int& ti, float v, int id, uint lane) {
    const float prev_v = simd_shuffle_up(tv, 1u);
    const int   prev_i = simd_shuffle_up(ti, 1u);
    const bool  ge     = (lane < 24u) && (ti < 0 || v > tv || (v == tv && id < ti));
    const uint  mask   = uint(simd_vote::vote_t(simd_ballot(ge)));
    if (mask == 0u) return;
    const uint pos = ctz(mask);
    if (lane == pos) { tv = v; ti = id; }
    else if (lane > pos && lane < 24u) { tv = prev_v; ti = prev_i; }
}

// Per-block Top-16 + exact full-subset online softmax partition `(m_blk, l_blk)` scan over
// `logits[(row + p.w_stride) * active_n ..]` (`p.K = active_n`, `p.w_stride = row_off`).
// Grid = (ceil(nb/4), M, 1), TG = (128, 1, 1), 0 TG SRAM -> maxThr=1024.
kernel void dflash2_lm_head_top16_z_from_logits(
    const device bfloat*     logits    [[buffer(0)]],
    device float*            part_vals [[buffer(1)]],
    device int*              part_ids  [[buffer(2)]],
    device float*            part_z    [[buffer(3)]],
    constant Df2Top16Params& p         [[buffer(4)]],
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
    const ulong zb = (ulong(row) * ulong(p.num_blocks) + ulong(blk)) * 2ul;
    if (c_beg >= c_end) {
        if (lane < 16u) {
            const ulong dst = (ulong(row) * ulong(p.num_blocks) + ulong(blk)) * 16ul;
            part_vals[dst + lane] = -INFINITY;
            part_ids[dst + lane]  = -1;
        }
        if (lane == 0u) { part_z[zb] = -INFINITY; part_z[zb + 1u] = 0.0f; }
        return;
    }

    const device bfloat* row_p = logits + ulong(row + p.w_stride) * ulong(active_n);
    float tv = -INFINITY;
    int   ti = -1;
    float bm = -INFINITY;
    float bl = 0.0f;
    uint base = c_beg;
    if ((ulong(row_p + base) & 15ul) == 0ul) {
        for (; base + 256u <= c_end; base += 256u) {
            const uint col0 = base + lane * 8u;
            float4 lo, hi;
            q4_ld_bf16x8(row_p + col0, lo, hi);
            df2_z_accum_f4(lo, bm, bl);
            df2_z_accum_f4(hi, bm, bl);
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
            df2_z_accum_f4(v4, bm, bl);
            df2_top16_scan_f4(v4, col0, use_subset, p.subset_prefix, p.subset_tail_start, tv, ti, lane);
        }
    }
    for (; base < c_end; base += 32u) {
        const uint col = base + lane;
        const bool in_b = (col < c_end);
        const float v = in_b ? float(row_p[col]) : -INFINITY;
        if (in_b) df2_z_accum_val(v, bm, bl);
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
    const float gmax = simd_max(bm);
    const float gl = simd_sum((bm > -INFINITY && gmax > -INFINITY) ? (bl * metal::fast::exp(bm - gmax)) : 0.0f);
    if (lane == 0u) { part_z[zb] = gmax; part_z[zb + 1u] = gl; }
}

// Fused Stage-2 MTP Shortlist-Union Exact Q6 Rescorer + Full-Subset Z Calibration.
// Deduplicates (MTP Top-16 from 49k/32k+276) U (DF2 Top-16 extra_ids) U (S_dyn <= 64),
// evaluates exact FP32 Q6 logits across 4 SGs, replaces MSB4 mass with exact Q6 mass in Z,
// and emits sorted Top-24 (out_ids, out_probs) + out_top1[row] for 0-sync GPU chaining.
// Grid = (1, M, 1), TG = (128, 1, 1), 912 B TG SRAM -> maxThr=1024.
kernel void dflash2_mtp_union_q6_stage2(
    const device float*         part_vals [[buffer(0)]],
    const device int*           part_ids  [[buffer(1)]],
    const device float*         part_z    [[buffer(2)]],
    const device int*           extra_ids [[buffer(3)]],
    const device int*           dyn_ids   [[buffer(4)]],
    const device bfloat*        x         [[buffer(5)]],
    const device uint32_t*      w_q6      [[buffer(6)]],
    const device bfloat*        scales    [[buffer(7)]],
    const device bfloat*        biases    [[buffer(8)]],
    device int*                 out_ids   [[buffer(9)]],
    device float*               out_probs [[buffer(10)]],
    device int*                 out_top1  [[buffer(11)]],
    constant Df2MtpUnionParams& p         [[buffer(12)]],
    uint3 gid                             [[threadgroup_position_in_grid]],
    uint  tid                             [[thread_index_in_threadgroup]],
    uint  sg                              [[simdgroup_index_in_threadgroup]],
    uint  lane                            [[thread_index_in_simdgroup]]
) {
    const uint row = gid.y;
    const uint nb  = min(p.num_blocks, 32u);
    if (row >= p.M || nb == 0u) return;

    threadgroup int   tg_i[16];
    threadgroup float tg_approx[16];
    threadgroup int   tg_cand[96];
    threadgroup float tg_q6[96];
    threadgroup float tg_z[2];
    threadgroup uint  tg_cnt[2];

    // 1. SG 0: zero-barrier 32-way Top-16 merge + exact 32-block Z merge!
    if (sg == 0u) {
        float rv[16];
        int   ri[16];
        const bool active = (lane < nb);
        if (active) {
            const ulong src = (ulong(row) * ulong(p.num_blocks) + ulong(lane)) * 16ul;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                rv[k] = part_vals[src + k];
                ri[k] = part_ids[src + k];
            }
        }
        uint ptr = 0u;
        for (uint out_k = 0u; out_k < 16u; ++out_k) {
            float v  = (active && ptr < 16u) ? rv[ptr] : -INFINITY;
            int   id = (active && ptr < 16u) ? ri[ptr] : -1;
            uint  wt = lane;
            #pragma unroll
            for (ushort off = 16u; off > 0u; off >>= 1u) {
                const float ov  = simd_shuffle_down(v, off);
                const int   oid = simd_shuffle_down(id, off);
                const uint  owt = simd_shuffle_down(wt, off);
                if (oid >= 0 && (id < 0 || ov > v || (ov == v && oid < id))) {
                    v = ov; id = oid; wt = owt;
                }
            }
            const uint winner = simd_broadcast_first(wt);
            if (lane == 0u) { tg_approx[out_k] = v; tg_i[out_k] = id; }
            if (lane == winner && ptr < 16u) ++ptr;
        }
        const ulong zb = (ulong(row) * ulong(p.num_blocks) + ulong(lane)) * 2ul;
        const float bm = active ? part_z[zb] : -INFINITY;
        const float bl = active ? part_z[zb + 1u] : 0.0f;
        const float gm = simd_max(bm);
        const float gl = simd_sum((bm > -INFINITY && gm > -INFINITY) ? (bl * metal::fast::exp(bm - gm)) : 0.0f);
        if (lane == 0u) { tg_z[0] = gm; tg_z[1] = gl; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Thread 0: deduplicate MTP Top-16 U DF2 Top-16 (extra_ids) U S_dyn (<= 96 total).
    if (tid == 0u) {
        uint n_c = 0u;
        for (uint k = 0u; k < 16u; ++k) {
            const int id = tg_i[k];
            if (id < 0 || uint(id) >= p.N) continue;
            bool dup = false;
            for (uint j = 0u; j < n_c; ++j) if (tg_cand[j] == id) { dup = true; break; }
            if (!dup) { tg_cand[n_c] = id; tg_approx[n_c] = tg_approx[k]; ++n_c; }
        }
        const uint n_mtp = n_c;
        const uint n_ext = min(p.n_extra, 16u);
        if (n_ext > 0u) {
            const ulong eb = ulong(row) * ulong(p.extra_stride) + ulong(p.extra_off);
            for (uint k = 0u; k < n_ext && n_c < 96u; ++k) {
                const int id = extra_ids[eb + k];
                if (id < 0 || uint(id) >= p.N) continue;
                bool dup = false;
                for (uint j = 0u; j < n_c; ++j) if (tg_cand[j] == id) { dup = true; break; }
                if (!dup) { tg_cand[n_c] = id; ++n_c; }
            }
        }
        const uint n_dyn = min(p.n_dyn, 64u);
        for (uint k = 0u; k < n_dyn && n_c < 96u; ++k) {
            const int id = dyn_ids[k];
            if (id < 0 || uint(id) >= p.N) continue;
            bool dup = false;
            for (uint j = 0u; j < n_c; ++j) if (tg_cand[j] == id) { dup = true; break; }
            if (!dup) { tg_cand[n_c] = id; ++n_c; }
        }
        tg_cnt[0] = n_c;
        tg_cnt[1] = n_mtp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. All 4 SGs: exact FP32 Q6 scoring of all deduplicated union candidates.
    const uint  n_cand = tg_cnt[0];
    const uint  n_mtp  = tg_cnt[1];
    const ulong Kw     = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * 3ul);
    const ulong Kg     = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);
    const device bfloat* xr = x + ulong(row) * ulong(p.K);
    const uint lk = lane << 4u;

    for (uint c = sg; c < n_cand; c += 4u) {
        const float v = df2_q6_row_score(xr, w_q6, scales, biases, uint(tg_cand[c]), p.K, Kw, Kg, lk);
        if (lane == 0u) tg_q6[c] = df2_not_nan(v) ? v : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. SG 0: exact full-subset calibrated Z update + Top-24 sort + out_top1 emit.
    if (sg == 0u) {
        const ulong ob = ulong(row) * 24ul;
        float m_c = -INFINITY;
        for (uint c = lane; c < n_cand; c += 32u) m_c = max(m_c, tg_q6[c]);
        const float z_max   = tg_z[0];
        const float z_l     = tg_z[1];
        const float m_final = max(z_max, simd_max(m_c));
        if (n_cand == 0u || m_final == -INFINITY) {
            if (lane < 24u) { out_ids[ob + lane] = -1; out_probs[ob + lane] = 0.0f; }
            if (lane == 0u) out_top1[row] = 0;
            return;
        }
        const float z_sub     = (z_max > -INFINITY) ? (z_l * metal::fast::exp(z_max - m_final)) : 0.0f;
        const float z_mtp_old = simd_sum((lane < n_mtp && df2_not_nan(tg_approx[lane]) && tg_approx[lane] > -INFINITY)
            ? metal::fast::exp(tg_approx[lane] - m_final) : 0.0f);
        const float z_bg      = max(0.0f, z_sub - z_mtp_old);
        float z_c_part = 0.0f;
        for (uint c = lane; c < n_cand; c += 32u) {
            if (tg_q6[c] > -INFINITY) z_c_part += metal::fast::exp(tg_q6[c] - m_final);
        }
        const float z_tot = z_bg + simd_sum(z_c_part);
        const float inv_z = (z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f;

        float tv = -INFINITY;
        int   ti = -1;
        for (uint c = 0u; c < n_cand; ++c) {
            const float qv = tg_q6[c];
            if (qv > -INFINITY) {
                df2_reg_top24_insert(tv, ti, metal::fast::exp(qv - m_final) * inv_z, tg_cand[c], lane);
            }
        }
        if (lane < 24u) {
            out_ids[ob + lane]   = ti;
            out_probs[ob + lane] = (ti >= 0) ? tv : 0.0f;
        }
        if (lane == 0u) out_top1[row] = (ti >= 0) ? ti : 0;
    }
}

static inline void df2_q4_unpack8_noshuf(uint w, thread half4& q0, thread half4& q1) {
    const half2 lo0 = df2_q4_lo2_h2(w);
    const half2 hi0 = df2_q4_hi2_h2(w);
    const uint  ws  = w >> 8u;
    const half2 lo1 = df2_q4_lo2_h2(ws);
    const half2 hi1 = df2_q4_hi2_h2(ws);
    q0 = half4(lo0.x, lo0.y, hi0.x, hi0.y);
    q1 = half4(lo1.x, lo1.y, hi1.x, hi1.y);
}

// Fused 1-Pass Zero-Logits-Buffer MSB-4 PACKED_V2 Top-16 + Z Stage 1 (M = 1..2, K = 2048).
// Eliminates BF16 logits_buf DRAM write/read + top16_z_from_logits dispatch + 1 GPU barrier for
// chained MTP d2/d3 union heads, emitting exact drop-in inputs for `dflash2_mtp_union_q6_stage2`.
// Dynamic per-row rescaling handles |x| > 256 with zero FP16 overflow for any finite x.
// Grid = (num_blocks, 1, 1) (num_blocks <= 32, default 16 -> 0 tail wave on 8-core Apple7), TG = (256, 1, 1).
template <uint M>
kernel void dflash2_mtp_union_stage1_msb4_h16(
    const device bfloat*     x         [[buffer(0)]],
    const device uint32_t*   w         [[buffer(1)]],
    device float*            part_vals [[buffer(2)]],
    device int*              part_ids  [[buffer(3)]],
    device float*            part_z    [[buffer(4)]],
    constant Df2Top16Params& p         [[buffer(5)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint NSG = 8u;
    const uint blk = gid.x;
    if (blk >= p.num_blocks) return;
    const uint tid = sg * 32u + lane;

    const bool use_subset = (p.subset_prefix > 0u) && (p.subset_tail_start > p.subset_prefix) && (p.subset_tail_start < p.N);
    const uint active_n   = use_subset ? (p.subset_prefix + (p.N - p.subset_tail_start)) : p.N;
    const uint chunk = ((active_n + p.num_blocks - 1u) / p.num_blocks + 31u) & ~31u;
    const uint c_beg = blk * chunk;
    const uint c_end = min(active_n, c_beg + chunk);

    if (c_beg >= c_end) {
        if (sg < M) {
            if (lane < 16u) {
                const ulong dst = (ulong(sg) * ulong(p.num_blocks) + ulong(blk)) * 16ul;
                part_vals[dst + lane] = -INFINITY;
                part_ids[dst + lane]  = -1;
            }
            if (lane == 0u) {
                const ulong zb = (ulong(sg) * ulong(p.num_blocks) + ulong(blk)) * 2ul;
                part_z[zb] = -INFINITY;
                part_z[zb + 1u] = 0.0f;
            }
        }
        return;
    }

    alignas(16) threadgroup half4 x_h[M * 512u];
    threadgroup float sx_tg[M * 32u];
    threadgroup float rmax_tg[M][NSG];
    threadgroup float tg_rscale[M];

    // 1-shot cooperative load + pre-permute [0..7] -> (0,4,1,5), (2,6,3,7) + group sx + dynamic |x|>256 rescaling.
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < M; ++r) {
        float4 f0, f1;
        q4_ld_bf16x8(x + ulong(r) * 2048ul + ulong(tid) * 8ul, f0, f1);
        const float4 a0 = fabs(f0), a1 = fabs(f1);
        const float4 am = max(a0, a1);
        const uint4  u0 = as_type<uint4>(a0), u1 = as_type<uint4>(a1);
        const bool   has_nf = (u0.x >= 0x7F800000u) || (u0.y >= 0x7F800000u) || (u0.z >= 0x7F800000u) || (u0.w >= 0x7F800000u)
                            || (u1.x >= 0x7F800000u) || (u1.y >= 0x7F800000u) || (u1.z >= 0x7F800000u) || (u1.w >= 0x7F800000u);
        const float lmax = simd_max(has_nf ? as_type<float>(0x7F800000u) : max(max(am.x, am.y), max(am.z, am.w)));
        if (lane == 0u) rmax_tg[r][sg] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rmax = max(max(max(rmax_tg[r][0], rmax_tg[r][1]), max(rmax_tg[r][2], rmax_tg[r][3])),
                               max(max(rmax_tg[r][4], rmax_tg[r][5]), max(rmax_tg[r][6], rmax_tg[r][7])));
        const bool finite_ok = (as_type<uint>(rmax) & 0x7F800000u) < 0x7F800000u;
        const float sc = (finite_ok && rmax > 256.0f) ? (rmax * 0.00390625f) : 1.0f;
        const float inv_sc = finite_ok ? (1.0f / sc) : 0.0f;
        if (tid == 0u) tg_rscale[r] = finite_ok ? sc : as_type<float>(0x7FC00000u);

        const half4 h0 = half4(f0 * inv_sc), h1 = half4(f1 * inv_sc);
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

    const bool grp_lead = (lane & 3u) == 0u;
    const uint lk = lane << 4u;
    const device uint2* w_u2 = reinterpret_cast<const device uint2*>(w);

    float tv[M], bm[M], bl[M];
    int   ti[M];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < M; ++r) { tv[r] = -INFINITY; ti[r] = -1; bm[r] = -INFINITY; bl[r] = 0.0f; }

    for (uint base = c_beg + sg * 32u; base < c_end; base += NSG * 32u) {
        const uint lim = min(base + 32u, c_end);
        for (uint idx_a = base; idx_a < lim; idx_a += 2u) {
            const uint tok_a = (use_subset && idx_a >= p.subset_prefix) ? (p.subset_tail_start + (idx_a - p.subset_prefix)) : idx_a;
            const bool ok_a  = (tok_a < p.N);
            const uint row_a = ok_a ? tok_a : 0u;
            const uint idx_c = idx_a + 1u;
            const bool has_c = (idx_c < lim);
            const uint tok_c = has_c ? ((use_subset && idx_c >= p.subset_prefix) ? (p.subset_tail_start + (idx_c - p.subset_prefix)) : idx_c) : row_a;
            const bool ok_c  = has_c && (tok_c < p.N);
            const uint row_c = ok_c ? tok_c : row_a;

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
                df2_q4_unpack8_noshuf(pw0.x, q0_0, q0_1); df2_q4_unpack8_noshuf(pw0.y, q0_2, q0_3);
                df2_q4_unpack8_noshuf(pw1.x, q1_0, q1_1); df2_q4_unpack8_noshuf(pw1.y, q1_2, q1_3);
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
                if (ok_a) {
                    if (lane == 0u) df2_z_accum_val(av, bm[r], bl[r]);
                    if (av >= simd_broadcast(tv[r], 15u)) df2_reg_top16_insert(tv[r], ti[r], av, int(tok_a), lane);
                }
                if (ok_c) {
                    if (lane == 0u) df2_z_accum_val(cv, bm[r], bl[r]);
                    if (cv >= simd_broadcast(tv[r], 15u)) df2_reg_top16_insert(tv[r], ti[r], cv, int(tok_c), lane);
                }
            }
        }
    }

    // Reuse x_h SRAM (4096*M B >= 1280*M B) for exact 8-SG merge into block Top-16 + Z.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* mg_v = reinterpret_cast<threadgroup float*>(x_h);
    threadgroup int*   mg_i = reinterpret_cast<threadgroup int*>(mg_v + M * NSG * 16u);
    threadgroup float* mg_z = reinterpret_cast<threadgroup float*>(mg_i + M * NSG * 16u);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < M; ++r) {
        if (lane < 16u) {
            mg_v[(r * NSG + sg) * 16u + lane] = tv[r];
            mg_i[(r * NSG + sg) * 16u + lane] = ti[r];
        }
        if (lane == 0u) {
            mg_z[(r * NSG + sg) * 2u + 0u] = bm[r];
            mg_z[(r * NSG + sg) * 2u + 1u] = bl[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < M) {
        const uint r = sg;
        float rv[16];
        int   ri[16];
        if (lane < NSG) {
            const uint base = (r * NSG + lane) * 16u;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) { rv[k] = mg_v[base + k]; ri[k] = mg_i[base + k]; }
        }
        uint ptr = 0u;
        const ulong dst = (ulong(r) * ulong(p.num_blocks) + ulong(blk)) * 16ul;
        for (uint out_k = 0u; out_k < 16u; ++out_k) {
            float v  = (lane < NSG && ptr < 16u) ? rv[ptr] : -INFINITY;
            int   id = (lane < NSG && ptr < 16u) ? ri[ptr] : -1;
            uint  wt = lane;
            #pragma unroll
            for (ushort off = 4u; off > 0u; off >>= 1u) {
                const float ov  = simd_shuffle_down(v, off);
                const int   oid = simd_shuffle_down(id, off);
                const uint  owt = simd_shuffle_down(wt, off);
                if (oid >= 0 && (id < 0 || ov > v || (ov == v && oid < id))) {
                    v = ov; id = oid; wt = owt;
                }
            }
            const uint winner = simd_broadcast_first(wt);
            if (lane == 0u) { part_vals[dst + out_k] = v; part_ids[dst + out_k] = id; }
            if (lane == winner && ptr < 16u) ++ptr;
        }
        const float b_m = (lane < NSG) ? mg_z[(r * NSG + lane) * 2u + 0u] : -INFINITY;
        const float b_l = (lane < NSG) ? mg_z[(r * NSG + lane) * 2u + 1u] : 0.0f;
        const float gm  = simd_max(b_m);
        const float gl  = simd_sum((b_m > -INFINITY && gm > -INFINITY) ? (b_l * metal::fast::exp(b_m - gm)) : 0.0f);
        if (lane == 0u) {
            const ulong zb = (ulong(r) * ulong(p.num_blocks) + ulong(blk)) * 2ul;
            part_z[zb] = gm; part_z[zb + 1u] = gl;
        }
    }
}

template [[host_name("dflash2_mtp_union_stage1_msb4_h16_m1")]] kernel void dflash2_mtp_union_stage1_msb4_h16<1u>(
    const device bfloat*, const device uint32_t*, device float*, device int*, device float*, constant Df2Top16Params&, uint3, uint, uint);
template [[host_name("dflash2_mtp_union_stage1_msb4_h16_m2")]] kernel void dflash2_mtp_union_stage1_msb4_h16<2u>(
    const device bfloat*, const device uint32_t*, device float*, device int*, device float*, constant Df2Top16Params&, uint3, uint, uint);

// ============================================================================
// 7. PACKED_V2 Backbone & Apple7 Metal 4 Mega-Fusions (M <= 8, 128-bit uint4, FP32 acc)
//    Row format: [0 .. K/8 u32) Q4 nibbles (uint4 aligned) + [K/8 .. K/8+K/gs u32) half2(s, b).
//    Certifies every half2(s, b) is finite and <= 65500 at load time (fail-closed if bad_count > 0).
// ============================================================================

struct alignas(16) Df2PackV2Params {
    uint32_t N;
    uint32_t K;
    uint32_t src_w_stride;
    uint32_t src_g_stride;
    uint32_t dst_stride;
    uint32_t dst_row_off;
    uint32_t mode;       // 0: Q4_g64 -> V2_g64, 1: Q8_g64 -> V2_g32, 2: Q4_g64 -> V2_g32
    uint32_t perm_kproj; // 0: identity, 1: permute 512 rows [side_tap*128+g] -> [g*4+side_tap]
};
static_assert(sizeof(Df2PackV2Params) == 32u, "Df2PackV2Params must be 32 bytes");

struct alignas(16) Df2V2GemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t stride_u32;
    uint32_t split_k;
    uint32_t g_shift;  // 5 for gs=32, 6 for gs=64
    uint32_t out_mode; // 0: y0/part, 1: ctx_kv5l -> (k_all, v_all), 2: qkv -> (q, k, v)
    uint32_t _pad;
};
static_assert(sizeof(Df2V2GemmParams) == 32u, "Df2V2GemmParams must be 32 bytes");

struct alignas(16) Df2KprojConvParams {
    uint32_t M;
    uint32_t batch;
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t stride_u32;
    uint32_t g_shift;
    uint32_t _p0;
    uint32_t _p1;
};
static_assert(sizeof(Df2KprojConvParams) == 32u, "Df2KprojConvParams must be 32 bytes");

struct alignas(16) Df2QkvRopeParams {
    uint32_t M;
    uint32_t K;
    uint32_t stride_u32;
    uint32_t g_shift;
    uint32_t hq;
    uint32_t hkv;
    float    rms_eps;
    float    rope_theta;
};
static_assert(sizeof(Df2QkvRopeParams) == 32u, "Df2QkvRopeParams must be 32 bytes");

struct alignas(16) Df2SplitkNormParams {
    uint32_t M;
    uint32_t hidden_size;
    uint32_t split_k;
    float    rms_eps;
};
static_assert(sizeof(Df2SplitkNormParams) == 16u, "Df2SplitkNormParams must be 16 bytes");

// Load-time GPU packer: Q4_g64->V2_g64 (mode 0), Q8_g64->V2_g32 (mode 1), Q4_g64->V2_g32 (mode 2).
// Grid = (ceil(n_groups / 32), N, 1), TG = (32, 1, 1).
kernel void dflash2_pack_q4_v2(
    const device uint32_t* w_in      [[buffer(0)]],
    const device bfloat*   s_in      [[buffer(1)]],
    const device bfloat*   b_in      [[buffer(2)]],
    device uint32_t*       pack_out  [[buffer(3)]],
    device atomic_uint*    bad_count [[buffer(4)]],
    constant Df2PackV2Params& p      [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    const uint src_r = gid.y;
    if (src_r >= p.N) return;
    const uint dst_r_loc = (p.perm_kproj == 1u)
        ? (((src_r & 127u) << 2u) | (src_r >> 7u))
        : ((p.perm_kproj == 2u) ? (((src_r >> 5u) << 6u) | (src_r & 31u)) : src_r);
    const ulong dst_r = ulong(p.dst_row_off) + ulong(dst_r_loc);
    device uint32_t* dst_row = pack_out + dst_r * ulong(p.dst_stride);
    const uint w_u32_len = p.K >> 3u;
    device half2* dst_sb = reinterpret_cast<device half2*>(dst_row + w_u32_len);

    if (p.mode == 0u) {
        // Lossless Q4_g64 -> PACKED_V2 Q4_g64 (1 thread = 1 group of 64 elements = 2 uint4s + 1 half2).
        const uint n_g64 = p.K >> 6u;
        const uint g64 = gid.x * 32u + tid;
        if (g64 >= n_g64) return;
        const device uint4* src_u4 = reinterpret_cast<const device uint4*>(w_in + ulong(src_r) * ulong(p.src_w_stride));
        device uint4* dst_u4 = reinterpret_cast<device uint4*>(dst_row);
        dst_u4[g64 * 2u]      = src_u4[g64 * 2u];
        dst_u4[g64 * 2u + 1u] = src_u4[g64 * 2u + 1u];
        const ulong g_idx = ulong(src_r) * ulong(p.src_g_stride) + ulong(g64);
        const float sf = float(s_in[g_idx]);
        const float bf = float(b_in[g_idx]);
        const uint us = as_type<uint>(sf) & 0x7FFFFFFFu;
        const uint ub = as_type<uint>(bf) & 0x7FFFFFFFu;
        const bool bad = (us > 0x477FD800u) || (ub > 0x477FD800u);
        if (bad) atomic_fetch_add_explicit(bad_count, 1u, memory_order_relaxed);
        dst_sb[g64] = bad ? half2(0.0h, 0.0h) : half2(half(sf), half(bf));
        return;
    }

    // Q8_g64 -> V2_g32 (mode 1) or Q4_g64 -> V2_g32 (mode 2): 1 thread = 1 group of 32 elements.
    const uint n_g32 = p.K >> 5u;
    const uint g32 = gid.x * 32u + tid;
    if (g32 >= n_g32) return;
    const uint g64 = g32 >> 1u;
    const ulong g_idx = ulong(src_r) * ulong(p.src_g_stride) + ulong(g64);
    const float s64 = float(s_in[g_idx]);
    const float b64 = float(b_in[g_idx]);
    device uint4* dst_u4 = reinterpret_cast<device uint4*>(dst_row);

    if (p.mode == 2u) {
        const device uint4* src_u4 = reinterpret_cast<const device uint4*>(w_in + ulong(src_r) * ulong(p.src_w_stride));
        dst_u4[g32] = src_u4[g32];
        const uint us = as_type<uint>(s64) & 0x7FFFFFFFu;
        const uint ub = as_type<uint>(b64) & 0x7FFFFFFFu;
        const bool bad = (us > 0x477FD800u) || (ub > 0x477FD800u);
        if (bad) atomic_fetch_add_explicit(bad_count, 1u, memory_order_relaxed);
        dst_sb[g32] = bad ? half2(0.0h, 0.0h) : half2(half(s64), half(b64));
        return;
    }

    // Mode 1: Q8_g64 -> affine asymmetric Q4_g32.
    const device uint32_t* q8_p = w_in + ulong(src_r) * ulong(p.src_w_stride) + ulong(g32) * 8ul;
    float vals[32];
    float vmin = INFINITY;
    float vmax = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 8u; ++wi) {
        const uint w = q8_p[wi];
        const float v0 = fma(float( w         & 0xFFu), s64, b64);
        const float v1 = fma(float((w >>  8u) & 0xFFu), s64, b64);
        const float v2 = fma(float((w >> 16u) & 0xFFu), s64, b64);
        const float v3 = fma(float((w >> 24u) & 0xFFu), s64, b64);
        vals[wi * 4u + 0u] = v0; vals[wi * 4u + 1u] = v1;
        vals[wi * 4u + 2u] = v2; vals[wi * 4u + 3u] = v3;
        vmin = min(vmin, min(min(v0, v1), min(v2, v3)));
        vmax = max(vmax, max(max(v0, v1), max(v2, v3)));
    }
    const float span = vmax - vmin;
    const float sc = (span > 1e-30f) ? (span * (1.0f / 15.0f)) : 0.0f;
    const float bi = vmin;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint4 packed = uint4(0u);
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 4u; ++wi) {
        uint word = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float qf = clamp(rint((vals[wi * 8u + j] - bi) * inv_sc), 0.0f, 15.0f);
            word |= (uint(qf) & 0xFu) << (j * 4u);
        }
        packed[wi] = word;
    }
    dst_u4[g32] = packed;
    const uint us = as_type<uint>(sc) & 0x7FFFFFFFu;
    const uint ub = as_type<uint>(bi) & 0x7FFFFFFFu;
    const bool bad = (us > 0x477FD800u) || (ub > 0x477FD800u);
    if (bad) atomic_fetch_add_explicit(bad_count, 1u, memory_order_relaxed);
    dst_sb[g32] = bad ? half2(0.0h, 0.0h) : half2(half(sc), half(bi));
}

// 2-SG TG=(64,1,1) TN=4 BN=32 BK=128 PACKED_V2 Q4 SwiGLU (2,176 B SRAM).
// Reads 32-row interleaved gate_up (64 consecutive rows = 1 contiguous 73.7 KB burst/TG,
// 1 pointer, compile-time 288u/144u offsets -> exact 48 GB/s Apple7 loop!).
// Grid = (N / 32, 1, 1), TG = (64, 1, 1).
kernel void dflash_q4_swiglu_v2_m8(
    const device bfloat*   x    [[buffer(0)]],
    const device uint32_t* w_gu [[buffer(1)]],
    device bfloat*         y    [[buffer(2)]],
    constant Df2V2GemmParams& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint  sg  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 32u, BK = 128u, BK_PAD = 136u;
    constexpr uint s1 = 8u * 144u, s2 = 16u * 144u, s3 = 24u * 144u;
    alignas(16) threadgroup half xs[8u * BK_PAD]; // 2,176 B
    const uint col0 = gid.x * BN, M = min(p.M, 8u);
    if (col0 >= p.N || M == 0u || p.K != 2048u || (p.N & 31u) != 0u) return;

    const uint sm = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint g0 = gid.x * 64u + sg * 32u + sm;
    const device uint2* w_row0 = reinterpret_cast<const device uint2*>(w_gu + ulong(g0) * 288ul);

    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint tid = sg * 32u + lane;
    const uint xr0 = tid >> 4u, xr1 = xr0 + 4u, xc = (tid & 15u) << 3u;
    const uint xco = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
    const uint xm0 = (xr0 < M) ? 0xFFFFFFFFu : 0u;
    const uint xm1 = (xr1 < M) ? 0xFFFFFFFFu : 0u;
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
        half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
        xd0[0] = half2(h0.x, h1.x); xd0[4] = half2(h0.y, h1.y); xd0[8] = half2(h0.z, h1.z); xd0[12] = half2(h0.w, h1.w);
        q4_uint4_to_f32x2(x_s0[dx4 + (k >> 3u)] & xm1, f0, f1);
        h0 = q4_clamp_h4(f0); h1 = q4_clamp_h4(f1);
        xd0[272] = half2(h0.x, h1.x); xd0[276] = half2(h0.y, h1.y); xd0[280] = half2(h0.z, h1.z); xd0[284] = half2(h0.w, h1.w);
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
                h = fma(df2_q4_lo2_h2(w0), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_lo2_h2(w1), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_lo2_h2(w2), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_lo2_h2(w3), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 8u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_hi2_h2(w1), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_hi2_h2(w2), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_hi2_h2(w3), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 16u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_lo2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_lo2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_lo2_h2(w2 >> 8u), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_lo2_h2(w3 >> 8u), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 24u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_hi2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_hi2_h2(w2 >> 8u), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_hi2_h2(w3 >> 8u), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    simdgroup_store(acc0, st + sg * 256u +   0u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc1, st + sg * 256u +  64u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc2, st + sg * 256u + 128u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc3, st + sg * 256u + 192u, 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_idx = tid & 7u;
    const uint c_base = (tid >> 3u) * 4u;
    if (m_idx < M) {
        const ulong y_row = ulong(m_idx) * ulong(p.N);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint cl = c_base + j;
            const uint col = col0 + cl;
            if (col < p.N) {
                y[y_row + col] = q4_bf16_swiglu(st[cl * 8u + m_idx], st[256u + cl * 8u + m_idx]);
            }
        }
    }
}

// Unified 2-SG TG=(64,1,1) TN=4 BN=64 BK=128 PACKED_V2 Q4 GEMM (2,176 B SRAM, uint2 half-step + 32-bit offsets).
// Supports g_shift=5 (gs=32) & g_shift=6 (gs=64), Split-K (FP32 partials in part),
// out_mode=0 (BF16 y0 or FP32 part), out_mode=1 (ctx_kv5l -> k_all/v_all), out_mode=2 (qkv -> q/k/v).
// Grid = (ceil(N / 64), split_k, 1), TG = (64, 1, 1).
kernel void dflash_q4_v2_m8_bn64(
    const device bfloat*   x    [[buffer(0)]],
    const device uint32_t* w    [[buffer(1)]],
    device float*          part [[buffer(2)]],
    device bfloat*         y0   [[buffer(3)]],
    device bfloat*         y1   [[buffer(4)]],
    device bfloat*         y2   [[buffer(5)]],
    constant Df2V2GemmParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint  sg  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 64u, BK = 128u, BK_PAD = 136u;
    alignas(16) threadgroup half xs[8u * BK_PAD]; // 2,176 B
    const uint col0 = gid.x * BN, M = min(p.M, 8u), sk = gid.y;
    if (col0 >= p.N || M == 0u || p.K == 0u || (p.K & 127u) != 0u || sk >= p.split_k) return;

    const uint k_per = ((p.K / p.split_k) + 127u) & ~127u;
    const uint k_beg = sk * k_per;
    const uint k_end = min(p.K, k_beg + k_per);

    const uint r0 = col0 + sg * 32u;
    const device uint2* w_row0;
    uint s1, s2, s3;
    {
        const uint sm = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
        const uint g0 = min(r0 + sm, p.N - 1u);
        const uint g1 = min(r0 + 8u + sm, p.N - 1u);
        const uint g2 = min(r0 + 16u + sm, p.N - 1u);
        const uint g3 = min(r0 + 24u + sm, p.N - 1u);
        const uint st2 = p.stride_u32 >> 1u;
        w_row0 = reinterpret_cast<const device uint2*>(w + ulong(g0) * ulong(p.stride_u32));
        s1 = (g1 - g0) * st2;
        s2 = (g2 - g0) * st2;
        s3 = (g3 - g0) * st2;
    }

    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint tid = sg * 32u + lane;
    const uint xr0 = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint xco = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
    const uint xm0 = (xr0 < M) ? 0xFFFFFFFFu : 0u;
    const uint xm1 = ((xr0 + 4u) < M) ? 0xFFFFFFFFu : 0u;
    const uint r0_c = min(xr0, M - 1u), r1_c = min(xr0 + 4u, M - 1u);
    const device uint4* x_s0 = reinterpret_cast<const device uint4*>(x + ulong(r0_c) * ulong(p.K) + xc);
    const uint dx4 = (r1_c - r0_c) * (p.K >> 3u);
    threadgroup half2* xd0 = reinterpret_cast<threadgroup half2*>(xs + xr0 * BK_PAD + xco);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ki = k_beg; ki < k_end; ki += BK) {
        const uint k = (p.split_k == 1u && p.K == 2048u) ? ((ki + gid.x * BK) & 2047u) : ki;
        float4 f0, f1;
        q4_uint4_to_f32x2(x_s0[k >> 3u] & xm0, f0, f1);
        half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
        xd0[0] = half2(h0.x, h1.x); xd0[4] = half2(h0.y, h1.y); xd0[8] = half2(h0.z, h1.z); xd0[12] = half2(h0.w, h1.w);
        q4_uint4_to_f32x2(x_s0[dx4 + (k >> 3u)] & xm1, f0, f1);
        h0 = q4_clamp_h4(f0); h1 = q4_clamp_h4(f1);
        xd0[272] = half2(h0.x, h1.x); xd0[276] = half2(h0.y, h1.y); xd0[280] = half2(h0.z, h1.z); xd0[284] = half2(h0.w, h1.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint w_u2_len = p.K >> 4u;
        const uint kg = (p.g_shift == 5u) ? ((k >> 5u) + sib) : ((k >> 6u) + (sib >> 1u));
        const half2 sb0 = reinterpret_cast<const device half2*>(w_row0 + w_u2_len)[kg];
        const half2 sb1 = reinterpret_cast<const device half2*>(w_row0 + s1 + w_u2_len)[kg];
        const half2 sb2 = reinterpret_cast<const device half2*>(w_row0 + s2 + w_u2_len)[kg];
        const half2 sb3 = reinterpret_cast<const device half2*>(w_row0 + s3 + w_u2_len)[kg];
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
                h = fma(df2_q4_lo2_h2(w0), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_lo2_h2(w1), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_lo2_h2(w2), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_lo2_h2(w3), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 8u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_hi2_h2(w1), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_hi2_h2(w2), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_hi2_h2(w3), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 16u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_lo2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_lo2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_lo2_h2(w2 >> 8u), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_lo2_h2(w3 >> 8u), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 24u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_hi2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_hi2_h2(w2 >> 8u), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_hi2_h2(w3 >> 8u), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    simdgroup_store(acc0, st + sg * 256u +   0u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc1, st + sg * 256u +  64u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc2, st + sg * 256u + 128u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc3, st + sg * 256u + 192u, 8u, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_idx = lane & 7u, c_idx = lane >> 3u;
    if (m_idx < M) {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            #pragma clang loop unroll(full)
            for (uint half_c = 0u; half_c < 2u; ++half_c) {
                const uint ci = c_idx + half_c * 4u;
                const uint col = r0 + t * 8u + ci;
                if (col >= p.N) continue;
                const float v = st[sg * 256u + t * 64u + ci * 8u + m_idx];
                if (p.split_k > 1u) {
                    part[(ulong(sk) * ulong(M) + ulong(m_idx)) * ulong(p.N) + col] = v;
                } else if (p.out_mode == 1u) {
                    // ctx_kv5l: [0..1280) = 5x k(256), [1280..2560) = 5x v(256), layer-major output!
                    if (col < 1280u) {
                        const uint li = col >> 8u, cl = col & 255u;
                        y0[(ulong(li) * ulong(M) + ulong(m_idx)) * 256ul + cl] = bfloat(v);
                    } else {
                        const uint off = col - 1280u;
                        const uint li = off >> 8u, cl = off & 255u;
                        y1[(ulong(li) * ulong(M) + ulong(m_idx)) * 256ul + cl] = bfloat(v);
                    }
                } else if (p.out_mode == 2u) {
                    // qkv split: [0..2048) = Q, [2048..2304) = K, [2304..2560) = V.
                    if (col < 2048u)       y0[ulong(m_idx) * 2048ul + col]            = bfloat(v);
                    else if (col < 2304u)  y1[ulong(m_idx) * 256ul + (col - 2048u)]   = bfloat(v);
                    else                   y2[ulong(m_idx) * 256ul + (col - 2304u)]   = bfloat(v);
                } else {
                    y0[ulong(m_idx) * ulong(p.N) + col] = bfloat(v);
                }
            }
        }
    }
}

// Fused QKV (PACKED_V2 Q4_g32) + Per-Head 128-dim 1-Centered Q/K RMSNorm + Full NeoX RoPE!
// 4-SG TG=(128,1,1) TN=4 BN=128 (uint2 half-step + 32-bit offsets + hoisted X loads).
kernel void dflash_qkv_qkrope_v2_m8(
    const device bfloat*   x       [[buffer(0)]],
    const device uint32_t* w_qkv   [[buffer(1)]],
    const device bfloat*   q_norm  [[buffer(2)]],
    const device bfloat*   k_norm  [[buffer(3)]],
    const device int*      pos_ids [[buffer(4)]],
    device bfloat*         q_out   [[buffer(5)]],
    device bfloat*         k_out   [[buffer(6)]],
    device bfloat*         v_out   [[buffer(7)]],
    constant Df2QkvRopeParams& p   [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint  sg  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 128u, BK = 128u, BK_PAD = 136u;
    alignas(16) threadgroup float smem[8u * BK_PAD]; // 4,352 B (reused as xs[8*136] half in K-loop + st[128*8] float in epilogue!)
    threadgroup half* xs = reinterpret_cast<threadgroup half*>(smem);

    const uint total_heads = p.hq + 2u * p.hkv;
    const uint head_blk = gid.x;
    const uint M = min(p.M, 8u);
    if (head_blk >= total_heads || M == 0u || p.K != 2048u) return;

    const device uint2* w_row0;
    const uint st2 = p.stride_u32 >> 1u;
    const uint s1 = 8u * st2, s2 = 16u * st2, s3 = 24u * st2;
    {
        const uint sm = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
        const uint col0 = head_blk * BN + sg * 32u;
        w_row0 = reinterpret_cast<const device uint2*>(w_qkv + ulong(col0 + sm) * ulong(p.stride_u32));
    }

    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint tid = sg * 32u + lane;
    const uint xr = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint xco = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
    const uint xm = (xr < M) ? 0xFFFFFFFFu : 0u;
    const uint rc = min(xr, M - 1u);
    const device uint4* x_s0 = reinterpret_cast<const device uint4*>(x + ulong(rc) * 2048ul + xc);
    threadgroup half2* xd0 = reinterpret_cast<threadgroup half2*>(xs + xr * BK_PAD + xco);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k0 = (head_blk * BK) & 2047u;
    for (uint ki = 0u; ki < 2048u; ki += BK) {
        const uint k = (ki + k0) & 2047u;
        float4 f0, f1;
        q4_uint4_to_f32x2(x_s0[k >> 3u] & xm, f0, f1);
        const half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
        xd0[0] = half2(h0.x, h1.x); xd0[4] = half2(h0.y, h1.y); xd0[8] = half2(h0.z, h1.z); xd0[12] = half2(h0.w, h1.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kg = (k >> 5u) + sib;
        const half2 sb0 = reinterpret_cast<const device half2*>(w_row0 + 128u)[kg];
        const half2 sb1 = reinterpret_cast<const device half2*>(w_row0 + s1 + 128u)[kg];
        const half2 sb2 = reinterpret_cast<const device half2*>(w_row0 + s2 + 128u)[kg];
        const half2 sb3 = reinterpret_cast<const device half2*>(w_row0 + s3 + 128u)[kg];
        const uint kw0 = kg * 2u;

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
                h = fma(df2_q4_lo2_h2(w0), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_lo2_h2(w1), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_lo2_h2(w2), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_lo2_h2(w3), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 8u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_hi2_h2(w1), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_hi2_h2(w2), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_hi2_h2(w3), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 16u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_lo2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_lo2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_lo2_h2(w2 >> 8u), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_lo2_h2(w3 >> 8u), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);

                simdgroup_load(xf, xs + xb + 24u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc0, wf, xf, acc0);
                h = fma(df2_q4_hi2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc1, wf, xf, acc1);
                h = fma(df2_q4_hi2_h2(w2 >> 8u), sb2.xx, sb2.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc2, wf, xf, acc2);
                h = fma(df2_q4_hi2_h2(w3 >> 8u), sb3.xx, sb3.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc3, wf, xf, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store [128 cols x 8 rows] -> smem[c_loc * 8 + row] (1,024 floats <= 1,088 floats).
    simdgroup_store(acc0, smem + sg * 256u +   0u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc1, smem + sg * 256u +  64u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc2, smem + sg * 256u + 128u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc3, smem + sg * 256u + 192u, 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Zero-barrier per-SG RMSNorm + NeoX RoPE (each SG processes rows r = sg, sg + 4).
    const bool is_v = (head_blk >= p.hq + p.hkv);
    const bool is_k = (!is_v && head_blk >= p.hq);
    const uint h_loc = is_v ? (head_blk - p.hq - p.hkv) : (is_k ? (head_blk - p.hq) : head_blk);
    const uint n_h   = (is_v || is_k) ? p.hkv : p.hq;
    device bfloat* dst_base = is_v ? v_out : (is_k ? k_out : q_out);

    if (is_v) {
        for (uint r = sg; r < M; r += 4u) {
            const ulong o_off = (ulong(r) * ulong(n_h) + ulong(h_loc)) * 128ul;
            dst_base[o_off + lane]       = bfloat(smem[lane * 8u + r]);
            dst_base[o_off + lane + 32u] = bfloat(smem[(lane + 32u) * 8u + r]);
            dst_base[o_off + lane + 64u] = bfloat(smem[(lane + 64u) * 8u + r]);
            dst_base[o_off + lane + 96u] = bfloat(smem[(lane + 96u) * 8u + r]);
        }
        return;
    }

    const device bfloat* nw = is_k ? k_norm : q_norm;
    const float nw0a = float(nw[lane]);
    const float nw0b = float(nw[lane + 32u]);
    const float nw1a = float(nw[lane + 64u]);
    const float nw1b = float(nw[lane + 96u]);
    const float freq_a = 1.0f / precise::pow(p.rope_theta, float(2u * lane) / 128.0f);
    const float freq_b = 1.0f / precise::pow(p.rope_theta, float(2u * (lane + 32u)) / 128.0f);

    for (uint r = sg; r < M; r += 4u) {
        const float x0a = float(bfloat(smem[lane * 8u + r]));
        const float x0b = float(bfloat(smem[(lane + 32u) * 8u + r]));
        const float x1a = float(bfloat(smem[(lane + 64u) * 8u + r]));
        const float x1b = float(bfloat(smem[(lane + 96u) * 8u + r]));
        const float ss  = simd_sum(x0a * x0a + x0b * x0b + x1a * x1a + x1b * x1b);
        const float inv = rsqrt(ss * (1.0f / 128.0f) + p.rms_eps);

        const float nx0a = float(bfloat(x0a * inv * nw0a));
        const float nx0b = float(bfloat(x0b * inv * nw0b));
        const float nx1a = float(bfloat(x1a * inv * nw1a));
        const float nx1b = float(bfloat(x1b * inv * nw1b));

        const int pos = pos_ids[r];
        const float pos_f = (pos > 0) ? float(pos) : 0.0f;
        const float ang_a = pos_f * freq_a;
        const float ang_b = pos_f * freq_b;
        const float ca = precise::cos(ang_a), sa = precise::sin(ang_a);
        const float cb = precise::cos(ang_b), sb = precise::sin(ang_b);

        const ulong o_off = (ulong(r) * ulong(n_h) + ulong(h_loc)) * 128ul;
        dst_base[o_off + lane]       = bfloat(nx0a * ca - nx1a * sa);
        dst_base[o_off + lane + 64u] = bfloat(nx1a * ca + nx0a * sa);
        dst_base[o_off + lane + 32u] = bfloat(nx0b * cb - nx1b * sb);
        dst_base[o_off + lane + 96u] = bfloat(nx1b * cb + nx0b * sb);
    }
}

// Fused permuted kproj ([512, 2048] PACKED_V2 Q4_g32) + grouped_conv(side=0) + side=1 dyn write!
// 2-SG TG=(64,1,1) TN=1 BN=16 (4 conv groups = 64 output channels per TG, Grid = (32, 1, 1)).
// Eliminates ALL 10 dflash2_grouped_conv_bf16 dispatches + 10 GPU barriers + 10 DRAM passes!
kernel void dflash_kproj_conv_v2_m8(
    const device bfloat*   x       [[buffer(0)]],
    const device uint32_t* w_kp    [[buffer(1)]],
    const device bfloat*   base    [[buffer(2)]],
    device bfloat*         dyn_out [[buffer(3)]],
    device bfloat*         u_out   [[buffer(4)]],
    constant Df2KprojConvParams& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint  sg  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 16u, BK = 128u, BK_PAD = 136u;
    alignas(16) threadgroup half xs[8u * BK_PAD]; // 2,176 B
    const uint M = min(p.M, 8u);
    if (gid.x >= 32u || M == 0u || p.hidden_size != 2048u) return;

    const uint sm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint tid = sg * 32u + lane;
    const uint xr0 = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint xco = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
    const uint xm0 = (xr0 < M) ? 0xFFFFFFFFu : 0u;
    const uint xm1 = ((xr0 + 4u) < M) ? 0xFFFFFFFFu : 0u;
    const uint r0_c = min(xr0, M - 1u), r1_c = min(xr0 + 4u, M - 1u);
    const device uint4* x_s0 = reinterpret_cast<const device uint4*>(x + ulong(r0_c) * 2048ul + xc);
    const uint dx4 = (r1_c - r0_c) * 256u;
    threadgroup half2* xd0 = reinterpret_cast<threadgroup half2*>(xs + xr0 * BK_PAD + xco);

    const uint g0 = gid.x * BN + sg * 8u + sm;
    const device uint4* w_row = reinterpret_cast<const device uint4*>(w_kp + ulong(g0) * ulong(p.stride_u32));
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k0 = (gid.x * BK) & 2047u;
    for (uint ki = 0u; ki < 2048u; ki += BK) {
        const uint k = (ki + k0) & 2047u;
        float4 f0, f1;
        q4_uint4_to_f32x2(x_s0[k >> 3u] & xm0, f0, f1);
        half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
        xd0[0] = half2(h0.x, h1.x); xd0[4] = half2(h0.y, h1.y); xd0[8] = half2(h0.z, h1.z); xd0[12] = half2(h0.w, h1.w);
        q4_uint4_to_f32x2(x_s0[dx4 + (k >> 3u)] & xm1, f0, f1);
        h0 = q4_clamp_h4(f0); h1 = q4_clamp_h4(f1);
        xd0[272] = half2(h0.x, h1.x); xd0[276] = half2(h0.y, h1.y); xd0[280] = half2(h0.z, h1.z); xd0[284] = half2(h0.w, h1.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint woff = (k >> 5u) + sib;
        const uint kg = (p.g_shift == 5u) ? woff : ((k >> 6u) + (sib >> 1u));
        const uint4 cw = w_row[woff];
        const half2 sb = reinterpret_cast<const device half2*>(w_row + 64u)[kg];

        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint wv = cw[wi];
            const uint xb = wi * 32u;
            simdgroup_half8x8 xf, wf;
            half2 h;
            simdgroup_load(xf, xs + xb, BK_PAD, ulong2(0, 0), true);
            h = fma(df2_q4_lo2_h2(wv), sb.xx, sb.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc, wf, xf, acc);
            simdgroup_load(xf, xs + xb + 8u, BK_PAD, ulong2(0, 0), true);
            h = fma(df2_q4_hi2_h2(wv), sb.xx, sb.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc, wf, xf, acc);
            simdgroup_load(xf, xs + xb + 16u, BK_PAD, ulong2(0, 0), true);
            h = fma(df2_q4_lo2_h2(wv >> 8u), sb.xx, sb.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc, wf, xf, acc);
            simdgroup_load(xf, xs + xb + 24u, BK_PAD, ulong2(0, 0), true);
            h = fma(df2_q4_hi2_h2(wv >> 8u), sb.xx, sb.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y; simdgroup_multiply_accumulate(acc, wf, xf, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store [16 cols x 8 rows] -> st[c_loc * 8 + r], where c_loc = gl * 4 + {0:s0_d0, 1:s0_d1, 2:s1_d0, 3:s1_d1}.
    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    simdgroup_store(acc, st + sg * 64u, 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // E1: Store side=1 dyn_out for later splitk_conv_res_norm (64 threads = 4 groups x 2 taps x 8 rows).
    {
        const uint gl = tid >> 4u;
        const uint is_d1 = (tid >> 3u) & 1u;
        const uint r = tid & 7u;
        if (r < M) {
            const uint g = gid.x * 4u + gl;
            const uint st_col = gl * 4u + 2u + is_d1;
            dyn_out[ulong(r) * 512ul + 256ul + ulong(is_d1 * 128u + g)] = bfloat(st[st_col * 8u + r]);
        }
    }

    // E2: Fused grouped_conv(side=0) -> u_out (64 threads = 64 output channels, single pass over B*L!).
    const uint c = gid.x * 64u + tid;
    const uint gl = tid >> 4u;
    const float b0 = float(base[c]);
    const float b1 = float(base[2048ul + c]);
    for (uint bi = 0u; bi < p.batch; ++bi) {
        float x_prev = 0.0f;
        for (uint pos = 0u; pos < p.block_size; ++pos) {
            const uint r = bi * p.block_size + pos;
            const float d0 = float(bfloat(st[(gl * 4u + 0u) * 8u + r]));
            const float d1 = float(bfloat(st[(gl * 4u + 1u) * 8u + r]));
            const float xc = float(x[ulong(r) * 2048ul + c]);
            float y = (b0 + d0) * xc;
            if (pos > 0u) y = fma(b1 + d1, x_prev, y);
            u_out[ulong(r) * 2048ul + c] = bfloat(y);
            x_prev = xc;
        }
    }
}

// Fused Split-K FP32 reduction + DFlashGroupedConv(side=1) + Residual Update + 1-Centered RMSNorm.
// Eliminates separate splitk_reduce dispatch + barrier + u_buf DRAM round-trip!
// p.add_residual carries split_k (>= 1). Grid = (1, L, B), TG = (256, 1, 1).
kernel void dflash_splitk_conv_res_norm(
    const device float*   part     [[buffer(0)]],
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

    const uint split_k  = max(p.add_residual, 1u);
    const uint M        = p.batch * p.block_size;
    const ulong sk_str  = ulong(M) * ulong(p.hidden_size);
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
    float4 xc_lo = float4(0.0f), xc_hi = float4(0.0f);
    for (uint sk = 0u; sk < split_k; ++sk) {
        const device float4* p4 = reinterpret_cast<const device float4*>(part + ulong(sk) * sk_str + x_off);
        xc_lo += p4[0];
        xc_hi += p4[1];
    }
    xc_lo = q4_round_bf16x4(xc_lo);
    xc_hi = q4_round_bf16x4(xc_hi);

    float4 y_lo = (b0_lo + d0) * xc_lo;
    float4 y_hi = (b0_hi + d0) * xc_hi;

    if (pos > 0u) {
        float4 b1_lo, b1_hi;
        q4_ld_bf16x8(base + b1_off, b1_lo, b1_hi);
        const ulong xp_off = (row - 1ul) * ulong(p.hidden_size) + c0;
        float4 xp_lo = float4(0.0f), xp_hi = float4(0.0f);
        for (uint sk = 0u; sk < split_k; ++sk) {
            const device float4* p4 = reinterpret_cast<const device float4*>(part + ulong(sk) * sk_str + xp_off);
            xp_lo += p4[0];
            xp_hi += p4[1];
        }
        xp_lo = q4_round_bf16x4(xp_lo);
        xp_hi = q4_round_bf16x4(xp_hi);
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

// Fused Split-K FP32 reduction + 1-centered RMSNorm (replaces fc sk_red + hidden_norm).
// Grid = (1, M, 1), TG = (256, 1, 1) (8 channels/thread for H=2048).
kernel void dflash_splitk_rmsnorm(
    const device float*  part     [[buffer(0)]],
    const device bfloat* norm_w   [[buffer(1)]],
    device bfloat*       norm_out [[buffer(2)]],
    constant Df2SplitkNormParams& p [[buffer(3)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint row = gid.y;
    const uint c0  = tid * 8u;
    if (row >= p.M || c0 >= p.hidden_size) return;

    const uint split_k = max(p.split_k, 1u);
    const ulong sk_str = ulong(p.M) * ulong(p.hidden_size);
    const ulong r_off  = ulong(row) * ulong(p.hidden_size) + c0;
    float4 v_lo = float4(0.0f), v_hi = float4(0.0f);
    for (uint sk = 0u; sk < split_k; ++sk) {
        const device float4* p4 = reinterpret_cast<const device float4*>(part + ulong(sk) * sk_str + r_off);
        v_lo += p4[0];
        v_hi += p4[1];
    }
    v_lo = q4_round_bf16x4(v_lo);
    v_hi = q4_round_bf16x4(v_hi);

    threadgroup float partials[8];
    const float ss_sg = simd_sum(dot(v_lo, v_lo) + dot(v_hi, v_hi));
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
    q4_st_bf16x8(norm_out + r_off, (v_lo * inv) * nw_lo, (v_hi * inv) * nw_hi);
}

// ============================================================================
// PACKED_V2 M=9..16 Kernels (B=2 L=5 JointSeqTree M=10, B=2 L=6/8, B=4 L=4!)
// Single weight read shared across 2 M-tiles (0..7 & 8..15), <= 4,352 B SRAM!
// ============================================================================

// 2-SG TG=(64,1,1) TN=2 BN=16 BK=128 M<=16 PACKED_V2 Q4 SwiGLU (4 accs/SG, 4,352 B SRAM).
// Reads 32-row interleaved gate_up (1 buffer, compile-time 288u/144u stride!).
// Grid = (N / 16, 1, 1), TG = (64, 1, 1).
kernel void dflash_q4_swiglu_v2_m16(
    const device bfloat*   x    [[buffer(0)]],
    const device uint32_t* w_gu [[buffer(1)]],
    device bfloat*         y    [[buffer(2)]],
    constant Df2V2GemmParams& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint  sg  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 16u, BK = 128u, BK_PAD = 136u;
    constexpr uint s1 = 8u * 144u;
    alignas(16) threadgroup half xs[16u * BK_PAD]; // 4,352 B
    const uint col0 = gid.x * BN, M = min(p.M, 16u);
    if (col0 >= p.N || M == 0u || p.K != 2048u || (p.N & 31u) != 0u) return;

    const uint sm = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint g0 = (gid.x >> 1u) * 64u + sg * 32u + ((gid.x & 1u) << 4u) + sm;
    const device uint2* w_row0 = reinterpret_cast<const device uint2*>(w_gu + ulong(g0) * 288ul);

    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint tid = sg * 32u + lane;
    const uint xr0 = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint xco = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
    const device uint4* x_base = reinterpret_cast<const device uint4*>(x + xc);
    threadgroup half2* xd0 = reinterpret_cast<threadgroup half2*>(xs + xr0 * BK_PAD + xco);

    simdgroup_float8x8 acc0_r0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1_r0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc0_r1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1_r1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k0 = (gid.x * BK) & 2047u;
    for (uint ki = 0u; ki < 2048u; ki += BK) {
        const uint k = (ki + k0) & 2047u;
        const uint k4 = k >> 3u;
        #pragma clang loop unroll(full)
        for (uint rm = 0u; rm < 4u; ++rm) {
            const uint xr = xr0 + rm * 4u;
            const uint xm = (xr < M) ? 0xFFFFFFFFu : 0u;
            const uint rc = min(xr, M - 1u);
            float4 f0, f1;
            q4_uint4_to_f32x2(x_base[rc * 256u + k4] & xm, f0, f1);
            const half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
            const uint xo = rm * 272u;
            xd0[xo + 0u] = half2(h0.x, h1.x); xd0[xo + 4u] = half2(h0.y, h1.y);
            xd0[xo + 8u] = half2(h0.z, h1.z); xd0[xo + 12u] = half2(h0.w, h1.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kg = (k >> 6u) + (sib >> 1u);
        const half2 sb0 = reinterpret_cast<const device half2*>(w_row0 + 128u)[kg];
        const half2 sb1 = reinterpret_cast<const device half2*>(w_row0 + s1 + 128u)[kg];
        const uint kw0 = ((k >> 5u) + sib) * 2u;

        #pragma clang loop unroll(full)
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint2 c0 = w_row0[kw0 + half_i];
            const uint2 c1 = w_row0[s1 + kw0 + half_i];
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 2u; ++wi) {
                const uint w0 = c0[wi], w1 = c1[wi];
                const uint xb = (half_i * 2u + wi) * 32u;
                simdgroup_half8x8 xf0, xf1, wf0, wf1;
                half2 h;
                simdgroup_load(xf0, xs + xb, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(xf1, xs + 8u * BK_PAD + xb, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_lo2_h2(w0), sb0.xx, sb0.yy); wf0.thread_elements()[0]=h.x; wf0.thread_elements()[1]=h.y;
                h = fma(df2_q4_lo2_h2(w1), sb1.xx, sb1.yy); wf1.thread_elements()[0]=h.x; wf1.thread_elements()[1]=h.y;
                simdgroup_multiply_accumulate(acc0_r0, wf0, xf0, acc0_r0); simdgroup_multiply_accumulate(acc1_r0, wf1, xf0, acc1_r0);
                simdgroup_multiply_accumulate(acc0_r1, wf0, xf1, acc0_r1); simdgroup_multiply_accumulate(acc1_r1, wf1, xf1, acc1_r1);

                simdgroup_load(xf0, xs + xb + 8u, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(xf1, xs + 8u * BK_PAD + xb + 8u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0), sb0.xx, sb0.yy); wf0.thread_elements()[0]=h.x; wf0.thread_elements()[1]=h.y;
                h = fma(df2_q4_hi2_h2(w1), sb1.xx, sb1.yy); wf1.thread_elements()[0]=h.x; wf1.thread_elements()[1]=h.y;
                simdgroup_multiply_accumulate(acc0_r0, wf0, xf0, acc0_r0); simdgroup_multiply_accumulate(acc1_r0, wf1, xf0, acc1_r0);
                simdgroup_multiply_accumulate(acc0_r1, wf0, xf1, acc0_r1); simdgroup_multiply_accumulate(acc1_r1, wf1, xf1, acc1_r1);

                simdgroup_load(xf0, xs + xb + 16u, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(xf1, xs + 8u * BK_PAD + xb + 16u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_lo2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf0.thread_elements()[0]=h.x; wf0.thread_elements()[1]=h.y;
                h = fma(df2_q4_lo2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf1.thread_elements()[0]=h.x; wf1.thread_elements()[1]=h.y;
                simdgroup_multiply_accumulate(acc0_r0, wf0, xf0, acc0_r0); simdgroup_multiply_accumulate(acc1_r0, wf1, xf0, acc1_r0);
                simdgroup_multiply_accumulate(acc0_r1, wf0, xf1, acc0_r1); simdgroup_multiply_accumulate(acc1_r1, wf1, xf1, acc1_r1);

                simdgroup_load(xf0, xs + xb + 24u, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(xf1, xs + 8u * BK_PAD + xb + 24u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf0.thread_elements()[0]=h.x; wf0.thread_elements()[1]=h.y;
                h = fma(df2_q4_hi2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf1.thread_elements()[0]=h.x; wf1.thread_elements()[1]=h.y;
                simdgroup_multiply_accumulate(acc0_r0, wf0, xf0, acc0_r0); simdgroup_multiply_accumulate(acc1_r0, wf1, xf0, acc1_r0);
                simdgroup_multiply_accumulate(acc0_r1, wf0, xf1, acc0_r1); simdgroup_multiply_accumulate(acc1_r1, wf1, xf1, acc1_r1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    simdgroup_store(acc0_r0, st + sg * 256u +   0u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc1_r0, st + sg * 256u +  64u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc0_r1, st + sg * 256u + 128u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc1_r1, st + sg * 256u + 192u, 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_idx = tid & 15u;
    const uint c_base = (tid >> 4u) * 4u;
    if (m_idx < M) {
        const uint mt = m_idx >> 3u, ml = m_idx & 7u;
        const ulong y_row = ulong(m_idx) * ulong(p.N);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint cl = c_base + j;
            const uint col = col0 + cl;
            if (col < p.N) {
                const uint off = mt * 128u + (cl >> 3u) * 64u + (cl & 7u) * 8u + ml;
                y[y_row + col] = q4_bf16_swiglu(st[off], st[256u + off]);
            }
        }
    }
}

// Unified 2-SG TG=(64,1,1) TN=2 BN=32 BK=128 M<=16 PACKED_V2 Q4 GEMM (4 accs/SG, 4,352 B SRAM).
// Handles fc, ctx_kv5l (out_mode=1), qkv (out_mode=2), o_proj, down_proj for M=9..16 (B=2 L=5..8, B=4 L=4).
// Grid = (ceil(N / 32), split_k, 1), TG = (64, 1, 1).
kernel void dflash_q4_v2_m16_bn32(
    const device bfloat*   x    [[buffer(0)]],
    const device uint32_t* w    [[buffer(1)]],
    device float*          part [[buffer(2)]],
    device bfloat*         y0   [[buffer(3)]],
    device bfloat*         y1   [[buffer(4)]],
    device bfloat*         y2   [[buffer(5)]],
    constant Df2V2GemmParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint  sg  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 32u, BK = 128u, BK_PAD = 136u;
    alignas(16) threadgroup half xs[16u * BK_PAD]; // 4,352 B
    const uint col0 = gid.x * BN, M = min(p.M, 16u), sk = gid.y;
    if (col0 >= p.N || M == 0u || p.K == 0u || (p.K & 127u) != 0u || sk >= p.split_k) return;

    const uint k_per = ((p.K / p.split_k) + 127u) & ~127u;
    const uint k_beg = sk * k_per;
    const uint k_end = min(p.K, k_beg + k_per);

    const uint r0 = col0 + sg * 16u;
    const device uint2* w_row0;
    uint s1;
    {
        const uint sm = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
        const uint g0 = min(r0 + sm, p.N - 1u);
        const uint g1 = min(r0 + 8u + sm, p.N - 1u);
        w_row0 = reinterpret_cast<const device uint2*>(w + ulong(g0) * ulong(p.stride_u32));
        s1 = (g1 - g0) * (p.stride_u32 >> 1u);
    }

    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint tid = sg * 32u + lane;
    const uint xr0 = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint xco = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
    const device uint4* x_base = reinterpret_cast<const device uint4*>(x + xc);
    threadgroup half2* xd0 = reinterpret_cast<threadgroup half2*>(xs + xr0 * BK_PAD + xco);

    simdgroup_float8x8 acc0_r0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1_r0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc0_r1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1_r1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ki = k_beg; ki < k_end; ki += BK) {
        const uint k = (p.split_k == 1u && p.K == 2048u) ? ((ki + gid.x * BK) & 2047u) : ki;
        const uint k4 = k >> 3u, k_str4 = p.K >> 3u;
        #pragma clang loop unroll(full)
        for (uint rm = 0u; rm < 4u; ++rm) {
            const uint xr = xr0 + rm * 4u;
            const uint xm = (xr < M) ? 0xFFFFFFFFu : 0u;
            const uint rc = min(xr, M - 1u);
            float4 f0, f1;
            q4_uint4_to_f32x2(x_base[rc * k_str4 + k4] & xm, f0, f1);
            const half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
            const uint xo = rm * 272u;
            xd0[xo + 0u] = half2(h0.x, h1.x); xd0[xo + 4u] = half2(h0.y, h1.y);
            xd0[xo + 8u] = half2(h0.z, h1.z); xd0[xo + 12u] = half2(h0.w, h1.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint w_u2_len = p.K >> 4u;
        const uint kg = (p.g_shift == 5u) ? ((k >> 5u) + sib) : ((k >> 6u) + (sib >> 1u));
        const half2 sb0 = reinterpret_cast<const device half2*>(w_row0 + w_u2_len)[kg];
        const half2 sb1 = reinterpret_cast<const device half2*>(w_row0 + s1 + w_u2_len)[kg];
        const uint kw0 = ((k >> 5u) + sib) * 2u;

        #pragma clang loop unroll(full)
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint2 c0 = w_row0[kw0 + half_i];
            const uint2 c1 = w_row0[s1 + kw0 + half_i];
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 2u; ++wi) {
                const uint w0 = c0[wi], w1 = c1[wi];
                const uint xb = (half_i * 2u + wi) * 32u;
                simdgroup_half8x8 xf0, xf1, wf0, wf1;
                half2 h;
                simdgroup_load(xf0, xs + xb, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(xf1, xs + 8u * BK_PAD + xb, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_lo2_h2(w0), sb0.xx, sb0.yy); wf0.thread_elements()[0]=h.x; wf0.thread_elements()[1]=h.y;
                h = fma(df2_q4_lo2_h2(w1), sb1.xx, sb1.yy); wf1.thread_elements()[0]=h.x; wf1.thread_elements()[1]=h.y;
                simdgroup_multiply_accumulate(acc0_r0, wf0, xf0, acc0_r0); simdgroup_multiply_accumulate(acc1_r0, wf1, xf0, acc1_r0);
                simdgroup_multiply_accumulate(acc0_r1, wf0, xf1, acc0_r1); simdgroup_multiply_accumulate(acc1_r1, wf1, xf1, acc1_r1);

                simdgroup_load(xf0, xs + xb + 8u, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(xf1, xs + 8u * BK_PAD + xb + 8u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0), sb0.xx, sb0.yy); wf0.thread_elements()[0]=h.x; wf0.thread_elements()[1]=h.y;
                h = fma(df2_q4_hi2_h2(w1), sb1.xx, sb1.yy); wf1.thread_elements()[0]=h.x; wf1.thread_elements()[1]=h.y;
                simdgroup_multiply_accumulate(acc0_r0, wf0, xf0, acc0_r0); simdgroup_multiply_accumulate(acc1_r0, wf1, xf0, acc1_r0);
                simdgroup_multiply_accumulate(acc0_r1, wf0, xf1, acc0_r1); simdgroup_multiply_accumulate(acc1_r1, wf1, xf1, acc1_r1);

                simdgroup_load(xf0, xs + xb + 16u, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(xf1, xs + 8u * BK_PAD + xb + 16u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_lo2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf0.thread_elements()[0]=h.x; wf0.thread_elements()[1]=h.y;
                h = fma(df2_q4_lo2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf1.thread_elements()[0]=h.x; wf1.thread_elements()[1]=h.y;
                simdgroup_multiply_accumulate(acc0_r0, wf0, xf0, acc0_r0); simdgroup_multiply_accumulate(acc1_r0, wf1, xf0, acc1_r0);
                simdgroup_multiply_accumulate(acc0_r1, wf0, xf1, acc0_r1); simdgroup_multiply_accumulate(acc1_r1, wf1, xf1, acc1_r1);

                simdgroup_load(xf0, xs + xb + 24u, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(xf1, xs + 8u * BK_PAD + xb + 24u, BK_PAD, ulong2(0, 0), true);
                h = fma(df2_q4_hi2_h2(w0 >> 8u), sb0.xx, sb0.yy); wf0.thread_elements()[0]=h.x; wf0.thread_elements()[1]=h.y;
                h = fma(df2_q4_hi2_h2(w1 >> 8u), sb1.xx, sb1.yy); wf1.thread_elements()[0]=h.x; wf1.thread_elements()[1]=h.y;
                simdgroup_multiply_accumulate(acc0_r0, wf0, xf0, acc0_r0); simdgroup_multiply_accumulate(acc1_r0, wf1, xf0, acc1_r0);
                simdgroup_multiply_accumulate(acc0_r1, wf0, xf1, acc0_r1); simdgroup_multiply_accumulate(acc1_r1, wf1, xf1, acc1_r1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    simdgroup_store(acc0_r0, st + sg * 256u +   0u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc1_r0, st + sg * 256u +  64u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc0_r1, st + sg * 256u + 128u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc1_r1, st + sg * 256u + 192u, 8u, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_loc = lane & 7u, c_idx = lane >> 3u;
    #pragma clang loop unroll(full)
    for (uint mt = 0u; mt < 2u; ++mt) {
        const uint m_idx = mt * 8u + m_loc;
        if (m_idx >= M) continue;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 2u; ++t) {
            #pragma clang loop unroll(full)
            for (uint half_c = 0u; half_c < 2u; ++half_c) {
                const uint ci = c_idx + half_c * 4u;
                const uint col = r0 + t * 8u + ci;
                if (col >= p.N) continue;
                const float v = st[sg * 256u + mt * 128u + t * 64u + ci * 8u + m_loc];
                if (p.split_k > 1u) {
                    part[(ulong(sk) * ulong(M) + ulong(m_idx)) * ulong(p.N) + col] = v;
                } else if (p.out_mode == 1u) {
                    if (col < 1280u) {
                        const uint li = col >> 8u, cl = col & 255u;
                        y0[(ulong(li) * ulong(M) + ulong(m_idx)) * 256ul + cl] = bfloat(v);
                    } else {
                        const uint off = col - 1280u;
                        const uint li = off >> 8u, cl = off & 255u;
                        y1[(ulong(li) * ulong(M) + ulong(m_idx)) * 256ul + cl] = bfloat(v);
                    }
                } else if (p.out_mode == 2u) {
                    if (col < 2048u)       y0[ulong(m_idx) * 2048ul + col]            = bfloat(v);
                    else if (col < 2304u)  y1[ulong(m_idx) * 256ul + (col - 2048u)]   = bfloat(v);
                    else                   y2[ulong(m_idx) * 256ul + (col - 2304u)]   = bfloat(v);
                } else {
                    y0[ulong(m_idx) * ulong(p.N) + col] = bfloat(v);
                }
            }
        }
    }
}

// Fused permuted kproj + grouped_conv(side=0) + side=1 dyn write for M=9..16 (2 accs/SG, 4,352 B SRAM).
// Grid = (32, 1, 1), TG = (64, 1, 1).
kernel void dflash_kproj_conv_v2_m16(
    const device bfloat*   x       [[buffer(0)]],
    const device uint32_t* w_kp    [[buffer(1)]],
    const device bfloat*   base    [[buffer(2)]],
    device bfloat*         dyn_out [[buffer(3)]],
    device bfloat*         u_out   [[buffer(4)]],
    constant Df2KprojConvParams& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint  sg  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 16u, BK = 128u, BK_PAD = 136u;
    alignas(16) threadgroup half xs[16u * BK_PAD]; // 4,352 B
    const uint M = min(p.M, 16u);
    if (gid.x >= 32u || M == 0u || p.hidden_size != 2048u) return;

    const uint sm  = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    const uint sib = ((lane & 8u) >> 2u) | (lane & 1u);
    const uint tid = sg * 32u + lane;
    const uint xr0 = tid >> 4u, xc = (tid & 15u) << 3u;
    const uint xco = (((xc & 31u) >> 1u) << 3u) + ((xc >> 5u) << 1u);
    const device uint4* x_base = reinterpret_cast<const device uint4*>(x + xc);
    threadgroup half2* xd0 = reinterpret_cast<threadgroup half2*>(xs + xr0 * BK_PAD + xco);

    const uint g0 = gid.x * BN + sg * 8u + sm;
    const device uint4* w_row = reinterpret_cast<const device uint4*>(w_kp + ulong(g0) * ulong(p.stride_u32));
    simdgroup_float8x8 acc_r0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_r1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k0 = (gid.x * BK) & 2047u;
    for (uint ki = 0u; ki < 2048u; ki += BK) {
        const uint k = (ki + k0) & 2047u;
        const uint k4 = k >> 3u;
        #pragma clang loop unroll(full)
        for (uint rm = 0u; rm < 4u; ++rm) {
            const uint xr = xr0 + rm * 4u;
            const uint xm = (xr < M) ? 0xFFFFFFFFu : 0u;
            const uint rc = min(xr, M - 1u);
            float4 f0, f1;
            q4_uint4_to_f32x2(x_base[rc * 256u + k4] & xm, f0, f1);
            const half4 h0 = q4_clamp_h4(f0), h1 = q4_clamp_h4(f1);
            const uint xo = rm * 272u;
            xd0[xo + 0u] = half2(h0.x, h1.x); xd0[xo + 4u] = half2(h0.y, h1.y);
            xd0[xo + 8u] = half2(h0.z, h1.z); xd0[xo + 12u] = half2(h0.w, h1.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint woff = (k >> 5u) + sib;
        const uint kg = (p.g_shift == 5u) ? woff : ((k >> 6u) + (sib >> 1u));
        const uint4 cw = w_row[woff];
        const half2 sb = reinterpret_cast<const device half2*>(w_row + 64u)[kg];

        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint wv = cw[wi];
            const uint xb = wi * 32u;
            simdgroup_half8x8 xf0, xf1, wf;
            half2 h;
            simdgroup_load(xf0, xs + xb, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(xf1, xs + 8u * BK_PAD + xb, BK_PAD, ulong2(0, 0), true);
            h = fma(df2_q4_lo2_h2(wv), sb.xx, sb.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y;
            simdgroup_multiply_accumulate(acc_r0, wf, xf0, acc_r0); simdgroup_multiply_accumulate(acc_r1, wf, xf1, acc_r1);

            simdgroup_load(xf0, xs + xb + 8u, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(xf1, xs + 8u * BK_PAD + xb + 8u, BK_PAD, ulong2(0, 0), true);
            h = fma(df2_q4_hi2_h2(wv), sb.xx, sb.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y;
            simdgroup_multiply_accumulate(acc_r0, wf, xf0, acc_r0); simdgroup_multiply_accumulate(acc_r1, wf, xf1, acc_r1);

            simdgroup_load(xf0, xs + xb + 16u, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(xf1, xs + 8u * BK_PAD + xb + 16u, BK_PAD, ulong2(0, 0), true);
            h = fma(df2_q4_lo2_h2(wv >> 8u), sb.xx, sb.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y;
            simdgroup_multiply_accumulate(acc_r0, wf, xf0, acc_r0); simdgroup_multiply_accumulate(acc_r1, wf, xf1, acc_r1);

            simdgroup_load(xf0, xs + xb + 24u, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(xf1, xs + 8u * BK_PAD + xb + 24u, BK_PAD, ulong2(0, 0), true);
            h = fma(df2_q4_hi2_h2(wv >> 8u), sb.xx, sb.yy); wf.thread_elements()[0]=h.x; wf.thread_elements()[1]=h.y;
            simdgroup_multiply_accumulate(acc_r0, wf, xf0, acc_r0); simdgroup_multiply_accumulate(acc_r1, wf, xf1, acc_r1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* st = reinterpret_cast<threadgroup float*>(xs);
    simdgroup_store(acc_r0, st + sg * 64u, 8u, ulong2(0, 0), false);
    simdgroup_store(acc_r1, st + 128u + sg * 64u, 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint gl = tid >> 4u;
        const uint is_d1 = (tid >> 3u) & 1u;
        const uint ml = tid & 7u;
        const uint g = gid.x * 4u + gl;
        const uint st_col = gl * 4u + 2u + is_d1;
        #pragma clang loop unroll(full)
        for (uint mt = 0u; mt < 2u; ++mt) {
            const uint r = mt * 8u + ml;
            if (r < M) {
                dyn_out[ulong(r) * 512ul + 256ul + ulong(is_d1 * 128u + g)] = bfloat(st[mt * 128u + st_col * 8u + ml]);
            }
        }
    }

    const uint c = gid.x * 64u + tid;
    const uint gl = tid >> 4u;
    const float b0 = float(base[c]);
    const float b1 = float(base[2048ul + c]);
    for (uint bi = 0u; bi < p.batch; ++bi) {
        float x_prev = 0.0f;
        for (uint pos = 0u; pos < p.block_size; ++pos) {
            const uint r = bi * p.block_size + pos;
            const uint mt = r >> 3u, ml = r & 7u;
            const float d0 = float(bfloat(st[mt * 128u + (gl * 4u + 0u) * 8u + ml]));
            const float d1 = float(bfloat(st[mt * 128u + (gl * 4u + 1u) * 8u + ml]));
            const float xc = float(x[ulong(r) * 2048ul + c]);
            float y = (b0 + d0) * xc;
            if (pos > 0u) y = fma(b1 + d1, x_prev, y);
            u_out[ulong(r) * 2048ul + c] = bfloat(y);
            x_prev = xc;
        }
    }
}
