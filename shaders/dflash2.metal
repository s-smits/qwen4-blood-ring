// ============================================================================
// DFlash 2 (RadixArk/Qwen4-35B-A3B-Dflash2) — Apple7 Metal 3.2 Kernels
//
// 6 specialized kernels (all dense/quantized matmuls reuse qlinear.metal;
// embedding & 1-centered RMSNorm reuse embed_ple_mtp.metal; tap copy lives in
// hc_kernels.metal so 8 GB worker ranks never need to compile this file):
//   1. dflash2_grouped_conv_bf16       — 2-tap grouped dynamic conv (+optional residual)
//   2. dflash2_qk_norm_rope_ctx_bf16   — 1-centered 128-dim RMSNorm + full NeoX RoPE
//                                        (+optional SWA-2048 context K/V ring write)
//   3. dflash2_swiglu_bf16             — vectorized SiLU(gate) * up -> BF16
//   4. dflash2_swa_sdpa_bf16           — causal SWA-2048 GQA SDPA (ctx ring + block KV)
//   5. dflash2_lm_head_top16_stage1_*  — fused Q6/MSB-4 LM head -> Top-16 partials
//      + dflash2_lm_head_top16_stage2  — exact sorted Top-16 merge (32 B SRAM)
//   6. dflash2_selector_walk_bf16      — unscaled rank-256 autoregressive selector walk
// ============================================================================

struct alignas(16) Df2ConvParams {
    uint32_t batch;
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t group_size;
    uint32_t side;
    uint32_t add_residual;
    uint32_t _p0;
    uint32_t _p1;
};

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

struct alignas(16) Df2SdpaParams {
    uint32_t batch;
    uint32_t block_size;
    uint32_t hq;
    uint32_t hkv;
    uint32_t head_dim;
    uint32_t ring_cap;
    uint32_t window_size;
    uint32_t _p0;
    float    scale;
    uint32_t past_lens[4];
    uint32_t _p1;
    uint32_t _p2;
    uint32_t _p3;
};

struct alignas(16) Df2Top16Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t w_stride;
    uint32_t g_stride;
    uint32_t num_blocks;
    uint32_t is_msb4;
    uint32_t _p0;
};

struct alignas(16) Df2WalkParams {
    uint32_t batch;
    uint32_t edges;
    uint32_t rank;
    uint32_t top_k;
};

// ============================================================================
// 1. DFlashGroupedConv (2-tap causal dynamic conv, optional residual add)
//    Grid = (1, L, B), TG = (256, 1, 1); each thread handles 8 channels
//    (all 8 share group g = (tid * 8) >> 4 = tid >> 1 for group_size == 16).
//    base_kernel is loaded via 8B-aligned q4_ld_bf16x4 for safetensors safety.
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
    const float4 b0_lo  = q4_ld_bf16x4(base + b0_off);
    const float4 b0_hi  = q4_ld_bf16x4(base + b0_off + 4u);

    const ulong x_off   = row * ulong(p.hidden_size) + c0;
    float4 xc_lo, xc_hi;
    q4_ld_bf16x8(x + x_off, xc_lo, xc_hi);

    float4 y_lo = (b0_lo + d0) * xc_lo;
    float4 y_hi = (b0_hi + d0) * xc_hi;

    if (pos > 0u) {
        const float4 b1_lo = q4_ld_bf16x4(base + b1_off);
        const float4 b1_hi = q4_ld_bf16x4(base + b1_off + 4u);
        float4 xp_lo, xp_hi;
        q4_ld_bf16x8(x + (row - 1ul) * ulong(p.hidden_size) + c0, xp_lo, xp_hi);
        y_lo = fma(b1_lo + d1, xp_lo, y_lo);
        y_hi = fma(b1_hi + d1, xp_hi, y_hi);
    }

    if (p.add_residual != 0u) {
        y_lo = float4(bfloat4(y_lo));
        y_hi = float4(bfloat4(y_hi));
        float4 r_lo, r_hi;
        q4_ld_bf16x8(res + x_off, r_lo, r_hi);
        y_lo += r_lo;
        y_hi += r_hi;
    }

    q4_st_bf16x8(out + x_off, y_lo, y_hi);
}

// ============================================================================
// 2. Per-Head 1-Centered 128-Dim RMSNorm + Full NeoX Half-Split RoPE
//    Optional context K/V ring write when p.is_ctx_write != 0.
//    Grid = (n_heads, n_rows, 1), TG = (64, 1, 1) (2 simdgroups, 1 pair/thread).
// ============================================================================
kernel void dflash2_qk_norm_rope_ctx_bf16(
    const device bfloat*   qk_in         [[buffer(0)]],
    const device bfloat*   norm_w        [[buffer(1)]],
    const device int*      pos_ids       [[buffer(2)]],
    device bfloat*         out_or_k_ring [[buffer(3)]],
    const device bfloat*   v_in          [[buffer(4)]],
    device bfloat*         v_ring        [[buffer(5)]],
    constant Df2QkRopeParams& p          [[buffer(6)]],
    uint3 gid                            [[threadgroup_position_in_grid]],
    uint  tid                            [[thread_index_in_threadgroup]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]]
) {
    const uint h   = gid.x;
    const uint row = gid.y;
    const uint half_d = p.head_dim >> 1u;
    if (h >= p.n_heads || row >= p.n_rows || tid >= half_d) return;

    const ulong base_off = (ulong(row) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    const float x0 = float(qk_in[base_off + tid]);
    const float x1 = float(qk_in[base_off + tid + half_d]);

    threadgroup float tg_sq[2];
    const float s_sg = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) tg_sq[sg] = s_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((tg_sq[0] + tg_sq[1]) / float(p.head_dim) + p.rms_eps);

    const float nx0 = float(bfloat(x0 * inv * float(norm_w[tid])));
    const float nx1 = float(bfloat(x1 * inv * float(norm_w[tid + half_d])));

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
    } else {
        out_or_k_ring[base_off + tid]          = rx0;
        out_or_k_ring[base_off + tid + half_d] = rx1;
    }
}

// ============================================================================
// 3. Vectorized SwiGLU (SiLU(gate) * up -> BF16, 8 elems/thread)
// ============================================================================
kernel void dflash2_swiglu_bf16(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up   [[buffer(1)]],
    device bfloat*       out  [[buffer(2)]],
    constant uint4&      p    [[buffer(3)]],
    uint tid                  [[thread_position_in_grid]]
) {
    if (tid >= p.x) return;
    const ulong off = ulong(tid) * 8ul;
    float4 g0, g1, u0, u1;
    q4_ld_bf16x8(gate + off, g0, g1);
    q4_ld_bf16x8(up   + off, u0, u1);
    bfloat4 o0(
        q4_bf16_swiglu(g0.x, u0.x), q4_bf16_swiglu(g0.y, u0.y),
        q4_bf16_swiglu(g0.z, u0.z), q4_bf16_swiglu(g0.w, u0.w)
    );
    bfloat4 o1(
        q4_bf16_swiglu(g1.x, u1.x), q4_bf16_swiglu(g1.y, u1.y),
        q4_bf16_swiglu(g1.z, u1.z), q4_bf16_swiglu(g1.w, u1.w)
    );
    *reinterpret_cast<device uint4*>(out + off) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
}

// ============================================================================
// 4. Causal SWA-2048 GQA SDPA (Context Ring + Scratch Block KV, B <= 4)
//    Grid = (hq=16, L, B), TG = (32, 4, 1) (4 simdgroups split-K, 4 dims/lane).
//    Half-open [k_start, past_len) avoids past_len==0 underflow; empty-SG guard
//    prevents NaN under fast-math when total_k < 4.
// ============================================================================
kernel void dflash2_swa_sdpa_bf16(
    const device bfloat* Q      [[buffer(0)]],
    const device bfloat* K_ctx0 [[buffer(1)]],
    const device bfloat* V_ctx0 [[buffer(2)]],
    const device bfloat* K_ctx1 [[buffer(3)]],
    const device bfloat* V_ctx1 [[buffer(4)]],
    const device bfloat* K_ctx2 [[buffer(5)]],
    const device bfloat* V_ctx2 [[buffer(6)]],
    const device bfloat* K_ctx3 [[buffer(7)]],
    const device bfloat* V_ctx3 [[buffer(8)]],
    const device bfloat* K_blk  [[buffer(9)]],
    const device bfloat* V_blk  [[buffer(10)]],
    device bfloat*       Out    [[buffer(11)]],
    constant Df2SdpaParams& p   [[buffer(12)]],
    uint3 gid                   [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    const uint hq_i = gid.x;
    const uint pos  = gid.y;
    const uint b    = gid.z;
    if (hq_i >= p.hq || pos >= p.block_size || b >= p.batch) return;

    const uint gqa  = p.hq / p.hkv;
    const uint hkv_i = hq_i / gqa;
    const uint d0   = lane * 4u;
    const ulong q_off = ((ulong(b) * ulong(p.block_size) + ulong(pos)) * ulong(p.hq) + ulong(hq_i)) * ulong(p.head_dim) + d0;
    const float4 qv = q4_ld_bf16x4(Q + q_off) * p.scale;

    const device bfloat* K_ring = (b == 0u) ? K_ctx0 : ((b == 1u) ? K_ctx1 : ((b == 2u) ? K_ctx2 : K_ctx3));
    const device bfloat* V_ring = (b == 0u) ? V_ctx0 : ((b == 1u) ? V_ctx1 : ((b == 2u) ? V_ctx2 : V_ctx3));

    const uint past_len = p.past_lens[b];
    const uint q_pos    = past_len + pos;
    const uint k_start  = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    const uint ctx_len  = (past_len > k_start) ? (past_len - k_start) : 0u;
    const uint blk_len  = pos + 1u;
    const uint total_k  = ctx_len + blk_len;
    const uint mask     = p.ring_cap - 1u;
    const ulong ring_h_base = ulong(hkv_i) * ulong(p.ring_cap);
    const ulong blk_b_base  = ulong(b) * ulong(p.block_size);

    float  m_sg = -INFINITY;
    float  l_sg = 0.0f;
    float4 o_sg = float4(0.0f);

    for (uint idx = sg; idx < total_k; idx += 4u) {
        float4 kv, vv;
        if (idx < ctx_len) {
            const uint slot = (k_start + idx) & mask;
            const ulong kv_off = (ring_h_base + ulong(slot)) * ulong(p.head_dim) + d0;
            kv = q4_ld_bf16x4(K_ring + kv_off);
            vv = q4_ld_bf16x4(V_ring + kv_off);
        } else {
            const uint j = idx - ctx_len;
            const ulong kv_off = ((blk_b_base + ulong(j)) * ulong(p.hkv) + ulong(hkv_i)) * ulong(p.head_dim) + d0;
            kv = q4_ld_bf16x4(K_blk + kv_off);
            vv = q4_ld_bf16x4(V_blk + kv_off);
        }
        const float score = simd_sum(dot(qv, kv));
        if (l_sg == 0.0f) {
            m_sg = score;
            l_sg = 1.0f;
            o_sg = vv;
        } else {
            const bool higher = score > m_sg;
            const float r = exp(-abs(score - m_sg));
            const float alpha = higher ? r : 1.0f;
            const float beta  = higher ? 1.0f : r;
            o_sg = fma(o_sg, alpha, beta * vv);
            l_sg = fma(l_sg, alpha, beta);
            m_sg = max(m_sg, score);
        }
    }

    threadgroup float  sm_m[4];
    threadgroup float  sm_l[4];
    threadgroup float4 sm_o[4][32];
    if (lane == 0u) { sm_m[sg] = m_sg; sm_l[sg] = l_sg; }
    sm_o[sg][lane] = o_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_g = -INFINITY;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (sm_l[s] > 0.0f) m_g = max(m_g, sm_m[s]);
        }
        float  l_g = 0.0f;
        float4 o_g = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (sm_l[s] > 0.0f) {
                const float w = exp(sm_m[s] - m_g);
                l_g = fma(sm_l[s], w, l_g);
                o_g = fma(sm_o[s][lane], w, o_g);
            }
        }
        const float inv_l = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
        q4_st_bf16x4(Out + q_off, o_g * inv_l);
    }
}

// ============================================================================
// 5. Fused Q6 / MSB-4 LM Head -> Top-16 (Stage 1 + Stage 2)
//    Stage 1: standalone Apple7 simdgroup_half8x8 MMA over common.h with
//      0-byte TG-SRAM register-resident SIMD Top-16 (lanes 0..15 hold sorted
//      Top-16 per row, simd_ballot 1-cycle rejection, shuffle-up insert):
//      - M <= 8          -> BM=8,  BN=32, BK=64  (5 TGs/core via 0-B Top-16 SRAM!)
//      - M 9..16         -> BM=16, BN=32, BK=64  (4 TGs/core via 0-B Top-16 SRAM!)
//    Emits sorted descending [M, num_blocks, 16] partial values & IDs.
//    Stage 2: 16-round k-way merge across num_blocks=112 (32 B SRAM).
// ============================================================================
static inline void df2_reg_top16_insert(
    thread float& tv, thread int& ti, float v, int id, uint lane
) {
    const float wv = simd_broadcast(tv, 15u);
    const int   wi = simd_broadcast(ti, 15u);
    if (isnan(v) || v < wv || (v == wv && (wi >= 0 && id >= wi))) return;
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

template <uint BITS, uint BM, uint BN, uint BK>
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
    constexpr uint BK_PAD      = (BN == 64u) ? (BK + 4u) : (BK + 8u);
    constexpr uint STAGE_LD    = BN + 4u;
    constexpr uint WORDS       = (BITS == 4u) ? 2u : 3u;
    constexpr uint X_PER_LANE  = BM * BK / 128u;
    constexpr uint W_PER_LANE  = BN * BK / 128u;
    static_assert(BN == 32u && BK == 64u && W_PER_LANE == 16u, "One 16-weight chunk per lane");
    constexpr uint TM          = BM / 8u;
    constexpr uint TN          = BN / 32u;
    constexpr uint ROWS_PER_SG = BM / 4u;

    const uint tid = sg * 32u + lane;
    const uint M   = min(p.M, BM);
    const ulong Kw = (p.w_stride != 0u) ? ulong(p.w_stride) : (ulong(p.K >> 4u) * WORDS);
    const ulong Kg = (p.g_stride != 0u) ? ulong(p.g_stride) : ulong(p.K >> 6u);

    // Lanes 0..15 hold sorted Top-16 in registers (0 bytes of TG memory).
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

    for (uint y_col = gid.x * BN; y_col < p.N; y_col += p.num_blocks * BN) {
        const uint gn   = y_col + wr;
        const bool w_ok = (gn < p.N);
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

        // Software weight prefetch (k = 0) to hide DRAM latency behind Apple7 MMA.
        uint32_t pf_w[WORDS];
        ushort2  pf_sb = ushort2(s_row[wc >> 6u], b_row[wc >> 6u]) & wm;
        {
            const device uint32_t* wp0 = w_row + ulong(wc >> 4u) * WORDS;
            if (BITS == 4u) {
                const uint2 pw = *reinterpret_cast<const device uint2*>(wp0);
                pf_w[0u] = pw.x; pf_w[1u] = pw.y;
            } else {
                pf_w[0u] = wp0[0u]; pf_w[1u] = wp0[1u]; pf_w[2u] = wp0[2u];
            }
        }

        for (uint k = 0u; k < p.K; k += BK) {
            if ((X_PER_LANE & 7u) == 0u) {
                const device uint4* xsrc8 = reinterpret_cast<const device uint4*>(x_row + k);
                #pragma unroll
                for (uint j = 0u; j < X_PER_LANE / 8u; ++j) {
                    float4 f0, f1;
                    q4_uint4_to_f32x2(xsrc8[j] & xm32, f0, f1);
                    xdst[j * 2u + 0u] = half4(f0);
                    xdst[j * 2u + 1u] = half4(f1);
                }
            } else {
                const device ushort4* xsrc = reinterpret_cast<const device ushort4*>(x_row + k);
                #pragma unroll
                for (uint j = 0u; j < X_PER_LANE / 4u; ++j) {
                    xdst[j] = half4(q4_u16x4_to_f4(xsrc[j] & xm16));
                }
            }

            const float2 sbf = as_type<float2>(uint2(pf_sb) << 16u);
            const half sc_h = half(((BITS == 4u) ? (4.0f * sbf.x) : sbf.x) * 64.0f);
            const half bi_h = half(((BITS == 4u) ? fma(1.5f, sbf.x, sbf.y) : sbf.y) * 64.0f);

            {
                half4 q0, q1, q2, q3;
                if (BITS == 4u) {
                    q4_q4_unpack16_swar(uint2(pf_w[0u], pf_w[1u]), q0, q1, q2, q3);
                } else {
                    q4_q6_unpack16_h4(pf_w[0u], pf_w[1u], pf_w[2u], q0, q1, q2, q3);
                }
                wdst[0u] = fma(q0, sc_h, bi_h);
                wdst[1u] = fma(q1, sc_h, bi_h);
                wdst[2u] = fma(q2, sc_h, bi_h);
                wdst[3u] = fma(q3, sc_h, bi_h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Issue next K-slice weight loads BEFORE MMA so DRAM latency overlaps MMA execution.
            const uint nk = k + BK;
            if (nk < p.K) {
                const uint ng = (nk + wc) >> 6u;
                pf_sb = ushort2(s_row[ng], b_row[ng]) & wm;
                const device uint32_t* wpn = w_row + ulong((nk + wc) >> 4u) * WORDS;
                if (BITS == 4u) {
                    const uint2 pw = *reinterpret_cast<const device uint2*>(wpn);
                    pf_w[0u] = pw.x; pf_w[1u] = pw.y;
                } else {
                    pf_w[0u] = wpn[0u]; pf_w[1u] = wpn[1u]; pf_w[2u] = wpn[2u];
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

        // Store tile logits into shared memory, then 32-wide SIMD-ballot + register Top-16 update.
        #pragma unroll
        for (uint tm = 0u; tm < TM; ++tm)
            #pragma unroll
            for (uint tn = 0u; tn < TN; ++tn)
                simdgroup_store(acc[tm][tn], smem + (tm * 8u) * STAGE_LD + sg_n + tn * 8u, STAGE_LD, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
            const uint r = sg * ROWS_PER_SG + dr;
            if (r >= M) continue;
            const threadgroup float* crow = smem + r * STAGE_LD;
            #pragma unroll
            for (uint c_off = 0u; c_off < BN; c_off += 32u) {
                const uint  c  = c_off + lane;
                const uint  gn = y_col + c;
                const float v  = (gn < p.N) ? float(bfloat(crow[c] * 0.015625f)) : -INFINITY;
                const float fv = simd_broadcast(tv[dr], 15u);
                const int   fi = simd_broadcast(ti[dr], 15u);
                const bool  cand = (gn < p.N) && !isnan(v) && (v > fv || (v == fv && (fi < 0 || int(gn) < fi)));
                uint mask = uint(simd_vote::vote_t(simd_ballot(cand)));
                while (mask != 0u) {
                    const uint  l  = ctz(mask);
                    mask &= (mask - 1u);
                    const float vl = simd_broadcast(v, l);
                    df2_reg_top16_insert(tv[dr], ti[dr], vl, int(y_col + c_off + l), lane);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < 16u) {
        #pragma unroll
        for (uint dr = 0u; dr < ROWS_PER_SG; ++dr) {
            const uint r = sg * ROWS_PER_SG + dr;
            if (r < M) {
                const ulong dst = (ulong(r) * ulong(p.num_blocks) + ulong(gid.x)) * 16ul;
                part_vals[dst + lane] = tv[dr];
                part_ids[dst + lane]  = ti[dr];
            }
        }
    }
}

#define DF2_TOP16_STAGE1_KERNEL(NAME, BITS, BM, BN, BK, SMEM_N) \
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
    df2_lm_head_top16_stage1_impl<BITS, BM, BN, BK>(x, w, scales, biases, part_vals, part_ids, p, smem, gid, sg, lane); \
}

DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_q6_m8,    6u,  8u, 32u,  64u, 1440u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_q6_m16,   6u, 16u, 32u,  64u, 1728u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_msb4_m8,  4u,  8u, 32u,  64u, 1440u)
DF2_TOP16_STAGE1_KERNEL(dflash2_lm_head_top16_stage1_msb4_m16, 4u, 16u, 32u,  64u, 1728u)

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

        // Deterministic simdgroup argmax (strict > on value, smaller token ID on tie).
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
// 6. CandidateSelector Autoregressive Walk (Unscaled Rank-256, Top-16)
//    Grid = (B, 1, 1), TG = (256, 1, 1) (8 simdgroups, 1 thread per rank dim).
//    Scalar bfloat codebook loads (8B-safe), ulong indexing, 2 barriers inside
//    k=0..15 loop + 1 barrier after tg_prev broadcast.
// ============================================================================
kernel void dflash2_selector_walk_bf16(
    const device int*    anchor_ids [[buffer(0)]],
    const device int*    cand_ids   [[buffer(1)]],
    const device float*  unary      [[buffer(2)]],
    const device bfloat* hp         [[buffer(3)]],
    const device bfloat* pred_cb    [[buffer(4)]],
    const device bfloat* succ_cb    [[buffer(5)]],
    device int*          out_drafts [[buffer(6)]],
    constant Df2WalkParams& p       [[buffer(7)]],
    uint3 gid                       [[threadgroup_position_in_grid]],
    uint  tid                       [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]
) {
    const uint b = gid.x;
    if (b >= p.batch || tid >= p.rank) return;

    threadgroup float partial[16][8];
    threadgroup int   tg_prev;

    int prev = anchor_ids[b];
    for (uint e = 0u; e < p.edges; ++e) {
        const ulong row = ulong(b) * ulong(p.edges) + ulong(e);
        const float g = float(bfloat(float(pred_cb[ulong(prev) * ulong(p.rank) + tid])
                      * float(hp[row * ulong(p.rank) + tid])));

        for (uint k = 0u; k < p.top_k; ++k) {
            const int cid = cand_ids[row * ulong(p.top_k) + k];
            const float prod = (cid >= 0) ? (g * float(succ_cb[ulong(cid) * ulong(p.rank) + tid])) : 0.0f;
            const float sg_sum = simd_sum(prod);
            if (lane == 0u) partial[k][sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_s   = -INFINITY;
            int   best_tok = 0;
            for (uint k = 0u; k < p.top_k; ++k) {
                const int cid = cand_ids[row * ulong(p.top_k) + k];
                if (cid >= 0) {
                    const float dot_v = float(bfloat(((partial[k][0] + partial[k][1]) + (partial[k][2] + partial[k][3]))
                                      + ((partial[k][4] + partial[k][5]) + (partial[k][6] + partial[k][7]))));
                    const float tot = unary[row * ulong(p.top_k) + k] + dot_v;
                    if (k == 0u || tot > best_s) {
                        best_s   = tot;
                        best_tok = cid;
                    }
                }
            }
            tg_prev = best_tok;
            out_drafts[row] = best_tok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prev = tg_prev;
    }
}
