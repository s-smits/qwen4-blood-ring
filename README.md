# qwen4-blood-ring

Pure-Blood + Metal 3.2 + Apple Neural Engine (ANE) distributed pipeline-parallel inference server for **Qwen4-35B-A3B** (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) across heterogeneous Apple Silicon Macs (tested on two 16 GB + two 8 GB fanless M1 MacBook Airs, `~50 W` total wall draw).

Serves an OpenAI-compatible `/v1/chat/completions` API with streaming `<think>` and `<tool_call>` parsing, distributed prefix caching, `K=1..5` speculative MTP (dynamic shortlist `draft_lm_head` + single-command-buffer GPU-chained drafting) + CPU prompt-lookup drafting, 4-stream Walsh-Hadamard `h4_6444`/`h4_8444` and asymmetric `wht644`/`wht665` activation wire compression over striped TCP (or raw BF16 over wired 2.5 GbE / `2×2` 40 Gbps USB4), custom Apple7 `simdgroup_half8x8` Metal 3.2 kernels (QLinear `BM=64 SW=4`, HyperConnections, Zinc MoE, concurrent OXIL MoE, default-ON native-FP16 GDN SSM states with `S=5..6` verify and fused speculative rollback-prologue, adaptive least-squares `TQ4` KV, and 2-level `Quest-RoPE` + `TILE_T=4` Split-K sparse gathered KV), a built-in VRAM/wired-memory calculator (`qwen4-blood vram-calc`), and a live TUI monitor (`qwen4-blood watch`). Supports **`8 × 64k` (`518k` active tokens)** and **`4 × 128k` (`512k+` active tokens)** within `48 GB` aggregate unified RAM, in **`~54.7k` LOC** with zero Python, MLX, C, or Objective-C files in the repository.

![Throughput progression and network ceiling](assets/01_throughput_and_network_ceiling.png)

## Pure Blood on three M1 MacBook Airs

The Blood v0.0.23 runtime in [crates/](crates/) drives Metal 3.2 (`shaders/`) and the ANE directly, with no Python, MLX, or C/ObjC in the serving path. The live Wi-Fi ring runs **28 of 40 layers** across three M1 MacBook Airs (`10/12/9/9` split with R1 offline): R0 (16 GB, Q8 KV) embeds tokens and runs layers 30–39 plus `lm_head` and MTP; R2 (8 GB, Q4 KV) runs layers 12–20; R3 (8 GB, K8/V4 KV) runs layers 21–29. Because R1 is absent, three-Air ring runs measure pipeline throughput and repeatability with real weights rather than full-model quality.

### Live eight-request Wi-Fi throughput

Using [the three-node profile](configs/three_air_live.json) (`wht665`, `--tcp-qos vo`, built-in AWDL suppression, `--tcp-conns 1` on R0 and `2` on R2/R3, `--cache-embed --compact-embed --pipeline-slots 5 --micro-batch-max 4 --default-draft-k 0 --batch-draft-k 0`, lossless `affine24` packed workers), one external HTTP client sent ten waves of eight concurrent requests per prompt set across two restarted sessions (natural stopping, 64-token cap):

| Prompt set | Session 1 tok/s | Session 2 tok/s | Waves ≥60 | Tokens | Wall s | Pooled tok/s | Identical repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard (8 prompts × 10) | 61.08 | 60.88 | 17/20 | 9,120 | 149.565 | **60.98** | 144/144 |
| [40 varied prompts](benchmarks/eight_prompts.txt) × 2 | 65.65 | 64.15 | 16/20 | 9,944 | 153.245 | **64.89** | 80/80 |

- **Fixed-length 64 tokens/request (`wht644`, `slots=3`, `1/2/2` TCP, exact-parity build):** Standard **81.20 tok/s pooled** (`84.06 tok/s` median, `56.81 tok/s` cold wave 1, `79.73–92.78 tok/s` warm waves 2–10, `72/72` identical, `+0.0 MiB` swap), Varied **64.93 tok/s pooled** (`64.40 tok/s` median, `87.06 tok/s` on prefix-hit wave 6, `40/40` identical, `+0.0 MiB` swap).
- **Native `bench-ring` (`wht644`, `max_tokens=64`):** Cold uncached `conc=8` **57.6 tok/s** (`gpu=25.62 ms`, `net=49.30 ms`) and `conc=16` **81.7 tok/s** (`gpu=31.51 ms`, `net=52.84 ms`); warm cached `conc=8` **92.62 tok/s** (`TTFT med=75.4 ms`, `gpu=25.79 ms`, `net=28.24 ms`) and `conc=16` **95.66 tok/s** (`gpu=31.31 ms`).
- **Live `K=1` ANE decode & Cancel-Preserve:** Ragged batched `K=1` MTP with in-MIL chunked `reduce_max`/`reduce_argmax` (`3 KiB` vs `15.89 MiB`, `32 -> 2` output IOSurfaces) and `cacheInference:YES` sustains **`95.8%` ANE‖GPU overlap** (`1,499/1,564` batches, `0` failures). Because the 28-layer 3-Air split skips R1's 12 middle layers, pretrained 40-layer MTP acceptance drops to `~20%` on 3-Air for both Metal Q6 and ANE LUT4, so `K=0` is faster on 3-Air while the full ragged `K=1 + ANE` path targets the 40-layer 4-Air ring. Aborting a stream mid-flight preserves remaining streams and returns `active_requests=0`.
- **Key ring mechanisms:** host-side Q8 embedding lookup with 512-row connection-local `--cache-embed` + `--compact-embed` (cuts first-hop bytes by 75% and reduces cached two-token frames from `3,295 B` to `119 B`), startup R0 coda warmup (`L=1` + `L=32`), 2-CB early kickoff in `stage_run_layers`, zero-I2F `half2` SWAR dequant with exact sequential FMA ordering, zero-wait joined decode/verify pairs at R0 (`joined_coda_calls`), branchless NEON `wht644` with parallel unpack, fused router + shared-expert Metal dispatches, single-row lossless Q6 bound-and-refine vocabulary scan, and deterministic solo-vs-batch reduction order for 1–4 independent rows.

```sh
bin/qwen4-blood bench-ring --url http://127.0.0.1:18080 --eight --ignore-eos --min-tps 60
bin/qwen4-blood bench-ring --url http://127.0.0.1:18080 --eight --min-tps 60
bin/qwen4-blood bench-ring --url http://127.0.0.1:18080 --eight --min-tps 60 --standard-prompts
```

### Stage timings, MLX comparison, and parity

All measurements ran on idle M1 MacBook Airs with real weights and `+0.0 MiB` added swap.

| Metric (M1 Air) | Baseline (`87a489d`) | Current Pure-Blood (Metal 3.2) | Notes |
| --- | ---: | ---: | --- |
| Matched R0 `B1 L1` vs MLX 0.32.5 | `21.79 ms` (MLX) | **`17.73 ms`** (`17.27 ms` GPU) | **`-18.6%`** lower wall latency (`+22.9%` stage throughput), `5,5,4,4` `head_msb` (`M=1`), ANE off |
| R0 `B1 L1 / B2 L2 / B4 L1` (`ctx=256`) | `22.78 / — / —` | **`17.73 / 29.06 / 29.91 ms`** | `B2 L2`: `137.6 tok/s/rank`; `B4 L1`: `133.7 tok/s/rank`; `cold_load = 160 ms` (`16.4×` faster) |
| R0 `B4 L2` (`K=1`, ctx=256) wall (`gpu`) | `67.90 ms` | **`37.64 ms`** (`36.98 ms` GPU) | **`-44.6%`** vs baseline; **`212.5 tok/s/rank`** (`B=2 L=4`: **`37.08 ms` / `215.7`**, `ctx=4096`: **`39.18 ms`**, `QSA R<=2` + FP16 GDN) |
| R0 `B4 L3` (`K=2`, ctx=256) wall (`gpu`) | — | **`53.33 ms`** (`52.55 ms` GPU) | **`225.0 tok/s/rank`** (`B=2 L=5`: **`49.13 ms`**, `B=2 L=6`: **`52.75 ms` / `227.5`**) via `QSA R<=2`, `s6` GDN, `zinc_route_gu_mma16` double-prefetch |
| R0 `B4 L4` (`K=3`, ctx=256) wall (`gpu`) | — | **`59.22 ms`** (`58.39 ms` GPU) | **`270.2 tok/s/rank`** (`-14.1 ms` vs `73.30 ms`; `7L` `7/12/11/10` shard: **`43.54 ms` / `367.5`**) |
| R0 lossless MTP `B1 L1 / B2 L2 / B4 L2` (`24k↔49k` `MSB-4` shortlist) | — | **`2.43 / 3.29 / 4.56 ms`** | **`3.1×–4.1×` faster** (`2.00 / 2.73 / 3.85 ms` GPU, **`411 / 608 / 878 tok/s/rank`**, self-tuning `24k↔49k`, exact full-248k target verify) |
| R0 lossless MTP `B1 K=3 / B2 K=3 / B2 K=4` GPU-chained | — | **`6.51 / 7.83 / 10.30 ms`** | **`3.5×` faster** (`5.95 / 7.24 / 9.63 ms` GPU, **`461 / 766 / 777 tok/s/rank`**, `-19.7 / -26.2 ms` saved on R0) |
| R3 `B1 L1 / B4 L1` (8 GB Air, `affine24`) | `13.67 / —` | **`11.38 / 19.35 ms`** | Packed `affine24` saves `108 MiB`/worker (`0` BF16 diffs; **`206.8 tok/s/rank`** at `B4 L1`) |
| R3 `B4 L2` (8 GB Air, `affine24`, `kv=84` / `TQ4`) | `43.68 ms` | **`25.68 ms`** (`25.08 ms` GPU) | **`311.5 tok/s/rank`** (`TQ4` `kv=44`: **`25.98 ms` / `308.0`**, `B=2 L=4`: **`26.00 ms` / `307.6`**, `4.12 GiB` Metal, `+0.0 MiB` swap) |
| R3 `B4 L3 / L4` (8 GB Air, `affine24`) | — | **`35.30 / 41.37 ms`** | `34.65 / 40.72 ms` GPU (**`340.0 / 386.8 tok/s/rank`**, `B=2 L=5`: **`32.74 ms`**, `B=2 L=6`: **`35.51 ms` / `337.9`**, `4.12 GiB` Metal, `+0.0 MiB` swap) |
| R0 Pure-Metal prefill `L=256 / 512` (ANE off) | `560.9 / 949.2 ms` (GPU) | **`403.7 / 713.1 ms`** | **`634.1 / 718.0 tok/s/rank`** (`-28.0% / -24.9%` pure GPU via `BM=64` QLinear + `BK=64` grouped MoE MMA + fast GDN WY) |
| R0 ANE + Metal prefill `L=256 / 512` (`--ane auto`) | `547.8 / 849.9 ms` | **`321.8 / 550.7 ms`** | **`795.5 / 929.8 tok/s/rank`** (`wall - gpu = 2.4 / 3.0 ms` via dual-bank async `MTLSharedEvent` IOSurfaces, `+0.0 MiB` swap) |
| 10-layer QSA `Quest-RoPE` indexer (`128K`, M1) | `10.17–11.48 ms` | **`3.33–3.54 ms`** (`B=4 L=2`) | **`3.05×–3.25×`** at `B=4 L=2` (`4.17×–4.41×` at `B=1 L=1`; `0 B` `< 16K`, `99.76%` top-512 recall, `0.00000` golden diff) |

**Exact MLX parity:** Across the real-weight R0 golden suites, the Metal 3.2 kernels passed **39/39** out of the box with default-ON `GDN_SSM_MODE_FP16` (`r0_l30/l31_prefill64 cos = 1.000000`, `r0_coda_prefill64 logits_cos = 0.999999 / h_cos = 1.000000`, `0/16,384` verify mismatches), plus **3/3 + 3/3 + 3/3** (`prompt`, `prompt64`, `continuation`: **200 of 200** advancing greedy next-token IDs across 64- and 256-token real prompts from [benchmarks/eight_prompts.txt](benchmarks/eight_prompts.txt) with **0 of 1,638,400** BF16 hidden mismatches), solo-vs-batch joined-pair parity, depth-2 worker pipeline 0-ULP GPU parity, live zero-copy shared-prefix Cascade QSA runtime parity & NVMe spill round-trip across all 5 KV modes (`cos >= 0.99999`, `0` Metal bytes leaked), 3-mode (`FP32`/`INT16`/`FP16`) forced-rejection fused GDN rollback-prologue GPU parity, and **248/248** uncached Blood release tests.

### Full 524k 8 GB memory soak & optional lossless `affine24` packing

`qwen4-blood pack-affine24` ([crates/cli/pack_affine24.blood](crates/cli/pack_affine24.blood)) packs Q4 expert `(scale, bias)` pairs from 4 bytes to 3 bytes per group of 64 losslessly (`0` bit diffs across all `11,976,704` checked BF16 values on R2/R3), saving `108 MiB` per 8 GB worker while leaving original MLX shards untouched. With packed shards and 25 MiB dynamic worker scratch, both 8 GB workers run the full 524,288-token soak well under the `5.75 GiB` Metal cap:

| Worker and layout | Peak Metal | Peak extra swap | Full-context decode | Result |
| --- | ---: | ---: | ---: | --- |
| R2, `4 × 131,072`, Q4 | `4.803 GiB` | `+0.0` to `+24.4 MiB` (idle) | `24.12 ms/step` | **Pass** (idle) |
| R3, `8 × 65,536`, K8/V4 (default FP16 GDN) | `5.069 GiB` | `+0.0 MiB` thru slot 6 (`4.85 GiB`) | `20.20 ms/step` (`-13.4%`) | **Pass** (`< 5.75 GiB`) |
| R3, `8 × 65,536`, `TQ4` (`kv=44`, default FP16 GDN) | `4.787 GiB` | `+83.3 MiB` post-soak (`-289 MiB` Metal) | `20.41 ms/step` (`-12.5%`) | **Pass** (`< 5.75 GiB`) |

```sh
# Optional lossless expert packing on each 8 GB worker
mkdir -m 700 compact && ln -s ../weights/config.json ../weights/stage_manifest.json compact/
bin/qwen4-blood pack-affine24 weights/rank2_weights.safetensors compact/rank2_weights.safetensors

# Reproduce full 524k 8 GB soak and unit suites
bin/qwen4-blood soak-8gb --3air --rank 2 --stage-dir compact --shaders-dir shaders --ane off --preset 4x128k --prefill-chunk 256 --decode-steps 16
bin/qwen4-blood soak-8gb --3air --rank 3 --stage-dir compact --shaders-dir shaders --ane off --preset 8x64k --prefill-chunk 256 --decode-steps 16
BLOOD_NO_VERDICT_CACHE=1 blood test --release
```

**Open items:** full 40-layer four-Air quality run (once R1 returns), wired 2.5 GbE + USB4 benchmarks, and active-byte reduction toward the `15 / 9 / 9 ms` (`95%` probe BW) stretch target. See [docs/BLOOD_ARCHITECTURE.md](docs/BLOOD_ARCHITECTURE.md) and [docs/backlog/blood-decode-optimization.md](docs/backlog/blood-decode-optimization.md).

## Headline Measured Results (4 M1 MacBook Airs, 2.4 GHz `20 MHz` Wi-Fi)

| Benchmark (`concurrency=8`) | True Common-Window | Whole-Request Wall | Quality / Telemetry vs `K=0 bf16 B=1` Baseline (`PPL = 1.11655`) |
| --- | ---: | ---: | --- |
| **High-concurrency 5-slot + Full-248k ANE decode (`conc=20`, `5×B=4`, `10/12/9/9`)** | **100.07 tok/s** | **78.50 tok/s** | **Full `248,320` vocab (all languages)**, `84.2%` MTP accept, `4.02 / 4.14 GiB` peak RSS on 8 GB nodes; paired `6`-slot A/B: `+8.4%` (`conc=12`), `+7.8%` (`conc=18`), `+5.8%` (`conc=24`) live TPS gain from ANE decode |
| **Short-prompt default (`wht665`, `CONNS=4`, `VO`, `BUF=2048`, `9/14/9/8`)** | **66.16 tok/s** | **56.58 tok/s** | **PASS all 4 strict 1,024-tok limits**: `98.05%` top-1 (`1,004/1,024`), `+0.0093 PPL`, `0.03648` mean / `0.21626` p95 nats; `net = 87.0 ms`, `TTFT p50 = 2,982 ms` |
| **Matched `2,445`-tok sparse-QSA (`TILE_T=4` Split-K Gather-SDPA)** | **54.91 tok/s** | — | `0.98–1.36 ms/layer` kernel latency across `64k–132k` context |
| **Prior `1,024`-tok baseline (`wht5`, `10/14/8/8`, single-socket)** | **52.9 tok/s** | **50.4 tok/s** | `97.46%` greedy top-1 match, `+0.0105 PPL`, `0.0368 nats` |
| **Full `8 × 64k` (`518,248` active tokens, `1,024` decode)** | **42.83 tok/s** | 1.73 tok/s (`75.9 min` prefill) | Flat vs `16.8k` (`42.47 tok/s`); `+137 / +141 MiB` swap on the 8 GB Airs |
| **Full `4 × 127k + 1k` (`conc=4`, `512,060` active tokens)** | — (`26.38` sum dec) | `126.02 tok/s` agg prefill (`67.2 min`) | `4/4` complete, zero OOM/stalls (`peak RSS 3.60 / 3.80 GiB` on 8 GB nodes), `78.98%` MTP accept *(note: `sum_decode_tps`, mid-soak `iogpu.wired_limit_mb` change, no pre-soak swap delta)* |
| **Predicted 5 GHz (`80 MHz`) / 1 Gbit/s Ethernet ceiling** | **~85–95 tok/s** | — | Drops `pure_wire` from `~42–50 ms/round` on 2.4 GHz (`~30 Mbps`) to `~1 ms` |

## Architecture: Topology F (`10 / 12 / 9 / 9`, `9 / 14 / 9 / 8`, or `10 / 14 / 8 / 8`)

Equal layer splits (`10/10/10/10`) run out of memory on 8 GB Macs at `8 × 64k` / `4 × 128k`. Decoupling the language-model head and MTP onto Rank 0 while keeping both 8 GB nodes at **2 QSA layers each** balances stage latency and keeps peak VRAM inside the `6,144 MiB` (`RAM − 2,048 MiB`) wired cap. With the uniform wired cap and linear `step=2048` QSA indexer, the **`10 / 12 / 9 / 9`** split (`R0=30..39`, `R1=0..11`, `R2=12..20` Q4, `R3=21..29` K8/V4) drops Rank 1 to the minimum 12 layers while preserving 2 QSA layers per 8 GB node — balancing all four Airs to **`36.5 / 35.6 / 28.8 / 28.0 ms`** (`conc=8, K=1`) and **`39.2 / 39.4 / 31.3 / 32.1 ms`** (`conc=4`) while still fitting `4 × 128 Ki` (`5.38 / 5.63 GiB` vs `6.00 GiB` wired):

```text
  HTTP Client (/v1/chat/completions)
         │
         ▼
  ┌─────────────────────────────────────────┐
  │ Rank 0 (16 GB): Coordinator + Coda      │
  │ 9L/10L + lm_head + draft MTP            │◄───────────────────────────┐
  └───────────────────┬─────────────────────┘                            │
                      │ token IDs (int32)                                │ wht5 (R3→R0)
                      ▼                                                  │ (wht665: 71.2 KB/loop)
  ┌─────────────────────────────────────────┐    ┌───────────────────────┴──┐
  │ Rank 1 (16 GB): Prelude 0-13 + SSD PLE  │───►│ Rank 2 (8 GB): 2 QSA     │
  │ 14L + 11.9 GiB mmap PLE (kv8)           │wht6│ 8L/9L (kv4)              │
  └─────────────────────────────────────────┘    └────────────┬─────────────┘
                                                              │ wht6 (R2→R3)
                                                              ▼
                                                 ┌──────────────────────────┐
                                                 │ Rank 3 (8 GB): 2 QSA     │
                                                 │ 8L (kv8)                 │
                                                 └──────────────────────────┘
```

Key mechanisms (all Pure-Blood crates and Metal 3.2 kernels verified bit-exact):
- **Continuous micro-batched pipeline (`crates/runtime/coordinator.blood`, `crates/runtime/worker.blood`):** Packs concurrent requests into `B=2..4` micro-batches circulating across pipeline slots so all M1 GPUs stay busy in parallel, with zero-copy `WorkerIoRing` GPU egress across all worker ranks.
- **4-stream `H4` + asymmetric `wht644`/`wht665` wire codecs & SIMD sampler (`crates/wire/`, `crates/sampler/`):** Exploits inter-stream mHC correlation (`80.8%` energy in the `H4` mean component) via NEON self-inverse `H4` butterflies (`h4_6444`: `4,864 B/tok`, `3.37×` vs BF16, `-24%` vs `wht6`; `h4_8444`: `5,376 B/tok`, `+1.45 dB` over `wht5` at equal bytes), alongside `wht665`/`wht644` and raw `bf16` over Ethernet/USB4, native chat sampling (`DRY` + rep/pres/freq + `top_k`/`min_p`/`top_p` across 248k BF16 logits), hardened period-1/short-period/12-gram thinking-loop detection (`ThinkLoopGuard`), and an `O(1)` incremental UTF-8 stream decoder (`crates/tokenizer/`).
- **Parallel TCP striping & zero-copy transport (`crates/wire/transport.blood`, `crates/runtime/`):** Supports 1–4 striped `TCP_NODELAY` sockets (`WMM VO`, `2048 KB` buffers, `6,656 B` small-frame coalescing + `EINTR` retry) lane-hashed by `step_id % N` for decode and `req_id % N` for prefill FIFO, plus host-side Q8 embedding cache (`--cache-embed --compact-embed`).
- **Apple7 `simdgroup_half8x8` Metal 3.2 decode & prefill stack (`shaders/`):**
  - `shaders/qlinear.metal`: native Apple7 `simdgroup_half8x8` (`BM=64, BN=64, BK=32 SW=4` prefill with 3-op integer RNE BF16→FP16 and zero-spill overflow rescue; `BM=8/16, BN=32, BK=128` decode + `Q4` skinny `half8x8` giving `1.65×` faster `draft_lm_head`).
  - `shaders/hc_kernels.metal`: zero-barrier FP32 `hc_down_v5_rps2<8>` + `M=16` single-pass `hc_up_m16_q8` / `hc_up_v5_mma` (`8 KiB` SRAM = 4 TGs/core).
  - `shaders/zinc_moe.metal` & `shaders/oxil_moe_pack256.metal`: fused `simdgroup_half8x8` `qwen4_zinc_route_gu_mma` / `mma16`, guarded Metal 3.2 concurrent OXIL overlap (`T >= 4`), 128-bit `uint4` loads, and 0-ULP near-tie deterministic top-8 routing.
  - `shaders/gdn_kernels.metal`: native FP16 (`QWEN4_GDN_SSM_FP16=1`, `1 MiB/layer`) and Scaled-INT16 (`QWEN4_GDN_SSM_INT16=1`) SSM states (`~2×` faster GDN bandwidth) + fused speculative rollback-prologue (`0-ULP` FP32, `cos >= 0.999995` INT16/FP16).
  - `shaders/qsa_kernels.metal`: 2-level `Quest-RoPE` super-page indexer (`>= 16K` ctx, `3.05×–4.41×` faster at 128K, `0 B` allocated `< 16K`), `TILE_T=4` single-pass & `fast::exp2` Split-K Gather-SDPA, and `LastMlpMode` exact prefill skip on Rank-0 Layer 39.
- **Parallel cold PLE `pread` + Q4→BF16 dequant (`crates/ple/`):** 16-thread `pread` (`F_NOCACHE`) + non-FMA RNE Q4→BF16 dequantization with a 64-shard `ShardedLru` BF16 slab cache.
- **CPU prompt-lookup + batched `K=1..3` speculative drafter (`crates/sampler/`, `crates/runtime/coordinator.blood`):** `prompt_lookup_draft` scans recent 65,536 + header 8,192 tokens in microseconds on CPU, skipping the GPU MTP draft head on verbatim/code-editing turns while priming MTP KV state, and pairs with `AdaptiveKTracker` (`K in {1, 2, 3}`, `B*(K+1) <= 16`) for wired Ethernet/USB4 regimes.
- **Async LZ4 NVMe warm prefix-cache tier (`crates/prefix_disk/`):** Spills evicted RAM prefix snapshots (`.q4pfx`) asynchronously via LZ4 + CRC-32 + atomic files with ring-wide `FLAG_RESTORE_OK` fail-closed multi-hit reuse.
- **Direct Apple Neural Engine (ANE) prefill + `LUT4+scale` decode (`crates/ane/`, `crates/model/stage.blood`):** Direct `_ANEInMemoryModel` + `IOSurface` + Blood SIMD 8×8 tiled BF16↔FP16 transpose overlapping `ANE(GDN qkv 32 MiB) ‖ GPU(z+b+a)`, `ANE(QSA q_proj 32 MiB) ‖ GPU(k+v+idx)`, and `ANE(Fused SharedExpert 6 MiB) ‖ GPU(256-expert routed MoE)` during prefill (`L >= 256`), plus Rank-0 full-`248,320`-vocab `AneVocabLut4` (`seq=32`, in-MIL chunked argmax) cross-micro-batch decode overlap.
- **Zero-vendor-patch `O(1)` sparse gathered quantized KV (`shaders/qsa_attention.metal`, `crates/model/cache.blood`):** Exact top-`2,048` QSA block indexing with `TILE_T=4` single-pass (`L>=16`) and `fast::exp2` Split-K (`L<16`) Gather-SDPA and linear `step=2048` indexer growth.
- **Built-in CLI tooling (`crates/cli/`):** `qwen4-blood` bundles `coordinator`, `worker`, `shard`, `pack-affine24`, `vram-calc`, `watch`, `config`, `bench-stage`, `bench-ring`, `verify-golden`, `soak-8gb`, and `awdl-killer` in a single native Apple Silicon binary.
- **Built-in transport/sharding profiles (`configs/wifi.json`, `configs/ethernet.json`, `configs/usb4_2x2.json`, `configs/three_air_live.json`, `crates/config/`):** Loaded automatically via `--profile wifi|ethernet|usb4_2x2|three_air_live` (or `QWEN4_PROFILE` / `PROFILE` in `cluster.env`). Compare profiles anytime with `./scripts/cluster_ctl.sh config compare` and verify wired hops with `./scripts/fabric_check.sh`.
- **Ethernet + USB4 simplification playbook:** See [docs/ETHERNET_PLAYBOOK.md](docs/ETHERNET_PLAYBOOK.md) for `configs/ethernet.json` (`9/13/9/9` Pareto A split, raw `bf16` zero-loss wire, 1 TCP socket, 4 pipeline slots, `prefill_chunk=512`, `mtp_prime_tail_tokens=4096`) and wired 2.5 GbE + 2×2 USB4 topology notes.

![Layer placement and 8 GB survival](assets/02_layer_placement_and_resharding.png)

## Quick Start

Full step-by-step instructions (including SSH setup, Blood build, macOS AWDL tuning, sharding, and Ethernet/USB4 notes) are in [docs/INSTALL.md](docs/INSTALL.md).

```bash
# 1. Clone and configure your 4 Macs
git clone https://github.com/s-smits/qwen4-blood-ring.git && cd qwen4-blood-ring
cp cluster.env.example cluster.env
# Edit cluster.env with your 4 SSH aliases and LAN IPs

# 2. Sync code and build the native Pure-Blood bin/qwen4-blood binary on all 4 nodes
./scripts/cluster_ctl.sh build-all

# 3. On Rank 1 (the 16 GB node with >= 60 GB free disk), download & shard for your profile (wifi=10/12/9/9, ethernet=9/13/9/9)
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir ./hf-raw
./bin/qwen4-blood shard --src ./hf-raw --out ./shards --profile wifi
./scripts/distribute_shards.sh ./shards

# 4. (Recommended on Wi-Fi only; skipped automatically by --profile ethernet) Disable passive macOS AWDL channel-hopping
./scripts/cluster_ctl.sh disable-awdl

# 5. Start the 4-node ring with your chosen profile and verify health
./scripts/cluster_ctl.sh start --profile wifi       # or: --profile ethernet
./scripts/cluster_ctl.sh health

# 6. Optional: attach the live multi-stream TUI monitor
./bin/qwen4-blood watch --url http://<RANK0_IP>:8127
```

Query the OpenAI-compatible endpoint on Rank 0:

```bash
curl http://<RANK0_IP>:8127/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    "messages": [{"role": "user", "content": "Explain pipeline parallelism in 3 sentences."}],
    "max_tokens": 256
  }'
```

## Controlled Ablation Summary

![What worked vs what regressed](assets/04_what_worked_vs_what_failed.png)

Full benchmark tables, strict 4-metric quality/PPL Pareto analysis, `8 × 64k` telemetry, honest negative results, and reproduction commands are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## License & Upstream Credits

- Code in this repository is MIT-licensed ([LICENSE](LICENSE)).
- The Pure-Blood + Metal 3.2 + ANE runtime replaces all earlier Python/MLX/C/ObjC layers directly in [crates/](crates/) and [shaders/](shaders/).
- MoE Metal kernel architecture draws inspiration from [zolotukhin/zinc](https://github.com/zolotukhin/zinc) adapted to native affine 4-bit `group_size=64` and Apple7 `simdgroup_half8x8` tiles.
- Weights: [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp).
