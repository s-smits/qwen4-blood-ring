# qwen4-blood-ring

Pure-Blood + Metal 3.1 + Apple Neural Engine (ANE) distributed pipeline-parallel inference server for **Qwen4-35B-A3B** (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) across heterogeneous Apple Silicon Macs (tested on two 16 GB + two 8 GB fanless M1 MacBook Airs, `~50 W` total wall draw).

Serves an OpenAI-compatible `/v1/chat/completions` API with streaming `<think>` and `<tool_call>` parsing, distributed prefix caching, `K=1..3` speculative MTP + CPU prompt-lookup drafting, asymmetric `wht644`/`wht665` activation wire compression over striped TCP (or raw BF16 over wired Ethernet/USB4), custom Apple7 `simdgroup_half8x8` Metal 3.1 kernels (QLinear, HyperConnections, Zinc MoE, OXIL MoE, and `TILE_T=4` Split-K sparse gathered KV), a built-in VRAM/wired-memory calculator (`qwen4-blood vram-calc`), and a live TUI monitor (`qwen4-blood watch`). Supports **`8 × 64k` (`518k` active tokens)** and **`4 × 128k` (`512k+` active tokens)** within `48 GB` aggregate unified RAM, with zero Python, MLX, C, or Objective-C files in the repository.

![Throughput progression and network ceiling](assets/01_throughput_and_network_ceiling.png)

## Pure Blood on three M1 MacBook Airs

The Blood v0.0.23 runtime in [crates/](crates/) drives Metal 3.1 (`shaders/`) and the ANE directly, with no Python, MLX, or C/ObjC in the serving path. The live Wi-Fi ring runs **28 of 40 layers** across three M1 MacBook Airs (`10/12/9/9` split with R1 offline): R0 (16 GB, Q8 KV) embeds tokens and runs layers 30–39 plus `lm_head` and MTP; R2 (8 GB, Q4 KV) runs layers 12–20; R3 (8 GB, K8/V4 KV) runs layers 21–29. Because R1 is absent, three-Air ring runs measure pipeline throughput and repeatability with real weights rather than full-model quality.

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

| Metric (M1 Air) | Baseline (`87a489d`) | Current Pure-Blood | Notes |
| --- | ---: | ---: | --- |
| Matched R0 `B1 L1` vs MLX 0.32.5 | `21.79 ms` (MLX) | **`19.25 ms`** (`18.72 ms` GPU) | `-11.7%` lower wall latency (`+13.2%` stage throughput), ANE off |
| R0 `B1 / B2 / B3 / B4` (`L=1`) | `22.78 / — / — / —` | **`19.25 / 23.89 / 28.18 / 33.59 ms`** | Exact solo-vs-batch greedy consistency (`B4`: `32.87 ms` GPU, `119.1 tok/s/rank`) |
| R0 `B4 L2` (`K=1`, ctx=256) wall (`wall - gpu`) | `67.90 ms` (`6.97 ms`) | **`43.57 ms`** (`0.82 ms`) | `-35.8%` vs baseline (`-15.3%` vs `0c15cc7`); Apple7 `half8x8` QLinear/HC/Zinc + 4-row OXIL (`183.6 tok/s/rank`) |
| R0 `B4 L3` (`K=2`, ctx=256) wall (`gpu`) | — | **`63.41 ms`** (`62.51 ms`) | `189.2 tok/s/rank`; `-6.77 ms` vs prior `70.18 ms` via `half8x8` router/SE + `rows<=16` HC + `skinny16` |
| R0 `B4 L4` (`K=3`, ctx=256) wall (`gpu`) | — | **`73.30 ms`** (`72.36 ms`) | `218.3 tok/s/rank`; `-6.59 ms` vs prior `79.89 ms` |
| R0 lossless MTP `B1 L1 / B4 L2` | — | **`7.50 / 13.44 ms`** | `7.20 / 12.85 ms` GPU (`297.7 tok/s/rank` at `B4 L2`) |
| R2 / R3 `B1 L1` (8 GB Airs) | `13.12 / 13.67 ms` | **`11.73 / 11.79 ms`** | Packed `affine24` saves `108 MiB`/worker (`0` BF16 diffs) |
| R2 / R3 `B4 L1` (8 GB Airs) | — | **`20.74 / 21.05 ms`** | R3 `20.47 ms` GPU (`190.0 tok/s/rank`, `+0.0 MiB` swap) |
| R2 / R3 `B4 L2` (8 GB Airs) | `42.80 / 43.68 ms` | **`35.47 / 30.23 ms`** | R3 `29.63 ms` GPU (`264.7 tok/s/rank`, `-13.7%` vs `0c15cc7`) |
| R3 `B4 L3 / L4` (8 GB Air) | — | **`43.68 / 51.99 ms`** | `42.89 / 51.29 ms` GPU (`274.7 / 307.7 tok/s/rank`, `4.12 GiB` Metal) |
| R0 ANE+Metal prefill `L=256 / 512` | `547.8 / 849.9 ms` | **`488.9 / 783.6 ms`** | vs `560.9 / 949.2 ms` GPU-only (`-12.8% / -17.4%`, `523.7 / 653.4 tok/s/rank`, `80` ANE calls) |
| Useful decode matrix BW vs probe | — | **`83.3% / 82.9% / 78.0%`** | R0 `52.95/63.55`, R2 `50.52/60.94`, R3 `49.84/63.92 GB/s` |

**Exact MLX parity:** Across the real-weight R0 golden suites, the Metal kernels passed **39/39** (`standard` `r0_l30/l31_prefill64 cos = 1.000000`, `r0_coda_prefill64 logits_cos = 0.999999 / h_cos = 1.000000`, `0/16,384` verify mismatches) plus **3/3 + 3/3 + 3/3** (`prompt`, `prompt64`, `continuation`: **200 of 200** advancing greedy next-token IDs across 64- and 256-token real prompts from [benchmarks/eight_prompts.txt](benchmarks/eight_prompts.txt) with **0 of 1,638,400** BF16 hidden mismatches), solo-vs-batch joined-pair parity, and **177/177** uncached Blood release tests on both M1 and M3 Pro.

### Full 524k 8 GB memory soak & optional lossless `affine24` packing

`qwen4-blood pack-affine24` ([crates/cli/pack_affine24.blood](crates/cli/pack_affine24.blood)) packs Q4 expert `(scale, bias)` pairs from 4 bytes to 3 bytes per group of 64 losslessly (`0` bit diffs across all `11,976,704` checked BF16 values on R2/R3), saving `108 MiB` per 8 GB worker while leaving original MLX shards untouched. With packed shards and 25 MiB dynamic worker scratch, both 8 GB workers run the full 524,288-token soak well under the `5.75 GiB` Metal cap:

| Worker and layout | Peak Metal | Peak extra swap | Full-context decode | Result |
| --- | ---: | ---: | ---: | --- |
| R2, `4 × 131,072`, Q4 | `4.803 GiB` | `+0.0` to `+24.4 MiB` (idle) | `24.12 ms/step` | **Pass** (idle) |
| R3, `8 × 65,536`, K8/V4 | `5.111 GiB` | `+0.0 MiB` (`-162.8 MiB` post-soak) | `23.33 ms/step` | **Pass** |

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

Key mechanisms (all Pure-Blood crates and Metal 3.1 kernels verified bit-exact):
- **Continuous micro-batched pipeline (`crates/runtime/coordinator.blood`, `crates/runtime/worker.blood`):** Packs concurrent requests into `B=2..4` micro-batches circulating across pipeline slots so all M1 GPUs stay busy in parallel, with zero-copy `WorkerIoRing` GPU egress across all worker ranks.
- **Asymmetric `wht644`/`wht665` wire codec + SIMD sampler (`crates/wire/`, `crates/sampler/`):** Applies `wht6 → wht6 → wht5` or `wht6 → wht4 → wht4` across Wi-Fi activation hops (or lossless raw `bf16` over Ethernet/USB4), paired with Blood SIMD WHT-64 encode/decode, native chat sampling (`DRY` + rep/pres/freq + `top_k`/`min_p`/`top_p` across 248k BF16 logits), 12-gram thinking-loop detection, and an `O(1)` incremental UTF-8 stream decoder (`crates/tokenizer/`).
- **Parallel TCP striping & zero-copy transport (`crates/wire/transport.blood`, `crates/runtime/`):** Supports 1–4 striped `TCP_NODELAY` sockets (`WMM VO`, `2048 KB` buffers) lane-hashed by `step_id % N` for decode and `req_id % N` for prefill FIFO, plus host-side Q8 embedding cache (`--cache-embed --compact-embed`).
- **Apple7 `simdgroup_half8x8` Metal 3.1 decode stack (`shaders/`):**
  - `shaders/qlinear.metal`: native Apple7 `simdgroup_half8x8` (`BM=8, BN=32, BK=128`, 128B cache-line aligned, exact FP32 dequant + zero-SRAM overflow fallback) and shared fused greedy head (`skinny8` for `B=4..8`, `skinny16` for `B=9..16`).
  - `shaders/hc_kernels.metal`: `simdgroup_half8x8` `hc_down_v5_mma` / `hc_up_v5_mma` (`8 KiB` SRAM = 4 TGs/core, extended to `rows = 5..16` via `tg_pos.z`).
  - `shaders/zinc_moe.metal` & `shaders/oxil_moe_pack256.metal`: fused `simdgroup_half8x8` `qwen4_zinc_route_gu_mma` (`T=5..16`, `5.625 KiB` SRAM = 5 TGs/core, `-47.5%` at `B=4 L=2` and `3.1×` faster at `B=4 L=3`), 4-row/SG `qwen4_oxil_gu_pack256_affine` with 4-way SWAR dequant (`-0.62 ms` at `B=4 L=2`, `-1.14 ms` at `B=4 L=3`, 0-ULP exact), 4-way GDN & QSA input fusion, and deferred speculative GDN rollback (`shaders/gdn.metal`).
- **Parallel cold PLE `pread` + Q4→BF16 dequant (`crates/ple/`):** 16-thread `pread` (`F_NOCACHE`) + non-FMA RNE Q4→BF16 dequantization with a 64-shard `ShardedLru` BF16 slab cache.
- **CPU prompt-lookup + batched `K=1..3` speculative drafter (`crates/sampler/`, `crates/runtime/coordinator.blood`):** `prompt_lookup_draft` scans recent 65,536 + header 8,192 tokens in microseconds on CPU, skipping the GPU MTP draft head on verbatim/code-editing turns while priming MTP KV state, and pairs with `AdaptiveKTracker` (`K in {1, 2, 3}`, `B*(K+1) <= 16`) for wired Ethernet/USB4 regimes.
- **Async LZ4 NVMe warm prefix-cache tier (`crates/prefix_disk/`):** Spills evicted RAM prefix snapshots (`.q4pfx`) asynchronously via LZ4 + CRC-32 + atomic files with ring-wide `FLAG_RESTORE_OK` fail-closed multi-hit reuse.
- **Direct Apple Neural Engine (ANE) prefill + `LUT4+scale` decode (`crates/ane/`, `crates/model/stage.blood`):** Direct `_ANEInMemoryModel` + `IOSurface` + Blood SIMD 8×8 tiled BF16↔FP16 transpose overlapping `ANE(GDN qkv 32 MiB) ‖ GPU(z+b+a)`, `ANE(QSA q_proj 32 MiB) ‖ GPU(k+v+idx)`, and `ANE(Fused SharedExpert 6 MiB) ‖ GPU(256-expert routed MoE)` during prefill (`L >= 256`), plus Rank-0 full-`248,320`-vocab `AneVocabLut4` (`seq=32`, in-MIL chunked argmax) cross-micro-batch decode overlap.
- **Zero-vendor-patch `O(1)` sparse gathered quantized KV (`shaders/qsa_attention.metal`, `crates/model/cache.blood`):** Exact top-`2,048` QSA block indexing with `TILE_T=4` single-pass (`L>=16`) and `fast::exp2` Split-K (`L<16`) Gather-SDPA and linear `step=2048` indexer growth.
- **Built-in CLI tooling (`crates/cli/`):** `qwen4-blood` bundles `coordinator`, `worker`, `shard`, `pack-affine24`, `vram-calc`, `watch`, `config`, `bench-stage`, `bench-ring`, `verify-golden`, `soak-8gb`, and `awdl-killer` in a single native Apple Silicon binary.
- **Built-in transport/sharding profiles (`configs/wifi.json`, `configs/ethernet.json`, `configs/three_air_live.json`, `crates/config/`):** Loaded automatically via `--profile wifi|ethernet` (or `QWEN4_PROFILE` / `PROFILE` in `cluster.env`). Compare profiles anytime with `./scripts/cluster_ctl.sh config compare`.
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
- The Pure-Blood + Metal 3.1 + ANE runtime replaces all earlier Python/MLX/C/ObjC layers directly in [crates/](crates/) and [shaders/](shaders/).
- MoE Metal kernel architecture draws inspiration from [zolotukhin/zinc](https://github.com/zolotukhin/zinc) adapted to native affine 4-bit `group_size=64` and Apple7 `simdgroup_half8x8` tiles.
- Weights: [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp).
