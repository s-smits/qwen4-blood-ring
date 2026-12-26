# qwen4-mlx-ring

Distributed 4-node MLX pipeline-parallel inference server for **Qwen4-35B-A3B** (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) across heterogeneous Apple Silicon Macs (tested on two 16 GB + two 8 GB fanless M1 MacBook Airs, `~50 W` total wall draw).

Serves an OpenAI-compatible `/v1/chat/completions` API with streaming `<think>` and `<tool_call>` parsing, distributed prefix caching, `K=1` speculative MTP drafting, asymmetric `wht665` (`wht6 → wht6 → wht5`) activation wire compression over 4-socket striped TCP, custom Metal Zinc MoE and `TILE_T=4` Split-K sparse gathered KV kernels, a reusable VRAM/wired-memory calculator (`scripts/vram_calc.py`), and a zero-dependency live TUI monitor (`src/watch_cluster.py`). Supports **`8 × 64k` (`518k` active tokens)** and **`4 × 128k` (`512k+` active tokens)** within `48 GB` aggregate unified RAM.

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
python3 benchmarks/bench_qwen4.py --url http://127.0.0.1:18080 eight --ignore-eos --min-tps 60
python3 benchmarks/bench_qwen4.py --url http://127.0.0.1:18080 eight --min-tps 60
python3 benchmarks/bench_qwen4.py --url http://127.0.0.1:18080 eight --min-tps 60 --standard-prompts
```

### Stage timings, MLX comparison, and parity

All measurements ran on idle M1 MacBook Airs with real weights and `+0.0 MiB` added swap.

| Metric (M1 Air) | Baseline (`87a489d`) | Current Pure-Blood | Notes |
| --- | ---: | ---: | --- |
| Matched R0 `B1 L1` vs MLX 0.32.5 | `21.79 ms` (MLX) | **`19.25 ms`** (`18.72 ms` GPU) | `-11.7%` lower wall latency (`+13.2%` stage throughput), ANE off |
| R0 `B1 / B2 / B3 / B4` (`L=1`) | `22.78 / — / — / —` | **`19.25 / 23.89 / 28.18 / 33.96 ms`** | Exact solo-vs-batch greedy consistency (`B4`: `33.16 ms` GPU) |
| R0 `B4 L2` wall (`wall - gpu`) | `67.90 ms` (`6.97 ms`) | **`51.41 ms`** (`0.68 ms`) | `-24.3%` latency; `qmm_skinny8_q6` + GPU argmax (`155.6 tok/s/rank`) |
| R0 lossless MTP `B1 L1 / B4 L2` | — | **`7.50 / 13.44 ms`** | `7.20 / 12.85 ms` GPU (`297.7 tok/s/rank` at `B4 L2`) |
| R2 / R3 `B1 L1` (8 GB Airs) | `13.12 / 13.67 ms` | **`11.73 / 11.79 ms`** | Packed `affine24` saves `108 MiB`/worker (`0` BF16 diffs) |
| R2 / R3 `B4 L1` (8 GB Airs) | — | **`20.74 / 21.35 ms`** | `20.12 / 20.78 ms` GPU (`192.9 / 187.4 tok/s/rank`) |
| R2 / R3 `B4 L2` (8 GB Airs) | `42.80 / 43.68 ms` | **`35.47 / 35.02 ms`** | `34.85 / 34.20 ms` GPU (`225.5 / 228.4 tok/s/rank`) |
| R0 ANE+Metal prefill `L=256 / 512` | `547.8 / 849.9 ms` | **`488.9 / 783.6 ms`** | vs `560.9 / 949.2 ms` GPU-only (`-12.8% / -17.4%`, `523.7 / 653.4 tok/s/rank`, `80` ANE calls) |
| Useful decode matrix BW vs probe | — | **`83.3% / 82.9% / 78.0%`** | R0 `52.95/63.55`, R2 `50.52/60.94`, R3 `49.84/63.92 GB/s` |

**Exact MLX parity:** Across the real-weight R0 golden suites, the Metal kernels passed **39/39 + 3/3 + 3/3 + 3/3** (`standard` `min_cos = 0.999954`, `prompt` `cos = 1.000000`, `prompt64` `cos = 0.999999`, `continuation`: **200 of 200** advancing greedy next-token IDs across 64- and 256-token real prompts from [benchmarks/eight_prompts.txt](benchmarks/eight_prompts.txt) with **0 of 1,638,400** BF16 hidden mismatches), solo-vs-batch joined-pair parity, **172/172** uncached Blood release tests on both M1 and M3 Pro, and **10/10** Python unit tests.

### Full 524k 8 GB memory soak & optional lossless `affine24` packing

[scripts/pack_affine24.py](scripts/pack_affine24.py) packs Q4 expert `(scale, bias)` pairs from 4 bytes to 3 bytes per group of 64 losslessly (`0` bit diffs across all `11,976,704` checked BF16 values on R2/R3), saving `108 MiB` per 8 GB worker while leaving original MLX shards untouched. With packed shards and 25 MiB dynamic worker scratch, both 8 GB workers run the full 524,288-token soak well under the `5.75 GiB` Metal cap:

| Worker and layout | Peak Metal | Peak extra swap | Full-context decode | Result |
| --- | ---: | ---: | ---: | --- |
| R2, `4 × 131,072`, Q4 | `4.803 GiB` | `+0.0` to `+24.4 MiB` (idle) | `24.12 ms/step` | **Pass** (idle) |
| R3, `8 × 65,536`, K8/V4 | `5.111 GiB` | `+0.0 MiB` (`-162.8 MiB` post-soak) | `23.33 ms/step` | **Pass** |

```sh
# Optional lossless expert packing on each 8 GB worker
mkdir -m 700 compact && ln -s ../weights/config.json ../weights/stage_manifest.json compact/
python3 scripts/pack_affine24.py weights/rank2_weights.safetensors compact/rank2_weights.safetensors

# Reproduce full 524k 8 GB soak and unit suites
bin/qwen4-blood soak-8gb --3air --rank 2 --stage-dir compact --shaders-dir shaders --ane off --preset 4x128k --prefill-chunk 256 --decode-steps 16
bin/qwen4-blood soak-8gb --3air --rank 3 --stage-dir compact --shaders-dir shaders --ane off --preset 8x64k --prefill-chunk 256 --decode-steps 16
python3 -B -m unittest discover -s scripts -p 'test_pack_affine24.py'
python3 -B -m unittest discover -s benchmarks -p 'test_bench_qwen4.py'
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

Key mechanisms (all GPU and C micro-optimizations verified bit-exact):
- **4-slot micro-batched pipeline (`src/coordinator.py`):** Packs 8 concurrent requests into four `B=2` micro-batches circulating continuously so all four M1 GPUs stay busy in parallel.
- **Asymmetric `wht665` wire codec + ARM64 NEON/GCD sampler (`src/protocol.py`, `src/sampling.py`, `src/fast_wire.c`):** Applies `wht6 → wht6 → wht5` across the three activation hops (`71.2 KB/loop`), passing all 4 strict teacher-forced quality limits (`98.05%` top-1, `ΔPPL = +0.0093`). Native ARM64 NEON SIMD + GCD executes WHT-64 encode/decode in `~24–35 µs` (`p99 -38%` at 1,024-group GCD threshold), runs default chat sampling (`DRY` + rep/pres/freq + `top_k`/`min_p`/`top_p` across 248k BF16 logits) **`116×` faster** (`35.41 → 0.305 ms` end-to-end for `B=2, L=2`, `0.034 ms` in C), detects thinking loops in `2.84 µs`, and pairs with an `O(1)` incremental UTF-8 stream decoder (`src/coordinator.py`).
- **4-socket parallel TCP striping & zero-copy transport (`src/protocol.py`, `src/worker.py`, `src/coordinator.py`):** Strips traffic across `QWEN4_TCP_CONNS=4` sockets (`WMM VO`, `2048 KB` buffers) lane-hashed by `step_id % N` for decode and `req_id % N` for prefill FIFO, paired with zero-copy Unified Memory `h_out` handoff and zero-copy `bytearray` `recv_exact` (`+4.19 tok/s` combined over single-socket `61.97 → 66.16 tok/s`).
- **Custom Metal Zinc MoE, 4-way input fusion & deferred GDN rollback (`src/zinc_kernels.py`, `src/stage_model.py`):** Vectorized `ushort4` (bf16×4) Metal Zinc MoE router (`1.79×` faster: `0.473 → 0.264 ms/layer`, `max_diff = 0.0`), 4-way GDN input fusion (`in_proj_qkv+z+b+a`), 4-way QSA input fusion (`q+k+v+indexer.index_qk_proj`), zero-copy paired-slot GDN `ssm_state`/`conv_state` reuse, and **deferred speculative GDN rollback** using the packed Metal `gated_delta_update` kernel (`1.43×` faster at `B=2, S=2`, `-4.90 ms` across 30L; `1.82×` faster at `B=1, S=5`, `-5.54 ms` across 30L; `0.000000` bit-exact; eliminates `4–8 MiB/layer` of dead intermediate state writes every verify step).
- **C NEON + GCD cold PLE `pread` + Q4→BF16 dequant (`src/fast_wire.c`, `src/ple_store.py`):** Parallel GCD `pread` + non-FMA ARM64 NEON Q4→BF16 dequantization (`0`-ULP bit-exact vs NumPy) eliminates Python `ThreadPoolExecutor` / NumPy overhead on cold SSD PLE misses.
- **Native C CPU prompt-lookup hybrid drafter (`src/fast_wire.c`, `src/coordinator.py`):** `prompt_lookup_draft` scans the recent 65,536 tokens + first 8,192 header tokens in `72.9 µs` (`@ 80k`), skipping the GPU MTP draft head on verbatim code/RAG/editing turns while keeping MTP KV state aligned via `mtp_prime_cache` — **`1.86×` (`+86.5%`) faster single-user decode** on live code editing (`10.13 → 18.89 tok/s`, `avg_mtp_draft_ms: 34.66 → 4.14 ms`, `4.76 tok/round`, 100% bit-exact greedy parity).
- **Async CPU-compressed NVMe warm prefix-cache tier (`src/prefix_disk.py`, `src/fast_wire.c`, `src/worker.py`, `src/coordinator.py`):** Spills evicted RAM prefix snapshots (QSA quantized/BF16 KV + indexer + GDN/PLE `ArraysCache` + Rank-0 MTP) to local SSD on background CPU threads via Apple `-lcompression` SIMD LZ4 (`331 / 2,044 MB/s`) with CRC-32 + ring-wide `FLAG_RESTORE_OK` fail-closed multi-hit reuse — cutting multi-turn 2,906-token wall latency from **`22.9 s → 4.5–5.4 s` (`4.2–5.1×` faster)** across repeated hits (`31.5 ms` SSD reload, zero RAM held while evicted).
- **Direct Apple Neural Engine (ANE) prefill + 4-bit `LUT4+scale` decode offload (`src/ane_bridge.m`, `src/ane_offload.py`, `src/stage_model.py`, `src/coordinator.py`):**
  - **Prefill (all 4 nodes, `40/40` layers, `QWEN4_ANE=auto`, `min_tokens=256`):** Compiles SRAM-resident (`≤ 32 MiB`) `S=256` FP16 MIL graphs directly via `AppleNeuralEngine.framework` (`_ANEInMemoryModel` + `IOSurface` + ARM64 NEON 8×8 tiled BF16↔FP16 transpose) with zero extra GPU sync barriers: **`ANE(GDN in_proj_qkv 32 MiB) ‖ GPU(in_proj_z+b+a)`**, **`ANE(QSA q_proj 32 MiB) ‖ GPU(k+v+index_qk)`** (wired into both standard QSA and long-context/asymmetric `gathered_qkv`), and **`ANE(Fused SharedExpert 6 MiB) ‖ GPU(256-expert routed MoE)`** (`cos = 0.999789` single-layer, `0.9950–0.9952` across 12 layers). Keeping `L=128` on Metal GPU (`-22` to `-24 ms`) and `mx.eval(self.parameters())` before `compile_mlp` avoids lazy weight duplication (`+0.00 GB` active memory, `4.53 GiB` active / `4.66 GiB` peak on 8 GB nodes, `1.9–3.1 s` compile). Wins **`30/30`** paired interleaved A/B trials over both GPU and `V1` across macOS `15.7` / `26.7 (8 GB)` / `27.2`: R0 **`-57.2 ms` (`+10.9%`) @ `L=256`**, **`-122.1 ms` (`+14.6%`, `614 tok/s`) @ `L=512`**; R1 **`-69.2 ms` (`+11.2%`) @ `L=256`**, **`-144.7 ms` (`+13.6%`, `483 tok/s`) @ `L=512`**; 8 GB R3 **`-75.0 ms` (`+15.8%`) @ `L=256`**, **`-144.4 ms` (`+19.7%`, `697 tok/s`) @ `L=512`**.
  - **Decode (Rank 0 cross-micro-batch overlap, full `248,320` all-language vocab, `QWEN4_ANE_DECODE=auto`):** Uses hardware-native 4-bit `constexpr_lut_to_dense` (`uint4` + 16-centroid 1D k-means LUT + per-channel FP16 `row_scale`, single-dispatch `1×248k` on macOS 27 [`8.05 ms` standalone / `11.90 ms` under GPU load, `0.86 s` compile] or `1×16×16k` with zero-padded `y%02d` MIL output ordering + multi-core GCD parallel FP16 argmax on macOS 15/26 [`12.41 ms` ANE]), paired with an off-GIL async sender thread (`_ane_send_loop`) and a bit-exact last-position MTP batch slice (`-0.72` to `-4.83 ms` on `B=2..4`, `max_err = 0.000000`). Beats MLX 4-bit GPU `draft_lm_head` in live MTP acceptance (`84.6%–85.7%` vs `83.3%–84.3%`, 100% losslessly verified by 6-bit Metal `lm_head`), cuts full Rank-0 round time by **`-5.36 ms` (`+12.9%`, `5/5`) @ `B=2`**, **`-4.76 ms` (`+9.2%`, `5/5`) @ `B=3`**, and **`-4.44 ms` (`+7.5%`, `5/5`) @ `B=4`**, and lifts live 4-Air 2.4 GHz Wi-Fi cluster throughput by **`+5.8%` to `+8.4%`** across saturated 6-slot decode (`conc=12: 66.83 → 72.42`, `conc=18: 83.23 → 89.76`, `conc=24: 86.67 → 91.66 tok/s`, `1,103` live ANE calls), reaching **`100.07 tok/s`** (`78.50 tok/s` wall) at `conc=20` (`5×B=4`, `--pipeline-slots 5 --micro-batch-max 4`). `auto` engages automatically on macOS 27+, low-latency Ethernet (`net < 35 ms`), or saturated Rank-0 pipelines (`≥ 5` batches in flight or `r0_q ≥ 45 ms`), while staying on GPU at under-saturated 4-slot Wi-Fi (`conc=8`) to avoid RTT inflation.
- **Zero-vendor-patch `O(1)` sparse gathered quantized KV (`src/gathered_qkv.py`):** Exact top-`2,048` QSA block indexing with single-PK-load small-`L` scoring (`4.17×` faster at 127k, `0.00` bit-exact), tiled FP32 matmul prefill scoring (`12.6×` faster at 127k, `0.00` bit-exact), `TILE_T=4` single-pass (`L≥16`) and `fast::exp2` Split-K (`L<16`) Gather-SDPA (`127k` Q8 end-to-end: **`L=128: 118.5 → 36.2 ms` (`3.27×`)**, **`L=2: 2.64 → 1.53 ms` (`1.73×`)**, **`L=1: 1.50 → 0.96 ms` (`1.55×`)**; live `1 × 16k` prefill reaches **`205.2 tok/s`** on 2.4 GHz Wi-Fi).
- **Lossless 3-bit draft `lm_head` (`src/stage_model.py`):** Cuts Rank 0 MTP draft latency (`+4.6 tok/s`) while verifying every drafted token against the exact 6-bit `lm_head`.
- **Modular, hardened runtime (`-51.6%` LOC):** Cleanly split into `src/{coordinator,http_server,sampling,worker,stage_model,ple_store,gathered_qkv,protocol,zinc_kernels,watch_cluster}.py` + `src/fast_wire.c` (`~5,500` total lines) with inference-mode fused Metal GDN (`self.eval()`), per-layer prefill `mx.eval`, linear `step=2048` QSA indexer growth (eliminating the `131,073 → 262,144` power-of-2 cliff), uniform `RAM − 2,048 MiB` wired caps (`6,144 MiB` on 8 GB, `14,336 MiB` on 16 GB), exact dense→sparse crossing verification, ring-wide `FLAG_RESTORE_OK` prefix restore acknowledgement, session `MSG_RESET(0)` isolation, fail-closed wire bounds, and zero-sync PLE + KV-only MTP prefill priming (`187.1 tok/s` single-stream `8k` prefill over 2.4 GHz Wi-Fi).
- **Reusable VRAM & wired-cap calculator (`scripts/vram_calc.py`):** Stdlib-only CLI calibrated to exact safetensors bytes, GDN states, QSA quantized KV (`step=2048`), and QSA indexer buffers; supports arbitrary splits (`--split`), RAM/KV configs, `--compare`, and `--solve-max` (projects up to `4 × 186k` / `8 × 90k` under the `6.00 GiB` wired cap on `10/14/8/8`; calculator projection, not yet soak-measured past `4 × 127k` / `8 × 64k`).
- **Two built-in transport/sharding profiles (`configs/wifi.json`, `configs/ethernet.json`, `src/cluster_config.py`):** Single source of truth loaded automatically across `coordinator.py`, `worker.py`, `protocol.py`, `ane_offload.py`, `stage_model.py`, `http_server.py`, `shard_qwen4.py`, `scripts/vram_calc.py`, `watch_cluster.py`, and `scripts/cluster_ctl.sh` via `--profile wifi|ethernet` (or `QWEN4_PROFILE` / `PROFILE` in `cluster.env`). Compare both profiles anytime with `./scripts/cluster_ctl.sh config compare`.
- **Ethernet simplification playbook:** See [docs/ETHERNET_PLAYBOOK.md](docs/ETHERNET_PLAYBOOK.md) for everything that changes in `configs/ethernet.json` (`9/13/9/9` Pareto A split, raw `bf16` zero-loss wire, 1 TCP socket, 4 pipeline slots, `prefill_chunk=512`, `mtp_prime_tail_tokens=4096`, `~128.3+ tok/s` decode, `~446 tok/s` prefill) on wired 1 GbE / 2.5 GbE.
- **Live TUI monitor (`src/watch_cluster.py`):** Zero-dependency ANSI grid connected to `/tap` and `/health` with rolling 3-second per-stream TPS and prefill progress bars.

![Layer placement and 8 GB survival](assets/02_layer_placement_and_resharding.png)

## Quick Start

Full step-by-step instructions (including SSH setup, native `libfast_wire.dylib` compilation, macOS AWDL tuning, sharding, and Ethernet notes) are in [docs/INSTALL.md](docs/INSTALL.md).

```bash
# 1. Clone and configure your 4 Macs
git clone https://github.com/s-smits/qwen4-mlx-ring.git && cd qwen4-mlx-ring
cp cluster.env.example cluster.env
# Edit cluster.env with your 4 SSH aliases and LAN IPs

# 2. Sync code, install Python venv + pinned mlx-vlm/oMLX kernels, and build libfast_wire.dylib on all 4 nodes
./scripts/cluster_ctl.sh install-all

# 3. On Rank 1 (the 16 GB node with >= 50 GB free disk), download & shard for your profile (wifi=10/12/9/9, ethernet=9/13/9/9)
./.venv/bin/huggingface-cli download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir ./hf-raw
./.venv/bin/python src/shard_qwen4.py --src ./hf-raw --out ./shards --profile wifi --ple-interleaved
./scripts/distribute_shards.sh ./shards

# 4. (Recommended on Wi-Fi only; skipped automatically by --profile ethernet) Disable passive macOS AWDL channel-hopping
./scripts/cluster_ctl.sh disable-awdl

# 5. Start the 4-node ring with your chosen profile and verify health
./scripts/cluster_ctl.sh start --profile wifi       # or: --profile ethernet
./scripts/cluster_ctl.sh health

# 6. Optional: attach the live multi-stream TUI monitor
QWEN4_URL="http://<RANK0_IP>:8127" python3 src/watch_cluster.py --inline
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
- Runtime model kernels are fetched verbatim during `scripts/install_node.sh` from [Neywa-Labs/mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) (`v0.8.1`) and [jundot/omlx](https://github.com/jundot/omlx) (`qwen4_exp` compatibility layer).
- MoE Metal kernel architecture adapted from [zolotukhin/zinc](https://github.com/zolotukhin/zinc) to MLX's native affine 4-bit `group_size=64` layout.
- Weights: [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp).
