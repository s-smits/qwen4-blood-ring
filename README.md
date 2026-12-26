# qwen4-mlx-ring

Distributed 4-node MLX pipeline-parallel inference server for **Qwen4-35B-A3B** (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) across heterogeneous Apple Silicon Macs (tested on two 16 GB + two 8 GB fanless M1 MacBook Airs, `~50 W` total wall draw).

Serves an OpenAI-compatible `/v1/chat/completions` API with streaming `<think>` and `<tool_call>` parsing, distributed prefix caching, `K=1` speculative MTP drafting, asymmetric `wht665` (`wht6 → wht6 → wht5`) activation wire compression over 4-socket striped TCP, custom Metal Zinc MoE and `TILE_T=4` Split-K sparse gathered KV kernels, a reusable VRAM/wired-memory calculator (`scripts/vram_calc.py`), and a zero-dependency live TUI monitor (`src/watch_cluster.py`). Supports **`8 × 64k` (`518k` active tokens)** and **`4 × 128k` (`512k+` active tokens)** within `48 GB` aggregate unified RAM.

![Throughput progression and network ceiling](assets/01_throughput_and_network_ceiling.png)

## Pure Blood on three M1 MacBook Airs

The Blood v0.0.23 runtime in [crates/](crates/) uses Metal 3.1 and the ANE directly. The live Wi-Fi ring runs **28 of 40 layers**. R0 embeds tokens and runs layers 30–39 plus the language head. R2 runs layers 12–20 and R3 runs layers 21–29. R1 was offline, so these runs measure the pipeline with real weights and cannot establish full-model response quality. The four-Mac MLX results below use a different model path.

### Eight concurrent requests over Wi-Fi

The target is **60 aggregate tokens/s across eight simultaneous requests**. The HTTP client starts one thread per request and times the entire wave, including prefill and the last stream to finish. A fixed-length wave requires eight explicit usage counts of 64 tokens, 512 in total, within 8.533 seconds.

We tested `4db55ec` with natural stopping and a 64-token cap. One external HTTP client sent both prompt sets through the same SSH tunnel to R0. R0 used one outgoing TCP connection and each worker used two. Session 1 ran the standard prompts first. After restarting the ring, we ran the [40 varied prompts](benchmarks/eight_prompts.txt) first. Each session timed ten waves per set.

| Prompts | Session 1 tok/s | Session 2 tok/s | Waves ≥60 | Tokens | Wall seconds | Pooled tok/s | Identical repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 61.08 | 60.88 | 17/20 | 9,120 | 149.5650 | **60.98** | 144/144 |
| Varied | 65.65 | 64.15 | 16/20 | 9,944 | 153.2454 | **64.89** | 80/80 |

Pooled throughput divides total generated tokens by total wall time. Each repeat is compared with the first answer to that prompt within its session. These checks measure repeatability on the 28-layer ring.

#### One connection per hop

With natural stopping, the varied prompts averaged **62.47 tok/s** across 30 waves of eight in two sessions. The standard prompts averaged **58.07 tok/s** across 20 waves. At a fixed length of 64 tokens per request, both sets cleared the target on average.

For one decode token per request, the Metal kernels keep the same sum order as requests enter or leave a batch. All 40 varied replies matched on the return pass with greedy decoding and natural stopping. The previous build repeated 12 of 40 replies.

Both builds used packed experts on the two 8 GB workers and ordinary R0 weights. The table below compares the first session on each build. The standard client ran on R0. The varied client ran on another Mac over an SSH tunnel. It sent five groups of eight prompts in order with natural stopping, ran both directions at fixed length and then repeated the natural run in reverse order. The embedding cache stayed enabled.

| Prompts | Stopping rule | Waves at ≥60 tok/s | Generated tokens | Total wall seconds | Pooled tok/s | Previous `eff5281` tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Standard | Fixed length | 4/5 | 2,560 | 41.6724 | **61.43** | 65.21 |
| Varied | Fixed length | 10/10 | 5,120 | 78.7155 | **65.04** | 65.41 |
| Standard | Natural | 2/10 | 4,560 | 79.1309 | **57.63** | 63.16 |
| Varied | Natural | 7/10 | 4,972 | 80.8642 | **61.49** | 56.75 |

The natural token counts changed. On the varied prompts, `eff5281` generated 4,706 tokens in 82.92 seconds. The revised build generated 266 more tokens and finished 2.06 seconds sooner. On the standard prompts it generated 490 fewer tokens and finished 0.83 seconds sooner. Each build ran in a separate session. The fixed-length runs give a closer comparison of throughput for the same amount of work.

A second run using the published client in the same session generated 4,972 tokens in 77.2427 seconds with natural stopping. It reached 64.37 tok/s, with eight waves at or above 60. The published client recorded 40/40 identical replies at both fixed length and natural stopping.

After a restart, ten varied waves generated 4,972 tokens in 80.6677 seconds (61.64 tok/s). Ten standard waves generated 4,560 in 77.9240 seconds (58.52 tok/s). The two sessions together gave the following results with natural stopping.

| Prompts | Waves at ≥60 tok/s | Generated tokens | Total wall seconds | Pooled tok/s |
| --- | ---: | ---: | ---: | ---: |
| Standard | 5/20 | 9,120 | 157.0549 | **58.07** |
| Varied | 22/30 | 14,916 | 238.7746 | **62.47** |

To check which replies changed, we replayed the 40 varied prompts and eight standard prompts one at a time on `eff5281` in a fresh session. We compared completion counts and 64-bit prefixes of SHA-256 hashes of the concatenated streamed text against the revised eight-request runs. All 80 varied responses across the two passes and all eight standard responses matched their solo references, including the two shorter standard replies. The same 88 comparisons passed after the restart. These comparisons cover the three-rank ring with greedy sampling.

#### Worker connections

We also varied the outgoing connections on both workers with the same build. Each row represents a fresh Wi-Fi session with natural stopping, ten waves per prompt set. The first hop kept one connection for the embedding cache. In each session, 80 varied responses and a separate wave of eight standard responses matched their solo references.

| TCP connections per hop, starting at R0 | Standard tok/s | Waves ≥60 | Varied tok/s | Waves ≥60 |
| --- | ---: | ---: | ---: | ---: |
| 1 / 1 / 1 (restart above) | 58.52 | 3/10 | 61.64 | 7/10 |
| 1 / 2 / 2 | 59.21 | 4/10 | 63.57 | 8/10 |
| 1 / 4 / 4 | 57.56 | 0/10 | 63.41 | 7/10 |

The standard prompts generated 4,560 tokens and the varied prompts generated 4,972 at each setting. A single session per setting cannot separate the effect of connection count from Wi-Fi variability.

The standard benchmark repeats eight numbered prompts. Each run used five pipeline slots, greedy decoding and no drafting. Each session began with a warm-up, an interrupted request and a recovery check. On the revised build, six streams returned 64 tokens and two stopped at 25 and 47. On `eff5281`, seven streams returned 64 tokens and one returned 57.

<details>
<summary>Earlier scheduler, network and kernel trials</summary>

| Build and setting | Waves | Tokens per wave | Median tok/s | Pooled tok/s |
| --- | ---: | ---: | ---: | ---: |
| `911fb6e`, fixed length | 10 | 512 | 59.66 | 58.41 |
| Uncached control, fixed length | 3 | 512 | 59.10 | 58.20 |
| Uncached control, natural stopping | 3 | 505 | 58.23 | 59.12 |
| Cached embeddings through `708942e`, fixed length | 10 | 512 | 61.80 | 60.96 |
| Cached embeddings through `708942e`, natural stopping | 10 | 505 | 59.73 | 59.14 |
| Joined pairs, `97bf182`, fixed length | 5 | 512 | 65.58 | 65.86 |
| Joined pairs, `97bf182`, natural stopping | 10 | 505 | 62.11 | 62.50 |
| Fused MoE, `311ab3e`, fixed length | 5 | 512 | 65.71 | 66.34 |
| Fused MoE, `311ab3e`, natural stopping | 10 | 505 | 62.47 | 61.75 |
| Fused MoE + Q6 scan, fixed length | 5 | 512 | **65.86** | **64.19** |
| Fused MoE + Q6 scan, natural stopping | 10 | 505 | **63.70** | **63.44** |

R0 now checks whether a second pair has already returned when it takes a pair from the queue. If both pairs use greedy, single-token decoding without MTP, it runs the final layers and vocabulary projection for four rows together. The workers still run two rows at a time. R0 never waits for a second pair. It keeps both sets of timings and uses the solo reduction order for every request. The `/health` field `joined_coda_calls` counts combined GPU passes.

With the Q6 scan, **all ten natural waves** reached 60 tok/s, generating 5,050 tokens in 79.6074 seconds. The ten rates were 60.14, 63.35, 62.68, 63.60, 64.48, 64.10, 64.67, 64.58, 63.21 and 63.79 tok/s. Four of five fixed waves reached 60. Their rates were 65.87, 64.16, 59.27, 65.86 and 66.37 tok/s, or 2,560 tokens in 39.8795 seconds. The two preceding builds cleared 60 on nine natural waves and all five fixed waves. Most decode passes process pairs or joined pairs, so a change in the one-row head alone cannot explain the differences between sessions.

A second client on another Mac sent 40 different English prompts (35–44 input tokens each) through an SSH tunnel to R0. It timed each group of eight from client thread creation to the last completed stream, with natural stopping and a 64-token cap. The fused build ran the five groups in order and again in reverse order in the same session.

| Build | Generated tokens | Pooled tok/s | Mean R0 queue time |
| --- | ---: | ---: | ---: |
| `708942e`, first run | 2,341 | 58.38 | 22.24 ms |
| `708942e`, repeat | 2,341 | 56.59 | 20.14 ms |
| Joined pairs, `97bf182` | 2,308 | 58.77 | 15.13 ms |
| Fused MoE, forward order | 2,341 | 59.995 | 15.42 ms |
| Fused MoE, reverse order | 2,341 | 60.127 | 15.20 ms |
| Fused MoE, both passes | 4,682 | 60.061 | 15.31 ms |
| Fused MoE + Q6 scan, forward order | 2,341 | 60.541 | 15.21 ms |
| Fused MoE + Q6 scan, reverse order | 2,341 | 56.351 | 14.59 ms |
| Fused MoE + Q6 scan, both passes | 4,682 | 58.371 | 14.90 ms |
| Same build, fresh session with published client | 4,599 | 61.031 | — |
| Same build, both sessions | 9,281 | **59.660** | — |

The fused build at `311ab3e` generated 4,682 tokens in 77.9542 seconds, with five of ten groups at 60 tok/s or higher. With the scan, the same number of tokens took 80.2109 seconds, with three of ten groups reaching 60. The slowest group took 9.835 seconds compared with 7.683 in forward order. Its mean reported `avg_wire_ms` rose from 21.74 to 47.90 ms, while R0 GPU time rose from 25.25 to 25.38 ms. The wire estimate includes all time outside the GPUs and measured queues. Greedy continuations can vary with scheduling even on the same binary.

The published client repeated the test in a fresh session after warm-up and a cancellation check. Six of ten groups reached 60 tok/s, with a median of 60.63 and 4,599 tokens in 75.3551 seconds. The client records completion counts and elapsed time. Across both sessions the 160 varied requests averaged **59.66 tok/s**.

</details>

#### Repeating the eight-request test

To run both prompt sets from the same HTTP client, set the coordinator to greedy decoding with no drafting. Each command times ten waves of eight and checks every usage count and final `[DONE]` event.

```sh
python3 benchmarks/bench_qwen4.py --url http://127.0.0.1:18080 eight --ignore-eos --min-tps 60
python3 benchmarks/bench_qwen4.py --url http://127.0.0.1:18080 eight --min-tps 60
python3 benchmarks/bench_qwen4.py --url http://127.0.0.1:18080 eight --min-tps 60 --standard-prompts
```

The first command requires 64 tokens per stream, or 5,120 tokens in at most 85.333 seconds. The other two allow natural stopping. The default uses [40 varied prompts](benchmarks/eight_prompts.txt) in five groups, then repeats the groups in reverse order. `--standard-prompts` repeats the eight numbered prompts from `bench-ring` ten times.

The client reports how many waves reached the target and exits with an error if pooled throughput falls below 60 tok/s. `identical_replies` compares every repeat with the first answer to that prompt, including the completion count and both streamed text channels. There are 40 comparisons for varied prompts and 72 for standard prompts. Event boundaries can differ. Empty replies do not count as matches.

Separate sweeps used natural stopping and one wave at each concurrency. These waves are excluded from the ten-wave results above.

| Concurrent requests | 1 | 4 | 8 | 12 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| First cached trial, tok/s | 7.25 | 38.34 | 57.18 | 68.34 | 75.95 |
| Cached after restart, tok/s | 7.19 | 35.83 | 62.08 | 68.54 | 73.49 |
| Joined pairs, first run, tok/s | 8.35 | 37.73 | 62.29 | 70.10 | 75.30 |
| Joined pairs, repeat, tok/s | 8.76 | 36.64 | 67.97 | 72.73 | 76.69 |
| Joined pairs, `97bf182`, tok/s | 8.19 | 39.15 | 67.59 | 67.20 | 75.21 |
| Fused MoE, `311ab3e`, tok/s | 8.45 | 39.17 | 64.38 | 69.80 | 75.53 |
| Fused MoE + Q6 scan, tok/s | 8.71 | 39.64 | 69.62 | 71.67 | **76.68** |
| Packed workers, tok/s | 8.24 | 37.27 | 62.22 | 69.43 | **76.93** |
| Revised Q8 and Q6 projections, tok/s | 8.23 | 38.18 | 66.32 | 73.13 | **78.97** |
| Shared Q6 kernel, tok/s | 8.39 | 37.07 | 69.06 | 59.22 | **81.98** |
| Consistent decode, tok/s | 7.50 | 30.80 | 58.88 | 66.55 | **72.98** |
| Consistent decode after restart, tok/s | 6.17 | 39.11 | 63.68 | 68.78 | **79.67** |

The last sweep also tested 20 requests. They generated 1,135 tokens in 16.726 seconds (67.86 tok/s). Each entry in the sweep represents one wave.

The historical 34.6 tok/s at eight requests had AWDL enabled. An earlier 62.5 tok/s result came from 16 requests. The `97bf182` build independently measured 62.50 tok/s across ten waves of eight. Changes in scheduling, sampling, network settings and active layers prevent a direct comparison with full-model MLX.

Use [the three-node profile](configs/three_air_live.json) with current workers on both hops. Set `--wire-mode wht665 --tcp-qos vo` on all ranks and suppress AWDL during the run. Use `--tcp-conns 1` on R0 and `--tcp-conns 2` on R2 and R3 for the comparison with one external client. For the one-connection baseline, set `--tcp-conns 1` on both workers as well. R0 used `--ane auto --ane-decode on --cache-embed --compact-embed --pipeline-slots 5 --micro-batch-max 4 --max-concurrency 20 --max-ring-inflight 20 --default-draft-k 0 --batch-draft-k 0`. R2 restores the four identical embedding streams after WHT6 decoding. This saves 75% of the first hop's activation bytes. Older workers require the standard payload.

With `--cache-embed`, R0 and R2 track the last 512 newly sent rows by connection-local ID. This requires a single socket and a matching R2. R2 holds up to 2 MiB of decoded BF16 rows. A two-token frame with both rows present takes 119 bytes instead of 3,295. Session resets and reconnects clear the table. The `/health` fields `embed_hits` and `embed_misses` count rows on the current connection.

For this first hop, the coordinator reads Q8 embedding rows from shared memory on the CPU and rounds them to BF16. This removes a separate Metal submission and wait before each frame. On the fixture with 32 real tokens, all 65,536 values matched the GPU lookup. Prelude, MTP and greedy sampling still run on the accelerators. Short requests start with a 256-token KV allocation and grow in 2,048-token steps after that.

```sh
bin/qwen4-blood bench-ring --url http://127.0.0.1:18080 --conc 8 --max-tokens 64 --ignore-eos
bin/qwen4-blood bench-ring --url http://127.0.0.1:18080 --conc 8 --max-tokens 64
```

`--require-full` checks the reported completion counts without changing EOS behaviour. `--ignore-eos` implies that check and continues greedy sampling past EOS. The default server still stops at EOS. A live client disconnect after 24 streaming events released the request and its KV allocation. The next stream completed. A separate test cancelled one of eight streams after its twelfth text delta. The seven remaining streams finished. The health endpoint reported zero active requests and zero KV tokens afterwards.

### Stage timings and memory

Medians in milliseconds on the same M1 Airs with real weights, synthetic activations, six warm-ups and 25 timed steps. The baseline is the Blood runtime at `87a489d` and the comparison build is `911fb6e`. The two pinned cases roll the cache back to 256 tokens after each step. `--single --live-decode` advances the context. The new greedy path returns token IDs from the GPU. The baseline copied the logits to the host.

| Rank | Pinned B1 L1 wall, before → after | Pinned B4 L2 wall, before → after | B4 L2 GPU, before → after | Advancing B1 L1 wall |
| --- | ---: | ---: | ---: | ---: |
| R0, 16 GB | 22.782 → 20.340 | 67.899 → 51.811 | 60.934 → 50.238 | 20.219 |
| R2, 8 GB | 13.123 → 11.707 | 42.796 → 35.357 | 41.118 → 34.408 | 11.635 |
| R3, 8 GB | 13.666 → 11.699 | 43.681 → 35.511 | 41.511 → 34.571 | 11.534 |

R0's B4 L2 wall time above GPU time fell from 6.965 to 1.573 ms. No rank added swap during the paired stage runs. `--profile-ops` uses separate command buffers for diagnostic timings. Their sum includes extra submission overhead.

#### Matched single-row decode

With nine warm-ups and 91 advancing steps per run, the median of three R0 wall medians fell from 20.287 ms at `311ab3e` to **19.156 ms** at `a9f081a`. R2 changed from 11.506 to 11.501 ms and R3 from 11.953 to 11.917 ms. The order was A, B, B, A, A, B. The scan is enabled on R0 alone. No run added swap. A separate R0 B4 L2 run measured 51.599 ms wall and 50.111 ms GPU.

For a second comparison, A was MLX 0.32.5 with compiled MLPs and Zinc, and B was Blood. We used the same ordering and step counts. Both ran layers 30–39 with Q8 KV, ANE off, the same 256-token BF16 prefill, a repeated synthetic input row, greedy sampling and a host copy of the raw hidden state. MLX took 21.788 ms and Blood took 19.329 ms per step. Blood showed 11.3% lower wall latency and 12.7% higher stage throughput. The outputs differed as shown below.

Repeating the matched test with consistent decode gave **19.592 ms for Blood and 21.728 ms for MLX**, or 10.9% higher stage throughput. The same 76 of 100 next-token IDs matched. All three long diagnostic runs reproduced the saved Blood IDs and BF16 hidden states byte for byte. The differences from MLX remain.

#### Long R0 parity diagnostics

Three additional tests compared 100 advancing steps each, including warm-ups. The first test fed MLX the exact `bench-stage` inputs generated with seeds 77001 and 88256. The other tests drew their inputs from the first 356 tokens of the [English prompt file](benchmarks/eight_prompts.txt), with each token embedding copied into four hidden streams. After prefill, both runtimes received the same next 100 input rows. The model's predictions were recorded separately. All three diagnostics bypass the earlier layers.

| R0 inputs | Prefill | Matching IDs against MLX | Median hidden cosine | Minimum hidden cosine |
| --- | ---: | ---: | ---: | ---: |
| Repeated synthetic row | 256 | 76/100 | 0.986370 | 0.968073 |
| Changing prompt embeddings | 64 | 41/100 | 0.947473 | 0.765650 |
| Changing prompt embeddings | 256 | 57/100 | 0.970012 | 0.894059 |

**These diagnostics miss the 0.99 target.** Every one of the 300 token IDs and all 2,457,600 BF16 hidden values matched Blood `97bf182` byte for byte. The short real-prompt checks below cover separate inputs.

An experimental attention kernel normalised up to 512 scores before rounding the probabilities to BF16. It raised the synthetic median to 0.997597. Three individual steps lost more than 0.01% of their previous cosine, with a worst loss of 0.254%. The 256-token prompt diagnostic also lost two matching IDs. The release keeps the previous attention kernel.

#### Fused routing and shared expert

For one to four decode rows, the shared expert's gate and up projections run in the same dispatch as the router. Its down projection runs alongside top-eight selection. This removes two Metal launches per layer, or 20 on R0 and 18 on each worker. In the isolated R0 B1 trace, the four operations took 1.338 ms summed over ten layers at `97bf182`. The two fused operations took 1.091 ms. Both timings include per-command overhead.

The fused build measured 51.891 ms wall and 50.428 ms GPU for R0 B4 L2, a 1.463 ms gap. R2 and R3 measured 35.684 and 35.844 ms wall. All three added zero swap. The single-token results are in the bandwidth table below.

For 33–127 prefill tokens, the grouped down projection reuses each expert's weights across every token assigned to it. `bench-stage --single --seq-len 40 --profile-ops --ane off` records a separate per-kernel trace after the timed prefill. The grouped gate/up and down projections took 58.06 and 26.82 ms in the R0 trace.

| Rank | 40 tokens, wall ms | 64 tokens, wall ms |
| --- | ---: | ---: |
| R0 | 160.191 → 156.856 | 223.429 → 219.150 |
| R2 | 143.275 → 139.622 | 198.618 → 194.114 |
| R3 | 140.184 → 136.588 | 198.414 → 193.026 |

These are separate runs with two warm-ups and five timed steps on `97bf182`, then two warm-ups and seven timed steps on the fused build. None added swap.

#### Single-row greedy vocabulary scan

On the 16 GB coordinator, a second copy of the Q6 head keeps 5, 5, 4 and 4 bits per quartet. It costs 272.81 MiB. The GPU scans this copy to estimate each score and its upper bound, then scores 1,024 promising rows in the original Q6 format. Any row whose bound could equal or beat the best of these is scored at full Q6 precision. Equal BF16 scores go to the lowest token ID. All rows can survive the filter. Two or more rows, full-logit requests, drafts and 8 GB hosts keep their previous paths.

In an M1 comparison against the full Q6 projection, all 384 winning IDs and scores matched, including 19 ties. No upper bound fell below its corresponding BF16 logit in 95,354,880 comparisons. The suite used six saved hidden vectors and 378 synthetic inputs. Separate tests cover tiny activations that flush to zero during prescaling and large activations that overflow the unscaled dot product. The release keeps the original projection available if it cannot prepare the scan buffer.

Earlier changes specialised the four-row Q6 head and four-row Q8 projections. With eight warm-ups and 61 advancing steps per run, the median of three R0 B4 L1 wall medians fell from 37.185 to 34.052 ms. A separate router change took B2 L1 from 24.713 to 24.512 ms.

#### R0 prefill with Metal and ANE

Metal now converts BF16 activations to the ANE's FP16 channel layout before each graph and unpacks its output on the next command buffer. The GPU projects Z, B and A or K, V and index values while the ANE handles the larger QKV or Q projection. At the MoE stage, the GPU evaluates routed experts while the ANE evaluates the shared expert.

| Tokens | Wall before → after | GPU before → after | Wall minus GPU before → after |
| ---: | ---: | ---: | ---: |
| 256 | 547.804 → 472.062 ms | 460.966 → 455.544 ms | 86.838 → 16.518 ms |
| 512 | 849.926 → 777.001 ms | 738.363 → 739.167 ms | 111.563 → 37.834 ms |

These are medians with `--ane auto`, two warm-ups and five timed steps. Hidden states and last-row logits matched the prior CPU conversion byte for byte at 256, 264 and 512 tokens, including the partially filled second block at 264. This comparison checks the change in layout against the previous ANE path. The MLX comparisons use the GPU path.

On `a9f081a` the same test measured 482.231 ms wall and 454.917 ms GPU at 256 tokens, then 775.428 ms wall and 738.644 ms GPU at 512 tokens. Neither run added swap.

The overlap counter adds the positive part of GPU execution time plus time inside ANE evaluation calls minus elapsed wall time for each pair. The 512-token run recorded at least 379.18 ms of overlap across seven passes including warm-ups. This is a lower bound on concurrent calls. It excludes IOSurface copies from ANE evaluation time.

The throughput trials used K=0. In a separate live K=1 wave, eight clients generated 512 tokens at 52.02 tok/s. The ANE completed 25 vocabulary jobs with zero failures. R0 started 34 coda passes while a job was pending. A long HTTP request then recorded 20 prefill calls with at least 33.38 ms of overlap. The `/health` fields `ane_prefill_calls` and `ane_prefill_overlap_ms` are cumulative. The wired Ethernet/USB4 configuration still needs measurements.

The packed-worker session also recovered from an interrupted stream. When one of eight clients disconnected, the other seven finished and all KV allocations were released. A separate K=1 wave completed 27 ANE vocabulary jobs without failures, with 33 coda passes started during a pending job. Its eight requests generated 469 tokens at 50.03 tok/s. The long request recorded 20 prefill calls with at least 33.07 ms of GPU and ANE overlap.

The session with the revised projections also passed cancellation and recovery. The K=1 wave completed 22 ANE vocabulary jobs without failures, with 27 coda passes started during a pending job. Its eight requests generated 504 tokens at 54.89 tok/s. The long request recorded 20 prefill calls with at least 31.98 ms of overlap.

With the shared Q6 kernel, a separate K=1 wave generated 497 tokens at 52.55 tok/s. All 25 ANE vocabulary jobs completed and 31 coda passes started during a pending job. The long request recorded 20 prefill calls with at least 34.17 ms of overlap. The eight-request throughput measurements use K=0.

With consistent decode, the separate K=1 wave generated 491 tokens at 52.51 tok/s. All 21 ANE vocabulary jobs completed, with 25 coda passes started during a pending job. The long request recorded 20 prefill calls with at least 36.02 ms of overlap.

After the restart, seven streams finished when the eighth client disconnected. The coordinator reported zero active requests and zero KV tokens afterwards. The long prompt again used 20 ANE prefill calls, with at least 35.01 ms of overlap.

The ANE vocabulary scan now shares its one- to four-row code between slices and IOSurface pointers. For wider batches it can load eight aligned FP16 values at once. In an isolated R0 test over 248,320 rows at stride 32 (three warm-ups and 20 alternating samples per implementation), the eight-lane pointer scan fell from 1.028 to 0.264 ms. The two-lane scan measured 0.317 and 0.315 ms. These timings exclude ANE inference and networking.

#### Decode bandwidth

Run `bench-stage --single --live-decode --profile-ops --ane off --warmup 6 --iters 41` with the rank and stage paths. A Metal probe reads 128 MiB of the mapped expert bank, three warm-ups and 21 timed reads. The table counts one copy of each active matrix, including affine scales and biases and eight experts per layer, divided by median GPU time over 41 decode steps after six warm-ups. It excludes activations, KV, recurrent state and draft work. The ratio measures useful matrix throughput relative to the read probe. Hardware counters would be needed to establish total DRAM utilisation.

| Rank | Active matrix bytes | Read probe | Decode matrices | Share of probe | B1 L1 wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| R0, full head | 1,033,606,400 | 63.55 GB/s | 52.95 GB/s | 83.32% | 20.317 ms |
| R0, scan | ≥938,251,520 | 62.22 GB/s | ≥49.94 GB/s | ≥80.26% | 19.562 ms |
| R2 | 558,152,832 | 60.94 GB/s | 50.52 GB/s | 82.90% | 11.698 ms |
| R3 | 558,152,832 | 63.92 GB/s | 49.84 GB/s | 77.98% | 11.898 ms |

The scan row is a lower bound. It counts the packed copy and all affine parameters once and excludes Q6 candidate rereads. R0 used 6.422 GiB of Metal memory and added zero swap. At these read rates, streaming the counted bytes once takes 15.1 ms on R0 with the scan, 9.2 ms on R2 and 8.7 ms on R3. The 95% bandwidth and 15/9/9 ms latency targets remain open.

#### Optional lossless expert packing on 8 GB workers

The [offline converter](scripts/pack_affine24.py) needs Python and NumPy. It writes a new shard for the Blood runtime and leaves the MLX shard intact. On the worker, create a separate stage directory with links to that worker's existing manifest and model config. For example, from a checkout with the original R2 shard under `weights/` run

```sh
mkdir -m 700 compact
ln -s ../weights/config.json ../weights/stage_manifest.json compact/
python3 scripts/pack_affine24.py weights/rank2_weights.safetensors compact/rank2_weights.safetensors
```

Use the corresponding rank number on R3. Point the worker's `--stage-dir` at `compact` and use the shaders from the same build. The converter needs room for a second shard on a filesystem that supports hard links. It refuses to overwrite an existing destination.

The Q4 codes stay unchanged. For each group of 64 weights the converter packs the two BF16 parameters into three bytes. It checks every reconstructed bit. If any value falls outside the supported ranges it retains both original tensors for the whole projection. The new `.affine24` tensor has type `U8` and shape `[experts, rows, groups, 3]`. Its payload holds all 16-bit words first, followed by all low bias bytes. Metal reads the two planes in place. The stage compiler removes the format check when every layer, including any MTP layer, uses the same layout.

Both workers packed 27 of 27 projections, saving 108 MiB of weight payload per worker. We compared each nine-layer worker's final hidden states against `3bb609d` on identical synthetic BF16 inputs at lengths 1, 2, 4, 8, 16, 20, 32, 33, 40, 64, 127, 128 and 256. All 11,976,704 BF16 values across the two workers matched bit for bit.

A separate R0 conversion packed 30 projections, saving 120 MiB. The draft layer retained its ordinary BF16 parameters. The original and mixed R0 shards both passed 44 checks and produced identical values for all 29 cosine measurements. Live timings use the ordinary R0 shard.

For the consolidated router, we ran the previous build (A) and new build (B) in A, B, B, A order with nine warm-ups and 91 advancing steps per run. Each entry is the median of two run medians in milliseconds, with one token per request. No run added swap.

| Rank | B1 A → B | B2 A → B | B4 A → B |
| --- | ---: | ---: | ---: |
| R0, ordinary weights | 19.404 → 19.362 | 24.456 → 24.515 | 33.919 → 33.980 |
| R2, packed on B | 11.846 → 11.829 | 15.200 → 15.243 | 21.747 → 21.842 |
| R3, packed on B | 11.960 → 12.045 | 15.401 → 15.297 | 22.367 → 22.344 |

The main benefit was lower memory use. Separate B1 profiles reached 80.75%, 79.83% and 76.62% of the read probe on R0, R2 and R3 respectively. B4 L2 wall and GPU times were 51.454 and 50.009 ms on R0, 36.114 and 35.191 ms on R2, and 37.128 and 35.873 ms on R3. With automatic ANE prefill, R0 took 484.786 ms for 256 input tokens and 777.533 ms for 512. The 512-token run recorded at least 381.29 ms of overlap across seven passes.

#### Two- and three-row projections

The Q8 kernels use a fixed loop count for pairs with 2,048 inputs and handle complete triples without checking the fourth row. Three-row and four-row Q6 vocabulary projections share the same loop over output columns. Other shapes retain their bounds checks. We kept the five-slot scheduler. The alternative with three slots reached only 55.24 tok/s for varied prompts with natural stopping in an earlier trial.

The following wall times compare `a8fa223` with `f7a69d3` on the same weights and advancing caches. We ran new, previous, previous, new for each batch size, with eight warm-ups and 67 measured steps per run. Each entry is the median of the two run medians in milliseconds.

| Rank | B1 | B2 | B3 | B4 |
| --- | ---: | ---: | ---: | ---: |
| R0 | 19.477 → 19.278 | 24.335 → 24.296 | **32.352 → 28.696** | 33.907 → 33.971 |
| R2 | 11.982 → 11.942 | 15.140 → 15.120 | **19.799 → 18.649** | 22.011 → 22.343 |
| R3 | 12.004 → 12.139 | 15.454 → 15.249 | **19.916 → 18.692** | 22.267 → 22.468 |

The largest gain was 11.3% lower latency on R0 for three requests. Four-row latency rose slightly on all ranks. Eight simultaneous requests normally use pairs and joined pairs, so this three-row gain does not imply a comparable change in Wi-Fi throughput.

No paired run added swap. The separate single-row profiles reached at least 79.81% of the read probe on R0, 80.66% on R2 and 78.55% on R3. At B4 L2 the wall and GPU medians were 51.828 and 50.409 ms on R0, 36.462 and 34.936 ms on R2, and 36.731 and 35.438 ms on R3.

The greedy Q6 kernel now scores two vocabulary entries together and reuses the loaded activations. It shares the dot products with the ordinary projection and the exact scoring step of the vocabulary scan. For an odd final column, the kernel repeats the last valid address and ignores the duplicate score. A new test checks that two inputs with opposite signs choose the first and last vocabulary entries respectively.

On R0 the two-row median fell **3.1%**, from 24.382 to 23.621 ms. GPU time fell from 23.46 to 22.73 ms. We ran the shared kernel, `a8fa223`, `a8fa223`, then the shared kernel with nine warm-ups and 91 advancing steps per run. At one, three and four rows the wall medians changed from 19.59 to 19.51 ms, 28.53 to 28.43 ms and 33.95 to 34.07 ms respectively. None of the runs added swap.

For a separate exact comparison, we gave the three ranks the same synthetic inputs with real weights before and after each of the two changes. Batches of one through four sequences started with prefixes of 37, 96, 256 and 43 tokens, using the first lengths for smaller batches. We checked 16 greedy steps and all logits of step 17. In each comparison all 4,177,920 BF16 hidden values, 160 greedy choices and 2,483,200 BF16 logits matched bit for bit.

#### Matching solo and batched decode

A 32-step replay used a fixed input sequence after a 37-token prefill. We ran that sequence alone, in either position in a pair, with a different first request, and as the second of four requests. On `eff5281` the R0 pair changed 14 of 32 greedy choices relative to the solo run. Replacing the first request while keeping the pair size fixed left the second request's hidden values unchanged in this replay.

For one decode token per request, groups of two to four now share Q8 weight loads while summing eight values per lane in the same order as the solo kernel. Hyper-connections use the same normalisation and projection order. Zinc still pairs shared experts for computation, then restores the second request's original top-eight order for summation. The ordering fits in the unused 24 bits of the existing pair mask.

All four replay layouts matched solo decode exactly across R0, R2 and R3, covering 3,145,728 BF16 hidden values and 128 R0 greedy choices. An earlier trial used the new order for multi-token verification too. It reduced two-token draft cosine from 0.997318 to 0.997203, exceeding the permitted 0.01% relative loss. The release preserves the existing verification and prefill paths.

Wall medians in milliseconds compare `eff5281` with the revised kernels on advancing caches. We ran the revised kernels, the previous kernels twice, then the revised kernels again, with eight warm-ups and 67 measured steps per run. Each entry is the median of two run medians.

| Rank | One request | Two requests | Four requests |
| --- | ---: | ---: | ---: |
| R0 | 19.548 → 19.066 | 23.649 → 23.879 | 33.828 → 34.939 |
| R2 | 12.004 → 12.076 | 14.912 → 15.102 | 22.260 → 23.087 |
| R3 | 12.106 → 12.183 | 15.395 → 15.501 | 22.468 → 23.343 |

Pairs and groups of four cost more per step. The first R0 paired run added 0.1 MiB of system swap. No other run added swap.

A separate R0 profile reached at least 50.16 GB/s of useful matrix throughput, or 79.13% of a 63.40 GB/s stream read. B4 L2 took 51.623 ms wall and 50.174 ms GPU. With automatic ANE prefill, 256 tokens took 484.975 ms wall and 457.532 ms GPU. At 512 tokens the figures were 774.588 and 738.259 ms, with at least 373.80 ms of overlap across seven passes.

#### Long-context memory

Both 8 GB workers completed 524,288 prefill tokens and 16 decode steps per slot with other jobs running. All four R2 cache slots ended at 131,088 tokens and all eight R3 slots at 65,552. Each QSA offset was checked. The hardware limits were 5.75 GiB for memory and 100 MiB for peak system swap above the pre-load reading.

| Worker and cache | Peak Metal | Scratch used / reserved | Peak extra swap | Final swap change | Full-context decode | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| R2, 4 × 131,072, Q4 | 4.908 GiB | 23.82 / 25 MiB | 105.2 MiB | +12.4 MiB | 27.49 ms | **Fail** |
| R3, 8 × 65,536, K8/V4 | 5.217 GiB | 19.82 / 25 MiB | 172.5 MiB | +39.4 MiB | 24.32 ms | **Fail** |
| R2, packed trial | 4.803 GiB | 23.82 / 25 MiB | 4.1 MiB | +4.1 MiB | 24.88 ms | **Pass** |
| R3, packed trial | 5.112 GiB | 19.82 / 25 MiB | 113.6 MiB | +49.6 MiB | 24.36 ms | **Fail** |
| R2, packed `f7a69d3` | 4.803 GiB | 23.82 / 25 MiB | 0.0 MiB | −40.0 MiB | 24.79 ms | **Pass** |
| R3, packed `f7a69d3` | 5.112 GiB | 19.82 / 25 MiB | 16.5 MiB | +16.5 MiB | 24.38 ms | **Pass** |
| R2, packed `4db55ec` | 4.803 GiB | 23.82 / 25 MiB | 24.4 MiB | +0.4 MiB | 25.96 ms | **Pass** |
| R3, packed `4db55ec` | 5.112 GiB | 19.82 / 25 MiB | 77.3 MiB | +69.3 MiB | 25.32 ms | **Pass** |

**Both workers passed on `4db55ec` with other jobs running.** The latest run began at 750.8 MiB of system swap on R2 and 643.4 MiB on R3. R3 reached its peak additional swap in slot eight. R2 finished within 0.4 MiB of its initial reading. The gate uses the highest observed increase during the run, including other processes.

All three packed trials used the same worker shards, cache formats, context lengths, 256-token prefill chunks and 16 decode steps per slot. The first preceded the host router consolidation. The `f7a69d3` run started at 843.3 MiB of system swap on R2 and 621.4 MiB on R3. The variation in system swap cannot be attributed to the runtime alone.

Run each command on its corresponding 8 GB worker after converting that worker's shard.

```sh
bin/qwen4-blood soak-8gb --3air --rank 2 --stage-dir compact --shaders-dir shaders --ane off --preset 4x128k --prefill-chunk 256 --decode-steps 16
bin/qwen4-blood soak-8gb --3air --rank 3 --stage-dir compact --shaders-dir shaders --ane off --preset 8x64k --prefill-chunk 256 --decode-steps 16
```

Both workers on `a9f081a` passed the Metal memory limit and failed the peak swap limit. R2 crossed the limit near the end of the last slot and R3 crossed it while filling slot eight. Host swap includes all other processes. On `311ab3e`, R2 passed with 16.2 MiB peak extra swap and R3 failed with 114.3 MiB. An earlier run with the same arena size peaked at 0.0 MiB on R2 and 59.6 MiB on R3.

The QSA index now grows to match an existing long KV reservation. Standard workers start with a 25 MiB scratch arena and grow to 64 MiB for larger prefills. A separate GPU test exercises the smaller arena through a 256-token prefill with 133,120 past tokens. When a sequence switches from speculative verification to ordinary decode, GDN releases its verification buffers after outstanding replay work completes.

### Verification

The release suite passed **189/189** tests on both M1 and M3 Pro, including a Q6 scan regression test and a scalar comparison of both ANE scan paths for 8,748 input shapes. That comparison also passed with AddressSanitizer. The synthetic stage fixture uses a sparse file for the zero-filled expert banks. Relative to `97bf182`, the Blood, Metal and header files under `crates/` and `shaders/` shrank by 158 lines including tests. The three-, four- and five-node profiles now share one hop builder. The three-node profile still skips R1's port, and only the designated Ethernet links can use USB4.

Five CLI commands share one parser for common options. The coordinator checks the order of returned request and step IDs before joining pairs or updating caches. A regression test covers reversed, stale, missing and duplicate entries and checks that both affected requests receive errors. Relative to `eff5281`, the Blood and Metal changes removed 46 lines outside test blocks and added 63 lines of tests.

Zinc and OXIL now share router bindings, scratch allocation and flags. The two kernels use independent test paths for 1, 2, 4, 8, 16 and 32 tokens. Previously the automatic dispatch could call OXIL on both sides from eight tokens onward. Paired Zinc and OXIL use the same routing arithmetic. Direct prefill has a separate fixture for its BF16 rounding. The routing and packing change in `f7a69d3` removed 40 lines from the runtime and shaders including tests. Together the two projection changes removed seven lines of Metal and added 33 lines of tests. The optional converter and its six tests add 285 Python lines outside the serving path.

```sh
python3 -B -m unittest discover -s scripts -p 'test_pack_affine24.py'
python3 -B -m unittest discover -s benchmarks -p 'test_bench_qwen4.py'
```

The MoE test now compares the fused Q8 path with the separate BF16 router path for one through four rows. Another test switches a buffer slot to inline bytes and back, dispatches a second kernel and checks all 1,024 results. On an M3 Pro, seven intermediate buffers matched `97bf182` in 3,072 synthetic decode cases. The grouped down projection matched all 373,555,200 BF16 results for 33–127 tokens with three different distributions of tokens across experts.

The R0 real-weight suite passed **38/38**, including a byte-for-byte comparison of the wire embedding with Metal. The batch check compares a group of four against four singles, two pairs and a triple followed by a single. Across those three comparisons all 1,671,168 BF16 hidden values, 192 next-token IDs and 2,979,840 logits at step 17 matched exactly. Both embedded-prompt suites passed **3/3** with the correct predicted tokens. All 29 cosine scores matched `eff5281`, `97bf182` and `708942e` exactly. The lowest was 0.996592, for the two-token verification hidden state. These checks cover R0. The complete model and rank latency targets of 15/9/9 ms remain open.

| R0 cosine against MLX | `e5d6f1f` | Revised Metal arithmetic |
| --- | ---: | ---: |
| Synthetic one-token coda | 0.942961 | 0.99999998 |
| Synthetic one-token draft | 0.707903 | 0.9999999996 |
| Synthetic 64-token coda | 0.896931 | 0.999985 |
| Synthetic 64-token draft | 0.674333 | 0.999950 |
| Next coda step after 64 tokens | 0.868176 | 0.999983 |
| Embedded one-token prompt, token 5205 | 0.991289 | 0.999985 |
| Embedded 64-token prompt, token 346 | 0.871070 | 0.999999 |

Across 29 paired scores, 27 increased and one was unchanged. The isolated 64-token MTP head fell from 0.99995487 to 0.99995356, a relative decrease of 0.00013%. The verifier checks the predicted token on every single-row coda fixture, including cases with nearly tied logits.

The kernels retain BF16 rounding in GDN and shared-expert activations, apply the reference split-K summation order for Q8 prefill, and group routes by expert above 32 tokens. The MoE test compares every output word with the reference for that path. On its uniform input, the decode router normalises in FP32 while prefill uses a BF16 sum, producing 2.640625 and 2.625 respectively.

[Generate prompt references with MLX](benchmarks/gen_real_prompt_golden.py) outside the serving process. Run `verify-golden --verbose` on each reference set and pass the previous log for the same set to `--cos-baseline`. The numerical floor is 99.9% of each original threshold. Each paired cosine must also retain at least 99.99% of its previous value. Exact token checks, finite-value checks and memory limits remain independent.

See [the architecture and build guide](docs/BLOOD_ARCHITECTURE.md) and [the optimisation backlog](docs/backlog/blood-decode-optimization.md).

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
