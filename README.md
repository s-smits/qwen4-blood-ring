# qwen4-blood-ring

Pure-Blood (`v0.0.25`) + native Metal 4.0 (macOS 26+) + optional Apple Neural Engine (ANE) distributed inference server for **Qwen4-35B-A3B** (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) across four wired Apple Silicon Macs (two 16 GB and two 8 GB fanless M1 MacBook Airs connected over 2.5 GbE and `2 x 2` 40 Gb/s USB4).

The serving runtime in [crates/](crates/) and [shaders/](shaders/) spans `~72.6k` lines of Blood and Metal Shading Language with no Python, MLX, C, or Objective-C in the serving path. Small Python helper scripts under [scripts/](scripts/) handle offline weight extraction, DFlash 2 quantization, and Blood `v0.0.25` linting.

## Topologies

One binary (`bin/qwen4-blood`) serves both pure 4-stage pipeline parallelism (`pp4`) and hybrid tensor/pipeline parallelism (`tp2_pp2`), selected by `parallelism.mode` in the JSON profile. On four fanless M1 MacBook Airs at concurrency 8, pure `PP=4` (`4/12/12/12`) is the primary production topology: it eliminates inter-stage AllReduce barriers and matches the `59.97 GB/s` M1 DRAM ceiling across the three 12-layer workers while keeping Rank 0's coda, target head, and speculative drafter hidden inside worker slack.

| Config | Mode | Layer split (`R0/R1/R2/R3`) | Drafter and concurrency | KV cache |
| --- | --- | --- | --- | --- |
| [configs/pp4_4_12_12_12_fullhead_c8_df2.json](configs/pp4_4_12_12_12_fullhead_c8_df2.json) | `pp4` | `4/12/12/12` | DFlash 2 + embedded `MTP_1207` rescore (`JointSeqTree`, `M=8`), `conc=8` | Uniform `q8` |
| [configs/pp4_4_12_12_12_fullhead_c8_mtp.json](configs/pp4_4_12_12_12_fullhead_c8_mtp.json) | `pp4` | `4/12/12/12` | Standalone zero-tap shortlisted `MTP_1207` (`K=3`, `JointSeqTree`), `conc=8` | Uniform `q8` |
| [configs/pp4_6_11_11_12_fullhead_c8_df2.json](configs/pp4_6_11_11_12_fullhead_c8_df2.json) | `pp4` | `6/11/11/12` | Asymmetric `U(M)`-balanced DFlash 2 (`conc=8`, frees `487 MiB` on 8 GB `R2`) | Uniform `q8` |
| [configs/pp4_6_11_11_12_fullhead_c8_mtp.json](configs/pp4_6_11_11_12_fullhead_c8_mtp.json) | `pp4` | `6/11/11/12` | Asymmetric `U(M)`-balanced standalone zero-tap `MTP_1207`, `conc=8` | Uniform `q8` |
| [configs/pp4_split_c16_mtp.json](configs/pp4_split_c16_mtp.json) | `pp4` | `6/14/10/10` | MTP (`4 x B=4, L=2, K=1`), `conc=16` | `q8/q8/tq4/tq4` |
| [configs/tp2_pp2_c8_df2.json](configs/tp2_pp2_c8_df2.json) | `tp2_pp2` | `23/17`, `[136,120]/[128,128]` experts | DFlash 2 + USB4 `TP=2` AllReduce, `conc=8` | Uniform `q8` |

Sixteen validated cluster profiles live under [configs/](configs/), including `7/11/11/11`, `6/14/10/10`, `usb4_2x2`, and pure 2.5 GbE `ethernet` templates.

```text
Primary PP=4 ring (4/12/12/12, full local Q6 lm_head on R0, Tier-1A pack-oxil)

R0 (16 GB, L36..39 + full 248k Q6 lm_head + DFlash 2 / embedded MTP_1207)
  | token IDs + compact tree topology (2.5 GbE)
  v
R1 (16 GB, L00..11 + embed + interleaved PLE)
  | raw bf16 activations (40 Gb/s USB4)
  v
R2 (8 GB, L12..23, Q8 KV + FP32 GDN SSM) -- 2.5 GbE --> R3 (8 GB, L24..35) -- USB4 --> R0
```

## Architecture

- **Native Metal 4.0 runtime (`crates/metal/`):** Uses `MTL4CommandQueue`, unified compute and copy encoders, coalesced `MTLResidencySet` batch commits, `StorageModePrivate` scratch arenas, and `MTLSharedEvent` synchronization instead of legacy Metal 3.2 command buffers.
- **Wired ring transport and scheduler (`crates/wire/`, `crates/runtime/`):**
  - Zero-copy 5-iov `writev` raw `bf16` hops over 2.5 GbE and USB4 with symmetric `vo` QoS and split header/body spin polling.
  - `FLAG_TREE_VERIFY` wire protocol with NaN-safe finite IEEE-754 tree metadata and zero-extra-byte `BatchItem.aux` commit-path encoding (`encode_commit_path_aux`), backed by depth-2 Bank-0/Bank-1 asynchronous worker overlap (`forward_worker_tree_submit`).
  - Dynamic decode-interleaved `M=8` chunked prefill (preventing newly admitted `--replenish` prefills from stalling active decode waves), starvation-free cohort-aware FIFO dispatch, and drain-phase straggler compression.
  - Opt-in zero-overhead `QWEN4_WAVE_TRACE=1` full-ring wave timing diagnostics.
- **Apple7 (`simdgroup_half8x8`) Metal 4 kernels (`shaders/`):**
  - `oxil_moe_pack256.metal` and `zinc_moe.metal`: Tier-1A contiguous `gu_packed`/`down_packed` OXIL MoE (`qwen4-blood pack-oxil`) with exact integer-Q4 MMA + FP32 group-scale accumulation (`56.6 GB/s`), Stage-2 `route_pack_256 || se_down` concurrency, and fused router + shared expert.
  - `qlinear.metal` and `hc_kernels.metal`: Exact centered-integer-Q8 MMA with FP32 group scales across `skinny8_q8` (`BK=256`, `59.4 GB/s` or `99.1%` of M1 hardware stream peak), `skinny16_q8`, `hc_down`, `hc_up` (`H=8`), and `zinc` shared expert, eliminating FP16 weight-dequant truncation (`max_abs_m1 = 0.000000`, `cos_m1 = 1.000000` on strict `< 2^-14` subnormal MMA tests) while preserving IEEE-754 `|x| > 65504` overflow rescue.
  - `gdn_kernels.metal`: FP32 GDN SSM states by default on `4/12/12/12` profiles (`gdn_ssm_fp16: false`) with dynamic `[[threadgroup(0)]]` shared memory (`3 -> 5` threadgroups/core on `TREE7`/`TREE8`) and zero-spill linear/tree specialization.
  - `qsa_kernels.metal`: Fused 5-op pre-attention (`q_norm` + `k_norm` + RoPE + Q8 KV write + indexer-K write), sparse prefix pooling and `Quest-RoPE` super-page indexing for tree and linear verification, and shared-prefix cascade QSA.
  - `embed_ple_mtp.metal` and `dflash2.metal`: 2-level per-row survival on Rank 0's 248,320-row Q6 target `lm_head` (`0/3,936` argmax diffs vs full Q6, `-2.56 ms` p95), `PACKED_V2` DFlash 2 mega-fusions (`48k + S_dyn(64)`), single-command-buffer interleaved `DF2 || MTP_Step0` with zero-logits `h16` union rescoring (`--mtp-rescore d1|d12r|d12|d123`, `alpha=0.55`), and standalone shortlisted GPU-chained `MTP_1207` (`32k + spec32 + dyn` with fused Top-8 Q6 rescore and window-gated CJK auto-widening).
- **Speculative decoding and serving (`crates/model/`, `crates/sampler/`, `crates/server/`):** OpenAI-compatible `/v1/chat/completions` with streaming `<think>` and `<tool_call>` parsing, `0-ULP` exact greedy General Tree + Ragged verification (`JointSeqTree` with cohort-aware `LagBias`), `SnapshotIndex` RAM prefix cache, and live `/tap` token streaming (`qwen4-blood watch`).
- **Single-binary CLI (`crates/cli/`):** Bundles `coordinator`, `worker`, `shard`, `pack-oxil`, `pack-affine24`, `pack-q6-dense`, `vram-calc`, `watch`, `config`, `bench-stage`, `bench-ring`, `verify-golden`, and `soak-8gb`.

## Verified Live 4-Air Measurements (`conc=8`, Pure `PP=4`)

All throughput numbers below were measured live across four fanless Apple M1 MacBook Airs (`4/12/12/12`, Tier-1A `pack-oxil`, uniform `Q8` KV, `FP32` GDN SSM, `--ane-decode off`, `0` errors, `<= +0.00 MiB` swap delta across all four hosts, 35 s thermal cooldowns between cases). Both metrics are reported together:

- **Closed `8 x 1,024` (`agg_tps`):** Eight simultaneous requests generating `1,024` tokens each (`8,192` total tokens), dividing by total wall clock from first request submission to last token of the slowest request (including prefill and finite-batch tail drain).
- **Continuous `--replenish 16` (`steady_tps`, `agg_tps`, `tail_s`):** Sixteen `512`-token requests (`8,192` total tokens) keeping concurrency pinned at `8` until the queue drains; `steady_tps` measures full-occupancy `conc=8` decode rate, and `tail_s` measures the final drain tail.

### Throughput by Drafter and Workload (`conc=8`)

| Workload and mode | Closed `8 x 1,024` `agg_tps` (`wall`) | `r0/r1/r2/r3` (`ms`) | `draft` (`ms`) | `acc` / `tpr` | `--replenish 16` `steady_tps` | `--replenish 16` `agg_tps` (`tail_s`) |
| --- | ---: | --- | ---: | --- | ---: | --- |
| **Diverse prose** (`eight_prompts.txt`), `DF2 + MTP d12` (`M=8`, `1f43cba`) | **`140.64`** (`58.25 s`) | `15.6 / 28.7 / 28.5 / 27.8` | `10.36` | `42.6% / 2.32` | `151.5` | **`138.1`** (`2.58 s`) |
| **Diverse prose** (`eight_prompts.txt`), `DF2 + MTP d12` (`M=8`, post-review `0737087`) | `138.51` (`59.15 s`) | `15.7 / 29.0 / 28.8 / 28.0` | `10.30` | `42.5% / 2.32` | **`152.7`** | `130.7` (`7.79 s`) |
| **Diverse prose** (`eight_prompts.txt`), `DF2` only (`M=7`, `--mtp-rescore off`) | `136.68` (`59.94 s`) | `15.2 / 27.3 / 27.1 / 26.5` | `6.15` | `42.5% / 2.11` | `148.3` | `136.3` (`3.95 s`) |
| **Diverse prose** (`eight_prompts.txt`), standalone zero-tap `MTP_1207 K=3` (`M=8`) | `132.89` (`61.64 s`) | `15.7 / 28.8 / 28.6 / 27.9` | `9.45` | `39.6% / 2.22` | `147.0` | `133.2` (`4.34 s`) |
| **Code and reasoning** (8 prompts), `DF2 + MTP d12` (`M=8`, `0737087`) | **`154.36`** (`53.07 s`) | `15.8 / 28.9 / 28.8 / 28.1` | `10.30` | `51.1% / 2.57` | `163.3` | `146.1` (`6.31 s`) |
| **Code and reasoning** (8 prompts), standalone zero-tap `MTP_1207 K=3` (`M=8`, `0737087`) | `146.40` (`55.96 s`) | `15.8 / 28.8 / 28.8 / 28.1` | `9.08` | `47.6% / 2.46` | **`164.3`** | **`149.1`** (`5.78 s`) |

Baseline progression on the same four M1 Airs (`eight_prompts.txt`, `8 x 1,024` closed `agg_tps`): `103.60 tok/s` (early GPU `4/12/12/12`) -> `116.23` (Metal 4 linear) -> `121.16` (Tier-1A OXIL + `r0-head`) -> `129.15` (live `JointSeqTree`) -> `133.64` (`PACKED_V2` DF2 + `eff_bs=4`) -> `140.64 tok/s` closed / `152.7 tok/s` `steady_tps` (centered-integer Q8 MMA + OXIL/GDN fusions + interleaved `DF2 + MTP d12` + chunked prefill).

### Accuracy, Parity, and Verification Gates

| Check | Result | Scope and notes |
| --- | --- | --- |
| Full parallel release unit suite | **`260/260` pass** (`0` failures, `0` flakes) | `BLOOD_NO_VERDICT_CACHE=1 BLOOD_CPU=apple-m1 blood test --release` |
| Strict `< 2^-14` subnormal MMA parity | **`27/27` pass** (`subnormal_drift_cases = 0`) | `qlinear_q8`, `hc_down_up_q8`, `zinc_route_gu_se_q8`, `oxil_routed_m5_q4` at `cos_m1 = 1.000000` |
| Golden numerical parity (`verify-golden --kv-bits 8`) | **`34/34` pass (`0-ULP`)** | `0/16,384` BF16 hidden mismatches across real 10L R0 weights; `16/16` configs valid |
| Full 40-layer end-to-end Top-1 parity (`M=8`, `B=2 L=4`) | **`1,294 / 1,312` (`98.63%`)** | Against frozen MLX BF16 reference (`mvcc 1,008/1,024`, `code 96/96`, `reasoning 95/96`, `tool_call 95/96`, `+0.621% ΔPPL`, **`0` `p > 0.75` flips**) |
| 2-level per-row Rank 0 `head_msb4` parity | **`0 / 3,936` Top-1 diffs** | Exact match across `M=6`, `M=7`, and `M=8` on all 1,312 tokens (`-2.46 ms` R0) |
| 8 GB Air long-context soak (`soak-8gb`, `8 x 64K`) | `5.244 GiB` peak Metal, `+0.0 MiB` load swap | `PP=4` R3 `tq4` (`524,288` active tokens) |

### Physical Roofline and Falsified Alternatives

On `eight_prompts.txt` (`M=8`), the three 12-layer workers read `573.3 MB` of fixed dense weights plus `1.720 MB` per unique routed expert (`U(8) = 36.83` on `R1`, `35.77` on `R2`, `32.75` on `R3`), yielding a pure `59.97 GB/s` M1 DRAM floor of `22.2 ms/wave` before compute, barriers, KV traffic, and fanless thermal scaling. Live steady decode (`152.7 tok/s` prose, `164.3 tok/s` code/reasoning) reaches `~94%` of the single-stage pipeline ceiling with `+0.75 ms` average dispatch gap over `max(stage_gpu)`.

Several alternatives were tested on live hardware and deliberately left out of the default path:

- **Selective and Full Expert Parallelism (EP):** Tested across 16 live 4-Air runs (`131,072` tokens); USB4 round-trip and host overhead (`1.75–1.84 ms`) exceeded remote expert execution (`0.44–0.68 ms`), giving at most `+2%` with flat per-round latency.
- **`TP=2 x PP=2` at `conc=8`:** Inter-layer USB4 AllReduce and command-buffer overhead capped steady throughput below pure `PP=4`.
- **Sub-4-bit MoE quantization, tail-expert pruning, and uniform `Q6` dense weights:** Degraded 40-layer perplexity or Top-1 consistency without beating lossless `pack-oxil` + centered-integer Q8 MMA. Opt-in `pack-q6-dense` remains available for 8 GB experimentation.

Earlier Wi-Fi, Metal 3.2, and ablation history is kept in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Quick Start

Detailed node setup (SSH, Blood toolchain, macOS wired-memory limits, USB4/Ethernet addressing, and sharding) is in [docs/INSTALL.md](docs/INSTALL.md) and [docs/ETHERNET_PLAYBOOK.md](docs/ETHERNET_PLAYBOOK.md).

```bash
# 1. Clone and configure the four nodes
git clone https://github.com/s-smits/qwen4-blood-ring.git && cd qwen4-blood-ring
cp cluster.env.example cluster.env
# Edit cluster.env with SSH aliases, 2.5 GbE IPs, and USB4 pair IPs

# 2. Sync sources and build bin/qwen4-blood on all four Macs
./scripts/cluster_ctl.sh build-all

# 3. Download, shard for PP=4 4/12/12/12, pack Tier-1A OXIL MoE weights, and distribute
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir ./hf-raw
./bin/qwen4-blood shard --src ./hf-raw --out ./shards --config configs/pp4_4_12_12_12_fullhead_c8_df2.json
for pair in stage-0:0 weights:1 stage-2:2 stage-3:3; do
  dir="${pair%%:*}"; r="${pair##*:}"
  ./bin/qwen4-blood pack-oxil "./shards/$dir/rank${r}_weights.safetensors" "./shards/$dir/rank${r}_oxil.safetensors"
  mv "./shards/$dir/rank${r}_oxil.safetensors" "./shards/$dir/rank${r}_weights.safetensors"
done
./scripts/distribute_shards.sh ./shards

# 4a. Start PP=4 4/12/12/12 with DFlash 2 + embedded MTP_1207 rescoring (recommended)
./scripts/cluster_ctl.sh start \
  --config configs/pp4_4_12_12_12_fullhead_c8_df2.json \
  --dflash-dir /path/to/dflash2-radixark-mixed \
  --tree-budget 8 --tree-lag-bias 1.5 --mtp-rescore d12

# 4b. Or start standalone zero-tap MTP_1207 JointTree (no DFlash 2 weights required)
./scripts/cluster_ctl.sh start \
  --config configs/pp4_4_12_12_12_fullhead_c8_mtp.json \
  --tree-budget 8 --tree-lag-bias 1.5

./scripts/cluster_ctl.sh health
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

Verification, live benchmarking, and monitoring:

```bash
BLOOD_NO_VERDICT_CACHE=1 BLOOD_CPU=apple-m1 blood test --release
./bin/qwen4-blood verify-golden --kv-bits 8 --stage-dir ./weights --shaders-dir shaders
./bin/qwen4-blood bench-ring --url http://<RANK0_IP>:8127 --prompts-file benchmarks/eight_prompts.txt --conc 8 --max-tokens 512 --ignore-eos --replenish 16
./bin/qwen4-blood watch --url http://<RANK0_IP>:8127
./bin/qwen4-blood vram-calc --config configs/pp4_4_12_12_12_fullhead_c8_df2.json
```

## Documentation and License

- [docs/INSTALL.md](docs/INSTALL.md): node preparation, Blood toolchain, and sharding walkthrough
- [docs/BLOOD_ARCHITECTURE.md](docs/BLOOD_ARCHITECTURE.md): crate layout and Metal/ANE kernel design
- [docs/ETHERNET_PLAYBOOK.md](docs/ETHERNET_PLAYBOOK.md): 2.5 GbE and `2 x 2` USB4 wiring and tuning notes
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): historical benchmark tables and ablation notes
- Code in this repository is MIT-licensed ([LICENSE](LICENSE)). MoE Metal kernels adapt ideas from [zolotukhin/zinc](https://github.com/zolotukhin/zinc) to affine 4-bit `group_size=64` and Apple7 `simdgroup_half8x8` tiles. Weights: [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp).
