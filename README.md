# qwen4-blood-ring

Pure-Blood (v0.0.25) + native Metal 4.0 (macOS 26+) + Apple Neural Engine (ANE) distributed inference server for **Qwen4-35B-A3B** (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) across four wired Apple Silicon Macs (two 16 GB and two 8 GB fanless M1 MacBook Airs over 2.5 GbE and `2 x 2` 40 Gb/s USB4).

The serving runtime in [crates/](crates/) and [shaders/](shaders/) totals `~57.4k` lines of Blood and Metal Shading Language with no Python, MLX, C, or Objective-C in the serving path. Three small Python scripts under [scripts/](scripts/) handle offline weight extraction, DFlash 2 quantization, and Blood v0.0.25 linting.

## Topologies

One binary (`bin/qwen4-blood`) supports two wired topologies selected by `parallelism.mode` in the JSON profile:

| Config | Mode | Layer split | Drafter & target concurrency | KV cache |
| --- | --- | --- | --- | --- |
| [configs/pp4_split_c8_df2.json](configs/pp4_split_c8_df2.json) | `pp4` | `6/14/10/10` (`R0/R1/R2/R3`) | DFlash 2 (`4 x B=2, L=4, K=3`), `conc=8` | Uniform `q8` |
| [configs/pp4_split_c16_mtp.json](configs/pp4_split_c16_mtp.json) | `pp4` | `6/14/10/10` (`R0/R1/R2/R3`) | MTP (`4 x B=4, L=2, K=1`), `conc=16` | `q8/q8/tq4/tq4` |
| [configs/tp2_pp2_c8_df2.json](configs/tp2_pp2_c8_df2.json) | `tp2_pp2` | `23/17`, `[136,120]/[128,128]` experts | DFlash 2 (`4 x B=2, L=4` or staggered `2 x B=4, L=4`), `conc=8` | Uniform `q8` |
| [configs/tp2_pp2_c16_mtp.json](configs/tp2_pp2_c16_mtp.json) | `tp2_pp2` | `21/19`, `[128,128]` experts | MTP (`4 x B=4, L=2, K=1`), `conc=16` | Uniform `q8` |

Base wired profiles for `PP=4` remain in [configs/usb4_2x2.json](configs/usb4_2x2.json) and [configs/ethernet.json](configs/ethernet.json).

```text
PP=4 + SplitHead (6/14/10/10)               TP=2 x PP=2 + SplitHead (23/17 or 21/19)

R0 (16 GB, 6L + lower lm_head + drafter)    Stage 0 (USB4 Pair B): R1 (16 GB) <-> R2 (8 GB)
  | token IDs (2.5 GbE)                       | 2.5 GbE ring (raw bf16)
  v                                           v
R1 (16 GB, 14L + SSD PLE)                   Stage 1 (USB4 Pair A): R0 (16 GB) <-> R3 (8 GB)
  | raw bf16 (USB4)                           (both pairs split experts, shared expert 50/50,
  v                                            and R0/R3 split the 248,320-vocab Q6 lm_head)
R2 (8 GB, 10L) -- 2.5 GbE --> R3 (8 GB, 10L + upper lm_head) -- USB4 --> R0
```

Both modes share the 248,320-row Q6 `lm_head` across R0 and R3 over USB4 (`SplitHead`) and run against a `7,168 MiB` (`RAM - 1,024 MiB`) wired-memory ceiling on the 8 GB Airs.

## Architecture

- **Native Metal 4.0 runtime (`crates/metal/`):** Uses `MTL4CommandQueue`, unified compute/copy encoders, ref-counted `MTLResidencySet` tracking, and `MTLSharedEvent` synchronization instead of legacy Metal 3.2 command buffers.
- **Wired transport (`crates/wire/`, `crates/runtime/`):** Raw `bf16` over `TCP_NODELAY` sockets for ring hops, plus `DirectPairLink` and `PairEngine` over `2 x 2` 40 Gb/s USB4 for `TP=2` AllReduce and R0/R3 `SplitHead` RPCs.
- **Apple7 `simdgroup_half8x8` kernels (`shaders/`):**
  - `qlinear.metal`: `BM=64` prefill and `BM=8/16` decode QLinear with 8-row band-isolated FP32 overflow rescue and Q4 skinny `draft_lm_head`.
  - `hc_kernels.metal`: HyperConnections down/up kernels with direct `simdgroup_store` partials on full `M=8/16` tiles.
  - `zinc_moe.metal` and `oxil_moe_pack256.metal`: Fused router + shared expert (`ZN_FLAG_SE_HALF` for 50/50 `TP=2` shared experts), affine 4-bit `group_size=64` MoE, and optional lossless `affine24` `(scale, bias)` packing (`qwen4-blood pack-affine24`, saving `108 MiB` per 8 GB worker).
  - `gdn_kernels.metal`: Native FP16 GDN SSM states (`1 MiB/layer`) with fused speculative rollback-prologue.
  - `qsa_kernels.metal`: 2-pass `fast_bin` + `Quest-RoPE` super-page indexer (`>= 16K` context), `TILE_T=4` Gather-SDPA, and adaptive least-squares `TQ4` KV quantization.
- **Speculative decoding and serving (`crates/model/`, `crates/sampler/`, `crates/server/`):** OpenAI-compatible `/v1/chat/completions` with streaming `<think>` and `<tool_call>` parsing, DFlash 2 drafter with local vocabulary subsetting and argmax-only CPU selection, MTP drafter with `MSB-4` shortlist and GPU-chained drafting, `SnapshotIndex` RAM prefix cache, and optional ANE prefill/decode overlap (`crates/ane/`).
- **Single-binary CLI (`crates/cli/`):** Bundles `coordinator`, `worker`, `shard`, `pack-affine24`, `vram-calc`, `watch`, `config`, `bench-stage`, `bench-ring`, `verify-golden`, and `soak-8gb`.

## Verified Apple M1 Metal 4.0 Measurements

All numbers below come from real M1 MacBook Airs running the current Metal 4.0 release build (`kv=8`, `ane=off` unless noted). Full 4-Air end-to-end wired `PP=4` versus `TP=2 x PP=2` throughput comparisons are still pending while one 8 GB node is offline, so treat the stage and 2-Air numbers below as component measurements rather than full-cluster throughput.

| Check or benchmark | Measured result | Scope and notes |
| --- | --- | --- |
| Native Metal 4 release test suite | `209/209` pass | `BLOOD_NO_VERDICT_CACHE=1 blood test --release` on an 8 GB M1 Air |
| Golden numerical parity (`verify-golden`) | `34/34` pass | Real 10L R0 weights (`cos = 1.000000`, `0/16,384` BF16 hidden mismatches, `bit_diff = 0`) |
| `TP=2` Stage 0 (`R1`, 23L, `weights-tp2-23-17`) | `54.08 ms` (`B=4, L=4`), `34.73 ms` (`B=2, L=4`) | `53.15 ms` / `34.22 ms` GPU (`295.9` / `230.4 tok/s/rank`) |
| `TP=2` Stage 1 (`R0`, 17L + full 248k head) | `60.71 ms` (`B=4, L=4`), `38.07 ms` (`B=2, L=4`) | `59.24 ms` / `37.53 ms` GPU (`263.5` / `210.2 tok/s/rank`) |
| `PP=4` stages (`B=2, L=4`, `ctx=256`) | `33.64` / `28.95` / `28.57` / `26.89 ms` | `R1` 14L / `R1` 12L / `R3` 10L / `R0` 6L + full head |
| Live 2-Air USB4 Pair A (`R0 <-> R3`, 17L + `SplitHead`) | `59.8 tok/s` (`B=4`), `53.5 tok/s` (`B=2`) | Standalone Stage 1 (`L=1`), `8/8` requests (`1,024` tokens, `0` errors); `126 us` per AllReduce (`34` AllReduces), `18 us` `SplitHead` RPC overhead (`5.14 ms` wall vs `5.12 ms` GPU) |
| 8 GB Air long-context soak (`soak-8gb`, `8 x 64K`) | `5.244 GiB` peak Metal, `24.32 ms/step` | `PP=4` R3 10L `tq4` (`524,288` active tokens), `0.310 GiB` peak RSS, `+0.0 MiB` load swap (`1.756 GiB` below `7.00 GiB` ceiling; host background swap rose `+238.9 MiB` over 26 min) |

Earlier Wi-Fi and Metal 3.2 ablation history is kept in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Quick Start

Detailed setup instructions (SSH, Blood toolchain, macOS wired-memory limits, USB4/Ethernet addressing, and sharding) are in [docs/INSTALL.md](docs/INSTALL.md) and [docs/ETHERNET_PLAYBOOK.md](docs/ETHERNET_PLAYBOOK.md).

```bash
# 1. Clone and configure the four nodes
git clone https://github.com/s-smits/qwen4-blood-ring.git && cd qwen4-blood-ring
cp cluster.env.example cluster.env
# Edit cluster.env with SSH aliases, 2.5 GbE IPs, and USB4 pair IPs

# 2. Sync sources and build bin/qwen4-blood on all four Macs
./scripts/cluster_ctl.sh build-all

# 3. Download and shard weights on Rank 1, then distribute shards
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir ./hf-raw
./bin/qwen4-blood shard --src ./hf-raw --out ./shards --config configs/pp4_split_c8_df2.json
./scripts/distribute_shards.sh ./shards

# Optional: extract the upper half of lm_head for R0/R3 SplitHead without resharding
python3 scripts/extract_upper_head.py ./shards/rank0/rank0_weights.safetensors ./shards/rank3/lm_head_upper.safetensors

# 4. Start PP=4 or TP=2 x PP=2 and check /health
./scripts/cluster_ctl.sh start --config configs/pp4_split_c8_df2.json
# or: ./scripts/cluster_ctl.sh start --config configs/tp2_pp2_c8_df2.json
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

Verification and diagnostics:

```bash
BLOOD_NO_VERDICT_CACHE=1 blood test --release
./bin/qwen4-blood verify-golden --stage-dir ./weights --shaders-dir shaders
./bin/qwen4-blood bench-ring --url http://<RANK0_IP>:8127 --eight --ignore-eos
./bin/qwen4-blood watch --url http://<RANK0_IP>:8127
./bin/qwen4-blood vram-calc --config configs/tp2_pp2_c8_df2.json
```

## Documentation and License

- [docs/INSTALL.md](docs/INSTALL.md): node preparation, Blood toolchain, and sharding walkthrough
- [docs/BLOOD_ARCHITECTURE.md](docs/BLOOD_ARCHITECTURE.md): crate layout and Metal/ANE kernel design
- [docs/ETHERNET_PLAYBOOK.md](docs/ETHERNET_PLAYBOOK.md): 2.5 GbE and `2 x 2` USB4 wiring and tuning notes
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): historical benchmark tables and ablation notes
- Code in this repository is MIT-licensed ([LICENSE](LICENSE)). MoE Metal kernels adapt ideas from [zolotukhin/zinc](https://github.com/zolotukhin/zinc) to affine 4-bit `group_size=64` and Apple7 `simdgroup_half8x8` tiles. Weights: [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp).
