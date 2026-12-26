# Qwen4-35B-A3B Pure-Blood Decode Optimization Backlog

Consolidated handover from the Blood rewrite + Apple7 (7-core M1 Air, 60.9 GB/s DRAM, 32 KiB TG SRAM) decode optimization wave, targeting a 4-node fanless M1 Air cluster (`2x16 GB + 2x8 GB`, 2.5 GbE switched Ethernet + 2x2 40 Gb/s USB4 Pairing 1, `9/13/9/9` or `10/12/9/9` + `--swap-r0-r1`).

All numbers below distinguish **verified hardware measurements** (real 7-core M1 Air or M3 Pro ABBA benchmarks) from **modeled 4-node projections**.

---

## Tier 1 — Highest-ROI Ready-to-Integrate Decode Wins

### 1. Apple7 Skinny `M=4..16` QLinear (`BM=8/16, BN=32, BK=64`) — `lab-04-apple7-skinny-qmv`
- **Verified (real 7-core M1 Air ABBA):** Dedicated `C_m8_n32_k64` (5.6 KiB SRAM, `MaxThr=1024`, 4–5 TGs/core on Apple7) and `C_m16_n32_k64` (6.8 KiB, `MaxThr=1024`) beat current adaptive `BM=8, BN=64` (`13.5 KiB`, `MaxThr=640`) across every decode/verify width:
  - `Q6_g64 lm_head`: `M=4` `11.06 -> 9.01 ms` (`+22.8%`), `M=8` `12.00 -> 9.16 ms` (`+31.0%`, `2.93x` vs original `26.81 ms`), `M=16` `16.76 -> 14.78 ms` (`+13.4%`).
  - `Q4_g64 draft_lm_head`: `M=1` `4.97 -> 4.43 ms` (`64.7 GB/s`, 0-ULP `A3`), `M=4` `10.87 -> 8.19 ms` (`+32.7%`), `M=8` `11.19 -> 8.38 ms` (`+33.5%`, `3.14x` vs original `26.30 ms`).
  - `Q8_g64` (`2048->8192`): `M=4` `0.461 -> 0.376 ms` (`+22.7%`), `M=8` `0.479 -> 0.380 ms` (`+26.2%`).
  - `Fused4_GDN` (`2048->12352`): `M=8` `0.633 -> 0.536 ms` (`+18.1%`).
- **Expected cluster gain:** `-7.4 ms/step` on Rank 0 at `M=8` (`B=4, K=1`) plus `-2.0 to -2.5 ms/stage` on Ranks 1–3.
- **Next step:** Add `qwen4_qmm_skinny8_*` and `qwen4_qmm_skinny16_*` + `A3` `M=1` into `shaders/qlinear.metal` and route `M=4..8 -> skinny8`, `M=9..16 -> skinny16`, `M>=17 -> BM=32` in `crates/model/ops_linear_hc_moe.blood`.

### 2. Rank-0 Dynamic Shortlist `draft_lm_head` + Zero-Extra-RAM Bit-Plane `Q6 = MSB-4 + LSB-2` `lm_head` — `lab-05-shortlist-lmhead`
- **Verified (real Qwen4 weights on 7-core M1 Air ABBA):**
  - Dynamic Shortlist `draft_lm_head` (`S_hot=49,152` bilingual `[0..36864) + [95000..107288)` + `<=4096` dynamic prompt rows + fused argmax): **`4.86x–5.71x` faster** (`~5.70 -> 1.05 ms` at `M=1`, `0.000000` max diff vs full 248k).
  - Exact Bit-Plane Split `Q6 = MSB-4 + LSB-2` `lm_head`: **100.000% bit-exact** (`12/12` on real golden vectors), **0 MB extra weight RAM** (can drop the separate `286 MB` `draft_lm_head` if sharing `MSB-4`), prunes `96.4–99.94%` of vocab on real decode states (`2.41–3.62%` survivors), **`1.34x–1.39x`** ABBA (`~7.12 -> 5.1 ms`).
  - *(Negative proof locked in: all SVD, K-Means, PQ-LUT, and `<=3`-bit exact Cauchy-Schwarz bounds fail to prune Qwen4's flat `lm_head` spectrum.)*
- **Expected gain:** Combined Rank-0 vocab `12.82 -> ~6.2 ms` (`~2.05x`, `-6.5 ms/step`, 100% lossless/bit-exact).
- **Next step:** Re-verify `/tmp/lab05/bench_shortlist_lmhead` on an idle M1 Air, upgrade `M=2,4` bit-plane prune to `RPSG=2`, drop `shortlist_lmhead.metal` into `shaders/` with load-time Q6→(MSB-4, LSB-2) split.

### 3. Predictive ANE Overlap Scheduler (`WiredOverlapScheduler`) — `lab-10-ane-overlap`
- **Verified (live ANE + Metal 3.1 hardware):**
  - Proved unified-memory LPDDR5 BW conservation (`GPU 64.9 + ANE 46.3 = 111.2 GB/s`), yet `AneVocabLut4 || R0 body` still achieves **56.3% overlap efficiency** on M3 Pro (`2.87 ms` saved; `65–75%+` on M1 Air where QSA/HC/GDN leave spare DRAM headroom).
  - Fixed period-2 oscillation (`55–73%` duty cycle, `107–164` toggles, `6–13.5 ms` jitter) caused by `crates/ane/runtime.blood:1340` checking `!q.has_queued_batch` before `force`/`fast_path`/`net_ms_ema`.
  - **Policy lock:** Keep `AneSharedExpert` strictly prefill-only (`T >= 64..128` on M1 Air, `T >= 256` on M3 Pro); offloading it during decode (`T <= 32`) is a proven net loss (`-0.10 to -0.16 ms/layer`).
- **Expected gain:** `100%` ANE duty cycle, `0 ms` draft-switch jitter, `-7% to -13%` fanless R0 GPU thermal load, `+15–18%` Decode TPS vs GPU-only.
- **Next step:** Port `should_overlap_wired` from `lab-10-ane-overlap/ane_overlap_lab/scheduler.blood` into `crates/ane/runtime.blood` + `crates/runtime/coordinator.blood`.

### 4. Half-Bandwidth GDN Recurrent State (`FP16 + Per-Head FP32 Pow2 Scale`) — `lab-07-gdn-fp16-state`
- **Verified (cold-DRAM ABBA + `L=4096` drift + rollback proof):**
  - Format A (`1.00 MiB + 128 B`/seq/layer) achieves **`1.85x–1.97x`** cold-DRAM GPU speedup (`B=4 S=2`: `154.5 -> 83.5 us`), **8.2x lower state drift** than BF16 (`rel_L2=0.00176` saturated at `L=4096` vs `0.01444`), **`91.1% <= 1 ULP`** output parity, 0 NaN/Inf across `[1e-27, 7.2e4]`, and **0-ULP bit-exact speculative rollback replay**.
- **Expected gain:** `-4.7 to -6.3 ms/stage` on R1 (`B=4, S=2`, including gather/scatter/snapshot blits) + **`-240 to -480 MiB` cluster RAM** (`-56 to -112 MiB` per 8 GB node).
- **Next step:** Merge `gdn_half_state_kernels.metal` + tiny `wy_scan16` FP32→FP16+scale epilogue into `shaders/gdn_kernels.metal` and co-locate the 128 B scale tail inside `ssm_state` in `crates/model/ops_gdn.blood`.

### 5. Zero-Bubble Depth-2 `MTLCommandBuffer` Pipeliner (`MetalPipeliner`) — `lab-11-metal-overlap`
- **Verified (live GPU + loopback TCP, `0` lint, `4/4` release tests):**
  - Simple 2-in-flight on 1 serial `MTLCommandQueue` (ZERO new ObjC selectors; auto-serializes shared KV via `HAZARD_TRACKING_DEFAULT`) drops GPU idle gap to **`0.000 ms` p50** and boosts throughput **`+16.0%` (loopback TCP) to `+20.0%` (disjoint micro-batches)** with `0.000` diff.
  - *(Negative proof: `MTLSharedEvent` adds `~154–170 us` barrier penalty and is strictly worse.)*
- **Expected gain:** `+9–15%` wired Decode TPS under pipeline-saturated continuous batching (`M >= 4`), `0 ms` penalty at `B=1` via `try_recv`-before-`wait`.
- **Next step:** Port `MetalPipeliner` into `crates/metal/`, split `StageModel` encode/wait in `crates/model/stage.blood`, and wire depth-2 overlap in `crates/runtime/worker.blood` (using a 16 MiB decode-only Bank 1 scratch arena on 8 GB nodes).

### 6. E-Core QoS Pinning + Zero-Subprocess Thermal Governor — `lab-13-thermal-gov`
- **Verified (live Darwin arm64, `0` lint, `7/7` release tests):**
  - Found live bug: `machdep.xcpm.cpu_thermal_level` returns `ENOENT` on Apple Silicon (so `sysmon.blood:read_thermal_level_fast()` always returns `0`). `@objc NSProcessInfo.processInfo.thermalState` runs in **`31.0 ns/op`** (`350x` faster than `notify_get_state`, `~100,000x` faster than `/usr/bin/notifyutil`).
  - Proved live XNU Laws A/B/C: only strict `QOS_CLASS_BACKGROUND (0x09)` locks threads to E-cores (`11.0M SSE chunks/s`, `159 MiB/s LZ4`, `302k BPE prompts/s`); never call `setpriority(PRIO_DARWIN_THREAD)` on reversible threads (poisons QoS permanently); never block a `USER_INTERACTIVE` thread on a `BACKGROUND` mutex/`join`.
- **Expected gain (10-min sustained fanless 4-Air thermal replay):** `+15.1%` 10-min avg TPS (`26.68 -> 30.70`), **`+50.5%` steady-state TPS at minute 10** (`19.53 -> 29.40`), `0s` in `Serious` cliff (down from `337s`).
- **Next step:** Drop `thermal_gov.blood` into `crates/runtime/`, add `Foundation` to `crates/runtime/package.blood`, wire `pin_thread_for_role` + `read_thermal_state_fast()` + `ThermalGovernor`.

---

## Tier 2 — High-Value Kernel, Speculation & Transport Upgrades

### 7. `Q3_TWIN8` OXIL MoE + `LS-Q3` GPU Requantizer — `lab-02-q3-moe`
- **Verified (M3 Pro ABBA, `0 B` SRAM, `maxTG=1024`, drop-in `oxil_q4` ABI):**
  - **`1.18–1.28x`** vs `oxil_q4` (`99.7%` BW parity), **`1.67–1.80x`** vs `zinc_v3` at `T=8..16`; GPU `LS-Q3` (`mode=2`) converts a 256-expert layer in `32.8 ms` (`Q3_gu + Q4_down` hybrid holds `10.8–11.1 dB / cos 0.96` vs Q4 even on kurtosis-65 `down_proj`).
  - **RAM saved:** `-2.50 GiB` (hybrid) to **`-3.75 GiB`** (full Q3) across 40 layers (`-0.84 GiB` on an 8 GB node!).
- **Expected gain:** `+3.5–5.5%` cluster Decode TPS vs `oxil_q4` (`+24.4%` at `T=8` vs `zinc_v3`) plus huge 8 GB KV headroom.
- **Next step:** Verify ABBA on real M1 Air, then run a real-weight KL/perplexity gate (`Q3_gu+Q4_down` on boundary layers `L0..2, L37..39`, `Q3_all` on `L3..36`).

### 8. `MTLIndirectDispatch` + Multi-TG MMA Router (`qwen4_oxil_rtr_mma_bf16`) — `lab-01-mega-decode`
- **Verified (M3 Pro cold-DRAM ABBA, `0-ULP` exact):**
  - `qwen4_oxil_rtr_mma_bf16` (`8 KiB` SRAM) + `oxil_route_pack_256` + `MTLIndirectDispatch`: **`1.38x`** (`T=8`) / **`1.46x`** (`T=16`) router+pack speedup; full 433 MiB MoE layer **`1.52x` (`T=8`) / `1.76x` (`T=16`)** vs `zinc_v3` (`~+28–70 ms/step` across 40L on M1 Air).
  - *(Negative proof locked in: 1-TG single-launch mega-kernels hit Apple Silicon's ~25–29 GB/s single-core DRAM wall — never fuse `>= 1 MiB` weight matmuls into 1-TG.)*
- **Next step:** Drop `indirect_dispatch_ext.blood` into `crates/metal/{sys,cmd}.blood` and route `T=5..16` through `qwen4_oxil_rtr_mma_bf16` + indirect OXIL in `crates/model/ops_linear_hc_moe.blood`.

### 9. Fused `Q3_g64_argmax` + `Final_RMSNorm + Q6_argmax` + `RMSNorm + Fused4` — `apple7-decode-lab` & `q3_draft.blood`
- **Verified (real 7-core M1 Air `thermal 0->0` + `crates/model/q3_draft.blood` `6/6` tests):**
  - Pure-Blood parallel Q4→Q3 OLS requantizer (`crates/model/q3_draft.blood`, already landed!) converts full `248,320 x 2048` in **`49.3 ms`** (`-60.63 MiB`, `-22.22%` DRAM).
  - `Q3_g64_argmax` (`RPSG=2`) hits **`3.594 ms` (`61.9 GB/s` = 101.8% M1 Air DRAM ceiling)** at `M=1`; fused `RMSNorm + Q6 + argmax` hits **`6.636 ms` (`62.3 GB/s`)** at `M=1` and **`-4.77 ms`** at `M=4`; `RMSNorm + Fused4` hits **`62.0 GB/s`** at `M=1` and **`1.55x`** at `M=4`.
- **Next step:** Promote `RPSG=2` Q3 kernel + switch `M=2,4` kernels from `17.2 KiB` SRAM to 0-SRAM L1-X, wire `qwen4_qmv_q3_g64` into `shaders/qlinear.metal`, and hook `Q3PackedWeights.from_q4_qlinear_par` at Rank-0 startup when `draft_lm_head_bits == 3`.

### 10. Zero-Copy Raw-BF16 TCP (`writev` + `100 us` Hybrid Spin) & USB4 Super-Jumbo UDP-RDT — `wire-usb4-lab` & `lab-09-usb4-rdt`
- **Verified (live M1 Air `MTLBuffer.contents()` + M3 Pro 1,000-RTT, `0` heap allocs, `0` copies):**
  - Real M1 Air zero-copy TCP `writev` cuts 16/64/128 KiB RTT by **`4.5x–5.4x`** (`24.4 / 46.7 / 73.7 us`, saving `~0.32–0.66 ms/loop`), `TCP_NOPUSH=0` beats corking, `TCP_SENDMOREACKS=1` (`0x103`) prevents delayed-ACK stalls, and `1` socket beats `2/4` on wired links.
  - Pure-Blood `usb4_rdt` (`0` C files, `8/8` tests): `100 us` hybrid busy-spin TCP cuts 16 KiB p50 **`2.14x`** and 32 KiB p99 **`4.73x`**; `32 KiB` USB4 Super-Jumbo UDP-RDT (`bridge0 mtu 33000`, `pmull` CRC-32, `35.9 us` 1-RTT NACK) wins 64 KiB (`23.7 us`, `44.3 Gb/s`, 2 dgrams vs 46 TCP segs).
  - **Operational note:** Codesign/allow `qwen4-blood` through macOS Application Firewall (`socketfilterfw`) on macOS 26 nodes.
- **Next step:** Wire `WorkerIoRing` directly into `StageModel` GPU buffers (eliminating final CPU `read_u16_slice`/`write_u16_slice`), add `TCP_SENDMOREACKS=1` + `100 us` hybrid spin on 2.5 GbE, and opt-in UDP-RDT on `R1<->R2` / `R3<->R0` USB4 hops with verified Jumbo MTU sysctls.

### 11. 8-Node Speculative Tree Engine (`tree_spec_core.blood` + `gdn_tree_verify.metal`) — `lab-08-tree-spec`
- **Verified (200k-trial exact `chi2`/TV proofs, `0-ULP` GPU GDN tree verify/commit, `0` allocs):**
  - Read-only `qwen4_gdn_tree_verify_step` eliminates the 2 MiB pre-verify `snap_ssm` blit (`-25% to -50%` GDN state DRAM traffic, `-67 MiB RAM/seq`).
  - Modeled 4-Air gains (paired with skinny `M=8` QMV + Tree-Opt): Code `conc=1` **`+45.4%`** (`22.3 -> 32.4 tok/s`), Reasoning `conc=1/8` **`+27.3% / +27.6%`** (`26.7 / 115.7 tok/s`), Creative `conc=1/8` **`+16.7% / +20.3%`** (`22.5 / 100.0 tok/s`).
- **Next step:** Land skinny `M=8` QMV first, then integrate `tree_spec_core.blood` + `gdn_tree_verify.metal` + 1-line QSA `causal_mask_u8` behind `--tree-budget {0,4,6,8}`.

---

## Tier 3 — Shared-Prefix, Attention & Micro-Polish Backlog

### 12. Cascade Shared-Prefix QSA SDPA + `RadixPrefixKvRegistry` — `lab-12-cascade-kv`
- **Verified (`8/8` GPU parity `<=1 ULP` vs FP64, `3/3` Blood tests):** **`2.82x–3.10x`** end-to-end speedup on `B=4..8` shared prefixes (`P=2k..32k, S=256`) and **`2.64 GiB`** cluster KV RAM saved at `conc=8, P=32k` (`756 MiB` saved on an 8 GB node).
- **Next step:** Widen `b4` to `D_CHUNK=64` + `v_sh[16][256]` to cut barrier count `32 -> 16` (`B=8` `2.0x -> ~5.5–7.0x`), extend to `Q4`/`Q84`/`BF16`, integrate `RadixPrefixKvRegistry` into `crates/model/{cache,ops_qsa}.blood`.

### 13. Multi-Query Shared-KV Decode SDPA — `lab-06-qsa-mq-decode`
- **Verified (M3 Pro DRAM-cold ABBA):** Direct MQ P1+P2 hits **`1.18x–1.39x`** on M3 Pro (projected `1.8–2.5x` on 8 MiB SLC M1 Air); Sparse MQ currently regresses (`0.50–0.84x`) due to serial merge + union MMA waste.
- **Next step:** Benchmark Direct MQ on M1 Air, specialize `L=2` (`<= 16 KiB`, 3 barriers/tile), and add smem block merge + `sub_mask`-skipping MMAs before integrating Sparse MQ.

### 14. Pure-Blood Slot-Delta Metal Encoder & IMP Cache — `lab-14-objc-fast`
- **Verified (`4/4` release tests, 500-iter P-core ABBA):** Slot-delta `setBufferOffset:atIndex:` + cached `@indirect` IMP + unretained cmdbuf cuts 160-dispatch stage encode **`1.70x`** (`44.2 -> 26.0 us` M3 Pro; `~30–40 us/stage` saved on M1 Air), plus `set_bufs_17` saves `13.3 us` on 17-buffer `qlinear_fused4`.
- *(Negative proof locked in: `MTLIndirectCommandBuffer` adds `+28–53 us` GPU barrier penalty on serial-dependent decode stages — do NOT adopt.)*
- **Next step:** Pre-resolve PSO handles at `StageModel.load` and drop `cmd_fast_ext.blood` into `crates/metal/`.

### 15. Per-Crate / Per-Shader Micro-Polishes
- **`crates/prefix_disk/`**: Wire `open_spill_queue(DEFAULT_MAX_INFLIGHT_SPILL_BYTES, 8)` + `SpillSink` + `run_spill_queue_worker_shared` into `crates/runtime` / `crates/cli` to bound burst spill RAM to 256 MiB.
- **`crates/sampler/`**: Wire `sample_logits_bf16_batch_with_scratch` (0-alloc `SamplerScratch` pool) + `AdaptiveKTracker.for_wired_usb4()` into `crates/runtime/coordinator.blood`, and add zero-copy `SampleBatchRowView` (`(history_offset, history_len)`).
- **`shaders/embed_ple_mtp.metal` + `crates/model/ops_embed_ple_mtp.blood`**: Switch caller grids for `bf16_add_inplace`, `bf16_scale_add`, `bf16_copy_strided`, and `ple_depthwise_conv1d` to `ceil(N/4)` threads for full-occupancy `ushort4` I/O, and add single-dispatch atomic-counter 248k argmax (`-15–20%` `B=1` argmax barrier overhead).
- **`shaders/qsa_kernels.metal`**: Run `ab_q8_fix.swift` to verify Q8 half-dequant on M3 Pro (`sp q8` `6.21 vs 5.54 ms`) and re-benchmark Pass #3's `9.6 KiB` (3 TGs/core) + `2.2–2.9x` `score_small_l`/`radix_keys` on real M1 Air.
- **`shaders/zinc_moe.metal`**: Re-benchmark Pass #1 (`12.5 KiB`, `-163 LOC`, 2.55x on M3 Pro) on real M1 Air; optionally test `BK=64` vs `BK=32` on M1 Air and grid shrinkage (`Grid=(64,256,1)` -> indirect/`cnt`-aware).
- **`crates/model/` & `crates/runtime/`**: Mark `CmdBatch` `linear struct` (compile-time leak guard); tighten PLE load failure policy to fail-closed when `ple_dir` is explicitly configured; update remaining 7 doc-comment mentions of `IoActivationRing` in `worker.blood` to `WorkerIoRing`.

---

## Tier 4 — CPU / GPU / ANE Unified-Memory Utilization & Co-Scheduling Audit (Post-Gate Optimization Plan)

Honest assessment of how efficiently the current post-rewrite `qwen4-cluster-blood` runtime uses the three compute engines on each fanless M1 Air (4P + 4E CPU, 7-core Apple7 GPU, 16-core ANE sharing one 60.9 GB/s LPDDR4X controller), and the exact backlog work to close the remaining gaps after the 3-Air gate passes:

### 1. GPU (7-core Apple7, 60.9 GB/s DRAM, 32 KiB TG SRAM) — **~70–80% utilized on kernels, ~85–91% duty cycle between batches**
- **What is already strong:** Single `MTLCommandBuffer` per stage (unretained references), zero Python/MLX dispatch overhead, `zinc_v3_pairs` (`55.4–59.7 GB/s`, 91–98% ceiling), `gdn_batch_decode_step` (`56.4 GB/s`, 94% ceiling), `qsa_kernels` Pass #3 (`9.6 KiB`, 3 TGs/core), `qlinear` Pass #4 (`d2_sx` + adaptive `BM_eff`), and `oxil_moe_pack256` routed at `T >= 8` without the duplicate shared-expert dispatch.
- **Remaining waste to fix post-gate:**
  1. **Inter-batch GPU bubbles (`~1.0–1.2 ms` idle gap between `commit_and_wait` and next encode):** Synchronous 1-in-flight wait leaves the GPU idle during TCP RX/TX + host encode. **Fix:** Backlog #5 (`MetalPipeliner` depth-2 on 1 serial `MTLCommandQueue` -> `0.000 ms` p50 gap, `+9–15%` wired Decode TPS).
  2. **Batched `B>1` GDN state gather/snapshot/scatter blits (`~737 MiB` copied / `~1.47 GiB` DRAM R+W across 30 GDN layers at `B=4`, Astra R1-P1.3):** Even though the GDN kernel hits 94% BW, surrounding `blit` copies burn ~25.8 ms aggregate DRAM service across the cluster. **Fix:** Bind per-sequence persistent `ssm_state`/`conv_state` directly (or double-buffered candidate/committed state slots) + Backlog #4 (`FP16 + pow2` half-bandwidth state -> `-4.7 to -6.3 ms/stage`).
  3. **Apple7 `M=4..16` QLinear & OXIL register ceilings:** `qlinear` `BM=8, BN=64` (`13.5 KiB`, `maxTG=640`) leaves `23–33%` on `M=4..8` (`lm_head`/`draft_lm_head`/Q8) vs Backlog #1 (`BM=8, BN=32`, `5.6 KiB`, `maxTG=1024`); `oxil_gu_pack256_q4` compiles at `maxTG=384` on Apple7 (40% BW at `T=16`), leaving ~1.4× headroom if register pressure is trimmed.
  4. **Redundant host/GPU ingress copy on raw BF16 worker RX (Astra R2-P1.3):** Worker currently copies raw RX bytes into `WorkerIoRing` Metal buffer, reads back to `h_in_u16_scratch`, then uploads into `StageModel` scratch. **Fix:** Backlog #10 (pass `WorkerIoRing` `BufferRef` directly into `StageModel` with zero host round-trip).

### 2. ANE (16-core Apple Neural Engine) — **Under-utilized (~0% true async overlap today; synchronous blocking call)**
- **What is already built:** Direct private-framework `AneVocabLut4` (`248,320` vocab LUT4) + `AneSharedExpert` compiled and verified in pure Blood (`crates/ane/`), plus coordinator overlap policy heuristic.
- **Remaining waste to fix post-gate:**
  1. **Synchronous wait breaks R0 GPU‖ANE overlap (Astra R1-P1.4 & R2-P1.2):** `StageModel.forward_mtp` currently calls `stage_commit_wait` -> `AneVocabLut4.argmax_ptr_async` -> `h.wait()` immediately, so R0 cannot run the next pipeline slot on GPU while ANE evaluates the 248k draft head. **Fix:** Split MTP draft into `launch_ane_vocab` / `collect_ane_vocab` owned by the coordinator so GPU runs slot `t+1` concurrently with ANE drafting slot `t` (measured **56.3% overlap efficiency** on M3 Pro, projected **65–75%+** on M1 Air R0 where QSA/HC/GDN leave spare DRAM headroom).
  2. **Period-2 ANE duty-cycle oscillation (Lab 10):** `crates/ane/runtime.blood:1340` gates on `!q.has_queued_batch` first, causing 55–73% duty cycle and 6–13.5 ms jitter. **Fix:** Backlog #3 (`WiredOverlapScheduler` with hysteresis -> `100%` duty, `0 ms` jitter).
  3. **Strict unified-memory rule (Lab 10):** GPU + ANE share the same LPDDR4X controller (strict BW conservation). Keep `AneVocabLut4` on R0 decode (net win: reads 254 MB LUT4 vs 287 MB Q4 while freeing GPU), and keep `AneSharedExpert` **strictly prefill-only** (`T >= 64–128` on M1 Air; proven net loss for `T <= 32` decode because FP16 ANE reads 2× GPU Q8 bytes).

### 3. CPU (4 P-cores + 4 E-cores on fanless M1 Air) — **Efficiently lean on compute, NOT yet QoS-split for fanless thermal budget**
- **What is already strong:** Pure Blood eliminated 100% of Python/GIL/NumPy/MLX overhead (`2.9 MiB` RSS vs ~300+ MiB Python), SIMD WHT6/WHT5/INT8 runs `1.46–1.84x` faster than C+NEON with 0 heap allocs, `prompt_lookup_65k` runs in `3.25 us`, `B=4` 248k sampling runs in `14–18 us` (0 allocs), and Metal stage encode is already `~44 us`.
- **Remaining waste to fix post-gate:**
  1. **All background threads default to P-cores (burning fanless thermal budget):** HTTP/SSE serialization, LZ4 prefix spill compression, BPE tokenization, TX/RX wire threads, and health polling currently compete with P-cores and heat the shared die (fanless M1 Air throttles into `Serious` after ~4–5 min). **Fix:** Backlog #6 (`lab-13-thermal-gov`: pin background threads strictly to `QOS_CLASS_BACKGROUND (0x09)` E-cores — verified `2.9–3.6x` ops/W, `0` P-core wakeups — keep only the GPU/ring critical thread on `USER_INTERACTIVE`, and replace `sysmon.blood`'s broken `ENOENT` XCPM sysctl with `31 ns` `NSProcessInfo.thermalState` + closed-loop `ThermalGovernor` -> `+50.5%` minute-10 sustained TPS).
  2. **Stage Metal encode + `SamplerScratch` + `SpillSink` wiring:** Backlog #14 (`cmd_fast_ext.blood` slot-delta + cached IMP -> `1.70x` faster encode, `~30–40 us/stage` saved on M1 Air) + Backlog #15 (wire 0-alloc `SamplerScratch` pool and byte-bounded `SpillSink` into runtime).
  3. **Host-side `recv` wakeup jitter on 2.5 GbE / USB4:** Backlog #10 (`100 us` hybrid busy-spin on the ring RX thread cuts 16 KiB p50 `2.14x` and 32 KiB p99 `4.73x`).

