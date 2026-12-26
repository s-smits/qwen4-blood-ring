# `qwen4-cluster-blood` — Pure Blood + Direct Metal + Direct ANE Architecture Specification

**Goal:** 100% Pure Blood + `.metal` shaders rewrite of the Qwen4-35B-A3B distributed pipeline-parallel inference cluster for 4× Apple Silicon M1 MacBook Airs (supporting BOTH the current 3 live Airs AND the upcoming 4-Air / 5-Air 2.5 GbE switched Ethernet + 2×2 40 Gb/s USB4 Pairing 1 topology).
- **Zero Python**, **Zero MLX**, **Zero C++**, **Zero C (`fast_wire.c`/`awdl_killer.c`)**, **Zero ObjC (`.m`)**.
- **Zero-copy `mmap(PROT_READ)` weights** wrapped directly via `MTLDevice.newBufferWithBytesNoCopy:` (`min_align = 8`, chunked <= 1.5 GiB on 16 KiB page boundaries).
- **1 single `MTLCommandBuffer` per pipeline stage**, deterministic unified-memory scratch arena, runtime `MTLDevice.newLibraryWithSource:` shader compilation (works on macOS 15.8 / 26.7 / 27.2 without Xcode MetalToolchain).

---

## 1. Blood v0.0.23 Language Conventions

1. **No imports, no `::`:** Open every file with `namespace qwen4_<pkg>`. Always use dotted paths (`std.bytes.Bytes`, `std.u64.MAX`). `@prelude` bare names: `Vec`, `Box`, `Option`, `Result`, `Map`, `Set`, `Ordering`, `NotFound`, `Eq`, `Copy`, `Storable`, `Shared`, `Mutex`, `Atomic`.
2. **Comments:** ONLY `//` and `///`. Never `/* */`.
3. **Mutability:** `let x: u64 = 0` is mutable by default. Repeat `mut`/`move` at call sites (`f(mut x, move y)`). Dot-call receiver `mut` is automatic (`v.push(move x)`).
4. **Casts & types:** Use `.to_u8()`, `.to_u16()`, `.to_u32()`, `.to_u64()`, `.to_i32()`, `.to_i64()`, `.to_f16()`, `.to_f32()`, `.to_f64()`. Index slices with `u64` (or `u32`/`u16`/`u8`). Annotate literals when ambiguous (`0u64`, `1i32`, `0.0f32`).
5. **Variants:** Use `.Some(x)`, `.None`, `.Ok(x)`, `.Err(e)` (or `Option<u64>.None`) in expressions.
6. **Signature order:** `pub fn name(a: T, mut b: U) -> R needs { ... } fails { ... } requires ... { ... }` — return type before `needs`/`fails`.
7. **Visibility:** Mark exported items/fields `pub`, internal helpers/fields `priv`. Use free `priv fn` for intra-namespace helpers shared across files. No duplicate `ns.name` within a package.
8. **Derives:** `@derive(Copy, Eq, Show)` etc. (`.clone()` is built-in). No `dyn`, associated types, or generic trait methods.
9. **Closures:** `xs.filter { x => x.ok }`, `v.sort_by { a, b => ... }`, 0-arg `f() { ... }` or `{ => ... }`. Parenthesize closures inside `if`/`while`/`for`/`match` headers.
10. **Loops & recursion:** `for i in 0u64..n`, `for x in xs`, `for x in mut xs`, `for x in move xs`. Stateful loop: `loop (i: u64 = 0u64) { if i >= n { break }; continue(i + 1u64) }`.
11. **Strings:** `"hi $x ${s.len()}"` (`$$` for literal `$`). Use `s.push(t)` or `std.bytes.Bytes` to build strings, and annotate `let sub: view str = s[a..b]` for zero-alloc slicing.
12. **FFI (`extern service`):**
    - Use `std.ffi.CStr` or `[u8]` / `@ptr [u8]` across C/ObjC boundaries.
    - Flat `@repr(C)` struct params: `s: S` -> `const S *`, `mut s: S` -> `S *`, `move s: S` -> `S` by value (`MtlSize`, `NSRange`).
    - `NSError **` out-params: `mut err: Option<ObjcHandle>` where `ObjcHandle` is a non-linear `@derive(Copy) @repr(transparent) pub struct ObjcHandle { priv raw: u64 }`.
    - Declare every symbol, ObjC class, and ObjC selector in `package.blood` `ffi.symbols`.
    - Pin buffers retained by C/Metal past last Blood use (`defer keep(v)`).
13. **Hot-loop performance:**
    - Put `@overflow(wrap)` on hot numeric/SIMD/codec/sampler/dequant functions (release builds keep overflow traps by default).
    - Use integer literals in prover-checked SIMD loops: `while n - i >= 16u64 { ... }`.
    - Avoid `Vec.get`/`slice`/`find`/`filter` and `Map.get`/`lookup` in hot paths (they clone); use `v[i]`/`v.get_view(i)`, `v.view_of()[a..b]`, `m.get_view(k)`/`m.get_view_str(k)`.
14. **Parallel builds & tests:** Pass `--slot <name>` when running concurrent `blood test` or `blood check` invocations to avoid workspace cache lock contention:
    ```sh
    blood test --slot <crate> crates/<dir>/
    ```

---

## 2. Model Constants (`Qwen4-35B-A3B-oQ4e-mtp`)

- `VOCAB_SIZE = 248320`, `HIDDEN_SIZE = 2048`, `HC_COUNT = 4`, `STREAM_WIDTH = 8192`, `HC_LOWRANK = 256`
- `NUM_LAYERS = 40`: `3 GDN + 1 QSA` × 10 (`QSA` at `3, 7, 11, 15, 19, 23, 27, 31, 35, 39`; `PLE` at `layer 1`; `MTP` = 1 QSA+MoE layer on R0)
- `RMS_NORM_EPS = 1e-6f32`; ALL RMSNorm weights are zero-centered (`scale = 1.0 + w`) **EXCEPT** `linear_attn.norm.weight` which is 1-centered (`scale = w`)!
- `GDN`: `HK=16, HV=32, DK=128, DV=128`, `conv_kernel=4`, `qkv_dim=8192` (`2048 Q + 2048 K + 4096 V`), `z_dim=4096`, `b_dim=32`, `a_dim=32`, `total_proj=12352`, state `[B, 32, 128, 128]` FP32, `conv_state [B, 3, 8192]` BF16.
- `QSA`: `HQ=16, HKV=2, D=256`, `GQA=8`, `scale=0.0625`, `ROT=64`, `rope_theta=1e7`, `q_proj=8192` (`4096 Q + 4096 Gate`), `k_proj=512`, `v_proj=512`, `index_qk_proj=640` (`4×128 Q + 1×128 K`), `indexer_budget=2048` (`512` blocks × `4`), `KEEP_RAW_TAIL=64`.
- `MoE`: `256` experts, `top_k=8`, `moe_inter=512`, `gate` BF16 `[256, 2048]`, `switch_mlp` affine Q4 g64, `shared_expert` affine Q8 g128 (`512`), `shared_expert_gate` affine Q8 g64 (`1`).
  - For one to four rows with the GPU shared expert, `qwen4_zinc_route_gu` computes routing and the shared gate/up projection. Then `qwen4_zinc_topk_down` selects experts and projects the shared result. The routed gate/up and down passes keep their pair order. A dense shared gate or an ANE override uses the separate kernels.
  - From 33 to 127 prefill rows, the grouped Q4 down projection reads four output weight rows per SIMD group and reuses them for all tokens routed to that expert. The switch to matrix tiles remains at 128 rows.
- `Quantization`: ONLY 4 GPU affine `(bits, gs)` formats: `(4, 64)`, `(6, 64)`, `(8, 64)`, `(8, 128)` (plus CPU PLE `(4, 32)`). Formula: `w = q * scale + bias` where `weight` is packed little-endian `u32` and `scales`/`biases` are `bf16`.
- R0 can cache 1,152 bytes per vocabulary row for single-row greedy sampling on hosts with at least 8 GiB of recommended GPU working set. The scan computes an upper bound per row. It scores the best estimate in each of 1,024 SIMD groups in Q6 and uses the best positive BF16 score as a threshold. Without a positive seed, every row survives. The last pass evaluates all surviving rows in Q6, breaking ties by token ID. The original weights remain available for other head calls. Deploy the matching shaders and binary together on every rank.
- `KV cache modes`: `0` = BF16 (Layer 39 & MTP), `8` = Q8 g64 (R0/R1), `4` = Q4 g64 (R2), `84` = Asymmetric K8/V4 g64 (R3).
- `Topology F splits`:
  - `10/12/9/9` (current on-disk shards): R1 `[0..11]` (12L + embed + PLE), R2 `[12..20]` (9L), R3 `[21..29]` (9L), R0 `[30..39]` (10L + mixer + lm_head + embed + MTP).
  - `9/13/9/9` (Ethernet Pareto A): R1 `[0..12]`, R2 `[13..21]`, R3 `[22..30]`, R0 `[31..39]`.
  - Live 3-Air mode (R1 offline): R0 (16 GB node, L30..39 + embed + lm_head + MTP) -> R2 (8 GB node, L12..20) -> R3 (8 GB node, L21..29) -> R0!

---

## 3. Shared Cross-Crate Contracts

### `qwen4_config` (`crates/config/`)
- `pub struct ClusterProfile` (mirrors `configs/{wifi,ethernet,three_air_live}.json` including `network`, `transport`, `pipeline`, `ane`, `model`, `sharding`)
- `pub fn load_profile(path: str) -> ClusterProfile needs { std.sys.Fs } fails { ConfigError }`
- `pub fn default_wifi_profile() -> ClusterProfile`, `pub fn default_ethernet_profile() -> ClusterProfile`, `pub fn default_three_air_profile() -> ClusterProfile`
- `pub struct HopEndpoint { pub from_rank: u32, pub to_rank: u32, pub host: str, pub port: u16, pub transport: str }`
- `pub fn build_ring_hops(cfg: ClusterProfile, use_usb4: bool, three_air: bool, swap_r0_r1: bool) -> Vec<HopEndpoint>`

### `qwen4_safetensors` (`crates/safetensors/`)
- `@derive(Copy, Eq, Show) pub enum DType { BF16, F16, F32, U32, I32, U8, I8, I64 }`
- `pub struct TensorInfo { pub name: str, pub dtype: DType, pub ndim: u8, pub shape: [u64; 4], pub data_offset: u64, pub byte_len: u64 }` (where `data_offset` is absolute byte offset from file start = `8 + hdr_len + rel_start`!)
- `pub struct ChunkRange { pub file_offset: u64, pub byte_len: u64 }` (16 KiB page-aligned!)
- `pub struct StageManifest { pub rank: u32, pub topology: str, pub prelude: Vec<u32>, pub coda: Vec<u32>, pub has_embed: bool, pub has_head: bool, pub has_mtp: bool, pub has_ple: bool, pub rmsnorm_ones_centered: bool }`
- `pub struct SafetensorsFile` (holds `mmap_ptr: u64`, `mmap_len: u64`, `file_len: u64`, `tensors: Map<str, TensorInfo>`, `chunks: Vec<ChunkRange>`, `tensor_chunk: Map<str, u32>`)
- `pub fn open_safetensors(path: str, max_chunk_bytes: u64) -> SafetensorsFile needs { std.Unsafe, SafetensorsSys } fails { SafetensorsError }`
- `pub fn close_safetensors(move f: SafetensorsFile) needs { std.Unsafe, SafetensorsSys }`
- `pub fn load_stage_manifest(path: str) -> StageManifest needs { std.sys.Fs } fails { SafetensorsError }`

### `qwen4_metal` (`crates/metal/`)
- `@derive(Copy) @repr(transparent) pub struct ObjcHandle { priv raw: u64 }`
- `@derive(Copy) @repr(C) pub struct MtlSize { pub width: u64, pub height: u64, pub depth: u64 }`
- `@derive(Copy) pub struct BufferRef { pub handle: ObjcHandle, pub offset: u64, pub len: u64 }`
- `pub struct MetalContext` (device, command queue, compiled `Map<str, ObjcHandle>` PSOs, `max_buffer_len`, `recommended_working_set`, `weight_chunks: Vec<ObjcHandle>`)
- `pub fn MetalContext.init(shader_dir: str) -> MetalContext needs { std.Unsafe, std.sys.Fs, MetalSys } fails { MetalError }`
- `pub fn MetalContext.map_weight_chunks(mut ctx: MetalContext, sf: qwen4_safetensors.SafetensorsFile) -> Vec<ObjcHandle> needs { std.Unsafe, MetalSys } fails { MetalError }`
- `pub fn MetalContext.alloc_shared(ctx: MetalContext, bytes: u64) -> GpuBuffer needs { std.Unsafe, MetalSys } fails { MetalError }`
- `CmdBatch` records work on one `MTLCommandBuffer` and switches between compute and blit encoders on demand.
- `CmdBatch.set_bufs(start, refs)` binds consecutive slots in shader argument order. It shares the handle and offset cache with `set_buf`. Binding inline bytes invalidates that slot, and ending the encoder clears all slots.
- `pub fn MetalContext.begin_batch(ctx: MetalContext) -> CmdBatch needs { MetalSys } fails { MetalError }`

### `qwen4_wire` (`crates/wire/`)
- Exact binary parity with `protocol.py` + `fast_wire.c`:
  - `MSG_STEP=1, MSG_RESET=2, MSG_PING=3, MSG_PONG=4, MSG_RESTORE_PREFIX=5, MSG_STEP_BATCH=6, MSG_SPILL_PREFIX=7`
  - `DTYPE_BF16=1, DTYPE_FP32=2, DTYPE_INT32=3, DTYPE_INT8G64=4, DTYPE_WHT5G64=5, DTYPE_WHT6G64=6`
  - `encode_wht6_g64`, `decode_wht6_g64`, `encode_wht5_g64`, `decode_wht5_g64`, `encode_int8_g64`, `decode_int8_g64`
  - `pack_frame_parts`, `unpack_frame`, `tune_tcp_socket(fd, buf_kb, qos)`, `send_frame_vectored`, `recv_frame_exact`, `RingConnPool` (1..4 striped sockets)

### `qwen4_sampler` (`crates/sampler/`)
- `pub struct SampleParams` (`temp, top_k, top_p, min_p, rep_pen, pres_pen, freq_pen, dry_mult, dry_base, dry_allowed_len, rng_seed`)
- `pub fn sample_logits_bf16(logits_bf16: [u16], history: [i32], dry_breakers: [u8], params: SampleParams) -> i32`
- `pub fn sample_logits_bf16_batch(...) -> Vec<i32>`
- `pub fn detect_thinking_loop(tail: [i32]) -> i32`
- `pub fn prompt_lookup_draft(tokens: [i32], min_n: i32, max_n: i32, k_out: i32, mut out: [i32]) -> i32`
- `pub struct AdaptiveKTracker` (EWMA acceptance tracker choosing `K in {1, 2, 3}` + `k_pl=5` single-stream prompt lookup)

### `qwen4_tokenizer` (`crates/tokenizer/`)
- `pub struct Tokenizer` (`load_from_dir(dir: str)`)
- `encode(tok, text: str) -> Vec<i32>`, `decode(tok, ids: [i32]) -> str`, `StreamDecoder` (incremental UTF-8 safe)
- `format_chat_prompt(messages: [ChatMessage], enable_thinking: bool, tools_json: Option<str>) -> str`
- `Qwen4StreamParser` (`feed(text) -> Vec<StreamDelta>`, `finish() -> Vec<StreamDelta>`, splits `reasoning_content`, `content`, `tool_calls`)

### `qwen4_ple` (`crates/ple/`)
- `compute_ple_row_ids(tokens: [i64], hist: [i64; 2]) -> Vec<i64>` (16 row IDs/token, SplitMix64 primes)
- `dequant_q4_g32_row_bf16(src_row: [u8], row_width: u64, mut out_bf16: [u16])` (non-FMA RNE 0-ULP)
- `PleStore`: 16-thread `pread` + `F_NOCACHE` + 64-shard `ShardedLru` 524,288-row BF16 slab cache + chunked slab save/load

### `qwen4_prefix_disk` (`crates/prefix_disk/`)
- `.q4pfx` v1 read/write using `lz4.compress_block_slice` / `lz4.decompress_block_slice` + `std.hash.crc32` + `std.sys.AtomicFile` + `WriteBudgetGuard` (4 GiB/hr rolling cap)

### `qwen4_ane` (`crates/ane/`)
- `AneContext`, `AneLinear` (`in_proj_qkv` / `q_proj` `S=256`), `AneSharedExpert` (fused 4-weight `S=256`), `AneVocabLut4` (4-tier 248,320-vocab argmax + k-means-16 LUT4 + cache file), 2× ping-pong `IOSurface` pool, `std.simd` 8×8 tiled BF16<->FP16 transpose, async worker thread!

---

## 4. Metal Shader Buffer Binding Convention (`shaders/common.h`)

Each `.metal` file starts with `#include "common.h"` (guarded by `#ifndef QWEN4_COMMON_H`). At runtime `qwen4_metal` prepends `shaders/common.h` and strips the `#include` line before calling `newLibraryWithSource:`. Keep file-local helpers `static inline` with unique prefixes (`ql_`, `zn_`, `hc_`, `gdn_`, `qsa_`, `epm_`), and keep kernel names globally unique.
