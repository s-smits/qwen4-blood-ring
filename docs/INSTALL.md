# Installation & Cluster Setup Guide

This guide walks through setting up a 4-node Apple Silicon Pure-Blood + Metal 3.1 + ANE ring for `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` from scratch.

## 1. Hardware & OS Requirements

- **4 Apple Silicon Macs** (tested on M1 MacBook Airs; works on M1/M2/M3/M4):
  - **Rank 0 (`16 GB+` RAM, `>= 10 GB` free disk):** Coordinator HTTP API, coda layers (`30–39` in `10/12/9/9` or `10/14/8/8`, `31–39` in `9/13/9/9`), `lm_head`, MTP head.
  - **Rank 1 (`16 GB+` RAM, `>= 60 GB` free disk during sharding, `~22 GB` steady-state):** Prelude layers (`0–11` in `10/12/9/9`, `0–12` in `9/13/9/9`) + `11.9 GiB` SSD-mmap PLE table.
  - **Rank 2 (`8 GB+` RAM, `>= 6 GB` free disk):** Middle layers (`12–20` in `10/12/9/9`; 2 QSA layers, `kv4`).
  - **Rank 3 (`8 GB+` RAM, `>= 6 GB` free disk):** Middle layers (`21–29` in `10/12/9/9` with `kv84` K8/V4; 2 QSA layers).
- **macOS 15+** with Xcode Command Line Tools, the Blood toolchain (`~/.blood/bin/blood`), and `git` / `rsync`. Zero Python, C, or Objective-C runtime dependencies.
- **Network:** Any flat LAN. On 2.4 GHz `20 MHz` Wi-Fi, `wht644` / `wht665` keeps activations compact; moving to 2.5 GbE switched Ethernet + 2×2 40 Gb/s USB4 drops wire RTT under `1 ms` and uses `--wire-mode raw` (lossless BF16).

> If all four nodes have `16 GB` RAM, you can run `--custom-split 10,10,10,10` in `qwen4-blood shard` and `--kv-bits 0` (`bf16` KV) on all ranks.

## 2. Passwordless SSH & Power Settings

Enable Remote Login (`System Settings -> General -> Sharing -> Remote Login`) on all 4 Macs, and add passwordless SSH keys and aliases in `~/.ssh/config` on your control machine (and on Rank 1 so `distribute_shards.sh` can push shards directly):

```sshconfig
Host node0
  HostName 198.51.100.10
  User youruser

Host node1
  HostName 198.51.100.11
  User youruser

Host node2
  HostName 198.51.100.12
  User youruser

Host node3
  HostName 198.51.100.13
  User youruser
```

Prevent headless laptops from sleeping on AC power (run on each node):

```bash
sudo pmset -a disablesleep 1
```

## 3. Configure `cluster.env` & Build `qwen4-blood`

On your control machine (or Rank 0):

```bash
cp cluster.env.example cluster.env
# Edit cluster.env with your SSH aliases (R0_SSH..R3_SSH) and LAN IPs (R0_IP..R3_IP)
```

Sync the repo and build the native Apple Silicon `bin/qwen4-blood` binary on all nodes:

```bash
./scripts/cluster_ctl.sh build-all
```

## 4. Download & Shard the Checkpoint

Run sharding on **Rank 1** (the node with the most free SSD space) so the `11.92 GiB` PLE table stays local and never crosses Wi-Fi:

```bash
ssh node1
cd ~/qwen4-blood-ring

# Stream-shard into Topology F 10/12/9/9 (or --profile ethernet for 9/13/9/9; drops 0.83 GiB vision tower)
./bin/qwen4-blood shard \
  --src ./hf-raw \
  --out ./shards \
  --profile wifi

# Optional lossless Q4 expert affine24 packing on 8 GB nodes (saves 108 MiB/worker, 0 bit diffs)
./bin/qwen4-blood pack-affine24 ./shards/stage-2/rank2_weights.safetensors ./shards/stage-2/rank2_compact.safetensors

# Copy cluster.env to Rank 1 if not present, then push stage-0, stage-2, stage-3
./scripts/distribute_shards.sh ./shards
```

## 5. Wi-Fi Tuning (Disable Passive macOS AWDL)

On Wi-Fi, macOS AirDrop, Handoff, and Universal Control periodically enable AWDL (`awdl0`), hopping the Broadcom radio off-channel to 5 GHz channel 44. On 2.4 GHz Wi-Fi this caused `20%` packet loss and dropped ring throughput from `53.5 tok/s` to `30.0 tok/s`.

Disable it cleanly via passive preferences (reversible via `enable-awdl`):

```bash
./scripts/cluster_ctl.sh disable-awdl
```

Verify that every node reports `AWDL Enabled: No` and `Channel Sequence: n/a` in `sudo wdutil info`.

> **Do not** run a 1-second `ifconfig awdl0 down` polling loop. Actively bringing `awdl0` down fights macOS `airportd` and regressed throughput by `-7.3 tok/s` (`+38 ms` ring latency).

## 6. Start, Verify, and Monitor

```bash
# Start all 4 nodes with locked defaults
# (wht665, CONNS=4, WMM VO, 2048 KB buffers, Zinc MoE, kv8/kv8/kv4/kv8, 3-bit draft head)
./scripts/cluster_ctl.sh start

# Wait ~15-25s for Metal warmup, then verify health and ring ping latency
./scripts/cluster_ctl.sh status
./scripts/cluster_ctl.sh health
```

Attach the native live cluster watcher from any terminal:

```bash
./bin/qwen4-blood watch --url http://<RANK0_IP>:8127
```

Running on 2.5 GbE Ethernet (+ optional 2×2 USB4)? Pass `--profile ethernet` (and `--usb4` when USB4 hops are connected) to use lossless `--wire-mode raw`:

```bash
./scripts/cluster_ctl.sh restart --profile ethernet --usb4
```

Stop the cluster cleanly at any time:

```bash
./scripts/cluster_ctl.sh stop
```
