#!/usr/bin/env bash
# 4x 2.5 GbE Switch + 2x2 40 Gb/s USB4 (Pairing 1: R1<->R2 & R3<->R0) bring-up check.
# Reads R0_HOST..R3_HOST and optional ETH_R0..ETH_R3 / USB4_* IPs from cluster.env or env.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -f "$ROOT/cluster.env" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/cluster.env"
fi

R0_HOST="${R0_HOST:-rank0}"
R1_HOST="${R1_HOST:-rank1}"
R2_HOST="${R2_HOST:-rank2}"
R3_HOST="${R3_HOST:-rank3}"

ETH_R0="${ETH_R0:-10.10.10.10}"
ETH_R1="${ETH_R1:-10.10.10.11}"
ETH_R2="${ETH_R2:-10.10.10.12}"
ETH_R3="${ETH_R3:-10.10.10.13}"

# Pairing 1 USB4 Thunderbolt Bridge subnets (8192-wide activation hops):
#   R1 -> R2 on 10.10.21.11 -> 10.10.21.12
#   R3 -> R0 on 10.10.20.13 -> 10.10.20.10
USB4_R1_TO_R2_DST="${USB4_R1_TO_R2_DST:-10.10.21.12}"
USB4_R3_TO_R0_DST="${USB4_R3_TO_R0_DST:-10.10.20.10}"

STAGE_DIR_SUFFIX="${STAGE_DIR_SUFFIX:--8-10-11-11}"
HOSTS=("$R0_HOST" "$R1_HOST" "$R2_HOST" "$R3_HOST")

echo "=== 1. Check 2.5 GbE link speed, USB4 bridge, sysctl maxsockbuf, and 8/10/11/11 shard ==="
for idx in 0 1 2 3; do
  h="${HOSTS[$idx]}"
  echo "--- Rank $idx ($h) ---"
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" 'bash -lc "
    echo -n \"  maxsockbuf: \"; sysctl -n kern.ipc.maxsockbuf 2>/dev/null || true
    echo \"  2.5GbE/USB4 interfaces:\"
    ifconfig | awk '\''/^[a-z0-9]+:/{iface=\$1} /media:/{m=\$0} /inet 10\.10\./{print \"    \" iface \" \" \$2 \" |\" m}'\''
    if [ -d \"\$HOME/.qwen4-cluster/weights'"$STAGE_DIR_SUFFIX"'\" ]; then
      echo \"  shard: OK (~/.qwen4-cluster/weights'"$STAGE_DIR_SUFFIX"')\"
    else
      echo \"  shard: MISSING (~/.qwen4-cluster/weights'"$STAGE_DIR_SUFFIX"')\"
    fi
  "' || echo "  [UNREACHABLE] $h"
done

echo ""
echo "=== 2. Check Pairing 1 Ring Hop Latency (ping -c 5 -i 0.1) ==="
check_hop() {
  local label="$1" src_host="$2" dst_ip="$3"
  echo -n "  $label ($src_host -> $dst_ip): "
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$src_host" \
    "ping -c 5 -i 0.1 -W 500 '$dst_ip' 2>&1 | tail -n 1" || echo "FAILED"
}

check_hop "R0->R1 [2.5GbE tokens]" "$R0_HOST" "$ETH_R1"
check_hop "R1->R2 [40G USB4 h8192]" "$R1_HOST" "$USB4_R1_TO_R2_DST"
check_hop "R2->R3 [2.5GbE h8192] " "$R2_HOST" "$ETH_R3"
check_hop "R3->R0 [40G USB4 h8192]" "$R3_HOST" "$USB4_R3_TO_R0_DST"

echo ""
echo "Next steps once all 4 hops are <0.5 ms and 2500Base-T / USB4 links are up:"
echo "  1) Shard balanced 9/13/9/9 split: qwen4-blood shard --src <ckpt> --out <dir> --profile usb4_2x2"
echo "  2) Pack affine24 on 8 GB ranks:   qwen4-blood pack-affine24 <src/rankN_weights.safetensors> <dst/rankN_weights.safetensors>"
echo "  3) Launch with profile usb4_2x2:  qwen4-blood coordinator --profile usb4_2x2 --usb4 ..."
