#!/usr/bin/env bash
# Config-driven controller for the pure-Blood Qwen4-35B-A3B Metal + ANE pipeline ring.
# Supports 4-Air 2.5 GbE + 2x2 USB4 (PP=4 and TP=2 x PP=2) topologies.
# Reads node SSH aliases, LAN/Ethernet/USB4 IPs, and runtime defaults from ./cluster.env.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${CLUSTER_ENV:-$REPO_ROOT/cluster.env}"
PID_DIR="$REPO_ROOT/pids"
BLOOD_BIN="${QWEN4_BLOOD_BIN:-$REPO_ROOT/bin/qwen4-blood}"
mkdir -p "$PID_DIR"

ensure_local_bin() {
  if [ ! -x "$BLOOD_BIN" ]; then
    echo "Building $BLOOD_BIN..." >&2
    mkdir -p "$(dirname "$BLOOD_BIN")"
    (cd "$REPO_ROOT/crates/cli" && "${BLOOD:-$HOME/.blood/bin/blood}" build --release --opt 3 --lto thin -o "$BLOOD_BIN")
  fi
}

if [ "${1:-}" = "config" ]; then
  shift; ensure_local_bin; sub="${1:-compare}"
  if [ "$sub" = "compare" ]; then "$BLOOD_BIN" config compare; else "$BLOOD_BIN" config --profile "$sub"; fi
  exit 0
fi

if [ ! -f "$ENV_FILE" ]; then
  echo "Missing $ENV_FILE. Copy cluster.env.example to cluster.env and fill in your nodes." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

PROFILE="${QWEN4_PROFILE:-${PROFILE:-ethernet}}"
CONFIG_PATH="${QWEN4_CONFIG:-}"
HTTP_PORT="${HTTP_PORT:-8127}"
REMOTE_DIR="${REMOTE_DIR:-\$HOME/qwen4-mlx-ring}"
ALL_HOSTS=("$R0_SSH" "$R1_SSH" "$R2_SSH" "$R3_SSH")
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=8)
ssh_node() { local host="$1"; shift; ssh "${SSH_OPTS[@]}" "$host" "$@"; }

load_profile_shell() {
  local prof="$1" cfg_path="${2:-}"
  ensure_local_bin
  if [ -n "$cfg_path" ]; then eval "$("$BLOOD_BIN" config --config "$cfg_path" --shell)"
  else eval "$("$BLOOD_BIN" config --profile "$prof" --shell)"; fi
  PROFILE="$CFG_PROFILE"
  PARALLELISM="${PARALLELISM:-${CFG_PARALLELISM:-pp4}}"
  USB4_ENABLED="${USB4_ENABLED:-$CFG_USB4_ENABLED}"
  TCP_SLOWSTART="${TCP_SLOWSTART:-$CFG_TCP_SLOWSTART}"
  QWEN4_OS_RESERVE_MB="${QWEN4_OS_RESERVE_MB:-$CFG_OS_RESERVE_MB}"
}

stop_host() {
  local host="$1"
  ssh_node "$host" "
    mkdir -p $REMOTE_DIR/pids
    for r in rank0 rank1 rank2 rank3; do
      pf=\"$REMOTE_DIR/pids/\$r.pid\"
      [ -f \"\$pf\" ] || continue
      pid=\$(cat \"\$pf\")
      if [ -n \"\$pid\" ] && kill -0 \"\$pid\" 2>/dev/null; then
        kill -TERM \"\$pid\" 2>/dev/null || true; sleep 0.4; kill -9 \"\$pid\" 2>/dev/null || true
      fi
      rm -f \"\$pf\"; echo \"[$host] stopped \$r pid \$pid\"
    done"
}

cmd="${1:-status}"
shift || true

case "$cmd" in
  sync)
    for host in "${ALL_HOSTS[@]}"; do
      echo "Syncing pure-Blood sources, shaders, and configs to $host..."
      ssh_node "$host" "mkdir -p $REMOTE_DIR/bin $REMOTE_DIR/pids $REMOTE_DIR/logs"
      rsync -az --delete \
        --exclude '.git' --exclude 'target' --exclude 'bin' --exclude '.blood' \
        --exclude 'weights' --exclude 'shards' --exclude 'hf-raw' --exclude 'pids' \
        --exclude 'logs' --exclude 'cluster.env' --exclude '__pycache__' \
        "$REPO_ROOT/" "$host:$REMOTE_DIR/"
    done
    echo "Sync complete."
    ;;

  build-all|install-all)
    "$0" sync
    pids=()
    for host in "${ALL_HOSTS[@]}"; do
      (
        echo "=== Building native qwen4-blood on $host ==="
        ssh_node "$host" "
          set -euo pipefail
          cd $REMOTE_DIR
          mkdir -p bin
          (cd crates/cli && BLOOD_CPU=apple-m1 \$HOME/.blood/bin/blood build --release --opt 3 --lto thin -o ../../bin/qwen4-blood)
          sudo -n /usr/libexec/ApplicationFirewall/socketfilterfw --add \"\$PWD/bin/qwen4-blood\" --unblockapp \"\$PWD/bin/qwen4-blood\" >/dev/null 2>&1 || true
          echo \"[\$(hostname -s)] BUILD OK: \$(ls -lh bin/qwen4-blood)\"
        "
      ) &
      pids+=($!)
    done
    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    exit "$fail"
    ;;

  start)
    ORIG_ARGS=("$@")
    i=0
    while [ "$i" -lt "${#ORIG_ARGS[@]}" ]; do
      case "${ORIG_ARGS[$i]}" in
        --profile) PROFILE="${ORIG_ARGS[$((i+1))]}"; i=$((i+2)) ;;
        --config)  CONFIG_PATH="${ORIG_ARGS[$((i+1))]}"; i=$((i+2)) ;;
        *) i=$((i+1)) ;;
      esac
    done
    if [ -z "$CONFIG_PATH" ] && [ -f "$REPO_ROOT/configs/$PROFILE.json" ]; then
      CONFIG_PATH="$REPO_ROOT/configs/$PROFILE.json"
    fi
    load_profile_shell "$PROFILE" "$CONFIG_PATH"

    SHARED_OVR=""
    COORD_OVR=""
    WORKER_OVR=""
    DRAFTER_OVR=""
    HAS_TAPS_OVR=0
    for pair in \
      "--wire-mode:${WIRE_MODE:-}" "--tcp-qos:${QWEN4_TCP_QOS:-}" "--ple-cache-rows:${PLE_CACHE_ROWS:-}"; do
      fl="${pair%%:*}"; val="${pair#*:}"
      [ -n "$val" ] && SHARED_OVR="$SHARED_OVR $fl $val"
    done
    for pair in \
      "--draft-lm-head-bits:${DRAFT_LM_HEAD_BITS:-}" "--max-concurrency:${MAX_CONCURRENCY:-}" \
      "--max-ring-inflight:${MAX_RING_INFLIGHT:-}" "--max-active-tokens:${MAX_ACTIVE_TOKENS:-}" \
      "--pipeline-slots:${PIPELINE_SLOTS:-}" "--micro-batch-max:${MICRO_BATCH_MAX:-}" \
      "--prefill-chunk:${PREFILL_CHUNK:-}" "--adaptive-k0-at:${ADAPTIVE_K0_AT:-}" \
      "--default-draft-k:${DEFAULT_DRAFT_K:-}" "--batch-draft-k:${BATCH_DRAFT_K:-}" \
      "--mtp-prime-tail-tokens:${MTP_PRIME_TAIL_TOKENS:-}" "--dflash-dir:${QWEN4_DFLASH_DIR:-}" \
      "--tree-budget:${QWEN4_TREE_BUDGET:-}" "--tree-lag-bias:${QWEN4_TREE_LAG_BIAS:-}" \
      "--mtp-rescore:${QWEN4_MTP_RESCORE:-}" "--mtp-dir:${QWEN4_MTP_DIR:-}" \
      "--mtp-rescore-alpha:${QWEN4_MTP_RESCORE_ALPHA:-}"; do
      fl="${pair%%:*}"; val="${pair#*:}"
      [ -n "$val" ] && COORD_OVR="$COORD_OVR $fl $val"
    done

    while [ "$#" -gt 0 ]; do
      case "$1" in
        --profile|--config) shift 2 ;;
        --http-port) HTTP_PORT="$2"; shift 2 ;;
        --usb4) USB4_ENABLED=1; COORD_OVR="$COORD_OVR --usb4"; shift ;;
        --no-usb4) USB4_ENABLED=0; COORD_OVR="$COORD_OVR --no-usb4"; shift ;;
        --kv-bits) KV_BITS="$2"; R1_KV_BITS="$2"; shift 2 ;;
        --r2-kv-bits) R2_KV_BITS="$2"; shift 2 ;;
        --r3-kv-bits) R3_KV_BITS="$2"; shift 2 ;;
        --ane-decode) QWEN4_ANE_DECODE="$2"; shift 2 ;;
        --dflash-taps) WORKER_OVR="$WORKER_OVR --dflash-taps $2"; HAS_TAPS_OVR=1; shift 2 ;;
        --drafter) DRAFTER_OVR="$2"; COORD_OVR="$COORD_OVR --drafter $2"; shift 2 ;;
        --wire-mode|--tcp-qos|--tcp-buf-kb|--ple-cache-rows|--os-reserve-mb) SHARED_OVR="$SHARED_OVR $1 $2"; shift 2 ;;
        --draft-lm-head-bits|--pipeline-slots|--micro-batch-max|--max-concurrency|--max-ring-inflight|--max-active-tokens|--prefill-chunk|--default-draft-k|--batch-draft-k|--adaptive-k0-at|--mtp-prime-tail-tokens|--dflash-dir|--dflash-block-size|--dflash-head|--tree-budget|--tree-lag-bias|--mtp-rescore|--mtp-dir|--mtp-rescore-alpha)
          COORD_OVR="$COORD_OVR $1 $2"; shift 2 ;;
        --no-mtp|--fast-verify|--no-fast-verify|--swap-r0-r1|--no-swap-r0-r1)
          COORD_OVR="$COORD_OVR $1"; shift ;;
        *) echo "Unknown start flag: $1" >&2; exit 2 ;;
      esac
    done

    if [ "$DRAFTER_OVR" = "dflash2" ] && [ "$HAS_TAPS_OVR" -eq 0 ] && [ -z "${CFG_DFLASH_TAPS:-}" ]; then
      WORKER_OVR="$WORKER_OVR --dflash-taps 20,24,28,32,36"
    elif [ "$DRAFTER_OVR" = "mtp" ] && [ "$HAS_TAPS_OVR" -eq 0 ]; then
      WORKER_OVR="$WORKER_OVR --dflash-taps none"
    fi

    R0_RING="${R0_RING_IP:-$R0_IP}"; R1_RING="${R1_RING_IP:-$R1_IP}"
    R2_RING="${R2_RING_IP:-$R2_IP}"; R3_RING="${R3_RING_IP:-$R3_IP}"
    if [ "$USB4_ENABLED" -eq 1 ]; then
      R1_TO_R2="${R2_USB4_IP:-$R2_RING}"; R3_TO_R0="${R0_USB4_IP:-$R0_RING}"
    else
      R1_TO_R2="$R2_RING"; R3_TO_R0="$R0_RING"
    fi

    echo "Starting 4-node pure-Blood Qwen4-35B-A3B ring [Profile=$PROFILE, split=$CFG_SPLIT, usb4=$USB4_ENABLED, kv=${KV_BITS:-$CFG_R0_KV_BITS}/${R1_KV_BITS:-$CFG_R1_KV_BITS}/${R2_KV_BITS:-$CFG_R2_KV_BITS}/${R3_KV_BITS:-$CFG_R3_KV_BITS}]..."
    echo "  R0=$R0_SSH ($R0_RING) -> R1=$R1_SSH ($R1_RING) -> R2=$R2_SSH ($R1_TO_R2) -> R3=$R3_SSH ($R3_RING) -> R0 ($R3_TO_R0)"

    STAGE_DIR="${STAGE_DIR:-\$HOME/.qwen4-cluster/weights$CFG_STAGE_SUFFIX}"
    CFG_SEL="--profile $PROFILE"
    [ -n "$CONFIG_PATH" ] && CFG_SEL="--config ${CONFIG_PATH#$REPO_ROOT/}"
    R0_KV_OVR="${KV_BITS:+--kv-bits $KV_BITS}"; R1_KV_OVR="${R1_KV_BITS:+--kv-bits $R1_KV_BITS}"
    R2_KV_OVR="${R2_KV_BITS:+--kv-bits $R2_KV_BITS}"; R3_KV_OVR="${R3_KV_BITS:+--kv-bits $R3_KV_BITS}"
    ANE_PRE_OVR="${QWEN4_ANE:+--ane $QWEN4_ANE}"; ANE_DEC_OVR="${QWEN4_ANE_DECODE:+--ane-decode $QWEN4_ANE_DECODE}"

    WORKER_COMMON="bin/qwen4-blood worker $CFG_SEL --stage-dir $STAGE_DIR --shaders-dir shaders$SHARED_OVR$WORKER_OVR"
    COORD_COMMON="bin/qwen4-blood coordinator $CFG_SEL --stage-dir $STAGE_DIR --shaders-dir shaders --rank1-host listen --rank1-port 19201 --r3-port 19204 --http-port $HTTP_PORT$SHARED_OVR$COORD_OVR $R0_KV_OVR $ANE_PRE_OVR"

    HOSTS=("$R0_SSH" "$R3_SSH" "$R2_SSH" "$R1_SSH")
    RANKS=(rank0 rank3 rank2 rank1)
    if [ "$PARALLELISM" = "tp2_pp2" ]; then
      echo "  [TP=2 x PP=2] Stage 0: R1=$R1_SSH <-> R2=$R2_SSH (USB4 $R1_TO_R2) | Stage 1: R0=$R0_SSH <-> R3=$R3_SSH (USB4 ${R3_USB4_IP:-10.10.20.13}) | Ring: R0 -> R1 -> R0 ($R0_RING)"
      HOSTS=("$R3_SSH" "$R2_SSH" "$R0_SSH" "$R1_SSH")
      RANKS=(rank3 rank2 rank0 rank1)
      CMDS=(
        "$WORKER_COMMON --rank 3 $R3_KV_OVR --ane off --ane-decode off"
        "$WORKER_COMMON --rank 2 $R2_KV_OVR --ane off --ane-decode off"
        "$COORD_COMMON $ANE_DEC_OVR"
        "$WORKER_COMMON --rank 1 --upstream-host $R0_RING --port 19201 --next-host $R0_RING --next-port 19204 $R1_KV_OVR $ANE_PRE_OVR"
      )
    else
      CMDS=(
        "$COORD_COMMON --ane-decode ${QWEN4_R0_ANE_DECODE:-off}"
        "$WORKER_COMMON --rank 3 --port 19203 --next-host $R3_TO_R0 --next-port 19204 $R3_KV_OVR --ane off --ane-decode off"
        "$WORKER_COMMON --rank 2 --port 19202 --next-host $R3_RING --next-port 19203 $R2_KV_OVR --ane off --ane-decode off"
        "$WORKER_COMMON --rank 1 --upstream-host $R0_RING --port 19201 --next-host $R1_TO_R2 --next-port 19202 $R1_KV_OVR $ANE_PRE_OVR $ANE_DEC_OVR"
      )
    fi

    SLOWSTART_CMD=""
    [ "$TCP_SLOWSTART" -gt 0 ] && SLOWSTART_CMD="sudo -n sysctl -w net.inet.tcp.local_slowstart_flightsize=$TCP_SLOWSTART >/dev/null 2>&1 || true;"
    GDN_ENV_CMD=""
    for v in QWEN4_GDN_SSM_INT8 QWEN4_GDN_SSM_FP16 QWEN4_GDN_SSM_FP32 QWEN4_WAVE_TRACE \
      QWEN4_DF2_D2_BEAM2 QWEN4_DF2_D2_PREFIX QWEN4_DF2_K4_RATIO QWEN4_DF2_K4_MODE QWEN4_DF2_D3_RESCUE_RATIO \
      QWEN4_DF2_ALPHA_D1 QWEN4_DF2_ALPHA_D2 QWEN4_DF2_ALPHA_D3 QWEN4_DF2_LINEAR_BLEND \
      QWEN4_DF2_MASS_LAMBDA_D2 QWEN4_DF2_MASS_LAMBDA_D3 QWEN4_DF2_MID_LRU \
      QWEN4_DF2_TAU QWEN4_DF2_BETA0 QWEN4_DF2_BETA_DEEP QWEN4_DF2_GAMMA QWEN4_DF2_UNIFIED_MASS; do
      [ -n "${!v:-}" ] && GDN_ENV_CMD="$GDN_ENV_CMD export $v='${!v}';"
    done

    for i in "${!HOSTS[@]}"; do
      host="${HOSTS[$i]}"
      rank="${RANKS[$i]}"
      cmd_args="${CMDS[$i]}"
      WIRED_CMD="RAM_MB=\$(( \$(sysctl -n hw.memsize) / 1048576 )); RES_MB=$QWEN4_OS_RESERVE_MB; [ \"\$RAM_MB\" -gt 8192 ] && [ \"\$RES_MB\" -lt 2048 ] && RES_MB=2048; W_MB=\$(( RAM_MB - RES_MB )); [ \"\$W_MB\" -lt 2048 ] && W_MB=2048; if sudo -n sysctl -w iogpu.wired_limit_mb=\$W_MB >/dev/null 2>&1; then ACTUAL_W=\$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo ?); echo \"[$rank] iogpu.wired_limit_mb=\$ACTUAL_W (requested=\$W_MB, RAM=\$RAM_MB MiB)\"; fi;"
      nohup ssh -n "${SSH_OPTS[@]}" -o ServerAliveInterval=30 -o ServerAliveCountMax=6 "$host" \
        "{ cd $REMOTE_DIR && mkdir -p pids logs; echo \$\$ > pids/$rank.pid; sudo -n renice -n -10 \$\$ >/dev/null 2>&1 || true; $SLOWSTART_CMD $WIRED_CMD $GDN_ENV_CMD exec caffeinate -i -s ./$cmd_args; } > $REMOTE_DIR/logs/$rank.log 2>&1" \
        >/dev/null 2>&1 < /dev/null &
      echo $! > "$PID_DIR/ssh_$rank.pid"
      printf "[%-10s %s] ssh_pid=%s\n" "$host" "$rank" "$!"
    done
    echo "All 4 nodes launched. Health endpoint: http://$R0_IP:$HTTP_PORT/health"
    ;;

  stop)
    for r in rank0 rank1 rank2 rank3; do
      pf="$PID_DIR/ssh_$r.pid"
      if [ -f "$pf" ]; then
        p=$(cat "$pf")
        [ -n "$p" ] && kill "$p" 2>/dev/null || true
        rm -f "$pf"
      fi
    done
    for host in "${ALL_HOSTS[@]}"; do stop_host "$host"; done
    ;;

  restart)
    "$0" stop
    "$0" start "$@"
    ;;

  status)
    for i in 0 1 2 3; do
      h="${ALL_HOSTS[$i]}"
      r="rank$i"
      echo "=== $h ($r) ==="
      ssh_node "$h" "
        if [ -f $REMOTE_DIR/pids/$r.pid ]; then
          p=\$(cat $REMOTE_DIR/pids/$r.pid)
          ps -o pid,pcpu,pmem,rss,etime,comm -p \"\$p\" 2>/dev/null || echo \"dead pid \$p\"
        else
          echo \"no pidfile\"
        fi
        tail -n 6 $REMOTE_DIR/logs/$r.log 2>/dev/null || true
      "
    done
    echo "=== /health ($R0_IP:$HTTP_PORT) ==="
    curl -sS --max-time 6 "http://$R0_IP:$HTTP_PORT/health" || echo "not ready yet"
    echo ""
    ;;

  health)
    curl -sS --max-time 8 "http://$R0_IP:$HTTP_PORT/health"
    echo ""
    ;;

  *)
    echo "Usage: $0 {sync|build-all|start [--profile usb4_2x2|ethernet] [--usb4] [--config configs/pp4_split_c8_df2.json|configs/tp2_pp2_c8_df2.json] [--prefill-chunk N] [--pipeline-slots N] [--micro-batch-max N]|stop|restart|status|health|config [usb4_2x2|ethernet|compare]}"
    exit 1
    ;;
esac
