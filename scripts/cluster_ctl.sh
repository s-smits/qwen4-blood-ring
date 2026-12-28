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
  shift
  ensure_local_bin
  sub="${1:-compare}"
  if [ "$sub" = "compare" ]; then
    "$BLOOD_BIN" config compare
  else
    "$BLOOD_BIN" config --profile "$sub"
  fi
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

ssh_node() {
  local host="$1"; shift
  ssh "${SSH_OPTS[@]}" "$host" "$@"
}

load_profile_defaults() {
  local prof="$1" cfg_path="${2:-}"
  ensure_local_bin
  if [ -n "$cfg_path" ]; then
    eval "$("$BLOOD_BIN" config --config "$cfg_path" --shell)"
  else
    eval "$("$BLOOD_BIN" config --profile "$prof" --shell)"
  fi
  PROFILE="$CFG_PROFILE"
  TOPOLOGY="${TOPOLOGY:-$CFG_TOPOLOGY}"
  PARALLELISM="${PARALLELISM:-${CFG_PARALLELISM:-pp4}}"
  WIRE_MODE="${WIRE_MODE:-$CFG_WIRE_MODE}"
  KV_BITS="${KV_BITS:-$CFG_R0_KV_BITS}"
  R1_KV_BITS="${R1_KV_BITS:-$CFG_R1_KV_BITS}"
  R2_KV_BITS="${R2_KV_BITS:-$CFG_R2_KV_BITS}"
  R3_KV_BITS="${R3_KV_BITS:-$CFG_R3_KV_BITS}"
  DRAFT_LM_HEAD_BITS="${DRAFT_LM_HEAD_BITS:-$CFG_DRAFT_LM_HEAD_BITS}"
  MAX_CONCURRENCY="${MAX_CONCURRENCY:-$CFG_MAX_CONCURRENCY}"
  MAX_RING_INFLIGHT="${MAX_RING_INFLIGHT:-$CFG_MAX_RING_INFLIGHT}"
  MAX_ACTIVE_TOKENS="${MAX_ACTIVE_TOKENS:-$CFG_MAX_ACTIVE_TOKENS}"
  PIPELINE_SLOTS="${PIPELINE_SLOTS:-$CFG_PIPELINE_SLOTS}"
  MICRO_BATCH_MAX="${MICRO_BATCH_MAX:-$CFG_MICRO_BATCH_MAX}"
  ADAPTIVE_K0_AT="${ADAPTIVE_K0_AT:-$CFG_ADAPTIVE_K0_AT}"
  BATCH_DRAFT_K="${BATCH_DRAFT_K:-$CFG_BATCH_DRAFT_K}"
  PREFILL_CHUNK="${PREFILL_CHUNK:-$CFG_PREFILL_CHUNK}"
  DEFAULT_DRAFT_K="${DEFAULT_DRAFT_K:-$CFG_DEFAULT_DRAFT_K}"
  MTP_PRIME_TAIL_TOKENS="${MTP_PRIME_TAIL_TOKENS:-$CFG_MTP_PRIME_TAIL_TOKENS}"
  FAST_VERIFY="${FAST_VERIFY:-$CFG_FAST_VERIFY}"
  PLE_INTERLEAVED="${PLE_INTERLEAVED:-$CFG_PLE_INTERLEAVED}"
  PLE_CACHE_ROWS="${PLE_CACHE_ROWS:-$CFG_PLE_CACHE_ROWS}"
  QWEN4_TCP_CONNS="${QWEN4_TCP_CONNS:-$CFG_TCP_CONNS}"
  QWEN4_TCP_QOS="${QWEN4_TCP_QOS:-$CFG_TCP_QOS}"
  QWEN4_TCP_BUF_KB="${QWEN4_TCP_BUF_KB:-$CFG_TCP_BUF_KB}"
  TCP_SLOWSTART="${TCP_SLOWSTART:-$CFG_TCP_SLOWSTART}"
  QWEN4_ANE="${QWEN4_ANE:-$CFG_ANE_MODE}"
  QWEN4_ANE_DECODE="${QWEN4_ANE_DECODE:-$CFG_ANE_DECODE_MODE}"
  QWEN4_OS_RESERVE_MB="${QWEN4_OS_RESERVE_MB:-$CFG_OS_RESERVE_MB}"
  USB4_ENABLED="${USB4_ENABLED:-$CFG_USB4_ENABLED}"
  DRAFTER_CFG="${CFG_DRAFTER:-}"
  DFLASH_DIR_CFG="${CFG_DFLASH_DIR:-}"
  DFLASH_BLOCK_SIZE_CFG="${CFG_DFLASH_BLOCK_SIZE:-}"
  DFLASH_HEAD_CFG="${CFG_DFLASH_HEAD:-}"
  DFLASH_TAPS_CFG="${CFG_DFLASH_TAPS:-}"
}

stop_host() {
  local host="$1"
  ssh_node "$host" "
    mkdir -p $REMOTE_DIR/pids
    for r in rank0 rank1 rank2 rank3; do
      pf=\"$REMOTE_DIR/pids/\$r.pid\"
      if [ -f \"\$pf\" ]; then
        pid=\$(cat \"\$pf\")
        if [ -n \"\$pid\" ] && kill -0 \"\$pid\" 2>/dev/null; then
          kill -TERM \"\$pid\" 2>/dev/null || true
          sleep 0.4
          kill -9 \"\$pid\" 2>/dev/null || true
        fi
        rm -f \"\$pf\"
        echo \"[$host] stopped \$r pid \$pid\"
      fi
    done
  "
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
    load_profile_defaults "$PROFILE" "$CONFIG_PATH"

    NO_MTP=0
    DRAFTER="${DRAFTER_CFG:-}"
    DFLASH_DIR="${DFLASH_DIR_CFG:-}"
    DFLASH_BLOCK_SIZE="${DFLASH_BLOCK_SIZE_CFG:-}"
    DFLASH_HEAD="${DFLASH_HEAD_CFG:-}"
    DFLASH_TAPS="${DFLASH_TAPS_CFG:-}"
    [ "$DRAFTER" = "mtp" ] && DRAFTER=""
    EXPLICIT_DEFAULT_K=0
    EXPLICIT_BATCH_K=0
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --profile|--config) shift 2 ;;
        --wire-mode) WIRE_MODE="$2"; shift 2 ;;
        --kv-bits) KV_BITS="$2"; R1_KV_BITS="$2"; shift 2 ;;
        --r2-kv-bits) R2_KV_BITS="$2"; shift 2 ;;
        --r3-kv-bits) R3_KV_BITS="$2"; shift 2 ;;
        --draft-lm-head-bits) DRAFT_LM_HEAD_BITS="$2"; shift 2 ;;
        --pipeline-slots) PIPELINE_SLOTS="$2"; shift 2 ;;
        --micro-batch-max) MICRO_BATCH_MAX="$2"; shift 2 ;;
        --max-concurrency) MAX_CONCURRENCY="$2"; shift 2 ;;
        --max-ring-inflight) MAX_RING_INFLIGHT="$2"; shift 2 ;;
        --prefill-chunk) PREFILL_CHUNK="$2"; shift 2 ;;
        --default-draft-k) DEFAULT_DRAFT_K="$2"; EXPLICIT_DEFAULT_K=1; shift 2 ;;
        --batch-draft-k) BATCH_DRAFT_K="$2"; EXPLICIT_BATCH_K=1; shift 2 ;;
        --mtp-prime-tail-tokens) MTP_PRIME_TAIL_TOKENS="$2"; shift 2 ;;
        --ane-decode) QWEN4_ANE_DECODE="$2"; shift 2 ;;
        --drafter) DRAFTER="$2"; shift 2 ;;
        --dflash-dir) DFLASH_DIR="$2"; shift 2 ;;
        --dflash-block-size) DFLASH_BLOCK_SIZE="$2"; shift 2 ;;
        --dflash-head) DFLASH_HEAD="$2"; shift 2 ;;
        --dflash-taps) DFLASH_TAPS="$2"; shift 2 ;;
        --http-port) HTTP_PORT="$2"; shift 2 ;;
        --usb4) USB4_ENABLED=1; shift ;;
        --no-mtp) NO_MTP=1; shift ;;
        *) echo "Unknown start flag: $1" >&2; exit 2 ;;
      esac
    done

    EXTRA_COORD=""
    EXTRA_WORKER=""
    [ "$FAST_VERIFY" -eq 1 ] && EXTRA_COORD="$EXTRA_COORD --fast-verify" || EXTRA_COORD="$EXTRA_COORD --no-fast-verify"
    [ "$NO_MTP" -eq 1 ] && EXTRA_COORD="$EXTRA_COORD --no-mtp"
    [ "$USB4_ENABLED" -eq 1 ] && EXTRA_COORD="$EXTRA_COORD --usb4"
    if [ -n "$DRAFTER" ]; then
      EXTRA_COORD="$EXTRA_COORD --drafter $DRAFTER"
      if [ "$DRAFTER" = "dflash2" ] && [ -z "$DFLASH_DIR" ]; then
        DFLASH_DIR="${QWEN4_DFLASH_DIR:-\$HOME/.qwen4-cluster/dflash2-radixark-mixed}"
      fi
      [ -n "$DFLASH_DIR" ] && EXTRA_COORD="$EXTRA_COORD --dflash-dir $DFLASH_DIR"
      [ -n "$DFLASH_BLOCK_SIZE" ] && EXTRA_COORD="$EXTRA_COORD --dflash-block-size $DFLASH_BLOCK_SIZE"
      [ -n "$DFLASH_HEAD" ] && EXTRA_COORD="$EXTRA_COORD --dflash-head $DFLASH_HEAD"
      if [ "$DRAFTER" = "dflash2" ] && [ -n "$DFLASH_BLOCK_SIZE" ] && [ "$DFLASH_BLOCK_SIZE" -gt 1 ]; then
        [ "$EXPLICIT_DEFAULT_K" -eq 0 ] && DEFAULT_DRAFT_K=$((DFLASH_BLOCK_SIZE - 1))
        [ "$EXPLICIT_BATCH_K" -eq 0 ] && BATCH_DRAFT_K=$((DFLASH_BLOCK_SIZE - 1))
      fi
      if [ "$DRAFTER" = "dflash2" ] && [ -z "$DFLASH_TAPS" ]; then
        DFLASH_TAPS="20,24,28,32,36"
      fi
    fi
    [ -n "$DFLASH_TAPS" ] && EXTRA_WORKER="$EXTRA_WORKER --dflash-taps $DFLASH_TAPS"
    EXTRA_COORD="$EXTRA_COORD --micro-batch-max $MICRO_BATCH_MAX --pipeline-slots $PIPELINE_SLOTS --adaptive-k0-at $ADAPTIVE_K0_AT --batch-draft-k $BATCH_DRAFT_K --prefill-chunk $PREFILL_CHUNK --default-draft-k $DEFAULT_DRAFT_K --mtp-prime-tail-tokens $MTP_PRIME_TAIL_TOKENS --wire-mode $WIRE_MODE --tcp-conns $QWEN4_TCP_CONNS --tcp-qos $QWEN4_TCP_QOS"

    PLE_FLAGS="--no-ple-interleaved"
    [ "$PLE_INTERLEAVED" -eq 1 ] && PLE_FLAGS="--ple-interleaved --ple-cache-rows $PLE_CACHE_ROWS"

    R0_RING="${R0_RING_IP:-$R0_IP}"
    R1_RING="${R1_RING_IP:-$R1_IP}"
    R2_RING="${R2_RING_IP:-$R2_IP}"
    R3_RING="${R3_RING_IP:-$R3_IP}"
    if [ "$USB4_ENABLED" -eq 1 ]; then
      R1_TO_R2="${R2_USB4_IP:-$R2_RING}"
      R3_TO_R0="${R0_USB4_IP:-$R0_RING}"
    else
      R1_TO_R2="$R2_RING"
      R3_TO_R0="$R0_RING"
    fi

    echo "Starting 4-node pure-Blood Qwen4-35B-A3B ring [Profile=$PROFILE, split=$CFG_SPLIT, wire=$WIRE_MODE, conns=$QWEN4_TCP_CONNS, qos=$QWEN4_TCP_QOS, usb4=$USB4_ENABLED, slots=${PIPELINE_SLOTS}xB${MICRO_BATCH_MAX}, chunk=$PREFILL_CHUNK, kv=$KV_BITS/$R1_KV_BITS/$R2_KV_BITS/$R3_KV_BITS]..."
    echo "  R0=$R0_SSH ($R0_RING) -> R1=$R1_SSH ($R1_RING) -> R2=$R2_SSH ($R1_TO_R2) -> R3=$R3_SSH ($R3_RING) -> R0 ($R3_TO_R0)"

    STAGE_DIR="${STAGE_DIR:-\$HOME/.qwen4-cluster/weights$CFG_STAGE_SUFFIX}"
    CFG_SEL="--profile $PROFILE"
    if [ -n "$CONFIG_PATH" ]; then
      CFG_REL="${CONFIG_PATH#$REPO_ROOT/}"
      CFG_SEL="--config $CFG_REL"
    fi
    WORKER_COMMON="bin/qwen4-blood worker $CFG_SEL --stage-dir $STAGE_DIR --shaders-dir shaders --wire-mode $WIRE_MODE --tcp-conns $QWEN4_TCP_CONNS --tcp-qos $QWEN4_TCP_QOS$EXTRA_WORKER"
    HOSTS=("$R0_SSH" "$R3_SSH" "$R2_SSH" "$R1_SSH")
    RANKS=(rank0 rank3 rank2 rank1)
    if [ "$PARALLELISM" = "tp2_pp2" ]; then
      echo "  [TP=2 x PP=2] Stage 0: R1=$R1_SSH <-> R2=$R2_SSH (USB4 $R1_TO_R2) | Stage 1: R0=$R0_SSH <-> R3=$R3_SSH (USB4 ${R3_USB4_IP:-10.10.20.13}) | Ring: R0 -> R1 -> R0 ($R0_RING)"
      HOSTS=("$R3_SSH" "$R2_SSH" "$R0_SSH" "$R1_SSH")
      RANKS=(rank3 rank2 rank0 rank1)
      CMDS=(
        "$WORKER_COMMON --rank 3 --kv-bits $R3_KV_BITS --ane off --ane-decode off"
        "$WORKER_COMMON --rank 2 --kv-bits $R2_KV_BITS --ane off --ane-decode off"
        "bin/qwen4-blood coordinator $CFG_SEL --stage-dir $STAGE_DIR --shaders-dir shaders --rank1-host listen --rank1-port 19201 --r3-port 19204 --http-port $HTTP_PORT --max-concurrency $MAX_CONCURRENCY --max-ring-inflight $MAX_RING_INFLIGHT --max-active-tokens $MAX_ACTIVE_TOKENS --draft-lm-head-bits $DRAFT_LM_HEAD_BITS --kv-bits $KV_BITS --ane $QWEN4_ANE --ane-decode $QWEN4_ANE_DECODE $PLE_FLAGS$EXTRA_COORD"
        "$WORKER_COMMON --rank 1 --upstream-host $R0_RING --port 19201 --next-host $R0_RING --next-port 19204 --kv-bits $R1_KV_BITS --ane $QWEN4_ANE $PLE_FLAGS"
      )
    else
      CMDS=(
        "bin/qwen4-blood coordinator $CFG_SEL --stage-dir $STAGE_DIR --shaders-dir shaders --rank1-host listen --rank1-port 19201 --r3-port 19204 --http-port $HTTP_PORT --max-concurrency $MAX_CONCURRENCY --max-ring-inflight $MAX_RING_INFLIGHT --max-active-tokens $MAX_ACTIVE_TOKENS --draft-lm-head-bits $DRAFT_LM_HEAD_BITS --kv-bits $KV_BITS --ane $QWEN4_ANE --ane-decode ${QWEN4_R0_ANE_DECODE:-off} $PLE_FLAGS$EXTRA_COORD"
        "$WORKER_COMMON --rank 3 --port 19203 --next-host $R3_TO_R0 --next-port 19204 --kv-bits $R3_KV_BITS --ane off --ane-decode off"
        "$WORKER_COMMON --rank 2 --port 19202 --next-host $R3_RING --next-port 19203 --kv-bits $R2_KV_BITS --ane off --ane-decode off"
        "$WORKER_COMMON --rank 1 --upstream-host $R0_RING --port 19201 --next-host $R1_TO_R2 --next-port 19202 --kv-bits $R1_KV_BITS --ane $QWEN4_ANE --ane-decode $QWEN4_ANE_DECODE $PLE_FLAGS"
      )
    fi

    SLOWSTART_CMD=""
    [ "$TCP_SLOWSTART" -gt 0 ] && SLOWSTART_CMD="sudo -n sysctl -w net.inet.tcp.local_slowstart_flightsize=$TCP_SLOWSTART >/dev/null 2>&1 || true;"
    GDN_ENV_CMD=""
    [ -n "${QWEN4_GDN_SSM_INT8:-}" ] && GDN_ENV_CMD="$GDN_ENV_CMD export QWEN4_GDN_SSM_INT8='$QWEN4_GDN_SSM_INT8';"
    [ -n "${QWEN4_GDN_SSM_FP16:-}" ] && GDN_ENV_CMD="$GDN_ENV_CMD export QWEN4_GDN_SSM_FP16='$QWEN4_GDN_SSM_FP16';"
    [ -n "${QWEN4_GDN_SSM_FP32:-}" ] && GDN_ENV_CMD="$GDN_ENV_CMD export QWEN4_GDN_SSM_FP32='$QWEN4_GDN_SSM_FP32';"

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
