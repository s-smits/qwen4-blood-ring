#!/usr/bin/env bash
# Sync Pure Blood crates, Metal shaders, and workspace manifests from a
# local qwen4-cluster-blood development directory into this public repository.
# Validates a staged copy with a fail-closed confidentiality gate BEFORE
# modifying the destination repository.
#
# Usage:
#   ./scripts/sync_from_blood.sh [SRC_DIR]
#   ./scripts/sync_from_blood.sh --include-configs [SRC_DIR]
#   ./scripts/sync_from_blood.sh --check-only
#
# Optional environment variables:
#   QWEN4_BLOOD_SRC    Source workspace (default: $HOME/.local/share/qwen4-cluster-blood)
#   QWEN4_DENY_REGEX   Additional extended regex of private hostnames/tokens to reject
#   QWEN4_DENY_FILE    Optional newline-delimited regex file outside the repo
#                      (default: $HOME/.config/qwen4/deny-patterns.txt if present)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECK_ONLY=0
SKIP_CONFIGS=1
SRC_ARG=""

for arg in "$@"; do
  case "$arg" in
    --check-only)
      CHECK_ONLY=1
      ;;
    --skip-configs)
      SKIP_CONFIGS=1
      ;;
    --include-configs)
      SKIP_CONFIGS=0
      ;;
    -h|--help)
      sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      if [ -n "$SRC_ARG" ]; then
        echo "Unexpected extra argument: $arg" >&2
        exit 2
      fi
      SRC_ARG="$arg"
      ;;
  esac
done

SRC_DIR="${SRC_ARG:-${QWEN4_BLOOD_SRC:-$HOME/.local/share/qwen4-cluster-blood}}"

# Fail-closed search: exit 0 = matches printed, exit 1 = no matches, exit >= 2 = fatal error
search_dir() {
  local target_dir="$1"
  local pattern="$2"
  local out=""
  local rc=0
  if command -v rg >/dev/null 2>&1; then
    out="$(rg -n --hidden --glob '!.git/**' -e "$pattern" "$target_dir")" || rc=$?
  else
    out="$(grep -rnE --exclude-dir='.git' -- "$pattern" "$target_dir")" || rc=$?
  fi
  if [ "$rc" -gt 1 ]; then
    echo "ERROR: scanner failed (exit $rc) on pattern '$pattern'" >&2
    return "$rc"
  fi
  if [ "$rc" -eq 0 ] && [ -n "$out" ]; then
    printf '%s\n' "$out"
  fi
  return 0
}

run_confidentiality_gate() {
  local target_dir="$1"
  local failures=0

  echo "Running fail-closed confidentiality gate on $target_dir ..."

  # 1. Forbidden secret, local environment, or agent metadata files
  local bad_files
  bad_files="$(find "$target_dir" -path "$target_dir/.git" -prune -o \( \
      -name '.env' -o \
      \( -name '.env.*' ! -name '*.env.example' \) -o \
      -name 'cluster.env' -o \
      -name '.accounts' -o -name '.accounts.*' -o \
      -name '.agents' -o \
      -name '*.pem' -o -name '*.key' -o \
      -name 'id_rsa' -o -name 'id_ed25519' \
    \) -print)"
  if [ -n "$bad_files" ]; then
    echo "FAIL [forbidden files]:" >&2
    echo "$bad_files" >&2
    failures=1
  fi

  # 2. Private RFC 1918 home LAN IPs, Tailscale CGNAT IPs, local user paths,
  #    hardware shorthand aliases, and embedded private keys
  local builtin_checks=(
    "private-home-lan-ip|192[.]168[.][0-9]+[.][0-9]+"
    "tailscale-cgnat-ip|(^|[^0-9])100[.](6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])[.][0-9]+[.][0-9]+"
    "local-home-path|([/]Users[/]|[/]home[/])[A-Za-z0-9._-]+/"
    "private-hw-alias|m[1-9]-air"
    "private-key-material|BEGIN [A-Z ]*PRIVATE KEY"
    "ssh-public-key|ssh-(rsa|ed25519) [A-Za-z0-9+/=]{20,}"
  )

  local entry label regex hits
  for entry in "${builtin_checks[@]}"; do
    label="${entry%%|*}"
    regex="${entry#*|}"
    if ! hits="$(search_dir "$target_dir" "$regex")"; then
      failures=1
    elif [ -n "$hits" ]; then
      echo "FAIL [$label]:" >&2
      echo "$hits" >&2
      failures=1
    fi
  done

  # 3. Personal host aliases ending in -air[0-9]*, -pro, -linux, or -vps
  #    (token-level filtering so a generic phrase cannot mask a leak on the same line)
  local host_hits filtered_hits=""
  if ! host_hits="$(search_dir "$target_dir" '(^|[^a-zA-Z0-9_-])[a-z]{3,}-(air[0-9]*|pro|linux|vps)($|[^a-zA-Z0-9_-])')"; then
    failures=1
  elif [ -n "$host_hits" ]; then
    while IFS= read -r hline; do
      local bad_toks
      bad_toks="$(printf '%s\n' "$hline" | grep -oE '[a-z]{3,}-(air[0-9]*|pro|linux|vps)' | grep -Ev '^(three|four|five|macbook|apple|metal|open|free)-(air|pro)$' || true)"
      if [ -n "$bad_toks" ]; then
        filtered_hits+="$hline"$'\n'
      fi
    done <<< "$host_hits"
    if [ -n "$filtered_hits" ]; then
      echo "FAIL [personal-host-alias]:" >&2
      printf '%s' "$filtered_hits" >&2
      failures=1
    fi
  fi

  # 4. Caller-supplied private pattern regex or external deny-patterns file
  if [ -n "${QWEN4_DENY_REGEX:-}" ]; then
    if ! hits="$(search_dir "$target_dir" "$QWEN4_DENY_REGEX")"; then
      failures=1
    elif [ -n "$hits" ]; then
      echo "FAIL [QWEN4_DENY_REGEX]:" >&2
      echo "$hits" >&2
      failures=1
    fi
  fi

  local deny_file="${QWEN4_DENY_FILE:-$HOME/.config/qwen4/deny-patterns.txt}"
  if [ -f "$deny_file" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
      case "$line" in
        ''|'#'*) continue ;;
      esac
      if ! hits="$(search_dir "$target_dir" "$line")"; then
        failures=1
      elif [ -n "$hits" ]; then
        echo "FAIL [$deny_file pattern '$line']:" >&2
        echo "$hits" >&2
        failures=1
      fi
    done < "$deny_file"
  fi

  if [ "$failures" -ne 0 ]; then
    echo "CONFIDENTIALITY GATE FAILED: sanitize the matches above before committing." >&2
    return 1
  fi

  echo "CONFIDENTIALITY GATE PASSED (0 leaks found)."
  return 0
}

sync_workspace() {
  if [ ! -d "$SRC_DIR" ]; then
    echo "ERROR: source directory not found: $SRC_DIR" >&2
    exit 1
  fi
  for req in workspace.blood package.lock crates; do
    if [ ! -e "$SRC_DIR/$req" ]; then
      echo "ERROR: missing required item '$req' in $SRC_DIR" >&2
      exit 1
    fi
  done
  if [ "$SKIP_CONFIGS" -eq 0 ] && [ ! -e "$SRC_DIR/configs" ]; then
    echo "ERROR: missing required item 'configs' in $SRC_DIR" >&2
    exit 1
  fi

  local rsync_excludes=(
    --exclude '.git'
    --exclude '.DS_Store'
    --exclude 'target'
    --exclude '.blood-cache'
    --exclude 'pids'
    --exclude 'logs'
    --exclude 'cluster.env'
    --exclude '.env'
    --exclude '.env.*'
    --exclude '.accounts'
    --exclude '.accounts.*'
    --exclude '.agents'
    --exclude '*.log'
    --exclude '*.dylib'
    --exclude '*.safetensors'
    --exclude '*.q4pfx'
  )

  local stage_dir
  stage_dir="$(mktemp -d)"
  trap 'rm -rf "$stage_dir"' EXIT

  mkdir -p "$stage_dir/crates" "$stage_dir/shaders"
  rsync -a "${rsync_excludes[@]}" "$SRC_DIR/crates/" "$stage_dir/crates/"
  if [ -d "$SRC_DIR/shaders" ]; then
    rsync -a "${rsync_excludes[@]}" "$SRC_DIR/shaders/" "$stage_dir/shaders/"
  fi
  if [ "$SKIP_CONFIGS" -eq 0 ]; then
    mkdir -p "$stage_dir/configs"
    rsync -a "${rsync_excludes[@]}" "$SRC_DIR/configs/" "$stage_dir/configs/"
  fi
  cp -p "$SRC_DIR/workspace.blood" "$stage_dir/workspace.blood"
  cp -p "$SRC_DIR/package.lock" "$stage_dir/package.lock"

  # Validate staged export BEFORE mutating destination repository!
  if ! run_confidentiality_gate "$stage_dir"; then
    echo "ABORTED: destination repository $REPO_ROOT was NOT modified." >&2
    exit 1
  fi

  mkdir -p "$REPO_ROOT/crates" "$REPO_ROOT/shaders" "$REPO_ROOT/configs"
  rsync -a --delete "$stage_dir/crates/" "$REPO_ROOT/crates/"
  rsync -a --delete "$stage_dir/shaders/" "$REPO_ROOT/shaders/"
  if [ "$SKIP_CONFIGS" -eq 0 ]; then
    rsync -a --delete "$stage_dir/configs/" "$REPO_ROOT/configs/"
  fi
  cp -p "$stage_dir/workspace.blood" "$REPO_ROOT/workspace.blood"
  cp -p "$stage_dir/package.lock" "$REPO_ROOT/package.lock"
  echo "Sync complete."
}

if [ "$CHECK_ONLY" -eq 0 ]; then
  sync_workspace
fi
run_confidentiality_gate "$REPO_ROOT"
