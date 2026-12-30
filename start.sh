#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 on four DGX Sparks (GB10) joined by a 200G ConnectX-7 RoCE switch
# at TP=4: rank 0 (OpenAI + Anthropic + /metrics API) on this Spark, ranks 1-3 on WORKER, WORKER2,
# and WORKER3 (scripts/local.sh).
#
# Enables direct one-hop RoCE collectives (DSGB10_RING_DIRECT=2, DSGB10_RING_RSBAL=1).
# For eight Sparks on a switch, use ./start-tp8.sh.
# For four Sparks cabled as a ring without a switch, use ./start-switchless.sh.
#
# Usage:
#   ./start.sh [start|restart] [--install-cuda-13-5]
#                           Start or restart the service (or print plan with DRY_RUN=1 ./start.sh)
#                           Pass --install-cuda-13-5 (or INSTALL_CUDA_135=1) to install cuda-toolkit-13-5
#                           side-by-side on rank 0 if missing (NVIDIA GPU driver is not modified)
#   ./stop.sh               Stop all ranks and archive logs
#   ./status.sh             Show service status, /health, and /metrics summary
set -euo pipefail
case "${1:-}" in
  help|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
esac

# shellcheck source=scripts/common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/scripts/common.sh"
# shellcheck source=scripts/banner.sh
source "$ROOT_DIR/scripts/banner.sh"
export FABRIC_MODE="${FABRIC_MODE:-switch}"

ACTION=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-cuda-13-5)
      export INSTALL_CUDA_135=1
      shift
      ;;
    start|restart)
      [[ -z "$ACTION" ]] || fail E_USAGE "Multiple actions specified ('$ACTION' and '$1'). Usage: $0 [start|restart] [--install-cuda-13-5]"
      ACTION="$1"
      shift
      ;;
    help|-h|--help)
      awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0
      ;;
    *)
      fail E_USAGE "Unknown argument '$1'. Usage: $0 [start|restart] [--install-cuda-13-5]"
      ;;
  esac
done
ACTION="${ACTION:-start}"

load_config

banner
echo ""

check_fleet_consistency
check_spark8

build_service_env

if [[ "$DRY_RUN" == 1 ]]; then
  log "DRY_RUN=1 — no changes made."
  if [[ "$TP_RANKS" == 8 ]]; then
    printf '  TP_RANKS          = %s (ranks 0..%s)\n' "$TP_RANKS" "$((TP_RANKS - 1))"
    printf '  ENGINE_BUILD_DIR  = %s\n' "$ENGINE_BUILD_DIR"
    printf '  DSGB10_BIN        = %s\n' "$DSGB10_BIN"
    printf '  FLEET_FILE        = %s\n' "$FLEET_FILE"
    printf '  WEIGHTS_SUBDIR    = %s (remote manifests unchecked in dry run)\n' "$WEIGHTS_SUBDIR"
    for ((r=0; r<TP_RANKS; r++)); do
      printf '  RANK%s             = %s (%s, %s)\n' "$r" "$(fleet_get "RANK${r}_NAME")" \
        "$(fleet_get "RANK${r}_NEXT_IP0")" "$(fleet_get "RANK${r}_NEXT_IP1")"
    done
  elif weights_ready; then
    printf '  WEIGHTS           = ready on all %s ranks (%s)\n' "$TP_RANKS" "$WEIGHTS_SUBDIR"
  else
    printf '  WEIGHTS           = missing (AUTO_DOWNLOAD=%s -> would run scripts/prepare-weights.sh for %s)\n' "$AUTO_DOWNLOAD" "$HF_REPO"
  fi
  cuda_nvcc=$(detect_cuda_nvcc || true)
  cuda135_nvcc="${CUDA_135_NVCC:-/usr/local/cuda-13.5/bin/nvcc}"
  if [[ -x "$cuda135_nvcc" ]]; then
    printf '  CUDA_TOOLKIT      = %s (CUDA 13.5 installed; used with INSTALL_CUDA_135=1, now %s)\n' "${cuda_nvcc%/bin/nvcc}" "$INSTALL_CUDA_135"
  elif [[ "$INSTALL_CUDA_135" == 1 ]]; then
    printf '  CUDA_TOOLKIT      = %s (INSTALL_CUDA_135=1 -> would install cuda-toolkit-13-5 side-by-side via apt)\n' "${cuda_nvcc:-missing}"
  else
    printf '  CUDA_TOOLKIT      = %s (CUDA 13.5 not installed; pass --install-cuda-13-5 or INSTALL_CUDA_135=1 to install)\n' "${cuda_nvcc:-missing}"
  fi
  printf '  DERISKED          = %s (%s)\n' "$DERISKED" "$HF_REPO"
  printf '  MODEL_NAME        = %s\n' "$MODEL_NAME"
  printf '  CHECKPOINT_DIR    = %s\n' "$CHECKPOINT_DIR"
  printf '  FABRIC_MODE       = %s\n' "$FABRIC_MODE"
  printf '  FLEET             = %s\n' "$FLEET"
  printf '  WORKERS           = %s\n' "$(workers_list | paste -sd, | sed 's/,/, /g')"
  printf '  DSGB10_ADDR       = %s\n' "$DSGB10_ADDR"
  printf '  DSGB10_PORT       = %s\n' "$DSGB10_PORT"
  printf '  DSGB10_KEY_FILE   = %s\n' "$DSGB10_KEY_FILE"
  printf '  DSGB10_FRONT_ARGS = %s\n' "$DSGB10_FRONT_ARGS"
  printf '  DSGB10_ENGINE_ARGS= %s\n' "$DSGB10_ENGINE_ARGS"
  if [[ "$VISION" == 1 ]]; then
    printf '  VISION            = %s (%s)\n' "$(vision_addr)" "${VISION_HOST:-rank 0}"
  fi
  printf '  MEMORY_GUARD      = %s' "$MEMORY_GUARD"
  for gv in WARN_MIB PROTECT_MIB DRAIN_MIB CRITICAL_MIB HYSTERESIS_MIB RECOVER_S; do
    cv="DSGB10_MEMORY_GUARD_$gv"
    [[ -z "${!cv:-}" ]] || printf ' %s=%s' "$gv" "${!cv}"
  done
  printf '\n'
  exit 0
fi

acquire_lifecycle_lock

log "Starting $MODEL_NAME (DERISKED=$DERISKED, fabric=$FABRIC_MODE, port=$PORT, auth=$API_KEY_FILE)..."
ensure_built
ensure_weights
check_nodes
ensure_cfmlp
check_vision_host

# Start and warm the vision side-encoder BEFORE dsgb10_rank claims ~107 GiB of unified memory,
# so NVRM's contiguous CUDA context allocation (kgrctxAllocMainCtxBuffer) succeeds while zone Normal
# is unfragmented and the engine's session store accounts for vision's resident footprint.
# Close lifecycle lock FD 9 before spawning the detached supervisor.
if [[ "$ACTION" == restart ]]; then
  stop_vision_encoder || true
  "$SERVICE_SH" stop 9>&-
  start_vision_encoder
  if ! "$SERVICE_SH" start 9>&-; then
    stop_vision_encoder || true
    exit 1
  fi
elif ! service_dir_active "$SERVICE_ROOT"; then
  start_vision_encoder
  if ! "$SERVICE_SH" start 9>&-; then
    stop_vision_encoder || true
    exit 1
  fi
else
  "$SERVICE_SH" start 9>&-
  vision_is_running || start_vision_encoder
fi
"$SERVICE_SH" status 9>&-

if [[ "$SKIP_SMOKE" != 1 ]]; then
  run_smoke_test
fi

LAN_IP=$(primary_lan_addr)
log "Ready:"
log "  OpenAI    : http://${LAN_IP}:${PORT}/v1/chat/completions"
log "  Anthropic : http://${LAN_IP}:${PORT}/v1/messages"
log "  Metrics   : http://${LAN_IP}:${PORT}/metrics"
