#!/usr/bin/env bash
# Shared helpers for start.sh, start-switchless.sh, start-tp8.sh, stop.sh, status.sh, and scripts/prepare-weights.sh.

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ENGINE_DIR="$ROOT_DIR/ds41f-4xgx10-switchless"
SERVICE_SH="$ENGINE_DIR/engine/server/service.sh"

log()  { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
warn() { printf '[%s] [WARN %s] %s\n' "$(date '+%F %T')" "$1" "${*:2}" >&2; }
fail() { printf '[%s] [%s] %s\n' "$(date '+%F %T')" "$1" "${*:2}" >&2; exit 1; }

# Load scripts/local.sh first (if present) without clobbering already-exported env vars,
# then fill in defaults from scripts/config.sh.
load_config() {
  local saved_vars=(
    TP_RANKS ENGINE_BUILD_DIR ENGRAM_RAM WORKER WORKER2 WORKER3 WORKER4 WORKER5 WORKER6 WORKER7
    DSGB10_V16 DSGB10_V17 DSGB10_V18 DSGB10_TP8_W2_PACK288 DSGB10_TP8_PF_UP9 DSGB10_TP8_CED_A2A DSGB10_TP8_DOWN_RG56
    DSGB10_TP8_PF_LOCAL_WOB DSGB10_TP8_PF_LOCAL_WOB256 DSGB10_TP8_PF_TOA_XPOSE DSGB10_TP8_PF_LAST39 DSGB10_TP8_PF_SKIP39
    DSGB10_PF_CED_A2A DSGB10_PF_LOCAL_WOB DSGB10_PF_LOCAL_WOB256 DSGB10_PF_TOA_XPOSE DSGB10_PF_LAST39 DSGB10_PF_SKIP39 DSGB10_PF_DMR_DISCARD
    DSGB10_TP4_PF_M16 DSGB10_PF_AB_RAGGED DSGB10_PF_AB_4K DSGB10_PF_AB_WO_K0 DSGB10_PF_DMR_RSB DSGB10_PF_PAIRED DSGB10_PF_L2_PERSIST_MIB DSGB10_PF_PAIRED_SH_SIDE DSGB10_PF_PAIRED_ASYNC_AG0 DSGB10_PF_L2_MISS_NORM DSGB10_PF_MHC_PERS DSGB10_PF_IDX_HIST
    DSGB10_TP4_DOWN_RG64 DSGB10_TP4_DRAFT_RG64 DSGB10_TP4_DRAFT_RG64_REG
    DSGB10_TP8_DOWN_RG64 DSGB10_TP8_DRAFT_RG64 DSGB10_TP8_DRAFT_RG64_REG DSGB10_TP8_COST_V18
    DSGB10_TP8_DMR_DISCARD DSGB10_TP8_DMR_EF5 DSGB10_TP8_AR_WIDE_V18
    DSGB10_TP8_PF_M16 DSGB10_TP8_COST_V19 DSGB10_MARKOV_PKT
    DSGB10_TP8_PF_AB_2K DSGB10_TP8_COST_V20 DSGB10_TP8_GUMBEL_V20
    DSGB10_TP8_PF_PAIR127 DSGB10_TP8_PF_COALESCE_US DSGB10_TP8_PF_UNFUSE_2K DSGB10_TP8_MOE9_M1
    DSGB10_TP8_PF_TOA_A2A DSGB10_TP8_PF_PACK4 DSGB10_TP8_PF_BURST_US DSGB10_TP8_POLL_GATE DSGB10_TP8_UNFUSED_R5
    DSGB10_TP8_COST_V23 DSGB10_TP8_PF_ACCEPT_BATCH DSGB10_TP8_PF_PACK_HEAD DSGB10_TP8_PF_SMALL_OPT
    DSGB10_PF_AB_2K DSGB10_GUMBEL_V20 DSGB10_PF_PAIR127 DSGB10_PF_COALESCE_US DSGB10_PF_TOA_A2A
    DSGB10_PF_PACK4 DSGB10_PF_BURST_US DSGB10_UNFUSED_R5 DSGB10_PF_ACCEPT_BATCH DSGB10_PF_PACK_HEAD DSGB10_PF_SMALL_OPT
    DSGB10_TP8_PAIR_COST DSGB10_TP8_COST_V17 DSGB10_L2PF DSGB10_DRAFT_MAXB DSGB10_DOWN_RG32
    DSGB10_AR_FUSE_RS DSGB10_AR_BULK DSGB10_DRAFT_AR_BULK DSGB10_TP8_MOE9 DSGB10_PF_W2_P24A
    DSGB10_TP8_SINGLE_RAIL DSGB10_ENGRAM_RAM PREFILL_ROWS DSGB10_PF_DMR_RSB DSGB10_PF_UP96 DSGB10_PF_LDSM_A
    DSGB10_PF_W2_DMR DSGB10_PF_AB_FFN DSGB10_PF_AB_WOB3 DSGB10_PF_AB_WO DSGB10_PF_AB_WO_K0 DSGB10_PF_AB_4K
    DSGB10_PF_WOA_FP8 DSGB10_PF_WOA_PQ DSGB10_PF_ATTN64 DSGB10_PF_SUM4_FUSE
    DSGB10_PF_SWA_BOUNDARY_AG DSGB10_TP8_COST DSGB10_WIDE_S DSGB10_WIDE_SMIN DSGB10_PAUSE_DRAIN
    DSGB10_DSPARK_SKIP_ZERO DSGB10_BATCH_MAX_STEP_US DSGB10_EXACT_SOLO DSGB10_COPY_N0
    DSGB10_CF_GUMBEL_MLP DSGB10_PF_PROFILE DSGB10_GREEN_CTX DSGB10_STATE_BATCH_COPY
    FABRIC_MODE NEXT_DEV0 NEXT_DEV1 PREV_DEV0 PREV_DEV1 GID_INDEX
    DERISKED HF_REPO HF_REVISION MODEL_NAME CHECKPOINT_DIR WEIGHTS_SUBDIR FLEET_FILE
    PORT API_KEY_FILE LISTEN_ADDRS MAX_CTX MAX_TOKENS SLOTS BIG_SLOTS ENCODING PREDICTION THINKING
    TEMPERATURE TOP_P BODY_TIMEOUT_S SESSION_DISK
    TABLE_SESSIONS TABLE_TOKENS VISION VISION_PORT VISION_MAX_IMAGES VISION_MAX_ROWS VISION_MAX_ROWS_IN_FLIGHT VISION_PYTHON
    VISION_CACHE_MB VISION_ADAPTIVE_TOKENS VISION_IDLE_UNLOAD_S VISION_MALLOC_TUNING VISION_WARMUP
    VISION_HOST VISION_BIND VISION_REMOTE_DIR VISION_REMOTE_PYTHON
    MEMORY_GUARD MEMORY_GUARD_WARN_MIB MEMORY_GUARD_PROTECT_MIB MEMORY_GUARD_DRAIN_MIB MEMORY_GUARD_CRITICAL_MIB
    MEMORY_GUARD_HYSTERESIS_MIB MEMORY_GUARD_RECOVER_S
    OEA NON_BOS_GUARD END_EARLY LOW_POWER_WAITS COPY_DRAFTS GSAMPLE GCOUPLE CF_MLP_FILE ENGINE_EXTRA_ARGS FRONT_EXTRA_ARGS
    DRY_RUN REBUILD INSTALL_CUDA_135 AUTO_DOWNLOAD FORCE_PREPARE SKIP_SMOKE LOG_KEEP LOG_ARCHIVE_DIR
  )
  local -A exported=()
  local v
  for v in "${saved_vars[@]}"; do
    if [[ "${!v+x}" == x ]]; then
      exported[$v]="${!v}"
    fi
  done

  if [[ -f "$ROOT_DIR/scripts/local.sh" ]]; then
    # shellcheck source=/dev/null
    source "$ROOT_DIR/scripts/local.sh"
  fi
  for v in "${!exported[@]}"; do
    printf -v "$v" '%s' "${exported[$v]}"
  done

  # A shared local.sh commonly pins the legacy four-rank fleet. Keep an explicit caller override.
  if [[ ${TP_RANKS:-4} == 8 && -z ${exported[FLEET_FILE]:-} && ${FLEET_FILE:-} == "$HOME/fleet.conf" ]]; then
    unset FLEET_FILE
  fi
  # Use config.sh's 16/16 defaults on TP=8 even when a shared local.sh
  # shrinks the four-rank pool. Preserve each caller override independently.
  if [[ ${TP_RANKS:-4} == 8 ]]; then
    [[ -v exported[SLOTS] ]] || unset SLOTS
    [[ -v exported[BIG_SLOTS] ]] || unset BIG_SLOTS
  fi
  # shellcheck source=scripts/config.sh
  source "$ROOT_DIR/scripts/config.sh"
  SERVICE_ROOT="$HOME/dsgb10/service"
  RANK_HOSTS=(local "$WORKER" "$WORKER2" "$WORKER3")
  if [[ "$TP_RANKS" == 8 ]]; then
    RANK_HOSTS+=("$WORKER4" "$WORKER5" "$WORKER6" "$WORKER7")
  fi
}

fleet_service_dir() {
  local f="$1" fallback="$2" dir=""
  if [[ -r "$f" ]]; then
    dir=$(awk -F= '/^[[:blank:]]*SERVICE_DIR=/ { sub(/[[:blank:]]*(#.*)?$/, "", $2); print $2; exit }' "$f")
  fi
  dir="${dir:-$fallback}"
  case "$dir" in
    "~") printf '%s\n' "$HOME" ;;
    "~/"*) printf '%s\n' "$HOME/${dir#\~/}" ;;
    *) printf '%s\n' "$dir" ;;
  esac
}

service_dir_active() {
  local dir="$1" p=""
  [[ -d "$dir/run" ]] || return 1
  p=$(cat "$dir/run/supervisor.pid" 2>/dev/null || true)
  if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null \
     && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "service.sh _supervise"; then
    return 0
  fi
  [[ -f "$dir/run/rank0.pid" || -f "$dir/run/front.pid" ]]
}

# Auto-detect an active TP=8 service when TP_RANKS was not explicitly set by the caller.
detect_active_tp_ranks() {
  [[ -z "${TP_RANKS:-}" ]] || return 0

  if [[ -n "${FLEET_FILE:-}" && -r "$FLEET_FILE" ]] && grep -q '^RANK7_SSH=' "$FLEET_FILE"; then
    export TP_RANKS=8 FABRIC_MODE=switch
    return 0
  fi

  if [[ -n "${DSGB10_HOME:-}" ]] && service_dir_active "$DSGB10_HOME" \
     && grep -q '^RANK7_SSH=' "$DSGB10_HOME/bin/fleet.conf" 2>/dev/null; then
    export TP_RANKS=8 FABRIC_MODE=switch
    return 0
  fi

  local tp4_dir tp8_dir
  tp4_dir=$(fleet_service_dir "${FLEET_FILE:-$HOME/fleet.conf}" "$HOME/dsgb10/service")
  tp8_dir=$(fleet_service_dir "$HOME/fleet-tp8.conf" "$HOME/dsgb10/service-tp8")
  if [[ "$tp8_dir" != "$tp4_dir" ]] && ! service_dir_active "$tp4_dir" && service_dir_active "$tp8_dir"; then
    export TP_RANKS=8 FABRIC_MODE=switch
    log "Detected active TP=8 service in $tp8_dir."
    return 0
  fi
}

workers_list() {
  printf '%s\n' "${RANK_HOSTS[@]:1}"
}

workers() { workers_list; }

all_ranks_ssh() {
  local r
  for ((r=0; r<TP_RANKS; r++)); do
    printf '%s %s\n' "$r" "${RANK_HOSTS[r]}"
  done
}

run_on_rank() {
  local r="$1" host="$2"
  shift 2
  if [[ "$r" == 0 ]]; then
    bash -c "$*" </dev/null
  else
    ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$host" "$*"
  fi
}

acquire_lifecycle_lock() {
  if [[ "${DSGB10_LOCK_HELD:-0}" == 1 ]]; then
    return 0
  fi
  mkdir -p "$HOME/dsgb10"
  exec 9>"$HOME/dsgb10/lifecycle.lock"
  flock -n 9 || fail E_LOCK "Another start/stop/prepare operation is already in progress ($HOME/dsgb10/lifecycle.lock)."
  export DSGB10_LOCK_HELD=1
}

spark8_error() {
  fail E_SPARK8 "$1
Configure spark8 (rank 7) with 10.80.0.8 and 10.81.0.8, passwordless SSH alias '$WORKER7' and kho=off on the kernel command line.
Copy ds41f-4xgx10-switchless/fleet/tp8-switch.conf.example to ~/fleet-tp8.conf if needed.
Verify RANK7_* and remove the PLACEHOLDER comment in your configured fleet file ($FLEET_FILE)."
}

check_fleet_consistency() {
  local r expected got
  if [[ "$TP_RANKS" == 8 ]]; then
    [[ -f "$FLEET_FILE" ]] || spark8_error "TP=8 fleet file missing: $FLEET_FILE."
    if [[ "$DRY_RUN" != 1 ]] && grep -qi 'placeholder' "$FLEET_FILE"; then
      spark8_error "spark8 is still marked as a placeholder."
    fi
    FLEET="$FLEET_FILE"
    # Use the service's strict parser before contacting any workers or preparing weights.
    source "$ENGINE_DIR/engine/server/fleet.sh"
    fleet_load "$FLEET_FILE" || fail E_CONFIG "Invalid TP=8 fleet: $FLEET_FILE"
    SERVICE_ROOT=${DSGB10_HOME:-$(fleet_local "$FLEET_SERVICE_DIR")}
  elif [[ ! -f "$FLEET_FILE" ]]; then
    fail E_CONFIG "Fleet file not found: $FLEET_FILE (copy ds41f-4xgx10-switchless/fleet/homelab.conf or set FLEET_FILE in scripts/local.sh)."
  fi
  for ((r=1; r<TP_RANKS; r++)); do
    expected="${RANK_HOSTS[r]}"
    if [[ "$TP_RANKS" == 8 ]]; then
      got="${FLEET_WORKERS[r-1]}"
    else
      got=$(awk -F= -v k="RANK${r}_SSH" '$1==k {print $2; exit}' "$FLEET_FILE")
    fi
    [[ -n "$got" ]] || fail E_CONFIG "$FLEET_FILE is missing RANK${r}_SSH."
    [[ "$got" == "$expected" ]] \
      || fail E_CONFIG "Fleet mismatch: $FLEET_FILE has RANK${r}_SSH=$got but WORKER config has $expected."
  done
  [[ "$TP_RANKS" != 8 ]] || return 0  # fleet_load already checked every model path
  for ((r=0; r<TP_RANKS; r++)); do
    got=$(awk -F= -v k="RANK${r}_WEIGHTS" '$1==k {print $2; exit}' "$FLEET_FILE")
    [[ -n "$got" ]] || fail E_CONFIG "$FLEET_FILE is missing RANK${r}_WEIGHTS."
  done
}

check_spark8() {
  [[ "$TP_RANKS" == 8 && "$DRY_RUN" != 1 ]] || return 0
  run_on_rank 7 "$WORKER7" "
    grep -qw kho=off /proc/cmdline &&
    ip -4 -o addr show | grep -qF 'inet $FLEET_RANK7_NEXT_IP0/' &&
    ip -4 -o addr show | grep -qF 'inet $FLEET_RANK7_NEXT_IP1/'" \
    || spark8_error "Cannot reach $WORKER7 over SSH or verify both fabric addresses and kho=off."
}

resolve_fleet_file() {
  local need_rewrite=0 r got
  for ((r=0; r<TP_RANKS; r++)); do
    if [[ "$TP_RANKS" == 8 ]]; then
      [[ $(fleet_get "RANK${r}_WEIGHTS") == */"$WEIGHTS_SUBDIR"/* &&
         $(fleet_get "RANK${r}_ENGRAM") == */"$WEIGHTS_SUBDIR" &&
         $(fleet_get "RANK${r}_HASHMAP") == */"$WEIGHTS_SUBDIR"/* ]] && continue
    else
      got=$(awk -F= -v k="RANK${r}_WEIGHTS" '$1==k {print $2; exit}' "$FLEET_FILE")
      [[ "$got" == *"/$WEIGHTS_SUBDIR/"* ]] && continue
    fi
    need_rewrite=1
    break
  done
  if [[ "$need_rewrite" == 0 ]]; then
    printf '%s\n' "$FLEET_FILE"
    return
  fi
  local out="$SERVICE_ROOT/fleet.${WEIGHTS_SUBDIR}.conf"
  if [[ "$DRY_RUN" != 1 ]]; then
    mkdir -p "$(dirname "$out")"
    awk -F= -v sub_dir="$WEIGHTS_SUBDIR" '
      /^RANK[0-7]_WEIGHTS=/ {
        r = substr($1, 5, 1)
        printf "RANK%s_WEIGHTS=~/dsgb10/weights/%s/rank%s.dsw\n", r, sub_dir, r
        next
      }
      /^RANK[0-7]_HASHMAP=/ {
        r = substr($1, 5, 1)
        printf "RANK%s_HASHMAP=~/dsgb10/engram/%s/engram_hashmap.bin\n", r, sub_dir
        next
      }
      /^RANK[0-7]_ENGRAM=/ {
        r = substr($1, 5, 1)
        printf "RANK%s_ENGRAM=~/dsgb10/engram/%s\n", r, sub_dir
        next
      }
      { print }
    ' "$FLEET_FILE" > "${out}.tmp"
    mv -f "${out}.tmp" "$out"
  fi
  printf '%s\n' "$out"
}

is_private_ipv4() {
  local ip="$1"
  [[ "$ip" == 10.* || "$ip" == 192.168.* ]] && return 0
  # RFC1918 172.16.0.0/12 (excluding docker0 172.17.0.1)
  if [[ "$ip" =~ ^172\.([0-9]+)\. ]]; then
    local o="${BASH_REMATCH[1]}"
    (( o >= 16 && o <= 31 && o != 17 )) && return 0
  fi
  # CGNAT / Tailscale 100.64.0.0/10
  if [[ "$ip" =~ ^100\.([0-9]+)\. ]]; then
    local o="${BASH_REMATCH[1]}"
    (( o >= 64 && o <= 127 )) && return 0
  fi
  return 1
}

detect_listen_addrs() {
  if [[ "$LISTEN_ADDRS" != auto ]]; then
    printf '%s\n' "$LISTEN_ADDRS"
    return
  fi
  local addrs=(127.0.0.1)
  local ip
  while read -r ip; do
    [[ -n "$ip" ]] || continue
    is_private_ipv4 "$ip" || continue
    addrs+=("$ip")
  done < <(ip -4 -o addr show scope global | awk '{split($4,a,"/"); print a[1]}' | awk '!seen[$0]++')
  printf '%s\n' "${addrs[*]}"
}

primary_lan_addr() {
  local a
  for a in $(detect_listen_addrs); do
    [[ "$a" == 127.0.0.1 ]] && continue
    printf '%s\n' "$a"
    return
  done
  printf '127.0.0.1\n'
}

# The toolkit a new build takes, in engine/CMakeLists.txt's order. CUDA 13.5 goes first only with
# INSTALL_CUDA_135=1: a toolkit that merely got installed must not change what a restart builds.
detect_cuda_nvcc() {
  local cuda135="${CUDA_135_NVCC:-/usr/local/cuda-13.5/bin/nvcc}"
  local cuda130="${CUDA_130_NVCC:-/usr/local/cuda-13.0/bin/nvcc}"
  if [[ "${INSTALL_CUDA_135:-0}" == 1 && -x "$cuda135" ]]; then
    printf '%s\n' "$cuda135"
  elif [[ -x "$cuda130" ]]; then
    printf '%s\n' "$cuda130"
  elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    printf '%s\n' "/usr/local/cuda/bin/nvcc"
  elif [[ -x "$cuda135" ]]; then
    printf '%s\n' "$cuda135"
  elif command -v nvcc >/dev/null 2>&1; then
    command -v nvcc
  fi
}

ensure_cuda_135() {
  CUDA_135_JUST_INSTALLED=0
  local want="${INSTALL_CUDA_135:-0}"
  [[ "$want" == 0 || "$want" == 1 ]] || fail E_CONFIG "INSTALL_CUDA_135 must be 0 or 1 (got: $want)"
  [[ "$want" == 1 ]] || return 0

  local cuda135_nvcc="${CUDA_135_NVCC:-/usr/local/cuda-13.5/bin/nvcc}"
  if [[ -x "$cuda135_nvcc" ]]; then
    log "CUDA 13.5 already installed at ${cuda135_nvcc%/bin/nvcc}; skipping install."
    return 0
  fi

  command -v apt-get >/dev/null 2>&1 \
    || fail E_DEPS "INSTALL_CUDA_135=1 requires apt-get (Ubuntu/Debian)."
  command -v apt-cache >/dev/null 2>&1 \
    || fail E_DEPS "INSTALL_CUDA_135=1 requires apt-cache (Ubuntu/Debian)."

  local apt_prefix=()
  if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
    command -v sudo >/dev/null 2>&1 \
      || fail E_DEPS "INSTALL_CUDA_135=1 requires root privileges or sudo."
    apt_prefix=(sudo)
  fi

  log "INSTALL_CUDA_135=1: installing cuda-toolkit-13-5 side-by-side on rank 0 (NVIDIA GPU driver will not be modified)..."
  "${apt_prefix[@]}" apt-get update -qq \
    || fail E_DEPS "apt-get update failed while preparing to install cuda-toolkit-13-5."
  if ! apt-cache show cuda-toolkit-13-5 >/dev/null 2>&1; then
    fail E_DEPS "Package cuda-toolkit-13-5 not found in configured apt repositories. Enable NVIDIA's Ubuntu 24.04 SBSA CUDA repo (https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/) and retry."
  fi
  "${apt_prefix[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-toolkit-13-5 \
    || fail E_DEPS "Failed to install cuda-toolkit-13-5."
  [[ -x "$cuda135_nvcc" ]] \
    || fail E_DEPS "cuda-toolkit-13-5 installed, but $cuda135_nvcc is missing or not executable."
  CUDA_135_JUST_INSTALLED=1
  log "CUDA 13.5 installed at ${cuda135_nvcc%/bin/nvcc} (this build uses it; keep INSTALL_CUDA_135=1 to stay on it; workers do not need CUDA 13.5 installed)."
}

ensure_built() {
  ensure_cuda_135
  local eng_bin="$ENGINE_DIR/$ENGINE_BUILD_DIR/server/dsgb10_rank"
  # prepare-weights.sh copies dsw_load to every Spark. A tree built before it was a target below has the engine only.
  local load_bin="$ENGINE_DIR/$ENGINE_BUILD_DIR/weights/dsw_load"
  local cache="$ENGINE_DIR/$ENGINE_BUILD_DIR/CMakeCache.txt"
  local front_bin="$ENGINE_DIR/frontend/target/release/dsfront"
  local cuda135_nvcc="${CUDA_135_NVCC:-/usr/local/cuda-13.5/bin/nvcc}"
  local cuda130_nvcc="${CUDA_130_NVCC:-/usr/local/cuda-13.0/bin/nvcc}"
  local need_eng=0 need_front=0 clear_cmake_cache=0 cached_135=0
  local cuda_args=()
  if [[ "$REBUILD" == 1 || "${CUDA_135_JUST_INSTALLED:-0}" == 1 || ! -x "$eng_bin" || ! -x "$load_bin" ]]; then
    need_eng=1
  elif [[ "$TP_RANKS" == 8 || -f "$cache" ]] && ! grep -qs "^DSGB10_RANKS:STRING=$TP_RANKS$" "$cache"; then
    need_eng=1
  elif [[ -n "$(find "$ENGINE_DIR/engine" -maxdepth 3 -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' -o -name 'CMakeLists.txt' \) -newer "$eng_bin" -print -quit 2>/dev/null)" ]]; then
    need_eng=1
  fi
  if grep -qs "^CUDA_cudart_static_LIBRARY:FILEPATH=/usr/local/cuda-13\.5/" "$cache"; then
    cached_135=1
  fi
  if [[ "${INSTALL_CUDA_135:-0}" == 1 ]]; then
    cuda_args=(-DCMAKE_CUDA_COMPILER="$cuda135_nvcc")
    if [[ -f "$cache" && "$cached_135" == 0 ]]; then
      need_eng=1
      clear_cmake_cache=1
    fi
  elif [[ "$cached_135" == 1 && -x "$cuda130_nvcc" ]]; then  # the way back
    need_eng=1
    clear_cmake_cache=1
  fi
  if [[ "$REBUILD" == 1 || ! -x "$front_bin" ]]; then
    need_front=1
  elif [[ -n "$(find "$ENGINE_DIR/frontend/src" "$ENGINE_DIR/frontend/Cargo.toml" -type f -newer "$front_bin" -print -quit 2>/dev/null)" ]]; then
    need_front=1
  fi
  if [[ "$need_eng" == 1 ]]; then
    if [[ "$clear_cmake_cache" == 1 ]]; then
      log "Switching CMake CUDA compiler cache to $(detect_cuda_nvcc)..."
      rm -rf "$ENGINE_DIR/$ENGINE_BUILD_DIR/CMakeCache.txt" "$ENGINE_DIR/$ENGINE_BUILD_DIR/CMakeFiles"
    fi
    if [[ "${INSTALL_CUDA_135:-0}" != 1 ]]; then
      log "Building with the existing CUDA toolkit ($(detect_cuda_nvcc || echo auto)). Pass --install-cuda-13-5 or INSTALL_CUDA_135=1 to build with CUDA 13.5 (installed side-by-side if missing)."
    fi
    log "Building C++/CUDA engine (sm_121a)..."
    (cd "$ENGINE_DIR" && cmake -S engine -B "$ENGINE_BUILD_DIR" -DDSGB10_RANKS="$TP_RANKS" "${cuda_args[@]}" && cmake --build "$ENGINE_BUILD_DIR" -j4 --target dsgb10_rank dsw_convert engram_pack dsw_verify dsw_load)
  fi
  if [[ "$need_front" == 1 ]]; then
    log "Building Rust frontend (dsfront)..."
    (cd "$ENGINE_DIR/frontend" && cargo build --release -j4)
  fi
}

ensure_cfmlp() {
  local src="$ENGINE_DIR/tools/stack4/cfmlp_cml.bin"
  [[ -f "$src" ]] || fail E_CONFIG "Missing confidence-gate weights: $src"
  local want_sha
  want_sha=$(sha256sum "$src" | awk '{print $1}')
  local r host
  while read -r r host; do
    if [[ "$r" == 0 ]]; then
      local local_dst="${CF_MLP_FILE/#\~/$HOME}"
      local got_sha=""
      [[ -f "$local_dst" ]] && got_sha=$(sha256sum "$local_dst" | awk '{print $1}')
      if [[ "$got_sha" != "$want_sha" ]]; then
        cp -f "$src" "${local_dst}.tmp" && mv -f "${local_dst}.tmp" "$local_dst"
      fi
    else
      local got_sha
      got_sha=$(ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$host" "sha256sum $CF_MLP_FILE 2>/dev/null | awk '{print \$1}'" || true)
      if [[ "$got_sha" != "$want_sha" ]]; then
        scp -q -o BatchMode=yes "$src" "$host:${CF_MLP_FILE}.tmp"
        ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$host" "mv -f ${CF_MLP_FILE}.tmp $CF_MLP_FILE"
      fi
    fi
  done < <(all_ranks_ssh)
}

# Returns 0 if rank r has a valid revision-bound manifest and matching file sizes.
rank_manifest_ok() {
  local r="$1" host="$2"
  run_on_rank "$r" "$host" "
    mf=~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.manifest
    test -f \"\$mf\" || exit 1
    . \"\$mf\"
    test \"\$REPO\" = '$HF_REPO' &&
    test \"\$REVISION\" = '$HF_REVISION' &&
    test \"\$(stat -c %s ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw 2>/dev/null)\" = \"\$DSW_BYTES\" &&
    test \"\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l1-r${r}of${TP_RANKS}.bin 2>/dev/null)\" = \"\$E1_BYTES\" &&
    test \"\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l14-r${r}of${TP_RANKS}.bin 2>/dev/null)\" = \"\$E14_BYTES\" &&
    test \"\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram_hashmap.bin 2>/dev/null)\" = \"\$HM_BYTES\"
  " 2>/dev/null
}

# Returns 0 if all ranks have valid manifests matching HF_REPO + HF_REVISION and tokenizer exists.
weights_ready() {
  [[ -f "$CHECKPOINT_DIR/tokenizer.json" ]] || return 1
  local r host
  while read -r r host; do
    rank_manifest_ok "$r" "$host" || return 1
  done < <(all_ranks_ssh)
  return 0
}

ensure_weights() {
  if [[ "$FORCE_PREPARE" != 1 ]] && weights_ready; then
    return 0
  fi
  if [[ "$AUTO_DOWNLOAD" != 1 ]]; then
    fail E_WEIGHTS "Missing DeepSeek-V4.1-Flash-1214 weights or converted rank files (AUTO_DOWNLOAD=0). Run ./scripts/prepare-weights.sh first."
  fi
  if pgrep -x dsgb10_rank >/dev/null 2>&1; then
    fail E_BUSY "Refusing to run GPU weight conversion while dsgb10_rank is live. Run ./stop.sh first."
  fi
  log "Weights or rank files missing on one or more Sparks — running automatic download, conversion, and distribution for $HF_REPO @ $HF_REVISION..."
  DERISKED="$DERISKED" \
    HF_REPO="$HF_REPO" \
    HF_REVISION="$HF_REVISION" \
    CHECKPOINT_DIR="$CHECKPOINT_DIR" \
    WEIGHTS_SUBDIR="$WEIGHTS_SUBDIR" \
    "$ROOT_DIR/scripts/prepare-weights.sh"
}

detect_vision_python() {
  if [[ "$VISION_PYTHON" != auto ]]; then
    [[ -x "$VISION_PYTHON" ]] || fail E_DEPS "VISION_PYTHON=$VISION_PYTHON is not executable."
    printf '%s\n' "$VISION_PYTHON"
    return
  fi
  local py fallback=""
  for py in "$HOME"/venvs/*/bin/python /usr/bin/python3 "$HOME"/exlr8-venv/bin/python "$HOME"/ablit-venv/bin/python; do
    [[ -x "$py" ]] || continue
    if "$py" -c "import av, numpy, torch, PIL, safetensors; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      printf '%s\n' "$py"
      return
    fi
    if [[ -z "$fallback" ]] && "$py" -c "import numpy, torch, PIL, safetensors; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      fallback="$py"
    fi
  done
  if [[ -n "$fallback" ]]; then
    log "WARNING: $fallback has no PyAV ('av'); images will work but video requires 'pip install av'." >&2
    printf '%s\n' "$fallback"
    return
  fi
  fail E_DEPS "VISION=1 requires a Python with CUDA PyTorch, NumPy, Pillow, safetensors, and PyAV (set VISION_PYTHON=/path/to/python or VISION=0)."
}

# The address dsfront reaches the vision side-encoder at: loopback on rank 0, or VISION_BIND on VISION_HOST.
vision_addr() {
  if [[ -n "$VISION_HOST" ]]; then
    printf '%s:%s\n' "$VISION_BIND" "$VISION_PORT"
  else
    printf '127.0.0.1:%s\n' "$VISION_PORT"
  fi
}

vision_ssh() {
  ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$VISION_HOST" "$@"
}

# Send a lightweight {"ping":true} RPC frame to the vision side-encoder.
# Unlike a bare TCP connect (which succeeds as soon as the socket binds, before warm-up completes),
# ping is only answered after warm() has created the CUDA context, loaded weights, and entered serve_forever().
_vision_ping() {
  local host="$1" port="$2" timeout="${3:-2}"
  python3 - "$host" "$port" "$timeout" <<'PY' 2>/dev/null
import json, socket, struct, sys

host, port, timeout = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
s = socket.create_connection((host, port), timeout=timeout)
try:
    s.settimeout(timeout)
    payload = b'{"ping":true}'
    s.sendall(struct.pack("<I", len(payload)) + payload)

    def recv_exact(n):
        buf = bytearray()
        while len(buf) < n:
            chunk = s.recv(n - len(buf))
            if not chunk:
                raise EOFError
            buf += chunk
        return bytes(buf)

    (hdr_len,) = struct.unpack("<I", recv_exact(4))
    hdr = json.loads(recv_exact(hdr_len))
    (data_len,) = struct.unpack("<Q", recv_exact(8))
    if data_len:
        recv_exact(data_len)
    sys.exit(0 if hdr.get("ok") is True else 1)
finally:
    s.close()
PY
}

# Returns 0 when VISION=0 or the configured vision encoder PID is alive and answers ping.
vision_is_running() {
  [[ "$VISION" == 1 ]] || return 0
  if [[ -n "$VISION_HOST" ]]; then
    vision_ssh "p=\$(cat '$VISION_REMOTE_DIR/run/vision.pid' 2>/dev/null) && [ -n \"\$p\" ] && kill -0 \"\$p\" 2>/dev/null" 2>/dev/null \
      && _vision_ping "$VISION_BIND" "$VISION_PORT" 2
  else
    local pidf="$SERVICE_ROOT/run/vision.pid" pid=""
    [[ -f "$pidf" ]] && pid=$(cat "$pidf" 2>/dev/null || true)
    [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && _vision_ping 127.0.0.1 "$VISION_PORT" 2
  fi
}

# VISION_HOST runs the encoder on another box. Its wire protocol has no authentication, so it listens only
# on VISION_BIND, which must be a private IPv4 address of that host (its fabric address), never 0.0.0.0.
check_vision_host() {
  [[ "$VISION" == 1 && -n "$VISION_HOST" ]] || return 0
  [[ "${VISION_HOST_CHECKED:-}" == 1 ]] && return 0
  [[ -n "$VISION_BIND" ]] \
    || fail E_CONFIG "VISION_HOST=$VISION_HOST needs VISION_BIND: a private IPv4 address of that host for the encoder to listen on (its fabric address)."
  [[ "$VISION_BIND" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] && is_private_ipv4 "$VISION_BIND" \
    || fail E_CONFIG "VISION_BIND=$VISION_BIND must be a private IPv4 address (10/8, 172.16/12, 192.168/16, 100.64/10)."
  [[ "$VISION_REMOTE_DIR" != /* && "$VISION_REMOTE_DIR" != *..* && -n "$VISION_REMOTE_DIR" && "$VISION_REMOTE_DIR" != *"'"* ]] \
    || fail E_CONFIG "VISION_REMOTE_DIR=$VISION_REMOTE_DIR must be a path relative to the home directory on $VISION_HOST (without single quotes)."
  if [[ -z "$VISION_REMOTE_PYTHON" ]]; then
    [[ "$VISION_PYTHON" != auto ]] \
      || fail E_CONFIG "VISION_HOST=$VISION_HOST needs VISION_REMOTE_PYTHON (or an explicit VISION_PYTHON path that is valid on that host)."
    VISION_REMOTE_PYTHON="$VISION_PYTHON"
  fi
  [[ "$VISION_REMOTE_PYTHON" != *"'"* ]] \
    || fail E_CONFIG "VISION_REMOTE_PYTHON must not contain single quotes."
  vision_ssh "ip -4 -o addr show | grep -qF 'inet $VISION_BIND/'" \
    || fail E_CONFIG "VISION_BIND=$VISION_BIND is not an address of $VISION_HOST."
  vision_ssh "'$VISION_REMOTE_PYTHON' -c 'import numpy, torch, PIL, safetensors, av; assert torch.cuda.is_available()'" \
    || fail E_DEPS "VISION_REMOTE_PYTHON=$VISION_REMOTE_PYTHON on $VISION_HOST lacks CUDA PyTorch, NumPy, Pillow, safetensors or PyAV."
  VISION_HOST_CHECKED=1
}

# Copy the encoder's code and a vision-only copy of the checkpoint (tools/vision/stage_vision_weights.py)
# to VISION_HOST; the weights go only when their STAMP changed.
stage_remote_vision() {
  local vpy="$1"
  local stage="$SERVICE_ROOT/vision-stage"
  local tools="$ENGINE_DIR/tools/vision"
  "$vpy" "$tools/stage_vision_weights.py" --model "$CHECKPOINT_DIR" --out "$stage/model" \
    || fail E_VISION "Could not stage the vision weights from $CHECKPOINT_DIR."
  vision_ssh "mkdir -p '$VISION_REMOTE_DIR/code' '$VISION_REMOTE_DIR/run' '$VISION_REMOTE_DIR/logs'"
  scp -q -o BatchMode=yes "$tools/vision_encoder.py" "$tools/jpeg_recovery.py" "$tools/video_frames.py" \
    "$VISION_HOST:$VISION_REMOTE_DIR/code/" || fail E_VISION "Could not copy the vision encoder to $VISION_HOST."
  local want got
  want=$(cat "$stage/model/STAMP")
  got=$(vision_ssh "cat '$VISION_REMOTE_DIR/model/STAMP' 2>/dev/null" || true)
  if [[ "$got" != "$want" ]]; then
    log "Copying the vision-only weights to $VISION_HOST:$VISION_REMOTE_DIR/model ..."
    vision_ssh "rm -rf '$VISION_REMOTE_DIR/model.tmp'"
    scp -q -r -o BatchMode=yes "$stage/model" "$VISION_HOST:$VISION_REMOTE_DIR/model.tmp" \
      || fail E_VISION "Could not copy the vision weights to $VISION_HOST."
    vision_ssh "rm -rf '$VISION_REMOTE_DIR/model' && mv '$VISION_REMOTE_DIR/model.tmp' '$VISION_REMOTE_DIR/model'"
  fi
}

start_remote_vision_encoder() {
  check_vision_host
  if [[ "$VISION_WARMUP" == 1 && "$VISION_IDLE_UNLOAD_S" -gt 0 ]]; then
    warn W_VISION "VISION_WARMUP=1 has little effect while VISION_IDLE_UNLOAD_S=$VISION_IDLE_UNLOAD_S (>0); set VISION_IDLE_UNLOAD_S=0 to keep weights resident."
  fi
  # stage_vision_weights.py is pure stdlib Python; no PyTorch venv is required on rank 0.
  stage_remote_vision python3
  stop_vision_encoder || true
  local d="$VISION_REMOTE_DIR"
  local v_env=""
  [[ "$VISION_MALLOC_TUNING" != 1 ]] || v_env+="MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 "
  [[ -z "$VISION_WARMUP" ]] || v_env+="VISION_WARMUP='$VISION_WARMUP' "
  local v_extra="--idle-unload-s '$VISION_IDLE_UNLOAD_S'"
  [[ "$VISION_ADAPTIVE_TOKENS" != 1 ]] || v_extra+=" --adaptive-tokens"
  log "Starting vision/video side-encoder on $VISION_HOST at $(vision_addr) (max_images=${VISION_MAX_IMAGES}, max_rows=${VISION_MAX_ROWS}, cache_mb=${VISION_CACHE_MB}, idle_unload_s=${VISION_IDLE_UNLOAD_S}, adaptive_tokens=${VISION_ADAPTIVE_TOKENS})..."
  vision_ssh "cd ~ || exit 1; setsid nohup env ${v_env}'$VISION_REMOTE_PYTHON' '$d/code/vision_encoder.py' --model \"\$HOME/$d/model\" \
    --host '$VISION_BIND' --port '$VISION_PORT' --max-images '$VISION_MAX_IMAGES' --max-rows '$VISION_MAX_ROWS' \
    --cache-mb '$VISION_CACHE_MB' $v_extra > '$d/logs/vision.log' 2>&1 < /dev/null & echo \$! > '$d/run/vision.pid'" \
    || fail E_VISION "Could not start the vision encoder on $VISION_HOST."
  local deadline=$((SECONDS + 90))
  while (( SECONDS < deadline )); do
    vision_ssh "kill -0 \$(cat '$d/run/vision.pid') 2>/dev/null" || {
      vision_ssh "tail -n 20 '$d/logs/vision.log'" >&2 || true
      fail E_VISION "Vision encoder on $VISION_HOST exited early (see $VISION_HOST:$d/logs/vision.log)."
    }
    if _vision_ping "$VISION_BIND" "$VISION_PORT" 2; then
      local warm_err
      warm_err=$(vision_ssh "grep -m1 'warm-up failed' '$d/logs/vision.log' 2>/dev/null" || true)
      [[ -z "$warm_err" ]] || warn W_VISION "Vision encoder on $VISION_HOST warm-up failed: $warm_err"
      log "Vision/video encoder ready on $VISION_HOST ($(vision_addr))."
      return 0
    fi
    sleep 1
  done
  vision_ssh "tail -n 20 '$d/logs/vision.log'" >&2 || true
  fail E_VISION "Vision encoder on $VISION_HOST did not answer ping at $(vision_addr) within 90 s from rank 0."
}

start_vision_encoder() {
  [[ "$VISION" == 1 ]] || return 0
  if [[ -n "$VISION_HOST" ]]; then
    start_remote_vision_encoder
    return
  fi
  if [[ "$VISION_WARMUP" == 1 && "$VISION_IDLE_UNLOAD_S" -gt 0 ]]; then
    warn W_VISION "VISION_WARMUP=1 has little effect while VISION_IDLE_UNLOAD_S=$VISION_IDLE_UNLOAD_S (>0); set VISION_IDLE_UNLOAD_S=0 to keep weights resident."
  fi
  local vpy
  vpy=$(detect_vision_python)
  local vscript="$ENGINE_DIR/tools/vision/vision_encoder.py"
  [[ -f "$vscript" ]] || fail E_CONFIG "Missing vision encoder script: $vscript"
  local vdir="$SERVICE_ROOT/run"
  local vlog="$SERVICE_ROOT/logs/vision.log"
  mkdir -p "$vdir" "$(dirname "$vlog")"
  stop_vision_encoder || true
  local v_env=()
  [[ "$VISION_MALLOC_TUNING" != 1 ]] || v_env+=(MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072)
  [[ -z "$VISION_WARMUP" ]] || v_env+=(VISION_WARMUP="$VISION_WARMUP")
  local v_args=(
    --model "$CHECKPOINT_DIR"
    --host 127.0.0.1
    --port "$VISION_PORT"
    --max-images "$VISION_MAX_IMAGES"
    --max-rows "$VISION_MAX_ROWS"
    --cache-mb "$VISION_CACHE_MB"
    --idle-unload-s "$VISION_IDLE_UNLOAD_S"
  )
  [[ "$VISION_ADAPTIVE_TOKENS" != 1 ]] || v_args+=(--adaptive-tokens)
  log "Starting vision/video side-encoder on 127.0.0.1:${VISION_PORT} (max_images=${VISION_MAX_IMAGES}, max_rows=${VISION_MAX_ROWS}, cache_mb=${VISION_CACHE_MB}, idle_unload_s=${VISION_IDLE_UNLOAD_S}, adaptive_tokens=${VISION_ADAPTIVE_TOKENS})..."
  setsid nohup env "${v_env[@]}" "$vpy" "$vscript" "${v_args[@]}" \
    > "$vlog" 2>&1 < /dev/null 9>&- &
  local vpid=$!
  echo "$vpid" > "$vdir/vision.pid"
  local deadline=$((SECONDS + 60))
  while (( SECONDS < deadline )); do
    kill -0 "$vpid" 2>/dev/null || { tail -n 20 "$vlog" >&2; fail E_VISION "Vision encoder exited early (see $vlog)."; }
    if _vision_ping 127.0.0.1 "$VISION_PORT" 2; then
      local warm_err
      warm_err=$(grep -m1 'warm-up failed' "$vlog" 2>/dev/null || true)
      [[ -z "$warm_err" ]] || warn W_VISION "Vision encoder warm-up failed: $warm_err"
      log "Vision/video encoder ready (pid $vpid, 127.0.0.1:${VISION_PORT})."
      return 0
    fi
    sleep 1
  done
  tail -n 20 "$vlog" >&2
  fail E_VISION "Vision encoder did not answer ping on 127.0.0.1:${VISION_PORT} within 60 s (see $vlog)."
}

stop_vision_encoder() {
  local pidf="$SERVICE_ROOT/run/vision.pid"
  local pid=""
  [[ -f "$pidf" ]] && pid=$(cat "$pidf" 2>/dev/null || true)
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    local i
    for ((i = 0; i < 20; i++)); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.25
    done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$pidf"
  # The remote encoder, when VISION_HOST is set (the local one above may remain from before the move).
  if [[ -n "$VISION_HOST" ]]; then
    local d="$VISION_REMOTE_DIR"
    vision_ssh "p=\$(cat '$d/run/vision.pid' 2>/dev/null); if [ -n \"\$p\" ] && kill -0 \"\$p\" 2>/dev/null; then
      kill -TERM \"\$p\"; for i in 1 2 3 4 5 6 7 8 9 10; do kill -0 \"\$p\" 2>/dev/null || break; sleep 0.5; done
      kill -9 \"\$p\" 2>/dev/null; fi; rm -f '$d/run/vision.pid'" || true
  fi
}

check_nodes() {
  local r host
  while read -r r host; do
    local info
    info=$(run_on_rank "$r" "$host" '
      h=$(hostname -s)
      kho=$(grep -o "kho=off" /proc/cmdline || echo "MISSING")
      w=$(test -f ~/dsgb10/weights/'"$WEIGHTS_SUBDIR"'/rank'"$r"'.dsw && echo ok || echo MISSING)
      e1=$(test -f ~/dsgb10/engram/'"$WEIGHTS_SUBDIR"'/engram-l1-r'"${r}of${TP_RANKS}"'.bin && echo ok || echo MISSING)
      e14=$(test -f ~/dsgb10/engram/'"$WEIGHTS_SUBDIR"'/engram-l14-r'"${r}of${TP_RANKS}"'.bin && echo ok || echo MISSING)
      hm=$(test -f ~/dsgb10/engram/'"$WEIGHTS_SUBDIR"'/engram_hashmap.bin && echo ok || echo MISSING)
      printf "%s kho=%s weights=%s engram=%s/%s hashmap=%s\n" "$h" "$kho" "$w" "$e1" "$e14" "$hm"
    ') || fail E_SSH "Cannot reach rank $r ($host) over passwordless SSH."
    log "Rank $r ($host): $info"
    [[ "$info" != *"kho=MISSING"* ]] || fail E_KHO "Rank $r ($host) is missing kho=off in /proc/cmdline."
    if [[ "$info" == *"MISSING"* ]]; then
      fail E_WEIGHTS "Rank $r ($host) is missing converted weights or Engram shards ($info). Run ./scripts/prepare-weights.sh first."
    fi
  done < <(all_ranks_ssh)
}

build_service_env() {
  if [[ "$TP_RANKS" == 8 ]]; then
    [[ "$SLOTS" =~ ^[0-9]+$ && "$BIG_SLOTS" =~ ^[0-9]+$ ]] || fail E_CONFIG "SLOTS and BIG_SLOTS must be whole numbers."
    local slots=$((10#$SLOTS)) big=$((10#$BIG_SLOTS))
    (( slots >= 1 && slots <= 16 )) || fail E_CONFIG "SLOTS must be between 1 and 16."
    if (( big > 0 && big < slots && slots + 7 * big > 64 )); then
      fail E_CONFIG "SLOTS=$slots BIG_SLOTS=$big exceeds 64 units. Use at most $(((64 - slots) / 7)) big slots in a mixed pool or set BIG_SLOTS=$slots for all full-sized slots."
    fi
  fi
  local addrs
  addrs=$(detect_listen_addrs)

  local margin_gib="${SESSION_MARGIN_GIB:-}"
  [[ -n "$margin_gib" ]] || margin_gib=4  # 2 leaves every box at 2 GiB once the store and the Engram cache fill
  local eargs="--max-ctx $MAX_CTX --slots $SLOTS --big-slots $BIG_SLOTS --session-margin-gib $margin_gib"
  [[ "$ENGRAM_RAM" != 1 ]] || eargs+=" --engram-ram"
  [[ -z ${DSGB10_ENGRAM_RAM:-} ]] || eargs+=" --setenv DSGB10_ENGRAM_RAM=$DSGB10_ENGRAM_RAM"
  eargs+=" --setenv DSGB10_BUDGET=1"
  if [[ "$OEA" != off && -n "$OEA" ]]; then
    eargs+=" --setenv DSGB10_OEA=$OEA"
  else
    unset DSGB10_OEA || true
  fi
  if [[ "$NON_BOS_GUARD" == 1 ]]; then
    eargs+=" --setenv DSGB10_NON_BOS_GUARD=1"
  else
    unset DSGB10_NON_BOS_GUARD || true
  fi
  if [[ "$END_EARLY" == 1 ]]; then
    eargs+=" --setenv DSGB10_END_EARLY=1"
  else
    unset DSGB10_END_EARLY || true
  fi
  if [[ "$LOW_POWER_WAITS" == 1 ]]; then  # the step wait, the ring proxy and the Engram reader wait in WFET (README: Low-power waits)
    eargs+=" --setenv DSGB10_CUDA_YIELD=1 --setenv DSGB10_WAIT_YIELD=1 --setenv DSGB10_ENGRAM_YIELD=1"
    eargs+=" --setenv DSGB10_PROXY_YIELD_US=20 --setenv DSGB10_YIELD_WFE_NS=2000"
  fi
  eargs+=" --setenv DSGB10_DRAFT1=5 --setenv DSGB10_WIDE=64 --setenv DSGB10_WIDE_COST=24,2.2,57,1.1"
  eargs+=" --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1"
  eargs+=" --setenv DSGB10_CF_MLP=$CF_MLP_FILE --setenv DSGB10_CF_ALPHA=1.0"
  eargs+=" --setenv DSGB10_CERT=1 --setenv DSGB10_CERT_DELTA=8.5"
  if [[ "$FABRIC_MODE" == switch ]]; then
    eargs+=" --setenv DSGB10_RING_DIRECT=2 --setenv DSGB10_RING_RSBAL=1"
  else
    unset DSGB10_RING_DIRECT DSGB10_RING_RSBAL || true
  fi
  eargs+=" --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2"
  local prefill_rows="${PREFILL_ROWS:-16384}"
  local knob
  if [[ "$TP_RANKS" == 8 ]]; then
    prefill_rows="${PREFILL_ROWS:-16384}"
    local v16="${DSGB10_V16:-1}"
    if [[ "$v16" == 0 ]]; then
      eargs+=" --setenv DSGB10_AR_FUSE_RS=${DSGB10_AR_FUSE_RS:-3}"
      eargs+=" --setenv DSGB10_PF_AB_WO_K0=${DSGB10_PF_AB_WO_K0:--1}"
      eargs+=" --setenv DSGB10_PF_AB_4K=${DSGB10_PF_AB_4K:-0}"
      eargs+=" --setenv DSGB10_TP8_COST=${DSGB10_TP8_COST:-0}"
    else
      eargs+=" --setenv DSGB10_AR_FUSE_RS=${DSGB10_AR_FUSE_RS:-243}"
      eargs+=" --setenv DSGB10_PF_AB_WO_K0=${DSGB10_PF_AB_WO_K0:-2}"
      eargs+=" --setenv DSGB10_PF_AB_4K=${DSGB10_PF_AB_4K:-1}"
      [[ -z ${DSGB10_TP8_COST:-} ]] || eargs+=" --setenv DSGB10_TP8_COST=${DSGB10_TP8_COST}"
    fi
    eargs+=" --setenv DSGB10_PF_DMR_RSB=${DSGB10_PF_DMR_RSB:-6}"
    local v18_enabled=1
    if [[ -n ${DSGB10_V18:-} && ${DSGB10_V18} =~ ^[+-]?[0-9]+$ ]] && (( 10#${DSGB10_V18#[+-]} == 0 )); then
      v18_enabled=0
    fi
    if [[ " $ENGINE_EXTRA_ARGS " =~ [[:space:]]DSGB10_V18=[+-]?0+([[:space:]]|$) ]]; then
      v18_enabled=0
    fi
    if [[ "$v18_enabled" == 1 && -z ${DSGB10_CF_GUMBEL_MLP:-} ]]; then
      eargs+=" --setenv DSGB10_CF_GUMBEL_MLP=1"
    fi
    if [[ "$v18_enabled" == 1 && -z ${DSGB10_TP8_SINGLE_RAIL:-} ]]; then
      eargs+=" --setenv DSGB10_TP8_SINGLE_RAIL=8192"
    fi
    if [[ "$v18_enabled" == 1 && -z ${DSGB10_MARKOV_PKT:-} ]]; then
      eargs+=" --setenv DSGB10_MARKOV_PKT=1"
    fi
    for knob in DSGB10_V17 DSGB10_V18 DSGB10_TP8_W2_PACK288 DSGB10_TP8_PF_UP9 DSGB10_TP8_CED_A2A \
                DSGB10_TP8_DOWN_RG56 DSGB10_TP8_PAIR_COST DSGB10_TP8_COST_V17 \
                DSGB10_TP8_PF_LOCAL_WOB DSGB10_TP8_PF_LOCAL_WOB256 DSGB10_TP8_PF_TOA_XPOSE \
                DSGB10_TP8_PF_LAST39 DSGB10_TP8_PF_SKIP39 \
                DSGB10_TP8_DOWN_RG64 DSGB10_TP8_DRAFT_RG64 DSGB10_TP8_DRAFT_RG64_REG DSGB10_TP8_COST_V18 \
                DSGB10_TP8_DMR_DISCARD DSGB10_TP8_DMR_EF5 DSGB10_TP8_AR_WIDE_V18 \
                DSGB10_TP8_MOE9 DSGB10_PF_W2_P24A DSGB10_TP8_SINGLE_RAIL \
                DSGB10_PF_UP96 DSGB10_PF_LDSM_A DSGB10_PF_SWA_BOUNDARY_AG \
                DSGB10_PF_AB_RAGGED DSGB10_PF_PAIRED DSGB10_PF_PAIRED_SH_SIDE DSGB10_PF_PAIRED_ASYNC_AG0 \
                DSGB10_PF_L2_PERSIST_MIB DSGB10_PF_L2_MISS_NORM DSGB10_PF_MHC_PERS DSGB10_PF_IDX_HIST \
                DSGB10_TP8_PF_M16 DSGB10_TP8_COST_V19 DSGB10_MARKOV_PKT \
                DSGB10_TP8_PF_AB_2K DSGB10_TP8_COST_V20 DSGB10_TP8_GUMBEL_V20 \
                DSGB10_TP8_PF_PAIR127 DSGB10_TP8_PF_COALESCE_US \
                DSGB10_TP8_PF_UNFUSE_2K DSGB10_TP8_MOE9_M1 \
                DSGB10_TP8_PF_TOA_A2A DSGB10_TP8_PF_PACK4 DSGB10_TP8_PF_BURST_US \
                DSGB10_TP8_POLL_GATE DSGB10_TP8_UNFUSED_R5 \
                DSGB10_TP8_COST_V23 DSGB10_TP8_PF_ACCEPT_BATCH DSGB10_TP8_PF_PACK_HEAD \
                DSGB10_TP8_PF_SMALL_OPT; do
      [[ -z ${!knob:-} ]] || eargs+=" --setenv $knob=${!knob}"
    done
  else
    local v18_enabled=1
    if [[ -n ${DSGB10_V18:-} && ${DSGB10_V18} =~ ^[+-]?[0-9]+$ ]] && (( 10#${DSGB10_V18#[+-]} == 0 )); then
      v18_enabled=0
    fi
    if [[ " $ENGINE_EXTRA_ARGS " =~ [[:space:]]DSGB10_V18=[+-]?0+([[:space:]]|$) ]]; then
      v18_enabled=0
    fi
    if [[ "$v18_enabled" == 1 && -z ${DSGB10_CF_GUMBEL_MLP:-} ]]; then
      eargs+=" --setenv DSGB10_CF_GUMBEL_MLP=1"
    fi
    if [[ "$v18_enabled" == 1 && -z ${DSGB10_PF_DMR_RSB:-} ]]; then
      eargs+=" --setenv DSGB10_PF_DMR_RSB=1"
    fi
    if [[ "$v18_enabled" == 1 && -z ${DSGB10_MARKOV_PKT:-} ]]; then
      eargs+=" --setenv DSGB10_MARKOV_PKT=1"
    fi
    for knob in DSGB10_V18 DSGB10_PF_SWA_BOUNDARY_AG DSGB10_PF_CED_A2A \
                DSGB10_PF_LOCAL_WOB DSGB10_PF_LOCAL_WOB256 DSGB10_PF_TOA_XPOSE \
                DSGB10_PF_LAST39 DSGB10_PF_SKIP39 DSGB10_PF_DMR_DISCARD DSGB10_PF_W2_P24A \
                DSGB10_TP4_PF_M16 DSGB10_PF_AB_RAGGED DSGB10_PF_AB_4K DSGB10_PF_AB_WO_K0 DSGB10_PF_DMR_RSB \
                DSGB10_PF_PAIRED DSGB10_PF_L2_PERSIST_MIB DSGB10_PF_PAIRED_SH_SIDE DSGB10_PF_PAIRED_ASYNC_AG0 DSGB10_PF_L2_MISS_NORM DSGB10_PF_MHC_PERS DSGB10_PF_IDX_HIST \
                DSGB10_TP4_DOWN_RG64 DSGB10_TP4_DRAFT_RG64 DSGB10_TP4_DRAFT_RG64_REG \
                DSGB10_MARKOV_PKT DSGB10_PF_AB_2K DSGB10_GUMBEL_V20 \
                DSGB10_PF_PAIR127 DSGB10_PF_COALESCE_US DSGB10_PF_TOA_A2A \
                DSGB10_PF_PACK4 DSGB10_PF_BURST_US DSGB10_UNFUSED_R5 \
                DSGB10_PF_ACCEPT_BATCH DSGB10_PF_PACK_HEAD DSGB10_PF_SMALL_OPT; do
      [[ -z ${!knob:-} ]] || eargs+=" --setenv $knob=${!knob}"
    done
    [[ "${DSGB10_AR_FUSE_RS+x}" == x ]] && eargs+=" --setenv DSGB10_AR_FUSE_RS=${DSGB10_AR_FUSE_RS}"
  fi
  # Forward cross-rank collective, prefill, and confidence overrides consistently on both TP=4 and TP=8.
  for knob in DSGB10_PF_W2_DMR DSGB10_PF_AB_FFN DSGB10_PF_AB_WOB3 DSGB10_PF_AB_WO \
              DSGB10_PF_WOA_FP8 DSGB10_PF_WOA_PQ DSGB10_PF_ATTN64 DSGB10_PF_SUM4_FUSE \
              DSGB10_AR_BULK DSGB10_DRAFT_AR_BULK DSGB10_WIDE_S DSGB10_WIDE_SMIN \
              DSGB10_PAUSE_DRAIN DSGB10_DSPARK_SKIP_ZERO DSGB10_BATCH_MAX_STEP_US \
              DSGB10_CF_GUMBEL_MLP DSGB10_DOWN_RG32 DSGB10_PF_PROFILE DSGB10_GREEN_CTX \
              DSGB10_STATE_BATCH_COPY; do
    [[ "${!knob+x}" == x ]] && eargs+=" --setenv $knob=${!knob}"
  done
  if [[ "$TP_RANKS" == 8 && "$v18_enabled" == 1 ]]; then
    eargs+=" --setenv DSGB10_L2PF=${DSGB10_L2PF:-d:d0=50,da=40,db=60,dh=35/c0:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=45,w2=35,w3=20,w3i=35,w4=40,p4=12,q4=sh13/c1:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=55+8,w2=40,w3=20,w3i=38,w4=45+3,p4=14,q4=sh13/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60/c3:plan=wqa+wqb+woa+wob+gate+sh13,u1=wqb,u2=wob,u3=wob,u4=sh13,w1=54,w4=22,p4=16,q4=gate,pr=32}"
  else
    eargs+=" --setenv DSGB10_L2PF=${DSGB10_L2PF:-d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60/c3:plan=wqa+wqb+woa+wob+gate+sh13,u1=wqb,u2=wob,u3=wob,u4=sh13,w1=54,w4=22,p4=16,q4=gate,pr=32}"
  fi
  eargs+=" --setenv DSGB10_PF_TUNE=hc,small,down=2560 --prefill-rows $prefill_rows --ring-cap 16777216"
  eargs+=" --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_DYN=5 --setenv DSGB10_DRAFT_MAXB=${DSGB10_DRAFT_MAXB:-4}"
  eargs+=" --setenv DSGB10_TOP2=1.5,0.2,1.3,1.1,0.05,3.5"
  eargs+=" --setenv DSGB10_REUSE_EXACT=1 --setenv DSGB10_HEADG=2 --setenv DSGB10_GATE_SEP=1"
  if [[ "$GSAMPLE" != 0 ]]; then
    eargs+=" --setenv DSGB10_GSAMPLE=$GSAMPLE --setenv DSGB10_GCOUPLE=$GCOUPLE"
  fi
  if [[ "$COPY_DRAFTS" == 1 ]]; then
    eargs+=" --setenv DSGB10_COPY=1 --setenv DSGB10_COPY_LOG=1 --setenv DSGB10_COPY_ENTER=32"
    eargs+=" --setenv DSGB10_COPY_SHARED=0 --setenv DSGB10_COPY_ROWS=64"
    eargs+=" --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 --setenv DSGB10_BATCH_EXACT=1"
    eargs+=" --setenv DSGB10_EXACT_SOLO=${DSGB10_EXACT_SOLO:-136} --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1"
    [[ -z ${DSGB10_COPY_N0:-} ]] || eargs+=" --setenv DSGB10_COPY_N0=${DSGB10_COPY_N0}"
  fi
  if [[ "$ATTIC" == 0 || "$ATTIC" == off || "$ATTIC" == false ]]; then
    eargs+=" --setenv SPARK_ATTIC=0"
  else
    eargs+=" --setenv SPARK_ATTIC=1 --setenv SPARK_ATTIC_SOCK=$SPARK_ATTIC_SOCK --setenv SPARK_ATTIC_KEY_FILE=$SPARK_ATTIC_KEY_FILE"
  fi
  [[ -z "$ENGINE_EXTRA_ARGS" ]] || eargs+=" $ENGINE_EXTRA_ARGS"

  local fargs="--tokenizer $CHECKPOINT_DIR/tokenizer.json --encoding $ENCODING --model-name $MODEL_NAME"
  fargs+=" --max-tokens $MAX_TOKENS --table-sessions $TABLE_SESSIONS --table-tokens $TABLE_TOKENS"
  if [[ "$VISION" == 1 ]]; then
    fargs+=" --vision-addr $(vision_addr) --max-image-rows $VISION_MAX_ROWS --max-image-rows-in-flight $VISION_MAX_ROWS_IN_FLIGHT"
  fi
  [[ "$PREDICTION" != 1 ]] || fargs+=" --prediction"
  [[ "$THINKING" != 1 ]] || fargs+=" --thinking"
  [[ -z "$TEMPERATURE" ]] || fargs+=" --temperature $TEMPERATURE"
  [[ -z "$TOP_P" ]] || fargs+=" --top-p $TOP_P"
  [[ -z "$BODY_TIMEOUT_S" ]] || fargs+=" --body-timeout-s $BODY_TIMEOUT_S"
  [[ -z "$FRONT_EXTRA_ARGS" ]] || fargs+=" $FRONT_EXTRA_ARGS"
  export DSGB10_SESSION_DISK="$SESSION_DISK"

  local resolved_fleet
  resolved_fleet=$(resolve_fleet_file)
  export FLEET="$resolved_fleet"
  if [[ "$TP_RANKS" == 8 || -z ${DSGB10_BIN:-} ]]; then
    export DSGB10_BIN="$ENGINE_DIR/$ENGINE_BUILD_DIR/server/dsgb10_rank"
  fi
  export DSGB10_ADDR="$addrs"
  export DSGB10_PORT="$PORT"
  [[ "$PORT" != 8888 ]] || export DSGB10_PROD=1
  export DSGB10_KEY_FILE="$API_KEY_FILE"
  export DSGB10_ENGINE_ARGS="$eargs"
  export DSGB10_FRONT_ARGS="$fargs"

  # dsfront's memory guard (frontend/src/pressure.rs): on/off and, where set, its thresholds.
  export DSGB10_MEMORY_GUARD="$MEMORY_GUARD"
  local gv
  for gv in WARN_MIB PROTECT_MIB DRAIN_MIB CRITICAL_MIB HYSTERESIS_MIB RECOVER_S; do
    local cv="MEMORY_GUARD_$gv"
    if [[ -n "${!cv}" ]]; then
      [[ "${!cv}" =~ ^[0-9]+$ ]] || fail E_CONFIG "$cv=${!cv} must be a whole number."
      export "DSGB10_MEMORY_GUARD_$gv=${!cv}"
    else
      unset "DSGB10_MEMORY_GUARD_$gv" || true
    fi
  done
}

run_smoke_test() {
  local host
  host=$(primary_lan_addr)
  local base="http://${host}:${PORT}"
  local auth_args=()
  if [[ "$API_KEY_FILE" != none ]]; then
    auth_args=(-H "Authorization: Bearer $(cat "$API_KEY_FILE")")
  fi

  log "Running smoke test against $base ..."
  curl -fsS --max-time 10 "$base/health" >/dev/null || fail E_SMOKE "/health failed on $base"

  local models
  models=$(curl -fsS --max-time 10 "${auth_args[@]}" "$base/v1/models") || fail E_SMOKE "/v1/models failed"
  [[ "$models" == *"$MODEL_NAME"* ]] || fail E_SMOKE "/v1/models missing $MODEL_NAME: $models"

  local oai
  oai=$(curl -fsS --max-time 30 "${auth_args[@]}" "$base/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with one word: pong\"}],\"max_tokens\":16,\"temperature\":0}") \
    || fail E_SMOKE "OpenAI /v1/chat/completions failed"
  [[ "${oai,,}" == *"pong"* ]] || fail E_SMOKE "OpenAI reply did not contain 'pong': $oai"

  local ant_auth=()
  if [[ "$API_KEY_FILE" != none ]]; then
    ant_auth=(-H "x-api-key: $(cat "$API_KEY_FILE")")
  fi
  local ant
  ant=$(curl -fsS --max-time 30 "${ant_auth[@]}" "$base/v1/messages" \
    -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
    -d "{\"model\":\"$MODEL_NAME\",\"max_tokens\":16,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Reply with one word: pong\"}]}") \
    || fail E_SMOKE "Anthropic /v1/messages failed"
  [[ "${ant,,}" == *"pong"* ]] || fail E_SMOKE "Anthropic reply did not contain 'pong': $ant"

  local metrics
  metrics=$(curl -fsS --max-time 10 "$base/metrics") || fail E_SMOKE "/metrics failed"
  [[ "$metrics" == *"tensorfold:max_context_tokens"* ]] || fail E_SMOKE "/metrics missing expected counters"

  log "Smoke test passed: OpenAI /v1/chat/completions, Anthropic /v1/messages, and /metrics all healthy on $base."
}
