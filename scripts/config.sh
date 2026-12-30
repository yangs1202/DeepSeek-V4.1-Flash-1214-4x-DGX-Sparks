#!/usr/bin/env bash
# Default configuration for DeepSeek-V4.1-Flash-1214 on four or eight DGX Sparks.
# Copy scripts/local.sh.example to scripts/local.sh to override locally (gitignored).
# Exported environment variables always take precedence over scripts/local.sh.

# --- Nodes (rank 0 is this Spark) -------------------------------------------------------------------------------------
: "${TP_RANKS:=4}"
: "${WORKER:=spark2}"
: "${WORKER2:=spark3}"
: "${WORKER3:=spark4}"
case "$TP_RANKS" in
  4)
    : "${ENGRAM_RAM:=0}"
    : "${FLEET_FILE:=$HOME/fleet.conf}"
    : "${ENGINE_BUILD_DIR:=engine/build}"
    ;;
  8)
    : "${ENGRAM_RAM:=1}"
    : "${WORKER4:=spark5}"
    : "${WORKER5:=spark6}"
    : "${WORKER6:=spark7}"
    : "${WORKER7:=spark8}"
    : "${FLEET_FILE:=$HOME/fleet-tp8.conf}"
    : "${ENGINE_BUILD_DIR:=engine/build-tp8}"
    : "${LOG_ARCHIVE_DIR:=$HOME/dsgb10/archives-tp8}"
    : "${VISION_REMOTE_DIR:=dsgb10/vision-tp8}"
    export WORKER WORKER2 WORKER3 WORKER4 WORKER5 WORKER6 WORKER7
    ;;
  *) printf '[E_CONFIG] TP_RANKS must be 4 or 8 (got: %s)\n' "$TP_RANKS" >&2; exit 1 ;;
esac
export TP_RANKS ENGINE_BUILD_DIR

# --- Fabric: switch (default, ./start.sh) or ring (./start-switchless.sh) ---------------------------------------------
: "${FABRIC_MODE:=switch}"          # switch | ring
if [[ "$TP_RANKS" == 8 && "$FABRIC_MODE" != switch ]]; then
  printf '[E_CONFIG] TP=8 requires FABRIC_MODE=switch (got: %s)\n' "$FABRIC_MODE" >&2
  exit 1
fi
: "${NEXT_DEV0:=rocep1s0f1}"        # switch: both rails on f1; ring: f0 -> next, f1 <- prev
: "${NEXT_DEV1:=roceP2p1s0f1}"
: "${PREV_DEV0:=rocep1s0f1}"
: "${PREV_DEV1:=roceP2p1s0f1}"
: "${GID_INDEX:=3}"

# --- Checkpoint and rank weight files ---------------------------------------------------------------------------------
: "${DERISKED:=0}"                  # 0 = deepseek-ai/DeepSeek-V4.1-Flash-1214; 1 = Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8
if [[ "$DERISKED" == 1 ]]; then
  : "${HF_REPO:=Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8}"
  : "${HF_REVISION:=aa4197369d1c97db667bf5ae2f0cdd40b8489311}"
  : "${MODEL_NAME:=DeepSeek-V4.1-Flash-1214-DERISKED-FP8}"
  : "${CHECKPOINT_DIR:=$HOME/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-FP8}"
  : "${WEIGHTS_SUBDIR:=ds41f-1214-derisked}" # stored at ~/dsgb10/{weights,engram}/$WEIGHTS_SUBDIR on every rank
elif [[ "$DERISKED" == 0 ]]; then
  : "${HF_REPO:=deepseek-ai/DeepSeek-V4.1-Flash-1214}"
  : "${HF_REVISION:=8108c1f477ea07125394e8be834696f6f9b13cfe}"
  : "${MODEL_NAME:=DeepSeek-V4.1-Flash-1214}"
  : "${CHECKPOINT_DIR:=$HOME/models/hf/DeepSeek-V4.1-Flash-1214}"
  : "${WEIGHTS_SUBDIR:=ds41f-1214}"   # stored at ~/dsgb10/{weights,engram}/$WEIGHTS_SUBDIR on every rank
else
  printf '[E_CONFIG] DERISKED must be 0 or 1 (got: %s)\n' "$DERISKED" >&2
  exit 1
fi
if [[ "$DERISKED" == 1 && "$CHECKPOINT_DIR" == "$HOME/models/hf/DeepSeek-V4.1-Flash-1214" ]]; then
  printf '[E_CONFIG] DERISKED=1 cannot reuse the regular CHECKPOINT_DIR (%s); remove CHECKPOINT_DIR from scripts/local.sh or set a separate path.\n' "$CHECKPOINT_DIR" >&2
  exit 1
fi
if [[ "$TP_RANKS" == 8 && "$WEIGHTS_SUBDIR" != *-tp8 ]]; then
  WEIGHTS_SUBDIR+="-tp8"
fi

# --- Endpoint ---------------------------------------------------------------------------------------------------------
: "${PORT:=8888}"
: "${API_KEY_FILE:=none}"           # none = unauthenticated LAN serving; or path to a mode-600 key file
: "${LISTEN_ADDRS:=auto}"           # auto = loopback + all local non-docker IPv4 addresses, or space-separated list
: "${MAX_CTX:=1048576}"
: "${MAX_TOKENS:=262144}"             # default and cap for per-request max_tokens (--max-tokens; dsfront default is 32768)
: "${SLOTS:=16}"
: "${BIG_SLOTS:=16}"
: "${ENCODING:=1214}"               # 1214 = DeepSeek-V4.1-Flash-1214 tokenize_prompt (prompt-injection safe)
: "${PREDICTION:=1}"                # 1 = accept OpenAI `prediction` copy-draft field
: "${THINKING:=0}"                  # 0 = off unless requested; 1 = on by default
: "${TEMPERATURE:=}"                # empty = dsfront default (1.0); or explicit server default temperature
: "${TOP_P:=}"                      # empty = dsfront default (0.95); or explicit server default top_p
: "${BODY_TIMEOUT_S:=600}"          # max seconds to receive an HTTP request body (--body-timeout-s; 0 = off)
: "${SESSION_DISK:=1}"              # 1 = persist/spill sessions on disk; 0 = RAM-only privacy mode (--disk-gib 0 --keep-gib 0, no table file)
: "${TABLE_SESSIONS:=512}"          # frontend prefix-reuse table session cap (--table-sessions)
: "${TABLE_TOKENS:=16777216}"       # frontend prefix-reuse table aggregate token cap (--table-tokens)
: "${SESSION_MARGIN_GIB:=}"         # host/device headroom kept outside the session store (auto: 4; relaxes toward 2 GiB if store < 1 GiB)
: "${ATTIC:=auto}"                  # spark-attic display carveout (+2 GiB/rank CUDA VMM): auto | 1 | 0
: "${SPARK_ATTIC_SOCK:=/run/spark-attic/attic.sock}"
: "${SPARK_ATTIC_KEY_FILE:=/etc/spark-attic/key}"

# --- Vision & video side-encoder (rank 0 unless VISION_HOST, ~1 GB GPU) -------------------------------------------------
: "${VISION:=1}"                    # 1 = enable image & video input via tools/vision/vision_encoder.py
: "${VISION_PORT:=18950}"           # TCP port for the vision side-encoder (loopback, or VISION_BIND with VISION_HOST)
: "${VISION_MAX_IMAGES:=50}"        # max images/frames per request (up to 100)
: "${VISION_MAX_ROWS:=55000}"       # max image tokens per request (~50 full-res images)
: "${VISION_MAX_ROWS_IN_FLIGHT:=55000}"
: "${VISION_CACHE_MB:=1024}"        # host-RAM cache of encoded image rows, keyed by image sha256 (0 = off)
: "${VISION_ADAPTIVE_TOKENS:=0}"    # 1 = smoothly lower per-image token cap to fit max_rows instead of HTTP 400
: "${VISION_IDLE_UNLOAD_S:=0}"      # 0 = keep vision weights resident; >0 = unload after idle seconds
: "${VISION_MALLOC_TUNING:=1}"      # 1 = bound glibc malloc arenas (MALLOC_ARENA_MAX=2) for vision sidecar
: "${VISION_WARMUP:=}"              # empty = default warm-up; 0 = skip warm-up; 1 = explicit warm-up (warns if VISION_IDLE_UNLOAD_S>0)
: "${VISION_PYTHON:=auto}"          # auto = find python with torch+numpy+PIL+safetensors, or explicit path
: "${VISION_HOST:=}"                # empty = run the encoder on rank 0; or an SSH target (e.g. the value of WORKER3) to run it there
: "${VISION_BIND:=}"                # with VISION_HOST: a private IPv4 address of that host to listen on (use its fabric address)
: "${VISION_REMOTE_DIR:=dsgb10/vision}" # with VISION_HOST: staging dir on that host, relative to its home
: "${VISION_REMOTE_PYTHON:=}"       # with VISION_HOST: python on that host with torch+numpy+PIL+safetensors+av (empty = VISION_PYTHON when it is a path)

# --- Memory guard (dsfront on rank 0; empty = built-in default) -------------------------------------------------------
: "${MEMORY_GUARD:=1}"              # 0 = admit everything regardless of MemAvailable
: "${MEMORY_GUARD_WARN_MIB:=}"      # default 4096
: "${MEMORY_GUARD_PROTECT_MIB:=}"   # default 3072: requests with images or video are refused below this
: "${MEMORY_GUARD_DRAIN_MIB:=}"     # default 2048: all new requests are refused below this
: "${MEMORY_GUARD_CRITICAL_MIB:=}"  # default 1536
: "${MEMORY_GUARD_HYSTERESIS_MIB:=}" # default 512: a level is left only above its threshold plus this
: "${MEMORY_GUARD_RECOVER_S:=}"     # default 10: ...held for this many seconds

# --- Engine optimization stack (DeepSeek-V4.1-Flash on GB10) ---------------------------------------------------------
: "${OEA:=off}"                       # off = strictly lossless multi-user MoE; set 4,12,9 for +15-16% c16 tok/s
: "${NON_BOS_GUARD:=0}"               # 1 = opt-in: mask 22 BOS-spine experts (19 layers) for non-BOS tokens to prevent short-prompt stutter/collapse
: "${END_EARLY:=1}"                 # 1 = send DONE on the step a request finishes (DSGB10_END_EARLY=1, lossless)
: "${LOW_POWER_WAITS:=0}"           # 1 = the engine's busy host threads wait in WFET between polls instead of spinning (same tokens, cooler CPU)
: "${COPY_DRAFTS:=1}"
: "${GSAMPLE:=2}"
: "${GCOUPLE:=0}"
: "${CF_MLP_FILE:=~/cfmlp_cml.bin}"
: "${ENGINE_EXTRA_ARGS:=}"
: "${FRONT_EXTRA_ARGS:=}"

# --- Operations -------------------------------------------------------------------------------------------------------
: "${DRY_RUN:=0}"
: "${REBUILD:=0}"                   # 1 = force rebuild of engine and frontend binaries
: "${INSTALL_CUDA_135:=0}"          # 1 = build with CUDA 13.5, installed side-by-side on rank 0 if missing (driver untouched)
if [[ "$INSTALL_CUDA_135" != 0 && "$INSTALL_CUDA_135" != 1 ]]; then
  printf '[E_CONFIG] INSTALL_CUDA_135 must be 0 or 1 (got: %s)\n' "$INSTALL_CUDA_135" >&2
  exit 1
fi
: "${AUTO_DOWNLOAD:=1}"             # 1 = auto-download, convert, and distribute 1214 weights if missing
: "${FORCE_PREPARE:=0}"             # 1 = force re-conversion even if rank files already exist
: "${SKIP_SMOKE:=0}"
: "${LOG_KEEP:=10}"
: "${LOG_ARCHIVE_DIR:=$HOME/dsgb10/archives}"
