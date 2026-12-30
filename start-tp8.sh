#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 on spark1..spark8 (TP=8, two switched RoCE rails).
# Run on spark1. WORKER through WORKER7 default to spark2..spark8 in scripts/config.sh.
# Override them in scripts/local.sh or the environment and match RANK1_SSH..RANK7_SSH.
# TP=8 defaults to 16 full slots even with a TP=4 local.sh. To override,
# use e.g. SLOTS=10 BIG_SLOTS=10 ./start-tp8.sh.
#
# Copy ds41f-4xgx10-switchless/fleet/tp8-switch.conf.example to ~/fleet-tp8.conf.
# spark8 is a placeholder. Configure 10.80.0.8 and 10.81.0.8, passwordless SSH
# alias spark8 and kho=off, then remove the PLACEHOLDER line from the copy.
# Stop TP=4 before bringing up TP=8 on the same hardware.
#
# Usage:
#   DRY_RUN=1 ./start-tp8.sh      Preview the plan (uses the example if the default file is absent)
#   ./start-tp8.sh dry-run
#   ./start-tp8.sh [start|restart] [--install-cuda-13-5]
#   ./start-tp8.sh status
#   ./start-tp8.sh stop [--forget]
set -euo pipefail
case "${1:-}" in
  help|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
  dry-run|--dry-run) export DRY_RUN=1; shift ;;
esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${FABRIC_MODE:-switch} != switch ]]; then
  echo '[E_CONFIG] TP=8 requires FABRIC_MODE=switch.' >&2
  exit 1
fi
export TP_RANKS=8 FABRIC_MODE=switch
if [[ ${DRY_RUN:-0} == 1 && -z ${FLEET_FILE:-} && ! -f "$HOME/fleet-tp8.conf" ]]; then
  FLEET_FILE="$root/ds41f-4xgx10-switchless/fleet/tp8-switch.conf.example"
fi
export FLEET_FILE="${FLEET_FILE:-$HOME/fleet-tp8.conf}"
# load_config exports WORKER..WORKER7 after applying local.sh and caller overrides.
case "${1:-start}" in
  stop|status) action=$1; shift; exec "$root/$action.sh" "$@" ;;
  *) exec "$root/start.sh" "$@" ;;
esac
