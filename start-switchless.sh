#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 on four DGX Sparks cabled as a direct ConnectX-7 ring without a
# switch (./start.sh is the switch variant).
#
# Disables one-hop switch collectives (DSGB10_RING_DIRECT and DSGB10_RING_RSBAL stay off) so each
# rank sends to its two ring neighbours and they relay to the opposite rank. List WORKER, WORKER2,
# and WORKER3 in physical ring order and point FLEET_FILE at your switchless ring fleet.conf.
#
# Usage:
#   ./start-switchless.sh [start|restart] [--install-cuda-13-5]
#   DRY_RUN=1 ./start-switchless.sh
set -euo pipefail
case "${1:-}" in
  help|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
esac

export FABRIC_MODE=ring
exec "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/start.sh" "$@"
