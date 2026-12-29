#!/bin/bash
# A box that goes away while the service runs (it loses power, or its network): service.sh must wait for
# it and serve again once it is back. Runs on one Linux box without a GPU, a ring or a build: the ranks,
# dsfront, ssh, scp, pgrep and pkill are stand-ins, every "box" is a directory, and each case has its own
# HOME, so nothing here reaches a real rank, a real box or the service's own files.
#   engine/server/tests/peer_loss_test.sh            # the cases run at the same time; about a minute
#   SVC_DIR=<another engine/server> .../peer_loss_test.sh   # the same cases against another service.sh
set -u
D=${SVC_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
TOP=$(mktemp -d "${PL_DIR:-/tmp}/pl.XXXXXX") || exit 2  # short: Unix sockets
CASES=(outage first_start crash_loop stop_waiting)

stand_ins() {  # $T: the case's directory
  mkdir -p "$T/shim" "$T/src/engine/server/tools" "$T/boxA" "$T/boxB" "$T/boxC" "$T/r0"
  cp "$D/service.sh" "$D/ringlock.sh" "$D/fleet.sh" "$T/src/engine/server/"
  cp "$D/tools/evict_cache.py" "$T/src/engine/server/tools/"
  # the pauses between restarts, shortened; the number of restarts stays
  sed -i 's/^ENGINE_DELAYS=(.*)/ENGINE_DELAYS=(1 1 1 1 1)/' "$T/src/engine/server/service.sh"
  grep -q '^ENGINE_DELAYS=(1 1 1 1 1)' "$T/src/engine/server/service.sh" || return 1

  cat > "$T/shim/ssh" <<'E'
#!/bin/bash
while [ "$1" = -o ]; do shift 2; done
host=$1
shift
if [ -e "$PL_T/down.$host" ]; then
  echo "ssh: connect to host $host port 22: No route to host" >&2
  exit 255
fi
cd "$PL_T/$host" && HOME=$PL_T/$host exec bash -c "$*"
E
  cat > "$T/shim/scp" <<'E'
#!/bin/bash
src=${*: -2:1} dst=${*: -1}
[ -e "$PL_T/down.${dst%%:*}" ] && exit 255
cp "$src" "$PL_T/${dst%%:*}/${dst#*:}"
E
  cat > "$T/shim/pgrep" <<'E'
#!/bin/bash
p=$(cat "$HOME/rank.pid" 2> /dev/null) && kill -0 "$p" 2> /dev/null && echo "$p"
E
  cat > "$T/shim/pkill" <<'E'
#!/bin/bash
p=$(cat "$HOME/rank.pid" 2> /dev/null) || exit 1
[ "$1" = -9 ] && kill -9 "$p" 2> /dev/null || kill "$p" 2> /dev/null
E
  cat > "$T/rank" <<'E'
#!/usr/bin/env python3
# A rank's stand-in (service.sh looks for --disk-tag in the binary). Rank 0 listens, and exits as an
# aborted one does when told to; a worker leaves once the rank 0 it has seen is gone.
import os, signal, socket, sys, time
t, home = os.environ["PL_T"], os.environ["HOME"]
def alive(p):
    try:
        os.kill(int(p), 0)
        return True
    except (OSError, ValueError):
        return False
def read(f):
    try:
        return open(f).read()
    except OSError:
        return ""
open(home + "/rank.pid", "w").write(str(os.getpid()))
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
if sys.argv[sys.argv.index("--rank") + 1] == "0":
    open(t + "/r0.pid", "w").write(str(os.getpid()))
    s = socket.socket(socket.AF_UNIX)
    s.bind(sys.argv[sys.argv.index("--socket") + 1])
    s.listen()
    time.sleep(0.5)  # long enough for the workers to see it: they then leave with it, and need no reaping
    while not os.path.exists(t + "/abort"):
        time.sleep(0.1)
    if not os.path.exists(t + "/abort_always"):
        os.unlink(t + "/abort")
    print("comm: rank 0 work completion error transport retry counter exceeded (wr_id 0)", flush=True)
    os._exit(134)
seen = False
while True:
    up = alive(read(t + "/r0.pid"))
    if seen and not up:
        os._exit(1)
    seen = seen or up
    time.sleep(0.1)
E
  cat > "$T/front" <<'E'
#!/bin/bash
[ "$1" = serve ] || exit 1
trap 'exit 0' TERM
while :; do sleep 0.2; done
E
  chmod +x "$T/shim/"* "$T/rank" "$T/front"
  cat > "$T/fleet.conf" <<'E'
GID_INDEX=3
BIN_DIR=~/bin
LOG_DIR=~/logs
SERVICE_DIR=~/service
RING_LOCK=~/ring.lock
RANK1_SSH=boxA
RANK2_SSH=boxB
RANK3_SSH=boxC
E
}

svc() { bash "$T/src/engine/server/service.sh" "$@"; }
st() { cat "$T/r0/service/run/state" 2> /dev/null; }
is() { [ "$(st | cut -d' ' -f1)" = "$1" ]; }
says() { [[ "$(st)" == *"$1"* ]]; }
until_() {  # seconds command...
  local end=$((SECONDS + $1))
  shift
  until "$@"; do
    ((SECONDS < end)) || return 1
    sleep 0.25
  done
}
ok() { echo "ok   $C: $*"; }
bad() {
  echo "FAIL $C: $* (state: $(st))"
  BAD=1
}
expect() {  # what, then until_'s arguments
  local what=$1
  shift
  if until_ "$@"; then ok "$what"; else bad "$what"; fi
}
starts() { grep -c "engine started" "$T/r0/service/logs/service.log"; }
lose_boxB() {  # its power goes: its rank with it; rank 0's next work request then fails
  touch "$T/down.boxB"
  kill -9 "$(cat "$T/boxB/rank.pid")"
  touch "$T/abort"
}

case_outage() {
  svc start > /dev/null
  expect "serves" 20 is serving
  lose_boxB
  expect "names the lost box" 20 says "waiting for rank 2 (boxB)"
  sleep 25  # longer than the give-up takes (crash_loop, first_start)
  is restarting && ok "still waits 25 s later" || bad "still waits 25 s later"
  [[ "$(cat "$T/r0/service/run/restarts")" == "1 restarts"* ]] && ok "one failure counted" ||
    bad "one failure counted: $(cat "$T/r0/service/run/restarts")"
  rm "$T/down.boxB"
  expect "serves again once it is back" 20 is serving
  [ "$(starts)" = 2 ] && ok "one engine start for it" || bad "one engine start for it: $(starts) in all"
}
case_first_start() {  # never served: a wrong address must still end in "failed"
  touch "$T/down.boxB"
  svc start > /dev/null
  expect "a box that never answered: gives up" 60 is failed
}
case_crash_loop() {  # every box up: an engine that aborts at every start must still end in "failed"
  svc start > /dev/null
  expect "serves" 20 is serving
  touch "$T/abort_always" "$T/abort"
  expect "an engine that keeps aborting: gives up" 75 is failed
}
case_stop_waiting() {
  svc start > /dev/null
  expect "serves" 20 is serving
  lose_boxB
  expect "waits" 20 says "waiting for rank 2 (boxB)"
  svc stop > /dev/null
  is stopped && ok "stop ends the wait" || bad "stop ends the wait"
}

run_case() {
  C=$1 T=$TOP/$1 BAD=0
  stand_ins || {
    bad "cannot set up"
    return 1
  }
  export PL_T=$T HOME=$T/r0 PATH=$T/shim:$PATH FLEET=$T/fleet.conf TP_RANKS=4
  export DSGB10_BIN=$T/rank DSGB10_FRONT_BIN=$T/front DSGB10_KEY_FILE=none MIN_AVAIL_GIB=1 START_WAIT=0 AWAY_S=2
  unset DSGB10_HOME DSGB10_MOCK RING_LOCK DSGB10_PROD DSGB10_PORT DSGB10_ADDR ENGINE_BUILD_DIR FABRIC_MODE MAX_FAILS FAIL_WINDOW
  [ "$(type -P ssh)" = "$T/shim/ssh" ] && [ "$(type -P pkill)" = "$T/shim/pkill" ] || {
    bad "the stand-ins are not first in PATH"
    return 1
  }
  "case_$1"
  svc stop > /dev/null 2>&1
  return "$BAD"
}

pids=() rc=0
for c in "${CASES[@]}"; do
  (run_case "$c") > "$TOP/$c.out" 2>&1 &
  pids+=($!)
done
for i in "${!pids[@]}"; do
  wait "${pids[i]}" || rc=1
  cat "$TOP/${CASES[i]}.out"
done
if [ "$rc" = 0 ]; then
  rm -rf "$TOP"
  echo "peer_loss_test: all passed"
else
  echo "peer_loss_test: FAILED; logs: $TOP/<case>/r0/service/logs/service.log"
fi
exit "$rc"
