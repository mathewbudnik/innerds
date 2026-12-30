#!/bin/bash
# Run Blender in background mode, with at most BL_SLOTS (default 2) copies running at once on this
# machine across every agent. Waits for a free slot, then runs:
#
#   blender -b --factory-startup --disable-autoexec --python-exit-code 1 "$@"
# so a script that fails makes this command fail too.
#
# Examples
#   tools/blender-run.sh --python build.py -- --out /abs/dir
#   tools/blender-run.sh /abs/model.blend --python tools/bl_review.py -- --out /abs/dir
#
# A render that may take longer than two minutes should be started in the background
# (or with a longer tool timeout), because the wait for a slot counts too.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOCKS="$ROOT/.locks/blender"
SLOTS="${BL_SLOTS:-2}"   # two: each render holds GPU memory, and this machine has 16 GB shared with the GPU
BLENDER="${BLENDER_BIN:-/opt/homebrew/bin/blender}"
mkdir -p "$LOCKS"
trap 'exit 143' TERM INT

while true; do
  for i in $(seq 1 "$SLOTS"); do
    SLOT="$LOCKS/slot-$i"
    if mkdir "$SLOT" 2>/dev/null; then
      echo $$ > "$SLOT/pid"
      trap 'rm -rf "$SLOT"' EXIT
      "$BLENDER" -b --factory-startup --disable-autoexec --python-exit-code 1 "$@"
      exit $?
    fi
  done
  # Free slots whose owner is gone (a killed run leaves its folder behind).
  for d in "$LOCKS"/slot-*; do
    [ -d "$d" ] || continue
    if [ -f "$d/pid" ]; then
      kill -0 "$(cat "$d/pid")" 2>/dev/null || rm -rf "$d"
    else
      # A slot being claimed right now has no pid file for an instant; only clear it if it is old.
      [ -n "$(find "$d" -maxdepth 0 -mmin +2 2>/dev/null)" ] && rm -rf "$d"
    fi
  done
  sleep 2
done
