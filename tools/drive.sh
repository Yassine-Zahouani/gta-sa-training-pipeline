#!/bin/bash
# usage: tools/drive.sh <outlog> <teacher_drive args...>  - focus GTA, then run teacher_drive
# (needs an administrator shell: the game runs as administrator)
T="$(cd "$(dirname "$0")" && pwd)"; out="$1"; shift
cd "$T/.."
export GTA_DIR="${GTA_DIR:-D:/games/GTA San Andreas}"      # your game folder
PY=".venv/Scripts/python.exe"
FOCUS() { powershell -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$T/focus_gta.ps1")"; }

# Wait for the game (it may be restarting), for its scripts to be writing the log, and
# for the camera plugin to deliver NEW frames: on 2026-12-13 the game sat on its pause
# menu with scripts and log still running but nothing rendered, and a whole evaluation
# was driven on one frozen image. Until the camera is live, nothing is driven.
wait_for_game() {
  local told="" menu=""
  until powershell -NoProfile -Command "if (Get-Process gta_sa -ErrorAction SilentlyContinue) {exit 0} else {exit 1}"; do sleep 15; done
  until [ $(( $(date +%s) - $(stat -c %Y "$GTA_DIR/cleo_redux.log") )) -lt 10 ]; do
    FOCUS > /dev/null; sleep 15
  done
  FOCUS
  until PYTHONPATH=. $PY tools/camera_alive.py 3 > /dev/null; do
    [ -z "$told" ] && echo "[drive] $(date +%H:%M) game is not rendering (pause menu?): waiting - click Resume in the game" | tee -a "$out"
    told=1
    FOCUS > /dev/null; sleep 20
  done
  [ -n "$told" ] && echo "[drive] $(date +%H:%M) game rendering again" | tee -a "$out"
  # The camera already renders at the main menu; the control script only starts once
  # a save is loaded (2026-12-13: a drive started at the menu and failed).
  until PYTHONPATH=. $PY -c "from src.gta_sa.control import find_control_event as f; f('$GTA_DIR/cleo_redux.log')" > /dev/null 2>&1; do
    [ -z "$menu" ] && echo "[drive] $(date +%H:%M) game is at the menu: waiting for a loaded save" | tee -a "$out"
    menu=1; sleep 15
  done
}

for attempt in 1 2 3; do
  wait_for_game
  PYTHONUNBUFFERED=1 PYTHONPATH=. timeout ${DRIVE_TIMEOUT:-100m} $PY -W ignore -m src.gta_sa.teacher_drive --log "$GTA_DIR/cleo_redux.log" --enabled "$@" > "$out" 2>&1
  rc=$?
  echo "exit $rc" >> "$out"
  # 3 = the camera stalled mid-drive: the run kept its earlier episodes only if it
  # saved them; rerun it from the start once the game renders again.
  # 1 with a ControlError: the game stopped answering (paused / reloading) - same treatment.
  if [ $rc = 1 ] && grep -q "ControlError" "$out"; then rc=3; fi
  [ $rc != 3 ] && break
  echo "[drive] camera stalled mid-drive (attempt $attempt): rerunning once the game renders" | tee -a "$out.stalls"
done
