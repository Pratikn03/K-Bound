#!/bin/zsh
# Waits until the Office-Home job has ended, then runs the timing alone on the Apple GPU.
# It only reads the log and the process list. It never stops or signals another process.
HERE="${0:A:h}"; ROOT="${HERE:h:h:h}"
PY="${KBOUND_PYTHON:-$HOME/.venv_wilds/bin/python}"
JOB="officehome_june"
LOG="$ROOT/KBound_Revision_R1_Final/_work_backup/reruns/$JOB/run_all.log"
say() { print -r -- "$(date '+%Y-%m-%d %H:%M:%S') [waiter] $*"; }
clean() { sed -l -e "s|$ROOT|<repo>|g" -e "s|$HOME|<home>|g"; }

say "waiting for the Office-Home job"
while true; do
  if grep -Eq '^(ALL DONE|STOPPED)' "$LOG" 2>/dev/null; then say "the Office-Home log says it has ended"; break; fi
  if ! pgrep -f "$JOB/run_all.sh" >/dev/null; then say "the Office-Home process no longer exists"; break; fi
  sleep 60
done
# Its worker must be gone too, so that the timing is alone on the GPU.
while pgrep -f "$JOB/run_correct.py" >/dev/null; do sleep 60; done
sleep 60
say "starting the timing"
cd "$ROOT" || exit 1
PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 caffeinate -i "$PY" -B "$HERE/run_timing.py" --device mps 2>&1 | clean
say "timing ended with exit code ${pipestatus[1]}"
