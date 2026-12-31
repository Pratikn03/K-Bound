#!/bin/zsh
# Runs the timing last: only when no other study job is running and the machine has been quiet for three minutes.
# It only reads the process list and the load. It never stops or signals another process.
HERE="${0:A:h}"; ROOT="${HERE:h:h:h}"
PY="${KBOUND_PYTHON:-$HOME/.venv_wilds/bin/python}"
say() { print -r -- "$(date '+%Y-%m-%d %H:%M:%S') [quiet-waiter] $*"; }
clean() { sed -l -e "s|$ROOT|<repo>|g" -e "s|$HOME|<home>|g"; }
busy() { ps -axo command | grep -E "officehome_june/run_|published_baselines_cifar10c|exploratory_selection_v1|analyze_replication|natural_imagenet_r/analyze" | grep -v -E "grep|start_when_quiet" | grep -q .; }
say "waiting until all other jobs have ended and the load is low"
quiet=0
while [ $quiet -lt 3 ]; do
  sleep 60
  load=$(sysctl -n vm.loadavg | awk '{print $2}')
  if busy || [ "$(echo "$load > 3.0" | bc)" = "1" ]; then quiet=0; else quiet=$((quiet+1)); fi
done
say "quiet for three minutes (load $load); starting the timing"
cd "$ROOT" || exit 1
PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 caffeinate -i "$PY" -B "$HERE/run_timing.py" --device mps 2>&1 | clean
say "timing ended with exit code ${pipestatus[1]}"
