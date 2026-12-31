#!/bin/zsh
# Office-Home re-run with the June 2026 runner (copied unchanged from the external drive) and correct gradients.
setopt nobgnice 2>/dev/null
JT="$1"; W="$2"; PY=~/.venv_wilds/bin/python
cd "$W/w"
echo "start $(date '+%Y-%m-%d %H:%M:%S')"
PYTHONDONTWRITEBYTECODE=1 $PY -B "$W/guard_officehome.py" "$JT" || { echo "STOPPED: gradient check failed"; exit 1; }
O=experiments/kbound/officehome/run_officehome_kbound.py
run() { PYTHONDONTWRITEBYTECODE=1 caffeinate -i $PY -B "$W/run_correct.py" "$JT" "$@" --n-eval 320 --n-batches 2 --device mps --results-root "$W/results"; echo "exit code $? for: $3 $5"; }
run $O --role target_test --run-name full_target_test --seeds 0 1 --episodic-steps 3
run $O --role target_test --run-name repl_target_test --seeds 2 3 4 --episodic-steps 5 --candidates sar_online_aggressive
run $O --role target_val --run-name full_target_val --seeds 0 1 --episodic-steps 3
run $O --role target_val --run-name repl_target_val --seeds 2 3 4 --episodic-steps 5 --candidates sar_online_aggressive
echo "ALL DONE at $(date '+%Y-%m-%d %H:%M:%S')"
