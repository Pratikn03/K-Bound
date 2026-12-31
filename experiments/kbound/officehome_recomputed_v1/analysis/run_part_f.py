"""Part (f) of s10_few_cluster_intervals.py only (Office-Home): python3.11 run_part_f.py TREE"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(sys.argv[1]).resolve() / "experiments/kbound/revision_r5_paper_support"
sys.path.insert(0, str(H))
import s10_few_cluster_intervals as s10
rows = s10.part_f(); s10.show(rows)
(H / "results/s10_part_f.json").write_text(json.dumps(dict(environment=s10.environment(), contrasts=rows), indent=1) + "\n")
