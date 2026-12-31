#!/usr/bin/env python3
"""KGA scored on an independently trained source model it has never seen.

DESIGN, FIXED BEFORE THE FIRST EXECUTION. Retrospective. Records: the mixed-sign
CIFAR-10-C Tent panel on three independently trained ResNet-18 checkpoints
(36 cells each). For each scored checkpoint, the benefit model is fitted on one
of the other two checkpoints and the radius is calibrated on the remaining one
(exact rank, alpha = 0.10, primary regressor settings). Both assignments of the
two development checkpoints are run; the first listed (fit on the lower-numbered
one) is the primary. No cell of the scored checkpoint is used.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e10_natural_heldout import OUT, ROOT, gate, summary  # noqa: E402

d = json.loads((ROOT / "experiments/kbound/results/task1_independent_models_replication/task1_mixed_sign_records_checkpoint.json").read_text())
names = list(d)
res = dict(status="RETROSPECTIVE_DESCRIPTIVE", primary={}, swapped={})
for order, key in ((0, "primary"), (1, "swapped")):
    cells = []
    for s in names:
        a, b = [n for n in names if n != s][::1 if order == 0 else -1]
        q = gate(d[a], d[b], d[s])
        res[key][s] = summary(q)
        cells += q
    res[key]["all"] = summary(cells)
(OUT / "e12_heldout_checkpoint.json").write_text(json.dumps(res, indent=1) + "\n")
for key in ("primary", "swapped"):
    print(key)
    for n, s in res[key].items():
        print(f"  {n:26} n={s['n']:3} +{s['helpful']}/-{s['harmful']} A/F/U {s['adapt']}/{s['freeze']}/{s['abstain']} fA {s['false_adapt']} fF {s['false_freeze']} incl {100 * s['inclusion']:.1f} eps {s['mean_epsilon']:.3f} "
              f"regret K/A/F {100 * s['regret_kga']:.2f}/{100 * s['regret_adapt']:.2f}/{100 * s['regret_freeze']:.2f}")
