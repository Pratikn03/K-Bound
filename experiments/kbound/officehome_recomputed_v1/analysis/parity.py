#!/usr/bin/env python3
"""Compare every number in the rerun on the June records (trees/old) with the stored result files of the paper."""
import json, sys
from pathlib import Path
A = Path(__file__).resolve().parent
KB = A.parents[4] / "experiments/kbound"
T = A / "trees/old/experiments/kbound"
J = lambda p: json.loads(Path(p).read_text())
def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items(): yield from flat(v, f"{p}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from flat(v, f"{p}[{i}]")
    else: yield p, x
def cmp(a, b, skip=()):
    a, b = dict(flat(a)), dict(flat(b))
    k = [q for q in a.keys() | b.keys() if not any(s in q for s in skip)]
    bad = [q for q in k if q not in a or q not in b or (abs(a[q] - b[q]) > 1e-9 if isinstance(a[q], (int, float)) and isinstance(b[q], (int, float)) else a[q] != b[q])]
    return dict(values=len(k), different=len(bad), examples=sorted(bad)[:12])
if __name__ == "__main__":
    out = {}
    S = "revision_r5_paper_support/results/"
    for f in ("s6_officehome_rules.json", "s4_natural_seed_sweep.json", "s14_officehome_cost_weighted_gate.json"):
        if (T / S / f).exists(): out[f] = cmp(J(KB / S / f), J(T / S / f), ("script_sha256",))
    if (T / S / "s10_part_f.json").exists():
        out["s10 part f"] = cmp([x for x in J(KB / S / "s10_few_cluster_intervals.json")["contrasts"] if x["part"] == "f"], J(T / S / "s10_part_f.json")["contrasts"])
    x, y = J(KB / "revision_r1/results/e10_natural_heldout.json"), J(T / "revision_r1/results/e10_refit_here.json")
    for k in ("officehome_validation_to_test", "officehome_heldout_domain"): out["e10 " + k + " (stored: scikit-learn 1.8.0 on Linux)"] = cmp(x[k], y[k])
    c, d = J(KB / "results/reconciled_panels_v1/canonical_panel_results.json")["panels"]["officehome"], J(A / "canonical_old_refit_here.json")["officehome"]
    for k in ("primary", "test_stream_seed_replication"):
        for z in (c, d): z[k].pop("evidence_contract", None)
        out[f"canonical {k} (stored: scikit-learn 1.8.0)"] = cmp(c[k], d[k])
    json.dump(out, open(A / "PARITY.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
