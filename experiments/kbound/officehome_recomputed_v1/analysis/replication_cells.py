#!/usr/bin/env python3
"""Cell-by-cell comparison of all four recomputed parts with the saved June files: CELLS_OLD_VS_NEW.json"""
import glob, json
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parent; ROOT = A.parents[3]; X = ROOT / "experiments/kbound/results"
J = lambda p: json.loads(Path(p).read_text())
PAIRS = dict(full_target_test="officehome_full_targettest/result_target_test_6605675d.json", full_target_test_504="officehome_full_targettest/result_target_test_00fed417.json", full_target_val="officehome_full_targetval/result_target_val_361a1e8c.json",
             repl_target_test="officehome_protocol_m_repl_targettest/result_target_test_f761540b.json", repl_target_val="officehome_protocol_m_repl_targetval/result_target_val_eb504dd6.json")
key = lambda r: (r["seed"], r["domain"], r["comp"], r["regime"], r["candidate"])
PATHS = {"splits", "ckpt", "results_root", "run_name", "data_root"}
out = {}
for n, old in PAIRS.items():
    f, = glob.glob(str(A.parent / "results" / n.replace("_504", "") / "result_*.json"))
    a, b = J(X / old), J(f)
    O, N = {key(r): r for r in a["records"]}, {key(r): r for r in b["records"]}
    assert set(O) <= set(N)
    d = dict(june_file=old, new_file=str(Path(f).relative_to(A.parent)), records=[len(O), len(N)], frozen_accuracy_identical=all(O[k]["a0"] == N[k]["a0"] for k in O), evidence_names_identical=a["evidence_names"] == b["evidence_names"],
             config_differences_other_than_paths={k: [a["config"].get(k), b["config"].get(k)] for k in set(a["config"]) | set(b["config"]) if a["config"].get(k) != b["config"].get(k) and k not in PATHS},
             host_june={k: a["host"][k] for k in ("platform", "python", "torch", "mps")}, host_new={k: b["host"][k] for k in ("platform", "python", "torch", "mps")}, created=[a["created"], b["created"]], candidates={})
    for c in b["candidates"]:
        q = [k for k in O if k[-1] == c]
        x, y = (100 * np.array([S[k]["B"] for k in q]) for S in (O, N))
        z = np.array([O[k]["upd_norm"] == 0 for k in q])
        d["candidates"][c] = dict(cells=len(q), mean_B_pp=[x.mean(), y.mean()], signs_june=[int((x > 0).sum()), int((x == 0).sum()), int((x < 0).sum())], signs_new=[int((y > 0).sum()), int((y == 0).sum()), int((y < 0).sum())], identical_cells=int((x == y).sum()), largest_change_pp=float(abs(x - y).max()),
                                  zero_update_norm=[int(z.sum()), int(sum(N[k]["upd_norm"] == 0 for k in q))], cells_with_update=dict(n=int((~z).sum()), mean_B_pp=[float(x[~z].mean()), float(y[~z].mean())] if (~z).any() else None), cells_without_update=dict(n=int(z.sum()), identical=int((x == y)[z].sum())))
    if n.startswith("repl"):
        d["cells"] = [dict(cell="/".join(map(str, k[:-1])), frozen=O[k]["a0"], B_june_pp=round(100 * O[k]["B"], 3), B_new_pp=round(100 * N[k]["B"], 3), update_norm_june=O[k]["upd_norm"], update_norm_new=N[k]["upd_norm"]) for k in O]
    out[n] = d
(A / "CELLS_OLD_VS_NEW.json").write_text(json.dumps(out, indent=1) + "\n")
for n in ("repl_target_test", "repl_target_val"):
    d = out[n]; print(n, {k: v for k, v in d.items() if k not in ("cells",)})
    for c in d["cells"]:
        if c["B_june_pp"] != c["B_new_pp"]: print("  ", c)
