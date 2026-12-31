#!/usr/bin/env python3
"""The rows that the submitted paper printed from scikit-learn 1.8.0, refitted with that version (NumPy 2.4.4).

    python -B refit_sk18.py        (after run_all.sh; Python 3.12 with scikit-learn 1.8.0, NumPy 2.4.4, SciPy 1.17.1)

Rows: Tables S44 and S45 (e10_natural_heldout.py, unchanged) and the two single-candidate rows of online SAR
(_transfer_panel of scripts/reconcile_result_panels.py, unchanged). Same folds, same seed 0, nothing tuned.
trees18/old     the saved June records: the stored result files of the paper must come out (PARITY18.json)
trees18/new     the recomputed records (the 490 test cells of the June file)
trees18/new504  the same with all 504 test cells"""
import hashlib, importlib.util, json, os, platform, shutil, subprocess, sys
from pathlib import Path
sys.dont_write_bytecode = True
A = Path(__file__).resolve().parent; ROOT = A.parents[3]; KB = ROOT / "experiments/kbound"
import numpy as np, sklearn, scipy
from parity import cmp
assert (sklearn.__version__, np.__version__) == ("1.8.0", "2.4.4"), (sklearn.__version__, np.__version__)
spec = importlib.util.spec_from_file_location("reconcile", ROOT / "scripts/reconcile_result_panels.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
J = lambda p: json.loads(Path(p).read_text())
rt = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__, system=platform.system(), machine=platform.machine())
SCRIPTS = J(A / "scripts_used.json")["scripts"]
CAN, E10 = "results/reconciled_panels_v1/canonical_panel_results.json", "revision_r1/results/e10_natural_heldout.json"
shutil.rmtree(A / "trees18", ignore_errors=True)
(A / "logs").mkdir(exist_ok=True)
for t in ("old", "new", "new504"):
    src, T = A / f"trees/{t}/experiments/kbound", A / f"trees18/{t}"
    k = T / "experiments/kbound"
    for s, u in SCRIPTS.items():
        (k / s).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / s, k / s); assert sha(k / s) == u["sha256_copy"], s
    for n in ("revision_r4_rule_comparison", "poem_aetta"): (k / n).symlink_to(os.path.relpath(KB / n, k.resolve()))
    (T / "kga").symlink_to(os.path.relpath(ROOT / "kga", T.resolve()))
    P = k / "results/reconciled_panels_v1"; P.mkdir(parents=True)
    (P / "source").symlink_to(os.path.relpath(src / "results/reconciled_panels_v1/source", P.resolve()))
    assert sha(k / "revision_r1/e10_natural_heldout.py") == sha(KB / "revision_r1/e10_natural_heldout.py")
    with open(A / f"logs/{t}.e10_sk18.txt", "w") as f:
        subprocess.run([sys.executable, "-B", str(k / "revision_r1/e10_natural_heldout.py")], check=True, stdout=f)
    R.ROOT = T; S = P / "source/officehome"
    R.ROOT = (A / f"trees/{t}").resolve(); S = S.resolve()
    f = lambda a, b, s: R._transfer_panel(S / a, S / b, candidate="sar_online_aggressive", cal_seeds=s, test_seeds=s)
    two = dict(primary=f("calibration_seed01.json", "test_seed01.json", {0, 1}), test_stream_seed_replication=f("calibration_seed234.json", "test_seed234.json", {2, 3, 4}))
    R._write_json(k / CAN, dict(runtime=rt, panels=dict(officehome=two)))
T = A / "trees18/old/experiments/kbound"
out = {}
x, y = J(KB / E10), J(T / E10)
for q in ("officehome_validation_to_test", "officehome_heldout_domain"): out[f"e10 {q}"] = cmp(x[q], y[q])
c, d = J(KB / CAN), J(T / CAN)
for q in ("primary", "test_stream_seed_replication"): out[f"canonical {q}"] = cmp(c["panels"]["officehome"][q], d["panels"]["officehome"][q])
json.dump(dict(runtime=rt, stored_canonical_runtime=c["runtime"], tolerance=1e-9, compared=out), open(A / "PARITY18.json", "w"), indent=1)
print(json.dumps(out, indent=1))
