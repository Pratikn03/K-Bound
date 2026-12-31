#!/usr/bin/env python3
"""Build three input trees for the Office-Home analyses of the paper and copy the paper's own scripts into them.

    python3.11 prepare.py          (from any folder)

trees/old      the saved June records, byte-identical copies of the paper's inputs (parity check)
trees/new      the recomputed records, restricted to the 490 test cells that the paper's June file holds (same cells, same order)
trees/new504   the recomputed records with all 504 test cells (sensitivity; the June input lacks one test condition)

The recomputed raw files are compacted with the repository's own function (scripts/reconcile_result_panels.py,
_compact_payload), as the June files were. The two single-candidate panels are scored with its _transfer_panel, unchanged.
Scripts are copied unchanged except for the number of worker processes (SHA-256 and the change: scripts_used.json)."""
import hashlib, importlib.util, json, os, platform, shutil, sys
from pathlib import Path
sys.dont_write_bytecode = True
A = Path(__file__).resolve().parent
ROOT = A.parents[3]
KB = ROOT / "experiments/kbound"
NEW = A.parent / "results"
spec = importlib.util.spec_from_file_location("reconcile", ROOT / "scripts/reconcile_result_panels.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
import numpy as np, sklearn
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
SRC = KB / "results/reconciled_panels_v1/source/officehome"
RAW = {"calibration_seed01.json": ("full_target_val", "officehome_full_targetval/result_target_val_361a1e8c.json"),
       "test_seed01.json": ("full_target_test", "officehome_full_targettest/result_target_test_6605675d.json"),
       "calibration_seed234.json": ("repl_target_val", "officehome_protocol_m_repl_targetval/result_target_val_eb504dd6.json"),
       "test_seed234.json": ("repl_target_test", "officehome_protocol_m_repl_targettest/result_target_test_f761540b.json")}
SCRIPTS = {"revision_r1/e10_natural_heldout.py": None, "revision_r1/e1_coverage_factorial.py": None,
           "revision_r5_paper_support/s4_natural_seed_sweep.py": ("ProcessPoolExecutor(4)", "ProcessPoolExecutor(3)"),
           "revision_r5_paper_support/s6_officehome_rules.py": ("ProcessPoolExecutor(6)", "ProcessPoolExecutor(3)"),
           "revision_r5_paper_support/s14_officehome_cost_weighted_gate.py": ("ProcessPoolExecutor(6)", "ProcessPoolExecutor(3)"),
           "revision_r5_paper_support/s10_few_cluster_intervals.py": None, "revision_r5_paper_support/s8_other_panels_and_corrections.py": None}
key = lambda r: tuple(r[k] for k in ("seed", "domain", "split", "comp", "regime", "candidate"))


def link(dst, target):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(os.path.relpath(target, dst.parent.resolve()))


used, inputs = {}, {}
shutil.rmtree(A / "trees", ignore_errors=True)
for tree in ("old", "new", "new504"):
    T = A / "trees" / tree
    k = T / "experiments/kbound"
    for s, change in SCRIPTS.items():
        t = (KB / s).read_text()
        if change:
            assert t.count(change[0]) == 1, s
            t = t.replace(*change)
        (k / s).parent.mkdir(parents=True, exist_ok=True)
        (k / s).write_text(t)
        used[s] = dict(sha256_original=sha(KB / s), sha256_copy=sha(k / s), change=f"{change[0]} -> {change[1]}" if change else "none")
    link(T / "kga", ROOT / "kga")
    link(k / "revision_r4_rule_comparison", KB / "revision_r4_rule_comparison")
    P = k / "results/reconciled_panels_v1"
    link(P / "source/camelyon17_b_v2", KB / "results/reconciled_panels_v1/source/camelyon17_b_v2")
    oh = P / "source/officehome"; oh.mkdir(parents=True)
    for name, (part, june) in RAW.items():
        old = json.loads((SRC / name).read_text())
        if tree == "old":
            shutil.copyfile(SRC / name, oh / name)
        else:
            f, = (NEW / part).glob("result_*.json")
            raw = json.loads(f.read_text())
            rel = f.relative_to(A.parent).as_posix()
            c = R._compact_payload(raw, provenance=dict(archive_relative_path=rel, original_sha256=sha(f), original_bytes=f.stat().st_size))
            assert c["metadata"]["evidence_names"] == old["metadata"]["evidence_names"]
            by = {key(r): r for r in c["records"]}
            assert len(by) == len(c["records"])
            ko = [key(r) for r in old["records"]]
            assert set(ko) <= set(by)
            assert all(by[q]["a0"] == r["a0"] for q, r in zip(ko, old["records"], strict=True)), "frozen accuracy differs"
            extra = [q for q in by if q not in set(ko)]
            if tree == "new":
                c["records"] = [by[q] for q in ko]
            inputs[f"{tree}/{name}"] = dict(raw=rel, sha256=sha(f), cells=len(c["records"]), cells_not_in_june_file=sorted({"/".join(map(str, q[:-1])) for q in extra}),
                                            june=june, a0_identical=True, host={a: raw["host"][a] for a in ("platform", "python", "torch", "mps")}, created=raw["created"])
            R._write_json(oh / name, c)
    if tree == "old":   # the stored file, reduced to this panel (numpy 2.4.4, scikit-learn 1.8.0)
        canon = json.loads((KB / "results/reconciled_panels_v1/canonical_panel_results.json").read_text())
        out = dict(runtime=canon["runtime"], panels=dict(officehome=canon["panels"]["officehome"]))
        shutil.copyfile(KB / "revision_r1/results/e10_natural_heldout.json", (k / "revision_r1") / "stored_e10.json")
    else:
        out = dict(panels={})
    def two(S):
        f = lambda a, b, s: R._transfer_panel(S / a, S / b, candidate="sar_online_aggressive", cal_seeds=s, test_seeds=s)
        R.ROOT = T if S.is_relative_to(T) else ROOT
        return dict(primary=f("calibration_seed01.json", "test_seed01.json", {0, 1}), test_stream_seed_replication=f("calibration_seed234.json", "test_seed234.json", {2, 3, 4}))
    here = two(oh)
    rt = dict(python=platform.python_version(), numpy=np.__version__, scikit_learn=sklearn.__version__, system=platform.system(), machine=platform.machine())
    if tree == "old":
        R._write_json(A / "canonical_old_refit_here.json", dict(runtime=rt, officehome=here))
    else:
        out = dict(runtime=rt, panels=dict(officehome=here))
    R._write_json(P / "canonical_panel_results.json", out)
R._write_json(A / "scripts_used.json", dict(scripts=used, reconcile_result_panels=sha(ROOT / "scripts/reconcile_result_panels.py"), inputs=inputs))
print(json.dumps(inputs, indent=1))
