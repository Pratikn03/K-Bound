"""Main CIFAR-10-C panel (6 corruption types) from the NVIDIA run, in the layout that the paper's generators read.

  python3.11 make_panel.py [--workers 3]      from any folder; refuses to overwrite ../panel/

Input : ../../replication_cifar10c_sources/colab_results/kbound_replication_results.zip, records/original/seed{0..4}/cells.jsonl only.
Output: ../panel/raw/seed{s}/per_condition_cifar10c_{adapter}_seed{s}.json   all 15 files, layout of the original generator
        ../panel/raw/seed0/decisive_tta_results.json                         only what main Figure 5 needs (mixture curves, stream seed 0)
        ../panel/gate_fields_check.json                                     the gate code applied to the saved records
Nothing of the saved panel enters a record. Stops, and writes nothing, if a cell is missing, double, unplanned or not finite.

Three fields of the layout are not in the NVIDIA records, because they are fitted afterwards and not measured: b_hat, eps_conformal,
kga_decision. They are the archived output of the original run's own gate (leave-one-cell-out regressor with an in-pool quantile). The
primary KGA results do not use them; the budget sweep and the necessity search read b_hat. They are computed here with that gate code,
taken unchanged from the commit named in the manifest of the original run (6a237ed4), under the interpreter of this pass.
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor  # noqa: E402

HERE = Path(__file__).resolve().parent
KB = HERE.parents[1]
REPO = KB.parents[1]
REP = KB / "replication_cifar10c_sources"
ZIP = REP / "colab_results/kbound_replication_results.zip"
BUNDLE = REP / "colab/colab_bundle.zip"
OUT = HERE.parent / "panel"
METHODS, SEEDS = ("tent", "eata", "sar"), range(5)
COMMIT, GENERATOR = "6a237ed4", "docs/research/kbound/scripts/cifar_tent_mps_v2.py"


def saved_path(m, s):
    return KB / "results" / ("cifar10c_sar_rebuild_v2" if m == "sar" else "stress_grid_multiseed_v1") / f"seed{s}/per_condition_cifar10c_{m}_seed{s}.json"


def gate():
    t = subprocess.run(["git", "-C", str(REPO), "show", f"{COMMIT}:{GENERATOR}"], check=True, capture_output=True).stdout.decode()
    code = t[t.index("def decide_kga("):t.index("def make_figures(")]
    ns = dict(np=np, GradientBoostingRegressor=GradientBoostingRegressor, ALPHA=0.10, SEED=0, HELP_THR=0.02)
    exec(code, ns)
    return ns, hashlib.sha256(code.encode()).hexdigest()


def fit(job):
    kind, m, s, rows = job
    ns, _ = gate()
    pm, d = ns["summarize"]([dict(Z=r["Z"], a0=r["a0"], aa=r["a_adapted"], regime=ns["label_regime"](r["B"])) for r in rows])
    return kind, m, s, pm, d, [ns["label_regime"](r["B"]) for r in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if OUT.exists():
        sys.exit("ERROR: the panel folder exists already.")
    z = zipfile.ZipFile(ZIP)
    man = json.loads(z.read("MANIFEST.json"))
    if man["status"] != "COMPLETE":
        sys.exit("ERROR: the run is not complete.")
    for f in man["files"]:
        if hashlib.sha256(z.read(f["file"])).hexdigest() != f["sha256"]:
            sys.exit(f"ERROR: {f['file']} is damaged.")
    with zipfile.ZipFile(BUNDLE) as b:
        draws = json.loads(b.read("reference/draw_hashes.json"))["draws"]
    new, old = {}, {}
    for s in SEEDS:
        rec = [json.loads(x) for x in z.read(f"records/original/seed{s}/cells.jsonl").decode().splitlines()]
        by = {(r["method"], r["condition"]): r for r in rec}
        for m in METHODS:
            old[m, s] = json.loads(saved_path(m, s).read_text())["records"]
            want = [r["condition"] for r in old[m, s]]
            assert len(want) == len(set(want)) == 432
            new[m, s] = [by[m, c] for c in want]                       # order of the saved file: the folds do not use it, the regressor does
        assert len(rec) == len(by) == 1296
        for r in rec:
            assert (r["checkpoint"], r["stream_seed"], r["seed"], r["benchmark"]) == ("original", s, s, "cifar10c")
            assert r["draw_sha"] == draws[str(s)][r["condition"]], "another stream than planned"
            assert r["Z_names"] == old["tent", 0][0]["Z_names"] and len(r["Z"]) == 11
            assert all(math.isfinite(v) for v in (r["B"], r["a0"], r["a_adapted"], *r["Z"]))
            assert abs(r["B"] - (r["a_adapted"] - r["a0"])) <= 1e-12
    jobs = [("new", m, s, new[m, s]) for m in METHODS for s in SEEDS] + [("saved", m, s, old[m, s]) for m, s in (("tent", 0), ("sar", 0), ("sar", 3), ("tent", 1))]
    with ProcessPoolExecutor(a.workers) as ex:
        done = {(k, m, s): (pm, d, g) for k, m, s, pm, d, g in ex.map(fit, jobs)}
    _, code_sha = gate()
    check = dict(gate_commit=COMMIT, gate_code_sha256=code_sha, scikit_learn=sklearn.__version__, numpy=np.__version__,
                 note="gate code applied to saved records and compared with their stored fields. tent seed 1 was fitted with another scikit-learn version", saved_records={})
    for (k, m, s), (pm, d, g) in done.items():
        if k == "saved":
            o = old[m, s]
            check["saved_records"][f"{m}_seed{s}"] = dict(
                b_hat_largest_difference=max(abs(x - r["b_hat"]) for x, r in zip(d["Bhat"], o)), radius_difference=abs(d["eps"] - o[0]["eps_conformal"]),
                decisions_differing=sum(x != r["kga_decision"] for x, r in zip(d["dec"], o)), regime_labels_differing=sum(x != r["regime"] for x, r in zip(g, o)))
    decisive = dict(note="NVIDIA rerun, stream seed 0; only the mixture curves are kept (main Figure 5)", benchmarks=dict(cifar10c=dict(methods={})))
    for m in METHODS:
        for s in SEEDS:
            pm, d, g = done["new", m, s]
            rows = [dict(seed=s, benchmark="cifar10c", method=m, condition=r["condition"], B=r["B"], a0=r["a0"], a_adapted=r["a_adapted"], regime=g[i],
                         oracle_action="ADAPT" if r["a_adapted"] > r["a0"] else "FREEZE", Z=r["Z"], Z_names=r["Z_names"], b_hat=float(d["Bhat"][i]),
                         eps_conformal=float(d["eps"]), kga_decision=str(d["dec"][i]), draw_sha=r["draw_sha"], device_name=r["device_name"], torch=r["torch"])
                    for i, r in enumerate(new[m, s])]
            f = OUT / f"raw/seed{s}/per_condition_cifar10c_{m}_seed{s}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(dict(
                seed=s, benchmark="cifar10c", method=m, alpha=0.1, n_conditions=432, records_from="records of the model called original in kbound_replication_results.zip",
                fitted_fields=f"b_hat, eps_conformal and kga_decision: gate code of commit {COMMIT}, scikit-learn {sklearn.__version__}, numpy {np.__version__}", records=rows), indent=1, allow_nan=False) + "\n")
            if s == 0:
                decisive["benchmarks"]["cifar10c"]["methods"][m] = dict(metrics=dict(pareto=pm["pareto"], regret_vs_oracle=pm["regret_vs_oracle"], decision_counts=pm["decision_counts"]))
    (OUT / "raw/seed0/decisive_tta_results.json").write_text(json.dumps(decisive, indent=1) + "\n")
    check["results_zip_sha256"] = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    (OUT / "gate_fields_check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
