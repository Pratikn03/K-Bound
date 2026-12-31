#!/usr/bin/env python3
"""S11 - a cost-weighted gate, scored on the records of the harm-weight study (s8 part C1, Table S64).

STATUS. Retrospective and descriptive. Added in revision. This docstring was written before the script was first run and
before any loss of the cost-weighted gate had been computed. It is not a blind test: the losses of all other rules on
these records (Table S64) were known, and so was the fact that the interval rule loses to the point rule at weight 1 and
tends to win at weight 20, which makes a rule between the two a natural candidate. Every record was already opened.
Everything is conditional on one source checkpoint per benchmark. No interval is adjusted for multiplicity.

RULE UNDER TEST. A proposition of the revised paper says: if a harmful update costs lambda times a missed gain, the
worst-case-optimal deterministic rule adapts iff the margin exceeds the budget times c = (lambda - 1)/(lambda + 1).
The counterpart for the learned gate, tested here, is
    cost-weighted gate:  ADAPT iff prediction > c * radius, otherwise keep the frozen model (two actions, no ABSTAIN).
c = 0, 2/3 and 19/21 for lambda = 1, 5 and 20. So at lambda = 1 it IS the point rule (asserted cell by cell; its gap to
the point rule there is zero by construction and is no evidence), and for every lambda it adapts on a superset of the
cells on which KGA with the same radius adapts. The proposition is about a declared worst-case budget; a conformal
radius is a 90% quantile of past residuals. No optimality carries over, and the test can come out either way.

RECORDS AND FITS. Exactly the C1 study of s8: five stream seeds pooled, one corruption type held out, kga.calibration_value
(build_folds, calibrate_fold, decide) called unchanged through s8's own functions; prediction and radii (constant_cell and
scaled_cell at alpha = 0.10) are read from the decision records. CIFAR-10-C: Tent, EATA, SAR, 2,160 cells each, six
types. ImageNet-C: the same candidates, 135 cells each, three noise types. The harm weight never enters a fit.

SOFTWARE. Table S64 is printed from a refit with scikit-learn 1.8.0, saved in the s8 file, because that refit equals the
stored summary of Table 11. The main block here must come from the same version: the script stops if the installed version
has no stored s8 run, requires all shared rules to equal that run (counts exactly, losses to 1e-9 pp), and writes the
results file only under 1.8.0. --out FILE writes elsewhere under any version; --attach-other FILE copies such a file in.

MEASURES, for lambda in {1, 5, 20}
  loss      mean over cells of lambda*max(-B,0)*[ADAPT] + max(B,0)*[not ADAPT], in percentage points (s8.loss)
  counts    ADAPT; false ADAPT = ADAPT with B <= 0
  rules     cost-weighted gate with the constant and with the scaled radius; point rule; KGA with the constant and with
            the scaled radius; the margin tuned at the same weight; always adapt; always freeze
  gap       loss of each other rule minus loss of the cost-weighted gate: positive means the cost-weighted gate is lower.
            Computed for both versions of the cost-weighted gate.
INTERVALS, 95%, both always reported
  bootstrap percentile, 20,000 replicates, seed 20260827, whole clusters (s8.boot)
  t         mean +/- t(k-1, 0.975) sd / sqrt(k) over the k cluster means (s10.record)
  Clusters: the six corruption types on CIFAR-10-C. On ImageNet-C only the nine noise-type x severity blocks.
  "Excludes zero" as in s10: both ends on one side of zero by more than 1e-9 pp. The headline criterion is that both do.
IMAGENET-C CAVEAT. 99 of 135 EATA cells and 91 of 135 SAR cells have an exact copy in their stream seed (FINDINGS_s9.md).
Holding out a noise type keeps copies of a scored cell out of its fit, but copies can still sit in both the fitting and
the calibration part, and they count as separate cells in the loss. Copies never cross a block. Three noise types mean
three fits; the nine blocks share them, so block intervals ignore that dependence.
REPORTING. For each candidate and weight, whatever the outcome: is the cost-weighted gate below the point rule, below both
KGA gates, below the tuned margin, and which gaps exclude zero under both intervals.

COMMAND (repository root; an interpreter with scikit-learn 1.8.0, numpy 2.4.4):
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python experiments/kbound/revision_r5_paper_support/s11_cost_weighted_rule.py
Writes results/s11_cost_weighted_rule.json only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import sklearn  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s8_other_panels_and_corrections as s8  # noqa: E402  (guarded main; importing writes nothing)
import s10_few_cluster_intervals as s10  # noqa: E402  (the same)

OUT = HERE / "results/s11_cost_weighted_rule.json"
S8_FILE = "results/s8_other_panels_and_corrections.json"
TABLE_VERSION = "1.8.0"
ARMS = {"KGA_constant": "constant_cell_alpha0.1", "KGA_scaled": "scaled_cell_alpha0.1"}
CW = {"cost_weighted_constant": "KGA_constant", "cost_weighted_scaled": "KGA_scaled"}
OTHERS = ("point_rule", "KGA_constant", "KGA_scaled", "tuned_margin", "always_adapt", "always_freeze")
DEFINITION = "loss of the other rule minus loss of the cost-weighted gate; positive favours the cost-weighted gate"


def factor(w):
    return (w - 1) / (w + 1)


def panel(track, cand, config, pool, stored):
    name = f"{track}/{cand}"
    rows = s8.pooled_rows(track, cand)
    pos = {r["id"]: i for i, r in enumerate(rows)}
    assert len(pos) == len(rows)
    n = len(rows)
    B = np.array([r["candidate_score"] - r["frozen_score"] for r in rows])
    acts, p, radius = {}, np.full(n, np.nan), {k: np.full(n, np.nan) for k in ARMS}
    for ds in pool.map(s8.pooled_fold, [(f, config) for f in s8.build_folds(rows, "environment")]):
        for d in ds:
            i = pos[d["id"]]
            acts.setdefault(d["arm"], np.empty(n, object))[i] = d["action"]
            for k, arm in ARMS.items():
                if d["arm"] == arm:
                    p[i] = d["prediction"]
                    radius[k][i] = np.inf if d["interval_status"] == "unbounded" else d["radius"]
    assert np.isfinite(p).all() and all(np.isfinite(r).all() and (r >= 0).all() for r in radius.values())
    if track == "cifar10c":
        unit, cl = "corruption type", np.array([r["environment"] for r in rows])
    else:
        unit, cl = "noise type x severity", np.array(["|".join(r["group"].split("|")[:2]) for r in rows])
    names = sorted(set(cl.tolist()))
    sizes = {c: int((cl == c).sum()) for c in names}
    assert len(names) == (6 if track == "cifar10c" else 9) and len(set(sizes.values())) == 1
    out, contrasts = dict(n=n, clusters=len(names), cells_per_cluster=sizes[names[0]], cluster_unit=unit, weights={}), []
    for w in s8.WEIGHTS:
        a = {**{c: s8.binary(p > factor(w) * radius[k]) for c, k in CW.items()},
             "point_rule": acts["point"].astype(str), **{k: acts[v].astype(str) for k, v in ARMS.items()},
             "tuned_margin": acts[f"fixed_margin_harm{w}"].astype(str), **s8.fixed(n)}
        if w == 1:
            assert all((a[c] == a["point_rule"]).all() for c in CW)
        for c, k in CW.items():  # KGA's ADAPT set is inside that of the cost-weighted gate, which is inside the point rule's
            assert ((a[c] == "ADAPT") >= (a[k] == "ADAPT")).all() and ((a["point_rule"] == "ADAPT") >= (a[c] == "ADAPT")).all()
        L = {k: s8.loss(B, x, w) for k, x in a.items()}
        for k in OTHERS:
            assert abs(L[k].mean() - stored[name]["loss_pp"][str(w)][k]) < 1e-9, (name, w, k)
            if k != "tuned_margin":
                assert s8.score(B, a[k])["adapt"] == stored[name]["rules"][k]["adapt"]
                assert s8.score(B, a[k])["false_adapt"] == stored[name]["rules"][k]["false_adapt"]
        table = {}
        for k, x in a.items():
            s = s8.score(B, x)
            table[k] = dict(loss_pp=float(L[k].mean()), adapt=s["adapt"], false_adapt=s["false_adapt"],
                            harm_pp=100 * s8.parts(B, x)[0], forgone_pp=100 * s8.parts(B, x)[1])
        answers = {}
        for c in CW:
            verdict = {}
            for o in OTHERS:
                d = L[o] - L[c]
                g = s8.boot(d, cl)
                r = s10.record("s11", name, f"{o} minus {c}, harm weight {w}", unit, {u: float(d[cl == u].mean()) for u in names},
                               g["gap"], g["ci"], S8_FILE, definition=DEFINITION, computed_here=True)
                r.update(harm_weight=w, other=o, gate=c)
                contrasts.append(r)
                verdict[o] = r
            low = {o: bool(verdict[o]["gap"] > s10.TOL) for o in OTHERS}
            answers[c] = dict(
                below_point_rule=low["point_rule"], below_both_KGA_gates=low["KGA_constant"] and low["KGA_scaled"],
                below_KGA_same_radius=low[CW[c]], below_tuned_margin=low["tuned_margin"],
                below_every_other_rule=all(low.values()),
                both_intervals_exclude_zero={o: v["favours"] for o, v in verdict.items() if v["verdict"] == "both_exclude_zero"},
                one_interval_only={o: v["verdict"] for o, v in verdict.items() if v["verdict"] in ("bootstrap_only", "t_only")})
        out["weights"][str(w)] = dict(factor=factor(w), rules=table, answers=answers)
    return out, contrasts


def show(panels, contrasts):
    for name, p in panels.items():
        for w, x in p["weights"].items():
            print(f"\n{name} lambda={w}")
            for k, r in x["rules"].items():
                print(f"  {k:24s} loss {r['loss_pp']:8.4f}  ADAPT {r['adapt']:5d}  false {r['false_adapt']:4d}")
            for r in contrasts:
                if r["panel"] == name and str(r["harm_weight"]) == w:
                    print(f"    {r['other']:14s} - {r['gate']:23s} {r['gap']:+8.4f} boot [{r['bootstrap95'][0]:+.4f}, {r['bootstrap95'][1]:+.4f}]"
                          f" t [{r['t95'][0]:+.4f}, {r['t95'][1]:+.4f}] {r['verdict']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", metavar="FILE")
    ap.add_argument("--attach-other", metavar="FILE")
    args = ap.parse_args()
    t0, version = time.time(), sklearn.__version__
    if not args.out and version != TABLE_VERSION:
        sys.exit(f"scikit-learn {version}: the results file is written only under {TABLE_VERSION}; use --out FILE")
    saved = json.loads((HERE / S8_FILE).read_text())
    runs = [r for r in (saved, saved["parts_ABC_in_other_environment"]) if r and r["runtime"]["scikit_learn"] == version]
    assert runs, "no stored s8 run with the installed scikit-learn version"
    stored = runs[0]["C_harm_weights"]["C1_pooled_seed_study"]
    config = s8.read(s8.PROTOCOL)["config"]
    panels, contrasts = {}, []
    with ProcessPoolExecutor(s8.WORKERS) as pool:
        for track in ("cifar10c", "imagenetc"):
            for cand in s8.GRID:
                panels[f"{track}/{cand}"], c = panel(track, cand, config, pool, stored)
                contrasts += c
    show(panels, contrasts)
    out = dict(analysis="s11_cost_weighted_rule", status="RETROSPECTIVE_DESCRIPTIVE; design fixed before the first run, not blind to the other rules",
               units="percentage points", rule="ADAPT iff prediction > radius * (lambda - 1) / (lambda + 1), else keep the frozen model",
               gap_definition=DEFINITION, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), runtime=s8.runtime(t0),
               bootstrap=dict(replicates=s8.REPS, seed=s8.SEED), all_shared_rules_equal_stored_s8_run=True, panels=panels, contrasts=contrasts,
               other_environment=json.loads(Path(args.attach_other).read_text()) if args.attach_other else None,
               input_sha256=dict(sorted(s8.USED.items())))
    Path(args.out or OUT).write_text(json.dumps(out, indent=1) + "\n")
    print("seconds", out["runtime"]["seconds"])


if __name__ == "__main__":
    main()
