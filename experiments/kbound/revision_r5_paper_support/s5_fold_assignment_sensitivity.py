#!/usr/bin/env python3
"""S5 - sensitivity of the six controlled-grid panels to the cross-fitting fold assignment.

STATUS. Retrospective and descriptive. Added in revision, after the primary results were
known. All records were already opened. A preliminary check (also after the results) had
already looked at the same question on ImageNet-C SAR and Tent (400 assignments) and, with
few assignments, on the other panels; this script formalises it for all six panels, treated
identically and with new salts. Everything is conditional on ONE source checkpoint per
benchmark: the five seeds are stream seeds, not independently trained models. This design
was written before the script was first run.

QUESTION. The primary numbers of the panels CIFAR-10-C and ImageNet-C x {Tent, EATA, SAR}
come from one assignment of cells to cross-fitting folds. How far do KGA's regret, action
counts and error counts move under other assignments, and how do the fixed policies compare
with KGA once its realised regret is averaged over assignments?

DATA. results/reconciled_panels_v1/source/{cifar10c,imagenetc}: per candidate 5 stream seeds
x 432 conditions (2,160 cells) on CIFAR-10-C and 5 x 27 (135 cells) on ImageNet-C.
B = adapted accuracy - frozen accuracy; Z = 11 label-free features.

PIPELINE (canonical; kga.crossfit.controlled_grid_crossfit as called by
scripts/reconcile_result_panels.py::_grid_panel). For each candidate and stream seed
separately: 5 score folds; the complement of each score fold is cut into calibration
(max(9, ceil(30%)) cells) and fitting; gradient-boosted regression (250 trees, depth 2, rate
0.05, subsample 0.8, random_state 0); exact-rank split-conformal radius at alpha = 0.10.
ADAPT if prediction - radius > 0, FREEZE if prediction + radius < 0, otherwise ABSTAIN
(keeps the frozen model).

WHAT AN ASSIGNMENT VARIES. Score folds and fit/calibration sets follow the SHA-256 order of
sample-id strings. The canonical string is "<candidate>|seed=<s>|condition=<condition>".
Assignment k = 1, 2, ... uses "salt=<k>|" + canonical string. The order in which fitting
rows enter the regressor also follows the hash, so the rows drawn by its subsampling change
with the assignment although random_state is fixed (the canonical code behaves this way).
WHAT IT DOES NOT VARY. Records, cells, regressor settings and random_state, alpha, fold
proportions, checkpoint, stream seeds. Assignments reuse the same cells: ranges over them
are sensitivity ranges and NOT confidence intervals for new data.
NUMBER. ImageNet-C k = 1..400 per candidate; CIFAR-10-C k = 1..100 per candidate.

DEFINITIONS (per cell).
  regret of a rule     max(B, 0) - B * [rule chooses the adapted model]
  always-adapt / always-freeze: the fixed policies; point rule: ADAPT iff prediction > 0,
  otherwise FREEZE (KGA's predictor without the interval; an ablation, not an outside method)
  false ADAPT          ADAPT with B <= 0;  false FREEZE: FREEZE with B >= 0;
  wrong decision       false ADAPT or false FREEZE
  inclusion            |B - prediction| <= radius (share over all scored cells)
"Below" means lower by more than 1e-12, so an exact tie is not counted as below.

STEP 1, REPRODUCTION GATE. Run the canonical strings; compare regret and counts with the
stored actions, predictions and radii of canonical_panel_results.json, cell by cell. The
gate passes for a panel if ADAPT, FREEZE, ABSTAIN and false-ADAPT counts are equal and
regret agrees within 1e-9. A failed gate is reported and does not stop the run. The stored
file was made with scikit-learn 1.8.0. --gate-only OUT runs just this step (to repeat it in
another installed environment) and writes it to OUT; --attach-gate FILE copies such a file
into the results JSON.

STEP 2, PER PANEL over the assignments: mean, sd (ddof 1), min, 2.5%, median, 97.5%, max of
KGA's regret; percentile of the canonical regret (share of assignments below it plus half
the share equal to it), for the stored value and for the value obtained here; share of
assignments below always-adapt, always-freeze, both; mean/min/max of action and error
counts; shares with zero false ADAPT and with zero wrong decisions; inclusion; the same
regret and false-ADAPT summaries for the point rule; share in which its regret is below
KGA's.

STEP 3, FOLD-AVERAGED PAIRED GAPS. Per cell, KGA's realised regret is averaged over the
assignments; gap = fixed-policy regret - this average (positive favours KGA). 95% percentile
bootstrap, 10,000 replicates, seed 20261227, resampling whole units with all their cells:
  (a) condition string without the stream seed (pooled over the five seeds);
  (b) coarser: corruption type on CIFAR-10-C (6 units), noise type x severity on
      ImageNet-C (9 units).
All units of one kind have equal numbers of cells (checked), so the statistic is the mean of
unit means. The fold-averaged regret is the expected regret under a randomly drawn
assignment; it is not the regret of a deployed single gate, nor of an ensemble of gates.
The intervals ignore dependence through shared fits and treat units as exchangeable; with 6
or 9 units they are rough, and they say nothing about other checkpoints or corruptions.
No multiplicity correction is applied to the 6 x 2 x 2 intervals.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s5_fold_assignment_sensitivity.py
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
KB = HERE.parent
sys.path.insert(0, str(KB.parents[1]))
from kga.crossfit import controlled_grid_crossfit  # noqa: E402  (import has no side effects)

PANELS = KB / "results" / "reconciled_panels_v1"
OUT = HERE / "results" / "s5_fold_assignment_sensitivity.json"
N_ASSIGN = {"cifar10c": 100, "imagenetc": 400}
CANDIDATES = ("tent", "eata", "sar")
SEEDS = range(5)
ALPHA = 0.10
TOL = 1e-12
GATE_TOL = 1e-9
N_BOOT = 10_000
BOOT_SEED = 20261227
WORKERS = 6
COUNTS = ("adapt", "freeze", "abstain", "false_adapt", "false_freeze", "wrong")


@lru_cache(maxsize=None)
def load(bench, cand):
    """Records of one panel in canonical order: stream seed, then file order."""
    out = []
    for s in SEEDS:
        path = PANELS / "source" / bench / f"per_condition_{bench}_{cand}_seed{s}.json"
        rows = json.loads(path.read_text())["records"]
        assert all(int(r["seed"]) == s and r["method"] == cand for r in rows)
        out.append(
            {
                "Z": np.array([r["Z"] for r in rows], float),
                "B": np.array([r["B"] for r in rows], float),
                "cond": [r["condition"] for r in rows],
                "ids": [f"{cand}|seed={s}|condition={r['condition']}" for r in rows],
            }
        )
    return out


def benefit(bench, cand):
    return np.concatenate([p["B"] for p in load(bench, cand)])


def run(job):
    """One panel under one assignment; k = 0 is the canonical assignment."""
    bench, cand, k = job
    pred, rad, act = [], [], []
    for p in load(bench, cand):
        ids = p["ids"] if k == 0 else [f"salt={k}|{i}" for i in p["ids"]]
        r = controlled_grid_crossfit(
            p["Z"], p["B"], sample_ids=ids, alpha=ALPHA, n_folds=5, n_estimators=250,
            max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0,
        )
        if r.protocol["status"] != "ok":
            raise RuntimeError(f"cross-fit failed: {job}: {r.protocol.get('reason')}")
        pred.append(r.prediction)
        rad.append(r.radius)
        act.append(r.action.astype(str))
    return job, np.concatenate(pred), np.concatenate(rad), np.concatenate(act)


def score(B, pred, rad, act):
    oracle = np.maximum(B, 0)
    A, F, P = act == "ADAPT", act == "FREEZE", pred > 0
    cell = oracle - B * A
    fa, ff = A & (B <= 0), F & (B >= 0)
    s = {
        "regret": float(cell.mean()),
        "adapt": int(A.sum()),
        "freeze": int(F.sum()),
        "abstain": int((~A & ~F).sum()),
        "false_adapt": int(fa.sum()),
        "false_freeze": int(ff.sum()),
        "wrong": int(fa.sum() + ff.sum()),
        "inclusion": float((np.abs(B - pred) <= rad).mean()),
        "point_regret": float((oracle - B * P).mean()),
        "point_adapt": int(P.sum()),
        "point_false_adapt": int((P & (B <= 0)).sum()),
    }
    return s, cell


def env():
    return {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "system": platform.system(), "machine": platform.machine(),
    }


def gate(runs):
    stored_file = json.loads((PANELS / "canonical_panel_results.json").read_text())
    out = {}
    for (bench, cand, _), pred, rad, act in runs:
        B = benefit(bench, cand)
        sc = stored_file["panels"][bench]["panel"]["candidates"][cand]
        cells = [c for f in sorted(sc["per_file"], key=lambda f: f["seed"]) for c in f["current_cell_authority"]["cells"]]
        assert [c["sample_id"] for c in cells] == [i for p in load(bench, cand) for i in p["ids"]]
        s_pred = np.array([c["prediction"] for c in cells])
        s_act = np.array([c["action"] for c in cells])
        stored, _ = score(B, s_pred, np.array([c["radius"] for c in cells]), s_act)
        # the stored headline values must follow from the stored cells
        assert abs(stored["regret"] - sc["regret"]["kga"]) < GATE_TOL
        assert (stored["adapt"], stored["freeze"], stored["abstain"], stored["false_adapt"]) == tuple(
            sc[f"{n}_count"] for n in ("adapt", "freeze", "abstain", "false_adapt"))
        here, _ = score(B, pred, rad, act)
        same = all(stored[n] == here[n] for n in ("adapt", "freeze", "abstain", "false_adapt"))
        out[f"{bench}/{cand}"] = {
            "stored": stored,
            "here": here,
            "regret_difference_here_minus_stored": here["regret"] - stored["regret"],
            "cells_with_different_action": int((act != s_act).sum()),
            "max_abs_prediction_difference": float(np.abs(pred - s_pred).max()),
            "pass": bool(same and abs(here["regret"] - stored["regret"]) < GATE_TOL),
        }
    return {"environment": env(), "stored_environment": stored_file["runtime"], "panels": out}


def spread(x):
    x = np.asarray(x, float)
    q = np.quantile(x, [0.025, 0.5, 0.975])
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "min": float(x.min()), "q2.5": float(q[0]),
            "median": float(q[1]), "q97.5": float(q[2]), "max": float(x.max())}


def mmm(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "min": float(x.min()), "max": float(x.max())}


def share(mask):
    return float(np.mean(mask))


def percentile_of(x, v):
    x = np.asarray(x)
    return float(100 * (np.mean(x < v - TOL) + 0.5 * np.mean(np.abs(x - v) <= TOL)))


def gaps(diff, unit):
    names = sorted(set(unit))
    n_cells = {int((unit == u).sum()) for u in names}
    assert len(n_cells) == 1, "units are not balanced"
    g = np.array([diff[unit == u].mean() for u in names])
    rng = np.random.default_rng(BOOT_SEED)
    boot = g[rng.integers(0, len(g), (N_BOOT, len(g)))].mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "gap": float(g.mean()), "ci95": [float(lo), float(hi)], "excludes_zero": bool(lo > 0 or hi < 0),
        "n_units": len(names), "cells_per_unit": n_cells.pop(),
        "units_favouring_kga": int((g > TOL).sum()), "units_favouring_fixed_policy": int((g < -TOL).sum()),
        "units_tied": int((np.abs(g) <= TOL).sum()),
        "unit_gaps": {u: float(v) for u, v in zip(names, g)},
    }


def panel(bench, cand, runs, gate_row):
    B = benefit(bench, cand)
    oracle = np.maximum(B, 0)
    rA, rF = float((oracle - B).mean()), float(oracle.mean())
    scored = [score(B, *r[1:]) for r in runs]
    arr = {n: np.array([s[n] for s, _ in scored]) for n in scored[0][0]}
    cell_mean = np.mean([c for _, c in scored], axis=0)
    k, p = arr["regret"], arr["point_regret"]

    def versus(x):
        return {"always_adapt": share(x < rA - TOL), "always_freeze": share(x < rF - TOL),
                "both": share(x < min(rA, rF) - TOL)}

    cond = np.array([c for q in load(bench, cand) for c in q["cond"]])
    coarse = np.array([c.split("|")[0] if bench == "cifar10c" else "|".join(c.split("|")[:2]) for c in cond])
    zb = {tuple(z) + (b,) for q in load(bench, cand) for z, b in zip(q["Z"].tolist(), q["B"].tolist())}
    return {
        "n_cells": len(B), "n_distinct_feature_outcome_rows": len(zb), "n_nonbeneficial_cells": int((B <= 0).sum()),
        "n_distinct_conditions": len(set(cond)), "n_assignments": len(runs),
        "regret_always_adapt": rA, "regret_always_freeze": rF,
        "kga_regret": spread(k),
        "canonical_regret": {
            "stored": gate_row["stored"]["regret"], "here": gate_row["here"]["regret"],
            "percentile_stored": percentile_of(k, gate_row["stored"]["regret"]),
            "percentile_here": percentile_of(k, gate_row["here"]["regret"]),
        },
        "share_kga_regret_below": versus(k),
        "counts": {n: mmm(arr[n]) for n in COUNTS},
        "share_zero_false_adapt": share(arr["false_adapt"] == 0),
        "share_zero_wrong": share(arr["wrong"] == 0),
        "inclusion": mmm(arr["inclusion"]),
        "point_rule": {
            "regret": spread(p), "false_adapt": mmm(arr["point_false_adapt"]), "adapt": mmm(arr["point_adapt"]),
            "share_zero_false_adapt": share(arr["point_false_adapt"] == 0),
            "share_regret_below": versus(p), "share_regret_below_kga": share(p < k - TOL),
        },
        "fold_averaged_gaps": {
            "always_adapt": {"condition": gaps(oracle - B - cell_mean, cond), "coarse": gaps(oracle - B - cell_mean, coarse)},
            "always_freeze": {"condition": gaps(oracle - cell_mean, cond), "coarse": gaps(oracle - cell_mean, coarse)},
        },
        "per_assignment": {"salt": [r[0][2] for r in runs], **{n: v.tolist() for n, v in arr.items()}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-only", metavar="OUT")
    ap.add_argument("--attach-gate", metavar="FILE")
    a = ap.parse_args()
    t0 = time.time()
    keys = [(b, c) for b in N_ASSIGN for c in CANDIDATES]
    with ProcessPoolExecutor(WORKERS) as ex:
        g = gate(list(ex.map(run, [(b, c, 0) for b, c in keys])))
        for name, r in g["panels"].items():
            s, h = r["stored"], r["here"]
            print(f"gate {name:15s} pass={r['pass']} regret stored {s['regret']:.6f} here {h['regret']:.6f} | A/F/Abst/FA "
                  + "/".join(str(s[n]) for n in COUNTS[:4]) + " here " + "/".join(str(h[n]) for n in COUNTS[:4])
                  + f" | cells differing {r['cells_with_different_action']}, max pred diff {r['max_abs_prediction_difference']:.4f}", flush=True)
        if a.gate_only:
            Path(a.gate_only).write_text(json.dumps(g, indent=1) + "\n")
            return
        panels = {}
        for b, c in keys:
            jobs = [(b, c, k) for k in range(1, N_ASSIGN[b] + 1)]
            panels[f"{b}/{c}"] = panel(b, c, list(ex.map(run, jobs, chunksize=5)), g["panels"][f"{b}/{c}"])
            print(f"done {b}/{c} at {time.time() - t0:.0f} s", flush=True)
    result = {
        "analysis": "s5_fold_assignment_sensitivity",
        "status": "retrospective; added in revision after the primary results were known; one source checkpoint per benchmark",
        "environment": env(),
        "config": {"alpha": ALPHA, "n_assignments": N_ASSIGN, "salts": "1..n", "id_format": "salt=<k>|<candidate>|seed=<s>|condition=<condition>",
                   "n_boot": N_BOOT, "bootstrap_seed": BOOT_SEED, "tie_tolerance": TOL, "gate_regret_tolerance": GATE_TOL},
        "reproduction_gate": g,
        "reproduction_gate_other_environment": json.loads(Path(a.attach_gate).read_text()) if a.attach_gate else None,
        "panels": panels,
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")

    for name, r in panels.items():
        k, v, n, p = r["kga_regret"], r["share_kga_regret_below"], r["counts"], r["point_rule"]
        print(f"\n## {name}: {r['n_assignments']} assignments, {r['n_cells']} cells ({r['n_distinct_feature_outcome_rows']} distinct rows, "
              f"{r['n_nonbeneficial_cells']} with B<=0), adapt {r['regret_always_adapt']:.5f} freeze {r['regret_always_freeze']:.5f}")
        print("  KGA regret " + " ".join(f"{a} {b:.5f}" for a, b in k.items()))
        cr = r["canonical_regret"]
        print(f"  canonical stored {cr['stored']:.5f} (percentile {cr['percentile_stored']:.1f}), here {cr['here']:.5f} ({cr['percentile_here']:.1f})")
        print(f"  share below adapt {v['always_adapt']:.4f} freeze {v['always_freeze']:.4f} both {v['both']:.4f}")
        print("  " + "; ".join(f"{a} {b['mean']:.2f} [{b['min']:.0f},{b['max']:.0f}]" for a, b in n.items()))
        i = r["inclusion"]
        print(f"  zero false ADAPT {r['share_zero_false_adapt']:.4f}; zero wrong {r['share_zero_wrong']:.4f}; inclusion {i['mean']:.4f} [{i['min']:.4f},{i['max']:.4f}]")
        f, pv = p["false_adapt"], p["share_regret_below"]
        print("  point regret " + " ".join(f"{a} {b:.5f}" for a, b in p["regret"].items()))
        print(f"  point false ADAPT {f['mean']:.2f} [{f['min']:.0f},{f['max']:.0f}], zero in {p['share_zero_false_adapt']:.4f}; below adapt {pv['always_adapt']:.4f} "
              f"freeze {pv['always_freeze']:.4f} both {pv['both']:.4f}; below KGA {p['share_regret_below_kga']:.4f}")
        for pol, d in r["fold_averaged_gaps"].items():
            for u, q in d.items():
                print(f"  gap vs {pol} by {u}: {q['gap']:+.5f} [{q['ci95'][0]:+.5f},{q['ci95'][1]:+.5f}] excludes zero {q['excludes_zero']}; "
                      f"units {q['n_units']}: {q['units_favouring_kga']} KGA, {q['units_favouring_fixed_policy']} fixed, {q['units_tied']} tied")
    print(f"\nrun time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
