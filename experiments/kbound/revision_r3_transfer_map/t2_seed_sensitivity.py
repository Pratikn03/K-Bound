#!/usr/bin/env python3
"""T2 - does the primary result depend on the regressor seed or the fold split?

DESIGN (written before the first execution).

Published primary design (e1 "primary/cell/A"): CIFAR-10-C, one fit per stream seed
and fold, five random cell folds, 30% calibration, GBRT config A (250 trees,
subsample 0.8, random_state 0), split salt 0, alpha = 0.10, exact-rank radius.
2,160 scored cells per candidate. `primary_folds` and `fit_eval` are imported.

(a) regressor seed: random_state 1..10, split salt 0.
(b) fold split: split salt 1..10 (changes score folds and calibration sets), random_state 0.
The baseline (random_state 0, salt 0) is reported next to them and is NOT part of
the ranges. (a) and (b) vary one thing at a time; no crossed runs.

Reported per candidate and arm: min, max, mean of ADAPT / FREEZE / ABSTAIN, false
ADAPT, false FREEZE, wrong decisions, regret, inclusion, mean radius; every run is in the JSON.
"Published" columns are the manuscript's Table 6 counts (macOS panel):
Tent 1094/334/732, EATA 1207/118/835, SAR 1430/0/730, regret 0.0018/0.0016/0.0017.

Headline statements, fixed in advance from the manuscript, each checked on the
baseline, the 10 runs of (a) and the 10 runs of (b):
  H1 Tent: zero false ADAPT.             H2 EATA: zero false ADAPT.
  H3 SAR: at most one false ADAPT.       H4 Tent: zero wrong decisions of either sign.
  H5 EATA: at most one false FREEZE.     H6 SAR: zero FREEZE decisions.
  H7 Tent and H8 EATA: regret below both always-adapt and always-freeze.
  H9 SAR: regret above always-adapt.
  H10 per candidate: pooled inclusion at least 90%.
  H11 Tent: point rule (sign of the same prediction) has lower regret than KGA but more false ADAPT.

Reproduction check: with salts 0..9 the stored e1 results (another platform) must be
matched within 10 cells per action count, 0.02 inclusion and 0.0003 regret; the
baseline must equal the "real" arm of revision_r2_controls/c1 (same platform): 1094/333/733,
1208/120/832, 1427/0/733. Differences are reported; the script stops if exceeded.

Retrospective and descriptive: the runs share the same 2,160 cells and are not
independent replications of the experiment.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r3_transfer_map/t2_seed_sensitivity.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from r3_common import CANDIDATES, GBRT, R1, fit_eval, load, primary_folds, stored, write

PUBLISHED = dict(tent=dict(adapt=1094, freeze=334, abstain=732, regret=.0018), eata=dict(adapt=1207, freeze=118, abstain=835, regret=.0016),
                 sar=dict(adapt=1430, freeze=0, abstain=730, regret=.0017))
C1_REAL = dict(tent=(1094, 333, 733), eata=(1208, 120, 832), sar=(1427, 0, 733))
KEYS = ("adapt", "freeze", "abstain", "false_adapt", "false_freeze", "wrong", "regret", "inclusion", "mean_radius")


def run(args):
    cand, rs, salt = args
    cfg = f"A_rs{rs}"
    GBRT[cfg] = dict(GBRT["A"], random_state=rs)  # in-memory only
    rows = load(cand)
    pred, rad = np.empty(len(rows)), np.empty(len(rows))
    for seed in range(5):
        idx = [i for i, r in enumerate(rows) if r["seed"] == seed]
        sub = [rows[i] for i in idx]
        for fit, cal, sc in primary_folds(sub, "cell", salt):
            g = [idx[i] for i in sc]
            pred[g], rad[g] = fit_eval([sub[i] for i in fit], [sub[i] for i in cal], [sub[i] for i in sc], cfg, "B")[:2]
    B = np.array([r["B"] for r in rows])
    a, f = pred - rad > 0, pred + rad < 0
    fa, ff = a & (B <= 0), f & (B >= 0)
    reg = lambda act: float((np.maximum(B, 0) - B * act).mean())  # noqa: E731
    return dict(candidate=cand, random_state=rs, split_salt=salt, adapt=int(a.sum()), freeze=int(f.sum()), abstain=int((~a & ~f).sum()),
                false_adapt=int(fa.sum()), false_freeze=int(ff.sum()), wrong=int((fa | ff).sum()), regret=reg(a),
                inclusion=float((np.abs(pred - B) <= rad).mean()), mean_radius=float(rad.mean()),
                point_regret=reg(pred > 0), point_false_adapt=int(((pred > 0) & (B <= 0)).sum()),
                always_adapt_regret=reg(np.ones(len(B))), always_freeze_regret=reg(np.zeros(len(B))),
                wrong_cells=[dict(seed=rows[i]["seed"], condition=rows[i]["condition"], B=float(B[i]), prediction=float(pred[i]), radius=float(rad[i]))
                             for i in np.flatnonzero(fa | ff)])


fixed = lambda r: r["regret"] < min(r["always_adapt_regret"], r["always_freeze_regret"])  # noqa: E731
HEADLINES = [
    ("H1 zero false ADAPT", "tent", lambda r: r["false_adapt"] == 0),
    ("H2 zero false ADAPT", "eata", lambda r: r["false_adapt"] == 0),
    ("H3 at most one false ADAPT", "sar", lambda r: r["false_adapt"] <= 1),
    ("H4 zero wrong decisions", "tent", lambda r: r["wrong"] == 0),
    ("H5 at most one false FREEZE", "eata", lambda r: r["false_freeze"] <= 1),
    ("H6 zero FREEZE", "sar", lambda r: r["freeze"] == 0),
    ("H7 regret below both fixed policies", "tent", fixed),
    ("H8 regret below both fixed policies", "eata", fixed),
    ("H9 regret above always-adapt", "sar", lambda r: r["regret"] > r["always_adapt_regret"]),
    *[("H10 inclusion at least 90%", c, lambda r: r["inclusion"] >= .90) for c in CANDIDATES],
    ("H11 point rule: lower regret, more false ADAPT", "tent", lambda r: r["point_regret"] < r["regret"] and r["point_false_adapt"] > r["false_adapt"]),
]


def main():
    jobs = [(c, rs, s) for c in CANDIDATES for rs, s in [(0, 0)] + [(k, 0) for k in range(1, 11)] + [(0, k) for k in range(1, 11)]]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(run, jobs))
    arms = {c: dict(baseline=[r for r in out if r["candidate"] == c and r["random_state"] == r["split_salt"] == 0],
                    regressor_seed=[r for r in out if r["candidate"] == c and r["random_state"] > 0],
                    fold_split=[r for r in out if r["candidate"] == c and r["split_salt"] > 0]) for c in CANDIDATES}
    # reproduction check
    e1 = {(r["candidate"], r["split_salt"]): r for r in stored(R1, "e1_coverage_factorial.json")["rows"]
          if (r["pipeline"], r["holdout"], r["gbrt"]) == ("primary", "cell", "A")}
    rep = dict(per_run=[], baseline_equals_c1=all(tuple(arms[c]["baseline"][0][k] for k in KEYS[:3]) == C1_REAL[c] for c in CANDIDATES))
    for r in out:
        w = e1.get((r["candidate"], r["split_salt"])) if r["random_state"] == 0 else None
        if w:
            rep["per_run"].append(dict(candidate=r["candidate"], split_salt=r["split_salt"], **{k: r[k] - w[k] for k in ("adapt", "freeze", "abstain", "inclusion", "regret")}))
    rep["max_abs_difference"] = {k: max(abs(x[k]) for x in rep["per_run"]) for k in ("adapt", "freeze", "abstain", "inclusion", "regret")}
    m = rep["max_abs_difference"]
    rep["passed"] = rep["baseline_equals_c1"] and max(m["adapt"], m["freeze"], m["abstain"]) <= 10 and m["inclusion"] <= .02 and m["regret"] <= .0003
    print("REPRODUCTION", {k: v for k, v in rep.items() if k != "per_run"})
    if not rep["passed"]:
        raise SystemExit("reproduction check failed")
    summary = {c: {a: {k: dict(min=min(r[k] for r in rs), max=max(r[k] for r in rs), mean=float(np.mean([r[k] for r in rs]))) for k in KEYS}
                   for a, rs in v.items()} for c, v in arms.items()}
    heads = [dict(statement=h, candidate=c, **{a: [sum(map(t, rs)), len(rs)] for a, rs in arms[c].items()}) for h, c, t in HEADLINES]
    write("t2_seed_sensitivity.json", dict(analysis="T2", published=PUBLISHED, reproduction=rep, summary=summary, headlines=heads, runs=out))
    for c in CANDIDATES:
        print(f"\n{c} published {PUBLISHED[c]}")
        for a, s in summary[c].items():
            print(f"  {a:15}", "  ".join(f"{k}={v['min']:.4g}..{v['max']:.4g} ({v['mean']:.4g})" for k, v in s.items()))
    for h in heads:
        print(f"{h['candidate']:4} {h['statement']:48} baseline {h['baseline']} regressor {h['regressor_seed']} split {h['fold_split']}")


if __name__ == "__main__":
    main()
