#!/usr/bin/env python3
"""Coverage-gap attribution: what separates the primary CIFAR-10-C panel from
the held-out-corruption study.

The two published studies differ in more than the held-out unit. This script
crosses, on identical saved records, three factors:

  pipeline : "primary"  = per-seed fits, random 30% cell calibration
             "shared"   = five seeds pooled, semantic groups split 50/25/25
  holdout  : "cell"     = random cells (published primary design)
             "group"    = complete semantic groups (repeats, and seeds when pooled)
             "family"   = a complete corruption type (published shared design)
  gbrt     : "A" = 250 trees, subsample 0.8, seed 0        (published primary)
             "B" = 100 trees, no subsampling, seed 20260921 (published shared)

Published endpoints are primary/cell/A and shared/family/B. They must be
reproduced before the other cells are interpreted. This is a retrospective
analysis of opened, dependent records: rates are descriptive.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from kga.calibration_value import digest, exact_radius, grouped_roles, semantic_group  # noqa: E402
from kga.crossfit import _stable_order, controlled_grid_crossfit  # noqa: E402

SRC = ROOT / "experiments/kbound/results/reconciled_panels_v1/source/cifar10c"
OUT = Path(__file__).resolve().parent / "results"
GBRT = {
    "A": dict(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0),
    "B": dict(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=1.0, random_state=20260921),
}
ALPHA = 0.10


def load(cand):
    rows = []
    for seed in range(5):
        for r in json.loads((SRC / f"per_condition_cifar10c_{cand}_seed{seed}.json").read_text())["records"]:
            name = f"{r['benchmark']}/{r['method']}"
            rows.append(dict(
                id=digest([name, r["seed"], r["condition"]]), seed=seed, condition=r["condition"],
                sid=f"{cand}|seed={seed}|condition={r['condition']}",
                group=semantic_group(r["condition"]), environment=r["condition"].split("|")[0],
                z=np.asarray(r["Z"], float), frozen_score=r["a0"], candidate_score=r["a_adapted"], B=r["B"],
                y=r["a_adapted"] - r["a0"]))
    return rows


def fit_eval(fit, cal, score, cfg, ykey):
    X = lambda rs: np.stack([r["z"] for r in rs])  # noqa: E731
    Y = lambda rs: np.array([r[ykey] for r in rs])  # noqa: E731
    m = GradientBoostingRegressor(**GBRT[cfg]).fit(X(fit), Y(fit))
    res = np.abs(m.predict(X(cal)) - Y(cal))
    return m.predict(X(score)), exact_radius(res, ALPHA), float(res.mean()), len(fit), len(cal)


def primary_folds(rows, holdout, salt):
    """Primary pipeline for one seed; only the scored partition changes."""
    ids = [r["sid"] for r in rows]
    if holdout == "cell":
        order = _stable_order(ids, salt="score-fold", random_state=salt)
        folds = [order[i::5] for i in range(5)]
    else:
        key = "group" if holdout == "group" else "environment"
        units = sorted({r[key] for r in rows}, key=lambda g: digest(["score-fold", salt, g]))
        k = 5 if holdout == "group" else len(units)
        where = {u: i % k for i, u in enumerate(units)}
        folds = [[i for i, r in enumerate(rows) if where[r[key]] == f] for f in range(k)]
    for f, score in enumerate(folds):
        rest = sorted(set(range(len(rows))) - set(score))
        order = _stable_order([ids[i] for i in rest], salt=f"calibration-fold:{f}", random_state=salt)
        rest = [rest[i] for i in order]
        n = int(np.ceil(0.30 * len(rest)))
        yield [rest[i] for i in range(n, len(rest))], rest[:n], score


def run(args):
    cand, pipeline, holdout, cfg, salt = args
    rows = load(cand)
    n = len(rows)
    pred, rad = np.empty(n), np.empty(n)
    calmae, nf, nc = [], [], []
    if pipeline == "primary":
        for seed in range(5):
            idx = [i for i, r in enumerate(rows) if r["seed"] == seed]
            sub = [rows[i] for i in idx]
            for fit, cal, score in primary_folds(sub, holdout, salt):
                p, e, m, a, b = fit_eval([sub[i] for i in fit], [sub[i] for i in cal], [sub[i] for i in score], cfg, "B")
                g = [idx[i] for i in score]
                pred[g], rad[g] = p, e
                calmae.append(m); nf.append(a); nc.append(b)
    else:
        pos = {r["id"]: i for i, r in enumerate(rows)}
        if holdout == "family":
            units = [(e, [r for r in rows if r["environment"] == e]) for e in sorted({r["environment"] for r in rows})]
            names = [f"environment:{e}:all:all" for e, _ in units]
            scores = [s for _, s in units]
        else:
            key = "group" if holdout == "group" else "id"
            gs = sorted({r[key] for r in rows}, key=lambda g: digest(["score_groups", salt, g]))
            where = {g: i % 6 for i, g in enumerate(gs)}
            scores = [[r for r in rows if where[r[key]] == f] for f in range(6)]
            names = [f"{holdout}:{f}" for f in range(6)]
        for name, score in zip(names, scores, strict=False):
            sid = {r["id"] for r in score}
            rest = [r for r in rows if r["id"] not in sid]
            if salt:
                name = f"{name}:{salt}"
            roles = grouped_roles(rest, salt=name)
            p, e, m, a, b = fit_eval(roles["fit"], roles["cal"], score, cfg, "y")
            g = [pos[r["id"]] for r in score]
            pred[g], rad[g] = p, e
            calmae.append(m); nf.append(a); nc.append(b)
    B = np.array([r["B"] for r in rows])
    err = np.abs(pred - B)
    ad, fr = pred - rad > 0, pred + rad < 0
    env = np.array([r["environment"] for r in rows])
    return dict(
        candidate=cand, pipeline=pipeline, holdout=holdout, gbrt=cfg, split_salt=salt, n=n,
        inclusion=float((err <= rad).mean()), mean_radius=float(rad.mean()),
        calibration_mae=float(np.mean(calmae)), scored_mae=float(err.mean()),
        scored_error_q90=float(np.quantile(err, .9, method="higher")),
        adapt=int(ad.sum()), freeze=int(fr.sum()), abstain=int((~ad & ~fr).sum()),
        fa_u=float((ad & (B <= 0)).mean()), ff_u=float((fr & (B >= 0)).mean()),
        regret=float((np.maximum(B, 0) - B * ad).mean()),
        n_fit=[min(nf), max(nf)], n_cal=[min(nc), max(nc)],
        inclusion_by_family={e: float((err <= rad)[env == e].mean()) for e in sorted(set(env))})


def main():
    # Endpoint check 1: this primary implementation equals the maintained library.
    rows = [r for r in load("tent") if r["seed"] == 0]
    lib = controlled_grid_crossfit(np.stack([r["z"] for r in rows]), [r["B"] for r in rows],
                                   sample_ids=[r["sid"] for r in rows], alpha=ALPHA)
    mine = np.empty(len(rows))
    for fit, cal, score in primary_folds(rows, "cell", 0):
        mine[score] = fit_eval([rows[i] for i in fit], [rows[i] for i in cal], [rows[i] for i in score], "A", "B")[0]
    assert np.array_equal(mine, lib.prediction), "primary reimplementation drifted from kga.crossfit"

    salts = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    jobs = [(c, p, h, g, s) for c in ("tent", "eata", "sar") for p in ("primary", "shared")
            for h in ("cell", "group", "family") for g in ("A", "B") for s in salts]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(run, jobs, chunksize=2))
    OUT.mkdir(exist_ok=True)
    (OUT / "e1_coverage_factorial.json").write_text(json.dumps(dict(
        status="RETROSPECTIVE_DESCRIPTIVE", versions=dict(numpy=np.__version__, sklearn=sklearn.__version__),
        gbrt=GBRT, alpha=ALPHA, rows=out), indent=1) + "\n")
    for c in ("tent", "eata", "sar"):
        for p in ("primary", "shared"):
            for h in ("cell", "group", "family"):
                for g in ("A", "B"):
                    q = [r for r in out if (r["candidate"], r["pipeline"], r["holdout"], r["gbrt"]) == (c, p, h, g)]
                    inc = [r["inclusion"] for r in q]
                    z = q[0]
                    print(f"{c:4} {p:7} {h:6} {g} inc0={100*z['inclusion']:.2f} mean={100*np.mean(inc):.1f} "
                          f"[{100*min(inc):.1f},{100*max(inc):.1f}] rad={z['mean_radius']:.4f} calMAE={z['calibration_mae']:.4f} "
                          f"MAE={z['scored_mae']:.4f} reg={z['regret']:.4f} FAu={z['fa_u']:.4f} "
                          f"{z['adapt']}/{z['freeze']}/{z['abstain']} fit{z['n_fit']} cal{z['n_cal']}")


if __name__ == "__main__":
    main()
