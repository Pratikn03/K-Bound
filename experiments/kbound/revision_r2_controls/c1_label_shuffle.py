#!/usr/bin/env python3
"""C1 - label-shuffle control: is the benefit predictor's signal real?

DESIGN (written before the first execution; not changed afterwards).

Panel   : CIFAR-10-C reconciled panel, candidates tent / eata / sar, 5 stream
          seeds x 432 conditions = 2,160 cells per candidate.
Pipeline: the published primary configuration of e1 ("primary/cell/A"): one fit
          per stream seed, five random cell folds (split salt 0), 30% of the
          non-scored cells for calibration, GBRT config A (250 trees, depth 2,
          lr 0.05, subsample 0.8, seed 0), split-conformal radius with exact
          rank at alpha = 0.10. Code is imported from e1 (load, fit_eval,
          primary_folds); nothing is re-implemented.
Real    : the pipeline unchanged (must agree with the stored e1 result up to
          the documented platform differences; the comparison is recorded).
Control : inside each (candidate, stream seed, fold), the benefit labels B of
          the fitting-and-calibration cells (all cells not in the scored fold)
          are permuted uniformly at random among those cells, one joint
          permutation over fitting and calibration together. Z is untouched, so
          the marginal distribution of B is preserved and its link to Z is
          destroyed. The scored fold keeps its Z and is evaluated against its
          TRUE B. The fold assignment is identical to the real run.
Seeds   : 10 permutation seeds, 0..9. The generator for one permutation is
          numpy default_rng([20261227, permutation_seed, candidate_index,
          stream_seed, fold]).
Reported: per candidate, real vs shuffled (mean, min, max over the 10
          permutation seeds; every seed also stored): scored MAE; R^2 of the
          prediction against true B over the 2,160 scored cells (1 - SSE/SST,
          SST about the candidate's mean B); mean radius; interval inclusion;
          ADAPT / FREEZE / ABSTAIN counts; wrong decisions (ADAPT with B <= 0
          or FREEZE with B >= 0), regret = mean(max(B,0) - B*1[ADAPT]) as in e1.
          Label-free reference rules (always freeze / always adapt / constant
          mean prediction) are stored to read the regret and MAE columns.
Expected if the signal is real: R^2 near 0 (or slightly negative), a wider
radius, few commitments. A shuffled predictor may still commit in one direction
if the marginal mean of B is far from zero relative to its spread, because a
constant prediction with a marginal conformal radius can exclude zero; that
would not be evidence of signal in Z and is reported as it falls.

Status: retrospective, descriptive analysis of opened, dependent records.
Run from the repository root:
    PYTHONDONTWRITEBYTECODE=1 python3.11 experiments/kbound/revision_r2_controls/c1_label_shuffle.py
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sklearn

from _common import CANDIDATES, OUT, ROOT, line, load, metrics, primary_replay, reference, summarise

PERM_SEEDS = tuple(range(10))
BASE = 20261227


def run(args):
    cand, perm = args
    rows = load(cand)
    B = np.array([r["B"] for r in rows])
    if perm is None:
        return cand, perm, metrics(B, *primary_replay(rows))

    def hook(seed, fold, fit, cal, score):
        rng = np.random.default_rng([BASE, perm, CANDIDATES.index(cand), seed, fold])
        pool = fit + cal
        labels = np.array([r["B"] for r in pool])[rng.permutation(len(pool))]
        new = [dict(r, B=float(b)) for r, b in zip(pool, labels, strict=True)]
        return new[:len(fit)], new[len(fit):], score

    return cand, perm, metrics(B, *primary_replay(rows, hook))


def main():
    jobs = [(c, p) for c in CANDIDATES for p in (None, *PERM_SEEDS)]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(run, jobs))
    e1 = json.loads((ROOT / "experiments/kbound/revision_r1/results/e1_coverage_factorial.json").read_text())["rows"]
    out = {}
    for c in CANDIDATES:
        real = next(m for cc, p, m in res if cc == c and p is None)
        shuf = [dict(m, permutation_seed=p) for cc, p, m in res if cc == c and p is not None]
        z = next(r for r in e1 if (r["candidate"], r["pipeline"], r["holdout"], r["gbrt"], r["split_salt"]) == (c, "primary", "cell", "A", 0))
        out[c] = dict(real=real, shuffled=summarise(shuf), shuffled_runs=shuf, reference=reference(np.array([r["B"] for r in load(c)])),
                      stored_e1_primary_cell_A=dict(adapt=z["adapt"], freeze=z["freeze"], abstain=z["abstain"], inclusion=z["inclusion"],
                                                    mean_radius=z["mean_radius"], scored_mae=z["scored_mae"], regret=z["regret"]))
    OUT.mkdir(exist_ok=True)
    (OUT / "c1_label_shuffle.json").write_text(json.dumps(dict(
        status="RETROSPECTIVE_DESCRIPTIVE", control="label_shuffle", design="primary/cell/A, split salt 0, alpha 0.10",
        permutation_seeds=PERM_SEEDS, base_seed=BASE, versions=dict(numpy=np.__version__, sklearn=sklearn.__version__),
        candidates=out), indent=1) + "\n")
    for c, v in out.items():
        s, ref = v["stored_e1_primary_cell_A"], v["reference"]
        print(f"{c}: n={v['real']['n']} mean B={ref['mean_B']:+.4f} sd={ref['sd_B']:.4f} B>0 {100 * ref['frac_B_positive']:.1f}% | "
              f"regret always-freeze {100 * ref['regret_always_freeze']:.4f}pp always-adapt {100 * ref['regret_always_adapt']:.4f}pp "
              f"constant-mean MAE {ref['mae_constant_mean']:.4f}")
        print(f"  stored e1 (Linux)      A/F/Ab={s['adapt']}/{s['freeze']}/{s['abstain']} incl={100 * s['inclusion']:.1f}% rad={s['mean_radius']:.4f} MAE={s['scored_mae']:.4f}")
        print(line("real", v["real"]))
        print(line("shuffled (mean of 10)", v["shuffled"]))
        sh = v["shuffled"]
        print(f"  shuffled range         R2 [{sh['r2']['min']:+.3f},{sh['r2']['max']:+.3f}] adapt [{sh['adapt']['min']:.0f},{sh['adapt']['max']:.0f}] "
              f"freeze [{sh['freeze']['min']:.0f},{sh['freeze']['max']:.0f}] wrong [{sh['wrong']['min']:.0f},{sh['wrong']['max']:.0f}]")


if __name__ == "__main__":
    main()
