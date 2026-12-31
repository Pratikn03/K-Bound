#!/usr/bin/env python3
"""C2 - noise-feature controls: does performance come from Z, and is it robust to
irrelevant features?

DESIGN (written before the first execution; not changed afterwards).

Panel and pipeline: identical to C1 - CIFAR-10-C reconciled panel, candidates
tent / eata / sar, 2,160 cells each, the published primary configuration of e1
("primary/cell/A": per-stream-seed fits, five random cell folds with split salt
0, 30% calibration, GBRT config A, exact-rank split-conformal radius at alpha =
0.10), imported from e1. Benefit labels B are untouched everywhere.
Real    : the pipeline with the 11-dimensional evidence vector Z.
(a) noise_only : Z of every cell is replaced by an i.i.d. standard-normal
          vector of the same shape (2,160 x 11 per candidate). The same noise
          vector stays attached to a cell in every fold, as a real feature
          would. Tests that performance comes from Z.
(b) z_plus_noise: Z is kept and 11 i.i.d. standard-normal columns are appended
          (22 features). Tests robustness to irrelevant features. Note that Z
          is not standardised by the pipeline; trees are scale-invariant, so
          the scale of the noise columns does not matter.
Seeds   : 10 noise seeds, 0..9; the matrix is drawn from numpy
          default_rng([20261228, noise_seed, candidate_index]) and the SAME
          matrix is used for (a) and (b) of a given seed and candidate.
Reported: per candidate, for real / (a) / (b) (mean, min, max over noise seeds,
          every seed stored): scored MAE, R^2 against true B, mean radius,
          interval inclusion, ADAPT / FREEZE / ABSTAIN counts, wrong decisions,
          regret (e1 definition), plus label-free reference rules.
Expected: (a) R^2 near 0, wider radius, commitments only to the extent that the
marginal distribution of B alone supports them; (b) close to the real run, with
some loss allowed. Whatever happens is reported.

Status: retrospective, descriptive analysis of opened, dependent records.
Run from the repository root:
    PYTHONDONTWRITEBYTECODE=1 python3.11 experiments/kbound/revision_r2_controls/c2_noise_features.py
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sklearn

from _common import CANDIDATES, OUT, line, load, metrics, primary_replay, reference, summarise

NOISE_SEEDS = tuple(range(10))
BASE = 20261228
ARMS = ("noise_only", "z_plus_noise")


def run(args):
    cand, arm, seed = args
    rows = load(cand)
    B = np.array([r["B"] for r in rows])
    if arm != "real":
        d = len(rows[0]["z"])
        noise = np.random.default_rng([BASE, seed, CANDIDATES.index(cand)]).standard_normal((len(rows), d))
        rows = [dict(r, z=noise[i] if arm == "noise_only" else np.concatenate([r["z"], noise[i]])) for i, r in enumerate(rows)]
    return cand, arm, seed, metrics(B, *primary_replay(rows))


def main():
    jobs = [(c, "real", None) for c in CANDIDATES] + [(c, a, s) for c in CANDIDATES for a in ARMS for s in NOISE_SEEDS]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(run, jobs))
    out = {}
    for c in CANDIDATES:
        out[c] = dict(real=next(m for cc, a, s, m in res if cc == c and a == "real"),
                      reference=reference(np.array([r["B"] for r in load(c)])))
        for arm in ARMS:
            runs = [dict(m, noise_seed=s) for cc, a, s, m in res if cc == c and a == arm]
            out[c][arm] = summarise(runs)
            out[c][arm + "_runs"] = runs
    OUT.mkdir(exist_ok=True)
    (OUT / "c2_noise_features.json").write_text(json.dumps(dict(
        status="RETROSPECTIVE_DESCRIPTIVE", control="noise_features", design="primary/cell/A, split salt 0, alpha 0.10",
        noise_seeds=NOISE_SEEDS, base_seed=BASE, versions=dict(numpy=np.__version__, sklearn=sklearn.__version__),
        candidates=out), indent=1) + "\n")
    for c, v in out.items():
        ref = v["reference"]
        print(f"{c}: regret always-freeze {100 * ref['regret_always_freeze']:.4f}pp always-adapt {100 * ref['regret_always_adapt']:.4f}pp "
              f"constant-mean MAE {ref['mae_constant_mean']:.4f}")
        print(line("real (Z)", v["real"]))
        for arm in ARMS:
            print(line(f"{arm} (mean of 10)", v[arm]))
            s = v[arm]
            print(f"  {'':22} range R2 [{s['r2']['min']:+.3f},{s['r2']['max']:+.3f}] adapt [{s['adapt']['min']:.0f},{s['adapt']['max']:.0f}] "
                  f"freeze [{s['freeze']['min']:.0f},{s['freeze']['max']:.0f}] wrong [{s['wrong']['min']:.0f},{s['wrong']['max']:.0f}] "
                  f"incl [{100 * s['inclusion']['min']:.1f},{100 * s['inclusion']['max']:.1f}]")


if __name__ == "__main__":
    main()
