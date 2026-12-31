#!/usr/bin/env python3
"""Non-oracle simulation with small but nonzero benefits.

Same construction as nonoracle_population_diagnostic.py: a linear benefit
predictor is fitted on 15 development episodes of m=32, residuals come from
N_cal episodes of size m, and one fresh episode is scored. The published
design used Delta in {-0.6, 0, 0.6}, so every point-rule error fell on a tie.

Design A (fixed magnitude): Delta = delta * z, z in {-1, +1}, no ties.
Design B (continuum):       Delta = 0.6 * z, z ~ Uniform[-1, 1].

Wrong direction = ADAPT with Delta < 0 or FREEZE with Delta > 0. ABSTAIN keeps
the frozen model. Harm = |Delta| on false ADAPT; forgone = Delta on helpful
episodes not adapted; regret = harm + forgone.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"
MAGNITUDES = (0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60)
ALPHA_CELL = DELTA_SAMPLING = 0.05
REPS = 20_000


def draw(rng, shape, m, design, delta):
    z = rng.choice([-1.0, 1.0], size=shape) if design == "A" else rng.uniform(-1, 1, size=shape)
    d = (delta if design == "A" else 0.6) * z
    return z, d, 2 * rng.binomial(m, (1 + d) / 2) / m - 1


def simulate(rng, n_cal, m, design, delta=None, reps=REPS):
    zf, _, bf = draw(rng, (reps, 15), 32, design, delta)
    zc, bc = zf - zf.mean(1, keepdims=True), bf - bf.mean(1, keepdims=True)
    var = (zc**2).sum(1)
    slope = np.where(var > 0, (zc * bc).sum(1) / np.where(var > 0, var, 1), 0.0)
    ic = bf.mean(1) - slope * zf.mean(1)
    z, _, b = draw(rng, (reps, n_cal), m, design, delta)
    k = math.ceil((n_cal + 1) * (1 - ALPHA_CELL))
    eps = np.sort(np.abs(slope[:, None] * z + ic[:, None] - b), 1)[:, k - 1]
    z, d, b = draw(rng, reps, m, design, delta)
    h = slope * z + ic
    # Paired 0/1 accuracy differences lie in [-1, 1].
    samp = math.sqrt(2 * math.log(2 / DELTA_SAMPLING) / m)
    return d, b, h, dict(point=np.zeros(reps), cell=eps, population=eps + samp)


def summarise(d, h, rad, keep=None):
    keep = np.ones(len(d), bool) if keep is None else keep
    d, h, rad = d[keep], h[keep], rad[keep]
    a, f = h - rad > 0, h + rad < 0
    harm, forgone = np.where(a, np.maximum(-d, 0), 0), np.where(~a, np.maximum(d, 0), 0)
    return dict(n=len(d), wrong=float(((a & (d < 0)) | (f & (d > 0))).mean()), false_adapt=float((a & (d < 0)).mean()),
                false_freeze=float((f & (d > 0)).mean()), abstain=float((~a & ~f).mean()), harm=float(harm.mean()),
                forgone=float(forgone.mean()), regret=float((harm + forgone).mean()))


def main():
    rng = np.random.default_rng(20261227)
    rows = []
    for n_cal in (19, 39, 99):
        for m in (128, 512, 2048):
            for delta in MAGNITUDES:
                d, b, h, radii = simulate(rng, n_cal, m, "A", delta)
                for rule, r in radii.items():
                    rows.append(dict(design="A", n_cal=n_cal, m=m, magnitude=delta, rule=rule, **summarise(d, h, r)))
                rows[-2]["cell_inclusion"] = float((np.abs(h - b) <= radii["cell"]).mean())
            d, b, h, radii = simulate(rng, n_cal, m, "B", reps=5 * REPS)
            for lo, hi in ((0, .02), (.02, .05), (.05, .1), (.1, .2), (.2, .4), (.4, .6), (0, .6)):
                keep = (np.abs(d) >= lo) & (np.abs(d) <= hi)
                for rule, r in radii.items():
                    rows.append(dict(design="B", n_cal=n_cal, m=m, magnitude=[lo, hi], rule=rule, **summarise(d, h, r, keep)))
    OUT.mkdir(exist_ok=True)
    (OUT / "e4_small_benefit.json").write_text(json.dumps(dict(status="SYNTHETIC", reps=REPS, seed=20261227, rows=rows), indent=1) + "\n")
    for r in rows:
        if r["n_cal"] == 39 and r["m"] == 512:
            print(r["design"], r["magnitude"], f"{r['rule']:10}", *(f"{k}={r[k]:.4f}" for k in ("wrong", "false_adapt", "abstain", "harm", "forgone", "regret")), r.get("cell_inclusion", ""))
    for rule in ("point", "cell", "population"):
        q = [r["wrong"] for r in rows if r["rule"] == rule]
        print(rule, "max wrong-direction over all configurations", max(q))


if __name__ == "__main__":
    main()
