"""Shared helpers for the R2 control analyses (C1, C2).

Everything model-related is imported from revision_r1/e1_coverage_factorial.py:
`load`, `fit_eval`, `primary_folds` and the GBRT configurations. This module only
adds the replay loop of the published primary design (per-seed fits, random cell
folds with split salt 0, GBRT config A, alpha = 0.10) with a hook that lets a
control alter the fitting and calibration rows, and the metric summary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "revision_r1"))
from e1_coverage_factorial import ROOT, fit_eval, load, primary_folds  # noqa: E402,F401

OUT = HERE / "results"
CANDIDATES = ("tent", "eata", "sar")
SPLIT_SALT = 0  # the published split
CFG = "A"       # the published primary GBRT configuration


def primary_replay(rows, hook=None):
    """Primary/cell/A replay. `hook(seed, fold, fit, cal, score)` may return altered
    (fit, cal, score) row lists; scored rows are always evaluated against true B by
    the caller. Returns prediction, radius (aligned with `rows`) and mean cal MAE."""
    pred, rad, calmae = np.empty(len(rows)), np.empty(len(rows)), []
    for seed in range(5):
        idx = [i for i, r in enumerate(rows) if r["seed"] == seed]
        sub = [rows[i] for i in idx]
        for f, (fit, cal, score) in enumerate(primary_folds(sub, "cell", SPLIT_SALT)):
            F, C, S = [sub[i] for i in fit], [sub[i] for i in cal], [sub[i] for i in score]
            if hook is not None:
                F, C, S = hook(seed, f, F, C, S)
            p, e, m, _, _ = fit_eval(F, C, S, CFG, "B")
            g = [idx[i] for i in score]
            pred[g], rad[g] = p, e
            calmae.append(m)
    return pred, rad, float(np.mean(calmae))


def metrics(B, pred, rad, calmae=None):
    """B is the TRUE benefit of every scored cell."""
    err = np.abs(pred - B)
    a, f = pred - rad > 0, pred + rad < 0
    fa, ff = a & (B <= 0), f & (B >= 0)
    out = dict(
        n=int(len(B)), mae=float(err.mean()),
        r2=float(1 - ((pred - B) ** 2).sum() / ((B - B.mean()) ** 2).sum()),
        pearson=float(np.corrcoef(pred, B)[0, 1]) if pred.std() > 0 else float("nan"),
        mean_radius=float(rad.mean()), inclusion=float((err <= rad).mean()),
        adapt=int(a.sum()), freeze=int(f.sum()), abstain=int((~a & ~f).sum()),
        false_adapt=int(fa.sum()), false_freeze=int(ff.sum()), wrong=int((fa | ff).sum()),
        regret=float((np.maximum(B, 0) - B * a).mean()))  # e1 definition
    if calmae is not None:
        out["calibration_mae"] = calmae
    return out


def reference(B):
    """Label-free constant rules, for reading the regret column."""
    return dict(mean_B=float(B.mean()), sd_B=float(B.std()), frac_B_positive=float((B > 0).mean()),
                regret_always_freeze=float(np.maximum(B, 0).mean()),
                regret_always_adapt=float((np.maximum(B, 0) - B).mean()),
                mae_constant_mean=float(np.abs(B - B.mean()).mean()))


def summarise(runs):
    keys = [k for k in runs[0] if k != "n" and isinstance(runs[0][k], (int, float))]
    return {k: dict(mean=float(np.mean([r[k] for r in runs])), min=float(np.min([r[k] for r in runs])),
                    max=float(np.max([r[k] for r in runs]))) for k in keys}


def line(label, m):
    g = (lambda k: m[k]["mean"]) if isinstance(m["mae"], dict) else (lambda k: m[k])
    return (f"  {label:22} MAE={g('mae'):.4f} R2={g('r2'):+.3f} rad={g('mean_radius'):.4f} incl={100 * g('inclusion'):5.1f}% "
            f"A/F/Ab={g('adapt'):7.1f}/{g('freeze'):6.1f}/{g('abstain'):7.1f} wrong={g('wrong'):5.1f} "
            f"(fA {g('false_adapt'):.1f}, fF {g('false_freeze'):.1f}) regret={100 * g('regret'):.4f}pp")
