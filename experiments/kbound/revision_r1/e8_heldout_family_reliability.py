#!/usr/bin/env python3
"""Held-out corruption types: coverage and decision errors per type, with uncertainty.

Uses the published held-out configuration (five seeds pooled, semantic groups
split 50/25/25, 100 trees, each corruption type scored by a model that never
saw it). For every candidate and held-out type it reports inclusion, FA_u, FF_u
and the conditional rates, with 95% percentile intervals from 2,000 bootstrap
resamples of the 36 semantic groups inside the type (a group = 5 stream seeds x
2 repeats of one condition; cells within a group are dependent).

It then asks how the coverage failures affect decisions: every missed cell is
classified as a wrong-direction commitment, a commitment in the right
direction, or an abstention. All cells come from one source checkpoint, so the
intervals describe stream and condition variation only.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_coverage_factorial import OUT, fit_eval, load  # noqa: E402

from kga.calibration_value import grouped_roles  # noqa: E402

NBOOT = 2000


def replay(cand):
    rows = load(cand)
    pos = {r["id"]: i for i, r in enumerate(rows)}
    pred, rad = np.empty(len(rows)), np.empty(len(rows))
    for e in sorted({r["environment"] for r in rows}):
        score = [r for r in rows if r["environment"] == e]
        roles = grouped_roles([r for r in rows if r["environment"] != e], salt=f"environment:{e}:all:all")
        p, eps, *_ = fit_eval(roles["fit"], roles["cal"], score, "B", "y")
        g = [pos[r["id"]] for r in score]
        pred[g], rad[g] = p, eps
    return rows, pred, rad


def rates(B, pred, rad):
    a, f, inc = pred - rad > 0, pred + rad < 0, np.abs(pred - B) <= rad
    fa, ff = a & (B <= 0), f & (B >= 0)
    return dict(inclusion=inc.mean(), fa_u=fa.mean(), ff_u=ff.mean(), wrong=(fa | ff).mean(),
                fa_c=fa.sum() / a.sum() if a.sum() else np.nan, ff_c=ff.sum() / f.sum() if f.sum() else np.nan,
                commitment=(a | f).mean())


def analyse(cand):
    rows, pred, rad = replay(cand)
    B = np.array([r["B"] for r in rows])
    env = np.array([r["environment"] for r in rows])
    grp = np.array([r["group"] for r in rows])
    rng = np.random.default_rng(20261228)
    fam = {}
    for e in sorted(set(env)):
        idx = np.flatnonzero(env == e)
        groups = [idx[grp[idx] == g] for g in sorted(set(grp[idx]))]
        point = rates(B[idx], pred[idx], rad[idx])
        boot = []
        for _ in range(NBOOT):
            j = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
            boot.append(rates(B[j], pred[j], rad[j]))
        a, f = pred[idx] - rad[idx] > 0, pred[idx] + rad[idx] < 0
        fam[e] = dict(n=len(idx), n_groups=len(groups), adapt=int(a.sum()), freeze=int(f.sum()),
                      false_adapt=int((a & (B[idx] <= 0)).sum()), false_freeze=int((f & (B[idx] >= 0)).sum()),
                      mean_radius=float(rad[idx].mean()), mae=float(np.abs(pred[idx] - B[idx]).mean()),
                      **{k: dict(value=float(v), ci95=[float(x) for x in np.nanpercentile([b[k] for b in boot], [2.5, 97.5])]
                                 if not np.isnan(v) else None) for k, v in point.items()})
    a, f, miss = pred - rad > 0, pred + rad < 0, np.abs(pred - B) > rad
    wrong = (a & (B <= 0)) | (f & (B >= 0))
    pooled = {k: float(v) for k, v in rates(B, pred, rad).items()}
    return cand, dict(by_family=fam, pooled=pooled, adapt=int(a.sum()), freeze=int(f.sum()), abstain=int((~a & ~f).sum()),
                      missed=dict(cells=int(miss.sum()), wrong_direction=int((miss & wrong).sum()),
                                  committed_right_direction=int((miss & (a | f) & ~wrong).sum()), abstained=int((miss & ~a & ~f).sum()),
                                  median_abs_benefit=float(np.median(np.abs(B[miss]))), median_radius=float(np.median(rad[miss]))),
                      covered=dict(cells=int((~miss).sum()), wrong_direction=int((~miss & wrong).sum())),
                      wrong_cells=[dict(condition=rows[i]["condition"], seed=rows[i]["seed"], B=float(B[i]), prediction=float(pred[i]),
                                        radius=float(rad[i])) for i in np.flatnonzero(wrong)])


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        res = dict(ex.map(analyse, ("tent", "eata", "sar")))
    (OUT / "e8_heldout_family_reliability.json").write_text(json.dumps(dict(status="RETROSPECTIVE_DESCRIPTIVE", bootstrap=NBOOT, candidates=res), indent=1) + "\n")
    for c, r in res.items():
        print(c, {k: round(v, 4) for k, v in r["pooled"].items()}, r["adapt"], r["freeze"], r["abstain"], "\n  missed", r["missed"], "covered", r["covered"])
        for e, v in r["by_family"].items():
            g = lambda k: f"{100 * v[k]['value']:.1f} [{100 * v[k]['ci95'][0]:.1f},{100 * v[k]['ci95'][1]:.1f}]" if v[k]["ci95"] else "--"  # noqa: E731
            print(f"  {e:17} incl {g('inclusion')} FAu {g('fa_u')} FFu {g('ff_u')} FAc {g('fa_c')} A/F {v['adapt']}/{v['freeze']} fA/fF {v['false_adapt']}/{v['false_freeze']} mae {v['mae']:.4f} rad {v['mean_radius']:.4f}")
