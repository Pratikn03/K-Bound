#!/usr/bin/env python3
"""C3 - held-out corruption severity: does the calibration transfer across severity?

DESIGN (written before the first execution; not changed afterwards).

Mirrors revision_r1/e8_heldout_family_reliability.py, with the held-out unit
changed from a corruption TYPE to a corruption SEVERITY (second field of the
condition string). The scored severity is absent from fitting and calibration.

Pipeline (the published held-out configuration, as in e8): the five stream
seeds are pooled; the cells of the non-held-out severities are split by
semantic group into fit / tune / cal = 50 / 25 / 25 with
kga.calibration_value.grouped_roles (salt "severity:<level>:all:all"; the tune
part is unused, as in e8); GBRT config B (100 trees, depth 2, lr 0.05, no
subsampling, seed 20260921) fitted on y = a_adapted - a0; exact-rank
split-conformal radius at alpha = 0.10; scored cells evaluated against B.
fit_eval and load are imported from e1.

Panels:
  CIFAR-10-C : severities s1 and s5 only (checked before running), 1,080 cells
               per severity and candidate = 108 semantic groups x (5 seeds x 2
               repeats). With two levels, each is scored by a model fitted and
               calibrated on the other alone - pure extrapolation in severity.
  ImageNet-C : severities s1 / s3 / s5, 135 cells per candidate (27 conditions
               x 5 seeds, no repeats; semantic group = condition, 5 cells). A
               held-out level has 45 cells in 9 groups; the other 18 groups give
               10 fit groups (50 cells) and 4 calibration groups (20 cells), so
               the radius is the 19th of 20 calibration residuals. This is a
               very small design and is reported as such. s3 is interpolation,
               s1 and s5 are extrapolation.

Reported per panel, candidate and held-out severity: n, groups, interval
inclusion, FA_u, FF_u, wrong rate, conditional rates and commitment rate, each
with a 95% percentile interval from 2,000 bootstrap resamples of the semantic
groups inside the held-out severity (cells within a group are dependent);
MAE; mean radius; ADAPT / FREEZE counts; false ADAPT; false FREEZE; n_fit and
n_cal. Pooled per candidate: the same rates over all cells, with a bootstrap
interval that resamples groups within each severity (stratified), plus the
classification of missed cells used in e8. Bootstrap seed 20261229.

A matched non-held-out reference is NOT computed here; the nominal level
(90%) and the stored e1/e8 results are the comparison points.

Status: retrospective, descriptive analysis of opened, dependent records from
one source checkpoint per benchmark; the intervals describe stream and
condition variation only.
Run from the repository root:
    PYTHONDONTWRITEBYTECODE=1 python3.11 experiments/kbound/revision_r2_controls/c3_heldout_severity.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import sklearn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "revision_r1"))
from e1_coverage_factorial import ROOT, fit_eval, load  # noqa: E402
from e8_heldout_family_reliability import rates  # noqa: E402

from kga.calibration_value import digest, grouped_roles, semantic_group  # noqa: E402

OUT = HERE / "results"
NBOOT = 2000
BOOT_SEED = 20261229
CANDIDATES = ("tent", "eata", "sar")
IMAGENET = ROOT / "experiments/kbound/results/reconciled_panels_v1/source/imagenetc"


def load_imagenet(cand):
    """Same row schema as e1.load, for the ImageNet-C panel (as read in e2/e9)."""
    rows = []
    for f in sorted(IMAGENET.glob(f"per_condition_imagenetc_{cand}_seed*.json")):
        for r in json.loads(f.read_text())["records"]:
            rows.append(dict(
                id=digest([f"{r['benchmark']}/{r['method']}", r["seed"], r["condition"]]), seed=r["seed"], condition=r["condition"],
                sid=f"{cand}|seed={r['seed']}|condition={r['condition']}", group=semantic_group(r["condition"]),
                environment=r["condition"].split("|")[0], z=np.asarray(r["Z"], float), frozen_score=r["a0"],
                candidate_score=r["a_adapted"], B=r["B"], y=r["a_adapted"] - r["a0"]))
    return rows


def ci(point, boot):
    return {k: dict(value=float(v), ci95=[float(x) for x in np.nanpercentile([b[k] for b in boot], [2.5, 97.5])]
                    if not np.isnan(v) else None) for k, v in point.items()}


def analyse(args):
    panel, cand = args
    rows = load(cand) if panel == "cifar10c" else load_imagenet(cand)
    for r in rows:
        r["severity"] = r["condition"].split("|")[1]
    n = len(rows)
    pos = {r["id"]: i for i, r in enumerate(rows)}
    assert len(pos) == n
    pred, rad = np.empty(n), np.empty(n)
    sizes = {}
    levels = sorted({r["severity"] for r in rows})
    for s in levels:
        score = [r for r in rows if r["severity"] == s]
        roles = grouped_roles([r for r in rows if r["severity"] != s], salt=f"severity:{s}:all:all")
        assert not {r["severity"] for r in roles["fit"] + roles["cal"]} & {s}
        p, eps, calmae, nf, nc = fit_eval(roles["fit"], roles["cal"], score, "B", "y")
        g = [pos[r["id"]] for r in score]
        pred[g], rad[g] = p, eps
        sizes[s] = dict(n_fit=nf, n_cal=nc, calibration_mae=calmae, radius=eps)
    B = np.array([r["B"] for r in rows])
    sev = np.array([r["severity"] for r in rows])
    grp = np.array([r["group"] for r in rows])
    rng = np.random.default_rng(BOOT_SEED)
    by, strata = {}, []
    for s in levels:
        idx = np.flatnonzero(sev == s)
        groups = [idx[grp[idx] == g] for g in sorted(set(grp[idx]))]
        strata.append(groups)
        boot = []
        for _ in range(NBOOT):
            j = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
            boot.append(rates(B[j], pred[j], rad[j]))
        a, f = pred[idx] - rad[idx] > 0, pred[idx] + rad[idx] < 0
        by[s] = dict(n=len(idx), n_groups=len(groups), **sizes[s], adapt=int(a.sum()), freeze=int(f.sum()),
                     abstain=int((~a & ~f).sum()), false_adapt=int((a & (B[idx] <= 0)).sum()),
                     false_freeze=int((f & (B[idx] >= 0)).sum()), mean_radius=float(rad[idx].mean()),
                     mae=float(np.abs(pred[idx] - B[idx]).mean()), mean_B=float(B[idx].mean()),
                     mean_prediction=float(pred[idx].mean()), **ci(rates(B[idx], pred[idx], rad[idx]), boot))
    boot = []
    for _ in range(NBOOT):
        j = np.concatenate([groups[k] for groups in strata for k in rng.integers(0, len(groups), len(groups))])
        boot.append(rates(B[j], pred[j], rad[j]))
    a, f, miss = pred - rad > 0, pred + rad < 0, np.abs(pred - B) > rad
    wrong = (a & (B <= 0)) | (f & (B >= 0))
    pooled = dict(n=n, adapt=int(a.sum()), freeze=int(f.sum()), abstain=int((~a & ~f).sum()),
                  false_adapt=int((a & (B <= 0)).sum()), false_freeze=int((f & (B >= 0)).sum()),
                  mean_radius=float(rad.mean()), mae=float(np.abs(pred - B).mean()), **ci(rates(B, pred, rad), boot),
                  missed=dict(cells=int(miss.sum()), wrong_direction=int((miss & wrong).sum()),
                              committed_right_direction=int((miss & (a | f) & ~wrong).sum()), abstained=int((miss & ~a & ~f).sum())),
                  covered=dict(cells=int((~miss).sum()), wrong_direction=int((~miss & wrong).sum())))
    return panel, cand, dict(severities=levels, by_severity=by, pooled=pooled)


def main():
    jobs = [(p, c) for p in ("cifar10c", "imagenetc") for c in CANDIDATES]
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(analyse, jobs))
    out = {p: {c: r for pp, c, r in res if pp == p} for p in ("cifar10c", "imagenetc")}
    OUT.mkdir(exist_ok=True)
    (OUT / "c3_heldout_severity.json").write_text(json.dumps(dict(
        status="RETROSPECTIVE_DESCRIPTIVE", control="heldout_severity", bootstrap=NBOOT, bootstrap_seed=BOOT_SEED, alpha=0.10,
        gbrt="B", versions=dict(numpy=np.__version__, sklearn=sklearn.__version__), panels=out), indent=1) + "\n")
    g = lambda v, k: (f"{100 * v[k]['value']:.1f} [{100 * v[k]['ci95'][0]:.1f},{100 * v[k]['ci95'][1]:.1f}]" if v[k]["ci95"] else "--")  # noqa: E731
    for p, cs in out.items():
        for c, r in cs.items():
            print(f"{p}/{c}")
            for s, v in list(r["by_severity"].items()) + [("pooled", r["pooled"])]:
                extra = f" fit/cal {v['n_fit']}/{v['n_cal']}" if "n_fit" in v else f" missed {r['pooled']['missed']}"
                print(f"  {s:6} n={v['n']:4} incl {g(v, 'inclusion')} MAE {v['mae']:.4f} rad {v['mean_radius']:.4f} "
                      f"A/F/Ab {v['adapt']}/{v['freeze']}/{v['abstain']} fA/fF {v['false_adapt']}/{v['false_freeze']} "
                      f"wrong {g(v, 'wrong')}{extra}")


if __name__ == "__main__":
    main()
