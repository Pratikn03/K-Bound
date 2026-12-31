#!/usr/bin/env python3
"""S13 - does covering the missing severity through other corruption types repair the gate?

STATUS. Retrospective and descriptive. Added in revision. This docstring was written before the script was first run and
before any result of arms B or B2 was known. The results of the held-out-severity study (revision_r2_controls/
c3_heldout_severity.py, supplement Section S23.5) were known: with one severity absent from fitting and calibration,
interval inclusion was far below 90%, and SAR adapted on all 1,080 severity-1 cells, 224 of them wrongly. The paper
advises calibrating on the conditions the gate will face. That repair had not been tested. The outcome is reported
whatever it is.

GRID. CIFAR-10-C, six corruption types, severities 1 and 5, five stream seeds pooled: 2,160 cells per candidate (Tent,
EATA, SAR), 1,080 per severity, 180 per type and severity. A semantic group is a condition without its replicate tag: 10
cells (5 seeds x 2 replicates), 18 groups per type and severity. Type and severity are part of the group name.

SPLITS. For each candidate and each scored severity s in {1, 5}, s' is the other severity. For each of the 20 ways to
choose three of the six types as cover types C, the other three are the scored types T. Every arm scores the same 540
cells (54 groups): severity s, types in T.

ARMS. Functions and settings are those of c3 and are imported, not rewritten: e1.load; kga.calibration_value.grouped_roles
(whole semantic groups, ordered by a hash of salt and group name; first quarter calibration, second quarter tuning, which
stays unused, remaining half fitting); e1.fit_eval (GBRT configuration B, target a_adapted - a0, exact-rank split-conformal
radius at alpha = 0.10). The salt is c3's "severity:<s>:all:all" in every arm and split. Rows keep the order of e1.load.
  A   severity not covered. Development set: all 1,080 cells of severity s' (108 groups: 54 fitting, 27 tuning, 27
      calibration). The model and radius do not depend on the split: they are c3's own, scored on T only.
  B   severity covered through other types. Development set: the set of A plus the 540 cells of severity s of the types in
      C (162 groups: 82 fitting, 40 tuning, 40 calibration). grouped_roles is applied once to this enlarged set, with no
      stratification by severity, so how many calibration groups have severity s varies by split and is reported.
  B2  the one predeclared sensitivity arm. Same roles and the same fitted predictor as B. The radius is taken only from
      those calibration cells of B that have severity s. The calibration cells of severity s' are not used. So no cell is
      in both fitting and calibration in any arm, and B2 differs from B only in the radius.
  No scored group is in any development set. The scored TYPES are in every development set, at severity s'.

MEASURES per arm, split, candidate and scored severity (540 cells). B is the measured benefit, p the prediction, r the
radius.
  inclusion     share of cells with |p - B| <= r
  radius        r (one value per arm and split)
  ADAPT         p - r > 0;   FREEZE  p + r < 0;   ABSTAIN  otherwise
  false ADAPT   ADAPT with B <= 0;   false FREEZE  FREEZE with B >= 0   (both as in c3 and _common.py)
  regret        mean of max(B, 0) - B*[ADAPT], in percentage points (e1 definition)
  references    regret of always adapt, of always freeze and of the point rule (ADAPT iff p > 0). The point rule uses the
                arm's own predictor, so it is the same in B and B2. Its false ADAPT count is also given, and the number of
                cells with B <= 0, which is the false ADAPT count of always adapt.
  diagnostics   mean absolute error, mean signed error p - B, fitting and calibration cell counts, and those of severity s

SUMMARIES over the 20 splits, for each candidate and scored severity: mean, minimum and maximum of every measure and of
the paired differences B - A and B2 - A; the number of splits with inclusion at least 85% and the number below 80%. These
two bands are descriptive, fixed here before running, around the nominal 90%. Also: in how many splits a difference is
below, equal to or above zero; and mean, minimum and maximum inclusion and false ADAPT per scored type over the 10 splits
that score it (180 cells each).
The 20 splits share cells and are NOT independent tests. There is no p-value, no confidence interval and no claim of
significance. Ranges are ranges over splits.

REPRODUCTION CHECK, before anything new is computed. (1) c3.analyse is called for the three CIFAR-10-C candidates and every
stored field of c3_heldout_severity.json (bootstrap limits included) is compared. (2) The arm-A models of this script are
scored on all 1,080 cells of each severity and must give the stored counts, inclusion, radius and error.
SOFTWARE. The main block comes from the version that reproduces the stored c3 numbers. The c3 file records scikit-learn
1.9.0 and numpy 2.3.5, unlike the primary results of the paper (1.8.0 and 2.4.4). The results file is written only if all
counts are equal and all other fields agree to 1e-12. --out FILE writes elsewhere under any version, requires equal
counts, and records the largest difference; --attach-other FILE copies such a file into the field other_environment.
NOTE added after the first run (software check only; design, arms and measures unchanged). Under 1.8.0 the check above
stopped the run: a count of the c3 file differs for EATA. With --out, only the ADAPT, FREEZE, ABSTAIN, false ADAPT, false
FREEZE and size counts must now be equal, and every other count that differs is listed. The rule for the results file is
unchanged. The comparison also treats two undefined (NaN) rates as equal.

COMMAND (repository root):
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s13_severity_cover_test.py
Writes results/s13_severity_cover_test.json only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "revision_r2_controls"))
import c3_heldout_severity as c3  # noqa: E402  (guarded main; importing writes nothing)
from c3_heldout_severity import fit_eval, grouped_roles, load  # noqa: E402
from e1_coverage_factorial import ALPHA, SRC, exact_radius  # noqa: E402

OUT = HERE / "results/s13_severity_cover_test.json"
STORED = HERE.parent / "revision_r2_controls/results/c3_heldout_severity.json"
CANDIDATES = c3.CANDIDATES
LEVELS = ("s1", "s5")
HIGH, LOW = 0.85, 0.80
COUNTS = ("n", "n_groups", "n_fit", "n_cal", "adapt", "freeze", "abstain", "false_adapt", "false_freeze")


def compare(stored, new, path=""):
    """List of (path, stored, new) for all leaves; the two structures must have the same keys."""
    if isinstance(stored, dict):
        assert set(stored) == set(new), path
        return [x for k in stored for x in compare(stored[k], new[k], f"{path}/{k}")]
    if isinstance(stored, list):
        assert len(stored) == len(new), path
        return [x for i, (a, b) in enumerate(zip(stored, new)) for x in compare(a, b, f"{path}/{i}")]
    return [(path, stored, new)]


def measures(B, p, r):
    a, f = p - r > 0, p + r < 0
    reg = lambda act: float(100 * (np.maximum(B, 0) - B * act).mean())  # noqa: E731
    return dict(inclusion=float((np.abs(p - B) <= r).mean()), radius=float(r), adapt=int(a.sum()), freeze=int(f.sum()),
                abstain=int((~a & ~f).sum()), false_adapt=int((a & (B <= 0)).sum()), false_freeze=int((f & (B >= 0)).sum()),
                regret_pp=reg(a), regret_point_rule_pp=reg(p > 0), false_adapt_point_rule=int(((p > 0) & (B <= 0)).sum()),
                mae=float(np.abs(p - B).mean()), mean_signed_error=float((p - B).mean()))


def develop(rows, s, score):
    """c3's fit on a development set. Returns prediction, radius, fitting and calibration rows, calibration MAE."""
    roles = grouped_roles(rows, salt=f"severity:{s}:all:all")
    groups = [{r["group"] for r in x} for x in (roles["fit"], roles["tune"], roles["cal"], score)]
    assert sum(map(len, groups)) == len(set().union(*groups)), "a semantic group is in two roles"
    p, eps, mae, _, _ = fit_eval(roles["fit"], roles["cal"], score, "B", "y")
    return p, eps, roles["fit"], roles["cal"], mae


def rows_of(cand):
    rows = load(cand)
    for r in rows:
        r["severity"] = r["condition"].split("|")[1]
    assert len(rows) == 2160 and {r["severity"] for r in rows} == set(LEVELS)
    return rows


def arm_a(rows, s):
    score = [r for r in rows if r["severity"] == s]
    return score, *develop([r for r in rows if r["severity"] != s], s, score)


def check(cand):
    """Reproduction of the stored c3 block of one candidate; nothing new is computed here."""
    stored = json.loads(STORED.read_text())["panels"]["cifar10c"][cand]
    leaves = compare(stored, json.loads(json.dumps(c3.analyse(("cifar10c", cand))[2])))
    rows = rows_of(cand)
    for s in LEVELS:
        score, p, eps, fit, cal, mae = arm_a(rows, s)
        m = measures(np.array([r["B"] for r in score]), p, eps)
        old = stored["by_severity"][s]
        mine = dict(n=len(score), n_groups=len({r["group"] for r in score}), n_fit=len(fit), n_cal=len(cal), calibration_mae=mae,
                    radius=eps, mae=m["mae"], inclusion=m["inclusion"], **{k: m[k] for k in COUNTS[4:]})
        leaves += compare({k: old["inclusion"]["value"] if k == "inclusion" else old[k] for k in mine}, mine, f"/arm_A_all_types/{s}")
    undefined = [(k, a, b) for k, a, b in leaves if a != a or b != b]
    assert all(a != a and b != b for _, a, b in undefined), "a rate is undefined in one version only"
    leaves = [x for x in leaves if x not in undefined]
    other = [dict(field=k, stored=a, here=b) for k, a, b in leaves if not isinstance(a, float) and a != b]
    diffs = [(abs(a - b), k) for k, a, b in leaves if isinstance(a, float)]
    return cand, dict(fields_compared=len(leaves), undefined_in_both=len(undefined), all_counts_equal=not other,
                      action_and_error_counts_equal=not any(x["field"].split("/")[-1] in COUNTS for x in other), counts_that_differ=other,
                      largest_float_difference=max(diffs)[0], where=max(diffs)[1] if max(diffs)[0] else None,
                      identical=all(a == b for _, a, b in leaves))


def cell(args):
    cand, s = args
    rows = rows_of(cand)
    types = sorted({r["environment"] for r in rows})
    assert len(types) == 6
    score_all, pa, ra, fa, ca, _ = arm_a(rows, s)
    env, y = np.array([r["environment"] for r in score_all]), np.array([r["B"] for r in score_all])
    splits = []
    for cover in combinations(types, 3):
        k = ~np.isin(env, cover)
        score, B = [r for r, u in zip(score_all, k) if u], y[k]
        assert len(score) == 540
        dev = [r for r in rows if r["severity"] != s or r["environment"] in cover]
        assert len(dev) == 1620
        pb, rb, fb, cb, _ = develop(dev, s, score)
        own = [r for r in cb if r["severity"] == s]
        # The refit is deterministic; the assertion shows that B2 uses the predictor of B.
        pall, _, _, _, _ = fit_eval(fb, cb, score + own, "B", "y")
        assert np.array_equal(pall[:len(score)], pb)
        r2 = exact_radius(np.abs(pall[len(score):] - np.array([r["y"] for r in own])), ALPHA)
        arms, by_type = {}, {}
        for arm, p, r, f, c in (("A", pa[k], ra, fa, ca), ("B", pb, rb, fb, cb), ("B2", pb, r2, fb, own)):
            arms[arm] = dict(measures(B, p, r), n_fit=len(f), n_cal=len(c), n_fit_scored_severity=sum(x["severity"] == s for x in f),
                             n_cal_scored_severity=sum(x["severity"] == s for x in c))
            by_type[arm] = {t: {q: v for q, v in measures(B[env[k] == t], p[env[k] == t], r).items()
                                if q in ("inclusion", "false_adapt")} for t in types if t not in cover}
        splits.append(dict(cover=list(cover), scored=[t for t in types if t not in cover], n=len(B), n_groups=len({r["group"] for r in score}),
                           cells_B_nonpositive=int((B <= 0).sum()), mean_B=float(B.mean()),
                           regret_always_adapt_pp=float(100 * (np.maximum(B, 0) - B).mean()),
                           regret_always_freeze_pp=float(100 * np.maximum(B, 0).mean()), arms=arms, by_scored_type=by_type))
    assert len(splits) == 20
    mmm = lambda v: dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)))  # noqa: E731
    refs = ("cells_B_nonpositive", "mean_B", "regret_always_adapt_pp", "regret_always_freeze_pp")
    summary = dict(references={q: mmm([x[q] for x in splits]) for q in refs}, arms={}, differences={}, by_scored_type={})
    for arm in ("A", "B", "B2"):
        inc = np.array([x["arms"][arm]["inclusion"] for x in splits])
        summary["arms"][arm] = dict({q: mmm([x["arms"][arm][q] for x in splits]) for q in splits[0]["arms"][arm]},
                                    splits_inclusion_at_least_85=int((inc >= HIGH).sum()), splits_inclusion_below_80=int((inc < LOW).sum()),
                                    splits_with_false_adapt=sum(x["arms"][arm]["false_adapt"] > 0 for x in splits))
        summary["by_scored_type"][arm] = {t: {q: mmm([x["by_scored_type"][arm][t][q] for x in splits if t in x["scored"]])
                                              for q in ("inclusion", "false_adapt")} for t in types}
    for arm in ("B", "B2"):
        d = {q: np.array([x["arms"][arm][q] - x["arms"]["A"][q] for x in splits]) for q in splits[0]["arms"]["A"]}
        summary["differences"][f"{arm}_minus_A"] = {q: dict(mmm(v), splits_below_zero=int((v < 0).sum()), splits_zero=int((v == 0).sum()),
                                                            splits_above_zero=int((v > 0).sum())) for q, v in d.items()}
    return cand, s, dict(summary=summary, splits=splits)


def show(panels):
    g = lambda d, f="{:.1f}", k=1: f"{f.format(k * d['mean'])} [{f.format(k * d['min'])}, {f.format(k * d['max'])}]"  # noqa: E731
    for name, v in panels.items():
        z = v["summary"]
        print(f"\n{name}: B<=0 {g(z['references']['cells_B_nonpositive'])}  always adapt {g(z['references']['regret_always_adapt_pp'], '{:.3f}')}"
              f"  always freeze {g(z['references']['regret_always_freeze_pp'], '{:.3f}')}")
        for arm, a in list(z["arms"].items()) + list(z["differences"].items()):
            extra = (f" >=85 {a['splits_inclusion_at_least_85']} <80 {a['splits_inclusion_below_80']} withFA {a['splits_with_false_adapt']}"
                     if arm in z["arms"] else "  -/0/+ " + " ".join(f"{q}:{a[q]['splits_below_zero']}/{a[q]['splits_zero']}/{a[q]['splits_above_zero']}"
                                                                  for q in ("inclusion", "false_adapt", "regret_pp")))
            print(f"  {arm:10} incl {g(a['inclusion'], k=100)} rad {g(a['radius'], '{:.4f}')} A {g(a['adapt'])} F {g(a['freeze'])} Ab {g(a['abstain'])} "
                  f"fA {g(a['false_adapt'])} fF {g(a['false_freeze'])} reg {g(a['regret_pp'], '{:.3f}')} point {g(a['regret_point_rule_pp'], '{:.3f}')} "
                  f"(fA {g(a['false_adapt_point_rule'])}) mae {g(a['mae'], '{:.4f}')} bias {g(a['mean_signed_error'], '{:+.4f}')} "
                  f"cal_s {g(a['n_cal_scored_severity'])}{extra}")
        for arm, ts in z["by_scored_type"].items():
            print(f"    {arm:3}", "; ".join(f"{t} {g(q['inclusion'], '{:.0f}', 100)} fA {g(q['false_adapt'], '{:.0f}')}" for t, q in ts.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", metavar="FILE")
    ap.add_argument("--attach-other", metavar="FILE")
    args = ap.parse_args()
    t0 = time.time()
    with ProcessPoolExecutor(3) as pool:
        repro = dict(pool.map(check, CANDIDATES))
        print(json.dumps(repro, indent=1))
        assert all(r["action_and_error_counts_equal"] for r in repro.values()), "stored c3 action or error counts are not reproduced"
        if not args.out:
            assert all(r["all_counts_equal"] for r in repro.values()), "stored c3 counts are not reproduced"
            assert all(r["largest_float_difference"] <= 1e-12 for r in repro.values()), "not the version of the stored c3 numbers; use --out FILE"
        res = {f"{c}/{s}": v for c, s, v in pool.map(cell, [(c, s) for c in CANDIDATES for s in LEVELS])}
    show(res)
    files = [STORED, HERE.parent / "revision_r2_controls/c3_heldout_severity.py", *(SRC / f"per_condition_cifar10c_{c}_seed{i}.json" for c in CANDIDATES for i in range(5))]
    root = HERE.parents[2]
    out = dict(analysis="s13_severity_cover_test", status="RETROSPECTIVE_DESCRIPTIVE; design fixed before the first run; the 20 splits share cells and are not independent tests",
               arms=dict(A="development: other severity, all six types", B="A plus scored severity of the three cover types",
                         B2="predictor of B, radius from B's calibration cells of the scored severity only"),
               units="regret in percentage points; inclusion as a share; benefit, radius and errors as accuracy differences",
               alpha=ALPHA, gbrt="B", bands=dict(high=HIGH, low=LOW), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__,
                            system=platform.system(), machine=platform.machine(), seconds=round(time.time() - t0, 1)),
               reproduction_of_c3=repro, panels=res,
               other_environment=json.loads(Path(args.attach_other).read_text()) if args.attach_other else None,
               input_sha256={str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    Path(args.out or OUT).write_text(json.dumps(out, indent=1) + "\n")
    print("seconds", out["runtime"]["seconds"])


if __name__ == "__main__":
    main()
