#!/usr/bin/env python3
"""T1 - calibration transfer across every factor of the grid.

DESIGN (written before the first execution).

Pipeline: the published held-out configuration of revision_r1/e8 and
revision_r2_controls/c3. Five stream seeds pooled; the cells available for
development are split by semantic group into fit / tune / cal = 50 / 25 / 25
with kga.calibration_value.grouped_roles (tune unused); GBRT config B; exact-rank
split-conformal radius at alpha = 0.10; target y = a_adapted - a0; scored
against B. `load`, `load_imagenet`, `fit_eval`, `rates` are imported.

One LEVEL of one factor is held out at a time: absent from fitting AND calibration, and scored.
  CIFAR-10-C (2,160 cells per candidate): corruption (6 levels), severity (2),
    batch regime (3), class balance (3), adaptation strength (2), replicate (2),
    stream seed (5).
  ImageNet-C (135 cells per candidate, VERY SMALL): corruption (3), severity (3),
    class balance (3), stream seed (5). Batch regime and strength have one level
    and there is no replicate, so those factors cannot be assessed.

Semantic groups. A group is a condition without its replicate tag; it contains
all seeds (and, on CIFAR-10-C, both replicates) of that condition. For the five
condition factors the level is part of the group, so holding out a level removes
whole groups and no scored group can occur in fitting or calibration.
For stream seed and replicate the same 216 (27) groups occur in EVERY level.
Holding out only the level would leave the same condition, under other streams,
in fitting and calibration, and B varies little between streams of a condition,
so near-duplicates of every scored cell would be used. Two rows are reported:
  strict (the PRIMARY row for these factors): the level is held out AND the groups
    are cut into F folds (F = 6 on CIFAR-10-C with e1's shared/group fold rule,
    F = 3 on ImageNet-C); cells of level s in fold f are scored by a model fitted
    and calibrated on other levels and other folds only. No scored group leaks.
    It asks: new stream AND new (random) condition.
  level_only (secondary, "seed_level_only", "replicate_level_only"): only the
    level is held out; scored conditions are present under other streams. It asks:
    new stream of an already calibrated condition. It is expected to be easy and
    must not be read as group-disjoint evidence.

In-distribution reference: nothing is held out except random semantic groups. The
groups are cut at random into k folds, each scored once by the same pipeline.
k = 6 is exactly e1's shared/group/B cell. Because the development-set size
depends on the number of levels, k = 2 and k = 3 are also run, giving references
of the same size as the 2-level and 3-level factors (ImageNet-C: k = 3, which matches all its condition factors).
Split salt 0 is the reference row with intervals; salts 1-9 give a [min, max] range
of pooled inclusion and wrong decisions.
Strict replicate / seed rows are compared with the k = 6 (k = 3) reference; their
number of development groups is equal but cells per group are fewer.

Salts: "environment:<level>:all:all" for corruption (as e8), "severity:<level>:all:all"
(as c3), "<factor>:<level>:all:all" otherwise, with ":fold<f>" inserted for strict rows.

Reported per dataset, factor, candidate and level: scored cells, groups, fit and
calibration sizes, inclusion with a 95% percentile interval from 2,000
bootstrap resamples of the scored semantic groups, MAE, mean radius,
ADAPT / FREEZE / ABSTAIN, false ADAPT (B <= 0), false FREEZE (B >= 0), mean B and
mean prediction. Pooled over levels: the same. Pooled bootstrap: groups are
resampled within each level (stratified) when they are nested in levels; for seed
and replicate rows a group spans the levels and is resampled as a whole.
Bootstrap seeds: 20261228 for corruption (e8's), 20261229 otherwise (c3's).
The bootstrap holds each fitted model and radius fixed, so it describes the
scored conditions, not refitting or recalibration.

Reading rule, fixed in advance: pooled (or level) inclusion is "below nominal" if the
whole 95% interval lies below 90%, otherwise "compatible with nominal". This is a
description, not a test; no multiplicity correction is made.

Reproduction check, run BEFORE the new factors: (a) corruption predictions must equal
e8.replay run here, exactly; (b) corruption counts against the stored e8 JSON
(another platform, so a few cells of drift are allowed: at most 5 per count per level,
and 0.03 in inclusion); (c) severity results against the stored c3 JSON for both
datasets (same platform, tolerance 1e-9 including intervals); (d) the k = 6 salt-0
reference against e1 shared/group/B (tolerance as b, for the pooled counts 10).
If (a) or (c) fails or (b)/(d) exceed tolerance the script stops.

AMENDMENT 1 (after the first run stopped at the check, before any new factor had been
run): (b) exceeded its tolerance on two SAR levels (gaussian_noise inclusion 20.8%
against 26.7% stored; pixelate 225 against 233 ADAPT) while (a), (c) and (d) passed.
Splits and radii are identical; t1_check_tiebreak.py shows the levels are sensitive to
ties between equally good tree splits. The tolerance is NOT widened: the exceedances
are stored and (b) is reported as not met. Only the stop rule changed: the script now
stops on (a), (c) or (d) alone. Nothing else in the design changed.

All cells come from one source checkpoint per benchmark, are dependent and were
opened before; results are retrospective and descriptive. One factor is held out
at a time; nothing here speaks to joint shifts.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r3_transfer_map/t1_transfer_map.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from r3_common import CANDIDATES, R1, R2, fit_eval, load, load_imagenet, stored, write
from e8_heldout_family_reliability import rates, replay

from kga.calibration_value import digest, grouped_roles

NBOOT = 2000
FIELDS = {"cifar10c": dict(corruption=0, severity=1, batch_regime=2, class_balance=3, strength=4, replicate=5),
          "imagenetc": dict(corruption=0, severity=1, batch_regime=2, strength=3, class_balance=4)}
SALT_NAME = {"corruption": "environment"}
NFOLD = {"cifar10c": 6, "imagenetc": 3}
KREF = {"cifar10c": (2, 3, 6), "imagenetc": (3,)}
CROSSED = ("seed", "replicate")


def rows_of(panel, cand):
    rows = load(cand) if panel == "cifar10c" else load_imagenet(cand)
    for r in rows:
        parts = r["condition"].split("|")
        r["level"] = {k: parts[i] for k, i in FIELDS[panel].items()} | {"seed": f"seed{r['seed']}"}
    assert len({r["id"] for r in rows}) == len(rows)
    return rows


def group_folds(rows, k, salt):
    """e1's shared/group fold rule."""
    gs = sorted({r["group"] for r in rows}, key=lambda g: digest(["score_groups", salt, g]))
    return {g: i % k for i, g in enumerate(gs)}


def units(rows, panel, factor, salt=0):
    """Yield (label, scored indices, development indices, role salt)."""
    n = range(len(rows))
    if factor.startswith("random_groups_k"):
        k = int(factor[-1])
        where = group_folds(rows, k, salt)
        for f in range(k):
            name = f"group:{f}" if k == 6 else f"group_k{k}:{f}"
            sc = [i for i in n if where[rows[i]["group"]] == f]
            dev = [i for i in n if where[rows[i]["group"]] != f]
            yield f"fold{f}", sc, dev, f"{name}:{salt}" if salt else name
        return
    base = factor.removesuffix("_level_only")
    lab = [r["level"][base] for r in rows]
    strict = factor in CROSSED
    where = group_folds(rows, NFOLD[panel], 0) if strict else None
    for lev in sorted(set(lab)):
        if not strict:
            yield lev, [i for i in n if lab[i] == lev], [i for i in n if lab[i] != lev], f"{SALT_NAME.get(base, base)}:{lev}:all:all"
        else:
            for f in range(NFOLD[panel]):
                fold = [where[r["group"]] for r in rows]
                yield (lev, [i for i in n if lab[i] == lev and fold[i] == f],
                       [i for i in n if lab[i] != lev and fold[i] != f], f"{base}:{lev}:fold{f}:all:all")


def predict(rows, panel, factor, salt=0):
    n = len(rows)
    pred, rad, seen = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)
    level = np.empty(n, dtype=object)
    sizes = {}
    for lev, sc, dev, name in units(rows, panel, factor, salt):
        score = [rows[i] for i in sc]
        roles = grouped_roles([rows[i] for i in dev], salt=name)
        used = {r["group"] for r in roles["fit"] + roles["cal"]}
        if not factor.endswith("_level_only"):
            assert not used & {r["group"] for r in score}, "group leak"
        if not factor.startswith("random"):
            base = factor.removesuffix("_level_only")
            assert lev not in {r["level"][base] for r in roles["fit"] + roles["cal"]}, "level leak"
        pred[sc], rad[sc], _, nf, nc = fit_eval(roles["fit"], roles["cal"], score, "B", "y")
        level[sc] = lev
        seen[sc] += 1
        z = sizes.setdefault(lev, dict(n_fit=[], n_cal=[], n_cal_groups=[]))
        z["n_fit"].append(nf); z["n_cal"].append(nc); z["n_cal_groups"].append(len({r["group"] for r in roles["cal"]}))
    assert (seen == 1).all() and np.isfinite(pred).all() and np.isfinite(rad).all()
    return pred, rad, level, {k: {a: [min(b), max(b)] for a, b in v.items()} for k, v in sizes.items()}


def counts(B, pred, rad):
    a, f, miss = pred - rad > 0, pred + rad < 0, np.abs(pred - B) > rad
    fa, ff = a & (B <= 0), f & (B >= 0)
    wrong = fa | ff
    return dict(n=len(B), adapt=int(a.sum()), freeze=int(f.sum()), abstain=int((~a & ~f).sum()), false_adapt=int(fa.sum()),
                false_freeze=int(ff.sum()), wrong_decisions=int(wrong.sum()), committed=int((a | f).sum()),
                missed=int(miss.sum()), missed_wrong=int((miss & wrong).sum()), mae=float(np.abs(pred - B).mean()),
                mean_radius=float(rad.mean()), mean_B=float(B.mean()), mean_prediction=float(pred.mean()))


def with_ci(B, pred, rad, strata, rng):
    """`strata`: list of lists of index arrays (groups), resampled within each stratum."""
    boot = []
    for _ in range(NBOOT):
        j = np.concatenate([g[k] for g in strata for k in rng.integers(0, len(g), len(g))])
        boot.append(rates(B[j], pred[j], rad[j]))
    idx = np.concatenate([x for g in strata for x in g])
    out = {}
    for k, v in rates(B[idx], pred[idx], rad[idx]).items():
        out[k] = dict(value=float(v), ci95=None if np.isnan(v) else [float(x) for x in np.nanpercentile([b[k] for b in boot], [2.5, 97.5])])
    out["inclusion"]["reading"] = "below nominal" if out["inclusion"]["ci95"][1] < 0.90 else "compatible with nominal"
    return out


def analyse(args):
    panel, factor, cand = args
    rows = rows_of(panel, cand)
    B = np.array([r["B"] for r in rows])
    grp = np.array([r["group"] for r in rows])
    pred, rad, level, sizes = predict(rows, panel, factor)
    if (panel, factor) == ("cifar10c", "corruption"):  # reproduction check (a)
        _, p8, r8 = replay(cand)
        assert np.array_equal(pred, p8) and np.array_equal(rad, r8), "drift from e8.replay"
    rng = np.random.default_rng(20261228 if factor == "corruption" else 20261229)
    by, strata = {}, []
    for lev in sorted(set(level)):
        idx = np.flatnonzero(level == lev)
        groups = [idx[grp[idx] == g] for g in sorted(set(grp[idx]))]
        strata.append(groups)
        by[lev] = dict(n_groups=len(groups), **sizes[lev], **counts(B[idx], pred[idx], rad[idx]), **with_ci(B, pred, rad, [groups], rng))
    crossed = factor.removesuffix("_level_only") in CROSSED
    if crossed:
        strata = [[np.flatnonzero(grp == g) for g in sorted(set(grp))]]
    pooled = dict(n_groups=len(set(grp)), **counts(B, pred, rad), **with_ci(B, pred, rad, strata, rng))
    out = dict(by_level=by, pooled=pooled)
    if factor.startswith("random"):
        reps = [pooled]
        for salt in range(1, 10):
            p, r, *_ = predict(rows, panel, factor, salt)
            reps.append(counts(B, p, r) | dict(inclusion=dict(value=float((np.abs(p - B) <= r).mean()))))
        out["ten_salts"] = dict(inclusion=[x["inclusion"]["value"] for x in reps], wrong_decisions=[x["wrong_decisions"] for x in reps],
                                committed=[x["committed"] for x in reps])
    return panel, factor, cand, out


def close(a, b, tol):
    return abs(a - b) <= tol


def reproduction(res):
    e8, c3 = stored(R1, "e8_heldout_family_reliability.json")["candidates"], stored(R2, "c3_heldout_severity.json")["panels"]
    e1 = {r["candidate"]: r for r in stored(R1, "e1_coverage_factorial.json")["rows"]
          if (r["pipeline"], r["holdout"], r["gbrt"], r["split_salt"]) == ("shared", "group", "B", 0)}
    rep, ok = dict(e8_replay_exact=True, e8_stored={}, c3_stored={}, e1_reference={}, check_b_exceedances=[]), True
    for c in CANDIDATES:
        mine, ref = res["cifar10c", "corruption", c], e8[c]
        dif = {}
        for lev, v in mine["by_level"].items():
            w = ref["by_family"][lev]
            dif[lev] = {k: v[k] - w[k] for k in ("adapt", "freeze", "false_adapt", "false_freeze")}
            dif[lev]["inclusion"] = v["inclusion"]["value"] - w["inclusion"]["value"]
            if not (all(close(dif[lev][k], 0, 5) for k in ("adapt", "freeze", "false_adapt", "false_freeze")) and close(dif[lev]["inclusion"], 0, .03)):
                rep["check_b_exceedances"].append(dict(candidate=c, level=lev, **dif[lev]))
        rep["e8_stored"][c] = dict(pooled_inclusion=[mine["pooled"]["inclusion"]["value"], ref["pooled"]["inclusion"]],
                                   actions=[[mine["pooled"][k] for k in ("adapt", "freeze", "abstain")], [ref[k] for k in ("adapt", "freeze", "abstain")]],
                                   difference_by_level=dif)
        for p in ("cifar10c", "imagenetc"):
            worst = 0.0
            m, r = res[p, "severity", c], c3[p][c]
            for v, w in [(m["by_level"][s], r["by_severity"][s]) for s in r["severities"]] + [(m["pooled"], r["pooled"])]:
                worst = max([worst] + [abs(v[k] - w[k]) for k in ("adapt", "freeze", "abstain", "false_adapt", "false_freeze", "mae", "mean_radius")]
                            + [abs(x - y) for x, y in zip([v["inclusion"]["value"]] + v["inclusion"]["ci95"], [w["inclusion"]["value"]] + w["inclusion"]["ci95"], strict=True)])
            rep["c3_stored"][f"{p}/{c}"] = dict(max_abs_difference=worst)
            ok &= worst <= 1e-9
        v, w = res["cifar10c", "random_groups_k6", c]["pooled"], e1[c]
        rep["e1_reference"][c] = dict(inclusion=[v["inclusion"]["value"], w["inclusion"]], actions=[[v[k] for k in ("adapt", "freeze", "abstain")], [w[k] for k in ("adapt", "freeze", "abstain")]])
        ok &= close(v["inclusion"]["value"], w["inclusion"], .03) and all(close(v[k], w[k], 10) for k in ("adapt", "freeze"))
    rep["check_b_within_tolerance"] = not rep["check_b_exceedances"]
    rep["checks_a_c_d_passed"] = bool(ok)
    return rep


def main():
    first = [(p, f, c) for p, f in (("cifar10c", "corruption"), ("cifar10c", "severity"), ("imagenetc", "severity"), ("cifar10c", "random_groups_k6")) for c in CANDIDATES]
    order = {p: list(dict.fromkeys([k for k in FIELDS[p] if k != "replicate"] + (["replicate"] if "replicate" in FIELDS[p] else []) + ["seed"]))
             for p in FIELDS}
    skipped = {}
    for p in order:
        rows = rows_of(p, "tent")
        nlev = {f: len({r["level"][f] for r in rows}) for f in order[p]}
        skipped[p] = [f for f in order[p] if nlev[f] < 2]
        order[p] = [f for f in order[p] if nlev[f] >= 2]
        order[p] += [f"{f}_level_only" for f in CROSSED if f in order[p]] + [f"random_groups_k{k}" for k in KREF[p]]
    res = {}
    with ProcessPoolExecutor(4) as ex:
        res.update({(p, f, c): o for p, f, c, o in ex.map(analyse, first)})
        rep = reproduction(res)
        import json
        print("REPRODUCTION", json.dumps(rep, default=float))
        if not rep["checks_a_c_d_passed"]:
            raise SystemExit("reproduction check failed; new factors not run")
        rest = [(p, f, c) for p in order for f in order[p] for c in CANDIDATES if (p, f, c) not in res]
        res.update({(p, f, c): o for p, f, c, o in ex.map(analyse, rest)})
    write("t1_transfer_map.json", dict(analysis="T1", alpha=0.10, gbrt="B", bootstrap=NBOOT, reproduction=rep, factors_with_one_level=skipped,
                                       panels={p: {f: {c: res[p, f, c] for c in CANDIDATES} for f in order[p]} for p in order}))
    for p in order:
        print(f"\n=== {p}; one-level factors not assessable: {skipped[p]}")
        for f in order[p]:
            for c in CANDIDATES:
                o = res[p, f, c]
                for lev, v in [("POOLED", o["pooled"])] + list(o["by_level"].items() if not f.startswith("random") else []):
                    i = v["inclusion"]
                    print(f"{f:21} {c:4} {lev:16} n={v['n']:4} fit/cal={v.get('n_fit', '')}/{v.get('n_cal', '')} incl={100 * i['value']:5.1f} "
                          f"[{100 * i['ci95'][0]:.1f},{100 * i['ci95'][1]:.1f}] MAE={v['mae']:.4f} rad={v['mean_radius']:.4f} "
                          f"A/F/Ab={v['adapt']}/{v['freeze']}/{v['abstain']} fA/fF={v['false_adapt']}/{v['false_freeze']} "
                          f"B={v['mean_B']:.3f} p={v['mean_prediction']:.3f}{'  LOW' if i['reading'] == 'below nominal' else ''}")
                if "ten_salts" in o:
                    t = o["ten_salts"]
                    print(f"{'':27}ten salts: inclusion {100 * min(t['inclusion']):.1f}-{100 * max(t['inclusion']):.1f}, wrong {min(t['wrong_decisions'])}-{max(t['wrong_decisions'])}")


if __name__ == "__main__":
    main()
