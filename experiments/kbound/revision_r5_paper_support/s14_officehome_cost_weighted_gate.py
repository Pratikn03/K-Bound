#!/usr/bin/env python3
"""S14 - the cost-weighted gate of s11, scored on the Office-Home records of s6.

STATUS. Retrospective. Added in revision. This docstring was written before the script was first run and before any
weighted loss of the gate on these records had been computed. It is not a blind test: the Office-Home panel was chosen
after saved records had been examined, and the regrets of the other rules on these records (s6) were already known,
including that the point rule and the per-candidate fixed policy had lower regret than KGA. Everything is conditional on
one source checkpoint, three target domains and one image pool per domain. No adjustment for multiplicity. The weights 5
and 20 are those of the paper's harm-weight study and were fixed before this run.

RULE UNDER TEST. B = measured benefit, p = prediction, e = KGA's split-conformal radius (alpha = 0.10), w = harm weight.
    gate:  ADAPT iff p > e * (w - 1)/(w + 1), otherwise keep the frozen model.
At w = 1 this IS the point rule (asserted), so w = 1 is no evidence for the gate against that rule. For every w its ADAPT
set contains KGA's and lies inside the point rule's (asserted). The proposition concerns a declared worst-case budget; e
is a 90% quantile of past residuals, so no optimality carries over.
Full form: threshold max{e (w-1)/(w+1), e - 1/(2w)}, with e in accuracy units. Decisions are compared with the short form
at every regressor seed. The full form can differ only where e > (w+1)/(4w).

RECORDS, FITS, DESIGNS. Those of s6, through its own functions (blocks, fit, radius, static_rules): 14 candidates, 490
test cells; val_to_test and heldout_domain (scored domain absent from fitting, calibration and every choice). Predictor
fitted on validation cells of stream seed 0, radius from those of stream seed 1. Regressor seed 0 is the reported run;
seeds 0..99 give ranges, which are not confidence intervals.
Subsets: "all" (14 candidates) and "no_prior_correction" (12; drops labelshift and conservative), as in s6.

OTHER RULES
  kga            ADAPT iff p > e.                 point   ADAPT iff p > 0.
  always_adapt, always_freeze.
  fixed          s6's per-candidate policy: ADAPT iff the mean B of its choosing cells is > 0. Weight not used.
  fixed_w        per candidate, the action with the smaller weighted loss at w on the same choosing cells; tie: freeze.
                 At w = 1 it equals fixed (asserted).
  tuned_margin   ADAPT iff p > m; m is chosen for each fit from s11's grid (kga.calibration_value DEFAULTS) to minimise the
                 weighted loss at w on the same choosing cells; tie: the larger margin, as there.
  Choosing cells = all validation cells of the candidate, both stream seeds, without the scored domain in heldout_domain.
  The predictor was fitted on half of them (stream seed 0), so its residuals there are too small, unlike in s11, which
  tuned on cells outside the fit. Therefore one labelled sensitivity rule is added:
  tuned_margin_cal   the same, chosen on the stream seed 1 cells only, which are outside the fit.

MEASURES, w in {1, 5, 20}: weighted loss = mean of w*max(-B,0)*[ADAPT] + max(B,0)*[not ADAPT], in percentage points (pp);
ADAPT; non-beneficial ADAPT (B <= 0); harmful ADAPT (B < 0); missed gains (B > 0 without ADAPT).

GAPS. Loss of the other rule minus loss of the gate; positive favours the gate. Two 95% percentile cluster bootstraps
(s6.Boot: 10,000 replicates, the same draws): "cells18" = domain x composition x regime; "cand" = candidates (14 or 12).
Neither covers both sources of variation, a new checkpoint or a new domain. Also: range of the gap over regressor seeds
and the number of seeds at which each interval is wholly above or below zero. A difference is called established only if
both intervals of the reported run exclude zero on the same side.

CHECKS BEFORE ANYTHING NEW. Under the versions of s6's saved run (else the script stops), loss at w = 1 and all counts of
KGA, point, always adapt, always freeze and fixed must equal s6's saved file in both designs and both subsets, at seed 0
and in the ranges over seeds 0..99. Later, the gaps at w = 1 and their intervals must equal s6's "point vs ..." entries.
The outcome is reported whatever it is.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s14_officehome_cost_weighted_gate.py
Writes results/s14_officehome_cost_weighted_gate.json only.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
import s6_officehome_rules as s6  # noqa: E402  (guarded main; importing writes nothing)
from kga.calibration_value import DEFAULTS  # noqa: E402

WEIGHTS, GRID, TOL = (1, 5, 20), DEFAULTS["margin_grid"], 1e-9
SUBSETS = {k: s6.SUBSETS[k] for k in ("all", "no_prior_correction")}
UNITS = {"cells18": ("domain", "comp", "regime"), "cand": ("candidate",)}
S6_NAME = {"kga": "kga", "point": "point", "always_adapt": "adapt", "always_freeze": "freeze", "fixed": "fixed"}
OTHERS = ("point", "kga", "always_freeze", "always_adapt", "fixed", "fixed_w", "tuned_margin", "tuned_margin_cal")


def losses(B, a, w):
    return w * np.maximum(-B, 0) * a + np.maximum(B, 0) * ~a


def tune(p, B, w):
    return min(GRID, key=lambda m: (float(losses(B, p > m, w).mean()), -m))


def predict(seed):
    """Per design: prediction, radius, and the two tuned margins per weight, for each scored cell."""
    out = {}
    for design in s6.DESIGNS:
        p, e, m = [], [], {(k, w): [] for k in ("tuned_margin", "tuned_margin_cal") for w in WEIGHTS}
        for dev, t in s6.blocks(design):
            g = s6.fit([r for r in dev if r["seed"] == 0], seed)
            X, Y = s6.XY(dev)
            cal = np.array([r["seed"] == 1 for r in dev])
            q = g.predict(X)
            p += list(g.predict(s6.XY(t)[0]))
            e += [s6.radius(np.abs(q[cal] - Y[cal]))] * len(t)
            for w in WEIGHTS:
                m["tuned_margin", w] += [tune(q, Y, w)] * len(t)
                m["tuned_margin_cal", w] += [tune(q[cal], Y[cal], w)] * len(t)
        out[design] = (np.array(p), np.array(e), {k: np.array(v) for k, v in m.items()})
    return out


def counts(B, a):
    return dict(adapt=int(a.sum()), non_beneficial_adapt=int((a & (B <= 0)).sum()),
                harmful_adapt=int((a & (B < 0)).sum()), missed_gains=int((~a & (B > 0)).sum()))


def score(B, a, w):
    return dict(loss_pp=float(100 * losses(B, a, w).mean()), **counts(B, a))


def base_rules(P, stat):
    p, e, _ = P
    return dict(kga=p - e > 0, point=p > 0, always_adapt=stat["adapt"], always_freeze=stat["freeze"], fixed=stat["fixed"])


def rules(P, stat, fixed_w, w):
    p, e, m = P
    r = dict(gate=p > e * (w - 1) / (w + 1), **base_rules(P, stat), fixed_w=fixed_w[w],
             tuned_margin=p > m["tuned_margin", w], tuned_margin_cal=p > m["tuned_margin_cal", w])
    assert (r["gate"] >= r["kga"]).all() and (r["point"] >= r["gate"]).all()
    if w == 1:
        assert (r["gate"] == r["point"]).all() and (r["fixed_w"] == r["fixed"]).all()
    return r


def reproduce(saved, B, keep, preds, stat):
    """Equality with s6's saved file, at seed 0 and over seeds; returns the number of values compared."""
    names = dict(loss_pp="regret_pp", adapt="adapt", non_beneficial_adapt="non_beneficial_adapt",
                 harmful_adapt="strictly_harmful_adapt", missed_gains="missed_helpful")
    runs = [{k: score(B[keep], a[keep], 1) for k, a in base_rules(P, stat).items()} for P in preds]
    n = 0
    for k, old in S6_NAME.items():
        ref = saved["rules"][old]
        for a, b in names.items():
            assert abs(runs[0][k][a] - ref[b]) < TOL, (k, a, runs[0][k][a], ref[b])
            n += 1
            if "over_regressor_seeds" in ref:
                got = s6.spread([r[k][a] for r in runs])
                assert all(abs(got[z] - ref["over_regressor_seeds"][b][z]) < TOL for z in got), (k, a)
                n += 3
    p, e, _ = preds[0]  # KGA's FREEZE and ABSTAIN
    f = (p + e < 0)[keep]
    assert int(f.sum()) == saved["rules"]["kga"]["freeze"]
    assert int((~f & ~(p - e > 0)[keep]).sum()) == saved["rules"]["kga"]["abstain"]
    return n + 2


def gap(d, boots, dom):
    o = dict(gap_pp=float(100 * d.mean()), by_domain_pp={k: float(100 * d[dom == k].mean()) for k in np.unique(dom)})
    for u, b in boots.items():
        o[f"ci95_{u}"] = b(d)
        o[f"zero_{u}"] = s6.side(o[f"ci95_{u}"])
    z = [o[f"zero_{u}"] for u in boots]
    o["verdict"] = ("both exclude zero" if z[0] == z[1] != "includes zero" else "neither" if z[0] == z[1]
                    else "cells18 only" if z[1] == "includes zero" else "cand only" if z[0] == "includes zero" else "opposite sides")
    return o


def main():
    saved = json.loads((HERE / "results/s6_officehome_rules.json").read_text())
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__)
    if versions != saved["versions"]:
        sys.exit(f"installed {versions}; s6's main block used {saved['versions']}")
    with ProcessPoolExecutor(6) as ex:
        preds = list(ex.map(predict, range(s6.NSEED)))

    data, checked = {}, 0
    for design in s6.DESIGNS:  # all reproduction checks come first
        bl = list(s6.blocks(design))
        recs, B, stat, _ = s6.static_rules(bl)
        P = [q[design] for q in preds]
        cand = np.array([r["candidate"] for r in recs])
        for s, drop in SUBSETS.items():
            checked += reproduce(saved["designs"][design]["subsets"][s], B, ~np.isin(cand, drop), P, stat)
        data[design] = (bl, recs, B, stat, P, cand)
    print(f"s6 reproduced: {checked} values compared")

    designs = {}
    for design, (bl, recs, B, stat, P, cand) in data.items():
        dom = np.array([r["domain"] for r in recs])
        fixed_w = {w: [] for w in WEIGHTS}
        for dev, t in bl:
            Y = s6.XY(dev)[1]
            for w in WEIGHTS:
                # total loss of adapting below that of freezing; the tolerance only guards against rounding at a tie
                fixed_w[w] += [bool(np.maximum(Y, 0).mean() - w * np.maximum(-Y, 0).mean() > 1e-15)] * len(t)
        fixed_w = {w: np.array(v) for w, v in fixed_w.items()}
        full, out = {}, {}
        for w in WEIGHTS:
            diff = [int(((p > e * (w - 1) / (w + 1)) != (p > np.maximum(e * (w - 1) / (w + 1), e - 1 / (2 * w)))).sum()) for p, e, _ in P]
            full[str(w)] = dict(differing_decisions_seed0=diff[0], seeds_with_any_difference=sum(x > 0 for x in diff), max_over_seeds=max(diff),
                                radius_above_which_forms_differ=(w + 1) / (4 * w),
                                cells_with_such_radius_seed0=int((P[0][1] > (w + 1) / (4 * w)).sum()))
        for s, drop in SUBSETS.items():
            i = ~np.isin(cand, drop)
            boots = {u: s6.Boot([tuple(r[k] for k in ks) for r, z in zip(recs, i, strict=True) if z]) for u, ks in UNITS.items()}
            so = dict(n=int(i.sum()), candidates=len(set(cand[i])), dropped=list(drop), weights={})
            for w in WEIGHTS:
                R = [{k: a[i] for k, a in rules(q, stat, fixed_w, w).items()} for q in P]
                table = {}
                for k in R[0]:
                    sc = [score(B[i], r[k], w) for r in R]
                    table[k] = dict(sc[0], over_regressor_seeds={m: s6.spread([x[m] for x in sc]) for m in sc[0]})
                gaps = {}
                for k in OTHERS:
                    gs = [gap(losses(B[i], r[k], w) - losses(B[i], r["gate"], w), boots, dom[i]) for r in R]
                    g = gs[0]
                    g["over_regressor_seeds"] = dict(
                        gap_pp=s6.spread([x["gap_pp"] for x in gs]), seeds=len(gs), gap_positive=sum(x["gap_pp"] > TOL for x in gs),
                        gap_negative=sum(x["gap_pp"] < -TOL for x in gs),
                        **{f"{u}_{z}_zero": sum(x[f"zero_{u}"] == z for x in gs) for u in UNITS for z in ("above", "below")},
                        **{f"both_{z}_zero": sum(x["zero_cells18"] == z == x["zero_cand"] for x in gs) for z in ("above", "below")})
                    gaps[k] = g
                    if w == 1 and k in S6_NAME and k != "point":
                        ref = saved["designs"][design]["subsets"][s]["gaps"][f"point vs {S6_NAME[k]}"]
                        assert abs(ref["gap_pp"] - g["gap_pp"]) < TOL
                        assert all(np.allclose(ref[f"ci95_{u}"], g[f"ci95_{u}"], rtol=0, atol=TOL) for u in UNITS)
                so["weights"][str(w)] = dict(
                    factor=(w - 1) / (w + 1), rules=table, gaps=gaps,
                    gate_below={k: "yes" if g["gap_pp"] > TOL else "no" if g["gap_pp"] < -TOL else "equal" for k, g in gaps.items()})
            out[s] = so
        by = {str(w): {c: {k: score(B[cand == c], a[cand == c], w) for k, a in rules(P[0], stat, fixed_w, w).items()} for c in np.unique(cand)} for w in WEIGHTS}
        designs[design] = dict(subsets=out, full_form=full, by_candidate_seed0=by, radius_seed0=s6.spread(P[0][1]),
                               tuned_margins_seed0={f"{k}_w{w}": {str(x): int(n) for x, n in zip(*np.unique(v, return_counts=True), strict=True)}
                                                    for (k, w), v in P[0][2].items()})

    payload = dict(
        analysis="s14_officehome_cost_weighted_gate", status="RETROSPECTIVE; design fixed before the first run, not blind; one source checkpoint",
        rule="ADAPT iff prediction > radius * (w - 1)/(w + 1), else keep the frozen model",
        gap_definition="weighted loss of the other rule minus that of the gate; positive favours the gate", units="percentage points; radii and margins in accuracy units",
        versions=versions, platform=dict(system=platform.system(), machine=platform.machine()),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reproduction=dict(all_equal=True, values_compared_with_s6=checked, tolerance=TOL),
        alpha=s6.e10.ALPHA, margin_grid=GRID, regressor_seeds=[0, s6.NSEED - 1], bootstrap_replicates=s6.NBOOT, designs=designs)
    (HERE / "results/s14_officehome_cost_weighted_gate.json").write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")

    for d, v in designs.items():
        print("full form:", d, v["full_form"], "radius", v["radius_seed0"], "margins", v["tuned_margins_seed0"])
        for s, so in v["subsets"].items():
            for w, x in so["weights"].items():
                print(f"\n== {d} / {s} / w={w}, n={so['n']}")
                for k, r in x["rules"].items():
                    o = r["over_regressor_seeds"]["loss_pp"]
                    line = f"  {k:17} {r['loss_pp']:7.3f} [{o['min']:.3f},{o['max']:.3f}] A{r['adapt']:4} NB{r['non_beneficial_adapt']:3} H{r['harmful_adapt']:3} M{r['missed_gains']:4}"
                    if k in x["gaps"]:
                        g = x["gaps"][k]
                        o = g["over_regressor_seeds"]
                        a, b = g["ci95_cells18"], g["ci95_cand"]
                        line += (f" | {g['gap_pp']:+.3f} [{o['gap_pp']['min']:+.3f},{o['gap_pp']['max']:+.3f}] cells [{a[0]:+.3f},{a[1]:+.3f}] cand [{b[0]:+.3f},{b[1]:+.3f}] "
                                 f"{g['verdict']}; both>0 {o['both_above_zero']} both<0 {o['both_below_zero']}")
                    print(line)


if __name__ == "__main__":
    main()
