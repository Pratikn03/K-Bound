#!/usr/bin/env python3
"""S12 - what KGA's interval buys and what it costs when the corruption type is unseen, by corruption type.

STATUS. Retrospective and descriptive. Added in revision, on records that had been opened. Before this script was
written the pooled regrets, ADAPT counts and false ADAPT counts of every rule below were known (s7), as were the
regret intervals of s10, and an ad hoc count of the shares by type and of the wrong-sign shares had been seen (CLAIMS
below; they are tested here). It is not a blind test. The design was written before this script was first run.
One source checkpoint; the five seeds are stream seeds. No interval is adjusted for multiplicity.

QUESTION. The point rule (ADAPT iff prediction > 0) is KGA's predictor without the interval. Which false adaptations
does the interval remove, on which corruption types, how much accuracy did they cost, and what does removing them cost?

DATA, FOLDS, PREDICTIONS, RADII. Those of s7_unseen_type_designs.py, whose functions are imported and called.
  P1  six-type CIFAR-10-C grid, 2,160 cells per candidate.   P2  15-type grid, 1,350 cells per candidate, exploratory;
  its SAR configuration is not the reference one. Candidates Tent, EATA, SAR. B = adapted - frozen accuracy.
The scored type is absent from every fit and radius. s7's design D3b is not needed and is skipped (its number of
divisions is set to 0); D2 and D3 do not depend on it.

RULES
  point_rule        ADAPT iff the D3 prediction > 0 (the "point rule, type held out" of Tables S61 and S62)
  kga_usual         KGA under design D2: radius from residuals on the corruption types also used in fitting
  kga_heldout_type  KGA under design D3: radius from residuals on types held out of the fit
  always_adapt, always_freeze
  atc_style         the ATC-style gate of revision_r4_rule_comparison. DECISION, taken before running: included. Its
                    function tuned_gates fits the isotonic map for each scored type on the OTHER types only, and s7
                    already calls it that way on both grids. It uses measured accuracies of the other types from all
                    five stream seeds, whereas KGA uses one seed at a time; it needs no KGA prediction.
D2 fits its predictor on 70% of the other types' condition groups and D3 on all their cells, so kga_usual and
point_rule do not share a predictor. The point rule of the D2 predictor is saved as a side result (point_rule_D2).

QUANTITIES, per grid, candidate and rule
 (1) cells, ADAPT, false ADAPT (ADAPT and B <= 0), false ADAPT as a share of ALL cells (%), regret (pp), and regret split
     into harm (mean of -B over all cells, on false ADAPT cells) and missed benefit (mean of B over all cells, on cells
     with B > 0 that keep the frozen model). The two parts add up to regret.
 (2) the same by corruption type. Worst type = largest false ADAPT share of that type's cells; ties are all named; none
     is named if the share is 0. It is chosen after seeing the outcomes and carries no interval.
 (3) every rule, meant for the point rule: mean, median and largest loss (-B, pp) per false ADAPT, and how many have B = 0.
 (4) D3 predictor: share of cells with the wrong sign (prediction > 0 and B <= 0, or prediction <= 0 and B > 0), overall,
     by type and its maximum, and how many of these cells have B exactly 0. A cell with B = 0 and prediction <= 0 is
     not counted as wrong. Cells with 0 < |B| < 1e-12 are counted, to show that "exactly 0" is not a rounding matter.
 (5) point_rule minus kga_heldout_type, in false ADAPT share (percentage points; positive = the interval removes false
     adaptations) and in regret (pp; negative = the point rule has the lower regret). 95% percentile bootstrap over
     corruption types (s7.cluster_ci: 10,000 replicates, seed 20261227) and Student t interval over the k = 6 or 15 type means
     (s10.record). A difference is called established only if the t interval excludes zero; with so few, dependent
     types even that is a reference and not a test.

CHECKS, before anything new is computed. Under the scikit-learn version of the stored s7 file (1.9.0) D2, D3, their point
rules and every comparator must equal that file on all six panels: counts exactly, inclusion (pooled and by type),
radius and regret to 1e-9. The regret contrast of (5) must equal the one stored by s10, both intervals, to 1e-9.
Under any other version no stored s7 result exists; the differences from the stored file are then recorded.

SOFTWARE. s7 was run with scikit-learn 1.9.0 (numpy 2.3.5), and Tables S61 and S62 are printed from it, so the main block
is made with that version, unlike s11. The primary results of the paper used 1.8.0 and numpy 2.4.4; that result is attached in
the field other_environment (made with --out FILE, added with --attach-other FILE). The two are never mixed.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s12_interval_value_by_type.py
Writes results/s12_interval_value_by_type.json only (or FILE with --out).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s7_unseen_type_designs as s7  # noqa: E402  (guarded main; importing writes nothing)
import s10_few_cluster_intervals as s10  # noqa: E402  (the same)

OUT = HERE / "results/s12_interval_value_by_type.json"
S7_FILE, S10_FILE = HERE / "results/s7_unseen_type_designs.json", HERE / "results/s10_few_cluster_intervals.json"
TOL = 1e-9
GRIDS = {"P1": "six types", "P2": "15 types"}
# ad hoc counts: point rule false ADAPT % of all cells, % on the worst type, regret pp; wrong-sign %
CLAIMS = {"P1/tent": (4.7, 11.9, 0.05, 8.0), "P1/eata": (3.0, 6.1, 0.02, 7.3), "P1/sar": (6.3, 17.8, 0.03, 10.0),
          "P2/tent": (3.1, 16.7, 0.06, 7.0), "P2/eata": (2.8, 12.2, 0.03, 4.7), "P2/sar": (0.8, 5.6, 0.05, 2.3)}
CLAIM_MAX_WRONG_SIGN = 25.6


def job(j):
    s7.N_DIV = 0  # skip design D3b
    return s7.held_out(j)


def differences(new, old, path=""):
    """Largest absolute difference by leaf name over the entries present in both."""
    out = {}
    for k, v in new.items():
        if isinstance(v, dict):
            for q, x in differences(v, old[k], k).items():
                out[q] = max(out.get(q, 0), x)
        else:
            name = "inclusion_by_type" if path == "inclusion_by_type" else k
            out[name] = max(out.get(name, 0), abs(v - old[k]))
    return out


def worst(by, key):
    top = max(v[key] for v in by.values())
    return dict(share_pct=top, types=[t for t, v in by.items() if top > 0 and v[key] == top])


def measure(B, a):
    f = a & (B <= 0)
    n = len(B)
    harm, missed = 100 * float(0.0 - B[f].sum()) / n, 100 * float(B[~a & (B > 0)].sum()) / n
    regret = 100 * float(s7.regret_cells(B, a).mean())
    assert abs(harm + missed - regret) < TOL
    return dict(cells=n, adapt=int(a.sum()), false_adapt=int(f.sum()), false_adapt_share_pct=100 * float(f.mean()), regret_pp=regret,
                harm_pp=harm, missed_benefit_pp=missed)


def rule_block(d, a):
    B, typ = d["B"], d["type"]
    loss = 0.0 - 100 * B[a & (B <= 0)]
    by = {t: measure(B[typ == t], a[typ == t]) for t in sorted(set(typ.tolist()))}
    per = dict(n=len(loss), mean=float(loss.mean()), median=float(np.median(loss)), max=float(loss.max()), n_B_exactly_zero=int((loss == 0).sum())) if len(loss) else None
    return dict(measure(B, a), worst_type=worst(by, "false_adapt_share_pct"), types_with_false_adapt=sum(v["false_adapt"] > 0 for v in by.values()),
                loss_per_false_adapt_pp=per, by_type=by)


def sign_block(d, p):
    B, typ = d["B"], d["type"]
    w = (p > 0) != (B > 0)
    f = lambda m: dict(cells=int(m.sum()), wrong=int((w & m).sum()), share_pct=100 * float(w[m].mean()),  # noqa: E731
                       wrong_adapt_side=int((w & m & (p > 0)).sum()), wrong_freeze_side=int((w & m & (p <= 0)).sum()), wrong_with_B_exactly_zero=int((w & m & (B == 0)).sum()))
    by = {t: f(typ == t) for t in sorted(set(typ.tolist()))}
    return dict(f(np.ones(len(B), bool)), worst_type=worst(by, "share_pct"), cells_with_B_exactly_zero=int((B == 0).sum()),
                cells_with_B_tiny_not_zero=int(((B != 0) & (np.abs(B) < 1e-12)).sum()), by_type=by)


def contrast(panel, d, diff, what, definition):
    names = sorted(set(d["type"].tolist()))
    ci = s7.cluster_ci(diff, d["type"])
    assert ci["n_units"] == len(names)
    r = s10.record("s12", panel, f"point_rule minus kga_heldout_type, {what}", "corruption type", {t: float(diff[d["type"] == t].mean()) for t in names},
                   float(diff.mean()), ci["ci95"], "computed in this script", definition=definition, computed_here=True)
    del r["favours"]  # that label assumes the comparator is on the left; the sign is defined in "definition"
    return dict(r, established_by_t_interval=r["t_excludes_zero"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", metavar="FILE")
    ap.add_argument("--attach-other", metavar="FILE")
    args, t0 = ap.parse_args(), time.time()
    saved = json.loads(S7_FILE.read_text())
    same = saved["environment"]["scikit_learn"] == sklearn.__version__
    if not args.out and not same:
        sys.exit("the results file is written only under the scikit-learn version of the stored s7 file; use --out FILE")
    data = {(P, c): s7.load(P, c) for P in GRIDS for c in s7.CANDS}
    raw = {(P, c, D): (np.full(len(d["B"]), np.nan), np.full(len(d["B"]), np.nan)) for (P, c), d in data.items() for D in ("D2", "D3")}
    jobs = [(P, c, s, t) for (P, c), d in data.items() for s in range(5) for t in sorted(set(d["type"].tolist()))]
    with ProcessPoolExecutor(args.workers) as ex:
        for (P, c, _, _), te, out in ex.map(job, jobs):
            for D in ("D2", "D3"):
                raw[P, c, D][0][te], raw[P, c, D][1][te] = out[D][0], out[D][1]

    # reproduction of s7, all panels, before anything new
    comps, check = {}, {}
    for (P, c), d in data.items():
        name, old = f"{P}/{c}", saved["panels"][f"{P}/{c}"]
        comps[P, c], _ = s7.comparators(d)
        check[name] = {D: differences(s7.kga_score(d, *raw[P, c, D]), old["designs"][D]) for D in ("D2", "D3")}
        check[name]["comparators"] = differences({k: s7.rule_score(d["B"], a) for k, a in comps[P, c].items()}, old["comparators"])
        assert len(d["B"]) == old["n_cells"]
        if same:
            assert max(v for x in check[name].values() for v in x.values()) < TOL, (name, check[name])
    print("reproduction of s7:", "all six panels equal" if same else "other version, differences recorded", f"{time.time() - t0:.0f} s", flush=True)

    s10_rows = {r["panel"]: r for r in json.loads(S10_FILE.read_text())["contrasts"] if r["part"] == "d" and r["contrast"] == "point_rule minus KGA"}
    panels, claims = {}, {}
    for (P, c), d in data.items():
        name, B, (p2, r2), (p, r) = f"{P}/{c}", d["B"], raw[P, c, "D2"], raw[P, c, "D3"]
        acts = {"point_rule": p > 0, "kga_usual": p2 - r2 > 0, "kga_heldout_type": p - r > 0, "always_adapt": comps[P, c]["always_adapt"],
                "always_freeze": comps[P, c]["always_freeze"], "atc_style": comps[P, c]["atc_style_gate"]}
        rules = {k: rule_block(d, a) for k, a in acts.items()}
        sign = sign_block(d, p)
        fa = {k: 100.0 * (acts[k] & (B <= 0)) for k in ("point_rule", "kga_heldout_type")}
        rg = {k: 100 * s7.regret_cells(B, acts[k]) for k in fa}
        paired = dict(
            false_adapt_share=contrast(name, d, fa["point_rule"] - fa["kga_heldout_type"], "false ADAPT share",
                                       "point rule minus KGA with the held-out-type radius, percentage points of cells; positive: the point rule makes more false adaptations"),
            regret=contrast(name, d, rg["point_rule"] - rg["kga_heldout_type"], "regret",
                            "point rule minus KGA with the held-out-type radius, pp; negative: the point rule has the lower regret"))
        if same:
            q, x = s10_rows[f"{name}, D3"], paired["regret"]
            assert abs(q["gap"] - x["gap"]) < TOL and all(np.abs(np.subtract(q[k], x[k])).max() < TOL for k in ("bootstrap95", "t95"))
        panels[name] = dict(grid=GRIDS[P], n_types=len(rules["point_rule"]["by_type"]), n_nonbeneficial=int((B <= 0).sum()), rules=rules,
                            point_rule_D2=rule_block(d, p2 > 0), wrong_sign=sign, paired=paired)
        a = rules["point_rule"]
        here = (a["false_adapt_share_pct"], a["worst_type"]["share_pct"], a["regret_pp"], sign["share_pct"])
        claims[name] = {k: dict(claimed=q, here=v, agrees=abs(round(v, nd) - q) < 1e-9) for k, q, v, nd in
                        zip(("false_adapt_share_pct", "worst_type_share_pct", "regret_pp", "wrong_sign_share_pct"), CLAIMS[name], here, (1, 1, 2, 1))}
        claims[name]["no_false_adapt_kga_heldout_type"] = dict(claimed=0, here=rules["kga_heldout_type"]["false_adapt"], agrees=rules["kga_heldout_type"]["false_adapt"] == 0)
    top = max(q["wrong_sign"]["worst_type"]["share_pct"] for q in panels.values())
    claims["largest_wrong_sign_share_by_type_pct"] = dict(claimed=CLAIM_MAX_WRONG_SIGN, here=top, agrees=abs(round(top, 1) - CLAIM_MAX_WRONG_SIGN) < 1e-9)
    show(panels, claims)
    result = dict(
        analysis="s12_interval_value_by_type", status="RETROSPECTIVE_DESCRIPTIVE; design written before the first run, not blind to the pooled results; one source checkpoint",
        units="percentage points; shares in percent", script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__,
                         system=platform.system(), machine=platform.machine()),
        bootstrap=dict(replicates=s7.N_BOOT, seed=s7.SEED, unit="corruption type"),
        reproduction=dict(stored_s7_environment=saved["environment"], same_scikit_learn=same, asserted_equal=same, max_abs_difference=check),
        claims_tested=claims, panels=panels, other_environment=json.loads(Path(args.attach_other).read_text()) if args.attach_other else None)
    Path(args.out or OUT).write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(f"run time {time.time() - t0:.0f} s")


def show(panels, claims):
    for name, q in panels.items():
        print(f"\n## {name} ({q['grid']}, {q['n_nonbeneficial']} cells with B <= 0)")
        for k, r in {**q["rules"], "point_rule_D2": q["point_rule_D2"]}.items():
            w, l = r["worst_type"], r["loss_per_false_adapt_pp"]
            print(f"  {k:17s} n {r['cells']} ADAPT {r['adapt']:4d} false {r['false_adapt']:4d} = {r['false_adapt_share_pct']:6.2f}% in {r['types_with_false_adapt']:2d} types; worst "
                  f"{w['share_pct']:6.2f}% {','.join(w['types'])}; regret {r['regret_pp']:.4f} = harm {r['harm_pp']:.4f} + missed {r['missed_benefit_pp']:.4f}"
                  + (f"; loss mean {l['mean']:.3f} median {l['median']:.3f} max {l['max']:.3f}, B=0: {l['n_B_exactly_zero']}" if l else ""))
        s = q["wrong_sign"]
        print(f"  wrong sign {s['wrong']} = {s['share_pct']:.2f}% (adapt side {s['wrong_adapt_side']}, freeze side {s['wrong_freeze_side']}; B=0: {s['wrong_with_B_exactly_zero']} of {s['cells_with_B_exactly_zero']}, "
              f"tiny {s['cells_with_B_tiny_not_zero']}); worst {s['worst_type']}")
        for k, r in q["paired"].items():
            print(f"  {k:18s} {r['gap']:+.4f} boot [{r['bootstrap95'][0]:+.4f},{r['bootstrap95'][1]:+.4f}] t [{r['t95'][0]:+.4f},{r['t95'][1]:+.4f}] k={r['k']} +{r['clusters_positive']} -{r['clusters_negative']} {r['verdict']}")
    print("\nclaims that do not agree:", [(n, k, v) for n, x in claims.items() if "claimed" not in x for k, v in x.items() if not v["agrees"]],
          claims["largest_wrong_sign_share_by_type_pct"])


if __name__ == "__main__":
    main()
