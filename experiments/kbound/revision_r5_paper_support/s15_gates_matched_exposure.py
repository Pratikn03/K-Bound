#!/usr/bin/env python3
"""S15 - the simple gates at KGA's own exposure, on the six grid panels.

STATUS. Retrospective and descriptive. Added in revision because a reviewer asked for comparisons under matched adaptation
exposure. This docstring was written before the script was first run and before any gate had been evaluated at KGA's
exposure. It is not a blind test: every record had been opened. Known beforehand: regret and counts of all rules at their
own operating points (revision_r4_rule_comparison), the point rule at KGA's exposure on refitted predictions
(revision_r1/e9_matched_exposure_cost.py: no advantage of KGA), and that measured benefit RISES with marginal KL on all
six panels (caveat 1 of the FINDINGS.md of the nine-rule comparison), so a poor result of the drift gate is expected.

RECORDS. CIFAR-10-C (2,160 cells per candidate) and ImageNet-C (135), each with Tent, EATA, SAR. Records, stored KGA
predictions, radii and actions, and gate definitions come from the functions of rule_comparison.py. KGA is not refitted.
CHECK. Regret (1e-12) and ADAPT and false ADAPT counts of KGA, the point rule and the four gates at their own operating
points must equal rule_comparison.json; so must the ATC-style gate on KGA's folds.

SIGNALS, larger = adapt first; the direction is that of each gate's own definition
  confidence  post_conf - pre_conf             (the gate adapts iff > 0; nothing fitted)
  entropy     entropy_drop                     (the gate adapts iff > 0; nothing fitted)
  drift       -marginal_KL                     (the gate adapts iff marginal_KL <= tau, so low KL first). The direction
              is kept although benefit is known to rise with KL: turning it would use the measured benefits of the scored
              cells. Its fitted threshold tau plays no part in the ranking.
  ATC-style   mapped post_conf - mapped pre_conf, with the isotonic map fitted on the other corruption types, as in
              the comparison (the gate adapts iff > 0). The signal must reproduce the gate's own decisions.
  point rule  KGA's stored prediction; for reference, not a simple gate.
  Secondary   the ATC-style signal with the map fitted on KGA's own fitting and calibration cells (the comparison's
              sensitivity analysis). Reported apart; it does not enter the answers.

GATE AT KGA'S EXPOSURE. k = number of KGA ADAPT decisions on the panel. The gate adapts on the k cells of the whole panel
(all seeds and types ranked together, as in e9) with the largest signal, and keeps the frozen model elsewhere.
Ties: signals are rounded to 12 decimals; equal signals are taken in stored record order (stream seed, then position in the
file), as in e9. That order is arbitrary, so the smallest and largest regret and false ADAPT count over all ways to
choose among the cells tied at the cut are printed too. If a gate adapts on fewer than k cells by itself, the
matched version adapts on cells where the signal advises against it; the signal at the cut is reported.

MEASURES. Regret = mean of max(B,0) - B*[ADAPT], percentage points. False ADAPT = ADAPT with B <= 0: count, and share of ALL
scored cells in percent. (With equal k, gaps in the share of ADAPT decisions are the same times n/k; a share of ADAPT
decisions is undefined in a cluster without one, so the intervals use all cells.)
GAP = gate at KGA's exposure minus KGA; positive favours KGA. Both 95% intervals, always:
  bootstrap  percentile, 20,000 replicates, seed 20260827, whole clusters (s8.boot)
  t          mean +/- t(c-1, 0.975) sd / sqrt(c) over the c cluster means (s10.record)
  Clusters: six corruption types on CIFAR-10-C; on ImageNet-C the nine noise-type x severity blocks.
Actions are held fixed: selecting the top k is not repeated inside the bootstrap. "Excludes zero" as in s10 (by more
than 1e-9). A difference is called established only if both intervals exclude zero.
IMAGENET-C CAVEAT. 99 of 135 EATA and 91 of 135 SAR cells have an exact copy in their stream seed (FINDINGS_s9.md). Copies have
the same signals, count as separate cells, never cross a block, and can sit in the data behind KGA's stored decision.

REPORTED FOR EACH PANEL, whatever the outcome: which simple gates at KGA's exposure have lower regret, or fewer false ADAPT
decisions, than KGA, and which gaps exclude zero under both intervals.
LIMITS. Ranking all scored cells and taking the top k is a diagnostic of how well a signal orders cells, not a rule that
can be deployed without a threshold. One source checkpoint per benchmark. No adjustment for multiplicity.

SOFTWARE. The nine-rule comparison was made with scikit-learn 1.9.0; the main block comes from the same version, and the results
file is written only under it. Only the isotonic map is fitted here. --out FILE writes elsewhere under any version;
--attach-other FILE copies such a file (scikit-learn 1.8.0, the version of the primary results) into other_environment.

COMMAND (repository root):
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s15_gates_matched_exposure.py
Writes results/s15_gates_matched_exposure.json only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

HERE = Path(__file__).resolve().parent
R4 = HERE.parent / "revision_r4_rule_comparison"
sys.path[:0] = [str(HERE), str(R4)]
import rule_comparison as r4  # noqa: E402  (guarded main; importing writes nothing)
import s8_other_panels_and_corrections as s8  # noqa: E402  (the same)
import s10_few_cluster_intervals as s10  # noqa: E402  (the same)

OUT = HERE / "results" / "s15_gates_matched_exposure.json"
GATES = {"confidence": "Confidence gate", "entropy": "Entropy gate", "drift": "Drift/KL gate", "atc": "ATC-style estimator"}
OWN = {**GATES, "point_rule": "Point-benefit gate"}
SECONDARY = "atc_kga_folds"
DEFINITION = {"regret": "regret of the gate at KGA's exposure minus KGA regret, percentage points; positive favours KGA",
              "false_adapt_share": "false ADAPT decisions in percent of all scored cells, gate at KGA's exposure minus KGA; positive favours KGA"}


def atc_signal(d, folds):
    """As r4.tuned_gates, but returns the difference of the mapped confidences instead of its sign."""
    out, Z = np.full(len(d["B"]), np.nan), d["Z"]
    for te, dv in folds:
        ir = IsotonicRegression(out_of_bounds="clip").fit(
            np.concatenate([Z[dv, r4.PRE_CONF], Z[dv, r4.POST_CONF]]), np.concatenate([d["a0"][dv], d["aa"][dv]]))
        out[te] = ir.predict(Z[te, r4.POST_CONF]) - ir.predict(Z[te, r4.PRE_CONF])
    assert np.isfinite(out).all()
    return out


def top_k(x, k):
    a = np.zeros(len(x), bool)
    a[np.argsort(-x, kind="stable")[:k]] = True
    return a


def tie_range(x, B, k):
    """Smallest and largest regret (pp) and false ADAPT count over all choices among the cells tied at the cut."""
    cut = np.sort(x)[::-1][k - 1]
    sure, tied = x > cut, np.flatnonzero(x == cut)
    m = k - int(sure.sum())
    b, base = np.sort(B[tied]), np.maximum(B, 0).sum() - B[sure].sum()
    bad, fixed = int((b <= 0).sum()), int((B[sure] <= 0).sum())
    return dict(signal_at_cut=float(cut), cells_tied_at_cut=len(tied), of_which_adapted=m,
                regret_pp_range=[float(100 * (base - b[::-1][:m].sum()) / len(B)), float(100 * (base - b[:m].sum()) / len(B))],
                false_adapt_range=[fixed + max(0, m - (len(b) - bad)), fixed + min(m, bad)])


def counts(d, a):
    s = r4.score(d, a)
    return dict(regret_pp=100 * s["regret"], adapt=s["A"], false_adapt=s["false_adapt"],
                false_share_of_adapt_pct=100 * s["false_adapt"] / s["A"] if s["A"] else None)


def panel(track, cand, canonical, stored):
    name = f"{track}/{cand}"
    d, _ = r4.load(track, cand, canonical)
    B, Z, n = d["B"], d["Z"], len(d["B"])
    acts, _ = r4.rules(d)
    types, folds = np.unique(d["type"]), r4.kga_folds(d)
    atc_folds_action = r4.tuned_gates(d, folds)[1]
    for new, old in [(r4.score(d, acts[r]), stored["rules"][r]) for r in (r4.KGA, *OWN.values())] + [
            (r4.score(d, atc_folds_action), stored["sensitivity_kga_folds"][GATES["atc"]])]:
        assert abs(new["regret"] - old["regret"]) < 1e-12 and (new["A"], new["false_adapt"]) == (old["A"], old["false_adapt"]), name
    signal = {"confidence": Z[:, r4.POST_CONF] - Z[:, r4.PRE_CONF], "entropy": Z[:, r4.ENT_DROP], "drift": -Z[:, r4.MKL],
              "atc": atc_signal(d, [(d["type"] == t, d["type"] != t) for t in types]), "point_rule": d["p"], SECONDARY: atc_signal(d, folds)}
    for key, a in (("confidence", acts[GATES["confidence"]]), ("entropy", acts[GATES["entropy"]]), ("atc", acts[GATES["atc"]]),
                   ("point_rule", acts[OWN["point_rule"]]), (SECONDARY, atc_folds_action)):
        assert ((signal[key] > 0) == (a == "ADAPT")).all(), (name, key)
    if track == "cifar10c":
        unit, cl = "corruption type", d["type"]
    else:
        unit, cl = "noise type x severity", np.array(["|".join(c.split("|")[:2]) for c in d["cond"]])
    names = np.unique(cl)
    assert len(names) == (6 if track == "cifar10c" else 9) and len({int((cl == c).sum()) for c in names}) == 1
    kga = d["act"] == "ADAPT"
    k = int(kga.sum())

    def measures(mask):
        return {"regret": 100 * (np.maximum(B, 0) - B * mask), "false_adapt_share": 100.0 * (mask & (B <= 0))}
    ref, matched, contrasts = measures(kga), {}, []
    for key, x in signal.items():
        x = np.round(x, 12)
        a = top_k(x, k)
        s, ties = counts(d, r4.binary(a)), tie_range(x, B, k)
        assert s["adapt"] == k and ties["regret_pp_range"][0] - 1e-9 <= s["regret_pp"] <= ties["regret_pp_range"][1] + 1e-9
        assert ties["false_adapt_range"][0] <= s["false_adapt"] <= ties["false_adapt_range"][1]
        matched[key] = dict(s, cells_shared_with_KGA=int((a & kga).sum()), ties=ties, gaps={})
        for m, v in measures(a).items():
            diff = v - ref[m]
            g = s8.boot(diff, cl)
            r = s10.record("s15", name, f"{key} at KGA's exposure minus KGA, {m}", unit, {str(c): float(diff[cl == c].mean()) for c in names},
                           g["gap"], g["ci"], "this script", definition=DEFINITION[m], computed_here=True)
            r.update(gate=key, measure=m)
            contrasts.append(r)
            matched[key]["gaps"][m] = {q: r[q] for q in ("gap", "bootstrap95", "t95", "verdict", "favours")}
    K = counts(d, d["act"])

    def established(sign):
        return [f"{g}: {m}" for g in GATES for m in DEFINITION
                if (q := matched[g]["gaps"][m])["verdict"] == "both_exclude_zero" and q["favours"] == sign]
    answers = dict(lower_regret_than_KGA=[g for g in GATES if matched[g]["regret_pp"] < K["regret_pp"] - 1e-9],
                   fewer_false_adapt_than_KGA=[g for g in GATES if matched[g]["false_adapt"] < K["false_adapt"]],
                   equal_false_adapt=[g for g in GATES if matched[g]["false_adapt"] == K["false_adapt"]],
                   both_intervals_exclude_zero_favouring_KGA=established("reference"),
                   both_intervals_exclude_zero_favouring_gate=established("comparator"))
    own = {key: counts(d, acts[r]) for key, r in OWN.items()}
    own[SECONDARY] = counts(d, atc_folds_action)
    fixed = {r: counts(d, acts[r]) for r in ("Always Adapt", "Always Freeze")}
    return dict(n=n, n_nonpositive=int((B <= 0).sum()), k=k, cluster_unit=unit, clusters=len(names), KGA=K, own_operating_point=own,
                fixed_policies=fixed, at_KGA_exposure=matched, answers=answers), contrasts


def show(panels):
    f = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"  # noqa: E731
    for name, p in panels.items():
        print(f"\n{name} n={p['n']} B<=0 {p['n_nonpositive']} k={p['k']}  KGA regret {p['KGA']['regret_pp']:.3f} false {p['KGA']['false_adapt']}")
        for g, s in p["at_KGA_exposure"].items():
            o, t = p["own_operating_point"][g], s["ties"]
            print(f"  {g:14s} own {o['regret_pp']:7.3f} A={o['adapt']:4d} f={o['false_adapt']:3d} | matched {s['regret_pp']:7.3f} f={s['false_adapt']:3d} shared {s['cells_shared_with_KGA']:4d}"
                  f" | cut {t['signal_at_cut']:+.4f} tied {t['cells_tied_at_cut']} take {t['of_which_adapted']} regret {t['regret_pp_range'][0]:.3f}-{t['regret_pp_range'][1]:.3f} f {t['false_adapt_range']}")
            for m, q in s["gaps"].items():
                print(f"      {m:18s} {q['gap']:+8.3f} boot {f(q['bootstrap95'])} t {f(q['t95'])} {q['verdict']} {q['favours']}")
        print("  ", json.dumps(p["answers"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", metavar="FILE")
    ap.add_argument("--attach-other", metavar="FILE")
    args = ap.parse_args()
    t0 = time.time()
    stored = s8.read(R4 / "rule_comparison.json")
    if not args.out and sklearn.__version__ != stored["runtime"]["scikit_learn"]:
        sys.exit("the results file is written only under the scikit-learn version of the nine-rule comparison; use --out FILE")
    canonical = s8.read(r4.CANON / "canonical_panel_results.json")
    panels, contrasts = {}, []
    for track in ("cifar10c", "imagenetc"):
        for cand in ("tent", "eata", "sar"):
            for s in range(5):
                s8.read(r4.CANON / f"source/{track}/per_condition_{track}_{cand}_seed{s}.json")  # records the hash
            panels[f"{track}/{cand}"], c = panel(track, cand, canonical, stored["panels"][f"{track}/{cand}"])
            contrasts += c
    show(panels)
    out = dict(analysis="s15_gates_matched_exposure", status="RETROSPECTIVE_DESCRIPTIVE; design fixed before the first run, on records that had been opened",
               units="percentage points; false ADAPT share in percent of all scored cells", gap_definition=DEFINITION,
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), runtime=s8.runtime(t0),
               bootstrap=dict(replicates=s8.REPS, seed=s8.SEED), stored_rule_comparison_reproduced=True, panels=panels, contrasts=contrasts,
               other_environment=json.loads(Path(args.attach_other).read_text()) if args.attach_other else None,
               input_sha256=dict(sorted(s8.USED.items())))
    Path(args.out or OUT).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
