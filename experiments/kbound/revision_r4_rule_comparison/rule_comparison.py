#!/usr/bin/env python3
"""Nine decision rules beyond CIFAR-10-C Tent: EATA, SAR and three ImageNet-C candidates.

DESIGN (written before any new panel was run; not changed after seeing results)
------------------------------------------------------------------------------
Known beforehand: the published Tent table; KGA, always-adapt and always-freeze regret and KGA
action counts on every panel (canonical_panel_results.json). Not looked at beforehand: any
external gate, the point-benefit gate or the margin gate on the five new panels.

Source of the rules: docs/research/kbound/scripts/evaluate_task3_decision_rules.py, the generator
of supplement Tables S11/S12. Definitions are copied from it without change.
  always adapt / always freeze
  confidence gate  ADAPT iff post_conf > pre_conf, else FREEZE. No threshold is fitted.
  entropy gate     ADAPT iff entropy_drop > 0, else FREEZE. No threshold is fitted.
  drift/KL gate    ADAPT iff marginal_KL <= tau. For each corruption type, tau is the largest value
                   seen on the OTHER corruption types (all seeds, measured benefits used) at which
                   the share of B < 0 among accepted cells is <= 0.10; none -> never adapt.
  ATC-style        isotonic map confidence -> accuracy, fitted on frozen and adapted (confidence,
                   accuracy) pairs of the OTHER corruption types (all seeds). ADAPT iff mapped
                   post_conf > mapped pre_conf; ties FREEZE.
  point-benefit    ADAPT iff KGA's prediction > 0, else FREEZE.           (KGA ablation)
  median-radius margin  prediction against +/- m, m = median KGA radius over the other corruption
                   types; ABSTAIN between.                               (KGA ablation)
  KGA              the stored canonical action: 5-fold, per-seed, outcome-disjoint cross-fit.
Predictions, radii and actions of KGA are the stored canonical arrays; nothing is refitted.
External rules = confidence, entropy, drift/KL, ATC-style.

Panels: cifar10c tent (reproduction), eata, sar (2,160 cells each); imagenetc tent, eata, sar
(135 cells each, 3 corruption types). All nine rules are computable from the 11 stored features on
every panel; on ImageNet-C the leave-one-type-out gates calibrate on two types (90 cells).

Gate: the Tent panel must reproduce the stored generator output within 1e-12 before others run.

Metrics: mean score; regret = mean(max(a0, aa) - chosen), ABSTAIN keeps frozen; A/F/U counts; false
adaptations = ADAPT and B <= 0; false freezes = FREEZE and B >= 0.

Paired difference = rule regret minus KGA regret (positive favours KGA), 95% percentile bootstrap,
20,000 replicates, actions and thresholds held fixed.
  Primary unit: corruption type (6 on CIFAR-10-C; only 3 on ImageNet-C, so very coarse there).
  Secondary unit: semantic group (condition without the replicate suffix, pooled over seeds),
  resampled within corruption type, hence conditional on the observed types.
Intervals are pointwise, unadjusted, retrospective.

Verdicts, per panel:
  ahead on regret            KGA regret strictly below each of the four external rules (point value);
                             whether each type-bootstrap interval excludes zero is given separately.
  ahead on false adaptation  KGA count strictly below each of the four. A tie is NOT ahead (a gate that
                             never adapts has zero by construction) and is named as a tie.
  best external rule         the lowest-regret external rule.

Pre-declared sensitivity (information parity). KGA trains on other cells of the SAME corruption types
within a seed; drift/KL and ATC as published do not see the scored type. They are therefore also
calibrated on exactly the cells KGA used for fit + calibration (complement of KGA's score fold,
same seed). Reported separately; it does not alter the primary verdicts.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CANON = ROOT / "experiments/kbound/results/reconciled_panels_v1"
PUBLISHED = ROOT / "experiments/kbound/results/task3_decision_rules_v1/task3_part_a_decision_rules.json"
PRE_CONF, POST_CONF, ENT_DROP, MKL = 1, 4, 7, 9
ALPHA, REPS, RNG_SEED = 0.10, 20000, 20260827
EXTERNAL = ["Confidence gate", "Entropy gate", "Drift/KL gate", "ATC-style estimator"]
KGA = "KGA calibrated interval gate"
NAMES = ["pre_entropy", "pre_conf", "pre_pbal", "post_entropy", "post_conf", "post_pbal", "pbal_drop",
         "entropy_drop", "frac_highconf", "marginal_KL", "update_norm"]


def load(track, cand, canonical):
    auth = canonical["panels"][track]["panel"]["candidates"][cand]
    recs, cells = [], []
    for s in range(5):
        r = json.loads((CANON / f"source/{track}/per_condition_{track}_{cand}_seed{s}.json").read_text())["records"]
        c = next(f for f in auth["per_file"] if f["seed"] == s)["current_cell_authority"]["cells"]
        assert [x["sample_id"] for x in c] == [f"{cand}|seed={s}|condition={q['condition']}" for q in r]
        assert all(q["Z_names"] == NAMES for q in r)
        recs += r
        cells += c
    d = dict(B=np.array([r["B"] for r in recs]), a0=np.array([r["a0"] for r in recs]),
             aa=np.array([r["a_adapted"] for r in recs]), Z=np.array([r["Z"] for r in recs], float),
             seed=np.array([r["seed"] for r in recs]), cond=np.array([r["condition"] for r in recs]),
             ids=np.array([c["sample_id"] for c in cells]), p=np.array([c["prediction"] for c in cells], float),
             r=np.array([c["radius"] for c in cells], float), act=np.array([c["action"] for c in cells]))
    assert np.isfinite(d["Z"]).all() and np.isfinite(d["p"]).all() and np.isfinite(d["r"]).all()
    assert np.abs(d["B"] - (d["aa"] - d["a0"])).max() < 1e-9
    assert (d["act"] == np.where(d["p"] - d["r"] > 0, "ADAPT", np.where(d["p"] + d["r"] < 0, "FREEZE", "ABSTAIN"))).all()
    d["type"] = np.array([c.split("|")[0] for c in d["cond"]])
    d["group"] = np.array([c.rsplit("|", 1)[0] if track == "cifar10c" else c for c in d["cond"]])
    return d, auth


def drift_tau(k, b):
    best = -np.inf
    for t in np.unique(k):
        if np.mean(b[k <= t] < 0) <= ALPHA:
            best = t
    return best


def binary(mask):
    return np.where(mask, "ADAPT", "FREEZE")


def tuned_gates(d, folds):
    """drift/KL and ATC-style actions; folds = [(score mask, development mask)]."""
    drift, atc = np.empty(len(d["B"]), object), np.empty(len(d["B"]), object)
    taus, Z = [], d["Z"]
    for te, dv in folds:
        tau = drift_tau(Z[dv, MKL], d["B"][dv])
        taus.append(None if np.isinf(tau) else float(tau))
        drift[te] = binary(Z[te, MKL] <= tau)
        ir = IsotonicRegression(out_of_bounds="clip").fit(
            np.concatenate([Z[dv, PRE_CONF], Z[dv, POST_CONF]]), np.concatenate([d["a0"][dv], d["aa"][dv]]))
        atc[te] = binary(ir.predict(Z[te, POST_CONF]) > ir.predict(Z[te, PRE_CONF]))
    return drift.astype(str), atc.astype(str), taus


def rules(d):
    n, Z, p = len(d["B"]), d["Z"], d["p"]
    types = np.unique(d["type"])
    drift, atc, taus = tuned_gates(d, [(d["type"] == t, d["type"] != t) for t in types])
    med = {t: float(np.median(d["r"][d["type"] != t])) for t in types}
    m = np.array([med[t] for t in d["type"]])
    acts = {"Always Adapt": np.full(n, "ADAPT"), "Always Freeze": np.full(n, "FREEZE"),
            "Confidence gate": binary(Z[:, POST_CONF] > Z[:, PRE_CONF]), "Entropy gate": binary(Z[:, ENT_DROP] > 0),
            "Drift/KL gate": drift, "ATC-style estimator": atc, "Point-benefit gate": binary(p > 0),
            "Fixed-margin three-way gate": np.where(p > m, "ADAPT", np.where(p < -m, "FREEZE", "ABSTAIN")), KGA: d["act"]}
    return acts, dict(drift_tau=dict(zip(types.tolist(), taus)), margin=med)


def shortfall(d, a):
    return np.maximum(d["a0"], d["aa"]) - np.where(a == "ADAPT", d["aa"], d["a0"])


def score(d, a):
    B, A, F = d["B"], a == "ADAPT", a == "FREEZE"
    return dict(mean_score=float(np.where(A, d["aa"], d["a0"]).mean()), regret=float(shortfall(d, a).mean()),
                A=int(A.sum()), F=int(F.sum()), U=int((a == "ABSTAIN").sum()),
                false_adapt=int((A & (B <= 0)).sum()), false_freeze=int((F & (B >= 0)).sum()))


def paired(d, a):
    diff = shortfall(d, a) - shortfall(d, d["act"])
    types = np.unique(d["type"])
    fam = np.array([diff[d["type"] == t].mean() for t in types])  # types have equal size
    rng = np.random.default_rng(RNG_SEED)
    by_type = fam[rng.integers(len(fam), size=(REPS, len(fam)))].mean(1)
    by_group = np.zeros(REPS)
    for t in types:
        g = np.array([diff[(d["type"] == t) & (d["group"] == k)].mean() for k in np.unique(d["group"][d["type"] == t])])
        by_group += g[rng.integers(len(g), size=(REPS, len(g)))].mean(1) / len(types)
    q = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]  # noqa: E731
    return dict(rule_minus_kga=float(diff.mean()), ci_type=q(by_type), ci_group=q(by_group),
                per_type=dict(zip(types.tolist(), fam.tolist())), types_favouring_kga=int((fam > 0).sum()))


def kga_folds(d):
    """Rebuild KGA's score folds (kga/crossfit.py: SHA-256 order, round-robin, 5 folds) and verify them."""
    folds = []
    for s in np.unique(d["seed"]):
        idx = np.flatnonzero(d["seed"] == s)
        order = sorted(idx, key=lambda i: hashlib.sha256(f"0|score-fold|{d['ids'][i]}".encode()).hexdigest())
        minimum_ok = len(idx) - 9 - 2
        k = max(2, 5, int(np.ceil(len(idx) / minimum_ok)))
        for j in range(k):
            te = np.zeros(len(d["B"]), bool)
            te[order[j::k]] = True
            assert np.unique(d["r"][te]).size == 1, "fold does not match stored radii"
            folds.append((te, (d["seed"] == s) & ~te))
    return folds


def run(track, cand, canonical):
    d, auth = load(track, cand, canonical)
    acts, fitted = rules(d)
    S = {k: score(d, a) for k, a in acts.items()}
    k = S[KGA]
    assert (k["A"], k["F"], k["U"], k["false_adapt"]) == tuple(auth[f"{x}_count"] for x in ("adapt", "freeze", "abstain", "false_adapt"))
    assert abs(k["regret"] - auth["regret"]["kga"]) < 1e-12
    P = {name: paired(d, a) for name, a in acts.items() if name != KGA}
    best = min(EXTERNAL, key=lambda e: S[e]["regret"])
    out = dict(n=len(d["B"]), n_nonpositive=int((d["B"] <= 0).sum()), n_negative=int((d["B"] < 0).sum()),
               corruption_types=np.unique(d["type"]).tolist(), n_semantic_groups=int(np.unique(d["group"]).size),
               fitted=fitted, rules=S, paired=P,
               verdict=dict(best_external_rule=best,
                            ahead_regret_all=all(k["regret"] < S[e]["regret"] for e in EXTERNAL),
                            behind_regret=[e for e in EXTERNAL if S[e]["regret"] < k["regret"]],
                            type_ci_excludes_zero_in_favour=[e for e in EXTERNAL if P[e]["ci_type"][0] > 0],
                            ahead_false_adapt_all=all(k["false_adapt"] < S[e]["false_adapt"] for e in EXTERNAL),
                            tied_false_adapt=[e for e in EXTERNAL if S[e]["false_adapt"] == k["false_adapt"]],
                            behind_false_adapt=[e for e in EXTERNAL if S[e]["false_adapt"] < k["false_adapt"]]))
    dr, at, _ = tuned_gates(d, kga_folds(d))
    out["sensitivity_kga_folds"] = {name: dict(**score(d, a), paired=paired(d, a))
                                    for name, a in (("Drift/KL gate", dr), ("ATC-style estimator", at))}
    return out


def reproduction(tent):
    pub, worst = json.loads(PUBLISHED.read_text()), 0.0
    for name, q in pub.items():
        s, n = tent["rules"][name], tent["n"]
        assert (s["A"], s["F"], s["U"]) == (q["A"], q["F"], q["U"]), name
        worst = max(worst, abs(s["regret"] - q["oracle_regret"]), abs(s["mean_score"] - q["mean_score"]),
                    abs(s["false_adapt"] / n - q["FA_u"]), abs(s["false_freeze"] / n - q["FF_u"]))
    assert len(pub) == 9 and worst < 1e-12, worst
    return dict(exact=True, action_counts_identical=True, max_abs_difference=worst, against=str(PUBLISHED.relative_to(ROOT)))


def show(name, o):
    print(f"\n### {name} (n={o['n']}, B<=0: {o['n_nonpositive']}, B<0: {o['n_negative']})\n")
    print("| Rule | Regret | Mean score | A / F / U | False adapt | False freeze | Rule - KGA regret | 95% CI, types | 95% CI, groups | Types favouring KGA |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    row = lambda s: f"{s['regret']:.5f} | {s['mean_score']:.4f} | {s['A']} / {s['F']} / {s['U']} | {s['false_adapt']} | {s['false_freeze']}"  # noqa: E731
    pr = lambda p: f"{p['rule_minus_kga']:+.5f} | [{p['ci_type'][0]:+.5f}, {p['ci_type'][1]:+.5f}] | [{p['ci_group'][0]:+.5f}, {p['ci_group'][1]:+.5f}] | {p['types_favouring_kga']}/{len(o['corruption_types'])}"  # noqa: E731
    for r, s in o["rules"].items():
        label = "Median-radius margin gate" if r.startswith("Fixed-margin") else r
        print(f"| {label} | {row(s)} | {pr(o['paired'][r]) if r != KGA else '- | - | - | -'} |")
    for r, s in o["sensitivity_kga_folds"].items():
        print(f"| *Sensitivity: {r}, KGA's folds* | {row(s)} | {pr(s['paired'])} |")
    print("\n", json.dumps(o["verdict"]), "\n", json.dumps(o["fitted"]))


if __name__ == "__main__":
    canonical = json.loads((CANON / "canonical_panel_results.json").read_text())
    tent = run("cifar10c", "tent", canonical)
    rep = reproduction(tent)
    print("REPRODUCTION", rep)
    if "--reproduce-only" in sys.argv:
        sys.exit()
    panels = {"cifar10c/tent": tent}
    for track, cand in (("cifar10c", "eata"), ("cifar10c", "sar"), ("imagenetc", "tent"), ("imagenetc", "eata"), ("imagenetc", "sar")):
        panels[f"{track}/{cand}"] = run(track, cand, canonical)
    for name, o in panels.items():
        show(name, o)
    (HERE / "rule_comparison.json").write_text(json.dumps(dict(
        status="RETROSPECTIVE_DESCRIPTIVE", script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__),
        reproduction=rep, panels=panels), indent=1) + "\n")
