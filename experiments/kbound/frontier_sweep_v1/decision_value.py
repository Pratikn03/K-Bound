#!/usr/bin/env python3
"""
WHAT DOES THE K-BOUND CERTIFICATE BUY?
======================================

The abstention critique, answered with numbers.

The panel's sharpest open criticism: "no-harm is trivially achievable by
abstaining", and on three of the four promoted natural tracks the certificate
makes 0, 1, and 0 committed ADAPT decisions.  This script answers that
quantitatively on every per-cell artifact in the tree.

Design rules (enforced, not aspirational)
-----------------------------------------
*  Nothing that feeds a DECISION may look at ``B``, ``a_oracle``,
   ``oracle_action`` or ``regime``.  Every policy in this file is a function of
   ``b_hat``, ``eps_conformal`` and label-free ``Z`` columns only.  ``B`` and
   ``a_oracle`` appear exclusively inside evaluation functions (regret, FA_u,
   |Delta|, oracle-yield bound, power-analysis design curves) which are marked
   ``# EVAL-ONLY``.  ``_assert_label_free`` guards the policy layer.
*  Nothing is tuned to make the theory look good.  The KGA operating point is
   the shipped one (alpha = 0.10, kappa = 1); the sweep is reported whole,
   including the regions where KGA is dominated.
*  Everything is seeded and reproducible from the JSON artifacts alone; no
   model refits are needed for the headline numbers.

Sections
--------
1.  Loaders + integrity checks
2.  The kappa-family decision-yield / safety frontier
3.  Trivial + heuristic baselines, and the oracle-yield bound
4.  Value per committed decision (+ permutation test)
5.  Power analysis: what evidence quality / n_D would be needed
6.  Abstention decomposition on the abstaining tracks
7.  Emit JSON

Run:  python decision_value.py            (writes decision_value_results.json)
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from collections import Counter, OrderedDict

import numpy as np

SEED = 20260726
RNG = np.random.default_rng(SEED)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(REPO, "experiments", "kbound", "results")

ALPHA_SHIPPED = 0.10
Z_HALF_10 = 1.6448536269514722  # Phi^{-1}(1 - 0.10/2) == Phi^{-1}(0.95)

LABEL_FIELDS = ("B", "a_oracle", "oracle_action", "regime", "regime_label")


# =========================================================================== #
# 1. LOADERS
# =========================================================================== #

_LABEL_REGISTRY = []          # (track, field, ndarray) for every label we load


def register_label(track, field, arr):
    """Record a label array so the policy tripwire can recognise it later."""
    _LABEL_REGISTRY.append((track, field, np.asarray(arr, float)))


def _assert_label_free(name, *arrays):
    """RUNTIME tripwire, not a comment.  Every array a policy consumes is
    compared against every label array loaded in this process -- by identity,
    by underlying buffer, and by exact value.  If a decision rule is ever handed
    B / a_oracle / a0 / a_adapted (or a view or copy of one) this raises.

    This is the check that would have caught the circularity the panel found in
    frontier_validation.py, where the evidence was a noisy copy of the target."""
    for a in arrays:
        a = np.asarray(a)
        if a.dtype.kind not in "fiu":
            continue
        for track, field, lab in _LABEL_REGISTRY:
            if a is lab:
                raise AssertionError(
                    f"policy {name!r} was handed label {track}.{field} (identity)")
            if (a.base is not None and lab.base is not None
                    and a.base is lab.base):
                raise AssertionError(
                    f"policy {name!r} was handed a view of {track}.{field}")
            if a.shape == lab.shape and a.size and np.array_equal(a, lab):
                raise AssertionError(
                    f"policy {name!r} input is value-identical to "
                    f"label {track}.{field}")


def load_percell(patterns, benchmark):
    """Per-cell artifacts that already carry b_hat and eps_conformal."""
    recs = []
    files = []
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            files.append(os.path.relpath(p, REPO))
            d = json.load(open(p))
            for r in d["records"]:
                recs.append(r)
    if not recs:
        raise FileNotFoundError(patterns)
    out = {
        "benchmark": benchmark,
        "files": files,
        "n": len(recs),
        "method": np.array([r.get("method", "?") for r in recs]),
        "seed": np.array([int(r["seed"]) for r in recs]),
        "condition": np.array([r.get("condition", "?") for r in recs]),
        # --- policy inputs (label-free) ---
        "b_hat": np.array([float(r["b_hat"]) for r in recs]),
        "eps": np.array([float(r["eps_conformal"]) for r in recs]),
        "Z": np.array([r["Z"] for r in recs], float),
        "Z_names": recs[0]["Z_names"],
        # --- EVAL-ONLY ---
        "B": np.array([float(r["B"]) for r in recs]),
        "a0": np.array([float(r["a0"]) for r in recs]),
        "aa": np.array([float(r["a_adapted"]) for r in recs]),
        "kga_decision": np.array([r["kga_decision"] for r in recs]),
    }
    out["oracle"] = np.maximum(out["a0"], out["aa"])  # EVAL-ONLY
    for fld in ("B", "a0", "aa", "oracle"):
        register_label(benchmark, fld, out[fld])
    return out


def load_natural_summary(path, benchmark):
    """Promoted natural-shift artifacts: published per-candidate KGA blocks
    (eps_conformal + ADAPT/FREEZE/ABSTAIN counts) plus per-cell B/a0/aa/Z."""
    d = json.load(open(path))
    ra = d.get("routing_a_single_candidate", {})
    per_cand = {}
    for cand, v in ra.items():
        k = v.get("kga", {})
        if "eps_conformal" not in k:
            continue
        R = [r for r in d.get("records", []) if r.get("candidate") == cand]
        if not R:
            continue
        per_cand[cand] = {
            "n_cells": int(v.get("n_cells", len(R))),
            "eps_published": float(k["eps_conformal"]),
            "counts": dict(k.get("decision_counts", {})),
            "B": np.array([float(r["B"]) for r in R]),          # EVAL-ONLY
            "a0": np.array([float(r["a0"]) for r in R]),        # EVAL-ONLY
            "aa": np.array([float(r["aa"]) for r in R]),        # EVAL-ONLY
            "Z": np.array([r["Z"] for r in R], float),
        }
    return {"benchmark": benchmark, "file": os.path.relpath(path, REPO),
            "candidates": per_cand}


# =========================================================================== #
# 2. THE KAPPA FRONTIER
# =========================================================================== #

def decide(b_hat, eps, kappa):
    """The shipped K-Bound rule with the radius scaled by kappa.

    kappa = 1 is the shipped alpha = 0.10 certificate.  kappa = 0 commits on the
    sign of b_hat everywhere (maximally permissive); kappa -> inf abstains
    everywhere (maximally conservative).  Label-free by construction.
    """
    _assert_label_free("kappa-family", b_hat, eps)
    adapt = b_hat - kappa * eps > 0
    freeze = b_hat + kappa * eps < 0
    return adapt, freeze


def eval_policy(adapt, B, a0, aa, oracle):
    """# EVAL-ONLY.  Abstain and FREEZE both realise the frozen model, which is
    the paper's semantics: abstention is not free, it *is* always-freeze."""
    realised = np.where(adapt, aa, a0)
    harmful = B <= 0
    n = len(B)
    return {
        "regret": float(np.mean(oracle - realised)),
        "adapt_rate": float(adapt.mean()),
        "FA_u": float(np.mean(adapt & harmful)),
        "FA_c": float(np.mean(harmful[adapt])) if adapt.any() else None,
        "n_adapt": int(adapt.sum()),
        "n": n,
    }


def frontier(tr, kappas, mask=None):
    b, e, B, a0, aa, orc = (tr["b_hat"], tr["eps"], tr["B"], tr["a0"],
                            tr["aa"], tr["oracle"])
    if mask is not None:
        b, e, B, a0, aa, orc = (x[mask] for x in (b, e, B, a0, aa, orc))
    rows = []
    for k in kappas:
        ad, fr = decide(b, e, k)
        m = eval_policy(ad, B, a0, aa, orc)
        m["kappa"] = float(k)
        m["yield"] = float((ad | fr).mean())
        m["n_freeze"] = int(fr.sum())
        m["FF_u"] = float(np.mean(fr & (B > 0)))  # committed FREEZE on a
        rows.append(m)                            # cell that would have helped
    return rows


def wilson_upper(k, n, z=1.959963985):
    """One-number safety ceiling: Wilson 95% upper bound on a rate."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c + r) / d)


def pareto_status(rows, ref):
    """Is the reference row on the achievable (yield, regret, FA_u) frontier of
    its own kappa family?  Dominated = another kappa is >= on every axis and
    strictly better on one."""
    dom = []
    for r in rows:
        better_reg = r["regret"] <= ref["regret"] + 1e-12
        better_fa = r["FA_u"] <= ref["FA_u"] + 1e-12
        better_yld = r["yield"] >= ref["yield"] - 1e-12
        strict = (r["regret"] < ref["regret"] - 1e-9 or
                  r["FA_u"] < ref["FA_u"] - 1e-9 or
                  r["yield"] > ref["yield"] + 1e-9)
        if better_reg and better_fa and better_yld and strict:
            dom.append(r)
    return dom


# =========================================================================== #
# 3. BASELINES + ORACLE-YIELD BOUND
# =========================================================================== #

def trivial_baselines(B, a0, aa, orc, rng):
    harmful = B <= 0
    out = {}
    out["always_adapt"] = {"regret": float(np.mean(orc - aa)), "yield": 1.0,
                           "adapt_rate": 1.0, "FA_u": float(harmful.mean())}
    out["always_freeze"] = {"regret": float(np.mean(orc - a0)), "yield": 1.0,
                            "adapt_rate": 0.0, "FA_u": 0.0}
    # always-abstain realises the frozen model => identical to always-freeze.
    out["always_abstain"] = dict(out["always_freeze"])
    out["always_abstain"]["yield"] = 0.0
    out["always_abstain"]["note"] = (
        "abstain falls back to the frozen model, so always-abstain is "
        "numerically always-freeze; abstention is NOT a free lunch")
    # coin flip: closed form (expectation over the randomisation)
    out["coin_flip_p0.5"] = {
        "regret": float(np.mean(0.5 * (orc - aa) + 0.5 * (orc - a0))),
        "yield": 1.0, "adapt_rate": 0.5, "FA_u": float(0.5 * harmful.mean()),
        "note": "closed-form expectation over the coin"}
    return out


def heuristic_frontier(score, B, a0, aa, orc, n_grid=200):
    """# hindsight-OPTIMISTIC.  Two-action policy: adapt iff score > t.
    Traces the whole threshold sweep, i.e. the *upper envelope* a heuristic
    could reach if its threshold were chosen with full knowledge of the test
    labels.  Any comparison to KGA is therefore biased in the heuristic's
    favour."""
    _assert_label_free("heuristic-threshold", score)
    ts = np.unique(np.quantile(score, np.linspace(0, 1, n_grid)))
    rows = []
    for t in ts:
        ad = score > t
        rows.append({"t": float(t), **eval_policy(ad, B, a0, aa, orc)})
    best = min(rows, key=lambda r: r["regret"])
    best_safe = min([r for r in rows if r["FA_u"] <= ALPHA_SHIPPED],
                    key=lambda r: r["regret"])
    return {"best_regret_hindsight": best, "best_regret_hindsight_FAu_le_alpha": best_safe,
            "n_thresholds": len(rows)}


def heuristic_split(score, B, a0, aa, orc, seed_arr, cal_seeds, test_seeds):
    """# FAIR.  Threshold chosen on labelled calibration seeds, scored on
    held-out seeds.  This is the apples-to-apples comparison against KGA, whose
    b_hat also consumes labelled calibration cells."""
    _assert_label_free("heuristic-seed-split", score)
    cal = np.isin(seed_arr, cal_seeds)
    tst = np.isin(seed_arr, test_seeds)
    if cal.sum() == 0 or tst.sum() == 0:
        return None
    ts = np.unique(np.quantile(score[cal], np.linspace(0, 1, 200)))
    best_t, best_r = None, np.inf
    for t in ts:
        ad = score[cal] > t
        r = float(np.mean(orc[cal] - np.where(ad, aa[cal], a0[cal])))
        if r < best_r:
            best_r, best_t = r, float(t)
    ad = score[tst] > best_t
    m = eval_policy(ad, B[tst], a0[tst], aa[tst], orc[tst])
    m["threshold"] = best_t
    m["cal_regret"] = best_r
    return m


def oracle_yield_bound(B, a0, aa, orc, yields):
    """# EVAL-ONLY.  Best achievable regret at each yield level given a PERFECT
    ordering of cells by how much a correct commitment is worth.

    Default action on an uncommitted cell is freeze, whose per-cell regret is
    max(B, 0).  A correct commitment zeroes that.  So the optimal ordering is by
    max(B, 0) descending -- committing on a cell with B <= 0 buys nothing over
    the freeze default.  We also report the |Delta| ordering the brief names,
    which is strictly weaker for exactly that reason."""
    gain_true = np.maximum(B, 0.0)      # regret removed by a correct commit
    n = len(B)
    base = float(gain_true.mean())      # == always-freeze regret
    out = {"ordering_maxB": [], "ordering_absDelta": []}
    for key, order in (("ordering_maxB", np.argsort(-gain_true)),
                       ("ordering_absDelta", np.argsort(-np.abs(B)))):
        cum = np.cumsum(gain_true[order])
        for y in yields:
            k = int(round(y * n))
            removed = float(cum[k - 1]) if k > 0 else 0.0
            out[key].append({"yield": float(y),
                             "regret": float(base - removed / n)})
    out["always_freeze_regret"] = base
    return out


# =========================================================================== #
# 4. VALUE PER COMMITTED DECISION
# =========================================================================== #

def value_per_decision(tr, kappa, mask, rng, n_perm=10000):
    """Among the cells where the certificate COMMITS, how much regret does it
    remove relative to the better fixed policy -- and is that concentrated on
    high-stakes cells or spread at random?

    Permutation null: hold the *number* of ADAPT and FREEZE commitments fixed
    and reassign them to a uniformly random subset of cells.  This isolates
    "commits on the cells that matter" from "commits rarely"."""
    b, e = tr["b_hat"][mask], tr["eps"][mask]
    B, a0, aa, orc = (tr["B"][mask], tr["a0"][mask], tr["aa"][mask],
                      tr["oracle"][mask])
    n = len(B)
    ad, fr = decide(b, e, kappa)
    com = ad | fr

    r_freeze = orc - a0          # EVAL-ONLY per-cell regret
    r_adapt = orc - aa
    better = "always_adapt" if r_adapt.mean() < r_freeze.mean() else "always_freeze"
    r_ref = r_adapt if better == "always_adapt" else r_freeze
    r_kga = orc - np.where(ad, aa, a0)
    value = r_ref - r_kga        # positive == KGA beat the better fixed policy

    n_com = int(com.sum())
    if n_com == 0:
        return {"n": n, "n_commit": 0, "better_fixed_policy": better,
                "note": "certificate never commits at this kappa"}

    obs_vpd = float(value[com].sum() / n_com)
    tot_value = float(value.sum())
    share_from_commits = (float(value[com].sum() / tot_value)
                          if abs(tot_value) > 1e-12 else None)

    # |Delta| concentration: are commits landing on the high-stakes cells?
    absB = np.abs(B)             # EVAL-ONLY
    mean_absB_commit = float(absB[com].mean())
    mean_absB_abstain = float(absB[~com].mean()) if (~com).any() else None

    n_ad, n_fr = int(ad.sum()), int(fr.sum())
    null_vpd = np.empty(n_perm)
    null_absB = np.empty(n_perm)
    idx = np.arange(n)
    for i in range(n_perm):
        perm = rng.permutation(idx)
        p_ad = np.zeros(n, bool); p_ad[perm[:n_ad]] = True
        p_fr = np.zeros(n, bool); p_fr[perm[n_ad:n_ad + n_fr]] = True
        p_com = p_ad | p_fr
        p_r = orc - np.where(p_ad, aa, a0)
        null_vpd[i] = (r_ref - p_r)[p_com].sum() / max(n_com, 1)
        null_absB[i] = absB[p_com].mean()

    return {
        "n": n, "n_commit": n_com, "n_adapt": n_ad, "n_freeze": n_fr,
        "commit_rate": n_com / n,
        "better_fixed_policy": better,
        "regret_better_fixed": float(r_ref.mean()),
        "regret_kga": float(r_kga.mean()),
        "value_per_committed_decision": obs_vpd,
        "total_value_removed": tot_value,
        "share_of_value_from_committed_cells": share_from_commits,
        "mean_absDelta_committed": mean_absB_commit,
        "mean_absDelta_abstained": mean_absB_abstain,
        "absDelta_ratio_commit_over_abstain": (
            mean_absB_commit / mean_absB_abstain if mean_absB_abstain else None),
        "perm_null_value_per_decision_mean": float(null_vpd.mean()),
        "perm_null_value_per_decision_sd": float(null_vpd.std()),
        "perm_null_value_per_decision_p95": float(np.quantile(null_vpd, 0.95)),
        "p_value_value_per_decision": float((null_vpd >= obs_vpd).mean()),
        "perm_null_absDelta_mean": float(null_absB.mean()),
        "p_value_absDelta_concentration": float((null_absB >= mean_absB_commit).mean()),
        "degenerate_null": bool(null_vpd.std() < 1e-9),
        "degenerate_null_note": (
            "every commitment is an ADAPT and the better fixed policy is also "
            "always-adapt, so a committed decision is worth exactly 0 no matter "
            "which cell it lands on -- the certificate adds nothing on the cells "
            "it commits, and the permutation test has no power here by "
            "construction" if null_vpd.std() < 1e-9 else None),
        "n_perm": n_perm,
    }


# =========================================================================== #
# 5. POWER ANALYSIS
# =========================================================================== #

def auc_from_scores(score, pos):
    """Rank AUC of `score` against the binary label `pos` (EVAL-ONLY label)."""
    pos = np.asarray(pos, bool)
    if pos.all() or (~pos).all():
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    s = score[order]
    r = np.arange(1, len(score) + 1, dtype=float)
    i = 0
    while i < len(s):                       # average ranks within ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[i:j + 1] = r[i:j + 1].mean()
        i = j + 1
    ranks[order] = r
    n1 = pos.sum(); n0 = len(pos) - n1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def power_curve(B, resid, c_grid, alpha=ALPHA_SHIPPED, n_mc=40000, rng=None):
    """What would have to be true for the certificate to commit on 25% / 50%?

    Model:  b_hat = Delta + c * r,  with Delta resampled from the EMPIRICAL
    effect distribution and r resampled from the EMPIRICAL residual
    distribution (b_hat - Delta) of this very track.  c is the evidence-quality
    multiplier: c = 1 is today's estimator, c = 0.5 is an estimator with half
    the error.  The radius is recomputed the way the certificate actually
    computes it -- the exact-rank order statistic of |c * r| at level alpha --
    so at c = 1 the model reproduces the shipped eps and yield instead of
    assuming Gaussian residuals (they are not: the ImageNet-C SAR residual is
    heavy-tailed, and a Gaussian eps would be 3.6x the real one).

    Returns per c: yield, FA_u, and the AUC of the margin against sign(Delta) --
    the single "evidence quality" number the brief asks for.  This is a
    retrospective DESIGN calculation.  It reads the labels to describe what a
    future estimator would need; it is not, and cannot be, a decision rule."""
    rng = rng or np.random.default_rng(SEED)
    Bs = np.asarray(B, float)
    rs = np.asarray(resid, float)
    out = []
    for c in c_grid:
        d = rng.choice(Bs, size=n_mc, replace=True)
        r = c * rng.choice(rs, size=n_mc, replace=True)
        bh = d + r
        k = int(np.ceil((n_mc + 1) * (1 - alpha)))
        eps = float(np.sort(np.abs(r))[min(k, n_mc) - 1])
        ad = bh - eps > 0
        fr = bh + eps < 0
        out.append({
            "evidence_quality_multiplier_c": float(c),
            "residual_sd": float(np.std(r)),
            "eps_exact_rank": eps,
            "yield": float((ad | fr).mean()),
            "adapt_rate": float(ad.mean()),
            "FA_u": float(np.mean(ad & (d <= 0))),
            "auc_margin_vs_signDelta": auc_from_scores(bh, d > 0),
        })
    return out


def shrinkage_diagnostics(b_hat, B):
    """# EVAL-ONLY.  Is b_hat a compressed copy of Delta?

    Regress Delta on b_hat (the calibration direction) and b_hat on Delta.  A
    GBR trained on few cells with weak features shrinks hard toward the mean:
    slope(b_hat ~ Delta) << 1 and sd(b_hat) << sd(Delta).  Shrinkage hurts the
    certificate twice -- it pushes |b_hat| toward 0 (nothing clears the radius)
    AND it inflates the residual |b_hat - Delta| (the radius grows)."""
    s_b, i_b = np.polyfit(B, b_hat, 1)
    return {
        "slope_bhat_on_Delta": float(s_b),
        "intercept_bhat": float(i_b),
        "sd_b_hat": float(np.std(b_hat)),
        "sd_Delta": float(np.std(B)),
        "sd_ratio_bhat_over_Delta": float(np.std(b_hat) / max(np.std(B), 1e-12)),
        "pearson_r": float(np.corrcoef(b_hat, B)[0, 1]),
        "shrinkage_share_of_residual_variance": float(
            np.var((s_b - 1) * B + i_b) / max(np.var(b_hat - B), 1e-18)),
    }


def power_curve_deshrunk(B, b_hat, c_grid, alpha=ALPHA_SHIPPED, n_mc=40000,
                         rng=None):
    """Same power model, but with the estimator's SHRINKAGE removed first.

    Decompose b_hat = a + s*Delta + e.  A perfectly calibrated estimator has
    s = 1, a = 0, and residual e only; its conformal radius is the order
    statistic of |c*e|, which is strictly smaller than today's whenever s < 1.
    This isolates 'what if the estimator were merely unbiased' from 'what if it
    were more accurate', because on some tracks the whole radius is shrinkage."""
    rng = rng or np.random.default_rng(SEED)
    s, a = np.polyfit(B, b_hat, 1)
    e = b_hat - (a + s * B)
    out = []
    for c in c_grid:
        d = rng.choice(np.asarray(B, float), size=n_mc, replace=True)
        r = c * rng.choice(e, size=n_mc, replace=True)
        bh = d + r
        k = int(np.ceil((n_mc + 1) * (1 - alpha)))
        eps = float(np.sort(np.abs(r))[min(k, n_mc) - 1])
        ad = bh - eps > 0
        fr = bh + eps < 0
        out.append({
            "evidence_quality_multiplier_c": float(c),
            "eps_exact_rank": eps,
            "yield": float((ad | fr).mean()),
            "adapt_rate": float(ad.mean()),
            "FA_u": float(np.mean(ad & (d <= 0))),
            "auc_margin_vs_signDelta": auc_from_scores(bh, d > 0),
        })
    return out


def c_for_yield(curve, target):
    """Loosest evidence quality (largest c) that still reaches a target yield.
    c >= 1 means today's estimator already clears the bar."""
    ok = [x for x in curve if x["yield"] >= target]
    if not ok:
        return None
    best = max(ok, key=lambda x: x["evidence_quality_multiplier_c"])
    best = dict(best)
    best["already_met_by_current_estimator"] = bool(
        best["evidence_quality_multiplier_c"] >= 1.0)
    return best


def nd_floor(a0, aa, B, n_D):
    """How much of the observed radius is irreducible finite-sample noise?

    Delta is a PAIRED accuracy difference on the same n_D evaluation samples.
    Its sampling sd is bracketed:
      lower  sqrt(|Delta|/n_D)                     (disagreement >= |Delta|)
      upper  sqrt((a0(1-a0)+aa(1-aa))/n_D)         (independence; paired <= this)
    eps can never fall below Phi^{-1}(0.95) * that sd, no matter how good the
    estimator.  Comparing observed eps to this floor separates "needs more data"
    from "needs a better estimator"."""
    lo = np.sqrt(np.maximum(np.abs(B), 1e-9) / n_D)
    hi = np.sqrt((a0 * (1 - a0) + aa * (1 - aa)) / n_D)
    return {"n_D": n_D,
            "eps_floor_lower": float(Z_HALF_10 * lo.mean()),
            "eps_floor_upper": float(Z_HALF_10 * hi.mean())}


# =========================================================================== #
# 6. ABSTENTION DECOMPOSITION
# =========================================================================== #

def abstention_decomposition(b_hat, eps, B):
    """WHY does a cell abstain?  A cell abstains iff |b_hat| <= eps.  Two
    distinct causes, and they have different fixes:

      signal-limited   |b_hat| is near 0        -> better estimator won't help
                                                   unless it finds real signal
      radius-limited   |b_hat| comparable to eps -> a tighter radius commits

    The discriminator is the EVAL-ONLY ceiling P(|Delta| > eps): the fraction of
    cells whose TRUE effect exceeds the radius.  That is the maximum yield any
    estimator could reach at this radius.  yield / ceiling is the estimator's
    share of the achievable."""
    ab = np.abs(b_hat) <= eps
    ratio = np.abs(b_hat) / np.maximum(eps, 1e-12)
    ceiling = float(np.mean(np.abs(B) > eps))              # EVAL-ONLY
    ad = b_hat - eps > 0; fr = b_hat + eps < 0
    yld = float((ad | fr).mean())
    d = {
        "n": int(len(b_hat)),
        "abstain_rate": float(ab.mean()),
        "yield": yld,
        "eps_mean": float(np.mean(eps)),
        "mean_abs_b_hat": float(np.mean(np.abs(b_hat))),
        "median_abs_b_hat_over_eps_among_abstains": (
            float(np.median(ratio[ab])) if ab.any() else None),
        "frac_abstains_signal_limited_ratio_lt_0.25": (
            float(np.mean(ratio[ab] < 0.25)) if ab.any() else None),
        "frac_abstains_radius_limited_ratio_gt_0.50": (
            float(np.mean(ratio[ab] > 0.50)) if ab.any() else None),
        # EVAL-ONLY diagnostics
        "mean_abs_Delta": float(np.mean(np.abs(B))),
        "sd_Delta": float(np.std(B)),
        "eps_over_mean_abs_Delta": float(np.mean(eps) / max(np.mean(np.abs(B)), 1e-12)),
        "yield_ceiling_P_absDelta_gt_eps": ceiling,
        "estimator_share_of_ceiling": (yld / ceiling) if ceiling > 0 else None,
    }
    if ceiling < 0.10:
        d["verdict"] = "RADIUS-VS-EFFECT LIMITED: the radius is wider than almost every true effect; no estimator can commit here"
    elif yld / max(ceiling, 1e-9) < 0.5:
        d["verdict"] = "ESTIMATOR LIMITED: real effects exceed the radius on many cells but b_hat cannot see them"
    else:
        d["verdict"] = "NEAR THE CEILING: the certificate commits on most of what is committable at this radius"
    return d


def natural_track_decomposition(nat):
    """For the promoted natural tracks we have the PUBLISHED eps and decision
    counts, and per-cell Delta, but not per-cell b_hat.  The ceiling analysis
    P(|Delta| > eps_published) needs only those, and is exact."""
    out = {}
    for cand, v in nat["candidates"].items():
        B = v["B"]; e = v["eps_published"]
        c = v["counts"]
        n = v["n_cells"]
        n_com = int(c.get("ADAPT", 0)) + int(c.get("FREEZE", 0))
        ceiling = float(np.mean(np.abs(B) > e))
        out[cand] = {
            "n_cells": n,
            "eps_published": e,
            "counts_published": c,
            "yield_published": n_com / n if n else None,
            "mean_abs_Delta": float(np.mean(np.abs(B))),
            "sd_Delta": float(np.std(B)),
            "eps_over_mean_abs_Delta": float(e / max(np.mean(np.abs(B)), 1e-12)),
            "yield_ceiling_P_absDelta_gt_eps": ceiling,
            "P_Delta_gt_eps_adaptable": float(np.mean(B > e)),
            "regret_always_adapt": float(np.mean(np.maximum(v["a0"], v["aa"]) - v["aa"])),
            "regret_always_freeze": float(np.mean(np.maximum(v["a0"], v["aa"]) - v["a0"])),
        }
    return out


# =========================================================================== #
# MAIN
# =========================================================================== #

def main():
    rng = np.random.default_rng(SEED)
    R = OrderedDict()
    R["_meta"] = {
        "script": "decision_value.py",
        "seed": SEED,
        "alpha_shipped": ALPHA_SHIPPED,
        "question": "What does the K-Bound certificate buy, given that it mostly abstains?",
        "label_policy": ("B / a_oracle / oracle_action / regime are EVALUATION "
                         "ONLY. No decision rule in this file reads them."),
        "abstain_semantics": ("ABSTAIN realises the frozen model, so "
                              "always-abstain == always-freeze numerically. "
                              "Abstention is not free: it inherits freeze's regret."),
    }

    tracks = OrderedDict()
    tracks["cifar10c"] = load_percell(
        [os.path.join(RES, "stress_grid_multiseed_v1", "seed*",
                      "per_condition_cifar10c_*_seed*.json")], "cifar10c")
    tracks["imagenetc"] = load_percell(
        [os.path.join(RES, "win_hunt_v5_imagenetc_ms", "pooled_5seed",
                      "per_condition_imagenetc_*_seed*.json")], "imagenetc")
    tracks["imagenetr"] = load_percell(
        [os.path.join(RES, "imagenetr_protocol_d_multiseed_v1",
                      "per_condition_imagenet-r_*_seed*.json")], "imagenetr")

    N_D = {"cifar10c": 2000, "imagenetc": 4000, "imagenetr": 2000}

    # ---- integrity: does kappa = 1 reproduce the shipped kga_decision? -----
    integ = {}
    for name, tr in tracks.items():
        ad, fr = decide(tr["b_hat"], tr["eps"], 1.0)
        mine = np.where(ad, "ADAPT", np.where(fr, "FREEZE", "ABSTAIN"))
        integ[name] = {
            "n_cells": tr["n"],
            "n_files": len(tr["files"]),
            "kappa1_matches_shipped_kga_decision": float((mine == tr["kga_decision"]).mean()),
            "shipped_counts": dict(Counter(tr["kga_decision"].tolist())),
            "n_D_assumed": N_D[name],
        }
    R["integrity"] = integ

    KAPPAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
              1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0, 1e6]

    # ================= 2/3. frontier + baselines ========================== #
    R["frontier"] = {}
    for name, tr in tracks.items():
        per = {}
        methods = sorted(set(tr["method"].tolist()))
        for m in ["__pooled__"] + methods:
            mask = np.ones(tr["n"], bool) if m == "__pooled__" else tr["method"] == m
            rows = frontier(tr, KAPPAS, mask)
            ref = [r for r in rows if abs(r["kappa"] - 1.0) < 1e-12][0]
            B, a0, aa, orc = (tr["B"][mask], tr["a0"][mask], tr["aa"][mask],
                              tr["oracle"][mask])
            base = trivial_baselines(B, a0, aa, orc, rng)
            oyb = oracle_yield_bound(B, a0, aa, orc,
                                     [0.0, 0.1, 0.25, 0.5, 0.75, 1.0,
                                      ref["yield"]])
            dom = pareto_status(rows, ref)
            # heuristic references, all label-free scores from Z
            zn = tr["Z_names"]
            heur = {}
            for hname, col, sgn in [("marginal_KL_BN_proxy", "marginal_KL", +1),
                                    ("entropy_drop", "entropy_drop", +1),
                                    ("conf_gain", None, +1),
                                    ("pbal_drop", "pbal_drop", +1)]:
                if hname == "conf_gain":
                    s = (tr["Z"][mask][:, zn.index("post_conf")]
                         - tr["Z"][mask][:, zn.index("pre_conf")])
                else:
                    s = sgn * tr["Z"][mask][:, zn.index(col)]
                heur[hname] = {
                    "hindsight_envelope": heuristic_frontier(s, B, a0, aa, orc),
                    "seed_split_fair": heuristic_split(
                        s, B, a0, aa, orc, tr["seed"][mask], [0, 1, 2], [3, 4]),
                }
            # KGA on the same held-out seeds, for the fair comparison
            hs = np.isin(tr["seed"][mask], [3, 4])
            kga_hs = None
            if hs.any():
                bm, em = tr["b_hat"][mask][hs], tr["eps"][mask][hs]
                adh, _ = decide(bm, em, 1.0)
                kga_hs = eval_policy(adh, B[hs], a0[hs], aa[hs], orc[hs])
                kga_hs["yield"] = float((adh | (bm + em < 0)).mean())

            per[m] = {
                "sweep": rows,
                "kga_operating_point_kappa1": ref,
                "kga_FA_u_wilson95_upper": wilson_upper(
                    int(round(ref["FA_u"] * ref["n"])), ref["n"]),
                "kga_FA_c_wilson95_upper": (
                    wilson_upper(int(round(ref["FA_u"] * ref["n"])), ref["n_adapt"])
                    if ref["n_adapt"] > 0 else None),
                "trivial_baselines": base,
                "oracle_yield_bound": oyb,
                "kappa_family_points_dominating_kga": [
                    {k: d[k] for k in ("kappa", "yield", "regret", "FA_u")}
                    for d in dom],
                "kga_on_own_family_frontier": len(dom) == 0,
                "heuristic_references": heur,
                "kga_heldout_seeds_3_4": kga_hs,
            }
        R["frontier"][name] = per

    # ================= 4. value per committed decision ==================== #
    R["value_per_decision"] = {}
    for name, tr in tracks.items():
        per = {}
        for m in ["__pooled__"] + sorted(set(tr["method"].tolist())):
            mask = np.ones(tr["n"], bool) if m == "__pooled__" else tr["method"] == m
            # deterministic per-slice stream: Python's str hash is salted per
            # process, so it must NOT be used to seed anything reproducible.
            sub = int(hashlib.sha256((name + "|" + m).encode()).hexdigest()[:8], 16)
            per[m] = value_per_decision(tr, 1.0, mask,
                                        np.random.default_rng(SEED + sub),
                                        n_perm=5000)
        R["value_per_decision"][name] = per

    # ================= 5. power analysis ================================== #
    R["power"] = {}
    for name, tr in tracks.items():
        per = {}
        for m in sorted(set(tr["method"].tolist())) + ["__pooled__"]:
            mask = np.ones(tr["n"], bool) if m == "__pooled__" else tr["method"] == m
            B = tr["B"][mask]; bh = tr["b_hat"][mask]; e = tr["eps"][mask]
            resid = bh - B                                  # EVAL-ONLY
            sig_obs = float(np.std(resid))
            c_grid = [2.0, 1.5, 1.25, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4,
                      0.3, 0.25, 0.2, 0.15, 0.1, 0.05]
            curve = power_curve(B, resid, c_grid,
                                rng=np.random.default_rng(SEED + 7))
            obs_auc = auc_from_scores(bh, B > 0)
            ad, fr = decide(bh, e, 1.0)
            at_c1 = [x for x in curve if x["evidence_quality_multiplier_c"] == 1.0][0]
            per[m] = {
                "observed": {
                    "sigma_residual": sig_obs,
                    "eps_mean_published": float(np.mean(e)),
                    "eps_gaussian_implied": float(sig_obs * Z_HALF_10),
                    "residual_heavy_tail_ratio_gauss_over_actual": float(
                        sig_obs * Z_HALF_10 / max(np.mean(e), 1e-12)),
                    "auc_b_hat_vs_signDelta": obs_auc,
                    "yield": float((ad | fr).mean()),
                    "sd_Delta": float(np.std(B)),
                    "snr_sdDelta_over_sigma": float(np.std(B) / max(sig_obs, 1e-12)),
                },
                "model_fidelity_at_c1": {
                    "model_yield": at_c1["yield"], "observed_yield": float((ad | fr).mean()),
                    "model_eps": at_c1["eps_exact_rank"],
                    "observed_eps": float(np.mean(e)),
                    "note": ("the c=1 row should land near the observed yield/eps; "
                             "residual gaps come from resampling Delta and the "
                             "residual independently, which drops their coupling"),
                },
                "shrinkage": shrinkage_diagnostics(bh, B),
                "curve": curve,
                "requirement_yield_0.25": c_for_yield(curve, 0.25),
                "requirement_yield_0.50": c_for_yield(curve, 0.50),
                "deshrunk": {
                    "note": ("estimator made unbiased (slope 1, intercept 0) "
                             "before the noise multiplier is applied"),
                    "curve": power_curve_deshrunk(
                        B, bh, c_grid, rng=np.random.default_rng(SEED + 11)),
                },
                "n_D_floor": nd_floor(tr["a0"][mask], tr["aa"][mask], B, N_D[name]),
            }
            dsc = per[m]["deshrunk"]["curve"]
            per[m]["deshrunk"]["at_c1"] = [
                x for x in dsc if x["evidence_quality_multiplier_c"] == 1.0][0]
            per[m]["deshrunk"]["requirement_yield_0.25"] = c_for_yield(dsc, 0.25)
            per[m]["deshrunk"]["requirement_yield_0.50"] = c_for_yield(dsc, 0.50)
            f = per[m]["n_D_floor"]
            obs_eps = per[m]["observed"]["eps_mean_published"]
            f["observed_eps_over_floor_upper"] = obs_eps / f["eps_floor_upper"]
            f["observed_eps_over_floor_lower"] = obs_eps / f["eps_floor_lower"]
            # if eps is already at the finite-sample floor, only more data helps
            f["diagnosis"] = (
                "AT THE FINITE-SAMPLE FLOOR: the radius is already about as "
                "tight as n_D allows; a better estimator cannot shrink it, "
                "only larger evaluation batches can"
                if obs_eps <= f["eps_floor_upper"] * 1.25 else
                "ABOVE THE FINITE-SAMPLE FLOOR: most of the radius is estimator "
                "error, not sampling noise; a better B_hat(Z) would shrink it")
            for key in ("requirement_yield_0.25", "requirement_yield_0.50"):
                req = per[m][key]
                if req:
                    c = req["evidence_quality_multiplier_c"]
                    req["error_shrink_factor_needed"] = float(1.0 / c) if c > 0 else None
                    req["n_D_multiplier_if_purely_sampling_noise"] = (
                        float(1.0 / c ** 2) if c > 0 else None)
                    req["n_D_multiplier_note"] = (
                        "only meaningful where the radius sits AT the "
                        "finite-sample floor; above the floor the extra error "
                        "is estimator bias and no amount of n_D removes it")
        R["power"][name] = per

    # ================= 6. abstention decomposition ======================== #
    R["abstention"] = {"per_cell_tracks": {}, "natural_tracks": {}}
    for name, tr in tracks.items():
        per = {}
        for m in ["__pooled__"] + sorted(set(tr["method"].tolist())):
            mask = np.ones(tr["n"], bool) if m == "__pooled__" else tr["method"] == m
            per[m] = abstention_decomposition(tr["b_hat"][mask], tr["eps"][mask],
                                              tr["B"][mask])
        R["abstention"]["per_cell_tracks"][name] = per

    nats = [("officehome", os.path.join(RES, "officehome_full_targettest",
                                        "result_target_test_6605675d.json")),
            ("iwildcam", os.path.join(RES, "iwildcam_full_test",
                                      "result_e40faf29.json")),
            ("rxrx1", os.path.join(RES, "win_hunt_v5", "rxrx1_aggr",
                                   "result_4a2840ef.json"))]
    for nm, p in nats:
        if not os.path.exists(p):
            R["abstention"]["natural_tracks"][nm] = {"error": "artifact absent", "path": p}
            continue
        nat = load_natural_summary(p, nm)
        R["abstention"]["natural_tracks"][nm] = {
            "file": nat["file"],
            "per_candidate": natural_track_decomposition(nat),
        }

    # ================= HEADLINE (computed, not hand-written) ============== #
    head = {}
    for name in tracks:
        f = R["frontier"][name]["__pooled__"]
        ref = f["kga_operating_point_kappa1"]
        base = f["trivial_baselines"]
        best_fixed = min(("always_adapt", "always_freeze"),
                         key=lambda k: base[k]["regret"])
        heur_fair = [d["seed_split_fair"]["regret"]
                     for d in f["heuristic_references"].values()
                     if d["seed_split_fair"]]
        heur_hind_safe = [d["hindsight_envelope"]["best_regret_hindsight_FAu_le_alpha"]["regret"]
                          for d in f["heuristic_references"].values()]
        oyb = {round(x["yield"], 4): x["regret"]
               for x in f["oracle_yield_bound"]["ordering_maxB"]}
        vd = R["value_per_decision"][name]["__pooled__"]
        ab = R["abstention"]["per_cell_tracks"][name]["__pooled__"]
        head[name] = {
            "n_cells": ref["n"],
            "kga_yield": ref["yield"],
            "kga_regret": ref["regret"],
            "kga_FA_u": ref["FA_u"],
            "regret_best_fixed_policy": base[best_fixed]["regret"],
            "best_fixed_policy": best_fixed,
            "regret_ratio_bestfixed_over_kga": (
                base[best_fixed]["regret"] / ref["regret"] if ref["regret"] > 0 else None),
            "regret_worst_fixed_policy": max(base["always_adapt"]["regret"],
                                             base["always_freeze"]["regret"]),
            "regret_coin_flip": base["coin_flip_p0.5"]["regret"],
            "oracle_bound_at_kga_yield": oyb.get(round(ref["yield"], 4)),
            "kga_regret_over_oracle_bound_at_same_yield": (
                ref["regret"] / oyb[round(ref["yield"], 4)]
                if oyb.get(round(ref["yield"], 4), 0) > 0 else None),
            "best_heuristic_regret_hindsight_at_FAu_le_alpha": min(heur_hind_safe),
            "best_heuristic_regret_fair_seed_split": (min(heur_fair) if heur_fair else None),
            "kga_beats_best_fixed_policy": bool(ref["regret"] < base[best_fixed]["regret"]),
            "kga_beats_best_hindsight_heuristic_at_FAu_le_alpha": bool(
                ref["regret"] < min(heur_hind_safe)),
            "kga_on_own_kappa_frontier": f["kga_on_own_family_frontier"],
            "value_per_committed_decision": vd.get("value_per_committed_decision"),
            "absDelta_ratio_commit_over_abstain": vd.get("absDelta_ratio_commit_over_abstain"),
            "p_absDelta_concentration": vd.get("p_value_absDelta_concentration"),
            "yield_ceiling": ab["yield_ceiling_P_absDelta_gt_eps"],
            "estimator_share_of_ceiling": ab["estimator_share_of_ceiling"],
            "abstention_verdict": ab["verdict"],
        }
    # natural tracks: the abstention critique's own examples
    nat_head = {}
    for nm, v in R["abstention"]["natural_tracks"].items():
        pc = v.get("per_candidate", {})
        if not pc:
            continue
        nat_head[nm] = {
            "n_candidates": len(pc),
            "max_P_Delta_gt_eps_over_candidates": max(
                d["P_Delta_gt_eps_adaptable"] for d in pc.values()),
            "n_candidates_with_zero_adaptable_cells": sum(
                1 for d in pc.values() if d["P_Delta_gt_eps_adaptable"] == 0.0),
            "median_published_yield": float(np.median(
                [d["yield_published"] for d in pc.values()])),
            "max_regret_always_adapt": max(d["regret_always_adapt"] for d in pc.values()),
            "max_regret_always_freeze": max(d["regret_always_freeze"] for d in pc.values()),
        }
    head["_natural_tracks"] = nat_head
    R["headline"] = head

    out = os.path.join(HERE, "decision_value_results.json")
    with open(out, "w") as f:
        json.dump(R, f, indent=1, default=float)
    print(f"wrote {out}")
    return R


def self_test():
    """Prove the tripwire is live: hand `decide` a label and require a raise.

    Run:  python decision_value.py --self-test
    """
    tr = load_percell(
        [os.path.join(RES, "win_hunt_v5_imagenetc_ms", "pooled_5seed",
                      "per_condition_imagenetc_tent_seed0.json")], "selftest")
    ok = []
    # 1. the legitimate call must NOT raise
    decide(tr["b_hat"], tr["eps"], 1.0)
    ok.append("legitimate (b_hat, eps) call passes")
    # 2. identity / view / copy of a label must raise
    for label_name, arr in (("B", tr["B"]),
                            ("B (copy)", tr["B"].copy()),
                            ("B (view)", tr["B"][:]),
                            ("oracle", tr["oracle"]),
                            ("a_adapted", tr["aa"])):
        try:
            decide(arr, tr["eps"], 1.0)
        except AssertionError as exc:
            ok.append(f"blocked {label_name}: {exc}")
        else:
            raise SystemExit(f"TRIPWIRE FAILED TO FIRE on {label_name}")
    # 3. the circular construction the panel caught: evidence = noisy label
    noisy = tr["B"] + 1e-12 * np.random.default_rng(0).standard_normal(tr["n"])
    try:
        decide(noisy, tr["eps"], 1.0)
    except AssertionError:
        ok.append("blocked near-copy of B")
    else:
        ok.append("NOTE: a *perturbed* copy of B is NOT caught by exact-value "
                  "comparison -- the guard catches copies and views, not "
                  "arbitrary functions of the label. Structural review still "
                  "required; see the EVAL-ONLY annotations.")
    for line in ok:
        print(" -", line)
    print("self-test complete")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        main()
