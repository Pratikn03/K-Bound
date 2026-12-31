#!/usr/bin/env python3
"""
beta_sweep.py -- the beta-sweep frontier test for thm:headline (fix-queue item 14).

WHAT IS BEING TESTED
--------------------
thm:headline states the *population* rule

    ADAPT  iff  M >  beta
    FREEZE iff  M < -beta
    ABSTAIN     otherwise

is the pointwise-maximal sound certificate on the declared drift class
C_beta = {|gamma| <= beta}, where sign(Delta) = sign(M + gamma) is an identity
(gamma := Delta - M, Lemma lem:reduction, and the paper itself notes this
decomposition is definitional).

Because the decomposition is an identity, the *empirical content* of the
theorem is exactly two claims:

  (C1) the label-free margin M carries usable sign information about Delta;
  (C2) a drift budget beta declared from dev/source-like data actually bounds
       |gamma| on the deployment cells.

If (C2) fails, sufficiency (clause ii) is vacuous in practice: the frontier
does not operationalize.  This script measures both, on real K-Bound artifacts.

Run:  python3 beta_sweep.py
Out:  beta_sweep_results.json
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as F  # noqa: E402

SEED = 20260726
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "beta_sweep_results.json")

BETA_GRID = [0.0, 0.02, 0.05, 0.10, 0.20]
FINE_GRID = [round(x, 4) for x in np.arange(0.0, 0.3001, 0.005)]
N_BOOT = 1000

ESTIMATORS = ["M_doc", "M_atc4", "M_gbm"]
HEADLINE_EST = "M_atc4"
HEADLINE_SPLIT = "loco"


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------
def is_source_like(c: F.Cell) -> bool:
    """Cells a deployer would treat as dev/validation: mildest severity and the
    least aggressive adaptation setting available in the grid.  Never a target
    cell for the source-like split."""
    if c.dataset == "cifar10c":
        return c.severity == "s1" and c.strength == "mild"
    # imagenetc: every cell is 'aggressive', so mildest severity is all we have
    return c.severity == "s1"


SPLITS = {
    "loco": dict(kind="crossfit", fold=lambda c: c.corruption,
                 doc="leave-one-corruption-family-out cross-fit; every cell scored "
                     "by a model that never saw its corruption family"),
    "loso": dict(kind="crossfit", fold=lambda c: c.seed,
                 doc="leave-one-seed-out cross-fit"),
    "srclike": dict(kind="holdout", calib=is_source_like,
                    doc="fit on source-like cells only (mildest severity / mild "
                        "strength), score the complement"),
    "shipped": dict(kind="shipped",
                    doc="M := the shipped b_hat (leave-one-cell-out GBM on Z, the "
                        "SAME estimator and SAME calibration protocol the empirical "
                        "rule uses). Not a source-only calibration -- included so the "
                        "frontier vs. interval head-to-head holds the evidence "
                        "channel fixed and isolates the RULE FORM. This is the "
                        "frontier's best case."),
}


def matched_yield(Mt, dt, ref_ev, fine_grid):
    """Compare the population rule to the empirical rule at MATCHED decision
    yield: find the beta whose yield is closest to the empirical rule's."""
    best, bb = None, None
    for b in fine_grid:
        ev = F.evaluate(F.population_rule(Mt, b), dt)
        gap = abs(ev["yield_"] - ref_ev["yield_"])
        if best is None or gap < best:
            best, bb = gap, (b, ev)
    b, ev = bb
    return dict(
        beta_at_matched_yield=b, yield_gap=best,
        population=dict(yield_=ev["yield_"], regret=ev["regret"], FA_u=ev["FA_u"],
                        FA_c=ev["FA_c"], commit_acc=ev["commit_acc"]),
        empirical=dict(yield_=ref_ev["yield_"], regret=ref_ev["regret"],
                       FA_u=ref_ev["FA_u"], FA_c=ref_ev["FA_c"],
                       commit_acc=ref_ev["commit_acc"]),
        regret_ratio_pop_over_emp=(ev["regret"] / ref_ev["regret"]
                                   if ref_ev["regret"] > 0 else float("inf")),
    )


# ---------------------------------------------------------------------------
def m_quality(M, delta, mask):
    """Honest report card for the evidence channel itself."""
    m, d = M[mask], delta[mask]
    ok = np.isfinite(m)
    m, d = m[ok], d[ok]
    pos = d > 0
    a = F.auc(m, pos)
    # calibration of M as an estimate of Delta
    A = np.column_stack([np.ones_like(m), m])
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    pred = A @ coef
    ss_res = float(((d - pred) ** 2).sum())
    ss_tot = float(((d - d.mean()) ** 2).sum())
    resid = d - m                                  # gamma := Delta - M
    from scipy.stats import spearmanr
    return dict(
        n=int(len(m)),
        auc_vs_sign_delta=a,
        spearman=float(spearmanr(m, d).statistic),
        sign_agreement=float(np.mean(np.sign(m) == np.sign(d))),
        base_rate_delta_pos=float(pos.mean()),
        calib_intercept=float(coef[0]), calib_slope=float(coef[1]),
        calib_R2=float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        gamma_mean=float(resid.mean()), gamma_sd=float(resid.std()),
        gamma_absq50=float(np.quantile(np.abs(resid), 0.50)),
        gamma_absq90=float(np.quantile(np.abs(resid), 0.90)),
        gamma_absq95=float(np.quantile(np.abs(resid), 0.95)),
        gamma_absmax=float(np.abs(resid).max()),
        M_sd=float(m.std()), M_absq90=float(np.quantile(np.abs(m), 0.90)),
    )


def derive_beta(M, delta, dev_mask):
    """beta declared from historical dev-to-deployment gaps.

    The deployer has labeled dev/source-like conditions.  On those cells the
    realized drift is gamma = Delta - M with M computed out-of-fold (a dev cell
    never sees its own label).  beta_hat is a high quantile of |gamma| there.
    No target cell is used.
    """
    m, d = M[dev_mask], delta[dev_mask]
    ok = np.isfinite(m)
    g = np.abs(d[ok] - m[ok])
    return dict(
        n_dev=int(ok.sum()),
        beta_hat_q90=float(np.quantile(g, 0.90)),
        beta_hat_q95=float(np.quantile(g, 0.95)),
        beta_hat_q50=float(np.quantile(g, 0.50)),
        beta_hat_max=float(g.max()),
        alt_sd_of_dev_benefit=float(np.std(d[ok])),
        alt_iqr_of_dev_benefit=float(np.subtract(*np.percentile(d[ok], [75, 25]))),
    )


def drift_validity(M, delta, tgt_mask, beta):
    """Does the declared class C_beta actually hold on the deployment cells?"""
    m, d = M[tgt_mask], delta[tgt_mask]
    ok = np.isfinite(m)
    g = np.abs(d[ok] - m[ok])
    return dict(
        coverage_of_declared_class=float(np.mean(g <= beta)),
        gamma_absq90_target=float(np.quantile(g, 0.90)),
        gamma_absq95_target=float(np.quantile(g, 0.95)),
        gamma_absmax_target=float(g.max()),
    )


def crux(M, delta, beta):
    """The soundness crux: outside the band, is the committed sign right?
    Inside the band, is the sign genuinely ambiguous?"""
    ok = np.isfinite(M)
    m, d = M[ok], delta[ok]
    out = np.abs(m) > beta
    inb = ~out
    res = {"beta": beta, "n": int(len(m))}

    k_match = int(np.sum(np.sign(m[out]) == np.sign(d[out])))
    n_out = int(out.sum())
    res["outside_band"] = dict(
        n=n_out,
        frac_of_cells=float(n_out / len(m)),
        sign_match=k_match,
        sign_match_rate=float(k_match / n_out) if n_out else float("nan"),
        sign_match_ci=F.clopper_pearson(k_match, n_out),
        mean_abs_delta=float(np.abs(d[out]).mean()) if n_out else float("nan"),
        mean_abs_delta_when_wrong=float(np.abs(d[out][np.sign(m[out]) != np.sign(d[out])]).mean())
        if n_out - k_match > 0 else 0.0,
    )
    n_in = int(inb.sum())
    res["inside_band"] = dict(
        n=n_in,
        frac_of_cells=float(n_in / len(m)),
        frac_delta_pos=float(np.mean(d[inb] > 0)) if n_in else float("nan"),
        mean_abs_delta=float(np.abs(d[inb]).mean()) if n_in else float("nan"),
        median_abs_delta=float(np.median(np.abs(d[inb]))) if n_in else float("nan"),
        frac_abs_delta_gt_0p02=float(np.mean(np.abs(d[inb]) > 0.02)) if n_in else float("nan"),
        auc_of_M_within_band=F.auc(m[inb], d[inb] > 0) if n_in else float("nan"),
        sign_agreement_within_band=float(np.mean(np.sign(m[inb]) == np.sign(d[inb])))
        if n_in else float("nan"),
    )
    # 2x2 confusion: {committed, abstained} x {sign(M) right, wrong}
    res["confusion_2x2"] = dict(
        committed_correct=k_match,
        committed_wrong=n_out - k_match,
        abstained_M_sign_would_be_correct=int(np.sum(np.sign(m[inb]) == np.sign(d[inb]))),
        abstained_M_sign_would_be_wrong=int(np.sum(np.sign(m[inb]) != np.sign(d[inb]))),
    )
    return res


def beta_sound_min(M, delta):
    """Smallest beta for which the population rule makes ZERO sign errors.
    A commit at cell i is wrong iff |M_i| > beta and sign(M_i) != sign(Delta_i);
    so the smallest sound beta is max{|M_i| : sign mismatch}."""
    ok = np.isfinite(M)
    m, d = M[ok], delta[ok]
    bad = np.sign(m) != np.sign(d)
    if not bad.any():
        return dict(beta_sound_min=0.0, yield_at_beta_sound_min=1.0)
    b = float(np.abs(m[bad]).max())
    y = float(np.mean(np.abs(m) > b))
    return dict(beta_sound_min=b, yield_at_beta_sound_min=y)


# ---------------------------------------------------------------------------
def run_dataset(ds: str, results: dict):
    cells = F.load_cells(ds)
    delta = np.array([c.delta for c in cells])
    # sanity: our oracle == the recorded oracle_action
    rec_or = np.array([c.labels["oracle_action"] for c in cells])
    mine = np.where(delta > 0, "ADAPT", "FREEZE")
    results.setdefault("sanity", {})[ds] = dict(
        n_cells=len(cells),
        oracle_action_mismatch=int(np.sum(rec_or != mine)),
        n_conditions=len(set(c.condition for c in cells)),
        n_corruption_families=len(set(c.corruption for c in cells)),
        n_severities=len(set(c.severity for c in cells)),
        frac_delta_pos=float(np.mean(delta > 0)),
        mean_abs_delta=float(np.abs(delta).mean()),
    )

    cond_id = np.array([c.condition for c in cells])
    fam_id = np.array([c.corruption for c in cells])
    sev_id = np.array([c.severity for c in cells])
    meth = np.array([c.method for c in cells])
    seed_a = np.array([c.seed for c in cells])
    dev_mask = np.array([is_source_like(c) for c in cells])

    for split_name, sp in SPLITS.items():
        if sp["kind"] == "crossfit":
            fold = sp["fold"]
        ests = ["M_bhat"] if sp["kind"] == "shipped" else ESTIMATORS
        for est in ests:
            t0 = time.time()
            if sp["kind"] == "shipped":
                M = np.array([c.b_hat for c in cells])
                info = {"folds": ["shipped leave-one-cell-out"]}
                tgt = np.isfinite(M)
                bdev = dev_mask & np.isfinite(M)
            elif sp["kind"] == "crossfit":
                M, info = F.crossfit_M(cells, fold, est, seed=SEED % 2**31)
                tgt = np.isfinite(M)
                # beta is derived from the source-like subset of the OOF cells
                bdev = dev_mask & np.isfinite(M)
            else:
                M, tgt, info = F.holdout_M(cells, sp["calib"], est, seed=SEED % 2**31)
                bdev = dev_mask & np.isfinite(M)
                tgt = tgt & np.isfinite(M)

            key = f"{ds}|{split_name}|{est}"
            bd = derive_beta(M, delta, bdev)
            results["M_quality"][key] = dict(
                split_doc=sp["doc"], fit_info={k: v for k, v in info.items() if k != "n_per_fold"},
                on_target_cells=m_quality(M, delta, tgt),
                on_dev_cells=m_quality(M, delta, bdev),
                per_method={
                    m: m_quality(M, delta, tgt & (meth == m)) for m in np.unique(meth)
                },
            )
            results["beta_derivation"][key] = bd

            betas = sorted(set(BETA_GRID + [round(bd["beta_hat_q90"], 6),
                                            round(bd["beta_hat_q95"], 6)]))
            results["beta_grid_used"][key] = dict(
                grid=betas,
                beta_hat_q90=bd["beta_hat_q90"], beta_hat_q95=bd["beta_hat_q95"],
            )

            Mt, dt = M[tgt], delta[tgt]
            results["beta_sound_min"][key] = beta_sound_min(Mt, dt)

            # ---- crux + sweep, pooled over methods and seeds -------------
            results["crux"][key] = [crux(Mt, dt, b) for b in betas]
            results["drift_validity"][key] = {
                str(b): drift_validity(M, delta, tgt, b) for b in betas
            }

            rows = []
            for b in betas:
                acts = F.population_rule(Mt, b)
                ev = F.evaluate(acts, dt)
                ev.update(rule=f"population(beta={b:.4g})", beta=b,
                          is_derived_beta=bool(abs(b - bd["beta_hat_q90"]) < 1e-9
                                               or abs(b - bd["beta_hat_q95"]) < 1e-9))
                rows.append(ev)

            # reference rules on the SAME target cells
            ref_cells = [c for c, t in zip(cells, tgt) if t]
            for name, acts in [
                ("empirical(b_hat +/- eps)", F.empirical_rule(ref_cells)),
                ("always_adapt", F.const_rule(len(dt), "ADAPT")),
                ("always_freeze", F.const_rule(len(dt), "FREEZE")),
                ("oracle", np.where(dt > 0, "ADAPT", "FREEZE").astype(object)),
            ]:
                ev = F.evaluate(np.asarray(acts, dtype=object), dt)
                ev.update(rule=name, beta=None, is_derived_beta=False)
                rows.append(ev)
            results["sweep"][key] = rows

            emp_ev = F.evaluate(np.asarray(F.empirical_rule(ref_cells), dtype=object), dt)
            results["matched_yield"][key] = matched_yield(Mt, dt, emp_ev, FINE_GRID)
            results["dominance"][key] = dict(
                any_beta_matches_empirical=bool(any(
                    r["regret"] <= emp_ev["regret"] and r["yield_"] >= emp_ev["yield_"]
                    for r in rows if r["rule"].startswith("population")
                )),
                any_beta_beats_empirical_regret=bool(any(
                    r["regret"] < emp_ev["regret"]
                    for r in rows if r["rule"].startswith("population")
                )),
                best_population_regret=float(min(
                    r["regret"] for r in rows if r["rule"].startswith("population"))),
                empirical_regret=float(emp_ev["regret"]),
                always_adapt_regret=float(F.evaluate(F.const_rule(len(dt), "ADAPT"), dt)["regret"]),
            )

            # ---- cluster-robust intervals on the headline quantities -----
            if split_name in (HEADLINE_SPLIT, "shipped") or est == HEADLINE_EST:
                cl = {
                    "condition": cond_id[tgt],
                    "corruption_family": fam_id[tgt],
                    "severity": sev_id[tgt],
                }
                cb = {}
                for b in betas:
                    acts = F.population_rule(Mt, b)
                    cb[str(b)] = {
                        cname: F.cluster_bootstrap_multi(acts, dt, cids,
                                                         n_boot=N_BOOT, seed=SEED)
                        for cname, cids in cl.items()
                    }
                eacts = np.asarray(F.empirical_rule(ref_cells), dtype=object)
                cb["empirical"] = {
                    cname: F.cluster_bootstrap_multi(eacts, dt, cids,
                                                     n_boot=N_BOOT, seed=SEED)
                    for cname, cids in cl.items()
                }
                results["cluster_ci"][key] = cb

            # ---- per (method, seed) reproducibility table ----------------
            ps = []
            for m in np.unique(meth):
                for s in np.unique(seed_a):
                    sel = tgt & (meth == m) & (seed_a == s)
                    if sel.sum() == 0:
                        continue
                    Ms, ds_ = M[sel], delta[sel]
                    ref_sub = [c for c, t in zip(cells, sel) if t]
                    for b in betas:
                        ev = F.evaluate(F.population_rule(Ms, b), ds_)
                        ps.append(dict(method=m, seed=int(s), beta=b, rule="population",
                                       **{k: ev[k] for k in ("n", "yield_", "regret",
                                                             "FA_u", "FA_c", "commit_acc")}))
                    ev = F.evaluate(F.empirical_rule(ref_sub), ds_)
                    ps.append(dict(method=m, seed=int(s), beta=None, rule="empirical",
                                   **{k: ev[k] for k in ("n", "yield_", "regret",
                                                         "FA_u", "FA_c", "commit_acc")}))
            results["per_method_seed"][key] = ps

            # ---- fine sensitivity curve ---------------------------------
            results["sensitivity_curve"][key] = [
                dict(beta=b, **{k: F.evaluate(F.population_rule(Mt, b), dt)[k]
                                for k in ("yield_", "regret", "FA_u", "commit_acc")})
                for b in FINE_GRID
            ]
            print(f"  {key}: n_target={int(tgt.sum())} "
                  f"AUC={results['M_quality'][key]['on_target_cells']['auc_vs_sign_delta']:.3f} "
                  f"beta_hat={bd['beta_hat_q90']:.4f} "
                  f"({time.time()-t0:.1f}s)", flush=True)


def main():
    np.random.seed(SEED)
    results = dict(
        meta=dict(
            script="beta_sweep.py",
            seed=SEED,
            n_boot=N_BOOT,
            beta_grid=BETA_GRID,
            fine_grid=[FINE_GRID[0], FINE_GRID[-1], FINE_GRID[1] - FINE_GRID[0]],
            estimators=ESTIMATORS,
            headline=dict(split=HEADLINE_SPLIT, estimator=HEADLINE_EST),
            label_firewall=dict(
                forbidden_as_input=list(F.LABEL_KEYS),
                note="M is a function of Z only; label fields are read exclusively "
                     "inside evaluate()/m_quality()/crux() and as the regression "
                     "TARGET on disjoint calibration folds (the labeled dev data a "
                     "deployer is assumed to have). No cell contributes its own "
                     "label to its own M.",
            ),
            splits={k: v["doc"] for k, v in SPLITS.items()},
        ),
        sanity={}, M_quality={}, beta_derivation={}, beta_grid_used={},
        beta_sound_min={}, crux={}, drift_validity={}, sweep={},
        cluster_ci={}, per_method_seed={}, sensitivity_curve={},
        matched_yield={}, dominance={},
    )
    for ds in ("cifar10c", "imagenetc"):
        print(f"[{ds}]", flush=True)
        run_dataset(ds, results)

    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
