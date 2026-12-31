#!/usr/bin/env python3
"""
adversarial_ablations.py -- destructive re-tests of beta_sweep.py.

Written by the adversarial checker, NOT by the author of beta_sweep.py.
Premise: assume the beta-sweep result is circular / true-by-construction until
proven otherwise, in the same way `frontier_validation.py` was (Z was a noisy
copy of M, so eps -> 0.9*beta and "90% coverage" was np.quantile's definition).

Ablations
---------
A1  LABEL SHUFFLE.  Permute Delta across all cells, refit M out of fold,
    re-derive beta_hat, recompute the headline row.  A result that survives
    label shuffling is not a result.
A2  Z -> GAUSSIAN NOISE.  Keep the labels, destroy the evidence.
A3  Z -> ROW-SHUFFLED.  Keep Z's marginals, destroy the Z<->Delta pairing.
A4  M -> NOISE at the real M's scale, labels intact.
A5  CIRCULARITY PROBE.  Is any Z coordinate an affine/near-exact function of
    B, a0 or a_adapted?  (the frontier_validation.py failure mode)
A6  FIT/SCORE OVERLAP.  beta_hat is declared on source-like dev cells, but for
    the crossfit splits those cells are ALSO in the scored target set.  Re-run
    the headline table with the dev cells excluded from scoring.
A7  NEAR-DUPLICATE STRUCTURE.  How correlated are the cells the splits treat as
    independent (r0/r1 replicates; the same condition across seeds)?  This is
    what makes leave-one-seed-out an optimistic split.
A8  TRIVIALITY OF THE COVERAGE NUMBER.  Pr(|gamma| <= beta_hat) where beta_hat
    is the dev q90 of |gamma|: if dev and target were exchangeable this is 0.90
    by definition.  Report the dev-vs-target gap explicitly.

Run:  python3 adversarial_ablations.py
Out:  adversarial_ablations_results.json
"""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as F  # noqa: E402
import beta_sweep as BS  # noqa: E402

SEED = 777
N_REP = 5
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "adversarial_ablations_results.json")

SPLITS = ("loco", "srclike")
ESTS = ("M_doc", "M_atc4", "M_gbm")


# --------------------------------------------------------------------------
def headline_row(cells, M, tgt, dev):
    """Reproduce exactly the quantities the paper's Table 3 reports."""
    delta = np.array([c.delta for c in cells])
    bd = BS.derive_beta(M, delta, dev)
    bh = bd["beta_hat_q90"]
    Mt, dt = M[tgt], delta[tgt]
    cr = BS.crux(Mt, dt, bh)
    dv = BS.drift_validity(M, delta, tgt, bh)
    bsm = BS.beta_sound_min(Mt, dt)
    ok = np.isfinite(Mt)
    return dict(
        n_target=int(tgt.sum()), n_dev=int(dev.sum()),
        auc=F.auc(Mt[ok], (dt > 0)[ok]),
        beta_hat=bh,
        beta_sound_min=bsm["beta_sound_min"],
        ratio=(bsm["beta_sound_min"] / bh) if bh > 0 else None,
        yield_=cr["outside_band"]["frac_of_cells"],
        n_commit=cr["outside_band"]["n"],
        commit_err=(1 - cr["outside_band"]["sign_match_rate"]
                    if cr["outside_band"]["n"] else None),
        coverage=dv["coverage_of_declared_class"],
    )


def build_M(cells, split, est, seed):
    dev = np.array([BS.is_source_like(c) for c in cells])
    if split == "loco":
        M, _ = F.crossfit_M(cells, lambda c: c.corruption, est, seed=seed)
        tgt = np.isfinite(M)
    elif split == "srclike":
        M, tgt, _ = F.holdout_M(cells, BS.is_source_like, est, seed=seed)
        tgt = tgt & np.isfinite(M)
    else:
        raise ValueError(split)
    return M, tgt, dev & np.isfinite(M)


def perturb(cells, mode, rng):
    """Return a deep copy with one input channel destroyed."""
    new = [copy.deepcopy(c) for c in cells]
    n = len(new)
    if mode == "real":
        return new
    if mode == "shuffle_labels":
        vals = [c.labels["B"] for c in new]
        perm = rng.permutation(n)
        for i, j in enumerate(perm):
            new[i].labels = dict(new[i].labels)
            new[i].labels["B"] = vals[j]
        return new
    if mode == "Z_gaussian":
        Z = np.stack([c.z for c in cells])
        mu, sd = Z.mean(0), Z.std(0)
        for c in new:
            c.z = mu + sd * rng.standard_normal(Z.shape[1])
        return new
    if mode == "Z_rowshuffle":
        perm = rng.permutation(n)
        Zs = [cells[j].z.copy() for j in perm]
        for i, c in enumerate(new):
            c.z = Zs[i]
        return new
    raise ValueError(mode)


# --------------------------------------------------------------------------
def a1_a3(res):
    """Label shuffle / Z-noise / Z-shuffle, refit end to end."""
    for ds in ("cifar10c", "imagenetc"):
        base = F.load_cells(ds)
        for mode in ("real", "shuffle_labels", "Z_gaussian", "Z_rowshuffle"):
            reps = 1 if mode == "real" else N_REP
            for split in SPLITS:
                for est in ESTS:
                    rows = []
                    for r in range(reps):
                        rng = np.random.default_rng(SEED + 1000 * r + hash(mode) % 997)
                        cc = perturb(base, mode, rng)
                        M, tgt, dev = build_M(cc, split, est, seed=SEED)
                        rows.append(headline_row(cc, M, tgt, dev))
                    key = f"{ds}|{split}|{est}|{mode}"
                    agg = {}
                    for k in rows[0]:
                        v = [r_[k] for r_ in rows if r_[k] is not None]
                        agg[k] = (float(np.mean(v)) if v else None)
                        if reps > 1 and v:
                            agg[k + "_sd"] = float(np.std(v))
                    agg["n_rep"] = reps
                    agg["n_commit_zero_in_reps"] = int(sum(
                        1 for r_ in rows if r_["n_commit"] == 0))
                    res["A1_A3_perturbation"][key] = agg
                    print(f"  {key}: AUC={agg['auc']:.3f} bhat={agg['beta_hat']:.4f} "
                          f"yield={agg['yield_']:.3f} err="
                          f"{'na' if agg['commit_err'] is None else round(agg['commit_err'],3)} "
                          f"cov={agg['coverage']:.3f}", flush=True)


def a4(res):
    """M replaced by noise at the real M's scale (labels intact)."""
    for ds in ("cifar10c", "imagenetc"):
        cells = F.load_cells(ds)
        delta = np.array([c.delta for c in cells])
        for split in SPLITS:
            for est in ("M_atc4", "M_gbm"):
                M, tgt, dev = build_M(cells, split, est, seed=SEED)
                sd = float(np.nanstd(M))
                mu = float(np.nanmean(M))
                accs = []
                for r in range(N_REP):
                    rng = np.random.default_rng(SEED + 31 * r)
                    Mn = np.where(np.isfinite(M),
                                  mu + sd * rng.standard_normal(len(M)), np.nan)
                    accs.append(headline_row(cells, Mn, tgt, dev))
                agg = {k: (float(np.mean([a[k] for a in accs if a[k] is not None]))
                           if any(a[k] is not None for a in accs) else None)
                       for k in accs[0]}
                res["A4_M_noise"][f"{ds}|{split}|{est}"] = dict(
                    real=headline_row(cells, M, tgt, dev), noise_M=agg)
                print(f"  A4 {ds}|{split}|{est}: real_err="
                      f"{res['A4_M_noise'][f'{ds}|{split}|{est}']['real']['commit_err']} "
                      f"noiseM_err={agg['commit_err']}", flush=True)


def a5(res):
    """Is Z a (noisy) copy of the label?  The frontier_validation.py failure."""
    import glob
    for ds, pat in (
        ("cifar10c", os.path.join(F.REPO, "experiments/kbound/results/"
                                  "stress_grid_multiseed_v1/seed*/per_condition_cifar10c_*.json")),
        ("imagenetc", os.path.join(F.REPO, "experiments/kbound/results/"
                                   "win_hunt_v5_imagenetc_ms/pooled_5seed/per_condition_imagenetc_*.json")),
    ):
        recs = []
        for p in sorted(glob.glob(pat)):
            recs += json.load(open(p))["records"]
        Z = np.array([r["Z"] for r in recs], float)
        B = np.array([float(r["B"]) for r in recs])
        a0 = np.array([float(r["a0"]) for r in recs])
        aa = np.array([float(r["a_adapted"]) for r in recs])
        bh = np.array([float(r["b_hat"]) for r in recs])
        out = {"n": len(recs), "per_Z_column": {}}
        for j, nm in enumerate(F.Z_NAMES):
            z = Z[:, j]
            row = {}
            for tname, t in (("B", B), ("a0", a0), ("a_adapted", aa)):
                if np.std(z) < 1e-12 or np.std(t) < 1e-12:
                    row["pearson_vs_" + tname] = None
                    row["R2_affine_vs_" + tname] = None
                    continue
                r = float(np.corrcoef(z, t)[0, 1])
                row["pearson_vs_" + tname] = r
                row["R2_affine_vs_" + tname] = float(r ** 2)
            row["max_abs_r"] = max(abs(v) for k, v in row.items()
                                   if k.startswith("pearson") and v is not None)
            out["per_Z_column"][nm] = row
        # multivariate: how much of B does the full Z explain in-sample?
        A = np.column_stack([np.ones(len(B)), Z])
        coef, *_ = np.linalg.lstsq(A, B, rcond=None)
        pred = A @ coef
        out["R2_B_on_full_Z_insample"] = float(
            1 - ((B - pred) ** 2).sum() / ((B - B.mean()) ** 2).sum())
        out["max_single_column_abs_r_with_B"] = float(max(
            abs(v["pearson_vs_B"]) for v in out["per_Z_column"].values()
            if v["pearson_vs_B"] is not None))
        out["b_hat_pearson_with_B"] = float(np.corrcoef(bh, B)[0, 1])
        out["note"] = ("frontier_validation.py had Z = noisy copies of the target "
                       "(per-column |r| ~ 1). Anything near 1 here would be the "
                       "same defect.")
        res["A5_circularity_probe"][ds] = out
        print(f"  A5 {ds}: max|r|(Z_j,B)={out['max_single_column_abs_r_with_B']:.3f} "
              f"R2(B~Z, in-sample)={out['R2_B_on_full_Z_insample']:.3f} "
              f"r(b_hat,B)={out['b_hat_pearson_with_B']:.3f}", flush=True)


def a6(res):
    """beta declared on dev cells that are ALSO scored (crossfit splits)."""
    for ds in ("cifar10c", "imagenetc"):
        cells = F.load_cells(ds)
        for est in ESTS:
            M, tgt, dev = build_M(cells, "loco", est, seed=SEED)
            as_shipped = headline_row(cells, M, tgt, dev)
            tgt_clean = tgt & ~dev
            clean = headline_row(cells, M, tgt_clean, dev)
            res["A6_fit_score_overlap"][f"{ds}|loco|{est}"] = dict(
                dev_frac_of_target=float((tgt & dev).sum() / tgt.sum()),
                as_published_target_includes_dev=as_shipped,
                target_excludes_dev=clean,
                coverage_delta=clean["coverage"] - as_shipped["coverage"],
                commit_err_delta=((clean["commit_err"] or 0)
                                  - (as_shipped["commit_err"] or 0)),
            )
            print(f"  A6 {ds}|loco|{est}: dev={as_shipped['n_dev']} "
                  f"cov {as_shipped['coverage']:.3f} -> {clean['coverage']:.3f}, "
                  f"err {as_shipped['commit_err']} -> {clean['commit_err']}", flush=True)


def a7(res):
    """How independent are the units the splits treat as independent?"""
    for ds in ("cifar10c", "imagenetc"):
        cells = F.load_cells(ds)
        delta = np.array([c.delta for c in cells])
        cond = np.array([c.condition for c in cells])
        meth = np.array([c.method for c in cells])
        seed = np.array([c.seed for c in cells])
        # (a) same (condition, method), different seed
        key = np.array([f"{c}|{m}" for c, m in zip(cond, meth)])
        xs, ys = [], []
        for k in np.unique(key):
            idx = np.flatnonzero(key == k)
            v = delta[idx]
            for i in range(len(v)):
                for j in range(i + 1, len(v)):
                    xs.append(v[i]); ys.append(v[j])
        r_seed = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 else None
        # (b) r0/r1 replicate pairs (cifar only)
        r_rep = None
        base = np.array([c.condition.replace("|r0", "").replace("|r1", "")
                         for c in cells])
        rep = np.array([c.rep for c in cells])
        if len(set(rep.tolist())) > 1:
            k2 = np.array([f"{b}|{m}|{s}" for b, m, s in zip(base, meth, seed)])
            u, v = [], []
            for k in np.unique(k2):
                idx = np.flatnonzero(k2 == k)
                if len(idx) == 2:
                    u.append(delta[idx[0]]); v.append(delta[idx[1]])
            r_rep = float(np.corrcoef(u, v)[0, 1]) if len(u) > 2 else None
        res["A7_near_duplicates"][ds] = dict(
            n_cells=len(cells),
            n_conditions=int(len(set(cond.tolist()))),
            corr_Delta_same_condition_different_seed=r_seed,
            n_seed_pairs=len(xs),
            corr_Delta_r0_vs_r1_replicates=r_rep,
            note=("leave-one-seed-out puts near-duplicate rows in train and test; "
                  "leave-one-corruption-family-out does not, but there are only "
                  f"{len(set(c.corruption for c in cells))} families"),
        )
        print(f"  A7 {ds}: r(same cond, diff seed)={r_seed}, r(r0,r1)={r_rep}",
              flush=True)


def a8(res):
    """Is the coverage number 0.90 by construction?"""
    for ds in ("cifar10c", "imagenetc"):
        cells = F.load_cells(ds)
        delta = np.array([c.delta for c in cells])
        for split in SPLITS:
            for est in ESTS:
                M, tgt, dev = build_M(cells, split, est, seed=SEED)
                g = np.abs(delta - M)
                bh = float(np.quantile(g[dev], 0.90))
                cov_dev = float(np.mean(g[dev] <= bh))
                cov_tgt = float(np.mean(g[tgt] <= bh))
                res["A8_coverage_triviality"][f"{ds}|{split}|{est}"] = dict(
                    beta_hat=bh,
                    coverage_on_dev_cells_BY_CONSTRUCTION=cov_dev,
                    coverage_on_target_cells_MEASURED=cov_tgt,
                    gap_measured_minus_constructed=cov_tgt - cov_dev,
                    dev_and_target_disjoint=bool(not (dev & tgt).any()),
                )
        print(f"  A8 {ds} done", flush=True)


def main():
    res = dict(
        meta=dict(script="adversarial_ablations.py", seed=SEED, n_rep=N_REP,
                  purpose="adversarial re-test of beta_sweep.py"),
        A1_A3_perturbation={}, A4_M_noise={}, A5_circularity_probe={},
        A6_fit_score_overlap={}, A7_near_duplicates={}, A8_coverage_triviality={},
    )
    print("[A5] circularity probe"); a5(res)
    print("[A7] near-duplicate structure"); a7(res)
    print("[A8] coverage triviality"); a8(res)
    print("[A6] fit/score overlap"); a6(res)
    print("[A4] M -> noise"); a4(res)
    print("[A1-A3] perturbations"); a1_a3(res)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
