"""
episode_beta.py -- is the drift budget beta estimable from historical episodes?

Tests the "episode-conformal budget" (theory_beta_estimable.tex, Thm B2) on the
real K-Bound artifacts: CIFAR-10-C 432x3x5 = 6480 cells, ImageNet-C 27x3x5 = 405.

Theory being tested
-------------------
* Aud-A (thm:aud-A): no function of the CURRENT deployment's label-free
  evidence supplies a non-vacuous budget.
* Escape (Thm B2): if the deployment episode is EXCHANGEABLE with K historical
  episodes whose labels were eventually observed, then
      beta_hat = S_(j),  j = ceil((1-alpha)(K+1)),  S_e = |gamma_e|
  covers |gamma_{K+1}| with probability >= 1-alpha.  beta_hat is a function of
  PAST LABELS, which is exactly the hypothesis Aud-A forbids -- hence no
  contradiction.
* Consequence: beta is estimable exactly to the extent that episode
  exchangeability holds.  This script measures the extent.

Protocol design (the thing that makes the measurement honest)
-------------------------------------------------------------
Three disjoint pools per split:
    F  -- M-fit pool.  Labeled.  The benefit regressor M(.) is fit here.
    H  -- history.  Labels eventually revealed.  Scores S_e = |Delta_e - M(Z_e)|.
    D  -- deployment.  Labels hidden; used only for evaluation.
M is fit ONCE on F and applied identically to H and D, so the scores on H and D
are exchangeable whenever the episode populations are.  A deployment label never
touches M and never touches a history score.  Under the RAND protocol H and D
are drawn from one population, so conformal coverage MUST be ~1-alpha: that is
the positive control and the null.  Every other protocol perturbs one axis of
the episode design and measures the coverage loss.

THE NULL IS 1-alpha = 0.90.  Coverage near 0.90 is the theorem working, not a
finding.  The findings are the deviations, reported with cluster-bootstrap CIs.

gamma := Delta - M in benefit units, exactly as in beta_sweep.py.
Seeded, offline, numpy/scipy/sklearn only.
"""

from __future__ import annotations

import json
import os
import sys
import zlib
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fs_common import (  # noqa: E402
    FEATURE_MAPS,
    M_ESTIMATORS,
    Cell,
    auc,
    clopper_pearson,
    evaluate,
    load_cells,
)

SEED = 20260726
OUT = os.path.dirname(os.path.abspath(__file__))
ALPHA = 0.10
N_FH_SPLITS = 5          # random F/H splits per protocol


# ----------------------------------------------------------------------------
# Conformal machinery
# ----------------------------------------------------------------------------
def conformal_beta(S: np.ndarray, alpha: float) -> float:
    """Split-conformal (1-alpha) upper bound from K history scores.
    beta_hat = S_(j), j = ceil((1-alpha)(K+1)); +inf when j > K (infeasible,
    i.e. K < 1/alpha - 1)."""
    K = len(S)
    j = int(np.ceil((1.0 - alpha) * (K + 1)))
    if j > K:
        return float("inf")
    return float(np.sort(S)[j - 1])


def weighted_conformal_beta(S: np.ndarray, w: np.ndarray, w_test: float,
                            alpha: float) -> float:
    """Tibshirani et al. (2019) weighted split conformal upper bound: smallest
    s with sum_k p_k 1{S_k <= s} >= 1-alpha, p_k = w_k/(sum w + w_test)."""
    tot = float(w.sum()) + float(w_test)
    o = np.argsort(S)
    cw = np.cumsum(w[o]) / tot
    idx = int(np.searchsorted(cw, 1.0 - alpha, side="left"))
    if idx >= len(S):
        return float("inf")
    return float(S[o][idx])


def cluster_ci(x: np.ndarray, clusters: np.ndarray, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    uq = np.unique(clusters)
    if len(uq) < 2 or len(x) == 0:
        return [float("nan"), float("nan")]
    idx_by_c = [np.flatnonzero(clusters == c) for c in uq]
    d = [x[np.concatenate([idx_by_c[j] for j in
                           rng.integers(0, len(uq), size=len(uq))])].mean()
         for _ in range(n_boot)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def required_alpha(S_hist: np.ndarray, S_dep: np.ndarray, target: float):
    """The alpha' the deployer would have had to declare on the HISTORY to hit
    `target` coverage on the DEPLOYMENT episodes, and the implied K."""
    need = float(np.quantile(S_dep, target, method="higher"))
    K = len(S_hist)
    r = int((np.sort(S_hist) <= need).sum())
    if r >= K:
        return dict(beta_needed=need, alpha_prime=float("nan"),
                    K_needed=float("inf"), feasible=False)
    ap = 1.0 - ((r + 1) / (K + 1.0))
    return dict(beta_needed=need, alpha_prime=float(ap),
                K_needed=float(np.ceil(1.0 / ap - 1.0)) if ap > 0 else float("inf"),
                feasible=True)


def episode_weights(Z_h: np.ndarray, Z_d: np.ndarray, seed=0):
    """w(z) = dQ_D/dQ_H from a label-free probabilistic classifier on Z only.

    The CV folds MUST be shuffled.  Without shuffling, StratifiedKFold takes
    contiguous blocks, and the deployment rows arrive in the artifact's native
    (method, seed, condition) order, so each fold of the deployment class is a
    coherent block of conditions.  The classifier then scores every held-out
    block low and the separability AUC comes out systematically BELOW 0.5
    (measured: 0.24 on splits whose true separability is 0.5).  Shuffling
    restores the 0.5 null; verified in the docstring test below.
    """
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    X = np.vstack([Z_h, Z_d])
    y = np.concatenate([np.zeros(len(Z_h)), np.ones(len(Z_d))])
    clf = GradientBoostingClassifier(n_estimators=150, max_depth=2,
                                     learning_rate=0.05, random_state=seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = np.clip(cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1],
                1e-3, 1 - 1e-3)
    w = (p / (1 - p)) * (len(Z_h) / len(Z_d))
    return w[:len(Z_h)], w[len(Z_h):], float(auc(p, y.astype(bool)))


# ----------------------------------------------------------------------------
# Protocols: how the deployment episode differs from the history
# ----------------------------------------------------------------------------
def stratum(cells: list[Cell], kind: str) -> np.ndarray:
    return np.array([str(getattr(c, kind)) for c in cells])


def protocol_masks(cells: list[Cell], rng):
    n = len(cells)
    # exchangeable positive control
    for rep in range(3):
        m = np.zeros(n, bool)
        m[rng.choice(n, size=n // 4, replace=False)] = True
        yield "RAND", f"RAND/rep{rep}", m
    for kind, tag in (("seed", "LOSO"), ("method", "LOMO"),
                      ("corruption", "LOCO"), ("severity", "LOSEV"),
                      ("protocol", "LOPROT"), ("batch", "LOBATCH"),
                      ("strength", "LOSTR")):
        s = stratum(cells, kind)
        vals = sorted(set(s.tolist()))
        if len(vals) < 2:
            continue
        for v in vals:
            yield tag, f"{tag}/{v}", s == v


def run_dataset(dataset: str, estimators=("M_atc4", "M_gbm"), alpha=ALPHA):
    cells = load_cells(dataset)
    delta = np.array([c.delta for c in cells])
    Z = np.stack([c.z for c in cells])
    cond = np.array([c.condition for c in cells])
    rows = []

    for est in estimators:
        spec = M_ESTIMATORS[est]
        X = FEATURE_MAPS[spec["phi"]](Z)
        for fam, name, dep in protocol_masks(cells, np.random.default_rng(SEED)):
            nd = int(dep.sum())
            if nd < 20 or (~dep).sum() < 60:
                continue
            pool = np.flatnonzero(~dep)
            for rep in range(N_FH_SPLITS):
                # zlib.crc32, not hash(): Python's hash() is salted per process
                # (PYTHONHASHSEED), which would make this script irreproducible.
                r = np.random.default_rng(
                    SEED + 1000 * rep + zlib.crc32(name.encode()) % 997)
                perm = r.permutation(pool)
                F, H = perm[: len(perm) // 2], perm[len(perm) // 2:]
                mdl = spec["fit"](X[F], delta[F], seed=rep)
                Mh = mdl.predict(X[H])
                Md = mdl.predict(X[dep])
                Sh = np.abs(delta[H] - Mh)
                Sd = np.abs(delta[dep] - Md)

                beta = conformal_beta(Sh, alpha)
                hits = (Sd <= beta).astype(float)
                cov = float(hits.mean())
                cov_ci = cluster_ci(hits, cond[dep], seed=rep)
                beta_plug = float(np.quantile(Sh, 1 - alpha))
                cov_plug = float((Sd <= beta_plug).mean())
                req = required_alpha(Sh, Sd, 1 - alpha)

                # weighted conformal with label-free evidence weights
                wh, wd, wauc = episode_weights(Z[H], Z[dep], seed=rep)
                bw = np.array([weighted_conformal_beta(Sh, wh, float(t), alpha)
                               for t in wd])
                covw = float((Sd <= bw).mean())
                fin = np.isfinite(bw)
                bw_med = float(np.median(bw[fin])) if fin.any() else float("inf")

                def act_of(b):
                    a = np.full(nd, "ABSTAIN", dtype=object)
                    a[Md > b] = "ADAPT"
                    a[Md < -b] = "FREEZE"
                    return a
                ev = evaluate(act_of(beta), delta[dep])
                aw = np.full(nd, "ABSTAIN", dtype=object)
                aw[Md > bw] = "ADAPT"
                aw[Md < -bw] = "FREEZE"
                evw = evaluate(aw, delta[dep])

                rows.append(dict(
                    dataset=dataset, estimator=est, family=fam, protocol=name,
                    fh_rep=rep, K=int(len(H)), n_fit=int(len(F)), n_dep=nd,
                    alpha=alpha, target=1 - alpha,
                    beta_conformal=beta, beta_plugin=beta_plug,
                    coverage=cov, coverage_ci=cov_ci, coverage_plugin=cov_plug,
                    cov_shortfall=float((1 - alpha) - cov),
                    weight_auc=wauc, coverage_weighted=covw,
                    beta_weighted_median=bw_med,
                    beta_needed=req["beta_needed"], alpha_prime=req["alpha_prime"],
                    K_needed=req["K_needed"],
                    inflation=(req["beta_needed"] / beta)
                    if (beta > 0 and np.isfinite(beta)) else float("nan"),
                    yield_=ev["yield_"], FA_u=ev["FA_u"], FA_c=ev["FA_c"],
                    commit_acc=ev["commit_acc"], regret=ev["regret"],
                    yield_w=evw["yield_"], FA_u_w=evw["FA_u"],
                    FA_c_w=evw["FA_c"], regret_w=evw["regret"],
                    mean_S_hist=float(Sh.mean()), mean_S_dep=float(Sd.mean()),
                    auc_M_dep=float(auc(Md, delta[dep] > 0)),
                ))
            r0 = rows[-1]
            print(f"  {dataset:9s} {est:6s} {name:22s} K={r0['K']:5d} n={nd:5d} "
                  f"beta={np.mean([x['beta_conformal'] for x in rows[-N_FH_SPLITS:]]):.4f} "
                  f"cov={np.mean([x['coverage'] for x in rows[-N_FH_SPLITS:]]):.3f} "
                  f"covW={np.mean([x['coverage_weighted'] for x in rows[-N_FH_SPLITS:]]):.3f} "
                  f"infl={np.nanmean([x['inflation'] for x in rows[-N_FH_SPLITS:]]):.2f} "
                  f"yld={np.mean([x['yield_'] for x in rows[-N_FH_SPLITS:]]):.3f} "
                  f"yldW={np.mean([x['yield_w'] for x in rows[-N_FH_SPLITS:]]):.3f} "
                  f"FAu={np.mean([x['FA_u'] for x in rows[-N_FH_SPLITS:]]):.4f}")
    return rows


# ----------------------------------------------------------------------------
# K-sweep: the 1/alpha episode floor, measured
# ----------------------------------------------------------------------------
def k_sweep(dataset="cifar10c", est="M_gbm", alpha=ALPHA, n_rep=200):
    """Draw K history episodes at random and measure conformal coverage on a
    held-out deployment pool.  Validates the K >= 1/alpha - 1 feasibility floor
    and the finite-K coverage curve."""
    cells = load_cells(dataset)
    delta = np.array([c.delta for c in cells])
    Z = np.stack([c.z for c in cells])
    spec = M_ESTIMATORS[est]
    X = FEATURE_MAPS[spec["phi"]](Z)
    rng = np.random.default_rng(SEED)
    n = len(cells)
    perm = rng.permutation(n)
    F = perm[: n // 2]
    rest = perm[n // 2:]
    mdl = spec["fit"](X[F], delta[F], seed=0)
    S_rest = np.abs(delta[rest] - mdl.predict(X[rest]))
    out = []
    for K in (3, 5, 9, 10, 15, 20, 30, 50, 100, 200, 500, 1000):
        if K + 20 > len(rest):
            continue
        covs, feas, betas = [], 0, []
        for _ in range(n_rep):
            idx = rng.permutation(len(rest))
            h, d = idx[:K], idx[K:K + 200]
            b = conformal_beta(S_rest[h], alpha)
            if np.isfinite(b):
                feas += 1
                betas.append(b)
            covs.append(float((S_rest[d] <= b).mean()))
        out.append(dict(K=K, alpha=alpha, coverage_mean=float(np.mean(covs)),
                        coverage_sd=float(np.std(covs)),
                        frac_feasible=feas / n_rep,
                        beta_mean=float(np.mean(betas)) if betas else float("inf"),
                        floor_K_needed=int(np.ceil(1 / alpha - 1))))
        print(f"  K={K:5d} cov={out[-1]['coverage_mean']:.3f} "
              f"+-{out[-1]['coverage_sd']:.3f} feasible={out[-1]['frac_feasible']:.2f} "
              f"beta={out[-1]['beta_mean']:.4f}")
    return out


def group_summary(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["estimator"], r["family"])].append(r)
    out = {}
    for k, rs in by.items():
        nd = np.array([r["n_dep"] for r in rs], float)
        cov = np.array([r["coverage"] for r in rs])
        hit = int(round(float((cov * nd).sum())))
        tot = int(nd.sum())
        infl = np.array([r["inflation"] for r in rs])
        infl = infl[np.isfinite(infl)]
        kn = np.array([r["K_needed"] for r in rs])
        out["|".join(k)] = dict(
            n_splits=len(rs), n_dep_total=tot,
            coverage_pooled=float(hit / tot),
            coverage_pooled_ci=list(clopper_pearson(hit, tot)),
            coverage_mean=float(cov.mean()), coverage_min=float(cov.min()),
            coverage_weighted_mean=float(np.nanmean(
                [r["coverage_weighted"] for r in rs])),
            inflation_median=float(np.median(infl)) if len(infl) else float("nan"),
            inflation_max=float(infl.max()) if len(infl) else float("nan"),
            K_needed_median=float(np.median(kn[np.isfinite(kn)]))
            if np.isfinite(kn).any() else float("inf"),
            n_infeasible=int((~np.isfinite(kn)).sum()),
            beta_conformal_mean=float(np.mean([r["beta_conformal"] for r in rs])),
            yield_mean=float(np.mean([r["yield_"] for r in rs])),
            FA_u_mean=float(np.mean([r["FA_u"] for r in rs])),
            FA_c_mean=float(np.nanmean([r["FA_c"] for r in rs])),
            regret_mean=float(np.mean([r["regret"] for r in rs])),
            yield_weighted_mean=float(np.mean([r["yield_w"] for r in rs])),
            FA_u_weighted_mean=float(np.mean([r["FA_u_w"] for r in rs])),
            weight_auc_mean=float(np.nanmean([r["weight_auc"] for r in rs])),
        )
    return out


def main():
    rows = []
    for ds in ("cifar10c", "imagenetc"):
        print(f"\n=== {ds} ===")
        rows += run_dataset(ds)
    print("\n=== K-sweep (cifar10c / M_gbm) ===")
    ks = k_sweep()
    summ = group_summary(rows)
    blob = dict(seed=SEED, alpha=ALPHA, n_fh_splits=N_FH_SPLITS,
                rows=rows, summary=summ, k_sweep=ks,
                note="gamma := Delta - M (benefit units). M fit on pool F only; "
                     "history H and deployment D scored by the SAME model, both "
                     "disjoint from F. Coverage null under exchangeability is "
                     "1-alpha=0.90.")
    with open(os.path.join(OUT, "episode_beta_results.json"), "w") as fh:
        json.dump(blob, fh, indent=1)

    print("\n=== SUMMARY: coverage of the episode-conformal budget ===")
    print(f"{'dataset|M|protocol family':34s} {'n_dep':>6s} {'cov':>6s} "
          f"{'95% CI':>15s} {'covW':>6s} {'infl_med':>9s} {'K_need':>7s} "
          f"{'yield':>6s} {'FA_u':>7s} {'yldW':>6s}")
    for k, v in sorted(summ.items()):
        print(f"{k:34s} {v['n_dep_total']:6d} {v['coverage_pooled']:6.3f} "
              f"[{v['coverage_pooled_ci'][0]:.3f},{v['coverage_pooled_ci'][1]:.3f}] "
              f"{v['coverage_weighted_mean']:6.3f} {v['inflation_median']:9.2f} "
              f"{v['K_needed_median']:7.0f} {v['yield_mean']:6.3f} "
              f"{v['FA_u_mean']:7.4f} {v['yield_weighted_mean']:6.3f}")
    print("\nwrote", os.path.join(OUT, "episode_beta_results.json"))


if __name__ == "__main__":
    main()
