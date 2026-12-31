"""
compare_to_sweep.py -- would an episode-conformal beta have improved the
beta-sweep's outcome?

Answers three questions the brief asks, against the same artifacts the
beta-sweep used:

Q1  Is the beta-sweep's failure a QUANTILE-ESTIMATION failure (which conformal
    fixes) or an EXCHANGEABILITY failure (which it does not)?  Compares the
    plug-in q(1-alpha) budget that beta_sweep.py declares against the conformal
    order statistic on identical history sets.

Q2  What does the episode-conformal budget deliver on an exchangeable episode
    population, head to head with the shipped conformal-interval rule
    (kga_decision) on the same deployment cells?

Q3  How many historical episodes and how much episode-law mismatch does the
    measured coverage shortfall correspond to (Thm epi:thm-shift(a): rho)?

Reads episode_beta_results.json; writes compare_to_sweep_results.json.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from fs_common import (  # noqa: E402
    FEATURE_MAPS, M_ESTIMATORS, clopper_pearson, evaluate, load_cells,
)

ALPHA = 0.10
SEED = 20260726


def q1(rows):
    """plug-in vs conformal budget on identical histories."""
    out = []
    for r in rows:
        out.append(dict(
            dataset=r["dataset"], estimator=r["estimator"],
            protocol=r["protocol"], K=r["K"],
            beta_conformal=r["beta_conformal"], beta_plugin=r["beta_plugin"],
            rel_gap=abs(r["beta_conformal"] - r["beta_plugin"]) /
            max(r["beta_conformal"], 1e-12),
            coverage=r["coverage"], coverage_plugin=r["coverage_plugin"],
            cov_gap=r["coverage"] - r["coverage_plugin"],
        ))
    rel = np.array([o["rel_gap"] for o in out])
    cg = np.array([o["cov_gap"] for o in out])
    return dict(
        n=len(out),
        rel_gap_median=float(np.median(rel)), rel_gap_max=float(rel.max()),
        cov_gap_median=float(np.median(cg)), cov_gap_max=float(np.abs(cg).max()),
        detail=out,
    )


def q2(alpha=ALPHA):
    """episode-conformal budget vs the shipped conformal-interval rule."""
    res = []
    for ds in ("cifar10c", "imagenetc"):
        cells = load_cells(ds)
        delta = np.array([c.delta for c in cells])
        Z = np.stack([c.z for c in cells])
        kga = np.array([c.kga_decision for c in cells], dtype=object)
        n = len(cells)
        for est in ("M_atc4", "M_gbm"):
            spec = M_ESTIMATORS[est]
            X = FEATURE_MAPS[spec["phi"]](Z)
            accE, accK = defaultdict(list), defaultdict(list)
            for rep in range(5):
                r = np.random.default_rng(SEED + rep)
                perm = r.permutation(n)
                a, b = n // 3, 2 * (n // 3)
                F, H, D = perm[:a], perm[a:b], perm[b:]
                mdl = spec["fit"](X[F], delta[F], seed=rep)
                S = np.abs(delta[H] - mdl.predict(X[H]))
                K = len(S)
                j = int(np.ceil((1 - alpha) * (K + 1)))
                beta = float(np.sort(S)[j - 1]) if j <= K else float("inf")
                Md = mdl.predict(X[D])
                act = np.full(len(D), "ABSTAIN", dtype=object)
                act[Md > beta] = "ADAPT"
                act[Md < -beta] = "FREEZE"
                e1 = evaluate(act, delta[D])
                e2 = evaluate(kga[D], delta[D])
                for k in ("yield_", "regret", "FA_u", "FA_c", "commit_acc"):
                    accE[k].append(e1[k])
                    accK[k].append(e2[k])
                accE["beta"].append(beta)
            res.append(dict(
                dataset=ds, estimator=est, alpha=alpha, n_rep=5,
                beta_mean=float(np.mean(accE["beta"])),
                episode={k: float(np.nanmean(v)) for k, v in accE.items()},
                shipped={k: float(np.nanmean(v)) for k, v in accK.items()},
            ))
            e, s = res[-1]["episode"], res[-1]["shipped"]
            print(f"  {ds:9s} {est:6s} beta={res[-1]['beta_mean']:.4f} | "
                  f"episode: yield={e['yield_']:.3f} regret={e['regret']:.4f} "
                  f"FA_u={e['FA_u']:.4f} | shipped: yield={s['yield_']:.3f} "
                  f"regret={s['regret']:.4f} FA_u={s['FA_u']:.4f}")
    return res


def q3(rows, alpha=ALPHA):
    """implied rho (Thm epi:thm-shift(a)) and implied K, per protocol family."""
    by = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["estimator"], r["family"])].append(r)
    out = {}
    for k, rs in by.items():
        miss = np.array([1 - r["coverage"] for r in rs])
        rho = miss / alpha
        Kneed = np.array([r["K_needed"] for r in rs], float)
        out["|".join(k)] = dict(
            miss_mean=float(miss.mean()), miss_max=float(miss.max()),
            rho_implied_mean=float(rho.mean()), rho_implied_max=float(rho.max()),
            K_needed_for_alpha_median=float(np.median(Kneed[np.isfinite(Kneed)]))
            if np.isfinite(Kneed).any() else float("inf"),
            n_infeasible=int((~np.isfinite(Kneed)).sum()), n_splits=len(rs),
        )
    return out


def main():
    with open(os.path.join(HERE, "episode_beta_results.json")) as fh:
        blob = json.load(fh)
    rows = blob["rows"]
    print("=== Q1: plug-in vs conformal budget ===")
    a1 = q1(rows)
    print(f"  relative |beta_conf - beta_plugin| / beta_conf : "
          f"median {a1['rel_gap_median']:.5f}, max {a1['rel_gap_max']:.5f}")
    print(f"  coverage difference: median {a1['cov_gap_median']:+.5f}, "
          f"max |.| {a1['cov_gap_max']:.5f}")
    print("\n=== Q2: episode-conformal vs shipped rule (exchangeable split) ===")
    a2 = q2()
    print("\n=== Q3: implied episode-law mismatch rho ===")
    a3 = q3(rows)
    for k, v in sorted(a3.items()):
        print(f"  {k:34s} miss={v['miss_mean']:.3f} (max {v['miss_max']:.3f}) "
              f"rho_implied={v['rho_implied_mean']:.2f} "
              f"(max {v['rho_implied_max']:.2f}) "
              f"K_needed={v['K_needed_for_alpha_median']:.0f}")
    with open(os.path.join(HERE, "compare_to_sweep_results.json"), "w") as fh:
        json.dump(dict(alpha=ALPHA, Q1=a1, Q2=a2, Q3=a3), fh, indent=1)
    print("\nwrote", os.path.join(HERE, "compare_to_sweep_results.json"))


if __name__ == "__main__":
    main()
