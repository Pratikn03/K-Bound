"""
theory_selfcheck.py -- numerical self-check of every closed-form claim in
theory_beta_estimable.tex.  These are NOT experiments; they are audits of the
algebra, so that a referee can see each constant was not typed from memory.

Checks
------
C1  conformal_beta implementation: coverage on synthetic exchangeable episodes
    equals ceil((1-a)(K+1))/(K+1) and is infeasible exactly when K < 1/a - 1.
C2  Thm epi:thm-floor: sup_p p(1-p)^K attained at p=1/(K+1); value >= 1/(e(K+1)).
C3  Prop epi:prop-labels: under pointwise calibration, Var(C-s)=Var(C)-Var(s)=E[s(1-s)].
C4  Prop epi:prop-probe: KL(Ber(1/2+e)||Ber(1/2-e)) <= 32 e^2/3 for e <= 1/4, and
    the resulting k lower bound is not violated by an oracle likelihood-ratio test.
C5  Thm epi:thm-shift(a): under a bounded episode-law ratio rho, empirical miss
    rate <= rho * alpha.
"""

from __future__ import annotations

import json
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20260726)
res = {}


def conformal_beta(S, alpha):
    K = len(S)
    j = int(np.ceil((1.0 - alpha) * (K + 1)))
    return float("inf") if j > K else float(np.sort(S)[j - 1])


# --- C1 -------------------------------------------------------------------
c1 = []
for alpha in (0.05, 0.10, 0.20):
    for K in (3, 5, 9, 10, 19, 20, 50, 200, 1000):
        j = int(np.ceil((1 - alpha) * (K + 1)))
        feasible = j <= K
        cov = np.mean([
            conformal_beta(rng.standard_exponential(K), alpha)
            >= rng.standard_exponential()
            for _ in range(20000)
        ]) if feasible else 1.0
        c1.append(dict(alpha=alpha, K=K, j=j, feasible=bool(feasible),
                       nominal=j / (K + 1), empirical=float(cov),
                       floor_K=int(np.ceil(1 / alpha - 1))))
res["C1_conformal_coverage"] = c1
bad = [r for r in c1 if r["feasible"] and abs(r["empirical"] - r["nominal"]) > 0.012]
res["C1_verdict"] = "PASS" if not bad else f"FAIL: {bad}"

# --- C2 -------------------------------------------------------------------
c2 = []
for K in (1, 2, 3, 5, 9, 10, 20, 50, 100, 1000):
    ps = np.linspace(1e-6, 1 - 1e-6, 2_000_001)
    v = ps * (1 - ps) ** K
    c2.append(dict(K=K, argmax_numeric=float(ps[v.argmax()]),
                   argmax_claimed=1 / (K + 1), sup=float(v.max()),
                   bound_1_over_e_Kp1=1 / (np.e * (K + 1)),
                   holds=bool(v.max() >= 1 / (np.e * (K + 1)) - 1e-12)))
res["C2_floor_optimum"] = c2
res["C2_verdict"] = "PASS" if all(
    r["holds"] and abs(r["argmax_numeric"] - r["argmax_claimed"]) < 1e-3
    for r in c2) else "FAIL"

# --- C3 -------------------------------------------------------------------
n = 4_000_000
s = rng.beta(2.0, 2.0, size=n)                 # calibrated score
C = (rng.random(n) < s).astype(float)          # E[C|X] = s  by construction
u = C - s
c3 = dict(var_u=float(u.var()), var_C=float(C.var()), var_s=float(s.var()),
          E_s1ms=float((s * (1 - s)).mean()),
          identity_lhs=float(u.var()),
          identity_rhs=float(C.var() - s.var()),
          mean_u=float(u.mean()))
c3["holds"] = bool(abs(c3["identity_lhs"] - c3["identity_rhs"]) < 2e-3
                   and abs(c3["var_u"] - c3["E_s1ms"]) < 2e-3)
c3["label_saving_factor"] = float(c3["var_u"] / c3["var_C"])
res["C3_control_variate"] = c3
res["C3_verdict"] = "PASS" if c3["holds"] else "FAIL"

# --- C4 -------------------------------------------------------------------
c4 = []
for eps in (0.01, 0.05, 0.10, 0.20, 0.25):
    p, q = 0.5 + eps, 0.5 - eps
    kl = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    c4.append(dict(eps=eps, KL=float(kl), bound_32e2_3=float(32 * eps ** 2 / 3),
                   holds=bool(kl <= 32 * eps ** 2 / 3 + 1e-12)))
# oracle test check: with k = claimed lower bound, an LRT cannot separate
alpha_t, eta = 0.05, 0.05
c4_lb = []
for eps in (0.05, 0.10, 0.20):
    k = int(np.ceil(3 * (1 - 2 * alpha_t - eta) ** 2 / (16 * eps ** 2)))
    # LRT on the sufficient statistic (# correct out of k), threshold k/2
    m = 200000
    a = rng.binomial(k, 0.5 + eps, m)
    b = rng.binomial(k, 0.5 - eps, m)
    # best possible: adapt iff a > k/2 ; TV-optimal for this symmetric pair
    pow_plus = float((a > k / 2).mean() + 0.5 * (a == k / 2).mean())
    fa_minus = float((b > k / 2).mean() + 0.5 * (b == k / 2).mean())
    c4_lb.append(dict(eps=eps, k_lower_bound=k,
                      best_adapt_rate_plus_world=pow_plus,
                      best_adapt_rate_minus_world=fa_minus,
                      tv_proxy=pow_plus - fa_minus,
                      required_separation=1 - 2 * alpha_t - eta,
                      lower_bound_respected=bool(
                          pow_plus - fa_minus < 1 - 2 * alpha_t - eta + 1e-9)))
res["C4_kl_bound"] = c4
res["C4_probe_lower_bound"] = c4_lb
res["C4_verdict"] = "PASS" if (all(r["holds"] for r in c4) and
                               all(r["lower_bound_respected"] for r in c4_lb)) \
    else "FAIL"

# --- C5 -------------------------------------------------------------------
c5 = []
alpha = 0.10
for rho in (1.0, 1.5, 2.0, 3.0):
    # Q = Exp(1) on |gamma|.  Q' = Q tilted so that dQ'/dQ <= rho exactly:
    # Q' puts mass rho on the upper tail region {x > x0} and fills the rest.
    x0 = -np.log(1 / rho) if rho > 1 else np.inf          # Q(x>x0) = 1/rho
    miss = []
    for _ in range(4000):
        K = 200
        S = rng.standard_exponential(K)
        b = conformal_beta(S, alpha)
        if rho == 1.0:
            g = rng.standard_exponential()
        else:
            # sample from Q' = rho * Q restricted to {x > x0}  (a valid density,
            # total mass rho * (1/rho) = 1, and dQ'/dQ = rho on its support)
            g = x0 + rng.standard_exponential()
        miss.append(float(g > b))
    c5.append(dict(rho=rho, alpha=alpha, empirical_miss=float(np.mean(miss)),
                   bound_rho_alpha=min(1.0, rho * alpha),
                   holds=bool(np.mean(miss) <= min(1.0, rho * alpha) + 0.01)))
res["C5_bounded_ratio"] = c5
res["C5_verdict"] = "PASS" if all(r["holds"] for r in c5) else "FAIL"

with open(os.path.join(OUT, "theory_selfcheck_results.json"), "w") as fh:
    json.dump(res, fh, indent=1)

for k in sorted(res):
    if k.endswith("_verdict"):
        print(f"{k:16s} {res[k]}")
print("\nC3 control variate: Var(u)=%.5f  Var(C)=%.5f  Var(s)=%.5f  saving=%.3f"
      % (c3["var_u"], c3["var_C"], c3["var_s"], c3["label_saving_factor"]))
for r in c5:
    print(f"C5 rho={r['rho']:.1f} miss={r['empirical_miss']:.4f} "
          f"bound={r['bound_rho_alpha']:.3f}")
print("\nwrote", os.path.join(OUT, "theory_selfcheck_results.json"))
