#!/usr/bin/env python3
"""The sampled frontier gate and KGA on the same simulated binary worlds.

World: disagreement rate d ~ U(0.1, 0.4), margin M ~ U(-0.3, 0.3), residual
gamma ~ U(-g, g). Population benefit Delta = 2 d (M + gamma). A target cell has
m = 2000 inputs: n_D ~ Bin(m, d) disagreements, Bernoulli(1/2 + M) scores, and
the adapted model is correct on each disagreement with probability 1/2 + M + gamma.
Measured cell benefit B = (2 C - n_D) / m.

Frontier gate: Proposition S2 with declared beta, alpha = 0.10, unlabeled data only.
KGA: plug-in estimate 2 d_hat M_hat, radius = exact-rank 90% value of |estimate - B|
over 99 labeled development worlds drawn with residual scale g_dev.

Scenarios vary whether each method's assumption holds at deployment.
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"
ALPHA, m, REPS, NCAL = 0.10, 2000, 20_000, 99


def worlds(rng, shape, g):
    d, M, gam = rng.uniform(.1, .4, shape), rng.uniform(-.3, .3, shape), rng.uniform(-g, g, shape)
    n = np.maximum(rng.binomial(m, d), 1)
    Mh = rng.binomial(n, .5 + M) / n - .5
    B = (2 * rng.binomial(n, .5 + M + gam) - n) / m
    return dict(Delta=2 * d * (M + gam), n=n, Mh=Mh, est=2 * n / m * Mh, B=B)


def act(lo, hi):
    return np.where(lo > 0, 1, np.where(hi < 0, -1, 0))


def summary(a, target):
    return dict(adapt=float((a == 1).mean()), freeze=float((a == -1).mean()), abstain=float((a == 0).mean()),
                wrong=float((((a == 1) & (target <= 0)) | ((a == -1) & (target >= 0))).mean()),
                regret=float((np.maximum(target, 0) - target * (a == 1)).mean()))


def main():
    rng = np.random.default_rng(20261228)
    rows = []
    for name, g_dev, g_tgt, beta in (("both assumptions hold, g = 0.05", .05, .05, .05), ("both assumptions hold, g = 0.10", .10, .10, .10),
                                     ("both assumptions hold, g = 0.20", .20, .20, .20),
                                     ("residual grows at deployment; beta and calibration stale", .05, .15, .05),
                                     ("residual grows; beta declared for it, calibration stale", .05, .15, .15)):
        w = worlds(rng, REPS, g_tgt)
        r = np.sqrt(math.log(2 / ALPHA) / (2 * w["n"]))
        fa = act(w["Mh"] - r - beta, w["Mh"] + r + beta)
        c = worlds(rng, (REPS, NCAL), g_dev)
        eps = np.sort(np.abs(c["est"] - c["B"]), 1)[:, math.ceil((NCAL + 1) * (1 - ALPHA)) - 1]
        ka = act(w["est"] - eps, w["est"] + eps)
        rows.append(dict(scenario=name, g_dev=g_dev, g_target=g_tgt, beta=beta, mean_epsilon=float(eps.mean()),
                         kga_inclusion=float((np.abs(w["est"] - w["B"]) <= eps).mean()),
                         frontier=summary(fa, w["Delta"]), kga=summary(ka, w["Delta"]), kga_vs_cell=summary(ka, w["B"]),
                         point=summary(np.sign(w["est"]).astype(int), w["Delta"]),
                         same_action=float((fa == ka).mean()), opposite_commitments=float((fa * ka == -1).mean()),
                         kga_commits_frontier_abstains=float(((ka != 0) & (fa == 0)).mean()),
                         frontier_commits_kga_abstains=float(((fa != 0) & (ka == 0)).mean())))
    OUT.mkdir(exist_ok=True)
    (OUT / "e7_frontier_vs_kga.json").write_text(json.dumps(dict(status="SYNTHETIC", reps=REPS, m=m, n_cal=NCAL, rows=rows), indent=1) + "\n")
    for r in rows:
        print(r["scenario"], f"eps={r['mean_epsilon']:.4f} incl={r['kga_inclusion']:.3f} same={r['same_action']:.3f} opp={r['opposite_commitments']:.4f} "
              f"K-only={r['kga_commits_frontier_abstains']:.3f} F-only={r['frontier_commits_kga_abstains']:.3f}")
        for k in ("frontier", "kga", "kga_vs_cell", "point"):
            print("   ", k, {a: round(b, 4) for a, b in r[k].items()})


if __name__ == "__main__":
    main()
