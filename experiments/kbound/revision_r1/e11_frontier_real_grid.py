#!/usr/bin/env python3
"""The population frontier rule on the real CIFAR-10-C grid, against KGA.

Executes the design sketched in docs/research/kbound/scripts/frontier_sweep.py,
which was never run. DESIGN, FIXED BEFORE THE FIRST EXECUTION. Retrospective.

For every candidate (Tent, EATA, SAR), stream seed and held-out corruption t:

  Margin M   An isotonic map from mean confidence to accuracy is fitted on the
             cells of the five other corruptions (frozen and adapted pooled).
             M = map(post-adapt confidence) - map(pre-adapt confidence) on the
             cells of t. M uses no label from corruption t. It is on the
             accuracy scale, so Delta = M + gamma defines the residual gamma.
  Budget     beta is declared before t is scored, from development data only:
             each of the five development corruptions u is held out in turn
             (map fitted on the other four), and beta_t is the largest of the
             five 90th-percentile values of |gamma| so obtained. A fixed grid
             beta in {0, 0.02, 0.05, 0.10, 0.20} is reported alongside.
  Rule       ADAPT if M > beta, FREEZE if M < -beta, otherwise ABSTAIN. Given
             |gamma| <= beta this is sufficient for the sign of Delta; the
             exactness result of the paper is for the binary case. Sampling
             error within a cell is ignored.
  KGA        primary regressor settings, fitted and calibrated within the same
             seed on the five other corruptions (30% calibration), alpha = 0.10.

Reported: corr(M, Delta), the share of cells with |gamma| <= beta, actions,
wrong-direction decisions, regret, and agreement between the two rules.
The script reports whatever it finds.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_coverage_factorial import OUT, fit_eval, load, primary_folds  # noqa: E402

PRE_CONF, POST_CONF = 1, 4
BETAS = (0.0, 0.02, 0.05, 0.10, 0.20)


def margin(dev, tgt):
    conf = np.concatenate([[r["z"][PRE_CONF] for r in dev], [r["z"][POST_CONF] for r in dev]])
    acc = np.concatenate([[r["frozen_score"] for r in dev], [r["candidate_score"] for r in dev]])
    ir = IsotonicRegression(out_of_bounds="clip").fit(conf, acc)
    return ir.predict([r["z"][POST_CONF] for r in tgt]) - ir.predict([r["z"][PRE_CONF] for r in tgt])


def act(lo, hi):
    return np.where(lo > 0, 1, np.where(hi < 0, -1, 0))


def score(a, B):
    wrong = ((a == 1) & (B <= 0)) | ((a == -1) & (B >= 0))
    return dict(adapt=int((a == 1).sum()), freeze=int((a == -1).sum()), abstain=int((a == 0).sum()),
                false_adapt=int(((a == 1) & (B <= 0)).sum()), false_freeze=int(((a == -1) & (B >= 0)).sum()),
                wrong=float(wrong.mean()), commit=float((a != 0).mean()), regret=float((np.maximum(B, 0) - B * (a == 1)).mean()))


res = {}
for cand in ("tent", "eata", "sar"):
    rows = load(cand)
    n = len(rows)
    B = np.array([r["B"] for r in rows])
    M, beta, kp, kr = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for seed in range(5):
        idx = [i for i, r in enumerate(rows) if r["seed"] == seed]
        sub = [rows[i] for i in idx]
        envs = sorted({r["environment"] for r in sub})
        for t in envs:
            dev = [r for r in sub if r["environment"] != t]
            g = [i for i, r in zip(idx, sub, strict=True) if r["environment"] == t]
            M[g] = margin(dev, [rows[i] for i in g])
            q = []
            for u in envs:
                if u != t:
                    inner = [r for r in dev if r["environment"] == u]
                    gam = np.array([r["B"] for r in inner]) - margin([r for r in dev if r["environment"] != u], inner)
                    q.append(np.quantile(np.abs(gam), 0.9, method="higher"))
            beta[g] = max(q)
        for fit, cal, sc in primary_folds(sub, "family", 0):
            g = [idx[i] for i in sc]
            kp[g], kr[g] = fit_eval([sub[i] for i in fit], [sub[i] for i in cal], [sub[i] for i in sc], "A", "B")[:2]
    gam = B - M
    kga = act(kp - kr, kp + kr)
    out = dict(n=n, corr_M_Delta=float(np.corrcoef(M, B)[0, 1]),
               corr_by_seed=[float(np.corrcoef(M[[i for i, r in enumerate(rows) if r["seed"] == s]], B[[i for i, r in enumerate(rows) if r["seed"] == s]])[0, 1]) for s in range(5)],
               abs_M_quantiles={q: float(np.quantile(np.abs(M), q)) for q in (.5, .9)}, abs_gamma_quantiles={q: float(np.quantile(np.abs(gam), q)) for q in (.5, .9, 1.0)},
               abs_benefit_median=float(np.median(np.abs(B))), declared_beta_range=[float(beta.min()), float(beta.max())], kga=score(kga, B),
               kga_inclusion=float((np.abs(kp - B) <= kr).mean()), point=score(np.sign(kp).astype(int), B), rules=[])
    for name, b in [("declared", beta)] + [(f"{x:.2f}", np.full(n, x)) for x in BETAS]:
        f = act(M - b, M + b)
        out["rules"].append(dict(beta=name, holds=float((np.abs(gam) <= b).mean()), frontier=score(f, B),
                                 same_action=float((f == kga).mean()), opposite=float((f * kga == -1).mean()),
                                 frontier_only_commit=float(((f != 0) & (kga == 0)).mean()), kga_only_commit=float(((kga != 0) & (f == 0)).mean())))
    res[cand] = out
(OUT / "e11_frontier_real_grid.json").write_text(json.dumps(dict(status="RETROSPECTIVE_DESCRIPTIVE", candidates=res), indent=1) + "\n")
for c, o in res.items():
    k = o["kga"]
    print(f"\n{c}: corr(M,Delta)={o['corr_M_Delta']:.3f} by seed {[round(x, 3) for x in o['corr_by_seed']]} |M| med {o['abs_M_quantiles'][0.5]:.3f} |gamma| med/90 {o['abs_gamma_quantiles'][0.5]:.3f}/{o['abs_gamma_quantiles'][0.9]:.3f} "
          f"|B| med {o['abs_benefit_median']:.3f} declared beta {o['declared_beta_range']}")
    print(f"  KGA (held-out type): {k['adapt']}/{k['freeze']}/{k['abstain']} fA {k['false_adapt']} fF {k['false_freeze']} regret {100 * k['regret']:.3f} incl {100 * o['kga_inclusion']:.1f} | point wrong {100 * o['point']['wrong']:.2f} regret {100 * o['point']['regret']:.3f}")
    for r in o["rules"]:
        f = r["frontier"]
        print(f"  beta={r['beta']:>8} holds {100 * r['holds']:5.1f}% | {f['adapt']:4}/{f['freeze']:4}/{f['abstain']:4} fA {f['false_adapt']:3} fF {f['false_freeze']:3} wrong {100 * f['wrong']:5.2f}% regret {100 * f['regret']:.3f} | "
              f"same {100 * r['same_action']:.1f}% opp {100 * r['opposite']:.2f}% F-only {100 * r['frontier_only_commit']:.1f}% K-only {100 * r['kga_only_commit']:.1f}%")
