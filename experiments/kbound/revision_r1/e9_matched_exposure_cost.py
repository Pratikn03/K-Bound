#!/usr/bin/env python3
"""KGA against simpler rules at equal ADAPT exposure and under different harm costs.

All rules use the same benefit predictions, so they have the same computational
cost: one candidate construction and one feature extraction per cell.

Matched exposure: the point rule is restricted to its k highest predictions,
where k is the number of KGA ADAPT decisions (ties broken by cell order).
Cost: loss = lambda * (harm from accepted harmful updates) + forgone benefit,
for lambda from 1 to 50. break_even is the lambda above which KGA has lower
loss than the unrestricted point rule.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_coverage_factorial import OUT, ROOT, fit_eval, load, primary_folds  # noqa: E402

from kga.crossfit import controlled_grid_crossfit  # noqa: E402

LAMBDAS = (1, 2, 5, 10, 20, 50)


def parts(adapt, B):
    return float((np.maximum(-B, 0) * adapt).mean()), float((np.maximum(B, 0) * ~adapt).mean())


def panel(p, r, B):
    kga = p - r > 0
    k = int(kga.sum())
    topk = np.zeros(len(p), bool)
    topk[np.argsort(-p, kind="stable")[:k]] = True
    rules = {"always_adapt": np.ones(len(p), bool), "always_freeze": np.zeros(len(p), bool), "point": p > 0,
             "margin_0.02": p > 0.02, "kga": kga, "point_top_k": topk}
    out = dict(n=len(p), k=k, overlap_kga_topk=int((kga & topk).sum()))
    for name, a in rules.items():
        h, f = parts(a, B)
        out[name] = dict(adapt=int(a.sum()), false_adapt=int((a & (B <= 0)).sum()), harmful_adapt=int((a & (B < 0)).sum()),
                         harm=h, forgone=f, loss={str(lam): lam * h + f for lam in LAMBDAS})
    dh, df = out["point"]["harm"] - out["kga"]["harm"], out["kga"]["forgone"] - out["point"]["forgone"]
    out["break_even_lambda_point_vs_kga"] = df / dh if dh > 0 else None
    return out


res = {}
for cand in ("tent", "eata", "sar"):
    rows = load(cand)
    B = np.array([q["B"] for q in rows])
    for hold in ("cell", "family"):
        p, r = np.empty(len(rows)), np.empty(len(rows))
        for seed in range(5):
            idx = [i for i, q in enumerate(rows) if q["seed"] == seed]
            sub = [rows[i] for i in idx]
            for fit, cal, sc in primary_folds(sub, hold, 0):
                g = [idx[i] for i in sc]
                p[g], r[g] = fit_eval([sub[i] for i in fit], [sub[i] for i in cal], [sub[i] for i in sc], "A", "B")[:2]
        res[f"cifar10c/{cand}/{hold}"] = panel(p, r, B)
SRC = ROOT / "experiments/kbound/results/reconciled_panels_v1/source/imagenetc"
for cand in ("tent", "eata", "sar"):
    P, Rr, Y = [], [], []
    for f in sorted(SRC.glob(f"per_condition_imagenetc_{cand}_seed*.json")):
        q = json.loads(f.read_text())["records"]
        c = controlled_grid_crossfit([x["Z"] for x in q], [x["B"] for x in q], alpha=0.10,
                                     sample_ids=[f"{cand}|seed={x['seed']}|condition={x['condition']}" for x in q])
        P.append(c.prediction); Rr.append(c.radius); Y.append(np.array([x["B"] for x in q]))
    res[f"imagenetc/{cand}/cell"] = panel(np.concatenate(P), np.concatenate(Rr), np.concatenate(Y))
(OUT / "e9_matched_exposure_cost.json").write_text(json.dumps(dict(status="RETROSPECTIVE_DESCRIPTIVE", lambdas=LAMBDAS, panels=res), indent=1) + "\n")
for name, t in res.items():
    print(f"\n{name} n={t['n']} k={t['k']} overlap={t['overlap_kga_topk']} break-even lambda={t['break_even_lambda_point_vs_kga']}")
    for rule in ("always_adapt", "always_freeze", "point", "margin_0.02", "kga", "point_top_k"):
        s = t[rule]
        print(f"  {rule:13} A={s['adapt']:4} fA={s['false_adapt']:3} harm={100 * s['harm']:.4f} forgone={100 * s['forgone']:.4f} loss:", *(f"{100 * s['loss'][str(lam)]:.3f}" for lam in LAMBDAS))
