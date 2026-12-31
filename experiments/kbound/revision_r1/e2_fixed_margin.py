#!/usr/bin/env python3
"""Fixed margins versus calibrated radii on identical predictions.

Part 1 uses the published Tent cells and shows what the row labelled
"fixed margin 0.02" actually used. Part 2 applies the same fixed margins to
other candidates, to held-out corruption types, and to ImageNet-C.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_coverage_factorial import OUT, ROOT, fit_eval, load, primary_folds  # noqa: E402

from kga.crossfit import controlled_grid_crossfit  # noqa: E402

MARGINS = (0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.05)


def score(p, r, B):
    a, f = p - r > 0, p + r < 0
    harm, forgone = np.maximum(-B, 0) * a, np.maximum(B, 0) * ~a
    return dict(adapt=int(a.sum()), freeze=int(f.sum()), abstain=int((~a & ~f).sum()),
                false_adapt=int((a & (B <= 0)).sum()), false_freeze=int((f & (B >= 0)).sum()),
                harmful_adapt=int((a & (B < 0)).sum()), regret=float((harm + forgone).mean()),
                loss_harm5=float((5 * harm + forgone).mean()))


def table(p, r, B):
    return dict(n=len(B), median_radius=float(np.median(r)), mean_radius=float(r.mean()), min_radius=float(r.min()),
                max_radius=float(r.max()), kga=score(p, r, B), margins={str(m): score(p, np.full(len(p), m), B) for m in MARGINS})


out = {}
c = [json.loads(x) for x in (ROOT / "docs/research/kbound/paper/generated/current_cifar_baselines_20260912/cells.jsonl").open()]
p, r, B = (np.array([x[k] for x in c]) for k in ("current_prediction", "current_radius", "B"))
pub = table(p, r, B)
k = np.array([x["policy_actions"]["current_kga"] for x in c])
assert [(k == a).sum() for a in ("ADAPT", "FREEZE", "ABSTAIN")] == [1094, 334, 732]
m = float(np.median(r))
pub["published_row_margin"] = m
pub["published_row"] = score(p, np.full(len(p), m), B)
assert (pub["published_row"]["adapt"], pub["published_row"]["freeze"], pub["published_row"]["abstain"]) == (1090, 328, 742)
act = lambda q: np.where(p > q, 1, np.where(p < -q, -1, 0))  # noqa: E731
pub["cells_differing_from_kga"] = {"published_row": int((act(m) != act(r)).sum()), "margin_0.02": int((act(0.02) != act(r)).sum())}
ff = [i for i in range(len(p)) if act(m)[i] == -1 and B[i] >= 0]
pub["published_row_false_freeze_cells"] = [dict(condition=c[i]["condition"], seed=c[i]["seed"], B=B[i], prediction=p[i], kga_radius=r[i]) for i in ff]
out["cifar10c/tent published cells"] = pub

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
        out[f"cifar10c/{cand} {hold}-held-out replay"] = table(p, r, B)

# ImageNet-C uses the canonical cross-fit (27 cells per seed). The published
# panel, produced on macOS/arm64, has one Tent ADAPT fewer.
SRC = ROOT / "experiments/kbound/results/reconciled_panels_v1/source/imagenetc"
for cand in ("tent", "eata", "sar"):
    P, R, Y = [], [], []
    for f in sorted(SRC.glob(f"per_condition_imagenetc_{cand}_seed*.json")):
        q = json.loads(f.read_text())["records"]
        res = controlled_grid_crossfit([x["Z"] for x in q], [x["B"] for x in q], alpha=0.10,
                                       sample_ids=[f"{cand}|seed={x['seed']}|condition={x['condition']}" for x in q])
        P.append(res.prediction); R.append(res.radius); Y.append(np.array([x["B"] for x in q]))
    out[f"imagenetc/{cand} canonical replay"] = table(np.concatenate(P), np.concatenate(R), np.concatenate(Y))

(OUT / "e2_fixed_margin.json").write_text(json.dumps(dict(status="RETROSPECTIVE_DESCRIPTIVE", panels=out), indent=1) + "\n")
for name, t in out.items():
    print(f"\n{name} n={t['n']} radius med={t['median_radius']:.4f} [{t['min_radius']:.4f},{t['max_radius']:.4f}]")
    for lab, s in [("KGA", t["kga"])] + ([("published row", t["published_row"])] if "published_row" in t else []) + list(t["margins"].items()):
        print(f"  {lab:14} {s['adapt']:4}/{s['freeze']:3}/{s['abstain']:4} FA={s['false_adapt']:3} (harm {s['harmful_adapt']:3}) FF={s['false_freeze']:3} "
              f"regret={100*s['regret']:.4f}pp L5={100*s['loss_harm5']:.4f}pp")
print(pub["cells_differing_from_kga"], pub["published_row_false_freeze_cells"])
