#!/usr/bin/env python3
"""How the declared residual budget beta moves the frontier's three regions.

Reads e5_sampled_frontier.json (CCT-20, 16 one-versus-rest tasks x 45 target
cells, first frame per sequence). For each beta it reports, over all task-cells
with at least one disagreement:
  holds        share whose realized |gamma_hat| is within beta (the assumption)
  margin rule  commit iff |M_hat| > beta (no sampling allowance)
  sampled gate commit iff |M_hat| - r_M > beta (Proposition S2, alpha = 0.10)
and, for each rule, the share committed and the share committed in the wrong
direction. Retrospective and descriptive: task-cells share images.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "results"
d = json.loads((HERE / "e5_sampled_frontier.json").read_text())["cct20"]
rows = [dict(x, task=a["class_name"], beta_transfer=a["beta"]) for a in d["all_classes"] for x in a["target"] if x["nD"]]
M, g, r, B = (np.array([x[k] for x in rows]) for k in ("M", "gamma", "radius", "benefit"))


def rule(rad, beta):
    a, f = M - rad > beta, M + rad < -beta
    return dict(commit=float((a | f).mean()), adapt=float(a.mean()), freeze=float(f.mean()),
                wrong=float(((a & (B <= 0)) | (f & (B >= 0))).mean()),
                wrong_given_commit=float(((a & (B <= 0)) | (f & (B >= 0))).sum() / max(1, (a | f).sum())))


out = dict(status="RETROSPECTIVE_DESCRIPTIVE", n_task_cells=len(rows), tasks=sorted({x["task"] for x in rows}),
           abs_gamma_quantiles={q: float(np.quantile(np.abs(g), q)) for q in (.5, .75, .9, .95, 1.0)},
           abs_margin_quantiles={q: float(np.quantile(np.abs(M), q)) for q in (.5, .75, .9, .95, 1.0)},
           transferred_beta_range=[min(x["beta_transfer"] for x in rows), max(x["beta_transfer"] for x in rows)],
           sweep=[dict(beta=float(b), holds=float((np.abs(g) <= b).mean()), margin_rule=rule(0.0, b), sampled_gate=rule(r, b))
                  for b in (0, .01, .02, .05, .1, .15, .2, .3, .4, .5)])
(HERE / "e6_beta_sweep.json").write_text(json.dumps(out, indent=1) + "\n")
print({k: v for k, v in out.items() if k != "sweep"})
for s in out["sweep"]:
    print(s["beta"], f"holds={s['holds']:.3f}", "margin", {k: round(v, 3) for k, v in s["margin_rule"].items()}, "sampled", {k: round(v, 3) for k, v in s["sampled_gate"].items()})
