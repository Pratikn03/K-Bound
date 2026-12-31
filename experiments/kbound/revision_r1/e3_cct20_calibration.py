#!/usr/bin/env python3
"""CCT-20: how residuals were aggregated, the resulting width, and coverage.

Reads the public evidence bundle (path = argv[1]). Nothing is refitted: the
sealed gate is replayed on the 45 calibration and 45 target cells. The
alternative aggregations are post hoc sensitivity rows on opened data.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

BUNDLE = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent / "results"


def objects():
    seen = set()
    for o in json.loads((BUNDLE / "manifest.json").read_text())["objects"]:
        p = BUNDLE / o["bundle_path"]
        if p in seen:
            continue
        seen.add(p)
        if p.open("rb").read(1) == b"{":
            yield json.loads(p.read_text())


def rank(res, alpha=0.10):
    r = sorted(res)
    k = math.ceil((len(r) + 1) * (1 - alpha))
    return r[k - 1] if k <= len(r) else math.inf


gate = score = None
dev, act = [], {}
for d in objects():
    s = d.get("schema")
    if s == "kbound_cct20_ridge_gate_v1":
        gate = d
    elif s == "kbound_cct20_set_valued_score_v1":
        score = d
    elif s == "kbound_cct20_development_trace_v1":
        dev.append({k: d[k] for k in ("role", "calibration_unit", "checkpoint_id", "features", "observed_benefit")})
    elif s == "kbound_cct20_label_free_prediction_cell_v1":
        act[d["location_id"], str(d["checkpoint_seed"])] = d["gate"]

R = gate["ridge"]


def predict(f):
    x = np.array([f[n] for n in gate["feature_names"]])
    return R["intercept"] + float(((x - np.array(R["fit_means"])) / np.array(R["fit_scales"])) @ np.array(R["coefficients"]))


cal = {}
for d in dev:
    if d["role"] == "development_calibration":
        cal.setdefault(d["calibration_unit"].split(":")[1], {})[d["checkpoint_id"]] = (predict(d["features"]), d["observed_benefit"])
assert len(cal) == 9 and all(len(v) == 5 for v in cal.values())
res = {u: {c: abs(p - b) for c, (p, b) in v.items()} for u, v in cal.items()}
eps = rank([max(v.values()) for v in res.values()])
assert abs(eps - gate["calibration"]["epsilon"]) < 1e-12, "sealed radius not reproduced"

cells = []
for c in score["cells"]:
    g = act[c["location_id"], str(c["checkpoint_seed"])]
    cells.append(dict(location=c["location_id"], checkpoint=str(c["checkpoint_seed"]), delta_hat=g["delta_hat"],
                      benefit=c["adaptation_benefit"], decision=c["decision"]))
assert len(cells) == 45
D = np.array([c["delta_hat"] for c in cells])
B = np.array([c["benefit"] for c in cells])
locs = np.array([c["location"] for c in cells])


def cover(e):
    ok = np.abs(D - B) <= e
    return dict(radius=float(e), width=float(2 * e), cells_covered=int(ok.sum()), cell_inclusion=float(ok.mean()),
                locations_all_covered=int(sum(ok[locs == u].all() for u in set(locs))),
                adapt=int((D - e > 0).sum()), freeze=int((D + e < 0).sum()),
                abstain=int(((D - e <= 0) & (D + e >= 0)).sum()))


allres = [r for v in res.values() for r in v.values()]
rows = {
    "locked: max over 5 checkpoints, rank 9/9 over locations": cover(eps),
    "sensitivity: mean over checkpoints, rank 9/9 over locations": cover(rank([np.mean(list(v.values())) for v in res.values()])),
    "sensitivity: 45 cells pooled as if independent, rank 42/45": cover(rank(allres)),
}
B_cal = np.array([b for v in cal.values() for _, b in v.values()])
D_cal = np.array([p for v in cal.values() for p, _ in v.values()])
mis = [c | dict(error=abs(c["delta_hat"] - c["benefit"])) for c in cells if abs(c["delta_hat"] - c["benefit"]) > eps]
out = dict(
    status="POST_HOC_DESCRIPTIVE_REPLAY_OF_SEALED_GATE", alpha=0.10, epsilon=eps, aggregation=rows,
    calibration_locations={u: dict(max_residual=max(v.values()), mean_residual=float(np.mean(list(v.values()))),
                                   min_residual=min(v.values())) for u, v in sorted(res.items(), key=lambda t: max(t[1].values()))},
    predicted_benefit=dict(cal_range=[D_cal.min(), D_cal.max()], target_range=[D.min(), D.max()], target_sd=D.std(), intercept=R["intercept"]),
    observed_benefit=dict(cal_range=[B_cal.min(), B_cal.max()], target_range=[B.min(), B.max()], target_sd=B.std()),
    correlation_target=float(np.corrcoef(D, B)[0, 1]),
    constant_predictor=dict(  # what the intercept alone would have decided
        adapt=int((R["intercept"] - eps > 0)) * 45, freeze=int(R["intercept"] + eps < 0) * 45),
    target_by_location={u: dict(mean_delta_hat=float(D[locs == u].mean()), mean_benefit=float(B[locs == u].mean()),
                                covered=int((np.abs(D - B)[locs == u] <= eps).sum())) for u in sorted(set(locs), key=int)},
    missed_cells=mis, helpful_cells=[c for c in cells if c["benefit"] > 0], abstain_cells=[c for c in cells if c["decision"] == "ABSTAIN"], cells=cells)
OUT.mkdir(exist_ok=True)
(OUT / "e3_cct20_calibration.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=1, default=lambda x: round(float(x), 5)))
