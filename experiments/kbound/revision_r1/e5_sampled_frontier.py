#!/usr/bin/env python3
"""Illustration of the sampled frontier gate (Supplementary Section S1.6).

DESIGN, FIXED BEFORE THE FIRST EXECUTION
Part A, synthetic: known d, M and gamma; the declared beta is either honest
(|gamma| <= beta) or understated. Frequencies are compared with alpha.

Part B, CCT-20 (argv[1] = public evidence bundle), retrospective:
  task     one class versus the rest, from the recorded 16-way logits
  f0, fa   1[p(class) > 1/2] for the recorded frozen / Tent predictor
  score s  mean of the two predictors' probability for fa's class
  beta     exact-rank 90% value over the nine calibration locations of the
           per-location maximum over five checkpoints of |gamma_hat| -- the same
           aggregation as the locked KGA radius. Transfer to target locations is
           an ASSUMPTION; the target residual is reported to check it.
  inputs   first evaluation frame of each sequence, one draw per sequence, because
           the proposition assumes independent inputs
  alpha    0.10; target labels are used only for scoring
  outcome  measured benefit on the same first-frame images

AMENDMENT (before any target result was computed). The first design used "animal
present" and a logistic score fitted on the two FIT locations. It could not run:
the predictors disagreed on 0-3 sequences per FIT cell. The class is now chosen by
a label-free development rule, the largest median disagreement count over the 45
calibration cells, and the score needs no fitting. All 16 classes are reported.
Sensitivity: beta from 0 to 0.5. KGA is not recomputed for this binary task.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"
ALPHA = 0.10


def gate(mhat, n, beta):
    r = math.sqrt(math.log(2 / ALPHA) / (2 * n)) if n else math.inf
    return "ADAPT" if n and mhat - r > beta else "FREEZE" if n and mhat + r < -beta else "ABSTAIN"


def synthetic():
    """Bernoulli scores with mean 1/2 + M (largest variance on [0, 1]); d = 0.2."""
    rng, rows, d, reps = np.random.default_rng(20261227), [], 0.2, 20_000
    for beta, gamma in ((0.05, 0.0), (0.05, -0.05), (0.05, -0.10), (0.10, -0.05), (0.10, -0.10), (0.10, -0.20)):
        for M in (0.05, 0.08, 0.15, 0.25):
            for m in (500, 2000, 10000):
                n = rng.binomial(m, d, reps)
                mu = 0.5 + M
                mh = rng.binomial(n, mu) / n - 0.5
                a = mh - np.sqrt(math.log(2 / ALPHA) / (2 * n)) > beta
                f = mh + np.sqrt(math.log(2 / ALPHA) / (2 * n)) < -beta
                D = 2 * d * (M + gamma)
                rows.append(dict(beta=beta, gamma=gamma, honest=abs(gamma) <= beta, M=M, m=m, benefit=D,
                                 inside_frontier=M > beta, adapt=float(a.mean()), freeze=float(f.mean()),
                                 abstain=float((~a & ~f).mean()),
                                 false_adapt=float(a.mean()) if D <= 1e-12 else 0.0))
    return rows


def probs(rows, key):
    z = np.array([r[key] for r in rows], float)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def cells16(rows, truth):
    """Per-class binary summaries on the first frame of every sequence."""
    first = {}
    for r in rows:
        first.setdefault(r["sequence_id"], r)
    rows = list(first.values())
    P0, PA = probs(rows, "frozen_logits"), probs(rows, "adapted_logits")
    sets = [truth(r) for r in rows]
    out = []
    for c in range(16):
        p0, pa, y = P0[:, c], PA[:, c], np.array([c in q for q in sets])
        f0, fa = p0 > .5, pa > .5
        D = f0 != fa
        s = np.where(fa, p0 + pa, 2 - p0 - pa)[D] / 2
        n, nD = len(rows), int(D.sum())
        benefit = float((fa == y).mean() - (f0 == y).mean())
        M = float(s.mean() - .5) if nD else None
        g = float((fa == y)[D].mean() - s.mean()) if nD else None
        assert not nD or abs(benefit - 2 * nD / n * (M + g)) < 1e-9, "disagreement identity failed"
        out.append(dict(n=n, nD=nD, M=M, gamma=g, benefit=benefit, prevalence=float(y.mean()),
                        radius=math.sqrt(math.log(2 / ALPHA) / (2 * nD)) if nD else None))
    return out


def cct(bundle):
    ann, raw, names = {}, [], {}
    for p in sorted({o["bundle_path"] for o in json.loads((bundle / "manifest.json").read_text())["objects"]}):
        if (bundle / p).open("rb").read(1) != b"{":
            continue
        d = json.loads((bundle / p).read_text())
        if d.get("schema") == "kbound_cct20_source_preflight_v1":
            idx = {int(k): v for k, v in d["category_id_to_output_index"].items()}
        elif "annotations" in d and {i["location"] for i in d["images"]} == {0, 7, 28, 40, 46, 78, 100, 105, 130}:
            cat = {c["id"]: c["name"] for c in d["categories"]}
            for a in d["annotations"]:
                ann.setdefault(a["image_id"], set()).add(a["category_id"])
        elif d.get("schema") in ("kbound_cct20_development_trace_v1", "kbound_cct20_label_free_prediction_cell_v1"):
            raw.append(d)
    names = {v: cat[k] for k, v in idx.items()}
    cal, tgt = {}, {}
    for d in raw:
        if d.get("role") == "development_calibration":
            cal[d["calibration_unit"].split(":")[1], d["checkpoint_id"]] = cells16(d["evaluation_rows"], lambda r: set(r["ground_truth_output_indices"]))
        elif "role" not in d:
            tgt[str(d["location_id"]), str(d["checkpoint_seed"])] = cells16(
                [r for r in d["rows"] if r["role"] == "evaluation"], lambda r: {idx[c] for c in ann[r["image_id"]]})
    assert len(cal) == len(tgt) == 45
    med = {c: float(np.median([v[c]["nD"] for v in cal.values()])) for c in range(16)}
    chosen = max(med, key=lambda c: (med[c], -c))

    def analyse(c):
        per = {}
        for (u, _), v in cal.items():
            per[u] = max(per.get(u, 0.0), abs(v[c]["gamma"]) if v[c]["nD"] else 0.0)
        beta = sorted(per.values())[math.ceil(10 * (1 - ALPHA)) - 1]
        T = [dict(location=u, checkpoint=k, **v[c]) for (u, k), v in sorted(tgt.items(), key=lambda t: (int(t[0][0]), t[0][1]))]

        def tally(b):
            a = [gate(x["M"], x["nD"], b) if x["nD"] else "ABSTAIN" for x in T]
            return dict(beta=float(b), adapt=a.count("ADAPT"), freeze=a.count("FREEZE"), abstain=a.count("ABSTAIN"),
                        false_adapt=sum(q == "ADAPT" and x["benefit"] <= 0 for q, x in zip(a, T, strict=False)),
                        false_freeze=sum(q == "FREEZE" and x["benefit"] >= 0 for q, x in zip(a, T, strict=False)),
                        residual_within_beta=int(sum(x["nD"] > 0 and abs(x["gamma"]) <= b for x in T)))
        # Bridge to KGA (added after the frontier result was seen): with the plug-in
        # score 2*d*M as benefit estimate, the KGA residual is exactly 2*d*|gamma|.
        plug = lambda x: 2 * x["nD"] / x["n"] * x["M"] if x["nD"] else 0.0  # noqa: E731
        res = {}
        for (u, _), v in cal.items():
            res[u] = max(res.get(u, 0.0), abs(plug(v[c]) - v[c]["benefit"]))
        eps = sorted(res.values())[math.ceil(10 * (1 - ALPHA)) - 1]
        act = ["ADAPT" if plug(x) - eps > 0 else "FREEZE" if plug(x) + eps < 0 else "ABSTAIN" for x in T]
        bridge = dict(epsilon=eps, max_abs_estimate=max(abs(plug(x)) for x in T), adapt=act.count("ADAPT"), freeze=act.count("FREEZE"),
                      abstain=act.count("ABSTAIN"), covered=int(sum(abs(plug(x) - x["benefit"]) <= eps for x in T)))
        g = [x for x in T if x["nD"]]
        return dict(class_name=names[c], median_calibration_disagreements=med[c], beta=beta, calibration_max_abs_gamma=per,
                    target_benefit_signs=[sum(x["benefit"] > 0 for x in T), sum(x["benefit"] == 0 for x in T), sum(x["benefit"] < 0 for x in T)],
                    target_abs_M=[min(abs(x["M"]) for x in g), max(abs(x["M"]) for x in g)] if g else None,
                    target_abs_gamma=[min(abs(x["gamma"]) for x in g), max(abs(x["gamma"]) for x in g)] if g else None,
                    target_nonempty=len(g), kga_on_plugin=bridge, declared=tally(beta), sweep=[tally(b) for b in np.round(np.arange(0, .501, .05), 2)], target=T)
    return dict(chosen_class=names[chosen], primary=analyse(chosen),
                all_classes=[{k: v for k, v in analyse(c).items() if k != "sweep"} for c in range(16)])


if __name__ == "__main__":
    res = dict(status="SYNTHETIC_AND_RETROSPECTIVE_ILLUSTRATION", alpha=ALPHA, synthetic=synthetic(), cct20=cct(Path(sys.argv[1])))
    OUT.mkdir(exist_ok=True)
    (OUT / "e5_sampled_frontier.json").write_text(json.dumps(res, indent=1, default=lambda x: x.item()) + "\n")
    for r in res["synthetic"]:
        print(*(f"{k}={round(v, 4) if isinstance(v, float) else v}" for k, v in r.items()))
    q = res["cct20"]["primary"]
    print({k: v for k, v in q.items() if k not in ("sweep", "target")})
    for s in q["sweep"]:
        print(s)
    for x in q["target"]:
        print(*(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in x.items()))
    for a in res["cct20"]["all_classes"]:
        print(a["class_name"], a["median_calibration_disagreements"], round(a["beta"], 3), a["target_benefit_signs"], a["target_abs_M"], a["declared"])
