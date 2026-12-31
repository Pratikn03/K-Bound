#!/usr/bin/env python3
"""Natural shift: KGA scored on domains and hospitals it was not fitted or calibrated on.

DESIGN, FIXED BEFORE THE FIRST EXECUTION. Retrospective: all records were already
opened. Estimator: the primary GBRT (250 trees, depth 2, rate 0.05, subsample 0.8,
seed 0). Radius: exact-rank split conformal at alpha = 0.10 on a calibration set
disjoint from the fitting set. One model per adaptation candidate; every recorded
candidate is reported, with no selection.

Office-Home (source Real World; targets Art, Clipart, Product; 14 candidates;
two stream seeds of one source checkpoint):
  A. validation -> test: fit on validation cells of stream seed 0, calibrate on
     validation cells of stream seed 1, score every test cell once.
  B. held-out domain: for each target domain, fit and calibrate as in A but only
     on validation cells of the other two domains; score the test cells of the
     held-out domain. No cell from the scored domain is used.

Camelyon17 B-v2 (Tent, EATA, SAR; three run seeds; groups id_val = training
hospitals, val = validation hospital, test = test hospital):
  C. held-out hospital group: for each group and each scored seed, fit on the
     other two groups in the lowest other seed, calibrate on the other two groups
     in the remaining seed, and score the held-out group in the scored seed.

Comparator (added after the first execution, before any text was written): a
fixed policy per candidate chosen from the same development cells, ADAPT if
their mean measured benefit is positive and FREEZE otherwise.

Reported per candidate: benefit signs, A/F/U, false ADAPT (B <= 0), false FREEZE
(B >= 0), interval inclusion, and regret of KGA, always-adapt and always-freeze.
Cells share checkpoints and images; rates are descriptive.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "experiments/kbound/results/reconciled_panels_v1/source"
OUT = Path(__file__).resolve().parent / "results"
ALPHA = 0.10


def gate(fit, cal, score):
    X = lambda q: np.array([r["Z"] for r in q], float)  # noqa: E731
    Y = lambda q: np.array([r["B"] for r in q], float)  # noqa: E731
    m = GradientBoostingRegressor(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0).fit(X(fit), Y(fit))
    res = np.sort(np.abs(m.predict(X(cal)) - Y(cal)))
    k = int(np.ceil((len(res) + 1) * (1 - ALPHA)))
    eps = float(res[k - 1]) if k <= len(res) else float("inf")
    fixed = float(np.mean(np.concatenate([Y(fit), Y(cal)]))) > 0
    return [dict(B=r["B"], pred=float(p), eps=eps, n_fit=len(fit), n_cal=len(cal), fixed_adapt=fixed) for r, p in zip(score, m.predict(X(score)), strict=True)]


def summary(cells):
    B, p, e = (np.array([c[k] for c in cells]) for k in ("B", "pred", "eps"))
    a, f = p - e > 0, p + e < 0
    fx = np.array([c["fixed_adapt"] for c in cells])
    reg = lambda act: float((np.maximum(B, 0) - B * act).mean())  # noqa: E731
    return dict(n=len(B), helpful=int((B > 0).sum()), harmful=int((B < 0).sum()), zero=int((B == 0).sum()),
                adapt=int(a.sum()), freeze=int(f.sum()), abstain=int((~a & ~f).sum()),
                false_adapt=int((a & (B <= 0)).sum()), false_freeze=int((f & (B >= 0)).sum()),
                inclusion=float((np.abs(p - B) <= e).mean()), mean_epsilon=float(e.mean()), mean_benefit=float(B.mean()),
                regret_kga=reg(a), regret_fixed=reg(fx), fixed_adapt=int(fx.sum()), fixed_false_adapt=int((fx & (B <= 0)).sum()),
                fixed_false_freeze=int((~fx & (B > 0)).sum()), harm_kga=float((np.maximum(-B, 0) * a).mean()), harm_fixed=float((np.maximum(-B, 0) * fx).mean()), regret_adapt=reg(np.ones(len(B), bool)), regret_freeze=reg(np.zeros(len(B), bool)),
                n_fit=int(cells[0]["n_fit"]), n_cal=int(cells[0]["n_cal"]))


def officehome():
    val = json.loads((SRC / "officehome/calibration_seed01.json").read_text())["records"]
    test = json.loads((SRC / "officehome/test_seed01.json").read_text())["records"]
    A, Bd = {}, {}
    for c in sorted({r["candidate"] for r in val}):
        v, t = [r for r in val if r["candidate"] == c], [r for r in test if r["candidate"] == c]
        A[c] = gate([r for r in v if r["seed"] == 0], [r for r in v if r["seed"] == 1], t)
        cells = []
        for d in sorted({r["domain"] for r in t}):
            o = [r for r in v if r["domain"] != d]
            cells += gate([r for r in o if r["seed"] == 0], [r for r in o if r["seed"] == 1], [r for r in t if r["domain"] == d])
        Bd[c] = cells
    return A, Bd


def camelyon():
    out = {}
    for c in ("tent", "eata", "sar"):
        rows = [r for s in range(3) for r in json.loads((SRC / f"camelyon17_b_v2/per_condition_camelyon17_{c}_seed{s}.json").read_text())["records"]]
        grp = lambda r: r["condition"].split("|")[0]  # noqa: E731
        cells, by = [], {}
        for h in ("id_val", "val", "test"):
            for s in range(3):
                a, b = [x for x in range(3) if x != s]
                q = gate([r for r in rows if r["seed"] == a and grp(r) != h], [r for r in rows if r["seed"] == b and grp(r) != h],
                         [r for r in rows if r["seed"] == s and grp(r) == h])
                cells += q
                by.setdefault(h, []).extend(q)
        out[c] = dict(all=cells, by_group=by)
    return out


def pooled(d):
    return summary([x for v in d.values() for x in v])


if __name__ == "__main__":
    A, Bd = officehome()
    C = camelyon()
    res = dict(status="RETROSPECTIVE_DESCRIPTIVE", alpha=ALPHA,
               officehome_validation_to_test=dict(by_candidate={c: summary(v) for c, v in A.items()}, pooled=pooled(A)),
               officehome_heldout_domain=dict(by_candidate={c: summary(v) for c, v in Bd.items()}, pooled=pooled(Bd)),
               camelyon17_heldout_hospital_group={c: dict(all=summary(v["all"]), by_group={h: summary(q) for h, q in v["by_group"].items()}) for c, v in C.items()})
    OUT.mkdir(exist_ok=True)
    (OUT / "e10_natural_heldout.json").write_text(json.dumps(res, indent=1) + "\n")

    def show(name, s):
        print(f"  {name:26} n={s['n']:3} +{s['helpful']:3}/-{s['harmful']:3} A/F/U {s['adapt']:3}/{s['freeze']:3}/{s['abstain']:3} fA {s['false_adapt']} fF {s['false_freeze']} "
              f"incl {100 * s['inclusion']:5.1f} eps {s['mean_epsilon']:.3f} regret K/A/F/fixed {100 * s['regret_kga']:.2f}/{100 * s['regret_adapt']:.2f}/{100 * s['regret_freeze']:.2f}/{100 * s['regret_fixed']:.2f} fixed A {s['fixed_adapt']} fA {s['fixed_false_adapt']} missed {s['fixed_false_freeze']} harm K/fx {100 * s['harm_kga']:.3f}/{100 * s['harm_fixed']:.3f} fit/cal {s['n_fit']}/{s['n_cal']}")
    for key in ("officehome_validation_to_test", "officehome_heldout_domain"):
        print(key)
        for c, s in res[key]["by_candidate"].items():
            show(c, s)
        show("POOLED", res[key]["pooled"])
    print("camelyon17_heldout_hospital_group")
    for c, v in res["camelyon17_heldout_hospital_group"].items():
        show(c, v["all"])
        for h, s in v["by_group"].items():
            show(f"   {c}/{h}", s)
