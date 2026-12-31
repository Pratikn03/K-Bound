#!/usr/bin/env python3
"""S3 - sensitivity of the held-out-factor analyses to the development split.

STATUS. Retrospective and descriptive. Added in revision, after the primary results and
the stored single-split results (revision_r3_transfer_map/t1, revision_r2_controls/c3)
were known. All records were already opened.

QUESTION. t1 and c3 hold out one level of one factor of the grid, fit and calibrate KGA
on the other levels, and score the held-out level. They report ONE development split.
How far do inclusion and decision counts move under other development splits?

PIPELINE (that of t1 / c3 / e8). Stream seeds pooled; development cells split by semantic
group into fit / tune / cal = 50 / 25 / 25 (kga.calibration_value.grouped_roles; tune is
unused); GBRT configuration B of e1 (100 trees, depth 2, rate 0.05, no subsampling,
random_state 20260921); exact-rank split-conformal radius at alpha = 0.10. A decision is
ADAPT if prediction - radius > 0, FREEZE if prediction + radius < 0, otherwise ABSTAIN;
"wrong" is ADAPT with B <= 0 or FREEZE with B >= 0; "committed" is ADAPT or FREEZE.

WHAT A SPLIT VARIES. Only the assignment of development groups to fitting, tuning and
calibration: the split salt gets the suffix ":k", k = 1..30 (e1's convention). The stored
split is k = 0 (no suffix); it is reported separately and is not one of the 30.
WHAT IT DOES NOT VARY. The regressor seed and settings, the scored cells, the held-out
level, the role proportions, the records and the source checkpoint. The splits reuse
the same cells, so a range is a sensitivity range and NOT a confidence interval.

FACTORS. CIFAR-10-C (2,160 cells per candidate): corruption type, severity, adaptation
strength, batch regime, class balance, replicate, stream seed. ImageNet-C (135 cells per
candidate): corruption type, severity, class balance, stream seed (batch regime and
strength have one level there, and there is no replicate).
For replicate and stream seed the same conditions occur in every level. As in t1's strict
rows, the groups are also cut into folds (6; 3 on ImageNet-C) and a cell is scored by a
model that saw neither its level nor its condition. The main rows keep t1's fold
partition fixed, so that only the fit/tune/cal assignment changes. The secondary arm
"folds_also_varied" additionally re-draws the fold partition with the same k.

CHECK. The k = 0 results are compared with the stored t1 JSON and all differences saved.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s3_split_sensitivity.py
"""
from __future__ import annotations

import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
KB = HERE.parent
sys.path[:0] = [str(KB / "revision_r1"), str(KB / "revision_r2_controls")]
from c3_heldout_severity import load_imagenet  # noqa: E402
from e1_coverage_factorial import ALPHA, GBRT, fit_eval, load  # noqa: E402

from kga.calibration_value import digest, grouped_roles  # noqa: E402

NSPLIT = 30
CANDIDATES = ("tent", "eata", "sar")
FACTORS = {  # factor -> position in the condition string (None: taken from the record)
    "cifar10c": dict(corruption=0, severity=1, strength=4, batch_regime=2, class_balance=3, replicate=5, seed=None),
    "imagenetc": dict(corruption=0, severity=1, class_balance=4, seed=None)}
NFOLD = {"cifar10c": 6, "imagenetc": 3}
CROSSED = ("replicate", "seed")
KEYS = ("n", "included", "adapt", "freeze", "false_adapt", "false_freeze", "wrong", "committed")
NAMED = [("sar", "severity", "s1"), ("tent", "strength", "aggressive"), ("eata", "strength", "aggressive"),
         ("eata", "severity", "s1"), ("tent", "severity", "s5")]
# Ranges printed by the earlier independent verification (30 splits, condition factors).
# inclusion in percent, rounded as printed there; wrong = [min, max].
VERIFIED = {
    "inclusion": {
        "corruption": dict(tent=(60, 70), eata=(53, 66), sar=(43, 59)), "severity": dict(tent=(44, 53), eata=(21, 46), sar=(4, 9)),
        "strength": dict(tent=(31, 49), eata=(63, 79), sar=(86, 92)), "batch_regime": dict(tent=(86, 92), eata=(85, 89), sar=(88, 92)),
        "class_balance": dict(tent=(87, 92), eata=(86, 93), sar=(87, 92))},
    "imagenetc_inclusion": {
        "corruption": dict(tent=(79, 99), eata=(68, 94), sar=(61, 99)), "severity": dict(tent=(39, 83), eata=(18, 71), sar=(39, 88)),
        "class_balance": dict(tent=(56, 81), eata=(83, 98), sar=(79, 84))},
    "named_wrong": {"sar/severity/s1": (224, 224), "tent/strength/aggressive": (61, 234), "eata/strength/aggressive": (6, 65),
                    "eata/severity/s1": (0, 551), "tent/severity/s5": (1, 25)}}


def score_cells(rows, sc, dev, salt, level):
    """Fit and calibrate on `dev`, return the counts on `sc`."""
    score, roles = [rows[i] for i in sc], grouped_roles([rows[i] for i in dev], salt=salt)
    used = roles["fit"] + roles["cal"]
    assert not {r["group"] for r in used} & {r["group"] for r in score}, "group leak"
    assert level not in {r["level"] for r in used}, "level leak"
    p, e, *_ = fit_eval(roles["fit"], roles["cal"], score, "B", "y")
    B = np.array([r["B"] for r in score])
    a, f = p - e > 0, p + e < 0
    fa, ff = a & (B <= 0), f & (B >= 0)
    v = (len(B), np.abs(p - B) <= e, a, f, fa, ff, fa | ff, a | f)
    return np.array([v[0]] + [int(x.sum()) for x in v[1:]]), len(roles["fit"]), len(roles["cal"])


def one_split(rows, panel, factor, k, vary_folds):
    """Counts per held-out level for split k."""
    lab, tail = [r["level"] for r in rows], f":{k}" if k else ""
    name = "environment" if factor == "corruption" else factor
    out, sizes = {}, []
    if factor in CROSSED:
        gs = sorted({r["group"] for r in rows}, key=lambda g: digest(["score_groups", k if vary_folds else 0, g]))
        where = {g: i % NFOLD[panel] for i, g in enumerate(gs)}
        fold = [where[r["group"]] for r in rows]
        parts = range(NFOLD[panel])
    else:
        fold, parts = None, [None]
    for lev in sorted(set(lab)):
        tot = np.zeros(len(KEYS), int)
        for q in parts:
            sc = [i for i, x in enumerate(lab) if x == lev and (q is None or fold[i] == q)]
            dev = [i for i, x in enumerate(lab) if x != lev and (q is None or fold[i] != q)]
            mid = "" if q is None else f"fold{q}:"
            t, nf, nc = score_cells(rows, sc, dev, f"{name}:{lev}:{mid}all:all{tail}", lev)
            tot += t
            sizes.append((nf, nc))
        out[lev] = tot
    assert sum(t[0] for t in out.values()) == len(rows)
    return out, sizes


def rng(x):
    return dict(min=float(np.min(x)), median=float(np.median(x)), max=float(np.max(x)))


def table(stored_split, runs):
    """stored split and min / median / max over the other splits; per-split values kept."""
    def d(t):
        z = {k: int(v) for k, v in zip(KEYS, t, strict=True)}
        z["inclusion_pct"] = 100 * z["included"] / z["n"]
        return z
    r = [d(t) for t in runs]
    keep = ("inclusion_pct", "wrong", "committed", "false_adapt", "false_freeze")
    return dict(n=int(stored_split[0]), stored_split=d(stored_split), over_splits={k: rng([x[k] for x in r]) for k in keep},
                per_split={k: [x[k] for x in r] for k in ("inclusion_pct", "wrong", "committed")})


def job(args):
    panel, factor, cand, vary = args
    rows = load(cand) if panel == "cifar10c" else load_imagenet(cand)
    pos = FACTORS[panel][factor]
    for r in rows:
        r["level"] = f"seed{r['seed']}" if pos is None else r["condition"].split("|")[pos]
    ks = list(range(NSPLIT + 1))
    res, sizes = zip(*[one_split(rows, panel, factor, k, vary) for k in ks], strict=True)
    levels = sorted(res[0])
    out = dict(n_splits=NSPLIT, n_fit=[min(s[0] for z in sizes for s in z), max(s[0] for z in sizes for s in z)],
               n_cal=[min(s[1] for z in sizes for s in z), max(s[1] for z in sizes for s in z)],
               pooled=table(sum(res[0].values()), [sum(r.values()) for r in res[1:]]),
               by_level={v: table(res[0][v], [r[v] for r in res[1:]]) for v in levels})
    for v in levels:
        out["by_level"][v]["non_beneficial_cells"] = sum(r["B"] <= 0 for r in rows if r["level"] == v)
    return args, out


def compare_t1(res):
    """k = 0 against the stored single-split results of t1."""
    old = json.loads((KB / "revision_r3_transfer_map/results/t1_transfer_map.json").read_text())
    dif, n = [], 0
    for (p, f, c, vary), o in res.items():
        if vary:
            continue
        ref = old["panels"][p][f][c]
        for lev, m, w in [("POOLED", o["pooled"], ref["pooled"])] + [(v, o["by_level"][v], ref["by_level"][v]) for v in o["by_level"]]:
            s = m["stored_split"]
            pairs = dict(inclusion_pct=(s["inclusion_pct"], 100 * w["inclusion"]["value"]), adapt=(s["adapt"], w["adapt"]), freeze=(s["freeze"], w["freeze"]),
                         false_adapt=(s["false_adapt"], w["false_adapt"]), false_freeze=(s["false_freeze"], w["false_freeze"]))
            for k, (a, b) in pairs.items():
                n += 1
                if abs(a - b) > 1e-9:
                    dif.append(dict(panel=p, factor=f, candidate=c, level=lev, quantity=k, here=a, stored=b))
    return dict(values_compared=n, differences=dif, stored_versions=old["versions"])


def compare_verified(res):
    rows = []
    for block, p in (("inclusion", "cifar10c"), ("imagenetc_inclusion", "imagenetc")):
        for f, v in VERIFIED[block].items():
            for c, (lo, hi) in v.items():
                z = res[p, f, c, False]["pooled"]["over_splits"]["inclusion_pct"]
                rows.append(dict(quantity=f"{p}/{f}/{c} pooled inclusion %", verified=[lo, hi], here=[z["min"], z["max"]], agrees=abs(z["min"] - lo) <= .5 + 1e-9 and abs(z["max"] - hi) <= .5 + 1e-9))
    for key, (lo, hi) in VERIFIED["named_wrong"].items():
        c, f, v = key.split("/")
        z = res["cifar10c", f, c, False]["by_level"][v]["over_splits"]["wrong"]
        rows.append(dict(quantity=f"cifar10c/{f}/{c}/{v} wrong", verified=[lo, hi], here=[z["min"], z["max"]], agrees=[z["min"], z["max"]] == [lo, hi]))
    return rows


def main():
    jobs = [(p, f, c, False) for p in FACTORS for f in FACTORS[p] for c in CANDIDATES]
    jobs += [(p, f, c, True) for p in FACTORS for f in CROSSED if f in FACTORS[p] for c in CANDIDATES]
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(job, sorted(jobs, key=lambda j: j[1] not in CROSSED)))
    res = {j: res[j] for j in jobs}
    t1, ver = compare_t1(res), compare_verified(res)
    named = {f"{c}/{f}/{v}": res["cifar10c", f, c, False]["by_level"][v] for c, f, v in NAMED}
    payload = dict(
        analysis="S3", status="RETROSPECTIVE_DESCRIPTIVE; added in revision after the primary results were known",
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        platform=dict(system=platform.system(), machine=platform.machine()),
        alpha=ALPHA, gbrt=GBRT["B"], n_splits=NSPLIT, split_salt_suffixes=[f":{k}" for k in range(1, NSPLIT + 1)],
        split_varies="assignment of development semantic groups to fitting / tuning / calibration (50/25/25)",
        split_does_not_vary="regressor seed and settings, scored cells, held-out level, role proportions, records, source checkpoint",
        interpretation="sensitivity ranges over reused cells, not confidence intervals; the stored split (k = 0) is not among the 30",
        factors_not_assessable=dict(imagenetc=["batch_regime", "strength", "replicate"]),
        check_against_t1=t1, comparison_with_verified=ver, named_levels=named,
        panels={p: {f: {c: res[p, f, c, False] for c in CANDIDATES} for f in FACTORS[p]} for p in FACTORS},
        folds_also_varied={p: {f: {c: res[p, f, c, True] for c in CANDIDATES} for f in CROSSED if f in FACTORS[p]} for p in FACTORS})
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/s3_split_sensitivity.json").write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")

    def show(label, o):
        s, z = o["stored_split"], o["over_splits"]
        i, w, m = z["inclusion_pct"], z["wrong"], z["committed"]
        print(f"{label:44} {s['inclusion_pct']:5.1f} {s['wrong']:4}/{s['committed']:<5} | {i['min']:5.1f} {i['median']:5.1f} {i['max']:5.1f} | "
              f"{w['min']:4.0f} {w['median']:6.1f} {w['max']:4.0f} | {m['min']:5.0f} {m['median']:7.1f} {m['max']:5.0f}")
    print(f"{'':44} stored split      | inclusion % min/med/max | wrong min/med/max | committed min/med/max")
    for (p, f, c, vary), o in res.items():
        show(f"{p} {f} {c}{' (folds varied)' if vary else ''}", o["pooled"])
    for k, o in named.items():
        show(f"cifar10c level {k}", o)
    print(f"stored t1 values compared {t1['values_compared']}, different {len(t1['differences'])}")
    print(f"verified ranges compared {len(ver)}, disagreeing:", [v for v in ver if not v["agrees"]])


if __name__ == "__main__":
    main()
