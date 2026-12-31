"""ADDED AFTER THE PLAN. Written on 30 December 2026, after the results of the CIFAR-100-C run had been read. It belongs to no plan.

Question (reviewer 3, comment 2, "genuinely independent environments"): in the run, the cells that fit and calibrate the gate and
the cells that are scored are built from the same 10,000 test images. Does the gate behave differently when the labels used for
fitting and calibration and the labels used for scoring come from separate test images?

Method. The 10,000 test images are divided at random into two halves with 50 images of each class. The run stored, for every cell,
the 2,000 scored images and the class predicted for each of them by the frozen and by the adapted model. From these the benefit of
a cell is measured twice: on its scored images of the first half and on those of the second half. The gate is then fitted and
calibrated on the benefits of one half and scored on the benefits of the other half ("separate halves"). For comparison it is also
scored on the half it was fitted on ("same half"), and on the whole pool as in the analysis ("whole pool"; these numbers must be
those of the registered analysis). Five random halvings, both directions each. The label-free features are those of the records;
they were computed during the run and are not changed. The unlabeled adaptation streams were drawn from all test images.

Designs, as in the analysis (c100_gate.py and s7_unseen_type_designs.py), written out again here so that the labels used for
fitting and calibration can differ from the labels used for scoring:
  D1  types represented: 5 folds of the cells of a stream seed; 30% of the other cells calibrate the radius.
  D2  type unseen, radius from seen types: the scored type is left out; 30% of the condition groups calibrate.
  D3  type unseen, radius from held-out types: the scored type is left out; the radius pools the errors on each other type made by
      a model fitted without that type too.

The frozen analysis modules are imported and not changed; the registered analysis is not run here.

    python3.11 -I separate_images.py RESULTS_ZIP --predictions ZIP [ZIP] --out FOLDER --registered ANALYSIS_JSON [--workers 8] [--halvings 5]
"""
import argparse
import io
import json
import math
import sys
import zipfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import c100_base as B  # noqa: E402

SEED = 20261230                                           # halving h uses SEED + h; fixed before any result of this file was seen
DESIGNS = {"D1": "types represented", "D2": "type unseen, radius from seen types", "D3": "type unseen, radius from held-out types"}
radius = lambda v: B.exact_radius(np.asarray(v, float), B.ALPHA)  # noqa: E731


# ---------------------------------------------------------------- one job: all fits of one candidate, stream seed and label vector
def fit_all(job):
    """Predictions and radii of the three designs for the cells of one stream seed, with the labels L for fitting and calibration."""
    cand, seed, Z, L, typ, grp, ids = job
    n, fit = len(L), B.s7.fit
    out = {}
    # D1 (job_d1 of c100_gate.py)
    p, r = np.full(n, np.nan), np.full(n, np.nan)
    order = B._stable_order(ids, salt="score-fold", random_state=0)
    for f in range(5):
        te = order[f::5]
        rest = sorted(set(range(n)) - set(te))
        rest = [rest[i] for i in B._stable_order([ids[i] for i in rest], salt=f"calibration-fold:{f}", random_state=0)]
        m = math.ceil(B.CAL_SHARE * len(rest))
        cal, fi = np.array(rest[:m]), np.array(rest[m:])
        model = fit(Z[fi], L[fi])
        p[te], r[te] = model.predict(Z[te]), radius(np.abs(model.predict(Z[cal]) - L[cal]))
    out["D1"] = (p, r)
    # D2 (held_out of s7_unseen_type_designs.py)
    types = B.types_of({"type": typ})
    p, r = np.full(n, np.nan), np.full(n, np.nan)
    for t in types:
        te, rest = np.flatnonzero(typ == t), np.flatnonzero(typ != t)
        groups = sorted(set(grp[rest].tolist()))
        order = [groups[i] for i in B._stable_order(groups, salt=f"calibration-groups:{cand}|seed={seed}|type={t}", random_state=0)]
        is_cal = np.isin(grp[rest], order[:int(np.ceil(B.CAL_SHARE * len(order)))])
        model = fit(Z[rest[~is_cal]], L[rest[~is_cal]])
        p[te], r[te] = model.predict(Z[te]), radius(np.abs(model.predict(Z[rest[is_cal]]) - L[rest[is_cal]]))
    out["D2"] = (p, r)
    # D3 (job_nested and nested_radii of c100_gate.py)
    N, P = np.full((n, len(types)), np.nan), np.full(n, np.nan)
    for a, t in enumerate(types):
        rest = typ != t
        P[~rest] = fit(Z[rest], L[rest]).predict(Z[~rest])
        for b, u in enumerate(types[:a]):
            keep = rest & (typ != u)
            model = fit(Z[keep], L[keep])
            N[typ == u, a], N[typ == t, b] = model.predict(Z[typ == u]), model.predict(Z[typ == t])
    res, r = np.abs(N - L[:, None]), np.full(n, np.nan)
    for a, t in enumerate(types):
        r[typ == t] = radius(res[typ != t, a])
    out["D3"] = (P, r)
    return out


# ---------------------------------------------------------------- data
def read_records(path):
    z, cells = zipfile.ZipFile(path), {}
    for name in z.namelist():                              # the records are read directly
        part = name.split("/")
        if len(part) == 4 and part[0] == "records" and part[3] == "cells.jsonl":
            cells.setdefault(part[1], []).extend(json.loads(x) for x in z.read(name).decode().splitlines())
    y = np.load(io.BytesIO(z.read("reference/test_labels.npz")))["y"].astype(int)
    return cells, y


def read_images(path, model, panels, y_test):
    """For every cell the scored images and, for each candidate, +1 / 0 / -1 for each image: right only after adapting, same, right
    only before. Checked against the records."""
    z = zipfile.ZipFile(path)
    d = panels["tent"]
    row = {(int(s), c): i for i, (s, c) in enumerate(zip(d["seed"].tolist(), d["cond"].tolist()))}
    pool = np.zeros((len(row), B.N_POOL), np.uint16)
    diff = {c: np.zeros((len(row), B.N_POOL), np.int8) for c in B.CANDS}
    seen = np.zeros(len(row), bool)
    for s in sorted(set(d["seed"].tolist())):
        for block in B.BLOCK_NAMES:
            a = np.load(io.BytesIO(z.read(f"outputs/{model}/seed{s}/{block}.npz")), allow_pickle=False)
            assert a["method"].tolist() == list(B.CANDS)
            for i, cond in enumerate(a["condition"].tolist()):
                j = row[int(s), cond]
                y = a["y"][i].astype(int)
                assert np.array_equal(y, y_test[a["pool"][i].astype(int)])
                pool[j], seen[j] = a["pool"][i], True
                for q, c in enumerate(B.CANDS):
                    diff[c][j] = (a["fa_pred"][i, q] == y).astype(np.int8) - (a["f0_pred"][i] == y).astype(np.int8)
    assert seen.all()
    for c in B.CANDS:                                      # the stored classes give the benefit of the records
        assert (panels[c]["seed"] == d["seed"]).all() and (panels[c]["cond"] == d["cond"]).all()
        assert np.array_equal(diff[c].sum(1), np.asarray(panels[c]["k"]).astype(int)), f"{model}, {c}: the stored classes do not give the recorded benefit"
    return pool, diff


def halving(y_test, h):
    """True for the images of the first half: 50 of each class, drawn with the fixed seed."""
    rng, first = np.random.default_rng([SEED, h]), np.zeros(len(y_test), bool)
    for k in range(B.K_CLASSES):
        i = np.flatnonzero(y_test == k)
        first[rng.permutation(i)[:len(i) // 2]] = True
    return first


# ---------------------------------------------------------------- scoring
def score(p, r, b, k, n):
    """b: benefit on the scored images, k: the same in whole images, n: number of scored images, all for each cell."""
    adapt, inc = p - r > 0, np.abs(p - b) <= r
    up, down = np.maximum(b, 0), np.maximum(-b, 0)
    reg = lambda a: 100 * float(np.where(a, down, up).mean())  # noqa: E731
    return dict(cells=int(len(k)), adapt=int(adapt.sum()), false_adapt=int((adapt & (k <= 0)).sum()), inclusion_pct=100 * float(inc.mean()),
                regret_pp=reg(adapt), always_adapt_pp=reg(np.ones(len(k), bool)), always_freeze_pp=reg(np.zeros(len(k), bool)),
                point_rule_pp=reg(p > 0), point_rule_false=int(((p > 0) & (k <= 0)).sum()), cells_B_not_positive=int((k <= 0).sum()),
                mean_radius_pp=100 * float(np.mean(r)), mean_scored_images=float(np.mean(n)))


def spread(rows):
    keys = [k for k in rows[0] if k != "cells"]
    return {k: dict(mean=float(np.mean([x[k] for x in rows])), min=float(np.min([x[k] for x in rows])), max=float(np.max([x[k] for x in rows]))) for k in keys} | dict(runs=len(rows), cells=rows[0]["cells"])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("results")
    a.add_argument("--predictions", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--halvings", type=int, default=5)
    a.add_argument("--registered", help="analysis.json of the registered analysis: the whole-pool numbers must equal its numbers")
    a = a.parse_args()
    registered = json.loads(Path(a.registered).read_text())["model_results"] if a.registered else None
    B.AR.check_versions()
    cells, y_test = read_records(a.results)
    zips = {}
    for p in a.predictions:
        man = json.loads(zipfile.ZipFile(p).read("MANIFEST.json"))
        zips[man["model"]] = p
    out = dict(note="Added after the plan; see the head of separate_images.py.", seed=SEED, halvings=a.halvings, designs=DESIGNS,
               whole_pool_equals_registered_analysis=bool(registered) or None, models={})
    with get_context("spawn").Pool(a.workers) as pool:
        for m in sorted(cells):
            seeds = sorted({r["stream_seed"] for r in cells[m]})
            P = {c: B.panel(cells[m], c, seeds) for c in B.CANDS}
            assert all(P[c]["finite"].all() for c in B.CANDS), "a cell has a feature that is not finite"
            img, diff = read_images(zips[m], m, P, y_test)
            halves = [halving(y_test, h)[img.astype(int)] for h in range(a.halvings)]          # [cells, 2000], True: first half
            # whole pool: the benefit of the records, as in the registered analysis; halves: images right more often, by images scored
            labels = {"whole": {c: (np.asarray(P[c]["B"], float), np.asarray(P[c]["k"], float), np.full(len(img), float(B.N_POOL))) for c in B.CANDS}}
            for h, first in enumerate(halves):
                for side, mask in (("a", first), ("b", ~first)):
                    labels[f"h{h}{side}"] = {}
                    for c in B.CANDS:
                        k, n = (diff[c] * mask).sum(1).astype(float), mask.sum(1).astype(float)
                        labels[f"h{h}{side}"][c] = (k / n, k, n)
            jobs, keys = [], []
            for name, by in labels.items():
                for c in B.CANDS:
                    b = by[c][0]
                    for s in seeds:
                        i = np.flatnonzero(P[c]["seed"] == s)
                        jobs.append((c, int(s), P[c]["Z"][i], b[i], P[c]["type"][i], P[c]["group"][i], P[c]["ids"][i].tolist()))
                        keys.append((name, c, i))
            print(f"{m}: {len(jobs)} jobs of 140 fits", flush=True)
            fits = {}
            for (name, c, i), res in zip(keys, pool.imap(fit_all, jobs, 1), strict=True):
                for x, (p, r) in res.items():
                    f = fits.setdefault((name, c, x), (np.full(len(img), np.nan), np.full(len(img), np.nan)))
                    f[0][i], f[1][i] = p, r
            res = {}
            for c in B.CANDS:
                for x in DESIGNS:
                    whole = score(*fits["whole", c, x], *labels["whole"][c])
                    if registered:                         # the designs written out here must give the numbers of the registered analysis
                        q = registered[m]["gate"][c]["designs"][x]
                        same_numbers = (whole["adapt"], whole["false_adapt"], round(whole["inclusion_pct"], 6)) == (q["adapt"], q["false_adapt"], round(q["inclusion_pct"], 6))
                        assert same_numbers, f"{m}, {c}, {x}: the whole-pool numbers are not those of the registered analysis"
                    same, sep = [], []
                    for h in range(a.halvings):
                        for fit_side, other in (("a", "b"), ("b", "a")):
                            p, r = fits[f"h{h}{fit_side}", c, x]
                            same.append(score(p, r, *labels[f"h{h}{fit_side}"][c]))
                            sep.append(score(p, r, *labels[f"h{h}{other}"][c]))
                    res[f"{c}|{x}"] = dict(whole_pool=whole, same_half=spread(same), separate_halves=spread(sep), separate_runs=sep, same_runs=same)
            out["models"][m] = res
    folder = Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "separate_images.json").write_text(json.dumps(B.AR.clean(out), indent=1) + "\n")
    for m, res in out["models"].items():
        print(f"\n== {m}   (inclusion in %, false adaptations of {next(iter(res.values()))['whole_pool']['cells']} cells, regret in percentage points)")
        print(f"{'candidate, design':52s} {'whole pool':>24s} {'same half':>34s} {'separate halves':>40s}")
        for key, q in res.items():
            c, x = key.split("|")
            w, s, t = q["whole_pool"], q["same_half"], q["separate_halves"]
            f = lambda z: f"{z['inclusion_pct']['mean']:.1f} [{z['inclusion_pct']['min']:.1f}, {z['inclusion_pct']['max']:.1f}] / {z['false_adapt']['mean']:.1f} [{z['false_adapt']['min']:.0f}, {z['false_adapt']['max']:.0f}]"  # noqa: E731
            print(f"{(B.NAME[c] + ', ' + DESIGNS[x])[:52]:52s} {w['inclusion_pct']:6.1f} / {w['false_adapt']:3d} / {w['regret_pp']:.2f} {f(s):>34s} {f(t):>40s}")


if __name__ == "__main__":
    main()
