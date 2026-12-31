"""EXPLORATORY check, written on 30 December 2026 AFTER the results of the CIFAR-100-C run were read. It belongs to no plan.

Question: if the gate may choose among several updates (frozen, Tent, EATA, SAR) and adapts only when the interval of the
chosen update lies above zero, does it have lower regret than every fixed single policy, and how many harmful choices does it make?

It uses the frozen analysis modules without changing them: the same panels, the same fitted predictions and the same calibration
residuals as the analysis. Only the decision rule is new.

    python3.11 menu_check.py RESULTS_ZIP --cache FOLDER --out FILE.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import c100_base as B  # noqa: E402
import c100_gate as G  # noqa: E402
import c100_methods as M  # noqa: E402
from kga.calibration_value import exact_radius  # noqa: E402

ACTIONS = ("frozen", *B.CANDS)


def radii_d1(d, raw, alpha):
    """Radius of every scored cell at level alpha, from the calibration cells of its fold (design D1)."""
    r = np.full(len(d["B"]), np.nan)
    for f in raw["folds"]:
        r[f["score"]] = exact_radius(np.abs(f["cal_prediction"] - d["B"][f["cal"]]), alpha)
    return r


def radii_d3(d, raw, alpha):
    """Pooled radius from held-out types at level alpha (design D3), for each stream seed as in the analysis."""
    r = np.full(len(d["B"]), np.nan)
    fin = d["finite"]
    for s in sorted(set(d["seed"].tolist())):
        i = np.flatnonzero(fin & (d["seed"] == s))
        typ, res = d["type"][i], np.abs(raw["N"][i] - d["B"][i][:, None])
        for a, t in enumerate(G.types_of({"type": typ})):
            r[i[typ == t]] = exact_radius(res[typ != t, a], alpha)
    return r


def table(P, raw, design):
    K0 = np.rint(B.N_POOL * P["tent"]["a0"]).astype(int)
    K = np.stack([K0] + [K0 + P[c]["k"] for c in B.CANDS], 1)
    d, seed = dict(type=P["tent"]["type"], images=B.N_POOL), B.BOOT_SEED["condition"]
    p = np.stack([raw[c][design][0] for c in B.CANDS], 1)
    r90 = np.stack([raw[c][design][1] for c in B.CANDS], 1)
    radius = radii_d1 if design == "D1" else radii_d3
    r_all = np.stack([radius(P[c], raw[c], B.ALPHA / len(B.CANDS)) for c in B.CANDS], 1)
    check = np.stack([radius(P[c], raw[c], B.ALPHA) for c in B.CANDS], 1)
    assert np.allclose(check, r90, equal_nan=True), "the recomputed radii are not those of the analysis"
    low = lambda r: np.nan_to_num(p - r, nan=-np.inf)  # noqa: E731
    pick = lambda score: np.where(score.max(1) > 0, 1 + score.argmax(1), 0)  # noqa: E731
    rows = {"menu, point prediction (no interval)": pick(np.nan_to_num(p, nan=-np.inf)),
            "menu, interval of each update at 90%": pick(low(r90)),
            "menu, intervals that hold together at 90% (level 0.10/3 each)": pick(low(r_all))}
    for i, c in enumerate(B.CANDS, 1):
        rows[f"gate on {B.NAME[c]} alone (the gate of the paper)"] = np.where(low(r90)[:, i - 1] > 0, i, 0)
    rows["best on average on the other types"] = M.best_on_average(d["type"], K)
    rows.update({f"always {a}": np.full(len(K), i) for i, a in enumerate(ACTIONS)})
    out = {n: M.choose(d, np.asarray(c), K, seed) for n, c in rows.items()}
    fixed = min((n for n in out if n.startswith("always ")), key=lambda n: out[n]["regret_pp"]["mean"])
    got = lambda n: K[np.arange(len(K)), rows[n]].astype(float)  # noqa: E731
    for n in out:
        if n.startswith(("menu", "gate on")):
            out[n]["minus_best_fixed_pp"] = M.type_interval(d["type"], got(n) - got(fixed), seed, 100 / B.N_POOL)
            out[n]["best_fixed"] = fixed
    hit = np.abs(p - np.stack([P[c]["B"] for c in B.CANDS], 1))
    out["_inclusion"] = dict(each_90=[float(np.nanmean(hit[:, i] <= r90[:, i])) for i in range(3)],
                             all_three_at_0p10_over_3=float(np.mean((hit <= r_all).all(1))), all_three_at_90=float(np.mean((hit <= r90).all(1))))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("results")
    a.add_argument("--cache", required=True)
    a.add_argument("--out", required=True)
    a = a.parse_args()
    B.AR.check_versions()
    res = {}
    import zipfile
    z, cells = zipfile.ZipFile(a.results), {}
    for name in z.namelist():                              # the records are read directly; the registered analysis is not run here
        part = name.split("/")
        if len(part) == 4 and part[0] == "records" and part[3] == "cells.jsonl":
            cells.setdefault(part[1], []).extend(json.loads(x) for x in z.read(name).decode().splitlines())
    with B.Pool(8, a.cache) as pool:
        for m in sorted(cells):
            seeds = sorted({r["stream_seed"] for r in cells[m]})
            P = {c: B.panel(cells[m], c, seeds) for c in B.CANDS}
            raw = G.fit_designs(P, pool, what=("D1", "D3"))
            res[m] = {x: table(P, raw, x) for x in ("D1", "D3")}
    Path(a.out).write_text(json.dumps(B.AR.clean(res), indent=1) + "\n")
    for m, by in res.items():
        for x, t in by.items():
            print(f"\n== {m}, design {x} (D1: types represented; D3: type held out, radius from held-out types)")
            print(f"{'rule':66s} {'chosen frozen/Tent/EATA/SAR':28s} {'harmed':>7s} {'regret (pp)':>22s} {'minus best fixed (pp)':>30s}")
            for n, q in t.items():
                if n.startswith("_"):
                    continue
                g, e = q["regret_pp"], q.get("minus_best_fixed_pp")
                gi = f"{g['mean']:.2f} [{g['bootstrap95'][0]:.2f}, {g['bootstrap95'][1]:.2f}]"
                ei = "" if e is None else f"{e['mean']:+.2f} [{e['bootstrap95'][0]:+.2f}, {e['bootstrap95'][1]:+.2f}]" + (" resolved" if e["resolved"] else " not resolved")
                print(f"{n[:66]:66s} {'/'.join(map(str, q['chosen'])):28s} {q['harmed']:7d} {gi:>22s} {ei:>30s}")
            print("   inclusion:", {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in t["_inclusion"].items()})


if __name__ == "__main__":
    main()
