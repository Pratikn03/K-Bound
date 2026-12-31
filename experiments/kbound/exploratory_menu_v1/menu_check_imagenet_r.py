"""EXPLORATORY check, written on 30 December 2026 on records that were already analysed. It belongs to no protocol and changes no file
of the ImageNet-R study. Question: if the gate may choose among frozen, Tent, EATA and SAR in each condition, and adapts only when the
interval of the chosen update lies above zero, how does it compare with every fixed single policy on ImageNet-R?

The predictions and radii are those of the locked analysis (its functions are imported, not changed): D2 = rendition type held out,
radius from seen types; D3 = radius from held-out types.

    python3.11 menu_check_imagenet_r.py RECORDS.jsonl OUT.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "natural_imagenet_r"))
import analyze as A  # noqa: E402


def interval(types, values, seed=20261230, boot=10000):
    names = sorted(set(types.tolist()))
    e = np.array([values[types == t].mean() for t in names])
    rng = np.random.default_rng(seed)
    b = e[rng.integers(0, len(e), (boot, len(e)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    half = stats.t.ppf(0.975, len(e) - 1) * e.std(ddof=1) / math.sqrt(len(e))
    t = (e.mean() - half, e.mean() + half)
    return dict(mean=float(e.mean()), bootstrap95=[float(lo), float(hi)], t95=[float(t[0]), float(t[1])],
                resolved=bool((lo > 0 and t[0] > 0) or (hi < 0 and t[1] < 0)))


def main(records_path, out_path):
    records = A.read_records(records_path, False)
    order = {c: i for i, c in enumerate(A.plan(A.REPLICATES))}
    records = sorted(records, key=lambda r: (A.METHODS.index(r["method"]), order[r["condition"]]))
    D, PR = {}, {}
    for m in A.METHODS:
        d = A.arrays([r for r in records if r["method"] == m])
        _, pr, _ = A.all_rules(d, m)
        D[m], PR[m] = d, pr
    first = D[A.METHODS[0]]
    assert all((D[m]["cond"] == first["cond"]).all() for m in A.METHODS)
    n, typ = len(first["B"]), first["type"]
    k0 = np.rint(A.POOL * first["a0"]).astype(int)
    K = np.stack([k0] + [k0 + D[m]["n10"] - D[m]["n01"] for m in A.METHODS], 1)        # correct images of 400
    kbn = np.rint(A.POOL * first["abn"]).astype(int)
    low = lambda g: np.nan_to_num(np.stack([PR[m][g][0] - PR[m][g][1] for m in A.METHODS], 1), nan=-np.inf)  # noqa: E731
    p = np.nan_to_num(np.stack([PR[m]["D2"][0] for m in A.METHODS], 1), nan=-np.inf)
    pick = lambda s: np.where(s.max(1) > 0, 1 + s.argmax(1), 0)  # noqa: E731
    rows = {"menu, point prediction (no interval)": pick(p), "menu, interval, usual radius (D2)": pick(low("D2")),
            "menu, interval, radius from held-out types (D3)": pick(low("D3"))}
    for i, m in enumerate(A.METHODS, 1):
        rows[f"gate on {A.NAME[m]} alone (D2; the gate of the paper)"] = np.where(low("D2")[:, i - 1] > 0, i, 0)
    rows.update({f"always {a}": np.full(n, i) for i, a in enumerate(("frozen", *[A.NAME[m] for m in A.METHODS]))})
    got = {name: K[np.arange(n), c] for name, c in rows.items()}
    got["statistics replacement alone (not in the menu)"] = kbn
    best = K.max(1)
    fixed = max((x for x in rows if x.startswith("always ")), key=lambda x: got[x].sum())
    out = {}
    for name, g in got.items():
        c = rows.get(name)
        q = dict(accuracy_pct=float(100 * g.sum() / (A.POOL * n)), regret_pp=interval(typ, 100 * (best - g) / A.POOL))
        if c is not None:
            q.update(chosen=np.bincount(c, minlength=4).tolist(), harmed=int(((c != 0) & (g <= K[:, 0])).sum()))
        if name.startswith(("menu", "gate on", "statistics")):
            q["minus_best_fixed_pp"] = interval(typ, 100 * (g - got[fixed]) / A.POOL)
            q["minus_always_frozen_pp"] = interval(typ, 100 * (g - K[:, 0]) / A.POOL)
        out[name] = q
    out["_best_fixed"] = fixed
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    print(f"ImageNet-R, {n} conditions, 12 rendition types; best fixed single policy: {fixed}")
    print(f"{'rule':58s} {'frozen/Tent/EATA/SAR':22s} {'harmed':>6s} {'accuracy %':>10s} {'regret (pp)':>20s} {'minus best fixed (pp)':>34s}")
    for name, q in out.items():
        if name.startswith("_"):
            continue
        g, e = q["regret_pp"], q.get("minus_best_fixed_pp")
        ei = "" if e is None else f"{e['mean']:+.2f} [{e['bootstrap95'][0]:+.2f}, {e['bootstrap95'][1]:+.2f}]" + (" resolved" if e["resolved"] else " not resolved")
        print(f"{name[:58]:58s} {'/'.join(map(str, q.get('chosen', []))):22s} {str(q.get('harmed', '')):>6s} {q['accuracy_pct']:10.2f} "
              f"{g['mean']:6.2f} [{g['bootstrap95'][0]:.2f}, {g['bootstrap95'][1]:.2f}] {ei:>34s}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
