"""Compare recomputed cells of the ORIGINAL checkpoint with the saved records of the same cells.

  python check_against_saved.py --records RESULTS [--report FILE.json]

Rule, fixed in advance: NOT_CLOSE if more than 10% of the compared reference cells differ in the
benefit by more than 2 percentage points; otherwise CLOSE. The 864 Tent and EATA cells of stream
seed 0 were made under a software defect: they are listed separately and do not enter the verdict.
The published estimates (field "scores") have no saved counterpart and are not looked at here.
"""
import argparse
import os
import sys

sys.dont_write_bytecode = True
import kb_common as K  # noqa: E402

LIMIT = 0.02        # benefit, as a fraction (2 percentage points)
SHARE = 0.10


def quantile(v, q):
    v = sorted(v)
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def describe(rows):
    """rows: dicts with d_B (new minus saved benefit) and both benefits."""
    if not rows:
        return {"cells": 0}
    d = [abs(r["d_B"]) for r in rows]
    n = len(d)
    sign = lambda x: (x > 0) - (x < 0)  # noqa: E731
    return {
        "cells": n,
        "share_equal_to_1e-9": sum(x <= 1e-9 for x in d) / n,
        "abs_difference_in_points": dict(
            mean=100 * sum(d) / n, median=100 * quantile(d, .5), q90=100 * quantile(d, .9),
            q99=100 * quantile(d, .99), largest=100 * max(d)),
        "cells_off_by_more_than_2_points": sum(x > LIMIT for x in d),
        "sign_changes": sum(sign(r["B"]) != sign(r["B_saved"]) for r in rows),
        "sign_changes_with_both_beyond_1_point": sum(
            sign(r["B"]) != sign(r["B_saved"]) and min(abs(r["B"]), abs(r["B_saved"])) > 0.01 for r in rows),
        "share_same_accuracy_before_adaptation": sum(abs(r["d_a0"]) <= 1e-9 for r in rows) / n,
        "largest_difference_of_each_feature": {z: max(r["d_Z"][i] for r in rows) for i, z in enumerate(K.Z_NAMES)},
    }


def compare(out):
    ref = K.read_json(K.bundle_path(K.SAVED))
    rows = []
    for seed in K.SEEDS:
        for r in K.read_records(K.records_path(out, "original", seed)):
            saved = ref["cells"][r["method"]][str(seed)][r["condition"]]
            rows.append(dict(method=r["method"], seed=seed, condition=r["condition"], B=r["B"], B_saved=saved[0],
                             d_B=r["B"] - saved[0], d_a0=r["a0"] - saved[1],
                             d_Z=[abs(x - y) for x, y in zip(r["Z"], saved[3:])],
                             reference=ref["software"][f"{r['method']}_seed{seed}"]["reference"]))
    good = [r for r in rows if r["reference"]]
    n_off = sum(abs(r["d_B"]) > LIMIT for r in good)
    verdict = "NOTHING_TO_COMPARE" if not good else ("NOT_CLOSE" if n_off > SHARE * len(good) else "CLOSE")
    worst = sorted(good, key=lambda r: -abs(r["d_B"]))[:10]
    return {"verdict": verdict,
            "rule": "NOT_CLOSE if more than 10% of the compared reference cells differ in the benefit by more than "
                    "2 percentage points",
            "reference_cells": describe(good),
            "by_adapter": {m: describe([r for r in good if r["method"] == m]) for m in K.METHODS},
            "cells_made_under_the_defect_not_a_reference": describe([r for r in rows if not r["reference"]]),
            "largest_differences": [{k: r[k] for k in ("method", "seed", "condition", "B", "B_saved", "d_B")}
                                    for r in worst],
            "software_of_the_saved_records": ref["software"]}


def show(rep):
    c = rep["reference_cells"]
    print(f"Verdict: {rep['verdict']}")
    if c["cells"]:
        d = c["abs_difference_in_points"]
        print(f"  cells compared: {c['cells']}; equal to 1e-9: {c['share_equal_to_1e-9']:.1%}")
        print(f"  difference in the benefit, percentage points: mean {d['mean']:.3f}, median {d['median']:.3f}, "
              f"90% below {d['q90']:.3f}, 99% below {d['q99']:.3f}, largest {d['largest']:.3f}")
        print(f"  off by more than 2 points: {c['cells_off_by_more_than_2_points']}; sign changes: {c['sign_changes']} "
              f"(with both values beyond 1 point: {c['sign_changes_with_both_beyond_1_point']})")
        print("  largest differences (new minus saved, points):")
        for r in rep["largest_differences"][:5]:
            print(f"    {100 * r['d_B']:+.3f}  {r['method']} seed {r['seed']} {r['condition']}")
    k = rep["cells_made_under_the_defect_not_a_reference"]["cells"]
    if k:
        print(f"  {k} more cells were compared with saved records made under the defect; not part of the verdict.")
    print({"CLOSE": "In plain words: this machine gives practically the same results as the original study, so the run "
                    "can go on.",
           "NOT_CLOSE": "In plain words: this machine gives clearly different results for many cells. Do not start the "
                        "long run; bring this output back.",
           "NOTHING_TO_COMPARE": "In plain words: there is no finished cell of the original checkpoint to compare yet."
           }[rep["verdict"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", required=True, help="results folder")
    p.add_argument("--report", help="also write the full comparison to this file")
    a = p.parse_args()
    report = compare(a.records)
    show(report)
    if a.report:
        K.write_json(os.path.abspath(a.report), report)
    sys.exit(0 if report["verdict"] == "CLOSE" else 1)
