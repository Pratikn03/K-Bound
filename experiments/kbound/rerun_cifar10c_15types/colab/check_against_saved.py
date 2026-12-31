"""Compare the model BEFORE adaptation, cell by cell, with the saved records of the original run.

  python check_against_saved.py --records RESULTS [--report FILE.json]

The accuracy of the frozen model and its three features (entropy, confidence, balance of the predictions)
do not depend on any gradient, so they were right in the original run and must come out again. They show that the
weights, images, streams and evaluation images are the same. The effect of the adaptation is not compared
or shown here: it is expected to differ, because the original run computed it with a defect.

Rule, fixed in advance: a cell differs if the accuracy is off by more than 2 of the 2,000 images, or if
one of the three features is off by more than 0.001. NOT_SAME if more than 1% of the cells differ.
"""
import argparse
import os
import sys

sys.dont_write_bytecode = True
import kb_common as K  # noqa: E402

LIMIT_IMAGES = 2
IMAGES = 2000
LIMIT_FEATURE = 0.001
SHARE = 0.01
FEATURES = K.Z_NAMES[:3]


def compare(out):
    saved = K.read_json(K.bundle_path(K.SAVED))["cells"]
    n, exact, off, worst_images, worst = 0, 0, [], 0, dict.fromkeys(FEATURES, 0.0)
    for seed in K.SEEDS:
        for r in K.read_records(K.records_path(out, "original", seed)):
            a0, *features = saved[str(seed)][r["condition"]]
            images = abs(round((r["a0"] - a0) * IMAGES))
            d = [abs(x - y) for x, y in zip(r["Z"][:3], features)]
            n += 1
            exact += images == 0
            worst_images = max(worst_images, images)
            worst = {f: max(worst[f], x) for f, x in zip(FEATURES, d)}
            if images > LIMIT_IMAGES or not all(x <= LIMIT_FEATURE for x in d):
                off.append({"seed": seed, "condition": r["condition"], "method": r["method"], "images": images,
                            "features": dict(zip(FEATURES, d))})
    verdict = "NOTHING_TO_COMPARE" if not n else ("NOT_SAME" if len(off) > SHARE * n else "SAME")
    return {"verdict": verdict,
            "rule": f"a cell differs if the frozen accuracy is off by more than {LIMIT_IMAGES} of {IMAGES} images or a "
                    f"pre-adaptation feature by more than {LIMIT_FEATURE}; NOT_SAME if more than {SHARE:.0%} differ",
            "cells_compared": n, "cells_with_the_same_accuracy": exact, "cells_that_differ": len(off),
            "largest_difference_in_images": worst_images, "largest_difference_of_each_feature": worst,
            "first_cells_that_differ": off[:20]}


def show(rep):
    print(f"Verdict: {rep['verdict']}")
    if rep["cells_compared"]:
        print(f"  cells compared: {rep['cells_compared']}; same accuracy before adaptation: "
              f"{rep['cells_with_the_same_accuracy']}; largest difference: {rep['largest_difference_in_images']} of "
              f"{IMAGES} images")
        print("  largest difference of the features before adaptation: "
              + ", ".join(f"{k} {v:.1e}" for k, v in rep["largest_difference_of_each_feature"].items()))
        print(f"  cells outside the limits: {rep['cells_that_differ']}")
        for r in rep["first_cells_that_differ"][:5]:
            print(f"    seed {r['seed']} {r['condition']} {r['method']}: {r['images']} images")
    print({"SAME": "In plain words: this machine works with the same model, images and streams as the original run. "
                   "The run can go on.",
           "NOT_SAME": "In plain words: the model before adaptation does not behave as in the original run. Do not start "
                       "the long run; bring this output back.",
           "NOTHING_TO_COMPARE": "In plain words: there is no finished cell to compare yet."}[rep["verdict"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", required=True, help="results folder")
    p.add_argument("--report", help="also write the comparison to this file")
    a = p.parse_args()
    report = compare(a.records)
    show(report)
    if a.report:
        K.write_json(os.path.abspath(a.report), report)
    sys.exit(0 if report["verdict"] == "SAME" else 1)
