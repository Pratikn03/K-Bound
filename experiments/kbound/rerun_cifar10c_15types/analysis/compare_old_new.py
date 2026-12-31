"""Section 4 of PLAN.md: compare the new records with the saved ones, cell by cell. Prints benefits: run it only after the run is complete.

  python3.11 compare_old_new.py --new NEW_PANEL_FOLDER --out FILE.json [--old OLD_PANEL_FOLDER]
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "results/win_hunt_v5/cifar10c_aggr"
IMAGES, LIMIT_IMAGES, LIMIT_FEATURE = 2000, 2, 0.001      # the rule of section 3, point 3


def load(panel, adapter):
    out = {}
    for s in range(5):
        for r in json.loads((Path(panel) / f"seed{s}/per_condition_cifar10c_{adapter}_seed{s}.json").read_text())["records"]:
            out[s, r["condition"]] = (r["a0"], r["B"], *r["Z"])
    assert len(out) == 1350
    return out


def compare(old, new):
    result = {}
    for m in ("tent", "eata", "sar"):
        a, b = load(old, m), load(new, m)
        assert a.keys() == b.keys()
        x, y = np.array([a[k] for k in a]), np.array([b[k] for k in a])
        images = np.abs(np.rint((y[:, 0] - x[:, 0]) * IMAGES)).astype(int)
        features = np.abs(y[:, 2:5] - x[:, 2:5])
        bx, by, d = x[:, 1], y[:, 1], np.abs(y[:, 1] - x[:, 1])
        result[m] = dict(
            cells=len(x), frozen_accuracy_equal=int((images == 0).sum()), frozen_accuracy_largest_difference_images=int(images.max()),
            pre_features_equal=int((features == 0).all(1).sum()), pre_features_largest_difference=float(features.max()),
            cells_outside_limits=int(((images > LIMIT_IMAGES) | (features > LIMIT_FEATURE).any(1)).sum()),
            benefit_pp=dict(mean_old=100 * float(bx.mean()), mean_new=100 * float(by.mean()), mean_absolute_difference=100 * float(d.mean()),
                            largest_absolute_difference=100 * float(d.max())),
            sign_changes=dict(positive_to_not_positive=int(((bx > 0) & (by <= 0)).sum()), not_positive_to_positive=int(((bx <= 0) & (by > 0)).sum())),
            cells_benefit_at_or_below_zero=dict(old=int((bx <= 0).sum()), new=int((by <= 0).sum())),
            update_norm={n: dict(median=float(np.median(z[:, -1])), largest=float(z[:, -1].max())) for n, z in (("old", x), ("new", y))})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--new", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--old", default=OLD)
    a = p.parse_args()
    text = json.dumps(compare(a.old, a.new), indent=1)
    Path(a.out).write_text(text + "\n")
    print(text)
