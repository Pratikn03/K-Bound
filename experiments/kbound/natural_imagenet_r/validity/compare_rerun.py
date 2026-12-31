#!/usr/bin/env python3
"""Compares a re-run of some cells with the saved records of the same cells. Prints counts and differences only.

It never prints or stores a saved or a recomputed value of the benefit, of an accuracy or of a feature: only
how many cells differ and by how much. Cells are matched by condition, variant and method, and every cell of
the re-run must exist in the saved file.

Two kinds of values are compared:
  - values that do not depend on the adaptation: the image lists of stream and pool, the frozen accuracy, the
    accuracy with re-estimated statistics only, and the three pre-adaptation features;
  - values that depend on it: the benefit, the adapted accuracy, the two counts of changed images, and the
    eight other features.

Usage: python -I compare_rerun.py --saved FILE --rerun FILE --out FILE
Exit code 1 if a value of the first kind differs: other image lists, a frozen accuracy or an accuracy with
statistics only that is off by more than one image of 400, or a pre-adaptation feature off by more than 1e-3.
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

POOL = 400
ONE_IMAGE = 1.0 / POOL + 1e-9
FEATURE_TOL = 1e-3
B_NOTE = 0.005          # half a percentage point, as a fraction


def read(path):
    cells = {}
    lines = Path(path).read_text().splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines):
                continue            # an unfinished last line of a file that is still being written
            raise
        key = (r["condition"], r["variant"], r["method"])
        if key in cells:
            sys.exit(f"duplicate cell in {Path(path).name}: {key}")
        cells[key] = r
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saved", required=True)
    ap.add_argument("--rerun", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    saved, rerun = read(a.saved), read(a.rerun)
    missing = [k for k in rerun if k not in saved]
    if missing:
        sys.exit(f"{len(missing)} cells of the re-run are not in the saved file, for example {missing[0]}")

    n = identical = 0
    count = dict(image_lists=0, frozen_accuracy=0, statistics_only_accuracy=0, pre_adaptation_features=0,
                 benefit=0, counts_of_changed_images=0, other_features=0)
    largest = dict(frozen_accuracy_in_images=0.0, statistics_only_accuracy_in_images=0.0, pre_adaptation_feature=0.0,
                   benefit_in_points=0.0, changed_images=0, update_norm_relative=0.0)
    benefit_over_half_point = 0
    first_kind_fails = []
    rows = []
    for key, r in sorted(rerun.items()):
        s = saved[key]
        n += 1
        d = {}
        d["image_lists"] = s["stream_ids"] != r["stream_ids"] or s["pool_ids"] != r["pool_ids"]
        da0 = abs(s["a0"] - r["a0"])
        dbn = abs(s["a_bn"] - r["a_bn"])
        dpre = max(abs(x - y) for x, y in zip(s["Z"][:3], r["Z"][:3]))
        dB = abs(s["B"] - r["B"])
        dn = max(abs(s["n10"] - r["n10"]), abs(s["n01"] - r["n01"]))
        dz = max(abs(x - y) for x, y in zip(s["Z"][3:10], r["Z"][3:10]))
        un_s, un_r = s["Z"][10], r["Z"][10]
        dun = abs(un_s - un_r) / max(abs(un_s), abs(un_r), 1e-30) if un_s != un_r else 0.0
        d["frozen_accuracy"] = da0 > 0
        d["statistics_only_accuracy"] = dbn > 0
        d["pre_adaptation_features"] = dpre > 0
        d["benefit"] = dB > 0 or abs(s["a_adapted"] - r["a_adapted"]) > 0
        d["counts_of_changed_images"] = dn > 0
        d["other_features"] = dz > 0 or dun > 0
        for k, v in d.items():
            count[k] += bool(v)
        identical += not any(d.values())
        largest["frozen_accuracy_in_images"] = max(largest["frozen_accuracy_in_images"], da0 * POOL)
        largest["statistics_only_accuracy_in_images"] = max(largest["statistics_only_accuracy_in_images"], dbn * POOL)
        largest["pre_adaptation_feature"] = max(largest["pre_adaptation_feature"], dpre)
        largest["benefit_in_points"] = max(largest["benefit_in_points"], dB * 100)
        largest["changed_images"] = max(largest["changed_images"], dn)
        largest["update_norm_relative"] = max(largest["update_norm_relative"], dun)
        benefit_over_half_point += dB > B_NOTE + 1e-12
        if d["image_lists"] or da0 > ONE_IMAGE or dbn > ONE_IMAGE or dpre > FEATURE_TOL:
            first_kind_fails.append("|".join(key))
        rows.append(dict(cell="|".join(key), differs_in=[k for k, v in d.items() if v],
                         benefit_difference_in_points=dB * 100))

    report = dict(saved=Path(a.saved).name, rerun=Path(a.rerun).name, cells_compared=n, cells_identical_in_every_number=identical,
                  cells_that_differ_in=count, largest_difference=largest,
                  cells_with_benefit_off_by_more_than_half_a_point=benefit_over_half_point,
                  cells_that_fail_on_values_independent_of_adaptation=first_kind_fails, rows=rows)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"cells compared: {n}; identical in every number: {identical}")
    print("cells that differ in:", json.dumps(count))
    print("largest differences:", json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in largest.items()}))
    print(f"cells whose benefit is off by more than half a point: {benefit_over_half_point}")
    print(f"cells that fail on values independent of the adaptation: {len(first_kind_fails)}")
    return 1 if first_kind_fails else 0


if __name__ == "__main__":
    sys.exit(main())
