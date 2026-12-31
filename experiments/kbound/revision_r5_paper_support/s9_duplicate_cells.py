#!/usr/bin/env python3
"""S9 - exact duplicate cells in the controlled-grid panels and a cross-fit that keeps them together.

STATUS. Retrospective and descriptive. Added in revision, after the primary results were known
and after an independent check of S5 had ALREADY computed the main quantities below in scratch
code (twin counts, and mean regret, share below the fixed policies, gaps and inclusion on
ImageNet-C with twins kept together). This script formalises that check for all six panels; it
is not a blind test of anything. Everything is conditional on ONE source checkpoint per
benchmark: the five seeds are stream seeds, not independently trained models. This docstring
was written before the script was first run, but after the census part had been explored.

PROBLEM. On ImageNet-C many EATA and SAR cells have an exact twin: another condition of the same
candidate and stream seed with the same 11 features Z and the same measured benefit B. The
canonical cross-fit (kga.crossfit.controlled_grid_crossfit) splits cells, not distinct rows, so
a copy of a scored cell can sit in that cell's own fitting or calibration set.

STEP 1, CENSUS. Unit: record file x candidate x stream seed (and split where recorded). Counted:
cells; distinct (Z, B) rows; cells with an exact twin (same Z and B) in the unit; cells with a
Z-only twin (another cell of the unit has the same Z and a different B). Equality is exact
floating-point equality. Six grid panels and every other per-cell record set under
results/reconciled_panels_v1/source (counts only; files without per-cell records are listed).
For ImageNet-C also: the fields of the condition string in which twins differ; cells whose
update-norm feature is exactly 0; cells that share B, but not Z, with a cell of the same
noise-by-severity block and seed (their outcome is a copy although the row is not; these are NOT
grouped below); and rows that are identical between the EATA and the SAR panel.

STEP 2, DUPLICATE-AWARE CROSS-FIT. The library function rejects repeated sample ids, so twins
cannot be merged by giving them one id. assign() below mirrors its splitting code with the twin
group in place of the cell:
  - a group's id is the smallest sample-id string among its members;
  - groups are ordered by the same SHA-256 keys and dealt round-robin to the same number of score
    folds (a fold may therefore hold more cells than another);
  - in the complement of a fold, groups are taken for calibration in the same hash order until the
    library's target number of CELLS, max(9, ceil(30%)), is reached; the last group may overshoot
    it; the remaining groups are the fitting set.
Regressor, random_state, exact-rank radius (library function, one residual per cell, so copies
count more than once), alpha = 0.10 and decision rule are unchanged. All copies stay in the data
and all cells are scored, so the fixed policies' regrets do not change.
Checks (assertions): in every fold of every assignment the score, fitting and calibration sets
have no (Z, B) row in common; with every cell as its own group the mirror reproduces the library's
fold hashes, predictions, radii and actions exactly on all six panels (canonical assignment); and
STEP 4 below.

STEP 3, SUMMARIES. (a) The canonical, unsalted ids. (b) The assignments of S5: "salt=<k>|" + id,
k = 1..100 on CIFAR-10-C and 1..400 on ImageNet-C. (c) Fold-averaged gaps to both fixed policies
with 95% percentile bootstrap intervals (10,000 replicates, seed 20261227) over conditions and
over S5's coarse units. Definitions and summary code are S5's own functions (imported; the import
has no side effects). Twins always lie in one noise-by-severity block (asserted), so conditions
inside a block are partly copies of each other: the interval over conditions is too narrow by
construction and the interval over the nine blocks is the one to read.
Assignments reuse the same cells: ranges over them are not confidence intervals.

STEP 4, SIDE BY SIDE WITH S5. For panels without twins every per-assignment number and every gap
must equal S5's stored value exactly (asserted when the library versions are those of S5's file).

STEP 5, REFERENCE COUNTS. Distinct (Z, B) rows out of 135 on ImageNet-C; and, over folds, the
number of distinct rows among the calibration cells. With 9 to 18 calibration cells the exact-rank
radius at alpha = 0.10 is the largest calibration residual; if the m distinct rows and the scored
row were exchangeable and without ties, inclusion would be m / (m + 1), which is below 0.90 for
m < 9. Reported as a reference value, averaged over scored cells; it is not a guarantee.

ADDED AFTER THE FIRST RUN, results of steps 1-5 known and unchanged by it: (i) for each record set,
cells whose (Z, B) row also occurs in another unit (other candidate, stream seed or split), because
an analysis that pools candidates could meet copies there; (ii) for the block intervals on ImageNet-C, a 95% Student t
interval over the nine block means and the range of the bootstrap lower limit over 20 bootstrap
seeds, because a percentile bootstrap over nine units tends to be too narrow; (iii) the share of
assignments with inclusion >= 0.90 and the pooled share of ADAPT and FREEZE decisions that are false.

ADDED LATER, census only: census.other_imagenetc_record_sets holds the same counts for three ImageNet-C
record sets outside reconciled_panels_v1/source: the 108-cell panel (main Table 10, Tables S4 and
S10), the corrected-BatchNorm SAR panel (Table S7) and the five-arm matched SAR study (Table S9; one
stream seed, 27 cells per arm). The counts of some of these files were already known. For stream seed 2 of the latter, the interrupted first run (25 of 27 cells) was replaced by a
restart; it is counted separately and is not part of the panel. No cross-fit is repeated on these
sets, so the effect of their copies on the tables is not measured.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s9_duplicate_cells.py

--out FILE writes the JSON elsewhere (used to repeat the run in another installed environment);
--attach-other FILE copies the headline numbers of such a file into the results JSON;
--census-other-only runs no cross-fit: it loads the existing results JSON (--out, default the saved
file), sets census.other_imagenetc_record_sets, leaves every other field as it is and writes it back.
A full run includes the same census.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s5_fold_assignment_sensitivity as s5  # noqa: E402  (also puts the repository root on sys.path)
from kga.certificate import min_calibration_size, split_conformal_rank_radius  # noqa: E402
from kga.crossfit import _sha256_json, _stable_order, controlled_grid_crossfit  # noqa: E402
from kga.policy import decide_batch  # noqa: E402

SOURCE = s5.PANELS / "source"
OUT = HERE / "results" / "s9_duplicate_cells.json"
GBRT = {"n_estimators": 250, "max_depth": 2, "learning_rate": 0.05, "subsample": 0.8, "random_state": 0}
CONDITION_FIELDS = {"imagenetc": ("noise", "severity", "regime", "aggressiveness", "composition")}
RESULTS = s5.PANELS.parent
REPO = HERE.parents[2]
GRID_FIELDS = CONDITION_FIELDS["imagenetc"]
BN_FIRST, BN_RESTART = "imagenetc_sar_bncorrected_v2", "imagenetc_sar_bncorrected_v2_seed2_restart_20260913"
# record set: (tables, fields of the condition string, [(file under results/, stream seed or None if not recorded)])
OTHER_IMAGENETC = {
    "panel_108_cells": ("main Table 10, Tables S4 and S10", ("noise", "severity", "regime", "aggressiveness"),
                        [("imagenetc_noise_sarfix/checkpoint.json", None)]),
    "sar_corrected_batchnorm": ("Table S7", GRID_FIELDS, [
        (f"{BN_FIRST if s < 2 else BN_RESTART}/seed{s}/per_condition_imagenetc_sar_seed{s}.json", s) for s in range(5)]),
    "sar_corrected_batchnorm_seed2_interrupted_run": ("none (replaced by the restarted seed 2)", GRID_FIELDS,
                                                      [(f"{BN_FIRST}/seed2/checkpoint.json", 2)]),
    # JSON-lines files, one record per cell: condition_id = noise|severity|batch regime|aggressiveness|composition
    "sar_five_arm_matched_study": ("Table S9", ("noise", "severity", "batch_regime", "aggressiveness", "composition"), [
        (f"task4_matched_sar_v1/raw/{arm}.jsonl", 0) for arm in
        ("arm1_bn_only", "arm2_reference_sar", "arm3_rate_only", "arm4_mask_only", "arm5_combined")]),
}
UPDATE_NORM = 10  # index of update_norm in Z (checked against Z_names)
# values of the independent check, as quoted in the request for this script
CHECK = {
    "imagenetc/sar": {"cells_with_twin": 91, "kga_mean_regret": 0.0289, "share_below_both": 0.905, "inclusion_mean": 0.870,
                      "gap_always_freeze": 0.0030, "ci_condition": [0.0011, 0.0049], "ci_coarse": [0.0002, 0.0061]},
    "imagenetc/eata": {"cells_with_twin": 99, "kga_mean_regret": 0.0090, "inclusion_mean": 0.832},
}


# ---------------------------------------------------------------- step 1: census
def key(z, b):
    return tuple(float(v) for v in z) + (float(b),)


def counts(rows):
    zb = Counter(key(r["Z"], r["B"]) for r in rows)
    by_z = defaultdict(set)
    for r in rows:
        by_z[key(r["Z"], 0)].add(float(r["B"]))
    return {
        "cells": len(rows),
        "distinct_rows": len(zb),
        "cells_with_exact_twin": sum(v for v in zb.values() if v > 1),
        "cells_with_z_only_twin": sum(len(by_z[key(r["Z"], 0)]) > 1 for r in rows),
    }


def cross_unit(cells):
    """Cells whose exact row also occurs in another unit of the set, by what differs (a cell can count in several)."""
    by_row = defaultdict(list)
    for row, unit in cells:
        by_row[row].append(unit)
    out = Counter()
    for units in by_row.values():
        for u in units:
            other = [v for v in units if v != u]
            out["any_other_unit"] += bool(other)
            out["other_candidate"] += any(v[0] != u[0] for v in other)
            out["other_stream_seed"] += any(v[1] != u[1] for v in other)
            out["other_split"] += any(v[2] != u[2] for v in other)
    return {"cells": len(cells), "distinct_rows": len(by_row), **out}


def small_sample_check(gap):
    g = np.array(list(gap["unit_gaps"].values()))
    t = stats.t.interval(0.95, len(g) - 1, g.mean(), stats.sem(g))
    low = [float(np.quantile(g[np.random.default_rng(s).integers(0, len(g), (s5.N_BOOT, len(g)))].mean(1), 0.025)) for s in range(20)]
    return {"student_t95": [float(v) for v in t], "bootstrap_lower_limit_over_20_seeds": [min(low), max(low)]}


def census():
    sets, skipped, everything = defaultdict(list), [], defaultdict(list)
    for path in sorted(SOURCE.rglob("*.json")):
        rel = path.relative_to(SOURCE)
        rows = json.loads(path.read_text()).get("records")
        if not rows:
            skipped.append(str(rel))
            continue
        units = defaultdict(list)
        for r in rows:
            cand = r.get("candidate") or r.get("method") or r["condition"].split("|")[-1]
            seed = r.get("seed", None)
            if seed is None:
                seed = int(re.search(r"seed(\d+)", path.name).group(1))
            units[(str(cand), int(seed), r.get("split"))].append(r)
        for (cand, seed, split), rr in units.items():
            everything[rel.parts[0]] += [(key(r["Z"], r["B"]), (cand, seed, split, str(rel))) for r in rr]
            sets[rel.parts[0]].append({"file": str(rel), "candidate": cand, "stream_seed": seed, "split": split, **counts(rr)})
    elsewhere = {name: cross_unit(rr) for name, rr in everything.items()}
    names = ("cells", "distinct_rows", "cells_with_exact_twin", "cells_with_z_only_twin")
    summary = {}
    for name, units in sets.items():
        grid = name in s5.N_ASSIGN
        for c in sorted({u["candidate"] for u in units}) if grid else [None]:
            sel = [u for u in units if c in (None, u["candidate"])]
            summary[f"{name}/{c}" if grid else name] = {
                "units": len(sel), **{n: sum(u[n] for u in sel) for n in names},
                "units_with_exact_twins": sum(u["cells_with_exact_twin"] > 0 for u in sel)}
    return {"summary": summary, "rows_repeated_across_units": elsewhere, "per_unit": dict(sets), "files_without_per_cell_records": skipped}


def imagenetc_detail():
    fields = CONDITION_FIELDS["imagenetc"]
    first = json.loads((SOURCE / "imagenetc" / "per_condition_imagenetc_sar_seed0.json").read_text())["records"][0]
    assert first["Z_names"][UPDATE_NORM] == "update_norm"
    out = {}
    for cand in s5.CANDIDATES:
        differ, patterns = Counter(), Counter()
        distinct, zero, zero_twin, twins, outcome_only = [], 0, 0, 0, 0
        for p in s5.load("imagenetc", cand):
            groups = defaultdict(list)
            for i, (z, b) in enumerate(zip(p["Z"], p["B"])):
                groups[key(z, b)].append(i)
            distinct.append(len(groups))
            zero += int((p["Z"][:, UPDATE_NORM] == 0).sum())
            split = [c.split("|") for c in p["cond"]]
            for g in groups.values():
                if len(g) == 1:
                    continue
                twins += len(g)
                zero_twin += sum(p["Z"][i, UPDATE_NORM] == 0 for i in g)
                assert len({tuple(split[i][:2]) for i in g}) == 1, "a twin group crosses blocks"
                diff = [f for f, vals in zip(fields, zip(*(split[i] for i in g))) if len(set(vals)) > 1]
                differ[" and ".join(diff)] += len(g)
                patterns[f"{split[g[0]][1]}: " + " = ".join(sorted(split[i][4] for i in g))] += 1
            twinned = {i for g in groups.values() if len(g) > 1 for i in g}
            for i in range(len(split)):
                same_b = [j for j in range(len(split)) if j != i and split[j][:2] == split[i][:2] and p["B"][j] == p["B"][i]]
                outcome_only += bool(same_b) and i not in twinned
        out[cand] = {
            "distinct_rows_of_135": sum(distinct), "distinct_rows_by_stream_seed_of_27": distinct,
            "cells_with_exact_twin": twins, "twin_cells_by_differing_condition_field": dict(differ),
            "twin_groups_by_severity_and_composition": dict(sorted(patterns.items())),
            "cells_with_zero_update_norm": zero, "twin_cells_with_zero_update_norm": int(zero_twin),
            "cells_without_exact_twin_sharing_B_within_block_and_seed": outcome_only,
        }
    same = [int(sum(key(a, b) == key(c, d) for a, b, c, d in zip(p["Z"], p["B"], q["Z"], q["B"])))
            for p, q in zip(s5.load("imagenetc", "eata"), s5.load("imagenetc", "sar"))]
    assert all(p["cond"] == q["cond"] for p, q in zip(s5.load("imagenetc", "eata"), s5.load("imagenetc", "sar")))
    out["rows_identical_in_eata_and_sar_by_stream_seed_of_27"] = same
    return out


def other_imagenetc_census():
    """Counts only, for the ImageNet-C record sets outside SOURCE; see the docstring."""
    out = {}
    for name, (tables, fields, files) in OTHER_IMAGENETC.items():
        units, missing = [], []
        for file, seed in files:
            path = RESULTS / file
            rel = path.relative_to(REPO).as_posix()
            if not path.exists():
                missing.append(rel)
                continue
            if path.suffix == ".jsonl":
                # one record per line; the benefit is stored as candidate_benefit and the condition as condition_id
                lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
                by_candidate = {lines[0]["arm_name"]: [
                    {"Z": r["Z"], "B": r["candidate_benefit"], "condition": r["condition_id"]} for r in lines]}
            else:
                d = json.loads(path.read_text())
                # checkpoints hold {candidate: rows} with both accuracies; per-condition files hold one candidate with B
                by_candidate = d["rows"] if "rows" in d else {d["method"]: d["records"]}
            for cand, rows in by_candidate.items():
                rows = [{**r, "B": r["B"] if "B" in r else r["aa"] - r["a0"]} for r in rows]
                groups = defaultdict(list)
                for r in rows:
                    groups[key(r["Z"], r["B"])].append(r["condition"].split("|"))
                differ = Counter()
                for g in groups.values():
                    assert all(len(c) == len(fields) for c in g)
                    if len(g) > 1:
                        differ[" and ".join(f for f, v in zip(fields, zip(*g)) if len(set(v)) > 1)] += len(g)
                units.append({"file": rel, "candidate": cand, "stream_seed": seed, **counts(rows),
                              "twin_cells_by_differing_condition_field": dict(differ)})
        out[name] = {"used_by": tables, "condition_fields": list(fields), "units": units, "files_not_found": missing}
    return out


def print_other(other):
    for name, r in other.items():
        print(f"{name} ({r['used_by']}); files not found: {r['files_not_found']}")
        for u in r["units"]:
            print("  " + " ".join(f"{k}={v}" for k, v in u.items()))


def add_other_census(path):
    """Set census.other_imagenetc_record_sets in an existing results file and change nothing else."""
    result = json.loads(path.read_text())
    other = other_imagenetc_census()
    print_other(other)
    missing = [f for r in other.values() for f in r["files_not_found"]]
    if missing:
        sys.exit(f"nothing written, files not found: {missing}")
    result["census"]["other_imagenetc_record_sets"] = other
    path.write_text(json.dumps(result, indent=1) + "\n")


# ---------------------------------------------------------------- step 2: grouped cross-fit
def twin_groups(p):
    g = defaultdict(list)
    for i, (z, b) in enumerate(zip(p["Z"], p["B"])):
        g[key(z, b)].append(i)
    return list(g.values())


def assign(ids, groups, alpha=s5.ALPHA, n_folds=5, random_state=0):
    """Mirror of the splitting code of controlled_grid_crossfit, with groups as the unit."""
    n = len(ids)
    assert len(set(ids)) == n and sorted(i for g in groups for i in g) == list(range(n))
    names = [min(ids[i] for i in g) for g in groups]
    minimum_calibration, minimum_fit = min_calibration_size(alpha), 2
    folds_required = math.ceil(n / (n - minimum_calibration - minimum_fit))
    fold_count = min(len(groups), max(2, n_folds, folds_required))
    score_order = _stable_order(names, salt="score-fold", random_state=random_state)
    out = []
    for f in range(fold_count):
        score_groups = score_order[f::fold_count]
        remaining = sorted(set(range(len(groups))) - set(score_groups))
        local = _stable_order([names[j] for j in remaining], salt=f"calibration-fold:{f}", random_state=random_state)
        ordered = [groups[remaining[j]] for j in local]
        n_remaining = sum(map(len, ordered))
        target = min(max(minimum_calibration, math.ceil(0.30 * n_remaining)), n_remaining - minimum_fit)
        assert target >= minimum_calibration
        cal, j = [], 0
        while len(cal) < target:
            cal += ordered[j]
            j += 1
        fit = [i for g in ordered[j:] for i in g]
        assert len(fit) >= minimum_fit
        out.append(([i for j in score_groups for i in groups[j]], fit, cal))
    return out


def fit_folds(p, folds):
    Z, B = p["Z"], p["B"]
    pred, rad = np.full(len(B), np.nan), np.full(len(B), np.inf)
    for score, fit, cal in folds:
        m = GradientBoostingRegressor(**GBRT).fit(Z[fit], B[fit])
        rad[score] = split_conformal_rank_radius(np.abs(m.predict(Z[cal]) - B[cal]), s5.ALPHA)
        pred[score] = m.predict(Z[score])
    assert np.isfinite(pred).all() and np.isfinite(rad).all()
    return pred, rad, decide_batch(pred, rad, alpha=s5.ALPHA)


def salted(p, k):
    return p["ids"] if k == 0 else [f"salt={k}|{i}" for i in p["ids"]]


def exposure(p, folds):
    """Scored cells with a twin in their own fitting / calibration / either set, and set sizes per scored cell."""
    row = [key(z, b) for z, b in zip(p["Z"], p["B"])]
    e = np.zeros(8)
    for score, fit, cal in folds:
        assert not (set(score) & set(fit) or set(score) & set(cal) or set(fit) & set(cal))
        F, C = {row[i] for i in fit}, {row[i] for i in cal}
        inf, inc = np.array([row[i] in F for i in score]), np.array([row[i] in C for i in score])
        e += [inf.sum(), inc.sum(), (inf | inc).sum()] + [len(score) * v for v in (len(fit), len(F), len(cal), len(C), len(C) / (len(C) + 1))]
    return e


EXPOSURE = ("scored_cells_with_twin_in_fitting", "scored_cells_with_twin_in_calibration", "scored_cells_with_twin_in_either",
            "fitting_cells", "distinct_fitting_rows", "calibration_cells", "distinct_calibration_rows", "m_over_m_plus_1")


def run(job):
    """One panel under one assignment with twins kept together; k = 0 is the canonical assignment."""
    bench, cand, k = job
    parts, grouped, plain = [], np.zeros(8), np.zeros(8)
    n = 0
    for p in s5.load(bench, cand):
        ids, groups = salted(p, k), twin_groups(p)
        folds = assign(ids, groups)
        row = [key(z, b) for z, b in zip(p["Z"], p["B"])]
        for score, fit, cal in folds:  # the property this script exists for
            S, F, C = ({row[i] for i in x} for x in (score, fit, cal))
            assert not (S & F or S & C or F & C), "a copy crosses roles"
        assert sorted(i for f in folds for i in f[0]) == list(range(len(ids)))
        grouped += exposure(p, folds)
        plain += exposure(p, assign(ids, [[i] for i in range(len(ids))]))
        parts.append(fit_folds(p, folds))
        n += len(ids)
    pred, rad, act = (np.concatenate(x) for x in zip(*parts))
    per_cell = np.array([1, 1, 1, n, n, n, n, n])
    return (job, pred, rad, act.astype(str)), grouped / per_cell, plain / per_cell


def mirror_check(job):
    """Every cell its own group: identical folds, predictions, radii and actions to the library."""
    bench, cand = job
    for p in s5.load(bench, cand):
        lib = controlled_grid_crossfit(p["Z"], p["B"], sample_ids=p["ids"], alpha=s5.ALPHA, n_folds=5, **GBRT)
        folds = assign(p["ids"], [[i] for i in range(len(p["ids"]))])
        assert lib.protocol["status"] == "ok" and len(folds) == len(lib.protocol["folds"])
        for (score, fit, cal), f in zip(folds, lib.protocol["folds"]):
            got = [_sha256_json(sorted(p["ids"][i] for i in x)) for x in (score, fit, cal)]
            assert got == [f["score_ids_sha256"], f["estimator_fit_ids_sha256"], f["residual_calibration_ids_sha256"]]
        pred, rad, act = fit_folds(p, folds)
        assert np.array_equal(pred, lib.prediction) and np.array_equal(rad, lib.radius) and np.array_equal(act.astype(str), lib.action.astype(str))
    return f"{bench}/{cand}"


# ---------------------------------------------------------------- steps 3-5
def headline(r):
    g, pa = r["fold_averaged_gaps"], r["per_assignment"]
    return {
        "share_inclusion_at_least_0.90": s5.share(np.array(pa["inclusion"]) >= 0.90),
        **{f"false_share_of_{n}": sum(pa[f"false_{n}"]) / sum(pa[n]) if sum(pa[n]) else None for n in ("adapt", "freeze")},
        "kga_mean_regret": r["kga_regret"]["mean"], "kga_sd": r["kga_regret"]["sd"],
        "share_below_always_adapt": r["share_kga_regret_below"]["always_adapt"],
        "share_below_always_freeze": r["share_kga_regret_below"]["always_freeze"],
        "share_below_both": r["share_kga_regret_below"]["both"],
        **{f"{n}_mean": r["counts"][n]["mean"] for n in s5.COUNTS},
        "share_zero_false_adapt": r["share_zero_false_adapt"], "inclusion_mean": r["inclusion"]["mean"],
        "point_mean_regret": r["point_rule"]["regret"]["mean"], "point_false_adapt_mean": r["point_rule"]["false_adapt"]["mean"],
        "point_share_below_both": r["point_rule"]["share_regret_below"]["both"],
        "point_share_below_kga": r["point_rule"]["share_regret_below_kga"],
        **{f"gap_{pol}": g[pol]["condition"]["gap"] for pol in g},
        **{f"ci_{pol}_{u}": g[pol][u]["ci95"] for pol in g for u in g[pol]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--attach-other", type=Path, metavar="FILE")
    ap.add_argument("--census-other-only", action="store_true")
    a = ap.parse_args()
    if a.census_other_only:
        if a.attach_other:
            ap.error("--census-other-only cannot be combined with --attach-other")
        add_other_census(a.out)
        return
    t0 = time.time()
    cen, detail = census(), imagenetc_detail()
    print("census")
    for n, r in cen["summary"].items():
        print(f"  {n:18s} " + " ".join(f"{k}={v}" for k, v in r.items()))
    print(json.dumps(cen["rows_repeated_across_units"], indent=1))
    print(json.dumps(detail, indent=1), flush=True)
    cen["other_imagenetc_record_sets"] = other_imagenetc_census()
    print_other(cen["other_imagenetc_record_sets"])

    ref = json.loads(s5.OUT.read_text())
    same_env = ref["environment"] == s5.env()
    keys = [(b, c) for b in s5.N_ASSIGN for c in s5.CANDIDATES]
    panels, side = {}, {}
    with ProcessPoolExecutor(s5.WORKERS) as ex:
        mirrored = list(ex.map(mirror_check, keys))
        print("mirror equals library on", mirrored, flush=True)
        canonical = {j[0][0][:2]: j for j in ex.map(run, [(b, c, 0) for b, c in keys])}
        for b, c in keys:
            name = f"{b}/{c}"
            res = list(ex.map(run, [(b, c, k) for k in range(1, s5.N_ASSIGN[b] + 1)], chunksize=5))
            can, can_g, can_p = canonical[(b, c)]
            can_score, _ = s5.score(s5.benefit(b, c), *can[1:])
            old = ref["panels"][name]
            stored = ref["reproduction_gate"]["panels"][name]["stored"]
            r = s5.panel(b, c, [x[0] for x in res], {"stored": stored, "here": can_score})
            q = r.pop("canonical_regret")
            r["canonical_assignment"] = {
                "copies_together": can_score, "percentile_among_assignments": q["percentile_here"],
                "copies_not_together_same_environment": ref["reproduction_gate"]["panels"][name]["here"] if same_env else None,
                "copies_not_together_stored": stored, "percentile_of_stored_among_grouped_assignments": q["percentile_stored"]}
            if b == "imagenetc":
                r["block_interval_check"] = {
                    pol: {"copies_together": small_sample_check(r["fold_averaged_gaps"][pol]["coarse"]),
                          "copies_not_together_s5": small_sample_check(old["fold_averaged_gaps"][pol]["coarse"])}
                    for pol in r["fold_averaged_gaps"]}
                print(name, json.dumps(r["block_interval_check"]))
            twins = cen["summary"][name]["cells_with_exact_twin"]
            r["cells_with_exact_twin"] = twins
            r["split_composition"] = {
                "note": "first three: number of scored cells; the others: averages over scored cells",
                **{lab: {"canonical": dict(zip(EXPOSURE, c0.tolist())),
                         "mean_over_assignments": dict(zip(EXPOSURE, np.mean([x[i] for x in res], axis=0).tolist()))}
                   for lab, i, c0 in (("copies_together", 1, can_g), ("copies_not_together", 2, can_p))}}
            assert not any(x[1][:3].any() for x in res) and not can_g[:3].any()
            equal = r["per_assignment"] == old["per_assignment"] and r["fold_averaged_gaps"] == old["fold_averaged_gaps"]
            if twins == 0 and same_env:
                assert equal, f"{name}: no twins, but results differ from S5"
                assert can_score == ref["reproduction_gate"]["panels"][name]["here"]
            panels[name] = r
            side[name] = {"cells_with_exact_twin": twins, "identical_to_s5": equal if same_env else None,
                          "s5_copies_not_together": headline(old), "s9_copies_together": headline(r)}
            print(f"\n## {name}: twins {twins}, identical to s5 {equal} (same environment {same_env}), {time.time() - t0:.0f} s")
            print("  canonical", can_score, "percentile", q["percentile_here"], "stored value's percentile", q["percentile_stored"])
            if twins:
                for h in headline(r):
                    print(f"  {h:28s} s5 {side[name]['s5_copies_not_together'][h]}  s9 {side[name]['s9_copies_together'][h]}")
                print("  regret", r["kga_regret"], "\n  counts", r["counts"], "\n  inclusion", r["inclusion"], "zero wrong", r["share_zero_wrong"])
                print("  point", r["point_rule"])
                for pol, d in r["fold_averaged_gaps"].items():
                    for u, v in d.items():
                        print("  gap", pol, u, {k: w for k, w in v.items() if k != "unit_gaps"})
                print("  split", json.dumps(r["split_composition"]))
            sys.stdout.flush()
    check = {}
    for name, want in CHECK.items():
        h = {**side[name]["s9_copies_together"], "cells_with_twin": side[name]["cells_with_exact_twin"]}
        h["ci_condition"], h["ci_coarse"] = h["ci_always_freeze_condition"], h["ci_always_freeze_coarse"]
        check[name] = {k: {"independent_check": v, "here": h[k]} for k, v in want.items()}
        print(name, check[name])
    result = {
        "analysis": "s9_duplicate_cells",
        "status": "retrospective; added in revision after an independent check had computed the main quantities in scratch; one source checkpoint per benchmark",
        "environment": s5.env(),
        "config": {"alpha": s5.ALPHA, "n_assignments": s5.N_ASSIGN, "salts": "1..n, as in s5", "gbrt": GBRT, "n_boot": s5.N_BOOT,
                   "bootstrap_seed": s5.BOOT_SEED, "twin": "identical Z and B, same candidate and stream seed, exact equality"},
        "checks": {"mirror_equals_library_canonical_assignment": mirrored, "same_environment_as_s5_file": same_env,
                   "no_copy_crosses_roles_in_any_fold": True},
        "census": cen, "imagenetc_twin_detail": detail, "panels": panels, "side_by_side_with_s5": side,
        "comparison_with_independent_check": check,
    }
    result["other_environment"] = None
    if a.attach_other:
        o = json.loads(a.attach_other.read_text())
        result["other_environment"] = {
            "environment": o["environment"], "checks": o["checks"],
            "panels": {n: {"copies_together": o["side_by_side_with_s5"][n]["s9_copies_together"],
                           "canonical_assignment_copies_together": v["canonical_assignment"]["copies_together"],
                           "block_interval_check": {q: w["copies_together"] for q, w in v.get("block_interval_check", {}).items()}}
                       for n, v in o["panels"].items()}}
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"\nrun time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
