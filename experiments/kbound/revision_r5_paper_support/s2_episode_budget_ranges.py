#!/usr/bin/env python3
"""Uncertainty of the coverage of a budget estimated from past labeled deployments.

STATUS. Retrospective and descriptive. Added in revision, after the primary
results and episode_beta_results.json (supplement Table S50) were known.

SOURCE. Everything is derived from the saved file
frontier_sweep_v1/rerun_current_panels/beta_estimability/episode_beta_results.json.
episode_beta.py is NOT rerun and no model is fitted. The file holds, for each
benchmark, margin and deployment set, the coverage in each of five random
fit/history splits, and a condition-cluster bootstrap interval for that split.
It does not hold per-cell hits.

QUANTITIES, per benchmark x margin (ATC-style, GBRT) x held-out factor:
 pooled    hits over all scored cells and all splits.
 stored    the bracket stored as coverage_pooled_ci. Recomputed here: it is an
           exact binomial (Clopper-Pearson) 95% interval on pooled hits. It
           treats every scored cell in every split as independent, although each
           deployment set is scored five times and cells share conditions. It is
           not a cluster bootstrap.
 range     lowest and highest coverage over held-out levels (mean of the five
           splits within a level) and over single splits. For the random split
           the "levels" are three random deployment sets. Ranges, not intervals.
 condition condition-cluster interval. UNIT RESAMPLED: the complete condition
           string (corruption, severity, protocol, batch, strength and, where
           present, repeat), carrying all its cells in the deployment set. The
           resampling (2,000 draws, percentile) was done by episode_beta.py
           within one deployment set and split, with margin and budget fixed.
           The stored split intervals are combined here from their distances
           below and above the estimate:
             1. average over the five splits of a level (upper bound on the
                distance for their mean: splits are treated as fully dependent);
             2. over levels with weights w proportional to cells: root sum of
                squares of w*distance if the factor partitions the conditions
                (corruption, severity, protocol, batch, strength), since the
                levels then share no condition; plain weighted sum (full
                dependence, conservative) if the same conditions recur in every
                level (seed, method) or can recur (random split).
             3. on CIFAR-10-C the 432 condition strings are 216 settings with two
                repeats each, which episode_beta.py resampled as separate units.
                Distances are multiplied by sqrt(2), the largest factor by which
                merging pairs can raise the standard error (repeats fully
                dependent). ImageNet-C has 27 conditions without repeats.
           The interval therefore allows for dependence within a complete setting
           (all repeats, methods, seeds and splits); without step 3 it is saved as
           condition_cluster_interval_repeats_separate.
           It is an approximation, and it says nothing about new levels. A split
           with coverage exactly 1 has a zero-width stored interval; counted.
 level     Student t 95% interval over level means, unweighted, clipped to
           [0, 1]. UNIT: the held-out level with all its cells and all five
           splits. Two to six levels, so it is wide; with two levels (one degree
           of freedom) it carries almost no information. The levels were chosen,
           not sampled, and history overlaps between levels: indicative only.

RANDOMNESS. None: no resampling is done here, so there is no seed to set.

Run from the repository root:
  python3.11 experiments/kbound/revision_r5_paper_support/s2_episode_budget_ranges.py
"""
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.stats import beta, t

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "frontier_sweep_v1/rerun_current_panels/beta_estimability/episode_beta_results.json"
FACTOR = dict(RAND="Nothing (random split)", LOSO="Stream seed", LOPROT="Class-balance protocol", LOBATCH="Batch size",
              LOMO="Adaptation method", LOCO="Corruption type", LOSTR="Adaptation strength", LOSEV="Corruption severity")
REPEATS = dict(cifar10c=2, imagenetc=1)  # repeats per setting in the panel design
MARGIN = dict(M_atc4="ATC-style", M_gbm="GBRT")
PARTITIONS_CONDITIONS = {"LOPROT", "LOBATCH", "LOCO", "LOSTR", "LOSEV"}
# pooled, lowest and highest level mean (%), from an independent earlier check; compared, never enforced.
VERIFIED = {
    ("cifar10c", "RAND"): ((90.3, 89.8, 91.3), (90.7, 90.3, 90.9)), ("cifar10c", "LOSO"): ((89.9, 88.4, 92.2), (89.7, 87.5, 91.6)),
    ("cifar10c", "LOPROT"): ((89.4, 88.4, 90.3), (87.6, 85.7, 88.8)), ("cifar10c", "LOBATCH"): ((89.8, 86.6, 92.5), (88.2, 82.4, 92.0)),
    ("cifar10c", "LOMO"): ((88.0, 76.9, 98.2), (84.8, 72.6, 94.6)), ("cifar10c", "LOCO"): ((77.5, 56.0, 89.9), (61.3, 37.9, 93.7)),
    ("cifar10c", "LOSTR"): ((81.9, 68.4, 95.4), (73.6, 52.0, 95.2)), ("cifar10c", "LOSEV"): ((31.6, 8.7, 54.5), (48.8, 10.0, 87.5)),
    ("imagenetc", "RAND"): ((87.1, 83.4, 93.3), (88.9, 85.9, 91.1)), ("imagenetc", "LOSO"): ((88.0, 70.4, 94.6), (88.8, 71.6, 95.8)),
    ("imagenetc", "LOPROT"): ((84.1, 57.6, 98.2), (77.4, 51.7, 91.3)), ("imagenetc", "LOMO"): ((72.9, 35.9, 97.9), (71.4, 30.1, 99.6)),
    ("imagenetc", "LOCO"): ((90.3, 88.9, 91.4), (89.4, 88.1, 91.9)), ("imagenetc", "LOSEV"): ((87.5, 76.9, 96.9), (61.1, 30.7, 79.6)),
}


def clopper_pearson(h, n):
    return [float(beta.ppf(.025, h, n - h + 1)) if h else 0.0, float(beta.ppf(.975, h + 1, n - h)) if h < n else 1.0]


def main():
    d = json.loads(SRC.read_text())
    groups = defaultdict(lambda: defaultdict(list))
    for r in d["rows"]:
        groups[r["dataset"], r["family"], r["estimator"]][r["protocol"].split("/")[1]].append(r)
    out, diffs, cp_ok = [], [], 0
    for ds in ("cifar10c", "imagenetc"):
        for fam in FACTOR:
            for j, est in enumerate(MARGIN):
                lev = groups.get((ds, fam, est))
                if not lev:
                    continue
                rs = [r for v in lev.values() for r in v]
                n = sum(r["n_dep"] for r in rs)
                hits = sum(round(r["coverage"] * r["n_dep"]) for r in rs)
                pooled = hits / n
                stored = d["summary"][f"{ds}|{est}|{fam}"]
                same = bool(np.allclose(clopper_pearson(hits, n), stored["coverage_pooled_ci"], atol=1e-9, rtol=0))
                cp_ok += same
                assert all(len(v) == d["n_fh_splits"] for v in lev.values())
                assert abs(pooled - stored["coverage_pooled"]) < 1e-12
                mean = {k: float(np.mean([r["coverage"] for r in v])) for k, v in lev.items()}
                w = np.array([v[0]["n_dep"] for v in lev.values()], float)
                w /= w.sum()
                # distances from the split estimate to the stored split interval, averaged within a level
                dist = np.array([[np.mean([r["coverage"] - r["coverage_ci"][0] for r in v]),
                                  np.mean([r["coverage_ci"][1] - r["coverage"] for r in v])] for v in lev.values()])
                assert np.isfinite(dist).all() and (dist > -1e-12).all()
                wd = w[:, None] * dist
                part = fam in PARTITIONS_CONDITIONS
                low, up = np.sqrt((wd ** 2).sum(0)) if part else wd.sum(0)
                f = np.sqrt(REPEATS[ds])
                m = np.array(list(mean.values()))
                half = float(t.ppf(.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m)))
                split = [r["coverage"] for r in rs]
                out.append(dict(
                    benchmark=ds, margin=MARGIN[est], held_out=FACTOR[fam], protocol=fam, nominal=1 - d["alpha"],
                    n_levels=len(lev), n_splits=len(rs), n_scored=n, n_scored_once=n // d["n_fh_splits"],
                    pooled_coverage=pooled, stored_interval=stored["coverage_pooled_ci"],
                    stored_interval_is_clopper_pearson_on_pooled_hits=same,
                    level_means=mean, level_range=[float(m.min()), float(m.max())], split_range=[min(split), max(split)],
                    condition_cluster_interval=[max(0., pooled - float(f * low)), min(1., pooled + float(f * up))],
                    condition_cluster_interval_repeats_separate=[max(0., pooled - float(low)), min(1., pooled + float(up))],
                    condition_cluster_combination="root sum of squares over levels" if part else "sum over levels (full dependence)",
                    zero_width_split_intervals=sum(r["coverage_ci"][0] == r["coverage_ci"][1] for r in rs),
                    level_t_interval=[max(0., float(m.mean()) - half), min(1., float(m.mean()) + half)]))
                for what, got, ref in zip(("pooled", "lowest level", "highest level"), (pooled, m.min(), m.max()), VERIFIED[ds, fam][j], strict=True):
                    if abs(100 * got - ref) > 0.0501:
                        diffs.append(dict(benchmark=ds, protocol=fam, margin=MARGIN[est], quantity=what, here=100 * float(got), reference=ref))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/s2_episode_budget_ranges.json").write_text(json.dumps(dict(
        status="RETROSPECTIVE_DESCRIPTIVE_ADDED_IN_REVISION",
        source="experiments/kbound/" + SRC.relative_to(HERE.parent).as_posix(), refitted=False,
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        platform=dict(system=platform.system(), machine=platform.machine()),
        stored_interval_type="Clopper-Pearson 95% on pooled hits; dependent cells and repeated scorings treated as independent",
        condition_cluster_unit="complete condition with all its cells in the deployment set (two repeats merged by a sqrt(2) bound on CIFAR-10-C); stored split intervals combined",
        level_t_unit="held-out level with all its cells and all five fit/history splits",
        rows=out, differences_from_references=diffs), indent=1, allow_nan=False) + "\n")
    f = lambda x: f"[{100 * x[0]:5.1f},{100 * x[1]:6.1f}]"  # noqa: E731
    print(f"{'benchmark':10}{'held out':24}{'margin':10}{'L':>2} pooled  stored (CP)     level range     split range     condition CI    level t CI")
    for r in out:
        print(f"{r['benchmark']:10}{r['held_out']:24}{r['margin']:10}{r['n_levels']:2} {100 * r['pooled_coverage']:5.1f}  "
              + "  ".join(f(r[k]) for k in ("stored_interval", "level_range", "split_range", "condition_cluster_interval", "level_t_interval")))
    print(f"\nstored brackets reproduced as Clopper-Pearson on pooled hits: {cp_ok} of {len(out)}")
    print("differences from verified references:", len(diffs), *diffs, sep="\n  " if diffs else " ")


if __name__ == "__main__":
    main()
