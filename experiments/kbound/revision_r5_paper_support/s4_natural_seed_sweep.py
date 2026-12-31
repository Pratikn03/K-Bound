#!/usr/bin/env python3
"""S4 - regressor-seed sensitivity of the natural-shift analyses.

STATUS. Retrospective and descriptive. Added in revision, after the primary results and
the single-seed natural-shift results (revision_r1/e10_natural_heldout.py) were known.
All records were already opened.

QUESTION. e10 fits a gradient-boosted regressor with one fixed random seed (0) on 12 to 24
cells per model. How far do the reported numbers, and the statements based on them, move when
only that seed changes?

DESIGN. The three analyses of e10, unchanged except for the regressor's random_state,
which takes every value 0..99 (250 trees, depth 2, rate 0.05, subsample 0.8; exact-rank
split-conformal radius at alpha = 0.10):
  OHval  Office-Home, 14 candidates: fit on validation cells of stream seed 0, calibrate on
         validation cells of stream seed 1, score all 490 test cells.
  OHdom  the same with the scored target domain absent from fitting and calibration.
  CAM    Camelyon17 (Tent, EATA, SAR; 108 cells each): the scored hospital group is absent
         from fitting and calibration. Group id_val = training hospitals, val =
         validation hospital, test = test hospital.
Data loading, partitions and the summary function are imported from e10; the gate is
restated with a seed argument and must equal e10's own gate exactly at seed 0.

WHAT VARIES. Only the regressor seed (tree subsampling and tie-breaking).
WHAT DOES NOT VARY. The roles of the stream and run seeds, the cells, the source
checkpoints, and the software environment. The ranges are therefore NOT confidence
intervals and understate the total uncertainty.

HARM. "Harm per false ADAPT" is the mean of -B over ADAPT decisions with B <= 0, in
percentage points of accuracy (e10's harm_kga averages over all scored cells instead).
For the fixed policy (ADAPT if the mean development benefit is positive) the same mean is
taken over its accepted non-beneficial updates.

ENVIRONMENTS. This file holds one environment: the one whose versions are recorded in it.
The JSON also restates, marked as such and not recomputed, the stored e10 run (Linux/x86-64,
paper's pinned versions) and rounded values that an earlier verification obtained on macOS/arm64
with the pinned versions (PIN) and with scikit-learn 1.9.0 (SK19). The PIN environment
no longer existed when this script was run.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s4_natural_seed_sweep.py
"""
from __future__ import annotations

import json
import platform
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

HERE = Path(__file__).resolve().parent
KB = HERE.parent
sys.path.insert(0, str(KB / "revision_r1"))
import e10_natural_heldout as e10  # noqa: E402  (guarded main; importing writes nothing)

NSEED = 100
ORIGINAL_GATE = e10.gate
GBRT = dict(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8)
CAMS = ("tent", "eata", "sar")

# Earlier verification, 4 significant digits: [seed 0, min, median, max] over seeds 0-99.
VERIFIED = {
    "OHval adapt": dict(SK19=[66, 41, 56.5, 74], PIN=[65, 44, 55.5, 71]),
    "OHval freeze": dict(SK19=[58, 55, 57, 63], PIN=[58, 55, 57, 62]),
    "OHval abstain": dict(SK19=[366, 356, 376.5, 392], PIN=[367, 362, 377, 389]),
    "OHval false_adapt": dict(SK19=[0, 0, 0, 1], PIN=[1, 0, 0, 2]),
    "OHval false_freeze": dict(SK19=[1, 0, 1, 4], PIN=[1, 0, 1, 4]),
    "OHval wrong": dict(SK19=[1, 0, 1, 5], PIN=[2, 0, 1, 5]),
    "OHval committed": dict(SK19=[124, 98, 113.5, 134], PIN=[123, 101, 113, 128]),
    "OHval wrong_per_committed_pct": dict(SK19=[0.8065, 0, 0.8475, 4.386], PIN=[1.626, 0, 0.8658, 4.464]),
    "OHval inclusion_pct": dict(SK19=[90.2, 89.59, 91.84, 93.67], PIN=[90.41, 89.39, 91.63, 93.47]),
    "OHval regret_kga_pp": dict(SK19=[1.299, 1.241, 1.358, 1.443], PIN=[1.32, 1.258, 1.361, 1.438]),
    "OHval without_labelshift regret_kga_pp": dict(SK19=[1.399, 1.336, 1.462, 1.554], PIN=[1.422, 1.355, 1.466, 1.549]),
    "OHval regret_always_adapt_pp": dict(SK19=[4.118, 4.118, 4.118, 4.118], PIN=[4.118, 4.118, 4.118, 4.118]),
    "OHval regret_always_freeze_pp": dict(SK19=[1.716, 1.716, 1.716, 1.716], PIN=[1.716, 1.716, 1.716, 1.716]),
    "OHval regret_fixed_pp": dict(SK19=[0.23, 0.23, 0.23, 0.23], PIN=[0.23, 0.23, 0.23, 0.23]),
    "OHval fixed_non_beneficial_updates": dict(SK19=[60, 60, 60, 60], PIN=[60, 60, 60, 60]),
    "OHval fixed_missed_updates": dict(SK19=[25, 25, 25, 25], PIN=[25, 25, 25, 25]),
    "OHval sar_online_aggressive false_freeze": dict(SK19=[0, 0, 0, 0], PIN=[0, 0, 0, 0]),
    "OHval labelshift inclusion_pct": dict(SK19=[91.43, 85.71, 94.29, 100], PIN=[91.43, 85.71, 94.29, 100]),
    "OHdom adapt": dict(SK19=[26, 12, 30.5, 52], PIN=[20, 5, 30, 46]),
    "OHdom freeze": dict(SK19=[62, 47, 55, 63], PIN=[49, 48, 55, 65]),
    "OHdom abstain": dict(SK19=[402, 384, 404, 423], PIN=[421, 382, 405, 428]),
    "OHdom false_adapt": dict(SK19=[2, 0, 1, 7], PIN=[0, 0, 1, 6]),
    "OHdom false_freeze": dict(SK19=[9, 0, 4, 9], PIN=[0, 0, 4, 9]),
    "OHdom wrong": dict(SK19=[11, 0, 5, 12], PIN=[0, 0, 4, 15]),
    "OHdom committed": dict(SK19=[88, 67, 86, 106], PIN=[69, 62, 85, 108]),
    "OHdom wrong_per_committed_pct": dict(SK19=[12.5, 0, 6.012, 12.66], PIN=[0, 0, 5.362, 14.52]),
    "OHdom inclusion_pct": dict(SK19=[80, 78.57, 80.41, 82.24], PIN=[80.61, 78.37, 80.61, 82.86]),
    "OHdom regret_kga_pp": dict(SK19=[1.626, 1.545, 1.604, 1.673], PIN=[1.65, 1.552, 1.605, 1.702]),
    "OHdom without_labelshift regret_kga_pp": dict(SK19=[1.751, 1.664, 1.728, 1.802], PIN=[1.777, 1.671, 1.729, 1.833]),
    "OHdom regret_always_adapt_pp": dict(SK19=[4.118, 4.118, 4.118, 4.118], PIN=[4.118, 4.118, 4.118, 4.118]),
    "OHdom regret_always_freeze_pp": dict(SK19=[1.716, 1.716, 1.716, 1.716], PIN=[1.716, 1.716, 1.716, 1.716]),
    "OHdom regret_fixed_pp": dict(SK19=[0.2457, 0.2457, 0.2457, 0.2457], PIN=[0.2457, 0.2457, 0.2457, 0.2457]),
    "OHdom fixed_non_beneficial_updates": dict(SK19=[54, 54, 54, 54], PIN=[54, 54, 54, 54]),
    "OHdom fixed_missed_updates": dict(SK19=[30, 30, 30, 30], PIN=[30, 30, 30, 30]),
    "OHdom sar_online_aggressive false_freeze": dict(SK19=[8, 0, 3, 8], PIN=[0, 0, 3, 8]),
    "OHdom labelshift inclusion_pct": dict(SK19=[20, 17.14, 20, 34.29], PIN=[20, 17.14, 20, 25.71]),
    "CAM tent inclusion_pct": dict(SK19=[53.7, 46.3, 52.78, 58.33], PIN=[52.78, 47.22, 51.85, 59.26]),
    "CAM tent false_adapt": dict(SK19=[12, 9, 12, 17], PIN=[12, 9, 12, 17]),
    "CAM tent false_adapt_pct_of_cells": dict(SK19=[11.11, 8.333, 11.11, 15.74], PIN=[11.11, 8.333, 11.11, 15.74]),
    "CAM tent wrong_per_committed_pct": dict(SK19=[24.49, 19.57, 24.49, 35.42], PIN=[24, 20.83, 24.74, 35.42]),
    "CAM tent harm_per_false_adapt_pp": dict(SK19=[1.912, 1.84, 2.119, 2.717], PIN=[1.912, 1.84, 2.143, 2.629]),
    "CAM tent harm_per_scored_cell_pp": dict(SK19=[0.2125, 0.161, 0.2346, 0.4277], PIN=[0.2125, 0.1863, 0.2441, 0.3689]),
    "CAM eata inclusion_pct": dict(SK19=[43.52, 30.56, 39.81, 50], PIN=[32.41, 32.41, 39.81, 50.93]),
    "CAM eata false_adapt": dict(SK19=[14, 11, 14, 20], PIN=[15, 12, 14, 19]),
    "CAM eata false_adapt_pct_of_cells": dict(SK19=[12.96, 10.19, 12.96, 18.52], PIN=[13.89, 11.11, 12.96, 17.59]),
    "CAM eata wrong_per_committed_pct": dict(SK19=[21.13, 17.65, 21.13, 28], PIN=[22.54, 17.65, 21.13, 27.03]),
    "CAM eata harm_per_false_adapt_pp": dict(SK19=[1.011, 0.944, 1.011, 1.293], PIN=[1.055, 0.9155, 1.011, 1.3]),
    "CAM eata harm_per_scored_cell_pp": dict(SK19=[0.1311, 0.1013, 0.1311, 0.2035], PIN=[0.1465, 0.1058, 0.1311, 0.1926]),
    "CAM sar inclusion_pct": dict(SK19=[26.85, 22.22, 26.85, 30.56], PIN=[28.7, 19.44, 26.85, 30.56]),
    "CAM sar false_adapt": dict(SK19=[20, 18, 22, 24], PIN=[20, 18, 22, 27]),
    "CAM sar false_adapt_pct_of_cells": dict(SK19=[18.52, 16.67, 20.37, 22.22], PIN=[18.52, 16.67, 20.37, 25]),
    "CAM sar wrong_per_committed_pct": dict(SK19=[30.3, 27.27, 32.35, 34.29], PIN=[30.3, 27.27, 32.35, 36.49]),
    "CAM sar harm_per_false_adapt_pp": dict(SK19=[0.6299, 0.5993, 0.6259, 0.6299], PIN=[0.6299, 0.5859, 0.6259, 0.6299]),
    "CAM sar harm_per_scored_cell_pp": dict(SK19=[0.1166, 0.104, 0.1275, 0.1356], PIN=[0.1166, 0.104, 0.1275, 0.1483]),
    "CAM total false_adapt": dict(SK19=[46, 42, 48, 55], PIN=[47, 43, 48, 57]),
    "CAM total false_adapt training_hospitals_held_out": dict(SK19=[44, 40, 46, 53], PIN=[45, 41, 46, 55]),
    "CAM total false_adapt elsewhere": dict(SK19=[2, 2, 2, 2], PIN=[2, 2, 2, 2]),
    "CAM total wrong": dict(SK19=[47, 43, 49, 56], PIN=[48, 43, 49, 58]),
    "CAM total committed": dict(SK19=[186, 178, 186, 198], PIN=[187, 176, 187, 198]),
}


def seeded_gate(seed):
    """e10.gate with the regressor seed as a parameter."""
    def gate(fit, cal, score):
        X = lambda q: np.array([r["Z"] for r in q], float)  # noqa: E731
        Y = lambda q: np.array([r["B"] for r in q], float)  # noqa: E731
        m = GradientBoostingRegressor(random_state=seed, **GBRT).fit(X(fit), Y(fit))
        res = np.sort(np.abs(m.predict(X(cal)) - Y(cal)))
        k = int(np.ceil((len(res) + 1) * (1 - e10.ALPHA)))
        eps = float(res[k - 1]) if k <= len(res) else float("inf")
        fixed = float(np.mean(np.concatenate([Y(fit), Y(cal)]))) > 0
        return [dict(B=r["B"], pred=float(p), eps=eps, n_fit=len(fit), n_cal=len(cal), fixed_adapt=fixed)
                for r, p in zip(score, m.predict(X(score)), strict=True)]
    return gate


def flat(d):
    return [x for v in d.values() for x in v]


def adapted(cells):
    return [x for x in cells if x["pred"] - x["eps"] > 0]


def harm(cells):
    """Mean accuracy lost (percentage points) over accepted updates with B <= 0."""
    bad = [-100 * x["B"] for x in cells if x["B"] <= 0]
    return float(np.mean(bad)) if bad else None


def common(tag, s):
    wrong, com = s["false_adapt"] + s["false_freeze"], s["adapt"] + s["freeze"]
    return {f"{tag} {k}": v for k, v in dict(
        adapt=s["adapt"], freeze=s["freeze"], abstain=s["abstain"], false_adapt=s["false_adapt"], false_freeze=s["false_freeze"],
        wrong=wrong, committed=com, inclusion_pct=100 * s["inclusion"], wrong_per_committed_pct=100 * wrong / com if com else 0.0,
        false_adapt_pct_of_cells=100 * s["false_adapt"] / s["n"], abstain_pct=100 * s["abstain"] / s["n"], regret_kga_pp=100 * s["regret_kga"],
        regret_always_adapt_pp=100 * s["regret_adapt"], regret_always_freeze_pp=100 * s["regret_freeze"], regret_fixed_pp=100 * s["regret_fixed"]).items()}


def quantities(seed, verify=False):
    e10.gate = ORIGINAL_GATE if verify else seeded_gate(seed)
    A, D = e10.officehome()
    C = e10.camelyon()
    o, S = {}, e10.summary
    for tag, d in (("OHval", A), ("OHdom", D)):
        s = S(flat(d))
        o |= common(tag, s)
        o[f"{tag} fixed_non_beneficial_updates"] = s["fixed_false_adapt"]
        o[f"{tag} fixed_missed_updates"] = s["fixed_false_freeze"]
        o[f"{tag} fixed_harm_per_non_beneficial_update_pp"] = harm([x for x in flat(d) if x["fixed_adapt"]])
        o[f"{tag} harmful_adapt_B_below_0"] = sum(x["B"] < 0 for x in adapted(flat(d)))
        rest = S(flat({c: v for c, v in d.items() if c != "labelshift"}))
        o[f"{tag} without_labelshift regret_kga_pp"] = 100 * rest["regret_kga"]
        o[f"{tag} without_labelshift regret_always_adapt_pp"] = 100 * rest["regret_adapt"]
        o[f"{tag} without_labelshift inclusion_pct"] = 100 * rest["inclusion"]
        by = {c: S(v) for c, v in d.items()}
        o[f"{tag} sar_online_aggressive false_freeze"] = by["sar_online_aggressive"]["false_freeze"]
        o[f"{tag} labelshift inclusion_pct"] = 100 * by["labelshift"]["inclusion"]
        o[f"{tag} freeze_outside_three_candidates"] = sum(v["freeze"] for c, v in by.items() if c not in ("conservative", "labelshift", "sar_online_aggressive"))
    parts = {}
    for c in CAMS:
        cells = C[c]["all"]
        o |= common(f"CAM {c}", S(cells))
        o[f"CAM {c} harm_per_false_adapt_pp"] = harm(adapted(cells))
        o[f"CAM {c} harm_per_scored_cell_pp"] = 100 * S(cells)["harm_kga"]
        parts[c] = {h: S(v) for h, v in C[c]["by_group"].items()}
        for h, v in parts[c].items():
            o[f"CAM {c} {h} false_adapt"], o[f"CAM {c} {h} inclusion_pct"] = v["false_adapt"], 100 * v["inclusion"]
    for k in ("adapt", "freeze", "abstain", "false_adapt", "false_freeze", "wrong", "committed"):
        o[f"CAM total {k}"] = sum(o[f"CAM {c} {k}"] for c in CAMS)
    o["CAM total wrong_per_committed_pct"] = 100 * o["CAM total wrong"] / o["CAM total committed"]
    o["CAM total false_adapt training_hospitals_held_out"] = sum(parts[c]["id_val"]["false_adapt"] for c in CAMS)
    o["CAM total false_adapt elsewhere"] = o["CAM total false_adapt"] - o["CAM total false_adapt training_hospitals_held_out"]
    o["CAM lowest candidate inclusion_pct"] = min(o[f"CAM {c} inclusion_pct"] for c in CAMS)
    o["CAM highest candidate inclusion_pct"] = max(o[f"CAM {c} inclusion_pct"] for c in CAMS)
    return o


def stored_run():
    """The quoted quantities in the committed e10 result file (Linux/x86-64); not recomputed."""
    j = json.loads((KB / "revision_r1/results/e10_natural_heldout.json").read_text())
    o = common("OHval", j["officehome_validation_to_test"]["pooled"]) | common("OHdom", j["officehome_heldout_domain"]["pooled"])
    for t, k in (("OHval", "officehome_validation_to_test"), ("OHdom", "officehome_heldout_domain")):
        s = j[k]["pooled"]
        o[f"{t} fixed_non_beneficial_updates"], o[f"{t} fixed_missed_updates"] = s["fixed_false_adapt"], s["fixed_false_freeze"]
        o[f"{t} fixed_harm_per_non_beneficial_update_pp"] = 100 * s["harm_fixed"] * s["n"] / s["fixed_false_adapt"]
        o[f"{t} sar_online_aggressive false_freeze"] = j[k]["by_candidate"]["sar_online_aggressive"]["false_freeze"]
    for c in CAMS:
        g = j["camelyon17_heldout_hospital_group"][c]
        s = g["all"]
        o |= common(f"CAM {c}", s)
        o[f"CAM {c} harm_per_false_adapt_pp"] = 100 * s["harm_kga"] * s["n"] / s["false_adapt"]
        o[f"CAM {c} harm_per_scored_cell_pp"] = 100 * s["harm_kga"]
    for k in ("false_adapt", "wrong", "committed"):
        o[f"CAM total {k}"] = sum(o[f"CAM {c} {k}"] for c in CAMS)
    o["CAM total false_adapt training_hospitals_held_out"] = sum(j["camelyon17_heldout_hospital_group"][c]["by_group"]["id_val"]["false_adapt"] for c in CAMS)
    o["CAM total false_adapt elsewhere"] = o["CAM total false_adapt"] - o["CAM total false_adapt training_hospitals_held_out"]
    return o


STATEMENTS = {
    "OHval inclusion is within 4 points of the nominal 90%": lambda z: abs(z["OHval inclusion_pct"] - 90) <= 4,
    "OH inclusion is lower with the domain held out than on validation-to-test": lambda z: z["OHdom inclusion_pct"] < z["OHval inclusion_pct"],
    "OH held-out-domain inclusion is below 90%": lambda z: z["OHdom inclusion_pct"] < 90,
    "OHval: no accepted update reduced accuracy (no ADAPT with B < 0)": lambda z: z["OHval harmful_adapt_B_below_0"] == 0,
    "OHdom: no accepted update reduced accuracy (no ADAPT with B < 0)": lambda z: z["OHdom harmful_adapt_B_below_0"] == 0,
    "OHdom: false ADAPT is below 10% of cells": lambda z: z["OHdom false_adapt_pct_of_cells"] < 10,
    "OHval: FREEZE only on conservative, label shift and SAR online aggressive": lambda z: z["OHval freeze_outside_three_candidates"] == 0,
    "OHval: KGA regret is above the fixed policy": lambda z: z["OHval regret_kga_pp"] > z["OHval regret_fixed_pp"],
    "OHval: KGA regret is below always-adapt": lambda z: z["OHval regret_kga_pp"] < z["OHval regret_always_adapt_pp"],
    "OHval: KGA regret is below always-freeze": lambda z: z["OHval regret_kga_pp"] < z["OHval regret_always_freeze_pp"],
    "OHval without label shift: KGA regret is above always-adapt": lambda z: z["OHval without_labelshift regret_kga_pp"] > z["OHval without_labelshift regret_always_adapt_pp"],
    "OHval: exactly one wrong decision in each direction": lambda z: z["OHval false_adapt"] == z["OHval false_freeze"] == 1,
    "OH: ADAPT decisions fall when the domain is held out": lambda z: z["OHdom adapt"] < z["OHval adapt"],
    "OH: wrong decisions rise when the domain is held out": lambda z: z["OHdom wrong"] > z["OHval wrong"],
    "OH: wrong decisions are equal": lambda z: z["OHdom wrong"] == z["OHval wrong"],
    "OH: wrong decisions fall when the domain is held out": lambda z: z["OHdom wrong"] < z["OHval wrong"],
    "OH: wrong decisions rise from exactly 2 to exactly 9": lambda z: (z["OHval wrong"], z["OHdom wrong"]) == (2, 9),
    "OHdom: at least 9 wrong decisions": lambda z: z["OHdom wrong"] >= 9,
    "OHdom: no wrong decision": lambda z: z["OHdom wrong"] == 0,
    "OHdom: exactly 6 false FREEZE for SAR online aggressive": lambda z: z["OHdom sar_online_aggressive false_freeze"] == 6,
    "CAM: inclusion is below 60% for all three candidates": lambda z: z["CAM highest candidate inclusion_pct"] < 60,
    "CAM: inclusion order Tent > EATA > SAR": lambda z: z["CAM tent inclusion_pct"] > z["CAM eata inclusion_pct"] > z["CAM sar inclusion_pct"],
    "CAM Tent: false ADAPT at or above 10% of cells": lambda z: z["CAM tent false_adapt_pct_of_cells"] >= 10,
    "CAM EATA: false ADAPT above 10% of cells": lambda z: z["CAM eata false_adapt_pct_of_cells"] > 10,
    "CAM SAR: false ADAPT above 10% of cells": lambda z: z["CAM sar false_adapt_pct_of_cells"] > 10,
    "CAM: exactly two false ADAPT outside the training hospitals, both Tent on the validation hospital":
        lambda z: z["CAM total false_adapt elsewhere"] == 2 == z["CAM tent val false_adapt"],
    "CAM: always-adapt has lower regret than KGA and always-freeze for all three candidates":
        lambda z: all(z[f"CAM {c} regret_always_adapt_pp"] < min(z[f"CAM {c} regret_kga_pp"], z[f"CAM {c} regret_always_freeze_pp"]) for c in CAMS),
}


def main():
    ref = quantities(0, verify=True)
    with ProcessPoolExecutor(4) as ex:
        runs = list(ex.map(quantities, range(NSEED)))
    assert runs[0] == ref, "seeded gate differs from e10's gate at seed 0"
    lin = stored_run()
    q = {}
    for k in runs[0]:
        x = [r[k] for r in runs if r[k] is not None]
        q[k] = dict(seed0=runs[0][k], min=float(np.min(x)), median=float(np.median(x)), max=float(np.max(x)), stored_linux_run=lin.get(k))
        if len(x) < NSEED:
            q[k]["seeds_defined"] = len(x)
    comp, bad = [], []
    for k, v in VERIFIED.items():
        here = [q[k][a] for a in ("seed0", "min", "median", "max")]
        row = dict(quantity=k, here=here, verified_SK19=v["SK19"], verified_PIN=v["PIN"],
                   agrees_with_SK19=all(abs(a - b) <= 6e-4 * max(1, abs(b)) for a, b in zip(here, v["SK19"], strict=True)))
        comp.append(row)
        bad += [] if row["agrees_with_SK19"] else [k]
    state = {k: sum(map(bool, map(f, runs))) for k, f in STATEMENTS.items()}
    outside = [k for k, v in q.items() if v["stored_linux_run"] is not None and not v["min"] - 1e-9 <= v["stored_linux_run"] <= v["max"] + 1e-9]
    payload = dict(
        analysis="S4", status="RETROSPECTIVE_DESCRIPTIVE; added in revision after the primary results were known",
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        platform=dict(system=platform.system(), machine=platform.machine()),
        alpha=e10.ALPHA, gbrt=GBRT, regressor_seeds=[0, NSEED - 1],
        varies="regressor random_state only", does_not_vary="roles of stream and run seeds, cells, source checkpoints, software environment",
        interpretation="ranges over regressor seeds, not confidence intervals",
        environments=dict(
            this_run="all entries of quantities (except stored_linux_run), statements, distributions and per_seed; versions above",
            stored_linux_run="committed revision_r1/results/e10_natural_heldout.json; Linux/x86-64, numpy 2.4.4, scipy 1.17.1, scikit-learn 1.8.0, seed 0; not recomputed",
            verified_PIN="earlier verification; macOS/arm64, Python 3.12.13, numpy 2.4.4, scipy 1.17.1, scikit-learn 1.8.0; environment no longer available, rounded values restated, not recomputed",
            verified_SK19="earlier verification; macOS/arm64, Python 3.11.14, numpy 2.3.5, scipy 1.17.1, scikit-learn 1.9.0; rounded values restated"),
        seed0_equals_e10_gate=True, stored_linux_values_outside_seed_range=outside,
        quantities=q, statements_holding_of_100_seeds=state,
        distributions={k: {str(a): n for a, n in sorted(Counter(r[k] for r in runs).items())} for k in ("OHval wrong", "OHdom wrong", "OHdom false_adapt", "OHdom false_freeze", "CAM total wrong")},
        comparison_with_verified=dict(columns=["seed0", "min", "median", "max"], tolerance="4 significant digits", disagreements_with_SK19=bad, rows=comp),
        per_seed=[{k: r[k] for k in VERIFIED} for r in runs])
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/s4_natural_seed_sweep.json").write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
    g = lambda x: "-" if x is None else f"{x:.4g}"  # noqa: E731
    print(f"{'quantity':58} {'stored':>7} {'seed 0':>7} {'min':>7} {'median':>7} {'max':>7}")
    for k in VERIFIED:
        v = q[k]
        print(f"{k:58} {g(v['stored_linux_run']):>7} {g(v['seed0']):>7} {g(v['min']):>7} {g(v['median']):>7} {g(v['max']):>7}")
    print("\nseeds (of 100) in which each statement holds")
    for k, n in state.items():
        print(f"{n:4}  {k}")
    print("\nquantities disagreeing with the verified SK19 values:", bad)
    print("stored Linux values outside the seed range:", outside)


if __name__ == "__main__":
    main()
