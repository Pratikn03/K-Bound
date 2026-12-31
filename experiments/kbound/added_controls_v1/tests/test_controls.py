"""Hand-made cases with known answers. Run: python3.11 tests/test_controls.py"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import controls as C  # noqa: E402

near = lambda a, b, e=1e-12: abs(a - b) < e  # noqa: E731


def test_score():
    # 100 images, so 1 image = 1 point. Adapted: +10, -4, 0. Not adapted: +6, -2.
    s = C.score([10, -4, 0, 6, -2], [1, 1, 1, 0, 0], 100)
    assert (s["adapt"], s["wrong"]) == (3, 2) and near(s["harm_pp_cells"], 4) and near(s["missed_pp_cells"], 6) and near(s["regret_pp"], 2)
    assert C.score([5, -5], [0, 0], 100)["wrong_share_of_adapt_pct"] is None


def test_random_gate_against_all_sets():
    k, gate = np.array([10, -4, 0, 6, -2]), np.array([1, 0, 0, 0, 1], bool)
    r = C.random_gate(k, gate, 100)
    every = [C.score(k, np.isin(range(5), c), 100) for c in combinations(range(5), 2)]        # the 10 possible sets
    for m in C.MEASURES:
        assert near(np.mean([e[m] for e in every]), r["closed_form_mean"][m])
        assert abs(r["random"][m]["mean"] - r["closed_form_mean"][m]) < 0.05
        assert abs(r["random"][m]["share_at_least_as_good"] - np.mean([e[m] <= r["gate"][m] + 1e-12 for e in every])) < 0.02
    assert r["best_same_size"]["regret_pp"] == 0 and r["best_same_size"]["wrong"] == 0
    assert near(r["gate"]["regret_pp"], 8 / 5) and r == C.random_gate(k, gate, 100)


def test_random_gate_limits():
    k = np.array([3, -1, 2])
    for a in (np.ones(3, bool), np.zeros(3, bool)):                                          # only one set of this size
        r = C.random_gate(k, a, 100)
        assert all(r["random"][m]["share_at_least_as_good"] == 1 and near(r["random"][m]["mean"], r["gate"][m]) for m in C.MEASURES)
    r = C.random_gate(k, np.array([1, 1, 0], bool), 100)                                     # best pair is +3, +2; one pair of three equals it
    assert r["best_same_size"]["regret_pp"] == 0 and abs(r["random"]["wrong"]["mean"] - 2 / 3) < 0.02


def test_tolerance():
    # lower ends in points: +1, 0, -0.3, -1.5, -6, none
    p, r = np.array([.03, .02, .007, -.005, .01, np.nan]), np.array([.02, .02, .01, .01, .07, np.nan])
    k = np.array([4, 2, -1, -3, 8, 9])
    rows = {q["rule"]: q for q in C.tolerance_sweep(k, p, r, 100)}
    assert [rows[f"t={t:g}"]["adapt"] for t in C.TOLERANCES_PP] == [1, 2, 2, 3, 3, 4, 4] and rows["point"]["adapt"] == 4
    assert [rows[f"t={t:g}"]["wrong"] for t in C.TOLERANCES_PP] == [0, 0, 0, 1, 1, 2, 2] and rows["point"]["wrong"] == 1
    assert near(rows["t=0"]["regret_pp"], 19 / 6) and near(rows["t=2"]["harm_pp_cells"], 4) and near(rows["t=2"]["missed_pp_cells"], 17)
    assert (rows["t=0.5"]["adapted_with_B_at_most_minus_t"], rows["t=1"]["adapted_with_B_at_most_minus_t"], rows["t=2"]["adapted_with_B_at_most_minus_t"]) == (1, 1, 1)
    assert (C.tolerance_rule(p, r, 0) == np.array([1, 0, 0, 0, 0, 0], bool)).all()
    assert near(rows["point"]["harm_pp_cells"], 1) and near(rows["point"]["missed_pp_cells"], 9)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
