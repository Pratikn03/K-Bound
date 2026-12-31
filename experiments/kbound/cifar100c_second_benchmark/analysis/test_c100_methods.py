"""Part B: ALine, the monitor, thresholds, forests, and the earlier comparison reproduced by the new functions.

    nice -n 10 python3.11 -m pytest -q -p no:cacheprovider analysis/test_c100_methods.py
"""
import importlib.util
import itertools
import json
import math
import sys

import c100_base as B
import c100_gate as G
import c100_methods as M
import numpy as np
import pytest
from scipy.special import ndtr, ndtri

NOTES = B.KB / "closest_methods_cifar10c/notes"


def script(path):
    spec = importlib.util.spec_from_file_location("checked_" + path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def full(n, pairs, values, diagonal=1.0):
    A = np.full((n, n), diagonal)
    for (i, j), v in zip(pairs, values, strict=True):
        A[i, j] = A[j, i] = v
    return A


# ---------------------------------------------------------------- ALine
def on_a_line(n=7, a=0.8, b=-0.3, seed=1):
    r, pairs = np.random.default_rng(seed), list(itertools.combinations(range(n), 2))
    acc, agr = r.uniform(0.6, 0.95, n), r.uniform(0.6, 0.97, len(pairs))
    return pairs, acc, agr, ndtr(a * ndtri(acc) + b), ndtr(a * ndtri(agr) + b)


def test_aline_is_exact_for_models_on_a_line():
    for n, seed in ((3, 1), (7, 2), (32, 3), (97, 4)):
        pairs, acc, agr, true, shifted = on_a_line(n, seed=seed)
        q = M.aline(full(n, pairs, agr), full(n, pairs, shifted), acc, 5000)
        assert np.abs(q["D"] - true).max() < 1e-9 and np.abs(q["S"] - true).max() < 1e-9
        assert q["a"] == pytest.approx(0.8) and q["b"] == pytest.approx(-0.3) and q["r2"] == pytest.approx(1) and q["pairs"] == len(pairs)


def test_aline_agrees_with_the_check_of_the_notes():
    N, r = script(NOTES / "aline_formula_check.py"), np.random.default_rng(3)
    n, y_id, y_ood = 12, r.integers(100, size=5000), r.integers(100, size=2000)
    skill = r.uniform(0.4, 0.9, n)
    say = lambda y, s: np.stack([np.where(r.random(len(y)) > p, r.integers(100, size=len(y)), y) for p in s]).astype(np.uint8)  # noqa: E731
    P, Q = say(y_id, skill), say(y_ood, 0.7 * skill)
    s, d, a, b, pairs, *_ = N.aline(P, y_id, Q)
    q = M.aline(M.agreement(P), M.agreement(Q), (P == y_id).mean(1), 5000)
    assert np.allclose(q["S"], s, atol=1e-10) and np.allclose(q["D"], d, atol=1e-10) and (q["a"], q["b"]) == pytest.approx((a, b)) and q["pairs"] == len(pairs)
    s, d, *_, pairs, _, _ = N.aline(P, y_id, Q, keep=lambda x, y: 0.05 <= x <= 0.6 and 0.05 <= y <= 0.6)
    q = M.aline(M.agreement(P), M.agreement(Q), (P == y_id).mean(1), 5000, (0.05, 0.6))
    ok = np.isfinite(q["D"])
    assert q["pairs"] == len(pairs) and np.allclose(q["D"][ok], d[ok], atol=1e-9)


def test_agreement():
    P = np.array([[1, 2, 3, 4], [1, 2, 3, 5], [0, 0, 0, 4]], np.uint8)
    assert np.array_equal(M.agreement(P), [[1, .75, .25], [.75, 1, 0], [.25, 0, 1]])


def test_aline_degenerate_fits():
    pairs, acc, agr, true, shifted = on_a_line(5, seed=6)
    nan = lambda q: not np.isfinite(q["D"]).any()  # noqa: E731
    assert nan(M.aline(full(2, [(0, 1)], [.8]), full(2, [(0, 1)], [.7]), acc[:2], 5000))                            # fewer than 3 pairs
    q = M.aline(full(5, pairs, np.full(10, .8)), full(5, pairs, shifted), acc, 5000)
    assert nan(q) and math.isnan(q["a"])                                                                              # all clean agreements equal
    two = np.where(np.arange(10) < 8, 1.0, agr)
    assert nan(M.aline(full(5, pairs, two), full(5, pairs, shifted), acc, 5000))                                     # agreements of 1 are left out: two pairs left
    # a model without a kept pair has no estimate (a plain solver would say 0.5); the others are still exact
    cut = [1.0 if 4 in p else v for p, v in zip(pairs, agr)]
    q = M.aline(full(5, pairs, cut), full(5, pairs, shifted), acc, 5000)
    assert np.isnan(q["D"][4]) and np.abs(q["D"][:4] - true[:4]).max() < 1e-9 and np.isfinite(q["S"]).all()
    # a cycle of even length does not fix the accuracies; with a triangle it does
    ring = [(0, 1), (1, 2), (2, 3), (0, 3)]
    p4 = list(itertools.combinations(range(4), 2))
    v = dict(zip(pairs, agr))
    w = dict(zip(pairs, shifted))
    even = M.aline(full(4, p4, [v[p] if p in ring else 1.0 for p in p4]), full(4, p4, [w[p] for p in p4]), acc[:4], 5000)
    odd = M.aline(full(4, p4, [v[p] if p in ring + [(0, 2)] else 1.0 for p in p4]), full(4, p4, [w[p] for p in p4]), acc[:4], 5000)
    assert nan(even) and np.abs(odd["D"] - true[:4]).max() < 1e-9
    q = M.aline(full(5, pairs, agr), full(5, pairs, shifted), np.array([1.0, 0.0, .7, .8, .9]), 5000)
    assert np.isfinite(q["D"]).all()                                                                                 # accuracies of 0 and 1 are moved half an image inside


def test_accuracy_line():
    x = np.array([.5, .6, .7, .8])
    q = M.accuracy_line(x, ndtr(0.5 * ndtri(x) - 0.2), 5000, 10000)
    assert (q["slope"], q["intercept"], q["r2"]) == pytest.approx((0.5, -0.2, 1.0)) and math.isnan(M.accuracy_line(np.full(4, .5), x, 5000, 10000)["r2"])


# ---------------------------------------------------------------- the monitor
def test_monitor_is_the_published_rule():
    N, r = script(NOTES / "poem_monitor_arithmetic.py"), np.random.default_rng(4)
    source = r.gamma(2, .5, 5000).astype(np.float32)
    streams = [r.gamma(2, s, n) for s, n in ((.5, 800), (.9, 64), (.2, 32), (3, 800), (.5, 32))]
    q, c = np.unique(source.astype(float), return_counts=True)
    p = np.cumsum(c) / len(source)
    want = [math.log(max(1.0, N.monitor([float(np.interp(z, q, p)) for z in s])[1].max())) for s in streams]
    got = M.monitor_scores(source, streams)
    assert np.allclose(got, want, atol=1e-9) and got[3] > math.log(100) > got[4]
    assert M.monitor_scores(source, [np.array([np.nan] * 5)])[0] == 0


def test_monitor_agrees_with_the_run_code():
    path = B.STUDY / "colab/poem_adapter.py"
    if not path.exists():
        pytest.skip("the run code is not there yet")
    A, r = script(path), np.random.default_rng(5)
    source, z = r.gamma(2, .5, 5000).astype(np.float32), r.gamma(2, .8, 800)
    _, _, wealth, _ = A.watch_batch(A.Monitor(), A.SourceEntropies(source), z)
    assert M.monitor_scores(source, [z])[0] == pytest.approx(max(0, wealth.max()), abs=1e-9)


# ---------------------------------------------------------------- thresholds
def brute(D, k, rule):
    v = sorted(set(D.tolist()))
    taus = [-np.inf, *[(a + b) / 2 for a, b in zip(v, v[1:])], np.inf]
    reg = [sum(max(b, 0) - b * (x >= t) for x, b in zip(D, k)) for t in taus]
    if rule == "cal-regret":
        return max(t for t, q in zip(taus, reg) if q == min(reg))
    return min(t for t in taus if sum((x >= t) and b <= 0 for x, b in zip(D, k)) * 400 <= len(D))


def test_thresholds_against_plain_loops():
    r = np.random.default_rng(6)
    for i in range(60):
        n = 50 if i < 40 else 900
        D = r.normal(size=n).round(1 if i % 2 else 6)
        k = np.rint(100 * (D + r.normal(0, 1.5, n))).astype(int)
        t = M.thresholds(D, k, k / 2000)
        for rule in ("cal-regret", "cal-few"):
            assert t[rule] == brute(D, k, rule)
        assert t["cal-10%"] == B.AB.threshold(D, k / 2000)
    D, k = np.array([.1, .2, .3]), np.array([5, 5, 5])
    assert M.thresholds(D, k, k)["cal-regret"] == -np.inf and M.thresholds(D, -k, -k) == dict.fromkeys(M.RULES, np.inf)
    assert M.thresholds(D, 0 * k, 0.0 * k)["cal-regret"] == np.inf and M.thresholds(np.full(3, np.nan), k, k) == dict.fromkeys(M.RULES, np.inf)
    a = np.array([1.0, np.nextafter(1.0, 2)])                    # neighbouring numbers: the midpoint must still part them
    assert M.thresholds(a, np.array([-5, 5]), np.array([-1., 1.]))["cal-regret"] == a[1]
    assert M.thresholds(np.append(D, np.nan), np.append(k, -999), np.append(k, -999.0))["cal-regret"] == -np.inf


def invented_panel(seeds=(0, 1), seed=0):
    r = np.random.default_rng(seed)
    n = len(seeds) * 960
    typ = np.tile([c.split("|")[0] for c in B.CONDITIONS], len(seeds))
    k = np.rint(r.normal(30, 60, n)).astype(int)
    return dict(k=k, B=k / 2000, type=typ, seed=np.repeat(seeds, 960))


def test_rows_of_a_score():
    d = invented_panel()
    a = [(np.flatnonzero(d["type"] == t), np.flatnonzero(d["type"] != t)) for t in B.TYPES]
    odd = np.arange(1920) % 2 == 0
    b = [(np.flatnonzero(odd), np.flatnonzero(~odd)), (np.flatnonzero(~odd), np.flatnonzero(odd))]
    gate = d["k"] > 60
    D = d["k"].astype(float)
    D[7] = np.nan
    rows = M.job_score(d, 1, {"D1": gate, "D3": gate, "D1-group": gate}, a, b, b, D)
    assert rows["native"]["false_adapt"] == 0 and rows["native"]["cells_not_finite"] == 1 and rows["native"]["regret_images"] == max(d["k"][7], 0)
    assert rows["cal-few (a)"]["false_adapt_pct"] <= 0.5 and rows["ranking cut (a)"]["adapt"] == gate.sum()
    assert {q["kind"] for r in rows.values() for q in r["against"].values()} == {M.MAIN_A, M.MAIN_B, M.FAVOURS, "unseen type", "sensitivity"}
    assert set(rows["cal-regret (a)"]["against"]) == {"D3", "D1"} and set(rows["cal-regret (b)"]["against"]) == {"D1"}
    assert rows["native"]["against"]["D1"]["verdict"] == B.WORSE                    # the perfect score has lower regret than the gate
    none = M.job_score(d, 1, {"D1": gate, "D3": gate, "D1-group": gate}, a, b, b, np.full(1920, np.nan))
    assert all(r["adapt"] == 0 for n, r in none.items() if "ranking" not in n) and none["native"]["cells_not_finite"] == 1920


def test_ranking_cut():
    d = dict(seed=np.array([0, 0, 0, 1, 1, 1]))
    gate = np.array([1, 0, 0, 1, 1, 0], bool)
    assert B.cut(d, np.array([.1, .5, .5, np.nan, .2, .3]), gate).tolist() == [False, True, False, False, True, True]


# ---------------------------------------------------------------- the earlier comparison, reproduced
def test_the_earlier_comparison_is_reproduced():
    """cal-10% and the native rule on the 6,480 CIFAR-10-C cells: the stored counts and regrets of the earlier analysis, both fold schemes."""
    zip_file = B.KB / "published_baselines_cifar10c/colab_results/kbound_published_baselines_results.zip"
    stored = json.loads((B.KB / "published_baselines_cifar10c/results/analysis.json").read_text())["adapters"]
    records, _ = B.AB.load(zip_file)
    est = [dict(condition=r["condition"], stream_seed=r["stream_seed"], method=m, **r["scores"][s]) for r in records for m, s in ((r["method"], "fa"), ("frozen", "f0"))]
    for c in ("tent", "sar"):
        d = B.panel(records, c, B.SEEDS, B.AR.CONDITIONS)
        hashes = []
        for s in B.SEEDS:
            i = d["seed"] == s
            hashes += G.job_d1({k: d[k][i] for k in ("Z", "B", "ids")})[3]
        a, b, _ = M.score_folds(d, dict(hashes=hashes, group_folds=[]))
        own = [r for r in est if r["method"] in (c, "frozen")]
        for key, D in M.estimator_scores(d, own, c).items():
            for scheme, folds in (("calibrated_type_left_out", a), ("calibrated_kga_folds", b)):
                q = B.summary(d, B.decide(d["k"], M.calibrated(D, d["k"], d["B"], folds)[0]["cal-10%"]))
                w = stored[c]["estimators"][key][scheme]
                assert (q["adapt"], q["false_adapt"], q["regret_images"]) == (w["adapt"], w["wrong_adapt"], w["regret_images"]), (c, key, scheme)
            with np.errstate(invalid="ignore"):
                q, w = B.summary(d, B.decide(d["k"], D > 0)), stored[c]["estimators"][key]["native"]
            assert (q["adapt"], q["false_adapt"], q["regret_images"]) == (w["adapt"], w["wrong_adapt"], w["regret_images"])


# ---------------------------------------------------------------- MORPHEUS-style
def test_forests_do_not_see_what_they_score(monkeypatch):
    monkeypatch.setitem(B.CFG, "forest", 8)
    r = np.random.default_rng(7)
    types, X = np.repeat(B.TYPES[:5], 12), r.normal(size=(60, 3))
    Y = X[:, :2] + r.normal(0, .1, (60, 2))
    one = M.job_forest_a(X, Y, types, "gaussian_noise", "shot_noise")
    Z = Y.copy()
    Z[np.isin(types, ["gaussian_noise", "shot_noise"])] = 99
    assert all(np.array_equal(a, b) for a, b in zip(one, M.job_forest_a(X, Z, types, "gaussian_noise", "shot_noise"))) and one[0].shape == (12, 2)
    ids, strength = [f"cell {i}" for i in range(60)], np.tile(["mild", "aggressive"], 30)
    te, dv = np.arange(12), np.arange(12, 60)
    (score, cal), = M.job_forest_b(X, Y, strength, ids, [(te, dv)])
    W = Y.copy()
    W[te] = 99
    (score2, cal2), = M.job_forest_b(X, W, strength, ids, [(te, dv)])
    assert np.array_equal(score, score2) and np.array_equal(cal, cal2) and np.isfinite(score).all() and np.isfinite(cal).all()
    W = Y.copy()
    W[dv[0]] = 99                                                # a calibration cell does not enter its own score
    (_, cal3), = M.job_forest_b(X, W, strength, ids, [(te, dv)])
    assert np.array_equal(cal[0], cal3[0]) and not np.array_equal(cal, cal3)


def test_undefined_features_become_minus_one():
    rows = [dict(stream_seed=0, condition="x", set=s, **dict.fromkeys(M.MORPHEUS_KEYS, 2.0)) for s in ("stream", "pool")]
    rows[0]["NC2b"] = float("nan")
    F, n = M.feature_table(rows, [(0, "x")])
    assert n == 1 and F[0, 0, M.MORPHEUS_KEYS.index("NC2b")] == -1 and (np.delete(F[0].ravel(), M.MORPHEUS_KEYS.index("NC2b")) == 2).all()
    assert [M.columns(F, f, M.SETS[""]).shape[1] for f in M.FORM] == [2, 12, 12]


def test_choosing_an_action():
    K = np.array([[10, 12, 9], [10, 8, 9], [10, 10, 7]] * 2)
    d = dict(type=np.repeat(["fog", "snow"], 3), images=100)
    q = M.choose(d, np.array([1, 0, 1, 2, 2, 0]), K, 1)
    assert q["harmed"] == 3 and q["chosen"] == [2, 2, 2] and q["best_choice_pct"] == pytest.approx(100 * 4 / 6) and q["regret_pp"]["mean"] == pytest.approx(100 * 4 / 6 / 100)
    assert M.best_on_average(d["type"], np.array([[1, 5]] * 3 + [[5, 1]] * 3)).tolist() == [0, 0, 0, 1, 1, 1]


def test_restricted_panel():
    r = np.random.default_rng(8)
    n = 3 * 960
    d = dict(k=np.arange(n), type=np.tile([c.split("|")[0] for c in B.CONDITIONS], 3), seed=np.repeat([0, 1, 2], 960))
    folds = [dict(score=960 * s + np.arange(j, 960, 5), cal=960 * s + np.arange((j + 1) % 5, 960, 5)) for s in range(3) for j in range(5)]
    raw = {x: r.random((2, n)) for x in ("D1", "D3", "D1-group")} | dict(folds=folds, group_folds=folds, hashes=[f"{i}" for i in range(15)])
    e, q = M.restrict(d, raw, [0, 2])
    assert len(e["k"]) == 1920 and q["hashes"] == [str(i) for i in (*range(5), *range(10, 15))] and len(q["folds"]) == 10
    assert np.array_equal(e["k"][q["folds"][5]["score"]], 1920 + np.arange(0, 960, 5)) and np.array_equal(q["D1"][0], raw["D1"][0][d["seed"] != 1])


def test_type_interval_with_unequal_types():
    t = np.array(["fog"] * 3 + ["snow"])
    q = M.type_interval(t, np.array([1., 1., 1., 5.]), 1)
    assert q["mean"] == 3 and q["types"] == 2 and M.type_interval(t[:3], np.ones(3), 1)["bootstrap95"] is None


def test_names_are_those_of_the_run_code():
    path = B.STUDY / "colab/kb100_common.py"
    if not path.exists():
        pytest.skip("the run code is not there yet")
    import c100_data as D
    K = script(path)
    assert K.blocks() == B.BLOCK_NAMES and K.suffixes() == B.SETTINGS and K.design_conditions() == B.ALL_CONDITIONS and list(K.MODELS) == list(B.MODELS) and K.Z_NAMES == B.Z_NAMES
    assert tuple(K.PARTS) == D.PARTS and K.GRID_PARTS == D.GRID_JOBS and K.POEM_PARTS == D.POEM_PARTS and K.AETTA_PARTS == D.AETTA_PARTS
    for b in B.BLOCK_NAMES:
        c = K.block_conditions(b)
        assert K.cell_names(c) == D.planned_cells(b) and K.poem_names(c) == D.planned_poem(b)

    class S:                                                     # the settings of a real run
        block_list, long_streams = staticmethod(K.blocks), None
    for p in D.PARTS[1:]:
        assert sorted(K.PART_JOBS[p]) == sorted(D.part_jobs(p))
        if p not in D.GRID_JOBS:
            assert sorted(u[1:] for m, s in K.PART_JOBS[p] for u in K.job_units((p, m, s), S)) == sorted(D.planned_units(p))
    assert sorted(j for v in K.SESSION_JOBS.values() for j in v) == sorted((p, *j) for p in D.PARTS[1:] for j in D.part_jobs(p))       # every job in one list
    assert all(K.long_runs(g) == D.long_runs(g) for g in ("main", "rates_poem", "rates_other", "batch4"))
    assert "checked_kb100_common" not in sys.modules


def test_group_folds_keep_a_cell_without_features_with_its_repeat():
    n = 40                                                       # one stream seed, 20 groups of two repeats
    d = dict(type=np.array(["fog"] * n), seed=np.zeros(n, int), group=np.repeat([f"g{i}" for i in range(20)], 2), finite=np.ones(n, bool), cond=np.array([f"c{i}" for i in range(n)]))
    d["finite"][[3, 8, 9, 25]] = False
    raw = dict(hashes=None, group_folds=[dict(score=np.array([i for i in range(n) if (i // 2) % 5 == j and d["finite"][i]])) for j in range(5)])
    old = M.AB.kga_folds
    M.AB.kga_folds = lambda d, h: []
    try:
        g = M.score_folds(d, raw)[2]
    finally:
        M.AB.kga_folds = old
    assert sorted(np.concatenate([a for a, _ in g]).tolist()) == list(range(n))
    for score, cal in g:
        assert not set(d["group"][score]) & set(d["group"][cal])
