"""Part A against the ORIGINAL functions and stored results on the saved CIFAR-10-C records (six types), and small cases.

    nice -n 10 python3.11 -m pytest -q -p no:cacheprovider analysis/test_c100_gate.py
"""
import json
from fractions import Fraction

import c100_base as B
import c100_gate as G
import numpy as np
import pytest

AR = B.AR
STORED = json.loads((B.KB / "replication_cifar10c_sources/results/analysis.json").read_text())["panels"]["M0s"]


def panel10(records, c, seeds=B.SEEDS):
    return B.panel([dict(r, stream_seed=r["seed"]) for r in records], c, seeds, AR.CONDITIONS)


@pytest.fixture(scope="session")
def panels():
    saved = AR.load_saved()
    out = {c: panel10(saved, c) for c in B.CANDS}
    for c, d in out.items():
        for k, v in AR.panel(saved, c, AR.SEEDS).items():
            assert k == "env" or np.array_equal(d[k], v), k
    return out


@pytest.fixture(scope="session")
def pool():
    with B.Pool(2) as p:
        yield p


@pytest.fixture(scope="session")
def raw(panels, pool):
    return G.fit_designs(panels, pool, what=("D1", "D1-group", "U1", "D2", "D3"))


@pytest.mark.parametrize("c", B.CANDS)
def test_designs_give_the_stored_numbers(panels, raw, c):
    """D1, U1, D2 and D3 on the saved panel: the counts, regrets and inclusions stored by analyze_replication.py."""
    d = panels[c]
    for name, want in (("D1", STORED[c]["primary"]), ("U1", STORED[c]["unseen"]["U1"]), ("D2", STORED[c]["unseen"]["U2"]), ("D3", STORED[c]["unseen"]["U3"])):
        m = G.measure(d, *raw[c][name], B.BOOT_SEED[c])
        assert (m["adapt"], m["freeze"], m["abstain"], m["false_adapt"], m["false_freeze"], m["included"]) == tuple(want[k] for k in ("adapt", "freeze", "abstain", "false_adapt", "false_freeze", "included"))
        assert m["regret_images"] == want["regret_images"]["kga"] and all(m["rules"][k]["regret_images"] == want["regret_images"][k] for k in ("always_adapt", "always_freeze", "point_rule"))
        assert m["rules"]["point_rule"]["false_adapt"] == want["point_rule_false_adapt"]
        assert m["mean_radius_pp"] == pytest.approx(want["mean_radius_pp"], abs=1e-12) and m["regret_pp"] == pytest.approx(want["regret_pp"]["kga"], abs=1e-12)
        assert m["inclusion_by_type_pct"] == pytest.approx(want["inclusion_by_type_pct"])


def test_interval_is_that_of_the_original(panels, raw):
    d = panels["tent"]
    q = B.decide(d["k"], G.act(*raw["tent"]["D1"])[0])
    diff = B.decide(d["k"], np.ones(len(d["k"]), bool))["regret"] - q["regret"]
    a, b = AR.gap_interval(d, diff, 7), B.interval(d["type"], diff, 7, order=sorted(set(d["type"].tolist())))
    assert b["bootstrap95"] == pytest.approx(a["bootstrap95_pp"], abs=1e-12) and b["t95"] == pytest.approx(a["t95_pp"], abs=1e-12)
    assert b["mean"] == pytest.approx(a["mean_of_type_means_pp"], abs=1e-12) and b["resolved"] == (a["resolved"] and a["t_interval_agrees"])


def test_verdicts_under_the_old_limits_are_those_of_the_original(panels, raw, pool):
    """AR.judge on the stored numbers against judge() with the old limits, for the three candidates."""
    old = AR.analyse_panels({"M0s": {c: dict(d, env=np.full(len(d["B"]), "saved")) for c, d in panels.items()}}, type("P", (), {"map": lambda _, j: [AR.work(x) for x in j]})())["M0s"]
    for c, d in panels.items():
        x = {n: G.measure(d, *raw[c][n], AR.BOOT_SEED[c]) for n in ("D1", "U1", "D3")}
        for m in x.values():                              # the original interval has the types in alphabetical order and another seed for always freeze
            g = B.decide(d["k"], np.zeros(len(d["k"]), bool))
            assert m["rules"]["always_freeze"]["regret_images"] == g["regret"].sum()
        x["gates"] = G.simple_gates(d)
        assert x["gates"] == old[c]["gates"]
        assert G.judge(c, x, G.OLD_LIMITS, exposure=Fraction(50, 2160)) == AR.judge(c, old[c], 1)


def test_limits_are_those_printed_in_the_plan():
    lim = lambda h, c, k: [round(float(abs(G.REF[h][c]) * f), 4) for f in (Fraction(1, k), k)]  # noqa: E731
    assert lim("H1", "tent", 3) == [4.07, 36.63] and lim("H2", "tent", 3) == [0.2067, 1.86] and lim("H3", "eata", 3) == [0.0567, 0.51] and lim("H4", "sar", 3) == [0.0433, 0.39]
    assert [round(100 * x, 2) for x in lim("H6", "tent", 3)] == [1.36, 12.22] and lim("H10", "sar", 3) == [0.4367, 3.93]
    assert G.NEW_LIMITS["few"] * 4800 == 12 and int(G.OLD_LIMITS["few"] * 4800) == 11 and G.EXPOSURE * 4800 == 115 and G.EXPOSURE * 2880 == 69


def fake(n=4800, **kw):
    """Measures that meet every limit of 'replicated' for the candidate, to be spoilt one by one."""
    iv = lambda g: dict(loss_difference_pp=dict(side=1 if g > 0 else -1, bootstrap95=[g * .9, g * 1.1] if g > 0 else [g * 1.1, g * .9]))  # noqa: E731
    img = lambda pp: round(pp * n * 20)  # noqa: E731
    gate = img(0.17)
    m = lambda inc, up: dict(cells=n, included=inc * n / 100, regret_images=gate, false_adapt=0, adapt=3000, cells_B_positive=4000, cells_B_not_positive=800,  # noqa: E731
                             rules=dict(always_freeze=dict(regret_images=gate + img(12.9)), always_adapt=dict(regret_images=gate + img(up)), point_rule=dict(regret_images=img(0.03), false_adapt=round(.04 * n))),
                             minus_gate=dict(always_freeze=iv(12.9), always_adapt=iv(up)))
    return dict(D1=m(90, kw.get("d1", .62)), U1=m(60, .6), D3=m(88, kw.get("d3", .22)), gates={v: {g: dict(regret_images=gate + 9) for g in AR.GATES} for v in ("own", "frozen")})


def test_judge_boundaries(monkeypatch):
    monkeypatch.setattr(G, "observed", lambda h, x: "")
    ok = fake()
    assert set(G.judge("tent", ok, G.NEW_LIMITS).values()) == {G.REP}
    def spoil(path, v):
        x = json.loads(json.dumps(ok))
        q = x
        for k in path[:-1]:
            q = q[k]
        q[path[-1]] = v
        return G.judge("tent", x, G.NEW_LIMITS)
    assert [spoil(("D1", "false_adapt"), v)["H5"] for v in (12, 13, 48, 49)] == [G.REP, G.PART, G.PART, G.NOT]
    assert spoil(("D1", "adapt"), 1999)["H5"] == G.PART
    assert [spoil(("D1", "cells_B_not_positive"), v)["H5"] for v in (114, 115)] == [G.UNTESTABLE, G.REP]
    assert [spoil(("U1", "included"), v * 48)["H8"] for v in (80, 81, 87)] == [G.REP, G.PART, G.NOT]
    assert spoil(("U1", "included"), 87 * 48)["H9"] == G.UNTESTABLE
    assert [spoil(("D3", "included"), v * 48)["H9"] for v in (84, 83, 79)] == [G.REP, G.PART, G.NOT]
    assert [spoil(("D1", "included"), v * 48)["H7"] for v in (87, 86, 83)] == [G.REP, G.PART, G.NOT]
    assert spoil(("D1", "minus_gate", "always_adapt", "loss_difference_pp", "side"), 0)["H2"] == G.PART
    assert G.judge("sar", fake(d1=-.13, d3=-1.31), G.NEW_LIMITS)["H4"] == G.REP and G.judge("sar", ok, G.NEW_LIMITS)["H4"] == G.NOT
    five, four = G.model_verdicts({"tent": ok}, [0, 1, 2, 3, 4]), G.model_verdicts({"tent": ok}, [0, 1, 2, 3])
    assert five["H1"]["tent"]["verdict"] == G.REP and four["H1"]["tent"]["verdict"] == G.PART and "provisional" in G.shown(four["H1"]["tent"]) and G.model_verdicts({"tent": ok}, [0]) is None
    v = lambda x: {"H1": {"tent": dict(verdict=x, provisional=False)}}  # noqa: E731
    j = lambda a, b: G.joint_verdicts(v(a), v(b))["H1"]["tent"]  # noqa: E731
    assert [j(a, b)["verdict"] for a, b in ((G.REP, G.REP), (G.REP, G.NOT), (G.REP, G.PART), (G.NOT, G.NOT), (G.UNTESTABLE, G.REP))] == [G.REP, G.CONTRA, G.PART, G.NOT, G.REP]
    assert j(G.UNTESTABLE, G.REP)["rests_on_one_model"] and not j(G.UNTESTABLE, G.UNTESTABLE)["rests_on_one_model"]


# ---------------------------------------------------------------- folds and leakage
def test_folds_by_group(panels):
    d = B.take(panels["tent"], panels["tent"]["seed"] == 0)
    seen = np.zeros(len(d["B"]), int)
    for te, cal, fit in G.group_folds(d, "tent", 0):
        parts = [set(d["group"][i].tolist()) for i in (te, cal, fit)]
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]) and len(te) + len(cal) + len(fit) == len(d["B"])
        assert len(parts[1]) == int(np.ceil(.3 * len(parts[1] | parts[2])))
        seen[te] += 1
    assert (seen == 1).all()


def test_no_label_of_a_scored_cell_reaches_its_margin(panels, raw):
    """Changing the benefits of one type changes no margin and no decision of the held-out designs on that type."""
    d, q = panels["tent"], raw["tent"]
    for kind in G.TUNED.values():
        a, used = G.margins_d3(d, q, kind)
        e, flip = dict(d, k=d["k"].copy()), d["type"] == "fog"
        e["k"][flip] = -5 * e["k"][flip] - 3
        b, _ = G.margins_d3(e, q, kind)
        assert np.array_equal(a[flip], b[flip]) and len(used) == 30
    one, many = G.margins_d1(d, q, ("regret", 1))
    for f, m in zip(q["folds"], many):
        assert not set(f["score"].tolist()) & set(f["cal"].tolist())
        assert np.array_equal(one[f["score"]], q["D1"][0][f["score"]] > m)


def test_nested_models_never_see_the_type(panels):
    d = B.take(panels["sar"], panels["sar"]["seed"] == 1)
    P, N = G.job_nested(d)
    assert np.isfinite(P).all() and all(np.isnan(N[d["type"] == t, a]).all() and np.isfinite(N[d["type"] != t, a]).all() for a, t in enumerate(B.types_of(d)))
    e = dict(d, B=np.where(d["type"] == "fog", 9.0, d["B"]))
    P2, N2 = G.job_nested(e)
    fog, a = d["type"] == "fog", B.types_of(d).index("fog")
    assert np.array_equal(P[fog], P2[fog]) and np.array_equal(N[~fog, a], N2[~fog, a]) and np.array_equal(N[fog][:, :a], N2[fog][:, :a])


def test_transfer_is_that_of_the_original(panels, pool):
    """Two invented models: the saved records, and copies with shuffled outcomes. T0, T1, T2 of AR.transfer, order 'grid'."""
    other = {}
    for i, (c, d) in enumerate(panels.items()):
        o = np.concatenate([np.flatnonzero(d["seed"] == s)[np.random.default_rng([i, s]).permutation(432)] for s in B.SEEDS])
        other[c] = dict(d, **{k: d[k][o] for k in ("B", "a0", "aa", "k")})
    env = lambda x: {c: dict(d, env=np.full(len(d["B"]), "saved")) for c, d in x.items()}  # noqa: E731
    want = AR.transfer({"M101": env(panels), "M102": env(other)}, [0, 1, 2, 3, 4], type("P", (), {"map": lambda _, j: [AR.work(x) for x in j]})())
    got = G.transfer({"M101": panels, "M102": other}, [0, 1, 2, 3, 4], pool)
    for c in B.CANDS:
        ref = {(r["design"], r["sources"][0], r["target"]): r for r in want[c] if r["row_order"] == "grid"}
        assert len(got["rows"][c]) == 6 == len(ref)
        for r in got["rows"][c]:
            w = ref[r["design"], r["source"], r["target"]]
            assert (r["included"], r["adapt"], r["false_adapt"], r["regret_images"]) == (w["included"], w["adapt"], w["false_adapt"], w["regret_images"]["kga"])
            assert r["inclusion_minus_T0"] == pytest.approx(w["inclusion_minus_T0_points"] or 0.0)


# ---------------------------------------------------------------- small cases
def test_type_ranks():
    x = np.arange(1., 15)
    assert G.rank_radius(x) == 14 and G.rank_radius(x[:9]) == 9 and G.rank_radius(x[:8]) == np.inf
    assert G.rank_radius(np.arange(1., 65)) == 59 and G.rank_radius(np.arange(1., 321)) == 289


def test_divisions():
    seen = set()
    for k in range(20):
        for t in B.TYPES:
            cal, fit = G.division(k, t)
            assert len(cal) == 9 and len(fit) == 5 and set(cal) | set(fit) | {t} == set(B.TYPES)
            seen.add(tuple(sorted(cal)))
    others = B.TYPES[1:]
    o = np.random.default_rng([20261228, 5, 1, 1]).permutation(14)
    assert G.division(0, B.TYPES[0])[0] == [others[i] for i in o[:9]] and len(seen) > 200


def brute_regret(p, k, w):
    best = None
    for m in [-np.inf, *[x / 400 for x in range(-120, 121)], np.inf]:
        v = sum((max(b, 0) if not a > m else w * max(-b, 0)) for a, b in zip(p, k))
        if best is None or v <= best[0]:
            best = (v, m)
    return best[1]


def test_tuned_margins():
    rng = np.random.default_rng(0)
    for _ in range(40):
        p = rng.normal(.02, .06, 60)
        k = np.rint(2000 * (p + rng.normal(0, .05, 60))).astype(int)
        for w in (1, 5, 20):
            assert G.tune_regret(p, k, w) == brute_regret(p, k, w)
        m = G.tune_few(p, k)
        assert not ((p > m) & (k <= 0)).any() and (m == 0 or ((p > (m - .0025 if np.isfinite(m) else .30)) & (k <= 0)).any())
    p = np.array([-.01, .01])
    assert G.tune_regret(p, np.array([5, 5]), 1) == pytest.approx(-.0125) and G.tune_regret(p, np.array([-5, -5]), 1) == np.inf
    assert G.tune_regret(np.array([-.5, .5]), np.array([5, 5]), 1) == -np.inf and G.tune_few(np.array([.5, np.nan]), np.array([0, -4])) == np.inf
    big = np.full(400, .5)                                       # one false ADAPT of 400 is 0.25% and allowed, two are not
    assert G.tune_few(big, np.array([0] + [9] * 399)) == 0 and G.tune_few(big, np.array([0, 0] + [9] * 398)) == np.inf


def test_harm_weight():
    assert G.harm_weight((10, 1), (4, 3)) == 3 and G.harm_weight((4, 1), (4, 3)) == "always" and G.harm_weight((9, 2), (4, 2)) == "never" and G.harm_weight((1, 5), (9, 1)) == "never" and G.harm_weight((1, 1), (1, 1)) == "equal"
    d = dict(type=np.repeat(B.TYPES, 2))
    q = lambda m, h: dict(missed=np.full(30, m), harm=np.full(30, h))  # noqa: E731
    assert G.harm_weight_row(d, q(10., 1.), q(4., 3.), 1) == dict(w_star=3.0, bootstrap95=[3.0, 3.0])


def test_reading_rule():
    assert [B.reading(a, b) for a, b in ((1, 0), (0, 1), (-1, 0), (0, 0), (1, -1), (-1, 1), (1, 1), (-1, -1))] == [B.BETTER, B.BETTER, B.WORSE, B.NONE, B.TRADE, B.TRADE, B.BETTER, B.WORSE]


def test_restores():
    m = lambda x, low: dict(included=x * 48, cells=4800, types_below_80=low)  # noqa: E731
    assert [G.restores(m(*x)) for x in ((87, []), (87, ["glass_blur"]), (86, []), (83, []))] == ["restores inclusion", "restores pooled inclusion, but not for glass blur", "mostly restores inclusion", "does not restore inclusion"]


def test_divisions_are_averaged_for_each_cell():
    k = np.array([10, -4] * 15)
    q = B.decide(k, np.array([[True, True] * 15, [False, True] * 15]))
    assert q["regret"].tolist() == [5, 4] * 15 and q["false"].tolist() == [0, 1] * 15 and q["adapt"].tolist() == [.5, 1] * 15


def test_cell_with_a_feature_that_is_not_finite(panels, pool):
    """[A5] It gets ABSTAIN, counts as not included, stays in the regrets, and is in no fit."""
    one = B.take(panels["tent"], panels["tent"]["seed"] == 0)
    one["Z"][5, 3], one["finite"][5] = np.nan, False
    raw = G.fit_designs({"tent": one}, pool, what=("D1", "D1-group", "D2", "D3", "D-family"))["tent"]
    for x in ("D1", "D1-group", "D2", "D3", "D-family"):
        p, r = raw[x]
        assert np.isnan(p[5]) and np.isfinite(np.delete(p, 5)).all()
        m = G.measure(one, p, r, 1)
        assert m["cells"] == 432 and m["cells_without_prediction"] == 1 and m["rules"]["always_freeze"]["regret_images"] == np.maximum(one["k"], 0).sum()
    assert not any(5 in f["cal"] or 5 in f["score"] for f in raw["folds"] + raw["group_folds"])
    rows = G.simpler_rules(one, raw, "D1", 1)["opponents"]
    assert all(v["cells"] == 432 for v in rows.values())
