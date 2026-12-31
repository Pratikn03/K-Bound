"""Tests of analyze_replication.py on constructed and invented data and on the saved records of M0.

    nice -n 15 python3.11 -m pytest -q -p no:cacheprovider tests/test_analyze_replication.py

No record of M101 or M102 is used: where such records are needed, they are invented in a temporary folder.
"""
import hashlib
import io
import json
import shutil
import subprocess
import sys
import zipfile
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_replication as A  # noqa: E402

T = A.ADAPTERS
CONDS = [(s, c) for s in A.SEEDS for c in A.CONDITIONS]
STOP = """# Amendments

## STOP
date: 2026-12-31
reason: time - the units are used up
blocks complete: {blocks}
signed: test
no outcome of M101 or M102 opened
"""


# ---------------------------------------------------------------- constructed panels
def grid(adapter, B, seeds=5, Z=None):
    """A panel with chosen benefits (multiples of 1/2000), made from records as the runner writes them."""
    conds = CONDS[:432 * seeds]
    Z = np.zeros((len(conds), 11)) if Z is None else Z
    return A.panel([dict(method=adapter, stream_seed=s, seed=s, condition=c, B=float(b), a0=0.5, a_adapted=0.5 + float(b), Z=z.tolist())
                    for (s, c), b, z in zip(conds, B, Z)], adapter, list(range(seeds)))


def decide(B, adapt, included=None, point=None):
    """Prediction and radius that give exactly the wanted ADAPT cells, inclusion and point rule. An adapted cell with B <= 0
    cannot be included, whatever is wanted."""
    included = np.ones(len(B), bool) if included is None else included
    point = adapt if point is None else point
    assert not (adapt & ~point).any()
    p, r = np.where(point, 1e-4, -1e-4), np.where(included, 10.0, 1e-3)                  # not adapted: wide, or narrow and off
    p = np.where(adapt, np.where(included & (B > 0), B + 1.0, 20.0), p)
    return p, np.where(adapt, 1.0, r)


def flat(k, n=2160):
    """k marked cells, spread evenly over the grid."""
    m = np.zeros(n, bool)
    m[np.linspace(0, n - 1, k).round().astype(int) if k else []] = True
    assert m.sum() == k
    return m


GATE = {k: dict(regret_pp=9.0, regret_images=9 * 2160 * 20, adapt=0, false_adapt=0) for k in A.GATES}


def q_of(adapter, B, adapt, included=None, point=None, u1=None, u3=None, gates=GATE, seeds=5):
    """u1, u3: (adapt, included) of the two designs."""
    d = grid(adapter, B, seeds)
    f = lambda x: A.measure(d, *decide(B, *x), adapter)  # noqa: E731
    base = (adapt, included, point)
    return dict(primary=f(base), gates=dict(own=gates, frozen=gates), unseen=dict(U1=f(u1 or base), U2=f(base), U3=f(u3 or base)))


TYPE = np.array([A.TYPES.index(c.split("|")[0]) for _, c in CONDS])
EVEN = np.arange(2160) % 2 == 0


def gaps_panel(adapter, freeze, adapt):
    """Even cells adapted, odd cells not. Gap to always freeze / adapt is exactly the given one (pp), type by type: the images
    needed (7,200 per pp and type) are spread over the 180 even or odd cells of the type."""
    k = np.zeros(2160, int)
    for cells, gap in ((EVEN, freeze), (~EVEN, -np.asarray(adapt, float))):
        for t, g in enumerate(np.broadcast_to(np.asarray(gap, float), 6)):
            i, total = np.flatnonzero(cells & (TYPE == t)), round(7200 * g)
            assert len(i) == 180 and abs(total - 7200 * g) < 1e-6
            k[i] = total // 180 + (np.arange(180) < total % 180)
    return q_of(adapter, k / 2000, EVEN)


SPREAD = np.array([5, -4, 5, -4, 5, -4.0])                     # mean 0.5 around which the interval includes zero


@pytest.mark.parametrize("h,adapter,freeze,adapt,verdict", [
    ("H1", "tent", 12, 0.6, A.REP), ("H1", "tent", 6.0, 0.6, A.PART), ("H1", "sar", 28, -0.1, A.PART), ("H1", "eata", 12 * SPREAD, 0.1, A.PART), ("H1", "tent", -1, 0.6, A.NOT),
    ("H2", "tent", 12, 0.60, A.REP), ("H2", "tent", 12, 0.30, A.PART), ("H2", "tent", 12, 0.31, A.REP), ("H2", "tent", 12, 1.24, A.REP), ("H2", "tent", 12, 1.30, A.PART), ("H2", "tent", 12, SPREAD, A.PART), ("H2", "tent", 12, -0.1, A.NOT), ("H2", "tent", 12, 0, A.NOT),
    ("H3", "eata", 12, 0.17, A.REP), ("H3", "eata", 12, 0.17 + SPREAD - 0.5, A.REP), ("H3", "eata", 12, 0.05, A.PART), ("H3", "eata", 12, 0.35, A.PART), ("H3", "eata", 12, -0.17, A.NOT),
    ("H4", "sar", 12, -0.13, A.REP), ("H4", "sar", 12, -0.13 + SPREAD - 0.5, A.PART), ("H4", "sar", 12, -0.05, A.PART), ("H4", "sar", 12, -0.30, A.PART), ("H4", "sar", 12, 0.1, A.NOT), ("H4", "sar", 12, 0, A.NOT),
    ("H10", "tent", 12, 0.22, A.REP), ("H10", "tent", 12, 0.5, A.PART), ("H10", "tent", 12, -0.22, A.NOT), ("H10", "tent", 12, 0, A.NOT), ("H10", "eata", 12, -0.53, A.REP), ("H10", "eata", 12, -0.2, A.PART), ("H10", "sar", 12, 1.31, A.NOT)])
def test_gap_verdicts(h, adapter, freeze, adapt, verdict):
    q = gaps_panel(adapter, freeze, adapt)
    got = q["unseen"]["U3"]["gap_pp"]["always_adapt"] if h == "H10" else q["primary"]["gap_pp"]["always_freeze" if h == "H1" else "always_adapt"]
    assert got == pytest.approx(np.mean(freeze if h == "H1" else adapt), abs=1e-9)
    assert {A.judge(adapter, q, 1, r)[h] for r in A.READINGS} == {verdict}


def count_panel(adapter, false_adapt=0, good_adapt=1000, point_false=0, harmful=700, kga_misses=0.0):
    """B > 0 in 2160 - harmful cells; KGA adapts good_adapt of them and false_adapt harmful cells; the point rule adapts all
    good cells and point_false harmful ones (or, if kga_misses < 0, nothing more than KGA)."""
    bad = flat(harmful)
    B = np.where(bad, -1 / 2000, 0.05)
    first = lambda m, k: m & (np.cumsum(m) <= k)  # noqa: E731
    adapt = first(~bad, good_adapt) | first(bad, false_adapt)
    point = adapt | first(bad, point_false) | (~bad if kga_misses >= 0 else False)
    p, r = decide(B, adapt, point=point)
    m = A.measure(grid(adapter, B), p, r, adapter)
    assert (m["false_adapt"], m["adapt"], m["cells_B_not_positive"]) == (false_adapt, good_adapt + false_adapt, harmful)
    return dict(primary=m, gates=dict(own=GATE, frozen=GATE), unseen=dict(U1=m, U2=m, U3=m))


@pytest.mark.parametrize("k,good,harmful,verdict", [(0, 1000, 700, A.REP), (5, 1000, 700, A.REP), (5, 700, 700, A.PART), (6, 1000, 700, A.PART), (21, 1000, 700, A.PART), (22, 1000, 700, A.NOT),
                                                    (0, 1000, 50, A.PART), (0, 1100, 50, A.REP), (0, 1100, 49, A.UNTESTABLE)])
def test_h5(k, good, harmful, verdict):
    assert A.judge("tent", count_panel("tent", k, good, harmful=harmful))["H5"] == verdict


@pytest.mark.parametrize("fa,pfa,misses,harmful,verdict", [(0, 88, 0, 700, A.REP), (0, 44, 0, 700, A.REP), (0, 43, 0, 700, A.PART), (0, 176, 0, 700, A.REP), (0, 177, 0, 700, A.PART), (9, 89, 0, 700, A.PART),
                                                           (0, 0, 0, 700, A.NOT), (0, 88, -1, 700, A.NOT), (0, 40, 0, 40, A.UNTESTABLE)])
def test_h6(fa, pfa, misses, harmful, verdict):
    q = count_panel("tent", fa, 1000, pfa, harmful, misses)
    assert q["primary"]["point_rule_false_adapt"] == max(pfa, fa)
    assert A.judge("tent", q)["H6"] == verdict


def included_panel(k, k1=None, k3=None, u3_adapt=EVEN):
    B = np.full(2160, 0.05)
    return q_of("tent", B, EVEN, flat(k), u1=(EVEN, flat(k if k1 is None else k1)), u3=(u3_adapt, flat(k if k3 is None else k3)))


@pytest.mark.parametrize("k,verdict", [(1879, A.PART), (1880, A.REP), (2008, A.REP), (2009, A.PART), (2073, A.PART), (2074, A.NOT), (1815, A.PART), (1814, A.NOT)])
def test_h7(k, verdict):                                        # 87% = 1879.2, 93% = 2008.8, 84% = 1814.4, 96% = 2073.6 cells
    q = included_panel(k)
    assert q["primary"]["included"] == k and A.judge("tent", q)["H7"] == verdict


@pytest.mark.parametrize("k,verdict", [(400, A.REP), (1512, A.REP), (1513, A.PART), (1727, A.PART), (1728, A.NOT), (2000, A.NOT)])
def test_h8(k, verdict):                                        # 70% = 1512 and 80% = 1728 cells exactly
    assert A.judge("tent", included_panel(1944, k))["H8"] == verdict


@pytest.mark.parametrize("k1,k3,false,adapt,verdict", [(1200, 1815, 0, 1.0, A.REP), (1200, 1814, 0, 1.0, A.PART), (1200, 1728, 0, 1.0, A.PART), (1200, 1727, 0, 1.0, A.NOT), (1512, 1728, 0, 1.0, A.PART), (1513, 1728, 0, 1.0, A.NOT),
                                                       (1200, 1900, 5, 1.0, A.REP), (1200, 1900, 6, 1.0, A.PART), (1800, 1900, 6, 1.0, A.NOT), (1200, 1900, 0, 0.5, A.REP), (1200, 1900, 0, 0.4, A.PART), (1800, 1900, 0, 0.4, A.NOT)])
def test_h9(k1, k3, false, adapt, verdict):
    q = included_panel(1944, k1, k3, flat(int(2160 * adapt)))
    q["unseen"]["U3"]["false_adapt"] = false
    assert A.judge("tent", q)["H9"] == verdict


@pytest.mark.parametrize("n,verdict", [(4, A.REP), (3, A.PART), (2, A.PART), (1, A.NOT), (0, A.NOT)])
def test_h11(n, verdict):
    q = gaps_panel("tent", 12, 0.6)
    R = q["primary"]["regret_images"]["kga"]
    g = {k: dict(regret_images=R + (1 if i < n else 0)) for i, k in enumerate(A.GATES)}       # a tie is not lower
    q["gates"] = dict(own=g, frozen=g)
    assert A.judge("tent", q)["H11"] == verdict


def test_over_checkpoints():                                    # 5.3
    f, R, P, N, U = A.over_checkpoints, A.REP, A.PART, A.NOT, A.UNTESTABLE
    assert (f(R, R), f(N, N), f(R, N), f(N, R), f(R, P), f(P, N), f(P, P)) == (R, N, A.CONTRA, A.CONTRA, P, P, P)
    assert (f(U, R), f(N, U), f(U, U)) == (R, N, U)


def many(**kw):
    """The same panel for three adapters."""
    return {a: gaps_panel(a, kw.get("freeze", 12), kw.get("adapt", {"tent": 0.6, "eata": 0.17, "sar": -0.13}[a])) for a in T}


def test_joint_verdicts_and_headline():
    full = {c: list(range(5)) for c in ("M0", "M101", "M102")}
    V = A.verdicts(dict(M0=many(), M101=many(), M102=many()), full, False)
    assert {h: {v["verdict"] for v in by.values()} for h, by in V.items() if h in ("H1", "H2", "H3", "H4")} == {h: {A.REP} for h in ("H1", "H2", "H3", "H4")}
    assert A.headline("H1", V["H1"]) == "replicated for all three adapters"
    V = A.verdicts(dict(M101=many(), M102=many(adapt=-0.6)), full, False)
    assert V["H2"]["tent"]["verdict"] == A.CONTRA and V["H3"]["eata"]["verdict"] == A.CONTRA and V["H4"]["sar"]["verdict"] == A.PART
    V = A.verdicts(dict(M101=many(), M102=many(freeze=5)), full, False)
    assert A.headline("H1", V["H1"]) == "Tent: partly replicated; EATA: partly replicated; SAR: partly replicated"
    # one checkpoint not testable: the verdict rests on the other and says so
    few, enough = count_panel("tent", 0, 1100, harmful=40), count_panel("tent", 0, 1100)
    V = A.verdicts(dict(M101={a: few for a in T}, M102={a: enough for a in T}), full, False)
    assert V["H5"]["tent"]["verdict"] == A.REP and V["H5"]["tent"]["rests_on"] == ["M102"] and "rests on M102 alone" in A.headline("H5", {"tent": V["H5"]["tent"]})


def test_stopped_run_is_provisional():                          # 2.11
    three = {c: [0, 1, 2] for c in ("M101", "M102")}
    V = A.verdicts(dict(M101=many(), M102=many()), three, True)
    assert V["H2"]["tent"]["verdict"] == A.PART and A.headline("H2", V["H2"]) == "Tent: provisional: partly replicated"
    V = A.verdicts(dict(M101=many(), M102=many(adapt=-0.6)), three, True)
    assert V["H2"]["tent"]["verdict"] == A.CONTRA                # the cap does not hide a contradiction
    assert A.verdicts(dict(M101=many(), M102=many()), {"M101": [3], "M102": [3]}, True) is None
    q = count_panel("tent", 4, 1000)
    assert A.judge("tent", q)["H5"] == A.REP and A.judge("tent", q, Fraction(3, 5))["H5"] == A.PART               # limit 3
    assert A.judge("tent", count_panel("tent", 13, 1000), Fraction(3, 5))["H5"] == A.NOT                          # limit 12.6
    few = count_panel("tent", 0, 1100, harmful=40)
    assert A.judge("tent", few, Fraction(3, 5), A.READINGS[0])["H5"] == A.UNTESTABLE
    assert A.judge("tent", few, Fraction(3, 5), dict(A.READINGS[0], exposure="scaled"))["H5"] == A.REP


def test_the_least_favourable_reading_counts():
    q = gaps_panel("tent", 12, 0.6)
    low, high = ({k: dict(regret_pp=float(v), regret_images=v * 2160 * 20) for k in A.GATES} for v in (0, 99))
    q["gates"] = dict(own=high, frozen=low)
    p = {a: dict(q) for a in T}
    V = A.verdicts(dict(M101=p, M102=p), {c: list(range(5)) for c in A.NEW}, False)["H11"]["tent"]
    assert V["verdict"] == A.NOT and V["readings_differ"] and A.REP in V["by_reading"].values()
    text = V["by_checkpoint"]["M101"]["observed"]                # both versions of the gates are shown if they differ
    assert "version own: Confidence 99.0000" in text and "version frozen: Confidence 0.0000" in text
    assert "version" not in A.observed("H11", "tent", gaps_panel("tent", 12, 0.6))


def test_transfer_wording():                                    # 5.5
    def rows(inc, order_shift=0, false=0):
        pairs = [("M0", "M101"), ("M102", "M101"), ("M0", "M102"), ("M101", "M102")]
        return [dict(design="T1", row_order=o, sources=[a], target=c, included=k - (order_shift if o == "hash" else 0), cells=2160, inclusion_pct=0.0, false_adapt=false,
                     gap_pp=dict(always_adapt=0.1, always_freeze=1.0)) for o in ("grid", "hash") for (a, c), k in zip(pairs, inc)]
    w = lambda *a, **k: A.transfer_wording(rows(*a), **k)["wording"]  # noqa: E731
    assert w([1880] * 4) == A.CARRIED[0] and w([1880] * 3 + [1879]) == A.CARRIED[1] and w([1880] * 3 + [1728]) == A.CARRIED[1] and w([1880] * 3 + [1727]) == A.CARRIED[2]
    assert w([1880] * 4, 1) == A.CARRIED[1]                      # the least favourable order counts
    assert "6 or more false ADAPT: M0 -> M101" in w([1880] * 4, 0, 6) and "false ADAPT" not in w([1880] * 4, 0, 5)
    assert w([1880] * 4, provisional=True, share=Fraction(4, 5)) == "provisional: " + A.CARRIED[1]


def test_a_cell_with_a_non_finite_feature():                    # 2.10
    B = np.full(2160, 0.05)
    p, r = decide(B, np.ones(2160, bool), np.ones(2160, bool))
    p[7] = r[7] = np.nan
    m = A.measure(grid("tent", B), p, r, "tent")
    assert (m["adapt"], m["abstain"], m["included"], m["cells"]) == (2159, 1, 2159, 2160) and m["regret_pp"]["kga"] == pytest.approx(100 * 0.05 / 2160)
    assert m["point_rule_adapt"] == 2159
    Z = np.zeros((2160, 11))
    Z[:, 4], Z[:, 7] = 1, 1                                      # confidence and entropy gates adapt everywhere
    Z[7, 0] = np.nan                                             # a feature no gate uses
    Z[8, 4] = np.nan                                             # a feature of the confidence gates
    g = A.simple_gates(grid("tent", B, Z=Z))
    assert [g["own"][k]["adapt"] for k in A.GATES] == [2159, 2160, 2160, 2159] and [g["frozen"][k]["adapt"] for k in ("confidence_gate", "entropy_gate")] == [2158, 2158]


# ---------------------------------------------------------------- the saved records of M0
@pytest.fixture(scope="module")
def saved():
    return A.load_saved()


@pytest.fixture(scope="module")
def canonical():
    return json.loads((A.KB / "results/reconciled_panels_v1/canonical_panel_results.json").read_text())


def test_folds_and_identifiers_equal_the_published_analysis(saved, canonical):
    """Same sample identifiers and order; same folds as the published cross-fit: one stored radius per score fold."""
    for a in T:
        d = A.panel(saved[::-1], a, A.SEEDS)                      # whatever the order of the file
        old, auth = A.R4.load("cifar10c", a, canonical)
        assert d["ids"].tolist() == old["ids"].tolist() and (d["B"] == old["B"]).all() and (d["Z"] == old["Z"]).all()
        folds = A.R4.kga_folds(old)                               # rebuilds the published folds, checks them against the stored radii
        assert len(folds) == 25
        p, r, sha = A.job_primary({k: A.take(d, d["seed"] == 0)[k] for k in ("Z", "B", "ids")}, 0)
        want = [A.sha256(json.dumps(sorted(d["ids"][te].tolist()), sort_keys=True, separators=(",", ":")).encode()) for te, _ in folds[:5]]
        assert sha == want
        assert all(len(set(r[te[:432]])) == 1 for te, _ in folds[:5])


def test_intervals_equal_the_published_ones(canonical):
    """The published actions, put through measure(), give the published gaps, intervals and p values."""
    pub = json.loads((A.KB / "results/reconciled_panels_v1/current_policy_cluster_inference.json").read_text())
    q = {}
    for a in T:
        d, auth = A.R4.load("cifar10c", a, canonical)
        m = q[a] = A.measure(d, d["p"], d["r"], a)
        assert m["regret_pp"]["kga"] == pytest.approx(100 * auth["regret"]["kga"], abs=1e-6)          # whole images here, stored 32-bit values there
        for k in ("always_adapt", "always_freeze"):
            x, y = m["intervals"][k], pub["candidates"][a]["comparisons"][k]
            assert x["bootstrap_seed"] == y["random_seed"] and x["bootstrap95_pp"] == pytest.approx([100 * v for v in y["ci"]], abs=1e-6)
            assert x["sign_flip_p_one_sided"] == y["p_value_one_sided_exact_sign_flip"] and x["resolved"] == (y["ci"][0] > 0 or y["ci"][1] < 0)
    holm = A.CI.holm_adjust({f"{a}::{k}": q[a]["intervals"][k]["sign_flip_p_one_sided"] for a in T for k in ("always_adapt", "always_freeze")})
    assert holm == pytest.approx(pub["retrospective_holm_over_six_prospectively_named_contrasts"]["adjusted_p_values"])


def test_simple_gates_equal_the_published_comparison(saved):
    pub = json.loads((A.KB / "revision_r4_rule_comparison/rule_comparison.json").read_text())["panels"]
    for a in T:
        g = A.simple_gates(A.panel(saved, a, A.SEEDS))
        for k, name in zip(A.GATES, A.R4.EXTERNAL):
            y = pub[f"cifar10c/{a}"]["rules"][name]
            for v in ("own", "frozen"):
                assert (g[v][k]["adapt"], g[v][k]["false_adapt"]) == (y["A"], y["false_adapt"]) and g[v][k]["regret_pp"] == pytest.approx(100 * y["regret"], abs=1e-6)


def test_unseen_type_designs_equal_the_scripts_of_the_paper(saved):
    d = A.panel(saved, "tent", A.SEEDS)
    p, r = A.job_u1(d, "tent")
    m, e1 = A.measure(d, p, r, "tent"), A.E1.run(("tent", "shared", "family", "B", 0))
    assert m["inclusion_pct"] == pytest.approx(100 * e1["inclusion"]) and (m["adapt"], m["freeze"], m["abstain"]) == (e1["adapt"], e1["freeze"], e1["abstain"])
    assert m["regret_pp"]["kga"] == pytest.approx(100 * e1["regret"]) and m["inclusion_by_type_pct"] == pytest.approx({k: 100 * v for k, v in e1["inclusion_by_family"].items()})
    n_div, A.s7.N_DIV = A.s7.N_DIV, 0
    try:
        _, te, out = A.s7.held_out(("P1", "tent", 2, "fog"))
    finally:
        A.s7.N_DIV = n_div
    te2, d2, d3 = A.job_u23(d, "tent", 2, "fog")
    assert (te == te2).all() and (out["D2"][0] == d2[0]).all() and out["D2"][1] == d2[1] and (out["D3"][0] == d3[0]).all() and out["D3"][1] == d3[1]


def test_fold_assignments_equal_s5(saved):
    s5 = json.loads((A.KB / "revision_r5_paper_support/results/s5_fold_assignment_sensitivity.json").read_text())["panels"]["cifar10c/sar"]["per_assignment"]
    d = A.panel(saved, "sar", A.SEEDS)
    parts = [A.job_primary({k: A.take(d, d["seed"] == s)[k] for k in ("Z", "B", "ids")}, 1) for s in A.SEEDS]
    m = A.measure(d, np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts]), "sar")
    assert s5["salt"][0] == 1 and m["regret_pp"]["kga"] == pytest.approx(100 * s5["regret"][0], abs=1e-6) and m["false_adapt"] == s5["false_adapt"][0]


# ---------------------------------------------------------------- transfer [4.5]
def test_development_rows(saved):
    ids = ["M0|tent|seed=1|condition=fog|s1|x|r0"]
    A.assert_disjoint(ids, "M101", 0)
    A.assert_disjoint(ids, "M0", 0, target_allowed=True)
    for bad in (("M0", 0, False), ("M101", 1, False), ("M0", 1, True)):
        with pytest.raises(AssertionError):
            A.assert_disjoint(ids, *bad)
    every = set(range(5))
    assert [A.development_seed(s, [0, 1, 2, 3, 4], [every]) for s in range(5)] == [1, 2, 3, 4, 0]
    assert [A.development_seed(s, [0, 2, 3], [every]) for s in (0, 2, 3)] == [2, 3, 0]
    assert A.development_seed(0, [0, 2, 3], [every, {0, 3}]) == 3 and A.development_seed(0, [0], [every]) is None
    plan = A.transfer_plan(["M0", "M101", "M102"])
    assert {t: sum(x[0] == t for x in plan) for t in ("T0", "T1", "T2", "T3", "T4")} == dict(T0=3, T1=6, T2=6, T3=3, T4=3)
    assert all(c not in src for t, src, c in plan if t != "T0") and all(src == (c,) for t, src, c in plan if t == "T0")


def test_transfer_sizes_and_reference(saved, monkeypatch):
    """65 of 216 and 54 of 180 groups calibrate; T4 pools both cross-checkpoint residual sets; the target never enters."""
    monkeypatch.setattr(A, "ADAPTERS", ["sar"])
    seen = []

    class Record:
        def map(self, jobs):
            seen.extend(jobs)
            return [(np.zeros(len(j[4])), 1.0) for j in jobs]
    data = {c: dict(sar=A.panel(saved, "sar", A.SEEDS)) for c in A.CKPT}
    out = A.transfer(data, A.SEEDS, Record())["sar"]
    sizes = {r["design"]: r["calibration_groups"] for r in out}
    assert sizes == dict(T0=[65], T1=[65], T2=[54], T3=[65], T4=[])
    n = {(len(j[1][1]), len(j[2][1]) if j[2] else tuple(len(c[1]) for _, c in j[3])) for j in seen}
    assert n == {(302, 130), (252, 108), (604, 260), (864, (432, 432))}
    assert len({r["fit_rows_sha256"] for r in out if r["design"] == "T1"}) == 3        # one set per source, whatever the target
    assert {d: {r["row_order"] for r in out if r["design"] == d} for d in sizes} == dict({d: {"grid", "hash"} for d in ("T0", "T1", "T2", "T3")}, T4={"grid"})
    assert "T2 0.00, T3 0.00. " in A.order_line(out) and "T4 exists in the order 'grid' only" in A.order_line(out)
    t = A.transfer_ranges(out)                                    # 4.6: every design has ranges, T1 and T2 over the pairs
    assert set(t) == {f"{d}, {o}" for d in ("T0", "T1", "T2", "T3") for o in ("grid", "hash")} | {"T4, grid"}
    x = [dict(r, inclusion_pct=float(i)) for i, r in enumerate(r for r in out if (r["design"], r["row_order"]) == ("T2", "grid"))]
    v = A.transfer_ranges(x)["T2, grid"]["inclusion_pct"]
    new = [r["inclusion_pct"] for r in x if r["target"] != "M0"]
    assert len(x) == 6 and len(new) == 4 and v["range_all"] == [0, 5] and v["range_M101_M102"] == [min(new), max(new)] and "M102 -> M101" in v


# ---------------------------------------------------------------- refusals and whole runs
def refuses(f, *words):
    with pytest.raises(SystemExit) as e, redirect_stdout(io.StringIO()):
        f()
    assert all(w in str(e.value) for w in words), str(e.value)


@pytest.fixture(scope="module")
def invented(tmp_path_factory):
    folder = tmp_path_factory.mktemp("invented") / "records"
    A.make_invented(folder)
    return folder


def strip(src, dst, drop=()):
    """Copy of the invented folder without any of its marks: only so that the refusals of the real mode can be tested."""
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src).as_posix()
        if p.is_file() and rel != A.MARKER and not any(rel.startswith(d) for d in drop):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            (dst / rel).write_text(p.read_text().replace('"invented": true, ', "").replace("INVENTED GPU", "TEST GPU").replace('"sessions": []', '"sessions": [{"machine_id": "m"}]'))
    return dst


def make_zip(folder, target):
    files = [p for p in sorted(folder.rglob("*")) if p.is_file()]
    done = {p.parent.name + p.parent.parent.name for p in files if p.name == "cells.jsonl"}
    jobs = [dict(job=A.K.job_name(A.CKPT[c], s), status="COMPLETE" if f"seed{s}{A.CKPT[c]}" in done else "INCOMPLETE") for c in A.CKPT for s in A.SEEDS]
    with zipfile.ZipFile(target, "w") as z:
        for p in files:
            z.write(p, p.relative_to(folder).as_posix())
        z.writestr("MANIFEST.json", json.dumps(dict(jobs=jobs, files=[dict(file=p.relative_to(folder).as_posix(), sha256=A.sha256_file(p)) for p in files])))
    return target


@pytest.fixture()
def study(tmp_path, monkeypatch):
    """Own freeze file, gate report, amendments and results folder, so that nothing of the study is touched. The folder is
    removed after the test, because it may hold invented records without their mark."""
    freeze = json.loads(A.FREEZE.read_text())
    freeze.pop("analysis", None)
    for name, p in dict(FREEZE="FREEZE.json", G4_REPORT="G4.json", AMENDMENTS="AMENDMENTS.md", RESULTS="results").items():
        monkeypatch.setattr(A, name, tmp_path / p)
    A.FREEZE.write_text(json.dumps(freeze))
    A.G4_REPORT.write_text(json.dumps(dict(passed=True, code_sha256=A.repository_files(), saved_records_sha256=A.saved_files())))

    def frozen(**change):
        A.FREEZE.write_text(json.dumps(dict(freeze, analysis=dict(sha256=dict(A.repository_files(), **change), saved_records_sha256=A.saved_files()))))
    yield frozen
    shutil.rmtree(tmp_path)


def test_real_mode_refuses_without_the_freeze_entry(invented, study, monkeypatch):
    opened = []
    monkeypatch.setattr(A.Source, "__init__", lambda self, path: opened.append(path))
    run = lambda: A.main(["--results", str(invented)])  # noqa: E731
    refuses(run, 'no key "analysis"')
    study(**{"kga/crossfit.py": "0" * 64})
    refuses(run, "current hash of kga/crossfit.py")
    study(**{"experiments/kbound/replication_cifar10c_sources/analysis/analyze_replication.py": "0" * 64})
    refuses(run, "current hash of", "analyze_replication.py")
    study()
    A.G4_REPORT.write_text(json.dumps(dict(passed=False, code_sha256=A.repository_files())))
    refuses(run, "gate G4")
    A.G4_REPORT.unlink()
    refuses(run, "gate G4")
    assert not opened                                             # every refusal came before the results were opened


def test_the_real_freeze_file_does_not_let_the_analysis_run_unfrozen(invented):
    if isinstance(json.loads(A.FREEZE.read_text()).get("analysis"), dict):
        pytest.skip("the analysis is frozen already")
    refuses(lambda: A.main(["--results", str(invented)]), "refused")


def test_invented_and_real_data_are_kept_apart(invented, study, tmp_path):
    study()
    refuses(lambda: A.main(["--results", str(invented)]), "invented")
    copy = tmp_path / "copy"
    shutil.copytree(invented, copy)
    (copy / A.MARKER).unlink()                                    # without the marker file the mark in the records still counts
    refuses(lambda: A.main(["--results", str(copy)]), "marked as invented data")
    refuses(lambda: A.main(["--m0-compare", "--results", str(copy), "--out", str(tmp_path / "o")]), "marked as invented data")
    real = strip(invented, tmp_path / "real")
    refuses(lambda: A.main(["--dry-run", "--results", str(real), "--out", str(tmp_path / "o")]), "invented records only")
    (real / A.MARKER).write_text("")
    refuses(lambda: A.main(["--dry-run", "--results", str(real), "--out", str(tmp_path / "o")]), "not marked as invented")
    refuses(lambda: A.main(["--dry-run", "--results", str(invented), "--out", str(A.RESULTS / "x")]), "may not write into results/")
    refuses(lambda: A.main(["--results", str(real), "--out", str(tmp_path / "o")]), "--out is for")
    refuses(lambda: A.main(["--results", str(real), "--assignments", "3"]), "fixed at 100")


def test_real_mode_refuses_incomplete_records(invented, study, tmp_path):
    study()
    real = strip(invented, tmp_path / "real", drop=["records/seed102/seed4/"])
    run = lambda: A.main(["--results", str(real)])  # noqa: E731
    refuses(run, "seed102_seed4", "no stop entry")
    blocks = sorted(A.K.job_name(A.CKPT[c], s) for c in A.CKPT for s in A.SEEDS)
    A.AMENDMENTS.write_text(STOP.format(blocks=", ".join(blocks)))
    refuses(run, "names other complete blocks")
    for old, new, word in (("signed: test", "signed:", "signature"), ("time - the", "tired of it, the", "must begin with"), ("no outcome of M101 or M102 opened", "", "does not state")):
        A.AMENDMENTS.write_text(STOP.format(blocks="none").replace(old, new))
        refuses(run, word)
    refuses(lambda: A.main(["--results", str(make_zip(real, tmp_path / "r.zip"))]), "does not state")
    A.AMENDMENTS.unlink()
    lines = (real / "records/seed101/seed0/cells.jsonl").read_text().split("\n")
    shutil.copytree(strip(invented, tmp_path / "again") / "records/seed102/seed4", real / "records/seed102/seed4")
    for change, word in ((lines[1:], "1 of 1296 cells missing"), (lines[:1] + lines, "present twice"), ([lines[0].replace('"draw_sha": "', '"draw_sha": "x')] + lines[1:], "wrong stream")):
        (real / "records/seed101/seed0/cells.jsonl").write_text("\n".join(change))
        refuses(run, "seed101_seed0", word)


def test_a_second_real_analysis_is_refused(invented, study, tmp_path):
    study()
    A.RESULTS.mkdir()
    (A.RESULTS / "analysis.json").write_text("{}")
    refuses(lambda: A.main(["--results", str(invented)]), "analysed once")
    assert (A.RESULTS / "analysis.json").read_text() == "{}"


def test_damaged_zip_is_refused(invented, tmp_path):
    z = make_zip(invented, tmp_path / "a.zip")
    s = A.Source(z)
    s.sums["records/original/seed0/cells.jsonl"] = "0" * 64
    refuses(lambda: s.read("records/original/seed0/cells.jsonl"), "damaged")


def test_m0_compare_opens_no_new_checkpoint(invented, study, tmp_path, monkeypatch):
    real = strip(invented, tmp_path / "real", drop=[f"records/original/seed{s}/" for s in (1, 2, 3, 4)])
    for p in real.rglob("records/seed10*/seed*/cells.jsonl"):
        p.write_text("this file must not be opened")
    (real / "self_test/whole/records/seed101").mkdir(parents=True)
    (real / "self_test/whole/records/seed101/cells.jsonl").write_text("nor this one")
    src = A.Source(real)
    for n in src.names:
        if "seed101" in n or "seed102" in n:
            with pytest.raises(PermissionError):
                src.read(n)
    with redirect_stdout(io.StringIO()):
        A.main(["--m0-compare", "--results", str(real), "--out", str(tmp_path / "out"), "--workers", "0"])     # works without a freeze entry
    R = json.loads((tmp_path / "out/m0_compare.json").read_text())
    c = R["M0c_against_M0s"]
    assert R["stream_seeds_complete"] == [0] and set(R["panels"]) == {"M0", "M0s"} and c["changes"]["changes"] == [] and "verdicts" not in R
    assert not c["changes"]["verdicts_compared"] and "Verdicts were not compared" in (tmp_path / "out/M0_COMPARE.md").read_text()
    assert c["cells"]["verdict"] == "CLOSE" and c["cells"]["reference_cells"] == 432 and c["cells"]["defect_cells"]["cells"] == 864


def test_close_rule_environments_and_changes(saved):
    some = [dict(r, stream_seed=r["seed"], device_name="A" if r["seed"] < 3 else "B") for r in saved]
    k = 0
    for r in some:
        if r["seed"] == 4:                                        # 1296 of 5616 reference cells: more than 10%, all in environment B
            r["B"], r["a_adapted"] = r["B"] + 0.021, r["a_adapted"] + 0.021
            k += 1
    c = A.compare_cells(some, saved)
    assert k == 1296 and c["verdict"] == "NOT_CLOSE" and c["off_by_more_than_2_pp"] == 1296
    env = {e.split(",")[0]: v for e, v in c["by_environment"].items()}
    assert env["device_name A"]["verdict"] == "CLOSE" and env["device_name B"]["report_with_the_main_results"]
    assert c["by_adapter_and_seed"]["tent"]["0"]["made_under_the_defect"] and not c["by_adapter_and_seed"]["sar"]["0"]["made_under_the_defect"]
    e = A.environment_report(dict(M0=some, M101=[dict(r, device_name="A") for r in some]))
    assert e["cells_not_in_the_same_environment"] == 2592 and e["conditions_by_stream_seed_not_in_the_same_environment"] == 864 and e["condition_names_not_in_the_same_environment"] == 432
    new, old = ({a: dict(gaps_panel(a, 12, v), raw=dict(p=np.full(2160, w), r=np.zeros(2160))) for a in T} for v, w in ((0.6, 1.0), (-0.6, -1.0)))
    ch = A.rerun_changes(new, old, {a: grid(a, np.zeros(2160)) for a in T}, 1)
    assert any("Tent, primary: the gap to always adapt changes sign" in x for x in ch["changes"]) and any("H2: verdict" in x for x in ch["changes"]) and len(ch["cells_with_another_action"]["tent"]) == 2160


def test_a_stopped_real_run_from_the_zip(study, tmp_path, monkeypatch):
    """The whole real mode on unmarked copies of invented records: stream seeds 0, 1 and 3 are complete for M101 and M102,
    M0 lacks seed 1, two cells have a non-finite feature; one fold assignment. Then a second run is refused."""
    drop = [("M102", 2), ("M102", 4), ("M0", 1)]
    A.make_invented(tmp_path / "inv", not_finite={("M101", "tent", 0, A.CONDITIONS[5]), ("M0", "sar", 3, A.CONDITIONS[80])}, drop=drop)
    real = make_zip(strip(tmp_path / "inv", tmp_path / "real"), tmp_path / "r.zip")
    blocks = sorted(A.K.job_name(A.CKPT[c], s) for c in A.CKPT for s in A.SEEDS if (c, s) not in drop)
    A.AMENDMENTS.write_text(STOP.format(blocks=", ".join(blocks)))
    study()
    monkeypatch.setattr(A, "N_ASSIGN", 1)
    with redirect_stdout(io.StringIO()):
        A.main(["--results", str(real), "--assignments", "1"])
    R, md = json.loads((A.RESULTS / "analysis.json").read_text()), (A.RESULTS / "VERDICTS.md").read_text()
    assert R["stream_seeds"] == [0, 1, 3] and R["stream_seeds_M0c"] == [0, 3] and R["provisional"] and not R["invented"] and "NOT EVIDENCE" not in md
    assert "**The run was stopped** on 2026-12-31" in md and "provisional: " in md and "M0c is not complete" in md
    assert all(v["verdict"] != A.REP and v["provisional"] for by in R["verdicts"].values() for v in by.values())
    lines = [x for x in md.split("\n") if x.startswith("| H")]     # every printed verdict carries the label
    cells = [c.strip() for x in lines for c in x.split("|") if any(v in c for v in (A.PART, A.NOT, A.UNTESTABLE, A.CONTRA)) and "main result" not in c and "lower regret" not in c]
    assert len(cells) > 80 and all(c.count("provisional: ") == sum(c.count(v) for v in (A.PART, A.NOT, A.UNTESTABLE, A.CONTRA)) for c in cells)
    tex = (A.RESULTS / "tables/tab_verdicts.tex").read_text().split("\\midrule")[1]
    assert tex.count("provisional: ") == 4 * sum(x.startswith("H") for x in tex.strip().split("\n"))
    q = R["panels"]
    assert q["M101"]["tent"]["cells_not_finite"] == 1 and len(R["bad_cells"]["not_finite"]) == 2
    assert (q["M101"]["tent"]["primary"]["cells"], q["M0"]["tent"]["primary"]["cells"], q["M0s"]["tent"]["primary"]["cells"]) == (1296, 864, 864)
    assert q["M0"]["tent"]["primary"] == q["M0s"]["tent"]["primary"]
    assert "not_computed" not in json.dumps(R["transfer"]) and {r["cells"] for r in R["transfer"]["tent"] if r["target"] != "M0"} == {1296}
    assert len(list((A.RESULTS / "tables").glob("*.tex"))) == 11 and all(p.stat().st_size for p in (A.RESULTS / "tables").iterdir())
    refuses(lambda: A.main(["--results", str(real), "--assignments", "1"]), "analysed once")


# ---------------------------------------------------------------- added after the independent review (REVIEW.md)
def stored(adapter, k, base):
    """A panel with k images of benefit, with accuracies stored as the runner stores them (32-bit)."""
    f = lambda x: np.float32(x / 2000).astype(float)  # noqa: E731
    return A.panel([dict(method=adapter, stream_seed=s, seed=s, condition=c, B=y - x, a0=x, a_adapted=y, Z=[0.0] * 11)
                    for (s, c), x, y in zip(CONDS, f(base).tolist(), f(base + k).tolist())], adapter, A.SEEDS)


def rules_on(adapter, k, base, kga, gate):
    """All verdicts for a KGA that adapts exactly where kga is true, and one simple gate next to three that never adapt."""
    d = stored(adapter, k, base)
    m = A.measure(d, np.where(kga, 1.0, -1e-9), np.where(kga, 0.5, 1.0), adapter)
    total = [int(A.regret(A.benefit_images(d), g).sum()) for g in (gate, *[np.zeros(2160, bool)] * 3)]
    g = {n: dict(regret_images=x, regret_pp=A.points(x, 2160)) for n, x in zip(A.GATES, total)}
    q = dict(primary=m, unseen=dict(U1=m, U2=m, U3=m), gates=dict(own=g, frozen=g))
    return m, {h: A.worst([A.judge(adapter, q, 1, r)[h] for r in A.READINGS]) for h in A.judge(adapter, q)}


def test_exact_ties_in_whole_images():                          # review, F1
    rng = np.random.default_rng(1)
    noisy = 0
    for _ in range(25):
        base, k = rng.integers(600, 1200, 2160), rng.integers(20, 400, 2160)
        a, b = np.split(rng.choice(2160, 120, replace=False), 2)
        k[b] = k[a][rng.permutation(60)]
        kga, gate = np.ones(2160, bool), np.ones(2160, bool)
        kga[a] = gate[b] = False
        noisy += stored("tent", k, base)["B"][a].sum() != stored("tent", k, base)["B"][b].sum()
        assert rules_on("tent", k, base, kga, gate)[1]["H11"] == A.PART            # one gate equal to KGA, three worse
        z, both = k.copy(), kga & gate
        z[b] = -k[a][rng.permutation(60)]
        m, v = rules_on("eata", z, base, both, gate)                                # gap to always adapt exactly zero
        assert m["gap_images"]["always_adapt"] == 0 and m["gap_pp"]["always_adapt"] == 0 and v["H3"] == A.NOT and v["H10"] == A.NOT
        low, some = k.copy(), np.concatenate([rng.choice(np.flatnonzero(TYPE == t), 72, replace=False) for t in range(6)])
        low[some] = -31
        m, v = rules_on("tent", low, base, low > 0, gate)                           # 72 x 6 x 31 images = 0.31 pp exactly
        assert m["gap_images"]["always_adapt"] == 13392 and m["intervals"]["always_adapt"]["resolved"] and v["H2"] == A.REP
    assert noisy > 5                                              # the stored numbers do break such ties


def test_sign_flip_with_a_type_whose_gap_is_zero():             # review, F1: exact p 0.5; the stored numbers gave 0.46875
    want = np.array([0, 1337, 6617, 0, -5282, -2087])
    types, rng = sorted(A.TYPES), np.random.default_rng(2)
    for _ in range(10):
        k, base = np.zeros(2160, int), rng.integers(600, 1200, 2160)
        for t, total in zip(types, want):
            i = np.flatnonzero(TYPE == A.TYPES.index(t))
            x = rng.integers(-40, 40, 360)
            x[-1] += -total - x.sum()                             # the gap to always adapt is minus the benefit where nothing is adapted
            k[i] = x
        m = A.measure(stored("sar", k, base), np.full(2160, -1e-9), np.ones(2160), "sar")["intervals"]["always_adapt"]
        assert m["sign_flip_p_one_sided"] == 0.5 and [m["by_type_pp"][t] for t in types] == pytest.approx(want / 7200) and m["by_type_pp"][types[0]] == 0


def test_accuracies_are_whole_images(saved):
    assert (A.images([r["a0"] for r in saved]) >= 0).all() and A.images(float(np.float32(1337 / 2000))) == 1337
    with pytest.raises(ValueError):
        A.images([0.50001])
    f = lambda x: float(np.float32(x / 2000))  # noqa: E731
    r = dict(saved[500], stream_seed=saved[500]["seed"])
    x, *more = (dict(r, a0=f(a), a_adapted=f(a + 101), B=f(a + 101) - f(a)) for a in range(1001, 1101))
    assert any(x["B"] != y["B"] for y in more)                    # the same benefit in images, stored as different numbers
    assert {A.compare_cells([x], [y])["by_adapter_and_seed"][r["method"]][str(r["seed"])]["share_identical_B"] for y in more} == {1}
    many = [A.compare_cells([dict(r, a0=f(a), a_adapted=f(a + 141))], [dict(r, a0=f(a + 7), a_adapted=f(a + 108))]) for a in range(400, 500)]   # 40 images = 2 pp
    assert {c["off_by_more_than_2_pp"] for c in many} == {0}


def test_failed_gates_are_shown(tmp_path):                      # review, F2
    (tmp_path / "reports").mkdir()
    text = lambda: "\n".join(A.gate_lines(A.gate_reports(A.Source(tmp_path), {})))  # noqa: E731
    assert text().count("no report found") == 2
    for test, short, words in ((dict(passed=False, problem="records are missing."), dict(verdict="NOT_CLOSE"), ("self-test: **FAILED** (records are missing.)", "**NOT_CLOSE**")),
                               (dict(passed=True), dict(verdict="CLOSE"), ("self-test: passed", "(2.4): CLOSE"))):
        (tmp_path / "reports/self_test.json").write_text(json.dumps(test))
        (tmp_path / "reports/check_short_test.json").write_text(json.dumps(short))
        assert all(w in text() for w in words) and "last machine only" in text()
    assert A.gate_reports(A.Source(tmp_path), {})["G2_24_cell_test"] == dict(verdict="CLOSE")


def test_the_saved_records_are_frozen(study, tmp_path, monkeypatch):               # review, F3
    study()
    assert len(A.saved_files()) == 15
    A.check_freeze()
    f = next(iter(A.saved_files()))
    e = json.loads(A.FREEZE.read_text())
    e["analysis"]["saved_records_sha256"][f] = "0" * 64
    A.FREEZE.write_text(json.dumps(e))
    refuses(A.check_freeze, "saved records of M0")
    study()
    g = json.loads(A.G4_REPORT.read_text())
    g["saved_records_sha256"][f] = "0" * 64
    A.G4_REPORT.write_text(json.dumps(g))
    refuses(A.check_freeze, "gate G4 on these saved records")


def test_transfer_wording_with_missing_pairs():                 # review, F5
    row = lambda o, a, c, k: dict(design="T1", row_order=o, sources=[a], target=c, included=k, cells=2160, inclusion_pct=k / 21.6, false_adapt=0, gap_pp=dict(always_adapt=0.1, always_freeze=1.0))  # noqa: E731
    w = lambda k: A.transfer_wording([row(o, a, c, k) for o in ("grid", "hash") for a, c in (("M101", "M102"), ("M102", "M101"))], Fraction(2, 5), True)  # noqa: E731
    assert w(1900)["wording"] == "not stated: not all four pairs could be computed" and [p["pair"] for p in w(1900)["versions"]["grid"]["pairs"]] == ["M101 -> M102", "M102 -> M101"]
    assert w(1727)["wording"] == "provisional: did not carry over (only 2 of the four pairs could be computed)"
    assert A.transfer_wording([])["wording"].startswith("not stated")


def test_changes_of_the_rerun():                                # review, F5 and F7
    ids = {a: grid(a, np.zeros(2160)) for a in T}
    raw = dict(raw=dict(p=np.ones(2160), r=np.zeros(2160)))
    new, old = ({a: dict(gaps_panel(a, 12, v), **raw) for a in T} for v in (0.6, 0.1 + SPREAD))
    changes = lambda *a: A.rerun_changes(new, old, ids, *a)  # noqa: E731
    text = " ".join(changes(1)["changes"])
    assert all(f"Tent, {u}: the gap to always adapt is resolved in the rerun" in text for u in ("primary", "U1", "U2", "U3")) and "H2: verdict 'replicated'" in text
    one = changes(Fraction(1, 5), True)
    assert not one["verdicts_compared"] and "verdict '" not in " ".join(one["changes"])
    two = changes(Fraction(2, 5), True)
    assert two["verdicts_compared"] and "H2: verdict 'provisional: partly replicated' in the rerun" in " ".join(two["changes"]) and "'replicated'" not in " ".join(two["changes"])


def test_h10_shows_its_interval():                              # review, F6
    text = A.observed("H10", "tent", gaps_panel("tent", 12, 0.22))
    assert text.startswith("gap +0.2200 pp, bootstrap [+0.2200, +0.2200] resolved")


def test_form_of_a_block(invented):                             # review, F10 and F11
    src, draws = A.Source(invented), A.draw_hashes()
    src.unlock()
    rec, man = A.read_block(src, "M101", 0, True), dict(src.json(A.block_path("M101", 0, "manifest.json")), sessions=[dict(machine_id="m")])
    check = lambda change, m=man: A.check_block([dict(rec[0], **change), *rec[1:]], m, "M101", 0, draws)  # noqa: E731
    assert check({}) == []
    a0, aa = rec[0]["a0"], rec[0]["a_adapted"]
    for change, word in ((dict(device="cpu"), "NVIDIA"), (dict(benchmark="cifar100c"), "benchmark"), (dict(seed=3), "stream seed"), (dict(a0=1.5, a_adapted=1.5 + aa - a0), "whole number"),
                         (dict(a0=a0 + 1e-4, a_adapted=aa + 1e-4), "whole number"), (dict(a0=None), "not finite")):
        change = dict(change, B=change["a_adapted"] - change["a0"]) if "a_adapted" in change else change
        bad = check(change)
        assert bad and any(word in b for b in bad), (change, bad)
    for k, v in dict(eval_pool=100, eval_chunk=256, stream_batches_require_gradient=False, float32_shortcuts_tf32=True, methods=["tent"]).items():
        assert check({}, dict(man, fixed=dict(man["fixed"], **{k: v}))) == [f"manifest.json: {k} is not the frozen one"]
    assert check({}, dict(man, sessions=[])) == ["manifest.json: no session"]
    b = A.bad_cells(dict(M101=[dict(rec[0], a0=rec[1]["a0"] + 0.01), *rec[1:3]], M0=[dict(r, a0=0.5) for r in rec[:3]]))
    assert (b["conditions"], b["conditions_where_a0_differs_between_adapters"]) == (2, 1)


def test_invented_records_without_their_marks_are_refused(invented, study, tmp_path):                # review, F11
    study()
    for p in invented.rglob("*"):
        if p.is_file() and p.name != A.MARKER:
            q = tmp_path / "real" / p.relative_to(invented)
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(p.read_text().replace('"invented": true, ', ""))
    refuses(lambda: A.main(["--results", str(tmp_path / "real")]), "invented GPU")


def test_python_o_is_refused():                                 # review, F12
    r = subprocess.run([sys.executable, "-O", str(A.HERE / "analyze_replication.py"), "--print-freeze"], capture_output=True, text=True)
    assert r.returncode == 1 and "python -O" in r.stderr and not r.stdout


def test_feature_differences_do_not_depend_on_the_order(saved):                    # review, F13
    x = [dict(r, stream_seed=r["seed"]) for r in saved if r["method"] == "tent" and r["seed"] == 1][:2]
    x[0], x[1] = dict(x[0], Z=[float("nan")] * 11), dict(x[1], Z=[z + 1 for z in x[1]["Z"]])
    a, b = (A.compare_cells(y, saved)["reference"] for y in (x, x[::-1]))
    assert a == b and a["largest_difference_update_norm"] == pytest.approx(1) and a["cells_with_a_feature_not_finite"] == 1


def test_a_local_path_is_refused_before_the_analysis(invented, study, tmp_path, monkeypatch):       # review, F14
    study()
    monkeypatch.setattr(A, "analyse", lambda *a, **k: pytest.fail("the analysis was started"))
    real = strip(invented, tmp_path / "real")
    for place in ("Users", "home", "private", "Volumes", "content"):
        A.AMENDMENTS.write_text(f"# Amendments\n\n## Moved to /{place}/x\n")
        refuses(lambda: A.main(["--results", str(real)]), f"local path (/{place}/)")


def test_no_common_stream_seed_gives_no_verdict(tmp_path):
    drop = [("M101", 0), ("M101", 1), ("M102", 2), ("M102", 3), ("M102", 4)]
    blocks = [A.K.job_name(A.CKPT[c], s) for c in A.CKPT for s in A.SEEDS if (c, s) not in drop]
    A.make_invented(tmp_path / "inv", drop=drop, stop=STOP.format(blocks=", ".join(blocks)))
    with redirect_stdout(io.StringIO()):
        R = A.dry_run(tmp_path / "inv", tmp_path / "out", 1, 0)
    assert R["verdicts"] is None and R["stream_seeds"] == [] and "No verdict is given" in (tmp_path / "out/VERDICTS.md").read_text()


def test_result_does_not_depend_on_the_number_of_workers(saved):
    d = {"M0": {a: A.panel(saved, a, [0, 1]) for a in ("sar",)}}
    with A.Pool(0) as one, A.Pool(2) as two:
        x, y = (json.dumps(A.clean(A.analyse_panels(d, p, 1))) for p in (one, two))
    assert x == y


def test_no_local_path_in_the_files():
    for p in A.HERE.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".md", ".json"):
            text = p.read_text().replace("`/Us" + "ers/`", "")    # the review names this pattern
            assert str(Path.home()) not in text and ("/Us" + "ers/") not in text.replace('"/Us' + 'ers/"', ""), p


def test_crossfit_is_the_file_named_in_the_protocol():
    assert hashlib.sha256((A.REPO / "kga/crossfit.py").read_bytes()).hexdigest() == A.CROSSFIT_SHA256 and A.CROSSFIT_SHA256 in A.PROTOCOL.read_text()
    assert A.versions() == A.VERSIONS
