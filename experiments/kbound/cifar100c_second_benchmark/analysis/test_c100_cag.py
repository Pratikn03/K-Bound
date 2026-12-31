"""Part C, the deploy-or-keep rule: the checks named in section 5.8 of the reading note zheng.md. All data are invented.

    nice -n 10 python3.11 -m pytest -q -p no:cacheprovider analysis/test_c100_cag.py
"""
import itertools

import c100_base as B
import c100_cag as C
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def small_fits(monkeypatch):
    monkeypatch.setitem(B.CFG, "hgb", 12)
    monkeypatch.setitem(B.CFG, "hgb_blend", 8)


def table(folder, n=60, m=2000, seed=0, harm=0.35):
    """Invented classes and confidences for n conditions with three updates; a share of the domains is harmed."""
    r = np.random.default_rng(seed)
    y = np.tile(np.repeat(np.arange(100), m // 100), (n, 1)).astype(np.uint8)
    wrong = lambda shape: ((y if len(shape) == 2 else y[:, None]) + r.integers(1, 100, shape)) % 100  # noqa: E731
    p0 = np.where(r.random((n, m)) < .55, y, wrong((n, m))).astype(np.uint8)
    good = np.where(r.random((n, 1)) < harm, .35, .7) + r.normal(0, .03, (n, 3))
    change = r.random((n, 3, m)) < .3
    new = np.where(r.random((n, 3, m)) < good[..., None], y[:, None], wrong((n, 3, m)))
    pa = np.where(change, new, p0[:, None]).astype(np.uint8)
    conf = lambda p: np.clip(np.where(p == (y if p.ndim == 2 else y[:, None]), .8, .5) + r.normal(0, .15, p.shape), .02, .999).astype(np.float32)  # noqa: E731
    paths = {}
    for k, v in (("y", y), ("f0_pred", p0), ("f0_conf", conf(p0)), ("fa_pred", pa), ("fa_conf", conf(pa))):
        paths[k] = str(folder / f"{k}.npy")
        np.save(paths[k], v)
    return paths, dict(y=y, p0=p0, pa=pa)


def corners(g, p):
    """The smallest mean outcome over the eight corners of the sensitivity model."""
    out = np.inf
    for w in itertools.product((1 / g, g), repeat=3):
        q = p * np.array(w)
        out = min(out, (q[2] - q[0]) / q.sum())
    return out


def test_bound_of_a_flip():
    r = np.random.default_rng(1)
    P = r.dirichlet([1, 1, 1], 300)
    G = np.exp(r.uniform(-2, 2, 300))
    for p, g in zip(P, G):
        want = corners(g, p) if g >= 1 else None
        v = C.low(g, p[None])[0, 0]
        if want is not None:
            assert v == pytest.approx(want, abs=1e-12)
        assert (v > 0) == (p[2] / p[0] > g * g)
    assert np.allclose(C.low(1.0, P)[0], P[:, 2] - P[:, 0]) and (np.diff(C.low(C.GAMMAS, P), axis=0) <= 1e-12).all()
    assert C.GAMMAS[C.ONE] == pytest.approx(1.106, abs=1e-3) and len(C.GAMMAS) == 30 and len(C.RULES) == 16


def test_rank():
    assert C.rank_index(np.full(8, -1)) is None and C.rank_index(np.full(9, -1)) == 0
    s = np.array([-1] * 90 + [3] * 9 + [29])
    assert C.rank_index(s) == 4 and C.rank_index(np.full(20, 29)) is None                # rank 91 of 100; the largest grid value: never deploy
    deploy = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 0]], bool)
    assert C.harm_scores(deploy, np.array([[-1, 5, -1]] * 3)).tolist() == [1, -1, -1] and C.harm_scores(deploy, np.zeros((3, 3), int)).tolist() == [1, 2, -1]


def test_flips_and_columns(tmp_path):
    paths, T = table(tmp_path, 12)
    d = np.arange(12)
    for kind, menu, width in (("P", (0, 1, 2), 27), ("W1", [1], 17), ("W2", [1], 24)):       # and three label-transition columns each: 30, 20, 27
        F = C.Flips(paths, d, [200] * 12, kind, menu)
        assert F.X.shape[1] == width and np.isfinite(F.X).all() and F.small == {"P": 15, "W1": 13, "W2": 15}[kind]
        for u, a in enumerate(menu):                                                          # the outcomes of the flips add up to the benefit
            k = (T["pa"][:, a] == T["y"]).sum(1) - (T["p0"] == T["y"]).sum(1)
            assert np.array_equal(F.gain[:, u], k) and np.array_equal(np.bincount(F.dom[F.up == u], F.h[F.up == u], 12), k)
        ref, at = d[:8], F.of(d[8:])
        i, X, Xs = C.design(F, ref, at, False)
        assert X.shape[1] == Xs.shape[1] == width + 3
        p = C.law(F, ref, at)
        assert np.allclose(p.sum(1), 1) and (p > 0).all()


def test_no_label_of_a_scored_domain_is_used(tmp_path):
    paths, T = table(tmp_path, 60)
    cond, seed = [f"{t}|s1|small|iid|mild|r{i}" for t in B.TYPES for i in range(4)], [0] * 60
    d = np.arange(60)
    te = np.arange(20, 24)
    one = C.job_c4(paths, d, cond, seed, B.TYPES[5], 0)
    F = C.Flips(paths, d, [16] * 60, "W1", [0])
    ref, cal = C.halves(np.setdiff1d(d, te), 0, cond, seed)
    a, _ = C.whole_rule(F, ref, cal, te)
    y = T["y"].copy()
    y[te] = (y[te] + 7) % 100
    np.save(paths["y"], y)
    two = C.job_c4(paths, d, cond, seed, B.TYPES[5], 0)
    b, _ = C.whole_rule(C.Flips(paths, d, [16] * 60, "W1", [0]), ref, cal, te)
    assert one["rows"].tolist() == te.tolist() and one["rule"] == two["rule"] and np.array_equal(one["deploy"], two["deploy"]) and np.array_equal(one["reg_deploy"], two["reg_deploy"]) and np.array_equal(a, b)
    assert not np.array_equal(one["gain"], two["gain"]) or not one["deploy"].any()


def test_reference_flips_do_not_see_their_own_domain(tmp_path):
    """Label-transition columns of the reference domains are out of fold."""
    paths, T = table(tmp_path, 20)
    d = np.arange(20)
    F = C.Flips(paths, d, [8] * 20, "P", (0, 1, 2))
    i, X, _ = C.design(F, d, i0 := F.of(d), False)
    F.h = F.h.copy()
    F.h[F.dom == 3] = 1
    _, Y, _ = C.design(F, d, i0, False)
    assert np.array_equal(X[F.dom[i] == 3], Y[F.dom[i] == 3]) and not np.array_equal(X, Y)


def test_nested_rule(tmp_path):
    paths, _ = table(tmp_path, 30)
    d = np.arange(30)
    F = C.Flips(paths, d, [8] * 30, "P", (0, 1, 2))
    at = F.of(d)
    p = C.law(F, d, at)
    whole, gated, gain = C.nested_values(F, at, p, -0.1)
    deploy, k = C.nested_rule(F, whole, gated, gain, 0.0)
    assert all(k[0, j] in F.gain[j] for j in d) and k[0].tolist() == [F.gain[j, whole[C.ONE, j].argmax()] for j in d]           # credit 0: always a whole update
    assert (np.diff(deploy.astype(int), axis=0) <= 0).all()                                                                       # it never deploys again at a larger Gamma
    s = C.harm_scores(deploy, k)
    for g in range(30):                                                                                                         # harmful at a grid value exactly when the own score reaches it
        assert np.array_equal(deploy[g] & (k[0] <= 0), s >= g)
    kept = C.low(C.GAMMAS[C.ONE], p)[0] > -0.1
    want = np.zeros((30, 3), int)
    np.add.at(want, (F.dom[at][kept], F.up[at][kept]), F.h[at][kept])
    assert np.array_equal(gain, want)
    deploy, k = C.blend_rule(F, whole)
    assert deploy.shape == k.shape == (30, 30) and C.self_tune(F, d) in C.RULES


def test_harm_rate_on_exchangeable_domains(tmp_path):
    """Averaged over many random splits the share of harmful deployments is at most 10% (a little noise is allowed)."""
    paths, _ = table(tmp_path, 160, 500, harm=0.45)
    F = C.Flips(paths, np.arange(160), [8] * 160, "W1", [0])
    r, harmed, used = np.random.default_rng(2), 0, 0
    for _ in range(25):
        o = r.permutation(160)
        ad, _ = C.whole_rule(F, o[:50], o[50:100], o[100:])
        harmed += (ad & (F.gain[o[100:], 0] <= 0)).sum()
        used += ad.sum()
    assert harmed / (25 * 60) <= 0.12 and used > 0


def test_score_of_a_type():
    """C3: nine types; the largest of their scores is used, so one bad type is enough to move the grid value."""
    s = np.array([-1] * 8 + [5])
    assert C.rank_index(s) == 6 and C.rank_index(np.array([-1] * 9)) == 0


def test_no_flip_at_all(tmp_path):
    paths, T = table(tmp_path, 40)
    np.save(paths["fa_pred"], np.repeat(T["p0"][:, None], 3, 1))
    F = C.Flips(paths, np.arange(40), [8] * 40, "W1", [0])
    ad, _ = C.whole_rule(F, np.arange(15), np.arange(15, 30), np.arange(30, 40))
    assert not ad.any() and (F.gain == 0).all()


def test_outputs_that_are_not_finite(tmp_path):
    paths, _ = table(tmp_path, 30)
    c = np.load(paths["fa_conf"])
    c[4, 1] = np.nan
    np.save(paths["fa_conf"], c)
    F = C.Flips(paths, np.arange(30), [8] * 30, "P", (0, 1, 2))
    ref, at = np.arange(12), F.of(np.arange(12, 30))
    assert np.isfinite(C.law(F, ref, at)).all() and np.isfinite(C.per_domain(F, at, C.low(C.GAMMAS, C.law(F, ref, at)))).all()


def test_halves():
    cond, seed = [f"c{i}" for i in range(10)], [3] * 10
    a, b = C.halves(np.arange(10), 0, cond, seed)
    assert len(a) == len(b) == 5 and sorted([*a, *b]) == list(range(10)) and not np.array_equal(a, C.halves(np.arange(10), 1, cond, seed)[0])
    import hashlib
    key = lambda i: hashlib.sha256(f"cag|0|c{i}|3".encode()).hexdigest()  # noqa: E731
    assert a.tolist() == sorted(range(10), key=key)[:5]
