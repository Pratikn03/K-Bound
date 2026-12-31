"""Tests of poem_adapter.py and morpheus_features.py on invented numbers with known answers. CPU only.

  python -B -m pytest -q test_methods.py
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import morpheus_features as F  # noqa: E402
import poem_adapter as A  # noqa: E402
import run_core as C  # noqa: E402


@pytest.fixture(scope="module")
def G():
    return C.load_generator()


# ---- POEM: source distribution, bet, monitor ------------------------------------------------------
def test_source_distribution():
    s = A.SourceEntropies([0.3, 0.1, 0.3, 0.7])
    assert s.q.tolist() == [0.1, 0.3, 0.7] and s.p.tolist() == [0.25, 0.75, 1.0]
    assert s.share(0.0) == 0.25 and s.share(9.0) == 1.0 and s.share(0.2) == pytest.approx(0.5)
    assert s.entropy(0.1) == 0.1 and s.entropy(1.0) == 0.7 and s.entropy(0.5) == pytest.approx(0.2)
    e = np.random.default_rng(0).gamma(1.0, size=500)
    t = A.SourceEntropies(e)
    assert np.abs(t.entropy(t.share(e)) - e).max() < 1e-12


def test_adjusted_value():
    u = np.linspace(0, 1, 101)
    assert np.array_equal(A.adjusted(u, 0.0), u)
    for eps in (-2.0, -1.0, 0.5, 2.0):
        q = A.adjusted(u, eps)
        assert q[0] == 0 and q[-1] == pytest.approx(1) and (np.diff(q) >= -1e-15).all()
        assert np.allclose(q - u, -(eps / 2) * u * (1 - u))
        fine = np.linspace(0, 0.8, 200001)                  # Q is the integral of the bet 1 + eps (u - 0.5)
        assert np.trapezoid(1 + eps * (fine - 0.5), fine) == pytest.approx(A.adjusted(0.8, eps), abs=1e-9)


def run_monitor(u):
    m, eps, w = A.Monitor(), [], []
    for x in u:
        eps.append(m.bet(float(x)))
        w.append(m.log_wealth)
    return m, np.array(eps), np.array(w)


def test_monitor_first_steps_by_hand():
    m, eps, w = run_monitor([0.9, 0.8, 0.2])
    assert eps[0] == 0 and eps[1] == 0                         # the first sample makes no update
    assert eps[2] == pytest.approx(A.GAMMA)                    # the first update has size gamma
    assert w[2] == pytest.approx(math.log(1 + A.GAMMA * (0.2 - 0.5)))
    g1, g2 = -0.3, 0.3 / (1 - 0.3 * A.GAMMA)
    assert m.eps == pytest.approx(A.GAMMA - A.GAMMA * g2 / math.sqrt(g1 ** 2 + g2 ** 2))


def test_monitor_against_the_arithmetic_of_the_notes():
    # notes/poem.md, 5.2: eps for sample 32, 64, 100, 800 and the first alarm, for constant u
    _, eps, w = run_monitor([1.0] * 800)
    assert 0.64 < eps[31] < 0.69 and 0.95 < eps[63] < 1.03 and 1.20 < eps[99] < 1.31 and eps[799] == pytest.approx(1.8, abs=0.08)
    for u, first in ((1.0, 28), (0.9, 32), (0.8, 38), (0.7, 47), (0.6, 71)):
        _, _, w = run_monitor([u] * 100)
        assert int(np.flatnonzero(w >= math.log(100))[0]) + 1 == first


def test_monitor_bounds_and_mirror():
    rng, limit = np.random.default_rng(1), A.CLIP + A.GAMMA + 1e-12
    for u in (rng.random(3000), rng.random(3000) ** 4, 1 - rng.random(3000) ** 4, np.ones(3000), np.zeros(3000)):
        m, eps, _ = run_monitor(u)
        assert np.abs(eps).max() <= limit
        assert np.allclose(run_monitor(1 - u)[1], -eps, atol=1e-9)
    m, eps, w = run_monitor([0.5] * 10)
    assert m.eps == 0 and w[-1] == 0
    m, eps, w = run_monitor([0.9, 0.9, float("nan"), 0.9])      # a u that is not a number changes nothing
    assert eps[3] == eps[2] and w[2] == w[1]


def test_false_alarms_without_shift():
    rng = np.random.default_rng(2)
    alarms = sum(run_monitor(rng.random(400))[2].max() >= math.log(100) for _ in range(1500))
    assert alarms / 1500 <= 0.01


# ---- POEM: loss and adapter -----------------------------------------------------------------------
def test_losses_by_hand(G):
    t = G.torch
    z = t.tensor([1.0, 2.0, 3.0], dtype=t.float64, requires_grad=True)
    target = t.tensor([0.5, 2.5, 1.0], dtype=t.float64)
    basic, n = A.matching_loss(t, z, target, "basic")
    assert n == 3 and basic.item() == pytest.approx((0.125 + 0.125 + 2.0) / 3)
    full, n = A.matching_loss(t, z, target, "full")
    w = [math.exp(2 * (A.LAMBDA - 1)), math.exp(2 * (A.LAMBDA - 2))]
    assert n == 2 and full.item() == pytest.approx(0.125 * (w[0] + w[1]) / 2)       # the third sample is left out
    full.backward()                                                                # target and weight are constants
    assert z.grad.tolist() == pytest.approx([0.5 * w[0] / 2, -0.5 * w[1] / 2, 0.0])
    assert A.matching_loss(t, t.tensor([3.0, 4.0]), t.tensor([1.0, 1.0]), "full") == (None, 0)
    assert A.LAMBDA == pytest.approx(2.763, abs=5e-4)


def small_model(G, seed=0, classes=100):
    import source_models
    G.torch.manual_seed(seed)
    return source_models.make_tiny(G, classes, True).eval()


def batches(G, n, size, seed=0):
    rng = G.torch.Generator().manual_seed(seed)
    return [G.torch.randn(size, 3, 32, 32, generator=rng) for _ in range(n)]


def weights(G, m):
    return C.adapted_vector(G, m)


@pytest.mark.parametrize("size", [8, 16])
def test_no_step_during_the_delay(G, size):
    base = small_model(G)
    m, un, rep = A.poem_adapt(G, base, batches(G, 4, size), 0.1, A.SourceEntropies(np.linspace(0, 1, 50)))
    r = rep["record"]
    assert un == 0 and r["steps"] == 0 and r["samples_before_first_step"] is None
    assert np.array_equal(weights(G, m), weights(G, base)) and len(rep["arrays"]["u"]) == 4 * size


def test_first_step_when_the_count_reaches_100(G):
    src = A.SourceEntropies(np.linspace(0, 1, 50))             # every test entropy is above all source entropies
    _, un, rep = A.poem_adapt(G, small_model(G), batches(G, 8, 16), 1e-4, src, "basic")
    r = rep["record"]
    assert r["steps"] == 2 and r["samples_before_first_step"] == 112 and r["samples_kept"] == 32 and un > 0
    assert (rep["arrays"]["u"] == 1).all() and r["first_alarm"] == 28 and r["loss"] == "basic"
    assert r["log_wealth_max"] == pytest.approx(rep["arrays"]["log_wealth"].max())


def test_one_step_equals_a_step_by_hand(G):
    t, base, x = G.torch, small_model(G), batches(G, 1, 200)
    src = A.SourceEntropies(np.linspace(0, 4.6, 400))
    m, _, rep = A.poem_adapt(G, base, x, 0.05, src, "basic")
    m2, ps, _ = G._clone_for_tta(base)
    z = A.entropy_of(t, m2(x[0]))
    u = src.share(z.detach().numpy())
    _, eps, _ = run_monitor(u)
    target = t.tensor(src.entropy(0.5 * eps * u ** 2 + (1 - eps / 2) * u))
    (0.5 * (z - target) ** 2).mean().backward()
    with t.no_grad():
        for p in ps:
            p -= 0.05 * p.grad
    assert rep["record"]["steps"] == 1
    assert np.allclose(weights(G, m), weights(G, m2), atol=1e-7)
    assert np.allclose(rep["arrays"]["eps"], eps)


def test_filter_skips_and_counts(G):
    src = A.SourceEntropies(np.linspace(0, 4.6, 400))
    base = small_model(G)
    with G.torch.no_grad():
        base.fc.weight.mul_(0.0)                                # every entropy is ln 100 = 4.605 > lambda
        base.fc.bias.mul_(0.0)
    _, un, rep = A.poem_adapt(G, base, batches(G, 4, 200), 0.05, src, "full")
    assert un == 0 and rep["record"]["skipped_steps"] == 4 and rep["record"]["steps"] == 0


def test_no_move_while_the_bet_is_zero(G):
    """u = 0.5 for every sample: eps stays 0, the target is the entropy itself, the loss and the step are zero."""
    base = small_model(G)
    with G.torch.no_grad():
        base.fc.weight.mul_(0.0)
        base.fc.bias.mul_(0.0)
    z = A.entropy_of(G.torch, G.torch.zeros(1, 100)).item()
    src = A.SourceEntropies([z - 1, z - 1, z, z, z + 1, z + 1, z + 1, z + 1])      # F(z) = 0.5
    assert src.share(z) == 0.5
    _, un, rep = A.poem_adapt(G, base, batches(G, 2, 200), 0.05, src, "basic")
    assert rep["record"]["steps"] == 2 and un == 0 and rep["record"]["eps_end"] == 0


def test_replay_keeps_the_monitor_running(G):
    src = A.SourceEntropies(np.linspace(0, 1, 50))
    for size, steps in ((8, 28), (16, 34), (200, 40)):           # notes/poem.md, 5.3
        _, _, rep = A.poem_adapt(G, small_model(G), batches(G, 4, size), 1e-5, src, "basic", passes=10)
        assert rep["record"]["steps"] == steps and len(rep["eps_by_pass"]) == 10
        assert rep["eps_by_pass"][-1] == rep["record"]["eps_end"]


# ---- MORPHEUS-style features ----------------------------------------------------------------------
def naive(Z, H, W, S):
    """The formulas of METHODS.md, 2.2, written out with loops and full matrices."""
    p = np.exp(Z) / np.exp(Z).sum(1, keepdims=True)
    c = Z.argmax(1)
    P = sorted(set(c))
    k, n, mu = len(P), len(Z), H.mean(0)
    m = {a: H[c == a].mean(0) for a in P}
    M = np.stack([m[a] - mu for a in P], axis=1)
    Sw = sum(np.outer(H[i] - m[c[i]], H[i] - m[c[i]]) for i in range(n)) / n
    cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)  # noqa: E731
    length = np.array([np.linalg.norm(M[:, j]) for j in range(k)])
    WP = W[P].T
    return {"ENT": np.mean([-sum(q * math.log(q) for q in row if q > 0) for row in p]),
            "NC1_app": np.trace(Sw @ np.linalg.pinv(M @ M.T / k, rcond=1e-10, hermitian=True)) / k,
            "NC1_text": np.mean([np.abs(h).sum() for h in H]), "NC2a": length.std() / length.mean(),
            "NC2b": np.mean([abs(cos(M[:, i], M[:, j]) + 1 / (k - 1)) for i in range(k) for j in range(i)]),
            "NC3": np.linalg.norm(WP / np.linalg.norm(WP) - M / np.linalg.norm(M)),
            "NC4": np.mean([P[int(np.argmin([np.linalg.norm(h - m[a]) for a in P]))] == c[i] for i, h in enumerate(H)]),
            "NC5": np.mean([abs(cos(s, mu)) for s in S])}


@pytest.mark.parametrize("n,classes,dim,seed", [(300, 6, 20, 0), (40, 12, 30, 1), (32, 100, 64, 2), (800, 100, 40, 3)])
def test_features_against_loops(n, classes, dim, seed):
    rng = np.random.default_rng(seed)
    centre = rng.normal(size=(classes, dim)) * 2
    y = rng.integers(classes, size=n)
    H, W, S = np.abs(centre[y] + rng.normal(size=(n, dim))), rng.normal(size=(classes, dim)), np.abs(centre) + 0.1
    Z = 3 * np.eye(classes)[y] + rng.normal(size=(n, classes))
    got, want = F.features(Z, H, W, S), naive(Z, H, W, S)
    assert got["n"] == n and got["k"] == len(set(Z.argmax(1)))
    assert got["classes_with_one_image"] == sum((Z.argmax(1) == a).sum() == 1 for a in range(classes))
    for name in F.NAMES:
        assert got[name] == pytest.approx(want[name], rel=1e-7), name


def test_collapsed_set_and_undefined_values():
    k, d = 4, 6
    E = np.eye(k, d)
    y = np.repeat(np.arange(k), 5)
    Z, H = 50 * np.eye(k)[y], E[y] + 0.0
    f = F.features(Z, H, E - E.mean(0), E)                       # perfect collapse
    assert f["NC1_app"] == pytest.approx(0, abs=1e-12) and f["NC2a"] == pytest.approx(0, abs=1e-12)
    assert f["NC2b"] == pytest.approx(0, abs=1e-12) and f["NC3"] == pytest.approx(0, abs=1e-12) and f["NC4"] == 1
    assert f["NC5"] == pytest.approx(0.5) and f["ENT"] == pytest.approx(0, abs=1e-12) and f["NC1_text"] == 1
    one = F.features(Z[:5], H[:5], E, E)                          # one predicted class
    assert one["k"] == 1 and all(math.isnan(one[x]) for x in ("NC1_app", "NC2a", "NC2b", "NC3")) and one["NC4"] == 1
    two = F.features(Z[:10], H[:10], E, E)
    assert two["k"] == 2 and math.isnan(two["NC2b"]) and not math.isnan(two["NC2a"])
    H[0, 0] = np.inf
    assert all(math.isnan(F.features(Z, H, E, E)[x]) for x in F.NAMES)


def test_a_repeated_image_counts_twice():
    rng = np.random.default_rng(5)
    Z, H, W = rng.normal(size=(30, 5)), rng.random((30, 8)), rng.normal(size=(5, 8))
    i = np.r_[np.arange(30), 3, 3]
    a, b = F.features(Z[i], H[i], W, W), naive(Z[i], H[i], W, W)
    assert a["n"] == 32 and a["ENT"] == pytest.approx(b["ENT"]) and a["NC1_app"] == pytest.approx(b["NC1_app"])
