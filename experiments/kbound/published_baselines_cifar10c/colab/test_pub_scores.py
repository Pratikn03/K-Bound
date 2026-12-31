"""Tests of pub_scores.py. CPU only. Run: python -B -m pytest -q test_pub_scores.py"""
import copy
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
KBOUND = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(KBOUND))
sys.path.insert(0, HERE)
import pub_scores as S  # noqa: E402


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def fake(n, k, seed, scale=3.0, bias=0.0):
    z = np.random.default_rng(seed).normal(size=(n, k)) * scale
    z[:, 0] += bias
    return softmax(z)


def reference_cost(p, counts):
    """The paper's cost, ||p - onehot||_inf, on the fully expanded square problem."""
    labels = np.repeat(np.arange(len(counts)), counts)
    cost = np.abs(p[:, None, :] - np.eye(p.shape[1])[None]).max(axis=2)[:, labels]
    r, c = linear_sum_assignment(cost)
    return cost[r, c].mean()


@pytest.fixture(scope="module")
def G():
    path = os.path.join(REPO, "docs/research/kbound/scripts/cifar_tent_mps_v2.py")
    spec = importlib.util.spec_from_file_location("cifar_tent_mps_v2", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cifar_tent_mps_v2"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tiny(G):
    nn = G.nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = nn.Sequential(nn.Conv2d(3, 32, 3, stride=4), nn.BatchNorm2d(32), nn.ReLU())
            self.layer2, self.layer3 = nn.Conv2d(32, 32, 3, stride=2), nn.ReLU()
            self.layer4 = nn.AdaptiveAvgPool2d(2)
            self.fc = nn.Linear(128, 10)

        def forward(self, x):
            return self.fc(self.layer4(self.layer3(self.layer2(self.layer1(x)))).flatten(1))

    state = G.torch.get_rng_state()
    G.torch.manual_seed(1)
    model = Tiny()
    x = G.torch.randn(1100, 3, 32, 32)
    y = G.torch.randint(0, 10, (1100,))
    G.torch.set_rng_state(state)
    return model, x, y


# ---- AC, DoC, ATC
@pytest.mark.parametrize("seed", range(5))
def test_source_applied_to_itself(seed):
    p = fake(2000, 10, seed)
    y = np.where(np.random.default_rng(seed).random(2000) < .7, p.argmax(1), 3)
    ref = S.source_reference(p, y)
    e = S.estimates(p, ref)
    assert sorted(e) == sorted(k for k in S.KEYS if k != "aetta")
    assert all(type(v) is float for v in e.values())
    for key in ("doc", "atc_mc", "atc_ne", "doc_ts", "atc_mc_ts", "atc_ne_ts"):
        assert e[key] == pytest.approx(ref["acc"], abs=1e-12)
    assert e["ac"] == ref["ac"] == p.max(1).mean()
    assert ref["n"] == 2000 and sum(ref["class_counts"]) == 2000


def test_doc_by_hand():
    e = S.estimates(np.array([[.9, .1], [.7, .3]]),
                    dict(acc=.5, ac=.6, t_mc=.8, t_ne=-9., T=1., ac_ts=.6, t_mc_ts=.8, t_ne_ts=-9.,
                         class_counts=[1, 1], n=2))
    for key in ("ac", "doc", "atc_mc", "atc_ne", "cot", "nuc"):      # T = 1 changes nothing
        assert e[key + "_ts"] == pytest.approx(e[key], abs=1e-12)
    assert e["doc"] == pytest.approx(.7)
    assert e["atc_mc"] == .5 and e["atc_ne"] == 1.


def test_atc_edge_cases():
    p = fake(50, 4, 0)
    none = S.source_reference(p, p.argmax(1))
    assert none["acc"] == 1 and none["t_mc"] == p.max(1).min()
    assert S.estimates(p, none)["atc_mc"] == S.estimates(p, none)["atc_ne"] == 1
    every = S.source_reference(p, p.argmin(1))
    top = p.max(1).max()
    assert every["acc"] == 0 and top < every["t_mc"] < top + 1e-12
    assert S.estimates(p, every)["atc_mc"] == S.estimates(p, every)["atc_ne"] == 0
    assert S._atc_threshold(np.array([.5, .9, .9, .9]), 2) == .9     # tie: one point below, not two


def test_negative_entropy_handles_zeros():
    assert S._negative_entropy(np.eye(3)).tolist() == [0, 0, 0]
    assert S._negative_entropy(np.full((1, 4), .25))[0] == pytest.approx(-math.log(4))


# ---- temperature
def test_keys():
    assert len(S.KEYS) == 14 and set(S.PRIMARY) < set(S.KEYS)
    assert S.KEYS[:7] == ["ac", "doc", "atc_mc", "atc_ne", "cot", "nuc", "aetta"]


@pytest.mark.parametrize("scale", [.2, 1, 5])
def test_temperature_fit(scale):
    from scipy.optimize import minimize_scalar
    rng = np.random.default_rng(3)
    z = rng.normal(size=(2000, 10)) * scale
    y = np.array([rng.choice(10, p=q) for q in softmax(z / 2.5)])
    p = softmax(z)

    def nll(T):
        q = z / T
        return np.mean(np.log(np.exp(q - q.max(1, keepdims=True)).sum(1)) + q.max(1) - q[np.arange(2000), y])

    T = S._fit_temperature(p, y)
    if S.T_BOUNDS[0] < T < S.T_BOUNDS[1]:
        best = minimize_scalar(nll, bounds=S.T_BOUNDS, method="bounded", options=dict(xatol=1e-10))
        assert nll(T) <= best.fun + 1e-12
    if scale == 5:
        assert T == pytest.approx(2.5, rel=.1)
    assert np.allclose(S._at_temperature(p, .4), softmax(z / .4), atol=1e-12)
    assert T == S._fit_temperature(p, y) == S.source_reference(p, y)["T"]


def test_temperature_bounds():
    p = fake(200, 10, 2)
    assert S._fit_temperature(p, p.argmax(1)) == S.T_BOUNDS[0]
    assert S._fit_temperature(p, p.argmin(1)) == S.T_BOUNDS[1]


def test_ts_and_t04_are_the_plain_scores_at_that_temperature():
    p, src = fake(2000, 10, 4, bias=2), fake(2000, 10, 5)
    y = np.where(np.random.default_rng(0).random(2000) < .8, src.argmax(1), 1)
    ref = S.source_reference(src, y)
    e = S.estimates(p, ref)
    plain = S.estimates(softmax(np.log(p) / ref["T"]), S.source_reference(softmax(np.log(src) / ref["T"]), y))
    for key in ("ac", "doc", "atc_mc", "atc_ne", "cot", "nuc"):
        assert e[key + "_ts"] == pytest.approx(plain[key], abs=1e-9)
    assert e["nuc_t04"] == pytest.approx(S._nuclear_norm(softmax(np.log(p) / .4)), abs=1e-12)


# ---- values that can be stored as strict JSON; outputs that are not finite
def test_json_and_not_finite():
    p, eye = fake(100, 10, 0), np.eye(10)[np.arange(100) % 10]
    for src in (p, eye):
        for y in (src.argmax(1), src.argmin(1), np.zeros(100, int)):
            ref = S.source_reference(src, y)
            json.dumps([ref, S.estimates(p, ref), S.estimates(eye, ref)], allow_nan=False)
    good = S.source_reference(p, p.argmax(1))
    for value in (np.nan, np.inf):
        bad = p.copy()
        bad[3, 2] = value
        ref = S.source_reference(bad, p.argmax(1))
        for e in (S.estimates(bad, good), S.estimates(p, ref), S.estimates(bad, ref)):
            assert set(e) == set(S.KEYS) - {"aetta"} and all(math.isnan(v) for v in e.values())


# ---- COT
def cot(p, counts):
    return 1 - S._cot_cost(p, counts)


def test_cot_known_values():
    eye = np.repeat(np.eye(10), 200, axis=0)
    assert cot(eye, [200] * 10) == 1
    one_class = np.tile(np.eye(10)[0], (2000, 1))
    assert cot(one_class, [200] * 10) == pytest.approx(.1, abs=1e-12)
    assert cot(np.full((2000, 10), .1), [200] * 10) == pytest.approx(.1, abs=1e-12)


def test_cot_equals_reference_small():
    rng = np.random.default_rng(7)
    for trial in range(300):
        k, n = int(rng.integers(2, 8)), int(rng.integers(5, 60))
        p = fake(n, k, trial, scale=rng.choice([.3, 2, 10]), bias=rng.choice([0, 5, 30]))
        if trial % 3 == 0:                                   # many exact ties
            p = np.round(p * 4) + 1
            p /= p.sum(1, keepdims=True)
        counts = rng.multinomial(n, rng.dirichlet(np.ones(k)))   # some classes are empty
        assert S._cot_cost(p, counts) == pytest.approx(reference_cost(p, counts), abs=1e-11)


def test_cot_with_different_sample_sizes():
    p, counts = fake(12, 3, 5), np.array([3, 4, 1])          # 12 rows, 8 source labels
    want = reference_cost(np.repeat(p, 2, axis=0), counts * 3)
    assert S._cot_cost(p, counts) == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("scale,bias", [(1, 0), (6, 0), (3, 8), (.5, 30), (12, 6)])
def test_cot_full_size_and_time(scale, bias):
    p = fake(2000, 10, 11, scale, bias)
    t = time.process_time()
    got = S._cot_cost(p, [200] * 10)
    t = time.process_time() - t
    print(f"scale {scale} bias {bias}: {t:.3f} s")
    assert got == pytest.approx(reference_cost(p, [200] * 10), abs=1e-11)
    assert got == S._cot_cost(p, [200] * 10)
    assert got >= 1 - p.max(1).mean() - 1e-12                # never below the AC error
    assert t < .5


# ---- nuclear norm
def test_nuc_known_values():
    assert S._nuclear_norm(np.repeat(np.eye(10), 200, axis=0)) == pytest.approx(1)
    assert S._nuclear_norm(np.full((2000, 10), .1)) == pytest.approx(.1)      # 1 / K
    assert S._nuclear_norm(np.tile(np.eye(10)[0], (2000, 1))) == pytest.approx(1 / math.sqrt(10))


# ---- model calls
@pytest.mark.parametrize("train_mode", [False, True])
def test_probabilities_match_generator(G, tiny, train_mode):
    x, y = tiny[1], tiny[2]
    model = batch_statistics(G, tiny[0]) if train_mode else copy.deepcopy(tiny[0])
    want = G.acc_on(copy.deepcopy(model), x, y, train_mode)
    p = S.probabilities(G, model, x, train_mode)
    assert p.dtype == np.float64 and p.shape == (1100, 10)
    assert np.abs(p.sum(1) - 1).max() < 1e-12
    assert S.accuracy(p, y) == pytest.approx(want, abs=1e-6)       # acc_on averages in float32
    assert round(S.accuracy(p, y) * 1100) == round(want * 1100)


def test_probabilities_on_real_images(G):
    root = os.path.join(KBOUND, "cifar")
    ckpt = os.path.join(root, "resnet18_cifar.pt")
    if not (os.path.exists(ckpt) and os.path.exists(os.path.join(root, "CIFAR-10-C", "labels.npy"))):
        pytest.skip("no local data")
    X, y = G.load_cifar_c(root, "10", "gaussian_noise")
    model = G.get_cifar_model("10", root, "cpu", ckpt=ckpt)
    x = G._norm_cifar(G.torch.tensor(X[:64]).permute(0, 3, 1, 2).float() / 255.)
    y = G.torch.tensor(y[:64])
    for mode, m in ((False, model), (True, batch_statistics(G, model))):
        want = G.acc_on(copy.deepcopy(m), x, y, mode)
        assert S.accuracy(S.probabilities(G, copy.deepcopy(m), x, mode), y) == want


def test_probabilities_refuses_training_mode_on_a_frozen_model(G, tiny):
    model, x = copy.deepcopy(tiny[0]).eval(), tiny[1][:20]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ValueError, match="probabilities"):
        S.probabilities(G, model, x, True)
    assert not model.training                                          # refused before anything was changed
    assert all(G.torch.equal(v, state[k]) for k, v in model.state_dict().items())
    assert S.probabilities(G, model, x, False).shape == (20, 10)
    assert S.probabilities(G, batch_statistics(G, model), x, True).shape == (20, 10)


def batch_statistics(G, model):
    """A copy whose batch-norm layers have no running statistics, like the adapted models."""
    m = copy.deepcopy(model)
    G._bn_affine_params(m)
    return m


def test_aetta_block_error():
    pred, u = np.array([0, 1]), np.full(10, .1)
    same = np.tile(np.eye(10)[[0, 1]], (10, 1, 1))
    assert S._aetta_block_error(pred, same) == 0
    d = np.tile(u, (10, 100, 1))                                       # uniform: no correction
    d[:, :, 0] += 1e-9
    assert S._aetta_block_error(np.arange(100) % 10, d) == pytest.approx(.9, abs=1e-4)
    d[:5, :, 0] -= 2e-9                                                # half the passes say class 1
    assert S._aetta_block_error(np.zeros(100, int), d) == pytest.approx(.5, abs=1e-4)
    half = np.zeros((10, 16, 10))                                      # two classes, entropy log 2
    half[:, :8, 0] = half[:, 8:, 1] = 1
    half[0, 0] = np.eye(10)[1]
    half[0, 8] = np.eye(10)[0]
    want = (2 / 160) * (math.log(10) / math.log(2)) ** 3
    assert S._aetta_block_error(np.repeat([0, 1], 8), half) == pytest.approx(want, rel=1e-4)
    one = np.zeros((10, 8, 10))
    one[:, :, 0] = 1
    assert S._aetta_block_error(np.zeros(8, int), one) == 0            # one class, full agreement
    assert S._aetta_block_error(np.ones(8, int), one) == .9            # upper limit 1 - 1/K


@pytest.mark.parametrize("train_mode", [False, True])
def test_aetta_call(G, tiny, train_mode, monkeypatch):
    model, x = tiny[0], tiny[1]
    model = batch_statistics(G, model) if train_mode else copy.deepcopy(model)
    measured = S.probabilities(G, model, x, train_mode).argmax(1)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    before = G.torch.get_rng_state().clone()
    seen, errors, original = [], [], S._aetta_block_error

    def spy(pred, d):
        seen.append(pred)
        errors.append(original(pred, d))
        assert d.shape == (10, len(pred), 10) and np.ptp(d, axis=0).max() > 0
        return errors[-1]

    monkeypatch.setattr(S, "_aetta_block_error", spy)
    a = S.aetta(G, model, x, 10, 5, train_mode)
    assert np.array_equal(np.concatenate(seen), measured)              # the measured predictions
    assert [len(s) for s in seen] == [512, 512, 76]
    assert a == pytest.approx(1 - np.average(errors, weights=[512, 512, 76]), abs=1e-12)
    assert G.torch.equal(before, G.torch.get_rng_state())
    after = model.state_dict()
    assert set(after) == set(state) and all(G.torch.equal(after[k], state[k]) for k in state)
    assert model.training == train_mode and not model.layer1._forward_hooks
    G.torch.rand(3)
    assert S.aetta(G, model, x, 10, 5) == a                            # mode taken from the model
    assert 0 <= a <= 1 and S.aetta(G, model, x, 10, 6, train_mode) != a


def test_aetta_refusals_and_not_finite(G, tiny):
    model, x = copy.deepcopy(tiny[0]), tiny[1][:20]
    before = G.torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        S.aetta(G, model, x, 10, 5, True)                              # frozen model in training mode
    with G.torch.no_grad():
        model.fc.weight[0, 0] = float("nan")
    assert math.isnan(S.aetta(G, model, x, 10, 5, False))
    ref = S.source_reference(S.probabilities(G, model, x, False), [0] * 20)
    assert math.isnan(ref["ac"])
    assert G.torch.equal(before, G.torch.get_rng_state())


def test_aetta_hooks_reach_the_real_architecture(G):
    m = G.make_cifar_resnet(10).eval()
    x = G.torch.randn(4, 3, 32, 32)
    calls, real = [], G.torch.nn.functional.dropout
    try:
        G.torch.nn.functional.dropout = lambda o, p, training: calls.append((o.shape[1], p)) or real(o, p, training)
        S.aetta(G, m, x, 10, 0, False)
    finally:
        G.torch.nn.functional.dropout = real
    assert calls == [(64, .4), (128, .4), (256, .4), (512, .4)] * 10
