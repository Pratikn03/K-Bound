"""Tests of the run code on invented images and a very small network. CPU only, about one minute.

  python -B -m pytest -q test_run_code.py
"""
import copy
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive_store as D  # noqa: E402
import invented_images  # noqa: E402
import kb100_common as K  # noqa: E402
import package_results as Z  # noqa: E402
import run_cells as R  # noqa: E402
import run_core as C  # noqa: E402
import self_test  # noqa: E402
import side_work  # noqa: E402
import source_models  # noqa: E402
import time_test  # noqa: E402
import train_source as T  # noqa: E402


@pytest.fixture(autouse=True)
def no_pauses(monkeypatch):
    monkeypatch.setattr(K, "PAUSE", 0.0)


@pytest.fixture(scope="module")
def G():
    return C.load_generator()


@pytest.fixture(scope="module")
def test_images():
    return invented_images.clean(100, False)


# ---- names and counts ---------------------------------------------------------------------------
def test_grid_counts():
    assert len(K.design_conditions()) == 1080 and len(set(K.design_conditions())) == 1080
    assert len(K.suffixes()) == 32 and len(K.blocks()) == 30 and len(K.sets()) == 31
    c = K.block_conditions("fog_s5")
    assert len(K.cell_names(c)) == 96 and len(K.poem_names(c)) == 40 and len(K.aetta_names(c)) == 128 and all(K.is_large(x) for x in c[:8]) and not K.is_large(c[8])
    assert not any("large_iid|imbalanced" in x for x in c) and set(c) < set(K.design_conditions())
    # the plan: 14,400 cells of the three adapters in R1, 4,800 + 1,200 POEM cells in R1p
    assert 5 * sum(len(K.cell_names(K.block_conditions(b))) for b in K.blocks()) == 14400
    names = [m for b in K.blocks() for _, m in K.poem_names(K.block_conditions(b))]
    assert 5 * names.count("poem") == 4800 and 5 * names.count("poem_basic") == 1200


def test_every_job_is_in_one_session():
    jobs = [j for x in K.LETTERS for j in K.SESSION_JOBS[x]]
    assert len(K.PARTS) == 15 and len(jobs) == len(set(jobs)) == 60
    assert set(jobs) == {(p, m, s) for p in K.PARTS[1:] for m, s in K.PART_JOBS[p]}
    first = {x: [K.full_name(j) for j in K.SESSION_JOBS[x][:3]] for x in K.LETTERS}
    r, v = K.RESNET, K.VGG
    assert first == {"A": [f"R1_{r}_seed0", f"R1_{r}_seed1", f"R1p_{r}_seed0"], "B": [f"R1_{r}_seed2", f"R1_{r}_seed3", f"R5_{r}_seed0"],
                     "C": [f"R1_{r}_seed4", f"R2_{v}_seed0", f"R5x_{r}_seed0"], "D": [f"R2_{v}_seed1", f"R2_{v}_seed2", f"R7_{v}_seed3"]}


def test_units_of_the_jobs(tmp_path):
    K.write_json(K.settings_path(tmp_path), K.make_settings("cifar100c"))
    st = K.Settings(tmp_path)
    assert not st.is_test and st.classes == 100 and not st.save_logits and not st.aetta_in_grid
    count = {p: sum(len(K.job_units((p, m, s), st)) for m, s in K.PART_JOBS[p]) for p in K.PARTS[1:]}
    assert count == {"R1": 150, "R2": 90, "R7": 60, "R1p": 150, "R2p": 90, "R7p": 60, "R1a": 150, "R2a": 90, "R7a": 60,
                     "R3": 10, "R5": 155, "R5p": 155, "R5x": 155 + 31, "R6": 150}
    assert [len(K.long_runs(g)) for g in ("main", "rates_poem", "rates_other", "batch4")] == [6, 10, 15, 6]
    assert K.long_runs("main")[5] == ("bn", None, 16) and K.long_runs("rates_poem")[2] == ("poem", 0.00005, 16) and K.long_runs("rates_other")[3] == ("tent", 0.00005, 16)
    assert K.split_long("fog_s5_seed0_rates_poem") == ("fog_s5", "rates_poem") and K.split_long("clean_s0_seed4_main") == ("clean_s0", "main")
    a, b = ([j[0] for j in K.SESSION_JOBS[x]] for x in "AB")   # POEM is not reported at one rate alone: R5p has its importance
    assert b == ["R1"] * 2 + ["R5"] * 5 + ["R5p"] * 2 + ["R5x"] * 2 + ["R6"] * 5
    assert a == ["R1"] * 2 + ["R1p"] * 5 + ["R5p"] * 3 + ["R1a"] * 5 + ["R3"] * 5
    assert K.planned_session(("R1", K.RESNET, 4)) == "C" and K.planned_session(("R5p", K.RESNET, 2)) == "A"
    assert K.extra_files("R5", K.RESNET, 0, "zoom_blur_s1_seed0_main")[2].endswith("/zoom_blur_s1_seed0_morpheus.jsonl")
    assert K.split_block("clean_s0") == ("clean", 0) and K.type_number("clean") == 15 and K.type_number("fog") == 9


def test_settings_are_fixed(tmp_path):
    K.fix_settings(tmp_path, K.make_settings("cifar100c", True))
    K.fix_settings(tmp_path, K.make_settings("cifar100c", True))
    with pytest.raises(SystemExit):
        K.fix_settings(tmp_path, K.make_settings("cifar100c", False))


# ---- draws --------------------------------------------------------------------------------------
def test_draws_are_those_of_the_generator(G, test_images):
    """The same numbers as one plain loop over the full design with real images, and no overlap."""
    x, y = test_images
    draws = C.grid_draws(G, 3, y, np.tile(y, 5), 100)
    G.set_global_seed(3)
    rng = np.random.default_rng(3)
    G.build_stream_and_eval(x, y, x, y, "iid", 200, 100, rng, "cpu")
    for i, cond in enumerate(K.design_conditions()[:40]):
        _, _, batch, mix, _, _ = cond.split("|")
        stream, ex, ey = G.build_stream_and_eval(x, y, x, y, mix, G.BATCH_REGIMES[batch], 100, rng, "cpu")
        d = draws[cond]
        assert G.torch.equal(G.torch.cat(stream), C.to_device(G, x[d.stream], "cpu"))
        assert G.torch.equal(ex, C.to_device(G, x[d.pool], "cpu")) and np.array_equal(y[d.pool], ey.numpy())
        assert not set(d.stream) & set(d.pool) and len(d.stream) == 4 * G.BATCH_REGIMES[batch]
        assert (np.bincount(y[d.pool]) == 20).all()
    d = draws[K.design_conditions()[30]]                       # the real call may be made at any time and again
    for _ in range(2):
        stream, ex, _ = d.real(x, "cpu")
        assert G.torch.equal(ex, C.to_device(G, x[d.pool], "cpu"))
        assert [len(b) for b in stream] == [len(p) for p in d.parts]


def test_draw_hashes_are_compared(tmp_path, G, test_images):
    y = test_images[1]
    draws = C.clean_draws(G, 0, y, 100)
    assert list(draws)[0] == "clean|s0|large_iid|iid|mild|r0" and len(draws) == 32
    C.check_draws(tmp_path, 0, draws)
    C.check_draws(tmp_path, 0, C.clean_draws(G, 0, y, 100))
    with pytest.raises(SystemExit):
        C.check_draws(tmp_path, 0, C.clean_draws(G, 1, y, 100))


def test_long_stream_draws(test_images):
    y = test_images[1]
    pool, stream = C.draw_long_stream(y, 100, 2, "fog", 5)
    assert (np.bincount(y[pool]) == 20).all() and sorted(np.r_[pool, stream]) == list(range(10000))
    assert not np.array_equal(pool, C.draw_long_stream(y, 100, 2, "fog", 1)[0])
    c = C.draw_clean_beside(2, "clean", 0)
    assert len(c) == 8000 and len(set(c[:5000])) == 5000 and len(set(c[5000:])) == 3000


def test_every_use_of_our_generators_has_its_own_numbers():
    a = [C.order_held_out(10000), C.order_set("clean", 0), C.order_set("gaussian_noise", 1), C.order_set("shot_noise", 1)]
    assert len({x.tobytes() for x in a}) == 4 and all(sorted(x) == list(range(10000)) for x in a)


# ---- listening to a model -----------------------------------------------------------------------
def model_and_stream(G, size=16, n=6, seed=0):
    G.torch.manual_seed(seed)
    m = source_models.make_tiny(G, 100, True).eval()
    with G.torch.no_grad():
        m.fc.weight.mul_(12)                                   # some confident outputs, so that EATA and SAR step
    return m, [G.torch.randn(size, 3, 32, 32) for _ in range(n)]


def adapt(G, name, model, stream, steps, lr=0.01):
    kw = dict(num_classes=100) if name in ("eata", "sar") else {}
    return G.TTA_METHODS[name](model, stream, steps=steps, lr=lr, **kw)


@pytest.mark.parametrize("name", ["tent", "eata", "sar", "bn"])
def test_listening_changes_nothing(G, name):
    model, x = model_and_stream(G)
    plain, un = adapt(G, name, copy.deepcopy(model), [b.clone().requires_grad_(True) for b in x], 1)
    state = G.torch.get_rng_state()
    tap = C.Tap(G, model, 100)
    beside = [b + 1 for b in x]
    m, un2 = adapt(G, name, model, tap.stream([b.clone().requires_grad_(True) for b in x], name, True, beside), 1)
    low, online, clean = tap.end()
    assert un == un2 and np.array_equal(C.adapted_vector(G, plain), C.adapted_vector(G, m))
    assert G.torch.equal(state, G.torch.get_rng_state())
    assert (un > 0) == (name != "bn") and len(online) == len(clean) == 96
    assert (low is None) == (name in ("tent", "bn"))


@pytest.mark.parametrize("name", ["tent", "eata", "sar"])
def test_online_classes_come_from_before_the_update(G, name):
    """For every batch: the classes are those of the model adapted on the batches before it, and nothing later."""
    model, x = model_and_stream(G, seed=1)
    tap, beside = C.Tap(G, model, 100), [b.flip(3) for b in x]
    adapt(G, name, model, tap.stream(x, name, True, beside), 1)
    low, online, clean = tap.end()
    empty = 0
    for b in range(len(x)):
        before = G._clone_for_tta(model)[0] if b == 0 else adapt(G, name, model, x[:b], 1)[0]
        if name == "eata" and b:                               # its penalty comes from the first batch either way
            before = adapt(G, name, model, x[:b], 1)[0]
        with G.torch.no_grad():
            out, side = before.train()(x[b]), before(beside[b])
        assert np.array_equal(out.argmax(1).numpy(), online[b * 16:(b + 1) * 16])
        assert np.array_equal(side.argmax(1).numpy(), clean[b * 16:(b + 1) * 16])
        empty += not bool((G._entropy(out.softmax(1)) < 0.4 * math.log(100)).any())
    if name != "tent":
        assert low == empty


def test_steps_without_a_reliable_image_are_counted_per_step(G):
    model, x = model_and_stream(G)
    with G.torch.no_grad():
        model.fc.weight.mul_(0)                                # every entropy is ln 100: no step is made
    tap = C.Tap(G, model, 100)
    for name in ("eata", "sar"):
        _, un = adapt(G, name, model, tap.stream(x, name), 10)
        assert tap.end()[0] == 60 and un == 0


def test_measured_accuracy_and_outputs(G, test_images):
    model, _ = model_and_stream(G)
    x, y = C.to_device(G, test_images[0][:1100], "cpu"), G.torch.tensor(test_images[1][:1100])
    want = G.acc_on(copy.deepcopy(model), x, y, train_mode=False)
    tap = C.Tap(G, model, 100)
    acc, correct, logits, pred = tap.accuracy(model, x, y, False)
    assert acc == want and correct == round(acc * 1100) == (pred == y.numpy()).sum()
    assert logits.dtype == np.float32 and logits.shape == (1100, 100) and tap.mode is None
    order = np.random.default_rng(0).permutation(1100)
    z, p = C.predict(G, model, x, order, False)
    assert np.allclose(z, logits, atol=1e-4) and (p == pred).mean() > 0.998
    m = G._clone_for_tta(model)[0]                             # batch statistics: the blocks follow the given order
    z, _ = C.predict(G, m, x, order, True)
    with G.torch.no_grad():
        assert np.array_equal(z[order[:512]], m(x[order[:512]]).numpy())


def test_cut_batches(G):
    x = G.torch.arange(10.0)[:, None]
    b = C.CutBatches(x, 4)
    assert len(b) == 3 and b[2].flatten().tolist() == [8, 9] and b[0].requires_grad
    assert not C.CutBatches(x, 4, gradient=False)[0].requires_grad


# ---- numbers of single images -------------------------------------------------------------------
def test_softmax_and_entropy(G):
    z = np.random.default_rng(0).normal(size=(50, 100)).astype(np.float32) * 20
    p = C.softmax64(z)
    assert np.allclose(p, G.torch.tensor(z).double().softmax(1).numpy(), atol=1e-14)
    assert C.entropies(np.array([[1.0, 0.0], [0.5, 0.5]])).tolist() == pytest.approx([0, math.log(2)])
    z[3, 5] = np.inf
    conf, ent = C.conf_entropy(z)
    assert np.isnan(conf[3]) and np.isnan(ent[3]) and np.isfinite(np.delete(ent, 3)).all()


def test_16bit_logits():
    z = np.random.default_rng(1).normal(size=(2000, 100)).astype(np.float32) * 6 + 300
    h = C.as_float16(z)
    assert h.dtype == np.float16 and (h.max(1) == 0).all()
    assert np.abs(side_work.probabilities16(h) - C.softmax64(z)).max() < 2e-3
    assert (h.argmax(1) == z.argmax(1)).mean() > 0.995


def test_estimates_are_those_of_pub_scores():
    import pub_scores as P
    rng = np.random.default_rng(2)
    y = rng.integers(100, size=5000)
    ref = P.source_reference(C.softmax64(3 * np.eye(100)[y] + rng.normal(size=(5000, 100))), y)
    z = C.as_float16((3 * np.eye(100)[y[:2000]] + rng.normal(size=(2000, 100))).astype(np.float32))
    ref2 = json.loads(json.dumps(R.without_counts(ref)))
    e = side_work.estimates(z, ref2)
    want = P.estimates(side_work.probabilities16(z), {**ref, "class_counts": [50] * 100})
    assert set(e) == set(P.KEYS) - {"aetta"} and all(e[k] == pytest.approx(want[k], abs=1e-12) for k in e)
    assert set(ref2) == set(side_work.SOURCE_KEYS)


# ---- models and training ------------------------------------------------------------------------
def test_vgg(G):
    G.torch.manual_seed(5)
    m = source_models.build(G, "vgg16bn", 100).eval()
    norms = [x for x in m.modules() if isinstance(x, G.nn.BatchNorm2d)]
    assert len(norms) == 13 and sum(isinstance(x, G.nn.Conv2d) for x in m.modules()) == 13
    assert not any(isinstance(x, G.nn.Dropout) for x in m.modules())
    assert round(sum(p.numel() for p in m.parameters()) / 1e6, 2) == 14.77
    assert C.check_order_of_values(G, m) == 8448
    G.torch.manual_seed(5)
    whole = G.tv.models.vgg16_bn(weights=None).features.eval()
    x, shapes = G.torch.randn(2, 3, 32, 32), {}
    for n in ("stem", "layer1", "layer2", "layer3", "layer4"):
        getattr(m, n).register_forward_hook(lambda mod, i, o, n=n: shapes.update({n: tuple(o.shape[1:])}))
    with G.torch.no_grad():
        assert G.torch.equal(m(x), m.fc(whole(x).flatten(1)))
    assert shapes == {"stem": (64, 16, 16), "layer1": (128, 8, 8), "layer2": (256, 4, 4), "layer3": (512, 2, 2),
                      "layer4": (512, 1, 1)}
    r = source_models.build(G, "resnet18", 100)
    assert C.check_order_of_values(G, r) == 9600 and round(sum(p.numel() for p in r.parameters()) / 1e6, 2) == 11.22


def test_split_of_the_training_images():
    y = np.random.default_rng(0).permutation(np.repeat(np.arange(100), 500))
    held, train = T.split_training_images(y, 100)
    assert len(held) == 5000 and len(train) == 45000 and not set(held) & set(train)
    assert (np.bincount(y[held]) == 50).all() and (np.diff(held) > 0).all() and (np.diff(train) > 0).all()
    rng = np.random.default_rng(42)                            # by hand for the first two classes
    a, b = (rng.permutation(np.flatnonzero(y == c))[:50] for c in (0, 1))
    assert set(a) == set(held[y[held] == 0]) and set(b) == set(held[y[held] == 1])


def test_augmentation_against_a_loop(G):
    t = G.torch
    x = t.rand(6, 3, 32, 32)
    dy, dx = t.tensor([0, 4, 8, 1, 4, 7]), t.tensor([0, 4, 8, 5, 4, 2])
    flip = t.tensor([False, False, True, True, True, False])
    out = T.augment(t, x, dy, dx, flip)
    for i in range(6):
        big = np.zeros((3, 40, 40), np.float32)
        big[:, 4:36, 4:36] = x[i].numpy()
        want = big[:, dy[i]:dy[i] + 32, dx[i]:dx[i] + 32]
        assert np.array_equal(out[i].numpy(), want[:, :, ::-1] if flip[i] else want)
    assert t.equal(out[1], x[1])


def test_learning_rates_of_the_recipe(G):
    p = G.nn.Parameter(G.torch.zeros(1))
    model = G.nn.Module()
    model.p = p
    steps = 100 * math.ceil(45000 / 256)
    assert steps == 17600
    opt, plan = T.make_optimizer(G.torch, model, T.RECIPE, steps)
    rates, momenta = [], []
    for _ in range(steps):
        rates.append(opt.param_groups[0]["lr"])
        momenta.append(opt.param_groups[0]["momentum"])
        opt.step()
        plan.step()
    assert rates[0] == pytest.approx(0.004) and max(rates) == pytest.approx(0.1) and rates[-1] == pytest.approx(4e-7)
    assert np.argmax(rates) / steps == pytest.approx(0.3, abs=0.001)
    assert max(momenta) == pytest.approx(0.95) and min(momenta) == pytest.approx(0.85)
    assert opt.param_groups[0]["nesterov"] and opt.param_groups[0]["weight_decay"] == 5e-4


def test_training_is_repeatable_and_learns(G):
    x, y = invented_images.clean(100, True)
    x, y = x[y < 10][:1000], y[y < 10][:1000]
    st = type("S", (), {})()
    r = dict(T.RECIPE, seed=3, epochs=4, checkpoint_every=1, batch=128)
    runs = []
    for _ in range(2):
        G.set_global_seed(3)
        m = source_models.make_tiny(G, 10, True)
        epochs, kept = T.fit(G, st, m, x, y, r, "cpu", progress=lambda *_: None)
        runs.append((T.cpu_state(m), epochs, kept))
    assert all(G.torch.equal(runs[0][0][k], runs[1][0][k]) for k in runs[0][0])
    e = runs[0][1]
    assert [q["epoch"] for q in e] == [1, 2, 3, 4] and e[-1]["loss"] < e[0]["loss"] and list(runs[0][2]) == [5, 10, 15]


# ---- gradient guard, session check ----------------------------------------------------------------
def test_judge_gradients():
    same = lambda v: {"all": v, "first_weight": v, "first_bias": v}  # noqa: E731
    ok = lambda gpu, cpu: all(C.judge_gradients({**same(0.0), **gpu}, {**same(0.0), **cpu}).values())  # noqa: E731
    assert ok({"all": 0.02}, {}) and not ok({"all": 0.021}, {})
    assert ok({"all": 0.04}, {"all": 0.015}) and not ok({"all": 0.046}, {"all": 0.015})
    assert not ok({"all": 0.051}, {"all": 0.03})                 # never above 5%
    assert ok({"first_weight": 0.05}, {}) and ok({"first_bias": 0.09}, {"first_bias": 0.03})
    assert not ok({"first_bias": 0.11}, {"first_bias": 0.05}) and not ok({"all": float("nan")}, {})


def test_judge_session():
    row = lambda e, s=1.0, d=0: {"equal": e, "same_predictions": s, "difference_in_correct_images": d}  # noqa: E731
    assert R.judge_session([row(True)], True) == R.judge_session([row(True)], False) == "equal"
    assert R.judge_session([row(True), row(False, 0.999, 2)], True) == "warning"
    assert R.judge_session([row(False, 0.998)], True) == "stop" and R.judge_session([row(False, 1.0, 3)], True) == "stop"
    assert R.judge_session([row(False, 0.9, 50)], False) == "warning"


# ---- files, Drive, lock ---------------------------------------------------------------------------
def make_block(out, block, text="x", seed=0):
    names = [K.array_file("outputs", K.RESNET, seed, block)] + [K.record_file(K.RESNET, seed, block, n) for n in K.RECORD_FILES]
    for n in names:
        os.makedirs(os.path.dirname(os.path.join(out, n)), exist_ok=True)
        with open(os.path.join(out, n), "w") as f:
            f.write(json.dumps({"t": text + n}) + "\n")
    K.append_line(os.path.join(out, K.block_list_file(K.RESNET, seed)),
                  {"block": block, "files": K.describe_files(out, names), "finished_at": time.time()})
    return names


def test_unfinished_line_is_ignored_and_removed(tmp_path):
    p = str(tmp_path / "a.jsonl")
    K.append_line(p, {"block": "a"})
    with open(p, "a") as f:
        f.write('{"block": "b')
    assert K.read_lines(p) == [{"block": "a"}]
    K.append_line(p, {"block": "c"})
    assert [x["block"] for x in K.read_lines(p)] == ["a", "c"]
    with open(p, "w") as f:
        f.write('{"bl\n{"block": "c"}\n')
    with pytest.raises(SystemExit):
        K.read_lines(p)


def test_copy_cut_at_every_place(tmp_path):
    """Wherever a copy ends, Drive never names a block whose files are not all there."""
    out, lists = str(tmp_path / "a"), K.block_list_file(K.RESNET, 0)
    label = K.new_session(out)
    names = make_block(out, "fog_s1") + make_block(out, "fog_s5")
    for cut in range(20):
        drive = str(tmp_path / f"drive{cut}")
        os.makedirs(drive)
        try:
            D.sync(out, drive, label, max_copies=cut)
            whole = True
        except InterruptedError:
            whole = False
        lines = K.finished(drive, lists)
        assert all(D.has_size(drive, r, v["size"]) for x in lines.values() for r, v in x["files"].items())
        other = str(tmp_path / f"b{cut}")
        n, broken = D.restore(other, drive)
        assert set(K.finished(other, lists)) == set(lines) and not broken
        D.sync(out, drive, label)                             # the next copy completes it
        assert set(K.finished(drive, lists)) == {"fog_s1", "fog_s5"}
        if whole:
            break
    assert whole and cut == len(names) + 2
    assert D.sync(out, drive, label) == 0                     # nothing is copied twice


def test_a_damaged_block_on_drive_is_computed_again(tmp_path):
    out, drive, other = (str(tmp_path / x) for x in ("a", "results_A", "b"))
    os.makedirs(drive)
    label, lists = K.new_session(out), K.block_list_file(K.RESNET, 0)
    names = make_block(out, "fog_s1")
    D.sync(out, drive, label)
    with open(os.path.join(drive, names[0]), "w") as f:
        f.write("cut")
    n, broken = D.restore(other, drive)
    assert broken and not K.finished(other, lists)
    make_block(other, "fog_s1", "new")                        # computed again: the last line counts
    D.sync(other, drive, label)
    third = str(tmp_path / "c")
    assert D.restore(third, drive)[1] == [] and K.finished(third, lists) == K.finished(other, lists)
    line = K.finished(third, lists)["fog_s1"]
    assert not os.path.exists(os.path.join(third, names[0]))  # arrays stay on Drive until they are needed
    assert os.path.exists(D.fetch(third, str(tmp_path), names[0], line["files"][names[0]]))
    with pytest.raises(SystemExit):
        D.fetch(third, str(tmp_path), names[0], {"sha256": "0"})


def test_other_files_in_the_results_folder_are_left_alone(tmp_path):
    out, place, other = (str(tmp_path / x) for x in ("a", "results_A", "b"))
    label = K.new_session(out)
    K.write_json(K.settings_path(out), {"a": 1})
    K.write_json(os.path.join(out, "data", "big.json"), {})
    K.write_json(os.path.join(out, "models", "x.json"), {})       # shared files never go into a results folder
    K.write_json(os.path.join(place, "notes", "mine.json"), {})
    assert D.sync(out, place, label) == 1 and D.restore(other, place)[0] == 1
    assert set(os.listdir(other)) == {"run_settings.json", "locks"}


# ---- the shared folder ----------------------------------------------------------------------------
def make_shared(out):
    """Small files with the names of the real ones."""
    names = [f"models/{m}{e}" for m in K.MODELS for e in (".pt", "_checkpoints.pt", "_training.json")]
    names += [f"{k}/{m}/fog_s1.npz" for m in K.MODELS for k in ("frozen", "frozen_large")]
    names += ["reference/draws_seed0.json", "models/source_split.npz"]
    for n in names:
        K.write_json(os.path.join(out, n), {"file": n})
    return names


def test_shared_folder_is_written_once_and_checked(tmp_path):
    root, a, b = (str(tmp_path / x) for x in ("drive", "a", "b"))
    place = K.results_folder(root, "A")
    os.makedirs(place)
    label, names, raw = D.open_session(a, place), make_shared(a), K.make_settings("cifar100c")
    with pytest.raises(OSError, match="not connected"):             # no marker: this may be an empty folder of the machine
        D.publish(a, root, place, label)
    D.mark_drive(root)
    assert D.fetch_shared(b, root, [K.RESNET]) is None              # session B waits
    assert D.publish(a, root, place, label) == len(names) == D.publish(a, root, place, label) + len(names)
    assert os.path.exists(os.path.join(root, "models", "frozen", K.VGG, "fog_s1.npz"))
    assert D.fetch_shared(b, root, [K.RESNET]) is None              # still no READY.json
    ready = D.write_ready(a, root, place, label, raw)
    assert set(ready["files"]) == set(names) and set(os.listdir(root)) == {"models", "results_A", D.MARKER}
    with pytest.raises(SystemExit, match="never written again"):
        D.publish(a, root, place, label)
    # one file has not arrived yet, one is damaged
    hidden, bad = (os.path.join(root, "models", x) for x in ("source_split.npz", f"{K.RESNET}_training.json"))
    os.rename(hidden, hidden + "_later")
    with open(bad) as f:
        good = f.read()
    with open(bad, "w") as f:
        f.write(good.replace("file", "life"))
    assert set(D.fetch_shared(b, root, [K.RESNET])) == {"models/source_split.npz", f"models/{K.RESNET}_training.json"}
    os.rename(hidden + "_later", hidden)
    with open(bad, "w") as f:
        f.write(good)
    assert D.fetch_shared(b, root, [K.RESNET]) == []
    got = {r for r in D._files(b) if K.is_shared(r)} - {K.READY}
    assert got == {n for n in names if K.VGG not in n and "checkpoints" not in n}
    K.write_json(os.path.join(b, "reference/draws_seed0.json"), {"file": "damaged on this machine"})
    assert D.fetch_shared(b, root, [K.RESNET]) == [] and K.read_json(os.path.join(b, "reference/draws_seed0.json"))["file"].startswith("ref")


def test_an_interrupted_session_a_goes_on(tmp_path):
    root, a, b = (str(tmp_path / x) for x in ("drive", "a", "b"))
    place = K.results_folder(root, "A")
    os.makedirs(place)
    D.mark_drive(root)
    names, label = make_shared(a), D.open_session(a, place)
    D.publish(a, root, place, label)
    D.close_session(place, label)
    label = D.open_session(b, place)                              # another machine, before READY.json
    assert D.restore_unfinished_shared(b, root) == len(names)
    assert set(D.shared_files(b)) == set(names) and D.publish(b, root, place, label) == 0


def test_files_of_another_session_are_found_but_not_taken_over(tmp_path):
    root, a, b = (str(tmp_path / x) for x in ("drive", "a", "b"))
    pa, pb = K.results_folder(root, "A"), K.results_folder(root, "B")
    os.makedirs(pa), os.makedirs(pb)
    K.write_json(K.settings_path(b), K.make_settings("cifar100c", blocks=["fog_s1", "fog_s5"]))
    st, job = K.Settings(b), ("R1", K.RESNET, 0)
    assert D.job_source(b, root, job, st) == (None, {})
    names = make_block(a, "fog_s1")
    D.sync(a, pa, D.open_session(a, pa))
    folder, lines = D.job_source(b, root, job, st)
    assert folder == pa and set(lines) == {"fog_s1"}
    path = D.fetch_from(b, root, folder, names[0], lines["fog_s1"]["files"])
    assert "from_other_sessions" in path and K.sha256(path) == lines["fog_s1"]["files"][names[0]]["sha256"]
    label = D.open_session(b, pb)
    D.sync(b, pb, label)
    assert not os.path.exists(os.path.join(pb, "outputs")) and K.units_done(b, job, st) == 0


def test_session_lock(tmp_path):
    a, b, drive = (str(tmp_path / x) for x in ("a", "b", "drive"))
    os.makedirs(drive)
    first = D.open_session(a, drive)
    with pytest.raises(D.SessionLost):
        D.open_session(b, drive)
    assert D.open_session(a, drive) != first                  # the same machine may start again at once
    first = K.session_label(a)
    lock = os.path.join(drive, D.LOCK_FILE)
    K.write_json(lock, {**K.read_json(lock), "last_sign": time.time() - 16 * 60})
    second = D.open_session(b, drive)
    D.still_mine(drive, second)
    with pytest.raises(D.SessionLost):
        D.still_mine(drive, first)
    D.close_session(drive, second)
    assert not os.path.exists(lock) and D.open_session(a, drive)


def test_space_message(tmp_path):
    with pytest.raises(D.DriveFull, match="Empty the trash of Google Drive, then choose Run all again."):
        D.space_left(str(tmp_path), 1e18)


# ---- a small run in the format of the plan --------------------------------------------------------
TEST = {"tiny_net": True, "blocks": ["gaussian_noise_s1", "fog_s5"], "conditions": [0, 5, 8, 20], "seeds": [0],
        "aetta_passes": 2, "training": {"epochs": 20, "checkpoint_every": 1, "training_images": 4000},
        "long_images": 160, "long_streams": ["fog_s5", "clean_s0"]}


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("run"))
    K.fix_settings(out, K.make_settings("invented100", save_logits=True, aetta_in_grid=True, **TEST))
    here = os.path.dirname(os.path.abspath(__file__))

    def go(script, *args):
        r = subprocess.run([sys.executable, "-B", os.path.join(here, script), *args, "--data-root", out, "--out", out,
                            "--device", "cpu", "--threads", "4"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    m = ("--model", K.RESNET)
    go("train_source.py", "train", *m)
    go("train_source.py", "source", *m)
    go("train_source.py", "draws")
    text = go("run_cells.py", "cells", *m, "--seed", "0")
    for part in ("R1p", "R1a", "R3", "R5", "R5p", "R5x", "R6"):
        text += go("run_extras.py", "--part", part, *m, "--seed", "0")
    return out, text


def shapes(path, **want):
    a = C.load_arrays(path)
    assert set(a) == set(want), set(a) ^ set(want)
    for k, (kind, shape) in want.items():
        assert a[k].shape == shape and (a[k].dtype.kind == "U" if kind == "text" else a[k].dtype == kind), (k, a[k].dtype, a[k].shape)
    return a


def test_source_files(small_run):
    out, _ = small_run
    u, f, h = np.uint8, np.float32, np.float16
    a = shapes(f"{out}/models/{K.RESNET}_source.npz", pred=(u, (5000,)), conf=(f, (5000,)), entropy=(f, (5000,)),
               logits=(f, (5000, 100)), class_mean=(f, (100, 512)), global_mean=(f, (512,)))
    b = shapes(f"{out}/models/{K.RESNET}_checkpoint_pred.npz", epoch=(u, (20,)), clean_pred=(u, (20, 5000)))
    assert b["epoch"].tolist() == list(range(5, 101, 5)) and np.array_equal(b["clean_pred"][-1], a["pred"])
    s = shapes(f"{out}/models/source_split.npz", held_out=(np.uint16, (5000,)), y_held_out=(u, (5000,)), train=(np.uint16, (45000,)))
    for name in ("fog_s5", "clean_s0"):
        c = shapes(f"{out}/frozen/{K.RESNET}/{name}.npz", pred=(u, (10000,)), conf=(f, (10000,)), entropy=(f, (10000,)),
                   epoch=(u, (20,)), checkpoint_pred=(u, (20, 10000)))
        d = shapes(f"{out}/frozen_large/{K.RESNET}/{name}.npz", logits=(h, (10000, 100)), embedding=(h, (10000, 512)))
        assert np.array_equal(c["checkpoint_pred"][-1], c["pred"]) and (d["logits"].argmax(1) == c["pred"]).mean() > 0.99
    log = K.read_json(f"{out}/models/{K.RESNET}_training.json")
    assert (a["pred"] == s["y_held_out"]).mean() == pytest.approx(log["held_out_accuracy"])
    assert log["sha256"] == K.sha256(f"{out}/models/{K.RESNET}.pt") and log["attempt"] == 1 and len(log["epochs"]) == 20


def test_block_files(small_run):
    out, text = small_run
    u, f, h, w, n = np.uint8, np.float32, np.float16, np.uint16, 4
    base = f"{K.RESNET}/seed0/fog_s5.npz"
    a = shapes(f"{out}/outputs/{base}", condition=("text", (n,)), method=("text", (3,)), pool=(w, (n, 2000)), y=(u, (n, 2000)),
               stream=(w, (n, 800)), stream_len=(w, (n,)), f0_pred=(u, (n, 2000)), f0_conf=(f, (n, 2000)),
               f0_entropy=(h, (n, 2000)), fa_pred=(u, (n, 3, 2000)), fa_conf=(f, (n, 3, 2000)), fa_entropy=(h, (n, 3, 2000)),
               clean_pred=(u, (n, 3, 5000)), block_pred=(u, (n, 3, 10000)))
    z = shapes(f"{out}/outputs_large/{base}", logits=(h, (n, 3, 2000, 100)))["logits"]
    shapes(f"{out}/weights/{base}", bn=(f, (n, 3, 176)))
    assert a["stream_len"].tolist() == [800, 800, 64, 32] and (a["stream"][2, 64:] == 65535).all()
    assert (z.argmax(-1) == a["fa_pred"]).mean() > 0.99
    y = C.load_arrays(f"{out}/reference/test_labels.npz")["y"]
    frozen = C.load_arrays(f"{out}/frozen/{K.RESNET}/fog_s5.npz")
    assert np.array_equal(y[a["pool"]], a["y"]) and (frozen["pred"][a["pool"]] == a["f0_pred"]).mean() >= 0.999
    folder = f"{out}/records/{K.RESNET}/seed0/blocks/fog_s5/"
    cells = K.read_lines(folder + "cells.jsonl")
    assert [(c["condition"], c["method"]) for c in cells] == K.cell_names(list(a["condition"])) and len(cells) == 12
    for c in cells:
        i = list(a["condition"]).index(c["condition"])
        pred = a["fa_pred"][i, K.ADAPTERS.index(c["method"])]
        assert c["ka"] == (pred == a["y"][i]).sum() == round(c["a_adapted"] * 2000)
        assert c["k0"] == (a["f0_pred"][i] == a["y"][i]).sum() and c["B"] == c["a_adapted"] - c["a0"]
        assert len(c["Z"]) == 11 and c["draw_sha"] == K.read_json(f"{out}/reference/draws_seed0.json")[c["condition"]]
        assert c["poem"] is None
        assert (c["steps_without_a_reliable_image"] is not None) == (c["method"] in ("eata", "sar"))
        assert set(c["src"]) == set(side_work.SOURCE_KEYS)
        held = (a["clean_pred"][i, K.ADAPTERS.index(c["method"])]
                == C.load_arrays(f"{out}/models/source_split.npz")["y_held_out"]).mean()
        assert c["src"]["acc"] == pytest.approx(held)
    est, mor = K.read_lines(folder + "estimates.jsonl"), K.read_lines(folder + "morpheus.jsonl")
    import morpheus_features
    import pub_scores
    assert len(est) == 16 and len(mor) == 8
    assert all(set(e) == {"condition", "method", "aetta_random_seed", *pub_scores.KEYS} for e in est)
    assert all(set(m) == {"condition", "set", "n", "k", "classes_with_one_image", *morpheus_features.NAMES} for m in mor)
    assert [m["n"] for m in mor] == [800, 2000, 800, 2000, 64, 2000, 32, 2000]
    conf = {(e["condition"], e["method"]): e["ac"] for e in est}
    assert conf[a["condition"][0], "frozen"] == pytest.approx(a["f0_conf"][0].mean(), abs=1e-3)
    assert conf[a["condition"][0], "sar"] == pytest.approx(a["fa_conf"][0, 2].mean(), abs=1e-3)


def test_rebuilt_model_gives_the_same_classes(small_run, G):
    out, _ = small_run
    st = K.Settings(out)
    model = C.load_model(G, st, out, K.RESNET, "cpu")
    a = C.load_arrays(f"{out}/outputs/{K.RESNET}/seed0/fog_s5.npz")
    bn = C.load_arrays(f"{out}/weights/{K.RESNET}/seed0/fog_s5.npz")["bn"]
    x = C.to_device(G, invented_images.corrupted(100, K.type_number("fog"), 5)[0], "cpu")
    G.torch.set_num_threads(4)
    for i in (0, 3):
        for j in range(3):
            _, p = C.predict(G, C.rebuild(G, model, bn[i, j]), x[a["pool"][i].astype(int)], np.arange(2000), True)
            assert np.array_equal(p, a["fa_pred"][i, j])


def test_poem_on_the_grid(small_run):
    out, _ = small_run
    u, f, h, n = np.uint8, np.float32, np.float16, 4
    base = f"{out}/extras/poem_grid/{K.RESNET}/seed0/fog_s5"
    a = shapes(base + ".npz", condition=("text", (n,)), fa_pred=(u, (n, 2000)), fa_conf=(f, (n, 2000)), fa_entropy=(h, (n, 2000)),
               poem_u=(f, (n, 800)), poem_eps=(f, (n, 800)), poem_logwealth=(f, (n, 800)), basic_pred=(u, (2, 2000)),
               bn=(f, (n, 176)), basic_bn=(f, (2, 176)))
    grid, rows = C.load_arrays(f"{out}/outputs/{K.RESNET}/seed0/fog_s5.npz"), K.read_lines(base + ".jsonl")
    assert np.array_equal(a["condition"], grid["condition"])
    assert [(r["condition"], r["method"]) for r in rows] == K.poem_names(list(a["condition"])) and len(rows) == 6
    assert np.isnan(a["poem_eps"][3, 32:]).all() and np.isfinite(a["poem_eps"][3, :32]).all()
    cells = {r["condition"]: r for r in K.read_lines(f"{out}/records/{K.RESNET}/seed0/blocks/fog_s5/cells.jsonl")}
    for k, r in enumerate(rows):
        i = list(a["condition"]).index(r["condition"])
        pred = a["fa_pred"][i] if r["method"] == "poem" else a["basic_pred"][k - n]
        assert r["ka"] == (pred == grid["y"][i]).sum() and r["k0"] == cells[r["condition"]]["k0"]
        assert set(r) == set(cells[r["condition"]]) and r["src"] is None and r["draw_sha"] == cells[r["condition"]]["draw_sha"]
        assert r["poem"]["loss"] == ("full" if r["method"] == "poem" else "basic") and len(r["Z"]) == 11
        assert r["poem"]["steps"] + r["poem"]["skipped_steps"] == (4 if K.is_large(r["condition"]) else 0)
        assert r["Z"][10] == 0 or r["poem"]["steps"] > 0


def test_aetta_from_the_stored_weights_is_that_of_the_grid(small_run):
    out, _ = small_run
    for block in TEST["blocks"]:
        rows = K.read_lines(f"{out}/extras/aetta/{K.RESNET}/seed0/{block}.jsonl")
        grid = K.read_lines(f"{out}/records/{K.RESNET}/seed0/blocks/{block}/estimates.jsonl")
        keys = ("condition", "method", "aetta", "aetta_random_seed")
        assert [[r[k] for k in keys] for r in rows] == [[r[k] for k in keys] for r in grid] and len(rows) == 16
        assert all(set(r) == {*keys, "session"} and 0 <= r["aetta"] <= 1 for r in rows)
    label = K.session_label(out)
    rep = K.read_json(f"{out}/reports/rebuild_R1a_{K.RESNET}_seed0_{label}.json")
    assert all(b["same_predictions"] == 1.0 and b["difference_in_correct_images"] == 0 for b in rep["blocks"].values())


def test_rule_for_rebuilt_models():
    import run_extras
    ok = run_extras.judge_rebuilt
    assert ok(1.0, 0, True) and not ok(0.9995, 0, True) and ok(0.999, 2, False) and not ok(0.9985, 0, False) and not ok(1.0, 3, False)


def test_extra_files(small_run):
    out, _ = small_run
    u, f, h, w = np.uint8, np.float32, np.float16, np.uint16
    e = f"{out}/extras"
    shapes(f"{e}/clean_streams/{K.RESNET}/seed0.npz", condition=("text", (4,)), method=("text", (3,)), pool=(w, (4, 2000)),
           stream=(w, (4, 800)), stream_len=(w, (4,)), clean_pred=(u, (4, 3, 5000)), bn=(f, (4, 3, 176)))
    rows = K.read_lines(f"{e}/clean_streams/{K.RESNET}/seed0.jsonl")
    assert len(rows) == 12 and rows[0]["condition"] == "clean|s0|large_iid|iid|mild|r0" and rows[0]["src"] is None
    y = C.load_arrays(f"{out}/reference/test_labels.npz")["y"]
    y_held = C.load_arrays(f"{out}/models/source_split.npz")["y_held_out"]
    for group, n in (("main", 6), ("rates_poem", 10), ("rates_other", 15), ("batch4", 6)):
        base = f"{e}/long_streams/{K.RESNET}/fog_s5_seed0_{group}"
        want = dict(method=("text", (n,)), lr=(np.float64, (n,)), pool=(w, (2000,)), stream=(w, (160,)), clean_index=(w, (160,)),
                    f0_pred=(u, (2000,)), f0_online_pred=(u, (160,)), fa_pred=(u, (n, 2000)), online_pred=(u, (n, 160)),
                    clean_online_pred=(u, (n, 160)))
        if not group.startswith("rates"):
            want.update(poem_eps=(f, (2, 160)), poem_logwealth=(f, (2, 160)))
        a, rows = shapes(base + ".npz", **want), K.read_lines(base + ".jsonl")
        assert [r["method"] for r in rows] == list(a["method"]) and len(rows) == n
        for i, r in enumerate(rows):
            assert r["online_ka"] == (a["online_pred"][i] == y[a["stream"]]).sum()
            assert r["online_k0"] == (a["f0_online_pred"] == y[a["stream"]]).sum()
            assert r["clean_ka"] == (a["clean_online_pred"][i] == y_held[a["clean_index"]]).sum()
            assert r["ka"] == (a["fa_pred"][i] == y[a["pool"]]).sum()
            assert (r["lr"] is None) == (r["method"] == "bn") == bool(np.isnan(a["lr"][i]))
            assert r["method"] != "bn" or r["update_norm"] == 0
    line = K.read_lines(f"{e}/long_streams/{K.RESNET}/clean_s0_seed0_morpheus.jsonl")
    assert len(line) == 1 and (line[0]["set"], line[0]["type"], line[0]["n"]) == ("long_stream", "clean", 160)
    shapes(f"{e}/poem_replay/{K.RESNET}/seed0/fog_s5.npz", condition=("text", (4,)), fa_pred=(u, (4, 2000)),
           fa_conf=(f, (4, 2000)), fa_entropy=(h, (4, 2000)))
    rows = K.read_lines(f"{e}/poem_replay/{K.RESNET}/seed0/fog_s5.jsonl")
    assert [len(r["eps_by_pass"]) for r in rows] == [10, 10, 10, 10] and rows[0]["method"] == "poem_replay"
    assert [r["poem"]["steps"] + r["poem"]["skipped_steps"] for r in rows] == [40, 40, 34, 28]
    assert len(K.finished(out, K.EXTRAS_LIST)) == 2 + 2 + 1 + 2 + 2 + 2 + 2 + 2


def test_manifest_and_finish(small_run, tmp_path):
    """Session A made R1 seed 0 and its extras; everything else must be named as missing."""
    out, _ = small_run
    man = K.read_json(f"{out}/records/{K.RESNET}/seed0/manifest.json")
    assert man["fixed"]["sha256"]["generator"] == K.GENERATOR_SHA256 and man["sessions"][0]["blocks"] == TEST["blocks"]
    assert man["src_f0"]["n"] == 5000 and man["fixed"]["save_logits"] is True and man["fixed"]["aetta_passes"] == 2
    for line in K.finished(out, K.block_list_file(K.RESNET, 0)).values():
        assert line["cells"] == 12 and len(line["files"]) == 6
        assert all(K.sha256(os.path.join(out, r)) == v["sha256"] for r, v in line["files"].items())
    root, work = str(tmp_path / "drive"), str(tmp_path / "work")
    place = K.results_folder(root, "A")
    os.makedirs(place)
    with pytest.raises(OSError, match="not connected"):
        Z.finish(root, work)
    D.mark_drive(root)
    with pytest.raises(SystemExit, match="nothing to pack"):
        Z.finish(root, work)
    label = K.session_label(out)
    D.sign(place, label)
    D.publish(out, root, place, label)
    D.write_ready(out, root, place, label, K.read_json(K.settings_path(out)))
    D.sync(out, place, label)
    manifest, path = Z.finish(root, work)
    state = {e["job"]: e["status"] for e in manifest["jobs"]}
    done = {f"{p}_{K.RESNET}_seed0" for p in ("R1", "R1p", "R1a", "R3", "R5", "R5p", "R5x", "R6")}
    assert {j for j, x in state.items() if x == "COMPLETE"} == done and {x for j, x in state.items() if j not in done} == {"NOT_RUN"}
    assert manifest["status"]["R1"] == "COMPLETE" and manifest["status"]["R3"] == "INCOMPLETE" and manifest["status"]["R2"] == "NOT_RUN"
    assert set(manifest["status"]) == set(K.PARTS) and manifest["settings"]["benchmark"] == "invented100"
    import zipfile
    with zipfile.ZipFile(path) as z:
        names, folder = set(z.namelist()), f"records/{K.RESNET}/seed0"
        joined = b"".join(open(f"{out}/{K.record_file(K.RESNET, 0, b, 'cells.jsonl')}", "rb").read() for b in TEST["blocks"])
        assert z.read(folder + "/cells.jsonl") == joined and len(z.read(folder + "/blocks.jsonl").splitlines()) == 2
        assert len(z.read(K.EXTRAS_LIST).splitlines()) == 15 and "PLAN.md" in names and "reference/draws_seed0.json" in names
        assert "sessions/A/run_settings.json" in names and not any(n.endswith(".pt") or n.startswith("outputs") for n in names)
        assert f"models/{K.RESNET}_training.json" in names and f"extras/aetta/{K.RESNET}/seed0/fog_s5.jsonl" in names
    pred = os.path.join(root, Z.predictions_zip(K.RESNET))
    assert manifest["prediction_zips"] == {Z.predictions_zip(K.RESNET): K.sha256(pred), Z.predictions_zip(K.VGG): None}
    with zipfile.ZipFile(pred) as z:
        names = set(z.namelist())
        assert {f"models/{K.RESNET}.pt", f"frozen/{K.RESNET}/clean_s0.npz", f"outputs/{K.RESNET}/seed0/fog_s5.npz",
                f"extras/poem_grid/{K.RESNET}/seed0/fog_s5.npz"} <= names and not any(n.startswith("weights") for n in names)
    # a damaged record on Drive: the job is no longer complete, nothing of it is packed
    rel = K.record_file(K.RESNET, 0, "fog_s5", "cells.jsonl")
    with open(os.path.join(place, rel), "a") as f:
        f.write("{}\n")
    manifest, path = Z.finish(root, str(tmp_path / "work2"), predictions=False)
    assert manifest["status"]["R1"] == "INCOMPLETE" and manifest["status"]["R1p"] == "COMPLETE"
    with zipfile.ZipFile(path) as z:
        assert not any(n.startswith("records/") for n in z.namelist())
    assert not os.path.exists(os.path.join(root, Z.FINISH_LOCK))
    K.write_json(os.path.join(root, Z.FINISH_LOCK), {"id": "x", "started_at": time.time()})
    with pytest.raises(SystemExit, match="Another machine is packing"):
        Z.finish(root, work)


def test_two_sessions_are_never_mixed(tmp_path):
    """A job begun twice: the folder with more finished units counts, as a whole."""
    root = str(tmp_path / "drive")
    for x, blocks in (("A", ["fog_s1"]), ("C", ["fog_s1", "fog_s5"])):
        out = str(tmp_path / x)
        K.fix_settings(out, K.make_settings("cifar100c", blocks=["fog_s1", "fog_s5", "snow_s1"]))
        for b in blocks:
            make_block(out, b, text=x)
        os.makedirs(K.results_folder(root, x))
        D.sync(out, K.results_folder(root, x), D.open_session(out, K.results_folder(root, x)))
    s = Z.Sessions(root, str(tmp_path / "work"))
    units, letter, lines = s.state(("R1", K.RESNET, 0))
    assert len(units) == 3 and letter == "C" and set(lines) == {"fog_s1", "fog_s5"}
    e, got = Z.job_report(s, ("R1", K.RESNET, 0), True)
    assert (e["status"], e["units"], got) == ("INCOMPLETE", 2, None)


def test_no_outcome_is_shown(small_run):
    _, text = small_run
    assert not any(word in text.lower() for word in ("accuracy", "benefit", "correct", "estimate", "entropy"))


def test_expected_hours(tmp_path):
    K.write_json(K.settings_path(tmp_path), K.make_settings("cifar100c"))
    st = K.Settings(tmp_path)
    grid = {f"{b}|{s}": {"seconds": 1.0, "by_method": {m: [0.1, 0.1] for m in K.ADAPTERS}} for b in K.BATCHES for s in K.STRENGTHS}
    t = {"grid": grid, "processor_seconds_per_block": 2.0, "saving_seconds_per_block": 3.0, "images_per_second": 1e15,
         "replay_step": {b: 0.01 for b in K.BATCHES}, "poem_cell": {b: 0.5 for b in K.BATCHES}, "aetta_seconds": 0.25,
         "long_step": {f"{m}|{s}": 0.001 for m in K.MAIN_RUNS for s in (16, 4)},
         "long_start": {f"{m}|{s}": 0.0 for m in K.MAIN_RUNS for s in (16, 4)}}
    e = lambda part, seed=1, model=K.RESNET: time_test.expected_seconds((part, model, seed), t, st)  # noqa: E731
    assert e("R1") == e("R7", 3, K.VGG) == 30 * 32 and e("R1p") == pytest.approx(30 * 40 * 0.5) and e("R1a") == pytest.approx(30 * 32)
    assert e("R3") == pytest.approx(9.6) and e("R5") == pytest.approx(31 * 6 * 0.5) and e("R6") == pytest.approx(30 * (16 * 0.4 + 16 * 2))
    assert e("R5p") == pytest.approx(31 * 10 * 0.5) and e("R5x") == pytest.approx(31 * 15 * 0.5) and e("R5x", 0) == pytest.approx(31 * 15 * 0.5 + 31 * 6 * 2)


def test_comparison_of_the_self_test(tmp_path):
    a, b = {"seconds": 1, "Z": [float("nan")]}, {"seconds": 2, "Z": [float("nan")]}
    assert self_test.same_records([a], [b]) and not self_test.same_records([a], [{**b, "Z": [0.0]}])
    x, y = str(tmp_path / "x.npz"), str(tmp_path / "y.npz")
    C.save_arrays(x, v=np.array([1.0, np.nan]))
    C.save_arrays(y, v=np.array([1.0, np.nan]))
    assert self_test.same_arrays(x, y)
    C.save_arrays(y, v=np.array([1.0 + 1e-16 * 3, np.nan]))
    assert not self_test.same_arrays(x, y)
    with pytest.raises(TypeError):
        C.save_arrays(x, v=np.array([None]))


# ---- choices in the first cell; the archives on Drive ----------------------------------------------
def test_chosen_jobs(tmp_path):
    import argparse
    import launch_all as L
    a = lambda letter, *jobs: argparse.Namespace(session=letter, jobs=list(jobs), out=str(tmp_path))  # noqa: E731
    K.write_json(K.settings_path(tmp_path), K.make_settings("cifar100c"))
    st = K.Settings(tmp_path)
    assert L.chosen(a("A"), st) == K.SESSION_JOBS["A"] and L.models_of(a("B"), st) == [K.RESNET]
    assert L.models_of(a("C"), st) == [K.RESNET, K.VGG] and L.models_of(a("D"), st) == [K.VGG]
    assert L.chosen(a("C", "R2", f"R5x_{K.RESNET}_seed1"), st) == [("R2", K.VGG, 0), ("R5x", K.RESNET, 1)]
    with pytest.raises(SystemExit, match="not a job of session B"):
        L.chosen(a("B", "R2"), st)                             # a run part means the own list only
    with pytest.raises(SystemExit, match="not a job of session B"):
        L.chosen(a("B", "R1_resnet18_s201_seed9"), st)
    assert L.chosen(a("A", "R1", f"R1_{K.RESNET}_seed4"), st) == [("R1", K.RESNET, s) for s in (0, 1, 4)]   # C did not start
    K.write_json(str(tmp_path / K.READY), {"failed_models": [K.VGG]})
    assert L.chosen(a("D"), st) == [] and L.models_of(a("C"), st) == [K.RESNET]
    with pytest.raises(SystemExit, match="nothing to do"):
        L.nothing_left(a("D"), st)
    os.remove(tmp_path / K.READY)
    K.write_json(K.settings_path(tmp_path), K.make_settings("cifar100c", aetta_in_grid=True))
    assert not {j[0] for j in L.chosen(a("A"), K.Settings(tmp_path))} & set(K.AETTA_PARTS)


def test_archives_for_the_other_sessions(tmp_path):
    import tarfile
    import check_data as X
    src = tmp_path / "CIFAR-100-C"
    src.mkdir()
    for n in ("fog.npy", "labels.npy", "README.txt"):
        (src / n).write_text(n)
    with tarfile.open(tmp_path / "x.tar", "w") as t:
        t.add(src, arcname="CIFAR-100-C")
    X.unpack(str(tmp_path / "x.tar"), str(tmp_path / "out"), ["fog.npy", "labels.npy"])
    assert sorted(os.listdir(tmp_path / "out")) == ["fog.npy", "labels.npy"]
    X.keep_copy(str(tmp_path / "x.tar"), str(tmp_path / "data"))
    assert os.path.getsize(tmp_path / "data" / "x.tar") == os.path.getsize(tmp_path / "x.tar")
    with open(tmp_path / "data" / "x.tar", "ab") as f:         # an upload of another size is replaced
        f.write(b"more")
    X.keep_copy(str(tmp_path / "x.tar"), str(tmp_path / "data"))
    assert os.path.getsize(tmp_path / "data" / "x.tar") == os.path.getsize(tmp_path / "x.tar")
    (tmp_path / "a_file").write_text("")
    with pytest.raises(SystemExit, match="could not be stored on Drive"):
        X.keep_copy(str(tmp_path / "x.tar"), str(tmp_path / "a_file" / "data"))
    assert len(X.fixed_hashes()) == 19


# ---- what goes wrong at night ------------------------------------------------------------------------
def runner(tmp_path, monkeypatch, letter="A", **test):
    """A launcher whose jobs are not real: each start writes one finished block, or fails as told."""
    import argparse
    import launch_all as L
    out, root = str(tmp_path / "machine"), str(tmp_path / "drive")
    K.fix_settings(out, K.make_settings("invented100", blocks=["fog_s1", "fog_s5"], seeds=[0], **test))
    os.makedirs(K.results_folder(root, letter))
    D.mark_drive(root)
    a = argparse.Namespace(session=letter, jobs=[f"R1_{K.RESNET}_seed0"], out=out, drive=root, data_root=out, device="cpu",
                           threads=1, data_on_drive=None, work=None, pack=False, predictions=True)
    D.open_session(out, K.results_folder(root, letter))
    return L, a, L.Runner(a), K.Settings(out)


def test_drive_away_does_not_stop_the_jobs(tmp_path, monkeypatch):
    L, a, r, st = runner(tmp_path, monkeypatch)
    calls = {"sync": 0, "jobs": 0}

    def sync(*q, **k):
        calls["sync"] += 1
        raise OSError("Transport endpoint is not connected")

    def once(name, script, args):
        block = st.block_list()[calls["jobs"]]
        calls["jobs"] += 1
        make_block(a.out, block)
        r.copy()
        return 0 if calls["jobs"] == 2 else 1                  # an error after the first block: started again
    monkeypatch.setattr(D, "sync", sync)
    monkeypatch.setattr(D, "space_left", sync)
    monkeypatch.setattr(r, "once", once)
    assert L.do_jobs(a, r, st) == [] and calls["jobs"] == 2 and calls["sync"] >= 4 and "Transport" in r.drive_error
    with pytest.raises(L.Stop, match="Google Drive cannot be written"):
        r.copy(must_work=True)
    assert L.may_start_again({"state": "stopped", "message": "Google Drive cannot be written: x"})
    assert L.may_start_again({"state": "running"}) and L.may_start_again({"state": "stopped", "message": "OSError: x"})
    assert not L.may_start_again({"state": "stopped", "message": R.NOT_REPEATED})
    assert not L.may_start_again({"state": "unfinished", "message": "Not finished"})


def test_a_failed_job_gets_one_more_try(tmp_path, monkeypatch):
    L, a, r, st = runner(tmp_path, monkeypatch)
    n = [0]

    def once(name, script, args):
        n[0] += 1
        if n[0] <= 3:
            return 1
        for b in st.block_list():
            make_block(a.out, b)
        return 0
    monkeypatch.setattr(r, "once", once)
    assert L.do_jobs(a, r, st) == [] and n[0] == 4 and r.failed == {}
    n[0] = -100                                                 # always an error: it ends after 2 x 3 starts
    import shutil
    shutil.rmtree(os.path.join(a.out, "records"))
    assert L.do_jobs(a, r, st) == [("R1", K.RESNET, 0)] and n[0] == -94


def test_drive_almost_full(tmp_path, monkeypatch):
    L, a, r, st = runner(tmp_path, monkeypatch)
    monkeypatch.setattr(K, "free_bytes", lambda f: 3e9)
    L.look_at_drive(a, r)
    assert "Only 3.0 GB" in r.space
    monkeypatch.setattr(K, "free_bytes", lambda f: 5e8)
    with pytest.raises(L.Stop):
        L.look_at_drive(a, r)


def test_a_lost_connection_to_drive_is_noticed(tmp_path, monkeypatch):
    """/content/drive is an empty ordinary folder: nothing is written into it."""
    L, a, r, st = runner(tmp_path, monkeypatch)
    make_block(a.out, "fog_s1")
    import shutil
    shutil.rmtree(a.drive)
    assert r.copy() == 0 and D.NOT_CONNECTED in r.drive_error and not os.path.exists(a.drive)
    os.makedirs(a.drive)
    assert r.copy() == 0 and os.listdir(a.drive) == []


def shared_steps(tmp_path, monkeypatch, fail):
    L, a, r, st = runner(tmp_path, monkeypatch)
    starts = []

    def once(name, script, args):
        starts.append(name)
        if name in fail:
            return 1
        m = args[args.index("--model") + 1] if "--model" in args else None
        if args[0] == "train":
            for e in (".pt", "_checkpoints.pt", "_training.json"):
                K.write_json(f"{a.out}/models/{m}{e}", {"m": m})
        if args[0] == "source":
            K.write_json(f"{a.out}/frozen/{m}/fog_s1.npz", {"m": m})
        return 0
    monkeypatch.setattr(r, "once", once)
    return L, a, r, st, starts


def test_the_second_model_fails(tmp_path, monkeypatch):
    L, a, r, st, starts = shared_steps(tmp_path, monkeypatch, {f"train_{K.VGG}"})
    L.build_shared(a, r, st)
    ready = D.read_ready(a.drive)
    assert ready["failed_models"] == [K.VGG] and starts.count(f"train_{K.VGG}") == 2 and f"source_{K.VGG}" not in starts
    assert f"models/{K.RESNET}.pt" in ready["files"] and not any(K.VGG in x for x in ready["files"])
    b = str(tmp_path / "b")
    assert D.fetch_shared(b, a.drive, [K.RESNET, K.VGG]) == []
    a.out = b
    K.fix_settings(b, st.raw)
    a.jobs = []
    assert all(j[1] == K.RESNET for j in L.chosen(a, K.Settings(b)))


def test_the_first_model_fails(tmp_path, monkeypatch):
    L, a, r, st, _ = shared_steps(tmp_path, monkeypatch, {f"source_{K.RESNET}"})
    with pytest.raises(SystemExit, match=f"source pass of {K.RESNET} did not succeed"):
        L.build_shared(a, r, st)
    assert D.read_ready(a.drive) is None


def test_trained_only_with_all_files(tmp_path):
    out = str(tmp_path)
    f = T.files_of(out, K.RESNET)
    K.write_json(f["model"], {"w": 1})
    K.write_json(f["checkpoints"], {"w": 2})
    K.write_json(f["log"], {"clean_test_accuracy": 0.7, "sha256": K.sha256(f["model"]), "checkpoints_sha256": K.sha256(f["checkpoints"])})
    assert T.is_trained(out, K.RESNET)
    os.remove(f["checkpoints"])                                 # the machine was lost before this file was uploaded
    assert not T.is_trained(out, K.RESNET)
    K.write_json(f["checkpoints"], {"w": 3})
    assert not T.is_trained(out, K.RESNET)


def test_outputs_of_another_model_are_forgotten(tmp_path):
    out = str(tmp_path)
    K.write_json(K.settings_path(out), K.make_settings("cifar100c", blocks=["fog_s1"]))
    st, f = K.Settings(out), T.files_of(out, K.RESNET)
    files = [f["source"], f["predictions"]] + [os.path.join(out, r) for r in T.frozen_files(K.RESNET, st)]
    K.write_json(f["log"], {"sha256": "new"})
    for old, kept in (("new", True), ("old", False)):
        for x in files:
            K.write_json(x, {})
        K.write_json(f["files"], {"made_with_model": old, **{r: {} for r in T.frozen_files(K.RESNET, st)}})
        assert T.source_is_done(out, K.RESNET, st) == kept
        T.forget_other_model(out, K.RESNET, st, "new")
        assert all(os.path.exists(x) == kept for x in files) and K.read_json(f["files"])["made_with_model"] == "new"


def test_a_lost_session_is_waited_for(tmp_path, monkeypatch):
    a, b, place = (str(tmp_path / x) for x in ("a", "b", "results_A"))
    os.makedirs(place)
    D.open_session(a, place)
    lock = os.path.join(place, D.LOCK_FILE)
    K.write_json(lock, {**K.read_json(lock), "last_sign": time.time() - D.LOCK_AGE + 1.5})
    pauses = []
    monkeypatch.setattr(K, "pause", lambda s: (pauses.append(s), time.sleep(0.1)))
    label = D.open_session(b, place, wait=True)                  # nobody signs: it goes on by itself
    assert len(pauses) > 3 and K.read_json(lock)["session"] == label
    c = str(tmp_path / "c")                                     # b is alive and signs: c must stop
    monkeypatch.setattr(K, "pause", lambda s: K.write_json(lock, {**K.read_json(lock), "last_sign": time.time() + 1}))
    with pytest.raises(D.SessionLost):
        D.open_session(c, place, wait=True)
    monkeypatch.setattr(K, "pause", lambda s: os.remove(lock))   # b ends in good order
    D.sign(place, label)
    assert D.open_session(c, place, wait=True) != label


def test_a_failed_session_check_stops_every_time(tmp_path):
    import argparse
    out = str(tmp_path)
    K.write_json(K.settings_path(out), K.make_settings("cifar100c"))
    path = os.path.join(out, "reports", f"session_check_{K.session_label(out)}.json")
    K.write_json(path, {K.RESNET: {"verdict": "stop"}, K.VGG: {"verdict": "warning"}})
    with pytest.raises(SystemExit, match="does not reproduce"):
        R.check_session(argparse.Namespace(out=out, model=K.RESNET))
    assert R.check_session(argparse.Namespace(out=out, model=K.VGG)) is None


def test_lists_that_cannot_be_read_are_not_taken_for_missing_work(tmp_path, monkeypatch):
    root, out = str(tmp_path / "drive"), str(tmp_path / "A")
    K.fix_settings(out, K.make_settings("cifar100c", blocks=["fog_s1"]))
    make_block(out, "fog_s1")
    place = K.results_folder(root, "A")
    os.makedirs(place)
    D.sync(out, place, D.open_session(out, place))
    real, count = D.copy, [0]

    def copy(src, dst, bad=2):
        if src.endswith("blocks.jsonl"):
            count[0] += 1
            if count[0] <= bad:
                raise OSError("Input/output error")
        return real(src, dst)
    monkeypatch.setattr(D, "copy", copy)
    s = Z.Sessions(root, str(tmp_path / "w1"))                   # two errors, then it works
    assert len(s.state(("R1", K.RESNET, 0))[2]) == 1
    entries = Z.look(root, str(tmp_path / "w2"))
    assert [e["job"] for e in entries if e["status"] == "COMPLETE"] == [f"R1_{K.RESNET}_seed0"] and len(entries) == 60
    monkeypatch.setattr(D, "copy", lambda src, dst: copy(src, dst, 1e9))
    with pytest.raises(SystemExit, match="did not give all lists"):
        Z.Sessions(root, str(tmp_path / "w3"))


def test_download_goes_on_after_a_break(tmp_path, monkeypatch):
    import check_data as X
    monkeypatch.setattr(X, "SIZE", 10)
    path, calls = str(tmp_path / X.ARCHIVE), []

    def run(cmd, **k):
        calls.append(cmd)
        with open(path, "ab") as f:
            f.write(b"x" * (12 if len(calls) == 1 else 5))      # first too long, then two halves
    monkeypatch.setattr(X.subprocess, "run", run)
    X.download(path)
    assert len(calls) == 3 and os.path.getsize(path) == 10 and calls[0][:3] == ["curl", "-L", "--fail"]
    X.download(path)
    assert len(calls) == 3                                      # nothing to load any more
    os.remove(path)
    monkeypatch.setattr(X.subprocess, "run", lambda cmd, **k: calls.append(cmd))
    with pytest.raises(SystemExit, match="did not work"):
        X.download(path)
    assert len(calls) == 3 + X.TRIES


def test_an_archive_on_drive_is_used_and_a_damaged_one_is_replaced(tmp_path, monkeypatch):
    import argparse
    import hashlib
    import check_data as X
    good = b"good archive"
    monkeypatch.setattr(X, "SIZE", len(good))
    monkeypatch.setattr(X, "MD5", hashlib.md5(good).hexdigest())
    monkeypatch.setattr(X, "clean", lambda a: None)
    monkeypatch.setattr(X, "type_files", lambda: ["fog.npy"])
    monkeypatch.setattr(X, "unpack", lambda archive, target, wanted: (os.makedirs(target, exist_ok=True), open(os.path.join(target, "fog.npy"), "w").close()))
    loads = []
    monkeypatch.setattr(X, "download", lambda p: (loads.append(p), open(p, "wb").write(good)))
    keep = tmp_path / "data"
    keep.mkdir()
    for name, on_drive, n in (("a", good, 0), ("b", b"bad  archive", 1), ("c", None, 2)):
        (keep / X.ARCHIVE).unlink(missing_ok=True)
        if on_drive:
            (keep / X.ARCHIVE).write_bytes(on_drive)
        root = tmp_path / name
        root.mkdir()
        X.get(argparse.Namespace(data_root=str(root), keep=str(keep), out=str(tmp_path / ("out" + name))))
        assert len(loads) == n and (keep / X.ARCHIVE).read_bytes() == good and (root / X.FOLDER / "fog.npy").exists()


def test_extra_units_name_their_code(small_run):
    out, _ = small_run
    for line in K.finished(out, K.EXTRAS_LIST).values():
        assert line["code"] == {n: K.sha256(K.bundle_path(n)) for n in K.EXTRA_CODE}
