"""Compute the grid for one stream seed, by calling the unchanged generator, and add published label-free
accuracy estimates (pub_scores.py) to every record.

  python run_baselines.py guard --ckpt original --data-root DATA --out RESULTS
  python run_baselines.py cells --ckpt original --seed 1 --data-root DATA --out RESULTS

Every finished cell is written to disk at once. Running the same command again continues where it
stopped. The log shows counts and times only: no accuracy, no benefit, no score, no summary.
"""
import argparse
import gc
import hashlib
import json
import os
import platform
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # needed for repeatable CUDA results

import kb_common as K  # noqa: E402
from kb_common import say  # noqa: E402

GUARD_LIMIT = 0.02          # all adapted parameters together
GUARD_LIMIT_FIRST = 0.05    # weight and bias of the first BatchNorm layer, each
GUARD_IMAGES = 64
CLEAN_ACCURACY = {"original": 0.8737}
CLEAN_LIMIT = 0.005


def load_generator():
    """Import the generator by path, unchanged, and check that its grid is the expected one."""
    import importlib.util
    path = K.bundle_path(K.GENERATOR)
    want = K.read_json(K.bundle_path(K.CHECKSUMS))["bundle"][K.GENERATOR]
    if K.sha256(path) != want:
        raise SystemExit("ERROR: the generator file in the bundle was changed. Unpack the bundle again.")
    spec = importlib.util.spec_from_file_location("cifar_tent_mps_v2", path)
    G = importlib.util.module_from_spec(spec)
    sys.modules["cifar_tent_mps_v2"] = G
    spec.loader.exec_module(G)
    same = (G.CIFAR_C_QUICK == K.CORRUPTIONS and [s for s in G.SEVERITIES if s in (1, 5)] == K.SEVERITIES
            and list(G.BATCH_REGIMES) == K.BATCHES and G.COMPOSITIONS == K.COMPOSITIONS
            and list(G.AGGRESSIVENESS) == K.STRENGTHS and G.N_REPEATS == K.REPEATS
            and G.EVIDENCE_NAMES == K.Z_NAMES and G.EVAL_POOL == 2000 and G.EVAL_CHUNK == 512
            and G.ADAPT_LR is None and G.SAR_LR is None and G.SAR_FREEZE_LAYER4 is False)
    if not same:
        raise SystemExit("ERROR: the generator's grid is not the one this bundle was made for.")
    return G


def setup_device(name, threads):
    import torch
    if threads:
        torch.set_num_threads(threads)
    if name == "auto":
        name = ("cuda" if torch.cuda.is_available() else
                "mps" if torch.backends.mps.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("ERROR: no NVIDIA GPU is visible. In Colab: Runtime, Change runtime type, choose a GPU.")
    # Repeatable results: fixed algorithms, no search for the fastest one, full 32-bit precision.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if name == "cuda":
        torch.use_deterministic_algorithms(True, warn_only=True)
    return name


def environment(dev):
    import numpy
    import torch
    import torchvision
    label = {"cuda": lambda: torch.cuda.get_device_name(0), "mps": lambda: "Apple GPU"}.get(dev, lambda: "CPU")()
    return {"device": dev, "device_name": label, "torch": torch.__version__, "torchvision": torchvision.__version__,
            "numpy": numpy.__version__, "python": platform.python_version(), "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if dev == "cuda" else None}


def load_model(G, ckpt, dev):
    """The generator's own loader trains a model if the file is missing, so it is not used."""
    import torch
    rel = K.CHECKPOINTS[ckpt]
    path = K.bundle_path(rel)
    if K.sha256(path) != K.read_json(K.bundle_path(K.CHECKSUMS))["bundle"][rel]:
        raise SystemExit(f"ERROR: checkpoint {ckpt} is damaged. Unpack the bundle again.")
    model = G.make_cifar_resnet(10).to(dev)
    model.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    return model.eval()


def load_clean(G, data_root):
    import numpy as np
    base = G.tv.datasets.CIFAR10(data_root, train=False, download=False)
    return base.data, np.array(base.targets)


# ---- the random draws ---------------------------------------------------------------------------
class Draws:
    """Replays the generator's single random generator condition by condition.

    For every condition the draw is first made on small stand-in images whose pixels hold the image
    number; this gives the drawn numbers (and their hash) and moves the generator exactly as the
    real call does. For a condition that must be computed, the generator is put back and the real
    call is made, which draws the same numbers again.
    """

    def __init__(self, G, seed, yclean, labels):
        import numpy as np
        G.set_global_seed(seed)
        self.G, self.np, self.labels = G, np, labels
        self.rng = np.random.default_rng(G.SEED)
        n = np.arange(10000)
        self.stand_in = np.zeros((10000, 1, 1, 3), np.uint8)
        self.stand_in[:, 0, 0, 0], self.stand_in[:, 0, 0, 1] = n // 256, n % 256
        # The generator draws once from the clean test set before the first condition.
        _, ex, ey = G.build_stream_and_eval(self.stand_in, yclean, self.stand_in, yclean, "iid", 200, 10, self.rng, "cpu")
        self.clean_numbers = self._numbers(ex)        # the clean evaluation pool of this stream seed
        assert np.array_equal(yclean[self.clean_numbers], ey.numpy())

    def _numbers(self, x):
        t = self.G.torch
        mean = t.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        std = t.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
        v = ((x * std + mean) * 255).round().long()[:, :, 0, 0]
        return (v[:, 0] * 256 + v[:, 1]).numpy().astype("<i4")

    def next(self, condition):
        """Advance past this condition; returns the hash of its draw and a function making the real one."""
        G, np = self.G, self.np
        corr, sev, batch, comp, _, _ = condition.split("|")
        s = int(sev[1:])
        y = self.labels[(s - 1) * 10000:s * 10000]
        bs = G.BATCH_REGIMES[batch]
        before = self.rng.bit_generator.state
        stream, ex, ey = G.build_stream_and_eval(None, None, self.stand_in, y, comp, bs, 10, self.rng, "cpu")
        after = self.rng.bit_generator.state
        idx = [self._numbers(b) for b in stream]
        ev = self._numbers(ex)
        assert np.array_equal(y[ev], ey.numpy())
        h = hashlib.sha256()
        for part in idx + [ev]:
            h.update(np.int32(len(part)).tobytes() + part.tobytes())

        def real(images, dev):
            self.rng.bit_generator.state = before
            out = G.build_stream_and_eval(None, None, images, y, comp, bs, 10, self.rng, dev)
            assert self.rng.bit_generator.state == after
            return out

        return h.hexdigest()[:16], real


def check_draw(expected, seed, condition, sha):
    if expected[str(seed)][condition] != sha:
        raise SystemExit("ERROR: the random draws differ from those of the original study "
                         f"(seed {seed}, {condition}). The NumPy version may behave differently. Stop and report this.")


# ---- the gradient guard -------------------------------------------------------------------------
def entropy_gradients(G, ckpt, batch, dev, double):
    import torch
    model = load_model(G, ckpt, dev)
    x = batch.detach().clone().to(dev)
    if double:
        model, x = model.double(), x.double()
    m, ps, _ = G._clone_for_tta(model)
    G._entropy(m(x.requires_grad_(True)).softmax(1)).mean().backward()
    return [p.grad.detach().cpu().to(torch.float64) for p in ps]


def compare_gradients(ref, got):
    import torch
    cat = lambda g: torch.cat([t.flatten() for t in g])  # noqa: E731
    a, b = cat(ref), cat(got)
    per = [((y - x).norm() / (x.norm() + 1e-30)).item() for x, y in zip(ref, got)]
    whole = ((b - a).norm() / a.norm()).item()
    ok = whole <= GUARD_LIMIT and per[0] <= GUARD_LIMIT_FIRST and per[1] <= GUARD_LIMIT_FIRST
    return {"passed": bool(ok), "relative_difference_all_parameters": whole,
            "relative_difference_first_layer_weight": per[0], "relative_difference_first_layer_bias": per[1],
            "largest_difference_of_one_tensor": max(per), "tensors": len(per), "parameters": int(a.numel())}


def guard_key(ckpt, env, machine):
    text = json.dumps([ckpt, env["device"], env["device_name"], env["torch"], env["cuda"], machine])
    return hashlib.sha256(text.encode()).hexdigest()[:10]


def run_guard(G, ckpt, dev, env, data_root, out):
    """Compare the gradient on this device with the CPU, and the clean accuracy with the known one.

    A report is used again only on the machine that made it; reports of other machines stay as evidence."""
    import numpy as np
    machine = K.machine_id(out)
    path = os.path.join(out, "reports", f"gradient_guard_{ckpt}_{guard_key(ckpt, env, machine)}.json")
    old = K.read_json(path)
    if old and old["passed"]:
        return old
    t0 = time.time()
    G.set_global_seed(0)
    X, y = G.load_cifar_c(data_root, "10", "gaussian_noise")
    sX, sy = G.cifar_c_severity(X, y, 5)
    stream, _, _ = G.build_stream_and_eval(X, y, sX, sy, "iid", 200, 10, np.random.default_rng(0), "cpu")
    batch = stream[0][:GUARD_IMAGES]
    rep = compare_gradients(entropy_gradients(G, ckpt, batch, "cpu", True),
                            entropy_gradients(G, ckpt, batch, dev, False))
    rep.update(checkpoint=ckpt, images=GUARD_IMAGES, limit=GUARD_LIMIT, limit_first_layer=GUARD_LIMIT_FIRST,
               reference="CPU, 64-bit", environment=env, machine_id=machine,
               checked_at=round(time.time(), 1))
    if rep["passed"]:
        Xc, yc = load_clean(G, data_root)
        model, hits = load_model(G, ckpt, dev), 0
        for i in range(0, len(Xc), 500):
            x = G.torch.tensor(Xc[i:i + 500]).permute(0, 3, 1, 2).float() / 255.0
            hits += round(G.acc_on(model, G._norm_cifar(x.to(dev)), G.torch.tensor(yc[i:i + 500]), False) * len(x))
        acc = hits / len(Xc)
        rep.update(clean_accuracy=acc, clean_accuracy_expected=CLEAN_ACCURACY[ckpt])
        rep["passed"] = abs(acc - CLEAN_ACCURACY[ckpt]) <= CLEAN_LIMIT
    rep["seconds"] = round(time.time() - t0, 1)
    K.write_json(path, rep)
    if not rep["passed"]:
        raise SystemExit(f"ERROR: the check of this machine failed for checkpoint {ckpt}: its gradients or its clean "
                         f"accuracy do not agree with the reference. No cell was computed. Report: {path}")
    return rep


# ---- the published estimates --------------------------------------------------------------------
def load_scores():
    import pub_scores as P
    if P.STATUS != "final":
        raise SystemExit("ERROR: pub_scores.py is not the finished version this bundle was made for.")
    return P


def clean_pool(G, images, labels, numbers, dev):
    """The clean pool as a tensor, made as in the generator's build_stream_and_eval (to_dev)."""
    x = G.torch.tensor(images[numbers]).permute(0, 3, 1, 2).float() / 255.0
    return G._norm_cifar(x.to(dev)).contiguous(), labels[numbers]


def aetta_seed(ckpt, seed, cond, who):
    return int(hashlib.sha256(f"{ckpt}|{seed}|{cond}|{who}".encode()).hexdigest()[:8], 16)


def same_accuracy(P, p, y, measured, what):
    """The only use of the labels of the evaluation pool: the predictions must be those behind a0 / a_adapted.

    Compared as numbers of correct images, because the generator rounds its mean to 32 bits. Not done for a model
    with outputs that are not finite: its predicted classes mean nothing and its estimates are "not a number"."""
    if not P.np.isfinite(p).all():
        return
    if round(P.accuracy(p, y) * len(y)) != round(measured * len(y)):
        raise SystemExit(f"ERROR: the accuracy recomputed from the predictions differs from the measured one ({what}). "
                         "Stop and report this.")


def without_counts(ref):
    return {k: v for k, v in ref.items() if k != "class_counts"}


# ---- the cells ----------------------------------------------------------------------------------
def run_cells(a):
    out, job = a.out, K.job_name(a.ckpt, a.seed)
    lock = K.Lock(out, job)
    if not lock.take(wait=900):
        raise SystemExit(f"ERROR: another process is already working on {job}.")
    cells = K.select_cells(a.batches, a.strengths, a.max_cells, a.one_per_setting)
    path = K.records_path(out, a.ckpt, a.seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if K.drop_unfinished_line(path):
        say("[resume] removed one unfinished line left by the interruption")
    records = K.read_records(path)
    done = {(r["condition"], r["method"]) for r in records}
    old_draw = {r["condition"]: r["draw_sha"] for r in records}
    todo = [c for c in cells if tuple(c) not in done]
    say(f"[{job}] {len(cells) - len(todo)} of {len(cells)} cells already done")
    if not todo:
        return

    G = load_generator()
    P = load_scores()
    P.AETTA_PASSES = a.aetta_passes
    import numpy as np
    import resource
    torch = G.torch
    dev = setup_device(a.device, a.threads)
    env = environment(dev)
    sums = K.read_json(K.bundle_path(K.CHECKSUMS))["bundle"]
    man_path = os.path.join(K.job_dir(out, a.ckpt, a.seed), "manifest.json")
    man = K.read_json(man_path) or {"checkpoint": a.ckpt, "stream_seed": a.seed, "sessions": []}
    fixed = {"checkpoint_sha256": sums[K.CHECKPOINTS[a.ckpt]], "generator_sha256": sums[K.GENERATOR],
             "runner_sha256": K.sha256(os.path.abspath(__file__)), "methods": K.METHODS,
             "pub_scores_sha256": K.sha256(K.bundle_path("pub_scores.py")),
             "aetta_passes": P.AETTA_PASSES, "plan_sha256": K.sha256(K.bundle_path("PLAN.md")),
             "eval_pool": G.EVAL_POOL, "eval_chunk": G.EVAL_CHUNK, "stream_batches_require_gradient": True,
             "float32_shortcuts_tf32": False}
    if man.get("fixed", fixed) != fixed:
        raise SystemExit(f"ERROR: {job} was started with other files or settings. Use a new results folder.")
    man["fixed"] = fixed
    session = dict(env, machine_id=K.machine_id(out), started_at=round(time.time(), 1), cells_before=len(done),
                   threads=torch.get_num_threads())
    man["sessions"].append(session)
    K.write_json(man_path, man)

    guard = run_guard(G, a.ckpt, dev, env, a.data_root, out)
    say(f"[{job}] {env['device_name']}, torch {env['torch']}; gradient check passed "
        f"(difference {guard['relative_difference_all_parameters']:.4%})")
    model = load_model(G, a.ckpt, dev)
    xclean, yclean = load_clean(G, a.data_root)
    labels = np.load(os.path.join(a.data_root, "CIFAR-10-C", "labels.npy")).astype(int)
    draws = Draws(G, a.seed, yclean, labels)
    xs, ys = clean_pool(G, xclean, yclean, draws.clean_numbers, dev)
    ref0 = P.source_reference(P.probabilities(G, model, xs, False), ys)
    expected = K.read_json(K.bundle_path(K.DRAWS))["draws"]
    want = {}
    for c, m in todo:
        want.setdefault(c, []).append(m)

    def compute(cond, images, real, methods):
        """All missing adapters of one condition, on the same stream and evaluation images."""
        corr, sev, batch, comp, strength, rep = cond.split("|")
        ag = G.AGGRESSIVENESS[strength]
        stream, ex, ey = real(images, dev)
        a0 = G.acc_on(model, ex, ey, train_mode=False)
        s0 = None
        for mth in methods:
            for attempt in (1, 2):
                t = time.time()
                kw = dict(steps=ag["steps"], lr=ag["lr"])
                if mth in ("eata", "sar"):
                    kw["num_classes"] = 10
                if mth == "sar":
                    kw.update(sar_lr=G.SAR_LR, freeze_layer4=G.SAR_FREEZE_LAYER4)
                fresh = [b.detach().clone().requires_grad_(True) for b in stream]
                adapted, un = G.TTA_METHODS[mth](model, fresh, **kw)
                aa = G.acc_on(adapted, ex, ey, train_mode=True)
                Z = G.evidence_vector(model, adapted, ex, 10, un)
                measured = time.time()
                usable = all(K.finite(z) for z in Z)
                if usable or attempt == 2:            # the scores; nothing above this line depends on them
                    if s0 is None:                    # frozen model: once per condition
                        p0 = P.probabilities(G, model, ex, False)
                        same_accuracy(P, p0, ey, a0, f"{cond}, frozen")
                        s0 = P.estimates(p0, ref0)
                        s0["aetta"] = P.aetta(G, model, ex, 10, aetta_seed(a.ckpt, a.seed, cond, "f0"), False)
                    pa = P.probabilities(G, adapted, ex, True)
                    same_accuracy(P, pa, ey, aa, f"{cond}, {mth}")
                    refa = P.source_reference(P.probabilities(G, adapted, xs, True), ys)
                    sa = P.estimates(pa, refa)
                    sa["aetta"] = P.aetta(G, adapted, ex, 10, aetta_seed(a.ckpt, a.seed, cond, mth), True)
                    scores = {"f0": s0, "fa": sa, "src_f0": without_counts(ref0), "src_fa": without_counts(refa)}
                del adapted, fresh
                if usable:
                    break
            now = time.time()
            yield dict(benchmark="cifar10c", checkpoint=a.ckpt, stream_seed=a.seed, seed=a.seed, method=mth,
                       condition=cond, B=aa - a0, a0=a0, a_adapted=aa, Z=Z, Z_names=K.Z_NAMES, draw_sha=sha,
                       attempts=attempt, seconds=round(measured - t, 3), seconds_scores=round(now - measured, 3),
                       finished_at=round(now, 2), scores=scores, **env)

    def stop_if_alone():
        if a.parent and os.getppid() != a.parent:
            raise SystemExit("The program that started this worker has ended; stopping. Finished cells are saved.")

    loaded, images_all, n_done, t0, last = None, None, 0, time.time(), 0.0
    n_todo, start_done = len(todo), len(cells) - len(todo)
    for cond in K.all_conditions():
        if not want:
            break
        sha, real = draws.next(cond)
        check_draw(expected, a.seed, cond, sha)
        if old_draw.get(cond, sha) != sha:
            raise SystemExit(f"ERROR: the saved cells of {cond} used another stream. Stop and report this.")
        if cond not in want:
            continue
        corr, s = cond.split("|")[0], int(cond.split("|")[1][1:])
        if loaded != corr:
            images_all, loaded = G.load_cifar_c(a.data_root, "10", corr), corr
        images = G.cifar_c_severity(*images_all, s)[0]
        failures = 0
        while cond in want:
            stop_if_alone()
            try:
                for rec in compute(cond, images, real, list(want[cond])):
                    line = json.dumps(rec) + "\n"
                    with open(path, "a") as f:
                        f.write(line)
                        f.flush()
                        os.fsync(f.fileno())
                    want[cond].remove(rec["method"])
                    records.append(rec)
                    n_done += 1
                    stop_if_alone()
                del want[cond]
            except RuntimeError as e:                 # one more try, then stop
                failures += 1
                if failures > 1:
                    raise
                say(f"[{job}] {cond}: error, trying once more: {str(e)[:300]}")
            if cond in want:                          # outside the handler, so that its memory is free again
                gc.collect()
                if dev == "cuda":
                    torch.cuda.empty_cache()
                time.sleep(20 if dev == "cuda" else 1)
        if dev == "cuda":
            torch.cuda.empty_cache()
        if time.time() - last > 30 or not want:
            last = time.time()
            left = K.seconds_left([(c, m) for c, ms in want.items() for m in ms], K.mean_seconds(records))
            say(f"[{job}] {start_done + n_done} of {len(cells)} cells, "
                f"{3600 * n_done / (time.time() - t0):.0f} cells per hour, time left {K.hours(left)}")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    session.update(ended_at=round(time.time(), 1), cells_computed=n_done, peak_memory_bytes=int(peak),
                   peak_gpu_bytes=int(torch.cuda.max_memory_reserved()) if dev == "cuda" else 0)
    K.write_json(man_path, man)
    assert n_done == n_todo
    say(f"[{job}] finished: {len(cells)} of {len(cells)} cells")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["guard", "cells"])
    p.add_argument("--ckpt", choices=list(K.CHECKPOINTS), required=True)
    p.add_argument("--seed", type=int, choices=K.SEEDS)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--batches", nargs="+", choices=K.BATCHES, help="tests only")
    p.add_argument("--strengths", nargs="+", choices=K.STRENGTHS, help="tests only")
    p.add_argument("--max-cells", type=int, default=0, help="tests only")
    p.add_argument("--one-per-setting", action="store_true", help="timing test only")
    p.add_argument("--aetta-passes", type=int, default=10, help="tests only: fewer dropout passes, to save time")
    p.add_argument("--parent", type=int, default=0, help="stop if this process ends (set by launch_all.py)")
    a = p.parse_args()
    if a.what == "cells":
        if a.seed is None:
            p.error("--seed is needed")
        run_cells(a)
        return
    G = load_generator()
    dev = setup_device(a.device, a.threads)
    env = environment(dev)
    r = run_guard(G, a.ckpt, dev, env, a.data_root, a.out)
    say(f"PASSED {a.ckpt} on {env['device_name']}: gradients differ from the CPU by "
        f"{r['relative_difference_all_parameters']:.4%} (limit {GUARD_LIMIT:.0%}); clean accuracy "
        f"{r['clean_accuracy']:.4f} (expected {r['clean_accuracy_expected']:.4f})")


if __name__ == "__main__":
    main()
