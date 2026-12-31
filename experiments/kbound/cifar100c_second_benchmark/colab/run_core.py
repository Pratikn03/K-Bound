"""What all programs with PyTorch share: generator, device, images, random draws, forward passes, gradient guard.

The generator is imported unchanged and its own functions are called for models, data, streams, adapters, accuracy
and features. Nothing in this file prints an accuracy.
"""
import hashlib
import importlib.util
import os
import platform
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # needed for repeatable CUDA results

import numpy as np  # noqa: E402

import kb100_common as K  # noqa: E402
import source_models  # noqa: E402

GUARD_IMAGES = 64
GUARD_LIMITS = {"all": (0.02, 0.05), "first_weight": (0.05, 0.10), "first_bias": (0.05, 0.10)}   # limit, upper limit
GUARD_TIMES = 3.0                                    # second step: at most three times the CPU 32-bit difference
HELD_OUT_MINIMUM = 0.50
EXIT_GUARD = 4                                       # exit code: this model may not be used on this machine


# ---- generator and device -----------------------------------------------------------------------
def load_generator():
    """Import the generator by path, unchanged, and check that its grid is the expected one."""
    path = K.generator_path()
    if K.sha256(path) != K.GENERATOR_SHA256:
        raise SystemExit("ERROR: the generator file was changed. Unpack the code zip again.")
    spec = importlib.util.spec_from_file_location("cifar_tent_mps_v2", path)
    G = importlib.util.module_from_spec(spec)
    sys.modules["cifar_tent_mps_v2"] = G
    spec.loader.exec_module(G)
    same = (G.CIFAR_C_ALL == K.TYPES and [s for s in G.SEVERITIES if s in (1, 5)] == K.SEVERITIES
            and G.BATCH_REGIMES == {"large_iid": 200, "small": 16, "tiny": 8} and list(G.BATCH_REGIMES) == K.BATCHES
            and G.COMPOSITIONS == K.MIXES and list(G.AGGRESSIVENESS) == K.STRENGTHS and G.N_REPEATS == K.REPEATS
            and G.AGGRESSIVENESS == {"mild": dict(steps=10, lr=1e-3), "aggressive": dict(steps=50, lr=2.5e-3)}
            and G.EVIDENCE_NAMES == K.Z_NAMES and G.EVAL_POOL == K.EVAL_POOL and G.EVAL_CHUNK == K.EVAL_CHUNK
            and G.ADAPT_LR is None and G.SAR_LR is None and G.SAR_FREEZE_LAYER4 is False)
    if not same:
        raise SystemExit("ERROR: the generator's grid is not the one this code was made for.")
    return G


def load_scores(st):
    import pub_scores as P
    if P.STATUS != "final":
        raise SystemExit("ERROR: pub_scores.py is not the finished version this code was made for.")
    P.AETTA_PASSES = st.aetta_passes
    return P


def setup_device(name, threads=0):
    import torch
    if threads:
        torch.set_num_threads(threads)
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name not in ("cuda", "cpu"):
        raise SystemExit("ERROR: only an NVIDIA GPU (cuda) or the processor (cpu) can be used.")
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
    import torch
    import torchvision
    return {"device": dev, "device_name": torch.cuda.get_device_name(0) if dev == "cuda" else "CPU",
            "torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if dev == "cuda" else None}


# ---- images -------------------------------------------------------------------------------------
def load_clean(G, st, data_root, train=False):
    """(images uint8 [N, 32, 32, 3], classes [N]) of the clean training or test set, by image number."""
    if st.benchmark == "invented100":
        import invented_images
        return invented_images.clean(st.classes, train)
    dataset = G.tv.datasets.CIFAR100 if st.which == "100" else G.tv.datasets.CIFAR10
    base = dataset(data_root, train=train, download=False)
    return base.data, np.array(base.targets)


class Images:
    """The images of one type and severity, by image number. One type file is kept in memory."""

    def __init__(self, G, st, data_root):
        self.G, self.st, self.root, self.name, self.whole, self.test = G, st, data_root, None, None, None

    def clean_test(self):
        if self.test is None:
            self.test = load_clean(self.G, self.st, self.root)
        return self.test

    def get(self, t, severity):
        if t == "clean":
            return self.clean_test()
        if self.st.benchmark == "invented100":
            import invented_images
            return invented_images.corrupted(self.st.classes, K.type_number(t), severity)
        if self.name != t:
            self.whole, self.name = self.G.load_cifar_c(self.root, self.st.which, t), t
        x, y = self.G.cifar_c_severity(*self.whole, severity)
        if x.shape != (K.SET_SIZE, 32, 32, 3) or y.shape != (K.SET_SIZE,):
            raise SystemExit(f"ERROR: the file of {t} does not have the expected shape.")
        return x, y

    def labels(self):
        """The 50,000 labels of the corrupted images (five times the test labels)."""
        if self.st.benchmark == "invented100":
            return np.tile(self.clean_test()[1], 5)
        folder = "CIFAR-100-C" if self.st.which == "100" else "CIFAR-10-C"
        return np.load(os.path.join(self.root, folder, "labels.npy")).astype(int)


def to_device(G, images, dev):
    """As in the generator's build_stream_and_eval (to_dev)."""
    x = G.torch.tensor(images).permute(0, 3, 1, 2).float() / 255.0
    return G._norm_cifar(x.to(dev)).contiguous()


# ---- fixed orders and draws of our own ------------------------------------------------------------
def order_held_out(n=K.HELD_OUT):
    return np.random.default_rng([K.FIRST, 1]).permutation(n)


def order_set(t, severity):
    return np.random.default_rng([K.FIRST, 2, K.type_number(t), severity]).permutation(K.SET_SIZE)


def draw_long_stream(y, classes, seed, t, severity):
    """Pool: equal numbers of images per class, in class order, then shuffled. Stream: all others, shuffled."""
    rng = np.random.default_rng([K.FIRST, 3, seed, K.type_number(t), severity])
    per = K.EVAL_POOL // classes
    pool = np.concatenate([rng.choice(np.flatnonzero(y == c), per, replace=False) for c in range(classes)])
    rng.shuffle(pool)
    stream = np.setdiff1d(np.arange(len(y)), pool)
    rng.shuffle(stream)
    return pool, stream


def draw_clean_beside(seed, t, severity):
    """Positions in the held-out images: one permutation of all 5,000 and the first 3,000 of a second one."""
    rng = np.random.default_rng([K.FIRST, 6, seed, K.type_number(t), severity])
    first = rng.permutation(K.HELD_OUT)
    return np.concatenate([first, rng.permutation(K.HELD_OUT)[:K.LONG_STREAM - K.HELD_OUT]])


def stand_in_images():
    """10,000 tiny images whose pixels hold the image number."""
    n = np.arange(K.SET_SIZE)
    x = np.zeros((K.SET_SIZE, 1, 1, 3), np.uint8)
    x[:, 0, 0, 0], x[:, 0, 0, 1] = n // 256, n % 256
    return x


def numbers_of(G, x):
    """The image numbers behind normalized stand-in images."""
    t = G.torch
    mean = t.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = t.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
    v = ((x * std + mean) * 255).round().long()[:, :, 0, 0]
    return (v[:, 0] * 256 + v[:, 1]).numpy().astype("<i4")


def draw_hash(stream_parts, pool):
    h = hashlib.sha256()
    for part in list(stream_parts) + [pool]:
        h.update(np.int32(len(part)).tobytes() + part.tobytes())
    return h.hexdigest()[:16]


class Draw:
    """The image numbers of one condition, and a way to make the generator's real call with the same draws."""

    def __init__(self, G, y, mix, batch, classes, rng):
        self.G, self.y, self.args, self.rng = G, y, (mix, G.BATCH_REGIMES[batch], classes), rng
        self.before = rng.bit_generator.state
        stream, ex, ey = self._call(stand_in_images(), "cpu")
        self.after = rng.bit_generator.state
        self.parts, self.pool = [numbers_of(G, b) for b in stream], numbers_of(G, ex)
        self.stream = np.concatenate(self.parts)
        if not np.array_equal(y[self.pool], ey.numpy()) or np.intersect1d(self.stream, self.pool).size:
            raise SystemExit("ERROR: a random draw is not as expected (pool labels, or an image in pool and stream).")
        self.sha = draw_hash(self.parts, self.pool)

    def _call(self, images, dev):
        mix, size, classes = self.args
        return self.G.build_stream_and_eval(None, None, images, self.y, mix, size, classes, self.rng, dev)

    def real(self, images, dev):
        """The generator's own call on the real images: it draws the same numbers again."""
        self.rng.bit_generator.state = self.before
        out = self._call(images, dev)
        if self.rng.bit_generator.state != self.after:
            raise SystemExit("ERROR: the random draws of the real call differ from the prepared ones.")
        return out


def grid_draws(G, seed, y_test, labels, classes):
    """All draws of the full design for one stream seed: condition -> Draw (PLAN.md, A2)."""
    G.set_global_seed(seed)
    rng = np.random.default_rng(G.SEED)
    # The generator draws once from the clean test set before the first condition.
    x = stand_in_images()
    G.build_stream_and_eval(x, y_test, x, y_test, "iid", 200, classes, rng, "cpu")
    out = {}
    for cond in K.design_conditions():
        _, sev, batch, mix, _, _ = cond.split("|")
        s = int(sev[1:])
        out[cond] = Draw(G, labels[(s - 1) * K.SET_SIZE:s * K.SET_SIZE], mix, batch, classes, rng)
    return out


def check_draws(out, seed, draws):
    """Write the hashes at the first start; compare them at every later one."""
    path = os.path.join(out, "reference", f"draws_seed{seed}.json")
    now, old = {c: d.sha for c, d in draws.items()}, K.read_json(path)
    if old is None:
        K.write_json(path, now)
    elif old != now:
        raise SystemExit(f"ERROR: the random draws of stream seed {seed} differ from those of the first start. "
                         "The NumPy version may behave differently. Stop and report this.")


def clean_draws(G, seed, y_test, classes):
    """The 32 clean streams (R3), in the order of the conditions of a block: name -> Draw."""
    out = {}
    for i, x in enumerate(K.suffixes()):
        batch, mix, _, _ = x.split("|")
        rng = np.random.default_rng([K.FIRST, 4, seed, i])
        out[f"clean|s0|{x}"] = Draw(G, y_test, mix, batch, classes, rng)
    return out


# ---- listening to a model -----------------------------------------------------------------------
class Tap:
    """Listens to the outputs of a model and of every copy that the generator makes of it.

    The hook is a plain function, so copy.deepcopy hands the same function on to the copy. It never changes an
    output and never draws a random number.
      keep    the 32-bit outputs and the predicted classes while acc_on runs
      watch   the first forward pass after each batch that a stream hands out
    """

    def __init__(self, G, model, classes):
        self.G, self.margin, self.mode = G, 0.4 * np.log(classes), None
        tap = self

        def hook(module, inputs, output):
            tap._hear(module, output)

        self.handle = model.register_forward_hook(hook)

    def _hear(self, module, output):
        if self.mode == "keep":
            out = output.detach()
            self.outputs.append(out.cpu())
            self.classes.append(out.argmax(1).cpu())
        elif self.mode == "watch" and self.waiting:
            self.waiting = False
            out = output.detach()
            if self.count_low:
                self.low.append((self.G._entropy(out.softmax(1)) < self.margin).any())
            if self.keep_online:
                self.online.append(out.argmax(1))
            if self.beside is not None:                    # clean images through the same state of the model
                self.mode = None
                with self.G.torch.no_grad():
                    self.beside_classes.append(module(self.beside[self.batch]).argmax(1))
                self.mode = "watch"

    def accuracy(self, model, x, y, train_mode):
        """The generator's acc_on; returns also the outputs of the same forward passes.

        (accuracy, number of correct images, logits float32 [N, K], predicted classes uint8 [N])"""
        self.mode, self.outputs, self.classes = "keep", [], []
        try:
            acc = self.G.acc_on(model, x, y, train_mode=train_mode)
        finally:
            self.mode = None
        logits, pred = self.G.torch.cat(self.outputs).numpy(), self.G.torch.cat(self.classes).numpy()
        self.outputs, self.classes = [], []
        correct = int((pred == y.numpy()).sum())
        if round(acc * len(pred)) != correct:
            raise SystemExit("ERROR: the correct images counted from the predicted classes differ from the measured "
                             "accuracy. Stop and report this.")
        return acc, correct, logits, pred.astype(np.uint8)

    def stream(self, batches, method, keep_online=False, beside=None):
        """Wrap the batches of a stream for one adapter run."""
        self.count_low, self.keep_online, self.beside = method in ("eata", "sar"), keep_online, beside
        self.low, self.online, self.beside_classes, self.waiting, self.batch = [], [], [], False, 0
        self.mode = "watch"
        return WatchedStream(self, batches, ignore_first=method == "eata")

    def end(self):
        """After the adapter has returned: (steps without a reliable image, online classes, clean classes)."""
        self.mode, t = None, self.G.torch
        steps = int((~t.stack(self.low)).sum()) if self.low else None
        online = t.cat(self.online).cpu().numpy().astype(np.uint8) if self.online else None
        beside = t.cat(self.beside_classes).cpu().numpy().astype(np.uint8) if self.beside_classes else None
        self.low, self.online, self.beside_classes, self.beside = [], [], [], None
        return steps, online, beside


class WatchedStream:
    """A stream that notes each batch it hands out. EATA reads the first batch once more at the start, for its
    penalty: that first reading is not counted."""

    def __init__(self, tap, batches, ignore_first):
        self.tap, self.batches, self.ignore_first, self.readings = tap, batches, ignore_first, 0

    def __iter__(self):
        self.readings += 1
        counted = not (self.ignore_first and self.readings == 1)
        for b in range(len(self.batches)):
            xb = self.batches[b]
            self.tap.waiting, self.tap.batch = counted, b
            yield xb

    def __len__(self):
        return len(self.batches)


class CutBatches:
    """A long stream cut into batches when they are needed; every batch is marked as requiring a gradient."""

    def __init__(self, x, size, gradient=True):
        self.x, self.size, self.gradient = x, size, gradient

    def __len__(self):
        return (len(self.x) + self.size - 1) // self.size

    def __getitem__(self, b):
        xb = self.x[b * self.size:(b + 1) * self.size]
        return xb.detach().clone().requires_grad_(True) if self.gradient else xb


def predict(G, model, x, order, train_mode, logits=True):
    """Outputs for all images of x, in blocks of 512 in the given order, put back into the order of x.

    Returns (logits float32 or None, predicted classes uint8)."""
    t = G.torch
    model.train() if train_mode else model.eval()
    kept, classes = [], []
    index = t.as_tensor(np.asarray(order), device=x.device)
    with t.no_grad():
        for i in range(0, len(order), K.EVAL_CHUNK):
            out = model(x[index[i:i + K.EVAL_CHUNK]])
            classes.append(out.argmax(1))
            if logits:
                kept.append(out)
    back = np.empty(len(order), np.int64)
    back[np.asarray(order)] = np.arange(len(order))
    pred = t.cat(classes).cpu().numpy().astype(np.uint8)[back]
    return (t.cat(kept).cpu().numpy()[back] if logits else None), pred


# ---- numbers of single images -------------------------------------------------------------------
def softmax64(logits):
    """Softmax in 64-bit. A row with an output that is not finite becomes NaN."""
    z = np.asarray(logits, np.float64)
    bad = ~np.isfinite(z).all(axis=1)
    z = np.where(bad[:, None], 0.0, z)
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p[bad] = np.nan
    return p


def entropies(p):
    """- sum p ln p, with 0 ln 0 = 0, in 64-bit."""
    logs = np.log(np.where(p > 0, p, 1.0))
    return np.where(np.isnan(p).any(axis=1), np.nan, -(p * logs).sum(axis=1)) + 0.0


def conf_entropy(logits):
    p = softmax64(logits)
    return p.max(axis=1), entropies(p)


def as_float16(logits):
    """16-bit logits with the largest logit of each row subtracted (the softmax does not change)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return (logits - logits.max(axis=1, keepdims=True)).astype(np.float16)


def save_arrays(path, **arrays):
    """Compressed, under a temporary name first, and never with Python objects."""
    for name, a in arrays.items():
        if np.asarray(a).dtype == object:
            raise TypeError(name)
    tmp = K.tmp_name(path)
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ---- adapted weights ----------------------------------------------------------------------------
def adapted_values(G, model):
    """All normalization weights and biases in the order in which the generator returns them, as one vector."""
    ps = []
    for mod in model.modules():
        if isinstance(mod, (G.nn.BatchNorm1d, G.nn.BatchNorm2d)):
            ps += [p for p in (mod.weight, mod.bias) if p is not None]
    return ps


def adapted_vector(G, model):
    return G.torch.cat([p.detach().flatten() for p in adapted_values(G, model)]).cpu().numpy().astype(np.float32)


def check_order_of_values(G, model):
    m, ps, _ = G._clone_for_tta(model)
    mine = adapted_values(G, m)
    if len(ps) != len(mine) or any(a is not b for a, b in zip(ps, mine)):
        raise SystemExit("ERROR: the order of the adapted numbers is not the generator's.")
    return int(sum(p.numel() for p in ps))


def rebuild(G, model, vector):
    """An adapted model from its stored numbers: source model, no stored statistics, these weights."""
    m, ps, _ = G._clone_for_tta(model)
    v, i = G.torch.as_tensor(np.array(vector)), 0
    with G.torch.no_grad():
        for p in ps:
            p.copy_(v[i:i + p.numel()].view_as(p))
            i += p.numel()
    if i != len(v):
        raise SystemExit("ERROR: the stored weights do not fit this model.")
    return m


# ---- source models ------------------------------------------------------------------------------
def model_file(out, name):
    return os.path.join(out, "models", f"{name}.pt")


def load_model(G, st, out, name, dev, state=None):
    """A trained source model. It is never trained here."""
    model = source_models.build(G, K.MODELS[name]["network"], st.classes, st.tiny_net)
    if state is None:
        log = K.read_json(os.path.join(out, "models", f"{name}_training.json"))
        if not log or not os.path.exists(model_file(out, name)):
            raise SystemExit(f"ERROR: the source model {name} is not there. Run the training cell first.")
        if K.sha256(model_file(out, name)) != log["sha256"]:
            raise SystemExit(f"ERROR: the file of the source model {name} is not the one of its training log. "
                             "Stop and report this.")
        if not st.is_test and not log["held_out_accuracy"] >= HELD_OUT_MINIMUM:
            raise SystemExit(f"ERROR: the source model {name} did not pass its check. Stop and report this.")
        state = G.torch.load(model_file(out, name), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(dev).eval()


# ---- the gradient guard -------------------------------------------------------------------------
def entropy_gradients(G, model, batch, dev, double):
    x, model = batch.detach().clone().to(dev), model.to(dev)
    if double:
        model, x = model.double(), x.double()
    m, ps, _ = G._clone_for_tta(model)
    G._entropy(m(x.requires_grad_(True)).softmax(1)).mean().backward()
    return [p.grad.detach().cpu().to(G.torch.float64) for p in ps]


def gradient_differences(G, ref, got):
    cat = lambda g: G.torch.cat([t.flatten() for t in g])  # noqa: E731
    one = lambda x, y: ((y - x).norm() / (x.norm() + 1e-30)).item()  # noqa: E731
    return {"all": one(cat(ref), cat(got)), "first_weight": one(ref[0], got[0]), "first_bias": one(ref[1], got[1])}


def judge_gradients(gpu, cpu32):
    """The two steps of PLAN.md, D3, applied to each of the three numbers."""
    ok = {}
    for k, (limit, upper) in GUARD_LIMITS.items():
        ok[k] = bool(gpu[k] <= limit or (gpu[k] <= GUARD_TIMES * cpu32[k] and gpu[k] <= upper))
    return ok


def run_guard(G, st, out, name, dev, env, data_root):
    """Compare the gradients on this device with 64-bit gradients of the processor. One report per session."""
    session = K.session_label(out)
    path = os.path.join(out, "reports", f"gradient_guard_{name}_{session}.json")
    old = K.read_json(path)
    if old and old["passed"] and old["environment"] == env:
        return old
    t0 = time.time()
    images = Images(G, st, data_root)
    x, y = images.get("gaussian_noise", 5)
    stream, _, _ = G.build_stream_and_eval(None, None, x, y, "iid", 200, st.classes, np.random.default_rng(0), "cpu")
    batch = stream[0][:GUARD_IMAGES]
    fresh = lambda: load_model(G, st, out, name, "cpu")  # noqa: E731
    ref = entropy_gradients(G, fresh(), batch, "cpu", True)
    cpu32 = gradient_differences(G, ref, entropy_gradients(G, fresh(), batch, "cpu", False))
    here = gradient_differences(G, ref, entropy_gradients(G, fresh(), batch, dev, False))
    ok = judge_gradients(here, cpu32)
    rep = {"passed": all(ok.values()), "model": name, "difference_here": here, "difference_cpu_32bit": cpu32,
           "passed_by_number": ok, "limits": GUARD_LIMITS, "times_cpu_32bit": GUARD_TIMES, "images": GUARD_IMAGES,
           "reference": "CPU, 64-bit", "environment": env, "session": session, "seconds": round(time.time() - t0, 1)}
    K.write_json(path, rep)
    return rep


def demand_guard(*a):
    rep = run_guard(*a)
    if not rep["passed"]:
        K.say(f"ERROR: the gradient check of this machine failed for {rep['model']}. No cell of this model is computed "
              "here. The other model may go on. Bring the reports back.")
        raise SystemExit(EXIT_GUARD)
    return rep


if __name__ == "__main__":
    sys.exit("This file is a helper of the other scripts.")
