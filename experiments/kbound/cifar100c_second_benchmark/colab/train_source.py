"""Train the source models once, by the recipe fixed in PLAN.md (A1), and make the source pass.

  python train_source.py train  --model resnet18_s201 --data-root DATA --out RESULTS
  python train_source.py source --model resnet18_s201 --data-root DATA --out RESULTS
  python train_source.py draws  --data-root DATA --out RESULTS          hashes of all random draws, for every stream seed
  python train_source.py import --model resnet18_s201 --file FILE ...      local tests with CIFAR-10 only

A model whose file, checkpoints and training log are there, with the right SHA-256, is never trained again. If training is
interrupted, or if one of these files is lost before READY.json exists, it starts again from epoch 1 with the same seed. The only accuracies shown are those on clean images.
"""
import argparse
import math
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

import kb100_common as K  # noqa: E402
import run_core as C  # noqa: E402
import source_models  # noqa: E402
from kb100_common import say  # noqa: E402

RECIPE = {"held_out_per_class_share": 0.10, "split_seed": 42, "epochs": 100, "batch": 256, "last_smaller_batch": "used",
          "optimizer": "SGD, Nesterov", "momentum": 0.9, "weight_decay": 5e-4, "scheduler": "OneCycleLR",
          "max_learning_rate": 0.1, "scheduler_other_settings": "PyTorch defaults (they also move the momentum)",
          "loss": "cross-entropy", "crop_padding": 4, "flip_probability": 0.5,
          "augmentation": "for each image separately: /255, crop with zero padding, flip, then normalize",
          "normalization": "the generator's _norm_cifar", "precision": "32-bit, deterministic, TF32 off",
          "random_order_crop_flip": "one torch generator on the processor, seeded with the training seed",
          "model_kept": "last epoch", "checkpoint_every": 5, "training_images": None}


def recipe_of(st, seed):
    r = dict(RECIPE, seed=seed)
    if st.training:                                      # tests only
        r.update(st.training)
    return r


def split_training_images(y, classes):
    """For each class in order, one generator for all classes: the first tenth of a permutation is held out."""
    rng, held = np.random.default_rng(RECIPE["split_seed"]), []
    for c in range(classes):
        idx = np.flatnonzero(y == c)
        held.append(rng.permutation(idx)[:round(len(idx) * RECIPE["held_out_per_class_share"])])
    held = np.sort(np.concatenate(held))
    return held, np.setdiff1d(np.arange(len(y)), held)


def source_split(out, y, classes):
    path = os.path.join(out, "models", "source_split.npz")
    held, train = split_training_images(y, classes)
    if not os.path.exists(path):
        C.save_arrays(path, held_out=held.astype(np.uint16), y_held_out=y[held].astype(np.uint8),
                      train=train.astype(np.uint16))
    old = C.load_arrays(path)
    if not (np.array_equal(old["held_out"], held) and np.array_equal(old["train"], train)
            and np.array_equal(old["y_held_out"], y[held])):
        raise SystemExit("ERROR: the split of the training images differs from the stored one. Stop and report this.")
    return held, train


def augment(torch, x, dy, dx, flip, padding=4):
    """x [B, 3, H, W] in [0, 1]. Crop each image at its own place out of a zero-padded copy, then flip it or not."""
    n, _, h, w = x.shape
    big = torch.nn.functional.pad(x, (padding,) * 4)
    rows = dy[:, None] + torch.arange(h, device=x.device)
    cols = dx[:, None] + torch.where(flip[:, None], torch.arange(w - 1, -1, -1, device=x.device),
                                     torch.arange(w, device=x.device))
    who = torch.arange(n, device=x.device)[:, None, None]
    return big[who, :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)


def make_optimizer(torch, model, r, steps):
    opt = torch.optim.SGD(model.parameters(), lr=r["max_learning_rate"], momentum=r["momentum"],
                          weight_decay=r["weight_decay"], nesterov=True)
    return opt, torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=r["max_learning_rate"], total_steps=steps)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def fit(G, st, model, images, y, r, dev, progress=say):
    """Returns (list of epochs, {stored epoch: weights})."""
    torch = G.torch
    x = torch.tensor(images).permute(0, 3, 1, 2).contiguous().to(dev)       # whole numbers 0 to 255
    y = torch.tensor(np.asarray(y, np.int64)).to(dev)
    n, size, pad = len(x), r["batch"], r["crop_padding"]
    per_epoch = math.ceil(n / size)
    opt, plan = make_optimizer(torch, model, r, r["epochs"] * per_epoch)
    rng = torch.Generator().manual_seed(r["seed"])
    epochs, kept = [], {}
    for ep in range(1, r["epochs"] + 1):
        t0 = time.time()
        model.train()
        order, losses = torch.randperm(n, generator=rng), []
        right = torch.zeros((), dtype=torch.long, device=dev)
        for i in range(0, n, size):
            idx = order[i:i + size]
            place = torch.randint(0, 2 * pad + 1, (2, len(idx)), generator=rng).to(dev)
            flip = (torch.rand(len(idx), generator=rng) < r["flip_probability"]).to(dev)
            idx = idx.to(dev)
            xb = G._norm_cifar(augment(torch, x[idx].float() / 255.0, place[0], place[1], flip, pad))
            out = model(xb)
            loss = torch.nn.functional.cross_entropy(out, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
            losses.append(loss.detach())
            right += (out.detach().argmax(1) == y[idx]).sum()
        losses = torch.stack(losses)
        if not bool(torch.isfinite(losses).all()):
            raise SystemExit(f"ERROR: the training loss was not a finite number in epoch {ep}. This is a fault of the "
                             "training code. Stop and report this.")
        epochs.append({"epoch": ep, "loss": float(losses.mean()), "train_accuracy": int(right) / n,
                       "seconds": round(time.time() - t0, 2)})
        if ep % r["checkpoint_every"] == 0 and ep < r["epochs"]:
            kept[ep] = cpu_state(model)
        if ep == 1 or ep % 10 == 0 or ep == r["epochs"]:
            progress(f"  epoch {ep} of {r['epochs']}, {epochs[-1]['seconds']:.1f} seconds, "
                     f"mean loss {epochs[-1]['loss']:.3f}")
    # tests with fewer epochs keep the 19 names 5, 10, ..., 95 of the real run
    return epochs, {5 * (i + 1): v for i, v in enumerate(kept.values())}


def save_state(torch, path, state):
    tmp = K.tmp_name(path)
    torch.save(state, tmp)
    os.replace(tmp, path)
    return K.sha256(path)


def files_of(out, name):
    base = os.path.join(out, "models", name)
    return {k: base + v for k, v in {"model": ".pt", "checkpoints": "_checkpoints.pt", "log": "_training.json",
                                     "source": "_source.npz", "predictions": "_checkpoint_pred.npz",
                                     "files": "_source_files.json"}.items()}


def is_trained(out, name):
    f = files_of(out, name)
    log = K.read_json(f["log"])
    return bool(log and log.get("clean_test_accuracy") is not None
                and all(os.path.exists(f[k]) and K.sha256(f[k]) == log.get(h)
                        for k, h in (("model", "sha256"), ("checkpoints", "checkpoints_sha256"))))


def accuracy_of(G, model, images, y, dev):
    x = C.to_device(G, images, dev)
    _, pred = C.predict(G, model, x, np.arange(len(x)), False, logits=False)
    return float((pred == y).mean())


def write_model(G, st, out, name, state, checkpoints, log, dev, data):
    """Model file and SHA-256 first; then the held-out images; only then the clean test images."""
    torch, f = G.torch, files_of(out, name)
    xtr, ytr, held, xte, yte = data
    log["checkpoints_sha256"] = save_state(torch, f["checkpoints"], checkpoints)
    log["sha256"] = save_state(torch, f["model"], state)
    model = source_models.build(G, K.MODELS[name]["network"], st.classes, st.tiny_net)
    model.load_state_dict(state)
    model.to(dev)
    log["held_out_accuracy"], log["clean_test_accuracy"] = accuracy_of(G, model, xtr[held], ytr[held], dev), None
    K.write_json(f["log"], log)
    if not st.is_test and not log["held_out_accuracy"] >= C.HELD_OUT_MINIMUM:
        raise SystemExit(f"ERROR: {name} is right on only {log['held_out_accuracy']:.1%} of the held-out training images "
                         "(at least 50% is needed). This is treated as a fault of the training code. Stop and report this.")
    log["clean_test_accuracy"] = accuracy_of(G, model, xte, yte, dev)
    K.write_json(f["log"], log)
    say(f"{name}: accuracy on clean images: {log['held_out_accuracy']:.4f} on the 5,000 held-out training images, "
        f"{log['clean_test_accuracy']:.4f} on the 10,000 test images. SHA-256 {log['sha256'][:16]}...")


def load_data(G, st, out, data_root):
    xtr, ytr = C.load_clean(G, st, data_root, train=True)
    xte, yte = C.load_clean(G, st, data_root)
    held, train = source_split(out, ytr, st.classes)
    path = os.path.join(out, "reference", "test_labels.npz")
    if not os.path.exists(path):
        C.save_arrays(path, y=yte.astype(np.uint8))
    return xtr, ytr, held, train, xte, yte


def train(a, G, st, dev):
    out, name = a.out, a.model
    if is_trained(out, name):
        say(f"{name} is trained already; it is never trained again.")
        return
    old = K.read_json(files_of(out, name)["log"])
    if old and not st.is_test and not old["held_out_accuracy"] >= C.HELD_OUT_MINIMUM:
        raise SystemExit(f"ERROR: {name} was trained and did not pass the check on the held-out images. It is not "
                         "trained again. Stop and report this.")
    attempts_file = os.path.join(out, "reports", f"training_attempts_{name}.json")
    attempts = (K.read_json(attempts_file) or []) + [{"started_at": round(time.time(), 1),
                                                      "session": K.session_label(out)}]
    K.write_json(attempts_file, attempts)
    xtr, ytr, held, train_idx, xte, yte = load_data(G, st, out, a.data_root)
    seed, t0 = K.MODELS[name]["seed"], time.time()
    r = recipe_of(st, seed)
    used = train_idx if r["training_images"] is None else train_idx[:r["training_images"]]
    G.set_global_seed(seed)                              # Python, NumPy and PyTorch, before the model is created
    model = source_models.build(G, K.MODELS[name]["network"], st.classes, st.tiny_net)
    numbers = sum(p.numel() for p in model.parameters())
    model.to(dev)
    say(f"Training {name}: {numbers:,} numbers, {len(used):,} images, {r['epochs']} epochs, attempt {len(attempts)}")
    epochs, kept = fit(G, st, model, xtr[used], ytr[used], r, dev)
    log = {"model": name, "seed": seed, "attempt": len(attempts), "recipe": dict(r, training_images=len(used)),
           "trained_numbers": numbers, "epochs": epochs, "environment": C.environment(dev),
           "seconds": round(time.time() - t0, 1)}
    write_model(G, st, out, name, cpu_state(model), kept, log, dev, (xtr, ytr, held, xte, yte))


def import_model(a, G, st, dev):
    """Local tests with CIFAR-10 only: take an existing checkpoint; the 19 others are copies of it with noise."""
    if st.benchmark != "cifar10c":
        raise SystemExit("ERROR: a model can be imported only in a local test with CIFAR-10-C.")
    xtr, ytr, held, _, xte, yte = load_data(G, st, a.out, a.data_root)
    state = {k: v.cpu() for k, v in G.torch.load(a.file, map_location="cpu", weights_only=True).items()}
    rng = G.torch.Generator().manual_seed(0)
    noisy = lambda v: v + 0.02 * v.std() * G.torch.randn(v.shape, generator=rng) if v.dim() > 1 else v  # noqa: E731
    others = {e: {k: noisy(v) for k, v in state.items()} for e in range(5, 100, 5)}
    log = {"model": a.model, "seed": None, "attempt": 0, "recipe": {"imported": True}, "epochs": [],
           "environment": C.environment(dev), "seconds": 0.0}
    write_model(G, st, a.out, a.model, state, others, log, dev, (xtr, ytr, held, xte, yte))


# ---- the source pass ----------------------------------------------------------------------------
def with_embedding(G, model, x, order):
    """Outputs and the input of the last layer, in evaluation mode, blocks of 512."""
    kept = []
    hook = model.fc.register_forward_pre_hook(lambda mod, inputs: kept.append(inputs[0].detach()))
    try:
        logits, pred = C.predict(G, model, x, order, False)
    finally:
        hook.remove()
    return logits, pred, G.torch.cat(kept).cpu().numpy()


def source_is_done(out, name, st):
    f, log = files_of(out, name), K.read_json(files_of(out, name)["log"], {})
    known = K.read_json(f["files"], {})
    return (known.get("made_with_model") == log.get("sha256") and all(os.path.exists(f[k]) for k in ("source", "predictions"))
            and all(rel in known and os.path.exists(os.path.join(out, rel)) for rel in frozen_files(name, st)))


def frozen_files(name, st):
    return [f"{kind}/{name}/{s}.npz" for kind in ("frozen", "frozen_large") for s in st.set_list()]


def forget_other_model(out, name, st, sha):
    """Outputs that were made with another file of this source model (it was trained again) are removed."""
    f = files_of(out, name)
    if K.read_json(f["files"], {}).get("made_with_model") == sha:
        return
    for path in [f["source"], f["predictions"], f["files"]] + [os.path.join(out, r) for r in frozen_files(name, st)]:
        if os.path.exists(path):
            os.remove(path)
    K.write_json(f["files"], {"made_with_model": sha})


def source_pass(a, G, st, dev):
    """The source model and its 19 checkpoints on held-out images, clean test images and all types."""
    out, name, torch, t0 = a.out, a.model, G.torch, time.time()
    if source_is_done(out, name, st):
        say(f"{name}: the source pass is done already.")
        return
    f = files_of(out, name)
    log = K.read_json(f["log"])
    if K.sha256(f["checkpoints"]) != log["checkpoints_sha256"]:
        raise SystemExit(f"ERROR: the checkpoints of {name} are not those of the training log. Stop and report this.")
    forget_other_model(out, name, st, log["sha256"])
    model = C.load_model(G, st, out, name, dev)
    states = torch.load(f["checkpoints"], map_location="cpu", weights_only=True)
    epochs = sorted(states)
    if epochs != list(range(5, 100, 5)):
        raise SystemExit(f"ERROR: {name} does not have the 19 checkpoints of epochs 5 to 95.")
    others = [C.load_model(G, st, out, name, dev, state=states[e]) for e in epochs]
    epoch = np.array(epochs + [100], np.uint8)
    xtr, ytr, held, train_idx, _, _ = load_data(G, st, out, a.data_root)
    plain = np.arange
    if not (os.path.exists(f["source"]) and os.path.exists(f["predictions"])):
        x = C.to_device(G, xtr[held], dev)
        logits, pred = C.predict(G, model, x, plain(len(x)), False)
        conf, ent = C.conf_entropy(logits)
        total, count = np.zeros((st.classes, 512)), np.zeros(st.classes)
        for i in range(0, len(train_idx), 5120):
            part = train_idx[i:i + 5120]
            _, _, h = with_embedding(G, model, C.to_device(G, xtr[part], dev), plain(len(part)))
            np.add.at(total, ytr[part], h.astype(np.float64))
            count += np.bincount(ytr[part], minlength=st.classes)
        C.save_arrays(f["predictions"], epoch=epoch, clean_pred=np.stack(
            [C.predict(G, m, x, plain(len(x)), False, logits=False)[1] for m in others] + [pred]))
        C.save_arrays(f["source"], pred=pred, conf=conf.astype(np.float32), entropy=ent.astype(np.float32),
                      logits=logits, class_mean=(total / count[:, None]).astype(np.float32),
                      global_mean=(total.sum(0) / count.sum()).astype(np.float32))
    images = C.Images(G, st, a.data_root)
    for s in st.set_list():
        small = os.path.join(out, "frozen", name, s + ".npz")
        if os.path.exists(small) and os.path.exists(os.path.join(out, "frozen_large", name, s + ".npz")):
            continue
        x = C.to_device(G, images.get(*K.split_block(s))[0], dev)
        logits, pred, h = with_embedding(G, model, x, plain(len(x)))
        conf, ent = C.conf_entropy(logits)
        rows = [C.predict(G, m, x, plain(len(x)), False, logits=False)[1] for m in others] + [pred]
        C.save_arrays(os.path.join(out, "frozen_large", name, s + ".npz"), logits=C.as_float16(logits),
                      embedding=h.astype(np.float16))
        C.save_arrays(small, pred=pred, conf=conf.astype(np.float32), entropy=ent.astype(np.float32), epoch=epoch,
                      checkpoint_pred=np.stack(rows))
    K.write_json(f["files"], {"made_with_model": log["sha256"], **K.describe_files(out, frozen_files(name, st))})
    say(f"{name}: source pass finished in {K.hours(time.time() - t0)}.")


def draw_hashes(a, G, st, dev):
    """Written once by session A, so that all sessions and both models are compared with the same hashes."""
    images = C.Images(G, st, a.data_root)
    y, labels = images.clean_test()[1], images.labels()
    for seed in st.seeds_of(K.SEEDS):
        C.check_draws(a.out, seed, C.grid_draws(G, seed, y, labels, st.classes))
    say(f"The random draws of {len(st.seeds_of(K.SEEDS))} stream seeds are fixed.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["train", "source", "draws", "import"])
    p.add_argument("--model", choices=list(K.MODELS))
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--file")
    a = p.parse_args()
    if a.what != "draws" and not a.model:
        p.error("--model is needed")
    lock = K.Lock(a.out, f"train_{a.model}")
    if not lock.take(wait=5):
        raise SystemExit(f"ERROR: another program is already working on {a.model}.")
    st, G = K.Settings(a.out), C.load_generator()
    dev = C.setup_device(a.device, a.threads)
    {"train": train, "source": source_pass, "draws": draw_hashes, "import": import_model}[a.what](a, G, st, dev)


if __name__ == "__main__":
    main()
