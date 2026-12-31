#!/usr/bin/env python3
"""ImageNet-R study of the K-Bound gate: one record per cell (protocol sections 3 to 5).

Tent, EATA and SAR, the accuracy function and the eleven label-free features are those of the paper's own
grid generator, docs/research/kbound/scripts/cifar_tent_mps_v2.py, imported unchanged. This file only builds
the streams and pools of ImageNet-R, calls that code, and writes one JSON line per cell. It computes no gate,
no regret and no summary of the benefit; it prints progress only.

Gradient guard. With torch 2.5.1 on the Apple GPU (MPS), the gradient of the first BatchNorm layer is wrong
when nothing before that layer requires a gradient, which is the case here (the first convolution is frozen):
on this model the weight gradient was off by a factor of 3 and the bias gradient by a factor of several
thousand, while every other layer agreed with the CPU to 0.3%. Marking the stream batches as requiring a
gradient makes the backward pass start before that layer and restores agreement (0.2%). The adapters' code
is not changed: only the tensors handed to them carry the flag. Before any cell is computed this script
compares the gradients of all adapted parameters between the CPU and the GPU on one batch of 16 and one batch
of 8 images (the two stream batch sizes) and stops if any layer differs by more than 2% in relative norm or
is not finite. The check covers the first entropy gradient at the source weights; it does not cover later
updates, the second pass of SAR or the penalty term of EATA.

Plans
  loading       frozen accuracy over all images of the development types (protocol 5.5)
  pilot         the 18 development conditions (81 cells) of protocol 5.2 (mild; aggressive at both learning rates)
  confirmatory  the 288 conditions of the 12 confirmatory types; refused unless --lock names a lock file
                whose hashes match this script, the imported generator, the kept-image list, the class index,
                the image-preparation script, the protocol, the weights and the pixel cache of every type,
                and whose library versions equal those of the running interpreter

Usage (every path is an argument):
  python -I gen_cells.py --plan pilot --cache DIR --kept kept_images.json --classes dataset_counts.json \
         --weights FILE --out FILE [--limit N] [--shard K/N] [--check-direct] [--lock protocol/LOCK.json]
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch
import torchvision

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GEN_FILE = REPO / "docs/research/kbound/scripts/cifar_tent_mps_v2.py"

DEVELOPMENT = ["art", "cartoon", "deviantart"]
CONFIRMATORY = ["embroidery", "graffiti", "graphic", "misc", "origami", "painting", "sculpture", "sketch",
                "sticker", "tattoo", "toy", "videogame"]
BATCHES = [16, 8]
COMPOSITIONS = ["iid", "imbalanced", "single_class"]
STRENGTHS = ["mild", "aggressive"]
REPLICATES = [0, 1]
MILD = dict(steps=10, lr=1e-3)
AGGRESSIVE_STEPS = 50
AGGRESSIVE_LR = {"S1": 2.5e-3, "S2": 4e-3}
STREAM_BATCHES = 4
POOL = 400
K = 200
METHODS = ["tent", "eata", "sar"]
MIN_CLASS = 10          # a dominant class needs at least this many images in the type
PILOT_BATCH = {("art", "iid"): 16, ("art", "imbalanced"): 8, ("art", "single_class"): 8,
               ("cartoon", "iid"): 8, ("cartoon", "imbalanced"): 16, ("cartoon", "single_class"): 8,
               ("deviantart", "iid"): 8, ("deviantart", "imbalanced"): 8, ("deviantart", "single_class"): 16}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_generator():
    spec = importlib.util.spec_from_file_location("kbound_generator", GEN_FILE)
    g = importlib.util.module_from_spec(spec)
    sys.modules["kbound_generator"] = g
    spec.loader.exec_module(g)
    return g


def condition_name(t, b, comp, strength, rep):
    return f"{t}|b{b}|{comp}|{strength}|r{rep}"


def condition_seed(name):
    return int.from_bytes(hashlib.sha256(f"kbound-imagenet-r-v1|{name}".encode()).digest()[:8], "big")


def plan_conditions(plan):
    if plan == "pilot":
        return [(t, PILOT_BATCH[(t, c)], c, s, 0) for t in DEVELOPMENT for c in COMPOSITIONS for s in STRENGTHS]
    if plan == "confirmatory":
        rows = [(t, b, c, s, r) for r in REPLICATES for t in CONFIRMATORY for b in BATCHES for c in COMPOSITIONS
                for s in STRENGTHS]
        return sorted(rows, key=lambda q: (q[4], q[0], condition_name(*q)))
    raise ValueError(plan)


class Masked(torch.nn.Module):
    """The 200 ImageNet-R logits of a 1,000-class model."""

    def __init__(self, base, idx):
        super().__init__()
        self.base = base
        self.register_buffer("idx", torch.tensor(idx, dtype=torch.long))

    def forward(self, x):
        return self.base(x).index_select(1, self.idx)


class TypeImages:
    def __init__(self, cache, t, kept=None):
        meta = json.loads((cache / f"{t}.json").read_text())
        if kept is not None:
            rows = sorted((k for k in kept if k["type"] == t), key=lambda k: k["id"])
            if meta["ids"] != [k["id"] for k in rows] or meta["labels"] != [k["label"] for k in rows]:
                sys.exit(f"the pixel cache of type {t} does not match the kept-image list")
        self.type = t
        self.ids = meta["ids"]
        self.labels = np.asarray(meta["labels"], dtype=np.int64)
        self.pixels = np.load(cache / f"{t}.npy", mmap_mode="r")
        assert self.pixels.shape == (len(self.ids), 224, 224, 3) and self.ids == sorted(self.ids)

    def tensor(self, idx, device, mean, std):
        x = torch.from_numpy(np.ascontiguousarray(self.pixels[np.asarray(idx)])).to(device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        return ((x - mean) / std).contiguous()


def build_condition(images, b, comp, name):
    """Stream and pool of one condition (protocol 3.2, 3.5, 3.6, 4.2 to 4.4).

    Draws, in this order, from one generator seeded by the condition's name: dominant class, split of that
    class, stream images, stream order, pool."""
    rng = np.random.default_rng(condition_seed(name))
    labels = images.labels
    n_all = len(labels)
    n = STREAM_BATCHES * b
    dominant = None
    excluded = np.zeros(n_all, dtype=bool)
    if comp == "iid":
        stream = rng.choice(n_all, size=n, replace=False)
    else:
        counts = np.bincount(labels, minlength=K)
        eligible = np.flatnonzero(counts >= MIN_CLASS)
        dominant = int(eligible[rng.integers(len(eligible))])
        members = np.flatnonzero(labels == dominant)
        half = members[rng.permutation(len(members))[: len(members) // 2]]
        excluded[half] = True
        if comp == "imbalanced":
            k = int(math.floor(0.85 * n))
            major = rng.choice(half, size=k, replace=True)
            others = np.flatnonzero(labels != dominant)
            minor = rng.choice(others, size=n - k, replace=False)
            stream = np.concatenate([major, minor])
        elif comp == "single_class":
            stream = rng.choice(half, size=n, replace=True)
        else:
            raise ValueError(comp)
    stream = stream[rng.permutation(n)]
    excluded[stream] = True
    pool = rng.choice(np.flatnonzero(~excluded), size=POOL, replace=False)
    assert not set(pool.tolist()) & set(stream.tolist())
    return stream, pool, dominant


def entropy(p):
    return -(p * (p + 1e-9).log()).sum(1)


def features_from_logits(l0, la, upd_norm):
    """The eleven values of evidence_vector, computed from stored logits with the same formulas."""
    p0 = l0.softmax(1)
    e0 = entropy(p0).mean().item()
    conf0 = p0.max(1).values.mean().item()
    mb0 = p0.mean(0)
    pbal0 = (-(mb0 * (mb0 + 1e-9).log()).sum()).item() / math.log(K)
    pa = la.softmax(1)
    ea = entropy(pa).mean().item()
    confa = pa.max(1).values.mean().item()
    mba = pa.mean(0)
    pbala = (-(mba * (mba + 1e-9).log()).sum()).item() / math.log(K)
    frac_hi = (pa.max(1).values > 0.9).float().mean().item()
    klm = (mba * ((mba + 1e-9).log() - (mb0 + 1e-9).log())).sum().item()
    return [e0, conf0, pbal0, ea, confa, pbala, pbal0 - pbala, e0 - ea, frac_hi, klm, upd_norm]


def gradient_guard(g, base_state, index, x_cpu, tolerance=0.02):
    """Largest relative difference, over the adapted parameters, between the CPU and the GPU gradient of the
    mean entropy on one batch, with the batch marked as requiring a gradient (as the streams are)."""
    def grads(device):
        b = torchvision.models.resnet50(weights=None)
        b.load_state_dict(base_state, strict=True)
        m, _, _ = g._clone_for_tta(Masked(b, index).to(device).eval())
        xb = x_cpu.to(device).clone().contiguous().requires_grad_(True)
        entropy(m(xb).softmax(1)).mean().backward()
        return {n: p.grad.detach().cpu().double() for n, p in m.named_parameters() if p.requires_grad}
    cpu, gpu = grads("cpu"), grads("mps")
    rel = {n: float((gpu[n] - cpu[n]).norm() / (cpu[n].norm() + 1e-30)) for n in cpu}
    bad = {n: v for n, v in rel.items() if not (math.isfinite(v) and v <= tolerance)}
    if not rel or bad:
        shown = ", ".join(f"{n}: {v:.3g}" for n, v in list(bad.items())[:5])
        sys.exit(f"gradient guard failed for {len(bad)} of {len(rel)} adapted tensors (relative CPU-GPU difference): {shown}")
    worst = max(rel, key=rel.get)
    return dict(batch=int(x_cpu.shape[0]), parameters=len(rel), worst_parameter=worst, worst_relative_difference=rel[worst])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, choices=["loading", "pilot", "confirmatory"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--kept", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lock")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--check-direct", action="store_true",
                    help="also call the generator's acc_on and evidence_vector and report the differences")
    a = ap.parse_args()
    cache = Path(a.cache)
    out = Path(a.out)

    variants = ["S1", "S2"]
    hashes = dict(runner=sha256_file(__file__), generator=sha256_file(GEN_FILE), kept_images=sha256_file(a.kept),
                  weights=sha256_file(a.weights), class_index=sha256_file(a.classes),
                  prepare_images=sha256_file(HERE / "prepare_images.py"),
                  protocol=sha256_file(HERE / "protocol/PROTOCOL_v1.md"))
    kept = json.loads(Path(a.kept).read_text())["images"]
    versions = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                    numpy=np.__version__)
    if a.plan == "confirmatory":
        if not a.lock:
            sys.exit("the confirmatory plan needs --lock")
        lock = json.loads(Path(a.lock).read_text())
        for key, value in hashes.items():
            if lock["sha256"].get(key) != value:
                sys.exit(f"lock mismatch for {key}: this file differs from the one that was locked")
        if lock.get("versions") != versions:
            sys.exit(f"lock mismatch for the library versions: locked {lock.get('versions')}, running {versions}")
        for t in CONFIRMATORY:
            if lock["sha256_cache"].get(t) != sha256_file(cache / f"{t}.npy"):
                sys.exit(f"lock mismatch for the pixel cache of type {t}")
        variants = [lock["variant"]]

    g = load_generator()
    device = torch.device("mps")
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    index = [c["imagenet_index"] for c in json.loads(Path(a.classes).read_text())["class_index"]]
    assert len(index) == K
    base_state = torch.load(a.weights, map_location="cpu", weights_only=True)
    base = torchvision.models.resnet50(weights=None)
    base.load_state_dict(base_state, strict=True)
    model = Masked(base, index).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    def sync():
        torch.mps.synchronize()

    probe = TypeImages(cache, DEVELOPMENT[0], kept)
    guards = [gradient_guard(g, base_state, index, probe.tensor(np.arange(n), torch.device("cpu"), mean.cpu(), std.cpu()))
              for n in BATCHES]
    guard = max(guards, key=lambda q: q["worst_relative_difference"])
    print("gradient guard passed:", json.dumps(guards), flush=True)
    del probe

    if a.plan == "loading":
        report = {}
        for t in DEVELOPMENT:
            images = TypeImages(cache, t, kept)
            correct = 0
            with torch.no_grad():
                for i in range(0, len(images.ids), 256):
                    idx = np.arange(i, min(i + 256, len(images.ids)))
                    pred = model(images.tensor(idx, device, mean, std)).argmax(1).cpu().numpy()
                    correct += int((pred == images.labels[idx]).sum())
            report[t] = dict(images=len(images.ids), frozen_accuracy=correct / len(images.ids))
            print(t, report[t], flush=True)
        out.write_text(json.dumps(dict(plan="loading", report=report, sha256=hashes, versions=versions), indent=1))
        return 0

    k, n_shards = (int(v) for v in a.shard.split("/"))
    todo = plan_conditions(a.plan)[k::n_shards]
    if a.limit:
        todo = todo[: a.limit]
    planned = {(condition_name(*q), v, m) for q in plan_conditions(a.plan) for m in METHODS
               for v in (["shared"] if q[3] == "mild" else variants)}
    done = set()
    cache_images = {}
    t_start = time.time()
    n_cells = 0
    with open(out, "a") as sink:
        try:
            fcntl.flock(sink, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit(f"another process is writing {out.name}")
        raw = out.read_bytes()
        end = raw.rfind(b"\n") + 1
        if end < len(raw):          # a run that was killed while writing leaves an unfinished last line
            os.truncate(out, end)
            sink.seek(0, os.SEEK_END)
        for line in raw[:end].splitlines():
            r = json.loads(line)
            key = (r["condition"], r["variant"], r["method"])
            if key in done:
                sys.exit(f"duplicate record in {out.name}: {key}")
            if key not in planned:
                sys.exit(f"record outside the plan in {out.name}: {key}")
            done.add(key)
        for number, (t, b, comp, strength, rep) in enumerate(todo, 1):
            name = condition_name(t, b, comp, strength, rep)
            runs = [("shared", MILD["steps"], MILD["lr"])] if strength == "mild" else \
                   [(v, AGGRESSIVE_STEPS, AGGRESSIVE_LR[v]) for v in variants]
            wanted = [(v, steps, lr, m) for v, steps, lr in runs for m in METHODS if (name, v, m) not in done]
            if not wanted:
                continue
            if t not in cache_images:
                cache_images = {t: TypeImages(cache, t, kept)}
            images = cache_images[t]
            stream_idx, pool_idx, dominant = build_condition(images, b, comp, name)
            xs = images.tensor(stream_idx, device, mean, std)
            # each batch is its own leaf tensor that requires a gradient (see "Gradient guard" above)
            stream = [xs[i * b:(i + 1) * b].clone().contiguous().requires_grad_(True) for i in range(STREAM_BATCHES)]
            xp = images.tensor(pool_idx, device, mean, std)
            yp = torch.from_numpy(images.labels[pool_idx])
            with torch.no_grad():
                model.eval()
                l0 = model(xp)
                bn_only, _, _ = g._clone_for_tta(model)
                bn_only.train()
                lb = bn_only(xp)
            pred0 = l0.argmax(1).cpu()
            a0 = (pred0 == yp).float().mean().item()
            a_bn = (lb.argmax(1).cpu() == yp).float().mean().item()
            del bn_only, lb
            for variant, steps, lr, method in wanted:
                sync()
                t0 = time.time()
                if method == "tent":
                    adapted, upd = g.TTA_METHODS[method](model, stream, steps=steps, lr=lr)
                else:
                    adapted, upd = g.TTA_METHODS[method](model, stream, steps=steps, lr=lr, num_classes=K)
                sync()
                seconds = time.time() - t0
                with torch.no_grad():
                    adapted.train()
                    la = adapted(xp)
                preda = la.argmax(1).cpu()
                aa = (preda == yp).float().mean().item()
                z = features_from_logits(l0, la, upd)
                record = dict(benchmark="imagenet_r", method=method, group=t, batch=b, composition=comp,
                              strength=strength, replicate=rep, condition=name, variant=variant, seed=0,
                              rng_seed=condition_seed(name), B=aa - a0, a0=a0, a_adapted=aa, a_bn=a_bn,
                              n10=int(((preda == yp) & (pred0 != yp)).sum()),
                              n01=int(((pred0 == yp) & (preda != yp)).sum()),
                              Z=z, Z_names=list(g.EVIDENCE_NAMES),
                              dominant_class=dominant, n_distinct_stream_images=int(len(set(stream_idx.tolist()))),
                              stream_ids=[images.ids[i] for i in stream_idx.tolist()],
                              pool_ids=[images.ids[i] for i in pool_idx.tolist()],
                              steps=steps, lr=lr, n_updates_nominal=steps * STREAM_BATCHES, seconds=seconds,
                              gradient_guard=guard["worst_relative_difference"], versions=versions)
                if a.check_direct:
                    a0_d = g.acc_on(model, xp, yp, train_mode=False)
                    aa_d = g.acc_on(adapted, xp, yp, train_mode=True)
                    z_d = g.evidence_vector(model, adapted, xp, K, upd)
                    record["direct_check"] = dict(a0=a0_d - a0, a_adapted=aa_d - aa,
                                                  Z_max_abs=max(abs(u - v) for u, v in zip(z_d, z)))
                sink.write(json.dumps(record) + "\n")
                sink.flush()
                n_cells += 1
                del adapted, la
                g._mps_free()
            elapsed = time.time() - t_start
            left = (len(todo) - number) * elapsed / number
            print(f"[{number}/{len(todo)}] {name}  cells written {n_cells}  elapsed {elapsed / 60:.1f} min  "
                  f"about {left / 60:.0f} min left", flush=True)
            del xs, xp, stream, l0
            g._mps_free()
    return 0


if __name__ == "__main__":
    sys.exit(main())
