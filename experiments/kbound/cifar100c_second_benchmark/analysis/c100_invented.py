"""INVENTED results in the exact record format of PLAN.md, section F with the amendment of 28 December 2026. Nothing made here is evidence.

    python3.11 c100_invented.py --out FOLDER [--seeds 0 1 2 3 4] [--seeds-two 0 1 2 3 4] [--parts R1p R5 R5p R5x R1a R3 R6 R2p R7p R2a R7a] [--part-c]

It writes the results zip and the predictions zips. Every zip holds the file INVENTED.txt, every record has "invented": true, and the
graphics card is called "INVENTED GPU". The real analysis refuses all three.

Built in, so that the tests have known answers: the estimate "ac" is the true accuracy on the pool, "doc" always favours the adapted
model, "cot_ts" always the frozen one, "ac_ts" is always wrong. All other numbers are made up.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
from c100_base import ALL_CONDITIONS, BATCH, BLOCK_NAMES, CANDS, MODELS, NUMBER, PUB, SEEDS, SETTINGS, TYPES, Z_NAMES
from c100_data import (AETTA_PARTS, EXTRA_CODE, GENERATOR_SHA256, GRID_JOBS, LONG, MARKER, METHODS_MD, PARTS, PLAN, POEM_PARTS, PUB_SHA256, RESNET, SMALL_PARTS, STEPS, draw_sha, long_runs, split_long, planned_cells, planned_poem,
                       planned_units)
from scipy.special import ndtri

ENV = dict(session="1nvented", device="cuda", device_name="INVENTED GPU", torch="invented", torchvision="invented", numpy="invented", python="invented", cuda="invented", cudnn=0)
METHODS = (*CANDS, "poem")
EXTRA_PARTS = tuple(p for p in PARTS if p in (*SMALL_PARTS, *POEM_PARTS, *AETTA_PARTS))
SESSION_OF = {"R1": "AABBC", "R2": "CDD", "R7": "DD"}      # the sessions of the grid jobs, one letter for each stream seed
VALUES = dict(zip(MODELS, (9600, 8448)))
sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731


def npz(**arrays):
    f = io.BytesIO()
    np.savez_compressed(f, **arrays)
    return f.getvalue()


def jsonl(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


class Out:
    """A zip with a manifest, written file by file."""

    def __init__(self, path):
        self.zip, self.files = zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1), {}
        self.add(MARKER, b"Every number in this file is invented. Nothing here is evidence.\n")

    def add(self, name, data):
        self.zip.writestr(name, data, zipfile.ZIP_STORED if name.endswith(".npz") else zipfile.ZIP_DEFLATED)
        self.files[name] = dict(size=len(data), sha256=sha(data))
        return self.files[name]

    def close(self, **manifest):
        self.zip.writestr("MANIFEST.json", json.dumps(dict(manifest, files=self.files)))
        self.zip.close()


class Images:
    """Invented predicted classes. Models agree more than by chance, because difficulty and the likely wrong class belong to the image."""

    def __init__(self, y, seed):
        r = np.random.default_rng(seed)
        self.y, self.r, self.hard, self.usual = y, r, r.normal(size=len(y)), r.integers(1, 100, len(y))

    def predict(self, acc, n=1):
        z = 0.85 * self.hard + math.sqrt(1 - 0.85**2) * self.r.normal(size=(n, len(self.y)))
        wrong = np.where(self.r.random((n, len(self.y))) < 0.6, self.usual, self.r.integers(1, 100, (n, len(self.y))))
        good = z < ndtri(np.clip(acc, 1e-6, 1 - 1e-6)).reshape(-1, 1)
        return np.where(good, self.y, (self.y + wrong) % 100).astype(np.uint8)


def confidence(r, good):
    c = np.clip(np.where(good, 0.75, 0.45) + r.normal(0, 0.17, good.shape), 0.02, 0.9999).astype(np.float32)
    return c, np.maximum(-np.log(c) * (1 + 1.5 * (1 - c)), 1e-4).astype(np.float32)


def frozen_accuracy(m, t, s):
    i = NUMBER.get(t, 0)
    if t == "clean":
        return 0.76 - 0.04 * m
    return 0.76 - 0.04 * m - (0.02 + 0.008 * (i % 5) if s == 1 else 0.14 + 0.022 * ((7 * i) % 15))


def benefit(m, c, t, s, setting, r):
    """A made-up benefit: adapting helps on strong shifts with mixed classes, and harms on skewed streams."""
    batch, mix, strength, _ = setting.split("|")
    lost = 0.78 - frozen_accuracy(m, t, s)
    gain = lost * dict(large_iid=0.55, small=0.45, tiny=0.32)[batch] * (1 + 0.1 * (strength == "aggressive")) - 0.012
    harm = dict(iid=0.0, imbalanced=0.05, single_class=0.09)[mix] * (1.8 if strength == "aggressive" else 1.0) * dict(tent=1.0, eata=0.7, sar=0.35, poem=0.3, clean=0.5)[c]
    return gain * dict(tent=1, eata=1.05, sar=1.1, poem=0.8, clean=0)[c] - harm + 0.01 * math.sin(3 * NUMBER.get(t, 0)) + r.normal(0, 0.008)


def features(r, b, t, s, a0, still):
    """11 numbers that carry the benefit, with a part that depends on the type and noise."""
    shift = 0.02 * math.cos(5 * NUMBER.get(t, 0))
    e = r.normal(0, 0.012, 11)
    z = [2.2 - 2 * a0 + e[0], a0 + 0.05 + e[1], 0.95 + e[2] / 4, 2.2 - 2 * (a0 + b) + shift + e[3], a0 + b + 0.1 + shift + e[4], 0.95 + b / 4 + e[5] / 4, -b / 4 + e[6] / 4,
         2 * b + shift + e[7], 0.4 + b + e[8], 0.1 - b + shift + e[9], 0.0 if still else 0.5 + abs(b) + abs(e[10])]
    return [float(x) for x in z]


def poem_record(r, kind, images, batch):
    steps = 0 if images < 100 else 4
    return dict(loss=kind, steps=steps, skipped_steps=0, samples_kept=steps * batch, samples_before_first_step=batch if steps else None, eps_end=float(r.normal()), log_wealth_max=float(abs(r.normal(0, 4))),
                first_alarm=None, loss_not_finite=False)


SRC = dict(acc=0.7, n=5000, ac=0.7, t_mc=0.5, t_ne=-1.0, T=1.1, ac_ts=0.7, t_mc_ts=0.5, t_ne_ts=-1.0)


def draw(r, by_class, setting):
    batch, mix = setting.split("|")[:2]
    pool = np.concatenate([r.choice(c, 20, replace=False) for c in by_class])
    r.shuffle(pool)
    rest, n = np.setdiff1d(np.arange(10000), pool), 4 * BATCH[batch]
    if mix == "single_class":
        k = r.integers(100)
        stream = r.choice(np.setdiff1d(by_class[k], pool), n)
    else:
        stream = r.choice(rest, n, replace=False)
    return pool, stream


def cell(model, seed, cond, method, k0, ka, Z, digest, r, poem=None, still=None):
    a0, aa = float(np.float32(k0 / 2000)), float(np.float32(ka / 2000))
    return dict(invented=True, benchmark="cifar100c", model=model, stream_seed=seed, condition=cond, method=method, a0=a0, a_adapted=aa, B=aa - a0, k0=int(k0), ka=int(ka), Z=Z, Z_names=Z_NAMES,
                draw_sha=digest, steps_without_a_reliable_image=still, src=SRC if method in CANDS and not cond.startswith("clean") else None, poem=poem, attempts=1, seconds=1.0, seconds_extra=1.0, finished_at=0.0, **ENV)


def job(pred, model, seed, y, by_class, y_held, frozen, draws, not_finite):
    """One model and stream seed: arrays into the predictions zip, records returned by block; the POEM and AETTA units of these conditions."""
    late, session = {}, session_of(model, seed)
    m, out, lines = MODELS.index(model), {"cells.jsonl": b"", "estimates.jsonl": b"", "morpheus.jsonl": b""}, []
    for b, block in enumerate(BLOCK_NAMES):
        t, s = block.rsplit("_s", 1)
        r, img, f0 = np.random.default_rng([1, m, seed, b]), Images(y, [2, m, b]), frozen[block]
        img.r, held = r, Images(y_held, [3, m])
        held.r = r
        conds, A, rows, est, mor, basic = [f"{t}|s{s}|{x}" for x in SETTINGS], {k: [] for k in ("pool", "stream", "f0", "fa", "clean", "block")}, [], [], [], []
        for i, (x, cond) in enumerate(zip(SETTINGS, conds)):
            pool, stream = draws[seed, cond]
            digest, strength = draw_sha(stream, pool, BATCH[x.split("|")[0]]), x.split("|")[2]
            acc = np.clip([f0["accuracy"] + benefit(m, c, t, int(s), x, r) for c in METHODS], 0.02, 0.98)
            on_block = img.predict(acc, 4)
            fa = on_block[:, pool]
            change = r.random(fa.shape) < 0.002
            fa = np.where(change, (fa + 1) % 100, fa).astype(np.uint8)
            yp, p0 = y[pool], f0["pred"][pool]
            k0, ka = int((p0 == yp).sum()), (fa == yp).sum(1)
            for v, k in ((pool, "pool"), (np.pad(stream, (0, 800 - len(stream)), constant_values=65535), "stream"), (p0, "f0"), (fa, "fa"),
                         (held.predict(0.74 - 0.04 * m + 0.25 * (acc[:3] - f0["accuracy"]), 3), "clean"), (on_block[:3], "block")):
                A[k].append(v)
            for j, c in enumerate(METHODS):
                never = c == "sar" and x == "tiny|single_class|mild|r0" and s == "5"
                Z = features(r, (ka[j] - k0) / 2000, t, int(s), k0 / 2000, never)
                if (model, seed, cond, c) in not_finite:
                    Z[3] = math.nan
                rows.append(cell(model, seed, cond, c, k0, ka[j], Z, digest, r, poem_record(r, "full", len(stream), BATCH[x.split("|")[0]]) if c == "poem" else None,
                                 (STEPS[strength] if never else 0) if c in ("eata", "sar") else None))
            if i < 8:
                q = np.where(r.random(2000) < 0.01, (fa[3] + 3) % 100, fa[3]).astype(np.uint8)
                basic.append(cell(model, seed, cond, "poem_basic", k0, (q == yp).sum(), features(r, (int((q == yp).sum()) - k0) / 2000, t, int(s), k0 / 2000, False), digest, r, poem_record(r, "basic", 800, 200)))
                A.setdefault("basic", []).append(q)
            for c, k in zip(("frozen", *CANDS), (k0, *ka[:3])):
                a = k / 2000
                e = dict(zip(PUB.KEYS, (a + r.normal(0, 0.03, len(PUB.KEYS))).tolist()))
                e.update(ac=a, ac_ts=-a, doc=0.1 if c == "frozen" else 0.2, cot_ts=0.2 if c == "frozen" else 0.1)
                own = e.pop("aetta")
                est.append(dict(invented=True, condition=cond, method=c, **e, aetta=math.nan, aetta_random_seed=None))
                late.setdefault(("a", block), []).append(dict(invented=True, condition=cond, method=c, aetta=math.nan if (model, seed, cond, c) in not_finite else own,
                                                              aetta_random_seed=int(sha(f"{model}|{seed}|{cond}|{c}".encode())[:8], 16), session=session))
            for which, n in (("stream", len(stream)), ("pool", 2000)):
                q = dict(zip(("ENT", "NC1_app", "NC1_text", "NC2a", "NC2b", "NC3", "NC4", "NC5"), (abs(1.1 - k0 / 2000 + r.normal(0, 0.06, 8)) + [0, 3, 90, 0, 0, 0, 0, 0]).tolist()))
                k = 1 if which == "stream" and "single" in cond and i % 5 == 0 else min(90, n)
                if k < 3:
                    q["NC2b"] = math.nan
                mor.append(dict(invented=True, condition=cond, set=which, n=n, k=k, classes_with_one_image=0, **q))
        f0p, fap = np.stack(A["f0"]), np.stack(A["fa"])
        yy, P = y[np.stack(A["pool"])].astype(np.uint8), np.stack(A["pool"])
        cf, ef = f0["conf"][P], f0["entropy"][P]
        ca, ea = confidence(r, fap == yy[:, None])
        u = np.where(np.arange(800)[None] < np.array([4 * BATCH[x.split("|")[0]] for x in SETTINGS])[:, None], 0.5, np.nan).astype(np.float32)
        info = pred.add(f"outputs/{model}/seed{seed}/{block}.npz", npz(condition=np.array(conds), method=np.array(CANDS), pool=P.astype(np.uint16), y=yy, stream=np.stack(A["stream"]).astype(np.uint16),
                        stream_len=np.array([4 * BATCH[x.split("|")[0]] for x in SETTINGS], np.uint16), f0_pred=f0p, f0_conf=cf, f0_entropy=ef.astype(np.float16), fa_pred=fap[:, :3], fa_conf=ca[:, :3], fa_entropy=ea[:, :3].astype(np.float16),
                        clean_pred=np.stack(A["clean"]), block_pred=np.stack(A["block"])))
        rows = {(q["condition"], q["method"]): dict(q, session=session) for q in rows + basic}
        late["p", block] = ([rows[c] for c in planned_poem(block)], dict(condition=np.array(conds), fa_pred=fap[:, 3], fa_conf=ca[:, 3], fa_entropy=ea[:, 3].astype(np.float16), poem_u=u, poem_eps=0 * u, poem_logwealth=0 * u,
                            basic_pred=np.stack(A["basic"]), bn=np.zeros((32, VALUES[model]), np.float32), basic_bn=np.zeros((8, VALUES[model]), np.float32)))
        files = {f"outputs/{model}/seed{seed}/{block}.npz": info, f"weights/{model}/seed{seed}/{block}.npz": dict(size=1, sha256="0" * 64)}
        for name, v in (("cells.jsonl", [rows[c] for c in planned_cells(block)]), ("estimates.jsonl", est), ("morpheus.jsonl", mor)):
            data = jsonl(v)
            out[name] += data
            files[f"records/{model}/seed{seed}/blocks/{block}/{name}"] = dict(size=len(data), sha256=sha(data))
        lines.append(dict(block=block, conditions=32, cells=96, files=files, session=session, finished_at=0.0))
    return out, lines, late


def session_of(model, seed):
    """Invented label of the session that made a grid job."""
    letters = SESSION_OF["R1"] if model == RESNET else SESSION_OF["R2"] + SESSION_OF["R7"]
    return "1nvente" + letters[seed]


def late_unit(res, pred, part, model, seed, block, late):
    """One block of POEM (one pass) or AETTA, whose records were made up together with the grid job."""
    if part in AETTA_PARTS:
        name = f"extras/aetta/{model}/seed{seed}/{block}.jsonl"
        return {name: res.add(name, jsonl(late["a", block]))}
    base, (rows, arrays) = f"extras/poem_grid/{model}/seed{seed}/{block}", late["p", block]
    return {base + ".jsonl": res.add(base + ".jsonl", jsonl(rows)), base + ".npz": pred.add(base + ".npz", npz(**arrays))}


def frozen_block(m, b, block, y, final):
    t, s = block.rsplit("_s", 1)
    img = Images(y, [2, m, b])
    img.r = np.random.default_rng([4, m, b])
    acc = frozen_accuracy(m, t, int(s))
    ck = img.predict(acc - 0.25 * (1 - np.linspace(0.3, 1, 20)), 20)
    conf, ent = confidence(img.r, ck[-1] == y)
    return dict(pred=ck[-1], conf=conf, entropy=ent, checkpoint_pred=ck, accuracy=float((ck[-1] == y).mean()))


def clean_stream_unit(res, pred, model, seed, y, by_class, y_held):
    m, r, rows, K = MODELS.index(model), np.random.default_rng([5, MODELS.index(model), seed]), [], {k: [] for k in ("pool", "stream", "n", "clean")}
    held = Images(y_held, [3, m])
    held.r = r
    for x in SETTINGS:
        pool, stream = draw(r, by_class, x)
        k0 = int(2000 * (0.76 - 0.04 * m)) + int(r.integers(-20, 20))
        for c in CANDS:
            rows.append(cell(model, seed, f"clean|s0|{x}", c, k0, k0 - int(r.integers(0, 200)), features(r, -0.05, "clean", 0, k0 / 2000, False), draw_sha(stream, pool, BATCH[x.split("|")[0]]), r, None, 0 if c != "tent" else None))
        for k, v in (("pool", pool), ("stream", np.pad(stream, (0, 800 - len(stream)), constant_values=65535)), ("n", len(stream)), ("clean", held.predict(np.array([0.72, 0.715, 0.725]) - 0.04 * m + r.normal(0, 0.02, 3), 3))):
            K[k].append(v)
    base = f"extras/clean_streams/{model}/seed{seed}"
    return {base + ".jsonl": res.add(base + ".jsonl", jsonl(rows)),
            base + ".npz": pred.add(base + ".npz", npz(condition=np.array([f"clean|s0|{x}" for x in SETTINGS]), method=np.array(CANDS), pool=np.stack(K["pool"]).astype(np.uint16), stream=np.stack(K["stream"]).astype(np.uint16),
                                                       stream_len=np.array(K["n"], np.uint16), clean_pred=np.stack(K["clean"]), bn=np.zeros((32, 3, VALUES[model]), np.float32)))}


def long_unit(res, pred, model, seed, unit, y, by_class, y_held, frozen):
    stem, group = split_long(unit)
    block = stem.rsplit("_seed", 1)[0]
    t, s = block.rsplit("_s", 1)
    base, runs = np.random.default_rng([6, seed, NUMBER.get(t, 15), int(s)]), long_runs(group)
    pool = np.concatenate([base.choice(c, 20, replace=False) for c in by_class])
    base.shuffle(pool)
    stream = np.setdiff1d(np.arange(10000), pool)
    base.shuffle(stream)
    beside = np.concatenate([base.permutation(5000), base.permutation(5000)[:3000]])
    r = np.random.default_rng([7, seed, NUMBER.get(t, 15), int(s), len(runs), group == "batch4"])
    img, held, f0 = Images(y, [2, 0, 99 if t == "clean" else BLOCK_NAMES.index(block)]), Images(y_held, [3, 0]), frozen[block]
    img.r = held.r = r
    lost = 0.78 - f0["accuracy"]
    gains = [(0.0 if t == "clean" else 0.5 * lost) * (1 if c == "bn" else 1 + 40 * (lr or 0) - 9000 * (lr or 0)**2) - 0.01 * (t == "clean") + r.normal(0, 0.01) for c, lr, _ in runs]
    acc = np.clip(f0["accuracy"] + np.array(gains), 0.02, 0.98)
    on, clean = img.predict(acc, len(runs)), held.predict(0.72 + 0.2 * np.array(gains), len(runs))[:, beside]
    fa, online, yp, ys = on[:, pool], np.where(r.random((len(runs), 8000)) < 0.01, 0, on[:, stream]).astype(np.uint8), y[pool], y[stream]
    k0, rows = int((f0["pred"][pool] == yp).sum()), []
    for i, (c, lr, size) in enumerate(runs):
        a0, aa = k0 / 2000, int((fa[i] == yp).sum()) / 2000
        rows.append(dict(invented=True, benchmark="cifar100c", model=model, type=t, severity=int(s), stream_seed=seed, group=group, method=c, lr=lr, batch=size, a0=a0, a_adapted=aa, B=aa - a0, k0=k0, ka=int((fa[i] == yp).sum()),
                         online_k0=int((f0["pred"][stream] == ys).sum()), online_ka=int((online[i] == ys).sum()), clean_ka=int((clean[i] == y_held[beside]).sum()), update_norm=1.0,
                         steps_without_a_reliable_image=0 if c in ("eata", "sar") else None, poem=dict(poem_record(r, "basic" if c == "poem_basic" else "full", 8000, size), steps=490) if c.startswith("poem") else None, attempts=1, seconds=1.0, finished_at=0.0, **ENV))
    arrays = dict(method=np.array([x[0] for x in runs]), lr=np.array([np.nan if x[1] is None else x[1] for x in runs]), pool=pool.astype(np.uint16), stream=stream.astype(np.uint16), clean_index=beside.astype(np.uint16),
                  f0_pred=f0["pred"][pool], f0_online_pred=f0["pred"][stream], fa_pred=fa, online_pred=online, clean_online_pred=clean)
    if not group.startswith("rates"):
        arrays.update(poem_eps=np.zeros((2, 8000), np.float32), poem_logwealth=np.zeros((2, 8000), np.float32))
    name = f"extras/long_streams/{model}/{unit}"
    files = {name + ".jsonl": res.add(name + ".jsonl", jsonl(rows)), name + ".npz": pred.add(name + ".npz", npz(**arrays))}
    if group == "main":
        q = dict(zip(("ENT", "NC1_app", "NC1_text", "NC2a", "NC2b", "NC3", "NC4", "NC5"), abs(1.1 - f0["accuracy"] + r.normal(0, 0.03, 8)).tolist()))
        n = f"extras/long_streams/{model}/{stem}_morpheus.jsonl"
        files[n] = res.add(n, jsonl([dict(invented=True, type=t, severity=int(s), stream_seed=seed, set="long_stream", n=8000, k=100, classes_with_one_image=0, **q)]))
    return files


def replay_unit(res, pred, model, seed, block, y, frozen, draws):
    m, b, r = MODELS.index(model), BLOCK_NAMES.index(block), np.random.default_rng([8, seed, BLOCK_NAMES.index(block)])
    t, s = block.rsplit("_s", 1)
    img, f0, rows, P = Images(y, [2, m, b]), frozen[block], [], []
    img.r = r
    for x in SETTINGS:
        cond = f"{t}|s{s}|{x}"
        pool, stream = draws[seed, cond]
        p = img.predict(np.array([f0["accuracy"] + 0.9 * benefit(m, "poem", t, int(s), x, r)]), 1)[0][pool]
        k0, ka, n = int((f0["pred"][pool] == y[pool]).sum()), int((p == y[pool]).sum()), 10 if "mild" in x else 50
        rows.append(dict(cell(model, seed, cond, "poem_replay", k0, ka, features(r, (ka - k0) / 2000, t, int(s), k0 / 2000, False), draw_sha(stream, pool, BATCH[x.split("|")[0]]), r, poem_record(r, "full", 800, 8)), eps_by_pass=[0.0] * n, log_wealth_by_pass=[0.0] * n))
        P.append(p)
    base = f"extras/poem_replay/{model}/seed{seed}/{block}"
    return {base + ".jsonl": res.add(base + ".jsonl", jsonl(rows)),
            base + ".npz": pred.add(base + ".npz", npz(condition=np.array([q["condition"] for q in rows]), fa_pred=np.stack(P), fa_conf=np.full((32, 2000), 0.5, np.float32), fa_entropy=np.ones((32, 2000), np.float16)))}


def make(folder, seeds=SEEDS, seeds_two=(), parts=EXTRA_PARTS, part_c=False, not_finite=(), drop_units=()):
    """Returns the paths (results zip, [predictions zips]). not_finite: (model, stream seed, condition, method) that get a feature and an
    AETTA score that are not finite; a method "frozen" concerns the score only. The units of POEM and AETTA exist only for the stream
    seeds that are made. drop_units: (part, model, stream seed, unit) left out."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    r, not_finite = np.random.default_rng(20261228), set(not_finite)
    y, y_held = r.permutation(np.repeat(np.arange(100), 100)), r.permutation(np.repeat(np.arange(100), 50))
    by_class = [np.flatnonzero(y == c) for c in range(100)]
    numbers = np.sort(r.choice(50000, 5000, replace=False))
    use = {MODELS[0]: list(seeds), MODELS[1]: list(seeds_two)}
    res = Out(folder / "kbound_cifar100c_results.zip")
    plan = PLAN.read_text()
    if part_c:
        plan = "\n".join("> Part C: confirmed by the authors on 28 December 2026 (INVENTED, for a rehearsal)" if x.startswith("> Part C:") else x for x in plan.split("\n"))
    res.add("PLAN.md", plan.encode())
    res.add("METHODS.md", METHODS_MD.read_bytes())
    res.add("reference/test_labels.npz", npz(y=y.astype(np.uint8)))
    res.add("reference/data_sha256.json", json.dumps({f"CIFAR-100-C/{t}.npy": "0" * 64 for t in (*TYPES, "labels")}).encode())
    res.add("models/source_split.npz", npz(held_out=numbers.astype(np.uint16), y_held_out=y_held.astype(np.uint8), train=np.setdiff1d(np.arange(50000), numbers).astype(np.uint16)))
    check = dict(check_7=dict(largest_difference_16bit=1e-6, rebuilt_models_equal=True))
    for x, ms in (("A", MODELS[:1]), ("B", MODELS[:1]), ("C", MODELS), ("D", MODELS[1:])):
        res.add(f"sessions/{x}/reports/self_test.json", json.dumps(dict(passed=True)).encode())
        res.add(f"sessions/{x}/reports/timing.json", json.dumps({m: check for m in ms}).encode())
        for m in ms:
            res.add(f"sessions/{x}/reports/gradient_guard_{m}_1nvente{x}.json", json.dumps(dict(passed=True, model=m, session="1nvente" + x, difference_here={"all": 0.001})).encode())
    for m in MODELS:                                      # the extra units are all made by one more invented session
        res.add(f"sessions/A/reports/gradient_guard_{m}_{ENV['session']}.json", json.dumps(dict(passed=True, model=m, session=ENV["session"], difference_here={"all": 0.001})).encode())
    draws = {}
    for s in sorted({*seeds, *seeds_two, *(SEEDS if "R6" in parts else ())}):
        q, ref = np.random.default_rng([9, s]), {}
        for c in ALL_CONDITIONS:
            x = c.split("|", 2)[2]
            if x in SETTINGS:
                draws[s, c] = draw(q, by_class, x)
                ref[c] = draw_sha(draws[s, c][1], draws[s, c][0], BATCH[x.split("|")[0]])
            else:
                ref[c] = "left out, invented"
        res.add(f"reference/draws_seed{s}.json", json.dumps(ref).encode())
    done, preds, jobs = [], [], {}
    pred_sha = {}
    fixed = {"generator": GENERATOR_SHA256, "pub_scores": PUB_SHA256, "PLAN.md": sha(plan.encode()), "METHODS.md": sha(METHODS_MD.read_bytes()), **{k: sha(k.encode()) for k in ("runner", "core", "model_code", "poem", "morpheus", "side_work")}}
    for m, model in enumerate(MODELS):
        name = f"kbound_cifar100c_predictions_{model}.zip"
        pred_sha[name], weights = None, f"invented weights of {model}\n".encode()
        held = Images(y_held, [3, m])
        held.r = np.random.default_rng([10, m])
        ck = held.predict(0.74 - 0.04 * m - 0.25 * (1 - np.linspace(0.3, 1, 20)), 20)
        conf, ent = confidence(held.r, ck[-1] == y_held)
        res.add(f"models/{model}_training.json", json.dumps(dict(model=model, seed=201 + m, attempt=1, recipe={}, epochs=[dict(epoch=e, loss=5 / e, train_accuracy=0.5, seconds=1.0) for e in range(1, 101)],
                held_out_accuracy=float((ck[-1] == y_held).mean()), clean_test_accuracy=0.75, sha256=sha(weights), checkpoints_sha256="0" * 64, environment=ENV, seconds=1.0)).encode())
        units = [(p, *u) for p in EXTRA_PARTS if p in parts for u in planned_units(p) if u[0] == model and (p, *u) not in set(drop_units) and (p in SMALL_PARTS or u[1] in use[model])]
        late = {}
        if not use[model] and not units:
            continue
        pred = Out(folder / name)
        pred.add(f"models/{model}.pt", weights)
        pred.add(f"models/{model}_source.npz", npz(pred=ck[-1], conf=conf, entropy=ent, logits=np.zeros((5000, 100), np.float32), class_mean=np.zeros((100, 512), np.float32), global_mean=np.zeros(512, np.float32)))
        pred.add(f"models/{model}_checkpoint_pred.npz", npz(epoch=np.arange(5, 101, 5).astype(np.uint8), clean_pred=ck))
        frozen = {}
        for b, block in enumerate([*BLOCK_NAMES, "clean_s0"]):
            q = frozen[block] = frozen_block(m, 99 if b == 30 else b, block, y, ck)
            pred.add(f"frozen/{model}/{block}.npz", npz(pred=q["pred"], conf=q["conf"], entropy=q["entropy"], epoch=np.arange(5, 101, 5).astype(np.uint8), checkpoint_pred=q["checkpoint_pred"]))
        for s in use[model]:
            out, lines, late[s] = job(pred, model, s, y, by_class, y_held, frozen, draws, not_finite)
            for n, data in out.items():
                res.add(f"records/{model}/seed{s}/{n}", data)
            res.add(f"records/{model}/seed{s}/blocks.jsonl", jsonl(lines))
            res.add(f"records/{model}/seed{s}/manifest.json", json.dumps(dict(model=model, stream_seed=s, src_f0=SRC, sessions=[dict(ENV, session=session_of(model, s), started_at=0.0, ended_at=1.0, blocks=BLOCK_NAMES)], fixed=dict(
                sha256=dict(fixed, model=sha(weights)), save_logits=False, eval_pool=2000, eval_chunk=512, methods=list(CANDS), benchmark="cifar100c", stream_batches_require_gradient=True, float32_shortcuts_tf32=False,
                aetta_passes=0, test_settings={}))).encode())
            jobs[model, s] = True
        for part, _, s, unit in units:
            files = (late_unit(res, pred, part, model, s, unit, late[s]) if part not in SMALL_PARTS else clean_stream_unit(res, pred, model, s, y, by_class, y_held) if part == "R3" else replay_unit(res, pred, model, s, unit, y, frozen, draws) if part == "R6"
                     else long_unit(res, pred, model, s, unit, y, by_class, y_held, frozen))
            done.append(dict(part=part, model=model, stream_seed=s, unit=unit, files=files, session=ENV["session"], finished_at=0.0, code={n: sha(n.encode()) for n in EXTRA_CODE}))
        pred.close(model=model, settings=dict(benchmark="cifar100c", save_logits=False, aetta_in_grid=False, test={}))
        preds.append(folder / name)
        pred_sha[name] = sha((folder / name).read_bytes())
    if done:
        res.add("extras/extras_done.jsonl", jsonl(done))
    have = {(x["part"], x["model"], x["stream_seed"], x["unit"]) for x in done}
    state = lambda v: "COMPLETE" if all(v) else "INCOMPLETE" if any(v) else "NOT_RUN"  # noqa: E731
    status = {"R0": "COMPLETE", **{p: state([j in jobs for j in v]) for p, v in GRID_JOBS.items()}, **{p: state([(p, *u) in have for u in planned_units(p)]) for p in EXTRA_PARTS}}
    res.close(made_at_utc="invented", settings=dict(benchmark="cifar100c", save_logits=False, aetta_in_grid=False, test={}), status={p: status[p] for p in PARTS}, jobs=[], prediction_zips=pred_sha)
    return folder / "kbound_cifar100c_results.zip", preds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    p.add_argument("--seeds-two", type=int, nargs="*", default=list(SEEDS))
    p.add_argument("--parts", nargs="*", default=list(EXTRA_PARTS), choices=EXTRA_PARTS)
    p.add_argument("--part-c", action="store_true", help="the invented plan says that Part C is confirmed")
    a = p.parse_args()
    if Path(a.out).exists() and any(Path(a.out).iterdir()):
        sys.exit("refused: the folder is not empty")
    r, q = make(a.out, a.seeds, a.seeds_two, a.parts, a.part_c)
    print("INVENTED DATA, NOT EVIDENCE:", r.name, *(x.name for x in q))


if __name__ == "__main__":
    assert LONG and RESNET
    main()
