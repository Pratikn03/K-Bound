"""A grid job: Tent, EATA and SAR for one source model and one stream seed, block by block, with the unchanged generator.

  python run_cells.py guard --model resnet18_s201 --data-root DATA --out RESULTS
  python run_cells.py cells --model resnet18_s201 --seed 0 --data-root DATA --out RESULTS
  python run_cells.py check --model resnet18_s201 --data-root DATA --out RESULTS [--drive DRIVE_FOLDER]

A block (one type and severity, 32 conditions) is saved as a whole; its line in blocks.jsonl is written last. The
same command goes on with the first block that is not finished. Counts and times only are shown: no accuracy, no
benefit, no score. POEM and AETTA are jobs of their own (run_extras.py).
"""
import argparse
import gc
import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

import drive_store as D  # noqa: E402
import kb100_common as K  # noqa: E402
import run_core as C  # noqa: E402
import side_work  # noqa: E402
from kb100_common import say  # noqa: E402
from poem_adapter import SourceEntropies, poem_adapt  # noqa: E402

CODE_FILES = {"generator": None, "runner": "run_cells.py", "core": "run_core.py", "model_code": "source_models.py",
              "poem": "poem_adapter.py", "pub_scores": "pub_scores.py", "morpheus": "morpheus_features.py",
              "side_work": "side_work.py", "PLAN.md": None, "METHODS.md": None}


def fixed_values(st, out, model):
    """What a job may not change once it has started."""
    sha = {}
    for name, file in CODE_FILES.items():
        path = (K.generator_path() if name == "generator" else K.bundle_path(file) if file else K.document_path(name))
        sha[name] = K.sha256(path)
    return {"sha256": dict(sha, model=K.sha256(C.model_file(out, model))), "save_logits": st.save_logits,
            "eval_pool": K.EVAL_POOL, "eval_chunk": K.EVAL_CHUNK, "methods": K.ADAPTERS,
            "benchmark": st.benchmark, "stream_batches_require_gradient": True, "float32_shortcuts_tf32": False,
            "aetta_passes": st.aetta_passes if st.aetta_in_grid else 0, "test_settings": st.raw["test"]}


def aetta_seed(model, seed, condition, method):
    return int(hashlib.sha256(f"{model}|{seed}|{condition}|{method}".encode()).hexdigest()[:8], 16)


def without_counts(ref):
    return {k: v for k, v in ref.items() if k != "class_counts"}


class Bench:
    """One source model on the device, with everything that its cells need."""

    def __init__(self, a, model_name):
        self.a, self.name, self.out, self.st = a, model_name, a.out, K.Settings(a.out)
        st = self.st
        self.G = G = C.load_generator()
        self.P, self.dev = C.load_scores(st), C.setup_device(a.device, a.threads)
        self.env, self.session = C.environment(self.dev), K.session_label(a.out)
        self.guard = C.demand_guard(G, st, a.out, model_name, self.dev, self.env, a.data_root)
        self.model = C.load_model(G, st, a.out, model_name, self.dev)
        self.values = C.check_order_of_values(G, self.model)
        self.tap = C.Tap(G, self.model, st.classes)
        self.images = C.Images(G, st, a.data_root)
        self.y_test = self.images.clean_test()[1]
        split = C.load_arrays(os.path.join(a.out, "models", "source_split.npz"))
        self.y_held, order = split["y_held_out"].astype(int), C.order_held_out(len(split["held_out"]))
        self.x_held = C.to_device(G, C.load_clean(G, st, a.data_root, train=True)[0][split["held_out"]], self.dev)
        self.order_held = order
        self.source = C.load_arrays(os.path.join(a.out, "models", f"{model_name}_source.npz"))
        self.source_entropies = SourceEntropies(self.source["entropy"])          # for POEM
        self.ref0 = self.P.source_reference(C.softmax64(self.source["logits"]), self.y_held)
        self.weight = self.model.fc.weight.detach().cpu().numpy()
        self.block_name = self.x_block = None
        self.keep_raw = False                                # True only in the timing test (check 7)

    # ---- one adapter run ----
    def adapt(self, method, stream, strength, passes=None):
        """Returns (adapted model, update norm, steps without a reliable image, POEM report or None).

        The generator's adapters get the stream marked as requiring a gradient, as in all earlier Colab runs."""
        G, ag = self.G, self.G.AGGRESSIVENESS[strength]
        fresh = [b.detach().clone().requires_grad_(True) for b in stream]
        watched = self.tap.stream(fresh, method)
        try:
            if method.startswith("poem"):
                m, un, rep = poem_adapt(G, self.model, watched, ag["lr"], self.source_entropies,
                                        "basic" if method == "poem_basic" else "full", passes or 1)
            else:
                kw = dict(steps=ag["steps"], lr=ag["lr"])
                if method in ("eata", "sar"):
                    kw["num_classes"] = self.st.classes
                if method == "sar":
                    kw.update(sar_lr=G.SAR_LR, freeze_layer4=G.SAR_FREEZE_LAYER4)
                (m, un), rep = G.TTA_METHODS[method](self.model, watched, **kw), None
        finally:
            low = self.tap.end()[0]
        return m, un, low, rep

    def cell(self, method, stream, ex, ey, a0, k0, strength, passes=None):
        """Adapt, measure on the pool, compute the 11 features. One more try if a feature is not finite."""
        G = self.G
        for attempt in (1, 2):
            t = time.time()
            m, un, low, rep = self.adapt(method, stream, strength, passes)
            aa, ka, logits, pred = self.tap.accuracy(m, ex, ey, True)
            Z = G.evidence_vector(self.model, m, ex, self.st.classes, un)
            seconds = time.time() - t
            if all(K.finite(z) for z in Z) or attempt == 2:
                break
            del m
        row = dict(a0=a0, a_adapted=aa, B=aa - a0, k0=k0, ka=ka, Z=Z, Z_names=K.Z_NAMES,
                   steps_without_a_reliable_image=low, src=None, poem=rep["record"] if rep else None,
                   attempts=attempt, seconds=round(seconds, 3), seconds_extra=0.0)
        return m, row, logits, pred, rep

    def stamp(self, row, condition, method, seed, sha):
        head = dict(benchmark=self.st.benchmark, model=self.name, stream_seed=seed, condition=condition, method=method)
        return {**head, **row, "draw_sha": sha, "finished_at": round(time.time(), 2), "session": self.session,
                **self.env}

    def frozen_file(self, name):
        """The path of a frozen_large file, checked with its SHA-256."""
        rel = f"frozen_large/{self.name}/{name}.npz"
        known = K.read_json(os.path.join(self.out, "models", f"{self.name}_source_files.json"), {}).get(rel)
        return D.fetch(self.out, self.a.drive, rel, known)

    # ---- one condition of the grid ----
    def load_block(self, block):
        if self.block_name != block:
            self.x_block = None
            t, s = K.split_block(block)
            self.block_images = self.images.get(t, s)[0]
            self.x_block = C.to_device(self.G, self.block_images, self.dev)
            self.order_block, self.block_name = C.order_set(t, s), block
            self.frozen_pred = C.load_arrays(os.path.join(self.out, "frozen", self.name, block + ".npz"))["pred"]

    def condition(self, cond, draw, seed, extras=True):
        """All cells of one condition. extras=False leaves out held-out images and whole block (check 4b)."""
        G, P, st = self.G, self.P, self.st
        t, sev, _, _, strength, _ = cond.split("|")
        self.load_block(f"{t}_{sev}")
        stream, ex, ey = draw.real(self.block_images, self.dev)
        a0, k0, z0, p0 = self.tap.accuracy(self.model, ex, ey, False)
        if (p0 != self.frozen_pred[draw.pool]).sum() > len(p0) // 1000:
            raise SystemExit("ERROR: the frozen predictions on a pool differ from those of the whole block in more than "
                             "0.1% of the images. Stop and report this.")
        r = dict(condition=cond, draw=draw, y=ey.numpy().astype(np.uint8), rows=[], frozen=(p0, *C.conf_entropy(z0)),
                 pred=[], conf=[], entropy=[], clean=[], block=[], logits=[], bn=[], references=[without_counts(self.ref0)],
                 aetta={m: (float("nan"), None) for m in ["frozen"] + K.ADAPTERS}, raw=[])
        with_aetta = extras and st.aetta_in_grid
        if with_aetta:
            r["aetta"]["frozen"] = self.aetta(self.model, ex, seed, cond, "frozen", False)
        for method in K.ADAPTERS:
            m, row, logits, pred, _ = self.cell(method, stream, ex, ey, a0, k0, strength)
            t1 = time.time()
            conf, ent = C.conf_entropy(logits)
            for k, v in (("pred", pred), ("conf", conf), ("entropy", ent), ("bn", C.adapted_vector(G, m)),
                         ("logits", C.as_float16(logits)), ("raw", logits if self.keep_raw else None)):
                r[k].append(v)
            if extras:
                zh, ph = C.predict(G, m, self.x_held, self.order_held, True)
                row["src"] = without_counts(P.source_reference(C.softmax64(zh), self.y_held))
                r["references"].append(row["src"])
                r["clean"].append(ph)
                r["block"].append(C.predict(G, m, self.x_block, self.order_block, True, logits=False)[1])
            if with_aetta:
                r["aetta"][method] = self.aetta(m, ex, seed, cond, method, True)
            row["seconds_extra"] = round(time.time() - t1, 3)
            r["rows"].append(self.stamp(row, cond, method, seed, draw.sha))
            del m
        return r

    def aetta(self, model, ex, seed, cond, method, train_mode):
        number = aetta_seed(self.name, seed, cond, method)
        return self.P.aetta(self.G, model, ex, self.st.classes, number, train_mode), number


# ---- a finished block ---------------------------------------------------------------------------
def fill(rows, places, kind, empty):
    out = np.full((len(rows), places), empty, kind)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def block_arrays(results):
    """The arrays of outputs/<model>/seed<S>/<block>.npz (PLAN.md, F5)."""
    R, stack = results, lambda k, kind: np.stack([np.stack(r[k]) for r in results]).astype(kind)  # noqa: E731
    frozen = lambda i, kind: np.stack([r["frozen"][i] for r in R]).astype(kind)  # noqa: E731
    a = dict(condition=np.array([r["condition"] for r in R]), method=np.array(K.ADAPTERS),
             pool=np.stack([r["draw"].pool for r in R]).astype(np.uint16), y=np.stack([r["y"] for r in R]),
             stream=fill([r["draw"].stream for r in R], K.STREAM_PLACES, np.uint16, K.UNUSED),
             stream_len=np.array([len(r["draw"].stream) for r in R], np.uint16),
             f0_pred=frozen(0, np.uint8), f0_conf=frozen(1, np.float32), f0_entropy=frozen(2, np.float16),
             fa_pred=stack("pred", np.uint8), fa_conf=stack("conf", np.float32), fa_entropy=stack("entropy", np.float16),
             clean_pred=stack("clean", np.uint8), block_pred=stack("block", np.uint8))
    return a


class Finisher:
    """Finishes blocks beside the GPU: estimates in helper programs, then the files, then the line of the block."""

    def __init__(self, bench, seed, n_helpers):
        self.b, self.seed = bench, seed
        self.pool = side_work.helpers(n_helpers, bench.weight, bench.source["class_mean"])
        self.writer, self.waiting = ThreadPoolExecutor(1), []

    def tasks(self, block, results):
        path = self.b.frozen_file(block)
        return [dict(condition=r["condition"], frozen=path, pool=r["draw"].pool, stream=r["draw"].stream,
                     logits=np.stack(r["logits"]), references=r["references"], aetta=r["aetta"]) for r in results]

    def hand_over(self, block, results, on_done):
        futures = [self.pool.submit(side_work.condition_rows, t) for t in self.tasks(block, results)]
        self.waiting.append(self.writer.submit(self.write, block, results, futures, on_done))
        while len(self.waiting) > 2:                         # at most two blocks wait in memory
            self.waiting.pop(0).result()
        for w in [w for w in self.waiting if w.done()]:
            self.waiting.remove(w)
            w.result()

    def write(self, block, results, futures, on_done):
        b, seed = self.b, self.seed
        done = [f.result() for f in futures]
        path = lambda rel: os.path.join(b.out, rel)  # noqa: E731
        names = []
        if b.st.save_logits:
            names.append(K.array_file("outputs_large", b.name, seed, block))
            C.save_arrays(path(names[-1]), logits=np.stack([np.stack(r["logits"]) for r in results]))
        names.append(K.array_file("weights", b.name, seed, block))
        C.save_arrays(path(names[-1]), bn=np.stack([np.stack(r["bn"]) for r in results]))
        names.append(K.array_file("outputs", b.name, seed, block))
        C.save_arrays(path(names[-1]), **block_arrays(results))
        by_name = {(x["condition"], x["method"]): x for r in results for x in r["rows"]}
        cells = [by_name[c] for c in K.cell_names([r["condition"] for r in results])]
        for name, rows in zip(K.RECORD_FILES, (cells, [x for e, _ in done for x in e], [x for _, m in done for x in m])):
            names.append(K.record_file(b.name, seed, block, name))
            K.write_lines(path(names[-1]), rows)
        K.append_line(path(K.block_list_file(b.name, seed)),
                      {"block": block, "conditions": len(results), "cells": len(cells),
                       "files": K.describe_files(b.out, names), "session": b.session,
                       "finished_at": round(time.time(), 2)})
        on_done(block)

    def close(self):
        try:
            while self.waiting:
                self.waiting.pop(0).result()
        finally:
            self.writer.shutdown(wait=True, cancel_futures=True)
            self.pool.shutdown(wait=False, cancel_futures=True)


def stop_if_alone(a):
    if a.parent and os.getppid() != a.parent:
        raise SystemExit("The program that started this worker has ended; stopping. Finished blocks are saved.")


def with_second_try(bench, what, work):
    """One more try after an error of the GPU, then stop."""
    for attempt in (1, 2):
        try:
            return work()
        except RuntimeError as e:
            if attempt == 2:
                raise
            say(f"{what}: error, trying once more: {str(e)[:300]}")
        gc.collect()                                         # outside the handler, so that its memory is free again
        bench.tap.mode = None
        if bench.dev == "cuda":
            bench.G.torch.cuda.empty_cache()
        time.sleep(20 if bench.dev == "cuda" else 1)


class Manifest:
    def __init__(self, bench, seed):
        self.path = os.path.join(bench.out, K.job_dir(bench.name, seed), "manifest.json")
        self.man = K.read_json(self.path) or {"model": bench.name, "stream_seed": seed, "sessions": []}
        fixed, old = fixed_values(bench.st, bench.out, bench.name), self.man.get("fixed")
        if old is not None and old != fixed:
            raise SystemExit(f"ERROR: {K.job_name(bench.name, seed)} was started with other files or settings. "
                             "Use the same code zip as at the first start.")
        self.man.update(fixed=fixed, src_f0=without_counts(bench.ref0))
        mine = [s for s in self.man["sessions"] if s["session"] == bench.session
                and all(s[k] == v for k, v in bench.env.items())]
        if not mine:
            mine = [dict(session=bench.session, **bench.env, started_at=round(time.time(), 1), ended_at=None, blocks=[])]
            self.man["sessions"] += mine
        self.entry = mine[0]
        self.save()

    def save(self):
        K.write_json(self.path, self.man)

    def block_done(self, block):
        self.entry["blocks"].append(block)
        self.entry["ended_at"] = round(time.time(), 1)
        self.save()


def helper_count(a):
    return a.helpers or max(1, min(16, (os.cpu_count() or 2) - 2) if a.device == "cuda" else 2)


def run_cells(a):
    job = K.job_name(a.model, a.seed)
    lock = K.Lock(a.out, job)
    if not lock.take(wait=900):
        raise SystemExit(f"ERROR: another program is already working on {job}.")
    st = K.Settings(a.out)
    order = st.block_list()
    done = K.finished(a.out, K.block_list_file(a.model, a.seed))
    todo = [b for b in order if b not in done]
    say(f"[{job}] {len(order) - len(todo)} of {len(order)} blocks already done")
    if not todo:
        return
    b = Bench(a, a.model)
    man = Manifest(b, a.seed)
    say(f"[{job}] {b.env['device_name']}, torch {b.env['torch']}; gradient check passed")
    draws = C.grid_draws(b.G, a.seed, b.y_test, b.images.labels(), st.classes)
    C.check_draws(a.out, a.seed, draws)
    fin, t0, n = Finisher(b, a.seed, helper_count(a)), time.time(), 0
    try:
        for block in todo:
            results = []
            for cond in st.conditions_of(block):
                stop_if_alone(a)
                results.append(with_second_try(b, f"[{job}] {cond}", lambda: b.condition(cond, draws[cond], a.seed)))
            fin.hand_over(block, results, man.block_done)
            n += 1
            if b.dev == "cuda":
                b.G.torch.cuda.empty_cache()
            say(f"[{job}] block {len(order) - len(todo) + n} of {len(order)} computed, "
                f"{(time.time() - t0) / n / 60:.1f} min per block, time left {K.hours((len(todo) - n) * (time.time() - t0) / n)}")
    finally:
        fin.close()
    say(f"[{job}] finished: {len(order)} of {len(order)} blocks")


# ---- a later session against the first (check 4b) -----------------------------------------------
CHECKED = ["large_iid|iid|mild|r0", "small|iid|aggressive|r0"]
SAME_SHARE, SAME_CORRECT = 0.999, 2                          # limits for another machine (PLAN.md, F5)
NOT_REPEATED = ("ERROR: this session does not reproduce the stored cells. Nothing more is computed. "
                "Bring the reports back.")


def check_conditions(st, block):
    """Two finished conditions; in tests with chosen conditions the first and the last of them."""
    have, t = st.conditions_of(block), "|".join(st.conditions_of(block)[0].split("|")[:2])
    want = [f"{t}|{x}" for x in CHECKED]
    return want if all(w in have for w in want) else sorted({have[0], have[-1]}, key=have.index)


def judge_session(rows, same_machine):
    """equal / warning / stop, from the comparison rows (PLAN.md, D4b)."""
    if all(r["equal"] for r in rows):
        return "equal"
    if not same_machine:
        return "warning"
    close = all(r["same_predictions"] >= SAME_SHARE and r["difference_in_correct_images"] <= SAME_CORRECT for r in rows)
    return "warning" if close else "stop"


def check_session(a):
    """Compute two finished conditions of an earlier session again and compare them with the stored ones."""
    st, session = K.Settings(a.out), K.session_label(a.out)
    path = os.path.join(a.out, "reports", f"session_check_{session}.json")
    report = K.read_json(path) or {}
    if a.model in report:
        if report[a.model]["verdict"] == "stop":            # this machine failed the check before: it may not go on now
            raise SystemExit(NOT_REPEATED)
        return
    for seed in K.SEEDS:
        lines = [x for x in K.finished(a.out, K.block_list_file(a.model, seed)).values() if x["session"] != session]
        if lines:
            line = lines[0]
            break
    else:
        say(f"[{a.model}] no block of an earlier session: nothing to compare.")
        return
    b, block = Bench(a, a.model), line["block"]
    rel = K.array_file("outputs", a.model, seed, block)
    old = C.load_arrays(D.fetch(a.out, a.drive, rel, line["files"][rel]))
    cells = {(r["condition"], r["method"]): r for r in
             K.read_lines(os.path.join(a.out, K.record_file(a.model, seed, block, "cells.jsonl")))}
    draws = C.grid_draws(b.G, seed, b.y_test, b.images.labels(), st.classes)
    C.check_draws(a.out, seed, draws)
    names, rows = list(old["condition"]), []
    for cond in check_conditions(st, block):
        r = with_second_try(b, cond, lambda: b.condition(cond, draws[cond], seed, extras=False))
        for row in r["rows"]:
            m, was = row["method"], cells[cond, row["method"]]
            i = K.ADAPTERS.index(m)
            now, then = r["pred"][i], old["fa_pred"][names.index(cond), i]
            gaps = [0.0 if x == y or (x != x and y != y) else abs(x - y) for x, y in zip(row["Z"], was["Z"])]
            rows.append({"condition": cond, "method": m, "same_predictions": float((now == then).mean()),
                         "difference_in_correct_images": abs(row["ka"] - was["ka"]),
                         "largest_difference_in_features": max(gaps),
                         "equal": bool((now == then).all() and row["ka"] == was["ka"] and max(gaps) == 0.0)})
    then = next(iter(cells.values()))
    keys = ("device_name", "torch", "cuda", "cudnn")
    same = all(then[k] == b.env[k] for k in keys)
    verdict = judge_session(rows, same)
    report[a.model] = {"verdict": verdict, "block": block, "stream_seed": seed, "same_gpu_type_and_versions": same,
                       "earlier": {k: then[k] for k in keys + ("session",)}, "now": b.env, "rows": rows}
    K.write_json(path, report)
    worst = min(r["same_predictions"] for r in rows)
    say(f"[{a.model}] two finished conditions computed again: "
        + ("equal in every number." if verdict == "equal" else
           f"not equal ({worst:.3%} of the predicted classes agree in the worst case; "
           f"{'the same' if same else 'another'} GPU type and versions)."))
    if verdict == "stop":
        raise SystemExit(NOT_REPEATED)


def arguments(doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--drive", help="the whole folder of the run on Drive")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--helpers", type=int, default=0, help="number of helper programs for the processor work")
    p.add_argument("--parent", type=int, default=0, help="stop if this process ends (set by launch_all.py)")
    return p


def main():
    p = arguments(__doc__)
    p.add_argument("what", choices=["guard", "cells", "check"])
    p.add_argument("--model", choices=list(K.MODELS), required=True)
    p.add_argument("--seed", type=int, choices=K.SEEDS)
    a = p.parse_args()
    if a.what == "cells":
        if a.seed is None:
            p.error("--seed is needed")
        run_cells(a)
    elif a.what == "check":
        check_session(a)
    else:
        st, G = K.Settings(a.out), C.load_generator()
        dev = C.setup_device(a.device, a.threads)
        r = C.demand_guard(G, st, a.out, a.model, dev, C.environment(dev), a.data_root)
        say(f"PASSED {a.model}: gradients differ from the 64-bit reference by {r['difference_here']['all']:.4%} here and "
            f"by {r['difference_cpu_32bit']['all']:.4%} in 32-bit on the processor (limit 2%).")


if __name__ == "__main__":
    main()
