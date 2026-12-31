"""A job of an extra part: one source model and one stream seed (PLAN.md, F6 and the amendment of 28 December 2026).

  python run_extras.py --part R1p --model resnet18_s201 --seed 0 --data-root DATA --out RESULTS --drive DRIVE_FOLDER
  parts: R1p, R2p, R7p  POEM, one pass, on the conditions of the grid
         R1a, R2a, R7a  AETTA, from the stored weights of a finished grid job of any session
         R3 clean streams, R5, R5p and R5x long streams, R6 POEM-style with replay

A unit (one block; for R3 one stream seed; for R5, R5p and R5x one stream and group) is saved as a whole; its line in
extras/extras_done.jsonl is written last. Counts and times only are shown.
"""
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

import drive_store as D  # noqa: E402
import kb100_common as K  # noqa: E402
import run_core as C  # noqa: E402
import side_work  # noqa: E402
from kb100_common import say  # noqa: E402
from poem_adapter import poem_adapt  # noqa: E402
from run_cells import SAME_CORRECT, SAME_SHARE, Bench, arguments, fill, stop_if_alone, with_second_try  # noqa: E402


def finish_unit(b, part, seed, unit, files):
    K.append_line(os.path.join(b.out, K.EXTRAS_LIST),
                  {"part": part, "model": b.name, "stream_seed": seed, "unit": unit,
                   "files": K.describe_files(b.out, files), "session": b.session, "finished_at": round(time.time(), 2),
                   "code": b.code})


# ---- R3: clean streams --------------------------------------------------------------------------
def clean_streams(b, a, seed, unit):
    images, y = b.images.clean_test()
    rows, res = [], {k: [] for k in ("condition", "pool", "stream", "clean", "bn")}
    for cond, draw in C.clean_draws(b.G, seed, y, b.st.classes).items():
        if b.st.conditions is not None and K.suffixes().index(cond.split("|", 2)[2]) not in b.st.conditions:
            continue                                       # tests with chosen conditions only
        stop_if_alone(a)

        def one():
            stream, ex, ey = draw.real(images, b.dev)
            a0, k0, _, _ = b.tap.accuracy(b.model, ex, ey, False)
            cells, clean, bn = [], [], []
            for method in K.ADAPTERS:
                m, row, _, _, _ = b.cell(method, stream, ex, ey, a0, k0, cond.split("|")[4])
                t = time.time()
                clean.append(C.predict(b.G, m, b.x_held, b.order_held, True, logits=False)[1])
                bn.append(C.adapted_vector(b.G, m))
                row["seconds_extra"] = round(time.time() - t, 3)
                cells.append(b.stamp(row, cond, method, seed, draw.sha))
            return cells, clean, bn

        cells, clean, bn = with_second_try(b, cond, one)
        rows += cells
        for k, v in (("condition", cond), ("pool", draw.pool), ("stream", draw.stream), ("clean", clean), ("bn", bn)):
            res[k].append(v)
    names = K.extra_files("R3", b.name, seed, unit)
    C.save_arrays(os.path.join(b.out, names[1]), condition=np.array(res["condition"]), method=np.array(K.ADAPTERS),
                  pool=np.stack(res["pool"]).astype(np.uint16),
                  stream=fill(res["stream"], K.STREAM_PLACES, np.uint16, K.UNUSED),
                  stream_len=np.array([len(s) for s in res["stream"]], np.uint16),
                  clean_pred=np.stack([np.stack(c) for c in res["clean"]]), bn=np.stack([np.stack(c) for c in res["bn"]]))
    K.write_lines(os.path.join(b.out, names[0]), rows)
    return names


# ---- R5, R5p, R5x: long streams -----------------------------------------------------------------
def long_run(b, method, lr, stream, beside, ex, ey):
    """One adapter on one long stream, seen once. Online and clean classes come from before each update."""
    G = b.G
    for attempt in (1, 2):
        t = time.time()
        watched = b.tap.stream(stream, method, keep_online=True, beside=beside)
        try:
            if method.startswith("poem"):
                m, un, rep = poem_adapt(G, b.model, watched, lr, b.source_entropies,
                                        "basic" if method == "poem_basic" else "full")
            else:
                kw = dict(steps=1, lr=lr)
                if method in ("eata", "sar"):
                    kw["num_classes"] = b.st.classes
                if method == "sar":
                    kw.update(sar_lr=G.SAR_LR, freeze_layer4=G.SAR_FREEZE_LAYER4)
                (m, un), rep = G.TTA_METHODS[method](b.model, watched, **kw), None
        finally:
            low, online, clean = b.tap.end()
        aa, ka, logits, pred = b.tap.accuracy(m, ex, ey, True)
        if np.isfinite(logits).all() or attempt == 2:
            break
    row = dict(a_adapted=aa, ka=ka, update_norm=un, steps_without_a_reliable_image=low,
               poem=rep["record"] if rep else None, attempts=attempt, seconds=round(time.time() - t, 3))
    return row, pred, online, clean, rep["arrays"] if rep else None


def long_stream(b, a, seed, unit):
    st, (block, group) = b.st, K.split_long(unit)
    t, sev = K.split_block(block)
    images, y = b.images.get(t, sev)
    pool, stream = C.draw_long_stream(y, st.classes, seed, t, sev)
    beside = C.draw_clean_beside(seed, t, sev)
    if st.long_images:                                     # tests only: shorter streams
        stream, beside = stream[:st.long_images], beside[:st.long_images]
    x, ex = C.to_device(b.G, images[stream], b.dev), C.to_device(b.G, images[pool], b.dev)
    ey, xc = b.G.torch.tensor(y[pool]), b.x_held[b.G.torch.as_tensor(beside, device=b.dev)]
    a0, k0, _, f0_pred = b.tap.accuracy(b.model, ex, ey, False)
    f0_online = C.load_arrays(os.path.join(b.out, "frozen", b.name, block + ".npz"))["pred"][stream]
    y_stream, y_clean, rows, res = y[stream], b.y_held[beside], [], {"fa": [], "online": [], "clean": [], "mon": []}
    runs = K.long_runs(group)
    for method, lr, size in runs:
        stop_if_alone(a)
        row, pred, online, clean, monitor = with_second_try(b, f"{unit}, {method}", lambda: long_run(
            b, method, lr, C.CutBatches(x, size), C.CutBatches(xc, size, gradient=False), ex, ey))
        head = dict(benchmark=st.benchmark, model=b.name, type=t, severity=sev, stream_seed=seed, group=group,
                    method=method, lr=lr, batch=size, a0=a0, B=row["a_adapted"] - a0, k0=k0,
                    online_k0=int((f0_online == y_stream).sum()), online_ka=int((online == y_stream).sum()),
                    clean_ka=int((clean == y_clean).sum()))
        rows.append({**head, **row, "finished_at": round(time.time(), 2), "session": b.session, **b.env})
        for k, v in (("fa", pred), ("online", online), ("clean", clean)):
            res[k].append(v)
        if monitor is not None:
            res["mon"].append(monitor)
    arrays = dict(method=np.array([r[0] for r in runs]), lr=np.array([np.nan if r[1] is None else r[1] for r in runs]),
                  pool=pool.astype(np.uint16), stream=stream.astype(np.uint16), clean_index=beside.astype(np.uint16),
                  f0_pred=f0_pred, f0_online_pred=f0_online, fa_pred=np.stack(res["fa"]),
                  online_pred=np.stack(res["online"]), clean_online_pred=np.stack(res["clean"]))
    if group in ("main", "batch4"):
        arrays.update(poem_eps=np.stack([m["eps"] for m in res["mon"]]).astype(np.float32),
                      poem_logwealth=np.stack([m["log_wealth"] for m in res["mon"]]).astype(np.float32))
    names = K.extra_files("R5", b.name, seed, unit)
    C.save_arrays(os.path.join(b.out, names[1]), **arrays)
    if group == "main":
        f = b.helpers.submit(side_work.long_stream_features, {"frozen": b.frozen_file(block), "stream": stream}).result()
        K.write_lines(os.path.join(b.out, names[2]),
                      [{"type": t, "severity": sev, "stream_seed": seed, "set": "long_stream", **f}])
    K.write_lines(os.path.join(b.out, names[0]), rows)
    return names


# ---- R6: replay ---------------------------------------------------------------------------------
def replay_block(b, a, seed, unit, draws):
    t, sev = K.split_block(unit)
    images = b.images.get(t, sev)[0]
    rows, preds, confs, ents = [], [], [], []
    for cond in b.st.conditions_of(unit):
        stop_if_alone(a)
        draw, strength = draws[cond], cond.split("|")[4]

        def one():
            stream, ex, ey = draw.real(images, b.dev)
            a0, k0, _, _ = b.tap.accuracy(b.model, ex, ey, False)
            return b.cell("poem", stream, ex, ey, a0, k0, strength, passes=b.G.AGGRESSIVENESS[strength]["steps"])

        _, row, logits, pred, rep = with_second_try(b, cond, one)
        row.update(eps_by_pass=rep["eps_by_pass"], log_wealth_by_pass=rep["log_wealth_by_pass"])
        rows.append(b.stamp(row, cond, "poem_replay", seed, draw.sha))
        conf, ent = C.conf_entropy(logits)
        preds.append(pred)
        confs.append(conf)
        ents.append(ent)
    names = K.extra_files("R6", b.name, seed, unit)
    C.save_arrays(os.path.join(b.out, names[1]), condition=np.array(b.st.conditions_of(unit)), fa_pred=np.stack(preds),
                  fa_conf=np.stack(confs).astype(np.float32), fa_entropy=np.stack(ents).astype(np.float16))
    K.write_lines(os.path.join(b.out, names[0]), rows)
    return names


# ---- R1p, R2p, R7p: POEM, one pass, on the grid ---------------------------------------------------
def poem_block(b, a, part, seed, unit, draws):
    t, sev = K.split_block(unit)
    images, conds = b.images.get(t, sev)[0], b.st.conditions_of(unit)
    cells, res = {}, {k: [] for k in ("pred", "conf", "entropy", "bn", "u", "eps", "log_wealth", "basic_pred", "basic_bn")}
    for cond in conds:
        stop_if_alone(a)
        draw, strength = draws[cond], cond.split("|")[4]

        def one():
            stream, ex, ey = draw.real(images, b.dev)
            a0, k0, _, _ = b.tap.accuracy(b.model, ex, ey, False)
            out = {}
            for method in ["poem"] + (["poem_basic"] if K.is_large(cond) else []):
                m, row, logits, pred, rep = b.cell(method, stream, ex, ey, a0, k0, strength)
                out[method] = (b.stamp(row, cond, method, seed, draw.sha), logits, pred, C.adapted_vector(b.G, m), rep)
            return out

        out = with_second_try(b, cond, one)
        cells.update({(cond, method): x[0] for method, x in out.items()})
        _, logits, pred, bn, rep = out["poem"]
        conf, ent = C.conf_entropy(logits)
        for k, v in (("pred", pred), ("conf", conf), ("entropy", ent), ("bn", bn), *rep["arrays"].items()):
            res[k].append(v)
        if "poem_basic" in out:
            res["basic_pred"].append(out["poem_basic"][2])
            res["basic_bn"].append(out["poem_basic"][3])
    place = lambda k: fill(res[k], K.STREAM_PLACES, np.float32, np.nan)  # noqa: E731
    basic = lambda k, n, kind: np.stack(res[k]) if res[k] else np.zeros((0, n), kind)  # noqa: E731
    names = K.extra_files(part, b.name, seed, unit)
    C.save_arrays(os.path.join(b.out, names[1]), condition=np.array(conds), fa_pred=np.stack(res["pred"]),
                  fa_conf=np.stack(res["conf"]).astype(np.float32), fa_entropy=np.stack(res["entropy"]).astype(np.float16),
                  poem_u=place("u"), poem_eps=place("eps"), poem_logwealth=place("log_wealth"),
                  basic_pred=basic("basic_pred", K.EVAL_POOL, np.uint8), bn=np.stack(res["bn"]),
                  basic_bn=basic("basic_bn", b.values, np.float32))
    K.write_lines(os.path.join(b.out, names[0]), [cells[c] for c in K.poem_names(conds)])
    return names


# ---- R1a, R2a, R7a: AETTA from the stored weights -------------------------------------------------
def judge_rebuilt(agreement, difference, same_session):
    """PLAN.md, F5: exactly equal on the machine that made the block; else 99.9% of the classes and 2 images."""
    if same_session:
        return agreement == 1.0 and difference == 0
    return agreement >= SAME_SHARE and difference <= SAME_CORRECT


def rebuild_report(out, job, session):
    return os.path.join(out, "reports", f"rebuild_{K.full_name(job)}_{session}.json")


def aetta_block(b, a, part, seed, unit, source, report):
    """The estimates of the grid job, with the same random seeds, for the frozen and the three rebuilt models."""
    folder, lines = source
    line = lines[unit]
    get = lambda kind: C.load_arrays(D.fetch_from(  # noqa: E731
        b.out, a.drive, folder, K.array_file(kind, b.name, seed, unit), line["files"]))
    old, bn = get("outputs"), get("weights")["bn"]
    b.load_block(unit)
    rows, worst, most = [], 1.0, 0
    for i, cond in enumerate(old["condition"].tolist()):
        stop_if_alone(a)

        def one():
            ex = b.x_block[b.G.torch.as_tensor(old["pool"][i].astype(np.int64), device=b.dev)]
            ey, out, share, gap = b.G.torch.tensor(old["y"][i].astype(np.int64)), [], 1.0, 0
            for j, method in enumerate(["frozen"] + K.ADAPTERS):
                m = b.model if j == 0 else C.rebuild(b.G, b.model, bn[i, j - 1])
                then = old["f0_pred"][i] if j == 0 else old["fa_pred"][i, j - 1]
                now = b.tap.accuracy(m, ex, ey, j > 0)[3]
                share = min(share, float((now == then).mean()))
                gap = max(gap, abs(int((now == old["y"][i]).sum()) - int((then == old["y"][i]).sum())))
                value, number = b.aetta(m, ex, seed, cond, method, j > 0)
                out.append({"condition": cond, "method": method, "aetta": value, "aetta_random_seed": number,
                            "session": b.session})
            return out, share, gap

        out, share, gap = with_second_try(b, cond, one)
        rows, worst, most = rows + out, min(worst, share), max(most, gap)
        if not judge_rebuilt(share, gap, line["session"] == b.session):
            raise SystemExit(f"ERROR: {cond}: the rebuilt models do not repeat the stored predictions ({share:.3%} equal). "
                             "This job stops. Bring the reports back.")
    report["blocks"][unit] = {"made_by_session": line["session"], "same_predictions": worst,
                              "difference_in_correct_images": most}
    K.write_json(rebuild_report(b.out, (part, b.name, seed), b.session), report)
    names = K.extra_files(part, b.name, seed, unit)
    K.write_lines(os.path.join(b.out, names[0]), rows)
    return names


def main():
    p = arguments(__doc__)
    p.add_argument("--part", choices=[x for x in K.PARTS[1:] if x not in K.GRID_PARTS], required=True)
    p.add_argument("--model", choices=list(K.MODELS), required=True)
    p.add_argument("--seed", type=int, choices=K.SEEDS, required=True)
    a = p.parse_args()
    job, st = (a.part, a.model, a.seed), K.Settings(a.out)
    name, units = K.full_name(job), K.job_units(job, st)
    lock = K.Lock(a.out, name)
    if not lock.take(wait=900):
        raise SystemExit(f"ERROR: another program is already working on {name}.")
    done = K.finished(a.out, K.EXTRAS_LIST)
    todo = [u for u in units if u not in done]
    say(f"[{name}] {len(units) - len(todo)} of {len(units)} units already done")
    if not todo:
        return
    source = None
    if a.part in K.AETTA_PARTS:
        grid = (K.AETTA_PARTS[a.part], a.model, a.seed)
        source = D.job_source(a.out, a.drive, grid, st)
        if not set(u[3] for u in todo) <= set(source[1]):
            raise SystemExit(f"ERROR: {name} needs the finished job {K.full_name(grid)}.")
    b = Bench(a, a.model)
    b.code = {n: K.sha256(K.bundle_path(n)) for n in K.EXTRA_CODE}       # stored with every unit; the analysis compares it
    b.helpers = side_work.helpers(1, b.weight, b.source["class_mean"]) if a.part == "R5" else None
    draws, report = None, K.read_json(rebuild_report(a.out, job, b.session)) or {
        "job": name, "session": b.session, "environment": b.env, "blocks": {}}
    if a.part in K.POEM_PARTS or a.part == "R6":
        draws = C.grid_draws(b.G, a.seed, b.y_test, b.images.labels(), st.classes)
        C.check_draws(a.out, a.seed, draws)
    work = {"R3": lambda u: clean_streams(b, a, a.seed, u), "R6": lambda u: replay_block(b, a, a.seed, u, draws),
            **{x: lambda u: long_stream(b, a, a.seed, u) for x in ("R5", "R5p", "R5x")},
            **{x: lambda u: poem_block(b, a, a.part, a.seed, u, draws) for x in K.POEM_PARTS},
            **{x: lambda u: aetta_block(b, a, a.part, a.seed, u, source, report) for x in K.AETTA_PARTS}}[a.part]
    t0, last = time.time(), 0.0
    try:
        for n, (_, _, _, unit) in enumerate(todo, 1):
            finish_unit(b, a.part, a.seed, unit, work(unit))
            if time.time() - last > 30 or n == len(todo):
                last = time.time()
                say(f"[{name}] {len(units) - len(todo) + n} of {len(units)} units, "
                    f"time left {K.hours((len(todo) - n) * (time.time() - t0) / n)}")
    finally:
        if b.helpers:
            b.helpers.shutdown(wait=False, cancel_futures=True)
    say(f"[{name}] finished: {len(units)} of {len(units)} units")


if __name__ == "__main__":
    main()
