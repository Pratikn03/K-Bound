"""Timing test: measure the speed for each source model of a session and print the expected hours of each of its jobs.

  python time_test.py measure --model resnet18_s201 --parts R1 R5 --data-root DATA --out RESULTS

It also makes check 7 of PLAN.md, D: estimates from 32-bit and from 16-bit logits, and a model rebuilt from its
stored weights. And it stores a hash of the numbers of every measured cell, so that the machines of the four sessions
can be compared. Only times and the result of check 7 are shown.
"""
import hashlib
import os
import shutil
import sys
import time

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

import kb100_common as K  # noqa: E402
import run_core as C  # noqa: E402
import side_work  # noqa: E402
from kb100_common import say  # noqa: E402
from run_cells import Bench, arguments, block_arrays, helper_count  # noqa: E402
from run_extras import long_run  # noqa: E402

STEPS = 50
LIMIT_16BIT = 0.001
START_SECONDS = 40                   # a guess: start of the program of a job, with model, images and random draws


def timed(b, work):
    """Seconds of a piece of work, with the GPU finished before and after."""
    wait = b.G.torch.cuda.synchronize if b.dev == "cuda" else lambda: None
    wait()
    t = time.time()
    out = work()
    wait()
    return time.time() - t, out


def compare_estimates(P, raw, stored, ref):
    """Largest difference between the estimates from 32-bit and from the stored 16-bit logits (without AETTA)."""
    full = P.estimates(C.softmax64(raw), {**ref, "class_counts": [1] * raw.shape[1]})
    half = side_work.estimates(stored, ref)
    gaps = []
    for k in full:
        if K.finite(full[k]) != K.finite(half[k]):
            return float("inf")
        if K.finite(full[k]):
            gaps.append(abs(full[k] - half[k]))
    return max(gaps, default=0.0)


def fingerprint(row, pred):
    """A hash of everything that a cell gives: predicted classes, correct images, features."""
    return hashlib.sha256(pred.tobytes() + K.json.dumps([row["k0"], row["ka"], row["Z"]]).encode()).hexdigest()[:16]


def measure(a):
    st = K.Settings(a.out)
    b = Bench(a, a.model)
    G, block = b.G, st.block_list()[0]
    draws = C.grid_draws(G, 0, b.y_test, b.images.labels(), st.classes)
    first = {}
    for c in st.conditions_of(block):
        first.setdefault(K.setting_of(c), c)
    warm = next(iter(first.values()))
    b.condition(warm, draws[warm], 0, extras=False)           # the first use of the GPU is slower
    b.keep_raw = True
    grid, results, gaps, equal, prints = {}, [], [], [], {}
    for setting, cond in first.items():
        seconds, r = timed(b, lambda: b.condition(cond, draws[cond], 0))
        results.append(r)
        grid["|".join(setting)] = {"seconds": seconds, "by_method": {x["method"]: [x["seconds"], x["seconds_extra"]]
                                                                     for x in r["rows"]}}
        _, ex, ey = draws[cond].real(b.block_images, b.dev)
        for i in range(3):
            gaps.append(compare_estimates(b.P, r["raw"][i], r["logits"][i], r["references"][i + 1]))
        prints.update({f"{cond}|{x['method']}": fingerprint(x, p) for x, p in zip(r["rows"], r["pred"])})
        for i in range(len(K.ADAPTERS)):
            again = b.tap.accuracy(C.rebuild(G, b.model, r["bn"][i]), ex, ey, True)[3]
            equal.append(bool((again == r["pred"][i]).all()))
    # work of the processor and saving
    path, folder = b.frozen_file(block), os.path.join(a.out, "timing_test")
    task = dict(condition=results[0]["condition"], frozen=path, pool=results[0]["draw"].pool,
                stream=results[0]["draw"].stream, logits=np.stack(results[0]["logits"]),
                references=results[0]["references"], aetta=results[0]["aetta"])
    n = helper_count(a)
    pool = side_work.helpers(n, b.weight, b.source["class_mean"])
    list(pool.map(side_work.condition_rows, [task] * n))      # starts the helper programs
    t = time.time()
    list(pool.map(side_work.condition_rows, [task] * 32))
    side = time.time() - t
    pool.shutdown()
    t = time.time()
    C.save_arrays(os.path.join(folder, "a.npz"), **block_arrays(results))
    C.save_arrays(os.path.join(folder, "b.npz"), bn=np.stack([np.stack(r["bn"]) for r in results]))
    if st.save_logits:
        C.save_arrays(os.path.join(folder, "c.npz"), logits=np.stack([np.stack(r["logits"]) for r in results]))
    saving = (time.time() - t) / len(results) * 32
    shutil.rmtree(folder, ignore_errors=True)
    # one extra pass, one AETTA estimate
    b.load_block(block)
    extra, _ = timed(b, lambda: C.predict(G, b.model, b.x_block, b.order_block, False, logits=False))
    x2 = b.x_block[:K.EVAL_POOL]
    aetta, _ = timed(b, lambda: b.aetta(b.model, x2, 0, "timing", "frozen", False))
    rep = {"session": b.session, "environment": b.env, "grid": grid, "processor_seconds_per_block": side,
           "saving_seconds_per_block": saving, "helpers": n, "images_per_second": K.SET_SIZE / extra,
           "aetta_seconds": aetta, "fingerprint": prints, "check_7": {"largest_difference_16bit": max(gaps), "rebuilt_models_equal": all(equal)}}
    # POEM, one pass, for each batch size; with replay: seconds per step; long streams: 50 steps of each run
    parts = set(a.parts)
    if parts & set(K.POEM_PARTS) or "R6" in parts:
        rep["poem_cell"], rep["replay_step"] = {}, {}
        for batch in K.BATCHES:
            cond = next((c for (x, _), c in first.items() if x == batch), None)
            if cond:
                stream, ex, ey = draws[cond].real(b.block_images, b.dev)
                rep["poem_cell"][batch] = timed(b, lambda: b.cell("poem", stream, ex, ey, 0.0, 0, "mild"))[0]
                rep["replay_step"][batch] = timed(b, lambda: b.adapt("poem", stream, "mild", 3))[0] / 12
    if parts & {"R5", "R5p", "R5x"}:
        ey = G.torch.tensor(np.zeros(K.EVAL_POOL, np.int64))
        rep["long_step"] = {}
        for size in (K.LONG_BATCH, 4) if "R5x" in parts else (K.LONG_BATCH,):
            for method, lr, _ in K.long_runs("main"):
                go = lambda k: long_run(b, method, lr, C.CutBatches(b.x_block[:k * size], size),  # noqa: E731
                                        C.CutBatches(b.x_held[:k * size], size, False), x2, ey)
                short, longer = timed(b, lambda: go(5))[0], timed(b, lambda: go(5 + STEPS))[0]
                rep["long_step"][f"{method}|{size}"] = max(longer - short, 0.0) / STEPS
                rep.setdefault("long_start", {})[f"{method}|{size}"] = short
    file = os.path.join(a.out, "reports", "timing.json")
    K.write_json(file, {**(K.read_json(file) or {}), a.model: rep})
    say(f"{a.model}: measured. Largest difference of an estimate between 32-bit and 16-bit logits: {max(gaps):.2g} "
        f"(limit {LIMIT_16BIT}); models rebuilt from the stored weights "
        + ("give the same predictions." if all(equal) else "DO NOT give the same predictions."))
    if max(gaps) > LIMIT_16BIT + 1e-9 or not all(equal):
        raise SystemExit("ERROR: the stored logits or weights are not good enough. Do not start the long run. "
                         "Bring this output back.")


def expected_seconds(job, t, st):
    """Expected seconds of a whole job, from the measurement t of its source model."""
    part, _, seed = job
    conds = [K.setting_of("x|x|" + s) for s in K.suffixes()]
    if st.conditions is not None:
        conds = [conds[i] for i in st.conditions]
    grid, rate, blocks = lambda c: t["grid"]["|".join(c)], t["images_per_second"], len(st.block_list())  # noqa: E731
    pool = K.EVAL_POOL / rate
    if part in K.GRID_PARTS:                                   # the processor works while the GPU goes on
        beside = (t["processor_seconds_per_block"] + t["saving_seconds_per_block"]) * len(conds) / 32
        return blocks * max(sum(grid(c)["seconds"] for c in conds), beside)
    if part in K.POEM_PARTS:
        return blocks * sum(t["poem_cell"][c[0]] * (2 if c[0] == "large_iid" else 1) + pool for c in conds)
    if part in K.AETTA_PARTS:
        return blocks * len(conds) * 4 * (t["aetta_seconds"] + pool)
    if part == "R3":
        return sum(sum(grid(c)["by_method"][m][0] + K.HELD_OUT / rate for m in K.ADAPTERS) + pool for c in conds)
    if part == "R6":
        steps = {"mild": 40, "aggressive": 200}
        return blocks * sum(t["replay_step"][c[0]] * steps[c[1]] + 4 * pool for c in conds)
    images, streams = st.long_images or K.LONG_STREAM, len(K.long_streams(st))
    one = lambda m, size: t["long_start"][f"{m}|{size}"] + t["long_step"][f"{m}|{size}"] * images / size  # noqa: E731
    if part == "R5":
        return streams * sum(one(m, K.LONG_BATCH) for m in K.MAIN_RUNS)
    rates = streams * sum(one(m, size) for m, _, size in K.long_runs("rates_poem" if part == "R5p" else "rates_other"))
    if part == "R5p":
        return rates
    return rates + (streams * sum(one(m, 4) for m in K.MAIN_RUNS) if seed == 0 else 0.0)


def plan(out, jobs):
    """Print the expected hours of the jobs of this session, one after the other."""
    st, timing = K.Settings(out), K.read_json(os.path.join(out, "reports", "timing.json"))
    if not timing:
        raise SystemExit("ERROR: nothing has been measured yet.")
    rows, total = {}, 0.0
    say("Expected hours of the jobs of this session on this machine, from a short measurement (they can be wrong by a third):")
    say(f"  {'job':<28}{'whole job':>12}{'still to do':>13}{'finished after':>16}{'by the clock':>14}")
    for job in jobs:
        if job[1] not in timing:
            continue
        units, hours = len(K.job_units(job, st)), expected_seconds(job, timing[job[1]], st) / 3600
        left = hours * (units - K.units_done(out, job, st)) / units
        total += left + START_SECONDS / 3600 * (left > 0)
        when = time.strftime("%a %H:%M", time.localtime(time.time() + 3600 * total))
        rows[K.full_name(job)] = {"hours": hours, "hours_left": left, "units": units}
        say(f"  {K.full_name(job):<28}{hours:>10.1f} h{left:>11.1f} h{total:>14.1f} h{when:>14}")
    K.write_json(os.path.join(out, "reports", "time_plan.json"), {"session": K.session_label(out), "jobs": rows})
    say(f"The last two columns include {START_SECONDS} seconds for the start of each job. They hold if the long run starts now.")
    say("The program leaves nothing out by itself. Jobs that are not finished when you run FINISH are reported as not run.")
    say("A Colab session ends after at most about 24 hours, often earlier. Nothing finished is lost then: choose Run all "
        "again.")
    return rows


def main():
    p = arguments(__doc__)
    p.add_argument("what", choices=["measure"])
    p.add_argument("--model", choices=list(K.MODELS), required=True)
    p.add_argument("--parts", nargs="+", default=K.PARTS[1:], choices=K.PARTS[1:], help="run parts to measure for")
    measure(p.parse_args())


if __name__ == "__main__":
    main()
