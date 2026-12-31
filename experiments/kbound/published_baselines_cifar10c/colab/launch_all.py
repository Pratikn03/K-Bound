"""Run the 5 jobs (original checkpoint, five stream seeds) as several processes on one GPU.

  hardware   show and record the machine
  restore    bring earlier results from Drive to this machine
  sync       copy new results to Drive now
  timing     measure the speed, choose the number of workers, estimate the total time
  selftest   small complete rehearsal: two workers, an interruption, a resume, the packing
  start      start the long run in the background (or continue it)
  run        the long run itself (used by start)
  monitor    show every job

Each job is a separate process with its own random generator and its own files, so its records do not
depend on the number of workers. The order of the jobs is fixed. Finished jobs are never run again.
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import kb_common as K  # noqa: E402
from kb_common import say  # noqa: E402

RUNNER = K.bundle_path("run_baselines.py")
SCORES = K.bundle_path("pub_scores.py")
MEMORY_SHARE = 0.75       # a quarter of the free memory stays free
SYNC_SECONDS = 120
COPY_WARNING_SECONDS = 900   # the monitor warns if the last copy to Drive is older, even without an error
MAX_FAILURES = 3          # of one job in a row, without a single new cell
CHECK_FROM_CELLS = 300    # the long run stops on NOT_CLOSE only from this many reference cells on
ZIP_NAME = "kbound_published_baselines_results.zip"


# ---- the machine --------------------------------------------------------------------------------
def nvidia(query):
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        return [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")] if r.returncode == 0 else None
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None


def gpu_name():
    r = nvidia("name")
    return r[0] if r else "no NVIDIA GPU"


def gpu_memory(which):
    r = nvidia(f"memory.{which}")
    return float(r[0]) * 1024 ** 2 if r else None


def cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def memory_available():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return float(line.split()[1]) * 1024
    except OSError:
        pass
    return 0.5 * os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def worker_limit(need_gpu, need_ram, free_gpu, free_ram, n_cores, n_jobs):
    """How many workers fit: memory with a quarter left free, and cores minus one."""
    limits = {"cores": n_cores - 1, "system memory": int(MEMORY_SHARE * free_ram / max(need_ram, 1)), "jobs": n_jobs}
    if free_gpu and need_gpu:
        limits["GPU memory"] = int(MEMORY_SHARE * free_gpu / need_gpu)
    return max(1, min(limits.values())), limits


def hardware(a):
    import importlib.metadata as md
    import platform
    import torch
    info = {"time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "gpu": gpu_name(),
            "gpu_memory_gb": round((gpu_memory("total") or 0) / 1e9, 1), "driver": (nvidia("driver_version") or [None])[0],
            "cpu_cores": cores(), "system_memory_available_gb": round(memory_available() / 1e9, 1),
            "system": platform.system(), "python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "cuda_usable": torch.cuda.is_available(),
            "packages": dict(sorted((d.metadata["Name"] or "", d.version) for d in md.distributions()))}
    path = os.path.join(a.out, "reports", "hardware_and_libraries.json")
    K.write_json(path, (K.read_json(path) or []) + [info])
    for k in ("gpu", "gpu_memory_gb", "cpu_cores", "system_memory_available_gb", "python", "torch", "cuda"):
        say(f"  {k.replace('_', ' ')}: {info[k]}")
    if a.device == "cuda" and not info["cuda_usable"]:
        sys.exit("ERROR: this runtime has no GPU. Choose Runtime, Change runtime type, a GPU, then Run all.")


# ---- workers ------------------------------------------------------------------------------------
def selection_args(a):
    s = []
    if a.batches:
        s += ["--batches", *a.batches]
    if a.strengths:
        s += ["--strengths", *a.strengths]
    if a.max_cells:
        s += ["--max-cells", str(a.max_cells)]
    return s


def start_worker(out, ckpt, seed, a, extra, threads):
    log = K.log_path(out, ckpt, seed)
    os.makedirs(os.path.dirname(log), exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    with open(log, "a") as f:
        return subprocess.Popen(
            [sys.executable, "-u", RUNNER, "cells", "--ckpt", ckpt, "--seed", str(seed), "--data-root", a.data_root,
             "--out", out, "--device", a.device, "--threads", str(threads), "--parent", str(os.getpid()), *extra],
            stdout=f, stderr=subprocess.STDOUT, env=env)


def tail(path, n=12):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:]).rstrip()
    except OSError:
        return ""


def thread_count(a, workers):
    return a.threads or (1 if a.device == "cuda" else max(1, (cores() - 1) // workers))


def stop_all(procs):
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


# ---- timing -------------------------------------------------------------------------------------
def time_workers(n, a, folder):
    """n workers at the same time, each computing one condition of every batch size and strength."""
    shutil.rmtree(folder, ignore_errors=True)
    extra = ["--one-per-setting"] + selection_args(a)
    outs = [os.path.join(folder, f"worker{i + 1}") for i in range(n)]
    before = peak = gpu_memory("used") or 0
    procs = [start_worker(o, "original", 1, a, extra, thread_count(a, n)) for o in outs]
    try:
        while any(p.poll() is None for p in procs):
            peak = max(peak, gpu_memory("used") or 0)
            time.sleep(0.5)
    finally:
        stop_all(procs)
    if any(p.returncode for p in procs):
        i = next(i for i, p in enumerate(procs) if p.returncode)
        return {"workers": n, "ok": False, "log": tail(K.log_path(outs[i], "original", 1))}
    rate, seconds, need_gpu, need_ram, score_time, all_time = 0.0, {}, 0, 0, 0.0, 0.0
    for o in outs:
        rec = K.read_records(K.records_path(o, "original", 1))
        begin = min(r["finished_at"] - K.cell_seconds(r) for r in rec)
        rate += 3600 * len(rec) / max(max(r["finished_at"] for r in rec) - begin, 1e-9)
        s = K.read_json(os.path.join(K.job_dir(o, "original", 1), "manifest.json"))["sessions"][-1]
        need_gpu, need_ram = max(need_gpu, s["peak_gpu_bytes"]), max(need_ram, s["peak_memory_bytes"])
        for r in rec:
            score_time, all_time = score_time + r["seconds_scores"], all_time + K.cell_seconds(r)
            seconds.setdefault("|".join(K.setting_of(r["condition"]) + (r["method"],)), []).append(K.cell_seconds(r))
    return {"workers": n, "ok": True, "cells_per_hour": rate, "score_share": score_time / max(all_time, 1e-9),
            "gpu_bytes_per_worker": max(need_gpu, (peak - before) / n), "memory_bytes_per_worker": need_ram,
            "seconds_per_cell": {k: round(sum(v) / len(v), 2) for k, v in seconds.items()}}


def timing(a):
    path = os.path.join(a.out, "reports", "timing_test.json")
    wanted = None if a.workers == "auto" else int(a.workers)
    machine = {"gpu": gpu_name() if a.device == "cuda" else a.device, "cores": cores(), "asked": a.workers,
               "selection": selection_args(a)}
    rep = K.read_json(path)
    if not (rep and rep["machine"] == machine):
        folder = os.path.join(a.out, "timing_test")
        free_gpu, free_ram = gpu_memory("free"), memory_available()
        say("Measuring one worker ...")
        one = time_workers(1, a, folder)
        if not one["ok"]:
            sys.exit("ERROR: the timing test failed. Last lines of its log:\n" + one["log"])
        cap, limits = worker_limit(one["gpu_bytes_per_worker"], one["memory_bytes_per_worker"], free_gpu, free_ram,
                                   cores(), len(K.CHECKPOINTS) * len(K.SEEDS))
        tries = [one]
        for n in ([wanted] if wanted else sorted({cap, (cap + 1) // 2}, reverse=True)):
            if n > 1:
                say(f"Measuring {n} workers at the same time ...")
                tries.append(time_workers(n, a, folder))
                if not tries[-1]["ok"]:
                    say(f"  {n} workers did not run through; trying fewer.")
        good = [t for t in tries if t["ok"]]
        if wanted and wanted not in [t["workers"] for t in good]:
            sys.exit(f"ERROR: {wanted} workers do not run on this machine. Set WORKERS = \"auto\" in the first cell.\n"
                     + tries[-1]["log"])
        best = next(t for t in good if t["workers"] == wanted) if wanted else max(good, key=lambda t: t["cells_per_hour"])
        rep = {"machine": machine, "workers": best["workers"], "cells_per_hour": best["cells_per_hour"],
               "limits": limits, "measurements": tries}
        K.write_json(path, rep)
        shutil.rmtree(folder, ignore_errors=True)
    one = rep["measurements"][0]
    say("Seconds per cell with one worker, scores included (batch size, strength, adapter):")
    for k, v in one["seconds_per_cell"].items():
        say(f"  {k.replace('|', ', ')}: {v}")
    say(f"The scores take {one['score_share']:.0%} of this time. They need 11 forward passes for AETTA alone, for every "
        "adapted model and once per condition for the frozen one.")
    for t in rep["measurements"]:
        say(f"{t['workers']} worker(s): " + (f"{t['cells_per_hour']:.0f} cells per hour" if t["ok"] else "failed"))
    say(f"One worker needs {one['gpu_bytes_per_worker'] / 1e9:.1f} GB of GPU memory and "
        f"{one['memory_bytes_per_worker'] / 1e9:.1f} GB of system memory.")
    total = len(K.CHECKPOINTS) * len(K.SEEDS) * len(K.select_cells())
    left = total - (sum(len(K.read_records(K.records_path(a.out, c, s))) for c in K.CHECKPOINTS for s in K.SEEDS))
    say(f"\nWORKERS TO BE USED: {rep['workers']}")
    if not a.batches and not a.strengths:
        say(f"EXPECTED TIME FOR THE WHOLE RUN ({total} cells): about {total / rep['cells_per_hour']:.0f} hours; "
            f"for the {left} cells still to do: about {left / rep['cells_per_hour']:.0f} hours.")
        say("These hours include the time for the scores. Expect clearly more time per cell than in the replication run.")
    else:
        say("(Only cheap cells were measured in this test mode, so no total time is given.)")


# ---- the long run -------------------------------------------------------------------------------
def status_path(out):
    return os.path.join(out, "launcher_status.json")


def set_status(out, state, message="", **more):
    K.write_json(status_path(out), dict(state=state, message=message, updated=round(time.time()), **more))


def disagrees(out):
    """Compare the cells of the original checkpoint made so far with the saved records."""
    import check_against_saved as C
    rep = C.compare(out)
    K.write_json(os.path.join(out, "reports", "check_against_saved.json"), rep)
    return rep["verdict"] == "NOT_CLOSE" and rep["reference_cells"]["cells"] >= CHECK_FROM_CELLS


def run_jobs(out, a, plan, workers, extra, long_run):
    """Keep `workers` processes busy until every job is done. Returns the jobs that could not be finished."""
    n_cells = len(plan["cells"])
    count = lambda j: K.complete_lines(K.records_path(out, *j))  # noqa: E731
    pending = [tuple(j) for j in plan["jobs"] if count(j) < n_cells]
    running, failures, failed, stop, last_sync = {}, {}, {}, None, time.time()
    drive_error, last_copy = "", time.time() if a.drive else None      # shown by the monitor
    try:
        while (pending or running) and not stop:
            while pending and len(running) < workers:
                j = pending.pop(0)
                say(f"[launcher] start {K.job_name(*j)} ({count(j)} of {n_cells} cells done)")
                running[j] = (start_worker(out, *j, a, extra, thread_count(a, workers)), count(j))
                time.sleep(1)
            time.sleep(1)
            for j, (p, before) in list(running.items()):
                if p.poll() is None:
                    continue
                del running[j]
                name = K.job_name(*j)
                if p.returncode == 0 and count(j) >= n_cells:
                    say(f"[launcher] finished {name}")
                    failed.pop(name, None)
                    if long_run and j[0] == "original" and disagrees(out) and not a.go_on_if_not_close:
                        stop = "NOT_CLOSE"
                    continue
                log = tail(K.log_path(out, *j))
                failures[j] = 1 if count(j) > before else failures.get(j, 0) + 1
                say(f"[launcher] {name} stopped with an error (failure {failures[j]}):\n{log}")
                if "out of memory" in log.lower() and workers > 1:
                    workers -= 1
                    say(f"[launcher] not enough memory: going on with {workers} worker(s)")
                if failures[j] >= MAX_FAILURES:
                    failed[name] = log
                else:
                    pending.insert(0, j)
            if long_run:
                set_status(out, "running", workers=workers, pid=os.getpid(), running=[K.job_name(*j) for j in running],
                           failed=failed, drive_error=drive_error, last_copy=last_copy)
                if time.time() - last_sync > SYNC_SECONDS:
                    if disagrees(out) and not a.go_on_if_not_close:
                        stop = "NOT_CLOSE"
                    try:
                        K.mirror(out, a.drive)
                        drive_error, last_copy = "", time.time() if a.drive else None
                    except OSError as e:                     # Drive hiccup: try again in two minutes
                        drive_error = str(e) or type(e).__name__
                        say(f"[launcher] copy to Drive failed, will be repeated: {e}")
                    last_sync = time.time()
    finally:
        stop_all([p for p, _ in running.values()])
    return failed, stop


def run(a):
    out = a.out
    lock = K.Lock(out, "launcher")
    if not lock.take(wait=15):
        sys.exit("The long run is already going on.")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped by request"))
    extra = selection_args(a)
    plan = K.make_plan(list(K.CHECKPOINTS), K.SEEDS, K.select_cells(a.batches, a.strengths, a.max_cells))
    if a.max_jobs:
        plan["jobs"] = plan["jobs"][:a.max_jobs]
    if a.jobs:
        plan["jobs"] = [j for j in plan["jobs"] if K.job_name(*j) in a.jobs]
    old = K.read_json(os.path.join(out, "run_plan.json"))
    if old and old != plan:
        set_status(out, "failed", "This results folder was started with another plan. Use a new folder.")
        sys.exit("ERROR: this results folder was started with another plan. Use a new results folder.")
    K.write_json(os.path.join(out, "run_plan.json"), plan)
    if a.workers == "auto":
        rep = K.read_json(os.path.join(out, "reports", "timing_test.json"))
        if not rep:
            set_status(out, "failed", "Run the timing cell first.")
            sys.exit("ERROR: run the timing test first, or give the number of workers.")
        workers = rep["workers"]
    else:
        workers = int(a.workers)
    say(f"[launcher] {len(plan['jobs'])} jobs, {workers} worker(s)")
    set_status(out, "running", workers=workers, pid=os.getpid(), running=[], failed={})
    state, message = "failed", "The program stopped unexpectedly."
    try:
        import package_results as P
        if disagrees(out) and not a.go_on_if_not_close:
            failed, stop = {}, "NOT_CLOSE"
        else:
            failed, stop = run_jobs(out, a, plan, workers, extra, long_run=True)
        disagrees(out)                                       # writes the final comparison
        rep = K.completeness(out, plan)
        if stop:
            state, message = "stopped", ("The cells of the original checkpoint differ clearly from the saved records "
                                         "(NOT_CLOSE), so the run was stopped. Bring back the zip file.")
        elif rep["status"] == "COMPLETE":
            state, message = "complete", "All cells are done."
        else:
            message = "Some jobs could not be finished: " + (", ".join(failed) or "see the list in the monitor")
        set_status(out, state, message, failed=failed, workers=workers)
        P.package(out, os.path.join(a.drive or out, ZIP_NAME), plan)
        K.mirror(out, a.drive)
    except SystemExit as e:
        state = "interrupted" if str(e) == "stopped by request" else "failed"
        set_status(out, state, str(e))
        raise
    except Exception as e:
        set_status(out, "failed", f"{type(e).__name__}: {e}")
        raise
    say(f"[launcher] {state}: {message}")


def start(a):
    if K.is_running(a.out, "launcher"):
        say("The long run is already going on in the background.")
        return
    set_status(a.out, "starting")
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "run", "--out", a.out, "--data-root", a.data_root,
           "--device", a.device, "--workers", a.workers, "--threads", str(a.threads), *selection_args(a)]
    if a.drive:
        cmd += ["--drive", a.drive]
    if a.max_jobs:
        cmd += ["--max-jobs", str(a.max_jobs)]
    if a.jobs:
        cmd += ["--jobs", *a.jobs]
    if a.go_on_if_not_close:
        cmd += ["--go-on-if-not-close"]
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    with open(os.path.join(a.out, "logs", "launcher.log"), "a") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(60):
        time.sleep(0.5)
        if p.poll() is not None or (K.read_json(status_path(a.out)) or {}).get("state") != "starting":
            break
    say("The long run has started in the background.")


# ---- the monitor --------------------------------------------------------------------------------
def monitor(out, details=True):
    """Print the state of every job. Returns True while the long run is going on."""
    alive = K.is_running(out, "launcher")
    st = K.read_json(status_path(out)) or {"state": "not started"}
    plan = K.load_plan(out)
    cells = [tuple(c) for c in plan["cells"]]
    recs = {tuple(j): K.read_records(K.records_path(out, *j)) for j in plan["jobs"]}
    means = K.mean_seconds([r for v in recs.values() for r in v])
    failed = st.get("failed") or {}
    say(time.strftime("%H:%M:%S ") + (f"The run is going on with {st.get('workers')} worker(s)." if alive else
                                      f"The run is not going on (last state: {st['state']})."))
    say(f"{'job':<16}{'cells done':>14}{'cells/hour':>12}{'time left':>14}   state")
    total_left, rate_all = 0.0, 0.0
    for j, rec in recs.items():
        name, have = K.job_name(*j), {(r["condition"], r["method"]) for r in rec}
        todo = [c for c in cells if c not in have]
        left = K.seconds_left(todo, means)
        total_left += left or 0
        going = alive and name in (st.get("running") or [])
        rate = K.recent_rate(rec) if going else 0
        rate_all += rate
        state = ("done" if not todo else "STOPPED WITH AN ERROR" if name in failed else "running" if going else "waiting")
        say(f"{name:<16}{len(cells) - len(todo):>7} of {len(cells):<4}{rate if rate else 0:>11.0f} "
            f"{'-' if not todo else K.hours(left):>13}   {state}")
    n = sum(len(v) for v in recs.values())
    line = f"Together: {n} of {len(cells) * len(recs)} cells"
    if alive:
        line += f", {rate_all:.0f} cells per hour, time left about "
        line += K.hours(total_left / max(1, st.get("workers") or 1) if means else None)
    say(line)
    age = time.time() - st["last_copy"] if st.get("last_copy") else 0
    if alive and (st.get("drive_error") or age > COPY_WARNING_SECONDS):
        say(f"\nWARNING: nothing has been copied to Drive for {age / 60:.0f} minutes "
            f"({st.get('drive_error') or 'the copy hangs or is very slow'}). Check that Drive is connected and not full; "
            "until then a disconnect loses the new cells.")
    for name, log in failed.items():
        say(f"\n{name} stopped with an error. Last lines of its log:\n{log}")
    if details:
        say("")
        K.print_completeness(K.completeness(out, plan))
    return alive


def follow(out, start_again, refresh=60):
    """Used by the notebook: show the monitor until the run ends; start again if it died."""
    try:
        from IPython.display import clear_output
    except ImportError:
        clear_output = None
    restarts = 0
    try:
        while True:
            alive = K.is_running(out, "launcher")
            if clear_output:
                clear_output(wait=True)
            monitor(out, details=not alive)
            if alive:
                time.sleep(refresh)
                continue
            st = K.read_json(status_path(out)) or {}
            if st.get("state") in ("running", "starting") and restarts < 5:
                restarts += 1
                say("The run ended unexpectedly; starting it again.")
                start_again()
                continue
            return st
    except KeyboardInterrupt:
        say("You stopped watching. The run itself goes on in the background. Run this cell again to watch it.")
        raise


# ---- self-test ----------------------------------------------------------------------------------
def selftest(a):
    import package_results as P
    base = os.path.join(a.out, "self_test")
    done = os.path.join(a.out, "reports", "self_test.json")
    machine = {"gpu": gpu_name() if a.device == "cuda" else a.device, "runner": K.sha256(RUNNER),
               "scores": K.sha256(SCORES)}
    old = K.read_json(done) or {}
    if old.get("passed") and old.get("machine") == machine:
        say("SELF-TEST PASSED earlier on the same kind of machine; not repeated.")
        return
    shutil.rmtree(base, ignore_errors=True)
    a.batches, a.strengths, a.max_cells = ["tiny"], ["mild"], 6
    extra, cells = selection_args(a), K.select_cells(["tiny"], ["mild"], 6)
    whole, broken = os.path.join(base, "whole"), os.path.join(base, "interrupted")

    def fail(text, log=""):
        K.write_json(done, {"passed": False, "problem": text})
        sys.exit(f"SELF-TEST FAILED: {text}\n{log}\nDo not start the long run. Bring this output back.")

    say("1. Two conditions for each of two stream seeds, two workers ...")
    plan = K.make_plan(list(K.CHECKPOINTS), [1, 2], cells)
    K.write_json(os.path.join(whole, "run_plan.json"), plan)
    failed, _ = run_jobs(whole, a, plan, 2, extra, long_run=False)
    if failed:
        fail("a job stopped with an error.", "\n".join(failed.values()))
    rep = K.completeness(whole, plan)
    if rep["status"] != "COMPLETE" or rep["records"] != 12:
        K.print_completeness(rep)
        fail("records are missing.")

    say("2. The same job once more: interrupted in the middle, then resumed ...")
    path = K.records_path(broken, "original", 1)
    threads = thread_count(a, 2)
    p = start_worker(broken, "original", 1, a, extra, threads)
    while p.poll() is None and K.complete_lines(path) < 2:
        time.sleep(0.02)
    p.kill()
    p.wait()
    n = K.complete_lines(path)
    if not 2 <= n < len(cells):
        fail("the interruption did not hit the middle of the job.", tail(K.log_path(broken, "original", 1)))
    with open(path, "a") as f:
        f.write('{"benchmark": "cifar10c", "chec')            # a line cut off by the interruption
    p = start_worker(broken, "original", 1, a, extra, threads)
    if p.wait():
        fail("the resumed job stopped with an error.", tail(K.log_path(broken, "original", 1)))
    x, y = (K.read_records(K.records_path(o, "original", 1)) for o in (whole, broken))
    key = lambda r: (r["condition"], r["method"], r["draw_sha"])  # noqa: E731
    if [key(r) for r in x] != [key(r) for r in y]:
        fail("the resumed job has other cells or other streams than the uninterrupted one.")
    text = lambda v: K.json.dumps(v, sort_keys=True)  # noqa: E731   (as text, so that a "not a number" equals itself)
    same = all(text([r["B"], r["Z"], r["a0"], r["scores"]]) == text([s["B"], s["Z"], s["a0"], s["scores"]])
               for r, s in zip(x, y))
    largest = max(abs(r["B"] - s["B"]) for r, s in zip(x, y))
    if largest > 0.005:
        fail(f"the resumed job gives other results (difference {100 * largest:.2f} points).")
    pairs = [p for r, s in zip(x, y) for p in zip(K.score_values(r).values(), K.score_values(s).values())]
    if any(K.finite(u) != K.finite(v) for u, v in pairs):
        fail("the resumed job has score values that are not finite in other places than the uninterrupted one.")
    largest_score = max([abs(u - v) for u, v in pairs if K.finite(u)], default=0.0)
    if largest_score > 0.005:
        fail(f"the resumed job gives other scores (largest difference {largest_score:.4f}).")
    say(f"   interrupted after {n} of {len(cells)} cells and resumed: "
        + ("identical records, scores included." if same else "same streams, results equal up to tiny rounding differences."))

    say("3. Packing the test results ...")
    m = P.package(whole, os.path.join(a.drive or a.out, "self_test", "self_test_results.zip"), plan)
    if m["status"] != "COMPLETE" or [j["status"] for j in m["jobs"]] != ["COMPLETE"] * 2:
        fail("the packed test results are not complete.")
    K.write_json(done, {"passed": True, "machine": machine, "resume_identical": same, "largest_difference_in_benefit": largest,
                        "largest_difference_in_a_score": largest_score,
                        "interrupted_after_cells": n})
    say("SELF-TEST PASSED.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["hardware", "restore", "sync", "timing", "selftest", "start", "run", "monitor"])
    p.add_argument("--out", required=True, help="working folder on this machine")
    p.add_argument("--drive", help="results folder on Drive")
    p.add_argument("--data-root")
    p.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    p.add_argument("--workers", default="auto")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--go-on-if-not-close", action="store_true")
    p.add_argument("--batches", nargs="+", choices=K.BATCHES, help="tests only")
    p.add_argument("--strengths", nargs="+", choices=K.STRENGTHS, help="tests only")
    p.add_argument("--max-cells", type=int, default=0, help="tests only")
    p.add_argument("--max-jobs", type=int, default=0, help="tests only")
    p.add_argument("--jobs", nargs="+", help="tests only")
    a = p.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    if a.what == "restore":
        say(f"Files brought back from Drive: {K.restore(a.out, a.drive)}")
    elif a.what == "sync":
        say(f"Files copied to Drive: {K.mirror(a.out, a.drive)}")
    elif a.what == "monitor":
        monitor(a.out)
    else:
        globals()[a.what](a)


if __name__ == "__main__":
    main()
