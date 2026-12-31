"""Run the jobs of one session (A, B, C or D) on one GPU, one after the other (PLAN.md, amendment of 28 December 2026).

  begin      start a notebook session: lock on its own results folder, earlier results, settings
  hardware   show and record the machine
  prepare    session A: data, training of both source models, their outputs, models/READY.json
             sessions B to D: wait until all this is on Drive, copy it, compare every SHA-256
  guard      gradient check of this machine for the source models of this session
  selftest   small complete rehearsal with an interruption
  timing     measure the speed and print the expected hours of every job of this session
  start      start the long run in the background (or go on with it)
  run        the long run itself (used by start)
  monitor    show every job of this session
  sync       copy new results to Drive now
  finish     copy this session's new files to Drive and list the complete and the missing jobs of all sessions;
             with --pack also pack what is complete, as the notebook FINISH does

One worker program at a time: the GPU is the limit, and more workers did not help in the earlier runs. Finished blocks
and units are never computed again. Counts, times and errors only are shown.
"""
import argparse
import os
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import drive_store as D  # noqa: E402
import kb100_common as K  # noqa: E402
import package_results as Z  # noqa: E402
from kb100_common import say  # noqa: E402

SYNC_SECONDS = 120
COPY_WARNING_SECONDS = 900
MAX_FAILURES = 3                     # of one job in a row, without a single new block or unit
EXIT_GUARD = 4                       # run_core.EXIT_GUARD, without loading numpy here
GB = 1e9
SPACE_FIRST = {True: 35 * GB, False: 15 * GB}               # free space on Drive when session A starts (PLAN.md, A4)
SPACE_JOB, SPACE_STOP = 5 * GB, 1 * GB                      # below the first: a warning; below the second: stop
PAUSES = (30, 180)                   # seconds before a program that failed is started again: first time, later
END_TRIES = 60                       # copies to Drive at the very end of the long run, 30 seconds apart
RESTARTS = 5                         # of the long run, by the cell that follows it
WAIT_SECONDS = float(os.environ.get("KB_WAIT_SECONDS", 60))
WAIT_FOR_OTHERS = 30 * 60            # at the end, for a grid job of another session that an AETTA job needs


# ---- the machine --------------------------------------------------------------------------------
def nvidia(query):
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 else None
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None


def hardware(a):
    import importlib.metadata as md
    import platform
    import torch
    info = {"session": K.session_label(a.out), "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "gpu": nvidia("name") or "no NVIDIA GPU", "gpu_memory_mb": nvidia("memory.total"),
            "driver": nvidia("driver_version"), "cpu_cores": os.cpu_count(), "system": platform.system(),
            "system_memory_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB, 1),
            "disk_free_gb": round(K.free_bytes(a.out) / GB, 1), "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "cuda_usable": torch.cuda.is_available(),
            "packages": dict(sorted((d.metadata["Name"] or "", d.version) for d in md.distributions()))}
    path = os.path.join(a.out, "reports", "hardware_and_libraries.json")
    K.write_json(path, (K.read_json(path) or []) + [info])
    for k in ("gpu", "gpu_memory_mb", "cpu_cores", "system_memory_gb", "disk_free_gb", "python", "torch", "cuda"):
        say(f"  {k.replace('_', ' ')}: {info[k]}")
    if a.device == "cuda" and not info["cuda_usable"]:
        sys.exit("ERROR: this runtime has no GPU. Choose Runtime, Change runtime type, a GPU, then Run all.")


# ---- begin --------------------------------------------------------------------------------------
def place(a):
    return K.results_folder(a.drive, a.session) if a.drive else None


def models_of(a, st):
    """The source models that the chosen jobs of this session use."""
    used = {j[1] for j in chosen(a, st)}
    return [m for m in K.MODELS if m in used]


def chosen(a, st):
    """The jobs of this session in the fixed order; --jobs picks some of them by run part or by full name.

    A full name may also be a job of another session, for the case that this session did not start. Jobs of a source
    model that did not pass its check (READY.json) are left out."""
    fits = lambda j: (st.seeds is None or j[2] in st.seeds) and not (st.aetta_in_grid and j[0] in K.AETTA_PARTS)  # noqa: E731
    jobs = [j for j in st.session_jobs(a.session) if fits(j)]
    if a.jobs:
        others = {K.full_name(j): j for x in K.LETTERS if x != a.session for j in K.SESSION_JOBS[x] if fits(j)}
        unknown = [x for x in a.jobs if x not in others and not any(x in (j[0], K.full_name(j)) for j in jobs)]
        if unknown:
            sys.exit(f"ERROR: not a job of session {a.session}: {', '.join(unknown)}. Its jobs are:\n  "
                     + "\n  ".join(K.full_name(j) for j in jobs)
                     + "\nA job of another session can be named with its full name, for example R1_resnet18_s201_seed4.")
        jobs = [j for j in jobs if j[0] in a.jobs or K.full_name(j) in a.jobs] + [others[x] for x in dict.fromkeys(a.jobs) if x in others]
    lost = (K.read_json(os.path.join(a.out, K.READY)) or {}).get("failed_models") or []
    return [j for j in jobs if j[1] not in lost]


def stored_bytes(root):
    """What the run has put into the Drive folder already; it does not need space a second time."""
    return sum(os.path.getsize(os.path.join(d, n)) for x in ("data", "models") for d, _, names in os.walk(os.path.join(root, x))
               for n in names)


def begin(a):
    here = place(a)
    if here:
        os.makedirs(here, exist_ok=True)
        D.mark_drive(a.drive)
    going = K.is_running(a.out, "launcher")
    label = D.open_session(a.out, here, wait=True)
    if going:
        say("The long run of this machine is still going on; nothing was changed.")
        return
    n, broken = D.restore(a.out, here)
    if a.drive and a.benchmark == "cifar100c" and not D.read_ready(a.drive) and a.session == "A":
        free, need = K.free_bytes(a.drive), SPACE_FIRST[a.save_logits] - stored_bytes(a.drive)
        if free < need:
            sys.exit(f"ERROR: only {free / GB:.0f} GB are free on Google Drive; {need / GB:.0f} GB are needed. Make space "
                     "(empty the trash of Google Drive too), then choose Run all again.")
    test = K.json.loads(a.test) if a.test else {}
    K.fix_settings(a.out, K.make_settings(a.benchmark, a.save_logits, a.aetta_in_grid, **test))
    K.write_json(status_path(a.out), {"state": "not started", "message": ""})
    say(f"Session {a.session}, label {label}. Files brought back from Drive: {n}.")
    for b in broken:
        say(f"  not complete on Drive, will be computed again: {b}")
    for j in chosen(a, K.Settings(a.out)):
        if j not in K.SESSION_JOBS[a.session]:
            say(f"  {K.full_name(j)} belongs to session {K.planned_session(j)}. Do this only if that session is not running.")
    D.sync(a.out, here, label)


# ---- one task -----------------------------------------------------------------------------------
class Stop(Exception):
    """The whole run must stop."""


class Runner:
    """Runs the worker programs one after the other and copies to Drive beside them."""

    def __init__(self, a, show=False):
        self.a, self.show, self.session = a, show, K.session_label(a.out)
        self.last_sync, self.last_copy, self.drive_error = time.time(), time.time(), ""
        self.failed, self.blocked, self.notes, self.now, self.place = {}, [], {}, "", place(a)
        self.space = ""

    def status(self, state="running", message=""):
        K.write_json(status_path(self.a.out), dict(
            state=state, message=message, updated=round(time.time()), pid=os.getpid(), running=self.now,
            jobs=chosen(self.a, K.Settings(self.a.out)), failed=self.failed, blocked=self.blocked, notes=self.notes,
            drive_error=self.drive_error, space=self.space,
            last_copy=self.last_copy if self.a.drive else None))

    def copy(self, must_work=False):
        """New results to Drive. If Drive does not answer, the work goes on; only at the very end it must succeed."""
        tries = END_TRIES if must_work else 1
        for attempt in range(1, tries + 1):
            try:
                if self.place:
                    D.demand_drive(self.a.drive)
                    D.still_mine(self.place, self.session)          # also a sign of life when nothing is new
                n = D.sync(self.a.out, self.place, self.session)
                self.drive_error, self.last_copy = "", time.time()
                self.last_sync = time.time()
                return n
            except OSError as e:                              # Drive hiccup: try again later
                self.drive_error = str(e) or type(e).__name__
                self.last_sync = time.time()
                say(f"[launcher] copy to Drive failed, will be repeated: {e}")
                if attempt < tries:
                    self.status()
                    K.pause(30)
        if must_work:
            raise Stop("Google Drive cannot be written: " + self.drive_error)
        return 0

    def command(self, script, args):
        a = self.a
        c = [sys.executable, "-u", "-B", K.bundle_path(script), *args, "--data-root", a.data_root, "--out", a.out,
             "--device", a.device, "--threads", str(threads(a))]
        if script == "check_data.py":
            keep = a.data_on_drive or (os.path.join(a.drive, "data") if a.drive else None)
            return c[:c.index("--device")] + (["--keep", keep] if keep else [])
        if script != "train_source.py":
            c += ["--parent", str(os.getpid())] + (["--drive", a.drive] if a.drive else [])
        return c

    def once(self, name, script, args):
        """Start a program and wait for it. Returns its exit code; its output goes to logs/<name>.log."""
        log = os.path.join(self.a.out, "logs", name + ".log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        n = str(threads(self.a))
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n)
        start = os.path.getsize(log) if os.path.exists(log) else 0
        with open(log, "a") as f:
            p = subprocess.Popen(self.command(script, args), stdout=f, stderr=subprocess.STDOUT, env=env)
        self.now, shown = name, start
        try:
            while True:
                code = p.poll()
                if self.show:
                    with open(log, "rb") as f:
                        f.seek(shown)
                        data = f.read()
                    data = data[:data.rfind(b"\n") + 1]
                    if data:
                        say(data.decode(errors="replace").rstrip("\n"))
                        shown += len(data)
                if code is not None:
                    return code
                self.status()
                if time.time() - self.last_sync > SYNC_SECONDS:
                    self.copy()
                time.sleep(1)
        finally:
            self.now = ""
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()

    def job(self, name, script, args, count, most=MAX_FAILURES):
        """Repeat a job after an error; give up after three failures without a new unit. Returns None after a failed
        gradient check. Drive or the GPU may be away for some minutes, so there is a pause before every new start."""
        failures = 0
        while True:
            before = count()
            say(f"[launcher] start {name} ({before} finished)")
            code = self.once(name, script, args)
            if code == 0:
                say(f"[launcher] finished {name}")
                self.failed.pop(name, None)
                return True
            log = tail(os.path.join(self.a.out, "logs", name + ".log"))
            if code == EXIT_GUARD:
                return None
            failures = 1 if count() > before else failures + 1
            say(f"[launcher] {name} stopped with an error (failure {failures}):\n{log}")
            if failures >= most:
                self.failed[name] = log
                return False
            self.status()
            K.pause(PAUSES[failures > 1])


def threads(a):
    return a.threads or (1 if a.device == "cuda" else max(1, (os.cpu_count() or 2) // 2))


def tail(path, n=12):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:]).rstrip()
    except OSError:
        return ""


def must(code, text):
    if code:
        sys.exit("ERROR: " + text)


# ---- data and source models -----------------------------------------------------------------------
def patiently(what):
    """A step that writes to Drive: tried again after a hiccup."""
    for attempt in range(30):
        try:
            return what()
        except OSError as e:
            say(f"[launcher] Drive did not answer, trying again: {e}")
            K.pause(30)
    sys.exit("ERROR: Google Drive cannot be written. Check that it is connected and not full, then choose Run all again.")


def clock():
    return time.strftime("%H:%M:%S")


def build_shared(a, r, st):
    """Session A: everything that all sessions share. An interrupted session goes on with what is stored already."""
    if a.drive:
        n = D.restore_unfinished_shared(a.out, a.drive)
        if n:
            say(f"Shared files brought back from an earlier session A: {n}.")
    store = lambda: patiently(lambda: D.publish(a.out, a.drive, r.place, r.session))  # noqa: E731
    images, loading, lost = st.benchmark == "cifar100c", None, []

    def step(what, m, text):
        """Training or source pass of a model, tried twice. Without the second model the others can still work; without
        the first one nothing can."""
        if r.job(f"{what}_{m}", "train_source.py", [what, "--model", m], lambda: 0, most=2):
            store()
            return
        if m == K.RESNET:
            sys.exit(f"ERROR: {text} of {m} did not succeed. The reason is written above. Bring this output back.")
        lost.append(m)
        say(f"{clock()} {text} of {m} DID NOT SUCCEED. The run goes on without this model; all its jobs are left out.")

    def load():
        with open(os.path.join(a.out, "logs", "data_get.log"), "a") as f:
            return subprocess.Popen(r.command("check_data.py", ["get"]), stdout=f, stderr=subprocess.STDOUT)

    if images:
        if not r.job("data_clean", "check_data.py", ["clean"], lambda: 0, most=2):
            sys.exit("ERROR: CIFAR-100 could not be loaded. The reason is written above.")
        say(f"{clock()} CIFAR-100-C is being loaded while the source models are trained (log: logs/data_get.log).")
        loading = load()
    try:
        for m in K.MODELS:
            step("train", m, "The training")
        starts = 1
        while loading and (loading.poll() is None or loading.returncode):
            if loading.returncode:
                text = tail(os.path.join(a.out, "logs", "data_get.log"))
                if starts == 3:
                    sys.exit("ERROR: CIFAR-100-C could not be loaded:\n" + text)
                say(f"{clock()} Loading CIFAR-100-C ended with an error and is started again:\n{text}")
                K.pause(30)
                loading, starts = load(), starts + 1
            say(f"{clock()} Waiting for the images of CIFAR-100-C.")
            r.copy()
            try:
                loading.wait(WAIT_SECONDS)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if loading and loading.poll() is None:
            loading.terminate()
    must(r.once("data_check", "check_data.py", ["check"]), "the image files are not right.")
    for m in [m for m in K.MODELS if m not in lost]:
        step("source", m, "The source pass")
    if not r.job("draws", "train_source.py", ["draws"], lambda: 0, most=2):
        sys.exit("ERROR: the random draws could not be prepared. The reason is written above.")
    store()
    patiently(lambda: D.write_ready(a.out, a.drive, r.place, r.session, st.raw, lost))
    say(f"{clock()} " + (f"Only one source model is ready ({', '.join(lost)} failed). It is" if lost else "Both source models are")
        + " trained, stored on Drive and checked there. They are never trained again. Sessions B to D can go on now.")


def nothing_left(a, st):
    if not chosen(a, st):
        sys.exit("The second source model did not pass its check. This session has nothing to do; bring the reports back.")


def wait_for_shared(a, r, st):
    """Copy the shared files as soon as they are there; one line a minute until then."""
    models = models_of(a, st)
    while True:
        try:
            missing = D.fetch_shared(a.out, a.drive, models)
        except OSError as e:
            missing = [str(e)]
        if missing == []:
            break
        if not a.drive:
            sys.exit("ERROR: the source models are not there and no Drive folder was given.")
        say(f"{clock()} Waiting for session A: " + ("the source models are not ready yet." if missing is None else
            f"{len(missing)} files have not arrived on this machine yet.") + D.life_of_session_a(a.drive))
        r.copy()
        time.sleep(WAIT_SECONDS)
    ready = K.read_json(os.path.join(a.out, K.READY))
    if (ready["benchmark"], ready["test"]) != (st.benchmark, st.raw["test"]):
        sys.exit("ERROR: session A was started with other settings. Set them back.")
    if ready["code"] != K.code_hashes():
        text = "this is not the code zip that session A used."
        if not any(K.units_done(a.out, j, st) for j in chosen(a, st)):
            sys.exit(f"ERROR: {text} Put the right one into the Drive folder, then choose Run all again.")
        say(f"WARNING: {text} All sessions must use the same code zip, or the analysis will refuse the jobs.")
    say(f"{clock()} The shared files for {' and '.join(models)} are here, and every SHA-256 is right.")


def prepare(a):
    r, st = Runner(a, show=True), K.Settings(a.out)
    ready = D.read_ready(a.drive) if a.drive else K.read_json(os.path.join(a.out, K.READY))
    if a.session == "A" and not ready:
        build_shared(a, r, st)
        r.copy()
        return nothing_left(a, st)
    if st.benchmark == "cifar100c":                          # only session A may load the images from the internet
        what = "get" if a.session == "A" else "wait"
        must(r.once(f"data_{what}", "check_data.py", [what]), "the images could not be loaded.")
    wait_for_shared(a, r, st)
    nothing_left(a, st)
    must(r.once("data_check", "check_data.py", ["check"]), "the image files are not right.")
    r.copy()


# ---- the first steps ----------------------------------------------------------------------------
def guard(a):
    r, bad = Runner(a, show=True), []
    models = models_of(a, K.Settings(a.out))
    for m in models:
        code = r.once(f"guard_{m}", "run_cells.py", ["guard", "--model", m])
        if code == EXIT_GUARD:
            bad.append(m)
        else:
            must(code, f"the gradient check of {m} stopped with an error.")
    if len(bad) == len(models):
        sys.exit("ERROR: this machine did not pass the gradient check. No cell is computed.")


def selftest(a):
    cmd = [sys.executable, "-u", "-B", K.bundle_path("self_test.py"), "--data-root", a.data_root, "--out", a.out,
           "--device", a.device, "--threads", str(threads(a)), "--model", models_of(a, K.Settings(a.out))[0]]
    if subprocess.run(cmd).returncode:
        sys.exit(1)


def timing(a):
    import time_test
    r, st = Runner(a, show=True), K.Settings(a.out)
    file = os.path.join(a.out, "reports", "timing.json")
    for m in models_of(a, st):
        if ((K.read_json(file) or {}).get(m) or {}).get("session") == r.session:
            continue                                         # measured in this session already
        parts = sorted({j[0] for j in chosen(a, st) if j[1] == m}, key=K.PARTS.index)
        code = r.once(f"timing_{m}", "time_test.py", ["measure", "--model", m, "--parts", *parts])
        if code != EXIT_GUARD:
            must(code, "the timing test did not succeed.")
    time_test.plan(a.out, chosen(a, st))
    r.copy()


# ---- the long run -------------------------------------------------------------------------------
def status_path(out):
    return os.path.join(out, "locks", "launcher_status.json")


def is_complete(out, job, st):
    return K.units_done(out, job, st) == len(K.job_units(job, st))


def input_is_ready(a, job, st):
    """An AETTA job needs the finished grid job of any session. All other jobs need nothing."""
    if job[0] not in K.AETTA_PARTS:
        return True
    grid = (K.AETTA_PARTS[job[0]], *job[1:])
    return len(D.job_source(a.out, a.drive, grid, st)[1]) == len(K.job_units(grid, st))


def look_at_drive(a, r):
    """Before a job: little space gives a warning, almost none stops the run. A Drive that does not answer stops nothing."""
    if not a.drive:
        return
    try:
        r.space = ""
        D.space_left(a.drive, SPACE_JOB)
    except D.DriveFull as e:
        r.space = str(e)
        say(f"[launcher] {e}")
        if K.free_bytes(a.drive) < SPACE_STOP:
            raise Stop(str(e))
    except OSError as e:
        r.drive_error = str(e) or type(e).__name__


def ready_or_later(a, job, st):
    try:
        return input_is_ready(a, job, st)
    except OSError:                                          # the lists on Drive cannot be read at this moment
        return False


def do_jobs(a, r, st):
    """The chosen jobs in their order; a job that waits for another session is passed over until its input is there.
    A job that failed gets one more try after all others."""
    left, waited, again = [j for j in chosen(a, st) if not is_complete(a.out, j, st)], 0.0, set()
    while True:
        left = [j for j in left if j[1] not in r.blocked]
        if not left:
            left = [j for j in chosen(a, st) if K.full_name(j) in r.failed and j not in again and j[1] not in r.blocked]
            again.update(left)
            if not left:
                break
            say("[launcher] one more try for: " + ", ".join(map(K.full_name, left)))
        job = next((j for j in left if ready_or_later(a, j, st)), None)
        if job is None:
            if waited >= WAIT_FOR_OTHERS:
                for j in left:
                    again.add(j)
                left = []
                continue
            for j in left:
                r.notes[K.full_name(j)] = f"waits for {K.full_name((K.AETTA_PARTS[j[0]], *j[1:]))} of another session"
            r.status()
            r.copy()
            time.sleep(WAIT_SECONDS)
            waited += WAIT_SECONDS
            continue
        left.remove(job)
        part, model, seed = job
        name = K.full_name(job)
        r.notes.pop(name, None)
        look_at_drive(a, r)
        script, args = (("run_cells.py", ["cells"]) if part in K.GRID_PARTS else ("run_extras.py", ["--part", part]))
        if r.job(name, script, args + ["--model", model, "--seed", str(seed)], lambda: K.units_done(a.out, job, st)) is None:
            r.blocked.append(model)
            say(f"[launcher] {model} did not pass the gradient check on this machine; its jobs are left out")
        r.copy()
    return [j for j in chosen(a, st) if not is_complete(a.out, j, st)]


def check_earlier_sessions(a, r):
    """Check 4b, for every model with finished blocks of an earlier session."""
    for m in models_of(a, K.Settings(a.out)):
        code = r.once(f"check_{m}", "run_cells.py", ["check", "--model", m])
        if code not in (0, EXIT_GUARD):                      # perhaps Drive did not answer; a real difference stays one
            K.pause(PAUSES[0])
            code = r.once(f"check_{m}", "run_cells.py", ["check", "--model", m])
        if code == EXIT_GUARD:
            r.blocked.append(m)
        elif code:
            raise Stop("the comparison with an earlier session did not succeed:\n"
                       + tail(os.path.join(a.out, "logs", f"check_{m}.log")))


def run(a):
    out = a.out
    lock = K.Lock(out, "launcher")
    if not lock.take(wait=15):
        sys.exit("The long run is already going on.")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped by request"))
    st, r = K.Settings(out), Runner(a)
    r.status()
    try:
        missing = D.fetch_shared(out, a.drive, models_of(a, st))
        if missing is None or missing:
            raise Stop("the source models are not complete on this machine. Run the cell that prepares them again.")
        r.copy()
        check_earlier_sessions(a, r)
        left = do_jobs(a, r, st)
        if left:
            state, message = "unfinished", "Not finished: " + ", ".join(
                f"{K.full_name(j)}{' (' + r.notes[K.full_name(j)] + ')' if K.full_name(j) in r.notes else ''}" for j in left)
        else:
            state, message = "complete", f"All chosen jobs of session {a.session} are finished."
        r.status(state, message)
        r.copy(must_work=True)
        if r.place:
            D.close_session(r.place, r.session)
    except (Stop, SystemExit) as e:
        r.status("interrupted" if str(e) == "stopped by request" else "stopped", str(e))
        say(f"[launcher] stopped: {e}")
        raise SystemExit(1)
    except OSError as e:                                      # Drive or the disk: the notebook starts the run again
        r.status("stopped", f"OSError: {e}")
        raise
    except Exception as e:
        r.status("stopped", f"{type(e).__name__}: {e}")
        raise
    say(f"[launcher] {state}: {message}")


def start(a):
    if K.is_running(a.out, "launcher"):
        say("The long run is already going on in the background.")
        return
    K.write_json(status_path(a.out), {"state": "starting", "message": "", "jobs": chosen(a, K.Settings(a.out))})
    cmd = [sys.executable, "-u", "-B", os.path.abspath(__file__), "run", "--out", a.out, "--data-root", a.data_root,
           "--device", a.device, "--threads", str(a.threads), "--session", a.session] + (["--drive", a.drive] if a.drive else [])
    cmd += ["--data-on-drive", a.data_on_drive] if a.data_on_drive else []
    cmd += ["--jobs", *a.jobs] if a.jobs else []
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    with open(os.path.join(a.out, "logs", "launcher.log"), "a") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(60):
        time.sleep(0.5)
        if p.poll() is not None or (K.read_json(status_path(a.out)) or {}).get("state") != "starting":
            break
    say("The long run has started in the background.")


# ---- the monitor --------------------------------------------------------------------------------
def monitor(out):
    """Print the state of every job. Returns True while the long run is going on."""
    alive = K.is_running(out, "launcher")
    s, st = K.read_json(status_path(out)) or {"state": "not started"}, K.Settings(out)
    failed, notes, left = s.get("failed") or {}, s.get("notes") or {}, 0.0
    expected = (K.read_json(os.path.join(out, "reports", "time_plan.json")) or {}).get("jobs", {})
    say(clock() + (" The run is going on." if alive else f" The run is not going on (last state: {s['state']})."))
    say(f"{'job':<28}{'finished':>12}{'hours left':>12}   state")
    for job in map(tuple, s.get("jobs") or []):
        name, n, of = K.full_name(job), K.units_done(out, job, st), len(K.job_units(job, st))
        hours = expected[name]["hours"] * (of - n) / of if name in expected else None
        left += hours or 0.0
        state = ("done" if n == of else "running" if alive and s.get("running") == name else
                 "STOPPED WITH AN ERROR" if name in failed else notes[name] if name in notes else
                 "not yet" if alive else "not finished")
        say(f"{name:<28}{n:>5} of {of:<4}{'' if hours is None else f'{hours:.1f}':>12}   {state}")
    if expected:
        say(f"Expected hours for everything that is not finished: about {left:.1f}")
    age = time.time() - s["last_copy"] if s.get("last_copy") else 0
    if alive and (s.get("drive_error") or age > COPY_WARNING_SECONDS):
        say(f"\nWARNING: nothing has been copied to Drive for {age / 60:.0f} minutes "
            f"({s.get('drive_error') or 'the copy hangs or is very slow'}). Check that Drive is connected and not full; "
            "until then a disconnect loses the new blocks. If the connection to Drive is lost, press the stop button of this "
            "cell, run the second cell of the notebook, then this cell again.")
    if s.get("space"):
        say("\nWARNING: " + s["space"].replace("then choose Run all again", "the run goes on meanwhile"))
    for m in s.get("blocked") or []:
        say(f"\n{m} did not pass the gradient check on this machine; its jobs are left out here.")
    for name, log in failed.items():
        say(f"\n{name} stopped with an error. Last lines of its log:\n{log}")
    if s.get("message") and not alive:
        say("\n" + s["message"])
    return alive


def may_start_again(s):
    """After a death, or after a stop for a reason that can pass. Never after a check that says stop."""
    passing = str(s.get("message") or "").startswith(("Google Drive", "OSError"))
    return s.get("state") in ("running", "starting") or (s.get("state") == "stopped" and passing)


def follow(out, start_again, refresh=60):
    """Used by the notebook: show the monitor until the run ends; start again if it died or if Drive was away."""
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
            monitor(out)
            if alive:
                time.sleep(refresh)
                continue
            s = K.read_json(status_path(out)) or {}
            if may_start_again(s) and restarts < RESTARTS:
                restarts += 1
                say(f"The run ended unexpectedly ({s.get('message') or 'no message'}); starting it again.")
                if s.get("state") == "stopped":
                    K.pause(120)
                start_again()
                continue
            return s
    except KeyboardInterrupt:
        say("You stopped watching. The run itself goes on in the background. Run this cell again to watch it.")
        raise


def finish(a):
    """The last cell of the notebook: this session's new files, then what is complete in all sessions. Packing only on
    demand: the zips of one FINISH belong together, and the analysis refuses a mix."""
    label = K.session_label(a.out)
    for attempt in range(1, 11):
        try:
            D.demand_drive(a.drive)
            lock = K.read_json(os.path.join(place(a), D.LOCK_FILE)) or {}
            if lock.get("session") in (None, label):
                D.sync(a.out, place(a), label)
                if not K.is_running(a.out, "launcher"):
                    D.close_session(place(a), label)
            break
        except OSError as e:
            say(f"{clock()} Drive did not answer, trying again: {e}")
            if attempt == 10:
                sys.exit("ERROR: Google Drive cannot be written. Run the second cell of the notebook, then this cell again.")
            K.pause(30)
    say("All finished work of this session is in the Drive folder.")
    work = a.work or os.path.join(os.path.dirname(a.out), "finish")
    if a.pack:
        Z.finish(a.drive, work, a.predictions)
    else:
        Z.look(a.drive, work)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["begin", "hardware", "prepare", "guard", "selftest", "timing", "start", "run", "monitor",
                                    "sync", "finish"])
    p.add_argument("--session", choices=K.LETTERS, required=True, help="the letter of this notebook")
    p.add_argument("--out", required=True, help="working folder on this machine")
    p.add_argument("--drive", help="the whole folder of the run on Drive")
    p.add_argument("--data-root")
    p.add_argument("--data-on-drive", help="folder on Drive with the two image archives; default: data inside --drive")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--jobs", nargs="+", help="some jobs of this session only: run parts (R1) or full names")
    p.add_argument("--logits", dest="save_logits", action="store_true", help="SAVE_LOGITS = True")
    p.add_argument("--aetta-in-grid", action="store_true", help="AETTA_IN_GRID = True")
    p.add_argument("--benchmark", default="cifar100c", choices=list(K.BENCHMARKS))
    p.add_argument("--test", help="tests only: settings as JSON, see TEST_DEFAULTS in kb100_common.py")
    p.add_argument("--pack", action="store_true", help="finish: also make the zips")
    p.add_argument("--no-predictions", dest="predictions", action="store_false", help="finish: the small zip only")
    p.add_argument("--work", help="finish: folder on this machine in which the zips are made")
    a = p.parse_args()
    a.out = os.path.abspath(a.out)
    a.data_root = os.path.abspath(a.data_root or ".")
    a.drive = os.path.abspath(a.drive) if a.drive else None
    os.makedirs(a.out, exist_ok=True)
    if a.what == "sync":
        D.demand_drive(a.drive)
        say(f"Files copied to Drive: {D.sync(a.out, place(a), K.session_label(a.out))}")
    elif a.what == "monitor":
        monitor(a.out)
    elif a.what in ("prepare", "guard", "selftest", "timing") and K.is_running(a.out, "launcher"):
        say("The long run is going on in the background; this step was done before it and is skipped.")
    else:
        globals()[a.what](a)


if __name__ == "__main__":
    main()
