"""FINISH: look into the results folders of all sessions, say what is complete, and pack it (PLAN.md, F8 and the
amendment of 28 December 2026, f).

  python package_results.py --drive DRIVE_FOLDER --work FOLDER [--no-predictions]

It needs no GPU and no PyTorch, changes nothing in the results folders, and can be run at any time, also while the
sessions are still working. Files are first copied to --work and compared with their stored SHA-256, so a second run
is faster. It writes into the Drive folder:
  kbound_cifar100c_results.zip                 records of all complete jobs, reports and logs of all sessions
  kbound_cifar100c_predictions_<model>.zip     predicted classes and confidences of the complete jobs of a model
The zips of one run of FINISH belong together: the results zip holds the SHA-256 of the others. --look only prints the list.
Only complete jobs are packed. Every other job is named in MANIFEST.json and is "not run" for the analysis.
"""
import argparse
import json
import os
import secrets
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
import drive_store as D  # noqa: E402
import kb100_common as K  # noqa: E402
from kb100_common import say  # noqa: E402

RESULTS_ZIP = "kbound_cifar100c_results.zip"
FINISH_LOCK, FINISH_AGE = "finish_lock.json", 10 * 60
COPIES = 16


def predictions_zip(model):
    return f"kbound_cifar100c_predictions_{model}.zip"


# ---- bringing the files here ----------------------------------------------------------------------
def take(folder, here, rel, known=None):
    """Copy one file and compare it. True if it is here and right."""
    src, dst = os.path.join(folder, rel), os.path.join(here, rel)
    if known and D.has_size(here, rel, known["size"]) and K.sha256(dst) == known["sha256"]:
        return True
    try:
        D.copy(src, dst)
    except OSError:
        return False
    return not known or K.sha256(dst) == known["sha256"]


def take_many(tasks, tries=3, wait=5):
    """True or False for every task. Failed files are tried again after a short pause."""
    ok = [False] * len(tasks)
    for attempt in range(tries):
        left = [i for i, good in enumerate(ok) if not good]
        if not left:
            break
        if attempt:
            K.pause(wait)
        with ThreadPoolExecutor(COPIES) as pool:
            for i, good in zip(left, pool.map(lambda i: take(*tasks[i]), left)):
                ok[i] = good
    return ok


def is_there(path):
    """Like os.path.exists, but a Drive that does not answer is not taken for a file that is not there."""
    for attempt in range(5):
        try:
            os.stat(path)
            return True
        except (FileNotFoundError, NotADirectoryError):
            return False
        except OSError:
            K.pause(5)
    raise SystemExit(NO_LISTS)


NO_LISTS = ("ERROR: Google Drive did not give all lists of finished work. Nothing was packed. Run this cell again.")


class Sessions:
    """What the results folders hold: lists of finished units, reports, logs, settings."""

    def __init__(self, root, work):
        self.root, self.work = root, work
        self.ready = D.read_ready(root)
        self.folders = D.result_folders(root)
        self.here = {x: os.path.join(work, f"results_{x}") for x in self.folders}
        self.settings = {}
        needed, others = [], []
        for x, folder in self.folders.items():
            lists = [r for r in K.list_files() if is_there(os.path.join(folder, r))]
            for r in lists + D._single_files(folder):
                (others if r.startswith(("logs/", "reports/")) else needed).append((folder, self.here[x], r))
        # A list that cannot be read must not look like work that was never done.
        if not all(take_many(needed, tries=5)):
            raise SystemExit(NO_LISTS)
        lost = len(others) - sum(take_many(others, tries=5))
        if lost:                                              # a log can grow while it is copied
            say(f"{lost} logs or reports could not be copied. If a report is missing, the analysis will say so.")
        for x, here in self.here.items():
            self.settings[x] = K.read_json(K.settings_path(here))
        one = {json.dumps([v["benchmark"], v["test"]], sort_keys=True) for v in self.settings.values() if v}
        if len(one) > 1:
            raise SystemExit("ERROR: the sessions were started with different settings. Stop and report this.")
        raw = next((v for v in self.settings.values() if v), None) or self.ready
        if not raw:
            raise SystemExit("There is nothing to pack yet: no session has started in this Drive folder.")
        self.raw = {"benchmark": raw["benchmark"], "test": raw["test"]}
        os.makedirs(work, exist_ok=True)
        K.write_json(K.settings_path(work), {**K.make_settings(raw["benchmark"]), "test": raw["test"]})
        self.st = K.Settings(work)

    def state(self, job):
        """The session with the most finished units of a job, and their lines. Units of two sessions are never mixed."""
        units, best = K.job_units(job, self.st), (None, {})
        planned = K.planned_session(job)
        for x in sorted(self.here, key=lambda x: x != planned):
            done = K.finished(self.here[x], K.job_list_file(job))
            lines = {u: done[u] for u in units if u in done}
            if len(lines) > len(best[1]):
                best = (x, lines)
        return units, best[0], best[1]


# ---- completeness -------------------------------------------------------------------------------
def names_of(rows, second):
    return [(r["condition"], r[second]) for r in rows]


def check_block(here, st, job, block, line, draws):
    """What is wrong with the records of a finished block of the grid (an empty list if nothing is)."""
    (_, model, seed), bad, conds, rows = job, [], st.conditions_of(block), {}
    for name in K.RECORD_FILES:
        rel = K.record_file(model, seed, block, name)
        if rel not in line["files"]:
            return [f"{name} is not named in the line of the block"]
        rows[name] = K.read_lines(os.path.join(here, rel))
    if names_of(rows["cells.jsonl"], "method") != K.cell_names(conds):
        bad.append("cells.jsonl does not hold every planned record once")
    if names_of(rows["estimates.jsonl"], "method") != K.aetta_names(conds):
        bad.append("estimates.jsonl does not hold every planned record once")
    if names_of(rows["morpheus.jsonl"], "set") != [(c, s) for c in conds for s in ("stream", "pool")]:
        bad.append("morpheus.jsonl does not hold every planned record once")
    if any(K.array_file(k, model, seed, block) not in line["files"] for k in ("outputs", "weights")):
        bad.append("an array file is not named in the line of the block")
    return bad + check_cells(rows["cells.jsonl"], st, job, draws)


def check_cells(rows, st, job, draws):
    bad = []
    for r in rows:
        if (r["benchmark"], r["model"], r["stream_seed"]) != (st.benchmark, *job[1:]):
            bad.append("a record of another job")
        if not K.finite(r["B"]) or draws.get(r["condition"]) != r["draw_sha"]:
            bad.append(f"{r['condition']}, {r['method']}: benefit not finite, or another draw")
    return bad


def check_unit(here, st, job, unit, line, draws):
    """The same for a unit of an extra part. Clean and long streams have no stored draw to compare with."""
    part, block, names = job[0], unit[3], K.extra_files(*unit)
    if set(names) != set(line["files"]):
        return ["the line of the unit does not name the planned files"]
    rows = K.read_lines(os.path.join(here, names[0]))
    if part in K.AETTA_PARTS:
        return [] if names_of(rows, "method") == K.aetta_names(st.conditions_of(block)) else ["not every planned estimate once"]
    if part in K.POEM_PARTS or part == "R6":
        conds = st.conditions_of(block)
        want = [(c, "poem_replay") for c in conds] if part == "R6" else K.poem_names(conds)
        return ([] if names_of(rows, "method") == want else ["not every planned record once"]) + check_cells(rows, st, job, draws)
    if part == "R3":
        return [] if len(rows) == 3 * len(st.conditions_of(K.blocks()[0])) else ["not every planned record once"]
    want = [(m, lr, size) for m, lr, size in K.long_runs(K.split_long(block)[1])]
    return [] if [(r["method"], r["lr"], r["batch"]) for r in rows] == want else ["not every planned run once"]


def wanted_files(line, predictions):
    """Records always; arrays for the predictions zips. Weights and logits stay on Drive."""
    return {r: v for r, v in line["files"].items() if r.endswith(".jsonl")
            or (predictions and r.startswith(("outputs/", "extras/")))}


def job_report(s, job, predictions):
    """One entry of the list of jobs, and the lines of its units if the job is complete."""
    units, x, lines = s.state(job)
    entry = {"part": job[0], "job": K.full_name(job), "model": job[1], "stream_seed": job[2], "session": x,
             "units": len(lines), "planned_units": len(units), "status": "INCOMPLETE" if lines else "NOT_RUN"}
    if len(lines) < len(units):
        return entry, None
    folder, here = s.folders[x], s.here[x]
    files = [(r, v) for line in lines.values() for r, v in wanted_files(line, predictions).items()]
    ok = take_many([(folder, here, r, v) for r, v in files])
    wrong = {r: ["missing on Drive, or damaged"] for (r, _), good in zip(files, ok) if not good}
    if not wrong:
        draws = K.read_json(os.path.join(s.work, "reference", f"draws_seed{job[2]}.json"), {})
        for u in units:
            bad = (check_block(here, s.st, job, u, lines[u], draws) if job[0] in K.GRID_PARTS else
                   check_unit(here, s.st, job, u, lines[u], draws))
            if bad:
                wrong[u if isinstance(u, str) else u[3]] = bad[:3]
    if job[0] in K.GRID_PARTS and not os.path.exists(os.path.join(here, K.job_dir(*job[1:]), "manifest.json")):
        wrong["manifest.json"] = ["missing"]
    if wrong:
        entry["wrong"] = wrong
        return entry, None
    entry["status"] = "COMPLETE"
    return entry, lines


def shared_ready(s, predictions):
    """Bring the shared files that the zips need. Returns the state of R0."""
    if not s.ready:
        return "INCOMPLETE" if os.path.isdir(os.path.join(s.root, "models")) else "NOT_RUN"
    small = lambda r: r.startswith("reference/") or r.endswith("_training.json") or r.endswith("source_split.npz") or r.endswith("_source_files.json")  # noqa: E731
    big = lambda r: r.startswith("frozen/") or (r.startswith("models/") and not r.endswith("_checkpoints.pt"))  # noqa: E731
    want = [r for r in s.ready["files"] if small(r) or (predictions and big(r))]

    def one(rel):
        v, dst = s.ready["files"][rel], os.path.join(s.work, rel)
        if not (os.path.exists(dst) and K.sha256(dst) == v["sha256"]):
            try:
                D.copy_patiently(os.path.join(s.root, K.shared_place(rel)), dst)
            except OSError:
                return False
        return K.sha256(dst) == v["sha256"]

    with ThreadPoolExecutor(COPIES) as pool:
        ok = all(list(pool.map(one, want)))
    return "COMPLETE" if ok else "INCOMPLETE"


def part_states(entries, r0):
    parts = {"R0": r0}
    for part in K.PARTS[1:]:
        states = {e["status"] for e in entries if e["part"] == part}
        parts[part] = states.pop() if len(states) == 1 else "INCOMPLETE" if states else "NOT_RUN"
    return parts


# ---- comparisons between the sessions ---------------------------------------------------------------
def compare_sessions(s, entries):
    """Same code everywhere? Same numbers in the timing test of every machine? Lines to show, and a record of both."""
    lines, code = [], {}
    for e in entries:
        if e["part"] in K.GRID_PARTS and e["status"] == "COMPLETE":
            man = K.read_json(os.path.join(s.here[e["session"]], K.job_dir(e["model"], e["stream_seed"]), "manifest.json"))
            sha = {k: v for k, v in man["fixed"]["sha256"].items() if k != "model"}
            code.setdefault(json.dumps(sha, sort_keys=True), []).append(e["job"])
    if len(code) > 1:
        lines.append("WARNING: the grid jobs were not all made with the same code files. The analysis will refuse them. "
                     + " / ".join(", ".join(v) for v in code.values()))
    prints = {}
    for x, here in s.here.items():
        for m, t in (K.read_json(os.path.join(here, "reports", "timing.json")) or {}).items():
            prints.setdefault(m, {})[x] = t.get("fingerprint", {})
    record = {"same_code": len(code) < 2, "timing_test_cells": {}}
    for m, by in prints.items():
        common = set.intersection(*(set(v) for v in by.values()))
        equal = [c for c in common if len({v[c] for v in by.values()}) == 1]
        record["timing_test_cells"][m] = {"sessions": sorted(by), "compared": len(common), "equal": len(equal)}
        if len(by) > 1:
            lines.append(f"{m}: {len(equal)} of {len(common)} cells of the timing test are equal in every number on the "
                         f"machines of sessions {', '.join(sorted(by))}.")
    return lines, record


# ---- zips ---------------------------------------------------------------------------------------
def make_zip(path, entries, manifest):
    """entries: name in the zip -> path or bytes. Returns the SHA-256 of the finished zip."""
    tmp, files = K.tmp_name(path), {}
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for rel in sorted(entries):
            if isinstance(entries[rel], bytes):
                data = entries[rel]
                z.writestr(zipfile.ZipInfo(rel, time.localtime()[:6]), data, zipfile.ZIP_DEFLATED)
                files[rel] = {"size": len(data), "sha256": K.hashlib.sha256(data).hexdigest()}
            else:                                              # arrays are compressed already
                kind = zipfile.ZIP_STORED if rel.endswith(".npz") else zipfile.ZIP_DEFLATED
                z.write(entries[rel], rel, kind)
                files[rel] = {"size": os.path.getsize(entries[rel]), "sha256": K.sha256(entries[rel])}
        z.writestr("MANIFEST.json", json.dumps({**manifest, "files": files}, indent=1))
    verify(tmp)
    os.replace(tmp, path)
    return K.sha256(path)


def verify(path):
    """Read the finished zip back and compare every file with the manifest."""
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("MANIFEST.json"))
        if set(z.namelist()) - {"MANIFEST.json"} != set(manifest["files"]):
            raise SystemExit("ERROR: the zip does not contain the files named in its manifest.")
        for rel, known in manifest["files"].items():
            h = K.hashlib.sha256()
            with z.open(rel) as f:
                for block in iter(lambda: f.read(1 << 22), b""):
                    h.update(block)
            if h.hexdigest() != known["sha256"]:
                raise SystemExit(f"ERROR: {rel} is damaged inside the zip.")
    return manifest


def whole_lines(path):
    """A log may still be growing: only complete lines."""
    with open(path, "rb") as f:
        data = f.read()
    return data[:data.rfind(b"\n") + 1]


def as_lines(rows):
    return "".join(json.dumps(x) + "\n" for x in rows).encode()


def results_entries(s, complete):
    """The files of all sessions as if there were one results folder; what belongs to a session under sessions/<letter>/."""
    entries = {n: K.document_path(n) for n in ("PLAN.md", "METHODS.md")}
    for rel in (s.ready or {}).get("files", {}):
        if os.path.exists(os.path.join(s.work, rel)) and (rel.startswith("reference/") or rel.endswith(".json")
                                                          or rel.endswith("source_split.npz")):
            entries[rel] = os.path.join(s.work, rel)
    for x, here in s.here.items():
        for rel in D._single_files(here):
            if rel.startswith("logs/"):
                entries[f"sessions/{x}/{rel}"] = whole_lines(os.path.join(here, rel))
            elif not rel.startswith("records/"):
                entries[f"sessions/{x}/{rel}"] = os.path.join(here, rel)
    extra_lines = []
    for job, (x, lines) in complete.items():
        here = s.here[x]
        if job[0] in K.GRID_PARTS:
            folder = K.job_dir(*job[1:])
            for name in K.RECORD_FILES:                       # joined in the order of the blocks
                entries[f"{folder}/{name}"] = b"".join(
                    whole_lines(os.path.join(here, K.record_file(*job[1:], b, name))) for b in lines)
            entries[f"{folder}/blocks.jsonl"] = as_lines(lines.values())
            entries[f"{folder}/manifest.json"] = os.path.join(here, folder, "manifest.json")
        else:
            extra_lines += lines.values()
            for line in lines.values():
                entries.update({r: os.path.join(here, r) for r in line["files"] if r.endswith(".jsonl")})
    if extra_lines:
        entries[K.EXTRAS_LIST] = as_lines(extra_lines)
    return entries


def predictions_entries(s, complete, model):
    entries = {}
    for job, (x, lines) in complete.items():
        if job[1] == model:
            for line in lines.values():
                entries.update({r: os.path.join(s.here[x], r) for r in line["files"]
                                if r.endswith(".npz") and r.startswith(("outputs/", "extras/"))})
    if entries:
        for rel in [f"models/{model}{e}" for e in (".pt", "_source.npz", "_checkpoint_pred.npz")] + [
                f"frozen/{model}/{b}.npz" for b in s.st.set_list()]:
            entries[rel] = os.path.join(s.work, rel)
    return entries


def take_finish_lock(root):
    """Two machines do not pack at the same time. The sign of life is renewed after every job."""
    path, mine = os.path.join(root, FINISH_LOCK), secrets.token_hex(4)
    old = K.read_json(path)
    if old and time.time() - old.get("started_at", 0) < FINISH_AGE:
        raise SystemExit("Another machine is packing the results at this moment. Run this cell again in 10 minutes.")
    sign = lambda: K.write_json(path, {"id": mine, "started_at": round(time.time(), 1)})  # noqa: E731
    sign()
    return path, sign


def look(root, work):
    """Print which jobs are complete in the lists of finished units. No record is opened and nothing is packed."""
    s, entries = Sessions(root, work), []
    for part in K.PARTS[1:]:
        for m, seed in s.st.jobs(part):
            units, x, lines = s.state((part, m, seed))
            entries.append({"part": part, "job": K.full_name((part, m, seed)), "model": m, "stream_seed": seed, "session": x,
                            "units": len(lines), "planned_units": len(units), "status":
                            "COMPLETE" if len(lines) == len(units) else "INCOMPLETE" if lines else "NOT_RUN"})
    show({"status": part_states(entries, "COMPLETE" if s.ready else "INCOMPLETE"), "jobs": entries})
    return entries


def finish(root, work, predictions=True):
    """Returns (manifest, path of the results zip on this machine)."""
    D.demand_drive(root)
    s = Sessions(root, work)
    for name in os.listdir(work):                             # zips of an earlier FINISH do not belong to this one
        if name.endswith(".zip"):
            os.remove(os.path.join(work, name))
    lock, sign = take_finish_lock(root)
    try:
        r0 = shared_ready(s, predictions)
        entries, complete = [], {}
        for part in K.PARTS[1:]:
            for m, seed in s.st.jobs(part):
                e, lines = job_report(s, (part, m, seed), predictions)
                entries.append(e)
                sign()
                if lines:
                    complete[part, m, seed] = (e["session"], lines)
        notes, record = compare_sessions(s, entries)
        if r0 != "COMPLETE" and complete:
            raise SystemExit("ERROR: the shared folder models/ is not complete on Drive, but jobs are finished. Run this "
                             "cell again in a few minutes; if it happens again, stop and report this.")
        hashes = {predictions_zip(m): None for m in K.MODELS}
        for m in K.MODELS if predictions else []:
            files = predictions_entries(s, complete, m)
            if files:
                path = os.path.join(work, predictions_zip(m))
                hashes[predictions_zip(m)] = make_zip(path, files, {"model": m, "settings": s.raw})
                D.copy_patiently(path, os.path.join(root, predictions_zip(m)))
                sign()
                say(f"  {predictions_zip(m)}: {len(files)} files, {os.path.getsize(path) / 1e9:.2f} GB")
        manifest = {"made_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                    "settings": {**s.raw, "sessions": s.settings}, "status": part_states(entries, r0), "jobs": entries,
                    "between_sessions": record, "prediction_zips": hashes}
        path = os.path.join(work, RESULTS_ZIP)
        make_zip(path, results_entries(s, complete), manifest)
        D.copy_patiently(path, os.path.join(root, RESULTS_ZIP))
    finally:
        if os.path.exists(lock):
            os.remove(lock)
    show(manifest, notes)
    say(f"\nPacked at {time.strftime('%H:%M:%S')}. These files belong together; take all of them from this FINISH:")
    for name, h in [(RESULTS_ZIP, K.sha256(path))] + [(n, h) for n, h in hashes.items() if h]:
        say(f"  {name}: {os.path.getsize(os.path.join(work, name)) / 1e6:.1f} MB, SHA-256 begins with {h[:8]}")
    return manifest, path


def show(manifest, notes=()):
    """Which run parts and jobs are complete, and which are missing. No result is shown."""
    say(f"{'part':<6}{'state':<14}{'complete jobs':<16}missing jobs (session, finished units)")
    for part, state in manifest["status"].items():
        jobs = [e for e in manifest["jobs"] if e["part"] == part]
        done = [e for e in jobs if e["status"] == "COMPLETE"]
        left = [f"{e['model']} seed {e['stream_seed']} ("
                + K.planned_session((part, e["model"], e["stream_seed"]))
                + f", {e['units']} of {e['planned_units']})" for e in jobs if e["status"] != "COMPLETE"]
        say(f"{part:<6}{state.replace('_', ' ').lower():<14}{(f'{len(done)} of {len(jobs)}' if jobs else '-'):<16}" + "; ".join(left))
    for e in manifest["jobs"]:
        for unit, bad in e.get("wrong", {}).items():
            say(f"  WRONG in {e['job']}, {unit}: {'; '.join(bad)}")
    for x in notes:
        say(x)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drive", required=True, help="the whole folder of the run on Drive")
    p.add_argument("--work", required=True, help="a folder on this machine")
    p.add_argument("--no-predictions", dest="predictions", action="store_false")
    p.add_argument("--look", action="store_true", help="only print which jobs are complete")
    a = p.parse_args()
    if a.look:
        look(os.path.abspath(a.drive), os.path.abspath(a.work))
        sys.exit()
    finish(os.path.abspath(a.drive), os.path.abspath(a.work), a.predictions)
