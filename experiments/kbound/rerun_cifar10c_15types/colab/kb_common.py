"""Shared pieces of the 15-type bundle: names, the grid, reading records, completeness, hashes.

Uses only the standard library, so it also works where PyTorch is not installed.
"""
import fcntl
import hashlib
import json
import math
import os
import secrets
import shutil
import sys
import time

BUNDLE = os.path.dirname(os.path.abspath(__file__))
GENERATOR = "repo/docs/research/kbound/scripts/cifar_tent_mps_v2.py"
CHECKSUMS = "reference/checksums.json"
DRAWS = "reference/draw_hashes.json"
SAVED = "reference/saved_frozen_values.json"
ARGUMENTS = "reference/original_arguments.json"

# One checkpoint, the one of the original run. One job for each stream seed.
CHECKPOINTS = {"original": "checkpoints/resnet18_cifar.pt"}
SEEDS = [0, 1, 2, 3, 4]
METHODS = ["tent", "eata", "sar"]

# The grid in the generator's order. run_replication.py stops if the generator says otherwise.
CORRUPTIONS = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
               "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
               "jpeg_compression"]
SEVERITIES = [1, 3, 5]
BATCHES = ["small"]                # --batch-regimes small: 16 images in a batch
COMPOSITIONS = ["iid", "imbalanced", "single_class"]
STRENGTHS = ["aggressive"]         # --aggressiveness aggressive: 50 passes over the stream
REPEATS = 2
ADAPT_LR = 0.004                   # --adapt-lr 0.004: replaces the learning rate of the grid for every adapter
STEPS = 50
BATCH_IMAGES = 16

Z_NAMES = ["pre_entropy", "pre_conf", "pre_pbal", "post_entropy", "post_conf", "post_pbal",
           "pbal_drop", "entropy_drop", "frac_highconf", "marginal_KL", "update_norm"]


def all_conditions():
    return [f"{c}|s{s}|{b}|{k}|{a}|r{r}" for c in CORRUPTIONS for s in SEVERITIES for b in BATCHES
            for k in COMPOSITIONS for a in STRENGTHS for r in range(REPEATS)]


def setting_of(condition):
    """Batch size and strength are the same everywhere in this grid; the kind of stream is what differs."""
    return (condition.split("|")[3],)


def timing_conditions():
    """One condition for every kind of stream (the first of its kind in grid order)."""
    out, seen = [], set()
    for c in all_conditions():
        s = setting_of(c)
        if s in seen:
            continue
        seen.add(s)
        out.append(c)
    return out


def select_cells(max_cells=0, one_per_setting=False):
    """The (condition, adapter) pairs of a job in the order in which they are computed."""
    conds = timing_conditions() if one_per_setting else all_conditions()
    cells = [(c, m) for c in conds for m in METHODS]
    return cells[:max_cells] if max_cells else cells


# ---- files -------------------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def bundle_path(rel):
    return os.path.join(BUNDLE, rel)


def job_name(ckpt, seed):
    return f"{ckpt}_seed{seed}"


def job_dir(out, ckpt, seed):
    return os.path.join(out, "records", ckpt, f"seed{seed}")


def records_path(out, ckpt, seed):
    return os.path.join(job_dir(out, ckpt, seed), "cells.jsonl")


def log_path(out, ckpt, seed):
    return os.path.join(out, "logs", job_name(ckpt, seed) + ".log")


def read_records(path):
    """Complete lines only. A half-written last line is ignored; damage elsewhere is an error."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        data = f.read()
    lines = data.split(b"\n")
    lines.pop()                       # empty after a complete file, else the unfinished line
    out = []
    for i, line in enumerate(lines):
        try:
            out.append(json.loads(line))
        except ValueError:
            raise SystemExit(f"ERROR: line {i + 1} of {path} is damaged. Do not continue; bring this file back.")
    return out


def complete_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path, "rb") as f:
        return f.read().count(b"\n")


def drop_unfinished_line(path):
    """After an interruption the last line may be cut off: remove it, keep everything before it."""
    if not os.path.exists(path):
        return False
    with open(path, "rb+") as f:
        data = f.read()
        keep = data.rfind(b"\n") + 1
        if keep == len(data):
            return False
        f.truncate(keep)
    return True


class Lock:
    """A lock on the local disk. The system frees it when the process ends, however it ends."""

    def __init__(self, out, name):
        os.makedirs(os.path.join(out, "locks"), exist_ok=True)
        self.path = os.path.join(out, "locks", name + ".lock")
        self.f = None

    def take(self, wait=0):
        self.f = open(self.path, "w")
        end = time.time() + wait
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except OSError:
                if time.time() >= end:
                    self.f.close()
                    self.f = None
                    return False
                time.sleep(1)

    def free(self):
        if self.f:
            self.f.close()
            self.f = None


def is_running(out, name):
    lock = Lock(out, name)
    if lock.take():
        lock.free()
        return False
    return True


def machine_id(out):
    """A random label of this working folder. It is kept in "locks", which is never copied to Drive, so a
    new Colab machine always gets a new label and has to pass the gradient check itself."""
    path = os.path.join(out, "locks", "machine_id")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(secrets.token_hex(4))
        try:
            os.link(tmp, path)            # if two processes get here together, the first one wins
        except FileExistsError:
            pass
        os.remove(tmp)
    with open(path) as f:
        return f.read()


# ---- copy between the working folder of the machine and the results folder on Drive -------------
SKIP_DIRS = {"locks", "__pycache__"}
DRIVE_MOUNT = "/content/drive"      # where Colab connects Google Drive


def _files(root):
    for d, subs, names in os.walk(root):
        subs[:] = sorted(s for s in subs if s not in SKIP_DIRS)
        for n in sorted(names):
            if ".tmp" not in n and not n.endswith(".zip"):
                yield os.path.relpath(os.path.join(d, n), root)


def _copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = f"{dst}.tmp{os.getpid()}"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def check_drive(path):
    """If Drive is no longer connected, its folder is an ordinary local folder, and a copy would only seem to work."""
    if os.path.abspath(path).startswith(DRIVE_MOUNT + os.sep) and not os.path.ismount(DRIVE_MOUNT):
        raise OSError("Google Drive is not connected. Run the second cell of the notebook again")


def mirror(out, drive):
    """Copy new and changed files to Drive. Never replaces a longer record file by a shorter one."""
    if not drive:
        return 0
    check_drive(drive)
    n = 0
    state_path = os.path.join(out, "locks", "mirror_state.json")
    state = read_json(state_path, {}) or {}
    for rel in _files(out):
        src, dst = os.path.join(out, rel), os.path.join(drive, rel)
        st = os.stat(src)
        mark = [st.st_size, st.st_mtime_ns]
        if state.get(rel) == mark and os.path.exists(dst):
            continue
        if rel.startswith("records" + os.sep) and rel.endswith("cells.jsonl") \
                and complete_lines(dst) > complete_lines(src):
            raise SystemExit(f"ERROR: {rel} on Drive has more records than this session. Another Colab session "
                             "seems to be writing to the same results folder. Close it, then choose Run all again.")
        _copy(src, dst)
        state[rel] = mark
        n += 1
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    write_json(state_path, state)
    return n


def restore(out, drive):
    """Bring earlier results from Drive to a new machine. Keeps local record files that are longer."""
    if not drive or not os.path.isdir(drive):
        return 0
    n = 0
    for rel in _files(drive):
        src, dst = os.path.join(drive, rel), os.path.join(out, rel)
        if os.path.exists(dst) and not (rel.endswith("cells.jsonl") and complete_lines(src) > complete_lines(dst)):
            continue
        _copy(src, dst)
        n += 1
    return n


# ---- plan, progress, completeness ---------------------------------------------------------------
def make_plan(ckpts, seeds, cells):
    return {"jobs": [[c, s] for s in seeds for c in ckpts], "cells": [list(x) for x in cells]}


def full_plan():
    return make_plan(list(CHECKPOINTS), SEEDS, select_cells())


def load_plan(out):
    return read_json(os.path.join(out, "run_plan.json")) or full_plan()


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def completeness(out, plan=None):
    """Every planned record present exactly once, with a finite benefit, and nothing unplanned."""
    plan = plan or load_plan(out)
    want = {tuple(c) for c in plan["cells"]}
    draws = (read_json(bundle_path(DRAWS)) or {}).get("draws", {})
    jobs, found = [], 0
    for ckpt, seed in plan["jobs"]:
        count, bad, wrong, features = {}, [], [], 0
        for r in read_records(records_path(out, ckpt, seed)):
            key = (r["condition"], r["method"])
            count[key] = count.get(key, 0) + 1
            if not finite(r["B"]):
                bad.append("|".join(key))
            if not all(finite(z) for z in r["Z"]):
                features += 1
            expected = draws.get(str(seed), {}).get(r["condition"])
            if (r["checkpoint"], r["stream_seed"]) != (ckpt, seed) or (expected and expected != r["draw_sha"]):
                wrong.append("|".join(key))
        missing = [k for k in plan["cells"] if tuple(k) not in count]
        twice = ["|".join(k) for k, v in count.items() if v > 1]
        extra = ["|".join(k) for k in count if k not in want]
        n = sum(1 for k in count if k in want)
        found += n
        ok = not (missing or twice or extra or bad or wrong)
        jobs.append({"job": job_name(ckpt, seed), "records": n, "expected": len(want),
                     "status": "COMPLETE" if ok else "INCOMPLETE", "missing": len(missing),
                     "first_missing": ["|".join(k) for k in missing[:3]], "present_twice": twice,
                     "not_planned": extra, "benefit_not_finite": bad, "wrong_job_or_draw": wrong,
                     "records_with_a_feature_not_finite": features})
    total = len(want) * len(plan["jobs"])
    done = all(j["status"] == "COMPLETE" for j in jobs)
    return {"status": "COMPLETE" if done else "INCOMPLETE", "records": found, "expected": total, "jobs": jobs}


def print_completeness(rep):
    print(f"{rep['status']}: {rep['records']} of {rep['expected']} records.")
    for j in rep["jobs"]:
        if j["status"] == "COMPLETE":
            continue
        notes = [f"{j['missing']} missing"] if j["missing"] else []
        for key, words in (("present_twice", "present twice"), ("not_planned", "not planned"),
                           ("benefit_not_finite", "without a finite benefit"),
                           ("wrong_job_or_draw", "with a wrong job or stream")):
            if j[key]:
                notes.append(f"{len(j[key])} {words}, e.g. {j[key][0]}")
        first = f" (first: {j['first_missing'][0]})" if j["first_missing"] else ""
        print(f"  {j['job']}: {', '.join(notes)}{first}")


def mean_seconds(records):
    """Mean seconds per cell by (kind of stream, adapter)."""
    acc = {}
    for r in records:
        k = setting_of(r["condition"]) + (r["method"],)
        s, n = acc.get(k, (0.0, 0))
        acc[k] = (s + r["seconds"], n + 1)
    return {k: s / n for k, (s, n) in acc.items()}


def seconds_left(cells, means):
    """Seconds one worker needs for these cells; None if nothing has been measured."""
    if not means:
        return None
    overall = sum(means.values()) / len(means)
    return sum(means.get(setting_of(c) + (m,), overall) for c, m in cells)


def hours(seconds):
    if seconds is None:
        return "not known yet"
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def recent_rate(records, window=1800):
    """Cells per hour over the last half hour of work of a job."""
    if not records:
        return 0.0
    end = max(r["finished_at"] for r in records)
    last = [r for r in records if r["finished_at"] > end - window]
    start = min(r["finished_at"] - r["seconds"] for r in last)
    return 3600.0 * len(last) / max(end - start, 1e-9)


def say(*a):
    print(*a, flush=True)


if __name__ == "__main__":
    sys.exit("This file is a helper of the other scripts.")
