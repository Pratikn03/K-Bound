"""Copy between the working folder of a machine and Google Drive (PLAN.md, F4 and the amendment of 28 December 2026).

On Drive:   data/       the two image archives               written once by session A
            models/     source models, their outputs on all images, reference files; READY.json comes last
                                                              written once by session A, only read afterwards
            results_A/ ... results_D/                         one for each session; no session writes into another one
- A finished unit (a block, or a unit of an extra part) is copied file by file; its line in the list of finished
  units is copied last. Nothing of an unfinished unit is copied.
- A session counts a unit as finished only if its line exists and all its files are there with the stated size.
- session_lock.json in a results folder makes sure that only one Colab session writes into that folder.

"place" is the results folder of a session on Drive, "root" is the whole Drive folder.
"""
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import kb100_common as K

LOCK_FILE = "session_lock.json"
LOCK_AGE = 15 * 60                  # a sign of life older than this belongs to a session that has ended
SIGN_EVERY = 100
SKIP_FOLDERS = {"locks", "__pycache__", "self_test", "timing_test"}
SINGLE_FILES = ("reports/", "logs/", "run_settings.json")
COPIES = 8                          # files copied from Drive at the same time

ANOTHER_SESSION = ("ERROR: Another Colab session with the same letter seems to be running. Close it and wait 15 minutes, "
                   "then choose Run all again.")
MARKER = "connected.txt"            # written by the first step of every session into the Drive folder of the run
NOT_CONNECTED = "Google Drive is not connected"


class SessionLost(SystemExit):
    pass


class DriveFull(SystemExit):
    pass


def demand_drive(root):
    """Before anything is written: is this really the Drive folder? If the connection is lost, /content/drive can be an
    ordinary folder of the machine, and copies into it would be lost with the machine."""
    if root and not any(os.path.exists(os.path.join(root, x)) for x in (MARKER, "cifar100c_code.zip")):
        raise OSError(NOT_CONNECTED + ". Run the second cell of the notebook (it connects Google Drive) again.")


def mark_drive(root):
    if not os.path.exists(os.path.join(root, MARKER)):
        with open(os.path.join(root, MARKER), "w") as f:
            f.write("This file shows the programs that Google Drive is connected. Leave it here.\n")


# ---- the lock on Drive --------------------------------------------------------------------------
def sign(place, session, started_at=None):
    old = K.read_json(os.path.join(place, LOCK_FILE)) or {}
    started = started_at or (old.get("started_at") if old.get("session") == session else None) or time.time()
    K.write_json(os.path.join(place, LOCK_FILE), {"session": session, "started_at": round(started, 1),
                                                  "last_sign": round(time.time(), 1)})


def wait_for_old_session(place, lock):
    """After a disconnect the lock of the lost machine is still fresh. Wait until it is 15 minutes old. If it gets a
    newer sign of life meanwhile, that session is alive, and this one stops."""
    first, last_line = lock, 0.0
    while lock:
        if lock.get("session") != first.get("session") or lock.get("last_sign", 0) > first.get("last_sign", 0):
            raise SessionLost(ANOTHER_SESSION)
        left = LOCK_AGE - (time.time() - lock.get("last_sign", 0))
        if left <= 0:
            return
        if time.time() - last_line > 60 * K.PAUSE:
            last_line = time.time()
            K.say(f"The last session with this letter ended a short time ago. Going on by itself in {left / 60:.0f} minutes.")
        K.pause(30)
        lock = K.read_json(os.path.join(place, LOCK_FILE)) or ({} if not os.path.exists(os.path.join(place, LOCK_FILE)) else lock)


def open_session(out, place, wait=False):
    """Start of a notebook session: a new label, unless the long run of this machine is still going on.

    wait=True: wait for the lock of a session that was lost, instead of stopping at once."""
    old = K.read_json(os.path.join(out, "locks", "session.json"))
    if old and K.is_running(out, "launcher"):
        return old["session"]
    if place:
        lock = K.read_json(os.path.join(place, LOCK_FILE)) or {}
        mine = old and lock.get("session") == old["session"]
        if lock and not mine and time.time() - lock.get("last_sign", 0) < LOCK_AGE:
            if not wait:
                raise SessionLost(ANOTHER_SESSION)
            wait_for_old_session(place, lock)
    label = K.new_session(out)
    if place:
        sign(place, label, time.time())
    return label


def still_mine(place, session):
    """Read the label again before every copy. A missing file is written again; another label stops the program."""
    lock = K.read_json(os.path.join(place, LOCK_FILE))
    if lock is None and os.path.exists(os.path.join(place, LOCK_FILE)):
        time.sleep(2)                                    # being written at this moment
        lock = K.read_json(os.path.join(place, LOCK_FILE))
    if lock and lock.get("session") != session:
        raise SessionLost(ANOTHER_SESSION)
    if not lock or time.time() - lock.get("last_sign", 0) > SIGN_EVERY:
        sign(place, session)


def close_session(place, session):
    """The run has ended: another session may start at once."""
    path = os.path.join(place, LOCK_FILE)
    if (K.read_json(path) or {}).get("session") == session:
        os.remove(path)


def life_of_session_a(root):
    """What the waiting sessions can say about session A."""
    sign = (K.read_json(os.path.join(K.results_folder(root, "A"), LOCK_FILE)) or {}).get("last_sign")
    if not sign:
        return " Start the notebook of session A if it is not running."
    age = (time.time() - sign) / 60
    return "" if age < 15 else f" Session A gave its last sign of life {age:.0f} minutes ago: is its notebook still running?"


# ---- single files -------------------------------------------------------------------------------
def copy(src, dst):
    tmp = K.tmp_name(dst)
    shutil.copyfile(src, tmp)
    if os.path.getsize(tmp) != os.path.getsize(src):
        os.remove(tmp)
        raise OSError(f"the copy of {os.path.basename(src)} is not complete")
    os.replace(tmp, dst)


def copy_patiently(src, dst, tries=5):
    """copy() from Drive, tried again after a hiccup."""
    for attempt in range(1, tries + 1):
        try:
            return copy(src, dst)
        except OSError:
            if attempt == tries:
                raise
            K.pause(20)


def _files(root, skip=SKIP_FOLDERS):
    for d, subs, names in os.walk(root):
        subs[:] = sorted(s for s in subs if s not in skip)
        for n in sorted(names):
            if ".tmp" not in n and not n.endswith((".zip", ".part")):
                yield os.path.relpath(os.path.join(d, n), root).replace(os.sep, "/")


def _single_files(root):
    """Files that stand for themselves. Anything else in the folder (images, code, notebook) is left alone."""
    return [r for r in _files(root) if r.startswith(SINGLE_FILES)
            or (r.startswith("records/") and r.endswith("/manifest.json"))]


def has_size(folder, rel, size):
    try:
        return os.path.getsize(os.path.join(folder, rel)) == size
    except OSError:
        return False


def result_folders(root):
    """letter -> results folder on Drive, for the sessions that have one."""
    folders = {x: K.results_folder(root, x) for x in K.LETTERS} if root else {}
    return {x: f for x, f in folders.items() if os.path.isdir(f)}


def fetch(out, root, rel, known=None):
    """The local path of a stored file; it is brought from Drive first if it is not on this machine.

    known: {"size", "sha256"} of the file. The SHA-256 is checked before a file is used."""
    path = os.path.join(out, rel)
    if not os.path.exists(path):
        places = ([os.path.join(root, K.shared_place(rel))] if K.is_shared(rel) else
                  [os.path.join(f, rel) for f in result_folders(root).values()]) if root else []
        places = [p for p in places if os.path.exists(p) and (not known or os.path.getsize(p) == known["size"])]
        if not places:
            raise SystemExit(f"ERROR: {rel} is missing, on this machine and on Drive.")
        for p in places:                                      # the same name in two results folders: the hash decides
            copy_patiently(p, path)
            if not known or K.sha256(path) == known["sha256"]:
                break
    if known and K.sha256(path) != known["sha256"]:
        raise SystemExit(f"ERROR: {rel} is damaged (its SHA-256 is not the stored one). Stop and report this.")
    return path


def fetch_from(out, root, folder, rel, files):
    """A file named in the line of a finished unit, from the results folder that holds this unit."""
    path, known = os.path.join(folder, rel), files[rel]
    if not has_size(folder, rel, known["size"]):
        return fetch(out, root, rel, known)
    if folder != out:                                         # another session's file: a local copy outside our results
        path = os.path.join(out, "locks", "from_other_sessions", rel)
        if not os.path.exists(path):
            copy_patiently(os.path.join(folder, rel), path)
    if K.sha256(path) != known["sha256"]:
        raise SystemExit(f"ERROR: {rel} is damaged (its SHA-256 is not the stored one). Stop and report this.")
    return path


def job_source(out, root, job, st):
    """The folder in which the most units of a job are finished, and its lines: (folder or None, {unit: line}).

    This machine comes first. Units of two folders are never mixed."""
    best = (None, {})
    for folder in [out, *result_folders(root).values()]:
        if folder is None:
            continue
        done = K.finished(folder, K.job_list_file(job))
        lines = {u: done[u] for u in K.job_units(job, st) if u in done}
        if len(lines) > len(best[1]):
            best = (folder, lines)
    return best


# ---- the shared folder models/ --------------------------------------------------------------------
def shared_files(out):
    return [r for r in _files(out) if K.is_shared(r) and r != K.READY]


def look_again(folder):
    """Ask Drive for the list of a folder. Files of another machine can show up late in a connected Drive; this may help."""
    try:
        os.listdir(folder)
    except OSError:
        pass


def read_ready(root):
    if root:
        look_again(os.path.join(root, "models"))
    return K.read_json(os.path.join(root, K.READY)) if root else None


def publish(out, root, place, session):
    """Session A only: copy new shared files to Drive. Once READY.json is there, nothing is written any more."""
    if not root:
        return 0
    demand_drive(root)
    if read_ready(root):
        raise SystemExit("ERROR: the shared folder models/ is finished; it is never written again.")
    state_path, n = os.path.join(out, "locks", "shared_state.json"), 0
    state = K.read_json(state_path, {}) or {}
    for rel in shared_files(out):
        st, dst = os.stat(os.path.join(out, rel)), os.path.join(root, K.shared_place(rel))
        mark = [st.st_size, st.st_mtime_ns]
        if state.get(rel) == mark and os.path.exists(dst):
            continue
        still_mine(place, session)
        copy(os.path.join(out, rel), dst)
        state[rel] = mark
        K.write_json(state_path, state)
        n += 1
    return n


def write_ready(out, root, place, session, raw_settings, failed=()):
    """Read every shared file back from Drive, compare it, and write READY.json last.

    failed: source models that did not pass; nothing of them is shared, and their jobs are left out everywhere."""
    demand_drive(root)
    files = {}
    for rel in [r for r in shared_files(out) if not any(m in r for m in failed)]:
        files[rel] = {"size": os.path.getsize(os.path.join(out, rel)), "sha256": K.sha256(os.path.join(out, rel))}
        if root and K.sha256(os.path.join(root, K.shared_place(rel))) != files[rel]["sha256"]:
            raise SystemExit(f"ERROR: {rel} on Google Drive is not the file of this machine. Choose Run all again.")
    ready = {"benchmark": raw_settings["benchmark"], "test": raw_settings["test"], "files": files,
             "failed_models": list(failed), "code": K.code_hashes(), "session": session, "finished_at": round(time.time(), 1)}
    K.write_json(os.path.join(out, K.READY), ready)
    if root:
        still_mine(place, session)
        copy(os.path.join(out, K.READY), os.path.join(root, K.READY))
    return ready


def restore_unfinished_shared(out, root):
    """Session A, before READY.json exists: go on with what an interrupted session A has stored already."""
    n, folder = 0, os.path.join(root, "models")
    state_path = os.path.join(out, "locks", "shared_state.json")
    state = K.read_json(state_path, {}) or {}
    for rel in _files(folder):
        local = "models/" + rel if not K.is_shared(rel) else rel          # models/frozen/... is frozen/... here
        dst = os.path.join(out, local)
        if not os.path.exists(dst):
            copy(os.path.join(folder, rel), dst)
            st = os.stat(dst)
            state[local] = [st.st_size, st.st_mtime_ns]
            n += 1
    K.write_json(state_path, state)
    return n


def needed_files(ready, models):
    """The shared files that a session with these source models uses. The training checkpoints are not needed."""
    others = [m for m in K.MODELS if m not in models]
    return {r: v for r, v in ready["files"].items()
            if not r.endswith("_checkpoints.pt") and not any(m in r for m in others)}


def fetch_shared(out, root, models):
    """Bring the needed shared files to this machine and check every SHA-256.

    Returns None if READY.json is not there yet, else the list of files that are still missing or not whole."""
    ready = read_ready(root) or K.read_json(os.path.join(out, K.READY))
    if not ready:
        return None
    need = needed_files(ready, models)

    def one(rel):
        path, known = os.path.join(out, rel), need[rel]
        if has_size(out, rel, known["size"]) and K.sha256(path) == known["sha256"]:
            return True
        src = os.path.join(root, K.shared_place(rel)) if root else ""
        try:
            if not os.path.exists(src) or os.path.getsize(src) != known["size"]:
                return False
            copy(src, path)
        except OSError:                                       # a hiccup of Drive: the caller tries again
            return False
        if K.sha256(path) != known["sha256"]:
            os.remove(path)
            return False
        return True

    with ThreadPoolExecutor(COPIES) as pool:
        missing = [r for r, ok in zip(need, pool.map(one, need)) if not ok]
    if not missing:
        K.write_json(os.path.join(out, K.READY), ready)
    return missing


# ---- to Drive -----------------------------------------------------------------------------------
def sync(out, place, session, max_copies=None):
    """Copy everything new to Drive. Returns the number of files copied.

    max_copies (self-test only): stop with an error after so many files, as if the session had ended there."""
    if not place:
        return 0
    done = [0]

    def put(src, rel):
        still_mine(place, session)
        if max_copies is not None and done[0] >= max_copies:
            raise InterruptedError("cut off for the test")
        copy(src, os.path.join(place, rel))
        done[0] += 1

    # 1. files that stand for themselves: settings, reports, logs, manifests
    state_path = os.path.join(out, "locks", "drive_state.json")
    state = K.read_json(state_path, {}) or {}
    try:
        for rel in _single_files(out):
            st = os.stat(os.path.join(out, rel))
            mark = [st.st_size, st.st_mtime_ns]
            if state.get(rel) == mark and os.path.exists(os.path.join(place, rel)):
                continue
            put(os.path.join(out, rel), rel)
            state[rel] = mark
        # 2. finished units: files first, the line last
        for list_file in K.list_files():
            local = K.finished(out, list_file)
            if not local:
                continue
            there = os.path.join(place, list_file)
            on_drive = K.finished(place, list_file)
            for key, line in local.items():
                if on_drive.get(key) == line:
                    continue
                for rel in line["files"]:
                    put(fetch_local(out, rel), rel)
                on_drive[key] = line
                tmp = os.path.join(out, "locks", "list.jsonl")
                K.write_lines(tmp, K.read_lines(there) + [line])
                put(tmp, list_file)
    finally:
        K.write_json(state_path, state)
    return done[0]


def fetch_local(out, rel):
    path = os.path.join(out, rel)
    if not os.path.exists(path):
        raise SystemExit(f"ERROR: {rel} belongs to a finished unit but is missing on this machine.")
    return path


# ---- from Drive ---------------------------------------------------------------------------------
def restore(out, place):
    """Bring the results of earlier sessions to this machine. Returns (files copied, unfinished units)."""
    if not place or not os.path.isdir(place):
        return 0, []
    n, broken, wanted = 0, [], []
    state_path = os.path.join(out, "locks", "drive_state.json")
    state = K.read_json(state_path, {}) or {}
    for list_file in K.list_files():
        local, there = K.finished(out, list_file), K.finished(place, list_file)
        keep = dict(local)
        for key, line in there.items():
            if key in local and all(has_size(out, r, v["size"]) or has_size(place, r, v["size"])
                                    for r, v in local[key]["files"].items()):
                continue
            if all(has_size(place, r, v["size"]) for r, v in line["files"].items()):
                keep[key] = line
            else:
                keep.pop(key, None)
                broken.append(f"{list_file}: {key}")
        if keep != local or (there and not os.path.exists(os.path.join(out, list_file))):
            K.write_lines(os.path.join(out, list_file), list(keep.values()))
        for line in keep.values():                         # the small record files; arrays stay on Drive
            for rel, v in line["files"].items():
                if rel.endswith(".jsonl") and not has_size(out, rel, v["size"]):
                    wanted.append(rel)
    single = [rel for rel in _single_files(place) if not os.path.exists(os.path.join(out, rel))]
    wanted = list(dict.fromkeys(wanted + single))
    if len(wanted) > 20:
        K.say(f"Bringing back {len(wanted)} small files from Drive ...")
    with ThreadPoolExecutor(COPIES) as pool:
        for _ in pool.map(lambda rel: copy_patiently(os.path.join(place, rel), os.path.join(out, rel)), wanted):
            n += 1
            if n % 100 == 0:
                K.say(f"  {n} of {len(wanted)}")
    for rel in single:
        st = os.stat(os.path.join(out, rel))
        state[rel] = [st.st_size, st.st_mtime_ns]
    K.write_json(state_path, state)
    return n, broken


def space_left(drive, need_bytes):
    """Free space before a job. The message is the one fixed in PLAN.md, A4."""
    free = K.free_bytes(drive)
    if free < need_bytes:
        raise DriveFull(f"Only {free / 1e9:.1f} GB are left on Google Drive. "
                        "Empty the trash of Google Drive, then choose Run all again.")
    return free


if __name__ == "__main__":
    raise SystemExit("This file is a helper of the other scripts.")
