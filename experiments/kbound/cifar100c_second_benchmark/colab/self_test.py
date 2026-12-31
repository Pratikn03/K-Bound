"""Self-test: a small complete rehearsal with the real images and the real source model (PLAN.md, D4).

Two conditions of two blocks are computed as a whole; then again, killed in the middle and resumed; a copy to Drive is
cut in the middle; another "machine" may not start too early and then goes on from Drive; everything is packed.
Accuracies, predicted classes, features, estimates and draws must be equal in every bit.
"""
import argparse
import contextlib
import io
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

import drive_store as D  # noqa: E402
import kb100_common as K  # noqa: E402
import package_results as Z  # noqa: E402
from kb100_common import say  # noqa: E402

CONDITIONS = [0, 20]                  # batch 200 and batch 8, both iid and mild
TIMES = {"seconds", "seconds_extra", "finished_at", "session"}


class Failed(Exception):
    pass


def same_records(x, y):
    """Equal in every field but the times. As text, so that a "not a number" equals itself."""
    strip = lambda rows: K.json.dumps([{k: v for k, v in r.items() if k not in TIMES} for r in rows], sort_keys=True)  # noqa: E731
    return strip(x) == strip(y)


def same_arrays(x, y):
    with np.load(x, allow_pickle=False) as a, np.load(y, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            return False
        return all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes()
                   for k in a.files)


def differences(a, b, model, seed, blocks, save_logits):
    """Names of the files of two result folders that are not equal."""
    out = []
    for block in blocks:
        for name in K.RECORD_FILES:
            rel = K.record_file(model, seed, block, name)
            if not same_records(K.read_lines(os.path.join(a, rel)), K.read_lines(os.path.join(b, rel))):
                out.append(rel)
        for kind in ["outputs", "weights"] + (["outputs_large"] if save_logits else []):
            rel = K.array_file(kind, model, seed, block)
            if not same_arrays(os.path.join(a, rel), os.path.join(b, rel)):
                out.append(rel)
    return out


def prepare(folder, real, settings):
    """A results folder of its own that uses the real source models and their outputs."""
    os.makedirs(folder)
    K.write_json(K.settings_path(folder), settings)
    for name in ("models", "frozen", "frozen_large", "reference"):
        os.symlink(os.path.join(real, name), os.path.join(folder, name))
    K.new_session(folder)


def lend_guard(real, folder, model):
    """The gradient check of this machine was made already: use its report under the label of the test folder."""
    old = K.read_json(os.path.join(real, "reports", f"gradient_guard_{model}_{K.session_label(real)}.json"))
    if old:
        label = K.session_label(folder)
        K.write_json(os.path.join(folder, "reports", f"gradient_guard_{model}_{label}.json"), {**old, "session": label})


def share_models(real, root, model, test):
    """A shared folder models/ for the test, made of links to the real files."""
    ready = K.read_json(os.path.join(real, K.READY))
    files = {r: v for r, v in D.needed_files(ready, [model]).items() if os.path.exists(os.path.join(real, r))}
    for rel in files:
        link = os.path.join(root, K.shared_place(rel))
        os.makedirs(os.path.dirname(link), exist_ok=True)
        os.symlink(os.path.realpath(os.path.join(real, rel)), link)
    K.write_json(os.path.join(root, K.READY), {**ready, "files": files, "test": test})


def selftest(a):
    st, base = K.Settings(a.out), os.path.join(a.out, "self_test")
    blocks, seed, label = st.block_list()[:2], 1, K.session_label(a.out)
    failed = [m for m in K.MODELS if (K.read_json(os.path.join(a.out, "reports", f"gradient_guard_{m}_{label}.json"))
                                      or {}).get("passed") is False]
    model = next((m for m in [a.model, *K.MODELS] if m not in failed), a.model)
    test = {**st.raw["test"], "blocks": blocks, "seeds": [seed], "conditions": CONDITIONS}
    settings = {**st.raw, "test": test}
    shutil.rmtree(base, ignore_errors=True)
    whole, broken, other, root = (os.path.join(base, x) for x in ("whole", "interrupted", "other_machine", "drive"))
    drive = K.results_folder(root, "A")
    for folder in (whole, broken, other):
        prepare(folder, a.out, settings)
    os.makedirs(drive)
    D.mark_drive(root)
    share_models(a.out, root, model, test)
    list_file = K.block_list_file(model, seed)
    cmd = lambda out: [sys.executable, "-u", "-B", K.bundle_path("run_cells.py"), "cells", "--model", model,  # noqa: E731
                       "--seed", str(seed), "--data-root", a.data_root, "--out", out, "--device", a.device,
                       "--threads", str(a.threads), "--helpers", "2"]

    def go(out):
        lend_guard(a.out, out, model)
        r = subprocess.run(cmd(out), capture_output=True, text=True)
        if r.returncode:
            raise Failed(f"a job stopped with an error:\n{(r.stdout + r.stderr)[-3000:]}")

    say("1. Two conditions of two blocks, without a break ...")
    go(whole)
    say("2. The same, killed in the second block ...")
    lend_guard(a.out, broken, model)
    with open(os.path.join(base, "interrupted.log"), "w") as log:
        p = subprocess.Popen(cmd(broken), stdout=log, stderr=subprocess.STDOUT)
        while p.poll() is None and not K.finished(broken, list_file):
            time.sleep(0.02)
        p.kill()
        p.wait()
    n = len(K.finished(broken, list_file))
    if n != 1:
        raise Failed(f"the interruption did not hit the second block ({n} blocks were finished).")
    with open(os.path.join(broken, list_file), "a") as f:
        f.write('{"block": "cut o')                         # a line cut off by the interruption
    say("3. A copy to Drive that is cut in the middle, and another machine that goes on ...")
    label = D.open_session(broken, drive)
    try:
        D.sync(broken, drive, label, max_copies=len(D._single_files(broken)) + 2)
        raise Failed("the copy was not cut.")
    except InterruptedError:
        pass
    if K.finished(drive, list_file):
        raise Failed("a block that was copied only in part counts as finished on Drive.")
    try:
        D.open_session(other, drive)
        raise Failed("a second session could start while the first one was alive.")
    except D.SessionLost:
        pass
    lock = os.path.join(drive, D.LOCK_FILE)
    K.write_json(lock, {**K.read_json(lock), "last_sign": time.time() - D.LOCK_AGE - 1})
    second = D.open_session(other, drive)
    D.restore(other, drive)
    if K.finished(other, list_file):
        raise Failed("the other machine takes an unfinished block as finished.")
    try:
        D.sync(broken, drive, label)
        raise Failed("the first session could still write after the second one had taken over.")
    except D.SessionLost:
        pass
    D.close_session(drive, second)
    say("4. The interrupted job goes on ...")
    before = K.finished(broken, list_file)[blocks[0]]
    go(broken)
    if K.finished(broken, list_file).get(blocks[0]) != before:
        raise Failed("a finished block was computed again.")
    bad = differences(whole, broken, model, seed, blocks, st.save_logits)
    if bad:
        raise Failed("results that should be equal are not: " + ", ".join(bad))
    say("5. Copy, bring back, pack ...")
    label = D.open_session(broken, drive)
    D.sync(broken, drive, label)
    again = D.sync(broken, drive, label)
    D.close_session(drive, label)
    D.open_session(other, drive)
    D.restore(other, drive)
    if again or set(K.finished(other, list_file)) != set(blocks):
        raise Failed("the copied results are not complete, or files were copied twice.")
    with contextlib.redirect_stdout(io.StringIO()):          # its list of the test would be taken for the one of the run
        manifest, _ = Z.finish(root, os.path.join(base, "finish"))
    job = next(j for j in manifest["jobs"] if j["model"] == model and j["stream_seed"] == seed and j["part"] in K.GRID_PARTS)
    if job["status"] != "COMPLETE" or not manifest["prediction_zips"][Z.predictions_zip(model)]:
        raise Failed("the copied results are not complete, or the predictions could not be packed.")
    return {"equal_in_every_bit": True, "interrupted_after_blocks": n, "model": model}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", choices=list(K.MODELS), default=K.RESNET)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    path = os.path.join(a.out, "reports", "self_test.json")
    head = {"session": K.session_label(a.out), "code": {n: K.sha256(K.bundle_path(n)) for n in sorted(
        os.listdir(K.BUNDLE)) if n.endswith(".py") and not n.startswith("test_")}}
    old = K.read_json(path) or {}
    if old.get("passed") and {k: old.get(k) for k in head} == head:
        say("SELF-TEST PASSED earlier in this session; not repeated.")
        return
    try:
        result = selftest(a)
    except (Failed, SystemExit) as e:
        K.write_json(path, {**head, "passed": False, "problem": str(e)})
        raise SystemExit(f"SELF-TEST FAILED: {e}\nDo not start the long run. Bring this output back.")
    K.write_json(path, {**head, "passed": True, **result})
    shutil.rmtree(os.path.join(a.out, "self_test"), ignore_errors=True)
    say("SELF-TEST PASSED: both ways gave the same results in every bit.")


if __name__ == "__main__":
    main()
