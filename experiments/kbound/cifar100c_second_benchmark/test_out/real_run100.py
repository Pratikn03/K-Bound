"""Real CIFAR-100 and CIFAR-100-C, 100 classes, both real networks, the processor: every batch size, both strengths, all extra computations.

  python real_run100.py --code STAGED_CODE --shared MACHINE_FOLDER_OF_real_check100.py --work EMPTY_FOLDER --data FOLDER_WITH_BOTH_DATA_SETS

1. Training: VGG-16 on 500 images, killed in the middle, started again, and started once more when it is finished.
2. Grid job of VGG-16 (fog, severity 5; batch 200 iid mild, batch 16 imbalanced aggressive, batch 8 single class mild), killed in the
   middle and started again. Then POEM one pass, AETTA from the stored weights, clean streams; POEM at the other learning rates (ResNet-18).
3. FINISH packs it. The source models were trained on 500 images only, so no accuracy means anything, and none is shown.
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
p = argparse.ArgumentParser()
for x in ("code", "shared", "work", "data"):
    p.add_argument("--" + x, required=True)
a = p.parse_args()
sys.path.insert(0, a.code)
import drive_store as D  # noqa: E402
import kb100_common as K  # noqa: E402
import package_results as Z  # noqa: E402

TRAINING = {"epochs": 20, "checkpoint_every": 1, "training_images": 500}
SETTINGS = K.make_settings("cifar100c", blocks=["fog_s5"], conditions=[0, 14, 28], seeds=[0], aetta_passes=2, long_images=64,
                           long_streams=["fog_s5"], training=TRAINING)


def go(out, script, *args, kill_after=None):
    c = [sys.executable, "-u", "-B", os.path.join(a.code, script), *args, "--data-root", a.data, "--out", out, "--device", "cpu", "--threads", "4"]
    t, log = time.time(), os.path.join(a.work, "last_output.txt")
    with open(log, "w") as f:
        q = subprocess.Popen(c, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = q.wait(kill_after)
        except subprocess.TimeoutExpired:
            os.killpg(q.pid, signal.SIGKILL)
            code = q.wait()
    text = "\n".join("    " + x for x in open(log).read().splitlines() if "accuracy" not in x and "Warning" not in x)
    print(f"{script} {' '.join(args)}: {time.time() - t:.0f} s, exit code {code}\n{text}", flush=True)
    if code and not kill_after:
        sys.exit("failed")


def sha(out):
    return K.sha256(os.path.join(out, "models", K.VGG + ".pt"))[:16]


t = os.path.join(a.work, "training")
K.fix_settings(t, SETTINGS)
go(t, "train_source.py", "train", "--model", K.VGG, kill_after=45)
print("model file after the kill:", os.path.exists(os.path.join(t, "models", K.VGG + ".pt")), flush=True)
go(t, "train_source.py", "train", "--model", K.VGG)
one, log = sha(t), K.read_json(os.path.join(t, "models", K.VGG + "_training.json"))
go(t, "train_source.py", "train", "--model", K.VGG)
print("attempt", log["attempt"], "; epochs in the log", len(log["epochs"]), "; all losses finite", all(K.finite(e["loss"]) for e in log["epochs"]),
      "; SHA-256 in the log is that of the file", log["sha256"][:16] == one, "; same file after the third start", sha(t) == one,
      "; same weights as the uninterrupted training of real_check100.py", sha(a.shared) == one, flush=True)

out, root = os.path.join(a.work, "machine"), os.path.join(a.work, "drive")
for x in ("models", "frozen", "frozen_large", "reference"):
    shutil.copytree(os.path.join(a.shared, x), os.path.join(out, x), ignore=shutil.ignore_patterns("READY.json"))
place = K.results_folder(root, "D")
os.makedirs(place)
D.mark_drive(root)
K.fix_settings(out, SETTINGS)
label = D.open_session(out, place)
D.publish(out, root, place, label)
D.write_ready(out, root, place, label, SETTINGS)
job = ("--model", K.VGG, "--seed", "0")
go(out, "run_cells.py", "cells", *job, kill_after=150)
print("finished blocks after the kill:", len(K.finished(out, K.block_list_file(K.VGG, 0))), "; record files:",
      [f for _, _, n in os.walk(os.path.join(out, "records", K.VGG, "seed0", "blocks")) for f in n], flush=True)
go(out, "run_cells.py", "cells", *job)
go(out, "run_cells.py", "cells", *job)
for part in ("R2p", "R2a", "R3"):
    go(out, "run_extras.py", "--part", part, *job)
go(out, "run_extras.py", "--part", "R5p", "--model", K.RESNET, "--seed", "0")
print("files under a temporary name:", [f for _, _, n in os.walk(out) for f in n if ".tmp" in f], flush=True)
D.sync(out, place, label)
Z.finish(root, os.path.join(a.work, "finish"))
print("REAL RUN DONE")
