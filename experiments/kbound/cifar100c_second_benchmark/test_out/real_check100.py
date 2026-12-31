"""Local check with the real images of CIFAR-100 and CIFAR-100-C, both real networks, on the processor.

  python real_check100.py --work EMPTY_FOLDER --data FOLDER_WITH_BOTH_DATA_SETS

Both source models are trained for a few minutes on 500 images only, so no accuracy means anything, and none is shown.
The 19 training checkpoints are replaced by a trivial model in the source pass, to save time. Then the same programs as
on Colab compute one condition of one block (batch 8, iid, mild; fog, severity 5) with 100 classes, POEM, AETTA from the
stored weights, a short long stream, and pack everything.
"""
import argparse
import os
import subprocess
import sys

sys.dont_write_bytecode = True
CODE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "colab")
sys.path.insert(0, CODE)
import numpy as np  # noqa: E402

import drive_store as D  # noqa: E402
import kb100_common as K  # noqa: E402
import package_results as Z  # noqa: E402
import run_core as C  # noqa: E402
import train_source as T  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--work", required=True)
p.add_argument("--data", required=True)
a = p.parse_args()
out, root = os.path.join(a.work, "machine"), os.path.join(a.work, "drive")
place = K.results_folder(root, "A")
os.makedirs(place)
D.mark_drive(root)
K.fix_settings(out, K.make_settings("cifar100c", blocks=["fog_s5"], conditions=[20], seeds=[0], aetta_passes=2, long_images=64,
                                    long_streams=["fog_s5"], training={"epochs": 20, "checkpoint_every": 1, "training_images": 500}))
label = D.open_session(out, place)


def go(script, *args):
    r = subprocess.run([sys.executable, "-B", os.path.join(CODE, script), *args, "--data-root", a.data, "--out", out]
                       + (["--device", "cpu", "--threads", "4"] if script != "check_data.py" else []), capture_output=True, text=True)
    text = "\n".join(x for x in r.stdout.splitlines() if "accuracy" not in x)
    print(text, r.stderr[-1500:] if r.returncode else "", flush=True)
    if r.returncode:
        sys.exit(f"{script} {args} failed")


go("check_data.py", "get")
go("check_data.py", "check")
for m in K.MODELS:
    go("train_source.py", "train", "--model", m)
st, G = K.Settings(out), C.load_generator()
G.torch.set_num_threads(4)


class Trivial(G.nn.Module):
    def forward(self, x):
        return x.flatten(1)[:, :100]


real = C.load_model
C.load_model = lambda *q, state=None: Trivial() if state is not None else real(*q)
for m in K.MODELS:
    T.source_pass(argparse.Namespace(out=out, model=m, data_root=a.data), G, st, "cpu")
C.load_model = real
go("train_source.py", "draws")
D.publish(out, root, place, label)
D.write_ready(out, root, place, label, st.raw)
for m, grid in ((K.RESNET, "R1"), (K.VGG, "R2")):
    go("run_cells.py", "cells", "--model", m, "--seed", "0")
    for part in (grid + "p", grid + "a"):
        go("run_extras.py", "--part", part, "--model", m, "--seed", "0")
go("run_extras.py", "--part", "R5", "--model", K.RESNET, "--seed", "0")
D.sync(out, place, label)
manifest, path = Z.finish(root, os.path.join(a.work, "finish"))
for m in K.MODELS:
    z = C.load_arrays(os.path.join(out, K.array_file("outputs", m, 0, "fog_s5")))
    y = C.load_arrays(os.path.join(out, "reference", "test_labels.npz"))["y"]
    print(m, "classes predicted up to number", int(z["fa_pred"].max()), "; pool holds 20 images of each class:",
          bool((np.bincount(z["y"][0], minlength=100) == 20).all()), "; labels of the pool are right:", bool((y[z["pool"]] == z["y"]).all()))
print("REAL CHECK DONE")
