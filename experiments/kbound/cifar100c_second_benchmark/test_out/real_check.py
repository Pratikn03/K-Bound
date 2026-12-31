"""Local check with real images: CIFAR-10-C, the project's old checkpoint, the processor.

  python real_check.py --work EMPTY_FOLDER --cifar FOLDER --earlier CELLS.jsonl

Two conditions (batch 8, iid, mild and aggressive; first type, severity 1, stream seed 1) are computed with the new
code. Their draws are the same in the earlier study, because the first type comes first in both designs. So accuracies
and features must equal the records that the earlier package made on this machine, in every bit.
The 19 training checkpoints are replaced by a trivial model here, to save time.
"""
import argparse
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "colab")
sys.path.insert(0, CODE)
import numpy as np  # noqa: E402

import kb100_common as K  # noqa: E402
import run_core as C  # noqa: E402
import time_test  # noqa: E402
import train_source as T  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--work", required=True)
p.add_argument("--cifar", required=True)
p.add_argument("--earlier", required=True)
a = p.parse_args()
out, m = a.work, K.RESNET
K.fix_settings(out, K.make_settings("cifar10c", blocks=["gaussian_noise_s1"], conditions=[20, 22], seeds=[1], aetta_passes=2))
st, G = K.Settings(out), C.load_generator()
args = argparse.Namespace(out=out, model=m, data_root=a.cifar, file=os.path.join(a.cifar, "resnet18_cifar.pt"))
G.torch.set_num_threads(4)
T.import_model(args, G, st, "cpu")


class Trivial(G.nn.Module):
    def forward(self, x):
        return x.flatten(1)[:, :10]


real = C.load_model
C.load_model = lambda *q, state=None: Trivial() if state is not None else real(*q)
T.source_pass(args, G, st, "cpu")
C.load_model = real
common = ["--data-root", a.cifar, "--out", out, "--device", "cpu", "--threads", "4"]
subprocess.run([sys.executable, "-B", os.path.join(CODE, "run_cells.py"), "cells", "--model", m, "--seed", "1", *common], check=True)
now = {(r["condition"], r["method"]): r for r in K.read_lines(os.path.join(out, K.record_file(m, 1, "gaussian_noise_s1", "cells.jsonl")))}
n = 0
with open(a.earlier) as f:
    for old in map(json.loads, f):
        new = now[old["condition"], old["method"]]
        same = all(new[k] == old[k] for k in ("a0", "a_adapted", "B", "Z", "draw_sha"))
        print(old["condition"], old["method"], "BIT-IDENTICAL" if same else "DIFFERENT")
        n += same
print(f"{n} of 6 earlier cells reproduced in every bit;", len(now), "cells computed")
print("steps without a reliable image:", [r["steps_without_a_reliable_image"] for r in now.values()])
print("POEM:", [r["poem"] for r in now.values() if r["poem"]])
# 16-bit against 32-bit logits, frozen model, five pools of real images
import pub_scores as P  # noqa: E402
images = C.Images(G, st, a.cifar)
x, y = images.get("gaussian_noise", 1)
model, tap, gaps = real(G, st, out, m, "cpu"), None, {}
source = C.load_arrays(os.path.join(out, "models", m + "_source.npz"))
ref = P.source_reference(C.softmax64(source["logits"]), C.load_arrays(os.path.join(out, "models", "source_split.npz"))["y_held_out"])
z, _ = C.predict(G, model, C.to_device(G, x, "cpu"), np.arange(10000), False)
for i in range(0, 10000, 2000):
    gaps[i] = time_test.compare_estimates(P, z[i:i + 2000], C.as_float16(z[i:i + 2000]), ref)
print("largest difference of an estimate, 32-bit against 16-bit logits, five sets of 2,000:", {k: float(f"{v:.2g}") for k, v in gaps.items()})
