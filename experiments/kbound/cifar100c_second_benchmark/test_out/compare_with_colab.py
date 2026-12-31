"""Do the cells of this code equal those of the earlier Colab run? CIFAR-10-C, the old ResNet-18 checkpoint, the processor.

  python compare_with_colab.py --code STAGED_CODE --shared FOLDER_OF_real_check.py --work EMPTY_FOLDER --cifar FOLDER --earlier RESULTS_ZIP

The cells of the folder of real_check.py (batch 8) are compared as they are. Then cells with batch 200, 16 and 8 are computed by the
same functions as in the run (Bench.cell), without the extra passes, which need no comparison. Another device and another PyTorch made
the earlier records, so small differences are expected. Only differences are shown, no accuracy.
"""
import argparse
import json
import os
import shutil
import sys
import zipfile

sys.dont_write_bytecode = True
p = argparse.ArgumentParser()
for x in ("code", "shared", "work", "cifar", "earlier"):
    p.add_argument("--" + x, required=True)
a = p.parse_args()
sys.path.insert(0, a.code)
import kb100_common as K  # noqa: E402
import run_core as C  # noqa: E402
from run_cells import Bench  # noqa: E402

out, m, block, worst = a.work, K.RESNET, "gaussian_noise_s1", {}
with zipfile.ZipFile(a.earlier) as z:
    old = {(r["condition"], r["method"]): r for r in map(json.loads, z.read("records/original/seed1/cells.jsonl").splitlines())}


def show(r, seconds):
    q = old[r["condition"], r["method"]]
    gap = [abs(x - y) for x, y in zip(r["Z"], q["Z"])]
    for n, g in zip(K.Z_NAMES, gap):
        worst[n] = max(worst.get(n, 0.0), g)
    print(f"{r['condition']} {r['method']}: same draw {r['draw_sha'] == q['draw_sha']}; correct images of 2,000 differ by "
          f"{round(2000 * (r['a0'] - q['a0']))} (frozen), {round(2000 * (r['a_adapted'] - q['a_adapted']))} (adapted); benefit differs by "
          f"{r['B'] - q['B']:+.4f}; largest difference of a feature {max(gap):.2g}; {seconds:.0f} s", flush=True)


for r in K.read_lines(os.path.join(a.shared, K.record_file(m, 1, block, "cells.jsonl"))):
    if r["method"] in K.ADAPTERS:
        show(r, r["seconds"])
for x in ("models", "frozen", "frozen_large", "reference"):
    shutil.copytree(os.path.join(a.shared, x), os.path.join(out, x))
K.fix_settings(out, K.make_settings("cifar10c", blocks=[block], conditions=[0, 14, 28], seeds=[1], aetta_passes=2))
b = Bench(argparse.Namespace(out=out, drive=None, data_root=a.cifar, device="cpu", threads=4), m)
draws = C.grid_draws(b.G, 1, b.y_test, b.images.labels(), b.st.classes)
C.check_draws(out, 1, draws)
b.load_block(block)
for cond, methods in zip(b.st.conditions_of(block), (["eata"], ["tent", "sar"], K.ADAPTERS)):
    stream, ex, ey = draws[cond].real(b.block_images, b.dev)
    a0, k0, _, _ = b.tap.accuracy(b.model, ex, ey, False)
    for method in methods:
        row = b.cell(method, stream, ex, ey, a0, k0, cond.split("|")[4])[1]
        show(b.stamp(row, cond, method, 1, draws[cond].sha), row["seconds"])
print("largest difference of each feature:", {n: float(f"{g:.2g}") for n, g in worst.items()})
