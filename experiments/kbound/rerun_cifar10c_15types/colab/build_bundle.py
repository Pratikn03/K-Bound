"""Assemble colab_bundle_15types.zip and FREEZE_COLAB_15types.json. Needs PyTorch (CPU is enough); writes only here.

  python build_bundle.py [--data-root experiments/kbound/cifar]
"""
import argparse
import json
import os
import pwd
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kb_common as K  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SCRIPTS = ["kb_common.py", "run_replication.py", "check_against_saved.py", "check_data.py", "launch_all.py",
           "package_results.py", "KBound_15types_colab.ipynb", "README_COLAB.md"]
GEN = "docs/research/kbound/scripts/cifar_tent_mps_v2.py"
CKPT_SOURCES = {"original": "experiments/kbound/cifar/resnet18_cifar.pt"}
PANEL = "experiments/kbound/results/win_hunt_v5/cifar10c_aggr"
PLAN = "experiments/kbound/rerun_cifar10c_15types/PLAN.md"
ANALYSIS = ["convert_records.py", "compare_old_new.py", "run_analysis.py", "test_on_old_records.py", "scripts.json"]
PROTOCOL = "experiments/kbound/replication_cifar10c_sources/protocol/PROTOCOL_v2.md"      # known hashes, section 2
DATA_FILES = [f"CIFAR-10-C/{c}.npy" for c in K.CORRUPTIONS] + ["CIFAR-10-C/labels.npy", "cifar-10-batches-py/test_batch"]
SHARED = ["gaussian_noise", "defocus_blur", "fog", "contrast", "pixelate", "jpeg_compression", "labels", "test_b"]
ZIP, FREEZE = "colab_bundle_15types.zip", "FREEZE_COLAB_15types.json"


def original_arguments():
    """The options of the original command, read from its five manifests; stops if this bundle does otherwise."""
    out = {}
    for s in K.SEEDS:
        m = K.read_json(os.path.join(REPO, PANEL, f"seed{s}", "result_manifest.json"))
        v, g, sar = m["win_hunt_v5_override"], m["grid"], m["sar_arm"]
        assert (m["seed"], m["benchmarks"], m["methods"], m["quick"], m["max_cells"]) == (s, ["cifar10c"], K.METHODS, False, 0)
        assert (v["adapt_lr"], v["batch_regimes"], v["aggressiveness"]) == (K.ADAPT_LR, K.BATCHES, K.STRENGTHS)
        assert (g["severities"], g["compositions"], g["n_repeats"], g["eval_pool"]) == (
            K.SEVERITIES, K.COMPOSITIONS, K.REPEATS, 2000)
        assert g["batch_regimes"]["small"] == K.BATCH_IMAGES and g["aggressiveness"]["aggressive"]["steps"] == K.STEPS
        assert sar["sar_lr"] is None and sar["freeze_layer4"] is False
        out[s] = {k: m[k] for k in ("argv", "device", "torch", "numpy", "python", "sar_arm", "win_hunt_v5_override", "grid",
                                    "n_conditions_per_method", "finished")}
    return {"what": "Copied from result_manifest.json of the five original runs", "manifests": out}


def saved_values():
    """Frozen accuracy and pre-adaptation features only: the benefits of the original run stay out of the bundle."""
    cells = {}
    for s in K.SEEDS:
        per = []
        for m in K.METHODS:
            recs = K.read_json(os.path.join(REPO, PANEL, f"seed{s}", f"per_condition_cifar10c_{m}_seed{s}.json"))["records"]
            assert [r["condition"] for r in recs] == K.all_conditions()
            assert all(r["Z_names"] == K.Z_NAMES and r["seed"] == s and r["method"] == m for r in recs)
            per.append({r["condition"]: [r["a0"], *r["Z"][:3]] for r in recs})
        assert per[0] == per[1] == per[2], "the frozen values depend on the adapter"
        cells[s] = per[0]
    assert sum(map(len, cells.values())) * len(K.METHODS) == 4050
    return {"what": "Values of the frozen model in the saved records (the same for the three adapters)",
            "columns": ["a0", *K.Z_NAMES[:3]], "cells": cells}


LIST_MODULES = """
import os, sys
sys.dont_write_bytecode = True
root = os.path.realpath(sys.argv[1])
sys.path.insert(0, os.path.dirname(os.path.join(root, sys.argv[2])))
import cifar_tent_mps_v2
for m in list(sys.modules.values()):
    f = getattr(m, "__file__", None)
    if f and os.path.isabs(f) and os.path.realpath(f).startswith(root + os.sep):
        print(os.path.relpath(os.path.realpath(f), root))
"""

DRAWS = """
import json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import numpy as np
import kb_common as K, run_replication as R
G = R.load_generator()
_, yclean = R.load_clean(G, sys.argv[2])
labels = np.load(os.path.join(sys.argv[2], "CIFAR-10-C", "labels.npy")).astype(int)
out = {}
for s in K.SEEDS:
    d = R.Draws(G, s, yclean, labels)
    out[s] = {c: d.next(c)[0] for c in K.all_conditions()}
json.dump({"what": "first 16 hex digits of the SHA-256 of the drawn image numbers", "numpy": np.__version__,
           "draws": out}, open(os.path.join(sys.argv[1], K.DRAWS), "w"), separators=(",", ":"))
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=os.path.join(REPO, "experiments/kbound/cifar"))
    a = p.parse_args()
    data = os.path.abspath(a.data_root)
    with tempfile.TemporaryDirectory() as tmp:
        stage = os.path.join(tmp, "kbound_bundle")

        def put(src, rel):
            os.makedirs(os.path.dirname(os.path.join(stage, rel)), exist_ok=True)
            shutil.copyfile(src, os.path.join(stage, rel))

        for f in SCRIPTS:
            put(os.path.join(HERE, f), f)
        for name, src in CKPT_SOURCES.items():
            put(os.path.join(REPO, src), K.CHECKPOINTS[name])
        put(os.path.join(REPO, PLAN), "PLAN.md")
        mods = subprocess.run([sys.executable, "-B", "-c", LIST_MODULES, REPO, GEN], check=True, capture_output=True,
                              text=True).stdout.split("\n")
        mods = sorted({m for m in mods if m.endswith(".py")} | {GEN})
        for m in mods:
            put(os.path.join(REPO, m), "repo/" + m)
        os.makedirs(os.path.join(stage, "reference"))
        with open(os.path.join(stage, K.SAVED), "w") as f:
            json.dump(saved_values(), f, separators=(",", ":"))
        K.write_json(os.path.join(stage, K.ARGUMENTS), original_arguments())
        sums = {"data": {f: K.sha256(os.path.join(data, f)) for f in DATA_FILES}, "bundle": {}}

        def write_sums():
            sums["bundle"] = {rel: K.sha256(os.path.join(stage, rel)) for rel in K._files(stage)
                              if rel not in (K.CHECKSUMS, "KBound_15types_colab.ipynb", "README_COLAB.md")}
            K.write_json(os.path.join(stage, K.CHECKSUMS), sums)

        write_sums()
        subprocess.run([sys.executable, "-B", "-c", DRAWS, stage, data], check=True, stdout=subprocess.DEVNULL)
        write_sums()

        # Generator, checkpoint and the images shared with the sister study must have the hashes in its protocol.
        protocol = open(os.path.join(REPO, PROTOCOL)).read()
        for h in [sums["bundle"][x] for x in [K.GENERATOR, *K.CHECKPOINTS.values()]] + [
                sums["data"][f] for f in DATA_FILES if os.path.basename(f)[:-4] in SHARED]:
            assert h in protocol, f"hash {h} is not in the protocol"
        # Nothing may name this machine or its user.
        names = [os.path.basename(os.path.expanduser("~")), os.uname().nodename,
                 *[w for w in pwd.getpwuid(os.getuid()).pw_gecos.split() if len(w) > 3]]
        private = re.compile("|".join(["/Users/", "/Volumes/", "/private/", "/home/", *map(re.escape, names)]), re.I)
        for rel in K._files(stage):
            if not rel.endswith(".pt"):
                hit = private.search(open(os.path.join(stage, rel), encoding="utf-8").read())
                assert not hit, f"{rel} contains {hit.group(0)}"

        target = os.path.join(HERE, ZIP)
        with zipfile.ZipFile(target + ".part", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for rel in K._files(stage):
                info = zipfile.ZipInfo(rel, (2026, 1, 1, 0, 0, 0))
                info.external_attr = 0o644 << 16
                with open(os.path.join(stage, rel), "rb") as f:
                    z.writestr(info, f.read(), zipfile.ZIP_DEFLATED)
        os.replace(target + ".part", target)
        # The hash of the zip cannot be written inside the zip.
        K.write_json(os.path.join(HERE, FREEZE), {
            "made_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), ZIP: K.sha256(target),
            "files_of_the_bundle": {rel: K.sha256(os.path.join(stage, rel)) for rel in K._files(stage)},
            "files_outside_the_bundle": {"build_bundle.py": K.sha256(os.path.abspath(__file__)), **{
                f"analysis/{f}": K.sha256(os.path.join(HERE, "..", "analysis", f)) for f in ANALYSIS}},
            "data_files": sums["data"]})
        for rel in K._files(stage):
            print(f"{os.path.getsize(os.path.join(stage, rel)):>12}  {rel}")
    print(f"\n{ZIP}: {os.path.getsize(target) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
