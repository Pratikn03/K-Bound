"""Assemble colab_bundle.zip from the repository. Needs PyTorch (CPU is enough); writes only into this folder.

  python build_bundle.py [--data-root experiments/kbound/cifar]
"""
import argparse
import json
import os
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
           "package_results.py", "KBound_replication_colab.ipynb", "README_COLAB.md"]
GEN = "docs/research/kbound/scripts/cifar_tent_mps_v2.py"
NEW = "experiments/kbound/results/task1_independent_models_replication"
CKPT_SOURCES = {"original": "experiments/kbound/cifar/resnet18_cifar.pt", "seed101": f"{NEW}/resnet18_seed101.pt",
                "seed102": f"{NEW}/resnet18_seed102.pt"}
PANEL = "experiments/kbound/results/reconciled_panels_v1/source/cifar10c"
PROTOCOL = "experiments/kbound/replication_cifar10c_sources/protocol/PROTOCOL_v2.md"
DATA_FILES = [f"CIFAR-10-C/{c}.npy" for c in K.CORRUPTIONS] + ["CIFAR-10-C/labels.npy", "cifar-10-batches-py/test_batch"]


def software(method, seed):
    if method == "sar":
        return {"torch": "2.9.0", "device": "Apple GPU", "reference": True}
    if seed == 0:
        return {"torch": "2.5.1", "device": "Apple GPU", "reference": False,
                "note": "made under the defect: not a reference"}
    return {"torch": "2.12.0", "device": "Apple GPU", "reference": True}


def saved_records():
    cells, soft = {}, {}
    for m in K.METHODS:
        cells[m] = {}
        for s in K.SEEDS:
            recs = K.read_json(os.path.join(REPO, PANEL, f"per_condition_cifar10c_{m}_seed{s}.json"))["records"]
            assert [r["condition"] for r in recs] == K.all_conditions()
            assert all(r["Z_names"] == K.Z_NAMES and r["seed"] == s and r["method"] == m for r in recs)
            cells[m][s] = {r["condition"]: [r["B"], r["a0"], r["a_adapted"], *r["Z"]] for r in recs}
            soft[f"{m}_seed{s}"] = software(m, s)
    assert sum(len(c) for m in cells.values() for c in m.values()) == 6480
    return {"what": "Saved cells of the original checkpoint", "columns": ["B", "a0", "a_adapted", *K.Z_NAMES],
            "software": soft, "cells": cells}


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
        put(os.path.join(REPO, PROTOCOL), "protocol/PROTOCOL_v2.md")
        mods = subprocess.run([sys.executable, "-B", "-c", LIST_MODULES, REPO, GEN], check=True, capture_output=True,
                              text=True).stdout.split("\n")
        mods = sorted({m for m in mods if m.endswith(".py")} | {GEN})
        for m in mods:
            put(os.path.join(REPO, m), "repo/" + m)
        os.makedirs(os.path.join(stage, "reference"))
        with open(os.path.join(stage, K.SAVED), "w") as f:
            json.dump(saved_records(), f, separators=(",", ":"))
        sums = {"data": {f: K.sha256(os.path.join(data, f)) for f in DATA_FILES}, "bundle": {}}

        def write_sums():
            sums["bundle"] = {rel: K.sha256(os.path.join(stage, rel)) for rel in K._files(stage)
                              if rel not in (K.CHECKSUMS, "KBound_replication_colab.ipynb", "README_COLAB.md")}
            K.write_json(os.path.join(stage, K.CHECKSUMS), sums)

        write_sums()
        subprocess.run([sys.executable, "-B", "-c", DRAWS, stage, data], check=True, stdout=subprocess.DEVNULL)
        write_sums()

        # The hashes written in the protocol must be those of the files in the bundle.
        protocol = open(os.path.join(stage, "protocol/PROTOCOL_v2.md")).read()
        for h in [sums["bundle"][x] for x in [K.GENERATOR, *K.CHECKPOINTS.values()]] + list(sums["data"].values()):
            assert h in protocol, f"hash {h} is not in the protocol"
        # Nothing may name this machine or its user.
        names = [os.path.basename(os.path.expanduser("~")), os.uname().nodename]
        private = re.compile("|".join(["/Users/", "/Volumes/", "/private/", "/home/", *map(re.escape, names)]), re.I)
        for rel in K._files(stage):
            if not rel.endswith(".pt"):
                hit = private.search(open(os.path.join(stage, rel), encoding="utf-8").read())
                assert not hit, f"{rel} contains {hit.group(0)}"

        target = os.path.join(HERE, "colab_bundle.zip")
        with zipfile.ZipFile(target + ".part", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for rel in K._files(stage):
                info = zipfile.ZipInfo(rel, (2026, 1, 1, 0, 0, 0))
                info.external_attr = 0o644 << 16
                with open(os.path.join(stage, rel), "rb") as f:
                    z.writestr(info, f.read(), zipfile.ZIP_DEFLATED)
        os.replace(target + ".part", target)
        # The hash of the zip cannot be written inside the zip: it goes into a file next to the protocol.
        K.write_json(os.path.join(REPO, os.path.dirname(PROTOCOL), "FREEZE_COLAB.json"), {
            "made_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "colab_bundle.zip": K.sha256(target),
            "files_of_the_bundle": {rel: K.sha256(os.path.join(stage, rel)) for rel in K._files(stage)},
            "analysis_script": "not written yet; its SHA-256 must be added here before any record of seed101 or "
                               "seed102 is opened (protocol 0.3)"})
        for rel in K._files(stage):
            print(f"{os.path.getsize(os.path.join(stage, rel)):>12}  {rel}")
    print(f"\ncolab_bundle.zip: {os.path.getsize(target) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
