"""Assemble colab_bundle_baselines.zip, its 6 MiB parts and the notebook that joins them on Drive.

  python build_bundle_baselines.py [--data-root experiments/kbound/cifar]
  python build_bundle_baselines.py --stage FOLDER      only write the files of the bundle into an empty folder

Needs PyTorch (CPU is enough). Writes only into this folder (or FOLDER). The replication bundle is only read:
the two reference files are taken from it unchanged, and every shared file must equal its copy there.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kb_common as K  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
NOTEBOOK, README, SCORES = "KBound_published_baselines_colab.ipynb", "README_COLAB.md", "pub_scores.py"
SCRIPTS = ["kb_common.py", "run_baselines.py", SCORES, "check_against_saved.py", "check_data.py", "launch_all.py",
           "package_results.py", NOTEBOOK, README]
GEN = "docs/research/kbound/scripts/cifar_tent_mps_v2.py"
CKPT_SOURCES = {"original": "experiments/kbound/cifar/resnet18_cifar.pt"}
OLD_ZIP = os.path.join(REPO, "experiments/kbound/replication_cifar10c_sources/colab/colab_bundle.zip")
TEMPLATE = os.path.join(REPO, "KBound_Revision_R1_Final/colab_15types/0_prepare_bundle_15types.ipynb")
ZIP, PREPARE, PARTS = "colab_bundle_baselines.zip", "0_prepare_bundle_baselines.ipynb", "bundle_parts"
PART_SIZE = 6 * 1024 * 1024
FOLDER_ON_DRIVE = "kbound_published_baselines"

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


def no_private_names(text, what):
    names = [os.path.basename(os.path.expanduser("~")), os.uname().nodename]
    private = re.compile("|".join(["/Users/", "/Volumes/", "/private/", "/home/", *map(re.escape, names)]), re.I)
    hit = private.search(text)
    assert not hit, f"{what} contains {hit.group(0)}"


def make_stage(stage, data):
    """Write every file of the bundle into `stage` and check it. Returns True if METHODS.md is included."""
    def put(src, rel):
        os.makedirs(os.path.dirname(os.path.join(stage, rel)), exist_ok=True)
        shutil.copyfile(src, os.path.join(stage, rel))

    for f in SCRIPTS:
        put(os.path.join(HERE, f), f)
    for name, src in CKPT_SOURCES.items():
        put(os.path.join(REPO, src), K.CHECKPOINTS[name])
    methods = False
    for f in ("PLAN.md", "METHODS.md"):
        src = os.path.join(HERE, "..", f)
        if f == "PLAN.md" or os.path.exists(src):
            put(src, f)
            methods = f == "METHODS.md"
    mods = subprocess.run([sys.executable, "-B", "-c", LIST_MODULES, REPO, GEN], check=True, capture_output=True,
                          text=True).stdout.split("\n")
    for m in sorted({m for m in mods if m.endswith(".py")} | {GEN}):
        put(os.path.join(REPO, m), "repo/" + m)
    with zipfile.ZipFile(OLD_ZIP) as z:
        old = json.loads(z.read(K.CHECKSUMS))
        for rel in (K.SAVED, K.DRAWS):
            os.makedirs(os.path.dirname(os.path.join(stage, rel)), exist_ok=True)
            with open(os.path.join(stage, rel), "wb") as f:
                f.write(z.read(rel))
    for rel, want in old["data"].items():
        assert K.sha256(os.path.join(data, rel)) == want, f"{rel} is not the file of the original study"
    sums = {"data": old["data"], "bundle": {rel: K.sha256(os.path.join(stage, rel)) for rel in K._files(stage)
                                            if rel not in (NOTEBOOK, README)}}
    for rel, digest in sums["bundle"].items():
        if rel.startswith(("repo/", "checkpoints/", "reference/")):
            assert old["bundle"].get(rel) == digest, f"{rel} differs from its copy in the replication bundle"
    K.write_json(os.path.join(stage, K.CHECKSUMS), sums)
    for rel in K._files(stage):                                  # nothing may name this machine or its user
        if not rel.endswith(".pt"):
            with open(os.path.join(stage, rel), encoding="utf-8") as f:
                no_private_names(f.read(), rel)
    return methods


def split(target):
    """Cut the zip into parts and write their manifest."""
    folder = os.path.join(HERE, PARTS)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    with open(target, "rb") as f:
        data = f.read()
    parts = []
    for i in range(0, len(data), PART_SIZE):
        n = i // PART_SIZE
        name, block = f"{ZIP}.part_{chr(97 + n // 26)}{chr(97 + n % 26)}", data[i:i + PART_SIZE]
        with open(os.path.join(folder, name), "wb") as f:
            f.write(block)
        parts.append({"name": name, "size": len(block), "sha256": hashlib.sha256(block).hexdigest()})
    man = {"zip": {"name": ZIP, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}, "parts": parts}
    K.write_json(os.path.join(folder, "manifest.json"), man)
    return man


def prepare_notebook(man):
    """The joining notebook, from the tested template: only names, sizes and checksums change."""
    with open(TEMPLATE, encoding="utf-8") as f:
        nb = json.load(f)
    values = {"DRIVE_FOLDER": f"/content/drive/MyDrive/{FOLDER_ON_DRIVE}", "ZIP_SHA256": man["zip"]["sha256"],
              "ZIP_SIZE": man["zip"]["size"], "PARTS": [[p["name"], p["size"], p["sha256"]] for p in man["parts"]]}
    seen = set()
    for c in nb["cells"]:
        lines = []
        for line in "".join(c["source"]).split("\n"):
            key = line.split(" = ")[0]
            if c["cell_type"] == "code" and key in values:
                line = f"{key} = {json.dumps(values[key])}"
                seen.add(key)
            lines.append(line.replace("colab_bundle_15types.zip", ZIP).replace("KBound_15types_colab.ipynb", NOTEBOOK))
        c["source"] = "\n".join(lines).splitlines(True)
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    assert seen == set(values) and "15types" not in text
    no_private_names(text, PREPARE)
    with open(os.path.join(HERE, PREPARE), "w", encoding="utf-8") as f:
        f.write(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=os.path.join(REPO, "experiments/kbound/cifar"))
    p.add_argument("--stage", help="only write the unpacked files into this empty folder")
    a = p.parse_args()
    data = os.path.abspath(a.data_root)
    if a.stage:
        assert not os.path.exists(a.stage) or not os.listdir(a.stage), "the folder is not empty"
        make_stage(os.path.abspath(a.stage), data)
        return
    with open(os.path.join(HERE, SCORES), encoding="utf-8") as f:
        if 'STATUS = "final"' not in f.read().split("\n"):
            sys.exit("ERROR: pub_scores.py is not final yet; no zip was made.")
    with tempfile.TemporaryDirectory() as tmp:
        stage = os.path.join(tmp, "bundle")
        methods = make_stage(stage, data)
        target = os.path.join(HERE, ZIP)
        with zipfile.ZipFile(target + ".part", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for rel in K._files(stage):
                info = zipfile.ZipInfo(rel, (2026, 1, 1, 0, 0, 0))
                info.external_attr = 0o644 << 16
                with open(os.path.join(stage, rel), "rb") as f:
                    z.writestr(info, f.read(), zipfile.ZIP_DEFLATED)
        os.replace(target + ".part", target)
        for rel in K._files(stage):
            print(f"{os.path.getsize(os.path.join(stage, rel)):>12}  {rel}")
    man = split(target)
    prepare_notebook(man)
    print(f"\n{ZIP}: {man['zip']['size']} bytes, SHA-256 {man['zip']['sha256']}, {len(man['parts'])} parts")
    print("METHODS.md is included." if methods else "METHODS.md was missing and is NOT included.")


if __name__ == "__main__":
    main()
