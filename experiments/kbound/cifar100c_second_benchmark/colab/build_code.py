"""Put the code of the run together (not part of the zip itself).

  python build_code.py --stage FOLDER      write the files of the code zip into an empty folder
  python build_code.py --zip FILE          the same, packed as cifar100c_code.zip

The zip holds MANIFEST.json with the SHA-256 of every other file. The same files always give the same zip.
Needs PyTorch (to list the repository files that the generator imports). --zip refuses while the line on Part C at the
top of PLAN.md is not filled in, because the zip holds a copy of PLAN.md that may not change later.
"""
import argparse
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
import kb100_common as K  # noqa: E402

OPEN_LINE = "NOT YET FILLED IN"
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
    if hit:
        raise SystemExit(f"ERROR: {what} contains {hit.group(0)}")


def make_stage(stage):
    if os.path.isdir(stage) and os.listdir(stage):
        raise SystemExit("ERROR: the folder is not empty.")
    repo = os.path.dirname(K.generator_path())[:-len(os.path.dirname(K.GENERATOR)) - 1]
    files = {n: os.path.join(HERE, n) for n in sorted(os.listdir(HERE))
             if n.endswith(".py") and not n.startswith(("test_", "build_"))}
    files.update({n: K.document_path(n) for n in ("PLAN.md", "METHODS.md", "CIFAR100C_FILE_CHECKSUMS.json")})
    mods = subprocess.run([sys.executable, "-B", "-c", LIST_MODULES, repo, K.GENERATOR], check=True,
                          capture_output=True, text=True).stdout.split("\n")
    files.update({"repo/" + m: os.path.join(repo, m) for m in {x for x in mods if x.endswith(".py")} | {K.GENERATOR}})
    for rel, src in files.items():
        dst = os.path.join(stage, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        with open(dst, encoding="utf-8") as f:
            no_private_names(f.read(), rel)
    if K.sha256(os.path.join(stage, "repo", K.GENERATOR)) != K.GENERATOR_SHA256:
        raise SystemExit("ERROR: the generator is not the expected file.")
    with open(os.path.join(stage, "MANIFEST.json"), "w") as f:
        json.dump({rel: K.sha256(os.path.join(stage, rel)) for rel in sorted(files)}, f, indent=1)
    return sorted([*files, "MANIFEST.json"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage")
    p.add_argument("--zip")
    a = p.parse_args()
    if a.stage:
        print(f"{len(make_stage(a.stage))} files written")
    if a.zip:
        with open(K.document_path("PLAN.md"), encoding="utf-8") as f:
            if OPEN_LINE in f.read().split("\n## ", 1)[0]:
                raise SystemExit("ERROR: the line on Part C at the top of PLAN.md is not filled in yet. Fill it in first.")
        with tempfile.TemporaryDirectory() as stage, zipfile.ZipFile(a.zip, "w", zipfile.ZIP_DEFLATED) as z:
            for rel in make_stage(stage):
                with open(os.path.join(stage, rel), "rb") as f:
                    z.writestr(zipfile.ZipInfo(rel, (2026, 12, 28, 0, 0, 0)), f.read(), zipfile.ZIP_DEFLATED)
        print(f"{a.zip}: {os.path.getsize(a.zip) / 1e6:.2f} MB, SHA-256 {K.sha256(a.zip)}")


if __name__ == "__main__":
    main()
