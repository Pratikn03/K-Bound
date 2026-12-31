"""Turn the results of the Colab run into the folder layout that the analysis scripts read.

  python3.11 convert_records.py --results kbound_15types_results.zip --out NEW_PANEL_FOLDER

Reads records/original/seed{0..4}/ only. The results also hold repeat cells under short_test/ and self_test/ (and could
hold some under timing_test/); these are never used. Stops, and writes nothing, if anything is missing, double or unplanned.
Prints counts only, no benefit. Writes seed{s}/per_condition_cifar10c_{adapter}_seed{s}.json and seed{s}/result_manifest.json.
"""
import argparse
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "colab"))
import kb_common as K  # noqa: E402  (names and order of the grid)

BUNDLE = HERE.parent / "colab/colab_bundle_15types.zip"


def reader(results):
    """A function that gives the bytes of a file of the results. For a zip, all files are compared with its manifest first."""
    results = Path(results)
    if results.is_dir():
        return lambda rel: (results / rel).read_bytes()
    z = zipfile.ZipFile(results)
    man = json.loads(z.read("MANIFEST.json"))
    if man["status"] != "COMPLETE":
        sys.exit(f"ERROR: the results are not complete ({man['records']} of {man['expected']} records).")
    for f in man["files"]:
        if hashlib.sha256(z.read(f["file"])).hexdigest() != f["sha256"]:
            sys.exit(f"ERROR: {f['file']} is damaged inside the zip.")
    return z.read


def convert(results, out, bundle=BUNDLE):
    read, out = reader(results), Path(out)
    if out.exists():
        sys.exit(f"ERROR: {out} exists already.")
    with zipfile.ZipFile(bundle) as z:
        draws, sums, original = (json.loads(z.read(n)) for n in (K.DRAWS, K.CHECKSUMS, K.ARGUMENTS))
    draws, sums, original = draws["draws"], sums["bundle"], original["manifests"]
    conditions, files, environments, again = K.all_conditions(), {}, {}, 0
    for s in K.SEEDS:
        folder = f"records/original/seed{s}/"
        text = read(folder + "cells.jsonl").decode()
        if not text.endswith("\n"):
            sys.exit(f"ERROR: the last line of {folder}cells.jsonl is cut off.")
        recs = [json.loads(line) for line in text.splitlines()]
        by = {(r["method"], r["condition"]): r for r in recs}
        want = [(m, c) for m in K.METHODS for c in conditions]
        if len(recs) != len(want) or set(by) != set(want):
            sys.exit(f"ERROR: seed {s}: {len(recs)} records, {len(by)} different ones, {len(set(want) - set(by))} of {len(want)} missing.")
        for r in recs:
            name = f"seed {s}, {r['condition']}, {r['method']}"
            if (r["checkpoint"], r["stream_seed"], r["seed"], r["benchmark"]) != ("original", s, s, "cifar10c"):
                sys.exit(f"ERROR: {name}: this record belongs to another job.")
            if r["draw_sha"] != draws[str(s)][r["condition"]]:
                sys.exit(f"ERROR: {name}: another stream than planned.")
            if r["Z_names"] != K.Z_NAMES or len(r["Z"]) != len(K.Z_NAMES):
                sys.exit(f"ERROR: {name}: other features than planned.")
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (r["B"], r["a0"], r["a_adapted"], *r["Z"])):
                sys.exit(f"ERROR: {name}: a value is not finite. The plan has no rule for this; add one, dated, before any benefit is looked at.")
            if abs(r["B"] - (r["a_adapted"] - r["a0"])) > 1e-9:
                sys.exit(f"ERROR: {name}: the benefit is not the difference of the two accuracies.")
            e = f"{r['device_name']}, torch {r['torch']}"
            environments[e] = environments.get(e, 0) + 1
            again += r["attempts"] > 1
        job = json.loads(read(folder + "manifest.json"))
        fixed = job["fixed"]
        if (fixed["checkpoint_sha256"], fixed["generator_sha256"]) != (sums[K.CHECKPOINTS["original"]], sums[K.GENERATOR]):
            sys.exit(f"ERROR: seed {s} was made with another checkpoint or generator.")
        if (fixed["steps"], fixed["learning_rate"], fixed["batch_images"]) != (K.STEPS, K.ADAPT_LR, K.BATCH_IMAGES):
            sys.exit(f"ERROR: seed {s} was made with other settings.")
        for m in K.METHODS:
            files[f"seed{s}/per_condition_cifar10c_{m}_seed{s}.json"] = dict(
                seed=s, benchmark="cifar10c", method=m, n_conditions=len(conditions), records=[by[m, c] for c in conditions])
        files[f"seed{s}/result_manifest.json"] = dict(
            seed=s, benchmarks=["cifar10c"], methods=K.METHODS, win_hunt_v5_override=original[str(s)]["win_hunt_v5_override"],
            grid=original[str(s)]["grid"], fixed=fixed, sessions=job["sessions"], finished=max(r["finished_at"] for r in recs),
            note="new run on a sound platform, converted by convert_records.py; options as in the original run")
    for rel, obj in files.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")
    return dict(records=len(K.SEEDS) * len(want), environments=environments, cells_computed_twice_because_of_features=again)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="the results zip, or the unpacked folder")
    p.add_argument("--out", required=True, help="new folder")
    a = p.parse_args()
    print(json.dumps(convert(a.results, a.out), indent=1))
