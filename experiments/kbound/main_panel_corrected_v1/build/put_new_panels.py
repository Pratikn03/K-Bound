"""Second half of build_trees.sh: put both recomputed CIFAR-10-C panels into ../tree_new and check both trees. Changes nothing outside ../tree_new and ../trees_check.json,
except that the file calibration_value_protocol.json gets source_root "." in both trees (the stored value names a folder outside the copy, so the copy
would have read the saved records from there).

Main panel: the paper's own importer functions (_compact_payload, _write_json, _sha256 of scripts/reconcile_result_panels.py, unchanged) write the compact
files and the source manifest from the raw files, as for the saved panel. They are first applied to the saved raw files in tree_old, where the compact files must
come out byte for byte."""
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
W = Path(__file__).resolve().parents[1]
KB = W.parent
REPO = KB.parents[1]
OLD, NEW, PANEL = W / "tree_old", W / "tree_new", W / "panel/raw"
X = "experiments/kbound/results/"
GRID15 = KB / "rerun_cifar10c_15types/colab_results/new_panel"
PROTOCOL = "docs/research/kbound/next_phase/calibration_value_protocol.json"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def importer(tree):
    s = importlib.util.spec_from_file_location("recon_" + tree.name, tree / "scripts/reconcile_result_panels.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def raw(tree, m, s):
    return tree / X / ("cifar10c_sar_rebuild_v2" if m == "sar" else "stress_grid_multiseed_v1") / f"seed{s}/per_condition_cifar10c_{m}_seed{s}.json"


def compact(P, tree, m, s):
    f = raw(tree, m, s)
    prov = dict(archive_relative_path=f.relative_to(tree).as_posix(), original_sha256=sha(f), original_bytes=f.stat().st_size)
    return P._compact_payload(json.loads(f.read_text()), provenance=prov), prov


def fix_protocol(tree):
    p = json.loads((tree / PROTOCOL).read_text())
    p["source_root"] = "."
    changed = []
    for i in p["inputs"]:
        if not (tree / i["path"]).is_file():
            continue
        h = sha(tree / i["path"])
        if h != i["sha256"]:
            changed.append(i["path"])
            i["sha256"] = h
    (tree / PROTOCOL).write_text(json.dumps(p, indent=2, sort_keys=True) + "\n")
    return changed


cells = [(m, s) for m in ("tent", "eata", "sar") for s in range(5)]
check = {}
P = importer(OLD)
equal = sum(P._json_bytes(compact(P, OLD, m, s)[0]) == (OLD / X / f"reconciled_panels_v1/source/cifar10c/per_condition_cifar10c_{m}_seed{s}.json").read_bytes() for m, s in cells)
check["importer_applied_to_saved_raw_files_gives_saved_compact_files"] = f"{equal} of {len(cells)}"
assert equal == len(cells)

P = importer(NEW)
man_file = P.RESULT_ROOT / "source_manifest.json"
assert man_file.is_relative_to(NEW)
man = json.loads(man_file.read_text())
by = {r["destination"]: r for r in man["files"]}
for d in ("stress_grid_multiseed_v1", "cifar10c_sar_rebuild_v2"):       # nothing of the saved six-type runs stays in tree_new
    for s in (NEW / X / d).iterdir():
        shutil.rmtree(s) if s.is_dir() else (s.name == "LOCKED_ANALYSIS_RESULTS.json" or s.unlink())
for m, s in cells:
    f = raw(NEW, m, s)
    f.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PANEL / f"seed{s}/{f.name}", f)
    c, prov = compact(P, NEW, m, s)
    dst = P.SOURCE_ROOT / "cifar10c" / f.name
    P._write_json(dst, c)
    by[dst.relative_to(NEW).as_posix()].update(original_sha256=prov["original_sha256"], original_bytes=prov["original_bytes"], compact_sha256=sha(dst),
                                              compact_bytes=dst.stat().st_size, records=len(c["records"]))
shutil.copyfile(PANEL / "seed0/decisive_tta_results.json", NEW / X / "stress_grid_multiseed_v1/seed0/decisive_tta_results.json")
man["original_bytes"], man["compact_bytes"] = (sum(r[k] for r in man["files"]) for k in ("original_bytes", "compact_bytes"))
P._write_json(man_file, man)
assert all(sha(NEW / r["destination"]) == r["compact_sha256"] for r in man["files"])
shutil.rmtree(NEW / X / "win_hunt_v5/cifar10c_aggr")
shutil.copytree(GRID15, NEW / X / "win_hunt_v5/cifar10c_aggr")

check["input_hashes_changed_in_the_calibration_protocol"] = {t.name: fix_protocol(t) for t in (OLD, NEW)}
files = {t: {p.relative_to(t).as_posix() for p in t.rglob("*") if p.is_file()} for t in (OLD, NEW)}
check["files"] = {t.name: len(files[t]) for t in files}
both = files[OLD] & files[NEW]
check["files_that_differ_between_the_trees"] = sorted(f for f in both if (OLD / f).read_bytes() != (NEW / f).read_bytes())
check["files_only_in_tree_old"] = sorted(files[OLD] - files[NEW])
check["files_only_in_tree_new"] = sorted(files[NEW] - files[OLD])
check["files_of_tree_old_that_differ_from_the_repository"] = sorted(f for f in files[OLD] if not (REPO / f).is_file() or
                                                                     (not f.endswith("cct20_public_evidence_bundle.zip") and sha(REPO / f) != sha(OLD / f)))
check["scripts_equal_in_both_trees_and_the_repository"] = all(sha(OLD / f) == sha(NEW / f) == sha(REPO / f) for f in both if f.endswith((".py", ".sh")))
(W / "trees_check.json").write_text(json.dumps(check, indent=1) + "\n")
print(json.dumps(check, indent=1))
