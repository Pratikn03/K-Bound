#!/usr/bin/env python3
"""Collect the recomputed outputs of the six analysis groups into results_new/.

Run from the repository root:
    python3.11 experiments/kbound/main_panel_corrected_v1/build/collect_outputs.py

Each group (core, rules, transfer, unseen_types, r1_tables, controls) ran its generators in its own
work copy of the repository, with the recomputed CIFAR-10-C panels in place of the saved ones
(see TREES.md). The files that a finished run wrote are listed in groups/GROUP/logs/*_new_outputs.txt.
This script copies exactly those files to results_new/GROUP/<path in the repository> and writes
results_new/MANIFEST.json with the size and SHA-256 of every file. A file that records an absolute
path of the machine it was written on is listed there with "published": false and is not copied.

The tables and figure data that each group wrote for the paper from these results (groups/GROUP/tex)
are copied to results_new/GROUP/paper_tables/.

The work copies themselves (groups/, tree_old/, tree_new/) are not part of the public repository,
so the script can only be rerun where they exist. The public repository holds its result.
Files of the same path can differ between groups (time stamps, receipts and upstream steps that
each group ran for itself); the copy of a group is the one behind the numbers of that group in
OLD_VS_NEW.json.
"""
import glob
import hashlib
import json
import shutil
from pathlib import Path

W = Path("experiments/kbound/main_panel_corrected_v1")
GROUPS = ["core", "rules", "transfer", "unseen_types", "r1_tables", "controls"]


def main():
    out = W / "results_new"
    if out.exists():
        shutil.rmtree(out)
    manifest = {}
    for g in GROUPS:
        lists = sorted(glob.glob(str(W / "groups" / g / "logs" / "*_new_outputs.txt")))
        works = sorted(glob.glob(str(W / "groups" / g / "work" / "*_new")))
        if not lists or not works:
            raise SystemExit(f"group {g}: output list or work copy not found")
        rows = []
        for rel in [x.strip() for x in Path(lists[0]).read_text().splitlines() if x.strip()]:
            rel = rel[2:] if rel.startswith("./") else rel
            src = Path(works[0]) / rel
            if not src.is_file():
                raise SystemExit(f"group {g}: listed output is missing: {rel}")
            data = src.read_bytes()
            row = {"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            if b"/Users/" in data or b"/home/" in data:
                # a receipt that records an absolute path of the machine it was written on: listed, not copied
                row["published"] = False
                rows.append(row)
                continue
            dst = out / g / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            rows.append(row)
        # the tables and figure data that the group wrote for the paper from these results
        for src in sorted((W / "groups" / g / "tex").glob("*.tex")):
            data = src.read_bytes()
            dst = out / g / "paper_tables" / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            rows.append({"path": "paper_tables/" + src.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        manifest[g] = rows
        print(g, len(rows), "files", round(sum(r["bytes"] for r in rows) / 1e6, 1), "MB")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("total", sum(len(v) for v in manifest.values()), "files")


if __name__ == "__main__":
    main()
