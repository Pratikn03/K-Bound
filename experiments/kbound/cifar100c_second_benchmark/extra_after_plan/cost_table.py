"""Cost table of the CIFAR-100-C run, from the times that the run stored. Written on 30 December 2026, AFTER the results were read.

It is a description and belongs to no verdict of PLAN.md. It reads only the results zip:
  records/<model>/seed<S>/cells.jsonl   field `seconds`: one cell = adaptation, prediction of the 2,000 pool images with the adapted
                                        model, and the 11 features of the gate (so the time of a cell with the gate)
  sessions/<letter>/reports/timing.json short measurement of each model on the same machine: images per second of one pass,
                                        seconds of one AETTA estimate, seconds of one POEM cell

    python3 cost_table.py RESULTS_ZIP OUT_FOLDER
"""
import json
import statistics
import sys
import zipfile
from pathlib import Path

MODELS = {"resnet18_s201": "ResNet-18", "vgg16bn_s202": "VGG-16"}
BATCH = {"large_iid": "200", "small": "16", "tiny": "8"}
METHODS = ["tent", "eata", "sar"]
POOL = 2000


def main(zip_path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(zip_path)
    cells = {}
    for name in z.namelist():
        parts = name.split("/")
        if len(parts) == 4 and parts[0] == "records" and parts[3] == "cells.jsonl":
            for line in z.read(name).decode().splitlines():
                r = json.loads(line)
                c = r["condition"].split("|")
                cells.setdefault((r["model"], c[2], c[4], r["method"]), []).append(r["seconds"])
    timing = {}
    for name in z.namelist():
        if name.endswith("reports/timing.json"):
            timing.update(json.loads(z.read(name)))
    result, rows = {"cells": {}, "timing": {}}, []
    for m, label in MODELS.items():
        t = timing[m]
        frozen = POOL / t["images_per_second"]
        result["timing"][m] = {"frozen_pass_seconds": frozen, "aetta_seconds": t["aetta_seconds"], "poem_cell": t.get("poem_cell"),
                               "device": t["environment"]["device_name"], "torch": t["environment"]["torch"], "session": t["session"]}
        for b, blabel in BATCH.items():
            for s in ("mild", "aggressive"):
                med = {}
                for x in METHODS:
                    v = cells[m, b, s, x]
                    q = statistics.quantiles(v, n=20)
                    med[x] = statistics.median(v)
                    result["cells"]["|".join((m, b, s, x))] = {"n": len(v), "median": med[x], "p05": q[0], "p95": q[-1]}
                rows.append(f"{label} & {blabel} & {s} & {frozen:.2f} & " + " & ".join(
                    f"{med[x]:.2f} & {med[x] / frozen:.1f}" for x in METHODS) + r" \\")
            if b != "tiny":
                rows.append(r"\addlinespace")
        if m != list(MODELS)[-1]:
            rows.append(r"\midrule")
    head = [r"\begin{tabular}{@{}lllrrrrrrr@{}}", r"\toprule",
            r" & & & & \multicolumn{2}{c}{Tent} & \multicolumn{2}{c}{EATA} & \multicolumn{2}{c}{SAR} \\",
            r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
            r"Source model & Batch & Strength & Frozen pass & Cell & Ratio & Cell & Ratio & Cell & Ratio \\", r"\midrule"]
    (out / "tab_cost_c100.tex").write_text("\n".join(head + rows + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    (out / "cost_c100.json").write_text(json.dumps(result, indent=1) + "\n")
    print("\n".join(rows))
    print(json.dumps(result["timing"], indent=1))
    n = {k: v["n"] for k, v in result["cells"].items()}
    print("cells per entry:", sorted(set(n.values())))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
