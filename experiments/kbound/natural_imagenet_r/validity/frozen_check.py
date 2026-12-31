#!/usr/bin/env python3
"""Validity test of saved ImageNet-R cells that looks at no outcome: the frozen model, recomputed on the CPU.

Why. An audit of older records of the paper found cells in which the features of the frozen model were wrong
although the images were the same. There the features came from one forward pass of 1,024 images on the Apple
GPU. The ImageNet-R generator evaluates its 400-image pool in one forward pass on the same GPU, so the same
fault has to be excluded here.

What it does. For each condition of a record file it rebuilds the pool from the saved image names, runs the
frozen model on the CPU in small chunks, and compares four saved values that depend only on the frozen model
and the pool: the frozen accuracy and the three pre-adaptation features (mean entropy, mean confidence,
balance of the mean prediction). It uses no benefit, no adapted accuracy and no post-adaptation feature, and
it prints differences only, never a saved or recomputed value.

Usage (every path is an argument):
  python -I frozen_check.py --gen-cells FILE --records FILE --cache DIR --classes FILE --weights FILE \
         --out FILE [--conditions N] [--pick first|spread] [--chunk 50] [--threads 2]
"""
import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch
import torchvision

TOL = dict(a0=1.0 / 400 + 1e-9,      # one image of 400: a near-tie may fall differently on another device
           pre_entropy=1e-3, pre_conf=1e-3, pre_pbal=1e-3)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-cells", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", type=int, default=0, help="0 = all")
    ap.add_argument("--pick", default="spread", choices=["first", "spread"])
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    gc = load(a.gen_cells, "gen_cells_for_check")

    # Only these fields of a record are kept. The benefit and the adapted values are dropped here.
    saved, order, inconsistent = {}, [], 0
    with open(a.records) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            names = r["Z_names"]
            assert names[:3] == ["pre_entropy", "pre_conf", "pre_pbal"], names
            row = dict(group=r["group"], pool_ids=r["pool_ids"], a0=r["a0"], pre_entropy=r["Z"][0],
                       pre_conf=r["Z"][1], pre_pbal=r["Z"][2])
            c = r["condition"]
            del r
            if c in saved:
                old = saved[c]
                if any(old[k] != row[k] for k in ("a0", "pre_entropy", "pre_conf", "pre_pbal")) or old["pool_ids"] != row["pool_ids"]:
                    inconsistent += 1
            else:
                saved[c] = row
                order.append(c)
    todo = order
    if a.conditions and a.conditions < len(order):
        if a.pick == "first":
            todo = order[: a.conditions]
        else:
            pos = np.unique(np.linspace(0, len(order) - 1, a.conditions).round().astype(int))
            todo = [order[i] for i in pos]

    index = [c["imagenet_index"] for c in json.loads(Path(a.classes).read_text())["class_index"]]
    base = torchvision.models.resnet50(weights=None)
    base.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True), strict=True)
    model = gc.Masked(base, index).eval()
    cpu = torch.device("cpu")
    mean = torch.tensor(gc.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(gc.STD).view(1, 3, 1, 1)

    images, rows, t0 = {}, [], time.time()
    for n, c in enumerate(todo, 1):
        s = saved[c]
        if s["group"] not in images:
            images = {s["group"]: gc.TypeImages(Path(a.cache), s["group"])}
        im = images[s["group"]]
        where = {name: i for i, name in enumerate(im.ids)}
        idx = np.asarray([where[name] for name in s["pool_ids"]])
        assert len(idx) == gc.POOL == len(set(idx.tolist()))
        parts = []
        with torch.no_grad():
            for i in range(0, len(idx), a.chunk):
                parts.append(model(im.tensor(idx[i:i + a.chunk], cpu, mean, std)))
        l0 = torch.cat(parts)
        y = torch.from_numpy(im.labels[idx])
        p0 = l0.softmax(1)
        mb0 = p0.mean(0)
        new = dict(a0=(l0.argmax(1) == y).float().mean().item(),
                   pre_entropy=gc.entropy(p0).mean().item(),
                   pre_conf=p0.max(1).values.mean().item(),
                   pre_pbal=(-(mb0 * (mb0 + 1e-9).log()).sum()).item() / math.log(gc.K))
        diff = {k: new[k] - s[k] for k in TOL}
        ok = all(abs(diff[k]) <= TOL[k] for k in TOL)
        rows.append(dict(condition=c, ok=ok, difference=diff))
        print(f"[{n}/{len(todo)}] {c}  {'agrees' if ok else 'DIFFERS'}  "
              + "  ".join(f"{k} {diff[k]:+.2e}" for k in TOL) + f"  ({time.time() - t0:.0f} s)", flush=True)

    worst = {k: max((abs(r["difference"][k]) for r in rows), default=0.0) for k in TOL}
    bad = [r["condition"] for r in rows if not r["ok"]]
    report = dict(records=str(Path(a.records).name), conditions_in_file=len(order), conditions_checked=len(rows),
                  conditions_that_differ=len(bad), differing=bad, largest_absolute_difference=worst, tolerance=TOL,
                  cells_of_one_condition_that_disagree_among_themselves=inconsistent,
                  device="cpu", chunk=a.chunk, torch=torch.__version__, rows=rows)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"\nchecked {len(rows)} of {len(order)} conditions; {len(bad)} differ; largest differences: "
          + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
