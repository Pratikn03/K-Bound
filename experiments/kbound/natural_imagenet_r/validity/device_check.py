#!/usr/bin/env python3
"""Device check on development conditions: does the Apple GPU give the same pool outputs as the CPU?

For each chosen development condition this script does what gen_cells.py does (same stream, same pool, same
adapters and learning rates, same gradient guard). It then runs the same models on the same pool on the CPU:
the frozen model, the model with re-estimated statistics only, and each adapted model. For every such pass
it reports the largest difference between the two sets of logits, the number of images whose logits differ by
more than the tolerance, the number of images whose predicted class differs, and the difference in accuracy.

It also writes one record per cell in the layout of gen_cells.py, so that compare_rerun.py can compare the
cells with the saved development records.

It uses the development types only (plan "pilot" of gen_cells.py) and opens no record file.

Usage (every path is an argument):
  python -I device_check.py --gen-cells FILE --cache DIR --kept FILE --classes FILE --weights FILE \
         --out-report FILE --out-records FILE [--variant S2] [--threads 6]
"""
import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch
import torchvision

TOL = 1e-2      # relative to the largest absolute logit of the pass (at least 1)
CHUNK = 100     # CPU, evaluation mode only; passes that use batch statistics take the 400 images at once


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def compare(l_gpu, l_cpu, y):
    l_gpu = l_gpu.detach().cpu().double()
    l_cpu = l_cpu.detach().double()
    per_image = (l_gpu - l_cpu).abs().max(1).values
    scale = max(1.0, float(l_cpu.abs().max()))
    acc_gpu = (l_gpu.argmax(1) == y).double().mean().item()
    acc_cpu = (l_cpu.argmax(1) == y).double().mean().item()
    return dict(largest_logit_difference=float(per_image.max()), logit_scale=scale,
                images_over_tolerance=int((per_image > TOL * scale).sum()),
                images_with_other_class=int((l_gpu.argmax(1) != l_cpu.argmax(1)).sum()),
                accuracy_difference_in_images=round((acc_gpu - acc_cpu) * len(y)),
                finite=bool(torch.isfinite(l_gpu).all() and torch.isfinite(l_cpu).all()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-cells", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--kept", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--out-records", required=True)
    ap.add_argument("--variant", default="S2", choices=["S1", "S2"])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    gc = load(a.gen_cells, "gen_cells_for_check")
    g = gc.load_generator()
    cache = Path(a.cache)
    kept = json.loads(Path(a.kept).read_text())["images"]
    index = [c["imagenet_index"] for c in json.loads(Path(a.classes).read_text())["class_index"]]

    device, cpu = torch.device("mps"), torch.device("cpu")
    mean = torch.tensor(gc.MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(gc.STD, device=device).view(1, 3, 1, 1)
    base_state = torch.load(a.weights, map_location="cpu", weights_only=True)
    base = torchvision.models.resnet50(weights=None)
    base.load_state_dict(base_state, strict=True)
    model = gc.Masked(base, index).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_cpu = torchvision.models.resnet50(weights=None)
    base_cpu.load_state_dict(base_state, strict=True)
    model_cpu = gc.Masked(base_cpu, index).eval()
    for p in model_cpu.parameters():
        p.requires_grad_(False)

    probe = gc.TypeImages(cache, gc.DEVELOPMENT[0], kept)
    guards = [gc.gradient_guard(g, base_state, index, probe.tensor(np.arange(n), cpu, mean.cpu(), std.cpu()))
              for n in gc.BATCHES]
    print("gradient guard passed:", json.dumps(guards), flush=True)
    del probe

    # One condition for each development type and composition, mild and aggressive in turn (5 mild, 4 aggressive).
    plan = gc.plan_conditions("pilot")
    assert len(plan) == 18 and all(q[0] in gc.DEVELOPMENT for q in plan)
    todo = [plan[2 * i + (i % 2)] for i in range(9)]
    if a.limit:
        todo = todo[: a.limit]

    passes, t_start = [], time.time()
    with open(a.out_records, "w") as sink:
        for number, (t, b, comp, strength, rep) in enumerate(todo, 1):
            assert t in gc.DEVELOPMENT
            name = gc.condition_name(t, b, comp, strength, rep)
            variant, steps, lr = ("shared", gc.MILD["steps"], gc.MILD["lr"]) if strength == "mild" else \
                                 (a.variant, gc.AGGRESSIVE_STEPS, gc.AGGRESSIVE_LR[a.variant])
            images = gc.TypeImages(cache, t, kept)
            stream_idx, pool_idx, dominant = gc.build_condition(images, b, comp, name)
            xs = images.tensor(stream_idx, device, mean, std)
            stream = [xs[i * b:(i + 1) * b].clone().contiguous().requires_grad_(True) for i in range(gc.STREAM_BATCHES)]
            xp = images.tensor(pool_idx, device, mean, std)
            yp = torch.from_numpy(images.labels[pool_idx])
            with torch.no_grad():
                model.eval()
                l0 = model(xp)
                bn_only, _, _ = g._clone_for_tta(model)
                bn_only.train()
                lb = bn_only(xp)
            gpu = {"frozen": l0.detach().cpu(), "statistics_only": lb.detach().cpu()}
            adapted_cpu, norms = {}, {}
            del bn_only, lb
            for method in gc.METHODS:
                if method == "tent":
                    adapted, upd = g.TTA_METHODS[method](model, stream, steps=steps, lr=lr)
                else:
                    adapted, upd = g.TTA_METHODS[method](model, stream, steps=steps, lr=lr, num_classes=gc.K)
                with torch.no_grad():
                    adapted.train()
                    la = adapted(xp)
                gpu[method] = la.detach().cpu()
                norms[method] = upd
                adapted_cpu[method] = copy.deepcopy(adapted).to(cpu)
                del adapted, la
            l0_gpu = l0
            # records in the layout of gen_cells.py, from the GPU logits (as gen_cells.py does)
            pred0 = gpu["frozen"].argmax(1)
            a0 = (pred0 == yp).float().mean().item()
            a_bn = (gpu["statistics_only"].argmax(1) == yp).float().mean().item()
            for method in gc.METHODS:
                preda = gpu[method].argmax(1)
                aa = (preda == yp).float().mean().item()
                z = gc.features_from_logits(l0_gpu, gpu[method].to(device), norms[method])
                sink.write(json.dumps(dict(benchmark="imagenet_r", method=method, group=t, batch=b, composition=comp,
                                           strength=strength, replicate=rep, condition=name, variant=variant,
                                           B=aa - a0, a0=a0, a_adapted=aa, a_bn=a_bn,
                                           n10=int(((preda == yp) & (pred0 != yp)).sum()),
                                           n01=int(((pred0 == yp) & (preda != yp)).sum()),
                                           Z=z, Z_names=list(g.EVIDENCE_NAMES),
                                           stream_ids=[images.ids[i] for i in stream_idx.tolist()],
                                           pool_ids=[images.ids[i] for i in pool_idx.tolist()],
                                           steps=steps, lr=lr)) + "\n")
            sink.flush()
            del xs, stream, xp, l0, l0_gpu
            torch.mps.empty_cache()

            # the same passes on the CPU
            xp_cpu = images.tensor(pool_idx, cpu, mean.cpu(), std.cpu())
            with torch.no_grad():
                model_cpu.eval()
                c0 = torch.cat([model_cpu(xp_cpu[i:i + CHUNK]) for i in range(0, len(xp_cpu), CHUNK)])
                b_cpu, _, _ = g._clone_for_tta(model_cpu)
                b_cpu.train()
                cb = b_cpu(xp_cpu)
                del b_cpu
                results = {"frozen": compare(gpu["frozen"], c0, yp), "statistics_only": compare(gpu["statistics_only"], cb, yp)}
                for method in gc.METHODS:
                    m = adapted_cpu.pop(method)
                    m.train()
                    results[method] = compare(gpu[method], m(xp_cpu), yp)
                    del m
            for which, r in results.items():
                passes.append(dict(condition=name, variant=variant, model=which, **r))
            worst = max(results.values(), key=lambda r: r["largest_logit_difference"] / r["logit_scale"])
            print(f"[{number}/{len(todo)}] {name}  largest relative logit difference "
                  f"{worst['largest_logit_difference'] / worst['logit_scale']:.2e}  images over tolerance "
                  f"{sum(r['images_over_tolerance'] for r in results.values())}  images with other class "
                  f"{[r['images_with_other_class'] for r in results.values()]}  ({time.time() - t_start:.0f} s)", flush=True)
            del xp_cpu, gpu

    bad = [p for p in passes if p["images_over_tolerance"] or not p["finite"]]
    report = dict(conditions=len(todo), passes=len(passes), passes_with_an_image_over_tolerance=len(bad),
                  tolerance_relative=TOL, largest_relative_logit_difference=max(p["largest_logit_difference"] / p["logit_scale"] for p in passes),
                  largest_number_of_images_with_other_class=max(p["images_with_other_class"] for p in passes),
                  largest_accuracy_difference_in_images=max(abs(p["accuracy_difference_in_images"]) for p in passes),
                  gradient_guard=guards, torch=torch.__version__, variant=a.variant, rows=passes)
    Path(a.out_report).write_text(json.dumps(report, indent=1))
    print(f"\n{len(passes)} passes on {len(todo)} conditions; {len(bad)} with an image over the tolerance; "
          f"largest relative logit difference {report['largest_relative_logit_difference']:.2e}; "
          f"most images with another class in one pass {report['largest_number_of_images_with_other_class']}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
