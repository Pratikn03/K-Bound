#!/usr/bin/env python3
"""Gradient check before the Office-Home re-run: CPU against the Apple GPU, with the same hook as run_correct.py.
Usage: python -B guard_officehome.py REPO  (exit code 1 if any adapted tensor differs by more than 2% or is not finite)"""
import json, math, os, sys
import torch
R = os.path.abspath(sys.argv[1])
sys.path[:0] = [os.path.join(R, "experiments/kbound/officehome"), os.path.join(R, "experiments/kbound/wilds"), R]
sys.argv = [sys.argv[0]]
import tta_methods as T
import oh_data
import run_officehome_kbound as RO
import run_correct
from PIL import Image
ckpt = os.path.join(R, "experiments/kbound/results/officehome_f0/f0_resnet50_rw_seed0.pt")
splits = json.load(open(os.path.join(R, "experiments/kbound/results/officehome_kbound/splits.json")))
paths = []
def walk(x):
    if isinstance(x, dict):
        for v in x.values(): walk(v)
    elif isinstance(x, list):
        for v in x: walk(v)
    elif isinstance(x, str) and x.lower().endswith(".jpg"): paths.append(x)
walk(splits["splits"])
paths = sorted(set(paths))
tf = oh_data.eval_transform()
worst_all = 0.0
for n in (8, 16, 64):
    pick = paths[:: max(1, len(paths) // n)][:n]
    x = torch.stack([tf(Image.open(p).convert("RGB")) for p in pick])
    def grads(dev):
        base = RO.load_f0(ckpt, torch.device(dev))
        m, ps, _ = T._clone_for_tta(base)
        m.register_forward_pre_hook(run_correct._pre)
        out = m(x.to(dev))
        p = out.softmax(1)
        (-(p * (p + 1e-9).log()).sum(1)).mean().backward()
        return [q.grad.detach().cpu().double() for q in ps]
    c, g = grads("cpu"), grads("mps")
    rel = [float((a - b).norm() / (b.norm() + 1e-30)) for a, b in zip(g, c)]
    bad = [v for v in rel if not (math.isfinite(v) and v <= 0.02)]
    print(f"batch {n}: {len(rel)} adapted tensors, largest relative difference {max(rel):.4%}, over 2%: {len(bad)}", flush=True)
    worst_all = max(worst_all, max(rel)) if not bad else float("inf")
print("GUARD PASSED" if math.isfinite(worst_all) else "GUARD FAILED", flush=True)
sys.exit(0 if math.isfinite(worst_all) else 1)
