"""Plotted points of main Figure 5 and of supplementary Figure S2, read from the result files of a tree. No script of the paper writes these two figures; their points are typed in the LaTeX.
  python fig_coordinates.py TREE            print the points of both figures
Inputs: experiments/kbound/results/stress_grid_multiseed_v1/seed0/decisive_tta_results.json (Figure 5: Tent, stream seed 0)
        experiments/kbound/revision_r1/results/e8_heldout_family_reliability.json (Figure S2, the data of Table S41)"""
import json, sys
from decimal import Decimal, ROUND_HALF_EVEN
T = sys.argv[1] + "/experiments/kbound/"; L = lambda f: json.load(open(T + f))
r = lambda x, d: str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-d), ROUND_HALF_EVEN))
print("Figure 5"); c = L("results/stress_grid_multiseed_v1/seed0/decisive_tta_results.json")["benchmarks"]["cifar10c"]["methods"]["tent"]["metrics"]["pareto"]["curve"]
for k, n in (("always_adapt", "always-adapt"), ("always_freeze", "always-freeze"), ("K_Bound", "KGA")): print(n, " ".join(f"({p['p_harmful']},{r(p[k], 5)})" for p in c))
print("Figure S2"); e = L("revision_r1/results/e8_heldout_family_reliability.json")["candidates"]
for j, m in enumerate(("tent", "eata", "sar")):
    f = e[m]["by_family"]; out = []
    for i, t in enumerate(("contrast", "defocus_blur", "fog", "gaussian_noise", "jpeg_compression", "pixelate"), 1):
        q = f[t]["inclusion"]; v, (lo, hi) = 100 * q["value"], (100 * z for z in q["ci95"]); out.append(f"({i + .18 * (j - 1):.2f},{v:.1f}) +- (0,{hi - v:.1f}) -= (0,{v - lo:.1f})")
    print(m, " ".join(out))
