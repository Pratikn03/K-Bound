"""make_tables.py -- render the markdown/LaTeX tables for
THEORY_BETA_ESTIMABLE.md and theory_beta_estimable.tex from the raw JSON.

No numbers are typed by hand anywhere downstream of this file.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["RAND", "LOSO", "LOPROT", "LOBATCH", "LOMO", "LOCO", "LOSTR", "LOSEV"]
AXIS = {
    "RAND": "nothing (positive control)",
    "LOSO": "fitting seed",
    "LOPROT": "batch class-balance protocol",
    "LOBATCH": "batch size",
    "LOMO": "adaptation method",
    "LOCO": "corruption family",
    "LOSTR": "adaptation strength",
    "LOSEV": "corruption severity",
}

b = json.load(open(os.path.join(HERE, "episode_beta_results.json")))
s, rows, ks = b["summary"], b["rows"], b["k_sweep"]
out = []

out.append("### Table 1 -- coverage of the episode-conformal budget, alpha = 0.10 "
           "(null = 0.900)\n")
for ds in ("cifar10c", "imagenetc"):
    for est in ("M_atc4", "M_gbm"):
        keys = [f"{ds}|{est}|{f}" for f in ORDER if f"{ds}|{est}|{f}" in s]
        if not keys:
            continue
        out.append(f"\n**{ds} / {est}**\n")
        out.append("| axis perturbed | n_dep | coverage | 95% CI | beta_hat | "
                   "infl_med | infl_max | yield | FA_u | FA_c | cov_weighted | "
                   "yield_weighted | sep_AUC |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for f in ORDER:
            k = f"{ds}|{est}|{f}"
            if k not in s:
                continue
            v = s[k]
            out.append(
                f"| `{f}` ({AXIS[f]}) | {v['n_dep_total']} | "
                f"**{v['coverage_pooled']:.3f}** | "
                f"[{v['coverage_pooled_ci'][0]:.3f}, {v['coverage_pooled_ci'][1]:.3f}] | "
                f"{v['beta_conformal_mean']:.4f} | {v['inflation_median']:.2f} | "
                f"{v['inflation_max']:.2f} | {v['yield_mean']:.3f} | "
                f"{v['FA_u_mean']:.4f} | {v['FA_c_mean']:.4f} | "
                f"{v['coverage_weighted_mean']:.3f} | "
                f"{v['yield_weighted_mean']:.3f} | {v['weight_auc_mean']:.3f} |")

out.append("\n### Table 2 -- K-sweep (cifar10c / M_gbm): the 1/alpha episode floor\n")
out.append("| K | feasible fraction | mean coverage | sd | mean beta_hat |")
out.append("|---:|---:|---:|---:|---:|")
for r in ks:
    bm = "inf" if not np.isfinite(r["beta_mean"]) else f"{r['beta_mean']:.4f}"
    out.append(f"| {r['K']} | {r['frac_feasible']:.2f} | "
               f"{r['coverage_mean']:.3f} | {r['coverage_sd']:.3f} | {bm} |")
out.append(f"\nFeasibility floor 1/alpha - 1 = {ks[0]['floor_K_needed']}.")

# label-free tripwire
w = np.array([r["weight_auc"] for r in rows])
c = np.array([r["coverage"] for r in rows])
ok = np.isfinite(w) & np.isfinite(c)
pr, pp = pearsonr(w[ok], c[ok])
sr, sp = spearmanr(w[ok], c[ok])
tw = {"n": int(ok.sum()), "pearson_r": float(pr), "pearson_p": float(pp),
      "spearman_rho": float(sr), "spearman_p": float(sp), "thresholds": []}
out.append("\n### Table 3 -- label-free episode-separability screen\n")
out.append(f"Per-split correlation between the label-free separability AUC "
           f"(history vs deployment, evidence Z only) and realised coverage: "
           f"Pearson r = {pr:.3f} (p = {pp:.2g}), Spearman rho = {sr:.3f} "
           f"(p = {sp:.2g}), n = {int(ok.sum())} splits.\n")
out.append("| screen | n splits | mean coverage | frac with coverage < 0.85 |")
out.append("|---|---:|---:|---:|")
for t in (0.60, 0.70, 0.80, 0.90):
    m = w[ok] >= t
    for lab, sel in ((f"sep_AUC >= {t:.2f}", m), (f"sep_AUC <  {t:.2f}", ~m)):
        out.append(f"| {lab} | {int(sel.sum())} | {c[ok][sel].mean():.3f} | "
                   f"{(c[ok][sel] < 0.85).mean():.3f} |")
    tw["thresholds"].append(dict(
        t=t, n_hi=int(m.sum()), cov_hi=float(c[ok][m].mean()),
        fail_hi=float((c[ok][m] < 0.85).mean()), n_lo=int((~m).sum()),
        cov_lo=float(c[ok][~m].mean()), fail_lo=float((c[ok][~m] < 0.85).mean())))

# RAND separability null check
rand = np.array([r["weight_auc"] for r in rows if r["family"] == "RAND"])
out.append(f"\nSeparability AUC on the exchangeable `RAND` control: "
           f"{rand.mean():.3f} (sd {rand.std():.3f}, n = {len(rand)}); the null is 0.5.")
tw["rand_sep_auc_mean"] = float(rand.mean())
tw["rand_sep_auc_sd"] = float(rand.std())

with open(os.path.join(HERE, "tables.md"), "w") as fh:
    fh.write("\n".join(out) + "\n")
with open(os.path.join(HERE, "tripwire_results.json"), "w") as fh:
    json.dump(tw, fh, indent=1)
print("\n".join(out))
print("\nwrote tables.md, tripwire_results.json")
