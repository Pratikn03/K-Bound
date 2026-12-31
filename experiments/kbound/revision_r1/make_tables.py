#!/usr/bin/env python3
"""Write the LaTeX tables for the additional analyses from results/*.json."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
load = lambda n: json.loads((HERE / "results" / n).read_text())  # noqa: E731
NAME = dict(tent="Tent", eata="EATA", sar="SAR")


def write(name, spec, head, rows):
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    (OUT / name).write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")


# 1. coverage factorial
E1 = load("e1_coverage_factorial.json")["rows"]
rows = []
for c in NAME:
    for p in ("primary", "shared"):
        for g in "AB":
            cols = []
            for h in ("cell", "group", "family"):
                v = [100 * r["inclusion"] for r in E1 if (r["candidate"], r["pipeline"], r["holdout"], r["gbrt"]) == (c, p, h, g)]
                star = r"$^{\dagger}$" if (p, h, g) in (("primary", "cell", "A"), ("shared", "family", "B")) else ""
                cols.append(f"{np.mean(v):.1f} [{min(v):.1f}, {max(v):.1f}]{star}")
            rows.append(f"{NAME[c]} & {'Per seed' if p == 'primary' else 'Pooled seeds'} & {'250 trees, 0.8' if g == 'A' else '100 trees, 1.0'} & " + " & ".join(cols))
    if c != "sar":
        rows.append(r"\midrule")
write("tab_e1.tex", "lllrrr", r"Candidate & Fitting pipeline & Regressor & Random cells & Semantic groups & Corruption types", rows)

# 2. fixed margin
E2 = load("e2_fixed_margin.json")["panels"]
rows = []
for key, lab in ([("cifar10c/tent published cells", "CIFAR-10-C Tent")] + [(f"cifar10c/{c} cell-held-out replay", f"CIFAR-10-C {NAME[c]}") for c in ("eata", "sar")]
                 + [(f"imagenetc/{c} canonical replay", f"ImageNet-C {NAME[c]}") for c in NAME]):
    t = E2[key]
    f = lambda s: f"{s['adapt']}/{s['freeze']}/{s['abstain']} & {s['false_adapt']} & {s['false_freeze']} & {100 * s['regret']:.3f}"  # noqa: E731
    rows.append(f"{lab} & {t['n']} & {t['median_radius']:.3f} & {f(t['kga'])} & {f(t['margins']['0.02'])}")
write("tab_e2.tex", "lrrrrrrrrrr", r" & & & \multicolumn{4}{c}{KGA calibrated radius} & \multicolumn{4}{c}{Constant margin $\pm 0.02$} \\"
      "\n\\cmidrule(lr){4-7}\\cmidrule(lr){8-11}\n" r"Panel & $n$ & Median $\varepsilon$ & A/F/U & false A & false F & Regret & A/F/U & false A & false F & Regret", rows)

# 3. CCT
E3 = load("e3_cct20_calibration.json")
lab = ["Maximum over checkpoints (locked)", "Mean over checkpoints (post hoc)", "45 cells pooled (post hoc)"]
write("tab_e3.tex", "lrrrrr", r"Residual aggregation & $\varepsilon$ & Width & Cells covered & Locations fully covered & A/F/U",
      [f"{l} & {v['radius']:.4f} & {v['width']:.4f} & {v['cells_covered']}/45 ({100 * v['cell_inclusion']:.1f}\\%) & {v['locations_all_covered']}/9 & {v['adapt']}/{v['freeze']}/{v['abstain']}"
       for l, v in zip(lab, E3["aggregation"].values(), strict=False)])

# 4. small benefits
E4 = load("e4_small_benefit.json")["rows"]
rows = []
for d in (.01, .02, .05, .1, .2, .4, .6):
    p, c, q = (next(r for r in E4 if r["design"] == "A" and r["n_cal"] == 39 and r["m"] == 512 and r["magnitude"] == d and r["rule"] == u) for u in ("point", "cell", "population"))
    rows.append(f"{d:.2f} & {p['wrong']:.3f} & {100 * p['harm']:.2f} & {100 * p['regret']:.2f} & {c['wrong']:.3f} & {c['abstain']:.3f} & {100 * c['regret']:.2f} & {q['wrong']:.3f} & {q['abstain']:.3f} & {100 * q['regret']:.2f}")
write("tab_e4.tex", "rrrrrrrrrr", r" & \multicolumn{3}{c}{Point rule} & \multicolumn{3}{c}{Cell interval} & \multicolumn{3}{c}{Population interval} \\"
      "\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n" r"$|\Delta|$ & Wrong & Harm & Regret & Wrong & Abstain & Regret & Wrong & Abstain & Regret", rows)

# 5. sampled frontier, synthetic
E5 = load("e5_sampled_frontier.json")
rows = []
for b, g, M in ((.05, -.05, .08), (.05, -.05, .15), (.10, -.10, .08), (.10, -.10, .15), (.10, -.10, .25), (.05, -.10, .08), (.10, -.20, .15)):
    q = [r for r in E5["synthetic"] if (r["beta"], r["gamma"], r["M"]) == (b, g, M)]
    rows.append(f"{b:.2f} & ${g:.2f}$ & {'yes' if q[0]['honest'] else 'no'} & {M:.2f} & ${q[0]['benefit']:+.3f}$ & " + " & ".join(f"{r['adapt']:.3f}" for r in q))
    if (b, g, M) == (.10, -.10, .25):
        rows.append(r"\midrule")
write("tab_e5.tex", "rrcrrrrr", r" & & & & & \multicolumn{3}{c}{$\PP(\ADAPT)$ at $m$ target inputs} \\" "\n\\cmidrule(lr){6-8}\n"
      r"Declared $\beta$ & True $\gamma$ & $|\gamma|\le\beta$ & $M$ & $\Delta$ & 500 & 2{,}000 & 10{,}000", rows)

for rule in ("point", "cell", "population"):
    for d in (.01, .02, .05, .1, .2):
        v = [r["wrong"] for r in E4 if r["design"] == "A" and r["rule"] == rule and r["magnitude"] == d]
        print(rule, d, f"wrong {min(v):.3f}-{max(v):.3f}")
print("cell inclusion", min(r["cell_inclusion"] for r in E4 if "cell_inclusion" in r), max(r["cell_inclusion"] for r in E4 if "cell_inclusion" in r))

# 6. beta sweep
E6 = load("e6_beta_sweep.json")
write("tab_e6.tex", "rrrrrrr", r" & & \multicolumn{3}{c}{Margin rule $|\Mhat| > \beta$} & \multicolumn{2}{c}{Sampled gate} \\" "\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\n"
      r"$\beta$ & $|\hat\gamma| \le \beta$ (\%) & \ADAPT{} (\%) & \FREEZE{} (\%) & Wrong, of commits (\%) & Commit (\%) & Wrong (\%)",
      [f"{s['beta']:.2f} & {100 * s['holds']:.1f} & {100 * s['margin_rule']['adapt']:.1f} & {100 * s['margin_rule']['freeze']:.1f} & "
       + (f"{100 * s['margin_rule']['wrong_given_commit']:.1f}" if s["margin_rule"]["commit"] else "--")
       + f" & {100 * s['sampled_gate']['commit']:.1f} & {100 * s['sampled_gate']['wrong']:.1f}" for s in E6["sweep"]])

# 7. frontier vs KGA
E7 = load("e7_frontier_vs_kga.json")["rows"]
lab = ["Both hold, $g = 0.05$", "Both hold, $g = 0.10$", "Both hold, $g = 0.20$", r"Residual grows to 0.15; $\beta = 0.05$ and calibration stale",
       r"Residual grows to 0.15; $\beta = 0.15$, calibration stale"]
write("tab_e7.tex", "L{5.6cm}rrrrrrr", r" & \multicolumn{2}{c}{Frontier gate} & \multicolumn{3}{c}{KGA} & Point & \\" "\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\n"
      r"Scenario & Commit & Wrong & Commit & Wrong & Inclusion & Wrong & Same action",
      [f"{l} & {100 * (1 - r['frontier']['abstain']):.1f} & {100 * r['frontier']['wrong']:.2f} & {100 * (1 - r['kga']['abstain']):.1f} & {100 * r['kga']['wrong']:.2f} & "
       f"{100 * r['kga_inclusion']:.1f} & {100 * r['point']['wrong']:.1f} & {100 * r['same_action']:.1f}" for l, r in zip(lab, E7, strict=True)])

# 8. held-out families
E8 = load("e8_heldout_family_reliability.json")["candidates"]
rows = []
for c in NAME:
    for e, v in E8[c]["by_family"].items():
        ci = v["inclusion"]["ci95"]
        rows.append(f"{NAME[c]} & {e.replace('_', ' ')} & {100 * v['inclusion']['value']:.1f} [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}] & {v['mae']:.4f} & {v['mean_radius']:.4f} & "
                    f"{v['adapt']}/{v['freeze']} & {v['false_adapt']} & {v['false_freeze']}")
    if c != "sar":
        rows.append(r"\midrule")
write("tab_e8.tex", "llrrrrrr", r"Candidate & Held-out type & Inclusion (\%) [95\% interval] & MAE & Mean $\varepsilon$ & A/F & false A & false F", rows)

# 9. matched exposure and cost
E9 = load("e9_matched_exposure_cost.json")["panels"]
rows = []
for key, l in ([(f"cifar10c/{c}/cell", f"CIFAR-10-C {NAME[c]}") for c in NAME] + [(f"cifar10c/{c}/family", f"CIFAR-10-C {NAME[c]}, held-out type") for c in NAME]
               + [(f"imagenetc/{c}/cell", f"ImageNet-C {NAME[c]}") for c in NAME]):
    t = E9[key]
    L = lambda r, lam: f"{100 * t[r]['loss'][str(lam)]:.2f}"  # noqa: E731
    rows.append(f"{l} & {t['k']} & {t['kga']['false_adapt']} & {t['point_top_k']['false_adapt']} & {L('kga', 1)} & {L('point_top_k', 1)} & "
                f"{t['point']['adapt']} & {t['point']['false_adapt']} & {L('point', 1)} & {L('point', 5)} & {L('point', 20)} & {L('kga', 5)} & {L('kga', 20)} & {t['break_even_lambda_point_vs_kga']:.1f}")
    if key in ("cifar10c/sar/cell", "cifar10c/sar/family"):
        rows.append(r"\midrule")
write("tab_e9.tex", "lrrrrrrrrrrrrr", r" & \multicolumn{5}{c}{Equal exposure ($k$ \ADAPT{} decisions)} & \multicolumn{5}{c}{Unrestricted point rule} & \multicolumn{2}{c}{KGA loss} & \\"
      "\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\\cmidrule(lr){12-13}\n"
      r"Panel & $k$ & \shortstack{KGA\\false A} & \shortstack{Top-$k$\\false A} & \shortstack{KGA\\regret} & \shortstack{Top-$k$\\regret} & A & false A & $\lambda{=}1$ & $\lambda{=}5$ & $\lambda{=}20$ & $\lambda{=}5$ & $\lambda{=}20$ & $\lambda^{*}$", rows)

# 10. natural shift, held-out
E10 = load("e10_natural_heldout.json")
row = lambda l, s: (f"{l} & {s['n']} & {s['helpful']}/{s['harmful']} & {s['adapt']}/{s['freeze']}/{s['abstain']} & {s['false_adapt']} & {s['false_freeze']} & {100 * s['inclusion']:.1f} & "  # noqa: E731
                    f"{100 * s['regret_kga']:.2f} & {100 * s['regret_adapt']:.2f} & {100 * s['regret_freeze']:.2f} & {100 * s['regret_fixed']:.2f}")
HEAD = r"& $n$ & $+/-$ & A/F/U & false A & false F & Inclusion (\%) & KGA & Adapt & Freeze & Fixed"
PRE = r" & & & & & & & \multicolumn{4}{c}{Regret (pp)} \\" "\n\\cmidrule(lr){8-11}\n"
oh = E10["officehome_validation_to_test"]
write("tab_e10a.tex", "lrrrrrrrrrr", PRE + "Candidate " + HEAD,
      [row(c.replace("_", " "), s) for c, s in oh["by_candidate"].items()] + [r"\midrule", row("All 14 candidates", oh["pooled"])])
rows = [row("Office-Home, held-out domain (14 candidates)", E10["officehome_heldout_domain"]["pooled"]), r"\midrule"]
G = dict(id_val="training hospitals", val="validation hospital", test="test hospital")
for c in NAME:
    v = E10["camelyon17_heldout_hospital_group"][c]
    rows += [row(f"Camelyon17 {NAME[c]}, {G[h]}", v["by_group"][h]) for h in G] + [row(f"Camelyon17 {NAME[c]}, all", v["all"])]
    if c != "sar":
        rows.append(r"\midrule")
write("tab_e10b.tex", "lrrrrrrrrrr", PRE + "Held-out unit " + HEAD, rows)

# 11. frontier rule on the real grid
E11 = load("e11_frontier_real_grid.json")["candidates"]
rows = []
for c in NAME:
    o = E11[c]
    k = o["kga"]
    for r in o["rules"]:
        if r["beta"] in ("declared", "0.00", "0.05", "0.10", "0.20"):
            f = r["frontier"]
            lab = (f"declared ({o['declared_beta_range'][0]:.2f}--{o['declared_beta_range'][1]:.2f})" if r["beta"] == "declared" else r["beta"])
            rows.append(f"{NAME[c]} & Accuracy-scale rule, $\\beta^{{\\mathrm{{b}}}}$ = {lab} & {100 * r['holds']:.1f} & {f['adapt']}/{f['freeze']}/{f['abstain']} & {f['false_adapt']} & {f['false_freeze']} & {100 * f['regret']:.2f} & {100 * r['same_action']:.1f}")
    rows.append(f"{NAME[c]} & KGA, held-out type & -- & {k['adapt']}/{k['freeze']}/{k['abstain']} & {k['false_adapt']} & {k['false_freeze']} & {100 * k['regret']:.2f} & --")
    if c != "sar":
        rows.append(r"\midrule")
write("tab_e11.tex", "llrrrrrr", r"Candidate & Rule & $|\gamma^{\mathrm{b}}| \le \beta^{\mathrm{b}}$ (\%) & A/F/U & false A & false F & Regret (pp) & Same action as KGA (\%)", rows)

# 12. held-out checkpoint
E12 = load("e12_heldout_checkpoint.json")
r12 = lambda l, s: (f"{l} & {s['n']} & {s['helpful']}/{s['harmful']} & {s['adapt']}/{s['freeze']}/{s['abstain']} & {s['false_adapt']} & {s['false_freeze']} & {100 * s['inclusion']:.1f} & "  # noqa: E731
                    f"{100 * s['regret_kga']:.2f} & {100 * s['regret_adapt']:.2f} & {100 * s['regret_freeze']:.2f}")
p12 = E12["primary"]
write("tab_e12.tex", "lrrrrrrrrr", r" & & & & & & & \multicolumn{3}{c}{Regret (pp)} \\" "\n\\cmidrule(lr){8-10}\n"
      r"Scored checkpoint & $n$ & $+/-$ & A/F/U & false A & false F & Inclusion (\%) & KGA & Adapt & Freeze",
      [r12(n.replace("Model 0 (Canonical)", "Model 0").replace(" (Independent)", ""), s) for n, s in p12.items() if n != "all"]
      + [r"\midrule", r12("All, primary assignment", p12["all"]), r12("All, development roles swapped", E12["swapped"]["all"])])
