"""Compute for one decision next to the outcome, for every rule of the CIFAR-100-C run. Written on 30 December 2026, AFTER the
results were read. A description; it belongs to no verdict of PLAN.md.

Times are those the run stored on its own machine: `seconds` of every cell (adaptation, prediction of the pool with the adapted model,
the 11 features), the measured speed of one pass, the measured time of one AETTA estimate. Outcomes are read from analysis.json
(design D1: corruption types represented in calibration), summed over Tent, EATA and SAR.

    python3 cost_outcome_table.py RESULTS_ZIP ANALYSIS_JSON OUT_FOLDER
"""
import json
import statistics
import sys
import zipfile
from pathlib import Path

MODELS = {"resnet18_s201": "ResNet-18", "vgg16bn_s202": "VGG-16"}
CANDS = ("tent", "eata", "sar")
POOL = 2000


def times(zip_path):
    z = zipfile.ZipFile(zip_path)
    cell, block, poem, timing = {}, {}, {}, {}
    for name in z.namelist():
        part = name.split("/")
        if len(part) == 4 and part[0] == "records" and part[3] == "cells.jsonl":
            for line in z.read(name).decode().splitlines():
                r = json.loads(line)
                c = r["condition"].split("|")
                cell.setdefault((r["model"], r["method"]), []).append(r["seconds"])
                block.setdefault((r["model"], r["method"]), {}).setdefault((r["stream_seed"], c[0], c[1]), []).append(r["seconds"])
        elif len(part) == 5 and part[:2] == ["extras", "poem_grid"]:
            for line in z.read(name).decode().splitlines():
                r = json.loads(line)
                if r["method"] == "poem" and r["condition"].split("|")[2] == "large_iid":
                    poem.setdefault(r["model"], []).append(r["seconds"])
        elif name.endswith("reports/timing.json"):
            timing.update(json.loads(z.read(name)))
    out = {}
    for m in MODELS:
        frozen = POOL / timing[m]["images_per_second"]
        one = statistics.mean(statistics.median(cell[m, c]) for c in CANDS)
        blk = statistics.mean(statistics.median(sum(v) for v in block[m, c].values() if len(v) == 32) for c in CANDS)
        out[m] = dict(frozen=frozen, cell=one, aetta=one + 2 * timing[m]["aetta_seconds"], aline=blk + 11 * frozen,
                      morpheus_before=2 * frozen, poem=statistics.median(poem[m]), aetta_estimate=timing[m]["aetta_seconds"],
                      blocks=min(len(block[m, c]) for c in CANDS))
    return out


def outcomes(analysis):
    R = json.load(open(analysis))["model_results"]
    out = {}
    for m in MODELS:
        g, meth = R[m]["gate"], R[m]["methods"]["main"]
        tot = lambda f: (sum(f(c)["false_adapt"] for c in CANDS), statistics.mean(f(c)["regret_pp"] for c in CANDS))  # noqa: E731
        d1 = lambda c: g[c]["designs"]["D1"]  # noqa: E731
        opp = lambda n: (lambda c: g[c]["simpler_rules"]["D1"]["opponents"][n])  # noqa: E731
        pub = lambda n, rule="cal-few (b)": (lambda c: meth[c][n][rule])  # noqa: E731
        names = list(g["tent"]["simpler_rules"]["D1"]["opponents"])
        find = lambda *words: next(n for n in names if all(w in n for w in words))  # noqa: E731
        o = {"KGA": tot(d1), "Always adapt": tot(lambda c: d1(c)["rules"]["always_adapt"]), "Always freeze": tot(lambda c: d1(c)["rules"]["always_freeze"]),
             "Point rule": tot(lambda c: d1(c)["rules"]["point_rule"]),
             "Margin tuned for regret": tot(opp(find("tuned margin, regret"))) if any(n == "tuned margin, regret" for n in names) else tot(opp(names[0])),
             "Margin tuned for few false adaptations": tot(opp("tuned margin, few false ADAPT")),
             "Constant margin, 5 points": tot(opp("constant margin, 5 points"))}
        for n in meth["tent"]:
            o[n] = tot(pub(n))
        out[m] = o
    return out


def main(zip_path, analysis, folder):
    T, O = times(zip_path), outcomes(analysis)
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / "cost_outcome.json").write_text(json.dumps(dict(times=T, outcomes=O), indent=1) + "\n")
    M1, M2 = list(MODELS)
    GROUPS = [
        ("One pass of the frozen model", lambda t: t["frozen"], False, ["Always freeze"]),
        ("One cell: adaptation, prediction of the pool, features", lambda t: t["cell"], False,
         ["KGA", "Point rule", "Margin tuned for regret", "Margin tuned for few false adaptations", "Constant margin, 5 points",
          "COT, fitted temperature", "Nuclear norm, temperature 0.4", "ATC, confidence, fitted temperature", "ATC, entropy, fitted temperature",
          "Difference of confidences", "Average confidence", "POEM-monitor-style"]),
        ("At most one cell (no features)", lambda t: t["cell"], True, ["Always adapt"]),
        ("Features of the frozen model on stream and pool; adaptation only after ADAPT", lambda t: t["cell"] + t["morpheus_before"], True,
         ["MORPHEUS-style, geometry (appendix)", "MORPHEUS-style, geometry (text)", "MORPHEUS-style, entropy"]),
        ("One cell and two AETTA estimates", lambda t: t["aetta"], False, ["AETTA"]),
        ("32 adapted models and 11 training checkpoints", lambda t: t["aline"], False, ["TTA/ALine-style (ALine-D formula, our model sets)"]),
    ]
    short = {"TTA/ALine-style (ALine-D formula, our model sets)": "TTA/ALine-style", "Margin tuned for few false adaptations": "Margin tuned for few false ad.",
             "KGA": "KGA (gate)"}
    rows = [r"\begin{tabular}{@{}L{3.6cm}L{3.9cm}rrrrrrrr@{}}", r"\toprule",
            r" & & \multicolumn{4}{c}{ResNet-18} & \multicolumn{4}{c}{VGG-16} \\", r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
            r"Rule & Work for one decision & Seconds & $\times$ KGA & False ad. & Regret & Seconds & $\times$ KGA & False ad. & Regret \\", r"\midrule"]
    for work, f, atmost, names in GROUPS:
        for i, n in enumerate(names):
            cells = []
            for m in (M1, M2):
                sec, fa, reg = f(T[m]), *O[m][n]
                pre = r"$\le$ " if atmost else ""
                cells += [f"{pre}{sec:.2f}", f"{pre}{sec / T[m]['cell']:.1f}", f"{fa:,}", f"{reg:.3f}"]
            rows.append(f"{short.get(n, n)} & {work if i == 0 else ''} & " + " & ".join(cells) + r" \\")
        rows.append(r"\addlinespace")
    rows[-1] = r"\bottomrule"
    rows.append(r"\end{tabular}")
    (Path(folder) / "tab_cost_outcome_c100.tex").write_text("\n".join(rows) + "\n")
    for m, label in MODELS.items():
        t = T[m]
        print(f"\n== {label}: frozen pass {t['frozen']:.3f} s; one cell {t['cell']:.2f} s; AETTA estimate {t['aetta_estimate']:.2f} s; "
              f"block of 32 cells {t['aline'] - 11 * t['frozen']:.1f} s ({t['blocks']} blocks); POEM cell (batch 200) {t['poem']:.2f} s")
        for n, (fa, reg) in O[m].items():
            print(f"  {n[:52]:52s} false adaptations {fa:5d} of 14,400   mean regret {reg:6.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
