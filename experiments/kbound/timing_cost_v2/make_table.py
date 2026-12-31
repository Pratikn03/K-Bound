"""Table of the end-to-end measurement (results/end_to_end.json): median seconds and GPU memory by setting and policy."""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "results" / "end_to_end.json").read_text())
assert d["complete"]
R = d["readings"]
BATCH = {"large_iid": "200", "small": "16", "tiny": "8"}
med = lambda v: statistics.median(v)  # noqa: E731
rows, summary = [], {"ratio_kga_adapt": [], "ratio_aetta_kga": [], "spread": []}
mem = {p: med([r["gpu_bytes_after"] / 2**30 for r in R if r["policy"] == p]) for p in ("freeze", "adapt", "kga", "aetta")}
for b in BATCH:
    for s in ("mild", "aggressive"):
        fz = [r["seconds"] for r in R if r["policy"] == "freeze" and r["batch"] == b and r["strength"] == s]
        cells = [f"{med(fz):.2f}"]
        for m in ("tent", "eata", "sar"):
            t = {p: [r["seconds"] for r in R if r["policy"] == p and r["method"] == m and r["batch"] == b and r["strength"] == s] for p in ("adapt", "kga", "aetta")}
            a, k, e = (med(t[p]) for p in ("adapt", "kga", "aetta"))
            for p in t:
                summary["spread"].append((max(t[p]) - min(t[p])) / med(t[p]))
            summary["ratio_kga_adapt"].append(k / a)
            summary["ratio_aetta_kga"].append(e / k)
            f = lambda x: f"{x:.1f}" if x >= 10 else f"{x:.2f}"  # noqa: E731
            cells += [f(a), f(k), f(e)]
        rows.append(f"{BATCH[b]} & {s} & " + " & ".join(cells) + r" \\")
head = [r"\begin{tabular}{rlrrrrrrrrrr}", r"\toprule",
        r" & & & \multicolumn{3}{c}{Tent} & \multicolumn{3}{c}{EATA} & \multicolumn{3}{c}{SAR} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
        r"Batch & Strength & \shortstack{Always\\freeze} & \shortstack{Always\\adapt} & KGA & \shortstack{AETTA\\rule} & \shortstack{Always\\adapt} & KGA & \shortstack{AETTA\\rule} & \shortstack{Always\\adapt} & KGA & \shortstack{AETTA\\rule} \\",
        r"\midrule"]
foot = [r"\midrule", r"\multicolumn{3}{l}{GPU memory held (GiB)} & \multicolumn{9}{l}{always freeze %.1f; always adapt %.1f; KGA %.1f; AETTA rule %.1f} \\" % (mem["freeze"], mem["adapt"], mem["kga"], mem["aetta"]),
        r"\bottomrule", r"\end{tabular}"]
(HERE / "results" / "tab_end_to_end.tex").write_text("\n".join(head + rows + foot) + "\n")
print("\n".join(rows))
print("memory GiB", {k: round(v, 2) for k, v in mem.items()})
print("KGA / always adapt:", round(min(summary["ratio_kga_adapt"]), 2), "to", round(max(summary["ratio_kga_adapt"]), 2))
print("AETTA rule / KGA:", round(min(summary["ratio_aetta_kga"]), 2), "to", round(max(summary["ratio_aetta_kga"]), 2))
print("largest range of an entry / median:", round(max(summary["spread"]), 3), "readings per entry:", len(fz))
kg = [r for r in R if r["policy"] == "kga"]
print("KGA actions:", {a: sum(1 for r in kg if r["action"] == a) for a in sorted({r["action"] for r in kg})})
ae = [r for r in R if r["policy"] == "aetta"]
print("AETTA chose adapted:", sum(r["chose_adapted"] for r in ae), "of", len(ae))
print("machine", d["machine"], "load", d["load_average_start"], d["load_average_end"])
fzall=[r["seconds"] for r in R if r["policy"]=="freeze"]; print("freeze median", round(med(fzall),3))
import itertools
k_over_f=[]; 
for b in BATCH:
    for s in ("mild","aggressive"):
        fz=med([r["seconds"] for r in R if r["policy"]=="freeze" and r["batch"]==b and r["strength"]==s])
        for m in ("tent","eata","sar"):
            k_over_f.append(med([r["seconds"] for r in R if r["policy"]=="kga" and r["method"]==m and r["batch"]==b and r["strength"]==s])/fz)
print("KGA / freeze:", round(min(k_over_f),1), "to", round(max(k_over_f),1))
