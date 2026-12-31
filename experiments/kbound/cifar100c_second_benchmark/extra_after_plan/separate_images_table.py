"""Table for separate_images.json (added after the plan; see separate_images.py).

    python3.11 -I separate_images_table.py out/separate_images.json out/tab_separate_images_c100.tex
"""
import json
import sys

NAME = {"tent": "Tent", "eata": "EATA", "sar": "SAR"}
MODEL = {"resnet18_s201": "ResNet-18", "vgg16bn_s202": "VGG-16"}
DESIGN = {"D1": "Types represented", "D2": "Type unseen, radius from seen types", "D3": "Type unseen, radius from held-out types"}


def rng(q, key, digits):
    v = q[key]
    f = "%%.%df" % digits
    return (f + " [" + f + ", " + f + "]") % (v["mean"], v["min"], v["max"])


def main():
    d = json.load(open(sys.argv[1]))
    L = [r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{Inclusion (\%)} & \multicolumn{3}{c}{False adaptations} & \multicolumn{2}{c}{Regret (points)} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
         r"Design & Candidate & Whole pool & Same half & Separate halves & Whole pool & Same half & Separate halves & Same half & Separate halves \\"]
    for m, res in d["models"].items():
        L += [r"\midrule", r"\multicolumn{10}{@{}l}{\emph{%s}} \\" % MODEL[m]]
        for x in DESIGN:
            for i, c in enumerate(NAME):
                q = res[f"{c}|{x}"]
                w, s, t = q["whole_pool"], q["same_half"], q["separate_halves"]
                L.append(" & ".join([DESIGN[x] if i == 0 else "", NAME[c], "%.1f" % w["inclusion_pct"], "%.1f" % s["inclusion_pct"]["mean"], rng(t, "inclusion_pct", 1),
                                     "%d" % w["false_adapt"], "%.1f" % s["false_adapt"]["mean"],
                                     "%.1f [%d, %d]" % (t["false_adapt"]["mean"], t["false_adapt"]["min"], t["false_adapt"]["max"]),
                                     "%.2f" % s["regret_pp"]["mean"], "%.2f" % t["regret_pp"]["mean"]]) + r" \\")
            if x != "D3":
                L.append(r"\addlinespace[2pt]")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(sys.argv[2], "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
