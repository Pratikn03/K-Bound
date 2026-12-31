"""Tables, RESULTS.md and the sentences for the paper. Every number comes from the results dictionary; the wording does not depend on
the outcome, except where PLAN.md fixes the words for an outcome. Order in every table: false ADAPT decisions first, then the regret."""
from __future__ import annotations

import re

from c100_base import BETTER, CANDS, MODEL_NAME, NAME, NONE, TRADE, WORSE
from c100_data import PARTS, WHAT
from c100_gate import DESIGNS, NOT, REP, RESULTS, UNTESTABLE, shown

CALLED = {**NAME, "frozen": "Frozen model"}
RULE_WORDS = {"always_adapt": "Always adapt", "always_freeze": "Always freeze", "point_rule": "Point rule"}
DAGGER = "†"
POEM_RATE = ("In the paper's own CIFAR-100-C plots POEM fails at the rate 0.001 with batches of 4; its best rates there are 0.0001 (short streams) and 0.00001 (long streams), read by eye. "
             "The row at 0.001 is therefore no fair test of POEM")
NOT_TUNED = "POEM was not tuned; its paper tunes the rate. The paper itself shows poor results at this rate on this benchmark."
NO_VERDICT = "No verdict on POEM is drawn from the long streams, and a weak result here does not speak against the published method."


def on_poem(L):
    """What must stand next to every row of POEM from the long streams (corrections of 28 December 2026, D1)."""
    return f" {POEM_RATE}; " + ("read it with the other five rates." if "rates_poem" in L else f"the other five rates were not run. {NOT_TUNED} {NO_VERDICT}")


def n(x, k=2, sign=False):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if isinstance(x, int) or (isinstance(x, float) and x == int(x) and k == 0):
        return f"{int(x):,}"
    return f"{x:+.{k}f}" if sign else f"{x:.{k}f}"


def count(x):
    return f"{x:,}" if isinstance(x, int) else f"{x:,.1f}"


def ci(q, k=2, both=False):
    """Difference with its bootstrap interval; a dagger: the bootstrap interval excludes zero and the t interval does not."""
    if q.get("bootstrap95") is None:
        return n(q["mean"], k, True)
    lo, hi = q["bootstrap95"]
    mark = DAGGER if (lo > 0 or hi < 0) and not q["resolved"] else ""
    text = f"{n(q['mean'], k, True)} [{n(lo, k, True)}, {n(hi, k, True)}]{mark}"
    return text + (f"; t [{n(q['t95'][0], k, True)}, {n(q['t95'][1], k, True)}]" if both else "")


class Table:
    def __init__(self, name, title, head, rows, note="", tex=None):
        """rows: lists of text; None is a line between groups. tex: the columns of the LaTeX version (default: all)."""
        self.name, self.title, self.head, self.rows, self.note, self.cols = name, title, head, rows, note, tex or list(range(len(head)))

    def left(self, i):
        """Columns of words stand left, columns of numbers right."""
        cells = [str(r[i]) for r in self.rows if r and str(r[i])]
        return i == 0 or sum(c[0].isalpha() for c in cells) * 2 > len(cells)

    def markdown(self):
        L = [f"### {self.title}", ""] + ([self.note, ""] if self.note else [])
        L += ["| " + " | ".join(self.head) + " |", "|" + "|".join("---" if self.left(i) else "---:" for i in range(len(self.head))) + "|"]
        L += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in self.rows if r]
        return "\n".join(L) + "\n"

    def latex(self, marks):
        pick = lambda r: " & ".join(tex(str(r[i])) for i in self.cols) + r" \\"  # noqa: E731
        L = [f"% {tex(self.title)}", r"\begin{tabular}{@{}" + "".join("l" if self.left(i) else "r" for i in self.cols) + "@{}}", r"\toprule"]
        L += [rf"\multicolumn{{{len(self.cols)}}}{{l}}{{\textbf{{{tex(m)}}}}} \\" for m in marks]
        L += [pick(self.head), r"\midrule"] + [pick(r) if r else r"\midrule" for r in self.rows]
        return "\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def tex(s):
    s = re.sub(r"([%&_#$])", r"\\\1", s.replace("\\", ""))
    s = re.sub(r"(?<![\w.,-])([+-])(?=\d)", lambda m: f"${m[1]}$", s)
    for a, b in ((DAGGER, r"$^{\dagger}$"), ("<=", r"$\le$"), (">", r"$>$"), ("<", r"$<$"), ("w*", r"$w^{*}$"), ("^2", r"$^{2}$")):
        s = s.replace(a, b)
    return s


def grouped(f):
    """Rows of the three candidates, with a line between them."""
    rows = []
    for c in CANDS:
        rows += ([None] if rows else []) + f(c)
    return rows


# ================================================================ tables of one model
def rule_cells(r, q, k=2):
    return [count(r["adapt"]), count(r["false_adapt"]), n(r["false_adapt_pct"]), n(r["regret_pp"], 3), ci(q["false_adapt_difference_pct"], k), ci(q["loss_difference_pp"], 3), q["verdict"]]


COMPARE_HEAD = ["ADAPT", "False ADAPT", "%", "Regret", "False ADAPT, difference (% of cells)", "Regret, difference (points)", "Reading"]


def model_tables(m, R):
    tag, name, G = "m1" if m.startswith("resnet") else "m2", MODEL_NAME[m], R["gate"]
    diff = "Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved."
    T = []

    def gate_rows(c):
        d = G[c]["designs"]["D1"]
        return [[CALLED[c], "Gate", count(d["adapt"]), count(d["false_adapt"]), n(d["false_adapt_pct"]), n(d["regret_pp"], 3), "", "", f"{n(d['freeze'], 0)} FREEZE, {n(d['abstain'], 0)} ABSTAIN"]] + [
            ["", RULE_WORDS[x], *rule_cells(d["rules"][x], d["minus_gate"][x])] for x in ("point_rule", "always_adapt", "always_freeze")]
    T.append(Table(f"gate_{tag}", f"{name}: the gate with the types represented (D1)", ["Candidate", "Rule", *COMPARE_HEAD], grouped(gate_rows), diff, [0, 1, 2, 3, 5, 6, 7]))

    def design_rows(c):
        out = []
        for x in DESIGNS:
            d = G[c]["designs"][x]
            low = min(d["inclusion_by_type_pct"], key=d["inclusion_by_type_pct"].get)
            out.append([CALLED[c] if not out else "", x, n(d["inclusion_pct"], 1), f"{n(d['inclusion_lowest_type_pct'], 1)} ({low.replace('_', ' ')})", f"{len(d['types_below_80'])} / {len(d['types_below_90'])}", n(d["mean_radius_pp"]),
                        " / ".join(count(d[k]) for k in ("adapt", "freeze", "abstain")), count(d["false_adapt"]), count(d["false_freeze"]),
                        n(d["regret_pp"], 3), ci(d["minus_gate"]["always_adapt"]["loss_difference_pp"], 3), ci(d["minus_gate"]["point_rule"]["loss_difference_pp"], 3), ci(d["minus_D2"]["loss_difference_pp"], 3) if "minus_D2" in d else "", d["reading"], ci(d["minus_gate"]["always_freeze"]["loss_difference_pp"], 3)])
        return out
    T.append(Table(f"designs_{tag}", f"{name}: designs with an unseen corruption type", ["Candidate", "Design", "Inclusion (%)", "Lowest type (%)", "Types below 80 / 90%", "Radius", "ADAPT / FREEZE / ABSTAIN", "False ADAPT", "False FREEZE", "Regret",
                   "Always adapt minus gate", "Point rule minus gate", "Regret, change against D2", "Reading", "Always freeze minus gate"], grouped(design_rows), "Designs: " + "; ".join(f"{k}: {v}" for k, v in DESIGNS.items()) + ". D-split: means over the random divisions; no division is shown alone.", [0, 1, 2, 3, 4, 7, 9, 10]))

    for x, words in (("D1", "types represented"), ("D3", "type held out")):
        def margin_rows(c, x=x):
            q = G[c]["simpler_rules"][x]
            g, out = q["gate"], []
            out.append([CALLED[c], "Gate", count(g["adapt"]), count(g["false_adapt"]), n(g["false_adapt_pct"]), n(g["regret_pp"], 3), "", "", "", "", "", ""])
            for o, r in q["opponents"].items():
                k = r["margins"]
                w = r["harm_weight_star"]
                span = lambda v: v if isinstance(v, str) else f"{v:.2f}"  # noqa: E731
                weighted = "regret_minus_gate" in r       # tuned with harm weight 5 or 20: the regret and the loss are two numbers
                shown_ = dict(r["minus_gate"], loss_difference_pp=r["regret_minus_gate"]) if weighted else r["minus_gate"]
                out.append(["", o, *rule_cells(r, shown_), "" if not k else ("never adapt" if k["median_pp"] is None else f"{k['median_pp']:.2f}") + f" ({k['negative']} negative, {k['at_an_end_of_the_grid']} at an end, of {k['number']})",
                            f"{span(w['w_star'])} [{span(w['bootstrap95'][0])}, {span(w['bootstrap95'][1])}]",
                            f"{r['loss_pp']:.3f} / {r['loss_of_the_gate_pp']:.3f}, {ci(r['minus_gate']['loss_difference_pp'], 3)}" if weighted else ""])
            r = q["same_number_of_adapt"]
            out.append(["", "same number of ADAPT, by the prediction", *rule_cells(r, r["minus_gate"]), "", "", ""])
            return out
        T.append(Table(f"simpler_{x}_{tag}", f"{name}: the gate against simpler rules on the same predictions, {words} ({x})", ["Candidate", "Rule", *COMPARE_HEAD, "Margin, median (points)", "Harm weight w*", "Loss with the tuned weight: rule / gate, difference"], grouped(margin_rows),
                       diff + " A margin tuned with harm weight 5 or 20 is judged on the loss with that weight: the reading of these rows rests on the last column, not on the difference in regret. w*: harm weight above which the gate has the lower loss. "
                       "The radii of the other types were calibrated on cells that include the scored type, so labels of scored cells enter the median-radius margin indirectly. It is shown only for comparison with the earlier analysis.", [0, 1, 2, 3, 5, 6, 7, 8, 11]))
    if "methods" in R:
        T += method_tables(tag, name, R["methods"], G, diff)
    return T


def pick_rows(table, G, design, wanted):
    """Rows of a score table that are compared with one design of the gate. wanted: the kinds of comparison."""
    def f(c):
        g = G[c]["designs"][design]
        out = [[CALLED[c], "Gate, " + design, "", count(g["adapt"]), count(g["false_adapt"]), n(g["false_adapt_pct"]), n(g["regret_pp"], 3), "", "", ""]]
        p = g["rules"]["point_rule"]
        out.append(["", "Point rule", "", *rule_cells(p, g["minus_gate"]["point_rule"])])
        for method, rows in table[c].items():
            first = True
            for rule, r in rows.items():
                q = r["against"].get(design)
                if q and q["kind"] in wanted:
                    out.append(["", method if first else "", rule, *rule_cells(r, q)])
                    first = False
        return out
    return grouped(f)


ALINE_S = "Inside one set (H33), ALine-S only compares clean accuracy. With separate lines for adapted and frozen models it also uses agreement on the shifted images."
OURS = ("All published methods are our implementations. TTA/ALine-style: the formula is published, and an early version of the second paper reports the sign of the estimated gain; the calibrated thresholds are ours. The score of one cell uses 31 other adapted models. "
        "MORPHEUS-style: the paper gives no feature formulas, and its algorithm has no candidate that keeps the frozen model; we add one.")


def method_tables(tag, name, M, G, diff):
    head, cols = ["Candidate", "Method", "Rule", *COMPARE_HEAD], [0, 1, 2, 3, 4, 6, 7, 8]
    T = [Table(f"published_unseen_{tag}", f"{name}: published methods against the gate, unseen type (threshold or forest from the other types; gate D3)", head, pick_rows(M["main"], G, "D3", ("main, unseen type", "unseen type")), diff + " Main comparison for unseen types. Thresholds and forests of the published scores use the other 14 types of all stream seeds together; the gate uses one stream seed. " + OURS, cols),
         Table(f"published_represented_{tag}", f"{name}: published methods against the gate, types represented (threshold or forest from the folds of the gate; gate D1)", head, pick_rows(M["main"], G, "D1", ("main, types represented",)), diff + " Main comparison with the types represented. Thresholds of the published scores use all development cells of the fold (768 in a complete stream seed), on which the gate is fitted and calibrated; the tuned margins of the gate's predictions use the calibration cells only. " + OURS, cols),
         Table(f"published_favours_{tag}", f"{name}: the same rules against gate D1 (favours the gate)", head, pick_rows(M["main"], G, "D1", ("favours the gate",)), diff + " This comparison favours the gate: it knows the scored type, and its folds may hold the repeat of the scored condition. Shown for continuity with the earlier comparison only.", cols),
         Table(f"published_groups_{tag}", f"{name}: whole condition groups in the folds (gate D1-group)", head, pick_rows(M["main"], G, "D1-group", ("sensitivity",)), diff, cols),
         Table(f"published_second_unseen_{tag}", f"{name}: other forms, unseen type (gate D3)", head, pick_rows(M["second"], G, "D3", ("main, unseen type", "unseen type")), diff + " " + ALINE_S, cols),
         Table(f"published_second_represented_{tag}", f"{name}: other forms, types represented (gate D1)", head, pick_rows(M["second"], G, "D1", ("main, types represented",)), diff + " " + ALINE_S, cols)]
    if "aetta_part" in M:
        q = M["aetta_part"]
        T += [Table(f"aetta_{x}_{tag}", f"{name}: AETTA on stream seeds {', '.join(map(str, q['stream_seeds']))} (gate {x})", head, pick_rows(q["rows"], G, x, kind), "AETTA is complete for these stream seeds only. The rows of the gate are those of all analysed stream seeds; the differences use the same stream seeds on both sides.", cols)
              for x, kind in (("D3", ("main, unseen type", "unseen type")), ("D1", ("main, types represented",)))]
    rows = []
    for c in CANDS:
        for method, by in M["morpheus_second"][c].items():
            rows += [[CALLED[c], method, rule, *(rule_cells(r, r["against"]["D3"]) if "against" in r else [])] for rule, r in by.items() if isinstance(r, dict)]
            if "regret_pp" in by:
                rows.append([CALLED[c], method, "larger prediction wins (a), range", f"{by['adapt'][0]:,} to {by['adapt'][1]:,}", f"{by['false_adapt'][0]:,} to {by['false_adapt'][1]:,}", "", f"{by['regret_pp'][0]:.3f} to {by['regret_pp'][1]:.3f}", "", "", ""])
    T.append(Table(f"morpheus_second_{tag}", f"{name}: MORPHEUS-style, one set of images only, and other forest seeds", head, rows, diff, cols))
    rows = [[CALLED[c], method, str(by["cal-regret (a)"]["cells_not_finite"])] + [" / ".join(str(by[f"{r} ({s})"]["folds_never_adapt"]) for r in ("cal-regret", "cal-few", "cal-10%")) + f" of {len(by[f'cal-few ({s})']['thresholds'])}" for s in ("a", "b")]
            for c in CANDS for t in ("main", "second") for method, by in M[t][c].items()]
    T.append(Table(f"published_folds_{tag}", f"{name}: cells without a finite score, and folds in which the threshold says never adapt", ["Candidate", "Method", "Cells without a finite score", "Folds that never adapt, scheme (a): cal-regret / cal-few / cal-10%", "the same, scheme (b)"], rows,
                   "A cell without a finite score is FREEZE and is left out of calibration."))
    rows = [[f, w if w == "frozen" else CALLED[w], n(q["r2"]), n(q["mean_absolute_error_pp"]), n(q["root_mean_squared_error_pp"])] for f, by in M["morpheus_quality"].items() for w, q in by.items()]
    T.append(Table(f"morpheus_quality_{tag}", f"{name}: MORPHEUS-style, accuracy predicted for an unseen type", ["Form", "Model", "R^2", "Mean absolute error (points)", "Root mean squared error (points)"], rows, f"Undefined feature values set to -1: {M['morpheus_undefined_values']}."))
    rows = [[x.split(", ")[0], CALLED[x.split(", ")[1]], str(q["sets"]), n(q["slope"]), n(q["intercept"], 2, True), n(q["pairs"], 1), n(q["r2_agreement"]), n(q["r2_accuracy"]), f"{q['sets_strong_line_pct']:.0f} / {q['sets_weak_line_pct']:.0f}", n(q["mean_absolute_error_D_pp"]), n(q["mean_absolute_error_S_pp"]),
             n(q.get("right_sign_pct"), 1), n(q.get("cells_not_finite")), n(q.get("predictions_changed_by_the_blocks_pct"))] for x, q in M["aline_diagnostics"].items()]
    T.append(Table(f"aline_line_{tag}", f"{name}: how well the agreement line holds (reported, never used to decide)", ["Severity", "Set for", "Sets", "Slope", "Intercept", "Pairs", "R^2, agreement", "R^2, accuracy (labels)", "Sets with R^2 from 0.95 / up to 0.75 (%)", "Error of ALine-D (points)",
                   "Error of ALine-S (points)", "Right sign (%)", "Cells without a score", "Classes changed by the prediction blocks (%)"], rows, "The second paper also finds large errors for models that are not adapted (7.22 points on CIFAR-100-C, against 0.88 after Tent), so errors of our score may come mostly from the frozen side.", [0, 1, 3, 6, 7, 8, 9, 10, 11]))
    rows = [[CALLED[c], x, n(q["adapt"]), n(q["false_adapt"]), n(q["regret_pp"], 3), n(q.get("mean_absolute_error_pp")), n(q.get("mean_absolute_error_frozen_pp")), n(q.get("right_sign_pct"), 1)] for c in CANDS for x, q in M["aline_iid_severity_5"][c].items()]
    T.append(Table(f"aline_iid_{tag}", f"{name}: TTA/ALine-style on iid cells of severity 5, native rule", ["Candidate", "Rule", "ADAPT", "False ADAPT", "Regret", "Error, adapted (points)", "Error, frozen (points)", "Right sign (%)"], rows, "Closer to the published setting. The gate takes no part."))
    T.append(choice(f"choice_{tag}", f"{name}: choosing one of frozen, Tent, EATA and SAR", M["choice_of_one_of_four"], ("frozen", *CANDS)))
    return T


def choice(name, title, rows, actions, extra=""):
    return Table(name, title, ["Rule", "Chosen: " + " / ".join(NAME[a] if a != "frozen" else "frozen" for a in actions), "Harmed", "Regret against the best", "Best choice (%)", "Accuracy change (points)"],
                 [[r, " / ".join(map(str, q["chosen"])), count(q["harmed"]), ci_plain(q["regret_pp"]), n(q["best_choice_pct"], 1), ci_plain(q["change_pp"])] for r, q in rows.items()], "Harmed: an adapted model was chosen and is not better than the frozen one. Intervals over the types." + extra)


def ci_plain(q):
    return n(q["mean"]) if q.get("bootstrap95") is None else f"{q['mean']:.2f} [{q['bootstrap95'][0]:.2f}, {q['bootstrap95'][1]:.2f}]"


def change_table(name, title, groups, note=""):
    rows = []
    for g, by in groups.items():
        if by:
            rows += ([None] if rows else []) + [[g if i == 0 else "", r, f"{q['harmed']:,} of {q['conditions']:,}", f"{q.get('adapted', q['conditions']):,}", ci_plain(q["change_pp"])] for i, (r, q) in enumerate(by.items())]
    return Table(name, title, ["Conditions", "Rule", "Harmed", "Adapted", "Accuracy change against the frozen model (points)"], rows, note)


CLEAN = " Clean streams: the paper has no clean-stream result with batch normalization. Batch statistics shift the entropies even on clean data, so \"no shift\" need not hold for the monitor here (our inference)."


def long_tables(L, tag):
    note = "Online: the 8,000 stream images, each predicted before the update on its batch. Pool: 2,000 other images after the stream has ended. Harmed: change at or below zero."

    def one(name, title, groups, extra=""):
        rows = []
        for g, by in groups.items():
            rows += ([None] if rows else []) + [[g if i == 0 else "", r, f"{q['online']['harmed']} of {q['online']['conditions']}", ci_plain(q["online"]["change_pp"]), f"{q['pool']['harmed']} of {q['pool']['conditions']}", ci_plain(q["pool"]["change_pp"])] for i, (r, q) in enumerate(by.items())]
        return Table(name, title, ["Streams", "Run", "Harmed, online", "Online change (points)", "Harmed, pool", "Change on the pool (points)"], rows, note + " The gate takes no part." + extra)
    T = [one(f"long_{tag}", "Long streams, learning rate 0.001, batches of 16", L["main"], on_poem(L) + CLEAN)]
    T.append(choice(f"long_morpheus_{tag}", "MORPHEUS-style on long streams of severity 5: choosing among six actions", L["morpheus"]["rows"], L["morpheus"]["actions"], " All actions use the rate 0.001. The action POEM needs the same caution as its own row:" + on_poem(L)))
    T.append(Table(f"long_morpheus_quality_{tag}", "MORPHEUS-style on long streams: predicted online accuracy", ["Form", "Action", "R^2", "Mean absolute error (points)"], [[f, NAME[a], n(q["r2"]), n(q["mean_absolute_error_pp"])] for f, by in L["morpheus"]["quality"].items() for a, q in by.items()]))
    if "rates_poem" in L:
        T.append(one(f"long_rates_poem_{tag}", "Long streams, POEM at all six learning rates", L["rates_poem"], " No rate was picked on the results; 0.001 is the row fixed in advance."))
    if "rates_other" in L:
        T += [one(f"long_rates_other_{tag}", "Long streams, Tent, EATA and SAR at all six learning rates", L["rates_other"], " No rate was picked on the results; 0.001 is the row fixed in advance."),
              one(f"long_batch4_{tag}", "Long streams, batches of 4, stream seed 0", L["batches of 4"], on_poem(L))]
    if "aline" in L:
        T.append(Table(f"long_aline_{tag}", "TTA/ALine-style on long streams: six models that differ in the learning rate", ["Severity", "Run", "Streams", "Error of ALine-D (points)", "Error, frozen model (points)", "Right sign of the gain (%)", "Streams where adapting helps"],
                       [[k.split(", ")[0], ", ".join(k.split(", ")[1:]), str(q["streams"]), n(q["mean_absolute_error_pp"]), n(q["mean_absolute_error_frozen_pp"]), n(q["right_sign_pct"], 1), str(q["streams_where_adapting_helps"])] for k, q in L["aline"].items()]))
    return T


def cag_tables(tag, name, C):
    T = []
    for x, words in (("C1", "types represented"), ("C2", "type held out"), ("C3", "5 types to learn, 9 types to calibrate")):
        def f(c, x=x):
            out = []
            for r, q in C[x][c].items():
                for g, v in q["against"].items():
                    out.append([CALLED[c] if not out else "", f"Gate, {g}", count(v["gate"]["adapt"]), count(v["gate"]["false_adapt"]), n(v["gate"]["false_adapt_pct"]), n(v["gate"]["regret_pp"], 3), "", "", ""])
                    out.append(["", r, *rule_cells(q, v)])
            return out
        T.append(Table(f"cag_{x}_{tag}", f"{name}: the rule CAG-Nest, whole update, against the gate, {words} ({x})", ["Candidate", "Rule", *COMPARE_HEAD], grouped(f), "Our implementation of a version 1 preprint, with three related updates, scored on other images than those adapted on. The main published menus have nine or ten updates; on CIFAR-10-C, published menus of two to four updates kept about 90% of the gain. The authors state their guarantee for the batch the update was fitted on; its use on a separate pool is our extension.", [0, 1, 2, 3, 5, 6, 7, 8]))
    q = C["C4"]
    T.append(Table(f"cag_C4_{tag}", f"{name}: CAG-Nest in its own form, one decision for each condition (C4)", ["Rule", "Conditions harmed (%)", "Deployed (%)", "Gain over the frozen model (points)"],
                   [[r, n(v["harmed_pct"]), n(v["deployed_pct"], 1), ci_plain(v["gain_pp"])] for r, v in q["rows"].items()], "The first two rules may keep single predictions. The gate cannot do this and is not in this table."))
    return T


def verdict_table(R):
    rows, models = [], R["models"]
    for h, (what, kind) in RESULTS.items():
        for c in CANDS:
            for i, m in enumerate(models):
                v = (R["model_results"][m]["verdicts"] or {}).get(h, {}).get(c)
                if v:
                    rows.append([h if i == 0 else "", what if i == 0 else "", CALLED[c] if i == 0 else "", MODEL_NAME[m], shown(v), v["verdict_under_the_old_limits"], v["observed"]])
            j = (R.get("joint") or {}).get("verdicts")
            if j and c in j.get(h, {}):
                rows.append(["", "", "", "both models", shown(j[h][c]), "", ""])
    return Table("verdicts", "The eleven results of the earlier replication protocol", ["", "Result", "Candidate", "Source model", "Verdict", "Under the old limits", "Observed"], rows,
                 "H4, H6 and H8 describe weaknesses of the gate; \"replicated\" there is no success of the method. H1 and H7 are basic checks. There is no overall score. Gaps: other rule minus gate, in percentage points.", [0, 1, 2, 3, 4, 5])


def transfer_table(T):
    rows = [[CALLED[c] if i == 0 else "", r["design"], MODEL_NAME[r["source"]], MODEL_NAME[r["target"]], n(r["inclusion_pct"], 1), n(r["inclusion_minus_T0"], 1, True), count(r["false_adapt"]), n(r["regret_pp"], 3), ci(r["minus_gate"]["always_adapt"]["loss_difference_pp"], 3)]
            for c in CANDS for i, r in enumerate(T["rows"][c])]
    return Table("transfer", "The gate fitted on one source model and used on the other", ["Candidate", "Design", "Fitted on", "Used on", "Inclusion (%)", "Minus T0", "False ADAPT", "Regret", "Always adapt minus gate"], rows,
                 "T0: development cells of the scored model itself. T1: of the other model. T2: as T1, and the scored type is absent too. Development cells come from another stream seed. An example with two models, no general statement.")


def short_table(R):
    """The whole of comments 2 and 3 in one table: safety first, then the cost."""
    rows, names = [], ("point rule", "tuned margin, regret", "tuned margin, few false ADAPT")
    for m in R["models"]:
        for x, words in (("D1", "types represented (D1)"), ("D3", "type held out (D3)")):
            rows += [None] if rows else []
            for i, c in enumerate(CANDS):
                G = R["model_results"][m]["gate"][c]
                d, q = G["designs"][x], G["simpler_rules"][x]
                o, a = [q["opponents"][k] for k in names], d["rules"]["always_adapt"]
                rows.append([MODEL_NAME[m] if i == 0 else "", words if i == 0 else "", CALLED[c], " / ".join(count(v) for v in (d["false_adapt"], *(r["false_adapt"] for r in o), a["false_adapt"])),
                             " / ".join(n(v, 3) for v in (d["regret_pp"], *(r["regret_pp"] for r in o), a["regret_pp"])), f"{n(d['inclusion_pct'], 1)} ({n(d['inclusion_lowest_type_pct'], 1)})", *(r["minus_gate"]["verdict"] for r in o[1:])])
    return Table("short", "False ADAPT decisions and regret of the gate and of the rules that use the same predictions", ["Source model", "Situation", "Candidate", "False ADAPT: gate / point rule / margin tuned for regret / margin tuned for few false ADAPT / always adapt", "Regret (points), same order",
                 "Inclusion (%), lowest type in brackets", "Reading against the margin tuned for regret", "Reading against the margin tuned for few false ADAPT"], rows,
                 "\"Other rule better\" or \"no resolved difference\" against one of the two tuned margins means: for that candidate the calibrated interval shows no advantage over that tuned margin (PLAN.md, A8).")


def no_step_200(P, words):
    """Conditions with batch 200 in which POEM made no step although the delay allows one."""
    k = P["without_a_step_with_batch_200"]
    return f" In {k:,} {words} batch 200 no image passed the filter, or the loss was not finite." if k else ""


def all_tables(R):
    T = [short_table(R), verdict_table(R)]
    for m in R["models"]:
        X, tag = R["model_results"][m], "m1" if m.startswith("resnet") else "m2"
        T += model_tables(m, X)
        if "poem_grid" in X:
            P = X["poem_grid"]
            T.append(change_table(f"poem_grid_{tag}", f"{MODEL_NAME[m]}: POEM (our implementation), one pass over 4 batches", {k: P[k] for k in ("all conditions", "conditions with a step", "conditions without a step", "batch 200: full and basic loss")},
                                  f"In {P['conditions_without_a_step']:,} of {P['conditions']:,} conditions POEM makes no step. With batches of 16 and 8 the delay of 100 samples stops every step: the monitor and the loss never act, so these cells do not test the method.{no_step_200(P, 'of them, with')} Stream seeds {P['stream_seeds']}. The gate on a candidate is D1."))
        if "replay" in X:
            T.append(change_table(f"poem_replay_{tag}", f"{MODEL_NAME[m]}: POEM-style, replayed (not the published method)", {"all conditions": X["replay"]}))
        if "long_streams" in X:
            T += long_tables(X["long_streams"], tag)
        if "clean_streams" in X:
            T.append(Table(f"clean_{tag}", f"{MODEL_NAME[m]}: adapting on clean streams (description)", ["Candidate, strength", "Settings", "Harmed", "Mean change (points)", "Range (points)"], [[k, str(q["settings"]), str(q["harmed"]), n(q["mean_change_pp"], 2, True), f"{q['range_pp'][0]:+.2f} to {q['range_pp'][1]:+.2f}"] for k, q in X["clean_streams"].items()]))
        if "cag" in X:
            T += cag_tables(tag, MODEL_NAME[m], X["cag"])
    J = R.get("joint")
    if J:
        T.append(transfer_table(J["transfer"]))
        for m in J["h66"]:
            tag, G = "m1" if m.startswith("resnet") else "m2", R["model_results"][m]["gate"]
            for x, kind in (("D3", ("main, unseen type", "unseen type")), ("D1", ("main, types represented",))):
                T.append(Table(f"aline_h66_{x}_{tag}", f"{MODEL_NAME[m]}: TTA/ALine-style with both architectures in one set (gate {x})", ["Candidate", "Method", "Rule", *COMPARE_HEAD], pick_rows(J["h66"][m], G, x, kind), f"Stream seeds {J['stream_seeds']}. The rows of the gate are those of all analysed stream seeds; the differences use the same stream seeds on both sides.", [0, 1, 2, 3, 4, 6, 7, 8]))
    return T


# ================================================================ RESULTS.md
MAIN = ("gate_", "designs_", "simpler_", "published_unseen", "published_represented", "aetta_", "choice", "poem_grid", "long_m1", "long_rates_poem", "long_morpheus_m1", "long_aline", "cag")


def other_tables_markdown(R, tables):
    """Every table once more in one file, so that no table is found in LaTeX only."""
    return "\n".join(["# Second benchmark, CIFAR-100-C: all tables", "", *[f"**{m}**\n" for m in marks(R)], *[t.markdown() for t in tables]]) + "\n"


def marks(R):
    I = R["info"]
    lost = [p for p in PARTS if I["part_states"][p] != "COMPLETE"]
    return table_marks(R) + (["PART A ONLY: the published methods are not computed in this reading"] if R["gate_only"] else []) + ([f"NOT RUN, or not complete and so not analysed: {', '.join(lost)}"] if lost else [])


def table_marks(R):
    """What must stand in every table: no real data, or fewer stream seeds of the first source model than planned."""
    I = R["info"]
    seeds = I["stream_seeds"][R["models"][0]]
    return (["INVENTED DATA, NOT EVIDENCE"] if I["invented"] else []) + (["FAST REHEARSAL WITH SMALL FITS"] if R["fast"] else []) + ([f"PROVISIONAL: {MODEL_NAME[R['models'][0]]} has {len(seeds)} of 5 stream seeds"] if len(seeds) < 5 else [])


def not_run_lines(R):
    I = R["info"]
    out = []
    for p in PARTS:
        have, plan = I["jobs_of_parts"][p]
        if I["part_states"][p] != "COMPLETE":
            read = p in I["reading"]["finished"]
            out.append(f"- {p} ({WHAT[p]}): " + (f"not complete, {have} of {plan} jobs; its complete stream seeds are read, and every verdict is provisional" if read else "not run" + (f" ({have} of {plan} jobs were complete; they are not analysed)" if have else ""))
                       + (" (given up by an entry in section G)" if p in I["reading"]["not_run"] and not I["invented"] else ""))
    out += [f"- {p} ({WHAT[p]}): finished, but not part of this reading" for p in PARTS if I["part_states"][p] == "COMPLETE" and p not in I["reading"]["finished"]]
    return out or ["- none: every part is complete and analysed"]


def results_markdown(R, tables):
    I, L = R["info"], ["# Second benchmark, CIFAR-100-C: results", ""]
    L += [f"**{m}**\n" for m in marks(R)]
    L += ["Written by `analyze_cifar100c.py`; rules, limits and wording were fixed in PLAN.md before the run. All numbers are in `analysis.json`. This is not a blind test, and the authors chose the benchmark because it suits the method (PLAN.md, section 0).", "",
          "## What was analysed", "", *[f"- {MODEL_NAME[m]} (`{m}`): stream seeds {I['stream_seeds'][m]}, {960 * len(I['stream_seeds'][m]):,} cells for each candidate; accuracy on held-out training images {100 * I['source_models'][m]['held_out_accuracy']:.1f}%, on clean test images "
                                          f"{'-' if I['source_models'][m]['clean_test_accuracy'] is None else format(100 * I['source_models'][m]['clean_test_accuracy'], '.1f') + '%'}" for m in R["models"]],
          f"- {I['files_verified']:,} files agree with the manifests of the zips.", f"- Part C (the deploy-or-keep rule): {I['part_c']} in PLAN.md" + ("." if I["part_c"] == "confirmed" else ", so it was not computed."), "", "Parts of the run that are not analysed:", "", *not_run_lines(R), ""]
    main = [t for t in tables if t.name in ("short", "verdicts", "transfer") or t.name.startswith(MAIN) and not t.name.endswith("_m2")]
    for title, start in (("## Safety first, then the cost", ("short",)), ("## The eleven results", ("verdicts",)), ("## Part A: the gate", ("gate_", "designs_", "simpler_", "transfer")), ("## Part B: the published methods", ("published", "aetta_", "choice")),
                         ("## Part B: POEM as an adapter, and long streams", ("poem", "long")), ("## Part C: the deploy-or-keep rule", ("cag",))):
        some = [t for t in main if t.name.startswith(start)]
        if some:
            L += [title, ""] + [t.markdown() for t in some]
    L += ["All other tables, also those of the second source model, are in `RESULTS_ALL_TABLES.md`.", ""]
    L += ["## Number of comparisons for and against the gate", "", "| Source model | Table | Comparison | " + " | ".join((BETTER, WORSE, TRADE, NONE)) + " |", "|---|---|---|" + "---:|" * 4]
    for m in R["models"]:
        for t, by in R["model_results"][m].get("methods", {}).get("counts", {}).items():
            L += [f"| {MODEL_NAME[m]} | {t} | {k} | " + " | ".join(str(v.get(x, 0)) for x in (BETTER, WORSE, TRADE, NONE)) + " |" for k, v in by.items()]
    L += ["", "The intervals are pointwise and not adjusted for their number.", "", "## Checks and observations", ""]
    L += [f"- {x}" for x in I["notes"] + [f"Warning: {w}" for w in I["warnings"]]] + [f"- {k}: {v:,} cells" for k, v in sorted({**I["hardware"], **I["cells_by_session"]}.items())]
    for m, by in I["observations"].items():
        L += [f"- {MODEL_NAME[m]}, {CALLED[c]}: {q['cells_B_not_positive']:,} of {q['cells']:,} cells with B <= 0; {len(q['feature_not_finite'])} with a feature that is not finite; {q['update_norm_zero']} with update norm 0 ({q['of_these_no_reliable_image_in_any_step']} because no image passed the entropy limit in any step)" for c, q in by.items()]
    for m, by in I["frozen_accuracy_pct"].items():
        L += ["", f"Accuracy of the frozen model, {MODEL_NAME[m]} (%), severity 1 / 5: " + "; ".join(f"{t.replace('_', ' ')} {by[t + '_s1']:.1f} / {by[t + '_s5']:.1f}" for t in dict.fromkeys(k[:-3] for k in by)) + "."]
    return "\n".join(L) + "\n"


# ================================================================ sentences
def listed(f):
    return ", ".join(f"{f(c)} ({NAME[c]})" for c in CANDS)


def summary_lines(R):
    """The same statements for each model, false ADAPT first. Also the material of the sentences for the paper."""
    out = []
    for m in R["models"]:
        G, who = R["model_results"][m]["gate"], MODEL_NAME[m]
        d = lambda c, x: G[c]["designs"][x]  # noqa: E731,B023
        one = d("tent", "D1")
        out.append(f"{who}, types represented: of {one['cells']:,} cells for each candidate the gate makes {listed(lambda c: count(d(c, 'D1')['false_adapt']))} false ADAPT decisions, the point rule {listed(lambda c: count(d(c, 'D1')['rules']['point_rule']['false_adapt']))}, "
                   f"always adapting {listed(lambda c: count(d(c, 'D1')['rules']['always_adapt']['false_adapt']))}. The regret of the gate is {listed(lambda c: n(d(c, 'D1')['regret_pp'], 3))} points, that of the point rule {listed(lambda c: n(d(c, 'D1')['rules']['point_rule']['regret_pp'], 3))}, "
                   f"that of always adapting {listed(lambda c: n(d(c, 'D1')['rules']['always_adapt']['regret_pp'], 3))}.")
        for x, words in (("D2", "with a radius from seen types"), ("D3", "with a radius from held-out types"), ("D-split-type", "with disjoint types and the largest type radius")):
            out.append(f"{who}, unseen corruption type, {words} ({x}): " + "; ".join(
                f"{NAME[c]}: {d(c, x)['reading']} ({n(d(c, x)['inclusion_pct'], 1)}% pooled, lowest type {n(d(c, x)['inclusion_lowest_type_pct'], 1)}%), {count(d(c, x)['false_adapt'])} false ADAPT, regret {n(d(c, x)['regret_pp'], 3)}"
                + (f" ({n(d(c, x)['minus_D2']['loss_difference_pp']['mean'], 3, True)} against D2)" if "minus_D2" in d(c, x) else "") + f", always adapt minus gate {ci(d(c, x)['minus_gate']['always_adapt']['loss_difference_pp'], 3)}"
                + (". The gate loses its value there: its regret is above that of always adapting" if d(c, x)["reading"].startswith("restores") and d(c, x)["regret_pp"] > d(c, x)["rules"]["always_adapt"]["regret_pp"] else "") for c in CANDS) + ".")
        for x, words in (("D1", "types represented"), ("D3", "type held out")):
            out.append(f"{who}, against tuned margins, {words}: " + "; ".join(f"{NAME[c]}: " + margin_sentence(G[c]["simpler_rules"][x]) for c in CANDS) + ".")
    return out


def margin_sentence(q):
    parts = []
    for o in ("tuned margin, regret", "tuned margin, few false ADAPT"):
        r = q["opponents"][o]
        g = r["minus_gate"]
        parts.append(f"{o}: {g['verdict']} (false ADAPT {count(r['false_adapt'])} against {count(q['gate']['false_adapt'])}, difference in the share {ci(g['false_adapt_difference_pct'])}; regret difference {ci(g['loss_difference_pp'], 3)}; w* {n(r['harm_weight_star']['w_star'])})")
    lost = q["no_advantage_shown_over"]
    return ", ".join(parts) + (f"; the calibrated interval shows no advantage over the {' and the '.join(lost)}" if lost else "")


def verdict_sentences(R):
    out, V = [], {m: R["model_results"][m]["verdicts"] for m in R["models"]}
    for m, v in V.items():
        if v is None:
            out.append(f"No verdict is given for {MODEL_NAME[m]}: fewer than two complete stream seeds.")
            continue
        good = {h: [c for c, q in by.items() if q["verdict"] == REP] for h, by in v.items()}
        named = [f"{h} ({', '.join(NAME[c] for c in cs)})" for h, cs in good.items() if cs]
        if named:
            out.append(f"After the gate was fitted again on labeled cells of CIFAR-100-C, the result was found again with {MODEL_NAME[m]}, on synthetic corruptions of one set of test images, for: {'; '.join(named)}.")
        for h, by in v.items():
            bad = [c for c, q in by.items() if q["verdict"] in (NOT, UNTESTABLE)]
            if bad and "secondary" not in RESULTS[h][1]:
                out.append(f"To be stated in the main text and in the abstract, next to the original claim: {h} ({RESULTS[h][0]}) is " + "; ".join(f"{shown(by[c])} for {NAME[c]} with {MODEL_NAME[m]}" for c in bad) + ".")
    if len(R["models"]) == 1:
        out.append(f"The verdicts are those of {MODEL_NAME[R['models'][0]]} only; the second source model has not been read.")
    else:
        for h, by in R["joint"]["verdicts"].items():
            odd = [c for c, q in by.items() if q["verdict"] == "contradictory"]
            if odd:
                out.append(f"{h} ({RESULTS[h][0]}) is contradictory over the two source models for {', '.join(NAME[c] for c in odd)}.")
    return out


def method_sentences(R):
    m = R["models"][0]
    X = R["model_results"][m]
    if "methods" not in X:
        return []
    M, G, out = X["methods"]["main"], X["gate"], []
    for design, rule, tag, words in (("D3", ("cal-few", "cal-regret"), "a", "with an unseen corruption type"), ("D1", ("cal-few", "cal-regret"), "b", "with the types represented")):
        for c in CANDS:
            g = G[c]["designs"][design]
            few = [(q[f"{rule[0]} ({tag})"], k) for k, q in M[c].items()]
            reg = [(q[f"{rule[1]} ({tag})"], k) for k, q in M[c].items()]
            by = {v: [k for q, k in few + reg if q["against"][design]["verdict"] == v] for v in (BETTER, WORSE, TRADE, NONE)}
            lo, hi = (f(few, key=lambda q: q[0]["false_adapt"]) for f in (min, max))
            rl, rh = (f(reg, key=lambda q: q[0]["regret_pp"]) for f in (min, max))
            out.append(f"{NAME[c]}, {words} ({MODEL_NAME[m]}): the gate makes {count(g['false_adapt'])} false ADAPT decisions with a regret of {n(g['regret_pp'], 3)} points. Tuned for few false ADAPT decisions, the published scores make {count(lo[0]['false_adapt'])} ({lo[1]}) to {count(hi[0]['false_adapt'])} ({hi[1]}). "
                       f"Tuned for regret, they have a regret of {n(rl[0]['regret_pp'], 3)} ({rl[1]}) to {n(rh[0]['regret_pp'], 3)} ({rh[1]}). Of these {len(few + reg)} comparisons, {len(by[BETTER])} favour the gate, {len(by[WORSE])} the published score, {len(by[TRADE])} are trade-offs and {len(by[NONE])} are not resolved.")
    return out


def aetta_sentence(R):
    """What a reader must know about AETTA, and which parts of the comparison were not run."""
    I, m = R["info"], R["models"][0]
    if R["gate_only"]:
        return []
    if I["aetta_stream_seeds"][m]:
        return ["In its paper AETTA has an error of 20.15 points for EATA on CIFAR-100-C, against 6.89 for Tent and 6.54 for SAR; a weak row for EATA would be in line with this."]
    return ["AETTA was not run on this benchmark; it is compared on CIFAR-10-C."]


LIMITS = ("All corruptions are synthetic and are made from one set of 10,000 test images; there is no natural shift. The environments are corruption types: they test new corruptions, not new images, so the request for genuinely independent environments is met only in part. "
          "The benchmark was chosen by the authors, and the same kind of shift had given the gate its clearest results before. The gate was fitted on labeled cells of this benchmark, about twice as many for a fold as on CIFAR-10-C; no fitted gate was moved between benchmarks. "
          "All published methods are our implementations of published definitions.")


def paper_sentences(R, tables):
    X, I = R["model_results"][R["models"][0]], R["info"]
    L = [f"% {m}" for m in marks(R)] + ["% Written by analyze_cifar100c.py; all numbers are in analysis.json. Check the wording against the tables before use.", ""]

    def block(title, lines):
        if lines:
            L.extend([f"% --- {title}", *[rf"\rev{{{tex(x)}}}" + "\n" for x in lines]])
    block("the gate: false ADAPT decisions first, then the regret (comments 2 and 3)", summary_lines(R))
    block("the eleven results (comment 4)", verdict_sentences(R))
    if R.get("joint"):
        block("transfer between the source models (comment 4)", [f"{NAME[c]}: {w}. With two models this is an example and no general statement." for c, w in R["joint"]["transfer"]["wording"].items()])
    block("the published methods (comment 5)", method_sentences(R) + aetta_sentence(R))
    poem = []
    if "poem_grid" in X:
        P = X["poem_grid"]
        a = P["all conditions"]["always POEM"]
        short = P["conditions_without_a_step"] - P["without_a_step_with_batch_200"]
        poem.append(f"On the grid POEM makes no step in {short:,} of {P['conditions']:,} conditions, because the delay of 100 samples stops every step on these short streams; those cells do not test the method.{no_step_200(P, 'further conditions with')} Over all conditions it harms {a['harmed']:,} and changes the accuracy by {ci_plain(a['change_pp'])} points on average.")
    if "long_streams" in X:
        for s in ("severity 5", "severity 1", "clean streams"):
            q = X["long_streams"]["main"][s]
            poem.append(f"On long streams ({s}, learning rate 0.001): " + "; ".join(f"{k.split(', rate')[0]} harms {v['online']['harmed']} of {v['online']['conditions']} streams, online change {ci_plain(v['online']['change_pp'])} points" for k, v in q.items()) + ".")
        for s, by in (X["long_streams"].get("rates_poem") or {}).items():
            if s in ("severity 5", "severity 1"):
                poem.append(f"On long streams of {s}, at all six learning rates (no rate was picked on the results): " + "; ".join(f"{k} harms {v['online']['harmed']} of {v['online']['conditions']} streams, online change {ci_plain(v['online']['change_pp'])} points" for k, v in by.items()) + ".")
        poem.append(POEM_RATE + ("; it must be read with the other five rates." if "rates_poem" in X["long_streams"] else f". {NOT_TUNED} {NO_VERDICT}"))
    block("POEM as an adapter (comment 5)", poem)
    if "cag" in X:
        q = [f"{NAME[c]}: " + "; ".join(f"against gate {g}: {v['verdict']} ({count(r['false_adapt'])} false ADAPT against {count(v['gate']['false_adapt'])}, regret {n(r['regret_pp'], 3)} against {n(v['gate']['regret_pp'], 3)})" for x in ("C1", "C2", "C3") for r in list(X["cag"][x][c].values())[:1] for g, v in r["against"].items()) + "." for c in CANDS]
        v = X["cag"]["C4"]["rows"]["CAG-Nest (our implementation, separate pool)"]
        block("the deploy-or-keep rule (Part C)", [*q, f"In its own form the rule deploys in {v['deployed_pct']:.1f}% of the conditions, harms {v['harmed_pct']:.2f}%, and gains {ci_plain(v['gain_pp'])} points over the frozen model. The gate cannot choose among updates or keep single predictions."])
    lost = [p for p in PARTS if p not in I["reading"]["finished"]]
    if lost:
        block("parts that were planned and are not in this reading", ["Planned, but not run or not complete at this reading: " + "; ".join(f"{p} ({WHAT[p]})" for p in lost) + ". Nothing is reported about them."])
    block("limits, to stand where the results are reported", [LIMITS])
    L += ["% --- captions"] + [f"% tab_{t.name}: {t.title}. {t.note}" for t in tables]
    return "\n".join(L) + "\n"
