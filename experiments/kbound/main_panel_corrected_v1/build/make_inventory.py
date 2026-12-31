"""Inventory of every place in the paper sources that rests on one of the two CIFAR-10-C panels.   python3.11 make_inventory.py
Reads mainsrc/ and supp/ (never writes there), MAP_main.md and MAP_supp.md, and writes ../INVENTORY.json and ../INVENTORY.md.

A row is one sentence, one table row, one plot line, or one generated table file. Lines that report a panel result were chosen by reading the sources (LINES);
on each of them every live sentence (struck-out text removed) is a row unless SKIP names it as a definition or as a result of another panel. Every row of
the two maps that concerns these panels must fall into a row; if not, it is added with its own quotation. All quotations are checked: they occur on their line."""
import collections
import json
import re
from pathlib import Path

W = Path(__file__).resolve().parents[1]
REPO = W.parents[2]
BK = REPO / "KBound_Revision_R1_Final/_work_backup"
PW = BK / "paper_work"
C, R, U, X, T, B = "core", "r1_tables", "rules", "unseen_types", "transfer", "controls"      # groups; X = unseen types, U = rules

# file: {line or (first, last): default group}
LINES = {
    "mainsrc/main.tex": {69: C},
    "mainsrc/sec1_intro.tex": {21: R, 30: C, 31: U, 32: T, 33: X},
    "mainsrc/sec4_frontier.tex": {162: R, 164: R, (173, 177): R, (181, 183): R, 185: R},
    "mainsrc/sec6_kga.tex": {9: R},
    "mainsrc/sec7_protocols.tex": {7: C, 55: C},
    "mainsrc/sec8_results.tex": {5: C, 7: X, (17, 19): C, 24: C, 26: C, 28: C, 45: C, 48: C, 51: C, 55: C, 63: C, (73, 75): C, 84: C, 86: U, 88: R, 90: R, 92: U,
                                 (102, 107): C, 180: C, 182: C, 184: R, 186: X, 188: X, (198, 200): C, 216: X, (222, 226): T, (234, 239): T, 247: T},
    "mainsrc/sec9_limitations.tex": {7: B, 9: C},
    "mainsrc/sec10_conclusion.tex": {9: R, 11: C},
    "supp/suppB.tex": {183: C, 187: C, (193, 201): C, 208: C, (214, 222): C, 397: U, 417: B},
    "supp/suppC_F.tex": {17: C, 18: C, 37: R, 38: T, 39: B, 40: B, 67: X, 73: C, (85, 87): C, 116: C, (126, 128): C, 135: C, (147, 164): C},
    "supp/suppG_K.tex": {19: C},
    "supp/suppL_S.tex": {63: C, 65: C, (86, 91): C, 127: C, 131: C, 139: C, (149, 151): C, 235: C, 237: C, (252, 254): C, (268, 270): C, (283, 285): C},
    "supp/suppR.tex": {4: C, 12: R, 17: R, 19: R, 21: R, 25: R, 27: R, 31: R, 36: X, 38: R, 141: R, 150: R, 152: T, 156: C, 165: R, 167: R, 169: R, 240: R, 242: R, 244: R, 246: R},
    "supp/suppN.tex": {4: C, (18, 25): B, 30: B, 32: B, 38: B, 103: B, 105: B, 136: B, 140: B, 145: B, 158: T, 160: T, 162: T, 170: T, 182: T, 184: T, 188: T, 196: B,
                       203: X, 208: X, 210: X, 216: T, 218: X},
    "supp/suppN2.tex": {8: U, 20: U, 22: U, 24: U, 45: X, 58: X, 63: X, 65: X, 80: U, 85: U, 87: U, 96: X, 101: X, 103: X, 111: X, 113: X, 115: X, 117: X, 121: X, 128: T,
                        130: T, 136: T},
    "supp/suppT.tex": {219: U, 223: U},
}
# (file or "", text in the sentence, group): exceptions to the default group of a line
OWNER = [
    ("main.tex", "point predictor made", U), ("main.tex", "Pooled inclusion of 90", T), ("main.tex", "A radius from held-out", X),
    ("sec10_conclusion.tex", "Its point predictor", U), ("sec10_conclusion.tex", "pooled inclusion was near nominal", T), ("sec10_conclusion.tex", "A radius from types", X),
    ("sec1_intro.tex", "For all three it also had lower regret", U), ("sec8_results.tex", "severity~1 accounts for", R),
    ("sec8_results.tex", "from 88, 70 and 142", U), ("sec8_results.tex", "with the radius taken from held-out types", X),
    ("sec8_results.tex", "on all nine panels of Supplementary", R), ("sec8_results.tex", "only above $\\lambda = 5.5$", R), ("sec8_results.tex", "On the random-cell panels, against", R),
    ("sec8_results.tex", "Interval inclusion is where", C), ("sec8_results.tex", "50.51--60.69", C), ("sec8_results.tex", "calibrates on independently held-out", C), ("sec8_results.tex", "10\\% conditional group-risk", C),
    ("sec8_results.tex", "20\\% sensitivity", C), ("sec8_results.tex", "Budgets from past labeled", B), ("sec8_results.tex", "radius from held-out types & CIFAR", X),
    ("sec8_results.tex", "Random cells & CIFAR", C), ("sec8_results.tex", "(radius from seen types) & CIFAR", R),
    ("suppB.tex", "Over 100 alternative", X), ("suppB.tex", "Under the prior policy", C), ("suppB.tex", "on 93--97\\% of cells", R), ("suppB.tex", "compares KGA with two", C),
    ("suppC_F.tex", "(six-way) and changes under", C), ("suppC_F.tex", "0 to 3 false adaptations for Tent, 0 to 1", X), ("suppC_F.tex", "100 other fold", X),
    ("suppR.tex", "the CIFAR-10-C range is 2.3", U), ("suppR.tex", "0 to 3 false", X), ("suppN.tex", "In the 20 refits", B), ("suppN.tex", "20 refits of Table", B),
    ("suppN.tex", "covered 93--97", R), ("suppN2.tex", "0 to 3 false", X), ("suppN2.tex", "5.5--11.4", U),
]
# sentences of the chosen lines that carry no result of the two panels: definitions, designs, other panels
OTHER = re.compile(r"ImageNet|RxRx1|Office-Home|CCT-20|Camelyon|CIFAR-10\.1|iWildCam|PACS|So2Sat|checkpoint row|natural shift|natural-shift")
PANEL = re.compile(r"CIFAR(?:--|-)10(?:--|-)C|CIFAR EATA|CIFAR SAR|CIFAR Tent|CIFAR updates|six[- ]type|six types|15[- ]type|15 types|six (?:grid )?panels|nine panels|both grids|two grids|all six panels|either (?:grid|benchmark)|grid panel|other five|those panels|three-to|primary panel|six-panel|all three CIFAR")
SKIP = [r"^For the controlled study", r"^\\rev\{A condition combines", r"^Each cell adapts the source", r"^The frozen model is evaluated with its stored", r"^The seeds change the order", r"^We refitted the current gate",
        r"^\\rev\{The panel had already", r"^Independent cluster gaps", r"^We enumerated every sign", r"^We also report a retrospective Holm", r"^For KGA the corresponding", r"^The radius involves a", r"^The paired-transport certificate", r"^Changing the adapter, the checkpoint.*zz",
        r"^\\rev\{Whether to serve", r"^For binary classification", r"^A strict decision", r"^Knowability-Guided", r"^\\rev\{For the declared binary", r"^These binary statements", r"^Two things can block", r"^An abstention by KGA",
        r"^Causally, nothing", r"^Two diagnostics are easy", r"^Table~\\ref\{tab:inclusion\} keeps", r"^Table~\\ref\{tab:baselines\} sets", r"^These are our own implementations", r"^Its margin \$M", r"^The superscript", r"^Supplementary Proposition~S7",
        r"^According to our records this recipe", r"three independently trained checkpoints was scored", r"^Inclusion was 92\.6", r"^With three checkpoints of one", r"^\\rev\{Direct comparisons", r"^On simulated binary worlds", r"^When the residual grew",
        r"^Each rule loses its guarantee", r"^Zheng et al", r"^KGA should be calibrated", r"^To comprehensively evaluate", r"^Table~\\ref\{tab:nine-rules\} reports", r"^Section~\\ref\{sec:add-margin\} evaluates", r"^\\caption\{\\rev\{Where KGA", r"^The first group differs",
        r"^Each row names", r"^Inclusion is the share", r"^Wrong / committed", r"^Retrospective analyses of opened", r"^Counts are for one stored", r"^The repository also retains", r"^They are not executions", r"^For local decision rules", r"^K-Bound characterizes", r"^Setting \$\\beta",
        r"^They represent the operational", r"^This estimation route", r"^It rests on the assumption", r"^A credible budget", r"^An earlier draft used", r"^They do not corroborate", r"^The So2Sat", r"^The two pilots", r"^Details are in Supp",
        r"^\$A\+F\+U", r"^Policy|^Rule &", r"^\$\\FF?A?[uc]", r"^All rows", r"^Lower regret", r"^Current outcome", r"^This section reports", r"^Those that use real records", r"^The small natural", r"^Section~\\ref\{sec:fur-severity\} gives such"]
SKIP += [r"^\\addlegendentry", r"^Regret is mean accuracy", r"^A/F/U are", r"^Commitment \$=", r"^Denominators:", r"^Positive benefit captured", r"^\\times 721", r"As in Table~\\ref\{tab:nine-rules\}", r"^\\rev\{; the role of joint", r"^\\rev\{candidate-by-baseline",
         r"^The full inference spec", r"^Auxiliary artifacts", r"^\(3\)|^\(4\)", r"^ResNet-50", r"^ResNet-18, Tent", r"^Evaluated under Protocol~A", r"^Bonferroni adjustment", r"^With \$n\$ exposed", r"^These records bind", r"^That declared benchmark", r"^\\rev\{Supplementary Section~S21",
         r"^In the same stream seed, 99", r"^The clearest is a pair", r"^Their mean evidence", r"^The test on these features", r"^The two other pairs", r"^Interpolating to the middle", r"^With 20 calibration cells", r"^Third, the three pairs", r"^The paired conditions also", r"^Second, ``indist",
         r"^Regret and gaps are in", r"^Regret is in percentage points\.$", r"^Regret and differences are", r"^In the rows ``copies", r"^Ranges over assignments", r"^The intervals rest on few", r"^The nine blocks share", r"^A bullet marks", r"^This is the short form", r"^On the benefit scale the full",
         r"^At \$w = 1\$ it is the point", r"^The point rule adapts if", r"^\$B\$ is the measured", r"^The scored corruption type is absent", r"^Always adapt uses no", r"^The ATC-style gate is our own", r"^Taking residuals from whole", r"^The construction is not new", r"^The four external gates are those",
         r"^D[123]b? (holds|divides|is a leave)", r"^A positive difference means", r"^The per-seed study is that", r"^Comparisons with published", r"^This comparison is with the point", r"^There is one source checkpoint", r"^The splits share cells", r"^Every scored type is present", r"^Rows in italics", r"^False A counts|^False \\\\ADAPT\{\} has",
         r"^Regret is the mean of", r"^Harm and false adaptation are", r"^\$R\^2\$ is computed", r"^The bootstrap intervals do not", r"^Cross-fitting by cell can therefore", r"^\\paragraph", r"^First, the point rule is restricted", r"^Second, the unrestricted point rule and KGA are", r"^The gap is the comparator"]
SKIP += [r"^With online SAR it kept", r"^For SAR always-adapt \(0\.02", r"^Always-freeze \(3\.189\)", r"Random-cell panels in which 99"]
SKIP = re.compile("|".join(SKIP))
FORCE = re.compile(r"^In the third group coverage failed|^SAR's 10\.5|^Several values depend too much|gives such a case: with severity")      # name another panel too, but rest on the main panel
PANEL_OF = [("The grid comes from an exploratory", "15-type grid"), ("For Tent it had lower regret than all four with", "15-type grid"), ("On its worst type the share was", "both"), ("They also do so for Tent against", "both"), ("Six or 15 types that are not", "both"),
            ("No false adaptation on six or 15", "both"), ("No false adaptation on 6 or 15", "both"), ("its inclusion by type goes down to 34", "both"), ("Top: a false", "both"), ("Bottom: cells on which", "both"), ("What the interval buys and what it costs, by corruption type, on the two", "both"),
            ("(2,160 and 1,350 cells", "both"), ("Computed with scikit-learn 1.9.0, as Tables", "both"), ("The point rule with the type held out", "both"), ("With the type held out, the point rule had", "both"), ("KGA with the radius from held-out types adapts on", "both"),
            ("The point prediction had the wrong sign on only", "main panel"), ("The interval buys fewer", "both"), ("Percentile bootstrap and Student", "both"), ("on single types it reached 25", "both"), ("The held-out-type radius is not what", "both"), ("The direction holds by", "both")]
MUST = re.compile(r"\d|KGA|regret|inclusion|false|interval|exclude|gate|rule|SAR|Tent|EATA|calibrat|adapt|seed|panel|grid|advantage|type", re.I)
SCRIPT = {C: "canonical chain (scripts/reconcile_result_panels.py and the scripts after it) or the calibration-value chain", R: "revision_r1 e1, e2, e8, e9, e11; r5 s1", U: "revision_r4 rule_comparison.py; r5 s8, s11, s15",
          X: "r5 s5, s9, s7, s10, s12", T: "revision_r2 c3; revision_r3 t1; r5 s3, s13", B: "revision_r2 c1, c2; revision_r3 t2; necessity_nn.py; beta_sweep.py; episode_beta.py; r5 s2"}
SRC6, SRC15 = "results/reconciled_panels_v1/source/cifar10c/", "results/win_hunt_v5/cifar10c_aggr/"
FINE = [("Holm|sign-flip|S20|family bootstrap", "analyze_current_policy_cluster_inference.py"), ("S7,|Table 7|S21", "build_current_policy_interval_diagnostics.py"), ("Table 8|S11|S12", "replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py"),
        ("Table 11|S30|S31|S32|S33|matched exposure, Tent|S64", None), ("S34|factor", "e1_coverage_factorial.py"), ("S35|margin 0", "e2_fixed_margin.py"), ("S41|S20.8", "e8_heldout_family_reliability.py"), ("S42", "e9_matched_exposure_cost.py"),
        ("S46|e11|real budgets|same figure", "e11_frontier_real_grid.py"), ("r5 s1|rule audit", "s1_frontier_commit_audit.py"), ("S58|S59", "rule_comparison.py"), ("S68", "s11_cost_weighted_rule.py"), ("s15|matched exposure", "s15_gates_matched_exposure.py"),
        ("S56|100 fold", "s5_fold_assignment_sensitivity.py"), ("S61|S62|random divisions|design D2", "s7_unseen_type_designs.py"), ("S65", "s10_few_cluster_intervals.py"), ("S66", "s12_interval_value_by_type.py"),
        ("S52", "c3_heldout_severity.py"), ("S53", "t1_transfer_map.py, s3_split_sensitivity.py"), ("S67", "s13_severity_cover_test.py"), ("S49", "necessity_nn.py"), ("S50", "episode_beta.py, s2_episode_budget_ranges.py"), ("S51", "c1_label_shuffle.py, c2_noise_features.py"), ("S55", "t2_seed_sensitivity.py")]
# generated files: file, table, group, script, lines with cells of the two panels, other panels in the same file
GEN = [("tab_e1", "S34", R, "e1_coverage_factorial.py", "5-8, 10-13, 15-18", ""), ("tab_e2", "S35", R, "e2_fixed_margin.py", "7-9", "10-12 ImageNet-C (removed)"), ("tab_e8", "S41", R, "e8_heldout_family_reliability.py", "5-10, 12-17, 19-24", ""),
       ("fig_e8", "Figure S2", R, "e8_heldout_family_reliability.py; points printed by build/fig_coordinates.py", "2-4", ""), ("tab_e9", "S42", R, "e9_matched_exposure_cost.py", "7-9, 11-13", "15-17 ImageNet-C (removed)"),
       ("tab_e11", "S46", R, "e11_frontier_real_grid.py", "5-10, 12-17, 19-24", ""), ("tab_n3", "S50", B, "episode_beta.py, s2_episode_budget_ranges.py", "5-12", "14-19 ImageNet-C (removed)"),
       ("tab_n4", "S51", B, "c1_label_shuffle.py, c2_noise_features.py", "5-8, 10-13, 15-18", ""), ("tab_n5", "S52", T, "c3_heldout_severity.py", "5-13", "15-26 ImageNet-C (removed)"), ("tab_n6", "S53", T, "t1_transfer_map.py, s3_split_sensitivity.py", "7, 9-15", ""),
       ("tab_n8", "S55", B, "t2_seed_sensitivity.py; published columns from the canonical panel", "7-12", ""), ("tab_n10", "S56", X, "s5_fold_assignment_sensitivity.py, s9_duplicate_cells.py", "8-10, 27-29, 46-48", "ImageNet-C rows (removed)"),
       ("tab_n11", "S58", U, "rule_comparison.py", "5-16, 18-29, 31-42", ""), ("tab_n14", "S61", X, "s7_unseen_type_designs.py", "8-23, 26-41, 44-59", ""), ("tab_n15", "S62", X, "s7_unseen_type_designs.py", "8-23, 26-41, 44-59", ""),
       ("tab_n17", "S64", U, "s8_other_panels_and_corrections.py; per-seed break-even rows from e9", "8-16, 37-40 (first three value columns)", "18-26 and the last three columns of 37-40 ImageNet-C (removed)"),
       ("tab_n18", "S65", X, "s10_few_cluster_intervals.py", "8-28, 31-39, 42-50, 53-58", ""), ("tab_n19", "S66", X, "s12_interval_value_by_type.py", "11-15, 18-22, 25-29, 40-42", ""), ("tab_n20", "S67", T, "s13_severity_cover_test.py", "7-12, 14-19, 21-26", ""),
       ("tab_n21", "S68", U, "s11_cost_weighted_rule.py", "8-13, 31-36", "ImageNet-C rows (removed)")]


def live(s):
    out, i = [], 0
    while i < len(s):
        if s.startswith((r"\del{", r"\moved{"), i):
            k, d = s.index("{", i), 0
            while k < len(s):
                if s[k] == "\\":
                    k += 2
                    continue
                d += (s[k] == "{") - (s[k] == "}")
                if d == 0:
                    break
                k += 1
            out.append("\x00" * (k + 1 - i))
            i = k + 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def sentences(s):
    return [x.strip() for x in re.split(r"(?<=[.?!}])\s+(?=[A-Z\\$(])(?!\\ADAPT|\\FREEZE|\\ABSTAIN|\\adapt|\\freeze|\\abstain|\\ref|\\cite)|\x00+", live(s)) if x.strip()]


def map_rows():
    for f, d in (("MAP_main.md", "mainsrc"), ("MAP_supp.md", "supp")):
        for l in (BK / "passB" / f).read_text().splitlines():
            m = re.match(r"\| (\d+) \| ([\w.]+\.tex):(\d+) \| (.*)", l)
            if m:
                c = [x.strip() for x in re.split(r"(?<!\\)\|", m[4])]
                yield dict(id=f"{f[4:8]}:{m[1]}", file=f"{d}/{m[2]}", line=int(m[3]), quote=re.search(r"`(.*?)`", c[0])[1].replace(r"\|", "|"), rests=c[1], cls=c[2])


def fine(rests, group):
    hits = [s for p, s in FINE if s and re.search(p, rests)]
    return ("; ".join(dict.fromkeys(hits)) + " (group chain: " + SCRIPT[group] + ")") if hits else SCRIPT[group]


rows = []
text = {}
for f, spec in LINES.items():
    L = text[f] = (PW / f).read_text().splitlines()
    for k, g in spec.items():
        for n in range(k, k + 1) if isinstance(k, int) else range(k[0], k[1] + 1):
            for s in sentences(L[n - 1]):
                if not FORCE.search(s) and (len(s) < 12 or not MUST.search(s) or SKIP.search(s) or (OTHER.search(s) and not PANEL.search(s))):
                    continue
                own = next((o for a, t, o in OWNER if f.endswith(a) and t in s), g)
                rows.append(dict(file=f, line=n, quote=s if len(s) <= 260 else s[:260], _full=s, group=own, kind="table row or plot line" if s.count(" & ") > 2 or r"\addplot" in s or s.startswith("(0") else "number" if re.search(r"\d", re.sub(r"\\(ref|cite|label)\{[^}]*\}|S\d+(\.\d+)*|CIFAR(--|-)10(--|-)C|Table~\d+", "", s)) else "statement", map_ids=[]))
want = [m for m in map_rows() if m["cls"] == "A" or re.search(r"15-type|15 types|15 corruption", m["rests"] + m["quote"])
        or m["id"] in {"main:12", "main:39", "main:69", "main:75", "main:78", "main:79", "main:81", "main:205", "main:208", "main:37", "main:216", "supp:156", "supp:268", "supp:270", "supp:284", "supp:318", "supp:319", "supp:321", "supp:324", "supp:325", "supp:330",
                       "supp:340", "supp:343", "supp:357", "supp:359", "supp:363", "supp:372", "supp:380", "supp:390", "supp:394", "supp:418", "supp:419", "supp:422", "supp:447", "supp:453"}]
added = []
gen = {f"supp/{g[0]}.tex": g for g in GEN}
for m in want:
    if m["file"] in gen:
        continue
    hit = [r for r in rows if r["file"] == m["file"] and r["line"] == m["line"] and m["quote"] in r["_full"]]
    if hit:
        hit[0]["map_ids"].append(m["id"])
        hit[0]["rests"] = "; ".join(filter(None, [hit[0].get("rests"), m["rests"]]))
    else:
        added.append(m)
        t = m["rests"] + m["file"]
        g = {"supp:151": X, "supp:152": T, "supp:191": X, "supp:355": T, "supp:343": T}.get(m["id"]) or (R if re.search("S46|S42", t) else B if re.search("S49|S50|S23.1|S23.6", t) else X if re.search("S56|15", t) else C)
        rows.append(dict(file=m["file"], line=m["line"], quote=m["quote"], _full=m["quote"], group=g, kind="added from the map", map_ids=[m["id"]], rests=m["rests"]))
for f, (name, tab, g, script, lines, other) in gen.items():
    L = text[f] = (PW / f).read_text().splitlines()
    n = int(re.match(r"\d+", lines)[0])
    rows.append(dict(file=f, line=n, lines=lines, quote=L[n - 1][:200], _full="", group=g, kind="generated table or figure", table=tab, script=script + ("" if name == "fig_e8" else "; written by revision_r1/make_tables.py" if name.startswith("tab_e") else "; written by revision_r5_paper_support/make_tables.py"),
                     map_ids=[m["id"] for m in want if m["file"] == f], other_panels_in_the_file=other))
order = {f: i for i, f in enumerate([*LINES, *(x for x in text if x not in LINES)])}
rows.sort(key=lambda r: (order.get(r["file"], 99), r["line"]))
for i, r in enumerate(rows, 1):
    r["id"] = f"I{i:03d}"
    L = text.get(r["file"]) or (PW / r["file"]).read_text().splitlines()
    assert r["quote"] in L[r["line"] - 1], r
    t = r["_full"] + r.get("rests", "") + r.get("table", "")
    both = bool(re.search(r"both grids|either grid|all six panels|S66|S65|panels, all but", t)) and r["group"] == X
    p15 = bool(re.search(r"15[- ]type|15 types|15 corruption|S62|fifteen|second, exploratory", t))
    r["panel"] = "both" if both or (p15 and re.search(r"six[- ]type|six types", t)) else "15-type grid" if p15 else "main panel"
    r["panel"] = next((v for q, v in PANEL_OF if q in t), r["panel"])
    r.setdefault("script", fine(r.get("rests", ""), r["group"]))
    r["input"] = [SRC6] * (r["panel"] != "15-type grid") + [SRC15] * (r["panel"] != "main panel")
    r["mixes_other_panel"] = bool(OTHER.search(r["_full"]) and PANEL.search(r["_full"])) or bool(r.get("other_panels_in_the_file")) or bool(re.search(r"six (grid )?panels|nine panels|every grid panel|those panels", r["_full"]))
    r.pop("_full"), r.pop("rests", None)
rows = [{k: r[k] for k in ("id", "group", "panel", "file", "line", "lines", "table", "kind", "quote", "script", "input", "mixes_other_panel", "other_panels_in_the_file", "map_ids") if k in r} for r in rows]
count = collections.Counter(r["group"] for r in rows)
(W / "INVENTORY.json").write_text(json.dumps(dict(note="paths of files relative to KBound_Revision_R1_Final/_work_backup/paper_work/; inputs relative to experiments/kbound/ of a tree. map_ids: rows of MAP_main.md / MAP_supp.md",
                                                  rows_by_group=dict(count), map_rows_concerned=len(want), map_rows_added_by_their_own_quotation=[m["id"] for m in added], rows=rows), indent=1) + "\n")
print(len(rows), dict(count), collections.Counter(r["panel"] for r in rows), collections.Counter(r["kind"] for r in rows))
print("map rows concerned", len(want), "added:", [(m["id"], m["file"], m["line"], m["quote"][:60]) for m in added])
short = lambda s: s.replace("|", "\\|").replace("`", "'")
md = [(W / "build/INVENTORY_HEAD.md").read_text().rstrip() if (W / "build/INVENTORY_HEAD.md").exists() else "", ""]
for g in (C, R, U, X, T, B):
    md += [f"## Group `{g}`: {count[g]} rows", "", f"Scripts: {SCRIPT[g]}.", "", "| Id | Place | Panel | Locating quotation | Script | Mixed |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r["group"] == g:
            q = r["quote"] if len(r["quote"]) <= 150 else r["quote"][:150]
            where = f"{r['file'].split('/')[1]}:{r.get('lines', r['line'])}" + (f" ({r['table']})" if "table" in r else "")
            md.append(f"| {r['id']} | {where} | {r['panel']} | `{short(q)}` | {short(r['script'].split(' (group chain')[0]) if '(group chain' in r['script'] or 'table' in r else 'group chain'} | {'yes' if r['mixes_other_panel'] else ''} |")
    md.append("")
(W / "INVENTORY.md").write_text("\n".join(md))
