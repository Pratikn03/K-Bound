#!/usr/bin/env python3
"""LaTeX tables and number files for the analyses added in revision.

STATUS. The analyses summarized here are retrospective and descriptive. They were
added in revision, after the primary results were known. This script computes no new
statistic: it reads saved result JSON files, formats them, and takes minima, maxima
and sums over candidates. It has no randomness and uses only the standard library.

Output in tables/ (tabular environments only; no caption, no table environment):
  tab_n3.tex   Table S50  budget estimated from past labeled deployments
  tab_n4.tex   Table S51  negative controls
  tab_n5.tex   Table S52  held-out severity
  tab_n6.tex   Table S53  CIFAR-10-C calibration by held-out factor
  tab_n7.tex   Table S54  the same for ImageNet-C
  tab_n8.tex   Table S55  primary design: ten regressor seeds and ten fold splits
  tab_n9.tex   Table S57  accuracy-scale rule on ImageNet-C
  tab_n10.tex  Table S56  six grid panels under other fold assignments
  tab_n11.tex  Table S58  nine decision rules, CIFAR-10-C
  tab_n12.tex  Table S59  nine decision rules, ImageNet-C
  tab_n13.tex  Table S60  Office-Home rules, two designs
  tab_n14.tex  Table S61  unseen corruption types, six-type CIFAR-10-C grid
  tab_n15.tex  Table S62  the same for the 15-type grid
  tab_n16.tex  Table S63  RxRx1 and CIFAR-10.1
  tab_n17.tex  Table S64  weighted loss at harm weights 1, 5 and 20
  tab_n18.tex  Table S65  headline contrasts: percentile bootstrap beside a t interval
  tab_n19.tex  Table S66  false adaptations by corruption type, and wrong signs of the prediction
  tab_n20.tex  Table S67  a severity covered in calibration only through other corruption types
  tab_n21.tex  Table S68  cost-weighted gate at harm weights 5 and 20
  table12_rows.json       every cell of the main paper's Table 12, with its source
  fig3_coordinates.json   plotted points of the main paper's Figure 3

Tables S56 and S58 to S68 give regret, loss and gaps in percentage points. A gap in S56 to S65
is always the other rule minus KGA: positive means KGA is lower. The gap in S68 is the point rule
minus the cost-weighted gate: positive means that gate is lower. An interval end printed as 0.000
must not be read as excluding zero.

Notes a caption must carry:
  tab_n3      brackets are the lowest and highest mean coverage over the held-out
              levels (over the three repeats for the random split). They are ranges,
              not confidence intervals.
  tab_n6, n7  "strict" = the scored cell's semantic group is also absent from fitting
              and calibration. Ranges are over 30 development splits, stored split not
              included. In the reference row, marked with a dagger, they are over ten
              fold assignments, stored one included. SAR with the corruption type held out
              is 49.5% here (macOS run) and 50.5% in Tables 11, 12 and S41 (Linux run).
              In tab_n7 the reference rows of EATA and SAR contain exact duplicate cells.
  tab_n8      the published run and the reruns used different library versions; in the
              reruns the regressor seed or the fold split changes, never both. The ten seeds
              are 1 to 10; seed 0 is not among them.
  tab_n9      "Rule" is the accuracy-scale rule; "Within" is the share of cells whose
              residual is within the budget. KGA is fitted and calibrated without the
              scored corruption type, per stream seed (9 calibration cells) or on the
              pooled seeds. Always-adapt does not depend on the variant.
  tab_n10     "Copied cells" have the same features and benefit as another cell of their
              stream seed. "Copies together" keeps such cells in one fold and one role; its
              90.5% is 84 to 93% under other grouping rules. Ranges over assignments are not
              confidence intervals. "Stored" is the tabulated run, with its percentile among
              the assignments. The coarse unit is the corruption type (6) on CIFAR-10-C and
              the noise-by-severity block (9) on ImageNet-C. No interval over conditions is
              printed for the panels with copies, because it counts copies as separate units.
              A t interval over the nine blocks includes zero for SAR against always freeze.
              Fewer false adaptations with copies together go with fewer ADAPT decisions.
  tab_n11, n12  intervals resample corruption types (6; only 3 on ImageNet-C). Rows in
              italics calibrate the gate on the cells KGA used. The gates are our own
              versions, not the published methods. The ImageNet-C KGA rows of EATA and SAR
              are the stored run, in which copies of scored cells were used for calibration.
  tab_n13     regressor seed 0 of the rerun with scikit-learn 1.9.0, not the tabulated run of
              Table S44 (there: 1 non-beneficial update in 67). Parentheses are the range over
              100 regressor seeds. Intervals resample 18 domain-composition-regime cells or
              14 candidates, at seed 0.
  tab_n14, n15  D1 random cells; D2 type held out, radius from types also used in fitting; D3
              type held out, radius from types held out of the fit; D3b disjoint fitting and
              calibration types, 20 divisions (in its first row "by type" is the mean lowest and
              mean highest type). D2 is not the split of Table 11. Intervals resample corruption
              types (6 or 15). The tuned thresholds were chosen after the fact. The 15-type grid
              is from an exploratory campaign; its SAR configuration is not the reference one.
  tab_n16     scikit-learn 1.8.0 refit, which reproduces the stored decisions and radii. With
              1.9.0 only the RxRx1 FREEZE/ABSTAIN counts (456/624) and the CIFAR-10.1 SAR row
              change; both SAR rows are given. KGA never adapts on RxRx1 or for Tent on
              CIFAR-10.1, so always freezing has the same advantage over the gates there.
              Intervals resample checkpoint-by-stream-seed clusters (15; 5 per checkpoint) or 12
              base conditions.
  tab_n17     losses are from the pooled-seed study behind Table 11 (corruption type held out;
              scikit-learn 1.8.0 refit, equal to the stored summary). Weight 5 was the primary
              weight. Intervals resample corruption types (6; 3 on ImageNet-C). Break-even
              weights come from the stored summaries. Those marked with a double dagger rest on
              random cells with exact duplicates. "none": the point rule accepted no harm.
  tab_n18     gap = comparator minus KGA in regret (last group: point rule minus KGA in weighted
              loss, KGA with the scaled radius), so a negative gap is against KGA. A bullet marks
              contrasts for which both 95% intervals exclude zero. t interval: mean of the k
              corruption-type gaps +/- t(k-1, 0.975) sd / sqrt(k). It assumes roughly normal,
              independent type means and is itself only a reference. No interval is adjusted for
              multiplicity. The fixed-policy intervals of the first group are those of Table S20;
              Table S58 used another bootstrap seed (ends differ by up to 0.08). The harm-weight
              rows are from the scikit-learn 1.8.0 refit, as in Table S64.
  tab_n19     scored type absent from the fit in every fitted rule; scikit-learn 1.9.0, as in Tables S61
              and S62. The worst type was found after seeing the outcomes, so its share is biased upwards
              and has no interval; a dagger marks three tied types (elastic transform, snow, zoom blur).
              KGA with the held-out-type radius has the point rule's predictor, so its ADAPT cells are a
              subset of the point rule's; KGA with the usual radius has another predictor. Wrong sign =
              prediction > 0 with B <= 0, or prediction <= 0 with B > 0. The point rule has the lower
              regret on all six panels. The 15-type grid is exploratory.
  tab_n20     mean [minimum, maximum] over the 20 choices of three cover types. The 20 splits share cells:
              the ranges are not confidence intervals. The point rule uses the predictor of the arm (the
              same in B and B2). Every scored type is present at the other severity in every arm.
  tab_n21     same records, folds, predictions and radii as Table S64 (scikit-learn 1.8.0). At weight 1 the
              gate is the point rule, so no row is given. Intervals resample six corruption types on
              CIFAR-10-C and nine noise-by-severity blocks on ImageNet-C (Table S64: three noise types).
              The ImageNet-C panels of EATA and SAR contain exact copies of cells.

Sources are the result folders of revision_r1, revision_r2_controls,
revision_r3_transfer_map, revision_r4_rule_comparison,
frontier_sweep_v1/rerun_current_panels and this folder. Three
published numbers have no copy there and are read from public files: the primary-panel
counts and regret (canonical_panel_results.json), their interval inclusion
(current_policy_interval_diagnostics.json) and the checkpoint row of Table 11
(calibration_value_summary.json).

Run from the repository root (under one second):
  python3.11 experiments/kbound/revision_r5_paper_support/make_tables.py [OUTDIR]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KB = HERE.parent
REPO = KB.parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "tables"

NAME = {"tent": "Tent", "eata": "EATA", "sar": "SAR"}
CANDS = tuple(NAME)
R1 = "experiments/kbound/revision_r1/results/"
R2 = "experiments/kbound/revision_r2_controls/results/"
R3 = "experiments/kbound/revision_r3_transfer_map/results/"
R4 = "experiments/kbound/revision_r4_rule_comparison/rule_comparison.json"
R5 = "experiments/kbound/revision_r5_paper_support/results/"
EPISODE = "experiments/kbound/frontier_sweep_v1/rerun_current_panels/beta_estimability/episode_beta_results.json"
CANONICAL = "experiments/kbound/results/reconciled_panels_v1/canonical_panel_results.json"
DIAGNOSTICS = "docs/research/kbound/paper/generated/current_policy_interval_diagnostics.json"
CALIBVALUE = "docs/research/kbound/next_phase/table_sources/calibration_value_summary.json"
T1, T2, T3 = R3 + "t1_transfer_map.json", R3 + "t2_seed_sensitivity.json", R3 + "t3_frontier_imagenetc.json"
S2, S3, S4 = R5 + "s2_episode_budget_ranges.json", R5 + "s3_split_sensitivity.json", R5 + "s4_natural_seed_sweep.json"
S5, S6, S7 = R5 + "s5_fold_assignment_sensitivity.json", R5 + "s6_officehome_rules.json", R5 + "s7_unseen_type_designs.json"
S8, S9 = R5 + "s8_other_panels_and_corrections.json", R5 + "s9_duplicate_cells.json"
S10, S11 = R5 + "s10_few_cluster_intervals.json", R5 + "s11_cost_weighted_rule.json"
S12, S13 = R5 + "s12_interval_value_by_type.json", R5 + "s13_severity_cover_test.json"


def load(rel):
    return json.loads((REPO / rel).read_text())


def body(spec, head, rows):
    r"""Lines of one tabular; \midrule entries in `rows` are kept without a row end."""
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *head, r"\midrule"]
    lines += [r if r == r"\midrule" else r + r" \\" for r in rows]
    return [*lines, r"\bottomrule", r"\end{tabular}"]


def tabular(name, spec, head, rows):
    (OUT / name).write_text("\n".join(body(spec, head, rows)) + "\n")


def stacked(name, *parts):
    """Write several tabulars (spec, head, rows) below each other, as one box that can be resized."""
    lines = [r"\begin{tabular}{@{}c@{}}"]
    for i, part in enumerate(parts):
        lines += ([r"\\", r"\noalign{\vskip 10pt}"] if i else []) + body(*part)
    (OUT / name).write_text("\n".join([*lines, r"\end{tabular}"]) + "\n")


def signed(x, d=3):
    """Signed number in math mode; a value that rounds to zero has no sign."""
    s = f"{x:+.{d}f}"
    return f"{0:.{d}f}" if float(s) == 0 else f"${s}$"


def interval(lo, hi, d=3):
    return f"[{signed(lo, d)}, {signed(hi, d)}]"


def block(title, width):
    return rf"\multicolumn{{{width}}}{{l}}{{\emph{{{title}}}}}"


def grouped(rows_by_group):
    """Join groups of rows with a rule between them."""
    out = []
    for i, rows in enumerate(rows_by_group):
        out += ([r"\midrule"] if i else []) + rows
    return out


# ---------------------------------------------------------------- S50
def tab_n3():
    summary = load(EPISODE)["summary"]
    ranges = {(r["benchmark"], r["margin"], r["protocol"]): r for r in load(S2)["rows"]}
    axes = ("RAND", "LOSO", "LOPROT", "LOBATCH", "LOMO", "LOCO", "LOSTR", "LOSEV")

    def cell(r):
        return f"{100 * r['pooled_coverage']:.1f} [{100 * r['level_range'][0]:.1f}, {100 * r['level_range'][1]:.1f}]"

    groups = []
    for ds, label in (("cifar10c", "CIFAR-10-C"), ("imagenetc", "ImageNet-C")):
        rows = []
        for ax in axes:
            if (ds, "GBRT", ax) not in ranges:
                continue
            atc, gbm, s = ranges[ds, "ATC-style", ax], ranges[ds, "GBRT", ax], summary[f"{ds}|M_gbm|{ax}"]
            assert abs(s["coverage_pooled"] - gbm["pooled_coverage"]) < 1e-12
            rows.append(f"{label} & {gbm['held_out']} & {cell(atc)} & {cell(gbm)} & {100 * s['yield_mean']:.1f} & "
                        f"{100 * s['coverage_weighted_mean']:.1f} & {100 * s['yield_weighted_mean']:.1f}")
        groups.append(rows)
    tabular("tab_n3.tex", "llrrrrr",
            [r"Benchmark & Differs between history and deployment & Linear margin & GBRT margin & Yield & Weighted coverage & Weighted yield \\"],
            grouped(groups))


# ---------------------------------------------------------------- S51
def tab_n4():
    c1, c2 = load(R2 + "c1_label_shuffle.json")["candidates"], load(R2 + "c2_noise_features.json")["candidates"]

    def row(cand, arm, x):
        g = lambda k: x[k]["mean"] if isinstance(x[k], dict) else x[k]  # noqa: E731
        return (f"{NAME[cand]} & {arm} & {g('r2'):+.3f} & {g('mean_radius'):.4f} & {100 * g('inclusion'):.1f} & "
                f"{g('adapt'):.0f}/{g('freeze'):.0f}/{g('abstain'):.0f} & {g('wrong'):.1f} & {100 * g('regret'):.2f}")

    tabular("tab_n4.tex", "llrrrrrr",
            [r"Candidate & Inputs to fitting and calibration & $R^2$ & Mean $\varepsilon$ & Inclusion (\%) & A/F/U & Wrong & Regret (pp) \\"],
            grouped([[row(c, "Recorded features and benefits", c1[c]["real"]), row(c, "Benefits permuted", c1[c]["shuffled"]),
                      row(c, "Features replaced by noise", c2[c]["noise_only"]),
                      row(c, "Features plus 11 noise columns", c2[c]["z_plus_noise"])] for c in CANDS]))


# ---------------------------------------------------------------- S52
def tab_n5():
    panels, groups = load(R2 + "c3_heldout_severity.json")["panels"], []
    for ds, label in (("cifar10c", "CIFAR-10-C"), ("imagenetc", "ImageNet-C")):
        rows = []
        for c in CANDS:
            p = panels[ds][c]
            for s in [*p["severities"], "pooled"]:
                x = p["pooled"] if s == "pooled" else p["by_severity"][s]
                lo, hi = x["inclusion"]["ci95"]
                rows.append(f"{label} & {NAME[c]} & {s if s == 'pooled' else s[1:]} & {100 * x['inclusion']['value']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] & "
                            f"{x['mae']:.4f} & {x['mean_radius']:.4f} & {x['adapt']}/{x['freeze']} & {x['false_adapt']} / {x['false_freeze']}")
        groups.append(rows)
    tabular("tab_n5.tex", "lllrrrrr",
            [r"Benchmark & Candidate & Held-out severity & Inclusion (\%) [95\% interval] & MAE & Mean $\varepsilon$ & A/F & False A / false F \\"],
            grouped(groups))


# ---------------------------------------------------------------- S53, S54
def factor_table(name, ds, reference, factors):
    t1, s3 = load(T1)["panels"][ds], load(S3)["panels"][ds]
    rows = []
    for key, label in (reference, *factors):
        p = {c: t1[key][c]["pooled"] for c in CANDS}
        if key == reference[0]:
            spans = [[100 * v for v in t1[key][c]["ten_salts"]["inclusion"]] for c in CANDS]
            assert all(len(v) == 10 for v in spans)
            spans = [(min(v), max(v)) for v in spans]
        else:
            for c in CANDS:  # the split sweep must start from the stored split shown here
                q = s3[key][c]
                assert q["n_splits"] == 30
                assert (q["pooled"]["stored_split"]["wrong"], q["pooled"]["stored_split"]["committed"]) == (p[c]["wrong_decisions"], p[c]["committed"])
                assert abs(q["pooled"]["stored_split"]["inclusion_pct"] - 100 * p[c]["inclusion"]["value"]) < 1e-9
            over = [s3[key][c]["pooled"]["over_splits"]["inclusion_pct"] for c in CANDS]
            spans = [(o["min"], o["max"]) for o in over]
        rows.append(" & ".join(
            [label, str(len(t1[key]["tent"]["by_level"]))]
            + [f"{100 * p[c]['inclusion']['value']:.1f} [{100 * p[c]['inclusion']['ci95'][0]:.1f}, {100 * p[c]['inclusion']['ci95'][1]:.1f}]" for c in CANDS]
            + [f"{p[c]['wrong_decisions']}/{p[c]['committed']}" for c in CANDS]
            + [f"{lo:.1f}--{hi:.1f}" for lo, hi in spans]))
        if key == reference[0]:
            rows.append(r"\midrule")
    names = " & ".join(NAME.values())
    tabular(name, "lrrrrrrrrrr",
            [r" & & \multicolumn{3}{c}{Inclusion (\%) [95\% interval]} & \multicolumn{3}{c}{Wrong / committed} & \multicolumn{3}{c}{Inclusion over splits (\%)} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
             rf"Held-out factor & Levels & {names} & {names} & {names} \\"], rows)


def tab_n6():
    factor_table("tab_n6.tex", "cifar10c", ("random_groups_k6", r"In-distribution, six folds$^{\dagger}$"),
                 (("seed", "Stream seed (strict)"), ("replicate", "Replicate (strict)"), ("class_balance", "Class-balance protocol"),
                  ("batch_regime", "Batch regime"), ("corruption", "Corruption type"), ("strength", "Adaptation strength"), ("severity", "Severity")))


def tab_n7():
    factor_table("tab_n7.tex", "imagenetc", ("random_groups_k3", r"In-distribution, three folds$^{\dagger}$"),
                 (("seed", "Stream seed (strict)"), ("class_balance", "Class-balance protocol"), ("corruption", "Corruption type"), ("severity", "Severity")))


# ---------------------------------------------------------------- published primary panel
def published():
    """Primary CIFAR-10-C panel as printed in the main paper (Tables 6 and 7)."""
    canon, diag, out = load(CANONICAL)["panels"]["cifar10c"]["panel"]["candidates"], load(DIAGNOSTICS)["candidates"], {}
    for c in CANDS:
        k, s = canon[c], diag[c]["summary"]
        assert (s["actions"]["ADAPT"]["numerator"], s["actions"]["FREEZE"]["numerator"]) == (k["adapt_count"], k["freeze_count"])
        ff = s["false_freeze"]["marginal"]["numerator"]
        assert s["false_adapt"]["marginal"]["numerator"] == k["false_adapt_count"]
        out[c] = {"n": k["n"], "adapt": k["adapt_count"], "freeze": k["freeze_count"], "false_adapt": k["false_adapt_count"],
                  "wrong": k["false_adapt_count"] + ff, "regret": k["regret"]["kga"], "inclusion": s["observed_inclusion"]["value"]}
    return out


# ---------------------------------------------------------------- S55
def tab_n8():
    summary, pub = load(T2)["summary"], published()
    rows = []
    for key, label, scale, d in (("adapt", r"\ADAPT{}", 1, 0), ("freeze", r"\FREEZE{}", 1, 0), ("false_adapt", r"False \ADAPT{}", 1, 0),
                                 ("wrong", "Wrong decisions", 1, 0), ("regret", "Regret (pp)", 100, 3), ("inclusion", r"Inclusion (\%)", 100, 1)):
        cells = [label]
        for c in CANDS:
            cells.append(f"{scale * pub[c][key]:.{d}f}")
            for arm in ("regressor_seed", "fold_split"):
                lo, hi = (f"{scale * summary[c][arm][key][k]:.{d}f}" for k in ("min", "max"))
                cells.append(lo if lo == hi else f"{lo}--{hi}")
        rows.append(" & ".join(cells))
    tabular("tab_n8.tex", "lrrrrrrrrr",
            [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{NAME[c]}}}" for c in CANDS) + r" \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             "Quantity" + 3 * " & Published & 10 seeds & 10 splits" + r" \\"], rows)


# ---------------------------------------------------------------- S57
def tab_n9():
    cand, rows = load(T3)["candidates"], []

    def counts(s):
        return f"{s['adapt']}/{s['freeze']}/{s['abstain']} & {s['false_adapt']} / {s['false_freeze']} & {100 * s['regret']:.3f}"

    for c in CANDS:
        v = cand[c]
        rows += ([r"\midrule"] if rows else []) + [rf"\multicolumn{{11}}{{l}}{{\emph{{{NAME[c]}}}}}"]
        rules = {k: {r["beta"]: r for r in v["frontier"][k]["rules"]} for k in ("per_seed", "pooled")}
        for b in ("declared", "0.00", "0.02", "0.05", "0.10", "0.20"):
            cells = ["Rule, declared budget" if b == "declared" else "Rule, fixed budget"]
            for k in ("per_seed", "pooled"):
                r, (lo, hi) = rules[k][b], v["frontier"][k]["declared_beta_range"]
                cells.append(f"{f'{lo:.2f}--{hi:.2f}' if b == 'declared' else b} & {100 * r['holds']:.1f} & {counts(r['frontier'])}")
            rows.append(" & ".join(cells))
        rows.append(f"KGA, type held out & -- & -- & {counts(v['kga']['i_per_seed_heldout'])} & -- & -- & {counts(v['kga']['ii_pooled_heldout'])}")
        rows.append(f"Always-adapt & -- & -- & {counts(v['always_adapt'])} & -- & -- & {counts(v['always_adapt'])}")
    sub = r" & $\beta^{\mathrm{b}}$ & Within (\%) & A/F/U & False A / false F & Regret (pp)"
    tabular("tab_n9.tex", "lrrrrrrrrrr",
            [r" & \multicolumn{5}{c}{Fitted per stream seed} & \multicolumn{5}{c}{Five stream seeds pooled} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}", "Policy" + 2 * sub + r" \\"], rows)


# ---------------------------------------------------------------- S56
def tab_n10():
    s5, s9 = load(S5)["panels"], load(S9)["panels"]
    first, second, third = [], [], []

    def mean_range(x, scale=1, d=1, dr=0, keys=("min", "max")):
        return f"{scale * x['mean']:.{d}f} [{scale * x[keys[0]]:.{dr}f}, {scale * x[keys[1]]:.{dr}f}]"

    def gap(p, policy, unit):
        g = p["fold_averaged_gaps"][policy][unit]
        return f"{signed(100 * g['gap'])} {interval(*(100 * v for v in g['ci95']))}"

    def add(label, p, copies, stored, over_conditions):
        first.append(" & ".join([label, str(copies), str(p["n_assignments"]), f"{100 * p['regret_always_adapt']:.3f}", f"{100 * p['regret_always_freeze']:.3f}",
                                 stored, mean_range(p["kga_regret"], 100, 3, 3, ("q2.5", "q97.5")), f"{100 * p['share_kga_regret_below']['both']:.1f}"]))
        second.append(" & ".join([label, mean_range(p["counts"]["adapt"]), mean_range(p["counts"]["false_adapt"], d=2),
                                  f"{100 * p['share_zero_false_adapt']:.1f}", mean_range(p["inclusion"], 100, 1, 1),
                                  f"{100 * p['point_rule']['regret']['mean']:.3f}", f"{p['point_rule']['false_adapt']['mean']:.1f}"]))
        third.append(" & ".join([label] + [gap(p, policy, unit) if unit == "coarse" or over_conditions else "--"
                                           for policy in ("always_freeze", "always_adapt") for unit in ("condition", "coarse")]))

    for ds, name in (("cifar10c", "CIFAR-10-C"), ("imagenetc", "ImageNet-C")):
        if first:
            for part in (first, second, third):
                part.append(r"\midrule")
        for c in CANDS:
            p, q = s5[f"{ds}/{c}"], s9[f"{ds}/{c}"]
            copies, stored = q["cells_with_exact_twin"], p["canonical_regret"]
            add(f"{name} {NAME[c]}", p, copies, f"{100 * stored['stored']:.3f} ({stored['percentile_stored']:.1f})", not copies)
            if copies:
                assert q["n_assignments"] == p["n_assignments"]
                add(r"\quad copies together", q, copies, "--", False)
            else:  # without copies the grouped cross-fit is the canonical one
                assert q["kga_regret"] == p["kga_regret"]
    stacked("tab_n10.tex",
            ("lrrrrrrr", [r" & Copied & Assign- & \multicolumn{2}{c}{Fixed policies: regret} & \multicolumn{3}{c}{KGA} \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
                          r"Panel & cells & ments & Always adapt & Always freeze & Stored regret (percentile) & Mean regret [central 95\% range] & Below both (\%) \\"], first),
            ("lrrrrrr", [r" & \multicolumn{4}{c}{KGA: mean [min, max] over assignments} & \multicolumn{2}{c}{Point rule: mean} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
                        r"Panel & \ADAPT{} & False \ADAPT{} & None false (\% of assignments) & Inclusion (\%) & Regret & False \ADAPT{} \\"], second),
            ("lrrrr", [r" & \multicolumn{2}{c}{Always freeze minus KGA [95\% interval]} & \multicolumn{2}{c}{Always adapt minus KGA [95\% interval]} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                       "Panel" + 2 * " & Conditions & Types or blocks" + r" \\"], third))


# ---------------------------------------------------------------- S58, S59
def rule_table(name, ds):
    panels, groups = load(R4)["panels"], []
    rules = (("Always Adapt", "Always adapt"), ("Always Freeze", "Always freeze"), ("Confidence gate", "Confidence gate"), ("Entropy gate", "Entropy gate"),
             ("Drift/KL gate", "Drift gate"), ("ATC-style estimator", "Confidence-map gate"), ("Point-benefit gate", "Point rule"),
             ("Fixed-margin three-way gate", "Median-radius margin gate"), ("KGA calibrated interval gate", "KGA"))

    def row(label, x, paired):
        gap = f"{signed(100 * paired['rule_minus_kga'])} {interval(*(100 * v for v in paired['ci_type']))}" if paired else "--"
        cells = [label, f"{100 * x['regret']:.3f}", f"{x['A']}/{x['F']}/{x['U']}", str(x["false_adapt"]), str(x["false_freeze"]), gap]
        return " & ".join(cells)

    for c in CANDS:
        p = panels[f"{ds}/{c}"]
        assert len(p["rules"]) == len(rules)
        rows = [block(f"{NAME[c]} ({p['n']:,} cells, {p['n_nonpositive']} without benefit)", 6)]
        rows += [row(label, p["rules"][k], p["paired"].get(k)) for k, label in rules]
        for k, label in (("Drift/KL gate", "Drift gate"), ("ATC-style estimator", "Confidence-map gate")):
            x = p["sensitivity_kga_folds"][k]
            rows.append(" & ".join(rf"\textit{{{v}}}" for v in row(f"{label}, KGA's folds", x, x["paired"]).split(" & ")))
        groups.append(rows)
    tabular(name, "lrrrrr", [r"Rule & Regret (pp) & A/F/U & False \ADAPT{} & False \FREEZE{} & Regret minus KGA (pp) [95\% interval, types] \\"], grouped(groups))


def tab_n11():
    rule_table("tab_n11.tex", "cifar10c")


def tab_n12():
    rule_table("tab_n12.tex", "imagenetc")


# ---------------------------------------------------------------- S60
def tab_n13():
    designs, groups = load(S6)["designs"], []
    rules = (("adapt", "Always adapt"), ("freeze", "Always freeze"), ("fixed", "Fixed policy per candidate"), ("point", "Point rule"), ("kga", "KGA"))
    for key, title in (("val_to_test", "Validation-to-test"), ("heldout_domain", "Scored domain held out")):
        d = designs[key]["subsets"]["all"]
        rows = [block(f"{title} ({d['n']} cells, 14 candidates)", 6)]
        for k, label in rules:
            x = d["rules"][k]
            seeds = x.get("over_regressor_seeds")
            assert (seeds is not None) == (k in ("point", "kga"))
            if k == "kga":
                gaps = ["--", "--"]
            else:  # the file has "kga vs X" = X - KGA, and "point vs kga" = KGA - point
                g, sign = (d["gaps"]["point vs kga"], -1) if k == "point" else (d["gaps"][f"kga vs {k}"], 1)
                gaps = [f"{signed(sign * g['gap_pp'])} {interval(*sorted(sign * v for v in g['ci95_cells18']))}",
                        interval(*sorted(sign * v for v in g["ci95_cand"]))]
            span_of = lambda q, f: f" ({seeds[q]['min']:{f}}--{seeds[q]['max']:{f}})" if seeds else ""  # noqa: E731
            rows.append(" & ".join([label, f"{x['regret_pp']:.3f}{span_of('regret_pp', '.3f')}", f"{x['adapt']}/{x['freeze']}/{x['abstain']}",
                                    f"{x['non_beneficial_adapt']}{span_of('non_beneficial_adapt', '.0f')}", *gaps]))
        groups.append(rows)
    tabular("tab_n13.tex", "lrrrrr",
            [r" & Regret (pp) & & Non-beneficial & \multicolumn{2}{c}{Regret minus KGA (pp) [95\% interval]} \\", r"\cmidrule(lr){5-6}",
             r"Rule & (range, 100 seeds) & A/F/U & updates (range) & 18 cells & 14 candidates \\"], grouped(groups))


# ---------------------------------------------------------------- S61, S62
def unseen_table(name, grid):
    panels, groups = load(S7)["panels"], []
    others = (("always_adapt", "Always adapt"), ("always_freeze", "Always freeze"), ("confidence_gate", "Confidence gate"), ("entropy_gate", "Entropy gate"),
              ("drift_kl_gate", "Drift gate"), ("atc_style_gate", "Confidence-map gate"), ("tuned_confidence_drop", "Tuned threshold, confidence drop"),
              ("tuned_entropy_drop", "Tuned threshold, entropy drop"), ("tuned_marginal_KL", "Tuned threshold, marginal KL"),
              ("tuned_pbal_drop", "Tuned threshold, balance drop"))
    for c in CANDS:
        p = panels[f"{grid}/{c}"]
        n, gaps, b = p["n_cells"], p["gap_comparator_minus_kga"]["D3"], p["designs"]["D3b"]
        rows = [block(f"{NAME[c]} ({n:,} cells, {p['n_types']} types)", 7)]
        for d, label in (("D1", "KGA, D1: random cells"), ("D2", "KGA, D2: radius from seen types"), ("D3", "KGA, D3: radius from held-out types")):
            x = p["designs"][d]
            rows.append(f"{label} & {x['regret_pp']:.3f} & {x['adapt']}/{x['freeze']}/{x['abstain']} & {x['false_adapt']} & {x['inclusion_pct']:.1f} & "
                        f"{x['inclusion_type_min']:.1f}--{x['inclusion_type_max']:.1f} & --")
        s, k = b["summary"], b["n_divisions"]
        rows.append(f"KGA, D3b: disjoint types, mean of {k} & {s['regret_pp']['mean']:.3f} & " + "/".join(f"{s[a]['mean']:.0f}" for a in ("adapt", "freeze", "abstain"))
                    + f" & {s['false_adapt']['mean']:.1f} & {s['inclusion_pct']['mean']:.1f} & {s['inclusion_type_min']['mean']:.1f}--{s['inclusion_type_max']['mean']:.1f} & --")

        def span_of(q, d):
            lo, hi = f"{s[q]['min']:.{d}f}", f"{s[q]['max']:.{d}f}"
            return lo if lo == hi else f"{lo}--{hi}"

        rows.append(rf"\quad range over the {k} divisions & {span_of('regret_pp', 3)} & " + " / ".join(span_of(a, 0) for a in ("adapt", "freeze", "abstain"))
                    + f" & {span_of('false_adapt', 0)} & {span_of('inclusion_pct', 1)} & {s['inclusion_type_min']['min']:.1f}--{s['inclusion_type_max']['max']:.1f} & --")
        for key, label in (("point_rule", "Point rule, type held out"), *others):
            x, g = p["designs"]["D3"]["point_rule"] if key == "point_rule" else p["comparators"][key], gaps[key]
            assert abs(x["regret_pp"] - p["designs"]["D3"]["regret_pp"] - g["gap_pp"]) < 1e-9
            # these rules never abstain
            rows.append(f"{label} & {x['regret_pp']:.3f} & {x['adapt']}/{n - x['adapt']}/0 & {x['false_adapt']} & -- & -- & "
                        f"{signed(g['gap_pp'])} {interval(*g['types']['ci95'])}")
        groups.append(rows)
    tabular(name, "lrrrrrr",
            [r" & & & & \multicolumn{2}{c}{Inclusion (\%)} & Regret minus KGA under D3 \\", r"\cmidrule(lr){5-6}",
             r"Rule & Regret (pp) & A/F/U & False \ADAPT{} & Pooled & By type & (pp) [95\% interval, types] \\"], grouped(groups))


def tab_n14():
    unseen_table("tab_n14.tex", "P1")


def tab_n15():
    unseen_table("tab_n15.tex", "P2")


# ---------------------------------------------------------------- S63, S64: parts A to C of s8
def refit_equal_to_stored():
    """Parts A to C under scikit-learn 1.8.0, checked here to reproduce the stored values, and under 1.9.0."""
    new = load(S8)
    old = new["parts_ABC_in_other_environment"]
    assert (old["runtime"]["scikit_learn"], new["runtime"]["scikit_learn"]) == ("1.8.0", "1.9.0")
    assert all(x["radius"] == x["stored_radius"] and x["counts"] == x["stored_counts"] for x in old["A_rxrx1"]["stored_online_sar_check"])
    assert old["B_cifar101"]["stored_tent_check"]["actions_differing"] == 0
    assert all(x["max_count_difference"] == 0 and x["max_loss_difference_pp"] < 1e-9 for x in old["C_harm_weights"]["C1_regeneration_check"].values())
    return old, new


def tab_n16():
    old, new = refit_equal_to_stored()
    a, a_new, b = old["A_rxrx1"], new["A_rxrx1"], old["B_cifar101"]["B1_protocol_K"]
    rx, ci10 = "checkpoint_x_stream_seed", "base_condition"
    panels = [[("RxRx1, six candidates pooled", a["pooled"], rx)]
              + [(f"RxRx1, online SAR, checkpoint {k}", x, rx) for k, x in a["online_sar_per_checkpoint"].items()],
              [("CIFAR-10.1, Tent", b["tent"], ci10), ("CIFAR-10.1, EATA", b["eata"], ci10), ("CIFAR-10.1, SAR (scikit-learn 1.8.0)", b["sar"], ci10),
               ("CIFAR-10.1, SAR (scikit-learn 1.9.0)", new["B_cifar101"]["B1_protocol_K"]["sar"], ci10)]]
    # the rows shown once must not depend on the version, except for FREEZE against ABSTAIN on RxRx1
    for x, y in [(a["pooled"], a_new["pooled"]), *((x, a_new["online_sar_per_checkpoint"][k]) for k, x in a["online_sar_per_checkpoint"].items()),
                 *((b[c], new["B_cifar101"]["B1_protocol_K"][c]) for c in ("tent", "eata"))]:
        assert all(abs(x["rules"][k][q] - y["rules"][k][q]) < 1e-9 for k in x["rules"] if k != "point_rule" for q in ("regret_pp", "adapt", "false_adapt"))
    order, gates = ("KGA", "always_adapt", "always_freeze", "confidence_gate", "entropy_gate"), ("KGA", "confidence_gate", "entropy_gate")
    first, second = [], []
    for group in panels:
        top, bottom = [], []
        for label, x, unit in group:
            r, k = x["rules"], x["rules"]["KGA"]
            top.append(" & ".join([label, f"{x['n']:,}", *(f"{r[q]['regret_pp']:.3f}" for q in order), f"{k['adapt']}/{k['freeze']}/{k['abstain']}",
                                   *(str(r[q]["false_adapt"]) for q in gates)]))
            g = [x["gaps"][q][unit] for q in ("confidence_gate", "entropy_gate", "always_adapt")]
            bottom.append(" & ".join([label, str(g[0]["clusters"]), *(f"{signed(v['gap'])} {interval(*v['ci'])}" for v in g)]))
        first.append(top)
        second.append(bottom)
    stacked("tab_n16.tex",
            ("lrrrrrrrrrr", [r" & & \multicolumn{5}{c}{Regret (pp)} & KGA & \multicolumn{3}{c}{False \ADAPT{}} \\", r"\cmidrule(lr){3-7}\cmidrule(lr){9-11}",
                             r"Panel and candidate & Cells & KGA & Always adapt & Always freeze & Confidence & Entropy & A/F/U & KGA & Confidence & Entropy \\"], grouped(first)),
            ("lrrrr", [r" & & \multicolumn{3}{c}{Regret minus KGA (pp) [95\% interval]} \\", r"\cmidrule(lr){3-5}",
                       r"Panel and candidate & Clusters & Confidence gate & Entropy gate & Always adapt \\"], grouped(second)))


def tab_n17():
    c = refit_equal_to_stored()[0]["C_harm_weights"]
    study, summary, e9 = c["C1_pooled_seed_study"], c["C1_break_even_from_stored_summary"], c["C2_break_even_from_stored_e9"]
    arms = ("KGA_constant", "KGA_scaled", "point_rule", "tuned_margin", "always_adapt", "always_freeze")
    benchmarks, groups = (("cifar10c", "CIFAR-10-C"), ("imagenetc", "ImageNet-C")), []
    for ds, name in benchmarks:
        rows = []
        for cand in CANDS:
            p = study[f"{ds}/{cand}"]
            for w in ("1", "5", "20"):
                gaps = [p["gaps"][k][w]["point_rule"] for k in arms[:2]]
                rows.append(" & ".join([f"{name} {NAME[cand]}" if w == "1" else "", w, *(f"{p['loss_pp'][w][k]:.3f}" for k in arms),
                                        *(f"{signed(g['gap'])} {interval(*g['ci'])}" for g in gaps)]))
        groups.append(rows)

    def weight(v):
        return "none" if v is None else f"{v:.2f}"

    names, even = [f"{ds}/{cand}" for ds, _ in benchmarks for cand in CANDS], []
    for k, label in (("KGA_constant", "constant radius"), ("KGA_scaled", "scaled radius")):
        even.append(" & ".join([f"Pooled-seed study (Table 11), type held out, {label}", *(weight(summary[q][k]) for q in names)]))
    even.append(" & ".join(["Per-seed study (Table S42), random cells",
                            *(weight(e9[q + "/cell"]) + (r"$^{\ddagger}$" if q in ("imagenetc/eata", "imagenetc/sar") else "") for q in names)]))
    even.append(" & ".join(["Per-seed study (Table S42), type held out", *(weight(e9[q + "/family"]) if q + "/family" in e9 else "--" for q in names)]))
    cands = " & ".join(NAME.values())
    stacked("tab_n17.tex",
            ("lrrrrrrrrr", [r" & & \multicolumn{2}{c}{KGA, radius} & Point & Tuned & Always & Always & \multicolumn{2}{c}{Point rule minus KGA [95\% interval, types]} \\",
                            r"\cmidrule(lr){3-4}\cmidrule(lr){9-10}", r"Panel & $w$ & Constant & Scaled & rule & margin & adapt & freeze & Constant radius & Scaled radius \\"], grouped(groups)),
            ("lrrrrrr", [r" & \multicolumn{3}{c}{CIFAR-10-C} & \multicolumn{3}{c}{ImageNet-C} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
                         rf"Break-even weight & {cands} & {cands} \\"], even))


# ---------------------------------------------------------------- S65
def tab_n18():
    data = load(S10)
    refit = data["s8_parts_ABC_in_other_environment"]
    assert refit and refit["environment"]["scikit_learn"] == "1.8.0"  # the run printed in Table S64
    found = {(r["panel"], r["contrast"], r["unit"]): r for r in data["contrasts"] + refit["contrasts"]}
    gates = (("Confidence gate", "Confidence gate"), ("Entropy gate", "Entropy gate"), ("Drift/KL gate", "Drift gate"),
             ("ATC-style estimator", "Confidence-map gate"), ("Point-benefit gate", "Point rule"))
    unseen = (("always_adapt", "Always adapt"), ("always_freeze", "Always freeze"), ("atc_style_gate", "Confidence-map gate"))

    def rows(panel, title, contrasts):
        out = []
        for key, label in contrasts:
            r = found[panel, key, "corruption type"]
            assert r["equal_cluster_sizes"] and r["verdict"] != "t_only"
            out.append(" & ".join(["" if out else title, label, str(r["k"]), signed(r["gap"]), interval(*r["bootstrap95"]), interval(*r["t95"]),
                                   r"$\bullet$" if r["verdict"] == "both_exclude_zero" else ""]))
        return out

    groups = [[block(t, 7)] for t in ("Regret, random cells, six types", "Regret, corruption type held out, radius from held-out types, six-type grid",
                                      "The same, 15-type grid", "Weighted loss, corruption type held out, six types, KGA with the scaled radius")]
    for c in CANDS:
        fixed = (("Always Adapt", "Always adapt"), ("Always Freeze", "Always freeze"))
        groups[0] += rows(f"cifar10c/{c}", NAME[c], [(f"{k} minus KGA", v) for k, v in fixed + gates])
        for i, grid in enumerate(("P1", "P2"), 1):
            groups[i] += rows(f"{grid}/{c}, D3", NAME[c], [(f"{k} minus KGA", v) for k, v in unseen])
        groups[3] += rows(f"cifar10c/{c}, pooled-seed study, type held out, scikit-learn 1.8.0", NAME[c],
                          [(f"point_rule minus KGA_scaled, harm weight {w}", f"Point rule, weight {w}") for w in (5, 20)])
    # wider columns, so that the table fits on one page with its caption once it is scaled to the text width
    tabular("tab_n18.tex", r"@{\extracolsep{16pt}}llrrrrc",
            [r"CIFAR-10-C & Contrast: & & Gap & \multicolumn{2}{c}{95\% interval over corruption types (pp)} & Both \\", r"\cmidrule(lr){5-6}",
             r"panel & minus KGA & $k$ & (pp) & Percentile bootstrap & Student $t$ & exclude 0 \\"], grouped(groups))


# ---------------------------------------------------------------- S66
def tab_n19():
    data = load(S12)
    assert data["environment"]["scikit_learn"] == "1.9.0"  # the version of Tables S61 and S62
    panels, grids = data["panels"], (("P1", "Six types"), ("P2", "15 types"))
    rules = (("point_rule", "Point rule"), ("kga_usual", "KGA, usual radius"), ("kga_heldout_type", "KGA, held-out-type radius"),
             ("always_adapt", "Always adapt"), ("atc_style", "Confidence-map gate"))

    def worst(w):
        names = [t.replace("jpeg_compression", "JPEG").replace("_", " ") for t in w["types"]]
        if not names:
            return "none"
        return f"{w['share_pct']:.1f} ({', '.join(names)})" if len(names) < 3 else rf"{w['share_pct']:.1f} ({len(names)} types$^{{\dagger}}$)"

    def share(n, pct):
        return f"{n:,} ({pct:.2f})"

    groups, wrong = [], []
    for c in CANDS:
        pair = [panels[f"{g}/{c}"] for g, _ in grids]
        rows = [block(NAME[c], 7)]
        for key, label in rules:
            cells = [p["rules"][key] for p in pair]
            rows.append(" & ".join([label, *(f"{share(x['false_adapt'], x['false_adapt_share_pct'])} & {worst(x['worst_type'])} & {x['regret_pp']:.3f}" for x in cells)]))
        groups.append(rows)
        wrong.append(" & ".join([NAME[c], *(f"{share(p['wrong_sign']['wrong'], p['wrong_sign']['share_pct'])} & {worst(p['wrong_sign']['worst_type'])}" for p in pair)]))
    n = [{panels[f"{g}/{c}"]["rules"]["point_rule"]["cells"] for c in CANDS} for g, _ in grids]
    titles = [f"{label} ({k.pop():,} cells per candidate)" for (_, label), k in zip(grids, n, strict=True) if len(k) == 1]
    assert len(titles) == 2
    stacked("tab_n19.tex",
            ("lrlrrlr", [rf" & \multicolumn{{3}}{{c}}{{{titles[0]}}} & \multicolumn{{3}}{{c}}{{{titles[1]}}} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
                         r" & \multicolumn{2}{c}{False \ADAPT{}} & Regret & \multicolumn{2}{c}{False \ADAPT{}} & Regret \\", r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}",
                         "Rule" + r" & All cells: $n$ (\%) & Worst type: \% (type) & (pp)" * 2 + r" \\"], grouped(groups)),
            ("lrlrl", [r"Wrong sign of the & \multicolumn{2}{c}{Six types} & \multicolumn{2}{c}{15 types} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                       "point prediction" + r" & All cells: $n$ (\%) & Worst type: \% (type)" * 2 + r" \\"], wrong))


# ---------------------------------------------------------------- S67
def tab_n20():
    data = load(S13)
    assert data["runtime"]["scikit_learn"] == "1.9.0"  # the version of the stored held-out-severity result

    def cell(s, d, scale=1, ends=None):
        ends = d if ends is None else ends
        return f"{scale * s['mean']:.{d}f} [{scale * s['min']:.{ends}f}, {scale * s['max']:.{ends}f}]"

    groups = []
    for c in CANDS:
        rows = []
        for s in ("1", "5"):
            p = data["panels"][f"{c}/s{s}"]
            assert len(p["splits"]) == 20 and {x["n"] for x in p["splits"]} == {540}
            for arm, x in p["summary"]["arms"].items():
                first = arm == "A"
                rows.append(" & ".join([NAME[c] if first and s == "1" else "", s if first else "", arm, cell(x["inclusion"], 1, 100), str(x["splits_inclusion_below_80"]),
                                        cell(x["false_adapt"], 2, ends=0), cell(x["regret_pp"], 3), cell(x["regret_point_rule_pp"], 3),
                                        cell(p["summary"]["references"]["regret_always_adapt_pp"], 3)]))
        groups.append(rows)
    tabular("tab_n20.tex", "lrlrrrrrr",
            [r" & Scored & & Inclusion & Splits & False \ADAPT{} & \multicolumn{3}{c}{Regret (pp)} \\", r"\cmidrule(lr){7-9}",
             r"Candidate & severity & Arm & (\%) & below 80\% & (of 540 cells) & KGA & Point rule & Always adapt \\"], grouped(groups))


# ---------------------------------------------------------------- S68
def tab_n21():
    data = load(S11)
    assert data["runtime"]["scikit_learn"] == "1.8.0" and data["all_shared_rules_equal_stored_s8_run"]  # the refit printed in Table S64
    arms = ("cost_weighted_constant", "cost_weighted_scaled", "point_rule", "KGA_constant", "KGA_scaled", "tuned_margin")
    gaps = {(r["panel"], r["harm_weight"]): r for r in data["contrasts"] if (r["other"], r["gate"]) == ("point_rule", "cost_weighted_scaled")}
    losses, differences = [], []
    for ds, name in (("cifar10c", "CIFAR-10-C"), ("imagenetc", "ImageNet-C")):
        top, bottom = [], []
        for c in CANDS:
            p = data["panels"][f"{ds}/{c}"]
            for w in ("5", "20"):
                q, g = p["weights"][w]["rules"], gaps[f"{ds}/{c}", int(w)]
                assert abs(q["point_rule"]["loss_pp"] - q["cost_weighted_scaled"]["loss_pp"] - g["gap"]) < 1e-9 and g["k"] == p["clusters"]
                label = f"{name} {NAME[c]}" if w == "5" else ""
                top.append(" & ".join([label, w, *(f"{q[k]['loss_pp']:.3f} ({q[k]['adapt']:,}/{q[k]['false_adapt']:,})" for k in arms)]))
                bottom.append(" & ".join([label, w, str(g["k"]), signed(g["gap"]), interval(*g["bootstrap95"]), interval(*g["t95"]),
                                          r"$\bullet$" if g["verdict"] == "both_exclude_zero" else ""]))
        losses.append(top)
        differences.append(bottom)
    stacked("tab_n21.tex",
            ("lrrrrrrr", [r"Weighted loss, pp & & \multicolumn{2}{c}{Cost-weighted gate, radius} & Point & \multicolumn{2}{c}{KGA, radius} & Tuned \\",
                          r"\cmidrule(lr){3-4}\cmidrule(lr){6-7}", r"(\ADAPT{}/false \ADAPT{}) & $w$ & Constant & Scaled & rule & Constant & Scaled & margin \\"], grouped(losses)),
            ("lrrrrrc", [r"Point rule minus cost- & & & Difference & \multicolumn{2}{c}{95\% interval (pp)} & Both \\", r"\cmidrule(lr){5-6}",
                         r"weighted gate, scaled radius & $w$ & Units & (pp) & Percentile bootstrap & Student $t$ & exclude 0 \\"], grouped(differences)))


# ---------------------------------------------------------------- main Table 12
def span(values, d=1):
    lo, hi = f"{min(values):.{d}f}", f"{max(values):.{d}f}"
    return lo if lo == hi else f"{lo}-{hi}"


def table12():
    """`spec` holds the cells requested for the paper; `recomputed` comes from the files."""
    pub, t1, s3 = published(), load(T1)["panels"], load(S3)["panels"]
    e8, e10, e12 = load(R1 + "e8_heldout_family_reliability.json")["candidates"], load(R1 + "e10_natural_heldout.json"), load(R1 + "e12_heldout_checkpoint.json")
    c3, e3 = load(R2 + "c3_heldout_severity.json")["panels"], load(R1 + "e3_cct20_calibration.json")
    strict = [r for r in load(CALIBVALUE)["rows"] if (r["dataset"], r["kind"], r["arm"]) == ("mixed_checkpoints/tent", "checkpoint", "constant_cell_alpha0.1")]
    assert len(strict) == 1
    strict, rows = strict[0]["metrics"], []

    def unit(n, incl, wrong, committed):
        return {"n": n, "inclusion_pct": 100 * incl, "wrong": wrong, "committed": committed}

    def plain(s):
        return unit(s["n"], s["inclusion"], s["false_adapt"] + s["false_freeze"], s["adapt"] + s["freeze"])

    def grid(s):
        return unit(s["n"], s["inclusion"]["value"], s["false_adapt"] + s["false_freeze"], s["adapt"] + s["freeze"])

    def add(group, held_out, records, units, spec, paper_source, files, keys):
        ns = {u["n"] for u in units.values()}
        assert len(ns) == 1
        n = f"{ns.pop():,}"
        got = {"cells": n if len(units) == 1 else f"{len(units)} x {n}", "inclusion_pct": span([u["inclusion_pct"] for u in units.values()]),
               "wrong_committed": f"{sum(u['wrong'] for u in units.values()):,} / {sum(u['committed'] for u in units.values()):,}"}
        want = dict(zip(("cells", "inclusion_pct", "wrong_committed"), spec, strict=True))
        rows.append({"group": group, "held_out_unit": held_out, "records": records, "spec": want, "recomputed": got,
                     "matches_spec": {k: want[k] == got[k] for k in want}, "per_unit": units,
                     "paper_source": paper_source, "result_files": files, "keys": keys})

    cifar, inet = "CIFAR-10-C; Tent, EATA, SAR", "ImageNet-C; Tent, EATA, SAR"
    g1, g2, g3 = "within nuisance factors", "source model", "shift absent from calibration"
    add(g1, "Random cells", cifar, {c: unit(p["n"], p["inclusion"], p["wrong"], p["adapt"] + p["freeze"]) for c, p in pub.items()},
        ("3 x 2,160", "89.5-90.6", "2 / 4,183"), "Table 7", [CANONICAL, DIAGNOSTICS], "panels.cifar10c.panel.candidates.<c>; candidates.<c>.summary")
    for key, label, spec in (("seed", "Stream seed", ("90.0-90.4", "5 / 4,156")), ("replicate", "Stream replicate", ("89.4-90.9", "5 / 4,171")),
                             ("class_balance", "Class-balance protocol", ("88.4-89.7", "4 / 4,163")), ("batch_regime", "Batch regime", ("86.1-91.4", "7 / 3,797"))):
        add(g1, label, cifar, {c: grid(t1["cifar10c"][key][c]["pooled"]) for c in CANDS}, ("3 x 2,160", *spec), "Suppl. Table S53", [T1], f"panels.cifar10c.{key}.<c>.pooled")
    for key, label, spec in (("seed", "Stream seed", ("83.0-91.9", "5 / 145")), ("class_balance", "Class-balance protocol", ("80.0-92.6", "19 / 173"))):
        add(g1, label, inet, {c: grid(t1["imagenetc"][key][c]["pooled"]) for c in CANDS}, ("3 x 135", *spec), "Suppl. Table S54", [T1], f"panels.imagenetc.{key}.<c>.pooled")
    add(g1, "Test split, same domains", "Office-Home; 14 candidates", {"pooled": plain(e10["officehome_validation_to_test"]["pooled"])},
        ("490", "90.8", "2 / 125"), "Suppl. Table S44", [R1 + "e10_natural_heldout.json"], "officehome_validation_to_test.pooled")
    add(g2, "Source model", "CIFAR-10-C mixed-sign panel; Tent", {"pooled": plain(e12["primary"]["all"])},
        ("108", "92.6", "0 / 46"), "Suppl. Table S47", [R1 + "e12_heldout_checkpoint.json"], "primary.all")
    add(g2, "Source model, stricter split", "CIFAR-10-C mixed-sign panel; Tent",
        {"pooled": unit(strict["n"], strict["interval_inclusion"], strict["false_adapt_count"] + strict["false_freeze_count"], strict["adapt"] + strict["freeze"])},
        ("108", "85.2", "0 / 44"), "Table 11", [CALIBVALUE], "rows[mixed_checkpoints/tent, checkpoint, constant_cell_alpha0.1].metrics")
    e8u = {c: unit(sum(f["n"] for f in v["by_family"].values()), v["pooled"]["inclusion"],
                   sum(f["false_adapt"] + f["false_freeze"] for f in v["by_family"].values()), v["adapt"] + v["freeze"]) for c, v in e8.items()}
    add(g3, "Corruption type (radius from seen types)", cifar, e8u, ("3 x 2,160", "50.5-60.7", "5 / 4,219"), "Table 11, Suppl. Table S41",
        [R1 + "e8_heldout_family_reliability.json"], "candidates.<c>")
    s7 = {c: load(S7)["panels"][f"P1/{c}"] for c in CANDS}
    d3 = {c: v["designs"]["D3"] for c, v in s7.items()}
    add(g3, "Corruption type, radius from held-out types", cifar,
        {c: unit(s7[c]["n_cells"], x["inclusion_pct"] / 100, x["false_adapt"] + x["false_freeze"], x["adapt"] + x["freeze"]) for c, x in d3.items()},
        ("3 x 2,160", "88.1-91.7", "0 / 2,655"), "Suppl. Table S61", [S7], "panels.P1/<c>.designs.D3")
    add(g3, "Corruption type (three noise types)", inet, {c: grid(t1["imagenetc"]["corruption"][c]["pooled"]) for c in CANDS},
        ("3 x 135", "91.1-97.0", "1 / 125"), "Table 11, Suppl. Table S54", [T1], "panels.imagenetc.corruption.<c>.pooled")
    add(g3, "Severity", cifar, {c: grid(c3["cifar10c"][c]["pooled"]) for c in CANDS}, ("3 x 2,160", "10.5-51.6", "228 / 4,534"), "Suppl. Table S52",
        [R2 + "c3_heldout_severity.json"], "panels.cifar10c.<c>.pooled")
    add(g3, "Severity", inet, {c: grid(c3["imagenetc"][c]["pooled"]) for c in CANDS}, ("3 x 135", "35.6-51.1", "13 / 226"), "Suppl. Table S52",
        [R2 + "c3_heldout_severity.json"], "panels.imagenetc.<c>.pooled")
    add(g3, "Adaptation strength", cifar, {c: grid(t1["cifar10c"]["strength"][c]["pooled"]) for c in CANDS}, ("3 x 2,160", "38.9-89.0", "131 / 3,983"),
        "Suppl. Table S53", [T1], "panels.cifar10c.strength.<c>.pooled")
    add(g3, "Domain", "Office-Home; 14 candidates", {"pooled": plain(e10["officehome_heldout_domain"]["pooled"])}, ("490", "79.0", "9 / 87"),
        "Suppl. Table S45", [R1 + "e10_natural_heldout.json"], "officehome_heldout_domain.pooled")
    cam = {c: plain(e10["camelyon17_heldout_hospital_group"][c]["all"]) for c in CANDS}
    add(g3, "Hospital group", "Camelyon17; Tent, EATA, SAR", cam, ("3 x 108", "27.8-56.5", "46 / 184"), "Suppl. Table S45",
        [R1 + "e10_natural_heldout.json"], "camelyon17_heldout_hospital_group.<c>.all")
    # CCT-20: counts from the cells; the committed action is wrong if its sign opposes the benefit
    agg = next(v for k, v in e3["aggregation"].items() if k.startswith("locked"))
    wrong = sum((x["decision"] == "ADAPT" and x["benefit"] <= 0) or (x["decision"] == "FREEZE" and x["benefit"] >= 0) for x in e3["cells"])
    committed = sum(x["decision"] != "ABSTAIN" for x in e3["cells"])
    assert committed == agg["adapt"] + agg["freeze"]
    add(g3, "Camera location", "CCT-20; Tent", {"pooled": unit(len(e3["cells"]), agg["cell_inclusion"], wrong, committed)}, ("45", "77.8", "1 / 44"),
        "Section 8.4", [R1 + "e3_cct20_calibration.json"], "aggregation[locked]; cells")

    claims = []

    def claim(where, text, spec, got, files):
        claims.append({"where": where, "claim": text, "spec": spec, "recomputed": got, "matches_spec": spec == got, "result_files": files})

    def splits(ds, factor, c, q):
        o = s3[ds][factor][c]["pooled"]["over_splits"][q]
        return o["min"], o["max"]

    def seeds(name):
        o = load(S4)["quantities"][name]
        return span([o["min"], o["max"]], 0)

    claim("caption", "adaptation strength, wrong decisions, Tent, 30 splits", "61-234", span(splits("cifar10c", "strength", "tent", "wrong"), 0), [S3])
    claim("caption", "adaptation strength, wrong decisions, EATA, 30 splits", "6-65", span(splits("cifar10c", "strength", "eata", "wrong"), 0), [S3])
    claim("caption", "Office-Home domain, wrong decisions, 100 regressor seeds", "0-12", seeds("OHdom wrong"), [S4])
    claim("caption", "Camelyon17, wrong decisions, 100 regressor seeds", "43-56", seeds("CAM total wrong"), [S4])
    for f, want in (("corruption", "61-99"), ("severity", "18-88")):
        claim("caption", f"ImageNet-C, {f} held out, inclusion %, 30 splits, all candidates", want,
              span([v for c in CANDS for v in splits("imagenetc", f, c, "inclusion_pct")], 0), [S3])
    claim("caption", "ImageNet-C scored cells per level (type; severity)", "45", span([x["n"] for f in ("corruption", "severity") for c in CANDS
          for x in t1["imagenetc"][f][c]["by_level"].values()], 0), [T1])
    claim("caption", "radius from held-out types, inclusion by type, %", "50-100",
          span([v for x in d3.values() for v in (x["inclusion_type_min"], x["inclusion_type_max"])], 0), [S7])
    for d, want in (("D3", "0.58, 0.85, 1.35"), ("D1", "0.18, 0.16, 0.17")):
        claim("caption", f"regret (pp) of KGA under {d}, Tent, EATA, SAR", want, ", ".join(f"{v['designs'][d]['regret_pp']:.2f}" for v in s7.values()), [S7])
    s = c3["cifar10c"]["sar"]["by_severity"]["s1"]
    claim("text", "SAR, severity 1 held out: wrong ADAPT of ADAPT", "224 of 1,080", f"{s['false_adapt']} of {s['adapt']:,}", [R2 + "c3_heldout_severity.json"])
    a = t1["cifar10c"]["strength"]["tent"]["by_level"]["aggressive"]
    claim("text", "Tent, aggressive updates held out: wrong of committed", "109 of 675", f"{a['false_adapt'] + a['false_freeze']} of {a['adapt'] + a['freeze']}", [T1])
    claim("text", "Camelyon17, wrong share of commitments, %", "21-30", span([100 * u["wrong"] / u["committed"] for u in cam.values()], 0), [R1 + "e10_natural_heldout.json"])
    budget = {(r["benchmark"], r["protocol"], r["margin"]): 100 * r["pooled_coverage"] for r in load(S2)["rows"]}
    for text, want, protocols in (("random splits", "90-91", ("RAND",)), ("stream seed, class balance or batch size", "88-90", ("LOSO", "LOPROT", "LOBATCH")),
                                  ("corruption type", "61-78", ("LOCO",)), ("severity", "32-49", ("LOSEV",))):
        claim("text", f"CIFAR-10-C coverage of a budget from labeled history, %, {text}", want,
              span([v for (ds, p, _), v in budget.items() if ds == "cifar10c" and p in protocols], 0), [S2])

    note = ("Retrospective, descriptive; added in revision. Counts are for one stored development split or regressor seed. Inclusion is pooled over the levels "
            "of the held-out factor; ranges are over candidates. Wrong = ADAPT with B <= 0 or FREEZE with B >= 0. `spec` holds the values requested for the "
            "paper, `recomputed` the values from the listed files.")
    result = {"status": "RETROSPECTIVE_DESCRIPTIVE", "note": note, "all_table_cells_match_spec": all(all(r["matches_spec"].values()) for r in rows),
              "rows": rows, "caption_and_text_claims": claims}
    (OUT / "table12_rows.json").write_text(json.dumps(result, indent=1) + "\n")
    for r in rows:
        g = r["recomputed"]
        print(f"{r['held_out_unit'][:36]:37s}{r['records'][:34]:35s}{g['cells']:>10s}  {g['inclusion_pct']:34s}{g['wrong_committed']:>12s}  {'ok' if all(r['matches_spec'].values()) else 'DIFFERS ' + str(r['spec'])}")
    for c in claims:
        print(f"{c['claim'][:80]:81s}{c['recomputed']:>14s}  {'ok' if c['matches_spec'] else 'DIFFERS, spec ' + c['spec']}")


# ---------------------------------------------------------------- main Figure 3
def fig3():
    source, out = R1 + "e11_frontier_real_grid.json", {}
    for c, v in load(source)["candidates"].items():
        fixed = [r for r in v["rules"] if r["beta"] != "declared"]
        declared = next(r for r in v["rules"] if r["beta"] == "declared")["frontier"]
        points = {"wrong_pct_of_cells": lambda f: f["false_adapt"] + f["false_freeze"], "committed_pct_of_cells": lambda f: f["adapt"] + f["freeze"]}
        out[c] = {"n": v["n"], "declared_budget_range": v["declared_beta_range"],
                  "declared_budget": {k: 100 * g(declared) / v["n"] for k, g in points.items()}}
        for k, g in points.items():
            xy = [[float(r["beta"]), 100 * g(r["frontier"]) / v["n"]] for r in fixed]
            out[c][k] = xy
            out[c][k + "_tikz"] = " ".join(f"({x:.2f},{y:.2f})" for x, y in xy)
    note = "Accuracy-scale rule on CIFAR-10-C, corruption type held out; x is the fixed budget on the benefit scale. Retrospective."
    (OUT / "fig3_coordinates.json").write_text(json.dumps({"status": "RETROSPECTIVE_DESCRIPTIVE", "note": note, "result_file": source, "candidates": out}, indent=1) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for make in (tab_n3, tab_n4, tab_n5, tab_n6, tab_n7, tab_n8, tab_n9, tab_n10, tab_n11, tab_n12,
                 tab_n13, tab_n14, tab_n15, tab_n16, tab_n17, tab_n18, tab_n19, tab_n20, tab_n21, table12, fig3):
        make()
