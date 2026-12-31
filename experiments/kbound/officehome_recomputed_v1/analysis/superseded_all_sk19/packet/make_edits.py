#!/usr/bin/env python3
"""Builds edits.json and ../officehome.md of the Office-Home packet and checks every number against the new result files.
    python3.11 make_edits.py"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
W = H.parents[1]
A = W.parent / "reruns/officehome_june/analysis"
sys.path.insert(0, str(A))
import compare, entries as e
C = compare.contexts()
n = C["new"]
V, D = e.V, e.H
pv, pd = e.P(n, V), e.P(n, D)
q = lambda k, s: n["s4"]["quantities"][k][s]
r2 = lambda x: f"{100 * x:.2f}"
sar, rep = e.S(n, e.PR), e.S(n, e.RE)
w = lambda d, k, x="loss_pp", t=5: e.W(n, d, t)["rules"][k][x]
both = lambda d, k, t: e.W(n, d, t)["gaps"][k]["verdict"] == "both exclude zero"
rng = lambda k, f: f"{q(k, 'min'):{f}}--{q(k, 'max'):{f}}"
L35, L54 = e.L(n, "primary_35"), e.L(n, "replication_54")
me = lambda d: n["s6"]["designs"][d]["safety_matched_exposure"]
half = lambda x, d=1: f"{int(x * 10 ** d + 0.5 + 1e-9) / 10 ** d:.{d}f}"
p504 = json.loads((A / "trees/new504/experiments/kbound/revision_r1/results/e10_natural_heldout.json").read_text())["officehome_validation_to_test"]["pooled"]
EDITS, FACTS = [], []
zero54 = next(x for x in json.loads((A / "OLD_VS_NEW.json").read_text())["entries"] if x["id"] == "S6")["new"].split(";")[0].strip()


def ed(id, file, old, new, serves, source, why, facts=(), alt=None, action="replace", step="2 (recomputed numbers)"):
    for lit, val in facts:
        val = val if isinstance(val, str) else str(val)
        assert lit == val, (id, "literal", lit, "computed", val)
        assert lit in new, (id, lit, "not in new text")
        FACTS.append(lit)
    EDITS.append(dict(id=id, file=file, action=action, old=old, **({"old_after_removal": alt} if alt else {}), new=new, serves=serves, source=source, why=why, step=step))


E10 = "analysis/trees/new/.../revision_r1/results/e10_natural_heldout.json"
S4 = ".../revision_r5_paper_support/results/s4_natural_seed_sweep.json"
S6 = ".../s6_officehome_rules.json"
S14 = ".../s14_officehome_cost_weighted_gate.json"
CAN = "analysis/trees/new/.../reconciled_panels_v1/canonical_panel_results.json"
v2t, hod = "officehome_validation_to_test.pooled", "officehome_heldout_domain.pooled"

# ================================================================ main text (all places are already inside \rev)
ed("O1", "mainsrc/sec1_intro.tex", "(1.30 against 1.72 percentage points) and above that of a fixed policy chosen per candidate (0.23);",
   "(1.34 against 1.80 percentage points) and above that of a fixed policy chosen per candidate (0.10);", "R2.5a", f"{E10}: {v2t} regret_kga, regret_freeze, regret_fixed",
   "Finding (v). The rest of the sentence holds: the advantage over freezing goes from 0.46 to 0.17 points with the domain held out.",
   [("1.34", r2(pv["regret_kga"])), ("1.80", r2(pv["regret_freeze"])), ("0.10", r2(pv["regret_fixed"]))])
ed("O2", "mainsrc/sec8_results.tex", "(Supplementary Sections~S20.11 and~S23.10).", "(Supplementary Sections~S20.11 and~S23.10; the panel was recomputed for this revision, Supplementary Section~S14).", "R2.5a, R2.5b", "PASS_C C2.3(b)",
   "The pointer words, once, where the panel is introduced. S14 is the typed number of sec:repro; the consistency step checks it.")
ed("O3", "mainsrc/sec8_results.tex",
   "KGA issued 67 \\ADAPT, 58 \\FREEZE{} and 365 \\ABSTAIN{} decisions over the 490 cells of 14 candidates, with one wrong decision in each direction and 90.8\\% interval inclusion (0 to 5 wrong decisions and 89.6--93.7\\% inclusion over 100 regressor seeds, refitted with scikit-learn 1.9.0 on macOS). Its pooled regret (1.30 percentage points) was below that of always freezing (1.72;",
   "KGA issued 78 \\ADAPT, 46 \\FREEZE{} and 366 \\ABSTAIN{} decisions over the 490 cells of 14 candidates, with no wrong decision and 91.0\\% interval inclusion (0 to 4 wrong decisions and 90.0--93.5\\% inclusion over 100 regressor seeds). Its pooled regret (1.34 percentage points) was below that of always freezing (1.80;",
   "R2.5a, R2.3b", f"{E10}: {v2t}; ranges {S4}: OHval wrong, OHval inclusion_pct", "Section 8.5. The statement on the intervals (18 cells and 14 candidates exclude zero, three domains do not) holds: s10 part (f).",
   [("78", pv["adapt"]), ("46", pv["freeze"]), ("366", pv["abstain"]), ("91.0", f"{100 * pv['inclusion']:.1f}"), ("90.0--93.5", rng("OHval inclusion_pct", ".1f")), ("1.34", r2(pv["regret_kga"])), ("1.80", r2(pv["regret_freeze"]))])
assert pv["false_adapt"] == pv["false_freeze"] == 0 and rng("OHval wrong", ".0f") == "0--4"
ed("O4", "mainsrc/sec8_results.tex",
   "fixed policy chosen per candidate on the validation cells (0.23), a comparator added after the first run. Its lower regret than always adapting (4.12) comes from one label-shift-correction candidate. KGA made 1 non-beneficial update in 67 and the fixed policy 60 in 385, but random picks at KGA's exposure from the fixed policy's updates average 4.3,",
   "fixed policy chosen per candidate on the validation cells (0.10), a comparator added after the first run. Its lower regret than always adapting (3.76) comes from one label-shift-correction candidate, without which always adapting is better (0.24 against 1.44). KGA made no non-beneficial update in 78 and the fixed policy 49 in 420, but random picks at KGA's exposure from the fixed policy's updates average 2.7,",
   "R2.5a, R2.4a", f"{E10}: {v2t}; without label shift {S6}: designs.val_to_test.subsets.no_labelshift.rules; {S6}: safety_matched_exposure.reference_mean",
   "The clause on always adapting is new in the main text: without the label-shift candidate the gap now excludes zero under both intervals (it did not before), so the unfavourable half has to be said.",
   [("0.10", r2(pv["regret_fixed"])), ("3.76", r2(pv["regret_adapt"])), ("0.24", f"{e.R(n, V, 'adapt', 'no_labelshift')['regret_pp']:.2f}"), ("1.44", f"{e.R(n, V, 'kga', 'no_labelshift')['regret_pp']:.2f}"),
    ("49 in 420", f"{pv['fixed_false_adapt']} in {pv['fixed_adapt']}"), ("2.7", f"{me(V)['reference_mean']:.1f}")])
assert all(e.G(n, V, "kga vs adapt", "no_labelshift")[k][1] < 0 for k in ("ci95_cells18", "ci95_cand"))
ed("O5", "mainsrc/sec8_results.tex",
   "(0.89 against 1.30 and 1.72 percentage points; the intervals over cells and over candidates exclude zero, also with the scored domain held out). The point rule (0.56), a margin tuned on the validation cells (0.52), the same margin tuned only on those outside the fit (0.48) and a fixed policy chosen per candidate at that weight (0.40) had lower loss still; only the gaps to the last two exclude zero under both intervals",
   "(0.72 against 1.34 and 1.80 percentage points; the intervals over cells and over candidates exclude zero, also with the scored domain held out). The point rule (0.47), a margin tuned on the validation cells (0.32), the same margin tuned only on those outside the fit (0.41) and a fixed policy chosen per candidate at that weight (0.21) had lower loss still; all gaps but that to the point rule exclude zero under both intervals",
   "R2.4a", f"{S14}: designs.val_to_test.subsets.all.weights.5", "Cost-weighted gate. One more rule is now better than the gate with both intervals excluding zero.",
   [("0.72", f"{w(V, 'gate'):.2f}"), ("0.47", f"{w(V, 'point'):.2f}"), ("0.32", f"{w(V, 'tuned_margin'):.2f}"), ("0.41", f"{w(V, 'tuned_margin_cal'):.2f}"), ("0.21", f"{w(V, 'fixed_w'):.2f}")])
assert all(both(d, k, 5) for d in (V, D) for k in ("kga", "always_freeze")) and all(both(V, k, 5) for k in ("tuned_margin", "tuned_margin_cal", "fixed_w")) and not both(V, "point", 5)
ed("O6", "mainsrc/sec8_results.tex", "inclusion fell to 79.0\\% on Office-Home (78.6--82.2\\% over the seeds)", "inclusion fell to 79.6\\% on Office-Home (79.4--82.9\\% over the seeds)", "R2.3a, R2.5a",
   f"{E10}: {hod}.inclusion; {S4}: OHdom inclusion_pct", "Section 8.5, domain held out.", [("79.6", f"{100 * pd['inclusion']:.1f}"), ("79.4--82.9", rng("OHdom inclusion_pct", ".1f"))])
ed("O7", "mainsrc/sec8_results.tex", "over always freezing shrank to about 0.1 points.",
   "over always freezing shrank to about 0.2 points, and 9 of 58 \\ADAPT{} decisions brought no benefit (0 to 10 over the seeds), more than random picks at that exposure (3.4).", "R2.3a, R2.3c, R2.5a",
   f"{E10}: {hod}; {S4}: OHdom false_adapt; {S6}: heldout_domain.safety_matched_exposure.reference_mean", "The false adaptations with the domain held out (2 of 27 before) are now worse than random picks; this unfavourable result must appear where the design is reported.",
   [("0.2", f"{100 * (pd['regret_freeze'] - pd['regret_kga']):.1f}"), ("9 of 58", f"{pd['false_adapt']} of {pd['adapt']}"), ("0 to 10", rng("OHdom false_adapt", ".0f").replace("--", " to ")), ("3.4", f"{me(D)['reference_mean']:.1f}")])
ed("O8", "mainsrc/sec8_results.tex", "Test split, same domains & Office-Home; 14 candidates & 490 & 90.8 & 2 / 125 &", "Test split, same domains & Office-Home; 14 candidates & 490 & 91.0 & 0 / 124 &", "R2.3a", f"{E10}: {v2t}", "Table 12 (tab:transfer).",
   [("490 & 91.0 & 0 / 124", f"{pv['n']} & {100 * pv['inclusion']:.1f} & {pv['false_adapt'] + pv['false_freeze']} / {pv['adapt'] + pv['freeze']}")])
ed("O9", "mainsrc/sec8_results.tex", "Domain & Office-Home; 14 candidates & 490 & 79.0 & 9 / 87 &", "Domain & Office-Home; 14 candidates & 490 & 79.6 & 10 / 102 &", "R2.3a", f"{E10}: {hod}", "Table 12 (tab:transfer).",
   [("490 & 79.6 & 10 / 102", f"{pd['n']} & {100 * pd['inclusion']:.1f} & {pd['false_adapt'] + pd['false_freeze']} / {pd['adapt'] + pd['freeze']}")])
ed("O47", "mainsrc/sec8_results.tex", "and CIFAR-10.1 \\cite{r31} \\rev{(Tent)} the gate mostly kept the frozen model.",
   "and CIFAR-10.1 \\cite{r31} \\rev{(Tent)} the gate mostly kept the frozen model. \\rev{In the primary Office-Home row, which covers one candidate, always-adapt had the lower regret (0.00 against 1.42 percentage points).}",
   "R2.5a, R2.5c", f"{CAN}: primary", "Added by the check. The statement on the gate holds (22 of 35 cells), but with the recomputed records keeping the frozen model is the worse choice for this candidate, and the main text did not say so.",
   [("0.00 against 1.42", f"{100 * sar['regret']['always_adapt']:.2f} against {100 * sar['regret']['kga']:.2f}")])
ed("O10", "mainsrc/sec9_limitations.tex", "Its coverage fell when the deployment domain", "Its coverage fell and false adaptations appeared when the deployment domain", "R2.3c, R2.5a", f"{E10}: false_adapt 0 against 9; {S4}: wrong decisions rise at 99 of 100 seeds",
   "The sentence before it (no update that reduced accuracy, low exposure: 78 of 490 cells) holds at all 100 seeds for calibration on the same domains only.")

# ================================================================ supplement B
T = [("Office-Home primary & 35 & 0.0158 & 0.0468 & 0.0158 & 0.0000 & 0.3143", sar, "35"), ("Office-Home stream seeds & 54 & 0.0215 & 0.0458 & 0.0217 & 0.0000 & 0.2778", rep, "54")]
for i, (old, s, k) in enumerate(T):
    g = s["regret"]
    new = f"{old.split(' & ')[0]} & {k} & \\rev{{{g['kga']:.4f}}} & \\rev{{{g['always_adapt']:.4f}}} & \\rev{{{g['always_freeze']:.4f}}} & {s['fa_u']:.4f} & \\rev{{{s['decision_coverage']:.4f}}}"
    ed(f"O{11 + i}", "supp/suppB.tex", old, new, "R2.5a", f"{CAN}: panels.officehome.{(e.PR, e.RE)[i]}.exact_rank_transfer_score", "Table S5. The order of the fixed policies reverses.")
ed("O13", "supp/suppB.tex", "\\caption{Supplementary accuracy-regret rows. Lower regret is better.", "\\caption{Supplementary accuracy-regret rows. Lower regret is better. \\rev{The Office-Home rows are recomputed and fitted with scikit-learn 1.9.0, the others with 1.8.0.}", "R2.5b",
   f"{CAN}: runtime; stored canonical file: runtime", "The stored rows are from the pinned versions; those were not used here.")
g, m = sar["regret"], rep["regret"]
ed("O14", "supp/suppB.tex",
   "The primary Office-Home row \\cite{r29} is conservative. KGA regret is 0.0158, tying always-freeze (0.0158) and below always-adapt (0.0468), with 0 \\adapt{} decisions. This is a descriptive point-estimate match that evaluates conservative retention rather than selective routing.",
   "The primary Office-Home row \\cite{r29} \\rev{covers one candidate, online SAR with aggressive updates, which helped on all 35 cells. KGA regret is 0.0142, below always-freeze (0.0263) and above always-adapt (0.0000), with 13 \\adapt{} decisions, none of them wrong, and 22 abstentions. Always adapting is therefore the better policy here, and a panel without a harmful cell cannot show that the gate rejects harm.}",
   "R2.5a, R2.5c", f"{CAN}: primary", "The submitted sentence reverses: the large loss of this candidate disappears.",
   [("0.0142", f"{g['kga']:.4f}"), ("0.0263", f"{g['always_freeze']:.4f}"), ("0.0000", f"{g['always_adapt']:.4f}"), ("13", sar["adapt_count"]), ("22", sar["abstain_count"])])
assert min(x["B"] for x in n["canon"][e.PR]["records"]) > 0
ed("O15", "supp/suppB.tex", "Archived stream-seed replay & 54 & .0215 / .0458 / .0217 & 1/14/39", "\\rev{Stream-seed replay} & 54 & \\rev{.0184 / .0009 / .0321} & \\rev{16/0/38}", "R2.5a", f"{CAN}: test_stream_seed_replication", "Table S14.",
   [(".0184 / .0009 / .0321", " / ".join(f"{m[k]:.4f}"[1:] for k in ("kga", "always_adapt", "always_freeze"))), ("16/0/38", e.afu(n, e.RE))])
ed("O16", "supp/suppB.tex",
   "has KGA regret 0.0215 versus 0.0458 and 0.0217, a small point advantage relative to each fixed policy. The three run seeds do not record independent checkpoint identities, and the seed-level interval includes zero, so the comparison remains descriptive.",
   "has KGA regret \\rev{0.0184 versus 0.0009 for always-adapt and 0.0321 for always-freeze; the update helped on 48 of the 54 cells, and always adapting is again the better policy}. The three run seeds do not record independent checkpoint identities, so the comparison remains descriptive.",
   "R2.5a", f"{CAN}: test_stream_seed_replication", "The advantage over both policies is withdrawn. The seed-level intervals no longer include zero ([-0.0220, -0.0111] against always-adapt, [0.0075, 0.0173] against always-freeze); with three seeds of one checkpoint they are not printed.",
   [("0.0184", f"{m['kga']:.4f}"), ("0.0009", f"{m['always_adapt']:.4f}"), ("0.0321", f"{m['always_freeze']:.4f}"), ("48", sum(x["B"] > 0 for x in n["canon"][e.RE]["records"]))])
para = [x for x in (W / "baseline_supp/suppB.tex").read_text().split("\n") if x.startswith("\\rev{\\paragraph{A simpler rule with lower regret on this panel.}")][0]
ed("O17", "supp/suppB.tex", para + "\n\n",
   "\\rev{\\paragraph{A simpler rule with lower regret than KGA on this panel.} On the same 54 cells, the rule ``serve the SAR candidate only if its recorded update norm is exactly zero, and freeze otherwise'' has regret 0.0108. This is lower than KGA (0.0184) and always-freeze (0.0321), but higher than always-adapt (0.0009). We do not propose the rule as a method. It was found after the outcomes had been examined.}\n\n",
   "", "analysis/OLD_VS_NEW.json, S6", "Narrowed. The rule still has lower regret than KGA, so the limitation stays; it is no longer below always-adapt. The sentences on the radius and on other panels are cut. This entry replaces S10 of packets/removal; if S10 was applied first, replace the paragraph as it then stands.",
   [("0.0184", f"{rep['regret']['kga']:.4f}"), ("0.0321", f"{rep['regret']['always_freeze']:.4f}"), ("0.0009", f"{rep['regret']['always_adapt']:.4f}"), ("0.0108", zero54)])

# ================================================================ supplement C-F
ed("O18", "supp/suppC_F.tex", "zero \\ADAPT{} exposure in several rows; Office-Home with 14 candidates is in Section~\\ref{sec:add-natural}", "zero \\ADAPT{} exposure on CCT-20 and CIFAR-10.1; Office-Home with 14 candidates is in Section~\\ref{sec:add-natural}", "R2.5a", f"{CAN}; Tables S5 and S19", "Claim ledger: the two Office-Home rows now have 13 and 16 ADAPT decisions. (If the RxRx1 and ImageNet-C rows are not removed, keep ``in several rows''.)")
ed("O19", "supp/suppC_F.tex", "79.0\\% on Office-Home domains", "79.6\\% on Office-Home domains", "R2.3a", f"{E10}: {hod}.inclusion", "Claim ledger.", [("79.6", f"{100 * pd['inclusion']:.1f}")])
tail = " the 54-cell Office-Home stream-seed replication has one adapt decision. Their zero false-adapt values barely test whether the gate can distinguish a harmful adaptation from a helpful one; they show that the controller declines the candidate under those evidence/calibration contracts. \\rev{Scoring all 14 recorded Office-Home candidates gives 67 \\ADAPT{} decisions, one of them on a cell with zero benefit (Section~\\ref{sec:add-natural}).}"
ed("O20", "supp/suppC_F.tex", "Primary Office-Home and RxRx1 have zero adapt exposure, while" + tail,
   "\\rev{On the two Office-Home rows with online SAR KGA adapted on 13 of 35 and 16 of 54 cells.} Their zero false-adapt values barely test whether the gate can distinguish a harmful adaptation from a helpful one\\rev{, because the update lowered accuracy on none of the 35 and on five of the 54 cells}. \\rev{Scoring all 14 recorded Office-Home candidates gives 78 \\ADAPT{} decisions, none of them on a cell without benefit (Section~\\ref{sec:add-natural}).}",
   "R2.5a, R2.5c", f"{CAN}; {E10}: {v2t}", "The statement that the controller declines the candidate is withdrawn: on these panels declining costs accuracy.",
   [("13 of 35 and 16 of 54", f"{sar['adapt_count']} of {sar['n']} and {rep['adapt_count']} of {rep['n']}"), ("78", pv["adapt"])], alt="Primary Office-Home \\rev{has} zero adapt exposure, while" + tail)
assert sum(x["B"] < 0 for x in n["canon"][e.RE]["records"]) == 5 and pv["false_adapt"] == 0
ed("O21", "supp/suppC_F.tex", "Office--Home primary & 35 & 0 & 11 & 24 & 0 & .0000 & 2 test-stream seeds; ties freeze", "Office--Home primary & 35 & \\rev{13} & \\rev{0} & \\rev{22} & 0 & .0000 & 2 test-stream seeds; \\rev{regret above always-adapt}", "R2.5a", f"{CAN}: primary", "Table S19.",
   [("\\rev{13} & \\rev{0} & \\rev{22}", f"\\rev{{{sar['adapt_count']}}} & \\rev{{{sar['freeze_count']}}} & \\rev{{{sar['abstain_count']}}}")])
ed("O22", "supp/suppC_F.tex", "Office--Home stream-seed repl. & 54 & 1 & 14 & 39 & 0 & .0000 & 3 test-stream seeds; point-only edge", "Office--Home stream-seed repl. & 54 & \\rev{16} & \\rev{0} & \\rev{38} & 0 & .0000 & 3 test-stream seeds; \\rev{regret above always-adapt}", "R2.5a", f"{CAN}: test_stream_seed_replication", "Table S19.",
   [("\\rev{16} & \\rev{0} & \\rev{38}", f"\\rev{{{rep['adapt_count']}}} & \\rev{{{rep['freeze_count']}}} & \\rev{{{rep['abstain_count']}}}")])
ed("O23", "supp/suppC_F.tex", "\\rev{Office--Home, 14 candidates} & \\rev{490} & \\rev{67} & \\rev{58} & \\rev{365} & \\rev{1} & \\rev{.0020}", "\\rev{Office--Home, 14 candidates} & \\rev{490} & \\rev{78} & \\rev{46} & \\rev{366} & \\rev{0} & \\rev{.0000}", "R2.5a", f"{E10}: {v2t}", "Table S19.",
   [("\\rev{78} & \\rev{46} & \\rev{366} & \\rev{0}", " & ".join(f"\\rev{{{pv[k]}}}" for k in ("adapt", "freeze", "abstain", "false_adapt")))])

# ================================================================ supplement L-S
ga, gf = L35["gaps"]["kga vs adapt"], L35["gaps"]["kga vs freeze"]
sg = lambda x: f"${'-' if x < 0 else ''}$" if x < 0 else ""
ed("O24", "supp/suppL_S.tex", "35 & $+0.0310$ \\rev{[$-$0.0125, 0.0777]} & 0.0000 [0.0000, 0.0000] \\\\", "35 & \\rev{$-0.0142$ [$-$0.0201, $-$0.0086]} & \\rev{$+0.0121$ [0.0046, 0.0212]} \\\\", "R2.2b, R2.5a", f"{S6}: locked_single_candidate_panels.primary_35.gaps (divided by 100)", "Table S29.",
   [("$-0.0142$ [$-$0.0201, $-$0.0086]", f"${ga['gap_pp'] / 100:.4f}$ [$-${-ga['ci95_groups9'][0] / 100:.4f}, $-${-ga['ci95_groups9'][1] / 100:.4f}]"), ("$+0.0121$ [0.0046, 0.0212]", f"${gf['gap_pp'] / 100:+.4f}$ [{gf['ci95_groups9'][0] / 100:.4f}, {gf['ci95_groups9'][1] / 100:.4f}]")])
ed("O25", "supp/suppL_S.tex", "\\rev{zero \\ADAPT; lower mean regret than always-adapt, interval includes zero}", "\\rev{13 \\ADAPT; regret above always-adapt, below always-freeze; both intervals exclude zero}", "R2.2b, R2.5a", f"{CAN}: primary", "Table S29, verdict.")
c35 = n["dup"]["cells35_boot"]
ed("O26", "supp/suppL_S.tex", " Other units give other answers. For Office-Home against always-adapt, resampling the 35 cells gives [0.0032, 0.0612].", " For Office-Home against always-adapt, resampling the 35 cells instead gives [$-$0.0200, $-$0.0090].", "R2.2b", "analysis/OLD_VS_NEW.json, S14",
   "Table S29, note. The units no longer give different answers for this row. If the PACS row stays, keep ``Other units give other answers.'' before the PACS sentence.", [("[$-$0.0200, $-$0.0090]", f"[$-${-c35[0]:.4f}, $-${-c35[1]:.4f}]")])
ed("O27", "supp/suppL_S.tex", "The CIFAR primary rows and the supplementary reconciled point estimates have one numerical source:", "\\rev{Except for the recomputed Office-Home rows, which have result files of their own,} the CIFAR primary rows and the supplementary reconciled point estimates have one numerical source:", "R2.5b", "PASS_C C1",
   "The canonical file still holds the June values. Merge with the wording for the recomputed main panel if that packet changes the same sentence.")

# ================================================================ supplement R (all text already blue)
ed("O28", "supp/suppR.tex", "are more sensitive, as noted there.", "are more sensitive, as noted there; the Office-Home panel was recomputed on macOS/arm64 with scikit-learn 1.9.0.", "R2.5b", f"{S4}: versions, platform", "First paragraph of S20.",
   alt="is more sensitive, as noted there.")
EDITS[-1]["new_after_removal"] = "is more sensitive; it was recomputed on macOS/arm64 with scikit-learn 1.9.0, as noted there."
ed("O29", "supp/suppR.tex", "the Office-Home row reported so far covers one harmful-leaning candidate.", "the Office-Home rows reported so far cover one candidate, which helped on nearly every cell.", "R2.5a", f"{CAN}: B > 0 on 35 of 35 and 48 of 54 cells", "False with the recomputed records.")
ed("O30", "supp/suppR.tex",
   "The tables show one run (regressor seed 0, scikit-learn 1.8.0, Linux/x86-64). We also refitted every model with 100 regressor seeds with scikit-learn 1.9.0 on macOS/arm64, and the text gives the lowest and highest values over these refits. The tabulated run is not one of them: with an Office-Home domain held out, seed 0 of the refits gives 11 wrong decisions among 88 commitments and 80.0\\% inclusion, against 9 among 87 and 79.0\\% in the table.",
   "The tables show one run (regressor seed 0, scikit-learn 1.9.0, macOS/arm64). We also refitted every model with 100 regressor seeds in the same environment, and the text gives the lowest and highest values over these refits, of which the tabulated run is one.",
   "R2.3b", f"{S4}: versions, seed0_equals_e10_gate", "Tables and ranges now come from one environment. (Holds for the Camelyon17 rows only if they are removed; they stay a Linux run otherwise.)")
ed("O31", "supp/suppR.tex", "and scored once on the 35 test cells per candidate (Table~\\ref{tab:add-natural-oh}).",
   "and scored once on the 35 test cells per candidate (Table~\\ref{tab:add-natural-oh}). The record file behind this panel lacks one of the 36 test conditions (Clipart, stream seed 1, IID composition, tiny batches), and we kept its 490 cells. With that condition added (504 cells) KGA's regret is 1.36 points against 1.87 for always-freeze, 3.72 for always-adapt and 0.10 for the fixed policy, again without a wrong decision.",
   "R2.5b", "analysis/trees/new504/.../e10_natural_heldout.json: officehome_validation_to_test.pooled", "Not disclosed before. Recommended; can be dropped without touching another entry.",
   [("1.36", r2(p504["regret_kga"])), ("1.87", r2(p504["regret_freeze"])), ("3.72", r2(p504["regret_adapt"])), ("0.10", r2(p504["regret_fixed"])), ("504", p504["n"])])
assert p504["false_adapt"] == p504["false_freeze"] == 0
ed("O32", "supp/suppR.tex", "Retrospective; the test split was already opened. One run (regressor seed 0, scikit-learn 1.8.0, Linux/x86-64); the text gives ranges over regressor seeds.}\n\\label{tab:add-natural-oh}",
   "Retrospective; the test split was already opened. One run (regressor seed 0, scikit-learn 1.9.0, macOS/arm64); the text gives ranges over regressor seeds.}\n\\label{tab:add-natural-oh}", "R2.5b", f"{S4}: versions", "Caption of Table S44; the table itself is tab_e10a.tex of this folder.")
ed("O33", "supp/suppR.tex", "Retrospective. One run (regressor seed 0, scikit-learn 1.8.0, Linux/x86-64); the text gives ranges over regressor seeds.}\n\\label{tab:add-natural-ho}",
   "Retrospective. One run (regressor seed 0, scikit-learn 1.9.0, macOS/arm64); the text gives ranges over regressor seeds.}\n\\label{tab:add-natural-ho}", "R2.5b", f"{S4}: versions", "Caption of Table S45; the table is tab_e10b.tex of this folder (Office-Home row only, for use after the removal of Camelyon17).")
ed("O34", "supp/suppR.tex",
   "Over 490 test cells it issued 67 \\ADAPT, 58 \\FREEZE{} and 365 \\ABSTAIN{} decisions. One \\ADAPT{} fell on a cell with exactly zero benefit and one \\FREEZE{} on a helpful cell; no accepted update reduced accuracy. \\ADAPT{} decisions fall on the helpful candidates and \\FREEZE{} decisions on the harmful ones, and interval inclusion was 90.8\\% against the nominal 90\\%. Over the 100 refits there were 41--74 \\ADAPT{} and 55--63 \\FREEZE{} decisions, 0--5 wrong decisions (median 1) and 89.6--93.7\\% inclusion;",
   "Over 490 test cells it issued 78 \\ADAPT, 46 \\FREEZE{} and 366 \\ABSTAIN{} decisions, none of them wrong. \\ADAPT{} decisions fall on the helpful candidates and \\FREEZE{} decisions on the two harmful ones (label shift and its damped version), and interval inclusion was 91.0\\% against the nominal 90\\%. Over the 100 refits there were 54--87 \\ADAPT{} and 44--51 \\FREEZE{} decisions, 0--4 wrong decisions (median 0.5) and 90.0--93.5\\% inclusion;",
   "R2.5a, R2.3b", f"{E10}: {v2t}, by_candidate; {S4}", "``no accepted update reduced accuracy in any of them'' (end of the sentence) holds at 100 of 100 seeds.",
   [("78", pv["adapt"]), ("46", pv["freeze"]), ("366", pv["abstain"]), ("91.0", f"{100 * pv['inclusion']:.1f}"), ("54--87", rng("OHval adapt", ".0f")), ("44--51", rng("OHval freeze", ".0f")), ("0--4", rng("OHval wrong", ".0f")), ("0.5", f"{q('OHval wrong', 'median'):g}"), ("90.0--93.5", rng("OHval inclusion_pct", ".1f"))])
assert q("OHval harmful_adapt_B_below_0", "max") == 0 and all((s["freeze"] > 0) == (k in ("labelshift", "conservative")) for k, s in n["e10"][e.EK[V]]["by_candidate"].items())
ed("O35", "supp/suppR.tex",
   "KGA abstained on 74\\% of cells (73--80\\% over the refits). Its pooled regret (1.30 percentage points; 1.24--1.44 over the refits) is below always-freeze (1.72). It is below always-adapt (4.12) only because of the label-shift candidate, which is harmful everywhere; without that candidate always-adapt has regret 0.62 and KGA 1.40. The fixed per-candidate policy has much lower regret (0.23), because for most candidates the correct action is the same in nearly every cell. That policy pays in errors: it accepts 60 non-beneficial updates (mean harm 0.94 points per such update, 0.115 points averaged over all 490 cells) and freezes 25 helpful cells. In this run KGA accepted one non-beneficial update and froze one helpful cell, but it left 284 of the 350 helpful cells without the update, almost all of them by abstaining.",
   "KGA abstained on 75\\% of cells (72--80\\% over the refits). Its pooled regret (1.34 percentage points; 1.24--1.48 over the refits) is below always-freeze (1.80). It is below always-adapt (3.76) only because of the label-shift candidate, which is harmful everywhere; without that candidate always-adapt has regret 0.24 and KGA 1.44. The fixed per-candidate policy has much lower regret (0.10), because for most candidates the correct action is the same in nearly every cell. That policy pays in errors: it accepts 49 non-beneficial updates (mean harm 0.96 points per such update, 0.096 points averaged over all 490 cells) and freezes 2 helpful cells. In this run KGA accepted no non-beneficial update and froze no helpful cell, but it left 295 of the 373 helpful cells without the update, all of them by abstaining.",
   "R2.5a, R2.4a", f"{E10}: {v2t}; {S4}: OHval abstain_pct, regret_kga_pp, fixed_harm_per_non_beneficial_update_pp", "Same statements, new values.",
   [("75", f"{100 * pv['abstain'] / 490:.0f}"), ("72--80", rng("OHval abstain_pct", ".0f")), ("1.24--1.48", rng("OHval regret_kga_pp", ".2f")), ("3.76", r2(pv["regret_adapt"])), ("0.24", f"{q('OHval without_labelshift regret_always_adapt_pp', 'seed0'):.2f}"), ("1.44", f"{q('OHval without_labelshift regret_kga_pp', 'seed0'):.2f}"),
    ("0.10", r2(pv["regret_fixed"])), ("49", pv["fixed_false_adapt"]), ("0.96", f"{q('OHval fixed_harm_per_non_beneficial_update_pp', 'seed0'):.2f}"), ("0.096", f"{100 * pv['harm_fixed']:.3f}"), ("295 of the 373", f"{e.nohelp(pv)} of the {pv['helpful']}")])
assert pv["fixed_false_freeze"] == 2
ed("O36", "supp/suppR.tex", "more than 10.3 times forgone benefit (16.5 with the domain held out).", "more than 14.0 times forgone benefit (18.7 with the domain held out).", "R2.4a", f"{E10}: 1 + (regret_kga - regret_fixed)/(harm_fixed - harm_kga)", "Break-even harm weight.", [("14.0", e.lam(pv)), ("18.7", e.lam(pd))])
ed("O37", "supp/suppR.tex", "inclusion falls to 79.0\\% (78.6--82.2\\% over the refits described above)", "inclusion falls to 79.6\\% (79.4--82.9\\% over the refits described above)", "R2.3a", f"{E10}: {hod}; {S4}: OHdom inclusion_pct", "``is below the validation-to-test value for every seed'' and the next sentence (label shift 91.4 to 20.0\\%, a little under half of the drop: 45\\%) hold.",
   [("79.6", f"{100 * pd['inclusion']:.1f}"), ("79.4--82.9", rng("OHdom inclusion_pct", ".1f"))], alt="Inclusion falls to 79.0\\% (78.6--82.2\\% over the refits described above)")
EDITS[-1]["new_after_removal"] = EDITS[-1]["new"].replace("inclusion falls", "Inclusion falls")
hc = n["e10"][e.EK[D]]["by_candidate"]
ed("O38", "supp/suppR.tex",
   "it is 9 in the tabulated run, but ranges from 0 to 12 over the refits (median 5, against a median of 1 and a range of 0--5 for validation to test), and it rises for 89 of the 100 seeds. The median number of \\ADAPT{} decisions falls from 56.5 to 30.5. With the domain held out, at least one accepted update reduced accuracy in the tabulated run and for 57 of the 100 seeds.",
   "it is 10 in the tabulated run (9 false \\ADAPT{} decisions, all on the two episodic Tent candidates, and one false \\FREEZE), but ranges from 1 to 10 over the refits (median 6, against a median of 0.5 and a range of 0--4 for validation to test), and it rises for 99 of the 100 seeds. The median number of \\ADAPT{} decisions falls from 71 to 45. With the domain held out, at least one accepted update reduced accuracy in the tabulated run and for 99 of the 100 seeds.",
   "R2.3a, R2.3c", f"{E10}: {hod}, by_candidate; {S4}: OHdom wrong, statements", "Error control with the domain held out is worse than printed.",
   [("10", pd["false_adapt"] + pd["false_freeze"]), ("from 1 to 10", f"from {q('OHdom wrong', 'min'):.0f} to {q('OHdom wrong', 'max'):.0f}"), ("median 6", f"median {q('OHdom wrong', 'median'):g}"), ("median of 0.5", f"median of {q('OHval wrong', 'median'):g}"), ("0--4", rng("OHval wrong", ".0f")),
    ("rises for 99", f"rises for {e.seeds(n, 'OH: wrong decisions rise when the domain is held out')}"), ("from 71 to 45", f"from {q('OHval adapt', 'median'):g} to {q('OHdom adapt', 'median'):g}"), ("and for 99", f"and for {100 - e.seeds(n, 'OHdom: no accepted update reduced accuracy (no ADAPT with B < 0)')}")])
assert {k for k, s in hc.items() if s["false_adapt"]} == {"tent_episodic_mild", "tent_episodic_aggressive"} and pd["false_adapt"] == 9 and pd["false_freeze"] == 1
ed("O39", "supp/suppR.tex", "coverage did not transfer, as on unseen corruption types (Section~\\ref{sec:add-family})", "coverage did not transfer, as on unseen corruption types (Section~\\ref{sec:add-family}), and false adaptations appeared", "R2.3c", f"{E10}: {hod}.false_adapt", "Summary of S20.11; ``KGA accepted no harmful update on Office-Home'' before it holds for calibration on the same domains.")

# ================================================================ supplement N2 (all text already blue)
ed("O40", "supp/suppN2.tex", "The table is a rerun with scikit-learn 1.9.0 on macOS and differs from the run of Table~\\ref{tab:add-natural-oh} by a few decisions.", "Its KGA rows are the runs of Tables~\\ref{tab:add-natural-oh} and~\\ref{tab:add-natural-ho}.", "", f"{S6}: reproduction assertion against e10", "Both tables now come from the same fits.")
assert (e.R(n, V, "kga")["adapt"], e.R(n, D, "kga")["adapt"]) == (pv["adapt"], pd["adapt"])
ed("O41", "supp/suppN2.tex", "Values are for regressor seed 0 of the rerun with scikit-learn 1.9.0 on macOS,", "Values are for regressor seed 0 (scikit-learn 1.9.0, macOS),", "", f"{S6}: versions", "Caption of Table S60; the table is tab_n13.tex of this folder.")
line = [x for x in (W / "baseline_supp/suppN2.tex").read_text().split("\n") if x.startswith("In the validation-to-test design KGA's regret (1.30 points)")][0]
f3 = lambda d, k: f"{e.R(n, d, k)['regret_pp']:.2f}"
sh = me(V)["over_regressor_seeds"]["share_at_or_below_kga"]
new = ("In the validation-to-test design KGA's regret (1.34 points) was below that of always-freeze (1.80) and above that of the fixed policy per candidate (0.10) and of the point rule (0.13), and all of these intervals exclude zero over cells and over candidates, "
  "as do $t$ intervals for always-freeze and the fixed policy (none was computed for the point rule; Section~\\ref{sec:fur-few-clusters}); the point rule made 41 non-beneficial updates in 400. The gap to always-adapt (3.76) excludes zero over cells but not over candidates, under both kinds of interval, "
  "and comes from one label-shift-correction candidate; without it always-adapt has the lower regret (0.24 against 1.44, both bootstrap intervals excluding zero), and KGA had a lower regret than always-adapt for none of the 12 gradient-based candidates. With the scored domain held out the advantage over always-freeze shrinks to 0.17 points; "
  "its intervals over cells and over candidates still exclude zero, at all 100 regressor seeds, and the fixed policy and the point rule remain well below KGA. In the validation-to-test design KGA made no non-beneficial update in 78, where random picks at its exposure average 2.7 and about 4\\% of draws have none; "
  "the corresponding share is 0.5--12.5\\% over the regressor seeds. With the domain held out KGA made 9 in 58 against an average of 3.4, so there it did worse than random picks. In both designs a single threshold on confidence drop or entropy drop, tuned on validation cells, had about the same regret as the point rule with its 18 features (0.10--0.11 against 0.11--0.13 points). "
  "On the two single-candidate panels of online SAR with aggressive updates (the 35-cell and 54-cell Office-Home rows of Table~\\ref{tab:acc-rows}), always-adapt had the lowest regret (0.00 and 0.09 points), KGA lay between the two fixed policies (1.42 and 1.84, against 2.63 and 3.21 for always-freeze), and the point rule equalled always-adapt on the 35 cells and was above it on the 54 (0.29); "
  "with the scored domain held out the point rule adapted on every cell of both panels.")
t = lambda d, u, c: [x for x in n["f"]["contrasts"] if x["panel"] == f"officehome/{d}" and x["unit"].startswith(u) and x["contrast"].startswith(c)][0]
assert all(t(V, u, c)["verdict"] == "both_exclude_zero" for u in ("domain x", "candidate") for c in ("always_freeze", "fixed")) and all(e.G(n, V, "point vs kga")[k][0] > 0 for k in ("ci95_cells18", "ci95_cand"))
assert t(V, "domain x", "always_adapt")["verdict"] == "both_exclude_zero" and t(V, "candidate", "always_adapt")["verdict"] == "neither"
assert all(s["regret_kga"] >= s["regret_adapt"] - 1e-12 for k, s in n["e10"][e.EK[V]]["by_candidate"].items() if k not in ("labelshift", "conservative"))
gg = e.G(n, D, "kga vs freeze")["over_regressor_seeds"]
assert gg["cells18_above_zero"] == gg["cand_above_zero"] == 100 and all(e.L(n, p)["rules"]["point"]["abstain"] == e.L(n, p)["rules"]["point"]["freeze"] == 0 for p in ("primary_35_heldout_domain", "replication_54_heldout_domain"))
one = [e.R(n, d, k)["regret_pp"] for d in (V, D) for k in ("one_conf_drop", "one_entropy_drop")]
ed("O42", "supp/suppN2.tex", line, new, "R2.4a, R2.5a", f"{S6}: designs, locked_single_candidate_panels; .../s10_part_f.json", "Whole paragraph. Kept statements have new values. Changed: without the label-shift candidate both intervals now exclude zero against KGA; the advantage over always-freeze with the domain held out is resolved over candidates at every seed (59 of 100 before; also under the t interval at seed 0); matched exposure with the domain held out is now against KGA; the single-candidate panels reverse.",
   [("1.34", f3(V, "kga")), ("1.80", f3(V, "freeze")), ("0.10", f3(V, "fixed")), ("0.13", f3(V, "point")), ("41 non-beneficial updates in 400", f"{e.R(n, V, 'point')['non_beneficial_adapt']} non-beneficial updates in {e.R(n, V, 'point')['adapt']}"), ("3.76", f3(V, "adapt")), ("0.17", f"{e.G(n, D, 'kga vs freeze')['gap_pp']:.2f}"),
    ("2.7", f"{me(V)['reference_mean']:.1f}"), ("4", f"{100 * me(V)['share_at_or_below_kga']:.0f}"), ("0.5--12.5", f"{half(100 * sh['min'])}--{half(100 * sh['max'])}"), ("9 in 58", f"{e.R(n, D, 'kga')['non_beneficial_adapt']} in {e.R(n, D, 'kga')['adapt']}"), ("3.4", f"{me(D)['reference_mean']:.1f}"),
    ("0.10--0.11", f"{min(one):.2f}--{max(one):.2f}"), ("0.11--0.13", f"{f3(D, 'point')}--{f3(V, 'point')}"),
    ("0.00 and 0.09", f"{L35['rules']['adapt']['regret_pp']:.2f} and {L54['rules']['adapt']['regret_pp']:.2f}"), ("1.42 and 1.84", f"{L35['rules']['kga']['regret_pp']:.2f} and {L54['rules']['kga']['regret_pp']:.2f}"), ("2.63 and 3.21", f"{L35['rules']['freeze']['regret_pp']:.2f} and {L54['rules']['freeze']['regret_pp']:.2f}"), ("0.29", f"{L54['rules']['point']['regret_pp']:.2f}")])
ed("O43", "supp/suppN2.tex", "Of the 1,102 Office-Home records, 176 are identical across two candidates,", "Of the 1,102 Office-Home records, 176 are shared by four candidates (44 cells on which mild and aggressive online EATA and SAR agree),", "R2.5b", "analysis/compare.py, dup(); same count in the June and the recomputed records", "Counts hold; ``across two candidates'' was not right in the June records either.")
assert n["dup"]["identical"] == 176 and n["dup"]["records"] == 1102

# ================================================================ supplement T (all text already blue)
x3 = lambda d, k, t=5: f"{w(d, k, 'loss_pp', t):.3f}"
ed("O44", "supp/suppT.tex", "(0.889 against 1.299 and 1.716 points from validation to test; 1.201 against 1.635 and 1.716 with the scored domain held out)", "(0.721 against 1.339 and 1.804 points from validation to test; 1.119 against 1.671 and 1.804 with the scored domain held out)", "R2.4a", f"{S14}: weights.5.rules", "S24.4.",
   [("0.721 against 1.339 and 1.804", f"{x3(V, 'gate')} against {x3(V, 'kga')} and {x3(V, 'always_freeze')}"), ("1.119 against 1.671 and 1.804", f"{x3(D, 'gate')} against {x3(D, 'kga')} and {x3(D, 'always_freeze')}")])
ed("O45", "supp/suppT.tex",
   "it adapted on 152 cells with 7 non-beneficial updates, where KGA adapted on 66 with none and the point rule on 393 with 54. These counts are from a rerun with scikit-learn 1.9.0; the run of Table~\\ref{tab:add-natural-oh} (version 1.8.0) has 67 updates by KGA, one of them non-beneficial. It was not the rule with the lowest loss. A margin tuned on validation cells was lower in all four combinations of design and weight, with only one of the two intervals excluding zero in each. From validation to test at weight 5, two rules were lower with both intervals excluding zero: a fixed policy chosen per candidate at the same weight (0.400 points) and a margin tuned only on validation cells that the predictor was not fitted on (0.480 points).",
   "it adapted on 185 cells with 5 non-beneficial updates, where KGA adapted on 78 with none and the point rule on 400 with 41. It was not the rule with the lowest loss. A margin tuned on validation cells was lower in all four combinations of design and weight, with both intervals excluding zero in each. From validation to test at weight 5, two more rules were lower with both intervals excluding zero: a fixed policy chosen per candidate at the same weight (0.211 points) and a margin tuned only on validation cells that the predictor was not fitted on (0.414 points). The last of these was also lower at weight 20 (0.553 against 1.188), with both intervals excluding zero.",
   "R2.4a", f"{S14}: weights.5, weights.20", "The tuned margin is now better than the gate with both intervals excluding zero in all four combinations (one interval before); the margin tuned outside the fit is so from validation to test at both weights (at weight 5 only before).",
   [("185 cells with 5", f"{w(V, 'gate', 'adapt')} cells with {w(V, 'gate', 'non_beneficial_adapt')}"), ("400 with 41", f"{w(V, 'point', 'adapt')} with {w(V, 'point', 'non_beneficial_adapt')}"), ("0.211", x3(V, "fixed_w")), ("0.414", x3(V, "tuned_margin_cal")), ("0.553 against 1.188", f"{x3(V, 'tuned_margin_cal', 20)} against {x3(V, 'gate', 20)}")])
assert both(V, "tuned_margin_cal", 20) and not both(V, "fixed_w", 20) and not any(both(D, k, t_) for k in ("fixed_w", "tuned_margin_cal") for t_ in (5, 20))
assert all(both(d, "tuned_margin", t_) for d in (V, D) for t_ in (5, 20)) and not any(both(d, "point", t_) for d in (V, D) for t_ in (5, 20)) and all(w(d, "point") < w(d, "gate") for d in (V, D))
ov = e.W(n, V, 20)["gaps"]["kga"]["over_regressor_seeds"]
ed("O46", "supp/suppT.tex",
   "(1.169 against 1.299) and depends on the regressor seed: both intervals exclude zero at 88 of 100 seeds, and KGA had the lower loss at 7. With the domain held out the gate's loss at weight 20 was higher than KGA's (1.714 against 1.670), and no difference is established.",
   "(1.188 against 1.339), where both intervals exclude zero at all 100 regressor seeds. With the domain held out the gate's loss at weight 20 was 1.729 against 1.801 for KGA, and no difference is established.",
   "R2.4a", f"{S14}: weights.20.rules, gaps.kga", "The sentence before it (no difference from the point rule is established; at weight 5 the point rule has the lower loss) holds.",
   [("1.188 against 1.339", f"{x3(V, 'gate', 20)} against {x3(V, 'kga', 20)}"), ("1.729 against 1.801", f"{x3(D, 'gate', 20)} against {x3(D, 'kga', 20)}"), ("100", ov["both_above_zero"])])
assert e.W(n, D, 20)["gaps"]["kga"]["verdict"] == "neither"
json.dump(EDITS, open(H / "edits.json", "w"), indent=1, ensure_ascii=False)
print(len(EDITS), "edits;", len(FACTS), "numbers checked against the result files")

# ================================================================ the readable packet
par = "\n".join
J_ = """## Not applied by default: the 15-cell five-checkpoint audit (needs a decision)

The audit in Section S2.4 (Table S14, second row; the paragraphs beginning ``The post-hoc five-checkpoint Office-Home study'' and ``The archived exploratory implementation printed'') was
not recomputed and its PyTorch version is not recorded. It includes SAR. With it in the paper, the sentence of B4.2 (``All adaptation records behind the results reported in this revision were produced with ...'') is not true as it stands. Two ways:

- **Keep** (smallest edit, the approved removal list does not name it): in the B4.2 paragraph replace
  `The software versions of the three-checkpoint panel and of the five-arm SAR study were not recorded;` by
  `The software versions of the three-checkpoint panel, of the five-arm SAR study and of the 15-cell Office-Home audit (Table~\\ref{tab:officehome}) were not recorded;`
  and `five cells of the former` by `five cells of the first`.
- **Remove**: delete the row `Five-checkpoint candidate audit` and the two paragraphs, with one `\\removednote{Removed in revision: the 15-cell Office-Home audit over five source checkpoints.}`; in the caption of Table S5 cut
  `are different from its invalidated five-checkpoint audit`, in Section S5 `The invalidated five-checkpoint Office-Home route and`, in Table S18 `; later five-checkpoint audit reported separately`, in the caption of Table S14 the sentence on the focused route.
"""
rep_ = """## For the reproducibility paragraph (C2.3(a)): platform of this panel

From `run_all.log` and the `host` field of the four result files. Words for the sentence that lists the recomputed panels:

```latex
\\rev{Office-Home (PyTorch 2.5.1 on the Apple GPU under macOS 26.6 on arm64, with the stream batches marked as requiring a gradient; before the run the gradients of the 106 adapted tensors agreed with the CPU to within 0.7\\% at batch sizes 8, 16 and 64)}
```

Exact values: Python 3.12.13, torch 2.5.1, macOS-26.6.2-arm64, run 28 December 2026 00:57 to 05:04; largest relative gradient difference 0.6637% (batch 8), 0.3604% (16), 0.3652% (64), none above 2%. Gate and intervals: Python 3.11.14, numpy 2.3.5, scipy 1.17.1, scikit-learn 1.9.0 on macOS/arm64.
"""
head = f"""# Packet officehome: recomputed Office-Home numbers

Rules: PASS_B B3; PASS_C C1, C2.3, C4 step 2, C5. Numbers: `analysis/OLD_VS_NEW.md` and `.json` in `reruns/officehome_june/`; ``...'' in a source stands for `experiments/kbound/revision_r5_paper_support/results` inside `analysis/trees/new`.

- `officehome/edits.json`: the exact old and new strings of the {len(EDITS)} entries below; apply from this file. Every old string occurs once in the baseline sources. Where the packet `removal` changes the place first, the entry has a second old string (`old_after_removal`).
- `officehome/tab_e10a.tex` (Table S44), `tab_n13.tex` (S60), `tab_e10b.tex` (S45, Office-Home row only): copy into `supp/`. If Camelyon17 were kept, change only the first row of the present `tab_e10b.tex`.
- `officehome/make_edits.py` checks {len(FACTS)} numbers in the new texts against the result files; `officehome/check_edits.py OUTDIR [--after-removal]` applies the packet to a copy. Both orders were applied to a copy and both papers built without an error.
- Marking: places inside an existing `\\rev{{...}}` or in the sections that are blue as a whole (S20, S23, S24) need no new marking; elsewhere the new words carry `\\rev`.
- The pointer words of C2.3(b) are in O2, once.
- Table numbers S5 to S60 in the notes are those before the removals.

## What changed in substance

1. Pooled over 14 candidates the order holds: KGA 1.34 is below always-freeze (1.80) and always-adapt (3.76), above the fixed policy (0.10) and the point rule (0.13). No wrong decision (1 and 1 before), inclusion 91.0%.
2. Against KGA: the gap to the fixed policy grew (1.07 to 1.24 points); without the label-shift candidate always-adapt is better with both intervals excluding zero; with the domain held out 9 of 58 ADAPT decisions brought no benefit (2 of 27 before), more than random picks (3.4), and at 99 of 100 seeds an accepted update lowered accuracy (57 before).
3. For KGA: with the domain held out the advantage over always-freeze is 0.17 points (0.10 before) and excludes zero over candidates at every seed.
4. The two single-candidate rows (online SAR, 35 and 54 cells) reverse: always-adapt 0.0000 and 0.0009, KGA 0.0142 and 0.0184, always-freeze 0.0263 and 0.0321. The statement ``ties always-freeze and avoids the loss of always-adapt'' is withdrawn. The rule ``adapt only at update norm zero'' (0.0108) still has lower regret than KGA, but no longer than always-adapt.
"""
body = []
for x in EDITS:
    b = [f"### {x['id']}: `{x['file']}`", "", f"Step {x['step']}. Action: {x['action']}. Serves: {x['serves'] or '-'}.", "", "Present words:", "", "```latex", x["old"].strip("\n") if len(x["old"]) < 700 else x["old"][:330].strip() + "\n[...]\n" + x["old"].strip()[-160:], "```", ""]
    if "old_after_removal" in x:
        b += ["After the packet `removal`:", "", "```latex", x["old_after_removal"][:400] + (" [...]" if len(x["old_after_removal"]) > 400 else ""), "```", ""]
    b += ["New LaTeX:", "", "```latex", x["new"] or "(nothing)", "```", ""]
    if "new_after_removal" in x:
        b += ["New LaTeX after the packet `removal`:", "", "```latex", x["new_after_removal"], "```", ""]
    b += [f"Source: {x['source']}.", "", x["why"], ""]
    body += b
tabs = "## Tables\n\n" + "\n".join(f"- `supp/{f}`: replace by `packets/officehome/{f}` ({s}). Source: {src}." for f, s, src in (("tab_e10a.tex", "Table S44", E10), ("tab_e10b.tex", "Table S45", E10), ("tab_n13.tex", "Table S60", S6))) + "\n"
(H.parent / "officehome.md").write_text("\n".join([head, tabs, "## Entries", "", *body, rep_, J_]))
