"""Every Office-Home number of the paper: file, locating quotation, printed value, and the function that computes it.
A context c holds the parsed result files: e10, s6, s4, s14, f (part f of s10), canon (two single-candidate panels), dup."""
import math
V, H = "val_to_test", "heldout_domain"
EK = {V: "officehome_validation_to_test", H: "officehome_heldout_domain"}
P = lambda c, d: c["e10"][EK[d]]["pooled"]
C = lambda c, d, k: c["e10"][EK[d]]["by_candidate"][k]
q4 = lambda c, k: c["s4"]["quantities"][k]
rng = lambda c, k, f=".0f": f"{q4(c, k)['min']:{f}}--{q4(c, k)['max']:{f}}"
R = lambda c, d, r, s="all": c["s6"]["designs"][d]["subsets"][s]["rules"][r]
G = lambda c, d, g, s="all": c["s6"]["designs"][d]["subsets"][s]["gaps"][g]
L = lambda c, p: c["s6"]["locked_single_candidate_panels"][p]
W = lambda c, d, w: c["s14"]["designs"][d]["subsets"]["all"]["weights"][str(w)]
S = lambda c, k: c["canon"][k]["exact_rank_transfer_score"]
nohelp = lambda s: s["helpful"] - (s["adapt"] - s["false_adapt"])
iv = lambda x, f="+.3f": f"[{x[0]:{f}}, {x[1]:{f}}]"
pc = lambda x, f=".2f": f"{100 * x:{f}}"


def lam(s):
    """Harm weight above which KGA has a lower weighted loss than the fixed policy."""
    d = s["harm_fixed"] - s["harm_kga"]
    x = 1 + (s["regret_kga"] - s["regret_fixed"]) / d if d else math.inf
    return f"{x:.1f}"


def rest(c, d, k, drop=("labelshift",)):
    by = c["e10"][EK[d]]["by_candidate"]
    q = [v for n, v in by.items() if n not in drop]
    return 100 * sum(v[k] * v["n"] for v in q) / sum(v["n"] for v in q)


def tfv(c, d, u, con):
    r, = [x for x in c["f"]["contrasts"] if x["panel"] == f"officehome/{d}" and x["unit"] == u and x["contrast"].startswith(con)]
    return f"boot {iv(r['bootstrap95'])}, t {iv(r['t95'])}"


def g18(c, d, g, s="all"):
    x = G(c, d, g, s)
    return f"{x['gap_pp']:+.3f} cells {iv(x['ci95_cells18'])} cand {iv(x['ci95_cand'])}"


def row(s):
    return (f"{s['n']} & {s['helpful']}/{s['harmful']} & {s['adapt']}/{s['freeze']}/{s['abstain']} & {s['false_adapt']} & {s['false_freeze']} & {100 * s['inclusion']:.1f} & "
            f"{100 * s['regret_kga']:.2f} & {100 * s['regret_adapt']:.2f} & {100 * s['regret_freeze']:.2f} & {100 * s['regret_fixed']:.2f}")


def reg(c, k):
    r = S(c, k)["regret"]
    return f"{r['kga']:.4f} / {r['always_adapt']:.4f} / {r['always_freeze']:.4f}"


def afu(c, k):
    s = S(c, k)
    return f"{s['adapt_count']}/{s['freeze_count']}/{s['abstain_count']}"


p3 = lambda x: f"{x:.3f}"
PR, RE = "primary", "test_stream_seed_replication"
seeds = lambda c, k: c["s4"]["statements_holding_of_100_seeds"][k]
M = "mainsrc/"
U = "supp/"
E = [
 # ---- main text
 ("M1", M + "sec1_intro.tex", "regret was below that of always freezing (1.30 against 1.72 percentage points)", "1.30; 1.72", lambda c: f"{pc(P(c, V)['regret_kga'])}; {pc(P(c, V)['regret_freeze'])}"),
 ("M2", M + "sec1_intro.tex", "a fixed policy chosen per candidate (0.23)", "0.23", lambda c: pc(P(c, V)["regret_fixed"])),
 ("M3", M + "sec1_intro.tex", "most of the advantage over freezing disappeared when the scored domain was held out", "gap to always-freeze 0.42 -> 0.10", lambda c: f"gap to always-freeze {100 * (P(c, V)['regret_freeze'] - P(c, V)['regret_kga']):.2f} -> {100 * (P(c, H)['regret_freeze'] - P(c, H)['regret_kga']):.2f}"),
 ("M4", M + "sec8_results.tex", "KGA issued 67 \\ADAPT, 58 \\FREEZE{} and 365 \\ABSTAIN{} decisions over the 490 cells", "67/58/365 of 490", lambda c: f"{P(c, V)['adapt']}/{P(c, V)['freeze']}/{P(c, V)['abstain']} of {P(c, V)['n']}"),
 ("M5", M + "sec8_results.tex", "with one wrong decision in each direction and 90.8\\% interval inclusion", "1; 1; 90.8", lambda c: f"{P(c, V)['false_adapt']}; {P(c, V)['false_freeze']}; {100 * P(c, V)['inclusion']:.1f}"),
 ("M6", M + "sec8_results.tex", "0 to 5 wrong decisions and 89.6--93.7\\% inclusion over 100 regressor seeds", "0--5; 89.6--93.7", lambda c: f"{rng(c, 'OHval wrong')}; {rng(c, 'OHval inclusion_pct', '.1f')}"),
 ("M7", M + "sec8_results.tex", "Its pooled regret (1.30 percentage points) was below that of always freezing (1.72;", "1.30; 1.72", lambda c: f"{pc(P(c, V)['regret_kga'])}; {pc(P(c, V)['regret_freeze'])}"),
 ("M8", M + "sec8_results.tex", "the interval excludes zero over the 18 distinct cells and over the 14 candidates, but not over the three target domains", "+0.417 cells [+0.189, +0.681] cand [+0.164, +0.703]", lambda c: g18(c, V, "kga vs freeze")),
 ("M8b", M + "sec8_results.tex", "but not over the three target domains, and there is one checkpoint", "(interval over domains not printed)", lambda c: tfv(c, V, "domain", "always_freeze")),
 ("M9", M + "sec8_results.tex", "fixed policy chosen per candidate on the validation cells (0.23)", "0.23", lambda c: pc(P(c, V)["regret_fixed"])),
 ("M10", M + "sec8_results.tex", "Its lower regret than always adapting (4.12) comes from one label-shift-correction candidate", "4.12", lambda c: pc(P(c, V)["regret_adapt"])),
 ("M11", M + "sec8_results.tex", "KGA made 1 non-beneficial update in 67 and the fixed policy 60 in 385", "1 in 67; 60 in 385", lambda c: f"{P(c, V)['false_adapt']} in {P(c, V)['adapt']}; {P(c, V)['fixed_false_adapt']} in {P(c, V)['fixed_adapt']}"),
 ("M12", M + "sec8_results.tex", "random picks at KGA's exposure from the fixed policy's updates average 4.3", "4.3", lambda c: f"{c['s6']['designs'][V]['stored_e10_run']['matched_exposure']['reference_mean']:.1f}"),
 ("M13", M + "sec8_results.tex", "lower weighted loss than KGA and always freezing (0.89 against 1.30 and 1.72 percentage points", "0.89; 1.30; 1.72", lambda c: "; ".join(f"{W(c, V, 5)['rules'][k]['loss_pp']:.2f}" for k in ("gate", "kga", "always_freeze"))),
 ("M13b", M + "sec8_results.tex", "the intervals over cells and over candidates exclude zero, also with the scored domain held out", "both exclude zero (4 gaps)", lambda c: "; ".join(W(c, d, 5)["gaps"][k]["verdict"] for d in (V, H) for k in ("kga", "always_freeze"))),
 ("M14", M + "sec8_results.tex", "The point rule (0.56), a margin tuned on the validation cells (0.52)", "0.56; 0.52", lambda c: "; ".join(f"{W(c, V, 5)['rules'][k]['loss_pp']:.2f}" for k in ("point", "tuned_margin"))),
 ("M15", M + "sec8_results.tex", "(0.48) and a fixed policy chosen per candidate at that weight (0.40)", "0.48; 0.40", lambda c: "; ".join(f"{W(c, V, 5)['rules'][k]['loss_pp']:.2f}" for k in ("tuned_margin_cal", "fixed_w"))),
 ("M15b", M + "sec8_results.tex", "only the gaps to the last two exclude zero under both intervals", "point neither; tuned cells18 only; tuned_cal both; fixed_w both", lambda c: "; ".join(f"{k} {W(c, V, 5)['gaps'][k]['verdict']}" for k in ("point", "tuned_margin", "tuned_margin_cal", "fixed_w"))),
 ("M16", M + "sec8_results.tex", "inclusion fell to 79.0\\% on Office-Home (78.6--82.2\\% over the seeds)", "79.0; 78.6--82.2", lambda c: f"{100 * P(c, H)['inclusion']:.1f}; {rng(c, 'OHdom inclusion_pct', '.1f')}"),
 ("M17", M + "sec8_results.tex", "On Office-Home the advantage over always freezing shrank to about 0.1 points", "0.1", lambda c: f"{100 * (P(c, H)['regret_freeze'] - P(c, H)['regret_kga']):.1f}"),
 ("M18", M + "sec8_results.tex", "Test split, same domains & Office-Home; 14 candidates & 490 & 90.8 & 2 / 125", "490 & 90.8 & 2 / 125", lambda c: f"{P(c, V)['n']} & {100 * P(c, V)['inclusion']:.1f} & {P(c, V)['false_adapt'] + P(c, V)['false_freeze']} / {P(c, V)['adapt'] + P(c, V)['freeze']}"),
 ("M19", M + "sec8_results.tex", "Domain & Office-Home; 14 candidates & 490 & 79.0 & 9 / 87", "490 & 79.0 & 9 / 87", lambda c: f"{P(c, H)['n']} & {100 * P(c, H)['inclusion']:.1f} & {P(c, H)['false_adapt'] + P(c, H)['false_freeze']} / {P(c, H)['adapt'] + P(c, H)['freeze']}"),
 ("M20", M + "sec9_limitations.tex", "it accepted no update that reduced accuracy on Office-Home, at low exposure", "harm 0; exposure 14% of cells", lambda c: f"harm {100 * P(c, V)['harm_kga']:.0f}; exposure {100 * P(c, V)['adapt'] / P(c, V)['n']:.0f}% of cells"),
 ("M21", M + "sec8_results.tex", "the gate mostly kept the frozen model", "35-cell panel A/F/U 0/11/24", lambda c: f"35-cell panel A/F/U {afu(c, PR)}"),
 ("M22", M + "sec10_conclusion.tex", "regret lay below always-freeze and above a fixed policy chosen per candidate", "1.30; 1.72; 0.23", lambda c: "; ".join(pc(P(c, V)[k]) for k in ("regret_kga", "regret_freeze", "regret_fixed"))),
 # ---- supplement B, C-F, L-S
 ("S1", U + "suppB.tex", "Office-Home primary & 35 & 0.0158 & 0.0468 & 0.0158 & 0.0000 & 0.3143", "0.0158 / 0.0468 / 0.0158; 0.0000; 0.3143", lambda c: f"{reg(c, PR)}; {S(c, PR)['fa_u']:.4f}; {S(c, PR)['decision_coverage']:.4f}"),
 ("S2", U + "suppB.tex", "Office-Home stream seeds & 54 & 0.0215 & 0.0458 & 0.0217 & 0.0000 & 0.2778", "0.0215 / 0.0458 / 0.0217; 0.0000; 0.2778", lambda c: f"{reg(c, RE)}; {S(c, RE)['fa_u']:.4f}; {S(c, RE)['decision_coverage']:.4f}"),
 ("S3", U + "suppB.tex", "KGA regret is 0.0158, tying always-freeze (0.0158) and below always-adapt (0.0468), with 0 \\adapt{} decisions", "0.0158 / 0.0468 / 0.0158; 0 ADAPT", lambda c: f"{reg(c, PR)}; {S(c, PR)['adapt_count']} ADAPT"),
 ("S4", U + "suppB.tex", "Archived stream-seed replay & 54 & .0215 / .0458 / .0217 & 1/14/39", "0.0215 / 0.0458 / 0.0217; 1/14/39", lambda c: f"{reg(c, RE)}; {afu(c, RE)}"),
 ("S5", U + "suppB.tex", "has KGA regret 0.0215 versus 0.0458 and 0.0217, a small point advantage relative to each fixed policy", "0.0215 / 0.0458 / 0.0217", lambda c: reg(c, RE)),
 ("S5b", U + "suppB.tex", "the seed-level interval includes zero, so the comparison remains descriptive", "against always-freeze [0.0000, 0.0006]", lambda c: "against always-freeze [{:.4f}, {:.4f}]".format(*S(c, RE)["seed_inference"]["descriptive_seed_bootstrap"]["gaps"]["always_freeze"]["ci95"])),
 ("S6", U + "suppB.tex", "has regret 0.0004, against 0.0215 for KGA, 0.0458 for always-adapt and 0.0217 for always-freeze", "0.0004; 0.0215; 0.0458; 0.0217", lambda c: f"{c['dup']['zero_norm_rule_54']:.4f}; " + "; ".join(f"{S(c, RE)['regret'][k]:.4f}" for k in ("kga", "always_adapt", "always_freeze"))),
 ("S7", U + "suppC_F.tex", "Office--Home primary & 35 & 0 & 11 & 24 & 0 & .0000", "0/11/24; false A 0; 0.0000", lambda c: f"{afu(c, PR)}; false A {S(c, PR)['false_adapt_count']}; {S(c, PR)['fa_u']:.4f}"),
 ("S8", U + "suppC_F.tex", "Office--Home stream-seed repl. & 54 & 1 & 14 & 39 & 0 & .0000", "1/14/39; false A 0; 0.0000", lambda c: f"{afu(c, RE)}; false A {S(c, RE)['false_adapt_count']}; {S(c, RE)['fa_u']:.4f}"),
 ("S9", U + "suppC_F.tex", "\\rev{Office--Home, 14 candidates} & \\rev{490} & \\rev{67} & \\rev{58} & \\rev{365} & \\rev{1} & \\rev{.0020}", "490; 67/58/365; 1; 0.0020", lambda c: f"{P(c, V)['n']}; {P(c, V)['adapt']}/{P(c, V)['freeze']}/{P(c, V)['abstain']}; {P(c, V)['false_adapt']}; {P(c, V)['false_adapt'] / P(c, V)['n']:.4f}"),
 ("S10", U + "suppC_F.tex", "Primary Office-Home and RxRx1 have zero adapt exposure, while the 54-cell Office-Home stream-seed replication has one adapt decision", "0; 1", lambda c: f"{S(c, PR)['adapt_count']}; {S(c, RE)['adapt_count']}"),
 ("S11", U + "suppC_F.tex", "Scoring all 14 recorded Office-Home candidates gives 67 \\ADAPT{} decisions, one of them on a cell with zero benefit", "67; 1", lambda c: f"{P(c, V)['adapt']}; {P(c, V)['false_adapt']}"),
 ("S12", U + "suppC_F.tex", "79.0\\% on Office-Home domains", "79.0", lambda c: f"{100 * P(c, H)['inclusion']:.1f}"),
 ("S13", U + "suppL_S.tex", "Office-Home primary & \\leavevmode\\rev{9 domain-by-composition groups (35 cells)} & 35 & $+0.0310$ \\rev{[$-$0.0125, 0.0777]} & 0.0000 [0.0000, 0.0000]", "+0.0310 [-0.0125, +0.0777]; +0.0000 [+0.0000, +0.0000]", lambda c: "; ".join(f"{g['gap_pp'] / 100:+.4f} [{g['ci95_groups9'][0] / 100:+.4f}, {g['ci95_groups9'][1] / 100:+.4f}]" for g in (L(c, "primary_35")["gaps"]["kga vs adapt"], L(c, "primary_35")["gaps"]["kga vs freeze"]))),
 ("S14", U + "suppL_S.tex", "For Office-Home against always-adapt, resampling the 35 cells gives [0.0032, 0.0612].", "[0.0032, 0.0612]", lambda c: "[{:.4f}, {:.4f}]".format(*c["dup"]["cells35_boot"])),
 # ---- supplement R
 ("R1", U + "suppR.tex", "with an Office-Home domain held out, seed 0 of the refits gives 11 wrong decisions among 88 commitments and 80.0\\% inclusion, against 9 among 87 and 79.0\\% in the table", "11 in 88, 80.0; table 9 in 87, 79.0", lambda c: f"{q4(c, 'OHdom wrong')['seed0']} in {q4(c, 'OHdom committed')['seed0']}, {q4(c, 'OHdom inclusion_pct')['seed0']:.1f}; table {P(c, H)['false_adapt'] + P(c, H)['false_freeze']} in {P(c, H)['adapt'] + P(c, H)['freeze']}, {100 * P(c, H)['inclusion']:.1f}"),
 *[(f"R2 {k}", U + "tab_e10a.tex", k.replace("_", " ") + " & 35", p, lambda c, k=k: row(C(c, V, k))) for k, p in (
   ("conservative", "35 & 2/29 & 0/12/23 & 0 & 1 & 62.9 & 0.03 & 1.78 & 0.03 & 0.03"), ("eata_episodic_aggressive", "35 & 30/3 & 5/0/30 & 1 & 0 & 91.4 & 1.71 & 0.07 & 1.88 & 0.07"),
   ("eata_episodic_mild", "35 & 32/3 & 1/0/34 & 0 & 0 & 94.3 & 1.91 & 0.07 & 1.93 & 0.07"), ("eata_online_aggressive", "35 & 35/0 & 14/0/21 & 0 & 0 & 91.4 & 1.14 & 0.00 & 2.52 & 0.00"),
   ("eata_online_mild", "35 & 35/0 & 15/0/20 & 0 & 0 & 88.6 & 1.21 & 0.00 & 2.64 & 0.00"), ("labelshift", "35 & 0/35 & 0/35/0 & 0 & 0 & 91.4 & 0.00 & 49.58 & 0.00 & 0.00"),
   ("sar_episodic_aggressive", "35 & 28/4 & 2/0/33 & 0 & 0 & 94.3 & 1.68 & 0.15 & 1.89 & 0.15"), ("sar_episodic_mild", "35 & 28/3 & 2/0/33 & 0 & 0 & 94.3 & 1.73 & 0.09 & 1.85 & 0.09"),
   ("sar_online_aggressive", "35 & 23/12 & 0/11/24 & 0 & 0 & 94.3 & 1.58 & 4.68 & 1.58 & 1.58"), ("sar_online_mild", "35 & 31/2 & 7/0/28 & 0 & 0 & 91.4 & 1.71 & 0.10 & 2.24 & 0.10"),
   ("tent_episodic_aggressive", "35 & 28/4 & 3/0/32 & 0 & 0 & 97.1 & 1.90 & 0.07 & 2.10 & 0.07"), ("tent_episodic_mild", "35 & 30/3 & 9/0/26 & 0 & 0 & 91.4 & 1.08 & 0.07 & 1.95 & 0.07"),
   ("tent_online_aggressive", "35 & 13/19 & 0/0/35 & 0 & 0 & 94.3 & 0.96 & 1.00 & 0.96 & 1.00"), ("tent_online_mild", "35 & 35/0 & 9/0/26 & 0 & 0 & 94.3 & 1.51 & 0.00 & 2.46 & 0.00"))],
 ("R2 pooled", U + "tab_e10a.tex", "All 14 candidates & 490", "490 & 350/117 & 67/58/365 & 1 & 1 & 90.8 & 1.30 & 4.12 & 1.72 & 0.23", lambda c: row(P(c, V))),
 ("R3", U + "tab_e10b.tex", "Office-Home, held-out domain (14 candidates) & 490", "490 & 350/117 & 27/60/403 & 2 & 7 & 79.0 & 1.62 & 4.12 & 1.72 & 0.25", lambda c: row(P(c, H))),
 ("R4", U + "suppR.tex", "Over 490 test cells it issued 67 \\ADAPT, 58 \\FREEZE{} and 365 \\ABSTAIN{} decisions. One \\ADAPT{} fell on a cell with exactly zero benefit and one \\FREEZE{} on a helpful cell", "67/58/365; 1; 1", lambda c: f"{P(c, V)['adapt']}/{P(c, V)['freeze']}/{P(c, V)['abstain']}; {P(c, V)['false_adapt']}; {P(c, V)['false_freeze']}"),
 ("R5", U + "suppR.tex", "Over the 100 refits there were 41--74 \\ADAPT{} and 55--63 \\FREEZE{} decisions, 0--5 wrong decisions (median 1) and 89.6--93.7\\% inclusion", "41--74; 55--63; 0--5 (median 1); 89.6--93.7", lambda c: f"{rng(c, 'OHval adapt')}; {rng(c, 'OHval freeze')}; {rng(c, 'OHval wrong')} (median {q4(c, 'OHval wrong')['median']:g}); {rng(c, 'OHval inclusion_pct', '.1f')}"),
 ("R5b", U + "suppR.tex", "no accepted update reduced accuracy in any of them", "100 of 100 seeds", lambda c: f"{seeds(c, 'OHval: no accepted update reduced accuracy (no ADAPT with B < 0)')} of 100 seeds"),
 ("R6", U + "suppR.tex", "KGA abstained on 74\\% of cells (73--80\\% over the refits)", "74; 73--80", lambda c: f"{100 * P(c, V)['abstain'] / P(c, V)['n']:.0f}; {rng(c, 'OHval abstain_pct')}"),
 ("R7", U + "suppR.tex", "Its pooled regret (1.30 percentage points; 1.24--1.44 over the refits) is below always-freeze (1.72)", "1.30; 1.24--1.44; 1.72", lambda c: f"{pc(P(c, V)['regret_kga'])}; {rng(c, 'OHval regret_kga_pp', '.2f')}; {pc(P(c, V)['regret_freeze'])}"),
 ("R8", U + "suppR.tex", "without that candidate always-adapt has regret 0.62 and KGA 1.40", "4.12; 0.62; 1.40", lambda c: f"{pc(P(c, V)['regret_adapt'])}; {rest(c, V, 'regret_adapt'):.2f}; {rest(c, V, 'regret_kga'):.2f}"),
 ("R9", U + "suppR.tex", "it accepts 60 non-beneficial updates (mean harm 0.94 points per such update, 0.115 points averaged over all 490 cells) and freezes 25 helpful cells", "60; 0.94; 0.115; 25", lambda c: f"{P(c, V)['fixed_false_adapt']}; {100 * P(c, V)['harm_fixed'] * P(c, V)['n'] / P(c, V)['fixed_false_adapt']:.2f}; {100 * P(c, V)['harm_fixed']:.3f}; {P(c, V)['fixed_false_freeze']}"),
 ("R10", U + "suppR.tex", "In this run KGA accepted one non-beneficial update and froze one helpful cell, but it left 284 of the 350 helpful cells without the update", "1; 1; 284 of 350", lambda c: f"{P(c, V)['false_adapt']}; {P(c, V)['false_freeze']}; {nohelp(P(c, V))} of {P(c, V)['helpful']}"),
 ("R11", U + "suppR.tex", "only when harm is weighted more than 10.3 times forgone benefit (16.5 with the domain held out)", "10.3; 16.5", lambda c: f"{lam(P(c, V))}; {lam(P(c, H))}"),
 ("R12", U + "suppR.tex", "On Office-Home, inclusion falls to 79.0\\% (78.6--82.2\\% over the refits described above) and is below the validation-to-test value for every seed", "79.0; 78.6--82.2; 100", lambda c: f"{100 * P(c, H)['inclusion']:.1f}; {rng(c, 'OHdom inclusion_pct', '.1f')}; {seeds(c, 'OH inclusion is lower with the domain held out than on validation-to-test')}"),
 ("R13", U + "suppR.tex", "label-shift candidate, whose inclusion falls from 91.4\\% to 20.0\\% while all of its cells are still correctly frozen", "91.4; 20.0; 35; share of the drop 43%", lambda c: f"{100 * C(c, V, 'labelshift')['inclusion']:.1f}; {100 * C(c, H, 'labelshift')['inclusion']:.1f}; {C(c, H, 'labelshift')['freeze']}; share of the drop {100 * (C(c, V, 'labelshift')['inclusion'] - C(c, H, 'labelshift')['inclusion']) * 35 / ((P(c, V)['inclusion'] - P(c, H)['inclusion']) * P(c, V)['n']) if c['e10'] else 0:.0f}%"),
 ("R14", U + "suppR.tex", "it is 9 in the tabulated run, but ranges from 0 to 12 over the refits (median 5, against a median of 1 and a range of 0--5 for validation to test), and it rises for 89 of the 100 seeds", "9; 0--12 (5); 1; 0--5; 89", lambda c: f"{P(c, H)['false_adapt'] + P(c, H)['false_freeze']}; {rng(c, 'OHdom wrong')} ({q4(c, 'OHdom wrong')['median']:g}); {q4(c, 'OHval wrong')['median']:g}; {rng(c, 'OHval wrong')}; {seeds(c, 'OH: wrong decisions rise when the domain is held out')}"),
 ("R15", U + "suppR.tex", "The median number of \\ADAPT{} decisions falls from 56.5 to 30.5", "56.5; 30.5", lambda c: f"{q4(c, 'OHval adapt')['median']:g}; {q4(c, 'OHdom adapt')['median']:g}"),
 ("R16", U + "suppR.tex", "at least one accepted update reduced accuracy in the tabulated run and for 57 of the 100 seeds", "yes; 57", lambda c: f"{'yes' if P(c, H)['harm_kga'] > 0 else 'no'}; {100 - seeds(c, 'OHdom: no accepted update reduced accuracy (no ADAPT with B < 0)')}"),
 ("R17", U + "suppR.tex", "KGA accepted no harmful update on Office-Home, at low exposure and without a regret advantage over a per-candidate fixed policy", "harm 0; 1.30 against 0.23", lambda c: f"harm {100 * P(c, V)['harm_kga']:.0f}; {pc(P(c, V)['regret_kga'])} against {pc(P(c, V)['regret_fixed'])}"),
 # ---- supplement N2 (Table S60 and text)
 *[(f"N1 {d} {r}", U + "tab_n13.tex", quote, pr, lambda c, d=d, r=r: " ".join([f"{R(c, d, r)['regret_pp']:.3f}", f"{R(c, d, r)['adapt']}/{R(c, d, r)['freeze']}/{R(c, d, r)['abstain']}", str(R(c, d, r)["non_beneficial_adapt"])]
      + ([f"range {R(c, d, r)['over_regressor_seeds']['regret_pp']['min']:.3f}--{R(c, d, r)['over_regressor_seeds']['regret_pp']['max']:.3f}, {R(c, d, r)['over_regressor_seeds']['non_beneficial_adapt']['min']:.0f}--{R(c, d, r)['over_regressor_seeds']['non_beneficial_adapt']['max']:.0f}"] if r in ("kga", "point") else [])))
   for d, r, quote, pr in ((V, "adapt", "Always adapt & 4.118 & 490/0/0 & 140 & $+2.819$", "4.118 490/0/0 140"), (V, "freeze", "Always freeze & 1.716 & 0/490/0 & 0 & $+0.417$", "1.716 0/490/0 0"),
     (V, "fixed", "Fixed policy per candidate & 0.230 & 385/105/0 & 60", "0.230 385/105/0 60"), (V, "point", "Point rule & 0.138 (0.120--0.182) & 393/97/0 & 54 (44--54)", "0.138 393/97/0 54 range 0.120--0.182, 44--54"),
     (V, "kga", "KGA & 1.299 (1.241--1.443) & 66/58/366 & 0 (0--1)", "1.299 66/58/366 0 range 1.241--1.443, 0--1"), (H, "adapt", "Always adapt & 4.118 & 490/0/0 & 140 & $+2.492$", "4.118 490/0/0 140"),
     (H, "freeze", "Always freeze & 1.716 & 0/490/0 & 0 & $+0.090$", "1.716 0/490/0 0"), (H, "fixed", "Fixed policy per candidate & 0.246 & 374/116/0 & 54", "0.246 374/116/0 54"),
     (H, "point", "Point rule & 0.221 (0.181--0.334) & 388/102/0 & 58 (52--68)", "0.221 388/102/0 58 range 0.181--0.334, 52--68"), (H, "kga", "KGA & 1.626 (1.545--1.673) & 26/62/402 & 2 (0--7)", "1.626 26/62/402 2 range 1.545--1.673, 0--7"))],
 *[(f"N1g {d} {r}", U + "tab_n13.tex", quote, pr, lambda c, d=d, g=g: g18(c, d, g)) for d, r, g, quote, pr in (
     (V, "adapt", "kga vs adapt", "[$+2.119$, $+3.480$]", "+2.819 cells [+2.119, +3.480] cand [-1.316, +10.325]"), (V, "freeze", "kga vs freeze", "[$+0.189$, $+0.681$]", "+0.417 cells [+0.189, +0.681] cand [+0.164, +0.703]"),
     (V, "fixed", "kga vs fixed", "[$-1.439$, $-0.739$]", "-1.069 cells [-1.439, -0.739] cand [-1.431, -0.673]"), (V, "point, sign turned", "point vs kga", "[$-1.535$, $-0.822$]", "+1.161 cells [+0.822, +1.535] cand [+0.797, +1.483]"),
     (H, "adapt", "kga vs adapt", "[$+1.561$, $+3.352$]", "+2.492 cells [+1.561, +3.352] cand [-1.722, +10.061]"), (H, "freeze", "kga vs freeze", "[$+0.044$, $+0.139$]", "+0.090 cells [+0.044, +0.139] cand [+0.009, +0.195]"),
     (H, "fixed", "kga vs fixed", "[$-1.870$, $-0.942$]", "-1.380 cells [-1.870, -0.942] cand [-1.833, -0.870]"), (H, "point, sign turned", "point vs kga", "[$-1.908$, $-0.958$]", "+1.404 cells [+0.958, +1.908] cand [+0.916, +1.820]"))],
 ("N2", U + "suppN2.tex", "the point rule made 54 non-beneficial updates in 393", "54 in 393", lambda c: f"{R(c, V, 'point')['non_beneficial_adapt']} in {R(c, V, 'point')['adapt']}"),
 ("N3", U + "suppN2.tex", "without it always-adapt has the lower regret (0.62 against 1.40)", "0.62; 1.40", lambda c: f"{R(c, V, 'adapt', 'no_labelshift')['regret_pp']:.2f}; {R(c, V, 'kga', 'no_labelshift')['regret_pp']:.2f}"),
 ("N4", U + "suppN2.tex", "pooled over the 12 gradient-based candidates KGA's regret is also the higher one, although not for each of them", "KGA above always-adapt; exceptions sar_online_aggressive, tent_online_aggressive", lambda c: f"KGA {'above' if R(c, V, 'kga', 'no_prior_correction')['regret_pp'] > R(c, V, 'adapt', 'no_prior_correction')['regret_pp'] else 'below'} always-adapt; exceptions " + (", ".join(k for k, s in sorted(c['e10'][EK[V]]['by_candidate'].items()) if k not in ('labelshift', 'conservative') and s['regret_kga'] < s['regret_adapt'] - 1e-12) or "none")),
 ("N5", U + "suppN2.tex", "the advantage over always-freeze shrinks to 0.09 points, with a candidate interval that excludes zero at 59 of 100 regressor seeds", "0.09; 59", lambda c: f"{G(c, H, 'kga vs freeze')['gap_pp']:.2f}; {G(c, H, 'kga vs freeze')['over_regressor_seeds']['cand_above_zero']}"),
 ("N5b", U + "suppN2.tex", "a $t$ interval over candidates that includes it at seed 0", "(values not printed)", lambda c: tfv(c, H, "candidate", "always_freeze")),
 ("N6", U + "suppN2.tex", "random picks at its exposure average 4.3 and about 4\\% of draws have at most 1; the corresponding share is 0.4--15.5\\% over the regressor seeds of the rerun", "4.3; 4%; 0.4--15.5", lambda c: "{:.1f}; {:.0f}%; {:.1f}--{:.1f}".format(c['s6']['designs'][V]['stored_e10_run']['matched_exposure']['reference_mean'], 100 * c['s6']['designs'][V]['stored_e10_run']['matched_exposure']['share_at_or_below_kga'], *(100 * c['s6']['designs'][V]['safety_matched_exposure']['over_regressor_seeds']['share_at_or_below_kga'][k] for k in ('min', 'max')))),
 ("N7", U + "suppN2.tex", "with the domain held out KGA made 2 in 27 against an average of 1.1", "2 in 27; 1.1", lambda c: f"{P(c, H)['false_adapt']} in {P(c, H)['adapt']}; {c['s6']['designs'][H]['stored_e10_run']['matched_exposure']['reference_mean']:.1f}"),
 ("N8", U + "suppN2.tex", "a single threshold on confidence drop or entropy drop, tuned on validation cells, had about the same regret as the point rule with its 18 features", "0.133; 0.139; 0.138", lambda c: "; ".join(f"{R(c, V, k)['regret_pp']:.3f}" for k in ("one_conf_drop", "one_entropy_drop", "point"))),
 ("N9", U + "suppN2.tex", "with the domain held out the confidence-drop threshold was lower (0.18 against 0.22 points)", "0.18; 0.22", lambda c: f"{R(c, H, 'one_conf_drop')['regret_pp']:.2f}; {R(c, H, 'point')['regret_pp']:.2f}"),
 ("N10", U + "suppN2.tex", "KGA equalled always-freeze on 35 cells and differed from it by one decision on 54, whereas the point rule was below both fixed policies on both", "35 cells KGA 1.582 point 0.253 adapt 4.681 freeze 1.582; 54 cells KGA 2.151 point 0.036 adapt 4.580 freeze 2.172", lambda c: "; ".join(f"{n} cells KGA {L(c, p)['rules']['kga']['regret_pp']:.3f} point {L(c, p)['rules']['point']['regret_pp']:.3f} adapt {L(c, p)['rules']['adapt']['regret_pp']:.3f} freeze {L(c, p)['rules']['freeze']['regret_pp']:.3f}" for n, p in ((35, "primary_35"), (54, "replication_54")))),
 ("N11", U + "suppN2.tex", "the point rule's gap to always-freeze on the 35 cells is 0.46 points with an interval of $-0.27$ to $1.26$ over nine domain-by-composition groups", "0.46 [-0.27, 1.26]", lambda c: "{:.2f} [{:.2f}, {:.2f}]".format(L(c, "primary_35_heldout_domain")["gaps"]["point vs freeze"]["gap_pp"], *L(c, "primary_35_heldout_domain")["gaps"]["point vs freeze"]["ci95_groups9"])),
 ("N12", U + "suppN2.tex", "Of the 1,102 Office-Home records, 176 are identical across two candidates", "1102; 176", lambda c: f"{c['dup']['records']}; {c['dup']['identical']}"),
 ("N13", U + "suppN2.tex", "On Office-Home, validation to test, both exclude zero over cells and over candidates for the gap to always-freeze (in favour of KGA) and to the fixed policy per candidate (against KGA), but over the three target domains neither resolves the gap to always-freeze", "(values not printed)", lambda c: "; ".join(f"{k} {u.split()[0]}: {tfv(c, V, u, n)}" for k, n in (("freeze", "always_freeze"), ("fixed", "fixed")) for u in ("domain x composition x regime", "candidate", "domain"))),
 ("N14", U + "suppN2.tex", "The gap to always-adapt (4.12) excludes zero over cells but not over candidates, under both kinds of interval", "(values not printed)", lambda c: "; ".join(tfv(c, V, u, "always_adapt") for u in ("domain x composition x regime", "candidate"))),
 # ---- supplement T
 ("T1", U + "suppT.tex", "(0.889 against 1.299 and 1.716 points from validation to test; 1.201 against 1.635 and 1.716 with the scored domain held out)", "0.889; 1.299; 1.716; 1.201; 1.635; 1.716", lambda c: "; ".join(p3(W(c, d, 5)["rules"][k]["loss_pp"]) for d in (V, H) for k in ("gate", "kga", "always_freeze"))),
 ("T2", U + "suppT.tex", "it adapted on 152 cells with 7 non-beneficial updates, where KGA adapted on 66 with none and the point rule on 393 with 54", "152/7; 66/0; 393/54", lambda c: "; ".join(f"{W(c, V, 5)['rules'][k]['adapt']}/{W(c, V, 5)['rules'][k]['non_beneficial_adapt']}" for k in ("gate", "kga", "point"))),
 ("T3", U + "suppT.tex", "A margin tuned on validation cells was lower in all four combinations of design and weight, with only one of the two intervals excluding zero in each", "tuned minus gate: -0.370 cells18 only; -0.438 cells18 only; -0.386 cells18 only; -0.523 cand only", lambda c: "tuned minus gate: " + "; ".join(f"{W(c, d, w)['gaps']['tuned_margin']['gap_pp']:+.3f} {W(c, d, w)['gaps']['tuned_margin']['verdict']}" for d in (V, H) for w in (5, 20))),
 ("T4", U + "suppT.tex", "a fixed policy chosen per candidate at the same weight (0.400 points) and a margin tuned only on validation cells that the predictor was not fitted on (0.480 points)", "0.400 both exclude zero; 0.480 both exclude zero", lambda c: "; ".join(f"{W(c, V, 5)['rules'][k]['loss_pp']:.3f} {W(c, V, 5)['gaps'][k]['verdict']}" for k in ("fixed_w", "tuned_margin_cal"))),
 ("T5", U + "suppT.tex", "No difference from the point rule is established at either weight; at weight 5 the point rule had the lower loss in both designs", "point minus gate: -0.330 neither; +0.968 neither; -0.549 cells18 only; +0.551 neither", lambda c: "point minus gate: " + "; ".join(f"{W(c, d, w)['gaps']['point']['gap_pp']:+.3f} {W(c, d, w)['gaps']['point']['verdict']}" for d in (V, H) for w in (5, 20))),
 ("T6", U + "suppT.tex", "(1.169 against 1.299) and depends on the regressor seed: both intervals exclude zero at 88 of 100 seeds, and KGA had the lower loss at 7", "1.169; 1.299; both exclude zero; 88; 7", lambda c: f"{W(c, V, 20)['rules']['gate']['loss_pp']:.3f}; {W(c, V, 20)['rules']['kga']['loss_pp']:.3f}; {W(c, V, 20)['gaps']['kga']['verdict']}; {W(c, V, 20)['gaps']['kga']['over_regressor_seeds']['both_above_zero']}; {W(c, V, 20)['gaps']['kga']['over_regressor_seeds']['gap_negative']}"),
 ("T7", U + "suppT.tex", "the gate's loss at weight 20 was higher than KGA's (1.714 against 1.670), and no difference is established", "1.714; 1.670; neither", lambda c: f"{W(c, H, 20)['rules']['gate']['loss_pp']:.3f}; {W(c, H, 20)['rules']['kga']['loss_pp']:.3f}; {W(c, H, 20)['gaps']['kga']['verdict']}"),
]
