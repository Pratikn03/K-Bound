import json
H = {}
def h(v, *ids):
    for i in ids: H[i] = v
Y, N = "holds, new value", "does not hold"
h(Y, "M1","M2","M4","M7","M9","M10","M12","M13","M14","M15","M16","M22","S9","S12","R6","R7","R8","R9","R11","R5","M6","N2","N3","T1","T2","T4","T6","R2 pooled","R3","R1")
h("holds (0.46 to 0.19 points)", "M3")
h("holds: cells and candidates exclude zero, domains do not", "M8", "M8b", "N13")
h("does not hold: no wrong decision in either direction now", "M5", "R4")
h("does not hold as written: 0 non-beneficial updates in 76; the comparison itself holds", "M11", "S11", "R10")
h("holds", "M13b", "M20", "M18", "R5b", "R12", "S14", "N14", "N12")
H["S14"] = "does not hold: sign reversed, same answer as over groups now"
H["N12"] = "count holds; 'across two candidates' was wrong before too: the 176 records are 44 cells with four identical candidates"
H["M18"] = "row changes; statement holds"
H["M19"] = "row changes; statement holds (coverage below nominal)"
h("does not hold: three gaps exclude zero under both intervals, all but that to the point rule", "M15b")
H["M17"] = "holds with 0.2 instead of 0.1; 5 of 54 ADAPT decisions are now without benefit (2 of 27 before)"
H["M21"] = "holds in number (25 of 35 and 38 of 54 cells keep the frozen model; 414 of 490 for 14 candidates), but always adapting is now the better policy for this candidate"
h("does not hold: the order of the fixed policies reverses; KGA lies between them", "S1", "S2", "S3", "S4", "S5", "N10")
H["S5b"] = "does not hold: the seed-level intervals exclude zero"
H["S6"] = "withdrawn: 0.0108 for the rule against 0.0009 for always-adapt"
h("does not hold: 10 of 35 and 16 of 54 cells adapted, none false", "S7", "S8", "S10")
H["S13"] = "does not hold: against always-adapt the sign reverses; both intervals exclude zero"
H["R13"] = "holds (45% of the drop)"
H["R14"] = "holds, worse over the seeds: 5 wrong in the tabulated run, median 6, rises at 99 of 100 seeds; the maximum is 10 instead of 12"
H["R15"] = "holds, new value"
H["R16"] = "holds, worse: 99 of 100 seeds instead of 57"
H["R17"] = "holds for calibration on the same domains; with the domain held out false adaptations appear"
H["N4"] = "holds more strongly: KGA is below always-adapt for none of the 12 candidates"
H["N5"] = "changes: 0.17 points; the candidate interval excludes zero at all 100 seeds"
H["N5b"] = "does not hold: the t interval over candidates excludes zero"
H["N6"] = "holds, new value (none in 76 against 2.7 on average; about 4%)"
H["N7"] = "does not hold: 5 in 54 against 3.1, KGA is worse than random picks"
H["N8"] = "holds"
H["N9"] = "does not hold: 0.11 against 0.11"
H["N11"] = "does not hold: the point rule adapts everywhere and equals always-adapt (regret 0)"
H["T3"] = "holds more strongly: both intervals exclude zero in all four combinations"
H["T5"] = "holds"
H["T7"] = "order reverses (1.729 against 1.801), still not established"
import entries
for i, *_ in entries.E:
    if i.startswith("R2 ") and i not in H: H[i] = "row of Table S44, new values"
    if i.startswith("N1"): H[i] = "row of Table S60, new values; same sign and same reading"
H["R2 sar_online_aggressive"] = "row of Table S44; reverses: always-adapt 4.68 to 0.00, helpful on 35 of 35 cells"
H["R2 sar_online_mild"] = "row of Table S44; helpful on 35 of 35 cells (31 before)"
H["N1g val_to_test freeze"] = H["N1g heldout_domain freeze"] = "row of Table S60; same sign, larger gap"
missing = [i for i, *_ in entries.E if i not in H]; assert not missing, missing
json.dump(H, open("holds.json", "w"), indent=1)
