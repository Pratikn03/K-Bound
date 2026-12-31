#!/usr/bin/env python3
"""OLD_VS_NEW.json and OLD_VS_NEW.md from _rows.json (compare.py), PARITY.json, CELLS_OLD_VS_NEW.json."""
import json
from pathlib import Path
A = Path(__file__).resolve().parent
J = lambda n: json.loads((A / n).read_text())
rows, par, cells, sc, cx = J("_rows.json"), J("PARITY.json"), J("CELLS_OLD_VS_NEW.json"), J("scripts_used.json"), J("canonical_old_refit_here.json")["runtime"]
p18 = J("PARITY18.json"); c18 = p18["runtime"]
run = dict(device="Apple GPU (PyTorch MPS), stream batches marked as requiring a gradient", platform="macOS-26.6.2-arm64", python="3.12.13", torch="2.5.1", started="2026-12-28 00:57:44", finished="2026-12-28 05:04:41",
           gradient_check="CPU against MPS before the run: 106 adapted tensors, batch sizes 8, 16 and 64; largest relative difference 0.6637%, none above 2%", analysis_1_9_0=cx, analysis_1_8_0=c18)
json.dump(dict(run=run, note="scikit_learn = library version of the row, the one the submitted paper prints it with; june_rerun_here, new and new504 use it; *_all_1_9_0 = the same with 1.9.0 for every row. new = the 490 test cells of the June input file; new504 = all 504 test cells (sensitivity)", inputs=sc["inputs"], scripts=sc["scripts"], parity=par, parity_1_8_0=p18, entries=rows), open(A / "OLD_VS_NEW.json", "w"), indent=1, ensure_ascii=False)
esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
L = ["# Office-Home: printed numbers, reproduction on the June records, and new values", "",
"## The new run", "",
f"- {run['device']}; {run['platform']}, Python {run['python']}, PyTorch {run['torch']}; {run['started']} to {run['finished']}, all four parts with exit code 0.",
f"- Gradient check: {run['gradient_check']}.",
f"- Analysis (gate, intervals), all on {cx['system']}/{cx['machine']}: rows printed from scikit-learn 1.8.0 are fitted with Python {c18['python']}, numpy {c18['numpy']}, scipy {c18['scipy']}, scikit-learn {c18['scikit_learn']} (`refit_sk18.py`, `trees18`); all others with Python {cx['python']}, numpy {cx['numpy']}, scikit-learn {cx['scikit_learn']} (`trees`).",
"- A first attempt stopped after one cell (routing helper missing); it is not used. The four parts were then run in one go.", "",
"## Match of the four parts with the June files", "",
"Configuration, evidence names and frozen accuracy are identical in every cell. The June test file behind the paper has 490 cells: it was run with `skip = s1/Clipart/test/iid/tiny`, one condition of 14 candidates. The new values below keep these 490 cells; the column \"all 504\" adds the missing condition.", "",
"| Part | Candidate | Cells | Mean benefit June (pp) | new (pp) | +/0/- June | new | Identical cells | Largest change (pp) | Cells with update norm 0 (identical) |", "|---|---|---|---|---|---|---|---|---|---|"]
for n in ("full_target_test", "full_target_val", "repl_target_test", "repl_target_val"):
    for c, d in cells[n]["candidates"].items():
        L.append(f"| {n} | {c} | {d['cells']} | {d['mean_B_pp'][0]:+.2f} | {d['mean_B_pp'][1]:+.2f} | {'/'.join(map(str, d['signs_june']))} | {'/'.join(map(str, d['signs_new']))} | {d['identical_cells']} | {d['largest_change_pp']:.2f} | {d['zero_update_norm'][0]} ({d['cells_without_update']['identical']}) |")
L += ["", "Not only the aggressive online SAR candidate moved: online SAR mild rose by 0.48 points (test) and 0.31 (validation), and the two episodic SAR candidates fell by 0.06 to 0.16 points. All other candidates moved by at most 0.06.",
"In both replication parts every cell with update norm zero is unchanged (35 and 37 of 54); the 19 and 17 cells with an update went from -12.9 and -13.3 points on average to +2.8 and +2.5. Cell list: `CELLS_OLD_VS_NEW.json`.", "",
"## Parity: the paper's scripts on the June records", "", "| Result file | Values compared | Different |", "|---|---|---|"] + [f"| {k} | {v['values']} | {v['different']} |" for k, v in par.items()]
L += ["", "The four last rows of this table are fits with 1.9.0 and are shown for comparison only. With scikit-learn 1.8.0 and NumPy 2.4.4 on macOS/arm64 (`PARITY18.json`):", "", "| Result file | Values compared | Different |", "|---|---|---|"] + [f"| {k} | {v['values']} | {v['different']} |" for k, v in p18["compared"].items()]
nm = lambda k: "validation to test" if k.endswith("test") else "domain held out"
KB = A.parents[4] / "experiments/kbound"; E = "revision_r1/results/e10_natural_heldout.json"
x, y, z = (json.loads(p.read_text()) for p in (KB / E, A / "trees18/old/experiments/kbound" / E, A / "trees/old/experiments/kbound/revision_r1/results/e10_refit_here.json"))
g = lambda s: f"{s['adapt']}/{s['freeze']}/{s['abstain']} & {s['false_adapt']} & {s['false_freeze']} & {100 * s['inclusion']:.1f} & {100 * s['regret_kga']:.2f}"
D = []
for k in ("officehome_validation_to_test", "officehome_heldout_domain"):
    for c in [*x[k]["by_candidate"], "pooled"]:
        a, b, d = (g(q[k]["pooled"] if c == "pooled" else q[k]["by_candidate"][c]) for q in (x, y, z))
        if a != b: D.append(f"| {nm(k)} | {c} | {a} | {b} | {d} |")
L += ["", "- **Reproduced exactly:** the two single-candidate rows (S5, S14, S19, S29) with 1.8.0 on macOS/arm64; Table S60, all ranges over seeds, matched exposure of the rerun, t intervals and Section S24.4 with 1.9.0.",
"- **Not reproduced by any refit on this Mac:** Tables S44 and S45, their text values, Table 12 and the 14-candidate row of Table S19. The stored file gives every printed number, and the generators give the printed tables byte for byte. But the stored run was made on Linux/x86-64 (captions of S44 and S45). With the same scikit-learn, NumPy and SciPy versions on macOS/arm64 the KGA columns differ in the rows below. Columns that need no fit (+/-, Adapt, Freeze, Fixed) are equal in every row. No Linux environment was available here, so the platform is the likely cause and not a shown one.",
"- For these rows the change from printed to new therefore still contains the change of platform. The clean comparison is \"June, refit here\" against \"New\": same machine, same versions, only the records differ.",
"- The interval over the 35 cells in the note of Table S29 is printed as [0.0032, 0.0612]. No script was found; 20,000 resamples with seed 0 give [0.0033, 0.0619], a Monte Carlo difference. The upper end 15.5% of the matched-exposure share is 15.45% in the file.", "",
"KGA columns on the June records (A/F/U & false A & false F & inclusion & regret) where the printed run and the 1.8.0 refit differ:", "", "| Design | Candidate | Printed (1.8.0, Linux) | Refit 1.8.0, macOS | Refit 1.9.0, macOS |", "|---|---|---|---|---|", *D, "",
"New records, seed 0, by library version (pooled over 14 candidates):", "", "| Design | 1.8.0 (Tables S44, S45) | 1.9.0 (Table S60) |", "|---|---|---|"]
u, v = (json.loads((A / t / "new/experiments/kbound" / E).read_text()) for t in ("trees18", "trees"))
L += [f"| {nm(k)} | {g(u[k]['pooled'])} | {g(v[k]['pooled'])} |" for k in ("officehome_validation_to_test", "officehome_heldout_domain")]
L += ["", "With the domain held out the two runs differ in the number of false ADAPT decisions (5 against 9). Neither is the more correct one; the range over 100 seeds is 0 to 10 with median 5.", "",
"All rows below: \"June, refit here\" and both \"New\" columns use the version in the column \"scikit-learn\". `OLD_VS_NEW.json` also holds the values with 1.9.0 for every row.", "",
"## Every printed number", "", "| Id | File | Locating words | scikit-learn | Printed | June, stored result | June, refit here | New (490) | New, all 504 | Statement |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append("| " + " | ".join(esc(x) for x in (r["id"], r["file"], "`" + r["quotation"][:150].replace("`", "'") + "`", r["scikit_learn"], r["printed"], "same" if r["printed_equals_stored"] else r["stored_result_file"], "same" if r["june_rerun_here"] == r["stored_result_file"] else r["june_rerun_here"], r["new"], r.get("new504", ""), r["sentence_holds"])) + " |")
L += ["", "Statements without a number that hold: abstract (coverage below nominal for held-out domains; KGA mostly kept the frozen model), introduction finding (iii), conclusion (regret below always-freeze and above the fixed policy).", "",
"Not recomputed: the 15-cell five-checkpoint audit (Table S14, second row, and two paragraphs of Section S2.4). No PyTorch version is recorded for it. It is removed from the paper (packet entries O48 to O53).", "",
"## How to repeat", "", "    python3.11 prepare.py; ./run_all.sh; python3.11 parity.py; ~/.pyenv/versions/3.12.7/bin/python -B refit_sk18.py; ./run_s6_sk18.sh; python3.11 replication_cells.py; python3.11 compare.py; python3.11 make_holds.py; python3.11 make_new_tables.py; python3.11 write_report.py", "",
"The first version of this comparison, with 1.9.0 for every new value, is kept in `superseded_all_sk19/`."]
(A / "OLD_VS_NEW.md").write_text("\n".join(L) + "\n")
