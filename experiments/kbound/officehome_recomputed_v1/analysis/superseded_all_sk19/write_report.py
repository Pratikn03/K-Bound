#!/usr/bin/env python3
"""OLD_VS_NEW.json and OLD_VS_NEW.md from _rows.json (compare.py), PARITY.json, CELLS_OLD_VS_NEW.json."""
import json
from pathlib import Path
A = Path(__file__).resolve().parent
J = lambda n: json.loads((A / n).read_text())
rows, par, cells, sc, cx = J("_rows.json"), J("PARITY.json"), J("CELLS_OLD_VS_NEW.json"), J("scripts_used.json"), J("canonical_old_refit_here.json")["runtime"]
run = dict(device="Apple GPU (PyTorch MPS), stream batches marked as requiring a gradient", platform="macOS-26.6.2-arm64", python="3.12.13", torch="2.5.1", started="2026-12-28 00:57:44", finished="2026-12-28 05:04:41",
           gradient_check="CPU against MPS before the run: 106 adapted tensors, batch sizes 8, 16 and 64; largest relative difference 0.6637%, none above 2%", analysis=cx)
json.dump(dict(run=run, note="new = the 490 test cells of the June input file; new504 = all 504 test cells (sensitivity)", inputs=sc["inputs"], scripts=sc["scripts"], parity=par, entries=rows), open(A / "OLD_VS_NEW.json", "w"), indent=1, ensure_ascii=False)
esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
L = ["# Office-Home: printed numbers, reproduction on the June records, and new values", "",
"## The new run", "",
f"- {run['device']}; {run['platform']}, Python {run['python']}, PyTorch {run['torch']}; {run['started']} to {run['finished']}, all four parts with exit code 0.",
f"- Gradient check: {run['gradient_check']}.",
f"- Analysis (gate, intervals): Python {cx['python']}, numpy {cx['numpy']}, scikit-learn {cx['scikit_learn']}, {cx['system']}/{cx['machine']}.",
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
L += ["", "- The results computed for the paper with scikit-learn 1.9.0 on macOS (Table S60, all ranges over seeds, matched exposure, t intervals, Section S24.4) are reproduced exactly.",
"- Tables S44 and S45, their text values, and the two single-candidate rows (S5, S14, S19, S29) were computed with scikit-learn 1.8.0. Their stored files give every printed number and the generators give the printed tables byte for byte, but a refit with 1.9.0 differs by a few decisions (column \"June, refit here\"). That version was not used here, as the task fixes the interpreter.",
"- Not reproduced exactly: the interval over the 35 cells in the note of Table S29 (printed [0.0032, 0.0612]; no script was found; 20,000 resamples with seed 0 give [0.0033, 0.0619], a Monte Carlo difference). The upper end 15.5% of the matched-exposure share is 15.45% in the file.",
"- New values come from one environment throughout (scikit-learn 1.9.0, macOS), also where the printed value came from 1.8.0. For those rows a small part of the change is the library version; compare \"June, refit here\" with \"new\".", "",
"## Every printed number", "", "| Id | File | Locating words | Printed | June, stored result | June, refit here | New (490) | New, all 504 | Statement |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append("| " + " | ".join(esc(x) for x in (r["id"], r["file"], "`" + r["quotation"][:150].replace("`", "'") + "`", r["printed"], "same" if r["printed_equals_stored"] else r["stored_result_file"], "same" if r["june_rerun_here"] == r["stored_result_file"] else r["june_rerun_here"], r["new"], r.get("new504", ""), r["sentence_holds"])) + " |")
L += ["", "Statements without a number that hold: abstract (coverage below nominal for held-out domains; KGA mostly kept the frozen model), introduction finding (iii), conclusion (regret below always-freeze and above the fixed policy).", "",
"Not recomputed: the 15-cell five-checkpoint audit (Table S14, second row, and two paragraphs of Section S2.4). No PyTorch version is recorded for it.", "",
"## How to repeat", "", "    python3.11 prepare.py; ./run_all.sh; python3.11 parity.py; python3.11 replication_cells.py; python3.11 compare.py; python3.11 make_holds.py; python3.11 make_new_tables.py; python3.11 write_report.py", "",
"Label in `s6_officehome_rules.json` of the new trees: \"stored canonical predictions (scikit-learn 1.8.0)\" is a fixed text of the script; there these predictions were made here with 1.9.0."]
(A / "OLD_VS_NEW.md").write_text("\n".join(L) + "\n")
