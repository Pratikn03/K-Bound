# Review of the analysis script before any confirmatory record exists

27 December 2026. Independent reviewer. Reviewed files (SHA-256, first 12 digits): `analyze.py` 684183ec8d86, `pilot_choice.py` 28f624031871, `PROTOCOL_v1.md` 7c35d623b85e, `gen_cells.py` 120836183e1e.
No record or log of this study was opened and no model was run. All tests used invented data or stored CIFAR-10-C records. *Run* means tested by executing code; *read* means checked in the code only.

## Verdict: GO AFTER FIXES

The gates, rules, measures, intervals, limits and verdicts do what the protocol says. **No finding changes a cell, a decision, a regret, an interval or a verdict.** Two refusals can be passed (F1, F2) and must be closed before LOCK part 2. F3 to F6 correct the lock check, two printed statements and the disclosure of an added check. `pilot_choice.py` can be used as it is.

## Findings

| No. | Severity | Finding |
|---|---|---|
| F1 | must fix | The r0 fallback is accepted although all 288 conditions are present, if any one record has a defect of form |
| F2 | must fix | A second real analysis is possible with `--out-dir` |
| F3 | should fix | A lock without the pilot result is accepted, and the variant is not compared with the pilot's choice |
| F4 | should fix | The sentence on low inclusion blames the radius when non-finite cells are the cause |
| F5 | should fix | The study-level line gives the D2 verdicts without differing D3 or DS verdicts (protocol 7.8) |
| F6 | should fix | The rounding check is not in the protocol, and one of the listed choices is not exact for DS |
| F7 | note | An unfinished last line gives a JSON error instead of a refusal |
| F8 | note | Generator versions and the gradient guard are only in the JSON file; the records' hash is taken after the analysis |

**F1.** *Run:* with 864 cells present and one malformed or doubled r1 record, `--r0-fallback` reached the analysis. The test is "any problem", not "incomplete". Protocol 9.5 allows the fallback only if the run is incomplete. In `main`, replace `if not check_records(records, wanted, variant):` by
`if {(c, m) for c in wanted for m in METHODS} <= {(r["condition"], r["method"]) for r in records}:`

**F2.** *Run:* after a first analysis written with `--out-dir x`, a second one was accepted with `--out-dir y` and also with the default folder. In `main`, before `check_lock()` in the real branch, add
`if a.out_dir: sys.exit("refused: --out-dir is for --dry-run only; the real analysis is written to results/")`

**F3.** *Run:* a lock without the key `pilot` is accepted, and the report then leaves out the pilot shares that protocol 8.1 requires in every case. In `check_lock`, after the test of `variant`, add
`if (part1.get("pilot") or {}).get("variant") != part1["variant"] or not part1.get("deadline"): sys.exit("refused: LOCK.json lacks the deadline or the pilot result, or its variant is not the one the pilot chose")`
Protocol 9.2 also puts the class-index file and `prepare_images.py` in part 1, but `analyze.py` does not check them. Add to `files`: `class_index=HERE / "dataset_counts.json", prepare_images=HERE / "prepare_images.py"`. These are the key names proposed in GENERATOR_REVIEW.md, F2. The temporary lock in `tests/test_analysis.py` then needs the same keys.

**F4.** *Run:* with 36 invented non-finite SAR cells, inclusion was 77.4% of 288, but 88.5% of the 252 cells that have an interval. The verdict (c) correctly uses 77.4% (protocol 3.12). The report nevertheless says that this "confirms the known limit" of the usual radius, which is false here. In `candidate_statements`, give the number of non-finite cells and the inclusion on the others, and print the sentence on the known limit only if `100 * kga["included"] < MIN_INCLUSION * (kga["cells"] - kga["no_decision"])`.

**F5.** *Run:* for one invented candidate D2 was PARTIAL SUCCESS and D3 STRONG SUCCESS; the per-candidate sentence names both, the study-level line only D2. In `study_statement`, append to each candidate `, <label> with D3 (secondary)` and the same for DS whenever the label differs from that of D2.

**F6.** The second fit on the stored single-precision values changes no verdict and is labelled as disclosure, but it prints a further "verdict it would give" that the protocol does not mention. It is useful and can stay. Since part 1 is not yet locked, add to protocol 6.13: "For disclosure only, the three KGA gates are fitted a second time on the stored single-precision values. The number of decisions that differ and the verdict they would give are reported. The verdicts of 7.3 use the image counts only."
The second entry of `CHOICES` says that B is exactly (n10 - n01)/400. That holds for D2, D3 and all scoring. DS receives two accuracies and subtracts them itself, so its B differs in the last bits, and the author found that such bits can move DS decisions. Add: "The scaled-radius function takes the two accuracies and forms their difference itself; its fit therefore uses B up to about 1e-16."

**F7.** *Run:* the script stops, so nothing wrong is produced. An interrupted run is the case in which the fallback would be needed. Catch `json.JSONDecodeError` in `read_records` and stop with the line number. The repair belongs in the runner (GENERATOR_REVIEW.md, F3).

**F8.** *Read:* `generator_versions` and `largest_gradient_guard` should also be printed in `analysis.md`, with a warning if the versions differ from protocol 6.12 or the guard exceeds 0.02. Hash the bytes that were parsed, not the file as it is afterwards.

The code for F1 to F5 was tried on an in-memory copy with the refusal tests below: the cases of F1 to F3 are then refused, the proper cases still run, and the two sentences come out right. The original file was not changed.

## Evidence

**1. Scored type absent (*run*).** The accuracies, n10 and n01 of the scored type were replaced by random numbers: for Tent for each of the 12 types, for EATA and SAR for two types each. On the scored type, predictions and radii of D2, D3, DS and the constant radius of the DS fit, and the decisions of all 20 rules, stayed bit-identical. As a control, the predictions for other types changed in all 48 comparisons. So the fixed policies, simple gates and tuned thresholds also use only the other types.

**2. Planted effects (*run*).** 864 invented records per run. Mixed test, regrets, both intervals and verdict were recomputed from the raw counts and the gate's decisions with separate code; all agreed.

| Planted | D2 verdict | Primary gap | ADAPT | Inclusion (%) |
|---|---|---|---|---|
| gate should win | STRONG SUCCESS | +6.845 | 132 | 90.3 |
| gate should lose | FAILURE, worse than always adapt | -10.154 | 0 | 91.0 |
| all cells helpful | NOT INFORMATIVE | 0.000 | 288 | 88.2 |
| all cells harmful | NOT INFORMATIVE | 0.000 | 0 | 90.6 |
| right sign, size depends on the type | PARTIAL SUCCESS, fails (c) | +9.957 | 156 | 11.1 |
| harm mainly in one type | INCONCLUSIVE | +2.822 | 211 | 82.3 |
| mostly harm, gains not visible | FAILURE, never adapts | 0.000 | 0 | 90.6 |
| features carry no information on the sign | FAILURE, never adapts | 0.000 | 0 | 87.2 |
| win, with 36 non-finite cells (one whole type and half of another) | PARTIAL SUCCESS, fails (c) | +6.229 | 136 | 77.4 |

A run with replicate r0 only gave STRONG SUCCESS, FAILURE and STRONG SUCCESS as planted, with the limits 22 and 15.

**3. Sizes (*run*).** Fitting cells, residuals and rank: D2 184 / 80 / 73, D3 264 / 264 / 239, DS 132 / 66 / 61, as in protocol 6.4. With non-finite cells the ranks follow the cells that remain and are reported.

**4. Scaled radius (*read* and *run*).** `build_folds`, `calibrate_fold` and `decide` are called unchanged with the stored configuration, as in part C of the s8 script. Section S23.12 describes the same rule in words: a conformal factor times a local estimate of the error scale.

**5. Refusals (*run*, temporary lock files).** Refused before the records are opened: no part 1, no part 2, a wrong hash of the protocol, runner, generator, image list or weights, a changed `analyze.py`, a DS configuration that is not listed. Refused after opening, without any outcome printed: 863 cells, 600 cells, a type missing, another variant than the locked one, B different from (n10 - n01)/400, an incomplete r0 in the fallback. An incomplete run gave no output in any case. The exceptions are F1 and F2.

**6. Files covered by LOCK part 2 (*run*).** All file openings of a dry run were traced: every repository source or data file read is among the 44 locked files, nothing in the repository was opened for writing, and the records folder was not touched.

**7. pilot_choice.py (*run*).** On 3,000 invented pilots the choice equals a separate calculation with exact fractions (S1 1,343, S2 1,417, exact ties 240, all S1). A missing, doubled or foreign cell and a non-finite B are refused. It prints shares, averages, choice and file hash only.

**8. The author's tests (*run* again).** `tests/test_analysis.py`: all 14 pass (the author's report says 13). `tests/check_stored_cifar10c.py`: 0 failures, output identical to the author's log.

**9. Read against the protocol.** Sections 3.12, 6.2 to 6.13, 7.1 to 7.8 and 8.1 were compared line by line. Apart from the findings above, nothing is missing. Inclusion by type is printed for D2 only; for D3 and DS the report shows the range and the JSON file holds the values.

Limits of this review: the invented data show that the rules are applied correctly, not how the gate will behave on ImageNet-R. The script cannot prevent someone from importing its functions, or from adding the mark "invented" to real records; that remains a matter of procedure.
