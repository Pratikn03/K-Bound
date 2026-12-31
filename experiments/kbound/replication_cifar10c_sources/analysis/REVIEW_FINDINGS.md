# Independent review of analyze_replication.py

27 December 2026. **Verdict: GO AFTER FIXES.** Script reviewed: SHA-256 `786dd18c0dd7bc03768c206c08c2c160d49e9a6a04f1814ce732fa2053546a28`.
The fits, splits, radii, transfer designs and verdict rules agree with my own implementation of the protocol text. Two points should be
repaired before freezing (F1, F2). The others are small. Any change means that G4 must be run again, because the freeze compares hashes.

No record of M101 or M102 was seen or looked for. All records used here are the saved ones of M0, or constructed from them.

## Repair before freezing

**F1 (major). Rounding noise in the accuracies is larger than the tolerance meant to catch it (4.1, 5.1, 4.3, 0.4).**
The runner computes accuracy in 32-bit numbers. A stored accuracy differs from k/2000 by up to 3.0e-8, and B by up to 5.9e-8 (5.9e-6 pp). This holds for
all 6,480 saved cells. An exact tie therefore comes out as a small number of either sign. The second reading asks for more than 1e-9 pp, but ties
were off by up to 3.2e-8 pp. Seen, with 300 constructed panels each:
- H11, one gate exactly equal to KGA and three worse: the protocol gives "partly replicated"; the script gave "replicated" in 146.
- H3, gap to always adapt exactly zero: the protocol gives "not replicated"; the script gave "partly replicated" in 137.
- H2, resolved gap exactly at the limit 0.31, which the table includes: the protocol gives "replicated"; the script gave "partly replicated" in 141.

It also changes a reported number without any constructed tie. In my end-to-end panel (SAR, M102) one type had a gap of exactly zero. The script stored 1.7e-8 pp and
gave a sign-flip p of 0.46875. The exact value is 0.5. SAR on the saved records also has a type with gap zero; there the p value is right.
A verdict needs an exact tie, which is rare on complete data (steps of 2.3e-5 pp). The p value needs only one type with gap zero.
*Fix:* score with whole images. Take k = round(2000 a_adapted) - round(2000 a0), refuse a record if an accuracy is further than 1e-6 from k/2000, compute regrets, gaps, type means, the
sign-flip test and comparisons with limits from integer sums. Keep the stored B for fits, radii and inclusion, so that G4 does not move. The tolerance reading can then go. Add the four cases above as tests.

**F2 (major). Failed gates are not shown (6.1, 3.3, 2.4).**
I planted a failed self-test (`passed: false`) and a 24-cell test with NOT_CLOSE in `reports/check_short_test.json`. `VERDICTS.md` said "G3 self-test: report found".
The 24-cell test appeared nowhere, neither in `VERDICTS.md` nor in `analysis.json`. Statement 2.4 makes that test a condition for every new machine.
*Fix:* print passed or failed for the self-test. Read and report `check_short_test.json`. Say that this file holds only the last machine, because the notebook overwrites it.

## Smaller points

- **F3. The saved M0 records are not covered by the freeze (0.3, 4.7).** I changed one saved B after the gate; the real mode went on to the analysis. *Fix:* put the hashes of the 15 saved files into the G4 report and the freeze
  entry, or compare them with the frozen copy in the bundle. Today the two are equal in all 6,480 cells.
- **F4. "Provisional" is missing in places (2.11).** In a stopped run the tables by checkpoint, the M0c table and the checkpoint columns of `tab_verdicts.tex` show verdicts without the label. *Fix:* add it to each.
- **F5. Stopped run with few M0 seeds.** (a) If a pair with source M0 cannot be computed, the 5.5 wording is "not stated", and the pairs that could be computed are not shown in `VERDICTS.md`, even if one is below 80%.
  (b) `rerun_changes` judges M0c with a single stream seed, although 2.11 gives no verdict there (read in the code). *Fix:* show the computed pairs, and "did not carry over" if one is below 80%; skip verdict changes below two seeds.
- **F6. H10 is shown without its interval (5.1).** *Fix:* add the U3 interval, which is already in the JSON file.
- **F7. 4.7 names changes of "resolved" only for the primary gaps.** Intervals for U1 to U3 are computed, but a change there is not listed. *Fix:* list it, or state the restriction in CHOICES.md.
- **F8. T2, T3 and T4 use one order of the fitting rows (0.4).** 0.4 asks for all versions of an open choice. No verdict depends on them. *Fix:* compute both orders, or state the exception beside the table.
- **F9. No ranges for T1 and T2 (4.6 says "every quantity").** The values are listed by pair. *Fix:* give the range over the pairs, or state the exception in the output.
- **F10. Form checks accept some wrong records (2.4, 2.7).** Accepted: a block computed on "CPU" (2.4: no CPU fallback); a manifest with evaluation pool 100 and no gradient workaround; accuracies above 1; another benchmark name; a0 that differs between
  adapters of one condition. The runner hash makes these unlikely. *Fix:* check `device == "cuda"`, all fields of `fixed`, accuracies in [0, 1], the benchmark, and equal a0 (or report the number of differences, since a resumed condition computes a0 again).
- **F11. Invented records can pass once both marks are removed.** Output of `--make-invented` without its marks reached the analysis, because it carries the frozen hashes; its GPU is still called "INVENTED GPU A". Marked data are refused. *Fix:* write no valid hashes into invented
  manifests in a form the real mode accepts, or refuse a device name with "INVENTED" and a manifest without a session.
- **F12. The check of development rows uses `assert` (4.5).** `python -O` removes it. *Fix:* raise an exception, or refuse to run under `-O`.
- **F13. The largest feature difference depends on file order if a cell is not finite.** Two orders gave "nan" and 1.0. *Fix:* use finite values only and report their number.
- **F14. The check for local paths knows only the home folder and `/Users/`, and stops with an error after the whole computation.** *Fix:* add `/private/`, `/Volumes/`, `/home/`, `/content/`, and test AMENDMENTS.md before the analysis.
- **F15. H11 shows the gates in version "own" only,** also when version "frozen" decides. *Fix:* show both if they differ.

Not a fault of the script: `.gitignore` excludes this folder, so git holds no dated copy of the script or of the freeze file.

## What was checked and found right

1. **G4, run by me** with the author's code and the report written to a scratch folder: passed, 30 of 30 reference values, exit code 0. My report is equal to `G4_REPORT.json` in every field.
2. **Own implementation of 4.2 to 4.7** (own hashing, folds, splits, radii). A full set of 19,440 constructed records with two GPU types and one non-finite feature was packed by the bundle's `package_results.py` and analysed in the
   real mode, with the freeze file, gate report, number of fold assignments (2) and results folder replaced for the test. 99 of 99 designs agree (primary, U1-U3, T0-T4, all checkpoints and adapters). 17 of 18 intervals agree; the other one is F1.
   106 of 106 verdicts agree; H11 for M101 SAR (the cell with the non-finite feature) was not compared. Paired description, two ranges checked per adapter, comparison of M0 with the saved records, and counts by environment agree.
   The same code path serves M0, M101 and M102; the sample identifiers do not name the checkpoint.
3. **Verdict rules.** 400 random panels against my own integer version of 5.1 and 5.2: no difference. H2, H3 and H4 rarely reached "replicated" (17, 13, 10 times).
4. **Bootstrap:** six types in alphabetical order, 20,000 draws, seeds 20260827/28, 37/38, 47/48, 2.5% and 97.5% points with linear interpolation, as published.
5. **Refusals.** The unchanged program refuses the real mode without the freeze entry, for a zip and for a folder. A dry run refuses unmarked records. `--m0-compare` opened 12 entries of the zip, none of seed101 or seed102.
   These are guards in this program only; the records are plain text.
6. **Damaged blocks** are refused: missing, duplicated, or both; wrong feature order; ten features; wrong draw hash, checkpoint or stream seed; B not finite or not the difference. Reversed file order is accepted by the form check, and the panel is sorted.
7. **Stopped runs** with M0 on one seed, without M0, and with one common seed end without an error. The last gives no verdict.
8. **LaTeX.** All 11 fragments compile alone, for the full run and the stopped runs. No local path was found in the output.
9. The author's 104 tests pass.

## Choices of the author

I agree with 3, 4, 7 to 13 and 24 to 29 of CHOICES.md as readings of the text. Choice 1 does not do what it says (F1). Choices 6 and 21 leave a gap to 0.4 and 4.6 (F8, F9).

## Not checked

- No real Colab output, and no real gradient report or session list. The layout was taken from the code of the bundle.
- 100 fold assignments were run only inside G4. I did not recompute them; the author's test compares one with the published script.
- M0c in two environments was not tested by me; the author's test covers it.
- The simple gates use the paper's function in both my check and the script.
- The page layout of the tables in the paper.
