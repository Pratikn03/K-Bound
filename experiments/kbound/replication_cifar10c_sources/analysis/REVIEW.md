# What was done with the review findings

27 December 2026. The findings are in `REVIEW_FINDINGS.md`, which is unchanged. Each one was checked first, on the reviewed script
(SHA-256 `786dd18c0dd7bc03768c206c08c2c160d49e9a6a04f1814ce732fa2053546a28`), with the reviewer's own cases run again in a scratch folder or by reading the code.
All 15 are real. 14 are repaired. F8 is repaired except for design T4, which is stated as an exception. No record of M101 or M102 was seen or looked for.

| | Seen before the repair | Decision | What changed | Test |
|---|---|---|---|---|
| F1 | Run again: 146, 137 and 141 of 300 tied panels got the wrong verdict. Sign-flip p 0.46875 instead of 0.5. | Repaired | Regrets, gaps, signs of B, type sums, bootstrap, sign-flip test, simple gates and all limits use whole images (integers, exact fractions). An accuracy further than 1e-6 from k/2000 is refused. The tolerance version is gone: 4 readings instead of 8. Fits, radii and inclusion still use the stored B. The comparison of M0c with M0s (4.7, G2) had the same fault and also uses whole images now. | `test_exact_ties_in_whole_images`, `test_sign_flip_with_a_type_whose_gap_is_zero`, `test_accuracies_are_whole_images` |
| F2 | Run again: a failed self-test was printed as "report found"; the 24-cell test was absent. | Repaired | Both are printed as passed or failed, and are in `analysis.json`. The text says that the files hold the last test only. A failed report does not stop the program. | `test_failed_gates_are_shown` |
| F3 | Run again: a changed saved record reached the analysis. | Repaired | The hashes of the 15 saved files are in `G4_REPORT.json` and in the freeze entry. The real mode compares both before and after the analysis. | `test_the_saved_records_are_frozen` |
| F4 | Run again: verdicts without label in a stopped run. | Repaired | One function prints every verdict: headline, by checkpoint, M0c, M0s, list of 6.2, list of readings, changes of 4.7, LaTeX table. The versions by reading are capped as well. | `test_a_stopped_real_run_from_the_zip` |
| F5 | Run again (a): "not stated" with no pair shown. Read (b): verdicts judged on one stream seed. | Repaired | (a) Computed pairs are shown; "did not carry over" if one of them is below 80%. (b) No verdict change is listed below two stream seeds, and the output says so. | `test_transfer_wording_with_missing_pairs`, `test_changes_of_the_rerun` |
| F6 | Seen in the output. | Repaired | H10 is shown with both U3 intervals. | `test_h10_shows_its_interval` |
| F7 | Read in the code. | Repaired | Changes of resolved or unresolved are listed for U1 to U3 too. | `test_changes_of_the_rerun` |
| F8 | Read in the code. | Repaired for T2 and T3; exception for T4 | T2 and T3 are computed in both orders. T4 has no split and no salt in the protocol, so a hash order is not defined; it has the grid order only. `VERDICTS.md` says so and gives the largest difference in inclusion between the orders. | `test_transfer_sizes_and_reference` |
| F9 | Read in the code. | Repaired | Ranges for T1 and T2 over the ordered pairs: all, and those with target M101 or M102. | `test_transfer_sizes_and_reference` |
| F10 | Run again: all five cases accepted, and also a record whose `seed` differs from `stream_seed`. | Repaired | Checked now: device `cuda`, benchmark, both seed fields, accuracies in [0, 1] and in whole images, all fields of `fixed`. A null accuracy gave a Python error and is now refused by name. a0 that differs between adapters is counted and printed, not refused. | `test_form_of_a_block` |
| F11 | Run again: records without their two marks reached the analysis. | Repaired | The real mode refuses a GPU name with "INVENTED" and a manifest without a session. | `test_invented_records_without_their_marks_are_refused`, `test_form_of_a_block` |
| F12 | Read in the code. | Repaired | The check raises an exception, and the program refuses `python -O`. | `test_development_rows`, `test_python_o_is_refused` |
| F13 | Run again: "nan" or 1.0, depending on the order. | Repaired | Largest difference over finite values, with the number of cells that have a non-finite one. The function of the frozen bundle is not changed; its value is replaced here. | `test_feature_differences_do_not_depend_on_the_order` |
| F14 | Read in the code. | Repaired | Five path patterns and the home folder. The headings of `AMENDMENTS.md`, the stop entry and the reports of the run are checked before the long computation. | `test_a_local_path_is_refused_before_the_analysis` |
| F15 | Read in the code. | Repaired | Both versions of the simple gates are shown for H11 and in `tab_simple_gates.tex` if they differ. | `test_the_least_favourable_reading_counts` |

## Runs after the repair

- **Tests:** 119 passed (104 before).
- **Gate G4:** passed, exit code 0, 30 of 30 reference values, and part 2 on shuffled copies. All counts and inclusions are as before; regrets and gaps moved by less than 1e-7 pp.
  The verdicts of the table on the saved records and the T0 values did not change. The log is `G4_RUN.log`. The code was not changed after this run.
- **Dry run** from the command line on invented records, with 2 fold assignments instead of 100: ended without error, 13 files, every table marked as invented. The 100 assignments ran inside G4.
- **The reviewer's cases on the repaired script.** Three tied cases: 300 of 300 right in each. 400 random panels: no difference. End-to-end set of 19,440 constructed records in
  the real mode, against the reviewer's own implementation: 99 of 99 designs, 18 of 18 intervals (17 before) and 106 of 106 verdicts agree. H11 for M101 SAR is still not compared.
  Its check of 4.7 reports 15 differences. They come from the change in F1: the reviewer's code uses the 32-bit numbers. A check in whole images agrees in all 15 blocks.
  After the end-to-end run one label in the output was made clearer; G4, the tests and the dry run used the final code.
- **Stopped runs** with M0 on one stream seed, without M0, and with one common stream seed ended without error, and their LaTeX fragments compile.

## Changes to older tests

The constructed panels now have benefits in whole images. The comparisons with published regrets and intervals allow 1e-6 pp instead of 1e-9 or 1e-10,
because the published values were computed from the 32-bit numbers. The copies of invented records that test the real mode also lose their GPU name and
get a session. The search for local paths skips the one place where the review names the pattern.

## Points for the authors

1. **T4 has one order of the fitting rows** (F8). Statement 0.4 asks for all versions of an open choice; the protocol gives none for T4. No verdict depends on it.
2. **Machines before the last one.** The notebook overwrites the reports of the 24-cell test and of the self-test. If the run uses several machines, keep a copy of
   `reports/check_short_test.json` after each one. This program cannot recover them.
3. **A failed gate report does not stop the analysis.** It is printed. The protocol asks for a dated amendment; the program cannot judge one.
4. **Two counts of cells "off by more than 2 pp".** The check in the bundle uses the stored numbers, this script whole images. At a difference of exactly 40 images
   they can disagree by a few cells.
5. **A copied checkpoint would not be noticed by the form check.** Records of M102 that are a relabelled copy of M101 are accepted. The correlation of B between the
   two would be 1.000 in `tab_pairs.tex`. The reviewer's cases show this; it was not a finding, so nothing was changed.
6. **Headings of `AMENDMENTS.md` must not hold a local path**, or the real mode refuses until the heading is changed.
7. `.gitignore` excludes this folder. Git holds no dated copy of the frozen files.

## Not checked

No real Colab output exists here. No program can establish whether an amendment covers NOT_CLOSE or whether a stop entry was written before outcomes were seen.
The repairs were not read by a second person.
