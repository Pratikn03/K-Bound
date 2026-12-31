# Which script and inputs stand behind each table

Checked on 27 December 2026 against `origin/main` at 97905c67 and the local branch `revision/r1-analysis-scripts` at
723ba2cc (`git ls-tree -r --name-only`). Table numbers are those of the revised manuscript; labels are given for the
supplement so that a table can be found if a number moves.

## Status codes

- **PUBLIC**: on `origin/main` today.
- **BRANCH**: committed on the local revision branch. Public once that branch is pushed.
- **UNCOMMITTED**: on the authors' disk only. **Pushing the branch does not publish it.** It must be committed first.
  This applies to all of `revision_r3_transfer_map`, `revision_r4_rule_comparison` and `revision_r5_paper_support`.
  The working copy of `.gitignore` has exceptions for all three; the change for r4 and r5 is itself not committed.
- **RELEASE**: only in an archive attached to a GitHub release, according to an earlier audit. The archives were not
  opened for this map.
- **LOCAL RECORDS**: result files that exist on the authors' disk, are ignored by git, and are not planned for the branch.
- **BY HAND**: no script writes the table. The numbers may still be in a result file, which is then named.

Paths: `S/` = `docs/research/kbound/scripts/`, `G/` = `docs/research/kbound/paper/generated/`, `N/` =
`docs/research/kbound/next_phase/`, `K/` = `experiments/kbound/`, `X/` = `experiments/kbound/results/`,
`P/` = `X/reconciled_panels_v1/`, `r1/` to `r5/` = the `K/revision_r*` folders.

"Rerun" in the last column means: run on an export of `origin/main` for this map (macOS/arm64, Python 3.11, numpy 2.3.5,
scikit-learn 1.9.0, not the pinned versions) and compared with the table in the manuscript. "Earlier check" means the same
test done before this map with the pinned versions (numpy 2.4.4, scikit-learn 1.8.0).

## Main paper

| Table | Script | Inputs | Script / inputs | Regenerates the printed numbers? |
|---|---|---|---|---|
| 1-5 | none | none | not applicable | Descriptive; no data |
| 6 | `S/make_tables.py` | `G/kbound_result_manifest.json`, `P/canonical_panel_results.json` | PUBLIC / PUBLIC | Yes, rerun |
| 7 | `S/build_current_policy_interval_diagnostics.py` | `P/canonical_panel_results.json`, `P/current_policy_cluster_inference.json`, `P/source/cifar10c/` | PUBLIC / PUBLIC | Yes with the pinned versions (earlier check). It refits and compares exactly, so with scikit-learn 1.9.0 it stops with a mismatch message |
| 8 | `S/evaluate_task3_decision_rules.py` | `G/current_cifar_baselines_20260912/cells.jsonl` | PUBLIC / PUBLIC | Yes, rerun: its rows are a subset of S11 and S12, retyped. The replay script named in S14.1 needs a local audit file and does not run publicly |
| 9 | `S/make_tables.py` | `G/cct20_release_manifest.json` | PUBLIC / PUBLIC | Yes, rerun |
| 10 | `S/run_population_panel.py` computes the intervals; no script writes the table | `X/task2_imagenetc_population_replay_20260911/population_panel_input.json`; the step that built this file was not found | PUBLIC / LOCAL RECORDS | No. The source checkpoint `X/imagenetc_noise_sarfix/checkpoint.json` is public |
| 11 | `S/make_next_phase_tables.py` | `N/table_sources/calibration_value_summary.json` | PUBLIC / PUBLIC | Yes from the summary, rerun. The cells behind the summary: RELEASE |
| 12 | BY HAND. `r5/make_tables.py` recomputes every cell into `tables/table12_rows.json` | r1 `e3`, `e8`, `e10`, `e12`; r2 `c3`; r3 `t1`; r5 `s2`, `s3`, `s4`, `s7`; public: `P/canonical_panel_results.json`, `G/current_policy_interval_diagnostics.json`, `N/table_sources/calibration_value_summary.json` | UNCOMMITTED / BRANCH (r1, r2), UNCOMMITTED (r3, r5), PUBLIC (rest) | All cells and the listed caption and text values reproduced |

## Supplement

| Table | Label | Script | Inputs | Script / inputs | Regenerates the printed numbers? |
|---|---|---|---|---|---|
| S1 | hoeffding | BY HAND | closed form, sqrt(2 ln(2/delta) / m) | not applicable | Formula only. First row: the formula gives 0.3395 and 0.3545, the table prints 0.3396 and 0.3546 |
| S2 | nonoracle | `K/nonoracle_population_diagnostic.py`; layout by hand | simulation (needs `PYTHONPATH` = repository root) | PUBLIC / none needed | Yes, rerun. One of 48 interval cells moves in the last digit with other library versions (0.939 against 0.940) |
| S3 | synthetic-oracle | `K/synthetic_population_diagnostic.py` | simulation | LOCAL RECORDS / none needed | Not publicly. Script and output are not in the repository or on the branch |
| S4 | replay108-full | as Table 10 | as Table 10 | PUBLIC / LOCAL RECORDS | No |
| S5, S6 | acc-rows, bal-rows | `S/make_tables.py` | `G/kbound_result_manifest.json`, `P/canonical_panel_results.json` | PUBLIC / PUBLIC | Yes, rerun |
| S7 | sar-5seed | none found | `X/imagenetc_sar_bncorrected_v2/` (seeds 0, 1) and `X/imagenetc_sar_bncorrected_v2_seed2_restart_20260913/` (seeds 2-4) | none / LOCAL RECORDS | No |
| S8 | sar27 | none found | `X/imagenetc_sar_official_control_v1/` | none / LOCAL RECORDS | No |
| S9 | sar-arms | `S/kga_task4_matched_sar.py`, then `S/generate_task4_matched_sar_artifacts.py` | `X/task4_matched_sar_v1/` | PUBLIC / PUBLIC | Yes, rerun (numbers; caption wording differs) |
| S10 | imagenetc-h2h | `S/run_decision_baselines.py`; layout by hand | `X/imagenetc_noise_sarfix/checkpoint.json` | PUBLIC / PUBLIC | Only after the table is updated. The submitted KGA rows and the SAR regression row come from an earlier version or run. The current script gives other values, and its Tent KGA row depends on library versions (22 ADAPT pinned, 21 with scikit-learn 1.9.0) |
| S11, S12 | nine-rules, nine-rules-err | `S/evaluate_task3_decision_rules.py` | `G/current_cifar_baselines_20260912/cells.jsonl` | PUBLIC / PUBLIC | Yes, rerun |
| S13 | indep-models | `S/kga_task1_independent_models.py` | `X/task1_independent_models_replication/`; image data | PUBLIC / PUBLIC in part | No. It needs torchvision and image data, and the AETTA input is missing. The printed numbers are in the public file `G/tab_task1_independent_models.tex` |
| S14 | officehome | BY HAND | `P/canonical_panel_results.json` (54-cell row); `docs/research/kbound/audits/empirical_data_quality_2026_08_27/focused_officehome_checkpoints.csv` (15-cell row) | none / PUBLIC | Numbers found in the inputs |
| S15 | camelyon72 | BY HAND | `X/camelyon17_adapt_diagnostic/panel_summary.json`; cells in `X/wilds_kbound_debug_mps/result_73add410.json` | none / PUBLIC | Numbers found in the inputs |
| S16 | arch | `S/analyze_architecture_generalization.py` | `X/imagenetr_protocol_d_size_diverse_panel_v2/result_fb5afb1e.json` | PUBLIC / PUBLIC | Yes, rerun, except the conditional false-ADAPT column and the zero counts, which the script does not write |
| S17 | native | none found | 45 per-cell records not found on the authors' disk or in the repository | none / not available | No |
| S18 | ledger | none | none | not applicable | Descriptive |
| S19 | exposure | BY HAND | `P/canonical_panel_results.json` | none / PUBLIC | Action counts of 12 of the 15 rows were looked up in the input and match; the three CIFAR-10-C rows equal Table 6 |
| S20 | family-sens | `S/analyze_current_policy_cluster_inference.py` (statistics), `scripts/sync_reconciled_panels.py` (table) | `P/source/cifar10c/`; the table writer also reads `K/frontier_sweep_v1/decision_value_results.json` | PUBLIC / PUBLIC, except that last file: BRANCH | Statistics: yes. The table writer stops on `origin/main` because of the missing file (rerun) and runs on a clone of the branch (earlier check). The printed numbers are in the public file `G/current_policy_family_sensitivity.tex` |
| S21 | family-inclusion | as Table 7 | as Table 7 | PUBLIC / PUBLIC | As Table 7 |
| S22 | provenance | none | none | not applicable | Descriptive |
| S23, S24 | cct-contrasts, cct-locations | `S/make_tables.py` | `G/cct20_release_manifest.json` | PUBLIC / PUBLIC | Yes, rerun |
| S25-S28 | features, failures, lock, dependencies | none | none | not applicable | Descriptive |
| S29 | synthesis | BY HAND: `S/generate_statistical_synthesis_tables.py` prints typed constants | none read for this table | PUBLIC / not applicable | No computation stands behind it. The typed CCT-20 interval differs from the printed one, and no source supports the submitted Office-Home and PACS intervals (earlier check) |
| S30 | group-risk | `S/make_next_phase_tables.py` | `N/table_sources/calibration_group_risk.json` | PUBLIC / PUBLIC | Yes from the summary, rerun. The cells behind it: RELEASE |
| S31-S33 | group-inclusion, reconstructed, tent-sens | `S/build_empirical_synthesis.py` | `output/next_phase/calibration_value_v1/` | PUBLIC / RELEASE | Not from a clone: the script stops on missing files (rerun). The means in S32 can be recomputed from `P/source/cifar10c/`, which is public |
| S34 | add-coverage | `r1/e1_coverage_factorial.py`, `r1/make_tables.py` | `P/source/cifar10c/` | BRANCH / PUBLIC | Yes |
| S35 | add-margin | `r1/e2_fixed_margin.py`, `r1/make_tables.py` | `G/current_cifar_baselines_20260912/cells.jsonl`, `P/source/cifar10c/`, `P/source/imagenetc/` | BRANCH / PUBLIC | Yes |
| S36 | add-cct | `r1/e3_cct20_calibration.py`, `r1/make_tables.py` | CCT-20 evidence bundle | BRANCH / RELEASE | Yes from the saved result (BRANCH); a rerun of `e3` needs the bundle |
| S37 | add-small | `r1/e4_small_benefit.py`, `r1/make_tables.py` | simulation | BRANCH / none needed | Yes |
| S38 | add-frontier | `r1/e5_sampled_frontier.py`, `r1/make_tables.py` | simulation, but the script also requires the CCT-20 bundle to start | BRANCH / RELEASE | Yes from the saved result |
| S39 | add-beta | `r1/e6_beta_sweep.py`, `r1/make_tables.py` | saved output of `e5` | BRANCH / BRANCH | Yes; the CCT-20 cells behind it need the bundle (RELEASE) |
| S40 | add-compare | `r1/e7_frontier_vs_kga.py`, `r1/make_tables.py` | simulation | BRANCH / none needed | Yes |
| S41 | add-family | `r1/e8_heldout_family_reliability.py`, `r1/make_tables.py` | `P/source/cifar10c/` | BRANCH / PUBLIC | Yes |
| S42 | add-cost | `r1/e9_matched_exposure_cost.py`, `r1/make_tables.py` | `P/source/cifar10c/`, `P/source/imagenetc/` | BRANCH / PUBLIC | Yes |
| S43 | add-compute | BY HAND (sums of recorded medians) | `N/deployment_results.md` | none / PUBLIC | Stage medians found in the input |
| S44, S45 | add-natural-oh, add-natural-ho | `r1/e10_natural_heldout.py`, `r1/make_tables.py` | `P/source/officehome/`, `P/source/camelyon17_b_v2/` | BRANCH / PUBLIC | Yes from the saved result. A refit on another platform or library version changes these small panels |
| S46 | add-realgrid | `r1/e11_frontier_real_grid.py`, `r1/make_tables.py` | `P/source/cifar10c/` | BRANCH / PUBLIC | Yes |
| S47 | add-checkpoint | `r1/e12_heldout_checkpoint.py`, `r1/make_tables.py` | `X/task1_independent_models_replication/task1_mixed_sign_records_checkpoint.json` | BRANCH / PUBLIC | Yes |
| S48 | transport-synth | `S/make_next_phase_tables.py` | `N/table_sources/paired_transport_summary.json` | PUBLIC / PUBLIC | Yes from the summary, rerun |
| S49 | fur-necessity | `K/necessity_v1/rerun_current_panels/necessity_nn.py`; table BY HAND | `P/source/cifar10c/`, `P/source/imagenetc/` | BRANCH / PUBLIC | All counts are in the saved `necessity_nn_results.json` (BRANCH) |
| S50 | fur-episode | `K/frontier_sweep_v1/rerun_current_panels/beta_estimability/episode_beta.py`, then `r5/s2_episode_budget_ranges.py`, then `r5/make_tables.py` | `P/source/cifar10c/`, `P/source/imagenetc/` | BRANCH, UNCOMMITTED (both r5 scripts) / PUBLIC | Yes |
| S51 | fur-controls | `r2/c1_label_shuffle.py`, `r2/c2_noise_features.py`, then `r5/make_tables.py` | `P/source/cifar10c/` | BRANCH, UNCOMMITTED (r5) / PUBLIC | Yes, byte-identical |
| S52 | fur-severity | `r2/c3_heldout_severity.py`, then `r5/make_tables.py` | `P/source/cifar10c/`, `P/source/imagenetc/` | BRANCH, UNCOMMITTED (r5) / PUBLIC | Yes, byte-identical |
| S53, S54 | new | `r3/t1_transfer_map.py`, `r5/s3_split_sensitivity.py`, then `r5/make_tables.py` | `P/source/cifar10c/`, `P/source/imagenetc/` | UNCOMMITTED / PUBLIC | Yes |
| S55 | new | `r3/t2_seed_sensitivity.py`, then `r5/make_tables.py` | `P/source/cifar10c/`; published row: `P/canonical_panel_results.json`, `G/current_policy_interval_diagnostics.json` | UNCOMMITTED / PUBLIC | Yes |
| S56 | new (`tab_n10.tex`) | `r5/s5_fold_assignment_sensitivity.py`, `r5/s9_duplicate_cells.py`, then `r5/make_tables.py` | `P/source/cifar10c/`, `P/source/imagenetc/`, `P/canonical_panel_results.json` | UNCOMMITTED / PUBLIC | Yes. The stored regrets are reproduced exactly only with the pinned versions |
| S57 | new (`tab_n9.tex`) | `r3/t3_frontier_imagenetc.py`, then `r5/make_tables.py` | `P/source/imagenetc/`, `P/source/cifar10c/` (check run) | UNCOMMITTED / PUBLIC | Yes |
| S58, S59 | new (`tab_n11.tex`, `tab_n12.tex`) | `r4/rule_comparison.py`, then `r5/make_tables.py` | `P/canonical_panel_results.json`, `P/source/cifar10c/`, `P/source/imagenetc/`, `X/task3_decision_rules_v1/task3_part_a_decision_rules.json` | UNCOMMITTED / PUBLIC | Yes from the saved `rule_comparison.json` (UNCOMMITTED) |
| S60 | new (`tab_n13.tex`) | `r5/s6_officehome_rules.py` (imports `r1/e10_natural_heldout.py`), then `r5/make_tables.py` | `P/source/officehome/` | UNCOMMITTED, BRANCH (r1) / PUBLIC | Yes. Seed 0 with scikit-learn 1.9.0; the tabulated run of S44 and S45 differs by a few decisions |
| S61, S62 | new (`tab_n14.tex`, `tab_n15.tex`) | `r5/s7_unseen_type_designs.py` (imports `r1/e1_coverage_factorial.py`, `r4/rule_comparison.py`), then `r5/make_tables.py` | S61: `P/source/cifar10c/`, `P/canonical_panel_results.json`; S62: `X/win_hunt_v5/cifar10c_aggr/` | UNCOMMITTED, BRANCH (r1) / PUBLIC | Yes |
| S63 | new (`tab_n16.tex`) | `r5/s8_other_panels_and_corrections.py`, then `r5/make_tables.py` | `P/source/rxrx1/`, `X/cifar101_multiseed_v1/` | UNCOMMITTED / PUBLIC | Yes. Printed from the refit with scikit-learn 1.8.0 that is saved in the same JSON |
| S64 | new (`tab_n17.tex`) | as S63 | `P/source/cifar10c/`, `P/source/imagenetc/`, `N/table_sources/calibration_value_summary.json`; break-even weights of S42: `r1/results/e9_matched_exposure_cost.json` | UNCOMMITTED / PUBLIC, BRANCH (r1) | As S63. The refit equals the summary behind Table 11 exactly |
| S65 | new (`tab_n18.tex`) | `r5/s10_few_cluster_intervals.py` (imports `r5/s6`, `r5/s8`), then `r5/make_tables.py` | `r4/rule_comparison.json`, `P/current_policy_cluster_inference.json`, saved results of `r5/s5` to `r5/s9`, and the inputs of S60, S63 and S64 | UNCOMMITTED, BRANCH (r1) / PUBLIC, UNCOMMITTED (r4 and r5 results) | Yes. The harm-weight rows are from the refit with scikit-learn 1.8.0 saved in the same JSON |
| S66 | new (`tab_n19.tex`) | `r5/s12_interval_value_by_type.py` (imports `r5/s7`, `r5/s10`), then `r5/make_tables.py` | The inputs of S61 and S62, and the saved results of `r5/s7` and `r5/s10` | UNCOMMITTED, BRANCH (r1) / PUBLIC, UNCOMMITTED (r5 results) | Yes. scikit-learn 1.9.0, as S61 and S62; the 1.8.0 result is in the same JSON |
| S67 | new (`tab_n20.tex`) | `r5/s13_severity_cover_test.py` (imports `r2/c3_heldout_severity.py`, `r1/e1_coverage_factorial.py`), then `r5/make_tables.py` | `P/source/cifar10c/`, `r2/results/c3_heldout_severity.json` | UNCOMMITTED, BRANCH (r1, r2) / PUBLIC, BRANCH (r2 result) | Yes. scikit-learn 1.9.0, the version of the stored result behind S52; the 1.8.0 result is in the same JSON |
| S68 | new (`tab_n21.tex`) | `r5/s11_cost_weighted_rule.py` (imports `r5/s8`, `r5/s10`), then `r5/make_tables.py` | `P/source/cifar10c/`, `P/source/imagenetc/`, `N/calibration_value_protocol.json`, and the saved results of `r5/s8` | UNCOMMITTED, BRANCH (r1, imported by `r5/s6` and `r5/s8`) / PUBLIC, UNCOMMITTED (r5 results) | Yes. scikit-learn 1.8.0, the version printed in S64; the rules shared with S64 have the same losses. ImageNet-C intervals resample nine blocks, those of S64 three noise types |

`r1/make_tables.py` writes the tables S34-S42 and S44-S47 from the saved result files. Its 13 output files were
byte-identical to the supplement source on an export of the branch. "Yes" for these tables means exactly that; the
analyses `e1` to `e12` were not all rerun for this map.

## Summary for the Data Availability Statement

Counts of the 80 tables (12 main, 68 supplement):

- Descriptive, no data (11): 1-5, S18, S22, S25-S28.
- Script and direct inputs public today, numbers regenerate (16): 6, 7, 8, 9, 11, S2, S5, S6, S9, S11, S12, S16 (part of
  its columns), S21, S23, S24, S30. S48 is a seventeenth, from a synthetic summary.
- Public script and input that disagree with the submitted table until it is updated (1): S10.
- Regenerate once the branch is pushed (14): S20, S34-S42, S44-S47. S36, S38 and S39 also need the CCT-20 release archive
  for a rerun from the records.
- Regenerate only if r3, r4 and r5 are committed as well (19): S50-S68. S50-S52, S56, S60, S63, S64, S67 and S68 need r5; S53-S55 and S57 need r3 and r5;
  S58, S59, S61, S62, S65 and S66 need r4 and r5. S51, S52, S60-S62 and S64-S68 also need the branch.
- Assembled by hand from files that are public, or on the branch, or uncommitted (6): 12, S14, S15, S19, S43, S49.
- By hand without a computation behind them (2): S1 (closed form), S29 (typed constants).
- Not regenerable from the repository, before or after the push (10): 10, S3, S4, S7, S8, S13, S17, S31, S32, S33. For
  S31-S33 the inputs are in release archives. For 10, S3, S4, S7 and S8 they are on the authors' disk. S13 needs image data
  and a missing file. The records of S17 were not found.

A sentence that claims scripts for **every** table is therefore not true. A sentence that lists S50-S68 or Table 12 as
backed by public files is true only after r3, r4 and r5 are committed and pushed.

## Corrections to the earlier classification

1. S50-S52 were listed as hand-assembled. They now have a generator (r5), but it is not committed.
2. Publishing the branch as it stands does not publish r3, r4 or r5. The earlier text said this for r3 only.
3. Table 7 and S21 regenerate only with the pinned library versions. This was not stated.
4. S1 and S13 were missing from the list of tables without a working generator.
5. S1, first row, is off by one in the last digit (above). S2 is reproduced up to one last digit.
6. The records of S7 are complete on the authors' disk, but in two folders; seeds 2-4 are in the restart folder.

## Open points

- Table 12, caption: the ranges over 100 regressor seeds are 0-12 wrong decisions (Office-Home domain) and 43-56 (Camelyon17), from
  `r5/s4_natural_seed_sweep.py` with scikit-learn 1.9.0. Earlier drafts had 0-15 and 43-58, from an environment that is no longer
  available; do not use those.
- Tables S59 (KGA rows of EATA and SAR), S54 (reference row of EATA and SAR), S56 and the two marked break-even weights of S64 rest on ImageNet-C
  panels with exact duplicate cells. S56 gives the values with copies kept together.
- Table 12 uses the Linux result for SAR with a corruption type held out (50.5%). Table S53 shows the macOS run of the
  same design (49.5%, and 1,485 ADAPT decisions against 1,493). Both captions should name their source.

## Addendum of 28 December 2026: Tables S69 to S84 and the state of the release

Written after the edits of 28 December. Table numbers are those of the supplement built on 28 December (157 pages, Tables S1
to S84). **The rows for S50 to S68 above were written on 27 December; find a table by its label if a number has moved.**

| Table | Label | Table file in the paper sources | Script | Inputs | Regenerates the printed numbers? |
|---|---|---|---|---|---|
| S69 | `tab:inr-gaps` | `tab_r3.tex` | `K/natural_imagenet_r/analyze.py` | `K/natural_imagenet_r/records/` | yes, except the row label (see note 1) |
| S70 | `tab:inr-types` | `tab_r5.tex` | same | same | yes |
| S71 to S74 | `tab:rep-verdicts`, `tab:rep-primary`, `tab:rep-gaps`, `tab:rep-transfer` | `tab_rep1.tex` to `tab_rep4.tex` | `K/replication_cifar10c_sources/analysis/analyze_replication.py` | the Colab result archive of the replication run | yes, except the row label (note 1) |
| S75 | `tab:pubbase-methods` | in `suppP.tex` | BY HAND | none (a description of methods) | not applicable |
| S76 to S79 | `tab:pubbase-regret`, `tab:pubbase-gaps`, `tab:pubbase-other-regret`, `tab:pubbase-other-gaps` | `tab_p1_regret.tex` to `tab_p4_other_gaps.tex` | `K/published_baselines_cifar10c/analysis/analyze_baselines.py` | `K/published_baselines_cifar10c/colab_results/kbound_published_baselines_results.zip` | yes: the four files are byte copies of `results/tables/`, wrapped in `\resizebox` |
| S80 to S83 | `tab:known-new`, `tab:jhawar-wang`, `tab:zheng`, `tab:ariq` | in `suppQ.tex` | BY HAND | reading notes of 28 December | not applicable |
| S84 | `tab:adapters` | in `suppU.tex` | BY HAND | the three papers, the official code pages and our generator | not applicable |

Notes.

1. **The gate once called "ATC-style gate" is called "confidence-map gate" in the paper since 28 December.** `r5/make_tables.py`
   prints the new name (changed on 28 December; the keys in the result files keep the old name). Two scripts are fixed by a
   checksum in a protocol file and were NOT changed: `K/natural_imagenet_r/analyze.py` (`protocol/LOCK_PART2.json`) and
   `K/replication_cifar10c_sources/analysis/analyze_replication.py` (`protocol/FREEZE_COLAB.json`). They still print "ATC-style
   gate". The paper's table files were edited by hand in this one label. No number differs.
2. **Git.** `.gitignore` ignores `experiments/kbound/*` with a list of exceptions. On 28 December the folders
   `natural_imagenet_r`, `replication_cifar10c_sources`, `published_baselines_cifar10c`, `timing_cost_v1`,
   `added_controls_v1`, `rerun_cifar10c_15types` and `cifar100c_second_benchmark` hold no tracked file. **Committing and
   pushing the branch does not publish them.** Each needs an exception in `.gitignore` (code, plans and small result files;
   not the image data and not the large archives) before it can be committed.
3. **Environment.** The versions used are in `K/ENVIRONMENTS.md`; the commands that rebuild the tables from the saved
   records are in `K/REBUILD_TABLES.md`.
