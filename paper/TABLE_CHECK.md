# Check of the paper's table files against the generated tables

Written by `paper/check_tables.py`. A table counts as reproduced when every number of its body
occurs in one generated table of this repository.

- Table files of the paper: 82
- Every number found in one generated table: 67
- Not reproduced by a generated table file: 15. These tables were typed from result
  files, or their layout was changed by hand; `paper/TABLE_MAP.md` names the result file for each.

| Paper table file | Numbers | Found | Best generated table |
|---|---|---|---|
| `c100/tab_aline_iid_m1.tex` | 51 | 51 | `experiments/kbound/cifar100c_second_benchmark/results_reading_1/full/tables/tab_aline_iid_m1.tex` |
| `c100/tab_aline_iid_m2.tex` | 51 | 51 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_aline_iid_m2.tex` |
| `c100/tab_choice_m1.tex` | 108 | 108 | `experiments/kbound/cifar100c_second_benchmark/results_reading_1/full/tables/tab_choice_m1.tex` |
| `c100/tab_choice_m2.tex` | 108 | 108 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_choice_m2.tex` |
| `c100/tab_clean_m1.tex` | 30 | 30 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_clean_m1.tex` |
| `c100/tab_clean_m2.tex` | 30 | 30 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_clean_m2.tex` |
| `c100/tab_cost_c100.tex` | 108 | 108 | `experiments/kbound/cifar100c_second_benchmark/extra_after_plan/out/tab_cost_c100.tex` |
| `c100/tab_cost_outcome_c100.tex` | 158 | 158 | `experiments/kbound/cifar100c_second_benchmark/extra_after_plan/out/tab_cost_outcome_c100.tex` |
| `c100/tab_counts.tex` | 100 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `c100/tab_designs_m1.tex` | 245 | 245 | `experiments/kbound/cifar100c_second_benchmark/results_reading_1/full/tables/tab_designs_m1.tex` |
| `c100/tab_designs_m2.tex` | 245 | 245 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_designs_m2.tex` |
| `c100/tab_gate_m1.tex` | 90 | 90 | `experiments/kbound/cifar100c_second_benchmark/results_reading_1/full/tables/tab_gate_m1.tex` |
| `c100/tab_gate_m2.tex` | 90 | 90 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_gate_m2.tex` |
| `c100/tab_long_aline_m1.tex` | 352 | 352 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_long_aline_m1.tex` |
| `c100/tab_long_batch4_m1.tex` | 173 | 173 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_long_batch4_m1.tex` |
| `c100/tab_long_m1.tex` | 173 | 173 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_long_m1.tex` |
| `c100/tab_long_morpheus_m1.tex` | 140 | 140 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_long_morpheus_m1.tex` |
| `c100/tab_long_rates_other_m1.tex` | 542 | 542 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_long_rates_other_m1.tex` |
| `c100/tab_long_rates_poem_m1.tex` | 362 | 362 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_long_rates_poem_m1.tex` |
| `c100/tab_poem_grid_m1.tex` | 175 | 175 | `experiments/kbound/cifar100c_second_benchmark/results_reading_1/full/tables/tab_poem_grid_m1.tex` |
| `c100/tab_poem_grid_m2.tex` | 175 | 175 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_poem_grid_m2.tex` |
| `c100/tab_poem_replay_m1.tex` | 42 | 42 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_poem_replay_m1.tex` |
| `c100/tab_published_represented_m1.tex` | 1452 | 1452 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_published_represented_m1.tex` |
| `c100/tab_published_represented_m2.tex` | 1452 | 1452 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_published_represented_m2.tex` |
| `c100/tab_published_unseen_m1.tex` | 1695 | 1695 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_published_unseen_m1.tex` |
| `c100/tab_published_unseen_m2.tex` | 1695 | 1695 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_published_unseen_m2.tex` |
| `c100/tab_separate_images_c100.tex` | 216 | 216 | `experiments/kbound/cifar100c_second_benchmark/extra_after_plan/out/tab_separate_images_c100.tex` |
| `c100/tab_short.tex` | 148 | 148 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_short.tex` |
| `c100/tab_simpler_D1_m1.tex` | 378 | 378 | `experiments/kbound/cifar100c_second_benchmark/results_reading_1/full/tables/tab_simpler_D1_m1.tex` |
| `c100/tab_simpler_D1_m2.tex` | 378 | 378 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_simpler_D1_m2.tex` |
| `c100/tab_simpler_D3_m1.tex` | 324 | 324 | `experiments/kbound/cifar100c_second_benchmark/results_reading_1/full/tables/tab_simpler_D3_m1.tex` |
| `c100/tab_simpler_D3_m2.tex` | 324 | 324 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_simpler_D3_m2.tex` |
| `c100/tab_transfer.tex` | 162 | 162 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_transfer.tex` |
| `c100/tab_verdicts.tex` | 69 | 69 | `experiments/kbound/cifar100c_second_benchmark/results_reading_2/tables/tab_verdicts.tex` |
| `tab_cost.tex` | 74 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_e1.tex` | 132 | 132 | `experiments/kbound/main_panel_corrected_v1/results_new/r1_tables/experiments/kbound/revision_r1/results/tab_e1.tex` |
| `tab_e10a.tex` | 196 | 196 | `experiments/kbound/officehome_recomputed_v1/analysis/tables/new/tab_e10a.tex` |
| `tab_e10b.tex` | 14 | 14 | `experiments/kbound/officehome_recomputed_v1/analysis/tables/new/tab_e10b_officehome_only.tex` |
| `tab_e11.tex` | 156 | 156 | `experiments/kbound/main_panel_corrected_v1/results_new/r1_tables/experiments/kbound/revision_r1/results/tab_e11.tex` |
| `tab_e12.tex` | 63 | 63 | `experiments/kbound/main_panel_corrected_v1/results_new/r1_tables/experiments/kbound/revision_r1/results/tab_e12.tex` |
| `tab_e2.tex` | 46 | 46 | `experiments/kbound/main_panel_corrected_v1/results_new/r1_tables/experiments/kbound/revision_r1/results/tab_e2.tex` |
| `tab_e3.tex` | 31 | 31 | `experiments/kbound/main_panel_corrected_v1/results_new/r1_tables/experiments/kbound/revision_r1/results/tab_e3.tex` |
| `tab_e4.tex` | 70 | 70 | `experiments/kbound/main_panel_corrected_v1/results_new/r1_tables/experiments/kbound/revision_r1/results/tab_e4.tex` |
| `tab_e5.tex` | 54 | 54 | `experiments/kbound/main_panel_corrected_v1/results_new/r1_tables/experiments/kbound/revision_r1/results/tab_e5.tex` |
| `tab_e6.tex` | 67 | 67 | `experiments/kbound/main_panel_corrected_v1/results_new/r1_tables/experiments/kbound/revision_r1/results/tab_e6.tex` |
| `tab_e7.tex` | 42 | 42 | `experiments/kbound/main_panel_corrected_v1/results_new/r1_tables/experiments/kbound/revision_r1/results/tab_e7.tex` |
| `tab_e8.tex` | 163 | 163 | `experiments/kbound/main_panel_corrected_v1/results_new/r1_tables/experiments/kbound/revision_r1/results/tab_e8.tex` |
| `tab_e9.tex` | 89 | 89 | `experiments/kbound/main_panel_corrected_v1/results_new/r1_tables/experiments/kbound/revision_r1/results/tab_e9.tex` |
| `tab_end_to_end.tex` | 70 | 70 | `experiments/kbound/timing_cost_v2/results/tab_end_to_end.tex` |
| `tab_n10.tex` | 114 | 114 | `experiments/kbound/main_panel_corrected_v1/results_new/unseen_types/experiments/kbound/revision_r5_paper_support/tables/tab_n10.tex` |
| `tab_n11.tex` | 289 | 289 | `experiments/kbound/main_panel_corrected_v1/results_new/rules/experiments/kbound/revision_r5_paper_support/tables/tab_n11.tex` |
| `tab_n13.tex` | 110 | 110 | `experiments/kbound/officehome_recomputed_v1/analysis/superseded_all_sk19/packet/tab_n13.tex` |
| `tab_n14.tex` | 407 | 407 | `experiments/kbound/main_panel_corrected_v1/results_new/unseen_types/experiments/kbound/revision_r5_paper_support/tables/tab_n14.tex` |
| `tab_n15.tex` | 407 | 407 | `experiments/kbound/main_panel_corrected_v1/results_new/unseen_types/experiments/kbound/revision_r5_paper_support/tables/tab_n15.tex` |
| `tab_n16.tex` | 105 | 105 | `experiments/kbound/revision_r5_paper_support/tables/tab_n16.tex` |
| `tab_n17.tex` | 138 | 134 | `experiments/kbound/main_panel_corrected_v1/results_new/rules/experiments/kbound/revision_r5_paper_support/tables/tab_n17.tex` |
| `tab_n18.tex` | 279 | 279 | `experiments/kbound/main_panel_corrected_v1/results_new/unseen_types/experiments/kbound/revision_r5_paper_support/tables/tab_n18.tex` |
| `tab_n19.tex` | 131 | 131 | `experiments/kbound/main_panel_corrected_v1/results_new/unseen_types/experiments/kbound/revision_r5_paper_support/tables/tab_n19.tex` |
| `tab_n20.tex` | 296 | 296 | `experiments/kbound/main_panel_corrected_v1/results_new/transfer/experiments/kbound/revision_r5_paper_support/tables/tab_n20.tex` |
| `tab_n21.tex` | 164 | 164 | `experiments/kbound/main_panel_corrected_v1/results_new/rules/experiments/kbound/revision_r5_paper_support/tables/tab_n21.tex` |
| `tab_n3.tex` | 80 | 80 | `experiments/kbound/main_panel_corrected_v1/results_new/controls/experiments/kbound/revision_r5_paper_support/tables/tab_n3.tex` |
| `tab_n4.tex` | 100 | 100 | `experiments/kbound/main_panel_corrected_v1/results_new/controls/experiments/kbound/revision_r5_paper_support/tables/tab_n4.tex` |
| `tab_n5.tex` | 97 | 97 | `experiments/kbound/main_panel_corrected_v1/results_new/transfer/experiments/kbound/revision_r5_paper_support/tables/tab_n5.tex` |
| `tab_n6.tex` | 177 | 177 | `experiments/kbound/main_panel_corrected_v1/results_new/transfer/experiments/kbound/revision_r5_paper_support/tables/tab_n6.tex` |
| `tab_n8.tex` | 92 | 41 | `experiments/kbound/revision_r5_paper_support/tables/tab_n8.tex` |
| `tab_p1_regret.tex` | 226 | 226 | `experiments/kbound/published_baselines_cifar10c/results/tables/tab_primary_regret.tex` |
| `tab_p2_gaps.tex` | 217 | 217 | `experiments/kbound/published_baselines_cifar10c/results/tables/tab_primary_gaps.tex` |
| `tab_p3_other_regret.tex` | 225 | 225 | `experiments/kbound/published_baselines_cifar10c/results/tables/tab_other_forms_regret.tex` |
| `tab_p4_other_gaps.tex` | 216 | 216 | `experiments/kbound/published_baselines_cifar10c/results/tables/tab_other_forms_gaps.tex` |
| `tab_r1.tex` | 65 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_r2.tex` | 210 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_r3.tex` | 491 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_r4.tex` | 30 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_r5.tex` | 469 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_r6.tex` | 36 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_r7.tex` | 475 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_random_gate.tex` | 187 | 187 | `experiments/kbound/added_controls_v1/tables/tab_random_gate.tex` |
| `tab_rep1.tex` | 47 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_rep2.tex` | 145 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_rep3.tex` | 144 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_rep4.tex` | 147 | 0 | no generated table file; see `paper/TABLE_MAP.md` |
| `tab_tolerance.tex` | 381 | 381 | `experiments/kbound/added_controls_v1/tables/tab_tolerance.tex` |
