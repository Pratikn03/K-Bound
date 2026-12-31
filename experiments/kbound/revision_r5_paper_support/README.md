# R5: support for numbers quoted in the revised paper

> Table numbers on this page (S50 to S68, main Table 12) are those of an earlier version of the supplement.
> [`paper/TABLE_MAP.md`](../../../paper/TABLE_MAP.md) gives the present numbers and says which tables use the results
> recomputed on the corrected main panel.

Scripts and saved results behind numbers that the revised manuscript quotes for the first time, and the generators of
supplement Tables S50 to S68.

**All analyses here are retrospective and descriptive. They were added in revision, after the primary results were known.**
They reuse saved per-cell records; nothing is retrained and no adaptation is rerun. Ranges over seeds or splits are
sensitivity ranges on the same cells, not confidence intervals.

| Script | What it does | Output | Run time |
|---|---|---|---|
| `s1_frontier_commit_audit.py` | Which cells the accuracy-scale rule commits on (CIFAR-10-C), and results by severity | `results/s1_frontier_commit_audit.json` | 20 s |
| `s2_episode_budget_ranges.py` | Ranges for the coverage of a budget estimated from past labeled deployments | `results/s2_episode_budget_ranges.json` | 1 s |
| `s3_split_sensitivity.py` | Held-out factors over 30 development splits | `results/s3_split_sensitivity.json` | about 15 min |
| `s4_natural_seed_sweep.py` | Office-Home and Camelyon17 over 100 regressor seeds | `results/s4_natural_seed_sweep.json` | 2 to 9 min |
| `s5_fold_assignment_sensitivity.py` | Six controlled-grid panels under other assignments of cells to cross-fitting folds | `results/s5_fold_assignment_sensitivity.json` | 472 s (273 s on a less busy machine) |
| `s6_officehome_rules.py` | Office-Home: KGA, the point rule, fixed policies and one-feature rules | `results/s6_officehome_rules.json` | 428 s and 473 s |
| `s7_unseen_type_designs.py` | Unseen corruption types: three ways of taking the radius, on a six-type and a 15-type grid | `results/s7_unseen_type_designs.json` | 205 s |
| `s8_other_panels_and_corrections.py` | RxRx1, CIFAR-10.1, harm weights, PACS, the scalar rules of S2.9, ImageNet-C in Table S29 | `results/s8_other_panels_and_corrections.json` | 16 s (28 s on the first run) |
| `s9_duplicate_cells.py` | Exact duplicate cells, and `s5` with copies kept in one fold and one role; duplicate counts for three further ImageNet-C record sets (option `--census-other-only` updates only these) | `results/s9_duplicate_cells.json` | 276 s |
| `s10_few_cluster_intervals.py` | Percentile-bootstrap and Student t intervals side by side for every paired contrast over few clusters; limits for zero counts | `results/s10_few_cluster_intervals.json` | 17 s |
| `s11_cost_weighted_rule.py` | A cost-weighted gate (ADAPT iff prediction > radius * (w - 1)/(w + 1)) on the records of the harm-weight study; needs scikit-learn 1.8.0 | `results/s11_cost_weighted_rule.json` | 4 s |
| `s12_interval_value_by_type.py` | False adaptations, regret and wrong signs by corruption type, with and without the interval, on the six-type and the 15-type grid | `results/s12_interval_value_by_type.json` | about 60 s |
| `s13_severity_cover_test.py` | A severity that calibration covers only through other corruption types (20 splits of the six types) | `results/s13_severity_cover_test.json` | 11 s |
| `make_tables.py` | LaTeX tables S50 to S68, the cells of main Table 12, the points of main Figure 3 | `tables/` | under 1 s |

Commands, from the repository root:

    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
    python3.11 experiments/kbound/revision_r5_paper_support/s1_frontier_commit_audit.py
    python3.11 experiments/kbound/revision_r5_paper_support/s2_episode_budget_ranges.py
    python3.11 experiments/kbound/revision_r5_paper_support/s3_split_sensitivity.py
    python3.11 experiments/kbound/revision_r5_paper_support/s4_natural_seed_sweep.py
    python3.11 experiments/kbound/revision_r5_paper_support/s5_fold_assignment_sensitivity.py
    python3.11 experiments/kbound/revision_r5_paper_support/s6_officehome_rules.py
    python3.11 experiments/kbound/revision_r5_paper_support/s7_unseen_type_designs.py
    python3.11 experiments/kbound/revision_r5_paper_support/s8_other_panels_and_corrections.py
    python3.11 experiments/kbound/revision_r5_paper_support/s9_duplicate_cells.py
    python3.11 experiments/kbound/revision_r5_paper_support/s10_few_cluster_intervals.py
    python experiments/kbound/revision_r5_paper_support/s11_cost_weighted_rule.py    # an interpreter with scikit-learn 1.8.0, numpy 2.4.4
    python3.11 experiments/kbound/revision_r5_paper_support/s12_interval_value_by_type.py
    python3.11 experiments/kbound/revision_r5_paper_support/s13_severity_cover_test.py
    python3.11 experiments/kbound/revision_r5_paper_support/make_tables.py

`make_tables.py` reads only saved JSON files and needs no numerical library. An optional argument sets another output folder.
Its docstring lists what each caption must say about the brackets and ranges.

Run times of `s5` to `s13` are with 6 worker processes. The saved JSON files of `s5`, `s8`, `s9` and `s10` each hold one extra field with results
from an environment with scikit-learn 1.8.0 and numpy 2.4.4; the plain commands above leave that field null (see the findings files for the
option that fills it). `make_tables.py` needs that field of `s8` for Tables S63 and S64, and that of `s10` for Table S65.
`s11` is the other way round: its main block, printed in Table S68, is from scikit-learn 1.8.0, the version of the harm-weight study in Table S64, and its extra field holds the 1.9.0 result.
`s12` and `s13` have their main block from scikit-learn 1.9.0, the version of the stored results they extend (`s7`, and the held-out-severity result of `revision_r2_controls`), and
the 1.8.0 result in the extra field. All three refuse to write the results file under another version (`--out FILE` writes elsewhere, `--attach-other FILE` fills the extra field).

| Supplement table | File in `tables/` | From |
|---|---|---|
| S50, S51, S52 | `tab_n3.tex`, `tab_n4.tex`, `tab_n5.tex` | `s2` and the episode study; `revision_r2_controls` |
| S53, S54 | `tab_n6.tex`, `tab_n7.tex` | `revision_r3_transfer_map`, `s3` |
| S55 | `tab_n8.tex` | `revision_r3_transfer_map` |
| S56 | `tab_n10.tex` | `s5`, `s9` |
| S57 | `tab_n9.tex` | `revision_r3_transfer_map` |
| S58, S59 | `tab_n11.tex`, `tab_n12.tex` | `revision_r4_rule_comparison` |
| S60 | `tab_n13.tex` | `s6` |
| S61, S62 | `tab_n14.tex`, `tab_n15.tex` | `s7` |
| S63, S64 | `tab_n16.tex`, `tab_n17.tex` | `s8` |
| S65 | `tab_n18.tex` | `s10` |
| S66 | `tab_n19.tex` | `s12` |
| S67 | `tab_n20.tex` | `s13` |
| S68 | `tab_n21.tex` | `s11` |

`tab_n10`, `tab_n16`, `tab_n17`, `tab_n19` and `tab_n21` hold several tabulars stacked in one box, so one `\resizebox` around the `\input` is enough.

**Environment.** macOS/arm64, Python 3.11.14, numpy 2.3.5, scipy 1.17.1, scikit-learn 1.9.0. These are not the versions
pinned for the primary results (numpy 2.4.4, scikit-learn 1.8.0). Tree fits differ slightly between platforms and versions, so
some counts differ by a few cells from the published ones; the findings files list each case. Run times are from one laptop
under varying load.

**Needs.** `revision_r1`, `revision_r2_controls`, `revision_r3_transfer_map`, `revision_r4_rule_comparison`, `frontier_sweep_v1/rerun_current_panels`,
`results/reconciled_panels_v1`, `results/imagenetc_noise_sarfix` and the two `results/imagenetc_sar_bncorrected_v2*` folders (`s9`, census only; the latter two are local), `results/win_hunt_v5` (`s7`), `results/cifar101_multiseed_v1`, `results/mixed_headtohead_v1` and `poem_aetta` (`s8`, and `s10`, which calls the functions of `s6` and `s8` and reads the results of `s5` to `s9`; `s11` calls functions of `s8` and `s10` and needs the inputs of part C of `s8`; `s12` calls functions of `s7` and `s10` and reads their results; `s13` calls functions of `revision_r2_controls/c3_heldout_severity.py` and reads its result),
and the `kga` package. `make_tables.py` also reads two files under `docs/research/kbound`.

**Other files.** `FINDINGS_part1.md` (s1, s2), `FINDINGS_part2.md` (s3, s4) and `FINDINGS_s5.md` to `FINDINGS_s13.md` give designs, results and differences from
stored values. [`paper/TABLE_MAP.md`](../../../paper/TABLE_MAP.md) lists the script and the result files of every table of the paper.
