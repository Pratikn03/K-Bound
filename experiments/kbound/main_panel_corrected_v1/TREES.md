# How the analyses were repeated on the recomputed panels

Working record of the revision, shortened. Table numbers in this file are those of an earlier version of the paper.

## Two copies of the repository

Every analysis was run in two copies of the needed part of the repository with byte-identical scripts.

| Copy | Main panel (6 types) | 15-type grid |
|---|---|---|
| `tree_old/` | saved records | saved records |
| `tree_new/` | recomputed records, from `panel/` | recomputed records, from `rerun_cifar10c_15types/colab_results/new_panel/` |

The other panels are the saved ones in both copies. The copies are several gigabytes large and are not published.
Comparing the two separates the effect of the new records from the effect of library versions.

## Order of the steps

    python3.11 build/make_panel.py --workers 3      # panel/ (about 6 minutes)
    bash build/build_trees.sh                       # tree_old/, tree_new/, trees_check.json
    python3.11 build/check_panel.py                 # panel_check.json
    KB_PY180=PATH bash build/run_group.sh GROUP new
    KB_PY180=PATH bash build/run_group.sh GROUP old
    python3.11 build/collect_outputs.py             # results_new/

`GROUP` is `core`, `r1_tables`, `rules`, `transfer`, `controls` or `unseen_types`. No group reads a result of another
group. `KB_PY180` names a Python 3.12 interpreter with scikit-learn 1.8.0 and NumPy 2.4.4. `build_trees.sh` needs
archives of the earlier release, so the steps after `make_panel.py` cannot be run from a clone alone.

- `put_new_panels.py` writes the compact panel files with the importer functions of the paper. Applied to the saved raw
  files, these functions give the saved compact files byte for byte (15 of 15).
- In both copies one input was changed: `source_root` in `calibration_value_protocol.json` is ".". In `tree_new/` the
  hashes of its 16 changed inputs were updated. No setting changed.
- `e2_fixed_margin.py` asserts the published counts of the earlier panel; the runner calls it with `-O`, which skips
  assertions. `build/run_t2.py` and `build/render_next_phase_tables.py` replace published counts and hashes in memory.
  No script was edited.
- Some values are assembled by hand from the result files: the shares in Section 8.1, two summary tables and the layout
  of the necessity table.

## Software versions

`scripts/reconcile_result_panels.py` stops unless NumPy is 2.4.4 and scikit-learn is 1.8.0. The primary results and the
tables listed in `README.md` were made with Python 3.12.7 and these versions; the other tables with Python 3.11.14,
NumPy 2.3.5 and scikit-learn 1.9.0. The saved results of `revision_r1` were made on Linux; neither version reproduces
them exactly on macOS/arm64.

## Hashes of helper files

- `build/calibration_inputs.py`: `5e65078d2784298aeeddc57014aad6eb062a1fa0fadc878e401e6a6392f2abc4`
- `build/render_next_phase_tables.py`: `f36e1b787e1dd0ea12cc255e14994ddbdd7679b4cd76ba00da91b3cfc3b63319`
- `build/run_t2.py`: `a0e5eab2493c57b12b3139ab2c7a32d13889b717259db4f014faac257025e1e1`
- `build/make_replay_audit.py`: `7635796600484e7763b57ea2019c8d0d56d2c88eb960572ada93941014edb469`
- `build/fig_coordinates.py`: `7e64fdedff19d0e300930e5c0e03ee86bfbf5d7203bf44d82afe49c15412b3b3`
