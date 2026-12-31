# The two work trees

| Tree | Main panel (6 types) | 15-type grid |
|---|---|---|
| `tree_old/` | saved records | saved records |
| `tree_new/` | NVIDIA records, from `panel/` | NVIDIA records, from `rerun_cifar10c_15types/colab_results/new_panel/` |

Both hold the same scripts, byte-identical to the repository. All other panels (ImageNet-C, Office-Home and so on) are the saved ones in both trees.

## 1. How they were made

    python3.11 build/make_panel.py --workers 3      # panel/ (about 6 minutes)
    bash build/build_trees.sh                       # tree_old/, tree_new/, trees_check.json; calls put_new_panels.py
    python3.11 build/check_panel.py                 # panel_check.json

- `build_trees.sh` copies the folders that the generators need (list of the earlier `corrected_main_panel/build_trees.sh`, with which every generator ran). The copies are APFS clones: independent files that take no space until they change.
- `put_new_panels.py` writes the compact files and `source_manifest.json` with the paper's own importer functions. Applied to the saved raw files, these give the saved compact files byte for byte (15 of 15).
- In `tree_new/` the raw files of the saved main panel were deleted, so that no script can read them by accident. This includes the older SAR files in `stress_grid_multiseed_v1/`, which the paper does not use. `stress_grid_multiseed_v1/seed0/decisive_tta_results.json` holds only the new mixture curves for Figure 5. `LOCKED_ANALYSIS_RESULTS.json` (an old summary) stays, because `make_tables.py` can fall back to it; it still describes old records.
- One input was changed in both trees: `calibration_value_protocol.json` has `source_root` set to "." because the stored value points outside the copy. In `tree_new/` the hashes of its 16 changed inputs were updated. No setting changed.
- `trees_check.json` lists the 53 files that differ between the trees and the 91 files that exist in `tree_old/` only (logs, figures and tables of the saved runs).
- Some copied files are old records that contain absolute paths of the machine on which they were made. The trees are work copies and are not for publication.

## 2. How to use them

Never run anything inside `tree_old/` or `tree_new/`. Make a copy first:

    cp -cR tree_new work/MYNAME_new        # -c: clone; takes about a second

or let the runner do it, for each group and each tree:

    KB_PY180=PATH bash build/run_group.sh GROUP new
    KB_PY180=PATH bash build/run_group.sh GROUP old

GROUP is `core`, `r1_tables`, `rules`, `transfer`, `controls` or `unseen_types`. A group reads no result of another group; it runs the upstream steps that it needs in its own copy (`work/GROUP_TREE/`). Logs are in `logs/`, side files in `side/`.

**Danger of stale results.** A fresh copy of `tree_new/` still holds the SAVED outputs of every generator, computed from the old records. Only the files listed in `logs/GROUP_TREE_outputs.txt` after a finished run are new. A step that fails stops the group.

## 3. Interpreter: a decision is needed before the groups run

- `scripts/reconcile_result_panels.py` stops unless numpy is 2.4.4 and scikit-learn is 1.8.0. The primary results and Tables 6 to 8, 11, S11, S12, S20, S21, S30 to S35, S41, S42, S46, S64 and S68 were printed with these versions, and `revision_r5_paper_support/make_tables.py` asserts them for some tables. The other tables were printed with python3.11 (numpy 2.3.5, scikit-learn 1.9.0).
- The rules of this step name python3.11 only. Therefore `run_group.sh` does not choose the second interpreter by itself: it stops unless `KB_PY180` names one with the required versions. This machine has one: the pyenv version 3.12.7 (versions were read, nothing else was run with it). The earlier work in `corrected_main_panel/` used it.
- With python3.11 alone, the canonical chain cannot run unchanged, and Tables 6 and 7 would mix the effect of the new records with that of the library. `run_group.sh ... old` measures the second effect: where it does not reproduce a printed value, the difference is not due to the records. The saved results of `revision_r1` were made on Linux and are not reproduced exactly on this machine by either version (note 1 of `corrected_main_panel/DEPENDENCIES.md`).

## 4. Known stumbling blocks

- `e2_fixed_margin.py` asserts the published Tent counts; the runner calls it with `-O`, which skips assertions. `t2_seed_sensitivity.py` and `make_next_phase_tables.py` hold published counts and hashes; `build/run_t2.py` and `build/render_next_phase_tables.py` replace them in memory. No script file is edited.
- Assertions in `s10` and `make_tables.py` that compare two results of the same run can fail for a real reason. Report it; do not switch it off.
- `make_tables.py` prints fixed captions and typed comparison values ("DIFFERS"); its function `table12()` needs the results of all groups and is not part of any group. The rows of Table 12 are owned by the group of their source table.
- `fig_coordinates.py` prints both figures. In group `core` only Figure 5 is new, in group `r1_tables` only Figure S2.
- No script makes some hand-computed values: 507 of 730 cells and 89.6% in Section 8.1 (`sec8_results.tex:24`), Table S19, Table S29 and the layout of Table S49. They follow from the canonical file, the inference file and `necessity_nn_results.json`.

## 5. What was tested

`e11_frontier_real_grid.py` ran in a scratch copy of `tree_new/` with python3.11 (10 s) and gave 483 / 539 / 475 ADAPT decisions, none wrong. `run_mixed_headtohead.py` started and finished in the same copy. `run_group.sh` was checked for syntax and for its refusal without `KB_PY180`; its groups were not run. The order of its steps is that of the earlier run scripts, which finished in the earlier trees for all steps except `s3`, `s5`, `s7`, `s9`, `s12` and `episode_beta.py`.

## 6. Hashes of helper files copied from `corrected_main_panel/`

- `build/calibration_inputs.py`, unchanged copy: `5e65078d2784298aeeddc57014aad6eb062a1fa0fadc878e401e6a6392f2abc4`
- `build/render_next_phase_tables.py`, unchanged copy: `f36e1b787e1dd0ea12cc255e14994ddbdd7679b4cd76ba00da91b3cfc3b63319`
- `build/run_t2.py`, unchanged copy: `a0e5eab2493c57b12b3139ab2c7a32d13889b717259db4f014faac257025e1e1`
- `build/make_replay_audit.py`, unchanged copy: `7635796600484e7763b57ea2019c8d0d56d2c88eb960572ada93941014edb469`
- `build/fig_coordinates.py`, unchanged copy: `7e64fdedff19d0e300930e5c0e03ee86bfbf5d7203bf44d82afe49c15412b3b3`
- `build/cap3/sitecustomize.py`: `cap2/sitecustomize.py` (`2bd248179ad2dd8f57ef3fa8794ce7a1ab96fd1aa77543f9ef4bd3a7bc93b507`) with the limit of worker processes changed from 2 to 3
