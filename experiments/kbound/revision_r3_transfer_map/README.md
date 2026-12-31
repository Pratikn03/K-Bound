# R3: transfer map, seed sensitivity, ImageNet-C frontier

Re-analyses of saved records; nothing is retrained and nothing outside this folder is written.
Results, reproduction checks and deviations are in `FINDINGS.md`; designs are in the script docstrings.

| Script | Question | Result file |
|---|---|---|
| `t1_transfer_map.py` | Does calibration transfer when one level of each grid factor is held out? | `t1_transfer_map.json` |
| `t1_check_tiebreak.py` | Post hoc diagnostic of two SAR levels that differ from the stored e8 result | `t1_check_tiebreak.json` |
| `t2_seed_sensitivity.py` | Does the primary result depend on the regressor seed or the fold split? | `t2_seed_sensitivity.json` |
| `t3_frontier_imagenetc.py` | What does the population frontier rule do on ImageNet-C? | `t3_frontier_imagenetc.json` |

`r3_common.py` imports loaders and the model from `revision_r1` and `revision_r2_controls`.
Do not import `revision_r1/e11_frontier_real_grid.py`: it runs on import and overwrites its result file.
Run from the repository root with `python3.11` (numpy, scipy, scikit-learn); commands are in `FINDINGS.md`.
