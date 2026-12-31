# Recomputed main CIFAR-10-C panel: checks

Made on 28 December 2026 by `build/make_panel.py` and `build/check_panel.py`; all numbers below are in `panel_check.json` and `panel/gate_fields_check.json`.

## Which records, and which rule was followed

- The panel holds the 6,480 records of the model called "original" (the paper's checkpoint) of the NVIDIA run, all five stream seeds, Tent, EATA and SAR. **The whole saved panel is replaced; no saved cell is in it.**
- Rule: section C1 and the task of this pass ask for this. The documents written before the results do not fix another rule:
  - The replication protocol (section 3.4) keeps this rerun free of saved cells, and section 4.7 says: "This protocol does not decide whether the published panel is replaced; that is left to the authors, and both versions are kept."
  - The notes in `corrected_main_panel/` describe an earlier repair that replaces only stream seed 0 of Tent and EATA by Apple-GPU records of June. They are a build log and contain no rule. The audit report recommended that repair before the complete NVIDIA run existed. It was not used here; it mixes PyTorch versions across seeds and adapters.
- The decision to replace the whole panel was therefore taken after the results of the rerun were known. The protocol asks that a changed sign, a changed resolved/unresolved status or a changed verdict be reported in the main text; the finished analysis lists none (`replication_cifar10c_sources/results/VERDICTS.md`, section 4.7).
- "One platform" means NVIDIA GPUs with PyTorch 2.14.1 (cu130). The cells come from four GPU models: RTX PRO 6000 6,014, L4 457, T4 7, A100 2.

## Agreement with the saved records

| Check | Tent | EATA | SAR |
|---|---|---|---|
| Cells, same conditions and seeds | 2,160 of 2,160 | 2,160 of 2,160 | 2,160 of 2,160 |
| Frozen accuracy exactly equal | 2,160 | 2,160 | 2,160 |
| Largest difference of the three pre-adaptation features | 3.1e-07 | 3.1e-07 | 3.1e-07 |
| Benefit equal (to 1e-7 points) | 1,388 | 1,370 | 2,135 |
| Mean benefit, saved (points) | 11.596 | 12.806 | 14.014 |
| Mean benefit, new (points) | 11.618 | 12.812 | 14.014 |
| Absolute difference in benefit, mean / largest (points) | 0.079 / 2.75 | 0.062 / 2.60 | 0.001 / 1.05 |
| Benefit changes from positive to not positive / the reverse | 3 / 5 | 4 / 7 | 0 / 0 |
| Cells without benefit, saved / new | 721 / 719 | 559 / 556 | 224 / 224 |

- **Draw hashes.** The saved records carry none, so they cannot be compared directly. Each new record's hash equals the hash planned in the run bundle (checked for all 6,480). The equal frozen accuracy in every cell and the features equal to rounding support the same evaluation images.
- The differences sit in stream seed 0 of Tent and EATA (40 and 50 of 432 benefits equal), the cells made with the wrong gradient. In seeds 1 to 4 of these two adapters, 324 to 348 of 432 are equal and the largest difference is 0.85 points. For SAR the largest is 1.05 points (seed 1). Per-seed values are in `panel_check.json`.
- Benefit equals adapted minus frozen accuracy in every record; no feature or accuracy is missing or not finite.

## Agreement with the finished replication analysis

The paper's cross-fit (`kga.crossfit.controlled_grid_crossfit`, scikit-learn 1.9.0) on the files in `tree_new/` gives the counts and the regret of `replication_cifar10c_sources/results/analysis.json`. Regret agrees to 2e-8 points; that analysis rounds accuracies to whole images, the records hold 32-bit values.

| | ADAPT / FREEZE / ABSTAIN | KGA regret (points) |
|---|---|---|
| Tent | 1,093 / 326 / 741 | 0.182 |
| EATA | 1,199 / 107 / 854 | 0.172 |
| SAR | 1,432 / 0 / 728 | 0.164 |

These are scikit-learn 1.9.0 values. Tables 6 and 7 of the paper were printed with 1.8.0, so they must not be set beside the printed values as "old against new"; see `TREES.md`, section 3.

## Three fields that are fitted, not measured

`b_hat`, `eps_conformal` and `kga_decision` are required by the file layout and are not in the NVIDIA records. They are the output of the original run's own gate (leave-one-cell-out regressor with an in-pool quantile), not of KGA as the paper defines it, and no primary result scores them. The budget sweep (`beta_sweep.py`, also `compare_to_sweep.py`), the examples printed by `necessity_nn.py` and the prior-policy record of Supplementary Section S2.9 read them. They were computed for the new records with that gate code, taken unchanged from commit 6a237ed4, under scikit-learn 1.9.0. On the saved records the same code gives the stored fields exactly for Tent, seed 0. For the three other files tested (Tent seed 1; SAR seeds 0 and 3) predictions differ by at most 0.0023 and 0, 3 and 0 decisions differ, presumably because these files were fitted with another library version; the version is not recorded in them.
