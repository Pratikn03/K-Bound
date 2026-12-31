# Plan: the 15-type CIFAR-10-C grid, computed again on a sound platform

Fixed on 27 December 2026, before any cell was computed on Google Colab. Changes after that are dated and added at the end.

## 1. Why

The saved records of this grid were made on an Apple GPU with PyTorch 2.5.1, which returns a wrong gradient for the first normalization
layer. In an audit, 18 SAR cells, 4 Tent cells and 4 EATA cells were computed again with correct gradients. The mean SAR benefit was +14.6 points
instead of -15.9; Tent and EATA moved by at most 1.4 points. **So the direction of the SAR change is already known. This is a repair, not a blind test.**
While the bundle was tested on a CPU, six more full-size cells were computed and seen (stream seed 0, `gaussian_noise`, severity 1, iid stream, both repeats, three adapters).
The SAR benefit was +6.1 and +5.4 points instead of -28.0 and -25.9. These cells are computed again on Colab like all others.

## 2. What is run

All 4,050 cells: 15 types x severities 1, 3, 5 x three kinds of stream (iid, imbalanced, single class) x 2 repeats = 270 conditions, for five stream
seeds (0 to 4) and three adapters (Tent, EATA, SAR). The original command, identical in the five manifests except for the seed S:

    cifar_tent_mps_v2.py --benchmarks cifar10c --data-root experiments/kbound/cifar --methods tent eata sar --device mps --seed S
        --batch-regimes small --aggressiveness aggressive --adapt-lr 0.004 --out-results experiments/kbound/results/win_hunt_v5/cifar10c_aggr/seedS

That means: batches of 16 images, 4 batches in a stream, 50 passes over the stream, learning rate 0.004 for all three adapters (it replaces the 0.0025 of the
grid), SAR with the same learning rate and all normalization layers, 2,000 balanced evaluation images, evaluation in chunks of 512.

- Generator: `docs/research/kbound/scripts/cifar_tent_mps_v2.py`, not edited, SHA-256 `485b73fe1e79836c24c2a30f6cd6336e846037afa265f8657c0f92ecd0f72a2b`.
- Checkpoint: `experiments/kbound/cifar/resnet18_cifar.pt`, SHA-256 `43333456a795bbe679966c14812f9964d8b3bf060d30ca2b3d5051cb8c9d7491`.
- The commit named in the manifests does not contain the option `--adapt-lr`: the original run used a version that was not yet committed. The first committed version
  with the option (`4bd5c197`, six days later) has the same functions for streams, adapters, evaluation and features as today's file. The only edits are the
  chunk size 512 written as a named constant, and a branch used only when the last block is frozen, which is not the case here.

**Changes against the original run:** NVIDIA GPU and Colab's library versions instead of the Apple GPU and PyTorch 2.5.1; deterministic settings, TF32 off;
stream batches marked as requiring a gradient, which avoids the defect and changes no input value; one record per cell written at once.
A cell whose features are not finite is tried a second time; the record says so (`attempts`).

**Streams.** One random generator per stream seed runs through the conditions in a fixed order. The draws depend only on the seed and the labels, not on the adapter,
the platform or the number of programs. Every record carries a hash of its drawn image numbers; the run stops if it is not the expected one.

## 3. Checks

1. SHA-256 of every image file and every file of the bundle.
2. Gradient check on every new machine, against a 64-bit CPU gradient: at most 2% difference over all parameters, 5% in the weight and in the bias of the first
   normalization layer; accuracy on clean images within 0.5 points of 87.37%. Otherwise no cell is computed.
3. Same model, images and streams as the saved records. The **frozen accuracy** and the three **pre-adaptation features** (entropy, confidence, balance) use no
   gradient and must agree. A cell differs if the accuracy is off by more than 2 of 2,000 images or a feature by more than 0.001. If more than 1% of the compared cells differ
   (in the first 24 cells: any), the run stops. Tested on the first 24 cells, every two minutes from 300 cells on, and at the end on all.
4. Exactly 4,050 records, each planned cell once, all benefits finite.

## 4. Comparison with the saved records, after the run is complete

- Frozen accuracy and pre-adaptation features: number of equal cells and largest difference.
- Benefit, for each adapter: mean of both, mean and largest absolute difference, sign changes, cells with benefit at or below zero, update norms. **Benefits are expected to differ
  for SAR**, and slightly for Tent and EATA. A difference is not a reason to drop or repeat a cell.
- Nothing about benefits is printed during the run.

## 5. What is reported

- The new records replace the saved ones for **all three adapters**, whatever they show. New and old cells are never mixed. The old records are kept, and the paper names the defect.
- The tables and statements that use this grid (Section 8.7, Tables S62, S65, S66) are computed again with the same analysis scripts, folds and settings: regret of KGA, always adapt and always
  freeze, counts of ADAPT, FREEZE and ABSTAIN, false ADAPT, inclusion, for every adapter and design. Statements that no longer hold are withdrawn.
- GPU type, library versions, number of cells per environment, and every deviation from this plan.
- This grid came from an exploratory search with a chosen setting, on one checkpoint; the five seeds are stream seeds. The new run does not change that.
- An incomplete run is reported as incomplete; only stream seeds with all 810 cells are analysed.

## 6. Entry of 27 December 2026: the analysis scripts

Added after a review of the bundle. No result of the Colab run had been seen. Sections 1 to 5 are unchanged.

**The scripts meant in section 5** (folder `experiments/kbound/revision_r5_paper_support/`), used without any edit:

| Table | Script | SHA-256 |
|---|---|---|
| S62 | `s7_unseen_type_designs.py` | `448aa61183ba085cd710f4d68a4b313566886885013bcf92520aea725301a326` |
| S65 | `s10_few_cluster_intervals.py` | `1fd037dcbc3b496670093faca8f578936628065f12e73fe782f24fe2764be40f` |
| S66 | `s12_interval_value_by_type.py` | `cd6b951f649e6d0e4dce5207e0403c4881610db95028b2ac904d3bc13cf66c5f` |

The scripts and `kga` modules they import are listed with their hashes in `analysis/scripts.json` (SHA-256 `75c291563dd069b873f1c19f602318fb3e704ff27aef33c1c24749df102258be`).
Versions, those of the stored results: Python 3.11.14, numpy 2.3.5, scipy 1.17.1, **scikit-learn 1.9.0**. The analysis stops if a script or a version differs.

**New scripts** (folder `analysis/`), in this order:

| Script | What it does | SHA-256 |
|---|---|---|
| `convert_records.py` | writes the new records in the layout that `s7` reads; uses `records/original/` only, never the repeat cells in `short_test/`, `self_test/` or `timing_test/` | `4167939555401241a4fdb0bd03614415a324232f9451d18d2fa01dd29ada9e4f` |
| `compare_old_new.py` | the comparison of section 4 | `e65bab0d33993aa10944820975909251e26044c227ef363657c15992021bf6a2` |
| `run_analysis.py` | runs `s7`, `s10` and `s12` in a copy of the needed files, with the new panel in place of the saved one | `e44367fa22578067ef60976398b4b6cc7d6e0352e48031a7a76f07990065eeab` |

`analysis/test_on_old_records.py` tests them on the old records.

**Details that section 5 left open**

- The scripts need all five stream seeds. The converter stops if one of the 4,050 records is missing or double, so an incomplete run is reported as incomplete and not analysed with them.
- The converter also stops if a benefit or a feature is not finite after the second try. There is no rule for such a cell; one would have to be added here, dated, before any benefit is looked at.
- Tables S65 and S66 also hold rows of other panels. This run does not touch them; `run_analysis.py` reports whether the six-type rows of `s7` come out as stored.
- `s12` compares with counts written into it from the old records ("claims"). They will no longer agree for this grid; that is reported and is no error.
- The extra result of `s12` with scikit-learn 1.8.0 is not made by `run_analysis.py`. If the paper cites it, it has to be made again as well.
