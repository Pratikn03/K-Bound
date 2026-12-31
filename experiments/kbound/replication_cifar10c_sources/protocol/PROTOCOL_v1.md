# Replication of the CIFAR-10-C grid on independently trained source models: protocol, version 1

Written 27 December 2026. Final text after review; in force once frozen (statement 0.3). Paths are relative to the repository root.
pp = percentage points. "Cell" = one (adapter, stream seed, condition). B = adapted minus frozen accuracy.

## 0. Status, and what was already known

0.1 **No outcome of the new checkpoints exists on the full grid.** A search of the result folders on the date above found no
grid record for checkpoints 101 or 102.

0.2 **This is not a blind study.** Known when this was written:
- every published CIFAR-10-C result of the original checkpoint (the reference values of section 5);
- outcomes of checkpoints 101 and 102 on small panels, Tent only: 36 hand-picked conditions each
  (`task1_mixed_sign_records_checkpoint.json`; 21 and 22 of 36 cells helpful; also used for the paper's 92.6% and 85.2%
  inclusion and for the AETTA comparison), and a separate 108-run variance panel (`replication_summary.json`). The supplement reports from them: regret of KGA against
  always adapt 0.09 against 1.01 pp (101) and 0.23 against 1.01 pp (102); always freeze 14.12 and 13.71 pp; the sign of B
  agrees between the three checkpoints outside |B| <= 1 pp; standard deviation of B between checkpoints 2.11 pp, between
  streams 0.14 pp. The directions of H1 and H2 for Tent were thus already indicated;
- 27 distinct regenerated grid cells of the original checkpoint: the scout's 12 and the review's 18, 3 in common (3.1). The review also
  recomputed the reference analyses on the saved records of the original checkpoint.

The thresholds of section 5 were therefore set knowing the published values and knowing that Tent both helps and harms on
101 and 102. No full-grid quantity of 101 or 102 was known, and none for EATA or SAR on any panel found. The paper must call this a replication with criteria fixed in
advance, not a preregistered or prospective confirmation.

0.3 **Freezing.** This file is `protocol/PROTOCOL_v1.md`. Before the first grid cell of any checkpoint is run,
`run_replication.py freeze` writes `protocol/FREEZE.json` with the date and the SHA-256 of this file, of **both** scripts
(`run_replication.py`, `analyze_replication.py`), of the generator, and of every repository script the analysis imports. G4 must
have passed with exactly those analysis files. The grid runner and the analysis refuse to start if a hash does not match. Later
changes go only into `protocol/AMENDMENTS.md`, with date, reason, and whether any grid outcome had been seen.

0.4 **Errors found after outcomes are seen.** A coding error that contradicts this text is corrected, and the results before and
after are both reported. A choice this text leaves open is not settled in favour of one result: all versions are reported, and
the least favourable verdict counts. An analysis that is not in this file is labelled "added after the results" and changes no verdict.

## 1. Checkpoints

1.1 Three checkpoints, one architecture (ResNet-18, 10 classes, 3x3 first convolution, no max-pooling):

| Name | File | SHA-256 | Clean test accuracy | Role |
|---|---|---|---|---|
| M0 | `experiments/kbound/cifar/resnet18_cifar.pt` | `43333456a795bbe679966c14812f9964d8b3bf060d30ca2b3d5051cb8c9d7491` | 0.8737 | original (3.4) |
| M101 | `experiments/kbound/results/task1_independent_models_replication/resnet18_seed101.pt` | `71eca7b9f9a85687da98f39e46ed82af4ea741b70f25fcc865d50823f1d3d12b` | 0.8953 | replication |
| M102 | same folder, `resnet18_seed102.pt` | `6270962977da0097ed7fa73b6062ec86c2ef3b5680011d3b665902bf24a942b3` | 0.8956 | replication |

1.2 **No new model is trained, and no further checkpoint is added** after freezing. The two-epoch pilot file
`pilot_resnet18_seed101.pt` is not used. If the authors want a further checkpoint, that must be decided before freezing, in a new
version of this file, and without looking at a grid outcome.

1.3 **What "independent" means here.** M101 and M102 have their own initialisation and batch order (training seeds 101 and
102). They share the CIFAR-10 training images, the recipe and the 45,000/5,000 split with each other. M0 followed a different
recipe: M101 and M102 had 12 epochs on 45,000 images with Nesterov momentum and the best validation epoch; M0 most likely had
8 epochs on all 50,000 images without Nesterov and with the last epoch (inferred from its batch counter; no training log was
found). Differences between M0 and the other two therefore mix seed and recipe. Only M101 against M102 isolates the seed.
Checked in the review: the training code sets the seed before the model is created and before the batch order is drawn; the split
has its own fixed generator (seed 42); the best epoch is chosen on the 5,000 held-out training images, not on test images. In five
weight tensors compared (first convolution to classifier) the cosine similarity of every pair of checkpoints is below 0.07 in
absolute value, so none is a copy or fine-tuned version of another. They are independent training runs, not independent data sets.
KGA itself (features, regressor, alpha) was developed on M0; only M101 and M102 are new to the method.

1.4 The runner checks the SHA-256 before loading and stops on a mismatch or a missing file. This matters because the
generator's own loader trains a new model when the file is missing.

## 2. What is run

2.1 **Grid.** For M101 and M102 and each of Tent, EATA and SAR: all 2,160 cells = 6 corruption types (gaussian_noise,
defocus_blur, fog, contrast, pixelate, jpeg_compression) x severities 1 and 5 x batch 200, 16, 8 x iid, imbalanced,
single_class x mild (10 passes, learning rate 1e-3), aggressive (50 passes, 2.5e-3) x 2 replicates x stream seeds 0-4:
12,960 cells. For M0: Tent and EATA at stream seed 0 only, 864 cells (3.4). Total 13,824 cells; 19,440 if gate G2 requires the
full rerun of M0. Evaluation pool 2,000 images, evaluation chunk 512, SAR at the shared learning rate with no frozen block.

2.2 **Generator.** `docs/research/kbound/scripts/cifar_tent_mps_v2.py`, SHA-256
`485b73fe1e79836c24c2a30f6cd6336e846037afa265f8657c0f92ecd0f72a2b`, imported and not edited. The runner calls its functions
(`set_global_seed`, `build_stream_and_eval`, `acc_on`, `TTA_METHODS`, `evidence_vector`) in the order of `run_cifar_benchmark`.
It does not call `get_cifar_model` (which trains a model if the file is missing) or `run_cifar_benchmark` (which writes a file into the
current folder and saves nothing until a seed is finished); it loads the weights with `weights_only=True`.

2.3 **One declared deviation: the gradient workaround.** Under torch 2.5.1 on the Apple GPU the gradient of the first
BatchNorm layer is wrong when its input needs no gradient, as is the case for all three adapters. Before each adapter call the
runner passes fresh copies of the stream batches with `requires_grad=True` (`b.detach().requires_grad_(True)`). This changes no
input value, parameter set, loss, step count or learning rate. It is applied to every cell that is run. The accumulated gradient
of the input copies is never used. The generator therefore does **not** run unchanged: the statement in the paper must name this repair.

2.4 **Software and hardware.** One machine (Apple M5, 16 GB), Apple GPU, Python 3.12.13, torch 2.5.1, torchvision 0.20.1,
numpy 2.4.6, `OMP_NUM_THREADS=2`. No CPU fallback. Any version change after the first grid cell means that all grid blocks
are restarted in new folders, and the old ones are kept and reported. A newer torch is not used because it was not tested here, whereas the workaround was.

2.5 **Streams.** For a stream seed S, one numpy generator runs through all conditions in order, after one draw from the clean
test set. The draws depend only on S and the labels. The same S therefore gives the same streams and evaluation images for all
checkpoints and adapters: comparisons between checkpoints are paired. For the same reason, development
cells of another checkpoint at the same stream seed would share the scored images; 4.5 rules this out.

2.6 **Data.** Read from the folder given as `--data-root` (`experiments/kbound/cifar`): `CIFAR-10-C/<type>.npy`,
`CIFAR-10-C/labels.npy` and `cifar-10-batches-py`. No external drive and no download (`download=False`). SHA-256, checked at
the start:

| File | SHA-256 |
|---|---|
| gaussian_noise | `269c7f8f1b896cb96cf194814171d0cfc6d73a1546cd718ba629756a906ecaf1` |
| defocus_blur | `6140f9954d10d5c606d598ca6e26d5d94a301894e94493035f03182f551b745e` |
| fog | `48f8f040b3aa25850119400ac2afacf72affdaaa3fcdd5daff425e876f996e50` |
| contrast | `cb5e3765f52a172a380ce8c8c3096b78669d2f01f4f6e958ee30729f680bb9fb` |
| pixelate | `6657f75ac66c907ad8206248bc1f48bef0dac219a1617f4dfd1b15e46ccf5ac7` |
| jpeg_compression | `60bd735b9bba513df1f22adc460942de6ef03f9e5870340464db1fc7e6331d51` |
| labels | `e6d972b1238665d8ef54aae5affe8e292dda1eb88a6840bf0f5988cdb649da7b` |
| cifar-10-batches-py/test_batch | `f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831` |

2.7 **Records.** All output stays under `experiments/kbound/replication_cifar10c_sources/`:
- `records/<M>/seed<S>/cells.jsonl`: one line per cell, flushed to disk as soon as the cell ends. Fields: checkpoint, seed,
  method, condition, a0, a_adapted, B, the 11 features and their names, a hash of the stream and evaluation indices, seconds.
- `records/<M>/seed<S>/manifest.json`: hashes of checkpoint, generator, runner, protocol and data; library versions; settings;
  start and end times. Relative paths only; no user or machine name.
- `records/<M>/cifar10c/per_condition_cifar10c_<method>_seed<S>.json`: written by `export` when a seed is complete, in the
  layout of the published records (seed, benchmark, method, condition, B, a0, a_adapted, Z, Z_names), with no gate output.

2.8 **Resuming.** Relaunch the same command. The runner (a) refuses to continue if any hash, version or setting differs from
the manifest; (b) drops an unfinished last line; (c) skips cells already on disk; (d) replays the random draws of skipped
conditions on dummy pixels with the real labels, so later streams are identical; (e) recomputes only the missing adapters of a
half-finished condition, after checking that the stream hash matches. Adaptation itself draws no random numbers, so skipping
cells does not alter later ones. Finished cells are never rerun or overwritten.

2.9 **Blinding.** The runner's log shows counts, times and errors, and never B, accuracy or regret. No grid outcome of M101 or M102 is
opened before all blocks are complete, or before the run is declared stopped under 2.11. The analysis script enforces this: it
exits if a block is incomplete and no signed-off stop entry exists. The records are plain text on the same machine, so this is a
rule and not a technical barrier. If a value is seen early, this goes into `AMENDMENTS.md`.

2.10 **Bad cells.** A cell that raises an error is retried once; a second failure stops the run for repair. A cell with a
non-finite feature is retried once and then kept as recorded: it is left out of every fit and calibration set, gets ABSTAIN,
counts as not included, and stays in the regret of all rules. It must be removed before
`controlled_grid_crossfit` is called, because that function abstains on the whole stream seed if one feature is not finite. The number of such cells is reported.

2.11 **If the run cannot be completed.** Each stream seed is one block for M101 and one for M102, in this order. The only valid reasons to
stop are time, hardware or a failed cell (2.10). The stop entry in `AMENDMENTS.md` (reason, date, blocks complete, "no outcome of
M101 or M102 opened") is written **before** any outcome is opened, and a run that was stopped and opened is not continued. Only
stream seeds complete for both are analysed. Every verdict of section 5 is then labelled "provisional" and cannot be
better than "partly replicated"; counts are compared with limits scaled by the share of stream seeds. With fewer than two complete
stream seeds no verdict is given.

## 3. The reproduction check and what follows from it

3.1 **Findings of the scout** (12 cells, M0, torch 2.5.1 on the Apple GPU):
- Unmodified code: SAR was not reproduced (B off by 0.1 to 59.5 pp; update norms about 30 to 180 times too large). Tent and
  EATA were close but not exact (0 to 2.05 pp; 1 of 8 cells exact).
- With the workaround (9 of the 12 cells): the three SAR cells and the Tent and EATA cells of stream seed 3 gave the saved B
  exactly. The four Tent and EATA cells of stream seed 0 differed by 0 to 0.3 pp.
- Repeated runs were not always identical (one Tent cell: -3.95 pp once, -1.90 pp twice, unmodified code).

**Added by the review** (M0 only, workaround, same software; one run each):
- 18 cells (3 of them run by the scout without the repair), one condition for each of the six batch-by-strength settings, stream seeds
  1-4, all three adapters: **B equals the saved
  value in 18 of 18**, largest difference in any feature 2e-4 (update norm of an EATA cell). This includes the cell on which
  unmodified SAR was off by 59.5 pp (contrast|s5|large_iid|imbalanced|aggressive|r0, seed 1: +48.05 pp, as saved).
- Together with the scout's repaired cells: exact in all 23 cells whose saved record comes from a torch version without the defect (Tent and
  EATA seeds 1-4, SAR all seeds). Only Tent and EATA at stream seed 0 differ, as expected.
- So the reproduction failure is explained: unmodified code on torch 2.5.1 fails, repaired code reproduces the healthy records.

3.2 **The saved M0 panel is a mixture**: Tent and EATA seed 0 from torch 2.5.1 (432 cells each, with the defect), seeds 1-4
from 2.12.0, SAR from 2.9.0.

3.3 **Gates before the grid.** They use M0 only, except the clean-accuracy check in G3. They run on the frozen files; if a
script must be repaired after a gate, G4 is repeated, a new `FREEZE.json` is written and the old one kept.
- **G1, gradient.** For two streams (defocus_blur|s1|tiny|single_class|aggressive|r0 and
  gaussian_noise|s5|large_iid|iid|mild|r0, seed 0), first batch, entropy loss: the relative difference between the GPU gradient
  with the workaround and the CPU gradient is below 0.01 over all parameters and below 0.05 for each of the two first-layer
  tensors. Failure stops the study.
- **G2, agreement with the healthy saved records.** 50 cells on M0 that were never regenerated before. With Tent, EATA and SAR (48 cells):
  seed 1: contrast|s5|large_iid|imbalanced|aggressive|r1, gaussian_noise|s5|large_iid|imbalanced|aggressive|r0,
  defocus_blur|s5|small|imbalanced|aggressive|r0, fog|s5|tiny|iid|mild|r1;
  seed 2: gaussian_noise|s5|large_iid|iid|aggressive|r0, contrast|s5|large_iid|single_class|mild|r1, fog|s5|small|imbalanced|mild|r0,
  fog|s1|tiny|single_class|mild|r1;
  seed 3: fog|s1|large_iid|single_class|aggressive|r1, defocus_blur|s5|large_iid|iid|aggressive|r0, contrast|s5|small|iid|mild|r0,
  jpeg_compression|s1|tiny|iid|aggressive|r1;
  seed 4: jpeg_compression|s1|large_iid|imbalanced|aggressive|r1, pixelate|s5|large_iid|iid|mild|r1,
  contrast|s5|small|single_class|aggressive|r1, gaussian_noise|s5|tiny|single_class|aggressive|r1.
  With SAR only, seed 0: contrast|s5|large_iid|iid|mild|r1, jpeg_compression|s1|small|imbalanced|aggressive|r0.
  (The first of each seed was chosen as a sensitive case; the others have the smallest SHA-256 of `G2|<seed>|<condition>` within their
  batch size, or overall for seed 0.) "Equal" = |difference in B| below 0.025 pp, i.e. not one of the 2,000 images differs in the count.
  - *Pass*: at least 48 of 50 equal and none differs by more than 0.5 pp. The saved healthy records of M0 are reused (3.4).
  - *Fallback*: otherwise, M0 is rerun on the full grid (5,616 more cells).
  - *Stop*: any cell differs by more than 5 pp, or changes sign with both values beyond 1 pp.
- **G3, runner.** (a) For seed 0, the index hashes of the first 40 conditions agree between direct construction and the
  dummy-pixel replay. (b) A run of the first four conditions of seed 0 (M0) that is killed after two and resumed gives the same index hashes and the same
  set of cells as an uninterrupted one. (c) Clean accuracy of each checkpoint is within 0.1 pp of the table in 1.1.
  (d) The log contains no outcome. Failure of G3 stops the study until repaired.
- **G4, analysis code.** On the saved M0 records the analysis script gives the reference values of 4.2 and 4.4: counts equal,
  regret within 0.0001 pp, inclusion within 0.01 points. It also runs once from start to end on test input in which M101 and M102 are
  replaced by copies of M0s with B shuffled within stream seed, so that no code path is first used on real outcomes.

A stop is followed by a dated amendment before any grid cell of M101 or M102 is run. Gate cells are stored in `gates/` and are
not reused in the grid.

3.4 **Decision: only the defective part of M0 is rerun.** The draft wanted a full rerun of M0 because the unmodified code does not
reproduce it. Since the repaired code does (3.1), a full rerun would mostly recompute known values. If G2 passes, the panel **M0c**
("corrected") = saved Tent and EATA seeds 1-4, saved SAR seeds 0-4, and regenerated Tent and EATA seed 0. If G2 gives the fallback,
M0c = the full rerun. All comparisons between checkpoints use M0c. The saved panel as published (M0s) is used in 4.7 and as the source
of the reference values in section 5. Limits, to be stated: agreement is shown on a sample, and M0c mixes software versions.
**M0c is a check of the original result and never counts as a replication.**

3.5 **Noise of the machine.** After the grid, 12 conditions of stream seed 0 (the first two per corruption type in SHA-256 order
of the condition string) are run once more for all adapters on M101 and M102 (72 cells). Reported: share identical, mean and
largest |difference in B|, sign changes. These repeats enter no other analysis.

## 4. Analysis, fixed in advance

4.1 **Common rules.** Analysis interpreter: Python 3.11.14, numpy 2.3.5, scipy 1.17.1, scikit-learn 1.9.0. alpha = 0.10.
Regressor: gradient boosting, 250 trees, depth 2, rate 0.05, subsample 0.8, random_state 0 (setting A), on the 11 features,
unless stated. Radius: the ceil(0.9(n+1))-th smallest of n absolute calibration residuals. ADAPT if prediction - radius > 0;
FREEZE if prediction + radius < 0; otherwise ABSTAIN. Point rule: ADAPT iff prediction > 0. Regret = max(B, 0) - B x [ADAPT].
False ADAPT = ADAPT with B <= 0. False FREEZE = FREEZE with B >= 0. Inclusion = share of cells with |prediction - B| <= radius.
Gap = regret of the comparator minus regret of KGA; positive favours KGA. No rounding before a comparison with a threshold.

4.2 **Primary analysis, for each checkpoint and adapter separately.** `kga.crossfit.controlled_grid_crossfit` (SHA-256
`a82b16337e12f469f09b732caaa7c8305ff05edac8713fe2f4b2d12ff33ec5ac`), per stream seed, 5 folds, sample identifiers
`<adapter>|seed=<S>|condition=<condition>` as in the paper; hence the same folds for every checkpoint. Reported: mean B; number of
cells with B <= 0; regret of KGA, always adapt, always freeze and the point rule; both gaps; ADAPT/FREEZE/ABSTAIN counts; ADAPT as a share of the cells with B > 0; false
ADAPT and false FREEZE; pooled inclusion and inclusion by type; mean radius; false ADAPT of the point rule; and the regret of the
four simple gates of `revision_r4_rule_comparison/rule_comparison.py` (confidence, entropy, drift/KL, ATC-style).
Gate G4 reference, saved M0 records under this software (KGA regret pp; ADAPT/FREEZE/ABSTAIN; inclusion): Tent 0.1804;
1094/333/733; 90.42%. EATA 0.1600; 1208/120/832; 90.42%. SAR 0.1682; 1427/0/733; 89.72%.
False ADAPT of the point rule under this software: 94 / 67 / 145 (published, other platform: 88 / 70 / 142). The review reproduced all
of these with the interpreter of 4.1.

4.3 **Uncertainty within a checkpoint.** Clusters are the six corruption types (equal numbers of cells). For each gap: the mean of the six type means, a
95% percentile bootstrap over types (20,000 draws, the seeds of the published analysis: 20260827/28 Tent, 20260837/38 EATA,
20260847/48 SAR, always adapt/always freeze), the six type means, a 95% t interval with 5 degrees of freedom, and the exact
one-sided sign-flip p value, with Holm adjustment over the six contrasts of a checkpoint. "Resolved" means that the bootstrap
interval excludes zero, as in the paper; whether the t interval agrees is always stated. Six clusters are few and these
intervals are coarse. They are conditional on the checkpoint.

4.4 **Scored corruption type absent from the fit**, for each checkpoint and adapter:
- **U1 (used for the criterion; source of the published 50.5-60.7%)**: `revision_r1/e1_coverage_factorial.py`, variant
  shared/family/B, split salt 0: five stream seeds pooled; condition groups of the other five types split into fit, tuning
  (unused) and calibration; 100 trees, no subsampling. Gate G4 reference on the saved records: inclusion 60.69 / 54.44 / 49.54%
  (Tent / EATA / SAR); the published values, from another platform, are 60.7 / 54.4 / 50.5%.
- **U2**: design D2 of `revision_r5_paper_support/s7_unseen_type_designs.py` (per stream seed, setting A, radius from seen types).
- **U3**: design D3 of the same script (radius from types held out of the fit).

Gate G4 references for U3 on the saved records: inclusion 88.10 / 88.15 / 91.67%; gap to always adapt +0.2215 / -0.5263 / -1.3116 pp;
false ADAPT 0 / 0 / 0.

Each with regret, gaps, counts, false ADAPT, the point rule, and inclusion pooled and by type.

4.5 **Transfer between source models.** Only setting A. The scored cells are all 2,160 cells of the target. In every design the
development cells come from **another stream seed**, S' = (S + 1) mod 5 when seed S is scored (modulo the number of complete seeds
under 2.11), so that no development cell shares its stream or its evaluation draw with a scored cell. The underlying 10,000 test
images and the conditions are still shared (two evaluation draws overlap by about a fifth), so this is transfer to a new source model
on known conditions, not to new images.
In T1-T4 **no cell of the scored checkpoint enters fitting, calibration, or any choice**. The code asserts for every fit that the
development rows contain neither the target checkpoint nor the scored stream seed, and writes the row identifiers' hash to the results.
T0 is the only design that uses the target checkpoint and is not a transfer result. No radius here has a finite-sample guarantee,
because cells of another checkpoint are not exchangeable with those of the target.
- **T1, ordered pairs (main transfer design).** For each of the 6 ordered pairs A -> C: fit and calibrate on the 432 cells of A,
  seed S'. Groups (condition without the replicate tag) are ordered by `kga.crossfit._stable_order` with salt
  `transfer:<adapter>|<A>|seed=<S'>`; the first 30% (rounded up; 65 of 216) calibrate, the rest fit. Score C, seed S.
- **T2, ordered pairs, type also absent.** As T1, but for each scored type all cells of that type are removed from A first
  (54 of 180 groups calibrate).
- **T3, leave one checkpoint out.** For each target C: pool seed S' of the other two checkpoints and split by group as in T1, a
  group staying together across the two checkpoints (salt `loco:<adapter>|<C>|seed=<S'>`).
- **T4, leave one checkpoint out, radius across checkpoints.** For each target C with other checkpoints A and D: residuals of the
  model fitted on A and evaluated on D, and of the model fitted on D and evaluated on A, are pooled for the radius; the final
  predictor is fitted on A and D together.
- **T0, reference.** Development cells from C itself, seed S', split as in T1: what the change of stream seed alone costs.

The targets M101 and M102 are the main ones (4 of the 6 pairs: M0 -> M101, M0 -> M102, M101 -> M102, M102 -> M101). Results with target M0
are reported separately, because KGA was developed on M0.

Reported for each design, target (and pair) and adapter: everything in 4.2 except the simple gates, plus the mean signed prediction
error, and inclusion minus that of T0 on the same target.

4.6 **Across checkpoints.** For every quantity: the values of M0c, M101 and M102, and the range (smallest to largest), once over all
three and once over M101 and M102. **No confidence interval, standard error or test across checkpoints is given: three checkpoints
do not support one, and pooling their 6,480 cells per adapter as independent observations is not allowed.** Paired description for
each pair of checkpoints: correlation of B over cells, share of cells with the same sign of B, mean difference in B by type.

4.7 **Correction of the original panel** (M0c against M0s): for the regenerated cells, by adapter and stream seed, share of cells with identical B, mean and
largest |difference in B|, sign changes, largest difference in the update norm; then the full analysis 4.2-4.4 on both, side by side.
If M0c gives another sign of a gap, another resolved/unresolved
status, or another verdict under section 5 than M0s, the paper reports it in the main text and names the records concerned. This
protocol does not decide whether the published panel is replaced; that is left to the authors, and both versions are kept.

4.8 **Sensitivity, without influence on any verdict.** The primary analysis under 100 other fold assignments (method of
`revision_r5_paper_support/s5_fold_assignment_sensitivity.py`), as ranges of regret, gaps, false ADAPT and inclusion.

## 5. Replication criteria

5.1 The criteria are applied to M101 and M102, per adapter, on the point values from 4.2 and 4.4 ("resolved": bootstrap interval of 4.3). Reference = published value of the
original checkpoint. "Size kept" = the gap is between half and twice the reference, with the same sign; the limits are the reference
as printed in the table, times 0.5 and 2, without further rounding.

| | Headline result | Reference (Tent / EATA / SAR) | Replicated | Partly replicated | Not replicated |
|---|---|---|---|---|---|
| H1 | KGA has lower regret than always freeze | gap +12.21 / +12.97 / +13.88 pp, all resolved | gap > 0, resolved, size kept | gap > 0, but unresolved or size not kept | gap <= 0 |
| H2 | Tent: lower regret than always adapt | gap +0.62 pp, resolved | gap > 0, resolved, size kept (0.31 to 1.24) | gap > 0 otherwise | gap <= 0 |
| H3 | EATA: lower regret than always adapt, not resolved | gap +0.17 pp, unresolved | gap > 0, size kept (0.085 to 0.34), whether or not resolved | gap > 0 otherwise | gap <= 0 |
| H4 | SAR: higher regret than always adapt | gap -0.13 pp, resolved | gap < 0, resolved, size kept (-0.26 to -0.065) | gap < 0 otherwise | gap >= 0 |
| H5 | KGA makes almost no false ADAPT | 0 / 0 / 1 of 2,160 | at most 5, and ADAPT count at least half the number of cells with B > 0 | 6 to 21, or at most 5 with fewer ADAPT | 22 or more (over 1%) |
| H6 | The point rule has lower regret than KGA but many more false ADAPT | false ADAPT 88 / 70 / 142; regret 0.04 / 0.03 / 0.03 against 0.18 / 0.16 / 0.17 pp | lower regret and at least 10 times as many false ADAPT as KGA (KGA's count taken as at least 1), count within half to twice the reference | lower regret and more false ADAPT, otherwise | regret not lower, or false ADAPT not more |
| H7 | Inclusion near 90% when the types are represented | 90.5 / 90.6 / 89.5% | 87.0 to 93.0% | 84.0 to 96.0% otherwise | outside 84.0 to 96.0% |
| H8 | Inclusion far below 90% on an unseen type (U1) | 60.7 / 54.4 / 50.5% | 70.0% or less | above 70.0 and below 80.0% | 80.0% or more |
| H9 | A radius from held-out types (U3) restores pooled inclusion without false ADAPT | 88.1 / 88.1 / 91.7%; 0 / 0 / 0 | at least 84.0%, at most 5 false ADAPT, and regret at most half that of always freeze | at least 80.0% and at least 10 points above U1, otherwise | otherwise |
| H10 | Regret under U3 against always adapt | gap +0.22 / -0.53 / -1.31 pp | same sign, size kept | same sign, size not kept | other sign or zero |
| H11 | KGA has lower regret than each of the four simple gates | closest gate 0.35 / 0.20 / 0.38 pp | lower than all four | lower than two or three | lower than none or one |

**Are the limits fair?** Checked on the saved records of M0 only. Each of its five stream seeds taken alone keeps every gap of H2, H3, H4 and
H10 inside the "size kept" limits and H7 inside 87-93%, so stream noise alone does not cause a failure. Low bars, named as such:
**H1** (a gap of 12-14 pp; almost any gate that adapts meets it) and **H7** (nearly guaranteed by the way the radius is computed). A gate that
never adapts would make no false ADAPT, which is why H5 and H9 have a second condition. High bars: "resolved" in **H2** and especially **H4**, where
the original interval ends at -0.018 pp; the same true effect could easily come out unresolved, which gives "partly replicated". A
gap <= 0 where a positive one is expected (or the reverse) is "not replicated" even if unresolved; the interval is given next to it.

5.2 **Exposure.** H5 and H6 are "not testable" for a checkpoint and adapter with fewer than 50 cells with B <= 0 (reference 721 / 559 /
224). "Not testable" is not a success.

5.3 **Verdict over checkpoints**, per result and adapter: *replicated* if M101 and M102 both meet "replicated"; *not replicated* if both
are "not replicated"; *contradictory* if one is "replicated" and the other "not replicated"; *partly replicated* in all other cases.
If one checkpoint is "not testable" the verdict rests on the other and says so. A result stated for all three adapters (H1, H5-H9,
H11) is called replicated without qualification only if it is replicated for all three; otherwise the adapters are listed. There
is no overall score.

5.4 H2, H3, H4, H5 and H8 are the main results. H1 and H7 are basic checks: their failure is reported as prominently as a main result, but
their success is not offered as evidence of replication on its own. H6 and H9-H11 are secondary. The statement "KGA improves on always
adapting" is called replicated for Tent only through H2; EATA and SAR have their own results H3 and H4. The verdicts are descriptive: the thresholds are judgments
about "rough size", not tests, and are not adjusted for their number. M0c is judged by the same table, under the heading
"original checkpoint, corrected".

5.5 **Transfer between source models** has no published grid result. The nearest values, 92.6% and 85.2% inclusion on 108 Tent
cells, come from another design and are quoted only for orientation. Wording fixed in advance, per adapter, from T1 inclusion, pooled over stream seeds,
of the 4 ordered pairs with target M101 or M102: "inclusion carried over between these checkpoints" if every pair is at least 87.0%; "did not carry over" if at least
one pair is below 80.0%; "carried over in part" otherwise. The number of false ADAPT and the sign of each gap are given next to it.
"Carried over" refers to inclusion only; a pair with 6 or more false ADAPT is named in the same sentence. The two pairs with target M0
are described with the same limits but do not enter the wording. If T0 itself is below 87.0% for a target, this is stated, since the loss
is then not due to the source model alone. (T0 on the saved records of M0: 90.7 / 89.8 / 91.0%.)

## 6. Reporting

6.1 **Reported whatever the result:** all verdicts of section 5 for M101, M102 and M0c, including contradictory, not replicated and
not testable; all values of 4.2, 4.4 and 4.5 per checkpoint and adapter; ranges over checkpoints; the correction table 4.7; the
gates, the machine noise, bad cells, stops and amendments; and the prior knowledge listed in 0.2.

6.2 **If a main result is not replicated or contradictory,** the abstract, the results section and the limitations say so in the same
sentence or paragraph that states the original result, and the original claim is restricted to the original checkpoint. "Partly replicated" main results are named as such in the results section. It is not
moved to the supplement only. No checkpoint, adapter, type or stream seed is dropped, and no threshold, regressor setting or split is
changed after the results are seen.

6.3 **If everything is replicated,** the claim is: "the result was found again on two further ResNet-18 checkpoints trained with
other seeds, on the same corruption types, severities and test images".

6.4 **Not claimed in any case:** transfer to other architectures, datasets, corruption types or natural shifts (one architecture, one
dataset); a population of source models, or an interval over it; 90% coverage on a new checkpoint as a guarantee; confirmation in a
prospective sense; that stream seeds or cells are independent replicates; that differences between M0 and M101/M102 are due to the
training seed (1.3).

6.5 The supplement's sentence that seeds 101 and 102 match the canonical 12-epoch protocol does not agree with 1.3. The paper's
description of the three checkpoints has to follow 1.3.

## 7. Commands, order and time

7.1 The exact commands are in `RUN.md` next to this folder. Two scripts must be written to this protocol, reviewed and frozen first:
`run_replication.py` (`freeze`, `gate`, `grid`, `repeat`, `export`, `stop`) and `analyze_replication.py` (`check`, `run`). **Neither exists at the time of
writing.** `run_replication.py` must run under Python 3.12 / torch 2.5.1 (2.4), `analyze_replication.py` under the interpreter of 4.1.

7.2 **Order.** G4 and the shuffled test run; freeze; G1-G3; M0 (Tent, EATA, seed 0); M101 and M102 by stream seed; the rest of M0 only in the
fallback case; repeats; export; analysis. One GPU process of this study at a time.

7.3 **Expected time.** Mean seconds per cell, evaluation included, over the six batch-by-strength settings:

| Source | Tent | EATA | SAR | One checkpoint, full grid | One block (1,296 cells) |
|---|---|---|---|---|---|
| Scout, unmodified code, two settings estimated | 12.3 | 13.8 | 21.4 | 28.5 h | 5.7 h |
| Review, with the workaround, all six settings measured, another study on the GPU | 21.3 | 26.3 | 34.5 | 49.3 h | 9.9 h |

In 27 back-to-back pairs (mild strength) the workaround showed no large extra cost (medians summed over adapters and batch sizes: 53 s without,
54 s with it), so the difference is mainly attributed to GPU sharing. That is an inference: no timing was taken on a free GPU, and times under
load varied by a factor of up to 3.5. The recorded original runs (4.6 to 5.5 h per block) are close to the first row.

| Step | GPU free | GPU shared as on the day of the review |
|---|---|---|
| Gates | 0.7 h | 1 h |
| M0, Tent and EATA, stream seed 0 (864 cells) | 3.1 h | 5.7 h |
| M101 and M102, full grid (12,960 cells) | 57 h | 99 h |
| Repeats (72 cells) | 0.3 h | 0.5 h |
| Analysis (CPU) | 0.5 h | 0.5 h |
| **Total** | **about 62 h** | **about 106 h** |
| Only if G2 gives the fallback: rest of M0 (5,616 cells) | + 25 h | + 44 h |

Analysis time is extrapolated from the review's run of the main designs on M0 (38 s for three adapters with three processes). The first block shows
the true rate. The rate alone is no reason to change the design; a stop follows 2.11.

7.4 **Nothing has to be downloaded.** Checkpoints, CIFAR-10-C files, clean CIFAR-10 and both Python environments are on this machine; the hashes of
1.1, 2.2, 2.6 and 4.2 were recomputed in the review and match. The external drive is not needed.

## Answers to the sceptic

| Objection | Finding | Change |
|---|---|---|
| Are 101 and 102 independent of the original? | Yes as training runs: other seeds, own initialisation and batch order, near-zero weight similarity. Not independent in data (same training and test images). Other script and recipe than M0; the recipe of M0 is inferred, no log exists. | 1.3 extended; claims limited in 6.3 and 6.4 |
| Two new checkpoints are few. | True. No population statement is possible, and none is made. A further one would cost about 17 min of training and 28-49 h of grid. | Must be decided before freezing (1.2); left to the authors |
| Does the generator run unchanged? | No. Unmodified, SAR is wrong by up to 59.5 pp. With the repair, 23 of 23 cells with healthy saved records match exactly, among them the most sensitive one. | 2.3, 3.1 |
| Did the draft handle the failed reproduction? | It did, by rerunning all of M0, which the new evidence makes unnecessary. Its gate also tolerated differences of 2-5 pp. | Only the 864 defective cells are regenerated; G2 enlarged to 50 cells and made strict; full rerun kept as fallback (3.3, 3.4) |
| Can choices be made after outcomes are seen? | In the draft, yes: only the protocol was hashed, not the analysis code; the stop rule did not say when the stop is recorded; nothing covered errors found later. | 0.3, 0.4, 2.9, 2.11, shuffled test run in G4 |
| Is this confirmation blind? | No. Small Tent panels of 101 and 102 already indicated H1 and H2. | Values stated in 0.2 |
| Too easy? | H1 and H7 nearly always hold; H5 was met by a gate that never adapts. | Demoted to basic checks (5.4); second condition in H5 and H9 |
| Impossible or odd? | Limits are attainable on each stream seed of M0. H4 needs a resolved effect that was barely resolved originally. H8 punished inclusion *below* 45%, although this supports the claim more strongly. | Stated in 5.1; H8 now one-sided |
| Does transfer keep the scored checkpoint out? | Yes in T1-T4, also by stream seed. But M0 is not new to the method, and test images are shared. | Assertion in code; verdict only on targets M101 and M102 (4.5, 5.5) |
| Is the time right? | The draft's arithmetic is right (85.4 h for its grid) but rests on timings without the workaround, two of six estimated. With the workaround and a shared GPU it would have been about 148 h. | Remeasured; smaller grid; two scenarios (7.3) |
| Is something missing on this machine? | No data or model. The two scripts are missing. | 7.1, 7.4 |
| One bad cell could silence a stream seed. | `controlled_grid_crossfit` abstains on everything if one feature is not finite. | 2.10 |

Not settled here, for the authors: a third new checkpoint; the numeric limits, which are judgments; whether the published panel is replaced by M0c.
Work done in the review on M0 only: 18 regenerated cells and 54 timing runs whose outcomes were not computed. No grid outcome of M101 or M102 was computed.
