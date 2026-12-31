# Replication of the CIFAR-10-C grid on independently trained source models: protocol, version 2

Version 2, 27 December 2026. It replaces version 1 of the same day (`PROTOCOL_v1.md`, kept unchanged), which was never frozen or started.
In force once the first Colab cell is started (statement 0.3). Paths are relative to the repository root.
pp = percentage points. "Cell" = one (adapter, stream seed, condition). B = adapted minus frozen accuracy.

## Changes from version 1

**Reason:** the run moves from the author's Mac to Google Colab. Another GPU and other software may not reproduce the saved records bit for bit, so
the original checkpoint is rerun completely and all three checkpoints are compared in the Colab environment. To the knowledge of those who made these changes, no grid
outcome of M101 or M102 had been seen at that time (0.1). The replication criteria of section 5, the primary analysis (4.2-4.4) and the transfer designs (4.5) are unchanged.

| Statement | Version 1 | Version 2 |
|---|---|---|
| 2.1, 3.4 | M0: 864 cells rerun, rest from the saved records | M0: all 6,480 cells rerun; total 19,440 cells |
| 2.4 | one Mac, one PyTorch version, restart on any change | Colab with an NVIDIA GPU; hardware and versions recorded in every cell; changes allowed under conditions |
| 2.7, 2.8, 2.11, 7.2 | record layout, names and order for the Mac | those of the Colab bundle |
| 3.3 G1 | difference at most 1%, two streams, M0 | at most 2%, one batch, against a 64-bit CPU gradient, each checkpoint, every new machine |
| 3.3 G2 | 48 of 50 cells equal, none off by more than 0.5 pp | stop if more than 10% of the reference cells are off by more than 2 pp |
| 3.3 G3 | clean accuracy within 0.1 pp | within 0.5 pp |
| 3.5 | 72 repeated cells | dropped |
| 0.3 | analysis script frozen before the first grid cell | analysis script written and frozen before any record of M101 or M102 is opened |

G1, G2 and G3 are looser than in version 1 because exact agreement between an Apple GPU and an NVIDIA GPU cannot be expected.

## 0. Status, and what was already known

0.1 **No outcome of the new checkpoints exists on the full grid.** A search of the result folders on the date above found no
grid record for checkpoints 101 or 102. While the Colab bundle was built and tested, the test programs computed a few cells of
M101 and M102 (at most six per run, mostly with 100 instead of 2,000 evaluation images and fewer steps) to check resuming and packing. The programs do
not print these outcomes; the records were only compared between test runs for equality and are not part of the study.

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

0.3 **Freezing.** This file is `protocol/PROTOCOL_v2.md`; a copy is in the bundle. `colab/build_bundle.py` writes `protocol/FREEZE_COLAB.json` with
the date and the SHA-256 of `colab_bundle.zip` and of every file in it (this file, runner, generator, checkpoints). The hash of the zip cannot
stand in this file, because this file is inside the zip. The bundle is not changed after the first Colab cell; the runner refuses to continue a job whose
runner, generator, checkpoint or settings have changed.
**The analysis script `analyze_replication.py` does not exist yet.** It must be written to this protocol, pass G4, and have its SHA-256 (and that of every
repository script it imports) entered in `FREEZE_COLAB.json` **before any record of M101 or M102 is opened**, including those in the results zip. Until then
only the status in `MANIFEST.json` and the comparison of M0 with its saved records may be looked at. Later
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

The Colab bundle and its records call M0, M101 and M102 `original`, `seed101` and `seed102`.

1.4 The runner checks the SHA-256 before loading and stops on a mismatch or a missing file. This matters because the
generator's own loader trains a new model when the file is missing.

## 2. What is run

2.1 **Grid.** For M0, M101 and M102 and each of Tent, EATA and SAR: all 2,160 cells = 6 corruption types (gaussian_noise,
defocus_blur, fog, contrast, pixelate, jpeg_compression) x severities 1 and 5 x batch 200, 16, 8 x iid, imbalanced,
single_class x mild (10 passes, learning rate 1e-3), aggressive (50 passes, 2.5e-3) x 2 replicates x stream seeds 0-4:
6,480 cells per checkpoint, 19,440 in total. Evaluation pool 2,000 images, evaluation chunk 512, SAR at the shared learning rate with no frozen block.

2.2 **Generator.** `docs/research/kbound/scripts/cifar_tent_mps_v2.py`, SHA-256
`485b73fe1e79836c24c2a30f6cd6336e846037afa265f8657c0f92ecd0f72a2b`, imported and not edited. The runner calls its functions
(`set_global_seed`, `build_stream_and_eval`, `acc_on`, `TTA_METHODS`, `evidence_vector`) in the order of `run_cifar_benchmark`.
It does not call `get_cifar_model` (which trains a model if the file is missing) or `run_cifar_benchmark` (which writes a file into the
current folder and saves nothing until a seed is finished); it loads the weights with `weights_only=True`.

2.3 **One declared deviation: the gradient workaround.** Under torch 2.5.1 on the Apple GPU the gradient of the first
BatchNorm layer is wrong when its input needs no gradient, as is the case for all three adapters. Before each adapter call the
runner passes fresh copies of the stream batches with `requires_grad=True` (`b.detach().requires_grad_(True)`). This changes no
input value, parameter set, loss, step count or learning rate. It is applied to every cell that is run, although the defect does not concern NVIDIA GPUs; it is harmless there. The accumulated gradient
of the input copies is never used. The generator therefore does **not** run unchanged: the statement in the paper must name this repair.

2.4 **Software and hardware.** Google Colab, one NVIDIA GPU of the type Colab provides (A100, L4 or T4), with the Python, PyTorch, CUDA, torchvision and
NumPy that Colab provides. Nothing is installed or fixed; every record holds the GPU name and these versions. Deterministic algorithms are requested where CUDA
has them, and the reduced-precision mode TF32 is off. Several jobs may run side by side on the GPU; each is its own process. No CPU fallback.
**If the GPU type or a version changes between sessions**, finished cells are kept and the run goes on, provided that the new machine passes G1, G3c and the
24-cell test of G2 itself. The analysis then reports (a) the number of cells per checkpoint and environment, (b) the comparison of M0 with the
saved records for each environment separately, and (c) the number of conditions in which the three checkpoints were not computed in the same environment. If
the cells of M0 made in one environment, at least 300 reference cells, are NOT_CLOSE by themselves, this is reported with the main results.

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

2.7 **Records.** In the results folder on Drive, and in `kbound_replication_results.zip`:
- `records/<original|seed101|seed102>/seed<S>/cells.jsonl`: one line per cell, flushed to disk as soon as the cell ends. Fields: checkpoint, stream seed,
  method, condition, a0, a_adapted, B, the 11 features and their names, a hash of the stream and evaluation indices, attempts, seconds, time, GPU and versions.
- `manifest.json` in the same folder: hashes of checkpoint, generator and runner, settings, and one entry per session (versions, start, cells).
- `reports/`: gradient checks (one per checkpoint and machine), file checksums, comparison with the saved records, timing, completeness. `logs/`: program output.
- `MANIFEST.json` in the zip: number of records per job, status, and the SHA-256 of every file.
The analysis reads `cells.jsonl` directly.

2.8 **Resuming.** "Run all" again. Results are copied to Drive about every two minutes and brought back on a new machine. The runner (a) refuses to continue if the
checkpoint, generator, runner or a setting differs from the manifest; (b) drops an unfinished last line; (c) skips cells already on disk; (d) replays
the random draws of all conditions on dummy pixels with the real labels, and stops if a draw hash differs from that of the original study; (e) recomputes only the missing adapters of a
half-finished condition, after checking that the stream hash matches. Adaptation itself draws no random numbers, so skipping
cells does not alter later ones. Finished cells are never rerun or overwritten.

2.9 **Blinding.** The runner's log shows counts, times and errors, and never B, accuracy or regret. No grid outcome of M101 or M102 is
opened before all blocks are complete, or before the run is declared stopped under 2.11. The analysis script enforces this: it
exits if a block is incomplete and no signed-off stop entry exists. The records are plain text on the author's Drive, so this is a
rule and not a technical barrier. If a value is seen early, this goes into `AMENDMENTS.md`.

2.10 **Bad cells.** A cell that raises an error is retried once; a second failure ends the job, which is started again; a job that fails three times in a row without a new cell is left out and reported, and the run is incomplete. A cell with a
non-finite feature is retried once and then kept as recorded: it is left out of every fit and calibration set, gets ABSTAIN,
counts as not included, and stays in the regret of all rules. It must be removed before
`controlled_grid_crossfit` is called, because that function abstains on the whole stream seed if one feature is not finite. The number of such cells is reported.

2.11 **If the run cannot be completed.** Each stream seed is one block for each checkpoint, in the order M0, M101, M102 within a stream seed. Several blocks run at the same time.
A pause because the Colab units are used up is not a stop: the run may go on later or on another GPU (2.4). The only valid reasons to
stop are time, hardware or a failed cell (2.10). The stop entry in `AMENDMENTS.md` (reason, date, blocks complete, "no outcome of
M101 or M102 opened") is written **before** any outcome is opened, and a run that was stopped and opened is not continued. Only
stream seeds complete for both are analysed; M0c is then restricted to the same stream seeds, and if it is incomplete for one of them, this is stated and M0c uses the rest. Every verdict of section 5 is then labelled "provisional" and cannot be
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

3.3 **Gates.** G1, G3 and the first part of G2 run in the notebook before the long run.
- **G1, gradient.** For each of the three checkpoints and on **every new machine**: 64 images of gaussian_noise, severity 5, entropy loss. The relative
  difference between the GPU gradient with the workaround and a 64-bit CPU gradient is at most 0.02 over all adapted parameters and at most 0.05 for each
  of the two first-layer tensors. Failure stops the notebook before any cell is computed on that machine.
- **G2, agreement with the healthy saved records of M0.** The reference cells are the saved cells made without the defect: Tent and EATA seeds 1-4, SAR
  seeds 0-4 (5,616 cells). *NOT_CLOSE*: B differs by more than 2 pp in more than 10% of the reference cells computed so far; otherwise *CLOSE*.
  Applied (a) to the first 24 cells of stream seed 1 (batch size 200 only) on every new machine; and (b) during the long run about every two minutes, from 300 reference cells
  on. NOT_CLOSE stops the run. Going on needs a dated amendment before it is done. At the end the full comparison is
  reported whatever its result: share equal, mean, median, 90% and 99% points and largest |difference in B|, sign changes, by adapter. CLOSE is a coarse check, not a proof of equality.
- **G3, runner.** (a) The draw hash of every condition computed equals the stored one. (b) A job of six cells that is killed and resumed gives the same cells and the same
  streams as an uninterrupted one, and B within 0.5 pp. (c) Clean accuracy of each checkpoint is within 0.5 pp of the table in 1.1, on every new machine.
  (d) The log contains no outcome. Failure of G3 stops the study until repaired.
- **G4, analysis code.** On the saved M0 records the analysis script gives the reference values of 4.2 and 4.4: counts equal,
  regret within 0.0001 pp, inclusion within 0.01 points. This gate may be passed after the grid has started, but before any record of
  M101 or M102 is opened (0.3). It also runs once from start to end on test input in which M101 and M102 are
  replaced by copies of M0s with B shuffled within stream seed, so that no code path is first used on real outcomes.

A stop by G1, G2 or G3 is followed by a dated amendment before the run goes on. The cells of the 24-cell test, the timing test and the
self-test are stored apart from the grid and are not reused in it.

3.4 **Decision: M0 is rerun completely.** The panel **M0c** is the full Colab rerun of M0, 6,480 cells. No saved cell enters it, so M0c, M101 and M102 come from the
same kind of environment. All comparisons between checkpoints use M0c. The saved panel as published (M0s) is used in G2, in 4.7 and as the source
of the reference values in section 5.
**M0c is a check of the original result and never counts as a replication.**

3.5 **Noise of the machine.** The 72 repeated cells of version 1 are dropped. Run-to-run noise on the NVIDIA GPU is therefore not measured, apart from the six
resumed cells of G3b; this is stated as a limitation. The comparison of M0c with M0s bounds it only together with the change of platform.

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

4.7 **The original panel rerun** (M0c against M0s): by adapter and stream seed, share of cells with identical B, mean and
largest |difference in B|, sign changes, largest difference in the update norm; then the full analysis 4.2-4.4 on both, side by side. Tent and EATA at stream
seed 0 (made under the defect) are shown apart from the other cells: their differences mix defect and platform, those of the others show the platform alone.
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
"original checkpoint, rerun".

5.5 **Transfer between source models** has no published grid result. The nearest values, 92.6% and 85.2% inclusion on 108 Tent
cells, come from another design and are quoted only for orientation. Wording fixed in advance, per adapter, from T1 inclusion, pooled over stream seeds,
of the 4 ordered pairs with target M101 or M102: "inclusion carried over between these checkpoints" if every pair is at least 87.0%; "did not carry over" if at least
one pair is below 80.0%; "carried over in part" otherwise. The number of false ADAPT and the sign of each gap are given next to it.
"Carried over" refers to inclusion only; a pair with 6 or more false ADAPT is named in the same sentence. The two pairs with target M0
are described with the same limits but do not enter the wording. If T0 itself is below 87.0% for a target, this is stated, since the loss
is then not due to the source model alone. (T0 on the saved records of M0: 90.7 / 89.8 / 91.0%.)

## 6. Reporting

6.1 **Reported whatever the result:** all verdicts of section 5 for M101, M102 and M0c, including contradictory, not replicated and
not testable; all values of 4.2, 4.4 and 4.5 per checkpoint and adapter; ranges over checkpoints; the comparison table 4.7; the
gates, the environments (2.4), bad cells, stops and amendments; and the prior knowledge listed in 0.2.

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

7.1 The run is started from `KBound_replication_colab.ipynb` with `colab_bundle.zip`, following `README_COLAB.md`. `analyze_replication.py` (`check`, `run`) is
still to be written (0.3) and runs under the interpreter of 4.1, not on Colab.

7.2 **Order.** On every new machine: file checksums, G1 with G3c, the 24-cell test, and the timing test and self-test if that kind of machine has not
passed them. Then the 15 jobs: stream seeds 0 to 4, within each M0, M101, M102. As many jobs run side by side as the timing test finds useful; results do not depend on that
number by design. Then the final comparison of M0 and the packing. Before opening records of M101 or M102: analysis script, G4, its hash (0.3).

7.3 **Expected time.** Not known in advance. The timing cell of the notebook measures it on the GPU obtained. The rate is no reason to change the design; a stop follows 2.11.

7.4 **Downloads.** Colab downloads CIFAR-10-C (Zenodo record 2535967) and CIFAR-10; every file must match the SHA-256 values of 2.6. The checkpoints are in the bundle.

## Answers to the sceptic (from the review of version 1)

Written for the plan on the Mac. Where an answer names 864 cells, 50 gate cells, `freeze` or hours, sections 0.3, 2, 3 and 7 above now apply.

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
