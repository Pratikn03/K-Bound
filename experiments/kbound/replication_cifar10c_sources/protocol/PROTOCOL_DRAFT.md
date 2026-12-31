# Replication of the CIFAR-10-C grid on independently trained source models: protocol (draft)

Written 27 December 2026. Status: DRAFT until frozen (statement 0.3). Paths are relative to the repository root.
pp = percentage points. "Cell" = one (adapter, stream seed, condition). B = adapted minus frozen accuracy.

## 0. Status, and what was already known

0.1 **No outcome of the new checkpoints exists on the full grid.** A search of the result folders on the date above found no
grid record for checkpoints 101 or 102.

0.2 **This is not a blind study.** Known when this was written:
- every published CIFAR-10-C result of the original checkpoint (the reference values of section 5);
- outcomes of checkpoints 101 and 102 on small panels: 36 hand-picked conditions each, Tent only
  (`task1_mixed_sign_records_checkpoint.json`; 21 and 22 of 36 cells helpful; also used for the paper's 92.6% and 85.2%
  inclusion and for the AETTA comparison), and a separate 108-run variance panel (`replication_summary.json`);
- the scout's 12 grid cells (adapter-cells), all on the original checkpoint.

The thresholds of section 5 were therefore set knowing the published values and knowing that Tent both helps and harms on
101 and 102. No full-grid quantity of 101 or 102 was known. The paper must call this a replication with criteria fixed in
advance, not a preregistered or prospective confirmation.

0.3 **Freezing.** After review this text is saved as `protocol/PROTOCOL.md`, and its SHA-256 goes into
`protocol/PROTOCOL.sha256`, before the first grid cell of any checkpoint is run. The runner refuses to start if the hash does
not match. Later changes go only into `protocol/AMENDMENTS.md`, with date, reason, and whether any grid outcome had been seen.
An analysis that is not in this file is labelled "added after the results".

## 1. Checkpoints

1.1 Three checkpoints, one architecture (ResNet-18, 10 classes, 3x3 first convolution, no max-pooling):

| Name | File | SHA-256 | Clean test accuracy | Role |
|---|---|---|---|---|
| M0 | `experiments/kbound/cifar/resnet18_cifar.pt` | `43333456a795bbe679966c14812f9964d8b3bf060d30ca2b3d5051cb8c9d7491` | 0.8737 | original, rerun (3.4) |
| M101 | `experiments/kbound/results/task1_independent_models_replication/resnet18_seed101.pt` | `71eca7b9f9a85687da98f39e46ed82af4ea741b70f25fcc865d50823f1d3d12b` | 0.8953 | replication |
| M102 | same folder, `resnet18_seed102.pt` | `6270962977da0097ed7fa73b6062ec86c2ef3b5680011d3b665902bf24a942b3` | 0.8956 | replication |

1.2 **No new model is trained, and no further checkpoint is added** after the grid has started. The two-epoch pilot file
`pilot_resnet18_seed101.pt` is not used.

1.3 **What "independent" means here.** M101 and M102 have their own initialisation and batch order (training seeds 101 and
102). They share the CIFAR-10 training images, the recipe and the 45,000/5,000 split with each other. M0 followed a different
recipe: M101 and M102 had 12 epochs on 45,000 images with Nesterov momentum and the best validation epoch; M0 most likely had
8 epochs on all 50,000 images without Nesterov and with the last epoch (inferred from its batch counter; no training log was
found). Differences between M0 and the other two therefore mix seed and recipe. Only M101 against M102 isolates the seed.

1.4 The runner checks the SHA-256 before loading and stops on a mismatch or a missing file. This matters because the
generator's own loader trains a new model when the file is missing.

## 2. What is run

2.1 **Grid.** For each checkpoint and each of Tent, EATA and SAR: all 2,160 cells = 6 corruption types (gaussian_noise,
defocus_blur, fog, contrast, pixelate, jpeg_compression) x severities 1 and 5 x batch 200, 16, 8 x iid, imbalanced,
single_class x mild (10 passes, learning rate 1e-3), aggressive (50 passes, 2.5e-3) x 2 replicates x stream seeds 0-4.
Total 3 x 3 x 2,160 = 19,440 cells. Evaluation pool 2,000 images, evaluation chunk 512, SAR at the shared learning rate with
no frozen block.

2.2 **Generator.** `docs/research/kbound/scripts/cifar_tent_mps_v2.py`, SHA-256
`485b73fe1e79836c24c2a30f6cd6336e846037afa265f8657c0f92ecd0f72a2b`, imported and not edited. The runner calls its functions
(`set_global_seed`, `build_stream_and_eval`, `acc_on`, `TTA_METHODS`, `evidence_vector`) in the order of `run_cifar_benchmark`.

2.3 **One declared deviation: the gradient workaround.** Under torch 2.5.1 on the Apple GPU the gradient of the first
BatchNorm layer is wrong when its input needs no gradient, as is the case for all three adapters. Before each adapter call the
runner passes fresh copies of the stream batches with `requires_grad=True` (`b.detach().requires_grad_(True)`). This changes no
input value, parameter set, loss, step count or learning rate. It is applied to every cell of every checkpoint.

2.4 **Software and hardware.** One machine (Apple M5, 16 GB), Apple GPU, Python 3.12.13, torch 2.5.1, torchvision 0.20.1,
numpy 2.4.6, `OMP_NUM_THREADS=2`. No CPU fallback. Any version change after the first grid cell means all three checkpoints are
restarted in new folders. A newer torch is not used because it was not tested here, whereas the workaround was.

2.5 **Streams.** For a stream seed S, one numpy generator runs through all conditions in order, after one draw from the clean
test set. The draws depend only on S and the labels. The same S therefore gives the same streams and evaluation images for all
checkpoints and adapters: comparisons between checkpoints are paired.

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

2.9 **Blinding.** The runner's log shows counts, times and errors, and never B, accuracy or regret. No outcome of the grid is
opened before all 15 blocks are complete, or before the run is declared stopped under 2.11.

2.10 **Bad cells.** A cell that raises an error is retried once; a second failure stops the run for repair. A cell with a
non-finite feature is retried once and then kept as recorded: it is left out of every fit and calibration set, gets ABSTAIN,
counts as not included, and stays in the regret of all rules. The number of such cells is reported.

2.11 **If the run cannot be completed.** The order of section 7 makes each stream seed one block for all three checkpoints.
If the run is stopped for time or hardware reasons, only stream seeds complete for all three checkpoints are analysed. The
reason, the date and the number of seeds are reported, and every verdict of section 5 is labelled "provisional" and cannot be
better than "partly replicated". With fewer than two complete stream seeds no verdict is given.

## 3. The reproduction check and what follows from it

3.1 **Findings of the scout** (12 cells, M0, torch 2.5.1 on the Apple GPU):
- Unmodified code: SAR was not reproduced (B off by 0.1 to 59.5 pp; update norms about 30 to 180 times too large). Tent and
  EATA were close but not exact (0 to 2.05 pp; 1 of 8 cells exact).
- With the workaround (9 of the 12 cells): the three SAR cells and the Tent and EATA cells of stream seed 3 gave the saved B
  exactly. The four Tent and EATA cells of stream seed 0 differed by 0 to 0.3 pp.
- Repeated runs were not always identical (one Tent cell: -3.95 pp once, -1.90 pp twice, unmodified code).
- The most sensitive cells (batch 200, aggressive) were not rechecked with the workaround.

3.2 **The saved M0 panel is a mixture**: Tent and EATA seed 0 from torch 2.5.1 (432 cells each, with the defect), seeds 1-4
from 2.12.0, SAR from 2.9.0.

3.3 **Gates before the grid.** They use M0 only, except the clean-accuracy check in G3.
- **G1, gradient.** For two streams (defocus_blur|s1|tiny|single_class|aggressive|r0 and
  gaussian_noise|s5|large_iid|iid|mild|r0, seed 0), first batch, entropy loss: the relative difference between the GPU gradient
  with the workaround and the CPU gradient is below 0.01 over all parameters and below 0.05 for each of the two first-layer
  tensors. Failure stops the study.
- **G2, sensitive cells.** Twelve cells, all batch 200 and aggressive, each with Tent, EATA and SAR:
  contrast|s5|imbalanced|r0 (seed 1), gaussian_noise|s5|iid|r0 (seed 2), fog|s1|single_class|r1 (seed 3),
  jpeg_compression|s1|imbalanced|r1 (seed 4). "Close" = |difference in B| at most 0.5 pp for each SAR cell and 2 pp for each
  Tent or EATA cell. The study stops if any cell differs by more than 5 pp, or changes sign with both values beyond 1 pp.
  Anything between is reported and the run goes on, because the correctness of the gradient (G1), not agreement with older
  software, is the requirement, and M0 is rerun anyway.
- **G3, runner.** (a) For seed 0, the index hashes of the first 40 conditions agree between direct construction and the
  dummy-pixel replay. (b) A run of four conditions that is killed after two and resumed gives the same index hashes and the same
  set of cells as an uninterrupted one. (c) Clean accuracy of each checkpoint is within 0.1 pp of the table in 1.1.
- **G4, analysis code.** On the saved M0 records the analysis script gives the reference values of 4.2 and 4.4.

A stop is followed by a dated amendment before any grid cell of M101 or M102 is run. Gate cells are stored in `gates/` and are
not reused in the grid.

3.4 **Decision: M0 is rerun on the full grid too.** The saved records are not reproduced by the unmodified code on this
machine, they mix three software versions, and one of these has the defect. All comparisons between checkpoints use the rerun
(called M0r), so that software and hardware are the same. The saved panel (M0s) is used only in 4.7 and as the source of the
reference values in section 5. **M0r is a reproduction of the original result and never counts as a replication.**

3.5 **Noise of the machine.** After the grid, 12 conditions of stream seed 0 (the first two per corruption type in SHA-256 order
of the condition string) are run once more for all adapters and checkpoints (108 cells). Reported: share identical, mean and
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
cells with B <= 0; regret of KGA, always adapt, always freeze and the point rule; both gaps; ADAPT/FREEZE/ABSTAIN counts; false
ADAPT and false FREEZE; pooled inclusion and inclusion by type; mean radius; false ADAPT of the point rule; and the regret of the
four simple gates of `revision_r4_rule_comparison/rule_comparison.py` (confidence, entropy, drift/KL, ATC-style).
Gate G4 reference, saved M0 records under this software (KGA regret pp; ADAPT/FREEZE/ABSTAIN; inclusion): Tent 0.1804;
1094/333/733; 90.42%. EATA 0.1600; 1208/120/832; 90.42%. SAR 0.1682; 1427/0/733; 89.72%.

4.3 **Uncertainty within a checkpoint.** Clusters are the six corruption types. For each gap: the mean of the six type means, a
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

Each with regret, gaps, counts, false ADAPT, the point rule, and inclusion pooled and by type.

4.5 **Transfer between source models.** Only setting A. The scored cells are all 2,160 cells of the target. In every design the
development cells come from **another stream seed**, S' = (S + 1) mod 5 when seed S is scored (modulo the number of complete seeds
under 2.11), so that no development cell shares its stream or its evaluation draw with a scored cell. The underlying 10,000 test
images and the conditions are still shared.
- **T1, ordered pairs (main transfer design).** For each of the 6 ordered pairs A -> C: fit and calibrate on the 432 cells of A,
  seed S'. Groups (condition without the replicate tag) are ordered by `kga.crossfit._stable_order` with salt
  `transfer:<adapter>|<A>|seed=<S'>`; the first 30% (rounded up; 65 of 216) calibrate, the rest fit. Score C, seed S.
- **T2, ordered pairs, type also absent.** As T1, but for each scored type all cells of that type are removed from A first
  (54 of 180 groups calibrate).
- **T3, leave one checkpoint out.** For each target C: pool seed S' of the other two checkpoints and split by group as in T1, a
  group staying together across the two checkpoints (salt `loco:<adapter>|<C>|seed=<S'>`).
- **T4, leave one checkpoint out, radius across checkpoints.** For each target C with other checkpoints A and D: residuals of the
  model fitted on A and evaluated on D, and of the model fitted on D and evaluated on A, are pooled for the radius; the final
  predictor is fitted on A and D together. This has no exact finite-sample guarantee.
- **T0, reference.** Development cells from C itself, seed S', split as in T1: what the change of stream seed alone costs.

Reported for each design, target (and pair) and adapter: everything in 4.2 except the simple gates, plus the mean signed prediction
error, and inclusion minus that of T0 on the same target.

4.6 **Across checkpoints.** For every quantity: the values of M0r, M101 and M102, and the range (smallest to largest), once over all
three and once over M101 and M102. **No confidence interval, standard error or test across checkpoints is given: three checkpoints
do not support one, and pooling their 6,480 cells per adapter as independent observations is not allowed.** Paired description for
each pair of checkpoints: correlation of B over cells, share of cells with the same sign of B, mean difference in B by type.

4.7 **Reproduction of the original panel** (M0r against M0s): by adapter and stream seed, share of cells with identical B, mean and
largest |difference in B|, sign changes, largest difference in the update norm; then the full analysis 4.2-4.4 on both, side by side.
Tent and EATA seed 0 is shown separately because of the defect. If M0r gives another sign of a gap, another resolved/unresolved
status, or another verdict under section 5 than M0s, the paper reports it in the main text and names the records concerned. This
protocol does not decide whether the published panel is replaced; that is left to the authors, and both versions are kept.

4.8 **Sensitivity, without influence on any verdict.** The primary analysis under 100 other fold assignments (method of
`revision_r5_paper_support/s5_fold_assignment_sensitivity.py`), as ranges of regret, gaps, false ADAPT and inclusion.

## 5. Replication criteria

5.1 The criteria are applied to M101 and M102, per adapter, on the point values from 4.2 and 4.4. Reference = published value of the
original checkpoint. "Size kept" = the gap is between half and twice the reference, with the same sign.

| | Headline result | Reference (Tent / EATA / SAR) | Replicated | Partly replicated | Not replicated |
|---|---|---|---|---|---|
| H1 | KGA has lower regret than always freeze | gap +12.21 / +12.97 / +13.88 pp, all resolved | gap > 0, resolved, size kept | gap > 0, but unresolved or size not kept | gap <= 0 |
| H2 | Tent: lower regret than always adapt | gap +0.62 pp, resolved | gap > 0, resolved, size kept (0.31-1.24) | gap > 0 otherwise | gap <= 0 |
| H3 | EATA: lower regret than always adapt, not resolved | gap +0.17 pp, unresolved | gap > 0, size kept (0.08-0.33), whether or not resolved | gap > 0 otherwise | gap <= 0 |
| H4 | SAR: higher regret than always adapt | gap -0.13 pp, resolved | gap < 0, resolved, size kept (-0.27 to -0.07) | gap < 0 otherwise | gap >= 0 |
| H5 | KGA makes almost no false ADAPT | 0 / 0 / 1 of 2,160 | at most 5 | 6 to 21 | 22 or more (over 1%) |
| H6 | The point rule has lower regret than KGA but many more false ADAPT | false ADAPT 88 / 70 / 142; regret 0.04 / 0.03 / 0.03 against 0.18 / 0.16 / 0.17 pp | lower regret and at least 10 times as many false ADAPT as KGA (KGA's count taken as at least 1), count within half to twice the reference | lower regret and more false ADAPT, otherwise | regret not lower, or false ADAPT not more |
| H7 | Inclusion near 90% when the types are represented | 90.5 / 90.6 / 89.5% | 87.0 to 93.0% | 84.0 to 96.0% otherwise | outside 84.0 to 96.0% |
| H8 | Inclusion far below 90% on an unseen type (U1) | 60.7 / 54.4 / 50.5% | 45.0 to 70.0% | below 80.0% otherwise (including below 45.0%) | 80.0% or more |
| H9 | A radius from held-out types (U3) restores pooled inclusion without false ADAPT | 88.1 / 88.1 / 91.7%; 0 / 0 / 0 | at least 84.0% and at most 5 false ADAPT | at least 80.0% and at least 10 points above U1, otherwise | otherwise |
| H10 | Regret under U3 against always adapt | gap +0.22 / -0.53 / -1.31 pp | same sign, size kept | same sign, size not kept | other sign or zero |
| H11 | KGA has lower regret than each of the four simple gates | closest gate 0.35 / 0.20 / 0.38 pp | lower than all four | lower than two or three | lower than none or one |

5.2 **Exposure.** H5 and H6 are "not testable" for a checkpoint and adapter with fewer than 50 cells with B <= 0 (reference 721 / 559 /
224). "Not testable" is not a success.

5.3 **Verdict over checkpoints**, per result and adapter: *replicated* if M101 and M102 both meet "replicated"; *not replicated* if both
are "not replicated"; *contradictory* if one is "replicated" and the other "not replicated"; *partly replicated* in all other cases.
If one checkpoint is "not testable" the verdict rests on the other and says so. A result stated for all three adapters (H1, H5-H9,
H11) is called replicated without qualification only if it is replicated for all three; otherwise the adapters are listed. There
is no overall score.

5.4 H1-H4, H5, H7 and H8 are the main results; H6 and H9-H11 are secondary. The verdicts are descriptive: the thresholds are judgments
about "rough size", not tests, and are not adjusted for their number. M0r is judged by the same table, under the heading
"reproduction".

5.5 **Transfer between source models** has no published grid result. The nearest values, 92.6% and 85.2% inclusion on 108 Tent
cells, come from another design and are quoted only for orientation. Wording fixed in advance, per adapter, from T1 pooled inclusion
over the 6 ordered pairs: "carried over between these checkpoints" if every pair is at least 87.0%; "did not carry over" if at least
one pair is below 80.0%; "carried over in part" otherwise. The number of false ADAPT and the sign of each gap are given next to it.
If T0 itself is below 87.0% for a target, this is stated, since the loss is then not due to the source model alone.

## 6. Reporting

6.1 **Reported whatever the result:** all verdicts of section 5 for M101, M102 and M0r, including contradictory, not replicated and
not testable; all values of 4.2, 4.4 and 4.5 per checkpoint and adapter; ranges over checkpoints; the reproduction table 4.7; the
gates, the machine noise, bad cells, stops and amendments; and the prior knowledge listed in 0.2.

6.2 **If a main result is not replicated or contradictory,** the abstract, the results section and the limitations say so in the same
sentence or paragraph that states the original result, and the original claim is restricted to the original checkpoint. It is not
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

7.1 Two scripts are to be written to this protocol and reviewed before freezing: `run_replication.py` (`gate`, `grid`, `export`,
`repeat`) and `analyze_replication.py` (`check`, `run`). Neither exists at the time of writing. `GRID_PYTHON` is the interpreter of 2.4 and `ANALYSIS_PYTHON`
that of 4.1. From the repository root:

    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
    STUDY=experiments/kbound/replication_cifar10c_sources
    DATA=experiments/kbound/cifar
    NEW=experiments/kbound/results/task1_independent_models_replication
    M0=$DATA/resnet18_cifar.pt; M101=$NEW/resnet18_seed101.pt; M102=$NEW/resnet18_seed102.pt

    # step 1: gates (statement 3.3)
    "$ANALYSIS_PYTHON" $STUDY/analyze_replication.py check --saved experiments/kbound/results/reconciled_panels_v1/source/cifar10c --out $STUDY/gates
    "$GRID_PYTHON" $STUDY/run_replication.py gate --data-root $DATA --ckpt M0=$M0 --ckpt M101=$M101 --ckpt M102=$M102 --out $STUDY/gates

    # step 2: grid, 15 blocks; the same loop resumes after an interruption
    for S in 0 1 2 3 4; do
      for C in M101=$M101 M102=$M102 M0=$M0; do
        caffeinate -i "$GRID_PYTHON" $STUDY/run_replication.py grid --data-root $DATA --ckpt $C --seed $S --methods tent eata sar --protocol $STUDY/protocol/PROTOCOL.md --out $STUDY/records || break 2
      done
    done

    # step 3: repeats (3.5) and export
    "$GRID_PYTHON" $STUDY/run_replication.py repeat --data-root $DATA --ckpt M0=$M0 --ckpt M101=$M101 --ckpt M102=$M102 --out $STUDY/repeats
    "$GRID_PYTHON" $STUDY/run_replication.py export --records $STUDY/records

    # step 4: analysis
    "$ANALYSIS_PYTHON" $STUDY/analyze_replication.py run --records $STUDY/records --saved experiments/kbound/results/reconciled_panels_v1/source/cifar10c --repeats $STUDY/repeats --out $STUDY/results

7.2 **Order.** Freeze the protocol; gates; grid by stream seed (within a seed M101, M102, M0); repeats; export; analysis. One GPU
process of this study at a time.

7.3 **Expected time**, from the scout's timings on a shared GPU (12.4, 13.9 and 21.5 s per Tent, EATA and SAR cell, evaluation included;
two of the six batch-by-strength combinations were estimated, not measured):

| Step | Time |
|---|---|
| Gates | about 0.5 h |
| One block (one checkpoint, one stream seed, 1,296 cells) | about 5.7 h |
| One stream seed, three checkpoints | about 17 h |
| One checkpoint, full grid | about 29 h |
| **Grid, three checkpoints** | **about 86 h** |
| Repeats (108 cells) | about 0.5 h |
| Analysis | 1 to 2 h (rough guess) |
| **Total** | **about 88 h of machine time** |

The recorded times of the original runs (4.6 to 5.5 h per stream seed) would give 69 to 83 h for the grid. The time cost of the
workaround was not measured separately, and the batch-8 aggressive cells took 2.5 to 6 times longer in the scout's rerun with it; plan for
70 to 110 h. The first block shows the true rate. The rate alone is no reason to change the design; a stop follows 2.11.
