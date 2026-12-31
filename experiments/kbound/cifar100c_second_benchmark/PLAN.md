# Plan: a second benchmark, CIFAR-100-C, and the closest published methods on it

**Date: 28 December 2026.** Written before any code of this run existed and before any CIFAR-100-C cell was computed in this project (no record of one was found).
Later changes are added at the end as dated entries that say which results had been seen. `METHODS.md` defines the published methods. `SCOUT.md` holds the facts this plan rests on.

**To be filled in before the first cell is computed. The code zip is built after that, because it contains this file.**

> Second architecture: **confirmed by the authors on 28 December 2026** (reported to the writer of this plan by the coordinator)
>
> Part C: not confirmed by the authors on 28 December 2026: not carried out

If the line on Part C is still not filled in when the first cell is computed, it counts as "not confirmed".

**Design in one line:** the main grid on all 15 corruption types (without one setting that cannot be built with 100 classes), five stream seeds, two source models of different architecture; about 37 GPU hours in eight parts that can be run one after the other. Computing time was not a reason to cut anything.

## 0. What must be said openly

1. **This is not a blind test.** All results on CIFAR-10-C were known when this was written: the main grid, two more source models, the 15-type grid, and the comparison with published estimators.
2. **The authors chose the benchmark, and the choice favours the method.** They took CIFAR-100-C because the same kind of shift, synthetic corruptions of small images, had given the gate its clearest results before. The paper must say this where it reports the results.
3. The plan is dated but not registered in public.
4. All cells, candidates, types and rules named here are reported whatever they show. Nothing is tuned on the results of this run.

**What the run answers** (third reviewer): comment 2, unseen corruption types (in part, see A7); comment 3, value of the gate over simpler rules; comment 4, new source models and a new benchmark; comment 5, TTA/ALine, MORPHEUS, AETTA, POEM.

**Words.** *Gate*: the paper's empirical gate (KGA). *Candidate*: Tent, EATA or SAR. *Condition*: type, severity, batch size, class mix, strength, repeat, within a stream seed. *Cell*: condition and candidate. *Pool*: the 2,000 scored images. `B`: accuracy of the adapted
minus the frozen model on the pool. *Regret*: distance to the better of the two models, in percentage points (points). *False ADAPT*: ADAPT with `B <= 0`. *Radius*: half the width of the gate's interval. *Inclusion*: share of cells whose `B` lies in the interval. *Condition group*: a condition without its repeat number. *Run part*: R0 to R7 and R5x, a piece of the computing work (A3); not to be mixed up with Parts A, B, C of the analysis.

---

# PART A. The second benchmark

## A1. Source models

| | Model 1 | Model 2 |
|---|---|---|
| Name in all files | `resnet18_s201` | `vgg16bn_s202` |
| Network | the generator's `make_cifar_resnet(100)`: ResNet-18, 3x3 first convolution, no max-pooling | VGG-16 with batch normalization |
| Training seed | 201 | 202 |
| Numbers trained / adapted | 11.22 million / 9,600 | 14.77 million / 8,448 |

**Why VGG-16 with batch normalization** (our choice). It is another family: no residual connections. It has 13 batch-normalization layers (ResNet-18: 20), so the three adapters work unchanged. It has no dropout, no group or layer normalization.
torchvision builds its 13 convolution layers. The generator cannot build it, so it needs a small model file of our own with a test. That file fixes:
- the convolution part is `torchvision.models.vgg16_bn(weights=None).features`, unchanged, cut into five pieces after each max-pooling: `stem` (64 channels), `layer1` (128), `layer2` (256), `layer3` (512), `layer4` (512). A 32 x 32 image leaves it as 512 numbers;
- the three-layer classifier of torchvision, which has dropout, is replaced by one linear layer `fc` from 512 to 100;
- the names `layer1` to `layer4` and `fc` are those of ResNet-18. AETTA puts its dropout after `layer1` to `layer4`, and the embeddings are taken in front of `fc`. So the same code serves both models. The generator's option to freeze `layer4` is off, as in the main grid.

**Training recipe, the same for both models, fixed now:**

| Item | Value |
|---|---|
| Images | 45,000 of the 50,000 CIFAR-100 training images, 100 fine classes. The other 5,000, 50 per class, are never trained on |
| Split | for each class in order, `numpy.random.default_rng(42)`, one generator for all classes: permute its 500 image numbers, the first 50 are held out. Same split for both models |
| Epochs, batch | 100 epochs, 256 images, the last smaller batch is used: 176 steps per epoch, 17,600 in all |
| Optimizer | SGD, Nesterov, weight decay 5e-4 on all parameters; momentum 0.9 is given, but see the next line |
| Learning rate | `OneCycleLR` with maximum 0.1, 17,600 steps, all other settings at the PyTorch defaults: the rate rises from 0.004 to 0.1 over the first 30% of the steps and then falls to 4e-7. With these defaults the momentum also moves, from 0.95 to 0.85 and back. The earlier models of the project were trained with the same scheduler |
| Loss | cross-entropy, no label smoothing |
| Augmentation | **for each image separately**: random crop from 4 pixels of zero padding, horizontal flip with probability 0.5 |
| Normalization | the generator's numbers (those of CIFAR-10), because the generator uses them at test time |
| Precision | 32-bit, deterministic algorithms, TF32 off |
| Seed | set for Python, NumPy and PyTorch before the model is created |
| Model that is kept | the last epoch. No choice among epochs |

This is the project's earlier recipe with two changes: 100 epochs instead of 12, and augmentation for each image instead of one crop and flip for a whole batch. Reason: a source model that is not weak for a trivial reason. The clean accuracy of this recipe on CIFAR-100 is not known.

**Details that decide the model, fixed now:**
- All images stay on the GPU as whole numbers (0 to 255). There are no loader processes.
- The order of the images, the crop and the flip come from **one** torch generator, seeded with the training seed. A new order is drawn for every epoch.
- Order of the steps for a batch: divide by 255, crop with zero padding, flip, then normalize. So the padding is black before normalization, as in the project's earlier recipe.
- If training is interrupted, it starts again from epoch 1 with the same seed. No half-trained model is kept. The log names the number of the attempt.
- The weights are kept at epochs 5, 10, ..., 95 as well. Together with the last epoch these are **20 training checkpoints for each source model**. They serve ALine only (`METHODS.md`, 1.2). They are never a choice for the source model.
- The model file and the checkpoints are copied to Drive, and the hash is compared there, before the first cell. After that the model is never trained again.

**What is checked.** Every loss is finite. One stop: **accuracy on the 5,000 held-out training images below 50%** is treated as a fault of the training code. The run then stops. Only a fault in the code may then be repaired, with a dated entry. The numbers of the recipe table stay as they are.
Accuracy on the 10,000 clean test images is computed only after the model file and its SHA-256 have been written. It is **reported**. Neither number is a target, and nothing is tuned to reach it. Both models are trained before the first cell.

**Source pass, once for each model, right after training (part of R0).** The source model predicts the 5,000 held-out images, the 10,000 clean test images and all 10,000 images of each of the 30 types and severities, in evaluation mode. The 19 other checkpoints do the same; only their predicted classes are kept. No result is printed except the clean accuracy of the source model.

**Labeled source data.** Every method that needs labeled or unlabeled clean source data gets the 5,000 held-out training images. None of them is the clean version of a scored image.

## A2. The grid

| Factor | Main CIFAR-10-C grid | This run |
|---|---|---|
| Corruption types | 6 | **15**, all standard types |
| Severities | 1, 5 | 1, 5 |
| Batch sizes | 200, 16, 8 (four batches) | the same |
| Class mix of the stream | iid, imbalanced, single class | the same, **but not batch 200 with "imbalanced"** |
| Strengths | mild (10 passes, learning rate 0.001), aggressive (50 passes, 0.0025) | the same |
| Repeats | 2 | 2 |
| Stream seeds | 5 | 5 (0 to 4) for model 1; 3 (0, 1, 2), then 2 more (3, 4), for model 2 |
| Pool | 2,000 images, 200 per class | 2,000 images, **20 per class** |
| Conditions per stream seed | 432 | **960** = 15 x 2 x 8 x 2 x 2 |

| Cells | Tent, EATA, SAR | POEM, one pass (full loss) |
|---|---|---|
| Model 1, five stream seeds | **14,400** | 4,800 |
| Model 2, stream seeds 0, 1, 2 | **8,640** | 2,880 |
| Model 2, stream seeds 3, 4 | 5,760 | 1,920 |
| **Together** | **28,800** | **9,600** |

POEM with the basic loss is run as a check in the conditions with batch 200 only: 240 more cells per stream seed and model (B4).

The types, in this order: gaussian_noise, shot_noise, impulse_noise, defocus_blur, glass_blur, motion_blur, zoom_blur, snow, frost, fog, brightness, contrast, elastic_transform, pixelate, jpeg_compression.

**What was left out, and why.** One thing only: **batch 200 with "imbalanced"** (120 of 1,080 conditions per stream seed). It cannot be built with 100 classes. The stream would need 680 images of the main class, but only 80 are left outside the pool. The generator then makes a stream with 10% of the
main class instead of 85%. That is nearly the iid stream, and the name would be wrong.

**What is kept but means something else than on CIFAR-10-C** (the paper must say so):
- *Batch 200 with "single class"* shows 80 different images about ten times each.
- *"iid" streams of 8 or 16 images per batch* no longer contain all classes.
- *The pool* has 20 images per class.

**Not tuned here.** The adaptation settings are those of the main grid. For EATA and SAR no published CIFAR-100 setting was found in their own papers, so we do not claim to use one.

**Generator.** `cifar_tent_mps_v2.py`, unchanged, SHA-256 `485b73fe1e79836c24c2a30f6cd6336e846037afa265f8657c0f92ecd0f72a2b`. Stream batches are marked as requiring a gradient, as in all earlier Colab runs.

**Random draws.** For stream seed `S`: `set_global_seed(S)`, then one `default_rng(S)` runs through **all 1,080 conditions of the full design** (15 types, severities 1 and 5, 3 batch sizes, 3 class mixes, 2 strengths, 2 repeats, in this order of nesting), after the generator's one first draw from the clean test set.
The 120 conditions that are left out are drawn on stand-in images and skipped. So the draws do not depend on what is run, and parts can be added later. Both models get the same draws. The hashes of the draws are written at the first start and compared at every later one.

## A3. The run parts, in order of importance

The names are labels. **The order of the work is the order of this table.** R4 and R8 of the draft no longer exist: AETTA is now computed inside R1, R2 and R7.

| Run part | What | Cells or models | Useful alone because |
|---|---|---|---|
| **R0** | data, checksums, training of both models, source pass, checks of section D, timing test | - | needed by all others |
| **R1** | model 1, full grid, stream seeds 0 to 4, one seed after the other; POEM one pass and **AETTA** included | 14,400 + 4,800 (POEM) + 1,200 (POEM, basic loss) | evidence for comments 2 (in part) and 3, the new benchmark of comment 4, and all four methods of comment 5 |
| **R5** | long streams, model 1, five stream seeds, learning rate 0.001, batches of 16 | 155 streams x 6 runs | POEM near its own setting; MORPHEUS closer to its own |
| **R3** | clean-stream runs for ALine, both models, five stream seeds | 960 | check form of ALine (B2) |
| **R2** | model 2, full grid, stream seeds 0, 1, 2; POEM and **AETTA** included | 8,640 + 2,880 + 720 | the second architecture (comment 4) |
| **R5x** | long streams, model 1: the five other published learning rates; batches of 4 for stream seed 0 | 155 streams x 25 runs, 31 streams x 6 runs | shows whether a weak POEM row comes from the rate; ALine closer to its own setting |
| **R6** | POEM-style with replay, model 1, five stream seeds | 4,800 | POEM with the budget of the others |
| **R7** | model 2, full grid, stream seeds 3, 4; POEM and **AETTA** included | 5,760 + 1,920 + 480 | makes model 2 complete |

- **All parts are planned to be run.** The setting `PARTS` in the notebook chooses which parts a session works on; the default is all, in this order. R0 always runs. A part whose input is missing (R7 needs R2) waits and says so.
- One *job* is one model and one stream seed. A job is made of 30 *blocks* (one type and severity, 32 conditions). A block is saved as a whole, about every five minutes. **A session may end at any time**: "Run all" goes on with the first block that is not finished.
- **Only complete jobs and complete extra parts are analysed.** A part or stream seed that was not run is named as not run, with the reason. **A table that compares methods uses only stream seeds that are complete for every method in it.**
- **Reading in stages is allowed, under one rule.** Before any score is opened, a dated entry in section G lists the parts that are finished and the parts that will still be run. Those are then run and reported whatever the first stage showed. The grid of a source model is read once: that of model 1 after R1, that of model 2 only after R7, or after an entry that says R7 will not be run. **If an entry says that R7 will not be run, it is not run later.** The extra parts only add rows; they change no verdict.
- **Joint analyses of both models** (transfer between the models, set `H66`) are computed once, at the reading of model 2. The number of stream seeds `n` is fixed by the entry in section G. They are not computed at the reading of model 1.

## A4. What is stored

For every condition: image numbers of pool and stream, labels of the pool. For every condition and model: predicted class, largest softmax value and entropy of each of the 2,000 pool images, for the frozen and for each adapted model. For every cell: both accuracies, the 11 features, the logits of the adapted model as 16-bit floats
and its normalization weights. For the frozen model: logits and embeddings of all 10,000 images of each type and severity. For the training checkpoints: predicted classes of the same images. Both source models have the same format. Names, shapes and types: section F.

| File | Holds | Size, calculated, before compression |
|---|---|---|
| `kbound_cifar100c_results.zip` | the small results zip: records, features, estimates, reports, logs | about 0.12 GB; perhaps 20 to 30 MB as a zip (the earlier records shrank to about a sixth) |
| `kbound_cifar100c_predictions_<model>.zip`, two files | source model, predicted classes, confidences, entropies, image numbers | about 0.9 GB for model 1, 0.7 GB for model 2 |
| folder `outputs_large/`, not zipped | logits of the adapted models | 11.5 GB together |
| folder `frozen_large/`, not zipped | logits and embeddings of the frozen models | 0.8 GB together |
| folder `weights/`, not zipped | adapted normalization weights | 1.4 GB together |
| `models/`: the two source models and their checkpoints | weights | 2.1 GB together |

**The analysis needs the first two kinds only: three files, about 1.7 GB.** The others stay on Drive. Logits are written once and are never zipped, replaced or deleted. No analysis needs them.

**Space on Drive.** Everything together, with the CIFAR-100-C archive (2.9 GB), is about 22 GB. Files that are replaced or deleted may still count, because Google Drive can keep them in its trash (not tested). So the notebook asks for **35 GB free**. With less, it asks for the setting `SAVE_LOGITS = False`. Then the logits are not kept, the rest is about 11 GB, and **15 GB free** are enough.
Nothing in this plan is lost: all estimates are computed before a block counts as finished, and the logits can be rebuilt from `weights/`. The setting is fixed at the first start and named in the manifest.
The free space is measured again before every run part. If less than 5 GB is left, the program stops cleanly and says: "Empty the trash of Google Drive, then choose Run all again."

## A5. The gate on these cells

Per model, candidate and stream seed: `kga.crossfit.controlled_grid_crossfit`, unchanged, alpha 0.10, 5 folds, gradient boosting (250 trees, depth 2, rate 0.05, subsample 0.8, `random_state` 0), sample names `<candidate>|seed=<S>|condition=<condition>`. With 960 cells a fold scores 192, fits on 537 and calibrates on 231 (main CIFAR-10-C grid: 432 cells per stream seed). The gate therefore has about twice the labeled cells it had there. The paper must say so.
ADAPT if prediction minus radius is above 0; FREEZE if prediction plus radius is below 0; else ABSTAIN, which keeps the frozen model. The **point rule** is ADAPT if the prediction is above 0.

**The folds are drawn by single cells.** So the repeat of a scored condition (same type, severity, batch size, class mix and strength) may be among the fitting or calibration cells. The scored type nearly always is. This is the design of the main grid. A sensitivity row removes the repeats:
**"D1 by group"** is the same cross-fit with whole condition groups. The groups of a stream seed (named `<candidate>|seed=<S>|group=<type>|<severity>|<batch>|<mix>|<strength>`) are ordered by `kga.crossfit._stable_order` with salt `score-fold-group` and dealt to 5 folds in turn. Of the other groups, ordered with salt `calibration-fold-group:<fold>`, the first 30% (rounded up) calibrate and the rest fit. Regressor and radius are the same.

**The gate is fitted on cells of this benchmark.** No gate from CIFAR-10-C is applied. Entropy features are not divided by the logarithm of the number of classes, so such a transfer would not be meaningful.

**Counting.** Benefits and regrets in whole images of 2,000. A cell with a feature that is not finite is tried once more, then left out of all fits; it gets ABSTAIN, counts as not included, and stays in all regrets.
Such cells are removed **before** `controlled_grid_crossfit` is called, as in `analyze_replication.py`, because that function abstains on the whole stream seed if one feature is not finite. For scheme (b) of B1 they calibrate nothing and are scored by the fold given by their position modulo 5, as in `kga_folds` of `analyze_baselines.py`. The analysis stops if the status of a cross-fit is not "ok".

**Versions.** The analysis runs with Python 3.11, NumPy 2.3.5, SciPy 1.17.1 and scikit-learn 1.9.0 and refuses other versions. Rows are in the order: stream seed, then grid order. Before results are opened, section G gets the SHA-256 of the analysis script and of every file of the repository that it imports: `kga/*.py`, `rule_comparison.py`, `s7_unseen_type_designs.py`, `e1_coverage_factorial.py`, `analyze_replication.py`, `pub_scores.py`, and any other.

**Intervals.** The unit is the corruption type (15). For every difference: percentile bootstrap over types, 95%, 20,000 draws, seed 20261228 + 10 x (0 Tent, 1 EATA, 2 SAR), the same seed for all rules; and the t interval with 14 degrees of freedom. **"Resolved" means that both exclude zero.** Intervals are pointwise and not adjusted for their number. They are conditional on
the source model. The two models are never pooled, and no interval over models is given.

**Main tables** are those of model 1. Model 2 is judged by the same rules, separately, and its verdicts count as much (A6). **A verdict from fewer than five complete stream seeds is marked "provisional" and is at most "partly replicated". With fewer than two complete stream seeds there is no verdict.**

## A6. Replication on a second benchmark: H1 to H11 (comment 4)

The eleven results of the earlier replication protocol, with the CIFAR-10-C values as references (Tent / EATA / SAR). *Gap* = regret of the other rule minus regret of the gate; positive favours the gate.

**How the limits were restated, before any result:**
- "Resolved" now asks for both intervals (earlier: the bootstrap only). This is stricter.
- "Size kept" is now one third to three times the reference (earlier: half to twice), because another benchmark changes the size of benefits. This is **looser**.
- Counts of false ADAPT became shares of cells. 5 of 2,160 is 0.23%; it was rounded up to 0.25%, which allows 12 instead of 11 cells of 4,800. This is slightly **looser**. 22 of 2,160 became 1%.
- H8: **looser**, see the note below the table.
- H9, H10 and H11 have the old limits, except for the shares and "size kept".
- **The verdict under the old limits is printed next to the new one, for all eleven results** (half to twice; 11 of 4,800 cells; 70 and 80% for H8; "resolved" by the bootstrap only).

| | Result | Reference | Already known, 15-type CIFAR-10-C grid | Replicated | Partly | Not replicated |
|---|---|---|---|---|---|---|
| H1 | lower regret than always freeze | +12.21 / +12.97 / +13.88 | +8.43 / +10.21 / +12.24 | gap > 0, resolved, within 4.07-36.63 / 4.32-38.91 / 4.63-41.64 | gap > 0 otherwise | gap <= 0 |
| H2 | Tent: lower regret than always adapt | +0.62 | +0.83 | gap > 0, resolved, within 0.207-1.86 | gap > 0 otherwise | gap <= 0 |
| H3 | EATA: lower regret than always adapt, not resolved | +0.17 | +0.03 | gap within 0.057-0.51, resolved or not | gap > 0 otherwise | gap <= 0 |
| H4 | SAR: **higher** regret than always adapt | -0.13 | -0.15 | gap < 0, resolved, within -0.39 to -0.043 | gap < 0 otherwise | gap >= 0 |
| H5 | almost no false ADAPT | 0 / 0 / 1 of 2,160 | 1 / 0 / 0 of 1,350 | at most 0.25% of cells, and ADAPT count at least half the number of cells with B > 0 | at most 1% otherwise | more than 1% |
| H6 | point rule: lower regret than the gate, many more false ADAPT | false ADAPT 4.07 / 3.24 / 6.57% of cells | lower regret; false ADAPT 2.7 / 1.9 / 3.3% | lower regret, at least 10 times the false ADAPT of the gate (its count taken as at least 1), share within 1.36-12.2 / 1.08-9.72 / 2.19-19.7% | lower regret and more false ADAPT otherwise | otherwise |
| H7 | inclusion near 90% with the types represented | 90.5 / 90.6 / 89.5% | 90.5 / 91.1 / 89.5% | 87 to 93% | 84 to 96% otherwise | outside |
| H8 | inclusion clearly below 90% on an unseen type (design U1) | 60.7 / 54.4 / 50.5% | 82.7 / 81.0 / 75.6% (design U2) | 80% or less | above 80, below 87% | 87% or more |
| H9 | a radius from held-out types (U3) **raises pooled inclusion** without false ADAPT | 88.1 / 88.1 / 91.7%; 0 / 0 / 0 | 90.0 / 90.0 / 89.3%; 0 / 0 / 0 | at least 84%, false ADAPT at most 0.25% of cells, regret at most half of always freeze | at least 80% **and at least 10 points above U1**, otherwise | otherwise |
| H10 | regret under U3 against always adapt | +0.22 / -0.53 / -1.31 | +0.74 / -0.23 / -0.83 | same sign, resolved or not, within 0.073-0.66 / -1.59 to -0.177 / -3.93 to -0.437 | same sign otherwise | other sign or zero |
| H11 | lower regret than each of the four simple gates (confidence, entropy, drift/KL, ATC-style) | lower than all | lower than 4 / 1 / 4 of the four | lower than all four | than two or three | than none or one |

**The column "already known"** comes from `rerun_cifar10c_15types/colab_results/analysis/s7_unseen_type_designs.json`: H1 to H7 and H11 under D1, H8 under D2, H9 and H10 under D3. That grid has one batch size and one strength, so it is **no reference for the verdicts**. It shows what was known when the limits were set. The value for H3 already lies below its lower limit. No limit was changed because of it.

**Note on H8.** The references come from a grid with six types. Here 14 types remain when one is left out, and several are close relatives of it. On the project's own 15-type CIFAR-10-C grid a similar design (U2, below) gave 82.7 / 81.0 / 75.6%. So a smaller loss than in the reference is expected, and the old limit of 70% would test the number of types and not
the claim. The new limit makes it easier to confirm a result that is unfavourable to the gate.

**Note on H9.** If inclusion under U1 is 87% or more, H9 is "not testable", because nothing was lost. The verdict H9 stands only in the table of the eleven results, with its limit of 84% named. The text uses the words of A7.

**Definitions.** U1: `e1_coverage_factorial`, variant shared/family/B, all complete stream seeds pooled. U2 and U3: designs D2 and D3 of section A7, per stream seed. Simple gates: `rule_comparison.py`, thresholds from the other types.

**Exposure.** H5 and H6 are "not testable" with fewer than 23 cells with `B <= 0` per complete stream seed (115 for five, 69 for three). This is the share of the earlier protocol, 50 of 2,160. "Not testable" is no success.

**Wording of the verdicts:** "replicated on a second benchmark", "partly replicated on a second benchmark", "not replicated on a second benchmark", "not testable". H2, H3, H4, H5, H8 are main results; H1 and H7 are basic checks that nearly any such gate passes; the rest are secondary. H4, H6, H8 describe **weaknesses** of the gate;
"replicated" there is no success of the method. There is no overall score.

**The sentence for the paper, fixed now, for what is replicated:** "After the gate was fitted again on labeled cells of CIFAR-100-C, the result was found again with <model>, on synthetic corruptions of one set of test images." **Not claimed:** transfer of a fitted gate; natural shift; a population of source models; an effect of the architecture alone (model 2 also has another seed). Data, model, recipe, grid and number of labeled cells all change together.

**Verdict over the two source models**, for each result and candidate:
- *replicated* only if both models are "replicated"; *not replicated* if both are "not replicated"; *contradictory* if one is each; *partly replicated* in all other cases. If one model is "not testable", the verdict rests on the other and says so. Before model 2 is read, the verdict is named as that of model 1 only.
- A result stated for all three candidates is called replicated without qualification only if it is so for all three. Otherwise the candidates are listed.
- Every main result that is "not replicated" or "contradictory" **on either model** is stated in the main text and in the abstract next to the original claim.

**Between the two source models** (added for comment 4). Fit and calibrate the gate on one model, score the other, as T1 of the replication protocol (30% of the condition groups calibrate), and T2, where the scored type is absent too. **T0** is the reference: development cells from the scored model itself. Without it a loss could not be put down to the change of model. In all three the development cells come from another stream seed: `(S + 1) mod n`, with `n` the number of stream seeds complete for both models;
only these `n` seeds are scored. Reported for each ordered pair and target: inclusion, false ADAPT, regret, and the difference to T0.
Words, per candidate, from T1: "inclusion carried over" only if **both** ordered pairs reach 87%; "did not carry over" if one is below 80%; "in part" otherwise. A pair with false ADAPT above 0.25% of its cells is named in the same sentence. If T0 itself is below 87%, this is said. With two models this is an example and no general statement.

## A7. Unseen corruption types (comment 2)

**The environment is the corruption type.** The 15 types are different processes, but all are made from the same 10,000 test images, by formulas, and several are related. So this tests new corruptions, not new images. **The reviewer's "genuinely independent environments" is met only in part**, and the paper must say so.

| Design | Fit | Radius from | Per |
|---|---|---|---|
| **D1**, types represented | cross-fit of A5 | other cells of the same types | stream seed |
| **D2**, type held out | the other 14 types, 70% of the condition groups | the other 30%: **seen** types | stream seed |
| **D3**, type held out, **main design** | the other 14 types | for each other type `u`: a model without `t` and `u`, residuals on `u`; pooled over 14 **held-out** types | stream seed |
| **D3-type** | as D3 | the largest of the 14 type radii (rank `ceil(0.9 x 15)` = 14) | stream seed |
| **D-split**, disjoint types | 5 types drawn at random | 9 other types, pooled residuals | five stream seeds together |
| **D-split-type** | as D-split | the largest of the 9 type radii (rank `ceil(0.9 x 10)` = 9) | five stream seeds together |
| **D-family**, family held out | types of the other families | for each other family: a model without it and without the scored one, residuals pooled | stream seed |

- *Type radius* of `u`: the `ceil(0.9 (n_u + 1))`-th smallest absolute residual of its `n_u` cells. `n_u` is 64 in D3-type (one stream seed) and 320 in D-split-type (five stream seeds together; fewer if fewer are complete).
- **Why nine.** A rank over types needs at least nine types at alpha = 0.10; with eight the radius is infinite. This was not possible on the six-type grid.
- **What D-split-type can promise.** If the ten types (nine and the scored one) were exchangeable, the chance that the radius covers at least about 90% of the cells of the scored type would be at least 90%, **on average over which ten types are drawn**. It is no statement for these nine types. That types are exchangeable is an assumption. D3 and D3-type have no such statement, because their residuals come from other models than the final one.
- **Order of the types.** Type numbers follow the order of A2 everywhere (0 to 14). The 14 others are taken in that order before they are permuted.
- **Divisions.** D-split uses 20 divisions. For division `k` (0 to 19) and scored type number `i`: `numpy.random.default_rng([20261228, 5, k + 1, i + 1])` permutes the 14 others; the first 9 calibrate, the other 5 fit. The same for all candidates and models.
- **How 20 divisions become one result.** For each cell, inclusion, regret, false ADAPT and the difference in regret are averaged over the divisions. The type means of these averages enter the bootstrap and the t interval, with 15 types as the unit. The reading below uses the average inclusion. The smallest and largest value over the divisions are a description only. No division is shown alone.
- **Families** (D-family): noise (gaussian, shot, impulse), blur (defocus, glass, motion, zoom), weather (snow, frost, fog, brightness), digital (contrast, elastic, pixelate, jpeg).
- **Code.** D2 and D3 are computed by `held_out` of `s7_unseen_type_designs.py`, unchanged. That function does not return the nested predictions that the tuned margins of A8 need. They come from a new function, which must give the same D3 radius as `held_out` to the last digit; this is a test. The predictions of the calibration cells in each fold of D1 also come from a new function, with the same kind of test against `controlled_grid_crossfit`. D-split, D-split-type, D3-type, D-family and "D1 by group" are new code.

**Reported for each design:** inclusion pooled and for each type, number of types below 80% and below 90%, mean radius, ADAPT/FREEZE/ABSTAIN, false ADAPT, false FREEZE, regret, and the differences to always adapt, always freeze and the point rule with both intervals.

**Reading fixed now, per candidate:**
- a design *restores inclusion* if pooled inclusion is at least 87% **and no single type is below 80%**;
- if pooled inclusion is at least 87% but a type is below 80%, the wording is "restores pooled inclusion, but not for <types>";
- *mostly* from 84%; else it *does not*.

In the same sentence stand the lowest inclusion of a single type, the change in regret against D2, and the difference to always adapt. If inclusion is restored only by intervals so wide that the regret is above that of always adapt, the
text says that the gate loses its value there. The pooled value can hide failures: on the 15-type CIFAR-10-C grid D3 reached 89 to 90% pooled, but its lowest type (glass_blur) had 41, 32 and 33% (Tent, EATA, SAR).

## A8. Value of the gate over simpler rules (comment 3)

**All rules use the same predictions as the gate.** Only the threshold differs: ADAPT if prediction > margin.

| Rule | Margin | Where the margin comes from |
|---|---|---|
| Gate | the radius | 90% rank of the absolute residuals |
| Point rule | 0 | nothing |
| Constant margin | 1, **2**, 5 points | fixed now; 2 is the main one, it is the generator's old band |
| Median-radius margin | median gate radius of the other types | `rule_comparison.py`, unchanged; see the note on labels |
| **Tuned margin, regret** | the one with the lowest loss, harm weight **1**; also 5 and 20 | labeled cells, see below |
| **Tuned margin, few false ADAPT** | the smallest one with false ADAPT in at most 0.25% of the tuning cells | labeled cells, see below |

*Loss with harm weight `w`*: missed benefit + `w` x harm, where missed benefit is the sum of positive `B` not adapted and harm the sum of `-B` over adapted cells with `B < 0`. With `w = 1` it is the regret.
*Grid of margins* for the tuned margin (regret): **-30 to 30 points** in steps of 0.25, "always adapt" and "never adapt". The margin may be negative, because "always adapt" or the point rule beat the gate for some candidates on earlier grids; a grid that stops at zero would weaken this opponent. For "few false ADAPT" the grid is 0 to 30 points and "never adapt", because its aim is caution. Ties go to the larger margin. Reported: how often the chosen margin is negative and how often it lies at an end of the grid.

**Which labeled cells tune the margin** - always the same labeled information as the radius:
- *Types represented (D1), main:* in each fold, the 231 calibration cells that set the radius, with the predictions of that fold's model.
- *Types represented (D1), check:* the margin tuned on the nested predictions of D3 on the 14 other types (models without the scored type), applied to the D1 prediction.
- *Type held out (D3):* the nested predictions on the 14 other types that also set the D3 radius. **This is the main comparison for an unseen type.**

In these three no label of a scored cell reaches the margin that decides it. **Note on the median-radius margin**, to be printed under its table: "The radii of the other types were calibrated on cells that include the scored type, so labels of scored cells enter this margin indirectly. It is shown only for comparison with the earlier analysis."

The rule "few false ADAPT" has the aim of the gate itself. It is the most demanding opponent.

**For each opponent:** regret, ADAPT and false ADAPT counts, harm, missed benefit; difference in regret and in the share of false ADAPT with both intervals; and
- **a margin tuned with weight `w` is judged on the loss with weight `w`**, and the gate's value of that loss stands next to it, with the difference and both intervals;
- **equal numbers of ADAPT:** the opponent's ranking is cut so that it adapts exactly as many cells of the stream seed as the gate. The point rule and all fixed margins share one ranking, so this is one comparison. Equal predictions are ordered by grid order;
- **harm weight `w*`** above which the gate has the lower loss: (missed benefit of the gate - missed benefit of the opponent) / (harm of the opponent - harm of the gate), if the gate has less harm and more missed benefit. Otherwise "always" or "never". A 95% bootstrap range over types is given.

**Reading fixed now, for each candidate and opponent.** The loss (regret, or the loss with the weight that was tuned for) and the share of false ADAPT are each called *lower*, *higher* or *not resolved* (resolved: both intervals exclude zero).
- ***X is better***: at least one of the two is resolved in favour of X, and the other is not resolved against X. The rule is the same for the gate and for the opponent.
- ***Trade-off***: the two are resolved in opposite directions.
- ***No resolved difference***: neither is resolved.

The point values of both differences, the counts of false ADAPT and `w*` stand in the same sentence as the verdict. D1 (main) and D3 each get their own verdict.
**If the verdict against the tuned margin for regret (weight 1), or against the margin for few false ADAPT, is "opponent better" or "no resolved difference", the paper says for that candidate that the calibrated interval shows no advantage over that tuned margin.** If it is "trade-off", both directions are named. On CIFAR-10-C the point rule had lower regret than the gate and more false ADAPT, so a trade-off is the expected outcome.

---

# PART B. The closest methods, on the same cells (comment 5)

Definitions, deviations and names: `METHODS.md`. **The main tables are those of model 1.** The same tables for model 2 are made by the same code and go into the supplement; R3, R5, R5x and R6 say what exists for which model.

## B1. Decision rules and folds

For a score `D` of a cell (estimate for the adapted model minus estimate for the frozen model):
- **Native:** ADAPT if `D > 0`, else FREEZE.
- **Calibrated:** ADAPT if `D >= tau`. `tau` is set on calibration cells in **three ways**, so that a published score gets the same aims as the simple rivals of A8:

| Name | `tau` | Used for |
|---|---|---|
| **cal-regret** | the one with the lowest regret on the calibration cells. Candidates: minus infinity, midpoints between neighbouring observed scores, plus infinity. Ties go to the larger `tau` | **main row for statements on regret** |
| **cal-few** | the smallest of the same candidates with false ADAPT (`B <= 0`) in at most 0.25% of the calibration cells | **main row for statements on false ADAPT** |
| **cal-10%** | the rule of the earlier comparison: the smallest value on the calibration cells for which at most 10% of the cells with `D >= tau` have `B < 0` (`drift_tau` with `-D`). If there is none, never adapt | continuity with the earlier comparison |

- **Ranking cut:** the score's ranking is cut so that it adapts exactly as many cells of a stream seed as the gate. Compared on false ADAPT (main) and regret. No threshold is needed. Equal scores are ordered by grid order; a score that is not finite comes last.

**Two fold schemes:** **(a)** calibration on the other 14 types, all stream seeds; **(b)** on the cells the gate uses for fitting and calibration in the same fold.

The predicted difference of the MORPHEUS-style forests is treated as such a score too, next to its own rule ("larger prediction wins"). A forest knows the cells it was trained on. So the scores of the calibration cells are made without them: under (a) by forests that also leave out the type of the calibration cell; under (b) by five folds inside the calibration cells, in the order of `_stable_order` with salt `forest-inner`.

**Which comparison counts:**
- **Main comparison for unseen types: gate D3 against scheme (a).**
- **Main comparison with types represented: gate D1 against scheme (b).**
- Scheme (a) and the native rules against gate D1 are shown only for continuity with the earlier comparison and are **marked as favouring the gate**: the gate then knows the scored type, and its folds may hold the repeat of the scored condition.
- Sensitivity: gate "D1 by group" (A5) against scheme (b) in the same group folds.

The wording of A8 (*better*, *trade-off*, *no resolved difference*) is used for every comparison. A score that is not finite gives FREEZE, is left out of calibration, and is counted.

## B2. The rows

| Method | Rows in the main table | Second table |
|---|---|---|
| **TTA/ALine-style** (ALine-D formula, our model set and decision) | set `H32` for the adapted model and set `V` (training checkpoints) for the frozen model: native, (a), (b) | set `H33`; set `H97`; set `H66` with both architectures; clean-stream variant (ours) (R3); pair filter 0.05-0.98; ALine-S-style (compares clean accuracy); iid cells of severity 5 only |
| **MORPHEUS-style** | entropy, geometry (appendix), geometry (text): forests trained under (a) and (b) | stream only; pool only; forest seeds 1 to 4 |
| **POEM-monitor-style** | native, (a), (b) | - |
| **Five estimators without new passes** | average confidence, difference of confidences, ATC (two scores), COT, nuclear norm in the primary forms of the earlier comparison: native, (a), (b) | their other forms |
| **AETTA** | native, (a), (b) | - |
| **References** | gate, point rule, always adapt, always freeze | - |

"(a)" and "(b)" stand for the three calibrated rows and the ranking cut of B1.

**ALine needs:** each adapted model predicts the 5,000 held-out source images and all 10,000 images of its type and severity. This is the clean side of the published method, in which a model adapts on shifted images only. For the frozen model, the 20 training checkpoints predict the same images (A1).
**The clean-stream runs (R3)** serve a check form of our own: the clean side then comes from models that were adapted, with the same settings, on clean streams. There are 32 settings (batch size, class mix, strength, repeat, without batch 200 imbalanced), 3 candidates and 5 stream seeds: 480 adapted models for each source model.
They also show, as a plain description, what adapting does when there is no shift. The gate is not applied to them. How well the agreement line holds is reported by severity and candidate (`METHODS.md` 1.2).

## B3. MORPHEUS's own task: one of four

For each condition choose frozen, Tent, EATA or SAR. Rows: the three MORPHEUS-style forms with scheme (a); always each of the four; the action that is best on average on the other 14 types; and "largest point prediction of the gate's regressor, if above zero", under D3. The last row is ours and is **not** the gate. The gate judges one candidate and does not choose.
Reported: regret against the best of the four, share of exactly best choices, harmed conditions, intervals over types.

## B4. POEM as an adapter

*On the grid, one pass (R1, R2, R7).* Row name: "POEM (our implementation), one pass over 4 batches; no step in 75% of conditions". With 32 or 64 stream images POEM makes no step; only with 800 images it can make four. Candidates have different oracles, so the common measures are the **mean accuracy change against the frozen model** and the **number of harmed conditions** (`B <= 0`). Rows: always freeze; always Tent, EATA, SAR; the gate on each of them; always POEM; the
gate fitted on the POEM cells. Conditions with and without a POEM step are shown apart.
Two forms of the loss: the **full loss** printed in the paper is the main form; the **basic loss** of the public CIFAR script is the check form (`METHODS.md` 3.2). They can differ only in the conditions with batch 200, so the check form is run only there.

*Long streams (R5).* Model 1. 15 types x severities 1 and 5, plus one clean stream, for five stream seeds: 155 streams. A stream is all 8,000 images outside a balanced pool, in 500 batches of 16, seen once, learning rate 0.001. Six runs: POEM (full loss), POEM (basic loss), Tent, EATA, SAR, and batch statistics only.
- **First number: online accuracy minus frozen accuracy, on the 8,000 stream images.** Each batch is predicted by the forward pass **before** the update on it. This is the measure of the POEM paper. For SAR, which makes two passes per step, it is the first pass.
- **Second number:** accuracy change on the separate pool after the stream has ended.
- Also: harmed streams for both numbers. Corrupted and clean streams are shown apart. Clusters are the 15 types; the clean streams are only described.

*Learning rates (R5x).* The same streams for POEM (both losses), Tent, EATA and SAR at the five other published rates: 0.00001, 0.00005, 0.0001, 0.0005, 0.005. **All six rates are reported in one table. None is picked on the results**; 0.001 stays the row fixed in advance. As a check, stream seed 0 is run with batches of 4 at 0.001 for all six runs.
If R5x is not run, the paper says: "POEM was not tuned; its paper tunes the rate. A weak result here does not speak against the published method."

*Replay (R6).* Model 1. POEM-style, replayed, full loss: rows as on the grid, five stream seeds. Never called POEM.

## B5. Closer to the published setting, for all three methods

A weak row on foreign ground does not answer the reviewer. So each method also gets a table nearer to its own setting. **The gate takes no part in these tables**, because it is not fitted on such streams. Definitions: `METHODS.md` 1.5, 2.6 and 3.3.
1. **POEM:** R5 and R5x, above.
2. **TTA/ALine-style:** for each long stream and candidate, the six models that differ only in the learning rate (R5 and R5x). While a model runs through the shifted stream it also predicts clean held-out images, without an update on them. Reported at severity 5: mean absolute error of ALine-D, and the share of correct signs of the estimated gain over the frozen model. If R5x is not run, this table does not exist.
3. **MORPHEUS-style:** features of the frozen model on the 8,000 stream images (R5). Forests are trained on the 14 other types at severity 5. Reported at severity 5: choosing among frozen, batch statistics only, Tent, EATA, SAR and POEM; and the error of the predicted online accuracy.
4. **TTA/ALine-style on the grid,** without new computing: only iid cells of severity 5, set of the 12 iid models (second table of B2).

---

# PART C. The closest deploy-or-keep rule: CAG-Nest

**Carried out and reported only if the line at the top says "confirmed".** It is computed after the run from the stored predictions and confidences, on a processor, without new GPU work. What it needs is stored in any case. If it is confirmed, **its results are reported whatever they show, also if that rule makes fewer false adaptations or has lower regret than the gate.**
If it is not confirmed, it is not computed. Main table: model 1. Model 2: the same, in the supplement.

| Comparison | Labeled cells (the same for both) | The rule | The gate |
|---|---|---|---|
| C1, types represented | the gate's fold scheme (b): 768 conditions of the stream seed | W1 (main), W2 (check); half reference, half calibration | D1 |
| C2, type held out | 896 conditions of the other 14 types, per stream seed | W1, W2; random halves, two splits (seeds 0 and 1), mean of both | D2 and D3 |
| C3, stricter check | divisions 0 to 4 of D-split, five stream seeds together | W1; 5 types reference, 9 calibration, score of a type = its largest score | D-split, D-split-type |
| C4, its own form | as C2 | P (main), P-reg (check): one decision per condition | own table: always Tent, EATA, SAR; best of the three with labels |

- C3: the gate and the rule see 5 types x 64 conditions x 5 stream seeds for learning and 9 types for calibration. Both are computed on the **same divisions 0 to 4**.
- **Several splits become one result** as in A7: every quantity is averaged for each cell over the two splits (C2) or the five divisions (C3); the type means of these averages enter both intervals. Smallest and largest values are a description only. No split is shown alone.
- Halves in C1 and C2: conditions in the order of SHA-256 of `cag|<split>|<condition>|<seed>`, the first half is reference.
- C1 to C3 are reported like all other rules: ADAPT, false ADAPT, regret, difference to the gate with both intervals. C4: share of conditions harmed, mean gain over the frozen model, share deployed.
- **Reading fixed now:** the words of A8 (*gate better*, *other rule better*, *trade-off*, *no resolved difference*), with the same rule for both sides.

**What this can show:** whether evidence for each image, calibrated on the frequency of harm, decides better or worse on these cells than an interval on 11 summary numbers; and in C4, how much is gained by keeping single predictions.
**What it cannot show:**
- how good the published rule is in general. It is our implementation of a version 1 preprint, with three related updates instead of nine or ten, scored on other images than those adapted on;
- a guarantee for held-out types. Neither rule has one, and the authors of the preprint say so for theirs;
- that the gate could do what C4 does. It cannot choose from a menu or keep single predictions.

The benchmark is inside the preprint's own setting: it uses CIFAR-100-C, Tent, EATA and SAR among its updates, and domains from type, severity, class mix and batch size. Different are the implementation, our domains and cells, and the separate pool.

# D. Reporting, checks and limits

## Reporting: for every rule, whatever it shows

ADAPT decisions; false ADAPT decisions; regret; difference in regret and in the share of false ADAPT to the gate with bootstrap and t intervals over the 15 types; "resolved" only if both exclude zero; cells without a finite score; folds without a threshold. For each table also the number of comparisons for and against the gate. No row is dropped.

## Checks before any score is read

The analysis refuses to run if one of checks 1 to 8 fails; check 4b gives a warning only. For a reading in stages (A3) they hold for the parts that are read.

1. **Data.** Archive of CIFAR-100-C: MD5 `11f0ed0f1191edbf9fa23466ae6021d3`, 2,918,473,216 bytes, Zenodo record 3555552. Each of the 15 type files has shape 50,000 x 32 x 32 x 3; the five blocks of `labels.npy` each equal the CIFAR-100 test labels in order. CIFAR-100: MD5 `eb9058c3a382ffc7106e4002c42a8d85` (torchvision checks it). SHA-256 of every file is
   written at the first start and compared at every later one.
2. **Source models.** SHA-256 as in the training log; every loss finite; accuracy on the 5,000 held-out images at least 50%.
3. **Gradient guard** on every new machine and for each model. Images: 64 of gaussian_noise, severity 5. *Reference:* gradient on the CPU in 64-bit. *Also computed:* CPU in 32-bit against the same reference. Relative differences are taken over all adapted numbers, and for the weight and for the bias of the first normalization layer. **The GPU passes if**
   - its difference is at most 2% (5% for the first layer); or
   - it is at most three times the CPU 32-bit difference, and never above 5% (10% for the first layer).

   All values are written to the report. If one model fails, the run stops for that model only; the parts of the other model may go on. *Why two steps:* on untrained networks with 100 classes, rounding on the CPU alone gave 0.9 to 1.5% for VGG-16 and 0.2 to 0.3% for ResNet-18 (three seeds each, computed for this plan).
4. **Repeatability.** Two conditions computed twice in separate processes, and a block interrupted and resumed: equal accuracies, predicted classes, features and draws. One test cuts a session in the middle of a copy to Drive and resumes.

   **4b. A later session against the first.** At the start of every new session, two finished conditions of each source model that already has finished blocks (batch 200 mild and batch 16 aggressive, all candidates) are computed again and compared with the stored ones. Reported: share of equal predicted classes, difference in correct images, largest difference in the features. No accuracy is printed. On the same GPU type and library versions they must be equal. If they are not, but stay within the limits for another machine in F5, the result is a warning; outside these limits the session stops. On another GPU type or version the result is a warning with these numbers. The analysis lists the cells by machine. If possible, a job is finished on the GPU type on which it began.
5. **Draws** equal those stored at the first start, and are the same for both models. No image is in the pool and in the stream of one condition.
6. **Outputs.** Correct images counted from the stored predicted classes equal the measured accuracies, for every frozen and adapted model. Frozen predictions on a pool agree with the frozen predictions of the whole block in at least 99.9% of the images.
7. **Stored logits and weights.** For the conditions of the timing test, the estimators from the 32-bit and from the stored 16-bit logits differ by at most 0.001, and a model rebuilt from `weights/` gives the same predicted classes (rule for other machines: F5).
8. **Completeness.** Every planned record once, all from an NVIDIA GPU, all hashes as in the manifest. **The repository copy of this plan must begin, byte for byte, with the copy in the code zip**, as `analyze_baselines.py` already demands. So the line on Part C is filled in before the zip is built, and later entries go only at the very end of section G.
9. **Reported, no stop:** clean accuracy; frozen accuracy by type and severity; number of cells with `B <= 0`; cells with features that are not finite; and cells with **update norm 0**. That has two causes: no image passed the entropy limit in any step, or (SAR only) the model was reset at the end. The field `steps_without_a_reliable_image` tells them apart. (The earlier CIFAR-10-C run has 15 SAR cells and no EATA cell with update norm 0.)

**No outcome is shown during the run.** The notebook prints counts, times and errors. Accuracies on corrupted images, benefits and scores are not printed. The only accuracy shown is that of the frozen source models on clean images. The clean-stream runs show nothing either. The analysis script is written and tested on invented records before the results zip is opened, and its SHA-256 is entered in section G.

## Limits known in advance

- Synthetic corruptions again, made from one set of 10,000 test images. No natural shift.
- The authors chose the benchmark because it suits the method (section 0).
- The gate is fitted on cells of this benchmark. Nothing here shows that a gate can be moved to a new benchmark.
- One architecture carries the main tables. The second one is a convolutional network with batch normalization too. Networks with other normalization are not tested.
- Two source models are examples and no sample of source models. They share training images and recipe.
- All published methods are our implementations. MORPHEUS cannot be rebuilt faithfully. ALine lacks the diverse models it was made for. POEM lacks its long streams on the grid.
- A pool has 20 images per class. An accuracy of 50% then has a standard error of about 1.1 points.
- The grid is not exactly the main grid: 15 types instead of 6, and one of nine batch and mix settings is missing. So a difference to CIFAR-10-C can come from the data, the model or the grid.
- Stream seeds are not independent repetitions: they share images and settings.
- Many comparisons are made; intervals are not adjusted.

---

# E. Time and size

**CIFAR-100 was never timed on this machine.** The hours are calculated. They rest on the mean times per cell of the earlier CIFAR-10-C runs on the same GPU type, with one worker program. More workers did not help there, so **one** is used. 100 classes hardly change the network's work (assumed). The VGG model was never timed; it is taken as equal to ResNet-18.

| Run part | Hours | Rests on |
|---|---|---|
| R0: download, unpacking, checksums | 0.2 to 1.5, once | **a guess**. For the same size the earlier instructions say "a few minutes to more than an hour". The archive is then kept on Drive |
| R0: training of both models | 0.35 | 5 seconds per epoch, **inferred** from the adaptation speed |
| R0: source pass, 20 checkpoints x 2 models x 315,000 images | 0.15 | 26,000 images per second, as below |
| R0: guard, self-test, timing test | 0.2 | a guess |
| R1: 14,400 cells, adaptation and measuring | 5.7 | measured: 66.4 s for 48 cells of one type, severity, stream seed and repeat, plus 0.04 s per cell |
| R1: 15,000 extra predictions per cell for ALine and the source numbers | 2.3 | 26,000 images per second, from the measured time of the earlier estimators |
| R1: AETTA, 14,400 adapted and 4,800 frozen models | 4.5 | 11 passes over 2,000 images per model, at the speed above |
| R1: POEM one pass, 6,000 cells | 0.4 | about 0.3 s per cell, calculated |
| R1: source numbers of the estimators, saving | 0.3 | 0.03 s per cell on the laptop with invented outputs; saving is a guess |
| **R1 together** | **13.2** | 2.65 h per stream seed |
| **R5**, 155 streams x 6 runs | **1.1** | time per step at batch 16 from the earlier runs; POEM taken as slow as SAR; clean predictions beside the stream are a guess |
| **R3**, 960 adaptations | **0.4** | as R1 |
| **R2**, three stream seeds | **7.9** | as R1 |
| **R5x**, 155 x 25 and 31 x 6 runs | **5.4** | as R5 |
| **R6**, 4,800 cells | **2** | as Tent, plus the monitor, which runs image by image |
| **R7**, two stream seeds | **5.3** | as R2 |
| Packing | 0.3 | a guess |
| **All parts** | **about 37** | |

Running sums: R0 and R1 about 14.5 hours; with R5 and R3 about 16; with R2 about 24; with R5x about 29; all about 37. **These numbers can be wrong by a third or more**, because several entries are guesses. **About 13 of the 37 hours are for the VGG model, whose speed was never measured.**

**Sessions.** A Colab session ends after at most about 24 hours, often earlier. So the whole run needs **at least two sessions**, probably more.

**Processor work.** The five estimators without AETTA (average confidence, difference of confidences, ATC, COT, nuclear norm) take about 0.13 s per model on the laptop with invented outputs. They are computed by side programs on the 48 cores while the GPU goes on. That this costs the GPU no time is an assumption.

**Rules for the time.**
1. The timing test measures one condition of each batch size and strength, with all outputs, for each model, and one extra pass, one AETTA estimate, one POEM cell and 50 steps of each long-stream run. It writes `reports/time_plan.json` and prints the expected hours of **every** run part on the real machine, **for each model separately, before the long run starts**.
2. **The program drops nothing by itself.** The user sees the hours and may choose parts with `PARTS`.
3. **If time runs out, stream seeds are given up before methods.** Order: stream seeds 4 and 3 of model 2 (R7); R6; R5x; stream seed 2 of model 2; stream seeds 4 and 3 of model 1. R3, R5 and AETTA are never given up to save stream seeds. A table that compares methods uses only stream seeds that are complete for every method in it. Types, severities, candidates and repeats are never dropped.
4. Such a choice uses times only, and is entered in section G before any score is read.

---

# Review before the run

28 December 2026. Two reviewers examined this plan and `METHODS.md` before any code of the run existed. No CIFAR-100 image had been opened and no result of this benchmark existed. Each finding was checked against the files and sources.

**Changed because of the review:**

| Topic | Change | Where |
|---|---|---|
| Loss of POEM | The disputed point was settled by reading the public files line by line on the repository page: filter and weight are inside the **same** switch, and the CIFAR script turns it off. The draft was wrong. Main form: full loss of the paper. Check form: basic loss. The weight-only form is dropped, because the script does not use it | `METHODS.md` 3.2, 3.5; B4 |
| ALine, frozen model | 20 training checkpoints for each source model are kept. The frozen model gets its own set `V` and its own line; the adapted models get `H32`. `H33` moved to the second table | A1, B2; `METHODS.md` 1.2, 1.3 |
| Names | "TTA/ALine-style", "ALine-S-style", "clean-stream variant (ours)"; the POEM row on the grid names its missing steps | B2, B4; `METHODS.md` 0 |
| Thresholds of the published scores | Two more calibrated rows and a ranking cut, with the aims that the simple rivals already had | B1 |
| Which comparison counts | D3 against (a) and D1 against (b); D1 against (a) is marked as favouring the gate; repeats are named; "D1 by group" added | A5, B1 |
| Order of the parts | AETTA inside R1, R2 and R7; R5 and R3 before the second model; stream seeds are given up before methods | A3, E |
| POEM's own measure | Online predictions are stored and are the first number of the long streams. All six published rates; batches of 4 as a check | B4, F6 |
| Closer settings for all three methods | New section B5; clean predictions beside the stream; frozen features of the long streams | B5, F6 |
| Limits of H1 to H11 | H9 has its old condition back, a "not testable" case and a modest name; exposure limit scaled to the larger grid; provisional verdicts are at most "partly"; looser limits are named, and the old verdict is printed for all eleven | A5, A6 |
| Two source models | Joint verdict, abstract rule, T0, both pairs must reach 87%; `n` fixed once | A3, A6 |
| Wording of claims | "Evidence for comments 2 (in part) and 3"; the sentence for the paper and what is not claimed; the promise of D-split-type | A3, A6, A7 |
| "Restores inclusion" | Also needs every single type at 80% or more. H9 no longer uses the word | A6, A7 |
| Earlier 15-type values | New column "already known" | A6 |
| Label leakage | The check margin of D1 now uses nested predictions. The leak in the median-radius margin is named | A8; `METHODS.md` 0 |
| Tuned margin | May be negative; a margin tuned with weight `w` is judged with weight `w` | A8 |
| Divisions | One rule for how divisions become one result, also in Part C | A7, C |
| Reading rule | Same rule for both sides, all cases covered, the closing sentence tied to verdicts | A8 |
| Training | Stop on held-out images instead of test images; augmentation, random generator, interruptions fixed; 11.22 million numbers instead of 11.23 | A1 |
| Checks | Gradient guard in two steps; check 4b for later sessions; rule for rebuilt models on other machines; two causes of update norm 0 | D, F5 |
| Saving | One folder per block, fixed copy order, session lock, no zips of logits, 35 or 15 GB free, free space checked before every part | A4, F |
| Analysis | Versions and file hashes; order of types and rows; cells with features that are not finite; tests against the unchanged functions | A5, A7 |
| Small points | Headings of section D renamed; the zip's copy of this plan must be the beginning of the repository copy; every use of a random generator has its own first number; download time and the unknown VGG speed | D, E, F |

**Added while the findings were worked in** (no reviewer asked for it):
- The scores of the MORPHEUS-style forests on calibration cells come from forests that did not see those cells (B1). Otherwise their thresholds would be tuned on fitted values.
- The labels of the clean test images are stored (`reference/test_labels.npz`), because the online accuracy needs them.

**Not followed, or followed in another form:**
1. **Two versions of the reading rule in A8 were proposed.** We took "not resolved against X". The other version asked that the point value must not favour the other side. With it, one single extra false ADAPT, not resolved, would turn a clearly lower regret of an opponent into a "trade-off". That is the one-sided rule the first reviewer objected to. The point values are printed next to every verdict instead.
2. **AETTA is not computed later from `weights/`.** It is computed while the adapted model is still in memory, as in the earlier run. So no model must be rebuilt for it, and "the accuracy of the rebuilt model" is not stored in its records. The 99.9% rule for rebuilt models is kept for every other use (F5).
3. **R5x comes after R2, and is given up before stream seeds.** One reviewer wanted the long streams to be given up last. R5 (the rate fixed in advance) is. The five other rates cost about 5 hours and are a sensitivity table of methods that have run by then; the second architecture answers a comment of its own. If R5x is not run, the sentence fixed in B4 is printed.
4. **The checkpoints predict in R0**, not in R1 and R2, so that they are needed only once.
5. **ALine on iid cells of severity 5** uses the 12 iid models for the adapted model and `V` for the frozen one, not one set with `f0` in it, so that it fits the new main rule.
6. **The limits of H9 stay at 84 and 80%**, as in the earlier protocol. Raising them to 87% was offered as a choice. The word "restores" was taken out instead.

**Still open:** Part C waits for the authors (top of this file).

---

# F. Record format

The run code and the analysis code are both written against this section. Paths are relative to the results folder (on Drive: `/content/drive/MyDrive/kbound_cifar100c`). `u8`, `u16`: unsigned integers; `f16`, `f32`, `f64`: floats. "text": NumPy unicode array. Shapes stand in brackets. All `.npz` files are written with `numpy.savez_compressed` and without Python objects (`allow_pickle=False` must be able to read them). `.jsonl`: one JSON object per line. A file is first written under a temporary name, then renamed. A number that is not finite is written as `NaN`, `Infinity` or `-Infinity`, as Python's `json` does.

## F1. Names and order

- `<model>`: `resnet18_s201` or `vgg16bn_s202`. `<S>`: 0 to 4. `<job>`: `<model>_seed<S>`. `<type>`: the 15 names of A2. **Type number**: 0 to 14 in the order of A2; `clean` has number 15.
- `<condition>`: `<type>|s<1 or 5>|<large_iid, small, tiny>|<iid, imbalanced, single_class>|<mild, aggressive>|<r0, r1>`. `large_iid`, `small`, `tiny` mean batch 200, 16, 8.
- `<block>`: `<type>_s<severity>`. It has `C` = 32 conditions, in the nesting order batch, class mix, strength, repeat, without `large_iid|imbalanced`. Order of blocks: type, then severity. Conditions 0 to 7 of a block are those with batch 200.
- `<set>`: a `<block>` or `clean_s0` (the 10,000 clean test images): 31 sets.
- Main methods in the order `tent`, `eata`, `sar`, `poem`, for both models (`M` = 4). `poem` is the full loss. **`poem_basic`** (basic loss) exists only for the 8 conditions with batch 200.
- **Image number**: 0 to 9,999, the position inside the severity block of the type file. It equals the number of the CIFAR-100 test image.
- `P`: number of adapted values, 9,600 (ResNet-18) or 8,448 (VGG-16). Order: the parameter order in which the generator returns them, each tensor flattened.
- For local tests the benchmark is a setting (`cifar10c`, `cifar100c`; `K` = 10 or 100). The analysis accepts only `cifar100c` from an NVIDIA GPU, unless a test option is given.
- **Session label**: 8 random hex digits, drawn at every start of the program.

**Random draws made by our own code** all have the form `numpy.random.default_rng([20261228, use, ...])`. Every use has its own number, because NumPy fills short lists with zeros:

| Use | List after 20261228 |
|---|---|
| order of the held-out images in a pass | `1` |
| order of the images of a set in a pass | `2, type number, severity` (`clean_s0`: 15, 0) |
| pool and stream of a long stream | `3, S, type number, severity` (clean: 15, 0) |
| clean streams (R3) | `4, S, number of the setting (0 to 31)` |
| divisions of D-split (analysis) | `5, k + 1, i + 1` |
| clean images beside a long stream | `6, S, type number, severity` (clean: 15, 0) |

## F2. Reference files and models

| File | Content |
|---|---|
| `reference/draws_seed<S>.json` | object: condition -> `draw_sha`, for all 1,080 conditions of the full design; written at the first start |
| `reference/test_labels.npz` | `y` u8 [10000]: classes of the CIFAR-100 test images, by image number |
| `reference/data_sha256.json` | object: file name -> SHA-256, for the archive, the 15 type files, `labels.npy` and the CIFAR-100 files |
| `models/source_split.npz` | `held_out` u16 [5000], `y_held_out` u8 [5000], `train` u16 [45000]: training image numbers, ascending |
| `models/<model>.pt` | `state_dict`, 32-bit, epoch 100 |
| `models/<model>_checkpoints.pt` | dictionary: epoch (integer 5, 10, ..., 95) -> `state_dict`, 32-bit |
| `models/<model>_training.json` | `model`, `seed`, `attempt` (integer from 1), `recipe` (every number of A1), `epochs` (list of `epoch`, `loss`, `train_accuracy`, `seconds`), `held_out_accuracy`, `clean_test_accuracy`, `sha256` (of the `.pt` file), `checkpoints_sha256`, `environment`, `seconds` |
| `models/<model>_source.npz` | source model, evaluation mode, on the held-out images in the order of `held_out`: `pred` u8 [5000], `conf` f32 [5000], `entropy` f32 [5000], `logits` f32 [5000, K]; and `class_mean` f32 [K, 512], `global_mean` f32 [512], over the 45,000 training images with true labels, without augmentation |
| `models/<model>_checkpoint_pred.npz` | `epoch` u8 [20] = 5, 10, ..., 100; `clean_pred` u8 [20, 5000]: each checkpoint in evaluation mode on the held-out images, order of `held_out`. The last row equals `pred` of `<model>_source.npz` |

## F3. Source model and checkpoints on every type and severity (written in R0)

- `frozen/<model>/<set>.npz`, evaluation mode, blocks of 512, in the order of image numbers: `pred` u8 [10000], `conf` f32 [10000], `entropy` f32 [10000], `epoch` u8 [20], `checkpoint_pred` u8 [20, 10000]. The last row of `checkpoint_pred` equals `pred`.
- `frozen_large/<model>/<set>.npz`: `logits` f16 [10000, K], the largest logit of each row subtracted; `embedding` f16 [10000, 512].

## F4. Records of the grid: `records/<model>/seed<S>/`

| Path | Content |
|---|---|
| `blocks/<block>/cells.jsonl`, `estimates.jsonl`, `morpheus.jsonl` | the records of one block |
| `blocks.jsonl` | one line per finished block |
| `manifest.json` | settings, hashes, sessions |

**Records are kept per block.** They are joined, in the order of the blocks, only when the results zip is made (F8).

**`cells.jsonl`**, one line for each cell: 136 per block (32 x 4 methods, then 8 `poem_basic`), 4,080 per job:

| Field | Content |
|---|---|
| `benchmark`, `model`, `stream_seed`, `condition`, `method` | names (text), `stream_seed` integer; `method` is `tent`, `eata`, `sar`, `poem` or `poem_basic` |
| `a0`, `a_adapted`, `B` | accuracies from the generator's `acc_on`, and `a_adapted - a0` |
| `k0`, `ka` | numbers of correct pool images, integers |
| `Z`, `Z_names` | the 11 features from the generator's `evidence_vector`: `pre_entropy`, `pre_conf`, `pre_pbal`, `post_entropy`, `post_conf`, `post_pbal`, `pbal_drop`, `entropy_drop`, `frac_highconf`, `marginal_KL`, `update_norm` |
| `draw_sha` | first 16 hex digits of the SHA-256 of stream and pool numbers, as in the earlier runner |
| `steps_without_a_reliable_image` | `eata`, `sar`: number of steps (of 40 or 200) in which no image of the batch had an entropy below `0.4 ln K` in the first forward pass; `null` for the other methods |
| `src` | `tent`, `eata`, `sar` only, else `null`: what `source_reference` of `pub_scores.py` returns for the adapted model on the held-out images, without `class_counts`: `acc`, `n`, `ac`, `t_mc`, `t_ne`, `T`, `ac_ts`, `t_mc_ts`, `t_ne_ts` |
| `poem` | `poem`, `poem_basic` only, else `null`: `loss` (`full` or `basic`), `steps`, `skipped_steps` (no image passed the filter), `samples_kept`, `samples_before_first_step` (integer or `null` if no step), `eps_end`, `log_wealth_max`, `first_alarm` (sample number from 1, or `null`), `loss_not_finite` (true or false) |
| `attempts`, `seconds`, `seconds_extra`, `finished_at` | tries; time as in the earlier runs; time of the extra passes with AETTA; clock time |
| `session`, `device`, `device_name`, `torch`, `torchvision`, `numpy`, `python`, `cuda`, `cudnn` | session label and environment |

**`estimates.jsonl`**, one line for each condition and `frozen`, `tent`, `eata`, `sar`: 128 per block, 3,840 per job. Fields: `condition`, `method`, every key of `pub_scores.KEYS` (**`aetta` included**), and `aetta_random_seed`.
- `aetta` is computed on the GPU while the model is in memory, by `pub_scores.aetta`, on the pool. `aetta_random_seed`: the first 8 hex digits of the SHA-256 of `<model>|<S>|<condition>|<method>`, as a number.
- The others are computed on the processor from the 16-bit logits. Frozen: logits of `frozen_large`, picked by `pool`. Class counts: one per class.

**`morpheus.jsonl`**, one line for each condition and image set (`stream`, `pool`): 64 per block, 1,920 per job. Fields: `condition`, `set`, `n`, `k`, `classes_with_one_image`, `ENT`, `NC1_app`, `NC1_text`, `NC2a`, `NC2b`, `NC3`, `NC4`, `NC5`. Computed on the processor from `frozen_large`. An image that occurs twice in a stream counts twice. A value that is not defined is NaN here and becomes -1 only in the analysis.

**`blocks.jsonl`**: `block`, `conditions` (32), `cells` (136), `files` (object: path -> `{"size": bytes, "sha256": text}`, for the three record files and the block's files in `outputs/`, `outputs_large/` and `weights/`), `session`, `finished_at`.

**`manifest.json`**: `fixed` (SHA-256 of model, generator, runner, model code file, POEM file, `pub_scores.py`, `PLAN.md`, `METHODS.md`; `save_logits`; `eval_pool` 2000, `eval_chunk` 512, methods, benchmark, `stream_batches_require_gradient` true, `float32_shortcuts_tf32` false), `src_f0` (`src` of the frozen model), `sessions` (list: session label, environment, `started_at`, `ended_at`, blocks finished). A job may not go on with other `fixed` values. The hash of `PLAN.md` is that of the copy in the code zip; later entries in section G are made in the repository copy.

**Copying to Drive and going on later:**
- A block is copied in this order: its `.npz` files, its record files, **last** its line in `blocks.jsonl`. Nothing of an unfinished block is copied.
- At the start of a session a block counts as finished only if its line exists **and** all files named in it are on Drive with the stated size. Otherwise it is computed again as a whole and its files are written anew. If a block has two lines, the last one counts.
- The SHA-256 is checked when packing and before a file is used.
- `outputs_large/` is never copied back to a new machine. `weights/`, `frozen_large/` and `<model>_checkpoints.pt` are copied back only for a part that needs them.
- **`session_lock.json`** in the results folder on Drive: `session`, `started_at`, `last_sign` (clock time, renewed about every two minutes). A program that finds another label with a `last_sign` younger than 15 minutes stops and says: "Another Colab session seems to be running. Close it and wait 15 minutes, then choose Run all again." Before every copy the label is read again; if it is no longer its own, the program stops. This replaces the line-count test of the earlier copy code.

## F5. Outputs of a block

**`outputs/<model>/seed<S>/<block>.npz`** (`C` = 32, `M` = 4):

| Array | Type and shape | Content |
|---|---|---|
| `condition` | text [C] | names, in order |
| `method` | text [M] | `tent`, `eata`, `sar`, `poem` |
| `pool` | u16 [C, 2000] | image numbers in the order of scoring |
| `y` | u8 [C, 2000] | true classes of the pool. Never an input of a rule |
| `stream` | u16 [C, 800] | image numbers in stream order; unused places 65535 |
| `stream_len` | u16 [C] | 800, 64 or 32 |
| `f0_pred`, `f0_conf`, `f0_entropy` | u8, f32, f16 [C, 2000] | predicted class, largest softmax value, entropy of the frozen model |
| `fa_pred`, `fa_conf`, `fa_entropy` | u8, f32, f16 [C, M, 2000] | the same for each adapted model |
| `clean_pred` | u8 [C, 3, 5000] | adapted models (`tent`, `eata`, `sar`) on the held-out source images, order of `held_out` |
| `block_pred` | u8 [C, 3, 10000] | adapted models (`tent`, `eata`, `sar`) on all images of the block, stored by image number |
| `poem_u`, `poem_eps`, `poem_logwealth` | f32 [C, 800] | `poem`: values for each stream image; `poem_eps` is the value used for that image, `poem_logwealth` the value after it; unused places NaN |
| `basic_pred` | u8 [8, 2000] | `poem_basic` on the pool, for conditions 0 to 7 |

**`outputs_large/<model>/seed<S>/<block>.npz`** (only if `save_logits`): `logits` f16 [C, 3, 2000, K], for `tent`, `eata`, `sar`, order of `pool`, the largest logit of each row subtracted.

**`weights/<model>/seed<S>/<block>.npz`:** `bn` f32 [C, M, P], the adapted normalization weights and biases; `basic_bn` f32 [8, P], those of `poem_basic`.

Rules:
- `f0_*`, `fa_*` and `logits` come from **the same forward passes** as `a0` and `a_adapted`: a hook on the model keeps the outputs while `acc_on` runs. No separate pass.
- Softmax in 64-bit from the 32-bit logits. Entropy is `- sum p ln p` with `0 ln 0 = 0`. If outputs are not finite, `conf` and `entropy` are NaN and the predicted class is what `argmax` returns.
- Passes over the held-out images and over a set use blocks of 512 in the shuffled order of the table in F1. The same order is used for all adapted models. The results are put back into the stated order before they are saved.
- **First forward pass of a batch** (needed for `steps_without_a_reliable_image` and for the long streams): the generator stays unchanged. The stream is handed over as an iterable that notes each batch it gives out, and a hook on the source model, which the generator copies with the model, keeps the outputs of the first pass after that. EATA reads the first batch once more at the start, for its penalty; that pass is not counted as a step.
- **Rebuilding.** An adapted model can be rebuilt from `bn`: source model, normalization layers without stored statistics, these weights. Whoever uses a rebuilt model first compares its predicted classes on the pools of two conditions of the job with `fa_pred`. On the machine that made the block: exactly equal. On another machine: at least 99.9% of the predicted classes equal and the number of correct images within 2 of 2,000. The observed agreement is stored in `reports/rebuild_<job>_<session>.json`. Below that, the work on this job stops.

## F6. Extra parts: `extras/`

**Clean streams (R3): `clean_streams/<model>/`**
- `seed<S>.jsonl`: 96 lines (32 settings x `tent`, `eata`, `sar`), fields of `cells.jsonl`, with `src` and `poem` = `null`. `condition`: `clean|s0|<batch>|<mix>|<strength>|<repeat>`.
- `seed<S>.npz`: `condition` text [32], `method` text [3], `pool` u16 [32, 2000], `stream` u16 [32, 800], `stream_len` u16 [32], `clean_pred` u8 [32, 3, 5000] on the held-out images, `bn` f32 [32, 3, P]. Pool and stream come from the clean CIFAR-100 test images, through `build_stream_and_eval`. The settings have the order of the conditions of a block.

**Long streams (R5, R5x): `long_streams/<model>/`.** A stream is `<type>` or `clean`, severity 1 or 5 (`clean`: 0), stream seed. Its runs are saved in groups:

| `<group>` | Part | Runs `N`, in this order | Streams |
|---|---|---|---|
| `main` | R5 | 6: `poem`, `poem_basic`, `tent`, `eata`, `sar`, `bn`, rate 0.001, batches of 16 | 155 |
| `rates` | R5x | 25: for each rate 0.00001, 0.00005, 0.0001, 0.0005, 0.005: `poem`, `poem_basic`, `tent`, `eata`, `sar`, batches of 16 | 155 |
| `batch4` | R5x | 6: as `main`, batches of 4 | 31, stream seed 0 |

- `<type>_s<severity>_seed<S>_<group>.jsonl`, `N` lines: `benchmark`, `model`, `type`, `severity`, `stream_seed`, `group`, `method`, `lr` (`null` for `bn`), `batch` (16 or 4); pool: `a0`, `a_adapted`, `B`, `k0`, `ka`; stream: `online_k0`, `online_ka` (correct images of 8,000, frozen and adapted); `clean_ka` (correct of the 8,000 clean predictions); `update_norm`; `steps_without_a_reliable_image`; `poem`; `attempts`, `seconds`, `finished_at`, `session` and environment as in F4.
- `<type>_s<severity>_seed<S>_<group>.npz`: `method` text [N], `lr` f64 [N] (NaN for `bn`), `pool` u16 [2000], `stream` u16 [8000], `clean_index` u16 [8000], `f0_pred` u8 [2000], `f0_online_pred` u8 [8000], `fa_pred` u8 [N, 2000], `online_pred` u8 [N, 8000], `clean_online_pred` u8 [N, 8000]. Only in `main` and `batch4`: `poem_eps`, `poem_logwealth` f32 [2, 8000], for `poem` and `poem_basic`.
- `<type>_s<severity>_seed<S>_morpheus.jsonl`, written with `main`: one line with the fields of `morpheus.jsonl`, `set` = `long_stream`, and `type`, `severity`, `stream_seed` instead of `condition`; from `frozen_large`, on the 8,000 stream images.
- *Draws:* 20 pool images per class in class order, pool shuffled, then the rest shuffled: that is `stream`. The same pool and stream serve all groups.
- *`online_pred`:* predicted class of every stream image from the first forward pass on its batch, **before** the update on it. `f0_online_pred`: the frozen model on the same images, picked from `frozen/`.
- *`clean_online_pred`:* before the update on stream batch `b`, the same model state predicts clean batch `b` (same batch size, batch statistics, no gradient, no update). `clean_index` holds positions in `held_out`: one permutation of all 5,000, followed by the first 3,000 of a second permutation from the same generator. The outputs of this pass never enter the adaptation.
- *Pool:* scored after the stream has ended, by `acc_on`, blocks of 512.

**Replay (R6): `poem_replay/<model>/seed<S>/`**
- `<block>.jsonl`, 32 lines: fields of `cells.jsonl` with `method` = `poem_replay`, and `eps_by_pass`, `log_wealth_by_pass` (lists of 10 or 50 numbers).
- `<block>.npz`: `condition` text [32], `fa_pred` u8 [32, 2000], `fa_conf` f32 [32, 2000], `fa_entropy` f16 [32, 2000]. Pools and streams are those of the block in `outputs/`.

**Units.** The unit that is saved as a whole, and computed again if it is unfinished, is: one stream seed (`clean_streams`), one stream and group (`long_streams`), one block (`poem_replay`). `extras/extras_done.jsonl` gets one line per finished unit: `part` (`R3`, `R5`, `R5x`, `R6`), `model`, `stream_seed`, `unit` (file name without ending), `files` (as in `blocks.jsonl`), `session`, `finished_at`. It is copied last, as in F4.

## F7. Computed in the analysis, not in the run

ALine, POEM-monitor-style and CAG-Nest, from the arrays above. The monitor uses `entropy` of `frozen/<model>/<block>.npz` at the image numbers in `stream`, and `entropy` of `models/<model>_source.npz`.

## F8. Reports and zips

- `reports/`: `gradient_guard_<model>_<session>.json`, `self_test.json`, `session_check_<session>.json` (check 4b), `timing.json`, `time_plan.json`, `rebuild_*.json`, `completeness.json`. `logs/`: program output.
- `kbound_cifar100c_results.zip`: `reference/`; for each job the joined `records/<model>/seed<S>/cells.jsonl`, `estimates.jsonl`, `morpheus.jsonl`, with `blocks.jsonl` and `manifest.json` (not the folder `blocks/`); `reports/`; `logs/`; all `.jsonl` files of `extras/`; the `.json` files and `source_split.npz` of `models/`; `PLAN.md`, `METHODS.md`; `MANIFEST.json`. **It is made after every finished run part.**
- `kbound_cifar100c_predictions_<model>.zip`: `<model>.pt`, `<model>_source.npz` and `<model>_checkpoint_pred.npz` of `models/`, `frozen/<model>/`, `outputs/<model>/`, the `.npz` files of `extras/` for this model, and a `MANIFEST.json` of its own. **It is made only when the user runs the packing cell, and at the end of the whole run.**
- Zips hold complete jobs and complete units only. They are built on the machine's own disk, checked there, and then copied to Drive once.
- `outputs_large/`, `frozen_large/`, `weights/` and `<model>_checkpoints.pt` stay as they are on Drive. They are never zipped, replaced or deleted.
- `MANIFEST.json` in the results zip: `status` for each run part (`R0`, `R1`, `R5`, `R3`, `R2`, `R5x`, `R6`, `R7`: `COMPLETE`, `INCOMPLETE` or `NOT_RUN`), planned and found records by job and part, SHA-256 and size of every file in the zip, SHA-256 of the prediction zips that exist (else `null`). `MANIFEST.json` in a predictions zip: SHA-256 and size of every file in it.

---

# G. Entries after this plan

*(date, what was changed or added, why, and which results had been seen)*

**28 December 2026, before any code and before any cell.** A first draft of this plan, written the same day, had to fit into about 8 hours. It had one repeat, one or two stream seeds for model 2, and AETTA and the POEM extras on two stream seeds. The authors then accepted a long run and confirmed the second architecture. The plan above was changed to
the full design. The criteria of A6, the designs of A7 and the rules of A8 are the same as in the draft. The condition for "provisional" became stricter. No CIFAR-100 image had been opened and no result of this benchmark existed.

**28 December 2026, before any code and before any cell.** The plan was changed after two reviews. The changes, and the findings that were not followed, are listed in the section "Review before the run". Among them are changes to the criteria of A6, the designs of A7 and the rules of A8, so the sentence above that they "are the same as in the draft" holds only for the version before the reviews. No CIFAR-100 image had been opened and no result of this benchmark existed.

## Amendment of 28 December 2026, about 19:00, before any cell was computed

No CIFAR-100-C cell had been computed and no result of this benchmark existed. The coordinator reported these decisions of the authors to the writers of the code. They change **how the run is organized**. The questions, the grid, the rules, the limits and the wording above stay as they are.

**Why.** The results are needed in the early morning of 29 December. The most important parts must be finished after about 6 to 8 hours. One worker fills one GPU, so speed comes from several Colab sessions at the same time, each on its own machine.

**(a) The unit is the job:** one source model with one stream seed. Each extra part is made of jobs of its own. Jobs do not depend on each other and never write into the folder of another job.

**(b) One Drive folder**, `/content/drive/MyDrive/kbound_cifar100c`. It holds the code zip and two shared folders, `data/` and `models/`. Session A writes them once. After that they are only read, and every session checks their SHA-256 before use. Each session has its own results folder: `results_A`, `results_B`, `results_C`, `results_D`. The check that stops a session when another one writes into the **same** results folder stays, for each results folder.

**(c) Four notebooks**, `KBound_cifar100c_A.ipynb` to `KBound_cifar100c_D.ipynb`. They differ only in the first cell. Session A gets the data, trains both source models, writes `models/READY.json`, and then does its jobs. Sessions B to D wait until data and models are there and checked. Every session runs the gradient guard and a short timing test on its own machine.

**(d) Job lists.** The most important job of a session comes first.

| Session | Jobs, in this order |
|---|---|
| A | model 1, stream seeds 0 and 1; then POEM, one pass (R1p) |
| B | model 1, stream seeds 2 and 3; then the long streams (R5) |
| C | model 1, stream seed 4; then model 2, stream seed 0; then the other published learning rates (R5x) |
| D | model 2, stream seeds 1 and 2; then model 2, stream seeds 3 and 4 (R7) |

Order of importance of the parts: (1) R1; (2) POEM: R1p and R5; (3) R2; (4) R5x, AETTA, R7. The parts that this list does not name (R3, R6, and POEM and AETTA for model 2) come after all others. This replaces the order in A3 and rule 3 in section E.

**(e) Defaults for speed**, each a setting that can be switched back. The AETTA passes are off inside the grid jobs. AETTA was compared on CIFAR-10-C already; here it is a job of its own that can run later from the stored weights. The 16-bit logits are not saved; the adapted normalization weights are, so the logits can be rebuilt. The timing test takes about five minutes at most for each session and prints the expected hours of each of its jobs.

**(f) FINISH.** The last cell of every notebook, and a fifth notebook that needs no GPU, look into all four results folders, name the complete and the missing jobs, and pack what is complete: one small results zip and one predictions zip for each source model, for all sessions together.

**(g) What is not finished is "not run".** A part is analysed only if all its jobs are complete. Every other part is reported as not run, never as a result. The line on Part C at the top of this file is filled in: not confirmed, so not carried out. The predictions and confidences it would need are stored all the same.

*One case that (g) leaves open:* if some stream seeds of model 1 are missing at the deadline, the rule of A5 holds. The complete stream seeds may be read if an entry in this section names them. Every verdict is then marked "provisional", and R1 is named as not complete.

**Run parts that are new because POEM and AETTA are now jobs of their own:**

| Run part | What | Jobs |
|---|---|---|
| R1p, R2p, R7p | POEM, one pass (full loss; basic loss with batch 200), on the conditions of R1, R2, R7 | those of R1, R2, R7 |
| R1a, R2a, R7a | AETTA on the pools of R1, R2, R7, from the stored weights | those of R1, R2, R7 |

**Changes to the record format (section F).** Everything that is not named here stays.

- **Grid jobs** (R1, R2, R7) hold `tent`, `eata`, `sar` only. `cells.jsonl`: 96 lines for each block, 2,880 for each job. `outputs/...npz`: `method` has 3 names, `fa_pred`, `fa_conf`, `fa_entropy` have the shape [32, 3, 2000]; `poem_u`, `poem_eps`, `poem_logwealth` and `basic_pred` are not in this file. `weights/...npz`: `bn` f32 [32, 3, P], no `basic_bn`.
- `estimates.jsonl` keeps its fields. With AETTA off, `aetta` is `NaN`, `aetta_random_seed` is `null`, and `aetta_passes` in `manifest.json` is 0.
- **POEM, one pass:** `extras/poem_grid/<model>/seed<S>/<block>.jsonl`, 40 lines with the fields of `cells.jsonl`: the 32 conditions with `poem`, then conditions 0 to 7 with `poem_basic`. `<block>.npz`: `condition` text [32], `fa_pred` u8 [32, 2000], `fa_conf` f32 [32, 2000], `fa_entropy` f16 [32, 2000], `poem_u`, `poem_eps`, `poem_logwealth` f32 [32, 800], `basic_pred` u8 [8, 2000], `bn` f32 [32, P], `basic_bn` f32 [8, P]. Pools and streams are those of the block in `outputs/`; `draw_sha` proves it.
- **AETTA:** `extras/aetta/<model>/seed<S>/<block>.jsonl`, 128 lines: `condition`, `method` (`frozen`, `tent`, `eata`, `sar`), `aetta`, `aetta_random_seed` (as in F4), `session`. No `.npz`.
- `extras/extras_done.jsonl` names these units too: `part` is `R1p`, ..., `R7a`, `unit` is the block.
- **Results zip:** the files of all sessions in the layout of F8, as if there were one results folder. Each grid job comes from one session. `extras_done.jsonl` is joined. `reports/`, `logs/` and `run_settings.json` of a session stand under `sessions/<A, B, C or D>/`. `status` in `MANIFEST.json` names all 14 run parts; `jobs` says for each job which session made it.

## Corrections of 28 December 2026, about 19:00, from a full reading of the papers, before any cell was computed

The papers of TTA/ALine, MORPHEUS, POEM, the estimators and the rule of Part C were read page by page. No formula and no constant of the code had to change, and no new file has to be stored. `METHODS.md` was corrected. Where the text above differs, this entry holds.

1. **POEM at the rate 0.001 is no fair test.** In the paper's own CIFAR-100-C plots POEM fails at 0.001 with batches of 4; its best rates there are 0.0001 and 0.00001. R5 is never reported for POEM without this statement, and it is read with the other five rates. If R5x is not run, the sentence of B4 ("POEM was not tuned ...") stands next to it.
2. **ALine-S gets a second row:** "ALine-S-style, two lines (H32 and V)". The old row is now called "ALine-S-style, one set H33 (compares clean accuracy)". Both stand in the second table of B2.
3. **Name of the main ALine row:** "TTA/ALine-style (ALine-D formula, our model sets)". The sign rule follows an early version of the second paper; the calibrated thresholds are ours.
4. **ALine is used here with copies of one source model, not with many architectures.** The second paper reports strong lines for both kinds of set. This replaces "ALine lacks the diverse models it was made for" in the limits.
5. **The simple gate called "ATC-style" (H11) is now called "confidence map".** It is a map from mean confidence to accuracy, fitted on labeled cells of the other types. It is not ATC. Its definition stays. The real ATC is one of the published estimators here.
6. **POEM on the grid:** in the conditions without a step the 100-sample delay stops everything, so these cells do not test the method.

## Split of the jobs, refined with the time estimates, 28 December 2026, before any cell was computed

By the hours in section E, session C would need about 5 hours for R5x after its grid jobs, while session B is free earlier. So **R5x is shared**: session B takes stream seeds 3 and 4 after R5, session C takes stream seeds 0, 1 and 2. The other places in the table above stay. The jobs that the table does not name stand at the end of the lists: A: R1a, R3 for model 1. B: R6. C: R2p, R2a. D: R3 for model 2, R7p, R7a. The lists are fixed in the code file `kb100_common.py`. No result of this benchmark existed.

## POEM at the other learning rates becomes a run part of its own, 28 December 2026, about 20:15, before any cell was computed

Decision of the coordinator after the full reading of the papers. **POEM is never reported at the rate 0.001 alone**, because its paper itself shows poor results at that rate. No CIFAR-100-C cell of the run had been computed and no result of this benchmark existed. Where the text above differs, this entry holds.

1. The 25 runs of group `rates` are split into two groups. The runs themselves do not change.

| Run part | Group, name in the files | Runs for each stream, in this order | Streams |
|---|---|---|---|
| **R5p** (new) | `rates_poem` | 10: for each rate 0.00001, 0.00005, 0.0001, 0.0005, 0.005: `poem`, `poem_basic` | 155 |
| **R5x** | `rates_other` | 15: for each of the same rates: `tent`, `eata`, `sar` | 155 |
| **R5x** | `batch4`, as before | 6, batches of 4 | 31, stream seed 0 |

2. **Importance and place.** R5p is as important as R5. Session B does it directly after R5, for all five stream seeds. R5x keeps its places: session B stream seeds 3 and 4 after R5p, session C stream seeds 0, 1 and 2. There are now 15 run parts; `status` in `MANIFEST.json` names them all.
3. **If R5 and R5p are complete,** POEM on the long streams is reported at all six rates in one table. No rate is picked on the results; 0.001 stays the row fixed in advance. The table of Tent, EATA and SAR at the other rates is made only if R5x is complete. The ALine table of B5 holds each candidate whose six rates are complete.
4. **If R5p is not complete,** every POEM row from the long streams carries two sentences: "POEM was not tuned; its paper tunes the rate. The paper itself shows poor results at this rate on this benchmark." No verdict on POEM is then drawn from the long streams. This replaces the sentence of B4 on R5x.
5. POEM is one of the actions of the MORPHEUS-style choice on the long streams, at the rate 0.001. The same caution stands under that table.

## Changes after the review of the code, 28 December 2026, about 21:45, before any cell was computed

Two reviewers read the code. Their findings and what was done are in `REVIEW.md`. No CIFAR-100-C cell of the run had been computed and no result of this benchmark existed. No question, rule, limit or criterion changed. Where the text above differs, this entry holds.

1. **Jobs moved, by times only.** R5p for stream seeds 2, 3 and 4 goes from session B to session A, directly after R1p and before R1a. Session B keeps R5p for stream seeds 0 and 1, directly after R5. So the POEM parts (R1p, R5, R5p) end at about the same time in both sessions.
2. **If a session does not start,** another session may do one of its jobs. The job is then named with its full name in the first cell. A job always comes from one session as a whole.
3. **If the second source model does not pass** its training or its source pass twice, the run goes on with the first model. `models/READY.json` names the failed model, and all its jobs (R2, R7, R3 for this model, R2p, R7p, R2a, R7a) are reported as not run. If the first model fails, nothing is run.
4. **Lost files of the training.** If a file of a trained model is lost before `READY.json` exists, the model is trained again from epoch 1 with the same seed. No cell exists at that time. The attempt is counted in the log.
5. **Packing.** The last cell of the notebooks A to D copies the new files of its session and lists the complete and the missing jobs of all sessions. The zips are made by the notebook FINISH, because the results zip names the SHA-256 of the prediction zips and all three must come from the same packing. A setting in the first cell of A to D can switch packing on.
6. **Code of the extra parts.** Every line of `extras/extras_done.jsonl` gets one more field, `code`: the SHA-256 of the eight code files that made the unit. The analysis compares it with the code zip.
7. **Checks of a session (4b, 7, self-test)** stop the analysis only if this session made at least one of the packed jobs. Failed checks of other sessions are named.
8. **Free space on Drive.** Below 5 GB there is a warning before every job; the run stops only below 1 GB. This replaces the last sentence of A4 on space.

## Analysis code, fixed before any cell was computed, 28 December 2026, about 22:00

Added after the code zip was built, so this entry stands only in the copy of the repository. No CIFAR-100-C cell of the run had been computed.

SHA-256 of the analysis files, 2026-12-28:

    41a6a188ad11d5878902a630053002b2cf3a2b76e0a99fe90481646bd1d36df3  docs/research/kbound/scripts/analyze_current_policy_cluster_inference.py
    ef8ee89da00bbaee256ce27c90cf07f9bd3ad13a592b8323ea9f94b526bb53aa  experiments/kbound/cifar100c_second_benchmark/analysis/analyze_cifar100c.py
    e10ca54a49fddd77788fa73ae2d1e1a34edb31d05f8b8ec7859bdf2cac149084  experiments/kbound/cifar100c_second_benchmark/analysis/c100_base.py
    5a337e26e042a106cc55e215f84013d346dbbcdb4cdafae8be70bc9f79be7d19  experiments/kbound/cifar100c_second_benchmark/analysis/c100_cag.py
    845400e1e781b1cee90e5f8188cabbf7ad241683479c2aa96348879a94492b15  experiments/kbound/cifar100c_second_benchmark/analysis/c100_data.py
    255733b77293712d65cfd13e89d35396d2cd5d9f361a807195d19812c719b6c1  experiments/kbound/cifar100c_second_benchmark/analysis/c100_gate.py
    204b875f8cff9e42dcf1df5960e49be1b983d4084118f8e319cdf439bfe0946b  experiments/kbound/cifar100c_second_benchmark/analysis/c100_methods.py
    ea3aef1f8f63c7083036ae599c14442751c3e287e4c3480eb6d57efea554a931  experiments/kbound/cifar100c_second_benchmark/analysis/c100_report.py
    c429cabcafbba8b2e6dfd56bf54899240efc21aa42776bc239e03af4e1653511  experiments/kbound/published_baselines_cifar10c/analysis/analyze_baselines.py
    067f963df59261f1250534e3258cd11d04c62098e6bb6a27b62a48e8e3a9b678  experiments/kbound/published_baselines_cifar10c/colab/pub_scores.py
    84a9b3b3d098ce6e6c5241d19817ff7b71ade3f031202a012baf0883da165df2  experiments/kbound/replication_cifar10c_sources/analysis/analyze_replication.py
    cfe8766a3fb5b660a1b3408ebd710d5111e8351a3a09866548c5c8242f0f1247  experiments/kbound/replication_cifar10c_sources/colab/check_against_saved.py
    95e68f6ee8ce1b621d7207e750c98ca38acfb21f2d702f5727093520ba0565d9  experiments/kbound/replication_cifar10c_sources/colab/kb_common.py
    66ba1f55603b0226e6ecc2a0abddb0e877bb79e4867865aff264d9837bcfb573  experiments/kbound/revision_r1/e1_coverage_factorial.py
    3e44686a8ad00649b0f2089fc17e6a875a2f2aefd6a9e24103db0a1020c50a2a  experiments/kbound/revision_r4_rule_comparison/rule_comparison.py
    448aa61183ba085cd710f4d68a4b313566886885013bcf92520aea725301a326  experiments/kbound/revision_r5_paper_support/s7_unseen_type_designs.py
    7610aa0c31f5d4119f810d8fa818b33cabe0afe1608df74c517fcb3dea762c85  kga/__init__.py
    937e21419b8335c24fde86de74ecc67c65e63c5ae41a960bfefa493cc291ef9f  kga/_validation.py
    b2911cbed9fd15de6efc1c512cf2ae674d67b1e5af5b3150201e81aa31e091bf  kga/_version.py
    1e990c0a43097a2abf2ffaf41224c2c1b8bf66add94c19873f5f6e4da332a69a  kga/assumptions.py
    76fa5a666353d98d65acfeb4734d952d127a659dafca63dccd1bee2050308d56  kga/benefit.py
    37c22db4fb59aef353c24f3375fcee1b256cc2e40621917d4882ebcc9f505590  kga/calibration_value.py
    900fc37c4a9c8774e5f092bf359bea931e469ac66566eaa3ef3e5a1350f1bdc5  kga/certificate.py
    a82b16337e12f469f09b732caaa7c8305ff05edac8713fe2f4b2d12ff33ec5ac  kga/crossfit.py
    26a722c07ee9bcd19c497ad5ed82cd4b58f0299f9801969b57462d4773776138  kga/evidence.py
    21aa44db37070e3322ddcbdbf261c992d61c9c845b46d51bcb5c1e6e3f6710fa  kga/frontier.py
    b114371c7f24b42fa22fb0b727fcec66e2e53bcacf067cac8c11c6b2cd2cc929  kga/gateway/__init__.py
    d367abb6e78b554fc0b64b41aa365855db73b8c9f25e886b3a9976f1370cf20e  kga/gateway/async_gateway.py
    369e3864d7b4befc77c51f3fbf51626401309fcf5d47d035d3f0890dcd47e464  kga/gateway/interface.py
    678330ce3f10d6e939b28424e1d8eeb84ce1f52edd61f9d069e43ef5cc4dbb3a  kga/gateway/modes.py
    61a25fb715872cffe81fcb4c53d48581d1f5652fcdc6251541a591e26a1bacd5  kga/gateway/safe_gateway.py
    720b840bec538a58c75e0645ce5604200a9be347562794b0902885eb573515b7  kga/guards/__init__.py
    a459c75d4f327887c326a727498b8937b34daeba5e4e77ba03e789b145fff0b0  kga/guards/circuit_breaker.py
    39ac8ad1e43f5c6ff72fd0bf2c294522a17852159a9c92eef15aca59a87356d8  kga/guards/evidence_support.py
    345186f12cbf5b8dcd4cc438d118476fc9c96fa8b6be435f54c82d642bb56a5e  kga/guards/numerical_health.py
    e576fe544c2b7d690ce8787d2caa3d04be72b05fcb93d4ba6142f0d3c538d886  kga/guards/state_backend.py
    1c4e5a1fec291d51ccc1ed9818eace41a60cd07714eaea4b98f2b68c598996ca  kga/guards/streaming_monitor.py
    dac550baf406eb78d325df35145a5b58fc7708a14bb704772255adee61b96164  kga/integrations/__init__.py
    6871b28b35bf9f742c049aa208816244845d238fb39f98c12f0d916249274692  kga/integrations/torch_adapter.py
    838e09096d44f678b5783a6b840ac855dd6ba1c77af531df6a1b3859205d72c3  kga/kga.py
    560df71ce7a5296d41ccbf90507b7e9dbaabd8f3eec10c6eafcab8fe341d64ba  kga/observability/__init__.py
    a23d11b897cbf196c22605b3f9657830516ca45c558f6708085b0d2c0e5945ad  kga/observability/audit_logger.py
    b9b7870e7965a31fdedf731b33cd01244fa244a4a7fd453cefebbba32c957502  kga/observability/metrics.py
    93152a5b1e8c66d392b9e09b3f28e490591da8f187497d1ef5a4826d5f0d4fce  kga/policy.py
    efe60f84dec4fb18a1f4507636264ea3e05b3a4923d957b2af0420f717c4c90b  kga/population_transfer.py
    a878670a289b1c116ccc02564dbe5dc11a6c49f338e8db0d72f6a0832d661a36  kga/registry/__init__.py
    e7918c516217e9a985f0f701d38cb2a789a77c7a87baded63d97542a3bfd2dc8  kga/registry/sealed_protocol.py
    2ce4d65a105c62749c77392ee4c059275ede787205a67006286f11a994220234  kga/routing.py
    fc3288b6ce4494de836d744da847612bdd34531588a8e917ddb69e8ee7474068  kga/sensitivity.py

READING 1 | 2026-12-29 | finished: R0, R1, R1p | still to be run: R5, R5p, R2, R5x, R1a, R7, R3, R6, R2p, R7p, R2a, R7a | not run: none | stream seeds: resnet18_s201 = 0 1 2 3 4

READING 2 | 2026-12-30 | finished: R0, R1, R1p, R5, R5p, R2, R5x, R1a, R7, R3, R6, R2p, R7p, R2a, R7a | still to be run: none | not run: none | stream seeds: resnet18_s201 = 0 1 2 3 4; vgg16bn_s202 = 0 1 2 3 4
