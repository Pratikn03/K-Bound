# Protocol: the K-Bound gate on ImageNet-R

Version 1, 27 December 2026. It replaces PROTOCOL_DRAFT.md and takes in the review SCEPTIC_VALIDITY.md; the last section answers that review point by point.
Written after some development cells had been computed (1.6, 3.9) and before any confirmatory cell. It takes effect when LOCK part 1 is written (section 9).
Paths are relative to the repository root. File names in brackets are the code that defines a step. The runner is `gen_cells.py` and the image list is made by `prepare_images.py`, both in `experiments/kbound/natural_imagenet_r`.

**In one paragraph.** We test whether the paper's gate, KGA, selects useful updates on a natural shift. Images of ImageNet-R fall into 15 rendition types. Three types serve only to choose between two predeclared adaptation strengths. The other 12 types are the confirmatory benchmark: 288 cells for each of Tent, EATA and SAR. Each type is scored by a gate that never saw it. The primary outcome is KGA's regret against the better of always adapting and always freezing.

**Decisions of the authors, 27 December 2026, before the pilot:**
1. The PRIMARY gate is D2 (6.4): the paper's predictor, calibration share and radius rule, with the scored type absent from fitting and calibration. It is not exchanged afterwards.
2. Besides the radius from held-out types (D3), KGA with the SCALED radius, as defined in Section S23.12 of the paper's supplement, is a predeclared SECONDARY rule. The stated expectation is that a single radius may be set by the large harmful cells and leave the gate abstaining on cells with gains of a few points.
3. One worker process, because a 400-image pool scored in one batch needs about 8 GB of GPU memory on a 16 GB machine. Two replicates.
4. The weights are torchvision IMAGENET1K_V1, the file on the machine.

## 1. Question and scope

1.1. Question: does KGA select useful updates on a natural shift when the benchmark contains both helpful and harmful cells?

1.2. One source model: torchvision ResNet-50, weights file `resnet50-19c8e357.pth` (torchvision IMAGENET1K_V1; SHA-256 `19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097`). It is not trained further.

1.3. One dataset: ImageNet-R, 30,000 images, 200 classes (archive SHA-256 `18c6bf493b39a0d975d48e587437f562caab9c52ae6327dcfa9dd8eb54aa1b52`).

1.4. Three candidates: Tent, EATA and SAR, called unchanged from `docs/research/kbound/scripts/cifar_tent_mps_v2.py` (SHA-256 `485b73fe1e79836c24c2a30f6cd6336e846037afa265f8657c0f92ecd0f72a2b`), with the defaults of the ImageNet-C study:
- all BatchNorm weights and biases are adapted, and every cell starts from a fresh copy of the source model;
- Tent: Adam on the mean entropy;
- EATA: Adam, entropy threshold 0.4 ln K, Fisher weight 2000, no redundancy filter;
- SAR: SGD with momentum 0.9 inside SAM, rho 0.05, threshold 0.4 ln K, reset when the moving average falls below 0.2, all layers, no separate SAR learning rate.

1.5. Departures from the paper's ImageNet-C study, all stated in the paper:
- V1 weights instead of V2;
- 200 logits instead of 1,000, so 0.4 ln K = 2.119;
- 4 stream batches instead of 8, as in the CIFAR-10-C grid;
- two adaptation strengths and two batch sizes instead of one of each, as in the CIFAR-10-C grid;
- an evaluation pool disjoint from the stream, as in the CIFAR-10-C grid;
- the scored type is absent from calibration (6.5);
- stream batches that require a gradient, because of the software defect described in 3.13. The imported generator does not do this by itself. Whether the defect touched earlier runs of the project is not examined in this protocol.

1.6. Earlier use of ImageNet-R in this project, to be disclosed. This is a pre-specified study, not a first look and not a blind one. (Folders are under `experiments/kbound`.)
- `results/imagenetr_kbound_light_mps_internal` (V2 weights, all types pooled) holds outcomes for the same three adapters. The update helped in 248 of 288 cells. For the online versions: Tent 40 of 48, EATA 46 of 48, SAR 34 of 48.
- `results/imagenetr_kbound_debug_mps` holds a smaller run at learning rate 0.004: EATA helped in 12 of 12, SAR in 6 of 12, Tent in 4 of 12.
- `results/win_finder_imagenetr_rxrx1_v1` and `_v2` searched gate variants for favourable results on the first set.
- `results/natural_win_v1_imagenetr` and `results/imagenetr_protocol_d_multiseed_v1` used other candidates; the second is a panel of the paper.
- Before writing this protocol its author had access to: the counts above; their breakdown by strength and batch size; and, from the public files of arXiv:2612.34865, the mean gain of the best of ten updates for each rendition type. No result by type for our three adapters was known. The grid, the two learning rates and the use of rendition types were chosen with this knowledge. The development types follow alphabetical order and were not chosen from it. Confirmed on 27 December 2026 by the analyst who ran this study on the authors' instruction: the grid, the two learning rates (both already used in the paper) and the use of rendition types were chosen with that knowledge; the development types are the first three eligible types in alphabetical order and were not chosen from any result.
- Three development cells were computed with the defective gradient before the defect was found; in them SAR lost about 45 points; they are discarded.
- A first run of the pilot, started before the defect was found, was also stopped and discarded. Its cells come on top of these three. It had written 21 cells when it was stopped. The benefits of nine discarded cells were looked at: the three cells of the first test and the first six cells of this run (the mild and the aggressive condition of `art`, batch 16, iid). In all three SAR cells among them SAR lost 41 to 45 points; with the corrected gradient the same cells give +1.5 to +4.0 points. The other 15 discarded cells were not opened.
- The four decisions at the top of this protocol were taken before any cell of this study was computed, and none was changed afterwards. After the SAR losses under the defect had been seen, the analyst considered adding the IMAGENET1K_V2 weights as a further pilot variant; when the cause proved to be the gradient defect the idea was dropped and decision 4 stayed as it was.
- After the pilot, its benefits were inspected by adapter, strength and composition (shares, means and single values), in addition to the shares that 5.3 uses. No gate, regret or radius was computed on them. The analyst then considered adding a verdict for the three candidates pooled; it was NOT added, and sections 6 and 7 are as they were written before the pilot ended.

All discarded cells are kept in `records/invalid_gradient_defect` and are used nowhere.

1.7. Credit. The idea of obtaining a mixed natural benchmark by crossing the rendition types of ImageNet-R with class priors and batch sizes comes from arXiv:2612.34865, read before this design was made. Batch size and class composition were already factors of the paper's CIFAR-10-C grid. The two studies measure different things: they score the images the update was fitted on, we score other images. Their numbers and ours are not compared.

## 2. Images and groups

2.1. The group of an image is the file-name prefix before the last underscore. The dataset's README calls it a noisy indicator of style, so the paper says "rendition type given by the file name".

2.2. Byte-identical files (same SHA-256) are handled first. If the copies carry different class labels, all copies are removed (48 pairs). If they carry the same label, the first path in alphabetical order is kept (11 pairs). This removes 107 files and leaves 29,893.

2.2b. Near-copies are then removed with a fixed script that uses no label and no model output to find them (`prepare_images.py`). Two images match if their 256-bit difference hashes are at most 12 bits apart and their mean absolute difference at 32 x 32 pixels is at most 8 grey levels; flat images (standard deviation below 8) are not matched. The class folder is used only to decide which copy to remove:

| Pair | Pairs found | Rule |
|---|---|---|
| in different types | 20 | both removed |
| in one type and one class | 78 | first path kept |
| in one type, different classes | 1 | both removed |

This removes 115 more files (some files are in more than one pair) and leaves **29,778** images. No remaining pair meets the matching rule. Copies that the rule does not detect may remain, so the paper says "no detected near-copy crosses a type boundary".

2.3. A type is eligible if both conditions hold after 2.2 and 2.2b:
- at least 10 classes have 10 or more images;
- at least 400 images remain for the evaluation pool after the largest possible stream side is set aside. That side is the larger of 64 images and (half of the largest class, rounded down, plus 10).

2.4. All 15 types are eligible. The tightest is sticker, with 441 images left and 12 classes. These limits were set after the image counts were known. They depend on counts only.

2.5. DEVELOPMENT groups are the first three eligible types in alphabetical order: **art, cartoon, deviantart** (7,372 images).

2.6. CONFIRMATORY groups are the other 12: **embroidery, graffiti, graphic, misc, origami, painting, sculpture, sketch, sticker, tattoo, toy, videogame** (22,406 images).

Counts from `kept_images.json`:

| Type | Images kept | Classes with 10 or more | Largest class | Left for the pool (2.3) |
|---|---|---|---|---|
| art (dev.) | 1521 | 60 | 44 | 1457 |
| cartoon (dev.) | 3692 | 124 | 81 | 3628 |
| deviantart (dev.) | 2159 | 80 | 99 | 2095 |
| embroidery | 720 | 23 | 36 | 656 |
| graffiti | 940 | 32 | 53 | 876 |
| graphic | 632 | 16 | 24 | 568 |
| misc | 5640 | 94 | 203 | 5529 |
| origami | 547 | 18 | 33 | 483 |
| painting | 2828 | 100 | 67 | 2764 |
| sculpture | 1194 | 41 | 55 | 1130 |
| sketch | 4601 | 197 | 37 | 4537 |
| sticker | 505 | 12 | 27 | 441 |
| tattoo | 1940 | 55 | 106 | 1876 |
| toy | 1507 | 60 | 45 | 1443 |
| videogame | 1352 | 48 | 57 | 1288 |

## 3. The cell

3.1. A *condition* is one type, batch size, composition, strength and replicate, written `<type>|b<batch>|<composition>|<strength>|r<k>`. A *cell* is a condition with one candidate. The three candidates of a condition share the stream, the pool and the frozen accuracy.

3.2. Random numbers: one `numpy.random.default_rng` per condition. Its seed is the integer value of the first 8 bytes (big-endian) of SHA-256 of `kbound-imagenet-r-v1|<condition>`. Draws are made in the order: dominant class, split of that class, stream images, stream order, pool. For `iid` the first two are not drawn. Images are listed by path in alphabetical order before any draw.

3.3. Images: convert to RGB, resize the shorter side to 256 (bilinear, antialiased), center crop 224, stored as 8-bit arrays; then ImageNet mean and standard deviation.

3.4. Model output: the 200 logits of the ImageNet-R classes, selected from the 1,000 (`Masked` in the runner). `num_classes` = 200 everywhere.

3.5. Adaptation stream: 4 batches of size b, so n = 4b images, all from the condition's type, composed as in section 4.

3.6. Evaluation pool: 400 images drawn uniformly without replacement from the images of the same type that are not in the stream. With a dominant class, its whole stream half (4.3) is excluded too. The pool follows the class mix of the type and is not class-balanced.

3.7. Accuracy is the ordinary share of correct top-1 predictions among the 200 classes on the 400 pool images.
- Frozen accuracy a0: stored BatchNorm statistics.
- Adapted accuracy aA: statistics of the pool, scored as one batch of 400, as in the paper's code.

3.8. Benefit: B = aA - a0. It combines new normalization statistics with the gradient updates. The stream's batch size affects only the updates, not the statistics used for scoring.
For every cell the runner also records **n10**, the images that only the adapted model gets right, and **n01**, the images that only the frozen model gets right. Then B = (n10 - n01)/400.

3.9. Features: the 11 values of the paper's `evidence_vector` on the 400 pool images without labels: pre_entropy, pre_conf, pre_pbal, post_entropy, post_conf, post_pbal, pbal_drop, entropy_drop, frac_highconf, marginal_KL, update_norm.
Each model scores the pool once. Accuracies and features are computed from the stored logits with the formulas of `acc_on` and `evidence_vector`. On nine development cells both accuracies and all 11 features were compared with direct calls of the two functions, and the difference was exactly 0.

3.10. Control, recorded for **every condition**, development and confirmatory: accuracy a_bn of the source weights with the statistics of the pool and no gradient step ("statistics replacement alone"). It enters no gate and no verdict. How it is reported is fixed in 8.1.

3.11. Record fields: `benchmark, method, group, batch, composition, strength, replicate, condition, variant, seed, rng_seed, B, a0, a_adapted, a_bn, n10, n01, Z, Z_names, dominant_class, n_distinct_stream_images, stream_ids, pool_ids, steps, lr, n_updates_nominal, seconds, gradient_guard, versions`. Image ids are relative to the image folder. `seed` is 0 for all cells. `variant` is S1 or S2 for aggressive cells and `shared` for mild cells. `gradient_guard` is the largest relative difference found in 3.13.

3.12. A cell with a non-finite feature is kept, with B computed from the predictions as they are. It is left out of all fitting and calibration, for every rule. Every gate and every fitted or simple rule serves the frozen model on it, it counts as not included, and always adapt receives its B. The fixed policies of 6.7 (rules 5 to 8) act on it as on any other cell. The number of such cells is reported.

3.13. **Gradient guard.** The Apple-GPU build of torch 2.5.1 computes a wrong gradient for the first BatchNorm layer when nothing before that layer requires a gradient. This is the case here, because the first convolution is frozen. On this model the gradient of that layer's weight was off by a factor of 3 and that of its bias by a factor of several thousand; the other layers agreed with the CPU to 0.3%.
- *Remedy.* The runner hands the adapters stream batches that are marked as requiring a gradient. The backward pass then starts before that layer, and CPU and GPU agree to 0.2%. The adapters' code is unchanged, and they never use the gradient with respect to the images.
- *Check.* At every start, before any cell, the runner computes the gradient of the mean entropy on the first 16 and on the first 8 art images (the two stream batch sizes) on the CPU and on the GPU, with the batch marked in the same way. It stops if the gradient of any adapted parameter differs by more than 2% in relative norm or is not finite. The pilot ran with a first version of this check (16 images only, and a comparison that a non-finite value could pass); the corrected check was run on the same machine after the pilot and passed at both sizes (largest difference 0.31% at 16 images and 0.41% at 8), which covers the pilot's cells as well.
- *Limit.* The check covers the first gradient at the source weights. It does not repeat the comparison at later updates or for SAR's second pass.
- *Earlier cells.* Cells computed before the remedy are discarded (1.6).
- *Repeatability.* Nine cells were computed twice with the remedy, in a test run and in the pilot: the counts, the benefit and all 11 features were identical.
- *Runner versions.* After the pilot and before LOCK part 1 the runner was changed as an independent review asked (`protocol/GENERATOR_REVIEW.md`): the check above; more hashes compared with the lock (class index, image preparation, protocol, pixel cache, library versions); the pixel cache compared with the kept-image list; a restart that drops an unfinished last line and refuses duplicates. The review found that none of these changes the outcome of a cell. The version that produced the pilot is kept as `records/gen_cells_as_run_for_pilot.py`; both hashes are in LOCK part 1.

## 4. Grid

4.1. Batch size: 16 and 8. The paper's third size (200) does not fit the small types. Size 64 fits but is by far the most expensive and is not used.

4.2. Composition: the paper's three.
- `iid`: n images drawn uniformly without replacement from the type.
- `imbalanced`: floor(0.85 n) images of one dominant class (54 of 64, or 27 of 32) and the rest drawn uniformly without replacement from the other classes of the type.
- `single_class`: all n images from one dominant class.

4.3. Dominant class: drawn uniformly from the classes with at least 10 images in the type. A random half of its images (rounded down) forms the stream half, and dominant-class stream images are drawn from it **with replacement**. The other half stays available to the pool. Repeated images are therefore part of these streams, as in the paper's CIFAR-10-C runner; ImageNet-R has too few images per class to avoid it. The number of distinct images is recorded.

4.4. The stream is shuffled once, cut into 4 batches, and passed over repeatedly in that order.

4.5. Strength:
- `mild`: 10 passes at learning rate 0.001 (40 updates);
- `aggressive`: 50 passes (200 updates) at the learning rate chosen in section 5.

The update counts are nominal: EATA and SAR skip a batch in which no image is below the entropy threshold.

4.6. Replicates: r0 and r1, with new streams and new pools. There is one series of streams (seed 0).

4.7. Size: 2 batch sizes x 3 compositions x 2 strengths x 2 replicates = **24 cells per group and candidate**. Confirmatory total: 288 cells per candidate, 864 in all, 288 conditions.

4.8. Computing time: **to be measured in the pilot**. One worker process is used.

4.9. Order: all r0 conditions, then all r1 conditions; within a replicate, types and then condition names in alphabetical order. Each finished cell is saved and never recomputed. An interrupted run resumes at the first missing cell; the stream and pool of its condition are rebuilt from the condition's name.

## 5. What the development groups decide

5.1. Only one thing is chosen: the learning rate of the `aggressive` level. Two variants are declared, both already used in the paper:
- **S1**: 0.0025 (CIFAR-10-C grid);
- **S2**: 0.004 (ImageNet-C study).

Both were used before on ImageNet-R with all types pooled (1.6), S1 in the larger run and S2 in the smaller one. Those pools included images of the confirmatory types, so the choice of these two options is not informed by the development types alone.

5.2. Pilot: replicate r0, three development types, three compositions, both strengths, one batch size per combination, to keep the pilot short:

| | iid | imbalanced | single_class |
|---|---|---|---|
| art | 16 | 8 | 8 |
| cartoon | 8 | 16 | 8 |
| deviantart | 8 | 8 | 16 |

The mild cells are shared by S1 and S2. The aggressive cells of S1 and S2 use the same streams and pools. Each variant thus has 18 cells per candidate. The pilot has 18 conditions and 81 cells.

5.3. Criterion: for each variant and candidate, take the share of its 18 cells with B > 0 and its absolute distance from 0.5. Average the three distances. The variant with the smaller average is used. If the averages are equal, S1 is used.
This rule deliberately seeks a setting with both helpful and harmful cells. The share of helpful cells in the confirmatory grid is therefore a property of the chosen design. It does not estimate how often adaptation helps on ImageNet-R or in use. The paper says this wherever it reports the share of helpful cells.

5.4. No gate, regret or radius is ever computed on development cells. They join neither fitting nor calibration, because the pilot covers only part of the grid.

5.5. Loading check on the development types only: frozen accuracy over all their images must lie between 20% and 50%. The runner reports the value; the person running it applies the limit. Outside this range the study stops until the loading error is found.

## 6. Confirmatory analysis

6.1. No confirmatory record is read, and no gate, regret or summary of B is computed, until all 288 conditions are saved (exception: 9.5) and LOCK part 2 is written. The runner prints progress only.

6.2. Every gate is fitted separately for each candidate. When type t is scored, all 24 of its cells are absent from fitting and calibration. The other 11 confirmatory types supply 264 cells.

6.3. Predictor of D2 and D3: `GradientBoostingRegressor(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)`, alpha = 0.10, exact-rank radius.

6.4. Three KGA gates. The first two come from `held_out` in `experiments/kbound/revision_r5_paper_support/s7_unseen_type_designs.py`, with the rendition as its `type`.
- **D2: KGA, usual radius (PRIMARY).** The 132 condition groups (a condition without its replicate tag) are put in hash order; the first 40 (80 cells) calibrate and the other 92 (184 cells) fit. The radius is the 73rd smallest of 80 residuals.
- **D3: KGA, radius from held-out groups (secondary).** Each of the 11 types is left out in turn, and the radius is the 239th smallest of the 264 residuals. The predictor is fitted on all 264 cells.
- **DS: KGA, scaled radius (secondary).** The rule of Section S23.12 of the supplement, obtained by calling `build_folds` (by type), `calibrate_fold` and `decide` of `kga/calibration_value.py` unchanged, as part C of `s8_other_panels_and_corrections.py` does, with the configuration in `docs/research/kbound/next_phase/calibration_value_protocol.json`; the arm is `scaled_cell_alpha0.1`.
  - The 132 condition groups are put in hash order: 33 (66 cells) calibrate, 33 (66 cells) tune, and 66 (132 cells) fit. The tuning cells play no part in this rule.
  - Its predictor is its own: 100 trees, depth 2, learning rate 0.05, no subsampling, random state 20260921.
  - A second model of the same kind learns the log absolute error from three-fold out-of-fold residuals of the fitting cells. The predicted scale s is limited to 0.001 to 1.
  - The conformal factor q is the 61st smallest of the 66 calibration values |residual|/s, and the radius of a cell is q times its s.
  - DS therefore differs from D2 in the predictor and in the number of fitting cells, not only in the radius. To show how much is due to the radius, the constant radius of the same fit (`constant_cell_alpha0.1`) is reported in one row for disclosure, with no verdict.

If cells are left out under 3.12, the group shares and exact-rank formulas are applied to the cells that remain, and the ranks used are reported.

6.5. D2 uses the paper's predictor, calibration share and radius rule. Unlike the paper's primary design, the scored type is absent from calibration. The authors fixed D2 as primary on 27 December 2026, before the pilot. The paper has already found that this radius covers too little on unseen corruption types. The study can therefore fail on inclusion, and that would be reported as a confirmation of the known limit. The primary design is not exchanged for D3 or DS afterwards.

6.6. The random-cell design (D1) and the random type divisions (D3b) are not reported: D1 does not hold out the scored type, and D3b is only a by-product of the imported function.

6.7. Rules compared, on the same cells:

| No. | Rule | Outcomes it uses for scored type t |
|---|---|---|
| 1 | KGA, usual radius (D2) | 184 cells to fit, 80 to calibrate |
| 2 | KGA, radius from held-out groups (D3) | 264 cells |
| 3 | KGA, scaled radius (DS) | 132 to fit, 66 to calibrate |
| 4 | Point rule: ADAPT if the D2 prediction is > 0; the same rule with the D3 and DS predictions is given beside it | as the gate it belongs to |
| 5 | Always adapt | none |
| 6 | Always freeze | none |
| 7 | Fixed policy per candidate: always adapt on type t if the mean B of the other 11 types is > 0, otherwise always freeze | 264 cells |
| 8 | Fixed policy per setting: for each candidate, strength and batch size, always adapt on type t if the mean B of the other 11 types in that setting is > 0, otherwise always freeze | 264 cells, 66 per setting |
| 9 | Confidence gate | none |
| 10 | Entropy gate | none |
| 11 | Drift/KL gate | 264 cells |
| 12 | ATC-style gate | 264 cells |
| 13-16 | Tuned one-feature thresholds: confidence drop, entropy drop, marginal KL, pbal drop | 264 cells |
| 17 | Cost-weighted gate at harm weights w = 5 and w = 20: ADAPT if prediction > radius x (w - 1)/(w + 1), with the D2 prediction and radius | as rule 1 |

- Rule 8 does not use the composition, because a user does not observe it. The user does know the strength and the batch size.
- Rules 9 to 16 come from `comparators` in the s7 file. Rules 11 to 16 use all 264 cells of the other types, while the D2 predictor is fitted on 184.
- Rule 17 is the paper's; the paper fitted it with a different regressor, and here it uses the primary gate's predictor.

6.8. Measures, per candidate and pooled over the three candidates (gates stay separate):
- regret: mean of max(B, 0) - B x [ADAPT], in percentage points;
- ADAPT count and share; for KGA also FREEZE and ABSTAIN;
- false ADAPT (ADAPT with B <= 0): count, share of the ADAPT decisions, and share of all cells; and the number of these that are clearly harmful in the sense of 7.2;
- inclusion: share of cells with |prediction - B| <= radius, overall and by type (rules 1 to 3);
- mean radius;
- for w = 5 and 20, the weighted loss w x max(-B, 0) x [ADAPT] + max(B, 0) x [not ADAPT], for all rules.

Counts of cells are descriptive. No interval or test treats cells, replicates or candidates as independent. (The exact test of 7.2 concerns the images of one pool and only labels a cell.)

6.9. Gap = regret of the other rule minus regret of KGA; positive favours KGA. It is computed for every other rule and for each of the three KGA gates. For rule 17 the gap in weighted loss is computed in the same way. The gap against rule 8 is given with both intervals, and so are the gaps against always adapt and always freeze **within each strength**.

6.10. Two 95% intervals for every gap, always shown together:
- percentile bootstrap over the 12 types, 10,000 replicates, seed 20261227, decisions held fixed (`gap` in s7);
- Student t over the 12 type means, 11 degrees of freedom, factor 2.201 (`record` in `s10_few_cluster_intervals.py`).

"Excludes zero" means that both ends lie on the same side of zero by more than 1e-9 points. In pooled results a type is still one unit. Intervals are not adjusted for multiplicity, and the paper says so. They ignore the variation from refitting the gates.
With 12 types both intervals can cover less than 95%. For each gap we also give the number of types with a positive gap, and the smallest and largest gap when one type is left out. If leaving out one type changes the sign of a gap, the text names that type. This is descriptive and changes no verdict.

6.11. Descriptive tables, with no test:
- share of cells with B > 0, B = 0 and B < 0, clearly helpful and clearly harmful cells (7.2), share with |B| > 2 points, and mean B, each by candidate, type, batch size, composition and strength;
- the split of B into a_bn - a0 and aA - a_bn;
- the number of cells with update_norm = 0;
- the mean pairwise overlap of the 24 pools of each type. From the image lists alone it is 79% for sticker, 73% for origami, 63% for graphic, 56% for embroidery, 43% for graffiti, 34% for sculpture, 30% for videogame, 26% for toy, 21% for tattoo, 14% for painting, 9% for sketch and 7% for misc.

6.12. Software: Python 3.12.13, torch 2.5.1, torchvision 0.20.1, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.0, Apple GPU (MPS). The paper's primary results used scikit-learn 1.8.0; a few decisions near a boundary can differ between the two.

6.13. The analysis script is written and tested on stored CIFAR-10-C records or invented data, never on records of this study, and is locked by LOCK part 2 before any confirmatory record is read. The tests include an invented record with a non-finite feature and check every rule of 3.12; the imported functions do not handle missing values, so the script must remove such cells before calling them. The script checks on every cell that B = (n10 - n01)/400 and stops otherwise.

## 7. Outcomes fixed in advance

7.1. PRIMARY outcome, for each candidate: the regret gap between the better fixed policy and KGA with the usual radius (D2) on the 288 confirmatory cells. The better fixed policy is always adapt or always freeze, whichever has the lower regret on these same cells. This favours the comparator, since a user would not know which one it is.

7.2. **Mixed benchmark.** A cell is *clearly helpful* or *clearly harmful* if the one-sided exact binomial test on n10 against n01 (probability 1/2, n10 + n01 trials) gives p <= 0.05 in that direction. A cell with n10 + n01 = 0 is neither. A candidate's benchmark is mixed if all three hold:
- (i) at least 15% of its cells (44 of 288) have B > 0 and at least 15% have B < 0;
- (ii) at least 10% (29 of 288) are clearly helpful and at least 10% are clearly harmful;
- (iii) the clearly helpful cells come from at least 4 types, and so do the clearly harmful cells.

Otherwise it is not mixed. If no cell had a true effect, at most about 5% would be expected to be "clear" in each direction. This is decided first.

7.3. Verdict for each candidate. Exactly one applies:

| Verdict | Conditions |
|---|---|
| NOT INFORMATIVE | Not mixed |
| STRONG SUCCESS | Mixed; (a), (b) and (c) hold |
| PARTIAL SUCCESS | Mixed; (a) holds; (b) or (c) fails, and the failed one is named wherever the verdict appears |
| INCONCLUSIVE | Mixed; the primary gap is positive (above 1e-9 points); (a) fails |
| FAILURE | Mixed; the primary gap is zero or negative. If both intervals lie below zero, the text says that KGA is worse than the fixed policy |

- (a) The gaps against always adapt **and** against always freeze are positive, each with both intervals excluding zero.
- (b) KGA chooses ADAPT on at least 29 cells (10%), and at most 10% of these decisions are false. The 10% limit is our criterion, not a guarantee of the method.
- (c) Inclusion is at least 85%.

The word "success" therefore always means lower regret than both fixed policies with both intervals above zero.

7.4. The accepted inclusion band is 85% to 100%, around the nominal 90%. Above 95% the text says that the intervals are wider than needed.

7.5. If KGA never chooses ADAPT, its regret equals that of always freeze. The primary gap is then zero or negative, so on a mixed benchmark the verdict is FAILURE. The share of false decisions in (b) is reported as undefined.

7.6. NOT INFORMATIVE means that no claim about selection is made for that candidate, whatever its regret. The paper reports which part of 7.2 failed, in which direction, and by how much.

7.7. Statement for the whole study:
- "KGA selected useful updates on ImageNet-R" may be written only if at least two candidates are STRONG SUCCESS and none is FAILURE.
- In every other case the paper gives the three verdicts by name and makes no general statement. A single success is described as one of three candidates, without adjustment for multiplicity.
- If all three are NOT INFORMATIVE, the reviewer's request for a mixed natural benchmark remains unmet, and the paper says so.
- If KGA's regret is not below that of the per-setting policy (rule 8), the same sentence that states a success says so.
- Any sentence that reports a success also names every rule of 6.7 with lower regret than KGA, including the point rule and the tuned thresholds, with its number of false ADAPT decisions.
- The three candidates share streams and pools, so agreement between them is not independent confirmation.

7.8. The same verdict table is computed for D3 and for DS and marked as secondary. Neither can replace the primary verdict. If a secondary verdict differs from that of D2, both are given in the same sentence, D2 first. The statement in 7.7 depends on D2 only.

7.9. Expectations, recorded for comparison and used for no choice:
- EATA is likely to be one-sided (mostly helpful); harm is most likely for Tent and SAR under aggressive adaptation on single-class streams;
- the point rule is likely to have lower regret than KGA, with more false ADAPT decisions;
- inclusion of the usual radius is likely to be below 90%;
- a single radius (D2, D3) may be set by the large harmful cells and leave the gate abstaining on cells with gains of a few points. By 7.5 this can end in FAILURE. DS is included for this reason, as a secondary rule.

## 8. Reporting

8.1. Reported in every case: all three candidates, all rules of 6.7, all three KGA gates, both intervals, the pilot shares for S1 and S2, the verdicts, the gap against the per-setting policy, the gaps against both fixed policies within each strength, and results by type. Unfavourable results appear in the same table and in the same paragraph as favourable ones. If the abstract or the reply to the reviewers mentions the study, it gives all three verdicts.
Next to each verdict the paper gives the mean accuracy of always freeze, always adapt, KGA, and statistics replacement alone, on the same cells. If statistics replacement alone is at least as accurate as KGA, the same paragraph says so.

8.2. After the results are known, no candidate, type, condition or cell is removed, no threshold is changed, and no second confirmatory run replaces the first. Later analyses are labelled exploratory.

8.3. Not claimed:
- no prospective guarantee. Interval validity needs exchangeability between calibration and scored cells, which is not established for an unseen rendition type;
- nothing beyond one source model, one dataset and three adapters;
- no independence of cells: the pools of a small type share many images (6.11), and all types share one model. Intervals treat the type as the unit;
- no first or blind use of ImageNet-R (1.6), and no public pre-registration. The paper says "fixed in advance according to our records", not "pre-registered";
- no original idea of crossing rendition types with class priors and batch sizes (1.7);
- natural in the images, not in everything. The rendition types are natural; the stream compositions and repeated images are constructed. Each stream has 32 or 64 images and is passed over 10 or 50 times. The confirmatory streams with a dominant class hold as few as 5 distinct images (single_class) and 10 (imbalanced). This is a stress test on natural images, not a deployment. The abstract, if it mentions the study, says "natural images with constructed streams";
- no estimate of how often adaptation helps (5.3);
- no separation of rendition from class mix: only sketch covers all 200 classes;
- with 400 pool images one image is 0.25 points, so the sign of a small B is partly sampling noise. The clearly helpful and clearly harmful cells and the share with |B| > 2 points are reported for this reason.

## 9. Lock and deviations

9.1. Sequence: test the runner; loading check; pilot; apply 5.3; close the items of 9.6; **LOCK part 1**; run the confirmatory grid; finish and test the analysis script; **LOCK part 2**; read the records and analyse once. The analysis script may be written before or while the grid runs, but without access to the records.

9.2. The lock has two parts, in two files, so that writing the second leaves the first unchanged.
- **LOCK part 1**, `protocol/LOCK.json`, is written before the first confirmatory cell. It holds the time; the chosen `variant`; the pilot shares for S1 and S2, the two averages and the SHA-256 of the pilot record file; the loading-check values; the deadline of 9.5; and, under `sha256`, the hashes of this protocol, the runner, the imported generator, the kept-image list, `prepare_images.py`, the class-index file and the weights. The runner refuses the confirmatory plan if a hash that it checks does not match. It checks all of these, the pixel cache of every confirmatory type and the library versions.
- **LOCK part 2**, `protocol/LOCK_PART2.json`, is written before any confirmatory record is read. It holds the time and the SHA-256 of LOCK part 1, of the analysis script, of every repository file that it imports, directly or indirectly, and of the configuration file of DS.

Everything the analysis must do is fixed by this protocol, which part 1 locks. Part 2 fixes only the code that does it. A choice that this protocol leaves open and the script has to make is written into LOCK part 2 and named in the paper.
A time written in a local file proves nothing to a reader. A local commit of the protocol, the runner and the lock files, or a deposit with an independent time stamp, is left to the authors. The paper therefore says "fixed in advance according to our records", not "pre-registered".

9.3. After LOCK part 1 this file is not edited. Every deviation is added to `protocol/DEVIATIONS.md` with the date, what changed, why, whether any confirmatory outcome had been seen, and which cells are affected. The paper lists all deviations.

9.4. A code error is a difference between the code and this protocol, shown by a test that does not use the results. If one is found after confirmatory cells exist, the affected cells are recomputed with the same random seeds. Both sets of results are reported whichever way they change. If the correction changes a verdict, both verdicts are given.

9.5. The run continues until all 288 conditions are saved. The fallback to r0 is used only if the run is still incomplete at the date and time set in LOCK part 1. That decision is made without opening the records; the printed progress is enough. The complete r0 replicate is then analysed with the same rules on 144 cells per candidate and reported as a deviation. The limits become 22 cells for 15% and 15 cells for 10% (7.2 and 7.3 b); the 4 types of 7.2 stay. An incomplete replicate is not analysed.

9.6. CLOSED on 27 December 2026, before LOCK part 1, by the analyst who ran the study on the authors' instruction. The authors have not yet read this protocol; they are to read it before the paper reports the study. The answers are in 1.6 (items 1 and 2), in LOCK part 1 (item 3: the deadline of 9.5 is 28 December 2026, 12:00 local time) and here (item 4: the script is `pilot_choice.py`; it gave S2, with average distances 0.3519 for S1 and 0.3333 for S2). The items were:
1. Confirm, or correct, that the grid, the two learning rates and the use of rendition types were chosen with the knowledge listed in 1.6, and that the development types were not chosen from it.
2. Enter in 1.6 the number of cells of the discarded first pilot run, and whether anyone looked at their benefits. State also whether the four decisions at the top of this protocol were taken before or after the 45-point SAR loss was seen.
3. Set the date and time of 9.5.
4. Name the script that computes the shares of 5.3, and nothing else, from the pilot records, and add its hash to LOCK part 1.

| Date | Deviation | Reason | Outcomes seen? | Cells affected |
|---|---|---|---|---|
| (none) | | | | |

## Answers to the sceptic

Each point of SCEPTIC_VALIDITY.md was checked before it was accepted. None is rejected. "Changed" says where the text differs from the wording proposed.

**Must change**

1. *Mixed test passed by noise.* Accepted (3.8, 3.11, 7.2). The arithmetic was repeated: with 20% discordant images, B < 0 occurs in 31% and 17% of cells at true benefits of +1 and +2 points; with 10%, in 24% and 9%. Added: the case n10 + n01 = 0 and the limits for the r0 fallback.
2. *Partial success too easy.* Accepted as proposed (7.3). Added in 7.5: a gate that never adapts gets FAILURE on a mixed benchmark.
3. *Missing per-setting policy.* Accepted as proposed (6.7 rule 8, 6.9, 7.7, 8.1).
4. *Inaccurate disclosure.* Accepted as proposed (1.6). The scouting note does contain the gains by type and the breakdown by strength and batch size. The two sentences that only the author can confirm are listed in 9.6. The cells discarded because of the gradient defect are disclosed too.
5. *Criterion seeks a mixed benchmark.* Accepted (5.3, 8.3). Changed in 5.1: not only S2 but also S1 was used before on ImageNet-R. The larger earlier run used the default aggressive setting, 50 passes at 0.0025, without an override.
6. *Primary radius and its description.* Accepted (decision 1, 6.5, 7.8). D2 is primary, fixed on 27 December 2026 before the pilot. 7.8 now covers DS as well as D3.

**Should change**

7. *Near-copies.* Accepted and done (2.2b). The script found 99 pairs. The review lists 97; its script also counted pairs between two development types, which its text does not mention. All types stay eligible. Because undetected copies may remain, the claim is limited to detected near-copies.
8. *Overlapping pools.* Accepted (6.8, 6.11, 7.7). The overlaps were computed from the image lists and agree with the review's figures.
9. *Intervals too narrow with 12 types.* Accepted (6.10). The review's simulation was not repeated.
10. *Part of B is not adaptation.* Accepted (3.10, 8.1). a_bn is recorded for every condition, not only the confirmatory ones.
11. *A simpler rule may be better.* Accepted (6.7, 7.7). The four thresholds are rules 13 to 16.
12. *Few ADAPT decisions.* Accepted (6.8, 7.3 b).
13. *Stopping and correction.* Accepted (9.4, 9.5). The deadline is set in 9.6.
14. *Lock not verifiable.* Accepted in part (9.2). The pilot results are saved with the lock, and the paper says "fixed in advance according to our records". The commit is left to the authors. The analysis script is locked in a second step, before any confirmatory record is read, instead of before the first confirmatory cell. This is weaker than the review asked for, because the script may be finished after outcomes exist on disk; the safeguards are that this protocol already fixes the analysis and that nobody opens the records before part 2.

**Notes**

15. *Eligibility set with the counts in view.* Accepted (2.4). No type became ineligible.
16. *Non-finite features.* Accepted (3.12, 6.13), including what the simple gates do.
17. *What the study can show.* Accepted (8.3), with the numbers computed from the image lists: at least 5 distinct images in single-class streams and 10 in imbalanced ones.
