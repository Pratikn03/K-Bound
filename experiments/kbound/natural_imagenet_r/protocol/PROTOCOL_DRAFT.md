# Protocol: the K-Bound gate on ImageNet-R

Status: DRAFT, 27 December 2026. Written before any cell of this study was computed. It takes effect when it is locked (section 9).
Paths are relative to the repository root. File names in brackets are the code that defines a step.

**In one paragraph.** We test whether the paper's gate, KGA, unchanged, selects useful updates on a natural shift. Images of ImageNet-R fall into 15 rendition types. Three types serve only to choose between two predeclared adaptation strengths. The other 12 types are the confirmatory benchmark: 288 cells for each of Tent, EATA and SAR. Each type is scored by a gate that never saw it. The main comparison is KGA's regret against the better of always adapting and always freezing.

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
- V1 weights instead of V2, because only the V1 file is on the machine;
- 200 logits instead of 1,000, so 0.4 ln K = 2.119;
- 4 stream batches instead of 8, as in the CIFAR-10-C grid;
- two adaptation strengths and two batch sizes instead of one of each, as in the CIFAR-10-C grid;
- an evaluation pool disjoint from the stream, as in the CIFAR-10-C grid.

1.6. Earlier use of ImageNet-R in this project, to be disclosed. This is a pre-specified study, not a first look and not a blind one.
- `results/imagenetr_kbound_light_mps_internal` (V2 weights, all types pooled) holds outcomes for the same three adapters. The update helped in 248 of 288 cells. For the online versions: Tent 40 of 48, EATA 46 of 48, SAR 34 of 48.
- `results/imagenetr_kbound_debug_mps` holds a smaller run: EATA helped in 12 of 12, SAR in 6 of 12, Tent in 4 of 12.
- `results/win_finder_imagenetr_rxrx1_v1` and `_v2` searched gate variants for favourable results on the first set.
- `results/natural_win_v1_imagenetr` and `results/imagenetr_protocol_d_multiseed_v1` used other candidates.
- The author of this protocol had read the counts above, but no outcome by rendition type. (Folders are under `experiments/kbound`.)

1.7. Credit. The idea of obtaining a mixed natural benchmark by crossing the rendition types of ImageNet-R with class priors and batch sizes comes from arXiv:2612.34865, read before this design was made. Batch size and class composition were already factors of the paper's CIFAR-10-C grid. The two studies measure different things: they score the images the update was fitted on, we score other images. Their numbers and ours are not compared.

## 2. Images and groups

2.1. The group of an image is the file-name prefix before the last underscore. The dataset's README calls it a noisy indicator of style, so the paper says "rendition type given by the file name".

2.2. Byte-identical files (same SHA-256) are handled first. If the copies carry different class labels, all copies are removed (48 pairs). If they carry the same label, the first path in alphabetical order is kept (11 pairs). This removes 107 files and leaves 29,893.

2.3. A type is eligible if both conditions hold after 2.2:
- at least 10 classes have 10 or more images;
- at least 400 images remain for the evaluation pool after the largest possible stream side is set aside. That side is the larger of 64 images and (half of the largest class, rounded down, plus 10).

2.4. All 15 types are eligible. The tightest is sticker, with 444 images left and 12 classes.

2.5. DEVELOPMENT groups are the first three eligible types in alphabetical order: **art, cartoon, deviantart**.

2.6. CONFIRMATORY groups are the other 12: **embroidery, graffiti, graphic, misc, origami, painting, sculpture, sketch, sticker, tattoo, toy, videogame**.

| Type | Images after 2.2 | Classes with 10 or more | Largest class |
|---|---|---|---|
| art (dev.) | 1526 | 61 | 44 |
| cartoon (dev.) | 3717 | 124 | 81 |
| deviantart (dev.) | 2162 | 80 | 99 |
| embroidery | 720 | 23 | 36 |
| graffiti | 941 | 32 | 54 |
| graphic | 638 | 16 | 24 |
| misc | 5664 | 94 | 204 |
| origami | 548 | 18 | 33 |
| painting | 2833 | 100 | 67 |
| sculpture | 1194 | 41 | 55 |
| sketch | 4630 | 197 | 38 |
| sticker | 508 | 12 | 27 |
| tattoo | 1947 | 55 | 106 |
| toy | 1509 | 60 | 45 |
| videogame | 1356 | 48 | 57 |

## 3. The cell

3.1. A *condition* is one type, batch size, composition, strength and replicate, written `<type>|b<batch>|<composition>|<strength>|r<k>`. A *cell* is a condition with one candidate. The three candidates of a condition share the stream, the pool and the frozen accuracy.

3.2. Random numbers: one `numpy.random.default_rng` per condition. Its seed is the integer value of the first 8 bytes (big-endian) of SHA-256 of `kbound-imagenet-r-v1|<condition>`. Draws are made in the order: dominant class, split of that class, stream images, stream order, pool. Images are listed by path in alphabetical order before any draw.

3.3. Images: convert to RGB, resize the shorter side to 256 (bilinear, antialiased), center crop 224, ImageNet mean and standard deviation. Crops may be cached as 8-bit arrays before normalization.

3.4. Model output: the 200 logits of the ImageNet-R classes, selected from the 1,000 (`MaskedImageNetModel` in `experiments/kbound/wilds/run_imagenetr_kbound.py`). `num_classes` = 200 everywhere.

3.5. Adaptation stream: 4 batches of size b, so n = 4b images, all from the condition's type, composed as in section 4.

3.6. Evaluation pool: 400 images drawn uniformly without replacement from the images of the same type that are not in the stream. With a dominant class, its whole stream half (4.3) is excluded too. The pool follows the class mix of the type and is not class-balanced.

3.7. Accuracy is the ordinary share of correct top-1 predictions among the 200 classes on the 400 pool images (`acc_on`).
- Frozen accuracy a0: stored BatchNorm statistics.
- Adapted accuracy aA: statistics of the pool, scored as one batch of 400, as in the paper's code.

3.8. Benefit: B = aA - a0. It combines new normalization statistics with the gradient updates. The stream's batch size affects only the updates, not the statistics used for scoring.

3.9. Features: the 11 values of `evidence_vector`, unchanged, on the 400 pool images without labels: pre_entropy, pre_conf, pre_pbal, post_entropy, post_conf, post_pbal, pbal_drop, entropy_drop, frac_highconf, marginal_KL, update_norm. To save time, `evidence_vector` and `acc_on` may receive a wrapper that returns stored logits. Before the pilot, this must agree with the direct call within 1e-5 on every feature, for the three candidates on one art condition.

3.10. Control, confirmatory conditions only: accuracy a_bn of the source weights with the statistics of the pool and no gradient step. It is descriptive and enters no gate.

3.11. Record fields: `benchmark, method, group, batch, composition, strength, replicate, condition, seed, rng_seed, B, a0, a_adapted, a_bn, Z, Z_names, dominant_class, n_distinct_stream_images, stream_ids, pool_ids, steps, lr, n_updates_nominal, seconds, versions`. Image ids are relative to the image folder. `seed` is 0 for all cells.

3.12. A cell with a non-finite feature is kept, with B computed from the predictions as they are. It is left out of all fitting and calibration. Every gate serves the frozen model on it, it counts as not included, and always adapt receives its B. The number of such cells is reported.

## 4. Grid

4.1. Batch size: 16 and 8. The paper's third size (200) does not fit the small types; size 64 fits but would take about 60% of a three-size run.

4.2. Composition: the paper's three.
- `iid`: n images drawn uniformly without replacement from the type.
- `imbalanced`: floor(0.85 n) images of one dominant class (54 of 64, or 27 of 32) and the rest drawn uniformly without replacement from the other classes of the type.
- `single_class`: all n images from one dominant class.

4.3. Dominant class: drawn uniformly from the classes with at least 10 images in the type. A random half of its images (rounded down) forms the stream half, and dominant-class stream images are drawn from it **with replacement**. The other half stays available to the pool. Repeated images are therefore part of these streams, as in the paper's CIFAR-10-C runner; ImageNet-R has too few images per class to avoid it. The number of distinct images is recorded.

4.4. The stream is shuffled once, cut into 4 batches, and passed over repeatedly in that order.

4.5. Strength:
- `mild`: 10 passes at learning rate 0.001 (40 updates);
- `aggressive`: 50 passes (200 updates) at the learning rate chosen in section 5.

4.6. Replicates: r0 and r1, with new streams and new pools. There is one series of streams (seed 0).

4.7. Size: 2 batch sizes x 3 compositions x 2 strengths x 2 replicates = **24 cells per group and candidate**. Confirmatory total: 288 cells per candidate, 864 in all, 288 conditions.

4.8. Computing time, from speeds measured on this machine; the EATA and SAR times are upper bounds:

| | Adaptation | Scoring | Total |
|---|---|---|---|
| Confirmatory, one type and one replicate | 1,033 s | 187 s | 0.34 h |
| Confirmatory, 12 types x 2 replicates | 6.9 h | 1.2 h | **8.1 h** |
| Development pilot | 42 min | 5 min | **47 min** |

Decoding the images once into the cache is not included; it was not timed.

4.9. Order: all r0 conditions, then all r1 conditions; within a replicate, types and then conditions in alphabetical order. Each finished condition is saved and never recomputed. An interrupted run resumes at the first missing condition.

## 5. What the development groups decide

5.1. Only one thing is chosen: the learning rate of the `aggressive` level. Two variants are declared, both already used in the paper:
- **S1**: 0.0025 (CIFAR-10-C grid);
- **S2**: 0.004 (ImageNet-C study).

5.2. Pilot: replicate r0, three development types, three compositions, both strengths, one batch size per combination, to keep the pilot short:

| | iid | imbalanced | single_class |
|---|---|---|---|
| art | 16 | 8 | 8 |
| cartoon | 8 | 16 | 8 |
| deviantart | 8 | 8 | 16 |

The mild cells are shared by S1 and S2. The aggressive cells of S1 and S2 use the same streams and pools. Each variant thus has 18 cells per candidate, and the pilot has 81 cells.

5.3. Criterion: for each variant and candidate, take the share of its 18 cells with B > 0 and its absolute distance from 0.5. Average the three distances. The variant with the smaller average is used. If the averages are equal, S1 is used.

5.4. No gate, regret or radius is computed on development cells before the lock. Development cells are never used again: they join neither fitting nor calibration, because the pilot covers only part of the grid.

5.5. Loading check on the development types only: frozen accuracy over all their images must lie between 20% and 50%. Outside this range the run stops until the loading error is found.

## 6. Confirmatory analysis

6.1. No gate, regret or summary of B is computed until all 288 conditions are saved. The runner prints progress only.

6.2. Every gate is fitted separately for each candidate. When type t is scored, all 24 of its cells are absent from fitting and calibration. The other 11 confirmatory types supply 264 cells.

6.3. Predictor: `GradientBoostingRegressor(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)`, alpha = 0.10, exact-rank radius.

6.4. Two designs, both from `held_out` in `experiments/kbound/revision_r5_paper_support/s7_unseen_type_designs.py`, with the rendition as its `type`:
- **KGA, usual radius (its D2; PRIMARY).** The 132 condition groups (a condition without its replicate tag) are put in hash order; the first 40 (80 cells) calibrate and the other 92 (184 cells) fit. The radius is the 73rd smallest of 80 residuals.
- **KGA, radius from held-out groups (its D3; secondary).** Each of the 11 types is left out in turn, and the radius is the 239th smallest of the 264 residuals. The predictor is fitted on all 264 cells.

6.5. D2 is primary because it is the paper's gate unchanged. The paper has already found that this radius covers too little on unseen corruption types. The study can therefore fail on inclusion, and that would be reported as a confirmation of the known limit. The primary design is not exchanged for D3 afterwards.

6.6. The random-cell design (D1) and the random type divisions (D3b) are not reported: D1 does not hold out the scored type, and D3b is only a by-product of the imported function.

6.7. Rules compared, on the same cells:
1. KGA, usual radius.
2. KGA, radius from held-out groups.
3. Point rule: ADAPT if the D2 prediction is > 0. The same rule with the D3 prediction is given beside it.
4. Always adapt.
5. Always freeze.
6. Fixed policy per candidate: always adapt on type t if the mean B of the other 11 types is > 0, otherwise always freeze.
7. Confidence gate and 8. entropy gate, which have nothing to fit.
9. Drift/KL gate and 10. ATC-style gate, fitted on the other 11 types.
11. Cost-weighted gate at harm weights w = 5 and w = 20: ADAPT if prediction > radius x (w - 1)/(w + 1), with the D2 prediction and radius. The rule is the paper's; the paper fitted it with a different regressor, and one predictor is used here for all rules.

Rules 7 to 10 come from `comparators` in the s7 file. That function also returns four tuned one-feature thresholds, which are shown in the same table under the heading "for disclosure".

6.8. Measures, per candidate and pooled over the three candidates (gates stay separate):
- regret: mean of max(B, 0) - B x [ADAPT], in percentage points;
- ADAPT count and share; for KGA also FREEZE and ABSTAIN;
- false ADAPT (ADAPT with B <= 0): count, share of the ADAPT decisions, and share of all cells;
- inclusion: share of cells with |prediction - B| <= radius, overall and by type (both KGA designs);
- mean radius;
- for w = 5 and 20, the weighted loss w x max(-B, 0) x [ADAPT] + max(B, 0) x [not ADAPT], for all rules.

6.9. Gap = regret of the other rule minus regret of KGA; positive favours KGA. It is computed for every other rule and for both KGA designs. For rule 11 the gap in weighted loss is computed in the same way.

6.10. Two 95% intervals for every gap, always shown together:
- percentile bootstrap over the 12 types, 10,000 replicates, seed 20261227, decisions held fixed (`gap` in s7);
- Student t over the 12 type means, 11 degrees of freedom, factor 2.201 (`record` in `s10_few_cluster_intervals.py`).

"Excludes zero" means that both ends lie on the same side of zero by more than 1e-9 points. In pooled results a type is still one unit. Intervals are not adjusted for multiplicity, and the paper says so. They ignore the variation from refitting the gates.

6.11. Descriptive tables, with no test: share of cells with B > 0, B = 0 and B < 0, share with |B| > 2 points, and mean B, each by candidate, type, batch size, composition and strength; the split of B into a_bn - a0 and aA - a_bn; the number of cells with update_norm = 0.

6.12. Software: Python 3.12.13, torch 2.5.1, torchvision 0.20.1, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.0, Apple GPU (MPS). The paper's primary results used scikit-learn 1.8.0; a few decisions near a boundary can differ between the two.

6.13. The analysis script is written and tested before the lock on stored CIFAR-10-C records or invented data, never on confirmatory records.

## 7. Outcomes fixed in advance

7.1. PRIMARY outcome, for each candidate: the regret gap between the better fixed policy and KGA with the usual radius on the 288 confirmatory cells. The better fixed policy is always adapt or always freeze, whichever has the lower regret on these same cells. This favours the comparator, since a user would not know which one it is.

7.2. **Mixed benchmark.** A candidate's benchmark is mixed if at least 15% of its cells (44 of 288) have B > 0 **and** at least 15% have B < 0. Otherwise it is one-sided. This is decided first.

7.3. Verdict for each candidate. Exactly one applies:

| Verdict | Conditions |
|---|---|
| NOT INFORMATIVE | The benchmark is one-sided. |
| STRONG SUCCESS | Mixed, and all of: (a) the gaps against always adapt **and** against always freeze are positive, each with both intervals excluding zero; (b) at most 10% of KGA's ADAPT decisions are false; (c) inclusion is at least 85%. |
| PARTIAL SUCCESS | Mixed, the primary gap is positive (above 1e-9 points), and at least one of (a), (b), (c) fails. The failed conditions are named wherever the verdict appears. |
| FAILURE | Mixed, and the primary gap is zero or negative. If both intervals lie below zero, the text says that KGA is worse than the fixed policy. |

7.4. The accepted inclusion band is 85% to 100%, around the nominal 90%. Above 95% the text says that the intervals are wider than needed.

7.5. If KGA never chooses ADAPT, it equals always freeze, condition (a) fails, and the share in (b) is reported as undefined.

7.6. NOT INFORMATIVE means that no claim about selection is made for that candidate, whatever its regret. The paper reports that the benchmark was one-sided, in which direction, and by how much.

7.7. Statement for the whole study:
- "KGA selected useful updates on ImageNet-R" may be written only if at least two candidates are STRONG SUCCESS and none is FAILURE.
- In every other case the paper gives the three verdicts by name and makes no general statement. A single success is described as one of three candidates, without adjustment for multiplicity.
- If all three are NOT INFORMATIVE, the reviewer's request for a mixed natural benchmark remains unmet, and the paper says so.

7.8. The same verdict table is computed for KGA with the radius from held-out groups and marked as secondary. It cannot replace the primary verdict.

7.9. Expectations, recorded for comparison and used for no choice: EATA is likely to be one-sided (mostly helpful); harm is most likely for Tent and SAR under aggressive adaptation on single-class streams; the point rule is likely to have lower regret than KGA, with more false ADAPT decisions; inclusion of the usual radius is likely to be below 90%.

## 8. Reporting

8.1. Reported in every case: all three candidates, all rules of 6.7, both KGA designs, both intervals, the pilot shares for S1 and S2, the verdicts, and results by type. Unfavourable results appear in the same table and in the same paragraph as favourable ones. If the abstract or the reply to the reviewers mentions the study, it gives all three verdicts.

8.2. After the results are known, no candidate, type, condition or cell is removed, no threshold is changed, and no second confirmatory run replaces the first. Later analyses are labelled exploratory.

8.3. Not claimed:
- no prospective guarantee. Interval validity needs exchangeability between calibration and scored cells, which is not established for an unseen rendition type;
- nothing beyond one source model, one dataset and three adapters;
- no independence of cells: the replicates of a small type share many images, and all types share one model. Intervals treat the type as the unit;
- no first or blind use of ImageNet-R (1.6), and no public pre-registration;
- no original idea of crossing rendition types with class priors and batch sizes (1.7);
- natural in the images, not in everything: the rendition types are natural, but the stream compositions and repeated images are constructed;
- no separation of rendition from class mix: only sketch covers all 200 classes;
- with 400 pool images one image is 0.25 points, so the sign of a small B is partly sampling noise. The share with |B| > 2 points is reported for this reason.

## 9. Lock and deviations

9.1. Sequence: test the runner and the analysis script; run the loading check; run the pilot; apply 5.3; lock; run the confirmatory grid; analyse once.

9.2. The lock is a file `protocol/LOCK.json`, written before the first confirmatory cell. It holds the time, the chosen variant, the pilot shares, and the SHA-256 of this protocol, the runner, the analysis script, the imported code files, the weights file and the list of kept images.

9.3. After the lock this file is not edited. Every deviation is added to `protocol/DEVIATIONS.md` with the date, what changed, why, whether any confirmatory outcome had been seen, and which cells are affected. The paper lists all deviations.

9.4. If a code error is found after confirmatory cells exist, the affected cells are recomputed with the same random seeds, and results before and after the correction are both reported.

9.5. If the grid cannot be completed, the complete r0 replicate is analysed with the same rules (144 cells per candidate, with the 15% limits applied to that number) and reported as a deviation. An incomplete replicate is not analysed.

| Date | Deviation | Reason | Outcomes seen? | Cells affected |
|---|---|---|---|---|
| (none) | | | | |
