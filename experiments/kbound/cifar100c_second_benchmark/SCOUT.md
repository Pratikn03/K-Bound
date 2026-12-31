# Preliminary technical notes for the CIFAR-100-C run

Written 28 December 2026, before any design choice and before any CIFAR-100 image was opened. These are facts for the plan, not the plan.
Paths are relative to the repository root. `KB` = `experiments/kbound`, `GEN` = `docs/research/kbound/scripts/cifar_tent_mps_v2.py`
(SHA-256 `485b73fe1e79836c24c2a30f6cd6336e846037afa265f8657c0f92ecd0f72a2b`, the file of the earlier bundles).

How each fact is known: **[code]** read in the file; **[ran]** computed here; **[records]** computed from the stored results zips;
**[web]** read on a public page through a tool that extracts text; **[inferred]** a conclusion, not checked directly.

## 0. What the plan must deal with first

1. **"Imbalanced" with batch 200 is not imbalanced with 100 classes.** The main class has 10% of the stream, not 85% (section 1.3).
2. **All 15 types with the full old grid do not fit in 8 hours** when the published estimates are computed in every cell: about 13 hours at the old speed (section 3.4).
3. **More worker programs do not help.** One program already fills the GPU: 2,289 cells per hour with 1, 2,256 with 5, 2,247 with 9.
   The replication run of about 2,300 cells per hour used ONE worker, not several.
4. **The training function of the generator is weak and unseeded in itself**: 12 epochs, no validation set, one crop and one flip for a whole batch (section 1.1).
   No CIFAR-100 accuracy of it is on record.
5. **The 15 types are not independent in their images.** All are made from the same 10,000 test images. Holding out a type tests a new corruption, not new images.
6. **No script here has "six types" in its core functions**, but most loaders, checks and captions do (section 5).

## 1. The generator with 100 classes

### 1.1 Source model [code]

| Item | What `make_cifar_resnet` / `_train_cifar` do |
|---|---|
| Network | torchvision ResNet-18, `num_classes=100`, first convolution 3x3 stride 1, no max-pooling. Not pretrained |
| Data | all 50,000 training images. No validation split |
| Epochs, batch | 12 epochs, 256 images; the last batch of an epoch is smaller |
| Optimizer | SGD, learning rate 0.1, momentum 0.9, Nesterov, weight decay 5e-4 |
| Schedule | OneCycleLR, maximum 0.1, `epochs x 196` steps |
| Loss | plain cross-entropy |
| Augmentation | random crop (padding 4) and horizontal flip, called on the whole batch: **every image of a batch gets the same crop and the same flip** [ran: 20 of 20 batches] |
| Normalisation | mean and deviation of **CIFAR-10**, also for CIFAR-100. The same numbers are used at test time (`_norm_cifar`), so training and testing agree |
| Seed | none is set inside the function; it uses whatever state torch is in |
| Model kept | the last epoch |
| Printed | training accuracy per epoch (`epoch e/12 acc=...`), on augmented images. No test accuracy |
| Saved | weights only, `resnet18_cifar100.pt`. No log, no hash |

`get_cifar_model` trains silently if the file is missing. The earlier runners do not call it for that reason. `run_cifar_benchmark` prints a
clean accuracy, but only on 2,000 test images. **Consequence:** the run needs its own training code (seed, log, SHA-256, full clean accuracy).
If it calls `_train_cifar` unchanged, it must set the seed before the model is created, and it inherits the weak augmentation.

### 1.2 Loading CIFAR-100-C [code]

`load_cifar_c(root, "100", type)` reads `CIFAR-100-C/<type>.npy` and `labels.npy`. It expects 50,000 images: five blocks of 10,000, severity 1 first.
It checks neither shape nor hash. It reads the whole file on each call; the earlier runners keep one type in memory.
Check worth adding: each block of `labels.npy` equals the CIFAR-100 test labels, in order.

### 1.3 Evaluation pool and streams

CIFAR-100 has 100 test images per class (CIFAR-10: 1,000). The pool takes 2,000 images: **20 per class** (CIFAR-10: 200). So 80 per class are left for the stream.
The stream is four batches and never shares an image with the pool. `build_stream_and_eval` was run, unchanged, on made-up labels, 20 draws for each row [ran]:

| Batch | Stream | Images | Main class, 10 classes | Main class, **100 classes** | Classes present, 100 | Different images, 100 (10 classes) |
|---|---|---|---|---|---|---|
| 200 | iid | 800 | 12% | 2% | 100 | 800 (800) |
| 200 | imbalanced | 800 | 85% | **10%** | 100 | 736 (578) |
| 200 | single class | 800 | 100% | 100% | 1 | **80** (504) |
| 16 | iid | 64 | 15% | 5% | 48 | 64 (64) |
| 16 | imbalanced | 64 | 84% | 84% | 11 | 49 (63) |
| 16 | single class | 64 | 100% | 100% | 1 | 44 (62) |
| 8 | iid | 32 | 19% | 8% | 27 | 32 (32) |
| 8 | imbalanced | 32 | 84% | 84% | 6 | 28 (32) |
| 8 | single class | 32 | 100% | 100% | 1 | 27 (32) |

- **Every combination can be built.** No error, no short batch, no overlap with the pool.
- **Why batch 200 "imbalanced" fails:** the code wants 680 images of the main class but takes at most the number of different ones left, 80. The other 720 come
  from all other classes. This cell is close to iid. A smaller pool does not repair it: even with all 100 images the share is 12.5%.
  With the unchanged generator, 85% is reached only up to 23 images per batch.
- **Batch 200 "single class"** shows each of 80 images about ten times.
- Small iid streams no longer contain all classes. With 8 images, a batch has at most 8 of 100 classes. "iid" is a different setting from CIFAR-10.
- Two pools share about 400 images on average, as before (20% of each class). The stream is drawn from a smaller set per class.
- The adapted model is measured in blocks of 512, 512, 512 and 464 pool images with batch statistics: about 5 images per class in a block (CIFAR-10: about 51).

Choices open to the plan: leave out this cell type; keep it and call it "main class 10%"; or change the batch sizes. If it is kept, the paper cannot call it 85%.

### 1.4 Every place where 100 classes change something

| Place | 10 classes | 100 classes | Meaning |
|---|---|---|---|
| Last layer | 512 x 10 | 512 x 100 | not adapted; all adapters change normalization layers only |
| EATA `e_margin = 0.4 ln K` | 0.921 | 1.842 | follows K by itself; same share of the largest entropy |
| SAR `margin_e0 = 0.4 ln K` | 0.921 | 1.842 | the same |
| SAR reset limit `0.2` | 0.2 | 0.2 | fixed number, does **not** follow K. The SAR paper uses 0.2 with 1,000 classes |
| EATA `fisher_alpha` | 2,000 | 2,000 | fixed |
| Features `pre_pbal`, `post_pbal`, `pbal_drop` | divided by ln 10 | divided by ln 100 | stay between 0 and 1 |
| Features `pre_entropy`, `post_entropy`, `entropy_drop` | up to 2.30 | up to 4.61 | **not divided by ln K**; the scale changes |
| Feature `marginal_KL` | - | - | not divided; a larger range is possible |
| Features `pre_conf`, `post_conf`, `frac_highconf` | limit 0.9 | limit 0.9 | same definition; lower values expected [inferred] |
| Feature `update_norm` | - | - | same parameters as before |
| AETTA dropout rate | 0.4 | 0.3 | set for both in `GEN` and in `pub_scores.py` |
| `get_cifar_model`, `_train_cifar`, loaders | CIFAR-10 names | CIFAR-100 names | chosen by `which` |
| `CIFAR101` path | used | not usable | CIFAR-10 only |

- If no image of a batch passes the entropy margin, EATA and SAR skip that step. If all steps are skipped, `update_norm` is 0, but the model still uses batch statistics. This may be more frequent here. Count it.
- The gate is fitted within the benchmark, so the change of feature scale is no problem. **A gate fitted on CIFAR-10-C must not be applied to these features without saying so.**
- `KB/published_baselines_cifar10c/colab/run_baselines.py` has the number 10 written into nine calls, "CIFAR-10-C" paths, the clean accuracy 0.8737 and `cifar10c` in the record. `Draws` and `run_guard` in it must take K as a setting.
- The stored draw hashes are for CIFAR-10 labels. The draws depend on the labels, so new hashes must be written at the first start and compared on every later start.
- The generator's quick list has six types. `CIFAR_C_ALL` has the standard 15. `load_generator` in the earlier runner stops unless the grid is the six-type one.

## 2. The replication on two further CIFAR-10 models

### 2.1 How M101 and M102 were trained [code: `docs/research/kbound/scripts/run_independent_source_model_replication.py`]

- Same network. Seeds 101 and 102 set for torch and NumPy before the model is created.
- 45,000 training and 5,000 validation images; the split has its own fixed seed 42, the same for both.
- 12 epochs, batch 256, SGD 0.1, momentum 0.9, Nesterov, weight decay 5e-4, OneCycleLR, crop and flip for whole batches as above.
- The epoch with the best **validation** accuracy is kept. Test images are not used for this.
- Clean test accuracy 0.8953 and 0.8956. Time on the Apple GPU 1,081 and 975 seconds.
- The original model M0 (0.8737) followed another recipe, probably 8 epochs on all images without Nesterov; no log exists (protocol 1.3).
- Useful here: a held-out part of the training set gives **labelled source data that is not made from the test images**. In the CIFAR-10-C run the labelled
  source data were clean test images, and about 400 of the 2,000 pool images of a cell were corrupted versions of them.

### 2.2 The eleven results H1 to H11 [`KB/replication_cifar10c_sources/protocol/PROTOCOL_v2.md`, section 5]

"Gap" = regret of the other rule minus regret of KGA, in points; positive favours KGA. "Resolved" = the bootstrap interval over types excludes zero.
"Size kept" = same sign and between half and twice the reference. Order of values: Tent / EATA / SAR.

| | Result | Reference | Replicated | Partly | Not |
|---|---|---|---|---|---|
| H1 | lower regret than always freeze | +12.21 / +12.97 / +13.88 | gap > 0, resolved, size kept | gap > 0 otherwise | gap <= 0 |
| H2 | Tent: lower regret than always adapt | +0.62 | gap > 0, resolved, 0.31 to 1.24 | gap > 0 otherwise | gap <= 0 |
| H3 | EATA: the same, not resolved | +0.17 | gap 0.085 to 0.34, resolved or not | gap > 0 otherwise | gap <= 0 |
| H4 | SAR: higher regret than always adapt | -0.13 | gap < 0, resolved, -0.26 to -0.065 | gap < 0 otherwise | gap >= 0 |
| H5 | almost no false ADAPT | 0 / 0 / 1 of 2,160 | at most 5, and ADAPT count at least half the cells with B > 0 | 6 to 21, or at most 5 with fewer ADAPT | 22 or more |
| H6 | point rule: lower regret, many more false ADAPT | false ADAPT 88 / 70 / 142; regret 0.04 / 0.03 / 0.03 against 0.18 / 0.16 / 0.17 | lower regret, at least 10 times the false ADAPT of KGA, count within half to twice the reference | lower regret and more false ADAPT otherwise | otherwise |
| H7 | inclusion near 90%, types represented | 90.5 / 90.6 / 89.5% | 87 to 93% | 84 to 96% | outside |
| H8 | inclusion far below 90% on an unseen type (U1) | 60.7 / 54.4 / 50.5% | 70% or less | above 70, below 80% | 80% or more |
| H9 | radius from held-out types (U3) restores inclusion | 88.1 / 88.1 / 91.7%; false ADAPT 0 / 0 / 0 | at least 84%, at most 5 false ADAPT, regret at most half of always freeze | at least 80% and 10 points above U1 | otherwise |
| H10 | regret under U3 against always adapt | +0.22 / -0.53 / -1.31 | same sign, size kept | same sign | other sign or zero |
| H11 | lower regret than each of four simple gates | closest gate 0.35 / 0.20 / 0.38 | lower than all four | than two or three | than none or one |

- H5 and H6 are "not testable" with fewer than 50 cells with B <= 0. H2 to H5 and H8 are main results; H1 and H7 are basic checks; the rest are secondary.
- Outcome on M101 and M102: all replicated except H3 (EATA) and H4 (SAR), partly; H10 for Tent, not replicated; H11 for EATA, partly.
- **Not transferable as they stand:** all "size kept" limits and all counts (5, 21, 22 of 2,160) belong to CIFAR-10-C with six types. With 100 classes the plan
  should fix signs, "resolved", inclusion limits and false ADAPT as a **share** of cells. Limits must be set before any grid outcome is seen.
- U1 = five seeds pooled, usual radius; U2 = per seed, usual radius; U3 = per seed, radius from types held out of the fit.

## 3. Time on the RTX PRO 6000

### 3.1 The runs [records]

| Run | Cells on this GPU | Workers | Cells per hour, whole run | Published estimates |
|---|---|---|---|---|
| Replication, 3 models | 18,967 (473 others on L4, A100, T4) | **1** | 2,296 | no |
| 15 types, batch 16, 50 passes | 4,050 | 5 | 2,455 | no |
| Published estimates | 6,480 | 1 | 1,257 | yes; 46% of the time |

### 3.2 Mean seconds per cell, one worker [records; replication run, 1,048 to 1,056 cells for each value]

Without the estimates. The published-estimators run gives the same numbers within 0.03 s.

| Batch | Strength | Tent | EATA | SAR |
|---|---|---|---|---|
| 200 | mild (10 passes) | 0.82 | 0.93 | 1.45 |
| 200 | aggressive (50 passes) | 3.14 | 3.67 | 6.31 |
| 16 | mild | 0.38 | 0.48 | 0.57 |
| 16 | aggressive | 0.95 | 1.46 | 1.93 |
| 8 | mild | 0.37 | 0.47 | 0.55 |
| 8 | aggressive | 0.89 | 1.41 | 1.80 |

- The published estimates **add** 1.90 s to a Tent cell and 0.99 s to an EATA or SAR cell, in every setting. Tent is first in a condition and also carries the frozen model. Mean: 1.30 s.
- All else (loading, writing) adds about 0.04 s per cell.
- Batch 200 takes 59% of the adaptation time; "aggressive" takes 78%.

### 3.3 Several workers [records: timing tests of the three runs]

| Run | Workers: cells per hour | Mean seconds per cell with more workers |
|---|---|---|
| Replication | 1: 2,289; 5: 2,256; 9: 2,247 | about 5 and 9 times longer |
| 15 types | 1: 2,354; 3: 2,444; 5: 2,483 | whole run, 5 workers: Tent 3.59, EATA 5.98, SAR 12.06 |
| Published estimates | 1: 1,254; 3: 1,215; 5: 1,221 | about 3 and 5 times longer |

One worker used 7.8 GB of GPU memory at most and 2.8 GB of system memory. Memory is not the limit; the speed of the GPU is. Work for the processor
alone can run beside it on the 48 cores. That was not measured.

### 3.4 What this means for CIFAR-100-C [calculation from 3.2; CIFAR-100 itself was never timed]

| Grid, one source model, three adapters | Cells | No estimates | With the old estimates | With 2.5 s of estimates per cell |
|---|---|---|---|---|
| 15 types, 2 severities, everything else as before, 5 seeds | 16,200 | 7.1 h | **12.9 h** | 18.3 h |
| the same, 3 seeds | 9,720 | 4.2 h | 7.7 h | 11.0 h |
| the same, 2 seeds | 6,480 | 2.8 h | 5.2 h | 7.3 h |
| the same, 5 seeds, 1 repeat | 8,100 | 3.5 h | 6.4 h | 9.2 h |
| without batch 200, 5 seeds | 10,800 | 2.9 h | 6.8 h | 10.4 h |
| batch 16 only, 5 seeds | 5,400 | 1.5 h | 3.4 h | 5.3 h |

- TTA/ALine, MORPHEUS and POEM come on top. The last column is an example of a larger cost, **not a measurement**.
- 100 classes hardly change the network's work [inferred]. They do change some estimates: for one 2,000 x 100 table COT took about 0.06 s on an Apple computer (processor only) against 0.003 s with 10 classes, and the nuclear norm 0.004 s [ran, invented outputs]. COT is computed twice per model.
- Training: from the slope of the Tent times, the GPU passes about 13,700 images per second forward and backward with fixed convolutions. An epoch may
  therefore take roughly 5 seconds, 12 epochs one or two minutes, 200 epochs perhaps 20 minutes [inferred; full gradients and augmentation are not in the measurement]. The timing cell must measure it.
- The download of 2.9 GB and the copy to Drive are not included; no time for them is on record.

## 4. Public facts [web]

### 4.1 CIFAR-100-C

| Item | Value | Source |
|---|---|---|
| Record | Zenodo **3555552**, DOI 10.5281/zenodo.3555552, v1, 27 November 2019, CC BY 4.0 | https://zenodo.org/records/3555552 |
| File | `CIFAR-100-C.tar`, 2.9 GB on the page, **2,918,473,216 bytes** in the record's data | https://zenodo.org/api/records/3555552 |
| Checksum | **MD5 `11f0ed0f1191edbf9fa23466ae6021d3`**. The page gives no SHA-256 | both pages |
| Form | first 10,000 images of each file severity 1, last 10,000 severity 5; `labels.npy` for all files | record page |
| Download address | `https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1` | already in `docs/research/kbound/scripts/fetch_cifar_c.py`; not opened |

- **The page does not list the types.** The benchmark paper (arXiv 1903.12261) names 15: gaussian, shot, impulse noise; defocus, glass, motion, zoom blur; snow, frost, fog, brightness; contrast,
  elastic, pixelate, JPEG. It names four extra ones: speckle noise, gaussian blur, spatter, saturate.
- The size fits 19 image files of the CIFAR-10-C form plus one label file: they give 2,918,471,680 bytes, 1,536 less than the record says; 18 files would be 154 MB smaller. So all 19 are very probably inside [inferred]. The notebook must check the 15 names after unpacking.
- SHA-256 values of the single files are not public. Pin the MD5 of the tar, then write the SHA-256 of each file at the first download and compare on every later start.
- For comparison, CIFAR-10-C is record 2535967, MD5 `56bf5dcef84df0e2308c6dcbcbbd8499`.
- CIFAR-100: torchvision downloads `cifar-100-python.tar.gz`, MD5 `eb9058c3a382ffc7106e4002c42a8d85`; it checks this itself (read in the installed torchvision).

### 4.2 Published settings of the adapters

| | Our grid | Tent paper (arXiv 2006.10726) | EATA paper (2204.02610) | SAR paper (2302.12400) |
|---|---|---|---|---|
| CIFAR-100 used? | - | **yes** (CIFAR-100-C, severity 5) | **no**: CIFAR-10-C, ImageNet-C, ImageNet-R | **no**: ImageNet-C, ImageNet-R, VisDA-2021 |
| Optimizer | Tent, EATA: Adam; SAR: SGD with momentum 0.9 inside SAM | Adam (all but ImageNet) | SGD, momentum 0.9 | SGD, momentum 0.9 |
| Learning rate | mild 0.001; aggressive 0.0025 | 0.001 (ImageNet 0.00025) | CIFAR-10 0.005; ImageNet 0.00025 | ResNet 0.00025; ViT 0.001 |
| Batch | 200, 16, 8 | 128 (ImageNet 64) | 64 | 64, also 1 |
| Passes | 10 or 50 over four batches (40 or 200 updates) | "one epoch" in the abstract; no number for CIFAR found | not extracted | not extracted |
| Entropy limit | 0.4 ln K | - | 0.4 ln K | 0.4 ln 1000 |
| Other | EATA penalty 2,000; SAR rho 0.05, reset 0.2 | - | similarity 0.4 (CIFAR-10); beta printed as 1/2,000 | rho 0.05; reset 0.2; last block frozen |

- **Only Tent has a published CIFAR-100 setting.** "Mild" has its learning rate and optimizer, but repeats four batches ten times. For EATA and SAR no "published CIFAR-100 default" exists in their own papers; do not write that we use one.
- For SAR both strengths have a learning rate 4 and 10 times that of its paper for ResNet, and the last block is adapted. These are the settings of the main panel.
- The generator's EATA also differs from the paper: no similarity filter, no weights by entropy, Fisher values from the first test batch and not from source images, Adam, penalty 2,000. The paper prints beta as 1/2,000; which reading its code has was not checked. Our METHODS.md should say "EATA as in our main panel".
- Tent paper, CIFAR-100-C, severity 5, ResNet-26: error 67.2% without adaptation, 42.6% with batch statistics only, 37.3% with Tent (offline). A rough guide for sanity checks, not a target: other network, other training.
- A later study (arXiv 2407.14231) tried learning rates 0.001, 0.00025, 0.0000625 and 0.0000156 on CIFAR-100-C. "Aggressive" is above that range.

Limits of this reading: the arXiv PDFs could not be read; the ar5iv copies were read through a tool that extracts answers, so check a value on the page before it is quoted in the paper. No repository code of these methods was opened.

## 5. Analysis scripts: what is a setting and what is written in

| Script | Core works with 15 types and 100 classes? | Written in |
|---|---|---|
| `kga/crossfit.py`, `kga/calibration_value.py` | **yes**; they see features, benefits and names only | nothing about types or classes |
| `KB/added_controls_v1/controls.py` | **yes**; pool size is an argument | - |
| `KB/added_controls_v1/run_controls.py` | no | paths of the CIFAR-10-C zips, 2,160 cells, stored references |
| `KB/replication_cifar10c_sources/analysis/analyze_replication.py` | **functions yes**: `actions`, `regret`, `gap_interval`, `measure`, `simple_gates`, `job_primary`, `job_u1`, `job_u23` take types from the data. `transfer` reads the global `TYPES`, `CKPT` and `SEEDS` | 2,000 images (right here too), `cifar10c` in checks and in one hash text, three checkpoint names, 432 conditions in `make_invented`, six columns in `tab_pairs`, reference values, frozen file hashes, H1 to H11 limits |
| `KB/published_baselines_cifar10c/analysis/analyze_baselines.py` | **rules yes**: `native`, `threshold`, `calibrated`, `type_folds`, `kga_folds`, `judge` | bundle hash, `cifar10c`, checkpoint `original`, 1,296 cells per seed, "six corruption types" in captions |
| `KB/published_baselines_cifar10c/colab/pub_scores.py` | **yes**; K comes from the table of outputs, AETTA rate for 100 is there | - |
| `KB/revision_r4_rule_comparison/rule_comparison.py` | `rules`, `tuned_gates`, `drift_tau`, `score`, `paired` yes, if types have equal numbers of cells | `load` and `run` read stored panels by name; `d["group"]` depends on the name `cifar10c`; five seeds |
| `KB/revision_r5_paper_support/s7_unseen_type_designs.py` | `held_out`, `comparators`, `tuned_threshold` yes | panels P1 (6 types, 432) and P2 (15 types, 270 conditions) with fixed paths; calibration types for D3b: 2 or 5; candidate and seed lists |
| `s10_...`, `s12_...` (same folder) | through s7 only | P1 and P2, stored files, old counts in `CLAIMS` |
| `s5_fold_assignment_sensitivity.py` | cross-fit call yes | `cifar10c`, `imagenetc` and their paths |
| `s15_gates_matched_exposure.py` | ranking idea yes | an assertion of 6 (or 9) clusters, stored panels |
| `KB/revision_r1/e1_coverage_factorial.py` | `fit_eval`, `primary_folds` yes | `load` path; six folds for the group and cell variants |
| `KB/rerun_cifar10c_15types/analysis/*.py` | no | 4,050 cells, 270 conditions, `cifar10c`; shows how s7 was run on a new 15-type panel |

- Nothing in the analysis depends on the number of classes. Ten classes are written in only in the Colab runners (section 1.4).
- `job_u23` calls s7 with panel name "P1", but the name matters only for D3b, which is switched off. So it can be used with 15 types.
- With 15 types: a held-out type leaves 14 for fit and calibration, D3b with s7's P2 numbers uses 9 and 5. The t interval has 14 degrees of freedom instead of 5. The exact sign-flip test has 32,768 cases and took 0.05 s [ran].
- **Comment 3 (tuned fixed margin).** The margin in `rule_comparison.py` is the median radius of KGA on the other types. It is not tuned. A margin tuned for regret exists only
  in `kga/calibration_value.py` (`calibrate_fold`: grid of 13 margins from 0 to 2, on separate tuning cells). The uncalibrated predictor is the "point rule", present in all scripts.
  The new analysis needs a tuned margin with the same fit and the same labelled cells as KGA, for types held out as well.
- `analyze_replication.py` imports the `kb_common.py` of its own study. A new `kb_common.py` with the same name would clash in one Python process; give the new one another name or load it by path.

## 6. Open points

1. Which grid: the cell type "batch 200, imbalanced", and the number of seeds, repeats and batch sizes (1.3, 3.4).
2. Training recipe: the 12-epoch recipe of the project, or a stronger one with crop and flip per image. To be fixed before training; the choice cannot be made on a grid outcome.
3. Labelled source data: held-out training images or clean test images (2.1).
4. The second source model: with one model at about 6 to 8 hours, only part of the grid fits.
5. Clean accuracy on CIFAR-100 is unknown for this recipe. The sanity limits must be set without a reference from this project.
6. Not measured: training time, time of the three new methods, download time.
