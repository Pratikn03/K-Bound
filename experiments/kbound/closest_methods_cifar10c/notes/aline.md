# Agreement-on-the-line (ALine) and its use after test-time adaptation: reading notes

Written 28 December 2026, before the new run was designed and before any cell of it was computed.
These notes say what the two papers define, what they leave open, and what our grid can offer.
They decide nothing. Choices for the run belong in `PLAN.md` and `METHODS.md`.

**How to read the marks.**

- No mark: I read it myself in the source named, page by page.
- **(auto)**: I read it only through an automatic summary of a web page. I did not see the words myself.
- **(assumed)**: not read in any source. It is a guess or a common convention.
- **(ours)**: a fact about our own code or records, or our own calculation. Checked here, not taken from a paper.

No code was copied. Nothing from the web was run. No formula below is quoted; all are written in plain text.

## 1. Sources

| # | Source | Public identifier | What I read | How |
|---|---|---|---|---|
| A | Baek, Jiang, Raghunathan, Kolter, "Agreement-on-the-Line: Predicting the Performance of Neural Networks under Distribution Shift", NeurIPS 2022 (vol. 35, pp. 19274-19289) | arXiv 2206.13089 (v1 June 2022, v2 May 2023); NeurIPS proceedings paper `7a8d388b7a17df480856dff1cc079b08` | Proceedings PDF, 16 pages: all of the main text (Sections 1 to 6, Tables 1 to 3, Algorithm 1) and the reference list | Page by page |
| A-app | The appendices A to G of the same paper. They are only in the arXiv version | arXiv 2206.13089v2, HTML copy at ar5iv | Appendices A, C, D, E, F, G | **(auto)** only. The arXiv PDF was too large for the reading tool |
| A-code | Authors' public code for Figure 4 of paper A | GitHub `kebaek/agreement-on-the-line`, branch `main`, file `agreement_trajectory.ipynb`. No commit number was visible | The repository front page; the notebook through two automatic readings that agreed | **(auto)**. Not run, not copied |
| B | Kim, Sun, Baek, Raghunathan, Kolter, "Test-Time Adaptation Induces Stronger Accuracy and Agreement-on-the-Line", NeurIPS 2024 (vol. 37) | arXiv 2310.04941v2 (November 2024); NeurIPS proceedings paper `d96fcc07d623a9eba68616629911143a`; DOI 10.52202/079017-3820 | Proceedings PDF, 37 pages: main text, references, Appendices A to F (Algorithms 1 and 2, Tables 5 to 7, Figures 4 to 13), checklist | Page by page. Two automatic summaries of the arXiv HTML page agreed with it |
| B-v1 | First version of paper B, with another title: "Reliable Test-Time Adaptation via Agreement-on-the-Line" (October 2023; authors Kim, Sun, Raghunathan, Kolter) | arXiv 2310.04941v1 | PDF, 19 pages: all of it | Page by page |
| B-code | Code of paper B | The paper gives `github.com/EungyeupKim/TTALine` | **Nothing.** The address answered "not found" on 28 December 2026, and the author's public list did not show it | Could not be opened |
| - | Review pages of A and B | OpenReview `EZZsnke1kt`, `giXUx4VH9t` | **Nothing.** The site asked for a browser check | Could not be opened |

B-v1 is an earlier draft of B. Where they differ, B is the published paper. B-v1 is still useful: it states
defaults that B leaves out, and it has the only published use of ALine for "does adaptation help or hurt".

## 2. The method, step by step

### 2.1 Quantities (A, Section 3.1, Eq. 1 and 2)

- A set `H` of `n` models. All were trained on the same in-distribution (ID) training data.
- `pred_i(x)`: the class that model `i` predicts for image `x`. A says `h(x)`; B, Eq. 1, calls it the model's
  normalized logits but compares it to the label, so it is the predicted class **(assumed)**. B-v1 says final
  classification outputs.
- **Labelled ID data**: `m_ID` images `x` with labels `y`, from the ID distribution, not used for training.
- **Unlabelled shifted (OOD) data**: `m_OOD` images. No labels are used.
- `acc_ID(i)` = share of the ID images with `pred_i(x) = y`.
- `agr_ID(i, j)` = share of the ID images with `pred_i(x) = pred_j(x)`. No labels needed.
- `agr_OOD(i, j)` = the same share on the shifted images.
- `acc_OOD(i)`: the unknown. It is what the method estimates.

### 2.2 The probit transform (A, Section 3.2 and footnote 1)

`probit(p) = Phi^-1(p)`, the inverse of the standard normal distribution function `Phi`. It maps a share between
0 and 1 to a real number. A applies it to ID and OOD accuracy and to ID and OOD agreement. The way back is `Phi`.
`probit(0)` and `probit(1)` are infinite. Neither paper says what to do then (see section 4).

### 2.3 The observation (A, Section 3.3 and Eq. 3)

For many shifts, over the models of `H`:

```
probit(acc_OOD(i))    = a * probit(acc_ID(i))    + b        (accuracy on the line)
probit(agr_OOD(i, j)) = a * probit(agr_ID(i, j)) + b        (agreement on the line, same a and b)
```

A states three properties. (i) When the accuracy line is strong (R^2 at least 0.95), the agreement line is strong
too. (ii) Then both lines have almost the same slope and bias. (iii) When the accuracy line is weak (R^2 at most
0.75), the agreement line is weak too. The two R^2 limits only sort the eight shifts of the paper into groups
(footnote 2). Property (ii) was found for neural networks only (A, Section 3.4).

### 2.4 Fitting the line on pairwise agreements (A, Eq. 4; Algorithm 1, lines 3 and 4)

```
(a_hat, b_hat) = the a, b that minimise   sum over pairs (i, j), i != j, of
                 ( probit(agr_OOD(i, j)) - a * probit(agr_ID(i, j)) - b )^2
```

- Ordinary least squares with an intercept. One point per pair of models.
- Eq. 4 sums over `i != j` (every pair twice). Algorithm 1 has `n(n-1)/2` rows (every pair once). Both give the
  same line **(ours, checked in `aline_formula_check.py`)**.
- No label is used. This is the only place where `b_hat` is estimated.

### 2.5 ALine-S (A, text after Eq. 4)

```
ALine-S(i) = Phi( a_hat * probit(acc_ID(i)) + b_hat )
```

It uses the model's own ID accuracy and the common line. It does not use the model's own agreements on the
shifted images.

### 2.6 ALine-D (A, Eq. 5 and 6; Algorithm 1, lines 5 to 13)

Averaging the accuracy line over two models `j`, `k`, and replacing `b` with the help of the agreement line, gives
for every pair:

```
( w_j + w_k ) / 2  =  probit(agr_OOD(j, k))
                      + a_hat * ( ( probit(acc_ID(j)) + probit(acc_ID(k)) ) / 2  -  probit(agr_ID(j, k)) )
```

with the unknowns `w_i = probit(acc_OOD(i))`. In matrix form:

1. `A` has one row per pair and `n` columns. The row of pair `(j, k)` has 1/2 in columns `j` and `k`, 0 elsewhere.
2. `rhs` has one entry per pair: the right-hand side above. It needs `a_hat` but not `b_hat`.
3. `w* = argmin || A w - rhs ||^2` (least squares).
4. `ALine-D(i) = Phi(w*_i)`.

- At least 3 models are needed for a unique solution (A, Section 4).
- **(ours)** With all pairs present the solution has a closed form:
  `w_i = 2/(n-2) * ( s_i - S/(n-1) )`, where `s_i` is the sum of `rhs` over the pairs that contain model `i` and
  `S` is the sum of `rhs` over all pairs. Checked against the least-squares solver.
- **(ours)** If pairs are left out, the solution is unique only if every group of models that is linked by kept
  pairs contains a cycle of odd length (for example a triangle). A model with no kept pair gets no estimate.
  A plain least-squares call would silently return 0 for it, which `Phi` turns into 0.5. An implementation must
  check this.

### 2.7 What data and labels are needed

| Need | In A | In B |
|---|---|---|
| Labelled ID data | A labelled ID validation set (Section 3.1). The figures use the ID test set (for example "CIFAR-10 Test") | ID test data with labels; figure axes say "CIFAR10 test" |
| What the ID labels are used for | Only `acc_ID`. `agr_ID` needs the images, not the labels | Same |
| Shifted data | Unlabelled | Unlabelled; the same stream on which the model adapts |
| Number of ID and shifted images | Not stated | Not stated for the main results. Appendix D: on CIFAR10-C and CIFAR100-C, 5% of the ID data gives almost the error of 50% |
| Several models | Yes, at least 3 for ALine-D | Yes |
| Calibration or temperature | None; the method uses predicted classes (Section 2) | None |

For CIFAR-10-C, the shifted images are corrupted copies of the same test images that serve as ID data. A and B
use both together, so image overlap between ID and shifted data is normal in these papers **(assumed for the
exact share; B says the corruptions are applied to the original data sets)**.

### 2.8 Paper B: how the models are adapted and tested (B, Section 3.1, Appendix A.4, Algorithm 1)

Algorithm 1 of B (the online test on ID and shifted data during adaptation), for one model:

1. Take the next batch of ID images and the next batch of shifted images.
2. **Update the model with the adaptation loss on the shifted batch only.** No label is used.
3. Predict the ID batch with the updated model. Add the predictions to `P_ID`.
4. Predict the shifted batch with the updated model. Add the predictions to `P_OOD`.
5. Go to the next pair of batches. At the end, accuracy and agreement are computed from `P_ID` and `P_OOD`.

So:

- **The model is never adapted on ID data.** The ID batches only pass through the model that is being adapted on
  shifted data. ID accuracy and ID agreement are those of the shift-adapted model.
- The test is online: every batch is predicted by the model state right after the update on that batch.
  `P_ID` and `P_OOD` mix predictions of many model states.
- B-v1, Algorithm 1, says the same and puts the loop over the models of `H` inside the loop over batches.
  B-v1, Appendix A.1, adds: adaptation is online with no reset between batches.
- Whether the ID batch is normalised with its own batch statistics is not stated. In the usual Tent-style code
  it is **(assumed)**.
- ALine (Algorithm 2 of B, the same as section 2.4 to 2.6 above) is then applied to `P_ID`, the ID labels and
  `P_OOD`. It is applied to the models after adaptation, and separately to the models without adaptation
  ("Vanilla") for comparison (B, Section 5.1).

**Adaptation methods (B, Section 3.1):** SHOT, BN_Adapt, TTT, TENT, ConjPL, ETA, SAR. All but SAR run on
convolutional networks with batch normalisation. SAR runs on vision transformers only. ETA is cited as the
EATA paper (Niu et al., 2022). B-v1 also has SAR results on CIFAR10-C. T3A appears only in the ablation.

**Shifts (B, Section 3.1 and Appendix A.2):** CIFAR10-C, CIFAR100-C, ImageNet-C (15 corruption types each,
**severity 5 only**), CIFAR10.1, ImageNetV2, ImageNet-R, Camelyon17-WILDS, iWildCAM-WILDS, FMoW-WILDS.

**The sets of models (B, Sections 3.2 and 4.2, Appendix A.1 and A.3, Tables 5 and 6).** Two kinds:

1. *Different architectures, the same adaptation settings.* For CIFAR-10 and CIFAR-100, Table 5 lists 22
   architectures (ResNet-18/26/34/50/101, WideResNet-28, PreActResNet-18/34/50/101, RegNet X200/X400/Y400,
   VGG-11/13/16/19, MobileNetV2, PNASNet-A/B, SENet-18, GoogLeNet), trained from scratch by the authors.
   ImageNet: 25 architectures with public pretrained weights. WILDS: 13.
2. *One architecture, one adaptation hyperparameter varied, the others fixed.* Table 6, CIFAR-10 and CIFAR-100:
   learning rate (10 values from 1e-5 to 5e-1), batch size (1, 2, 4, ..., 256), adaptation steps (1 to 5), and
   the checkpoint of the ID training (epochs 100, 110, ..., 190 of 200).

The paper finds that models of one adaptation method with different hyperparameters lie on one line
(Section 3.2), and that different adaptation methods have different lines (Section 5.2). It fits the line
**separately for each adaptation method**.

**Number of models.** B gives no count for any set. The introduction says over 40 architectures, Section 3.1
says over 30, Table 5 lists 22, 25 and 13. The pools of Table 6 give 5 to 10 models for a hyperparameter set.
B-v1, Appendix A.4 and Figure 6, varies the number of models from 3 up to 12 and reports low error already
with 3 models when architectures or checkpoints vary, and a fast drop with a few more models.
A-app, Appendix G **(auto)**: ALine-D does well with fewer than 15 models where the line holds.

### 2.9 What the papers do with the estimates

| Use | Rule | Where |
|---|---|---|
| Estimate the accuracy of each model on shifted data | ALine-S and ALine-D. Error measure: mean absolute error in percentage points against the true accuracy | A, Table 2; B, Table 2 |
| Check that the estimate can be trusted | Look whether ID and OOD agreement lie on a line. No number is given at which to stop | A, Sections 3.4 and 5.1 |
| Choose a model or a hyperparameter value | **Take the model with the best ID accuracy.** ALine is not used for this step. In B the ID accuracy is that of the shift-adapted model (section 2.8) | A, Section 4 "Model selection"; B, Section 5.2 and Table 3 |
| Choose the adaptation method | For each method, take its best-ID model and its ALine estimate; choose the method with the highest estimate. S or D is not said | B, Section 5.2, Figure 3 |
| Say whether adaptation helps or hurts | Estimated accuracy of the adapted model minus estimated accuracy of the unadapted model, both by ALine. Reported for 8 shifts and 4 methods, for one default architecture (ResNet-26 on CIFAR) at a fixed learning rate. The sets of models behind the two estimates are not stated (**assumed**: the adapted and the unadapted architectures, each set with its own line, as in its Table 1). All 32 signs agree with the truth; sizes can be far off (ImageNet-C Gaussian noise, SHOT: true +24.53, estimated +13.45) | **B-v1 only**, Section 3.1, Table 2, Appendix A.1. B keeps one sentence on this (Appendix B) and no table |
| Calibrate without labels | Temperature set so that mean confidence equals the estimated accuracy | **B-v1 only**, Section 3.2 |

### 2.10 Reported results and failure cases

Numbers read from the tables. MAE = mean absolute error of the accuracy estimate, percentage points.

- **A, Table 1** (R^2 of accuracy line / agreement line): CIFAR-10C Fog 0.995 / 0.996; CIFAR-10C Snow
  0.974 / 0.974; Camelyon17 0.263 / 0.226; iWildCam 0.738 / 0.424.
- **A, Table 2** (ALine-D / ALine-S / ATC / AC / DOC / Agreement): CIFAR-10C Fog 1.45 / 1.75 / 1.78 / 4.47 /
  3.93 / 3.47; Snow 1.32 / 1.97 / 1.31 / 5.94 / 5.49 / 2.57; Camelyon17 5.47 / 8.31 / 11.93 / 13.30 / 13.57 /
  6.79; iWildCam 4.95 / 6.01 / 12.12 / 4.46 / 5.02 / 7.35.
- **A, failures:** where the line is weak, the error is about 5 points (Section 5.1). On iWildCam average
  confidence is better than ALine-D (Table 2). The slopes differ significantly on CIFAR-10.2 (Table 1). The
  matching of the two lines holds for neural networks only. Checkpoints of one training run give a slightly worse
  estimate than independent models (Section 5.3: 2.19 on CIFAR-10.1, 3.61 on ImageNetV2).
- **B, Table 2, CIFAR10-C** (ATC / DOC-feat / AC / Agreement / ALine-S / ALine-D): Vanilla 8.31 / 15.03 / 17.42 /
  5.45 / 6.02 / 5.87; TENT 4.25 / 4.65 / 7.66 / 1.79 / 0.97 / 0.77; ETA 4.58 / 4.50 / 7.68 / 1.76 / 0.92 / 0.72;
  BN_Adapt 3.69 / 4.79 / 7.53 / 1.93 / 1.12 / 0.91. The paper does not say whether these rows are means over the
  15 corruption types. B-v1 says so for its own Table 1.
- **B, Table 3** (selection by best ID accuracy, gap to the best model in accuracy points): CIFAR10-C average
  0.36; ImageNet-C 4.0; ImageNet-R 1.34; Camelyon17 0.62.
- **B, failures and limits:**
  1. Very small learning rates (1e-5) leave the line; selecting the learning rate on ImageNet-C has a gap of
     9.70 points (Section 5.2).
  2. Methods that do not adapt batch-normalisation layers give weaker lines. T3A: R^2 0.80 (accuracy) and 0.46
     (agreement). Models without normalisation or with layer normalisation: weaker than after BN_Adapt. SAR on
     transformers: stronger than without adaptation, but less consistent (Section 6, Table 4).
  3. Not every row improves: on ImageNet-C the ALine error after BN_Adapt (6.16 / 6.09) is not below Vanilla
     (6.00 / 5.95); on iWildCAM ALine-D after TENT and ETA (2.96, 2.82) is not below Vanilla (2.82) (Table 2).
  4. The method needs enough ID data at test time and several models, so it costs computation (Section 7).
  5. Settings with one image per batch are named as an open question (Section 6).
- **B-v1, failure:** for TTT with different learning rates, ID and OOD accuracy are negatively related; choosing
  by ID accuracy fails there (Section 5, Figure 4; gap 3.71 points in Table 4).
- Neither paper studies streams with a shifted class mix (one class only, or one class dominating).

### 2.11 Where the sources disagree

1. **ALine-S formula.** A, Eq. 3: the ID accuracy is probit-transformed before the line is applied. B and B-v1,
   Algorithm 2, line 5: the printed line applies `a_hat` and `b_hat` to the plain ID accuracy. B says it uses the
   method of A, so we read this as a misprint and follow A **(assumed)**.
2. **Pairs.** A, Eq. 4: sum over `i != j`. A, Algorithm 1: `n(n-1)/2` rows. Same result (section 2.4).
3. **A-code against A (auto).** The notebook keeps only pairs whose ID agreement and OOD agreement both lie
   between 0.05 and 0.98, loops over `j >= i` (a model paired with itself has agreement 1 and is then removed by
   that filter), fits the line with ordinary least squares with an intercept, solves the system with a standard
   least-squares routine, and leaves ALine-S on the probit scale. The filter is not in the paper.
4. **B, number of architectures:** "over 40" (introduction), "over 30" (Section 3.1), 22 / 25 / 13 (Table 5).
5. **B, Vanilla error on CIFAR10-C Gaussian noise:** 11.99 in the introduction, 10.76 in Section 5.1.
6. **B, Table 4** prints 0.18 under accuracy and 0.39 under agreement for Vanilla; the introduction and Figure 1
   have agreement 0.18 and accuracy 0.39.
7. **B against B-v1.** B-v1 has 11 architectures for CIFAR, a learning-rate pool from 1e-4 to 1e-2, batch sizes
   up to 512, SAR on CIFAR10-C, and other numbers (Vanilla ALine-D 5.17, TENT 0.53 on CIFAR10-C). B is the
   published paper.
8. **A, claim against table.** The text says ALine-D beats earlier methods also where the line fails; on
   iWildCam it does not (Table 2).
9. **A, ImageNet models (auto):** 50 in Section 3.2, 49 in the appendix.

## 3. Hyperparameters and published defaults

| Item | Published value | Source |
|---|---|---|
| Tunable hyperparameters of ALine-S and ALine-D | None | A, Section 4 |
| Transform | Probit, on accuracies and agreements | A, Section 3.2 |
| Line fit | Least squares with intercept, all pairs of the set | A, Eq. 4 |
| Linear system of ALine-D | Least squares, weights 1/2 and 1/2 per pair | A, Algorithm 1 |
| Smallest number of models | 3 (ALine-D) | A, Section 4 |
| Filter on pairs | None in the papers. A-code: both agreements between 0.05 and 0.98 | A-code **(auto)** |
| Temperature, calibration | Not used | A, Section 2 |
| "Strong" / "weak" line | R^2 at least 0.95 / at most 0.75; descriptive only | A, Section 3.3 |
| ID data | Labelled ID validation or test data. Size not stated. 5% of the ID data is close to 50% on CIFAR10-C | A, Section 3.1; B, Appendix D |
| Adaptation optimiser in B | SGD with momentum 0.9; SAR uses sharpness-aware minimisation | B, Appendix A.3 |
| Severity of corruptions in B | 5 only | B, Appendix A.2 |
| Pools in B, CIFAR | Learning rate 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1; batch size 1, 2, 4, 8, 16, 32, 64, 128, 256; adaptation steps 1 to 5; ID-training checkpoints at epochs 100 to 190 in steps of 10 | B, Table 6 |
| Fixed settings in B when a factor is not varied | **Not stated in B.** | - |
| Fixed settings in B-v1, CIFAR | Learning rate 1e-3; batch size 128; one adaptation step; online, no reset; default architecture ResNet-26 | B-v1, Appendix A.1 |
| Fixed settings in B-v1, ImageNet and FMoW | Learning rate 2.5e-4; batch size 64; ResNet-50 | B-v1, Appendix A.1 |
| Pools in B-v1 | Learning rate, CIFAR: 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2. Batch size: 1, 2, 4, ..., 512. Steps 1 to 5 | B-v1, Appendix A.1 |
| Number of models in a set | Not stated in B. B-v1, Figure 6: 3 to 12 | B-v1, Appendix A.4 |
| Models in A | At least 150 per shift from an existing collection; 50 pretrained models for ImageNetV2; 29 pretrained models in one CIFAR-10C study; 30 checkpoints of one run in Section 5.3 (every 5 epochs of 150) | A, Sections 3.2, 5.2, 5.3; the count 30 is **(auto)** from A-code |

## 4. What the publications leave open

1. **Accuracy or agreement of exactly 0 or 1.** The probit value is infinite. No paper says what to do. A-code
   drops pairs outside 0.05 to 0.98 **(auto)**. With 2,000 images and very similar models, agreements above 0.98
   are likely on our grid **(assumed)**, so this choice matters and must be fixed before the run.
2. **How many ID and shifted images** are used in the main tables.
3. **Which set of models** stands behind B, Table 2, and how many models it has.
4. **The fixed adaptation settings in B** (learning rate, batch size, steps). Only B-v1 gives them.
5. **Batch normalisation for the ID batches** during the online test (own batch statistics or not).
6. **Whether ID and shifted batches have the same size and order across models** **(assumed: yes)**.
7. **How the error is averaged** (over models, over corruption types) in B, Table 2.
8. **Which ALine variant** ranks the adaptation methods in B, Figure 3.
9. **When to distrust an estimate.** A proposes to look at the agreement line but gives no rule.
10. **A decision for one model: adapt or keep the unadapted model.** B has no such rule. B-v1 reports an estimated
    gain or loss (section 2.9) but turns it into no decision rule, and its unadapted estimate needs several
    unadapted models. Nothing is said for the case of a single unadapted model.
11. **Sets of models that share all weights except normalisation parameters and differ by the adaptation stream.**
    The hyperparameter sets of B are of this kind for learning rate, batch size and steps, but always with one
    stream order **(assumed)** and one factor at a time.
12. **Streams with a shifted class mix, and adaptation that is tested on other images than it adapted on.** Not
    studied.
13. **Mixing unadapted and adapted models in one set.** Not done in either paper.

## 5. Use on our grid

### 5.1 What the grid offers (ours)

Facts from the generator and the runner of the earlier run (`published_baselines_cifar10c/colab/run_baselines.py`
and the generator file in its bundle), and from the saved records of that run. From the records only numbers that
need **clean** labels were read for this section; no accuracy on shifted images was used.

- For one stream seed, one corruption type and one severity there are 36 conditions (3 batch sizes x 3 stream
  compositions x 2 strengths x 2 repeats) and 3 adapters: **108 adapted models**, plus the one frozen model. The
  36 conditions follow each other in the order of the run. There are 60 such groups (5 seeds x 6 types x 2
  severities).
- All 108 models start from the same checkpoint. Adaptation changes only the weights and biases of the 20
  batch-normalisation layers: **9,600 numbers** of 11.17 million. Counted on the grid's ResNet-18.
- The adapted models have no stored normalisation statistics. They are evaluated with the statistics of each
  block of 512 images. The frozen model is evaluated with its stored statistics.
- Adaptation here is not online. The adapter makes 10 or 50 passes over a stream of 4 batches (Adam for Tent and
  EATA; SGD inside SAR). Then the fixed model is scored on a pool of 2,000 **other** images of the same type and
  severity.
- **Every condition draws its own evaluation pool** (200 images per class out of 1,000). Two pools of the same
  type and severity share about 400 images on average (40 per class; our calculation). The three adapters of one
  condition share the stream and the pool.
- Each stream seed has one **clean pool**: 2,000 class-balanced clean test images with labels. The earlier runner
  already passed every adapted model over this pool (to fit the temperature and the ATC thresholds), in blocks of
  512 with block statistics. It kept only summary numbers.
- About 400 of the 2,000 images of an evaluation pool are corrupted copies of clean-pool images. The earlier plan
  discloses this. In papers A and B the overlap is the normal case (section 2.7).
- In the earlier records the frozen model has clean-pool accuracy 0.857 to 0.872 (by stream seed). The adapted
  models have clean-pool accuracy between 0.768 and 0.876; 80% of them lie between 0.832 and 0.869. On the probit
  scale the range inside one group of 108 models is 0.21 to 0.41. No model collapses on clean images.
- In the earlier records the adapted model is more accurate on the clean pool than the frozen model in 652 of
  6,480 cells (SAR 432, EATA 124, Tent 96), and equal in 120.

### 5.2 What ALine needs that the earlier run did not keep

Only predicted classes, one byte per image and model:

1. **ID side.** For every adapted model: its predicted class for each of the 2,000 clean-pool images. For the
   frozen model: the same, once per stream seed. With the clean labels this gives `acc_ID` and, for any two
   models of the same stream seed, `agr_ID`. **No new forward pass** is needed; the pass exists already and its
   output must be kept.
2. **Shifted side.** For any two models of a set: predicted classes **on the same shifted images**. This is the
   one thing the grid does not give for free, because every condition has its own pool. See 5.4.

### 5.3 No adaptation on clean streams is needed

In B the model adapts on shifted batches only, and the ID images pass through that same model (section 2.8).
The closest thing on our grid is: the model adapted on the corrupted stream predicts the clean pool. That is the
pass of point 1 above. Running the adapters on clean streams and scoring those models on the clean pool is **not**
part of the published method. If it were added, it would be our own variant and would have to be named so.

### 5.4 Where the shared shifted images can come from

| Option | Shifted images used for the agreement of two models | Extra forward passes | Remarks |
|---|---|---|---|
| 1. Overlap | The images that the two models' own pools share, about 400 per pair | None | Cheap. Every pair uses other images. Agreement from 400 images is noisy: standard error up to 2.5 points (our calculation). The estimate is not for the images of the cell |
| 2. Common pool | One fixed pool of 2,000 images per stream seed, type and severity; every model of the group predicts it | 1 pass of 2,000 images per cell | Cheap. The estimate is for the type and severity, not for the cell's own 2,000 images. The true benefit of a cell is measured on its own pool, so the two differ by sampling noise of about 1 to 1.4 accuracy points (our calculation, if the two models differ in correctness on 10% to 20% of the images; that share is **assumed**). Some models will have adapted on a few images of the common pool |
| 3. Full cross-evaluation | The cell's own pool; all 108 models of the group predict every one of the 36 pools | 35 extra passes of 2,000 images per cell (each model predicts the 35 other pools of its group) | Closest to the papers and to the cell: the estimate is for exactly the images on which the benefit is measured. Cost: about 0.45 billion image passes in total. Our rough bound from the stored times of the earlier run: at most about 5 GPU hours on the GPU of that run, which is as much as that whole run took (5.1 GPU hours); several times more on a small Colab GPU **(assumed)**. Not measured |
| 4. Small set on the cell's own pool | The frozen model and the three adapters of the same condition (they share the pool): 4 models, 6 pairs; the slope `a_hat` taken from the group (option 1 or 2) | None beyond option 1 or 2 | A mix of two samples. Not in the papers. Only as a named variant |

The adapted models are tiny to keep: 9,600 numbers per cell (38 kB as 32-bit numbers, about 250 MB for 6,480
cells; our calculation). If they are stored, option 3 can be computed after the adaptation, in the same run or
later, without adapting again. Because the adapted models use block statistics, a model must predict a pool in
the same blocks of 512 and in the same image order as the cell's own measurement. Then the predictions of a
cell's own model are exactly those behind its measured accuracy.

In options 2 and 3 a model can have adapted, without labels, on some images of a pool that is not its own: a
stream is drawn from the images outside the model's own pool only. In B every model adapts on the very images
it predicts, so this is no step away from B, but it differs from the grid's rule that a model is scored on
images it has not seen.

### 5.5 The frozen model

The decision of the paper under revision compares the adapted model with the frozen model. So an estimate is
needed for both.

- The papers estimate unadapted models from a **set** of unadapted models with its own line. Our grid has one
  frozen model. ALine cannot be applied to it alone (at least 3 models).
- The project has two more source checkpoints from the replication study. Three ResNet-18 models with almost
  the same clean accuracy are the bare minimum for ALine-D and give no usable line **(assumed)**. They are also
  outside this grid.
- What remains is our own variant: **put the frozen model into the set of adapted models** and read its ALine-D
  estimate from the common system. This is not in the papers. B, Figure 1, shows different lines before and
  after adaptation, for its own sets of models. ALine-D still uses how often the frozen model agrees with the adapted
  models on the shifted images, so its estimate can move with the shift. ALine-S cannot: see the next point.
- **ALine-S turns into a comparison on clean images.** For two models of one set, the difference of their
  ALine-S estimates has the sign of `a_hat` times the difference of their clean-pool accuracies (our algebra).
  With a positive slope, "adapt if ALine-S is higher for the adapted model" is the same as "adapt if the adapted
  model is more accurate on the clean pool". This is the papers' own selection rule (best ID accuracy), used
  across the frozen and the adapted model. By the earlier records it would say ADAPT in about 652 of 6,480
  cells, whatever happens on the shifted images.

### 5.6 A possible definition for this run (to be fixed in PLAN.md before any cell; nothing here is decided)

- **Set of models `H` for a cell.** Closest to B (one line per adaptation method): the frozen model and the 36
  models of the same adapter, stream seed, type and severity (37 models, 666 pairs). Larger alternative: the
  frozen model and all 108 adapted models of the group (109 models, 5,886 pairs). One of them should be named
  primary in advance, the other reported as a check.
- **Predictions.** ID: clean pool of the stream seed; adapted models with block statistics, frozen model with
  stored statistics. Shifted: one of the options of 5.4, named in advance.
- **Estimates.** ALine-D as in 2.6 for every model of `H`. ALine-S as in 2.5, reported as the clean-accuracy
  rule it is.
- **Score of a cell.** `D = ALine-D(adapted model) - ALine-D(frozen model)`, both from the same system. Then the
  two rules of the earlier plan apply unchanged: ADAPT if `D > 0`; or ADAPT if `D >= tau` with `tau` from
  labelled calibration cells. A cell whose `D` is not a finite number is decided FREEZE and counted.
- **Pairs with extreme agreement.** Two candidates, both free of any look at results: (a) the filter of A-code,
  keep a pair only if both agreements lie between 0.05 and 0.98; (b) keep all pairs and move shares of 0 or 1 to
  half an image inside the range before the probit. One primary, one check.
- **Not-usable systems.** If a model has no kept pair, or the kept pairs do not fix the solution (section 2.6),
  the estimate is "not a number".
- **Diagnostics to store, not to tune on:** `a_hat`, `b_hat`, R^2 of the agreement line, number of kept pairs,
  per set.
- **Name.** Because of 5.5 and section 6, the honest name is "ALine-style" or "TTA/ALine-style", with the
  differences listed.

### 5.7 What must be stored during the run for ALine

| What | Per | Size |
|---|---|---|
| Image numbers and labels of the clean pool | stream seed | 2,000 numbers |
| Predicted classes of the frozen model on the clean pool | stream seed | 2,000 bytes |
| Image numbers of the evaluation pool, in the order of evaluation | condition | 2,000 numbers |
| Predicted classes of the frozen model on the evaluation pool | condition | 2,000 bytes |
| Predicted classes of the adapted model on its evaluation pool | cell | 2,000 bytes |
| Predicted classes of the adapted model on the clean pool | cell | 2,000 bytes |
| Option 2: predicted classes of every model on the common pool; the image numbers of that pool | cell; group | 2,000 bytes; 2,000 numbers |
| Option 3: predicted classes of all models of the group on every pool of the group, or the matrix of agreement counts per pool | condition | 109 x 2,000 bytes, or 109 x 109 counts |
| Adapted batch-normalisation weights and biases (allows option 3 later) | cell | 9,600 numbers |

The labels of the evaluation pools are not needed by ALine and must not be passed to it. They are needed only
for the measured accuracies, as before.

### 5.8 Checks that cost nothing

- The accuracy recomputed from the stored predicted classes equals the measured `a0` and `a_adapted` (the earlier
  runner already stops if not).
- The clean-pool accuracy from the stored classes equals the stored source accuracy of the model.
- In option 3, a model's predictions on its own pool equal those of its own cell.
- `aline_formula_check.py` in this folder: on numbers that lie exactly on one line, ALine-D returns the true
  accuracies; the closed form agrees with the solver; the cases without a unique solution are found.

## 6. Fidelity risks

1. **One checkpoint, one architecture.** The models of a set differ only in 9,600 normalisation parameters. The
   sets of A are independent models; the sets of B vary architecture or one hyperparameter. A found checkpoints
   of one run slightly worse than independent models. Our sets are less diverse than any set in the papers.
2. **Narrow range of clean accuracy.** Inside a group the clean-pool accuracies span about 0.2 to 0.4 probit
   units (5.1). The sets of B span a wide range; some panels of its Figures 2 and 8 have axes that start at 10%
   accuracy (read from the figures by eye). A line fitted on a narrow cloud has an uncertain slope. With 2,000
   images an agreement near 0.98 has a probit standard error of about 0.065 (our calculation).
3. **Several factors change at once**, including two that the papers do not study: the class mix of the stream
   and the sampled stream itself. Batch size, learning rate and passes change together with "strength".
4. **Not online.** B predicts each batch right after the update on it. Here a fixed model, adapted in 10 or 50
   passes over 4 batches, predicts other images. The evaluation blocks have 512 images whatever the adaptation
   batch size was; in B the batch size of adaptation is also the batch size of prediction **(assumed)**.
5. **Optimiser and methods.** B uses SGD with momentum 0.9; our Tent and EATA use Adam. B runs SAR on
   transformers only; ours runs on a ResNet-18 with batch normalisation. B names its method ETA and cites the
   EATA paper; ETA is the variant without the Fisher penalty **(assumed; that paper was not read again)**, and
   ours is EATA with the penalty. B uses severity 5 only; the grid has severities 1 and 5.
6. **The frozen model in the set** (5.5). Not in the papers. If the frozen model is off the line of the adapted
   models, its estimate is pulled toward the line, and the sign of `D` can be wrong in one direction.
7. **ALine-S is blind to the shifted images of the cell** (5.5). Only ALine-D can react to them.
8. **The estimate is joint.** The estimate for one cell uses 36 or 108 other adapted models on the same type and
   severity. No other estimator of the comparison had this resource. In a deployment with one adapted model the
   set does not exist; someone would have to run the other settings too. This must be said where the row is
   reported.
9. **Shared shifted images** (5.4). Options 1 and 2 estimate accuracy for the type and severity, not for the
   cell's own 2,000 images. Sampling noise of about 1 to 1.4 points then enters the decision, which matters for cells
   with a small benefit. Option 3 avoids this at a high cost.
10. **Extreme agreements.** Very similar models can agree on more than 98% of the images **(assumed for our
    grid; not measured)**. The filter of A-code would drop these pairs; keeping them adds noisy points. The
    papers give no rule. Whatever is chosen is our choice.
11. **ID data.** 2,000 clean test images, not the full test set. B, Appendix D, suggests that a few hundred to a
    few thousand ID images are enough on CIFAR10-C, for its own model sets.
12. **Unread code.** The code of B could not be opened. Its handling of pairs, of batch statistics on ID batches
    and of extreme values is unknown. The code of A was read only through an automatic reader and covers one
    figure.
13. **What a result would show.** A good row would show that agreement between many adapted copies of one model
    carries information about the benefit on this grid. A bad row would not show that the published method
    fails: the grid lacks the model sets for which the method was built.
