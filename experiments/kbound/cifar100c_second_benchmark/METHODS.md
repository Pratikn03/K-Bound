# Method notes for the CIFAR-100-C run: ALine, MORPHEUS, POEM, CAG-Nest

Written 28 December 2026, before any code of this run existed and before any CIFAR-100-C cell was computed in this project.
`PLAN.md` says what is run and how it is judged. This file says what each method is, what we build, and where we differ.

**Sources.** The facts about the papers come from four reading notes in `closest_methods_cifar10c/notes/`: `aline.md`, `morpheus.md`,
`poem.md`, `zheng.md`. They name every source and say what was read directly and what only through a reading tool. The papers were not
read again for this file, with one exception: `poem.py` and `cifar_office.py` of POEM's public code were opened on the repository page on 28 December 2026 to settle one point (3.2). No author code was run or copied. Everything here is **our own implementation of published definitions**.

**Words.** *Condition*: one stream and one pool (type, severity, batch size, class mix, strength, repeat, stream seed). *Cell*: one condition and one
candidate (Tent, EATA or SAR). *Pool*: the 2,000 images on which accuracy is measured. *Held-out source images*: 5,000 clean CIFAR-100
training images, 50 per class, that no model was trained on. `f0`: frozen model. `fa`: adapted model. `B`: accuracy of `fa` minus accuracy of `f0`
on the pool. `K` = 100 classes. `ln`: natural logarithm. "Our choice" marks what no source prescribes. R0 to R7, R5p and R5x are the run parts of `PLAN.md` (A3 and the entries at its end).

**Corrected on 28 December 2026, about 19:00, before any cell was computed.** The four papers were then read in full, page by page. The corrections change names, explanations and one table row (ALine-S with two lines). They change no formula and no constant. The list is in `PLAN.md`, section G.

## 0. Overview

| Published method | Name of our rule in every table | How faithful | Runs on |
|---|---|---|---|
| TTA/ALine | **TTA/ALine-style (ALine-D formula, our model sets)** | formulas as published; the sets of models and the calibrated thresholds are ours | all cells of both models; and long streams for model 1 (R5, R5p, R5x) |
| ALine-S | **ALine-S-style, two lines (H32 and V)** and **ALine-S-style, one set H33 (compares clean accuracy)** | formula as published; in the second form it only compares clean accuracy (1.3) | second table |
| - | **clean-stream variant (ours)** | not the published method | second table (R3) |
| MORPHEUS | **MORPHEUS-style** (three forms) | only "-style" is possible: the paper prints limit statements for four of the five numbers, but not how they are computed on target data | all cells of both models |
| POEM, the adapter | **POEM (our implementation), one pass over 4 batches; no step in 75% of conditions** | rules as published; the streams of the grid are far shorter than its own | all conditions of both models |
| POEM, the adapter | **POEM (our implementation), long stream** | nearer to its own setting | long streams for model 1 (R5, R5p, R5x) |
| POEM with replay | **POEM-style, replayed** | not the published method | model 1, all conditions (R6) |
| POEM's monitor | **POEM-monitor-style** | the detector is published, its use as a decision rule is ours | all cells of both models |
| CAG-Nest | **CAG-Nest (our implementation, separate pool)** and **CAG-style, whole update** | follows paper and public code; other images are scored; the second form is our reduction | Part C, only if confirmed |

The main tables show source model 1 (ResNet-18). The same tables for source model 2 (VGG-16 with batch normalization) go into the supplement.

Common to all scores: a rule never sees a label of the cell that it decides. **One exception among the simple rivals of `PLAN.md`, A8:** the *median-radius margin*. The radii of the other types were calibrated on cells that include the scored type, so labels of scored cells enter that margin indirectly. It is shown only for comparison with the earlier analysis.
A cell whose score is not finite is FREEZE and is counted.

## 1. TTA/ALine

### 1.1 The published method

Take several models. On clean data with labels, measure the accuracy of each model and the agreement of each pair (share of images with
the same predicted class). On shifted data without labels, measure the agreement of each pair. After the probit transform, agreement on clean and on shifted data often
lies on a line, and accuracy lies on nearly the same line. ALine-S puts the clean accuracy of a model on that line. ALine-D solves a small linear system that also uses how
often the model agrees with the others on the shifted images. The second paper applies this **after** test-time adaptation, with one line for each
adaptation method. Its sets hold different architectures, or one architecture with one setting varied. The models adapt on shifted data only; clean images just pass through them.

### 1.2 What we build

`probit` = inverse of the standard normal distribution function `Phi`.

1. **Sets of models. The adapted and the frozen model each get their own set and their own line**, as in the papers.
   - **`H32`, for the adapted model:** the 32 adapted models of the **same source model, candidate, stream seed, corruption type and severity** (8 combinations of batch size and class mix x 2 strengths x 2 repeats). 32 models, 496 pairs. One line per adaptation method, as in the paper. The frozen model is not in it.
   - **`V`, for the frozen model:** the training checkpoints of epochs 50, 55, ..., 100 of the same source model, not adapted. 11 models, 55 pairs; epoch 100 is `f0`. The first paper uses checkpoints of one training run as a model set (its Section 5.3), and the second paper lists checkpoints from the second half of training among its sets. All 20 checkpoints are stored; the choice of these 11 is ours and was made before the run.
   - Check set `H33`: the frozen model and the 32 adapted models in one system, 528 pairs. This was the main set of the draft.
   - Check set `H97`: the frozen model and all 96 adapted models of the three candidates; 4,656 pairs.
   - Check set `H66`: the two sets `H33` of **both architectures** together; 66 models, 2,145 pairs. The paper's sets hold different architectures. This is possible because both source models get the same streams and pools. It uses only stream seeds that are complete for both.
   - Check set `H12`: only iid cells of severity 5; the 12 iid models (3 batch sizes x 2 strengths x 2 repeats) for `fa`, `V` for `f0`.
2. **Clean side.** Each model predicts the 5,000 held-out source images in blocks of 512 (`fa` with batch statistics, `f0` and the other checkpoints with stored statistics).
   This gives `acc_ID(i)` and `agr_ID(i,j)`.
3. **Shifted side.** Each adapted model predicts **all 10,000 images** of its type and severity once, in blocks of 512 in one fixed shuffled order that is the same for all models. The frozen
   model and the other checkpoints do so once per type and severity. So all models of a set have predictions for the same images. For a cell, `agr_OOD(i,j)` is counted on **the 2,000 images of that cell's own pool**.
4. **Pairs.** A pair with an agreement of exactly 0 or 1 on either side is left out, because its probit is infinite (our choice). All other pairs are kept: the
   papers name no filter. An accuracy of exactly 0 or 1 is moved half an image inside. Check form: keep only pairs whose two agreements lie from 0.05 to 0.98, the filter in the first paper's public notebook.
5. **Line.** Ordinary least squares with intercept: `probit(agr_OOD) = a * probit(agr_ID) + b`, one point per pair.
6. **ALine-S:** `Phi(a * probit(acc_ID(i)) + b)`.
7. **ALine-D:** for each kept pair, `(w_j + w_k)/2 = probit(agr_OOD(j,k)) + a * ((probit(acc_ID(j)) + probit(acc_ID(k)))/2 - probit(agr_ID(j,k)))`. Solve for `w` by least squares; `ALine-D(i) = Phi(w_i)`.
8. **Score of a cell, main form:** `D = ALine-D(fa in H32) - ALine-D(f0 in V)`. Two systems, each with its own line; in both, agreement on shifted images is counted on the cell's own pool. In the check sets `H33`, `H97` and `H66` both estimates come from the same system. Native rule: ADAPT if `D > 0`. Calibrated rules: ADAPT if `D >= tau` (`PLAN.md`, B1).
9. **Not usable (score "not a number"):** fewer than 3 kept pairs; all clean agreements equal; a slope or estimate that is not finite; or `w` of `fa` or of `f0` not fixed by the kept pairs. The last point is tested:
   the unit vector of the model must lie in the row space of the system (remainder at most 1e-9). A plain solver would silently return accuracy 0.5 there.

**The clean side, and the clean-stream runs.** In the paper a model adapts on shifted batches only, and clean images just pass through it. The clean side of all rules above is therefore the pass of step 2; it is part of R1, R2 and R7. The run plan of the authors also asks for clean-stream runs (R3). They serve one check form,
**"clean-stream variant (ours)"**: `acc_ID` and `agr_ID` of a model come from its *partner*, the model of the same candidate, batch size, class mix, strength, repeat and stream seed that was adapted on a **clean** stream (clean test images). The partner predicts the same 5,000 held-out images. The shifted side and the set `V` do not change.
This is **not** the published method. It asks whether the line holds better when "clean" means "adapted without a shift". It stands in the second table and is never called ALine.

**Diagnostics, reported and never used to decide:** `a`, `b`, number of kept pairs, `R^2` of the agreement line, `R^2` of the accuracy line and its slope and intercept (needs labels), mean absolute error
of ALine-D and ALine-S against the measured accuracy, share of cells in which `D` and `B` have the same sign; each by severity and candidate, and separately for `V`. The first paper uses the limits 0.95 (strong) and 0.75 (weak) to sort its eight shifts. We report the shares of sets in these ranges.

### 1.3 Deviations

1. **All models are copies of one source model.** They differ only in 9,600 normalization numbers (VGG: 8,448). Many published sets are more diverse, and `H66` has two architectures, not twenty. But the second paper also uses one source model with one adaptation setting varied, and reports strong lines for it.
2. **Several settings change at once** in a set (batch size, class mix, strength, stream). In its hyperparameter sets the second paper varies one factor. Neither paper studies a changed class mix.
3. **The set for the frozen model, `V`, holds checkpoints of one training run and no different architectures.** The first paper found the estimates from such checkpoints slightly worse than from independent models. The checkpoints before the last one were taken while the learning rate was still higher, so they are not finished models.
   In the check sets `H33`, `H97` and `H66` the frozen model stands among adapted models. Neither paper does this. If `f0` is off their line, its estimate is wrong in one direction for all cells.
4. **Not online.** We score fixed models on a pool. The second paper, the one that adapts, predicts each batch right after the update on it.
5. **Prediction blocks.** On the shifted side the images of a pool are predicted among the 10,000, not in the blocks of the measured accuracy. Predictions of `fa` can differ slightly. The size of this difference is reported.
6. **Unlabeled overlap.** Some of the 10,000 images were in the adaptation stream of a model. In the second paper every model adapts on the images it predicts.
7. **Other optimizers, SAR on a convolutional network, EATA with the Fisher penalty,** as in our main grid.
8. The second paper prints ALine-S without the probit of the clean accuracy. We follow the first paper.
9. **The sign rule follows the first version of the second paper**, which reports the estimated gain of adaptation. The calibrated thresholds are ours.
10. **The two estimates of a cell have separate errors.** An error of one line does not cancel in the difference. Which sets stand behind the two estimates in that early version is not stated.

11. **The frozen side may be weak.** The second paper finds large errors for unadapted models: 7.22 points on CIFAR-100-C, against 0.88 after Tent. So errors in our score may come mostly from the frozen side.

**ALine-S as a rule.** Inside one set, ALine-S only compares clean accuracy: the difference of two values has the sign of `a` times the difference of the clean accuracies. With separate lines for adapted and unadapted models, it also uses agreement on the shifted images. Both forms stand in the second table:
"ALine-S-style, two lines (H32 and V)", which is closer to the papers, and "ALine-S-style, one set H33 (compares clean accuracy)".

### 1.4 What a result says

- It says whether agreement among many adapted copies of one model tells when to adapt on this grid.
- It does not say how good the published method is with the model sets it was made for.
- The score of one cell uses the outputs of 31 other adapted models. No other rule here has that. A user would have to adapt the one model with several settings, as the second paper proposes. The frozen side needs checkpoints of the training run.

### 1.5 Closer to the published setting: long streams (R5, R5p and R5x, model 1)

The second paper tests severity 5, online, with one factor varied at a time. The long streams of 3.3 allow this for the learning rate, one of its factors.
- **Set:** for one stream and one candidate (Tent, EATA, SAR, POEM), the six models with the six rates: 6 models, 15 pairs. Batches of 16.
- **Shifted side:** the online predictions of the 8,000 stream images. **Clean side:** the predictions of 8,000 held-out images, batch by batch beside the stream (5,000 images, 3,000 of them twice), with batch statistics and without an update on them.
- Both sides are predicted by the same model state, the one **before** the update on the stream batch. The paper predicts both right after the update. So our predictions are one step older. This saves a second pass over the stream and is the same for all models.
- **Frozen model:** set `V`, its clean side on the 5,000 held-out images, its shifted side on the 8,000 stream images.
- **Reported at severity 5:** mean absolute error of ALine-D against the online accuracy, and the share of streams in which the estimated gain over the frozen model has the right sign. For each rate; 0.001 is the main one. Severity 1 is shown next to it.
- **Still different:** six learning rates instead of ten; other optimizers; predictions one step older. The one-model set itself follows the second paper.

## 2. MORPHEUS

### 2.1 The published method

Before any adaptation, look at the frozen model on the unlabeled target data. Compute its mean entropy, or five "neural collapse" numbers from the embeddings, with
predicted classes in place of labels. Random forests, trained on past shifts with labels, predict the accuracy after each adaptation method. The method with the highest prediction is used.

The paper is a four-page workshop paper. It prints limit statements for four of the five numbers, but not how they are computed on target data; the fifth is only cited. It gives no setting of the forests and no public code. Its text and its appendix describe the first number differently.
**A faithful implementation is not possible from public information.** We build a "-style" rule and fill every gap with a written choice.

### 2.2 Features

For a set `S` of `N` images and the frozen model in evaluation mode: embedding `h_i` (512 numbers in front of the last layer), softmax `p_i`, predicted class `c(i)`, last-layer weights `W` (100 x 512). Both source models have 512 numbers there.
`P`: the predicted classes that occur in `S`; `k`: their number; `mu_c`: mean embedding of predicted class `c`; `mu`: mean of all embeddings of `S`; `M`: columns `mu_c - mu` for `c` in `P`; `W_P`: rows of `W` for `P`. 64-bit arithmetic.

| Name | Formula |
|---|---|
| `ENT` | mean over images of `- sum_j p_ij ln p_ij` |
| `NC1_app` | `trace(Sw * pinv(Sb)) / k`, `Sw` = mean over images of `(h_i - mu_c(i))(h_i - mu_c(i))^T`, `Sb = M M^T / k`; singular values below 1e-10 of the largest count as zero |
| `NC1_text` | mean over images of the sum of absolute values of `h_i` |
| `NC2a` | standard deviation over mean of the lengths of `mu_c - mu` over `P` (divisor `k`) |
| `NC2b` | mean over pairs of different classes in `P` of `abs(cos(mu_c - mu, mu_c' - mu) + 1/(k-1))` |
| `NC3` | Frobenius norm of `W_P^T/norm(W_P) - M/norm(M)` |
| `NC4` | share of images whose nearest `mu_c` is that of their predicted class |
| `NC5` | mean over the 100 classes of `abs(cos(m_c, mu))`; `m_c` = mean embedding of the clean training images of class `c` (true labels, the 45,000 images of the training part) |

`NC1_app`, `NC2a`, `NC3` need `k >= 2`; `NC2b` needs `k >= 3`. A value that is not defined becomes -1 (all defined values are zero or larger) and is counted.

**Sets.** Each feature is computed twice: on the images of the stream and on the pool. **Forms**, all three reported in the main table because no source says which is "the" method:

| Form | Inputs |
|---|---|
| MORPHEUS-style, entropy | `ENT` on both sets (2 numbers) |
| MORPHEUS-style, geometry (appendix) | `NC1_app`, `NC2a`, `NC2b`, `NC3`, `NC4`, `NC5` on both sets (12 numbers) |
| MORPHEUS-style, geometry (text) | the same with `NC1_text` for `NC1_app` (12 numbers) |

Second table: the same forms with the stream only and with the pool only.

### 2.3 Forests, training cells, rule

- `sklearn.ensemble.RandomForestRegressor` with library defaults (100 trees) and `random_state` 0; seeds 1 to 4 are reported as a spread.
- One forest for each candidate and strength predicts the accuracy of `fa`. One forest for each strength predicts the accuracy of `f0`. In source 1 a method has fixed settings, so a candidate at one strength counts as one method.
- **Training cells:** scheme (a), all cells of the other 14 corruption types from all analysed stream seeds; scheme (b), the cells that the gate uses for fitting and calibration in the same fold.
- **Rule for a cell:** ADAPT if the predicted accuracy of `fa` is larger than that of `f0`. The predicted difference is also used as a score with the calibrated rules of `PLAN.md`, B1; there the scores of calibration cells come from forests that did not see them. There is no form without labeled cells, so there is no "native" row.
- **Second analysis, the method's own task:** for each condition choose among frozen, Tent, EATA and SAR the one with the largest predicted accuracy, scheme (a). See `PLAN.md`, B3.
- Also reported: `R^2`, mean absolute error and root mean squared error of the predicted accuracies.

### 2.4 Deviations and risks

1. The feature formulas, two numbers for NC2, the direction of NC4 and the data for NC5 are our readings.
2. The forests use library defaults, because no setting is published. We have no confirmation from the authors.
3. The main published runs have severity 5, five training types, 5,000 or 6,400 images per domain and no skewed class mix; there is also a split by severity. We train on 14 types. Our streams have 32 to 800 images, and **with 100 classes** a stream of 32 images holds at most 32 classes, most of them with one image. Then `NC4` is close to 1 by
   construction and `NC1_app` is small. Features depend on the size of the set, so a forest can recognize the batch size. This can help the rule; the paper does not describe it.
4. The paper names the choice whether to adapt at all, but its algorithm has no "keep" candidate. We add one.
5. The method predicts the accuracy on the images that are adapted on. We predict it on the separate pool.
6. The method cannot see what the candidate did. That is its design and not a fault of the port: it needs no adaptation before it decides. The gate needs the adapted model.

### 2.5 What a result says

It says how well this **kind** of evidence, regressor and rule decides on our grid with the labeled cells the gate has. It says nothing about the authors' code or their benchmarks. Source 2 of the
note reports results of its own implementation on CIFAR-100-C; our numbers must not be compared with them, because its deployments and actions differ.

### 2.6 Closer to the published setting: long streams (R5, model 1)

The published runs have severity 5 and 5,000 or 6,400 images per domain. The streams of R5 have 8,000 images with the natural class mix.
- **Features:** as in 2.2, frozen model, on the 8,000 stream images only.
- **Actions:** frozen, batch statistics only, Tent, EATA, SAR, POEM (full loss), all at the rate 0.001 (for POEM no fair rate, see 3.3). One forest for each action predicts its online accuracy.
- **Training:** the streams of the 14 other types at severity 5, all five stream seeds: 70 streams. The scored type is left out.
- **Reported at severity 5:** regret against the best action, share of exactly best choices, always each action; and mean absolute error and `R^2` of the predicted accuracy. Three forms: entropy, geometry (appendix), geometry (text).
- **Still different:** the actions are ours, 70 training rows are few, and the feature formulas are our readings.

## 3. POEM

### 3.1 The published method

POEM is an adapter, not an estimator and not a rule for choosing. It learns the distribution of the entropy of the frozen model on clean source images. On the test stream it bets, sample by sample, that the entropies no longer follow this
distribution. The bet sets a target entropy for each sample, and the model takes one step toward the targets. Without shift the bet stays near zero and the model hardly moves. For the first 100 samples the model does not move at all.

### 3.2 The adapter we build

Constants from the paper: clip `D = 1.8`, betting rate `gamma = 1/(8 sqrt 3)`, start `eps = 0`, delay 100 samples.

1. **Source entropies:** `f0` in evaluation mode on the 5,000 held-out source images. `F` is the linear interpolation through (distinct sorted entropy `q_k`, share at or below it `p_k`); below `q_1` it is `p_1`, above the largest it is 1. `Finv` is
   the interpolation the other way; below `p_1` it is `q_1`.
2. **For each batch of the stream,** one forward pass with batch statistics gives the entropies `Z_j`.
3. **Sample by sample, in stream order:** `u_j = F(Z_j)`; `v_j = 0.5 eps u_j^2 + (1 - eps/2) u_j`; target `Zt_j = Finv(v_j)`; log wealth increases by `ln(1 + eps (u_j - 0.5))`. Then update `eps`:
   `g = 0` if `D sign(u_j - 0.5) eps > 0` and `|eps| > D`, else `g = -(u_j - 0.5)/(1 + eps (u_j - 0.5))`; if `g` is not 0: `eps = eps - gamma g / sqrt(sum of all g^2 so far, this one included)`. The very first sample makes no update of `eps` (from the public code, as described to us).
4. **Count the samples.** While fewer than 100 have been seen, the model is not changed. The batch that brings the count to 100 or more is the first that is used for a step.
5. **Step.** Two forms of the loss, both fixed before the run. Target and weight are constants in the gradient. SGD, momentum 0.9, no weight decay, one step per batch, learning rate of the cell.
   - **Main form, "full loss"**, the loss printed in the paper for its experiments: only samples with `Z_j < lambda` are kept; the loss is the mean over the **kept** samples of `0.5 (Z_j - Zt_j)^2 exp(2 (lambda - Z_j))`. If no sample of a batch is kept, the step is skipped and counted. The skip is ours; the public code has no guard for this case.
   - **Check form, "basic loss"**: the mean over the whole batch of `0.5 (Z_j - Zt_j)^2`, without filter and weight.
   - The check form is run in the grid conditions with batch 200 (the only ones with a step) and on all long streams.
6. **Adapted numbers:** all normalization weights and biases, through the generator's own function that copies the model, as for every candidate.

**`lambda` = 0.40 ln(1000) = 2.763.** The paper gives this value for ImageNet only. For CIFAR it names none. We take it unchanged. With 100 classes entropies reach 4.605, so the filter leaves samples out here. That is our choice, made before the run.

**What the public CIFAR script does. Settled on 28 December 2026.** Our earlier notes said that the script keeps the weight and drops only the filter. **That was wrong.** We read the files line by line, with their indentation, on the repository page (branch `main`):
- In `poem.py`, function `forward_and_adapt`, the filter (lines 104 to 106) and the weight (lines 109 to 112) stand inside the **same** `if` block, which starts at line 103. The mean squared error follows outside of it (line 115).
- The switch is called `vanilla_loss`, but it works the other way round: *true* turns filter and weight **on**.
- `cifar_office.py`, line 407, passes `vanilla_loss=False` as a fixed value. So the public CIFAR script uses the **basic loss**. Neither file computes the form "weight without filter", and we do not run it.

So the paper names the full loss for its experiments, and the public CIFAR script computes the basic loss. We cannot tell with which loss the published CIFAR plots were made. That is why both forms are run and reported.

One forward pass per batch instead of the two of the public code gives the same numbers, because the model does not change between them.

### 3.3 Where it can be used

**One pass on the grid ("POEM (our implementation), one pass over 4 batches; no step in 75% of conditions").** Each stream image is seen once.

| Stream | Images | What POEM does |
|---|---|---|
| batch 8 | 32 | never passes the delay: **no step** |
| batch 16 | 64 | never passes the delay: **no step** |
| batch 200 | 800 | up to 4 steps (a batch without a kept sample is skipped) |

So in 720 of 960 conditions per stream seed (75%) the weights do not change. The "adapted" model is then the source model with batch statistics, and all benefit or harm comes from that change, which every candidate shares.
On these streams the 100-sample delay stops every step. The monitor and the loss never act, so these cells do not test the method. This is reported as such.

**Long streams ("POEM (our implementation), long stream"), run parts R5, R5p and R5x, model 1.** Five stream seeds. The method was tested on streams of 1,500 samples and more. For each type and severity, all 8,000 images outside a class-balanced pool form one stream with the natural class mix, 500 batches of 16, seen
once. Runs: POEM (full loss), POEM (basic loss), Tent, EATA, SAR (one pass each), and "batch statistics only". A **clean** stream of the same form is added. The paper has no clean-stream result with batch normalization. Batch statistics shift the entropies even on clean data, so the null hypothesis need not hold here (our inference). The gate takes no part, because it is not fitted on such streams.
- **First number: online accuracy minus frozen accuracy on the 8,000 stream images.** This is the published measure. Each batch is predicted by the forward pass before the update on it. For POEM, Tent and EATA that is the pass that also gives the loss. SAR makes two passes per step; the **first** one is used, before any change of the weights. EATA reads the first batch once more at the start, for its penalty; that pass is not used. The frozen model predicts the same images with stored statistics.
- **Second number:** accuracy change on the separate pool after the stream has ended.
- **Learning rates.** 0.001 is the row fixed in advance (R5). The five other rates of the paper's CIFAR search, 0.00001, 0.00005, 0.0001, 0.0005 and 0.005, are run for POEM with both losses (R5p) and for Tent, EATA and SAR (R5x). All six are reported. None is picked on the results.
  **The row at 0.001 is no fair test of POEM; read it with the other five rates.** In the paper's own CIFAR-100-C plots POEM fails at 0.001 with batches of 4. Its best rates there are 0.0001 (short streams) and 0.00001 (long streams), read by eye. Our batches are 16 and our streams 500 steps, so the plots do not transfer exactly.
- **Batches of 4,** the paper's size for CIFAR, are run at 0.001 for stream seed 0 as a check (R5x).

**Replay ("POEM-style, replayed"), run part R6, model 1.** Full loss. The four batches are repeated 10 or 50 times, as for the other candidates. The monitor keeps running and the delay counts visits. **This is not the published method**, and with repeated samples the monitor's guarantee does not hold.

**POEM's monitor as a rule ("POEM-monitor-style").** Take the entropies of `f0` in evaluation mode on the stream images, once, in stream order, and run steps 1 and 3 without any adaptation. Native rule: ADAPT if the wealth ever reaches 100 (the paper's example for a 1% false-alarm rate), else FREEZE.
Calibrated rule: the largest log wealth is the score. The three candidates of a condition get the same native decision. The paper does not use its monitor this way.

### 3.4 Where it does not apply

- It gives no accuracy estimate, so no rule "estimate for `fa` minus estimate for `f0`" can be built.
- Its guarantee is about false alarms without a shift. Every condition of the grid is shifted. It is not a guarantee against harm from adapting.
- Two of three class mixes in the grid change the class shares. The authors name this as an open problem of the monitor.

### 3.5 Deviations

1. **Learning rates.** On the grid they are those of the other candidates (0.001, 0.0025), not tuned for POEM. The paper picks the best rate for each method by a search. We report all six rates of that search on the long streams and pick none.
2. **Batch sizes** are 8, 16 and 200 on the grid and 16 on the long streams, not 4 (one check with 4).
3. **Loss for CIFAR.** Paper and public script disagree (3.2). We run both forms. `lambda` for 100 classes is our choice. The skipped step is ours.
4. **Adapted layers.** All normalization layers are adapted. The public helper would skip the last stage of a ResNet-18.
5. **Source entropies** come from 5,000 held-out training images instead of 25% of the clean test images.
6. **Scored images.** On the grid a separate pool is scored, not the stream. The published measure exists only for R5, R5p and R5x.
7. **Logits are not rescaled** (temperature 1, the default of the script). A comment in the script names a temperature of 10,000,000 for CIFAR-100. The paper does not mention it, and we do not know what it is for.
8. **How the code was read.** Two files were read directly for the points in 3.2 and for the defaults named here. Everything else about the code was read through a tool only.

### 3.6 What a result says

- On the grid: what the published protection does on very short streams. Where the delay stops every step, the cells do not test the method.
- On long streams: whether our implementation is safe and useful on this benchmark in a setting closer to its own, at each of the published rates.
- **If R5p is not complete**, every POEM row from the long streams carries these two sentences: "POEM was not tuned; its paper tunes the rate. The paper itself shows poor results at this rate on this benchmark." No verdict on POEM is then drawn from the long streams.
- The monitor rule tests whether *detecting a shift* is enough to know that adapting helps. It is no test of POEM as published.

## 4. CAG-Nest (Zheng, Zhong, Chen, Li, arXiv:2612.34865, version 1)

Used in Part C only, if the authors confirm it before the run. The preprint does not give all details; its public code does. Where text and code differ we follow the code, and say so.

### 4.1 The published method

A *domain* is a batch of unlabeled images with the predictions of the frozen model and of every update in a menu. Only images whose predicted class changes ("flips") matter. A flip is a correction (+1), neutral (0) or an error (-1). A classifier trained on labeled reference
domains gives the three probabilities. A sensitivity value `Gamma` makes them more pessimistic. The rule deploys an update, or an update kept only on its promising flips, if the pessimistic gain is above zero. `Gamma` is set on labeled calibration domains so that at most 10% of new,
exchangeable domains get a harmful deployment. A gain of zero counts as harm. The authors say that the statement does not cover held-out corruption types.

### 4.2 The parts we build

- **Bound of a flip:** `num = p+/Gamma - Gamma p-`; `c = 1/Gamma` if `num < 0`, else `Gamma`; `low = num / (p+/Gamma + Gamma p- + c p0)`.
- **Grid of `Gamma`:** 30 values, evenly spaced in the logarithm, 0.05 to 50. "`Gamma = 1`" is the grid value nearest to 1 (1.106).
- **Classifier:** `HistGradientBoostingClassifier`, at most 500 rounds, learning rate 0.05, at most 15 leaves, L2 penalty 1, `random_state` 0, other settings default. For the sub-rule CAG-blend: at most 200 rounds, learning rate 0.08, defaults.
- **Features of a flip (30 columns with three updates):** the point (5), domain (10), which-update (3), other-updates (5), label-frequency (4) and label-transition (3) columns listed in section 2.3 of `zheng.md`. Transition rates of reference domains are out of fold (5 folds of whole domains), shrinkage 10.
- **Mixing:** `r = lam * classifier + (1 - lam) * table`, `lam = n_R/(n_R + 16)`; table by update and stratum, 0.5 added to each count.
- **Whole update:** `L = (1/m) * sum of low over its flips`. **Gated update:** the same sum over flips with `low(1.106, r) > t`.
- **Credit for gated updates:** `L + credit * (L_gated - L)`. We say "credit" and never "kappa", because text and code use that letter in opposite ways.
- **Choice:** the candidate with the largest credited value at `Gamma = 1.106` is fixed; it is deployed if its credited value at the `Gamma` in use is above zero.
- **Calibration:** score of a calibration domain = largest grid value at which the rule deploys a harmful predictor there, 0 if none. `Gamma_hat` = the `ceil(0.9 (n+1))`-th smallest score. New domains use the next larger grid value; if there is none, or the rank exceeds `n`, keep the frozen model.
- **Self-tuning:** `t` in {-0.2, -0.1, 0}, credit in {0, 0.25, 0.5, 0.75, 1}, and CAG-blend; chosen on reference domains only, as in section 2.8 of `zheng.md`.

### 4.3 The forms on our grid

One domain = one condition; the batch of `m` images = the pool of 2,000; "batch size" = batch size of the adaptation stream.

| Form | Menu and evidence | Decision | Table |
|---|---|---|---|
| **W1, main: "CAG-style, whole update"** | one candidate; only `f0` and `fa`; the columns about other updates and "which update" are dropped (20 columns); strata = confidence above 0.9 or not | one per cell, ADAPT or keep | with the gate |
| W2, check | one candidate, but the two other updates serve as evidence (27 columns, published strata) | one per cell | with the gate |
| **P: "CAG-Nest (our implementation, separate pool)"** | Tent, EATA, SAR; gated updates; choice; self-tuning | one per condition; may keep single predictions | its own table |
| P-reg, check | as P, but a gradient-boosting regressor predicts the outcome of a flip directly and a threshold (30 values from -0.05 to 0.25) is calibrated | one per condition | with P |

W1 and W2 have no gating of single predictions and no self-tuning. A menu of one is our reduction. The authors never test it.

### 4.4 Deviations

1. The scored images are not the adapted images. The authors state their guarantee for the batch the update was fitted on. Using it on a separate pool is our extension; it needs exchangeable pairs of stream and pool.
2. The menu has three related updates. The main published menus have nine or ten. On CIFAR-10-C, published menus of two to four updates kept about 90% of the gain.
3. Our EATA has a Fisher penalty and lacks one filter (similarity) and the entropy weights; learning rates, optimizers and numbers of passes differ.
4. Skewed classes are in the stream, not in the scored pool. Prediction always uses blocks of 512 images.
5. Conditions of one type share images, so they are not independent domains.
6. The safe mode and the second calibration of the preprint are not run.

### 4.5 What a result says

- W1: whether evidence for each image, calibrated on how often harm happens, decides better or worse on this grid than an interval on 11 summary numbers. A weak W1 does not mean that CAG-Nest is weak; P is shown for that reason.
- P: how much is gained by keeping single predictions. The gate cannot do this. P can beat the best whole update, so its regret against the gate's oracle could be negative; it is therefore not put into the gate's regret table.
- The aims differ. This rule limits **how often** harm happens. The gate gives an interval for the benefit. If harm is rare (fewer than about one condition in ten), this rule correctly turns into "nearly always adapt".
- The benchmark is inside the preprint's own setting: it evaluates on CIFAR-100-C, with Tent, EATA and SAR among its updates and domains formed from type, severity, class mix and batch size.
- It is a version 1 preprint. Check for a new version before the paper is sent.

## 5. The six published accuracy estimators of the earlier comparison

Definitions, sources and deviations: `published_baselines_cifar10c/METHODS.md`; code: a copy of `pub_scores.py`, unchanged. Differences here:

| Estimator | Needs a new pass? | How it is obtained |
|---|---|---|
| Average confidence, difference of confidences, ATC (two scores), COT, nuclear norm | **no** | on the processor, from the stored logits of the pool and the numbers learned on the held-out source images. No new pass over the pool |
| AETTA | **yes**, 11 passes over the pool for each model | as a job of its own (R1a, R2a, R7a), from the stored normalization weights; dropout rate 0.3, the rate of the authors' code for 100 classes |

- **Labeled source data** are the 5,000 held-out training images, not clean test images. So no source image is the clean version of a pool image. This removes an overlap that the earlier comparison had to disclose.
- **Stored logits** are 16-bit, after subtracting the largest logit of each row (the softmax does not change). On invented outputs (2,000 x 100) the 16-bit form changed no estimate by more than 1e-6. The run repeats this check on real outputs.
- **AETTA on VGG-16:** its published form puts dropout after the four residual stages of a ResNet. VGG has no such stages. We put it after the second to the fifth max-pooling (128, 256, 512 and 512 channels; the stages of ResNet-18 have 64, 128, 256 and 512), so that the last one sits in front of the last layer, as in ResNet-18. This is our choice, and no published setting covers it.
- **COT:** class shares are uniform and are passed as one count per class. On invented outputs this gave the same value as 50 per class (difference 1e-16) in a quarter of the time.
- **AETTA on CIFAR-100-C in its own paper:** error 20.15 points for EATA, against 6.89 for Tent and 6.54 for SAR. A weak EATA row is in line with this.
- **AETTA is a run part of its own** (R1a, R2a, R7a; `PLAN.md`, section G). It is computed later from the stored weights.
- **AETTA leans toward ADAPT** in this use, as found before; the calibrated rules can remove a constant offset only.
- **Calibrated rules.** The earlier comparison had one threshold rule (at most 10% harmful cells among the accepted ones). Here two more rules and a ranking cut are added for every score (`PLAN.md`, B1), so that a published score is also tuned for the measure it is judged on.
