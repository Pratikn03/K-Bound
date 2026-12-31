# CAG-Nest (Zheng, Zhong, Chen, Li): reading notes, and its use on our grid

Written 28 December 2026, before the new run was designed and before any cell of it was computed.
The run is now planned on CIFAR-100-C (15 corruption types, 100 classes) with a source model trained inside the run.
These notes decide nothing. Choices for the run belong in `PLAN.md` and `METHODS.md`.

**How to read the marks.**

- No mark: read in the preprint (source 1).
- **(code)**: not in the preprint; read in the authors' public repository (source 2).
- **(ours)**: our own calculation, a fact about our own code, or our proposal.
- **(assumed)**: not read anywhere; a guess, named as such.

No code was copied, run or saved. No formula is quoted; all are in plain text and in our words.

## 0. Short answer

- **Can it be compared on the same cells? Yes, if the run stores the predicted class and the confidence of every
  model for every image of the scoring pool.** That is about 46 kB per condition and needs no extra GPU pass. Everything else
  is analysis on a CPU, after the run.
- The preprint alone is **not** enough to rebuild the rule: it does not give the settings of the classifier, the
  grid of the sensitivity value, the strata, or the full list of features. The public code gives all of these.
- Two forms should be kept apart. **Form W** (whole update, one candidate) makes the same kind of decision as our
  gate and can stand in the same table. **Form P** (three updates, single predictions kept or reverted) is
  the authors' own rule. It can beat the best whole update, which no whole-update gate can do, so it needs its own table.
- The rule limits **how often** a deployment does harm. It does not limit how much accuracy is lost by keeping the old
  model, and it says nothing about FREEZE.
- The certificate of arXiv:2605.21783 (part 7): **not recommended** as a row of the comparison.

## 1. Sources and what was read

| # | Source | What was read | How |
|---|---|---|---|
| 1 | Zheng, Zhong, Chen, Li, "When Should Models Adapt? Calibrated Point-wise Gains from the Flip Set", arXiv:2612.34865, version 1, 21 December 2026, the only version on 28 December | Abstract page. HTML text: Sections 1 to 8 and Appendices A to I with all tables. Not read: the middle part of the reference list | The page text itself, with formulas in source form. **Figures were not seen**, only their captions. The PDF was not compared |
| 2 | Public repository named in the abstract and on the title page: `github.com/linhe417/cag-nest`, branch `main`, latest commit shown as `1824773`, MIT licence | README, `requirements.txt`, `cag/__init__.py`, `bounds.py`, `certify.py`, `conformal.py`, `pattern_model.py`; in `experiments/`: `pair_point.py`, `rich_point.py`, `context_model.py`, `meta_eval.py`, `blend.py`, `rules_v3.py`, `rules_local.py`, `rules_review.py`, `pointwise_baselines.py`, `prep_cache.py`, `local_reference.py`, `point_postgate.py`, `cifar10c_modern.py`; parts of `gridsup.py`, `rules_fast.py`, `tta_modern.py`; one protocol file, `results/prereg_modern.md` | Read on the repository's web pages |
| 3 | Ariq, Ahmad, Parekh, Chowdhury, arXiv:2605.21783, version 2 | See part 7 | Page text |
| 4 | The project's earlier notes of 27 and 28 December (files 10, 11, 15, 17 of the revision folder) | The parts on source 1, and section (c) of file 10 | - |

**Not read:** the other protocol files, the file for the second calibration method (`ltt.py`), the scripts for the other
data sets, and any review of the preprint. The README gives the paper another title than arXiv does.

**Corrections to our earlier notes.** File 11 says that a direct comparison is impossible because our CIFAR records hold no
predicted labels. That is true of the old records. The new run can remove this obstacle.

## 2. The method, step by step

### 2.1 Quantities

- `f0`: the deployed (frozen) model. `A`: a finite menu of updates. `f_a`: the model after update `a`.
- A **domain**: one batch of `m` unlabeled images `x_1..x_m`, with the predictions of `f0` and of **every** `f_a` on it.
- **Flip set** of `a`: `D_a = { i : f_a(x_i) != f0(x_i) }`.
- **Outcome** of a flip: `h_i = 1[f_a(x_i) = y_i] - 1[f0(x_i) = y_i]`: +1 (correction), 0 (both wrong), -1 (error).
- **Gain**: `G(a) = (1/m) * sum over i in D_a of h_i`. This is exactly the accuracy benefit of `f_a` over `f0` on the batch.
- A deployment is **harmful** if the gain of the deployed predictor is **at or below zero**. A tie counts as harm.
- Labeled shift domains are split into **reference domains** `R` (to learn) and **calibration domains** `C` (to set the level).

### 2.2 The bound for one flip (sensitivity model)

Let `r = (p-, p0, p+)` be the learned probabilities of the three outcomes for a flip, and `Gamma > 0`. The model
allows the true probabilities to differ from `r` so that the odds of any two outcomes change by a factor of at most `Gamma^2`.
The smallest possible mean outcome is

```
num    = p+ / Gamma  -  Gamma * p-
c      = 1 / Gamma   if num < 0,   else Gamma
low(Gamma, r) = num / ( p+ / Gamma + Gamma * p- + c * p0 )
```

- `low(1, r) = p+ - p-`.
- `low` is positive exactly when `p+ / p- > Gamma^2`. It never rises when `Gamma` rises.
- For `Gamma < 1` the same formula gives an optimistic value. The method uses such values on purpose: calibration may find that the
  learned law is too pessimistic.
- **(ours)** The formula agrees with a search over all corners on 3,000 random cases (largest error 3e-16).

The guarantee of 2.7 does not need this model to be true. It only gives a score.

### 2.3 The per-change model: probabilities of the three outcomes

**Classifier.** Gradient boosting with three classes (-1, 0, +1), trained on the flips of all reference domains and all updates
together. **(code)** scikit-learn `HistGradientBoostingClassifier`; settings in part 3.

**Features of a flip of update `a` in one domain. (code)** The preprint names only the groups. No feature uses a label of the domain.
"New label" is `f_a(x_i)`, "old label" is `f0(x_i)`, "confidence" is the largest softmax value.

| Group | Features | Number |
|---|---|---|
| Point | share of the other updates that also predict the new label; confidence of `f_a`; confidence of `f0`; ratio `(n_a + 1)/(n_0 + 1)`, where `n_a` and `n_0` count how often `f_a` and `f0` predict the new label in the batch: its logarithm, and a flag "ratio above 1.5" | 5 |
| Domain | flip rate; mean confidence of `f0`; of `f_a`; their difference; share of images with confidence above 0.9 under `f_a` minus that under `f0`; entropy (natural log) of the histogram of predicted labels under `f0`; under `f_a`; their difference; mean over the flips of the first point feature; `log2` of the batch size | 10 |
| Which update | one 0/1 column per update in the menu | \|A\| |
| Other updates | for each other update `b`: "`b` predicts the new label", "`b` predicts the old label"; share of the other updates that keep the old label | 2(\|A\|-1)+1 |
| Label frequency | share of the batch that gets the new label under `f_a` and under `f0`; the same two shares for the old label | 4 |
| Label transition | see below | 3 |

With three updates this makes 30 columns **(ours)**.

**Label-transition columns.** For every update and every pair (old label, new label), count the outcomes in the reference domains:
`n-`, `n0`, `n+`, `n = n- + n0 + n+`. Let `q` be the outcome shares of the whole update. **(code)** `q` is computed with 1 added to each count. Then

```
rate+ = ( n+ + M * q+ ) / ( n + M )        rate- = ( n- + M * q- ) / ( n + M )        third column = log(1 + n)        M = 10
```

For the reference domains themselves these rates are **out of fold**: 5 folds of whole domains, so a flip never sees its own label.
For calibration and test domains all of `R` is used.

**Mixing with a simple table.** The table has one row per update and stratum. **(code)** Stratum = (number of other updates that
agree with `f_a`) x (confidence of `f_a` above 0.9 or not). Its probabilities are the reference counts plus 0.5 each, divided by their sum;
a stratum that never occurred uses the counts of the whole update. The final law is

```
r = lam * classifier + (1 - lam) * table          lam = n_R / (n_R + 16)          n_R = number of reference domains
```

### 2.4 Estimate of the net benefit of a candidate

```
L(Gamma, a)            = (1/m) * sum over i in D_a of low(Gamma, r_i)                         whole update
L(Gamma, a gated at t) = (1/m) * sum over i in D_a with d_i > t of low(Gamma, r_i)            d_i = p+ - p-
```

The **gated update** uses `f_a` where `d_i > t` and `f0` elsewhere. It is a new predictor, with its own flip set and its own gain.

### 2.5 Discount for gated candidates

A gated candidate always looks at least as good as its whole update, so only a part of the extra is credited:

```
Ld(Gamma, a gated) = L(Gamma, a) + credit * ( L(Gamma, a gated) - L(Gamma, a) )          credit between 0 and 1
```

**The preprint and the code disagree about the letter kappa.** In the preprint `credit = kappa`. In the code `credit = 1 - kappa`.
The preprint's own sensitivity numbers fit the code: with kappa = 1 the gain on ImageNet-C falls to 15.64 points, close to the best
whole update (15.7). That is what credit = 0 would give. The tuned rule is hardly affected, because it tries 0, 0.25, 0.5, 0.75 and 1, and the default is 0.5.
**Our text should say "credit", never "kappa".** With credit = 0 every gated candidate ties with its whole update; **(code)** the whole update then wins.

### 2.6 Choice among updates ("nesting")

1. Candidates: every whole update and every gated update (2 x |A|).
2. Take the candidate with the largest discounted estimate at `Gamma = 1`. **It is now fixed**, whatever `Gamma` is used later.
3. At a value `Gamma`, deploy this candidate if its discounted estimate at `Gamma` is above zero. Otherwise keep `f0`.

### 2.7 Conformal calibration over domains

Use a finite grid of `Gamma` values.

1. For each calibration domain `j`: `S_j` = the largest grid value at which the rule deploys a **harmful** predictor on that domain;
   `S_j = 0` if there is none.
2. `k = ceil( (n+1) * (1 - alpha) )`, with `n` calibration domains. `Gamma_hat` = the `k`-th smallest `S_j`. If `k > n`, never deploy.
3. On a new domain, use the rule at the smallest grid value **strictly above** `Gamma_hat`. If there is none, keep `f0`.

**Guarantee (Theorem 4).** If the calibration domains and the new domain are exchangeable given the reference domains, the
probability of a harmful deployment on the new domain is at most `alpha`. It needs no assumption on the learned law. It holds on average over
domains and calibration draws, not for each type of domain. The authors say that it does **not** cover held-out corruption types.

**Level:** `alpha = 0.1` everywhere.

**What this means in practice (ours).** If at most `n - k` calibration domains have a score above zero, then `Gamma_hat = 0`, and the
rule uses the lowest grid value, 0.05. There it deploys almost always. So **where adapting harms fewer than about one domain in ten, the
rule turns into "always adapt"**. This is correct behaviour for its aim, and must be said next to its regret.

### 2.8 Self-tuning

The gate threshold `t` and the credit are chosen on the reference domains only.

1. 16 rules: `t` in {-0.2, -0.1, 0} x credit in {0, 0.25, 0.5, 0.75, 1} = 15 nested rules, plus **CAG-blend**.
   CAG-blend uses whole updates only and picks the best update again at every `Gamma`. **(code)** It has its own smaller classifier: only the
   "point" and "domain" features, and other settings (part 3).
2. Score every reference domain out of fold: 5 folds, with the whole law learned again on the other four.
3. **(code)** Put every second reference domain in one half, the rest in the other. Calibrate each rule on one half and measure its mean gain on the other; then the other way round.
4. Use the rule with the largest mean gain. **(code)** A tie goes to `t = -0.1`, credit 0.5.

Then learn on all of `R`, calibrate the chosen rule on `C`, and decide on the test domains.

### 2.9 Optional and alternative parts

- **Safe mode** (off by default). Five features per domain: `log2` batch size; entropy of the predicted-label histogram of `f0`; the mean of the same over the updates;
  mean confidence of `f0`; mean flip rate. Standardize them on `R`. Bandwidth = 3 x the median distance between nearest
  reference domains. Keep `f0` if the Gaussian-kernel weights of the calibration domains around the test domain sum to less than 3.
- **Second calibration (LTT).** A sequence of binomial tests, for a statement with 90% confidence about the harm rate.
  With `alpha = delta = 0.1` it needs at least 22 calibration domains; this agrees with our arithmetic.
- **Expected-gain rule.** The same law and candidates, but deploy if the estimate at `Gamma = 1` is above a calibrated threshold. About as good.
- **Gain regression (GBR).** The same features and settings, but a regressor predicts `h` directly. Keep the flips with a positive
  prediction, take the update with the largest sum, calibrate the threshold. Within 0.2 points of CAG-Nest.
- **Finite-sample certificate and frontier (Theorems S2, S3).** Theory only; the rule does not use them.

### 2.10 Setting and results that matter for us

- 300 domains per benchmark: 15 types x 5 severities x 2 class priors (uniform, skewed) x batch size 16 or 128; 1,000 images each on CIFAR.
- Ten updates, or nine (Tent, EATA, SAR at three learning rates). Updates run **online**, and are scored **on the images they adapted on**.
- CIFAR-100-C: a ResNet-26 trained for 200 epochs.
- **Held-out type:** each type in turn is tested; the 280 other domains are split at random into 140 reference and 140 calibration
  domains; two random splits per type.

| CIFAR-100-C, held-out types, ten updates | Harm (% of domains) | Gain (points) |
|---|---|---|
| CAG-Nest | 0.3 | 12.77 |
| CAG-blend (whole updates only) | 4.3 | 8.47 |
| Best label-free baseline | 4.2 | 7.87 |
| Always the update that was best on calibration | 38.2 | 5.92 |
| Best single update, chosen with test labels | - | 9.75 |

- **Failures the authors report.** Calibrated on uniform, tested on skewed class priors: harm 23.5% (CIFAR-100-C) and 69.1% (CIFAR-10-C), ten updates.
  Learning-rate menu, batch 128 to 16: 74.3% and 73.7%. Corruptions to ImageNet-R: 29.5%; to ImageNet-V2: 69.2%.
- A menu of BN and Tent alone kept 90% of the gain on CIFAR-10-C (Table S13).

## 3. Hyperparameters and published values

| Item | Value | Where |
|---|---|---|
| `alpha` | 0.1 | preprint |
| Share of labeled domains for reference / calibration | half / half | preprint |
| Grid of `Gamma` | 30 values, evenly spaced on the log scale from 0.05 to 50 | code |
| "`Gamma = 1`" | the grid value nearest to 1, which is **1.106** (our calculation) | code |
| Classifier of the nested rules | at most 500 rounds, learning rate 0.05, at most 15 leaves, L2 penalty 1, random state 0; the rest scikit-learn defaults | code |
| Classifier of CAG-blend | at most 200 rounds, learning rate 0.08, random state 0; the rest defaults | code |
| Early stopping | not set, so the scikit-learn default applies: on when there are more than 10,000 rows. The number of rounds is then a maximum | code; checked by us with scikit-learn 1.9.0 |
| Shrinkage `M` of the transition rates | 10 | preprint |
| Constant in the weight `lam` | 16 | preprint |
| Added to each count of the table | 0.5 | code |
| Confidence cut for strata | 0.9 | code |
| Cut of the "new label is over-used" flag | 1.5 | code |
| Folds, for transition rates and for self-tuning | 5, whole domains | preprint |
| `t`; credit | {-0.2, -0.1, 0}; {0, 0.25, 0.5, 0.75, 1}; default -0.1 and 0.5 | preprint |
| Thresholds of GBR and of the expected-gain rule | 30 values from -0.05 to 0.25 of the batch | preprint (number), code (range) |
| Safe mode | bandwidth factor 3, smallest mass 3 | preprint |

## 4. What the preprint leaves open, and whether code is public

**Code is public** (source 2). It has no stored predictions ("world caches"), and the weights of its CIFAR-100 model are not included. So the published numbers
cannot be recomputed from the repository alone.

**Missing in the preprint, given by the code:** the exact features; the strata; the classifier settings; the `Gamma` grid; the handling of
strata never seen; the split into halves for self-tuning; ties.

**Where preprint and code differ**

1. The meaning of kappa (2.5).
2. `Gamma = 1` is 1.106 in the code. The candidate is chosen there.
3. The gate compares `t` with `low(1.106, r)`, not with `p+ - p-`. On random laws the two differ by up to 0.10 (ours). This is as large as the
   steps between the values of `t`, so the choice can matter.
4. The preprint calls CAG-blend one of the 16 rules without saying that it has another classifier and fewer features.

*Proposal (ours):* follow the code in points 2 to 4, because the published numbers were presumably made with it **(assumed)**, and say so in `METHODS.md`.

**Open in both**

1. A menu with **one** update. The features about "other updates" have no meaning there, and one of them would divide by zero in the code.
2. An update that is scored on **other** images than it adapted on.
3. A calibration that treats a whole corruption type as one unit.
4. What to do when model outputs are not finite.
5. FREEZE as a supported statement. The rule has only "deploy" and "keep".

## 5. Use on our grid

### 5.1 How the pieces match (ours)

| Theirs | On our grid |
|---|---|
| Domain | One **condition**: stream seed, corruption type, severity, batch size, stream composition, strength, repeat. The three updates share the stream and the scoring pool |
| Batch of `m` images | The scoring pool, `m` = 2,000. The gate computes its features on the same pool |
| `f0` | The frozen source model, stored normalization statistics |
| Menu | Tent, EATA, SAR |
| Gain `G(a)` | The benefit `B` of the cell, as a whole number of images divided by 2,000 |
| Harm | Benefit at or below zero: our "false ADAPT" |
| Batch size (feature) | Batch size of the adaptation stream (8, 16 or 200) |
| Group held out | Corruption type |

Proposition 1 and Theorem 4 do not need the scored images to be the adapted images. The rule can therefore be used on the separate pool.
But its published results are all for the adapted batch.

### 5.2 Form W: whole update, one candidate (comparable with the gate)

One rule per adapter, menu = that adapter only. Decision: ADAPT if `L(Gamma', a) > 0`, else keep the frozen model.

- **W1, proposed as the main row.** Uses only the frozen model and the one update, like the gate. The features about other updates are dropped, and the table has only
  the confidence cut. No gate on single predictions, no self-tuning. Classifier: the larger one of part 3 (it is the one the authors' final rule uses).
- **W2, proposed as a check.** The same, but the agreement features use the two other updates. This is closer to the published features and uses more than the gate has: all
  three updates must have been run.
- **Name:** "CAG-style, whole update". It is close to the authors' CAG-blend with one update, but it is not a rule that they tested.
- **Report:** the same columns as the gate: regret against the per-cell oracle, number of ADAPT, number of false ADAPT. No FREEZE count.

### 5.3 Form P: the authors' own rule (single predictions)

Menu = the three updates; gated candidates; choice among updates; self-tuning; one decision per **condition**, not per cell.

- **Report:** share of conditions harmed; mean gain over the frozen model in points; share of conditions with a deployment.
  Beside it: always Tent, always EATA, always SAR; the best of the three with labels; the best gate on single predictions with labels.
- **Do not put it into the regret table of the gate.** Its gain can exceed the best whole update, so its regret against that oracle can be negative.
- **Do not credit the gate with choosing.** The gate judges one update. A row "the gate, then the update with the largest lower bound" would be a new rule of ours; its
  interval does not cover that choice.
- **GBR** (2.9) is a cheap second row of the same form, and simpler to describe.
- The menu is small and one-sided: all three updates use batch statistics and entropy. The authors' menus have more variety. If the run also stores the update "batch statistics
  only", the menu can be enlarged later. The generator has it (`bn`), and it needs one extra pass over the pool per condition. This is optional and would not be a candidate of the gate.

### 5.4 Splits

- **Held-out type, as published.** For each of the 15 types: all conditions of the other 14 types, split at random into two halves (reference, calibration); two
  random splits; seeds fixed in the plan. Give the gate the same 14 types.
- **The calibration conditions then share their corruption types with the reference conditions, while the scored type is new to both.** The level is
  therefore set on easier conditions. This is the published protocol, and also the weak point that the third reviewer names for our gate.
- **Stricter check (ours).** Split by type: 5 types for reference, 9 for calibration. One score per type is needed for a conformal rank
  over types. With `n = 9` and `alpha = 0.1`, `k = 9`, so `Gamma_hat` is the largest of the nine scores. (With 8 types no deployment is possible.) Two ways to get one score per type:
  (a) one condition per type, drawn at random with a fixed seed: valid if types are exchangeable, but it depends on the draw; (b) the largest score in the type: valid, controls "no harm in any
  condition of the type", and will rarely deploy.
- Conditions of one type are not independent: they share images, and seeds repeat the same settings. A statement "guaranteed at 10%" must not be made for any row with a held-out type.

### 5.5 What the run must STORE (this is the part that cannot be repaired later)

For every **condition**, for all `m` = 2,000 images of the scoring pool, in one fixed order:

| Quantity | Type | Bytes |
|---|---|---|
| Image number in the pool, in scoring order | 16-bit integer | 4,000 |
| True label (only for outcomes and scoring; never a feature) | 8-bit integer | 2,000 |
| Predicted class of the frozen model | 8-bit integer | 2,000 |
| Largest softmax value of the frozen model | **32-bit float** | 8,000 |
| Predicted class of each adapted model (3 updates) | 8-bit integer | 6,000 |
| Largest softmax value of each adapted model (3 updates) | **32-bit float** | 24,000 |

Per condition also: stream seed, type, severity, batch size (as a number), composition, strength, repeat, hash of the draw, and the measured accuracies.

- **Total: 46,000 bytes per condition before compression.** 540 conditions: 25 MB. 5,400 conditions: 248 MB (ours).
- **Nothing else is needed**: no logits, no features of the network, no second pass. All features of 2.3 and all variants (W1, W2, P, GBR, safe mode) follow from this table.
- Take class and confidence from the **same** pass and the same blocks of 512 images as the measured accuracy. The adapted models use the statistics of the block, so another block order gives other predictions.
- Use 32-bit confidences. The rule cuts at 0.9, and 16-bit values can move an image across the cut.
- Class numbers up to 99 fit into 8 bits.
- Store all three updates of a condition or mark the condition as incomplete. Form P and W2 need all three.
- **Check during the run:** the accuracy recomputed from stored classes and labels equals the measured one, as a number of images.
- **Not needed:** predictions on the adaptation stream. With them one could compute the gain on the adapted images, as the authors do. But the small streams have only 32 or 64 images.

### 5.6 Labels and information used (must be stated in the paper)

- Both rules use the labels of the pools of the labeled conditions: the rule per image, the gate as an accuracy per cell. With the same conditions the label cost is the same.
- The rule sees more than the gate: a prediction and a confidence for every image, the label of every flip in the reference conditions, and the batch size. The gate sees
  11 summary numbers; the batch size is not one of them.

### 5.7 Cost of the analysis (ours)

Every split of form P needs 12 classifier fits: for each of the two classifiers, one on all reference domains and five for self-tuning. W1 needs one per adapter. A fit on 300,000 invented rows with 30 columns took
2 to 7 seconds with 4 threads on the Mac. The real number of rows depends on how many predictions change, which is not known yet. An analysis of
minutes to a few hours is likely **(assumed)**. No GPU is needed. If rows must be thinned out for memory, that is a deviation and must be written down.

### 5.8 Checks for our implementation (no author code is run)

1. `low(Gamma, r)` against a search over the 8 corners; `low(1, r) = p+ - p-`; never rising in `Gamma`.
2. The sum of `h` over the flips equals the benefit in whole images.
3. Changing the labels of a **test** condition changes no decision on it.
4. On invented exchangeable domains the harm rate, averaged over many draws, is at most 10%.
5. For the nested rule: harmful exactly when the domain's own score is above `Gamma_hat` (Proposition 5).
6. With credit 0 the nested rule always takes a whole update.
7. No reference domain is scored by a law that saw its labels.

## 6. Fidelity risks

1. **Other images are scored.** Theirs: the adapted batch. Ours: 2,000 other images with a fixed adapted model. Gains must not be compared with their tables.
2. **Other updates.** Their EATA has no Fisher penalty but has the redundancy filter and weights **(code)**; ours has the penalty and neither of the other two. Theirs run once over 1,000 images;
   ours make 10 or 50 passes over 4 batches. Learning rates and optimizers differ too.
3. **Small menu.** Three related updates, not ten. Form P is likely weaker here than in the preprint, and this says little about the published rule.
4. **Batch size means something else.** In the preprint it also fixes the statistics at prediction time. Here prediction always uses blocks of 512 images.
5. **Skewed classes sit elsewhere.** In the preprint the scored batch is skewed. Here the stream is skewed and the pool is balanced. The label-histogram features then mainly show damage to the model.
6. **W1 is our reduction.** The authors never test a menu of one. A weak W1 row would not show that CAG-Nest is weak. Form P must be shown too.
7. **Code against text.** Following the code (1.106; the gate on `low`) is a choice (part 4). A one-line check with the text's version is cheap.
8. **Dependence.** Many conditions share a type, images and settings. The conformal rank treats them as exchangeable units.
9. **Different aims.** The rule controls the frequency of harm; the gate reports an interval for the benefit, and is judged here by regret. A rule can win on one and lose on the other. Show both columns.
10. **Not blind.** We know the authors' results, and that ours will be compared. Fix the variants, splits, seeds and the main row in `PLAN.md` before any cell is computed, and report all rows.
11. **Preprint.** Version 1, not peer reviewed as far as the arXiv page shows. Check for a new version before resubmission.

**What a result would show.** Form W: whether per-image evidence with a harm-rate calibration decides better or worse than an interval on 11 summary numbers, on this grid. Form P: how much is gained by keeping
single predictions, which the gate cannot do. If P is better, the paper should say so.

## 7. The certificate of arXiv:2605.21783, version 2

**Read (page text):** the main text and Appendices B.2, C, D, G, I, K, P; part of A. **Not read this time:** B.1, B.3 to B.5, E, F, H, L to O, Q. The authors state that the arXiv source does not include their experimental code.

**What it computes.** An upper bound on "target error of the candidate minus target error of the baseline". Accept the candidate if the bound is below a chosen negative margin; otherwise keep the baseline. The bound is `S + T + C`:

- `S`: a PAC-Bayes bound on the same difference on **labeled source images**;
- `T`: the effect of the changed inputs. Images are put into a finite number of states; `T` uses the change of the state shares and the error difference per state, plus error margins;
- `C`: the change of the label law inside a state. It must be known, assumed to be zero, or measured with **target labels**.

**Could it be computed on our grid? Only as an imitation.** The proofs for states cover two classes and predictors that are constant in each state. Our networks are neither. The authors' own network test uses
32 k-means states of the last features and sets `C = 0`. They say that corruption breaks this assumption and that the test is a diagnostic, not a certificate. For 100 classes we would also have to write our own version of the state formula.

**Cost.** Small. Needed: which of the 2,000 clean images each model gets right (the ALine notes already ask for the predicted classes on the clean pool), and one state number per image for the clean pool and each scoring pool, from the frozen
model's last features. The k-means centres must come from other clean images. A few kB per condition and no extra pass if the state is taken during the existing one.

**What it would say.** Almost certainly "keep" everywhere:

- In the authors' test it accepted 0 of 27 CIFAR-10-C runs, although 24 were not counted as harmful and some cut the error by more than 40 points, and 0 of 9 ImageNet-C runs. The version without error margins accepted 0 of 27 and 3 of 9.
- **(ours)** With 2,000 clean images, one candidate and their split of the 5% failure budget, `S` alone is **+9.0 points** when both models are equally good on clean images. With all 10,000 test images it is +4.2.
- **(ours)** With 32 equally filled states and 2,000 images on each side, the margins of the state shares add 1.24 times the mean error difference per state, for example 6 points for a mean difference of 5 points.

So an update would have to look better by far more than 9 points before it is accepted.

**Recommendation: do not include it.** The row would equal "always freeze", which is already in every table. It would be our imitation of something that its authors do not offer for networks, and a reader could take it as an unfair
comparison. Better: cite version 2, and say in one sentence that its guarantee needs labeled source data and an assumption or labels for the label law, and that its authors report
that it rejects every network run. If a reviewer insists, add it later as a supplement row called "certificate-style diagnostic". For that, the run would have to store the state numbers now; we do not think it is worth it.
