# POEM: what the publication says, and how it fits our grid

Written 28 December 2026, before any cell of the new run was computed and before any code for it was written.

POEM is "Protected Online Entropy Matching". It is a test-time adaptation method. It is not an accuracy
estimator and it is not a rule that chooses between models.

**How to read the tags.** A tag at the end of a bullet or sentence covers what stands before it.

- `[paper]` We read it ourselves in the proceedings version of the paper.
- `[code]` It is in the authors' public code. We did not see the code text. A fetch tool read each file and
  described it to us in words. So these statements are second-hand. Important points were asked twice.
- `[arXiv]` The fetch tool reported it from the arXiv version (v2) of the paper. Second-hand as well. Used
  only where the arXiv version says something that the proceedings version does not.
- `[assumed]` We did not read it in any source. It is a guess about the published method.
- `[ours]` Our own analysis, arithmetic or proposal for this project. It is not from a source either.

Sections 1 to 4 describe the publication. Sections 5 and 6 are ours, except where a tag says otherwise.

## 1. Sources

| # | Source | Public identifier | What was read |
|---|---|---|---|
| S1 | Bar, Shaer, Romano, "Protected Test-Time Adaptation via Online Entropy Matching: A Betting Approach", Advances in Neural Information Processing Systems 37 (NeurIPS 2024), main conference track | DOI 10.52202/079017-2714; proceedings paper id 9b35a0a20d617dc68ae98a7a57df2f51 | The PDF, read page by page by us: pages 1 to 10 (all of the main text), 13 to 15 (part of the reference list), 17 to 33 (Appendices A to G and the checklist). Not read: pages 11, 12 and 16, which are reference list only. |
| S2 | The same paper on arXiv | arXiv 2408.07511; v1 of 14 August 2024, v2 of 5 January 2025 | The abstract page, and the HTML of v2 through the fetch tool (questions about each section and appendix). Used as a cross-check of S1. |
| S3 | The authors' public code | github.com/yarinbar/poem, branch `main`, newest commit `8911b85` (9 March 2025), 9 commits | Through the fetch tool: the README, the file list, `poem.py`, `protector.py`, `cdf.py`, `cifar_office.py`, `main.py`, the helper functions of `sar.py`, `temperature_scaling.py`, and the launch scripts `run_rebuttal.sh` and `run_hp_search.sh`. Nothing was downloaded, run or copied. Not read: `tent.py`, `eata.py`, `sam.py`, the folders `dataset`, `utils`, `cotta`, the notebooks, the other launch scripts. |
| S4 | The review forum of the paper | OpenReview forum id `qamfjyhPeg` | Could not be opened: the site asked for a browser check. Nothing from the reviews is used here. |

Not read at all: the conference poster page and the slides.

The fetch tool could not turn the proceedings PDF into text. It kept a copy of the PDF in its own cache,
outside this project, and we read the pages there. The copy was only read. No code and no data were fetched.

**Where the sources differ.** These are all the differences we saw.

1. S1 and S2 agree on every formula and every constant that we compared. The line numbers of Algorithm 2 were
   reported one higher for S2 than they are in S1. The Discussion differs. In S1 it is short, and the part on
   label shift is a separate Appendix G. S2 has no Appendix G; its Discussion holds the part on label shift
   and two more statements: that the monitor can be used to raise an alert under shift and to decide when to
   reset the model. These two statements are not in S1. `[paper]` for S1; `[arXiv]` for S2.
2. The paper prints the source distribution function as a step function. A later paragraph says that in
   practice it is made continuous by linear interpolation. The code interpolates. `[paper]` `[code]`
3. The paper's Algorithm 1 updates the betting variable from the first sample on. The code makes no update
   for the first sample. `[paper]` `[code]`
4. The paper states the threshold `lambda` only for ImageNet. The public CIFAR script uses the same number,
   which is larger than any entropy of a 10-class model. See section 3. `[paper]` `[code]`
5. The paper's basic loss has no filter and no weight, and its full loss has both. `[paper]` The public class
   has one switch. Its help text says that it selects the basic loss. As described to us, the switch removes
   only the filter; the weight stays. The CIFAR script fixes the switch at this setting. `[code]` So the loss of the public
   CIFAR script is neither the paper's basic loss nor, by intent, its full loss. We did not read the ablation
   notebook of the code.
6. One launch script of the code (`run_hp_search.sh`, for an experiment type that the paper does not report)
   passes a clip value of 0.90 and a betting learning rate of 0.036. The paper and the argument defaults of
   the code say 1.8 and 0.0722. We follow the paper. `[paper]` `[code]`
7. Small slips in the paper, which change nothing: Algorithm 2 describes its input `D` as the last value of
   the betting parameter, while Algorithm 1 and the text use `D` as the clip value. Lemma 1 prints an equals
   sign where "lies in" is meant. Theorem 1 prints `T` once where `E` is meant. `[paper]`

## 2. The method, step by step

Notation. `f` is the source classifier with `K` classes. `omega` is the change of its parameters; it starts
at zero. `ln` is the natural logarithm.

### 2.1 Setting and assumptions

- Unlabelled test points arrive one after the other. Each one is a fresh source sample that went through an
  unknown corruption. The corruption may change over time. The relation between image and label is assumed to
  stay the same. `[paper]`
- For each test point the model first predicts, then it is updated. `[paper]`
- Entropy of one prediction: `ent(x) = - sum over classes y of p_y * ln(p_y)`, where `p` is the softmax
  output. `[paper]` The code computes it as `- sum softmax * log_softmax` of the logits. `[code]`

### 2.2 The source entropy distribution

- Source entropy: `Zs = ent` of the **original** model on a fresh source sample. `[paper]`
- It is estimated before test time from unlabelled holdout data of the source: `Zs_1 ... Zs_n`. `[paper]`
- Printed estimate: `F(z) = (1/n) * (number of i with Zs_i <= z)`, a step function. Printed inverse:
  `Finv(v) = the smallest z with F(z) >= v`. `[paper]`
- In practice the step function is replaced by linear interpolation. `[paper]`
- In the code: the distinct sorted source entropies `q_1 < ... < q_m` and the share `p_k` of source entropies
  at or below `q_k` are taken from `scipy.stats.ecdf`. `F(z)` is the linear interpolation through the points
  `(q_k, p_k)`. Below `q_1` it returns `p_1` (not 0). Above `q_m` it returns 1. `Finv(v)` is the linear
  interpolation through `(p_k, q_k)`. Below `p_1` it returns `q_1`; at 1 or above it returns `q_m`. `[code]`
- Holdout data in the experiments: a random 25% of the clean test or validation set. For CIFAR that is 2,500
  images. The corrupted versions of the holdout images are taken out of the test stream. `[paper]`
- In the CIFAR script the holdout entropies come from the model in evaluation mode (stored batch-norm
  statistics), in batches of 4, before the model is prepared for adaptation. `[code]`

### 2.3 Transformation of a test entropy

For test point `j`, with the current model:

1. `Z_j = ent` of the adapted model on the test point. `[paper]`
2. `u_j = F(Z_j)`. This is a number in [0, 1]. If the test entropies are distributed like the source
   entropies, the `u_j` are uniform on [0, 1]. This is the null hypothesis that is tested. `[paper]`
3. Betting function: `b_j = 1 + eps_j * (u_j - 0.5)`. `eps_j` is the betting variable. It was fixed before
   `u_j` was seen. `[paper]`
4. Adjusted value: `v_j = Q(u_j) = 0.5 * eps_j * u_j^2 + (1 - eps_j / 2) * u_j`. `Q` is the distribution
   function whose density on [0, 1] is the betting function. `[paper]`
5. Target entropy ("pseudo-entropy"): `Zt_j = Finv(v_j)`. `[paper]`

What this does `[ours, from the formulas]`: `Q(u) - u = -(eps / 2) * u * (1 - u)`. If the test entropies are
higher than the source entropies, `eps` becomes positive, `v < u`, and the target lies **below** the entropy.
If the test entropies are lower than the source entropies, `eps` becomes negative and the target lies
**above** the entropy. With `eps = 0` the target equals the entropy, as long as the entropy lies inside the
range of the source entropies. The largest possible move is `|v - u| = |eps| / 8`, at `u = 0.5`.

### 2.4 The betting martingale ("wealth")

- `S_0 = 1`. `S_j = S_(j-1) * b_j`. `[paper]`
- With `eps_j` in [-2, 2] the factor `b_j` is in [0, 2], so the wealth is never negative. `[paper]`
- If the null hypothesis holds, the wealth is a martingale: on average it does not grow. `[paper]`
- Detection (Appendix D): under the null hypothesis the chance that the wealth ever reaches `1 / alpha` is at
  most `alpha` (Ville's inequality). The example given is `alpha = 0.01`, threshold 100. `[paper]`
- **The wealth is not used by the adaptation step.** Algorithm 2 has no threshold and no branch on it. The
  code stores the wealth, caps it at 1e200 and uses it for nothing. `[paper]` `[code]`
- The proceedings version says only that the monitor can detect shifts under which POEM may fail to improve
  accuracy. `[paper]` The arXiv version adds that the monitor can be used to raise an alert and to decide
  when to reset the model. `[arXiv]` Neither is carried out or tested in the paper. `[paper]`

### 2.5 The rule that learns the betting variable

Scale-free online gradient descent, on the negative logarithm of the wealth. `[paper]` Constants: clip value
`D = 1.8`, learning rate `gamma = 1 / (8 * sqrt(3)) = 0.0722`, start `eps_1 = 0`. `[paper]`

The loss of sample `j` is `- ln(1 + eps_j * (u_j - 0.5))`. One case is treated differently: if `eps_j` has
already passed the clip value on the winning side, the loss is computed with the clip value in place of
`eps_j`, so its gradient is zero. `[paper]`

After `u_j` has been seen:

1. `E_j = D * sign(u_j - 0.5)`. `[paper]`
2. Gradient `g_j`:
   - `g_j = 0` if `E_j * eps_j > 0` and `|eps_j| > D`;
   - otherwise `g_j = - (u_j - 0.5) / (1 + eps_j * (u_j - 0.5))`. `[paper]`
3. `eps_(j+1) = eps_j - gamma * g_j / sqrt(g_1^2 + ... + g_j^2)`. The sum includes `g_j`. `[paper]`

In words: `eps` moves towards the side of 0.5 on which `u_j` fell `[ours, from the formula]`. The code
writes the same step with the opposite sign convention (it adds the gradient of the logarithm of the wealth).
`[code]`

Properties.

- Lemma 1: if `0 < gamma < 2 - D` and the start lies in `[-D - gamma, D + gamma]`, then `eps` stays in that
  interval. With the constants above the interval is [-1.872, 1.872], inside (-2, 2). `[paper]`
- Theorem 1: the regret against the best fixed bet in `[-D, D]` grows at most like the square root of the
  number of samples. `[paper]`
- There is no hard clamp of `eps` in the code; the bound comes from the rule in step 2. `[code]`
- When `g_j = 0` nothing changes (this also covers `u_j = 0.5`). The denominator is then never zero, because
  it is only used when the current `g_j` is not zero. `[code]` The paper's proof says that samples with a
  zero first gradient can be dropped. `[paper]`
- The first sample after the start makes no update and its gradient is not stored. `[code]` Algorithm 1 does
  not say this. `[paper]`
- One update is made per **sample**, also inside a batch (section 2.7). `[code]`

A consequence `[ours, from the formula]`: the size of a step does not depend on the size of the gradients,
only on their history. The first step that is made has size exactly `gamma`. If all `u_j` lie on the same
side of 0.5, `eps` grows roughly like `2 * gamma * sqrt(j)`, whatever the distance from 0.5.

### 2.6 The adaptation step

- Basic loss: `match = 0.5 * (Z_j - Zt_j)^2`. `[paper]`
- Loss used in the experiments: `match++ = match * 1[Z_j < lambda] / exp(2 * (Z_j - lambda))`. Samples with an
  entropy at or above `lambda` are left out. The others get the weight `exp(2 * (lambda - Z_j))`, which is
  larger for more confident samples. `[paper]`
- The target `Zt_j` is a fixed number in the gradient step: it is computed without gradients. The weight is
  also computed without gradients. The gradient flows only through `Z_j`. `[code]` The paper does not say
  this in words. `[paper]`
- Update: `omega <- omega - eta * gradient of the loss`, one step per test point. `[paper]` In the code: one
  step per batch. `[code]`
- Updated parameters: only the weights and biases of the normalization layers. `[paper]` The code's helper
  takes batch-norm, group-norm and layer-norm layers and skips, by name, the last stage of a ResNet
  (`layer4`) and the last blocks of a ViT. `[code]` That the CIFAR ResNet-32 of the paper has no stage with
  this name, so that all of its batch-norm layers are adapted, is `[assumed]`.
- Batch-norm layers are put in training mode with their stored statistics removed, so they use the
  statistics of the current batch. `[code]`
- Optimizer: SGD with momentum 0.9. `[paper]` for ImageNet; `[code]` for CIFAR too.
- Order for one test point (Algorithm 2): entropy, `u`, bet, adjusted value, target, model step, then the
  update of `eps`. `[paper]`
- **Role of the martingale in the step:** only the betting variable `eps_j` enters, through the target. The
  learning rate is not scaled and no step is skipped because of the wealth. `[paper]` `[code]`
- **Action delay.** For POEM an "action delay of 100 examples" is used in all experiments of the paper: the
  monitor first collects evidence, then the model starts to change. `[paper]` In the code: samples are
  counted; while fewer than 100 have been seen the model is not updated; the batch that brings the count to
  100 or more is the first one that is used for a step. The monitor (`u`, `eps`, wealth) runs from the first
  sample on, also during the delay. The number 100 is fixed in the class. `[code]`
- No reset of the model and no anti-forgetting term. `[paper]`

### 2.7 How batches are handled

The paper describes one test point at a time and says nothing about batches. `[paper]` The code does this for
a batch of `B` test points `[code]`:

1. One forward pass without gradients gives the `B` entropies. All use the same model.
2. A loop goes over the `B` samples in their order. For each sample it uses the current `eps` to compute `u`,
   the bet, the adjusted value and the target. Then it updates `eps` and the wealth. So `eps` changes inside a
   batch, and sample `i` of the batch uses the `eps` left by sample `i - 1`.
3. The samples are counted. If the delay is not over, the function returns here.
4. A second forward pass with gradients gives the entropies again. If the filter is on, only the samples
   with `Z_i < lambda` are kept. The entropy and its target are both multiplied by `c_i = exp(lambda - Z_i)`.
   The loss is `0.5 *` the mean of the squared differences. This is the mean of `match++` over the samples
   that are kept, not over the whole batch.
5. One backward pass and one optimizer step.
6. The returned predictions are from before the step.

A switch of the class turns the filter on or off; the weight is applied in both cases. The ImageNet script
leaves the filter on by default; its help text calls the other setting the basic loss. The CIFAR script
turns the filter off. `[code]`

If the filter keeps no sample of a batch, the code has no guard: the mean of nothing is not a number, and the
step is still made. `[code]`

### 2.8 What happens when there is no shift

- In the ideal case the best bet is the constant 1, `Q` is the identity, and the target equals the entropy.
  In practice the authors expect `eps` to stay close to zero, so that the target is close to the entropy and
  the update is small. `[paper]` This is an expectation backed by experiments, not a theorem about accuracy.
  `[ours]`
- What is proved: the wealth is a valid test martingale under the null hypothesis; the regret bound for
  `eps`; and that with the true likelihood ratio as bet the map from entropy to target is the optimal
  transport map to the source entropies. `[paper]`
- Measured on the ImageNet validation set (no shift), batch size 1, 10 trials: with the ResNet-50 the top-1
  accuracy is 79.95 without adaptation and 79.95 with POEM, the calibration error 0.0243 and 0.0243, and the
  squared size of the parameter change 0.17 (Tent 5.90, SAR 8.14, EATA 10.53). With the ViT: 84.52 and 84.48,
  0.0099 and 0.0098, change 0.32. In the plots `eps` stays near zero and the wealth stays below 1. `[paper]`
- The no-shift experiment uses models with group and layer normalization only. No no-shift result is given
  for a batch-norm model or for CIFAR. `[paper]`

### 2.9 How the paper evaluates the method

- Accuracy is measured **on the stream itself**: each batch is predicted, then used for the update. There is
  no separate pool that is scored after adaptation. `[paper]` `[code]`
- ImageNet-C, ViT (layer norm) and ResNet-50 (group norm), batch size 1, 10 trials, 75% of the validation
  images (the rest is the holdout). `[paper]`
  - Continual shift: 15 corruption types one after the other, severity 5, 1,000 samples each (15,000). Also
    100, 250, 500 and 2,000 samples per type (1,500 to 30,000). Also one type with the severity changing every
    1,000 samples.
  - Single shift: one corruption type at severity 5. Mean accuracy over the 15 types: ResNet-50 31.44 without
    adaptation, Tent 25.46, CoTTA 23.90, EATA 38.63, SAR 36.01, POEM 38.90. ViT: 51.65, 62.21, 55.34, 64.14,
    64.03, 67.36.
  - No shift: section 2.8.
  - Ablation: the basic loss gives 32.49 (ResNet-50) and 60.64 (ViT); `match++` gives 38.90 and 67.36.
- CIFAR-10-C and CIFAR-100-C, ResNet-32 with batch norm, batch size 4, severity 5, 10 trials. Short streams:
  15 types of 1,024 samples each (about 15,000). Long streams: 15 types of 7,500 samples each (112,500).
  Compared with Tent, EATA and SAR. Results are shown only as plots: accuracy by type, run time relative to
  no adaptation, and mean accuracy for each learning rate. No table of numbers. `[paper]`
- Office-Home, ResNet-50 with group norm, batch size 1. `[paper]`
- Other measures: calibration error, size of the parameter change, run time. POEM's run time is reported as
  close to Tent and EATA and lower than SAR. `[paper]`
- The shortest stream on which a gain is reported has 100 samples per corruption type inside a stream of
  1,500 samples, with one model step per sample. `[paper]`
- In the plots of `eps` over time, under a single shift `eps` reaches its largest value (about 0.3 to 1,
  read from the plots, not exact) after roughly a thousand samples and then falls slowly. `[paper]`

### 2.10 Limits named by the authors

- Unlabelled holdout data of the source are needed. `[paper]`
- The learning rate `eta` has to be chosen. `[paper]`
- POEM may fail to improve accuracy in settings that were not explored, above all under strong shift.
  `[paper]`
- Label shift: if only the class mix of the test data changes, the monitor may detect this and trigger
  adaptation that is not needed. Handling label shift is left to future work. `[paper]`

## 3. Hyperparameters and their published defaults

| Quantity | Published value | Where | For CIFAR-10-C with a ResNet |
|---|---|---|---|
| Clip value `D` | 1.8 | `[paper]`, stated for all experiments; argument default `[code]` | 1.8 |
| Betting learning rate `gamma` | 1 / (8 sqrt 3) = 0.0722 | `[paper]`, stated for all experiments; argument default `[code]` | 0.0722 |
| Start of `eps` | 0 | `[paper]` `[code]` | 0 |
| Start of the wealth | 1 | `[paper]` `[code]` | 1 |
| Detection threshold | 100 (`alpha` = 0.01), as an example; not used by the method | `[paper]` | not used |
| Action delay | 100 samples | `[paper]`, stated for all experiments; fixed in the class `[code]` | 100 |
| Threshold `lambda` | 0.40 ln(1000) = 2.763 for ImageNet | `[paper]` | **Not stated in the paper.** The CIFAR script uses 0.40 ln(1000) in the weight and switches the filter off `[code]`. Every entropy of a 10-class model is at most ln(10) = 2.303, so with this value the filter would keep every sample anyway `[ours]`. |
| Weight | `exp(2 (lambda - Z))` | `[paper]` `[code]` | same |
| Optimizer | SGD, momentum 0.9 | `[paper]` ImageNet; `[code]` CIFAR | SGD, momentum 0.9 `[code]`; not stated in the paper |
| Learning rate `eta` | ImageNet: ViT (0.001 / 64) x batch size; ResNet-50 (0.00025 / 64) x batch size x 2 | `[paper]` | Chosen by a grid search for each method; the chosen value is not printed `[paper]`. Values on the plot axes: 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, and 5e-3 for the long streams `[paper]`. The launch script lists the same six values `[code]`. Argument default 1e-3 `[code]`. |
| Batch size | 1 (ImageNet, Office-Home) | `[paper]` | 4, because of batch norm `[paper]` |
| Model steps per batch | 1 | `[code]` | 1 |
| Adapted parameters | normalization layers only | `[paper]` | batch-norm weights and biases `[code]` |
| Batch-norm statistics at test time | of the current batch | `[code]` | of the current batch |
| Holdout for the source entropies | 25% of the clean test or validation set, unlabelled | `[paper]` | 2,500 clean test images; their corrupted versions are removed from the stream `[paper]` |
| Model mode for the source entropies | not stated in the paper | | evaluation mode, stored statistics, batches of 4 `[code]` |
| Interpolation of the source distribution | linear | `[paper]` `[code]` | linear |
| Temperature of the logits | 0.90 (ResNet-50), 1.025 (ViT) | `[paper]` | not stated in the paper; 1 by default in the script `[code]` |
| Source model | from the `timm` library | `[paper]` | ResNet-32 with batch norm from `chenyaofo/pytorch-cifar-models` `[paper]` |
| Trials | 10 | `[paper]` | 10 |

The weight with the two candidate values of `lambda` for 10 classes `[ours]`: with 2.763 no sample is left
out and the weights run from 2.5 (entropy ln 10) to 251 (entropy 0). With 0.40 ln(10) = 0.921, the value that
our own EATA and SAR candidates use as their entropy margin, only samples with an entropy below 0.921 are
used and their weights run from 1 to 6.3. That the EATA and SAR papers define their margin as 0.40 times the
logarithm of the number of classes is `[assumed]`; we did not read these papers again for this note.

## 4. What the publications leave open

Each point says what is missing in the paper `[paper]`, and what the code does or does not add `[code]`.

1. **`lambda` and the form of the loss for CIFAR.** Not in the paper. The public script's default is the
   ImageNet number, with the filter off and the weight on. The help text of the switch suggests that the
   basic loss was meant. We cannot tell with which loss the published CIFAR plots were made. Three readings
   are possible: the weight with 0.40 ln(1000) and no filter (what the script computes, as described to us);
   the basic loss with no weight and no filter; the full loss with 0.40 ln(10).
2. **Learning rate for CIFAR.** A grid search, separately for every method; the best value is not printed,
   and neither is the rule of selection. The plots show the mean accuracy on the test stream for each rate, so the
   selection seems to use the test stream. `[assumed]`
3. **Batches.** The paper gives no rule for a batch. The code's rule is in section 2.7.
4. **The delay.** The paper gives the number and the reason. Whether the monitor runs during the delay, and
   whether samples or batches are counted, is only in the code.
5. **The first sample.** Used for an update in the paper's algorithm, not in the code.
6. **Gradients.** That the target and the weight are constants in the step is only in the code.
7. **Empty batches after filtering.** Not treated in the paper or the code.
8. **Batch norm and the null hypothesis.** The source entropies come from the model with its stored
   statistics. The test entropies come from the model with the statistics of small test batches. These two
   differ even on clean data `[ours]`. The paper does not discuss this, and it reports no no-shift experiment
   with a batch-norm model.
9. **Short streams.** Nothing is reported for streams shorter than 100 samples per corruption type, and
   nothing for a model that is adapted on a few batches and then scored on other data.
10. **Use of the monitor as a decision rule.** Named as possible in the arXiv version only (alerts, decisions
    to reset the model); not specified and not tested in either version.
11. **Repeated passes over the same samples.** Not considered; the method sees each sample once.
12. **Label shift.** Named as an open problem by the authors.
13. **Details of the public CIFAR script that we could not trace.** The fetch tool reported that the clean
    holdout images are normalized with the usual mean and standard deviation while the corrupted stream is
    only scaled to [0, 1]. The data classes are in files we did not read, so this is not confirmed. In the
    paper's CIFAR-10-C plot the bar for no adaptation is near 18% mean accuracy (read from the plot), which is
    low for this model. We do not try to reproduce the published CIFAR numbers, and no agreement with them is
    claimed.

## 5. How POEM can be used on our grid

Everything in this section is `[ours]` unless a tag says otherwise.

### 5.1 The two settings side by side

| | POEM in its paper | A cell of our grid |
|---|---|---|
| Test data | a stream of 1,500 to 112,500 samples, each seen once | 4 batches: 32, 64 or 800 images |
| Batch size | 1, or 4 with batch norm | 8, 16 or 200 |
| Model steps | one per batch: 1,500 on the shortest stream (ImageNet-C, batch size 1), 28,125 on the long CIFAR stream (batch size 4) | Tent, EATA, SAR: the 4 batches are replayed 10 or 50 times, so 40 or 200 steps |
| Optimizer | SGD, momentum 0.9, own learning rate | Adam (Tent, EATA) or SGD with momentum 0.9 inside SAM (SAR), learning rate 1e-3 (mild) or 2.5e-3 (aggressive) |
| What is scored | the predictions on the stream, before each update | the adapted model on a separate, class-balanced pool of 2,000 other images |
| Class mix of the stream | as in the test set | as in the test set, or 85% one class, or one class only |
| No-shift data | yes, as a separate experiment | none: every cell is corrupted (severity 1 or 5) |

### 5.2 Arithmetic on short streams

Script: `notes/poem_monitor_arithmetic.py`. It applies the betting rule of section 2.5 to made-up numbers
`u`. No model and no data are involved. The first sample makes no update, as in the code.

- **How large can `eps` get?** If every `u` has the same value on one side of 0.5 (tried: 0.6 to 1), the
  `eps` that sample 32 uses is 0.65 to 0.68. For sample 64 it is 0.96 to 1.02, for sample 100 it is 1.21 to
  1.30, and for sample 800 it is 1.80. The target can then move the value `u` by at most `eps / 8`: 0.08 at
  sample 32, 0.13 at sample 64.
- **When can the wealth reach 100?** With every `u = 1` (each test entropy above all source entropies) at
  sample 28. With every `u = 0.9` at sample 32. With 0.8 at sample 38, with 0.7 at sample 47, with 0.6 at
  sample 71. So in a cell with 32 stream images an alarm at 100 is possible only if almost all test entropies
  lie beyond the 90th percentile of the source entropies. With 800 images the monitor has high power.
- **No shift** (`u` uniform and independent, 20,000 streams of each length): an alarm in 0 of the streams
  of 32 and of 64 samples and in 0.13% of the streams of 800 samples. This is within the bound of 1%. The
  absolute value of `eps` at the end has a median of 0.09 and a 95th percentile of 0.25 after 32 samples; 0.09
  and 0.26 after 64; 0.06 and 0.18 after 800. So after a short stream `eps` is not yet close to zero by chance
  alone.
- **Replay breaks the guarantee.** If the same no-shift samples are shown again and again to a fixed model,
  the share of streams with an alarm is 20% (32 samples, 10 passes), 62% (32 samples, 50 passes), 24% and 62%
  (64 samples), 28% and 55% (800 samples). These shares come from 5,000 streams each, and 500 each for 800
  samples. The bound of 1% holds only when each sample is new.

### 5.3 Use A: POEM as one more candidate adapter

**Applicable, with deviations that must be stated.** POEM is an adapter. It can be run on the four batches
of a cell and its adapted model can be scored on the pool, exactly as for Tent, EATA and SAR. The cell then
has a benefit, the 11 features and a record like any other cell.

Two forms are possible. They answer different questions.

1. **One pass, as published** (key suggestion: `poem`). Each stream image is seen once, in stream order, with
   the delay of 100 samples.
   - With 32 or 64 stream images the delay never ends. POEM makes **no model step**. This is 288 of the 432
     conditions. The adapted model is then the source weights with the batch statistics of the data, and the
     update norm is 0. This is what the generator calls its `bn` arm. The strength of the cell (mild or
     aggressive) has no effect there.
   - With 800 stream images POEM makes 4 steps (the first batch already brings the count to 200).
   - What it shows: on streams this short the published method is nearly inert. Its protection consists of not
     changing the weights. Any benefit or harm in these cells comes from the change of batch-norm statistics,
     which every candidate of the grid shares.
   - What it does not show: how POEM behaves on the long streams it was built for.
2. **Replayed stream, same budget as the other candidates** (key suggestion: `poem_replay`, to be called
   "POEM-style" in every table). The four batches are replayed 10 or 50 times, as for Tent, EATA and SAR. The
   monitor keeps running over all visits, and the delay counts visits. The first step is then made on visit
   batch 13 (batches of 8), 7 (batches of 16) or 1 (batches of 200); this gives 28, 34 or 40 steps for mild
   cells and 188, 194 or 200 for aggressive cells.
   - What it shows: what the entropy-matching loss with its own protection does under the budget of this grid.
   - What it does not show: the published method. Replay is not in the paper, and with replay the samples are
     not new, so the guarantee of the monitor does not hold (section 5.2). This must be said wherever the
     row is reported.

Settings to fix before the run, with our recommendation:

| Setting | Recommendation | Why, and what it departs from |
|---|---|---|
| `D`, `gamma`, start values | 1.8, 1 / (8 sqrt 3), 0 and 1 | `[paper]` |
| First sample | no update of `eps` | `[code]`; the paper's algorithm would update |
| Delay | 100 samples, counted as in the code | `[paper]` `[code]` |
| Loss | `match++`, mean over the kept samples, target and weight without gradients | `[paper]` `[code]` |
| `lambda` | primary: weight with 0.40 ln(1000), no filter (every sample of a 10-class model would pass the filter anyway) | What the public CIFAR script computes, as described to us `[code]`; the paper is silent. Section 4, point 1, names the two other readings. If a second form can be afforded: the full loss with 0.40 ln(10), with the filter, and with a skipped step when no sample is kept (the skip is ours). |
| Optimizer | SGD, momentum 0.9, no weight decay | `[paper]` `[code]` |
| Learning rate | the rate of the cell: 1e-3 (mild), 2.5e-3 (aggressive) | The grid gives every candidate the same rate. 1e-3 is in the published CIFAR grid and is the code default. 2.5e-3 lies between two published grid values. The batch sizes differ from the paper's 4. |
| Adapted parameters | all batch-norm weights and biases, through the generator's own function for the model copy | The grid's rule for every candidate. The authors' helper would leave out `layer4` of a ResNet-18 by its name `[code]`. |
| Batch-norm statistics | of the current batch, as for every candidate of the grid | `[code]` agrees |
| Batches | as in section 2.7: `eps` updated sample by sample, one model step per batch | `[code]`; the paper is silent |
| Source entropies | the frozen model in evaluation mode on clean test images | `[code]` for the mode |
| Holdout images | for each cell: all clean test images whose number is neither in the cell's stream nor in its evaluation pool (7,200 or more images) | The paper removes the corrupted versions of the holdout images from the test data; this choice does the same from the other side. It is larger than the paper's 2,500. A simpler choice is the clean pool of the stream seed (2,000 images, as in the earlier run); then about one in five stream and pool images is a corrupted version of a holdout image, and this has to be disclosed. |
| Temperature | 1 | `[code]` default for CIFAR |
| Numbers | entropies and the monitor in 64-bit on the CPU; the logarithm of the wealth is stored instead of the wealth | ours; the code caps the wealth at 1e200 |

Two notes for the code. The generator must stay unchanged, so the POEM adapter belongs in the new runner; it
can use the generator's own function that copies the model for adaptation, and return the adapted model and
the update norm like the other adapters. One POEM step costs two forward passes and one backward pass
`[code]`; the paper reports a run time close to Tent and EATA `[paper]`; on our grid this was not measured.

How a POEM candidate enters the comparison:

- "Always use POEM" is the natural rule, because the protection is inside the adapter. It is compared with
  always freeze, with always adapt for Tent, EATA and SAR, and with KGA on those three.
- KGA can also be fitted on the POEM cells like on any other candidate. This asks whether a gate still adds
  something on top of an adapter that protects itself.
- The harm count (cells with a benefit at or below zero) of POEM is reported as for the other candidates.

### 5.4 Use B: the monitor as a rule for when to adapt

**Applicable only as our own construction; call it "POEM-monitor-style".** The paper never uses the monitor
to decide whether to adapt: adaptation is always on `[paper]`, and decisions from the monitor are only named
as a possibility, in the arXiv version `[arXiv]`. But the detection tool itself is fully specified (section
2.4), so a rule can be built from it:

- For a condition, take the frozen model's entropies of the stream images in stream order, first pass only.
  Use evaluation mode for the frozen model, the same mode as for the source entropies. Then on clean data the
  null hypothesis really holds, and the bound of 1% applies.
- Run the betting rule of section 2.5 with no adaptation. Record the largest wealth.
- **Native rule:** ADAPT (with the candidate of the cell) if the wealth reaches 100, otherwise FREEZE. The
  number 100 is the paper's own example and uses no labelled shifted data.
- **Calibrated rule:** the logarithm of the largest wealth is a score of the condition. A threshold is chosen
  on labelled calibration cells with the same search and the same folds as in the earlier comparison.

The rule gives the same decision for the three candidates of a condition, because it looks at the frozen
model and the data only.

What it shows: whether knowing that the data have shifted is enough to know that adapting helps. Every cell
of the grid is shifted. So where the monitor has power the native rule will say ADAPT for helpful and harmful
cells alike, and where it has no power (32 images, section 5.2) it will say FREEZE. This is a fair and useful
comparison for the question of the paper, but it is a test of shift detection, not of POEM as published.

What it does not show: anything about the adaptation part of POEM.

It costs almost nothing: it needs no adaptation and can be computed after the run from stored numbers.

### 5.5 Where POEM does not apply

- **As an accuracy or benefit estimator.** POEM gives no estimate of the accuracy of a model. A rule of the
  form "estimate for the adapted model minus estimate for the frozen model" cannot be built from it.
- **As a selector between adapters.** It has no part that compares two adapted models.
- **Its guarantee.** The proved guarantee is about false alarms of the shift detector when there is no
  entropy drift. It is not about harm from adaptation. `[paper]` Our grid has no cell without shift, so this
  guarantee is never put to work by the grid.
- **Its no-harm result.** It was measured on data without shift, on long streams, with group and layer
  normalization `[paper]`. The harm in our grid arises under shift, from tiny batches and from streams with a
  changed class mix. Two thirds of the conditions have such a class mix, which the authors name as an open
  problem for the monitor `[paper]`.
- **Online accuracy.** The paper's measure (accuracy on the stream before each update) does not exist in a
  cell; the cell scores a separate pool after adaptation.

### 5.6 What must be computed or stored during the run

Once for the run (the frozen model and the clean images do not depend on the stream seed):

1. The entropy of the frozen model, in evaluation mode, for each of the 10,000 clean test images, with the
   image number.

For each condition (shared by all candidates):

2. The image numbers of the stream, in order, and of the evaluation pool. The runner already derives them for
   the hash of the draw. They are needed to build the holdout of the cell and to make every number
   recomputable.
3. The frozen model's outputs (10 logits) for every stream image in stream order, in evaluation mode. This is
   all the monitor rule of section 5.4 needs. If space allows, also with the statistics of the stream batch,
   which is the state from which every adapter starts.

For each POEM cell, on top of the fields of every record (accuracies, benefit, features, per-image outputs
on the pool):

4. For the first pass: `u`, the `eps` used, and the logarithm of the wealth for every sample (at most 800
   values each).
5. For a replayed form: `eps` and the logarithm of the wealth at the end of each pass.
6. The largest logarithm of the wealth and the first sample at which the wealth reached 100.
7. The number of model steps, the number of samples seen before the first step, the number of samples kept by
   the filter, the number of skipped steps, and whether any loss was not finite.
8. The settings used: `D`, `gamma`, `lambda`, filter on or off, delay, optimizer, learning rate, number of
   passes, number of holdout images, mode of the source entropies.

Nothing of this needs a label of the stream or of the evaluation pool.

### 5.7 Checks for our implementation (no author code is run)

- `eps` stays inside [-1.872, 1.872] for random and for one-sided sequences (Lemma 1). The first step has
  size `gamma`. Mirroring every `u` at 0.5 mirrors `eps`.
- For uniform independent `u` the share of streams whose wealth reaches 100 is at most 1%.
- `Q(0) = 0`, `Q(1) = 1`, `Q` does not decrease for `eps` in [-2, 2], and `Q(u) = u` for `eps = 0`.
- `Finv(F(z)) = z` at every source entropy. With `eps = 0` and an entropy inside the source range the loss is
  zero and the model does not move.
- With fewer than 100 samples no parameter changes and the update norm is exactly 0.
- A clean stream through the frozen model in evaluation mode: no alarm, small `eps`. This is a check of the
  implementation on a few streams, not a new part of the grid.

## 6. Fidelity risks

Everything here is `[ours]`.

1. **Stream length.** POEM was built and tested for streams of thousands of samples. Our cells have 32, 64 or
   800. As published it makes no step in two thirds of the conditions. A reader may call this comparison
   empty. It should be reported as what it is: the method does nothing here, by its own design.
2. **Replay.** The form that gives POEM the budget of the other candidates replays the stream. The paper does
   not do this and the monitor's guarantee is lost. Only "POEM-style" is an honest name for it.
3. **`lambda` and the learning rate for CIFAR are not published.** Whatever we fix is our choice. It must be
   fixed before the run and must not be changed after results are seen.
4. **Learning rate and batch size.** The paper tunes the learning rate per method on its benchmark, at batch
   size 4. Our grid uses 1e-3 and 2.5e-3 for all candidates at batch sizes 8, 16 and 200. POEM is therefore
   not run at a rate tuned for it. The same is true for Tent, EATA and SAR in this grid.
5. **Batch norm.** With tiny batches the test entropies differ from the source entropies even without shift,
   because the normalization statistics differ. The monitor inside the adapter then reacts to the batch size
   as well as to the corruption. The public CIFAR code has the same property, at batch size 4.
6. **Class mix.** Streams of one class, or with 85% of one class, change both the batch statistics and the
   entropy distribution. The authors say that the monitor may react to label shift.
7. **Second-hand reading of the code.** All `[code]` statements come from a tool's description of the files.
   A detail may be wrong. The points that matter most (batch loop, delay, loss, the CIFAR defaults) were
   asked twice with different questions and the answers agreed.
8. **Parameter set.** We adapt all batch-norm layers, as the grid does for every candidate. The authors' helper
   would skip the last stage of a ResNet-18.
9. **Holdout.** The source checkpoint was trained on the whole training set, so only clean test images are
   unseen source data. Either holdout choice of section 5.3 differs from the paper's in size.
10. **Different model.** The paper's CIFAR model is a ResNet-32 from a public model collection. Ours is the
    project's ResNet-18 checkpoint. No published number can be compared with ours.
11. **Different measure.** The paper scores the stream online; we score a separate pool after adaptation. A
    method that adapts slowly and safely looks better online than in a cell that gives it four batches.
12. **The monitor rule is ours.** The paper does not gate adaptation by the wealth. The threshold 100 is the
    paper's example for detection, not a published rule for adapting.
13. **Empirical distribution function.** The bound on false alarms assumes the true source distribution. With
    a few thousand holdout images the `u` values are only close to uniform.
14. **No reviews.** The review forum could not be opened, so points raised there (for example on batches or on
    short streams) are not known to us.
