# MORPHEUS: what the public sources say, and how it can be used on our grid

Written 28 December 2026, before any cell of the new run was computed.

**How to read this note.** A statement without a mark is something I read in the named source. A statement marked
**(assumed)** is not in any source: it is our inference or our choice. Section 5 is our proposal as a whole. Quotes
are in quotation marks and are kept to a few words.

## 0. Short answer

- MORPHEUS chooses a test-time adaptation method **before** any method is run. It looks at the frozen source model
  on the unlabeled target data, computes a few numbers (entropy, and five "neural collapse" numbers from the
  embeddings), and feeds them to random forests. The forests were trained on labeled past shifts and predict the
  accuracy after adaptation for each method. The method with the highest predicted accuracy is chosen.
- The paper is a four-page workshop paper. It gives **no formula for any of its five geometry features, no setting
  of the forests, and no description of one training example**. Its main text and its appendix describe the first
  feature differently. I found no public code.
- So MORPHEUS **cannot be implemented faithfully from public information**. What can be built is a
  "MORPHEUS-style" rule: the published kind of evidence, the published kind of regressor, the published selection
  rule, with every missing detail filled by a choice that is written down. A later preprint did the same and
  reported two feature readings side by side.
- Our run can compute every input of the method for the frozen model, on the unlabeled stream and on the
  evaluation pool of a cell. This was checked on the study's checkpoint (section 5.7).

## 1. Sources

| # | Source | Public identifier | What I read |
|---|---|---|---|
| 1 | Danilowski, Murphy, Kwon, Ghosh, "MORPHEUS: Meta Test-Time Adaptation via Neural Collapse Geometry", ICLR 2026 Workshop on Test-Time Updates (the 3rd TTU workshop) | OpenReview forum `YfyApJH1Rj`; ICLR page `iclr.cc/virtual/2026/10020242`; PDF on a co-author's page, `theyoungkwon.github.io/papers/articles/danilowski_morpheus_iclr-ttu26.pdf` | The whole PDF from the co-author's page: 12 pages (4 of text, 2 of references, 6 of appendix), every page as an image and as extracted text. The PDF was made on 17 March 2026; SHA-256 `c9aaf6308fe8973e49d66315c2352b5561ae42679b92e4271bb0f75d56d5fc22`. Also the ICLR page (title, authors, abstract) and the co-author's publication list. |
| 2 | Jhawar, Wang, "When is Test-Time Adaptation Identifiable From Unlabeled Evidence?" | arXiv:2609.11235, version 1, 10 September 2026 (the only version) | The abstract page and the full arXiv HTML text with both appendices, in five question-and-answer passes. |
| 3 | Papyan, Han, Donoho, "Prevalence of Neural Collapse during the terminal phase of deep learning training", PNAS 2020 | arXiv:2008.08186; DOI 10.1073/pnas.2015509117 | The HTML text (ar5iv), first 100,000 of 135,731 characters. The definitions and the figures with the measured quantities are in that part. |
| 4 | Ben Ammar, Belkhir, Popescu, Manzanera, Franchi, "NECO: NEural Collapse Based Out-of-distribution detection", ICLR 2024 | arXiv:2310.06823, version 3 | The abstract page and the HTML text in two renderings, first 100,000 characters of each (of 122,017 and 129,842). The part not read is the end of the appendix, from Appendix D.2 on. |
| 5 | Murphy, Danilowski, Chatterjee, Ghosh, "NEO: No-Optimization Test-Time Adaptation through Latent Re-Centering" | arXiv:2510.05635, version 1 | The HTML text, one pass, to see whether the same group had defined the features earlier. |

**How the sources were read.** Source 1 was read directly: the fetch tool kept a temporary copy of the PDF outside
the project, and I read that copy; nothing from the web was saved in the repository and no code from the web was run.
Sources 2 to 5 are HTML pages. For HTML the fetch tool returns answers to questions about the page, not the page
itself. I asked narrow questions and repeated them in other words, but I did not see the raw text of sources 2 to 5.
For sources 3 and 4 some of my questions named the formula I expected. The answers confirmed these formulas and
added details I had not named (equation and figure numbers, definitions of the symbols). A reader of this kind can
lean toward agreeing, so the formulas of sources 3 and 4 should be checked once more against the papers when the
code is written.

**What I could not open.**
- The OpenReview forum page and the OpenReview PDF of source 1 (a browser check blocks automatic readers). So I did
  not read the reviews or any discussion, and I could not check that the OpenReview PDF is the same file as the one
  on the co-author's page.
- A third-party web page about MORPHEUS in Chinese, which search results say contains code, returned "not found".
  It was not read and nothing from it is used here.

**What I looked for and did not find.** An arXiv version of source 1 (two searches). Public code for source 1 (three
searches; the ICLR page links only OpenReview, and the co-author's page the PDF, a BibTeX file and OpenReview). Public code for source 2 (its
reproducibility statement promises code with the final submission; the page links none).

**Where the sources disagree.**
1. *Source 1 against itself, feature NC1.* The main text says NC1 measures how far the embeddings are from the
   origin in the L1 norm. The appendix defines NC1 as the collapse of the within-class covariance. These are
   different quantities.
2. *Source 1 against itself, regressors.* The text speaks of two regression models, one for selection and one for
   accuracy prediction. Algorithm 1 uses one predictor that takes the features and the method. Figure 1(a) shows
   two boxes.
3. *Source 1 against source 2, regressors.* Source 2 says it implemented MORPHEUS with a MultiOutput random forest
   that the authors confirmed. The word MultiOutput does not occur in source 1.
4. *Source 1 against itself, batch size.* Appendix C: batch size 64 for all experiments. Caption of Table 4
   (CIFAR-10-C): batches of 100.
5. *Source 1 against itself, results.* The text gives 63.2% as the average accuracy of the entropy variant and calls
   it the best. Table 1 gives 65.1% for it, 64.1% for the NC variant and 65.2% for the best single method (SPA).
6. *Source 1, Figure 1(b) against its caption.* The caption says the plotted feature comes from source-model
   embeddings. In the plot, the points of "no adaptation" have lower feature values than the points of the adapted
   methods. If the feature came from the source model on the same data, it would not differ between methods. I
   cannot explain the plot from the paper. **(assumed: this is my reading of the figure)**
7. *Sources 3 and 1, NC3.* Source 3 measures the squared norm. The appendix of source 1 prints the norm without a
   square, and prints a transpose on both matrices.
8. *Sources 3 and 4, equal angles.* Source 3 adds 1/(C-1) to the cosine. The reader rendered Eq. (3) of source 4 with
   1/(C-1) inside the numerator of the cosine. I did not see the raw equation, so this may be a rendering error.

## 2. The method, step by step

Notation of source 1: `f_s` is the source model, `X~` the unlabeled target data, `A_k` a candidate adaptation
method, `xi_k` the accuracy on `X~` of the model that `A_k` produces.

### 2.1 Goal (source 1, Section 2)

- RQ1: given `f_s`, `X~` and `k` methods, choose the method that will give the highest accuracy on `X~`.
- RQ2: for a chosen method, predict its accuracy after adaptation on `X~`.
- Both are to be answered before the model is adapted.

### 2.2 Inputs (source 1, Section 2, paragraph on feature extraction)

Everything comes from one forward pass of the source model over the unlabeled target data:
1. the class probabilities of each target sample;
2. the embedding of each target sample: the activations of the layer just before the classifier;
3. the pseudo-label of each target sample: the class that the source model predicts;
4. the weights of the classifier layer (needed by NC3 and NC4; they are part of the model).

No label of the target data and no output of an adapted model is used.

### 2.3 Features

**Entropy (one number).** The average entropy of the class probabilities over the target data.
Formula **(assumed, the paper prints none)**: `E = mean_i ( - sum_k p_ik * ln p_ik )`.

**Geometry (five numbers, "NC1" to "NC5").** What source 1 says, in full:
- It uses five features: the four neural-collapse measures of source 3 and a fifth from source 4.
- Two examples are given in the main text: NC1 is said to measure the "L1 distance of the embedding vectors from
  the origin"; NC3 the distance between the class prototypes and the parameters of the classifier layer.
- The measures need labels. On target data the labels are replaced by the pseudo-labels of the source model.
- Appendix B.2 restates the four properties of source 3. Its symbols: `mu_G` is the mean embedding of the training
  data, `mu_c` the mean embedding of class `c` in the training set, `Sigma_W = Avg_{i,c} (h_ic - mu_c)(h_ic - mu_c)^T`,
  `mu~_c = (mu_c - mu_G) / ||mu_c - mu_G||_2`, `M = [mu_c - mu_G]` (one column per class), `W` the last-layer weights.
  - NC1: `Sigma_W -> 0`.
  - NC2: `| ||mu_c - mu_G||_2 - ||mu_c' - mu_G||_2 | -> 0` for all pairs, and
    `<mu~_c, mu~_c'> -> C/(C-1) * delta_cc' - 1/(C-1)`.
  - NC3: `|| W^T/||W||_F - M^T/||M||_F ||_F -> 0` (as printed, with a transpose on both).
  - NC4: the class with the largest `<w_c', h(x)> + b_c'` becomes the class with the smallest `||h(x) - mu_c'||_2`.
- These are statements about limits. **The paper does not say how any of them is turned into one number.**
- The fifth feature is named only by its reference. It is not defined in the paper.
- Figure 1(b) plots "NC4" against accuracy after adaptation, for ResNet-18 on CIFAR-10-C (Gaussian noise,
  severity 5). The values lie between about 0.81 and 1.0 and rise with accuracy. So NC4 there is a share of
  agreement, not a share of mismatch **(assumed, read off the axis)**.

**The definitions that source 1 points to.** They are given here because any implementation must start from them.

*Source 3 (measured on training data, with true labels, on the input of the last layer).*
`mu_G = Ave_{i,c} h_ic`; `mu_c = Ave_i h_ic`; `Sigma_B = Ave_c (mu_c - mu_G)(mu_c - mu_G)^T`;
`Sigma_W = Ave_{i,c} (h_ic - mu_c)(h_ic - mu_c)^T`.
- NC1, plotted quantity: `trace(Sigma_W * pinv(Sigma_B)) / C`.
- NC2, three plotted quantities: equal norms, `std_c(||mu_c - mu_G||_2) / mean_c(||mu_c - mu_G||_2)`; equal angles,
  the standard deviation of `cos(c, c')` over pairs `c != c'`; largest angle, `Avg_{c,c'} | cos(c, c') + 1/(C-1) |`,
  where `cos(c, c')` is the cosine between `mu_c - mu_G` and `mu_c' - mu_G`. The same three are also plotted for the
  rows of `W`.
- NC3, plotted quantity: `|| W^T/||W||_F - M/||M||_F ||_F^2`.
- NC4, plotted quantity: the share of examples for which the network's class differs from the class of the nearest
  class mean.

*Source 4.*
- It uses the same four, with `trace(Sigma_W * pinv(Sigma_B) / C)` for NC1, the equal-norm ratio and an equal-angle
  average for NC2, `|| W~^T - M~ ||^2` for NC3, and the share of training samples misclassified by the nearest class
  mean for NC4.
- Its new fifth property, "ID/OOD orthogonality" (Section 4, Eq. 4 and 5): the mean embedding of the
  out-of-distribution data becomes orthogonal to the class means of the in-distribution data. Measured quantity:
  `OrthoDev = Avg_c | <mu_c, mu_G^OOD> / (||mu_c||_2 * ||mu_G^OOD||_2) |`. Here `mu_c` is the class mean of the
  in-distribution training data and `mu_G^OOD` the mean embedding of the whole out-of-distribution set. Both are
  plain means, not centred.

*Source 5* restates the four properties and does not compute any of them on shifted data. It gives no help.

### 2.4 Regressors and their training (source 1, Section 2, paragraph on algorithms)

- Two regression models, `theta` for RQ1 and `rho` for RQ2. All experiments use random forest regressors, which the
  paper calls simple.
- Labeled data from a subset of domains, `D_tr`, are assumed to be available before deployment.
- On `D_tr` the source model gives the entropy and the NC features. The source model is adapted with **all**
  candidate methods on `D_tr`. A regression model is learned that predicts the accuracy after adaptation, given a
  method.
- The model is tested on the other domains, `D_te`.
- Results are reported for entropy features and for NC features **separately** (columns "Our (Ent.)" and
  "Our (NC)"). No result with both together is reported, although Figure 1(a) shows both feeding the predictor.
- Target of the regression: the accuracy on `X~` of the model adapted on `X~` (Algorithm 1, comment on line 3). For
  ImageNet-C the tables say that accuracy is calculated on the samples used to adapt.

### 2.5 Selection rule (source 1, Section 2 and Algorithm 1)

1. Compute the features from forward passes of the source model on the target data.
2. For each candidate method, predict its accuracy after adaptation from the features.
3. Choose the method with the highest predicted accuracy, and adapt with it.

There is no threshold, no interval and no option to abstain.

### 2.6 Experiments in source 1

- **ImageNet-C, ViT-Base, severity 5.** 15 corruption types. Each domain uses 6,400 samples to adapt, and accuracy
  is calculated on these samples. Candidates: SAR, TENT, DeYO, ROID, CoTTA, EATA, FOA, Surgeon, SPA, with the
  hyperparameters of their papers.
- **Split.** Five corruption types train the forests and the other ten are tested. This is done three times; the
  paper calls it a cross-validation with three folds (Tables 5 to 7). The three training sets do not overlap and
  together cover the 15 types **(assumed, worked out from the types that are missing in each table)**.
- **A second split.** Severity 4 as training data, all other severities as test (Figure 4; Figure 2 c, d).
- **CIFAR-10-C, ResNet-18, severity 5** (Table 4). 19 corruption types; 14 are tested and five train the forests.
  Accuracy on 5,000 samples, in batches of 100. Candidates: SAR, TENT, DeYO, ROID. Only the NC variant is reported.
  How the ResNet-18 was trained is not said.
- **Results.** Table 1 (ImageNet-C, mean over the three folds): no adaptation 54.7%, best single method (SPA) 65.2%,
  NC variant 64.1%, entropy variant 65.1%. Table 2 (prediction of accuracy, mean over methods): R2 0.679 with NC
  features and 0.189 with entropy; mean absolute error 0.029 and 0.053; RMSE 0.054 and 0.086. Table 4 (CIFAR-10-C):
  no adaptation 55.2%, best single method (DeYO) 78.5%, NC variant 78.5%.
- "No adaptation" is a column of the tables and a group of points in Figure 1(b). The paper does not say that it is
  one of the candidates the selector can choose.

### 2.7 How Jhawar and Wang implemented it (source 2)

- They call MORPHEUS the closest earlier method for choosing before adapting, and use it as a baseline.
- Section 4: it is implemented with the "author-confirmed MultiOutput random-forest architecture" and with "both
  documented Neural-Collapse feature interpretations". The same regression architecture is then run on their own
  evidence sets.
- Three variants appear in the results: entropy only, "NC-text" and "NC-appendix".
- Their menu has five actions: keep the source model, DeYO, Tent, ROID, test-time normalization. Every action starts
  from the same frozen source model. Evidence is computed before any action is run.
- Benchmarks: CIFAR-100-C, 675 target deployments, evaluated with one corruption type left out at a time;
  DomainNet-126, 90 deployments, evaluated with one transfer left out at a time.
- Results on CIFAR-100-C, regret against the best action in percentage points and share of exactly right choices:
  always keep 4.980 and 50.2%; MORPHEUS entropy 4.135 and 53.0%; NC-text 1.170 and 67.6%; NC-appendix 1.358 and
  66.5%; their own stream-aware evidence 0.312 and 76.6%. In their family of randomized deployments the order
  reverses: NC-text 0.210, NC-appendix 0.293, their own 0.338. DomainNet-126: MORPHEUS entropy 4.886 and 46.7%.
- Checks they list: five random-forest seeds; a control of the feature dimension (their own evidence compressed to
  five dimensions did worse than MORPHEUS).
- **What source 2 does not say** (asked in three passes, each answered "not stated"): the formulas of NC1 to NC5; what
  the two NC readings are; the number of trees or any other forest setting; what the outputs of the
  MultiOutput forest are; how an action is chosen from them; the source model; who confirmed the architecture and how.
- Our reading **(assumed)**: "NC-text" follows the main text of source 1 (NC1 from the L1 norm) and "NC-appendix"
  follows its appendix (NC1 from the within-class covariance); "MultiOutput" means one predicted accuracy per
  action, as with the class `MultiOutputRegressor` of scikit-learn; the action with the best prediction is chosen.

## 3. Hyperparameters and their published values

| Item | Published value | Where |
|---|---|---|
| Embedding | layer just before the classifier | source 1, Section 2 |
| Labels for class statistics | pseudo-labels of the source model | source 1, Section 2 |
| Number of geometry features | 5 | source 1, Section 2 |
| Entropy feature | average entropy of the class probabilities | source 1, Section 2 |
| Regressor | random forest | source 1, Section 2 |
| Trees, depth, features per split, leaf size, random seed | **not given** | - |
| Structure of the regressors | two models (source 1, text); one predictor with the method as input (source 1, Algorithm 1); "MultiOutput" (source 2) | - |
| Use of entropy and geometry together | reported separately only | source 1, Section 2 |
| Selection | highest predicted accuracy | source 1, Algorithm 1 |
| Batch size | 64 for every experiment (Appendix C); 100 for CIFAR-10-C (Table 4) | source 1 |
| Samples per domain | 6,400 (ImageNet-C); 5,000 (CIFAR-10-C) | source 1, Tables 1 and 4 |
| Training domains | 5 corruption types, three times (ImageNet-C); 5 of 19 (CIFAR-10-C); or severity 4 | source 1, Tables 4 to 7, Figure 4 |
| Severity in the tables | 5 | source 1 |
| Settings of the candidate methods | those of their original papers | source 1, Appendix C |
| Models | ViT-Base; ResNet-18 | source 1, Section 3 |
| Number of runs behind each standard deviation | **not given** | - |
| Forest seeds used as a check | five | source 2, Appendix B.1 |
| Fifth feature, as defined in its own paper | `Avg_c abs(cos(mu_c, mu_G^OOD))`, plain means | source 4, Eq. 5 |

## 4. What the publications leave open

1. **The formula of every geometry feature.** For NC1 there are two published descriptions that do not agree. For
   NC2 the appendix gives two statements and source 3 measures three quantities; which one is "the" feature is not
   said. For NC3: squared or not, and which classes enter. For NC4: agreement or mismatch (Figure 1(b) suggests
   agreement). For NC5: which data give the class means and which the "out-of-distribution" mean.
2. **Which data give the class means and the global mean.** The appendix says training data. The main text says
   target data with pseudo-labels. Whether any statistic of the source training data is used is not said.
3. **What happens when a class has no pseudo-labeled sample**, or one sample. Not addressed.
4. **On how many samples the features are computed**: the whole target set, the first batch, or something else.
5. **What one training example of a forest is.** A domain, a domain and severity, or one run with its own sample
   subset and order. The tables show standard deviations over runs, and the figures show many more points than
   domains, so it is probably one run **(assumed)**. The number of runs is not given.
6. **The forests:** all settings; whether one forest serves all methods (with the method as an input), one forest
   per method, or one forest with several outputs; how `theta` and `rho` differ.
7. **Whether entropy and geometry are ever used together.**
8. **Whether "no adaptation" is a candidate.**
9. **The mode of the source model on target data** for networks with batch normalization (stored statistics or
   batch statistics).
10. **How the ResNet-18 for CIFAR-10-C was trained**, and its clean accuracy.
11. **Any code.**

## 5. Use on our grid (our proposal; to be fixed in PLAN.md before any cell is computed)

Nothing in this section comes from a source unless the source is named. The facts about our grid were checked in
the code of the earlier run (`published_baselines_cifar10c/colab/run_baselines.py`) and in the generator.

### 5.1 Facts of the grid that matter here

- A condition is: corruption type, severity, batch regime, stream composition, strength, repeat. For each stream
  seed, each condition draws its own stream and its own evaluation pool. The three adapters of a condition use the
  same stream and the same pool. That makes 432 x 5 = 2,160 draws and 6,480 cells.
- The stream is four batches of 200, 16 or 8 images: 800, 64 or 32 images. It has mixed classes, or 85% of one
  class, or one class only. The last two are drawn with replacement, so they contain repeated images.
- The pool is 2,000 other images of the same type and severity, 200 per class.
- Strength is the number of steps and the learning rate (10 steps at 0.001, or 50 steps at 0.0025).
- The gate's 11 features are computed on the pool. Three come from the frozen model alone (`pre_entropy`,
  `pre_conf`, `pre_pbal`). The others need the adapted model. So the gate looks at the candidate after it has run.
  MORPHEUS does not.
- The model is torchvision's ResNet-18 with a 3x3 first convolution and no max-pooling. The embedding is the input
  of the last layer `fc`: 512 numbers per image, after global average pooling.

Three consequences:
1. **Frozen features are the same for the three adapters of a condition, and they cannot see the strength.** In
   source 1 a candidate is a method with fixed settings. So a candidate here is an adapter at one strength (six
   candidates), plus "keep the frozen model".
2. **On the pool, frozen features depend only on type, severity and the draw.** They cannot see the batch regime or
   the composition of the stream, which drive the benefit in this grid. On the stream they can see the composition.
3. **In source 1 the target data are adapted on and scored on. In our grid these are two sets.** The method's
   "target data" therefore maps to the stream, to the pool, or to both.

### 5.2 Which inputs our run can compute

| Input of MORPHEUS | Stream of a cell (32, 64 or 800 images) | Pool of a cell (2,000 images) | How |
|---|---|---|---|
| Class probabilities of the frozen model | yes | yes (already computed in the earlier run) | forward pass in evaluation mode |
| Embedding in front of the classifier | yes | yes | a hook on the input of `fc`; the model is not changed |
| Pseudo-labels | yes | yes | largest logit |
| Weights of the classifier | yes | yes | `fc.weight`, `fc.bias` of the checkpoint |
| Class means of clean source data (only for one reading of NC5) | once per run | once per run | forward pass over clean CIFAR-10 images with their labels |
| Labeled past shifts for the forests | the other cells, with `a0` and `a_adapted` | same | the folds of the earlier analysis |

All inputs can be computed. One extra forward pass of the frozen model over the stream is needed (the earlier run
keeps no output of the frozen model on the stream). The pool pass exists already.

The entropy of the frozen model on the pool is already in every saved record: it is the gate's feature
`pre_entropy` (with 1e-9 added inside the logarithm). An entropy-only variant on the pool therefore needs no new run.

### 5.3 Proposed feature definitions ("MORPHEUS-style"; all assumed)

For one set `S` of `N` images (the stream, or the pool), with the frozen model in evaluation mode:
`z_i` logits, `p_i = softmax(z_i)`, pseudo-label `c(i) = argmax z_i`, embedding `h_i` (512 numbers), `W` (10 x 512)
and `b` the last layer. `n_c` is the number of images with pseudo-label `c`. `P` is the set of classes with
`n_c >= 1`, and `k` their number. `mu_c` is the mean of `h_i` over the images with pseudo-label `c`. `mu_G` is the
mean of `h_i` over all images of `S`. `M` has the columns `mu_c - mu_G` for `c` in `P`. `W_P` has the rows of `W` for
`c` in `P`. All sums in float64.

| Name | Formula | Follows |
|---|---|---|
| ENT | `mean_i ( - sum_j p_ij ln p_ij )`, with `0 ln 0 = 0` | source 1, Section 2 |
| NC1-appendix | `trace(Sigma_W * pinv(Sigma_B)) / k`, with `Sigma_W = (1/N) sum_i (h_i - mu_c(i))(h_i - mu_c(i))^T` and `Sigma_B = (1/k) M M^T` | source 1, appendix; scalar form of sources 3 and 4 |
| NC1-text | `mean_i norm_1(h_i)` (sum of absolute values; not centred; not divided by 512) | source 1, main text |
| NC2a | `std_c( norm_2(mu_c - mu_G) ) / mean_c( norm_2(mu_c - mu_G) )` over `c` in `P`; standard deviation with divisor `k` | source 1, appendix, first NC2 line; scalar form of source 3 |
| NC2b | mean over pairs `c != c'` in `P` of `abs( cos(mu_c - mu_G, mu_c' - mu_G) + 1/(k-1) )` | source 1, appendix, second NC2 line; scalar form of source 3 |
| NC3 | `norm_F( W_P^T / norm_F(W_P) - M / norm_F(M) )`, with `norm_F` the Frobenius norm | source 1, appendix (not squared) |
| NC4 | share of images whose nearest class mean, `argmin over c in P of norm_2(h_i - mu_c)`, is their pseudo-label | source 1, appendix and Figure 1(b) |
| NC5 | `mean over the 10 classes of abs( cos(m_c, mu_G) )`, where `m_c` is the mean embedding of clean source images of class `c` (true labels) and `mu_G` the mean embedding of `S`; plain means | source 4, Eq. 5, with the target set in the place of the out-of-distribution set |

Three feature sets, as in sources 1 and 2:
- **Ent:** ENT.
- **NC-appendix:** NC1-appendix, NC2a, NC2b, NC3, NC4, NC5.
- **NC-text:** the same with NC1-text in the place of NC1-appendix.

Choices in this table, and why:
- **Two numbers for NC2.** The paper counts five features, so its NC2 is one number, and we cannot know which. Giving
  both keeps whatever the authors had. The NC sets then have six numbers, not five. This is a deviation.
- **NC5 with source class means.** This is the definition of source 4, with the shifted target set as the
  "out-of-distribution" data. It needs clean source images. The other reading (class means and global mean both
  from the same target set) is also computed and stored, but not used.
- **Source data for NC5.** The CIFAR-10 training set, because sources 3 and 4 define class means on training data
  and the checkpoint was trained on it. If the training images are not in the Colab data, the clean pool of the
  stream seed (2,000 clean test images), which the earlier run already loads.
- **NC3 not squared**, as the appendix prints it. A forest splits on the order of the values, so this matters only
  for a test value that lies between two neighbouring training values.
- **Evaluation mode** for the frozen model, because that is how its accuracy `a0` is measured.

**Sets where a feature is not defined.** NC1-appendix, NC2a and NC3 need at least two pseudo-classes; NC2b needs at
least three. If a feature is not defined, it is stored as "not a number" and replaced by -1 before a forest sees it.
All defined values are zero or larger, so the forest can split such sets off. Classes with a single image are kept;
their within-class spread is zero.

**Which set.** Proposal: the primary form uses the features of the stream **and** of the pool together (2 numbers
for Ent, 12 for each NC set). Reason: in source 1 the same data are adapted on and scored on, and in our grid the
gate also sees both sets without labels. Forms with the stream only (the strict reading of "before adaptation") and
with the pool only go into the second table. Batch size and strength are **not** given to the forests as inputs in
the primary form; source 1 has no such input.

### 5.4 Proposed regressors, training cells and decision (all assumed)

- **Regressor.** `sklearn.ensemble.RandomForestRegressor` with the defaults of the library (100 trees, no depth
  limit, all features at each split, leaf size 1, bootstrap), `random_state` 0 for the primary result. The same
  analysis is repeated with seeds 1 to 4 and the spread is reported, as source 2 did with five seeds. The forests
  are fitted in the analysis on the laptop, not in Colab, so one library version applies (scikit-learn 1.9.0).
- **One forest per candidate and target.** For each adapter and strength: one forest that predicts `a_adapted`. For
  each strength: one forest that predicts `a0` (the "keep" candidate). This is what Algorithm 1 of source 1 and the
  "MultiOutput" of source 2 amount to when each output has its own forest. Checked here: in scikit-learn 1.9.0,
  `MultiOutputRegressor` around a forest with a fixed seed gives exactly the predictions of separate forests with
  that seed, and a single forest with a two-dimensional target gives different ones.
- **Training cells.** The labeled cells that the earlier analysis uses for its calibrated rules: (a) the cells of the
  other five corruption types, all analysed stream seeds; (b) the complement of the gate's score fold within the
  stream seed. Scheme (a) is the protocol of source 1 (train on some corruption types, test on others).
- **Decision for a cell**, comparable with the gate and with the rules of the earlier run: ADAPT if the predicted
  `a_adapted` of this adapter and strength is larger than the predicted `a0`; otherwise FREEZE. This is the argmax
  of source 1 over two candidates. A cell with an input that is not finite is FREEZE and is counted.
- **Also report** (cheap, and it lets a reader compare our port with Table 2 of source 1): R2, mean absolute error
  and RMSE of the predicted accuracy on the scored folds, per adapter and feature set.
- **Optional, MORPHEUS's own task:** for each condition and stream seed, choose among keep, Tent, EATA and SAR at
  the strength of the condition; report regret against the best of the four, next to "always keep" and the best
  single action. The gate is not built for this task, so this table describes MORPHEUS-style selection only.

### 5.5 What the run must compute and store

Once per condition and stream seed, for the frozen model (the three adapters share it):

1. **Feature values**, for the stream and for the pool: ENT, NC1-appendix, NC1-text, NC2a, NC2b, NC3, NC4, NC5, and
   the unused second reading of NC5. Also `N`, the ten counts `n_c`, and the number of classes with one image.
2. **Material for checking and for other readings**, per set: the ten class means and the global mean of the
   embeddings (11 x 512 numbers, float32), and the trace of `Sigma_W`. Per image: the logits, the L1 and L2 norm of
   the embedding, and the class of the nearest class mean.
3. **Once per run:** the ten class means and the global mean of the clean source embeddings, and the number of
   source images used.
4. **A check in the run:** the logits rebuilt from the stored embedding and the last layer must agree with the
   model's logits, and the accuracy from these logits must be the measured `a0`, as in the earlier run.

Sizes, for all 2,160 draws: features and counts, a few megabytes as text. Class means for two sets, about 100 MB as
float32. Pool logits, about 173 MB as float32; stream logits, about 26 MB. Full embeddings of the pool would be
about 8.8 GB as float32 and are **not** proposed; full embeddings of the stream would be about 1.3 GB as float32.
Because the full embeddings are not kept, every reading that is to be reported must be computed during the run.

Time: on the laptop's CPU the feature computation took about 0.011 s for a set of 2,000 images, after the forward
pass. It adds nothing that matters to a cell.

### 5.6 What can be answered without the new run

Only the entropy-only variant on the pool (from `pre_entropy` of the saved records). Every variant with the stream
or with embeddings needs the new run.

### 5.7 Feasibility check (done, label-free)

Script `notes/morpheus_feasibility_check.py`, log `test_out/morpheus_feasibility_check.log`. Run on the laptop's
CPU with the study's checkpoint, on 21 image sets of one corruption type (Gaussian noise): one clean pool, and for
severities 1 and 5 one pool of 2,000 and nine streams of 800, 64 and 32 images in the three compositions. The sets
were drawn for this check; they are not cells of the grid. No accuracy and no benefit was measured. One draw; not a
study.

- The hook returns 512 numbers per image, none negative. The logits rebuilt from them and the last layer differ
  from the model's logits by at most 2.1e-05.
- All features are finite on all pools and on all streams with mixed classes.
- A one-class stream of 32 images at severity 1 got one pseudo-label for all images: NC1-appendix, NC2a, NC2b and NC3
  are not defined there, and NC4 is 1 by construction. A one-class stream of 64 images got two pseudo-classes: NC2b
  is not defined.
- Of the 12 streams with 64 or 32 images, 11 have at least one pseudo-class with a single image.
- **NC1-appendix depends on the size of the set.** Mixed classes, severity 5: 0.86 on the pool, 0.90 with 800
  images, 0.47 with 64, 0.44 with 32. Severity 1: 0.62, 0.65, 0.52, 0.26.
- NC5 with source class means ranged from 0.66 to 0.84 over the 21 sets; the unused reading from 0.75 to 1.00.
- NC4 ranged from 0.76 to 1.00; on the pools 0.90 (severity 1) and 0.77 (severity 5).
- The whole check took 72 s.

## 6. Fidelity risks

1. **The features are our readings, not the authors'.** No formula is published. We carry two readings of NC1, two
   numbers for NC2, one reading of NC5 and a direction for NC4 taken from a figure. Any of them may differ from the
   authors' code.
2. **The forests use library defaults**, because no setting is published.
3. **We have no confirmation from the authors.** Source 2 says its architecture was confirmed by them. We did not
   contact anyone. Asking the authors for their feature code is possible, but it is a step for the authors of our
   paper to decide and take.
4. **Small and skewed streams.** Source 1 works with 5,000 or 6,400 samples per domain and does not report skewed
   class mixes. Our streams have 32 to 800 images, and two of three compositions are dominated by one class. Class
   means from pseudo-labels are then built on one or a few images, some features are not defined, and at least one
   feature changes with the size of the set (section 5.7). A forest can use that to tell the batch regimes apart.
   This helps the rule; it is not something the paper describes.
5. **NC4 is optimistic on small sets**, because each image is part of its own class mean.
6. **The target differs.** Source 1 predicts the accuracy on the samples that were adapted on. We predict the
   accuracy on a separate pool, after a fixed number of passes over four batches.
7. **The candidates differ.** Source 1 ranks four or nine methods and does not say that "no adaptation" can be
   chosen. We decide between one adapter and the frozen model. Predicting `a0` with a forest is our addition
   (source 2 also has a "keep" action).
8. **The model is far from neural collapse.** Neural collapse is defined for the end of training. This checkpoint
   has a clean accuracy of 0.874. The numbers can still be computed, and source 1 also uses them on shifted data,
   but their meaning is looser.
9. **The method cannot see what the candidate did.** It cannot see the strength, and on the pool it cannot see the
   batch regime or the composition. This is how the method is designed. It is not a fault of the port, and the text
   must say so.
10. **More labeled cells in scheme (a) than the gate has**, as for the calibrated rules of the earlier run.
11. **Random forests are random.** One seed is fixed for the primary result and four more are reported.
12. **Open points inside source 1** (section 1, points 1 to 6) mean that even the authors' own description is not
    consistent, so "as in the paper" has no single meaning.
13. **Sources 2 to 5 were read through a reader**, not as raw text. A detail may have been missed. The statements
    "source 2 does not say" rest on three passes with different questions.

**What a "MORPHEUS-style" row shows.** How well a rule decides on our grid when it uses the published kind of
evidence (entropy, or neural-collapse geometry of the frozen model), the published kind of regressor (random
forests trained on labeled past shifts) and the published selection rule (highest predicted accuracy), under the
same folds as the gate.

**What it does not show.** The performance of the authors' implementation. The performance of MORPHEUS on its own
benchmarks. That our features are theirs. The row must be called "MORPHEUS-style (our implementation)" wherever it
is reported, with a pointer to the deviations.
