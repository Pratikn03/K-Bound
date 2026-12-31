# The published estimators: formulas, sources, deviations

Code: `colab/pub_scores.py`. Tests: `colab/test_pub_scores.py`. Sources checked on 28 December 2026.

**How the sources were checked.** The formulas were read in the HTML version of each arXiv paper (ar5iv).
Public author code was read for ATC (`saurabhgarg1996/ATC_code`, commit `6f1e336`), COT (`luyuzhe111/COT`,
commit `392c0ff`) and AETTA (`taeckyung/AETTA`, commit `8a19f2d`). None of this code was run. We did not find
public author code for DoC or for the nuclear norm; those two were checked against the paper text only.

**Notation.** `p` is the N x K matrix of softmax outputs of one model on the evaluation pool. `p_src` is the
same on labelled source validation data. `conf` is the largest value of a row. `acc_src` is the accuracy on
the source validation data.

**Common to all keys.** The outputs come from the same forward passes as the measured accuracy: blocks of
512 images, evaluation mode for the frozen model, training mode for the adapted model. The softmax is computed
in float64 on the CPU from the model's logits. "Source" always means the labelled source validation data, run
through the same model in the same mode.

## Forms and temperature

| Keys | Temperature |
|---|---|
| `ac`, `doc`, `atc_mc`, `atc_ne`, `cot`, `nuc` | 1, the outputs as they are |
| `ac_ts`, `doc_ts`, `atc_mc_ts`, `atc_ne_ts`, `cot_ts`, `nuc_ts` | `T`, fitted on source validation data |
| `nuc_t04` | 0.4, fixed |
| `aetta` | 1 |

The primary form of each method, fixed before the run, is in the list `PRIMARY`: `ac`, `doc`, `atc_mc_ts`,
`atc_ne_ts`, `cot_ts`, `nuc_t04`, `aetta`.

- **What the papers do.** The ATC paper (Section 5) and the COT paper (experimental setup) calibrate every
  method with temperature scaling on source validation data. The DoC paper uses temperature scaling only in a
  separate variant of average confidence. The nuclear-norm paper (Appendix C.4) uses temperature 0.4 for all
  methods. The AETTA code uses temperature 1.
- **Applying a temperature.** `p_T = softmax(log p / T)`. This equals `softmax(logits / T)`, because `log p` and
  the logits differ by a constant in each row. Values of `p` below 2.2e-308 are raised to that number first.
- **Fitting `T`.** `T` minimizes the mean negative log-likelihood of the source labels, for each model
  separately. The function is convex in `1/T`. We find the root of its derivative with Brent's method
  (`scipy.optimize.brentq`, tolerance 1e-12). The bounds are 0.05 and 20. If the derivative has no root inside
  them, the better bound is used. The method has no random part.
- **Difference to the authors' code.** The COT code minimizes the same function over `T` with L-BFGS and without
  bounds, starting from 1. The ATC code calls a temperature-scaling class of a calibration library; we did not
  read that library.
- **The temperature 0.4.** The nuclear-norm paper does not print the softmax formula with a temperature and does
  not say whether it divides or multiplies the logits. It speaks of "a small temperature for softmax". We use the
  standard meaning, division, so 0.4 makes the outputs sharper. This reading is ours; no author code was found
  that could confirm it.
- **Accuracy.** The predicted classes, and so the source accuracy, do not change with the temperature.

**Not-finite values.** If the softmax outputs of a model on the pool or on the source data contain a value that
is not finite, every estimate of that model is NaN and no error is raised. No returned value is infinite.

## `ac`: average confidence

- **Formula:** `ac = mean(conf)`.
- **Source:** the baseline "AC" in Guillory et al., ICCV 2021, arXiv 2107.03315, Eq. (4), and in Garg et al.,
  ICLR 2022, arXiv 2201.04234, Section 5.
- **Checked:** both paper texts.
- **Deviations:** none in the formula. Garg et al. call the quantity an error estimate, but the printed
  formula is the mean confidence, which estimates accuracy. We use it as an accuracy.

## `doc`: difference of confidences

- **Formula:** `doc = acc_src - (mean(conf_src) - mean(conf))`. The value is not clipped.
- **Source:** Guillory, Shankar, Ebrahimi, Darrell, Schmidt, "Predicting with Confidence on Unseen
  Distributions", ICCV 2021, arXiv 2107.03315, Eq. (6): DoC is the source confidence minus the target
  confidence. We use the version without a regression model, which the paper calls DoC-Feat (Section 5).
- **Checked:** paper text. The paper does not print a separate formula for DoC-Feat. Garg et al. (Section 5)
  give one and name it DOC-Feat. Their sentence says that the difference is subtracted from the source error,
  but the signs in their printed formula do not lead to an error estimate: it falls when confidence falls.
  The COT code uses source error + source confidence - target confidence. This is exactly `1 - doc`. The ATC code
  uses source accuracy + target confidence - source confidence, which is `doc`.
- **Deviations:** no regression model. The paper's best variant fits a regression on calibration shifts. The
  primary form is `doc`, without temperature scaling, as in this paper.

## `atc_mc`, `atc_ne`: average thresholded confidence

- **Formula:** score `s = conf` for `atc_mc` and `s = sum_j p_j log p_j` for `atc_ne` (with 0 log 0 = 0).
  The threshold `t` is set so that the share of source points with `s < t` equals the source error. Then
  `atc = share of pool images with s >= t`.
- **Source:** Garg, Balakrishnan, Lipton, Neyshabur, Sedghi, "Leveraging Unlabeled Data to Predict
  Out-of-Distribution Performance", ICLR 2022, arXiv 2201.04234, Section 4, Eq. (1) and (2).
- **Checked:** paper text and `ATC_helper.py`. The paper estimates the error as the share with `s < t`; ours
  is one minus that. The code also uses `s >= t`.
- **Rule for the threshold:** with `m` errors among `n` source points, `t` is the `(m+1)`-th smallest source
  score. Without ties exactly `m` points lie below `t`. With ties at `t` fewer than `m` points lie below it,
  because tied points count as correct. With no errors `t` is the smallest source score. With only errors `t`
  is the next float64 number above the largest source score, so every source point lies below `t` and `t` is
  finite.
- **Deviations:** the primary forms are `atc_mc_ts` and `atc_ne_ts`, because the paper calibrates all methods.
  Their thresholds are learned on the calibrated source outputs. The authors' code searches for the threshold
  differently: without ties and with at least one error it returns the `m`-th smallest score, so `m-1` points lie
  below it. Our rule follows Eq. (1) exactly; the two differ by one source point. With no errors their code returns
  0, which is not a usable threshold for negative entropy.

## `cot`: confidence optimal transport

- **Formula:** `cot = 1 - W`. `W` is the optimal-transport cost between the N softmax vectors, each with
  weight 1/N, and one-hot labels with the class shares of the source validation data (`class_counts / n`).
  The cost of a pair is the largest absolute coordinate difference.
- **Source:** Lu, Qin, Zhai, Shen, Chen, Wang, Kolouri, Stepputtis, Campbell, Sycara, "Characterizing
  Out-of-Distribution Error via Optimal Transport", NeurIPS 2023, arXiv 2305.15640, Section 3.1. The paper
  does not number this equation.
- **Checked:** paper text and `run_estimation.py`. The code uses half the L1 distance. For a probability
  vector and a one-hot label both costs equal `1 - p_ij`, where `j` is the label, so they agree.
- **Solver:** ours, exact up to float64 rounding, and deterministic. It moves rows between classes along
  cheapest paths (successive shortest paths). It agreed with `scipy.optimize.linear_sum_assignment` on the
  expanded problem to 1e-11 on 300 random small instances (with ties and empty classes) and on five instances
  with N = 2000 and K = 10.
- **Time:** 0.003 to 0.010 s of CPU time per solve for N = 2000, K = 10, one thread, on the development
  laptop. Not measured in Colab.
- **Deviations:** the primary form is `cot_ts`, because the paper calibrates all models. The authors' code takes a
  fixed class distribution for each data set (uniform for CIFAR-10); we use the counts in the source validation
  data, which are uniform when that sample is class-balanced. The paper splits test sets above 10,000 images into
  batches; our pool is smaller, so this does not apply. The thresholded variant COTT is not computed.

## `nuc`: nuclear norm

- **Formula:** `nuc = (sum of the singular values of p) / sqrt(min(N, K) * N)`. It is a score between 0 and 1,
  not an accuracy.
- **Source:** Deng, Suh, Gould, Zheng, "Confidence and Dispersity Speak: Characterizing Prediction Matrix for
  Unsupervised Accuracy Estimation", ICML 2023 (PMLR 202:7658-7674), arXiv 2302.01094, Section 3.3 and Appendix A.
- **Checked:** paper text.
- **Deviations:** the primary form is `nuc_t04`. The paper reports stable results for temperatures from 0.2 to
  0.45 (Appendix C.4). The paper turns the score into an accuracy with a linear regression over shifted
  data sets. We do not; we compare the score of two models on the same images. The paper compares data sets
  for one model, so this is a different use.

## `aetta`: accuracy estimation with dropout disagreement

- **Formula, per block `b` of 512 images:** `PDD_b` is the share of dropout predictions that differ from the
  prediction without dropout, over 10 dropout passes. `E_b` is the entropy of the softmax output averaged over
  the block and the passes, with 1e-6 added inside the logarithm. `err_b = PDD_b * (E_b / log K)^(-3)`, clipped
  to `[0, 1 - 1/K]`.
- **Pool estimate:** `aetta = 1 - mean of err_b`, weighted by the number of images in each block. The pool of
  2,000 images gives three blocks of 512 and one of 464.
- **Dropout:** after each of the four residual stages (`layer1` to `layer4`), with rate 0.4 for 10 classes. It has
  no parameters. It is added to a deep copy of the model and is switched on only for the ten passes.
- **Source:** Lee, Chottananurak, Gong, Lee, "AETTA: Label-Free Accuracy Estimation for Test-Time Adaptation",
  CVPR 2024, arXiv 2404.01351, Section 3, Eq. (2) and (11) to (13), Algorithm 1, Appendix D.1.
- **Checked:** paper text, `learner/dnn.py` and `models/ResNet.py`. The implementation is ours and follows this
  code. The older function `_aetta_accuracy_estimate` of the generator is not used.
- **The same as the authors' code:** the dropout positions and rate, 10 passes, exponent 3, the constant 1e-6, the
  clipping. We found no mention of the clipping in the paper; it is in the code. For 100, 200 and 1,000 classes the
  module holds the code's rates 0.3, 0.3 and 0.2, which this run does not use.
- **Deliberate differences:**
  1. **Blocks and mode.** Authors: the test batch of 64 images, with `net.eval()`. Ours: blocks of 512 images in
     the mode in which the accuracy is measured. The prediction without dropout is therefore the prediction whose
     accuracy is measured. In the adapted models the batch-norm layers have no running statistics, so they use the
     statistics of the block in both modes.
  2. **No running average.** Authors: one estimate for each test batch while the model adapts, smoothed with
     weights 0.6 (old) and 0.4 (new). The paper mentions the smoothing without its weights. Ours: one fixed model on
     a fixed pool, so the block errors are averaged.
- **Small differences:** the largest entropy is `log 10` instead of the constant 2.3026. `E_b / log K` is not allowed
  to fall below 1e-6. This matters only when all outputs of a block are one class with probability one: the constant
  1e-6 then makes the entropy slightly negative, and the authors' formula would give error 0 even with
  disagreement; ours gives the upper limit `1 - 1/K` with disagreement and 0 without. Averages are taken in float64.
- **Frozen model.** It is never put in training mode by this function: a call that asks for training mode on a model
  with running statistics is refused. The original model is not changed.
- **Random numbers.** The value depends on the seed. The random state of torch is saved before the call and restored
  after it. The same seed gave the same value twice on the CPU. This was not tested on a GPU.

## Notes added after an independent review (28 December 2026, before any cell)

- **ATC, released code.** At commit `6f1e336` the script `get_acc.py` fits a temperature but does not apply it
  (the calibrated outputs are recomputed from the uncalibrated ones). The `_ts` forms here follow the paper.
- **AETTA, authors' running average.** In the authors' code the running average starts from the uncorrected
  disagreement of the first batch.
- **AETTA, use for two models.** With dropout on, the frozen model uses its stored normalization statistics and
  the adapted model the statistics of the block. On the original checkpoint, 512 clean images, replacing the
  statistics alone changed accuracy from 0.881 to 0.877 and the estimate from 0.842 to 0.895. The difference of
  two AETTA estimates therefore favours the adapted model. One draw and one dropout seed; not a full study.
- **`nuc`, native rule.** Comparing the score of two models on the same images is our heuristic use.
- **Not-finite outputs.** The runner skips its accuracy check for a model whose outputs are not finite.
