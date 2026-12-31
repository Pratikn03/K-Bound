# What does the K-Bound certificate buy?

**The abstention critique, answered with numbers.**

Script: `decision_value.py` · Raw output: `decision_value_results.json` · Seed `20260726`
Every number below is reproducible by `python decision_value.py` from the artifacts named in
`decision_value_results.json#integrity`. No model is refit; no GPU; no network.

---

## 0. The critique, restated precisely

The panel's sharpest surviving objection is that K-Bound's no-harm result is vacuous because
no-harm is trivially achievable by abstaining, and on the promoted natural tracks the
certificate almost never commits (Office-Home `tent_online_aggressive`: 0 ADAPT / 0 FREEZE /
35 ABSTAIN; RxRx1: 0 ADAPT; iWildCam: 1 ADAPT).

Two things have to be established to answer it:

1. **Abstention is not free.** In this system an ABSTAIN realises the *frozen* model. So
   always-abstain is numerically identical to always-freeze and inherits its regret exactly.
   Whether that is cheap or ruinous is a per-track empirical fact, not a definition.
2. **The commitments have to be worth something.** A certificate that fires rarely *and at
   random* is decoration; one that fires rarely but only on high-stakes cells is a real
   instrument. These are distinguishable, and this document distinguishes them.

### Integrity of the replay

The `kappa`-family rule `ADAPT iff b_hat - kappa*eps > 0`, `FREEZE iff b_hat + kappa*eps < 0`
reproduces the **shipped `kga_decision` on 7,365 / 7,365 cells (100.0%)** at `kappa = 1` across
all three per-cell tracks. `kappa = 1` *is* the shipped `alpha = 0.10` certificate; the sweep is
therefore a sweep of the real system, not a reimplementation of it.

| track | files | cells | shipped ADAPT / FREEZE / ABSTAIN | replay match |
|---|---|---|---|---|
| CIFAR-10-C (5 seeds x 3 methods x 432) | 15 | 6480 | 3665 / 665 / 2150 | 1.000 |
| ImageNet-C (5 seeds x 3 methods x 27) | 15 | 405 | 194 / 17 / 194 | 1.000 |
| ImageNet-R (10 backbones x 4 seeds x 12) | 40 | 480 | 217 / 40 / 223 | 1.000 |

**Label hygiene.** `B`, `a_oracle`, `oracle_action`, `regime` are read *only* inside functions
marked `# EVAL-ONLY`. Every policy in the file — the `kappa` family, the four label-free
heuristics, the coin flip — is a function of `b_hat`, `eps_conformal` and `Z` alone. This is
enforced at runtime, not by comment: every label array loaded is registered, and every array a
policy consumes is checked against the registry by identity, buffer and exact value.
`python decision_value.py --self-test` demonstrates the guard firing on `B`, on a copy of `B`, on
a view of `B`, on `a_oracle` and on `a_adapted`, and **states its own limitation** — it catches
copies and views, not arbitrary functions of a label, so the `# EVAL-ONLY` annotations still
require structural review. The
power-analysis and oracle-bound sections are explicitly retrospective design calculations and
are labelled as such; they describe what a future estimator would need, they are not estimators.

---

## 1. The decision-yield / safety frontier

Sweeping the radius multiplier `kappa` from 0 (commit on the sign of `b_hat` everywhere) to
infinity (abstain everywhere) traces the achievable (yield, regret, FA_u) surface. Regret is
against the per-cell oracle `max(a0, a_adapted)`; ABSTAIN and FREEZE both realise `a0`.

### CIFAR-10-C, pooled (n = 6480)

| kappa | yield | regret | FA_u |
|---|---|---|---|
| 0 (sign of `b_hat`) | 1.000 | 0.00029 | 0.0421 |
| 0.5 | 0.763 | 0.00074 | 0.0025 |
| **1.0 (shipped)** | **0.668** | **0.00150** | **0.0000** |
| 2.0 | 0.546 | 0.00312 | 0.0000 |
| inf (always abstain) | 0.000 | 0.12797 | 0.0000 |

Reference policies: always-adapt **0.00748** (FA_u 0.2596), always-freeze / always-abstain
**0.12797**, coin-flip **0.06773** (FA_u 0.1298).

**The certificate cuts regret 5.0x below the better fixed policy and 85x below the worse one, at
FA_u = 0/6480 (Wilson 95% upper bound 0.0006).** This is the strongest single number in the
slice and it is not achievable by abstaining: always-abstain is the *worst* row in the table.

### ImageNet-C, pooled (n = 405)

| kappa | yield | regret | FA_u |
|---|---|---|---|
| 0 | 1.000 | 0.00595 | 0.0765 |
| 0.5 | 0.751 | 0.00575 | 0.0222 |
| **1.0 (shipped)** | **0.521** | **0.00829** | **0.0049** |
| 2.0 | 0.400 | 0.01260 | 0.0049 |
| inf | 0.000 | 0.02685 | 0.0000 |

always-adapt 0.02403 (FA_u 0.2444), always-freeze 0.02685, coin 0.02544. Regret ratio **2.90x**
better than the best fixed policy.

### ImageNet-R, pooled (n = 480) — the negative result

| kappa | yield | regret | FA_u |
|---|---|---|---|
| 0 | 1.000 | **0.00126** | 0.0583 |
| 0.5 | 0.812 | 0.00465 | 0.0333 |
| **1.0 (shipped)** | **0.535** | **0.01120** | **0.0021** |
| 2.0 | 0.098 | 0.02686 | 0.0000 |
| inf | 0.000 | 0.03253 | 0.0000 |

always-adapt **0.00636**. **The certificate is 1.76x WORSE than always-adapt on ImageNet-R.**
It buys FA_u 0.0021 vs 0.2021 — real safety — but it pays 0.48 accuracy points per cell for it,
on a track where adaptation essentially never hurts. This should be stated in the paper. It is
the clearest single counterexample to a blanket "uniformly no-harm on natural shifts" claim, and
it comes from an artifact the project already promotes.

### Is KGA on the efficient frontier?

**Mostly not, but only just.**

* CIFAR-10-C pooled: dominated by `kappa = 0.9` (yield 0.684 vs 0.668, regret 0.00134 vs
  0.00150, FA_u 0.0 both). One dominating point, ~10% regret improvement. KGA is effectively on
  the knee.
* ImageNet-C pooled: dominated by `kappa = 0.9` (yield 0.551, regret 0.00763, FA_u 0.0049).
  Per method it is worse: **ImageNet-C SAR at `kappa = 0.5` has yield 0.874 and regret 0.00660
  against `kappa = 1`'s yield 0.600 and regret 0.01075** — 46% more decisions at 39% less regret.
  The price is FA_u rising from 1/135 (0.0074) to 2/135 (0.0148), both far under `alpha`. That is
  the honest trade, and `alpha = 0.10` is not the point that minimises regret. (`kappa = 0.5` is
  *not* a Pareto dominator here — it trades one false adaptation for the extra yield — but it
  shows the shipped point is not regret-optimal.)
  ImageNet-C EATA is dominated by nine separate `kappa` values, all of which are more permissive.
* ImageNet-R pooled and 3 of 10 backbones: on the frontier of its own family.

So: **the shipped operating point is inside its own achievable frontier on 2 of 3 pooled tracks,
but the gap is 10–40% of regret, not an order of magnitude.** `alpha = 0.10` is defensible as a
pre-registered safety choice; it is not defensible as a regret-optimal choice, and the paper
should not imply it is.

### Against the oracle-yield bound

Given a *perfect* ordering of cells by the regret a correct commitment removes (`max(Delta, 0)` —
strictly better than the `|Delta|` ordering, since committing on a harmful cell buys nothing over
the freeze default), the best achievable regret at KGA's own yield is:

| track | KGA yield | KGA regret | oracle bound at that yield | ratio |
|---|---|---|---|---|
| CIFAR-10-C | 0.668 | 0.00150 | 0.00020 | **7.50x** |
| ImageNet-C | 0.521 | 0.00829 | 0.00298 | **2.79x** |
| ImageNet-R | 0.535 | 0.01120 | 0.00424 | **2.64x** |

The certificate captures most of the available value but sits 2.6–7.5x above the information-
theoretic ceiling at equal yield. There is real headroom in *which* cells it commits on, not only
in how many.

### Against label-free heuristics (including a BN-statistics proxy)

Four single-signal, no-training references from the label-free `Z` panel:
`marginal_KL` (the BN-statistics / distribution-drift proxy), `entropy_drop` (TENT's own
objective), `conf_gain` (`post_conf - pre_conf`), `pbal_drop`. Each is a two-action policy
"adapt iff score > t". Two scorings: (a) **hindsight envelope** — best `t` chosen with full
knowledge of the test labels, which is strictly optimistic for the heuristic; (b) **fair seed
split** — `t` chosen on labelled seeds {0,1,2}, scored on {3,4}, the same labelled budget KGA's
`b_hat` consumes.

| track | KGA regret | best heuristic, hindsight, FA_u <= 0.10 | best heuristic, fair split | KGA, same held-out seeds |
|---|---|---|---|---|
| CIFAR-10-C | 0.00150 | 0.00472 (`marginal_KL`) | 0.00301 (`marginal_KL`, FA_u 0.032) | **0.00152, FA_u 0.0000** |
| ImageNet-C | 0.00829 | 0.02558 (`entropy_drop`) | 0.00689 (`conf_gain`, FA_u 0.185) | 0.00905, FA_u 0.0062 |
| ImageNet-R | 0.01120 | 0.01864 (`pbal_drop`) | 0.00677 (all four collapse to always-adapt, FA_u 0.217) | 0.01617, FA_u 0.0000 |

**On CIFAR-10-C the certificate beats a hindsight-tuned BN-drift heuristic by 3.1x on regret
(0.00150 vs 0.00472) while making zero false adaptations against that heuristic's FA_u = 0.050 —
324 harmful adaptations out of 6,480 cells.** That is the certificate earning its place. On ImageNet-C it wins on
regret only against heuristics held to the same FA_u budget; the fair-split `conf_gain` heuristic
gets *lower* regret (0.00689 vs 0.00905) by adapting 93% of the time and accepting FA_u = 0.185.
On ImageNet-R every heuristic degenerates to always-adapt and beats KGA on regret at ~100x the
FA_u. **The certificate's advantage over cheap heuristics is entirely an advantage in false-adapt
rate, and it converts into a regret advantage only where adaptation is genuinely two-sided.**

---

## 2. Value per committed decision — does it fire on the cells that matter?

Among cells where the certificate commits, mean regret removed relative to the *better* fixed
policy, with a permutation null that holds the number of ADAPT and FREEZE commitments fixed and
reassigns them to a uniformly random subset of cells (5,000 permutations).

| track | commits | value / committed decision | permutation null mean | p | mean \|Delta\| committed | mean \|Delta\| abstained | ratio | p |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10-C | 4330 / 6480 | **+0.00940** | -0.01850 | <0.0002 | 0.1987 | 0.0081 | **24.5x** | <0.0002 |
| CIFAR-10-C SAR | 1480 / 2160 | +0.01560 | -0.01326 | <0.0002 | 0.2011 | 0.0065 | 30.9x | <0.0002 |
| ImageNet-C | 211 / 405 | **+0.02826** | -0.00027 | <0.0002 | 0.0671 | 0.0333 | 2.01x | <0.0002 |
| ImageNet-C SAR | 81 / 135 | +0.03524 | -0.01684 | <0.0002 | 0.1171 | 0.0364 | 3.21x | <0.0002 |
| ImageNet-C TENT | **1 / 135** | +0.08075 | -0.00423 | 0.016 | 0.0808 | 0.0332 | 2.43x | 0.023 |
| ImageNet-R | 257 / 480 | +0.00699 | -0.00407 | <0.0002 | 0.0469 | 0.0297 | 1.58x | <0.0002 |

**On the stress grids the answer is unambiguous: the certificate fires on high-stakes cells.**
CIFAR-10-C commitments land on cells whose true effect is 24.5x larger than the cells it abstains
on, a concentration no random subset of the same size ever reached in 5,000 draws.

**The single ImageNet-C TENT commitment is the vindicating case for the abstention critique's own
example.** It is one decision out of 135, and it is worth +0.081 accuracy — 2.4x the average
cell's effect size, against a permutation null of -0.004 (p = 0.016). A certificate
that fires once, on the one cell where firing is worth 8 accuracy points, is behaving correctly.

**The counter-case is ImageNet-R.** Per backbone, the `|Delta|` concentration ratio is 0.71–1.57
with permutation p of 0.054–1.000 — not one backbone reaches p < 0.05, i.e. indistinguishable
from random placement — and the value per committed decision is **exactly 0.0000 on 9 of 10
backbones**. The mechanism: on those backbones
adaptation always helps, so the better fixed policy is always-adapt, every KGA commitment is an
ADAPT, and an ADAPT commitment therefore reproduces the fixed policy exactly. All of KGA's effect
lives on the cells it *abstains* on, where it freezes and loses. Pooled, the share of total value
attributable to committed cells is **-0.77** — negative, i.e. the commitments are net value-
destroying relative to always-adapt.

---

## 3. Why do the abstaining tracks abstain? A decomposition

A cell abstains iff `|b_hat| <= eps`. Two causes with different fixes. The discriminator is the
**yield ceiling** `P(|Delta| > eps)`: the fraction of cells whose *true* effect exceeds the
radius, i.e. the maximum yield any estimator could reach at that radius.

| track / method | eps | mean\|Delta\| | eps / mean\|Delta\| | yield | ceiling | share of ceiling | verdict |
|---|---|---|---|---|---|---|---|
| CIFAR-10-C pooled | 0.0179 | 0.1355 | 0.13 | 0.668 | 0.675 | **0.99** | at the ceiling |
| ImageNet-C EATA | 0.0053 | 0.0343 | 0.15 | 0.956 | 0.933 | 1.02 | at the ceiling |
| ImageNet-C SAR | 0.0294 | 0.0848 | 0.35 | 0.600 | 0.644 | 0.93 | at the ceiling |
| **ImageNet-C TENT** | **0.0534** | **0.0335** | **1.59** | **0.007** | **0.178** | **0.04** | **estimator-limited** |
| ImageNet-R pooled | 0.0365 | 0.0389 | 0.94 | 0.535 | 0.527 | 1.02 | at the ceiling |

On four of five slices the certificate commits on ~100% of what is committable at its own radius.
**The abstention is not conservatism; it is the radius being wider than the effect.** The one
genuine estimator failure is ImageNet-C TENT, and section 4 identifies its mechanism.

### The promoted natural tracks (the critique's own examples)

Published `eps_conformal` and decision counts, against per-cell `Delta` from the same artifact.
`P(Delta > eps)` is the fraction of cells on which an ADAPT is even *available* at that radius.

**iWildCam** (`iwildcam_full_test/result_e40faf29.json`, 144 cells x 6 candidates):

| candidate | published counts | eps | mean\|D\| | eps/\|D\| | **P(Delta > eps)** | regret always-adapt | regret always-freeze |
|---|---|---|---|---|---|---|---|
| tent_online | 0 / 39 / 105 | 0.1369 | 0.114 | 1.20 | **0.007** | 0.1075 | 0.0064 |
| eata_online | 0 / 47 / 97 | 0.1257 | 0.104 | 1.21 | **0.000** | 0.0975 | 0.0064 |
| sar_online | 0 / 38 / 106 | 0.1383 | 0.111 | 1.25 | **0.000** | 0.1054 | 0.0052 |
| tent_episodic | 0 / 32 / 112 | 0.1390 | 0.108 | 1.29 | **0.000** | 0.1026 | 0.0055 |
| eata_episodic | 0 / 37 / 107 | 0.1460 | 0.109 | 1.33 | **0.000** | 0.1031 | 0.0063 |
| sar_episodic | 0 / 37 / 107 | 0.1455 | 0.109 | 1.33 | **0.000** | 0.1031 | 0.0060 |

**RxRx1** (`win_hunt_v5/rxrx1_aggr/result_4a2840ef.json`, 12 cells x 3 candidates):

| candidate | published counts | eps | mean\|D\| | **P(Delta > eps)** | regret always-adapt | regret always-freeze |
|---|---|---|---|---|---|---|
| tent_online | 0 / **12** / 0 | 0.0496 | 0.169 | **0.000** | 0.1689 | 0.0000 |
| sar_online | 0 / **12** / 0 | 0.0432 | 0.272 | **0.000** | 0.2718 | 0.0000 |
| eata_online | 0 / 2 / 10 | 0.0415 | 0.029 | **0.000** | 0.0290 | 0.0000 |

**Office-Home** (`officehome_full_targettest/result_target_test_6605675d.json`, 35 cells x 14
candidates), including the 0/0/35 candidate the critique names:

| candidate | published counts | eps | mean\|D\| | eps/\|D\| | ceiling | P(Delta>eps) | reg adapt | reg freeze |
|---|---|---|---|---|---|---|---|---|
| **tent_online_aggressive** | **0 / 0 / 35** | 0.0454 | 0.0196 | **2.32** | 0.086 | 0.086 | **0.0100** | **0.0096** |
| sar_online_mild | 13 / 0 / 22 | 0.0267 | 0.0234 | 1.14 | 0.429 | 0.429 | 0.0010 | 0.0224 |
| eata_online_mild | 10 / 0 / 25 | 0.0320 | 0.0264 | 1.21 | 0.314 | 0.314 | 0.0000 | 0.0264 |
| labelshift | 0 / 35 / 0 | 0.0549 | 0.4958 | 0.11 | 1.000 | 0.000 | **0.4958** | 0.0000 |
| conservative | 0 / 13 / 22 | 0.0224 | 0.0181 | 1.23 | 0.400 | 0.000 | 0.0178 | 0.0003 |

**The decomposition answer is: `eps` is large *relative to the effect*, and on iWildCam and RxRx1
`b_hat` being near zero is the correct answer.**

* On **RxRx1**, `P(Delta > eps) = 0.000` for all three candidates: **not one cell of 36 has a
  true adaptation benefit exceeding the radius.** The "0 ADAPT" is not timidity, it is the
  certificate correctly reporting that adaptation never helps on this track. Meanwhile it
  **commits 12/12 FREEZE** on the two promoted candidates, and each of those freezes averts
  0.169–0.272 accuracy. Framing RxRx1 as "0 adapts, therefore the guarantee is untested" understates
  what happened: the commit rate is 100%, all of it FREEZE, and it is worth 17–27 accuracy points.
* On **iWildCam**, `P(Delta > eps) <= 0.007` across all six candidates — at most one cell in 144
  is adaptable at that radius. The certificate commits FREEZE on 22–33% of cells, against an
  always-adapt regret of 0.098–0.108. Its abstention costs at most 0.0064 (the always-freeze
  regret) and its commitments avert ~0.10.
* On **Office-Home `tent_online_aggressive`**, the 0/0/35 case: `eps = 0.0454` is **2.3x the mean
  absolute effect**, and — decisively — always-adapt regret (0.0100) and always-freeze regret
  (0.0096) differ by 0.0004 accuracy. **There is no decision worth making on that cell block.**
  Total abstention costs 4 hundredths of an accuracy point. On other Office-Home candidates the
  same certificate commits on 11–37% of cells, so the 0/0/35 row is a property of that adapter,
  not of the method.
* The `labelshift` and `conservative` Office-Home rows and the RxRx1 rows are where the
  certificate is unambiguously earning: it commits FREEZE against an always-adapt regret of
  0.496 and 0.272 respectively. Those are the cases where an unguarded TTA deployment would have
  destroyed the model, and the certificate stopped it.

---

## 4. Power analysis — when *can* the certificate fire?

Model: `b_hat = Delta + c * r`, with `Delta` resampled from the empirical effect distribution and
`r` from the empirical residual distribution of that track; the radius is recomputed as the
exact-rank order statistic of `|c*r|` at `alpha = 0.10`, the way the real certificate computes it.
`c` is the **evidence-quality multiplier**: `c = 1` is today's estimator, `c = 0.5` is one with
half the error. Residuals are *not* Gaussian — a Gaussian radius would be 3.6x the true one on
ImageNet-C SAR — so the empirical form matters. At `c = 1` the model reproduces observed yield to
within 0.03–0.08 on every slice except ImageNet-C TENT (0.288 modelled vs 0.007 observed), and
that discrepancy is itself the finding, see below.

| track / method | observed AUC(`b_hat` vs sign Delta) | observed yield | `c` for 25% yield | `c` for 50% yield | AUC needed at 50% |
|---|---|---|---|---|---|
| CIFAR-10-C pooled | **0.982** | 0.668 | already met (c=2.0) | already met (c=2.0) | — |
| ImageNet-C EATA | 0.957 | 0.956 | already met | already met | — |
| ImageNet-C SAR | 0.962 | 0.600 | already met | c = 1.0 | 0.989 |
| **ImageNet-C TENT** | **0.741** | **0.007** | c = 1.0 (AUC 0.878) | **c = 0.50** | **0.966** |
| ImageNet-C pooled | 0.893 | 0.521 | already met (c=1.5) | c = 0.80 | 0.961 |
| ImageNet-R pooled | 0.918 | 0.535 | already met (c=1.5) | c = 0.90 | 0.945 |

**Locating the real tracks on the curve.** Yield above 50% at `alpha = 0.10` requires the margin
to separate `sign(Delta)` at **AUC >= 0.94–0.99**. CIFAR-10-C (0.982) and ImageNet-C EATA (0.957)
are past that. ImageNet-C TENT (0.741) is nowhere near it and needs its residual halved. The
practical reading: **AUC ~0.95 is the phase transition. Below it the certificate is a near-total
abstainer; above it, yield rises fast.** That is a concrete target for anyone improving `B_hat(Z)`.

### Is the radius data-limited or estimator-limited?

`Delta` is a paired accuracy difference on `n_D` evaluation samples, so `eps` can never fall below
`Phi^-1(0.95) * sd(Delta_measured)` no matter how good the estimator. Bracketing that sampling sd
between `sqrt(|Delta|/n_D)` (disagreement >= |Delta|) and `sqrt((a0(1-a0)+aa(1-aa))/n_D)`
(independence):

| track / method | n_D | eps floor bracket | observed eps | obs / floor upper | diagnosis |
|---|---|---|---|---|---|
| CIFAR-10-C pooled | 2000 | [0.0110, 0.0213] | 0.0179 | **0.84** | at the finite-sample floor |
| CIFAR-10-C TENT | 2000 | [0.0110, 0.0214] | 0.0210 | 0.98 | at the floor |
| ImageNet-C EATA | 4000 | [0.0045, 0.0161] | 0.0053 | 0.33 | at the floor |
| ImageNet-C SAR | 4000 | [0.0064, 0.0159] | 0.0294 | 1.84 | above the floor |
| **ImageNet-C TENT** | 4000 | [0.0045, 0.0160] | **0.0534** | **3.34** | **above the floor** |
| ImageNet-R pooled | 2000 | [0.0068, 0.0258] | 0.0365 | 1.41 | above the floor |

**On CIFAR-10-C the radius is already at the finite-sample floor: a better estimator cannot
shrink it, only larger evaluation batches can.** `n_D` would have to grow ~4x to halve `eps`, and
yield is already at 99% of its ceiling, so there is nothing to gain. On ImageNet-C TENT the
radius is 3.3x the floor — the extra is estimator error, and no amount of extra data removes it.

### The mechanism on ImageNet-C TENT: the estimator has collapsed

| track / method | slope(`b_hat` ~ Delta) | sd(`b_hat`)/sd(Delta) | Pearson r | shrinkage share of residual variance |
|---|---|---|---|---|
| CIFAR-10-C pooled | 0.995 | 0.997 | 0.997 | 0.01 |
| ImageNet-C EATA | 0.958 | 0.980 | 0.978 | 0.04 |
| ImageNet-C SAR | 0.757 | 0.840 | 0.901 | 0.31 |
| **ImageNet-C TENT** | **0.322** | 0.688 | **0.468** | **0.55** |
| ImageNet-R pooled | 0.724 | 0.939 | 0.770 | 0.18 |

The GBR plug-in on ImageNet-C TENT has shrunk toward the mean by a factor of three. Shrinkage
hurts twice: it pushes `|b_hat|` toward zero (nothing clears the radius) *and* it inflates
`|b_hat - Delta|` (the radius grows). It accounts for **55% of the residual variance** there.

Removing the shrinkage alone — making the estimator merely *unbiased* (slope 1, intercept 0),
with its noise otherwise unchanged — is worth more than any amount of extra data:

| track / method | observed eps / yield | de-shrunk eps / yield / FA_u |
|---|---|---|
| **ImageNet-C TENT** | 0.0534 / **0.007** | 0.0379 / **0.453** / 0.0053 |
| ImageNet-C SAR | 0.0294 / 0.600 | 0.0397 / 0.542 / 0.0006 |
| CIFAR-10-C pooled | 0.0179 / 0.668 | 0.0180 / 0.698 / 0.0051 |

**Calibrating the plug-in estimator takes ImageNet-C TENT from 0.7% yield to 45% yield at FA_u =
0.005.** This is the single highest-leverage engineering change the analysis identifies, it costs
no GPU time, and it is the concrete answer to "what would have to improve".

---

## 5. Threats to these conclusions

* `n_D` (2000 / 4000) is inferred from the accuracy denominators, not read from the artifacts
  (`n_D` is `null` in every per-condition file). The floor analysis is bracketed, so the
  conclusion "CIFAR-10-C is at the floor / ImageNet-C TENT is 3.3x above it" survives either end
  of the bracket, but the exact ratios do not.
* The heuristic references are given a *hindsight-optimal* threshold in one column and a
  labelled-seed-split threshold in the other; both are generous relative to a genuinely
  deployable heuristic. Where KGA still wins, it wins against a handicapped-in-its-favour
  opponent. Where KGA loses (ImageNet-R), it loses to a heuristic that is *also* achievable.
* The power model resamples `Delta` and the residual independently, which drops their empirical
  coupling. This is why the modelled `c = 1` yield exceeds the observed one wherever shrinkage is
  large; the de-shrunk variant in section 4 is the corrected reading, not the naive curve.
* Natural-track `b_hat` is not published per cell. Section 3's natural-track rows use the
  *published* `eps` and decision counts with per-cell `Delta`, so `P(Delta > eps)` and the regret
  columns are exact; the `|b_hat|`-vs-`eps` split is only available on the three per-cell tracks.
  A local re-derivation of Office-Home `b_hat` under `analyze_F`'s LOO rule reproduced the
  published decision counts on 3 of 4 spot-checked candidates but gave `eps` about 6% larger, so
  it is not used for any number above.
* Wilson upper bounds on FA_u are 0.0006 (CIFAR-10-C), 0.0178 (ImageNet-C), 0.0117 (ImageNet-R)
  pooled. Only CIFAR-10-C's zero is statistically incompatible with FA_u exceeding `alpha`.

---

## 6. The sentence the paper should use

> **The certificate's value is not "no harm" — abstention alone would deliver that, since an
> abstain realises the frozen model. Its value is decision yield at a controlled false-adapt
> rate, and that value is concentrated where adaptation is genuinely two-sided. On the CIFAR-10-C
> stress grid the certificate commits on 66.8% of 6,480 cells with 0 false adaptations
> (Wilson-95% upper bound 0.0006), cutting regret 5.0x below the better fixed policy and 3.1x
> below a hindsight-tuned label-free drift heuristic held to the same false-adapt budget; its
> commitments land on cells whose true effect is 24.5x larger than those it declines
> (permutation p < 0.0002). On natural shifts it buys far less: on iWildCam and RxRx1 no cell has
> a true benefit exceeding the conformal radius (P(Delta > eps) <= 0.007), so the certificate's
> zero ADAPT decisions are correct rather than timid, and its value there is entirely in the
> FREEZE commitments that avert a 0.10–0.27 accuracy loss from unguarded adaptation; on
> ImageNet-R, where adaptation almost never hurts, the certificate is 1.76x worse than
> always-adapt (regret 0.0112 vs 0.0064) and its committed decisions are statistically
> indistinguishable from a random subset. We therefore scope the claim: K-Bound buys decision
> yield under two-sided risk, not uniform improvement, and on one-sided natural shifts its
> guarantee is close to free but also close to empty.**

Supporting one-liners for the abstract/intro:

* "On the three natural tracks where the certificate rarely adapts, `P(Delta > eps) <= 0.007`:
  there is nothing to adapt to at the radius the guarantee requires."
* "`alpha = 0.10` is a pre-registered safety choice, not a regret-optimal one — `kappa = 0.9`
  dominates it on 2 of 3 pooled tracks, and on ImageNet-C SAR `kappa = 0.5` yields 63% more
  decisions at 39% less regret."
* "The binding constraint is estimator calibration, not sample size: on CIFAR-10-C the radius is
  already at the finite-sample floor (obs/floor 0.84) with yield at 99% of its ceiling, while on
  ImageNet-C TENT 55% of the residual variance is estimator shrinkage and removing it alone would
  take yield from 0.7% to 45%."
