# Necessity by nearest-neighbour matching in evidence space

**Question.** `lem:nonid` is proved by a two-point construction: when `|M| < beta`, two laws
exist with matched label-free evidence and opposite-signed benefit. Does that configuration
*occur in the real deployments we logged*, or is it a worst case that measure zero of practice
ever visits?

**Answer, in one line.** It occurs. Three pairs of distinct ImageNet-C deployment laws are
statistically indistinguishable in label-free evidence — the strongest at exact re-split
p = 0.992, every one of the 9 evidence coordinates within 1.0 SE — while their adaptation
benefits are −5.3 and +3.5 accuracy points with disjoint 95% CIs and perfect rank separation
across five independent replicates each. **But** matched pairs disagree in sign far *less* often
than chance (39x less on CIFAR-10-C, 1.5x less on ImageNet-C), so the honest claim is
**existence, not prevalence**: label-free evidence is highly informative about the benefit sign
and is nonetheless not sufficient to determine it.

Artifacts: `necessity_nn.py`, `necessity_nn_results.json`. Seed `20260727`, everything
deterministic, 2000 permutations per null.

---

## 1. What was matched, and why that is the right unit

| | CIFAR-10-C | ImageNet-C |
|---|---|---|
| cells (one realized deployment each) | 6480 | 405 |
| laws (deployment conditions) | 648 | 81 |
| replicates per law | 10 (5 seeds x 2 stream repeats `r0`/`r1`) | 5 (seeds) |
| methods | tent, eata, sar | tent, eata, sar |
| condition axes | corruption, severity, batch regime, class balance, aggressiveness | corruption, severity, class balance |

A **cell** is one deployment: `(benchmark, method, condition, seed)`. A **law** is a deployment
condition modulo the replicate index; its members are i.i.d. draws, so within-law scatter *is*
the sampling noise of `Z` and of `B`. Every analysis is run **separately per benchmark** and,
in the primary specification, **within adaptation method**, so a matched pair differs only in the
deployment condition. `B`, `a_oracle`, `oracle_action`, `regime` are labels and were used only for
evaluation, never for matching.

### `Z` is 9-dimensional, not 11

Two coordinates are **exact** linear functions of the others (max residual `0.0`, verified in
`verify_redundancy`):

```
entropy_drop = pre_entropy - post_entropy
pbal_drop    = pre_pbal    - post_pbal
```

Every covariance of the 11-dim `Z` is therefore exactly singular (smallest eigenvalue 1.3e-17).
The two derived coordinates are dropped; the effective evidence space is 9-dimensional. *This is
worth stating in the paper on its own — the audit's evidence vector has two coordinates that
carry no information beyond the other nine.*

### Metric

Raw `Z` is severely heteroscedastic across laws — the within-law sd of `update_norm` varies by a
factor of ~400 between the 10th and 90th percentile law. Monotone variance-stabilising transforms
are applied first (log for `pre_entropy`, `post_entropy`, `marginal_KL`, `update_norm`; logit for
`pre_conf`, `post_conf`, `pre_pbal`, `post_pbal`, `frac_highconf`), which brings the spread of the
within-law sd down to 2.4x–11.6x for eight of nine coordinates (`update_norm` remains 130x).

Distances are Mahalanobis, whitened by the **pooled within-law covariance** `S_w` — the covariance
of the *sampling noise* of `Z`, not the covariance of `Z` across deployments. Hence **distance is
measured in units of the noise sd**: `d = 1` means "one noise standard deviation apart".
`S_w` has 5832 d.o.f. on CIFAR-10-C and 324 on ImageNet-C.

---

## 2. The noise floor (measured, not assumed)

The floor is the empirical distribution of `d` over **same-law pairs** — pairs of cells that
provably come from the same deployment law.

| benchmark | same-law pairs | q05 | q25 | **q50** | q95 | max | mean | Gaussian ref `E[d]` |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10-C | 29 160 | 1.446 | 2.306 | **3.163** | 6.876 | 40.28 | 3.591 | 4.243 |
| ImageNet-C | 810 | 0.257 | 0.664 | **3.564** | 7.789 | 11.03 | 3.303 | 4.243 |

A pooled floor is not enough, because residual heteroscedasticity means a distance that is
"inside the noise" for one pair of laws is outside it for another. So the operative criterion is a
**pair-specific floor**: for a candidate pair from laws `g_i != g_j`, the reference set is the union
of the within-law distances of `g_i` and of `g_j` (45+45 on CIFAR-10-C, 10+10 on ImageNet-C),
under the same global metric. The pair is **matched at level q** iff

```
d_ij  <=  quantile_q( within-law distances of g_i  U  within-law distances of g_j )
```

This is a nonparametric statement: *these two deployments are no further apart in evidence space
than two independent runs of either one of them*. `q = 0.95` is the formal non-rejection level
("cannot reject same-law at 5%"); `q = 0.50` and `q = 0.25` are strictly stronger.
Every reported pair also carries `frac_same_law_pairs_farther_apart` — the fraction of those
same-law reference pairs that are *farther apart* than the cross-law pair itself.

### Benefit resolvability

A cell's benefit sign is called resolvable iff **all three** hold:

1. `|B| >= 0.01` (at least one accuracy point — no pair straddles zero by 1e-4),
2. `sign(B)` agrees with the sign of its law's mean `B`,
3. the law's mean `B` is significantly non-zero, two-sided t-test on its replicates, alpha = 0.05.

So the sign is a property of the **law**, not of the particular draw. A looser variant
(`|B| >= 0.01` and `|B| >= 2 x` within-law sd of `B`) is reported alongside and never changes the
qualitative picture. Resolvable cells: 4420/6480 (CIFAR-10-C), 323/405 (ImageNet-C).

---

## 3. Observed vs null

**The null.** The matched-pair set depends only on `Z`. Hold it fixed and permute the
cell → (`B`, resolvability, law-benefit statistics) assignment within benchmark x method. This
destroys any `Z → B` relation while preserving both marginals and the entire evidence geometry.
2000 permutations.

### Cell level (single-deployment resolution) — same method, cross-law

| bench | q | matched pairs | both resolvable | **opposite sign** | observed rate | null rate (95% CI) | p |
|---|---|---|---|---|---|---|---|
| CIFAR-10-C | 0.25 | 66 995 | 30 555 | **13** | 0.00043 | 0.1874 [0.176, 0.199] | p_below = 0.0005 |
| CIFAR-10-C | 0.50 | 164 650 | 74 041 | **49** | 0.00066 | 0.1859 [0.177, 0.195] | p_below = 0.0005 |
| CIFAR-10-C | 0.95 | 594 890 | 252 277 | **1194** | 0.00473 | 0.1851 [0.178, 0.193] | p_below = 0.0005 |
| ImageNet-C | 0.25 | 1 190 | 867 | **62** | 0.0715 | 0.2496 [0.208, 0.288] | p_below = 0.0005 |
| ImageNet-C | 0.50 | 4 199 | 2 713 | **294** | 0.1084 | 0.2477 [0.218, 0.277] | p_below = 0.0005 |
| ImageNet-C | 0.95 | 15 046 | 9 901 | **1588** | 0.1604 | 0.2404 [0.225, 0.256] | p_below = 0.0005 |

Random-pair control (uniform cross-law same-method pairs, no matching, same resolvability
filter): **0.2723** on CIFAR-10-C, **0.2232** on ImageNet-C — consistent with the permutation
nulls, as it should be.

Cross-method pairs (secondary): CIFAR-10-C 3887/582 797 = 0.0067 vs null 0.229; ImageNet-C
1784/16 950 = 0.105 vs null 0.204. Same picture, so the result is not an artifact of pooling
methods.

### Law level (population resolution) — Hotelling on law means

Each law's replicates are averaged; group covariances (5–10 replicates in 9 dims, singular on
their own) are shrunk toward `S_w` with weight `nu = 9`; two laws are declared
evidence-indistinguishable iff `d2 = delta' (S_i/n_i + S_j/n_j)^{-1} delta <= chi2_9(0.95) = 16.92`.

| bench | law pairs tested | indistinguishable | both signs resolvable | **opposite sign** | rate | null rate | null count |
|---|---|---|---|---|---|---|---|
| CIFAR-10-C | 209 628 | 2 093 | 1 172 | **0** | 0.000 | 0.164 [0.138, 0.190] | 131 [109, 153] |
| ImageNet-C | 3 240 | 230 | 169 | **3** | 0.0178 | 0.218 [0.156, 0.274] | 32.3 [23, 42] |

Stable under `nu ∈ {4.5, 9, 18}` and `alpha ∈ {0.05, 0.20}`: CIFAR-10-C gives 0 in all six
settings; ImageNet-C gives 3–4 at `alpha = 0.05` and 1 at the much stricter `alpha = 0.20`.

---

## 4. The strongest pairs

### 4a. Strongest overall — a population-level witness (ImageNet-C, tent)

| | law A | law B |
|---|---|---|
| condition | `gaussian_noise|s1|small|aggressive|imbalanced` | `impulse_noise|s3|small|aggressive|iid` |
| replicates | 5 | 5 |
| mean `B` | **−0.05330** | **+0.03500** |
| 95% CI on mean `B` | [−0.08106, −0.02554] | [+0.02344, +0.04656] |
| t-test p | 0.0060 | 0.0011 |
| per-replicate `B` | −0.0502, −0.0217, −0.0523, −0.0577, −0.0845 | +0.0250, +0.0475, +0.0265, +0.0375, +0.0385 |
| mean `a0` → `a_adapted` | 0.6816 → 0.6283 | 0.4408 → 0.4758 |

Evidence, coordinate by coordinate (transformed scale, law mean ± SE, and the two-sample z):

| coordinate | law A | law B | z |
|---|---|---|---|
| pre_entropy | 1.6405 ± 0.0397 | 1.6685 ± 0.0331 | −0.54 |
| pre_conf | −1.3307 ± 0.2415 | −1.5824 ± 0.2105 | +0.79 |
| pre_pbal | 3.3302 ± 0.5052 | 3.3145 ± 0.4794 | +0.02 |
| post_entropy | 0.5595 ± 0.1832 | 0.3563 ± 0.0863 | +1.00 |
| post_conf | 0.3549 ± 0.4019 | 0.6721 ± 0.2727 | −0.65 |
| post_pbal | 3.0163 ± 0.1682 | 2.9244 ± 0.1553 | +0.40 |
| frac_highconf | −1.3547 ± 1.1349 | −0.6792 ± 1.0173 | −0.44 |
| marginal_KL | −0.8950 ± 0.2898 | −0.7640 ± 0.2702 | −0.33 |
| update_norm | 3.0844 ± 1.1804 | 3.0486 ± 1.1801 | +0.02 |

- Hotelling `d2 = 2.336` on 9 d.f., `p = 0.985`. Equivalence bound: 95% upper confidence bound on
  the noncentrality is **0.00** — the true evidence separation is bounded at essentially zero,
  so this is a positive equivalence result, not merely a failure to reject.
- **Exact test, no distributional assumption.** Pool the 10 replicate evidence vectors and
  enumerate all `C(10,5) = 252` re-splits into two groups of five, recomputing `d2` each time:
  **99.2%** of re-splits give a *larger* `d2` than the observed one (median re-split `d2` = 6.89).
  The two laws' evidence is not merely non-separable — it is more similar than a random re-split
  of their own pooled replicates.
- **Exact test on the benefit.** Mann-Whitney U = 0, exact p = 0.0079 (the minimum attainable at
  5 vs 5); `B` ranges [−0.0845, −0.0217] and [+0.0250, +0.0475] — **perfect rank separation**.
- Welch t-test on the replicate benefits: p = 3.3e-4.

Note the last row of the first table: the two deployments differ by **24 accuracy points of base
accuracy** (0.68 vs 0.44), yet their confidence- and entropy-based evidence is indistinguishable.
That is the mechanism of the impossibility in one line — `a0` is a label quantity and the audit
cannot see it.

The other two population-level witnesses (both tent, both with perfect `B` rank separation and
Mann-Whitney p = 0.0079):

| laws | Hotelling `d2` (p) | mean `B` (95% CI) |
|---|---|---|
| `impulse_noise|s1|small|aggressive|imbalanced` vs `impulse_noise|s3|small|aggressive|iid` | 12.84 (p = 0.170); exact re-split 13.5% | −0.0355 [−0.0636, −0.0073] vs +0.0350 [+0.0234, +0.0466] |
| `gaussian_noise|s3|small|aggressive|imbalanced` vs `gaussian_noise|s5|small|aggressive|iid` | 15.28 (p = 0.084); exact re-split 14.3% | −0.0275 [−0.0389, −0.0160] vs +0.0614 [+0.0460, +0.0769] |

### 4b. Strongest single-deployment witness (ImageNet-C, tent, seed 0)

`shot_noise|s3|small|aggressive|single_class` vs `impulse_noise|s5|small|aggressive|imbalanced`.
Raw `Z`, side by side:

```
              pre_ent  pre_conf pre_pbal post_ent post_conf post_pbal  f_hiconf  margKL  upd_norm
cell 1         5.2017    0.2484   0.7587   6.3161    0.0547    0.9815    0.0010  0.8133   21.846
cell 2         5.2480    0.2402   0.7636   6.3337    0.0573    0.9812    0.0020  0.7061   19.920
```

`d = 0.600` noise sd, pair-specific floor at q=0.25 is 2.735; **100% of the 20 same-law replicate
pairs from these two laws are farther apart than this cross-law pair.**
`B` = **−0.0552** (law CI [−0.0597, −0.0320]) vs **+0.0285** (law CI [+0.0145, +0.0433]).
`oracle_action` FREEZE vs ADAPT; `regime` harmful vs helpful. Base accuracies 0.460 vs 0.095.

Honest caveat on this one: once the five replicates of each law are averaged, these two laws
*do* separate (`d2 = 23.1`, p = 0.006). It is a witness at single-deployment resolution — which is
the resolution an auditor actually has — but not at population resolution.

### 4c. Pure distribution-shift witnesses (all deployment knobs held fixed)

Restricting to pairs that differ **only** in corruption type and/or severity, with batch regime,
class balance, aggressiveness and method identical:

- ImageNet-C: **365** such opposite-sign matched pairs at q=0.95. Cleanest is a pure *severity*
  contrast: `impulse_noise|s5|small|aggressive|single_class` (seed 3, `B` = +0.0520, law CI
  [+0.0132, +0.0470]) vs `impulse_noise|s3|small|aggressive|single_class` (seed 4, `B` = −0.0320,
  law CI [−0.0461, −0.0333]); `d = 2.413` against a q=0.95 floor of 9.918, with 75% of same-law
  pairs farther apart.
- CIFAR-10-C: only **2**, and both sit near the top of the noise range (`d/floor` = 0.93 and 0.95,
  only 7.8% of same-law pairs farther apart). Weak; I would not put weight on them.

### 4d. Strongest CIFAR-10-C witness (q = 0.25, tent, seed 0)

`jpeg_compression|s5|large_iid|iid|aggressive|r0` vs `jpeg_compression|s5|large_iid|single_class|aggressive|r0`
— identical corruption and severity, differing only in stream class balance.
`d = 1.662` against a q=0.25 pair floor of 2.638 (q=0.50 floor 3.096); **97.8% of same-law pairs
are farther apart**. `B` = +0.0210 (law mean +0.0158, CI [+0.0082, +0.0234], t = 4.73) vs
`B` = −0.0115 (law mean −0.0164, CI [−0.0282, −0.0045], t = −3.12). `a0` 0.7290 vs 0.7295 —
essentially identical starting accuracy; `a_adapted` 0.7500 vs 0.7180. `oracle_action` ADAPT vs
FREEZE. K-Bound itself abstained on both (`zone = BLIND`, `kga_decision = ABSTAIN`) — which is the
correct behaviour, and exactly the yield cost the certificate pays.

---

## 5. Where the witnesses come from

| | CIFAR-10-C q=0.95 | ImageNet-C q=0.95 |
|---|---|---|
| opposite-sign cell pairs | 1194 | 1588 |
| distinct law pairs behind them | 229 | 94 |
| ...still indistinguishable after averaging replicates | **0** | **3** |
| distinct cells involved | 345 / 6480 | 101 / 405 |
| by method | eata 884, tent 310, **sar 0** | tent 1586, sar 2, **eata 0** |
| median \|`B` gap\| | 0.0330 | 0.0818 |
| max \|`B` gap\| | 0.0755 | 0.1733 |

Two observations worth carrying into the paper:

1. **CIFAR-10-C has no population-level witnesses at all.** Every one of its 229 witness law pairs
   becomes separable in `Z` once you average 10 replicates. On CIFAR-10-C, the non-identifiability
   is entirely a finite-sample phenomenon of single deployments. On ImageNet-C — the harder, more
   realistic benchmark — three pairs survive averaging. This is precisely the spine's structure:
   what escapes the single-deployment impossibility is a *population* of deployments.
2. **The witnesses are method-specific and disjoint across benchmarks.** SAR contributes 0 on
   CIFAR-10-C and 2 on ImageNet-C; EATA contributes 884 on CIFAR-10-C and 0 on ImageNet-C. Whatever
   generates a witness is not a property of the evidence vector alone.

---

## 6. Honest reading

**What is established.** `lem:nonid` is not vacuous. There exist, in logged real deployments,
pairs of distinct deployment laws whose label-free evidence cannot be told apart — at
single-deployment resolution in both benchmarks, and at population resolution (5 replicates each,
exact re-split reference, all 9 coordinates within 1.0 SE) on ImageNet-C — while their adaptation
benefit has opposite sign with disjoint 95% CIs, non-trivial magnitude (benefit gaps span 2.1 to
7.6 accuracy points on CIFAR-10-C and 2.3 to 17.3 on ImageNet-C), and perfect rank separation
across replicates. The impossibility configuration is an
observed property of test-time adaptation, not only a construction.

**What is not established, stated plainly.** The task's stated criterion was "if your observed
rate is not clearly above the null, you have found nothing". By that criterion this is **a clean
negative, and I will not dress it up**: the matched-pair opposite-sign rate is *far below* the
permutation null everywhere —

- CIFAR-10-C: 0.0047 observed vs 0.185 null at q=0.95 (**39x below**), and **0/1172 vs an expected
  131** at the law level;
- ImageNet-C: 0.160 observed vs 0.240 null (**1.5x below**), and 3/169 vs an expected 32 at the law
  level;

with permutation `p_below = 0.0005` (the floor at 2000 permutations) in every single specification.
Matching on label-free evidence **suppresses** benefit-sign disagreement by a large and highly
significant factor. `Z` is genuinely informative about the sign of the benefit. It is simply not
*sufficient*.

I think the excess-over-chance criterion is the wrong test for this lemma — `lem:nonid` is an
existence claim, and a rate at chance would mean `Z` is useless, which would be a much *stronger*
and obviously false claim about this data. But the criterion was stated, the result went the other
way, and the number belongs in the paper as the honest calibration of how rare the failure is.

**Threats to validity I could not remove.**
- *Power.* "Indistinguishable" means "not distinguishable at this replicate count" (10 on
  CIFAR-10-C, 5 on ImageNet-C). For the headline pair the equivalence bound is tight (95% upper
  bound on the noncentrality = 0.00, exact re-split p = 0.992), but the two weaker law-level pairs
  (`d2` = 12.8 and 15.3, exact re-split 13.5% and 14.3%) are consistent with a real but
  undetected evidence gap. Only the first pair should be quoted as a population-level witness.
- *`Z` is this project's evidence vector.* The result says these 9 statistics do not separate these
  laws. A richer label-free statistic might. That is exactly what `cor:beta-is-beta` argues is not
  the point — but this experiment cannot establish it, and should not be cited as if it did.
- *Multiplicity.* 209 628 CIFAR-10-C and 3 240 ImageNet-C law pairs were screened. Three survivors
  on ImageNet-C is not a surprising count under multiplicity alone — which is why the headline pair
  is backed by an **exact** enumeration test (252 re-splits) and an exact Mann-Whitney, not by the
  screening p-value.
- *Benefit uncertainty.* `benefit_ci` in the records is the conformal interval around the
  *predicted* `b_hat`, not a CI on the realized `B`; it was deliberately not used. All benefit CIs
  reported here are t-intervals on the law mean over independent replicates.
- Only 1296 of the 6480 CIFAR-10-C records carry `zone`/`benefit_ci`/`gamma_hat`; those fields are
  reported where present and are not used in any test.

**The claim I would put in the paper, narrowed:**

> Non-identifiability is observed, not merely constructed. In logged CIFAR-10-C and ImageNet-C
> deployments there are deployment pairs whose 9-dimensional label-free evidence is statistically
> indistinguishable — for the strongest pair, more similar than a random re-split of its own
> replicates (exact p = 0.992), with every coordinate matched to within 1.0 SE — and whose
> adaptation benefit is −5.3 [−8.1, −2.6] and +3.5 [+2.3, +4.7] accuracy points, with perfect rank
> separation across five replicates each. Such pairs are rare: evidence-matched pairs disagree in
> sign 39x less often than chance on CIFAR-10-C and 1.5x less often on ImageNet-C. Label-free
> evidence is therefore highly informative about the sign of the benefit and still not sufficient
> to determine it, which is the exact gap `lem:nonid` describes and the reason a declared `beta`
> cannot be replaced by an audit.

---

## 7. Reproduction

```
python3 /home/claude/kb/experiments/kbound/necessity_v1/necessity_nn.py
```

~2 minutes, deterministic (`SEED = 20260727`). Writes `necessity_nn_results.json`, which contains
the full record of every reported pair: condition strings, seeds, raw 11-dim `Z` for both cells,
`Z` distance, pair-specific floor and the fraction of same-law pairs farther apart, `a0`,
`a_adapted`, realized `B`, law mean `B` with sd / t / p / 95% CI, per-replicate benefits, which
condition axes differ, law-level Hotelling `d2`, and the exact re-split and Mann-Whitney tests.
