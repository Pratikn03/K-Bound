# R2 control analyses: findings

Run on 27 December 2026, macOS/arm64, python3.11 (numpy and scikit-learn versions are stored in
each result JSON). All three scripts ran to completion on the first execution. All are
retrospective, descriptive analyses of opened, dependent records from one source checkpoint per
benchmark. Each design was written in the script docstring before the first run and was not changed.

## Designs

**C1 label shuffle** (`c1_label_shuffle.py`). Published primary design of e1 (per-stream-seed fits,
five random cell folds, split salt 0, GBRT config A, alpha 0.10) on CIFAR-10-C, 2,160 cells per
candidate. In each (candidate, stream seed, fold) the benefit labels of the fitting-and-calibration
cells are permuted jointly among those cells; the scored fold keeps its Z and is evaluated against
its true B. Ten permutation seeds (0-9).

**C2 noise features** (`c2_noise_features.py`). Same design, labels untouched. (a) `noise_only`: Z
replaced by an i.i.d. N(0,1) matrix of the same shape; (b) `z_plus_noise`: Z kept and 11 N(0,1)
columns appended. Ten noise seeds (0-9), the same noise matrix for (a) and (b).

**C3 held-out severity** (`c3_heldout_severity.py`). Mirror of e8 (five seeds pooled, semantic
groups split fit/tune/cal 50/25/25, GBRT config B, alpha 0.10) with one severity level absent from
both fitting and calibration and then scored. CIFAR-10-C has two levels (s1, s5), so each is scored
by a model built on the other alone. ImageNet-C has three (s1, s3, s5), 45 scored cells each.
95% intervals: 2,000 bootstrap resamples of semantic groups (stratified by severity when pooled).

## C1 results (shuffled = mean over 10 permutation seeds, [min, max] where shown)

| Candidate | Arm | MAE | R^2 | Mean radius | Inclusion | ADAPT | FREEZE | ABSTAIN | Wrong | Regret (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| Tent | real | 0.0102 | +0.992 | 0.0234 | 90.4% | 1094 | 333 | 733 | 0 | 0.180 |
| Tent | shuffled | 0.1441 | -0.157 [-0.192, -0.130] | 0.2848 | 91.0% | 41.0 [24, 58] | 0 | 2119.0 | 15.3 [9, 21] | 12.115 |
| EATA | real | 0.0084 | +0.995 | 0.0191 | 90.4% | 1208 | 120 | 832 | 1 | 0.160 |
| EATA | shuffled | 0.1463 | -0.178 [-0.204, -0.152] | 0.2885 | 90.8% | 60.1 [36, 81] | 0 | 2099.9 | 20.2 [10, 29] | 12.730 |
| SAR | real | 0.0064 | +0.997 | 0.0140 | 89.7% | 1427 | 0 | 733 | 1 | 0.168 |
| SAR | shuffled | 0.1461 | -0.161 [-0.206, -0.122] | 0.2932 | 91.2% | 73.5 [55, 89] | 0 | 2086.5 | 12.3 [6, 19] | 13.437 |

Reference (no model): always-freeze regret 12.394 / 13.134 / 14.047 pp, always-adapt regret
0.798 / 0.328 / 0.034 pp, MAE of predicting the candidate's mean B 0.1408 / 0.1415 / 0.1423
(Tent / EATA / SAR).

Reading. The signal is real: with shuffled labels R^2 falls from 0.99 to about -0.16 (worse than a
constant, as an overfit model on uninformative labels should be), the radius grows about twelve to
twenty-fold, 97% of cells are abstained, and regret is that of always freezing. Inclusion stays at
about 90% because the scored cells are still exchangeable with the calibration cells. The 2-3% of
cells that still receive ADAPT are noise-driven high predictions; 17% (SAR) to 37% (Tent) of them
are wrong, which is close to the share of cells with B <= 0 (33% / 26% / 10%), i.e. they are
uninformed.

The real row reproduces the stored e1 result within the documented platform difference
(Tent 1094/333/733 identical; EATA 1208/120/832 against 1207/119/834; SAR 1427/0/733 against 1433/0/727).

## C2 results (mean over 10 noise seeds)

| Candidate | Arm | MAE | R^2 | Mean radius | Inclusion | ADAPT | FREEZE | ABSTAIN | Wrong | Regret (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| Tent | real Z | 0.0102 | +0.992 | 0.0234 | 90.4% | 1094 | 333 | 733 | 0 | 0.180 |
| Tent | (a) noise only | 0.1463 | -0.180 | 0.2814 | 90.3% | 48.0 [34, 60] | 0 | 2112.0 | 15.0 [8, 26] | 12.118 |
| Tent | (b) Z + 11 noise | 0.0105 | +0.991 | 0.0245 | 90.9% | 1088.9 [1083, 1094] | 326.1 [318, 337] | 745.0 | 0.7 [0, 1] | 0.187 |
| EATA | real Z | 0.0084 | +0.995 | 0.0191 | 90.4% | 1208 | 120 | 832 | 1 | 0.160 |
| EATA | (a) noise only | 0.1471 | -0.187 | 0.2816 | 90.1% | 67.3 [48, 87] | 0 | 2092.7 | 18.3 [10, 25] | 12.753 |
| EATA | (b) Z + 11 noise | 0.0086 | +0.994 | 0.0199 | 90.7% | 1203.0 [1199, 1208] | 110.9 [105, 118] | 846.1 | 0.9 [0, 2] | 0.164 |
| SAR | real Z | 0.0064 | +0.997 | 0.0140 | 89.7% | 1427 | 0 | 733 | 1 | 0.168 |
| SAR | (a) noise only | 0.1482 | -0.186 | 0.2936 | 90.8% | 68.4 [47, 102] | 0 | 2091.6 | 7.8 [3, 13] | 13.599 |
| SAR | (b) Z + 11 noise | 0.0065 | +0.997 | 0.0143 | 90.0% | 1419.6 [1411, 1432] | 0.1 [0, 1] | 740.3 | 0.7 [0, 1] | 0.174 |

Reading. (a) behaves like C1: all performance comes from Z. (b) Doubling the feature count with
pure noise costs almost nothing: MAE +2 to 3%, radius +2 to 5%, 5 to 14 fewer commitments out of
about 1,330 to 1,430, regret +0.004 to 0.006 pp. One unfavourable detail: Tent has 0 wrong decisions
with real Z but 1 wrong decision in 7 of 10 noise seeds of (b) (mostly a false FREEZE); at most 2
wrong in any run of any candidate.

## C3 results

Inclusion and wrong rate are percentages with 95% group-bootstrap intervals. fA / fF = false ADAPT /
false FREEZE counts.

**CIFAR-10-C** (1,080 scored cells, 108 groups per severity; fit 540 cells, calibration 270 cells)

| Candidate | Held out | Inclusion | MAE | Radius | ADAPT | FREEZE | ABSTAIN | fA | fF | Wrong rate |
|---|---|---|---|---|---|---|---|---|---|---|
| Tent | s1 | 90.8 [87.4, 93.8] | 0.0132 | 0.0293 | 121 | 0 | 959 | 0 | 0 | 0.0 |
| Tent | s5 | 12.3 [7.1, 17.8] | 0.1987 | 0.0140 | 1003 | 19 | 58 | 4 | 0 | 0.4 [0.1, 0.7] |
| Tent | pooled | 51.6 [48.6, 54.9] | 0.1059 | 0.0216 | 1124 | 19 | 1017 | 4 | 0 | 0.2 [0.0, 0.4] |
| EATA | s1 | 75.0 [68.7, 80.7] | 0.0173 | 0.0230 | 172 | 0 | 908 | 0 | 0 | 0.0 |
| EATA | s5 | 9.4 [5.5, 14.0] | 0.2017 | 0.0105 | 1056 | 3 | 21 | 0 | 0 | 0.0 |
| EATA | pooled | 42.2 [38.5, 46.0] | 0.1095 | 0.0167 | 1228 | 3 | 929 | 0 | 0 | 0.0 |
| SAR | s1 | 16.9 [12.5, 21.1] | 0.0266 | 0.0173 | 1080 | 0 | 0 | 224 | 0 | 20.7 [15.9, 25.6] |
| SAR | s5 | 4.1 [2.3, 6.2] | 0.2080 | 0.0084 | 1080 | 0 | 0 | 0 | 0 | 0.0 |
| SAR | pooled | 10.5 [8.2, 13.1] | 0.1173 | 0.0128 | 2160 | 0 | 0 | 224 | 0 | 10.4 [8.0, 12.8] |

**ImageNet-C** (45 scored cells, 9 groups per severity; fit 50 cells, calibration 20 cells)

| Candidate | Held out | Inclusion | MAE | Radius | ADAPT | FREEZE | ABSTAIN | fA | fF | Wrong rate |
|---|---|---|---|---|---|---|---|---|---|---|
| Tent | s1 | 84.4 [71.1, 95.6] | 0.0438 | 0.0742 | 0 | 0 | 45 | 0 | 0 | 0.0 |
| Tent | s3 | 40.0 [22.2, 60.0] | 0.0323 | 0.0271 | 0 | 7 | 38 | 0 | 0 | 0.0 |
| Tent | s5 | 8.9 [0.0, 22.2] | 0.0756 | 0.0417 | 0 | 13 | 32 | 0 | 10 | 22.2 [8.9, 35.6] |
| Tent | pooled | 44.4 [35.6, 52.6] | 0.0506 | 0.0477 | 0 | 20 | 115 | 0 | 10 | 7.4 [3.7, 11.9] |
| EATA | s1 | 6.7 [2.2, 13.3] | 0.0205 | 0.0061 | 45 | 0 | 0 | 3 | 0 | 6.7 [0.0, 15.6] |
| EATA | s3 | 100.0 | 0.0065 | 0.0219 | 42 | 0 | 3 | 0 | 0 | 0.0 |
| EATA | s5 | 0.0 | 0.0384 | 0.0123 | 45 | 0 | 0 | 0 | 0 | 0.0 |
| EATA | pooled | 35.6 [33.3, 37.8] | 0.0218 | 0.0134 | 132 | 0 | 3 | 3 | 0 | 2.2 [0.0, 5.2] |
| SAR | s1 | 64.4 [35.6, 91.1] | 0.0553 | 0.0379 | 5 | 15 | 25 | 0 | 0 | 0.0 |
| SAR | s3 | 88.9 [77.8, 100.0] | 0.0154 | 0.0314 | 5 | 4 | 36 | 0 | 0 | 0.0 |
| SAR | s5 | 0.0 | 0.0356 | 0.0165 | 45 | 0 | 0 | 0 | 0 | 0.0 |
| SAR | pooled | 51.1 [41.5, 60.7] | 0.0354 | 0.0286 | 55 | 19 | 61 | 0 | 0 | 0.0 |

Reading. **This control is unfavourable: the calibration does not transfer across severity.**
Nominal inclusion is 90%; pooled inclusion is 10 to 52% on CIFAR-10-C and 36 to 51% on ImageNet-C.

- CIFAR-10-C, s5 held out (model sees only s1): inclusion 4 to 12%. The model under-predicts the
  benefit by about 0.20 (mean B 0.24 to 0.26, mean prediction 0.04 to 0.06) with a radius of about
  0.01. The misses are mostly in the safe direction: the sign is right, so 4 wrong decisions in
  3,240 cells. Missed intervals here do not turn into decision errors.
- CIFAR-10-C, s1 held out (model sees only s5): Tent keeps 90.8% inclusion and EATA 75.0%, both by
  abstaining on about 85 to 89% of cells, with no wrong decision. **SAR fails as a gate**: it
  commits ADAPT on all 1,080 cells and 224 of them (20.7%, interval 15.9 to 25.6) have B <= 0.
  The model was fitted and calibrated on s5 alone, where SAR has B > 0 in every one of the 1,080
  cells (1,080 ADAPT, 0 false when s5 is scored), so it never saw a non-positive benefit and
  extrapolates "adapt" with a radius of 0.017.
- ImageNet-C, Tent with s5 held out: 13 FREEZE, 10 of them false (B >= 0); wrong rate 22.2%
  (8.9 to 35.6). EATA with s1 held out: 3 false ADAPT in 45.
- Interpolation (s3 held out, ImageNet-C) is better for EATA (100%) and SAR (88.9%) but not for
  Tent (40.0%), so "interpolation is safe" is not supported either.
- Missed cells pooled: CIFAR-10-C 1,046 / 1,248 / 1,933 (Tent / EATA / SAR), of which wrong
  direction 4 / 0 / 224. ImageNet-C 75 / 87 / 66, wrong direction 10 / 3 / 0.

Caveats that cut both ways. CIFAR-10-C has only the two extreme levels, so this is the hardest
possible severity extrapolation, and fitting on one level halves the training range. The ImageNet-C
design is very small (20 calibration cells, radius = 19th of 20 residuals, 9 groups per level), so
its intervals are wide and several are degenerate ([0, 0] or [100, 100] are bootstrap artefacts of
all-or-nothing cells, not evidence of certainty). Neither caveat rescues the result: severity is a
shift under which the split-conformal guarantee does not hold, and the paper should say that the
guarantee requires the scored severity range to be represented in calibration. No matched
in-distribution reference was computed in this script; the comparison points are the nominal 90%
and the stored e1/e8 results.

## Unfavourable or surprising, in one place

1. C3: coverage collapses under held-out severity on both benchmarks (details above).
2. C3: SAR on CIFAR-10-C s1 makes 224 false ADAPT decisions in 1,080 cells with zero abstentions;
   Tent on ImageNet-C s5 makes 10 false FREEZE decisions in 45 cells.
3. C1/C2(a): a predictor with no signal still commits ADAPT on 2 to 3% of cells, and 11 to 37% of
   those are wrong (per-candidate means: C1 37% / 34% / 17%, C2a 31% / 27% / 11%). The marginal
   conformal radius bounds interval misses, not decision errors.
4. C2(b): Tent goes from 0 to 1 wrong decision in 7 of 10 noise seeds.
5. Shuffled / noise R^2 is about -0.16 to -0.19 rather than 0; this is expected overfitting of 250
   trees to uninformative targets, not a defect.

## Deviations from the pre-stated design

None. No script was edited after its first execution. One addition beyond the brief, fixed before
running: C1/C2 also store Pearson correlation, calibration MAE and label-free reference rules; C3
also stores a stratified pooled bootstrap interval, mean B and mean prediction per severity.
A matched random-group reference for C3 was considered and deliberately not added after seeing the
results, to avoid post hoc design changes.

## Reproduce

From the repository root (about 15 s, 25 s and 10 s on four cores):

```
export PYTHONDONTWRITEBYTECODE=1
python3.11 experiments/kbound/revision_r2_controls/c1_label_shuffle.py
python3.11 experiments/kbound/revision_r2_controls/c2_noise_features.py
python3.11 experiments/kbound/revision_r2_controls/c3_heldout_severity.py
```

Gradient-boosting predictions differ slightly between platforms and library versions (see
`revision_r1/README.md`); expect action counts to move by a few cells elsewhere.
