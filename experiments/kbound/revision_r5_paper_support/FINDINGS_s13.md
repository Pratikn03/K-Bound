# S13: does covering the missing severity through other corruption types repair the gate?

Retrospective and descriptive. The design is in the docstring of `s13_severity_cover_test.py`. It was written before the first run.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s13_severity_cover_test.py

Output: `results/s13_severity_cover_test.json`, 11 s. The saved file was made with `--attach-other FILE`, which adds the result of another software
version in `other_environment`.

## Answer

Only partly.

- **Severity 1: mostly yes for the errors, at a price.** For SAR, false ADAPT fell from 112 per split on average (3 to 221) to 0.2 (0 to 1).
  Mean inclusion rose from 16.9% to 83.3%. It stayed below 80% in 10 of 20 splits: exactly those that score Gaussian noise.
  SAR regret rose, from 0.067 to 0.293 pp, because the gate now abstains on 350 of 540 cells on average. For EATA, inclusion rose from 75.0% to 96.2%.
  Tent was already at 90.8%.
- **Severity 5: no.** Inclusion rose but stayed far below 90%: 30.4%, 25.5% and 12.7% on average for Tent, EATA and SAR in arm B, and below 80% in all
  20 splits for each. For Tent, false ADAPT was not removed. The mean rose from 2.0 to 3.5 and the maximum from 4 to 21.
- **Taking the radius only from the covered severity (B2) is not a general improvement.** At severity 5 it raised inclusion further, not to 85% in any split.
  At severity 1 it lowered inclusion below arm B and brought back false ADAPT decisions for SAR: 12.8 on average, and 221 in one split.

## Design in short

CIFAR-10-C, six types, severities 1 and 5. Three types are cover types and the other three are scored, in all 20 ways. Every arm scores the same 540 cells
(54 condition groups) of severity s.

- **A**: development set = all 1,080 cells of the other severity. This is the c3 model itself, scored on the three scored types.
- **B**: A's set plus the 540 cells of severity s of the cover types.
- **B2**: B's predictor. The radius comes only from B's calibration cells of severity s.

**Separation of fitting and calibration.** `grouped_roles` of c3, with c3's salt, is applied once to the development set. It assigns whole condition groups:
a quarter to calibration, a quarter to tuning (unused, as in c3), the rest to fitting. A has 54 / 27 / 27 groups for fitting / tuning / calibration; B has 82 / 40 / 40.
There is no stratification by severity, so B has 130 to 180 (severity 1) or 110 to 200 (severity 5) calibration cells of the scored severity, out of 400.
These are the calibration cells of B2. No group is in two roles, and no scored group is in any role.

**Definitions, as in c3 and `_common.py`.** False ADAPT: ADAPT with B <= 0. False FREEZE: FREEZE with B >= 0. Regret: mean of max(B, 0) - B*[ADAPT].

## Results

Mean [minimum, maximum] over the 20 splits. Counts are out of 540 cells. The 20 splits share cells and are not independent tests. The ranges are not confidence intervals.

| Candidate | Scored severity | Arm | Inclusion, % | Radius | Splits >= 85% / < 80% | ADAPT | FREEZE | ABSTAIN | False ADAPT | False FREEZE | Regret, pp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tent | 1 | A | 90.8 [87.2, 94.4] | 0.0293 | 20 / 0 | 60.5 [0.0, 121.0] | 0.0 [0.0, 0.0] | 479.5 [419.0, 540.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.284 [0.073, 0.495] |
| Tent | 1 | B | 96.4 [93.9, 98.1] | 0.0246 [0.0229, 0.0272] | 20 / 0 | 57.4 [0.0, 123.0] | 127.3 [55.0, 201.0] | 355.3 [264.0, 485.0] | 0.0 [0.0, 0.0] | 0.5 [0.0, 1.0] | 0.296 [0.073, 0.513] |
| Tent | 1 | B2 | 85.3 [74.6, 91.7] | 0.0157 [0.0121, 0.0219] | 12 / 3 | 70.1 [0.0, 146.0] | 176.8 [136.0, 263.0] | 293.1 [212.0, 403.0] | 0.3 [0.0, 1.0] | 0.5 [0.0, 1.0] | 0.244 [0.073, 0.388] |
| Tent | 5 | A | 12.3 [0.0, 24.6] | 0.0140 | 0 / 20 | 501.5 [463.0, 540.0] | 9.5 [0.0, 19.0] | 29.0 [0.0, 58.0] | 2.0 [0.0, 4.0] | 0.0 [0.0, 0.0] | 0.026 [0.000, 0.051] |
| Tent | 5 | B | 30.4 [6.7, 59.8] | 0.0193 [0.0156, 0.0240] | 0 / 20 | 503.4 [448.0, 540.0] | 7.4 [0.0, 19.0] | 29.2 [0.0, 75.0] | 3.5 [0.0, 21.0] | 0.0 [0.0, 0.0] | 0.032 [0.000, 0.081] |
| Tent | 5 | B2 | 39.7 [7.8, 82.2] | 0.0273 [0.0197, 0.0386] | 0 / 19 | 484.0 [377.0, 540.0] | 4.0 [0.0, 16.0] | 52.0 [0.0, 155.0] | 2.3 [0.0, 18.0] | 0.0 [0.0, 0.0] | 0.114 [0.000, 0.454] |
| EATA | 1 | A | 75.0 [59.8, 90.2] | 0.0230 | 2 / 14 | 86.0 [0.0, 172.0] | 0.0 [0.0, 0.0] | 454.0 [368.0, 540.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.267 [0.044, 0.490] |
| EATA | 1 | B | 96.2 [93.3, 98.5] | 0.0208 [0.0193, 0.0236] | 20 / 0 | 84.8 [0.0, 172.0] | 16.6 [0.0, 35.0] | 438.6 [342.0, 540.0] | 0.0 [0.0, 0.0] | 0.1 [0.0, 1.0] | 0.272 [0.044, 0.490] |
| EATA | 1 | B2 | 82.9 [66.9, 93.1] | 0.0125 [0.0088, 0.0206] | 9 / 8 | 88.3 [0.0, 189.0] | 56.4 [0.0, 115.0] | 395.2 [272.0, 540.0] | 0.0 [0.0, 0.0] | 0.8 [0.0, 6.0] | 0.259 [0.037, 0.490] |
| EATA | 5 | A | 9.4 [0.0, 18.9] | 0.0105 | 0 / 20 | 528.0 [516.0, 540.0] | 1.5 [0.0, 3.0] | 10.5 [0.0, 21.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.019 [0.000, 0.038] |
| EATA | 5 | B | 25.5 [3.1, 54.8] | 0.0160 [0.0136, 0.0186] | 0 / 20 | 520.9 [484.0, 540.0] | 0.9 [0.0, 2.0] | 18.2 [0.0, 54.0] | 0.2 [0.0, 2.0] | 0.0 [0.0, 0.0] | 0.042 [0.000, 0.140] |
| EATA | 5 | B2 | 36.4 [4.1, 66.9] | 0.0244 [0.0180, 0.0343] | 0 / 20 | 513.2 [466.0, 540.0] | 0.4 [0.0, 2.0] | 26.4 [0.0, 74.0] | 0.1 [0.0, 1.0] | 0.0 [0.0, 0.0] | 0.067 [0.000, 0.208] |
| SAR | 1 | A | 16.9 [0.2, 33.7] | 0.0173 | 0 / 20 | 540.0 [540.0, 540.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 112.0 [3.0, 221.0] | 0.0 [0.0, 0.0] | 0.067 [0.001, 0.133] |
| SAR | 1 | B | 83.3 [67.6, 100.0] | 0.0147 [0.0133, 0.0156] | 9 / 10 | 190.1 [0.0, 401.0] | 0.0 [0.0, 0.0] | 349.9 [139.0, 540.0] | 0.2 [0.0, 1.0] | 0.0 [0.0, 0.0] | 0.293 [0.054, 0.696] |
| SAR | 1 | B2 | 73.5 [47.4, 96.9] | 0.0099 [0.0074, 0.0124] | 9 / 11 | 263.3 [52.0, 540.0] | 0.0 [0.0, 0.0] | 276.7 [0.0, 488.0] | 12.8 [0.0, 221.0] | 0.0 [0.0, 0.0] | 0.205 [0.024, 0.653] |
| SAR | 5 | A | 4.1 [0.0, 8.1] | 0.0084 | 0 / 20 | 540.0 [540.0, 540.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.000 [0.000, 0.000] |
| SAR | 5 | B | 12.7 [0.0, 29.6] | 0.0123 [0.0105, 0.0141] | 0 / 20 | 540.0 [540.0, 540.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.000 [0.000, 0.000] |
| SAR | 5 | B2 | 17.1 [0.0, 45.0] | 0.0162 [0.0135, 0.0192] | 0 / 20 | 540.0 [540.0, 540.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.000 [0.000, 0.000] |

Paired differences on the same cells. The three numbers in the "lower / equal / higher" columns are numbers of splits.

| Candidate | Scored severity | Difference | Inclusion, points | Lower / equal / higher | False ADAPT | Lower / equal / higher | Regret, pp | Lower / equal / higher |
|---|---|---|---|---|---|---|---|---|
| Tent | 1 | B - A | +5.5 [+1.9, +9.1] | 0 / 0 / 20 | +0.0 [+0.0, +0.0] | 0 / 20 / 0 | +0.012 [-0.009, +0.052] | 1 / 10 / 9 |
| Tent | 1 | B2 - A | -5.5 [-19.3, +1.9] | 17 / 0 / 3 | +0.3 [+0.0, +1.0] | 0 / 13 / 7 | -0.040 [-0.107, +0.000] | 10 / 10 / 0 |
| Tent | 5 | B - A | +18.0 [+4.3, +59.8] | 0 / 0 / 20 | +1.5 [-4.0, +17.0] | 5 / 11 / 4 | +0.006 [-0.012, +0.029] | 3 / 10 / 7 |
| Tent | 5 | B2 - A | +27.3 [+7.0, +82.2] | 0 / 0 / 20 | +0.3 [-4.0, +14.0] | 7 / 10 / 3 | +0.089 [-0.002, +0.403] | 1 / 10 / 9 |
| EATA | 1 | B - A | +21.2 [+5.7, +33.5] | 0 / 0 / 20 | +0.0 [+0.0, +0.0] | 0 / 20 / 0 | +0.005 [+0.000, +0.012] | 0 / 11 / 9 |
| EATA | 1 | B2 - A | +7.9 [-21.9, +30.4] | 5 / 1 / 14 | +0.0 [+0.0, +0.0] | 0 / 20 / 0 | -0.008 [-0.050, +0.000] | 11 / 9 / 0 |
| EATA | 5 | B - A | +16.0 [+1.1, +35.9] | 0 / 0 / 20 | +0.2 [+0.0, +2.0] | 0 / 17 / 3 | +0.023 [-0.008, +0.110] | 6 / 4 / 10 |
| EATA | 5 | B2 - A | +27.0 [+4.1, +48.0] | 0 / 0 / 20 | +0.1 [+0.0, +1.0] | 0 / 17 / 3 | +0.048 [-0.008, +0.170] | 6 / 4 / 10 |
| SAR | 1 | B - A | +66.3 [+35.6, +97.4] | 0 / 0 / 20 | -111.8 [-221.0, -2.0] | 20 / 0 / 0 | +0.226 [-0.005, +0.676] | 4 / 0 / 16 |
| SAR | 1 | B2 - A | +56.5 [+21.5, +94.6] | 0 / 0 / 20 | -99.2 [-189.0, +0.0] | 18 / 2 / 0 | +0.138 [-0.005, +0.633] | 4 / 1 / 15 |
| SAR | 5 | B - A | +8.6 [-7.8, +29.6] | 6 / 1 / 13 | +0.0 [+0.0, +0.0] | 0 / 20 / 0 | +0.000 [+0.000, +0.000] | 0 / 20 / 0 |
| SAR | 5 | B2 - A | +13.1 [-7.6, +36.9] | 3 / 1 / 16 | +0.0 [+0.0, +0.0] | 0 / 20 / 0 | +0.000 [+0.000, +0.000] | 0 / 20 / 0 |

References on the same cells. The point rule uses the arm's own predictor.

| Candidate | Scored severity | Cells with B <= 0 | Always adapt, pp | Always freeze, pp | Point rule in A, pp | Point rule in B and B2, pp | Point-rule false ADAPT, A | Point-rule false ADAPT, B and B2 |
|---|---|---|---|---|---|---|---|---|
| Tent | 1 | 333.0 [213.0, 453.0] | 1.502 [0.985, 2.019] | 0.860 [0.073, 1.648] | 0.111 [0.039, 0.183] | 0.070 [0.025, 0.105] | 95.0 [26.0, 164.0] | 59.4 [23.0, 107.0] |
| Tent | 5 | 27.5 [0.0, 55.0] | 0.093 [0.000, 0.186] | 23.927 [12.796, 35.058] | 0.027 [0.000, 0.055] | 0.037 [0.000, 0.095] | 11.0 [0.0, 22.0] | 14.8 [0.0, 34.0] |
| EATA | 1 | 275.5 [131.0, 420.0] | 0.644 [0.276, 1.012] | 1.093 [0.098, 2.089] | 0.644 [0.276, 1.012] | 0.091 [0.036, 0.196] | 275.5 [131.0, 420.0] | 71.8 [17.0, 202.0] |
| EATA | 5 | 4.0 [0.0, 8.0] | 0.011 [0.000, 0.023] | 25.174 [13.832, 36.516] | 0.008 [0.000, 0.017] | 0.005 [0.000, 0.012] | 1.5 [0.0, 3.0] | 1.9 [0.0, 4.0] |
| SAR | 1 | 112.0 [3.0, 221.0] | 0.067 [0.001, 0.133] | 1.618 [0.298, 2.939] | 0.067 [0.001, 0.133] | 0.067 [0.001, 0.133] | 112.0 [3.0, 221.0] | 112.0 [3.0, 221.0] |
| SAR | 5 | 0.0 [0.0, 0.0] | 0.000 [0.000, 0.000] | 26.476 [14.964, 37.988] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

## Reading, by candidate and scored severity

- **Tent, severity 1.** Arm A was already near nominal (90.8%) with no false ADAPT. B gave 96.4% and also none. B2 gave 85.3%, with 0 or 1 false ADAPT.
  Regret hardly moved in B (0.284 to 0.296 pp) and was a little lower in B2 (0.244 pp).
- **Tent, severity 5.** Inclusion 12.3% in A, 30.4% in B, 39.7% in B2. False ADAPT was 2.0 [0, 4] in A, 3.5 [0, 21] in B and 2.3 [0, 18] in B2.
  They all fall on JPEG compression: this is the only scored type with false ADAPT decisions. In B they were gone in 5 of the 10 splits that score it, unchanged in one and more numerous in 4.
  Regret was 0.026, 0.032 and 0.114 pp.
- **EATA, severity 1.** Inclusion 75.0% in A, 96.2% in B (at least 93.3% in every split), 82.9% in B2 (66.9% to 93.1%). No false ADAPT in any arm.
  Regret was almost unchanged (0.267, 0.272, 0.259 pp). In B2 there were up to 6 false FREEZE decisions.
- **EATA, severity 5.** Inclusion 9.4%, 25.5% and 36.4%. A had no false ADAPT; B had up to 2 and B2 up to 1, in 3 splits each. Regret was 0.019, 0.042 and 0.067 pp.
- **SAR, severity 1.** Inclusion 16.9%, 83.3% and 73.5%. False ADAPT 112.0 [3, 221], 0.2 [0, 1] and 12.8 [0, 221].
  B lowered the count in all 20 splits; summed over the splits it went from 2,240 to 5 (cells are counted in several splits).
  Regret was 0.067, 0.293 and 0.205 pp. B had higher regret than A, and than always adapt, in 16 of 20 splits. The point rule still adapted on every cell with B <= 0, so
  the repair comes from abstention and not from a predictor that gets the sign right.
- **SAR, severity 5.** Inclusion 4.1%, 12.7% and 17.1%. In B it was lower than in A in 6 splits. No cell has B <= 0, every arm adapted on every cell, and regret was zero.

**Why coverage failed where it did.** The size of the benefit depends on the corruption type as well as on the severity.
At severity 5 the mean absolute error in B was still 0.058 to 0.075, against a radius of 0.012 to 0.019. Contrast had 0% inclusion in every arm and split.
For SAR at severity 1, Gaussian noise had 11% inclusion in B (6% to 16%), lower than in A (46%), while the other five types averaged 96% to 99%.
The worst B2 split for SAR covers Gaussian noise, JPEG compression and pixelate and scores contrast, defocus blur and fog. There B2 adapted on all 540 cells, 221 wrongly, exactly as A did;
B abstained on all 540, with 83.1% inclusion.

## What this does and does not show

Where the repair works (SAR and EATA at severity 1), it shows only that a condition covered in calibration through other corruption types can be handled. It does not show that the gate
handles a condition it has never seen. The scored types were present at the other severity in every arm, so no arm tests a new type. At severity 5 the repair does not
restore inclusion, so on this grid it was not enough that each type and each severity was covered separately. The advice to calibrate on the conditions the gate will face should
therefore name the combinations of type and severity. Calibration on those combinations themselves is not tested here. Fewer false ADAPT decisions are not lower regret: for SAR at severity 1 regret rose.
Arm B also has more development cells than arm A (1,620 against 1,080), so the size of the set and its content change together.
The analysis is retrospective, on records that had been opened. There is one source checkpoint, one role assignment per split and one regressor seed. The splits overlap.
No p-value or interval is given, and none should be derived from the 20 splits.

## Reproduction and software

- **Main block: scikit-learn 1.9.0, numpy 2.3.5, Python 3.11.14.** This is the version recorded in the stored c3 file, unlike the primary results (1.8.0 and 2.4.4). All CIFAR-10-C values of
  `c3_heldout_severity.json` are reproduced exactly, bootstrap limits included. The arm-A models scored on all six types give the same stored values.
- **Other block: scikit-learn 1.8.0, numpy 2.4.4, Python 3.12.7.** All ADAPT, FREEZE, ABSTAIN and error counts of c3 are equal. For EATA the pooled number of missed cells is 1,244 instead of 1,248.
  The largest change in any c3 rate, error or bootstrap limit is 0.005.
- The new results agree closely. Mean inclusion of every arm differs by at most 0.9 points. Mean false ADAPT differs by at most 0.2. The largest maximum changes for Tent at severity 5
  (23 instead of 21 in B, 22 instead of 18 in B2). SAR at severity 1 in B: 83.1% inclusion, 0.2 false ADAPT, 0.293 pp.
- **One change after the first run.** The first attempt under 1.8.0 stopped at the reproduction check because of the EATA count above, before any new result. The check for `--out` was then limited to
  action, error and size counts, with other differences listed, and undefined rates are now treated as equal. The first 1.9.0 run printed its results and stopped before saving, because the file to attach was missing.
  The rerun printed identical results. Design, arms and measures were not changed.
