# Findings, S12: what the interval buys and what it costs, by corruption type

Retrospective and descriptive. The design is in the script's docstring. It was written before the first run and not changed afterwards. After the
first run two code lines were changed so that a zero is no longer saved as `-0.0`; no number changed. It was not a blind test: the pooled counts and
regrets (S7), the regret intervals (S10) and an ad hoc count by type were already known.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s12_interval_value_by_type.py

Output: `results/s12_interval_value_by_type.json`, about 60 s with 6 workers. Regret, loss and gaps are in percentage points (pp).

**Environment.** The main block uses scikit-learn 1.9.0 (Python 3.11.14, numpy 2.3.5), not 1.8.0. S7 and Tables S61 and S62 were made with 1.9.0, so that
is the version that reproduces the stored numbers. The field `other_environment` holds the result under scikit-learn 1.8.0, numpy 2.4.4, Python 3.12.7
(made with `--out FILE`, added with `--attach-other FILE`).

**Reproduction.** Under 1.9.0 the two KGA designs, their point rules and all comparators equal the stored S7 file on all six panels: counts exactly, inclusion, radius and
regret to 1e-9. The regret contrasts equal those stored by S10. This was asserted before anything new was computed (S10: before anything was saved).

## Answer

- **What it buys.** The point rule made a false ADAPT on 0.8% to 6.3% of all cells, and on 5.6% to 17.8% of the cells of its worst type. KGA with the held-out-type radius made none
  on any type, on either grid.
- **What it costs.** The point rule had lower regret than both KGA gates on all six panels. Its false adaptations were mostly small. The interval removed at most 0.034 pp of harm and
  gave up 0.22 to 1.33 pp of further benefit.
- **The held-out-type radius is not what removes most false adaptations.** KGA with the usual radius had already made only 5 on the two grids together (4 in 6,480 cells and 1 in
  4,050). The held-out-type radius mainly restores coverage (last table of section 1).
- The case for the interval is therefore about how often, and on which types, the gate adapts wrongly. It is not about regret.

## 1. Rules with the scored type absent from the fit

False ADAPT = ADAPT with B <= 0. Regret = harm (accuracy lost through false ADAPT) + missed benefit.

| Grid, candidate | Rule | ADAPT | False ADAPT | % of all cells | Worst type (% of its cells) | Regret | Harm | Missed |
|---|---|---:|---:|---:|---|---:|---:|---:|
| 6 types, Tent (2,160 cells) | point rule | 1473 | 102 | 4.72 | jpeg_compression (11.9) | 0.049 | 0.033 | 0.016 |
| | KGA, usual radius | 1079 | 3 | 0.14 | jpeg_compression (0.8) | 0.213 | 0.000 | 0.212 |
| | KGA, held-out-type radius | 899 | 0 | 0 | none | 0.576 | 0 | 0.576 |
| | always adapt | 2160 | 721 | 33.38 | fog (46.4) | 0.798 | 0.798 | 0 |
| | always freeze | 0 | 0 | 0 | none | 12.394 | 0 | 12.394 |
| | ATC-style gate | 1467 | 240 | 11.11 | jpeg_compression (39.4) | 0.350 | 0.259 | 0.091 |
| 6 types, EATA (2,160) | point rule | 1584 | 64 | 2.96 | pixelate (6.1) | 0.025 | 0.011 | 0.014 |
| | KGA, usual radius | 1206 | 1 | 0.05 | jpeg_compression (0.3) | 0.171 | 0.000 | 0.171 |
| | KGA, held-out-type radius | 883 | 0 | 0 | none | 0.854 | 0 | 0.854 |
| | always adapt | 2160 | 559 | 25.88 | defocus_blur, fog (44.2) | 0.328 | 0.328 | 0 |
| | always freeze | 0 | 0 | 0 | none | 13.134 | 0 | 13.134 |
| | ATC-style gate | 1443 | 113 | 5.23 | jpeg_compression, pixelate (10.3) | 0.198 | 0.078 | 0.120 |
| 6 types, SAR (2,160) | point rule | 2002 | 137 | 6.34 | fog (17.8) | 0.031 | 0.020 | 0.011 |
| | KGA, usual radius | 1436 | 0 | 0 | none | 0.160 | 0 | 0.160 |
| | KGA, held-out-type radius | 867 | 0 | 0 | none | 1.345 | 0 | 1.345 |
| | always adapt | 2160 | 224 | 10.37 | fog (27.5) | 0.034 | 0.034 | 0 |
| | always freeze | 0 | 0 | 0 | none | 14.047 | 0 | 14.047 |
| | ATC-style gate | 1081 | 0 | 0 | none | 0.881 | 0 | 0.881 |
| 15 types, Tent (1,350) | point rule | 838 | 42 | 3.11 | jpeg_compression (16.7) | 0.065 | 0.034 | 0.030 |
| | KGA, usual radius | 676 | 0 | 0 | none | 0.206 | 0 | 0.206 |
| | KGA, held-out-type radius | 659 | 0 | 0 | none | 0.249 | 0 | 0.249 |
| | always adapt | 1350 | 505 | 37.41 | jpeg_compression (92.2) | 1.135 | 1.135 | 0 |
| | always freeze | 0 | 0 | 0 | none | 8.386 | 0 | 8.386 |
| | ATC-style gate | 1349 | 504 | 37.33 | jpeg_compression (92.2) | 1.131 | 1.131 | 0 |
| 15 types, EATA (1,350) | point rule | 1102 | 38 | 2.81 | jpeg_compression (12.2) | 0.029 | 0.015 | 0.015 |
| | KGA, usual radius | 852 | 0 | 0 | none | 0.265 | 0 | 0.265 |
| | KGA, held-out-type radius | 757 | 0 | 0 | none | 0.499 | 0 | 0.499 |
| | always adapt | 1350 | 260 | 19.26 | brightness (63.3) | 0.291 | 0.291 | 0 |
| | always freeze | 0 | 0 | 0 | none | 10.457 | 0 | 10.457 |
| | ATC-style gate | 1249 | 164 | 12.15 | brightness (30.0) | 0.147 | 0.144 | 0.003 |
| 15 types, SAR (1,350) | point rule | 135 | 11 | 0.81 | glass_blur (5.6) | 0.049 | 0.028 | 0.021 |
| | KGA, usual radius | 72 | 1 | 0.07 | shot_noise (1.1) | 0.217 | 0 | 0.217 |
| | KGA, held-out-type radius | 57 | 0 | 0 | none | 0.269 | 0 | 0.269 |
| | always adapt | 1350 | 1206 | 89.33 | elastic_transform, snow, zoom_blur (100.0) | 19.350 | 19.350 | 0 |
| | always freeze | 0 | 0 | 0 | none | 0.955 | 0 | 0.955 |
| | ATC-style gate | 19 | 1 | 0.07 | contrast (1.1) | 0.529 | 0.010 | 0.518 |

Every rule is given for every type in the JSON (`by_type`). The point rule's false adaptations fell on 6, 5 and 4 of the six types and on 9, 9 and 5 of the 15 types
(Tent, EATA, SAR). On six-type SAR 105 of the 137 were on fog and defocus_blur.

The **ATC-style gate** could be included. Its map is fitted for each scored type on the other types only, and S7 already calls it that way on both grids. It uses measured accuracies of the other
types from all five stream seeds; KGA uses one seed at a time. It had lower regret than KGA with the held-out-type radius on four of six panels (not on Tent and SAR of the 15-type grid). No interval
for that comparison is computed here; Table S65 has them.

KGA with the usual radius uses a predictor fitted on 70% of the other types' condition groups, and the point rule one fitted on all their cells. With the 70% predictor the point rule made 90, 75, 137, 47, 37 and 6
false adaptations (same panel order), so the usual radius removed nearly all of them too.

Inclusion (from the S7 file, reproduced here), usual radius then held-out-type radius, nominal 90%:

| | Tent | EATA | SAR |
|---|---|---|---|
| 6 types | 65.4, 88.1 | 59.3, 88.1 | 50.8, 91.7 |
| 15 types | 83.2, 89.9 | 81.9, 89.9 | 85.6, 90.7 |

## 2. Loss per false ADAPT of the point rule

| Grid, candidate | False ADAPT | Mean loss | Median | Largest | With B exactly 0 |
|---|---:|---:|---:|---:|---:|
| 6 types, Tent | 102 | 0.70 | 0.45 | 3.00 | 5 |
| 6 types, EATA | 64 | 0.37 | 0.30 | 1.15 | 8 |
| 6 types, SAR | 137 | 0.31 | 0.25 | 1.30 | 10 |
| 15 types, Tent | 42 | 1.11 | 0.90 | 5.70 | 0 |
| 15 types, EATA | 38 | 0.52 | 0.40 | 2.85 | 1 |
| 15 types, SAR | 11 | 3.40 | 2.30 | 13.95 | 2 |

Most of these errors are cheap. The exception is SAR on the 15-type grid, with only 11 cells and a configuration that breaks SAR.

## 3. Wrong sign of the point prediction

| Grid, candidate | Wrong cells | % of cells | Wrong on the ADAPT side, FREEZE side | Of these, B exactly 0 | Largest by type |
|---|---:|---:|---:|---:|---|
| 6 types, Tent | 170 | 7.9 | 102, 68 | 5 | jpeg_compression, 12.5% |
| 6 types, EATA | 145 | 6.7 | 64, 81 | 8 | contrast, 10.3% |
| 6 types, SAR | 208 | 9.6 | 137, 71 | 10 | defocus_blur, 25.0% |
| 15 types, Tent | 91 | 6.7 | 42, 49 | 0 | jpeg_compression, 17.8% |
| 15 types, EATA | 64 | 4.7 | 38, 26 | 1 | jpeg_compression, 18.9% |
| 15 types, SAR | 31 | 2.3 | 11, 20 | 2 | pixelate, 16.7% |

## 4. Point rule minus KGA with the held-out-type radius

95% intervals over corruption types (k = 6 or 15). "Established" means that the t interval excludes zero. With so few, dependent types this is a reference and not a test.

False ADAPT share (points of cells; positive: the point rule makes more):

| Grid, candidate | Difference | Bootstrap | t interval | t excludes zero |
|---|---:|---|---|---|
| 6 types, Tent | +4.72 | [+2.18, +7.96] | [+0.49, +8.95] | yes |
| 6 types, EATA | +2.96 | [+1.30, +4.63] | [+0.55, +5.38] | yes |
| 6 types, SAR | +6.34 | [+1.48, +11.99] | [-1.37, +14.05] | **no** |
| 15 types, Tent | +3.11 | [+1.11, +5.63] | [+0.52, +5.70] | yes |
| 15 types, EATA | +2.81 | [+1.19, +4.74] | [+0.82, +4.81] | yes |
| 15 types, SAR | +0.81 | [+0.22, +1.63] | [-0.04, +1.67] | **no** |

Regret (pp; negative: the point rule is lower):

| Grid, candidate | Difference | Bootstrap | t interval | t excludes zero |
|---|---:|---|---|---|
| 6 types, Tent | -0.527 | [-1.178, -0.023] | [-1.385, +0.331] | **no** |
| 6 types, EATA | -0.829 | [-1.632, -0.144] | [-1.914, +0.256] | **no** |
| 6 types, SAR | -1.314 | [-2.216, -0.447] | [-2.622, -0.006] | only just; **not under scikit-learn 1.8.0** ([-2.616, +0.003]) |
| 15 types, Tent | -0.184 | [-0.327, -0.056] | [-0.338, -0.029] | yes |
| 15 types, EATA | -0.470 | [-0.636, -0.302] | [-0.659, -0.281] | yes |
| 15 types, SAR | -0.221 | [-0.462, -0.023] | [-0.471, +0.030] | **no** |

- The gain in false ADAPT share is established for Tent and EATA on both grids, and not for SAR on either.
- The cost in regret is established for Tent and EATA on the 15-type grid. For six-type SAR the answer depends on the software version, so it should not be called established. For the other three panels it is not established.
- The gap in regret to KGA with the usual radius was not given an interval.

## 5. The earlier ad hoc count

- **False ADAPT shares, worst-type shares and regrets of the point rule: all 18 numbers agree** at the printed precision. So does "no false ADAPT on any type" for the held-out-type radius.
- **Wrong-sign shares: 15-type EATA (4.7) and SAR (2.3) agree. The other four do not**: 7.9, 6.7, 9.6 (six types) and 6.7 (15-type Tent) here, against 8.0, 7.3, 10.0 and 7.0. The largest share by type is 25.0% here, against 25.6%.
- The reason is the treatment of B = 0. If every cell with B = 0 is counted as wrong, also when the prediction is <= 0, the shares become 8.0, 7.3, 10.0, 7.0, 4.7 and 2.3%, with a maximum of 25.6%. That count was made outside the script.
  Keeping the frozen model when B = 0 loses nothing, so the definition used here does not count it. Use the numbers of section 3.

## 6. The other software version (scikit-learn 1.8.0)

- Point rule, false ADAPT: 103, 65, 143 (six types) and 43, 38, 11 (15 types); shares 4.8, 3.0, 6.6 and 3.2, 2.8, 0.8%. Worst types are the same, with shares 11.9, 6.4, 18.9 and 16.7, 12.2, 5.6%.
- KGA with the held-out-type radius: again no false ADAPT. KGA with the usual radius: again 3, 1, 0 and 0, 0, 1.
- Largest wrong-sign share by type 25.6% (defocus_blur, SAR). This equals the ad hoc figure by coincidence; the definition is that of section 3.
- One verdict changes: the t interval for regret on six-type SAR (section 4).

## 7. Cautions that must travel with these numbers

- The point rule had lower regret than both KGA gates on every panel. The interval does not lower regret here.
- The point rule's false ADAPT share pooled over types is moderate: 4.7, 3.0 and 6.3% (six types) and 3.1, 2.8 and 0.8% (15 types).
- The worst type was identified after seeing the outcomes. Its share is a maximum, is biased upwards, and carries no interval. A type has 360 cells (six types) or 90 (15 types).
- The mean loss per false ADAPT of the point rule was 0.31 to 0.70 pp on the six-type grid and 0.52 to 3.40 pp on the 15-type grid.
- KGA with the usual radius already made only 3, 1 and 0 false adaptations on the six-type grid and 0, 0 and 1 on the 15-type grid (the last one with B = 0). The held-out-type radius mainly restores coverage, at a further regret of 0.36, 0.68 and 1.19 pp (six types)
  and 0.04, 0.23 and 0.05 pp (15 types).
- No false ADAPT on 6 or 15 types does not show a zero rate. If types were independent draws, the 95% upper limit for the share of types with at least one would be 39% (k = 6) and 18% (k = 15) (S10).
- The 15-type grid is exploratory: it comes from a campaign in which favourable results were sought. Its SAR configuration is not the reference one, and 89% of its SAR cells do not benefit.
- The held-out-type radius has no exact finite-sample guarantee, and its inclusion by type goes down to 34% (S7).
- Everything is retrospective, on records that had been opened, with one source checkpoint. The five seeds are stream seeds. Nothing is adjusted for multiplicity.
