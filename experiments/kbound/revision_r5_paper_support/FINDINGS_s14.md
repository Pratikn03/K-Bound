# Findings, S14: the cost-weighted gate on the Office-Home records

Retrospective, and not a blind test. The design is in the script's docstring. It was written before the first run and not changed afterwards.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s14_officehome_cost_weighted_gate.py

Run from the repository root; about 50 s with 6 workers. Two runs wrote byte-identical JSON. Output: `results/s14_officehome_cost_weighted_gate.json`.

**Environment.** That of s6's main block: macOS/arm64, Python 3.11.14, numpy 2.3.5, scipy 1.17.1, scikit-learn 1.9.0. The script stops under other versions.

**Rule.** ADAPT iff prediction > radius * (w - 1)/(w + 1), otherwise keep the frozen model. The factor is 0, 2/3 and 19/21 at w = 1, 5, 20.
At w = 1 the gate is the point rule by construction. That row is no evidence for the gate against the point rule.

**Reproduction.** Before anything new was computed, the script reproduced s6's saved numbers for KGA, the point rule, always adapt, always freeze and the per-candidate fixed policy.
This covers both designs, both candidate sets, seed 0 and the ranges over seeds 0-99 (228 values, tolerance 1e-9). The w = 1 gaps and intervals also equal s6's.
KGA here has 66 ADAPT and 366 ABSTAIN decisions on validation-to-test. The tabulated run of the paper (scikit-learn 1.8.0) has 67 and 365.

## Answer

**Weight 5.** In both designs the gate had lower weighted loss than KGA and always freeze. Both intervals exclude zero.
It had higher loss than the point rule, both fixed policies and the tuned margin.
On validation-to-test both intervals exclude zero against the gate for the fixed policy chosen at the same weight (0.400 against 0.889 pp).

**Weight 20, validation-to-test.** The gate had lower loss than KGA and always freeze. Both intervals exclude zero.
It had lower loss than the point rule (1.169 against 2.137 pp), but both intervals include zero.
It was level with the fixed policy chosen at weight 20 (1.169 against 1.172 pp; at 89 of 100 regressor seeds the fixed policy is lower), and above the tuned margin (0.731 pp; only the cell interval excludes zero).

**Weight 20, held-out domain.** The gate had no lower loss than KGA (1.714 against 1.670 pp) and was level with always freeze (1.716 pp). Both intervals include zero in each case.
It was below the point rule (2.265 pp) and both fixed policies, with both intervals including zero. It was above the tuned margin (1.191 pp; only the candidate interval excludes zero).

**Overall.** At weights 5 and 20 the gate was never the rule with the lowest loss. The tuned margin was below it in all four cases.
No difference between the gate and the point rule at weights 5 and 20 is established in either design.

## Is the gate's weighted loss below that of the other rule? (14 candidates)

"yes" = the gate is lower at regressor seed 0; "no" = it is higher. **both** = both 95% intervals exclude zero on that side; "cells only" and "candidates only" = one does; no mark = neither does.

| Design, w | point rule | KGA | always freeze | always adapt | fixed (s6) | fixed at w | tuned margin | tuned margin, held-out cells |
|---|---|---|---|---|---|---|---|---|
| Validation-to-test, 1 | equal | yes **both** | yes **both** | yes (cells only) | yes (cells only) | yes (cells only) | yes **both** | yes **both** |
| Validation-to-test, 5 | no | yes **both** | yes **both** | yes (cells only) | no | no **both** | no (cells only) | no **both** |
| Validation-to-test, 20 | yes | yes **both** | yes **both** | yes **both** | yes (cells only) | yes | no (cells only) | no (cells only) |
| Held-out domain, 1 | equal | yes **both** | yes **both** | yes (cells only) | yes | yes | yes (cells only) | yes **both** |
| Held-out domain, 5 | no (cells only) | yes **both** | yes **both** | yes (cells only) | no (cells only) | no | no (cells only) | no |
| Held-out domain, 20 | yes | no | yes | yes **both** | yes | yes | no (candidates only) | no (candidates only) |

12 candidates (without `labelshift` and `conservative`):

| Design, w | point rule | KGA | always freeze | always adapt | fixed (s6) | fixed at w | tuned margin | tuned margin, held-out cells |
|---|---|---|---|---|---|---|---|---|
| Validation-to-test, 1 | equal | yes **both** | yes **both** | yes (cells only) | yes (cells only) | yes (cells only) | yes **both** | yes **both** |
| Validation-to-test, 5 | no | yes **both** | yes **both** | yes (cells only) | no | no **both** | no (cells only) | no **both** |
| Validation-to-test, 20 | yes | yes **both** | yes **both** | yes (cells only) | yes (cells only) | yes | no (cells only) | no (cells only) |
| Held-out domain, 1 | equal | yes **both** | yes **both** | yes (cells only) | yes | yes | yes (cells only) | yes **both** |
| Held-out domain, 5 | no (cells only) | yes **both** | yes **both** | yes | no (cells only) | no | no (cells only) | no |
| Held-out domain, 20 | yes | no | yes | yes (cells only) | yes | yes | no (candidates only) | no (candidates only) |

The direction is the same as with 14 candidates in every case. The gap to always adapt weakens without the label-shift corrections: at weights 5 and 20 it is not established in either design.

- *fixed (s6)*: per candidate, adapt iff the mean benefit on its validation cells is positive.
- *fixed at w*: per candidate, the action with the smaller weighted loss at w on the same cells. Equal to *fixed (s6)* at w = 1.
- *tuned margin*: ADAPT iff prediction > m. One m per fit (per candidate, and per scored domain when that is held out), from s11's grid, chosen at w on the same cells.
  Half of those cells were also used to fit the predictor.
- *tuned margin, held-out cells*: a sensitivity check added to the design before the run. It tunes m only on the validation cells that the predictor was not fitted on. Those cells also set the radius.

## Counts: ADAPT / non-beneficial ADAPT (B <= 0) / harmful ADAPT (B < 0) / missed gains (490 cells)

| Design, w | gate | point rule | KGA | always freeze | always adapt | fixed (s6) | fixed at w | tuned margin | tuned margin, held-out cells |
|---|---|---|---|---|---|---|---|---|---|
| Validation-to-test, 1 | 393 / 54 / 36 / 11 | 393 / 54 / 36 / 11 | 66 / 0 / 0 / 284 | 0 / 0 / 0 / 350 | 490 / 140 / 117 / 0 | 385 / 60 / 41 / 25 | 385 / 60 / 41 / 25 | 352 / 40 / 24 / 38 | 331 / 37 / 22 / 56 |
| Validation-to-test, 5 | 152 / 7 / 2 / 205 | 393 / 54 / 36 / 11 | 66 / 0 / 0 / 284 | 0 / 0 / 0 / 350 | 490 / 140 / 117 / 0 | 385 / 60 / 41 / 25 | 350 / 38 / 22 / 38 | 340 / 38 / 23 / 48 | 292 / 23 / 11 / 81 |
| Validation-to-test, 20 | 92 / 1 / 0 / 259 | 393 / 54 / 36 / 11 | 66 / 0 / 0 / 284 | 0 / 0 / 0 / 350 | 490 / 140 / 117 / 0 | 385 / 60 / 41 / 25 | 105 / 0 / 0 / 245 | 263 / 14 / 6 / 101 | 240 / 12 / 4 / 122 |
| Held-out domain, 1 | 388 / 58 / 38 / 20 | 388 / 58 / 38 / 20 | 26 / 2 / 1 / 326 | 0 / 0 / 0 / 350 | 490 / 140 / 117 / 0 | 374 / 54 / 36 / 30 | 374 / 54 / 36 / 30 | 369 / 48 / 34 / 29 | 314 / 42 / 33 / 78 |
| Held-out domain, 5 | 144 / 16 / 12 / 222 | 388 / 58 / 38 / 20 | 26 / 2 / 1 / 326 | 0 / 0 / 0 / 350 | 490 / 140 / 117 / 0 | 374 / 54 / 36 / 30 | 296 / 41 / 28 / 95 | 304 / 39 / 28 / 85 | 276 / 35 / 27 / 109 |
| Held-out domain, 20 | 52 / 6 / 5 / 304 | 388 / 58 / 38 / 20 | 26 / 2 / 1 / 326 | 0 / 0 / 0 / 350 | 490 / 140 / 117 / 0 | 374 / 54 / 36 / 30 | 155 / 26 / 20 / 221 | 268 / 27 / 17 / 109 | 233 / 21 / 14 / 138 |

- **Validation-to-test.** At weight 5 the gate made 152 updates, 7 non-beneficial and 2 harmful. KGA made 66, 0 and 0. The point rule made 393, 54 and 36.
  At weight 20 the gate made 92, 1 and 0.
- **Held-out domain.** At weight 5 the gate made 144 updates, 16 non-beneficial and 12 harmful. KGA made 26, 2 and 1. The point rule made 388, 58 and 38.
  At weight 20 the gate made 52, 6 and 5.
- On validation-to-test the fixed policy chosen at weight 20 made 105 updates with none non-beneficial. The gate made 92 with one.

## Weighted loss, pp

14 candidates, 490 cells:

| Design, w | gate | point rule | KGA | always freeze | always adapt | fixed (s6) | fixed at w | tuned margin | tuned margin, held-out cells |
|---|---|---|---|---|---|---|---|---|---|
| Validation-to-test, 1 | 0.138 | 0.138 | 1.299 | 1.716 | 4.118 | 0.230 | 0.230 | 0.195 | 0.253 |
| Validation-to-test, 5 | 0.889 | 0.559 | 1.299 | 1.716 | 20.589 | 0.688 | 0.400 | 0.519 | 0.480 |
| Validation-to-test, 20 | 1.169 | 2.137 | 1.299 | 1.716 | 82.355 | 2.407 | 1.172 | 0.731 | 0.769 |
| Held-out domain, 1 | 0.221 | 0.221 | 1.626 | 1.716 | 4.118 | 0.246 | 0.246 | 0.267 | 0.500 |
| Held-out domain, 5 | 1.201 | 0.651 | 1.635 | 1.716 | 20.589 | 0.610 | 0.917 | 0.815 | 0.943 |
| Held-out domain, 20 | 1.714 | 2.265 | 1.670 | 1.716 | 82.355 | 1.976 | 2.002 | 1.191 | 1.251 |

12 candidates, 420 cells:

| Design, w | gate | point rule | KGA | always freeze | always adapt | fixed (s6) | fixed at w | tuned margin | tuned margin, held-out cells |
|---|---|---|---|---|---|---|---|---|---|
| Validation-to-test, 1 | 0.157 | 0.157 | 1.513 | 1.999 | 0.524 | 0.266 | 0.266 | 0.223 | 0.292 |
| Validation-to-test, 5 | 1.035 | 0.640 | 1.513 | 1.999 | 2.619 | 0.800 | 0.463 | 0.593 | 0.557 |
| Validation-to-test, 20 | 1.361 | 2.453 | 1.513 | 1.999 | 10.476 | 2.806 | 1.364 | 0.813 | 0.895 |
| Held-out domain, 1 | 0.246 | 0.246 | 1.894 | 1.999 | 0.524 | 0.284 | 0.284 | 0.309 | 0.581 |
| Held-out domain, 5 | 1.398 | 0.708 | 1.905 | 1.999 | 2.619 | 0.709 | 1.067 | 0.948 | 1.098 |
| Held-out domain, 20 | 1.996 | 2.439 | 1.946 | 1.999 | 10.476 | 2.302 | 2.332 | 1.386 | 1.457 |

## Paired gaps, other rule minus the gate, pp

Positive favours the gate. Brackets after the gap: range over regressor seeds 0-99, which is not a confidence interval. Intervals: 95% percentile cluster bootstrap, 10,000 replicates,
over the 18 cells (domain x composition x regime) and over candidates. In square brackets after an interval: the number of the 100 seeds at which it lies wholly on the side of the seed-0 gap.
Last column: the number of seeds at which both do. At w = 1 the point rule (gap zero) and *fixed at w* (equal to *fixed (s6)*) are left out.

14 candidates:

| Design, w | Other rule | Gap (seed range) | 18 cells [seeds] | Candidates [seeds] | Seeds with both |
|---|---|---|---|---|---|
| Validation-to-test, 1 | KGA | +1.161 (+1.088 to +1.293) | [+0.822, +1.535] [100] | [+0.797, +1.483] [100] | 100 |
| Validation-to-test, 1 | always freeze | +1.578 (+1.534 to +1.596) | [+1.099, +2.125] [100] | [+1.086, +2.002] [100] | 100 |
| Validation-to-test, 1 | always adapt | +3.980 (+3.936 to +3.998) | [+3.510, +4.445] [100] | [-0.013, +11.270] [24] | 24 |
| Validation-to-test, 1 | fixed (s6) | +0.092 (+0.048 to +0.110) | [+0.020, +0.163] [53] | [-0.034, +0.323] [0] | 0 |
| Validation-to-test, 1 | tuned margin | +0.057 (-0.001 to +0.087) | [+0.006, +0.115] [61] | [+0.020, +0.100] [77] | 61 |
| Validation-to-test, 1 | tuned margin, held-out cells | +0.115 (+0.042 to +0.171) | [+0.048, +0.189] [94] | [+0.043, +0.199] [95] | 93 |
| Validation-to-test, 5 | point rule | -0.330 (-0.505 to -0.307) | [-0.677, +0.015] [95] | [-0.724, +0.224] [3] | 3 |
| Validation-to-test, 5 | KGA | +0.410 (+0.345 to +0.553) | [+0.189, +0.677] [100] | [+0.164, +0.637] [100] | 100 |
| Validation-to-test, 5 | always freeze | +0.827 (+0.731 to +0.880) | [+0.420, +1.315] [100] | [+0.417, +1.224] [100] | 100 |
| Validation-to-test, 5 | always adapt | +19.699 (+19.604 to +19.753) | [+17.177, +22.216] [100] | [-0.084, +56.086] [1] | 1 |
| Validation-to-test, 5 | fixed (s6) | -0.201 (-0.297 to -0.148) | [-0.585, +0.161] [0] | [-0.648, +0.443] [0] | 0 |
| Validation-to-test, 5 | fixed at w | -0.490 (-0.586 to -0.436) | [-0.768, -0.216] [100] | [-0.704, -0.278] [100] | 100 |
| Validation-to-test, 5 | tuned margin | -0.370 (-0.598 to -0.184) | [-0.660, -0.108] [99] | [-0.769, +0.188] [53] | 53 |
| Validation-to-test, 5 | tuned margin, held-out cells | -0.410 (-0.505 to -0.261) | [-0.615, -0.212] [100] | [-0.668, -0.139] [90] | 90 |
| Validation-to-test, 20 | point rule | +0.968 (+0.325 to +0.968) | [-0.091, +2.148] [0] | [-0.512, +3.486] [0] | 0 |
| Validation-to-test, 20 | KGA | +0.130 (-0.044 to +0.243) | [+0.053, +0.224] [88] | [+0.055, +0.220] [88] | 88 |
| Validation-to-test, 20 | always freeze | +0.547 (+0.233 to +0.586) | [+0.280, +0.859] [91] | [+0.246, +0.885] [88] | 88 |
| Validation-to-test, 20 | always adapt | +81.186 (+80.872 to +81.225) | [+70.953, +91.529] [100] | [+2.260, +226.612] [100] | 100 |
| Validation-to-test, 20 | fixed (s6) | +1.239 (+0.925 to +1.278) | [+0.098, +2.466] [79] | [-0.395, +4.115] [0] | 0 |
| Validation-to-test, 20 | fixed at w | +0.003 (-0.311 to +0.042) | [-0.188, +0.223] [0] | [-0.327, +0.310] [0] | 0 |
| Validation-to-test, 20 | tuned margin | -0.438 (-0.777 to -0.249) | [-0.812, -0.017] [96] | [-0.826, +0.042] [81] | 81 |
| Validation-to-test, 20 | tuned margin, held-out cells | -0.400 (-0.818 to -0.343) | [-0.749, -0.004] [98] | [-0.723, +0.044] [84] | 84 |
| Held-out domain, 1 | KGA | +1.404 (+1.269 to +1.459) | [+0.958, +1.908] [100] | [+0.916, +1.820] [100] | 100 |
| Held-out domain, 1 | always freeze | +1.495 (+1.382 to +1.535) | [+1.056, +1.993] [100] | [+0.976, +1.960] [100] | 100 |
| Held-out domain, 1 | always adapt | +3.896 (+3.784 to +3.937) | [+3.380, +4.408] [100] | [-0.030, +11.139] [5] | 5 |
| Held-out domain, 1 | fixed (s6) | +0.024 (-0.088 to +0.065) | [-0.066, +0.106] [0] | [-0.071, +0.157] [0] | 0 |
| Held-out domain, 1 | tuned margin | +0.046 (-0.060 to +0.108) | [+0.004, +0.094] [37] | [-0.013, +0.123] [13] | 12 |
| Held-out domain, 1 | tuned margin, held-out cells | +0.279 (+0.061 to +0.306) | [+0.104, +0.504] [95] | [+0.107, +0.477] [86] | 86 |
| Held-out domain, 5 | point rule | -0.549 (-0.765 to -0.214) | [-1.080, -0.037] [85] | [-1.060, +0.173] [21] | 21 |
| Held-out domain, 5 | KGA | +0.434 (+0.240 to +0.498) | [+0.197, +0.720] [100] | [+0.191, +0.684] [100] | 100 |
| Held-out domain, 5 | always freeze | +0.515 (+0.352 to +0.576) | [+0.253, +0.829] [100] | [+0.222, +0.829] [100] | 100 |
| Held-out domain, 5 | always adapt | +19.388 (+19.225 to +19.449) | [+16.681, +22.099] [100] | [-0.465, +55.842] [0] | 0 |
| Held-out domain, 5 | fixed (s6) | -0.591 (-0.754 to -0.530) | [-1.053, -0.144] [100] | [-1.072, +0.086] [17] | 17 |
| Held-out domain, 5 | fixed at w | -0.284 (-0.447 to -0.223) | [-0.769, +0.166] [2] | [-0.630, +0.129] [0] | 0 |
| Held-out domain, 5 | tuned margin | -0.386 (-0.721 to -0.270) | [-0.711, -0.044] [91] | [-0.726, +0.001] [77] | 77 |
| Held-out domain, 5 | tuned margin, held-out cells | -0.257 (-0.542 to -0.119) | [-0.526, +0.034] [54] | [-0.579, +0.136] [32] | 31 |
| Held-out domain, 20 | point rule | +0.551 (+0.115 to +2.162) | [-0.764, +1.940] [3] | [-1.038, +3.079] [0] | 0 |
| Held-out domain, 20 | KGA | -0.043 (-0.133 to +0.122) | [-0.211, +0.061] [0] | [-0.192, +0.086] [0] | 0 |
| Held-out domain, 20 | always freeze | +0.002 (-0.044 to +0.252) | [-0.197, +0.164] [18] | [-0.228, +0.235] [7] | 7 |
| Held-out domain, 20 | always adapt | +80.641 (+80.595 to +80.891) | [+70.265, +91.079] [100] | [+1.552, +226.135] [100] | 100 |
| Held-out domain, 20 | fixed (s6) | +0.262 (+0.216 to +0.512) | [-0.878, +1.484] [0] | [-1.103, +2.445] [0] | 0 |
| Held-out domain, 20 | fixed at w | +0.288 (+0.242 to +0.538) | [-0.255, +0.913] [0] | [-0.222, +0.815] [4] | 0 |
| Held-out domain, 20 | tuned margin | -0.523 (-0.681 to +0.094) | [-1.134, +0.137] [4] | [-0.939, -0.097] [37] | 4 |
| Held-out domain, 20 | tuned margin, held-out cells | -0.462 (-0.524 to +0.254) | [-0.960, +0.109] [1] | [-0.907, -0.018] [10] | 1 |

12 candidates:

| Design, w | Other rule | Gap (seed range) | 18 cells [seeds] | Candidates [seeds] | Seeds with both |
|---|---|---|---|---|---|
| Validation-to-test, 1 | KGA | +1.356 (+1.269 to +1.508) | [+0.961, +1.792] [100] | [+1.057, +1.604] [100] | 100 |
| Validation-to-test, 1 | always freeze | +1.842 (+1.790 to +1.862) | [+1.285, +2.482] [100] | [+1.440, +2.158] [100] | 100 |
| Validation-to-test, 1 | always adapt | +0.367 (+0.315 to +0.386) | [+0.125, +0.658] [100] | [-0.038, +1.154] [0] | 0 |
| Validation-to-test, 1 | fixed (s6) | +0.109 (+0.057 to +0.128) | [+0.026, +0.192] [53] | [-0.038, +0.379] [0] | 0 |
| Validation-to-test, 1 | tuned margin | +0.066 (-0.001 to +0.102) | [+0.007, +0.135] [61] | [+0.024, +0.113] [77] | 61 |
| Validation-to-test, 1 | tuned margin, held-out cells | +0.136 (+0.049 to +0.200) | [+0.057, +0.223] [94] | [+0.060, +0.225] [96] | 93 |
| Validation-to-test, 5 | point rule | -0.395 (-0.589 to -0.367) | [-0.801, +0.011] [95] | [-0.821, +0.252] [4] | 4 |
| Validation-to-test, 5 | KGA | +0.478 (+0.403 to +0.645) | [+0.221, +0.789] [100] | [+0.211, +0.717] [100] | 100 |
| Validation-to-test, 5 | always freeze | +0.964 (+0.853 to +1.027) | [+0.490, +1.534] [100] | [+0.532, +1.383] [100] | 100 |
| Validation-to-test, 5 | always adapt | +1.584 (+1.473 to +1.647) | [+0.392, +3.043] [100] | [-0.719, +5.655] [0] | 0 |
| Validation-to-test, 5 | fixed (s6) | -0.234 (-0.346 to -0.172) | [-0.683, +0.188] [0] | [-0.736, +0.506] [0] | 0 |
| Validation-to-test, 5 | fixed at w | -0.571 (-0.683 to -0.509) | [-0.896, -0.252] [100] | [-0.792, -0.348] [100] | 100 |
| Validation-to-test, 5 | tuned margin | -0.441 (-0.698 to -0.224) | [-0.781, -0.132] [99] | [-0.875, +0.209] [53] | 53 |
| Validation-to-test, 5 | tuned margin, held-out cells | -0.478 (-0.590 to -0.304) | [-0.718, -0.247] [100] | [-0.761, -0.168] [90] | 90 |
| Validation-to-test, 20 | point rule | +1.092 (+0.379 to +1.092) | [-0.150, +2.480] [0] | [-0.626, +4.038] [0] | 0 |
| Validation-to-test, 20 | KGA | +0.152 (-0.051 to +0.283) | [+0.061, +0.262] [88] | [+0.069, +0.252] [88] | 88 |
| Validation-to-test, 20 | always freeze | +0.638 (+0.272 to +0.684) | [+0.327, +1.002] [91] | [+0.310, +1.004] [88] | 88 |
| Validation-to-test, 20 | always adapt | +9.115 (+8.749 to +9.161) | [+3.914, +15.388] [100] | [-0.364, +25.924] [0] | 0 |
| Validation-to-test, 20 | fixed (s6) | +1.445 (+1.079 to +1.491) | [+0.114, +2.877] [79] | [-0.476, +4.799] [0] | 0 |
| Validation-to-test, 20 | fixed at w | +0.004 (-0.363 to +0.049) | [-0.219, +0.260] [0] | [-0.388, +0.358] [0] | 0 |
| Validation-to-test, 20 | tuned margin | -0.548 (-0.907 to -0.327) | [-0.973, -0.061] [96] | [-0.948, +0.004] [82] | 82 |
| Validation-to-test, 20 | tuned margin, held-out cells | -0.466 (-0.954 to -0.400) | [-0.874, -0.004] [98] | [-0.813, +0.047] [84] | 84 |
| Held-out domain, 1 | KGA | +1.647 (+1.538 to +1.712) | [+1.132, +2.233] [100] | [+1.226, +1.982] [100] | 100 |
| Held-out domain, 1 | always freeze | +1.753 (+1.686 to +1.800) | [+1.244, +2.333] [100] | [+1.300, +2.136] [100] | 100 |
| Held-out domain, 1 | always adapt | +0.277 (+0.211 to +0.325) | [+0.005, +0.598] [27] | [-0.090, +0.946] [0] | 0 |
| Held-out domain, 1 | fixed (s6) | +0.038 (-0.029 to +0.085) | [-0.067, +0.131] [0] | [-0.071, +0.190] [0] | 0 |
| Held-out domain, 1 | tuned margin | +0.062 (-0.011 to +0.136) | [+0.019, +0.114] [63] | [-0.000, +0.149] [33] | 33 |
| Held-out domain, 1 | tuned margin, held-out cells | +0.334 (+0.081 to +0.365) | [+0.136, +0.597] [99] | [+0.154, +0.539] [97] | 97 |
| Held-out domain, 5 | point rule | -0.690 (-0.941 to -0.538) | [-1.282, -0.119] [97] | [-1.180, +0.102] [34] | 34 |
| Held-out domain, 5 | KGA | +0.506 (+0.280 to +0.581) | [+0.230, +0.840] [100] | [+0.241, +0.776] [100] | 100 |
| Held-out domain, 5 | always freeze | +0.601 (+0.410 to +0.672) | [+0.295, +0.967] [100] | [+0.276, +0.945] [100] | 100 |
| Held-out domain, 5 | always adapt | +1.221 (+1.030 to +1.292) | [-0.149, +2.877] [0] | [-1.191, +5.406] [0] | 0 |
| Held-out domain, 5 | fixed (s6) | -0.690 (-0.880 to -0.618) | [-1.228, -0.168] [100] | [-1.196, +0.065] [37] | 37 |
| Held-out domain, 5 | fixed at w | -0.332 (-0.522 to -0.260) | [-0.897, +0.194] [2] | [-0.725, +0.157] [0] | 0 |
| Held-out domain, 5 | tuned margin | -0.451 (-0.842 to -0.315) | [-0.830, -0.051] [91] | [-0.828, +0.003] [76] | 76 |
| Held-out domain, 5 | tuned margin, held-out cells | -0.300 (-0.632 to -0.139) | [-0.614, +0.039] [53] | [-0.661, +0.168] [32] | 32 |
| Held-out domain, 20 | point rule | +0.442 (-0.066 to +1.063) | [-0.983, +1.927] [0] | [-1.315, +3.300] [0] | 0 |
| Held-out domain, 20 | KGA | -0.050 (-0.156 to +0.142) | [-0.246, +0.072] [0] | [-0.223, +0.100] [0] | 0 |
| Held-out domain, 20 | always freeze | +0.003 (-0.051 to +0.294) | [-0.230, +0.191] [18] | [-0.267, +0.271] [7] | 7 |
| Held-out domain, 20 | always adapt | +8.480 (+8.426 to +8.771) | [+3.172, +14.901] [100] | [-1.160, +25.413] [0] | 0 |
| Held-out domain, 20 | fixed (s6) | +0.306 (+0.252 to +0.597) | [-1.025, +1.732] [0] | [-1.290, +2.845] [0] | 0 |
| Held-out domain, 20 | fixed at w | +0.336 (+0.282 to +0.627) | [-0.297, +1.065] [0] | [-0.244, +0.937] [5] | 0 |
| Held-out domain, 20 | tuned margin | -0.610 (-0.794 to +0.110) | [-1.324, +0.160] [4] | [-1.085, -0.134] [39] | 4 |
| Held-out domain, 20 | tuned margin, held-out cells | -0.539 (-0.612 to +0.296) | [-1.120, +0.127] [1] | [-1.051, -0.035] [10] | 1 |

Some signs depend on the regressor seed (14 candidates):

- Validation-to-test, weight 20, KGA: the gap favours the gate at 93 of 100 seeds and KGA at 7. Both intervals exclude zero in the gate's favour at 88.
- Validation-to-test, weight 20, *fixed at w*: the gap slightly favours the gate at seed 0, but it favours the fixed policy at 89 of 100 seeds. The "yes" in the table should not be read as an advantage.
- Held-out domain, weight 20, KGA: the gap favours KGA at seed 0, but it favours the gate at 61 seeds and KGA at 38 (one tie).
- At weight 5 the sign of every gap is the same at all 100 seeds in both designs.

## Full form of the threshold

With the threshold max{radius*(w-1)/(w+1), radius - 1/(2w)} no decision differs from the short form, in either design, at any weight or regressor seed.
The forms can differ only for a radius above 0.5, 0.3 and 0.2625 at w = 1, 5 and 20. At seed 0 the largest radius is 0.119 on validation-to-test and 0.102 with the domain held out.

**Correction.** On the benefit scale, on which the prediction and the radius of this gate live, the full form of Proposition S11 is max{radius*(w-1)/(w+1), radius - d/w}, where d is the disagreement rate of the cell: the benefit is capped at d, not at 1/2. No stored feature gives d for these cells, so the full form was not evaluated. The comparison reported earlier in this file used radius - 1/(2w), which is the cap of the margin scale and equals the benefit-scale term only when d = 1/2; it shows only that this looser cap never binds here, not that the short and the full form agree. The short form does not depend on the scale and is unaffected (correction after an independent review of the paper's Section S24.4, 27 December 2026).

## Limits

- The analysis is retrospective.
- The Office-Home panel was chosen after saved records had been examined, and the losses of the other rules on these records were already known. The test is not blind.
- There is one source checkpoint and there are three target domains. No interval covers a new checkpoint or a new domain.
- There is no adjustment for multiplicity.
- The weights 5 and 20 are the two used in the paper's harm-weight study and were fixed before this run.
- Each interval covers one source of variation, cells or candidates, and not both. The 18 cells share three domains and one image pool per domain.
- The proposition concerns a declared worst-case budget. The radius is a 90% quantile of past residuals, and with the domain held out its inclusion was 80%, below the nominal 90% (FINDINGS_s6.md). These average losses do not test the proposition.

## Supported

- "On Office-Home at harm weight 5 the cost-weighted gate had a lower weighted loss than KGA and than always freeze in both designs, and both intervals exclude zero."
- "On validation-to-test at harm weight 20 the same holds; with the scored domain held out it does not."
- "At harm weight 5 a fixed policy per candidate chosen at the same weight had a lower weighted loss than the gate: 0.400 against 0.889 points on validation-to-test (both intervals exclude zero) and 0.917 against 1.201 with the domain held out (neither does)."

## Not supported

- That the gate has a lower weighted loss than the point rule on this natural shift. At weight 5 it was higher; at weight 20 it was lower and both intervals include zero.
- That the gate has a lower weighted loss than a simple tuned alternative at weights 5 or 20.
- That the gate's gain over KGA carries over to an unseen domain at weight 20.
- Counting w = 1 as evidence for the gate.
