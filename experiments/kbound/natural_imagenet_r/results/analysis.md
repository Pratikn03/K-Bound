# ImageNet-R study of the K-Bound gate: analysis

All quantities follow PROTOCOL_v1.md, sections 6 to 8. Points are percentage points of accuracy.

## Verdicts

- Verdicts of the primary gate (D2): Tent: INCONCLUSIVE; EATA: NOT INFORMATIVE; SAR: NOT INFORMATIVE.
- The sentence 'KGA selected useful updates on ImageNet-R' may NOT be written; the paper gives the three verdicts by name and makes no general statement.

| Candidate | Gate | Verdict | Better fixed policy | Primary gap | (a) | (b) | (c) |
|---|---|---|---|---|---|---|---|
| Tent | KGA, usual radius (D2, primary) | INCONCLUSIVE | always freeze | +0.322 | fails | fails | holds |
| Tent | KGA, radius from held-out groups (D3), secondary | INCONCLUSIVE | always freeze | +0.337 | fails | fails | holds |
| Tent | KGA, scaled radius (DS), secondary | INCONCLUSIVE | always freeze | +0.342 | fails | fails | fails |
| EATA | KGA, usual radius (D2, primary) | NOT INFORMATIVE | always adapt | -0.574 | fails | holds | fails |
| EATA | KGA, radius from held-out groups (D3), secondary | NOT INFORMATIVE | always adapt | -1.913 | fails | holds | holds |
| EATA | KGA, scaled radius (DS), secondary | NOT INFORMATIVE | always adapt | -2.133 | fails | fails | fails |
| SAR | KGA, usual radius (D2, primary) | NOT INFORMATIVE | always adapt | -0.863 | fails | holds | fails |
| SAR | KGA, radius from held-out groups (D3), secondary | NOT INFORMATIVE | always adapt | -1.734 | fails | holds | holds |
| SAR | KGA, scaled radius (DS), secondary | NOT INFORMATIVE | always adapt | -0.543 | fails | holds | fails |

### Accuracy on the same cells (%)

| Candidate | always freeze | always adapt | KGA (D2) | KGA (D3) | KGA (DS) | statistics replacement alone |
|---|---|---|---|---|---|---|
| Tent | 32.59 | 25.66 | 32.91 | 32.93 | 32.93 | 36.42 |
| EATA | 32.59 | 36.26 | 35.68 | 34.35 | 34.13 | 36.42 |
| SAR | 32.59 | 35.69 | 34.83 | 33.96 | 35.15 | 36.42 |

### Is the benchmark mixed? (7.2, decided first)

| Candidate | Mixed | B > 0 | B = 0 | B < 0 | Clearly helpful (types) | Clearly harmful (types) | What failed |
|---|---|---|---|---|---|---|---|
| Tent | yes | 81 | 5 | 202 | 42 (8) | 150 (12) | nothing |
| EATA | no | 243 | 2 | 43 | 148 (10) | 18 (1) | (i) 43 of 288 cells have B < 0, 1 fewer than the 44 required; (ii) 18 cells are clearly harmful, 11 fewer than the 29 required; (iii) the clearly harmful cells come from 1 types, 4 are required |
| SAR | no | 223 | 4 | 61 | 138 (11) | 26 (5) | (ii) 26 cells are clearly harmful, 3 fewer than the 29 required |

The share of helpful cells is a property of the chosen design (5.3), not an estimate of how often adaptation helps.

### Rounding check (disclosure only, changes no verdict)

The gates fitted again on the stored single-precision values instead of whole image counts:

| Candidate | Gate | ADAPT decisions that differ | ADAPT | False ADAPT | Regret (points) | Inclusion (%) | Verdict it would give | Verdict above |
|---|---|---|---|---|---|---|---|---|
| Tent | D2 | 1 | 12 | 0 | 0.825 | 85.4 | INCONCLUSIVE | INCONCLUSIVE |
| Tent | D3 | 0 | 12 | 0 | 0.825 | 89.9 | INCONCLUSIVE | INCONCLUSIVE |
| Tent | DS | 3 | 9 | 0 | 0.884 | 85.8 | INCONCLUSIVE | INCONCLUSIVE |
| EATA | D2 | 5 | 150 | 5 | 1.067 | 69.4 | NOT INFORMATIVE | NOT INFORMATIVE |
| EATA | D3 | 5 | 67 | 3 | 2.429 | 88.9 | NOT INFORMATIVE | NOT INFORMATIVE |
| EATA | DS | 18 | 115 | 21 | 2.677 | 70.1 | NOT INFORMATIVE | NOT INFORMATIVE |
| SAR | D2 | 7 | 104 | 6 | 1.655 | 77.4 | NOT INFORMATIVE | NOT INFORMATIVE |
| SAR | D3 | 0 | 42 | 0 | 2.527 | 92.0 | NOT INFORMATIVE | NOT INFORMATIVE |
| SAR | DS | 11 | 142 | 10 | 1.171 | 68.4 | NOT INFORMATIVE | NOT INFORMATIVE |

## Statements that must accompany the results

- Tent: INCONCLUSIVE with the primary gate (D2).
- Tent: the better fixed policy on these cells is always freeze; the primary gap is +0.322 points; the gap against the fixed policy per setting is +0.036 points.
- Tent: mean accuracy of always freeze 32.59%, always adapt 25.66%, KGA 32.91%, statistics replacement alone 36.42%; statistics replacement alone, without any gradient step, is at least as accurate as KGA.
- Tent: the gap against always freeze changes its sign when one of these types is left out: embroidery.
- Tent: the gap against the fixed policy per setting changes its sign when one of these types is left out: embroidery, graphic, origami, sculpture, videogame.
- EATA: NOT INFORMATIVE with the primary gate (D2).
- EATA: no claim about selection is made, whatever the regret, because the benchmark is not mixed: (i) 43 of 288 cells have B < 0, 1 fewer than the 44 required; (ii) 18 cells are clearly harmful, 11 fewer than the 29 required; (iii) the clearly harmful cells come from 1 types, 4 are required.
- EATA: the better fixed policy on these cells is always adapt; the primary gap is -0.574 points; the gap against the fixed policy per setting is -0.574 points.
- EATA: inclusion is 69.1%, below the accepted band of 85% to 100%. The paper had already found that the usual radius covers too little on unseen shift types; this confirms the known limit.
- EATA: mean accuracy of always freeze 32.59%, always adapt 36.26%, KGA 35.68%, statistics replacement alone 36.42%; statistics replacement alone, without any gradient step, is at least as accurate as KGA.
- SAR: NOT INFORMATIVE with the primary gate (D2).
- SAR: no claim about selection is made, whatever the regret, because the benchmark is not mixed: (ii) 26 cells are clearly harmful, 3 fewer than the 29 required.
- SAR: the better fixed policy on these cells is always adapt; the primary gap is -0.863 points; the gap against the fixed policy per setting is -0.863 points.
- SAR: inclusion is 77.4%, below the accepted band of 85% to 100%. The paper had already found that the usual radius covers too little on unseen shift types; this confirms the known limit.
- SAR: mean accuracy of always freeze 32.59%, always adapt 35.69%, KGA 34.83%, statistics replacement alone 36.42%; statistics replacement alone, without any gradient step, is at least as accurate as KGA.
- The three candidates share streams and pools, so agreement between them is not independent confirmation.
- The learning rate was chosen to obtain both helpful and harmful cells; the share of helpful cells is a property of the design and does not estimate how often adaptation helps on ImageNet-R or in use.
- Fixed in advance according to our records, not pre-registered; earlier use of ImageNet-R in this project is disclosed in protocol 1.6.
- Intervals treat the rendition type as the unit, hold decisions fixed, are not adjusted for multiplicity, and with 12 types can cover less than 95%.
- No prospective guarantee: exchangeability between calibration and scored cells is not established for an unseen rendition type.
- One source model, one dataset, three adapters; natural images with constructed streams, a stress test and not a deployment.

## Cells with a non-finite feature (3.12)

0 cells.

## Pilot shares for S1 and S2 (from LOCK part 1)

```
{
 "criterion": "protocol 5.3: smallest average distance of the share of cells with B > 0 from 0.5; S1 if equal",
 "cells": 81,
 "cells_per_variant_and_candidate": 18,
 "share_of_cells_with_B_above_0": {
  "S1": {
   "tent": "5/18",
   "eata": "17/18",
   "sar": "16/18"
  },
  "S2": {
   "tent": "4/18",
   "eata": "17/18",
   "sar": "14/18"
  }
 },
 "average_distance_from_one_half": {
  "S1": 0.35185185185185186,
  "S2": 0.3333333333333333
 },
 "averages_equal": false,
 "variant": "S2",
 "aggressive_learning_rate": 0.004,
 "pilot_records_sha256": "7689995834982ba48491a187c86f5d8dcbf3b3f588b215023a62bd45c896aeec"
}
```

## Tent

### Rules

| Rule | Regret (points) | ADAPT | False ADAPT | % of ADAPT | % of cells | Clearly harmful | Loss, w = 5 | Loss, w = 20 | Accuracy (%) |
|---|---|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | 0.839 | 11 (3.8%) | 0 | 0.0 | 0.0 | 0 | 0.839 | 0.839 | 32.91 |
| 2. KGA, radius from held-out groups (D3) | 0.825 | 12 (4.2%) | 0 | 0.0 | 0.0 | 0 | 0.825 | 0.825 | 32.93 |
| 3. KGA, scaled radius (DS) | 0.819 | 12 (4.2%) | 0 | 0.0 | 0.0 | 0 | 0.819 | 0.819 | 32.93 |
| 4. point rule, D2 prediction | 0.312 | 73 (25.3%) | 18 | 24.7 | 6.2 | 1 | 0.670 | 2.011 | 33.44 |
| 4. point rule, D3 prediction | 0.339 | 77 (26.7%) | 22 | 28.6 | 7.6 | 4 | 0.891 | 2.961 | 33.41 |
| 4. point rule, DS prediction | 0.366 | 71 (24.7%) | 18 | 25.4 | 6.2 | 4 | 0.818 | 2.510 | 33.39 |
| 5. always adapt | 8.089 | 288 (100.0%) | 207 | 71.9 | 71.9 | 150 | 40.443 | 161.771 | 25.66 |
| 6. always freeze | 1.161 | 0 (0.0%) | 0 | undefined | 0.0 | 0 | 1.161 | 1.161 | 32.59 |
| 7. fixed policy per candidate | 1.161 | 0 (0.0%) | 0 | undefined | 0.0 | 0 | 1.161 | 1.161 | 32.59 |
| 8. fixed policy per setting | 0.876 | 138 (47.9%) | 66 | 47.8 | 22.9 | 19 | 3.546 | 13.559 | 32.88 |
| 9. confidence gate | 5.633 | 148 (51.4%) | 118 | 79.7 | 41.0 | 96 | 25.147 | 98.324 | 28.12 |
| 10. entropy gate | 5.476 | 142 (49.3%) | 115 | 81.0 | 39.9 | 91 | 23.948 | 93.219 | 28.28 |
| 11. drift/KL gate | 1.150 | 2 (0.7%) | 1 | 50.0 | 0.3 | 0 | 1.164 | 1.216 | 32.60 |
| 12. ATC-style gate | 5.054 | 114 (39.6%) | 95 | 83.3 | 33.0 | 81 | 21.460 | 82.984 | 28.70 |
| 13. tuned threshold, confidence drop | 1.161 | 0 (0.0%) | 0 | undefined | 0.0 | 0 | 1.161 | 1.161 | 32.59 |
| 14. tuned threshold, entropy drop | 1.296 | 7 (2.4%) | 7 | 100.0 | 2.4 | 5 | 1.834 | 3.852 | 32.46 |
| 15. tuned threshold, marginal KL | 1.463 | 46 (16.0%) | 38 | 82.6 | 13.2 | 11 | 2.907 | 8.324 | 32.29 |
| 16. tuned threshold, pbal drop | 0.749 | 53 (18.4%) | 21 | 39.6 | 7.3 | 8 | 1.857 | 6.010 | 33.00 |
| 17. cost-weighted gate, w = 5 | 0.764 | 15 (5.2%) | 1 | 6.7 | 0.3 | 0 | 0.788 | 0.879 | 32.99 |
| 17. cost-weighted gate, w = 20 | 0.825 | 12 (4.2%) | 0 | 0.0 | 0.0 | 0 | 0.825 | 0.825 | 32.93 |
| Disclosure only: constant radius of the DS fit | 1.161 | 0 (0.0%) | 0 | undefined | 0.0 | 0 | 1.161 | 1.161 | 32.59 |

### KGA gates

| Gate | ADAPT | FREEZE | ABSTAIN | No decision | Inclusion (%) | Inclusion by type, range (%) | Mean radius (points) |
|---|---|---|---|---|---|---|---|
| KGA, usual radius (D2, primary) | 11 | 122 | 155 | 0 | 85.4 | 54.2 to 100.0 | 6.16 |
| KGA, radius from held-out groups (D3) | 12 | 122 | 154 | 0 | 89.9 | 45.8 to 100.0 | 7.08 |
| KGA, scaled radius (DS) | 12 | 104 | 172 | 0 | 84.7 | 50.0 to 100.0 | 9.05 |
| Disclosure only: constant radius of the DS fit | 0 | 122 | 166 | 0 | 83.7 | 33.3 to 100.0 | 6.71 |

D2, fitting cells / residuals / rank used, over the scored types: 184 / 80 / 73.
D3, fitting cells / residuals / rank used, over the scored types: 264 / 264 / 239.
DS, fitting cells / residuals / rank used, over the scored types: 132 / 66 / 61.

### Gaps: other rule minus KGA, usual radius (D2, primary) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 2. KGA, radius from held-out groups (D3) | -0.015 | [-0.044, +0.000] | [-0.047, +0.018] | no | 0/12 | [-0.016, +0.000] | embroidery |
| 3. KGA, scaled radius (DS) | -0.020 | [-0.065, +0.005] | [-0.068, +0.028] | no | 1/12 | [-0.024, +0.002] | tattoo |
| 4. point rule, D2 prediction | -0.527 | [-1.107, -0.059] | [-1.153, +0.099] | no | 5/12 | [-0.605, -0.295] | none |
| 4. point rule, D3 prediction | -0.501 | [-1.091, -0.029] | [-1.130, +0.128] | no | 4/12 | [-0.597, -0.266] | none |
| 4. point rule, DS prediction | -0.473 | [-1.077, +0.020] | [-1.125, +0.179] | no | 3/12 | [-0.564, -0.236] | none |
| 5. always adapt | +7.249 | [+4.771, +9.637] | [+4.360, +10.139] | yes | 11/12 | [+6.436, +7.975] | none |
| 6. always freeze | +0.322 | [+0.000, +0.966] | [-0.387, +1.031] | no | 1/12 | [+0.000, +0.351] | embroidery |
| 7. fixed policy per candidate | +0.322 | [+0.000, +0.966] | [-0.387, +1.031] | no | 1/12 | [+0.000, +0.351] | embroidery |
| 8. fixed policy per setting | +0.036 | [-0.941, +1.020] | [-1.123, +1.196] | no | 6/12 | [-0.293, +0.352] | embroidery, graphic, origami, sculpture, videogame |
| 9. confidence gate | +4.793 | [+3.180, +6.339] | [+2.957, +6.630] | yes | 11/12 | [+4.449, +5.248] | none |
| 10. entropy gate | +4.636 | [+3.223, +6.069] | [+2.968, +6.304] | yes | 12/12 | [+4.277, +4.991] | none |
| 11. drift/KL gate | +0.311 | [-0.034, +0.966] | [-0.401, +1.022] | no | 1/12 | [-0.012, +0.351] | embroidery |
| 12. ATC-style gate | +4.214 | [+2.611, +5.750] | [+2.384, +6.045] | yes | 11/12 | [+3.886, +4.647] | none |
| 13. tuned threshold, confidence drop | +0.322 | [+0.000, +0.966] | [-0.387, +1.031] | no | 1/12 | [+0.000, +0.351] | embroidery |
| 14. tuned threshold, entropy drop | +0.457 | [+0.043, +1.122] | [-0.243, +1.157] | no | 4/12 | [+0.147, +0.498] | none |
| 15. tuned threshold, marginal KL | +0.623 | [+0.091, +1.335] | [-0.131, +1.377] | no | 5/12 | [+0.329, +0.692] | none |
| 16. tuned threshold, pbal drop | -0.090 | [-0.719, +0.378] | [-0.755, +0.575] | no | 3/12 | [-0.216, +0.183] | tattoo |
| 17. cost-weighted gate, w = 5 | -0.076 | [-0.209, +0.000] | [-0.222, +0.071] | no | 0/12 | [-0.082, -0.009] | none |
| 17. cost-weighted gate, w = 20 | -0.015 | [-0.044, +0.000] | [-0.047, +0.018] | no | 0/12 | [-0.016, +0.000] | embroidery |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -0.051 | [-0.201, +0.047] | [-0.205, +0.103] | no | 1/12 | [-0.073, +0.017] | tattoo |
| 17. cost-weighted gate, w = 20 | -0.015 | [-0.044, +0.000] | [-0.047, +0.018] | no | 0/12 | [-0.016, +0.000] | embroidery |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -0.267 | [-2.085, +1.592] | [-2.467, +1.933] | no | 5/12 | [-0.956, +0.333] | sticker, tattoo |
| mild: 6. always freeze | +0.644 | [+0.000, +1.932] | [-0.774, +2.062] | no | 1/12 | [+0.000, +0.703] | embroidery |
| aggressive: 5. always adapt | +14.766 | [+11.335, +18.045] | [+10.804, +18.727] | yes | 12/12 | [+13.828, +15.646] | none |
| aggressive: 6. always freeze | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | no | 0/12 | [+0.000, +0.000] | none |

### Gaps: other rule minus KGA, radius from held-out groups (D3) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | +0.015 | [+0.000, +0.044] | [-0.018, +0.047] | no | 1/12 | [+0.000, +0.016] | embroidery |
| 3. KGA, scaled radius (DS) | -0.005 | [-0.065, +0.049] | [-0.068, +0.057] | no | 1/12 | [-0.024, +0.018] | tattoo |
| 4. point rule, D2 prediction | -0.512 | [-1.095, -0.036] | [-1.145, +0.121] | no | 5/12 | [-0.589, -0.278] | none |
| 4. point rule, D3 prediction | -0.486 | [-1.081, -0.006] | [-1.121, +0.149] | no | 4/12 | [-0.580, -0.250] | none |
| 4. point rule, DS prediction | -0.458 | [-1.064, +0.039] | [-1.114, +0.198] | no | 4/12 | [-0.548, -0.220] | none |
| 5. always adapt | +7.264 | [+4.801, +9.643] | [+4.385, +10.142] | yes | 11/12 | [+6.452, +7.991] | none |
| 6. always freeze | +0.337 | [+0.000, +1.010] | [-0.404, +1.078] | no | 1/12 | [+0.000, +0.367] | embroidery |
| 7. fixed policy per candidate | +0.337 | [+0.000, +1.010] | [-0.404, +1.078] | no | 1/12 | [+0.000, +0.367] | embroidery |
| 8. fixed policy per setting | +0.051 | [-0.931, +1.048] | [-1.119, +1.221] | no | 6/12 | [-0.277, +0.368] | embroidery, graphic, origami, sculpture, videogame |
| 9. confidence gate | +4.808 | [+3.185, +6.360] | [+2.971, +6.646] | yes | 11/12 | [+4.465, +5.264] | none |
| 10. entropy gate | +4.651 | [+3.231, +6.085] | [+2.976, +6.326] | yes | 12/12 | [+4.294, +5.007] | none |
| 11. drift/KL gate | +0.326 | [-0.034, +1.010] | [-0.418, +1.069] | no | 1/12 | [-0.012, +0.367] | embroidery |
| 12. ATC-style gate | +4.229 | [+2.616, +5.766] | [+2.391, +6.067] | yes | 11/12 | [+3.902, +4.663] | none |
| 13. tuned threshold, confidence drop | +0.337 | [+0.000, +1.010] | [-0.404, +1.078] | no | 1/12 | [+0.000, +0.367] | embroidery |
| 14. tuned threshold, entropy drop | +0.471 | [+0.043, +1.166] | [-0.260, +1.203] | no | 4/12 | [+0.147, +0.514] | none |
| 15. tuned threshold, marginal KL | +0.638 | [+0.091, +1.377] | [-0.144, +1.420] | no | 5/12 | [+0.329, +0.708] | none |
| 16. tuned threshold, pbal drop | -0.076 | [-0.714, +0.398] | [-0.743, +0.592] | no | 3/12 | [-0.200, +0.199] | tattoo |
| 17. cost-weighted gate, w = 5 | -0.061 | [-0.201, +0.018] | [-0.210, +0.088] | no | 1/12 | [-0.073, +0.007] | tattoo |
| 17. cost-weighted gate, w = 20 | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | no | 0/12 | [+0.000, +0.000] | none |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -0.036 | [-0.201, +0.091] | [-0.204, +0.131] | no | 1/12 | [-0.073, +0.033] | tattoo |
| 17. cost-weighted gate, w = 20 | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | no | 0/12 | [+0.000, +0.000] | none |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -0.238 | [-2.059, +1.629] | [-2.438, +1.963] | no | 5/12 | [-0.924, +0.366] | sticker, tattoo |
| mild: 6. always freeze | +0.674 | [+0.000, +2.021] | [-0.809, +2.156] | no | 1/12 | [+0.000, +0.735] | embroidery |
| aggressive: 5. always adapt | +14.766 | [+11.335, +18.045] | [+10.804, +18.727] | yes | 12/12 | [+13.828, +15.646] | none |
| aggressive: 6. always freeze | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | no | 0/12 | [+0.000, +0.000] | none |

### Gaps: other rule minus KGA, scaled radius (DS) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | +0.020 | [-0.005, +0.065] | [-0.028, +0.068] | no | 1/12 | [-0.002, +0.024] | tattoo |
| 2. KGA, radius from held-out groups (D3) | +0.005 | [-0.049, +0.065] | [-0.057, +0.068] | no | 1/12 | [-0.018, +0.024] | tattoo |
| 4. point rule, D2 prediction | -0.507 | [-1.043, -0.062] | [-1.093, +0.080] | no | 5/12 | [-0.583, -0.296] | none |
| 4. point rule, D3 prediction | -0.481 | [-1.027, -0.030] | [-1.070, +0.108] | no | 4/12 | [-0.575, -0.268] | none |
| 4. point rule, DS prediction | -0.453 | [-1.017, +0.018] | [-1.067, +0.161] | no | 3/12 | [-0.543, -0.238] | none |
| 5. always adapt | +7.269 | [+4.817, +9.650] | [+4.405, +10.134] | yes | 11/12 | [+6.457, +7.973] | none |
| 6. always freeze | +0.342 | [+0.000, +0.983] | [-0.360, +1.044] | no | 2/12 | [+0.024, +0.373] | none |
| 7. fixed policy per candidate | +0.342 | [+0.000, +0.983] | [-0.360, +1.044] | no | 2/12 | [+0.024, +0.373] | none |
| 8. fixed policy per setting | +0.056 | [-0.887, +1.023] | [-1.074, +1.186] | no | 6/12 | [-0.271, +0.350] | embroidery, origami, sculpture, videogame |
| 9. confidence gate | +4.813 | [+3.216, +6.346] | [+2.997, +6.630] | yes | 11/12 | [+4.471, +5.270] | none |
| 10. entropy gate | +4.656 | [+3.267, +6.076] | [+3.011, +6.302] | yes | 12/12 | [+4.299, +4.989] | none |
| 11. drift/KL gate | +0.331 | [-0.023, +0.983] | [-0.374, +1.036] | no | 2/12 | [+0.011, +0.373] | none |
| 12. ATC-style gate | +4.234 | [+2.650, +5.750] | [+2.422, +6.046] | yes | 11/12 | [+3.908, +4.669] | none |
| 13. tuned threshold, confidence drop | +0.342 | [+0.000, +0.983] | [-0.360, +1.044] | no | 2/12 | [+0.024, +0.373] | none |
| 14. tuned threshold, entropy drop | +0.477 | [+0.065, +1.138] | [-0.215, +1.168] | no | 5/12 | [+0.170, +0.520] | none |
| 15. tuned threshold, marginal KL | +0.643 | [+0.115, +1.344] | [-0.101, +1.388] | no | 6/12 | [+0.352, +0.714] | none |
| 16. tuned threshold, pbal drop | -0.070 | [-0.654, +0.378] | [-0.692, +0.552] | no | 3/12 | [-0.194, +0.181] | tattoo |
| 17. cost-weighted gate, w = 5 | -0.056 | [-0.146, +0.000] | [-0.155, +0.044] | no | 0/12 | [-0.061, -0.011] | none |
| 17. cost-weighted gate, w = 20 | +0.005 | [-0.049, +0.065] | [-0.057, +0.068] | no | 1/12 | [-0.018, +0.024] | tattoo |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -0.031 | [-0.135, +0.042] | [-0.138, +0.075] | no | 1/12 | [-0.049, +0.015] | tattoo |
| 17. cost-weighted gate, w = 20 | +0.005 | [-0.049, +0.065] | [-0.057, +0.068] | no | 1/12 | [-0.018, +0.024] | tattoo |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -0.227 | [-1.974, +1.595] | [-2.372, +1.917] | no | 5/12 | [-0.913, +0.330] | sticker, tattoo |
| mild: 6. always freeze | +0.684 | [+0.000, +1.965] | [-0.721, +2.089] | no | 2/12 | [+0.047, +0.746] | none |
| aggressive: 5. always adapt | +14.766 | [+11.335, +18.045] | [+10.804, +18.727] | yes | 12/12 | [+13.828, +15.646] | none |
| aggressive: 6. always freeze | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | no | 0/12 | [+0.000, +0.000] | none |

### Results by rendition type (D2)

| Type | Helpful / zero / harmful | Regret KGA | Regret always adapt | Regret always freeze | Regret per-setting policy | ADAPT | False ADAPT | Inclusion (%) | Mean radius |
|---|---|---|---|---|---|---|---|---|---|
| embroidery | 13 / 0 / 11 | 0.302 | 2.667 | 4.167 | 2.167 | 11 | 0 | 95.8 | 7.60 |
| graffiti | 11 / 2 / 11 | 1.271 | 4.771 | 1.271 | 0.000 | 0 | 0 | 91.7 | 6.45 |
| graphic | 2 / 0 / 22 | 0.042 | 9.406 | 0.042 | 0.656 | 0 | 0 | 100.0 | 6.53 |
| misc | 4 / 0 / 20 | 0.448 | 8.365 | 0.448 | 0.594 | 0 | 0 | 83.3 | 5.39 |
| origami | 2 / 1 / 21 | 0.073 | 8.677 | 0.073 | 0.990 | 0 | 0 | 70.8 | 5.43 |
| painting | 8 / 1 / 15 | 1.094 | 10.188 | 1.094 | 0.208 | 0 | 0 | 95.8 | 6.50 |
| sculpture | 1 / 0 / 23 | 0.052 | 10.198 | 0.052 | 1.135 | 0 | 0 | 95.8 | 5.24 |
| sketch | 4 / 1 / 19 | 0.667 | 11.302 | 0.667 | 0.615 | 0 | 0 | 66.7 | 5.55 |
| sticker | 12 / 0 / 12 | 1.708 | 5.062 | 1.708 | 0.000 | 0 | 0 | 100.0 | 5.57 |
| tattoo | 14 / 0 / 10 | 3.771 | 3.031 | 3.771 | 0.333 | 0 | 0 | 79.2 | 6.50 |
| toy | 10 / 0 / 14 | 0.646 | 7.198 | 0.646 | 0.156 | 0 | 0 | 91.7 | 6.46 |
| videogame | 0 / 0 / 24 | 0.000 | 16.198 | 0.000 | 3.656 | 0 | 0 | 54.2 | 6.74 |

### Descriptive table (no test)

| Factor | Level | Cells | B > 0 | B = 0 | B < 0 | Clearly helpful | Clearly harmful | abs(B) > 2 points | Mean B | Statistics part (a_bn - a0) | Update part (aA - a_bn) | update_norm = 0 | Non-finite feature |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | all | 288 | 81 (28%) | 5 (2%) | 202 (70%) | 42 (15%) | 150 (52%) | 220 (76%) | -6.93 | +3.83 | -10.76 | 0 | 0 |
| type | embroidery | 24 | 13 (54%) | 0 (0%) | 11 (46%) | 12 (50%) | 7 (29%) | 21 (88%) | +1.50 | +11.19 | -9.69 | 0 | 0 |
| type | graffiti | 24 | 11 (46%) | 2 (8%) | 11 (46%) | 5 (21%) | 10 (42%) | 19 (79%) | -3.50 | +4.65 | -8.15 | 0 | 0 |
| type | graphic | 24 | 2 (8%) | 0 (0%) | 22 (92%) | 0 (0%) | 13 (54%) | 14 (58%) | -9.36 | +1.75 | -11.11 | 0 | 0 |
| type | misc | 24 | 4 (17%) | 0 (0%) | 20 (83%) | 1 (4%) | 13 (54%) | 17 (71%) | -7.92 | +2.25 | -10.17 | 0 | 0 |
| type | origami | 24 | 2 (8%) | 1 (4%) | 21 (88%) | 0 (0%) | 15 (62%) | 16 (67%) | -8.60 | +1.47 | -10.07 | 0 | 0 |
| type | painting | 24 | 8 (33%) | 1 (4%) | 15 (62%) | 5 (21%) | 12 (50%) | 18 (75%) | -9.09 | +3.86 | -12.96 | 0 | 0 |
| type | sculpture | 24 | 1 (4%) | 0 (0%) | 23 (96%) | 0 (0%) | 17 (71%) | 18 (75%) | -10.15 | +0.56 | -10.71 | 0 | 0 |
| type | sketch | 24 | 4 (17%) | 1 (4%) | 19 (79%) | 1 (4%) | 12 (50%) | 17 (71%) | -10.64 | +5.12 | -15.76 | 0 | 0 |
| type | sticker | 24 | 12 (50%) | 0 (0%) | 12 (50%) | 6 (25%) | 11 (46%) | 19 (79%) | -3.35 | +7.94 | -11.29 | 0 | 0 |
| type | tattoo | 24 | 14 (58%) | 0 (0%) | 10 (42%) | 11 (46%) | 8 (33%) | 20 (83%) | +0.74 | +9.13 | -8.39 | 0 | 0 |
| type | toy | 24 | 10 (42%) | 0 (0%) | 14 (58%) | 1 (4%) | 12 (50%) | 17 (71%) | -6.55 | +3.01 | -9.56 | 0 | 0 |
| type | videogame | 24 | 0 (0%) | 0 (0%) | 24 (100%) | 0 (0%) | 20 (83%) | 24 (100%) | -16.20 | -4.99 | -11.21 | 0 | 0 |
| batch | 8 | 144 | 37 (26%) | 4 (3%) | 103 (72%) | 18 (12%) | 80 (56%) | 112 (78%) | -7.47 | +3.74 | -11.21 | 0 | 0 |
| batch | 16 | 144 | 44 (31%) | 1 (1%) | 99 (69%) | 24 (17%) | 70 (49%) | 108 (75%) | -6.39 | +3.91 | -10.30 | 0 | 0 |
| composition | iid | 96 | 38 (40%) | 1 (1%) | 57 (59%) | 21 (22%) | 38 (40%) | 75 (78%) | -2.45 | +3.82 | -6.27 | 0 | 0 |
| composition | imbalanced | 96 | 23 (24%) | 1 (1%) | 72 (75%) | 12 (12%) | 57 (59%) | 77 (80%) | -8.71 | +3.77 | -12.48 | 0 | 0 |
| composition | single_class | 96 | 20 (21%) | 3 (3%) | 73 (76%) | 9 (9%) | 55 (57%) | 68 (71%) | -9.63 | +3.89 | -13.52 | 0 | 0 |
| strength | aggressive | 144 | 3 (2%) | 1 (1%) | 140 (97%) | 1 (1%) | 131 (91%) | 137 (95%) | -14.77 | +3.84 | -18.60 | 0 | 0 |
| strength | mild | 144 | 78 (54%) | 4 (3%) | 62 (43%) | 41 (28%) | 19 (13%) | 83 (58%) | +0.91 | +3.82 | -2.91 | 0 | 0 |

## EATA

### Rules

| Rule | Regret (points) | ADAPT | False ADAPT | % of ADAPT | % of cells | Clearly harmful | Loss, w = 5 | Loss, w = 20 | Accuracy (%) |
|---|---|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | 1.051 | 155 (53.8%) | 6 | 3.9 | 2.1 | 0 | 1.114 | 1.348 | 35.68 |
| 2. KGA, radius from held-out groups (D3) | 2.391 | 68 (23.6%) | 2 | 2.9 | 0.7 | 0 | 2.401 | 2.440 | 34.35 |
| 3. KGA, scaled radius (DS) | 2.610 | 115 (39.9%) | 17 | 14.8 | 5.9 | 6 | 3.225 | 5.530 | 34.13 |
| 4. point rule, D2 prediction | 0.494 | 285 (99.0%) | 44 | 15.4 | 15.3 | 18 | 2.400 | 9.549 | 36.24 |
| 4. point rule, D3 prediction | 0.524 | 280 (97.2%) | 44 | 15.7 | 15.3 | 18 | 2.431 | 9.579 | 36.21 |
| 4. point rule, DS prediction | 0.498 | 285 (99.0%) | 45 | 15.8 | 15.6 | 18 | 2.408 | 9.569 | 36.24 |
| 5. always adapt | 0.477 | 288 (100.0%) | 45 | 15.6 | 15.6 | 18 | 2.387 | 9.549 | 36.26 |
| 6. always freeze | 4.145 | 0 (0.0%) | 0 | undefined | 0.0 | 0 | 4.145 | 4.145 | 32.59 |
| 7. fixed policy per candidate | 0.477 | 288 (100.0%) | 45 | 15.6 | 15.6 | 18 | 2.387 | 9.549 | 36.26 |
| 8. fixed policy per setting | 0.477 | 288 (100.0%) | 45 | 15.6 | 15.6 | 18 | 2.387 | 9.549 | 36.26 |
| 9. confidence gate | 3.665 | 35 (12.2%) | 1 | 2.9 | 0.3 | 0 | 3.689 | 3.780 | 33.07 |
| 10. entropy gate | 3.680 | 32 (11.1%) | 1 | 3.1 | 0.3 | 0 | 3.704 | 3.795 | 33.06 |
| 11. drift/KL gate | 4.254 | 78 (27.1%) | 36 | 46.2 | 12.5 | 18 | 6.039 | 12.732 | 32.48 |
| 12. ATC-style gate | 3.732 | 26 (9.0%) | 1 | 3.8 | 0.3 | 0 | 3.756 | 3.847 | 33.00 |
| 13. tuned threshold, confidence drop | 1.227 | 265 (92.0%) | 45 | 17.0 | 15.6 | 18 | 3.137 | 10.299 | 35.51 |
| 14. tuned threshold, entropy drop | 1.227 | 265 (92.0%) | 45 | 17.0 | 15.6 | 18 | 3.137 | 10.299 | 35.51 |
| 15. tuned threshold, marginal KL | 0.477 | 288 (100.0%) | 45 | 15.6 | 15.6 | 18 | 2.387 | 9.549 | 36.26 |
| 16. tuned threshold, pbal drop | 0.477 | 288 (100.0%) | 45 | 15.6 | 15.6 | 18 | 2.387 | 9.549 | 36.26 |
| 17. cost-weighted gate, w = 5 | 0.786 | 194 (67.4%) | 14 | 7.2 | 4.9 | 2 | 1.112 | 2.336 | 35.95 |
| 17. cost-weighted gate, w = 20 | 0.977 | 165 (57.3%) | 8 | 4.8 | 2.8 | 0 | 1.078 | 1.456 | 35.76 |
| Disclosure only: constant radius of the DS fit | 1.359 | 152 (52.8%) | 11 | 7.2 | 3.8 | 0 | 1.473 | 1.903 | 35.38 |

### KGA gates

| Gate | ADAPT | FREEZE | ABSTAIN | No decision | Inclusion (%) | Inclusion by type, range (%) | Mean radius (points) |
|---|---|---|---|---|---|---|---|
| KGA, usual radius (D2, primary) | 155 | 0 | 133 | 0 | 69.1 | 4.2 to 100.0 | 3.15 |
| KGA, radius from held-out groups (D3) | 68 | 0 | 220 | 0 | 89.9 | 50.0 to 100.0 | 6.06 |
| KGA, scaled radius (DS) | 115 | 0 | 173 | 0 | 69.4 | 4.2 to 100.0 | 4.59 |
| Disclosure only: constant radius of the DS fit | 152 | 0 | 136 | 0 | 66.3 | 4.2 to 91.7 | 3.43 |

D2, fitting cells / residuals / rank used, over the scored types: 184 / 80 / 73.
D3, fitting cells / residuals / rank used, over the scored types: 264 / 264 / 239.
DS, fitting cells / residuals / rank used, over the scored types: 132 / 66 / 61.

### Gaps: other rule minus KGA, usual radius (D2, primary) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 2. KGA, radius from held-out groups (D3) | +1.339 | [+0.467, +2.355] | [+0.237, +2.442] | yes | 7/12 | [+1.030, +1.461] | none |
| 3. KGA, scaled radius (DS) | +1.559 | [+0.337, +3.040] | [-0.038, +3.156] | no | 8/12 | [+1.008, +1.819] | none |
| 4. point rule, D2 prediction | -0.557 | [-1.771, +0.723] | [-2.027, +0.913] | no | 1/12 | [-1.060, -0.159] | none |
| 4. point rule, D3 prediction | -0.527 | [-1.744, +0.740] | [-1.997, +0.943] | no | 1/12 | [-1.027, -0.126] | none |
| 4. point rule, DS prediction | -0.553 | [-1.762, +0.724] | [-2.020, +0.914] | no | 1/12 | [-1.055, -0.154] | none |
| 5. always adapt | -0.574 | [-1.793, +0.716] | [-2.055, +0.907] | no | 1/12 | [-1.078, -0.177] | none |
| 6. always freeze | +3.094 | [+1.248, +5.272] | [+0.729, +5.458] | yes | 8/12 | [+2.395, +3.375] | none |
| 7. fixed policy per candidate | -0.574 | [-1.793, +0.716] | [-2.055, +0.907] | no | 1/12 | [-1.078, -0.177] | none |
| 8. fixed policy per setting | -0.574 | [-1.793, +0.716] | [-2.055, +0.907] | no | 1/12 | [-1.078, -0.177] | none |
| 9. confidence gate | +2.614 | [+0.753, +4.870] | [+0.174, +5.054] | yes | 7/12 | [+1.871, +2.907] | none |
| 10. entropy gate | +2.628 | [+0.766, +4.878] | [+0.191, +5.066] | yes | 7/12 | [+1.887, +2.928] | none |
| 11. drift/KL gate | +3.203 | [+1.178, +5.406] | [+0.706, +5.701] | yes | 9/12 | [+2.514, +3.699] | none |
| 12. ATC-style gate | +2.681 | [+0.846, +4.908] | [+0.269, +5.092] | yes | 7/12 | [+1.944, +2.934] | none |
| 13. tuned threshold, confidence drop | +0.176 | [-1.591, +2.292] | [-2.126, +2.478] | no | 2/12 | [-0.626, +0.641] | tattoo, videogame |
| 14. tuned threshold, entropy drop | +0.176 | [-1.591, +2.292] | [-2.126, +2.478] | no | 2/12 | [-0.626, +0.641] | tattoo, videogame |
| 15. tuned threshold, marginal KL | -0.574 | [-1.793, +0.716] | [-2.055, +0.907] | no | 1/12 | [-1.078, -0.177] | none |
| 16. tuned threshold, pbal drop | -0.574 | [-1.793, +0.716] | [-2.055, +0.907] | no | 1/12 | [-1.078, -0.177] | none |
| 17. cost-weighted gate, w = 5 | -0.266 | [-0.584, +0.002] | [-0.611, +0.080] | no | 1/12 | [-0.339, -0.152] | none |
| 17. cost-weighted gate, w = 20 | -0.074 | [-0.148, -0.009] | [-0.156, +0.009] | no | 1/12 | [-0.086, -0.047] | none |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -0.002 | [-0.490, +0.580] | [-0.645, +0.642] | no | 2/12 | [-0.248, +0.135] | graphic, misc, painting, sketch, sticker, toy |
| 17. cost-weighted gate, w = 20 | +0.108 | [-0.109, +0.397] | [-0.199, +0.415] | no | 2/12 | [-0.014, +0.151] | origami |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -0.599 | [-1.679, +0.596] | [-1.949, +0.751] | no | 1/12 | [-1.074, -0.299] | none |
| mild: 6. always freeze | +3.163 | [+1.335, +5.307] | [+0.820, +5.506] | yes | 8/12 | [+2.460, +3.451] | none |
| aggressive: 5. always adapt | -0.549 | [-1.932, +0.833] | [-2.190, +1.093] | no | 2/12 | [-1.081, -0.055] | none |
| aggressive: 6. always freeze | +3.024 | [+1.134, +5.250] | [+0.599, +5.450] | yes | 8/12 | [+2.330, +3.299] | none |

### Gaps: other rule minus KGA, radius from held-out groups (D3) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | -1.339 | [-2.355, -0.467] | [-2.442, -0.237] | yes | 0/12 | [-1.461, -1.030] | none |
| 3. KGA, scaled radius (DS) | +0.220 | [-0.832, +1.765] | [-1.375, +1.814] | no | 3/12 | [-0.454, +0.446] | embroidery |
| 4. point rule, D2 prediction | -1.897 | [-3.418, -0.247] | [-3.781, -0.012] | yes | 1/12 | [-2.521, -1.452] | none |
| 4. point rule, D3 prediction | -1.866 | [-3.400, -0.216] | [-3.760, +0.028] | no | 1/12 | [-2.488, -1.419] | none |
| 4. point rule, DS prediction | -1.892 | [-3.413, -0.244] | [-3.776, -0.009] | yes | 1/12 | [-2.516, -1.447] | none |
| 5. always adapt | -1.913 | [-3.437, -0.258] | [-3.801, -0.025] | yes | 1/12 | [-2.539, -1.470] | none |
| 6. always freeze | +1.754 | [+0.132, +3.837] | [-0.394, +3.903] | no | 5/12 | [+0.934, +1.914] | none |
| 7. fixed policy per candidate | -1.913 | [-3.437, -0.258] | [-3.801, -0.025] | yes | 1/12 | [-2.539, -1.470] | none |
| 8. fixed policy per setting | -1.913 | [-3.437, -0.258] | [-3.801, -0.025] | yes | 1/12 | [-2.539, -1.470] | none |
| 9. confidence gate | +1.274 | [-0.646, +3.533] | [-1.200, +3.749] | no | 5/12 | [+0.410, +1.828] | none |
| 10. entropy gate | +1.289 | [-0.632, +3.545] | [-1.182, +3.760] | no | 5/12 | [+0.426, +1.844] | none |
| 11. drift/KL gate | +1.864 | [+0.031, +4.028] | [-0.496, +4.224] | no | 6/12 | [+1.053, +2.238] | none |
| 12. ATC-style gate | +1.341 | [-0.551, +3.578] | [-1.109, +3.792] | no | 5/12 | [+0.483, +1.894] | none |
| 13. tuned threshold, confidence drop | -1.163 | [-2.985, +0.787] | [-3.393, +1.067] | no | 2/12 | [-1.732, -0.652] | none |
| 14. tuned threshold, entropy drop | -1.163 | [-2.985, +0.787] | [-3.393, +1.067] | no | 2/12 | [-1.732, -0.652] | none |
| 15. tuned threshold, marginal KL | -1.913 | [-3.437, -0.258] | [-3.801, -0.025] | yes | 1/12 | [-2.539, -1.470] | none |
| 16. tuned threshold, pbal drop | -1.913 | [-3.437, -0.258] | [-3.801, -0.025] | yes | 1/12 | [-2.539, -1.470] | none |
| 17. cost-weighted gate, w = 5 | -1.605 | [-2.642, -0.644] | [-2.781, -0.429] | yes | 1/12 | [-1.800, -1.313] | none |
| 17. cost-weighted gate, w = 20 | -1.413 | [-2.420, -0.543] | [-2.509, -0.317] | yes | 0/12 | [-1.542, -1.111] | none |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -1.289 | [-2.478, -0.146] | [-2.681, +0.103] | no | 2/12 | [-1.652, -0.995] | none |
| 17. cost-weighted gate, w = 20 | -0.984 | [-2.017, +0.036] | [-2.197, +0.228] | no | 1/12 | [-1.330, -0.719] | none |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -1.951 | [-3.427, -0.370] | [-3.777, -0.125] | yes | 1/12 | [-2.549, -1.489] | none |
| mild: 6. always freeze | +1.811 | [+0.080, +3.997] | [-0.401, +4.023] | no | 4/12 | [+0.985, +1.975] | none |
| aggressive: 5. always adapt | -1.875 | [-3.495, -0.132] | [-3.860, +0.110] | no | 1/12 | [-2.528, -1.451] | none |
| aggressive: 6. always freeze | +1.698 | [+0.184, +3.698] | [-0.401, +3.797] | no | 5/12 | [+0.883, +1.852] | none |

### Gaps: other rule minus KGA, scaled radius (DS) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | -1.559 | [-3.040, -0.337] | [-3.156, +0.038] | no | 3/12 | [-1.819, -1.008] | none |
| 2. KGA, radius from held-out groups (D3) | -0.220 | [-1.765, +0.832] | [-1.814, +1.375] | no | 8/12 | [-0.446, +0.454] | embroidery |
| 4. point rule, D2 prediction | -2.116 | [-3.761, -0.511] | [-4.044, -0.189] | yes | 1/12 | [-2.617, -1.616] | none |
| 4. point rule, D3 prediction | -2.086 | [-3.746, -0.476] | [-4.024, -0.147] | yes | 1/12 | [-2.584, -1.582] | none |
| 4. point rule, DS prediction | -2.112 | [-3.755, -0.509] | [-4.039, -0.185] | yes | 1/12 | [-2.613, -1.611] | none |
| 5. always adapt | -2.133 | [-3.775, -0.522] | [-4.062, -0.204] | yes | 1/12 | [-2.635, -1.634] | none |
| 6. always freeze | +1.535 | [+0.331, +3.046] | [-0.077, +3.146] | no | 10/12 | [+0.967, +1.817] | none |
| 7. fixed policy per candidate | -2.133 | [-3.775, -0.522] | [-4.062, -0.204] | yes | 1/12 | [-2.635, -1.634] | none |
| 8. fixed policy per setting | -2.133 | [-3.775, -0.522] | [-4.062, -0.204] | yes | 1/12 | [-2.635, -1.634] | none |
| 9. confidence gate | +1.055 | [-0.530, +2.832] | [-0.912, +3.021] | no | 9/12 | [+0.443, +1.568] | none |
| 10. entropy gate | +1.069 | [-0.514, +2.842] | [-0.893, +3.032] | no | 9/12 | [+0.459, +1.584] | none |
| 11. drift/KL gate | +1.644 | [+0.333, +3.194] | [-0.024, +3.312] | no | 9/12 | [+1.086, +1.880] | none |
| 12. ATC-style gate | +1.122 | [-0.455, +2.884] | [-0.832, +3.075] | no | 9/12 | [+0.516, +1.634] | none |
| 13. tuned threshold, confidence drop | -1.383 | [-3.483, +0.931] | [-3.986, +1.220] | no | 2/12 | [-2.178, -0.815] | none |
| 14. tuned threshold, entropy drop | -1.383 | [-3.483, +0.931] | [-3.986, +1.220] | no | 2/12 | [-2.178, -0.815] | none |
| 15. tuned threshold, marginal KL | -2.133 | [-3.775, -0.522] | [-4.062, -0.204] | yes | 1/12 | [-2.635, -1.634] | none |
| 16. tuned threshold, pbal drop | -2.133 | [-3.775, -0.522] | [-4.062, -0.204] | yes | 1/12 | [-2.635, -1.634] | none |
| 17. cost-weighted gate, w = 5 | -1.825 | [-3.261, -0.599] | [-3.394, -0.256] | yes | 2/12 | [-2.072, -1.297] | none |
| 17. cost-weighted gate, w = 20 | -1.633 | [-3.090, -0.434] | [-3.207, -0.058] | yes | 2/12 | [-1.881, -1.088] | none |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -2.113 | [-3.591, -0.769] | [-3.789, -0.437] | yes | 2/12 | [-2.398, -1.612] | none |
| 17. cost-weighted gate, w = 20 | -4.074 | [-9.501, -0.671] | [-9.747, +1.600] | no | 2/12 | [-4.493, -1.584] | none |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -1.854 | [-3.260, -0.429] | [-3.538, -0.171] | yes | 1/12 | [-2.299, -1.456] | none |
| mild: 6. always freeze | +1.908 | [+0.496, +3.628] | [+0.072, +3.744] | yes | 10/12 | [+1.318, +2.225] | none |
| aggressive: 5. always adapt | -2.411 | [-4.365, -0.573] | [-4.662, -0.161] | yes | 1/12 | [-2.972, -1.756] | none |
| aggressive: 6. always freeze | +1.161 | [+0.108, +2.526] | [-0.293, +2.616] | no | 8/12 | [+0.616, +1.409] | none |

### Results by rendition type (D2)

| Type | Helpful / zero / harmful | Regret KGA | Regret always adapt | Regret always freeze | Regret per-setting policy | ADAPT | False ADAPT | Inclusion (%) | Mean radius |
|---|---|---|---|---|---|---|---|---|---|
| embroidery | 24 / 0 / 0 | 0.000 | 0.000 | 10.781 | 0.000 | 24 | 0 | 100.0 | 2.90 |
| graffiti | 24 / 0 / 0 | 0.000 | 0.000 | 4.677 | 0.000 | 24 | 0 | 83.3 | 2.73 |
| graphic | 21 / 2 / 1 | 0.292 | 0.042 | 1.583 | 0.042 | 19 | 2 | 75.0 | 3.44 |
| misc | 20 / 0 / 4 | 2.344 | 0.094 | 2.344 | 0.094 | 0 | 0 | 91.7 | 3.37 |
| origami | 19 / 0 / 5 | 0.510 | 0.260 | 1.271 | 0.260 | 15 | 3 | 54.2 | 2.97 |
| painting | 24 / 0 / 0 | 0.438 | 0.000 | 3.792 | 0.000 | 19 | 0 | 95.8 | 3.16 |
| sculpture | 16 / 0 / 8 | 0.979 | 0.292 | 0.979 | 0.292 | 0 | 0 | 100.0 | 3.82 |
| sketch | 23 / 0 / 1 | 0.146 | 0.073 | 4.885 | 0.073 | 23 | 1 | 87.5 | 3.28 |
| sticker | 24 / 0 / 0 | 4.938 | 0.000 | 7.042 | 0.000 | 7 | 0 | 12.5 | 3.03 |
| tattoo | 24 / 0 / 0 | 0.000 | 0.000 | 9.417 | 0.000 | 24 | 0 | 54.2 | 2.93 |
| toy | 24 / 0 / 0 | 2.969 | 0.000 | 2.969 | 0.000 | 0 | 0 | 70.8 | 2.94 |
| videogame | 0 / 0 / 24 | 0.000 | 4.969 | 0.000 | 4.969 | 0 | 0 | 4.2 | 3.27 |

### Descriptive table (no test)

| Factor | Level | Cells | B > 0 | B = 0 | B < 0 | Clearly helpful | Clearly harmful | abs(B) > 2 points | Mean B | Statistics part (a_bn - a0) | Update part (aA - a_bn) | update_norm = 0 | Non-finite feature |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | all | 288 | 243 (84%) | 2 (1%) | 43 (15%) | 148 (51%) | 18 (6%) | 205 (71%) | +3.67 | +3.83 | -0.16 | 74 | 0 |
| type | embroidery | 24 | 24 (100%) | 0 (0%) | 0 (0%) | 24 (100%) | 0 (0%) | 24 (100%) | +10.78 | +11.19 | -0.41 | 9 | 0 |
| type | graffiti | 24 | 24 (100%) | 0 (0%) | 0 (0%) | 20 (83%) | 0 (0%) | 24 (100%) | +4.68 | +4.65 | +0.03 | 9 | 0 |
| type | graphic | 24 | 21 (88%) | 2 (8%) | 1 (4%) | 4 (17%) | 0 (0%) | 7 (29%) | +1.54 | +1.75 | -0.21 | 6 | 0 |
| type | misc | 24 | 20 (83%) | 0 (0%) | 4 (17%) | 9 (38%) | 0 (0%) | 13 (54%) | +2.25 | +2.25 | -0.00 | 4 | 0 |
| type | origami | 24 | 19 (79%) | 0 (0%) | 5 (21%) | 0 (0%) | 0 (0%) | 5 (21%) | +1.01 | +1.47 | -0.46 | 6 | 0 |
| type | painting | 24 | 24 (100%) | 0 (0%) | 0 (0%) | 14 (58%) | 0 (0%) | 21 (88%) | +3.79 | +3.86 | -0.07 | 3 | 0 |
| type | sculpture | 24 | 16 (67%) | 0 (0%) | 8 (33%) | 3 (12%) | 0 (0%) | 4 (17%) | +0.69 | +0.56 | +0.13 | 6 | 0 |
| type | sketch | 24 | 23 (96%) | 0 (0%) | 1 (4%) | 16 (67%) | 0 (0%) | 19 (79%) | +4.81 | +5.12 | -0.31 | 7 | 0 |
| type | sticker | 24 | 24 (100%) | 0 (0%) | 0 (0%) | 24 (100%) | 0 (0%) | 24 (100%) | +7.04 | +7.94 | -0.90 | 6 | 0 |
| type | tattoo | 24 | 24 (100%) | 0 (0%) | 0 (0%) | 24 (100%) | 0 (0%) | 24 (100%) | +9.42 | +9.13 | +0.29 | 7 | 0 |
| type | toy | 24 | 24 (100%) | 0 (0%) | 0 (0%) | 10 (42%) | 0 (0%) | 17 (71%) | +2.97 | +3.01 | -0.04 | 5 | 0 |
| type | videogame | 24 | 0 (0%) | 0 (0%) | 24 (100%) | 0 (0%) | 18 (75%) | 23 (96%) | -4.97 | -4.99 | +0.02 | 6 | 0 |
| batch | 8 | 144 | 123 (85%) | 1 (1%) | 20 (14%) | 74 (51%) | 10 (7%) | 103 (72%) | +3.52 | +3.74 | -0.22 | 46 | 0 |
| batch | 16 | 144 | 120 (83%) | 1 (1%) | 23 (16%) | 74 (51%) | 8 (6%) | 102 (71%) | +3.82 | +3.91 | -0.10 | 28 | 0 |
| composition | iid | 96 | 80 (83%) | 1 (1%) | 15 (16%) | 54 (56%) | 3 (3%) | 70 (73%) | +4.04 | +3.82 | +0.22 | 1 | 0 |
| composition | imbalanced | 96 | 81 (84%) | 0 (0%) | 15 (16%) | 43 (45%) | 7 (7%) | 65 (68%) | +3.36 | +3.77 | -0.41 | 14 | 0 |
| composition | single_class | 96 | 82 (85%) | 1 (1%) | 13 (14%) | 51 (53%) | 8 (8%) | 70 (73%) | +3.60 | +3.89 | -0.29 | 59 | 0 |
| strength | aggressive | 144 | 118 (82%) | 2 (1%) | 24 (17%) | 74 (51%) | 9 (6%) | 99 (69%) | +3.57 | +3.84 | -0.27 | 39 | 0 |
| strength | mild | 144 | 125 (87%) | 0 (0%) | 19 (13%) | 74 (51%) | 9 (6%) | 106 (74%) | +3.76 | +3.82 | -0.06 | 35 | 0 |

## SAR

### Rules

| Rule | Regret (points) | ADAPT | False ADAPT | % of ADAPT | % of cells | Clearly harmful | Loss, w = 5 | Loss, w = 20 | Accuracy (%) |
|---|---|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | 1.655 | 103 (35.8%) | 5 | 4.9 | 1.7 | 0 | 1.704 | 1.886 | 34.83 |
| 2. KGA, radius from held-out groups (D3) | 2.527 | 42 (14.6%) | 0 | 0.0 | 0.0 | 0 | 2.527 | 2.527 | 33.96 |
| 3. KGA, scaled radius (DS) | 1.335 | 135 (46.9%) | 10 | 7.4 | 3.5 | 2 | 1.609 | 2.638 | 35.15 |
| 4. point rule, D2 prediction | 0.594 | 250 (86.8%) | 44 | 17.6 | 15.3 | 19 | 2.528 | 9.780 | 35.89 |
| 4. point rule, D3 prediction | 0.537 | 259 (89.9%) | 45 | 17.4 | 15.6 | 18 | 2.423 | 9.493 | 35.95 |
| 4. point rule, DS prediction | 0.698 | 268 (93.1%) | 54 | 20.1 | 18.8 | 23 | 3.174 | 12.457 | 35.78 |
| 5. always adapt | 0.793 | 288 (100.0%) | 65 | 22.6 | 22.6 | 26 | 3.963 | 15.851 | 35.69 |
| 6. always freeze | 3.891 | 0 (0.0%) | 0 | undefined | 0.0 | 0 | 3.891 | 3.891 | 32.59 |
| 7. fixed policy per candidate | 0.793 | 288 (100.0%) | 65 | 22.6 | 22.6 | 26 | 3.963 | 15.851 | 35.69 |
| 8. fixed policy per setting | 0.793 | 288 (100.0%) | 65 | 22.6 | 22.6 | 26 | 3.963 | 15.851 | 35.69 |
| 9. confidence gate | 3.391 | 38 (13.2%) | 3 | 7.9 | 1.0 | 0 | 3.510 | 3.952 | 33.09 |
| 10. entropy gate | 3.447 | 34 (11.8%) | 3 | 8.8 | 1.0 | 1 | 3.589 | 4.123 | 33.04 |
| 11. drift/KL gate | 3.250 | 93 (32.3%) | 16 | 17.2 | 5.6 | 0 | 3.486 | 4.372 | 33.23 |
| 12. ATC-style gate | 3.464 | 32 (11.1%) | 3 | 9.4 | 1.0 | 0 | 3.582 | 4.025 | 33.02 |
| 13. tuned threshold, confidence drop | 1.282 | 266 (92.4%) | 63 | 23.7 | 21.9 | 24 | 3.977 | 14.081 | 35.20 |
| 14. tuned threshold, entropy drop | 1.269 | 265 (92.0%) | 62 | 23.4 | 21.5 | 24 | 3.911 | 13.820 | 35.21 |
| 15. tuned threshold, marginal KL | 0.859 | 285 (99.0%) | 65 | 22.8 | 22.6 | 26 | 4.030 | 15.918 | 35.62 |
| 16. tuned threshold, pbal drop | 0.783 | 286 (99.3%) | 64 | 22.4 | 22.2 | 25 | 3.880 | 15.495 | 35.70 |
| 17. cost-weighted gate, w = 5 | 0.682 | 180 (62.5%) | 14 | 7.8 | 4.9 | 4 | 1.224 | 3.255 | 35.80 |
| 17. cost-weighted gate, w = 20 | 1.386 | 121 (42.0%) | 7 | 5.8 | 2.4 | 1 | 1.549 | 2.161 | 35.10 |
| Disclosure only: constant radius of the DS fit | 1.207 | 137 (47.6%) | 10 | 7.3 | 3.5 | 1 | 1.433 | 2.280 | 35.28 |

### KGA gates

| Gate | ADAPT | FREEZE | ABSTAIN | No decision | Inclusion (%) | Inclusion by type, range (%) | Mean radius (points) |
|---|---|---|---|---|---|---|---|
| KGA, usual radius (D2, primary) | 103 | 3 | 182 | 0 | 77.4 | 8.3 to 100.0 | 3.88 |
| KGA, radius from held-out groups (D3) | 42 | 2 | 244 | 0 | 92.0 | 29.2 to 100.0 | 5.96 |
| KGA, scaled radius (DS) | 135 | 2 | 151 | 0 | 68.4 | 12.5 to 100.0 | 4.17 |
| Disclosure only: constant radius of the DS fit | 137 | 1 | 150 | 0 | 72.6 | 4.2 to 100.0 | 3.77 |

D2, fitting cells / residuals / rank used, over the scored types: 184 / 80 / 73.
D3, fitting cells / residuals / rank used, over the scored types: 264 / 264 / 239.
DS, fitting cells / residuals / rank used, over the scored types: 132 / 66 / 61.

### Gaps: other rule minus KGA, usual radius (D2, primary) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 2. KGA, radius from held-out groups (D3) | +0.872 | [+0.240, +1.702] | [+0.006, +1.737] | yes | 9/12 | [+0.562, +0.951] | none |
| 3. KGA, scaled radius (DS) | -0.320 | [-1.283, +0.359] | [-1.318, +0.677] | no | 6/12 | [-0.439, +0.092] | sticker |
| 4. point rule, D2 prediction | -1.062 | [-2.359, +0.291] | [-2.646, +0.523] | no | 3/12 | [-1.560, -0.682] | none |
| 4. point rule, D3 prediction | -1.118 | [-2.397, +0.237] | [-2.692, +0.456] | no | 1/12 | [-1.621, -0.743] | none |
| 4. point rule, DS prediction | -0.957 | [-2.310, +0.476] | [-2.626, +0.711] | no | 3/12 | [-1.492, -0.568] | none |
| 5. always adapt | -0.863 | [-2.328, +0.735] | [-2.688, +0.962] | no | 3/12 | [-1.477, -0.423] | none |
| 6. always freeze | +2.236 | [+0.503, +4.346] | [-0.028, +4.500] | no | 9/12 | [+1.503, +2.439] | none |
| 7. fixed policy per candidate | -0.863 | [-2.328, +0.735] | [-2.688, +0.962] | no | 3/12 | [-1.477, -0.423] | none |
| 8. fixed policy per setting | -0.863 | [-2.328, +0.735] | [-2.688, +0.962] | no | 3/12 | [-1.477, -0.423] | none |
| 9. confidence gate | +1.736 | [-0.277, +4.071] | [-0.840, +4.313] | no | 7/12 | [+0.957, +2.269] | none |
| 10. entropy gate | +1.792 | [-0.220, +4.123] | [-0.779, +4.363] | no | 7/12 | [+1.018, +2.341] | none |
| 11. drift/KL gate | +1.595 | [-0.373, +3.928] | [-0.954, +4.143] | no | 7/12 | [+0.803, +1.920] | none |
| 12. ATC-style gate | +1.809 | [-0.168, +4.109] | [-0.732, +4.350] | no | 7/12 | [+1.037, +2.330] | none |
| 13. tuned threshold, confidence drop | -0.373 | [-2.146, +1.585] | [-2.590, +1.843] | no | 4/12 | [-1.029, +0.111] | sticker |
| 14. tuned threshold, entropy drop | -0.386 | [-2.162, +1.575] | [-2.601, +1.829] | no | 3/12 | [-1.044, +0.097] | sticker |
| 15. tuned threshold, marginal KL | -0.796 | [-2.285, +0.816] | [-2.641, +1.049] | no | 4/12 | [-1.404, -0.350] | none |
| 16. tuned threshold, pbal drop | -0.872 | [-2.333, +0.722] | [-2.698, +0.953] | no | 3/12 | [-1.488, -0.434] | none |
| 17. cost-weighted gate, w = 5 | -0.973 | [-1.951, -0.161] | [-2.042, +0.095] | no | 2/12 | [-1.146, -0.606] | none |
| 17. cost-weighted gate, w = 20 | -0.269 | [-0.594, -0.028] | [-0.610, +0.072] | no | 1/12 | [-0.325, -0.132] | none |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -0.480 | [-1.708, +0.785] | [-1.953, +0.993] | no | 2/12 | [-0.945, -0.068] | none |
| 17. cost-weighted gate, w = 20 | +0.275 | [-0.549, +1.589] | [-1.083, +1.634] | no | 1/12 | [-0.325, +0.462] | graphic |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -1.155 | [-2.543, +0.346] | [-2.868, +0.559] | no | 1/12 | [-1.735, -0.752] | none |
| mild: 6. always freeze | +2.434 | [+0.569, +4.672] | [+0.008, +4.860] | yes | 8/12 | [+1.655, +2.655] | none |
| aggressive: 5. always adapt | -0.571 | [-2.208, +1.151] | [-2.576, +1.434] | no | 4/12 | [-1.220, -0.095] | none |
| aggressive: 6. always freeze | +2.038 | [+0.446, +4.017] | [-0.071, +4.147] | no | 8/12 | [+1.350, +2.223] | none |

### Gaps: other rule minus KGA, radius from held-out groups (D3) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | -0.872 | [-1.702, -0.240] | [-1.737, -0.006] | yes | 0/12 | [-0.951, -0.562] | none |
| 3. KGA, scaled radius (DS) | -1.192 | [-2.224, -0.307] | [-2.342, -0.041] | yes | 3/12 | [-1.370, -0.828] | none |
| 4. point rule, D2 prediction | -1.933 | [-3.280, -0.435] | [-3.660, -0.206] | yes | 2/12 | [-2.510, -1.601] | none |
| 4. point rule, D3 prediction | -1.990 | [-3.313, -0.500] | [-3.698, -0.282] | yes | 1/12 | [-2.572, -1.663] | none |
| 4. point rule, DS prediction | -1.829 | [-3.216, -0.262] | [-3.630, -0.028] | yes | 2/12 | [-2.443, -1.488] | none |
| 5. always adapt | -1.734 | [-3.240, -0.008] | [-3.703, +0.234] | no | 2/12 | [-2.428, -1.343] | none |
| 6. always freeze | +1.365 | [+0.040, +3.377] | [-0.642, +3.371] | no | 5/12 | [+0.572, +1.489] | none |
| 7. fixed policy per candidate | -1.734 | [-3.240, -0.008] | [-3.703, +0.234] | no | 2/12 | [-2.428, -1.343] | none |
| 8. fixed policy per setting | -1.734 | [-3.240, -0.008] | [-3.703, +0.234] | no | 2/12 | [-2.428, -1.343] | none |
| 9. confidence gate | +0.865 | [-0.845, +2.978] | [-1.424, +3.153] | no | 5/12 | [+0.027, +1.334] | none |
| 10. entropy gate | +0.920 | [-0.794, +3.031] | [-1.365, +3.206] | no | 5/12 | [+0.087, +1.406] | none |
| 11. drift/KL gate | +0.723 | [-0.924, +2.861] | [-1.554, +3.001] | no | 4/12 | [-0.128, +1.048] | embroidery |
| 12. ATC-style gate | +0.938 | [-0.742, +3.026] | [-1.320, +3.195] | no | 5/12 | [+0.106, +1.396] | none |
| 13. tuned threshold, confidence drop | -1.245 | [-2.925, +0.535] | [-3.302, +0.812] | no | 2/12 | [-1.806, -0.809] | none |
| 14. tuned threshold, entropy drop | -1.258 | [-2.935, +0.518] | [-3.312, +0.797] | no | 2/12 | [-1.820, -0.823] | none |
| 15. tuned threshold, marginal KL | -1.668 | [-3.203, +0.088] | [-3.664, +0.329] | no | 3/12 | [-2.355, -1.270] | none |
| 16. tuned threshold, pbal drop | -1.744 | [-3.253, -0.013] | [-3.715, +0.227] | no | 2/12 | [-2.438, -1.353] | none |
| 17. cost-weighted gate, w = 5 | -1.845 | [-2.925, -0.814] | [-3.118, -0.571] | yes | 1/12 | [-2.097, -1.526] | none |
| 17. cost-weighted gate, w = 20 | -1.141 | [-1.953, -0.470] | [-2.011, -0.271] | yes | 0/12 | [-1.244, -0.846] | none |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -1.303 | [-2.693, +0.168] | [-3.021, +0.415] | no | 3/12 | [-1.843, -0.935] | none |
| 17. cost-weighted gate, w = 20 | -0.365 | [-1.675, +1.109] | [-2.008, +1.277] | no | 2/12 | [-0.948, +0.000] | graffiti |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -2.106 | [-3.528, -0.455] | [-3.969, -0.243] | yes | 1/12 | [-2.773, -1.790] | none |
| mild: 6. always freeze | +1.483 | [+0.056, +3.646] | [-0.652, +3.618] | no | 5/12 | [+0.617, +1.617] | none |
| aggressive: 5. always adapt | -1.363 | [-3.033, +0.519] | [-3.500, +0.774] | no | 3/12 | [-2.083, -0.896] | none |
| aggressive: 6. always freeze | +1.247 | [+0.000, +3.056] | [-0.643, +3.136] | no | 3/12 | [+0.527, +1.360] | none |

### Gaps: other rule minus KGA, scaled radius (DS) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | +0.320 | [-0.359, +1.283] | [-0.677, +1.318] | no | 5/12 | [-0.092, +0.439] | sticker |
| 2. KGA, radius from held-out groups (D3) | +1.192 | [+0.307, +2.224] | [+0.041, +2.342] | yes | 9/12 | [+0.828, +1.370] | none |
| 4. point rule, D2 prediction | -0.741 | [-1.786, +0.374] | [-2.002, +0.519] | no | 3/12 | [-1.175, -0.410] | none |
| 4. point rule, D3 prediction | -0.798 | [-1.826, +0.315] | [-2.046, +0.450] | no | 2/12 | [-1.237, -0.472] | none |
| 4. point rule, DS prediction | -0.637 | [-1.713, +0.535] | [-1.966, +0.692] | no | 3/12 | [-1.108, -0.296] | none |
| 5. always adapt | -0.543 | [-1.655, +0.777] | [-1.986, +0.901] | no | 4/12 | [-1.093, -0.217] | none |
| 6. always freeze | +2.556 | [+0.933, +4.464] | [+0.451, +4.662] | yes | 11/12 | [+1.942, +2.824] | none |
| 7. fixed policy per candidate | -0.543 | [-1.655, +0.777] | [-1.986, +0.901] | no | 4/12 | [-1.093, -0.217] | none |
| 8. fixed policy per setting | -0.543 | [-1.655, +0.777] | [-1.986, +0.901] | no | 4/12 | [-1.093, -0.217] | none |
| 9. confidence gate | +2.056 | [+0.064, +4.197] | [-0.390, +4.503] | no | 10/12 | [+1.397, +2.618] | none |
| 10. entropy gate | +2.112 | [+0.120, +4.249] | [-0.330, +4.554] | no | 10/12 | [+1.457, +2.690] | none |
| 11. drift/KL gate | +1.915 | [-0.019, +4.053] | [-0.494, +4.323] | no | 7/12 | [+1.242, +2.315] | none |
| 12. ATC-style gate | +2.129 | [+0.174, +4.236] | [-0.282, +4.541] | no | 10/12 | [+1.476, +2.680] | none |
| 13. tuned threshold, confidence drop | -0.053 | [-1.446, +1.561] | [-1.815, +1.709] | no | 4/12 | [-0.601, +0.317] | embroidery, misc, painting, sketch, sticker, toy |
| 14. tuned threshold, entropy drop | -0.066 | [-1.457, +1.549] | [-1.829, +1.697] | no | 4/12 | [-0.616, +0.303] | embroidery, painting, sketch, sticker, toy |
| 15. tuned threshold, marginal KL | -0.476 | [-1.603, +0.827] | [-1.917, +0.966] | no | 4/12 | [-1.020, -0.144] | none |
| 16. tuned threshold, pbal drop | -0.552 | [-1.669, +0.762] | [-2.002, +0.898] | no | 4/12 | [-1.103, -0.227] | none |
| 17. cost-weighted gate, w = 5 | -0.653 | [-1.361, -0.056] | [-1.417, +0.112] | no | 4/12 | [-0.789, -0.415] | none |
| 17. cost-weighted gate, w = 20 | +0.051 | [-0.500, +0.740] | [-0.688, +0.790] | no | 5/12 | [-0.223, +0.146] | misc, sticker, toy |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -0.385 | [-1.188, +0.411] | [-1.329, +0.558] | no | 4/12 | [-0.667, -0.157] | none |
| 17. cost-weighted gate, w = 20 | -0.477 | [-2.317, +1.174] | [-2.564, +1.611] | no | 5/12 | [-0.905, +0.181] | videogame |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -0.720 | [-1.866, +0.554] | [-2.149, +0.708] | no | 1/12 | [-1.229, -0.434] | none |
| mild: 6. always freeze | +2.868 | [+1.064, +4.979] | [+0.543, +5.193] | yes | 11/12 | [+2.129, +3.161] | none |
| aggressive: 5. always adapt | -0.365 | [-1.597, +1.059] | [-1.956, +1.227] | no | 4/12 | [-0.956, +0.019] | sketch |
| aggressive: 6. always freeze | +2.245 | [+0.750, +3.984] | [+0.319, +4.170] | yes | 8/12 | [+1.735, +2.487] | none |

### Results by rendition type (D2)

| Type | Helpful / zero / harmful | Regret KGA | Regret always adapt | Regret always freeze | Regret per-setting policy | ADAPT | False ADAPT | Inclusion (%) | Mean radius |
|---|---|---|---|---|---|---|---|---|---|
| embroidery | 24 / 0 / 0 | 0.000 | 0.000 | 10.302 | 0.000 | 24 | 0 | 95.8 | 4.17 |
| graffiti | 23 / 0 / 1 | 0.292 | 0.094 | 4.562 | 0.094 | 21 | 0 | 100.0 | 3.94 |
| graphic | 18 / 1 / 5 | 0.354 | 0.594 | 1.448 | 0.594 | 14 | 2 | 75.0 | 4.08 |
| misc | 20 / 1 / 3 | 2.052 | 0.125 | 2.167 | 0.125 | 1 | 0 | 100.0 | 3.71 |
| origami | 12 / 0 / 12 | 0.708 | 1.302 | 1.271 | 1.302 | 10 | 3 | 58.3 | 4.15 |
| painting | 20 / 0 / 4 | 2.188 | 0.458 | 3.094 | 0.458 | 7 | 0 | 87.5 | 3.63 |
| sculpture | 14 / 2 / 8 | 0.771 | 0.667 | 0.771 | 0.667 | 0 | 0 | 95.8 | 3.65 |
| sketch | 21 / 0 / 3 | 4.479 | 0.354 | 4.656 | 0.354 | 1 | 0 | 62.5 | 3.63 |
| sticker | 24 / 0 / 0 | 5.698 | 0.000 | 6.615 | 0.000 | 3 | 0 | 75.0 | 4.32 |
| tattoo | 24 / 0 / 0 | 0.458 | 0.000 | 8.948 | 0.000 | 22 | 0 | 79.2 | 3.66 |
| toy | 23 / 0 / 1 | 2.865 | 0.021 | 2.865 | 0.021 | 0 | 0 | 91.7 | 3.98 |
| videogame | 0 / 0 / 24 | 0.000 | 5.896 | 0.000 | 5.896 | 0 | 0 | 8.3 | 3.67 |

### Descriptive table (no test)

| Factor | Level | Cells | B > 0 | B = 0 | B < 0 | Clearly helpful | Clearly harmful | abs(B) > 2 points | Mean B | Statistics part (a_bn - a0) | Update part (aA - a_bn) | update_norm = 0 | Non-finite feature |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | all | 288 | 223 (77%) | 4 (1%) | 61 (21%) | 138 (48%) | 26 (9%) | 217 (75%) | +3.10 | +3.83 | -0.73 | 87 | 0 |
| type | embroidery | 24 | 24 (100%) | 0 (0%) | 0 (0%) | 24 (100%) | 0 (0%) | 24 (100%) | +10.30 | +11.19 | -0.89 | 9 | 0 |
| type | graffiti | 24 | 23 (96%) | 0 (0%) | 1 (4%) | 19 (79%) | 0 (0%) | 24 (100%) | +4.47 | +4.65 | -0.18 | 9 | 0 |
| type | graphic | 24 | 18 (75%) | 1 (4%) | 5 (21%) | 2 (8%) | 2 (8%) | 10 (42%) | +0.85 | +1.75 | -0.90 | 9 | 0 |
| type | misc | 24 | 20 (83%) | 1 (4%) | 3 (12%) | 10 (42%) | 0 (0%) | 12 (50%) | +2.04 | +2.25 | -0.21 | 7 | 0 |
| type | origami | 24 | 12 (50%) | 0 (0%) | 12 (50%) | 2 (8%) | 2 (8%) | 12 (50%) | -0.03 | +1.47 | -1.50 | 8 | 0 |
| type | painting | 24 | 20 (83%) | 0 (0%) | 4 (17%) | 12 (50%) | 1 (4%) | 19 (79%) | +2.64 | +3.86 | -1.23 | 5 | 0 |
| type | sculpture | 24 | 14 (58%) | 2 (8%) | 8 (33%) | 1 (4%) | 1 (4%) | 6 (25%) | +0.10 | +0.56 | -0.46 | 6 | 0 |
| type | sketch | 24 | 21 (88%) | 0 (0%) | 3 (12%) | 16 (67%) | 0 (0%) | 22 (92%) | +4.30 | +5.12 | -0.82 | 7 | 0 |
| type | sticker | 24 | 24 (100%) | 0 (0%) | 0 (0%) | 21 (88%) | 0 (0%) | 24 (100%) | +6.61 | +7.94 | -1.32 | 7 | 0 |
| type | tattoo | 24 | 24 (100%) | 0 (0%) | 0 (0%) | 23 (96%) | 0 (0%) | 24 (100%) | +8.95 | +9.13 | -0.18 | 8 | 0 |
| type | toy | 24 | 23 (96%) | 0 (0%) | 1 (4%) | 8 (33%) | 0 (0%) | 18 (75%) | +2.84 | +3.01 | -0.17 | 5 | 0 |
| type | videogame | 24 | 0 (0%) | 0 (0%) | 24 (100%) | 0 (0%) | 20 (83%) | 22 (92%) | -5.90 | -4.99 | -0.91 | 7 | 0 |
| batch | 8 | 144 | 110 (76%) | 2 (1%) | 32 (22%) | 65 (45%) | 15 (10%) | 112 (78%) | +2.88 | +3.74 | -0.87 | 50 | 0 |
| batch | 16 | 144 | 113 (78%) | 2 (1%) | 29 (20%) | 73 (51%) | 11 (8%) | 105 (73%) | +3.32 | +3.91 | -0.59 | 37 | 0 |
| composition | iid | 96 | 75 (78%) | 2 (2%) | 19 (20%) | 53 (55%) | 6 (6%) | 73 (76%) | +3.79 | +3.82 | -0.03 | 7 | 0 |
| composition | imbalanced | 96 | 69 (72%) | 1 (1%) | 26 (27%) | 40 (42%) | 10 (10%) | 74 (77%) | +2.40 | +3.77 | -1.37 | 18 | 0 |
| composition | single_class | 96 | 79 (82%) | 1 (1%) | 16 (17%) | 45 (47%) | 10 (10%) | 70 (73%) | +3.10 | +3.89 | -0.79 | 62 | 0 |
| strength | aggressive | 144 | 102 (71%) | 3 (2%) | 39 (27%) | 70 (49%) | 16 (11%) | 111 (77%) | +2.61 | +3.84 | -1.23 | 47 | 0 |
| strength | mild | 144 | 121 (84%) | 1 (1%) | 22 (15%) | 68 (47%) | 10 (7%) | 106 (74%) | +3.59 | +3.82 | -0.23 | 40 | 0 |

## Pooled over the three candidates

Note: the gates stay separate per candidate; no verdict is defined for the pooled cells.

### Rules

| Rule | Regret (points) | ADAPT | False ADAPT | % of ADAPT | % of cells | Clearly harmful | Loss, w = 5 | Loss, w = 20 | Accuracy (%) |
|---|---|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | 1.182 | 269 (31.1%) | 11 | 4.1 | 1.3 | 0 | 1.219 | 1.358 | 34.48 |
| 2. KGA, radius from held-out groups (D3) | 1.914 | 122 (14.1%) | 2 | 1.6 | 0.2 | 0 | 1.918 | 1.931 | 33.74 |
| 3. KGA, scaled radius (DS) | 1.588 | 262 (30.3%) | 27 | 10.3 | 3.1 | 8 | 1.885 | 2.996 | 34.07 |
| 4. point rule, D2 prediction | 0.467 | 608 (70.4%) | 106 | 17.4 | 12.3 | 38 | 1.866 | 7.113 | 35.19 |
| 4. point rule, D3 prediction | 0.467 | 616 (71.3%) | 111 | 18.0 | 12.8 | 40 | 1.915 | 7.344 | 35.19 |
| 4. point rule, DS prediction | 0.521 | 624 (72.2%) | 117 | 18.8 | 13.5 | 45 | 2.133 | 8.179 | 35.14 |
| 5. always adapt | 3.120 | 864 (100.0%) | 317 | 36.7 | 36.7 | 194 | 15.598 | 62.390 | 32.54 |
| 6. always freeze | 3.066 | 0 (0.0%) | 0 | undefined | 0.0 | 0 | 3.066 | 3.066 | 32.59 |
| 7. fixed policy per candidate | 0.810 | 576 (66.7%) | 110 | 19.1 | 12.7 | 44 | 2.504 | 8.854 | 34.85 |
| 8. fixed policy per setting | 0.715 | 714 (82.6%) | 176 | 24.6 | 20.4 | 63 | 3.299 | 12.986 | 34.94 |
| 9. confidence gate | 4.230 | 221 (25.6%) | 122 | 55.2 | 14.1 | 96 | 10.782 | 35.352 | 31.43 |
| 10. entropy gate | 4.201 | 208 (24.1%) | 119 | 57.2 | 13.8 | 92 | 10.414 | 33.712 | 31.46 |
| 11. drift/KL gate | 2.885 | 173 (20.0%) | 53 | 30.6 | 6.1 | 18 | 3.563 | 6.106 | 32.77 |
| 12. ATC-style gate | 4.083 | 172 (19.9%) | 99 | 57.6 | 11.5 | 81 | 9.600 | 30.285 | 31.57 |
| 13. tuned threshold, confidence drop | 1.224 | 531 (61.5%) | 108 | 20.3 | 12.5 | 42 | 2.758 | 8.514 | 34.43 |
| 14. tuned threshold, entropy drop | 1.264 | 537 (62.2%) | 114 | 21.2 | 13.2 | 47 | 2.961 | 9.324 | 34.39 |
| 15. tuned threshold, marginal KL | 0.933 | 619 (71.6%) | 148 | 23.9 | 17.1 | 55 | 3.108 | 11.263 | 34.72 |
| 16. tuned threshold, pbal drop | 0.670 | 627 (72.6%) | 130 | 20.7 | 15.0 | 51 | 2.708 | 10.351 | 34.99 |
| 17. cost-weighted gate, w = 5 | 0.744 | 389 (45.0%) | 29 | 7.5 | 3.4 | 6 | 1.041 | 2.157 | 34.91 |
| 17. cost-weighted gate, w = 20 | 1.063 | 298 (34.5%) | 15 | 5.0 | 1.7 | 1 | 1.151 | 1.481 | 34.59 |
| Disclosure only: constant radius of the DS fit | 1.242 | 289 (33.4%) | 21 | 7.3 | 2.4 | 1 | 1.356 | 1.781 | 34.41 |

### KGA gates

| Gate | ADAPT | FREEZE | ABSTAIN | No decision | Inclusion (%) | Inclusion by type, range (%) | Mean radius (points) |
|---|---|---|---|---|---|---|---|
| KGA, usual radius (D2, primary) | 269 | 125 | 470 | 0 | 77.3 | 22.2 to 97.2 | 4.40 |
| KGA, radius from held-out groups (D3) | 122 | 124 | 618 | 0 | 90.6 | 41.7 to 100.0 | 6.37 |
| KGA, scaled radius (DS) | 262 | 106 | 496 | 0 | 74.2 | 22.2 to 97.2 | 5.94 |
| Disclosure only: constant radius of the DS fit | 289 | 123 | 452 | 0 | 74.2 | 13.9 to 97.2 | 4.64 |

### Gaps: other rule minus KGA, usual radius (D2, primary) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 2. KGA, radius from held-out groups (D3) | +0.732 | [+0.302, +1.200] | [+0.207, +1.257] | yes | 9/12 | [+0.589, +0.799] | none |
| 3. KGA, scaled radius (DS) | +0.406 | [-0.160, +1.036] | [-0.299, +1.111] | no | 7/12 | [+0.182, +0.549] | none |
| 4. point rule, D2 prediction | -0.715 | [-1.555, +0.203] | [-1.765, +0.335] | no | 3/12 | [-1.068, -0.426] | none |
| 4. point rule, D3 prediction | -0.715 | [-1.543, +0.192] | [-1.750, +0.320] | no | 3/12 | [-1.065, -0.432] | none |
| 4. point rule, DS prediction | -0.661 | [-1.517, +0.274] | [-1.731, +0.409] | no | 2/12 | [-1.021, -0.361] | none |
| 5. always adapt | +1.938 | [+0.581, +3.507] | [+0.181, +3.694] | yes | 10/12 | [+1.294, +2.334] | none |
| 6. always freeze | +1.884 | [+0.615, +3.469] | [+0.196, +3.572] | yes | 9/12 | [+1.299, +2.055] | none |
| 7. fixed policy per candidate | -0.372 | [-1.269, +0.603] | [-1.488, +0.745] | no | 3/12 | [-0.735, -0.083] | none |
| 8. fixed policy per setting | -0.467 | [-1.507, +0.744] | [-1.815, +0.882] | no | 5/12 | [-0.949, -0.135] | none |
| 9. confidence gate | +3.048 | [+1.887, +4.457] | [+1.530, +4.566] | yes | 12/12 | [+2.532, +3.257] | none |
| 10. entropy gate | +3.019 | [+1.821, +4.515] | [+1.431, +4.607] | yes | 12/12 | [+2.460, +3.225] | none |
| 11. drift/KL gate | +1.703 | [+0.337, +3.350] | [-0.095, +3.501] | no | 9/12 | [+1.102, +1.986] | none |
| 12. ATC-style gate | +2.901 | [+1.668, +4.420] | [+1.274, +4.529] | yes | 12/12 | [+2.338, +3.135] | none |
| 13. tuned threshold, confidence drop | +0.042 | [-1.162, +1.385] | [-1.457, +1.541] | no | 3/12 | [-0.435, +0.368] | embroidery, tattoo, videogame |
| 14. tuned threshold, entropy drop | +0.082 | [-1.105, +1.423] | [-1.412, +1.577] | no | 4/12 | [-0.390, +0.396] | embroidery, tattoo, videogame |
| 15. tuned threshold, marginal KL | -0.249 | [-1.215, +0.820] | [-1.469, +0.971] | no | 5/12 | [-0.658, +0.051] | sticker |
| 16. tuned threshold, pbal drop | -0.512 | [-1.394, +0.510] | [-1.656, +0.632] | no | 3/12 | [-0.927, -0.236] | none |
| 17. cost-weighted gate, w = 5 | -0.438 | [-0.839, -0.107] | [-0.875, -0.002] | yes | 1/12 | [-0.522, -0.280] | none |
| 17. cost-weighted gate, w = 20 | -0.119 | [-0.223, -0.040] | [-0.229, -0.010] | yes | 1/12 | [-0.135, -0.076] | none |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -0.178 | [-0.722, +0.422] | [-0.858, +0.503] | no | 4/12 | [-0.416, +0.004] | sticker |
| 17. cost-weighted gate, w = 20 | +0.123 | [-0.184, +0.596] | [-0.373, +0.618] | no | 2/12 | [-0.093, +0.188] | graphic |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -0.674 | [-1.832, +0.711] | [-2.212, +0.865] | no | 3/12 | [-1.255, -0.344] | none |
| mild: 6. always freeze | +2.080 | [+0.659, +3.922] | [+0.152, +4.009] | yes | 8/12 | [+1.372, +2.270] | none |
| aggressive: 5. always adapt | +4.549 | [+2.869, +6.365] | [+2.451, +6.646] | yes | 11/12 | [+3.842, +5.013] | none |
| aggressive: 6. always freeze | +1.688 | [+0.559, +3.064] | [+0.217, +3.158] | yes | 9/12 | [+1.227, +1.841] | none |

### Gaps: other rule minus KGA, radius from held-out groups (D3) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | -0.732 | [-1.200, -0.302] | [-1.257, -0.207] | yes | 0/12 | [-0.799, -0.589] | none |
| 3. KGA, scaled radius (DS) | -0.326 | [-0.934, +0.403] | [-1.128, +0.476] | no | 3/12 | [-0.616, -0.183] | none |
| 4. point rule, D2 prediction | -1.447 | [-2.496, -0.324] | [-2.750, -0.144] | yes | 2/12 | [-1.866, -1.158] | none |
| 4. point rule, D3 prediction | -1.447 | [-2.479, -0.335] | [-2.735, -0.160] | yes | 2/12 | [-1.863, -1.164] | none |
| 4. point rule, DS prediction | -1.393 | [-2.442, -0.259] | [-2.709, -0.078] | yes | 1/12 | [-1.820, -1.093] | none |
| 5. always adapt | +1.205 | [-0.332, +2.972] | [-0.782, +3.193] | no | 9/12 | [+0.495, +1.602] | none |
| 6. always freeze | +1.152 | [+0.086, +2.709] | [-0.431, +2.735] | no | 6/12 | [+0.502, +1.257] | none |
| 7. fixed policy per candidate | -1.104 | [-2.135, +0.060] | [-2.427, +0.220] | no | 2/12 | [-1.533, -0.815] | none |
| 8. fixed policy per setting | -1.199 | [-2.441, +0.201] | [-2.797, +0.400] | no | 4/12 | [-1.748, -0.867] | none |
| 9. confidence gate | +2.316 | [+1.203, +3.733] | [+0.811, +3.820] | yes | 10/12 | [+1.735, +2.545] | none |
| 10. entropy gate | +2.287 | [+1.195, +3.778] | [+0.736, +3.837] | yes | 11/12 | [+1.663, +2.515] | none |
| 11. drift/KL gate | +0.971 | [-0.270, +2.585] | [-0.740, +2.681] | no | 6/12 | [+0.304, +1.191] | none |
| 12. ATC-style gate | +2.169 | [+0.975, +3.696] | [+0.554, +3.785] | yes | 10/12 | [+1.541, +2.422] | none |
| 13. tuned threshold, confidence drop | -0.690 | [-1.891, +0.561] | [-2.140, +0.759] | no | 3/12 | [-1.053, -0.364] | none |
| 14. tuned threshold, entropy drop | -0.650 | [-1.839, +0.607] | [-2.100, +0.800] | no | 3/12 | [-1.021, -0.336] | none |
| 15. tuned threshold, marginal KL | -0.981 | [-2.102, +0.297] | [-2.418, +0.456] | no | 3/12 | [-1.457, -0.681] | none |
| 16. tuned threshold, pbal drop | -1.244 | [-2.313, -0.024] | [-2.627, +0.139] | no | 3/12 | [-1.726, -0.968] | none |
| 17. cost-weighted gate, w = 5 | -1.170 | [-1.837, -0.535] | [-1.945, -0.396] | yes | 1/12 | [-1.321, -1.012] | none |
| 17. cost-weighted gate, w = 20 | -0.851 | [-1.321, -0.411] | [-1.387, -0.315] | yes | 0/12 | [-0.929, -0.719] | none |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -0.876 | [-1.694, -0.019] | [-1.874, +0.121] | no | 3/12 | [-1.178, -0.692] | none |
| 17. cost-weighted gate, w = 20 | -0.450 | [-1.125, +0.248] | [-1.254, +0.355] | no | 2/12 | [-0.654, -0.281] | none |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -1.432 | [-2.855, +0.195] | [-3.276, +0.413] | no | 2/12 | [-2.082, -1.076] | none |
| mild: 6. always freeze | +1.322 | [+0.105, +3.122] | [-0.541, +3.186] | no | 6/12 | [+0.534, +1.443] | none |
| aggressive: 5. always adapt | +3.843 | [+2.040, +5.810] | [+1.589, +6.097] | yes | 10/12 | [+3.072, +4.280] | none |
| aggressive: 6. always freeze | +0.981 | [+0.069, +2.273] | [-0.336, +2.298] | no | 5/12 | [+0.470, +1.071] | none |

### Gaps: other rule minus KGA, scaled radius (DS) (positive favours KGA)

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 1. KGA, usual radius (D2, primary) | -0.406 | [-1.036, +0.160] | [-1.111, +0.299] | no | 5/12 | [-0.549, -0.182] | none |
| 2. KGA, radius from held-out groups (D3) | +0.326 | [-0.403, +0.934] | [-0.476, +1.128] | no | 9/12 | [+0.183, +0.616] | none |
| 4. point rule, D2 prediction | -1.122 | [-1.954, -0.225] | [-2.151, -0.092] | yes | 2/12 | [-1.452, -0.932] | none |
| 4. point rule, D3 prediction | -1.122 | [-1.948, -0.233] | [-2.138, -0.105] | yes | 2/12 | [-1.449, -0.945] | none |
| 4. point rule, DS prediction | -1.067 | [-1.912, -0.161] | [-2.109, -0.026] | yes | 2/12 | [-1.405, -0.888] | none |
| 5. always adapt | +1.531 | [+0.161, +3.069] | [-0.223, +3.286] | no | 9/12 | [+0.910, +1.860] | none |
| 6. always freeze | +1.478 | [+0.478, +2.653] | [+0.179, +2.777] | yes | 11/12 | [+1.118, +1.671] | none |
| 7. fixed policy per candidate | -0.778 | [-1.541, +0.064] | [-1.749, +0.193] | no | 2/12 | [-1.118, -0.584] | none |
| 8. fixed policy per setting | -0.873 | [-1.841, +0.257] | [-2.139, +0.393] | no | 4/12 | [-1.333, -0.684] | none |
| 9. confidence gate | +2.641 | [+1.530, +3.763] | [+1.328, +3.955] | yes | 10/12 | [+2.350, +2.890] | none |
| 10. entropy gate | +2.613 | [+1.518, +3.774] | [+1.285, +3.940] | yes | 11/12 | [+2.279, +2.858] | none |
| 11. drift/KL gate | +1.297 | [+0.183, +2.561] | [-0.096, +2.689] | no | 8/12 | [+0.920, +1.516] | none |
| 12. ATC-style gate | +2.495 | [+1.309, +3.729] | [+1.077, +3.913] | yes | 9/12 | [+2.157, +2.765] | none |
| 13. tuned threshold, confidence drop | -0.365 | [-1.410, +0.871] | [-1.711, +0.981] | no | 3/12 | [-0.810, -0.134] | none |
| 14. tuned threshold, entropy drop | -0.324 | [-1.372, +0.913] | [-1.672, +1.024] | no | 3/12 | [-0.766, -0.089] | none |
| 15. tuned threshold, marginal KL | -0.655 | [-1.483, +0.286] | [-1.728, +0.418] | no | 3/12 | [-1.042, -0.450] | none |
| 16. tuned threshold, pbal drop | -0.918 | [-1.806, +0.071] | [-2.042, +0.205] | no | 3/12 | [-1.311, -0.738] | none |
| 17. cost-weighted gate, w = 5 | -0.844 | [-1.491, -0.282] | [-1.552, -0.137] | yes | 3/12 | [-0.942, -0.656] | none |
| 17. cost-weighted gate, w = 20 | -0.525 | [-1.139, +0.005] | [-1.197, +0.146] | no | 5/12 | [-0.628, -0.306] | none |

Weighted loss of the cost-weighted gate minus that of KGA, at the gate's own weight:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| 17. cost-weighted gate, w = 5 | -0.843 | [-1.462, -0.293] | [-1.520, -0.167] | yes | 4/12 | [-0.945, -0.664] | none |
| 17. cost-weighted gate, w = 20 | -1.515 | [-3.842, +0.058] | [-3.964, +0.934] | no | 5/12 | [-1.798, -0.466] | none |

Against the two fixed policies within each strength:

| Other rule | Gap (points) | 95% bootstrap | 95% Student t | Both exclude 0 | Types with positive gap | One type left out, range | Sign changes without |
|---|---|---|---|---|---|---|---|
| mild: 5. always adapt | -0.934 | [-2.065, +0.410] | [-2.427, +0.559] | no | 4/12 | [-1.480, -0.713] | none |
| mild: 6. always freeze | +1.820 | [+0.578, +3.343] | [+0.173, +3.467] | yes | 11/12 | [+1.259, +2.044] | none |
| aggressive: 5. always adapt | +3.997 | [+2.194, +5.841] | [+1.802, +6.192] | yes | 11/12 | [+3.300, +4.557] | none |
| aggressive: 6. always freeze | +1.135 | [+0.343, +2.099] | [+0.100, +2.171] | yes | 9/12 | [+0.783, +1.299] | none |

### Results by rendition type (D2)

| Type | Helpful / zero / harmful | Regret KGA | Regret always adapt | Regret always freeze | Regret per-setting policy | ADAPT | False ADAPT | Inclusion (%) | Mean radius |
|---|---|---|---|---|---|---|---|---|---|
| embroidery | 61 / 0 / 11 | 0.101 | 0.889 | 8.417 | 0.722 | 59 | 0 | 97.2 | 4.89 |
| graffiti | 58 / 2 / 12 | 0.521 | 1.622 | 3.503 | 0.031 | 45 | 0 | 91.7 | 4.37 |
| graphic | 41 / 3 / 28 | 0.229 | 3.347 | 1.024 | 0.431 | 33 | 4 | 83.3 | 4.69 |
| misc | 44 / 1 / 27 | 1.615 | 2.861 | 1.653 | 0.271 | 1 | 0 | 91.7 | 4.16 |
| origami | 33 / 1 / 38 | 0.431 | 3.413 | 0.872 | 0.851 | 25 | 6 | 61.1 | 4.18 |
| painting | 52 / 1 / 19 | 1.240 | 3.549 | 2.660 | 0.222 | 26 | 0 | 93.1 | 4.43 |
| sculpture | 31 / 2 / 39 | 0.601 | 3.719 | 0.601 | 0.698 | 0 | 0 | 97.2 | 4.24 |
| sketch | 48 / 1 / 23 | 1.764 | 3.910 | 3.403 | 0.347 | 24 | 1 | 72.2 | 4.15 |
| sticker | 60 / 0 / 12 | 4.115 | 1.688 | 5.122 | 0.000 | 10 | 0 | 62.5 | 4.31 |
| tattoo | 62 / 0 / 10 | 1.410 | 1.010 | 7.378 | 0.111 | 46 | 0 | 70.8 | 4.36 |
| toy | 57 / 0 / 15 | 2.160 | 2.406 | 2.160 | 0.059 | 0 | 0 | 84.7 | 4.46 |
| videogame | 0 / 0 / 72 | 0.000 | 9.021 | 0.000 | 4.840 | 0 | 0 | 22.2 | 4.56 |

### Descriptive table (no test)

| Factor | Level | Cells | B > 0 | B = 0 | B < 0 | Clearly helpful | Clearly harmful | abs(B) > 2 points | Mean B | Statistics part (a_bn - a0) | Update part (aA - a_bn) | update_norm = 0 | Non-finite feature |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | all | 864 | 547 (63%) | 11 (1%) | 306 (35%) | 328 (38%) | 194 (22%) | 642 (74%) | -0.05 | +3.83 | -3.88 | 161 | 0 |
| type | embroidery | 72 | 61 (85%) | 0 (0%) | 11 (15%) | 60 (83%) | 7 (10%) | 69 (96%) | +7.53 | +11.19 | -3.66 | 18 | 0 |
| type | graffiti | 72 | 58 (81%) | 2 (3%) | 12 (17%) | 44 (61%) | 10 (14%) | 67 (93%) | +1.88 | +4.65 | -2.76 | 18 | 0 |
| type | graphic | 72 | 41 (57%) | 3 (4%) | 28 (39%) | 6 (8%) | 15 (21%) | 31 (43%) | -2.32 | +1.75 | -4.07 | 15 | 0 |
| type | misc | 72 | 44 (61%) | 1 (1%) | 27 (38%) | 20 (28%) | 13 (18%) | 42 (58%) | -1.21 | +2.25 | -3.46 | 11 | 0 |
| type | origami | 72 | 33 (46%) | 1 (1%) | 38 (53%) | 2 (3%) | 17 (24%) | 33 (46%) | -2.54 | +1.47 | -4.01 | 14 | 0 |
| type | painting | 72 | 52 (72%) | 1 (1%) | 19 (26%) | 31 (43%) | 13 (18%) | 58 (81%) | -0.89 | +3.86 | -4.75 | 8 | 0 |
| type | sculpture | 72 | 31 (43%) | 2 (3%) | 39 (54%) | 4 (6%) | 18 (25%) | 28 (39%) | -3.12 | +0.56 | -3.68 | 12 | 0 |
| type | sketch | 72 | 48 (67%) | 1 (1%) | 23 (32%) | 33 (46%) | 12 (17%) | 58 (81%) | -0.51 | +5.12 | -5.63 | 14 | 0 |
| type | sticker | 72 | 60 (83%) | 0 (0%) | 12 (17%) | 51 (71%) | 11 (15%) | 67 (93%) | +3.43 | +7.94 | -4.50 | 13 | 0 |
| type | tattoo | 72 | 62 (86%) | 0 (0%) | 10 (14%) | 58 (81%) | 8 (11%) | 68 (94%) | +6.37 | +9.12 | -2.76 | 15 | 0 |
| type | toy | 72 | 57 (79%) | 0 (0%) | 15 (21%) | 19 (26%) | 12 (17%) | 52 (72%) | -0.25 | +3.01 | -3.26 | 10 | 0 |
| type | videogame | 72 | 0 (0%) | 0 (0%) | 72 (100%) | 0 (0%) | 58 (81%) | 69 (96%) | -9.02 | -4.99 | -4.03 | 13 | 0 |
| batch | 8 | 432 | 270 (62%) | 7 (2%) | 155 (36%) | 157 (36%) | 105 (24%) | 327 (76%) | -0.36 | +3.74 | -4.10 | 96 | 0 |
| batch | 16 | 432 | 277 (64%) | 4 (1%) | 151 (35%) | 171 (40%) | 89 (21%) | 315 (73%) | +0.25 | +3.91 | -3.66 | 65 | 0 |
| composition | iid | 288 | 193 (67%) | 4 (1%) | 91 (32%) | 128 (44%) | 47 (16%) | 218 (76%) | +1.80 | +3.82 | -2.03 | 8 | 0 |
| composition | imbalanced | 288 | 173 (60%) | 2 (1%) | 113 (39%) | 95 (33%) | 74 (26%) | 216 (75%) | -0.98 | +3.77 | -4.75 | 32 | 0 |
| composition | single_class | 288 | 181 (63%) | 5 (2%) | 102 (35%) | 105 (36%) | 73 (25%) | 208 (72%) | -0.97 | +3.89 | -4.87 | 121 | 0 |
| strength | aggressive | 432 | 223 (52%) | 6 (1%) | 203 (47%) | 145 (34%) | 156 (36%) | 347 (80%) | -2.86 | +3.84 | -6.70 | 86 | 0 |
| strength | mild | 432 | 324 (75%) | 5 (1%) | 103 (24%) | 183 (42%) | 38 (9%) | 295 (68%) | +2.75 | +3.82 | -1.06 | 75 | 0 |

## Overlap of the evaluation pools (mean over pairs, %)

| embroidery | graffiti | graphic | misc | origami | painting | sculpture | sketch | sticker | tattoo | toy | videogame |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 56 | 43 | 63 | 7 | 73 | 14 | 34 | 9 | 79 | 20 | 26 | 30 |

## Choices the protocol left open

- Order of the cells: records are put in the order of protocol 4.9 before any fit, whatever their order in the file, because the subsampling of the regressor depends on the order of its rows.
- Accuracies and B are taken as whole numbers of images divided by 400 (B = (n10 - n01)/400 exactly). The stored single-precision values must agree within 1e-6; only their rounding is removed. The scaled-radius function takes the two accuracies and forms their difference itself; its fit therefore uses B up to about 1e-16.
- Rounding check, not named in the protocol, added for disclosure, changes no result; the verdicts of 7.3 use the image counts only: B takes few distinct values, so many tree splits tie and are decided by rounding errors far below one image. The three KGA gates are therefore fitted a second time on the stored single-precision values of B and the accuracies; decisions that differ, and the verdict they would give, are listed.
- Rows of the scaled-radius rule: one checkpoint label for all cells; the environment is the rendition type.
- On a cell with a non-finite feature KGA has no prediction and no radius: it is listed as 'no decision' beside ADAPT, FREEZE and ABSTAIN, and mean radii are over the other cells.
- The mean B of the fixed policies (rules 7 and 8) leaves out cells with a non-finite feature, as 3.12 says for all fitting; its sign is taken from whole image counts.
- If always adapt and always freeze have equal regret (within 1e-9 points), both are named as the better fixed policy.
- 'Lower regret' and 'a gap changes sign' use the same tolerance of 1e-9 points as 'excludes zero'.
- For the cost-weighted gate both the regret gap and the gap in weighted loss at its own weight are given.
- Of the intervals that the imported function gap returns, only the one over rendition types is kept (6.8).
- The by-product D3b of held_out is switched off (N_DIV = 0); this does not touch D2 or D3.
- The deadline of 9.5 is written in LOCK part 1 as local time; it is read with the UTC offset of the lock's own time stamp.
- Fallback of 9.5: the run counts as complete if every planned cell has a record, whatever the form of the record. A record that is present but malformed or doubled is a matter for 9.4 and does not open the fallback.
- Overlap of the pools of a type: shared images divided by 400, averaged over all pairs of its conditions.

## Software and files

Versions: python 3.12.13, numpy 2.4.6, scipy 1.17.1, scikit_learn 1.9.0.
Records: SHA-256 e85d63338c2d4d3d125512b6f65f94005083d9c2fd90bbb79f57cf71ee824d9b, variant S2.

- `docs/research/kbound/next_phase/calibration_value_protocol.json` 754ac56d51335800469b48230f83c354afbde4bf67b4f40b97b6a9fdb27eeace
- `experiments/kbound/natural_imagenet_r/analyze.py` 2a3665e82f52f000182aec9cff9f45657f12eaac21be145f44008d552f5f1558
- `experiments/kbound/poem_aetta/baselines.py` e692548094337ddba8baac6808d8533ce7773115c2a5459a8c72750f45d478d4
- `experiments/kbound/revision_r1/e10_natural_heldout.py` 1035930d31eaa002210196a2969c1ad012418f1cf6a2e8ab094aa4e63fd2b5f4
- `experiments/kbound/revision_r1/e1_coverage_factorial.py` 66ba1f55603b0226e6ecc2a0abddb0e877bb79e4867865aff264d9837bcfb573
- `experiments/kbound/revision_r4_rule_comparison/rule_comparison.py` 3e44686a8ad00649b0f2089fc17e6a875a2f2aefd6a9e24103db0a1020c50a2a
- `experiments/kbound/revision_r5_paper_support/s10_few_cluster_intervals.py` 1fd037dcbc3b496670093faca8f578936628065f12e73fe782f24fe2764be40f
- `experiments/kbound/revision_r5_paper_support/s11_cost_weighted_rule.py` fca69db3b71d00c09fef1c2fbdfa657055f7811dc051c25e97baeb623a8f8bb2
- `experiments/kbound/revision_r5_paper_support/s6_officehome_rules.py` c8d9cdeef95ffc50969a07be52df211da5b34233470b8c0a032b35f76d6622cd
- `experiments/kbound/revision_r5_paper_support/s7_unseen_type_designs.py` 448aa61183ba085cd710f4d68a4b313566886885013bcf92520aea725301a326
- `experiments/kbound/revision_r5_paper_support/s8_other_panels_and_corrections.py` 5ef40f07a24623de8bade0cc9bdd85386a42552a9c3d6e96642163d983bcaa13
- `kga/__init__.py` 7610aa0c31f5d4119f810d8fa818b33cabe0afe1608df74c517fcb3dea762c85
- `kga/_validation.py` 937e21419b8335c24fde86de74ecc67c65e63c5ae41a960bfefa493cc291ef9f
- `kga/_version.py` b2911cbed9fd15de6efc1c512cf2ae674d67b1e5af5b3150201e81aa31e091bf
- `kga/assumptions.py` 1e990c0a43097a2abf2ffaf41224c2c1b8bf66add94c19873f5f6e4da332a69a
- `kga/benefit.py` 76fa5a666353d98d65acfeb4734d952d127a659dafca63dccd1bee2050308d56
- `kga/calibration_value.py` 37c22db4fb59aef353c24f3375fcee1b256cc2e40621917d4882ebcc9f505590
- `kga/certificate.py` 900fc37c4a9c8774e5f092bf359bea931e469ac66566eaa3ef3e5a1350f1bdc5
- `kga/crossfit.py` a82b16337e12f469f09b732caaa7c8305ff05edac8713fe2f4b2d12ff33ec5ac
- `kga/evidence.py` 26a722c07ee9bcd19c497ad5ed82cd4b58f0299f9801969b57462d4773776138
- `kga/frontier.py` 21aa44db37070e3322ddcbdbf261c992d61c9c845b46d51bcb5c1e6e3f6710fa
- `kga/gateway/__init__.py` b114371c7f24b42fa22fb0b727fcec66e2e53bcacf067cac8c11c6b2cd2cc929
- `kga/gateway/async_gateway.py` d367abb6e78b554fc0b64b41aa365855db73b8c9f25e886b3a9976f1370cf20e
- `kga/gateway/interface.py` 369e3864d7b4befc77c51f3fbf51626401309fcf5d47d035d3f0890dcd47e464
- `kga/gateway/modes.py` 678330ce3f10d6e939b28424e1d8eeb84ce1f52edd61f9d069e43ef5cc4dbb3a
- `kga/gateway/safe_gateway.py` 61a25fb715872cffe81fcb4c53d48581d1f5652fcdc6251541a591e26a1bacd5
- `kga/guards/__init__.py` 720b840bec538a58c75e0645ce5604200a9be347562794b0902885eb573515b7
- `kga/guards/circuit_breaker.py` a459c75d4f327887c326a727498b8937b34daeba5e4e77ba03e789b145fff0b0
- `kga/guards/evidence_support.py` 39ac8ad1e43f5c6ff72fd0bf2c294522a17852159a9c92eef15aca59a87356d8
- `kga/guards/numerical_health.py` 345186f12cbf5b8dcd4cc438d118476fc9c96fa8b6be435f54c82d642bb56a5e
- `kga/guards/state_backend.py` e576fe544c2b7d690ce8787d2caa3d04be72b05fcb93d4ba6142f0d3c538d886
- `kga/guards/streaming_monitor.py` 1c4e5a1fec291d51ccc1ed9818eace41a60cd07714eaea4b98f2b68c598996ca
- `kga/integrations/__init__.py` dac550baf406eb78d325df35145a5b58fc7708a14bb704772255adee61b96164
- `kga/integrations/torch_adapter.py` 6871b28b35bf9f742c049aa208816244845d238fb39f98c12f0d916249274692
- `kga/kga.py` 838e09096d44f678b5783a6b840ac855dd6ba1c77af531df6a1b3859205d72c3
- `kga/observability/__init__.py` 560df71ce7a5296d41ccbf90507b7e9dbaabd8f3eec10c6eafcab8fe341d64ba
- `kga/observability/audit_logger.py` a23d11b897cbf196c22605b3f9657830516ca45c558f6708085b0d2c0e5945ad
- `kga/observability/metrics.py` b9b7870e7965a31fdedf731b33cd01244fa244a4a7fd453cefebbba32c957502
- `kga/policy.py` 93152a5b1e8c66d392b9e09b3f28e490591da8f187497d1ef5a4826d5f0d4fce
- `kga/population_transfer.py` efe60f84dec4fb18a1f4507636264ea3e05b3a4923d957b2af0420f717c4c90b
- `kga/registry/__init__.py` a878670a289b1c116ccc02564dbe5dc11a6c49f338e8db0d72f6a0832d661a36
- `kga/registry/sealed_protocol.py` e7918c516217e9a985f0f701d38cb2a789a77c7a87baded63d97542a3bfd2dc8
- `kga/routing.py` 2ce4d65a105c62749c77392ee4c059275ede787205a67006286f11a994220234
- `kga/sensitivity.py` fc3288b6ce4494de836d744da847612bdd34531588a8e917ddb69e8ee7474068
