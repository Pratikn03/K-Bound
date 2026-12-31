# Findings, S11: a cost-weighted gate on the records of the harm-weight study (Table S68)

Retrospective and descriptive. The design is in the script's docstring, written before the first run; the script was not changed afterwards.
It was not a blind test: the losses of all the other rules on these records were already known. One source checkpoint per benchmark; no
interval is adjusted for multiplicity.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python experiments/kbound/revision_r5_paper_support/s11_cost_weighted_rule.py

`python` must have scikit-learn 1.8.0. Output: `results/s11_cost_weighted_rule.json`, 4 s with 6 workers.

**Rule.** ADAPT iff prediction > radius * (lambda - 1)/(lambda + 1), otherwise keep the frozen model. The factor is 0, 2/3 and 19/21 at lambda = 1, 5, 20.
At lambda = 1 this is the point rule, by construction. "CW" below = this gate, with the constant or the scaled radius.

**Environment.** Table S64, the harm-weight study, is printed from the scikit-learn 1.8.0 refit attached to the s8 results. The main block here was computed under the same version (Python 3.12.7,
numpy 2.4.4, scipy 1.17.1; the attached s8 run had Python 3.11.14 and scipy 1.17.0). Predictions, both radii and folds come from s8's own functions, and the script
requires every rule shared with s8 to reproduce that run: ADAPT and false ADAPT counts exactly, losses to 1e-9 pp. All did. The saved file was made with
`--attach-other FILE`, which adds the scikit-learn 1.9.0 result (made with `--out FILE`) in the field `other_environment`.

## Answer

**CIFAR-10-C, lambda = 5 and 20.**
- With the **scaled** radius the gate had lower loss than the point rule and than both KGA gates in all six candidate-by-weight cases, and lower loss than the tuned margin in
  five of six (not SAR at 5: 0.051 against 0.047).
- With the **constant** radius it was below the point rule in all six and below both KGA gates in the three cases at lambda = 5, but in none at lambda = 20, where KGA with the scaled
  radius was lower for all three candidates. It was below the tuned margin only for Tent.
- **No gap to the point rule, to either KGA gate or to the tuned margin excludes zero under both intervals.** Some exclude it under the bootstrap only (tables below).
  At lambda = 20 the gains over KGA with the same radius are small: at most 0.010 pp (constant) and 0.032 pp (scaled).

**CIFAR-10-C, lambda = 1.** The gate is the point rule. It is below both KGA gates for all three candidates (already known), below the tuned margin for Tent and by less than 0.001 pp
for SAR, and above it for EATA.

**ImageNet-C: the result does not carry over.**
- EATA and SAR: at lambda = 5 and 20 the gate had **higher** loss than the point rule with either radius; for SAR both intervals exclude zero, against the gate. It was also above
  the tuned margin, except for EATA with the constant radius at 5.
- Tent, constant radius: below the point rule, both KGA gates and the tuned margin at 5 and 20, with 5 and 2 ADAPT decisions in 135. Of these gaps, only the one to the point rule at 20 excludes zero under both intervals
  (+6.135), and always freezing has nearly the same advantage there. The gap to always adapt also does, at 5 and at 20.
- Tent, scaled radius: at 5 it was **above** both KGA gates and the tuned margin, because of one false ADAPT; at 20 it never adapted and equals always freeze.

## Losses (pp), with ADAPT and false ADAPT counts in parentheses

CIFAR-10-C, 2,160 cells per candidate:

| Candidate | lambda | CW constant | CW scaled | Point rule | KGA constant | KGA scaled | Tuned margin | Always adapt | Always freeze |
|---|---|---|---|---|---|---|---|---|---|
| Tent | 1 | 0.075 (1529, 165) | 0.075 (1529, 165) | 0.075 (1529, 165) | 0.215 (1073, 0) | 0.142 (1180, 1) | 0.082 (1431, 131) | 0.798 (2160, 721) | 12.394 (0, 0) |
| Tent | 5 | 0.124 (1197, 4) | 0.089 (1239, 6) | 0.287 (1529, 165) | 0.215 (1073, 0) | 0.143 (1180, 1) | 0.226 (1083, 4) | 3.988 (2160, 721) | 12.394 (0, 0) |
| Tent | 20 | 0.215 (1073, 0) | 0.114 (1201, 1) | 1.083 (1529, 165) | 0.215 (1073, 0) | 0.146 (1180, 1) | 0.233 (1080, 3) | 15.951 (2160, 721) | 12.394 (0, 0) |
| EATA | 1 | 0.031 (1644, 108) | 0.031 (1644, 108) | 0.031 (1644, 108) | 0.154 (1217, 1) | 0.089 (1315, 2) | 0.029 (1545, 53) | 0.328 (2160, 559) | 13.134 (0, 0) |
| EATA | 5 | 0.076 (1343, 4) | 0.059 (1390, 8) | 0.108 (1644, 108) | 0.156 (1217, 1) | 0.091 (1315, 2) | 0.066 (1382, 12) | 1.638 (2160, 559) | 13.134 (0, 0) |
| EATA | 20 | 0.152 (1227, 1) | 0.087 (1334, 2) | 0.397 (1644, 108) | 0.162 (1217, 1) | 0.099 (1315, 2) | 0.094 (1380, 11) | 6.553 (2160, 559) | 13.134 (0, 0) |
| SAR | 1 | 0.034 (2160, 224) | 0.034 (2160, 224) | 0.034 (2160, 224) | 0.129 (1493, 2) | 0.082 (1608, 6) | 0.034 (2146, 217) | 0.034 (2160, 224) | 14.047 (0, 0) |
| SAR | 5 | 0.081 (1618, 7) | 0.051 (1744, 20) | 0.168 (2160, 224) | 0.129 (1493, 2) | 0.084 (1608, 6) | 0.047 (1788, 29) | 0.168 (2160, 224) | 14.047 (0, 0) |
| SAR | 20 | 0.124 (1509, 2) | 0.091 (1625, 7) | 0.671 (2160, 224) | 0.131 (1493, 2) | 0.094 (1608, 6) | 0.108 (1766, 29) | 0.671 (2160, 224) | 14.047 (0, 0) |

ImageNet-C, 135 cells per candidate (EATA and SAR contain exact copies, see below):

| Candidate | lambda | CW constant | CW scaled | Point rule | KGA constant | KGA scaled | Tuned margin | Always adapt | Always freeze |
|---|---|---|---|---|---|---|---|---|---|
| Tent | 1 | 0.787 (53, 16) | 0.787 (53, 16) | 0.787 (53, 16) | 1.446 (0, 0) | 1.446 (0, 0) | 0.736 (35, 7) | 1.906 (135, 75) | 1.446 (0, 0) |
| Tent | 5 | 1.239 (5, 0) | 1.601 (1, 1) | 2.191 (53, 16) | 1.446 (0, 0) | 1.446 (0, 0) | 1.376 (35, 7) | 9.531 (135, 75) | 1.446 (0, 0) |
| Tent | 20 | 1.323 (2, 0) | 1.446 (0, 0) | 7.458 (53, 16) | 1.446 (0, 0) | 1.446 (0, 0) | 2.604 (16, 5) | 38.122 (135, 75) | 1.446 (0, 0) |
| EATA | 1 | 0.010 (134, 2) | 0.010 (134, 2) | 0.010 (134, 2) | 0.694 (86, 0) | 1.879 (52, 0) | 0.444 (99, 0) | 0.010 (135, 3) | 3.419 (0, 0) |
| EATA | 5 | 0.218 (111, 0) | 1.753 (62, 0) | 0.048 (134, 2) | 0.694 (86, 0) | 1.879 (52, 0) | 0.444 (99, 0) | 0.048 (135, 3) | 3.419 (0, 0) |
| EATA | 20 | 0.694 (86, 0) | 1.851 (56, 0) | 0.193 (134, 2) | 0.694 (86, 0) | 1.879 (52, 0) | 0.444 (99, 0) | 0.193 (135, 3) | 3.419 (0, 0) |
| SAR | 1 | 0.000 (114, 0) | 0.000 (114, 0) | 0.000 (114, 0) | 2.599 (17, 0) | 1.875 (39, 0) | 0.211 (98, 0) | 5.293 (135, 21) | 3.189 (0, 0) |
| SAR | 5 | 2.376 (37, 0) | 1.828 (41, 0) | 0.000 (114, 0) | 2.599 (17, 0) | 1.875 (39, 0) | 0.211 (98, 0) | 26.467 (135, 21) | 3.189 (0, 0) |
| SAR | 20 | 2.437 (28, 0) | 1.875 (39, 0) | 0.000 (114, 0) | 2.599 (17, 0) | 1.875 (39, 0) | 0.211 (98, 0) | 105.867 (135, 21) | 3.189 (0, 0) |

## Paired gaps, other rule minus the cost-weighted gate (pp)

Positive favours the cost-weighted gate. Brackets: percentile bootstrap; Student t. `**` = both exclude zero, `*` = bootstrap only. Lambda = 1 is left out here (in the JSON).

CIFAR-10-C, six corruption types:

| Candidate, lambda | Gate | Point rule | KGA constant | KGA scaled | Tuned margin |
|---|---|---|---|---|---|
| Tent, 5 | constant | +0.163 [-0.067, +0.433; -0.200, +0.526] | +0.091 [0.000, +0.192; -0.058, +0.240] | +0.019 [-0.034, +0.076; -0.061, +0.099] | +0.102 [-0.112, +0.430; -0.302, +0.507] |
| Tent, 5 | scaled | +0.198 [-0.017, +0.475; -0.164, +0.559] | +0.126 [0.000, +0.252; -0.078, +0.330]* | +0.054 [-0.004, +0.148; -0.063, +0.171] | +0.137 [-0.046, +0.467; -0.279, +0.554] |
| Tent, 20 | constant | +0.868 [+0.046, +1.922; -0.530, +2.266]* | 0.000 [0.000, 0.000; 0.000, 0.000] | -0.069 [-0.201, +0.019; -0.232, +0.094] | +0.018 [-0.213, +0.278; -0.314, +0.351] |
| Tent, 20 | scaled | +0.968 [+0.127, +2.112; -0.528, +2.465]* | +0.101 [0.000, +0.223; -0.069, +0.270] | +0.032 [0.000, +0.077; -0.026, +0.091] | +0.119 [-0.094, +0.462; -0.307, +0.545] |
| EATA, 5 | constant | +0.031 [-0.025, +0.119; -0.080, +0.142] | +0.079 [0.000, +0.228; -0.109, +0.268] | +0.015 [-0.002, +0.042; -0.018, +0.049] | -0.010 [-0.023, +0.001; -0.028, +0.008] |
| EATA, 5 | scaled | +0.048 [-0.008, +0.129; -0.055, +0.152] | +0.096 [+0.005, +0.252; -0.105, +0.297]* | +0.032 [+0.003, +0.071; -0.018, +0.082]* | +0.007 [-0.012, +0.032; -0.024, +0.038] |
| EATA, 20 | constant | +0.245 [-0.016, +0.582; -0.188, +0.678] | +0.010 [0.000, +0.021; -0.006, +0.027] | -0.053 [-0.166, +0.008; -0.197, +0.090] | -0.058 [-0.164, 0.000; -0.193, +0.078] |
| EATA, 20 | scaled | +0.310 [+0.102, +0.614; -0.068, +0.688]* | +0.076 [+0.004, +0.212; -0.097, +0.248]* | +0.012 [+0.001, +0.027; -0.008, +0.032]* | +0.008 [-0.014, +0.032; -0.025, +0.041] |
| SAR, 5 | constant | +0.087 [-0.057, +0.235; -0.133, +0.307] | +0.048 [-0.005, +0.150; -0.081, +0.178] | +0.004 [0.000, +0.011; -0.006, +0.014] | -0.034 [-0.097, 0.000; -0.114, +0.045] |
| SAR, 5 | scaled | +0.117 [+0.001, +0.237; -0.070, +0.303]* | +0.078 [-0.001, +0.185; -0.062, +0.218] | +0.033 [-0.001, +0.087; -0.034, +0.101] | -0.005 [-0.014, +0.001; -0.017, +0.008] |
| SAR, 20 | constant | +0.546 [-0.043, +1.150; -0.357, +1.450] | +0.007 [0.000, +0.020; -0.011, +0.024] | -0.030 [-0.118, +0.027; -0.139, +0.078] | -0.017 [-0.103, +0.051; -0.124, +0.091] |
| SAR, 20 | scaled | +0.580 [+0.031, +1.143; -0.284, +1.444]* | +0.040 [-0.022, +0.142; -0.087, +0.167] | +0.003 [0.000, +0.007; -0.002, +0.008] | +0.017 [+0.001, +0.036; -0.009, +0.043]* |

ImageNet-C, nine noise-type x severity blocks:

| Candidate, lambda | Gate | Point rule | KGA constant | KGA scaled | Tuned margin |
|---|---|---|---|---|---|
| Tent, 5 | constant | +0.952 [-0.420, +2.324; -0.778, +2.682] | +0.207 [0.000, +0.584; -0.224, +0.639] | +0.207 [0.000, +0.584; -0.224, +0.639] | +0.136 [-0.954, +1.385; -1.338, +1.611] |
| Tent, 5 | scaled | +0.590 [-1.077, +2.191; -1.462, +2.642] | -0.155 [-0.464, 0.000; -0.511, +0.202] | -0.155 [-0.464, 0.000; -0.511, +0.202] | -0.226 [-1.627, +1.252; -2.027, +1.576] |
| Tent, 20 | constant | +6.135 [+1.772, +10.583; +0.570, +11.700]** | +0.124 [0.000, +0.372; -0.162, +0.410] | +0.124 [0.000, +0.372; -0.162, +0.410] | +1.282 [-0.379, +3.928; -1.666, +4.229] |
| Tent, 20 | scaled | +6.011 [+1.511, +10.567; +0.315, +11.708]** | 0.000 [0.000, 0.000; 0.000, 0.000] | 0.000 [0.000, 0.000; 0.000, 0.000] | +1.158 [-0.441, +3.804; -1.808, +4.124] |
| EATA, 5 | constant | -0.170 [-0.344, -0.031; -0.372, +0.032]* | +0.476 [+0.012, +1.100; -0.257, +1.208]* | +1.660 [+0.402, +3.305; -0.172, +3.493]* | +0.226 [-0.094, +0.613; -0.221, +0.673] |
| EATA, 5 | scaled | -1.705 [-3.379, -0.419; -3.556, +0.146]* | -1.059 [-2.721, +0.172; -3.002, +0.884] | +0.126 [0.000, +0.329; -0.097, +0.348] | -1.309 [-2.825, +0.001; -3.111, +0.493] |
| EATA, 20 | constant | -0.501 [-1.393, +0.190; -1.486, +0.483] | 0.000 [0.000, 0.000; 0.000, 0.000] | +1.185 [+0.038, +2.778; -0.699, +3.068]* | -0.250 [-1.044, +0.275; -1.115, +0.616] |
| EATA, 20 | scaled | -1.659 [-3.346, -0.260; -3.613, +0.296]* | -1.157 [-2.745, -0.012; -3.051, +0.737]* | +0.028 [0.000, +0.065; -0.016, +0.071] | -1.407 [-2.837, -0.101; -3.147, +0.333]* |
| SAR, 5 | constant | -2.376 [-4.153, -0.828; -4.449, -0.304]** | +0.222 [0.000, +0.546; -0.159, +0.604] | -0.501 [-1.866, +0.291; -2.048, +1.045] | -2.165 [-4.029, -0.646; -4.336, +0.006]* |
| SAR, 5 | scaled | -1.828 [-3.386, -0.667; -3.550, -0.106]** | +0.771 [-0.073, +2.100; -0.734, +2.276] | +0.048 [0.000, +0.121; -0.038, +0.133] | -1.616 [-3.196, -0.375; -3.413, +0.181]* |
| SAR, 20 | constant | -2.437 [-4.182, -0.936; -4.467, -0.407]** | +0.162 [0.000, +0.486; -0.211, +0.535] | -0.562 [-1.927, +0.220; -2.085, +0.961] | -2.226 [-4.067, -0.690; -4.361, -0.091]** |
| SAR, 20 | scaled | -1.875 [-3.402, -0.733; -3.572, -0.178]** | +0.724 [-0.158, +2.100; -0.805, +2.252] | 0.000 [0.000, 0.000; 0.000, 0.000] | -1.664 [-3.236, -0.462; -3.441, +0.113]* |

The gaps to the fixed policies are in the JSON and in the next section.

## Per candidate and weight

"gate" = the cost-weighted gate is lower, "other rule" = it is higher.

CIFAR-10-C:

| Candidate, lambda | Gate | Below point rule | Below both KGA gates | Below tuned margin | Both intervals exclude zero (which rule is lower) | Bootstrap only |
|---|---|---|---|---|---|---|
| Tent, 1 | either (same decisions) | equal | yes | yes | always adapt (gate); always freeze (gate) | none |
| Tent, 5 | constant | yes | yes | yes | always adapt (gate); always freeze (gate) | none |
| Tent, 5 | scaled | yes | yes | yes | always adapt (gate); always freeze (gate) | KGA constant (gate) |
| Tent, 20 | constant | yes | constant: equal, scaled: no | yes | always adapt (gate); always freeze (gate) | point rule (gate) |
| Tent, 20 | scaled | yes | yes | yes | always adapt (gate); always freeze (gate) | point rule (gate) |
| EATA, 1 | either (same decisions) | equal | yes | no | always adapt (gate); always freeze (gate) | KGA constant (gate); KGA scaled (gate) |
| EATA, 5 | constant | yes | yes | no | always adapt (gate); always freeze (gate) | none |
| EATA, 5 | scaled | yes | yes | yes | always adapt (gate); always freeze (gate) | KGA constant (gate); KGA scaled (gate) |
| EATA, 20 | constant | yes | constant: yes, scaled: no | no | always adapt (gate); always freeze (gate) | none |
| EATA, 20 | scaled | yes | yes | yes | always adapt (gate); always freeze (gate) | point rule (gate); KGA constant (gate); KGA scaled (gate) |
| SAR, 1 | either (same decisions) | equal | yes | yes | always freeze (gate) | none |
| SAR, 5 | constant | yes | yes | no | always freeze (gate) | none |
| SAR, 5 | scaled | yes | yes | no | always freeze (gate) | point rule (gate); always adapt (gate) |
| SAR, 20 | constant | yes | constant: yes, scaled: no | no | always freeze (gate) | none |
| SAR, 20 | scaled | yes | yes | yes | always freeze (gate) | point rule (gate); tuned margin (gate); always adapt (gate) |

ImageNet-C:

| Candidate, lambda | Gate | Below point rule | Below both KGA gates | Below tuned margin | Both intervals exclude zero (which rule is lower) | Bootstrap only |
|---|---|---|---|---|---|---|
| Tent, 1 | either (same decisions) | equal | yes | no | none | always adapt (gate) |
| Tent, 5 | constant | yes | yes | yes | always adapt (gate) | none |
| Tent, 5 | scaled | yes | constant: no, scaled: no | no | always adapt (gate) | none |
| Tent, 20 | constant | yes | yes | yes | point rule (gate); always adapt (gate) | none |
| Tent, 20 | scaled | yes | constant: equal, scaled: equal | yes | point rule (gate); always adapt (gate) | none |
| EATA, 1 | either (same decisions) | equal | yes | yes | KGA scaled (gate); always freeze (gate) | KGA constant (gate); tuned margin (gate) |
| EATA, 5 | constant | no | yes | yes | always freeze (gate) | point rule (other rule); KGA constant (gate); KGA scaled (gate); always adapt (other rule) |
| EATA, 5 | scaled | no | constant: no, scaled: yes | no | none | point rule (other rule); always adapt (other rule); always freeze (gate) |
| EATA, 20 | constant | no | constant: equal, scaled: yes | no | always freeze (gate) | KGA scaled (gate) |
| EATA, 20 | scaled | no | constant: no, scaled: yes | no | none | point rule (other rule); KGA constant (other rule); tuned margin (other rule); always adapt (other rule); always freeze (gate) |
| SAR, 1 | either (same decisions) | equal | yes | yes | KGA constant (gate); KGA scaled (gate); always adapt (gate); always freeze (gate) | none |
| SAR, 5 | constant | no | constant: yes, scaled: no | no | point rule (other rule); always adapt (gate) | tuned margin (other rule); always freeze (gate) |
| SAR, 5 | scaled | no | yes | no | point rule (other rule); always adapt (gate) | tuned margin (other rule); always freeze (gate) |
| SAR, 20 | constant | no | constant: yes, scaled: no | no | point rule (other rule); tuned margin (other rule); always adapt (gate) | always freeze (gate) |
| SAR, 20 | scaled | no | constant: yes, scaled: equal | no | point rule (other rule); always adapt (gate) | tuned margin (other rule) |

## Caveats

- **Copies.** 99 of 135 EATA and 91 of 135 SAR cells on ImageNet-C have an exact copy in their stream seed (FINDINGS_s9.md). Holding out a noise type keeps copies of a scored cell out of its fit,
  but copies can sit in both the fitting and the calibration part, and repeated cells count several times in the loss. Copies never cross a block, so only block intervals are given.
  The nine blocks share three fits, which the intervals ignore.
- **Few units.** With six types the bootstrap is too narrow and the t interval rests on normality that cannot be checked (FINDINGS_s10.md).
- **No optimality is tested.** The proposition is about a declared worst-case budget. The conformal radius is a 90% quantile of past residuals, and the average loss on these cells is not a worst case.
  The multiplier is the short form of the rule. The full form, max{radius * (lambda - 1)/(lambda + 1), radius - 1/(2 lambda)}, has a second term that a cap on the residual adds for large budgets.
  **Correction.** On the benefit scale, on which the prediction and the radius of this gate live, the full form of Proposition S11 is max{radius*(w-1)/(w+1), radius - d/w}, where d is the disagreement rate of the cell: the benefit is capped at d, not at 1/2. No stored feature gives d for these cells, so the full form was not evaluated. The comparison reported earlier in this file used radius - 1/(2w), which is the cap of the margin scale and equals the benefit-scale term only when d = 1/2; it shows only that this looser cap never binds here, not that the short and the full form agree. The short form does not depend on the scale and is unaffected (correction after an independent review of the paper's Section S24.4, 27 December 2026).
  A separate check applied it: at lambda = 5 and 20 it gives the same decision as the short form on every cell of all six panels (scikit-learn 1.8.0). The second term can be the larger one only for radii
  above 0.30 (lambda = 5) or 0.2625 (lambda = 20), which occur only on ImageNet-C.
- **Bootstrap seed.** With another bootstrap seed, three "bootstrap only" verdicts change, all on ImageNet-C: EATA, KGA constant minus CW scaled at 20, and SAR, always freeze minus CW constant at 5 and at 20.
  Do not rely on them.
- **Software version.** Under 1.9.0 the direction of every gap is the same, except on ImageNet-C Tent with the scaled radius at 20: there the gate has one false ADAPT, and its
  gaps to both KGA gates and to always freeze go from zero to -0.62. Five verdicts change: EATA, KGA scaled minus CW scaled at 20, and SAR, point rule and always adapt minus CW scaled at 5, go from
  bootstrap only to neither; ImageNet-C Tent, point rule minus CW scaled at 20, from both to bootstrap only (one false ADAPT; loss 2.065 instead of 1.446); ImageNet-C EATA, tuned margin minus CW scaled at 5,
  from neither to bootstrap only.

## Supported

- "In a retrospective comparison on CIFAR-10-C, with the corruption type held out, the cost-weighted gate with the scaled radius had a lower weighted loss than the point rule and than KGA with either radius at
  weights 5 and 20 for all three candidates (0.089, 0.059 and 0.051 points at weight 5), but no t interval over the six types excludes zero for these differences. It was also below the tuned margin, except for SAR
  at weight 5 (0.051 against 0.047). At weight 20 the gain over KGA with the same radius was only 0.003 to 0.032 points."
- "On ImageNet-C it had a higher loss than the point rule for EATA and SAR at both weights. The t intervals over the nine blocks exclude zero for SAR but include it for EATA, and both panels contain exact copies of
  cells. For Tent the result was mixed: it was below the point rule at both weights, but at weight 5 it was above KGA with either radius and above the tuned margin."

## Not supported

- That the cost-weighted gate is better than the point rule, KGA or a tuned margin as an established or general result.
- That the proposition explains or predicts these losses.
- Counting lambda = 1 as evidence for the rule.

## Table S68

`make_tables.py` writes `tables/tab_n21.tex` from the main block: losses with ADAPT and false ADAPT counts at lambda = 5 and 20 for the gate with either radius, the point rule, both KGA gates and the tuned margin, and
the point rule minus the gate with the scaled radius with both kinds of interval. Lambda = 1 has no rows, because the gate is then the point rule. Table S64 (`tables/tab_n17.tex`) does not contain this gate. The
ImageNet-C intervals here resample nine blocks, those of Table S64 three noise types; the caption must say so.
