# Second benchmark, CIFAR-100-C: all tables

**NOT RUN, or not complete and so not analysed: R5, R5p, R2, R5x, R1a, R7, R3, R6, R2p, R7p, R2a, R7a**

### False ADAPT decisions and regret of the gate and of the rules that use the same predictions

"Other rule better" or "no resolved difference" against one of the two tuned margins means: for that candidate the calibrated interval shows no advantage over that tuned margin (PLAN.md, A8).

| Source model | Situation | Candidate | False ADAPT: gate / point rule / margin tuned for regret / margin tuned for few false ADAPT / always adapt | Regret (points), same order | Inclusion (%), lowest type in brackets | Reading against the margin tuned for regret | Reading against the margin tuned for few false ADAPT |
|---|---|---|---:|---:|---:|---|---|
| ResNet-18 | types represented (D1) | Tent | 2 / 82 / 62 / 20 / 2,088 | 0.152 / 0.037 / 0.037 / 0.062 / 2.925 | 90.0 (81.9) | trade-off | other rule better |
|  |  | EATA | 3 / 106 / 117 / 13 / 1,377 | 0.127 / 0.032 / 0.036 / 0.076 / 0.740 | 90.6 (75.9) | no resolved difference | no resolved difference |
|  |  | SAR | 2 / 92 / 90 / 20 / 1,399 | 0.154 / 0.033 / 0.039 / 0.078 / 0.953 | 91.2 (82.5) | trade-off | no resolved difference |
| ResNet-18 | type held out (D3) | Tent | 0 / 108 / 82 / 11 / 2,088 | 0.412 / 0.058 / 0.055 / 0.111 / 2.925 | 89.3 (50.0) | other rule better | other rule better |
|  |  | EATA | 0 / 203 / 244 / 15 / 1,377 | 1.094 / 0.115 / 0.141 / 0.202 / 0.740 | 89.8 (50.0) | other rule better | other rule better |
|  |  | SAR | 0 / 136 / 202 / 13 / 1,399 | 0.961 / 0.063 / 0.065 / 0.149 / 0.953 | 89.1 (50.0) | trade-off | other rule better |

### The eleven results of the earlier replication protocol

H4, H6 and H8 describe weaknesses of the gate; "replicated" there is no success of the method. H1 and H7 are basic checks. There is no overall score. Gaps: other rule minus gate, in percentage points.

|  | Result | Candidate | Source model | Verdict | Under the old limits | Observed |
|---|---|---|---|---|---|---|
| H1 | lower regret than always freeze | Tent | ResNet-18 | replicated on a second benchmark | replicated | gap +9.624, bootstrap [+6.065, +13.195], t [+5.606, +13.643], resolved |
| H1 | lower regret than always freeze | EATA | ResNet-18 | replicated on a second benchmark | replicated | gap +12.661, bootstrap [+8.525, +16.722], t [+7.996, +17.326], resolved |
| H1 | lower regret than always freeze | SAR | ResNet-18 | replicated on a second benchmark | replicated | gap +12.399, bootstrap [+8.371, +16.330], t [+7.856, +16.942], resolved |
| H2 | Tent: lower regret than always adapt | Tent | ResNet-18 | partly replicated on a second benchmark | partly replicated | gap +2.773, bootstrap [+1.726, +3.782], t [+1.601, +3.946], resolved |
| H3 | EATA: lower regret than always adapt, not resolved | EATA | ResNet-18 | partly replicated on a second benchmark | partly replicated | gap +0.613, bootstrap [+0.199, +1.039], t [+0.138, +1.088], resolved |
| H4 | SAR: higher regret than always adapt | SAR | ResNet-18 | not replicated on a second benchmark | not replicated | gap +0.800, bootstrap [+0.354, +1.250], t [+0.288, +1.311], resolved |
| H5 | almost no false ADAPT | Tent | ResNet-18 | replicated on a second benchmark | replicated | 2 false ADAPT of 4,800 cells (0.04%); 2,379 ADAPT; 2,712 cells with B > 0, 2,088 with B <= 0 |
| H5 | almost no false ADAPT | EATA | ResNet-18 | replicated on a second benchmark | replicated | 3 false ADAPT of 4,800 cells (0.06%); 3,063 ADAPT; 3,423 cells with B > 0, 1,377 with B <= 0 |
| H5 | almost no false ADAPT | SAR | ResNet-18 | replicated on a second benchmark | replicated | 2 false ADAPT of 4,800 cells (0.04%); 2,977 ADAPT; 3,401 cells with B > 0, 1,399 with B <= 0 |
| H6 | point rule: lower regret than the gate, many more false ADAPT | Tent | ResNet-18 | replicated on a second benchmark | partly replicated | false ADAPT 82 (1.71%, point rule), 2 (gate); regret 0.037 against 0.152 |
| H6 | point rule: lower regret than the gate, many more false ADAPT | EATA | ResNet-18 | replicated on a second benchmark | replicated | false ADAPT 106 (2.21%, point rule), 3 (gate); regret 0.032 against 0.127 |
| H6 | point rule: lower regret than the gate, many more false ADAPT | SAR | ResNet-18 | partly replicated on a second benchmark | partly replicated | false ADAPT 92 (1.92%, point rule), 2 (gate); regret 0.033 against 0.154 |
| H7 | inclusion near 90% with the types represented | Tent | ResNet-18 | replicated on a second benchmark | replicated | 90.00% |
| H7 | inclusion near 90% with the types represented | EATA | ResNet-18 | replicated on a second benchmark | replicated | 90.58% |
| H7 | inclusion near 90% with the types represented | SAR | ResNet-18 | replicated on a second benchmark | replicated | 91.17% |
| H8 | inclusion clearly below 90% on an unseen type (U1) | Tent | ResNet-18 | replicated on a second benchmark | partly replicated | 74.81% |
| H8 | inclusion clearly below 90% on an unseen type (U1) | EATA | ResNet-18 | replicated on a second benchmark | replicated | 59.52% |
| H8 | inclusion clearly below 90% on an unseen type (U1) | SAR | ResNet-18 | replicated on a second benchmark | replicated | 64.42% |
| H9 | a radius from held-out types raises pooled inclusion without false ADAPT (limit 84%) | Tent | ResNet-18 | replicated on a second benchmark | replicated | 89.31% (U1: 74.81%), 0 false ADAPT, regret 0.412 (always freeze 9.776) |
| H9 | a radius from held-out types raises pooled inclusion without false ADAPT (limit 84%) | EATA | ResNet-18 | replicated on a second benchmark | replicated | 89.75% (U1: 59.52%), 0 false ADAPT, regret 1.094 (always freeze 12.788) |
| H9 | a radius from held-out types raises pooled inclusion without false ADAPT (limit 84%) | SAR | ResNet-18 | replicated on a second benchmark | replicated | 89.15% (U1: 64.42%), 0 false ADAPT, regret 0.961 (always freeze 12.553) |
| H10 | regret under held-out types against always adapt | Tent | ResNet-18 | partly replicated on a second benchmark | partly replicated | gap +2.513, bootstrap [+1.346, +3.631], t [+1.218, +3.808], resolved |
| H10 | regret under held-out types against always adapt | EATA | ResNet-18 | replicated on a second benchmark | replicated | gap -0.355, bootstrap [-1.255, +0.484], t [-1.343, +0.634], not resolved |
| H10 | regret under held-out types against always adapt | SAR | ResNet-18 | partly replicated on a second benchmark | partly replicated | gap -0.008, bootstrap [-0.811, +0.746], t [-0.891, +0.875], not resolved |
| H11 | lower regret than each of the four simple gates | Tent | ResNet-18 | replicated on a second benchmark | replicated | gate 0.152; Confidence 2.565; Entropy 2.606; Drift/KL 9.776; Confidence map 2.860 |
| H11 | lower regret than each of the four simple gates | EATA | ResNet-18 | replicated on a second benchmark | replicated | gate 0.127; Confidence 2.236; Entropy 2.132; Drift/KL 12.788; Confidence map 2.642 |
| H11 | lower regret than each of the four simple gates | SAR | ResNet-18 | replicated on a second benchmark | replicated | gate 0.154; Confidence 2.096; Entropy 2.043; Drift/KL 12.553; Confidence map 2.681 |

### ResNet-18: the gate with the types represented (D1)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved.

| Candidate | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate | 2,379 | 2 | 0.04 | 0.152 |  |  | 1,649 FREEZE, 772 ABSTAIN |
|  | Point rule | 2,725 | 82 | 1.71 | 0.037 | +1.67 [+0.56, +2.98] | -0.114 [-0.197, -0.045] | trade-off |
|  | Always adapt | 4,800 | 2,088 | 43.50 | 2.925 | +43.46 [+29.71, +56.83] | +2.773 [+1.726, +3.782] | gate better |
|  | Always freeze | 0 | 0 | 0.00 | 9.776 | -0.04 [-0.10, +0.00] | +9.624 [+6.065, +13.195] | gate better |
| EATA | Gate | 3,063 | 3 | 0.06 | 0.127 |  |  | 777 FREEZE, 960 ABSTAIN |
|  | Point rule | 3,460 | 106 | 2.21 | 0.032 | +2.15 [+0.31, +4.52]† | -0.095 [-0.231, -0.005]† | no resolved difference |
|  | Always adapt | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  | Always freeze | 0 | 0 | 0.00 | 12.788 | -0.06 [-0.17, +0.00] | +12.661 [+8.525, +16.722] | gate better |
| SAR | Gate | 2,977 | 2 | 0.04 | 0.154 |  |  | 768 FREEZE, 1,055 ABSTAIN |
|  | Point rule | 3,388 | 92 | 1.92 | 0.033 | +1.88 [+0.46, +3.67] | -0.120 [-0.242, -0.038]† | gate better |
|  | Always adapt | 4,800 | 1,399 | 29.15 | 0.953 | +29.10 [+17.73, +40.56] | +0.800 [+0.354, +1.250] | gate better |
|  | Always freeze | 0 | 0 | 0.00 | 12.553 | -0.04 [-0.10, +0.00] | +12.399 [+8.371, +16.330] | gate better |

### ResNet-18: designs with an unseen corruption type

Designs: D1: types represented; D1-group: types represented, whole condition groups; U1: type held out, shared design of the earlier study; D2: type held out, radius from seen types; D3: type held out, radius from held-out types; D3-type: type held out, largest type radius; D-split: disjoint types, pooled residuals; D-split-type: disjoint types, largest type radius; D-family: family held out. D-split: means over the random divisions; no division is shown alone.

| Candidate | Design | Inclusion (%) | Lowest type (%) | Types below 80 / 90% | Radius | ADAPT / FREEZE / ABSTAIN | False ADAPT | False FREEZE | Regret | Always adapt minus gate | Point rule minus gate | Regret, change against D2 | Reading | Always freeze minus gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Tent | D1 | 90.0 | 81.9 (glass blur) | 0 / 6 | 3.11 | 2,379 / 1,649 / 772 | 2 | 3 | 0.152 | +2.773 [+1.726, +3.782] | -0.114 [-0.197, -0.045] |  | restores inclusion | +9.624 [+6.065, +13.195] |
|  | D1-group | 89.9 | 80.0 (frost) | 0 / 5 | 3.35 | 2,362 / 1,609 / 829 | 3 | 2 | 0.169 | +2.756 [+1.703, +3.769] | -0.137 [-0.225, -0.061] |  | restores inclusion | +9.607 [+6.047, +13.180] |
|  | U1 | 74.8 | 47.5 (glass blur) | 8 / 10 | 4.01 | 2,260 / 1,470 / 1,070 | 3 | 3 | 0.281 | +2.644 [+1.496, +3.744] | -0.152 [-0.327, -0.015]† |  | does not restore inclusion | +9.495 [+5.973, +13.054] |
|  | D2 | 73.0 | 44.1 (glass blur) | 9 / 11 | 3.22 | 2,320 / 1,622 / 858 | 3 | 6 | 0.219 | +2.706 [+1.600, +3.768] | -0.168 [-0.350, -0.029]† |  | does not restore inclusion | +9.557 [+6.021, +13.125] |
|  | D3 | 89.3 | 50.0 (contrast) | 4 / 5 | 6.14 | 2,119 / 953 / 1,728 | 0 | 1 | 0.412 | +2.513 [+1.346, +3.631] | -0.354 [-0.614, -0.124] | +0.193 [+0.064, +0.357] | restores pooled inclusion, but not for defocus blur, glass blur, motion blur, contrast | +9.364 [+5.821, +12.948] |
|  | D3-type | 96.7 | 50.9 (contrast) | 1 / 1 | 15.08 | 1,523 / 65 / 3,212 | 0 | 0 | 1.840 | +1.085 [-0.711, +2.761] | -1.782 [-2.929, -0.827] | +1.622 [+0.696, +2.770] | restores pooled inclusion, but not for contrast | +7.936 [+4.287, +11.734] |
|  | D-split | 89.4 | 51.5 (contrast) | 1 / 7 | 8.49 | 1,920.9 / 658.5 / 2,220.6 | 0.1 | 0.1 | 0.883 | +2.042 [+0.757, +3.283] | -0.799 [-1.185, -0.432] | +0.665 [+0.357, +0.998] | restores pooled inclusion, but not for contrast | +8.893 [+5.367, +12.487] |
|  | D-split-type | 96.2 | 57.3 (contrast) | 1 / 1 | 15.36 | 1,342.7 / 170.7 / 3,286.6 | 0 | 0 | 2.843 | +0.082 [-1.919, +2.043] | -2.759 [-3.829, -1.710] | +2.624 [+1.604, +3.673] | restores pooled inclusion, but not for contrast | +6.933 [+3.827, +10.259] |
|  | D-family | 93.8 | 53.1 (contrast) | 2 / 2 | 9.12 | 1,880 / 607 / 2,313 | 0 | 0 | 1.023 | +1.902 [+0.276, +3.383] | -0.962 [-1.935, -0.268]† | +0.804 [+0.203, +1.745]† | restores pooled inclusion, but not for impulse noise, contrast | +8.753 [+5.114, +12.514] |
| EATA | D1 | 90.6 | 75.9 (glass blur) | 1 / 6 | 2.24 | 3,063 / 777 / 960 | 3 | 2 | 0.127 | +0.613 [+0.199, +1.039] | -0.095 [-0.231, -0.005]† |  | restores pooled inclusion, but not for glass blur | +12.661 [+8.525, +16.722] |
|  | D1-group | 89.3 | 75.6 (glass blur) | 2 / 8 | 2.25 | 3,073 / 778 / 949 | 4 | 1 | 0.123 | +0.617 [+0.203, +1.044] | -0.092 [-0.229, -0.005]† |  | restores pooled inclusion, but not for gaussian noise, glass blur | +12.665 [+8.532, +16.726] |
|  | U1 | 59.5 | 15.0 (motion blur) | 11 / 11 | 2.57 | 3,052 / 569 / 1,179 | 17 | 0 | 0.164 | +0.576 [+0.180, +0.973] | -0.063 [-0.233, +0.046] |  | does not restore inclusion | +12.624 [+8.464, +16.709] |
|  | D2 | 58.4 | 7.8 (motion blur) | 11 / 12 | 2.14 | 3,120 / 817 / 863 | 17 | 2 | 0.119 | +0.621 [+0.202, +1.044] | -0.002 [-0.073, +0.076] |  | does not restore inclusion | +12.669 [+8.547, +16.728] |
|  | D3 | 89.8 | 50.0 (contrast) | 3 / 4 | 6.77 | 2,203 / 0 / 2,597 | 0 | 0 | 1.094 | -0.355 [-1.255, +0.484] | -0.980 [-1.665, -0.374] | +0.975 [+0.379, +1.658] | restores pooled inclusion, but not for glass blur, motion blur, contrast | +11.693 [+7.468, +15.841] |
|  | D3-type | 96.7 | 50.0 (contrast) | 1 / 1 | 16.93 | 1,723 / 0 / 3,077 | 0 | 0 | 2.646 | -1.906 [-3.701, -0.339] | -2.531 [-4.110, -1.184] | +2.527 [+1.193, +4.087] | restores pooled inclusion, but not for contrast | +10.142 [+5.604, +14.687] |
|  | D-split | 89.1 | 50.0 (contrast) | 2 / 6 | 10.02 | 2,112.4 / 1.1 / 2,686.6 | 2.2 | 0 | 1.604 | -0.864 [-1.859, +0.043] | -1.474 [-2.243, -0.821] | +1.485 [+0.848, +2.253] | restores pooled inclusion, but not for defocus blur, contrast | +11.184 [+7.044, +15.305] |
|  | D-split-type | 95.9 | 52.3 (contrast) | 1 / 1 | 17.41 | 1,544.6 / 0 / 3,255.4 | 0 | 0 | 4.073 | -3.333 [-4.891, -1.876] | -3.943 [-5.234, -2.735] | +3.954 [+2.757, +5.235] | restores pooled inclusion, but not for contrast | +8.715 [+5.246, +12.265] |
|  | D-family | 93.2 | 50.0 (contrast) | 2 / 2 | 10.12 | 2,068 / 0 / 2,732 | 0 | 0 | 1.409 | -0.669 [-1.695, +0.327] | -1.296 [-2.053, -0.574] | +1.290 [+0.576, +2.041] | restores pooled inclusion, but not for impulse noise, contrast | +11.379 [+7.095, +15.628] |
| SAR | D1 | 91.2 | 82.5 (glass blur) | 0 / 6 | 2.55 | 2,977 / 768 / 1,055 | 2 | 5 | 0.154 | +0.800 [+0.354, +1.250] | -0.120 [-0.242, -0.038]† |  | restores inclusion | +12.399 [+8.371, +16.330] |
|  | D1-group | 89.7 | 78.4 (gaussian noise) | 1 / 6 | 2.53 | 3,005 / 773 / 1,022 | 2 | 3 | 0.141 | +0.812 [+0.368, +1.259] | -0.107 [-0.218, -0.033]† |  | restores pooled inclusion, but not for gaussian noise | +12.411 [+8.388, +16.342] |
|  | U1 | 64.4 | 37.8 (glass blur) | 11 / 11 | 2.97 | 2,890 / 352 / 1,558 | 11 | 3 | 0.277 | +0.676 [+0.143, +1.195] | -0.213 [-0.429, -0.035]† |  | does not restore inclusion | +12.276 [+8.263, +16.220] |
|  | D2 | 64.9 | 26.6 (motion blur) | 10 / 13 | 2.42 | 3,003 / 779 / 1,018 | 5 | 4 | 0.159 | +0.794 [+0.325, +1.261] | -0.092 [-0.197, -0.010]† |  | does not restore inclusion | +12.393 [+8.392, +16.318] |
|  | D3 | 89.1 | 50.0 (contrast) | 3 / 4 | 6.98 | 2,264 / 120 / 2,416 | 0 | 0 | 0.961 | -0.008 [-0.811, +0.746] | -0.898 [-1.454, -0.399] | +0.802 [+0.326, +1.339] | restores pooled inclusion, but not for defocus blur, motion blur, contrast | +11.592 [+7.531, +15.647] |
|  | D3-type | 96.7 | 50.0 (contrast) | 1 / 1 | 17.66 | 1,687 / 3 / 3,110 | 0 | 0 | 2.693 | -1.739 [-3.518, -0.257]† | -2.630 [-4.213, -1.358] | +2.533 [+1.312, +4.034] | restores pooled inclusion, but not for contrast | +9.860 [+5.479, +14.367] |
|  | D-split | 89.0 | 50.7 (contrast) | 2 / 6 | 9.86 | 2,053 / 62.5 / 2,684.5 | 0.1 | 0.1 | 1.667 | -0.714 [-1.694, +0.217] | -1.604 [-2.314, -0.934] | +1.508 [+0.884, +2.179] | restores pooled inclusion, but not for defocus blur, contrast | +10.886 [+6.789, +15.015] |
|  | D-split-type | 95.8 | 53.2 (contrast) | 1 / 1 | 16.40 | 1,464.5 / 12.3 / 3,323.1 | 0 | 0 | 4.139 | -3.186 [-5.008, -1.431] | -4.076 [-5.572, -2.638] | +3.980 [+2.584, +5.431] | restores pooled inclusion, but not for contrast | +8.414 [+4.945, +12.075] |
|  | D-family | 91.9 | 50.9 (contrast) | 2 / 3 | 9.94 | 2,168 / 37 / 2,595 | 0 | 1 | 1.132 | -0.178 [-1.040, +0.642] | -1.066 [-1.677, -0.510] | +0.972 [+0.442, +1.560] | restores pooled inclusion, but not for impulse noise, contrast | +11.421 [+7.346, +15.523] |

### ResNet-18: the gate against simpler rules on the same predictions, types represented (D1)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. A margin tuned with harm weight 5 or 20 is judged on the loss with that weight: the reading of these rows rests on the last column, not on the difference in regret. w*: harm weight above which the gate has the lower loss. The radii of the other types were calibrated on cells that include the scored type, so labels of scored cells enter the median-radius margin indirectly. It is shown only for comparison with the earlier analysis.

| Candidate | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading | Margin, median (points) | Harm weight w* | Loss with the tuned weight: rule / gate, difference |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Tent | Gate | 2,379 | 2 | 0.04 | 0.152 |  |  |  |  |  |  |
|  | point rule | 2,725 | 82 | 1.71 | 0.037 | +1.67 [+0.56, +2.98] | -0.114 [-0.197, -0.045] | trade-off |  | 6.50 [2.71, 21.87] |  |
|  | constant margin, 1 point | 2,617 | 29 | 0.60 | 0.038 | +0.56 [+0.15, +1.06] | -0.113 [-0.192, -0.048] | trade-off |  | 23.24 [9.37, 124.58] |  |
|  | constant margin, 2 points | 2,503 | 9 | 0.19 | 0.076 | +0.15 [+0.00, +0.33] | -0.076 [-0.133, -0.030] | other rule better |  | 77.36 [22.93, never] |  |
|  | constant margin, 5 points | 2,205 | 0 | 0.00 | 0.313 | -0.04 [-0.10, +0.00] | +0.161 [+0.052, +0.294] | gate better |  | never [always, never] |  |
|  | median-radius margin | 2,379 | 2 | 0.04 | 0.149 | +0.00 [+0.00, +0.00] | -0.003 [-0.007, +0.001] | no resolved difference | 3.14 (0 negative, 0 at an end, of 15) | never [always, never] |  |
|  | tuned margin, regret | 2,686 | 62 | 1.29 | 0.037 | +1.25 [+0.42, +2.25] | -0.115 [-0.196, -0.046] | trade-off | 0.50 (6 negative, 0 at an end, of 25) | 9.35 [3.74, 32.80] |  |
|  | tuned margin, regret (check: other types) | 2,695 | 62 | 1.29 | 0.033 | +1.25 [+0.42, +2.23] | -0.118 [-0.199, -0.051] | trade-off | 0.25 (7 negative, 0 at an end, of 75) | 10.14 [4.36, 32.73] |  |
|  | tuned margin, harm weight 5 | 2,623 | 40 | 0.83 | 0.045 | +0.79 [+0.27, +1.40] | -0.107 [-0.184, -0.044] | gate better | 0.75 (0 negative, 0 at an end, of 25) | 13.49 [5.93, 40.51] | 0.079 / 0.152, -0.073 [-0.153, -0.009]† |
|  | tuned margin, harm weight 20 | 2,576 | 30 | 0.62 | 0.058 | +0.58 [+0.17, +1.08] | -0.094 [-0.160, -0.040] | gate better | 1.25 (0 negative, 0 at an end, of 25) | 17.05 [7.63, 65.22] | 0.170 / 0.152, +0.017 [-0.083, +0.118] |
|  | tuned margin, few false ADAPT | 2,551 | 20 | 0.42 | 0.062 | +0.38 [+0.10, +0.75]† | -0.090 [-0.150, -0.039] | other rule better | 1.50 (0 negative, 0 at an end, of 25) | 36.83 [13.57, 275.87] |  |
|  | tuned margin, few false ADAPT (check: other types) | 2,500 | 7 | 0.15 | 0.075 | +0.10 [+0.00, +0.23] | -0.077 [-0.148, -0.026] | other rule better | 2.00 (0 negative, 0 at an end, of 75) | 112.80 [28.21, never] |  |
|  | same number of ADAPT, by the prediction | 2,379 | 3 | 0.06 | 0.150 | +0.02 [+0.00, +0.06] | -0.002 [-0.006, +0.002] | no resolved difference |  |  |  |
| EATA | Gate | 3,063 | 3 | 0.06 | 0.127 |  |  |  |  |  |  |
|  | point rule | 3,460 | 106 | 2.21 | 0.032 | +2.15 [+0.31, +4.52]† | -0.095 [-0.231, -0.005]† | no resolved difference |  | 6.03 [1.34, 43.80] |  |
|  | constant margin, 1 point | 3,276 | 23 | 0.48 | 0.045 | +0.42 [+0.04, +0.88]† | -0.081 [-0.181, -0.013]† | no resolved difference |  | 35.91 [6.70, never] |  |
|  | constant margin, 2 points | 3,113 | 3 | 0.06 | 0.105 | +0.00 [+0.00, +0.00] | -0.021 [-0.041, -0.005] | other rule better |  | never [never, never] |  |
|  | constant margin, 5 points | 2,681 | 0 | 0.00 | 0.396 | -0.06 [-0.17, +0.00] | +0.270 [+0.075, +0.517] | gate better |  | never [always, never] |  |
|  | median-radius margin | 3,075 | 3 | 0.06 | 0.122 | +0.00 [+0.00, +0.00] | -0.005 [-0.014, +0.000] | no resolved difference | 2.21 (0 negative, 0 at an end, of 15) | never [always, never] |  |
|  | tuned margin, regret | 3,464 | 117 | 2.44 | 0.036 | +2.38 [+0.42, +4.83]† | -0.091 [-0.227, -0.001]† | no resolved difference | 0.25 (8 negative, 0 at an end, of 25) | 5.43 [1.11, 29.02] |  |
|  | tuned margin, regret (check: other types) | 3,493 | 188 | 3.92 | 0.075 | +3.85 [+0.67, +7.90]† | -0.052 [-0.157, +0.018] | no resolved difference | 0.75 (26 negative, 0 at an end, of 75) | 2.22 [0.53, 13.31] |  |
|  | tuned margin, harm weight 5 | 3,325 | 40 | 0.83 | 0.038 | +0.77 [+0.06, +1.67]† | -0.089 [-0.205, -0.012]† | no resolved difference | 0.75 (1 negative, 0 at an end, of 25) | 18.61 [3.76, 180.34] | 0.059 / 0.128, -0.069 [-0.185, +0.006] |
|  | tuned margin, harm weight 20 | 3,262 | 25 | 0.52 | 0.053 | +0.46 [+0.04, +1.02]† | -0.074 [-0.160, -0.012]† | no resolved difference | 1.25 (0 negative, 0 at an end, of 25) | 23.06 [5.13, never] | 0.123 / 0.133, -0.010 [-0.112, +0.079] |
|  | tuned margin, few false ADAPT | 3,187 | 13 | 0.27 | 0.076 | +0.21 [+0.00, +0.46] | -0.051 [-0.106, -0.010]† | no resolved difference | 1.50 (0 negative, 0 at an end, of 25) | 52.70 [11.39, never] |  |
|  | tuned margin, few false ADAPT (check: other types) | 2,970 | 0 | 0.00 | 0.189 | -0.06 [-0.17, +0.00] | +0.062 [-0.006, +0.175] | no resolved difference | 2.50 (0 negative, 0 at an end, of 75) | never [always, never] |  |
|  | same number of ADAPT, by the prediction | 3,063 | 2 | 0.04 | 0.127 | -0.02 [-0.06, +0.00] | +0.000 [-0.006, +0.006] | no resolved difference |  |  |  |
| SAR | Gate | 2,977 | 2 | 0.04 | 0.154 |  |  |  |  |  |  |
|  | point rule | 3,388 | 92 | 1.92 | 0.033 | +1.88 [+0.46, +3.67] | -0.120 [-0.242, -0.038]† | gate better |  | 10.34 [4.38, 44.89] |  |
|  | constant margin, 1 point | 3,233 | 26 | 0.54 | 0.047 | +0.50 [+0.10, +1.12]† | -0.106 [-0.203, -0.035] | other rule better |  | 35.00 [13.97, 161.87] |  |
|  | constant margin, 2 points | 3,085 | 4 | 0.08 | 0.098 | +0.04 [+0.00, +0.10] | -0.056 [-0.108, -0.016] | other rule better |  | 192.18 [64.03, never] |  |
|  | constant margin, 5 points | 2,639 | 0 | 0.00 | 0.412 | -0.04 [-0.10, +0.00] | +0.258 [+0.088, +0.466] | gate better |  | never [always, never] |  |
|  | median-radius margin | 2,973 | 2 | 0.04 | 0.155 | +0.00 [+0.00, +0.00] | +0.002 [-0.003, +0.006] | no resolved difference | 2.57 (0 negative, 0 at an end, of 15) | always [always, 23.00] |  |
|  | tuned margin, regret | 3,372 | 90 | 1.88 | 0.039 | +1.83 [+0.42, +3.58] | -0.115 [-0.227, -0.037] | trade-off | 0.00 (9 negative, 0 at an end, of 25) | 9.63 [3.98, 43.83] |  |
|  | tuned margin, regret (check: other types) | 3,471 | 151 | 3.15 | 0.043 | +3.10 [+0.79, +5.88] | -0.110 [-0.232, -0.032]† | gate better | -0.25 (41 negative, 0 at an end, of 75) | 5.16 [2.30, 20.85] |  |
|  | tuned margin, harm weight 5 | 3,268 | 39 | 0.81 | 0.042 | +0.77 [+0.17, +1.58]† | -0.112 [-0.217, -0.036] | no resolved difference | 1.00 (0 negative, 0 at an end, of 25) | 25.06 [9.79, 125.43] | 0.061 / 0.154, -0.093 [-0.198, -0.023]† |
|  | tuned margin, harm weight 20 | 3,224 | 27 | 0.56 | 0.051 | +0.52 [+0.12, +1.08]† | -0.102 [-0.200, -0.033] | no resolved difference | 1.00 (0 negative, 0 at an end, of 25) | 35.92 [14.29, 141.41] | 0.111 / 0.158, -0.047 [-0.151, +0.024] |
|  | tuned margin, few false ADAPT | 3,164 | 20 | 0.42 | 0.078 | +0.38 [+0.10, +0.75]† | -0.076 [-0.153, -0.021]† | no resolved difference | 1.00 (0 negative, 0 at an end, of 25) | 38.21 [12.61, 149.57] |  |
|  | tuned margin, few false ADAPT (check: other types) | 3,086 | 4 | 0.08 | 0.099 | +0.04 [+0.00, +0.10] | -0.055 [-0.126, -0.007]† | no resolved difference | 2.25 (0 negative, 0 at an end, of 75) | 188.96 [44.61, never] |  |
|  | same number of ADAPT, by the prediction | 2,977 | 2 | 0.04 | 0.153 | +0.00 [-0.06, +0.06] | -0.001 [-0.005, +0.003] | no resolved difference |  |  |  |

### ResNet-18: the gate against simpler rules on the same predictions, type held out (D3)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. A margin tuned with harm weight 5 or 20 is judged on the loss with that weight: the reading of these rows rests on the last column, not on the difference in regret. w*: harm weight above which the gate has the lower loss. The radii of the other types were calibrated on cells that include the scored type, so labels of scored cells enter the median-radius margin indirectly. It is shown only for comparison with the earlier analysis.

| Candidate | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading | Margin, median (points) | Harm weight w* | Loss with the tuned weight: rule / gate, difference |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Tent | Gate | 2,119 | 0 | 0.00 | 0.412 |  |  |  |  |  |  |
|  | point rule | 2,732 | 108 | 2.25 | 0.058 | +2.25 [+0.54, +4.50]† | -0.354 [-0.614, -0.124] | other rule better |  | 12.37 [3.75, 75.70] |  |
|  | constant margin, 1 point | 2,592 | 41 | 0.85 | 0.069 | +0.85 [+0.19, +1.69] | -0.343 [-0.582, -0.136] | trade-off |  | 50.92 [15.85, 348.78] |  |
|  | constant margin, 2 points | 2,452 | 11 | 0.23 | 0.122 | +0.23 [+0.04, +0.48]† | -0.290 [-0.511, -0.108] | other rule better |  | 185.48 [50.16, 18622.50] |  |
|  | constant margin, 5 points | 2,183 | 0 | 0.00 | 0.338 | +0.00 [+0.00, +0.00] | -0.073 [-0.155, -0.020]† | no resolved difference |  | never [never, never] |  |
|  | median-radius margin | 2,120 | 0 | 0.00 | 0.410 | +0.00 [+0.00, +0.00] | -0.001 [-0.026, +0.022] | no resolved difference | 6.25 (0 negative, 0 at an end, of 15) | never [always, never] |  |
|  | tuned margin, regret | 2,691 | 82 | 1.71 | 0.055 | +1.71 [+0.25, +3.50]† | -0.356 [-0.613, -0.132] | other rule better | 0.25 (7 negative, 0 at an end, of 75) | 18.51 [5.32, 325.25] |  |
|  | tuned margin, harm weight 5 | 2,569 | 35 | 0.73 | 0.073 | +0.73 [+0.15, +1.50]† | -0.339 [-0.580, -0.131] | other rule better | 1.25 (0 negative, 0 at an end, of 75) | 47.45 [12.70, 1090.15] | 0.102 / 0.412, -0.310 [-0.561, -0.092] |
|  | tuned margin, harm weight 20 | 2,498 | 21 | 0.44 | 0.096 | +0.44 [+0.10, +0.83] | -0.316 [-0.549, -0.121] | trade-off | 1.75 (0 negative, 0 at an end, of 75) | 119.54 [32.83, 2403.38] | 0.146 / 0.412, -0.265 [-0.514, -0.053] |
|  | tuned margin, few false ADAPT | 2,458 | 11 | 0.23 | 0.111 | +0.23 [+0.00, +0.54] | -0.301 [-0.526, -0.112] | other rule better | 2.00 (0 negative, 0 at an end, of 75) | 153.80 [37.18, never] |  |
|  | same number of ADAPT, by the prediction | 2,119 | 0 | 0.00 | 0.412 | +0.00 [+0.00, +0.00] | +0.000 [-0.019, +0.017] | no resolved difference |  |  |  |
| EATA | Gate | 2,203 | 0 | 0.00 | 1.094 |  |  |  |  |  |  |
|  | point rule | 3,449 | 203 | 4.23 | 0.115 | +4.23 [+0.33, +10.17]† | -0.980 [-1.665, -0.374] | other rule better |  | 22.22 [6.01, 398.93] |  |
|  | constant margin, 1 point | 3,282 | 84 | 1.75 | 0.099 | +1.75 [+0.00, +4.60] | -0.996 [-1.682, -0.392] | other rule better |  | 57.99 [14.88, never] |  |
|  | constant margin, 2 points | 3,151 | 21 | 0.44 | 0.109 | +0.44 [+0.00, +1.29] | -0.986 [-1.668, -0.386] | other rule better |  | 478.96 [108.08, never] |  |
|  | constant margin, 5 points | 2,571 | 0 | 0.00 | 0.574 | +0.00 [+0.00, +0.00] | -0.521 [-1.011, -0.123] | other rule better |  | never [never, never] |  |
|  | median-radius margin | 2,212 | 0 | 0.00 | 1.079 | +0.00 [+0.00, +0.00] | -0.015 [-0.040, +0.000] | no resolved difference | 6.98 (0 negative, 0 at an end, of 15) | never [always, never] |  |
|  | tuned margin, regret | 3,470 | 244 | 5.08 | 0.141 | +5.08 [+0.73, +11.23]† | -0.954 [-1.644, -0.347] | other rule better | 0.75 (26 negative, 0 at an end, of 75) | 16.07 [4.73, 161.73] |  |
|  | tuned margin, harm weight 5 | 3,139 | 15 | 0.31 | 0.108 | +0.31 [+0.00, +0.92] | -0.987 [-1.669, -0.387] | other rule better | 1.75 (0 negative, 0 at an end, of 75) | 817.46 [185.26, never] | 0.113 / 1.094, -0.982 [-1.665, -0.384] |
|  | tuned margin, harm weight 20 | 3,099 | 15 | 0.31 | 0.129 | +0.31 [+0.00, +0.92] | -0.965 [-1.648, -0.370] | other rule better | 2.00 (0 negative, 0 at an end, of 75) | 799.83 [180.43, never] | 0.152 / 1.094, -0.942 [-1.627, -0.345] |
|  | tuned margin, few false ADAPT | 3,004 | 15 | 0.31 | 0.202 | +0.31 [+0.00, +0.94] | -0.892 [-1.567, -0.319] | other rule better | 2.50 (0 negative, 0 at an end, of 75) | 649.92 [138.35, never] |  |
|  | same number of ADAPT, by the prediction | 2,203 | 0 | 0.00 | 1.094 | +0.00 [+0.00, +0.00] | -0.000 [-0.010, +0.009] | no resolved difference |  |  |  |
| SAR | Gate | 2,264 | 0 | 0.00 | 0.961 |  |  |  |  |  |  |
|  | point rule | 3,399 | 136 | 2.83 | 0.063 | +2.83 [+0.40, +6.27]† | -0.898 [-1.454, -0.399] | other rule better |  | 39.26 [12.65, 350.18] |  |
|  | constant margin, 1 point | 3,187 | 45 | 0.94 | 0.095 | +0.94 [+0.10, +2.33]† | -0.866 [-1.421, -0.370] | other rule better |  | 133.83 [37.15, 1610.30] |  |
|  | constant margin, 2 points | 3,047 | 13 | 0.27 | 0.146 | +0.27 [+0.00, +0.71] | -0.815 [-1.355, -0.337] | other rule better |  | 522.62 [137.87, never] |  |
|  | constant margin, 5 points | 2,599 | 2 | 0.04 | 0.513 | +0.04 [+0.00, +0.12] | -0.448 [-0.821, -0.143] | other rule better |  | 1162.24 [238.08, never] |  |
|  | median-radius margin | 2,282 | 0 | 0.00 | 0.937 | +0.00 [+0.00, +0.00] | -0.023 [-0.056, +0.004] | no resolved difference | 7.09 (0 negative, 0 at an end, of 15) | never [always, never] |  |
|  | tuned margin, regret | 3,514 | 202 | 4.21 | 0.065 | +4.21 [+0.90, +8.25] | -0.896 [-1.452, -0.398] | trade-off | -0.25 (41 negative, 0 at an end, of 75) | 22.66 [8.44, 116.69] |  |
|  | tuned margin, harm weight 5 | 3,200 | 49 | 1.02 | 0.087 | +1.02 [+0.12, +2.58]† | -0.874 [-1.423, -0.382] | other rule better | 1.25 (1 negative, 0 at an end, of 75) | 121.58 [34.02, 1454.25] | 0.116 / 0.961, -0.845 [-1.399, -0.352] |
|  | tuned margin, harm weight 20 | 3,063 | 14 | 0.29 | 0.135 | +0.29 [+0.00, +0.77] | -0.825 [-1.366, -0.348] | other rule better | 2.00 (0 negative, 0 at an end, of 75) | 413.74 [108.43, never] | 0.173 / 0.961, -0.787 [-1.334, -0.308] |
|  | tuned margin, few false ADAPT | 3,035 | 13 | 0.27 | 0.149 | +0.27 [+0.00, +0.77] | -0.812 [-1.349, -0.336] | other rule better | 2.25 (0 negative, 0 at an end, of 75) | 417.63 [106.28, never] |  |
|  | same number of ADAPT, by the prediction | 2,264 | 0 | 0.00 | 0.965 | +0.00 [+0.00, +0.00] | +0.004 [-0.014, +0.023] | no resolved difference |  |  |  |

### ResNet-18: published methods against the gate, unseen type (threshold or forest from the other types; gate D3)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. Main comparison for unseen types. Thresholds and forests of the published scores use the other 14 types of all stream seeds together; the gate uses one stream seed. All published methods are our implementations. TTA/ALine-style: the formula is published, and an early version of the second paper reports the sign of the estimated gain; the calibrated thresholds are ours. The score of one cell uses 31 other adapted models. MORPHEUS-style: the paper gives no feature formulas, and its algorithm has no candidate that keeps the frozen model; we add one.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D3 |  | 2,119 | 0 | 0.00 | 0.412 |  |  |  |
|  | Point rule |  | 2,732 | 108 | 2.25 | 0.058 | +2.25 [+0.54, +4.50]† | -0.354 [-0.614, -0.124] | other rule better |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 993 | 1 | 0.02 | 5.388 | +0.02 [+0.00, +0.06] | +4.977 [+2.362, +7.937] | gate better |
|  |  | cal-regret (a) | 4,240 | 2,062 | 42.96 | 5.302 | +42.96 [+28.90, +56.71] | +4.890 [+3.035, +6.929] | gate better |
|  |  | cal-few (a) | 1,150 | 15 | 0.31 | 5.029 | +0.31 [+0.06, +0.60] | +4.618 [+2.082, +7.494] | gate better |
|  |  | cal-10% (a) | 1,836 | 203 | 4.23 | 3.913 | +4.23 [+2.17, +6.44] | +3.501 [+1.195, +6.160] | gate better |
|  |  | ranking cut (a) | 2,119 | 353 | 7.35 | 3.640 | +7.35 [+4.44, +10.35] | +3.229 [+1.048, +5.800] | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 2,819 | 471 | 9.81 | 1.114 | +9.81 [+2.40, +19.48] | +0.702 [+0.162, +1.301] | gate better |
|  |  | cal-regret (a) | 3,332 | 778 | 16.21 | 0.943 | +16.21 [+6.42, +27.81] | +0.531 [+0.029, +1.112]† | gate better |
|  |  | cal-few (a) | 266 | 28 | 0.58 | 8.784 | +0.58 [+0.00, +1.73] | +8.372 [+5.142, +11.816] | gate better |
|  |  | cal-10% (a) | 1,116 | 324 | 6.75 | 7.109 | +6.75 [+0.00, +15.60] | +6.698 [+3.670, +10.081] | gate better |
|  |  | ranking cut (a) | 2,119 | 307 | 6.40 | 2.770 | +6.40 [+1.17, +12.58]† | +2.359 [+0.916, +4.143] | gate better |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 2,856 | 256 | 5.33 | 0.215 | +5.33 [+1.21, +11.60]† | -0.197 [-0.492, +0.093] | no resolved difference |
|  |  | cal-regret (a) | 2,810 | 241 | 5.02 | 0.247 | +5.02 [+0.94, +11.52]† | -0.165 [-0.480, +0.152] | no resolved difference |
|  |  | cal-few (a) | 2,012 | 23 | 0.48 | 0.727 | +0.48 [+0.00, +1.42] | +0.316 [+0.082, +0.627] | gate better |
|  |  | cal-10% (a) | 2,915 | 299 | 6.23 | 0.232 | +6.23 [+1.35, +13.42]† | -0.180 [-0.488, +0.143] | no resolved difference |
|  |  | ranking cut (a) | 2,119 | 22 | 0.46 | 0.607 | +0.46 [+0.02, +1.27]† | +0.195 [-0.063, +0.591] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 2,650 | 161 | 3.35 | 0.246 | +3.35 [+0.44, +7.44]† | -0.165 [-0.380, +0.028] | no resolved difference |
|  |  | cal-regret (a) | 2,755 | 224 | 4.67 | 0.270 | +4.67 [+0.94, +9.25]† | -0.142 [-0.386, +0.079] | no resolved difference |
|  |  | cal-few (a) | 2,068 | 43 | 0.90 | 0.697 | +0.90 [+0.00, +2.67] | +0.285 [+0.062, +0.587]† | no resolved difference |
|  |  | cal-10% (a) | 2,870 | 289 | 6.02 | 0.260 | +6.02 [+1.42, +12.44]† | -0.152 [-0.436, +0.141] | no resolved difference |
|  |  | ranking cut (a) | 2,119 | 33 | 0.69 | 0.610 | +0.69 [+0.00, +1.92] | +0.199 [-0.011, +0.488] | no resolved difference |
|  | POEM-monitor-style | native | 1,953 | 482 | 10.04 | 4.620 | +10.04 [+5.88, +14.94] | +4.209 [+2.807, +5.738] | gate better |
|  |  | cal-regret (a) | 3,488 | 1,034 | 21.54 | 1.898 | +21.54 [+13.12, +31.27] | +1.486 [+0.927, +2.033] | gate better |
|  |  | cal-few (a) | 138 | 19 | 0.40 | 9.271 | +0.40 [+0.06, +0.94]† | +8.860 [+5.514, +12.309] | gate better |
|  |  | cal-10% (a) | 218 | 57 | 1.19 | 9.268 | +1.19 [+0.12, +2.56]† | +8.856 [+5.538, +12.296] | gate better |
|  |  | ranking cut (a) | 2,119 | 527 | 10.98 | 4.203 | +10.98 [+6.42, +16.31] | +3.792 [+2.507, +5.202] | gate better |
|  | Average confidence | native | 3,695 | 1,244 | 25.92 | 2.552 | +25.92 [+15.29, +37.73] | +2.140 [+0.697, +3.955] | gate better |
|  |  | cal-regret (a) | 2,811 | 474 | 9.88 | 2.038 | +9.88 [+4.79, +16.06] | +1.627 [+0.002, +3.867]† | gate better |
|  |  | cal-few (a) | 1,317 | 18 | 0.38 | 3.628 | +0.38 [+0.04, +0.85]† | +3.216 [+0.751, +6.210] | gate better |
|  |  | cal-10% (a) | 2,395 | 291 | 6.06 | 2.168 | +6.06 [+1.52, +12.00] | +1.756 [+0.030, +4.011]† | gate better |
|  |  | ranking cut (a) | 2,119 | 164 | 3.42 | 2.273 | +3.42 [+0.88, +6.81] | +1.861 [+0.034, +4.172]† | gate better |
|  | Difference of confidences | native | 2,225 | 123 | 2.56 | 2.169 | +2.56 [+0.46, +5.42]† | +1.757 [-0.150, +4.248] | no resolved difference |
|  |  | cal-regret (a) | 2,723 | 432 | 9.00 | 2.019 | +9.00 [+3.06, +16.77] | +1.607 [-0.089, +3.890] | gate better |
|  |  | cal-few (a) | 1,664 | 31 | 0.65 | 3.011 | +0.65 [+0.00, +1.75] | +2.599 [+0.431, +5.235]† | no resolved difference |
|  |  | cal-10% (a) | 2,516 | 294 | 6.12 | 2.071 | +6.12 [+1.71, +12.08] | +1.660 [-0.136, +4.079] | gate better |
|  |  | ranking cut (a) | 2,119 | 90 | 1.88 | 2.265 | +1.88 [+0.27, +4.19]† | +1.853 [-0.106, +4.373] | no resolved difference |
|  | ATC, confidence, fitted temperature | native | 2,727 | 395 | 8.23 | 2.012 | +8.23 [+3.65, +13.75] | +1.600 [-0.161, +4.076] | gate better |
|  |  | cal-regret (a) | 2,615 | 363 | 7.56 | 2.157 | +7.56 [+2.88, +13.44] | +1.745 [-0.075, +4.184] | gate better |
|  |  | cal-few (a) | 1,763 | 22 | 0.46 | 2.665 | +0.46 [+0.00, +1.21] | +2.253 [+0.075, +4.900]† | no resolved difference |
|  |  | cal-10% (a) | 2,557 | 295 | 6.15 | 2.058 | +6.15 [+2.10, +11.31] | +1.646 [-0.156, +4.119] | gate better |
|  |  | ranking cut (a) | 2,119 | 73 | 1.52 | 2.201 | +1.52 [+0.31, +3.17]† | +1.790 [-0.163, +4.296] | no resolved difference |
|  | ATC, entropy, fitted temperature | native | 2,805 | 453 | 9.44 | 1.992 | +9.44 [+4.40, +15.40] | +1.580 [-0.135, +3.997] | gate better |
|  |  | cal-regret (a) | 2,805 | 512 | 10.67 | 2.199 | +10.67 [+4.54, +18.44] | +1.787 [+0.007, +4.212]† | gate better |
|  |  | cal-few (a) | 1,761 | 27 | 0.56 | 2.685 | +0.56 [+0.00, +1.65] | +2.273 [+0.091, +4.930]† | no resolved difference |
|  |  | cal-10% (a) | 2,569 | 302 | 6.29 | 2.046 | +6.29 [+2.08, +11.73] | +1.634 [-0.157, +4.120] | gate better |
|  |  | ranking cut (a) | 2,119 | 83 | 1.73 | 2.179 | +1.73 [+0.31, +3.65]† | +1.768 [-0.152, +4.282] | no resolved difference |
|  | COT, fitted temperature | native | 2,902 | 205 | 4.27 | 0.071 | +4.27 [+1.46, +7.71] | -0.341 [-0.603, -0.106] | trade-off |
|  |  | cal-regret (a) | 2,747 | 115 | 2.40 | 0.060 | +2.40 [+0.42, +5.12]† | -0.351 [-0.609, -0.122] | other rule better |
|  |  | cal-few (a) | 2,499 | 36 | 0.75 | 0.110 | +0.75 [+0.00, +2.19] | -0.302 [-0.554, -0.083] | other rule better |
|  |  | cal-10% (a) | 3,048 | 342 | 7.12 | 0.138 | +7.12 [+2.69, +12.44] | -0.274 [-0.549, -0.019]† | gate better |
|  |  | ranking cut (a) | 2,119 | 0 | 0.00 | 0.417 | +0.00 [+0.00, +0.00] | +0.005 [-0.181, +0.198] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | native | 3,499 | 787 | 16.40 | 0.519 | +16.40 [+9.65, +24.17] | +0.107 [-0.198, +0.436] | gate better |
|  |  | cal-regret (a) | 2,703 | 168 | 3.50 | 0.160 | +3.50 [+0.85, +6.94] | -0.252 [-0.474, -0.064] | trade-off |
|  |  | cal-few (a) | 2,386 | 29 | 0.60 | 0.201 | +0.60 [+0.00, +1.65] | -0.211 [-0.383, -0.070] | other rule better |
|  |  | cal-10% (a) | 3,024 | 332 | 6.92 | 0.177 | +6.92 [+2.65, +12.23] | -0.235 [-0.489, +0.004] | gate better |
|  |  | ranking cut (a) | 2,119 | 0 | 0.00 | 0.426 | +0.00 [+0.00, +0.00] | +0.015 [-0.049, +0.083] | no resolved difference |
| EATA | Gate, D3 |  | 2,203 | 0 | 0.00 | 1.094 |  |  |  |
|  | Point rule |  | 3,449 | 203 | 4.23 | 0.115 | +4.23 [+0.33, +10.17]† | -0.980 [-1.665, -0.374] | other rule better |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 2,262 | 58 | 1.21 | 3.909 | +1.21 [+0.48, +2.15] | +2.815 [+0.166, +5.998]† | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 1,906 | 16 | 0.33 | 4.635 | +0.33 [+0.06, +0.67]† | +3.540 [+0.724, +6.964]† | no resolved difference |
|  |  | cal-10% (a) | 2,932 | 318 | 6.62 | 3.190 | +6.62 [+3.15, +10.62] | +2.096 [-0.391, +5.095] | gate better |
|  |  | ranking cut (a) | 2,203 | 50 | 1.04 | 4.019 | +1.04 [+0.42, +1.85] | +2.924 [+0.253, +6.149]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 3,468 | 380 | 7.92 | 0.395 | +7.92 [+1.46, +16.33]† | -0.699 [-1.306, -0.194] | other rule better |
|  |  | cal-regret (a) | 3,904 | 667 | 13.90 | 0.442 | +13.90 [+4.48, +24.38] | -0.653 [-1.277, -0.133] | trade-off |
|  |  | cal-few (a) | 1,513 | 147 | 3.06 | 7.294 | +3.06 [+0.00, +9.17] | +6.200 [+2.558, +10.198] | gate better |
|  |  | cal-10% (a) | 3,424 | 350 | 7.29 | 0.413 | +7.29 [+0.67, +16.12]† | -0.681 [-1.269, -0.189] | other rule better |
|  |  | ranking cut (a) | 2,203 | 20 | 0.42 | 3.300 | +0.42 [+0.00, +1.21] | +2.205 [+0.197, +4.553]† | no resolved difference |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 3,567 | 272 | 5.67 | 0.121 | +5.67 [+0.62, +12.10]† | -0.973 [-1.668, -0.355] | other rule better |
|  |  | cal-regret (a) | 3,514 | 264 | 5.50 | 0.167 | +5.50 [+0.12, +12.02]† | -0.928 [-1.607, -0.329] | other rule better |
|  |  | cal-few (a) | 2,642 | 91 | 1.90 | 0.800 | +1.90 [+0.00, +5.67] | -0.294 [-0.805, +0.174] | no resolved difference |
|  |  | cal-10% (a) | 3,731 | 388 | 8.08 | 0.148 | +8.08 [+1.27, +16.71]† | -0.946 [-1.652, -0.316] | other rule better |
|  |  | ranking cut (a) | 2,203 | 1 | 0.02 | 1.189 | +0.02 [+0.00, +0.06] | +0.095 [-0.050, +0.272] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 3,498 | 281 | 5.85 | 0.219 | +5.85 [+0.52, +13.29]† | -0.876 [-1.496, -0.322] | other rule better |
|  |  | cal-regret (a) | 3,583 | 342 | 7.12 | 0.220 | +7.12 [+1.08, +15.33]† | -0.874 [-1.503, -0.308] | other rule better |
|  |  | cal-few (a) | 2,463 | 26 | 0.54 | 0.982 | +0.54 [+0.00, +1.60] | -0.112 [-0.446, +0.299] | no resolved difference |
|  |  | cal-10% (a) | 3,644 | 343 | 7.15 | 0.193 | +7.15 [+1.00, +15.54]† | -0.901 [-1.531, -0.336] | other rule better |
|  |  | ranking cut (a) | 2,203 | 4 | 0.08 | 1.235 | +0.08 [+0.00, +0.23] | +0.141 [-0.109, +0.492] | no resolved difference |
|  | POEM-monitor-style | native | 1,953 | 252 | 5.25 | 5.845 | +5.25 [+2.60, +8.25] | +4.751 [+2.809, +6.783] | gate better |
|  |  | cal-regret (a) | 4,556 | 1,189 | 24.77 | 0.717 | +24.77 [+14.06, +34.77] | -0.377 [-1.227, +0.404] | gate better |
|  |  | cal-few (a) | 365 | 16 | 0.33 | 11.149 | +0.33 [+0.02, +0.90]† | +10.055 [+6.374, +13.771] | gate better |
|  |  | cal-10% (a) | 916 | 127 | 2.65 | 9.850 | +2.65 [+0.71, +5.90]† | +8.755 [+5.501, +11.969] | gate better |
|  |  | ranking cut (a) | 2,203 | 281 | 5.85 | 4.913 | +5.85 [+2.98, +9.04] | +3.818 [+2.040, +5.679] | gate better |
|  | Average confidence | native | 3,960 | 842 | 17.54 | 2.228 | +17.54 [+8.12, +27.81] | +1.133 [-0.897, +3.824] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 2,750 | 28 | 0.58 | 2.283 | +0.58 [+0.00, +1.75] | +1.189 [-0.965, +4.034] | no resolved difference |
|  |  | cal-10% (a) | 3,511 | 415 | 8.65 | 2.101 | +8.65 [+1.92, +16.81] | +1.006 [-1.128, +3.851] | gate better |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 3.057 | +0.00 [+0.00, +0.00] | +1.962 [-0.414, +4.902] | no resolved difference |
|  | Difference of confidences | native | 3,213 | 166 | 3.46 | 2.040 | +3.46 [+0.48, +7.42]† | +0.946 [-1.197, +3.805] | no resolved difference |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 2,813 | 36 | 0.75 | 2.185 | +0.75 [+0.00, +2.25] | +1.090 [-1.048, +3.936] | no resolved difference |
|  |  | cal-10% (a) | 3,513 | 419 | 8.73 | 2.101 | +8.73 [+1.90, +17.04] | +1.006 [-1.124, +3.852] | gate better |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 3.052 | +0.00 [+0.00, +0.00] | +1.957 [-0.407, +4.888] | no resolved difference |
|  | ATC, confidence, fitted temperature | native | 3,526 | 428 | 8.92 | 2.104 | +8.92 [+2.33, +16.69] | +1.010 [-1.120, +3.857] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 2,805 | 23 | 0.48 | 2.225 | +0.48 [+0.00, +1.40] | +1.131 [-1.018, +3.976] | no resolved difference |
|  |  | cal-10% (a) | 3,502 | 411 | 8.56 | 2.099 | +8.56 [+2.04, +16.42] | +1.005 [-1.127, +3.852] | gate better |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 3.077 | +0.00 [+0.00, +0.00] | +1.982 [-0.423, +4.945] | no resolved difference |
|  | ATC, entropy, fitted temperature | native | 3,537 | 438 | 9.12 | 2.110 | +9.12 [+2.27, +17.38] | +1.015 [-1.114, +3.859] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 2,726 | 18 | 0.38 | 2.280 | +0.38 [+0.00, +1.10] | +1.186 [-0.955, +4.025] | no resolved difference |
|  |  | cal-10% (a) | 3,530 | 435 | 9.06 | 2.113 | +9.06 [+2.15, +17.69] | +1.019 [-1.113, +3.861] | gate better |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 3.069 | +0.00 [+0.00, +0.00] | +1.975 [-0.431, +4.947] | no resolved difference |
|  | COT, fitted temperature | native | 3,861 | 440 | 9.17 | 0.106 | +9.17 [+2.19, +17.56] | -0.988 [-1.665, -0.383] | trade-off |
|  |  | cal-regret (a) | 3,428 | 100 | 2.08 | 0.038 | +2.08 [+0.08, +4.98]† | -1.056 [-1.725, -0.455] | other rule better |
|  |  | cal-few (a) | 3,087 | 18 | 0.38 | 0.139 | +0.38 [+0.00, +1.12] | -0.955 [-1.638, -0.362] | other rule better |
|  |  | cal-10% (a) | 3,896 | 475 | 9.90 | 0.122 | +9.90 [+2.31, +19.00] | -0.972 [-1.653, -0.366] | trade-off |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 1.093 | +0.00 [+0.00, +0.00] | -0.002 [-0.078, +0.064] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | native | 4,151 | 728 | 15.17 | 0.255 | +15.17 [+6.12, +25.29] | -0.840 [-1.560, -0.206] | trade-off |
|  |  | cal-regret (a) | 3,417 | 129 | 2.69 | 0.063 | +2.69 [+0.19, +6.88]† | -1.032 [-1.705, -0.433] | other rule better |
|  |  | cal-few (a) | 2,835 | 52 | 1.08 | 0.456 | +1.08 [+0.00, +3.25] | -0.639 [-1.243, -0.146] | other rule better |
|  |  | cal-10% (a) | 3,885 | 466 | 9.71 | 0.122 | +9.71 [+2.21, +18.67] | -0.973 [-1.654, -0.368] | trade-off |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 1.105 | +0.00 [+0.00, +0.00] | +0.010 [-0.078, +0.096] | no resolved difference |
| SAR | Gate, D3 |  | 2,264 | 0 | 0.00 | 0.961 |  |  |  |
|  | Point rule |  | 3,399 | 136 | 2.83 | 0.063 | +2.83 [+0.40, +6.27]† | -0.898 [-1.454, -0.399] | other rule better |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 2,201 | 63 | 1.31 | 4.023 | +1.31 [+0.60, +2.19] | +3.062 [+0.499, +6.060]† | gate better |
|  |  | cal-regret (a) | 4,792 | 1,399 | 29.15 | 0.986 | +29.15 [+17.75, +40.60] | +0.025 [-0.781, +0.779] | gate better |
|  |  | cal-few (a) | 1,833 | 16 | 0.33 | 4.725 | +0.33 [+0.12, +0.65] | +3.765 [+1.092, +6.858] | gate better |
|  |  | cal-10% (a) | 2,856 | 309 | 6.44 | 3.389 | +6.44 [+3.52, +9.54] | +2.428 [+0.024, +5.273]† | gate better |
|  |  | ranking cut (a) | 2,264 | 75 | 1.56 | 3.908 | +1.56 [+0.71, +2.65] | +2.947 [+0.389, +5.929]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 3,442 | 435 | 9.06 | 0.593 | +9.06 [+2.85, +17.02] | -0.368 [-0.821, +0.014] | gate better |
|  |  | cal-regret (a) | 3,878 | 632 | 13.17 | 0.502 | +13.17 [+5.12, +22.48] | -0.458 [-0.963, -0.009]† | gate better |
|  |  | cal-few (a) | 715 | 19 | 0.40 | 9.448 | +0.40 [+0.00, +0.98] | +8.488 [+4.616, +12.655] | gate better |
|  |  | cal-10% (a) | 3,293 | 361 | 7.52 | 0.631 | +7.52 [+1.60, +15.69]† | -0.330 [-0.735, +0.023] | no resolved difference |
|  |  | ranking cut (a) | 2,264 | 80 | 1.67 | 3.032 | +1.67 [+0.27, +3.50]† | +2.071 [+0.323, +4.154]† | no resolved difference |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 3,526 | 334 | 6.96 | 0.276 | +6.96 [+2.42, +12.90] | -0.685 [-1.159, -0.254] | trade-off |
|  |  | cal-regret (a) | 3,544 | 352 | 7.33 | 0.300 | +7.33 [+2.40, +13.56] | -0.661 [-1.131, -0.228] | trade-off |
|  |  | cal-few (a) | 2,348 | 45 | 0.94 | 1.099 | +0.94 [+0.00, +2.71] | +0.138 [-0.125, +0.515] | no resolved difference |
|  |  | cal-10% (a) | 3,650 | 409 | 8.52 | 0.287 | +8.52 [+2.98, +15.31] | -0.674 [-1.164, -0.225] | trade-off |
|  |  | ranking cut (a) | 2,264 | 13 | 0.27 | 1.134 | +0.27 [+0.04, +0.62]† | +0.174 [-0.035, +0.426] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 3,411 | 290 | 6.04 | 0.371 | +6.04 [+1.94, +11.44] | -0.589 [-1.033, -0.190] | trade-off |
|  |  | cal-regret (a) | 3,665 | 462 | 9.62 | 0.424 | +9.62 [+3.52, +16.92] | -0.537 [-1.002, -0.111] | trade-off |
|  |  | cal-few (a) | 2,255 | 38 | 0.79 | 1.257 | +0.79 [+0.00, +2.33] | +0.296 [-0.027, +0.742] | no resolved difference |
|  |  | cal-10% (a) | 3,567 | 400 | 8.33 | 0.413 | +8.33 [+2.85, +15.54] | -0.548 [-1.010, -0.125] | trade-off |
|  |  | ranking cut (a) | 2,264 | 22 | 0.46 | 1.182 | +0.46 [+0.00, +1.27] | +0.222 [-0.124, +0.687] | no resolved difference |
|  | POEM-monitor-style | native | 1,953 | 212 | 4.42 | 5.448 | +4.42 [+2.40, +6.75] | +4.488 [+2.657, +6.408] | gate better |
|  |  | cal-regret (a) | 4,438 | 1,189 | 24.77 | 1.074 | +24.77 [+15.00, +34.60] | +0.113 [-0.538, +0.729] | gate better |
|  |  | cal-few (a) | 416 | 15 | 0.31 | 10.539 | +0.31 [+0.04, +0.79]† | +9.578 [+6.137, +13.081] | gate better |
|  |  | cal-10% (a) | 1,519 | 256 | 5.33 | 7.756 | +5.33 [+2.21, +9.42] | +6.795 [+4.040, +9.643] | gate better |
|  |  | ranking cut (a) | 2,264 | 253 | 5.27 | 4.357 | +5.27 [+2.94, +7.94] | +3.396 [+1.842, +5.079] | gate better |
|  | Average confidence | native | 3,790 | 698 | 14.54 | 2.080 | +14.54 [+7.35, +22.60] | +1.119 [-0.784, +3.640] | gate better |
|  |  | cal-regret (a) | 4,752 | 1,398 | 29.12 | 1.205 | +29.12 [+17.73, +40.58] | +0.245 [-0.684, +1.154] | gate better |
|  |  | cal-few (a) | 2,610 | 24 | 0.50 | 2.456 | +0.50 [+0.00, +1.38] | +1.496 [-0.646, +4.246] | no resolved difference |
|  |  | cal-10% (a) | 3,449 | 395 | 8.23 | 2.085 | +8.23 [+2.27, +15.58] | +1.125 [-0.895, +3.803] | gate better |
|  |  | ranking cut (a) | 2,264 | 3 | 0.06 | 2.903 | +0.06 [+0.00, +0.17] | +1.942 [-0.317, +4.691] | no resolved difference |
|  | Difference of confidences | native | 3,112 | 170 | 3.54 | 2.170 | +3.54 [+0.69, +7.29]† | +1.210 [-0.855, +3.918] | no resolved difference |
|  |  | cal-regret (a) | 4,694 | 1,396 | 29.08 | 1.560 | +29.08 [+17.69, +40.58] | +0.599 [-0.649, +2.125] | gate better |
|  |  | cal-few (a) | 2,727 | 38 | 0.79 | 2.376 | +0.79 [+0.00, +2.29] | +1.415 [-0.713, +4.167] | no resolved difference |
|  |  | cal-10% (a) | 3,406 | 371 | 7.73 | 2.096 | +7.73 [+2.15, +14.46] | +1.135 [-0.868, +3.786] | gate better |
|  |  | ranking cut (a) | 2,264 | 1 | 0.02 | 2.967 | +0.02 [+0.00, +0.06] | +2.006 [-0.234, +4.755] | no resolved difference |
|  | ATC, confidence, fitted temperature | native | 3,450 | 385 | 8.02 | 2.059 | +8.02 [+2.75, +14.29] | +1.098 [-0.933, +3.801] | gate better |
|  |  | cal-regret (a) | 4,755 | 1,399 | 29.15 | 1.199 | +29.15 [+17.75, +40.60] | +0.238 [-0.685, +1.133] | gate better |
|  |  | cal-few (a) | 2,658 | 21 | 0.44 | 2.349 | +0.44 [+0.00, +1.17] | +1.389 [-0.745, +4.139] | no resolved difference |
|  |  | cal-10% (a) | 3,448 | 390 | 8.12 | 2.086 | +8.12 [+2.44, +14.96] | +1.125 [-0.919, +3.840] | gate better |
|  |  | ranking cut (a) | 2,264 | 2 | 0.04 | 2.901 | +0.04 [+0.00, +0.12] | +1.941 [-0.338, +4.703] | no resolved difference |
|  | ATC, entropy, fitted temperature | native | 3,461 | 382 | 7.96 | 2.000 | +7.96 [+2.54, +14.44] | +1.039 [-0.939, +3.670] | gate better |
|  |  | cal-regret (a) | 4,742 | 1,397 | 29.10 | 1.257 | +29.10 [+17.73, +40.56] | +0.296 [-0.680, +1.282] | gate better |
|  |  | cal-few (a) | 2,674 | 19 | 0.40 | 2.295 | +0.40 [+0.00, +0.98] | +1.334 [-0.774, +4.088] | no resolved difference |
|  |  | cal-10% (a) | 3,473 | 401 | 8.35 | 2.028 | +8.35 [+2.31, +15.62] | +1.067 [-0.918, +3.710] | gate better |
|  |  | ranking cut (a) | 2,264 | 5 | 0.10 | 2.874 | +0.10 [+0.00, +0.29] | +1.913 [-0.348, +4.665] | no resolved difference |
|  | COT, fitted temperature | native | 3,720 | 334 | 6.96 | 0.078 | +6.96 [+1.79, +13.08] | -0.883 [-1.438, -0.381] | trade-off |
|  |  | cal-regret (a) | 3,400 | 117 | 2.44 | 0.048 | +2.44 [+0.29, +5.50]† | -0.912 [-1.467, -0.413] | other rule better |
|  |  | cal-few (a) | 3,142 | 21 | 0.44 | 0.086 | +0.44 [+0.00, +1.27] | -0.875 [-1.427, -0.381] | other rule better |
|  |  | cal-10% (a) | 3,801 | 413 | 8.60 | 0.110 | +8.60 [+2.58, +15.67] | -0.851 [-1.412, -0.345] | trade-off |
|  |  | ranking cut (a) | 2,264 | 0 | 0.00 | 0.964 | +0.00 [+0.00, +0.00] | +0.003 [-0.119, +0.089] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | native | 3,984 | 584 | 12.17 | 0.193 | +12.17 [+5.60, +19.67] | -0.768 [-1.348, -0.248] | trade-off |
|  |  | cal-regret (a) | 3,417 | 130 | 2.71 | 0.045 | +2.71 [+0.31, +6.46]† | -0.916 [-1.470, -0.416] | other rule better |
|  |  | cal-few (a) | 2,826 | 58 | 1.21 | 0.424 | +1.21 [+0.00, +3.60] | -0.537 [-1.009, -0.157] | other rule better |
|  |  | cal-10% (a) | 3,805 | 411 | 8.56 | 0.115 | +8.56 [+2.42, +15.98] | -0.845 [-1.406, -0.341] | trade-off |
|  |  | ranking cut (a) | 2,264 | 0 | 0.00 | 0.989 | +0.00 [+0.00, +0.00] | +0.028 [-0.068, +0.160] | no resolved difference |

### ResNet-18: published methods against the gate, types represented (threshold or forest from the folds of the gate; gate D1)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. Main comparison with the types represented. Thresholds of the published scores use all development cells of the fold (768 in a complete stream seed), on which the gate is fitted and calibrated; the tuned margins of the gate's predictions use the calibration cells only. All published methods are our implementations. TTA/ALine-style: the formula is published, and an early version of the second paper reports the sign of the estimated gain; the calibrated thresholds are ours. The score of one cell uses 31 other adapted models. MORPHEUS-style: the paper gives no feature formulas, and its algorithm has no candidate that keeps the frozen model; we add one.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D1 |  | 2,379 | 2 | 0.04 | 0.152 |  |  |  |
|  | Point rule |  | 2,725 | 82 | 1.71 | 0.037 | +1.67 [+0.56, +2.98] | -0.114 [-0.197, -0.045] | trade-off |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (b) | 4,800 | 2,088 | 43.50 | 2.925 | +43.46 [+29.71, +56.83] | +2.773 [+1.726, +3.782] | gate better |
|  |  | cal-few (b) | 1,124 | 12 | 0.25 | 5.056 | +0.21 [+0.04, +0.44]† | +4.904 [+2.347, +7.802] | gate better |
|  |  | cal-10% (b) | 1,806 | 186 | 3.88 | 3.905 | +3.83 [+2.00, +5.83] | +3.754 [+1.441, +6.456] | gate better |
|  |  | ranking cut (b) | 2,379 | 539 | 11.23 | 3.570 | +11.19 [+7.10, +15.27] | +3.418 [+1.314, +5.945] | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (b) | 2,939 | 378 | 7.88 | 0.493 | +7.83 [+2.46, +14.40] | +0.342 [+0.103, +0.631] | gate better |
|  |  | cal-regret (b) | 3,041 | 437 | 9.10 | 0.481 | +9.06 [+3.12, +16.23] | +0.329 [+0.070, +0.654]† | gate better |
|  |  | cal-few (b) | 338 | 13 | 0.27 | 8.113 | +0.23 [-0.02, +0.65] | +7.961 [+5.014, +11.031] | gate better |
|  |  | cal-10% (b) | 2,406 | 254 | 5.29 | 1.287 | +5.25 [+0.85, +10.79]† | +1.135 [+0.674, +1.614] | gate better |
|  |  | ranking cut (b) | 2,379 | 238 | 4.96 | 1.256 | +4.92 [+0.75, +10.31]† | +1.104 [+0.634, +1.605] | gate better |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (b) | 2,719 | 112 | 2.33 | 0.084 | +2.29 [+0.75, +4.10] | -0.068 [-0.147, -0.002]† | gate better |
|  |  | cal-regret (b) | 2,701 | 102 | 2.12 | 0.081 | +2.08 [+0.67, +3.77] | -0.071 [-0.152, -0.005]† | gate better |
|  |  | cal-few (b) | 2,323 | 13 | 0.27 | 0.270 | +0.23 [+0.00, +0.54] | +0.118 [+0.033, +0.224] | gate better |
|  |  | cal-10% (b) | 2,975 | 297 | 6.19 | 0.149 | +6.15 [+2.46, +10.35] | -0.002 [-0.116, +0.111] | gate better |
|  |  | ranking cut (b) | 2,379 | 13 | 0.27 | 0.208 | +0.23 [+0.00, +0.52] | +0.056 [-0.003, +0.143] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (b) | 2,750 | 153 | 3.19 | 0.124 | +3.15 [+0.46, +7.52]† | -0.028 [-0.121, +0.097] | no resolved difference |
|  |  | cal-regret (b) | 2,789 | 181 | 3.77 | 0.133 | +3.73 [+0.79, +8.35]† | -0.019 [-0.123, +0.120] | no resolved difference |
|  |  | cal-few (b) | 2,159 | 13 | 0.27 | 0.434 | +0.23 [-0.04, +0.67] | +0.283 [+0.141, +0.439] | gate better |
|  |  | cal-10% (b) | 2,972 | 298 | 6.21 | 0.160 | +6.17 [+1.96, +12.04] | +0.008 [-0.133, +0.193] | gate better |
|  |  | ranking cut (b) | 2,379 | 37 | 0.77 | 0.242 | +0.73 [-0.02, +2.02] | +0.090 [+0.020, +0.174] | gate better |
|  | POEM-monitor-style | cal-regret (b) | 3,498 | 1,045 | 21.77 | 1.937 | +21.73 [+13.35, +31.38] | +1.786 [+1.348, +2.236] | gate better |
|  |  | cal-few (b) | 122 | 15 | 0.31 | 9.309 | +0.27 [+0.02, +0.67]† | +9.158 [+5.801, +12.611] | gate better |
|  |  | cal-10% (b) | 393 | 49 | 1.02 | 8.299 | +0.98 [+0.35, +1.81] | +8.147 [+5.179, +11.194] | gate better |
|  |  | ranking cut (b) | 2,379 | 585 | 12.19 | 3.510 | +12.15 [+7.12, +18.06] | +3.359 [+2.358, +4.484] | gate better |
|  | Average confidence | cal-regret (b) | 2,735 | 423 | 8.81 | 1.970 | +8.77 [+4.00, +14.73] | +1.819 [+0.180, +4.127]† | gate better |
|  |  | cal-few (b) | 1,271 | 13 | 0.27 | 3.780 | +0.23 [-0.02, +0.54] | +3.629 [+1.098, +6.675] | gate better |
|  |  | cal-10% (b) | 2,352 | 243 | 5.06 | 2.088 | +5.02 [+1.40, +9.50] | +1.937 [+0.210, +4.252]† | gate better |
|  |  | ranking cut (b) | 2,379 | 248 | 5.17 | 2.055 | +5.12 [+1.52, +9.58] | +1.903 [+0.203, +4.214]† | gate better |
|  | Difference of confidences | cal-regret (b) | 2,828 | 506 | 10.54 | 2.009 | +10.50 [+4.46, +17.79] | +1.857 [+0.198, +4.197]† | gate better |
|  |  | cal-few (b) | 1,639 | 13 | 0.27 | 2.981 | +0.23 [-0.04, +0.65] | +2.829 [+0.648, +5.492] | gate better |
|  |  | cal-10% (b) | 2,487 | 261 | 5.44 | 2.018 | +5.40 [+1.71, +10.12] | +1.867 [+0.083, +4.308]† | gate better |
|  |  | ranking cut (b) | 2,379 | 200 | 4.17 | 2.075 | +4.12 [+1.10, +8.04] | +1.923 [+0.080, +4.413]† | gate better |
|  | ATC, confidence, fitted temperature | cal-regret (b) | 2,654 | 357 | 7.44 | 2.046 | +7.40 [+3.25, +12.33] | +1.894 [+0.099, +4.421]† | gate better |
|  |  | cal-few (b) | 1,742 | 10 | 0.21 | 2.672 | +0.17 [-0.04, +0.48] | +2.521 [+0.292, +5.229]† | no resolved difference |
|  |  | cal-10% (b) | 2,534 | 259 | 5.40 | 2.003 | +5.35 [+2.10, +9.29] | +1.852 [+0.042, +4.388]† | gate better |
|  |  | ranking cut (b) | 2,379 | 173 | 3.60 | 2.041 | +3.56 [+1.21, +6.44] | +1.890 [+0.032, +4.417]† | gate better |
|  | ATC, entropy, fitted temperature | cal-regret (b) | 2,751 | 424 | 8.83 | 2.041 | +8.79 [+4.00, +14.54] | +1.890 [+0.125, +4.414]† | gate better |
|  |  | cal-few (b) | 1,720 | 12 | 0.25 | 2.727 | +0.21 [-0.06, +0.67] | +2.575 [+0.360, +5.293]† | no resolved difference |
|  |  | cal-10% (b) | 2,545 | 265 | 5.52 | 1.994 | +5.48 [+1.98, +9.75] | +1.842 [+0.050, +4.392]† | gate better |
|  |  | ranking cut (b) | 2,379 | 171 | 3.56 | 2.023 | +3.52 [+0.96, +6.73] | +1.872 [+0.035, +4.417]† | gate better |
|  | COT, fitted temperature | cal-regret (b) | 2,718 | 88 | 1.83 | 0.051 | +1.79 [+0.31, +4.10]† | -0.101 [-0.191, -0.021] | other rule better |
|  |  | cal-few (b) | 2,469 | 10 | 0.21 | 0.103 | +0.17 [-0.04, +0.52] | -0.049 [-0.120, +0.019] | no resolved difference |
|  |  | cal-10% (b) | 3,002 | 295 | 6.15 | 0.109 | +6.10 [+2.48, +10.33] | -0.042 [-0.153, +0.065] | gate better |
|  |  | ranking cut (b) | 2,379 | 2 | 0.04 | 0.158 | +0.00 [-0.08, +0.08] | +0.006 [-0.065, +0.081] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | cal-regret (b) | 2,723 | 149 | 3.10 | 0.113 | +3.06 [+0.75, +6.27]† | -0.039 [-0.096, +0.029] | no resolved difference |
|  |  | cal-few (b) | 2,348 | 12 | 0.25 | 0.212 | +0.21 [-0.02, +0.58] | +0.060 [-0.037, +0.179] | no resolved difference |
|  |  | cal-10% (b) | 2,992 | 302 | 6.29 | 0.150 | +6.25 [+2.54, +10.79] | -0.001 [-0.122, +0.120] | gate better |
|  |  | ranking cut (b) | 2,379 | 18 | 0.38 | 0.190 | +0.33 [-0.02, +0.83] | +0.038 [-0.045, +0.134] | no resolved difference |
| EATA | Gate, D1 |  | 3,063 | 3 | 0.06 | 0.127 |  |  |  |
|  | Point rule |  | 3,460 | 106 | 2.21 | 0.032 | +2.15 [+0.31, +4.52]† | -0.095 [-0.231, -0.005]† | no resolved difference |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 1,838 | 11 | 0.23 | 4.825 | +0.17 [+0.00, +0.40] | +4.698 [+1.802, +8.170] | gate better |
|  |  | cal-10% (b) | 2,897 | 292 | 6.08 | 3.169 | +6.02 [+2.98, +9.48] | +3.043 [+0.461, +6.032]† | gate better |
|  |  | ranking cut (b) | 3,063 | 379 | 7.90 | 3.062 | +7.83 [+4.12, +11.83] | +2.936 [+0.419, +5.903]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (b) | 3,461 | 167 | 3.48 | 0.090 | +3.42 [+0.65, +6.90]† | -0.037 [-0.146, +0.044] | no resolved difference |
|  |  | cal-regret (b) | 3,436 | 155 | 3.23 | 0.093 | +3.17 [+0.71, +6.25] | -0.034 [-0.136, +0.043] | gate better |
|  |  | cal-few (b) | 1,709 | 11 | 0.23 | 4.493 | +0.17 [-0.04, +0.52] | +4.367 [+2.551, +6.221] | gate better |
|  |  | cal-10% (b) | 3,745 | 369 | 7.69 | 0.119 | +7.62 [+1.94, +14.54] | -0.008 [-0.169, +0.121] | gate better |
|  |  | ranking cut (b) | 3,063 | 34 | 0.71 | 0.241 | +0.65 [+0.00, +1.81] | +0.114 [-0.029, +0.342] | no resolved difference |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (b) | 3,437 | 102 | 2.12 | 0.041 | +2.06 [+0.52, +3.92] | -0.086 [-0.228, +0.007] | gate better |
|  |  | cal-regret (b) | 3,406 | 86 | 1.79 | 0.042 | +1.73 [+0.48, +3.25] | -0.085 [-0.224, +0.004] | gate better |
|  |  | cal-few (b) | 3,008 | 13 | 0.27 | 0.187 | +0.21 [+0.00, +0.54] | +0.060 [-0.002, +0.130] | no resolved difference |
|  |  | cal-10% (b) | 3,782 | 375 | 7.81 | 0.105 | +7.75 [+2.08, +14.58] | -0.022 [-0.198, +0.110] | gate better |
|  |  | ranking cut (b) | 3,063 | 12 | 0.25 | 0.140 | +0.19 [+0.00, +0.48] | +0.013 [-0.023, +0.048] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (b) | 3,474 | 150 | 3.12 | 0.073 | +3.06 [+0.33, +7.10]† | -0.054 [-0.185, +0.031] | no resolved difference |
|  |  | cal-regret (b) | 3,487 | 164 | 3.42 | 0.079 | +3.35 [+0.52, +7.27]† | -0.048 [-0.175, +0.034] | no resolved difference |
|  |  | cal-few (b) | 2,591 | 11 | 0.23 | 0.629 | +0.17 [-0.06, +0.56] | +0.503 [+0.195, +0.852] | gate better |
|  |  | cal-10% (b) | 3,755 | 362 | 7.54 | 0.112 | +7.48 [+1.88, +14.31] | -0.015 [-0.183, +0.106] | gate better |
|  |  | ranking cut (b) | 3,063 | 53 | 1.10 | 0.227 | +1.04 [+0.04, +2.88]† | +0.100 [+0.031, +0.180] | gate better |
|  | POEM-monitor-style | cal-regret (b) | 4,452 | 1,118 | 23.29 | 0.766 | +23.23 [+13.21, +32.65] | +0.639 [+0.317, +0.970] | gate better |
|  |  | cal-few (b) | 329 | 12 | 0.25 | 11.224 | +0.19 [+0.00, +0.50] | +11.097 [+7.507, +14.695] | gate better |
|  |  | cal-10% (b) | 874 | 95 | 1.98 | 9.651 | +1.92 [+0.83, +3.40] | +9.524 [+6.437, +12.547] | gate better |
|  |  | ranking cut (b) | 3,063 | 407 | 8.48 | 2.115 | +8.42 [+4.33, +12.98] | +1.988 [+1.288, +2.771] | gate better |
|  | Average confidence | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 2,702 | 12 | 0.25 | 2.301 | +0.19 [-0.06, +0.62] | +2.174 [+0.062, +5.137]† | no resolved difference |
|  |  | cal-10% (b) | 3,438 | 347 | 7.23 | 2.084 | +7.17 [+1.69, +13.81] | +1.957 [-0.104, +4.969] | gate better |
|  |  | ranking cut (b) | 3,063 | 81 | 1.69 | 2.039 | +1.62 [+0.29, +3.62]† | +1.913 [-0.136, +4.932] | no resolved difference |
|  | Difference of confidences | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 2,685 | 10 | 0.21 | 2.319 | +0.15 [-0.06, +0.50] | +2.192 [+0.078, +5.169]† | no resolved difference |
|  |  | cal-10% (b) | 3,442 | 348 | 7.25 | 2.079 | +7.19 [+1.58, +14.06] | +1.952 [-0.109, +4.966] | gate better |
|  |  | ranking cut (b) | 3,063 | 79 | 1.65 | 2.039 | +1.58 [+0.19, +3.65]† | +1.912 [-0.138, +4.931] | no resolved difference |
|  | ATC, confidence, fitted temperature | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 2,698 | 11 | 0.23 | 2.312 | +0.17 [+0.00, +0.46] | +2.186 [+0.048, +5.161]† | no resolved difference |
|  |  | cal-10% (b) | 3,436 | 349 | 7.27 | 2.081 | +7.21 [+1.71, +13.83] | +1.955 [-0.105, +4.965] | gate better |
|  |  | ranking cut (b) | 3,063 | 80 | 1.67 | 2.047 | +1.60 [+0.19, +3.48]† | +1.920 [-0.129, +4.939] | no resolved difference |
|  | ATC, entropy, fitted temperature | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 2,645 | 12 | 0.25 | 2.372 | +0.19 [+0.00, +0.50] | +2.245 [+0.103, +5.198]† | no resolved difference |
|  |  | cal-10% (b) | 3,429 | 339 | 7.06 | 2.082 | +7.00 [+1.69, +13.60] | +1.955 [-0.106, +4.967] | gate better |
|  |  | ranking cut (b) | 3,063 | 82 | 1.71 | 2.046 | +1.65 [+0.21, +3.54]† | +1.920 [-0.127, +4.938] | no resolved difference |
|  | COT, fitted temperature | cal-regret (b) | 3,432 | 84 | 1.75 | 0.027 | +1.69 [+0.12, +3.94]† | -0.100 [-0.233, -0.012]† | no resolved difference |
|  |  | cal-few (b) | 3,076 | 11 | 0.23 | 0.138 | +0.17 [-0.04, +0.52] | +0.011 [-0.041, +0.066] | no resolved difference |
|  |  | cal-10% (b) | 3,804 | 387 | 8.06 | 0.089 | +8.00 [+1.73, +15.52] | -0.037 [-0.203, +0.079] | gate better |
|  |  | ranking cut (b) | 3,063 | 11 | 0.23 | 0.142 | +0.17 [-0.06, +0.56] | +0.016 [-0.041, +0.074] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | cal-regret (b) | 3,434 | 99 | 2.06 | 0.033 | +2.00 [+0.23, +4.96]† | -0.093 [-0.227, -0.008]† | no resolved difference |
|  |  | cal-few (b) | 2,765 | 12 | 0.25 | 0.468 | +0.19 [-0.04, +0.58] | +0.341 [+0.042, +0.786]† | no resolved difference |
|  |  | cal-10% (b) | 3,801 | 388 | 8.08 | 0.096 | +8.02 [+1.73, +15.75] | -0.031 [-0.198, +0.091] | gate better |
|  |  | ranking cut (b) | 3,063 | 20 | 0.42 | 0.163 | +0.35 [-0.04, +1.06] | +0.037 [-0.051, +0.155] | no resolved difference |
| SAR | Gate, D1 |  | 2,977 | 2 | 0.04 | 0.154 |  |  |  |
|  | Point rule |  | 3,388 | 92 | 1.92 | 0.033 | +1.88 [+0.46, +3.67] | -0.120 [-0.242, -0.038]† | gate better |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (b) | 4,798 | 1,399 | 29.15 | 0.962 | +29.10 [+17.73, +40.56] | +0.809 [+0.367, +1.254] | gate better |
|  |  | cal-few (b) | 1,743 | 12 | 0.25 | 4.938 | +0.21 [+0.10, +0.35] | +4.785 [+2.069, +7.960] | gate better |
|  |  | cal-10% (b) | 2,802 | 286 | 5.96 | 3.420 | +5.92 [+3.27, +8.73] | +3.266 [+0.825, +6.135] | gate better |
|  |  | ranking cut (b) | 2,977 | 383 | 7.98 | 3.320 | +7.94 [+4.50, +11.52] | +3.166 [+0.752, +6.013] | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (b) | 3,482 | 284 | 5.92 | 0.258 | +5.88 [+2.06, +10.42] | +0.105 [+0.007, +0.195]† | gate better |
|  |  | cal-regret (b) | 3,382 | 223 | 4.65 | 0.242 | +4.60 [+1.58, +8.27] | +0.089 [+0.010, +0.163] | gate better |
|  |  | cal-few (b) | 671 | 10 | 0.21 | 8.989 | +0.17 [-0.02, +0.48] | +8.835 [+5.807, +11.972] | gate better |
|  |  | cal-10% (b) | 3,614 | 366 | 7.62 | 0.280 | +7.58 [+2.67, +13.38] | +0.127 [+0.002, +0.249]† | gate better |
|  |  | ranking cut (b) | 2,977 | 101 | 2.10 | 0.443 | +2.06 [+0.58, +4.17]† | +0.289 [+0.115, +0.535] | gate better |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (b) | 3,426 | 192 | 4.00 | 0.161 | +3.96 [+1.83, +6.35] | +0.007 [-0.102, +0.083] | gate better |
|  |  | cal-regret (b) | 3,448 | 210 | 4.38 | 0.168 | +4.33 [+1.98, +7.02] | +0.015 [-0.097, +0.095] | gate better |
|  |  | cal-few (b) | 2,412 | 10 | 0.21 | 0.822 | +0.17 [+0.02, +0.33]† | +0.668 [+0.319, +1.038] | gate better |
|  |  | cal-10% (b) | 3,679 | 352 | 7.33 | 0.190 | +7.29 [+3.04, +12.23] | +0.036 [-0.092, +0.131] | gate better |
|  |  | ranking cut (b) | 2,977 | 59 | 1.23 | 0.295 | +1.19 [+0.56, +1.85] | +0.142 [+0.063, +0.229] | gate better |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (b) | 3,462 | 241 | 5.02 | 0.211 | +4.98 [+1.71, +9.71] | +0.057 [-0.070, +0.166] | gate better |
|  |  | cal-regret (b) | 3,492 | 254 | 5.29 | 0.212 | +5.25 [+1.81, +10.12] | +0.058 [-0.071, +0.168] | gate better |
|  |  | cal-few (b) | 2,298 | 11 | 0.23 | 0.992 | +0.19 [+0.04, +0.38]† | +0.839 [+0.359, +1.349] | gate better |
|  |  | cal-10% (b) | 3,648 | 352 | 7.33 | 0.225 | +7.29 [+2.58, +13.42] | +0.072 [-0.064, +0.195] | gate better |
|  |  | ranking cut (b) | 2,977 | 98 | 2.04 | 0.372 | +2.00 [+0.56, +4.33]† | +0.218 [+0.089, +0.376] | gate better |
|  | POEM-monitor-style | cal-regret (b) | 4,225 | 977 | 20.35 | 0.907 | +20.31 [+12.42, +28.35] | +0.754 [+0.480, +1.027] | gate better |
|  |  | cal-few (b) | 367 | 14 | 0.29 | 10.774 | +0.25 [+0.04, +0.54]† | +10.621 [+7.211, +14.001] | gate better |
|  |  | cal-10% (b) | 1,794 | 202 | 4.21 | 6.095 | +4.17 [+2.27, +6.31] | +5.941 [+3.996, +7.939] | gate better |
|  |  | ranking cut (b) | 2,977 | 382 | 7.96 | 2.211 | +7.92 [+4.38, +12.12] | +2.058 [+1.355, +2.829] | gate better |
|  | Average confidence | cal-regret (b) | 4,798 | 1,398 | 29.12 | 0.952 | +29.08 [+17.71, +40.50] | +0.799 [+0.358, +1.243] | gate better |
|  |  | cal-few (b) | 2,505 | 12 | 0.25 | 2.571 | +0.21 [+0.00, +0.50] | +2.418 [+0.213, +5.212]† | no resolved difference |
|  |  | cal-10% (b) | 3,403 | 347 | 7.23 | 2.044 | +7.19 [+2.06, +13.44] | +1.891 [-0.071, +4.723] | gate better |
|  |  | ranking cut (b) | 2,977 | 68 | 1.42 | 2.105 | +1.38 [+0.17, +3.27]† | +1.951 [-0.078, +4.859] | no resolved difference |
|  | Difference of confidences | cal-regret (b) | 4,779 | 1,394 | 29.04 | 1.014 | +29.00 [+17.69, +40.42] | +0.861 [+0.441, +1.279] | gate better |
|  |  | cal-few (b) | 2,637 | 14 | 0.29 | 2.457 | +0.25 [+0.00, +0.71] | +2.304 [+0.177, +5.145]† | no resolved difference |
|  |  | cal-10% (b) | 3,375 | 344 | 7.17 | 2.109 | +7.12 [+2.04, +13.23] | +1.956 [-0.012, +4.769] | gate better |
|  |  | ranking cut (b) | 2,977 | 96 | 2.00 | 2.209 | +1.96 [+0.27, +4.48]† | +2.056 [+0.011, +4.928]† | no resolved difference |
|  | ATC, confidence, fitted temperature | cal-regret (b) | 4,799 | 1,398 | 29.12 | 0.948 | +29.08 [+17.71, +40.50] | +0.794 [+0.351, +1.241] | gate better |
|  |  | cal-few (b) | 2,585 | 12 | 0.25 | 2.426 | +0.21 [+0.00, +0.52] | +2.272 [+0.067, +5.057]† | no resolved difference |
|  |  | cal-10% (b) | 3,393 | 346 | 7.21 | 2.073 | +7.17 [+2.38, +12.85] | +1.920 [-0.075, +4.810] | gate better |
|  |  | ranking cut (b) | 2,977 | 86 | 1.79 | 2.123 | +1.75 [+0.29, +3.77]† | +1.969 [-0.083, +4.886] | no resolved difference |
|  | ATC, entropy, fitted temperature | cal-regret (b) | 4,794 | 1,396 | 29.08 | 0.953 | +29.04 [+17.71, +40.46] | +0.800 [+0.365, +1.235] | gate better |
|  |  | cal-few (b) | 2,507 | 16 | 0.33 | 2.545 | +0.29 [+0.00, +0.69] | +2.392 [+0.172, +5.188]† | no resolved difference |
|  |  | cal-10% (b) | 3,421 | 349 | 7.27 | 1.997 | +7.23 [+2.29, +13.12] | +1.843 [-0.094, +4.647] | gate better |
|  |  | ranking cut (b) | 2,977 | 81 | 1.69 | 2.102 | +1.65 [+0.23, +3.42]† | +1.949 [-0.089, +4.874] | no resolved difference |
|  | COT, fitted temperature | cal-regret (b) | 3,392 | 97 | 2.02 | 0.038 | +1.98 [+0.25, +4.35]† | -0.115 [-0.236, -0.034]† | no resolved difference |
|  |  | cal-few (b) | 3,088 | 12 | 0.25 | 0.112 | +0.21 [+0.00, +0.60] | -0.041 [-0.096, +0.002] | no resolved difference |
|  |  | cal-10% (b) | 3,771 | 380 | 7.92 | 0.095 | +7.88 [+2.44, +14.27] | -0.058 [-0.202, +0.033] | gate better |
|  |  | ranking cut (b) | 2,977 | 4 | 0.08 | 0.166 | +0.04 [-0.06, +0.19] | +0.012 [-0.033, +0.049] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | cal-regret (b) | 3,406 | 116 | 2.42 | 0.041 | +2.38 [+0.31, +5.79]† | -0.112 [-0.237, -0.032]† | no resolved difference |
|  |  | cal-few (b) | 2,738 | 11 | 0.23 | 0.426 | +0.19 [+0.00, +0.56] | +0.272 [+0.022, +0.618]† | no resolved difference |
|  |  | cal-10% (b) | 3,772 | 381 | 7.94 | 0.102 | +7.90 [+2.46, +14.46] | -0.052 [-0.199, +0.046] | gate better |
|  |  | ranking cut (b) | 2,977 | 28 | 0.58 | 0.200 | +0.54 [+0.00, +1.56] | +0.047 [-0.044, +0.167] | no resolved difference |

### ResNet-18: the same rules against gate D1 (favours the gate)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. This comparison favours the gate: it knows the scored type, and its folds may hold the repeat of the scored condition. Shown for continuity with the earlier comparison only.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D1 |  | 2,379 | 2 | 0.04 | 0.152 |  |  |  |
|  | Point rule |  | 2,725 | 82 | 1.71 | 0.037 | +1.67 [+0.56, +2.98] | -0.114 [-0.197, -0.045] | trade-off |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 993 | 1 | 0.02 | 5.388 | -0.02 [-0.06, +0.00] | +5.237 [+2.590, +8.231] | gate better |
|  |  | cal-regret (a) | 4,240 | 2,062 | 42.96 | 5.302 | +42.92 [+28.90, +56.65] | +5.150 [+3.350, +7.189] | gate better |
|  |  | cal-few (a) | 1,150 | 15 | 0.31 | 5.029 | +0.27 [+0.06, +0.56]† | +4.878 [+2.303, +7.783] | gate better |
|  |  | cal-10% (a) | 1,836 | 203 | 4.23 | 3.913 | +4.19 [+2.17, +6.38] | +3.761 [+1.433, +6.477] | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 2,819 | 471 | 9.81 | 1.114 | +9.77 [+2.38, +19.42]† | +0.962 [+0.480, +1.505] | gate better |
|  |  | cal-regret (a) | 3,332 | 778 | 16.21 | 0.943 | +16.17 [+6.42, +27.77] | +0.791 [+0.367, +1.308] | gate better |
|  |  | cal-few (a) | 266 | 28 | 0.58 | 8.784 | +0.54 [-0.04, +1.65] | +8.632 [+5.367, +12.074] | gate better |
|  |  | cal-10% (a) | 1,116 | 324 | 6.75 | 7.109 | +6.71 [+0.00, +15.58] | +6.958 [+3.940, +10.308] | gate better |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 2,856 | 256 | 5.33 | 0.215 | +5.29 [+1.19, +11.56]† | +0.063 [-0.096, +0.263] | no resolved difference |
|  |  | cal-regret (a) | 2,810 | 241 | 5.02 | 0.247 | +4.98 [+0.92, +11.48]† | +0.095 [-0.093, +0.330] | no resolved difference |
|  |  | cal-few (a) | 2,012 | 23 | 0.48 | 0.727 | +0.44 [-0.08, +1.40] | +0.576 [+0.225, +0.981] | gate better |
|  |  | cal-10% (a) | 2,915 | 299 | 6.23 | 0.232 | +6.19 [+1.35, +13.35]† | +0.080 [-0.091, +0.312] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 2,650 | 161 | 3.35 | 0.246 | +3.31 [+0.40, +7.38]† | +0.095 [-0.008, +0.218] | no resolved difference |
|  |  | cal-regret (a) | 2,755 | 224 | 4.67 | 0.270 | +4.62 [+0.92, +9.21]† | +0.118 [-0.019, +0.264] | no resolved difference |
|  |  | cal-few (a) | 2,068 | 43 | 0.90 | 0.697 | +0.85 [-0.08, +2.65] | +0.545 [+0.230, +0.903] | gate better |
|  |  | cal-10% (a) | 2,870 | 289 | 6.02 | 0.260 | +5.98 [+1.42, +12.40]† | +0.108 [-0.056, +0.321] | no resolved difference |
|  | POEM-monitor-style | native | 1,953 | 482 | 10.04 | 4.620 | +10.00 [+5.88, +14.90] | +4.469 [+3.071, +5.970] | gate better |
|  |  | cal-regret (a) | 3,488 | 1,034 | 21.54 | 1.898 | +21.50 [+13.10, +31.21] | +1.746 [+1.311, +2.203] | gate better |
|  |  | cal-few (a) | 138 | 19 | 0.40 | 9.271 | +0.35 [+0.04, +0.88]† | +9.120 [+5.783, +12.565] | gate better |
|  |  | cal-10% (a) | 218 | 57 | 1.19 | 9.268 | +1.15 [+0.12, +2.50]† | +9.116 [+5.807, +12.539] | gate better |
|  | Average confidence | native | 3,695 | 1,244 | 25.92 | 2.552 | +25.88 [+15.27, +37.67] | +2.400 [+0.937, +4.265] | gate better |
|  |  | cal-regret (a) | 2,811 | 474 | 9.88 | 2.038 | +9.83 [+4.75, +16.00] | +1.887 [+0.246, +4.190]† | gate better |
|  |  | cal-few (a) | 1,317 | 18 | 0.38 | 3.628 | +0.33 [+0.00, +0.83] | +3.476 [+0.989, +6.493] | gate better |
|  |  | cal-10% (a) | 2,395 | 291 | 6.06 | 2.168 | +6.02 [+1.48, +11.98]† | +2.016 [+0.269, +4.325]† | no resolved difference |
|  | Difference of confidences | native | 2,225 | 123 | 2.56 | 2.169 | +2.52 [+0.44, +5.38]† | +2.017 [+0.090, +4.563]† | no resolved difference |
|  |  | cal-regret (a) | 2,723 | 432 | 9.00 | 2.019 | +8.96 [+3.04, +16.73] | +1.867 [+0.156, +4.219]† | gate better |
|  |  | cal-few (a) | 1,664 | 31 | 0.65 | 3.011 | +0.60 [-0.04, +1.73] | +2.859 [+0.663, +5.527] | gate better |
|  |  | cal-10% (a) | 2,516 | 294 | 6.12 | 2.071 | +6.08 [+1.69, +12.04] | +1.920 [+0.113, +4.395]† | gate better |
|  | ATC, confidence, fitted temperature | native | 2,727 | 395 | 8.23 | 2.012 | +8.19 [+3.62, +13.73] | +1.860 [+0.091, +4.398]† | gate better |
|  |  | cal-regret (a) | 2,615 | 363 | 7.56 | 2.157 | +7.52 [+2.83, +13.40] | +2.005 [+0.165, +4.504]† | gate better |
|  |  | cal-few (a) | 1,763 | 22 | 0.46 | 2.665 | +0.42 [-0.04, +1.19] | +2.513 [+0.286, +5.212]† | no resolved difference |
|  |  | cal-10% (a) | 2,557 | 295 | 6.15 | 2.058 | +6.10 [+2.08, +11.27] | +1.906 [+0.090, +4.442]† | gate better |
|  | ATC, entropy, fitted temperature | native | 2,805 | 453 | 9.44 | 1.992 | +9.40 [+4.38, +15.35] | +1.840 [+0.111, +4.320]† | gate better |
|  |  | cal-regret (a) | 2,805 | 512 | 10.67 | 2.199 | +10.62 [+4.50, +18.38] | +2.047 [+0.249, +4.544]† | gate better |
|  |  | cal-few (a) | 1,761 | 27 | 0.56 | 2.685 | +0.52 [-0.06, +1.60] | +2.533 [+0.324, +5.233]† | no resolved difference |
|  |  | cal-10% (a) | 2,569 | 302 | 6.29 | 2.046 | +6.25 [+2.04, +11.69] | +1.894 [+0.089, +4.436]† | gate better |
|  | COT, fitted temperature | native | 2,902 | 205 | 4.27 | 0.071 | +4.23 [+1.44, +7.67] | -0.081 [-0.180, +0.012] | gate better |
|  |  | cal-regret (a) | 2,747 | 115 | 2.40 | 0.060 | +2.35 [+0.42, +5.08]† | -0.091 [-0.182, -0.011]† | no resolved difference |
|  |  | cal-few (a) | 2,499 | 36 | 0.75 | 0.110 | +0.71 [-0.06, +2.12] | -0.042 [-0.112, +0.021] | no resolved difference |
|  |  | cal-10% (a) | 3,048 | 342 | 7.12 | 0.138 | +7.08 [+2.67, +12.40] | -0.013 [-0.141, +0.124] | gate better |
|  | Nuclear norm, temperature 0.4 | native | 3,499 | 787 | 16.40 | 0.519 | +16.35 [+9.65, +24.12] | +0.368 [+0.154, +0.636] | gate better |
|  |  | cal-regret (a) | 2,703 | 168 | 3.50 | 0.160 | +3.46 [+0.81, +6.90]† | +0.008 [-0.059, +0.086] | no resolved difference |
|  |  | cal-few (a) | 2,386 | 29 | 0.60 | 0.201 | +0.56 [-0.02, +1.60] | +0.049 [-0.040, +0.156] | no resolved difference |
|  |  | cal-10% (a) | 3,024 | 332 | 6.92 | 0.177 | +6.88 [+2.60, +12.19] | +0.025 [-0.115, +0.182] | gate better |
| EATA | Gate, D1 |  | 3,063 | 3 | 0.06 | 0.127 |  |  |  |
|  | Point rule |  | 3,460 | 106 | 2.21 | 0.032 | +2.15 [+0.31, +4.52]† | -0.095 [-0.231, -0.005]† | no resolved difference |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 2,262 | 58 | 1.21 | 3.909 | +1.15 [+0.44, +2.06] | +3.783 [+1.116, +6.894] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (a) | 1,906 | 16 | 0.33 | 4.635 | +0.27 [+0.00, +0.60] | +4.508 [+1.666, +7.921] | gate better |
|  |  | cal-10% (a) | 2,932 | 318 | 6.62 | 3.190 | +6.56 [+3.12, +10.54] | +3.064 [+0.479, +6.068]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 3,468 | 380 | 7.92 | 0.395 | +7.85 [+1.44, +16.19]† | +0.268 [+0.024, +0.658]† | no resolved difference |
|  |  | cal-regret (a) | 3,904 | 667 | 13.90 | 0.442 | +13.83 [+4.46, +24.25] | +0.315 [-0.009, +0.759] | gate better |
|  |  | cal-few (a) | 1,513 | 147 | 3.06 | 7.294 | +3.00 [-0.04, +9.02] | +7.168 [+3.622, +11.063] | gate better |
|  |  | cal-10% (a) | 3,424 | 350 | 7.29 | 0.413 | +7.23 [+0.65, +16.00]† | +0.287 [+0.006, +0.730]† | no resolved difference |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 3,567 | 272 | 5.67 | 0.121 | +5.60 [+0.62, +11.96]† | -0.006 [-0.093, +0.075] | no resolved difference |
|  |  | cal-regret (a) | 3,514 | 264 | 5.50 | 0.167 | +5.44 [+0.12, +11.88]† | +0.040 [-0.054, +0.132] | no resolved difference |
|  |  | cal-few (a) | 2,642 | 91 | 1.90 | 0.800 | +1.83 [-0.04, +5.52] | +0.673 [+0.202, +1.238] | gate better |
|  |  | cal-10% (a) | 3,731 | 388 | 8.08 | 0.148 | +8.02 [+1.27, +16.54]† | +0.021 [-0.125, +0.158] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 3,498 | 281 | 5.85 | 0.219 | +5.79 [+0.52, +13.12]† | +0.092 [-0.024, +0.224] | no resolved difference |
|  |  | cal-regret (a) | 3,583 | 342 | 7.12 | 0.220 | +7.06 [+1.08, +15.19]† | +0.094 [-0.026, +0.225] | no resolved difference |
|  |  | cal-few (a) | 2,463 | 26 | 0.54 | 0.982 | +0.48 [-0.04, +1.46] | +0.855 [+0.244, +1.535] | gate better |
|  |  | cal-10% (a) | 3,644 | 343 | 7.15 | 0.193 | +7.08 [+1.00, +15.38]† | +0.066 [-0.099, +0.223] | no resolved difference |
|  | POEM-monitor-style | native | 1,953 | 252 | 5.25 | 5.845 | +5.19 [+2.58, +8.12] | +5.719 [+3.891, +7.580] | gate better |
|  |  | cal-regret (a) | 4,556 | 1,189 | 24.77 | 0.717 | +24.71 [+14.04, +34.67] | +0.591 [+0.256, +0.936] | gate better |
|  |  | cal-few (a) | 365 | 16 | 0.33 | 11.149 | +0.27 [+0.00, +0.75] | +11.022 [+7.419, +14.662] | gate better |
|  |  | cal-10% (a) | 916 | 127 | 2.65 | 9.850 | +2.58 [+0.69, +5.75]† | +9.723 [+6.555, +12.840] | gate better |
|  | Average confidence | native | 3,960 | 842 | 17.54 | 2.228 | +17.48 [+8.10, +27.69] | +2.101 [+0.149, +4.913]† | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (a) | 2,750 | 28 | 0.58 | 2.283 | +0.52 [-0.06, +1.62] | +2.157 [+0.046, +5.122]† | no resolved difference |
|  |  | cal-10% (a) | 3,511 | 415 | 8.65 | 2.101 | +8.58 [+1.90, +16.65] | +1.974 [-0.086, +4.984] | gate better |
|  | Difference of confidences | native | 3,213 | 166 | 3.46 | 2.040 | +3.40 [+0.48, +7.25]† | +1.913 [-0.145, +4.935] | no resolved difference |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (a) | 2,813 | 36 | 0.75 | 2.185 | +0.69 [-0.06, +2.12] | +2.058 [+0.003, +5.047]† | no resolved difference |
|  |  | cal-10% (a) | 3,513 | 419 | 8.73 | 2.101 | +8.67 [+1.90, +16.92] | +1.974 [-0.087, +4.983] | gate better |
|  | ATC, confidence, fitted temperature | native | 3,526 | 428 | 8.92 | 2.104 | +8.85 [+2.33, +16.56] | +1.978 [-0.082, +4.985] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (a) | 2,805 | 23 | 0.48 | 2.225 | +0.42 [-0.04, +1.25] | +2.099 [+0.003, +5.073]† | no resolved difference |
|  |  | cal-10% (a) | 3,502 | 411 | 8.56 | 2.099 | +8.50 [+2.04, +16.27] | +1.973 [-0.087, +4.980] | gate better |
|  | ATC, entropy, fitted temperature | native | 3,537 | 438 | 9.12 | 2.110 | +9.06 [+2.25, +17.27] | +1.983 [-0.080, +4.987] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (a) | 2,726 | 18 | 0.38 | 2.280 | +0.31 [+0.00, +0.94] | +2.153 [+0.066, +5.115]† | no resolved difference |
|  |  | cal-10% (a) | 3,530 | 435 | 9.06 | 2.113 | +9.00 [+2.12, +17.54] | +1.986 [-0.076, +4.990] | gate better |
|  | COT, fitted temperature | native | 3,861 | 440 | 9.17 | 0.106 | +9.10 [+2.19, +17.46] | -0.021 [-0.193, +0.105] | gate better |
|  |  | cal-regret (a) | 3,428 | 100 | 2.08 | 0.038 | +2.02 [+0.08, +4.83]† | -0.088 [-0.202, -0.011]† | no resolved difference |
|  |  | cal-few (a) | 3,087 | 18 | 0.38 | 0.139 | +0.31 [-0.06, +1.00] | +0.012 [-0.046, +0.067] | no resolved difference |
|  |  | cal-10% (a) | 3,896 | 475 | 9.90 | 0.122 | +9.83 [+2.29, +18.85] | -0.004 [-0.184, +0.134] | gate better |
|  | Nuclear norm, temperature 0.4 | native | 4,151 | 728 | 15.17 | 0.255 | +15.10 [+6.10, +25.17] | +0.128 [-0.086, +0.309] | gate better |
|  |  | cal-regret (a) | 3,417 | 129 | 2.69 | 0.063 | +2.62 [+0.19, +6.71]† | -0.064 [-0.153, -0.003]† | no resolved difference |
|  |  | cal-few (a) | 2,835 | 52 | 1.08 | 0.456 | +1.02 [-0.06, +3.12] | +0.329 [+0.022, +0.797]† | no resolved difference |
|  |  | cal-10% (a) | 3,885 | 466 | 9.71 | 0.122 | +9.65 [+2.19, +18.54] | -0.005 [-0.182, +0.136] | gate better |
| SAR | Gate, D1 |  | 2,977 | 2 | 0.04 | 0.154 |  |  |  |
|  | Point rule |  | 3,388 | 92 | 1.92 | 0.033 | +1.88 [+0.46, +3.67] | -0.120 [-0.242, -0.038]† | gate better |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 2,201 | 63 | 1.31 | 4.023 | +1.27 [+0.58, +2.15] | +3.869 [+1.311, +6.833] | gate better |
|  |  | cal-regret (a) | 4,792 | 1,399 | 29.15 | 0.986 | +29.10 [+17.73, +40.56] | +0.833 [+0.396, +1.269] | gate better |
|  |  | cal-few (a) | 1,833 | 16 | 0.33 | 4.725 | +0.29 [+0.08, +0.60]† | +4.572 [+1.914, +7.689] | gate better |
|  |  | cal-10% (a) | 2,856 | 309 | 6.44 | 3.389 | +6.40 [+3.52, +9.48] | +3.236 [+0.791, +6.107] | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 3,442 | 435 | 9.06 | 0.593 | +9.02 [+2.85, +16.94] | +0.439 [+0.166, +0.849] | gate better |
|  |  | cal-regret (a) | 3,878 | 632 | 13.17 | 0.502 | +13.12 [+5.10, +22.38] | +0.349 [+0.092, +0.632] | gate better |
|  |  | cal-few (a) | 715 | 19 | 0.40 | 9.448 | +0.35 [-0.06, +0.96] | +9.295 [+5.490, +13.336] | gate better |
|  |  | cal-10% (a) | 3,293 | 361 | 7.52 | 0.631 | +7.48 [+1.56, +15.62]† | +0.477 [+0.174, +0.904] | gate better |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 3,526 | 334 | 6.96 | 0.276 | +6.92 [+2.40, +12.81] | +0.122 [+0.016, +0.234]† | gate better |
|  |  | cal-regret (a) | 3,544 | 352 | 7.33 | 0.300 | +7.29 [+2.38, +13.50] | +0.147 [+0.010, +0.278]† | gate better |
|  |  | cal-few (a) | 2,348 | 45 | 0.94 | 1.099 | +0.90 [-0.02, +2.65] | +0.945 [+0.407, +1.525] | gate better |
|  |  | cal-10% (a) | 3,650 | 409 | 8.52 | 0.287 | +8.48 [+2.96, +15.25] | +0.133 [-0.011, +0.272] | gate better |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 3,411 | 290 | 6.04 | 0.371 | +6.00 [+1.90, +11.35] | +0.218 [+0.047, +0.401] | gate better |
|  |  | cal-regret (a) | 3,665 | 462 | 9.62 | 0.424 | +9.58 [+3.50, +16.83] | +0.270 [+0.063, +0.480] | gate better |
|  |  | cal-few (a) | 2,255 | 38 | 0.79 | 1.257 | +0.75 [-0.04, +2.25] | +1.103 [+0.477, +1.790] | gate better |
|  |  | cal-10% (a) | 3,567 | 400 | 8.33 | 0.413 | +8.29 [+2.85, +15.44] | +0.259 [+0.073, +0.453] | gate better |
|  | POEM-monitor-style | native | 1,953 | 212 | 4.42 | 5.448 | +4.38 [+2.38, +6.67] | +5.295 [+3.568, +7.069] | gate better |
|  |  | cal-regret (a) | 4,438 | 1,189 | 24.77 | 1.074 | +24.73 [+14.98, +34.54] | +0.920 [+0.618, +1.226] | gate better |
|  |  | cal-few (a) | 416 | 15 | 0.31 | 10.539 | +0.27 [+0.02, +0.71]† | +10.385 [+7.017, +13.762] | gate better |
|  |  | cal-10% (a) | 1,519 | 256 | 5.33 | 7.756 | +5.29 [+2.19, +9.33] | +7.602 [+4.814, +10.426] | gate better |
|  | Average confidence | native | 3,790 | 698 | 14.54 | 2.080 | +14.50 [+7.33, +22.52] | +1.927 [+0.077, +4.572]† | gate better |
|  |  | cal-regret (a) | 4,752 | 1,398 | 29.12 | 1.205 | +29.08 [+17.71, +40.50] | +1.052 [+0.496, +1.653] | gate better |
|  |  | cal-few (a) | 2,610 | 24 | 0.50 | 2.456 | +0.46 [+0.00, +1.27] | +2.303 [+0.122, +5.115]† | no resolved difference |
|  |  | cal-10% (a) | 3,449 | 395 | 8.23 | 2.085 | +8.19 [+2.25, +15.50] | +1.932 [-0.037, +4.767] | gate better |
|  | Difference of confidences | native | 3,112 | 170 | 3.54 | 2.170 | +3.50 [+0.69, +7.19]† | +2.017 [-0.003, +4.872] | no resolved difference |
|  |  | cal-regret (a) | 4,694 | 1,396 | 29.08 | 1.560 | +29.04 [+17.67, +40.50] | +1.406 [+0.506, +2.698] | gate better |
|  |  | cal-few (a) | 2,727 | 38 | 0.79 | 2.376 | +0.75 [+0.00, +2.19] | +2.222 [+0.112, +5.093]† | no resolved difference |
|  |  | cal-10% (a) | 3,406 | 371 | 7.73 | 2.096 | +7.69 [+2.15, +14.38] | +1.942 [-0.008, +4.737] | gate better |
|  | ATC, confidence, fitted temperature | native | 3,450 | 385 | 8.02 | 2.059 | +7.98 [+2.75, +14.21] | +1.906 [-0.073, +4.773] | gate better |
|  |  | cal-regret (a) | 4,755 | 1,399 | 29.15 | 1.199 | +29.10 [+17.73, +40.56] | +1.046 [+0.496, +1.631] | gate better |
|  |  | cal-few (a) | 2,658 | 21 | 0.44 | 2.349 | +0.40 [+0.00, +1.06] | +2.196 [+0.035, +5.031]† | no resolved difference |
|  |  | cal-10% (a) | 3,448 | 390 | 8.12 | 2.086 | +8.08 [+2.44, +14.88] | +1.932 [-0.055, +4.804] | gate better |
|  | ATC, entropy, fitted temperature | native | 3,461 | 382 | 7.96 | 2.000 | +7.92 [+2.52, +14.35] | +1.846 [-0.083, +4.634] | gate better |
|  |  | cal-regret (a) | 4,742 | 1,397 | 29.10 | 1.257 | +29.06 [+17.71, +40.50] | +1.103 [+0.494, +1.796] | gate better |
|  |  | cal-few (a) | 2,674 | 19 | 0.40 | 2.295 | +0.35 [+0.00, +0.88] | +2.142 [+0.017, +5.003]† | no resolved difference |
|  |  | cal-10% (a) | 3,473 | 401 | 8.35 | 2.028 | +8.31 [+2.31, +15.54] | +1.875 [-0.062, +4.668] | gate better |
|  | COT, fitted temperature | native | 3,720 | 334 | 6.96 | 0.078 | +6.92 [+1.79, +12.98] | -0.075 [-0.209, +0.007] | gate better |
|  |  | cal-regret (a) | 3,400 | 117 | 2.44 | 0.048 | +2.40 [+0.27, +5.42]† | -0.105 [-0.212, -0.032]† | no resolved difference |
|  |  | cal-few (a) | 3,142 | 21 | 0.44 | 0.086 | +0.40 [+0.00, +1.17] | -0.068 [-0.136, -0.014]† | no resolved difference |
|  |  | cal-10% (a) | 3,801 | 413 | 8.60 | 0.110 | +8.56 [+2.58, +15.58] | -0.044 [-0.191, +0.055] | gate better |
|  | Nuclear norm, temperature 0.4 | native | 3,984 | 584 | 12.17 | 0.193 | +12.12 [+5.60, +19.58] | +0.039 [-0.134, +0.171] | gate better |
|  |  | cal-regret (a) | 3,417 | 130 | 2.71 | 0.045 | +2.67 [+0.31, +6.38]† | -0.109 [-0.232, -0.030]† | no resolved difference |
|  |  | cal-few (a) | 2,826 | 58 | 1.21 | 0.424 | +1.17 [+0.00, +3.50] | +0.270 [+0.001, +0.668]† | no resolved difference |
|  |  | cal-10% (a) | 3,805 | 411 | 8.56 | 0.115 | +8.52 [+2.40, +15.90] | -0.038 [-0.193, +0.072] | gate better |

### ResNet-18: whole condition groups in the folds (gate D1-group)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D1-group |  | 2,362 | 3 | 0.06 | 0.169 |  |  |  |
|  | Point rule |  | 2,727 | 79 | 1.65 | 0.032 | +1.58 [+0.54, +2.79] | -0.137 [-0.225, -0.061] | trade-off |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (group folds) | 4,615 | 2,004 | 41.75 | 3.199 | +41.69 [+28.69, +54.33] | +3.030 [+2.171, +3.817] | gate better |
|  |  | cal-few (group folds) | 1,143 | 13 | 0.27 | 5.022 | +0.21 [+0.04, +0.40] | +4.853 [+2.284, +7.775] | gate better |
|  |  | cal-10% (group folds) | 1,826 | 200 | 4.17 | 3.916 | +4.10 [+2.21, +6.10] | +3.747 [+1.432, +6.449] | gate better |
|  |  | ranking cut (group folds) | 2,362 | 526 | 10.96 | 3.571 | +10.90 [+6.94, +14.88] | +3.402 [+1.281, +5.943] | gate better |
|  | MORPHEUS-style, entropy | cal-regret (group folds) | 3,040 | 448 | 9.33 | 0.518 | +9.27 [+3.29, +16.46] | +0.348 [+0.088, +0.683] | gate better |
|  |  | cal-few (group folds) | 351 | 13 | 0.27 | 8.029 | +0.21 [-0.04, +0.62] | +7.859 [+4.910, +10.980] | gate better |
|  |  | cal-10% (group folds) | 2,376 | 259 | 5.40 | 1.546 | +5.33 [+0.90, +10.94]† | +1.376 [+0.724, +2.146] | gate better |
|  |  | ranking cut (group folds) | 2,362 | 236 | 4.92 | 1.341 | +4.85 [+0.73, +10.15]† | +1.172 [+0.633, +1.782] | gate better |
|  | MORPHEUS-style, geometry (appendix) | cal-regret (group folds) | 2,713 | 119 | 2.48 | 0.099 | +2.42 [+0.73, +4.42] | -0.071 [-0.146, -0.006]† | gate better |
|  |  | cal-few (group folds) | 2,261 | 11 | 0.23 | 0.337 | +0.17 [-0.02, +0.46] | +0.167 [+0.055, +0.300] | gate better |
|  |  | cal-10% (group folds) | 2,974 | 299 | 6.23 | 0.153 | +6.17 [+2.44, +10.48] | -0.016 [-0.134, +0.106] | gate better |
|  |  | ranking cut (group folds) | 2,362 | 13 | 0.27 | 0.230 | +0.21 [+0.00, +0.50] | +0.061 [-0.008, +0.144] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | cal-regret (group folds) | 2,756 | 171 | 3.56 | 0.154 | +3.50 [+0.60, +8.33]† | -0.015 [-0.125, +0.144] | no resolved difference |
|  |  | cal-few (group folds) | 2,136 | 14 | 0.29 | 0.469 | +0.23 [-0.02, +0.58] | +0.300 [+0.129, +0.498] | gate better |
|  |  | cal-10% (group folds) | 2,969 | 305 | 6.35 | 0.188 | +6.29 [+2.00, +12.44] | +0.018 [-0.138, +0.235] | gate better |
|  |  | ranking cut (group folds) | 2,362 | 38 | 0.79 | 0.268 | +0.73 [-0.02, +2.06] | +0.099 [+0.031, +0.175] | gate better |
|  | POEM-monitor-style | cal-regret (group folds) | 3,488 | 1,041 | 21.69 | 1.936 | +21.62 [+13.31, +31.21] | +1.767 [+1.324, +2.223] | gate better |
|  |  | cal-few (group folds) | 122 | 13 | 0.27 | 9.305 | +0.21 [+0.00, +0.56] | +9.136 [+5.781, +12.593] | gate better |
|  |  | cal-10% (group folds) | 383 | 50 | 1.04 | 8.373 | +0.98 [+0.35, +1.79] | +8.203 [+5.177, +11.308] | gate better |
|  |  | ranking cut (group folds) | 2,362 | 580 | 12.08 | 3.544 | +12.02 [+7.02, +17.92] | +3.374 [+2.365, +4.515] | gate better |
|  | Average confidence | cal-regret (group folds) | 2,737 | 430 | 8.96 | 2.000 | +8.90 [+4.17, +14.77] | +1.830 [+0.189, +4.143]† | gate better |
|  |  | cal-few (group folds) | 1,270 | 13 | 0.27 | 3.778 | +0.21 [+0.00, +0.48] | +3.609 [+1.081, +6.659] | gate better |
|  |  | cal-10% (group folds) | 2,343 | 233 | 4.85 | 2.086 | +4.79 [+1.27, +9.21] | +1.917 [+0.189, +4.235]† | gate better |
|  |  | ranking cut (group folds) | 2,362 | 238 | 4.96 | 2.061 | +4.90 [+1.40, +9.25] | +1.891 [+0.176, +4.218]† | gate better |
|  | Difference of confidences | cal-regret (group folds) | 2,853 | 518 | 10.79 | 1.968 | +10.73 [+4.81, +17.83] | +1.798 [+0.167, +4.112]† | gate better |
|  |  | cal-few (group folds) | 1,640 | 14 | 0.29 | 3.000 | +0.23 [-0.06, +0.65] | +2.830 [+0.648, +5.489] | gate better |
|  |  | cal-10% (group folds) | 2,470 | 254 | 5.29 | 2.029 | +5.23 [+1.60, +9.92] | +1.860 [+0.066, +4.303]† | gate better |
|  |  | ranking cut (group folds) | 2,362 | 189 | 3.94 | 2.085 | +3.88 [+1.00, +7.67] | +1.916 [+0.054, +4.418]† | gate better |
|  | ATC, confidence, fitted temperature | cal-regret (group folds) | 2,649 | 350 | 7.29 | 2.039 | +7.23 [+3.10, +12.19] | +1.869 [+0.078, +4.397]† | gate better |
|  |  | cal-few (group folds) | 1,749 | 11 | 0.23 | 2.660 | +0.17 [-0.06, +0.52] | +2.491 [+0.273, +5.193]† | no resolved difference |
|  |  | cal-10% (group folds) | 2,536 | 265 | 5.52 | 2.009 | +5.46 [+2.15, +9.46] | +1.839 [+0.030, +4.375]† | gate better |
|  |  | ranking cut (group folds) | 2,362 | 158 | 3.29 | 2.043 | +3.23 [+1.04, +5.96] | +1.873 [+0.014, +4.401]† | gate better |
|  | ATC, entropy, fitted temperature | cal-regret (group folds) | 2,684 | 367 | 7.65 | 1.998 | +7.58 [+3.31, +12.79] | +1.829 [+0.080, +4.332]† | gate better |
|  |  | cal-few (group folds) | 1,715 | 11 | 0.23 | 2.743 | +0.17 [-0.12, +0.62] | +2.574 [+0.353, +5.303]† | no resolved difference |
|  |  | cal-10% (group folds) | 2,543 | 265 | 5.52 | 1.994 | +5.46 [+2.02, +9.71] | +1.825 [+0.030, +4.371]† | gate better |
|  |  | ranking cut (group folds) | 2,362 | 166 | 3.46 | 2.044 | +3.40 [+0.85, +6.62] | +1.874 [+0.024, +4.422]† | gate better |
|  | COT, fitted temperature | cal-regret (group folds) | 2,719 | 89 | 1.85 | 0.050 | +1.79 [+0.35, +3.98]† | -0.119 [-0.213, -0.037] | other rule better |
|  |  | cal-few (group folds) | 2,458 | 10 | 0.21 | 0.107 | +0.15 [-0.08, +0.52] | -0.062 [-0.141, +0.009] | no resolved difference |
|  |  | cal-10% (group folds) | 3,015 | 310 | 6.46 | 0.117 | +6.40 [+2.67, +10.75] | -0.053 [-0.167, +0.060] | gate better |
|  |  | ranking cut (group folds) | 2,362 | 0 | 0.00 | 0.169 | -0.06 [-0.17, +0.00] | +0.000 [-0.087, +0.087] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | cal-regret (group folds) | 2,726 | 150 | 3.12 | 0.120 | +3.06 [+0.79, +6.19]† | -0.049 [-0.110, +0.022] | no resolved difference |
|  |  | cal-few (group folds) | 2,342 | 10 | 0.21 | 0.213 | +0.15 [-0.02, +0.42] | +0.044 [-0.056, +0.160] | no resolved difference |
|  |  | cal-10% (group folds) | 2,998 | 308 | 6.42 | 0.156 | +6.35 [+2.56, +11.00] | -0.013 [-0.135, +0.111] | gate better |
|  |  | ranking cut (group folds) | 2,362 | 10 | 0.21 | 0.195 | +0.15 [-0.02, +0.40] | +0.025 [-0.067, +0.130] | no resolved difference |
| EATA | Gate, D1-group |  | 3,073 | 4 | 0.08 | 0.123 |  |  |  |
|  | Point rule |  | 3,464 | 108 | 2.25 | 0.031 | +2.17 [+0.40, +4.42]† | -0.092 [-0.229, -0.005]† | no resolved difference |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (group folds) | 4,800 | 1,377 | 28.69 | 0.740 | +28.60 [+16.42, +40.04] | +0.617 [+0.203, +1.044] | gate better |
|  |  | cal-few (group folds) | 1,838 | 12 | 0.25 | 4.798 | +0.17 [-0.10, +0.52] | +4.675 [+1.790, +8.135] | gate better |
|  |  | cal-10% (group folds) | 2,891 | 291 | 6.06 | 3.180 | +5.98 [+2.92, +9.50] | +3.057 [+0.487, +6.043]† | gate better |
|  |  | ranking cut (group folds) | 3,073 | 390 | 8.12 | 3.075 | +8.04 [+4.29, +12.04] | +2.952 [+0.440, +5.912]† | gate better |
|  | MORPHEUS-style, entropy | cal-regret (group folds) | 3,454 | 191 | 3.98 | 0.117 | +3.90 [+0.90, +7.69] | -0.006 [-0.104, +0.071] | gate better |
|  |  | cal-few (group folds) | 1,852 | 12 | 0.25 | 4.048 | +0.17 [-0.04, +0.50] | +3.925 [+2.290, +5.612] | gate better |
|  |  | cal-10% (group folds) | 3,757 | 384 | 8.00 | 0.131 | +7.92 [+1.96, +15.08] | +0.008 [-0.151, +0.136] | gate better |
|  |  | ranking cut (group folds) | 3,073 | 31 | 0.65 | 0.230 | +0.56 [-0.02, +1.62] | +0.107 [-0.028, +0.326] | no resolved difference |
|  | MORPHEUS-style, geometry (appendix) | cal-regret (group folds) | 3,413 | 96 | 2.00 | 0.044 | +1.92 [+0.50, +3.62] | -0.079 [-0.204, +0.003] | gate better |
|  |  | cal-few (group folds) | 2,997 | 19 | 0.40 | 0.201 | +0.31 [+0.06, +0.65]† | +0.078 [+0.024, +0.148] | gate better |
|  |  | cal-10% (group folds) | 3,775 | 367 | 7.65 | 0.100 | +7.56 [+2.04, +14.15] | -0.023 [-0.195, +0.106] | gate better |
|  |  | ranking cut (group folds) | 3,073 | 16 | 0.33 | 0.143 | +0.25 [+0.02, +0.62]† | +0.020 [-0.013, +0.053] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | cal-regret (group folds) | 3,458 | 149 | 3.10 | 0.077 | +3.02 [+0.38, +6.83]† | -0.046 [-0.180, +0.043] | no resolved difference |
|  |  | cal-few (group folds) | 2,577 | 9 | 0.19 | 0.663 | +0.10 [-0.06, +0.38] | +0.540 [+0.212, +0.911] | gate better |
|  |  | cal-10% (group folds) | 3,737 | 349 | 7.27 | 0.109 | +7.19 [+1.79, +13.69] | -0.014 [-0.180, +0.104] | gate better |
|  |  | ranking cut (group folds) | 3,073 | 44 | 0.92 | 0.204 | +0.83 [+0.04, +2.31]† | +0.081 [+0.015, +0.162]† | no resolved difference |
|  | POEM-monitor-style | cal-regret (group folds) | 4,461 | 1,126 | 23.46 | 0.748 | +23.38 [+13.25, +32.85] | +0.625 [+0.301, +0.958] | gate better |
|  |  | cal-few (group folds) | 345 | 13 | 0.27 | 11.196 | +0.19 [+0.00, +0.44] | +11.073 [+7.495, +14.642] | gate better |
|  |  | cal-10% (group folds) | 888 | 105 | 2.19 | 9.624 | +2.10 [+0.92, +3.65] | +9.501 [+6.433, +12.523] | gate better |
|  |  | ranking cut (group folds) | 3,073 | 408 | 8.50 | 2.085 | +8.42 [+4.35, +12.94] | +1.962 [+1.274, +2.742] | gate better |
|  | Average confidence | cal-regret (group folds) | 4,800 | 1,377 | 28.69 | 0.740 | +28.60 [+16.42, +40.04] | +0.617 [+0.203, +1.044] | gate better |
|  |  | cal-few (group folds) | 2,704 | 14 | 0.29 | 2.307 | +0.21 [+0.00, +0.60] | +2.184 [+0.063, +5.151]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,436 | 344 | 7.17 | 2.082 | +7.08 [+1.65, +13.71] | +1.959 [-0.100, +4.971] | gate better |
|  |  | ranking cut (group folds) | 3,073 | 83 | 1.73 | 2.038 | +1.65 [+0.29, +3.67]† | +1.915 [-0.135, +4.935] | no resolved difference |
|  | Difference of confidences | cal-regret (group folds) | 4,800 | 1,377 | 28.69 | 0.740 | +28.60 [+16.42, +40.04] | +0.617 [+0.203, +1.044] | gate better |
|  |  | cal-few (group folds) | 2,689 | 14 | 0.29 | 2.306 | +0.21 [-0.04, +0.65] | +2.183 [+0.081, +5.160]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,443 | 350 | 7.29 | 2.079 | +7.21 [+1.58, +14.10] | +1.956 [-0.105, +4.968] | gate better |
|  |  | ranking cut (group folds) | 3,073 | 82 | 1.71 | 2.038 | +1.62 [+0.19, +3.83]† | +1.915 [-0.134, +4.937] | no resolved difference |
|  | ATC, confidence, fitted temperature | cal-regret (group folds) | 4,800 | 1,377 | 28.69 | 0.740 | +28.60 [+16.42, +40.04] | +0.617 [+0.203, +1.044] | gate better |
|  |  | cal-few (group folds) | 2,693 | 11 | 0.23 | 2.313 | +0.15 [-0.04, +0.44] | +2.190 [+0.063, +5.165]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,435 | 348 | 7.25 | 2.082 | +7.17 [+1.71, +13.83] | +1.959 [-0.100, +4.970] | gate better |
|  |  | ranking cut (group folds) | 3,073 | 87 | 1.81 | 2.045 | +1.73 [+0.25, +3.69]† | +1.922 [-0.124, +4.941] | no resolved difference |
|  | ATC, entropy, fitted temperature | cal-regret (group folds) | 4,800 | 1,377 | 28.69 | 0.740 | +28.60 [+16.42, +40.04] | +0.617 [+0.203, +1.044] | gate better |
|  |  | cal-few (group folds) | 2,653 | 13 | 0.27 | 2.357 | +0.19 [+0.00, +0.54] | +2.234 [+0.106, +5.185]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,445 | 353 | 7.35 | 2.085 | +7.27 [+1.79, +14.15] | +1.962 [-0.098, +4.971] | gate better |
|  |  | ranking cut (group folds) | 3,073 | 87 | 1.81 | 2.048 | +1.73 [+0.21, +3.73]† | +1.925 [-0.119, +4.943] | no resolved difference |
|  | COT, fitted temperature | cal-regret (group folds) | 3,450 | 91 | 1.90 | 0.026 | +1.81 [+0.15, +4.21]† | -0.097 [-0.231, -0.009]† | no resolved difference |
|  |  | cal-few (group folds) | 3,093 | 14 | 0.29 | 0.131 | +0.21 [-0.04, +0.65] | +0.008 [-0.033, +0.051] | no resolved difference |
|  |  | cal-10% (group folds) | 3,802 | 386 | 8.04 | 0.089 | +7.96 [+1.69, +15.46] | -0.034 [-0.200, +0.084] | gate better |
|  |  | ranking cut (group folds) | 3,073 | 12 | 0.25 | 0.139 | +0.17 [-0.06, +0.56] | +0.016 [-0.032, +0.069] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | cal-regret (group folds) | 3,420 | 90 | 1.88 | 0.034 | +1.79 [+0.21, +4.50]† | -0.089 [-0.218, -0.007]† | no resolved difference |
|  |  | cal-few (group folds) | 2,786 | 12 | 0.25 | 0.451 | +0.17 [-0.06, +0.56] | +0.328 [+0.044, +0.744]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,797 | 384 | 8.00 | 0.096 | +7.92 [+1.71, +15.62] | -0.028 [-0.198, +0.099] | gate better |
|  |  | ranking cut (group folds) | 3,073 | 20 | 0.42 | 0.158 | +0.33 [-0.04, +1.00] | +0.035 [-0.042, +0.141] | no resolved difference |
| SAR | Gate, D1-group |  | 3,005 | 2 | 0.04 | 0.141 |  |  |  |
|  | Point rule |  | 3,408 | 102 | 2.12 | 0.034 | +2.08 [+0.35, +4.25]† | -0.107 [-0.218, -0.033]† | no resolved difference |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (group folds) | 4,797 | 1,399 | 29.15 | 0.969 | +29.10 [+17.73, +40.56] | +0.828 [+0.393, +1.267] | gate better |
|  |  | cal-few (group folds) | 1,746 | 11 | 0.23 | 4.951 | +0.19 [+0.08, +0.33] | +4.810 [+2.091, +7.978] | gate better |
|  |  | cal-10% (group folds) | 2,808 | 288 | 6.00 | 3.410 | +5.96 [+3.25, +8.81] | +3.269 [+0.809, +6.139] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 402 | 8.38 | 3.316 | +8.33 [+4.81, +12.02] | +3.175 [+0.773, +6.016] | gate better |
|  | MORPHEUS-style, entropy | cal-regret (group folds) | 3,401 | 233 | 4.85 | 0.234 | +4.81 [+1.73, +8.54] | +0.092 [+0.011, +0.172] | gate better |
|  |  | cal-few (group folds) | 761 | 12 | 0.25 | 8.627 | +0.21 [-0.02, +0.58] | +8.485 [+5.368, +11.734] | gate better |
|  |  | cal-10% (group folds) | 3,598 | 346 | 7.21 | 0.257 | +7.17 [+2.50, +12.69] | +0.116 [-0.009, +0.242] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 107 | 2.23 | 0.408 | +2.19 [+0.69, +4.35] | +0.267 [+0.100, +0.505] | gate better |
|  | MORPHEUS-style, geometry (appendix) | cal-regret (group folds) | 3,450 | 212 | 4.42 | 0.174 | +4.38 [+1.92, +7.33] | +0.033 [-0.059, +0.110] | gate better |
|  |  | cal-few (group folds) | 2,430 | 13 | 0.27 | 0.814 | +0.23 [+0.04, +0.46]† | +0.673 [+0.319, +1.049] | gate better |
|  |  | cal-10% (group folds) | 3,719 | 393 | 8.19 | 0.216 | +8.15 [+3.23, +14.00] | +0.074 [-0.061, +0.206] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 71 | 1.48 | 0.281 | +1.44 [+0.65, +2.33] | +0.140 [+0.062, +0.229] | gate better |
|  | MORPHEUS-style, geometry (text) | cal-regret (group folds) | 3,564 | 300 | 6.25 | 0.218 | +6.21 [+2.10, +11.98] | +0.076 [-0.052, +0.197] | gate better |
|  |  | cal-few (group folds) | 2,251 | 8 | 0.17 | 1.067 | +0.12 [-0.02, +0.29] | +0.926 [+0.386, +1.507] | gate better |
|  |  | cal-10% (group folds) | 3,691 | 386 | 8.04 | 0.235 | +8.00 [+2.75, +14.75] | +0.093 [-0.048, +0.240] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 112 | 2.33 | 0.369 | +2.29 [+0.56, +5.19]† | +0.228 [+0.102, +0.375] | gate better |
|  | POEM-monitor-style | cal-regret (group folds) | 4,263 | 1,006 | 20.96 | 0.918 | +20.92 [+12.75, +29.25] | +0.777 [+0.483, +1.074] | gate better |
|  |  | cal-few (group folds) | 373 | 11 | 0.23 | 10.760 | +0.19 [+0.00, +0.48] | +10.618 [+7.204, +14.007] | gate better |
|  |  | cal-10% (group folds) | 1,801 | 196 | 4.08 | 6.058 | +4.04 [+2.19, +6.19] | +5.917 [+3.987, +7.909] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 390 | 8.12 | 2.136 | +8.08 [+4.52, +12.31] | +1.995 [+1.324, +2.741] | gate better |
|  | Average confidence | cal-regret (group folds) | 4,795 | 1,399 | 29.15 | 0.974 | +29.10 [+17.73, +40.56] | +0.832 [+0.399, +1.271] | gate better |
|  |  | cal-few (group folds) | 2,504 | 15 | 0.31 | 2.559 | +0.27 [+0.00, +0.67] | +2.417 [+0.233, +5.196]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,411 | 355 | 7.40 | 2.041 | +7.35 [+2.12, +13.73] | +1.900 [-0.051, +4.721] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 82 | 1.71 | 2.080 | +1.67 [+0.23, +3.94]† | +1.939 [-0.078, +4.837] | no resolved difference |
|  | Difference of confidences | cal-regret (group folds) | 4,783 | 1,396 | 29.08 | 1.006 | +29.04 [+17.73, +40.46] | +0.865 [+0.444, +1.282] | gate better |
|  |  | cal-few (group folds) | 2,617 | 12 | 0.25 | 2.475 | +0.21 [+0.00, +0.60] | +2.334 [+0.194, +5.164]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,386 | 352 | 7.33 | 2.092 | +7.29 [+2.17, +13.42] | +1.950 [-0.013, +4.769] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 115 | 2.40 | 2.209 | +2.35 [+0.33, +5.23]† | +2.068 [+0.015, +4.952]† | no resolved difference |
|  | ATC, confidence, fitted temperature | cal-regret (group folds) | 4,800 | 1,399 | 29.15 | 0.953 | +29.10 [+17.73, +40.56] | +0.812 [+0.368, +1.259] | gate better |
|  |  | cal-few (group folds) | 2,594 | 14 | 0.29 | 2.407 | +0.25 [+0.02, +0.54]† | +2.265 [+0.070, +5.058]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,407 | 356 | 7.42 | 2.075 | +7.38 [+2.48, +13.23] | +1.934 [-0.059, +4.824] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 97 | 2.02 | 2.111 | +1.98 [+0.44, +4.10]† | +1.970 [-0.076, +4.888] | no resolved difference |
|  | ATC, entropy, fitted temperature | cal-regret (group folds) | 4,788 | 1,396 | 29.08 | 0.983 | +29.04 [+17.71, +40.46] | +0.842 [+0.419, +1.265] | gate better |
|  |  | cal-few (group folds) | 2,487 | 12 | 0.25 | 2.529 | +0.21 [+0.00, +0.52] | +2.388 [+0.191, +5.181]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,427 | 357 | 7.44 | 2.007 | +7.40 [+2.33, +13.44] | +1.865 [-0.069, +4.666] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 91 | 1.90 | 2.094 | +1.85 [+0.29, +3.79]† | +1.953 [-0.084, +4.881] | no resolved difference |
|  | COT, fitted temperature | cal-regret (group folds) | 3,381 | 94 | 1.96 | 0.040 | +1.92 [+0.23, +4.15]† | -0.101 [-0.211, -0.028]† | no resolved difference |
|  |  | cal-few (group folds) | 3,065 | 12 | 0.25 | 0.128 | +0.21 [+0.00, +0.60] | -0.013 [-0.051, +0.024] | no resolved difference |
|  |  | cal-10% (group folds) | 3,778 | 387 | 8.06 | 0.097 | +8.02 [+2.50, +14.54] | -0.045 [-0.183, +0.047] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 4 | 0.08 | 0.150 | +0.04 [-0.06, +0.19] | +0.008 [-0.027, +0.038] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | cal-regret (group folds) | 3,403 | 117 | 2.44 | 0.043 | +2.40 [+0.35, +5.75]† | -0.099 [-0.215, -0.024]† | no resolved difference |
|  |  | cal-few (group folds) | 2,744 | 13 | 0.27 | 0.427 | +0.23 [+0.00, +0.69] | +0.286 [+0.031, +0.642]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,782 | 389 | 8.10 | 0.104 | +8.06 [+2.56, +14.71] | -0.037 [-0.181, +0.063] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 29 | 0.60 | 0.179 | +0.56 [+0.00, +1.58] | +0.038 [-0.037, +0.136] | no resolved difference |

### ResNet-18: other forms, unseen type (gate D3)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. Inside one set (H33), ALine-S only compares clean accuracy. With separate lines for adapted and frozen models it also uses agreement on the shifted images.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D3 |  | 2,119 | 0 | 0.00 | 0.412 |  |  |  |
|  | Point rule |  | 2,732 | 108 | 2.25 | 0.058 | +2.25 [+0.54, +4.50]† | -0.354 [-0.614, -0.124] | other rule better |
|  | TTA/ALine-style, set H33 | native | 3,576 | 864 | 18.00 | 0.656 | +18.00 [+9.92, +26.52] | +0.244 [-0.082, +0.597] | gate better |
|  |  | cal-regret (a) | 2,592 | 91 | 1.90 | 0.119 | +1.90 [+0.19, +4.08]† | -0.293 [-0.513, -0.108] | other rule better |
|  |  | cal-few (a) | 2,401 | 19 | 0.40 | 0.158 | +0.40 [+0.00, +1.04] | -0.253 [-0.485, -0.058] | other rule better |
|  |  | cal-10% (a) | 2,985 | 319 | 6.65 | 0.188 | +6.65 [+3.04, +10.54] | -0.224 [-0.414, -0.065] | trade-off |
|  |  | ranking cut (a) | 2,119 | 0 | 0.00 | 0.409 | +0.00 [+0.00, +0.00] | -0.003 [-0.062, +0.056] | no resolved difference |
|  | TTA/ALine-style, set H97 | native | 4,027 | 1,315 | 27.40 | 1.303 | +27.40 [+16.62, +39.17] | +0.891 [+0.283, +1.547] | gate better |
|  |  | cal-regret (a) | 2,565 | 157 | 3.27 | 0.251 | +3.27 [+0.10, +6.60]† | -0.161 [-0.287, -0.056] | other rule better |
|  |  | cal-few (a) | 2,355 | 16 | 0.33 | 0.213 | +0.33 [+0.00, +0.94] | -0.199 [-0.389, -0.042] | other rule better |
|  |  | cal-10% (a) | 2,959 | 313 | 6.52 | 0.203 | +6.52 [+2.96, +10.40] | -0.209 [-0.380, -0.070] | trade-off |
|  |  | ranking cut (a) | 2,119 | 0 | 0.00 | 0.636 | +0.00 [+0.00, +0.00] | +0.224 [-0.087, +0.683] | no resolved difference |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | native | 991 | 2 | 0.04 | 5.383 | +0.04 [+0.00, +0.10] | +4.972 [+2.371, +7.917] | gate better |
|  |  | cal-regret (a) | 4,234 | 2,061 | 42.94 | 5.320 | +42.94 [+28.88, +56.71] | +4.908 [+3.038, +6.966] | gate better |
|  |  | cal-few (a) | 1,150 | 12 | 0.25 | 5.005 | +0.25 [+0.06, +0.50]† | +4.593 [+2.072, +7.471] | gate better |
|  |  | cal-10% (a) | 1,840 | 199 | 4.15 | 3.861 | +4.15 [+2.08, +6.44] | +3.449 [+1.158, +6.121] | gate better |
|  |  | ranking cut (a) | 2,119 | 336 | 7.00 | 3.558 | +7.00 [+4.19, +9.90] | +3.146 [+0.981, +5.712] | gate better |
|  | ALine-S-style, two lines (H32 and V) | native | 1,058 | 1 | 0.02 | 5.128 | +0.02 [+0.00, +0.06] | +4.716 [+2.239, +7.559] | gate better |
|  |  | cal-regret (a) | 3,923 | 1,501 | 31.27 | 2.694 | +31.27 [+22.33, +39.71] | +2.282 [+1.261, +3.522] | gate better |
|  |  | cal-few (a) | 1,402 | 15 | 0.31 | 4.302 | +0.31 [+0.08, +0.60] | +3.891 [+1.540, +6.614] | gate better |
|  |  | cal-10% (a) | 1,952 | 211 | 4.40 | 3.523 | +4.40 [+2.08, +6.85] | +3.111 [+0.891, +5.742] | gate better |
|  |  | ranking cut (a) | 2,119 | 302 | 6.29 | 3.351 | +6.29 [+3.56, +9.08] | +2.939 [+0.756, +5.530] | gate better |
|  | ALine-S-style, one set H33 (compares clean accuracy) | native | 0 | 0 | 0.00 | 9.776 | +0.00 [+0.00, +0.00] | +9.364 [+5.821, +12.948] | gate better |
|  |  | cal-regret (a) | 3,877 | 1,332 | 27.75 | 1.680 | +27.75 [+18.29, +36.65] | +1.268 [+0.509, +1.971] | gate better |
|  |  | cal-few (a) | 58 | 13 | 0.27 | 9.477 | +0.27 [+0.10, +0.46] | +9.065 [+5.672, +12.455] | gate better |
|  |  | cal-10% (a) | 21 | 2 | 0.04 | 9.636 | +0.04 [+0.00, +0.10] | +9.224 [+5.753, +12.707] | gate better |
|  |  | ranking cut (a) | 2,119 | 644 | 13.42 | 4.354 | +13.42 [+7.92, +18.62] | +3.943 [+2.479, +5.440] | gate better |
|  | ATC, confidence | native | 2,757 | 415 | 8.65 | 1.994 | +8.65 [+3.71, +14.73] | +1.582 [-0.157, +4.025] | gate better |
|  |  | cal-regret (a) | 2,718 | 426 | 8.88 | 2.145 | +8.88 [+3.69, +15.38] | +1.733 [-0.066, +4.160] | gate better |
|  |  | cal-few (a) | 1,747 | 21 | 0.44 | 2.686 | +0.44 [+0.00, +1.19] | +2.274 [+0.075, +4.931]† | no resolved difference |
|  |  | cal-10% (a) | 2,560 | 300 | 6.25 | 2.077 | +6.25 [+2.00, +11.90] | +1.666 [-0.142, +4.133] | gate better |
|  |  | ranking cut (a) | 2,119 | 77 | 1.60 | 2.215 | +1.60 [+0.35, +3.27]† | +1.803 [-0.160, +4.311] | no resolved difference |
|  | ATC, entropy | native | 2,849 | 473 | 9.85 | 1.947 | +9.85 [+4.62, +16.17] | +1.535 [-0.150, +3.904] | gate better |
|  |  | cal-regret (a) | 2,793 | 471 | 9.81 | 2.076 | +9.81 [+4.31, +16.42] | +1.664 [-0.088, +4.107] | gate better |
|  |  | cal-few (a) | 1,735 | 25 | 0.52 | 2.696 | +0.52 [+0.00, +1.48] | +2.284 [+0.093, +4.960]† | no resolved difference |
|  |  | cal-10% (a) | 2,563 | 298 | 6.21 | 2.048 | +6.21 [+1.96, +11.71] | +1.636 [-0.159, +4.115] | gate better |
|  |  | ranking cut (a) | 2,119 | 80 | 1.67 | 2.173 | +1.67 [+0.27, +3.54]† | +1.761 [-0.162, +4.279] | no resolved difference |
|  | COT | native | 3,639 | 927 | 19.31 | 0.672 | +19.31 [+11.33, +28.58] | +0.261 [-0.103, +0.678] | gate better |
|  |  | cal-regret (a) | 2,665 | 122 | 2.54 | 0.119 | +2.54 [+0.52, +5.33]† | -0.293 [-0.535, -0.089] | other rule better |
|  |  | cal-few (a) | 2,370 | 15 | 0.31 | 0.191 | +0.31 [+0.06, +0.62]† | -0.221 [-0.407, -0.069] | other rule better |
|  |  | cal-10% (a) | 3,020 | 335 | 6.98 | 0.185 | +6.98 [+2.71, +12.35] | -0.227 [-0.496, +0.027] | gate better |
|  |  | ranking cut (a) | 2,119 | 3 | 0.06 | 0.429 | +0.06 [+0.00, +0.19] | +0.017 [-0.066, +0.109] | no resolved difference |
|  | Nuclear norm | native | 3,804 | 1,092 | 22.75 | 0.914 | +22.75 [+13.42, +33.19] | +0.502 [+0.057, +1.009]† | gate better |
|  |  | cal-regret (a) | 2,755 | 215 | 4.48 | 0.197 | +4.48 [+0.92, +9.23]† | -0.215 [-0.452, +0.002] | no resolved difference |
|  |  | cal-few (a) | 2,288 | 16 | 0.33 | 0.284 | +0.33 [+0.04, +0.75]† | -0.127 [-0.281, -0.005]† | no resolved difference |
|  |  | cal-10% (a) | 2,982 | 321 | 6.69 | 0.211 | +6.69 [+2.17, +12.42] | -0.200 [-0.478, +0.085] | gate better |
|  |  | ranking cut (a) | 2,119 | 3 | 0.06 | 0.437 | +0.06 [+0.00, +0.19] | +0.026 [-0.090, +0.163] | no resolved difference |
|  | Average confidence, fitted temperature | native | 2,342 | 164 | 3.42 | 2.101 | +3.42 [+1.04, +6.35] | +1.689 [-0.197, +4.179] | gate better |
|  |  | cal-regret (a) | 2,798 | 533 | 11.10 | 2.231 | +11.10 [+5.00, +18.35] | +1.819 [+0.021, +4.234]† | gate better |
|  |  | cal-few (a) | 1,819 | 20 | 0.42 | 2.606 | +0.42 [+0.00, +1.08] | +2.194 [+0.005, +4.839]† | no resolved difference |
|  |  | cal-10% (a) | 2,535 | 294 | 6.12 | 2.091 | +6.12 [+2.12, +11.10] | +1.679 [-0.159, +4.158] | gate better |
|  |  | ranking cut (a) | 2,119 | 71 | 1.48 | 2.231 | +1.48 [+0.31, +3.02]† | +1.819 [-0.149, +4.343] | no resolved difference |
|  | Difference of confidences, fitted temperature | native | 2,217 | 111 | 2.31 | 2.193 | +2.31 [+0.65, +4.50] | +1.781 [-0.162, +4.298] | gate better |
|  |  | cal-regret (a) | 2,707 | 451 | 9.40 | 2.176 | +9.40 [+3.77, +16.42] | +1.764 [-0.048, +4.202] | gate better |
|  |  | cal-few (a) | 1,792 | 20 | 0.42 | 2.682 | +0.42 [+0.00, +1.15] | +2.270 [+0.085, +4.915]† | no resolved difference |
|  |  | cal-10% (a) | 2,510 | 286 | 5.96 | 2.108 | +5.96 [+2.08, +10.75] | +1.696 [-0.157, +4.176] | gate better |
|  |  | ranking cut (a) | 2,119 | 70 | 1.46 | 2.262 | +1.46 [+0.29, +3.02]† | +1.851 [-0.136, +4.379] | no resolved difference |
|  | Nuclear norm, fitted temperature | native | 2,851 | 171 | 3.56 | 0.064 | +3.56 [+1.17, +6.62] | -0.347 [-0.611, -0.111] | trade-off |
|  |  | cal-regret (a) | 2,792 | 139 | 2.90 | 0.069 | +2.90 [+0.75, +5.92]† | -0.343 [-0.613, -0.101] | other rule better |
|  |  | cal-few (a) | 2,412 | 38 | 0.79 | 0.207 | +0.79 [+0.00, +2.33] | -0.205 [-0.477, +0.058] | no resolved difference |
|  |  | cal-10% (a) | 3,046 | 345 | 7.19 | 0.138 | +7.19 [+2.81, +12.33] | -0.274 [-0.549, -0.022]† | gate better |
|  |  | ranking cut (a) | 2,119 | 0 | 0.00 | 0.441 | +0.00 [+0.00, +0.00] | +0.029 [-0.212, +0.285] | no resolved difference |
| EATA | Gate, D3 |  | 2,203 | 0 | 0.00 | 1.094 |  |  |  |
|  | Point rule |  | 3,449 | 203 | 4.23 | 0.115 | +4.23 [+0.33, +10.17]† | -0.980 [-1.665, -0.374] | other rule better |
|  | TTA/ALine-style, set H33 | native | 4,532 | 1,109 | 23.10 | 0.521 | +23.10 [+12.12, +34.23] | -0.574 [-1.401, +0.199] | gate better |
|  |  | cal-regret (a) | 3,613 | 222 | 4.62 | 0.096 | +4.62 [+0.48, +10.08]† | -0.998 [-1.640, -0.416] | other rule better |
|  |  | cal-few (a) | 2,777 | 22 | 0.46 | 1.650 | +0.46 [+0.00, +1.10] | +0.555 [-0.589, +1.963] | no resolved difference |
|  |  | cal-10% (a) | 3,902 | 482 | 10.04 | 0.132 | +10.04 [+2.38, +19.04] | -0.962 [-1.643, -0.358] | trade-off |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 2.921 | +0.00 [+0.00, +0.00] | +1.826 [-0.116, +4.117] | no resolved difference |
|  | TTA/ALine-style, set H97 | native | 4,513 | 1,090 | 22.71 | 0.504 | +22.71 [+11.65, +33.94] | -0.590 [-1.414, +0.181] | gate better |
|  |  | cal-regret (a) | 3,377 | 135 | 2.81 | 0.099 | +2.81 [+0.10, +7.67]† | -0.996 [-1.688, -0.383] | other rule better |
|  |  | cal-few (a) | 3,077 | 16 | 0.33 | 0.153 | +0.33 [+0.00, +0.98] | -0.942 [-1.623, -0.356] | other rule better |
|  |  | cal-10% (a) | 3,900 | 479 | 9.98 | 0.124 | +9.98 [+2.38, +18.94] | -0.970 [-1.651, -0.368] | trade-off |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 1.087 | +0.00 [+0.00, +0.00] | -0.008 [-0.339, +0.276] | no resolved difference |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | native | 2,238 | 54 | 1.12 | 3.938 | +1.12 [+0.46, +1.98] | +2.844 [+0.177, +6.062]† | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 1,949 | 17 | 0.35 | 4.516 | +0.35 [+0.06, +0.77]† | +3.422 [+0.637, +6.818]† | no resolved difference |
|  |  | cal-10% (a) | 2,954 | 313 | 6.52 | 3.113 | +6.52 [+3.12, +10.44] | +2.019 [-0.444, +4.988] | gate better |
|  |  | ranking cut (a) | 2,203 | 46 | 0.96 | 3.975 | +0.96 [+0.38, +1.75] | +2.881 [+0.198, +6.114]† | gate better |
|  | ALine-S-style, two lines (H32 and V) | native | 2,356 | 13 | 0.27 | 3.270 | +0.27 [+0.06, +0.52] | +2.176 [-0.422, +5.296] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 2,367 | 20 | 0.42 | 3.267 | +0.42 [+0.06, +0.94]† | +2.173 [-0.427, +5.294] | no resolved difference |
|  |  | cal-10% (a) | 3,172 | 344 | 7.17 | 2.712 | +7.17 [+2.79, +12.40] | +1.617 [-0.763, +4.538] | gate better |
|  |  | ranking cut (a) | 2,203 | 5 | 0.10 | 3.553 | +0.10 [+0.00, +0.23] | +2.458 [-0.244, +5.695] | no resolved difference |
|  | ALine-S-style, one set H33 (compares clean accuracy) | native | 0 | 0 | 0.00 | 12.788 | +0.00 [+0.00, +0.00] | +11.693 [+7.468, +15.841] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 15 | 15 | 0.31 | 12.798 | +0.31 [+0.02, +0.71]† | +11.704 [+7.475, +15.849] | gate better |
|  |  | cal-10% (a) | 0 | 0 | 0.00 | 12.788 | +0.00 [+0.00, +0.00] | +11.693 [+7.468, +15.841] | gate better |
|  |  | ranking cut (a) | 2,203 | 1,245 | 25.94 | 12.160 | +25.94 [+14.73, +36.79] | +11.066 [+6.899, +15.310] | gate better |
|  | ATC, confidence | native | 3,539 | 440 | 9.17 | 2.110 | +9.17 [+2.38, +17.19] | +1.015 [-1.113, +3.862] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 2,809 | 25 | 0.52 | 2.225 | +0.52 [+0.00, +1.54] | +1.130 [-1.018, +3.977] | no resolved difference |
|  |  | cal-10% (a) | 3,510 | 414 | 8.62 | 2.102 | +8.62 [+2.08, +16.54] | +1.007 [-1.124, +3.854] | gate better |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 3.073 | +0.00 [+0.00, +0.00] | +1.979 [-0.421, +4.930] | no resolved difference |
|  | ATC, entropy | native | 3,571 | 468 | 9.75 | 2.111 | +9.75 [+2.40, +18.50] | +1.017 [-1.104, +3.850] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 2,755 | 25 | 0.52 | 2.261 | +0.52 [+0.00, +1.54] | +1.167 [-0.982, +4.007] | no resolved difference |
|  |  | cal-10% (a) | 3,519 | 427 | 8.90 | 2.109 | +8.90 [+2.10, +17.29] | +1.015 [-1.115, +3.859] | gate better |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 3.052 | +0.00 [+0.00, +0.00] | +1.957 [-0.437, +4.915] | no resolved difference |
|  | COT | native | 4,284 | 861 | 17.94 | 0.338 | +17.94 [+8.31, +28.40] | -0.756 [-1.509, -0.082]† | gate better |
|  |  | cal-regret (a) | 3,395 | 116 | 2.42 | 0.069 | +2.42 [+0.21, +5.48]† | -1.025 [-1.703, -0.427] | other rule better |
|  |  | cal-few (a) | 3,036 | 27 | 0.56 | 0.186 | +0.56 [+0.00, +1.69] | -0.909 [-1.596, -0.320] | other rule better |
|  |  | cal-10% (a) | 3,885 | 468 | 9.75 | 0.122 | +9.75 [+2.21, +18.79] | -0.972 [-1.654, -0.367] | trade-off |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 1.093 | +0.00 [+0.00, +0.00] | -0.001 [-0.029, +0.027] | no resolved difference |
|  | Nuclear norm | native | 4,295 | 872 | 18.17 | 0.346 | +18.17 [+8.69, +28.44] | -0.749 [-1.502, -0.076]† | gate better |
|  |  | cal-regret (a) | 3,371 | 128 | 2.67 | 0.091 | +2.67 [+0.31, +6.29]† | -1.003 [-1.686, -0.403] | other rule better |
|  |  | cal-few (a) | 2,965 | 30 | 0.62 | 0.260 | +0.62 [+0.00, +1.88] | -0.834 [-1.477, -0.289] | other rule better |
|  |  | cal-10% (a) | 3,880 | 463 | 9.65 | 0.120 | +9.65 [+2.21, +18.52] | -0.975 [-1.655, -0.369] | trade-off |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 1.101 | +0.00 [+0.00, +0.00] | +0.007 [-0.037, +0.068] | no resolved difference |
|  | Average confidence, fitted temperature | native | 3,264 | 192 | 4.00 | 2.037 | +4.00 [+0.83, +8.00]† | +0.942 [-1.202, +3.807] | no resolved difference |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 2,856 | 20 | 0.42 | 2.158 | +0.42 [+0.00, +1.25] | +1.064 [-1.081, +3.915] | no resolved difference |
|  |  | cal-10% (a) | 3,532 | 432 | 9.00 | 2.100 | +9.00 [+2.04, +17.33] | +1.006 [-1.126, +3.852] | gate better |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 3.100 | +0.00 [+0.00, +0.00] | +2.005 [-0.422, +4.971] | no resolved difference |
|  | Difference of confidences, fitted temperature | native | 3,230 | 169 | 3.52 | 2.036 | +3.52 [+0.71, +7.06]† | +0.941 [-1.201, +3.806] | no resolved difference |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 2,871 | 21 | 0.44 | 2.144 | +0.44 [+0.00, +1.29] | +1.049 [-1.090, +3.898] | no resolved difference |
|  |  | cal-10% (a) | 3,525 | 427 | 8.90 | 2.103 | +8.90 [+2.04, +16.90] | +1.008 [-1.121, +3.855] | gate better |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 3.098 | +0.00 [+0.00, +0.00] | +2.004 [-0.431, +4.979] | no resolved difference |
|  | Nuclear norm, fitted temperature | native | 3,772 | 356 | 7.42 | 0.080 | +7.42 [+1.62, +14.29] | -1.014 [-1.686, -0.415] | trade-off |
|  |  | cal-regret (a) | 3,417 | 93 | 1.94 | 0.041 | +1.94 [+0.19, +4.33]† | -1.053 [-1.722, -0.452] | other rule better |
|  |  | cal-few (a) | 3,039 | 19 | 0.40 | 0.173 | +0.40 [+0.00, +1.19] | -0.922 [-1.603, -0.333] | other rule better |
|  |  | cal-10% (a) | 3,898 | 477 | 9.94 | 0.121 | +9.94 [+2.35, +18.90] | -0.973 [-1.653, -0.369] | trade-off |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 1.098 | +0.00 [+0.00, +0.00] | +0.004 [-0.066, +0.086] | no resolved difference |
| SAR | Gate, D3 |  | 2,264 | 0 | 0.00 | 0.961 |  |  |  |
|  | Point rule |  | 3,399 | 136 | 2.83 | 0.063 | +2.83 [+0.40, +6.27]† | -0.898 [-1.454, -0.399] | other rule better |
|  | TTA/ALine-style, set H33 | native | 4,579 | 1,178 | 24.54 | 0.694 | +24.54 [+14.52, +34.77] | -0.267 [-0.969, +0.392] | gate better |
|  |  | cal-regret (a) | 3,346 | 170 | 3.54 | 0.164 | +3.54 [+1.23, +6.73] | -0.797 [-1.350, -0.308] | trade-off |
|  |  | cal-few (a) | 2,617 | 14 | 0.29 | 0.496 | +0.29 [+0.08, +0.54] | -0.465 [-0.945, -0.080]† | gate better |
|  |  | cal-10% (a) | 3,855 | 464 | 9.67 | 0.197 | +9.67 [+3.38, +16.88] | -0.764 [-1.318, -0.270] | trade-off |
|  |  | ranking cut (a) | 2,264 | 0 | 0.00 | 1.246 | +0.00 [+0.00, +0.00] | +0.285 [-0.260, +0.991] | no resolved difference |
|  | TTA/ALine-style, set H97 | native | 4,505 | 1,104 | 23.00 | 0.596 | +23.00 [+13.56, +32.75] | -0.365 [-1.037, +0.258] | gate better |
|  |  | cal-regret (a) | 3,317 | 149 | 3.10 | 0.148 | +3.10 [+0.96, +6.00] | -0.813 [-1.374, -0.318] | trade-off |
|  |  | cal-few (a) | 2,810 | 13 | 0.27 | 0.310 | +0.27 [+0.06, +0.50] | -0.650 [-1.188, -0.204] | trade-off |
|  |  | cal-10% (a) | 3,851 | 454 | 9.46 | 0.173 | +9.46 [+3.19, +16.73] | -0.787 [-1.339, -0.292] | trade-off |
|  |  | ranking cut (a) | 2,264 | 0 | 0.00 | 1.090 | +0.00 [+0.00, +0.00] | +0.129 [-0.269, +0.536] | no resolved difference |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | native | 2,203 | 54 | 1.12 | 3.948 | +1.12 [+0.48, +1.96] | +2.987 [+0.454, +5.935]† | gate better |
|  |  | cal-regret (a) | 4,793 | 1,399 | 29.15 | 0.981 | +29.15 [+17.75, +40.60] | +0.020 [-0.785, +0.773] | gate better |
|  |  | cal-few (a) | 1,883 | 12 | 0.25 | 4.527 | +0.25 [+0.08, +0.46] | +3.566 [+0.938, +6.627] | gate better |
|  |  | cal-10% (a) | 2,874 | 313 | 6.52 | 3.345 | +6.52 [+3.58, +9.77] | +2.384 [+0.008, +5.213]† | gate better |
|  |  | ranking cut (a) | 2,264 | 72 | 1.50 | 3.868 | +1.50 [+0.67, +2.56] | +2.907 [+0.387, +5.849]† | gate better |
|  | ALine-S-style, two lines (H32 and V) | native | 2,280 | 7 | 0.15 | 3.482 | +0.15 [+0.02, +0.33]† | +2.521 [-0.001, +5.450] | no resolved difference |
|  |  | cal-regret (a) | 4,755 | 1,397 | 29.10 | 1.177 | +29.10 [+17.69, +40.60] | +0.216 [-0.666, +1.059] | gate better |
|  |  | cal-few (a) | 2,352 | 18 | 0.38 | 3.407 | +0.38 [+0.06, +0.77]† | +2.446 [-0.056, +5.358] | no resolved difference |
|  |  | cal-10% (a) | 3,076 | 330 | 6.88 | 2.894 | +6.88 [+3.54, +10.60] | +1.934 [-0.372, +4.699] | gate better |
|  |  | ranking cut (a) | 2,264 | 6 | 0.12 | 3.506 | +0.12 [+0.00, +0.27] | +2.545 [+0.037, +5.461]† | no resolved difference |
|  | ALine-S-style, one set H33 (compares clean accuracy) | native | 0 | 0 | 0.00 | 12.553 | +0.00 [+0.00, +0.00] | +11.592 [+7.531, +15.647] | gate better |
|  |  | cal-regret (a) | 4,795 | 1,395 | 29.06 | 0.939 | +29.06 [+17.67, +40.54] | -0.022 [-0.822, +0.728] | gate better |
|  |  | cal-few (a) | 20 | 15 | 0.31 | 12.555 | +0.31 [+0.06, +0.65]† | +11.594 [+7.536, +15.647] | gate better |
|  |  | cal-10% (a) | 0 | 0 | 0.00 | 12.553 | +0.00 [+0.00, +0.00] | +11.592 [+7.531, +15.647] | gate better |
|  |  | ranking cut (a) | 2,264 | 838 | 17.46 | 8.738 | +17.46 [+9.42, +25.81] | +7.777 [+4.593, +11.104] | gate better |
|  | ATC, confidence | native | 3,477 | 411 | 8.56 | 2.072 | +8.56 [+3.12, +15.04] | +1.111 [-0.921, +3.818] | gate better |
|  |  | cal-regret (a) | 4,746 | 1,398 | 29.12 | 1.243 | +29.12 [+17.73, +40.58] | +0.282 [-0.677, +1.242] | gate better |
|  |  | cal-few (a) | 2,614 | 25 | 0.52 | 2.460 | +0.52 [+0.00, +1.44] | +1.499 [-0.668, +4.247] | no resolved difference |
|  |  | cal-10% (a) | 3,445 | 388 | 8.08 | 2.082 | +8.08 [+2.50, +14.83] | +1.121 [-0.923, +3.838] | gate better |
|  |  | ranking cut (a) | 2,264 | 3 | 0.06 | 2.907 | +0.06 [+0.00, +0.19] | +1.947 [-0.347, +4.713] | no resolved difference |
|  | ATC, entropy | native | 3,489 | 408 | 8.50 | 2.005 | +8.50 [+2.69, +15.40] | +1.045 [-0.932, +3.675] | gate better |
|  |  | cal-regret (a) | 4,742 | 1,398 | 29.12 | 1.268 | +29.12 [+17.73, +40.58] | +0.307 [-0.674, +1.305] | gate better |
|  |  | cal-few (a) | 2,640 | 19 | 0.40 | 2.342 | +0.40 [+0.00, +1.00] | +1.381 [-0.738, +4.128] | no resolved difference |
|  |  | cal-10% (a) | 3,471 | 406 | 8.46 | 2.053 | +8.46 [+2.33, +15.92] | +1.092 [-0.909, +3.756] | gate better |
|  |  | ranking cut (a) | 2,264 | 4 | 0.08 | 2.858 | +0.08 [+0.00, +0.23] | +1.897 [-0.370, +4.649] | no resolved difference |
|  | COT | native | 4,115 | 716 | 14.92 | 0.253 | +14.92 [+7.88, +22.69] | -0.707 [-1.308, -0.162] | trade-off |
|  |  | cal-regret (a) | 3,373 | 109 | 2.27 | 0.051 | +2.27 [+0.08, +6.02]† | -0.910 [-1.464, -0.412] | other rule better |
|  |  | cal-few (a) | 3,070 | 43 | 0.90 | 0.146 | +0.90 [+0.00, +2.67] | -0.815 [-1.359, -0.329] | other rule better |
|  |  | cal-10% (a) | 3,804 | 411 | 8.56 | 0.109 | +8.56 [+2.42, +15.85] | -0.851 [-1.413, -0.345] | trade-off |
|  |  | ranking cut (a) | 2,264 | 0 | 0.00 | 0.957 | +0.00 [+0.00, +0.00] | -0.003 [-0.060, +0.042] | no resolved difference |
|  | Nuclear norm | native | 4,134 | 735 | 15.31 | 0.270 | +15.31 [+8.23, +23.17] | -0.691 [-1.291, -0.147] | trade-off |
|  |  | cal-regret (a) | 3,400 | 120 | 2.50 | 0.051 | +2.50 [+0.19, +6.10]† | -0.909 [-1.468, -0.407] | other rule better |
|  |  | cal-few (a) | 3,003 | 41 | 0.85 | 0.198 | +0.85 [+0.00, +2.52] | -0.763 [-1.300, -0.285] | other rule better |
|  |  | cal-10% (a) | 3,806 | 412 | 8.58 | 0.112 | +8.58 [+2.35, +16.00] | -0.849 [-1.409, -0.348] | trade-off |
|  |  | ranking cut (a) | 2,264 | 0 | 0.00 | 0.969 | +0.00 [+0.00, +0.00] | +0.008 [-0.054, +0.072] | no resolved difference |
|  | Average confidence, fitted temperature | native | 3,222 | 223 | 4.65 | 2.126 | +4.65 [+1.06, +8.96] | +1.166 [-0.914, +3.911] | gate better |
|  |  | cal-regret (a) | 4,750 | 1,398 | 29.12 | 1.214 | +29.12 [+17.73, +40.58] | +0.253 [-0.678, +1.168] | gate better |
|  |  | cal-few (a) | 2,755 | 17 | 0.35 | 2.333 | +0.35 [+0.00, +0.92] | +1.372 [-0.761, +4.128] | no resolved difference |
|  |  | cal-10% (a) | 3,428 | 386 | 8.04 | 2.114 | +8.04 [+2.25, +14.96] | +1.154 [-0.884, +3.842] | gate better |
|  |  | ranking cut (a) | 2,264 | 0 | 0.00 | 2.938 | +0.00 [+0.00, +0.00] | +1.977 [-0.294, +4.714] | no resolved difference |
|  | Difference of confidences, fitted temperature | native | 3,186 | 203 | 4.23 | 2.130 | +4.23 [+1.02, +8.10] | +1.170 [-0.919, +3.921] | gate better |
|  |  | cal-regret (a) | 4,741 | 1,398 | 29.12 | 1.273 | +29.12 [+17.73, +40.58] | +0.312 [-0.674, +1.319] | gate better |
|  |  | cal-few (a) | 2,804 | 25 | 0.52 | 2.277 | +0.52 [+0.00, +1.42] | +1.317 [-0.805, +4.075] | no resolved difference |
|  |  | cal-10% (a) | 3,409 | 369 | 7.69 | 2.103 | +7.69 [+2.17, +14.33] | +1.142 [-0.893, +3.833] | gate better |
|  |  | ranking cut (a) | 2,264 | 0 | 0.00 | 2.933 | +0.00 [+0.00, +0.00] | +1.972 [-0.290, +4.712] | no resolved difference |
|  | Nuclear norm, fitted temperature | native | 3,686 | 305 | 6.35 | 0.069 | +6.35 [+1.60, +11.98] | -0.892 [-1.448, -0.390] | trade-off |
|  |  | cal-regret (a) | 3,393 | 108 | 2.25 | 0.048 | +2.25 [+0.31, +4.90]† | -0.913 [-1.471, -0.410] | other rule better |
|  |  | cal-few (a) | 3,092 | 26 | 0.54 | 0.128 | +0.54 [+0.00, +1.56] | -0.833 [-1.388, -0.337] | other rule better |
|  |  | cal-10% (a) | 3,790 | 401 | 8.35 | 0.106 | +8.35 [+2.46, +15.40] | -0.855 [-1.415, -0.351] | trade-off |
|  |  | ranking cut (a) | 2,264 | 0 | 0.00 | 0.966 | +0.00 [+0.00, +0.00] | +0.005 [-0.130, +0.106] | no resolved difference |

### ResNet-18: other forms, types represented (gate D1)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. Inside one set (H33), ALine-S only compares clean accuracy. With separate lines for adapted and frozen models it also uses agreement on the shifted images.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D1 |  | 2,379 | 2 | 0.04 | 0.152 |  |  |  |
|  | Point rule |  | 2,725 | 82 | 1.71 | 0.037 | +1.67 [+0.56, +2.98] | -0.114 [-0.197, -0.045] | trade-off |
|  | TTA/ALine-style, set H33 | cal-regret (b) | 2,619 | 94 | 1.96 | 0.101 | +1.92 [+0.42, +3.79]† | -0.050 [-0.120, +0.009] | no resolved difference |
|  |  | cal-few (b) | 2,393 | 11 | 0.23 | 0.155 | +0.19 [-0.04, +0.50] | +0.003 [-0.069, +0.084] | no resolved difference |
|  |  | cal-10% (b) | 2,968 | 300 | 6.25 | 0.172 | +6.21 [+2.85, +9.88] | +0.020 [-0.104, +0.144] | gate better |
|  |  | ranking cut (b) | 2,379 | 9 | 0.19 | 0.161 | +0.15 [-0.06, +0.40] | +0.009 [-0.058, +0.087] | no resolved difference |
|  | TTA/ALine-style, set H97 | cal-regret (b) | 2,599 | 109 | 2.27 | 0.144 | +2.23 [+0.29, +4.65]† | -0.008 [-0.065, +0.055] | no resolved difference |
|  |  | cal-few (b) | 2,338 | 11 | 0.23 | 0.234 | +0.19 [-0.04, +0.56] | +0.083 [-0.016, +0.208] | no resolved difference |
|  |  | cal-10% (b) | 2,943 | 297 | 6.19 | 0.192 | +6.15 [+2.75, +9.92] | +0.041 [-0.075, +0.165] | gate better |
|  |  | ranking cut (b) | 2,379 | 21 | 0.44 | 0.208 | +0.40 [-0.04, +1.00] | +0.056 [-0.020, +0.147] | no resolved difference |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | cal-regret (b) | 4,745 | 2,061 | 42.94 | 2.991 | +42.90 [+29.33, +56.08] | +2.839 [+1.881, +3.770] | gate better |
|  |  | cal-few (b) | 1,139 | 11 | 0.23 | 4.982 | +0.19 [+0.04, +0.40]† | +4.831 [+2.288, +7.729] | gate better |
|  |  | cal-10% (b) | 1,825 | 185 | 3.85 | 3.828 | +3.81 [+1.96, +5.85] | +3.677 [+1.374, +6.389] | gate better |
|  |  | ranking cut (b) | 2,379 | 533 | 11.10 | 3.539 | +11.06 [+7.04, +15.12] | +3.388 [+1.285, +5.923] | gate better |
|  | ALine-S-style, two lines (H32 and V) | cal-regret (b) | 3,871 | 1,437 | 29.94 | 2.472 | +29.90 [+21.46, +37.77] | +2.320 [+1.446, +3.399] | gate better |
|  |  | cal-few (b) | 1,353 | 12 | 0.25 | 4.410 | +0.21 [+0.04, +0.44]† | +4.259 [+1.886, +7.008] | gate better |
|  |  | cal-10% (b) | 1,938 | 198 | 4.12 | 3.502 | +4.08 [+2.02, +6.31] | +3.350 [+1.116, +6.013] | gate better |
|  |  | ranking cut (b) | 2,379 | 482 | 10.04 | 3.266 | +10.00 [+6.15, +13.92] | +3.114 [+0.962, +5.679] | gate better |
|  | ALine-S-style, one set H33 (compares clean accuracy) | cal-regret (b) | 3,847 | 1,311 | 27.31 | 1.658 | +27.27 [+17.90, +36.08] | +1.507 [+0.944, +2.050] | gate better |
|  |  | cal-few (b) | 54 | 11 | 0.23 | 9.482 | +0.19 [+0.04, +0.35] | +9.330 [+5.926, +12.723] | gate better |
|  |  | cal-10% (b) | 49 | 13 | 0.27 | 9.527 | +0.23 [+0.04, +0.48]† | +9.375 [+5.950, +12.787] | gate better |
|  |  | ranking cut (b) | 2,379 | 764 | 15.92 | 4.070 | +15.88 [+9.58, +21.81] | +3.919 [+2.638, +5.210] | gate better |
|  | ATC, confidence | cal-regret (b) | 2,727 | 405 | 8.44 | 2.036 | +8.40 [+3.71, +14.25] | +1.885 [+0.114, +4.407]† | gate better |
|  |  | cal-few (b) | 1,710 | 11 | 0.23 | 2.718 | +0.19 [-0.02, +0.50] | +2.567 [+0.329, +5.289]† | no resolved difference |
|  |  | cal-10% (b) | 2,523 | 258 | 5.38 | 2.023 | +5.33 [+2.02, +9.48] | +1.871 [+0.053, +4.408]† | gate better |
|  |  | ranking cut (b) | 2,379 | 170 | 3.54 | 2.044 | +3.50 [+1.12, +6.44] | +1.893 [+0.024, +4.417]† | gate better |
|  | ATC, entropy | cal-regret (b) | 2,710 | 381 | 7.94 | 1.968 | +7.90 [+3.46, +13.33] | +1.816 [+0.086, +4.302]† | gate better |
|  |  | cal-few (b) | 1,693 | 13 | 0.27 | 2.756 | +0.23 [-0.02, +0.65] | +2.604 [+0.358, +5.348]† | no resolved difference |
|  |  | cal-10% (b) | 2,542 | 260 | 5.42 | 1.982 | +5.38 [+1.83, +9.75] | +1.830 [+0.044, +4.364]† | gate better |
|  |  | ranking cut (b) | 2,379 | 179 | 3.73 | 2.042 | +3.69 [+1.12, +6.90] | +1.890 [+0.036, +4.424]† | gate better |
|  | COT | cal-regret (b) | 2,713 | 126 | 2.62 | 0.090 | +2.58 [+0.67, +5.08] | -0.062 [-0.130, -0.000]† | gate better |
|  |  | cal-few (b) | 2,343 | 12 | 0.25 | 0.217 | +0.21 [+0.02, +0.50]† | +0.065 [-0.011, +0.157] | no resolved difference |
|  |  | cal-10% (b) | 2,994 | 308 | 6.42 | 0.160 | +6.38 [+2.67, +10.94] | +0.008 [-0.116, +0.137] | gate better |
|  |  | ranking cut (b) | 2,379 | 16 | 0.33 | 0.184 | +0.29 [+0.06, +0.58]† | +0.033 [-0.043, +0.120] | no resolved difference |
|  | Nuclear norm | cal-regret (b) | 2,709 | 166 | 3.46 | 0.143 | +3.42 [+0.77, +6.85]† | -0.009 [-0.073, +0.058] | no resolved difference |
|  |  | cal-few (b) | 2,253 | 13 | 0.27 | 0.324 | +0.23 [+0.04, +0.48]† | +0.172 [+0.023, +0.359]† | no resolved difference |
|  |  | cal-10% (b) | 2,958 | 299 | 6.23 | 0.184 | +6.19 [+2.17, +11.21] | +0.032 [-0.106, +0.191] | gate better |
|  |  | ranking cut (b) | 2,379 | 32 | 0.67 | 0.223 | +0.62 [+0.08, +1.38]† | +0.071 [-0.032, +0.210] | no resolved difference |
|  | Average confidence, fitted temperature | cal-regret (b) | 2,760 | 449 | 9.35 | 2.050 | +9.31 [+4.12, +15.56] | +1.899 [+0.128, +4.412]† | gate better |
|  |  | cal-few (b) | 1,792 | 12 | 0.25 | 2.629 | +0.21 [-0.06, +0.65] | +2.477 [+0.254, +5.167]† | no resolved difference |
|  |  | cal-10% (b) | 2,513 | 262 | 5.46 | 2.041 | +5.42 [+2.08, +9.42] | +1.889 [+0.050, +4.431]† | gate better |
|  |  | ranking cut (b) | 2,379 | 186 | 3.88 | 2.092 | +3.83 [+1.23, +7.12] | +1.940 [+0.046, +4.488]† | gate better |
|  | Difference of confidences, fitted temperature | cal-regret (b) | 2,819 | 516 | 10.75 | 2.103 | +10.71 [+5.08, +17.27] | +1.951 [+0.205, +4.405]† | gate better |
|  |  | cal-few (b) | 1,763 | 13 | 0.27 | 2.700 | +0.23 [-0.06, +0.60] | +2.548 [+0.346, +5.225]† | no resolved difference |
|  |  | cal-10% (b) | 2,482 | 257 | 5.35 | 2.074 | +5.31 [+2.00, +9.27] | +1.923 [+0.060, +4.465]† | gate better |
|  |  | ranking cut (b) | 2,379 | 194 | 4.04 | 2.105 | +4.00 [+1.42, +7.17] | +1.953 [+0.059, +4.518]† | gate better |
|  | Nuclear norm, fitted temperature | cal-regret (b) | 2,789 | 139 | 2.90 | 0.072 | +2.85 [+0.81, +5.58] | -0.080 [-0.183, +0.017] | gate better |
|  |  | cal-few (b) | 2,369 | 9 | 0.19 | 0.202 | +0.15 [-0.06, +0.48] | +0.050 [-0.075, +0.201] | no resolved difference |
|  |  | cal-10% (b) | 3,006 | 307 | 6.40 | 0.118 | +6.35 [+2.56, +10.71] | -0.034 [-0.144, +0.074] | gate better |
|  |  | ranking cut (b) | 2,379 | 13 | 0.27 | 0.200 | +0.23 [-0.04, +0.69] | +0.048 [-0.079, +0.204] | no resolved difference |
| EATA | Gate, D1 |  | 3,063 | 3 | 0.06 | 0.127 |  |  |  |
|  | Point rule |  | 3,460 | 106 | 2.21 | 0.032 | +2.15 [+0.31, +4.52]† | -0.095 [-0.231, -0.005]† | no resolved difference |
|  | TTA/ALine-style, set H33 | cal-regret (b) | 3,574 | 188 | 3.92 | 0.074 | +3.85 [+0.56, +8.90]† | -0.053 [-0.220, +0.075] | no resolved difference |
|  |  | cal-few (b) | 2,724 | 11 | 0.23 | 1.691 | +0.17 [+0.00, +0.38] | +1.564 [+0.186, +3.220]† | no resolved difference |
|  |  | cal-10% (b) | 3,792 | 383 | 7.98 | 0.103 | +7.92 [+2.00, +15.06] | -0.024 [-0.199, +0.109] | gate better |
|  |  | ranking cut (b) | 3,063 | 56 | 1.17 | 0.984 | +1.10 [+0.04, +2.92]† | +0.857 [+0.035, +1.944]† | no resolved difference |
|  | TTA/ALine-style, set H97 | cal-regret (b) | 3,519 | 145 | 3.02 | 0.038 | +2.96 [+0.25, +7.69]† | -0.089 [-0.242, +0.022] | no resolved difference |
|  |  | cal-few (b) | 3,035 | 13 | 0.27 | 0.169 | +0.21 [+0.00, +0.56] | +0.043 [-0.024, +0.150] | no resolved difference |
|  |  | cal-10% (b) | 3,799 | 384 | 8.00 | 0.097 | +7.94 [+2.06, +15.08] | -0.030 [-0.203, +0.098] | gate better |
|  |  | ranking cut (b) | 3,063 | 12 | 0.25 | 0.154 | +0.19 [+0.00, +0.54] | +0.028 [-0.041, +0.132] | no resolved difference |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 1,897 | 11 | 0.23 | 4.650 | +0.17 [-0.04, +0.46] | +4.523 [+1.701, +7.930] | gate better |
|  |  | cal-10% (b) | 2,924 | 298 | 6.21 | 3.112 | +6.15 [+3.02, +9.69] | +2.986 [+0.418, +5.974]† | gate better |
|  |  | ranking cut (b) | 3,063 | 371 | 7.73 | 3.031 | +7.67 [+3.98, +11.65] | +2.905 [+0.398, +5.870]† | gate better |
|  | ALine-S-style, two lines (H32 and V) | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 2,346 | 13 | 0.27 | 3.345 | +0.21 [+0.00, +0.48] | +3.218 [+0.496, +6.244]† | no resolved difference |
|  |  | cal-10% (b) | 3,119 | 314 | 6.54 | 2.719 | +6.48 [+2.73, +10.88] | +2.592 [+0.130, +5.576]† | gate better |
|  |  | ranking cut (b) | 3,063 | 281 | 5.85 | 2.733 | +5.79 [+2.33, +9.85] | +2.606 [+0.117, +5.603]† | gate better |
|  | ALine-S-style, one set H33 (compares clean accuracy) | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 8 | 8 | 0.17 | 12.793 | +0.10 [-0.10, +0.33] | +12.666 [+8.533, +16.730] | gate better |
|  |  | cal-10% (b) | 0 | 0 | 0.00 | 12.788 | -0.06 [-0.17, +0.00] | +12.661 [+8.525, +16.722] | gate better |
|  |  | ranking cut (b) | 3,063 | 1,330 | 27.71 | 9.343 | +27.65 [+15.77, +38.88] | +9.216 [+5.822, +12.816] | gate better |
|  | ATC, confidence | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 2,704 | 10 | 0.21 | 2.300 | +0.15 [-0.04, +0.46] | +2.173 [+0.044, +5.141]† | no resolved difference |
|  |  | cal-10% (b) | 3,438 | 349 | 7.27 | 2.082 | +7.21 [+1.77, +13.90] | +1.955 [-0.105, +4.967] | gate better |
|  |  | ranking cut (b) | 3,063 | 83 | 1.73 | 2.053 | +1.67 [+0.23, +3.71]† | +1.927 [-0.122, +4.946] | no resolved difference |
|  | ATC, entropy | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 2,691 | 14 | 0.29 | 2.320 | +0.23 [+0.00, +0.62] | +2.193 [+0.062, +5.149]† | no resolved difference |
|  |  | cal-10% (b) | 3,442 | 353 | 7.35 | 2.085 | +7.29 [+1.69, +14.06] | +1.958 [-0.101, +4.969] | gate better |
|  |  | ranking cut (b) | 3,063 | 80 | 1.67 | 2.044 | +1.60 [+0.21, +3.38]† | +1.917 [-0.128, +4.933] | no resolved difference |
|  | COT | cal-regret (b) | 3,447 | 106 | 2.21 | 0.036 | +2.15 [+0.27, +4.71]† | -0.091 [-0.214, -0.009]† | no resolved difference |
|  |  | cal-few (b) | 2,996 | 10 | 0.21 | 0.200 | +0.15 [-0.06, +0.50] | +0.074 [-0.021, +0.190] | no resolved difference |
|  |  | cal-10% (b) | 3,800 | 384 | 8.00 | 0.092 | +7.94 [+1.58, +15.67] | -0.034 [-0.199, +0.083] | gate better |
|  |  | ranking cut (b) | 3,063 | 15 | 0.31 | 0.152 | +0.25 [-0.06, +0.81] | +0.026 [-0.051, +0.125] | no resolved difference |
|  | Nuclear norm | cal-regret (b) | 3,446 | 111 | 2.31 | 0.040 | +2.25 [+0.42, +4.73]† | -0.087 [-0.214, -0.003]† | no resolved difference |
|  |  | cal-few (b) | 2,905 | 10 | 0.21 | 0.296 | +0.15 [-0.06, +0.50] | +0.169 [+0.009, +0.365]† | no resolved difference |
|  |  | cal-10% (b) | 3,802 | 386 | 8.04 | 0.097 | +7.98 [+1.73, +15.58] | -0.030 [-0.196, +0.090] | gate better |
|  |  | ranking cut (b) | 3,063 | 16 | 0.33 | 0.159 | +0.27 [-0.06, +0.88] | +0.032 [-0.042, +0.126] | no resolved difference |
|  | Average confidence, fitted temperature | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 2,784 | 12 | 0.25 | 2.242 | +0.19 [-0.04, +0.58] | +2.115 [+0.000, +5.081]† | no resolved difference |
|  |  | cal-10% (b) | 3,440 | 343 | 7.15 | 2.073 | +7.08 [+1.60, +13.65] | +1.946 [-0.116, +4.959] | gate better |
|  |  | ranking cut (b) | 3,063 | 57 | 1.19 | 2.025 | +1.12 [+0.17, +2.50]† | +1.898 [-0.157, +4.920] | no resolved difference |
|  | Difference of confidences, fitted temperature | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 2,780 | 12 | 0.25 | 2.239 | +0.19 [+0.00, +0.54] | +2.112 [+0.004, +5.083]† | no resolved difference |
|  |  | cal-10% (b) | 3,445 | 349 | 7.27 | 2.077 | +7.21 [+1.73, +13.81] | +1.950 [-0.112, +4.962] | gate better |
|  |  | ranking cut (b) | 3,063 | 65 | 1.35 | 2.031 | +1.29 [+0.21, +2.75]† | +1.904 [-0.150, +4.922] | no resolved difference |
|  | Nuclear norm, fitted temperature | cal-regret (b) | 3,419 | 76 | 1.58 | 0.028 | +1.52 [+0.21, +3.25]† | -0.099 [-0.233, -0.010]† | no resolved difference |
|  |  | cal-few (b) | 3,024 | 11 | 0.23 | 0.177 | +0.17 [-0.04, +0.52] | +0.050 [-0.023, +0.138] | no resolved difference |
|  |  | cal-10% (b) | 3,799 | 381 | 7.94 | 0.087 | +7.88 [+1.79, +15.12] | -0.039 [-0.204, +0.077] | gate better |
|  |  | ranking cut (b) | 3,063 | 13 | 0.27 | 0.148 | +0.21 [-0.06, +0.69] | +0.021 [-0.037, +0.082] | no resolved difference |
| SAR | Gate, D1 |  | 2,977 | 2 | 0.04 | 0.154 |  |  |  |
|  | Point rule |  | 3,388 | 92 | 1.92 | 0.033 | +1.88 [+0.46, +3.67] | -0.120 [-0.242, -0.038]† | gate better |
|  | TTA/ALine-style, set H33 | cal-regret (b) | 3,413 | 161 | 3.35 | 0.108 | +3.31 [+1.23, +6.27] | -0.045 [-0.148, +0.023] | gate better |
|  |  | cal-few (b) | 2,583 | 11 | 0.23 | 0.557 | +0.19 [+0.06, +0.33] | +0.403 [+0.140, +0.712] | gate better |
|  |  | cal-10% (b) | 3,750 | 383 | 7.98 | 0.172 | +7.94 [+3.06, +13.38] | +0.018 [-0.130, +0.127] | gate better |
|  |  | ranking cut (b) | 2,977 | 38 | 0.79 | 0.216 | +0.75 [+0.33, +1.19] | +0.063 [+0.007, +0.142]† | gate better |
|  | TTA/ALine-style, set H97 | cal-regret (b) | 3,408 | 146 | 3.04 | 0.089 | +3.00 [+1.02, +5.71] | -0.065 [-0.176, +0.010] | gate better |
|  |  | cal-few (b) | 2,747 | 12 | 0.25 | 0.366 | +0.21 [+0.06, +0.38] | +0.213 [+0.050, +0.418]† | gate better |
|  |  | cal-10% (b) | 3,772 | 388 | 8.08 | 0.148 | +8.04 [+2.96, +13.83] | -0.005 [-0.159, +0.099] | gate better |
|  |  | ranking cut (b) | 2,977 | 22 | 0.46 | 0.191 | +0.42 [+0.15, +0.71] | +0.038 [-0.020, +0.118] | gate better |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | cal-regret (b) | 4,800 | 1,399 | 29.15 | 0.953 | +29.10 [+17.73, +40.56] | +0.800 [+0.354, +1.250] | gate better |
|  |  | cal-few (b) | 1,777 | 11 | 0.23 | 4.812 | +0.19 [+0.04, +0.38]† | +4.659 [+1.976, +7.806] | gate better |
|  |  | cal-10% (b) | 2,829 | 289 | 6.02 | 3.353 | +5.98 [+3.35, +8.81] | +3.199 [+0.764, +6.065] | gate better |
|  |  | ranking cut (b) | 2,977 | 375 | 7.81 | 3.290 | +7.77 [+4.46, +11.25] | +3.137 [+0.744, +5.978] | gate better |
|  | ALine-S-style, two lines (H32 and V) | cal-regret (b) | 4,779 | 1,394 | 29.04 | 1.014 | +29.00 [+17.65, +40.46] | +0.860 [+0.436, +1.284] | gate better |
|  |  | cal-few (b) | 2,313 | 11 | 0.23 | 3.435 | +0.19 [+0.04, +0.38]† | +3.281 [+0.682, +6.171] | gate better |
|  |  | cal-10% (b) | 3,040 | 307 | 6.40 | 2.886 | +6.35 [+3.23, +9.83] | +2.732 [+0.329, +5.593]† | gate better |
|  |  | ranking cut (b) | 2,977 | 264 | 5.50 | 2.923 | +5.46 [+2.58, +8.81] | +2.770 [+0.331, +5.635]† | gate better |
|  | ALine-S-style, one set H33 (compares clean accuracy) | cal-regret (b) | 4,793 | 1,397 | 29.10 | 0.955 | +29.06 [+17.69, +40.50] | +0.801 [+0.356, +1.252] | gate better |
|  |  | cal-few (b) | 19 | 12 | 0.25 | 12.550 | +0.21 [+0.00, +0.48] | +12.396 [+8.371, +16.329] | gate better |
|  |  | cal-10% (b) | 4 | 4 | 0.08 | 12.554 | +0.04 [-0.06, +0.17] | +12.401 [+8.372, +16.331] | gate better |
|  |  | ranking cut (b) | 2,977 | 931 | 19.40 | 6.220 | +19.35 [+10.77, +28.21] | +6.067 [+3.806, +8.468] | gate better |
|  | ATC, confidence | cal-regret (b) | 4,799 | 1,398 | 29.12 | 0.948 | +29.08 [+17.71, +40.50] | +0.794 [+0.351, +1.241] | gate better |
|  |  | cal-few (b) | 2,505 | 13 | 0.27 | 2.558 | +0.23 [+0.00, +0.56] | +2.405 [+0.132, +5.266]† | no resolved difference |
|  |  | cal-10% (b) | 3,401 | 352 | 7.33 | 2.065 | +7.29 [+2.54, +12.94] | +1.912 [-0.076, +4.792] | gate better |
|  |  | ranking cut (b) | 2,977 | 83 | 1.73 | 2.115 | +1.69 [+0.27, +3.79]† | +1.961 [-0.088, +4.877] | no resolved difference |
|  | ATC, entropy | cal-regret (b) | 4,796 | 1,397 | 29.10 | 0.951 | +29.06 [+17.71, +40.48] | +0.798 [+0.358, +1.237] | gate better |
|  |  | cal-few (b) | 2,533 | 14 | 0.29 | 2.492 | +0.25 [+0.00, +0.62] | +2.338 [+0.136, +5.123]† | no resolved difference |
|  |  | cal-10% (b) | 3,419 | 356 | 7.42 | 2.031 | +7.38 [+2.21, +13.52] | +1.877 [-0.081, +4.713] | gate better |
|  |  | ranking cut (b) | 2,977 | 87 | 1.81 | 2.109 | +1.77 [+0.33, +3.73]† | +1.955 [-0.083, +4.877] | no resolved difference |
|  | COT | cal-regret (b) | 3,407 | 113 | 2.35 | 0.041 | +2.31 [+0.29, +5.31]† | -0.112 [-0.226, -0.036]† | no resolved difference |
|  |  | cal-few (b) | 3,001 | 12 | 0.25 | 0.165 | +0.21 [+0.00, +0.62] | +0.011 [-0.045, +0.072] | no resolved difference |
|  |  | cal-10% (b) | 3,776 | 385 | 8.02 | 0.097 | +7.98 [+2.42, +14.58] | -0.056 [-0.201, +0.039] | gate better |
|  |  | ranking cut (b) | 2,977 | 9 | 0.19 | 0.168 | +0.15 [+0.00, +0.44] | +0.015 [-0.039, +0.066] | no resolved difference |
|  | Nuclear norm | cal-regret (b) | 3,384 | 98 | 2.04 | 0.040 | +2.00 [+0.31, +4.67]† | -0.114 [-0.233, -0.034]† | no resolved difference |
|  |  | cal-few (b) | 2,923 | 12 | 0.25 | 0.227 | +0.21 [+0.00, +0.60] | +0.073 [-0.007, +0.167] | no resolved difference |
|  |  | cal-10% (b) | 3,778 | 386 | 8.04 | 0.099 | +8.00 [+2.42, +14.71] | -0.055 [-0.201, +0.041] | gate better |
|  |  | ranking cut (b) | 2,977 | 11 | 0.23 | 0.179 | +0.19 [+0.00, +0.54] | +0.026 [-0.035, +0.085] | no resolved difference |
|  | Average confidence, fitted temperature | cal-regret (b) | 4,784 | 1,395 | 29.06 | 0.983 | +29.02 [+17.69, +40.44] | +0.830 [+0.401, +1.257] | gate better |
|  |  | cal-few (b) | 2,685 | 15 | 0.31 | 2.404 | +0.27 [+0.00, +0.67] | +2.251 [+0.099, +5.084]† | no resolved difference |
|  |  | cal-10% (b) | 3,379 | 341 | 7.10 | 2.111 | +7.06 [+2.15, +12.94] | +1.958 [-0.032, +4.808] | gate better |
|  |  | ranking cut (b) | 2,977 | 70 | 1.46 | 2.166 | +1.42 [+0.19, +3.04]† | +2.012 [-0.048, +4.917] | no resolved difference |
|  | Difference of confidences, fitted temperature | cal-regret (b) | 4,787 | 1,395 | 29.06 | 0.976 | +29.02 [+17.71, +40.44] | +0.822 [+0.394, +1.249] | gate better |
|  |  | cal-few (b) | 2,703 | 15 | 0.31 | 2.393 | +0.27 [+0.00, +0.65] | +2.240 [+0.090, +5.085]† | no resolved difference |
|  |  | cal-10% (b) | 3,383 | 343 | 7.15 | 2.093 | +7.10 [+2.15, +12.98] | +1.940 [-0.045, +4.784] | gate better |
|  |  | ranking cut (b) | 2,977 | 77 | 1.60 | 2.172 | +1.56 [+0.29, +3.33]† | +2.018 [-0.049, +4.924] | no resolved difference |
|  | Nuclear norm, fitted temperature | cal-regret (b) | 3,411 | 114 | 2.38 | 0.044 | +2.33 [+0.40, +4.81]† | -0.109 [-0.236, -0.025]† | no resolved difference |
|  |  | cal-few (b) | 3,059 | 13 | 0.27 | 0.140 | +0.23 [+0.00, +0.58] | -0.014 [-0.064, +0.029] | no resolved difference |
|  |  | cal-10% (b) | 3,770 | 383 | 7.98 | 0.099 | +7.94 [+2.48, +14.38] | -0.054 [-0.199, +0.039] | gate better |
|  |  | ranking cut (b) | 2,977 | 5 | 0.10 | 0.174 | +0.06 [-0.06, +0.25] | +0.020 [-0.029, +0.062] | no resolved difference |

### ResNet-18: MORPHEUS-style, one set of images only, and other forest seeds

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | MORPHEUS-style, entropy, stream only | larger prediction wins (a) | 3,087 | 911 | 18.98 | 2.694 | +18.98 [+11.52, +27.73] | +2.282 [+1.539, +3.082] | gate better |
| Tent | MORPHEUS-style, entropy, stream only | ranking cut (a) | 2,119 | 504 | 10.50 | 4.142 | +10.50 [+5.67, +16.67] | +3.730 [+2.347, +5.337] | gate better |
| Tent | MORPHEUS-style, entropy, pool only | larger prediction wins (a) | 2,766 | 466 | 9.71 | 1.349 | +9.71 [+2.38, +19.31]† | +0.937 [+0.349, +1.566] | gate better |
| Tent | MORPHEUS-style, entropy, pool only | ranking cut (a) | 2,119 | 311 | 6.48 | 2.863 | +6.48 [+1.17, +12.90]† | +2.452 [+1.029, +4.163] | gate better |
| Tent | MORPHEUS-style, entropy, forest seeds 0 to 4 | larger prediction wins (a), range | 2,819 to 2,834 | 470 to 472 |  | 1.058 to 1.114 |  |  |  |
| Tent | MORPHEUS-style, geometry (appendix), stream only | larger prediction wins (a) | 3,187 | 825 | 17.19 | 1.769 | +17.19 [+10.69, +24.58] | +1.357 [+0.902, +1.757] | gate better |
| Tent | MORPHEUS-style, geometry (appendix), stream only | ranking cut (a) | 2,119 | 369 | 7.69 | 2.658 | +7.69 [+4.71, +11.04] | +2.246 [+1.495, +3.019] | gate better |
| Tent | MORPHEUS-style, geometry (appendix), pool only | larger prediction wins (a) | 2,892 | 338 | 7.04 | 0.341 | +7.04 [+2.17, +13.56] | -0.070 [-0.332, +0.215] | gate better |
| Tent | MORPHEUS-style, geometry (appendix), pool only | ranking cut (a) | 2,119 | 17 | 0.35 | 0.600 | +0.35 [+0.02, +0.92]† | +0.188 [-0.056, +0.596] | no resolved difference |
| Tent | MORPHEUS-style, geometry (appendix), forest seeds 0 to 4 | larger prediction wins (a), range | 2,856 to 2,863 | 256 to 268 |  | 0.212 to 0.226 |  |  |  |
| Tent | MORPHEUS-style, geometry (text), stream only | larger prediction wins (a) | 3,120 | 832 | 17.33 | 2.034 | +17.33 [+10.35, +25.27] | +1.622 [+0.951, +2.418] | gate better |
| Tent | MORPHEUS-style, geometry (text), stream only | ranking cut (a) | 2,119 | 395 | 8.23 | 2.896 | +8.23 [+4.40, +12.96] | +2.484 [+1.457, +3.859] | gate better |
| Tent | MORPHEUS-style, geometry (text), pool only | larger prediction wins (a) | 2,690 | 217 | 4.52 | 0.355 | +4.52 [+0.98, +9.06]† | -0.056 [-0.281, +0.163] | no resolved difference |
| Tent | MORPHEUS-style, geometry (text), pool only | ranking cut (a) | 2,119 | 50 | 1.04 | 0.670 | +1.04 [+0.02, +2.85]† | +0.258 [+0.026, +0.555]† | no resolved difference |
| Tent | MORPHEUS-style, geometry (text), forest seeds 0 to 4 | larger prediction wins (a), range | 2,635 to 2,662 | 155 to 169 |  | 0.245 to 0.253 |  |  |  |
| EATA | MORPHEUS-style, entropy, stream only | larger prediction wins (a) | 3,896 | 823 | 17.15 | 1.250 | +17.15 [+9.69, +24.54] | +0.155 [-0.675, +0.990] | gate better |
| EATA | MORPHEUS-style, entropy, stream only | ranking cut (a) | 2,203 | 253 | 5.27 | 4.846 | +5.27 [+2.69, +8.33] | +3.752 [+1.821, +5.876] | gate better |
| EATA | MORPHEUS-style, entropy, pool only | larger prediction wins (a) | 3,507 | 374 | 7.79 | 0.322 | +7.79 [+1.54, +16.08]† | -0.772 [-1.384, -0.248] | other rule better |
| EATA | MORPHEUS-style, entropy, pool only | ranking cut (a) | 2,203 | 20 | 0.42 | 3.328 | +0.42 [+0.00, +1.21] | +2.233 [+0.274, +4.520]† | no resolved difference |
| EATA | MORPHEUS-style, entropy, forest seeds 0 to 4 | larger prediction wins (a), range | 3,468 to 3,477 | 375 to 386 |  | 0.370 to 0.395 |  |  |  |
| EATA | MORPHEUS-style, geometry (appendix), stream only | larger prediction wins (a) | 4,140 | 870 | 18.12 | 0.616 | +18.12 [+10.31, +26.04] | -0.478 [-1.213, +0.185] | gate better |
| EATA | MORPHEUS-style, geometry (appendix), stream only | ranking cut (a) | 2,203 | 223 | 4.65 | 3.312 | +4.65 [+2.48, +7.10] | +2.218 [+1.199, +3.296] | gate better |
| EATA | MORPHEUS-style, geometry (appendix), pool only | larger prediction wins (a) | 3,581 | 280 | 5.83 | 0.121 | +5.83 [+0.69, +12.38]† | -0.973 [-1.671, -0.354] | other rule better |
| EATA | MORPHEUS-style, geometry (appendix), pool only | ranking cut (a) | 2,203 | 1 | 0.02 | 1.181 | +0.02 [+0.00, +0.06] | +0.086 [-0.044, +0.242] | no resolved difference |
| EATA | MORPHEUS-style, geometry (appendix), forest seeds 0 to 4 | larger prediction wins (a), range | 3,555 to 3,578 | 267 to 293 |  | 0.121 to 0.138 |  |  |  |
| EATA | MORPHEUS-style, geometry (text), stream only | larger prediction wins (a) | 4,144 | 884 | 18.42 | 0.675 | +18.42 [+10.38, +26.48] | -0.419 [-1.139, +0.254] | gate better |
| EATA | MORPHEUS-style, geometry (text), stream only | ranking cut (a) | 2,203 | 236 | 4.92 | 3.649 | +4.92 [+2.50, +7.69] | +2.555 [+1.131, +4.399] | gate better |
| EATA | MORPHEUS-style, geometry (text), pool only | larger prediction wins (a) | 3,520 | 286 | 5.96 | 0.206 | +5.96 [+0.62, +13.21]† | -0.888 [-1.511, -0.332] | other rule better |
| EATA | MORPHEUS-style, geometry (text), pool only | ranking cut (a) | 2,203 | 4 | 0.08 | 1.214 | +0.08 [+0.00, +0.23] | +0.119 [-0.113, +0.460] | no resolved difference |
| EATA | MORPHEUS-style, geometry (text), forest seeds 0 to 4 | larger prediction wins (a), range | 3,465 to 3,498 | 240 to 281 |  | 0.200 to 0.245 |  |  |  |
| SAR | MORPHEUS-style, entropy, stream only | larger prediction wins (a) | 3,824 | 831 | 17.31 | 1.555 | +17.31 [+10.44, +24.35] | +0.594 [-0.117, +1.319] | gate better |
| SAR | MORPHEUS-style, entropy, stream only | ranking cut (a) | 2,264 | 292 | 6.08 | 4.633 | +6.08 [+3.29, +9.54] | +3.672 [+1.981, +5.597] | gate better |
| SAR | MORPHEUS-style, entropy, pool only | larger prediction wins (a) | 3,443 | 454 | 9.46 | 0.742 | +9.46 [+2.94, +17.69] | -0.219 [-0.715, +0.218] | gate better |
| SAR | MORPHEUS-style, entropy, pool only | ranking cut (a) | 2,264 | 79 | 1.65 | 3.026 | +1.65 [+0.25, +3.52]† | +2.065 [+0.438, +3.958] | gate better |
| SAR | MORPHEUS-style, entropy, forest seeds 0 to 4 | larger prediction wins (a), range | 3,436 to 3,471 | 434 to 450 |  | 0.568 to 0.597 |  |  |  |
| SAR | MORPHEUS-style, geometry (appendix), stream only | larger prediction wins (a) | 4,073 | 873 | 18.19 | 0.914 | +18.19 [+11.08, +25.62] | -0.047 [-0.673, +0.527] | gate better |
| SAR | MORPHEUS-style, geometry (appendix), stream only | ranking cut (a) | 2,264 | 247 | 5.15 | 3.098 | +5.15 [+2.92, +7.77] | +2.137 [+1.295, +3.051] | gate better |
| SAR | MORPHEUS-style, geometry (appendix), pool only | larger prediction wins (a) | 3,422 | 303 | 6.31 | 0.361 | +6.31 [+2.06, +11.94] | -0.599 [-1.032, -0.209] | trade-off |
| SAR | MORPHEUS-style, geometry (appendix), pool only | ranking cut (a) | 2,264 | 11 | 0.23 | 1.114 | +0.23 [+0.04, +0.52]† | +0.153 [-0.053, +0.407] | no resolved difference |
| SAR | MORPHEUS-style, geometry (appendix), forest seeds 0 to 4 | larger prediction wins (a), range | 3,519 to 3,536 | 328 to 349 |  | 0.267 to 0.285 |  |  |  |
| SAR | MORPHEUS-style, geometry (text), stream only | larger prediction wins (a) | 4,075 | 874 | 18.21 | 0.951 | +18.21 [+10.96, +25.88] | -0.009 [-0.649, +0.590] | gate better |
| SAR | MORPHEUS-style, geometry (text), stream only | ranking cut (a) | 2,264 | 266 | 5.54 | 3.442 | +5.54 [+2.94, +8.67] | +2.481 [+1.327, +3.924] | gate better |
| SAR | MORPHEUS-style, geometry (text), pool only | larger prediction wins (a) | 3,327 | 309 | 6.44 | 0.532 | +6.44 [+1.65, +13.10]† | -0.429 [-0.797, -0.083] | other rule better |
| SAR | MORPHEUS-style, geometry (text), pool only | ranking cut (a) | 2,264 | 28 | 0.58 | 1.192 | +0.58 [+0.00, +1.54] | +0.231 [-0.081, +0.681] | no resolved difference |
| SAR | MORPHEUS-style, geometry (text), forest seeds 0 to 4 | larger prediction wins (a), range | 3,405 to 3,416 | 288 to 297 |  | 0.363 to 0.386 |  |  |  |

### ResNet-18: cells without a finite score, and folds in which the threshold says never adapt

A cell without a finite score is FREEZE and is left out of calibration.

| Candidate | Method | Cells without a finite score | Folds that never adapt, scheme (a): cal-regret / cal-few / cal-10% | the same, scheme (b) |
|---|---|---:|---:|---:|
| Tent | TTA/ALine-style (ALine-D formula, our model sets) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | MORPHEUS-style, entropy | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | MORPHEUS-style, geometry (appendix) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | MORPHEUS-style, geometry (text) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | POEM-monitor-style | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | Average confidence | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | Difference of confidences | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | ATC, confidence, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | ATC, entropy, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | COT, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | Nuclear norm, temperature 0.4 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | TTA/ALine-style, set H33 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | TTA/ALine-style, set H97 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | TTA/ALine-style, pair filter 0.05 to 0.98 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | ALine-S-style, two lines (H32 and V) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | ALine-S-style, one set H33 (compares clean accuracy) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 1 of 25 |
| Tent | ATC, confidence | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | ATC, entropy | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | COT | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | Nuclear norm | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | Average confidence, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | Difference of confidences, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | Nuclear norm, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | TTA/ALine-style (ALine-D formula, our model sets) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | MORPHEUS-style, entropy | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | MORPHEUS-style, geometry (appendix) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | MORPHEUS-style, geometry (text) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | POEM-monitor-style | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | Average confidence | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | Difference of confidences | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | ATC, confidence, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | ATC, entropy, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | COT, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | Nuclear norm, temperature 0.4 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | TTA/ALine-style, set H33 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | TTA/ALine-style, set H97 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | TTA/ALine-style, pair filter 0.05 to 0.98 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | ALine-S-style, two lines (H32 and V) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | ALine-S-style, one set H33 (compares clean accuracy) | 0 | 0 / 0 / 15 of 15 | 0 / 0 / 25 of 25 |
| EATA | ATC, confidence | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | ATC, entropy | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | COT | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | Nuclear norm | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | Average confidence, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | Difference of confidences, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | Nuclear norm, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | TTA/ALine-style (ALine-D formula, our model sets) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | MORPHEUS-style, entropy | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | MORPHEUS-style, geometry (appendix) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | MORPHEUS-style, geometry (text) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | POEM-monitor-style | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | Average confidence | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | Difference of confidences | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | ATC, confidence, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | ATC, entropy, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | COT, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | Nuclear norm, temperature 0.4 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | TTA/ALine-style, set H33 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | TTA/ALine-style, set H97 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | TTA/ALine-style, pair filter 0.05 to 0.98 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | ALine-S-style, two lines (H32 and V) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | ALine-S-style, one set H33 (compares clean accuracy) | 0 | 0 / 0 / 15 of 15 | 0 / 0 / 15 of 25 |
| SAR | ATC, confidence | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | ATC, entropy | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | COT | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | Nuclear norm | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | Average confidence, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | Difference of confidences, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | Nuclear norm, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |

### ResNet-18: MORPHEUS-style, accuracy predicted for an unseen type

Undefined feature values set to -1: 18.

| Form | Model | R^2 | Mean absolute error (points) | Root mean squared error (points) |
|---|---|---:|---:|---:|
| entropy | frozen | 0.47 | 9.97 | 15.76 |
| entropy | Tent | 0.15 | 7.49 | 10.13 |
| entropy | EATA | -0.01 | 7.45 | 10.42 |
| entropy | SAR | 0.02 | 7.92 | 10.77 |
| entropy, stream only | frozen | 0.12 | 15.63 | 20.30 |
| entropy, stream only | Tent | 0.03 | 8.47 | 10.81 |
| entropy, stream only | EATA | -0.06 | 8.26 | 10.71 |
| entropy, stream only | SAR | -0.07 | 8.74 | 11.27 |
| entropy, pool only | frozen | 0.44 | 10.10 | 16.15 |
| entropy, pool only | Tent | 0.04 | 8.00 | 10.76 |
| entropy, pool only | EATA | -0.08 | 7.76 | 10.82 |
| entropy, pool only | SAR | -0.08 | 8.37 | 11.31 |
| geometry (appendix) | frozen | 0.98 | 2.20 | 2.96 |
| geometry (appendix) | Tent | 0.60 | 5.07 | 6.99 |
| geometry (appendix) | EATA | 0.52 | 5.04 | 7.21 |
| geometry (appendix) | SAR | 0.45 | 5.87 | 8.04 |
| geometry (appendix), stream only | frozen | 0.48 | 11.24 | 15.50 |
| geometry (appendix), stream only | Tent | 0.40 | 6.68 | 8.48 |
| geometry (appendix), stream only | EATA | 0.29 | 6.87 | 8.76 |
| geometry (appendix), stream only | SAR | 0.27 | 7.24 | 9.29 |
| geometry (appendix), pool only | frozen | 0.98 | 2.20 | 2.93 |
| geometry (appendix), pool only | Tent | 0.52 | 5.72 | 7.59 |
| geometry (appendix), pool only | EATA | 0.52 | 5.07 | 7.23 |
| geometry (appendix), pool only | SAR | 0.43 | 6.08 | 8.23 |
| geometry (text) | frozen | 0.98 | 2.51 | 3.27 |
| geometry (text) | Tent | 0.54 | 5.69 | 7.46 |
| geometry (text) | EATA | 0.52 | 5.36 | 7.24 |
| geometry (text) | SAR | 0.44 | 6.20 | 8.10 |
| geometry (text), stream only | frozen | 0.50 | 10.92 | 15.25 |
| geometry (text), stream only | Tent | 0.43 | 6.30 | 8.27 |
| geometry (text), stream only | EATA | 0.32 | 6.48 | 8.58 |
| geometry (text), stream only | SAR | 0.32 | 6.74 | 8.95 |
| geometry (text), pool only | frozen | 0.98 | 2.51 | 3.26 |
| geometry (text), pool only | Tent | 0.48 | 6.13 | 7.93 |
| geometry (text), pool only | EATA | 0.51 | 5.38 | 7.27 |
| geometry (text), pool only | SAR | 0.42 | 6.38 | 8.25 |

### ResNet-18: how well the agreement line holds (reported, never used to decide)

The second paper also finds large errors for models that are not adapted (7.22 points on CIFAR-100-C, against 0.88 after Tent), so errors of our score may come mostly from the frozen side.

| Severity | Set for | Sets | Slope | Intercept | Pairs | R^2, agreement | R^2, accuracy (labels) | Sets with R^2 from 0.95 / up to 0.75 (%) | Error of ALine-D (points) | Error of ALine-S (points) | Right sign (%) | Cells without a score | Classes changed by the prediction blocks (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| severity 1 | Tent | 75 | 1.02 | -0.16 | 496.0 | 0.99 | 0.96 | 100 / 0 | 1.02 | 0.97 | 83.2 | 0 | 7.73 |
| severity 1 | EATA | 75 | 1.04 | -0.17 | 496.0 | 0.98 | 0.71 | 100 / 0 | 1.44 | 1.10 | 87.1 | 0 | 7.14 |
| severity 1 | SAR | 75 | 1.04 | -0.18 | 494.5 | 0.99 | 0.97 | 100 / 0 | 1.45 | 1.04 | 83.9 | 0 | 7.16 |
| severity 1 | Frozen model | 75 | 1.05 | -0.30 | 55.0 | 0.99 | 0.93 | 100 / 0 | 4.54 | 4.35 | - | - | - |
| severity 5 | Tent | 75 | 1.07 | -0.46 | 496.0 | 0.98 | 0.88 | 97 / 0 | 2.49 | 2.54 | 44.8 | 0 | 9.70 |
| severity 5 | EATA | 75 | 1.13 | -0.51 | 496.0 | 0.98 | 0.48 | 99 / 0 | 3.28 | 3.07 | 59.5 | 0 | 9.29 |
| severity 5 | SAR | 75 | 1.12 | -0.51 | 493.7 | 0.99 | 0.89 | 100 / 0 | 3.11 | 2.89 | 60.5 | 0 | 9.27 |
| severity 5 | Frozen model | 75 | 1.14 | -0.72 | 55.0 | 0.95 | 0.65 | 73 / 0 | 22.80 | 21.80 | - | - | - |

### ResNet-18: TTA/ALine-style on iid cells of severity 5, native rule

Closer to the published setting. The gate takes no part.

| Candidate | Rule | ADAPT | False ADAPT | Regret | Error, adapted (points) | Error, frozen (points) | Right sign (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Tent | set H12 | 389 | 0 | 8.126 | 2.45 | 22.77 | 52.6 |
| Tent | set H32 | 373 | 0 | 8.291 | 2.21 | 22.77 | 50.8 |
| Tent | always adapt | 900 | 86 | 0.296 | - | - | - |
| EATA | set H12 | 561 | 0 | 6.620 | 3.59 | 22.77 | 62.6 |
| EATA | set H32 | 518 | 0 | 7.062 | 3.01 | 22.77 | 57.8 |
| EATA | always adapt | 900 | 2 | 0.000 | - | - | - |
| SAR | set H12 | 587 | 0 | 6.961 | 3.31 | 22.77 | 65.8 |
| SAR | set H32 | 592 | 0 | 6.716 | 2.97 | 22.77 | 66.3 |
| SAR | always adapt | 900 | 5 | 0.009 | - | - | - |

### ResNet-18: choosing one of frozen, Tent, EATA and SAR

Harmed: an adapted model was chosen and is not better than the frozen one. Intervals over the types.

| Rule | Chosen: frozen / Tent / EATA / SAR | Harmed | Regret against the best | Best choice (%) | Accuracy change (points) |
|---|---:|---:|---:|---:|---:|
| MORPHEUS-style, entropy | 1267 / 26 / 2020 / 1487 | 447 | 0.98 [0.67, 1.41] | 54.0 | 12.30 [8.17, 16.38] |
| MORPHEUS-style, geometry (appendix) | 1103 / 59 / 2135 / 1503 | 327 | 0.55 [0.43, 0.68] | 62.2 | 12.73 [8.62, 16.81] |
| MORPHEUS-style, geometry (text) | 1166 / 50 / 2426 / 1158 | 319 | 0.63 [0.46, 0.80] | 60.4 | 12.66 [8.56, 16.72] |
| largest point prediction of the regressor of the gate, if above zero (ours; not the gate) | 1205 / 148 / 1743 / 1704 | 203 | 0.30 [0.21, 0.41] | 72.2 | 12.98 [8.84, 17.07] |
| best on average on the other types | 0 / 0 / 4800 / 0 | 1,377 | 1.24 [0.94, 1.56] | 31.7 | 12.05 [7.81, 16.20] |
| always frozen model | 4800 / 0 / 0 / 0 | 0 | 13.28 [9.14, 17.38] | 26.1 | 0.00 [0.00, 0.00] |
| always Tent | 0 / 4800 / 0 / 0 | 2,088 | 6.43 [6.08, 6.79] | 1.1 | 6.85 [2.57, 11.08] |
| always EATA | 0 / 0 / 4800 / 0 | 1,377 | 1.24 [0.94, 1.56] | 31.7 | 12.05 [7.81, 16.20] |
| always SAR | 0 / 0 / 0 / 4800 | 1,399 | 1.68 [1.42, 1.96] | 43.1 | 11.60 [7.38, 15.73] |

### ResNet-18: POEM (our implementation), one pass over 4 batches

In 3,600 of 4,800 conditions POEM makes no step. With batches of 16 and 8 the delay of 100 samples stops every step: the monitor and the loss never act, so these cells do not test the method. Stream seeds [0, 1, 2, 3, 4]. The gate on a candidate is D1.

| Conditions | Rule | Harmed | Adapted | Accuracy change against the frozen model (points) |
|---|---|---:|---:|---:|
| all conditions | always freeze | 0 of 4,800 | 0 | 0.00 [0.00, 0.00] |
|  | always Tent | 2,088 of 4,800 | 4,800 | 6.85 [2.57, 11.08] |
|  | gate on Tent | 2 of 4,800 | 2,379 | 9.62 [6.05, 13.17] |
|  | always EATA | 1,377 of 4,800 | 4,800 | 12.05 [7.81, 16.20] |
|  | gate on EATA | 3 of 4,800 | 3,063 | 12.66 [8.50, 16.76] |
|  | always SAR | 1,399 of 4,800 | 4,800 | 11.60 [7.38, 15.73] |
|  | gate on SAR | 2 of 4,800 | 2,977 | 12.40 [8.36, 16.39] |
|  | always POEM | 1,292 of 4,800 | 4,800 | 12.47 [8.24, 16.61] |
|  | gate fitted on the POEM cells | 2 of 4,800 | 3,195 | 13.03 [8.90, 17.12] |
| conditions with a step | always freeze | 0 of 1,200 | 0 | 0.00 [0.00, 0.00] |
|  | always Tent | 478 of 1,200 | 1,200 | 8.29 [3.97, 12.58] |
|  | gate on Tent | 2 of 1,200 | 630 | 10.57 [6.77, 14.34] |
|  | always EATA | 345 of 1,200 | 1,200 | 12.02 [7.77, 16.21] |
|  | gate on EATA | 2 of 1,200 | 769 | 12.70 [8.53, 16.82] |
|  | always SAR | 279 of 1,200 | 1,200 | 13.33 [9.10, 17.51] |
|  | gate on SAR | 1 of 1,200 | 817 | 13.69 [9.49, 17.87] |
|  | always POEM | 349 of 1,200 | 1,200 | 11.77 [7.48, 16.00] |
|  | gate fitted on the POEM cells | 2 of 1,200 | 776 | 12.73 [8.66, 16.79] |
| conditions without a step | always freeze | 0 of 3,600 | 0 | 0.00 [0.00, 0.00] |
|  | always Tent | 1,610 of 3,600 | 3,600 | 6.37 [2.09, 10.58] |
|  | gate on Tent | 0 of 3,600 | 1,749 | 9.31 [5.82, 12.78] |
|  | always EATA | 1,032 of 3,600 | 3,600 | 12.06 [7.83, 16.20] |
|  | gate on EATA | 1 of 3,600 | 2,294 | 12.65 [8.50, 16.74] |
|  | always SAR | 1,120 of 3,600 | 3,600 | 11.02 [6.80, 15.14] |
|  | gate on SAR | 1 of 3,600 | 2,160 | 11.97 [7.98, 15.91] |
|  | always POEM | 943 of 3,600 | 3,600 | 12.70 [8.48, 16.82] |
|  | gate fitted on the POEM cells | 0 of 3,600 | 2,419 | 13.13 [8.99, 17.23] |
| batch 200: full and basic loss | POEM, full loss | 349 of 1,200 | 1,200 | 11.77 [7.48, 16.00] |
|  | POEM, basic loss | 308 of 1,200 | 1,200 | 12.76 [8.53, 16.89] |

