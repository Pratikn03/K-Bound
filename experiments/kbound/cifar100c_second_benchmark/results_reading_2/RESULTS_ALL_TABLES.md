# Second benchmark, CIFAR-100-C: all tables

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
| VGG-16 with batch normalization | types represented (D1) | Tent | 7 / 108 / 96 / 15 / 1,877 | 0.121 / 0.037 / 0.041 / 0.128 / 1.822 | 89.6 (75.9) | trade-off | no resolved difference |
|  |  | EATA | 14 / 105 / 98 / 21 / 1,502 | 0.095 / 0.026 / 0.028 / 0.167 / 0.824 | 90.7 (82.8) | no resolved difference | gate better |
|  |  | SAR | 4 / 85 / 78 / 14 / 1,449 | 0.088 / 0.025 / 0.029 / 0.086 / 0.784 | 90.0 (80.0) | other rule better | no resolved difference |
| VGG-16 with batch normalization | type held out (D3) | Tent | 0 / 161 / 117 / 15 / 1,877 | 0.548 / 0.066 / 0.057 / 0.179 / 1.822 | 89.1 (50.0) | trade-off | other rule better |
|  |  | EATA | 0 / 174 / 194 / 43 / 1,502 | 0.688 / 0.051 / 0.053 / 0.278 / 0.824 | 88.6 (50.0) | other rule better | no resolved difference |
|  |  | SAR | 1 / 120 / 135 / 22 / 1,449 | 0.639 / 0.037 / 0.038 / 0.156 / 0.784 | 88.9 (49.4) | other rule better | other rule better |

### The eleven results of the earlier replication protocol

H4, H6 and H8 describe weaknesses of the gate; "replicated" there is no success of the method. H1 and H7 are basic checks. There is no overall score. Gaps: other rule minus gate, in percentage points.

|  | Result | Candidate | Source model | Verdict | Under the old limits | Observed |
|---|---|---|---|---|---|---|
| H1 | lower regret than always freeze | Tent | ResNet-18 | replicated on a second benchmark | replicated | gap +9.624, bootstrap [+6.065, +13.195], t [+5.606, +13.643], resolved |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | gap +9.301, bootstrap [+5.959, +12.774], t [+5.481, +13.120], resolved |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H1 | lower regret than always freeze | EATA | ResNet-18 | replicated on a second benchmark | replicated | gap +12.661, bootstrap [+8.525, +16.722], t [+7.996, +17.326], resolved |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | gap +10.909, bootstrap [+7.285, +14.541], t [+6.774, +15.043], resolved |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H1 | lower regret than always freeze | SAR | ResNet-18 | replicated on a second benchmark | replicated | gap +12.399, bootstrap [+8.371, +16.330], t [+7.856, +16.942], resolved |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | gap +11.062, bootstrap [+7.473, +14.695], t [+6.949, +15.176], resolved |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H2 | Tent: lower regret than always adapt | Tent | ResNet-18 | partly replicated on a second benchmark | partly replicated | gap +2.773, bootstrap [+1.726, +3.782], t [+1.601, +3.946], resolved |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | partly replicated | gap +1.701, bootstrap [+0.945, +2.444], t [+0.850, +2.552], resolved |
|  |  |  | both models | partly replicated on a second benchmark |  |  |
| H3 | EATA: lower regret than always adapt, not resolved | EATA | ResNet-18 | partly replicated on a second benchmark | partly replicated | gap +0.613, bootstrap [+0.199, +1.039], t [+0.138, +1.088], resolved |
|  |  |  | VGG-16 with batch normalization | partly replicated on a second benchmark | partly replicated | gap +0.729, bootstrap [+0.338, +1.125], t [+0.278, +1.180], resolved |
|  |  |  | both models | partly replicated on a second benchmark |  |  |
| H4 | SAR: higher regret than always adapt | SAR | ResNet-18 | not replicated on a second benchmark | not replicated | gap +0.800, bootstrap [+0.354, +1.250], t [+0.288, +1.311], resolved |
|  |  |  | VGG-16 with batch normalization | not replicated on a second benchmark | not replicated | gap +0.696, bootstrap [+0.337, +1.066], t [+0.282, +1.109], resolved |
|  |  |  | both models | not replicated on a second benchmark |  |  |
| H5 | almost no false ADAPT | Tent | ResNet-18 | replicated on a second benchmark | replicated | 2 false ADAPT of 4,800 cells (0.04%); 2,379 ADAPT; 2,712 cells with B > 0, 2,088 with B <= 0 |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | 7 false ADAPT of 4,800 cells (0.15%); 2,557 ADAPT; 2,923 cells with B > 0, 1,877 with B <= 0 |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H5 | almost no false ADAPT | EATA | ResNet-18 | replicated on a second benchmark | replicated | 3 false ADAPT of 4,800 cells (0.06%); 3,063 ADAPT; 3,423 cells with B > 0, 1,377 with B <= 0 |
|  |  |  | VGG-16 with batch normalization | partly replicated on a second benchmark | partly replicated | 14 false ADAPT of 4,800 cells (0.29%); 3,004 ADAPT; 3,298 cells with B > 0, 1,502 with B <= 0 |
|  |  |  | both models | partly replicated on a second benchmark |  |  |
| H5 | almost no false ADAPT | SAR | ResNet-18 | replicated on a second benchmark | replicated | 2 false ADAPT of 4,800 cells (0.04%); 2,977 ADAPT; 3,401 cells with B > 0, 1,399 with B <= 0 |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | 4 false ADAPT of 4,800 cells (0.08%); 3,060 ADAPT; 3,351 cells with B > 0, 1,449 with B <= 0 |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H6 | point rule: lower regret than the gate, many more false ADAPT | Tent | ResNet-18 | replicated on a second benchmark | partly replicated | false ADAPT 82 (1.71%, point rule), 2 (gate); regret 0.037 against 0.152 |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | false ADAPT 108 (2.25%, point rule), 7 (gate); regret 0.037 against 0.121 |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H6 | point rule: lower regret than the gate, many more false ADAPT | EATA | ResNet-18 | replicated on a second benchmark | replicated | false ADAPT 106 (2.21%, point rule), 3 (gate); regret 0.032 against 0.127 |
|  |  |  | VGG-16 with batch normalization | partly replicated on a second benchmark | partly replicated | false ADAPT 105 (2.19%, point rule), 14 (gate); regret 0.026 against 0.095 |
|  |  |  | both models | partly replicated on a second benchmark |  |  |
| H6 | point rule: lower regret than the gate, many more false ADAPT | SAR | ResNet-18 | partly replicated on a second benchmark | partly replicated | false ADAPT 92 (1.92%, point rule), 2 (gate); regret 0.033 against 0.154 |
|  |  |  | VGG-16 with batch normalization | partly replicated on a second benchmark | partly replicated | false ADAPT 85 (1.77%, point rule), 4 (gate); regret 0.025 against 0.088 |
|  |  |  | both models | partly replicated on a second benchmark |  |  |
| H7 | inclusion near 90% with the types represented | Tent | ResNet-18 | replicated on a second benchmark | replicated | 90.00% |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | 89.60% |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H7 | inclusion near 90% with the types represented | EATA | ResNet-18 | replicated on a second benchmark | replicated | 90.58% |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | 90.71% |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H7 | inclusion near 90% with the types represented | SAR | ResNet-18 | replicated on a second benchmark | replicated | 91.17% |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | 90.04% |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H8 | inclusion clearly below 90% on an unseen type (U1) | Tent | ResNet-18 | replicated on a second benchmark | partly replicated | 74.81% |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | partly replicated | 71.85% |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H8 | inclusion clearly below 90% on an unseen type (U1) | EATA | ResNet-18 | replicated on a second benchmark | replicated | 59.52% |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | 64.90% |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H8 | inclusion clearly below 90% on an unseen type (U1) | SAR | ResNet-18 | replicated on a second benchmark | replicated | 64.42% |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | 68.44% |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H9 | a radius from held-out types raises pooled inclusion without false ADAPT (limit 84%) | Tent | ResNet-18 | replicated on a second benchmark | replicated | 89.31% (U1: 74.81%), 0 false ADAPT, regret 0.412 (always freeze 9.776) |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | 89.12% (U1: 71.85%), 0 false ADAPT, regret 0.548 (always freeze 9.422) |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H9 | a radius from held-out types raises pooled inclusion without false ADAPT (limit 84%) | EATA | ResNet-18 | replicated on a second benchmark | replicated | 89.75% (U1: 59.52%), 0 false ADAPT, regret 1.094 (always freeze 12.788) |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | 88.56% (U1: 64.90%), 0 false ADAPT, regret 0.688 (always freeze 11.003) |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H9 | a radius from held-out types raises pooled inclusion without false ADAPT (limit 84%) | SAR | ResNet-18 | replicated on a second benchmark | replicated | 89.15% (U1: 64.42%), 0 false ADAPT, regret 0.961 (always freeze 12.553) |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | 88.88% (U1: 68.44%), 1 false ADAPT, regret 0.639 (always freeze 11.151) |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H10 | regret under held-out types against always adapt | Tent | ResNet-18 | partly replicated on a second benchmark | partly replicated | gap +2.513, bootstrap [+1.346, +3.631], t [+1.218, +3.808], resolved |
|  |  |  | VGG-16 with batch normalization | partly replicated on a second benchmark | partly replicated | gap +1.275, bootstrap [+0.285, +2.216], t [+0.180, +2.369], resolved |
|  |  |  | both models | partly replicated on a second benchmark |  |  |
| H10 | regret under held-out types against always adapt | EATA | ResNet-18 | replicated on a second benchmark | replicated | gap -0.355, bootstrap [-1.255, +0.484], t [-1.343, +0.634], not resolved |
|  |  |  | VGG-16 with batch normalization | not replicated on a second benchmark | not replicated | gap +0.136, bootstrap [-0.598, +0.802], t [-0.658, +0.929], not resolved |
|  |  |  | both models | contradictory |  |  |
| H10 | regret under held-out types against always adapt | SAR | ResNet-18 | partly replicated on a second benchmark | partly replicated | gap -0.008, bootstrap [-0.811, +0.746], t [-0.891, +0.875], not resolved |
|  |  |  | VGG-16 with batch normalization | not replicated on a second benchmark | not replicated | gap +0.145, bootstrap [-0.536, +0.770], t [-0.602, +0.892], not resolved |
|  |  |  | both models | partly replicated on a second benchmark |  |  |
| H11 | lower regret than each of the four simple gates | Tent | ResNet-18 | replicated on a second benchmark | replicated | gate 0.152; Confidence 2.565; Entropy 2.606; Drift/KL 9.776; Confidence map 2.860 |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | gate 0.121; Confidence 0.714; Entropy 1.059; Drift/KL 9.422; Confidence map 0.694 |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H11 | lower regret than each of the four simple gates | EATA | ResNet-18 | replicated on a second benchmark | replicated | gate 0.127; Confidence 2.236; Entropy 2.132; Drift/KL 12.788; Confidence map 2.642 |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | gate 0.095; Confidence 0.404; Entropy 0.570; Drift/KL 11.003; Confidence map 0.639 |
|  |  |  | both models | replicated on a second benchmark |  |  |
| H11 | lower regret than each of the four simple gates | SAR | ResNet-18 | replicated on a second benchmark | replicated | gate 0.154; Confidence 2.096; Entropy 2.043; Drift/KL 12.553; Confidence map 2.681 |
|  |  |  | VGG-16 with batch normalization | replicated on a second benchmark | replicated | gate 0.088; Confidence 0.337; Entropy 0.477; Drift/KL 11.151; Confidence map 0.626 |
|  |  |  | both models | replicated on a second benchmark |  |  |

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
|  | AETTA | native | 2,704 | 111 | 2.31 | 0.086 | +2.31 [+0.90, +3.88] | -0.326 [-0.588, -0.089] | trade-off |
|  |  | cal-regret (a) | 2,732 | 125 | 2.60 | 0.084 | +2.60 [+1.04, +4.35] | -0.328 [-0.588, -0.096] | trade-off |
|  |  | cal-few (a) | 2,305 | 16 | 0.33 | 0.285 | +0.33 [+0.00, +0.77] | -0.127 [-0.380, +0.116] | no resolved difference |
|  |  | cal-10% (a) | 2,997 | 325 | 6.77 | 0.162 | +6.77 [+3.48, +10.44] | -0.250 [-0.501, -0.036]† | gate better |
|  |  | ranking cut (a) | 2,119 | 0 | 0.00 | 0.459 | +0.00 [+0.00, +0.00] | +0.048 [-0.222, +0.303] | no resolved difference |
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
|  | AETTA | native | 3,467 | 180 | 3.75 | 0.078 | +3.75 [+0.60, +8.02]† | -1.017 [-1.683, -0.420] | other rule better |
|  |  | cal-regret (a) | 3,367 | 119 | 2.48 | 0.077 | +2.48 [+0.19, +5.81]† | -1.018 [-1.687, -0.419] | other rule better |
|  |  | cal-few (a) | 3,130 | 31 | 0.65 | 0.119 | +0.65 [+0.00, +1.88] | -0.975 [-1.649, -0.379] | other rule better |
|  |  | cal-10% (a) | 3,768 | 409 | 8.52 | 0.140 | +8.52 [+2.67, +15.71] | -0.954 [-1.634, -0.353] | trade-off |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 1.109 | +0.00 [+0.00, +0.00] | +0.015 [-0.477, +0.450] | no resolved difference |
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
|  | AETTA | native | 3,540 | 225 | 4.69 | 0.080 | +4.69 [+1.56, +8.75] | -0.881 [-1.438, -0.379] | trade-off |
|  |  | cal-regret (a) | 3,365 | 143 | 2.98 | 0.086 | +2.98 [+0.58, +6.42]† | -0.875 [-1.435, -0.371] | other rule better |
|  |  | cal-few (a) | 3,028 | 16 | 0.33 | 0.139 | +0.33 [+0.00, +0.77] | -0.822 [-1.365, -0.332] | other rule better |
|  |  | cal-10% (a) | 3,750 | 397 | 8.27 | 0.135 | +8.27 [+4.25, +13.06] | -0.826 [-1.393, -0.317] | trade-off |
|  |  | ranking cut (a) | 2,264 | 0 | 0.00 | 0.970 | +0.00 [+0.00, +0.00] | +0.009 [-0.363, +0.351] | no resolved difference |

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
|  | AETTA | cal-regret (b) | 2,715 | 118 | 2.46 | 0.090 | +2.42 [+1.02, +3.96] | -0.062 [-0.159, +0.033] | gate better |
|  |  | cal-few (b) | 2,319 | 12 | 0.25 | 0.270 | +0.21 [-0.02, +0.52] | +0.118 [-0.016, +0.271] | no resolved difference |
|  |  | cal-10% (b) | 2,973 | 303 | 6.31 | 0.149 | +6.27 [+3.46, +9.31] | -0.003 [-0.097, +0.072] | gate better |
|  |  | ranking cut (b) | 2,379 | 19 | 0.40 | 0.224 | +0.35 [+0.00, +0.81] | +0.073 [-0.055, +0.223] | no resolved difference |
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
|  | AETTA | cal-regret (b) | 3,376 | 120 | 2.50 | 0.072 | +2.44 [+0.21, +5.77]† | -0.055 [-0.210, +0.054] | no resolved difference |
|  |  | cal-few (b) | 3,074 | 10 | 0.21 | 0.132 | +0.15 [-0.12, +0.54] | +0.005 [-0.112, +0.117] | no resolved difference |
|  |  | cal-10% (b) | 3,725 | 374 | 7.79 | 0.130 | +7.73 [+2.60, +14.04] | +0.003 [-0.173, +0.132] | gate better |
|  |  | ranking cut (b) | 3,063 | 8 | 0.17 | 0.138 | +0.10 [-0.10, +0.40] | +0.012 [-0.115, +0.133] | no resolved difference |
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
|  | AETTA | cal-regret (b) | 3,369 | 130 | 2.71 | 0.073 | +2.67 [+0.60, +5.48]† | -0.080 [-0.214, +0.004] | no resolved difference |
|  |  | cal-few (b) | 2,988 | 12 | 0.25 | 0.165 | +0.21 [+0.02, +0.44]† | +0.011 [-0.076, +0.087] | no resolved difference |
|  |  | cal-10% (b) | 3,728 | 377 | 7.85 | 0.128 | +7.81 [+4.04, +12.31] | -0.026 [-0.177, +0.080] | gate better |
|  |  | ranking cut (b) | 2,977 | 9 | 0.19 | 0.162 | +0.15 [-0.02, +0.33] | +0.009 [-0.077, +0.085] | no resolved difference |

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
|  | AETTA | native | 2,704 | 111 | 2.31 | 0.086 | +2.27 [+0.88, +3.79] | -0.066 [-0.164, +0.032] | gate better |
|  |  | cal-regret (a) | 2,732 | 125 | 2.60 | 0.084 | +2.56 [+1.02, +4.27] | -0.068 [-0.165, +0.025] | gate better |
|  |  | cal-few (a) | 2,305 | 16 | 0.33 | 0.285 | +0.29 [-0.02, +0.73] | +0.133 [-0.005, +0.290] | no resolved difference |
|  |  | cal-10% (a) | 2,997 | 325 | 6.77 | 0.162 | +6.73 [+3.46, +10.35] | +0.011 [-0.089, +0.092] | gate better |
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
|  | AETTA | native | 3,467 | 180 | 3.75 | 0.078 | +3.69 [+0.54, +7.96]† | -0.049 [-0.208, +0.061] | no resolved difference |
|  |  | cal-regret (a) | 3,367 | 119 | 2.48 | 0.077 | +2.42 [+0.15, +5.75]† | -0.050 [-0.208, +0.063] | no resolved difference |
|  |  | cal-few (a) | 3,130 | 31 | 0.65 | 0.119 | +0.58 [-0.10, +1.85] | -0.008 [-0.141, +0.111] | no resolved difference |
|  |  | cal-10% (a) | 3,768 | 409 | 8.52 | 0.140 | +8.46 [+2.62, +15.65] | +0.013 [-0.169, +0.154] | gate better |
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
|  | AETTA | native | 3,540 | 225 | 4.69 | 0.080 | +4.65 [+1.56, +8.67] | -0.074 [-0.212, +0.015] | gate better |
|  |  | cal-regret (a) | 3,365 | 143 | 2.98 | 0.086 | +2.94 [+0.54, +6.33]† | -0.068 [-0.210, +0.028] | no resolved difference |
|  |  | cal-few (a) | 3,028 | 16 | 0.33 | 0.139 | +0.29 [-0.02, +0.69] | -0.015 [-0.114, +0.069] | no resolved difference |
|  |  | cal-10% (a) | 3,750 | 397 | 8.27 | 0.135 | +8.23 [+4.23, +13.00] | -0.019 [-0.173, +0.090] | gate better |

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
|  | AETTA | cal-regret (group folds) | 2,713 | 119 | 2.48 | 0.094 | +2.42 [+1.06, +3.96] | -0.075 [-0.175, +0.023] | gate better |
|  |  | cal-few (group folds) | 2,315 | 11 | 0.23 | 0.277 | +0.17 [-0.08, +0.46] | +0.108 [-0.033, +0.265] | no resolved difference |
|  |  | cal-10% (group folds) | 2,978 | 308 | 6.42 | 0.150 | +6.35 [+3.42, +9.56] | -0.019 [-0.113, +0.055] | gate better |
|  |  | ranking cut (group folds) | 2,362 | 16 | 0.33 | 0.232 | +0.27 [-0.04, +0.71] | +0.063 [-0.066, +0.212] | no resolved difference |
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
|  | AETTA | cal-regret (group folds) | 3,362 | 113 | 2.35 | 0.072 | +2.27 [+0.15, +5.44]† | -0.051 [-0.209, +0.062] | no resolved difference |
|  |  | cal-few (group folds) | 3,074 | 12 | 0.25 | 0.135 | +0.17 [-0.17, +0.65] | +0.012 [-0.111, +0.133] | no resolved difference |
|  |  | cal-10% (group folds) | 3,729 | 377 | 7.85 | 0.131 | +7.77 [+2.62, +14.12] | +0.008 [-0.168, +0.136] | gate better |
|  |  | ranking cut (group folds) | 3,073 | 9 | 0.19 | 0.134 | +0.10 [-0.17, +0.46] | +0.011 [-0.118, +0.136] | no resolved difference |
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
|  | AETTA | cal-regret (group folds) | 3,370 | 137 | 2.85 | 0.076 | +2.81 [+0.62, +5.81]† | -0.065 [-0.194, +0.017] | no resolved difference |
|  |  | cal-few (group folds) | 2,986 | 12 | 0.25 | 0.168 | +0.21 [+0.02, +0.44]† | +0.026 [-0.058, +0.112] | no resolved difference |
|  |  | cal-10% (group folds) | 3,737 | 383 | 7.98 | 0.130 | +7.94 [+4.15, +12.48] | -0.011 [-0.154, +0.090] | gate better |
|  |  | ranking cut (group folds) | 3,005 | 12 | 0.25 | 0.148 | +0.21 [+0.00, +0.46] | +0.007 [-0.078, +0.092] | no resolved difference |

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
|  | clean-stream variant (ours) | native | 1,172 | 7 | 0.15 | 4.913 | +0.15 [+0.04, +0.29] | +4.501 [+2.007, +7.355] | gate better |
|  |  | cal-regret (a) | 4,276 | 2,061 | 42.94 | 5.081 | +42.94 [+28.88, +56.71] | +4.669 [+2.970, +6.503] | gate better |
|  |  | cal-few (a) | 1,212 | 13 | 0.27 | 4.832 | +0.27 [+0.08, +0.50] | +4.420 [+1.925, +7.274] | gate better |
|  |  | cal-10% (a) | 1,793 | 191 | 3.98 | 3.962 | +3.98 [+2.23, +5.83] | +3.550 [+1.294, +6.170] | gate better |
|  |  | ranking cut (a) | 2,119 | 368 | 7.67 | 3.661 | +7.67 [+4.85, +10.56] | +3.250 [+1.125, +5.765] | gate better |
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
|  | clean-stream variant (ours) | native | 3,047 | 502 | 10.46 | 3.402 | +10.46 [+5.67, +15.44] | +2.307 [+0.102, +5.011]† | gate better |
|  |  | cal-regret (a) | 4,800 | 1,377 | 28.69 | 0.740 | +28.69 [+16.44, +40.15] | -0.355 [-1.255, +0.484] | gate better |
|  |  | cal-few (a) | 877 | 13 | 0.27 | 8.043 | +0.27 [+0.12, +0.44] | +6.948 [+3.687, +10.634] | gate better |
|  |  | cal-10% (a) | 2,553 | 286 | 5.96 | 3.966 | +5.96 [+2.75, +9.75] | +2.871 [+0.467, +5.777]† | gate better |
|  |  | ranking cut (a) | 2,203 | 151 | 3.15 | 4.398 | +3.15 [+1.40, +5.27] | +3.303 [+0.755, +6.387] | gate better |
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
|  | clean-stream variant (ours) | native | 3,950 | 1,015 | 21.15 | 2.229 | +21.15 [+12.15, +30.27] | +1.268 [+0.251, +2.372] | gate better |
|  |  | cal-regret (a) | 4,776 | 1,392 | 29.00 | 1.010 | +29.00 [+17.58, +40.48] | +0.050 [-0.723, +0.773] | gate better |
|  |  | cal-few (a) | 925 | 18 | 0.38 | 8.308 | +0.38 [+0.00, +0.90] | +7.347 [+4.528, +10.301] | gate better |
|  |  | cal-10% (a) | 1,877 | 209 | 4.35 | 5.911 | +4.35 [+2.12, +6.88] | +4.950 [+2.722, +7.365] | gate better |
|  |  | ranking cut (a) | 2,264 | 321 | 6.69 | 5.106 | +6.69 [+3.69, +9.79] | +4.145 [+2.153, +6.330] | gate better |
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
|  | clean-stream variant (ours) | cal-regret (b) | 4,800 | 2,088 | 43.50 | 2.925 | +43.46 [+29.71, +56.83] | +2.773 [+1.726, +3.782] | gate better |
|  |  | cal-few (b) | 1,222 | 13 | 0.27 | 4.802 | +0.23 [+0.04, +0.44]† | +4.651 [+2.146, +7.514] | gate better |
|  |  | cal-10% (b) | 1,783 | 186 | 3.88 | 3.961 | +3.83 [+2.19, +5.60] | +3.809 [+1.537, +6.475] | gate better |
|  |  | ranking cut (b) | 2,379 | 540 | 11.25 | 3.574 | +11.21 [+7.31, +15.08] | +3.423 [+1.353, +5.909] | gate better |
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
|  | clean-stream variant (ours) | cal-regret (b) | 4,800 | 1,377 | 28.69 | 0.740 | +28.62 [+16.42, +40.08] | +0.613 [+0.199, +1.039] | gate better |
|  |  | cal-few (b) | 1,013 | 11 | 0.23 | 7.747 | +0.17 [+0.02, +0.33]† | +7.620 [+4.460, +11.203] | gate better |
|  |  | cal-10% (b) | 2,531 | 261 | 5.44 | 3.910 | +5.38 [+2.67, +8.44] | +3.783 [+1.394, +6.704] | gate better |
|  |  | ranking cut (b) | 3,063 | 497 | 10.35 | 3.322 | +10.29 [+5.56, +15.23] | +3.196 [+0.991, +5.945] | gate better |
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
|  | clean-stream variant (ours) | cal-regret (b) | 4,746 | 1,374 | 28.62 | 1.011 | +28.58 [+17.29, +39.98] | +0.857 [+0.450, +1.258] | gate better |
|  |  | cal-few (b) | 912 | 12 | 0.25 | 8.320 | +0.21 [+0.02, +0.46]† | +8.167 [+5.380, +11.069] | gate better |
|  |  | cal-10% (b) | 1,863 | 187 | 3.90 | 5.858 | +3.85 [+1.96, +5.96] | +5.705 [+3.554, +8.052] | gate better |
|  |  | ranking cut (b) | 2,977 | 618 | 12.88 | 3.944 | +12.83 [+7.23, +18.60] | +3.790 [+2.205, +5.576] | gate better |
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
| Tent | AETTA | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | TTA/ALine-style, set H33 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | TTA/ALine-style, set H97 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | TTA/ALine-style, pair filter 0.05 to 0.98 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | clean-stream variant (ours) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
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
| EATA | AETTA | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | TTA/ALine-style, set H33 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | TTA/ALine-style, set H97 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | TTA/ALine-style, pair filter 0.05 to 0.98 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | clean-stream variant (ours) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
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
| SAR | AETTA | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | TTA/ALine-style, set H33 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | TTA/ALine-style, set H97 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | TTA/ALine-style, pair filter 0.05 to 0.98 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | clean-stream variant (ours) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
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

### ResNet-18: POEM-style, replayed (not the published method)

| Conditions | Rule | Harmed | Adapted | Accuracy change against the frozen model (points) |
|---|---|---:|---:|---:|
| all conditions | always POEM-style, replayed | 4,263 of 4,800 | 4,800 | -30.35 [-35.34, -25.11] |
|  | always Tent | 2,088 of 4,800 | 4,800 | 6.85 [2.57, 11.08] |
|  | gate on Tent | 2 of 4,800 | 2,379 | 9.62 [6.05, 13.17] |
|  | always EATA | 1,377 of 4,800 | 4,800 | 12.05 [7.81, 16.20] |
|  | gate on EATA | 3 of 4,800 | 3,063 | 12.66 [8.50, 16.76] |
|  | always SAR | 1,399 of 4,800 | 4,800 | 11.60 [7.38, 15.73] |
|  | gate on SAR | 2 of 4,800 | 2,977 | 12.40 [8.36, 16.39] |

### Long streams, learning rate 0.001, batches of 16

Online: the 8,000 stream images, each predicted before the update on its batch. Pool: 2,000 other images after the stream has ended. Harmed: change at or below zero. The gate takes no part. In the paper's own CIFAR-100-C plots POEM fails at the rate 0.001 with batches of 4; its best rates there are 0.0001 (short streams) and 0.00001 (long streams), read by eye. The row at 0.001 is therefore no fair test of POEM; read it with the other five rates. Clean streams: the paper has no clean-stream result with batch normalization. Batch statistics shift the entropies even on clean data, so "no shift" need not hold for the monitor here (our inference).

| Streams | Run | Harmed, online | Online change (points) | Harmed, pool | Change on the pool (points) |
|---|---|---:|---:|---:|---:|
| severity 1 | POEM, rate 0.001 | 75 of 75 | -56.42 [-61.97, -49.43] | 75 of 75 | -61.35 [-67.44, -53.89] |
|  | POEM, basic loss, rate 0.001 | 50 of 75 | 1.36 [-2.90, 6.67] | 18 of 75 | 7.24 [2.86, 12.70] |
|  | Tent, rate 0.001 | 50 of 75 | -0.79 [-5.05, 4.49] | 40 of 75 | 3.33 [-0.82, 8.41] |
|  | EATA, rate 0.001 | 50 of 75 | -0.15 [-4.20, 4.91] | 25 of 75 | 5.53 [1.50, 10.49] |
|  | SAR, rate 0.001 | 50 of 75 | 1.27 [-2.93, 6.47] | 19 of 75 | 6.81 [2.55, 12.06] |
|  | Batch statistics only | 50 of 75 | -1.52 [-5.33, 3.30] | 39 of 75 | 3.56 [-0.17, 8.24] |
| severity 5 | POEM, rate 0.001 | 75 of 75 | -26.90 [-34.85, -19.10] | 75 of 75 | -29.77 [-37.97, -21.75] |
|  | POEM, basic loss, rate 0.001 | 0 of 75 | 21.27 [14.33, 28.17] | 0 of 75 | 27.10 [20.22, 33.94] |
|  | Tent, rate 0.001 | 15 of 75 | 17.98 [11.30, 24.56] | 7 of 75 | 19.71 [13.06, 26.30] |
|  | EATA, rate 0.001 | 8 of 75 | 18.74 [12.14, 25.34] | 0 of 75 | 24.57 [17.94, 31.21] |
|  | SAR, rate 0.001 | 7 of 75 | 19.40 [12.66, 26.34] | 0 of 75 | 23.06 [16.09, 30.38] |
|  | Batch statistics only | 15 of 75 | 16.85 [10.43, 23.37] | 0 of 75 | 21.87 [15.36, 28.54] |
| clean streams | POEM, rate 0.001 | 5 of 5 | -67.88 | 5 of 5 | -74.80 |
|  | POEM, basic loss, rate 0.001 | 5 of 5 | -6.73 | 5 of 5 | -1.35 |
|  | Tent, rate 0.001 | 5 of 5 | -9.13 | 5 of 5 | -4.77 |
|  | EATA, rate 0.001 | 5 of 5 | -8.10 | 5 of 5 | -2.69 |
|  | SAR, rate 0.001 | 5 of 5 | -6.85 | 5 of 5 | -1.53 |
|  | Batch statistics only | 5 of 5 | -8.76 | 5 of 5 | -3.63 |

### MORPHEUS-style on long streams of severity 5: choosing among six actions

Harmed: an adapted model was chosen and is not better than the frozen one. Intervals over the types. All actions use the rate 0.001. The action POEM needs the same caution as its own row: In the paper's own CIFAR-100-C plots POEM fails at the rate 0.001 with batches of 4; its best rates there are 0.0001 (short streams) and 0.00001 (long streams), read by eye. The row at 0.001 is therefore no fair test of POEM; read it with the other five rates.

| Rule | Chosen: frozen / Batch statistics only / Tent / EATA / SAR / POEM | Harmed | Regret against the best | Best choice (%) | Accuracy change (points) |
|---|---:|---:|---:|---:|---:|
| MORPHEUS-style, entropy | 1 / 0 / 5 / 4 / 65 / 0 | 12 | 1.48 [0.61, 2.49] | 56.0 | 18.80 [12.15, 25.53] |
| MORPHEUS-style, geometry (appendix) | 0 / 0 / 6 / 23 / 46 / 0 | 12 | 1.33 [0.70, 2.02] | 41.3 | 18.94 [12.13, 25.78] |
| MORPHEUS-style, geometry (text) | 0 / 0 / 6 / 16 / 53 / 0 | 7 | 1.44 [0.62, 2.42] | 48.0 | 18.84 [12.40, 25.34] |
| best on average on the other types | 0 / 0 / 0 / 0 / 75 / 0 | 7 | 0.87 [0.16, 1.84] | 69.3 | 19.40 [12.66, 26.34] |
| always Frozen model | 75 / 0 / 0 / 0 / 0 / 0 | 0 | 20.28 [13.45, 27.20] | 2.7 | 0.00 [0.00, 0.00] |
| always Batch statistics only | 0 / 75 / 0 / 0 / 0 / 0 | 15 | 3.43 [2.57, 4.34] | 0.0 | 16.85 [10.43, 23.37] |
| always Tent | 0 / 0 / 75 / 0 / 0 / 0 | 15 | 2.29 [1.80, 3.00] | 8.0 | 17.98 [11.30, 24.56] |
| always EATA | 0 / 0 / 0 / 75 / 0 / 0 | 8 | 1.53 [0.95, 2.17] | 20.0 | 18.74 [12.14, 25.34] |
| always SAR | 0 / 0 / 0 / 0 / 75 / 0 | 7 | 0.87 [0.16, 1.84] | 69.3 | 19.40 [12.66, 26.34] |
| always POEM | 0 / 0 / 0 / 0 / 0 / 75 | 75 | 47.18 [43.00, 51.18] | 0.0 | -26.90 [-34.85, -19.10] |

### MORPHEUS-style on long streams: predicted online accuracy

| Form | Action | R^2 | Mean absolute error (points) |
|---|---|---:|---:|
| entropy | Frozen model | -0.99 | 17.59 |
| entropy | Batch statistics only | -1.40 | 13.35 |
| entropy | Tent | -1.19 | 11.43 |
| entropy | EATA | -1.33 | 12.18 |
| entropy | SAR | -1.23 | 13.74 |
| entropy | POEM | -0.98 | 1.15 |
| geometry (appendix) | Frozen model | 0.91 | 3.44 |
| geometry (appendix) | Batch statistics only | 0.09 | 7.81 |
| geometry (appendix) | Tent | -0.04 | 7.62 |
| geometry (appendix) | EATA | 0.02 | 7.50 |
| geometry (appendix) | SAR | 0.02 | 8.36 |
| geometry (appendix) | POEM | -0.36 | 0.96 |
| geometry (text) | Frozen model | 0.91 | 3.27 |
| geometry (text) | Batch statistics only | 0.06 | 7.37 |
| geometry (text) | Tent | -0.17 | 7.75 |
| geometry (text) | EATA | -0.11 | 7.57 |
| geometry (text) | SAR | -0.21 | 8.90 |
| geometry (text) | POEM | -0.25 | 0.88 |

### Long streams, POEM at all six learning rates

Online: the 8,000 stream images, each predicted before the update on its batch. Pool: 2,000 other images after the stream has ended. Harmed: change at or below zero. The gate takes no part. No rate was picked on the results; 0.001 is the row fixed in advance.

| Streams | Run | Harmed, online | Online change (points) | Harmed, pool | Change on the pool (points) |
|---|---|---:|---:|---:|---:|
| severity 1 | POEM, rate 1e-05 | 50 of 75 | 1.22 [-2.93, 6.38] | 10 of 75 | 8.04 [3.75, 13.33] |
|  | POEM, rate 5e-05 | 50 of 75 | 1.35 [-2.94, 6.69] | 22 of 75 | 6.73 [2.33, 12.15] |
|  | POEM, rate 0.0001 | 50 of 75 | -1.97 [-5.65, 2.49] | 42 of 75 | 0.34 [-2.57, 3.56] |
|  | POEM, rate 0.0005 | 75 of 75 | -50.40 [-55.28, -44.17] | 75 of 75 | -60.45 [-66.44, -53.07] |
|  | POEM, rate 0.001 | 75 of 75 | -56.42 [-61.97, -49.43] | 75 of 75 | -61.35 [-67.44, -53.89] |
|  | POEM, rate 0.005 | 75 of 75 | -59.80 [-65.72, -52.48] | 75 of 75 | -61.46 [-67.53, -54.02] |
|  | POEM, basic loss, rate 1e-05 | 50 of 75 | -1.34 [-5.17, 3.50] | 33 of 75 | 3.96 [0.20, 8.67] |
|  | POEM, basic loss, rate 5e-05 | 50 of 75 | -0.70 [-4.61, 4.22] | 24 of 75 | 5.18 [1.26, 10.06] |
|  | POEM, basic loss, rate 0.0001 | 50 of 75 | -0.07 [-4.06, 4.92] | 20 of 75 | 6.34 [2.30, 11.34] |
|  | POEM, basic loss, rate 0.0005 | 50 of 75 | 1.64 [-2.60, 6.92] | 7 of 75 | 8.16 [3.78, 13.61] |
|  | POEM, basic loss, rate 0.001 | 50 of 75 | 1.36 [-2.90, 6.67] | 18 of 75 | 7.24 [2.86, 12.70] |
|  | POEM, basic loss, rate 0.005 | 69 of 75 | -13.00 [-16.17, -9.46] | 75 of 75 | -20.69 [-25.60, -16.52] |
| severity 5 | POEM, rate 1e-05 | 0 of 75 | 20.75 [13.93, 27.56] | 0 of 75 | 28.66 [21.72, 35.61] |
|  | POEM, rate 5e-05 | 0 of 75 | 20.97 [14.14, 27.85] | 0 of 75 | 25.17 [18.45, 32.16] |
|  | POEM, rate 0.0001 | 18 of 75 | 12.20 [4.96, 19.57] | 30 of 75 | 5.24 [-4.53, 15.09] |
|  | POEM, rate 0.0005 | 74 of 75 | -23.85 [-31.43, -16.36] | 75 of 75 | -29.17 [-37.28, -21.18] |
|  | POEM, rate 0.001 | 75 of 75 | -26.90 [-34.85, -19.10] | 75 of 75 | -29.77 [-37.97, -21.75] |
|  | POEM, rate 0.005 | 75 of 75 | -28.99 [-37.11, -20.97] | 75 of 75 | -30.12 [-38.32, -22.05] |
|  | POEM, basic loss, rate 1e-05 | 15 of 75 | 17.09 [10.65, 23.62] | 0 of 75 | 22.41 [15.90, 29.08] |
|  | POEM, basic loss, rate 5e-05 | 12 of 75 | 18.00 [11.45, 24.61] | 0 of 75 | 24.32 [17.61, 31.09] |
|  | POEM, basic loss, rate 0.0001 | 8 of 75 | 18.91 [12.24, 25.58] | 0 of 75 | 26.02 [19.20, 32.84] |
|  | POEM, basic loss, rate 0.0005 | 0 of 75 | 21.56 [14.66, 28.42] | 0 of 75 | 28.89 [21.91, 35.79] |
|  | POEM, basic loss, rate 0.001 | 0 of 75 | 21.27 [14.33, 28.17] | 0 of 75 | 27.10 [20.22, 33.94] |
|  | POEM, basic loss, rate 0.005 | 40 of 75 | -2.48 [-9.29, 4.31] | 70 of 75 | -18.26 [-25.24, -11.58] |
| clean streams | POEM, rate 1e-05 | 5 of 5 | -6.64 | 4 of 5 | -0.40 |
|  | POEM, rate 5e-05 | 5 of 5 | -6.93 | 5 of 5 | -2.19 |
|  | POEM, rate 0.0001 | 5 of 5 | -8.77 | 5 of 5 | -4.52 |
|  | POEM, rate 0.0005 | 5 of 5 | -59.04 | 5 of 5 | -72.94 |
|  | POEM, rate 0.001 | 5 of 5 | -67.88 | 5 of 5 | -74.80 |
|  | POEM, rate 0.005 | 5 of 5 | -72.47 | 5 of 5 | -75.27 |
|  | POEM, basic loss, rate 1e-05 | 5 of 5 | -8.65 | 5 of 5 | -3.40 |
|  | POEM, basic loss, rate 5e-05 | 5 of 5 | -8.14 | 5 of 5 | -2.50 |
|  | POEM, basic loss, rate 0.0001 | 5 of 5 | -7.66 | 5 of 5 | -1.63 |
|  | POEM, basic loss, rate 0.0005 | 5 of 5 | -6.56 | 4 of 5 | -0.53 |
|  | POEM, basic loss, rate 0.001 | 5 of 5 | -6.73 | 5 of 5 | -1.35 |
|  | POEM, basic loss, rate 0.005 | 5 of 5 | -16.29 | 5 of 5 | -17.55 |

### Long streams, Tent, EATA and SAR at all six learning rates

Online: the 8,000 stream images, each predicted before the update on its batch. Pool: 2,000 other images after the stream has ended. Harmed: change at or below zero. The gate takes no part. No rate was picked on the results; 0.001 is the row fixed in advance.

| Streams | Run | Harmed, online | Online change (points) | Harmed, pool | Change on the pool (points) |
|---|---|---:|---:|---:|---:|
| severity 1 | Tent, rate 1e-05 | 50 of 75 | -1.27 [-5.10, 3.58] | 32 of 75 | 4.10 [0.33, 8.80] |
|  | Tent, rate 5e-05 | 50 of 75 | -0.46 [-4.39, 4.47] | 24 of 75 | 5.56 [1.62, 10.44] |
|  | Tent, rate 0.0001 | 50 of 75 | 0.21 [-3.80, 5.22] | 18 of 75 | 6.69 [2.60, 11.74] |
|  | Tent, rate 0.0005 | 50 of 75 | 1.19 [-3.10, 6.53] | 19 of 75 | 7.25 [2.87, 12.73] |
|  | Tent, rate 0.001 | 50 of 75 | -0.79 [-5.05, 4.49] | 40 of 75 | 3.33 [-0.82, 8.41] |
|  | Tent, rate 0.005 | 75 of 75 | -49.29 [-54.51, -42.74] | 75 of 75 | -60.15 [-66.21, -52.72] |
|  | EATA, rate 1e-05 | 50 of 75 | -1.37 [-5.19, 3.46] | 35 of 75 | 3.86 [0.11, 8.55] |
|  | EATA, rate 5e-05 | 50 of 75 | -1.05 [-4.91, 3.82] | 32 of 75 | 4.33 [0.55, 9.04] |
|  | EATA, rate 0.0001 | 50 of 75 | -0.86 [-4.75, 4.05] | 29 of 75 | 4.62 [0.81, 9.38] |
|  | EATA, rate 0.0005 | 50 of 75 | -0.27 [-4.27, 4.73] | 26 of 75 | 5.38 [1.41, 10.27] |
|  | EATA, rate 0.001 | 50 of 75 | -0.15 [-4.20, 4.91] | 25 of 75 | 5.53 [1.50, 10.49] |
|  | EATA, rate 0.005 | 50 of 75 | -1.74 [-5.88, 3.39] | 36 of 75 | 3.52 [-0.56, 8.52] |
|  | SAR, rate 1e-05 | 50 of 75 | -1.29 [-5.13, 3.56] | 32 of 75 | 4.03 [0.26, 8.74] |
|  | SAR, rate 5e-05 | 50 of 75 | -0.52 [-4.47, 4.45] | 24 of 75 | 5.45 [1.47, 10.38] |
|  | SAR, rate 0.0001 | 50 of 75 | 0.23 [-3.79, 5.26] | 18 of 75 | 6.73 [2.61, 11.83] |
|  | SAR, rate 0.0005 | 50 of 75 | 1.83 [-2.45, 7.14] | 11 of 75 | 7.96 [3.57, 13.40] |
|  | SAR, rate 0.001 | 50 of 75 | 1.27 [-2.93, 6.47] | 19 of 75 | 6.81 [2.55, 12.06] |
|  | SAR, rate 0.005 | 75 of 75 | -25.62 [-29.91, -21.69] | 73 of 75 | -37.10 [-43.80, -30.40] |
| severity 5 | Tent, rate 1e-05 | 15 of 75 | 17.16 [10.72, 23.68] | 0 of 75 | 22.52 [16.01, 29.16] |
|  | Tent, rate 5e-05 | 11 of 75 | 18.21 [11.68, 24.79] | 0 of 75 | 24.66 [18.02, 31.33] |
|  | Tent, rate 0.0001 | 5 of 75 | 19.15 [12.52, 25.75] | 0 of 75 | 26.28 [19.57, 32.92] |
|  | Tent, rate 0.0005 | 1 of 75 | 20.96 [14.17, 27.64] | 0 of 75 | 27.22 [20.46, 33.83] |
|  | Tent, rate 0.001 | 15 of 75 | 17.98 [11.30, 24.56] | 7 of 75 | 19.71 [13.06, 26.30] |
|  | Tent, rate 0.005 | 73 of 75 | -22.40 [-30.09, -14.82] | 75 of 75 | -28.92 [-37.08, -20.86] |
|  | EATA, rate 1e-05 | 15 of 75 | 17.02 [10.59, 23.54] | 0 of 75 | 22.19 [15.70, 28.85] |
|  | EATA, rate 5e-05 | 15 of 75 | 17.39 [10.93, 23.92] | 0 of 75 | 22.83 [16.31, 29.45] |
|  | EATA, rate 0.0001 | 14 of 75 | 17.67 [11.19, 24.21] | 0 of 75 | 23.23 [16.66, 29.89] |
|  | EATA, rate 0.0005 | 10 of 75 | 18.46 [11.91, 25.05] | 0 of 75 | 24.35 [17.73, 31.03] |
|  | EATA, rate 0.001 | 8 of 75 | 18.74 [12.14, 25.34] | 0 of 75 | 24.57 [17.94, 31.21] |
|  | EATA, rate 0.005 | 15 of 75 | 17.10 [10.45, 23.71] | 1 of 75 | 22.11 [15.48, 28.69] |
|  | SAR, rate 1e-05 | 15 of 75 | 17.20 [10.73, 23.74] | 0 of 75 | 22.62 [16.06, 29.28] |
|  | SAR, rate 5e-05 | 10 of 75 | 18.41 [11.82, 25.01] | 0 of 75 | 25.02 [18.27, 31.79] |
|  | SAR, rate 0.0001 | 3 of 75 | 19.47 [12.78, 26.15] | 0 of 75 | 26.79 [19.97, 33.60] |
|  | SAR, rate 0.0005 | 0 of 75 | 21.56 [14.72, 28.40] | 0 of 75 | 28.06 [21.23, 34.94] |
|  | SAR, rate 0.001 | 7 of 75 | 19.40 [12.66, 26.34] | 0 of 75 | 23.06 [16.09, 30.38] |
|  | SAR, rate 0.005 | 63 of 75 | -15.18 [-22.51, -7.49] | 60 of 75 | -18.18 [-26.66, -9.57] |
| clean streams | Tent, rate 1e-05 | 5 of 5 | -8.57 | 5 of 5 | -3.27 |
|  | Tent, rate 5e-05 | 5 of 5 | -7.96 | 5 of 5 | -2.14 |
|  | Tent, rate 0.0001 | 5 of 5 | -7.41 | 5 of 5 | -1.48 |
|  | Tent, rate 0.0005 | 5 of 5 | -7.03 | 5 of 5 | -1.79 |
|  | Tent, rate 0.001 | 5 of 5 | -9.13 | 5 of 5 | -4.77 |
|  | Tent, rate 0.005 | 5 of 5 | -61.13 | 5 of 5 | -73.58 |
|  | EATA, rate 1e-05 | 5 of 5 | -8.65 | 5 of 5 | -3.52 |
|  | EATA, rate 5e-05 | 5 of 5 | -8.39 | 5 of 5 | -3.18 |
|  | EATA, rate 0.0001 | 5 of 5 | -8.28 | 5 of 5 | -3.09 |
|  | EATA, rate 0.0005 | 5 of 5 | -8.01 | 5 of 5 | -2.79 |
|  | EATA, rate 0.001 | 5 of 5 | -8.10 | 5 of 5 | -2.69 |
|  | EATA, rate 0.005 | 5 of 5 | -9.55 | 5 of 5 | -4.45 |
|  | SAR, rate 1e-05 | 5 of 5 | -8.62 | 5 of 5 | -3.28 |
|  | SAR, rate 5e-05 | 5 of 5 | -8.06 | 5 of 5 | -2.34 |
|  | SAR, rate 0.0001 | 5 of 5 | -7.47 | 5 of 5 | -1.27 |
|  | SAR, rate 0.0005 | 5 of 5 | -6.42 | 4 of 5 | -0.50 |
|  | SAR, rate 0.001 | 5 of 5 | -6.85 | 5 of 5 | -1.53 |
|  | SAR, rate 0.005 | 5 of 5 | -19.55 | 5 of 5 | -19.78 |

### Long streams, batches of 4, stream seed 0

Online: the 8,000 stream images, each predicted before the update on its batch. Pool: 2,000 other images after the stream has ended. Harmed: change at or below zero. The gate takes no part. In the paper's own CIFAR-100-C plots POEM fails at the rate 0.001 with batches of 4; its best rates there are 0.0001 (short streams) and 0.00001 (long streams), read by eye. The row at 0.001 is therefore no fair test of POEM; read it with the other five rates.

| Streams | Run | Harmed, online | Online change (points) | Harmed, pool | Change on the pool (points) |
|---|---|---:|---:|---:|---:|
| severity 1 | POEM, rate 0.001 | 15 of 15 | -60.59 [-66.54, -53.24] | 15 of 15 | -61.55 [-67.71, -54.04] |
|  | POEM, basic loss, rate 0.001 | 15 of 15 | -47.84 [-52.92, -41.50] | 15 of 15 | -58.92 [-65.12, -51.44] |
|  | Tent, rate 0.001 | 15 of 15 | -53.74 [-59.13, -47.03] | 15 of 15 | -59.78 [-65.91, -52.37] |
|  | EATA, rate 0.001 | 14 of 15 | -15.88 [-20.02, -10.76] | 8 of 15 | 2.50 [-1.68, 7.54] |
|  | SAR, rate 0.001 | 15 of 15 | -35.67 [-40.81, -29.62] | 12 of 15 | -17.21 [-27.74, -7.39] |
|  | Batch statistics only | 14 of 15 | -14.96 [-18.85, -10.02] | 7 of 15 | 3.48 [-0.28, 8.26] |
| severity 5 | POEM, rate 0.001 | 15 of 15 | -29.48 [-37.65, -21.39] | 15 of 15 | -30.05 [-38.22, -22.03] |
|  | POEM, basic loss, rate 0.001 | 14 of 15 | -21.47 [-28.93, -14.12] | 15 of 15 | -27.94 [-36.17, -19.93] |
|  | Tent, rate 0.001 | 15 of 15 | -24.92 [-32.78, -17.20] | 15 of 15 | -28.57 [-36.72, -20.61] |
|  | EATA, rate 0.001 | 5 of 15 | 2.41 [-4.46, 9.44] | 1 of 15 | 17.05 [9.47, 24.71] |
|  | SAR, rate 0.001 | 11 of 15 | -9.30 [-17.31, -1.58] | 6 of 15 | -2.93 [-11.76, 5.17] |
|  | Batch statistics only | 5 of 15 | 4.89 [-1.89, 11.68] | 0 of 15 | 21.91 [15.45, 28.49] |
| clean streams | POEM, rate 0.001 | 1 of 1 | -73.54 | 1 of 1 | -76.05 |
|  | POEM, basic loss, rate 0.001 | 1 of 1 | -56.95 | 1 of 1 | -73.30 |
|  | Tent, rate 0.001 | 1 of 1 | -64.76 | 1 of 1 | -74.65 |
|  | EATA, rate 0.001 | 1 of 1 | -22.18 | 1 of 1 | -3.05 |
|  | SAR, rate 0.001 | 1 of 1 | -53.84 | 1 of 1 | -14.15 |
|  | Batch statistics only | 1 of 1 | -22.04 | 1 of 1 | -3.00 |

### TTA/ALine-style on long streams: six models that differ in the learning rate

| Severity | Run | Streams | Error of ALine-D (points) | Error, frozen model (points) | Right sign of the gain (%) | Streams where adapting helps |
|---|---|---:|---:|---:|---:|---:|
| severity 5 | Tent, rate 1e-05 | 75 | 8.00 | 22.79 | 73.3 | 60 |
| severity 5 | Tent, rate 5e-05 | 75 | 9.62 | 22.79 | 78.7 | 64 |
| severity 5 | Tent, rate 0.0001 | 75 | 9.05 | 22.79 | 82.7 | 70 |
| severity 5 | Tent, rate 0.0005 | 75 | 4.30 | 22.79 | 68.0 | 74 |
| severity 5 | Tent, rate 0.001 | 75 | 3.26 | 22.79 | 60.0 | 60 |
| severity 5 | Tent, rate 0.005 | 75 | 1.39 | 22.79 | 97.3 | 2 |
| severity 5 | EATA, rate 1e-05 | 75 | 4.09 | 22.79 | 57.3 | 60 |
| severity 5 | EATA, rate 5e-05 | 75 | 4.69 | 22.79 | 69.3 | 60 |
| severity 5 | EATA, rate 0.0001 | 75 | 4.90 | 22.79 | 69.3 | 61 |
| severity 5 | EATA, rate 0.0005 | 75 | 4.87 | 22.79 | 70.7 | 65 |
| severity 5 | EATA, rate 0.001 | 75 | 4.60 | 22.79 | 64.0 | 67 |
| severity 5 | EATA, rate 0.005 | 75 | 2.98 | 22.79 | 53.3 | 60 |
| severity 5 | SAR, rate 1e-05 | 75 | 7.77 | 22.79 | 78.7 | 60 |
| severity 5 | SAR, rate 5e-05 | 75 | 9.41 | 22.79 | 80.0 | 65 |
| severity 5 | SAR, rate 0.0001 | 75 | 8.66 | 22.79 | 86.7 | 72 |
| severity 5 | SAR, rate 0.0005 | 75 | 3.52 | 22.79 | 69.3 | 75 |
| severity 5 | SAR, rate 0.001 | 75 | 2.05 | 22.79 | 49.3 | 68 |
| severity 5 | SAR, rate 0.005 | 75 | 1.93 | 22.79 | 84.0 | 12 |
| severity 5 | POEM, rate 1e-05 | 75 | 6.61 | 22.79 | 81.3 | 75 |
| severity 5 | POEM, rate 5e-05 | 75 | 5.44 | 22.79 | 77.3 | 75 |
| severity 5 | POEM, rate 0.0001 | 75 | 4.29 | 22.79 | 56.0 | 57 |
| severity 5 | POEM, rate 0.0005 | 75 | 1.47 | 22.79 | 98.7 | 1 |
| severity 5 | POEM, rate 0.001 | 75 | 0.97 | 22.79 | 100.0 | 0 |
| severity 5 | POEM, rate 0.005 | 75 | 0.39 | 22.79 | 100.0 | 0 |
| severity 1 | Tent, rate 1e-05 | 75 | 2.34 | 4.43 | 88.0 | 25 |
| severity 1 | Tent, rate 5e-05 | 75 | 2.60 | 4.43 | 98.7 | 25 |
| severity 1 | Tent, rate 0.0001 | 75 | 2.36 | 4.43 | 98.7 | 25 |
| severity 1 | Tent, rate 0.0005 | 75 | 1.34 | 4.43 | 100.0 | 25 |
| severity 1 | Tent, rate 0.001 | 75 | 0.87 | 4.43 | 82.7 | 25 |
| severity 1 | Tent, rate 0.005 | 75 | 0.57 | 4.43 | 100.0 | 0 |
| severity 1 | EATA, rate 1e-05 | 75 | 1.42 | 4.43 | 77.3 | 25 |
| severity 1 | EATA, rate 5e-05 | 75 | 1.65 | 4.43 | 80.0 | 25 |
| severity 1 | EATA, rate 0.0001 | 75 | 1.83 | 4.43 | 84.0 | 25 |
| severity 1 | EATA, rate 0.0005 | 75 | 1.95 | 4.43 | 92.0 | 25 |
| severity 1 | EATA, rate 0.001 | 75 | 1.97 | 4.43 | 86.7 | 25 |
| severity 1 | EATA, rate 0.005 | 75 | 1.31 | 4.43 | 74.7 | 25 |
| severity 1 | SAR, rate 1e-05 | 75 | 2.32 | 4.43 | 89.3 | 25 |
| severity 1 | SAR, rate 5e-05 | 75 | 2.61 | 4.43 | 97.3 | 25 |
| severity 1 | SAR, rate 0.0001 | 75 | 2.46 | 4.43 | 98.7 | 25 |
| severity 1 | SAR, rate 0.0005 | 75 | 1.13 | 4.43 | 98.7 | 25 |
| severity 1 | SAR, rate 0.001 | 75 | 1.14 | 4.43 | 89.3 | 25 |
| severity 1 | SAR, rate 0.005 | 75 | 0.98 | 4.43 | 100.0 | 0 |
| severity 1 | POEM, rate 1e-05 | 75 | 1.89 | 4.43 | 98.7 | 25 |
| severity 1 | POEM, rate 5e-05 | 75 | 1.64 | 4.43 | 98.7 | 25 |
| severity 1 | POEM, rate 0.0001 | 75 | 1.33 | 4.43 | 81.3 | 25 |
| severity 1 | POEM, rate 0.0005 | 75 | 0.56 | 4.43 | 100.0 | 0 |
| severity 1 | POEM, rate 0.001 | 75 | 0.38 | 4.43 | 100.0 | 0 |
| severity 1 | POEM, rate 0.005 | 75 | 0.22 | 4.43 | 100.0 | 0 |

### ResNet-18: adapting on clean streams (description)

| Candidate, strength | Settings | Harmed | Mean change (points) | Range (points) |
|---|---:|---:|---:|---:|
| Tent, mild | 80 | 80 | -6.05 | -9.40 to -2.95 |
| Tent, aggressive | 80 | 80 | -12.48 | -18.75 to -4.80 |
| EATA, mild | 80 | 80 | -3.69 | -5.60 to -2.10 |
| EATA, aggressive | 80 | 80 | -4.69 | -6.65 to -3.15 |
| SAR, mild | 80 | 80 | -4.22 | -10.45 to -1.40 |
| SAR, aggressive | 80 | 80 | -5.08 | -21.65 to -1.80 |

### VGG-16 with batch normalization: the gate with the types represented (D1)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved.

| Candidate | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate | 2,557 | 7 | 0.15 | 0.121 |  |  | 1,427 FREEZE, 816 ABSTAIN |
|  | Point rule | 2,956 | 108 | 2.25 | 0.037 | +2.10 [+0.88, +3.58] | -0.084 [-0.150, -0.021] | trade-off |
|  | Always adapt | 4,800 | 1,877 | 39.10 | 1.822 | +38.96 [+24.48, +53.31] | +1.701 [+0.945, +2.444] | gate better |
|  | Always freeze | 0 | 0 | 0.00 | 9.422 | -0.15 [-0.33, -0.02]† | +9.301 [+5.959, +12.774] | gate better |
| EATA | Gate | 3,004 | 14 | 0.29 | 0.095 |  |  | 1,031 FREEZE, 765 ABSTAIN |
|  | Point rule | 3,341 | 105 | 2.19 | 0.026 | +1.90 [+0.29, +3.96]† | -0.068 [-0.152, +0.003] | no resolved difference |
|  | Always adapt | 4,800 | 1,502 | 31.29 | 0.824 | +31.00 [+17.83, +43.92] | +0.729 [+0.338, +1.125] | gate better |
|  | Always freeze | 0 | 0 | 0.00 | 11.003 | -0.29 [-0.83, +0.00] | +10.909 [+7.285, +14.541] | gate better |
| SAR | Gate | 3,060 | 4 | 0.08 | 0.088 |  |  | 942 FREEZE, 798 ABSTAIN |
|  | Point rule | 3,357 | 85 | 1.77 | 0.025 | +1.69 [+0.25, +3.40]† | -0.064 [-0.122, -0.015] | other rule better |
|  | Always adapt | 4,800 | 1,449 | 30.19 | 0.784 | +30.10 [+17.62, +42.48] | +0.696 [+0.337, +1.066] | gate better |
|  | Always freeze | 0 | 0 | 0.00 | 11.151 | -0.08 [-0.17, -0.02] | +11.062 [+7.473, +14.695] | trade-off |

### VGG-16 with batch normalization: designs with an unseen corruption type

Designs: D1: types represented; D1-group: types represented, whole condition groups; U1: type held out, shared design of the earlier study; D2: type held out, radius from seen types; D3: type held out, radius from held-out types; D3-type: type held out, largest type radius; D-split: disjoint types, pooled residuals; D-split-type: disjoint types, largest type radius; D-family: family held out. D-split: means over the random divisions; no division is shown alone.

| Candidate | Design | Inclusion (%) | Lowest type (%) | Types below 80 / 90% | Radius | ADAPT / FREEZE / ABSTAIN | False ADAPT | False FREEZE | Regret | Always adapt minus gate | Point rule minus gate | Regret, change against D2 | Reading | Always freeze minus gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Tent | D1 | 89.6 | 75.9 (frost) | 2 / 6 | 2.54 | 2,557 / 1,427 / 816 | 7 | 3 | 0.121 | +1.701 [+0.945, +2.444] | -0.084 [-0.150, -0.021] |  | restores pooled inclusion, but not for gaussian noise, frost | +9.301 [+5.959, +12.774] |
|  | D1-group | 90.2 | 76.9 (frost) | 1 / 5 | 2.73 | 2,543 / 1,388 / 869 | 13 | 4 | 0.135 | +1.687 [+0.927, +2.433] | -0.093 [-0.162, -0.026] |  | restores pooled inclusion, but not for frost | +9.287 [+5.939, +12.759] |
|  | U1 | 71.9 | 45.9 (impulse noise) | 10 / 11 | 3.30 | 2,361 / 1,212 / 1,227 | 16 | 1 | 0.314 | +1.508 [+0.600, +2.370] | -0.236 [-0.522, -0.007]† |  | does not restore inclusion | +9.108 [+5.782, +12.566] |
|  | D2 | 69.0 | 44.1 (impulse noise) | 9 / 11 | 2.60 | 2,530 / 1,412 / 858 | 12 | 7 | 0.165 | +1.658 [+0.855, +2.434] | -0.102 [-0.255, +0.014] |  | does not restore inclusion | +9.257 [+5.907, +12.709] |
|  | D3 | 89.1 | 50.0 (contrast) | 4 / 4 | 6.37 | 2,137 / 511 / 2,152 | 0 | 0 | 0.548 | +1.275 [+0.285, +2.216] | -0.481 [-0.828, -0.164] | +0.383 [+0.131, +0.676] | restores pooled inclusion, but not for impulse noise, defocus blur, frost, contrast | +8.875 [+5.563, +12.352] |
|  | D3-type | 96.7 | 50.0 (contrast) | 1 / 1 | 22.11 | 486 / 18 / 4,296 | 0 | 0 | 6.274 | -4.452 [-7.480, -1.488] | -6.208 [-8.810, -3.670] | +6.110 [+3.590, +8.701] | restores pooled inclusion, but not for contrast | +3.148 [+0.501, +6.795]† |
|  | D-split | 89.8 | 50.0 (contrast) | 2 / 4 | 6.82 | 2,121.4 / 412.1 / 2,266.6 | 1.0 | 0.1 | 0.606 | +1.216 [+0.211, +2.170] | -0.497 [-0.829, -0.199] | +0.442 [+0.199, +0.717] | restores pooled inclusion, but not for impulse noise, contrast | +8.816 [+5.511, +12.276] |
|  | D-split-type | 94.9 | 50.0 (contrast) | 2 / 2 | 18.70 | 816.8 / 33 / 3,950.2 | 0 | 0 | 5.010 | -3.188 [-5.686, -0.763] | -4.901 [-6.813, -3.019] | +4.846 [+2.991, +6.739] | restores pooled inclusion, but not for impulse noise, contrast | +4.412 [+1.921, +7.737] |
|  | D-family | 92.0 | 50.0 (impulse noise) | 2 / 3 | 8.74 | 2,107 / 244 / 2,449 | 0 | 0 | 0.645 | +1.177 [+0.158, +2.149] | -0.572 [-1.021, -0.179] | +0.481 [+0.144, +0.887] | restores pooled inclusion, but not for impulse noise, contrast | +8.777 [+5.405, +12.313] |
| EATA | D1 | 90.7 | 82.8 (frost) | 0 / 6 | 1.96 | 3,004 / 1,031 / 765 | 14 | 3 | 0.095 | +0.729 [+0.338, +1.125] | -0.068 [-0.152, +0.003] |  | restores inclusion | +10.909 [+7.285, +14.541] |
|  | D1-group | 89.9 | 79.7 (frost) | 1 / 6 | 2.00 | 3,000 / 1,011 / 789 | 17 | 1 | 0.101 | +0.723 [+0.328, +1.121] | -0.073 [-0.161, +0.001] |  | restores pooled inclusion, but not for frost | +10.903 [+7.279, +14.538] |
|  | U1 | 64.9 | 39.7 (zoom blur) | 9 / 11 | 2.24 | 2,943 / 924 / 933 | 64 | 2 | 0.222 | +0.602 [+0.136, +1.049] | -0.167 [-0.365, -0.007]† |  | does not restore inclusion | +10.782 [+7.156, +14.426] |
|  | D2 | 62.6 | 26.9 (glass blur) | 9 / 14 | 1.93 | 2,970 / 1,021 / 809 | 32 | 4 | 0.135 | +0.689 [+0.290, +1.088] | -0.082 [-0.201, +0.017] |  | does not restore inclusion | +10.869 [+7.228, +14.522] |
|  | D3 | 88.6 | 50.0 (impulse noise) | 4 / 4 | 6.37 | 2,352 / 5 / 2,443 | 0 | 0 | 0.688 | +0.136 [-0.598, +0.802] | -0.636 [-1.152, -0.199] | +0.553 [+0.149, +1.055] | restores pooled inclusion, but not for impulse noise, defocus blur, frost, contrast | +10.316 [+6.604, +14.043] |
|  | D3-type | 96.6 | 50.0 (contrast) | 1 / 1 | 23.01 | 629 / 0 / 4,171 | 0 | 0 | 6.884 | -6.061 [-9.136, -3.204] | -6.833 [-9.820, -4.087] | +6.749 [+3.975, +9.776] | restores pooled inclusion, but not for contrast | +4.119 [+0.830, +8.184]† |
|  | D-split | 89.1 | 50.0 (contrast) | 3 / 6 | 7.37 | 2,281.6 / 1.6 / 2,516.9 | 1.6 | 0 | 0.857 | -0.033 [-0.812, +0.700] | -0.749 [-1.226, -0.324] | +0.722 [+0.307, +1.215] | restores pooled inclusion, but not for impulse noise, defocus blur, contrast | +10.147 [+6.518, +13.827] |
|  | D-split-type | 94.7 | 50.0 (contrast) | 2 / 2 | 19.84 | 880 / 0 / 3,920 | 0 | 0 | 5.946 | -5.122 [-7.703, -2.744] | -5.838 [-8.196, -3.678] | +5.811 [+3.619, +8.197] | restores pooled inclusion, but not for impulse noise, contrast | +5.058 [+2.254, +8.635] |
|  | D-family | 90.9 | 50.0 (impulse noise) | 3 / 3 | 9.65 | 2,101 / 0 / 2,699 | 0 | 0 | 1.308 | -0.484 [-1.751, +0.604] | -1.254 [-2.272, -0.426] | +1.173 [+0.389, +2.134] | restores pooled inclusion, but not for impulse noise, frost, contrast | +9.696 [+5.956, +13.527] |
| SAR | D1 | 90.0 | 80.0 (frost) | 0 / 5 | 2.02 | 3,060 / 942 / 798 | 4 | 4 | 0.088 | +0.696 [+0.337, +1.066] | -0.064 [-0.122, -0.015] |  | restores inclusion | +11.062 [+7.473, +14.695] |
|  | D1-group | 89.7 | 81.9 (frost) | 0 / 8 | 2.03 | 3,064 / 928 / 808 | 6 | 4 | 0.086 | +0.698 [+0.337, +1.072] | -0.060 [-0.115, -0.015] |  | restores inclusion | +11.064 [+7.479, +14.691] |
|  | U1 | 68.4 | 40.9 (impulse noise) | 10 / 10 | 2.32 | 3,045 / 806 / 949 | 20 | 1 | 0.131 | +0.653 [+0.306, +1.013] | -0.095 [-0.217, -0.009]† |  | does not restore inclusion | +11.020 [+7.403, +14.667] |
|  | D2 | 66.8 | 32.2 (glass blur) | 9 / 14 | 2.01 | 3,036 / 942 / 822 | 19 | 5 | 0.124 | +0.661 [+0.310, +1.023] | -0.088 [-0.191, -0.007]† |  | does not restore inclusion | +11.027 [+7.413, +14.672] |
|  | D3 | 88.9 | 49.4 (impulse noise) | 3 / 4 | 6.08 | 2,435 / 37 / 2,328 | 1 | 0 | 0.639 | +0.145 [-0.536, +0.770] | -0.602 [-1.082, -0.200] | +0.516 [+0.156, +0.975] | restores pooled inclusion, but not for impulse noise, defocus blur, contrast | +10.512 [+6.855, +14.205] |
|  | D3-type | 96.6 | 50.0 (contrast) | 1 / 1 | 21.87 | 741 / 0 / 4,059 | 0 | 0 | 6.378 | -5.594 [-8.672, -2.914] | -6.342 [-9.238, -3.847] | +6.255 [+3.739, +9.171] | restores pooled inclusion, but not for contrast | +4.773 [+1.573, +8.724] |
|  | D-split | 88.9 | 50.0 (contrast) | 3 / 6 | 7.65 | 2,221 / 28.6 / 2,550.4 | 0.1 | 0 | 1.049 | -0.265 [-1.007, +0.455] | -1.007 [-1.495, -0.540] | +0.926 [+0.490, +1.399] | restores pooled inclusion, but not for impulse noise, defocus blur, contrast | +10.102 [+6.488, +13.811] |
|  | D-split-type | 94.8 | 50.0 (contrast) | 2 / 2 | 19.06 | 925.5 / 1.2 / 3,873.2 | 0 | 0 | 5.843 | -5.059 [-7.563, -2.769] | -5.801 [-8.088, -3.740] | +5.720 [+3.632, +8.018] | restores pooled inclusion, but not for impulse noise, contrast | +5.308 [+2.475, +8.804] |
|  | D-family | 91.8 | 50.0 (impulse noise) | 2 / 3 | 9.51 | 2,180 / 3 / 2,617 | 0 | 0 | 1.151 | -0.367 [-1.329, +0.509] | -1.118 [-1.854, -0.452] | +1.027 [+0.400, +1.736] | restores pooled inclusion, but not for impulse noise, contrast | +10.000 [+6.266, +13.858] |

### VGG-16 with batch normalization: the gate against simpler rules on the same predictions, types represented (D1)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. A margin tuned with harm weight 5 or 20 is judged on the loss with that weight: the reading of these rows rests on the last column, not on the difference in regret. w*: harm weight above which the gate has the lower loss. The radii of the other types were calibrated on cells that include the scored type, so labels of scored cells enter the median-radius margin indirectly. It is shown only for comparison with the earlier analysis.

| Candidate | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading | Margin, median (points) | Harm weight w* | Loss with the tuned weight: rule / gate, difference |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Tent | Gate | 2,557 | 7 | 0.15 | 0.121 |  |  |  |  |  |  |
|  | point rule | 2,956 | 108 | 2.25 | 0.037 | +2.10 [+0.88, +3.58] | -0.084 [-0.150, -0.021] | trade-off |  | 5.01 [1.66, 16.78] |  |
|  | constant margin, 1 point | 2,777 | 42 | 0.88 | 0.051 | +0.73 [+0.27, +1.25] | -0.070 [-0.115, -0.028] | trade-off |  | 15.24 [5.69, 46.73] |  |
|  | constant margin, 2 points | 2,626 | 14 | 0.29 | 0.092 | +0.15 [+0.04, +0.29] | -0.030 [-0.052, -0.011] | trade-off |  | 27.30 [9.10, 117.62] |  |
|  | constant margin, 5 points | 2,220 | 0 | 0.00 | 0.412 | -0.15 [-0.33, -0.02]† | +0.291 [+0.092, +0.532] | gate better |  | never [never, never] |  |
|  | median-radius margin | 2,561 | 9 | 0.19 | 0.122 | +0.04 [+0.00, +0.10] | +0.001 [-0.004, +0.006] | no resolved difference | 2.50 (0 negative, 0 at an end, of 15) | always [always, never] |  |
|  | tuned margin, regret | 2,924 | 96 | 2.00 | 0.041 | +1.85 [+0.71, +3.29] | -0.080 [-0.142, -0.020] | trade-off | 0.25 (6 negative, 0 at an end, of 25) | 4.96 [1.66, 16.57] |  |
|  | tuned margin, regret (check: other types) | 2,875 | 75 | 1.56 | 0.042 | +1.42 [+0.58, +2.42] | -0.080 [-0.137, -0.025] | trade-off | 0.50 (6 negative, 0 at an end, of 75) | 6.95 [2.30, 24.49] |  |
|  | tuned margin, harm weight 5 | 2,776 | 39 | 0.81 | 0.051 | +0.67 [+0.21, +1.25] | -0.071 [-0.116, -0.028] | gate better | 1.00 (0 negative, 0 at an end, of 25) | 14.80 [4.97, 56.08] | 0.078 / 0.128, -0.050 [-0.100, +0.000] |
|  | tuned margin, harm weight 20 | 2,662 | 20 | 0.42 | 0.086 | +0.27 [+0.04, +0.58]† | -0.036 [-0.058, -0.014] | no resolved difference | 1.75 (0 negative, 0 at an end, of 25) | 18.05 [5.64, 147.71] | 0.157 / 0.153, +0.004 [-0.037, +0.062] |
|  | tuned margin, few false ADAPT | 2,584 | 15 | 0.31 | 0.128 | +0.17 [+0.00, +0.35] | +0.006 [-0.007, +0.021] | no resolved difference | 2.00 (0 negative, 0 at an end, of 25) | always [always, never] |  |
|  | tuned margin, few false ADAPT (check: other types) | 2,522 | 5 | 0.10 | 0.146 | -0.04 [-0.12, +0.04] | +0.025 [+0.007, +0.050]† | no resolved difference | 2.75 (0 negative, 0 at an end, of 75) | never [always, never] |  |
|  | same number of ADAPT, by the prediction | 2,557 | 8 | 0.17 | 0.123 | +0.02 [+0.00, +0.06] | +0.001 [-0.002, +0.005] | no resolved difference |  |  |  |
| EATA | Gate | 3,004 | 14 | 0.29 | 0.095 |  |  |  |  |  |  |
|  | point rule | 3,341 | 105 | 2.19 | 0.026 | +1.90 [+0.29, +3.96]† | -0.068 [-0.152, +0.003] | no resolved difference |  | 5.26 [0.84, 34.18] |  |
|  | constant margin, 1 point | 3,170 | 37 | 0.77 | 0.041 | +0.48 [+0.04, +1.08]† | -0.054 [-0.110, -0.002]† | no resolved difference |  | 18.10 [1.79, 181.26] |  |
|  | constant margin, 2 points | 2,995 | 15 | 0.31 | 0.100 | +0.02 [+0.00, +0.06] | +0.005 [+0.000, +0.012]† | no resolved difference |  | always [always, always] |  |
|  | constant margin, 5 points | 2,634 | 1 | 0.02 | 0.344 | -0.27 [-0.77, +0.00] | +0.249 [+0.086, +0.435] | gate better |  | never [always, never] |  |
|  | median-radius margin | 3,004 | 15 | 0.31 | 0.095 | +0.02 [+0.00, +0.06] | -0.000 [-0.002, +0.001] | no resolved difference | 1.94 (0 negative, 0 at an end, of 15) | 1.50 [always, never] |  |
|  | tuned margin, regret | 3,320 | 98 | 2.04 | 0.028 | +1.75 [+0.31, +3.60]† | -0.067 [-0.146, +0.002] | no resolved difference | 0.25 (4 negative, 0 at an end, of 25) | 5.51 [0.86, 32.73] |  |
|  | tuned margin, regret (check: other types) | 3,404 | 154 | 3.21 | 0.033 | +2.92 [+0.44, +6.15]† | -0.061 [-0.146, +0.009] | no resolved difference | -0.25 (46 negative, 0 at an end, of 75) | 3.53 [0.63, 22.89] |  |
|  | tuned margin, harm weight 5 | 3,165 | 55 | 1.15 | 0.054 | +0.85 [+0.08, +1.92]† | -0.041 [-0.089, +0.002] | no resolved difference | 1.00 (1 negative, 0 at an end, of 25) | 7.65 [0.55, 85.67] | 0.084 / 0.101, -0.016 [-0.073, +0.040] |
|  | tuned margin, harm weight 20 | 3,113 | 38 | 0.79 | 0.065 | +0.50 [+0.04, +1.21]† | -0.029 [-0.063, +0.000] | no resolved difference | 1.50 (1 negative, 0 at an end, of 25) | 10.00 [0.88, 136.69] | 0.157 / 0.124, +0.033 [-0.041, +0.144] |
|  | tuned margin, few false ADAPT | 2,924 | 21 | 0.44 | 0.167 | +0.15 [+0.00, +0.42] | +0.072 [+0.025, +0.128] | gate better | 2.25 (0 negative, 0 at an end, of 25) | always [always, never] |  |
|  | tuned margin, few false ADAPT (check: other types) | 2,792 | 16 | 0.33 | 0.227 | +0.04 [-0.12, +0.25] | +0.132 [+0.021, +0.278]† | no resolved difference | 3.25 (0 negative, 0 at an end, of 75) | always [always, never] |  |
|  | same number of ADAPT, by the prediction | 3,004 | 15 | 0.31 | 0.095 | +0.02 [+0.00, +0.06] | +0.000 [-0.001, +0.002] | no resolved difference |  |  |  |
| SAR | Gate | 3,060 | 4 | 0.08 | 0.088 |  |  |  |  |  |  |
|  | point rule | 3,357 | 85 | 1.77 | 0.025 | +1.69 [+0.25, +3.40]† | -0.064 [-0.122, -0.015] | other rule better |  | 6.61 [2.19, 39.76] |  |
|  | constant margin, 1 point | 3,216 | 28 | 0.58 | 0.038 | +0.50 [+0.04, +1.15]† | -0.051 [-0.096, -0.011] | other rule better |  | 18.96 [4.26, 428.45] |  |
|  | constant margin, 2 points | 3,054 | 4 | 0.08 | 0.091 | +0.00 [+0.00, +0.00] | +0.003 [+0.000, +0.006]† | no resolved difference |  | always [always, always] |  |
|  | constant margin, 5 points | 2,670 | 1 | 0.02 | 0.349 | -0.06 [-0.12, +0.00] | +0.261 [+0.087, +0.468] | gate better |  | never [always, never] |  |
|  | median-radius margin | 3,047 | 4 | 0.08 | 0.095 | +0.00 [+0.00, +0.00] | +0.006 [+0.001, +0.014]† | no resolved difference | 2.06 (0 negative, 0 at an end, of 15) | always [always, always] |  |
|  | tuned margin, regret | 3,325 | 78 | 1.62 | 0.029 | +1.54 [+0.25, +3.06]† | -0.060 [-0.115, -0.014] | other rule better | 0.25 (7 negative, 0 at an end, of 25) | 6.83 [2.23, 36.72] |  |
|  | tuned margin, regret (check: other types) | 3,380 | 101 | 2.10 | 0.027 | +2.02 [+0.31, +4.04]† | -0.061 [-0.118, -0.013] | other rule better | 0.00 (33 negative, 0 at an end, of 75) | 5.26 [1.81, 29.33] |  |
|  | tuned margin, harm weight 5 | 3,244 | 42 | 0.88 | 0.035 | +0.79 [+0.12, +1.67]† | -0.054 [-0.104, -0.013] | no resolved difference | 1.00 (1 negative, 0 at an end, of 25) | 13.00 [3.38, 67.80] | 0.057 / 0.093, -0.036 [-0.089, +0.010] |
|  | tuned margin, harm weight 20 | 3,180 | 25 | 0.52 | 0.052 | +0.44 [+0.04, +0.98]† | -0.036 [-0.070, -0.009] | no resolved difference | 1.00 (0 negative, 0 at an end, of 25) | 20.68 [4.86, 628.33] | 0.108 / 0.110, -0.001 [-0.053, +0.058] |
|  | tuned margin, few false ADAPT | 3,106 | 14 | 0.29 | 0.086 | +0.21 [+0.00, +0.50] | -0.002 [-0.019, +0.013] | no resolved difference | 1.25 (0 negative, 0 at an end, of 25) | 8.89 [always, never] |  |
|  | tuned margin, few false ADAPT (check: other types) | 3,016 | 10 | 0.21 | 0.124 | +0.12 [+0.00, +0.38] | +0.036 [+0.005, +0.083]† | no resolved difference | 2.25 (0 negative, 0 at an end, of 75) | always [always, never] |  |
|  | same number of ADAPT, by the prediction | 3,060 | 4 | 0.08 | 0.089 | +0.00 [+0.00, +0.00] | +0.000 [-0.002, +0.003] | no resolved difference |  |  |  |

### VGG-16 with batch normalization: the gate against simpler rules on the same predictions, type held out (D3)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. A margin tuned with harm weight 5 or 20 is judged on the loss with that weight: the reading of these rows rests on the last column, not on the difference in regret. w*: harm weight above which the gate has the lower loss. The radii of the other types were calibrated on cells that include the scored type, so labels of scored cells enter the median-radius margin indirectly. It is shown only for comparison with the earlier analysis.

| Candidate | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading | Margin, median (points) | Harm weight w* | Loss with the tuned weight: rule / gate, difference |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Tent | Gate | 2,137 | 0 | 0.00 | 0.548 |  |  |  |  |  |  |
|  | point rule | 2,976 | 161 | 3.35 | 0.066 | +3.35 [+1.04, +6.60] | -0.481 [-0.828, -0.164] | trade-off |  | 12.36 [3.41, 59.47] |  |
|  | constant margin, 1 point | 2,793 | 70 | 1.46 | 0.062 | +1.46 [+0.42, +2.96]† | -0.485 [-0.822, -0.183] | other rule better |  | 38.74 [9.95, 216.16] |  |
|  | constant margin, 2 points | 2,637 | 26 | 0.54 | 0.100 | +0.54 [+0.12, +1.19]† | -0.447 [-0.765, -0.164] | other rule better |  | 96.41 [25.42, 564.52] |  |
|  | constant margin, 5 points | 2,243 | 0 | 0.00 | 0.394 | +0.00 [+0.00, +0.00] | -0.154 [-0.320, -0.009]† | no resolved difference |  | never [never, never] |  |
|  | median-radius margin | 2,119 | 0 | 0.00 | 0.576 | +0.00 [+0.00, +0.00] | +0.028 [-0.010, +0.094] | no resolved difference | 6.42 (0 negative, 0 at an end, of 15) | always [always, never] |  |
|  | tuned margin, regret | 2,906 | 117 | 2.44 | 0.057 | +2.44 [+0.77, +4.71] | -0.491 [-0.834, -0.179] | trade-off | 0.50 (6 negative, 0 at an end, of 75) | 19.71 [5.31, 114.28] |  |
|  | tuned margin, harm weight 5 | 2,728 | 53 | 1.10 | 0.078 | +1.10 [+0.23, +2.52]† | -0.469 [-0.807, -0.169] | other rule better | 1.25 (0 negative, 0 at an end, of 75) | 41.48 [9.64, 315.92] | 0.125 / 0.548, -0.423 [-0.773, -0.098] |
|  | tuned margin, harm weight 20 | 2,586 | 23 | 0.48 | 0.142 | +0.48 [+0.08, +1.10]† | -0.405 [-0.711, -0.143] | no resolved difference | 2.00 (0 negative, 0 at an end, of 75) | 111.84 [25.51, 914.03] | 0.212 / 0.548, -0.336 [-0.662, -0.036]† |
|  | tuned margin, few false ADAPT | 2,509 | 15 | 0.31 | 0.179 | +0.31 [+0.00, +0.77] | -0.368 [-0.650, -0.127] | other rule better | 2.75 (0 negative, 0 at an end, of 75) | 143.54 [29.77, never] |  |
|  | same number of ADAPT, by the prediction | 2,137 | 0 | 0.00 | 0.550 | +0.00 [+0.00, +0.00] | +0.002 [-0.039, +0.051] | no resolved difference |  |  |  |
| EATA | Gate | 2,352 | 0 | 0.00 | 0.688 |  |  |  |  |  |  |
|  | point rule | 3,385 | 174 | 3.62 | 0.051 | +3.62 [+0.23, +8.44]† | -0.636 [-1.152, -0.199] | other rule better |  | 20.48 [4.69, 427.60] |  |
|  | constant margin, 1 point | 3,152 | 79 | 1.65 | 0.083 | +1.65 [+0.00, +4.52] | -0.605 [-1.112, -0.185] | other rule better |  | 58.24 [11.36, never] |  |
|  | constant margin, 2 points | 2,951 | 29 | 0.60 | 0.142 | +0.60 [+0.00, +1.75] | -0.546 [-1.048, -0.142] | other rule better |  | 163.28 [25.77, never] |  |
|  | constant margin, 5 points | 2,503 | 4 | 0.08 | 0.510 | +0.08 [+0.00, +0.25] | -0.177 [-0.413, -0.010]† | no resolved difference |  | 775.27 [28.61, never] |  |
|  | median-radius margin | 2,311 | 0 | 0.00 | 0.742 | +0.00 [+0.00, +0.00] | +0.054 [+0.000, +0.146] | no resolved difference | 6.48 (0 negative, 0 at an end, of 15) | always [always, always] |  |
|  | tuned margin, regret | 3,417 | 194 | 4.04 | 0.053 | +4.04 [+0.33, +9.12]† | -0.634 [-1.153, -0.194] | other rule better | -0.25 (46 negative, 0 at an end, of 75) | 18.00 [4.21, 292.26] |  |
|  | tuned margin, harm weight 5 | 3,172 | 96 | 2.00 | 0.086 | +2.00 [+0.00, +4.96] | -0.602 [-1.108, -0.183] | no resolved difference | 1.00 (1 negative, 0 at an end, of 75) | 38.57 [7.81, never] | 0.150 / 0.688, -0.538 [-1.074, -0.081]† |
|  | tuned margin, harm weight 20 | 2,952 | 39 | 0.81 | 0.153 | +0.81 [+0.00, +2.42] | -0.535 [-1.031, -0.138] | no resolved difference | 2.00 (0 negative, 0 at an end, of 75) | 105.37 [16.33, never] | 0.250 / 0.688, -0.438 [-0.981, +0.044] |
|  | tuned margin, few false ADAPT | 2,791 | 43 | 0.90 | 0.278 | +0.90 [+0.00, +2.69] | -0.409 [-0.846, -0.052]† | no resolved difference | 3.25 (0 negative, 0 at an end, of 75) | 72.47 [8.15, never] |  |
|  | same number of ADAPT, by the prediction | 2,352 | 0 | 0.00 | 0.687 | +0.00 [+0.00, +0.00] | -0.001 [-0.035, +0.041] | no resolved difference |  |  |  |
| SAR | Gate | 2,435 | 1 | 0.02 | 0.639 |  |  |  |  |  |  |
|  | point rule | 3,402 | 120 | 2.50 | 0.037 | +2.48 [+0.25, +5.29]† | -0.602 [-1.082, -0.200] | other rule better |  | 31.03 [7.75, 348.68] |  |
|  | constant margin, 1 point | 3,243 | 46 | 0.96 | 0.050 | +0.94 [+0.06, +2.27]† | -0.589 [-1.062, -0.198] | other rule better |  | 87.59 [19.72, 1507.44] |  |
|  | constant margin, 2 points | 3,063 | 17 | 0.35 | 0.109 | +0.33 [+0.00, +0.90] | -0.530 [-0.992, -0.163] | other rule better |  | 254.18 [49.84, never] |  |
|  | constant margin, 5 points | 2,631 | 1 | 0.02 | 0.395 | +0.00 [+0.00, +0.00] | -0.245 [-0.624, -0.016]† | no resolved difference |  | never [never, never] |  |
|  | median-radius margin | 2,451 | 1 | 0.02 | 0.618 | +0.00 [+0.00, +0.00] | -0.021 [-0.125, +0.054] | no resolved difference | 6.21 (0 negative, 0 at an end, of 15) | never [always, never] |  |
|  | tuned margin, regret | 3,422 | 135 | 2.81 | 0.038 | +2.79 [+0.33, +5.75]† | -0.601 [-1.080, -0.198] | other rule better | 0.00 (33 negative, 0 at an end, of 75) | 26.95 [6.94, 257.92] |  |
|  | tuned margin, harm weight 5 | 3,288 | 66 | 1.38 | 0.046 | +1.35 [+0.12, +3.00]† | -0.593 [-1.067, -0.201] | other rule better | 0.75 (0 negative, 0 at an end, of 75) | 60.33 [14.31, 620.41] | 0.088 / 0.641, -0.553 [-1.038, -0.149] |
|  | tuned margin, harm weight 20 | 3,108 | 34 | 0.71 | 0.109 | +0.69 [+0.00, +1.71] | -0.530 [-0.991, -0.169] | no resolved difference | 1.75 (0 negative, 0 at an end, of 75) | 119.66 [25.21, never] | 0.201 / 0.647, -0.445 [-0.934, -0.041]† |
|  | tuned margin, few false ADAPT | 3,006 | 22 | 0.46 | 0.156 | +0.44 [+0.00, +1.27] | -0.484 [-0.938, -0.141] | other rule better | 2.25 (0 negative, 0 at an end, of 75) | 151.72 [27.46, never] |  |
|  | same number of ADAPT, by the prediction | 2,435 | 1 | 0.02 | 0.641 | +0.00 [+0.00, +0.00] | +0.002 [-0.046, +0.048] | no resolved difference |  |  |  |

### VGG-16 with batch normalization: published methods against the gate, unseen type (threshold or forest from the other types; gate D3)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. Main comparison for unseen types. Thresholds and forests of the published scores use the other 14 types of all stream seeds together; the gate uses one stream seed. All published methods are our implementations. TTA/ALine-style: the formula is published, and an early version of the second paper reports the sign of the estimated gain; the calibrated thresholds are ours. The score of one cell uses 31 other adapted models. MORPHEUS-style: the paper gives no feature formulas, and its algorithm has no candidate that keeps the frozen model; we add one.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D3 |  | 2,137 | 0 | 0.00 | 0.548 |  |  |  |
|  | Point rule |  | 2,976 | 161 | 3.35 | 0.066 | +3.35 [+1.04, +6.60] | -0.481 [-0.828, -0.164] | trade-off |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 1,371 | 3 | 0.06 | 3.932 | +0.06 [+0.00, +0.17] | +3.384 [+0.940, +6.340] | gate better |
|  |  | cal-regret (a) | 3,977 | 1,299 | 27.06 | 1.807 | +27.06 [+17.52, +36.35] | +1.259 [+0.284, +2.471] | gate better |
|  |  | cal-few (a) | 1,654 | 26 | 0.54 | 3.393 | +0.54 [+0.02, +1.44]† | +2.845 [+0.531, +5.707]† | no resolved difference |
|  |  | cal-10% (a) | 2,483 | 256 | 5.33 | 2.201 | +5.33 [+2.60, +8.81] | +1.654 [-0.058, +3.842] | gate better |
|  |  | ranking cut (a) | 2,137 | 107 | 2.23 | 2.585 | +2.23 [+0.69, +4.50] | +2.038 [+0.058, +4.534]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 2,920 | 335 | 6.98 | 0.428 | +6.98 [+1.35, +15.00]† | -0.119 [-0.486, +0.281] | no resolved difference |
|  |  | cal-regret (a) | 3,070 | 430 | 8.96 | 0.414 | +8.96 [+2.17, +17.56] | -0.134 [-0.494, +0.252] | gate better |
|  |  | cal-few (a) | 1,361 | 92 | 1.92 | 4.240 | +1.92 [+0.00, +5.58] | +3.693 [+1.451, +6.202] | gate better |
|  |  | cal-10% (a) | 2,849 | 320 | 6.67 | 0.509 | +6.67 [+0.65, +16.00]† | -0.038 [-0.429, +0.407] | no resolved difference |
|  |  | ranking cut (a) | 2,137 | 91 | 1.90 | 1.132 | +1.90 [+0.00, +5.27] | +0.584 [-0.038, +1.353] | no resolved difference |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 2,828 | 173 | 3.60 | 0.192 | +3.60 [+0.92, +7.29]† | -0.356 [-0.674, -0.079] | other rule better |
|  |  | cal-regret (a) | 2,885 | 215 | 4.48 | 0.206 | +4.48 [+0.88, +10.27]† | -0.341 [-0.680, -0.026]† | no resolved difference |
|  |  | cal-few (a) | 2,241 | 6 | 0.12 | 0.427 | +0.12 [+0.00, +0.31] | -0.120 [-0.365, +0.084] | no resolved difference |
|  |  | cal-10% (a) | 3,054 | 318 | 6.62 | 0.241 | +6.62 [+1.50, +13.79]† | -0.307 [-0.679, +0.050] | no resolved difference |
|  |  | ranking cut (a) | 2,137 | 3 | 0.06 | 0.588 | +0.06 [+0.00, +0.12] | +0.041 [-0.285, +0.367] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 2,733 | 150 | 3.12 | 0.193 | +3.12 [+0.38, +7.25]† | -0.354 [-0.667, -0.067] | other rule better |
|  |  | cal-regret (a) | 2,917 | 240 | 5.00 | 0.193 | +5.00 [+0.88, +10.81]† | -0.354 [-0.700, -0.022]† | no resolved difference |
|  |  | cal-few (a) | 2,181 | 36 | 0.75 | 0.626 | +0.75 [+0.00, +2.19] | +0.079 [-0.129, +0.295] | no resolved difference |
|  |  | cal-10% (a) | 3,060 | 338 | 7.04 | 0.254 | +7.04 [+1.33, +15.62]† | -0.293 [-0.700, +0.137] | no resolved difference |
|  |  | ranking cut (a) | 2,137 | 6 | 0.12 | 0.656 | +0.12 [+0.00, +0.35] | +0.109 [-0.092, +0.425] | no resolved difference |
|  | POEM-monitor-style | native | 1,793 | 379 | 7.90 | 4.527 | +7.90 [+4.31, +12.21] | +3.979 [+2.649, +5.379] | gate better |
|  |  | cal-regret (a) | 3,551 | 948 | 19.75 | 1.372 | +19.75 [+11.65, +29.02] | +0.824 [+0.275, +1.336] | gate better |
|  |  | cal-few (a) | 249 | 16 | 0.33 | 8.327 | +0.33 [+0.06, +0.69]† | +7.779 [+4.954, +10.678] | gate better |
|  |  | cal-10% (a) | 595 | 77 | 1.60 | 7.377 | +1.60 [+0.65, +2.98] | +6.830 [+4.307, +9.484] | gate better |
|  |  | ranking cut (a) | 2,137 | 440 | 9.17 | 3.590 | +9.17 [+5.06, +14.17] | +3.043 [+1.953, +4.199] | gate better |
|  | Average confidence | native | 3,945 | 1,024 | 21.33 | 0.670 | +21.33 [+11.83, +31.98] | +0.122 [-0.412, +0.644] | gate better |
|  |  | cal-regret (a) | 3,351 | 558 | 11.62 | 0.639 | +11.62 [+6.08, +18.23] | +0.091 [-0.599, +0.973] | gate better |
|  |  | cal-few (a) | 1,416 | 13 | 0.27 | 3.068 | +0.27 [+0.00, +0.71] | +2.520 [+0.656, +4.905] | gate better |
|  |  | cal-10% (a) | 3,095 | 344 | 7.17 | 0.479 | +7.17 [+3.98, +11.35] | -0.069 [-0.690, +0.720] | gate better |
|  |  | ranking cut (a) | 2,137 | 60 | 1.25 | 1.308 | +1.25 [+0.35, +2.33] | +0.761 [-0.316, +2.616] | gate better |
|  | Difference of confidences | native | 2,033 | 8 | 0.17 | 1.400 | +0.17 [+0.00, +0.50] | +0.853 [-0.281, +2.672] | no resolved difference |
|  |  | cal-regret (a) | 3,168 | 419 | 8.73 | 0.561 | +8.73 [+3.77, +14.52] | +0.013 [-0.692, +0.985] | gate better |
|  |  | cal-few (a) | 2,171 | 19 | 0.40 | 1.165 | +0.40 [+0.00, +1.08] | +0.618 [-0.433, +2.314] | no resolved difference |
|  |  | cal-10% (a) | 3,113 | 348 | 7.25 | 0.409 | +7.25 [+2.62, +12.85] | -0.138 [-0.716, +0.582] | gate better |
|  |  | ranking cut (a) | 2,137 | 11 | 0.23 | 1.188 | +0.23 [+0.00, +0.67] | +0.641 [-0.412, +2.336] | no resolved difference |
|  | ATC, confidence, fitted temperature | native | 2,631 | 59 | 1.23 | 0.574 | +1.23 [+0.46, +2.17] | +0.027 [-0.779, +1.257] | gate better |
|  |  | cal-regret (a) | 3,164 | 398 | 8.29 | 0.581 | +8.29 [+4.27, +12.79] | +0.033 [-0.709, +1.111] | gate better |
|  |  | cal-few (a) | 2,358 | 13 | 0.27 | 0.855 | +0.27 [+0.06, +0.58]† | +0.308 [-0.672, +1.910] | no resolved difference |
|  |  | cal-10% (a) | 3,164 | 350 | 7.29 | 0.378 | +7.29 [+3.44, +11.62] | -0.169 [-0.733, +0.539] | gate better |
|  |  | ranking cut (a) | 2,137 | 1 | 0.02 | 1.171 | +0.02 [+0.00, +0.06] | +0.624 [-0.472, +2.501] | no resolved difference |
|  | ATC, entropy, fitted temperature | native | 2,979 | 175 | 3.65 | 0.236 | +3.65 [+1.90, +5.58] | -0.312 [-0.795, +0.246] | gate better |
|  |  | cal-regret (a) | 3,194 | 381 | 7.94 | 0.447 | +7.94 [+3.88, +12.48] | -0.100 [-0.718, +0.715] | gate better |
|  |  | cal-few (a) | 2,411 | 13 | 0.27 | 0.706 | +0.27 [+0.08, +0.50] | +0.158 [-0.715, +1.522] | gate better |
|  |  | cal-10% (a) | 3,233 | 368 | 7.67 | 0.268 | +7.67 [+3.52, +12.38] | -0.280 [-0.737, +0.199] | gate better |
|  |  | ranking cut (a) | 2,137 | 2 | 0.04 | 1.095 | +0.04 [+0.00, +0.10] | +0.547 [-0.466, +2.207] | no resolved difference |
|  | COT, fitted temperature | native | 2,922 | 81 | 1.69 | 0.028 | +1.69 [+0.65, +3.06] | -0.519 [-0.864, -0.207] | trade-off |
|  |  | cal-regret (a) | 2,929 | 90 | 1.88 | 0.031 | +1.88 [+0.71, +3.42] | -0.516 [-0.862, -0.203] | trade-off |
|  |  | cal-few (a) | 2,687 | 14 | 0.29 | 0.059 | +0.29 [+0.06, +0.58]† | -0.488 [-0.821, -0.193] | other rule better |
|  |  | cal-10% (a) | 3,291 | 371 | 7.73 | 0.120 | +7.73 [+3.04, +13.29] | -0.428 [-0.802, -0.080] | trade-off |
|  |  | ranking cut (a) | 2,137 | 0 | 0.00 | 0.501 | +0.00 [+0.00, +0.00] | -0.047 [-0.219, +0.109] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | native | 3,680 | 757 | 15.77 | 0.399 | +15.77 [+8.46, +24.25] | -0.149 [-0.599, +0.280] | gate better |
|  |  | cal-regret (a) | 2,941 | 170 | 3.54 | 0.098 | +3.54 [+0.90, +7.50]† | -0.449 [-0.800, -0.128] | other rule better |
|  |  | cal-few (a) | 2,327 | 21 | 0.44 | 0.338 | +0.44 [+0.00, +1.29] | -0.210 [-0.431, -0.035]† | no resolved difference |
|  |  | cal-10% (a) | 3,275 | 362 | 7.54 | 0.151 | +7.54 [+3.12, +13.48] | -0.396 [-0.785, -0.023]† | gate better |
|  |  | ranking cut (a) | 2,137 | 0 | 0.00 | 0.507 | +0.00 [+0.00, +0.00] | -0.040 [-0.190, +0.083] | no resolved difference |
|  | AETTA | native | 2,892 | 89 | 1.85 | 0.045 | +1.85 [+0.83, +3.00] | -0.503 [-0.846, -0.198] | trade-off |
|  |  | cal-regret (a) | 2,870 | 83 | 1.73 | 0.049 | +1.73 [+0.69, +2.90] | -0.499 [-0.839, -0.196] | trade-off |
|  |  | cal-few (a) | 2,660 | 13 | 0.27 | 0.081 | +0.27 [+0.08, +0.54]† | -0.466 [-0.794, -0.174] | other rule better |
|  |  | cal-10% (a) | 3,237 | 346 | 7.21 | 0.131 | +7.21 [+3.65, +11.17] | -0.416 [-0.778, -0.090] | trade-off |
|  |  | ranking cut (a) | 2,137 | 0 | 0.00 | 0.512 | +0.00 [+0.00, +0.00] | -0.035 [-0.272, +0.208] | no resolved difference |
| EATA | Gate, D3 |  | 2,352 | 0 | 0.00 | 0.688 |  |  |  |
|  | Point rule |  | 3,385 | 174 | 3.62 | 0.051 | +3.62 [+0.23, +8.44]† | -0.636 [-1.152, -0.199] | other rule better |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 2,010 | 37 | 0.77 | 3.481 | +0.77 [+0.12, +1.73]† | +2.793 [+0.202, +5.982]† | no resolved difference |
|  |  | cal-regret (a) | 4,714 | 1,493 | 31.10 | 1.111 | +31.10 [+18.02, +44.19] | +0.424 [-0.437, +1.289] | gate better |
|  |  | cal-few (a) | 1,770 | 20 | 0.42 | 3.993 | +0.42 [+0.02, +1.02]† | +3.305 [+0.611, +6.623]† | no resolved difference |
|  |  | cal-10% (a) | 2,855 | 317 | 6.60 | 2.350 | +6.60 [+2.77, +11.21] | +1.662 [-0.196, +4.114] | gate better |
|  |  | ranking cut (a) | 2,352 | 111 | 2.31 | 2.948 | +2.31 [+0.69, +4.48] | +2.260 [-0.063, +5.227] | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 3,344 | 349 | 7.27 | 0.283 | +7.27 [+1.15, +15.42]† | -0.404 [-0.912, +0.019] | no resolved difference |
|  |  | cal-regret (a) | 3,715 | 664 | 13.83 | 0.364 | +13.83 [+3.17, +26.94] | -0.324 [-0.862, +0.134] | gate better |
|  |  | cal-few (a) | 1,731 | 94 | 1.96 | 3.614 | +1.96 [+0.00, +5.88] | +2.926 [+0.909, +5.252] | gate better |
|  |  | cal-10% (a) | 3,389 | 375 | 7.81 | 0.307 | +7.81 [+0.98, +17.56]† | -0.380 [-0.904, +0.074] | no resolved difference |
|  |  | ranking cut (a) | 2,352 | 81 | 1.69 | 1.167 | +1.69 [+0.00, +5.06] | +0.479 [-0.038, +1.090] | no resolved difference |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 3,127 | 148 | 3.08 | 0.219 | +3.08 [+0.08, +7.96]† | -0.468 [-0.927, -0.109] | other rule better |
|  |  | cal-regret (a) | 3,257 | 241 | 5.02 | 0.238 | +5.02 [+0.44, +12.54]† | -0.450 [-0.927, -0.060]† | no resolved difference |
|  |  | cal-few (a) | 2,492 | 37 | 0.77 | 0.717 | +0.77 [+0.00, +2.25] | +0.029 [-0.269, +0.402] | no resolved difference |
|  |  | cal-10% (a) | 3,511 | 395 | 8.23 | 0.256 | +8.23 [+1.62, +17.15]† | -0.432 [-0.910, -0.031]† | no resolved difference |
|  |  | ranking cut (a) | 2,352 | 3 | 0.06 | 0.730 | +0.06 [+0.00, +0.17] | +0.043 [-0.104, +0.240] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 3,172 | 210 | 4.38 | 0.209 | +4.38 [+0.10, +10.42]† | -0.479 [-0.979, -0.074]† | no resolved difference |
|  |  | cal-regret (a) | 3,429 | 328 | 6.83 | 0.186 | +6.83 [+1.08, +14.33]† | -0.502 [-1.022, -0.070]† | no resolved difference |
|  |  | cal-few (a) | 2,380 | 61 | 1.27 | 0.874 | +1.27 [+0.00, +3.81] | +0.186 [-0.320, +0.798] | no resolved difference |
|  |  | cal-10% (a) | 3,587 | 410 | 8.54 | 0.190 | +8.54 [+1.65, +17.56]† | -0.498 [-1.026, -0.045]† | no resolved difference |
|  |  | ranking cut (a) | 2,352 | 6 | 0.12 | 0.779 | +0.12 [+0.00, +0.38] | +0.091 [-0.257, +0.576] | no resolved difference |
|  | POEM-monitor-style | native | 1,793 | 278 | 5.79 | 5.267 | +5.79 [+2.71, +9.50] | +4.580 [+2.959, +6.174] | gate better |
|  |  | cal-regret (a) | 4,707 | 1,470 | 30.62 | 0.914 | +30.62 [+17.60, +43.54] | +0.226 [-0.459, +0.852] | gate better |
|  |  | cal-few (a) | 353 | 16 | 0.33 | 9.378 | +0.33 [+0.04, +0.81]† | +8.691 [+5.625, +11.725] | gate better |
|  |  | cal-10% (a) | 742 | 89 | 1.85 | 8.506 | +1.85 [+0.65, +3.79]† | +7.818 [+4.989, +10.645] | gate better |
|  |  | ranking cut (a) | 2,352 | 345 | 7.19 | 3.389 | +7.19 [+3.52, +11.56] | +2.702 [+1.654, +3.763] | gate better |
|  | Average confidence | native | 4,165 | 868 | 18.08 | 0.368 | +18.08 [+8.79, +28.44] | -0.320 [-0.905, +0.184] | gate better |
|  |  | cal-regret (a) | 3,616 | 421 | 8.77 | 0.461 | +8.77 [+3.08, +15.67] | -0.227 [-0.991, +0.688] | gate better |
|  |  | cal-few (a) | 2,535 | 14 | 0.29 | 0.993 | +0.29 [+0.00, +0.77] | +0.305 [-0.731, +1.907] | no resolved difference |
|  |  | cal-10% (a) | 3,686 | 432 | 9.00 | 0.261 | +9.00 [+2.90, +16.48] | -0.427 [-1.019, +0.124] | gate better |
|  |  | ranking cut (a) | 2,352 | 6 | 0.12 | 1.367 | +0.12 [+0.00, +0.35] | +0.679 [-0.554, +2.729] | no resolved difference |
|  | Difference of confidences | native | 2,598 | 3 | 0.06 | 0.883 | +0.06 [+0.00, +0.19] | +0.195 [-0.822, +1.725] | no resolved difference |
|  |  | cal-regret (a) | 3,640 | 414 | 8.62 | 0.336 | +8.62 [+2.44, +16.17] | -0.352 [-1.017, +0.364] | gate better |
|  |  | cal-few (a) | 2,799 | 20 | 0.42 | 0.686 | +0.42 [+0.00, +1.19] | -0.002 [-0.942, +1.344] | no resolved difference |
|  |  | cal-10% (a) | 3,699 | 434 | 9.04 | 0.209 | +9.04 [+2.50, +17.19] | -0.479 [-1.050, +0.029] | gate better |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 1.277 | +0.00 [+0.00, +0.00] | +0.589 [-0.553, +2.473] | no resolved difference |
|  | ATC, confidence, fitted temperature | native | 3,031 | 79 | 1.65 | 0.560 | +1.65 [+0.27, +3.40]† | -0.128 [-1.013, +1.087] | no resolved difference |
|  |  | cal-regret (a) | 3,697 | 520 | 10.83 | 0.550 | +10.83 [+3.81, +18.90] | -0.138 [-0.959, +0.891] | gate better |
|  |  | cal-few (a) | 2,777 | 16 | 0.33 | 0.736 | +0.33 [+0.06, +0.69]† | +0.048 [-0.940, +1.485] | no resolved difference |
|  |  | cal-10% (a) | 3,642 | 418 | 8.71 | 0.314 | +8.71 [+2.25, +16.40] | -0.374 [-1.009, +0.283] | gate better |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 1.314 | +0.00 [+0.00, +0.00] | +0.626 [-0.595, +2.618] | no resolved difference |
|  | ATC, entropy, fitted temperature | native | 3,478 | 254 | 5.29 | 0.157 | +5.29 [+1.08, +10.54]† | -0.531 [-1.087, -0.033]† | no resolved difference |
|  |  | cal-regret (a) | 3,703 | 459 | 9.56 | 0.286 | +9.56 [+2.79, +17.52] | -0.402 [-1.012, +0.185] | gate better |
|  |  | cal-few (a) | 2,822 | 14 | 0.29 | 0.614 | +0.29 [+0.00, +0.62] | -0.073 [-0.955, +1.135] | no resolved difference |
|  |  | cal-10% (a) | 3,704 | 435 | 9.06 | 0.188 | +9.06 [+2.21, +17.10] | -0.499 [-1.049, -0.016]† | gate better |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 1.206 | +0.00 [+0.00, +0.00] | +0.518 [-0.537, +2.220] | no resolved difference |
|  | COT, fitted temperature | native | 3,453 | 177 | 3.69 | 0.033 | +3.69 [+0.25, +7.83]† | -0.655 [-1.169, -0.217] | other rule better |
|  |  | cal-regret (a) | 3,290 | 60 | 1.25 | 0.016 | +1.25 [+0.10, +2.90]† | -0.672 [-1.177, -0.239] | other rule better |
|  |  | cal-few (a) | 3,159 | 19 | 0.40 | 0.037 | +0.40 [+0.00, +1.12] | -0.650 [-1.151, -0.228] | other rule better |
|  |  | cal-10% (a) | 3,734 | 437 | 9.10 | 0.110 | +9.10 [+2.10, +17.77] | -0.578 [-1.098, -0.138] | trade-off |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 0.679 | +0.00 [+0.00, +0.00] | -0.009 [-0.081, +0.045] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | native | 4,189 | 891 | 18.56 | 0.369 | +18.56 [+8.56, +30.04] | -0.318 [-0.911, +0.188] | gate better |
|  |  | cal-regret (a) | 3,367 | 151 | 3.15 | 0.048 | +3.15 [+0.35, +7.52]† | -0.640 [-1.151, -0.206] | other rule better |
|  |  | cal-few (a) | 2,777 | 90 | 1.88 | 0.384 | +1.88 [+0.00, +5.62] | -0.304 [-0.598, -0.059]† | no resolved difference |
|  |  | cal-10% (a) | 3,760 | 463 | 9.65 | 0.130 | +9.65 [+2.54, +18.40] | -0.558 [-1.082, -0.114] | trade-off |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 0.683 | +0.00 [+0.00, +0.00] | -0.005 [-0.121, +0.086] | no resolved difference |
|  | AETTA | native | 3,455 | 219 | 4.56 | 0.067 | +4.56 [+1.10, +8.85] | -0.621 [-1.125, -0.197] | trade-off |
|  |  | cal-regret (a) | 3,275 | 110 | 2.29 | 0.059 | +2.29 [+0.42, +4.69]† | -0.628 [-1.127, -0.211] | other rule better |
|  |  | cal-few (a) | 3,034 | 15 | 0.31 | 0.090 | +0.31 [+0.04, +0.77]† | -0.598 [-1.096, -0.191] | other rule better |
|  |  | cal-10% (a) | 3,705 | 425 | 8.85 | 0.125 | +8.85 [+2.52, +16.42] | -0.563 [-1.078, -0.131] | trade-off |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 0.686 | +0.00 [+0.00, +0.00] | -0.002 [-0.188, +0.162] | no resolved difference |
| SAR | Gate, D3 |  | 2,435 | 1 | 0.02 | 0.639 |  |  |  |
|  | Point rule |  | 3,402 | 120 | 2.50 | 0.037 | +2.48 [+0.25, +5.29]† | -0.602 [-1.082, -0.200] | other rule better |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 1,994 | 33 | 0.69 | 3.547 | +0.67 [+0.17, +1.33]† | +2.908 [+0.419, +5.985]† | no resolved difference |
|  |  | cal-regret (a) | 4,684 | 1,449 | 30.19 | 1.232 | +30.17 [+17.67, +42.54] | +0.593 [-0.286, +1.551] | gate better |
|  |  | cal-few (a) | 1,747 | 14 | 0.29 | 4.104 | +0.27 [+0.02, +0.65]† | +3.465 [+0.798, +6.705] | gate better |
|  |  | cal-10% (a) | 2,911 | 320 | 6.67 | 2.200 | +6.65 [+3.12, +11.12] | +1.561 [-0.179, +3.787] | gate better |
|  |  | ranking cut (a) | 2,435 | 128 | 2.67 | 2.776 | +2.65 [+1.02, +4.90] | +2.137 [+0.012, +4.840]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 3,420 | 361 | 7.52 | 0.303 | +7.50 [+1.33, +15.04]† | -0.336 [-0.800, +0.052] | no resolved difference |
|  |  | cal-regret (a) | 3,772 | 580 | 12.08 | 0.308 | +12.06 [+2.92, +23.02] | -0.331 [-0.865, +0.131] | gate better |
|  |  | cal-few (a) | 1,947 | 62 | 1.29 | 2.650 | +1.27 [-0.04, +3.83] | +2.011 [+0.619, +3.669] | gate better |
|  |  | cal-10% (a) | 3,486 | 405 | 8.44 | 0.334 | +8.42 [+1.38, +17.60]† | -0.305 [-0.778, +0.109] | no resolved difference |
|  |  | ranking cut (a) | 2,435 | 59 | 1.23 | 1.138 | +1.21 [-0.02, +3.58] | +0.499 [+0.004, +1.083]† | no resolved difference |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 3,176 | 139 | 2.90 | 0.241 | +2.88 [+0.33, +6.75]† | -0.399 [-0.874, -0.040]† | no resolved difference |
|  |  | cal-regret (a) | 3,309 | 221 | 4.60 | 0.242 | +4.58 [+0.67, +10.75]† | -0.397 [-0.880, -0.024]† | no resolved difference |
|  |  | cal-few (a) | 2,482 | 12 | 0.25 | 0.740 | +0.23 [+0.00, +0.56] | +0.101 [-0.339, +0.640] | no resolved difference |
|  |  | cal-10% (a) | 3,615 | 398 | 8.29 | 0.251 | +8.27 [+2.21, +16.17] | -0.388 [-0.888, +0.014] | gate better |
|  |  | ranking cut (a) | 2,435 | 5 | 0.10 | 0.721 | +0.08 [+0.00, +0.19] | +0.082 [-0.166, +0.361] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 3,267 | 207 | 4.31 | 0.222 | +4.29 [+0.48, +9.67]† | -0.417 [-0.889, -0.057]† | no resolved difference |
|  |  | cal-regret (a) | 3,525 | 339 | 7.06 | 0.203 | +7.04 [+1.44, +14.31]† | -0.436 [-0.926, -0.029]† | no resolved difference |
|  |  | cal-few (a) | 2,451 | 42 | 0.88 | 0.858 | +0.85 [-0.02, +2.54] | +0.219 [-0.209, +0.749] | no resolved difference |
|  |  | cal-10% (a) | 3,692 | 412 | 8.58 | 0.182 | +8.56 [+2.06, +16.94] | -0.457 [-0.963, -0.021]† | gate better |
|  |  | ranking cut (a) | 2,435 | 11 | 0.23 | 0.757 | +0.21 [-0.02, +0.56] | +0.118 [-0.164, +0.545] | no resolved difference |
|  | POEM-monitor-style | native | 1,793 | 220 | 4.58 | 5.184 | +4.56 [+2.33, +7.10] | +4.545 [+2.947, +6.139] | gate better |
|  |  | cal-regret (a) | 4,650 | 1,367 | 28.48 | 0.851 | +28.46 [+16.71, +40.21] | +0.212 [-0.410, +0.781] | gate better |
|  |  | cal-few (a) | 415 | 15 | 0.31 | 9.197 | +0.29 [+0.04, +0.67]† | +8.558 [+5.645, +11.468] | gate better |
|  |  | cal-10% (a) | 938 | 140 | 2.92 | 8.390 | +2.90 [+0.96, +5.96]† | +7.751 [+5.004, +10.542] | gate better |
|  |  | ranking cut (a) | 2,435 | 298 | 6.21 | 3.057 | +6.19 [+3.31, +9.38] | +2.418 [+1.486, +3.386] | gate better |
|  | Average confidence | native | 4,125 | 787 | 16.40 | 0.307 | +16.38 [+8.71, +24.62] | -0.332 [-0.879, +0.140] | gate better |
|  |  | cal-regret (a) | 3,721 | 456 | 9.50 | 0.380 | +9.48 [+3.73, +16.06] | -0.259 [-0.943, +0.519] | gate better |
|  |  | cal-few (a) | 2,976 | 16 | 0.33 | 0.560 | +0.31 [+0.04, +0.65]† | -0.079 [-0.930, +1.113] | no resolved difference |
|  |  | cal-10% (a) | 3,725 | 416 | 8.67 | 0.204 | +8.65 [+2.85, +15.35] | -0.436 [-0.985, +0.064] | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 1.212 | -0.02 [-0.06, +0.00] | +0.573 [-0.594, +2.369] | no resolved difference |
|  | Difference of confidences | native | 2,647 | 0 | 0.00 | 0.950 | -0.02 [-0.06, +0.00] | +0.311 [-0.684, +1.812] | no resolved difference |
|  |  | cal-regret (a) | 3,662 | 395 | 8.23 | 0.309 | +8.21 [+3.17, +14.10] | -0.330 [-0.949, +0.316] | gate better |
|  |  | cal-few (a) | 2,930 | 19 | 0.40 | 0.666 | +0.38 [+0.02, +0.83]† | +0.027 [-0.849, +1.273] | no resolved difference |
|  |  | cal-10% (a) | 3,702 | 418 | 8.71 | 0.255 | +8.69 [+3.10, +15.15] | -0.384 [-0.958, +0.165] | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 1.267 | -0.02 [-0.06, +0.00] | +0.628 [-0.529, +2.400] | no resolved difference |
|  | ATC, confidence, fitted temperature | native | 3,137 | 93 | 1.94 | 0.516 | +1.92 [+0.29, +4.15]† | -0.123 [-0.964, +1.040] | no resolved difference |
|  |  | cal-regret (a) | 3,747 | 522 | 10.88 | 0.553 | +10.85 [+4.81, +17.69] | -0.086 [-0.903, +0.968] | gate better |
|  |  | cal-few (a) | 2,805 | 21 | 0.44 | 0.782 | +0.42 [+0.00, +1.12] | +0.143 [-0.851, +1.632] | no resolved difference |
|  |  | cal-10% (a) | 3,673 | 404 | 8.42 | 0.296 | +8.40 [+3.02, +14.75] | -0.343 [-0.961, +0.298] | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 1.225 | -0.02 [-0.06, +0.00] | +0.586 [-0.606, +2.417] | no resolved difference |
|  | ATC, entropy, fitted temperature | native | 3,559 | 272 | 5.67 | 0.155 | +5.65 [+1.10, +11.15]† | -0.484 [-1.023, +0.002] | no resolved difference |
|  |  | cal-regret (a) | 3,692 | 395 | 8.23 | 0.234 | +8.21 [+2.54, +14.83] | -0.405 [-0.980, +0.144] | gate better |
|  |  | cal-few (a) | 2,866 | 18 | 0.38 | 0.618 | +0.35 [+0.00, +0.81] | -0.021 [-0.873, +1.174] | no resolved difference |
|  |  | cal-10% (a) | 3,738 | 415 | 8.65 | 0.162 | +8.62 [+2.56, +15.77] | -0.477 [-1.000, -0.022]† | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 1.101 | -0.02 [-0.06, +0.00] | +0.461 [-0.581, +2.050] | no resolved difference |
|  | COT, fitted temperature | native | 3,505 | 191 | 3.98 | 0.037 | +3.96 [+0.33, +8.31]† | -0.602 [-1.085, -0.195] | other rule better |
|  |  | cal-regret (a) | 3,319 | 64 | 1.33 | 0.022 | +1.31 [+0.10, +3.21]† | -0.617 [-1.098, -0.211] | other rule better |
|  |  | cal-few (a) | 3,226 | 17 | 0.35 | 0.026 | +0.33 [+0.00, +0.77] | -0.613 [-1.093, -0.210] | other rule better |
|  |  | cal-10% (a) | 3,768 | 423 | 8.81 | 0.100 | +8.79 [+2.42, +16.31] | -0.539 [-1.037, -0.122] | trade-off |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 0.625 | -0.02 [-0.06, +0.00] | -0.014 [-0.229, +0.145] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | native | 4,181 | 831 | 17.31 | 0.302 | +17.29 [+9.06, +26.31] | -0.337 [-0.879, +0.131] | gate better |
|  |  | cal-regret (a) | 3,367 | 113 | 2.35 | 0.043 | +2.33 [+0.31, +5.06]† | -0.596 [-1.075, -0.195] | other rule better |
|  |  | cal-few (a) | 2,892 | 53 | 1.10 | 0.290 | +1.08 [-0.06, +3.31] | -0.349 [-0.737, -0.062]† | no resolved difference |
|  |  | cal-10% (a) | 3,791 | 445 | 9.27 | 0.111 | +9.25 [+2.60, +16.94] | -0.528 [-1.027, -0.107]† | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 0.648 | -0.02 [-0.06, +0.00] | +0.009 [-0.087, +0.148] | no resolved difference |
|  | AETTA | native | 3,643 | 331 | 6.90 | 0.082 | +6.88 [+2.08, +12.65] | -0.557 [-1.048, -0.149] | trade-off |
|  |  | cal-regret (a) | 3,274 | 85 | 1.77 | 0.050 | +1.75 [+0.17, +3.56]† | -0.589 [-1.068, -0.192] | other rule better |
|  |  | cal-few (a) | 3,132 | 20 | 0.42 | 0.065 | +0.40 [+0.02, +0.90]† | -0.574 [-1.043, -0.187] | other rule better |
|  |  | cal-10% (a) | 3,743 | 414 | 8.62 | 0.107 | +8.60 [+2.96, +15.33] | -0.532 [-1.032, -0.115] | trade-off |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 0.635 | -0.02 [-0.06, +0.00] | -0.004 [-0.347, +0.282] | no resolved difference |

### VGG-16 with batch normalization: published methods against the gate, types represented (threshold or forest from the folds of the gate; gate D1)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. Main comparison with the types represented. Thresholds of the published scores use all development cells of the fold (768 in a complete stream seed), on which the gate is fitted and calibrated; the tuned margins of the gate's predictions use the calibration cells only. All published methods are our implementations. TTA/ALine-style: the formula is published, and an early version of the second paper reports the sign of the estimated gain; the calibrated thresholds are ours. The score of one cell uses 31 other adapted models. MORPHEUS-style: the paper gives no feature formulas, and its algorithm has no candidate that keeps the frozen model; we add one.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D1 |  | 2,557 | 7 | 0.15 | 0.121 |  |  |  |
|  | Point rule |  | 2,956 | 108 | 2.25 | 0.037 | +2.10 [+0.88, +3.58] | -0.084 [-0.150, -0.021] | trade-off |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (b) | 3,992 | 1,252 | 26.08 | 1.536 | +25.94 [+16.92, +34.73] | +1.415 [+0.858, +2.077] | gate better |
|  |  | cal-few (b) | 1,518 | 10 | 0.21 | 3.639 | +0.06 [-0.21, +0.33] | +3.518 [+1.181, +6.383] | gate better |
|  |  | cal-10% (b) | 2,478 | 250 | 5.21 | 2.203 | +5.06 [+2.58, +8.27] | +2.081 [+0.382, +4.219]† | gate better |
|  |  | ranking cut (b) | 2,557 | 295 | 6.15 | 2.129 | +6.00 [+3.27, +9.38] | +2.008 [+0.372, +4.078]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (b) | 2,957 | 267 | 5.56 | 0.251 | +5.42 [+1.48, +11.23]† | +0.130 [+0.025, +0.300]† | no resolved difference |
|  |  | cal-regret (b) | 2,963 | 276 | 5.75 | 0.261 | +5.60 [+1.58, +11.42]† | +0.139 [+0.032, +0.309]† | no resolved difference |
|  |  | cal-few (b) | 1,628 | 7 | 0.15 | 2.157 | +0.00 [-0.10, +0.12] | +2.035 [+1.077, +3.175] | gate better |
|  |  | cal-10% (b) | 3,039 | 319 | 6.65 | 0.265 | +6.50 [+1.90, +13.06] | +0.144 [+0.028, +0.336]† | gate better |
|  |  | ranking cut (b) | 2,557 | 98 | 2.04 | 0.341 | +1.90 [+0.10, +5.00]† | +0.220 [+0.067, +0.399] | gate better |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (b) | 2,884 | 99 | 2.06 | 0.074 | +1.92 [+0.98, +2.83] | -0.048 [-0.105, +0.005] | gate better |
|  |  | cal-regret (b) | 2,913 | 109 | 2.27 | 0.071 | +2.12 [+1.12, +3.15] | -0.050 [-0.111, +0.008] | gate better |
|  |  | cal-few (b) | 2,458 | 15 | 0.31 | 0.223 | +0.17 [-0.06, +0.44] | +0.101 [+0.026, +0.199] | gate better |
|  |  | cal-10% (b) | 3,210 | 322 | 6.71 | 0.131 | +6.56 [+3.06, +10.77] | +0.010 [-0.081, +0.123] | gate better |
|  |  | ranking cut (b) | 2,557 | 21 | 0.44 | 0.162 | +0.29 [+0.00, +0.65] | +0.040 [-0.002, +0.095] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (b) | 2,900 | 108 | 2.25 | 0.066 | +2.10 [+1.15, +3.10] | -0.055 [-0.108, -0.006]† | gate better |
|  |  | cal-regret (b) | 2,919 | 123 | 2.56 | 0.069 | +2.42 [+1.33, +3.54] | -0.052 [-0.104, -0.002]† | gate better |
|  |  | cal-few (b) | 2,424 | 12 | 0.25 | 0.252 | +0.10 [-0.12, +0.42] | +0.130 [+0.048, +0.223] | gate better |
|  |  | cal-10% (b) | 3,210 | 327 | 6.81 | 0.126 | +6.67 [+3.00, +10.96] | +0.005 [-0.086, +0.114] | gate better |
|  |  | ranking cut (b) | 2,557 | 23 | 0.48 | 0.153 | +0.33 [+0.02, +0.73]† | +0.032 [+0.015, +0.051] | gate better |
|  | POEM-monitor-style | cal-regret (b) | 3,572 | 964 | 20.08 | 1.376 | +19.94 [+11.77, +29.23] | +1.254 [+0.955, +1.569] | gate better |
|  |  | cal-few (b) | 229 | 14 | 0.29 | 8.430 | +0.15 [+0.02, +0.31]† | +8.309 [+5.418, +11.283] | gate better |
|  |  | cal-10% (b) | 571 | 62 | 1.29 | 7.417 | +1.15 [+0.56, +1.88] | +7.295 [+4.733, +9.944] | gate better |
|  |  | ranking cut (b) | 2,557 | 535 | 11.15 | 2.465 | +11.00 [+6.25, +16.71] | +2.344 [+1.738, +2.957] | gate better |
|  | Average confidence | cal-regret (b) | 3,337 | 485 | 10.10 | 0.387 | +9.96 [+5.83, +14.65] | +0.266 [+0.047, +0.566]† | gate better |
|  |  | cal-few (b) | 1,243 | 14 | 0.29 | 3.660 | +0.15 [-0.02, +0.40] | +3.539 [+1.568, +5.913] | gate better |
|  |  | cal-10% (b) | 3,057 | 314 | 6.54 | 0.447 | +6.40 [+3.92, +9.40] | +0.326 [-0.016, +0.907] | gate better |
|  |  | ranking cut (b) | 2,557 | 117 | 2.44 | 0.772 | +2.29 [+1.27, +3.48] | +0.651 [+0.017, +1.860]† | gate better |
|  | Difference of confidences | cal-regret (b) | 3,178 | 383 | 7.98 | 0.391 | +7.83 [+3.60, +12.77] | +0.269 [-0.027, +0.749] | gate better |
|  |  | cal-few (b) | 2,110 | 10 | 0.21 | 1.274 | +0.06 [-0.08, +0.25] | +1.153 [+0.183, +2.761]† | no resolved difference |
|  |  | cal-10% (b) | 3,082 | 312 | 6.50 | 0.384 | +6.35 [+2.56, +10.85] | +0.263 [-0.067, +0.814] | gate better |
|  |  | ranking cut (b) | 2,557 | 58 | 1.21 | 0.678 | +1.06 [+0.19, +2.27]† | +0.556 [-0.061, +1.664] | no resolved difference |
|  | ATC, confidence, fitted temperature | cal-regret (b) | 3,277 | 435 | 9.06 | 0.367 | +8.92 [+4.73, +13.65] | +0.246 [-0.019, +0.668] | gate better |
|  |  | cal-few (b) | 2,329 | 11 | 0.23 | 0.885 | +0.08 [-0.12, +0.35] | +0.764 [+0.005, +2.211]† | no resolved difference |
|  |  | cal-10% (b) | 3,123 | 319 | 6.65 | 0.365 | +6.50 [+3.29, +10.00] | +0.243 [-0.070, +0.786] | gate better |
|  |  | ranking cut (b) | 2,557 | 40 | 0.83 | 0.639 | +0.69 [+0.19, +1.33] | +0.518 [-0.081, +1.669] | gate better |
|  | ATC, entropy, fitted temperature | cal-regret (b) | 3,177 | 315 | 6.56 | 0.222 | +6.42 [+3.10, +10.10] | +0.101 [-0.074, +0.354] | gate better |
|  |  | cal-few (b) | 2,389 | 15 | 0.31 | 0.732 | +0.17 [-0.08, +0.46] | +0.610 [-0.010, +1.782] | no resolved difference |
|  |  | cal-10% (b) | 3,205 | 332 | 6.92 | 0.216 | +6.77 [+3.33, +10.60] | +0.095 [-0.071, +0.329] | gate better |
|  |  | ranking cut (b) | 2,557 | 39 | 0.81 | 0.524 | +0.67 [+0.21, +1.21] | +0.402 [-0.075, +1.304] | gate better |
|  | COT, fitted temperature | cal-regret (b) | 2,937 | 90 | 1.88 | 0.030 | +1.73 [+0.73, +3.00] | -0.091 [-0.155, -0.031] | trade-off |
|  |  | cal-few (b) | 2,678 | 10 | 0.21 | 0.062 | +0.06 [-0.04, +0.21] | -0.060 [-0.095, -0.026] | other rule better |
|  |  | cal-10% (b) | 3,247 | 327 | 6.81 | 0.098 | +6.67 [+2.83, +11.19] | -0.024 [-0.116, +0.080] | gate better |
|  |  | ranking cut (b) | 2,557 | 0 | 0.00 | 0.108 | -0.15 [-0.33, -0.02]† | -0.014 [-0.035, +0.005] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | cal-regret (b) | 2,968 | 161 | 3.35 | 0.085 | +3.21 [+1.08, +6.33] | -0.037 [-0.104, +0.043] | gate better |
|  |  | cal-few (b) | 2,343 | 12 | 0.25 | 0.317 | +0.10 [-0.08, +0.42] | +0.196 [+0.042, +0.394]† | no resolved difference |
|  |  | cal-10% (b) | 3,237 | 326 | 6.79 | 0.126 | +6.65 [+3.12, +11.33] | +0.005 [-0.096, +0.131] | gate better |
|  |  | ranking cut (b) | 2,557 | 25 | 0.52 | 0.166 | +0.38 [+0.00, +1.00] | +0.045 [-0.028, +0.132] | no resolved difference |
|  | AETTA | cal-regret (b) | 2,866 | 82 | 1.71 | 0.049 | +1.56 [+0.65, +2.62] | -0.072 [-0.125, -0.026] | trade-off |
|  |  | cal-few (b) | 2,645 | 8 | 0.17 | 0.085 | +0.02 [-0.17, +0.17] | -0.036 [-0.081, +0.007] | no resolved difference |
|  |  | cal-10% (b) | 3,216 | 327 | 6.81 | 0.123 | +6.67 [+3.54, +10.12] | +0.001 [-0.078, +0.080] | gate better |
|  |  | ranking cut (b) | 2,557 | 3 | 0.06 | 0.125 | -0.08 [-0.23, +0.02] | +0.003 [-0.037, +0.055] | no resolved difference |
| EATA | Gate, D1 |  | 3,004 | 14 | 0.29 | 0.095 |  |  |  |
|  | Point rule |  | 3,341 | 105 | 2.19 | 0.026 | +1.90 [+0.29, +3.96]† | -0.068 [-0.152, +0.003] | no resolved difference |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (b) | 4,710 | 1,436 | 29.92 | 0.872 | +29.62 [+17.00, +41.92] | +0.778 [+0.431, +1.118] | gate better |
|  |  | cal-few (b) | 1,747 | 11 | 0.23 | 4.014 | -0.06 [-0.69, +0.38] | +3.920 [+1.201, +7.248] | gate better |
|  |  | cal-10% (b) | 2,853 | 298 | 6.21 | 2.274 | +5.92 [+2.44, +10.00] | +2.179 [+0.285, +4.550]† | gate better |
|  |  | ranking cut (b) | 3,004 | 363 | 7.56 | 2.095 | +7.27 [+3.19, +11.92] | +2.000 [+0.280, +4.161]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (b) | 3,387 | 301 | 6.27 | 0.181 | +5.98 [+1.06, +12.71]† | +0.086 [+0.010, +0.178]† | no resolved difference |
|  |  | cal-regret (b) | 3,350 | 276 | 5.75 | 0.180 | +5.46 [+0.90, +11.81]† | +0.085 [+0.010, +0.172]† | no resolved difference |
|  |  | cal-few (b) | 1,901 | 11 | 0.23 | 1.972 | -0.06 [-0.17, +0.00] | +1.878 [+1.115, +2.700] | gate better |
|  |  | cal-10% (b) | 3,459 | 348 | 7.25 | 0.186 | +6.96 [+1.40, +14.60]† | +0.091 [+0.011, +0.194]† | no resolved difference |
|  |  | ranking cut (b) | 3,004 | 110 | 2.29 | 0.270 | +2.00 [+0.10, +5.31]† | +0.176 [+0.059, +0.303] | gate better |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (b) | 3,320 | 104 | 2.17 | 0.042 | +1.88 [+0.27, +4.06]† | -0.052 [-0.146, +0.027] | no resolved difference |
|  |  | cal-regret (b) | 3,307 | 98 | 2.04 | 0.040 | +1.75 [+0.27, +3.75]† | -0.055 [-0.146, +0.022] | no resolved difference |
|  |  | cal-few (b) | 2,908 | 8 | 0.17 | 0.179 | -0.12 [-0.65, +0.21] | +0.084 [+0.024, +0.163] | gate better |
|  |  | cal-10% (b) | 3,653 | 368 | 7.67 | 0.106 | +7.38 [+1.48, +14.52] | +0.012 [-0.106, +0.131] | gate better |
|  |  | ranking cut (b) | 3,004 | 9 | 0.19 | 0.115 | -0.10 [-0.60, +0.21] | +0.021 [-0.038, +0.088] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (b) | 3,347 | 128 | 2.67 | 0.043 | +2.38 [+0.33, +4.98]† | -0.052 [-0.136, +0.020] | no resolved difference |
|  |  | cal-regret (b) | 3,295 | 99 | 2.06 | 0.046 | +1.77 [+0.29, +3.65]† | -0.048 [-0.129, +0.019] | no resolved difference |
|  |  | cal-few (b) | 2,932 | 9 | 0.19 | 0.163 | -0.10 [-0.54, +0.17] | +0.068 [+0.016, +0.129] | gate better |
|  |  | cal-10% (b) | 3,649 | 362 | 7.54 | 0.099 | +7.25 [+1.62, +14.25] | +0.004 [-0.109, +0.115] | gate better |
|  |  | ranking cut (b) | 3,004 | 11 | 0.23 | 0.114 | -0.06 [-0.40, +0.15] | +0.019 [-0.014, +0.054] | no resolved difference |
|  | POEM-monitor-style | cal-regret (b) | 4,517 | 1,303 | 27.15 | 0.867 | +26.85 [+15.48, +38.17] | +0.772 [+0.454, +1.102] | gate better |
|  |  | cal-few (b) | 309 | 11 | 0.23 | 9.572 | -0.06 [-0.35, +0.12] | +9.478 [+6.421, +12.492] | gate better |
|  |  | cal-10% (b) | 751 | 76 | 1.58 | 8.478 | +1.29 [+0.65, +2.12] | +8.383 [+5.646, +11.111] | gate better |
|  |  | ranking cut (b) | 3,004 | 471 | 9.81 | 1.712 | +9.52 [+5.02, +14.52] | +1.618 [+1.196, +2.038] | gate better |
|  | Average confidence | cal-regret (b) | 3,655 | 403 | 8.40 | 0.241 | +8.10 [+2.96, +14.31] | +0.147 [-0.038, +0.399] | gate better |
|  |  | cal-few (b) | 2,476 | 10 | 0.21 | 1.133 | -0.08 [-0.27, +0.04] | +1.038 [+0.152, +2.629]† | no resolved difference |
|  |  | cal-10% (b) | 3,626 | 373 | 7.77 | 0.220 | +7.48 [+2.67, +13.33] | +0.126 [-0.055, +0.372] | gate better |
|  |  | ranking cut (b) | 3,004 | 70 | 1.46 | 0.550 | +1.17 [+0.31, +2.17] | +0.455 [-0.050, +1.385] | gate better |
|  | Difference of confidences | cal-regret (b) | 3,627 | 369 | 7.69 | 0.191 | +7.40 [+2.04, +13.94] | +0.096 [-0.073, +0.318] | gate better |
|  |  | cal-few (b) | 2,758 | 12 | 0.25 | 0.702 | -0.04 [-0.21, +0.10] | +0.607 [+0.012, +1.708]† | no resolved difference |
|  |  | cal-10% (b) | 3,643 | 374 | 7.79 | 0.165 | +7.50 [+2.00, +14.27] | +0.071 [-0.082, +0.255] | gate better |
|  |  | ranking cut (b) | 3,004 | 46 | 0.96 | 0.511 | +0.67 [+0.10, +1.40]† | +0.416 [-0.070, +1.313] | no resolved difference |
|  | ATC, confidence, fitted temperature | cal-regret (b) | 3,700 | 454 | 9.46 | 0.258 | +9.17 [+3.04, +16.46] | +0.164 [-0.048, +0.449] | gate better |
|  |  | cal-few (b) | 2,746 | 13 | 0.27 | 0.755 | -0.02 [-0.46, +0.35] | +0.661 [-0.007, +1.880] | no resolved difference |
|  |  | cal-10% (b) | 3,581 | 369 | 7.69 | 0.301 | +7.40 [+2.02, +13.83] | +0.207 [-0.069, +0.640] | gate better |
|  |  | ranking cut (b) | 3,004 | 71 | 1.48 | 0.579 | +1.19 [+0.12, +2.67]† | +0.485 [-0.060, +1.483] | no resolved difference |
|  | ATC, entropy, fitted temperature | cal-regret (b) | 3,597 | 352 | 7.33 | 0.167 | +7.04 [+1.69, +13.48] | +0.073 [-0.081, +0.256] | gate better |
|  |  | cal-few (b) | 2,814 | 12 | 0.25 | 0.611 | -0.04 [-0.54, +0.33] | +0.516 [-0.019, +1.488] | no resolved difference |
|  |  | cal-10% (b) | 3,635 | 370 | 7.71 | 0.159 | +7.42 [+1.85, +14.12] | +0.064 [-0.081, +0.229] | gate better |
|  |  | ranking cut (b) | 3,004 | 45 | 0.94 | 0.427 | +0.65 [-0.06, +1.52] | +0.333 [-0.060, +1.032] | no resolved difference |
|  | COT, fitted temperature | cal-regret (b) | 3,279 | 59 | 1.23 | 0.019 | +0.94 [+0.17, +1.92]† | -0.075 [-0.158, -0.005]† | no resolved difference |
|  |  | cal-few (b) | 3,097 | 10 | 0.21 | 0.053 | -0.08 [-0.23, +0.00] | -0.041 [-0.091, -0.002]† | no resolved difference |
|  |  | cal-10% (b) | 3,672 | 376 | 7.83 | 0.087 | +7.54 [+1.67, +14.90]† | -0.008 [-0.114, +0.097] | no resolved difference |
|  |  | ranking cut (b) | 3,004 | 2 | 0.04 | 0.086 | -0.25 [-0.71, +0.00] | -0.009 [-0.042, +0.018] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | cal-regret (b) | 3,377 | 148 | 3.08 | 0.043 | +2.79 [+0.33, +6.58]† | -0.052 [-0.131, +0.015] | no resolved difference |
|  |  | cal-few (b) | 2,603 | 11 | 0.23 | 0.422 | -0.06 [-0.17, +0.00] | +0.328 [+0.085, +0.623] | gate better |
|  |  | cal-10% (b) | 3,669 | 377 | 7.85 | 0.095 | +7.56 [+2.15, +14.52] | +0.001 [-0.106, +0.099] | gate better |
|  |  | ranking cut (b) | 3,004 | 62 | 1.29 | 0.146 | +1.00 [-0.12, +3.12] | +0.052 [-0.028, +0.157] | no resolved difference |
|  | AETTA | cal-regret (b) | 3,278 | 108 | 2.25 | 0.057 | +1.96 [+0.23, +4.15]† | -0.037 [-0.119, +0.026] | no resolved difference |
|  |  | cal-few (b) | 2,989 | 12 | 0.25 | 0.112 | -0.04 [-0.60, +0.44] | +0.017 [-0.057, +0.110] | no resolved difference |
|  |  | cal-10% (b) | 3,641 | 370 | 7.71 | 0.107 | +7.42 [+2.08, +13.81] | +0.012 [-0.102, +0.128] | gate better |
|  |  | ranking cut (b) | 3,004 | 9 | 0.19 | 0.101 | -0.10 [-0.67, +0.31] | +0.007 [-0.065, +0.092] | no resolved difference |
| SAR | Gate, D1 |  | 3,060 | 4 | 0.08 | 0.088 |  |  |  |
|  | Point rule |  | 3,357 | 85 | 1.77 | 0.025 | +1.69 [+0.25, +3.40]† | -0.064 [-0.122, -0.015] | other rule better |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (b) | 4,742 | 1,417 | 29.52 | 0.829 | +29.44 [+17.21, +41.48] | +0.740 [+0.419, +1.065] | gate better |
|  |  | cal-few (b) | 1,704 | 13 | 0.27 | 4.207 | +0.19 [-0.04, +0.48] | +4.118 [+1.479, +7.279] | gate better |
|  |  | cal-10% (b) | 2,877 | 292 | 6.08 | 2.178 | +6.00 [+2.92, +9.79] | +2.090 [+0.349, +4.209]† | gate better |
|  |  | ranking cut (b) | 3,060 | 372 | 7.75 | 1.946 | +7.67 [+3.98, +11.98] | +1.858 [+0.329, +3.728]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (b) | 3,473 | 318 | 6.62 | 0.195 | +6.54 [+1.27, +13.02]† | +0.106 [+0.033, +0.193] | gate better |
|  |  | cal-regret (b) | 3,514 | 352 | 7.33 | 0.209 | +7.25 [+1.46, +14.38]† | +0.120 [+0.036, +0.226] | gate better |
|  |  | cal-few (b) | 2,058 | 16 | 0.33 | 1.603 | +0.25 [-0.12, +0.92] | +1.515 [+0.894, +2.142] | gate better |
|  |  | cal-10% (b) | 3,529 | 352 | 7.33 | 0.198 | +7.25 [+1.48, +14.40]† | +0.109 [+0.024, +0.220]† | no resolved difference |
|  |  | ranking cut (b) | 3,060 | 113 | 2.35 | 0.285 | +2.27 [+0.19, +5.52]† | +0.197 [+0.062, +0.346] | gate better |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (b) | 3,357 | 119 | 2.48 | 0.059 | +2.40 [+0.48, +4.94]† | -0.029 [-0.087, +0.024] | no resolved difference |
|  |  | cal-regret (b) | 3,345 | 114 | 2.38 | 0.059 | +2.29 [+0.48, +4.67]† | -0.029 [-0.086, +0.022] | no resolved difference |
|  |  | cal-few (b) | 2,875 | 12 | 0.25 | 0.238 | +0.17 [+0.02, +0.35]† | +0.149 [+0.057, +0.252] | gate better |
|  |  | cal-10% (b) | 3,699 | 374 | 7.79 | 0.117 | +7.71 [+2.02, +14.42] | +0.028 [-0.059, +0.125] | gate better |
|  |  | ranking cut (b) | 3,060 | 22 | 0.46 | 0.116 | +0.38 [+0.10, +0.69] | +0.028 [-0.020, +0.085] | gate better |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (b) | 3,410 | 142 | 2.96 | 0.059 | +2.88 [+0.56, +5.73]† | -0.029 [-0.081, +0.020] | no resolved difference |
|  |  | cal-regret (b) | 3,354 | 116 | 2.42 | 0.061 | +2.33 [+0.52, +4.73]† | -0.027 [-0.073, +0.019] | no resolved difference |
|  |  | cal-few (b) | 2,797 | 10 | 0.21 | 0.296 | +0.12 [+0.02, +0.27]† | +0.207 [+0.080, +0.348] | gate better |
|  |  | cal-10% (b) | 3,680 | 351 | 7.31 | 0.107 | +7.23 [+1.81, +13.77] | +0.018 [-0.065, +0.111] | gate better |
|  |  | ranking cut (b) | 3,060 | 25 | 0.52 | 0.122 | +0.44 [+0.15, +0.77] | +0.034 [+0.007, +0.063] | gate better |
|  | POEM-monitor-style | cal-regret (b) | 4,530 | 1,255 | 26.15 | 0.810 | +26.06 [+15.40, +36.92] | +0.722 [+0.427, +1.030] | gate better |
|  |  | cal-few (b) | 367 | 14 | 0.29 | 9.464 | +0.21 [+0.02, +0.42]† | +9.375 [+6.417, +12.326] | gate better |
|  |  | cal-10% (b) | 1,082 | 118 | 2.46 | 7.557 | +2.38 [+1.25, +3.58] | +7.468 [+5.104, +9.841] | gate better |
|  |  | ranking cut (b) | 3,060 | 444 | 9.25 | 1.595 | +9.17 [+5.10, +13.56] | +1.506 [+1.100, +1.928] | gate better |
|  | Average confidence | cal-regret (b) | 3,702 | 389 | 8.10 | 0.178 | +8.02 [+2.90, +14.06] | +0.089 [-0.050, +0.285] | gate better |
|  |  | cal-few (b) | 2,908 | 10 | 0.21 | 0.622 | +0.12 [+0.00, +0.25] | +0.534 [-0.016, +1.568] | no resolved difference |
|  |  | cal-10% (b) | 3,699 | 389 | 8.10 | 0.183 | +8.02 [+2.85, +14.06] | +0.095 [-0.050, +0.304] | gate better |
|  |  | ranking cut (b) | 3,060 | 28 | 0.58 | 0.493 | +0.50 [+0.04, +1.10]† | +0.404 [-0.058, +1.281] | no resolved difference |
|  | Difference of confidences | cal-regret (b) | 3,643 | 372 | 7.75 | 0.248 | +7.67 [+3.04, +13.12] | +0.160 [-0.029, +0.459] | gate better |
|  |  | cal-few (b) | 2,866 | 10 | 0.21 | 0.729 | +0.12 [-0.04, +0.38] | +0.640 [+0.051, +1.733]† | no resolved difference |
|  |  | cal-10% (b) | 3,667 | 382 | 7.96 | 0.231 | +7.88 [+2.94, +13.67] | +0.143 [-0.036, +0.418] | gate better |
|  |  | ranking cut (b) | 3,060 | 41 | 0.85 | 0.546 | +0.77 [+0.06, +1.65]† | +0.458 [-0.025, +1.364] | no resolved difference |
|  | ATC, confidence, fitted temperature | cal-regret (b) | 3,740 | 451 | 9.40 | 0.267 | +9.31 [+3.94, +15.46] | +0.179 [-0.021, +0.486] | gate better |
|  |  | cal-few (b) | 2,769 | 11 | 0.23 | 0.789 | +0.15 [-0.06, +0.46] | +0.701 [+0.003, +1.960]† | no resolved difference |
|  |  | cal-10% (b) | 3,636 | 372 | 7.75 | 0.278 | +7.67 [+2.85, +13.38] | +0.189 [-0.047, +0.576] | gate better |
|  |  | ranking cut (b) | 3,060 | 71 | 1.48 | 0.583 | +1.40 [+0.10, +3.27]† | +0.494 [-0.047, +1.514] | no resolved difference |
|  | ATC, entropy, fitted temperature | cal-regret (b) | 3,642 | 333 | 6.94 | 0.148 | +6.85 [+1.83, +12.88] | +0.059 [-0.070, +0.229] | gate better |
|  |  | cal-few (b) | 2,835 | 13 | 0.27 | 0.636 | +0.19 [-0.04, +0.48] | +0.548 [-0.002, +1.542] | no resolved difference |
|  |  | cal-10% (b) | 3,690 | 369 | 7.69 | 0.136 | +7.60 [+2.23, +13.96] | +0.048 [-0.062, +0.175] | gate better |
|  |  | ranking cut (b) | 3,060 | 59 | 1.23 | 0.437 | +1.15 [+0.06, +2.79]† | +0.349 [-0.041, +1.064] | no resolved difference |
|  | COT, fitted temperature | cal-regret (b) | 3,307 | 52 | 1.08 | 0.020 | +1.00 [+0.04, +2.23]† | -0.068 [-0.129, -0.017] | other rule better |
|  |  | cal-few (b) | 3,193 | 10 | 0.21 | 0.032 | +0.12 [-0.04, +0.33] | -0.056 [-0.106, -0.015] | other rule better |
|  |  | cal-10% (b) | 3,718 | 375 | 7.81 | 0.084 | +7.73 [+1.94, +14.56] | -0.005 [-0.085, +0.074] | gate better |
|  |  | ranking cut (b) | 3,060 | 1 | 0.02 | 0.082 | -0.06 [-0.15, +0.02] | -0.007 [-0.027, +0.010] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | cal-regret (b) | 3,371 | 107 | 2.23 | 0.036 | +2.15 [+0.29, +4.79]† | -0.052 [-0.108, -0.006]† | no resolved difference |
|  |  | cal-few (b) | 2,805 | 14 | 0.29 | 0.294 | +0.21 [-0.12, +0.79] | +0.205 [+0.043, +0.398] | gate better |
|  |  | cal-10% (b) | 3,722 | 376 | 7.83 | 0.089 | +7.75 [+2.19, +14.19] | +0.001 [-0.078, +0.075] | gate better |
|  |  | ranking cut (b) | 3,060 | 45 | 0.94 | 0.142 | +0.85 [-0.12, +2.73] | +0.054 [-0.033, +0.169] | no resolved difference |
|  | AETTA | cal-regret (b) | 3,268 | 76 | 1.58 | 0.045 | +1.50 [+0.25, +3.10]† | -0.044 [-0.103, +0.000] | no resolved difference |
|  |  | cal-few (b) | 3,079 | 11 | 0.23 | 0.092 | +0.15 [-0.06, +0.44] | +0.004 [-0.058, +0.083] | no resolved difference |
|  |  | cal-10% (b) | 3,704 | 384 | 8.00 | 0.099 | +7.92 [+2.77, +14.08] | +0.010 [-0.072, +0.092] | gate better |
|  |  | ranking cut (b) | 3,060 | 9 | 0.19 | 0.097 | +0.10 [-0.04, +0.27] | +0.008 [-0.052, +0.089] | no resolved difference |

### VGG-16 with batch normalization: the same rules against gate D1 (favours the gate)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. This comparison favours the gate: it knows the scored type, and its folds may hold the repeat of the scored condition. Shown for continuity with the earlier comparison only.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D1 |  | 2,557 | 7 | 0.15 | 0.121 |  |  |  |
|  | Point rule |  | 2,956 | 108 | 2.25 | 0.037 | +2.10 [+0.88, +3.58] | -0.084 [-0.150, -0.021] | trade-off |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 1,371 | 3 | 0.06 | 3.932 | -0.08 [-0.29, +0.08] | +3.810 [+1.401, +6.741] | gate better |
|  |  | cal-regret (a) | 3,977 | 1,299 | 27.06 | 1.807 | +26.92 [+17.46, +36.17] | +1.685 [+0.918, +2.766] | gate better |
|  |  | cal-few (a) | 1,654 | 26 | 0.54 | 3.393 | +0.40 [-0.19, +1.33] | +3.271 [+0.979, +6.091] | gate better |
|  |  | cal-10% (a) | 2,483 | 256 | 5.33 | 2.201 | +5.19 [+2.50, +8.67] | +2.080 [+0.381, +4.223]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 2,920 | 335 | 6.98 | 0.428 | +6.83 [+1.31, +14.67]† | +0.307 [+0.102, +0.582] | gate better |
|  |  | cal-regret (a) | 3,070 | 430 | 8.96 | 0.414 | +8.81 [+2.12, +17.25] | +0.292 [+0.103, +0.551] | gate better |
|  |  | cal-few (a) | 1,361 | 92 | 1.92 | 4.240 | +1.77 [-0.10, +5.27] | +4.119 [+1.964, +6.502] | gate better |
|  |  | cal-10% (a) | 2,849 | 320 | 6.67 | 0.509 | +6.52 [+0.60, +15.69]† | +0.388 [+0.134, +0.719] | gate better |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 2,828 | 173 | 3.60 | 0.192 | +3.46 [+0.85, +6.98]† | +0.070 [-0.045, +0.222] | no resolved difference |
|  |  | cal-regret (a) | 2,885 | 215 | 4.48 | 0.206 | +4.33 [+0.83, +9.96]† | +0.085 [-0.050, +0.262] | no resolved difference |
|  |  | cal-few (a) | 2,241 | 6 | 0.12 | 0.427 | -0.02 [-0.06, +0.00] | +0.306 [+0.075, +0.582] | gate better |
|  |  | cal-10% (a) | 3,054 | 318 | 6.62 | 0.241 | +6.48 [+1.46, +13.48]† | +0.119 [-0.046, +0.334] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 2,733 | 150 | 3.12 | 0.193 | +2.98 [+0.31, +6.90]† | +0.072 [-0.004, +0.162] | no resolved difference |
|  |  | cal-regret (a) | 2,917 | 240 | 5.00 | 0.193 | +4.85 [+0.83, +10.50]† | +0.072 [-0.043, +0.218] | no resolved difference |
|  |  | cal-few (a) | 2,181 | 36 | 0.75 | 0.626 | +0.60 [-0.08, +1.90] | +0.505 [+0.171, +0.902] | gate better |
|  |  | cal-10% (a) | 3,060 | 338 | 7.04 | 0.254 | +6.90 [+1.29, +15.27]† | +0.133 [-0.052, +0.400] | no resolved difference |
|  | POEM-monitor-style | native | 1,793 | 379 | 7.90 | 4.527 | +7.75 [+4.25, +11.90] | +4.405 [+3.087, +5.748] | gate better |
|  |  | cal-regret (a) | 3,551 | 948 | 19.75 | 1.372 | +19.60 [+11.58, +28.71] | +1.250 [+0.964, +1.553] | gate better |
|  |  | cal-few (a) | 249 | 16 | 0.33 | 8.327 | +0.19 [+0.02, +0.40]† | +8.205 [+5.378, +11.094] | gate better |
|  |  | cal-10% (a) | 595 | 77 | 1.60 | 7.377 | +1.46 [+0.58, +2.69] | +7.256 [+4.698, +9.894] | gate better |
|  | Average confidence | native | 3,945 | 1,024 | 21.33 | 0.670 | +21.19 [+11.77, +31.69] | +0.548 [+0.249, +0.894] | gate better |
|  |  | cal-regret (a) | 3,351 | 558 | 11.62 | 0.639 | +11.48 [+6.04, +17.94] | +0.517 [+0.064, +1.244]† | gate better |
|  |  | cal-few (a) | 1,416 | 13 | 0.27 | 3.068 | +0.12 [-0.06, +0.42] | +2.946 [+1.110, +5.281] | gate better |
|  |  | cal-10% (a) | 3,095 | 344 | 7.17 | 0.479 | +7.02 [+3.92, +11.04] | +0.357 [-0.019, +0.983] | gate better |
|  | Difference of confidences | native | 2,033 | 8 | 0.17 | 1.400 | +0.02 [-0.12, +0.23] | +1.279 [+0.241, +2.995]† | no resolved difference |
|  |  | cal-regret (a) | 3,168 | 419 | 8.73 | 0.561 | +8.58 [+3.73, +14.25] | +0.439 [-0.024, +1.240] | gate better |
|  |  | cal-few (a) | 2,171 | 19 | 0.40 | 1.165 | +0.25 [-0.06, +0.79] | +1.044 [+0.129, +2.611]† | no resolved difference |
|  |  | cal-10% (a) | 3,113 | 348 | 7.25 | 0.409 | +7.10 [+2.58, +12.54] | +0.288 [-0.053, +0.849] | gate better |
|  | ATC, confidence, fitted temperature | native | 2,631 | 59 | 1.23 | 0.574 | +1.08 [+0.38, +1.96] | +0.453 [-0.092, +1.495] | gate better |
|  |  | cal-regret (a) | 3,164 | 398 | 8.29 | 0.581 | +8.15 [+4.21, +12.54] | +0.460 [-0.039, +1.358] | gate better |
|  |  | cal-few (a) | 2,358 | 13 | 0.27 | 0.855 | +0.12 [-0.10, +0.48] | +0.734 [-0.013, +2.158] | no resolved difference |
|  |  | cal-10% (a) | 3,164 | 350 | 7.29 | 0.378 | +7.15 [+3.38, +11.38] | +0.257 [-0.064, +0.800] | gate better |
|  | ATC, entropy, fitted temperature | native | 2,979 | 175 | 3.65 | 0.236 | +3.50 [+1.81, +5.33] | +0.114 [-0.117, +0.510] | gate better |
|  |  | cal-regret (a) | 3,194 | 381 | 7.94 | 0.447 | +7.79 [+3.83, +12.23] | +0.326 [-0.055, +0.981] | gate better |
|  |  | cal-few (a) | 2,411 | 13 | 0.27 | 0.706 | +0.12 [-0.12, +0.40] | +0.584 [-0.037, +1.766] | no resolved difference |
|  |  | cal-10% (a) | 3,233 | 368 | 7.67 | 0.268 | +7.52 [+3.48, +12.10] | +0.146 [-0.064, +0.455] | gate better |
|  | COT, fitted temperature | native | 2,922 | 81 | 1.69 | 0.028 | +1.54 [+0.60, +2.77] | -0.093 [-0.156, -0.033] | trade-off |
|  |  | cal-regret (a) | 2,929 | 90 | 1.88 | 0.031 | +1.73 [+0.67, +3.10] | -0.090 [-0.153, -0.030] | trade-off |
|  |  | cal-few (a) | 2,687 | 14 | 0.29 | 0.059 | +0.15 [+0.00, +0.31] | -0.062 [-0.099, -0.028] | other rule better |
|  |  | cal-10% (a) | 3,291 | 371 | 7.73 | 0.120 | +7.58 [+3.00, +13.00] | -0.002 [-0.106, +0.118] | gate better |
|  | Nuclear norm, temperature 0.4 | native | 3,680 | 757 | 15.77 | 0.399 | +15.62 [+8.40, +23.94] | +0.277 [+0.086, +0.516] | gate better |
|  |  | cal-regret (a) | 2,941 | 170 | 3.54 | 0.098 | +3.40 [+0.85, +7.19]† | -0.023 [-0.091, +0.066] | no resolved difference |
|  |  | cal-few (a) | 2,327 | 21 | 0.44 | 0.338 | +0.29 [-0.08, +0.98] | +0.216 [+0.040, +0.451]† | no resolved difference |
|  |  | cal-10% (a) | 3,275 | 362 | 7.54 | 0.151 | +7.40 [+3.08, +13.17] | +0.030 [-0.094, +0.198] | gate better |
|  | AETTA | native | 2,892 | 89 | 1.85 | 0.045 | +1.71 [+0.71, +2.85] | -0.077 [-0.131, -0.028] | trade-off |
|  |  | cal-regret (a) | 2,870 | 83 | 1.73 | 0.049 | +1.58 [+0.58, +2.75] | -0.073 [-0.125, -0.026] | trade-off |
|  |  | cal-few (a) | 2,660 | 13 | 0.27 | 0.081 | +0.12 [-0.15, +0.44] | -0.040 [-0.083, -0.002]† | no resolved difference |
|  |  | cal-10% (a) | 3,237 | 346 | 7.21 | 0.131 | +7.06 [+3.58, +10.94] | +0.010 [-0.077, +0.096] | gate better |
| EATA | Gate, D1 |  | 3,004 | 14 | 0.29 | 0.095 |  |  |  |
|  | Point rule |  | 3,341 | 105 | 2.19 | 0.026 | +1.90 [+0.29, +3.96]† | -0.068 [-0.152, +0.003] | no resolved difference |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 2,010 | 37 | 0.77 | 3.481 | +0.48 [-0.42, +1.56] | +3.386 [+0.720, +6.592] | gate better |
|  |  | cal-regret (a) | 4,714 | 1,493 | 31.10 | 1.111 | +30.81 [+17.73, +43.65] | +1.017 [+0.488, +1.641] | gate better |
|  |  | cal-few (a) | 1,770 | 20 | 0.42 | 3.993 | +0.12 [-0.65, +0.88] | +3.898 [+1.162, +7.252] | gate better |
|  |  | cal-10% (a) | 2,855 | 317 | 6.60 | 2.350 | +6.31 [+2.52, +10.92] | +2.255 [+0.295, +4.664]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 3,344 | 349 | 7.27 | 0.283 | +6.98 [+1.15, +14.63]† | +0.189 [+0.079, +0.307] | gate better |
|  |  | cal-regret (a) | 3,715 | 664 | 13.83 | 0.364 | +13.54 [+3.17, +26.17] | +0.270 [+0.100, +0.480] | gate better |
|  |  | cal-few (a) | 1,731 | 94 | 1.96 | 3.614 | +1.67 [-0.12, +5.12] | +3.519 [+1.636, +5.679] | gate better |
|  |  | cal-10% (a) | 3,389 | 375 | 7.81 | 0.307 | +7.52 [+0.96, +16.71]† | +0.213 [+0.073, +0.379] | gate better |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 3,127 | 148 | 3.08 | 0.219 | +2.79 [+0.08, +7.12]† | +0.125 [-0.038, +0.368] | no resolved difference |
|  |  | cal-regret (a) | 3,257 | 241 | 5.02 | 0.238 | +4.73 [+0.44, +11.73]† | +0.143 [-0.018, +0.361] | no resolved difference |
|  |  | cal-few (a) | 2,492 | 37 | 0.77 | 0.717 | +0.48 [-0.08, +1.46] | +0.622 [+0.110, +1.228]† | no resolved difference |
|  |  | cal-10% (a) | 3,511 | 395 | 8.23 | 0.256 | +7.94 [+1.62, +16.35]† | +0.161 [-0.021, +0.391] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 3,172 | 210 | 4.38 | 0.209 | +4.08 [+0.10, +9.75]† | +0.114 [+0.049, +0.188] | gate better |
|  |  | cal-regret (a) | 3,429 | 328 | 6.83 | 0.186 | +6.54 [+1.08, +13.60]† | +0.092 [+0.011, +0.181]† | no resolved difference |
|  |  | cal-few (a) | 2,380 | 61 | 1.27 | 0.874 | +0.98 [-0.12, +3.06] | +0.779 [+0.268, +1.381] | gate better |
|  |  | cal-10% (a) | 3,587 | 410 | 8.54 | 0.190 | +8.25 [+1.65, +16.81]† | +0.095 [-0.026, +0.229] | no resolved difference |
|  | POEM-monitor-style | native | 1,793 | 278 | 5.79 | 5.267 | +5.50 [+2.69, +8.75] | +5.173 [+3.634, +6.665] | gate better |
|  |  | cal-regret (a) | 4,707 | 1,470 | 30.62 | 0.914 | +30.33 [+17.35, +42.96] | +0.819 [+0.472, +1.178] | gate better |
|  |  | cal-few (a) | 353 | 16 | 0.33 | 9.378 | +0.04 [-0.06, +0.17] | +9.284 [+6.299, +12.224] | gate better |
|  |  | cal-10% (a) | 742 | 89 | 1.85 | 8.506 | +1.56 [+0.60, +2.98] | +8.411 [+5.666, +11.146] | gate better |
|  | Average confidence | native | 4,165 | 868 | 18.08 | 0.368 | +17.79 [+8.71, +27.77] | +0.274 [+0.087, +0.459] | gate better |
|  |  | cal-regret (a) | 3,616 | 421 | 8.77 | 0.461 | +8.48 [+3.00, +15.08] | +0.366 [-0.040, +1.064] | gate better |
|  |  | cal-few (a) | 2,535 | 14 | 0.29 | 0.993 | +0.00 [-0.06, +0.06] | +0.898 [+0.092, +2.337]† | no resolved difference |
|  |  | cal-10% (a) | 3,686 | 432 | 9.00 | 0.261 | +8.71 [+2.81, +15.90] | +0.166 [-0.041, +0.457] | gate better |
|  | Difference of confidences | native | 2,598 | 3 | 0.06 | 0.883 | -0.23 [-0.65, +0.00] | +0.789 [+0.058, +2.123]† | no resolved difference |
|  |  | cal-regret (a) | 3,640 | 414 | 8.62 | 0.336 | +8.33 [+2.23, +15.62] | +0.241 [-0.069, +0.740] | gate better |
|  |  | cal-few (a) | 2,799 | 20 | 0.42 | 0.686 | +0.12 [-0.08, +0.42] | +0.591 [-0.006, +1.701] | no resolved difference |
|  |  | cal-10% (a) | 3,699 | 434 | 9.04 | 0.209 | +8.75 [+2.35, +16.58] | +0.114 [-0.066, +0.344] | gate better |
|  | ATC, confidence, fitted temperature | native | 3,031 | 79 | 1.65 | 0.560 | +1.35 [+0.12, +3.06]† | +0.466 [-0.065, +1.438] | no resolved difference |
|  |  | cal-regret (a) | 3,697 | 520 | 10.83 | 0.550 | +10.54 [+3.75, +18.42] | +0.455 [-0.027, +1.274] | gate better |
|  |  | cal-few (a) | 2,777 | 16 | 0.33 | 0.736 | +0.04 [-0.44, +0.48] | +0.641 [-0.019, +1.849] | no resolved difference |
|  |  | cal-10% (a) | 3,642 | 418 | 8.71 | 0.314 | +8.42 [+2.10, +15.94] | +0.220 [-0.061, +0.655] | gate better |
|  | ATC, entropy, fitted temperature | native | 3,478 | 254 | 5.29 | 0.157 | +5.00 [+0.90, +10.23]† | +0.062 [-0.101, +0.278] | no resolved difference |
|  |  | cal-regret (a) | 3,703 | 459 | 9.56 | 0.286 | +9.27 [+2.67, +16.98] | +0.191 [-0.058, +0.548] | gate better |
|  |  | cal-few (a) | 2,822 | 14 | 0.29 | 0.614 | +0.00 [-0.67, +0.50] | +0.520 [-0.023, +1.506] | no resolved difference |
|  |  | cal-10% (a) | 3,704 | 435 | 9.06 | 0.188 | +8.77 [+2.08, +16.62] | +0.094 [-0.071, +0.284] | gate better |
|  | COT, fitted temperature | native | 3,453 | 177 | 3.69 | 0.033 | +3.40 [+0.25, +7.12]† | -0.062 [-0.152, +0.013] | no resolved difference |
|  |  | cal-regret (a) | 3,290 | 60 | 1.25 | 0.016 | +0.96 [+0.10, +2.06]† | -0.079 [-0.164, -0.006]† | no resolved difference |
|  |  | cal-few (a) | 3,159 | 19 | 0.40 | 0.037 | +0.10 [-0.04, +0.33] | -0.057 [-0.121, -0.007]† | no resolved difference |
|  |  | cal-10% (a) | 3,734 | 437 | 9.10 | 0.110 | +8.81 [+1.85, +17.29] | +0.015 [-0.101, +0.132] | gate better |
|  | Nuclear norm, temperature 0.4 | native | 4,189 | 891 | 18.56 | 0.369 | +18.27 [+8.50, +29.38] | +0.275 [+0.077, +0.479] | gate better |
|  |  | cal-regret (a) | 3,367 | 151 | 3.15 | 0.048 | +2.85 [+0.35, +6.71]† | -0.047 [-0.118, +0.014] | no resolved difference |
|  |  | cal-few (a) | 2,777 | 90 | 1.88 | 0.384 | +1.58 [-0.12, +4.88] | +0.289 [+0.079, +0.537] | gate better |
|  |  | cal-10% (a) | 3,760 | 463 | 9.65 | 0.130 | +9.35 [+2.52, +17.77] | +0.035 [-0.089, +0.158] | gate better |
|  | AETTA | native | 3,455 | 219 | 4.56 | 0.067 | +4.27 [+0.71, +8.54]† | -0.028 [-0.122, +0.055] | no resolved difference |
|  |  | cal-regret (a) | 3,275 | 110 | 2.29 | 0.059 | +2.00 [+0.19, +4.46]† | -0.035 [-0.120, +0.032] | no resolved difference |
|  |  | cal-few (a) | 3,034 | 15 | 0.31 | 0.090 | +0.02 [-0.60, +0.62] | -0.005 [-0.072, +0.064] | no resolved difference |
|  |  | cal-10% (a) | 3,705 | 425 | 8.85 | 0.125 | +8.56 [+2.33, +16.06] | +0.030 [-0.096, +0.166] | gate better |
| SAR | Gate, D1 |  | 3,060 | 4 | 0.08 | 0.088 |  |  |  |
|  | Point rule |  | 3,357 | 85 | 1.77 | 0.025 | +1.69 [+0.25, +3.40]† | -0.064 [-0.122, -0.015] | other rule better |
|  | TTA/ALine-style (ALine-D formula, our model sets) | native | 1,994 | 33 | 0.69 | 3.547 | +0.60 [+0.10, +1.25]† | +3.458 [+0.936, +6.465] | gate better |
|  |  | cal-regret (a) | 4,684 | 1,449 | 30.19 | 1.232 | +30.10 [+17.62, +42.48] | +1.144 [+0.565, +1.899] | gate better |
|  |  | cal-few (a) | 1,747 | 14 | 0.29 | 4.104 | +0.21 [-0.04, +0.56] | +4.015 [+1.356, +7.217] | gate better |
|  |  | cal-10% (a) | 2,911 | 320 | 6.67 | 2.200 | +6.58 [+3.08, +11.04] | +2.112 [+0.342, +4.266]† | gate better |
|  | MORPHEUS-style, entropy | larger prediction wins (a) | 3,420 | 361 | 7.52 | 0.303 | +7.44 [+1.31, +14.96]† | +0.215 [+0.094, +0.345] | gate better |
|  |  | cal-regret (a) | 3,772 | 580 | 12.08 | 0.308 | +12.00 [+2.90, +22.94] | +0.220 [+0.062, +0.409] | gate better |
|  |  | cal-few (a) | 1,947 | 62 | 1.29 | 2.650 | +1.21 [-0.08, +3.73] | +2.562 [+1.213, +4.122] | gate better |
|  |  | cal-10% (a) | 3,486 | 405 | 8.44 | 0.334 | +8.35 [+1.33, +17.52]† | +0.246 [+0.107, +0.409] | gate better |
|  | MORPHEUS-style, geometry (appendix) | larger prediction wins (a) | 3,176 | 139 | 2.90 | 0.241 | +2.81 [+0.27, +6.69]† | +0.152 [-0.020, +0.412] | no resolved difference |
|  |  | cal-regret (a) | 3,309 | 221 | 4.60 | 0.242 | +4.52 [+0.62, +10.67]† | +0.154 [-0.015, +0.398] | no resolved difference |
|  |  | cal-few (a) | 2,482 | 12 | 0.25 | 0.740 | +0.17 [-0.06, +0.50] | +0.651 [+0.145, +1.242] | gate better |
|  |  | cal-10% (a) | 3,615 | 398 | 8.29 | 0.251 | +8.21 [+2.19, +16.08] | +0.163 [-0.018, +0.395] | gate better |
|  | MORPHEUS-style, geometry (text) | larger prediction wins (a) | 3,267 | 207 | 4.31 | 0.222 | +4.23 [+0.42, +9.58]† | +0.134 [+0.054, +0.222] | gate better |
|  |  | cal-regret (a) | 3,525 | 339 | 7.06 | 0.203 | +6.98 [+1.40, +14.23]† | +0.115 [+0.029, +0.214] | gate better |
|  |  | cal-few (a) | 2,451 | 42 | 0.88 | 0.858 | +0.79 [-0.10, +2.46] | +0.770 [+0.321, +1.279] | gate better |
|  |  | cal-10% (a) | 3,692 | 412 | 8.58 | 0.182 | +8.50 [+2.02, +16.88] | +0.094 [-0.020, +0.224] | gate better |
|  | POEM-monitor-style | native | 1,793 | 220 | 4.58 | 5.184 | +4.50 [+2.29, +7.00] | +5.096 [+3.579, +6.591] | gate better |
|  |  | cal-regret (a) | 4,650 | 1,367 | 28.48 | 0.851 | +28.40 [+16.67, +40.10] | +0.762 [+0.464, +1.073] | gate better |
|  |  | cal-few (a) | 415 | 15 | 0.31 | 9.197 | +0.23 [-0.02, +0.56] | +9.109 [+6.268, +11.929] | gate better |
|  |  | cal-10% (a) | 938 | 140 | 2.92 | 8.390 | +2.83 [+0.92, +5.88]† | +8.302 [+5.627, +10.998] | gate better |
|  | Average confidence | native | 4,125 | 787 | 16.40 | 0.307 | +16.31 [+8.69, +24.54] | +0.219 [+0.084, +0.351] | gate better |
|  |  | cal-regret (a) | 3,721 | 456 | 9.50 | 0.380 | +9.42 [+3.69, +15.98] | +0.291 [-0.030, +0.847] | gate better |
|  |  | cal-few (a) | 2,976 | 16 | 0.33 | 0.560 | +0.25 [+0.02, +0.56]† | +0.471 [-0.033, +1.425] | no resolved difference |
|  |  | cal-10% (a) | 3,725 | 416 | 8.67 | 0.204 | +8.58 [+2.81, +15.29] | +0.115 [-0.048, +0.353] | gate better |
|  | Difference of confidences | native | 2,647 | 0 | 0.00 | 0.950 | -0.08 [-0.17, -0.02] | +0.862 [+0.141, +2.163]† | other rule better |
|  |  | cal-regret (a) | 3,662 | 395 | 8.23 | 0.309 | +8.15 [+3.12, +14.02] | +0.221 [-0.024, +0.631] | gate better |
|  |  | cal-few (a) | 2,930 | 19 | 0.40 | 0.666 | +0.31 [-0.02, +0.77] | +0.578 [+0.030, +1.598]† | no resolved difference |
|  |  | cal-10% (a) | 3,702 | 418 | 8.71 | 0.255 | +8.62 [+3.06, +15.06] | +0.167 [-0.027, +0.470] | gate better |
|  | ATC, confidence, fitted temperature | native | 3,137 | 93 | 1.94 | 0.516 | +1.85 [+0.23, +4.08]† | +0.428 [-0.061, +1.348] | no resolved difference |
|  |  | cal-regret (a) | 3,747 | 522 | 10.88 | 0.553 | +10.79 [+4.75, +17.60] | +0.465 [-0.003, +1.297] | gate better |
|  |  | cal-few (a) | 2,805 | 21 | 0.44 | 0.782 | +0.35 [-0.06, +1.08] | +0.693 [+0.003, +1.964]† | no resolved difference |
|  |  | cal-10% (a) | 3,673 | 404 | 8.42 | 0.296 | +8.33 [+2.98, +14.69] | +0.208 [-0.043, +0.620] | gate better |
|  | ATC, entropy, fitted temperature | native | 3,559 | 272 | 5.67 | 0.155 | +5.58 [+1.06, +11.08]† | +0.066 [-0.083, +0.287] | no resolved difference |
|  |  | cal-regret (a) | 3,692 | 395 | 8.23 | 0.234 | +8.15 [+2.52, +14.77] | +0.146 [-0.053, +0.451] | gate better |
|  |  | cal-few (a) | 2,866 | 18 | 0.38 | 0.618 | +0.29 [-0.06, +0.75] | +0.530 [-0.011, +1.509] | no resolved difference |
|  |  | cal-10% (a) | 3,738 | 415 | 8.65 | 0.162 | +8.56 [+2.54, +15.69] | +0.074 [-0.052, +0.225] | gate better |
|  | COT, fitted temperature | native | 3,505 | 191 | 3.98 | 0.037 | +3.90 [+0.27, +8.25]† | -0.051 [-0.116, +0.007] | no resolved difference |
|  |  | cal-regret (a) | 3,319 | 64 | 1.33 | 0.022 | +1.25 [+0.04, +3.15]† | -0.066 [-0.128, -0.015] | other rule better |
|  |  | cal-few (a) | 3,226 | 17 | 0.35 | 0.026 | +0.27 [-0.04, +0.69] | -0.063 [-0.117, -0.017] | other rule better |
|  |  | cal-10% (a) | 3,768 | 423 | 8.81 | 0.100 | +8.73 [+2.40, +16.23] | +0.012 [-0.078, +0.105] | gate better |
|  | Nuclear norm, temperature 0.4 | native | 4,181 | 831 | 17.31 | 0.302 | +17.23 [+9.02, +26.25] | +0.214 [+0.073, +0.357] | gate better |
|  |  | cal-regret (a) | 3,367 | 113 | 2.35 | 0.043 | +2.27 [+0.25, +4.98]† | -0.046 [-0.092, -0.006]† | no resolved difference |
|  |  | cal-few (a) | 2,892 | 53 | 1.10 | 0.290 | +1.02 [-0.12, +3.23] | +0.201 [+0.043, +0.392] | gate better |
|  |  | cal-10% (a) | 3,791 | 445 | 9.27 | 0.111 | +9.19 [+2.58, +16.85] | +0.023 [-0.067, +0.113] | gate better |
|  | AETTA | native | 3,643 | 331 | 6.90 | 0.082 | +6.81 [+2.02, +12.58] | -0.006 [-0.084, +0.068] | gate better |
|  |  | cal-regret (a) | 3,274 | 85 | 1.77 | 0.050 | +1.69 [+0.10, +3.50]† | -0.039 [-0.100, +0.006] | no resolved difference |
|  |  | cal-few (a) | 3,132 | 20 | 0.42 | 0.065 | +0.33 [+0.00, +0.83] | -0.023 [-0.070, +0.017] | no resolved difference |
|  |  | cal-10% (a) | 3,743 | 414 | 8.62 | 0.107 | +8.54 [+2.90, +15.23] | +0.018 [-0.070, +0.110] | gate better |

### VGG-16 with batch normalization: whole condition groups in the folds (gate D1-group)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D1-group |  | 2,543 | 13 | 0.27 | 0.135 |  |  |  |
|  | Point rule |  | 2,947 | 111 | 2.31 | 0.042 | +2.04 [+0.90, +3.42] | -0.093 [-0.162, -0.026] | trade-off |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (group folds) | 3,960 | 1,238 | 25.79 | 1.573 | +25.52 [+16.56, +34.12] | +1.438 [+0.838, +2.186] | gate better |
|  |  | cal-few (group folds) | 1,527 | 13 | 0.27 | 3.623 | +0.00 [-0.48, +0.48] | +3.488 [+1.153, +6.340] | gate better |
|  |  | cal-10% (group folds) | 2,480 | 256 | 5.33 | 2.208 | +5.06 [+2.60, +8.27] | +2.073 [+0.376, +4.218]† | gate better |
|  |  | ranking cut (group folds) | 2,543 | 285 | 5.94 | 2.125 | +5.67 [+3.02, +9.00] | +1.990 [+0.355, +4.059]† | gate better |
|  | MORPHEUS-style, entropy | cal-regret (group folds) | 2,942 | 262 | 5.46 | 0.261 | +5.19 [+1.35, +11.00]† | +0.126 [+0.014, +0.305]† | no resolved difference |
|  |  | cal-few (group folds) | 1,685 | 16 | 0.33 | 2.089 | +0.06 [-0.17, +0.35] | +1.954 [+1.046, +3.050] | gate better |
|  |  | cal-10% (group folds) | 3,030 | 311 | 6.48 | 0.268 | +6.21 [+1.75, +12.58]† | +0.133 [+0.011, +0.327]† | no resolved difference |
|  |  | ranking cut (group folds) | 2,543 | 110 | 2.29 | 0.418 | +2.02 [+0.08, +5.35]† | +0.283 [+0.104, +0.489] | gate better |
|  | MORPHEUS-style, geometry (appendix) | cal-regret (group folds) | 2,914 | 113 | 2.35 | 0.078 | +2.08 [+1.00, +3.23] | -0.057 [-0.122, +0.006] | gate better |
|  |  | cal-few (group folds) | 2,460 | 14 | 0.29 | 0.231 | +0.02 [-0.29, +0.31] | +0.095 [+0.018, +0.199]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,177 | 302 | 6.29 | 0.128 | +6.02 [+2.67, +10.02] | -0.007 [-0.103, +0.108] | gate better |
|  |  | ranking cut (group folds) | 2,543 | 17 | 0.35 | 0.176 | +0.08 [-0.21, +0.35] | +0.041 [-0.009, +0.107] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | cal-regret (group folds) | 2,913 | 129 | 2.69 | 0.079 | +2.42 [+1.25, +3.71] | -0.056 [-0.115, +0.005] | gate better |
|  |  | cal-few (group folds) | 2,423 | 9 | 0.19 | 0.262 | -0.08 [-0.40, +0.17] | +0.127 [+0.047, +0.221] | gate better |
|  |  | cal-10% (group folds) | 3,206 | 323 | 6.73 | 0.123 | +6.46 [+2.88, +10.62] | -0.012 [-0.110, +0.100] | gate better |
|  |  | ranking cut (group folds) | 2,543 | 18 | 0.38 | 0.164 | +0.10 [-0.15, +0.38] | +0.029 [+0.011, +0.049] | gate better |
|  | POEM-monitor-style | cal-regret (group folds) | 3,566 | 957 | 19.94 | 1.360 | +19.67 [+11.56, +28.98] | +1.225 [+0.919, +1.550] | gate better |
|  |  | cal-few (group folds) | 221 | 11 | 0.23 | 8.461 | -0.04 [-0.27, +0.15] | +8.325 [+5.414, +11.323] | gate better |
|  |  | cal-10% (group folds) | 583 | 66 | 1.38 | 7.410 | +1.10 [+0.52, +1.79] | +7.275 [+4.706, +9.936] | gate better |
|  |  | ranking cut (group folds) | 2,543 | 529 | 11.02 | 2.490 | +10.75 [+6.17, +16.17] | +2.355 [+1.738, +2.983] | gate better |
|  | Average confidence | cal-regret (group folds) | 3,351 | 493 | 10.27 | 0.389 | +10.00 [+5.85, +14.75] | +0.254 [+0.025, +0.559]† | gate better |
|  |  | cal-few (group folds) | 1,195 | 13 | 0.27 | 3.847 | +0.00 [-0.12, +0.10] | +3.712 [+1.667, +6.139] | gate better |
|  |  | cal-10% (group folds) | 3,050 | 308 | 6.42 | 0.457 | +6.15 [+3.79, +8.96] | +0.322 [-0.040, +0.935] | gate better |
|  |  | ranking cut (group folds) | 2,543 | 114 | 2.38 | 0.787 | +2.10 [+1.23, +3.08] | +0.652 [+0.002, +1.886]† | gate better |
|  | Difference of confidences | cal-regret (group folds) | 3,176 | 380 | 7.92 | 0.385 | +7.65 [+3.65, +12.33] | +0.250 [-0.053, +0.732] | gate better |
|  |  | cal-few (group folds) | 2,107 | 13 | 0.27 | 1.291 | +0.00 [-0.12, +0.12] | +1.156 [+0.171, +2.792]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,092 | 316 | 6.58 | 0.375 | +6.31 [+2.52, +10.83] | +0.240 [-0.085, +0.772] | gate better |
|  |  | ranking cut (group folds) | 2,543 | 54 | 1.12 | 0.686 | +0.85 [+0.15, +1.83]† | +0.551 [-0.072, +1.667] | no resolved difference |
|  | ATC, confidence, fitted temperature | cal-regret (group folds) | 3,281 | 443 | 9.23 | 0.379 | +8.96 [+4.71, +13.69] | +0.244 [-0.037, +0.687] | gate better |
|  |  | cal-few (group folds) | 2,335 | 13 | 0.27 | 0.900 | +0.00 [-0.33, +0.35] | +0.764 [-0.010, +2.243] | no resolved difference |
|  |  | cal-10% (group folds) | 3,120 | 314 | 6.54 | 0.353 | +6.27 [+3.17, +9.71] | +0.218 [-0.093, +0.744] | gate better |
|  |  | ranking cut (group folds) | 2,543 | 37 | 0.77 | 0.645 | +0.50 [-0.02, +1.21] | +0.510 [-0.098, +1.673] | no resolved difference |
|  | ATC, entropy, fitted temperature | cal-regret (group folds) | 3,168 | 309 | 6.44 | 0.231 | +6.17 [+3.06, +9.56] | +0.096 [-0.094, +0.374] | gate better |
|  |  | cal-few (group folds) | 2,385 | 12 | 0.25 | 0.745 | -0.02 [-0.33, +0.25] | +0.610 [-0.024, +1.807] | no resolved difference |
|  |  | cal-10% (group folds) | 3,197 | 329 | 6.85 | 0.224 | +6.58 [+3.29, +10.21] | +0.089 [-0.092, +0.344] | gate better |
|  |  | ranking cut (group folds) | 2,543 | 36 | 0.75 | 0.538 | +0.48 [-0.04, +1.06] | +0.403 [-0.092, +1.333] | no resolved difference |
|  | COT, fitted temperature | cal-regret (group folds) | 2,928 | 83 | 1.73 | 0.028 | +1.46 [+0.60, +2.52] | -0.107 [-0.175, -0.042] | trade-off |
|  |  | cal-few (group folds) | 2,673 | 14 | 0.29 | 0.065 | +0.02 [-0.15, +0.21] | -0.070 [-0.110, -0.032] | other rule better |
|  |  | cal-10% (group folds) | 3,247 | 327 | 6.81 | 0.098 | +6.54 [+2.79, +10.96] | -0.037 [-0.138, +0.072] | gate better |
|  |  | ranking cut (group folds) | 2,543 | 0 | 0.00 | 0.116 | -0.27 [-0.63, -0.04]† | -0.019 [-0.046, +0.003] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | cal-regret (group folds) | 2,934 | 150 | 3.12 | 0.085 | +2.85 [+0.92, +5.71] | -0.050 [-0.117, +0.026] | gate better |
|  |  | cal-few (group folds) | 2,338 | 16 | 0.33 | 0.327 | +0.06 [-0.10, +0.27] | +0.192 [+0.040, +0.388]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,240 | 330 | 6.88 | 0.128 | +6.60 [+3.17, +11.12] | -0.007 [-0.117, +0.122] | gate better |
|  |  | ranking cut (group folds) | 2,543 | 24 | 0.50 | 0.173 | +0.23 [-0.08, +0.69] | +0.038 [-0.035, +0.127] | no resolved difference |
|  | AETTA | cal-regret (group folds) | 2,864 | 78 | 1.62 | 0.047 | +1.35 [+0.42, +2.40] | -0.088 [-0.148, -0.035] | trade-off |
|  |  | cal-few (group folds) | 2,643 | 11 | 0.23 | 0.089 | -0.04 [-0.42, +0.27] | -0.047 [-0.096, -0.003]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,220 | 330 | 6.88 | 0.126 | +6.60 [+3.56, +10.02] | -0.009 [-0.099, +0.076] | gate better |
|  |  | ranking cut (group folds) | 2,543 | 1 | 0.02 | 0.130 | -0.25 [-0.62, +0.00] | -0.005 [-0.050, +0.046] | no resolved difference |
| EATA | Gate, D1-group |  | 3,000 | 17 | 0.35 | 0.101 |  |  |  |
|  | Point rule |  | 3,324 | 104 | 2.17 | 0.028 | +1.81 [+0.33, +3.65]† | -0.073 [-0.161, +0.001] | no resolved difference |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (group folds) | 4,738 | 1,460 | 30.42 | 0.872 | +30.06 [+17.25, +42.54] | +0.771 [+0.410, +1.129] | gate better |
|  |  | cal-few (group folds) | 1,767 | 15 | 0.31 | 3.969 | -0.04 [-0.75, +0.50] | +3.869 [+1.178, +7.170] | gate better |
|  |  | cal-10% (group folds) | 2,841 | 290 | 6.04 | 2.284 | +5.69 [+2.23, +9.73] | +2.184 [+0.266, +4.567]† | gate better |
|  |  | ranking cut (group folds) | 3,000 | 363 | 7.56 | 2.097 | +7.21 [+3.10, +11.88] | +1.996 [+0.279, +4.154]† | gate better |
|  | MORPHEUS-style, entropy | cal-regret (group folds) | 3,332 | 274 | 5.71 | 0.187 | +5.35 [+0.88, +11.21]† | +0.086 [+0.009, +0.169]† | no resolved difference |
|  |  | cal-few (group folds) | 1,911 | 14 | 0.29 | 1.985 | -0.06 [-0.17, +0.00] | +1.884 [+1.074, +2.767] | gate better |
|  |  | cal-10% (group folds) | 3,472 | 358 | 7.46 | 0.186 | +7.10 [+1.44, +14.56]† | +0.085 [+0.002, +0.190]† | no resolved difference |
|  |  | ranking cut (group folds) | 3,000 | 108 | 2.25 | 0.271 | +1.90 [+0.12, +5.08]† | +0.171 [+0.046, +0.309] | gate better |
|  | MORPHEUS-style, geometry (appendix) | cal-regret (group folds) | 3,317 | 103 | 2.15 | 0.037 | +1.79 [+0.25, +3.90]† | -0.064 [-0.160, +0.017] | no resolved difference |
|  |  | cal-few (group folds) | 2,912 | 7 | 0.15 | 0.177 | -0.21 [-0.77, +0.15] | +0.077 [+0.015, +0.152]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,649 | 365 | 7.60 | 0.102 | +7.25 [+1.42, +14.35] | +0.002 [-0.122, +0.123] | gate better |
|  |  | ranking cut (group folds) | 3,000 | 14 | 0.29 | 0.114 | -0.06 [-0.42, +0.19] | +0.013 [-0.030, +0.056] | no resolved difference |
|  | MORPHEUS-style, geometry (text) | cal-regret (group folds) | 3,304 | 111 | 2.31 | 0.049 | +1.96 [+0.23, +4.23]† | -0.051 [-0.136, +0.020] | no resolved difference |
|  |  | cal-few (group folds) | 2,912 | 10 | 0.21 | 0.181 | -0.15 [-0.62, +0.15] | +0.081 [+0.022, +0.152] | gate better |
|  |  | cal-10% (group folds) | 3,636 | 352 | 7.33 | 0.093 | +6.98 [+1.06, +14.06]† | -0.008 [-0.125, +0.106] | no resolved difference |
|  |  | ranking cut (group folds) | 3,000 | 12 | 0.25 | 0.116 | -0.10 [-0.50, +0.17] | +0.015 [-0.024, +0.051] | no resolved difference |
|  | POEM-monitor-style | cal-regret (group folds) | 4,549 | 1,330 | 27.71 | 0.862 | +27.35 [+15.85, +38.81] | +0.761 [+0.447, +1.082] | gate better |
|  |  | cal-few (group folds) | 317 | 12 | 0.25 | 9.537 | -0.10 [-0.44, +0.12] | +9.436 [+6.376, +12.445] | gate better |
|  |  | cal-10% (group folds) | 769 | 95 | 1.98 | 8.415 | +1.62 [+0.69, +2.90] | +8.314 [+5.618, +10.991] | gate better |
|  |  | ranking cut (group folds) | 3,000 | 477 | 9.94 | 1.742 | +9.58 [+5.02, +14.62] | +1.641 [+1.212, +2.072] | gate better |
|  | Average confidence | cal-regret (group folds) | 3,652 | 402 | 8.38 | 0.240 | +8.02 [+2.81, +14.31] | +0.140 [-0.054, +0.402] | gate better |
|  |  | cal-few (group folds) | 2,483 | 11 | 0.23 | 1.116 | -0.12 [-0.35, +0.00] | +1.015 [+0.154, +2.556]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,631 | 380 | 7.92 | 0.228 | +7.56 [+2.65, +13.52] | +0.127 [-0.063, +0.384] | gate better |
|  |  | ranking cut (group folds) | 3,000 | 74 | 1.54 | 0.563 | +1.19 [+0.33, +2.21] | +0.462 [-0.056, +1.414] | gate better |
|  | Difference of confidences | cal-regret (group folds) | 3,640 | 375 | 7.81 | 0.182 | +7.46 [+2.02, +14.06] | +0.081 [-0.087, +0.290] | gate better |
|  |  | cal-few (group folds) | 2,744 | 11 | 0.23 | 0.720 | -0.12 [-0.33, +0.02] | +0.620 [+0.010, +1.747]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,637 | 367 | 7.65 | 0.158 | +7.29 [+1.98, +13.81] | +0.058 [-0.093, +0.230] | gate better |
|  |  | ranking cut (group folds) | 3,000 | 43 | 0.90 | 0.503 | +0.54 [+0.08, +1.19]† | +0.403 [-0.081, +1.288] | no resolved difference |
|  | ATC, confidence, fitted temperature | cal-regret (group folds) | 3,677 | 441 | 9.19 | 0.281 | +8.83 [+2.92, +15.90] | +0.180 [-0.060, +0.521] | gate better |
|  |  | cal-few (group folds) | 2,730 | 10 | 0.21 | 0.769 | -0.15 [-0.69, +0.23] | +0.668 [-0.010, +1.906] | no resolved difference |
|  |  | cal-10% (group folds) | 3,577 | 364 | 7.58 | 0.295 | +7.23 [+1.83, +13.69] | +0.195 [-0.081, +0.623] | gate better |
|  |  | ranking cut (group folds) | 3,000 | 74 | 1.54 | 0.583 | +1.19 [+0.02, +2.79]† | +0.483 [-0.067, +1.485] | no resolved difference |
|  | ATC, entropy, fitted temperature | cal-regret (group folds) | 3,637 | 377 | 7.85 | 0.151 | +7.50 [+1.83, +14.23] | +0.050 [-0.091, +0.198] | gate better |
|  |  | cal-few (group folds) | 2,818 | 13 | 0.27 | 0.603 | -0.08 [-0.73, +0.38] | +0.503 [-0.028, +1.460] | no resolved difference |
|  |  | cal-10% (group folds) | 3,625 | 361 | 7.52 | 0.150 | +7.17 [+1.65, +13.85] | +0.050 [-0.098, +0.210] | gate better |
|  |  | ranking cut (group folds) | 3,000 | 47 | 0.98 | 0.437 | +0.62 [-0.08, +1.56] | +0.336 [-0.068, +1.052] | no resolved difference |
|  | COT, fitted temperature | cal-regret (group folds) | 3,289 | 67 | 1.40 | 0.019 | +1.04 [+0.17, +2.12]† | -0.081 [-0.172, -0.005]† | no resolved difference |
|  |  | cal-few (group folds) | 3,098 | 11 | 0.23 | 0.053 | -0.12 [-0.35, +0.00] | -0.047 [-0.108, -0.003]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,671 | 375 | 7.81 | 0.086 | +7.46 [+1.62, +14.75]† | -0.014 [-0.126, +0.090] | no resolved difference |
|  |  | ranking cut (group folds) | 3,000 | 2 | 0.04 | 0.087 | -0.31 [-0.83, +0.00] | -0.013 [-0.053, +0.011] | no resolved difference |
|  | Nuclear norm, temperature 0.4 | cal-regret (group folds) | 3,373 | 151 | 3.15 | 0.046 | +2.79 [+0.33, +6.54]† | -0.055 [-0.137, +0.016] | no resolved difference |
|  |  | cal-few (group folds) | 2,603 | 14 | 0.29 | 0.427 | -0.06 [-0.17, +0.00] | +0.326 [+0.081, +0.622] | gate better |
|  |  | cal-10% (group folds) | 3,666 | 371 | 7.73 | 0.095 | +7.38 [+2.06, +14.10] | -0.006 [-0.119, +0.097] | gate better |
|  |  | ranking cut (group folds) | 3,000 | 59 | 1.23 | 0.147 | +0.88 [-0.15, +2.79] | +0.046 [-0.032, +0.146] | no resolved difference |
|  | AETTA | cal-regret (group folds) | 3,288 | 114 | 2.38 | 0.057 | +2.02 [+0.23, +4.42]† | -0.043 [-0.132, +0.023] | no resolved difference |
|  |  | cal-few (group folds) | 2,996 | 13 | 0.27 | 0.109 | -0.08 [-0.62, +0.35] | +0.009 [-0.070, +0.100] | no resolved difference |
|  |  | cal-10% (group folds) | 3,653 | 379 | 7.90 | 0.112 | +7.54 [+2.19, +13.98] | +0.011 [-0.112, +0.133] | gate better |
|  |  | ranking cut (group folds) | 3,000 | 11 | 0.23 | 0.106 | -0.12 [-0.75, +0.35] | +0.005 [-0.073, +0.093] | no resolved difference |
| SAR | Gate, D1-group |  | 3,064 | 6 | 0.12 | 0.086 |  |  |  |
|  | Point rule |  | 3,365 | 90 | 1.88 | 0.026 | +1.75 [+0.25, +3.54]† | -0.060 [-0.115, -0.015] | other rule better |
|  | TTA/ALine-style (ALine-D formula, our model sets) | cal-regret (group folds) | 4,729 | 1,411 | 29.40 | 0.862 | +29.27 [+17.12, +41.23] | +0.776 [+0.462, +1.087] | gate better |
|  |  | cal-few (group folds) | 1,707 | 12 | 0.25 | 4.195 | +0.12 [-0.10, +0.44] | +4.108 [+1.481, +7.265] | gate better |
|  |  | cal-10% (group folds) | 2,884 | 295 | 6.15 | 2.175 | +6.02 [+2.94, +9.79] | +2.089 [+0.348, +4.198]† | gate better |
|  |  | ranking cut (group folds) | 3,064 | 372 | 7.75 | 1.942 | +7.62 [+3.92, +12.00] | +1.855 [+0.325, +3.724]† | gate better |
|  | MORPHEUS-style, entropy | cal-regret (group folds) | 3,529 | 363 | 7.56 | 0.215 | +7.44 [+1.65, +14.65]† | +0.129 [+0.044, +0.230] | gate better |
|  |  | cal-few (group folds) | 2,075 | 13 | 0.27 | 1.571 | +0.15 [-0.15, +0.65] | +1.484 [+0.868, +2.117] | gate better |
|  |  | cal-10% (group folds) | 3,552 | 374 | 7.79 | 0.211 | +7.67 [+1.56, +15.19]† | +0.125 [+0.036, +0.237] | gate better |
|  |  | ranking cut (group folds) | 3,064 | 114 | 2.38 | 0.281 | +2.25 [+0.25, +5.52]† | +0.195 [+0.076, +0.332] | gate better |
|  | MORPHEUS-style, geometry (appendix) | cal-regret (group folds) | 3,323 | 102 | 2.12 | 0.059 | +2.00 [+0.52, +3.90] | -0.027 [-0.074, +0.012] | gate better |
|  |  | cal-few (group folds) | 2,868 | 10 | 0.21 | 0.257 | +0.08 [-0.02, +0.23] | +0.171 [+0.063, +0.290] | gate better |
|  |  | cal-10% (group folds) | 3,698 | 377 | 7.85 | 0.115 | +7.73 [+2.10, +14.35] | +0.029 [-0.056, +0.120] | gate better |
|  |  | ranking cut (group folds) | 3,064 | 21 | 0.44 | 0.117 | +0.31 [+0.10, +0.54] | +0.030 [-0.015, +0.086] | gate better |
|  | MORPHEUS-style, geometry (text) | cal-regret (group folds) | 3,357 | 129 | 2.69 | 0.070 | +2.56 [+0.54, +5.08]† | -0.017 [-0.054, +0.023] | no resolved difference |
|  |  | cal-few (group folds) | 2,828 | 10 | 0.21 | 0.263 | +0.08 [+0.02, +0.15] | +0.177 [+0.067, +0.302] | gate better |
|  |  | cal-10% (group folds) | 3,704 | 373 | 7.77 | 0.112 | +7.65 [+1.98, +14.48] | +0.026 [-0.060, +0.122] | gate better |
|  |  | ranking cut (group folds) | 3,064 | 30 | 0.62 | 0.133 | +0.50 [+0.17, +0.88] | +0.047 [+0.015, +0.083] | gate better |
|  | POEM-monitor-style | cal-regret (group folds) | 4,535 | 1,259 | 26.23 | 0.791 | +26.10 [+15.38, +36.79] | +0.705 [+0.412, +1.009] | gate better |
|  |  | cal-few (group folds) | 379 | 10 | 0.21 | 9.346 | +0.08 [-0.06, +0.27] | +9.259 [+6.354, +12.147] | gate better |
|  |  | cal-10% (group folds) | 1,105 | 128 | 2.67 | 7.554 | +2.54 [+1.23, +4.06] | +7.468 [+5.073, +9.888] | gate better |
|  |  | ranking cut (group folds) | 3,064 | 446 | 9.29 | 1.585 | +9.17 [+5.12, +13.54] | +1.499 [+1.102, +1.913] | gate better |
|  | Average confidence | cal-regret (group folds) | 3,699 | 390 | 8.12 | 0.183 | +8.00 [+2.94, +13.94] | +0.096 [-0.045, +0.299] | gate better |
|  |  | cal-few (group folds) | 2,915 | 12 | 0.25 | 0.615 | +0.12 [+0.00, +0.29] | +0.529 [-0.020, +1.552] | no resolved difference |
|  |  | cal-10% (group folds) | 3,684 | 377 | 7.85 | 0.183 | +7.73 [+2.56, +13.81] | +0.097 [-0.054, +0.319] | gate better |
|  |  | ranking cut (group folds) | 3,064 | 29 | 0.60 | 0.478 | +0.48 [+0.04, +1.06]† | +0.392 [-0.056, +1.240] | no resolved difference |
|  | Difference of confidences | cal-regret (group folds) | 3,658 | 379 | 7.90 | 0.246 | +7.77 [+3.17, +13.19] | +0.159 [-0.024, +0.447] | gate better |
|  |  | cal-few (group folds) | 2,862 | 11 | 0.23 | 0.716 | +0.10 [-0.06, +0.31] | +0.630 [+0.052, +1.698]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,665 | 379 | 7.90 | 0.233 | +7.77 [+2.88, +13.58] | +0.146 [-0.035, +0.427] | gate better |
|  |  | ranking cut (group folds) | 3,064 | 43 | 0.90 | 0.544 | +0.77 [+0.06, +1.65]† | +0.458 [-0.022, +1.356] | no resolved difference |
|  | ATC, confidence, fitted temperature | cal-regret (group folds) | 3,716 | 435 | 9.06 | 0.269 | +8.94 [+3.65, +15.02] | +0.183 [-0.023, +0.506] | gate better |
|  |  | cal-few (group folds) | 2,763 | 11 | 0.23 | 0.791 | +0.10 [-0.12, +0.42] | +0.705 [+0.008, +1.951]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,638 | 372 | 7.75 | 0.272 | +7.62 [+2.77, +13.38] | +0.186 [-0.043, +0.559] | gate better |
|  |  | ranking cut (group folds) | 3,064 | 68 | 1.42 | 0.575 | +1.29 [+0.10, +3.08]† | +0.488 [-0.051, +1.502] | no resolved difference |
|  | ATC, entropy, fitted temperature | cal-regret (group folds) | 3,640 | 333 | 6.94 | 0.149 | +6.81 [+1.83, +12.83] | +0.062 [-0.066, +0.231] | gate better |
|  |  | cal-few (group folds) | 2,835 | 15 | 0.31 | 0.648 | +0.19 [-0.06, +0.52] | +0.561 [-0.006, +1.575] | no resolved difference |
|  |  | cal-10% (group folds) | 3,708 | 390 | 8.12 | 0.151 | +8.00 [+2.48, +14.52] | +0.065 [-0.052, +0.205] | gate better |
|  |  | ranking cut (group folds) | 3,064 | 62 | 1.29 | 0.440 | +1.17 [+0.04, +2.88]† | +0.353 [-0.043, +1.076] | no resolved difference |
|  | COT, fitted temperature | cal-regret (group folds) | 3,315 | 56 | 1.17 | 0.021 | +1.04 [+0.06, +2.31]† | -0.065 [-0.122, -0.018] | other rule better |
|  |  | cal-few (group folds) | 3,189 | 11 | 0.23 | 0.034 | +0.10 [-0.06, +0.31] | -0.053 [-0.096, -0.016] | other rule better |
|  |  | cal-10% (group folds) | 3,728 | 384 | 8.00 | 0.085 | +7.88 [+2.04, +14.73] | -0.001 [-0.081, +0.078] | gate better |
|  |  | ranking cut (group folds) | 3,064 | 0 | 0.00 | 0.081 | -0.12 [-0.23, -0.04] | -0.006 [-0.030, +0.016] | other rule better |
|  | Nuclear norm, temperature 0.4 | cal-regret (group folds) | 3,372 | 108 | 2.25 | 0.038 | +2.12 [+0.25, +4.79]† | -0.049 [-0.098, -0.008]† | no resolved difference |
|  |  | cal-few (group folds) | 2,806 | 14 | 0.29 | 0.290 | +0.17 [-0.15, +0.71] | +0.203 [+0.039, +0.400]† | no resolved difference |
|  |  | cal-10% (group folds) | 3,732 | 387 | 8.06 | 0.093 | +7.94 [+2.33, +14.46] | +0.006 [-0.072, +0.082] | gate better |
|  |  | ranking cut (group folds) | 3,064 | 46 | 0.96 | 0.140 | +0.83 [-0.15, +2.71] | +0.054 [-0.031, +0.170] | no resolved difference |
|  | AETTA | cal-regret (group folds) | 3,271 | 77 | 1.60 | 0.046 | +1.48 [+0.27, +3.04]† | -0.041 [-0.099, +0.002] | no resolved difference |
|  |  | cal-few (group folds) | 3,071 | 9 | 0.19 | 0.094 | +0.06 [-0.15, +0.31] | +0.008 [-0.056, +0.095] | no resolved difference |
|  |  | cal-10% (group folds) | 3,702 | 383 | 7.98 | 0.099 | +7.85 [+2.77, +13.96] | +0.013 [-0.068, +0.093] | gate better |
|  |  | ranking cut (group folds) | 3,064 | 10 | 0.21 | 0.095 | +0.08 [-0.08, +0.27] | +0.009 [-0.054, +0.094] | no resolved difference |

### VGG-16 with batch normalization: other forms, unseen type (gate D3)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. Inside one set (H33), ALine-S only compares clean accuracy. With separate lines for adapted and frozen models it also uses agreement on the shifted images.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D3 |  | 2,137 | 0 | 0.00 | 0.548 |  |  |  |
|  | Point rule |  | 2,976 | 161 | 3.35 | 0.066 | +3.35 [+1.04, +6.60] | -0.481 [-0.828, -0.164] | trade-off |
|  | TTA/ALine-style, set H33 | native | 3,970 | 1,047 | 21.81 | 0.701 | +21.81 [+11.04, +33.69] | +0.154 [-0.419, +0.715] | gate better |
|  |  | cal-regret (a) | 2,875 | 121 | 2.52 | 0.081 | +2.52 [+0.73, +4.69] | -0.467 [-0.803, -0.168] | trade-off |
|  |  | cal-few (a) | 2,510 | 18 | 0.38 | 0.208 | +0.38 [+0.00, +0.85] | -0.340 [-0.657, -0.072] | other rule better |
|  |  | cal-10% (a) | 3,255 | 371 | 7.73 | 0.179 | +7.73 [+2.75, +13.92] | -0.369 [-0.766, +0.014] | gate better |
|  |  | ranking cut (a) | 2,137 | 0 | 0.00 | 0.517 | +0.00 [+0.00, +0.00] | -0.031 [-0.173, +0.066] | no resolved difference |
|  | TTA/ALine-style, set H97 | native | 4,255 | 1,332 | 27.75 | 1.045 | +27.75 [+14.81, +41.98] | +0.498 [-0.228, +1.230] | gate better |
|  |  | cal-regret (a) | 2,886 | 149 | 3.10 | 0.112 | +3.10 [+0.77, +6.19]† | -0.435 [-0.766, -0.143] | other rule better |
|  |  | cal-few (a) | 2,496 | 17 | 0.35 | 0.215 | +0.35 [+0.00, +0.81] | -0.333 [-0.644, -0.068] | other rule better |
|  |  | cal-10% (a) | 3,248 | 371 | 7.73 | 0.187 | +7.73 [+2.77, +13.94] | -0.360 [-0.759, +0.031] | gate better |
|  |  | ranking cut (a) | 2,137 | 0 | 0.00 | 0.646 | +0.00 [+0.00, +0.00] | +0.098 [-0.168, +0.458] | no resolved difference |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | native | 1,358 | 1 | 0.02 | 3.895 | +0.02 [+0.00, +0.06] | +3.347 [+0.954, +6.275] | gate better |
|  |  | cal-regret (a) | 3,957 | 1,304 | 27.17 | 1.900 | +27.17 [+17.62, +36.44] | +1.352 [+0.275, +2.803]† | gate better |
|  |  | cal-few (a) | 1,699 | 21 | 0.44 | 3.182 | +0.44 [+0.04, +1.10]† | +2.634 [+0.419, +5.384]† | no resolved difference |
|  |  | cal-10% (a) | 2,519 | 268 | 5.58 | 2.092 | +5.58 [+2.81, +9.04] | +1.544 [-0.086, +3.663] | gate better |
|  |  | ranking cut (a) | 2,137 | 98 | 2.04 | 2.466 | +2.04 [+0.75, +3.96] | +1.919 [+0.023, +4.358]† | gate better |
|  | clean-stream variant (ours) | native | 1,568 | 19 | 0.40 | 3.536 | +0.40 [+0.06, +0.98]† | +2.988 [+0.755, +5.736] | gate better |
|  |  | cal-regret (a) | 3,985 | 1,312 | 27.33 | 1.847 | +27.33 [+17.21, +37.29] | +1.300 [+0.329, +2.478] | gate better |
|  |  | cal-few (a) | 1,466 | 19 | 0.40 | 3.800 | +0.40 [+0.02, +1.08]† | +3.252 [+0.951, +6.055] | gate better |
|  |  | cal-10% (a) | 2,410 | 259 | 5.40 | 2.286 | +5.40 [+2.65, +8.62] | +1.738 [+0.121, +3.792]† | gate better |
|  |  | ranking cut (a) | 2,137 | 138 | 2.88 | 2.568 | +2.88 [+1.33, +4.94] | +2.020 [+0.216, +4.303]† | gate better |
|  | ALine-S-style, two lines (H32 and V) | native | 1,321 | 0 | 0.00 | 3.988 | +0.00 [+0.00, +0.00] | +3.441 [+0.933, +6.490] | gate better |
|  |  | cal-regret (a) | 4,457 | 1,870 | 38.96 | 3.087 | +38.96 [+24.42, +53.50] | +2.540 [+1.213, +3.997] | gate better |
|  |  | cal-few (a) | 1,744 | 16 | 0.33 | 3.293 | +0.33 [+0.02, +0.88]† | +2.745 [+0.224, +5.812]† | no resolved difference |
|  |  | cal-10% (a) | 2,455 | 261 | 5.44 | 2.578 | +5.44 [+2.67, +8.60] | +2.030 [-0.140, +4.638] | gate better |
|  |  | ranking cut (a) | 2,137 | 105 | 2.19 | 2.819 | +2.19 [+0.90, +3.81] | +2.271 [-0.060, +5.060] | gate better |
|  | ALine-S-style, one set H33 (compares clean accuracy) | native | 0 | 0 | 0.00 | 9.422 | +0.00 [+0.00, +0.00] | +8.875 [+5.563, +12.352] | gate better |
|  |  | cal-regret (a) | 4,760 | 1,871 | 38.98 | 1.916 | +38.98 [+24.40, +53.46] | +1.368 [+0.415, +2.266] | gate better |
|  |  | cal-few (a) | 24 | 16 | 0.33 | 9.400 | +0.33 [+0.08, +0.60] | +8.853 [+5.567, +12.302] | gate better |
|  |  | cal-10% (a) | 0 | 0 | 0.00 | 9.422 | +0.00 [+0.00, +0.00] | +8.875 [+5.563, +12.352] | gate better |
|  |  | ranking cut (a) | 2,137 | 735 | 15.31 | 5.171 | +15.31 [+8.98, +21.27] | +4.624 [+2.965, +6.350] | gate better |
|  | ATC, confidence | native | 2,711 | 89 | 1.85 | 0.524 | +1.85 [+0.81, +3.12] | -0.023 [-0.786, +1.120] | gate better |
|  |  | cal-regret (a) | 3,255 | 491 | 10.23 | 0.664 | +10.23 [+5.33, +15.69] | +0.117 [-0.661, +1.250] | gate better |
|  |  | cal-few (a) | 2,318 | 16 | 0.33 | 0.970 | +0.33 [+0.06, +0.75]† | +0.423 [-0.632, +2.193] | no resolved difference |
|  |  | cal-10% (a) | 3,165 | 354 | 7.38 | 0.366 | +7.38 [+3.56, +11.75] | -0.182 [-0.728, +0.485] | gate better |
|  |  | ranking cut (a) | 2,137 | 2 | 0.04 | 1.197 | +0.04 [+0.00, +0.10] | +0.650 [-0.494, +2.616] | no resolved difference |
|  | ATC, entropy | native | 2,865 | 137 | 2.85 | 0.359 | +2.85 [+1.33, +4.62] | -0.188 [-0.792, +0.623] | gate better |
|  |  | cal-regret (a) | 3,209 | 415 | 8.65 | 0.505 | +8.65 [+3.73, +14.54] | -0.042 [-0.710, +0.863] | gate better |
|  |  | cal-few (a) | 2,353 | 13 | 0.27 | 0.768 | +0.27 [+0.04, +0.58]† | +0.221 [-0.667, +1.654] | no resolved difference |
|  |  | cal-10% (a) | 3,209 | 361 | 7.52 | 0.297 | +7.52 [+3.27, +12.58] | -0.251 [-0.738, +0.280] | gate better |
|  |  | ranking cut (a) | 2,137 | 2 | 0.04 | 1.115 | +0.04 [+0.00, +0.10] | +0.567 [-0.474, +2.348] | no resolved difference |
|  | COT | native | 3,748 | 825 | 17.19 | 0.448 | +17.19 [+9.00, +26.60] | -0.100 [-0.566, +0.351] | gate better |
|  |  | cal-regret (a) | 2,972 | 163 | 3.40 | 0.078 | +3.40 [+0.96, +7.04]† | -0.469 [-0.823, -0.146] | other rule better |
|  |  | cal-few (a) | 2,353 | 14 | 0.29 | 0.299 | +0.29 [+0.00, +0.83] | -0.249 [-0.470, -0.070] | other rule better |
|  |  | cal-10% (a) | 3,275 | 361 | 7.52 | 0.138 | +7.52 [+3.48, +12.69] | -0.410 [-0.790, -0.055]† | gate better |
|  |  | ranking cut (a) | 2,137 | 6 | 0.12 | 0.518 | +0.12 [+0.00, +0.35] | -0.029 [-0.193, +0.129] | no resolved difference |
|  | Nuclear norm | native | 3,861 | 938 | 19.54 | 0.553 | +19.54 [+10.54, +29.58] | +0.005 [-0.485, +0.480] | gate better |
|  |  | cal-regret (a) | 2,868 | 130 | 2.71 | 0.098 | +2.71 [+1.10, +4.81] | -0.450 [-0.798, -0.137] | trade-off |
|  |  | cal-few (a) | 2,291 | 14 | 0.29 | 0.370 | +0.29 [+0.00, +0.83] | -0.177 [-0.338, -0.046] | other rule better |
|  |  | cal-10% (a) | 3,266 | 362 | 7.54 | 0.168 | +7.54 [+3.85, +12.71] | -0.380 [-0.768, -0.015]† | gate better |
|  |  | ranking cut (a) | 2,137 | 11 | 0.23 | 0.538 | +0.23 [+0.00, +0.65] | -0.009 [-0.182, +0.157] | no resolved difference |
|  | Average confidence, fitted temperature | native | 2,456 | 16 | 0.33 | 0.714 | +0.33 [+0.04, +0.75]† | +0.166 [-0.737, +1.584] | no resolved difference |
|  |  | cal-regret (a) | 3,135 | 362 | 7.54 | 0.541 | +7.54 [+3.69, +11.94] | -0.007 [-0.740, +1.059] | gate better |
|  |  | cal-few (a) | 2,455 | 20 | 0.42 | 0.733 | +0.42 [+0.04, +1.00]† | +0.186 [-0.728, +1.626] | no resolved difference |
|  |  | cal-10% (a) | 3,192 | 360 | 7.50 | 0.348 | +7.50 [+3.38, +12.25] | -0.200 [-0.746, +0.460] | gate better |
|  |  | ranking cut (a) | 2,137 | 0 | 0.00 | 1.192 | +0.00 [+0.00, +0.00] | +0.644 [-0.487, +2.484] | no resolved difference |
|  | Difference of confidences, fitted temperature | native | 2,331 | 5 | 0.10 | 0.895 | +0.10 [+0.00, +0.29] | +0.348 [-0.638, +1.911] | no resolved difference |
|  |  | cal-regret (a) | 3,158 | 382 | 7.96 | 0.534 | +7.96 [+3.98, +12.50] | -0.014 [-0.727, +0.997] | gate better |
|  |  | cal-few (a) | 2,429 | 20 | 0.42 | 0.805 | +0.42 [+0.02, +1.04]† | +0.258 [-0.690, +1.754] | no resolved difference |
|  |  | cal-10% (a) | 3,167 | 351 | 7.31 | 0.374 | +7.31 [+3.21, +12.04] | -0.173 [-0.743, +0.538] | gate better |
|  |  | ranking cut (a) | 2,137 | 1 | 0.02 | 1.182 | +0.02 [+0.00, +0.06] | +0.635 [-0.470, +2.434] | no resolved difference |
|  | Nuclear norm, fitted temperature | native | 2,825 | 43 | 0.90 | 0.034 | +0.90 [+0.35, +1.56] | -0.513 [-0.855, -0.207] | trade-off |
|  |  | cal-regret (a) | 2,921 | 82 | 1.71 | 0.027 | +1.71 [+0.67, +3.00] | -0.521 [-0.867, -0.209] | trade-off |
|  |  | cal-few (a) | 2,706 | 16 | 0.33 | 0.057 | +0.33 [+0.02, +0.75]† | -0.491 [-0.824, -0.195] | other rule better |
|  |  | cal-10% (a) | 3,289 | 374 | 7.79 | 0.124 | +7.79 [+3.10, +13.25] | -0.423 [-0.797, -0.078] | trade-off |
|  |  | ranking cut (a) | 2,137 | 0 | 0.00 | 0.502 | +0.00 [+0.00, +0.00] | -0.046 [-0.218, +0.113] | no resolved difference |
| EATA | Gate, D3 |  | 2,352 | 0 | 0.00 | 0.688 |  |  |  |
|  | Point rule |  | 3,385 | 174 | 3.62 | 0.051 | +3.62 [+0.23, +8.44]† | -0.636 [-1.152, -0.199] | other rule better |
|  | TTA/ALine-style, set H33 | native | 4,428 | 1,130 | 23.54 | 0.533 | +23.54 [+11.56, +36.48] | -0.155 [-0.802, +0.430] | gate better |
|  |  | cal-regret (a) | 3,677 | 431 | 8.98 | 0.358 | +8.98 [+2.31, +17.04] | -0.330 [-0.992, +0.389] | gate better |
|  |  | cal-few (a) | 2,520 | 59 | 1.23 | 2.407 | +1.23 [+0.00, +3.56] | +1.720 [+0.003, +3.784]† | no resolved difference |
|  |  | cal-10% (a) | 3,705 | 439 | 9.15 | 0.242 | +9.15 [+2.27, +17.54] | -0.446 [-1.014, +0.080] | gate better |
|  |  | ranking cut (a) | 2,352 | 8 | 0.17 | 2.780 | +0.17 [+0.00, +0.42] | +2.092 [+0.209, +4.349]† | no resolved difference |
|  | TTA/ALine-style, set H97 | native | 4,475 | 1,177 | 24.52 | 0.570 | +24.52 [+12.50, +37.44] | -0.118 [-0.769, +0.470] | gate better |
|  |  | cal-regret (a) | 3,394 | 249 | 5.19 | 0.107 | +5.19 [+0.19, +12.62]† | -0.581 [-1.121, -0.124] | other rule better |
|  |  | cal-few (a) | 2,976 | 57 | 1.19 | 0.152 | +1.19 [+0.00, +3.48] | -0.536 [-1.049, -0.113] | other rule better |
|  |  | cal-10% (a) | 3,721 | 430 | 8.96 | 0.125 | +8.96 [+2.06, +17.48] | -0.563 [-1.089, -0.115] | trade-off |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 0.700 | +0.00 [+0.00, +0.00] | +0.012 [-0.122, +0.178] | no resolved difference |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | native | 1,987 | 33 | 0.69 | 3.460 | +0.69 [+0.10, +1.56]† | +2.772 [+0.210, +5.975]† | no resolved difference |
|  |  | cal-regret (a) | 4,656 | 1,486 | 30.96 | 1.309 | +30.96 [+17.96, +44.00] | +0.621 [-0.405, +1.829] | gate better |
|  |  | cal-few (a) | 1,791 | 18 | 0.38 | 3.887 | +0.38 [+0.04, +0.85]† | +3.199 [+0.518, +6.502]† | no resolved difference |
|  |  | cal-10% (a) | 2,900 | 325 | 6.77 | 2.194 | +6.77 [+2.96, +11.21] | +1.506 [-0.231, +3.840] | gate better |
|  |  | ranking cut (a) | 2,352 | 104 | 2.17 | 2.818 | +2.17 [+0.67, +4.21] | +2.130 [-0.073, +5.047] | gate better |
|  | clean-stream variant (ours) | native | 2,608 | 247 | 5.15 | 2.454 | +5.15 [+2.71, +7.75] | +1.766 [+0.144, +3.881]† | gate better |
|  |  | cal-regret (a) | 4,799 | 1,502 | 31.29 | 0.828 | +31.29 [+18.12, +44.46] | +0.141 [-0.584, +0.803] | gate better |
|  |  | cal-few (a) | 1,571 | 17 | 0.35 | 4.448 | +0.35 [+0.08, +0.73]† | +3.760 [+1.419, +6.684] | gate better |
|  |  | cal-10% (a) | 2,665 | 288 | 6.00 | 2.455 | +6.00 [+3.12, +9.08] | +1.768 [+0.141, +3.886]† | gate better |
|  |  | ranking cut (a) | 2,352 | 156 | 3.25 | 2.801 | +3.25 [+1.67, +4.96] | +2.113 [+0.284, +4.458]† | gate better |
|  | ALine-S-style, two lines (H32 and V) | native | 1,921 | 8 | 0.17 | 3.617 | +0.17 [+0.00, +0.46] | +2.930 [+0.091, +6.404]† | no resolved difference |
|  |  | cal-regret (a) | 4,799 | 1,502 | 31.29 | 0.828 | +31.29 [+18.12, +44.46] | +0.141 [-0.584, +0.803] | gate better |
|  |  | cal-few (a) | 1,986 | 23 | 0.48 | 3.553 | +0.48 [+0.00, +1.27] | +2.866 [+0.004, +6.348]† | no resolved difference |
|  |  | cal-10% (a) | 2,857 | 323 | 6.73 | 2.804 | +6.73 [+2.56, +11.54] | +2.116 [-0.230, +4.968] | gate better |
|  |  | ranking cut (a) | 2,352 | 89 | 1.85 | 3.181 | +1.85 [+0.52, +3.52] | +2.493 [-0.198, +5.786] | gate better |
|  | ALine-S-style, one set H33 (compares clean accuracy) | native | 0 | 0 | 0.00 | 11.003 | +0.00 [+0.00, +0.00] | +10.316 [+6.604, +14.043] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,502 | 31.29 | 0.824 | +31.29 [+18.12, +44.46] | +0.136 [-0.598, +0.802] | gate better |
|  |  | cal-few (a) | 16 | 16 | 0.33 | 11.013 | +0.33 [+0.06, +0.73]† | +10.325 [+6.613, +14.050] | gate better |
|  |  | cal-10% (a) | 0 | 0 | 0.00 | 11.003 | +0.00 [+0.00, +0.00] | +10.316 [+6.604, +14.043] | gate better |
|  |  | ranking cut (a) | 2,352 | 1,388 | 28.92 | 10.237 | +28.92 [+16.46, +40.71] | +9.549 [+6.041, +13.307] | gate better |
|  | ATC, confidence | native | 3,102 | 81 | 1.69 | 0.475 | +1.69 [+0.31, +3.38]† | -0.213 [-1.040, +0.873] | no resolved difference |
|  |  | cal-regret (a) | 3,695 | 493 | 10.27 | 0.468 | +10.27 [+3.56, +18.00] | -0.219 [-0.969, +0.658] | gate better |
|  |  | cal-few (a) | 2,815 | 17 | 0.35 | 0.727 | +0.35 [+0.04, +0.79]† | +0.039 [-0.950, +1.483] | no resolved difference |
|  |  | cal-10% (a) | 3,672 | 431 | 8.98 | 0.270 | +8.98 [+2.52, +16.65] | -0.417 [-1.020, +0.156] | gate better |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 1.357 | +0.00 [+0.00, +0.00] | +0.669 [-0.590, +2.752] | no resolved difference |
|  | ATC, entropy | native | 3,305 | 180 | 3.75 | 0.299 | +3.75 [+0.71, +7.33] | -0.389 [-1.049, +0.329] | gate better |
|  |  | cal-regret (a) | 3,667 | 436 | 9.08 | 0.329 | +9.08 [+2.62, +16.77] | -0.358 [-1.007, +0.324] | gate better |
|  |  | cal-few (a) | 2,833 | 17 | 0.35 | 0.624 | +0.35 [+0.04, +0.83]† | -0.063 [-0.959, +1.181] | no resolved difference |
|  |  | cal-10% (a) | 3,680 | 433 | 9.02 | 0.241 | +9.02 [+2.25, +17.02] | -0.446 [-1.027, +0.089] | gate better |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 1.229 | +0.00 [+0.00, +0.00] | +0.542 [-0.556, +2.310] | no resolved difference |
|  | COT | native | 4,267 | 969 | 20.19 | 0.413 | +20.19 [+9.29, +32.52] | -0.275 [-0.885, +0.259] | gate better |
|  |  | cal-regret (a) | 3,366 | 141 | 2.94 | 0.041 | +2.94 [+0.35, +7.06]† | -0.647 [-1.157, -0.213] | other rule better |
|  |  | cal-few (a) | 2,958 | 82 | 1.71 | 0.195 | +1.71 [+0.00, +5.12] | -0.493 [-0.998, -0.089]† | no resolved difference |
|  |  | cal-10% (a) | 3,743 | 447 | 9.31 | 0.117 | +9.31 [+2.29, +18.21] | -0.571 [-1.095, -0.127] | trade-off |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 0.679 | +0.00 [+0.00, +0.00] | -0.009 [-0.086, +0.052] | no resolved difference |
|  | Nuclear norm | native | 4,262 | 964 | 20.08 | 0.416 | +20.08 [+9.67, +31.73] | -0.272 [-0.876, +0.252] | gate better |
|  |  | cal-regret (a) | 3,330 | 130 | 2.71 | 0.048 | +2.71 [+0.38, +6.44]† | -0.639 [-1.149, -0.207] | other rule better |
|  |  | cal-few (a) | 2,817 | 31 | 0.65 | 0.241 | +0.65 [+0.00, +1.94] | -0.447 [-0.925, -0.066]† | no resolved difference |
|  |  | cal-10% (a) | 3,736 | 439 | 9.15 | 0.117 | +9.15 [+2.52, +17.60] | -0.571 [-1.093, -0.129] | trade-off |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 0.680 | +0.00 [+0.00, +0.00] | -0.007 [-0.108, +0.081] | no resolved difference |
|  | Average confidence, fitted temperature | native | 2,855 | 7 | 0.15 | 0.667 | +0.15 [+0.04, +0.29] | -0.020 [-0.996, +1.385] | gate better |
|  |  | cal-regret (a) | 3,597 | 421 | 8.77 | 0.535 | +8.77 [+2.15, +16.67] | -0.153 [-1.007, +0.963] | gate better |
|  |  | cal-few (a) | 2,914 | 16 | 0.33 | 0.634 | +0.33 [+0.06, +0.69]† | -0.053 [-1.020, +1.330] | no resolved difference |
|  |  | cal-10% (a) | 3,683 | 430 | 8.96 | 0.262 | +8.96 [+1.98, +17.29] | -0.426 [-1.030, +0.157] | gate better |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 1.323 | +0.00 [+0.00, +0.00] | +0.635 [-0.604, +2.660] | no resolved difference |
|  | Difference of confidences, fitted temperature | native | 2,808 | 4 | 0.08 | 0.695 | +0.08 [+0.00, +0.19] | +0.007 [-0.974, +1.425] | no resolved difference |
|  |  | cal-regret (a) | 3,599 | 415 | 8.65 | 0.496 | +8.65 [+2.52, +15.98] | -0.192 [-1.009, +0.846] | gate better |
|  |  | cal-few (a) | 2,897 | 16 | 0.33 | 0.638 | +0.33 [+0.04, +0.71]† | -0.050 [-1.011, +1.325] | no resolved difference |
|  |  | cal-10% (a) | 3,675 | 421 | 8.77 | 0.240 | +8.77 [+1.94, +16.92] | -0.447 [-1.036, +0.108] | gate better |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 1.320 | +0.00 [+0.00, +0.00] | +0.632 [-0.611, +2.653] | no resolved difference |
|  | Nuclear norm, fitted temperature | native | 3,291 | 67 | 1.40 | 0.019 | +1.40 [+0.17, +2.94]† | -0.668 [-1.175, -0.235] | other rule better |
|  |  | cal-regret (a) | 3,270 | 64 | 1.33 | 0.024 | +1.33 [+0.17, +2.90]† | -0.664 [-1.170, -0.231] | other rule better |
|  |  | cal-few (a) | 3,154 | 18 | 0.38 | 0.037 | +0.38 [+0.04, +0.96]† | -0.651 [-1.152, -0.228] | other rule better |
|  |  | cal-10% (a) | 3,738 | 440 | 9.17 | 0.112 | +9.17 [+2.02, +17.79] | -0.575 [-1.096, -0.136] | trade-off |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 0.680 | +0.00 [+0.00, +0.00] | -0.008 [-0.120, +0.095] | no resolved difference |
| SAR | Gate, D3 |  | 2,435 | 1 | 0.02 | 0.639 |  |  |  |
|  | Point rule |  | 3,402 | 120 | 2.50 | 0.037 | +2.48 [+0.25, +5.29]† | -0.602 [-1.082, -0.200] | other rule better |
|  | TTA/ALine-style, set H33 | native | 4,550 | 1,199 | 24.98 | 0.583 | +24.96 [+14.08, +36.33] | -0.057 [-0.676, +0.507] | gate better |
|  |  | cal-regret (a) | 3,535 | 242 | 5.04 | 0.092 | +5.02 [+0.88, +11.17]† | -0.547 [-1.049, -0.116] | other rule better |
|  |  | cal-few (a) | 2,773 | 28 | 0.58 | 0.692 | +0.56 [+0.02, +1.46]† | +0.053 [-0.549, +0.745] | no resolved difference |
|  |  | cal-10% (a) | 3,771 | 436 | 9.08 | 0.145 | +9.06 [+2.62, +16.62] | -0.494 [-1.007, -0.058]† | gate better |
|  |  | ranking cut (a) | 2,435 | 5 | 0.10 | 1.384 | +0.08 [+0.02, +0.15] | +0.745 [-0.100, +1.954] | gate better |
|  | TTA/ALine-style, set H97 | native | 4,547 | 1,196 | 24.92 | 0.569 | +24.90 [+13.92, +36.29] | -0.070 [-0.681, +0.486] | gate better |
|  |  | cal-regret (a) | 3,412 | 191 | 3.98 | 0.086 | +3.96 [+0.25, +10.02]† | -0.553 [-1.053, -0.139] | other rule better |
|  |  | cal-few (a) | 3,002 | 64 | 1.33 | 0.174 | +1.31 [+0.02, +3.77]† | -0.465 [-0.947, -0.089]† | no resolved difference |
|  |  | cal-10% (a) | 3,792 | 446 | 9.29 | 0.132 | +9.27 [+2.50, +17.40] | -0.507 [-1.019, -0.073]† | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 0.674 | -0.02 [-0.06, +0.00] | +0.035 [-0.052, +0.158] | no resolved difference |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | native | 1,988 | 27 | 0.56 | 3.514 | +0.54 [+0.12, +1.10]† | +2.875 [+0.402, +5.997]† | no resolved difference |
|  |  | cal-regret (a) | 4,754 | 1,448 | 30.17 | 0.946 | +30.15 [+17.67, +42.52] | +0.307 [-0.387, +0.928] | gate better |
|  |  | cal-few (a) | 1,791 | 14 | 0.29 | 3.943 | +0.27 [+0.02, +0.65]† | +3.304 [+0.738, +6.505]† | no resolved difference |
|  |  | cal-10% (a) | 2,937 | 315 | 6.56 | 2.047 | +6.54 [+3.15, +10.65] | +1.408 [-0.220, +3.540] | gate better |
|  |  | ranking cut (a) | 2,435 | 112 | 2.33 | 2.628 | +2.31 [+0.92, +4.21] | +1.989 [-0.009, +4.594] | gate better |
|  | clean-stream variant (ours) | native | 4,351 | 1,232 | 25.67 | 1.336 | +25.65 [+14.81, +36.35] | +0.696 [+0.003, +1.330]† | gate better |
|  |  | cal-regret (a) | 4,796 | 1,447 | 30.15 | 0.783 | +30.12 [+17.65, +42.48] | +0.143 [-0.537, +0.767] | gate better |
|  |  | cal-few (a) | 1,046 | 19 | 0.40 | 6.931 | +0.38 [-0.04, +1.15] | +6.292 [+3.932, +8.840] | gate better |
|  |  | cal-10% (a) | 2,036 | 246 | 5.12 | 4.781 | +5.10 [+1.19, +10.15]† | +4.142 [+2.382, +6.074] | gate better |
|  |  | ranking cut (a) | 2,435 | 350 | 7.29 | 3.906 | +7.27 [+3.04, +12.19] | +3.266 [+1.781, +4.917] | gate better |
|  | ALine-S-style, two lines (H32 and V) | native | 1,845 | 2 | 0.04 | 3.855 | +0.02 [-0.04, +0.08] | +3.216 [+0.376, +6.655]† | no resolved difference |
|  |  | cal-regret (a) | 4,785 | 1,449 | 30.19 | 0.846 | +30.17 [+17.67, +42.54] | +0.207 [-0.452, +0.799] | gate better |
|  |  | cal-few (a) | 2,113 | 24 | 0.50 | 3.491 | +0.48 [+0.00, +1.25] | +2.852 [+0.034, +6.234]† | no resolved difference |
|  |  | cal-10% (a) | 2,977 | 328 | 6.83 | 2.619 | +6.81 [+3.06, +11.38] | +1.980 [-0.272, +4.647] | gate better |
|  |  | ranking cut (a) | 2,435 | 85 | 1.77 | 3.112 | +1.75 [+0.46, +3.48] | +2.473 [-0.202, +5.681] | gate better |
|  | ALine-S-style, one set H33 (compares clean accuracy) | native | 0 | 0 | 0.00 | 11.151 | -0.02 [-0.06, +0.00] | +10.512 [+6.855, +14.205] | gate better |
|  |  | cal-regret (a) | 4,800 | 1,449 | 30.19 | 0.784 | +30.17 [+17.67, +42.54] | +0.145 [-0.536, +0.770] | gate better |
|  |  | cal-few (a) | 16 | 15 | 0.31 | 11.155 | +0.29 [+0.04, +0.58]† | +10.516 [+6.861, +14.209] | gate better |
|  |  | cal-10% (a) | 0 | 0 | 0.00 | 11.151 | -0.02 [-0.06, +0.00] | +10.512 [+6.855, +14.205] | gate better |
|  |  | ranking cut (a) | 2,435 | 1,147 | 23.90 | 9.099 | +23.88 [+13.81, +33.75] | +8.459 [+5.207, +11.962] | gate better |
|  | ATC, confidence | native | 3,195 | 94 | 1.96 | 0.443 | +1.94 [+0.44, +4.02]† | -0.196 [-0.984, +0.852] | no resolved difference |
|  |  | cal-regret (a) | 3,646 | 407 | 8.48 | 0.451 | +8.46 [+3.33, +14.38] | -0.188 [-0.951, +0.761] | gate better |
|  |  | cal-few (a) | 2,900 | 15 | 0.31 | 0.722 | +0.29 [+0.00, +0.75] | +0.083 [-0.907, +1.573] | no resolved difference |
|  |  | cal-10% (a) | 3,707 | 416 | 8.67 | 0.258 | +8.65 [+3.27, +14.85] | -0.381 [-0.964, +0.190] | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 1.277 | -0.02 [-0.06, +0.00] | +0.638 [-0.617, +2.606] | no resolved difference |
|  | ATC, entropy | native | 3,392 | 187 | 3.90 | 0.271 | +3.88 [+0.77, +7.69]† | -0.368 [-0.997, +0.321] | no resolved difference |
|  |  | cal-regret (a) | 3,682 | 404 | 8.42 | 0.293 | +8.40 [+3.00, +14.58] | -0.346 [-0.963, +0.288] | gate better |
|  |  | cal-few (a) | 2,843 | 17 | 0.35 | 0.684 | +0.33 [+0.02, +0.71]† | +0.045 [-0.866, +1.365] | no resolved difference |
|  |  | cal-10% (a) | 3,711 | 408 | 8.50 | 0.219 | +8.48 [+2.83, +15.06] | -0.420 [-0.976, +0.098] | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 1.132 | -0.02 [-0.06, +0.00] | +0.493 [-0.609, +2.156] | no resolved difference |
|  | COT | native | 4,277 | 927 | 19.31 | 0.346 | +19.29 [+10.10, +29.17] | -0.293 [-0.859, +0.206] | gate better |
|  |  | cal-regret (a) | 3,364 | 87 | 1.81 | 0.026 | +1.79 [+0.04, +4.17]† | -0.613 [-1.093, -0.208] | other rule better |
|  |  | cal-few (a) | 3,092 | 45 | 0.94 | 0.120 | +0.92 [-0.06, +2.81] | -0.519 [-0.986, -0.150] | other rule better |
|  |  | cal-10% (a) | 3,809 | 463 | 9.65 | 0.118 | +9.62 [+2.48, +17.69] | -0.522 [-1.021, -0.097]† | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 0.632 | -0.02 [-0.06, +0.00] | -0.007 [-0.078, +0.064] | no resolved difference |
|  | Nuclear norm | native | 4,235 | 885 | 18.44 | 0.325 | +18.42 [+9.77, +27.71] | -0.314 [-0.869, +0.169] | gate better |
|  |  | cal-regret (a) | 3,328 | 60 | 1.25 | 0.023 | +1.23 [+0.08, +3.17]† | -0.616 [-1.096, -0.211] | other rule better |
|  |  | cal-few (a) | 3,145 | 41 | 0.85 | 0.091 | +0.83 [-0.06, +2.56] | -0.548 [-1.016, -0.172] | other rule better |
|  |  | cal-10% (a) | 3,791 | 445 | 9.27 | 0.108 | +9.25 [+2.58, +16.90] | -0.531 [-1.031, -0.111] | trade-off |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 0.629 | -0.02 [-0.06, +0.00] | -0.010 [-0.174, +0.162] | no resolved difference |
|  | Average confidence, fitted temperature | native | 2,923 | 9 | 0.19 | 0.647 | +0.17 [+0.00, +0.35] | +0.008 [-0.922, +1.367] | no resolved difference |
|  |  | cal-regret (a) | 3,652 | 425 | 8.85 | 0.498 | +8.83 [+3.35, +15.23] | -0.141 [-0.952, +0.907] | gate better |
|  |  | cal-few (a) | 2,940 | 16 | 0.33 | 0.643 | +0.31 [+0.02, +0.67]† | +0.004 [-0.928, +1.364] | no resolved difference |
|  |  | cal-10% (a) | 3,705 | 405 | 8.44 | 0.223 | +8.42 [+2.85, +15.06] | -0.416 [-0.980, +0.113] | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 1.240 | -0.02 [-0.06, +0.00] | +0.601 [-0.588, +2.442] | no resolved difference |
|  | Difference of confidences, fitted temperature | native | 2,890 | 6 | 0.12 | 0.670 | +0.10 [-0.02, +0.25] | +0.030 [-0.904, +1.403] | no resolved difference |
|  |  | cal-regret (a) | 3,645 | 425 | 8.85 | 0.505 | +8.83 [+3.27, +15.31] | -0.134 [-0.949, +0.921] | gate better |
|  |  | cal-few (a) | 2,937 | 16 | 0.33 | 0.643 | +0.31 [+0.04, +0.65]† | +0.004 [-0.928, +1.365] | no resolved difference |
|  |  | cal-10% (a) | 3,700 | 409 | 8.52 | 0.239 | +8.50 [+3.02, +15.00] | -0.400 [-0.974, +0.152] | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 1.242 | -0.02 [-0.06, +0.00] | +0.602 [-0.577, +2.430] | no resolved difference |
|  | Nuclear norm, fitted temperature | native | 3,383 | 106 | 2.21 | 0.025 | +2.19 [+0.25, +4.69]† | -0.614 [-1.095, -0.209] | other rule better |
|  |  | cal-regret (a) | 3,302 | 70 | 1.46 | 0.027 | +1.44 [+0.15, +3.23]† | -0.612 [-1.094, -0.205] | other rule better |
|  |  | cal-few (a) | 3,216 | 18 | 0.38 | 0.027 | +0.35 [+0.00, +0.81] | -0.613 [-1.094, -0.209] | other rule better |
|  |  | cal-10% (a) | 3,762 | 419 | 8.73 | 0.099 | +8.71 [+2.56, +15.98] | -0.540 [-1.038, -0.124] | trade-off |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 0.626 | -0.02 [-0.06, +0.00] | -0.013 [-0.287, +0.212] | no resolved difference |

### VGG-16 with batch normalization: other forms, types represented (gate D1)

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved. Inside one set (H33), ALine-S only compares clean accuracy. With separate lines for adapted and frozen models it also uses agreement on the shifted images.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D1 |  | 2,557 | 7 | 0.15 | 0.121 |  |  |  |
|  | Point rule |  | 2,956 | 108 | 2.25 | 0.037 | +2.10 [+0.88, +3.58] | -0.084 [-0.150, -0.021] | trade-off |
|  | TTA/ALine-style, set H33 | cal-regret (b) | 2,867 | 105 | 2.19 | 0.070 | +2.04 [+0.46, +3.94] | -0.052 [-0.099, -0.009]† | gate better |
|  |  | cal-few (b) | 2,505 | 11 | 0.23 | 0.200 | +0.08 [-0.21, +0.42] | +0.079 [-0.034, +0.260] | no resolved difference |
|  |  | cal-10% (b) | 3,210 | 317 | 6.60 | 0.131 | +6.46 [+2.50, +11.31] | +0.010 [-0.085, +0.129] | gate better |
|  |  | ranking cut (b) | 2,557 | 20 | 0.42 | 0.176 | +0.27 [-0.17, +0.79] | +0.055 [-0.054, +0.229] | no resolved difference |
|  | TTA/ALine-style, set H97 | cal-regret (b) | 2,896 | 130 | 2.71 | 0.087 | +2.56 [+0.65, +4.98] | -0.034 [-0.076, +0.001] | gate better |
|  |  | cal-few (b) | 2,466 | 14 | 0.29 | 0.232 | +0.15 [-0.19, +0.52] | +0.111 [+0.004, +0.287]† | no resolved difference |
|  |  | cal-10% (b) | 3,199 | 323 | 6.73 | 0.149 | +6.58 [+2.52, +11.62] | +0.028 [-0.076, +0.170] | gate better |
|  |  | ranking cut (b) | 2,557 | 25 | 0.52 | 0.182 | +0.38 [-0.15, +0.98] | +0.060 [-0.043, +0.224] | no resolved difference |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | cal-regret (b) | 3,988 | 1,245 | 25.94 | 1.498 | +25.79 [+16.77, +34.48] | +1.377 [+0.823, +2.068] | gate better |
|  |  | cal-few (b) | 1,627 | 12 | 0.25 | 3.332 | +0.10 [-0.21, +0.48] | +3.211 [+0.982, +5.967] | gate better |
|  |  | cal-10% (b) | 2,499 | 244 | 5.08 | 2.077 | +4.94 [+2.56, +8.04] | +1.955 [+0.342, +4.043]† | gate better |
|  |  | ranking cut (b) | 2,557 | 277 | 5.77 | 2.014 | +5.62 [+3.06, +8.77] | +1.892 [+0.345, +3.911]† | gate better |
|  | clean-stream variant (ours) | cal-regret (b) | 4,008 | 1,267 | 26.40 | 1.531 | +26.25 [+16.69, +35.65] | +1.409 [+0.885, +2.022] | gate better |
|  |  | cal-few (b) | 1,461 | 13 | 0.27 | 3.770 | +0.12 [-0.17, +0.52] | +3.648 [+1.413, +6.373] | gate better |
|  |  | cal-10% (b) | 2,400 | 243 | 5.06 | 2.277 | +4.92 [+2.60, +7.65] | +2.155 [+0.578, +4.186] | gate better |
|  |  | ranking cut (b) | 2,557 | 322 | 6.71 | 2.128 | +6.56 [+3.67, +9.88] | +2.006 [+0.545, +3.910] | gate better |
|  | ALine-S-style, two lines (H32 and V) | cal-regret (b) | 4,353 | 1,591 | 33.15 | 1.939 | +33.00 [+20.96, +44.90] | +1.817 [+1.252, +2.341] | gate better |
|  |  | cal-few (b) | 1,710 | 13 | 0.27 | 3.349 | +0.12 [-0.15, +0.44] | +3.228 [+0.683, +6.252] | gate better |
|  |  | cal-10% (b) | 2,435 | 247 | 5.15 | 2.560 | +5.00 [+2.62, +7.73] | +2.439 [+0.243, +4.998]† | gate better |
|  |  | ranking cut (b) | 2,557 | 317 | 6.60 | 2.459 | +6.46 [+3.54, +9.69] | +2.338 [+0.220, +4.788]† | gate better |
|  | ALine-S-style, one set H33 (compares clean accuracy) | cal-regret (b) | 4,686 | 1,816 | 37.83 | 1.863 | +37.69 [+23.58, +51.56] | +1.742 [+1.052, +2.414] | gate better |
|  |  | cal-few (b) | 16 | 9 | 0.19 | 9.393 | +0.04 [-0.21, +0.29] | +9.272 [+5.943, +12.716] | gate better |
|  |  | cal-10% (b) | 3 | 2 | 0.04 | 9.422 | -0.10 [-0.31, +0.04] | +9.301 [+5.958, +12.773] | gate better |
|  |  | ranking cut (b) | 2,557 | 888 | 18.50 | 4.509 | +18.35 [+10.94, +25.38] | +4.387 [+3.029, +5.772] | gate better |
|  | ATC, confidence | cal-regret (b) | 3,290 | 453 | 9.44 | 0.365 | +9.29 [+4.81, +14.27] | +0.244 [-0.000, +0.623] | gate better |
|  |  | cal-few (b) | 2,308 | 14 | 0.29 | 0.975 | +0.15 [-0.04, +0.40] | +0.854 [+0.015, +2.451]† | no resolved difference |
|  |  | cal-10% (b) | 3,117 | 309 | 6.44 | 0.346 | +6.29 [+3.17, +9.77] | +0.225 [-0.066, +0.724] | gate better |
|  |  | ranking cut (b) | 2,557 | 44 | 0.92 | 0.662 | +0.77 [+0.23, +1.52] | +0.540 [-0.075, +1.725] | gate better |
|  | ATC, entropy | cal-regret (b) | 3,255 | 391 | 8.15 | 0.281 | +8.00 [+3.77, +12.85] | +0.160 [-0.045, +0.457] | gate better |
|  |  | cal-few (b) | 2,311 | 10 | 0.21 | 0.828 | +0.06 [-0.04, +0.19] | +0.707 [+0.027, +2.016]† | no resolved difference |
|  |  | cal-10% (b) | 3,162 | 315 | 6.56 | 0.267 | +6.42 [+2.98, +10.35] | +0.146 [-0.078, +0.497] | gate better |
|  |  | ranking cut (b) | 2,557 | 35 | 0.73 | 0.547 | +0.58 [+0.15, +1.12] | +0.426 [-0.073, +1.378] | gate better |
|  | COT | cal-regret (b) | 2,965 | 151 | 3.15 | 0.073 | +3.00 [+1.04, +5.62] | -0.049 [-0.113, +0.024] | gate better |
|  |  | cal-few (b) | 2,299 | 13 | 0.27 | 0.371 | +0.12 [-0.06, +0.42] | +0.250 [+0.086, +0.440] | gate better |
|  |  | cal-10% (b) | 3,236 | 320 | 6.67 | 0.120 | +6.52 [+3.21, +10.88] | -0.001 [-0.102, +0.117] | gate better |
|  |  | ranking cut (b) | 2,557 | 24 | 0.50 | 0.143 | +0.35 [+0.06, +0.73]† | +0.022 [-0.004, +0.051] | no resolved difference |
|  | Nuclear norm | cal-regret (b) | 2,897 | 133 | 2.77 | 0.090 | +2.62 [+1.25, +4.31] | -0.032 [-0.085, +0.024] | gate better |
|  |  | cal-few (b) | 2,207 | 14 | 0.29 | 0.479 | +0.15 [-0.02, +0.40] | +0.358 [+0.133, +0.615] | gate better |
|  |  | cal-10% (b) | 3,214 | 323 | 6.73 | 0.150 | +6.58 [+3.75, +10.25] | +0.028 [-0.062, +0.134] | gate better |
|  |  | ranking cut (b) | 2,557 | 54 | 1.12 | 0.198 | +0.98 [+0.31, +1.75] | +0.076 [+0.001, +0.180]† | gate better |
|  | Average confidence, fitted temperature | cal-regret (b) | 3,222 | 373 | 7.77 | 0.303 | +7.62 [+3.83, +11.92] | +0.182 [-0.066, +0.578] | gate better |
|  |  | cal-few (b) | 2,410 | 11 | 0.23 | 0.762 | +0.08 [-0.15, +0.40] | +0.641 [-0.048, +1.926] | no resolved difference |
|  |  | cal-10% (b) | 3,146 | 314 | 6.54 | 0.306 | +6.40 [+3.17, +10.02] | +0.185 [-0.089, +0.647] | gate better |
|  |  | ranking cut (b) | 2,557 | 33 | 0.69 | 0.611 | +0.54 [+0.12, +1.21]† | +0.490 [-0.094, +1.594] | no resolved difference |
|  | Difference of confidences, fitted temperature | cal-regret (b) | 3,175 | 353 | 7.35 | 0.340 | +7.21 [+3.67, +11.17] | +0.218 [-0.064, +0.689] | gate better |
|  |  | cal-few (b) | 2,392 | 10 | 0.21 | 0.819 | +0.06 [-0.19, +0.38] | +0.697 [-0.033, +2.036] | no resolved difference |
|  |  | cal-10% (b) | 3,130 | 311 | 6.48 | 0.332 | +6.33 [+3.10, +10.00] | +0.211 [-0.087, +0.715] | gate better |
|  |  | ranking cut (b) | 2,557 | 35 | 0.73 | 0.650 | +0.58 [+0.08, +1.40]† | +0.528 [-0.090, +1.691] | no resolved difference |
|  | Nuclear norm, fitted temperature | cal-regret (b) | 2,912 | 74 | 1.54 | 0.025 | +1.40 [+0.60, +2.33] | -0.096 [-0.158, -0.038] | trade-off |
|  |  | cal-few (b) | 2,696 | 12 | 0.25 | 0.058 | +0.10 [-0.04, +0.33] | -0.063 [-0.105, -0.025] | other rule better |
|  |  | cal-10% (b) | 3,239 | 322 | 6.71 | 0.097 | +6.56 [+2.92, +10.81] | -0.025 [-0.111, +0.072] | gate better |
|  |  | ranking cut (b) | 2,557 | 1 | 0.02 | 0.109 | -0.12 [-0.31, +0.02] | -0.013 [-0.038, +0.008] | no resolved difference |
| EATA | Gate, D1 |  | 3,004 | 14 | 0.29 | 0.095 |  |  |  |
|  | Point rule |  | 3,341 | 105 | 2.19 | 0.026 | +1.90 [+0.29, +3.96]† | -0.068 [-0.152, +0.003] | no resolved difference |
|  | TTA/ALine-style, set H33 | cal-regret (b) | 3,692 | 413 | 8.60 | 0.164 | +8.31 [+2.04, +15.94] | +0.070 [-0.082, +0.226] | gate better |
|  |  | cal-few (b) | 2,368 | 10 | 0.21 | 2.725 | -0.08 [-0.65, +0.33] | +2.630 [+0.850, +4.717] | gate better |
|  |  | cal-10% (b) | 3,637 | 371 | 7.73 | 0.190 | +7.44 [+1.77, +14.75] | +0.095 [-0.081, +0.300] | gate better |
|  |  | ranking cut (b) | 3,004 | 117 | 2.44 | 0.947 | +2.15 [+0.06, +5.92]† | +0.853 [+0.056, +2.090]† | no resolved difference |
|  | TTA/ALine-style, set H97 | cal-regret (b) | 3,467 | 231 | 4.81 | 0.068 | +4.52 [+0.15, +11.62]† | -0.026 [-0.130, +0.087] | no resolved difference |
|  |  | cal-few (b) | 2,892 | 13 | 0.27 | 0.165 | -0.02 [-0.69, +0.52] | +0.070 [-0.030, +0.197] | no resolved difference |
|  |  | cal-10% (b) | 3,660 | 372 | 7.75 | 0.101 | +7.46 [+1.71, +14.90]† | +0.006 [-0.122, +0.143] | no resolved difference |
|  |  | ranking cut (b) | 3,004 | 33 | 0.69 | 0.113 | +0.40 [-0.60, +1.71] | +0.018 [-0.054, +0.086] | no resolved difference |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | cal-regret (b) | 4,654 | 1,393 | 29.02 | 0.879 | +28.73 [+16.44, +40.58] | +0.784 [+0.445, +1.110] | gate better |
|  |  | cal-few (b) | 1,769 | 11 | 0.23 | 3.924 | -0.06 [-0.67, +0.33] | +3.830 [+1.135, +7.121] | gate better |
|  |  | cal-10% (b) | 2,871 | 293 | 6.10 | 2.127 | +5.81 [+2.48, +9.65] | +2.033 [+0.284, +4.293]† | gate better |
|  |  | ranking cut (b) | 3,004 | 347 | 7.23 | 1.938 | +6.94 [+3.08, +11.27] | +1.843 [+0.270, +3.936]† | gate better |
|  | clean-stream variant (ours) | cal-regret (b) | 4,751 | 1,466 | 30.54 | 0.852 | +30.25 [+17.44, +42.83] | +0.757 [+0.395, +1.121] | gate better |
|  |  | cal-few (b) | 1,583 | 12 | 0.25 | 4.395 | -0.04 [-0.65, +0.42] | +4.301 [+1.962, +7.202] | gate better |
|  |  | cal-10% (b) | 2,640 | 270 | 5.62 | 2.407 | +5.33 [+2.67, +8.19] | +2.313 [+0.668, +4.457] | gate better |
|  |  | ranking cut (b) | 3,004 | 425 | 8.85 | 1.990 | +8.56 [+4.52, +12.77] | +1.895 [+0.589, +3.604] | gate better |
|  | ALine-S-style, two lines (H32 and V) | cal-regret (b) | 4,798 | 1,501 | 31.27 | 0.826 | +30.98 [+17.81, +43.85] | +0.732 [+0.341, +1.127] | gate better |
|  |  | cal-few (b) | 1,939 | 10 | 0.21 | 3.607 | -0.08 [-0.71, +0.38] | +3.512 [+0.618, +6.963]† | no resolved difference |
|  |  | cal-10% (b) | 2,809 | 283 | 5.90 | 2.784 | +5.60 [+2.19, +9.56] | +2.689 [+0.187, +5.548]† | gate better |
|  |  | ranking cut (b) | 3,004 | 391 | 8.15 | 2.628 | +7.85 [+3.35, +12.90] | +2.533 [+0.220, +5.140]† | gate better |
|  | ALine-S-style, one set H33 (compares clean accuracy) | cal-regret (b) | 4,800 | 1,502 | 31.29 | 0.824 | +31.00 [+17.83, +43.92] | +0.729 [+0.338, +1.125] | gate better |
|  |  | cal-few (b) | 11 | 11 | 0.23 | 11.011 | -0.06 [-0.69, +0.40] | +10.916 [+7.291, +14.548] | gate better |
|  |  | cal-10% (b) | 0 | 0 | 0.00 | 11.003 | -0.29 [-0.83, +0.00] | +10.909 [+7.285, +14.541] | gate better |
|  |  | ranking cut (b) | 3,004 | 1,444 | 30.08 | 8.393 | +29.79 [+16.85, +42.00] | +8.298 [+5.176, +11.865] | gate better |
|  | ATC, confidence | cal-regret (b) | 3,634 | 404 | 8.42 | 0.284 | +8.12 [+2.73, +14.44] | +0.189 [-0.053, +0.551] | gate better |
|  |  | cal-few (b) | 2,759 | 12 | 0.25 | 0.754 | -0.04 [-0.44, +0.29] | +0.659 [-0.002, +1.873] | no resolved difference |
|  |  | cal-10% (b) | 3,601 | 364 | 7.58 | 0.235 | +7.29 [+2.08, +13.46] | +0.140 [-0.072, +0.446] | gate better |
|  |  | ranking cut (b) | 3,004 | 48 | 1.00 | 0.542 | +0.71 [+0.08, +1.58]† | +0.447 [-0.064, +1.391] | no resolved difference |
|  | ATC, entropy | cal-regret (b) | 3,676 | 417 | 8.69 | 0.204 | +8.40 [+2.38, +15.56] | +0.110 [-0.063, +0.326] | gate better |
|  |  | cal-few (b) | 2,765 | 10 | 0.21 | 0.687 | -0.08 [-0.46, +0.19] | +0.592 [-0.009, +1.681] | no resolved difference |
|  |  | cal-10% (b) | 3,614 | 366 | 7.62 | 0.195 | +7.33 [+1.77, +13.94] | +0.101 [-0.073, +0.331] | gate better |
|  |  | ranking cut (b) | 3,004 | 56 | 1.17 | 0.501 | +0.88 [+0.17, +1.83]† | +0.406 [-0.053, +1.246] | no resolved difference |
|  | COT | cal-regret (b) | 3,380 | 141 | 2.94 | 0.037 | +2.65 [+0.33, +6.31]† | -0.058 [-0.139, +0.010] | no resolved difference |
|  |  | cal-few (b) | 2,778 | 10 | 0.21 | 0.228 | -0.08 [-0.21, +0.00] | +0.133 [+0.023, +0.271]† | no resolved difference |
|  |  | cal-10% (b) | 3,670 | 376 | 7.83 | 0.089 | +7.54 [+1.71, +14.75] | -0.005 [-0.110, +0.092] | gate better |
|  |  | ranking cut (b) | 3,004 | 27 | 0.56 | 0.113 | +0.27 [-0.08, +0.90] | +0.018 [-0.031, +0.078] | no resolved difference |
|  | Nuclear norm | cal-regret (b) | 3,359 | 128 | 2.67 | 0.036 | +2.38 [+0.40, +5.42]† | -0.058 [-0.137, +0.008] | no resolved difference |
|  |  | cal-few (b) | 2,712 | 10 | 0.21 | 0.301 | -0.08 [-0.21, +0.00] | +0.206 [+0.055, +0.378] | gate better |
|  |  | cal-10% (b) | 3,665 | 370 | 7.71 | 0.096 | +7.42 [+2.12, +14.31] | +0.001 [-0.105, +0.099] | gate better |
|  |  | ranking cut (b) | 3,004 | 27 | 0.56 | 0.112 | +0.27 [+0.00, +0.79] | +0.018 [-0.019, +0.067] | no resolved difference |
|  | Average confidence, fitted temperature | cal-regret (b) | 3,733 | 462 | 9.62 | 0.216 | +9.33 [+2.54, +17.38] | +0.121 [-0.059, +0.342] | gate better |
|  |  | cal-few (b) | 2,890 | 15 | 0.31 | 0.650 | +0.02 [-0.54, +0.44] | +0.556 [-0.068, +1.706] | no resolved difference |
|  |  | cal-10% (b) | 3,633 | 376 | 7.83 | 0.209 | +7.54 [+1.54, +14.79] | +0.115 [-0.084, +0.391] | gate better |
|  |  | ranking cut (b) | 3,004 | 41 | 0.85 | 0.561 | +0.56 [-0.10, +1.42] | +0.466 [-0.095, +1.500] | no resolved difference |
|  | Difference of confidences, fitted temperature | cal-regret (b) | 3,697 | 430 | 8.96 | 0.204 | +8.67 [+2.31, +16.23] | +0.109 [-0.069, +0.331] | gate better |
|  |  | cal-few (b) | 2,866 | 12 | 0.25 | 0.659 | -0.04 [-0.62, +0.38] | +0.564 [-0.060, +1.710] | no resolved difference |
|  |  | cal-10% (b) | 3,632 | 377 | 7.85 | 0.211 | +7.56 [+1.81, +14.54] | +0.116 [-0.081, +0.390] | gate better |
|  |  | ranking cut (b) | 3,004 | 43 | 0.90 | 0.567 | +0.60 [-0.10, +1.48] | +0.473 [-0.093, +1.517] | no resolved difference |
|  | Nuclear norm, fitted temperature | cal-regret (b) | 3,258 | 52 | 1.08 | 0.021 | +0.79 [+0.21, +1.52] | -0.073 [-0.156, -0.003]† | gate better |
|  |  | cal-few (b) | 3,111 | 10 | 0.21 | 0.048 | -0.08 [-0.27, +0.04] | -0.047 [-0.105, -0.001]† | no resolved difference |
|  |  | cal-10% (b) | 3,669 | 372 | 7.75 | 0.086 | +7.46 [+1.62, +14.75]† | -0.009 [-0.114, +0.093] | no resolved difference |
|  |  | ranking cut (b) | 3,004 | 3 | 0.06 | 0.090 | -0.23 [-0.67, +0.00] | -0.005 [-0.051, +0.039] | no resolved difference |
| SAR | Gate, D1 |  | 3,060 | 4 | 0.08 | 0.088 |  |  |  |
|  | Point rule |  | 3,357 | 85 | 1.77 | 0.025 | +1.69 [+0.25, +3.40]† | -0.064 [-0.122, -0.015] | other rule better |
|  | TTA/ALine-style, set H33 | cal-regret (b) | 3,474 | 209 | 4.35 | 0.090 | +4.27 [+0.58, +10.08]† | +0.001 [-0.078, +0.095] | no resolved difference |
|  |  | cal-few (b) | 2,713 | 12 | 0.25 | 0.783 | +0.17 [-0.06, +0.48] | +0.695 [+0.175, +1.352] | gate better |
|  |  | cal-10% (b) | 3,701 | 376 | 7.83 | 0.123 | +7.75 [+2.31, +14.33] | +0.034 [-0.060, +0.141] | gate better |
|  |  | ranking cut (b) | 3,060 | 81 | 1.69 | 0.314 | +1.60 [+0.17, +4.12]† | +0.226 [+0.026, +0.499]† | no resolved difference |
|  | TTA/ALine-style, set H97 | cal-regret (b) | 3,468 | 194 | 4.04 | 0.062 | +3.96 [+0.29, +9.96]† | -0.027 [-0.098, +0.056] | no resolved difference |
|  |  | cal-few (b) | 2,920 | 11 | 0.23 | 0.173 | +0.15 [-0.06, +0.48] | +0.084 [-0.037, +0.237] | no resolved difference |
|  |  | cal-10% (b) | 3,717 | 379 | 7.90 | 0.109 | +7.81 [+1.94, +14.79] | +0.020 [-0.076, +0.130] | gate better |
|  |  | ranking cut (b) | 3,060 | 56 | 1.17 | 0.129 | +1.08 [+0.00, +3.04] | +0.041 [-0.047, +0.152] | no resolved difference |
|  | TTA/ALine-style, pair filter 0.05 to 0.98 | cal-regret (b) | 4,725 | 1,402 | 29.21 | 0.822 | +29.12 [+16.94, +41.02] | +0.734 [+0.413, +1.054] | gate better |
|  |  | cal-few (b) | 1,740 | 13 | 0.27 | 4.082 | +0.19 [-0.06, +0.54] | +3.994 [+1.381, +7.126] | gate better |
|  |  | cal-10% (b) | 2,901 | 298 | 6.21 | 2.044 | +6.12 [+3.04, +9.81] | +1.956 [+0.362, +3.960]† | gate better |
|  |  | ranking cut (b) | 3,060 | 370 | 7.71 | 1.879 | +7.62 [+3.92, +11.92] | +1.790 [+0.335, +3.698]† | gate better |
|  | clean-stream variant (ours) | cal-regret (b) | 4,771 | 1,433 | 29.85 | 0.796 | +29.77 [+17.40, +42.04] | +0.707 [+0.367, +1.059] | gate better |
|  |  | cal-few (b) | 929 | 10 | 0.21 | 7.292 | +0.12 [-0.10, +0.50] | +7.204 [+4.789, +9.770] | gate better |
|  |  | cal-10% (b) | 2,000 | 206 | 4.29 | 4.598 | +4.21 [+1.33, +7.62] | +4.510 [+2.889, +6.342] | gate better |
|  |  | ranking cut (b) | 3,060 | 644 | 13.42 | 3.183 | +13.33 [+7.35, +19.62] | +3.095 [+1.973, +4.371] | gate better |
|  | ALine-S-style, two lines (H32 and V) | cal-regret (b) | 4,757 | 1,432 | 29.83 | 0.862 | +29.75 [+17.40, +41.94] | +0.774 [+0.451, +1.094] | gate better |
|  |  | cal-few (b) | 1,992 | 11 | 0.23 | 3.646 | +0.15 [-0.06, +0.40] | +3.557 [+0.662, +6.936] | gate better |
|  |  | cal-10% (b) | 2,946 | 303 | 6.31 | 2.592 | +6.23 [+2.87, +10.21] | +2.504 [+0.172, +5.096]† | gate better |
|  |  | ranking cut (b) | 3,060 | 365 | 7.60 | 2.471 | +7.52 [+3.65, +12.02] | +2.382 [+0.181, +4.863]† | gate better |
|  | ALine-S-style, one set H33 (compares clean accuracy) | cal-regret (b) | 4,796 | 1,449 | 30.19 | 0.796 | +30.10 [+17.62, +42.48] | +0.708 [+0.355, +1.073] | gate better |
|  |  | cal-few (b) | 11 | 11 | 0.23 | 11.155 | +0.15 [-0.06, +0.38] | +11.066 [+7.474, +14.697] | gate better |
|  |  | cal-10% (b) | 0 | 0 | 0.00 | 11.151 | -0.08 [-0.17, -0.02] | +11.062 [+7.473, +14.695] | trade-off |
|  |  | ranking cut (b) | 3,060 | 1,211 | 25.23 | 7.013 | +25.15 [+14.46, +35.52] | +6.924 [+4.391, +9.845] | gate better |
|  | ATC, confidence | cal-regret (b) | 3,702 | 410 | 8.54 | 0.242 | +8.46 [+3.52, +14.17] | +0.153 [-0.033, +0.443] | gate better |
|  |  | cal-few (b) | 2,811 | 14 | 0.29 | 0.790 | +0.21 [-0.02, +0.58] | +0.701 [-0.004, +2.009] | no resolved difference |
|  |  | cal-10% (b) | 3,649 | 370 | 7.71 | 0.242 | +7.62 [+2.90, +13.23] | +0.153 [-0.048, +0.476] | gate better |
|  |  | ranking cut (b) | 3,060 | 45 | 0.94 | 0.509 | +0.85 [+0.10, +1.98]† | +0.421 [-0.053, +1.316] | no resolved difference |
|  | ATC, entropy | cal-regret (b) | 3,755 | 446 | 9.29 | 0.213 | +9.21 [+3.56, +15.65] | +0.125 [-0.023, +0.327] | gate better |
|  |  | cal-few (b) | 2,809 | 10 | 0.21 | 0.705 | +0.12 [-0.06, +0.35] | +0.616 [-0.004, +1.738] | no resolved difference |
|  |  | cal-10% (b) | 3,684 | 381 | 7.94 | 0.198 | +7.85 [+2.77, +13.83] | +0.109 [-0.046, +0.337] | gate better |
|  |  | ranking cut (b) | 3,060 | 62 | 1.29 | 0.538 | +1.21 [+0.15, +2.69]† | +0.450 [-0.040, +1.372] | no resolved difference |
|  | COT | cal-regret (b) | 3,345 | 74 | 1.54 | 0.024 | +1.46 [+0.00, +3.58] | -0.064 [-0.122, -0.016] | other rule better |
|  |  | cal-few (b) | 3,030 | 12 | 0.25 | 0.118 | +0.17 [-0.12, +0.67] | +0.030 [-0.025, +0.100] | no resolved difference |
|  |  | cal-10% (b) | 3,722 | 376 | 7.83 | 0.085 | +7.75 [+1.77, +14.60] | -0.004 [-0.085, +0.076] | gate better |
|  |  | ranking cut (b) | 3,060 | 18 | 0.38 | 0.107 | +0.29 [-0.12, +1.04] | +0.018 [-0.033, +0.082] | no resolved difference |
|  | Nuclear norm | cal-regret (b) | 3,340 | 75 | 1.56 | 0.025 | +1.48 [+0.02, +3.58]† | -0.063 [-0.119, -0.017] | other rule better |
|  |  | cal-few (b) | 3,071 | 12 | 0.25 | 0.097 | +0.17 [-0.12, +0.67] | +0.008 [-0.020, +0.045] | no resolved difference |
|  |  | cal-10% (b) | 3,727 | 381 | 7.94 | 0.085 | +7.85 [+2.10, +14.52] | -0.003 [-0.083, +0.075] | gate better |
|  |  | ranking cut (b) | 3,060 | 8 | 0.17 | 0.097 | +0.08 [-0.12, +0.42] | +0.008 [-0.029, +0.054] | no resolved difference |
|  | Average confidence, fitted temperature | cal-regret (b) | 3,722 | 421 | 8.77 | 0.214 | +8.69 [+3.29, +15.17] | +0.125 [-0.045, +0.376] | gate better |
|  |  | cal-few (b) | 2,915 | 13 | 0.27 | 0.664 | +0.19 [-0.04, +0.48] | +0.575 [-0.036, +1.715] | no resolved difference |
|  |  | cal-10% (b) | 3,670 | 371 | 7.73 | 0.196 | +7.65 [+2.58, +13.77] | +0.108 [-0.060, +0.359] | gate better |
|  |  | ranking cut (b) | 3,060 | 42 | 0.88 | 0.558 | +0.79 [+0.06, +1.77]† | +0.470 [-0.074, +1.495] | no resolved difference |
|  | Difference of confidences, fitted temperature | cal-regret (b) | 3,728 | 434 | 9.04 | 0.236 | +8.96 [+3.56, +15.31] | +0.147 [-0.035, +0.419] | gate better |
|  |  | cal-few (b) | 2,894 | 11 | 0.23 | 0.684 | +0.15 [-0.02, +0.35] | +0.596 [-0.027, +1.759] | no resolved difference |
|  |  | cal-10% (b) | 3,665 | 377 | 7.85 | 0.228 | +7.77 [+2.69, +13.94] | +0.140 [-0.054, +0.442] | gate better |
|  |  | ranking cut (b) | 3,060 | 51 | 1.06 | 0.561 | +0.98 [+0.06, +2.23]† | +0.473 [-0.067, +1.490] | no resolved difference |
|  | Nuclear norm, fitted temperature | cal-regret (b) | 3,289 | 54 | 1.12 | 0.025 | +1.04 [+0.02, +2.44]† | -0.064 [-0.124, -0.015] | other rule better |
|  |  | cal-few (b) | 3,189 | 11 | 0.23 | 0.030 | +0.15 [-0.04, +0.40] | -0.059 [-0.114, -0.012] | other rule better |
|  |  | cal-10% (b) | 3,724 | 383 | 7.98 | 0.088 | +7.90 [+2.23, +14.62] | -0.001 [-0.082, +0.079] | gate better |
|  |  | ranking cut (b) | 3,060 | 0 | 0.00 | 0.082 | -0.08 [-0.17, -0.02] | -0.007 [-0.038, +0.026] | other rule better |

### VGG-16 with batch normalization: MORPHEUS-style, one set of images only, and other forest seeds

Difference: other rule minus gate; positive favours the gate. 95% bootstrap interval over the corruption types; a dagger: the t interval does not exclude zero, so the difference is not called resolved.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | MORPHEUS-style, entropy, stream only | larger prediction wins (a) | 3,263 | 850 | 17.71 | 1.731 | +17.71 [+10.23, +26.48] | +1.184 [+0.583, +1.774] | gate better |
| Tent | MORPHEUS-style, entropy, stream only | ranking cut (a) | 2,137 | 399 | 8.31 | 3.305 | +8.31 [+4.38, +13.40] | +2.758 [+1.644, +4.012] | gate better |
| Tent | MORPHEUS-style, entropy, pool only | larger prediction wins (a) | 2,927 | 370 | 7.71 | 0.512 | +7.71 [+1.65, +16.10]† | -0.035 [-0.434, +0.387] | no resolved difference |
| Tent | MORPHEUS-style, entropy, pool only | ranking cut (a) | 2,137 | 106 | 2.21 | 1.208 | +2.21 [+0.00, +6.33] | +0.661 [+0.025, +1.422]† | no resolved difference |
| Tent | MORPHEUS-style, entropy, forest seeds 0 to 4 | larger prediction wins (a), range | 2,910 to 2,923 | 335 to 339 |  | 0.428 to 0.444 |  |  |  |
| Tent | MORPHEUS-style, geometry (appendix), stream only | larger prediction wins (a) | 3,540 | 907 | 18.90 | 1.248 | +18.90 [+11.00, +27.92] | +0.700 [+0.127, +1.223] | gate better |
| Tent | MORPHEUS-style, geometry (appendix), stream only | ranking cut (a) | 2,137 | 305 | 6.35 | 2.370 | +6.35 [+3.40, +9.96] | +1.822 [+1.138, +2.520] | gate better |
| Tent | MORPHEUS-style, geometry (appendix), pool only | larger prediction wins (a) | 2,773 | 157 | 3.27 | 0.220 | +3.27 [+0.81, +6.42] | -0.328 [-0.636, -0.068] | trade-off |
| Tent | MORPHEUS-style, geometry (appendix), pool only | ranking cut (a) | 2,137 | 4 | 0.08 | 0.613 | +0.08 [+0.00, +0.25] | +0.066 [-0.260, +0.410] | no resolved difference |
| Tent | MORPHEUS-style, geometry (appendix), forest seeds 0 to 4 | larger prediction wins (a), range | 2,813 to 2,837 | 170 to 180 |  | 0.190 to 0.198 |  |  |  |
| Tent | MORPHEUS-style, geometry (text), stream only | larger prediction wins (a) | 3,555 | 956 | 19.92 | 1.489 | +19.92 [+11.83, +29.02] | +0.941 [+0.360, +1.493] | gate better |
| Tent | MORPHEUS-style, geometry (text), stream only | ranking cut (a) | 2,137 | 394 | 8.21 | 2.973 | +8.21 [+4.88, +12.00] | +2.426 [+1.723, +3.134] | gate better |
| Tent | MORPHEUS-style, geometry (text), pool only | larger prediction wins (a) | 2,784 | 179 | 3.73 | 0.223 | +3.73 [+0.94, +7.25] | -0.325 [-0.628, -0.050]† | gate better |
| Tent | MORPHEUS-style, geometry (text), pool only | ranking cut (a) | 2,137 | 5 | 0.10 | 0.659 | +0.10 [+0.00, +0.29] | +0.112 [-0.084, +0.426] | no resolved difference |
| Tent | MORPHEUS-style, geometry (text), forest seeds 0 to 4 | larger prediction wins (a), range | 2,715 to 2,742 | 136 to 150 |  | 0.177 to 0.193 |  |  |  |
| EATA | MORPHEUS-style, entropy, stream only | larger prediction wins (a) | 3,770 | 875 | 18.23 | 1.195 | +18.23 [+10.42, +27.06] | +0.507 [-0.043, +1.022] | gate better |
| EATA | MORPHEUS-style, entropy, stream only | ranking cut (a) | 2,352 | 309 | 6.44 | 3.293 | +6.44 [+3.23, +10.42] | +2.605 [+1.447, +3.876] | gate better |
| EATA | MORPHEUS-style, entropy, pool only | larger prediction wins (a) | 3,337 | 357 | 7.44 | 0.335 | +7.44 [+1.29, +15.81]† | -0.352 [-0.867, +0.094] | no resolved difference |
| EATA | MORPHEUS-style, entropy, pool only | ranking cut (a) | 2,352 | 80 | 1.67 | 1.226 | +1.67 [+0.00, +5.00] | +0.538 [-0.026, +1.184] | no resolved difference |
| EATA | MORPHEUS-style, entropy, forest seeds 0 to 4 | larger prediction wins (a), range | 3,341 to 3,350 | 347 to 360 |  | 0.283 to 0.295 |  |  |  |
| EATA | MORPHEUS-style, geometry (appendix), stream only | larger prediction wins (a) | 4,049 | 925 | 19.27 | 0.651 | +19.27 [+10.65, +28.52] | -0.036 [-0.593, +0.454] | gate better |
| EATA | MORPHEUS-style, geometry (appendix), stream only | ranking cut (a) | 2,352 | 280 | 5.83 | 2.453 | +5.83 [+3.06, +9.04] | +1.765 [+1.108, +2.428] | gate better |
| EATA | MORPHEUS-style, geometry (appendix), pool only | larger prediction wins (a) | 3,128 | 149 | 3.10 | 0.221 | +3.10 [+0.08, +8.00]† | -0.466 [-0.926, -0.107] | other rule better |
| EATA | MORPHEUS-style, geometry (appendix), pool only | ranking cut (a) | 2,352 | 3 | 0.06 | 0.724 | +0.06 [+0.00, +0.19] | +0.036 [-0.079, +0.191] | no resolved difference |
| EATA | MORPHEUS-style, geometry (appendix), forest seeds 0 to 4 | larger prediction wins (a), range | 3,118 to 3,144 | 143 to 151 |  | 0.206 to 0.224 |  |  |  |
| EATA | MORPHEUS-style, geometry (text), stream only | larger prediction wins (a) | 4,097 | 973 | 20.27 | 0.729 | +20.27 [+11.38, +29.94] | +0.041 [-0.527, +0.539] | gate better |
| EATA | MORPHEUS-style, geometry (text), stream only | ranking cut (a) | 2,352 | 328 | 6.83 | 2.883 | +6.83 [+3.62, +10.48] | +2.195 [+1.430, +2.947] | gate better |
| EATA | MORPHEUS-style, geometry (text), pool only | larger prediction wins (a) | 3,179 | 211 | 4.40 | 0.202 | +4.40 [+0.17, +10.35]† | -0.486 [-0.988, -0.081]† | no resolved difference |
| EATA | MORPHEUS-style, geometry (text), pool only | ranking cut (a) | 2,352 | 11 | 0.23 | 0.769 | +0.23 [+0.00, +0.69] | +0.081 [-0.258, +0.542] | no resolved difference |
| EATA | MORPHEUS-style, geometry (text), forest seeds 0 to 4 | larger prediction wins (a), range | 3,161 to 3,205 | 200 to 213 |  | 0.184 to 0.211 |  |  |  |
| SAR | MORPHEUS-style, entropy, stream only | larger prediction wins (a) | 3,830 | 877 | 18.27 | 1.204 | +18.25 [+10.83, +26.71] | +0.565 [+0.046, +1.061]† | gate better |
| SAR | MORPHEUS-style, entropy, stream only | ranking cut (a) | 2,435 | 308 | 6.42 | 3.183 | +6.40 [+3.50, +9.77] | +2.544 [+1.491, +3.715] | gate better |
| SAR | MORPHEUS-style, entropy, pool only | larger prediction wins (a) | 3,385 | 356 | 7.42 | 0.370 | +7.40 [+1.50, +14.90]† | -0.269 [-0.747, +0.135] | no resolved difference |
| SAR | MORPHEUS-style, entropy, pool only | ranking cut (a) | 2,435 | 61 | 1.27 | 1.216 | +1.25 [+0.00, +3.60] | +0.577 [+0.019, +1.230]† | no resolved difference |
| SAR | MORPHEUS-style, entropy, forest seeds 0 to 4 | larger prediction wins (a), range | 3,420 to 3,434 | 361 to 365 |  | 0.301 to 0.313 |  |  |  |
| SAR | MORPHEUS-style, geometry (appendix), stream only | larger prediction wins (a) | 4,103 | 929 | 19.35 | 0.699 | +19.33 [+11.02, +28.12] | +0.060 [-0.450, +0.523] | gate better |
| SAR | MORPHEUS-style, geometry (appendix), stream only | ranking cut (a) | 2,435 | 277 | 5.77 | 2.232 | +5.75 [+3.10, +8.75] | +1.593 [+1.068, +2.128] | gate better |
| SAR | MORPHEUS-style, geometry (appendix), pool only | larger prediction wins (a) | 3,164 | 133 | 2.77 | 0.235 | +2.75 [+0.31, +6.33]† | -0.404 [-0.881, -0.048]† | no resolved difference |
| SAR | MORPHEUS-style, geometry (appendix), pool only | ranking cut (a) | 2,435 | 5 | 0.10 | 0.730 | +0.08 [+0.00, +0.21] | +0.090 [-0.159, +0.378] | no resolved difference |
| SAR | MORPHEUS-style, geometry (appendix), forest seeds 0 to 4 | larger prediction wins (a), range | 3,158 to 3,176 | 137 to 140 |  | 0.241 to 0.250 |  |  |  |
| SAR | MORPHEUS-style, geometry (text), stream only | larger prediction wins (a) | 4,165 | 987 | 20.56 | 0.784 | +20.54 [+11.96, +29.58] | +0.144 [-0.388, +0.616] | gate better |
| SAR | MORPHEUS-style, geometry (text), stream only | ranking cut (a) | 2,435 | 348 | 7.25 | 2.783 | +7.23 [+3.98, +10.85] | +2.144 [+1.442, +2.825] | gate better |
| SAR | MORPHEUS-style, geometry (text), pool only | larger prediction wins (a) | 3,226 | 187 | 3.90 | 0.247 | +3.88 [+0.42, +8.77]† | -0.392 [-0.867, -0.031]† | no resolved difference |
| SAR | MORPHEUS-style, geometry (text), pool only | ranking cut (a) | 2,435 | 10 | 0.21 | 0.737 | +0.19 [-0.02, +0.50] | +0.098 [-0.169, +0.515] | no resolved difference |
| SAR | MORPHEUS-style, geometry (text), forest seeds 0 to 4 | larger prediction wins (a), range | 3,265 to 3,294 | 197 to 207 |  | 0.203 to 0.222 |  |  |  |

### VGG-16 with batch normalization: cells without a finite score, and folds in which the threshold says never adapt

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
| Tent | AETTA | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | TTA/ALine-style, set H33 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | TTA/ALine-style, set H97 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | TTA/ALine-style, pair filter 0.05 to 0.98 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | clean-stream variant (ours) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | ALine-S-style, two lines (H32 and V) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| Tent | ALine-S-style, one set H33 (compares clean accuracy) | 0 | 0 / 0 / 15 of 15 | 0 / 0 / 15 of 25 |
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
| EATA | AETTA | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | TTA/ALine-style, set H33 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | TTA/ALine-style, set H97 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | TTA/ALine-style, pair filter 0.05 to 0.98 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| EATA | clean-stream variant (ours) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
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
| SAR | AETTA | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | TTA/ALine-style, set H33 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | TTA/ALine-style, set H97 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | TTA/ALine-style, pair filter 0.05 to 0.98 | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | clean-stream variant (ours) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | ALine-S-style, two lines (H32 and V) | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | ALine-S-style, one set H33 (compares clean accuracy) | 0 | 0 / 0 / 15 of 15 | 0 / 0 / 25 of 25 |
| SAR | ATC, confidence | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | ATC, entropy | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | COT | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | Nuclear norm | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | Average confidence, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | Difference of confidences, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |
| SAR | Nuclear norm, fitted temperature | 0 | 0 / 0 / 0 of 15 | 0 / 0 / 0 of 25 |

### VGG-16 with batch normalization: MORPHEUS-style, accuracy predicted for an unseen type

Undefined feature values set to -1: 22.

| Form | Model | R^2 | Mean absolute error (points) | Root mean squared error (points) |
|---|---|---:|---:|---:|
| entropy | frozen | 0.80 | 5.53 | 8.78 |
| entropy | Tent | 0.50 | 5.09 | 6.76 |
| entropy | EATA | 0.50 | 4.84 | 6.61 |
| entropy | SAR | 0.49 | 5.00 | 6.75 |
| entropy, stream only | frozen | 0.24 | 13.25 | 17.05 |
| entropy, stream only | Tent | 0.06 | 7.18 | 9.25 |
| entropy, stream only | EATA | 0.02 | 7.11 | 9.24 |
| entropy, stream only | SAR | 0.02 | 7.20 | 9.36 |
| entropy, pool only | frozen | 0.78 | 5.68 | 9.12 |
| entropy, pool only | Tent | 0.45 | 5.39 | 7.09 |
| entropy, pool only | EATA | 0.47 | 5.02 | 6.83 |
| entropy, pool only | SAR | 0.45 | 5.24 | 7.02 |
| geometry (appendix) | frozen | 0.96 | 2.58 | 3.79 |
| geometry (appendix) | Tent | 0.46 | 4.66 | 7.00 |
| geometry (appendix) | EATA | 0.43 | 4.53 | 7.08 |
| geometry (appendix) | SAR | 0.47 | 4.42 | 6.90 |
| geometry (appendix), stream only | frozen | 0.52 | 9.97 | 13.49 |
| geometry (appendix), stream only | Tent | 0.28 | 6.30 | 8.10 |
| geometry (appendix), stream only | EATA | 0.23 | 6.34 | 8.21 |
| geometry (appendix), stream only | SAR | 0.21 | 6.50 | 8.39 |
| geometry (appendix), pool only | frozen | 0.96 | 2.60 | 3.79 |
| geometry (appendix), pool only | Tent | 0.48 | 4.76 | 6.88 |
| geometry (appendix), pool only | EATA | 0.42 | 4.56 | 7.08 |
| geometry (appendix), pool only | SAR | 0.46 | 4.54 | 6.94 |
| geometry (text) | frozen | 0.96 | 2.65 | 3.85 |
| geometry (text) | Tent | 0.26 | 5.58 | 8.17 |
| geometry (text) | EATA | 0.22 | 5.42 | 8.22 |
| geometry (text) | SAR | 0.23 | 5.51 | 8.30 |
| geometry (text), stream only | frozen | 0.37 | 11.51 | 15.54 |
| geometry (text), stream only | Tent | 0.18 | 6.73 | 8.62 |
| geometry (text), stream only | EATA | 0.11 | 6.82 | 8.78 |
| geometry (text), stream only | SAR | 0.12 | 6.85 | 8.86 |
| geometry (text), pool only | frozen | 0.96 | 2.61 | 3.77 |
| geometry (text), pool only | Tent | 0.26 | 5.64 | 8.17 |
| geometry (text), pool only | EATA | 0.21 | 5.45 | 8.31 |
| geometry (text), pool only | SAR | 0.25 | 5.50 | 8.23 |

### VGG-16 with batch normalization: how well the agreement line holds (reported, never used to decide)

The second paper also finds large errors for models that are not adapted (7.22 points on CIFAR-100-C, against 0.88 after Tent), so errors of our score may come mostly from the frozen side.

| Severity | Set for | Sets | Slope | Intercept | Pairs | R^2, agreement | R^2, accuracy (labels) | Sets with R^2 from 0.95 / up to 0.75 (%) | Error of ALine-D (points) | Error of ALine-S (points) | Right sign (%) | Cells without a score | Classes changed by the prediction blocks (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| severity 1 | Tent | 75 | 1.00 | -0.13 | 496.0 | 0.98 | 0.93 | 100 / 0 | 1.20 | 1.05 | 79.4 | 0 | 7.41 |
| severity 1 | EATA | 75 | 1.02 | -0.14 | 496.0 | 0.98 | 0.64 | 100 / 0 | 1.66 | 1.32 | 81.0 | 0 | 7.04 |
| severity 1 | SAR | 75 | 1.04 | -0.17 | 495.2 | 0.99 | 0.91 | 100 / 0 | 1.72 | 1.22 | 80.0 | 0 | 6.98 |
| severity 1 | Frozen model | 75 | 1.04 | -0.23 | 55.0 | 0.99 | 0.96 | 100 / 0 | 4.57 | 4.71 | - | - | - |
| severity 5 | Tent | 75 | 1.06 | -0.38 | 496.0 | 0.97 | 0.82 | 93 / 0 | 3.07 | 3.03 | 55.5 | 0 | 9.21 |
| severity 5 | EATA | 75 | 1.10 | -0.42 | 496.0 | 0.98 | 0.44 | 95 / 0 | 3.42 | 3.26 | 61.9 | 0 | 9.00 |
| severity 5 | SAR | 75 | 1.11 | -0.44 | 495.2 | 0.99 | 0.81 | 100 / 0 | 3.18 | 2.88 | 60.2 | 0 | 8.92 |
| severity 5 | Frozen model | 75 | 1.12 | -0.62 | 55.0 | 0.96 | 0.72 | 73 / 0 | 19.18 | 19.70 | - | - | - |

### VGG-16 with batch normalization: TTA/ALine-style on iid cells of severity 5, native rule

Closer to the published setting. The gate takes no part.

| Candidate | Rule | ADAPT | False ADAPT | Regret | Error, adapted (points) | Error, frozen (points) | Right sign (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Tent | set H12 | 489 | 0 | 5.398 | 3.21 | 19.17 | 62.7 |
| Tent | set H32 | 463 | 0 | 5.641 | 2.82 | 19.17 | 59.8 |
| Tent | always adapt | 900 | 76 | 0.148 | - | - | - |
| EATA | set H12 | 575 | 3 | 4.746 | 3.72 | 19.17 | 66.0 |
| EATA | set H32 | 525 | 0 | 5.365 | 3.17 | 19.17 | 61.0 |
| EATA | always adapt | 900 | 29 | 0.021 | - | - | - |
| SAR | set H12 | 559 | 1 | 5.275 | 3.65 | 19.17 | 62.9 |
| SAR | set H32 | 547 | 0 | 5.357 | 2.92 | 19.17 | 61.8 |
| SAR | always adapt | 900 | 10 | 0.004 | - | - | - |

### VGG-16 with batch normalization: choosing one of frozen, Tent, EATA and SAR

Harmed: an adapted model was chosen and is not better than the frozen one. Intervals over the types.

| Rule | Chosen: frozen / Tent / EATA / SAR | Harmed | Regret against the best | Best choice (%) | Accuracy change (points) |
|---|---:|---:|---:|---:|---:|
| MORPHEUS-style, entropy | 1336 / 15 / 1170 / 2279 | 401 | 0.59 [0.44, 0.75] | 57.4 | 10.83 [7.12, 14.55] |
| MORPHEUS-style, geometry (appendix) | 1604 / 332 / 1439 / 1425 | 152 | 0.57 [0.38, 0.83] | 60.3 | 10.84 [7.24, 14.48] |
| MORPHEUS-style, geometry (text) | 1506 / 368 / 1393 / 1533 | 213 | 0.61 [0.39, 0.93] | 58.4 | 10.81 [7.23, 14.40] |
| largest point prediction of the regressor of the gate, if above zero (ours; not the gate) | 1289 / 139 / 1435 / 1937 | 192 | 0.23 [0.17, 0.30] | 69.4 | 11.18 [7.58, 14.82] |
| best on average on the other types | 0 / 0 / 0 / 4800 | 1,449 | 1.05 [0.73, 1.37] | 45.8 | 10.37 [6.63, 14.15] |
| always frozen model | 4800 / 0 / 0 / 0 | 0 | 11.41 [7.79, 15.06] | 29.2 | 0.00 [0.00, 0.00] |
| always Tent | 0 / 4800 / 0 / 0 | 1,877 | 3.81 [3.46, 4.17] | 2.4 | 7.60 [3.82, 11.41] |
| always EATA | 0 / 0 / 4800 / 0 | 1,502 | 1.23 [0.91, 1.56] | 24.6 | 10.18 [6.42, 13.98] |
| always SAR | 0 / 0 / 0 / 4800 | 1,449 | 1.05 [0.73, 1.37] | 45.8 | 10.37 [6.63, 14.15] |

### VGG-16 with batch normalization: POEM (our implementation), one pass over 4 batches

In 3,600 of 4,800 conditions POEM makes no step. With batches of 16 and 8 the delay of 100 samples stops every step: the monitor and the loss never act, so these cells do not test the method. Stream seeds [0, 1, 2, 3, 4]. The gate on a candidate is D1.

| Conditions | Rule | Harmed | Adapted | Accuracy change against the frozen model (points) |
|---|---|---:|---:|---:|
| all conditions | always freeze | 0 of 4,800 | 0 | 0.00 [0.00, 0.00] |
|  | always Tent | 1,877 of 4,800 | 4,800 | 7.60 [3.82, 11.41] |
|  | gate on Tent | 7 of 4,800 | 2,557 | 9.30 [5.95, 12.73] |
|  | always EATA | 1,502 of 4,800 | 4,800 | 10.18 [6.42, 13.98] |
|  | gate on EATA | 14 of 4,800 | 3,004 | 10.91 [7.28, 14.57] |
|  | always SAR | 1,449 of 4,800 | 4,800 | 10.37 [6.63, 14.15] |
|  | gate on SAR | 4 of 4,800 | 3,060 | 11.06 [7.45, 14.70] |
|  | always POEM | 1,425 of 4,800 | 4,800 | 10.60 [6.85, 14.38] |
|  | gate fitted on the POEM cells | 11 of 4,800 | 3,149 | 11.24 [7.60, 14.91] |
| conditions with a step | always freeze | 0 of 1,200 | 0 | 0.00 [0.00, 0.00] |
|  | always Tent | 459 of 1,200 | 1,200 | 8.15 [4.32, 12.01] |
|  | gate on Tent | 5 of 1,200 | 671 | 9.76 [6.31, 13.28] |
|  | always EATA | 383 of 1,200 | 1,200 | 10.11 [6.31, 13.94] |
|  | gate on EATA | 12 of 1,200 | 769 | 10.92 [7.28, 14.60] |
|  | always SAR | 330 of 1,200 | 1,200 | 11.18 [7.41, 15.00] |
|  | gate on SAR | 0 of 1,200 | 808 | 11.71 [7.99, 15.44] |
|  | always POEM | 363 of 1,200 | 1,200 | 10.44 [6.65, 14.28] |
|  | gate fitted on the POEM cells | 4 of 1,200 | 783 | 11.20 [7.54, 14.87] |
| conditions without a step | always freeze | 0 of 3,600 | 0 | 0.00 [0.00, 0.00] |
|  | always Tent | 1,418 of 3,600 | 3,600 | 7.42 [3.65, 11.21] |
|  | gate on Tent | 2 of 3,600 | 1,886 | 9.15 [5.82, 12.54] |
|  | always EATA | 1,119 of 3,600 | 3,600 | 10.20 [6.46, 13.99] |
|  | gate on EATA | 2 of 3,600 | 2,235 | 10.90 [7.28, 14.56] |
|  | always SAR | 1,119 of 3,600 | 3,600 | 10.09 [6.36, 13.86] |
|  | gate on SAR | 4 of 3,600 | 2,252 | 10.85 [7.26, 14.46] |
|  | always POEM | 1,062 of 3,600 | 3,600 | 10.65 [6.92, 14.41] |
|  | gate fitted on the POEM cells | 7 of 3,600 | 2,366 | 11.26 [7.62, 14.92] |
| batch 200: full and basic loss | POEM, full loss | 363 of 1,200 | 1,200 | 10.44 [6.65, 14.28] |
|  | POEM, basic loss | 364 of 1,200 | 1,200 | 10.69 [6.95, 14.47] |

### VGG-16 with batch normalization: adapting on clean streams (description)

| Candidate, strength | Settings | Harmed | Mean change (points) | Range (points) |
|---|---:|---:|---:|---:|
| Tent, mild | 80 | 80 | -5.19 | -7.65 to -2.55 |
| Tent, aggressive | 80 | 80 | -8.36 | -11.70 to -4.75 |
| EATA, mild | 80 | 80 | -4.00 | -5.50 to -2.15 |
| EATA, aggressive | 80 | 80 | -4.54 | -6.10 to -2.85 |
| SAR, mild | 80 | 80 | -3.69 | -5.20 to -1.55 |
| SAR, aggressive | 80 | 80 | -3.82 | -7.10 to -1.35 |

### The gate fitted on one source model and used on the other

T0: development cells of the scored model itself. T1: of the other model. T2: as T1, and the scored type is absent too. Development cells come from another stream seed. An example with two models, no general statement.

| Candidate | Design | Fitted on | Used on | Inclusion (%) | Minus T0 | False ADAPT | Regret | Always adapt minus gate |
|---|---|---|---|---:|---:|---:|---:|---:|
| Tent | T0 | ResNet-18 | ResNet-18 | 92.9 | +0.0 | 0 | 0.146 | +2.779 [+1.735, +3.788] |
|  | T0 | VGG-16 with batch normalization | VGG-16 with batch normalization | 92.8 | +0.0 | 4 | 0.130 | +1.692 [+0.933, +2.441] |
|  | T1 | VGG-16 with batch normalization | ResNet-18 | 60.9 | -32.0 | 27 | 0.074 | +2.850 [+1.810, +3.851] |
|  | T1 | ResNet-18 | VGG-16 with batch normalization | 75.2 | -17.6 | 3 | 0.216 | +1.606 [+0.803, +2.383] |
|  | T2 | VGG-16 with batch normalization | ResNet-18 | 55.8 | -37.1 | 61 | 0.136 | +2.789 [+1.726, +3.814] |
|  | T2 | ResNet-18 | VGG-16 with batch normalization | 66.2 | -26.6 | 6 | 0.261 | +1.561 [+0.704, +2.375] |
| EATA | T0 | ResNet-18 | ResNet-18 | 90.0 | +0.0 | 3 | 0.112 | +0.628 [+0.218, +1.053] |
|  | T0 | VGG-16 with batch normalization | VGG-16 with batch normalization | 91.0 | +0.0 | 16 | 0.105 | +0.718 [+0.324, +1.117] |
|  | T1 | VGG-16 with batch normalization | ResNet-18 | 54.5 | -35.5 | 140 | 0.047 | +0.693 [+0.317, +1.102] |
|  | T1 | ResNet-18 | VGG-16 with batch normalization | 59.0 | -32.0 | 7 | 0.188 | +0.636 [+0.203, +1.067] |
|  | T2 | VGG-16 with batch normalization | ResNet-18 | 48.1 | -41.9 | 161 | 0.057 | +0.683 [+0.304, +1.096] |
|  | T2 | ResNet-18 | VGG-16 with batch normalization | 55.4 | -35.7 | 10 | 0.193 | +0.631 [+0.187, +1.075] |
| SAR | T0 | ResNet-18 | ResNet-18 | 91.5 | +0.0 | 3 | 0.130 | +0.823 [+0.384, +1.268] |
|  | T0 | VGG-16 with batch normalization | VGG-16 with batch normalization | 90.3 | +0.0 | 3 | 0.101 | +0.684 [+0.321, +1.057] |
|  | T1 | VGG-16 with batch normalization | ResNet-18 | 51.4 | -40.1 | 139 | 0.049 | +0.904 [+0.509, +1.319] |
|  | T1 | ResNet-18 | VGG-16 with batch normalization | 64.0 | -26.2 | 0 | 0.367 | +0.417 [-0.032, +0.865] |
|  | T2 | VGG-16 with batch normalization | ResNet-18 | 46.9 | -44.6 | 156 | 0.050 | +0.903 [+0.507, +1.319] |
|  | T2 | ResNet-18 | VGG-16 with batch normalization | 56.9 | -33.4 | 0 | 0.440 | +0.344 [-0.163, +0.848] |

### ResNet-18: TTA/ALine-style with both architectures in one set (gate D3)

Stream seeds [0, 1, 2, 3, 4]. The rows of the gate are those of all analysed stream seeds; the differences use the same stream seeds on both sides.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D3 |  | 2,119 | 0 | 0.00 | 0.412 |  |  |  |
|  | Point rule |  | 2,732 | 108 | 2.25 | 0.058 | +2.25 [+0.54, +4.50]† | -0.354 [-0.614, -0.124] | other rule better |
|  | TTA/ALine-style, set H66 (both architectures) | native | 3,310 | 599 | 12.48 | 0.354 | +12.48 [+7.19, +17.92] | -0.058 [-0.246, +0.138] | gate better |
|  |  | cal-regret (a) | 2,587 | 91 | 1.90 | 0.117 | +1.90 [+0.04, +4.15]† | -0.295 [-0.522, -0.104] | other rule better |
|  |  | cal-few (a) | 2,418 | 19 | 0.40 | 0.141 | +0.40 [+0.00, +0.96] | -0.271 [-0.507, -0.075] | other rule better |
|  |  | cal-10% (a) | 3,020 | 321 | 6.69 | 0.172 | +6.69 [+3.21, +10.38] | -0.239 [-0.425, -0.076] | trade-off |
|  |  | ranking cut (a) | 2,119 | 0 | 0.00 | 0.411 | +0.00 [+0.00, +0.00] | -0.001 [-0.055, +0.055] | no resolved difference |
| EATA | Gate, D3 |  | 2,203 | 0 | 0.00 | 1.094 |  |  |  |
|  | Point rule |  | 3,449 | 203 | 4.23 | 0.115 | +4.23 [+0.33, +10.17]† | -0.980 [-1.665, -0.374] | other rule better |
|  | TTA/ALine-style, set H66 (both architectures) | native | 4,339 | 916 | 19.08 | 0.381 | +19.08 [+9.10, +29.67] | -0.714 [-1.490, +0.003] | gate better |
|  |  | cal-regret (a) | 3,423 | 145 | 3.02 | 0.083 | +3.02 [+0.12, +7.81]† | -1.011 [-1.699, -0.401] | other rule better |
|  |  | cal-few (a) | 3,175 | 22 | 0.46 | 0.100 | +0.46 [+0.00, +1.08] | -0.995 [-1.677, -0.399] | other rule better |
|  |  | cal-10% (a) | 3,900 | 478 | 9.96 | 0.125 | +9.96 [+2.62, +19.15] | -0.969 [-1.650, -0.365] | trade-off |
|  |  | ranking cut (a) | 2,203 | 0 | 0.00 | 1.086 | +0.00 [+0.00, +0.00] | -0.008 [-0.368, +0.303] | no resolved difference |
| SAR | Gate, D3 |  | 2,264 | 0 | 0.00 | 0.961 |  |  |  |
|  | Point rule |  | 3,399 | 136 | 2.83 | 0.063 | +2.83 [+0.40, +6.27]† | -0.898 [-1.454, -0.399] | other rule better |
|  | TTA/ALine-style, set H66 (both architectures) | native | 4,358 | 957 | 19.94 | 0.465 | +19.94 [+11.35, +29.00] | -0.496 [-1.143, +0.102] | gate better |
|  |  | cal-regret (a) | 3,326 | 120 | 2.50 | 0.102 | +2.50 [+0.94, +4.73] | -0.859 [-1.408, -0.368] | trade-off |
|  |  | cal-few (a) | 2,752 | 14 | 0.29 | 0.338 | +0.29 [+0.04, +0.62]† | -0.623 [-1.175, -0.164] | other rule better |
|  |  | cal-10% (a) | 3,852 | 454 | 9.46 | 0.171 | +9.46 [+3.33, +16.48] | -0.790 [-1.340, -0.300] | trade-off |
|  |  | ranking cut (a) | 2,264 | 0 | 0.00 | 0.965 | +0.00 [+0.00, +0.00] | +0.004 [-0.349, +0.289] | no resolved difference |

### ResNet-18: TTA/ALine-style with both architectures in one set (gate D1)

Stream seeds [0, 1, 2, 3, 4]. The rows of the gate are those of all analysed stream seeds; the differences use the same stream seeds on both sides.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D1 |  | 2,379 | 2 | 0.04 | 0.152 |  |  |  |
|  | Point rule |  | 2,725 | 82 | 1.71 | 0.037 | +1.67 [+0.56, +2.98] | -0.114 [-0.197, -0.045] | trade-off |
|  | TTA/ALine-style, set H66 (both architectures) | cal-regret (b) | 2,587 | 62 | 1.29 | 0.083 | +1.25 [+0.04, +2.75]† | -0.068 [-0.143, -0.014]† | no resolved difference |
|  |  | cal-few (b) | 2,415 | 12 | 0.25 | 0.134 | +0.21 [-0.04, +0.52] | -0.018 [-0.074, +0.033] | no resolved difference |
|  |  | cal-10% (b) | 3,002 | 307 | 6.40 | 0.162 | +6.35 [+3.12, +9.83] | +0.010 [-0.104, +0.127] | gate better |
|  |  | ranking cut (b) | 2,379 | 5 | 0.10 | 0.154 | +0.06 [-0.06, +0.23] | +0.002 [-0.060, +0.070] | no resolved difference |
| EATA | Gate, D1 |  | 3,063 | 3 | 0.06 | 0.127 |  |  |  |
|  | Point rule |  | 3,460 | 106 | 2.21 | 0.032 | +2.15 [+0.31, +4.52]† | -0.095 [-0.231, -0.005]† | no resolved difference |
|  | TTA/ALine-style, set H66 (both architectures) | cal-regret (b) | 3,526 | 144 | 3.00 | 0.035 | +2.94 [+0.27, +7.56]† | -0.092 [-0.248, +0.019] | no resolved difference |
|  |  | cal-few (b) | 3,127 | 10 | 0.21 | 0.110 | +0.15 [+0.00, +0.31] | -0.017 [-0.055, +0.009] | no resolved difference |
|  |  | cal-10% (b) | 3,811 | 394 | 8.21 | 0.097 | +8.15 [+2.04, +15.35] | -0.030 [-0.204, +0.098] | gate better |
|  |  | ranking cut (b) | 3,063 | 6 | 0.12 | 0.134 | +0.06 [+0.00, +0.17] | +0.008 [-0.027, +0.042] | no resolved difference |
| SAR | Gate, D1 |  | 2,977 | 2 | 0.04 | 0.154 |  |  |  |
|  | Point rule |  | 3,388 | 92 | 1.92 | 0.033 | +1.88 [+0.46, +3.67] | -0.120 [-0.242, -0.038]† | gate better |
|  | TTA/ALine-style, set H66 (both architectures) | cal-regret (b) | 3,401 | 131 | 2.73 | 0.079 | +2.69 [+1.02, +5.02] | -0.075 [-0.196, +0.005] | gate better |
|  |  | cal-few (b) | 2,735 | 10 | 0.21 | 0.351 | +0.17 [+0.02, +0.33]† | +0.197 [+0.038, +0.388]† | no resolved difference |
|  |  | cal-10% (b) | 3,778 | 392 | 8.17 | 0.150 | +8.12 [+3.10, +13.77] | -0.004 [-0.152, +0.097] | gate better |
|  |  | ranking cut (b) | 2,977 | 28 | 0.58 | 0.189 | +0.54 [+0.15, +1.00] | +0.035 [-0.002, +0.077] | gate better |

### VGG-16 with batch normalization: TTA/ALine-style with both architectures in one set (gate D3)

Stream seeds [0, 1, 2, 3, 4]. The rows of the gate are those of all analysed stream seeds; the differences use the same stream seeds on both sides.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D3 |  | 2,137 | 0 | 0.00 | 0.548 |  |  |  |
|  | Point rule |  | 2,976 | 161 | 3.35 | 0.066 | +3.35 [+1.04, +6.60] | -0.481 [-0.828, -0.164] | trade-off |
|  | TTA/ALine-style, set H66 (both architectures) | native | 3,689 | 766 | 15.96 | 0.434 | +15.96 [+7.38, +25.56] | -0.114 [-0.586, +0.368] | gate better |
|  |  | cal-regret (a) | 2,902 | 128 | 2.67 | 0.073 | +2.67 [+0.83, +4.81] | -0.475 [-0.814, -0.172] | trade-off |
|  |  | cal-few (a) | 2,534 | 17 | 0.35 | 0.178 | +0.35 [+0.00, +0.81] | -0.369 [-0.682, -0.101] | other rule better |
|  |  | cal-10% (a) | 3,289 | 375 | 7.81 | 0.157 | +7.81 [+3.35, +13.19] | -0.390 [-0.772, -0.036]† | gate better |
|  |  | ranking cut (a) | 2,137 | 0 | 0.00 | 0.510 | +0.00 [+0.00, +0.00] | -0.038 [-0.205, +0.115] | no resolved difference |
| EATA | Gate, D3 |  | 2,352 | 0 | 0.00 | 0.688 |  |  |  |
|  | Point rule |  | 3,385 | 174 | 3.62 | 0.051 | +3.62 [+0.23, +8.44]† | -0.636 [-1.152, -0.199] | other rule better |
|  | TTA/ALine-style, set H66 (both architectures) | native | 4,187 | 889 | 18.52 | 0.361 | +18.52 [+7.44, +30.90] | -0.327 [-0.921, +0.210] | gate better |
|  |  | cal-regret (a) | 3,309 | 173 | 3.60 | 0.083 | +3.60 [+0.04, +9.81]† | -0.605 [-1.138, -0.153] | other rule better |
|  |  | cal-few (a) | 3,085 | 84 | 1.75 | 0.111 | +1.75 [+0.00, +5.10] | -0.577 [-1.099, -0.144] | other rule better |
|  |  | cal-10% (a) | 3,751 | 453 | 9.44 | 0.125 | +9.44 [+2.21, +17.96] | -0.563 [-1.087, -0.119] | trade-off |
|  |  | ranking cut (a) | 2,352 | 0 | 0.00 | 0.685 | +0.00 [+0.00, +0.00] | -0.003 [-0.049, +0.048] | no resolved difference |
| SAR | Gate, D3 |  | 2,435 | 1 | 0.02 | 0.639 |  |  |  |
|  | Point rule |  | 3,402 | 120 | 2.50 | 0.037 | +2.48 [+0.25, +5.29]† | -0.602 [-1.082, -0.200] | other rule better |
|  | TTA/ALine-style, set H66 (both architectures) | native | 4,277 | 926 | 19.29 | 0.382 | +19.27 [+9.31, +30.08] | -0.258 [-0.830, +0.258] | gate better |
|  |  | cal-regret (a) | 3,325 | 148 | 3.08 | 0.076 | +3.06 [+0.25, +8.27]† | -0.563 [-1.055, -0.144] | other rule better |
|  |  | cal-few (a) | 3,008 | 41 | 0.85 | 0.145 | +0.83 [+0.02, +2.31]† | -0.494 [-0.976, -0.114]† | no resolved difference |
|  |  | cal-10% (a) | 3,798 | 450 | 9.38 | 0.133 | +9.35 [+2.60, +17.50] | -0.506 [-1.016, -0.074]† | gate better |
|  |  | ranking cut (a) | 2,435 | 0 | 0.00 | 0.644 | -0.02 [-0.06, +0.00] | +0.004 [-0.022, +0.031] | no resolved difference |

### VGG-16 with batch normalization: TTA/ALine-style with both architectures in one set (gate D1)

Stream seeds [0, 1, 2, 3, 4]. The rows of the gate are those of all analysed stream seeds; the differences use the same stream seeds on both sides.

| Candidate | Method | Rule | ADAPT | False ADAPT | % | Regret | False ADAPT, difference (% of cells) | Regret, difference (points) | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tent | Gate, D1 |  | 2,557 | 7 | 0.15 | 0.121 |  |  |  |
|  | Point rule |  | 2,956 | 108 | 2.25 | 0.037 | +2.10 [+0.88, +3.58] | -0.084 [-0.150, -0.021] | trade-off |
|  | TTA/ALine-style, set H66 (both architectures) | cal-regret (b) | 2,908 | 102 | 2.12 | 0.052 | +1.98 [+0.50, +3.77] | -0.070 [-0.123, -0.022] | trade-off |
|  |  | cal-few (b) | 2,511 | 11 | 0.23 | 0.187 | +0.08 [-0.23, +0.46] | +0.066 [-0.037, +0.226] | no resolved difference |
|  |  | cal-10% (b) | 3,229 | 318 | 6.62 | 0.117 | +6.48 [+2.88, +10.83] | -0.005 [-0.086, +0.097] | gate better |
|  |  | ranking cut (b) | 2,557 | 18 | 0.38 | 0.159 | +0.23 [-0.17, +0.71] | +0.037 [-0.046, +0.154] | no resolved difference |
| EATA | Gate, D1 |  | 3,004 | 14 | 0.29 | 0.095 |  |  |  |
|  | Point rule |  | 3,341 | 105 | 2.19 | 0.026 | +1.90 [+0.29, +3.96]† | -0.068 [-0.152, +0.003] | no resolved difference |
|  | TTA/ALine-style, set H66 (both architectures) | cal-regret (b) | 3,322 | 143 | 2.98 | 0.055 | +2.69 [+0.12, +7.33]† | -0.040 [-0.133, +0.056] | no resolved difference |
|  |  | cal-few (b) | 2,982 | 12 | 0.25 | 0.106 | -0.04 [-0.67, +0.46] | +0.012 [-0.058, +0.077] | no resolved difference |
|  |  | cal-10% (b) | 3,667 | 373 | 7.77 | 0.095 | +7.48 [+1.65, +14.85] | -0.000 [-0.122, +0.128] | gate better |
|  |  | ranking cut (b) | 3,004 | 12 | 0.25 | 0.091 | -0.04 [-0.60, +0.40] | -0.003 [-0.070, +0.053] | no resolved difference |
| SAR | Gate, D1 |  | 3,060 | 4 | 0.08 | 0.088 |  |  |  |
|  | Point rule |  | 3,357 | 85 | 1.77 | 0.025 | +1.69 [+0.25, +3.40]† | -0.064 [-0.122, -0.015] | other rule better |
|  | TTA/ALine-style, set H66 (both architectures) | cal-regret (b) | 3,366 | 149 | 3.10 | 0.063 | +3.02 [+0.42, +7.46]† | -0.025 [-0.092, +0.048] | no resolved difference |
|  |  | cal-few (b) | 2,958 | 11 | 0.23 | 0.146 | +0.15 [-0.06, +0.42] | +0.057 [-0.045, +0.180] | no resolved difference |
|  |  | cal-10% (b) | 3,717 | 379 | 7.90 | 0.105 | +7.81 [+1.98, +14.81] | +0.017 [-0.077, +0.123] | gate better |
|  |  | ranking cut (b) | 3,060 | 31 | 0.65 | 0.104 | +0.56 [-0.04, +1.56] | +0.015 [-0.056, +0.093] | no resolved difference |

