# Second benchmark, CIFAR-100-C: results

**NOT RUN, or not complete and so not analysed: R5, R5p, R2, R5x, R1a, R7, R3, R6, R2p, R7p, R2a, R7a**

Written by `analyze_cifar100c.py`; rules, limits and wording were fixed in PLAN.md before the run. All numbers are in `analysis.json`. This is not a blind test, and the authors chose the benchmark because it suits the method (PLAN.md, section 0).

## What was analysed

- ResNet-18 (`resnet18_s201`): stream seeds [0, 1, 2, 3, 4], 4,800 cells for each candidate; accuracy on held-out training images 75.7%, on clean test images 75.7%
- 744 files agree with the manifests of the zips.
- Part C (the deploy-or-keep rule): not confirmed in PLAN.md, so it was not computed.

Parts of the run that are not analysed:

- R5 (long streams, learning rate 0.001): not run
- R5p (long streams, POEM at the other five published learning rates): not run (3 of 5 jobs were complete; they are not analysed)
- R2 (grid, VGG-16, stream seeds 0 to 2): not run
- R5x (long streams, Tent, EATA and SAR at the other five rates, and batches of 4): not run
- R1a (AETTA, ResNet-18): not run
- R7 (grid, VGG-16, stream seeds 3 and 4): not run
- R3 (clean streams): not run
- R6 (POEM-style, replayed): not run
- R2p (POEM, one pass, VGG-16, stream seeds 0 to 2): not run
- R7p (POEM, one pass, VGG-16, stream seeds 3 and 4): not run
- R2a (AETTA, VGG-16, stream seeds 0 to 2): not run
- R7a (AETTA, VGG-16, stream seeds 3 and 4): not run

## Safety first, then the cost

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

## The eleven results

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

## Part A: the gate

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

## Part B: the published methods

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

## Part B: POEM as an adapter, and long streams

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

All other tables, also those of the second source model, are in `RESULTS_ALL_TABLES.md`.

## Number of comparisons for and against the gate

| Source model | Table | Comparison | gate better | other rule better | trade-off | no resolved difference |
|---|---|---|---:|---:|---:|---:|
| ResNet-18 | main | favours the gate (gate D1) | 92 | 0 | 0 | 40 |
| ResNet-18 | main | unseen type (gate D3) | 16 | 0 | 5 | 3 |
| ResNet-18 | main | main, unseen type (gate D3) | 61 | 19 | 12 | 49 |
| ResNet-18 | main | main, types represented (gate D1) | 96 | 1 | 0 | 44 |
| ResNet-18 | main | sensitivity (gate D1-group) | 90 | 1 | 0 | 41 |
| ResNet-18 | second | favours the gate (gate D1) | 102 | 0 | 0 | 42 |
| ResNet-18 | second | unseen type (gate D3) | 28 | 0 | 5 | 3 |
| ResNet-18 | second | main, unseen type (gate D3) | 59 | 22 | 15 | 48 |
| ResNet-18 | second | main, types represented (gate D1) | 86 | 0 | 0 | 58 |
| ResNet-18 | second | sensitivity (gate D1-group) | 85 | 1 | 0 | 58 |

The intervals are pointwise and not adjusted for their number.

## Checks and observations

- NVIDIA RTX PRO 6000 Blackwell Server Edition, torch 2.14.1+cu130: 14,400 cells
- resnet18_s201, session 2df4e2da: 14,400 cells
- ResNet-18, Tent: 2,088 of 4,800 cells with B <= 0; 0 with a feature that is not finite; 0 with update norm 0 (0 because no image passed the entropy limit in any step)
- ResNet-18, EATA: 1,377 of 4,800 cells with B <= 0; 0 with a feature that is not finite; 45 with update norm 0 (45 because no image passed the entropy limit in any step)
- ResNet-18, SAR: 1,399 of 4,800 cells with B <= 0; 0 with a feature that is not finite; 290 with update norm 0 (45 because no image passed the entropy limit in any step)
- ResNet-18, POEM: 1,292 of 4,800 cells with B <= 0; 0 with a feature that is not finite; 3600 with update norm 0 (0 because no image passed the entropy limit in any step)
- ResNet-18, POEM, basic loss: 308 of 1,200 cells with B <= 0; 0 with a feature that is not finite; 0 with update norm 0 (0 because no image passed the entropy limit in any step)

Accuracy of the frozen model, ResNet-18 (%), severity 1 / 5: gaussian noise 43.9 / 8.9; shot noise 55.2 / 10.8; impulse noise 55.4 / 5.6; defocus blur 75.0 / 30.5; glass blur 23.5 / 21.8; motion blur 66.8 / 40.5; zoom blur 62.9 / 38.5; snow 65.9 / 44.7; frost 66.0 / 34.2; fog 74.7 / 37.8; brightness 75.4 / 63.2; contrast 74.2 / 14.3; elastic transform 66.8 / 49.5; pixelate 71.2 / 23.8; jpeg compression 60.9 / 43.1.
