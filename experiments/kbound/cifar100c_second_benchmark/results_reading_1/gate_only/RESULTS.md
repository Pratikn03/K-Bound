# Second benchmark, CIFAR-100-C: results

**PART A ONLY: the published methods are not computed in this reading**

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

All other tables, also those of the second source model, are in `RESULTS_ALL_TABLES.md`.

## Number of comparisons for and against the gate

| Source model | Table | Comparison | gate better | other rule better | trade-off | no resolved difference |
|---|---|---|---:|---:|---:|---:|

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
