# Findings, S7: the radius for an unseen corruption type

Retrospective. Added in revision, after the primary results were known and after an exploratory scratch computation of the same
quantities had been seen. One source checkpoint; the five seeds are stream seeds. The design is in the script's docstring; according to
the author it was written before the first run and not changed afterwards (the folder was not under version control, so this cannot be checked).
An independent rerun of a copy gave an identical JSON file, and an independent leakage check found none.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s7_unseen_type_designs.py --workers 6

Output: `results/s7_unseen_type_designs.json`. Run time 205 s with 6 workers (macOS/arm64, Python 3.11.14, numpy 2.3.5, scipy 1.17.1,
scikit-learn 1.9.0). Regrets and gaps are in percentage points (pp).

## Design

- P1: canonical CIFAR-10-C grid, 6 corruption types, 2,160 cells per candidate.
- P2: 15-type CIFAR-10-C grid, 1,350 cells per candidate, one harsher setting: learning rate 0.004, 50 steps, batch size 16
  (from the run manifests). **P2 comes from an exploratory campaign over several datasets in which results favourable to the method
  were being sought.** The operating point was chosen by the project. Its protocol names nine datasets: cifar10c_stress, imagenetc,
  camelyon17, iwildcam, officehome, rxrx1, pacs_4splits, cifar10_1, imagenet_r. Folders under `win_hunt_v5`: cifar101_aggr,
  cifar10c_aggr, imagenetc_aggr, imagenetc_aggr_1pct, pacs_aggr, rxrx1_aggr, plus the file officehome_splits.json; sibling folders
  win_hunt_v5_imagenetc_ms and win_hunt_v5_iwildcam. Only cifar10c_aggr is analysed here.
- **Other datasets of that campaign**, according to the project's records and not recomputed here: CIFAR-10.1, RxRx1 and iWildCam ended level
  with always freeze; PACS showed no advantage over always freeze; the stored ImageNet-C SAR advantage did not survive a disjoint radius
  (0.0335 against 0.0319 for always freeze). No run was found for the remaining named datasets. The campaign's protocol requires every
  dataset's outcome to be reported, so any P2 result must carry this.
- **The SAR configuration of P2 is not the reference one** (layer 4 is not frozen; learning rate 0.004), and 89% of its cells are harmful. The large gap
  to always adapt (+19.081 pp) reflects a configuration that breaks SAR and must be quoted with this statement.
- D1 random cells: stored canonical arrays on P1, canonical cross-fit on P2. The scored type is seen in fitting and calibration.
- D2 type held out, radius from seen types: 30% of the other types' condition groups calibrate, the rest fit.
- D3 type held out, radius from held-out types: residuals on each other type u from a model fitted without t and u, pooled over u;
  final predictor fitted on all types except t. This is cross-validation and has no exact finite-sample guarantee.
- D3b disjoint type split: 3 fitting and 2 calibration types (P1), 9 and 5 (P2); 20 random divisions.
- All designs are per stream seed, then pooled. Same regressor and alpha = 0.10 throughout.
- D2 and D3 differ in more than the source of the radius: the final predictor of D3 is fitted on more cells (360 against 252 on P1,
  252 against 176 on P2).

## 1. Reproduction check (P1)

e1's own code, run here, against its stored results (scikit-learn 1.8.0, numpy 2.4.4). The published 50-61% is shared/family/B.

| Candidate | e1 variant | Inclusion %: stored, here | Regret: stored, here | ADAPT/FREEZE/ABSTAIN: stored, here |
|---|---|---|---|---|
| Tent | primary/family/A | 63.19, 63.47 | 0.2002, 0.1964 | 1083/330/747, 1085/331/744 |
| Tent | shared/family/B | 60.69, 60.69 | 0.2150, 0.2150 | 1073/335/752, 1073/335/752 |
| EATA | primary/family/A | 59.31, 59.21 | 0.1594, 0.1646 | 1217/115/828, 1212/117/831 |
| EATA | shared/family/B | 54.35, 54.44 | 0.1538, 0.1538 | 1217/101/842, 1217/101/842 |
| SAR | primary/family/A | 46.99, 46.94 | 0.1831, 0.1862 | 1415/0/745, 1407/0/753 |
| SAR | shared/family/B | 50.51, 49.54 | 0.1286, 0.1330 | 1493/0/667, 1485/0/675 |

Inclusion differs by at most 1.0 point. D2 below follows the stated design (per seed, split by condition group) and is a third
variant: 65.4 / 59.3 / 50.8% for Tent / EATA / SAR against the published 60.7 / 54.4 / 50.5%. Its Tent value lies outside the published
range. Fixed policies and external gates on P1 equal the stored revision_r4 values exactly.

## 2. KGA under each design

| Panel | Design | Regret | ADAPT/FREEZE/ABSTAIN | False ADAPT | False FREEZE | Inclusion % | by type, min-max | Mean radius | Point rule: regret, false ADAPT |
|---|---|---|---|---|---|---|---|---|---|
| P1 Tent | D1 | 0.179 | 1094/334/732 | 0 | 0 | 90.5 | 81.1-96.1 | 0.0234 | 0.036, 88 |
| P1 Tent | D2 | 0.213 | 1079/314/767 | 3 | 1 | 65.4 | 48.6-95.6 | 0.0248 | 0.050, 90 |
| P1 Tent | D3 | 0.576 | 899/6/1255 | 0 | 0 | 88.1 | 50.3-100.0 | 0.0939 | 0.049, 102 |
| P1 EATA | D1 | 0.160 | 1207/118/835 | 0 | 1 | 90.6 | 84.2-98.1 | 0.0193 | 0.027, 70 |
| P1 EATA | D2 | 0.171 | 1206/110/844 | 1 | 2 | 59.3 | 30.6-88.1 | 0.0193 | 0.030, 75 |
| P1 EATA | D3 | 0.854 | 883/0/1277 | 0 | 0 | 88.1 | 50.3-100.0 | 0.1037 | 0.025, 64 |
| P1 SAR | D1 | 0.166 | 1430/0/730 | 1 | 0 | 89.5 | 80.3-97.2 | 0.0140 | 0.029, 142 |
| P1 SAR | D2 | 0.160 | 1436/0/724 | 0 | 0 | 50.8 | 26.1-76.1 | 0.0147 | 0.031, 137 |
| P1 SAR | D3 | 1.345 | 867/0/1293 | 0 | 0 | 91.7 | 50.0-100.0 | 0.1385 | 0.031, 137 |
| P2 Tent | D1 | 0.177 | 691/241/418 | 0 | 1 | 90.6 | 72.2-98.9 | 0.0300 | 0.046, 29 |
| P2 Tent | D2 | 0.206 | 676/196/478 | 0 | 1 | 83.2 | 36.7-97.8 | 0.0321 | 0.075, 47 |
| P2 Tent | D3 | 0.249 | 659/123/568 | 0 | 0 | 89.9 | 35.6-100.0 | 0.0401 | 0.065, 42 |
| P2 EATA | D1 | 0.251 | 850/30/470 | 0 | 0 | 90.5 | 74.4-98.9 | 0.0275 | 0.023, 29 |
| P2 EATA | D2 | 0.265 | 852/23/475 | 0 | 0 | 81.9 | 30.0-97.8 | 0.0278 | 0.029, 37 |
| P2 EATA | D3 | 0.499 | 757/3/590 | 0 | 0 | 89.9 | 34.4-100.0 | 0.0410 | 0.029, 38 |
| P2 SAR | D1 | 0.188 | 86/1155/109 | 4 | 7 | 89.1 | 68.9-98.9 | 0.0431 | 0.088, 12 |
| P2 SAR | D2 | 0.217 | 72/1159/119 | 1 | 2 | 85.6 | 64.4-100.0 | 0.0449 | 0.067, 6 |
| P2 SAR | D3 | 0.269 | 57/1146/147 | 0 | 2 | 90.7 | 67.8-100.0 | 0.0517 | 0.049, 11 |

- D3 raises pooled inclusion to 88.1-91.7% on all six panels. It does **not** give about 90% on every type. The lowest type is
  contrast on P1 (50.0-50.3%, under all three candidates), glass blur on P2 Tent and EATA (35.6%, 34.4%; hardly changed from D2) and
  contrast on P2 SAR (67.8%). On P1 the other types are mostly at 99-100%, so the pooled value averages over- and under-coverage.
- D3 made no false ADAPT on any panel, and 2 false FREEZE (P2 SAR). This does not hold for D3b, where single divisions have up to 9 (P1 Tent), 4 (P2 Tent) and 2 (P1 EATA).
- D3 has higher regret than D1 and D2 on all six panels. The rise is large on P1 (Tent 0.213 to 0.576, EATA 0.171 to 0.854, SAR
  0.160 to 1.345, from D2 to D3) and smaller on P2 (0.206 to 0.249, 0.265 to 0.499, 0.217 to 0.269).
- Under-coverage in D2 is milder with 15 types (81.9-85.6%) than with 6 (50.8-65.4%). The panels also differ in adapter setting and
  grid, so this is not a clean comparison of the number of types.
- The point rule has lower regret than KGA under every design on every panel, at the cost of 6-142 false ADAPT.

D3b, mean [min, max] over 20 divisions (sensitivity ranges, not confidence intervals):

| Panel | Regret | ADAPT | FREEZE | ABSTAIN | False ADAPT | False FREEZE | Inclusion % | Lowest type % | Highest type % | Mean radius | Point rule regret | Point rule false ADAPT | Divisions below always adapt / always freeze |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 Tent | 1.414 [0.520, 4.062] | 815 [548, 951] | 41 [0, 103] | 1304 [1143, 1565] | 1.8 [0.0, 9.0] | 0.0 [0.0, 0.0] | 85.0 [77.5, 91.9] | 50.3 [49.2, 51.9] | 100.0 [100.0, 100.0] | 0.101 [0.064, 0.161] | 0.065 [0.044, 0.127] | 93 [82, 120] | 7/20, 20/20 |
| P1 EATA | 1.523 [0.655, 4.200] | 845 [599, 966] | 6 [0, 25] | 1309 [1192, 1540] | 0.2 [0.0, 2.0] | 0.0 [0.0, 0.0] | 85.0 [70.2, 91.8] | 49.4 [35.8, 51.7] | 100.0 [100.0, 100.0] | 0.109 [0.077, 0.171] | 0.044 [0.031, 0.076] | 86 [53, 122] | 0/20, 20/20 |
| P1 SAR | 2.106 [0.950, 5.963] | 861 [549, 1057] | 0 [0, 0] | 1299 [1103, 1611] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 84.3 [71.5, 91.7] | 48.5 [20.6, 50.0] | 100.0 [100.0, 100.0] | 0.127 [0.092, 0.183] | 0.033 [0.030, 0.036] | 157 [130, 204] | 0/20, 20/20 |
| P2 Tent | 0.339 [0.231, 0.560] | 638 [587, 662] | 89 [32, 141] | 622 [561, 722] | 0.3 [0.0, 4.0] | 0.1 [0.0, 1.0] | 89.4 [86.8, 96.0] | 47.3 [23.3, 66.7] | 100.0 [100.0, 100.0] | 0.048 [0.042, 0.060] | 0.072 [0.056, 0.090] | 48 [37, 67] | 20/20, 20/20 |
| P2 EATA | 0.584 [0.450, 0.894] | 737 [652, 786] | 3 [0, 10] | 610 [562, 698] | 0.1 [0.0, 1.0] | 0.0 [0.0, 0.0] | 89.4 [86.0, 95.5] | 45.9 [18.9, 66.7] | 100.0 [100.0, 100.0] | 0.050 [0.043, 0.066] | 0.032 [0.026, 0.041] | 37 [26, 46] | 0/20, 20/20 |
| P2 SAR | 0.416 [0.303, 0.567] | 36 [24, 53] | 1140 [1105, 1164] | 174 [141, 217] | 0.1 [0.0, 1.0] | 3.6 [0.0, 13.0] | 90.0 [86.4, 93.5] | 64.7 [58.9, 71.1] | 99.9 [98.9, 100.0] | 0.064 [0.055, 0.076] | 0.112 [0.040, 0.191] | 7 [1, 15] | 20/20, 20/20 |

D3b is less favourable than D3 in regret on every panel. On P1 its inclusion averages 84-85% and falls to 70% in the worst division.

## 3. Comparators: regret (ADAPT count; false ADAPT count)

| Comparator | P1 Tent | P1 EATA | P1 SAR | P2 Tent | P2 EATA | P2 SAR |
|---|---|---|---|---|---|---|
| always adapt | 0.798 (2160; 721) | 0.328 (2160; 559) | 0.034 (2160; 224) | 1.135 (1350; 505) | 0.291 (1350; 260) | 19.350 (1350; 1206) |
| always freeze | 12.394 (0; 0) | 13.134 (0; 0) | 14.047 (0; 0) | 8.386 (0; 0) | 10.457 (0; 0) | 0.955 (0; 0) |
| confidence gate | 0.795 (1834; 541) | 0.270 (1613; 243) | 0.382 (1224; 0) | 1.131 (1349; 504) | 0.163 (1260; 174) | 0.529 (19; 1) |
| entropy gate | 0.812 (1812; 537) | 0.301 (1587; 240) | 0.571 (1139; 0) | 1.135 (1350; 505) | 0.172 (1265; 180) | 0.511 (19; 0) |
| drift kl gate | 12.394 (0; 0) | 13.134 (0; 0) | 10.559 (900; 221) | 8.386 (0; 0) | 10.457 (0; 0) | 0.955 (0; 0) |
| atc style gate | 0.350 (1467; 240) | 0.198 (1443; 113) | 0.881 (1081; 0) | 1.131 (1349; 504) | 0.147 (1249; 164) | 0.529 (19; 1) |
| tuned: confidence_drop | 1.024 (1583; 509) | 0.434 (1649; 338) | 0.036 (2155; 224) | 0.201 (865; 82) | 0.090 (1107; 68) | 0.529 (19; 1) |
| tuned: entropy_drop | 1.118 (1769; 612) | 0.399 (1759; 387) | 0.035 (2060; 178) | 0.141 (846; 59) | 0.092 (1131; 79) | 0.654 (70; 31) |
| tuned: marginal_KL | 0.795 (1123; 156) | 0.264 (1292; 65) | 0.035 (1847; 67) | 0.413 (863; 123) | 0.218 (1139; 118) | 0.292 (176; 50) |
| tuned: pbal_drop | 0.052 (1427; 77) | 0.029 (1581; 70) | 0.026 (1948; 106) | 0.076 (820; 37) | 0.079 (1079; 47) | 0.493 (93; 33) |

- The drift/KL gate never adapts on five of the six panels, where it equals always freeze.
- On P2 Tent all four external gates collapse to a fixed policy: the entropy gate adapts on every cell, the confidence and ATC-style
  gates on all but one, and the drift/KL gate on none. "Below each external gate" there says little beyond "below both fixed policies".
- The tuned thresholds use outcomes of the other types from all five seeds; KGA uses one seed at a time. The four features were
  chosen with knowledge of earlier results.

## 4. Which sentences the numbers support

| Sentence (design D3) | P1 Tent | P1 EATA | P1 SAR | P2 Tent | P2 EATA | P2 SAR |
|---|---|---|---|---|---|---|
| inclusion on an unseen type was X% (range over types) | 88.1 (50.3-100.0) | 88.1 (50.3-100.0) | 91.7 (50.0-100.0) | 89.9 (35.6-100.0) | 89.9 (34.4-100.0) | 90.7 (67.8-100.0) |
| KGA made n false adaptations | 0 of 899 ADAPT | 0 of 883 ADAPT | 0 of 867 ADAPT | 0 of 659 ADAPT | 0 of 757 ADAPT | 0 of 57 ADAPT |
| regret below or above always-adapt; does the interval exclude zero? | below; types no, conditions yes | above; types no, conditions yes | above; types yes, conditions yes | below; types yes, conditions yes | above; types no, conditions yes | below; types yes, conditions yes |
| below both fixed policies with both intervals excluding zero | types NO, conditions yes | types NO, conditions NO | types NO, conditions NO | types yes, conditions yes | types NO, conditions NO | types yes, conditions yes |
| below each of the four external gates | NO: above atc style gate | NO: above confidence gate, entropy gate, atc style gate | NO: above confidence gate, entropy gate, atc style gate | yes; type interval excludes zero for 4/4, condition for 4/4 | NO: above confidence gate, entropy gate, atc style gate | yes; type interval excludes zero for 1/4, condition for 4/4 |
| a tuned one-feature threshold had lower regret than KGA (types*: type interval excludes zero) | yes: pbal_drop (types*) | yes: confidence_drop, entropy_drop, marginal_KL, pbal_drop (types*) | yes: confidence_drop (types*), entropy_drop (types*), marginal_KL (types*), pbal_drop (types*) | yes: confidence_drop, entropy_drop, pbal_drop (types*) | yes: confidence_drop (types*), entropy_drop (types*), marginal_KL (types*), pbal_drop (types*) | NO: none of the four |
| the point rule had lower regret than each external gate with the type held out | yes; type interval excludes zero for 4/4, condition for 4/4 | yes; type interval excludes zero for 4/4, condition for 4/4 | yes; type interval excludes zero for 4/4, condition for 4/4 | yes; type interval excludes zero for 4/4, condition for 4/4 | yes; type interval excludes zero for 4/4, condition for 4/4 | yes; type interval excludes zero for 4/4, condition for 4/4 |

P1 Tent against always adapt under D3: gap +0.221; types [-0.742, +0.945]; conditions [+0.014, +0.433]. If the two repeats of a
condition are also kept together the interval is [-0.069, +0.518], so the condition result is not stable.

## 5. Gaps under D3: comparator regret minus KGA regret

Positive favours KGA. `*`: the 95% interval excludes zero. Pointwise, not adjusted for multiplicity. "Fragile": the lower end is above zero with this
bootstrap seed but with only 1 of 20 others (independent check), so it must not be quoted as excluding zero.

| Panel | Comparator | Gap | 95%, types | 95%, conditions | Types positive |
|---|---|---|---|---|---|
| P1 Tent | always adapt | +0.221 | [-0.742, +0.945] | [+0.014, +0.433]* | 4/6 |
| P1 Tent | always freeze | +11.818 | [+6.001, +17.424]* | [+10.351, +13.322]* | 5/6 |
| P1 Tent | confidence gate | +0.219 | [-0.730, +0.881] | [+0.017, +0.424]* | 4/6 |
| P1 Tent | entropy gate | +0.235 | [-0.712, +0.885] | [+0.034, +0.441]* | 4/6 |
| P1 Tent | drift kl gate | +11.818 | [+6.001, +17.424]* | [+10.351, +13.322]* | 5/6 |
| P1 Tent | atc style gate | -0.226 | [-0.919, +0.199] | [-0.375, -0.078]* | 4/6 |
| P1 Tent | tuned: confidence_drop | +0.448 | [-0.048, +0.808] | [+0.299, +0.602]* | 5/6 |
| P1 Tent | tuned: entropy_drop | +0.542 | [+0.000, +0.920] (fragile) | [+0.384, +0.705]* | 5/6 |
| P1 Tent | tuned: marginal_KL | +0.219 | [+0.111, +0.323]* | [+0.140, +0.306]* | 5/6 |
| P1 Tent | tuned: pbal_drop | -0.524 | [-1.176, -0.024]* | [-0.657, -0.399]* | 0/6 |
| P1 Tent | point rule | -0.527 | [-1.178, -0.023]* | [-0.660, -0.403]* | 1/6 |
| P1 EATA | always adapt | -0.526 | [-1.447, +0.284] | [-0.702, -0.349]* | 3/6 |
| P1 EATA | always freeze | +12.280 | [+6.177, +18.161]* | [+10.759, +13.828]* | 5/6 |
| P1 EATA | confidence gate | -0.584 | [-1.465, +0.126] | [-0.750, -0.419]* | 3/6 |
| P1 EATA | entropy gate | -0.553 | [-1.408, +0.139] | [-0.717, -0.388]* | 3/6 |
| P1 EATA | drift kl gate | +12.280 | [+6.177, +18.161]* | [+10.759, +13.828]* | 5/6 |
| P1 EATA | atc style gate | -0.656 | [-1.423, -0.012]* | [-0.814, -0.500]* | 3/6 |
| P1 EATA | tuned: confidence_drop | -0.420 | [-1.132, +0.206] | [-0.572, -0.270]* | 3/6 |
| P1 EATA | tuned: entropy_drop | -0.455 | [-1.254, +0.243] | [-0.617, -0.292]* | 3/6 |
| P1 EATA | tuned: marginal_KL | -0.590 | [-1.355, +0.018] | [-0.743, -0.437]* | 3/6 |
| P1 EATA | tuned: pbal_drop | -0.825 | [-1.632, -0.139]* | [-0.977, -0.677]* | 1/6 |
| P1 EATA | point rule | -0.829 | [-1.632, -0.144]* | [-0.981, -0.682]* | 1/6 |
| P1 SAR | always adapt | -1.312 | [-2.215, -0.443]* | [-1.497, -1.129]* | 0/6 |
| P1 SAR | always freeze | +12.702 | [+6.370, +18.848]* | [+11.130, +14.319]* | 5/6 |
| P1 SAR | confidence gate | -0.963 | [-1.783, -0.242]* | [-1.138, -0.792]* | 0/6 |
| P1 SAR | entropy gate | -0.774 | [-1.380, -0.242]* | [-0.925, -0.627]* | 0/6 |
| P1 SAR | drift kl gate | +9.214 | [+2.066, +17.582]* | [+7.611, +10.863]* | 3/6 |
| P1 SAR | atc style gate | -0.464 | [-0.836, -0.134]* | [-0.684, -0.230]* | 0/6 |
| P1 SAR | tuned: confidence_drop | -1.309 | [-2.215, -0.440]* | [-1.495, -1.127]* | 0/6 |
| P1 SAR | tuned: entropy_drop | -1.310 | [-2.215, -0.440]* | [-1.495, -1.128]* | 0/6 |
| P1 SAR | tuned: marginal_KL | -1.310 | [-2.215, -0.440]* | [-1.496, -1.128]* | 0/6 |
| P1 SAR | tuned: pbal_drop | -1.319 | [-2.219, -0.453]* | [-1.504, -1.137]* | 0/6 |
| P1 SAR | point rule | -1.314 | [-2.216, -0.447]* | [-1.499, -1.133]* | 0/6 |
| P2 Tent | always adapt | +0.886 | [+0.398, +1.415]* | [+0.662, +1.116]* | 12/15 |
| P2 Tent | always freeze | +8.137 | [+5.203, +11.067]* | [+6.900, +9.410]* | 13/15 |
| P2 Tent | confidence gate | +0.882 | [+0.398, +1.404]* | [+0.660, +1.111]* | 12/15 |
| P2 Tent | entropy gate | +0.886 | [+0.398, +1.415]* | [+0.662, +1.116]* | 12/15 |
| P2 Tent | drift kl gate | +8.137 | [+5.203, +11.067]* | [+6.900, +9.410]* | 13/15 |
| P2 Tent | atc style gate | +0.882 | [+0.398, +1.404]* | [+0.660, +1.111]* | 12/15 |
| P2 Tent | tuned: confidence_drop | -0.048 | [-0.232, +0.123] | [-0.140, +0.043] | 5/15 |
| P2 Tent | tuned: entropy_drop | -0.108 | [-0.259, +0.029] | [-0.185, -0.034]* | 3/15 |
| P2 Tent | tuned: marginal_KL | +0.164 | [-0.029, +0.395] | [+0.078, +0.255]* | 9/15 |
| P2 Tent | tuned: pbal_drop | -0.173 | [-0.312, -0.045]* | [-0.248, -0.106]* | 4/15 |
| P2 Tent | point rule | -0.184 | [-0.327, -0.056]* | [-0.261, -0.114]* | 4/15 |
| P2 EATA | always adapt | -0.209 | [-0.463, +0.039] | [-0.354, -0.068]* | 6/15 |
| P2 EATA | always freeze | +9.957 | [+6.640, +13.190]* | [+8.579, +11.370]* | 14/15 |
| P2 EATA | confidence gate | -0.336 | [-0.536, -0.141]* | [-0.463, -0.217]* | 3/15 |
| P2 EATA | entropy gate | -0.327 | [-0.526, -0.131]* | [-0.455, -0.208]* | 3/15 |
| P2 EATA | drift kl gate | +9.957 | [+6.640, +13.190]* | [+8.579, +11.370]* | 14/15 |
| P2 EATA | atc style gate | -0.352 | [-0.547, -0.161]* | [-0.478, -0.237]* | 2/15 |
| P2 EATA | tuned: confidence_drop | -0.409 | [-0.586, -0.223]* | [-0.525, -0.301]* | 2/15 |
| P2 EATA | tuned: entropy_drop | -0.407 | [-0.586, -0.221]* | [-0.524, -0.299]* | 3/15 |
| P2 EATA | tuned: marginal_KL | -0.281 | [-0.483, -0.089]* | [-0.403, -0.166]* | 5/15 |
| P2 EATA | tuned: pbal_drop | -0.420 | [-0.587, -0.254]* | [-0.527, -0.321]* | 3/15 |
| P2 EATA | point rule | -0.470 | [-0.636, -0.302]* | [-0.580, -0.370]* | 0/15 |
| P2 SAR | always adapt | +19.081 | [+15.672, +22.342]* | [+17.812, +20.372]* | 15/15 |
| P2 SAR | always freeze | +0.686 | [+0.068, +1.631]* | [+0.315, +1.151]* | 6/15 |
| P2 SAR | confidence gate | +0.259 | [-0.006, +0.660] | [+0.113, +0.432]* | 4/15 |
| P2 SAR | entropy gate | +0.242 | [-0.018, +0.634] | [+0.101, +0.409]* | 3/15 |
| P2 SAR | drift kl gate | +0.686 | [+0.068, +1.631]* | [+0.315, +1.151]* | 6/15 |
| P2 SAR | atc style gate | +0.259 | [-0.006, +0.660] | [+0.113, +0.432]* | 4/15 |
| P2 SAR | tuned: confidence_drop | +0.259 | [-0.006, +0.660] | [+0.113, +0.432]* | 4/15 |
| P2 SAR | tuned: entropy_drop | +0.385 | [+0.140, +0.673]* | [+0.242, +0.545]* | 9/15 |
| P2 SAR | tuned: marginal_KL | +0.023 | [-0.360, +0.509] | [-0.165, +0.236] | 3/15 |
| P2 SAR | tuned: pbal_drop | +0.223 | [-0.085, +0.636] | [+0.061, +0.419]* | 5/15 |
| P2 SAR | point rule | -0.221 | [-0.462, -0.023]* | [-0.336, -0.117]* | 3/15 |

## 6. Gaps under D1 and D2: comparator regret minus KGA regret

Intervals by corruption type; condition intervals are in the JSON.

| Panel | Comparator | D1: gap, 95% types; types positive | D2: gap, 95% types; types positive |
|---|---|---|---|
| P1 Tent | always adapt | +0.618 [+0.235, +0.954]*; 5/6 | +0.585 [+0.172, +0.954]*; 5/6 |
| P1 Tent | always freeze | +12.214 [+6.311, +17.767]*; 6/6 | +12.181 [+6.270, +17.742]*; 6/6 |
| P1 Tent | confidence gate | +0.616 [+0.253, +0.891]*; 5/6 | +0.583 [+0.194, +0.891]*; 5/6 |
| P1 Tent | entropy gate | +0.632 [+0.273, +0.896]*; 5/6 | +0.599 [+0.213, +0.896]*; 5/6 |
| P1 Tent | drift kl gate | +12.214 [+6.311, +17.767]*; 6/6 | +12.181 [+6.270, +17.742]*; 6/6 |
| P1 Tent | atc style gate | +0.171 [+0.011, +0.355]*; 5/6 | +0.138 [-0.026, +0.293]; 5/6 |
| P1 Tent | tuned: confidence_drop | +0.845 [+0.742, +0.953]*; 6/6 | +0.811 [+0.721, +0.912]*; 6/6 |
| P1 Tent | tuned: entropy_drop | +0.939 [+0.858, +1.010]*; 6/6 | +0.905 [+0.838, +0.970]*; 6/6 |
| P1 Tent | tuned: marginal_KL | +0.616 [+0.295, +1.092]*; 6/6 | +0.582 [+0.295, +1.033]*; 6/6 |
| P1 Tent | tuned: pbal_drop | -0.127 [-0.260, -0.017]*; 0/6 | -0.160 [-0.340, -0.017]*; 0/6 |
| P1 Tent | point rule | -0.144 [-0.306, -0.017]*; 2/6 | -0.162 [-0.349, -0.014]*; 2/6 |
| P1 EATA | always adapt | +0.167 [-0.129, +0.438]; 4/6 | +0.157 [-0.137, +0.438]; 4/6 |
| P1 EATA | always freeze | +12.973 [+6.901, +18.748]*; 6/6 | +12.963 [+6.892, +18.724]*; 6/6 |
| P1 EATA | confidence gate | +0.109 [-0.048, +0.239]; 4/6 | +0.099 [-0.063, +0.239]; 4/6 |
| P1 EATA | entropy gate | +0.140 [-0.001, +0.253]; 5/6 | +0.130 [-0.015, +0.252]; 4/6 |
| P1 EATA | drift kl gate | +12.973 [+6.901, +18.748]*; 6/6 | +12.963 [+6.892, +18.724]*; 6/6 |
| P1 EATA | atc style gate | +0.038 [-0.059, +0.106]; 5/6 | +0.027 [-0.063, +0.094]; 5/6 |
| P1 EATA | tuned: confidence_drop | +0.273 [+0.087, +0.433]*; 5/6 | +0.263 [+0.085, +0.403]*; 5/6 |
| P1 EATA | tuned: entropy_drop | +0.239 [+0.043, +0.401]*; 5/6 | +0.228 [+0.043, +0.389]*; 5/6 |
| P1 EATA | tuned: marginal_KL | +0.104 [+0.078, +0.123]*; 6/6 | +0.093 [+0.044, +0.124]*; 5/6 |
| P1 EATA | tuned: pbal_drop | -0.131 [-0.319, -0.016]*; 2/6 | -0.142 [-0.323, -0.027]*; 2/6 |
| P1 EATA | point rule | -0.133 [-0.318, -0.016]*; 1/6 | -0.141 [-0.322, -0.025]*; 2/6 |
| P1 SAR | always adapt | -0.133 [-0.279, -0.016]*; 2/6 | -0.126 [-0.281, -0.005]*; 2/6 |
| P1 SAR | always freeze | +13.881 [+8.003, +19.685]*; 6/6 | +13.887 [+8.036, +19.681]*; 6/6 |
| P1 SAR | confidence gate | +0.216 [+0.008, +0.495]*; 3/6 | +0.223 [+0.004, +0.527]*; 3/6 |
| P1 SAR | entropy gate | +0.405 [+0.008, +0.821]*; 3/6 | +0.412 [+0.004, +0.849]*; 3/6 |
| P1 SAR | drift kl gate | +10.393 [+2.977, +18.385]*; 6/6 | +10.399 [+2.983, +18.372]*; 6/6 |
| P1 SAR | atc style gate | +0.715 [+0.008, +1.484]*; 3/6 | +0.721 [+0.004, +1.491]*; 3/6 |
| P1 SAR | tuned: confidence_drop | -0.130 [-0.272, -0.016]*; 2/6 | -0.124 [-0.274, -0.005]*; 2/6 |
| P1 SAR | tuned: entropy_drop | -0.131 [-0.277, -0.014]*; 2/6 | -0.125 [-0.279, -0.003]*; 2/6 |
| P1 SAR | tuned: marginal_KL | -0.131 [-0.277, -0.013]*; 2/6 | -0.124 [-0.279, -0.002]*; 2/6 |
| P1 SAR | tuned: pbal_drop | -0.140 [-0.280, -0.026]*; 0/6 | -0.133 [-0.282, -0.016]*; 0/6 |
| P1 SAR | point rule | -0.137 [-0.279, -0.020]*; 1/6 | -0.128 [-0.282, -0.009]*; 0/6 |
| P2 Tent | always adapt | +0.958 [+0.481, +1.470]*; 12/15 | +0.929 [+0.449, +1.449]*; 12/15 |
| P2 Tent | always freeze | +8.209 [+5.274, +11.126]*; 14/15 | +8.180 [+5.245, +11.101]*; 13/15 |
| P2 Tent | confidence gate | +0.954 [+0.481, +1.461]*; 12/15 | +0.925 [+0.448, +1.436]*; 12/15 |
| P2 Tent | entropy gate | +0.958 [+0.481, +1.470]*; 12/15 | +0.929 [+0.449, +1.449]*; 12/15 |
| P2 Tent | drift kl gate | +8.209 [+5.274, +11.126]*; 14/15 | +8.180 [+5.245, +11.101]*; 13/15 |
| P2 Tent | atc style gate | +0.954 [+0.481, +1.461]*; 12/15 | +0.925 [+0.448, +1.436]*; 12/15 |
| P2 Tent | tuned: confidence_drop | +0.024 [-0.129, +0.176]; 6/15 | -0.004 [-0.175, +0.161]; 5/15 |
| P2 Tent | tuned: entropy_drop | -0.036 [-0.152, +0.069]; 5/15 | -0.064 [-0.200, +0.056]; 4/15 |
| P2 Tent | tuned: marginal_KL | +0.236 [+0.072, +0.445]*; 11/15 | +0.207 [+0.031, +0.425]*; 10/15 |
| P2 Tent | tuned: pbal_drop | -0.101 [-0.190, -0.015]*; 4/15 | -0.130 [-0.251, -0.020]*; 6/15 |
| P2 Tent | point rule | -0.131 [-0.226, -0.044]*; 3/15 | -0.131 [-0.254, -0.016]*; 4/15 |
| P2 EATA | always adapt | +0.040 [-0.133, +0.221]; 6/15 | +0.025 [-0.171, +0.228]; 6/15 |
| P2 EATA | always freeze | +10.206 [+6.892, +13.455]*; 15/15 | +10.191 [+6.900, +13.399]*; 15/15 |
| P2 EATA | confidence gate | -0.087 [-0.201, +0.028]; 4/15 | -0.102 [-0.234, +0.031]; 4/15 |
| P2 EATA | entropy gate | -0.078 [-0.190, +0.037]; 4/15 | -0.093 [-0.228, +0.040]; 4/15 |
| P2 EATA | drift kl gate | +10.206 [+6.892, +13.455]*; 15/15 | +10.191 [+6.900, +13.399]*; 15/15 |
| P2 EATA | atc style gate | -0.104 [-0.209, +0.002]; 4/15 | -0.118 [-0.243, +0.004]; 4/15 |
| P2 EATA | tuned: confidence_drop | -0.160 [-0.261, -0.060]*; 3/15 | -0.175 [-0.284, -0.068]*; 3/15 |
| P2 EATA | tuned: entropy_drop | -0.159 [-0.263, -0.056]*; 4/15 | -0.173 [-0.284, -0.064]*; 3/15 |
| P2 EATA | tuned: marginal_KL | -0.033 [-0.142, +0.073]; 7/15 | -0.047 [-0.179, +0.077]; 7/15 |
| P2 EATA | tuned: pbal_drop | -0.172 [-0.267, -0.078]*; 3/15 | -0.186 [-0.295, -0.080]*; 5/15 |
| P2 EATA | point rule | -0.228 [-0.323, -0.137]*; 1/15 | -0.237 [-0.338, -0.140]*; 1/15 |
| P2 SAR | always adapt | +19.162 [+15.807, +22.367]*; 15/15 | +19.133 [+15.744, +22.378]*; 15/15 |
| P2 SAR | always freeze | +0.767 [+0.100, +1.665]*; 5/15 | +0.738 [+0.087, +1.682]*; 7/15 |
| P2 SAR | confidence gate | +0.340 [-0.047, +0.891]; 4/15 | +0.311 [+0.000, +0.762]; 4/15 |
| P2 SAR | entropy gate | +0.323 [-0.066, +0.868]; 4/15 | +0.294 [-0.011, +0.733]; 3/15 |
| P2 SAR | drift kl gate | +0.767 [+0.100, +1.665]*; 5/15 | +0.738 [+0.087, +1.682]*; 7/15 |
| P2 SAR | atc style gate | +0.340 [-0.047, +0.891]; 4/15 | +0.311 [+0.000, +0.762]; 4/15 |
| P2 SAR | tuned: confidence_drop | +0.340 [-0.047, +0.891]; 4/15 | +0.311 [+0.000, +0.762]; 4/15 |
| P2 SAR | tuned: entropy_drop | +0.466 [+0.132, +0.858]*; 8/15 | +0.437 [+0.175, +0.738]*; 9/15 |
| P2 SAR | tuned: marginal_KL | +0.104 [-0.171, +0.484]; 2/15 | +0.075 [-0.286, +0.543]; 4/15 |
| P2 SAR | tuned: pbal_drop | +0.304 [+0.028, +0.663]*; 4/15 | +0.275 [-0.032, +0.684]; 6/15 |
| P2 SAR | point rule | -0.101 [-0.249, +0.021]; 2/15 | -0.150 [-0.324, -0.014]*; 2/15 |

## 7. Point rule under the held-out-type fit (D3 predictor): comparator regret minus point-rule regret

Positive favours the point rule. D1 and D2 are in the JSON.

| Panel | Comparator | Gap | 95%, types | 95%, conditions | Types positive |
|---|---|---|---|---|---|
| P1 Tent | always adapt | +0.749 | [+0.426, +0.976]* | [+0.615, +0.892]* | 5/6 |
| P1 Tent | always freeze | +12.345 | [+6.507, +17.862]* | [+10.903, +13.813]* | 6/6 |
| P1 Tent | confidence gate | +0.747 | [+0.438, +0.911]* | [+0.616, +0.889]* | 5/6 |
| P1 Tent | entropy gate | +0.763 | [+0.455, +0.927]* | [+0.632, +0.906]* | 6/6 |
| P1 Tent | drift kl gate | +12.345 | [+6.507, +17.862]* | [+10.903, +13.813]* | 6/6 |
| P1 Tent | atc style gate | +0.302 | [+0.083, +0.605]* | [+0.237, +0.370]* | 6/6 |
| P1 Tent | tuned: confidence_drop | +0.975 | [+0.786, +1.188]* | [+0.825, +1.130]* | 6/6 |
| P1 Tent | tuned: entropy_drop | +1.069 | [+0.910, +1.255]* | [+0.909, +1.232]* | 6/6 |
| P1 Tent | tuned: marginal_KL | +0.746 | [+0.311, +1.276]* | [+0.616, +0.885]* | 6/6 |
| P1 Tent | tuned: pbal_drop | +0.003 | [-0.011, +0.018] | [-0.006, +0.013] | 3/6 |
| P1 EATA | always adapt | +0.303 | [+0.137, +0.469]* | [+0.236, +0.376]* | 5/6 |
| P1 EATA | always freeze | +13.109 | [+7.199, +18.805]* | [+11.610, +14.618]* | 6/6 |
| P1 EATA | confidence gate | +0.245 | [+0.152, +0.308]* | [+0.189, +0.309]* | 6/6 |
| P1 EATA | entropy gate | +0.276 | [+0.194, +0.343]* | [+0.215, +0.344]* | 6/6 |
| P1 EATA | drift kl gate | +13.109 | [+7.199, +18.805]* | [+11.610, +14.618]* | 6/6 |
| P1 EATA | atc style gate | +0.174 | [+0.082, +0.274]* | [+0.128, +0.224]* | 6/6 |
| P1 EATA | tuned: confidence_drop | +0.409 | [+0.332, +0.486]* | [+0.331, +0.493]* | 6/6 |
| P1 EATA | tuned: entropy_drop | +0.375 | [+0.321, +0.430]* | [+0.304, +0.453]* | 6/6 |
| P1 EATA | tuned: marginal_KL | +0.240 | [+0.113, +0.433]* | [+0.193, +0.290]* | 6/6 |
| P1 EATA | tuned: pbal_drop | +0.004 | [+0.000, +0.010]* | [-0.000, +0.010] | 3/6 |
| P1 SAR | always adapt | +0.003 | [+0.000, +0.005]* | [-0.003, +0.008] | 3/6 |
| P1 SAR | always freeze | +14.016 | [+8.060, +19.843]* | [+12.495, +15.560]* | 6/6 |
| P1 SAR | confidence gate | +0.351 | [+0.111, +0.631]* | [+0.296, +0.410]* | 6/6 |
| P1 SAR | entropy gate | +0.540 | [+0.128, +0.955]* | [+0.454, +0.633]* | 6/6 |
| P1 SAR | drift kl gate | +10.528 | [+3.071, +18.646]* | [+8.977, +12.123]* | 6/6 |
| P1 SAR | atc style gate | +0.850 | [+0.128, +1.579]* | [+0.692, +1.031]* | 6/6 |
| P1 SAR | tuned: confidence_drop | +0.005 | [+0.001, +0.009]* | [-0.001, +0.011] | 4/6 |
| P1 SAR | tuned: entropy_drop | +0.004 | [+0.000, +0.009]* | [-0.001, +0.009] | 3/6 |
| P1 SAR | tuned: marginal_KL | +0.004 | [+0.000, +0.010]* | [-0.001, +0.009] | 3/6 |
| P1 SAR | tuned: pbal_drop | -0.005 | [-0.010, -0.000]* | [-0.009, -0.001]* | 0/6 |
| P2 Tent | always adapt | +1.070 | [+0.640, +1.532]* | [+0.876, +1.274]* | 13/15 |
| P2 Tent | always freeze | +8.321 | [+5.372, +11.254]* | [+7.093, +9.579]* | 14/15 |
| P2 Tent | confidence gate | +1.066 | [+0.640, +1.523]* | [+0.873, +1.270]* | 13/15 |
| P2 Tent | entropy gate | +1.070 | [+0.640, +1.532]* | [+0.876, +1.274]* | 13/15 |
| P2 Tent | drift kl gate | +8.321 | [+5.372, +11.254]* | [+7.093, +9.579]* | 14/15 |
| P2 Tent | atc style gate | +1.066 | [+0.640, +1.523]* | [+0.873, +1.270]* | 13/15 |
| P2 Tent | tuned: confidence_drop | +0.136 | [+0.042, +0.241]* | [+0.081, +0.199]* | 9/15 |
| P2 Tent | tuned: entropy_drop | +0.076 | [+0.016, +0.144]* | [+0.038, +0.118]* | 9/15 |
| P2 Tent | tuned: marginal_KL | +0.348 | [+0.210, +0.513]* | [+0.271, +0.432]* | 13/15 |
| P2 Tent | tuned: pbal_drop | +0.011 | [-0.013, +0.037] | [-0.014, +0.034] | 8/15 |
| P2 EATA | always adapt | +0.261 | [+0.107, +0.440]* | [+0.184, +0.344]* | 10/15 |
| P2 EATA | always freeze | +10.427 | [+7.170, +13.608]* | [+9.092, +11.798]* | 15/15 |
| P2 EATA | confidence gate | +0.134 | [+0.065, +0.211]* | [+0.090, +0.183]* | 11/15 |
| P2 EATA | entropy gate | +0.143 | [+0.072, +0.220]* | [+0.097, +0.193]* | 11/15 |
| P2 EATA | drift kl gate | +10.427 | [+7.170, +13.608]* | [+9.092, +11.798]* | 15/15 |
| P2 EATA | atc style gate | +0.118 | [+0.059, +0.183]* | [+0.077, +0.162]* | 11/15 |
| P2 EATA | tuned: confidence_drop | +0.061 | [+0.034, +0.092]* | [+0.032, +0.099]* | 12/15 |
| P2 EATA | tuned: entropy_drop | +0.063 | [+0.037, +0.092]* | [+0.032, +0.102]* | 12/15 |
| P2 EATA | tuned: marginal_KL | +0.189 | [+0.100, +0.295]* | [+0.135, +0.249]* | 12/15 |
| P2 EATA | tuned: pbal_drop | +0.050 | [+0.027, +0.073]* | [+0.029, +0.073]* | 11/15 |
| P2 SAR | always adapt | +19.302 | [+16.017, +22.461]* | [+18.083, +20.549]* | 15/15 |
| P2 SAR | always freeze | +0.907 | [+0.178, +1.857]* | [+0.499, +1.398]* | 9/15 |
| P2 SAR | confidence gate | +0.480 | [+0.016, +1.064]* | [+0.262, +0.725]* | 7/15 |
| P2 SAR | entropy gate | +0.463 | [+0.006, +1.040]* (borderline: 19 of 20 other bootstrap seeds) | [+0.246, +0.704]* | 7/15 |
| P2 SAR | drift kl gate | +0.907 | [+0.178, +1.857]* | [+0.499, +1.398]* | 9/15 |
| P2 SAR | atc style gate | +0.480 | [+0.016, +1.064]* | [+0.262, +0.725]* | 7/15 |
| P2 SAR | tuned: confidence_drop | +0.480 | [+0.016, +1.064]* | [+0.262, +0.725]* | 7/15 |
| P2 SAR | tuned: entropy_drop | +0.606 | [+0.235, +1.020]* | [+0.408, +0.821]* | 9/15 |
| P2 SAR | tuned: marginal_KL | +0.244 | [+0.019, +0.625]* | [+0.105, +0.418]* | 7/15 |
| P2 SAR | tuned: pbal_drop | +0.444 | [+0.061, +0.910]* | [+0.254, +0.654]* | 9/15 |

The point rule has lower regret than both fixed policies and each external gate on all six panels, and every one of these type
intervals excludes zero. Against always adapt on P1 SAR the gap is only +0.003, and the condition interval includes zero. The point
rule is KGA's predictor without the interval, so this is evidence about the predictor, not about the interval. A tuned
prediction-balance-drop threshold is about equal to it on P1 (gaps +0.003, +0.004, -0.005) and on P2 Tent (+0.011, interval includes
zero), and has higher regret on P2 EATA and SAR.

## 8. What can and cannot be said

Can be said:
- With the radius taken from held-out types, pooled inclusion on an unseen type was 88-92% on both grids (34-100% by type; always print the range), with no false ADAPT under D3.
- This cost regret on every panel. On P1 KGA was then above always adapt for EATA (condition interval excludes zero, type interval does
  not) and SAR (both exclude zero), and for Tent it was below, with a type interval that includes zero.
- On P2, KGA under D3 was below both fixed policies for Tent and SAR, with type and condition intervals excluding zero. For EATA it was
  above always adapt (type interval includes zero, condition interval does not). All three must be shown together.
- On five of six panels at least one tuned one-feature threshold had lower regret than KGA under D3. The exception is P2 SAR, where the
  gap to the marginal-KL threshold is +0.023 with an interval including zero.

Cannot be said:
- That the interval covers at 90% for every unseen type: the lowest type is at 34-68%.
- That D3 or D3b guarantees coverage, or that these results confirm anything prospectively.
- That KGA with this radius has lower regret than always adapt on an unseen type in general: it does on three of six panels, and
  with a type interval excluding zero on two, both from P2.
- That KGA has lower regret than each external gate in general under D3: only on P2 Tent (where the gates are degenerate) and P2 SAR
  (where the type interval excludes zero only for the drift/KL gate, which never adapts).

Limits: one source checkpoint; 6 or 15 corruption types, so type intervals are coarse (above all on P1); types are not a random sample;
the three candidates share the same images; P2 is exploratory, at a harsh operating point chosen by the project; everything is
retrospective and unadjusted for the number of comparisons.
