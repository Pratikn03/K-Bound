# Verdicts of the CIFAR-10-C replication

Stream seeds analysed: [0, 1, 2, 3, 4]; for the rerun of M0: [0, 1, 2, 3, 4].

Known before the analysis was written (protocol 0.2): all published results of the original checkpoint; Tent outcomes of M101 and M102 on small
panels (36 hand-picked conditions each, and a separate 108-run panel), which already indicated the directions of H1 and H2 for Tent; 27 regenerated grid
cells of the original checkpoint. This is a replication with criteria fixed in advance. It is not a preregistered or prospective confirmation.

Gaps are comparator regret minus KGA regret; positive favours KGA. Where the protocol leaves a choice open, all versions were computed and the least favourable verdict is shown (0.4; CHOICES.md).

## Results over M101 and M102

| | Result | Kind | Verdict |
|---|---|---|---|
| H1 | KGA has lower regret than always freeze | basic check | replicated for all three adapters |
| H2 | Tent: lower regret than always adapt | main result | Tent: replicated |
| H3 | EATA: lower regret than always adapt, not resolved | main result | EATA: partly replicated |
| H4 | SAR: higher regret than always adapt | main result | SAR: partly replicated |
| H5 | KGA makes almost no false ADAPT | main result | replicated for all three adapters |
| H6 | The point rule has lower regret than KGA but many more false ADAPT | secondary | replicated for all three adapters |
| H7 | Inclusion near 90% when the types are represented | basic check | replicated for all three adapters |
| H8 | Inclusion far below 90% on an unseen type (U1) | main result | replicated for all three adapters |
| H9 | A radius from held-out types (U3) restores pooled inclusion without false ADAPT | secondary | replicated for all three adapters |
| H10 | Regret under U3 against always adapt | secondary | Tent: not replicated; EATA: replicated; SAR: replicated |
| H11 | KGA has lower regret than each of the four simple gates | secondary | Tent: replicated; EATA: partly replicated; SAR: replicated |

Main results and basic checks that are not replicated or contradictory (6.2; to be stated with the original result): none.
H1 and H7 are basic checks; their success is not evidence of replication on its own (5.4). There is no overall score (5.3).

## By checkpoint

| | Adapter | Checkpoint | Verdict | Observed |
|---|---|---|---|---|
| H1 | Tent | M101 | replicated | gap +13.5983 pp, bootstrap [+6.7495, +19.8822] resolved, t [+4.1866, +23.0100] agrees |
| H1 | Tent | M102 | replicated | gap +13.1782 pp, bootstrap [+6.3093, +19.6902] resolved, t [+3.4935, +22.8630] agrees |
| H1 | EATA | M101 | replicated | gap +14.2848 pp, bootstrap [+7.3644, +20.6718] resolved, t [+4.6250, +23.9446] agrees |
| H1 | EATA | M102 | replicated | gap +13.8261 pp, bootstrap [+6.7590, +20.6043] resolved, t [+3.8017, +23.8504] agrees |
| H1 | SAR | M101 | replicated | gap +15.0125 pp, bootstrap [+8.2853, +21.4550] resolved, t [+5.4728, +24.5522] agrees |
| H1 | SAR | M102 | replicated | gap +14.4769 pp, bootstrap [+7.5624, +21.3257] resolved, t [+4.4323, +24.5215] agrees |
| H2 | Tent | M101 | replicated | gap +0.4425 pp, bootstrap [+0.1296, +0.7508] resolved, t [-0.0132, +0.8982] does not agree |
| H2 | Tent | M102 | replicated | gap +0.4932 pp, bootstrap [+0.0997, +0.7858] resolved, t [-0.0127, +0.9992] does not agree |
| H3 | EATA | M101 | partly replicated | gap +0.0626 pp, bootstrap [-0.2629, +0.3285] unresolved, t [-0.3669, +0.4921] agrees |
| H3 | EATA | M102 | replicated | gap +0.0870 pp, bootstrap [-0.2140, +0.3573] unresolved, t [-0.3255, +0.4995] agrees |
| H4 | SAR | M101 | partly replicated | gap -0.1234 pp, bootstrap [-0.2754, +0.0058] unresolved, t [-0.3272, +0.0804] agrees |
| H4 | SAR | M102 | partly replicated | gap -0.1240 pp, bootstrap [-0.2931, +0.0427] unresolved, t [-0.3739, +0.1259] agrees |
| H5 | Tent | M101 | replicated | 1 false ADAPT; 1080 ADAPT; 1425 cells with B > 0, 735 with B <= 0 |
| H5 | Tent | M102 | replicated | 0 false ADAPT; 1062 ADAPT; 1384 cells with B > 0, 776 with B <= 0 |
| H5 | EATA | M101 | replicated | 0 false ADAPT; 1162 ADAPT; 1598 cells with B > 0, 562 with B <= 0 |
| H5 | EATA | M102 | replicated | 2 false ADAPT; 1132 ADAPT; 1554 cells with B > 0, 606 with B <= 0 |
| H5 | SAR | M101 | replicated | 0 false ADAPT; 1393 ADAPT; 1878 cells with B > 0, 282 with B <= 0 |
| H5 | SAR | M102 | replicated | 1 false ADAPT; 1336 ADAPT; 1827 cells with B > 0, 333 with B <= 0 |
| H6 | Tent | M101 | replicated | false ADAPT 72 (point rule), 1 (KGA); regret 0.0367 against 0.1873 pp |
| H6 | Tent | M102 | replicated | false ADAPT 56 (point rule), 0 (KGA); regret 0.0401 against 0.1785 pp |
| H6 | EATA | M101 | replicated | false ADAPT 73 (point rule), 0 (KGA); regret 0.0266 against 0.1864 pp |
| H6 | EATA | M102 | replicated | false ADAPT 85 (point rule), 2 (KGA); regret 0.0416 against 0.1925 pp |
| H6 | SAR | M101 | replicated | false ADAPT 107 (point rule), 0 (KGA); regret 0.0307 against 0.1690 pp |
| H6 | SAR | M102 | replicated | false ADAPT 110 (point rule), 1 (KGA); regret 0.0339 against 0.1800 pp |
| H7 | Tent | M101 | replicated | 90.83% |
| H7 | Tent | M102 | replicated | 89.91% |
| H7 | EATA | M101 | replicated | 91.02% |
| H7 | EATA | M102 | replicated | 90.97% |
| H7 | SAR | M101 | replicated | 90.60% |
| H7 | SAR | M102 | replicated | 90.14% |
| H8 | Tent | M101 | replicated | 53.52% |
| H8 | Tent | M102 | replicated | 57.64% |
| H8 | EATA | M101 | replicated | 54.86% |
| H8 | EATA | M102 | replicated | 54.86% |
| H8 | SAR | M101 | replicated | 36.67% |
| H8 | SAR | M102 | replicated | 43.24% |
| H9 | Tent | M101 | replicated | 89.12%, 0 false ADAPT, regret 1.2862 pp (always freeze 13.7856), U1 53.52% |
| H9 | Tent | M102 | replicated | 85.37%, 0 false ADAPT, regret 1.0516 pp (always freeze 13.3567), U1 57.64% |
| H9 | EATA | M101 | replicated | 87.64%, 0 false ADAPT, regret 0.8821 pp (always freeze 14.4712), U1 54.86% |
| H9 | EATA | M102 | replicated | 86.76%, 0 false ADAPT, regret 1.1103 pp (always freeze 14.0186), U1 54.86% |
| H9 | SAR | M101 | replicated | 86.53%, 0 false ADAPT, regret 1.1165 pp (always freeze 15.1815), U1 36.67% |
| H9 | SAR | M102 | replicated | 89.07%, 0 false ADAPT, regret 1.6042 pp (always freeze 14.6569), U1 43.24% |
| H10 | Tent | M101 | not replicated | gap -0.6563 pp, bootstrap [-1.8975, +0.5531] unresolved, t [-2.4994, +1.1867] agrees |
| H10 | Tent | M102 | not replicated | gap -0.3799 pp, bootstrap [-1.4391, +0.6501] unresolved, t [-1.9665, +1.2067] agrees |
| H10 | EATA | M101 | replicated | gap -0.6331 pp, bootstrap [-1.7710, +0.2058] unresolved, t [-2.1138, +0.8477] agrees |
| H10 | EATA | M102 | replicated | gap -0.8308 pp, bootstrap [-1.8938, +0.1340] unresolved, t [-2.2672, +0.6057] agrees |
| H10 | SAR | M101 | replicated | gap -1.0709 pp, bootstrap [-2.2798, -0.1090] resolved, t [-2.6617, +0.5199] does not agree |
| H10 | SAR | M102 | replicated | gap -1.5482 pp, bootstrap [-2.4409, -0.6754] resolved, t [-2.8360, -0.2604] agrees |
| H11 | Tent | M101 | replicated | KGA 0.1873 pp; Confidence 0.5187, Entropy 0.5516, Drift/KL 13.7856, ATC-style 0.3472 |
| H11 | Tent | M102 | replicated | KGA 0.1785 pp; Confidence 0.5516, Entropy 0.5775, Drift/KL 13.3567, ATC-style 0.3048 |
| H11 | EATA | M101 | partly replicated | KGA 0.1864 pp; Confidence 0.1875, Entropy 0.1896, Drift/KL 14.4712, ATC-style 0.1725 |
| H11 | EATA | M102 | partly replicated | KGA 0.1925 pp; Confidence 0.1833, Entropy 0.1981, Drift/KL 14.0198, ATC-style 0.1791 |
| H11 | SAR | M101 | replicated | KGA 0.1690 pp; Confidence 0.2703, Entropy 0.2703, Drift/KL 11.4586, ATC-style 0.3336 |
| H11 | SAR | M102 | replicated | KGA 0.1800 pp; Confidence 0.2033, Entropy 0.2266, Drift/KL 14.6569, ATC-style 0.2180 |

Verdicts that depend on an open choice: none.

## Original checkpoint, rerun

A check of the original result. It never counts as a replication (3.4).

| | Adapter | Rerun (M0c) | Saved (M0s), same software | Observed in the rerun |
|---|---|---|---|---|
| H1 | Tent | replicated | replicated | gap +12.2272 pp, bootstrap [+6.3146, +17.7728] resolved, t [+3.9227, +20.5318] agrees |
| H1 | EATA | replicated | replicated | gap +12.9664 pp, bootstrap [+6.8761, +18.7455] resolved, t [+4.3727, +21.5600] agrees |
| H1 | SAR | replicated | replicated | gap +13.8831 pp, bootstrap [+8.0027, +19.6887] resolved, t [+5.3392, +22.4270] agrees |
| H2 | Tent | replicated | replicated | gap +0.6094 pp, bootstrap [+0.2165, +0.9463] resolved, t [+0.0765, +1.1423] agrees |
| H3 | EATA | replicated | replicated | gap +0.1548 pp, bootstrap [-0.1575, +0.4347] unresolved, t [-0.2744, +0.5840] agrees |
| H4 | SAR | replicated | replicated | gap -0.1308 pp, bootstrap [-0.2715, -0.0162] resolved, t [-0.3173, +0.0557] does not agree |
| H5 | Tent | replicated | replicated | 0 false ADAPT; 1093 ADAPT; 1441 cells with B > 0, 719 with B <= 0 |
| H5 | EATA | replicated | replicated | 1 false ADAPT; 1199 ADAPT; 1604 cells with B > 0, 556 with B <= 0 |
| H5 | SAR | replicated | replicated | 1 false ADAPT; 1432 ADAPT; 1936 cells with B > 0, 224 with B <= 0 |
| H6 | Tent | replicated | replicated | false ADAPT 90 (point rule), 0 (KGA); regret 0.0385 against 0.1821 pp |
| H6 | EATA | replicated | replicated | false ADAPT 69 (point rule), 1 (KGA); regret 0.0291 against 0.1715 pp |
| H6 | SAR | replicated | replicated | false ADAPT 139 (point rule), 1 (KGA); regret 0.0281 against 0.1644 pp |
| H7 | Tent | replicated | replicated | 90.56% |
| H7 | EATA | replicated | replicated | 90.93% |
| H7 | SAR | replicated | replicated | 89.91% |
| H8 | Tent | replicated | replicated | 61.34% |
| H8 | EATA | replicated | replicated | 53.89% |
| H8 | SAR | replicated | replicated | 49.21% |
| H9 | Tent | replicated | replicated | 87.87%, 0 false ADAPT, regret 0.6673 pp (always freeze 12.4094), U1 61.34% |
| H9 | EATA | replicated | replicated | 88.06%, 0 false ADAPT, regret 0.7929 pp (always freeze 13.1379), U1 53.89% |
| H9 | SAR | replicated | replicated | 91.67%, 0 false ADAPT, regret 1.2194 pp (always freeze 14.0475), U1 49.21% |
| H10 | Tent | replicated | replicated | gap +0.1242 pp, bootstrap [-0.7980, +0.8221] unresolved, t [-1.0821, +1.3306] agrees |
| H10 | EATA | replicated | replicated | gap -0.4666 pp, bootstrap [-1.4393, +0.3479] unresolved, t [-1.7899, +0.8568] agrees |
| H10 | SAR | replicated | replicated | gap -1.1858 pp, bootstrap [-2.1281, -0.3206] resolved, t [-2.5453, +0.1737] does not agree |
| H11 | Tent | replicated | replicated | KGA 0.1821 pp; Confidence 0.7913, Entropy 0.8058, Drift/KL 12.4094, ATC-style 0.3853 |
| H11 | EATA | replicated | replicated | KGA 0.1715 pp; Confidence 0.2683, Entropy 0.3007, Drift/KL 13.1379, ATC-style 0.2069 |
| H11 | SAR | replicated | replicated | KGA 0.1644 pp; Confidence 0.3823, Entropy 0.5712, Drift/KL 10.5595, ATC-style 0.8695 |

## Transfer between source models (5.5)

'Carried over' refers to inclusion only.

**Tent: did not carry over; pairs with 6 or more false ADAPT: M0 -> M102, M101 -> M102.**

- Order of the fitting rows 'grid': M0 -> M101 74.17%, 1 false ADAPT, gap to always adapt +0.425, to always freeze +13.581 pp; M102 -> M101 78.84%, 0 false ADAPT, gap to always adapt +0.401, to always freeze +13.557 pp; M0 -> M102 70.32%, 6 false ADAPT, gap to always adapt +0.517, to always freeze +13.202 pp; M101 -> M102 76.20%, 15 false ADAPT, gap to always adapt +0.563, to always freeze +13.248 pp.
- Order of the fitting rows 'hash': M0 -> M101 74.17%, 1 false ADAPT, gap to always adapt +0.423, to always freeze +13.579 pp; M102 -> M101 78.38%, 0 false ADAPT, gap to always adapt +0.393, to always freeze +13.549 pp; M0 -> M102 70.46%, 3 false ADAPT, gap to always adapt +0.515, to always freeze +13.200 pp; M101 -> M102 76.76%, 13 false ADAPT, gap to always adapt +0.562, to always freeze +13.247 pp.
- Target M0, outside the wording: M101 -> M0 73.19% (below 80.0%); M102 -> M0 72.73% (below 80.0%).
- Largest difference in inclusion between the orders 'grid' and 'hash', in points: T0 0.65, T1 0.65, T2 1.76, T3 1.06. The tables show 'grid'. T4 exists in the order 'grid' only, because the protocol gives it no split and no salt (0.4; CHOICES.md, 6).

**EATA: did not carry over; pairs with 6 or more false ADAPT: M0 -> M102, M101 -> M102.**

- Order of the fitting rows 'grid': M0 -> M101 69.26%, 2 false ADAPT, gap to always adapt +0.085, to always freeze +14.307 pp; M102 -> M101 79.03%, 0 false ADAPT, gap to always adapt -0.010, to always freeze +14.212 pp; M0 -> M102 65.32%, 6 false ADAPT, gap to always adapt +0.149, to always freeze +13.888 pp; M101 -> M102 77.18%, 9 false ADAPT, gap to always adapt +0.148, to always freeze +13.887 pp.
- Order of the fitting rows 'hash': M0 -> M101 69.63%, 3 false ADAPT, gap to always adapt +0.097, to always freeze +14.319 pp; M102 -> M101 79.58%, 0 false ADAPT, gap to always adapt -0.021, to always freeze +14.201 pp; M0 -> M102 67.08%, 7 false ADAPT, gap to always adapt +0.152, to always freeze +13.892 pp; M101 -> M102 76.99%, 9 false ADAPT, gap to always adapt +0.149, to always freeze +13.888 pp.
- Target M0, outside the wording: M101 -> M0 74.12% (below 80.0%); M102 -> M0 68.29% (below 80.0%).
- Largest difference in inclusion between the orders 'grid' and 'hash', in points: T0 0.42, T1 1.76, T2 1.85, T3 1.90. The tables show 'grid'. T4 exists in the order 'grid' only, because the protocol gives it no split and no salt (0.4; CHOICES.md, 6).

**SAR: did not carry over.**

- Order of the fitting rows 'grid': M0 -> M101 63.06%, 0 false ADAPT, gap to always adapt -0.197, to always freeze +14.939 pp; M102 -> M101 77.50%, 1 false ADAPT, gap to always adapt -0.132, to always freeze +15.004 pp; M0 -> M102 65.14%, 1 false ADAPT, gap to always adapt -0.150, to always freeze +14.451 pp; M101 -> M102 71.44%, 1 false ADAPT, gap to always adapt -0.097, to always freeze +14.503 pp.
- Order of the fitting rows 'hash': M0 -> M101 65.46%, 0 false ADAPT, gap to always adapt -0.195, to always freeze +14.941 pp; M102 -> M101 76.34%, 1 false ADAPT, gap to always adapt -0.135, to always freeze +15.001 pp; M0 -> M102 65.83%, 1 false ADAPT, gap to always adapt -0.152, to always freeze +14.449 pp; M101 -> M102 71.67%, 1 false ADAPT, gap to always adapt -0.093, to always freeze +14.508 pp.
- Target M0, outside the wording: M101 -> M0 66.30% (below 80.0%); M102 -> M0 61.94% (below 80.0%).
- Largest difference in inclusion between the orders 'grid' and 'hash', in points: T0 1.16, T1 2.41, T2 2.64, T3 1.34. The tables show 'grid'. T4 exists in the order 'grid' only, because the protocol gives it no split and no salt (0.4; CHOICES.md, 6).

## M0 rerun against the saved records (4.7)

Reference cells: 5616. Status of gate G2: **CLOSE** (0 cells off by more than 2 pp).
Identical B: 85.5%. |Difference in B| in pp: mean 0.013, median 0.000, 90% 0.050, 99% 0.200, largest 1.050. Sign changes: 6.
Tent and EATA at stream seed 0 (saved records made under the defect; 864 cells): identical B 10.4%, mean 0.268 pp, largest 2.750 pp, sign changes 19. These differences mix defect and platform.
Environment `device_name NVIDIA A100-SXM4-40GB, python 3.13.18, torch 2.14.1+cu130, cuda 13.0, cudnn 92400, torchvision 0.29.1+cu130, numpy 2.4.6`: 1 reference cells, CLOSE
Environment `device_name NVIDIA L4, python 3.13.18, torch 2.14.1+cu130, cuda 13.0, cudnn 92400, torchvision 0.29.1+cu130, numpy 2.4.6`: 152 reference cells, CLOSE
Environment `device_name NVIDIA RTX PRO 6000 Blackwell Server Edition, python 3.13.18, torch 2.14.1+cu130, cuda 13.0, cudnn 92400, torchvision 0.29.1+cu130, numpy 2.4.6`: 5461 reference cells, CLOSE
Environment `device_name Tesla T4, python 3.13.18, torch 2.14.1+cu130, cuda 13.0, cudnn 92400, torchvision 0.29.1+cu130, numpy 2.4.6`: 2 reference cells, CLOSE

Changes of a gap's sign, of resolved or unresolved, or of a verdict, rerun against saved (4.7; to be reported in the main text):

- none

Cells with another KGA action: Tent 34, EATA 46, SAR 13 (named in the JSON file).

## Environments, bad cells, gates (2.4, 2.10, 6.1)

- `device_name NVIDIA A100-SXM4-40GB, python 3.13.18, torch 2.14.1+cu130, cuda 13.0, cudnn 92400, torchvision 0.29.1+cu130, numpy 2.4.6`: M0 2, M101 7
- `device_name NVIDIA L4, python 3.13.18, torch 2.14.1+cu130, cuda 13.0, cudnn 92400, torchvision 0.29.1+cu130, numpy 2.4.6`: M0 457
- `device_name NVIDIA RTX PRO 6000 Blackwell Server Edition, python 3.13.18, torch 2.14.1+cu130, cuda 13.0, cudnn 92400, torchvision 0.29.1+cu130, numpy 2.4.6`: M0 6014, M101 6473, M102 6480
- `device_name Tesla T4, python 3.13.18, torch 2.14.1+cu130, cuda 13.0, cudnn 92400, torchvision 0.29.1+cu130, numpy 2.4.6`: M0 7
- Conditions (stream seed x condition) in which the checkpoints were not computed in the same environment: 156 of 2160; cells (with adapter): 466 of 6480.
- Cells with a non-finite feature: 0.
- Cells computed twice because a feature was not finite: M0 0, M101 0, M102 0.
- G1 and G3c: 15 reports, 0 not passed; sessions without a passed report: none. G2, last check of the run: CLOSE. G4: see analysis/G4_REPORT.json.
- G3, self-test: passed. The file holds the last self-test only.
- G2, 24-cell test of a new machine (2.4): CLOSE. The file holds the last machine only, because the notebook overwrites it; results of earlier machines are not known here.
- Conditions (checkpoint x stream seed x condition) in which the accuracy before adaptation differs between the adapters: 0 of 6480.
- Blocks not used: none.
- AMENDMENTS.md: no such file.

## Limits of this study

Two new checkpoints, one architecture, one dataset, the same test images. No interval or test across checkpoints is given (4.6). Intervals within a checkpoint rest on six corruption types and are coarse. Run-to-run noise of the NVIDIA GPU was not measured (3.5). Differences between M0 and the other two mix seed and recipe (1.3).
