# Findings, S5: sensitivity of the six controlled-grid panels to the fold assignment

**Read first.** On ImageNet-C EATA and SAR many cells are exact copies of each other, and here copies can fall into different folds and roles.
All ImageNet-C EATA and SAR values below hold only with copies allowed across roles. `FINDINGS_s9.md` gives the values with copies kept
together. For SAR the mean regret is then 0.0288 and KGA is below both fixed policies in 90.5% of assignments. Quote 0.0261 and 97.5% only beside
those two and the stored 0.0348 (percentile 99.5). For these two panels do not quote the intervals over 27 conditions, which count copies as
separate units; use the nine blocks. Table S56 prints both versions.

Retrospective and descriptive. Added in revision, after the primary results were known, and after a preliminary check had
already shown that ImageNet-C moves a great deal. Conditional on one source checkpoint per benchmark; the five seeds are
stream seeds. The design is in the script's docstring; it was written before the first run and was not changed afterwards.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s5_fold_assignment_sensitivity.py

Output: `results/s5_fold_assignment_sensitivity.json`. Run time 472 s with 6 workers (macOS/arm64, Python 3.11.14, numpy 2.3.5,
scipy 1.17.1, scikit-learn 1.9.0). The saved file was made with the extra option `--attach-gate FILE`, which only copies the
second gate below into the JSON; the plain command leaves that one field null. FILE comes from `--gate-only FILE`, run in an
installed environment with scikit-learn 1.8.0 (6 s).

## Design

- Canonical pipeline (`kga.crossfit.controlled_grid_crossfit`, per candidate and stream seed; alpha = 0.10).
- An assignment changes only the sample-id string (`salt=k|` + canonical string), hence score folds, the fit/calibration cut
  and the order of the fitting rows (which rows the regressor subsamples therefore changes too). Regressor `random_state` is fixed.
- 100 assignments per candidate on CIFAR-10-C, 400 on ImageNet-C. No reduction was needed.
- Ranges over assignments reuse the same cells. They are sensitivity ranges, not confidence intervals.
- Fold-averaged gap: fixed-policy regret minus KGA's regret averaged over assignments, per cell; positive favours KGA. 95%
  percentile bootstrap (10,000 replicates) over whole conditions pooled over stream seeds, and over coarser units.

## 1. Reproduction gate

| Panel | Stored: regret; ADAPT/FREEZE/ABSTAIN; false ADAPT | Here (scikit-learn 1.9.0) | Cells with another action |
|---|---|---|---|
| CIFAR-10-C Tent | 0.001793; 1094/334/732; 0 | 0.001804; 1094/333/733; 0 | 13 of 2160 |
| CIFAR-10-C EATA | 0.001603; 1207/118/835; 0 | 0.001600; 1208/120/832; 0 | 5 of 2160 |
| CIFAR-10-C SAR | 0.001661; 1430/0/730; 1 | 0.001682; 1427/0/733; 1 | 9 of 2160 |
| ImageNet-C Tent | 0.013867; 1/0/134; 0 | 0.013820; 3/2/130; 1 | 4 of 135 |
| ImageNet-C EATA | 0.003131; 107/1/27; 0 | 0.003131; 107/1/27; 0 | 0 |
| ImageNet-C SAR | 0.034820; 8/2/125; 2 | 0.034820; 8/2/125; 2 | 0 |

With 1.9.0 the exact gate passes for two of six panels and fails for four, by at most 0.00005 in regret. The same script in an
installed environment with the canonical versions (scikit-learn 1.8.0, numpy 2.4.4) reproduces all six panels exactly, with no
differing action. So the difference comes from the software environment, not from the script. That environment also differs in
numpy and scipy, so it does not isolate scikit-learn. Even the zero false ADAPT of ImageNet-C Tent depends on it (0 against 1).

## 2. Regret over assignments

| Panel | Always adapt | Always freeze | KGA mean (sd) | min / 2.5% / median / 97.5% / max | Canonical (stored) and its percentile |
|---|---|---|---|---|---|
| CIFAR-10-C Tent | 0.00798 | 0.12394 | 0.00182 (0.00007) | 0.00170 / 0.00172 / 0.00181 / 0.00197 / 0.00202 | 0.00179, 32 |
| CIFAR-10-C EATA | 0.00328 | 0.13134 | 0.00158 (0.00007) | 0.00144 / 0.00145 / 0.00158 / 0.00171 / 0.00177 | 0.00160, 62 |
| CIFAR-10-C SAR | 0.00034 | 0.14047 | 0.00176 (0.00007) | 0.00155 / 0.00162 / 0.00175 / 0.00190 / 0.00191 | 0.00166, 8 |
| ImageNet-C Tent | 0.01906 | 0.01446 | 0.01439 (0.00042) | 0.01301 / 0.01344 / 0.01446 / 0.01520 / 0.01574 | 0.01387, 10.2 |
| ImageNet-C EATA | 0.00010 | 0.03419 | 0.00342 (0.00097) | 0.00082 / 0.00165 / 0.00340 / 0.00539 / 0.00693 | 0.00313, 38.2 |
| ImageNet-C SAR | 0.05293 | 0.03189 | 0.02608 (0.00284) | 0.01469 / 0.02083 / 0.02624 / 0.03187 / 0.03857 | 0.03482, 99.5 |

A high percentile means the canonical assignment is unfavourable to KGA. It is unusually unfavourable for ImageNet-C SAR and
on the favourable side for ImageNet-C Tent and CIFAR-10-C SAR.

| Panel | KGA below always adapt | below always freeze | below both | Point rule below both | Point rule below KGA |
|---|---|---|---|---|---|
| CIFAR-10-C Tent | 100% | 100% | 100% | 100% | 100% |
| CIFAR-10-C EATA | 100% | 100% | 100% | 100% | 100% |
| CIFAR-10-C SAR | 0% | 100% | 0% | 100% | 100% |
| ImageNet-C Tent | 100% | 43.0% | 43.0% | 96.75% | 96.5% |
| ImageNet-C EATA | 0% | 100% | 0% | 22.25% | 100% |
| ImageNet-C SAR | 100% | 97.5% | 97.5% | 99.25% | 93.5% |

## 3. Actions, errors and inclusion: mean [min, max] over assignments

| Panel | ADAPT | FREEZE | ABSTAIN | False ADAPT | False FREEZE | Wrong | Zero false ADAPT | Zero wrong | Inclusion % |
|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10-C Tent | 1093.6 [1079, 1108] | 333.2 [310, 353] | 733.2 [710, 763] | 0.38 [0, 3] | 0.71 [0, 1] | 1.09 [0, 4] | 71% | 22% | 90.4 [88.6, 91.9] |
| CIFAR-10-C EATA | 1211.9 [1193, 1231] | 112.8 [97, 128] | 835.4 [809, 861] | 0.08 [0, 1] | 0.44 [0, 2] | 0.52 [0, 2] | 92% | 56% | 90.4 [88.9, 91.9] |
| CIFAR-10-C SAR | 1418.2 [1395, 1452] | 0 [0, 0] | 741.8 [708, 765] | 0.15 [0, 1] | 0 [0, 0] | 0.15 [0, 1] | 85% | 85% | 90.4 [88.5, 91.8] |
| ImageNet-C Tent | 1.6 [0, 7] | 1.1 [0, 5] | 132.4 [126, 135] | 0.74 [0, 5] | 0.10 [0, 4] | 0.85 [0, 6] | 49.75% | 45.25% | 89.9 [80.7, 95.6] |
| ImageNet-C EATA | 105.2 [88, 120] | 0.4 [0, 2] | 29.4 [13, 46] | 0.68 [0, 3] | 0.40 [0, 2] | 1.08 [0, 3] | 50.25% | 29.5% | 93.1 [85.2, 98.5] |
| ImageNet-C SAR | 21.3 [3, 50] | 8.0 [1, 17] | 105.7 [71, 126] | 0.65 [0, 4] | 0.45 [0, 6] | 1.10 [0, 8] | 49.75% | 38.75% | 91.1 [85.2, 95.6] |

Point rule in the same assignments (it never abstains):

| Panel | Regret mean (sd) | 2.5% / median / 97.5% | False ADAPT mean [min, max] |
|---|---|---|---|
| CIFAR-10-C Tent | 0.00038 (0.00002) | 0.00034 / 0.00038 / 0.00043 | 85.2 [67, 102] |
| CIFAR-10-C EATA | 0.00026 (0.00002) | 0.00023 / 0.00026 / 0.00029 | 68.7 [55, 80] |
| CIFAR-10-C SAR | 0.00030 (0.00001) | 0.00028 / 0.00030 / 0.00033 | 138.3 [124, 155] |
| ImageNet-C Tent | 0.01194 (0.00145) | 0.00917 / 0.01199 / 0.01465 | 25.9 [16, 36] |
| ImageNet-C EATA | 0.00009 (0.00006) | 0.00001 / 0.00010 / 0.00028 | 2.3 [1, 3] |
| ImageNet-C SAR | 0.01692 (0.00550) | 0.00749 / 0.01611 / 0.02944 | 7.1 [2, 14] |

On every panel the point rule has lower mean regret and more false adaptations than KGA.

## 4. Fold-averaged paired gaps (positive favours KGA)

"Units" is favouring KGA / favouring the fixed policy / tied. CIFAR-10-C has 432 distinct conditions and 6 corruption types;
ImageNet-C has 27 distinct conditions and 9 noise-by-severity blocks.

| Panel | Against | Gap | 95% interval, conditions | Units | 95% interval, coarse | Units |
|---|---|---|---|---|---|---|
| CIFAR-10-C Tent | always adapt | +0.00615 | [+0.00467, +0.00772] | 143/92/197 | [+0.00226, +0.00954] | 5/1/0 |
| | always freeze | +0.12211 | [+0.10764, +0.13691] | 251/4/177 | [+0.06310, +0.17762] | 6/0/0 |
| CIFAR-10-C EATA | always adapt | +0.00169 | [+0.00089, +0.00254] | 115/113/204 | **[-0.00122, +0.00438]** | 4/2/0 |
| | always freeze | +0.12975 | [+0.11475, +0.14498] | 273/1/158 | [+0.06907, +0.18748] | 6/0/0 |
| CIFAR-10-C SAR | always adapt | -0.00142 | [-0.00170, -0.00115] | 38/142/252 | [-0.00286, -0.00025] | 2/3/1 |
| | always freeze | +0.13872 | [+0.12340, +0.15429] | 328/2/102 | [+0.07977, +0.19685] | 6/0/0 |
| ImageNet-C Tent | always adapt | +0.00467 | **[-0.00909, +0.01806]** | 13/14/0 | **[-0.01400, +0.02122]** | 6/3/0 |
| | always freeze | +0.00007 | **[-0.00029, +0.00046]** | 11/11/5 | **[-0.00035, +0.00049]** | 4/5/0 |
| ImageNet-C EATA | always adapt | -0.00333 | [-0.00438, -0.00235] | 1/26/0 | [-0.00474, -0.00210] | 0/9/0 |
| | always freeze | +0.03076 | [+0.02228, +0.03941] | 27/0/0 | [+0.01670, +0.04583] | 9/0/0 |
| ImageNet-C SAR | always adapt | +0.02686 | **[-0.01555, +0.07873]** | 5/22/0 | **[-0.01593, +0.07163]** | 5/4/0 |
| | always freeze | +0.00582 | [+0.00205, +0.00931] | 23/4/0 | [+0.00039, +0.01159] | 6/3/0 |

Bold intervals include zero.

## 5. Which sentences the numbers support

| Panel | Below both fixed policies in at least 95% of assignments | Fold-averaged gap to always freeze excludes zero | Fold-averaged gap to always adapt excludes zero | Zero false adaptations in every assignment |
|---|---|---|---|---|
| CIFAR-10-C Tent | yes (100/100) | yes, for KGA, both units | yes, for KGA, both units | no: 0 to 3, zero in 71% |
| CIFAR-10-C EATA | yes (100/100), but see the gap to always adapt over types | yes, for KGA, both units | conditions yes, for KGA; corruption types no | no: 0 to 1, zero in 92% |
| CIFAR-10-C SAR | no (0/100) | yes, for KGA, both units | yes, against KGA, both units | no: 0 to 1, zero in 85% |
| ImageNet-C Tent | no (172/400) | no | no | no: 0 to 5, zero in 49.75% |
| ImageNet-C EATA | no (0/400) | yes, for KGA, both units | yes, against KGA, both units | no: 0 to 3, zero in 50.25% |
| ImageNet-C SAR | only with copies across roles (390/400); **no** with copies together (362/400) | percentile bootstrap yes (coarse lower limit +0.0004), t interval over blocks no: not established | no: not resolved | no: 0 to 4, zero in 49.75% |

**ImageNet-C.** There are only three corruption types, all noise, and 135 cells per candidate (27 conditions x 5 stream seeds).
Many cells repeat: 80 distinct feature-outcome rows for SAR and 76 for EATA (135 for Tent). On average 84 (SAR) and 90 (EATA) of the 135
scored cells have a copy in their own fitting or calibration set. With copies together inclusion is lower (87.0% and 83.2%) and regret higher.

**The comparison of KGA with always adapt for ImageNet-C SAR is not resolved.** KGA is below always adapt in all 400
assignments, but that says only that the ordering on these cells does not depend on the folds. The interval over conditions
includes zero, and 22 of 27 conditions favour always adapt. The mean gap comes from five class-balanced (iid) conditions at
severities 1 and 3 where adaptation is very harmful.

## What can and cannot be said

- CIFAR-10-C regret hardly depends on the assignment (sd 0.00007), and neither does KGA's ordering against the fixed policies.
- ImageNet-C SAR depends on it strongly. The canonical 0.0348 is above always freeze (0.0319), whereas the average over
  assignments (0.0261; 0.0288 with copies together) is below it. Replacing the primary value by the average favours KGA and was decided after the results
  were known; if the average is quoted, the canonical value and its percentile should be quoted with it.
- ImageNet-C Tent cannot be told apart from always freeze. The canonical advantage (0.0139 against 0.0145) is not stable.
- "Zero false adaptations" is a property of single assignments, not of any panel.
- The share of assignments below a policy is not a p-value and gives no evidence about new corruptions or checkpoints.
- The fold-averaged regret is the expected regret of a gate with a randomly drawn assignment, not that of an ensemble.
- The intervals rest on 27 or 432 dependent conditions, or 6 or 9 blocks, ignore shared fits, and have no multiplicity correction.

## Checks

- The script was run twice with scikit-learn 1.9.0 and wrote byte-identical JSON (second run: 273 s on a less busy machine).
- The whole sweep was repeated with scikit-learn 1.8.0, numpy 2.4.4 and scipy 1.17.0 (output not saved in the repository).
  Every "yes/no" in section 5 and every "excludes zero" was the same. Share below both: ImageNet-C SAR 97.75%, Tent 40.75%, others
  unchanged. Zero false ADAPT: 72 / 92 / 84% on CIFAR-10-C and 49.5 / 49.75 / 49.25% on ImageNet-C (Tent / EATA / SAR).
- ImageNet-C Tent against always freeze: KGA is lower in 172 assignments, exactly equal in 107 and higher in 121. Over all
  assignments, 47% of its few ADAPT decisions were false (3% for SAR, 0.6% for EATA).
- Only 2 of 400 ImageNet-C SAR assignments have regret as high as the stored canonical value.
