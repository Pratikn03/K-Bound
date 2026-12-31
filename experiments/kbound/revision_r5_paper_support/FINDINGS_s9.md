# Findings, S9: exact duplicate cells, and the cross-fit with copies kept together

Retrospective and descriptive. Added in revision, after an independent check of S5 had already computed the main quantities in
scratch code. Conditional on one source checkpoint per benchmark; the five seeds are stream seeds.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s9_duplicate_cells.py

Output: `results/s9_duplicate_cells.json`. Run time 276 s with 6 workers (macOS/arm64, Python 3.11.14, numpy 2.3.5, scipy 1.17.1,
scikit-learn 1.9.0). The saved file was made with the extra option `--attach-other FILE`, which only fills the field
`other_environment`; FILE is the output of the same script (`--out FILE`) under scikit-learn 1.8.0, numpy 2.4.4, scipy 1.17.0.
The field `census.other_imagenetc_record_sets` (section 9; three record sets) was added to the saved file afterwards with `--census-other-only`, which runs no
cross-fit and leaves every other field as it is.

## Bottom line

- On ImageNet-C, 99 of 135 EATA cells and 91 of 135 SAR cells have an exact copy in the same stream seed. The other four panels have none.
- With copies kept together, no ordering of KGA's mean regret against the fixed policies changes. KGA's regret rises and inclusion
  falls below the nominal 90%: 83.2% for EATA, 87.0% for SAR.
- ImageNet-C SAR is below both fixed policies in 90.5% of assignments, not 97.5%. The 90.5% belongs to this grouping rule; four other rules tried in an
  independent check give 84% to 93%, all below 95%. The gap to always freeze is about half as large, and
  whether it excludes zero over the nine blocks depends on the interval method.

## Design

- **Twin**: identical Z (11 features) and identical B, same candidate and stream seed, exact equality.
- **Why not one shared id**: `controlled_grid_crossfit` raises an error on repeated sample ids. The script therefore mirrors its
  splitting code with the twin group as the unit. A group takes the smallest id string of its members; groups are dealt
  round-robin to the same five score folds in the same hash order; calibration takes whole groups in hash order until the
  library's target number of cells is reached (the last group may overshoot); the rest is the fitting set.
- **Unchanged**: regressor and its seed, exact-rank radius with one residual per cell, alpha = 0.10, decision rule, salts, summary code
  (S5's own functions). All cells stay in and all are scored.
- **Assertions, all passed**: no (Z, B) row is shared between the score, fitting and calibration sets in any fold of any assignment;
  with every cell as its own group the mirror gives the library's fold hashes, predictions, radii and actions exactly on all six
  panels; panels without twins equal S5 exactly, for every assignment and every gap.
- Keeping copies together changes three things at once: no copy of a scored cell is used for it, folds have unequal numbers of cells, and
  the fitting and calibration sets hold fewer distinct rows. The changes below are the joint effect; they are not split up.

## 1. Census

| Record set | Cells | Distinct (Z, B) rows | Cells with an exact twin | Cells with a Z-only twin |
|---|---|---|---|---|
| CIFAR-10-C Tent / EATA / SAR | 2160 each | 2160 each | 0 | 0 |
| ImageNet-C Tent | 135 | 135 | 0 | 0 |
| ImageNet-C EATA | 135 | **76** | **99** | 0 |
| ImageNet-C SAR | 135 | **80** | **91** | 0 |
| ImageNet-R (10 backbones) | 480 | 480 | 0 | 0 |
| CIFAR-10.1 | 120 | 120 | 0 | 0 |
| Camelyon17, grid (`camelyon17_b_v2`) | 324 | 324 | 0 | 108 |
| Camelyon17, transfer (`camelyon17_ood`) | 540 | 540 | 0 | 0 |
| RxRx1 | 2160 | 2160 | 0 | 0 |
| iWildCam | 864 | 864 | 0 | 0 |
| Office-Home | 1102 | 1102 | 0 | 0 |
| PACS (per-cell files) | 144 | 144 | 0 | 0 |

Counts are within file, candidate, stream seed and split. "Distinct rows" is the sum over these units. The JSON has every unit and lists the files without per-cell records.

**Which factor has no effect.** In every twin group the only field of the condition string that differs is the last one, the stream composition
(iid / imbalanced / single_class). Regime and aggressiveness have one value each in this panel. Every twin cell has a recorded
update norm of exactly 0. Where the update norm is 0 (114 of 135 cells for EATA and for SAR), composition never changes B within a block
and seed; it changes Z in only 15 (EATA) and 23 (SAR) of these cells, all in stream seed 0. Where the update norm is not
0 (21 cells each, all iid), composition does matter. Twin groups never cross a noise-by-severity block.

| Twin groups | severity 1 | severity 3 | severity 5 |
|---|---|---|---|
| EATA | 13 imbalanced = single_class | 7 all three; 5 imbalanced = single_class; 1 iid = single_class | 12 all three; 2 iid = single_class |
| SAR | 12 imbalanced = single_class | 7 all three; 5 imbalanced = single_class | 12 all three |

Distinct rows per stream seed, out of 27: EATA 23, 15, 12, 13, 13; SAR 27, 15, 12, 13, 13. SAR has no twins in stream seed 0.

**Further repetition, not removed here.**
- The 15 (EATA) and 23 (SAR) cells above share B, but not Z, with a cell of their block. Their outcome is a copy although the row is not.
- 93 of the 135 rows are identical in the EATA and the SAR panel (2, 21, 24, 23, 23 by stream seed). The two panels are not independent evidence.
- Rows also repeat across candidates in Office-Home (176 of 1102 cells) and iWildCam (385 of 864). Analyses that pool candidates can meet
  copies there. Their effect was not examined.
- The 108 Z-only cells of Camelyon17 are SAR pairs, online against episodic, with the same features and a different B.

## 2. Copies in the split of the canonical pipeline (S5)

| ImageNet-C, mean over 400 assignments | EATA | SAR |
|---|---|---|
| Scored cells (of 135) with a copy in their fitting or calibration set | 90.3 | 84.2 |
| in the fitting set / in the calibration set | 62.6 / 47.7 | 59.0 / 45.3 |
| in the canonical assignment, either set | 86 | 78 |
| Same, copies kept together | 0 | 0 |

## 3. Side by side with S5

CIFAR-10-C Tent, EATA and SAR and ImageNet-C Tent: **identical to S5** in every assignment and every gap. FINDINGS_s5.md stands for them.

| ImageNet-C, 400 assignments | EATA, S5 | EATA, copies together | SAR, S5 | SAR, copies together |
|---|---|---|---|---|
| Always adapt / always freeze (unchanged) | 0.00010 / 0.03419 | same | 0.05293 / 0.03189 | same |
| KGA mean regret (sd) | 0.00342 (0.00097) | **0.00896 (0.00278)** | 0.02608 (0.00284) | **0.02885 (0.00225)** |
| min / 2.5% | 0.00082 / 0.00165 | 0.00283 / 0.00419 | 0.01469 / 0.02083 | 0.02141 / 0.02422 |
| median | 0.00340 | 0.00866 | 0.02624 | 0.02903 |
| 97.5% / max | 0.00539 / 0.00693 | 0.01487 / 0.01814 | 0.03187 / 0.03857 | 0.03288 / 0.03530 |
| Below always adapt | 0% | 0% | 100% | 100% |
| Below always freeze | 100% | 100% | 97.5% | **90.5%** |
| Below both | 0% | 0% | 97.5% | **90.5%** |
| ADAPT, mean [range] | 105.2 [88, 120] | 84.7 [52, 109] | 21.3 [3, 50] | 11.2 [0, 30] |
| FREEZE | 0.4 [0, 2] | 0.2 [0, 1] | 8.0 [1, 17] | 9.6 [2, 26] |
| ABSTAIN | 29.4 [13, 46] | 50.1 [26, 83] | 105.7 [71, 126] | 114.2 [88, 132] |
| False ADAPT | 0.68 [0, 3] | 0.38 [0, 3] | 0.65 [0, 4] | 0.32 [0, 3] |
| False FREEZE | 0.40 [0, 2] | 0.19 [0, 1] | 0.45 [0, 6] | **2.53 [0, 17]** |
| Zero false ADAPT | 50.25% | 68.25% | 49.75% | 72.5% |
| Zero wrong decisions | 29.5% | 55.5% | 38.75% | 22.5% |
| Inclusion %, mean [range] | 93.1 [85.2, 98.5] | **83.2 [67.4, 94.8]** | 91.1 [85.2, 95.6] | **87.0 [73.3, 95.6]** |
| Assignments with inclusion of at least 90% | 90.25% | 7.25% | 70.75% | 26.5% |
| Point rule: mean regret (sd) | 0.00009 (0.00006) | 0.00012 (0.00007) | 0.01692 (0.00550) | 0.02137 (0.00593) |
| Point rule: false ADAPT | 2.3 [1, 3] | 2.4 [1, 3] | 7.1 [2, 14] | 6.7 [2, 15] |
| Point rule: below both | 22.25% | 5.25% | 99.25% | 95.75% |
| Point rule: below KGA | 100% | 100% | 93.5% | 89.5% |

Fold-averaged gaps (positive favours KGA; 95% percentile bootstrap as in S5; units = favouring KGA / the fixed policy):

| Panel, against | | Gap | 27 conditions | Units | 9 blocks | Units |
|---|---|---|---|---|---|---|
| EATA, always adapt | S5 | -0.00333 | [-0.00438, -0.00235] | 1/26 | [-0.00474, -0.00210] | 0/9 |
| | together | -0.00887 | [-0.01010, -0.00751] | 1/26 | [-0.01075, -0.00691] | 0/9 |
| EATA, always freeze | S5 | +0.03076 | [+0.02228, +0.03941] | 27/0 | [+0.01670, +0.04583] | 9/0 |
| | together | +0.02523 | [+0.01777, +0.03290] | 27/0 | [+0.01295, +0.03867] | 9/0 |
| SAR, always adapt | S5 | +0.02686 | [-0.01555, +0.07873] | 5/22 | [-0.01593, +0.07163] | 5/4 |
| | together | +0.02409 | [-0.01946, +0.07723] | 5/22 | [-0.02108, +0.07114] | 5/4 |
| SAR, always freeze | S5 | +0.00582 | [+0.00205, +0.00931] | 23/4 | [+0.00039, +0.01159] | 6/3 |
| | together | +0.00305 | [+0.00109, +0.00485] | 22/5 | [+0.00019, +0.00605] | 7/2 |

The conditions of a block are partly copies of each other, so the interval over 27 conditions is too narrow. Read the nine-block interval.

**The SAR block interval is fragile** (extra check, added after the first run). A percentile bootstrap over nine units tends to be too narrow. A
Student t interval over the same nine block means includes zero: [-0.00058, +0.00668] with copies together, and already
[-0.00113, +0.01277] in S5. The EATA conclusions are the same with either method.

## 4. Canonical (unsalted) assignment with copies kept together

| ImageNet-C | Regret | ADAPT/FREEZE/ABSTAIN | False ADAPT | False FREEZE | Inclusion | Point rule: regret; false ADAPT |
|---|---|---|---|---|---|---|
| Tent (no twins, as in S5) | 0.01382 | 3/2/130 | 1 | 0 | 91.9% | 0.01112; 23 |
| EATA, S5 | 0.00313 | 107/1/27 | 0 | 1 | 95.6% | 0.00013; 2 |
| EATA, together | 0.00591 | 96/0/39 | 0 | 0 | 79.3% | 0.00010; 3 |
| SAR, S5 | 0.03482 | 8/2/125 | 2 | 0 | 93.3% | 0.02093; 8 |
| SAR, together | 0.02903 | 6/11/118 | 0 | 10 | 80.0% | 0.03179; 10 |

These folds are not the canonical folds with copies moved; dealing groups instead of cells also moves cells without twins. The SAR value also
**depends on the software version**: under scikit-learn 1.8.0 / numpy 2.4.4, the versions behind the stored primary numbers, the actions are
0/11/124 and the regret is 0.03189, exactly that of always freeze. It must not be quoted as an improvement on the primary 0.03482.
The stored primary value lies at percentile 99.75 of the 400 regrets with copies together (99.5 in S5).

## 5. Effective sample size

Distinct rows out of 135: Tent 135, EATA 76, SAR 80. Per fold (average over scored cells and assignments):

| ImageNet-C | Calibration cells | Distinct calibration rows m | mean m/(m+1) | Observed inclusion | Fitting cells | Distinct fitting rows |
|---|---|---|---|---|---|---|
| EATA, S5 | 9.0 | 7.5 | 88.1% | 93.1% | 12.6 | 9.7 |
| EATA, together | 9.6 | 5.4 | 83.5% | 83.2% | 11.7 | 6.7 |
| SAR, S5 | 9.0 | 7.6 | 88.2% | 91.1% | 12.6 | 9.8 |
| SAR, together | 9.5 | 5.6 | 83.8% | 87.0% | 11.7 | 7.1 |

With 9 to 18 calibration cells the radius is the largest calibration residual. If the m distinct rows and the scored row were exchangeable,
inclusion would be about m/(m+1), and 90% needs m of at least 9. With copies together there are only five to six distinct rows, so
inclusion below 90% is what one would expect. For EATA, inclusion in S5 is 5.0 points above
this reference and with copies together it is not (-0.3), which is consistent with copies of scored cells in the calibration and fitting sets. For SAR the
excess is about the same in both (2.9 and 3.2 points), so it says nothing about copies. This is a reference calculation, not a guarantee or a test.

## 6. Which sentences the numbers support with copies kept together

**ImageNet-C Tent.** Nothing changes: no twins. Not distinguishable from always freeze; below both fixed policies in 43.0% of assignments.

**ImageNet-C EATA.**
- "KGA's regret was below always freeze and above always adapt in every one of the 400 assignments." Supported.
- "The gap to always freeze excludes zero over the nine blocks (+0.0252 [0.0130, 0.0387])", and to always adapt, against KGA
  (-0.0089 [-0.0108, -0.0069]). Supported.
- "Inclusion was 83.2% on average (67.4% to 94.8%)", below the nominal 90%. Supported.
- "Inclusion was at or above 90%" is not supported.

**ImageNet-C SAR.**
- "Below both fixed policies in 90.5% of assignments (362 of 400)." Supported. "In at least 95%" is not supported.
- "Mean regret over assignments 0.0288, against 0.0319 for always freeze." Supported.
- "The gap to always freeze excludes zero over the nine blocks" holds for the percentile bootstrap (+0.0030 [0.0002, 0.0061]) and not for the t
  interval. Quote the interval and call the advantage small and uncertain; do not call it established.
- "KGA differs from always adapt" is not supported (interval includes zero), as in S5.
- "Inclusion was 87.0% on average (73.3% to 95.6%)", below the nominal 90%. Supported.
- "False adaptations were rare (mean 0.32, at most 3 of 135 cells)." Supported, with only 11.2 ADAPT decisions on average. This is
  not a better error rate than in S5: the false share of ADAPT decisions is 2.9% here and 3.1% there. About a
  quarter (26%) of its FREEZE decisions were false, against 6% in S5.

## 7. Statements of FINDINGS_s5.md that must be weakened

1. Section 5, ImageNet-C SAR, "yes (390/400)" for below both in at least 95%: with copies together 362/400, so **no**.
2. Section 5, ImageNet-C SAR, gap to always freeze "yes, for KGA, both units (coarse lower limit +0.0004)": gap +0.0030 instead of +0.0058, coarse
   lower limit +0.0002, and zero is inside the t interval (as it already is in S5). The interval over conditions should not be used as support.
3. "The average over assignments (0.0261) is below" always freeze: still true, but the average is 0.0288 and about half the margin goes.
4. Section 3, inclusion of 93.1% (EATA) and 91.1% (SAR): these depend on copies being allowed across roles; 83.2% and 87.0% otherwise.
5. Sections 2 and 3, all ImageNet-C EATA and SAR regrets and counts: they describe the canonical pipeline with copies allowed. EATA's mean regret is
   2.6 times as large with copies together.
6. "Copies of a scored cell can be in its own fitting or calibration set" is too mild: on average 90 (EATA) and 84 (SAR) of 135 scored cells.
7. No weakening needed, but a change: the point rule still has lower mean regret than KGA on every panel. Its regret for EATA (0.00012) is now slightly above always adapt (0.00010).

The primary ImageNet-C EATA and SAR values come from the same canonical pipeline, with copies of 86 and 78 scored cells in the split. That
has to be disclosed beside them.

## 8. Comparison with the independent check

| | Independent check | Here |
|---|---|---|
| Cells with a twin, EATA / SAR | 99 / 91 | 99 / 91 |
| SAR mean regret; below both; inclusion | 0.0289; 90.5%; 87.0% | 0.0288; 90.5%; 87.0% |
| SAR gap to always freeze; conditions; blocks | +0.0030; [0.0011, 0.0049]; [0.0002, 0.0061] | +0.0030; [0.0011, 0.0048]; [0.0002, 0.0061] |
| EATA mean regret; inclusion | 0.0090; 83.2% | 0.0090; 83.2% |

There is no difference beyond the last printed digit: 0.028847 against 0.0289 and 0.004847 against 0.0049, which fits rounding from an already
rounded value (0.02885, 0.00485). The check's code uses the same grouping rule (smallest id, round-robin over groups, whole groups until the target),
so the agreement confirms the arithmetic and not the choice of rule. Other ways of grouping give 84% to 93% for SAR below both, and one of them a nine-block interval that includes zero.

## 9. Census of three further ImageNet-C record sets

Counts only, added later; no cross-fit was repeated on these sets. Same definition of a copy as above. B is the stored benefit, or adapted minus
frozen accuracy where the file holds only the two accuracies. No cell has a Z-only twin, and every copied cell has a recorded update norm of 0.

| Record set | Used by | Candidate, stream seed | Cells | Distinct (Z, B) rows | Cells with an exact copy | Copies differ in |
|---|---|---|---|---|---|---|
| 108-cell panel | main Table 10, Tables S4 and S10 | Tent | 36 | 36 | 0 | |
| | | EATA | 36 | 34 | **4** | regime (2 cells); regime and aggressiveness (2 cells) |
| | | SAR | 36 | 35 | **2** | aggressiveness |
| Corrected-BatchNorm SAR | Table S7 | SAR, seed 0 | 27 | 21 | **10** | composition |
| | | SAR, seed 1 | 27 | 21 | **10** | composition |
| | | SAR, seed 2 (restarted run) | 27 | 20 | **13** | composition |
| | | SAR, seed 3 | 27 | 17 | **16** | composition |
| | | SAR, seed 4 | 27 | 21 | **12** | composition |
| | | SAR, all five seeds | 135 | 100 | **61** | composition |
| Interrupted first run of seed 2 | no table | SAR, seed 2 | 25 | 19 | 11 | composition |
| Five-arm matched SAR study | Table S9 | Arm 1 (BatchNorm statistics only) | 27 | 9 | **27** | composition |
| | | Arm 2 (reference SAR) | 27 | 14 | **22** | composition |
| | | Arm 3 (rate only) | 27 | 14 | **22** | composition |
| | | Arm 4 (mask only) | 27 | 14 | **22** | composition |
| | | Arm 5 (combined) | 27 | 14 | **22** | composition |

Files, under `experiments/kbound/results/`: `imagenetc_noise_sarfix/checkpoint.json`; `imagenetc_sar_bncorrected_v2/` (seeds 0 and 1, and the interrupted
seed 2); `imagenetc_sar_bncorrected_v2_seed2_restart_20260913/` (seeds 2 to 4); `task4_matched_sar_v1/raw/` (five JSON-lines files, one stream
seed). The 108-cell file records no stream seed. The records behind Table S17 were not found and are not counted.

**What this means.** The KGA and fitted-rule rows for EATA and SAR in main Table 10 and Tables S4 and S10, and for SAR in Table S7, come from panels in
which a copy of a scored cell can sit in the data used to fit or calibrate its decision; this concerns few cells of the 108-cell panel but 61 of
the 135 cells behind Table S7 and 22 to 27 of the 27 cells of every arm behind Table S9, and its effect on those tables was not measured.

## Checks

- Run three times under scikit-learn 1.9.0: panels and twin census identical each time (extra fields were added between runs).
- Repeated under scikit-learn 1.8.0 (`other_environment`), copies together: SAR mean regret 0.0288, below both 90.75%, inclusion 86.9%, gap to always freeze
  +0.0031 [0.0003, 0.0061] over blocks, t interval again including zero; EATA 0.0090, 83.1%. The canonical SAR assignment differs (section 4).
- Not examined: the effect of the copies counted in section 9, near-duplicates in the other record sets, copies across candidates, and the effect of twins on other ImageNet-C analyses.
