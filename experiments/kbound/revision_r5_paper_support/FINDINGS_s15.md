# Findings, S15: the simple gates at KGA's own exposure

Retrospective and descriptive, on records that had been opened. Added after a request made in review for comparisons under matched adaptation exposure.
The design is in the script's docstring. It was written before the first run and was not changed afterwards.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s15_gates_matched_exposure.py

Output: `results/s15_gates_matched_exposure.json`, about 1 s.

**What is compared.** k is the number of KGA ADAPT decisions on a panel. Each gate adapts on the k cells of that panel that its signal ranks highest, and keeps the frozen model elsewhere.
Signals: change in confidence; fall in entropy; low marginal KL (drift); change in mapped confidence, with the map fitted on the other corruption types (ATC-style). Ties are taken in stored record order.
This is the definition the paper already uses for the point rule (Table `tab:add-cost`), here with KGA's stored decisions.

## Answer

- **CIFAR-10-C (Tent, EATA, SAR):** no simple gate at KGA's exposure had lower regret or fewer false ADAPT decisions than KGA.
- **ImageNet-C Tent:** no gate had lower regret or fewer false ADAPT decisions. k is 1, so this panel says almost nothing.
- **ImageNet-C EATA:** no gate had lower regret or fewer false ADAPT decisions. No interval excludes zero.
- **ImageNet-C SAR:** confidence, drift and ATC-style had **lower regret and fewer false ADAPT decisions than KGA**. Entropy had more of both. No interval excludes zero. k is 8. Always-freeze also had lower regret than KGA here.
- **Regret gaps that exclude zero under both intervals:** only those of the drift gate on the three CIFAR-10-C panels, in favour of KGA.
- **False ADAPT gaps that exclude zero under both intervals:** confidence, entropy and drift on CIFAR-10-C Tent and EATA, in favour of KGA.
- **No gap to the ATC-style gate, on any panel, excludes zero under both intervals.** No gap in favour of a gate does either.
- The point rule at KGA's exposure was again as good as KGA or better. KGA's ranking comes from the same prediction.

## Regret (pp), with the false ADAPT count in parentheses, all at KGA's exposure

| Panel (k) | KGA | Confidence | Entropy | Drift | ATC-style | *Point rule* |
|---|---|---|---|---|---|---|
| CIFAR-10-C Tent (1094) | 0.179 (0) | 1.428 (160) | 1.748 (179) | 12.595 (641) | 0.508 (81) | 0.179 (0) |
| CIFAR-10-C EATA (1207) | 0.160 (0) | 0.454 (76) | 0.513 (91) | 12.756 (552) | 0.359 (43) | 0.160 (0) |
| CIFAR-10-C SAR (1430) | 0.166 (1) | 0.192 (10) | 0.191 (12) | 11.813 (224) | 0.278 (56) | 0.165 (0) |
| ImageNet-C Tent (1) | 1.387 (0) | 1.429 (0) | 1.429 (0) | 1.478 (1) | 1.429 (0) | 1.387 (0) |
| ImageNet-C EATA (107) | 0.313 (0) | 0.544 (3) | 0.610 (3) | 1.129 (3) | 0.507 (3) | 0.218 (0) |
| ImageNet-C SAR (8) | 3.482 (2) | 3.166 (1) | 3.774 (3) | 3.152 (0) | 3.189 (1) | 2.723 (0) |

For orientation, the same gates at their own operating points, as already published: regret (ADAPT count, false ADAPT count).

| Panel | Confidence | Entropy | Drift | ATC-style | Always adapt | Always freeze |
|---|---|---|---|---|---|---|
| CIFAR-10-C Tent | 0.795 (1834, 541) | 0.812 (1812, 537) | 12.394 (0, 0) | 0.350 (1467, 240) | 0.798 (2160, 721) | 12.394 (0, 0) |
| CIFAR-10-C EATA | 0.270 (1613, 243) | 0.301 (1587, 240) | 13.134 (0, 0) | 0.198 (1443, 113) | 0.328 (2160, 559) | 13.134 (0, 0) |
| CIFAR-10-C SAR | 0.382 (1224, 0) | 0.571 (1139, 0) | 10.559 (900, 221) | 0.881 (1081, 0) | 0.034 (2160, 224) | 14.047 (0, 0) |
| ImageNet-C Tent | 1.640 (112, 59) | 1.707 (115, 62) | 1.446 (0, 0) | 1.682 (109, 58) | 1.906 (135, 75) | 1.446 (0, 0) |
| ImageNet-C EATA | 3.351 (11, 3) | 3.364 (10, 3) | 0.140 (131, 3) | 3.351 (10, 2) | 0.010 (135, 3) | 3.419 (0, 0) |
| ImageNet-C SAR | 3.212 (2, 1) | 3.816 (4, 3) | 3.412 (54, 6) | 3.179 (1, 0) | 5.293 (135, 21) | 3.189 (0, 0) |

## Gaps, gate at KGA's exposure minus KGA

Positive favours KGA. Brackets: 95% percentile bootstrap; 95% Student t. Clusters: six corruption types on CIFAR-10-C, nine noise-type x severity blocks on ImageNet-C.
`**` = both intervals exclude zero, `*` = bootstrap only. The share counts false ADAPT decisions among all scored cells, not among ADAPT decisions.

| Panel | Gate | Regret gap (pp) | False ADAPT share gap (% of all cells) |
|---|---|---|---|
| CIFAR-10-C Tent | Confidence | +1.248 [+0.257, +2.251; -0.288, +2.785]* | +7.407 [+3.704, +13.009; +0.270, +14.545]** |
| CIFAR-10-C Tent | Entropy | +1.569 [+0.328, +2.920; -0.377, +3.514]* | +8.287 [+4.722, +13.565; +1.674, +14.900]** |
| CIFAR-10-C Tent | Drift | +12.416 [+6.330, +18.093; +3.972, +20.859]** | +29.676 [+17.315, +39.815; +12.931, +46.421]** |
| CIFAR-10-C Tent | ATC-style | +0.329 [0.000, +0.663; -0.206, +0.864] | +3.750 [0.000, +10.324; -4.544, +12.044] |
| CIFAR-10-C Tent | *Point rule* | 0.000 [-0.011, +0.011; -0.015, +0.014] | 0.000 [0.000, 0.000; 0.000, 0.000] |
| CIFAR-10-C EATA | Confidence | +0.293 [+0.058, +0.637; -0.144, +0.731]* | +3.519 [+1.944, +4.861; +1.403, +5.634]** |
| CIFAR-10-C EATA | Entropy | +0.352 [+0.088, +0.741; -0.142, +0.847]* | +4.213 [+2.407, +5.694; +1.785, +6.641]** |
| CIFAR-10-C EATA | Drift | +12.596 [+6.221, +18.456; +3.808, +21.384]** | +25.556 [+12.731, +38.380; +7.053, +44.059]** |
| CIFAR-10-C EATA | ATC-style | +0.199 [+0.008, +0.413; -0.109, +0.506]* | +1.991 [0.000, +4.769; -1.605, +5.587] |
| CIFAR-10-C EATA | *Point rule* | -0.001 [-0.001, 0.000; -0.001, 0.000] | 0.000 [0.000, 0.000; 0.000, 0.000] |
| CIFAR-10-C SAR | Confidence | +0.026 [-0.016, +0.090; -0.055, +0.107] | +0.417 [0.000, +0.880; -0.267, +1.100] |
| CIFAR-10-C SAR | Entropy | +0.025 [-0.013, +0.090; -0.057, +0.106] | +0.509 [+0.046, +1.065; -0.238, +1.256]* |
| CIFAR-10-C SAR | Drift | +11.646 [+4.702, +18.500; +1.437, +21.856]** | +10.324 [+1.574, +19.494; -3.124, +23.772]* |
| CIFAR-10-C SAR | ATC-style | +0.112 [-0.036, +0.346; -0.181, +0.405] | +2.546 [+0.185, +5.972; -1.720, +6.812]* |
| CIFAR-10-C SAR | *Point rule* | -0.001 [-0.010, +0.007; -0.013, +0.011] | -0.046 [-0.139, 0.000; -0.165, +0.073] |
| ImageNet-C Tent | Confidence | +0.042 [-0.053, +0.179; -0.106, +0.191] | 0.000 [0.000, 0.000; 0.000, 0.000] |
| ImageNet-C Tent | Entropy | +0.042 [-0.053, +0.179; -0.106, +0.191] | 0.000 [0.000, 0.000; 0.000, 0.000] |
| ImageNet-C Tent | Drift | +0.091 [0.000, +0.214; -0.056, +0.239] | +0.741 [0.000, +2.222; -0.967, +2.449] |
| ImageNet-C Tent | ATC-style | +0.042 [-0.053, +0.179; -0.106, +0.191] | 0.000 [0.000, 0.000; 0.000, 0.000] |
| ImageNet-C Tent | *Point rule* | 0.000 [0.000, 0.000; 0.000, 0.000] | 0.000 [0.000, 0.000; 0.000, 0.000] |
| ImageNet-C EATA | Confidence | +0.231 [-0.146, +0.678; -0.291, +0.754] | +2.222 [0.000, +5.185; -1.401, +5.846] |
| ImageNet-C EATA | Entropy | +0.297 [-0.100, +0.756; -0.245, +0.840] | +2.222 [0.000, +5.185; -1.401, +5.846] |
| ImageNet-C EATA | Drift | +0.816 [-0.246, +2.431; -0.963, +2.595] | +2.222 [0.000, +5.185; -1.401, +5.846] |
| ImageNet-C EATA | ATC-style | +0.194 [-0.056, +0.485; -0.149, +0.537] | +2.222 [0.000, +5.185; -1.401, +5.846] |
| ImageNet-C EATA | *Point rule* | -0.095 [-0.240, +0.038; -0.269, +0.080] | 0.000 [0.000, 0.000; 0.000, 0.000] |
| ImageNet-C SAR | Confidence | -0.316 [-1.016, +0.263; -1.121, +0.490] | -0.741 [-2.963, +1.481; -3.820, +2.339] |
| ImageNet-C SAR | Entropy | +0.291 [-0.759, +1.322; -1.001, +1.584] | +0.741 [-2.963, +4.444; -4.015, +5.496] |
| ImageNet-C SAR | Drift | -0.330 [-1.021, +0.241; -1.124, +0.464] | -1.481 [-3.704, 0.000; -3.741, +0.778] |
| ImageNet-C SAR | ATC-style | -0.293 [-0.814, +0.134; -0.890, +0.304] | -0.741 [-2.222, 0.000; -2.449, +0.967] |
| ImageNet-C SAR | *Point rule* | -0.759 [-1.466, -0.133; -1.608, +0.091]* | -1.481 [-3.704, 0.000; -3.741, +0.778] |

## Panel by panel

- **CIFAR-10-C Tent.** All four gates had higher regret and more false ADAPT decisions (81 to 641, against 0). The regret gaps to confidence and entropy exclude zero under the bootstrap only. The gaps to the ATC-style gate come from two of the six types and exclude zero under neither interval.
- **CIFAR-10-C EATA.** The same pattern (43 to 552 false ADAPT decisions, against 0). The regret gap to the ATC-style gate excludes zero under the bootstrap only.
- **CIFAR-10-C SAR.** Confidence and entropy came close to KGA: regret 0.192 and 0.191 against 0.166, with 10 and 12 false ADAPT decisions against 1. Neither regret gap excludes zero under either interval. At their own operating points their regret was 0.382 and 0.571, so the point gap to KGA is much smaller at equal exposure (0.03 instead of 0.22 and 0.41).
- **ImageNet-C Tent.** One ADAPT decision per rule. Confidence, entropy and ATC-style tie with KGA at no false ADAPT; drift made one.
- **ImageNet-C EATA.** Every gate accepted all three cells with B <= 0; KGA accepted none. The regret gaps are 0.19 to 0.82 points.
- **ImageNet-C SAR.** KGA made two false ADAPT decisions in eight. Drift made none, confidence and ATC-style one, entropy three. The top eight cells of every signal, including KGA's own prediction, share no cell with KGA's eight. For the prediction this can happen because KGA's radii differ greatly between folds.

## Notes on the signals

- **Drift.** The direction follows the gate's definition: adapt at low KL. It was already known that benefit rises with KL on all six panels, so this gate was expected to rank badly. The large gaps to it are weak evidence for KGA. The direction was not turned, because that would use the benefits of the scored cells.
- **Forced exposure.** Confidence, entropy and ATC-style adapt on fewer than k cells by themselves on CIFAR-10-C SAR, ImageNet-C EATA and ImageNet-C SAR. There the matched version also adapts on cells where the signal is zero or negative, that is, against the gate's own advice. The drift gate never adapts by itself on CIFAR-10-C Tent and EATA and on ImageNet-C Tent, so there every matched ADAPT is above its own threshold.
- **Ties matter in one panel.** The ATC-style map is a step function. On ImageNet-C SAR 42 cells tie at the cut and 7 of them are taken. Over all choices its regret is 2.757 to 3.354 (below KGA's 3.482 in every case) and its false ADAPT count 0 to 2, so "fewer than KGA" depends on the tie rule. Elsewhere ties move a gate's regret by at most 0.02 points and its false ADAPT count by at most 6, and change no answer.
- **ATC-style map fitted on KGA's own cells (secondary).** Same answers: worse than KGA on every panel except ImageNet-C SAR (3.305, one false ADAPT; ties again 0 to 2). No gap excludes zero under both intervals.

## Limits

- Ranking all scored cells and taking the top k is a diagnostic of how well a signal orders cells. It is not a rule that could be deployed without a threshold.
- Retrospective, on records that had been opened. The gates' own results, and those of the point rule at KGA's exposure, were known.
- One source checkpoint per benchmark.
- No adjustment for multiplicity.
- Few clusters. The bootstrap is too narrow with six types, and the t interval assumes normal cluster means (FINDINGS_s10.md). The choice of the top k is held fixed in both.
- **Copies on ImageNet-C.** 99 of 135 EATA and 91 of 135 SAR cells have an exact copy in their stream seed (FINDINGS_s9.md). Copies count as separate cells, and a copy of a scored cell can sit in the data behind KGA's stored decision. They never cross a block. The comparison was not repeated with copies kept together. The nine blocks come from only three noise types.
- KGA is scored on corruption types it was trained on; the ATC-style map did not see the scored type. The secondary analysis removes that difference.
- KGA learns from measured benefits on 11 features. Confidence, entropy and the drift ranking use no fitted quantity here. The comparison is of signals with unequal information.

## Checks

- Regret (1e-12), ADAPT and false ADAPT counts of KGA, the point rule and the four gates at their own operating points equal the stored nine-rule comparison on all six panels. The ATC-style signal reproduces that gate's decision in every cell.
- Regret and false ADAPT counts of the confidence, entropy and drift gates at KGA's exposure were recomputed from the raw records with separate code, and agree.
- **Software.** Main block: scikit-learn 1.9.0, numpy 2.3.5, Python 3.11.14, the versions of the nine-rule comparison. The field `other_environment` holds the run under scikit-learn 1.8.0, numpy 2.4.4, Python 3.12.7 (made with `--out FILE`, added with `--attach-other FILE`). All gaps and intervals are identical. KGA is not refitted; its stored decisions come from 1.8.0.
- The point-rule row differs from Table `tab:add-cost` on some panels, because that table refits KGA (for example k = 2 instead of 1 on ImageNet-C Tent).

## Supported

- "At KGA's own exposure, none of the four simple gates had lower regret or fewer false adaptations than KGA on the three CIFAR-10-C panels, ImageNet-C Tent or ImageNet-C EATA; on ImageNet-C SAR three of the four had both, with eight adaptations and intervals that include zero."

## Not supported

- That KGA has an established regret advantage at equal exposure over the confidence, entropy or ATC-style gate on any panel.
- That KGA orders cells better than the ATC-style signal as an established result.
- That any gate is established as better than KGA on ImageNet-C SAR.
