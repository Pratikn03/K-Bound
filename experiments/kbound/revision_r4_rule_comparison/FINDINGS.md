# Nine decision rules beyond CIFAR-10-C Tent

Retrospective and descriptive; saved records only, nothing refitted. Regret is on the accuracy scale (0.001 = 0.1 percentage points).

## Short answer

The Tent result only partly extends. KGA has the lowest regret among non-KGA-derived gates on four of six panels (all three CIFAR-10-C candidates and ImageNet-C Tent). It does not on ImageNet-C EATA (behind drift/KL) or ImageNet-C SAR (behind ATC, confidence and drift/KL). Of the four, CIFAR-10-C EATA (against ATC) and ImageNet-C Tent are not distinguishable from zero.

| Panel | KGA regret | Best external rule | Its regret | Lower regret than all four? | Intervals (types) all exclude zero? | Fewer false adaptations than all four? |
|---|---:|---|---:|---|---|---|
| CIFAR-10-C Tent | 0.00179 | ATC-style | 0.00350 | yes | yes | no: tie at 0 with drift/KL |
| CIFAR-10-C EATA | 0.00160 | ATC-style | 0.00198 | yes | no (drift/KL only) | no: tie at 0 with drift/KL |
| CIFAR-10-C SAR | 0.00166 | Confidence | 0.00382 | yes | yes, barely | no: 1 against 0 for three rules |
| ImageNet-C Tent | 0.01387 | Drift/KL (never adapts) | 0.01446 | yes, by one ADAPT | no (none) | no: tie at 0 with drift/KL |
| ImageNet-C EATA | 0.00313 | Drift/KL | 0.00140 | **no** | no | yes, 0 against 2-3 |
| ImageNet-C SAR | 0.03482 | ATC-style | 0.03179 | **no** | no | no: 2 against 0 and 1 |

- The point-benefit gate (KGA's own prediction, no interval) has lower regret than KGA on **all six** panels, and more false adaptations on all six (88, 70, 142, 22, 2, 8 against 0, 0, 1, 0, 0, 2). The interval buys safety at a price in regret.
- KGA beats both fixed policies on CIFAR-10-C Tent and EATA and on ImageNet-C Tent; it loses to always-adapt on CIFAR-10-C SAR and ImageNet-C EATA, and to always-freeze on ImageNet-C SAR.
- What can be said on CIFAR-10-C: KGA has lower regret than all four external gates for all three candidates, with 0, 0 and 1 false adaptations in 2,160 cells each.

## Reproduction check (run first)

Exact. All nine rows of Tables S11 and S12 were recomputed from the canonical per-cell records: identical ADAPT/FREEZE/ABSTAIN counts, and maximum absolute difference 0.0 in regret, mean score, FA_u and FF_u against `experiments/kbound/results/task3_decision_rules_v1/task3_part_a_decision_rules.json`, the stored output of the generator `docs/research/kbound/scripts/evaluate_task3_decision_rules.py`. The generator was read, not run (it writes into the repository). On all six panels KGA's counts and regret also match `canonical_panel_results.json`.

## Design

The script's docstring, written before any new panel was run. The script's SHA-256 was the same before the reproduction-only run and after the full run.

```text
Nine decision rules beyond CIFAR-10-C Tent: EATA, SAR and three ImageNet-C candidates.

DESIGN (written before any new panel was run; not changed after seeing results)
------------------------------------------------------------------------------
Known beforehand: the published Tent table; KGA, always-adapt and always-freeze regret and KGA
action counts on every panel (canonical_panel_results.json). Not looked at beforehand: any
external gate, the point-benefit gate or the margin gate on the five new panels.

Source of the rules: docs/research/kbound/scripts/evaluate_task3_decision_rules.py, the generator
of supplement Tables S11/S12. Definitions are copied from it without change.
  always adapt / always freeze
  confidence gate  ADAPT iff post_conf > pre_conf, else FREEZE. No threshold is fitted.
  entropy gate     ADAPT iff entropy_drop > 0, else FREEZE. No threshold is fitted.
  drift/KL gate    ADAPT iff marginal_KL <= tau. For each corruption type, tau is the largest value
                   seen on the OTHER corruption types (all seeds, measured benefits used) at which
                   the share of B < 0 among accepted cells is <= 0.10; none -> never adapt.
  ATC-style        isotonic map confidence -> accuracy, fitted on frozen and adapted (confidence,
                   accuracy) pairs of the OTHER corruption types (all seeds). ADAPT iff mapped
                   post_conf > mapped pre_conf; ties FREEZE.
  point-benefit    ADAPT iff KGA's prediction > 0, else FREEZE.           (KGA ablation)
  median-radius margin  prediction against +/- m, m = median KGA radius over the other corruption
                   types; ABSTAIN between.                               (KGA ablation)
  KGA              the stored canonical action: 5-fold, per-seed, outcome-disjoint cross-fit.
Predictions, radii and actions of KGA are the stored canonical arrays; nothing is refitted.
External rules = confidence, entropy, drift/KL, ATC-style.

Panels: cifar10c tent (reproduction), eata, sar (2,160 cells each); imagenetc tent, eata, sar
(135 cells each, 3 corruption types). All nine rules are computable from the 11 stored features on
every panel; on ImageNet-C the leave-one-type-out gates calibrate on two types (90 cells).

Gate: the Tent panel must reproduce the stored generator output within 1e-12 before others run.

Metrics: mean score; regret = mean(max(a0, aa) - chosen), ABSTAIN keeps frozen; A/F/U counts; false
adaptations = ADAPT and B <= 0; false freezes = FREEZE and B >= 0.

Paired difference = rule regret minus KGA regret (positive favours KGA), 95% percentile bootstrap,
20,000 replicates, actions and thresholds held fixed.
  Primary unit: corruption type (6 on CIFAR-10-C; only 3 on ImageNet-C, so very coarse there).
  Secondary unit: semantic group (condition without the replicate suffix, pooled over seeds),
  resampled within corruption type, hence conditional on the observed types.
Intervals are pointwise, unadjusted, retrospective.

Verdicts, per panel:
  ahead on regret            KGA regret strictly below each of the four external rules (point value);
                             whether each type-bootstrap interval excludes zero is given separately.
  ahead on false adaptation  KGA count strictly below each of the four. A tie is NOT ahead (a gate that
                             never adapts has zero by construction) and is named as a tie.
  best external rule         the lowest-regret external rule.

Pre-declared sensitivity (information parity). KGA trains on other cells of the SAME corruption types
within a seed; drift/KL and ATC as published do not see the scored type. They are therefore also
calibrated on exactly the cells KGA used for fit + calibration (complement of KGA's score fold,
same seed). Reported separately; it does not alter the primary verdicts.
```

## Panels

Differences are rule regret minus KGA regret: **positive favours KGA**. "False adapt" is ADAPT with B <= 0; "false freeze" is FREEZE with B >= 0.

### cifar10c/tent (n=2160, B<=0: 721, B<0: 714)

| Rule | Regret | Mean score | A / F / U | False adapt | False freeze | Rule - KGA regret | 95% CI, types | 95% CI, groups | Types favouring KGA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always Adapt | 0.00798 | 0.7869 | 2160 / 0 / 0 | 721 | 0 | +0.00618 | [+0.00231, +0.00954] | [+0.00422, +0.00822] | 5/6 |
| Always Freeze | 0.12394 | 0.6709 | 0 / 2160 / 0 | 0 | 1446 | +0.12214 | [+0.06251, +0.17767] | [+0.10420, +0.14028] | 6/6 |
| Confidence gate | 0.00795 | 0.7869 | 1834 / 326 / 0 | 541 | 151 | +0.00616 | [+0.00253, +0.00891] | [+0.00424, +0.00815] | 5/6 |
| Entropy gate | 0.00812 | 0.7868 | 1812 / 348 / 0 | 537 | 169 | +0.00632 | [+0.00273, +0.00896] | [+0.00439, +0.00832] | 5/6 |
| Drift/KL gate | 0.12394 | 0.6709 | 0 / 2160 / 0 | 0 | 1446 | +0.12214 | [+0.06251, +0.17767] | [+0.10420, +0.14028] | 6/6 |
| ATC-style estimator | 0.00350 | 0.7914 | 1467 / 693 / 0 | 240 | 218 | +0.00171 | [+0.00011, +0.00355] | [+0.00074, +0.00270] | 5/6 |
| Point-benefit gate | 0.00036 | 0.7945 | 1471 / 689 / 0 | 88 | 59 | -0.00144 | [-0.00314, -0.00017] | [-0.00191, -0.00098] | 2/6 |
| Median-radius margin gate | 0.00184 | 0.7930 | 1090 / 328 / 742 | 0 | 1 | +0.00005 | [+0.00000, +0.00014] | [-0.00003, +0.00014] | 2/6 |
| KGA calibrated interval gate | 0.00179 | 0.7931 | 1094 / 334 / 732 | 0 | 0 | - | - | - | - |
| *Sensitivity: Drift/KL gate, KGA's folds* | 0.12394 | 0.6709 | 4 / 2156 / 0 | 4 | 1446 | +0.12215 | [+0.06253, +0.17768] | [+0.10420, +0.14029] | 6/6 |
| *Sensitivity: ATC-style estimator, KGA's folds* | 0.00326 | 0.7916 | 1448 / 712 / 0 | 222 | 219 | +0.00146 | [+0.00017, +0.00288] | [+0.00052, +0.00241] | 5/6 |

**Regret: ahead of every external rule.** The closest is ATC-style (0.00350 against 0.00179, a gap of 0.17 percentage points); every type-level interval excludes zero, the ATC one only just (+0.00011). KGA is behind ATC on Gaussian noise.

**False adaptations: ahead of confidence (541), entropy (537) and ATC (240); tied at 0 with drift/KL**, which never adapts and has regret 0.124.

Point-benefit gate: five times lower regret (0.00036), with 88 false adaptations.

### cifar10c/eata (n=2160, B<=0: 559, B<0: 539)

| Rule | Regret | Mean score | A / F / U | False adapt | False freeze | Rule - KGA regret | 95% CI, types | 95% CI, groups | Types favouring KGA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always Adapt | 0.00328 | 0.7990 | 2160 / 0 / 0 | 559 | 0 | +0.00167 | [-0.00129, +0.00438] | [+0.00067, +0.00274] | 4/6 |
| Always Freeze | 0.13134 | 0.6709 | 0 / 2160 / 0 | 0 | 1621 | +0.12973 | [+0.06898, +0.18748] | [+0.11126, +0.14863] | 6/6 |
| Confidence gate | 0.00270 | 0.7996 | 1613 / 547 / 0 | 243 | 244 | +0.00109 | [-0.00048, +0.00241] | [+0.00031, +0.00196] | 4/6 |
| Entropy gate | 0.00301 | 0.7993 | 1587 / 573 / 0 | 240 | 268 | +0.00140 | [-0.00004, +0.00255] | [+0.00057, +0.00231] | 5/6 |
| Drift/KL gate | 0.13134 | 0.6709 | 0 / 2160 / 0 | 0 | 1621 | +0.12973 | [+0.06898, +0.18748] | [+0.11126, +0.14863] | 6/6 |
| ATC-style estimator | 0.00198 | 0.8003 | 1443 / 717 / 0 | 113 | 287 | +0.00038 | [-0.00060, +0.00107] | [-0.00017, +0.00098] | 5/6 |
| Point-benefit gate | 0.00027 | 0.8020 | 1590 / 570 / 0 | 70 | 91 | -0.00133 | [-0.00320, -0.00016] | [-0.00168, -0.00099] | 1/6 |
| Median-radius margin gate | 0.00160 | 0.8007 | 1207 / 123 / 830 | 0 | 1 | -0.00001 | [-0.00001, +0.00000] | [-0.00005, +0.00004] | 0/6 |
| KGA calibrated interval gate | 0.00160 | 0.8007 | 1207 / 118 / 835 | 0 | 1 | - | - | - | - |
| *Sensitivity: Drift/KL gate, KGA's folds* | 0.13135 | 0.6709 | 1 / 2159 / 0 | 1 | 1621 | +0.12974 | [+0.06898, +0.18749] | [+0.11126, +0.14863] | 6/6 |
| *Sensitivity: ATC-style estimator, KGA's folds* | 0.00206 | 0.8002 | 1446 / 714 / 0 | 125 | 296 | +0.00046 | [-0.00040, +0.00106] | [-0.00005, +0.00101] | 5/6 |

**Regret: ahead of every external rule on the point value, but not reliably.** ATC-style is close (0.00198 against 0.00160, 0.04 percentage points) and its interval includes zero under both resampling units. The type-level intervals for confidence and entropy also include zero (their group-level intervals exclude it). KGA is behind ATC and confidence on JPEG compression.

**False adaptations: ahead of confidence (243), entropy (240) and ATC (113); tied at 0 with drift/KL**, which never adapts.

Point-benefit gate: lower regret (0.00027), 70 false adaptations. The lead over always-adapt (0.00328) also has a type-level interval that includes zero.

### cifar10c/sar (n=2160, B<=0: 224, B<0: 207)

| Rule | Regret | Mean score | A / F / U | False adapt | False freeze | Rule - KGA regret | 95% CI, types | 95% CI, groups | Types favouring KGA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always Adapt | 0.00034 | 0.8111 | 2160 / 0 / 0 | 224 | 0 | -0.00133 | [-0.00273, -0.00016] | [-0.00164, -0.00102] | 2/6 |
| Always Freeze | 0.14047 | 0.6709 | 0 / 2160 / 0 | 0 | 1953 | +0.13881 | [+0.07923, +0.19685] | [+0.11961, +0.15822] | 6/6 |
| Confidence gate | 0.00382 | 0.8076 | 1224 / 936 / 0 | 0 | 729 | +0.00216 | [+0.00008, +0.00495] | [+0.00164, +0.00270] | 3/6 |
| Entropy gate | 0.00571 | 0.8057 | 1139 / 1021 / 0 | 0 | 814 | +0.00405 | [+0.00008, +0.00821] | [+0.00321, +0.00493] | 3/6 |
| Drift/KL gate | 0.10559 | 0.7058 | 900 / 1260 / 0 | 221 | 1258 | +0.10393 | [+0.02977, +0.18385] | [+0.08650, +0.12150] | 6/6 |
| ATC-style estimator | 0.00881 | 0.8026 | 1081 / 1079 / 0 | 0 | 872 | +0.00715 | [+0.00008, +0.01484] | [+0.00583, +0.00862] | 3/6 |
| Point-benefit gate | 0.00029 | 0.8111 | 2010 / 150 / 0 | 142 | 78 | -0.00137 | [-0.00278, -0.00020] | [-0.00168, -0.00107] | 1/6 |
| Median-radius margin gate | 0.00164 | 0.8098 | 1433 / 0 / 727 | 0 | 0 | -0.00002 | [-0.00012, +0.00004] | [-0.00008, +0.00003] | 1/6 |
| KGA calibrated interval gate | 0.00166 | 0.8097 | 1430 / 0 / 730 | 1 | 0 | - | - | - | - |
| *Sensitivity: Drift/KL gate, KGA's folds* | 0.05622 | 0.7552 | 1294 / 866 / 0 | 139 | 785 | +0.05456 | [+0.03166, +0.07745] | [+0.04634, +0.06287] | 6/6 |
| *Sensitivity: ATC-style estimator, KGA's folds* | 0.00506 | 0.8063 | 1174 / 986 / 0 | 0 | 779 | +0.00340 | [+0.00008, +0.00722] | [+0.00273, +0.00411] | 3/6 |

**Regret: ahead of every external rule.** The closest is the confidence gate (0.00382 against 0.00166, 0.22 percentage points). Type-level intervals exclude zero, but only just (+0.00008) for confidence, entropy and ATC: their gap is confined to three types (Gaussian noise, JPEG, pixelate) and is zero on the other three.

**This is not a win over doing nothing clever: always-adapt has regret 0.00034, a fifth of KGA's**, and beats every external gate and KGA. The external gates lose because they refuse helpful updates: confidence, entropy and ATC freeze 729, 814 and 872 cells with B >= 0, since SAR often helps without raising confidence. KGA loses less because it refuses less (730 abstentions).

**False adaptations: behind confidence, entropy and ATC (0 each against KGA's 1)**; ahead of drift/KL (221). The margin of one cell in 2,160 is negligible, but KGA has no safety lead here.

Point-benefit gate: regret 0.00029, 142 false adaptations.

### imagenetc/tent (n=135, B<=0: 75, B<0: 75)

| Rule | Regret | Mean score | A / F / U | False adapt | False freeze | Rule - KGA regret | 95% CI, types | 95% CI, groups | Types favouring KGA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always Adapt | 0.01906 | 0.4016 | 135 / 0 / 0 | 75 | 0 | +0.00519 | [-0.00281, +0.01031] | [-0.00800, +0.01816] | 2/3 |
| Always Freeze | 0.01446 | 0.4062 | 0 / 135 / 0 | 0 | 60 | +0.00060 | [+0.00000, +0.00179] | [+0.00000, +0.00179] | 1/3 |
| Confidence gate | 0.01640 | 0.4043 | 112 / 23 / 0 | 59 | 7 | +0.00253 | [-0.00628, +0.00759] | [-0.00901, +0.01379] | 2/3 |
| Entropy gate | 0.01707 | 0.4036 | 115 / 20 / 0 | 62 | 7 | +0.00320 | [-0.00456, +0.00773] | [-0.00850, +0.01461] | 2/3 |
| Drift/KL gate | 0.01446 | 0.4062 | 0 / 135 / 0 | 0 | 60 | +0.00060 | [+0.00000, +0.00179] | [+0.00000, +0.00179] | 1/3 |
| ATC-style estimator | 0.01682 | 0.4038 | 109 / 26 / 0 | 58 | 9 | +0.00296 | [-0.00563, +0.00822] | [-0.00806, +0.01368] | 2/3 |
| Point-benefit gate | 0.01075 | 0.4099 | 57 / 78 / 0 | 22 | 25 | -0.00312 | [-0.00589, +0.00028] | [-0.00901, +0.00244] | 1/3 |
| Median-radius margin gate | 0.01387 | 0.4068 | 1 / 0 / 134 | 0 | 0 | +0.00000 | [+0.00000, +0.00000] | [+0.00000, +0.00000] | 0/3 |
| KGA calibrated interval gate | 0.01387 | 0.4068 | 1 / 0 / 134 | 0 | 0 | - | - | - | - |
| *Sensitivity: Drift/KL gate, KGA's folds* | 0.01449 | 0.4062 | 2 / 133 / 0 | 1 | 59 | +0.00063 | [-0.00001, +0.00189] | [-0.00001, +0.00183] | 1/3 |
| *Sensitivity: ATC-style estimator, KGA's folds* | 0.01643 | 0.4042 | 102 / 33 / 0 | 53 | 11 | +0.00256 | [-0.00538, +0.00704] | [-0.00824, +0.01303] | 2/3 |

**Regret: ahead of every external rule on the point value, but nothing is established.** The best external rule, drift/KL, never adapts and so equals always-freeze (0.01446 against 0.01387). KGA abstains on 134 of 135 cells, so the whole difference from always-freeze is **one** correct ADAPT. No type-level interval excludes zero; confidence, entropy and ATC beat KGA on impulse noise.

**False adaptations: ahead of confidence (59), entropy (62) and ATC (58); tied at 0 with drift/KL.** KGA's zero comes from almost never acting.

Point-benefit gate: lower regret (0.01075; interval includes zero), 22 false adaptations.

### imagenetc/eata (n=135, B<=0: 3, B<0: 2)

| Rule | Regret | Mean score | A / F / U | False adapt | False freeze | Rule - KGA regret | 95% CI, types | 95% CI, groups | Types favouring KGA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always Adapt | 0.00010 | 0.4403 | 135 / 0 / 0 | 3 | 0 | -0.00304 | [-0.00411, -0.00204] | [-0.00465, -0.00153] | 0/3 |
| Always Freeze | 0.03419 | 0.4062 | 0 / 135 / 0 | 0 | 133 | +0.03106 | [+0.02360, +0.03783] | [+0.02309, +0.03931] | 3/3 |
| Confidence gate | 0.03351 | 0.4069 | 11 / 124 / 0 | 3 | 124 | +0.03038 | [+0.02334, +0.03593] | [+0.02194, +0.03897] | 3/3 |
| Entropy gate | 0.03364 | 0.4068 | 10 / 125 / 0 | 3 | 125 | +0.03050 | [+0.02334, +0.03629] | [+0.02210, +0.03902] | 3/3 |
| Drift/KL gate | 0.00140 | 0.4390 | 131 / 4 / 0 | 3 | 4 | -0.00173 | [-0.00295, -0.00021] | [-0.00359, +0.00011] | 0/3 |
| ATC-style estimator | 0.03351 | 0.4069 | 10 / 125 / 0 | 2 | 125 | +0.03038 | [+0.02334, +0.03593] | [+0.02194, +0.03897] | 3/3 |
| Point-benefit gate | 0.00013 | 0.4403 | 132 / 3 / 0 | 2 | 3 | -0.00300 | [-0.00411, -0.00193] | [-0.00461, -0.00149] | 0/3 |
| Median-radius margin gate | 0.00137 | 0.4390 | 113 / 0 / 22 | 0 | 0 | -0.00176 | [-0.00236, -0.00129] | [-0.00314, -0.00060] | 0/3 |
| KGA calibrated interval gate | 0.00313 | 0.4373 | 107 / 1 / 27 | 0 | 1 | - | - | - | - |
| *Sensitivity: Drift/KL gate, KGA's folds* | 0.00059 | 0.4398 | 134 / 1 / 0 | 3 | 1 | -0.00254 | [-0.00295, -0.00204] | [-0.00401, -0.00120] | 0/3 |
| *Sensitivity: ATC-style estimator, KGA's folds* | 0.03355 | 0.4068 | 7 / 128 / 0 | 1 | 126 | +0.03042 | [+0.02334, +0.03629] | [+0.02196, +0.03899] | 3/3 |

**Regret: not ahead of every external rule. Behind drift/KL** (0.00140 against 0.00313, 0.17 percentage points; type-level interval excludes zero against KGA, group-level interval just includes it). Far ahead of confidence, entropy and ATC (about 0.034), which refuse nearly all updates because EATA lowers confidence here while accuracy rises.

Always-adapt is nearly optimal (0.00010), 0.30 percentage points better than KGA; only 3 of 135 cells have B <= 0.

**False adaptations: ahead of every external rule**, 0 against 3, 3, 3 and 2. This is the only panel where that holds strictly, and it rests on three cells.

Point-benefit gate: regret 0.00013, 2 false adaptations. The median-radius margin gate also beats KGA (0.00137, 0 false adaptations).

### imagenetc/sar (n=135, B<=0: 21, B<0: 21)

| Rule | Regret | Mean score | A / F / U | False adapt | False freeze | Rule - KGA regret | 95% CI, types | 95% CI, groups | Types favouring KGA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always Adapt | 0.05293 | 0.3852 | 135 / 0 / 0 | 21 | 0 | +0.01811 | [+0.00578, +0.03013] | [-0.02438, +0.07121] | 3/3 |
| Always Freeze | 0.03189 | 0.4062 | 0 / 135 / 0 | 0 | 114 | -0.00293 | [-0.01257, +0.00238] | [-0.00977, +0.00278] | 2/3 |
| Confidence gate | 0.03212 | 0.4060 | 2 / 133 / 0 | 1 | 113 | -0.00270 | [-0.01257, +0.00238] | [-0.00960, +0.00304] | 2/3 |
| Entropy gate | 0.03816 | 0.3999 | 4 / 131 / 0 | 3 | 113 | +0.00334 | [-0.01257, +0.01162] | [-0.00651, +0.01461] | 2/3 |
| Drift/KL gate | 0.03412 | 0.4040 | 54 / 81 / 0 | 6 | 66 | -0.00070 | [-0.01713, +0.02116] | [-0.01286, +0.01403] | 1/3 |
| ATC-style estimator | 0.03179 | 0.4063 | 1 / 134 / 0 | 0 | 113 | -0.00304 | [-0.01257, +0.00238] | [-0.00989, +0.00269] | 2/3 |
| Point-benefit gate | 0.02093 | 0.4172 | 104 / 31 / 0 | 8 | 18 | -0.01389 | [-0.02383, -0.00658] | [-0.03049, +0.00636] | 0/3 |
| Median-radius margin gate | 0.03189 | 0.4062 | 0 / 1 / 134 | 0 | 0 | -0.00293 | [-0.01257, +0.00238] | [-0.00977, +0.00278] | 2/3 |
| KGA calibrated interval gate | 0.03482 | 0.4033 | 8 / 2 / 125 | 2 | 0 | - | - | - | - |
| *Sensitivity: Drift/KL gate, KGA's folds* | 0.05001 | 0.3881 | 81 / 54 / 0 | 13 | 46 | +0.01519 | [+0.00182, +0.02829] | [-0.01034, +0.04696] | 3/3 |
| *Sensitivity: ATC-style estimator, KGA's folds* | 0.03179 | 0.4063 | 1 / 134 / 0 | 0 | 113 | -0.00304 | [-0.01257, +0.00238] | [-0.00989, +0.00269] | 2/3 |

**Regret: not ahead. Behind three of four external rules**: ATC-style (0.03179, KGA worse by 0.30 percentage points), confidence (0.03212, 0.27) and drift/KL (0.03412, 0.07); ahead of entropy only (0.03816). No type-level interval excludes zero. ATC and confidence are almost always-freeze (1 and 2 ADAPT), and always-freeze itself (0.03189) beats KGA.

**False adaptations: behind ATC (0) and confidence (1) with 2**; ahead of entropy (3) and drift/KL (6). KGA's two errors in eight ADAPT decisions are costly: they are why it falls below always-freeze.

Point-benefit gate: clearly lower regret (0.02093, type-level interval excludes zero), 8 false adaptations.

## Sensitivity: giving drift/KL and ATC the same cells as KGA

As published, these two gates are calibrated without the scored corruption type, while KGA trains on other cells of that type. Recalibrated on KGA's own fit and calibration cells (rows marked *Sensitivity*):

- The answer to "lower regret than all four?" is the same on every panel, and always-adapt and always-freeze are unaffected.
- CIFAR-10-C: the gap to ATC becomes +0.00146 (Tent), +0.00046 (EATA, interval still includes zero) and +0.00340 (SAR, half the published-protocol gap).
- ImageNet-C EATA: drift/KL improves to 0.00059, so KGA is further behind. ImageNet-C SAR: drift/KL worsens to 0.05001, so KGA passes it but stays behind ATC and confidence.

## Caveats

1. **The drift/KL gate is a weak comparator.** It adapts at low KL, but benefit rises with KL on all six panels (Spearman 0.82, 0.89, 0.98 on CIFAR-10-C Tent, EATA, SAR; 0.30, 0.72, 0.49 on ImageNet-C; checked after the run). On three panels its rule finds no admissible threshold and it never adapts. Beating it there is the same as beating always-freeze, and its zero false adaptations are automatic.
2. **Unequal information.** Confidence and entropy use no labels at all; ATC and drift/KL fit one map or threshold; KGA fits a regression on 11 features to measured benefits. These are simple heuristics, not published methods run natively ("ATC-style" is an isotonic confidence map, not the original ATC).
3. **Few independent units.** Six corruption types on CIFAR-10-C and three on ImageNet-C, one source checkpoint each. With three types a percentile interval is close to the range of the type means. Intervals are pointwise, unadjusted for multiplicity, and hold actions and thresholds fixed.
4. **Group-level intervals** are conditional on the observed types and are not evidence about new corruption types.
5. KGA is scored on held-out cells of corruption types it was trained on. This says nothing about unseen types.

## Deviations

- None from the pre-written design; all nine rules were computable on every panel.
- "Median-radius margin gate" is the row the generator calls "Fixed-margin three-way gate"; the generator's name is kept in the JSON.
- Run with numpy 2.3.5, scipy 1.17.1, scikit-learn 1.9.0; the canonical KGA arrays were produced with numpy 2.4.4 and scikit-learn 1.8.0. They are read, not refitted, and the reproduction is exact.
- The per-type differences and the KL correlations quoted in the text were read or computed after the main run; they explain the results and change no verdict.

## Commands

```bash
cd "<repository>/experiments/kbound/revision_r4_rule_comparison"
PYTHONDONTWRITEBYTECODE=1 python3.11 rule_comparison.py --reproduce-only   # reproduction gate, writes nothing
PYTHONDONTWRITEBYTECODE=1 python3.11 rule_comparison.py                    # all panels, writes rule_comparison.json
```
