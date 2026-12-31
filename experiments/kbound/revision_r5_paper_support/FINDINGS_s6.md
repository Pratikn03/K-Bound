# Findings, S6: Office-Home rules, paired gaps and safety at matched exposure

Retrospective. Added in revision, after the primary results were known. A throw-away census had already computed many of these
comparisons, so the design was fixed before the script was run but was not blind to the likely results. It was not changed afterwards.
Everything conditions on one source checkpoint, three target domains and one image pool per domain.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s6_officehome_rules.py

Run from the repository root. Run time: 428 s and 473 s in two runs with 6 workers. Two runs wrote byte-identical JSON.
Output: `results/s6_officehome_rules.json`.
Environment: macOS/arm64, Python 3.11.14, numpy 2.3.5, scipy 1.17.1, scikit-learn 1.9.0.

## Design (full text in the script's docstring)

- **Two pooled designs**, 14 candidates, 490 test cells. *Validation-to-test* uses validation cells of the same three domains.
  *Held-out domain* removes the scored domain from fitting, calibration and the fixed policy. Records and partitions are those of
  `revision_r1/e10_natural_heldout.py`. At seed 0 this script's KGA and fixed policy equal e10's own functions run on this machine.
- **Rules.** KGA; the point rule (ADAPT if prediction > 0, KGA's predictor without the interval); always adapt; always freeze; the
  per-candidate fixed policy (better of the two on validation cells).
- **Gap** = comparator regret minus subject regret, in percentage points (pp). Positive favours the subject.
- **Intervals**: 95% percentile cluster bootstrap, 10,000 replicates, over 18 cells (domain x composition x regime) and, separately,
  over 14 candidates. Neither covers both sources of variation, a new checkpoint or a new domain. No multiplicity correction.
- **Brackets after a value** are min to max over regressor seeds 0-99. They are not confidence intervals.
- "NB" is non-beneficial ADAPT (B <= 0). "Harmful" is B < 0. "Missed" is B > 0 without ADAPT.

## 1. Reproduction

| Design | Run | KGA regret | ADAPT / FREEZE / ABSTAIN | NB | Harmful | False FREEZE | Inclusion % |
|---|---|---|---|---|---|---|---|
| Validation-to-test | stored (scikit-learn 1.8.0, Linux) | 1.297 | 67 / 58 / 365 | 1 | 0 | 1 | 90.8 |
| | here, seed 0 | 1.299 | 66 / 58 / 366 | 0 | 0 | 1 | 90.2 |
| | here, seeds 0-99 | 1.241-1.443 | 41-74 / 55-63 / 356-392 | 0-1 | 0 | 0-4 | 89.6-93.7 |
| Held-out domain | stored | 1.620 | 27 / 60 / 403 | 2 | 1 or 2 (see note) | 7 | 79.0 |
| | here, seed 0 | 1.626 | 26 / 62 / 402 | 2 | 1 | 9 | 80.0 |
| | here, seeds 0-99 | 1.545-1.673 | 12-52 / 47-63 / 384-423 | 0-7 | 0-6 | 0-9 | 78.6-82.2 |

Pooled regrets differ from the tabulated run by at most 0.006 pp. Counts differ by at most 2. The fixed policies do not use the regressor and match exactly:

| Design | Always adapt | Always freeze | Per-candidate fixed (ADAPT, NB, harmful, missed) |
|---|---|---|---|
| Validation-to-test | 4.118 | 1.716 | 0.230 (385, 60, 41, 25) |
| Held-out domain | 4.118 | 1.716 | 0.246 (374, 54, 36, 30) |

Note: the stored file has no count of strictly harmful ADAPT. Its mean harm is 0 for validation-to-test (so 0 cells) and positive for the held-out domain.

## 2. KGA against the fixed policies

"Seeds" is the number of the 100 regressor seeds whose interval is wholly on the same side of zero as the gap.

| Design, subset | Comparator | Gap (seed range) | 18 cells [seeds] | Candidates [seeds] | Three domains, same sign |
|---|---|---|---|---|---|
| Val-to-test, all | always freeze | +0.417 (0.273 to 0.475) | [0.189, 0.681] [100] | [0.164, 0.703] [100] | no (Product 0) |
| | always adapt | +2.819 (2.675 to 2.877) | [2.119, 3.480] [100] | [-1.316, 10.325] [0] | yes |
| | per-candidate fixed | -1.069 (-1.213 to -1.011) | [-1.439, -0.739] [100] | [-1.431, -0.673] [100] | yes, against KGA |
| Val-to-test, no `labelshift` | always freeze | +0.449 (0.294 to 0.511) | [0.204, 0.734] [100] | [0.178, 0.755] [100] | no (Product 0) |
| | always adapt | -0.779 (-0.933 to -0.716) | [-1.194, -0.367] [100] | [-1.489, 0.118] [0] | yes, against KGA |
| | per-candidate fixed | -1.151 (-1.306 to -1.089) | [-1.550, -0.796] [100] | [-1.506, -0.757] [100] | yes, against KGA |
| Held-out domain, all | always freeze | +0.090 (0.042 to 0.171) | [0.044, 0.139] [100] | [0.009, 0.195] [59] | no (Art 0) |
| | always adapt | +2.492 (2.444 to 2.573) | [1.561, 3.352] [100] | [-1.722, 10.061] [0] | yes |
| | per-candidate fixed | -1.380 (-1.428 to -1.299) | [-1.870, -0.942] [100] | [-1.833, -0.870] [100] | yes, against KGA |
| Held-out domain, no `labelshift` | always freeze | +0.097 (0.046 to 0.184) | [0.048, 0.150] [100] | [0.009, 0.211] [59] | no (Art 0) |
| | always adapt | -1.130 (-1.182 to -1.043) | [-1.752, -0.557] [100] | [-1.914, -0.125] [100] | no |
| | per-candidate fixed | -1.486 (-1.538 to -1.399) | [-2.014, -1.014] [100] | [-1.921, -0.968] [100] | yes, against KGA |

- **Label-shift correction.** `labelshift` is the target-prior logit adjustment. It is non-beneficial on all 35 cells (always-adapt regret 49.6 pp) and
  alone puts always adapt above KGA. `conservative` is a damped, clipped version of it. Dropping both gives, on validation-to-test,
  a gap to always adapt of -0.989 (cells [-1.439, -0.554], candidates [-1.572, -0.122]).
- **Stored run.** It holds only per-candidate summaries, so only the candidate interval exists. Validation-to-test: always freeze +0.419
  [0.172, 0.691], fixed -1.067 [-1.424, -0.674], always adapt +2.821 [-1.308, 10.317]. Held-out domain: always freeze +0.096 [0.009, 0.214],
  fixed -1.374 [-1.827, -0.863]. Same reading as here.
- KGA's ADAPT decisions by domain at seed 0 (Art, Clipart, Product): 10, 56, 0 on validation-to-test; 0, 5, 21 with the domain held out.

## 3. Point rule

| Design | Regret | ADAPT / FREEZE | NB | Harmful | Missed |
|---|---|---|---|---|---|
| Validation-to-test | 0.138 (0.120-0.182) | 393 (368-393) / 97 (97-122) | 54 (44-54) | 36 (27-36) | 11 (10-27) |
| Held-out domain | 0.221 (0.181-0.334) | 388 (369-397) / 102 (93-121) | 58 (52-68) | 38 (33-49) | 20 (13-33) |

| Design, subset | Comparator | Gap (seed range) | 18 cells [seeds] | Candidates [seeds] |
|---|---|---|---|---|
| Val-to-test, all | KGA | +1.161 (1.088 to 1.293) | [0.822, 1.535] [100] | [0.797, 1.483] [100] |
| | always freeze | +1.578 (1.534 to 1.596) | [1.099, 2.125] [100] | [1.086, 2.002] [100] |
| | always adapt | +3.980 (3.936 to 3.998) | [3.510, 4.445] [100] | [-0.013, 11.270] [24] |
| | per-candidate fixed | +0.092 (0.048 to 0.110) | [0.020, 0.163] [53] | [-0.034, 0.323] [0] |
| Val-to-test, no `labelshift` | always adapt | +0.472 (0.424 to 0.491) | [0.240, 0.749] [100] | [-0.030, 1.319] [0] |
| Val-to-test, no `sar_online_aggressive` | per-candidate fixed | -0.019 (-0.046 to 0.002) | [-0.053, 0.008] [0] | [-0.041, 0.001] [14] |
| Held-out domain, all | KGA | +1.404 (1.269 to 1.459) | [0.958, 1.908] [100] | [0.916, 1.820] [100] |
| | always freeze | +1.495 (1.382 to 1.535) | [1.056, 1.993] [100] | [0.976, 1.960] [100] |
| | always adapt | +3.896 (3.784 to 3.937) | [3.380, 4.408] [100] | [-0.030, 11.139] [5] |
| | per-candidate fixed | +0.024 (-0.088 to 0.065) | [-0.066, 0.106] [0] | [-0.071, 0.157] [0] |

- The point rule's regret is lower than KGA's in both designs, with both intervals excluding zero at all 100 seeds. It makes 54 non-beneficial updates against KGA's 0 (stored run: 1).
- Its lower regret than the per-candidate policy on validation-to-test is not robust. The candidate interval includes zero, the cell interval
  excludes zero at 53 of 100 seeds, and the difference comes from one candidate, SAR online aggressive. Without it the gap is -0.019.
- Refitted on all validation cells (`point_all_dev`), regret is 0.154 (0.138-0.184) with 340 ADAPT and 32 NB, and 0.286 (0.243-0.342) with the domain held out. The gaps
  to the fixed policy are +0.076 and -0.041, and both intervals include zero in each case.

## 4. Safety at matched exposure

| Design | Run | KGA NB / ADAPT | Fixed NB / ADAPT | Matched reference mean | Share of draws at or below KGA |
|---|---|---|---|---|---|
| Validation-to-test | stored | 1 / 67 | 60 / 385 | 4.28 | 0.044 |
| | here, seed 0 | 0 / 66 | 60 / 385 | 3.74 | 0.014 |
| | here, seeds 0-99 | 0-1 / 41-74 | 60 / 385 | 1.97-4.62 | 0.004-0.155 (at most 0.05 at 86 seeds) |
| Held-out domain | stored | 2 / 27 | 54 / 374 | 1.06 | 0.938 |
| | here, seed 0 | 2 / 26 | 54 / 374 | 1.26 | 0.893 |
| | here, seeds 0-99 | 0-7 / 12-52 | 54 / 374 | 0-3.95 | 0.408-1.000 (at most 0.05 at 0 seeds) |

- On validation-to-test most of the difference between 1 and 60 is exposure: random picks at KGA's exposure give about 4, not 60. KGA's count is below that
  reference, moderately and not at every seed. For strictly harmful updates: 0 against a reference mean of 2.15, share 0.091 at seed 0.
- With the domain held out KGA's count is not below the reference.
- The ordering comes largely from the predictor: the 66 cells with the highest point predictions contain 2 non-beneficial cells (2-4 over seeds).
- The shares treat cells as exchangeable within candidate. They are descriptions, not tests that allow for shared images and checkpoint.
- At seed 0 KGA adapted one cell of SAR online aggressive, which the fixed policy never adapts. The reference therefore has 65 draws, not 66.

## 5. One-feature rules (disclosure)

One threshold per candidate, tuned on validation cells, no test labels.

| Rule | Val-to-test: regret, ADAPT, NB, missed | Held-out domain: regret, ADAPT, NB, missed | Locked 35 cells: regret | Locked 54 cells: regret |
|---|---|---|---|---|
| Update norm | 0.155, 397, 56, 9 | 0.269, 383, 55, 22 | 0.000 | 0.036 |
| Entropy drop | 0.139, 403, 59, 6 | 0.195, 402, 61, 9 | 0.220 | 0.178 |
| Confidence drop | 0.133, 404, 58, 4 | 0.180, 403, 60, 7 | 0.220 | 0.385 |
| Best of three on validation | 0.131, 398, 56, 8 | 0.156, 403, 59, 6 | 0.000 | 0.036 |
| Point rule (18 features) | 0.138, 393, 54, 11 | 0.221, 388, 58, 20 | 0.253 | 0.036 |
| KGA | 1.299, 66, 0, 284 | 1.626, 26, 2, 326 | 1.582 | 2.151 |

- **A single tuned threshold matches the multi-feature predictor.** On validation-to-test the confidence-drop rule has slightly lower regret than the point rule, entropy drop is level and update norm is
  slightly higher. All of those intervals include zero at seed 0.
- With the domain held out, entropy drop and confidence drop have lower regret than the point rule at seed 0. Both intervals include zero
  there; for confidence drop the cell interval excludes zero, against the point rule, at 46 of 100 seeds.
- These rules use 36 validation cells per candidate (24 with the domain held out) and the point rule fits on 18 (12). With equal data (`point_all_dev`) the held-out-domain regret is 0.286,
  above the best-of-three rule by 0.130 (cells [0.045, 0.229], candidates [0.004, 0.298]; excluding zero at 96 and 55 seeds).
- On the locked 35 cells the update-norm rule has regret 0; on the 54 cells it makes the same number of errors as the point rule.
- KGA's regret is above every one-feature rule in both pooled designs (gaps 1.14 to 1.47 pp, both intervals excluding zero at all seeds). KGA makes far fewer non-beneficial updates.

## 6. Locked single-candidate panels (SAR online aggressive)

Stored canonical predictions and radii (scikit-learn 1.8.0). The per-candidate fixed policy is always freeze here. Brackets are over refits on this machine.

| Panel | Rule | Regret | ADAPT / FREEZE / ABSTAIN | Harmful ADAPT | Missed |
|---|---|---|---|---|---|
| 35 cells | KGA | 1.582 (1.560-1.582) | 0 / 11 / 24 (ADAPT 0-2) | 0 | 23 |
| | point rule | 0.253 (0-0.319) | 21 / 14 / 0 | 0 | 2 (0-4) |
| | always adapt; always freeze | 4.681; 1.582 | 35 / 0; 0 / 35 | 12; 0 | 0; 23 |
| 54 cells | KGA | 2.151 (1.859-2.172) | 1 / 14 / 39 (ADAPT 0-6) | 0 | 34 |
| | point rule | 0.036 (0.036-0.071) | 35 / 19 / 0 | 1 (1-2) | 1 (1-2) |
| | always adapt; always freeze | 4.580; 2.172 | 54 / 0; 0 / 54 | 19; 0 | 0; 35 |

Gaps, with intervals over the 9 domain x composition groups:

| Panel | KGA vs always freeze | KGA vs always adapt | Point vs always freeze | Point vs always adapt | Point vs KGA |
|---|---|---|---|---|---|
| 35 cells | 0 [0, 0] | +3.099 [-1.253, 7.767] | +1.330 [0.554, 2.158] | +4.429 [0.811, 8.398] | +1.330 [0.554, 2.158] |
| 54 cells | +0.021 [0, 0.064] | +2.429 [-1.717, 7.208] | +2.137 [1.182, 3.098] | +4.544 [1.161, 8.426] | +2.115 [1.182, 3.056] |

The point-rule intervals in this table exclude zero at all 100 refits, with the same sign in all three domains. Those of KGA include zero at every refit.

**Scored domain held out** (no stored counterpart; refitted here, scikit-learn 1.9.0, regressor seed 0):

| Panel | KGA: regret, ADAPT / FREEZE / ABSTAIN, false FREEZE, inclusion % | Point: regret, ADAPT, harmful, missed | Point vs always freeze | Point vs always adapt |
|---|---|---|---|---|
| 35 cells | 1.582, 0 / 18 / 17, 8 (0-12), 62.9 (42.9-88.6) | 1.121 (0.648-1.121), 12, 1, 12 | +0.462 [-0.275, 1.261] | +3.560 [-0.353, 7.738] |
| 54 cells | 2.172, 0 / 29 / 25, 12 (0-13), 64.8 (51.9-68.5) | 1.410 (1.140-1.802), 18, 1, 18 | +0.762 [0.178, 1.453] | +3.170 [-0.726, 7.678] |

In both panels the point rule adapts on no Clipart cell at seed 0. The update-norm threshold has regret 0.352 and 0.036 in this setting, below the point rule.
The two panels share the checkpoint and image pools, and the candidate was locked after earlier searches on the same validation data. The 54 cells are a stream-seed replication only.

## What can be said

1. On the validation-to-test design KGA's pooled regret (1.30 pp) was below always freeze (1.72) and always adapt (4.12). The gap to always freeze excludes zero under both resampling units.
2. The gap to always adapt excludes zero over cells but not over candidates, and it reverses without the label-shift correction (KGA 1.40, always adapt 0.62; that reversed gap excludes zero over cells, not over candidates).
3. KGA's regret was above the per-candidate fixed policy (1.30 against 0.23 pp; held-out domain 1.62 against 0.25). Both intervals exclude zero.
4. In the tabulated run KGA made 1 non-beneficial update in 67, against 60 in 385 for the per-candidate fixed policy. At KGA's exposure, random picks from that policy's updates average 4.3, and about 4% of draws have at most 1 (4.4% simulated, 4.5% by an exact calculation in an independent check).
5. The point rule had lower regret than KGA (0.14 against 1.30 pp) and more non-beneficial updates (54 against 0 in the same run).
6. With the scored domain held out KGA's regret was below always freeze by about 0.1 pp. The cell interval excludes zero; the candidate interval does so at 59 of 100 regressor seeds. Inclusion was 79-80%, below the nominal 90%.
7. With the domain held out KGA made 2 non-beneficial updates in 27, against 54 in 374. This is no fewer than random picks at the same exposure (mean 1.1).
8. On the validation-to-test design a single threshold on confidence drop or entropy drop, tuned on validation cells, had about the same regret as the 18-feature point rule.
   With the domain held out the confidence-drop threshold is lower (0.18 against 0.22 pp; the cell interval excludes zero at 46 of 100 seeds).
9. On the locked SAR panels KGA equalled always freeze (35 cells) or differed from it by one ADAPT cell (54 cells). The point rule was below both fixed policies on both panels.
   Always give the held-out-domain result with it: on the 35 cells its gap to always freeze is then +0.46 pp [-0.28, 1.26].

## What cannot be said

- That KGA has lower regret than the best simple policy on Office-Home. The per-candidate fixed policy, the point rule and every one-feature rule had lower regret in both pooled designs.
- That KGA's regret is lower than always adapt for the gradient-based candidates. Pooled over those 12 candidates it is higher. It is not higher for each one:
  on validation-to-test it is lower for SAR online aggressive (1.57 against 4.68) and marginally for Tent online aggressive (0.96 against 1.00).
- That KGA's advantage over always freeze appears in every domain. It is zero in Product (validation-to-test) and in Art (held-out domain, seed 0).
- That "1 against 60" is a like-for-like safety comparison, or that KGA is safer at matched exposure on an unseen domain.
- That the point rule reliably has lower regret than the per-candidate policy, or that 18 features are needed.
- That the held-out-domain false-ADAPT or false-FREEZE counts are stable: they range over 0-7 and 0-9 with the regressor seed alone.
- Anything about another checkpoint. A mix of counts across runs should also be avoided: "1 in 67" is the stored run and the gaps over 18 cells are from this machine's run, which gives 0 in 66.
