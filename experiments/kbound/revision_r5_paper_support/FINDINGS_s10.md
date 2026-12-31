# Findings, S10: contrasts over few clusters, percentile bootstrap beside a t interval

Retrospective and descriptive. Added in revision because a referee panel asked for it, after all results it re-examines were known. The panel
had already named several contrasts that include zero under a t interval, so this is a check of a known concern, not a blind test.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s10_few_cluster_intervals.py

Output: `results/s10_few_cluster_intervals.json`. Run time 17 s with 6 worker processes (macOS/arm64, Python 3.11.14, numpy 2.3.5, scipy 1.17.1,
scikit-learn 1.9.0). The saved file was made with the extra option `--attach-refit FILE`, where FILE is the output of `--refit-only FILE`
under scikit-learn 1.8.0, numpy 2.4.4, scipy 1.17.1, Python 3.12.7 (16 s). The plain command leaves that field null, and then `make_tables.py` cannot
write Table S65, whose harm-weight rows use the 1.8.0 refit, as Table S64 does.

## Design

- Unit: the cluster-level mean gap in percentage points. Gap = comparator minus KGA: positive favours KGA. (In "minus point rule" contrasts the
  point rule takes KGA's place.)
- **Percentile bootstrap**: the stored interval of each source, which resamples whole clusters.
- **t interval**: mean +/- t(k-1, 0.975) sd / sqrt(k) over the k cluster gaps with equal weights. All cluster sizes are equal except on Office-Home
  (18 cells and 3 domains). There the t interval is centred on the equal-weight mean, and the JSON gives the cell-weighted gap beside it.
- Verdict: both exclude zero, bootstrap only, or neither. No contrast excluded zero under the t interval only.
- **Limits.** The t interval assumes roughly normal, independent cluster means. This cannot be checked with 3 to 18 clusters, and types share images,
  checkpoint and fitted models. It is a reference, not a corrected answer. "Includes zero" does not show that a difference is absent. No interval is
  adjusted for multiplicity, and none covers new checkpoints.
- **Checks passed.** Every pooled gap equals the stored one to 1e-9 pp. For s6 and s8, whose files hold only pooled gaps, the cells were scored again with the
  scripts' own functions, and the bootstrap ends agree to 1e-9 pp as well.
- **Computed here, not stored before**: the bootstrap for RxRx1 over 12 conditions and for Office-Home over 3 domains.
- `current_policy_cluster_inference.json` and `rule_comparison.json` hold the same fixed-policy gaps with other bootstrap seeds. Interval ends differ by
  up to 0.08 pp (Tent, always freeze: 6.304 against 6.251). The first is used here, as in the main text and Table S20; Table S58 prints the second.

All 417 contrasts, by part of the design (the 143 of the 1.8.0 refit are extra, and no verdict differs between the two versions):

| Part | Both | Bootstrap only | Neither |
|---|---|---|---|
| a, fixed policies, CIFAR-10-C | 4 | 1 | 1 |
| b, other rules, six grid panels | 16 | 14 | 24 |
| c, fold-averaged gaps | 12 | 4 | 8 |
| d, unseen types | 83 | 40 | 27 |
| e, other panels, harm weights, scalar rules | 85 | 17 | 63 |
| f, Office-Home | 10 | 4 | 4 |

These counts include repeated and overlapping contrasts (for example part c lists the four panels without copies twice). They are not a success rate.

## Headline contrasts (Table S65)

Percentage points.

**Regret, random cells, six types**

| Panel | Comparator minus KGA | k | Gap | Percentile bootstrap | t interval | Exclude zero |
|---|---|---|---|---|---|---|
| Tent | Always adapt | 6 | +0.618 | [+0.231, +0.954] | [+0.092, +1.145] | both |
| Tent | Always freeze | 6 | +12.214 | [+6.304, +17.767] | [+3.902, +20.527] | both |
| Tent | Confidence gate | 6 | +0.616 | [+0.253, +0.891] | [+0.142, +1.091] | both |
| Tent | Entropy gate | 6 | +0.632 | [+0.273, +0.896] | [+0.167, +1.097] | both |
| Tent | Drift gate | 6 | +12.214 | [+6.251, +17.767] | [+3.902, +20.527] | both |
| Tent | ATC-style gate | 6 | +0.171 | [+0.011, +0.355] | [-0.079, +0.422] |  |
| Tent | Point rule | 6 | -0.144 | [-0.314, -0.017] | [-0.360, +0.073] |  |
| EATA | Always adapt | 6 | +0.167 | [-0.127, +0.438] | [-0.243, +0.578] |  |
| EATA | Always freeze | 6 | +12.973 | [+6.901, +18.748] | [+4.392, +21.555] | both |
| EATA | Confidence gate | 6 | +0.109 | [-0.048, +0.241] | [-0.102, +0.321] |  |
| EATA | Entropy gate | 6 | +0.140 | [-0.004, +0.255] | [-0.048, +0.328] |  |
| EATA | Drift gate | 6 | +12.973 | [+6.898, +18.748] | [+4.392, +21.555] | both |
| EATA | ATC-style gate | 6 | +0.038 | [-0.060, +0.107] | [-0.087, +0.163] |  |
| EATA | Point rule | 6 | -0.133 | [-0.320, -0.016] | [-0.368, +0.102] |  |
| SAR | Always adapt | 6 | -0.133 | [-0.274, -0.016] | [-0.322, +0.057] |  |
| SAR | Always freeze | 6 | +13.881 | [+8.003, +19.685] | [+5.340, +22.422] | both |
| SAR | Confidence gate | 6 | +0.216 | [+0.008, +0.495] | [-0.151, +0.583] |  |
| SAR | Entropy gate | 6 | +0.405 | [+0.008, +0.821] | [-0.235, +1.046] |  |
| SAR | Drift gate | 6 | +10.393 | [+2.977, +18.385] | [-1.062, +21.848] |  |
| SAR | ATC-style gate | 6 | +0.715 | [+0.008, +1.484] | [-0.435, +1.864] |  |
| SAR | Point rule | 6 | -0.137 | [-0.278, -0.020] | [-0.324, +0.049] |  |

**Regret, corruption type held out, radius from held-out types, six-type grid**

| Panel | Comparator minus KGA | k | Gap | Percentile bootstrap | t interval | Exclude zero |
|---|---|---|---|---|---|---|
| Tent | Always adapt | 6 | +0.221 | [-0.742, +0.945] | [-1.033, +1.476] |  |
| Tent | Always freeze | 6 | +11.818 | [+6.001, +17.424] | [+3.527, +20.109] | both |
| Tent | ATC-style gate | 6 | -0.226 | [-0.919, +0.199] | [-1.111, +0.660] |  |
| EATA | Always adapt | 6 | -0.526 | [-1.447, +0.284] | [-1.811, +0.758] |  |
| EATA | Always freeze | 6 | +12.280 | [+6.177, +18.161] | [+3.569, +20.990] | both |
| EATA | ATC-style gate | 6 | -0.656 | [-1.423, -0.012] | [-1.701, +0.390] |  |
| SAR | Always adapt | 6 | -1.312 | [-2.215, -0.443] | [-2.621, -0.002] | both |
| SAR | Always freeze | 6 | +12.702 | [+6.370, +18.848] | [+3.590, +21.814] | both |
| SAR | ATC-style gate | 6 | -0.464 | [-0.836, -0.134] | [-0.971, +0.043] |  |

**The same, 15-type grid**

| Panel | Comparator minus KGA | k | Gap | Percentile bootstrap | t interval | Exclude zero |
|---|---|---|---|---|---|---|
| Tent | Always adapt | 15 | +0.886 | [+0.398, +1.415] | [+0.306, +1.467] | both |
| Tent | Always freeze | 15 | +8.137 | [+5.203, +11.067] | [+4.814, +11.460] | both |
| Tent | ATC-style gate | 15 | +0.882 | [+0.398, +1.404] | [+0.307, +1.457] | both |
| EATA | Always adapt | 15 | -0.209 | [-0.463, +0.039] | [-0.492, +0.075] |  |
| EATA | Always freeze | 15 | +9.957 | [+6.640, +13.190] | [+6.231, +13.684] | both |
| EATA | ATC-style gate | 15 | -0.352 | [-0.547, -0.161] | [-0.571, -0.134] | both |
| SAR | Always adapt | 15 | +19.081 | [+15.672, +22.342] | [+15.288, +22.874] | both |
| SAR | Always freeze | 15 | +0.686 | [+0.068, +1.631] | [-0.224, +1.596] |  |
| SAR | ATC-style gate | 15 | +0.259 | [-0.006, +0.660] | [-0.144, +0.663] |  |

**Weighted loss, corruption type held out, six types, KGA with the scaled radius**

| Panel | Comparator minus KGA | k | Gap | Percentile bootstrap | t interval | Exclude zero |
|---|---|---|---|---|---|---|
| Tent | Point rule, weight 5 | 6 | +0.144 | [-0.129, +0.457] | [-0.283, +0.570] |  |
| Tent | Point rule, weight 20 | 6 | +0.936 | [+0.082, +2.105] | [-0.582, +2.455] |  |
| EATA | Point rule, weight 5 | 6 | +0.016 | [-0.055, +0.116] | [-0.108, +0.141] |  |
| EATA | Point rule, weight 20 | 6 | +0.298 | [+0.089, +0.606] | [-0.085, +0.681] |  |
| SAR | Point rule, weight 5 | 6 | +0.083 | [-0.065, +0.232] | [-0.139, +0.306] |  |
| SAR | Point rule, weight 20 | 6 | +0.577 | [+0.026, +1.141] | [-0.290, +1.443] |  |

## Statements in the paper that survive both intervals

Brackets: percentile bootstrap; t interval. "Against KGA" means that the comparator is lower.

- Primary panels, always freeze: Tent +12.214 [6.304, 17.767; 3.902, 20.527], EATA +12.973 [6.901, 18.748; 4.392, 21.555], SAR +13.881 [8.003, 19.685; 5.340, 22.422].
- Primary panel, Tent against always adapt: +0.618 [0.231, 0.954; 0.092, 1.145]. So "both intervals exclude zero" holds for Tent.
- Tent against the confidence gate +0.616 [0.253, 0.891; 0.142, 1.091], the entropy gate +0.632 [0.273, 0.896; 0.167, 1.097] and the drift gate +12.214
  [6.251, 17.767; 3.902, 20.527]; EATA against the drift gate +12.973 [6.898, 18.748; 4.392, 21.555]. In both cases the drift gate never adapts, so this repeats always freeze.
- Radius from held-out types, six-type grid, SAR against always adapt, against KGA: -1.312 [-2.215, -0.443; -2.621, -0.002]. The t interval only just excludes zero.
- 15-type grid, same design. Tent: always adapt +0.886 [0.398, 1.415; 0.306, 1.467] and always freeze +8.137 [5.203, 11.067; 4.814, 11.460].
  SAR: always adapt +19.081 [15.672, 22.342; 15.288, 22.874].
- ImageNet-C EATA, mean over fold assignments, nine blocks, copies kept together: below always freeze, +2.523 [1.295, 3.867; 0.897, 4.149], and above always adapt, -0.887
  [-1.075, -0.691; -1.130, -0.644].
- Office-Home, validation to test: KGA below always freeze over the 18 cells, +0.417 [0.189, 0.681; 0.147, 0.781], and over the 14 candidates [0.164, 0.703; 0.104, 0.730];
  above the fixed policy per candidate, -1.069 [-1.439, -0.739; -1.514, -0.707] over cells and [-1.431, -0.673; -1.507, -0.632] over candidates.
  Over the three domains the gap to always freeze is not resolved by either interval.
- RxRx1 (supplement), six candidates pooled, 15 clusters: confidence gate +1.815 [1.554, 2.101; 1.502, 2.128], entropy gate +1.371 [1.219, 1.536; 1.190, 1.552]; over the 12 conditions
  also both. KGA never adapts there, so always freezing has the same gaps.
- CIFAR-10.1 (supplement): Tent and EATA against both gates. For EATA the lower t limits are close to zero (+0.002 confidence, +0.032 entropy).

## Statements that hold for the percentile bootstrap only

- Tent against the closest gate, ATC-style: +0.171 [0.011, 0.355; -0.079, 0.422].
- SAR against the closest gate, confidence: +0.216 [0.008, 0.495; -0.151, 0.583]. The same holds for the entropy gate +0.405 [0.008, 0.821; -0.235, 1.046], the ATC-style gate +0.715
  [0.008, 1.484; -0.435, 1.864] and the drift gate +10.393 [2.977, 18.385; -1.062, 21.848]. For SAR no gate contrast survives.
- SAR against always adapt, primary panel, against KGA: -0.133 [-0.274, -0.016; -0.322, 0.057]. The fold-averaged gap behaves the same: -0.142 [-0.286, -0.025; -0.333, 0.049].
- Harm weight 20, scaled radius: Tent +0.936 [0.082, 2.105; -0.582, 2.455], EATA +0.298 [0.089, 0.606; -0.085, 0.681], SAR +0.577 [0.026, 1.141; -0.290, 1.443].
  Constant radius, Tent: +0.868 [0.046, 1.922; -0.530, 2.266]. No weight-20 gain survives.
- **15-type grid, SAR against always freeze: +0.686 [0.068, 1.631; -0.224, 1.596].** Section 8 says that KGA was below both fixed policies for Tent and SAR "with intervals over types that exclude
  zero". For SAR against always freeze that holds for the bootstrap only. This case was not among the examples named when the analysis was requested.
- Point rule below KGA, primary panels, against KGA: Tent -0.144 [-0.314, -0.017; -0.360, 0.073], EATA -0.133 [-0.320, -0.016; -0.368, 0.102], SAR -0.137 [-0.278, -0.020; -0.324, 0.049].
- Six-type grid with the type held out, ATC-style gate below KGA: EATA -0.656 [-1.423, -0.012; -1.701, 0.390], SAR -0.464 [-0.836, -0.134; -0.971, 0.043].
- ImageNet-C SAR below always freeze, mean over fold assignments: +0.582 [0.039, 1.159; -0.113, 1.277]; copies kept together +0.305 [0.019, 0.605; -0.058, 0.668].
- Office-Home with the domain held out, KGA below always freeze over the 14 candidates: +0.090 [0.009, 0.195; -0.017, 0.197]. Over the 18 cells both exclude zero.

Unresolved under both intervals, as the paper already says or implies: EATA against always adapt, and against the confidence, entropy and ATC-style gates, on the primary panel; every
CIFAR-10-C contrast against the point rule at harm weight 5; Tent and EATA against always adapt on the six-type grid with the type held out; EATA against always adapt on the 15-type grid.

Statements about which observed regret is lower do not depend on either interval and are unaffected.

## Zero counts

With the stored assignment, KGA made at least one false adaptation in 0 of 6 corruption types for Tent, 0 of 6 for EATA and 1 of 6 for SAR (one cell, pixelate).
With the radius from held-out types it made none on either grid.

Sentence that can be printed: "If corruption types are treated as independent draws, no false adaptation in any of six types is still compatible, at one-sided 95% confidence,
with up to 39.3% of types having at least one (18.1% for fifteen types)."

It does not apply to SAR in the stored assignment, where one type has a false adaptation.

## Not available

No listed contrast was unavailable.
