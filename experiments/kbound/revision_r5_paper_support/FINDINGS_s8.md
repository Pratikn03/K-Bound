# Findings, S8: RxRx1, CIFAR-10.1, harm weights, PACS, the scalar rules of S2.9, ImageNet-C Tent in Table S29

Retrospective and descriptive. Added in revision, after the primary results were known and after an exploratory scratch
computation of the same quantities had been seen. One source checkpoint per benchmark, except RxRx1 (three independently
trained checkpoints) and PACS (one trained source model per domain and seed). Intervals are not adjusted for multiplicity.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s8_other_panels_and_corrections.py

Output: `results/s8_other_panels_and_corrections.json`. Run time 16 s with 6 workers (28 s on the first run; macOS/arm64, Python 3.11.14,
numpy 2.3.5, scipy 1.17.1, scikit-learn 1.9.0).

**Design.** It is in the script's docstring, written before the first run. No rule, cluster or number of it was changed afterwards.
After the first run two options were added, because some refitted decisions of part C differed by a few cells from the stored
summary: `--refit-check FILE` (parts A to C only, for another environment) and `--attach-refit-check FILE` (copies that file into the JSON).
The saved JSON was made with the second option; the plain command leaves that one field null. The other environment
has scikit-learn 1.8.0, numpy 2.4.4, scipy 1.17.0. There the refits equal the stored values: all 20 arms of all six panels of
C1 (counts identical, losses to 1e-13), the three RxRx1 radii, and all CIFAR-10.1 Tent predictions. So the differences come from the
software environment, not from the script. Below, "1.9" and "1.8" name the two environments where they differ.

**Which environment the tables use.** Tables S63 and S64 use the 1.8 refit of parts A to C, because it reproduces the stored values exactly.
Parts A and B below give the 1.9 run. In them the two differ only in RxRx1 FREEZE/ABSTAIN (456/624 against 451/629) and false FREEZE, the point rule, the unprinted
radii, and KGA on CIFAR-10.1 SAR (both versions are printed in Table S63).

**Conventions.** Percentage points (pp). Gap = comparator minus KGA: positive means KGA is lower. A/F/U = ADAPT/FREEZE/ABSTAIN. Brackets:
95% cluster bootstrap (20,000 replicates). `*` = the interval excludes zero; an end equal to zero does not.
Point rule = KGA's predictor without the interval (an ablation of KGA, not an outside method).

"Tracked" below means present in `git ls-tree -r origin/main` (commit 97905c67).

## A. RxRx1

Records `results/reconciled_panels_v1/source/rxrx1/modelseed{0,1,2}.json`; stored result
`results/reconciled_panels_v1/canonical_panel_results.json` (panel `rxrx1`, online SAR only). All tracked (paths under `experiments/kbound/`).
The repository's rule (`scripts/reconcile_result_panels.py::_transfer_panel`, Protocol J) is the one described: fit on stream seeds
0-4, leave-one-out residuals, exact rank, score seeds 5-9. For the other five candidates it is applied here for the first time.

| 1,080 cells: 183 helpful, 23 zero, 874 harmful | Regret | A/F/U | False ADAPT | Gap, 15 checkpoint x seed clusters | Gap at checkpoints 0 / 1 / 2 |
|---|---|---|---|---|---|
| KGA | 0.164 | 0/456/624 | 0 | | |
| always-adapt | 6.431 | 1080/0/0 | 897 | +6.267 [5.995, 6.538]* | +5.757 / +6.559 / +6.486 |
| always-freeze | 0.164 | 0/1080/0 | 0 | 0 (identical on every cell) | 0 / 0 / 0 |
| confidence gate | 1.979 | 671/409/0 | 534 | +1.815 [1.554, 2.101]* | +1.417 / +1.765 / +2.263 |
| entropy gate | 1.535 | 572/508/0 | 449 | +1.371 [1.219, 1.536]* | +1.166 / +1.358 / +1.589 |
| point rule | 0.169 | 116/964/0 | 63 | +0.005 [-0.026, 0.044] | +0.027 / +0.008 / -0.018 |

KGA never adapts, for any candidate at any checkpoint. It forgoes all 183 helpful cells. It made 5 false FREEZE (1.8: 451 FREEZE, 4 false).

| Per checkpoint | KGA regret, A/F/U | always-adapt | always-freeze | confidence gate (A, false) | entropy gate (A, false) | Helpful cells forgone |
|---|---|---|---|---|---|---|
| 0 | 0.237, 0/135/225 | 5.993 | 0.237 | 1.654 (215, 155) | 1.403 (186, 131) | 85 |
| 1 | 0.093, 0/172/188 | 6.653 | 0.093 | 1.859 (217, 183) | 1.451 (184, 155) | 43 |
| 2 | 0.161, 0/149/211 | 6.647 | 0.161 | 2.424 (239, 196) | 1.750 (202, 163) | 55 |

| Per candidate (180 cells) | Helpful | KGA = freeze | Gap always-adapt | Gap confidence gate | Gap entropy gate | Gap point rule |
|---|---|---|---|---|---|---|
| Tent episodic | 58 | 0.304 | +0.560 [0.326, 0.786]* | +0.560 [0.326, 0.786]* | +0.560 [0.326, 0.786]* | +0.029 [-0.030, 0.103] |
| Tent online | 13 | 0.062 | +5.525 [5.149, 5.947]* | +5.525 [5.149, 5.947]* | +5.525 [5.149, 5.947]* | +0.017 [-0.022, 0.061] |
| EATA episodic | 55 | 0.271 | +0.622 [0.403, 0.830]* | +0.320 [0.176, 0.457]* | +0.195 [0.072, 0.315]* | +0.050 [-0.023, 0.140] |
| EATA online | 56 | 0.344 | +0.777 [0.561, 0.983]* | +0.613 [0.472, 0.769]* | +0.564 [0.409, 0.729]* | -0.065 [-0.162, 0.029] |
| SAR episodic | 1 | 0.001 | +4.282 [3.726, 4.816]* | +1.684 [1.314, 2.091]* | +0.795 [0.600, 1.005]* | 0 |
| SAR online | 0 | 0.000 | +25.839 [25.534, 26.161]* | +2.189 [1.178, 3.295]* | +0.586 [0.110, 1.166]* | 0 |

On both Tent candidates the two gates always adapt, so they are the same policy as always-adapt.
Two stars for the entropy gate depend on the resampling unit. Over the 12 conditions instead of the 15 clusters an independent check found
[-0.025, 0.450] for EATA episodic and [0.000, 1.367] for online SAR. Name the unit when quoting them.

**Online SAR.** Always-adapt regret 25.31 / 26.38 / 25.83 at checkpoints 0 / 1 / 2; accuracy frozen 0.278 / 0.286 / 0.281, adapted 0.025 / 0.023 / 0.023;
all 180 cells harmful; KGA 0/60/0 at each. The entropy gate also has zero regret at checkpoint 1. The point rule has zero regret.
Without online SAR (900 cells): KGA 0.196, always-adapt gap +2.353 [2.077, 2.628]*, confidence +1.740 [1.547, 1.949]*, entropy +1.528 [1.365, 1.696]*.

**Supported**
- On RxRx1 KGA never adapted, so its regret equals that of always freezing, for all six candidates and three checkpoints.
- Its regret was below the confidence and entropy gates pooled over the candidates; both intervals exclude zero and the sign is the same at all three checkpoints.
  Always freezing has exactly the same advantage, because KGA never adapted. The two facts belong in one sentence.
- Always adapting online SAR cost 25.3 to 26.4 pp; KGA froze on all 180 cells.

**Not supported**
- Any gain over always freezing, or any statement that KGA found useful updates here (it forgoes all 183 helpful cells).
- A regret difference from the point rule. The point rule has 63 false ADAPT against 0, but KGA's zero comes from never adapting.
- An interval over checkpoints (three units). The gates use no labels; KGA uses labelled calibration cells of the same conditions.

## B. CIFAR-10.1

Records `results/cifar101_multiseed_v1/seed{0..4}/per_condition_cifar101_{tent,eata,sar}_seed*.json`; stored result: panel `cifar101` of the
canonical file (Tent only). All tracked. One checkpoint, one 2,000-image test set, 12 base conditions. Stored Tent actions: 48 of 48 reproduced.

**B1, the stored Protocol K** (fit on seeds 0-2, score seeds 3-4, 48 cells). For EATA and SAR this is the same rule, not a stored result.

| | KGA: regret, A/F/U, false A | always-adapt | always-freeze | confidence gate (A, false) | entropy gate (A, false) | point rule (A, false) |
|---|---|---|---|---|---|---|
| Tent | 0.171, 0/22/26, 0 | 1.902 | 0.171 | 1.919 (34, 28) | 1.944 (29, 26) | 0.152 (22, 10) |
| gap | | +1.731 [0.687, 2.823]* | 0 | +1.748 [0.727, 2.825]* | +1.773 [0.762, 2.837]* | -0.019 [-0.175, 0.119] |
| EATA | 0.225, 3/3/42, 1 | 0.500 | 0.242 | 0.577 (24, 19) | 0.596 (21, 18) | 0.125 (27, 11) |
| gap | | +0.275 [-0.088, 0.673] | +0.017 [0.000, 0.042] | +0.352 [0.083, 0.673]* | +0.371 [0.115, 0.683]* | -0.100 [-0.244, 0.023] |
| SAR | 0.296, 33/0/15, 3 | 0.017 | 0.794 | 0.794 (0, 0) | 0.794 (0, 0) | 0.017 (48, 3) |
| gap | | -0.279 [-0.419, -0.146]* | +0.498 [0.344, 0.642]* | +0.498 [0.344, 0.642]* | +0.498 [0.344, 0.642]* | -0.279 [-0.419, -0.146]* |

With 1.8: SAR KGA 0.248, 35/0/13, 3 false; gap always-adapt -0.231 [-0.379, -0.096]*, always-freeze +0.546 [0.373, 0.708]*. Tent point rule 0.163, EATA point rule 0.121.

**B2, five-seed cross-fit, and B3, archived older decisions** (120 cells each):

| | KGA regret, A, false A (B2 / B3) | Gap always-adapt (B2) | Gap always-freeze (B2) | Gap confidence (B2) | Gap entropy (B2) | Gap point rule (B2) |
|---|---|---|---|---|---|---|
| Tent | 0.241, 0, 0 / 0.241, 0, 0 | +1.557 [0.527, 2.617]* | 0 | +1.658 [0.694, 2.664]* | +1.691 [0.742, 2.679]* | -0.128 [-0.220, -0.048]* |
| EATA | 0.356, 2, 0 / 0.354, 3, 0 | +0.207 [-0.248, 0.700] | +0.011 [0.000, 0.028] | +0.332 [0.055, 0.664]* | +0.371 [0.113, 0.685]* | -0.118 [-0.306, 0.056] |
| SAR | 0.570, 36, 2 / 0.447, 51, 3 | -0.559 [-0.726, -0.396]* | +0.297 [0.198, 0.397]* | same as freeze | same as freeze | -0.559 [-0.726, -0.396]* |

B3 gives the same signs and the same exclusions of zero, plus one more: EATA against the point rule -0.186 [-0.362, -0.023]*.

**Does KGA adapt, and which fixed policy does it tie?** Tent: never; it ties always-freeze on every cell in all three designs. EATA: 2 or 3 of the
cells; not an exact tie, but its interval against always-freeze touches zero. SAR: yes (33 of 48); it ties neither: above always-adapt, below always-freeze.

**Supported**
- On CIFAR-10.1 with Tent, KGA never adapted and its regret equals always freezing; its regret was below always-adapt and both gates, with intervals that exclude zero. Always freezing has the same advantage.
- With EATA its regret was below both gates (intervals exclude zero), as is that of always freezing (0.242), and KGA adapted on only 3 cells, 1 of them falsely; against both fixed policies the intervals include zero.
- With SAR, where 45 of 48 updates help, KGA had higher regret than always adapting and than its own point rule (intervals exclude zero).

**Not supported**
- An advantage over both fixed policies for any candidate, or over the point rule for any candidate (the point value favours the point rule in all three).
- "Regret below the gates for SAR" as a success: the gates never adapt there and always-adapt is better than KGA.

## C. Harm weights

**Weight 5 is the primary weight of the study behind Table 11**, and Table 11 prints losses at weight 5. At weight 5 every CIFAR-10-C interval
against the point rule includes zero. A sentence about weight 20 must say both, and must not suggest that Table 11 shows weight 20.

**Duplicate cells.** In C2 the random-cell panels of ImageNet-C EATA and SAR contain exact copies (99 and 91 of 135 cells), some of them in the scored
cell's own fitting or calibration set. This affects their rows and their break-even weights 32.1 and 2.08. C1 holds whole types out and is not affected.

Loss_w counts an accepted harmful update w times a missed gain.
**Sources.** C1 (main Table 11): `docs/research/kbound/next_phase/table_sources/calibration_value_summary.json`, tracked. Its per-cell files
(`output/next_phase/calibration_value_v1/`) are not in the working tree. So all of C1 was **refitted** with the unchanged `kga.calibration_value` functions
(27 folds: 6 corruption types x 3 candidates, 3 noise types x 3 candidates; one predictor, one scale model and three out-of-fold models each).
C2 (Table S42): `experiments/kbound/revision_r1/results/e9_matched_exposure_cost.json`, **not on origin/main** (local revision branch). Its random-cell panels use the stored
canonical predictions and radii (tracked, nothing refitted); its held-out-type panels were **refitted** (90 fits).

### C1, pooled-seed study, corruption type held out

Losses in pp from the 1.8 refit, which equals the summary exactly. The 1.9 refit is the main block of the JSON; there KGA scaled has 0.133 / 0.092 / 0.083 at w = 5 and 0.137 / 0.100 / 0.093
at w = 20 (Tent / EATA / SAR), KGA constant differs only for SAR (by 0.004), and every star against the point rule is the same.

| CIFAR-10-C | w | KGA constant | KGA scaled | point rule | margin tuned at w | always-adapt | always-freeze | point - constant | point - scaled |
|---|---|---|---|---|---|---|---|---|---|
| Tent | 1 | 0.215 | 0.142 | 0.075 | 0.082 | 0.798 | 12.394 | -0.141 [-0.308, 0.008] | -0.067 [-0.205, 0.034] |
| | 5 | 0.215 | 0.143 | 0.287 | 0.226 | 3.988 | 12.394 | +0.072 [-0.181, 0.293] | +0.144 [-0.129, 0.457] |
| | 20 | 0.215 | 0.146 | 1.083 | 0.233 | 15.951 | 12.394 | +0.868 [0.046, 1.922]* | +0.936 [0.082, 2.105]* |
| EATA | 1 | 0.154 | 0.089 | 0.031 | 0.029 | 0.328 | 13.134 | -0.123 [-0.293, -0.008]* | -0.059 [-0.113, -0.005]* |
| | 5 | 0.156 | 0.091 | 0.108 | 0.066 | 1.638 | 13.134 | -0.048 [-0.237, 0.107] | +0.016 [-0.055, 0.116] |
| | 20 | 0.162 | 0.099 | 0.397 | 0.094 | 6.553 | 13.134 | +0.235 [-0.036, 0.577] | +0.298 [0.089, 0.606]* |
| SAR | 1 | 0.129 | 0.082 | 0.034 | 0.034 | 0.034 | 14.047 | -0.095 [-0.204, 0.002] | -0.048 [-0.133, 0.002] |
| | 5 | 0.129 | 0.084 | 0.168 | 0.047 | 0.168 | 14.047 | +0.039 [-0.154, 0.231] | +0.083 [-0.065, 0.232] |
| | 20 | 0.131 | 0.094 | 0.671 | 0.108 | 0.671 | 14.047 | +0.540 [-0.057, 1.150] | +0.577 [0.026, 1.141]* |

Tuned margin minus KGA scaled at w = 20: Tent +0.087 [-0.167, 0.457], EATA -0.004 [-0.020, 0.006], SAR +0.014 [0.001, 0.030]*. At w = 5: +0.083 [-0.190, 0.467], -0.025 [-0.064, 0.003], -0.038 [-0.100, 0.000].

| ImageNet-C | w | KGA constant | KGA scaled | point rule | margin tuned at w | always-adapt | always-freeze | point - constant | point - scaled |
|---|---|---|---|---|---|---|---|---|---|
| Tent | 1 | 1.446 | 1.446 | 0.787 | 0.736 | 1.906 | 1.446 | -0.660 [-1.257, -0.262]* | -0.660 [-1.257, -0.262]* |
| | 5 | 1.446 | 1.446 | 2.191 | 1.376 | 9.531 | 1.446 | +0.745 [-0.253, 2.069] | +0.745 [-0.253, 2.069] |
| | 20 | 1.446 | 1.446 | 7.458 | 2.604 | 38.122 | 1.446 | +6.011 [3.514, 10.811]* | +6.011 [3.514, 10.811]* |
| EATA | 1 | 0.694 | 1.879 | 0.010 | 0.444 | 0.010 | 3.419 | -0.684 [-1.287, -0.043]* | -1.869 [-4.194, -0.126]* |
| | 5 | 0.694 | 1.879 | 0.048 | 0.444 | 0.048 | 3.419 | -0.646 [-1.171, -0.043]* | -1.831 [-4.194, -0.126]* |
| | 20 | 0.694 | 1.879 | 0.193 | 0.444 | 0.193 | 3.419 | -0.501 [-0.738, -0.043]* | -1.686 [-4.194, -0.126]* |
| SAR | 1 | 2.599 | 1.875 | 0.000 | 0.211 | 5.293 | 3.189 | -2.599 [-3.827, -0.667]* | -1.875 [-3.827, -0.434]* |
| | 5 | 2.599 | 1.875 | 0.000 | 0.211 | 26.467 | 3.189 | -2.599 [-3.827, -0.667]* | -1.875 [-3.827, -0.434]* |
| | 20 | 2.599 | 1.875 | 0.000 | 0.211 | 105.867 | 3.189 | -2.599 [-3.827, -0.667]* | -1.875 [-3.827, -0.434]* |

ImageNet-C has three clusters, so its intervals are very rough. Its Tent KGA row equals always-freeze. On the 108-cell mixed-checkpoint panel (stored summary, not recomputed), w = 20,
checkpoint held out: KGA constant 0.795, KGA scaled 5.271, point rule 1.192, tuned margin 0.403; checkpoint and type held out: 0.940, 2.633, 2.250, 0.913.

### C2, per-seed study (Table S42): point rule minus KGA (1.9 refit for held-out type)

| Panel | KGA loss at w = 1 / 5 / 20 | point rule at w = 1 / 5 / 20 | gap w = 1 | gap w = 5 | gap w = 20 |
|---|---|---|---|---|---|
| CIFAR Tent, cell | 0.179 / 0.179 / 0.179 | 0.036 / 0.126 / 0.463 | -0.144 [-0.314, -0.017]* | -0.054 [-0.159, 0.041] | +0.284 [0.111, 0.483]* |
| CIFAR EATA, cell | 0.160 / 0.160 / 0.160 | 0.027 / 0.078 / 0.270 | -0.133 [-0.320, -0.016]* | -0.082 [-0.252, 0.020] | +0.110 [-0.040, 0.241] |
| CIFAR SAR, cell | 0.166 / 0.166 / 0.166 | 0.029 / 0.111 / 0.416 | -0.137 [-0.278, -0.020]* | -0.056 [-0.234, 0.107] | +0.250 [-0.136, 0.653] |
| CIFAR Tent, type | 0.196 / 0.198 / 0.203 | 0.051 / 0.185 / 0.689 | -0.146 [-0.308, -0.017]* | -0.013 [-0.097, 0.051] | +0.486 [0.091, 1.136]* |
| CIFAR EATA, type | 0.165 / 0.165 / 0.165 | 0.026 / 0.077 / 0.270 | -0.139 [-0.316, -0.024]* | -0.087 [-0.245, 0.016] | +0.106 [-0.029, 0.246] |
| CIFAR SAR, type | 0.186 / 0.186 / 0.186 | 0.032 / 0.104 / 0.375 | -0.155 [-0.297, -0.039]* | -0.082 [-0.259, 0.094] | +0.189 [-0.179, 0.638] |
| ImageNet-C Tent, cell | 1.387 / 1.387 / 1.387 | 1.075 / 3.023 / 10.329 | -0.312 [-0.589, 0.028] | +1.636 [1.488, 1.833]* | +8.942 [7.438, 10.916]* |
| ImageNet-C EATA, cell | 0.313 / 0.313 / 0.313 | 0.013 / 0.052 / 0.196 | -0.300 [-0.411, -0.193]* | -0.261 [-0.411, -0.078]* | -0.117 [-0.411, 0.356] |
| ImageNet-C SAR, cell | 3.482 / 5.414 / 12.658 | 2.093 / 9.188 / 35.793 | -1.389 [-2.383, -0.658]* | +3.774 [1.031, 7.622]* | +23.135 [13.831, 38.672]* |

ImageNet-C always-freeze: Tent 1.446, SAR 3.189 at every weight. For SAR it has the lower loss than KGA at all three weights (intervals include zero).

### Break-even weight (KGA has the lower loss than the point rule above it)

| | Tent | EATA | SAR | Range |
|---|---|---|---|---|
| **Pooled-seed study (Table 11)**, stored summary, constant radius | 3.65 | 7.54 | 3.85 | |
| same, scaled radius | 2.28 | 4.13 | 2.47 | **2.3 to 7.5** over both radii |
| **Per-seed study (Table S42)**, stored e9, random cells | 7.29 | 11.41 | 7.66 | |
| same, type held out | 5.50 | 11.39 | 9.23 | **5.5 to 11.4** over both designs |
| ImageNet-C, pooled-seed study, constant / scaled | 2.88 / 2.88 | 72 / 195 | none | |
| ImageNet-C, per-seed study, stored e9 | 1.57 | 32.1 | 2.08 | |

"None": the point rule accepted no harm and had zero loss, so no weight favours KGA. Refit under 1.9 gives 3.65 / 7.54 / 3.98 (constant), 2.09 / 4.18 / 2.43 (scaled), 5.38 / 11.80 / 9.56 (type held out);
canonical arrays give 7.38 / 11.41 / 7.73 and ImageNet-C Tent 1.64. The CIFAR-10-C values are therefore stable to about 0.4, no better.

**Supported**
- At harm weight 20, in the pooled-seed study, KGA with the scaled radius had lower weighted loss than the point rule for all three CIFAR-10-C candidates; all three intervals over the six corruption types exclude zero (SAR and Tent narrowly). With the constant radius only Tent's does.
- The break-even weight on CIFAR-10-C was 2.3 to 7.5 in the pooled-seed study (Table 11) and 5.5 to 11.4 in the per-seed study (Table S42). Each range must name its study.

**Not supported**
- "KGA has the lower loss only above 5.5 to 11.4" as a general statement: in Table 11 KGA is already below the point rule at weight 5 (scaled: all three; constant: Tent and SAR).
- A resolved difference from the point rule at weight 5 on CIFAR-10-C: all intervals include zero, in both studies.
- An advantage over a tuned margin: at weight 20 one of three intervals excludes zero (SAR, 0.014 pp) and EATA's point value favours the margin.
- Extending the weight-20 result to ImageNet-C (KGA is worse than the point rule on EATA and SAR at every weight in the pooled-seed study; Tent equals always-freeze) or to the mixed-checkpoint panel (scaled KGA is worse than the point rule).

## D. PACS

Stored result and per-unit records: `results/reconciled_panels_v1/source/pacs/pacs_seed{0,1,2}.json`, tracked. The per-cell files lack KGA's predictions and seed 0, so the 12 stored
domain x seed means are the finest usable units. The printed interval is a typed constant in `docs/research/kbound/scripts/generate_statistical_synthesis_tables.py`, line 198 (tracked).
Sign: the caption of Table S29 says positive favours KGA, so the entries are fixed policy minus KGA (the notes' "KGA minus" wording is reversed).

| Mean regret: KGA 4.314, always-adapt 1.764, always-freeze 4.461 pp | Printed (as fractions) | Recomputed, 12 units | Recomputed, 4 domains |
|---|---|---|---|
| always-adapt minus KGA | -0.0255 [-0.0390, -0.0120] | -0.0255 [-0.0548, -0.0019]* | -0.0255 [-0.0528, +0.0018] |
| always-freeze minus KGA | +0.0015 [-0.0080, +0.0110] | +0.0015 [0.0000, 0.0044] | +0.0015 [0.0000, 0.0044] |

The scratch notes had [-0.0551, -0.0021] for the first row; the difference is bootstrap noise. The gap to always-freeze is zero in 11 of 12 units and +0.0176 in one (art painting, seed 1).

**Calibration domain.** Yes: it was among the domains used to train the source model. `docs/research/kbound/scripts/pacs_vlcs_runner.py` (tracked):

    313  cache = {d: load_domain(args.root, args.dataset, d)[0] for d in domains}
    328  src = [d for d in domains if d != d_test]
    330  f0 = erm_train([cache[s] for s in src], nC, dev, erm_steps, seed=args.seed)
    347  # calibration cells: a held-out SOURCE domain (last source) -- no test labels used
    348  cal_dom = src[-1]
    349  cal = gen_cells(f0, cache[cal_dom], nC, dev, rng, args.methods, cell_cfgs, adapt_lr=args.adapt_lr)

Training draws from all images of every source domain (line 123) and the calibration cells come from the same list. `load_domain` makes no train/validation split, although the
file's docstring (lines 12-15) speaks of a held-out source-validation split. This is the current runner; the stored seed files do not record which version made them.

**Supported:** on PACS KGA had higher regret than always adapting (the interval over 12 units excludes zero, the one over 4 domains does not). Its gap to always freezing comes from one unit of twelve.
**Not supported:** both printed intervals; calling the calibration domain "held out" without saying that the source model was trained on it; any advantage of KGA on PACS.

## E. The two scalar rules that S2.9 calls ports of POEM and AETTA (CIFAR-10-C)

Files (all tracked): KGA actions from the canonical file; saved rule decisions `results/mixed_headtohead_v1/per_condition_cifar10c_{tent_primary,eata_secondary}_{poem,aetta}_seed{0..4}.json`;
functions `experiments/kbound/poem_aetta/baselines.py`. The functions reproduce every saved decision. No SAR decisions are saved.
Seed 0 of the current panel was rebuilt: 91% (Tent) and 86% (EATA) of its cells have another benefit than the records on which the saved decisions were made; seeds 1-4 are identical.

| Gap to KGA, six corruption types | "POEM" rule | "AETTA" rule |
|---|---|---|
| E1 saved decisions: Tent | 0.885 (533 false of 1,777); +0.706 [0.488, 0.896]* | 0.738 (522 of 1,831); +0.559 [0.222, 0.817]* |
| E1: EATA | 0.384 (241 of 1,553); +0.224 [0.035, 0.390]* | 0.234 (230 of 1,618); +0.074 [-0.088, 0.201] |
| E1: Tent + EATA | 0.635; +0.465 [0.326, 0.577]* | 0.486; +0.316 [0.096, 0.509]* |
| E2 same functions, current records: Tent | 0.885; +0.706 [0.488, 0.896]* | 0.738; +0.559 [0.219, 0.814]* |
| E2: EATA | 0.383; +0.222 [0.035, 0.388]* | 0.233; +0.072 [-0.088, 0.200] |
| E2: SAR | 0.642 (0 false of 1,114); +0.476 [0.008, 0.995]* | 0.296 (0 of 1,263); +0.130 [0.000, 0.374] |
| E2: all three pooled | 0.636; +0.468 [0.373, 0.601]* | 0.422; +0.254 [0.114, 0.342]* |
| E3 rules as S2.9 words them (entropy / confidence gate): Tent | 0.811; +0.632 [0.273, 0.896]* | 0.795; +0.616 [0.253, 0.891]* |
| E3: EATA | 0.301; +0.140 [-0.004, 0.255] | 0.270; +0.109 [-0.048, 0.241] |
| E3: SAR | 0.571; +0.405 [0.008, 0.821]* | 0.382; +0.216 [0.008, 0.495]* |
| E3: all three pooled | 0.561; +0.393 [0.351, 0.446]* | 0.483; +0.314 [0.206, 0.384]* |

KGA: Tent 0.179 (0 false ADAPT), EATA 0.160 (0), SAR 0.166 (1). Always-adapt: 0.798, 0.328, 0.034 (gap for SAR -0.133 [-0.273, -0.016]*: always-adapt is lower than KGA and than both rules).

**The text of S2.9 describes other rules than those behind its numbers.** Its Tent numbers (0.0088, FA 0.2468; 0.0074, FA 0.2417) are those of E1. That "POEM" rule is a betting martingale on batch-mean entropy
combined with an entropy-decrease check, and that "AETTA" rule compares a balance-and-confidence error estimate before and after. S2.9 says they test "whether entropy decreases" and "whether
post-adaptation confidence exceeds pre-adaptation confidence"; those rules are E3 and have regrets 0.0081 and 0.0080. Either the wording or the numbers must change.

**Supported:** KGA's regret was below both scalar rules on Tent, with intervals over corruption types that exclude zero (+0.0071 [0.0049, 0.0090] and +0.0056 [0.0022, 0.0082] as fractions).
**Not supported:** the printed cell-level intervals and "p < 0.0001"; a resolved difference from the "AETTA" rule on EATA (or, with E2, on SAR); any statement about the published POEM or AETTA methods.

## F. Table S29, ImageNet-C

The EATA and SAR rows contain exact duplicate cells (see part C): use their nine-block intervals, not those over 27 conditions.

Stored canonical actions (`canonical_panel_results.json` and `source/imagenetc/`), tracked; nothing refitted. 135 cells per candidate, one checkpoint, three noise types.

| Gap | 5 stream seeds (as printed) | 27 conditions | 9 noise x severity blocks |
|---|---|---|---|
| Tent, always-freeze - KGA | +0.060 [0.000, 0.179] | +0.060 [0.000, 0.179] | +0.060 [0.000, 0.179] |
| Tent, always-adapt - KGA | +0.519 [0.193, 0.846]* | +0.519 [-0.801, 1.830] | +0.519 [-1.339, 2.162] |
| EATA, always-freeze - KGA | +3.106 [2.685, 3.542]* | +3.106 [2.282, 3.962]* | +3.106 [1.733, 4.588]* |
| EATA, always-adapt - KGA | -0.304 [-0.647, -0.081]* | -0.304 [-0.473, -0.151]* | -0.304 [-0.437, -0.167]* |
| SAR, always-freeze - KGA | -0.293 [-0.619, 0.000] | -0.293 [-1.075, 0.283] | -0.293 [-1.004, 0.274] |
| SAR, always-adapt - KGA | +1.811 [0.926, 2.696]* | +1.811 [-2.404, 7.026] | +1.811 [-2.644, 6.517] |

The printed Tent interval against always-freeze (+0.0006 [0.0000, 0.0018]) does not change with the unit, because the whole gap is one ADAPT decision in 135 cells. The printed interval against **always-adapt**
(+0.0052 [0.0019, 0.0085]) does change: it excludes zero only when stream seeds are resampled.

**Supported:** on ImageNet-C Tent KGA made one ADAPT decision, and its regret was 0.0006 below always freezing and 0.0052 below always adapting; neither interval excludes zero when conditions are resampled.
**Not supported:** a resolved advantage over either fixed policy for Tent or SAR.
