# Comparison with published label-free accuracy estimators

Status: COMPLETE. 6,480 of 6,480 cells found; stream seeds analysed: [0, 1, 2, 3, 4]. 42 files agree with MANIFEST.json.

- NVIDIA RTX PRO 6000 Blackwell Server Edition, torch 2.14.1+cu130: 6,480 cells
- Cells with a feature that is not finite: 0. Conditions in which a0 differs between adapters: 0. Sessions without a passed gradient check: 0. Last check of the bundle against the original study: CLOSE.

Rules: PLAN.md, section 4. Regret in percentage points against the per-cell oracle. Wrong = ADAPT with benefit at or below zero. Difference = rule minus KGA; positive favours KGA; 95% percentile bootstrap over the corruption types, pointwise, not adjusted. A difference is resolved if the t interval over the types excludes zero too.

## Primary forms

### Tent (2,160 cells, benefit at or below zero in 721)

| Estimator | Rule | Regret | ADAPT | FREEZE | Wrong ADAPT | Difference to KGA | 95% bootstrap | 95% t | Reading |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| KGA |  | 0.186 | 1,090 | 328 (and 742 ABSTAIN) | 0 | - | - | - | - |
| Point rule |  | 0.039 | 1,464 | 696 | 91 | -0.147 | [-0.321, -0.013] | [-0.372, +0.079] | not resolved |
| Always adapt |  | 0.791 | 2,160 | 0 | 721 | +0.606 | [+0.211, +0.946] | [+0.068, +1.143] | KGA has lower regret |
| Always freeze |  | 12.409 | 0 | 2,160 | 0 | +12.223 | [+6.265, +17.770] | [+3.915, +20.531] | KGA has lower regret |
| AC | native | 0.791 | 1,819 | 341 | 536 | +0.605 | [+0.237, +0.877] | [+0.126, +1.084] | KGA has lower regret |
| AC | calibrated, type left out | 2.165 | 964 | 1,196 | 108 | +1.980 | [+0.159, +3.928] | [-0.890, +4.849] | not resolved |
| AC | calibrated, KGA folds | 2.147 | 946 | 1,214 | 99 | +1.961 | [+0.155, +3.877] | [-0.891, +4.814] | not resolved |
| DoC | native | 0.136 | 1,365 | 795 | 84 | -0.050 | [-0.226, +0.074] | [-0.268, +0.169] | not resolved |
| DoC | calibrated, type left out | 0.114 | 1,530 | 630 | 175 | -0.072 | [-0.239, +0.035] | [-0.284, +0.139] | not resolved |
| DoC | calibrated, KGA folds | 0.087 | 1,523 | 637 | 154 | -0.099 | [-0.260, +0.015] | [-0.308, +0.110] | not resolved |
| ATC-MC, fitted T | native | 0.116 | 1,499 | 661 | 144 | -0.069 | [-0.212, +0.020] | [-0.248, +0.109] | not resolved |
| ATC-MC, fitted T | calibrated, type left out | 0.127 | 1,519 | 641 | 163 | -0.058 | [-0.202, +0.033] | [-0.240, +0.123] | not resolved |
| ATC-MC, fitted T | calibrated, KGA folds | 0.091 | 1,523 | 637 | 158 | -0.095 | [-0.231, +0.009] | [-0.271, +0.081] | not resolved |
| ATC-NE, fitted T | native | 0.082 | 1,544 | 616 | 160 | -0.104 | [-0.240, +0.012] | [-0.286, +0.078] | not resolved |
| ATC-NE, fitted T | calibrated, type left out | 0.098 | 1,541 | 619 | 167 | -0.088 | [-0.207, +0.015] | [-0.250, +0.074] | not resolved |
| ATC-NE, fitted T | calibrated, KGA folds | 0.079 | 1,549 | 611 | 162 | -0.106 | [-0.238, +0.006] | [-0.284, +0.071] | not resolved |
| COT, fitted T | native | 0.035 | 1,526 | 634 | 112 | -0.151 | [-0.312, -0.023] | [-0.363, +0.061] | not resolved |
| COT, fitted T | calibrated, type left out | 0.054 | 1,610 | 550 | 183 | -0.132 | [-0.282, -0.002] | [-0.337, +0.073] | not resolved |
| COT, fitted T | calibrated, KGA folds | 0.048 | 1,585 | 575 | 162 | -0.138 | [-0.292, -0.009] | [-0.345, +0.069] | not resolved |
| Nuclear norm, T=0.4 | native | 0.472 | 1,770 | 390 | 417 | +0.286 | [+0.042, +0.485] | [-0.040, +0.612] | not resolved |
| Nuclear norm, T=0.4 | calibrated, type left out | 0.240 | 1,355 | 805 | 158 | +0.054 | [+0.011, +0.088] | [-0.002, +0.110] | not resolved |
| Nuclear norm, T=0.4 | calibrated, KGA folds | 0.243 | 1,288 | 872 | 130 | +0.058 | [-0.071, +0.167] | [-0.107, +0.222] | not resolved |
| AETTA | native | 0.742 | 2,144 | 16 | 705 | +0.556 | [+0.185, +0.890] | [+0.039, +1.073] | KGA has lower regret |
| AETTA | calibrated, type left out | 0.080 | 1,536 | 624 | 173 | -0.106 | [-0.259, +0.023] | [-0.315, +0.103] | not resolved |
| AETTA | calibrated, KGA folds | 0.079 | 1,505 | 655 | 155 | -0.107 | [-0.254, +0.016] | [-0.304, +0.090] | not resolved |

### EATA (2,160 cells, benefit at or below zero in 556)

| Estimator | Rule | Regret | ADAPT | FREEZE | Wrong ADAPT | Difference to KGA | 95% bootstrap | 95% t | Reading |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| KGA |  | 0.169 | 1,199 | 107 (and 854 ABSTAIN) | 0 | - | - | - | - |
| Point rule |  | 0.028 | 1,581 | 579 | 67 | -0.142 | [-0.344, -0.017] | [-0.397, +0.113] | not resolved |
| Always adapt |  | 0.326 | 2,160 | 0 | 556 | +0.157 | [-0.154, +0.435] | [-0.270, +0.584] | not resolved |
| Always freeze |  | 13.138 | 0 | 2,160 | 0 | +12.969 | [+6.880, +18.749] | [+4.375, +21.563] | KGA has lower regret |
| AC | native | 0.271 | 1,597 | 563 | 235 | +0.102 | [-0.065, +0.231] | [-0.120, +0.323] | not resolved |
| AC | calibrated, type left out | 0.402 | 1,394 | 766 | 152 | +0.233 | [+0.040, +0.512] | [-0.114, +0.579] | not resolved |
| AC | calibrated, KGA folds | 0.339 | 1,397 | 763 | 142 | +0.170 | [+0.076, +0.288] | [+0.021, +0.319] | KGA has lower regret |
| DoC | native | 0.090 | 1,526 | 634 | 91 | -0.079 | [-0.278, +0.057] | [-0.333, +0.175] | not resolved |
| DoC | calibrated, type left out | 0.107 | 1,702 | 458 | 206 | -0.062 | [-0.285, +0.090] | [-0.344, +0.219] | not resolved |
| DoC | calibrated, KGA folds | 0.065 | 1,707 | 453 | 183 | -0.104 | [-0.320, +0.041] | [-0.378, +0.170] | not resolved |
| ATC-MC, fitted T | native | 0.069 | 1,668 | 492 | 153 | -0.100 | [-0.301, +0.029] | [-0.356, +0.155] | not resolved |
| ATC-MC, fitted T | calibrated, type left out | 0.082 | 1,745 | 415 | 209 | -0.087 | [-0.299, +0.055] | [-0.354, +0.180] | not resolved |
| ATC-MC, fitted T | calibrated, KGA folds | 0.066 | 1,726 | 434 | 185 | -0.104 | [-0.308, +0.031] | [-0.363, +0.155] | not resolved |
| ATC-NE, fitted T | native | 0.076 | 1,710 | 450 | 187 | -0.094 | [-0.301, +0.046] | [-0.358, +0.171] | not resolved |
| ATC-NE, fitted T | calibrated, type left out | 0.090 | 1,713 | 447 | 204 | -0.080 | [-0.289, +0.063] | [-0.344, +0.185] | not resolved |
| ATC-NE, fitted T | calibrated, KGA folds | 0.065 | 1,717 | 443 | 182 | -0.104 | [-0.311, +0.036] | [-0.366, +0.158] | not resolved |
| COT, fitted T | native | 0.025 | 1,675 | 485 | 111 | -0.145 | [-0.353, -0.011] | [-0.409, +0.119] | not resolved |
| COT, fitted T | calibrated, type left out | 0.048 | 1,789 | 371 | 210 | -0.121 | [-0.338, +0.028] | [-0.399, +0.157] | not resolved |
| COT, fitted T | calibrated, KGA folds | 0.043 | 1,768 | 392 | 191 | -0.127 | [-0.339, +0.016] | [-0.399, +0.146] | not resolved |
| Nuclear norm, T=0.4 | native | 0.136 | 1,639 | 521 | 189 | -0.033 | [-0.230, +0.099] | [-0.287, +0.220] | not resolved |
| Nuclear norm, T=0.4 | calibrated, type left out | 0.134 | 1,620 | 540 | 180 | -0.036 | [-0.229, +0.092] | [-0.282, +0.211] | not resolved |
| Nuclear norm, T=0.4 | calibrated, KGA folds | 0.129 | 1,591 | 569 | 162 | -0.040 | [-0.230, +0.083] | [-0.282, +0.201] | not resolved |
| AETTA | native | 0.326 | 2,160 | 0 | 556 | +0.157 | [-0.154, +0.435] | [-0.270, +0.584] | not resolved |
| AETTA | calibrated, type left out | 0.095 | 1,718 | 442 | 221 | -0.075 | [-0.279, +0.074] | [-0.334, +0.185] | not resolved |
| AETTA | calibrated, KGA folds | 0.072 | 1,676 | 484 | 174 | -0.097 | [-0.299, +0.037] | [-0.352, +0.158] | not resolved |

### SAR (2,160 cells, benefit at or below zero in 224)

| Estimator | Rule | Regret | ADAPT | FREEZE | Wrong ADAPT | Difference to KGA | 95% bootstrap | 95% t | Reading |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| KGA |  | 0.165 | 1,431 | 0 (and 729 ABSTAIN) | 1 | - | - | - | - |
| Point rule |  | 0.029 | 2,008 | 152 | 138 | -0.137 | [-0.275, -0.023] | [-0.319, +0.045] | not resolved |
| Always adapt |  | 0.034 | 2,160 | 0 | 224 | -0.132 | [-0.275, -0.017] | [-0.318, +0.054] | not resolved |
| Always freeze |  | 14.048 | 0 | 2,160 | 0 | +13.882 | [+7.887, +19.689] | [+5.336, +22.428] | KGA has lower regret |
| AC | native | 0.394 | 1,220 | 940 | 0 | +0.228 | [+0.010, +0.511] | [-0.143, +0.599] | not resolved |
| AC | calibrated, type left out | 0.036 | 2,148 | 12 | 220 | -0.129 | [-0.267, -0.018] | [-0.310, +0.051] | not resolved |
| AC | calibrated, KGA folds | 0.034 | 2,139 | 21 | 213 | -0.132 | [-0.274, -0.018] | [-0.317, +0.053] | not resolved |
| DoC | native | 0.072 | 1,896 | 264 | 135 | -0.094 | [-0.186, -0.014] | [-0.218, +0.031] | not resolved |
| DoC | calibrated, type left out | 0.044 | 2,136 | 24 | 223 | -0.122 | [-0.247, -0.016] | [-0.288, +0.045] | not resolved |
| DoC | calibrated, KGA folds | 0.037 | 2,134 | 26 | 214 | -0.129 | [-0.265, -0.017] | [-0.310, +0.052] | not resolved |
| ATC-MC, fitted T | native | 0.039 | 1,976 | 184 | 135 | -0.126 | [-0.256, -0.024] | [-0.294, +0.042] | not resolved |
| ATC-MC, fitted T | calibrated, type left out | 0.035 | 2,155 | 5 | 223 | -0.130 | [-0.269, -0.017] | [-0.314, +0.054] | not resolved |
| ATC-MC, fitted T | calibrated, KGA folds | 0.032 | 2,133 | 27 | 210 | -0.134 | [-0.275, -0.020] | [-0.318, +0.051] | not resolved |
| ATC-NE, fitted T | native | 0.041 | 1,968 | 192 | 137 | -0.124 | [-0.262, -0.019] | [-0.301, +0.053] | not resolved |
| ATC-NE, fitted T | calibrated, type left out | 0.034 | 2,156 | 4 | 222 | -0.131 | [-0.272, -0.018] | [-0.315, +0.053] | not resolved |
| ATC-NE, fitted T | calibrated, KGA folds | 0.035 | 2,133 | 27 | 214 | -0.131 | [-0.275, -0.017] | [-0.316, +0.055] | not resolved |
| COT, fitted T | native | 0.030 | 2,086 | 74 | 180 | -0.136 | [-0.275, -0.022] | [-0.319, +0.047] | not resolved |
| COT, fitted T | calibrated, type left out | 0.031 | 2,136 | 24 | 205 | -0.135 | [-0.275, -0.021] | [-0.318, +0.049] | not resolved |
| COT, fitted T | calibrated, KGA folds | 0.032 | 2,139 | 21 | 210 | -0.133 | [-0.275, -0.020] | [-0.318, +0.052] | not resolved |
| Nuclear norm, T=0.4 | native | 0.181 | 1,417 | 743 | 1 | +0.015 | [-0.006, +0.043] | [-0.020, +0.051] | not resolved |
| Nuclear norm, T=0.4 | calibrated, type left out | 0.037 | 2,151 | 9 | 223 | -0.129 | [-0.265, -0.017] | [-0.308, +0.051] | not resolved |
| Nuclear norm, T=0.4 | calibrated, KGA folds | 0.036 | 2,132 | 28 | 215 | -0.130 | [-0.271, -0.015] | [-0.314, +0.055] | not resolved |
| AETTA | native | 0.034 | 2,160 | 0 | 224 | -0.132 | [-0.275, -0.017] | [-0.318, +0.054] | not resolved |
| AETTA | calibrated, type left out | 0.036 | 2,155 | 5 | 223 | -0.130 | [-0.269, -0.015] | [-0.316, +0.057] | not resolved |
| AETTA | calibrated, KGA folds | 0.038 | 2,129 | 31 | 212 | -0.128 | [-0.271, -0.018] | [-0.310, +0.054] | not resolved |

## Other forms (sensitivity check)

### Tent (2,160 cells, benefit at or below zero in 721)

| Estimator | Rule | Regret | ADAPT | FREEZE | Wrong ADAPT | Difference to KGA | 95% bootstrap | 95% t | Reading |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| ATC-MC | native | 0.101 | 1,521 | 639 | 163 | -0.084 | [-0.214, +0.016] | [-0.253, +0.084] | not resolved |
| ATC-MC | calibrated, type left out | 0.129 | 1,514 | 646 | 165 | -0.057 | [-0.193, +0.033] | [-0.229, +0.114] | not resolved |
| ATC-MC | calibrated, KGA folds | 0.095 | 1,519 | 641 | 158 | -0.091 | [-0.224, +0.012] | [-0.264, +0.082] | not resolved |
| ATC-NE | native | 0.084 | 1,526 | 634 | 150 | -0.102 | [-0.231, +0.006] | [-0.274, +0.070] | not resolved |
| ATC-NE | calibrated, type left out | 0.094 | 1,539 | 621 | 165 | -0.091 | [-0.209, +0.011] | [-0.253, +0.070] | not resolved |
| ATC-NE | calibrated, KGA folds | 0.086 | 1,540 | 620 | 166 | -0.100 | [-0.228, +0.015] | [-0.276, +0.077] | not resolved |
| COT | native | 0.369 | 1,772 | 388 | 377 | +0.184 | [-0.007, +0.332] | [-0.068, +0.436] | not resolved |
| COT | calibrated, type left out | 0.178 | 1,428 | 732 | 165 | -0.008 | [-0.108, +0.062] | [-0.138, +0.122] | not resolved |
| COT | calibrated, KGA folds | 0.187 | 1,336 | 824 | 135 | +0.002 | [-0.102, +0.067] | [-0.129, +0.132] | not resolved |
| Nuclear norm | native | 0.677 | 1,806 | 354 | 497 | +0.491 | [+0.168, +0.734] | [+0.069, +0.914] | KGA has lower regret |
| Nuclear norm | calibrated, type left out | 0.551 | 1,148 | 1,012 | 134 | +0.366 | [+0.034, +0.801] | [-0.205, +0.937] | not resolved |
| Nuclear norm | calibrated, KGA folds | 0.549 | 1,106 | 1,054 | 109 | +0.364 | [+0.051, +0.754] | [-0.157, +0.884] | not resolved |
| AC, fitted T | native | 0.080 | 1,374 | 786 | 57 | -0.106 | [-0.282, -0.001] | [-0.329, +0.118] | not resolved |
| AC, fitted T | calibrated, type left out | 0.074 | 1,569 | 591 | 177 | -0.111 | [-0.279, +0.016] | [-0.331, +0.108] | not resolved |
| AC, fitted T | calibrated, KGA folds | 0.064 | 1,553 | 607 | 160 | -0.122 | [-0.287, +0.003] | [-0.337, +0.094] | not resolved |
| DoC, fitted T | native | 0.136 | 1,396 | 764 | 85 | -0.050 | [-0.240, +0.075] | [-0.288, +0.188] | not resolved |
| DoC, fitted T | calibrated, type left out | 0.138 | 1,543 | 617 | 175 | -0.047 | [-0.249, +0.076] | [-0.302, +0.208] | not resolved |
| DoC, fitted T | calibrated, KGA folds | 0.123 | 1,538 | 622 | 159 | -0.062 | [-0.258, +0.054] | [-0.308, +0.183] | not resolved |
| Nuclear norm, fitted T | native | 0.048 | 1,424 | 736 | 67 | -0.138 | [-0.307, -0.020] | [-0.351, +0.075] | not resolved |
| Nuclear norm, fitted T | calibrated, type left out | 0.059 | 1,591 | 569 | 179 | -0.127 | [-0.297, +0.010] | [-0.352, +0.099] | not resolved |
| Nuclear norm, fitted T | calibrated, KGA folds | 0.053 | 1,570 | 590 | 159 | -0.133 | [-0.301, -0.001] | [-0.355, +0.089] | not resolved |

### EATA (2,160 cells, benefit at or below zero in 556)

| Estimator | Rule | Regret | ADAPT | FREEZE | Wrong ADAPT | Difference to KGA | 95% bootstrap | 95% t | Reading |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| ATC-MC | native | 0.084 | 1,703 | 457 | 187 | -0.086 | [-0.285, +0.043] | [-0.335, +0.164] | not resolved |
| ATC-MC | calibrated, type left out | 0.094 | 1,713 | 447 | 207 | -0.076 | [-0.276, +0.058] | [-0.328, +0.177] | not resolved |
| ATC-MC | calibrated, KGA folds | 0.073 | 1,706 | 454 | 181 | -0.096 | [-0.294, +0.032] | [-0.347, +0.155] | not resolved |
| ATC-NE | native | 0.063 | 1,672 | 488 | 156 | -0.106 | [-0.307, +0.025] | [-0.359, +0.147] | not resolved |
| ATC-NE | calibrated, type left out | 0.073 | 1,738 | 422 | 199 | -0.096 | [-0.301, +0.041] | [-0.356, +0.164] | not resolved |
| ATC-NE | calibrated, KGA folds | 0.063 | 1,728 | 432 | 183 | -0.106 | [-0.309, +0.028] | [-0.364, +0.152] | not resolved |
| COT | native | 0.103 | 1,692 | 468 | 185 | -0.066 | [-0.277, +0.069] | [-0.332, +0.200] | not resolved |
| COT | calibrated, type left out | 0.103 | 1,702 | 458 | 191 | -0.066 | [-0.277, +0.069] | [-0.332, +0.200] | not resolved |
| COT | calibrated, KGA folds | 0.101 | 1,670 | 490 | 172 | -0.068 | [-0.277, +0.062] | [-0.333, +0.197] | not resolved |
| Nuclear norm | native | 0.228 | 1,596 | 564 | 218 | +0.059 | [-0.106, +0.183] | [-0.157, +0.274] | not resolved |
| Nuclear norm | calibrated, type left out | 0.211 | 1,510 | 650 | 166 | +0.041 | [-0.096, +0.149] | [-0.139, +0.221] | not resolved |
| Nuclear norm | calibrated, KGA folds | 0.204 | 1,488 | 672 | 148 | +0.035 | [-0.098, +0.136] | [-0.137, +0.207] | not resolved |
| AC, fitted T | native | 0.047 | 1,531 | 629 | 66 | -0.122 | [-0.321, -0.003] | [-0.372, +0.128] | not resolved |
| AC, fitted T | calibrated, type left out | 0.065 | 1,772 | 388 | 217 | -0.104 | [-0.328, +0.055] | [-0.392, +0.183] | not resolved |
| AC, fitted T | calibrated, KGA folds | 0.049 | 1,743 | 417 | 186 | -0.120 | [-0.340, +0.029] | [-0.398, +0.158] | not resolved |
| DoC, fitted T | native | 0.083 | 1,578 | 582 | 111 | -0.086 | [-0.289, +0.051] | [-0.346, +0.173] | not resolved |
| DoC, fitted T | calibrated, type left out | 0.100 | 1,731 | 429 | 216 | -0.070 | [-0.304, +0.091] | [-0.367, +0.228] | not resolved |
| DoC, fitted T | calibrated, KGA folds | 0.073 | 1,720 | 440 | 186 | -0.096 | [-0.319, +0.054] | [-0.377, +0.185] | not resolved |
| Nuclear norm, fitted T | native | 0.034 | 1,576 | 584 | 72 | -0.135 | [-0.337, -0.007] | [-0.394, +0.124] | not resolved |
| Nuclear norm, fitted T | calibrated, type left out | 0.058 | 1,787 | 373 | 218 | -0.111 | [-0.335, +0.047] | [-0.401, +0.179] | not resolved |
| Nuclear norm, fitted T | calibrated, KGA folds | 0.045 | 1,751 | 409 | 185 | -0.124 | [-0.341, +0.023] | [-0.401, +0.153] | not resolved |

### SAR (2,160 cells, benefit at or below zero in 224)

| Estimator | Rule | Regret | ADAPT | FREEZE | Wrong ADAPT | Difference to KGA | 95% bootstrap | 95% t | Reading |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| ATC-MC | native | 0.043 | 2,020 | 140 | 164 | -0.123 | [-0.247, -0.019] | [-0.289, +0.044] | not resolved |
| ATC-MC | calibrated, type left out | 0.037 | 2,151 | 9 | 223 | -0.128 | [-0.264, -0.016] | [-0.309, +0.052] | not resolved |
| ATC-MC | calibrated, KGA folds | 0.036 | 2,126 | 34 | 212 | -0.129 | [-0.268, -0.019] | [-0.309, +0.050] | not resolved |
| ATC-NE | native | 0.047 | 1,908 | 252 | 111 | -0.119 | [-0.250, -0.019] | [-0.285, +0.047] | not resolved |
| ATC-NE | calibrated, type left out | 0.035 | 2,155 | 5 | 223 | -0.131 | [-0.271, -0.017] | [-0.314, +0.053] | not resolved |
| ATC-NE | calibrated, KGA folds | 0.034 | 2,136 | 24 | 214 | -0.132 | [-0.275, -0.017] | [-0.318, +0.054] | not resolved |
| COT | native | 0.112 | 1,539 | 621 | 4 | -0.054 | [-0.110, -0.006] | [-0.130, +0.023] | not resolved |
| COT | calibrated, type left out | 0.033 | 2,103 | 57 | 195 | -0.133 | [-0.275, -0.019] | [-0.318, +0.053] | not resolved |
| COT | calibrated, KGA folds | 0.033 | 2,132 | 28 | 211 | -0.133 | [-0.275, -0.018] | [-0.318, +0.053] | not resolved |
| Nuclear norm | native | 0.297 | 1,262 | 898 | 0 | +0.131 | [+0.001, +0.374] | [-0.176, +0.439] | not resolved |
| Nuclear norm | calibrated, type left out | 0.032 | 2,147 | 13 | 215 | -0.133 | [-0.275, -0.020] | [-0.318, +0.052] | not resolved |
| Nuclear norm | calibrated, KGA folds | 0.034 | 2,141 | 19 | 214 | -0.132 | [-0.275, -0.017] | [-0.318, +0.055] | not resolved |
| AC, fitted T | native | 0.033 | 1,988 | 172 | 134 | -0.133 | [-0.266, -0.023] | [-0.309, +0.044] | not resolved |
| AC, fitted T | calibrated, type left out | 0.032 | 2,141 | 19 | 211 | -0.133 | [-0.274, -0.020] | [-0.317, +0.051] | not resolved |
| AC, fitted T | calibrated, KGA folds | 0.032 | 2,134 | 26 | 207 | -0.133 | [-0.275, -0.019] | [-0.319, +0.052] | not resolved |
| DoC, fitted T | native | 0.052 | 1,974 | 186 | 152 | -0.114 | [-0.228, -0.018] | [-0.265, +0.038] | not resolved |
| DoC, fitted T | calibrated, type left out | 0.037 | 2,139 | 21 | 221 | -0.128 | [-0.266, -0.016] | [-0.309, +0.052] | not resolved |
| DoC, fitted T | calibrated, KGA folds | 0.032 | 2,136 | 24 | 211 | -0.133 | [-0.273, -0.019] | [-0.318, +0.052] | not resolved |
| Nuclear norm, fitted T | native | 0.029 | 2,009 | 151 | 141 | -0.136 | [-0.275, -0.023] | [-0.320, +0.048] | not resolved |
| Nuclear norm, fitted T | calibrated, type left out | 0.033 | 2,151 | 9 | 216 | -0.133 | [-0.275, -0.019] | [-0.318, +0.053] | not resolved |
| Nuclear norm, fitted T | calibrated, KGA folds | 0.032 | 2,142 | 18 | 211 | -0.134 | [-0.275, -0.021] | [-0.318, +0.051] | not resolved |

AETTA rows: the estimate favours the adapted model in this use (PLAN.md, section 6). Nuclear norm: the native rule is our heuristic. KGA itself is calibrated with the scored type present, as in scheme (b); leaving the type out, scheme (a), is the harder test.

## Counts over estimator-adapter pairs

| Forms | Rule | Pairs | KGA lower regret (resolved) | KGA higher regret (resolved) | Equal |
|---|---|---:|---:|---:|---:|
| primary | native | 21 | 7 (2) | 14 (0) | 0 |
| primary | calibrated, type left out | 21 | 3 (0) | 18 (0) | 0 |
| primary | calibrated, KGA folds | 21 | 3 (1) | 18 (0) | 0 |
| secondary | native | 21 | 4 (1) | 17 (0) | 0 |
| secondary | calibrated, type left out | 21 | 2 (0) | 19 (0) | 0 |
| secondary | calibrated, KGA folds | 21 | 3 (0) | 18 (0) | 0 |

## Cells without a finite estimate (FREEZE), and folds without a threshold (never ADAPT)

| Adapter | Estimator | Not finite | Equal scores | Folds without threshold, type left out (of 6) | same, KGA folds | Decisions changed if B is taken in whole images |
|---|---|---:|---:|---:|---:|---:|
| Tent | AC | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| Tent | DoC | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| Tent | ATC-MC, fitted T | 0 | 16 | 0 | 0 (of 25) | 0 / 0 |
| Tent | ATC-NE, fitted T | 0 | 8 | 0 | 0 (of 25) | 0 / 0 |
| Tent | COT, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| Tent | Nuclear norm, T=0.4 | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| Tent | AETTA | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| Tent | ATC-MC | 0 | 8 | 0 | 0 (of 25) | 0 / 0 |
| Tent | ATC-NE | 0 | 13 | 0 | 0 (of 25) | 0 / 0 |
| Tent | COT | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| Tent | Nuclear norm | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| Tent | AC, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| Tent | DoC, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| Tent | Nuclear norm, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| EATA | AC | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| EATA | DoC | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| EATA | ATC-MC, fitted T | 0 | 13 | 0 | 0 (of 25) | 0 / 0 |
| EATA | ATC-NE, fitted T | 0 | 11 | 0 | 0 (of 25) | 0 / 0 |
| EATA | COT, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| EATA | Nuclear norm, T=0.4 | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| EATA | AETTA | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| EATA | ATC-MC | 0 | 13 | 0 | 0 (of 25) | 0 / 0 |
| EATA | ATC-NE | 0 | 15 | 0 | 0 (of 25) | 0 / 0 |
| EATA | COT | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| EATA | Nuclear norm | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| EATA | AC, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| EATA | DoC, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| EATA | Nuclear norm, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| SAR | AC | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| SAR | DoC | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| SAR | ATC-MC, fitted T | 0 | 14 | 0 | 0 (of 25) | 0 / 0 |
| SAR | ATC-NE, fitted T | 0 | 11 | 0 | 0 (of 25) | 0 / 0 |
| SAR | COT, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| SAR | Nuclear norm, T=0.4 | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| SAR | AETTA | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| SAR | ATC-MC | 0 | 14 | 0 | 0 (of 25) | 0 / 0 |
| SAR | ATC-NE | 0 | 22 | 0 | 0 (of 25) | 0 / 0 |
| SAR | COT | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| SAR | Nuclear norm | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| SAR | AC, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| SAR | DoC, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |
| SAR | Nuclear norm, fitted T | 0 | 0 | 0 | 0 (of 25) | 0 / 0 |

## Agreement with the saved records of the original study

| Adapter | Stream seed | Cells | Same a0 | Same B | Mean abs. difference of B (pp) | Largest | Sign changes | Largest difference of a feature (without update norm) | of the update norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tent | 0* | 432 | 100.0% | 9.7% | 0.326 | 2.750 | 6 | 0.064 | 0.5 |
| Tent | 1 | 432 | 100.0% | 80.6% | 0.014 | 0.250 | 2 | 0.006 | 0.018 |
| Tent | 2 | 432 | 100.0% | 77.5% | 0.019 | 0.550 | 0 | 0.004 | 0.014 |
| Tent | 3 | 432 | 100.0% | 75.2% | 0.019 | 0.350 | 1 | 0.0075 | 0.016 |
| Tent | 4 | 432 | 100.0% | 78.7% | 0.014 | 0.300 | 0 | 0.005 | 0.02 |
| EATA | 0* | 432 | 100.0% | 13.0% | 0.205 | 2.600 | 12 | 0.13 | 0.34 |
| EATA | 1 | 432 | 100.0% | 75.7% | 0.023 | 0.500 | 0 | 0.019 | 0.092 |
| EATA | 2 | 432 | 100.0% | 79.2% | 0.023 | 0.650 | 1 | 0.015 | 0.13 |
| EATA | 3 | 432 | 100.0% | 75.0% | 0.027 | 0.850 | 1 | 0.023 | 0.19 |
| EATA | 4 | 432 | 100.0% | 75.7% | 0.028 | 0.700 | 1 | 0.02 | 0.22 |
| SAR | 0 | 432 | 100.0% | 98.6% | 0.001 | 0.050 | 0 | 0.0025 | 0.039 |
| SAR | 1 | 432 | 100.0% | 99.1% | 0.003 | 1.050 | 0 | 0.0066 | 0.5 |
| SAR | 2 | 432 | 100.0% | 98.4% | 0.001 | 0.100 | 0 | 0.001 | 0.03 |
| SAR | 3 | 432 | 100.0% | 98.6% | 0.001 | 0.050 | 0 | 0.00066 | 0.19 |
| SAR | 4 | 432 | 100.0% | 99.5% | 0.000 | 0.050 | 0 | 0.032 | 1 |

\* The saved records of these cells were made with a software version that computes one gradient wrongly; differences are expected.

## Agreement with the records of the replication run, same checkpoint

| Adapter | Stream seed | Cells | Same a0 | Same B | Mean abs. difference of B (pp) | Largest | Sign changes | Largest difference of a feature (without update norm) | of the update norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tent | 0 | 432 | 100.0% | 91.7% | 0.008 | 0.300 | 2 | 0.0055 | 0.019 |
| Tent | 1 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
| Tent | 2 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
| Tent | 3 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
| Tent | 4 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
| EATA | 0 | 432 | 100.0% | 90.3% | 0.009 | 0.800 | 0 | 0.019 | 0.045 |
| EATA | 1 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
| EATA | 2 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
| EATA | 3 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
| EATA | 4 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
| SAR | 0 | 432 | 100.0% | 99.5% | 0.000 | 0.050 | 0 | 0.0005 | 0.023 |
| SAR | 1 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
| SAR | 2 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
| SAR | 3 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
| SAR | 4 | 432 | 100.0% | 100.0% | 0.000 | 0.000 | 0 | 0 | 0 |
