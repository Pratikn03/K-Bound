# Added controls: results

Design: `DESIGN.md` (28 December 2026). Exploratory, added in revision. Every row of the design is shown. pp: percentage points.
Written by `run_controls.py`; do not edit by hand.

## Parity with the stored gate results

| Panel | Adapter | Reproduced | Entries that differ (here, stored) |
|---|---|---|---|
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | yes | none |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | yes | none |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | yes | none |
| CIFAR-10-C, 6 types, Model 101 | Tent | yes | none |
| CIFAR-10-C, 6 types, Model 101 | EATA | yes | none |
| CIFAR-10-C, 6 types, Model 101 | SAR | yes | none |
| CIFAR-10-C, 6 types, Model 102 | Tent | yes | none |
| CIFAR-10-C, 6 types, Model 102 | EATA | yes | none |
| CIFAR-10-C, 6 types, Model 102 | SAR | yes | none |
| CIFAR-10-C, 15 types | Tent | yes | none |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | yes | none |
| CIFAR-10-C, 15 types | EATA | yes | none |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | yes | none |
| CIFAR-10-C, 15 types | SAR | yes | none |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | yes | none |
| ImageNet-R | Tent | yes | none |
| ImageNet-R | EATA | yes | none |
| ImageNet-R | SAR | yes | none |

Left out: nothing.

## Control A: random gate at the same adaptation rate

Random: mean and 2.5 to 97.5 percentile range of 10,000 draws. Share: draws at least as good as the gate, that is, with a value not above the gate's.

### Regret (pp per cell)

| Panel | Adapter | n_A / n | Gate | Random, mean | Random, range | Share | Best of the same size |
|---|---|---|---|---|---|---|---|
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | 1093 / 2160 | 0.182 | 6.531 | 6.187 to 6.864 | 0 | 0.167 |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | 1199 / 2160 | 0.172 | 6.026 | 5.684 to 6.359 | 0 | 0.156 |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | 1432 / 2160 | 0.164 | 4.757 | 4.438 to 5.079 | 0 | 0.149 |
| CIFAR-10-C, 6 types, Model 101 | Tent | 1080 / 2160 | 0.187 | 7.208 | 6.832 to 7.578 | 0 | 0.170 |
| CIFAR-10-C, 6 types, Model 101 | EATA | 1162 / 2160 | 0.186 | 6.821 | 6.447 to 7.188 | 0 | 0.166 |
| CIFAR-10-C, 6 types, Model 101 | SAR | 1393 / 2160 | 0.169 | 5.421 | 5.064 to 5.773 | 0 | 0.152 |
| CIFAR-10-C, 6 types, Model 102 | Tent | 1062 / 2160 | 0.178 | 7.120 | 6.743 to 7.490 | 0 | 0.146 |
| CIFAR-10-C, 6 types, Model 102 | EATA | 1132 / 2160 | 0.193 | 6.819 | 6.441 to 7.186 | 0 | 0.159 |
| CIFAR-10-C, 6 types, Model 102 | SAR | 1336 / 2160 | 0.180 | 5.627 | 5.268 to 5.993 | 0 | 0.154 |
| CIFAR-10-C, 15 types | Tent | 693 / 1350 | 0.218 | 4.720 | 4.418 to 5.027 | 0 | 0.173 |
| CIFAR-10-C, 15 types | EATA | 835 / 1350 | 0.315 | 4.168 | 3.873 to 4.471 | 0 | 0.241 |
| CIFAR-10-C, 15 types | SAR | 1074 / 1350 | 0.266 | 2.550 | 2.300 to 2.805 | 0 | 0.195 |
| ImageNet-R | Tent | 11 / 288 | 0.839 | 1.426 | 1.209 to 1.660 | 0 | 0.789 |
| ImageNet-R | EATA | 155 / 288 | 1.051 | 2.171 | 1.920 to 2.419 | 0 | 0.483 |
| ImageNet-R | SAR | 103 / 288 | 1.655 | 2.785 | 2.519 to 3.058 | 0 | 1.033 |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | 699 / 1350 | 0.191 | 4.687 | 4.385 to 4.993 | 0 | 0.160 |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | 851 / 1350 | 0.254 | 4.048 | 3.753 to 4.351 | 0 | 0.210 |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | 1117 / 1350 | 0.163 | 2.156 | 1.920 to 2.394 | 0 | 0.128 |

### Total harm (pp summed over cells)

| Panel | Adapter | n_A / n | Gate | Random, mean | Random, range | Share | Best of the same size |
|---|---|---|---|---|---|---|---|
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | 1093 / 2160 | 0.00 | 864.88 | 792.85 to 938.15 | 0 | 0.00 |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | 1199 / 2160 | 0.00 | 391.22 | 353.10 to 428.85 | 0 | 0.00 |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | 1432 / 2160 | 0.00 | 48.10 | 42.35 to 53.60 | 0 | 0.00 |
| CIFAR-10-C, 6 types, Model 101 | Tent | 1080 / 2160 | 0.15 | 680.03 | 625.55 to 734.50 | 0 | 0.00 |
| CIFAR-10-C, 6 types, Model 101 | EATA | 1162 / 2160 | 0.00 | 289.21 | 262.15 to 316.65 | 0 | 0.00 |
| CIFAR-10-C, 6 types, Model 101 | SAR | 1393 / 2160 | 0.00 | 63.57 | 56.90 to 70.25 | 0 | 0.00 |
| CIFAR-10-C, 6 types, Model 102 | Tent | 1062 / 2160 | 0.00 | 713.43 | 658.30 to 768.25 | 0 | 0.00 |
| CIFAR-10-C, 6 types, Model 102 | EATA | 1132 / 2160 | 0.15 | 316.43 | 288.40 to 344.55 | 0 | 0.00 |
| CIFAR-10-C, 6 types, Model 102 | SAR | 1336 / 2160 | 0.05 | 74.89 | 67.35 to 82.60 | 0 | 0.00 |
| CIFAR-10-C, 15 types | Tent | 693 / 1350 | 0.00 | 708.66 | 648.55 to 768.45 | 0 | 0.00 |
| CIFAR-10-C, 15 types | EATA | 835 / 1350 | 0.65 | 236.04 | 209.70 to 261.75 | 0 | 0.00 |
| CIFAR-10-C, 15 types | SAR | 1074 / 1350 | 0.00 | 19.24 | 16.05 to 22.00 | 0 | 0.00 |
| ImageNet-R | Tent | 11 / 288 | 0.00 | 89.05 | 35.50 to 150.00 | 0 | 0.00 |
| ImageNet-R | EATA | 155 / 288 | 4.50 | 73.91 | 49.50 to 98.25 | 0 | 0.00 |
| ImageNet-R | SAR | 103 / 288 | 3.50 | 81.72 | 48.00 to 118.00 | 0 | 0.00 |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | 699 / 1350 | 0.05 | 714.77 | 654.45 to 774.35 | 0 | 0.00 |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | 851 / 1350 | 0.00 | 240.58 | 214.20 to 266.15 | 0 | 0.00 |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | 1117 / 1350 | 0.00 | 20.00 | 16.95 to 22.55 | 0 | 0.00 |

### Wrong adaptations

| Panel | Adapter | n_A / n | Gate | Random, mean | Random, range | Share | Best of the same size |
|---|---|---|---|---|---|---|---|
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | 1093 / 2160 | 0 | 363.8 | 342.0 to 385.0 | 0 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | 1199 / 2160 | 1 | 308.6 | 289.0 to 329.0 | 0 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | 1432 / 2160 | 1 | 148.6 | 135.0 to 162.0 | 0 | 0 |
| CIFAR-10-C, 6 types, Model 101 | Tent | 1080 / 2160 | 1 | 367.4 | 346.0 to 389.0 | 0 | 0 |
| CIFAR-10-C, 6 types, Model 101 | EATA | 1162 / 2160 | 0 | 302.2 | 282.0 to 322.0 | 0 | 0 |
| CIFAR-10-C, 6 types, Model 101 | SAR | 1393 / 2160 | 0 | 181.9 | 167.0 to 197.0 | 0 | 0 |
| CIFAR-10-C, 6 types, Model 102 | Tent | 1062 / 2160 | 0 | 381.6 | 360.0 to 403.0 | 0 | 0 |
| CIFAR-10-C, 6 types, Model 102 | EATA | 1132 / 2160 | 2 | 317.5 | 297.0 to 338.0 | 0 | 0 |
| CIFAR-10-C, 6 types, Model 102 | SAR | 1336 / 2160 | 1 | 206.0 | 190.0 to 222.0 | 0 | 0 |
| CIFAR-10-C, 15 types | Tent | 693 / 1350 | 0 | 255.0 | 238.0 to 272.0 | 0 | 0 |
| CIFAR-10-C, 15 types | EATA | 835 / 1350 | 3 | 161.4 | 148.0 to 175.0 | 0 | 0 |
| CIFAR-10-C, 15 types | SAR | 1074 / 1350 | 0 | 50.9 | 44.0 to 57.0 | 0 | 0 |
| ImageNet-R | Tent | 11 / 288 | 0 | 7.9 | 5.0 to 10.0 | 0 | 0 |
| ImageNet-R | EATA | 155 / 288 | 6 | 24.2 | 18.0 to 30.0 | 0 | 0 |
| ImageNet-R | SAR | 103 / 288 | 5 | 23.2 | 17.0 to 30.0 | 0 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | 699 / 1350 | 1 | 257.2 | 240.0 to 274.0 | 0 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | 851 / 1350 | 0 | 164.5 | 151.0 to 178.0 | 0 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | 1117 / 1350 | 0 | 53.0 | 47.0 to 58.0 | 0 | 0 |

## Control B: tolerance sweep

Adapt if the lower end is above -t; t = 0 is the gate. The last column counts adapted cells with B <= -t.

| Panel | Adapter | Rule | ADAPT | Wrong | Wrong share of ADAPT (%) | Total harm (pp) | Missed benefit (pp) | Regret (pp) | Adapted with B <= -t |
|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | t=0 | 1093 | 0 | 0.00 | 0.00 | 393.40 | 0.182 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | t=0.1 | 1100 | 0 | 0.00 | 0.00 | 372.65 | 0.173 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | t=0.25 | 1109 | 1 | 0.09 | 0.05 | 356.00 | 0.165 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | t=0.5 | 1126 | 2 | 0.18 | 0.80 | 323.30 | 0.150 | 1 |
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | t=1 | 1174 | 5 | 0.43 | 4.50 | 246.55 | 0.116 | 1 |
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | t=2 | 1351 | 41 | 3.03 | 23.20 | 73.70 | 0.045 | 2 |
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | t=5 | 1857 | 418 | 22.51 | 490.50 | 0.45 | 0.227 | 1 |
| CIFAR-10-C, 6 types, Model 0 (original) | Tent | point | 1466 | 90 | 6.14 | 51.75 | 31.40 | 0.038 | - |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | t=0 | 1199 | 1 | 0.08 | 0.00 | 370.50 | 0.172 | 1 |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | t=0.1 | 1207 | 1 | 0.08 | 0.00 | 359.00 | 0.166 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | t=0.25 | 1222 | 1 | 0.08 | 0.00 | 327.60 | 0.152 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | t=0.5 | 1256 | 2 | 0.16 | 2.35 | 272.00 | 0.127 | 1 |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | t=1 | 1332 | 7 | 0.53 | 5.00 | 173.20 | 0.083 | 1 |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | t=2 | 1620 | 98 | 6.05 | 41.10 | 33.65 | 0.035 | 1 |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | t=5 | 2121 | 517 | 24.38 | 546.15 | 0.00 | 0.253 | 1 |
| CIFAR-10-C, 6 types, Model 0 (original) | EATA | point | 1583 | 69 | 4.36 | 29.15 | 33.75 | 0.029 | - |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | t=0 | 1432 | 1 | 0.07 | 0.00 | 355.10 | 0.164 | 1 |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | t=0.1 | 1451 | 1 | 0.07 | 0.00 | 330.85 | 0.153 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | t=0.25 | 1493 | 2 | 0.13 | 0.35 | 286.55 | 0.133 | 1 |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | t=0.5 | 1571 | 5 | 0.32 | 1.20 | 215.80 | 0.100 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | t=1 | 1762 | 38 | 2.16 | 12.35 | 91.75 | 0.048 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | t=2 | 2152 | 220 | 10.22 | 70.80 | 0.90 | 0.033 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | t=5 | 2160 | 224 | 10.37 | 72.50 | 0.00 | 0.034 | 0 |
| CIFAR-10-C, 6 types, Model 0 (original) | SAR | point | 2012 | 139 | 6.91 | 43.20 | 17.60 | 0.028 | - |
| CIFAR-10-C, 6 types, Model 101 | Tent | t=0 | 1080 | 1 | 0.09 | 0.15 | 404.50 | 0.187 | 1 |
| CIFAR-10-C, 6 types, Model 101 | Tent | t=0.1 | 1082 | 1 | 0.09 | 0.15 | 399.80 | 0.185 | 1 |
| CIFAR-10-C, 6 types, Model 101 | Tent | t=0.25 | 1088 | 2 | 0.18 | 0.80 | 388.75 | 0.180 | 1 |
| CIFAR-10-C, 6 types, Model 101 | Tent | t=0.5 | 1116 | 3 | 0.27 | 1.45 | 324.00 | 0.151 | 2 |
| CIFAR-10-C, 6 types, Model 101 | Tent | t=1 | 1165 | 9 | 0.77 | 7.05 | 246.35 | 0.117 | 2 |
| CIFAR-10-C, 6 types, Model 101 | Tent | t=2 | 1354 | 46 | 3.40 | 34.00 | 76.45 | 0.051 | 3 |
| CIFAR-10-C, 6 types, Model 101 | Tent | t=5 | 1973 | 549 | 27.83 | 731.45 | 0.90 | 0.339 | 0 |
| CIFAR-10-C, 6 types, Model 101 | Tent | point | 1432 | 72 | 5.03 | 48.45 | 30.80 | 0.037 | - |
| CIFAR-10-C, 6 types, Model 101 | EATA | t=0 | 1162 | 0 | 0.00 | 0.00 | 402.65 | 0.186 | 0 |
| CIFAR-10-C, 6 types, Model 101 | EATA | t=0.1 | 1172 | 0 | 0.00 | 0.00 | 377.95 | 0.175 | 0 |
| CIFAR-10-C, 6 types, Model 101 | EATA | t=0.25 | 1192 | 0 | 0.00 | 0.00 | 342.20 | 0.158 | 0 |
| CIFAR-10-C, 6 types, Model 101 | EATA | t=0.5 | 1246 | 3 | 0.24 | 0.55 | 273.20 | 0.127 | 0 |
| CIFAR-10-C, 6 types, Model 101 | EATA | t=1 | 1344 | 13 | 0.97 | 3.20 | 167.00 | 0.079 | 0 |
| CIFAR-10-C, 6 types, Model 101 | EATA | t=2 | 1648 | 116 | 7.04 | 44.50 | 26.00 | 0.033 | 0 |
| CIFAR-10-C, 6 types, Model 101 | EATA | t=5 | 2157 | 559 | 25.92 | 525.65 | 0.00 | 0.243 | 0 |
| CIFAR-10-C, 6 types, Model 101 | EATA | point | 1578 | 73 | 4.63 | 24.65 | 32.75 | 0.027 | - |
| CIFAR-10-C, 6 types, Model 101 | SAR | t=0 | 1393 | 0 | 0.00 | 0.00 | 365.10 | 0.169 | 0 |
| CIFAR-10-C, 6 types, Model 101 | SAR | t=0.1 | 1424 | 0 | 0.00 | 0.00 | 319.60 | 0.148 | 0 |
| CIFAR-10-C, 6 types, Model 101 | SAR | t=0.25 | 1457 | 2 | 0.14 | 0.45 | 282.35 | 0.131 | 1 |
| CIFAR-10-C, 6 types, Model 101 | SAR | t=0.5 | 1533 | 2 | 0.13 | 0.45 | 198.80 | 0.092 | 0 |
| CIFAR-10-C, 6 types, Model 101 | SAR | t=1 | 1675 | 16 | 0.96 | 4.85 | 97.60 | 0.047 | 1 |
| CIFAR-10-C, 6 types, Model 101 | SAR | t=2 | 2147 | 276 | 12.86 | 96.25 | 1.15 | 0.045 | 0 |
| CIFAR-10-C, 6 types, Model 101 | SAR | t=5 | 2160 | 282 | 13.06 | 98.55 | 0.00 | 0.046 | 0 |
| CIFAR-10-C, 6 types, Model 101 | SAR | point | 1885 | 107 | 5.68 | 33.65 | 32.75 | 0.031 | - |
| CIFAR-10-C, 6 types, Model 102 | Tent | t=0 | 1062 | 0 | 0.00 | 0.00 | 385.55 | 0.178 | 0 |
| CIFAR-10-C, 6 types, Model 102 | Tent | t=0.1 | 1067 | 0 | 0.00 | 0.00 | 373.40 | 0.173 | 0 |
| CIFAR-10-C, 6 types, Model 102 | Tent | t=0.25 | 1073 | 1 | 0.09 | 0.10 | 361.55 | 0.167 | 0 |
| CIFAR-10-C, 6 types, Model 102 | Tent | t=0.5 | 1081 | 1 | 0.09 | 0.10 | 341.10 | 0.158 | 0 |
| CIFAR-10-C, 6 types, Model 102 | Tent | t=1 | 1108 | 2 | 0.18 | 4.00 | 287.15 | 0.135 | 1 |
| CIFAR-10-C, 6 types, Model 102 | Tent | t=2 | 1273 | 33 | 2.59 | 28.85 | 99.05 | 0.059 | 4 |
| CIFAR-10-C, 6 types, Model 102 | Tent | t=5 | 1958 | 574 | 29.32 | 793.70 | 0.00 | 0.367 | 1 |
| CIFAR-10-C, 6 types, Model 102 | Tent | point | 1362 | 56 | 4.11 | 48.00 | 38.55 | 0.040 | - |
| CIFAR-10-C, 6 types, Model 102 | EATA | t=0 | 1132 | 2 | 0.18 | 0.15 | 415.75 | 0.193 | 2 |
| CIFAR-10-C, 6 types, Model 102 | EATA | t=0.1 | 1135 | 2 | 0.18 | 0.15 | 410.90 | 0.190 | 1 |
| CIFAR-10-C, 6 types, Model 102 | EATA | t=0.25 | 1145 | 3 | 0.26 | 1.10 | 391.30 | 0.182 | 1 |
| CIFAR-10-C, 6 types, Model 102 | EATA | t=0.5 | 1179 | 4 | 0.34 | 3.35 | 325.95 | 0.152 | 2 |
| CIFAR-10-C, 6 types, Model 102 | EATA | t=1 | 1269 | 11 | 0.87 | 7.15 | 203.60 | 0.098 | 2 |
| CIFAR-10-C, 6 types, Model 102 | EATA | t=2 | 1566 | 106 | 6.77 | 59.30 | 38.00 | 0.045 | 6 |
| CIFAR-10-C, 6 types, Model 102 | EATA | t=5 | 2160 | 606 | 28.06 | 603.80 | 0.00 | 0.280 | 1 |
| CIFAR-10-C, 6 types, Model 102 | EATA | point | 1540 | 85 | 5.52 | 50.55 | 39.25 | 0.042 | - |
| CIFAR-10-C, 6 types, Model 102 | SAR | t=0 | 1336 | 1 | 0.07 | 0.05 | 388.80 | 0.180 | 1 |
| CIFAR-10-C, 6 types, Model 102 | SAR | t=0.1 | 1362 | 1 | 0.07 | 0.05 | 347.60 | 0.161 | 0 |
| CIFAR-10-C, 6 types, Model 102 | SAR | t=0.25 | 1417 | 1 | 0.07 | 0.05 | 271.80 | 0.126 | 0 |
| CIFAR-10-C, 6 types, Model 102 | SAR | t=0.5 | 1493 | 3 | 0.20 | 0.55 | 193.80 | 0.090 | 0 |
| CIFAR-10-C, 6 types, Model 102 | SAR | t=1 | 1620 | 15 | 0.93 | 3.90 | 92.80 | 0.045 | 0 |
| CIFAR-10-C, 6 types, Model 102 | SAR | t=2 | 2150 | 326 | 15.16 | 118.20 | 1.70 | 0.056 | 0 |
| CIFAR-10-C, 6 types, Model 102 | SAR | t=5 | 2160 | 333 | 15.42 | 121.05 | 0.00 | 0.056 | 0 |
| CIFAR-10-C, 6 types, Model 102 | SAR | point | 1830 | 110 | 6.01 | 38.75 | 34.40 | 0.034 | - |
| CIFAR-10-C, 15 types | Tent | t=0 | 693 | 0 | 0.00 | 0.00 | 294.80 | 0.218 | 0 |
| CIFAR-10-C, 15 types | Tent | t=0.1 | 698 | 0 | 0.00 | 0.00 | 276.45 | 0.205 | 0 |
| CIFAR-10-C, 15 types | Tent | t=0.25 | 707 | 1 | 0.14 | 0.05 | 249.15 | 0.185 | 0 |
| CIFAR-10-C, 15 types | Tent | t=0.5 | 718 | 2 | 0.28 | 2.30 | 221.65 | 0.166 | 1 |
| CIFAR-10-C, 15 types | Tent | t=1 | 744 | 7 | 0.94 | 4.80 | 166.60 | 0.127 | 1 |
| CIFAR-10-C, 15 types | Tent | t=2 | 796 | 22 | 2.76 | 19.65 | 89.00 | 0.080 | 3 |
| CIFAR-10-C, 15 types | Tent | t=5 | 1027 | 179 | 17.43 | 274.35 | 3.40 | 0.206 | 0 |
| CIFAR-10-C, 15 types | Tent | point | 866 | 56 | 6.47 | 60.50 | 45.30 | 0.078 | - |
| CIFAR-10-C, 15 types | EATA | t=0 | 835 | 3 | 0.36 | 0.65 | 424.40 | 0.315 | 3 |
| CIFAR-10-C, 15 types | EATA | t=0.1 | 843 | 3 | 0.36 | 0.65 | 398.00 | 0.295 | 2 |
| CIFAR-10-C, 15 types | EATA | t=0.25 | 854 | 4 | 0.47 | 0.65 | 367.20 | 0.272 | 2 |
| CIFAR-10-C, 15 types | EATA | t=0.5 | 877 | 4 | 0.46 | 0.65 | 312.75 | 0.232 | 0 |
| CIFAR-10-C, 15 types | EATA | t=1 | 923 | 6 | 0.65 | 1.10 | 233.80 | 0.174 | 0 |
| CIFAR-10-C, 15 types | EATA | t=2 | 1010 | 16 | 1.58 | 7.55 | 116.95 | 0.092 | 0 |
| CIFAR-10-C, 15 types | EATA | t=5 | 1309 | 224 | 17.11 | 296.00 | 3.60 | 0.222 | 1 |
| CIFAR-10-C, 15 types | EATA | point | 1102 | 37 | 3.36 | 20.80 | 15.30 | 0.027 | - |
| CIFAR-10-C, 15 types | SAR | t=0 | 1074 | 0 | 0.00 | 0.00 | 359.55 | 0.266 | 0 |
| CIFAR-10-C, 15 types | SAR | t=0.1 | 1093 | 0 | 0.00 | 0.00 | 314.10 | 0.233 | 0 |
| CIFAR-10-C, 15 types | SAR | t=0.25 | 1113 | 0 | 0.00 | 0.00 | 269.05 | 0.199 | 0 |
| CIFAR-10-C, 15 types | SAR | t=0.5 | 1136 | 0 | 0.00 | 0.00 | 212.85 | 0.158 | 0 |
| CIFAR-10-C, 15 types | SAR | t=1 | 1177 | 4 | 0.34 | 1.30 | 120.65 | 0.090 | 0 |
| CIFAR-10-C, 15 types | SAR | t=2 | 1272 | 31 | 2.44 | 11.25 | 39.45 | 0.038 | 0 |
| CIFAR-10-C, 15 types | SAR | t=5 | 1350 | 64 | 4.74 | 24.15 | 0.00 | 0.018 | 0 |
| CIFAR-10-C, 15 types | SAR | point | 1315 | 42 | 3.19 | 13.65 | 6.45 | 0.015 | - |
| ImageNet-R | Tent | t=0 | 11 | 0 | 0.00 | 0.00 | 241.75 | 0.839 | 0 |
| ImageNet-R | Tent | t=0.1 | 12 | 0 | 0.00 | 0.00 | 237.50 | 0.825 | 0 |
| ImageNet-R | Tent | t=0.25 | 12 | 0 | 0.00 | 0.00 | 237.50 | 0.825 | 0 |
| ImageNet-R | Tent | t=0.5 | 12 | 0 | 0.00 | 0.00 | 237.50 | 0.825 | 0 |
| ImageNet-R | Tent | t=1 | 12 | 0 | 0.00 | 0.00 | 237.50 | 0.825 | 0 |
| ImageNet-R | Tent | t=2 | 14 | 0 | 0.00 | 0.00 | 218.25 | 0.758 | 0 |
| ImageNet-R | Tent | t=5 | 39 | 6 | 15.38 | 6.00 | 132.50 | 0.481 | 0 |
| ImageNet-R | Tent | point | 73 | 18 | 24.66 | 25.75 | 64.25 | 0.312 | - |
| ImageNet-R | EATA | t=0 | 155 | 6 | 3.87 | 4.50 | 298.25 | 1.051 | 6 |
| ImageNet-R | EATA | t=0.1 | 156 | 7 | 4.49 | 6.25 | 298.25 | 1.057 | 5 |
| ImageNet-R | EATA | t=0.25 | 160 | 7 | 4.38 | 6.25 | 290.50 | 1.030 | 5 |
| ImageNet-R | EATA | t=0.5 | 171 | 9 | 5.26 | 9.00 | 259.25 | 0.931 | 6 |
| ImageNet-R | EATA | t=1 | 193 | 13 | 6.74 | 22.25 | 202.75 | 0.781 | 8 |
| ImageNet-R | EATA | t=2 | 251 | 34 | 13.55 | 103.50 | 56.25 | 0.555 | 19 |
| ImageNet-R | EATA | t=5 | 287 | 44 | 15.33 | 137.25 | 0.00 | 0.477 | 14 |
| ImageNet-R | EATA | point | 285 | 44 | 15.44 | 137.25 | 5.00 | 0.494 | - |
| ImageNet-R | SAR | t=0 | 103 | 5 | 4.85 | 3.50 | 473.25 | 1.655 | 5 |
| ImageNet-R | SAR | t=0.1 | 106 | 5 | 4.72 | 3.50 | 458.00 | 1.602 | 4 |
| ImageNet-R | SAR | t=0.25 | 111 | 5 | 4.50 | 3.50 | 428.50 | 1.500 | 4 |
| ImageNet-R | SAR | t=0.5 | 132 | 7 | 5.30 | 11.75 | 330.25 | 1.188 | 4 |
| ImageNet-R | SAR | t=1 | 161 | 9 | 5.59 | 15.25 | 214.00 | 0.796 | 6 |
| ImageNet-R | SAR | t=2 | 218 | 36 | 16.51 | 128.00 | 100.00 | 0.792 | 24 |
| ImageNet-R | SAR | t=5 | 270 | 55 | 20.37 | 167.25 | 18.00 | 0.643 | 13 |
| ImageNet-R | SAR | point | 250 | 44 | 17.60 | 139.25 | 31.75 | 0.594 | - |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | t=0 | 699 | 1 | 0.14 | 0.05 | 258.20 | 0.191 | 1 |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | t=0.1 | 702 | 1 | 0.14 | 0.05 | 253.40 | 0.188 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | t=0.25 | 708 | 1 | 0.14 | 0.05 | 242.10 | 0.179 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | t=0.5 | 716 | 1 | 0.14 | 0.05 | 220.25 | 0.163 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | t=1 | 735 | 4 | 0.54 | 2.70 | 183.00 | 0.138 | 1 |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | t=2 | 782 | 10 | 1.28 | 9.20 | 102.15 | 0.082 | 1 |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | t=5 | 1024 | 175 | 17.09 | 266.90 | 1.45 | 0.199 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | Tent | point | 841 | 37 | 4.40 | 31.85 | 39.95 | 0.053 | - |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | t=0 | 851 | 0 | 0.00 | 0.00 | 343.00 | 0.254 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | t=0.1 | 859 | 0 | 0.00 | 0.00 | 321.80 | 0.238 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | t=0.25 | 865 | 0 | 0.00 | 0.00 | 309.60 | 0.229 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | t=0.5 | 882 | 1 | 0.11 | 0.30 | 271.70 | 0.201 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | t=1 | 919 | 4 | 0.44 | 0.80 | 208.10 | 0.155 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | t=2 | 1017 | 11 | 1.08 | 3.00 | 84.85 | 0.065 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | t=5 | 1308 | 223 | 17.05 | 298.15 | 4.20 | 0.224 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | EATA | point | 1087 | 26 | 2.39 | 11.65 | 15.15 | 0.020 | - |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | t=0 | 1117 | 0 | 0.00 | 0.00 | 220.25 | 0.163 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | t=0.1 | 1128 | 0 | 0.00 | 0.00 | 192.00 | 0.142 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | t=0.25 | 1135 | 0 | 0.00 | 0.00 | 177.10 | 0.131 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | t=0.5 | 1148 | 0 | 0.00 | 0.00 | 149.30 | 0.111 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | t=1 | 1187 | 2 | 0.17 | 0.55 | 85.05 | 0.063 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | t=2 | 1284 | 27 | 2.10 | 9.10 | 14.30 | 0.017 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | t=5 | 1350 | 64 | 4.74 | 24.15 | 0.00 | 0.018 | 0 |
| CIFAR-10-C, 15 types, random cells held out (D1) | SAR | point | 1315 | 44 | 3.35 | 14.45 | 8.85 | 0.017 | - |
