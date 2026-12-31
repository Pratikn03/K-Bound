# Findings, part 2: development-split and regressor-seed sensitivity

Both analyses are retrospective and descriptive. They were added in revision, after the primary results were known.
Run from the repository root with `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2`. Values below are from macOS/arm64 with
Python 3.11.14, numpy 2.3.5, scipy 1.17.1 and scikit-learn 1.9.0. Each script was run twice and wrote byte-identical JSON.
All ranges are minimum / median / maximum over reruns on the same cells. They are sensitivity ranges, not confidence intervals.

## S3. Held-out factors over 30 development splits

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s3_split_sensitivity.py

Output: `results/s3_split_sensitivity.json` (about 15 minutes on a busy machine).

**Design.** The pipeline of `revision_r3_transfer_map/t1_transfer_map.py`: one level of one factor is absent from fitting and
calibration, and is scored.

- *A split varies* only which development groups are used for fitting, tuning and calibration (50/25/25; salt suffix `:1` to `:30`).
- *A split does not vary* the regressor seed and settings, the scored cells, the held-out level, the records or the checkpoint.
- The stored split (no suffix) is shown separately and is not one of the 30. All 30 were run for every factor.
- For replicate and stream seed the scored condition is also absent (t1's strict rows). t1's fold partition is kept fixed. A
  second arm, `folds_also_varied` in the JSON, re-draws that partition too.
- "Wrong" is ADAPT with B <= 0 or FREEZE with B >= 0. "Committed" is ADAPT or FREEZE.

**CIFAR-10-C, pooled over levels (2,160 cells per candidate)**

| Held out | Candidate | Stored: inclusion %, wrong / committed | Inclusion % | Wrong | Committed |
|---|---|---|---|---|---|
| Corruption type | Tent | 60.7, 1 / 1408 | 60.4 / 65.3 / 69.7 | 1 / 1 / 33 | 1324 / 1401 / 1530 |
| | EATA | 54.4, 2 / 1318 | 52.7 / 57.7 / 65.9 | 0 / 1 / 6 | 1261 / 1298 / 1416 |
| | SAR | 49.5, 2 / 1485 | 43.1 / 51.1 / 58.8 | 0 / 0 / 2 | 1384 / 1442.5 / 1528 |
| Severity | Tent | 51.6, 4 / 1143 | 44.3 / 50.2 / 52.8 | 1 / 13.5 / 26 | 1055 / 1157 / 1252 |
| | EATA | 42.2, 0 / 1231 | 21.3 / 36.2 / 46.2 | 0 / 3 / 554 | 1221 / 1248.5 / 2151 |
| | SAR | 10.5, 224 / 2160 | 3.7 / 5.3 / 9.1 | 224 / 224 / 224 | 2160 / 2160 / 2160 |
| Adaptation strength | Tent | 38.9, 109 / 1220 | 30.9 / 40.9 / 49.4 | 61 / 127.5 / 234 | 1132 / 1236 / 1349 |
| | EATA | 66.2, 20 / 1296 | 62.6 / 70.6 / 79.4 | 6 / 15 / 65 | 1221 / 1284.5 / 1308 |
| | SAR | 89.0, 2 / 1467 | 86.0 / 89.4 / 91.9 | 0 / 1 / 4 | 1437 / 1461.5 / 1526 |
| Batch regime | Tent | 88.4, 4 / 1233 | 86.2 / 88.6 / 91.9 | 1 / 3 / 26 | 1299 / 1384.5 / 1442 |
| | EATA | 86.1, 3 / 1180 | 85.1 / 87.2 / 89.1 | 1 / 2 / 7 | 1223 / 1286 / 1321 |
| | SAR | 91.4, 0 / 1384 | 87.7 / 90.1 / 91.6 | 0 / 1 / 2 | 1423 / 1453 / 1480 |
| Class balance | Tent | 89.1, 1 / 1395 | 86.6 / 88.9 / 92.2 | 0 / 1 / 3 | 1246 / 1410.5 / 1476 |
| | EATA | 88.4, 2 / 1308 | 85.6 / 88.8 / 92.8 | 0 / 1 / 2 | 1223 / 1290 / 1351 |
| | SAR | 89.7, 1 / 1460 | 86.8 / 90.0 / 92.2 | 0 / 0 / 2 | 1411 / 1456 / 1499 |
| Replicate | Tent | 89.5, 3 / 1404 | 88.3 / 90.1 / 91.7 | 0 / 1 / 2 | 1339 / 1381 / 1447 |
| | EATA | 89.4, 2 / 1315 | 88.6 / 89.9 / 91.5 | 0 / 1 / 3 | 1262 / 1287.5 / 1313 |
| | SAR | 90.9, 0 / 1452 | 89.2 / 90.6 / 92.0 | 0 / 0 / 2 | 1414 / 1440 / 1468 |
| Stream seed | Tent | 90.0, 2 / 1421 | 88.2 / 89.8 / 91.1 | 0 / 1 / 4 | 1382 / 1406 / 1427 |
| | EATA | 90.2, 3 / 1294 | 88.6 / 89.8 / 91.3 | 0 / 1 / 3 | 1281 / 1297.5 / 1315 |
| | SAR | 90.4, 0 / 1441 | 89.0 / 89.9 / 90.7 | 0 / 1 / 1 | 1441 / 1450 / 1462 |

**CIFAR-10-C, named levels (1,080 cells each)**

| Level held out | Non-beneficial cells | Stored: inclusion %, wrong / committed | Inclusion % | Wrong | Committed |
|---|---|---|---|---|---|
| SAR, severity 1 | 224 | 16.9, 224 / 1080 | 3.6 / 9.6 / 16.9 | 224 / 224 / 224 | 1080 / 1080 / 1080 |
| Tent, aggressive strength | 514 | 7.6, 109 / 675 | 4.2 / 9.0 / 19.1 | 61 / 127.5 / 234 | 625 / 693.5 / 800 |
| EATA, aggressive strength | 379 | 46.1, 20 / 664 | 40.6 / 50.5 / 68.1 | 6 / 15 / 65 | 620 / 660.5 / 717 |
| EATA, severity 1 | 551 | 75.0, 0 / 172 | 32.7 / 63.6 / 86.4 | 0 / 0 / 551 | 150 / 176 / 1080 |
| Tent, severity 5 | 55 | 12.3, 4 / 1022 | 9.4 / 11.7 / 13.3 | 1 / 13.5 / 25 | 1007 / 1041 / 1066 |

EATA with severity 1 held out made no wrong decision in 22 of the 30 splits. The other eight gave 1, 14, 169, 204, 217, 221, 372 and 551.
SAR adapted on every severity-1 cell in every split.

**ImageNet-C, pooled over levels (135 cells per candidate; 20 calibration cells, 16 for stream seed)**

Batch regime and strength have one level there and there is no replicate, so they cannot be assessed.

| Held out | Candidate | Stored: inclusion %, wrong / committed | Inclusion % | Wrong | Committed |
|---|---|---|---|---|---|
| Corruption type | Tent | 92.6, 1 / 3 | 79.3 / 91.1 / 99.3 | 0 / 0 / 4 | 0 / 3 / 15 |
| | EATA | 91.1, 0 / 86 | 68.1 / 77.4 / 94.1 | 0 / 0 / 2 | 63 / 95.5 / 116 |
| | SAR | 97.0, 0 / 36 | 60.7 / 86.7 / 98.5 | 0 / 0 / 4 | 27 / 61.5 / 101 |
| Severity | Tent | 44.4, 10 / 20 | 39.3 / 54.8 / 83.0 | 0 / 7.5 / 43 | 0 / 12 / 54 |
| | EATA | 35.6, 3 / 132 | 17.8 / 32.6 / 71.1 | 0 / 3 / 3 | 49 / 133 / 135 |
| | SAR | 51.1, 0 / 74 | 38.5 / 68.5 / 88.1 | 0 / 0 / 15 | 5 / 53.5 / 123 |
| Class balance | Tent | 80.0, 0 / 1 | 56.3 / 68.1 / 80.7 | 0 / 6.5 / 34 | 1 / 12 / 44 |
| | EATA | 92.6, 0 / 114 | 83.0 / 90.4 / 97.8 | 0 / 3 / 3 | 60 / 100.5 / 131 |
| | SAR | 83.7, 19 / 58 | 78.5 / 82.2 / 84.4 | 0 / 19.5 / 21 | 29 / 66 / 93 |
| Stream seed | Tent | 91.9, 0 / 0 | 86.7 / 91.9 / 97.0 | 0 / 0 / 2 | 0 / 1 / 8 |
| | EATA | 83.0, 1 / 90 | 75.6 / 82.6 / 87.4 | 0 / 0.5 / 2 | 66 / 80.5 / 95 |
| | SAR | 84.4, 4 / 55 | 80.7 / 88.1 / 95.6 | 0 / 0 / 4 | 28 / 51 / 69 |

**Reading.** The CIFAR-10-C failures under held-out corruption type, severity and (Tent, EATA) strength occur in every split, but the
size varies. The stored values are not always typical: SAR severity inclusion (10.5%) lies above all 30 alternatives, which favours KGA,
while Tent corruption-type inclusion (60.7%) lies near the bottom of its range. ImageNet-C values should not be quoted without the range.

**Comparison with the verified numbers.** No difference. The stored split equals the committed t1 result in all 720 values compared
(check saved in the JSON). All 29 verified ranges held in the script agree. For the condition factors, minimum, median and
maximum also equal the verifier's saved output for every level (891 values). For replicate and stream seed the verifier used nine splits and
re-drew the folds; the first nine splits of `folds_also_varied` fall in the printed ranges (88.2-91.6% on CIFAR-10-C, 0-3 wrong). The
main rows above use another definition (30 splits, fixed folds), so they differ slightly from those printed ranges.

## S4. Natural shift over 100 regressor seeds

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s4_natural_seed_sweep.py

Output: `results/s4_natural_seed_sweep.json` (about 2 to 9 minutes, depending on load).

**Design.** The three analyses of `revision_r1/e10_natural_heldout.py`, with only the regressor's `random_state` changed (0 to 99). Loading,
partitions and summaries are imported from e10; at seed 0 the gate equals e10's own exactly. The roles of the stream and run seeds,
the cells, the checkpoints and the software are fixed, so these ranges understate the total uncertainty. Fitting and calibration sets hold
18 / 18 cells (Office-Home), 12 / 12 (domain held out) and 24 / 24 (Camelyon17).

**Environments.** Only the environment named at the top was run. The verifier's pinned environment (PIN: scikit-learn 1.8.0, numpy 2.4.4,
macOS/arm64) was not found on this machine (only its saved output was), and nothing was installed. PIN columns below restate its
saved values. "Stored" is the committed Linux/x86-64 run at seed 0, which the paper's tables show.

| Quantity | Stored (Linux) | Seed 0, here | Min / median / max, here | PIN min / median / max (restated) |
|---|---|---|---|---|
| **Office-Home, validation to test (490 cells)** | | | | |
| ADAPT | 67 | 66 | 41 / 56.5 / 74 | 44 / 55.5 / 71 |
| FREEZE | 58 | 58 | 55 / 57 / 63 | 55 / 57 / 62 |
| ABSTAIN | 365 | 366 | 356 / 376.5 / 392 | 362 / 377 / 389 |
| False ADAPT | 1 | 0 | 0 / 0 / 1 | 0 / 0 / 2 |
| False FREEZE | 1 | 1 | 0 / 1 / 4 | 0 / 1 / 4 |
| Wrong / committed | 2 / 125 | 1 / 124 | 0 / 1 / 5 of 98 / 113.5 / 134 | 0 / 1 / 5 of 101 / 113 / 128 |
| Inclusion % | 90.8 | 90.2 | 89.6 / 91.8 / 93.7 | 89.4 / 91.6 / 93.5 |
| KGA regret, points | 1.297 | 1.299 | 1.241 / 1.358 / 1.443 | 1.258 / 1.361 / 1.438 |
| KGA regret without label shift | 1.40 | 1.399 | 1.336 / 1.462 / 1.554 | 1.355 / 1.466 / 1.549 |
| Always-adapt / always-freeze / fixed-policy regret | 4.12 / 1.72 / 0.23 | same | no regressor, exact | same |
| Fixed policy: non-beneficial / missed updates | 60 / 25 | same | no regressor, exact | same |
| **Office-Home, domain held out (490 cells)** | | | | |
| ADAPT | 27 | 26 | 12 / 30.5 / 52 | 5 / 30 / 46 |
| FREEZE | 60 | 62 | 47 / 55 / 63 | 48 / 55 / 65 |
| False ADAPT | 2 | 2 | 0 / 1 / 7 | 0 / 1 / 6 |
| False FREEZE | 7 | 9 | 0 / 4 / 9 | 0 / 4 / 9 |
| of which SAR online aggressive | 6 | 8 | 0 / 3 / 8 | 0 / 3 / 8 |
| Wrong / committed | 9 / 87 | 11 / 88 | 0 / 5 / 12 of 67 / 86 / 106 | 0 / 4 / 15 of 62 / 85 / 108 |
| Wrong per committed % | 10.3 | 12.5 | 0 / 6.0 / 12.7 | 0 / 5.4 / 14.5 |
| Inclusion % | 79.0 | 80.0 | 78.6 / 80.4 / 82.2 | 78.4 / 80.6 / 82.9 |
| KGA regret, points | 1.620 | 1.626 | 1.545 / 1.604 / 1.673 | 1.552 / 1.605 / 1.702 |
| **Camelyon17, hospital group held out (108 cells each)** | | | | |
| Tent inclusion % | 56.5 | 53.7 | 46.3 / 52.8 / 58.3 | 47.2 / 51.9 / 59.3 |
| EATA inclusion % | 35.2 | 43.5 | 30.6 / 39.8 / 50.0 | 32.4 / 39.8 / 50.9 |
| SAR inclusion % | 27.8 | 26.9 | 22.2 / 26.9 / 30.6 | 19.4 / 26.9 / 30.6 |
| Tent false ADAPT (% of cells) | 11 (10.2) | 12 (11.1) | 9 / 12 / 17 (8.3 / 11.1 / 15.7) | 9 / 12 / 17 (8.3 / 11.1 / 15.7) |
| EATA false ADAPT (% of cells) | 14 (13.0) | 14 (13.0) | 11 / 14 / 20 (10.2 / 13.0 / 18.5) | 12 / 14 / 19 (11.1 / 13.0 / 17.6) |
| SAR false ADAPT (% of cells) | 20 (18.5) | 20 (18.5) | 18 / 22 / 24 (16.7 / 20.4 / 22.2) | 18 / 22 / 27 (16.7 / 20.4 / 25.0) |
| Tent wrong per committed % | 22.9 | 24.5 | 19.6 / 24.5 / 35.4 | 20.8 / 24.7 / 35.4 |
| EATA wrong per committed % | 21.4 | 21.1 | 17.7 / 21.1 / 28.0 | 17.7 / 21.1 / 27.0 |
| SAR wrong per committed % | 30.3 | 30.3 | 27.3 / 32.4 / 34.3 | 27.3 / 32.4 / 36.5 |
| False ADAPT, total | 45 | 46 | 42 / 48 / 55 | 43 / 48 / 57 |
| of which training hospitals held out / elsewhere | 43 / 2 | 44 / 2 | 40 / 46 / 53; elsewhere always 2 | 41 / 46 / 55; elsewhere always 2 |
| Wrong / committed, total | 46 / 184 | 47 / 186 | 43 / 49 / 56 of 178 / 186 / 198 | 43 / 49 / 58 of 176 / 187 / 198 |

**Harm** (mean accuracy lost, percentage points, over accepted updates with B <= 0)

| | Stored (Linux) | Seed 0, here | Min / median / max, here |
|---|---|---|---|
| Camelyon17 Tent, per false ADAPT | 2.02 | 1.91 | 1.84 / 2.12 / 2.72 |
| Camelyon17 EATA, per false ADAPT | 1.01 | 1.01 | 0.94 / 1.01 / 1.29 |
| Camelyon17 SAR, per false ADAPT | 0.63 | 0.63 | 0.60 / 0.63 / 0.63 |
| Office-Home fixed policy, per accepted non-beneficial update (60) | 0.94 | 0.94 | no regressor, exact |

**Statements: number of the 100 seeds in which each holds (this environment)**

| Statement | Seeds |
|---|---|
| Validation-to-test inclusion is within 4 points of 90% | 100 |
| Office-Home inclusion is lower with the domain held out, and below 90% | 100 |
| Validation to test: no accepted update reduced accuracy | 100 |
| Domain held out: no accepted update reduced accuracy | 43 |
| Domain held out: false ADAPT is below 10% of cells | 100 |
| Validation to test: FREEZE only on conservative, label shift and SAR online aggressive | 100 |
| Validation to test: KGA regret is above the fixed policy, below always-adapt, below always-freeze (each) | 100 |
| Validation to test without label shift: KGA regret is above always-adapt | 100 |
| Validation to test: exactly one wrong decision in each direction | 2 |
| ADAPT decisions fall when the domain is held out | 99 |
| Wrong decisions rise / stay equal / fall when the domain is held out | 89 / 6 / 5 |
| Wrong decisions go from exactly 2 to exactly 9 | 0 |
| Domain held out: at least 9 wrong decisions / none | 16 / 1 |
| Domain held out: exactly 6 false FREEZE for SAR online aggressive | 4 |
| Camelyon17 inclusion is below 60% for all three candidates | 100 |
| Camelyon17 inclusion order Tent > EATA > SAR | 99 |
| Camelyon17 false ADAPT at or above 10% of cells: Tent | 86 |
| Camelyon17 false ADAPT above 10% of cells: EATA and SAR (each) | 100 |
| Exactly two Camelyon17 false ADAPT outside the training hospitals, both Tent on the validation hospital | 100 |
| Always-adapt has lower regret than KGA and always-freeze for all three Camelyon17 candidates | 100 |

**Reading.** Loss of coverage on held-out domains and hospitals does not depend on the seed. The exact error counts do: "from 2 to 9 wrong
decisions" describes one run. "No accepted update reduced accuracy" may be said of validation to test only: with a domain held out, at least one
accepted update reduced accuracy in 57 of the 100 seeds and in the stored run.

**Comparison with the verified numbers.**
- All tabulated quantities agree with the verifier's results for this environment (SK19), at seed 0 and for minimum, median and maximum.
- The verified harm for Tent, 2.02 points, belongs to the stored Linux run, not to seed 0 here, which gives 1.91 (as did the verifier's macOS
  runs). One Tent decision set differs: 11 false ADAPT there, 12 here. EATA and SAR agree at two decimals.
- The verifier found every stored Linux value inside the PIN range. In this environment one unquoted value is just outside: Camelyon17 Tent KGA
  regret, 4.756 points stored against a minimum of 4.767.
- The paper's ranges should name their environment. The PIN and SK19 ranges differ at several end points (for example 0-15 against 0-12 wrong
  decisions with a domain held out), and only the SK19 ones are regenerated by this script.
