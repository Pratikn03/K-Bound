# Office-Home: printed numbers, reproduction on the June records, and new values

## The new run

- Apple GPU (PyTorch MPS), stream batches marked as requiring a gradient; macOS-26.6.2-arm64, Python 3.12.13, PyTorch 2.5.1; 2026-12-28 00:57:44 to 2026-12-28 05:04:41, all four parts with exit code 0.
- Gradient check: CPU against MPS before the run: 106 adapted tensors, batch sizes 8, 16 and 64; largest relative difference 0.6637%, none above 2%.
- Analysis (gate, intervals), all on Darwin/arm64: rows printed from scikit-learn 1.8.0 are fitted with Python 3.12.7, numpy 2.4.4, scipy 1.17.1, scikit-learn 1.8.0 (`refit_sk18.py`, `trees18`); all others with Python 3.11.14, numpy 2.3.5, scikit-learn 1.9.0 (`trees`).
- A first attempt stopped after one cell (routing helper missing); it is not used. The four parts were then run in one go.

## Match of the four parts with the June files

Configuration, evidence names and frozen accuracy are identical in every cell. The June test file behind the paper has 490 cells: it was run with `skip = s1/Clipart/test/iid/tiny`, one condition of 14 candidates. The new values below keep these 490 cells; the column "all 504" adds the missing condition.

| Part | Candidate | Cells | Mean benefit June (pp) | new (pp) | +/0/- June | new | Identical cells | Largest change (pp) | Cells with update norm 0 (identical) |
|---|---|---|---|---|---|---|---|---|---|
| full_target_test | tent_online_mild | 35 | +2.46 | +2.43 | 35/0/0 | 35/0/0 | 28 | 0.38 | 0 (0) |
| full_target_test | tent_online_aggressive | 35 | -0.04 | +0.00 | 13/3/19 | 16/1/18 | 10 | 1.54 | 0 (0) |
| full_target_test | tent_episodic_mild | 35 | +1.88 | +1.87 | 30/2/3 | 30/2/3 | 28 | 0.38 | 0 (0) |
| full_target_test | tent_episodic_aggressive | 35 | +2.03 | +2.05 | 28/3/4 | 28/4/3 | 31 | 0.38 | 0 (0) |
| full_target_test | eata_online_mild | 35 | +2.64 | +2.66 | 35/0/0 | 35/0/0 | 34 | 0.77 | 23 (23) |
| full_target_test | eata_online_aggressive | 35 | +2.52 | +2.54 | 35/0/0 | 35/0/0 | 32 | 0.77 | 23 (23) |
| full_target_test | eata_episodic_mild | 35 | +1.87 | +1.87 | 32/0/3 | 32/0/3 | 33 | 0.38 | 26 (24) |
| full_target_test | eata_episodic_aggressive | 35 | +1.81 | +1.86 | 30/2/3 | 31/1/3 | 29 | 0.38 | 26 (21) |
| full_target_test | sar_online_mild | 35 | +2.14 | +2.63 | 31/2/2 | 35/0/0 | 23 | 5.77 | 23 (23) |
| full_target_test | sar_online_aggressive | 35 | -3.10 | +2.63 | 23/0/12 | 35/0/0 | 23 | 28.85 | 23 (23) |
| full_target_test | sar_episodic_mild | 35 | +1.76 | +1.68 | 28/4/3 | 30/1/4 | 12 | 1.54 | 26 (8) |
| full_target_test | sar_episodic_aggressive | 35 | +1.74 | +1.67 | 28/3/4 | 29/2/4 | 6 | 2.31 | 26 (3) |
| full_target_test | labelshift | 35 | -49.58 | -49.58 | 0/0/35 | 0/0/35 | 35 | 0.00 | 35 (35) |
| full_target_test | conservative | 35 | -1.75 | -1.75 | 2/4/29 | 2/4/29 | 35 | 0.00 | 35 (35) |
| full_target_val | tent_online_mild | 36 | +2.92 | +2.93 | 31/3/2 | 31/3/2 | 21 | 0.38 | 0 (0) |
| full_target_val | tent_online_aggressive | 36 | +0.89 | +0.93 | 21/5/10 | 22/2/12 | 11 | 1.54 | 0 (0) |
| full_target_val | tent_episodic_mild | 36 | +1.89 | +1.91 | 28/1/7 | 28/2/6 | 34 | 0.38 | 0 (0) |
| full_target_val | tent_episodic_aggressive | 36 | +1.98 | +2.00 | 29/1/6 | 29/0/7 | 26 | 0.38 | 0 (0) |
| full_target_val | eata_online_mild | 36 | +2.72 | +2.71 | 33/1/2 | 33/1/2 | 33 | 0.38 | 21 (21) |
| full_target_val | eata_online_aggressive | 36 | +2.62 | +2.56 | 32/2/2 | 32/1/3 | 27 | 0.38 | 21 (21) |
| full_target_val | eata_episodic_mild | 36 | +1.82 | +1.83 | 28/0/8 | 28/0/8 | 35 | 0.38 | 27 (26) |
| full_target_val | eata_episodic_aggressive | 36 | +1.89 | +1.86 | 30/0/6 | 29/1/6 | 33 | 0.38 | 27 (24) |
| full_target_val | sar_online_mild | 36 | +2.38 | +2.69 | 30/2/4 | 32/1/3 | 23 | 2.69 | 21 (21) |
| full_target_val | sar_online_aggressive | 36 | -4.23 | +2.66 | 22/1/13 | 32/3/1 | 21 | 27.31 | 21 (21) |
| full_target_val | sar_episodic_mild | 36 | +1.84 | +1.77 | 29/1/6 | 28/0/8 | 7 | 1.15 | 27 (6) |
| full_target_val | sar_episodic_aggressive | 36 | +1.93 | +1.77 | 29/0/7 | 28/0/8 | 2 | 1.54 | 27 (1) |
| full_target_val | labelshift | 36 | -46.57 | -46.57 | 0/0/36 | 0/0/36 | 36 | 0.00 | 36 (36) |
| full_target_val | conservative | 36 | -1.21 | -1.21 | 3/4/29 | 3/4/29 | 36 | 0.00 | 36 (36) |
| repl_target_test | sar_online_aggressive | 54 | -2.41 | +3.12 | 35/0/19 | 48/1/5 | 35 | 23.46 | 35 (35) |
| repl_target_val | sar_online_aggressive | 54 | -2.34 | +2.63 | 35/2/17 | 50/2/2 | 37 | 29.62 | 37 (37) |

Not only the aggressive online SAR candidate moved: online SAR mild rose by 0.48 points (test) and 0.31 (validation), and the two episodic SAR candidates fell by 0.06 to 0.16 points. All other candidates moved by at most 0.06.
In both replication parts every cell with update norm zero is unchanged (35 and 37 of 54); the 19 and 17 cells with an update went from -12.9 and -13.3 points on average to +2.8 and +2.5. Cell list: `CELLS_OLD_VS_NEW.json`.

## Parity: the paper's scripts on the June records

| Result file | Values compared | Different |
|---|---|---|
| s6_officehome_rules.json | 10137 | 0 |
| s4_natural_seed_sweep.json | 7486 | 0 |
| s14_officehome_cost_weighted_gate.json | 8399 | 0 |
| s10 part f | 606 | 0 |
| e10 officehome_validation_to_test (stored: scikit-learn 1.8.0 on Linux) | 345 | 47 |
| e10 officehome_heldout_domain (stored: scikit-learn 1.8.0 on Linux) | 345 | 37 |
| canonical primary (stored: scikit-learn 1.8.0) | 632 | 124 |
| canonical test_stream_seed_replication (stored: scikit-learn 1.8.0) | 937 | 189 |

The four last rows of this table are fits with 1.9.0 and are shown for comparison only. With scikit-learn 1.8.0 and NumPy 2.4.4 on macOS/arm64 (`PARITY18.json`):

| Result file | Values compared | Different |
|---|---|---|
| e10 officehome_validation_to_test | 345 | 43 |
| e10 officehome_heldout_domain | 345 | 45 |
| canonical primary | 653 | 0 |
| canonical test_stream_seed_replication | 958 | 0 |

- **Reproduced exactly:** the two single-candidate rows (S5, S14, S19, S29) with 1.8.0 on macOS/arm64; Table S60, all ranges over seeds, matched exposure of the rerun, t intervals and Section S24.4 with 1.9.0.
- **Not reproduced by any refit on this Mac:** Tables S44 and S45, their text values, Table 12 and the 14-candidate row of Table S19. The stored file gives every printed number, and the generators give the printed tables byte for byte. But the stored run was made on Linux/x86-64 (captions of S44 and S45). With the same scikit-learn, NumPy and SciPy versions on macOS/arm64 the KGA columns differ in the rows below. Columns that need no fit (+/-, Adapt, Freeze, Fixed) are equal in every row. No Linux environment was available here, so the platform is the likely cause and not a shown one.
- For these rows the change from printed to new therefore still contains the change of platform. The clean comparison is "June, refit here" against "New": same machine, same versions, only the records differ.
- The interval over the 35 cells in the note of Table S29 is printed as [0.0032, 0.0612]. No script was found; 20,000 resamples with seed 0 give [0.0033, 0.0619], a Monte Carlo difference. The upper end 15.5% of the matched-exposure share is 15.45% in the file.

KGA columns on the June records (A/F/U & false A & false F & inclusion & regret) where the printed run and the 1.8.0 refit differ:

| Design | Candidate | Printed (1.8.0, Linux) | Refit 1.8.0, macOS | Refit 1.9.0, macOS |
|---|---|---|---|---|
| validation to test | conservative | 0/12/23 & 0 & 1 & 62.9 & 0.03 | 0/12/23 & 0 & 1 & 65.7 & 0.03 | 0/12/23 & 0 & 1 & 65.7 & 0.03 |
| validation to test | eata_episodic_aggressive | 5/0/30 & 1 & 0 & 91.4 & 1.71 | 4/0/31 & 1 & 0 & 88.6 & 1.74 | 2/0/33 & 0 & 0 & 94.3 & 1.76 |
| validation to test | eata_episodic_mild | 1/0/34 & 0 & 0 & 94.3 & 1.91 | 3/0/32 & 0 & 0 & 88.6 & 1.86 | 1/0/34 & 0 & 0 & 94.3 & 1.91 |
| validation to test | eata_online_aggressive | 14/0/21 & 0 & 0 & 91.4 & 1.14 | 12/0/23 & 0 & 0 & 94.3 & 1.40 | 15/0/20 & 0 & 0 & 91.4 & 1.11 |
| validation to test | eata_online_mild | 15/0/20 & 0 & 0 & 88.6 & 1.21 | 14/0/21 & 0 & 0 & 91.4 & 1.34 | 16/0/19 & 0 & 0 & 88.6 & 1.12 |
| validation to test | sar_episodic_aggressive | 2/0/33 & 0 & 0 & 94.3 & 1.68 | 3/0/32 & 0 & 0 & 94.3 & 1.63 | 3/0/32 & 0 & 0 & 94.3 & 1.63 |
| validation to test | sar_episodic_mild | 2/0/33 & 0 & 0 & 94.3 & 1.73 | 2/0/33 & 0 & 0 & 91.4 & 1.73 | 1/0/34 & 0 & 0 & 91.4 & 1.79 |
| validation to test | tent_episodic_aggressive | 3/0/32 & 0 & 0 & 97.1 & 1.90 | 2/0/33 & 0 & 0 & 97.1 & 1.93 | 3/0/32 & 0 & 0 & 94.3 & 1.90 |
| validation to test | tent_online_aggressive | 0/0/35 & 0 & 0 & 94.3 & 0.96 | 0/0/35 & 0 & 0 & 91.4 & 0.96 | 0/0/35 & 0 & 0 & 91.4 & 0.96 |
| validation to test | pooled | 67/58/365 & 1 & 1 & 90.8 & 1.30 | 65/58/367 & 1 & 1 & 90.4 & 1.32 | 66/58/366 & 0 & 1 & 90.2 & 1.30 |
| domain held out | conservative | 0/7/28 & 0 & 1 & 60.0 & 0.03 | 0/3/32 & 0 & 0 & 65.7 & 0.03 | 0/9/26 & 0 & 1 & 60.0 & 0.03 |
| domain held out | eata_online_aggressive | 9/0/26 & 0 & 0 & 88.6 & 1.81 | 5/0/30 & 0 & 0 & 88.6 & 2.30 | 7/0/28 & 0 & 0 & 91.4 & 1.93 |
| domain held out | sar_episodic_aggressive | 0/0/35 & 0 & 0 & 88.6 & 1.89 | 0/0/35 & 0 & 0 & 91.4 & 1.89 | 0/0/35 & 0 & 0 & 91.4 & 1.89 |
| domain held out | sar_episodic_mild | 0/0/35 & 0 & 0 & 91.4 & 1.85 | 0/0/35 & 0 & 0 & 94.3 & 1.85 | 0/0/35 & 0 & 0 & 91.4 & 1.85 |
| domain held out | sar_online_aggressive | 0/18/17 & 0 & 6 & 60.0 & 1.58 | 0/11/24 & 0 & 0 & 65.7 & 1.58 | 0/18/17 & 0 & 8 & 60.0 & 1.58 |
| domain held out | tent_episodic_aggressive | 1/0/34 & 0 & 0 & 80.0 & 2.02 | 3/0/32 & 0 & 0 & 80.0 & 1.90 | 2/0/33 & 0 & 0 & 82.9 & 1.98 |
| domain held out | tent_episodic_mild | 6/0/29 & 2 & 0 & 74.3 & 1.82 | 1/0/34 & 0 & 0 & 80.0 & 1.88 | 6/0/29 & 2 & 0 & 77.1 & 1.82 |
| domain held out | pooled | 27/60/403 & 2 & 7 & 79.0 & 1.62 | 20/49/421 & 0 & 0 & 80.6 & 1.65 | 26/62/402 & 2 & 9 & 80.0 & 1.63 |

New records, seed 0, by library version (pooled over 14 candidates):

| Design | 1.8.0 (Tables S44, S45) | 1.9.0 (Table S60) |
|---|---|---|
| validation to test | 76/46/368 & 0 & 0 & 91.2 & 1.34 | 78/46/366 & 0 & 0 & 91.0 & 1.34 |
| domain held out | 54/38/398 & 5 & 0 & 79.8 & 1.62 | 58/44/388 & 9 & 1 & 79.6 & 1.64 |

With the domain held out the two runs differ in the number of false ADAPT decisions (5 against 9). Neither is the more correct one; the range over 100 seeds is 0 to 10 with median 5.

All rows below: "June, refit here" and both "New" columns use the version in the column "scikit-learn". `OLD_VS_NEW.json` also holds the values with 1.9.0 for every row.

## Every printed number

| Id | File | Locating words | scikit-learn | Printed | June, stored result | June, refit here | New (490) | New, all 504 | Statement |
|---|---|---|---|---|---|---|---|---|---|
| M1 | mainsrc/sec1_intro.tex | `regret was below that of always freezing (1.30 against 1.72 percentage points)` | 1.8.0 | 1.30; 1.72 | same | 1.32; 1.72 | 1.34; 1.80 | 1.36; 1.87 | holds, new value |
| M2 | mainsrc/sec1_intro.tex | `a fixed policy chosen per candidate (0.23)` | 1.8.0 | 0.23 | same | same | 0.10 | 0.10 | holds, new value |
| M3 | mainsrc/sec1_intro.tex | `most of the advantage over freezing disappeared when the scored domain was held out` | 1.8.0 | gap to always-freeze 0.42 -> 0.10 | same | gap to always-freeze 0.40 -> 0.07 | gap to always-freeze 0.46 -> 0.19 | gap to always-freeze 0.52 -> 0.20 | holds (0.46 to 0.19 points) |
| M4 | mainsrc/sec8_results.tex | `KGA issued 67 \ADAPT, 58 \FREEZE{} and 365 \ABSTAIN{} decisions over the 490 cells` | 1.8.0 | 67/58/365 of 490 | same | 65/58/367 of 490 | 76/46/368 of 490 | 83/48/373 of 504 | holds, new value |
| M5 | mainsrc/sec8_results.tex | `with one wrong decision in each direction and 90.8\% interval inclusion` | 1.8.0 | 1; 1; 90.8 | same | 1; 1; 90.4 | 0; 0; 91.2 | 0; 0; 91.5 | does not hold: no wrong decision in either direction now |
| M6 | mainsrc/sec8_results.tex | `0 to 5 wrong decisions and 89.6--93.7\% inclusion over 100 regressor seeds` | 1.9.0 | 0--5; 89.6--93.7 | same | same | 0--4; 90.0--93.5 | 0--4; 90.3--93.7 | holds, new value |
| M7 | mainsrc/sec8_results.tex | `Its pooled regret (1.30 percentage points) was below that of always freezing (1.72;` | 1.8.0 | 1.30; 1.72 | same | 1.32; 1.72 | 1.34; 1.80 | 1.36; 1.87 | holds, new value |
| M8 | mainsrc/sec8_results.tex | `the interval excludes zero over the 18 distinct cells and over the 14 candidates, but not over the three target domains` | 1.9.0 | +0.417 cells [+0.189, +0.681] cand [+0.164, +0.703] | same | same | +0.465 cells [+0.241, +0.717] cand [+0.210, +0.744] | +0.510 cells [+0.258, +0.797] cand [+0.230, +0.810] | holds: cells and candidates exclude zero, domains do not |
| M8b | mainsrc/sec8_results.tex | `but not over the three target domains, and there is one checkpoint` | 1.9.0 | (interval over domains not printed) | boot [+0.000, +1.109], t [-1.033, +1.905] | same | boot [+0.000, +1.124], t [-0.954, +1.920] | boot [+0.000, +1.204], t [-1.038, +2.057] | holds: cells and candidates exclude zero, domains do not |
| M9 | mainsrc/sec8_results.tex | `fixed policy chosen per candidate on the validation cells (0.23)` | 1.8.0 | 0.23 | same | same | 0.10 | 0.10 | holds, new value |
| M10 | mainsrc/sec8_results.tex | `Its lower regret than always adapting (4.12) comes from one label-shift-correction candidate` | 1.8.0 | 4.12 | same | same | 3.76 | 3.72 | holds, new value |
| M11 | mainsrc/sec8_results.tex | `KGA made 1 non-beneficial update in 67 and the fixed policy 60 in 385` | 1.8.0 | 1 in 67; 60 in 385 | same | 1 in 65; 60 in 385 | 0 in 76; 49 in 420 | 0 in 83; 49 in 432 | does not hold as written: 0 non-beneficial updates in 76; the comparison itself holds |
| M12 | mainsrc/sec8_results.tex | `random picks at KGA's exposure from the fixed policy's updates average 4.3` | 1.8.0 | 4.3 | same | same | 2.7 | 2.9 | holds, new value |
| M13 | mainsrc/sec8_results.tex | `lower weighted loss than KGA and always freezing (0.89 against 1.30 and 1.72 percentage points` | 1.9.0 | 0.89; 1.30; 1.72 | same | same | 0.72; 1.34; 1.80 | 0.72; 1.36; 1.87 | holds, new value |
| M13b | mainsrc/sec8_results.tex | `the intervals over cells and over candidates exclude zero, also with the scored domain held out` | 1.9.0 | both exclude zero (4 gaps) | both exclude zero; both exclude zero; both exclude zero; both exclude zero | same | both exclude zero; both exclude zero; both exclude zero; both exclude zero | both exclude zero; both exclude zero; both exclude zero; both exclude zero | holds |
| M14 | mainsrc/sec8_results.tex | `The point rule (0.56), a margin tuned on the validation cells (0.52)` | 1.9.0 | 0.56; 0.52 | same | same | 0.47; 0.32 | 0.45; 0.32 | holds, new value |
| M15 | mainsrc/sec8_results.tex | `(0.48) and a fixed policy chosen per candidate at that weight (0.40)` | 1.9.0 | 0.48; 0.40 | same | same | 0.41; 0.21 | 0.40; 0.21 | holds, new value |
| M15b | mainsrc/sec8_results.tex | `only the gaps to the last two exclude zero under both intervals` | 1.9.0 | point neither; tuned cells18 only; tuned_cal both; fixed_w both | point neither; tuned_margin cells18 only; tuned_margin_cal both exclude zero; fixed_w both exclude zero | same | point neither; tuned_margin both exclude zero; tuned_margin_cal both exclude zero; fixed_w both exclude zero | point neither; tuned_margin both exclude zero; tuned_margin_cal both exclude zero; fixed_w both exclude zero | does not hold: three gaps exclude zero under both intervals, all but that to the point rule |
| M16 | mainsrc/sec8_results.tex | `inclusion fell to 79.0\% on Office-Home (78.6--82.2\% over the seeds)` | 1.8.0 and 1.9.0 | 79.0; 78.6--82.2 | same | 80.6; 78.6--82.2 | 79.8; 79.4--82.9 | 79.4; 78.6--82.1 | holds, new value |
| M17 | mainsrc/sec8_results.tex | `On Office-Home the advantage over always freezing shrank to about 0.1 points` | 1.8.0 | 0.1 | same | same | 0.2 | 0.2 | holds with 0.2 instead of 0.1; 5 of 54 ADAPT decisions are now without benefit (2 of 27 before) |
| M18 | mainsrc/sec8_results.tex | `Test split, same domains & Office-Home; 14 candidates & 490 & 90.8 & 2 / 125` | 1.8.0 | 490 & 90.8 & 2 / 125 | same | 490 & 90.4 & 2 / 123 | 490 & 91.2 & 0 / 122 | 504 & 91.5 & 0 / 131 | row changes; statement holds |
| M19 | mainsrc/sec8_results.tex | `Domain & Office-Home; 14 candidates & 490 & 79.0 & 9 / 87` | 1.8.0 | 490 & 79.0 & 9 / 87 | same | 490 & 80.6 & 0 / 69 | 490 & 79.8 & 5 / 92 | 504 & 79.4 & 5 / 95 | row changes; statement holds (coverage below nominal) |
| M20 | mainsrc/sec9_limitations.tex | `it accepted no update that reduced accuracy on Office-Home, at low exposure` | 1.8.0 | harm 0; exposure 14% of cells | same | harm 0; exposure 13% of cells | harm 0; exposure 16% of cells | harm 0; exposure 16% of cells | holds |
| M21 | mainsrc/sec8_results.tex | `the gate mostly kept the frozen model` | 1.8.0 | 35-cell panel A/F/U 0/11/24 | same | same | 35-cell panel A/F/U 10/0/25 | 35-cell panel A/F/U 10/0/26 | holds in number (25 of 35 and 38 of 54 cells keep the frozen model; 414 of 490 for 14 candidates), but always adapting is now the better policy for this candidate |
| M22 | mainsrc/sec10_conclusion.tex | `regret lay below always-freeze and above a fixed policy chosen per candidate` | 1.8.0 | 1.30; 1.72; 0.23 | same | 1.32; 1.72; 0.23 | 1.34; 1.80; 0.10 | 1.36; 1.87; 0.10 | holds, new value |
| S1 | supp/suppB.tex | `Office-Home primary & 35 & 0.0158 & 0.0468 & 0.0158 & 0.0000 & 0.3143` | 1.8.0 | 0.0158 / 0.0468 / 0.0158; 0.0000; 0.3143 | same | same | 0.0176 / 0.0000 / 0.0263; 0.0000; 0.2857 | 0.0184 / 0.0000 / 0.0268; 0.0000; 0.2778 | does not hold: the order of the fixed policies reverses; KGA lies between them |
| S2 | supp/suppB.tex | `Office-Home stream seeds & 54 & 0.0215 & 0.0458 & 0.0217 & 0.0000 & 0.2778` | 1.8.0 | 0.0215 / 0.0458 / 0.0217; 0.0000; 0.2778 | same | same | 0.0184 / 0.0009 / 0.0321; 0.0000; 0.2963 | 0.0184 / 0.0009 / 0.0321; 0.0000; 0.2963 | does not hold: the order of the fixed policies reverses; KGA lies between them |
| S3 | supp/suppB.tex | `KGA regret is 0.0158, tying always-freeze (0.0158) and below always-adapt (0.0468), with 0 \adapt{} decisions` | 1.8.0 | 0.0158 / 0.0468 / 0.0158; 0 ADAPT | same | same | 0.0176 / 0.0000 / 0.0263; 10 ADAPT | 0.0184 / 0.0000 / 0.0268; 10 ADAPT | does not hold: the order of the fixed policies reverses; KGA lies between them |
| S4 | supp/suppB.tex | `Archived stream-seed replay & 54 & .0215 / .0458 / .0217 & 1/14/39` | 1.8.0 | 0.0215 / 0.0458 / 0.0217; 1/14/39 | same | same | 0.0184 / 0.0009 / 0.0321; 16/0/38 | 0.0184 / 0.0009 / 0.0321; 16/0/38 | does not hold: the order of the fixed policies reverses; KGA lies between them |
| S5 | supp/suppB.tex | `has KGA regret 0.0215 versus 0.0458 and 0.0217, a small point advantage relative to each fixed policy` | 1.8.0 | 0.0215 / 0.0458 / 0.0217 | same | same | 0.0184 / 0.0009 / 0.0321 | 0.0184 / 0.0009 / 0.0321 | does not hold: the order of the fixed policies reverses; KGA lies between them |
| S5b | supp/suppB.tex | `the seed-level interval includes zero, so the comparison remains descriptive` | 1.8.0 | against always-freeze [0.0000, 0.0006] | same | same | against always-freeze [0.0075, 0.0173] | against always-freeze [0.0075, 0.0173] | does not hold: the seed-level intervals exclude zero |
| S6 | supp/suppB.tex | `has regret 0.0004, against 0.0215 for KGA, 0.0458 for always-adapt and 0.0217 for always-freeze` | 1.8.0 | 0.0004; 0.0215; 0.0458; 0.0217 | same | same | 0.0108; 0.0184; 0.0009; 0.0321 | 0.0108; 0.0184; 0.0009; 0.0321 | withdrawn: 0.0108 for the rule against 0.0009 for always-adapt |
| S7 | supp/suppC_F.tex | `Office--Home primary & 35 & 0 & 11 & 24 & 0 & .0000` | 1.8.0 | 0/11/24; false A 0; 0.0000 | same | same | 10/0/25; false A 0; 0.0000 | 10/0/26; false A 0; 0.0000 | does not hold: 10 of 35 and 16 of 54 cells adapted, none false |
| S8 | supp/suppC_F.tex | `Office--Home stream-seed repl. & 54 & 1 & 14 & 39 & 0 & .0000` | 1.8.0 | 1/14/39; false A 0; 0.0000 | same | same | 16/0/38; false A 0; 0.0000 | 16/0/38; false A 0; 0.0000 | does not hold: 10 of 35 and 16 of 54 cells adapted, none false |
| S9 | supp/suppC_F.tex | `\rev{Office--Home, 14 candidates} & \rev{490} & \rev{67} & \rev{58} & \rev{365} & \rev{1} & \rev{.0020}` | 1.8.0 | 490; 67/58/365; 1; 0.0020 | same | 490; 65/58/367; 1; 0.0020 | 490; 76/46/368; 0; 0.0000 | 504; 83/48/373; 0; 0.0000 | holds, new value |
| S10 | supp/suppC_F.tex | `Primary Office-Home and RxRx1 have zero adapt exposure, while the 54-cell Office-Home stream-seed replication has one adapt decision` | 1.8.0 | 0; 1 | same | same | 10; 16 | 10; 16 | does not hold: 10 of 35 and 16 of 54 cells adapted, none false |
| S11 | supp/suppC_F.tex | `Scoring all 14 recorded Office-Home candidates gives 67 \ADAPT{} decisions, one of them on a cell with zero benefit` | 1.8.0 | 67; 1 | same | 65; 1 | 76; 0 | 83; 0 | does not hold as written: 0 non-beneficial updates in 76; the comparison itself holds |
| S12 | supp/suppC_F.tex | `79.0\% on Office-Home domains` | 1.8.0 | 79.0 | same | 80.6 | 79.8 | 79.4 | holds, new value |
| S13 | supp/suppL_S.tex | `Office-Home primary & \leavevmode\rev{9 domain-by-composition groups (35 cells)} & 35 & $+0.0310$ \rev{[$-$0.0125, 0.0777]} & 0.0000 [0.0000, 0.0000]` | 1.8.0 | +0.0310 [-0.0125, +0.0777]; +0.0000 [+0.0000, +0.0000] | same | same | -0.0176 [-0.0247, -0.0115]; +0.0087 [+0.0034, +0.0153] | -0.0184 [-0.0251, -0.0124]; +0.0084 [+0.0034, +0.0140] | does not hold: against always-adapt the sign reverses; both intervals exclude zero |
| S14 | supp/suppL_S.tex | `For Office-Home against always-adapt, resampling the 35 cells gives [0.0032, 0.0612].` | 1.8.0 | [0.0032, 0.0612] | [0.0033, 0.0619] | same | [-0.0236, -0.0121] | [-0.0245, -0.0127] | does not hold: sign reversed, same answer as over groups now |
| R1 | supp/suppR.tex | `with an Office-Home domain held out, seed 0 of the refits gives 11 wrong decisions among 88 commitments and 80.0\% inclusion, against 9 among 87 and 7` | 1.8.0 and 1.9.0 | 11 in 88, 80.0; table 9 in 87, 79.0 | same | 11 in 88, 80.0; table 0 in 69, 80.6 | 10 in 102, 79.6; table 5 in 92, 79.8 | 10 in 105, 79.2; table 5 in 95, 79.4 | holds, new value |
| R2 conservative | supp/tab_e10a.tex | `conservative & 35` | 1.8.0 | 35 & 2/29 & 0/12/23 & 0 & 1 & 62.9 & 0.03 & 1.78 & 0.03 & 0.03 | same | 35 & 2/29 & 0/12/23 & 0 & 1 & 65.7 & 0.03 & 1.78 & 0.03 & 0.03 | 35 & 2/29 & 0/11/24 & 0 & 0 & 74.3 & 0.03 & 1.78 & 0.03 & 0.03 | 36 & 2/30 & 0/12/24 & 0 & 0 & 75.0 & 0.03 & 1.82 & 0.03 & 0.03 | row of Table S44, new values |
| R2 eata_episodic_aggressive | supp/tab_e10a.tex | `eata episodic aggressive & 35` | 1.8.0 | 35 & 30/3 & 5/0/30 & 1 & 0 & 91.4 & 1.71 & 0.07 & 1.88 & 0.07 | same | 35 & 30/3 & 4/0/31 & 1 & 0 & 88.6 & 1.74 & 0.07 & 1.88 & 0.07 | 35 & 31/3 & 3/0/32 & 0 & 0 & 94.3 & 1.76 & 0.05 & 1.91 & 0.05 | 36 & 32/3 & 3/0/33 & 0 & 0 & 94.4 & 1.84 & 0.05 & 1.99 & 0.05 | row of Table S44, new values |
| R2 eata_episodic_mild | supp/tab_e10a.tex | `eata episodic mild & 35` | 1.8.0 | 35 & 32/3 & 1/0/34 & 0 & 0 & 94.3 & 1.91 & 0.07 & 1.93 & 0.07 | same | 35 & 32/3 & 3/0/32 & 0 & 0 & 88.6 & 1.86 & 0.07 & 1.93 & 0.07 | 35 & 32/3 & 6/0/29 & 0 & 0 & 88.6 & 1.53 & 0.07 & 1.93 & 0.07 | 36 & 33/3 & 7/0/29 & 0 & 0 & 88.9 & 1.49 & 0.06 & 2.02 & 0.06 | row of Table S44, new values |
| R2 eata_online_aggressive | supp/tab_e10a.tex | `eata online aggressive & 35` | 1.8.0 | 35 & 35/0 & 14/0/21 & 0 & 0 & 91.4 & 1.14 & 0.00 & 2.52 & 0.00 | same | 35 & 35/0 & 12/0/23 & 0 & 0 & 94.3 & 1.40 & 0.00 & 2.52 & 0.00 | 35 & 35/0 & 17/0/18 & 0 & 0 & 88.6 & 1.10 & 0.00 & 2.54 & 0.00 | 36 & 36/0 & 18/0/18 & 0 & 0 & 88.9 & 1.07 & 0.00 & 2.61 & 0.00 | row of Table S44, new values |
| R2 eata_online_mild | supp/tab_e10a.tex | `eata online mild & 35` | 1.8.0 | 35 & 35/0 & 15/0/20 & 0 & 0 & 88.6 & 1.21 & 0.00 & 2.64 & 0.00 | same | 35 & 35/0 & 14/0/21 & 0 & 0 & 91.4 & 1.34 & 0.00 & 2.64 & 0.00 | 35 & 35/0 & 10/0/25 & 0 & 0 & 91.4 & 1.84 & 0.00 & 2.66 & 0.00 | 36 & 36/0 & 11/0/25 & 0 & 0 & 91.7 & 1.78 & 0.00 & 2.71 & 0.00 | row of Table S44, new values |
| R2 labelshift | supp/tab_e10a.tex | `labelshift & 35` | 1.8.0 | 35 & 0/35 & 0/35/0 & 0 & 0 & 91.4 & 0.00 & 49.58 & 0.00 & 0.00 | same | same | 35 & 0/35 & 0/35/0 & 0 & 0 & 91.4 & 0.00 & 49.58 & 0.00 & 0.00 | 36 & 0/36 & 0/36/0 & 0 & 0 & 91.7 & 0.00 & 48.99 & 0.00 & 0.00 | row of Table S44, new values |
| R2 sar_episodic_aggressive | supp/tab_e10a.tex | `sar episodic aggressive & 35` | 1.8.0 | 35 & 28/4 & 2/0/33 & 0 & 0 & 94.3 & 1.68 & 0.15 & 1.89 & 0.15 | same | 35 & 28/4 & 3/0/32 & 0 & 0 & 94.3 & 1.63 & 0.15 & 1.89 & 0.15 | 35 & 29/4 & 2/0/33 & 0 & 0 & 97.1 & 1.64 & 0.08 & 1.75 & 0.08 | 36 & 30/4 & 2/0/34 & 0 & 0 & 97.2 & 1.75 & 0.07 & 1.86 & 0.07 | row of Table S44, new values |
| R2 sar_episodic_mild | supp/tab_e10a.tex | `sar episodic mild & 35` | 1.8.0 | 35 & 28/3 & 2/0/33 & 0 & 0 & 94.3 & 1.73 & 0.09 & 1.85 & 0.09 | same | 35 & 28/3 & 2/0/33 & 0 & 0 & 91.4 & 1.73 & 0.09 & 1.85 & 0.09 | 35 & 30/4 & 0/0/35 & 0 & 0 & 97.1 & 1.76 & 0.08 & 1.76 & 0.08 | 36 & 31/4 & 0/0/36 & 0 & 0 & 97.2 & 1.87 & 0.07 & 1.87 & 0.07 | row of Table S44, new values |
| R2 sar_online_aggressive | supp/tab_e10a.tex | `sar online aggressive & 35` | 1.8.0 | 35 & 23/12 & 0/11/24 & 0 & 0 & 94.3 & 1.58 & 4.68 & 1.58 & 1.58 | same | same | 35 & 35/0 & 12/0/23 & 0 & 0 & 91.4 & 1.52 & 0.00 & 2.63 & 0.00 | 36 & 36/0 & 13/0/23 & 0 & 0 & 91.7 & 1.47 & 0.00 & 2.68 & 0.00 | row of Table S44; reverses: always-adapt 4.68 to 0.00, helpful on 35 of 35 cells |
| R2 sar_online_mild | supp/tab_e10a.tex | `sar online mild & 35` | 1.8.0 | 35 & 31/2 & 7/0/28 & 0 & 0 & 91.4 & 1.71 & 0.10 & 2.24 & 0.10 | same | same | 35 & 35/0 & 7/0/28 & 0 & 0 & 91.4 & 2.11 & 0.00 & 2.63 & 0.00 | 36 & 36/0 & 8/0/28 & 0 & 0 & 91.7 & 2.05 & 0.00 & 2.68 & 0.00 | row of Table S44; helpful on 35 of 35 cells (31 before) |
| R2 tent_episodic_aggressive | supp/tab_e10a.tex | `tent episodic aggressive & 35` | 1.8.0 | 35 & 28/4 & 3/0/32 & 0 & 0 & 97.1 & 1.90 & 0.07 & 2.10 & 0.07 | same | 35 & 28/4 & 2/0/33 & 0 & 0 & 97.1 & 1.93 & 0.07 & 2.10 & 0.07 | 35 & 28/3 & 2/0/33 & 0 & 0 & 91.4 & 1.95 & 0.05 & 2.11 & 0.05 | 36 & 29/3 & 2/0/34 & 0 & 0 & 91.7 & 2.03 & 0.05 & 2.19 & 0.05 | row of Table S44, new values |
| R2 tent_episodic_mild | supp/tab_e10a.tex | `tent episodic mild & 35` | 1.8.0 | 35 & 30/3 & 9/0/26 & 0 & 0 & 91.4 & 1.08 & 0.07 & 1.95 & 0.07 | same | same | 35 & 30/3 & 8/0/27 & 0 & 0 & 91.4 & 1.11 & 0.07 & 1.93 & 0.07 | 36 & 31/3 & 9/0/27 & 0 & 0 & 91.7 & 1.08 & 0.06 & 2.03 & 0.06 | row of Table S44, new values |
| R2 tent_online_aggressive | supp/tab_e10a.tex | `tent online aggressive & 35` | 1.8.0 | 35 & 13/19 & 0/0/35 & 0 & 0 & 94.3 & 0.96 & 1.00 & 0.96 & 1.00 | same | 35 & 13/19 & 0/0/35 & 0 & 0 & 91.4 & 0.96 & 1.00 & 0.96 & 1.00 | 35 & 16/18 & 0/0/35 & 0 & 0 & 94.3 & 0.95 & 0.95 & 0.95 & 0.95 | 36 & 17/18 & 0/0/36 & 0 & 0 & 94.4 & 1.03 & 0.92 & 1.03 & 0.92 | row of Table S44, new values |
| R2 tent_online_mild | supp/tab_e10a.tex | `tent online mild & 35` | 1.8.0 | 35 & 35/0 & 9/0/26 & 0 & 0 & 94.3 & 1.51 & 0.00 & 2.46 & 0.00 | same | same | 35 & 35/0 & 9/0/26 & 0 & 0 & 94.3 & 1.54 & 0.00 & 2.43 & 0.00 | 36 & 36/0 & 10/0/26 & 0 & 0 & 94.4 & 1.50 & 0.00 & 2.50 & 0.00 | row of Table S44, new values |
| R2 pooled | supp/tab_e10a.tex | `All 14 candidates & 490` | 1.8.0 | 490 & 350/117 & 67/58/365 & 1 & 1 & 90.8 & 1.30 & 4.12 & 1.72 & 0.23 | same | 490 & 350/117 & 65/58/367 & 1 & 1 & 90.4 & 1.32 & 4.12 & 1.72 & 0.23 | 490 & 373/102 & 76/46/368 & 0 & 0 & 91.2 & 1.34 & 3.76 & 1.80 & 0.10 | 504 & 385/104 & 83/48/373 & 0 & 0 & 91.5 & 1.36 & 3.72 & 1.87 & 0.10 | holds, new value |
| R3 | supp/tab_e10b.tex | `Office-Home, held-out domain (14 candidates) & 490` | 1.8.0 | 490 & 350/117 & 27/60/403 & 2 & 7 & 79.0 & 1.62 & 4.12 & 1.72 & 0.25 | same | 490 & 350/117 & 20/49/421 & 0 & 0 & 80.6 & 1.65 & 4.12 & 1.72 & 0.25 | 490 & 373/102 & 54/38/398 & 5 & 0 & 79.8 & 1.62 & 3.76 & 1.80 & 0.10 | 504 & 385/104 & 56/39/409 & 5 & 0 & 79.4 & 1.67 & 3.72 & 1.87 & 0.10 | holds, new value |
| R4 | supp/suppR.tex | `Over 490 test cells it issued 67 \ADAPT, 58 \FREEZE{} and 365 \ABSTAIN{} decisions. One \ADAPT{} fell on a cell with exactly zero benefit and one \FRE` | 1.8.0 | 67/58/365; 1; 1 | same | 65/58/367; 1; 1 | 76/46/368; 0; 0 | 83/48/373; 0; 0 | does not hold: no wrong decision in either direction now |
| R5 | supp/suppR.tex | `Over the 100 refits there were 41--74 \ADAPT{} and 55--63 \FREEZE{} decisions, 0--5 wrong decisions (median 1) and 89.6--93.7\% inclusion` | 1.9.0 | 41--74; 55--63; 0--5 (median 1); 89.6--93.7 | same | same | 54--87; 44--51; 0--4 (median 0.5); 90.0--93.5 | 58--93; 46--53; 0--4 (median 0.5); 90.3--93.7 | holds, new value |
| R5b | supp/suppR.tex | `no accepted update reduced accuracy in any of them` | 1.9.0 | 100 of 100 seeds | same | same | 100 of 100 seeds | 100 of 100 seeds | holds |
| R6 | supp/suppR.tex | `KGA abstained on 74\% of cells (73--80\% over the refits)` | 1.8.0 and 1.9.0 | 74; 73--80 | same | 75; 73--80 | 75; 72--80 | 74; 72--79 | holds, new value |
| R7 | supp/suppR.tex | `Its pooled regret (1.30 percentage points; 1.24--1.44 over the refits) is below always-freeze (1.72)` | 1.8.0 and 1.9.0 | 1.30; 1.24--1.44; 1.72 | same | 1.32; 1.24--1.44; 1.72 | 1.34; 1.24--1.48; 1.80 | 1.36; 1.27--1.51; 1.87 | holds, new value |
| R8 | supp/suppR.tex | `without that candidate always-adapt has regret 0.62 and KGA 1.40` | 1.8.0 | 4.12; 0.62; 1.40 | same | 4.12; 0.62; 1.42 | 3.76; 0.24; 1.45 | 3.72; 0.24; 1.46 | holds, new value |
| R9 | supp/suppR.tex | `it accepts 60 non-beneficial updates (mean harm 0.94 points per such update, 0.115 points averaged over all 490 cells) and freezes 25 helpful cells` | 1.8.0 | 60; 0.94; 0.115; 25 | same | same | 49; 0.96; 0.096; 2 | 49; 0.96; 0.093; 2 | holds, new value |
| R10 | supp/suppR.tex | `In this run KGA accepted one non-beneficial update and froze one helpful cell, but it left 284 of the 350 helpful cells without the update` | 1.8.0 | 1; 1; 284 of 350 | same | 1; 1; 286 of 350 | 0; 0; 297 of 373 | 0; 0; 302 of 385 | does not hold as written: 0 non-beneficial updates in 76; the comparison itself holds |
| R11 | supp/suppR.tex | `only when harm is weighted more than 10.3 times forgone benefit (16.5 with the domain held out)` | 1.8.0 | 10.3; 16.5 | same | 10.5; 16.4 | 14.0; 17.5 | 14.5; 18.6 | holds, new value |
| R12 | supp/suppR.tex | `On Office-Home, inclusion falls to 79.0\% (78.6--82.2\% over the refits described above) and is below the validation-to-test value for every seed` | 1.8.0 and 1.9.0 | 79.0; 78.6--82.2; 100 | same | 80.6; 78.6--82.2; 100 | 79.8; 79.4--82.9; 100 | 79.4; 78.6--82.1; 100 | holds |
| R13 | supp/suppR.tex | `label-shift candidate, whose inclusion falls from 91.4\% to 20.0\% while all of its cells are still correctly frozen` | 1.8.0 | 91.4; 20.0; 35; share of the drop 43% | same | 91.4; 20.0; 35; share of the drop 52% | 91.4; 20.0; 35; share of the drop 45% | 91.7; 19.4; 36; share of the drop 41% | holds (45% of the drop) |
| R14 | supp/suppR.tex | `it is 9 in the tabulated run, but ranges from 0 to 12 over the refits (median 5, against a median of 1 and a range of 0--5 for validation to test), an` | 1.8.0 and 1.9.0 | 9; 0--12 (5); 1; 0--5; 89 | same | 0; 0--12 (5); 1; 0--5; 89 | 5; 1--10 (6); 0.5; 0--4; 99 | 5; 1--10 (6); 0.5; 0--4; 99 | holds, worse over the seeds: 5 wrong in the tabulated run, median 6, rises at 99 of 100 seeds; the maximum is 10 instead of 12 |
| R15 | supp/suppR.tex | `The median number of \ADAPT{} decisions falls from 56.5 to 30.5` | 1.9.0 | 56.5; 30.5 | same | same | 71; 45 | 77; 46 | holds, new value |
| R16 | supp/suppR.tex | `at least one accepted update reduced accuracy in the tabulated run and for 57 of the 100 seeds` | 1.8.0 and 1.9.0 | yes; 57 | same | no; 57 | yes; 99 | yes; 99 | holds, worse: 99 of 100 seeds instead of 57 |
| R17 | supp/suppR.tex | `KGA accepted no harmful update on Office-Home, at low exposure and without a regret advantage over a per-candidate fixed policy` | 1.8.0 | harm 0; 1.30 against 0.23 | same | harm 0; 1.32 against 0.23 | harm 0; 1.34 against 0.10 | harm 0; 1.36 against 0.10 | holds for calibration on the same domains; with the domain held out false adaptations appear |
| N1 val_to_test adapt | supp/tab_n13.tex | `Always adapt & 4.118 & 490/0/0 & 140 & $+2.819$` | 1.9.0 | 4.118 490/0/0 140 | same | same | 3.765 490/0/0 117 | 3.722 504/0/0 119 | row of Table S60, new values; same sign and same reading |
| N1 val_to_test freeze | supp/tab_n13.tex | `Always freeze & 1.716 & 0/490/0 & 0 & $+0.417$` | 1.9.0 | 1.716 0/490/0 0 | same | same | 1.804 0/490/0 0 | 1.871 0/504/0 0 | row of Table S60, new values; same sign and same reading |
| N1 val_to_test fixed | supp/tab_n13.tex | `Fixed policy per candidate & 0.230 & 385/105/0 & 60` | 1.9.0 | 0.230 385/105/0 60 | same | same | 0.098 420/70/0 49 | 0.095 432/72/0 49 | row of Table S60, new values; same sign and same reading |
| N1 val_to_test point | supp/tab_n13.tex | `Point rule & 0.138 (0.120--0.182) & 393/97/0 & 54 (44--54)` | 1.9.0 | 0.138 393/97/0 54 range 0.120--0.182, 44--54 | same | same | 0.126 400/90/0 41 range 0.101--0.152, 34--44 | 0.123 412/92/0 41 range 0.098--0.148, 34--44 | row of Table S60, new values; same sign and same reading |
| N1 val_to_test kga | supp/tab_n13.tex | `KGA & 1.299 (1.241--1.443) & 66/58/366 & 0 (0--1)` | 1.9.0 | 1.299 66/58/366 0 range 1.241--1.443, 0--1 | same | same | 1.339 78/46/366 0 range 1.244--1.483, 0--1 | 1.361 84/48/372 0 range 1.269--1.511, 0--1 | row of Table S60, new values; same sign and same reading |
| N1 heldout_domain adapt | supp/tab_n13.tex | `Always adapt & 4.118 & 490/0/0 & 140 & $+2.492$` | 1.9.0 | 4.118 490/0/0 140 | same | same | 3.765 490/0/0 117 | 3.722 504/0/0 119 | row of Table S60, new values; same sign and same reading |
| N1 heldout_domain freeze | supp/tab_n13.tex | `Always freeze & 1.716 & 0/490/0 & 0 & $+0.090$` | 1.9.0 | 1.716 0/490/0 0 | same | same | 1.804 0/490/0 0 | 1.871 0/504/0 0 | row of Table S60, new values; same sign and same reading |
| N1 heldout_domain fixed | supp/tab_n13.tex | `Fixed policy per candidate & 0.246 & 374/116/0 & 54` | 1.9.0 | 0.246 374/116/0 54 | same | same | 0.098 420/70/0 49 | 0.095 432/72/0 49 | row of Table S60, new values; same sign and same reading |
| N1 heldout_domain point | supp/tab_n13.tex | `Point rule & 0.221 (0.181--0.334) & 388/102/0 & 58 (52--68)` | 1.9.0 | 0.221 388/102/0 58 range 0.181--0.334, 52--68 | same | same | 0.112 420/70/0 53 range 0.102--0.231, 48--62 | 0.109 432/72/0 53 range 0.099--0.240, 48--63 | row of Table S60, new values; same sign and same reading |
| N1 heldout_domain kga | supp/tab_n13.tex | `KGA & 1.626 (1.545--1.673) & 26/62/402 & 2 (0--7)` | 1.9.0 | 1.626 26/62/402 2 range 1.545--1.673, 0--7 | same | same | 1.637 58/44/388 9 range 1.598--1.727, 0--10 | 1.689 60/45/399 9 range 1.661--1.796, 0--10 | row of Table S60, new values; same sign and same reading |
| N1g val_to_test adapt | supp/tab_n13.tex | `[$+2.119$, $+3.480$]` | 1.9.0 | +2.819 cells [+2.119, +3.480] cand [-1.316, +10.325] | same | same | +2.425 cells [+1.642, +3.116] cand [-1.564, +9.884] | +2.360 cells [+1.562, +3.086] cand [-1.589, +9.735] | row of Table S60, new values; same sign and same reading |
| N1g val_to_test freeze | supp/tab_n13.tex | `[$+0.189$, $+0.681$]` | 1.9.0 | +0.417 cells [+0.189, +0.681] cand [+0.164, +0.703] | same | same | +0.465 cells [+0.241, +0.717] cand [+0.210, +0.744] | +0.510 cells [+0.258, +0.797] cand [+0.230, +0.810] | row of Table S60; same sign, larger gap |
| N1g val_to_test fixed | supp/tab_n13.tex | `[$-1.439$, $-0.739$]` | 1.9.0 | -1.069 cells [-1.439, -0.739] cand [-1.431, -0.673] | same | same | -1.241 cells [-1.687, -0.843] cand [-1.592, -0.849] | -1.266 cells [-1.710, -0.857] cand [-1.621, -0.867] | row of Table S60, new values; same sign and same reading |
| N1g val_to_test point, sign turned | supp/tab_n13.tex | `[$-1.535$, $-0.822$]` | 1.9.0 | +1.161 cells [+0.822, +1.535] cand [+0.797, +1.483] | same | same | +1.213 cells [+0.817, +1.666] cand [+0.827, +1.560] | +1.239 cells [+0.830, +1.690] cand [+0.849, +1.589] | row of Table S60, new values; same sign and same reading |
| N1g heldout_domain adapt | supp/tab_n13.tex | `[$+1.561$, $+3.352$]` | 1.9.0 | +2.492 cells [+1.561, +3.352] cand [-1.722, +10.061] | same | same | +2.128 cells [+1.147, +2.999] cand [-1.931, +9.666] | +2.033 cells [+1.009, +2.950] cand [-1.992, +9.494] | row of Table S60, new values; same sign and same reading |
| N1g heldout_domain freeze | supp/tab_n13.tex | `[$+0.044$, $+0.139$]` | 1.9.0 | +0.090 cells [+0.044, +0.139] cand [+0.009, +0.195] | same | same | +0.167 cells [+0.088, +0.249] cand [+0.051, +0.306] | +0.182 cells [+0.103, +0.264] cand [+0.056, +0.335] | row of Table S60; same sign, larger gap |
| N1g heldout_domain fixed | supp/tab_n13.tex | `[$-1.870$, $-0.942$]` | 1.9.0 | -1.380 cells [-1.870, -0.942] cand [-1.833, -0.870] | same | same | -1.538 cells [-2.141, -1.017] cand [-1.947, -1.068] | -1.593 cells [-2.218, -1.036] cand [-2.005, -1.116] | row of Table S60, new values; same sign and same reading |
| N1g heldout_domain point, sign turned | supp/tab_n13.tex | `[$-1.908$, $-0.958$]` | 1.9.0 | +1.404 cells [+0.958, +1.908] cand [+0.916, +1.820] | same | same | +1.524 cells [+1.007, +2.122] cand [+1.042, +1.943] | +1.580 cells [+1.021, +2.202] cand [+1.091, +2.001] | row of Table S60, new values; same sign and same reading |
| N2 | supp/suppN2.tex | `the point rule made 54 non-beneficial updates in 393` | 1.9.0 | 54 in 393 | same | same | 41 in 400 | 41 in 412 | holds, new value |
| N3 | supp/suppN2.tex | `without it always-adapt has the lower regret (0.62 against 1.40)` | 1.9.0 | 0.62; 1.40 | same | same | 0.24; 1.44 | 0.24; 1.47 | holds, new value |
| N4 | supp/suppN2.tex | `pooled over the 12 gradient-based candidates KGA's regret is also the higher one, although not for each of them` | 1.8.0 and 1.9.0 | KGA above always-adapt; exceptions sar_online_aggressive, tent_online_aggressive | same | same | KGA above always-adapt; exceptions none | KGA above always-adapt; exceptions none | holds more strongly: KGA is below always-adapt for none of the 12 candidates |
| N5 | supp/suppN2.tex | `the advantage over always-freeze shrinks to 0.09 points, with a candidate interval that excludes zero at 59 of 100 regressor seeds` | 1.9.0 | 0.09; 59 | same | same | 0.17; 100 | 0.18; 100 | changes: 0.17 points; the candidate interval excludes zero at all 100 seeds |
| N5b | supp/suppN2.tex | `a $t$ interval over candidates that includes it at seed 0` | 1.9.0 | (values not printed) | boot [+0.009, +0.195], t [-0.017, +0.197] | same | boot [+0.051, +0.306], t [+0.018, +0.316] | boot [+0.056, +0.335], t [+0.019, +0.346] | does not hold: the t interval over candidates excludes zero |
| N6 | supp/suppN2.tex | `random picks at its exposure average 4.3 and about 4\% of draws have at most 1; the corresponding share is 0.4--15.5\% over the regressor seeds of the` | 1.8.0 and 1.9.0 | 4.3; 4%; 0.4--15.5 | 4.3; 4%; 0.4--15.4 | 4.3; 5%; 0.4--15.4 | 2.7; 4%; 0.5--12.4 | 2.9; 4%; 0.5--11.3 | holds, new value (none in 76 against 2.7 on average; about 4%) |
| N7 | supp/suppN2.tex | `with the domain held out KGA made 2 in 27 against an average of 1.1` | 1.8.0 | 2 in 27; 1.1 | same | 0 in 20; 0.7 | 5 in 54; 3.1 | 5 in 56; 3.1 | does not hold: 5 in 54 against 3.1, KGA is worse than random picks |
| N8 | supp/suppN2.tex | `a single threshold on confidence drop or entropy drop, tuned on validation cells, had about the same regret as the point rule with its 18 features` | 1.9.0 | 0.133; 0.139; 0.138 | same | same | 0.111; 0.100; 0.126 | 0.108; 0.097; 0.123 | holds |
| N9 | supp/suppN2.tex | `with the domain held out the confidence-drop threshold was lower (0.18 against 0.22 points)` | 1.9.0 | 0.18; 0.22 | same | same | 0.11; 0.11 | 0.10; 0.11 | does not hold: 0.11 against 0.11 |
| N10 | supp/suppN2.tex | `KGA equalled always-freeze on 35 cells and differed from it by one decision on 54, whereas the point rule was below both fixed policies on both` | 1.8.0 | 35 cells KGA 1.582 point 0.253 adapt 4.681 freeze 1.582; 54 cells KGA 2.151 point 0.036 adapt 4.580 freeze 2.172 | same | same | 35 cells KGA 1.758 point 0.022 adapt 0.000 freeze 2.626; 54 cells KGA 1.838 point 0.292 adapt 0.093 freeze 3.212 | 35 cells KGA 1.838 point 0.021 adapt 0.000 freeze 2.682; 54 cells KGA 1.838 point 0.292 adapt 0.093 freeze 3.212 | row of Table S60, new values; same sign and same reading |
| N11 | supp/suppN2.tex | `the point rule's gap to always-freeze on the 35 cells is 0.46 points with an interval of $-0.27$ to $1.26$ over nine domain-by-composition groups` | 1.9.0 | 0.46 [-0.27, 1.26] | same | same | 2.63 [1.79, 3.52] | 2.68 [1.82, 3.57] | row of Table S60, new values; same sign and same reading |
| N12 | supp/suppN2.tex | `Of the 1,102 Office-Home records, 176 are identical across two candidates` | no fit | 1102; 176 | same | same | 1102; 176 | 1116; 176 | row of Table S60, new values; same sign and same reading |
| N13 | supp/suppN2.tex | `On Office-Home, validation to test, both exclude zero over cells and over candidates for the gap to always-freeze (in favour of KGA) and to the fixed ` | 1.9.0 | (values not printed) | freeze domain: boot [+0.189, +0.681], t [+0.147, +0.781]; freeze candidate: boot [+0.164, +0.703], t [+0.104, +0.730]; freeze domain: boot [+0.000, +1.109], t [-1.033, +1.905]; fixed domain: boot [-1.439, -0.739], t [-1.514, -0.707]; fixed candidate: boot [-1.431, -0.673], t [-1.507, -0.632]; fixed domain: boot [-1.472, -0.618], t [-2.137, -0.004] | same | freeze domain: boot [+0.241, +0.717], t [+0.210, +0.792]; freeze candidate: boot [+0.210, +0.744], t [+0.153, +0.776]; freeze domain: boot [+0.000, +1.124], t [-0.954, +1.920]; fixed domain: boot [-1.687, -0.843], t [-1.800, -0.797]; fixed candidate: boot [-1.592, -0.849], t [-1.669, -0.813]; fixed domain: boot [-1.573, -0.774], t [-2.284, -0.206] | freeze domain: boot [+0.258, +0.797], t [+0.209, +0.811]; freeze candidate: boot [+0.230, +0.810], t [+0.171, +0.849]; freeze domain: boot [+0.000, +1.204], t [-1.038, +2.057]; fixed domain: boot [-1.710, -0.857], t [-1.737, -0.795]; fixed candidate: boot [-1.621, -0.867], t [-1.697, -0.836]; fixed domain: boot [-1.573, -0.774], t [-2.336, -0.196] | row of Table S60, new values; same sign and same reading |
| N14 | supp/suppN2.tex | `The gap to always-adapt (4.12) excludes zero over cells but not over candidates, under both kinds of interval` | 1.9.0 | (values not printed) | boot [+2.119, +3.480], t [+1.955, +3.530]; boot [-1.316, +10.325], t [-4.999, +10.637] | same | boot [+1.642, +3.116], t [+1.432, +3.214]; boot [-1.564, +9.884], t [-5.432, +10.283] | boot [+1.562, +3.086], t [+1.506, +3.214]; boot [-1.589, +9.735], t [-5.410, +10.131] | row of Table S60, new values; same sign and same reading |
| T1 | supp/suppT.tex | `(0.889 against 1.299 and 1.716 points from validation to test; 1.201 against 1.635 and 1.716 with the scored domain held out)` | 1.9.0 | 0.889; 1.299; 1.716; 1.201; 1.635; 1.716 | same | same | 0.721; 1.339; 1.804; 1.119; 1.671; 1.804 | 0.719; 1.361; 1.871; 1.158; 1.722; 1.871 | holds, new value |
| T2 | supp/suppT.tex | `it adapted on 152 cells with 7 non-beneficial updates, where KGA adapted on 66 with none and the point rule on 393 with 54` | 1.9.0 | 152/7; 66/0; 393/54 | same | same | 185/5; 78/0; 400/41 | 195/5; 84/0; 412/41 | holds, new value |
| T3 | supp/suppT.tex | `A margin tuned on validation cells was lower in all four combinations of design and weight, with only one of the two intervals excluding zero in each` | 1.9.0 | tuned minus gate: -0.370 cells18 only; -0.438 cells18 only; -0.386 cells18 only; -0.523 cand only | same | same | tuned minus gate: -0.396 both exclude zero; -0.650 both exclude zero; -0.636 both exclude zero; -0.624 both exclude zero | tuned minus gate: -0.403 both exclude zero; -0.664 both exclude zero; -0.672 both exclude zero; -0.678 both exclude zero | holds more strongly: both intervals exclude zero in all four combinations |
| T4 | supp/suppT.tex | `a fixed policy chosen per candidate at the same weight (0.400 points) and a margin tuned only on validation cells that the predictor was not fitted on` | 1.9.0 | 0.400 both exclude zero; 0.480 both exclude zero | same | same | 0.211 both exclude zero; 0.414 both exclude zero | 0.213 both exclude zero; 0.402 both exclude zero | holds, new value |
| T5 | supp/suppT.tex | `No difference from the point rule is established at either weight; at weight 5 the point rule had the lower loss in both designs` | 1.9.0 | point minus gate: -0.330 neither; +0.968 neither; -0.549 cells18 only; +0.551 neither | same | same | point minus gate: -0.256 neither; +0.549 neither; -0.633 cells18 only; +0.158 neither | point minus gate: -0.266 neither; +0.484 neither; -0.686 cells18 only; +0.056 neither | holds |
| T6 | supp/suppT.tex | `(1.169 against 1.299) and depends on the regressor seed: both intervals exclude zero at 88 of 100 seeds, and KGA had the lower loss at 7` | 1.9.0 | 1.169; 1.299; both exclude zero; 88; 7 | same | same | 1.188; 1.339; both exclude zero; 100; 0 | 1.205; 1.361; both exclude zero; 100; 0 | holds, new value |
| T7 | supp/suppT.tex | `the gate's loss at weight 20 was higher than KGA's (1.714 against 1.670), and no difference is established` | 1.9.0 | 1.714; 1.670; neither | same | same | 1.729; 1.801; neither | 1.779; 1.848; neither | order reverses (1.729 against 1.801), still not established |

Statements without a number that hold: abstract (coverage below nominal for held-out domains; KGA mostly kept the frozen model), introduction finding (iii), conclusion (regret below always-freeze and above the fixed policy).

Not recomputed: the 15-cell five-checkpoint audit (Table S14, second row, and two paragraphs of Section S2.4). No PyTorch version is recorded for it. It is removed from the paper (packet entries O48 to O53).

## How to repeat

    python3.11 prepare.py; ./run_all.sh; python3.11 parity.py; ~/.pyenv/versions/3.12.7/bin/python -B refit_sk18.py; ./run_s6_sk18.sh; python3.11 replication_cells.py; python3.11 compare.py; python3.11 make_holds.py; python3.11 make_new_tables.py; python3.11 write_report.py

The first version of this comparison, with 1.9.0 for every new value, is kept in `superseded_all_sk19/`.
