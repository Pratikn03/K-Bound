# Findings, part 1: frontier commitments and the budget from past deployments

Both analyses are retrospective and descriptive. They were added in revision, after the primary results were known.
Run from the repository root with `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2`. Values below are from macOS/arm64 with
numpy 2.3.5, scipy 1.17.1 and scikit-learn 1.9.0. Each script was run twice and wrote byte-identical JSON.

## S1. What the accuracy-scale frontier rule commits on (CIFAR-10-C)

    python3.11 experiments/kbound/revision_r5_paper_support/s1_frontier_commit_audit.py

Output: `results/s1_frontier_commit_audit.json`.

**Design.** 2,160 cells per candidate. The rule of `revision_r1/e11_frontier_real_grid.py` is re-implemented, because
that script writes its result file when imported. The margin M is a difference of accuracies predicted from mean
confidence by an isotonic map fitted on labeled cells of the other five corruption types. The budget beta is declared
from those same five types. The residual is B - M. On an ADAPT cell a residual above beta favours ADAPT, and one below
-beta is adverse. Cells are dependent, so counts are descriptive.

| Candidate | ADAPT / FREEZE / ABSTAIN | Wrong | Commitments over budget | Favourable | Adverse | All cells within budget | ADAPT at severity 1 / 5 |
|---|---|---|---|---|---|---|---|
| Tent | 485 / 0 / 1675 | 0 | 77 of 485 (15.9%) | 50 | 27 | 96.4% | 0 / 485 |
| EATA | 542 / 0 / 1618 | 0 | 148 of 542 (27.3%) | 132 | 16 | 93.1% | 0 / 542 |
| SAR | 475 / 0 / 1685 | 0 | 34 of 475 (7.2%) | 34 | 0 | 97.1% | 0 / 475 |
| Total | 1502 / 0 / 4978 | 0 | 259 | 216 | 43 | | 0 / 1502 |

The absence of wrong decisions does not follow from the declared budget alone: it was exceeded on 7 to 27% of the
commitments, adversely on 43 cells, and those decisions were still right. Every commitment is at severity 5.

Regret in percentage points:

| Candidate | Frontier rule | KGA, held-out type (here) | same, stored e11 | KGA, primary design (here) | Always-adapt | Always-freeze | Adapt iff severity 5 |
|---|---|---|---|---|---|---|---|
| Tent | 6.114 | 0.196 | 0.200 | 0.180 | 0.798 | 12.394 | 0.477 |
| EATA | 5.837 | 0.165 | 0.159 | 0.160 | 0.328 | 13.134 | 0.552 |
| SAR | 7.466 | 0.186 | 0.183 | 0.168 | 0.034 | 14.047 | 0.809 |

The frontier rule has higher regret than always-adapt for all three candidates. KGA has lower regret than always-adapt
for Tent and EATA and higher for SAR. "Adapt iff severity 5" uses the severity label, which a deployed gate does not see.

**Severity structure of the primary panel** (KGA: published primary design, random cells held out, salt 0).

| Candidate | Severity | Cells | B <= 0 | B < 0 | Mean B | Share of harm | KGA ADAPT / FREEZE / ABSTAIN | KGA regret (pp) | Always-adapt regret (pp) |
|---|---|---|---|---|---|---|---|---|---|
| Tent | 1 | 1080 | 666 | 660 | -0.0064 | 94.2% | 127 / 319 / 634 | 0.269 | 1.502 |
| Tent | 5 | 1080 | 55 | 54 | 0.2383 | 5.8% | 967 / 14 / 99 | 0.092 | 0.093 |
| EATA | 1 | 1080 | 551 | 531 | 0.0045 | 98.3% | 176 / 119 / 785 | 0.262 | 0.644 |
| EATA | 5 | 1080 | 8 | 8 | 0.2516 | 1.7% | 1032 / 1 / 47 | 0.057 | 0.011 |
| SAR | 1 | 1080 | 224 | 207 | 0.0155 | 100.0% | 347 / 0 / 733 | 0.336 | 0.067 |
| SAR | 5 | 1080 | 0 | 0 | 0.2648 | 0.0% | 1080 / 0 / 0 | 0.000 | 0.000 |

Only severities 1 and 5 are in the panel. KGA's advantage over always-adapt for Tent and EATA comes from severity 1. At
severity 5 the two are level for Tent and always-adapt is better for EATA. For SAR always-adapt is better at severity 1
and equal at severity 5.

**Comparison with the verified numbers.** All verified frontier numbers agree: commitments, wrong decisions, 77 / 148 /
34 over budget, 27 / 16 / 0 adverse, severity 5 only, always-adapt 0.80 / 0.33 / 0.03, severity rule 0.477 / 0.552 /
0.809, harm at severity 1 94.2 / 98.3 / 100%. The frontier part also equals the stored e11 output (counts exactly).

**What does not match.** KGA counts and regret differ slightly from stored files:

| Candidate | Held-out type: ADAPT / FREEZE here | stored e11 | Primary design: ADAPT / FREEZE here | stored e1 | Regret here / stored e1 (pp) |
|---|---|---|---|---|---|
| Tent | 1085 / 331 | 1083 / 330 | 1094 / 333 | 1094 / 333 | 0.180 / 0.179 |
| EATA | 1212 / 117 | 1217 / 115 | 1208 / 120 | 1207 / 119 | 0.160 / 0.160 |
| SAR | 1407 / 0 | 1415 / 0 | 1427 / 0 | 1433 / 0 | 0.168 / 0.165 |

Cause: the gradient-boosting fit, not the design. The original e11 code, run here with its output redirected, gives
exactly the held-out-type counts in this table. The stored files come from Linux/x86-64 with numpy 2.4.4 and
scikit-learn 1.8.0. That environment was not available, so platform and library version were not separated. Changing only
the regressor seed (10 values, separate scratch check) moves regret by more than these gaps: for the primary design
0.176-0.186 (Tent), 0.160-0.170 (EATA) and 0.168-0.177 (SAR; the stored 0.165 is
just below this range). Those are seeds 0-9. **For the paper quote Table S55** (seeds 1-10): 0.166-0.177 for SAR. Those are seeds 0-9. **For the paper quote Table S55** (seeds 1-10): 0.166-0.177 for SAR. `revision_r1/README.md` says the e11 KGA counts moved by
one to three cells on macOS; here they moved by up to eight (SAR). For the paper, keep the stored totals. The
per-severity KGA columns are not stored elsewhere, and come from this run, so they add up to this run's totals, not the
published ones.

## S2. Coverage of a budget estimated from past labeled deployments (Table S50)

    python3.11 experiments/kbound/revision_r5_paper_support/s2_episode_budget_ranges.py

Output: `results/s2_episode_budget_ranges.json`.

**Design.** Everything is derived from the saved `episode_beta_results.json`. `episode_beta.py` was not rerun and nothing
was refitted. There is no resampling in this script, hence no seed.

- **Stored brackets.** All 28 are reproduced as exact binomial (Clopper-Pearson) 95% intervals on pooled hits. They treat
  dependent cells, and five scorings of each deployment set, as independent. They are not cluster-bootstrap intervals.
- **Level range.** Lowest and highest mean coverage over the held-out levels. A range, not a confidence interval.
- **Condition interval.** Unit resampled: the complete condition, with all its cells in the deployment set. The saved file
  has no per-cell hits, so the pooled coverage cannot be bootstrapped from it. Instead the saved condition-cluster
  intervals of the single splits (2,000 resamples each, made by `episode_beta.py`) are combined: averaged over the five
  splits; then by root sum of squares over levels when levels share no condition, or by plain sum when conditions recur
  (stream seed, adaptation method, random split). On CIFAR-10-C the original resampling treated the two repeats of a
  setting as separate units, so half-widths are multiplied by sqrt(2), the most that merging pairs can add. This is a
  conservative approximation. It holds fitted margins and budgets fixed and says nothing about new levels.
- **Level t interval.** Student t over level means; unit: the held-out level. With 2 to 6 chosen levels it is indicative
  only, and with two levels it is uninformative (0 to 100%).

Coverage in percent, nominal 90:

| Benchmark | Held out | Margin | Levels | Pooled | Stored (Clopper-Pearson) | Level range | Single-split range | Condition interval | Level t interval |
|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10-C | Nothing (random split) | ATC-style | 3 | 90.3 | 90.0-90.7 | 89.8-91.3 | 88.9-91.5 | 87.7-92.8 | 88.2-92.5 |
| CIFAR-10-C | Nothing (random split) | GBRT | 3 | 90.7 | 90.3-91.1 | 90.3-90.9 | 89.6-91.8 | 88.2-93.1 | 89.9-91.5 |
| CIFAR-10-C | Stream seed | ATC-style | 5 | 89.9 | 89.5-90.2 | 88.4-92.2 | 87.7-92.5 | 87.0-92.6 | 87.6-92.2 |
| CIFAR-10-C | Stream seed | GBRT | 5 | 89.7 | 89.4-90.1 | 87.5-91.6 | 86.7-92.1 | 86.7-92.6 | 87.3-92.2 |
| CIFAR-10-C | Class-balance protocol | ATC-style | 3 | 89.4 | 89.0-89.7 | 88.4-90.3 | 87.8-91.6 | 87.3-91.3 | 86.9-91.8 |
| CIFAR-10-C | Class-balance protocol | GBRT | 3 | 87.6 | 87.2-87.9 | 85.7-88.8 | 85.0-89.8 | 85.3-89.6 | 83.4-91.7 |
| CIFAR-10-C | Batch size | ATC-style | 3 | 89.8 | 89.4-90.1 | 86.6-92.5 | 85.4-93.0 | 87.8-91.6 | 82.4-97.2 |
| CIFAR-10-C | Batch size | GBRT | 3 | 88.2 | 87.9-88.6 | 82.4-92.0 | 81.4-93.1 | 86.1-90.1 | 75.4-100.0 |
| CIFAR-10-C | Adaptation method | ATC-style | 3 | 88.0 | 87.6-88.3 | 76.9-98.2 | 76.3-98.4 | 85.5-90.3 | 61.4-100.0 |
| CIFAR-10-C | Adaptation method | GBRT | 3 | 84.8 | 84.4-85.2 | 72.6-94.6 | 70.7-95.3 | 82.0-87.5 | 56.9-100.0 |
| CIFAR-10-C | Corruption type | ATC-style | 6 | 77.5 | 77.0-78.0 | 56.0-89.9 | 54.1-91.5 | 74.1-80.8 | 64.7-90.3 |
| CIFAR-10-C | Corruption type | GBRT | 6 | 61.3 | 60.8-61.8 | 37.9-93.7 | 33.3-95.5 | 56.3-66.3 | 38.7-83.9 |
| CIFAR-10-C | Adaptation strength | ATC-style | 2 | 81.9 | 81.5-82.3 | 68.4-95.4 | 67.9-96.4 | 79.8-84.0 | 0.0-100.0 |
| CIFAR-10-C | Adaptation strength | GBRT | 2 | 73.6 | 73.1-74.1 | 52.0-95.2 | 50.5-96.0 | 71.9-75.3 | 0.0-100.0 |
| CIFAR-10-C | Corruption severity | ATC-style | 2 | 31.6 | 31.1-32.1 | 8.7-54.5 | 8.1-63.6 | 28.6-34.7 | 0.0-100.0 |
| CIFAR-10-C | Corruption severity | GBRT | 2 | 48.8 | 48.2-49.3 | 10.0-87.5 | 7.5-91.1 | 46.2-51.5 | 0.0-100.0 |
| ImageNet-C | Nothing (random split) | ATC-style | 3 | 87.1 | 85.3-88.8 | 83.4-93.3 | 81.2-97.0 | 78.7-94.2 | 73.8-100.0 |
| ImageNet-C | Nothing (random split) | GBRT | 3 | 88.9 | 87.2-90.4 | 85.9-91.1 | 84.2-96.0 | 82.2-94.6 | 82.3-95.5 |
| ImageNet-C | Stream seed | ATC-style | 5 | 88.0 | 86.6-89.4 | 70.4-94.6 | 54.3-95.1 | 81.7-93.7 | 75.3-100.0 |
| ImageNet-C | Stream seed | GBRT | 5 | 88.8 | 87.3-90.1 | 71.6-95.8 | 58.0-97.5 | 82.7-94.3 | 76.6-100.0 |
| ImageNet-C | Class-balance protocol | ATC-style | 3 | 84.1 | 82.4-85.7 | 57.6-98.2 | 54.1-100.0 | 81.6-86.3 | 27.1-100.0 |
| ImageNet-C | Class-balance protocol | GBRT | 3 | 77.4 | 75.5-79.2 | 51.7-91.3 | 49.6-95.6 | 73.1-81.2 | 22.1-100.0 |
| ImageNet-C | Adaptation method | ATC-style | 3 | 72.9 | 70.9-74.9 | 35.9-97.9 | 11.9-99.3 | 63.6-81.4 | 0.0-100.0 |
| ImageNet-C | Adaptation method | GBRT | 3 | 71.4 | 69.3-73.3 | 30.1-99.6 | 23.7-100.0 | 62.6-79.3 | 0.0-100.0 |
| ImageNet-C | Corruption type | ATC-style | 3 | 90.3 | 88.9-91.5 | 88.9-91.4 | 85.2-93.3 | 85.4-94.1 | 87.1-93.4 |
| ImageNet-C | Corruption type | GBRT | 3 | 89.4 | 88.0-90.7 | 88.1-91.9 | 83.7-95.6 | 86.1-92.5 | 84.2-94.6 |
| ImageNet-C | Corruption severity | ATC-style | 3 | 87.5 | 85.9-88.9 | 76.9-96.9 | 75.6-100.0 | 83.4-91.1 | 62.5-100.0 |
| ImageNet-C | Corruption severity | GBRT | 3 | 61.1 | 58.9-63.2 | 30.7-79.6 | 6.7-82.2 | 55.4-67.1 | 0.0-100.0 |

**Reading.** The level range is the best bracket for the table: it needs no approximation and shows the variation that
matters. On ImageNet-C the random-split control (87.1% and 88.9%) is compatible with 90% once conditions are the unit;
the stored interval for 87.1% was not. "Stream seed" is the right name for the factor the supplement calls the fitting
seed.

**Comparison with the verified numbers.** All 28 pooled values and level ranges agree to the printed decimal. The
condition interval is a different construction from the verified one, which refitted the margins and resampled 216
(CIFAR-10-C) or 27 (ImageNet-C) conditions jointly. It is 1.0 to 2.3 times as wide (median 1.15). The two agree on whether 90%
lies inside for 26 of 28 rows. The exceptions are on CIFAR-10-C: batch size with GBRT (refitted 86.4-90.0; here
86.1-90.1) and adaptation method with the ATC-style margin (refitted 86.2-89.7; here 85.5-90.3). Do not claim
undercoverage for those two rows from this file alone. The refitted bootstrap is not archived in this folder; if the
paper quotes its intervals, it needs its own script. 3 rows contain splits with coverage exactly 100%, whose saved
interval has zero width (6 splits, all ImageNet-C), which makes those condition intervals slightly too narrow.
