# Two added controls on existing records: design

Date: 28 December 2026. Written before any quantity of the two controls was computed. Not changed afterwards; later
remarks are added at the end as dated notes.

**Status.** Both controls are exploratory additions made in revision. They are reported whatever they show. Nothing is
tuned. They are not prospective: the gate's own results, the point rule, always adapt and always freeze were already known
for every panel below when this file was written. New here are the random sets, the best set of the same size, and the
tolerances t > 0.

## Panels and gates

B = accuracy of the adapted model minus accuracy of the frozen model. For every panel the existing gate is used, with its
prediction p and radius r for each cell; it adapts if p - r > 0. No other predictor or radius is fitted.

| Panel | Records | Gate | Cells per adapter |
|---|---|---|---|
| CIFAR-10-C, 6 types, source models M0 (original), M101, M102 | `replication_cifar10c_sources/colab_results/kbound_replication_results.zip` | the primary cross-fitted gate (`job_primary`, fold assignment 0) | 2,160 |
| CIFAR-10-C, 15 types | `rerun_cifar10c_15types/colab_results/new_panel/` | D2 of s7: scored type held out, usual radius. D1 (random cells held out) is computed too and given in RESULTS.md | 1,350 |
| ImageNet-R | `natural_imagenet_r/records/confirmatory.jsonl` | its primary gate D2 | 288 |

Adapters: Tent, EATA, SAR, always apart. The 15 panel-by-adapter combinations are the rows of both paper tables.

## Parity first

Before any control, each panel must reproduce the stored gate results: number of cells, ADAPT, FREEZE and ABSTAIN counts,
wrong ADAPT count, regret, included cells, and the point rule's ADAPT count where stored, wrong ADAPT count and regret. Counts must be equal and regrets
equal within 1e-9 percentage points. References: `replication_cifar10c_sources/results/analysis.json`,
`rerun_cifar10c_15types/colab_results/analysis/s7_unseen_type_designs.json`, `natural_imagenet_r/results/analysis.json`.
A panel (all three adapters) that fails is left out and named. The interpreter is python3.11 with the versions of the first
two analyses. The ImageNet-R analysis was made with python 3.12.13 and numpy 2.4.6; it is used only if it reproduces here.

## Measures

Accuracies are whole numbers of evaluation images (2,000; ImageNet-R 400), so all sums and ties are exact in images.
A set S of adapted cells out of n has

- wrong adaptations: cells of S with B <= 0;
- total harm: sum of -B over the cells of S with B < 0, in percentage points summed over cells;
- missed benefit: sum of B over the cells outside S with B > 0, in the same unit;
- regret: (total harm + missed benefit) / n, in percentage points per cell.

## Control A: random gate at the same adaptation rate

The gate adapts n_A of n cells. 10,000 random sets of n_A cells are drawn uniformly without replacement from the n cells of
that panel and adapter, each with numpy `default_rng(0)` started anew. Reported for regret, total harm and
wrong adaptations: the gate's value, the mean and the 2.5 and 97.5 percentiles of the draws, and the share of draws that are
at least as good as the gate (value <= the gate's value). Reference: the n_A cells with the largest B, the best possible
choice of that size, which needs the labels. Checks: the mean regret of a random set in closed form,
(sum of max(B,0) - (n_A/n) sum of B)/n, and the hypergeometric mean of the wrong adaptations.

The range describes the draws. It is not a confidence interval for the gate, and the share of draws is not a p-value for
new corruption types or source models: cells of one type and stream are dependent.

## Control B: tolerance sweep

Adapt if p - r > -t, for t in {0, 0.1, 0.25, 0.5, 1, 2, 5} percentage points, whatever the upper end; and the point rule,
p > 0. Reported for each: ADAPT count, wrong ADAPT count and its share of the ADAPT decisions, total harm, missed benefit, regret,
and, as the count that the tolerance is meant to limit, the adapted cells with B <= -t. t = 0 must equal the gate cell by cell.
All values of t are reported. None is recommended: the outcomes that would choose it are the ones shown.

## Cells without a prediction

A cell with a non-finite feature has no prediction. The gate, every tolerance and the point rule keep the frozen model there.
It stays among the n cells of control A.

## Outputs

`results.json`, `RESULTS.md`, `tables/tab_random_gate.tex`, `tables/tab_tolerance.tex`, `tests/test_controls.py` (hand-made cases with known
answers). The paper table of control B shows regret and wrong/all ADAPT for every rule; the other measures are in
RESULTS.md. Script: `run_controls.py`.

## Dated notes

- 28 December 2026, after the results: all panels passed parity, ImageNet-R included, so none is left out. The text above is
  unchanged (SHA-256 of this file without this section: 7804b9c1368c2127a4f02b38bb13c6cbf080db2aac0e65625f4261916177fd45).
  Wording only: the paper says "false adaptation" for what is called a wrong adaptation here. Models 101 and 102 are M101 and M102.
