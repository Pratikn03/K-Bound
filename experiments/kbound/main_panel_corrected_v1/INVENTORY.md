# Inventory: every place of the paper that rests on the two CIFAR-10-C panels

> Working record of the revision, kept unchanged. Table numbers, file names and line numbers are those of an earlier
> version of the paper sources, which are not in this repository. `paper/TABLE_MAP.md` holds the present numbers.

Made on 28 December 2026 by `build/make_inventory.py`; machine-readable copy in `INVENTORY.json`. Nothing in `mainsrc/` or `supp/` was changed.

**Panels.** "Main panel" is the grid with 6 corruption types (2,160 cells per adapter); input `results/reconciled_panels_v1/source/cifar10c/`. "15-type grid" has 1,350 cells per adapter; input `results/win_hunt_v5/cifar10c_aggr/`. Both paths are relative to `experiments/kbound/` of `tree_new/` or `tree_old/`.

**A row** is one sentence, one table row, one plotted curve, or one generated table file. It is located by a quotation that was checked by script: it occurs on that line of the file (first 150 characters here, up to 260 in the JSON file). Struck-out text (`\del`) is not listed; it must not be changed. Line numbers are those of the sources before this pass.

**Kinds** (JSON field `kind`). `number`: the sentence holds a number; it can be a result or a constant of the design, and the owner of the row decides. `statement`: no number, but the wording rests on a result and must still be true. `table row or plot line`, `generated table or figure`: replace. `added from the map`: located by the quotation of the map.

**Mixed** = "yes": the sentence or table also counts ImageNet-C or another panel that is being removed. Only the CIFAR-10-C part belongs to this inventory; the structural edit removes the other part first (for example "on all six panels" becomes a statement on three).

**Differences from the two maps.** The maps were made for a replacement of stream seed 0 of Tent and EATA only. Here all 15 record files change, so
- the SAR rows and SAR numbers of the main panel, which the maps call clean, are listed too (their records change little: see `PANEL_CHECK.md`);
- the statements of section 1b of `MAP_main.md` ("stay true with the June records") are listed again, because they must be checked against the new records;
- the June values in the maps, and the wording changes that they propose, must NOT be used. Example: the maps say that the Holm value of Tent against always-adapt rises to 0.141. With the new records and scikit-learn 1.9.0 it is 0.09375 for both Tent contrasts (`replication_cifar10c_sources/results/analysis.json`), as printed now.
Every map row of class A, every row on the 15-type grid and every mixed row falls into a row here (`map_ids`). All quotations of both maps were found on their lines.

**Where the script is named "group chain"**, the row follows from several outputs of the group; the commands are in `build/run_group.sh`.

**Not listed:** places that rest only on ImageNet-C, RxRx1, Camelyon17, PACS, So2Sat, FMoW, PovertyMap, DomainNet, Office-Home, CCT-20, CIFAR-10.1, ImageNet-R or the three-checkpoint panel; simulations and theorems; design descriptions (cells, folds, seeds), which do not change.

**Text that becomes false because the platform changes** (not a number, easy to miss): `sec7_protocols.tex:7` (SAR records from "a five-seed rerun under one pinned software stack"); `suppR.tex:4` ("the primary panel was produced on macOS/arm64"); `suppN.tex:38` ("That panel differs from the current one only in its SAR records", "All five SAR seeds were therefore rerun"); `suppN2.tex:58, 65, 117, 121` and `sec8_results.tex:186` (the SAR configuration as the reason for the harm on the 15-type grid); `sec8_results.tex:26, 55` ("preserved historical Tent seed-0 run" for Figure 5); `suppL_S.tex:127, 131` (record hashes of the release audit).

## Group `core`: 198 rows

Scripts: canonical chain (scripts/reconcile_result_panels.py and the scripts after it) or the calibration-value chain.

| Id | Place | Panel | Locating quotation | Script | Mixed |
|---|---|---|---|---|---|
| I001 | main.tex:69 | main panel | `On CIFAR-10-C (retrospective; one checkpoint; calibrated on the scored corruption types) its regret was below four simple gates and below both fixed p` | group chain |  |
| I008 | sec1_intro.tex:30 | main panel | `On CIFAR-10-C (retrospective, one source checkpoint), KGA had lower regret than both fixed policies for Tent (0.18 percentage points against 0.80 for ` | group chain |  |
| I038 | sec6_kga.tex:123 | main panel | `All candidates were produced with the PyTorch` | group chain |  |
| I039 | sec7_protocols.tex:7 | main panel | `\rev{The SAR records come from a five-seed rerun under one pinned software stack, made after one archived SAR seed could not be reproduced (Supplement` | group chain |  |
| I040 | sec7_protocols.tex:7 | main panel | `meant three-way cell-outcome-disjoint cross-fitting in which every scored fold received its own estimator-fit and residual-calibration subsets so that` | group chain |  |
| I041 | sec7_protocols.tex:55 | main panel | `\rev{With} six corruption families the smallest one-sided sign-flip $p$-value that can occur is $1/64$, so a six-way Holm adjustment can never fall be` | analyze_current_policy_cluster_inference.py |  |
| I042 | sec8_results.tex:5 | main panel | `All three CIFAR-10-C candidates go through the same current rule in Table~\ref{tab:primary}, and they do not behave alike.` | group chain |  |
| I043 | sec8_results.tex:5 | main panel | `With Tent and with EATA, KGA's measured point regret comes in under both always-adapt and always-freeze.` | group chain |  |
| I044 | sec8_results.tex:5 | main panel | `With SAR it does not; there, always-adapt beats KGA.` | group chain |  |
| I048 | sec8_results.tex:17 | main panel | `Tent & 2160 & 0.0018 & 0.0080 & 0.1239 & 1094/334/732 & 0.0000 & 0.6611 \\` | group chain |  |
| I049 | sec8_results.tex:18 | main panel | `EATA & 2160 & 0.0016 & 0.0033 & 0.1313 & 1207/118/835 & 0.0000 & 0.6134 \\` | group chain |  |
| I050 | sec8_results.tex:19 | main panel | `SAR  & 2160 & 0.0017 & 0.0003 & 0.1405 & 1430/0/730   & 0.0005 & 0.6620 \\` | group chain |  |
| I051 | sec8_results.tex:24 | main panel | `The SAR row of Table~\ref{tab:primary} has an arithmetic explanation and an open causal one.` | group chain |  |
| I052 | sec8_results.tex:24 | main panel | `Arithmetically, always-adapt already has a paired-oracle regret of only 0.0003 on the recorded CIFAR SAR panel,` | group chain |  |
| I053 | sec8_results.tex:24 | main panel | `\rev{and KGA gave up a positive benefit on 507 of the 730 cells on which it kept the frozen predictor,} with little room to gain anything back.` | group chain |  |
| I054 | sec8_results.tex:24 | main panel | `\rev{Where adaptation helps in every cell no rule can have lower regret than always-adapt, and SAR helped on 89.6\% of these cells.}` | group chain |  |
| I056 | sec8_results.tex:26 | main panel | `KGA adopted none of the harmful cells.}` | group chain |  |
| I057 | sec8_results.tex:26 | main panel | `Figure~\ref{fig:mixture} varies the mixture of helpful and harmful cells within a preserved historical Tent seed-0 run.` | group chain |  |
| I058 | sec8_results.tex:28 | main panel | `A retrospective cluster bootstrap over the six observed CIFAR-10-C corruption families (Supplementary Table~S20) puts the paired regret reduction for ` | analyze_current_policy_cluster_inference.py |  |
| I059 | sec8_results.tex:28 | main panel | `\rev{For EATA the reduction relative to always-adapt is $+0.0017$, with a 95\% CI of $[-0.0013, +0.0044]$ that includes zero; for SAR it is $-0.0013$ ` | analyze_current_policy_cluster_inference.py |  |
| I060 | sec8_results.tex:28 | main panel | `Both Tent contrasts exclude zero under both (Supplementary Table~S65).}` | group chain |  |
| I061 | sec8_results.tex:28 | main panel | `Across the five stream and evaluation runs on the archived source checkpoint (seeds 0--4) the Tent reductions are $+0.0073$, $+0.0063$, $+0.0058$, $+0` | group chain |  |
| I062 | sec8_results.tex:28 | main panel | `The retrospective six-way Holm adjustment of the family-level sign-flip values equals $0.09375$ for both Tent contrasts.` | analyze_current_policy_cluster_inference.py |  |
| I063 | sec8_results.tex:28 | main panel | `That is the lowest value six clusters can produce` | group chain |  |
| I064 | sec8_results.tex:45 | main panel | `(0.0,0.00168) (0.1,0.00562) (0.2,0.00952) (0.3,0.01341) (0.4,0.01734) (0.5,0.02122) (0.6,0.02511) (0.7,0.02905) (0.8,0.03302) (1.0,0.04079)};` | group chain |  |
| I065 | sec8_results.tex:48 | main panel | `(0.0,0.14970) (0.1,0.13505) (0.2,0.11996) (0.3,0.10420) (0.4,0.08965) (0.5,0.07494) (0.6,0.06009) (0.7,0.04546) (0.8,0.02951) (1.0,0.00000)};` | group chain |  |
| I066 | sec8_results.tex:51 | main panel | `(0.0,0.00186) (0.1,0.00174) (0.2,0.00149) (0.3,0.00134) (0.4,0.00117) (0.5,0.00095) (0.6,0.00074) (0.7,0.00057) (0.8,0.00039) (1.0,0.00000)};` | group chain |  |
| I067 | sec8_results.tex:55 | main panel | `\caption{Mean oracle regret of always-adapt, always-freeze, and KGA as the harmful fraction $p$ of a constructed CIFAR-10-C Tent stream varies (histor` | group chain |  |
| I068 | sec8_results.tex:55 | main panel | `The curve illustrates sensitivity to the mixture of helpful and harmful cells within that saved run; it is not the Protocol~B aggregate of Table~\ref{` | group chain |  |
| I069 | sec8_results.tex:63 | main panel | `On this panel the observed inclusion came out close to the 90\% nominal level for all three candidates` | group chain |  |
| I070 | sec8_results.tex:63 | main panel | `We measured these as out-of-fold inclusion rates on a benchmark that had already been opened and whose cells are dependent, and we make no claim that ` | group chain |  |
| I071 | sec8_results.tex:63 | main panel | `\rev{one false \FREEZE{} for EATA (on a Gaussian-noise cell), one false \ADAPT{} for SAR (on a pixelate cell), and none for Tent.}` | group chain |  |
| I072 | sec8_results.tex:63 | main panel | `Section~\ref{sec:calib-value} shows what became of the within-panel inclusion once whole corruption types were held out.` | group chain |  |
| I073 | sec8_results.tex:73 | main panel | `TENT & 2160 & 0.9000 & 0.9046 & 0.0469 & 0.0483 & 0.6611 & 0.0000/0.0000 & 0.0000/0.0000 \\` | build_current_policy_interval_diagnostics.py |  |
| I074 | sec8_results.tex:74 | main panel | `EATA & 2160 & 0.9000 & 0.9060 & 0.0387 & 0.0378 & 0.6134 & 0.0000/0.0000 & 0.0005/0.0085 \\` | build_current_policy_interval_diagnostics.py |  |
| I075 | sec8_results.tex:75 | main panel | `SAR  & 2160 & 0.9000 & 0.8949 & 0.0279 & 0.0277 & 0.6620 & 0.0005/0.0007 & 0.0000/-- \\` | group chain |  |
| I076 | sec8_results.tex:84 | main panel | `KGA's point regret` | group chain |  |
| I077 | sec8_results.tex:84 | main panel | `, and \rev{in this fold assignment} it commits no false adaptation at all` | group chain |  |
| I078 | sec8_results.tex:84 | main panel | `The point gate that uses the very same predictions does even better on point regret` | group chain |  |
| I079 | sec8_results.tex:84 | main panel | `, because it adapts whenever $\Dhat > 0$ without any uncertainty margin` | group chain |  |
| I080 | sec8_results.tex:84 | main panel | `\rev{have about the regret of always-adapt, adapt falsely on a quarter of the cells, and have no formal calibration.}` | group chain |  |
| I102 | sec8_results.tex:102 | main panel | `Always Adapt & 0.0080 & 0.7869 & 0.334 & 1.000 & 2160 & 0 & 0 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I103 | sec8_results.tex:103 | main panel | `Always Freeze & 0.1239 & 0.6709 & 0.000 & 1.000 & 0 & 2160 & 0 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I104 | sec8_results.tex:104 | main panel | `Confidence increase & 0.0080 & 0.7869 & 0.250 & 1.000 & 1834 & 326 & 0 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I105 | sec8_results.tex:105 | main panel | `Entropy decrease & 0.0081 & 0.7868 & 0.249 & 1.000 & 1812 & 348 & 0 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I106 | sec8_results.tex:106 | main panel | `Point benefit (same prediction) & 0.0004 & 0.7945 & 0.041 & 1.000 & 1471 & 689 & 0 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I107 | sec8_results.tex:107 | main panel | `Current KGA & 0.0018 & 0.7931 & 0.000 & 0.661 & 1094 & 334 & 732 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I108 | sec8_results.tex:180 | main panel | `Table~\ref{tab:calibvalue} does not show a general advantage for calibration.` | group chain |  |
| I109 | sec8_results.tex:180 | main panel | `The clearest gain is on CIFAR Tent, where scaled calibration brings the loss down from 0.2867 percentage points under point prediction, and from 0.226` | group chain |  |
| I110 | sec8_results.tex:180 | main panel | `\rev{Both differences have 95\% intervals over the six corruption types that include zero.}` | group chain |  |
| I111 | sec8_results.tex:180 | main panel | `Even there, at matched exposure its loss is only modestly below point ranking (0.1429 against 0.1610).` | s15_gates_matched_exposure.py |  |
| I112 | sec8_results.tex:180 | main panel | `On CIFAR EATA and SAR simple margins do better, and in the other cohorts either point or margin policies win.` | group chain |  |
| I113 | sec8_results.tex:182 | main panel | `The favorable Tent comparison is a point estimate over six observed corruption types, and it is sensitive to the corruption mix: dropping JPEG alone, ` | group chain |  |
| I114 | sec8_results.tex:182 | main panel | `\rev{The bootstrap ranges are in Supplementary Section~S18.}` | group chain |  |
| I115 | sec8_results.tex:184 | main panel | `Interval inclusion is where the limits show most clearly.` | group chain |  |
| I116 | sec8_results.tex:184 | main panel | `Nominal 90\% constant-cell intervals include only 50.51--60.69\% of the held-out CIFAR benefits, and neither scaling nor group maxima bring inclusion ` | group chain |  |
| I122 | sec8_results.tex:184 | main panel | `Every arm that calibrates on independently held-out environments abstains, because this split offers no calibration environments that were independent` | group chain |  |
| I123 | sec8_results.tex:184 | main panel | `The 10\% conditional group-risk arm abstains throughout as well` | group chain |  |
| I125 | sec8_results.tex:184 | main panel | `The 20\% sensitivity does select some CIFAR updates, but its held-out group error rates differ materially from the cell rates (Supplementary Section~S` | group chain |  |
| I135 | sec8_results.tex:198 | main panel | `CIFAR EATA / corruption & 2160 & 0.1077 & 0.0663 & 0.1556 & 0.0914 & 54.35\% & 51.67\% \\` | group chain |  |
| I136 | sec8_results.tex:199 | main panel | `CIFAR SAR / corruption & 2160 & 0.1677 & 0.0465 & 0.1291 & 0.0844 & 50.51\% & 48.19\% \\` | group chain |  |
| I137 | sec8_results.tex:200 | main panel | `CIFAR Tent / corruption & 2160 & 0.2867 & 0.2264 & 0.2150 & 0.1429 & 60.69\% & 58.24\% \\` | group chain |  |
| I139 | sec8_results.tex:222 | main panel | `Random cells & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 89.5--90.6 & 2 / 4,183 & Table~\ref{tab:inclusion}` | group chain |  |
| I157 | sec9_limitations.tex:9 | main panel | `: a larger radius lowers commitment but can raise regret wherever the frozen model happens to be the worse one, while a smaller radius raises exposure` | group chain |  |
| I158 | sec9_limitations.tex:9 | main panel | `Changing the adapter, the checkpoint, the feature schema, or the update settings changes the prediction problem itself, so each such change requires r` | group chain |  |
| I159 | sec9_limitations.tex:9 | main panel | `\rev{the held-out comparisons of Sections~\ref{sec:calib-value} and~\ref{sec:transfer-map} show} what happens otherwise, with nominal 90\% calibration` | group chain |  |
| I160 | sec9_limitations.tex:23 | main panel | `is given in Supplementary Table~S29` | group chain |  |
| I162 | sec10_conclusion.tex:11 | main panel | `\rev{On CIFAR-10-C (retrospective, one source checkpoint, fitted on cells that include the scored corruption types) KGA had lower regret than both fix` | group chain |  |
| I163 | sec10_conclusion.tex:11 | main panel | `It made 0, 0 and 1 false adaptations per 2,160 cells in the reported folds.` | group chain |  |
| I167 | suppB.tex:183 | main panel | `Heuristic one-dimensional gates (confidence and entropy) suffer high false-adaptation rates ($\FAu \approx 0.25$, committing harmful adaptation update` | group chain |  |
| I168 | suppB.tex:183 | main panel | `Uncalibrated point-benefit regression achieves low regret (0.0004) but accepts a 4.1\% false adaptation rate ($\FAu = 0.0407$, deploying updates on 12` | group chain |  |
| I169 | suppB.tex:183 | main panel | `In contrast, KGA records zero observed false \ADAPT{} decisions on this evaluated panel ($\FAu = 0.0000$, 0\% harmful adaptation) with competitive reg` | group chain |  |
| I171 | suppB.tex:183 | main panel | `The ''Median-radius margin'' row is a derived comparator, not a preset threshold: for each corruption type it uses the median of KGA's calibrated radi` | group chain |  |
| I172 | suppB.tex:183 | main panel | `It comes close to KGA but does not reproduce it: action counts are 1,090/328/742 against 1,094/334/732, and it makes one false \FREEZE{}` | group chain |  |
| I173 | suppB.tex:183 | main panel | `($\FFu = 0.0005$) where KGA makes none.` | group chain |  |
| I174 | suppB.tex:187 | main panel | `\caption{Systematic comparison of nine decision rules on the Protocol~B CIFAR-10-C Tent panel ($N = 2{,}160$ cells): performance and action counts.` | group chain |  |
| I175 | suppB.tex:187 | main panel | `\rev{$^{\ddagger}$Margin 0.0242, the median KGA radius over the other corruption types.}}` | group chain |  |
| I176 | suppB.tex:193 | main panel | `Always adapt & 0.7869 & 0.0080 & 2160 / 0 / 0 & 1.0000 & 0.0000 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I177 | suppB.tex:194 | main panel | `Always freeze & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000 & 0.0000 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I178 | suppB.tex:195 | main panel | `Confidence gate & 0.7869 & 0.0080 & 1834 / 326 / 0 & 1.0000 & 0.0000 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I179 | suppB.tex:196 | main panel | `Entropy gate & 0.7868 & 0.0081 & 1812 / 348 / 0 & 1.0000 & 0.0000 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I180 | suppB.tex:197 | main panel | `Drift/KL gate & 0.6709 & 0.1239 & 0 / 2160 / 0 & 1.0000 & 0.0000 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I181 | suppB.tex:198 | main panel | `ATC-style estimator & 0.7914 & 0.0035 & 1467 / 693 / 0 & 1.0000 & 0.0000 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I182 | suppB.tex:199 | main panel | `Point-benefit gate & 0.7945 & 0.0004 & 1471 / 689 / 0 & 1.0000 & 0.0000 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I183 | suppB.tex:200 | main panel | `\rev{Median-radius margin gate$^{\ddagger}$} & 0.7930 & 0.0018 & 1090 / 328 / 742 & 0.6565 & 0.3435 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I184 | suppB.tex:201 | main panel | `KGA calibrated interval gate & 0.7931 & 0.0018 & 1094 / 334 / 732 & 0.6611 & 0.3389 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I185 | suppB.tex:208 | main panel | `\caption{Systematic comparison of nine decision rules: directional errors and benefit capture (same $N = 2{,}160$ Tent panel as above).` | group chain |  |
| I186 | suppB.tex:208 | main panel | `Nonpos.\ adapt $=$ fraction of $B \le 0$ cells ($N_{B \le 0} = 721$; $N_{B<0} = 714$, $N_{B=0} = 7$) that received \ADAPT, satisfying $\FAu \times N =` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I187 | suppB.tex:208 | main panel | `KGA executed \ADAPT{} on 1,094 of 1,439 helpful cells (76.0\% cell capture), abstaining on the remainder where empirical intervals overlap zero; zero ` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I188 | suppB.tex:208 | main panel | `($\FAu = 0.0000$).` | group chain |  |
| I189 | suppB.tex:214 | main panel | `Always adapt & 0.3338 & 0.3338 & 0.0000 & -- & 1.0000 & 1.0000 & 0.0000 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I190 | suppB.tex:215 | main panel | `Always freeze & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 & 1.0000 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I191 | suppB.tex:216 | main panel | `Confidence gate & 0.2505 & 0.2950 & 0.0699 & 0.4632 & 0.7503 & 0.9958 & 0.0042 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I192 | suppB.tex:217 | main panel | `Entropy gate & 0.2486 & 0.2964 & 0.0782 & 0.4856 & 0.7448 & 0.9948 & 0.0052 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I193 | suppB.tex:218 | main panel | `Drift/KL gate & 0.0000 & -- & 0.6694 & 0.6694 & 0.0000 & 0.0000 & 1.0000 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I194 | suppB.tex:219 | main panel | `ATC-style estimator & 0.1111 & 0.1636 & 0.1009 & 0.3146 & 0.3329 & 0.9926 & 0.0074 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I195 | suppB.tex:220 | main panel | `Point-benefit gate & 0.0407 & 0.0598 & 0.0273 & 0.0856 & 0.1221 & 0.9989 & 0.0011 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I196 | suppB.tex:221 | main panel | `\rev{Median-radius margin gate$^{\ddagger}$} & 0.0000 & 0.0000 & 0.0005 & 0.0030 & 0.0000 & 0.9851 & 0.0149 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I197 | suppB.tex:222 | main panel | `KGA calibrated interval gate & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.9855 & 0.0145 \\` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I198 | suppB.tex:397 | main panel | `\rev{It compares KGA with two project-written scalar rules, an entropy-based and a confidence-based rule in the style of POEM and AETTA, called the ''` | group chain |  |
| I199 | suppB.tex:397 | main panel | `Under the prior policy the record reports the following mean regrets on the Tent primary panel: KGA $= 0.0016$, ''AETTA-style'' rule $= 0.0073$, ''POE` | group chain |  |
| I206 | suppC_F.tex:17 | main panel | `CIFAR-10-C Tent regret (empirical) & \leavevmode\rev{Table~6} and Table~\ref{tab:family-sens}; frozen Tent controlled-grid protocol & \leavevmode\rev{` | group chain |  |
| I207 | suppC_F.tex:18 | main panel | `CIFAR-10-C EATA regret (empirical) & \leavevmode\rev{Table~6} and Table~\ref{tab:family-sens}; frozen EATA controlled-grid protocol & adapt-side famil` | group chain |  |
| I215 | suppC_F.tex:73 | main panel | `The primary controlled rows reflect Protocol~B cell-outcome-disjoint cross-fitting (matching \rev{Table~6} of the main text), yielding 1,094/334/732 f` | group chain |  |
| I216 | suppC_F.tex:73 | main panel | `The earlier historical LOO diagnostic replay (Protocol~A order statistics on archived $\hat b$) yielded 1,107/359/694 for Tent, 1,241/132/787 for EATA` | group chain |  |
| I217 | suppC_F.tex:73 | main panel | `\rev{Evaluations with the scored unit held out from calibration are in Tables~\ref{tab:add-family}, \ref{tab:add-natural-ho}, \ref{tab:add-checkpoint}` | group chain |  |
| I218 | suppC_F.tex:85 | main panel | `CIFAR--10--C Tent & 2160 & 1094 & 334 & 732 & 0 & .0000 & 5 seeds $\times$ 432 cells \\` | group chain |  |
| I219 | suppC_F.tex:86 | main panel | `CIFAR--10--C EATA & 2160 & 1207 & 118 & 835 & 0 & .0000 & 5 seeds $\times$ 432 cells \\` | group chain |  |
| I220 | suppC_F.tex:87 | main panel | `CIFAR--10--C SAR & 2160 & 1430 & 0 & 730 & 1 & .0005 & 5 seeds $\times$ 432 cells \\` | group chain |  |
| I221 | suppC_F.tex:116 | main panel | `The current-policy artifact averages run seeds and condition cells within each of the six families.` | group chain |  |
| I222 | suppC_F.tex:116 | main panel | `Table~\ref{tab:family-sens} retains every contrast, including EATA's adapt-side interval crossing zero and SAR's disadvantage against always-adapt.` | analyze_current_policy_cluster_inference.py |  |
| I223 | suppC_F.tex:116 | main panel | `With six corruption families, the smallest attainable one-sided sign-flip $p$-value is $1/64$, so a six-way Holm adjustment cannot fall below $6/64 = ` | group chain |  |
| I224 | suppC_F.tex:116 | main panel | `The reported Tent values sit at this floor: at this number of clusters the test cannot reach the 0.05 level, and we report it only as a sensitivity su` | analyze_current_policy_cluster_inference.py |  |
| I225 | suppC_F.tex:116 | main panel | `The within-Tent two-contrast Holm calculation ($0.03125$) is post hoc and is not the declared six-contrast family.` | analyze_current_policy_cluster_inference.py |  |
| I226 | suppC_F.tex:126 | main panel | `Tent & 0.00618 [0.00231, 0.00954] & 0.12214 [0.06304, 0.17767] & 0.09375/0.09375 \\` | analyze_current_policy_cluster_inference.py |  |
| I227 | suppC_F.tex:127 | main panel | `EATA & 0.00167 [$-$0.00127, 0.00438] & 0.12973 [0.06901, 0.18748] & 0.31250/0.09375 \\` | analyze_current_policy_cluster_inference.py |  |
| I228 | suppC_F.tex:128 | main panel | `SAR & $-$0.00133 [$-$0.00274, $-$0.00016] & 0.13881 [0.08003, 0.19685] & 0.90625/0.09375 \\` | group chain |  |
| I229 | suppC_F.tex:135 | main panel | `Table~\ref{tab:family-inclusion} reports retrospective interval inclusion and decision exposure across corruption families under the Protocol~B 5-fold` | group chain |  |
| I231 | suppC_F.tex:147 | main panel | `TENT & contrast & 360 & 0.8111 & 0.0468 & 0.6917 & 0/180; 0.0000 & 0/69; 0.0000 \\` | build_current_policy_interval_diagnostics.py |  |
| I232 | suppC_F.tex:148 | main panel | `TENT & defocus\_blur & 360 & 0.9389 & 0.0472 & 0.7111 & 0/180; 0.0000 & 0/76; 0.0000 \\` | group chain |  |
| I233 | suppC_F.tex:149 | main panel | `TENT & fog & 360 & 0.9278 & 0.0469 & 0.6944 & 0/180; 0.0000 & 0/70; 0.0000 \\` | group chain |  |
| I234 | suppC_F.tex:150 | main panel | `TENT & gaussian\_noise & 360 & 0.8750 & 0.0471 & 0.8500 & 0/305; 0.0000 & 0/1; 0.0000 \\` | group chain |  |
| I235 | suppC_F.tex:151 | main panel | `TENT & jpeg\_compression & 360 & 0.9611 & 0.0466 & 0.3500 & 0/69; 0.0000 & 0/57; 0.0000 \\` | group chain |  |
| I236 | suppC_F.tex:152 | main panel | `TENT & pixelate & 360 & 0.9139 & 0.0466 & 0.6694 & 0/180; 0.0000 & 0/61; 0.0000 \\` | group chain |  |
| I237 | suppC_F.tex:153 | main panel | `EATA & contrast & 360 & 0.8417 & 0.0381 & 0.5778 & 0/180; 0.0000 & 0/28; 0.0000 \\` | build_current_policy_interval_diagnostics.py |  |
| I238 | suppC_F.tex:154 | main panel | `EATA & defocus\_blur & 360 & 0.9194 & 0.0385 & 0.5944 & 0/180; 0.0000 & 0/34; 0.0000 \\` | group chain |  |
| I239 | suppC_F.tex:155 | main panel | `EATA & fog & 360 & 0.9000 & 0.0387 & 0.5778 & 0/180; 0.0000 & 0/28; 0.0000 \\` | group chain |  |
| I240 | suppC_F.tex:156 | main panel | `EATA & gaussian\_noise & 360 & 0.8722 & 0.0386 & 0.9750 & 0/350; 0.0000 & 1/1; 1.0000 \\` | group chain |  |
| I241 | suppC_F.tex:157 | main panel | `EATA & jpeg\_compression & 360 & 0.9806 & 0.0390 & 0.4056 & 0/137; 0.0000 & 0/9; 0.0000 \\` | group chain |  |
| I242 | suppC_F.tex:158 | main panel | `EATA & pixelate & 360 & 0.9222 & 0.0392 & 0.5500 & 0/180; 0.0000 & 0/18; 0.0000 \\` | group chain |  |
| I243 | suppC_F.tex:159 | main panel | `SAR & contrast & 360 & 0.8389 & 0.0280 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | group chain |  |
| I244 | suppC_F.tex:160 | main panel | `SAR & defocus\_blur & 360 & 0.9222 & 0.0278 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | group chain |  |
| I245 | suppC_F.tex:161 | main panel | `SAR & fog & 360 & 0.9167 & 0.0278 & 0.5000 & 0/180; 0.0000 & 0/0; -- \\` | group chain |  |
| I246 | suppC_F.tex:162 | main panel | `SAR & gaussian\_noise & 360 & 0.8028 & 0.0279 & 1.0000 & 0/360; 0.0000 & 0/0; -- \\` | group chain |  |
| I247 | suppC_F.tex:163 | main panel | `SAR & jpeg\_compression & 360 & 0.9722 & 0.0279 & 0.9306 & 0/335; 0.0000 & 0/0; -- \\` | group chain |  |
| I248 | suppC_F.tex:164 | main panel | `SAR & pixelate & 360 & 0.9167 & 0.0281 & 0.5417 & 1/195; 0.0051 & 0/0; -- \\` | group chain |  |
| I249 | suppG_K.tex:19 | main panel | `CIFAR-10-C & replayable & per-condition $\Dcell$, $\Dhat$, radius, action; 5 seeds; 3 candidates & related grid cells; no untouched corruption-family ` | group chain |  |
| I250 | suppL_S.tex:63 | main panel | `The CIFAR primary rows and the supplementary reconciled point estimates have one numerical source: the canonical panel results file of the public rele` | group chain |  |
| I251 | suppL_S.tex:63 | main panel | `Current-policy family sensitivity is retrospective: \rev{Holm adjustment over the six candidate-by-baseline contrasts gives} reference values of 0.093` | analyze_current_policy_cluster_inference.py |  |
| I252 | suppL_S.tex:63 | main panel | `\rev{The six contrasts were listed in a protocol file dated 11 June 2026, after a first run on the same 432-condition grid (5 June 2026) had already s` | group chain |  |
| I253 | suppL_S.tex:63 | main panel | `The file entered version control on 12 June, just after the first four seeds of the multi-seed run.` | group chain |  |
| I254 | suppL_S.tex:63 | main panel | `The earlier Tent cluster artifact and \rev{the archived comparison with our own ''POEM-style'' and ''AETTA-style'' rules (Section~\ref{sec:native})} a` | group chain |  |
| I255 | suppL_S.tex:65 | main panel | `(1) \emph{Primary CIFAR-10-C (\rev{Table~6} of the main text):}` | group chain |  |
| I256 | suppL_S.tex:65 | main panel | `Per seed: 432 records, five score folds of 86 or 87, 104 residual-calibration records and 242 or 241 estimator-fit records.` | group chain |  |
| I257 | suppL_S.tex:65 | main panel | `Calibration rank is $\lceil (104+1)(1-0.10)\rceil = 95$.` | group chain |  |
| I258 | suppL_S.tex:65 | main panel | `Exact literal candidate/seed/condition identifiers determine disjoint folds; each pooled row has weight $1/2160$.` | group chain |  |
| I259 | suppL_S.tex:65 | main panel | `The earlier Protocol-A description with pool 431 and rank 389 is a historical procedure and does not apply to this table.` | group chain |  |
| I260 | suppL_S.tex:65 | main panel | `A pinned-runtime replay reproduced all Tent predictions, radii and actions for five seeds; changing one scored outcome per seed left that cell's decis` | group chain |  |
| I261 | suppL_S.tex:65 | main panel | `(2) \emph{Current synchronized baselines (\rev{Table~8} of the main text):}` | group chain |  |
| I262 | suppL_S.tex:65 | main panel | `Tent, six internal decision rules on the same canonical paired scores and current predictions as item (1), under Protocol~B.` | group chain |  |
| I263 | suppL_S.tex:65 | main panel | `The replay used exact five-seed refitting and five outcome interventions in Python 3.12.13, NumPy 2.4.4 and scikit-learn 1.8.0.` | group chain |  |
| I264 | suppL_S.tex:65 | main panel | `Both fixed-policy regrets match item (1) exactly.` | group chain |  |
| I265 | suppL_S.tex:65 | main panel | `The historical synchronized tables are excluded from current results: their cited archive has 270 cells per seed, and all inspected 432-cell synchroni` | group chain |  |
| I266 | suppL_S.tex:65 | main panel | `The replay script verifies its inputs against stored hashes and does not refit or tune` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py |  |
| I267 | suppL_S.tex:86 | main panel | `CIFAR-10-C (Tent) & 6 families (2,160 cells) & 2,160 & $+0.0062$ [0.0023, 0.0095] & $+0.1221$ [0.0630, 0.1777] \\` | group chain |  |
| I268 | suppL_S.tex:87 | main panel | `\multicolumn{5}{l}{\quad Verdict: $p = 0.0938$ (Holm floor for six clusters); positive empirical gain; Holm unconfirmed}` | group chain |  |
| I269 | suppL_S.tex:88 | main panel | `CIFAR-10-C (EATA) & 6 families (2,160 cells) & 2,160 & $+0.0017$ [$-$0.0013, 0.0044] & $+0.1297$ [0.0690, 0.1875] \\` | group chain |  |
| I270 | suppL_S.tex:89 | main panel | `\multicolumn{5}{l}{\quad Verdict: $p = 0.3125$; empirical gain positive; CI spans zero}` | group chain |  |
| I271 | suppL_S.tex:90 | main panel | `CIFAR-10-C (SAR) & 6 families (2,160 cells) & 2,160 & $-0.0013$ [$-$0.0027, $-$0.0002] & $+0.1388$ [0.0800, 0.1969] \\` | group chain |  |
| I272 | suppL_S.tex:91 | main panel | `\multicolumn{5}{l}{\quad Verdict: $p = 0.9062$; conservative regret tradeoff; adapt favored}` | group chain |  |
| I273 | suppL_S.tex:127 | main panel | `The provenance audit matches all 106 canonical source/compact hash pairs, all 10 recoverable configuration hashes, and all 6 archived checkpoint hashe` | group chain |  |
| I274 | suppL_S.tex:131 | main panel | `The study in Section~8.7 of the main text uses 32 allowlisted, hash-bound inputs from opened historical records.` | group chain |  |
| I275 | suppL_S.tex:139 | main panel | `The corresponding unconditional group rates are 8/216 for EATA, 19/216 for SAR, and 0/216 for Tent (Table~\ref{tab:group-risk}).` | group chain |  |
| I276 | suppL_S.tex:139 | main panel | `In contrast, the 10\% arm exposes no groups, so its conditional risk is undefined rather than zero.` | group chain |  |
| I277 | suppL_S.tex:149 | main panel | `EATA & 216 & 107 & 8 & 7.48\% & 1.08\% \\` | group chain |  |
| I278 | suppL_S.tex:150 | main panel | `SAR & 216 & 180 & 19 & 10.56\% & 1.59\% \\` | group chain |  |
| I279 | suppL_S.tex:151 | main panel | `Tent & 216 & 65 & 0 & 0.00\% & 0.00\% \\` | group chain |  |
| I280 | suppL_S.tex:235 | main panel | `The principal CIFAR panel and the shared-predictor study answer different questions.` | group chain |  |
| I281 | suppL_S.tex:235 | main panel | `Table~\ref{tab:reconstructed} reconstructs equally weighted mean accuracies and ordinary regret for the principal policy.` | group chain |  |
| I282 | suppL_S.tex:235 | main panel | `The KGA minus always-adapt differences are $+0.6183$, $+0.1673$ and $-0.1326$ percentage points for Tent, EATA and SAR, respectively.` | group chain |  |
| I283 | suppL_S.tex:235 | main panel | `The five stream seeds reuse an archived source checkpoint and are not five independent training replications.` | group chain |  |
| I284 | suppL_S.tex:237 | main panel | `In the shared-predictor comparison, $100L_5$ assigns weight five to harmful accepted updates.` | group chain |  |
| I285 | suppL_S.tex:237 | main panel | `Scaled calibration's observed Tent advantage is smaller after matching \ADAPT{} exposure, and depends on the corruption mix (Table~\ref{tab:tent-sens}` | group chain |  |
| I286 | suppL_S.tex:237 | main panel | `Paired resampling of six corruption types gives wide descriptive ranges for the unmatched point and margin comparisons.` | group chain |  |
| I287 | suppL_S.tex:237 | main panel | `Removing JPEG reduces the advantage over point prediction to 0.004889 percentage points and reverses the margin comparison.` | group chain |  |
| I288 | suppL_S.tex:237 | main panel | `The equal-exposure check matches selected cells within that fold using the same tie rule; it does not establish a common ranking across separately fit` | group chain |  |
| I289 | suppL_S.tex:237 | main panel | `All candidate, cohort and rule rows, including harmful acceptance, missed helpful opportunities, abstention and harm-weight sensitivity, are available` | group chain |  |
| I290 | suppL_S.tex:252 | main panel | `EATA & 54.35 & 42.13 & 61.90 & 56.94 \\` | group chain |  |
| I291 | suppL_S.tex:253 | main panel | `SAR & 50.51 & 32.41 & 61.30 & 45.83 \\` | group chain |  |
| I292 | suppL_S.tex:254 | main panel | `TENT & 60.69 & 42.13 & 73.19 & 61.57 \\` | group chain |  |
| I293 | suppL_S.tex:268 | main panel | `EATA & 67.0931 & 79.8992 & 80.0666 & 0.1603 & 55.8796 \\` | group chain |  |
| I294 | suppL_S.tex:269 | main panel | `SAR & 67.0931 & 81.1067 & 80.9741 & 0.1661 & 66.2037 \\` | group chain |  |
| I295 | suppL_S.tex:270 | main panel | `TENT & 67.0931 & 78.6893 & 79.3076 & 0.1793 & 50.6481 \\` | group chain |  |
| I296 | suppL_S.tex:283 | main panel | `Point & $-0.143843$ & $[-0.428565, 0.138755]$ & $-0.004889$ \\` | group chain |  |
| I297 | suppL_S.tex:284 | main panel | `Tuned margin & $-0.083495$ & $[-0.416991, 0.188282]$ & $0.090889$ \\` | group chain |  |
| I298 | suppL_S.tex:285 | main panel | `Point, matched exposure & $-0.018148$ & $[-0.042500, -0.001065]$ & $-0.006528$ \\` | group chain |  |
| I299 | suppR.tex:4 | main panel | `The replays and simulations of this section were run on Linux/x86-64 with the pinned library versions (NumPy 2.4.4, SciPy 1.17.1 and scikit-learn 1.8.` | group chain |  |
| I300 | suppR.tex:4 | main panel | `With identical inputs, predictions differ slightly between the two platforms, which changes action counts on the primary panels by at most three cells` | group chain | yes |
| I338 | suppR.tex:132 | main panel | `each holding ten dependent cells (five stream seeds and two repeats of one condition)` | group chain |  |
| I357 | suppR.tex:156 | main panel | `All rules compared here use the same benefit predictions and therefore have the same computational cost; they differ only in the decision threshold.` | group chain |  |
| I358 | suppR.tex:156 | main panel | `At a lower budget, always-adapt needs no candidate probing and costs about 0.35 times one KGA decision in Table~\ref{tab:add-compute}.` | group chain |  |
| I359 | suppR.tex:156 | main panel | `Its CIFAR-10-C regret is 0.80, 0.33 and 0.03 percentage points for Tent, EATA and SAR, against 0.18, 0.16 and 0.17 for KGA, so the extra computation l` | group chain |  |
| I388 | suppN.tex:4 | main panel | `Sections~\ref{sec:fur-necessity}--\ref{sec:fur-episode} rerun analyses that already existed in the project records on the panels used elsewhere in thi` | group chain | yes |
| I389 | suppN.tex:4 | main panel | `The same analyses were then applied to the current panels.` | group chain |  |
| I390 | suppN.tex:4 | main panel | `Sections~\ref{sec:fur-controls}--\ref{sec:fur-rule-imagenet} were run on macOS/arm64 with NumPy 2.3.5 and scikit-learn 1.9.0, not the pinned versions ` | group chain |  |
| I391 | suppN.tex:4 | main panel | `With a corruption type held out, the counts differ from the stored Linux run by at most eight (SAR).` | group chain |  |
| I473 | suppN2.tex:4 | main panel | `were applied to the stored records of the other five grid panels` | group chain |  |
| I629 | backmatter.tex:17 | main panel | `the saved per-cell evaluation records of most benchmarks` | group chain |  |

## Group `r1_tables`: 125 rows

Scripts: revision_r1 e1, e2, e8, e9, e11; r5 s1.

| Id | Place | Panel | Locating quotation | Script | Mixed |
|---|---|---|---|---|---|
| I005 | sec1_intro.tex:21 | main panel | `\item \rev{\textbf{An empirical account of the accuracy-scale rule and of where KGA's calibration holds.}` | group chain |  |
| I006 | sec1_intro.tex:21 | main panel | `The accuracy-scale rule made no wrong decision on CIFAR-10-C, but it committed on only 22--25\% of cells and its regret was far above that of always-a` | group chain | yes |
| I007 | sec1_intro.tex:21 | main panel | `Section~\ref{sec:transfer-map} maps where KGA's interval kept its nominal coverage.}` | group chain |  |
| I020 | sec4_frontier.tex:162 | main panel | `\rev{On CIFAR-10-C, where benefits are larger, we ran an accuracy-scale version of the rule (Supplementary Section~S20.12).` | group chain |  |
| I021 | sec4_frontier.tex:162 | main panel | `The budget was the largest of the five other types' held-out 90th percentiles of $\|\gamma^{\mathrm{b}}\|$ (0.18--0.34).` | group chain |  |
| I022 | sec4_frontier.tex:164 | main panel | `\rev{The rule committed on only 22--25\% of cells, with 485, 542 and 475 \ADAPT{} decisions for Tent, EATA and SAR and no \FREEZE{} decision.` | e11_frontier_real_grid.py |  |
| I023 | sec4_frontier.tex:164 | main panel | `All were at severity~5 and in the correct direction.` | group chain |  |
| I024 | sec4_frontier.tex:164 | main panel | `Its regret was 5.8--7.5 percentage points, against 0.16--0.20 for KGA and 0.03--0.80 for always-adapt.` | e11_frontier_real_grid.py |  |
| I025 | sec4_frontier.tex:164 | main panel | `The budget covered the realized residual on 93--97\% of all cells.` | group chain |  |
| I026 | sec4_frontier.tex:164 | main panel | `On 77, 148 and 34 of the committed cells it did not, and on 216 of those 259 the residual was in the direction that favors \ADAPT{}, so the absence of` | s1_frontier_commit_audit.py |  |
| I027 | sec4_frontier.tex:173 | main panel | `\addplot[color=red!70!orange, mark=*, mark size=1.5pt, thick] coordinates {(0.00,14.86) (0.02,9.49) (0.05,4.31) (0.10,0.28) (0.20,0.00)};` | e11_frontier_real_grid.py |  |
| I028 | sec4_frontier.tex:175 | main panel | `\addplot[color=blue!60!black, mark=square*, mark size=1.5pt, thick] coordinates {(0.00,13.89) (0.02,4.26) (0.05,0.32) (0.10,0.00) (0.20,0.00)};` | e11_frontier_real_grid.py |  |
| I029 | sec4_frontier.tex:177 | main panel | `\addplot[color=teal!80!black, mark=triangle*, mark size=1.5pt, thick] coordinates {(0.00,31.71) (0.02,9.44) (0.05,0.00) (0.10,0.00) (0.20,0.00)};` | group chain |  |
| I030 | sec4_frontier.tex:181 | main panel | `\addplot[color=red!70!orange, mark=*, mark size=1.5pt, thick] coordinates {(0.00,71.20) (0.02,61.94) (0.05,51.81) (0.10,41.53) (0.20,32.87)};` | e11_frontier_real_grid.py |  |
| I031 | sec4_frontier.tex:182 | main panel | `\addplot[color=blue!60!black, mark=square*, mark size=1.5pt, thick] coordinates {(0.00,84.07) (0.02,58.70) (0.05,45.97) (0.10,40.60) (0.20,30.93)};` | e11_frontier_real_grid.py |  |
| I032 | sec4_frontier.tex:183 | main panel | `\addplot[color=teal!80!black, mark=triangle*, mark size=1.5pt, thick] coordinates {(0.00,93.19) (0.02,51.06) (0.05,40.42) (0.10,35.74) (0.20,28.10)};` | group chain |  |
| I033 | sec4_frontier.tex:185 | main panel | `\caption{\rev{An accuracy-scale version of the frontier rule on 2,160 CIFAR-10-C cells per adapter, each scored with its corruption type held out, as ` | group chain |  |
| I034 | sec4_frontier.tex:185 | main panel | `Right: cells receiving any \ADAPT{} or \FREEZE{} decision.` | group chain |  |
| I035 | sec4_frontier.tex:185 | main panel | `Budgets declared from the other corruption types were 0.18--0.34; under them the rule abstained on 75--78\% of cells and made no wrong decision on the` | group chain |  |
| I036 | sec4_frontier.tex:185 | main panel | `Retrospective; details are in Supplementary Section~S20.12, and \ADAPT, \FREEZE{} and \ABSTAIN{} counts for every budget shown except 0.02 are in Supp` | group chain |  |
| I037 | sec6_kga.tex:9 | main panel | `On the CIFAR-10-C grid KGA and the accuracy-scale version of the rule (Section~\ref{sec:frontier-limits}) also never opposed each other, and that vers` | group chain |  |
| I055 | sec8_results.tex:26 | main panel | `\rev{For Tent and EATA the harm lies almost entirely at the mild severity: severity~1 accounts for 94\% and 98\% of the total accuracy loss from adapt` | group chain |  |
| I088 | sec8_results.tex:88 | main panel | `\rev{Table~\ref{tab:baselines}} also shows the main weakness of the interval gate on this panel.` | group chain |  |
| I089 | sec8_results.tex:88 | main panel | `Within a scoring fold the residual radius is a constant, so KGA is effectively a margin rule applied to the shared point prediction,` | group chain |  |
| I090 | sec8_results.tex:88 | main panel | `\rev{and a simple threshold comes close to it: a constant $\pm 0.02$ margin has slightly lower regret (0.15 against 0.18 percentage points), with one ` | e2_fixed_margin.py |  |
| I091 | sec8_results.tex:88 | main panel | `Across the six CIFAR-10-C and ImageNet-C panels that margin has lower regret than KGA on three and higher regret on three (Supplementary Section~S20.2` | e2_fixed_margin.py | yes |
| I092 | sec8_results.tex:90 | main panel | `\rev{The practical advantage of the calibrated radius is therefore narrow.` | group chain |  |
| I093 | sec8_results.tex:90 | main panel | `It sets the scale from held-out residuals without tuning on outcomes, which matters because the median radius ranges from 0.013 to 0.359 across those ` | e2_fixed_margin.py | yes |
| I094 | sec8_results.tex:90 | main panel | `It is not a better ranking of the cells: restricted to the same number of \ADAPT{} decisions, the point rule selects at least 98.8\% of the same CIFAR` | e9_matched_exposure_cost.py |  |
| I095 | sec8_results.tex:92 | main panel | `\rev{Under a loss that weights harm from accepted updates by $\lambda$ and forgone benefit by one, the point rule has the lower loss at $\lambda = 1$ ` | e9_matched_exposure_cost.py | yes |
| I096 | sec8_results.tex:92 | main panel | `On CIFAR-10-C, KGA has the lower loss only above $\lambda = 5.5$--$11.4$ in that table's per-seed study and above 2.3--7.5 in the pooled-seed study of` | e9_matched_exposure_cost.py | yes |
| I101 | sec8_results.tex:92 | main panel | `On the random-cell panels, against the $\pm 0.02$ margin, chosen after KGA's Tent radii were known, KGA has the higher loss at every $\lambda$ on CIFA` | group chain |  |
| I117 | sec8_results.tex:184 | main panel | `\rev{We crossed the factors in which this study differs from the primary panel of Table~\ref{tab:inclusion} on the same records (Supplementary Section` | group chain |  |
| I118 | sec8_results.tex:184 | main panel | `With everything else matched, holding out complete corruption types instead of random cells lowered inclusion by 25.1, 31.8 and 41.2 percentage points` | analyze_current_policy_cluster_inference.py; e1_coverage_factorial.py |  |
| I119 | sec8_results.tex:184 | main panel | `The radius hardly moved, while the prediction error on the unseen type grew three- to sixfold.` | analyze_current_policy_cluster_inference.py; e1_coverage_factorial.py |  |
| I120 | sec8_results.tex:184 | main panel | `By type, inclusion ranged from about 20--27\%, depending on the platform, to 96.7\% and was below 90\% for 16 of 18 candidate--type pairs (Supplementa` | analyze_current_policy_cluster_inference.py; e8_heldout_family_reliability.py |  |
| I121 | sec8_results.tex:184 | main panel | `Decision errors remained rare, with 5 wrong-direction commitments among about 2,900 missed cells, because the missed benefits were large; this is a pr` | analyze_current_policy_cluster_inference.py; e8_heldout_family_reliability.py |  |
| I124 | sec8_results.tex:184 | main panel | `\rev{, because the calibration partitions hold too few groups}.` | group chain |  |
| I144 | sec8_results.tex:234 | main panel | `Corruption type (radius from seen types) & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 50.5--60.7 & 5 / 4,219 & Table~\ref{tab:calibvalue}, Sup` | group chain |  |
| I161 | sec10_conclusion.tex:9 | main panel | `An accuracy-scale version of the rule was never wrong on CIFAR-10-C, but decided only 22--25\% of cells, with far higher regret than always-adapt; on ` | group chain | yes |
| I205 | suppB.tex:417 | main panel | `and it covered the residual on 93--97\% of cells` | e11_frontier_real_grid.py |  |
| I208 | suppC_F.tex:37 | main panel | `\leavevmode\rev{Accuracy-scale version of the rule on two grids (retrospective)} & \leavevmode\rev{Tables~\ref{tab:add-realgrid} and~S57; budget decla` | e11_frontier_real_grid.py | yes |
| I301 | suppR.tex:12 | main panel | `\caption{Interval inclusion (\%) at nominal 90\% when only the listed factor changes.` | group chain |  |
| I302 | suppR.tex:12 | main panel | `Entries are the mean [minimum, maximum] over ten split assignments; 2,160 CIFAR-10-C cells per candidate.` | group chain |  |
| I303 | suppR.tex:12 | main panel | `$^{\dagger}$Configuration of a published study: per-seed/250 trees/random cells is the primary panel, and pooled/100 trees/corruption types is the hel` | group chain |  |
| I304 | suppR.tex:12 | main panel | `The published split of the latter gives 60.69, 54.35 and 50.51 for Tent, EATA and SAR, which this replay reproduces exactly.}` | e1_coverage_factorial.py |  |
| I305 | suppR.tex:17 | main panel | `Holding out complete corruption types accounts for essentially the whole decline.` | group chain |  |
| I306 | suppR.tex:17 | main panel | `With pipeline, regressor and split assignment matched, moving from random cells to whole corruption types lowers inclusion by 25.1, 31.8 and 41.2 perc` | e1_coverage_factorial.py |  |
| I307 | suppR.tex:17 | main panel | `Averaged over the three hold-out designs, changing the regressor or the pipeline moves inclusion by at most 0.4 points, but these averages hide opposi` | group chain |  |
| I308 | suppR.tex:17 | main panel | `In each of the 12 matched configurations the corruption-type effect is between 24.8 and 43.8 points.` | group chain |  |
| I309 | suppR.tex:17 | main panel | `Holding out semantic groups instead of random cells lowers inclusion by at most 1.1 points in any configuration.` | group chain |  |
| I310 | suppR.tex:17 | main panel | `Single split assignments vary more, by up to 8.6 points.` | group chain |  |
| I311 | suppR.tex:19 | main panel | `The mean calibrated radius is almost the same under random-cell and corruption-type holdout (Tent 0.0237 and 0.0234; EATA 0.0185 and 0.0182; SAR 0.013` | e1_coverage_factorial.py |  |
| I312 | suppR.tex:19 | main panel | `The mean absolute error on scored cells rises from 0.0101 to 0.0315, from 0.0081 to 0.0349, and from 0.0061 to 0.0379.` | e1_coverage_factorial.py |  |
| I313 | suppR.tex:19 | main panel | `The radius cannot register an error increase that is absent from its calibration set.` | group chain |  |
| I314 | suppR.tex:19 | main panel | `This is a failure of exchangeability across corruption types, not an effect of model configuration.` | group chain |  |
| I315 | suppR.tex:19 | main panel | `The loss is uneven: in the published held-out configuration, Tent inclusion is 33.1\% on Gaussian noise and 94.2\% on JPEG compression.` | e8_heldout_family_reliability.py |  |
| I316 | suppR.tex:21 | main panel | `Decision errors changed much less than inclusion, because most missed cells have benefits far from zero.` | group chain |  |
| I317 | suppR.tex:21 | main panel | `Across all corruption-type configurations and splits, $\FAu$ was at most 0.0157, and mean regret was 0.21, 0.15 and 0.16 percentage points against 0.1` | e1_coverage_factorial.py |  |
| I318 | suppR.tex:21 | main panel | `This is an observation about these benchmark cells; an interval with 45--70\% inclusion carries no 90\% guarantee.` | group chain |  |
| I319 | suppR.tex:25 | main panel | `The median-radius margin row of Tables~\ref{tab:nine-rules} and~\ref{tab:nine-rules-err} does not use $\pm 0.02$.` | group chain |  |
| I320 | suppR.tex:25 | main panel | `For each corruption type it uses the median of KGA's own calibrated radii over the other corruption types, which equals 0.02417 for all six types.` | group chain |  |
| I321 | suppR.tex:25 | main panel | `The row is thus a smoothed version of KGA, not an independent threshold.` | group chain |  |
| I322 | suppR.tex:25 | main panel | `It does not reproduce KGA exactly either.` | group chain |  |
| I323 | suppR.tex:25 | main panel | `It gives 1,090/328/742 actions against 1,094/334/732, differs from KGA on 44 of the 2,160 cells, and makes one false \FREEZE{}` | group chain |  |
| I324 | suppR.tex:25 | main panel | `($\FFu = 0.0005$) where KGA makes none.` | group chain |  |
| I325 | suppR.tex:25 | main panel | `That cell has predicted benefit $-0.0247$, measured benefit $+0.0040$ and KGA radius 0.0267.` | group chain |  |
| I326 | suppR.tex:25 | main panel | `Regret is 0.184 against 0.179 percentage points; both round to 0.0018.` | group chain |  |
| I327 | suppR.tex:27 | main panel | `An actual constant margin of $\pm 0.02$ on the same predictions gives 1,116/367/677 actions, no false \ADAPT, one false \FREEZE{} and regret 0.154 per` | group chain |  |
| I328 | suppR.tex:27 | main panel | `It differs from KGA on 55 cells.` | group chain |  |
| I329 | suppR.tex:31 | main panel | `\caption{KGA radii and a constant $\pm 0.02$ margin applied to identical benefit predictions.` | group chain |  |
| I330 | suppR.tex:31 | main panel | `The CIFAR-10-C Tent row uses the published cells; the other rows are replays.}` | e2_fixed_margin.py |  |
| I333 | suppR.tex:38 | main panel | `First, residual calibration gives no general accuracy advantage over a constant margin.` | group chain |  |
| I334 | suppR.tex:38 | main panel | `The margin has lower regret on three of the six panels, by a large amount on ImageNet-C SAR, where only 9 calibration cells per fold, the minimum for ` | group chain | yes |
| I335 | suppR.tex:38 | main panel | `Second, no single margin suits every panel: median calibrated radii range from 0.013 to 0.359.` | group chain |  |
| I336 | suppR.tex:38 | main panel | `Third, the $\pm 0.02$ value was not set in advance: it was chosen to match the mean interval half-width that KGA had already produced on the Tent pane` | group chain |  |
| I337 | suppR.tex:38 | main panel | `The practical value of calibration is therefore narrower than automatic superiority: it sets the scale from held-out residuals for each candidate and ` | group chain |  |
| I339 | suppR.tex:141 | main panel | `Inclusion is below 90\% for 16 of the 18 candidate--type pairs and ranges from 26.7\% to 96.7\%.` | e8_heldout_family_reliability.py |  |
| I340 | suppR.tex:141 | main panel | `The lowest value, SAR on Gaussian noise, is not numerically stable: the same code gave 20.8\% on macOS, and 17--43\% over 100 seeds that only break ti` | group chain |  |
| I341 | suppR.tex:141 | main panel | `It is far below 90\% in every case.` | group chain |  |
| I342 | suppR.tex:141 | main panel | `The upper limit of the interval is below 90\% for 15 pairs.` | e8_heldout_family_reliability.py |  |
| I343 | suppR.tex:141 | main panel | `Calibration does not hold its nominal level on unseen corruption types (Figure~\ref{fig:add-family}).` | group chain |  |
| I344 | suppR.tex:150 | main panel | `Of the 849, 986 and 1,069 missed cells for Tent, EATA and SAR, only 1, 2 and 2 were wrong-direction commitments; 813, 970 and 1,057 were commitments i` | e8_heldout_family_reliability.py |  |
| I345 | suppR.tex:150 | main panel | `The reason is that the missed cells have large benefits: their median $\|B\|$ is 0.25--0.28, about ten to twenty times the radius, so an interval can mi` | e8_heldout_family_reliability.py |  |
| I346 | suppR.tex:150 | main panel | `Over all 2,160 cells per candidate, $\FAu$ was 0, 0.0005 and 0.0009.` | e8_heldout_family_reliability.py |  |
| I347 | suppR.tex:150 | main panel | `By type, false \ADAPT{} decisions occurred for two of the 18 candidate--type pairs: 0.28\% of cells for EATA on JPEG compression (95\% bootstrap inter` | e8_heldout_family_reliability.py |  |
| I348 | suppR.tex:150 | main panel | `Conditional on \ADAPT{}, the corresponding rates $\FAc$ are 0.67\% (1 of 149; 0--2.4\%) and 0.86\% (2 of 233; 0--2.3\%), and zero for the other 16 pai` | group chain |  |
| I349 | suppR.tex:150 | main panel | `False \FREEZE{} decisions occurred for two further pairs, at 0.28\% each (0--0.83\%).` | e8_heldout_family_reliability.py |  |
| I350 | suppR.tex:150 | main panel | `For the 14 pairs without an error the bootstrap interval is degenerate.` | group chain |  |
| I351 | suppR.tex:150 | main panel | `Taking the 36 semantic groups of a type as the independent units, zero affected groups gives a one-sided 95\% upper bound of 8.0\% on the share of gro` | group chain |  |
| I352 | suppR.tex:150 | main panel | `The counts are for one development split; Section~S23.7 gives ranges over 30 splits.` | group chain |  |
| I360 | suppR.tex:165 | main panel | `At equal exposure KGA has no advantage (Table~\ref{tab:add-cost}).` | group chain |  |
| I361 | suppR.tex:165 | main panel | `On CIFAR-10-C, at least 98.8\% of KGA's \ADAPT{} cells are among the $k$ highest predictions, and false-\ADAPT{} counts and regret are almost identica` | e9_matched_exposure_cost.py |  |
| I362 | suppR.tex:165 | main panel | `This is expected: within a fold the radius is constant, so KGA thresholds the same ranking.` | group chain |  |
| I363 | suppR.tex:165 | main panel | `KGA does not improve the ranking of candidate updates.` | group chain |  |
| I364 | suppR.tex:165 | main panel | `What it supplies is a rule for where to stop.` | group chain |  |
| I365 | suppR.tex:167 | main panel | `With equal weights ($\lambda = 1$) the unrestricted point rule has lower loss on all nine panels, and always-adapt remains better than KGA for CIFAR-1` | e9_matched_exposure_cost.py | yes |
| I366 | suppR.tex:167 | main panel | `KGA has the lower loss only when a harmful update is weighted more heavily than a missed beneficial one: above $\lambda^{*} = 5.5$--$11.4$ on CIFAR-10` | e9_matched_exposure_cost.py | yes |
| I368 | suppR.tex:167 | main panel | `Section~S23.12 gives intervals for the weighted losses.` | group chain |  |
| I369 | suppR.tex:167 | main panel | `KGA is therefore a reasonable choice when harmful updates are several times more costly than missed gains, and a poor one when the two are symmetric.` | group chain |  |
| I370 | suppR.tex:169 | main panel | `Against the constant $\pm 0.02$ margin of Section~\ref{sec:add-margin}, KGA has higher loss at every $\lambda$ on CIFAR-10-C Tent, lower loss at every` | group chain | yes |
| I371 | suppR.tex:169 | main panel | `With corruption types held out, the corresponding values are 26 for Tent and 2.8 for EATA, and KGA has the lower loss throughout for SAR.` | group chain |  |
| I372 | suppR.tex:240 | main panel | `The margin is informative without being a copy of the benefit: its correlation with the measured benefit is 0.78--0.79 for all three candidates and va` | group chain |  |
| I373 | suppR.tex:240 | main panel | `Under the declared budgets, 0.18 to 0.34, the accuracy-scale rule issued 485, 542 and 475 \ADAPT{} decisions for Tent, EATA and SAR and no \FREEZE{} d` | e11_frontier_real_grid.py |  |
| I374 | suppR.tex:240 | main panel | `It thus committed on 22--25\% of cells, all at severity 5 and all in the correct direction, and abstained on the rest.` | group chain |  |
| I375 | suppR.tex:240 | main panel | `The budgets covered the realized residual in 96.4\%, 93.1\% and 97.1\% of all cells.` | e11_frontier_real_grid.py |  |
| I376 | suppR.tex:240 | main panel | `On 77, 148 and 34 of the committed cells they did not.` | s1_frontier_commit_audit.py |  |
| I377 | suppR.tex:240 | main panel | `On 216 of those 259 cells the residual was in the direction that favours \ADAPT.` | group chain |  |
| I378 | suppR.tex:240 | main panel | `The absence of wrong decisions is therefore an observation on this grid and not a guarantee.` | group chain |  |
| I379 | suppR.tex:242 | main panel | `The abstentions are costly.` | group chain |  |
| I380 | suppR.tex:242 | main panel | `The regret of the accuracy-scale rule was 6.11, 5.84 and 7.47 percentage points, against 0.20, 0.16 and 0.18 for KGA and 0.80, 0.33 and 0.03 for alway` | e11_frontier_real_grid.py |  |
| I381 | suppR.tex:244 | main panel | `With $\beta^{\mathrm{b}} = 0$ the rule commits on most cells and 13.9--31.7\% of all cells receive a wrong decision.` | e11_frontier_real_grid.py |  |
| I382 | suppR.tex:244 | main panel | `They vanish before the budget covers every residual (for EATA at $\beta^{\mathrm{b}} = 0.10$, which covers 68.9\% of cells), so the absence of errors ` | e11_frontier_real_grid.py |  |
| I383 | suppR.tex:246 | main panel | `The accuracy-scale rule and KGA never commit in opposite directions under the declared budget.` | group chain |  |
| I384 | suppR.tex:246 | main panel | `KGA commits on about two and a half to three times as many cells and has far lower regret, with one to three wrong decisions.` | e11_frontier_real_grid.py |  |
| I385 | suppR.tex:246 | main panel | `The KGA rows of Table~\ref{tab:add-realgrid} are refitted within each stream seed on the same five development types as the accuracy-scale rule, so th` | group chain |  |
| I386 | suppR.tex:246 | main panel | `The accuracy-scale rule allows for the whole declared budget and pays for it with abstention, and its sufficiency is conditional on that budget.` | group chain |  |
| I387 | suppR.tex:246 | main panel | `KGA relies on exchangeability, and its intervals reached only 47--63\% inclusion on these held-out types.` | group chain |  |
| I408 | suppN.tex:38 | main panel | `Section~\ref{sec:add-realgrid} differs in that its budget is the largest of five held-out-type percentiles, which is why it covered 93--97\% of cells ` | group chain |  |
| I609 | tab_e1.tex:5-8, 10-13, 15-18 (S34) | main panel | `Tent & Per seed & 250 trees, 0.8 & 90.9 [89.9, 91.5]$^{\dagger}$ & 89.8 [88.4, 91.2] & 65.9 [63.2, 68.1] \\` | e1_coverage_factorial.py; written by revision_r1/make_tables.py |  |
| I610 | tab_e2.tex:7-9 (S35) | main panel | `CIFAR-10-C Tent & 2160 & 0.024 & 1094/334/732 & 0 & 0 & 0.179 & 1116/367/677 & 0 & 1 & 0.154 \\` | e2_fixed_margin.py; written by revision_r1/make_tables.py | yes |
| I611 | tab_e8.tex:5-10, 12-17, 19-24 (S41) | main panel | `Tent & contrast & 49.2 [33.3, 65.0] & 0.0716 & 0.0200 & 180/76 & 0 & 0 \\` | e8_heldout_family_reliability.py; written by revision_r1/make_tables.py |  |
| I612 | fig_e8.tex:2-4 (Figure S2) | main panel | `\addplot[only marks, color=red!70!orange, mark=*, mark size=1.7pt, error bars/.cd, y dir=both, y explicit] coordinates {(0.82,49.2) +- (0,15.8) -= (0,` | e8_heldout_family_reliability.py; points printed by build/fig_coordinates.py |  |
| I613 | tab_e9.tex:7-9, 11-13 (S42) | main panel | `CIFAR-10-C Tent & 1094 & 0 & 0 & 0.18 & 0.18 & 1470 & 89 & 0.04 & 0.13 & 0.47 & 0.18 & 0.18 & 7.3 \\` | e9_matched_exposure_cost.py; written by revision_r1/make_tables.py | yes |
| I614 | tab_e11.tex:5-10, 12-17, 19-24 (S46) | main panel | `Tent & Accuracy-scale rule, $\beta^{\mathrm{b}}$ = declared (0.22--0.34) & 96.4 & 485/0/1675 & 0 & 0 & 6.11 & 57.0 \\` | e11_frontier_real_grid.py; written by revision_r1/make_tables.py |  |

## Group `rules`: 64 rows

Scripts: revision_r4 rule_comparison.py; r5 s8, s11, s15.

| Id | Place | Panel | Locating quotation | Script | Mixed |
|---|---|---|---|---|---|
| I002 | main.tex:69 | main panel | `In the reported folds it made 0, 0 and 1 false adaptations per 2,160 cells; its point predictor made 88, 70 and 142 at lower regret.` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py; rule_comparison.py |  |
| I009 | sec1_intro.tex:30 | main panel | `For all three it also had lower regret than four simple gates that we implemented (Section~\ref{sec:baselines}), but it was fitted on labeled cells of` | group chain |  |
| I010 | sec1_intro.tex:31 | main panel | `\item \rev{\textbf{The interval is a conservative threshold, not a better ranking.}` | group chain |  |
| I011 | sec1_intro.tex:31 | main panel | `In the reported folds KGA made 0, 0 and 1 false adaptations for Tent, EATA and SAR in 2,160 CIFAR-10-C cells each; counts vary slightly with the folds` | group chain |  |
| I012 | sec1_intro.tex:31 | main panel | `A point rule on the same predictions made 88, 70 and 142, but had lower regret on every CIFAR-10-C and ImageNet-C panel.` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py; rule_comparison.py | yes |
| I013 | sec1_intro.tex:31 | main panel | `KGA is preferable only when a harmful update is weighted several times more than a missed gain (Section~\ref{sec:baselines}).}` | group chain |  |
| I081 | sec8_results.tex:84 | main panel | `\rev{On all six CIFAR-10-C and ImageNet-C panels the point rule had lower regret and more false adaptations than KGA; on CIFAR-10-C the interval reduc` | rule_comparison.py | yes |
| I082 | sec8_results.tex:86 | main panel | `\rev{On CIFAR-10-C, KGA had lower regret than each of four simple gates (confidence, entropy, drift and ATC-style accuracy estimation) for all three c` | group chain |  |
| I084 | sec8_results.tex:86 | main panel | `No gap between KGA and the closest gate is resolved (0.18 against 0.35 percentage points for Tent, 0.16 against 0.20 for EATA and 0.17 against 0.38 fo` | rule_comparison.py |  |
| I085 | sec8_results.tex:86 | main panel | `The confidence, entropy and ATC-style gates made 113 to 541 false adaptations for Tent and EATA, where KGA made none, and none for SAR, where KGA made` | rule_comparison.py |  |
| I086 | sec8_results.tex:86 | main panel | `On ImageNet-C, KGA was ahead for Tent by a single decision and behind at least one gate for EATA and SAR; with each gate adapting on as many cells as ` | s1_frontier_commit_audit.py; s15_gates_matched_exposure.py | yes |
| I087 | sec8_results.tex:86 | main panel | `Two other rules had lower regret than KGA and more false adaptations: one built on our port of the AETTA estimator, on each of three independently tra` | group chain |  |
| I097 | sec8_results.tex:92 | main panel | `In the pooled-seed study every CIFAR-10-C interval for KGA against the point rule includes zero at the primary weight of 5.` | group chain |  |
| I098 | sec8_results.tex:92 | main panel | `At weight 20 KGA with the scaled radius is lower by 0.94, 0.30 and 0.58 percentage points for Tent, EATA and SAR, but for each the percentile-bootstra` | group chain |  |
| I099 | sec8_results.tex:92 | main panel | `With the constant radius, which the primary results use, the same holds for Tent only (Supplementary Section~S23.12).` | group chain |  |
| I100 | sec8_results.tex:92 | main panel | `On the same records, and again in retrospect, a cost-weighted gate that adapts when the prediction exceeds $(\lambda-1)/(\lambda+1)$ times the scaled ` | group chain | yes |
| I164 | sec10_conclusion.tex:11 | main panel | `Its point predictor made 88, 70 and 142, yet had lower regret on every grid panel, so the interval pays only if harm counts several times a missed gai` | replay_cifar_current_arithmetic.py, evaluate_task3_decision_rules.py; rule_comparison.py | yes |
| I200 | suppB.tex:397 | main panel | `Scoring the saved decisions of the two rules against the current Protocol~B KGA policy on the same 2,160 cells gives mean regrets of 0.0088 for the ''` | group chain |  |
| I201 | suppB.tex:397 | main panel | `Under the convention $G_b = R_b - R_{\text{KGA}}$ (positive values favor KGA), the gaps for Tent are $+0.706$ percentage points for the ''POEM-style''` | group chain |  |
| I202 | suppB.tex:397 | main panel | `For EATA they are $+0.224$ ($[0.035, 0.390]$) and $+0.074$ ($[-0.088, 0.201]$); the second interval includes zero.}` | group chain |  |
| I367 | suppR.tex:167 | main panel | `These values are for the per-seed fits of Table~\ref{tab:add-cost}; in the pooled-seed study of Table~11 of the main text the CIFAR-10-C range is 2.3-` | group chain |  |
| I474 | suppN2.tex:8 | main panel | `\caption{Nine decision rules on CIFAR-10-C.` | group chain |  |
| I475 | suppN2.tex:8 | main panel | `False \ADAPT{} has $B \le 0$ and false \FREEZE{} has $B \ge 0$.` | group chain |  |
| I476 | suppN2.tex:8 | main panel | `Intervals are 95\% percentile bootstrap intervals that resample the six corruption types, with actions and thresholds held fixed; an end printed as 0.` | group chain |  |
| I477 | suppN2.tex:8 | main panel | `The point rule and the median-radius margin gate use KGA's own predictions.` | group chain |  |
| I479 | suppN2.tex:20 | main panel | `On CIFAR-10-C KGA had lower regret than each of the four external gates for all three candidates (Table~\ref{tab:fur-rules-cifar}).` | rule_comparison.py |  |
| I480 | suppN2.tex:20 | main panel | `The interval against the closest gate excludes zero for Tent (ATC-style, 0.35 against 0.18 points; difference 0.17, interval 0.01 to 0.35) and barely ` | group chain |  |
| I481 | suppN2.tex:20 | main panel | `The confidence, entropy and ATC-style gates made 541, 537 and 240 false adaptations for Tent and 243, 240 and 113 for EATA, where KGA made none; for S` | rule_comparison.py |  |
| I482 | suppN2.tex:20 | main panel | `On identical predictions the point rule had lower regret than KGA on all six panels, with a bootstrap interval that includes zero only for ImageNet-C ` | group chain | yes |
| I483 | suppN2.tex:20 | main panel | `A threshold on the drop in prediction balance, with sign and value chosen on the other corruption types after the fact, also had lower regret than KGA` | group chain |  |
| I484 | suppN2.tex:22 | main panel | `The drift gate never adapts on CIFAR-10-C Tent and EATA or on ImageNet-C Tent, so lower regret than that gate means no more there than lower regret th` | rule_comparison.py | yes |
| I485 | suppN2.tex:22 | main panel | `KGA is scored here on corruption types that it was trained on; with the radius taken from held-out types its regret is above that of the ATC-style gat` | group chain |  |
| I486 | suppN2.tex:24 | main panel | `In the comparison above each rule decides how often it adapts.` | group chain |  |
| I487 | suppN2.tex:24 | main panel | `In a second comparison each simple gate adapts on as many cells as KGA did in its stored decisions, namely on the $k$ cells that its signal ranks high` | group chain |  |
| I488 | suppN2.tex:24 | main panel | `Ranking all scored cells and taking the top $k$ is a diagnostic of how a signal orders the cells; it is not a rule that could be deployed without a th` | group chain |  |
| I489 | suppN2.tex:24 | main panel | `On the three CIFAR-10-C panels ($k = 1{,}094$, 1,207 and 1,430 for Tent, EATA and SAR), on ImageNet-C Tent ($k = 1$) and on ImageNet-C EATA ($k = 107$` | s15_gates_matched_exposure.py | yes |
| I490 | suppN2.tex:24 | main panel | `Among these regret gaps only those to the drift gate on CIFAR-10-C exclude zero under both a bootstrap and a $t$ interval, over the six corruption typ` | group chain | yes |
| I491 | suppN2.tex:24 | main panel | `They are weak evidence for KGA, because the drift gate adapts where the KL divergence is low, whereas the benefit rises with it on these panels.` | group chain |  |
| I511 | suppN2.tex:80 | main panel | `\caption{Weighted loss at harm weights $w = 1$, 5 and 20 (top, in percentage points) and break-even weights above which KGA has the lower loss than th` | group chain |  |
| I512 | suppN2.tex:80 | main panel | `Losses are from the pooled-seed study behind Table~11 of the main text, corruption type held out, whose primary weight is 5.` | group chain |  |
| I513 | suppN2.tex:80 | main panel | `Intervals are 95\% percentile bootstrap intervals that resample corruption types (six on CIFAR-10-C, three on ImageNet-C). ''None'' means that the poi` | group chain | yes |
| I514 | suppN2.tex:85 | main panel | `At the primary harm weight of 5 every CIFAR-10-C interval of either kind for KGA against the point rule includes zero; at weight 20 the point rule's l` | group chain |  |
| I515 | suppN2.tex:85 | main panel | `The $t$ intervals over the six types include zero for all of these weight-20 differences (for the scaled radius, Table~\ref{tab:fur-few-clusters}).` | group chain |  |
| I516 | suppN2.tex:85 | main panel | `The break-even weights on CIFAR-10-C were 2.3--7.5 in this study and 5.5--11.4 in the per-seed study of Table~\ref{tab:add-cost}; on ImageNet-C, in th` | e9_matched_exposure_cost.py | yes |
| I517 | suppN2.tex:87 | main panel | `A margin tuned at the same weight is a closer competitor than the point rule: at weight 20 its loss was lower than that of KGA with the scaled radius ` | group chain |  |
| I518 | suppN2.tex:87 | main panel | `Table~\ref{tab:fur-cost-weighted} in Section~\ref{prop:passa-t1-sec} reports, on the same records, a gate whose threshold is a fraction of KGA's radiu` | group chain |  |
| I594 | suppT.tex:219 | main panel | `On CIFAR-10-C, with the corruption type held out, the gate with the scaled radius had a lower weighted loss than the point rule and than KGA with eith` | group chain |  |
| I595 | suppT.tex:219 | main panel | `At weight 5 its loss was 0.089, 0.059 and 0.051 points for Tent, EATA and SAR, against 0.287, 0.108 and 0.168 for the point rule.` | s11_cost_weighted_rule.py |  |
| I596 | suppT.tex:219 | main panel | `It was also below the tuned margin, except for SAR at weight 5 (0.051 against 0.047).` | s11_cost_weighted_rule.py |  |
| I597 | suppT.tex:219 | main panel | `None of these differences excludes zero under both kinds of interval, and at weight 20 the gain over KGA with the same radius was only 0.003 to 0.032 ` | s11_cost_weighted_rule.py |  |
| I598 | suppT.tex:219 | main panel | `The gate with the constant radius was below the point rule in all six cases, but at weight 20 it was above KGA with the scaled radius for all three ca` | group chain |  |
| I599 | suppT.tex:219 | main panel | `For EATA and SAR the gate had a higher loss than the point rule at both weights with either radius; for SAR both intervals exclude zero, against the g` | group chain |  |
| I600 | suppT.tex:219 | main panel | `For Tent the gate with the scaled radius was below the point rule at both weights (resolved at weight 20 only), but at weight 5 it was above KGA with ` | group chain |  |
| I601 | suppT.tex:223 | main panel | `\caption{A cost-weighted gate at harm weights $w = 5$ and 20, on the cells, predictions and radii of Table~\ref{tab:fur-harm-weights}` | group chain |  |
| I602 | suppT.tex:223 | main panel | `(corruption type held out; 2,160 cells per candidate on CIFAR-10-C and 135 on ImageNet-C).` | group chain | yes |
| I603 | suppT.tex:223 | main panel | `The gate adapts if the predicted benefit exceeds $r\,(w-1)/(w+1)$, where $r$ is the KGA radius, and otherwise keeps the frozen model; the factor is $2` | group chain |  |
| I604 | suppT.tex:223 | main panel | `Top: weighted loss in percentage points (pp), the mean over cells of $w\max(-B,0)$ if the rule adapts and $\max(B,0)$ if it does not, with $B$ the mea` | group chain |  |
| I605 | suppT.tex:223 | main panel | `Bottom: loss of the point rule minus loss of the gate with the scaled radius, so a positive difference means that the gate has the lower loss.` | group chain |  |
| I606 | suppT.tex:223 | main panel | `Both 95\% intervals, a percentile bootstrap and a Student $t$ interval, are over the units counted in the third column: the six corruption types on CI` | group chain | yes |
| I607 | suppT.tex:223 | main panel | `On CIFAR-10-C no difference between the gate, with either radius, and the point rule, either KGA gate or the tuned margin excludes zero under both kin` | group chain |  |
| I608 | suppT.tex:223 | main panel | `The rule was chosen with the losses of the other rules known, and its worst-case optimality for a declared budget does not carry over to a conformal r` | group chain |  |
| I621 | tab_n11.tex:5-16, 18-29, 31-42 (S58) | main panel | `\multicolumn{6}{l}{\emph{Tent (2,160 cells, 721 without benefit)}} \\` | rule_comparison.py; written by revision_r5_paper_support/make_tables.py |  |
| I624 | tab_n17.tex:8-16, 37-40 (first three value columns) (S64) | main panel | `CIFAR-10-C Tent & 1 & 0.215 & 0.142 & 0.075 & 0.082 & 0.798 & 12.394 & $-0.141$ [$-0.308$, $+0.008$] & $-0.067$ [$-0.205$, $+0.034$] \\` | s8_other_panels_and_corrections.py; per-seed break-even rows from e9; written by revision_r5_paper_support/make_tables.py | yes |
| I628 | tab_n21.tex:8-13, 31-36 (S68) | main panel | `CIFAR-10-C Tent & 5 & 0.124 (1,197/4) & 0.089 (1,239/6) & 0.287 (1,529/165) & 0.215 (1,073/0) & 0.143 (1,180/1) & 0.226 (1,083/4) \\` | s11_cost_weighted_rule.py; written by revision_r5_paper_support/make_tables.py | yes |

## Group `unseen_types`: 115 rows

Scripts: r5 s5, s9, s7, s10, s12.

| Id | Place | Panel | Locating quotation | Script | Mixed |
|---|---|---|---|---|---|
| I004 | main.tex:69 | main panel | `A radius from held-out corruption types restored 88--92\% pooled inclusion without false adaptations, but regret exceeded the ATC-style gate and, for ` | group chain |  |
| I017 | sec1_intro.tex:33 | main panel | `\item \rev{\textbf{A radius from corruption types held out of the fit restored pooled inclusion, at a cost in regret.}` | group chain |  |
| I018 | sec1_intro.tex:33 | main panel | `On an unseen CIFAR-10-C type inclusion was then 88--92\% (50--100\% by type) and KGA made no false adaptation, but its regret exceeded that of always-` | group chain |  |
| I019 | sec1_intro.tex:33 | 15-type grid | `A second, exploratory grid is reported in Supplementary Section~S23.11.}` | group chain |  |
| I045 | sec8_results.tex:7 | main panel | `\rev{KGA made no false adaptation for Tent and EATA and one for SAR.` | group chain |  |
| I046 | sec8_results.tex:7 | main panel | `These counts are for the reported fold assignment; over 100 alternatives KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for` | s5_fold_assignment_sensitivity.py |  |
| I047 | sec8_results.tex:7 | main panel | `If corruption types are independent draws, zero in six types (Tent and EATA) is still compatible, at one-sided 95\% confidence, with up to 39.3\% of t` | group chain |  |
| I083 | sec8_results.tex:86 | main panel | `KGA was fitted on labeled cells that include the scored corruption types; with the radius taken from held-out types (Section~\ref{sec:calib-value}), i` | group chain |  |
| I126 | sec8_results.tex:186 | main panel | `\rev{On the six-type grid, taking the radius from residuals on corruption types held out of the fit gave pooled inclusion of 88.1, 88.1 and 91.7\% on ` | s7_unseen_type_designs.py |  |
| I127 | sec8_results.tex:186 | main panel | `Its regret rose to 0.58, 0.85 and 1.35 percentage points, above the ATC-style gate for all three candidates (none resolved), below always-adapt for Te` | s7_unseen_type_designs.py |  |
| I128 | sec8_results.tex:186 | 15-type grid | `On an exploratory grid of 15 corruption types the same design had lower regret than both fixed policies for Tent (resolved) and SAR (not resolved agai` | s7_unseen_type_designs.py |  |
| I129 | sec8_results.tex:186 | 15-type grid | `Results favorable to KGA were sought in that campaign, its SAR configuration is not the reference one, and according to the project's records KGA had ` | group chain |  |
| I130 | sec8_results.tex:188 | both | `\rev{With the type held out, the point rule had lower regret than KGA, both fixed policies and each of the four gates on both grids for all three cand` | s7_unseen_type_designs.py; s12_interval_value_by_type.py |  |
| I131 | sec8_results.tex:188 | both | `The interval buys fewer false adaptations (Supplementary Table~S66).` | group chain |  |
| I132 | sec8_results.tex:188 | both | `On the six types the point rule made them on 4.7, 3.0 and 6.3\% of cells for Tent, EATA and SAR, and on 11.9, 6.1 and 17.8\% of the cells of its worst` | s12_interval_value_by_type.py |  |
| I133 | sec8_results.tex:188 | both | `KGA with the radius from held-out types adapts on a subset of the same cells and made none on any type (reduction resolved for Tent and EATA, not for ` | group chain |  |
| I134 | sec8_results.tex:188 | main panel | `The point prediction had the wrong sign on only 7.9, 6.7 and 9.6\% of the six-type cells; KGA abstains more often because its interval must cover the ` | s12_interval_value_by_type.py |  |
| I138 | sec8_results.tex:216 | main panel | `The radius from held-out types is a leave-one-type-out cross-validation without the exact guarantee of split conformal prediction; its inclusion range` | group chain |  |
| I145 | sec8_results.tex:235 | main panel | `Corruption type, radius from held-out types & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 88.1--91.7 & 0 / 2,655 & Suppl.\ Table~S61 \\` | group chain |  |
| I166 | sec10_conclusion.tex:11 | main panel | `A radius from types outside the fit restored pooled inclusion to 88--92\% without false adaptations, with regret above the ATC-style gate and, for EAT` | group chain |  |
| I170 | suppB.tex:183 | main panel | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for Tent (none in 71\% of them), 0 to 1 for EATA (none in 92\%) and 0 to 1 for SAR ` | s5_fold_assignment_sensitivity.py |  |
| I209 | suppC_F.tex:38 | main panel | `50.5--60.7\% on corruption types (88.1--91.7\% with the radius from held-out types)` | group chain |  |
| I213 | suppC_F.tex:67 | main panel | `\rev{All grid counts in Table~\ref{tab:exposure} are for the reported assignment of cells to folds.` | group chain |  |
| I214 | suppC_F.tex:67 | main panel | `Over 100 alternative assignments KGA made 0 to 3 false adaptations for CIFAR-10-C Tent (none in 71\% of them), 0 to 1 for EATA (none in 92\%) and 0 to` | s5_fold_assignment_sensitivity.py |  |
| I230 | suppC_F.tex:137 | main panel | `KGA made 0 to 3 false adaptations for Tent, 0 to 1 for EATA` | s5_fold_assignment_sensitivity.py |  |
| I331 | suppR.tex:36 | main panel | `The KGA counts in Table~\ref{tab:add-margin} belong to one assignment of cells to cross-fitting folds.` | group chain |  |
| I332 | suppR.tex:36 | main panel | `Over 100 alternative assignments KGA made 0 to 3 false adaptations on CIFAR-10-C for Tent (none in 71\% of them), 0 to 1 for EATA (none in 92\%) and 0` | s5_fold_assignment_sensitivity.py |  |
| I456 | suppN.tex:192 | main panel | `on all six grid panels under 100 (CIFAR-10-C) or 400 (ImageNet-C) other assignments` | s5_fold_assignment_sensitivity.py | yes |
| I459 | suppN.tex:203 | main panel | `\caption{The six grid panels under other fold assignments of the canonical pipeline.` | s5_fold_assignment_sensitivity.py | yes |
| I460 | suppN.tex:203 | main panel | `The intervals in the lower part are for regret averaged over assignments: 95\% percentile bootstrap, 10,000 resamples of whole conditions pooled over ` | group chain | yes |
| I462 | suppN.tex:208 | main panel | `On CIFAR-10-C, KGA had lower regret than both fixed policies in all 100 assignments for Tent and EATA, and higher regret than always-adapt in all 100 ` | s5_fold_assignment_sensitivity.py |  |
| I463 | suppN.tex:208 | main panel | `The averaged difference from always-adapt excludes zero under both resampling units for Tent (in favour of KGA) and SAR (against KGA).` | group chain |  |
| I464 | suppN.tex:208 | main panel | `For EATA it excludes zero over conditions but not over the six corruption types.` | group chain |  |
| I465 | suppN.tex:208 | main panel | `A Student $t$ interval over the six types also excludes zero for Tent but not for SAR (Section~\ref{sec:fur-few-clusters}).` | group chain |  |
| I466 | suppN.tex:208 | both | `The point rule had lower mean regret and more false adaptations than KGA on all six panels.` | group chain | yes |
| I467 | suppN.tex:210 | main panel | `The absence of false adaptations is a property of single assignments and not of a panel.` | group chain |  |
| I468 | suppN.tex:210 | main panel | `On CIFAR-10-C, KGA made 0 to 3 false adaptations for Tent (none in 71\% of assignments), 0 to 1 for EATA (92\%) and 0 to 1 for SAR (85\%); on ImageNet` | s5_fold_assignment_sensitivity.py | yes |
| I469 | suppN.tex:210 | main panel | `Mean inclusion was 90.4\% on all three CIFAR-10-C panels, that is, about 90\% and not at least 90\%.` | group chain |  |
| I472 | suppN.tex:218 | main panel | `The stored values are reproduced exactly only with the pinned library versions; with scikit-learn 1.9.0, used for the other assignments, four of the s` | group chain | yes |
| I478 | suppN2.tex:8 | main panel | `KGA's counts belong to the stored fold assignment; over 100 other assignments it made 0 to 3 false adaptations for Tent and 0 to 1 for EATA and for SA` | rule_comparison.py |  |
| I492 | suppN2.tex:45 | both | `Tables~\ref{tab:fur-type-six} and~\ref{tab:fur-type-fifteen} compare four ways of calibrating the radius on the six-type CIFAR-10-C grid and on a seco` | group chain |  |
| I493 | suppN2.tex:45 | main panel | `D2 is not a reproduction of the published held-out-type analysis, whose inclusion was 50.5--60.7\% (Table~12 of the main text): here the other types' ` | s7_unseen_type_designs.py |  |
| I494 | suppN2.tex:58 | 15-type grid | `\caption{Unseen corruption types on the 15-type CIFAR-10-C grid.` | group chain |  |
| I495 | suppN2.tex:58 | 15-type grid | `Rows, columns and signs as in Table~\ref{tab:fur-type-six}; intervals resample the 15 corruption types.` | group chain |  |
| I496 | suppN2.tex:58 | 15-type grid | `The grid comes from an exploratory campaign, and its SAR configuration is not the reference one (Section~\ref{sec:fur-type-radius}).` | group chain |  |
| I497 | suppN2.tex:63 | main panel | `On the six-type grid D3 gave a pooled inclusion of 88.1\%, 88.1\% and 91.7\% for Tent, EATA and SAR, but 50--100\% by type, with contrast the lowest f` | s7_unseen_type_designs.py |  |
| I498 | suppN2.tex:63 | main panel | `The cost was regret: 0.58, 0.85 and 1.35 points against 0.18, 0.16 and 0.17 under D1, which is below always-adapt for Tent by 0.22 (interval $-0.74$ t` | s7_unseen_type_designs.py |  |
| I499 | suppN2.tex:63 | 15-type grid | `On the 15-type grid pooled inclusion under D3 was 89.9\%, 89.9\% and 90.7\% (34--100\% by type), with no false adaptation and two false freezes (SAR);` | group chain |  |
| I500 | suppN2.tex:63 | main panel | `On the six-type grid, KGA under D3 had higher regret than the ATC-style gate for all three candidates (the bootstrap interval includes zero for Tent o` | group chain |  |
| I501 | suppN2.tex:63 | 15-type grid | `On the 15-type grid it had higher regret than those three gates for EATA, with both kinds of interval excluding zero.` | group chain |  |
| I502 | suppN2.tex:63 | 15-type grid | `For SAR it had lower regret than all four gates, but only the bootstrap interval against the drift gate, which never adapts, excludes zero, and its $t` | group chain |  |
| I503 | suppN2.tex:63 | 15-type grid | `For Tent it had lower regret than all four with every interval of both kinds excluding zero, but there the gates adapt on all or all but one cell, or ` | group chain |  |
| I504 | suppN2.tex:63 | both | `A tuned threshold on the drop in prediction balance had lower regret than KGA under D3 on five of the six panels, all but 15-type SAR, with bootstrap ` | group chain | yes |
| I505 | suppN2.tex:63 | both | `The point rule with the type held out, which is KGA's own predictor without the interval, had lower regret than KGA, both fixed policies and each exte` | group chain | yes |
| I506 | suppN2.tex:63 | 15-type grid | `The $t$ intervals for the point rule exclude zero throughout for Tent and EATA on the 15-type grid.` | group chain |  |
| I507 | suppN2.tex:63 | both | `Elsewhere they include zero against KGA for six-type Tent and EATA and 15-type SAR, against the ATC-style gate for six-type Tent, and for SAR against ` | group chain |  |
| I508 | suppN2.tex:65 | 15-type grid | `The 15-type grid belongs to an exploratory campaign over nine named datasets in which results favourable to the method were being sought and whose pro` | group chain |  |
| I509 | suppN2.tex:65 | both | `Six or 15 types that are not a random sample give coarse intervals, and D3 also fits its final predictor on more cells than D2, so the two differ in m` | group chain |  |
| I510 | suppN2.tex:65 | both | `Section~\ref{sec:fur-heldout-more} breaks the false adaptations on both grids down by corruption type and sets them against the regret that the interv` | group chain |  |
| I519 | suppN2.tex:96 | both | `\caption{Percentile bootstrap and Student $t$ intervals over corruption types for the main CIFAR-10-C contrasts.` | group chain |  |
| I520 | suppN2.tex:96 | main panel | `The $t$ interval is the mean of the $k$ type-level gaps $\pm\, t_{k-1,\,0.975}$ standard errors.` | group chain |  |
| I521 | suppN2.tex:96 | main panel | `The bootstrap intervals against the fixed policies in the first group are those of Table~S20; Table~\ref{tab:fur-rules-cifar} used another bootstrap s` | group chain |  |
| I522 | suppN2.tex:96 | main panel | `The last group is the scikit-learn 1.8.0 refit of Table~\ref{tab:fur-harm-weights}.` | group chain |  |
| I523 | suppN2.tex:101 | both | `Both intervals exclude zero for KGA against always-freeze for all three candidates on the six-type grid, with random cells and with the radius from he` | s10_few_cluster_intervals.py |  |
| I524 | suppN2.tex:101 | both | `They also do so for Tent against always-adapt and the confidence and entropy gates with random cells, and for Tent against always-adapt and the ATC-st` | group chain |  |
| I525 | suppN2.tex:101 | main panel | `The drift gate never adapts for Tent and EATA, so its rows there repeat always-freeze.` | group chain |  |
| I526 | suppN2.tex:101 | both | `Against KGA, both exclude zero for SAR relative to always-adapt on the six-type grid with the radius from held-out types, where the $t$ interval only ` | group chain |  |
| I527 | suppN2.tex:101 | both | `Only the bootstrap interval excludes zero for Tent against the ATC-style gate and for SAR against every gate with random cells, for SAR against always` | group chain |  |
| I528 | suppN2.tex:101 | main panel | `Neither interval excludes zero for EATA against always-adapt or against the confidence, entropy and ATC-style gates with random cells, or for any cand` | group chain |  |
| I529 | suppN2.tex:103 | main panel | `A count of zero false adaptations also rests on few clusters.` | group chain |  |
| I530 | suppN2.tex:103 | both | `In the stored fold assignment KGA made at least one false adaptation in none of the six corruption types for Tent and EATA and in one for SAR; with th` | group chain |  |
| I531 | suppN2.tex:103 | both | `If corruption types are treated as independent draws, no false adaptation in any of six types is still compatible, at one-sided 95\% confidence, with ` | group chain |  |
| I532 | suppN2.tex:103 | main panel | `This bound does not apply to SAR in the stored assignment.` | group chain |  |
| I533 | suppN2.tex:111 | main panel | `Table~\ref{tab:fur-interval-value} counts the false adaptations of the designs of Section~\ref{sec:fur-type-radius} by corruption type, with the score` | group chain |  |
| I534 | suppN2.tex:111 | both | `The point rule made a false adaptation on 4.72\%, 2.96\% and 6.34\% of all cells for Tent, EATA and SAR on the six-type grid and on 3.11\%, 2.81\% and` | s12_interval_value_by_type.py |  |
| I535 | suppN2.tex:111 | both | `On its worst type the share was 5.6\% to 17.8\% of the cells of that type.` | group chain |  |
| I536 | suppN2.tex:111 | both | `KGA with the radius from held-out types made none on any type of either grid.` | group chain |  |
| I537 | suppN2.tex:111 | both | `The direction holds by construction, because KGA then adapts on a subset of the cells on which the point rule adapts; only the size of the reduction i` | group chain |  |
| I538 | suppN2.tex:111 | both | `Its $t$ interval over types excludes zero for Tent and EATA on both grids and includes zero for SAR on both.` | group chain |  |
| I539 | suppN2.tex:111 | both | `The held-out-type radius is not what removes most false adaptations.` | group chain |  |
| I540 | suppN2.tex:111 | both | `KGA with the usual radius had already made only 3, 1 and 0 on the six-type grid and 0, 0 and 1 on the 15-type grid.` | s12_interval_value_by_type.py |  |
| I541 | suppN2.tex:111 | both | `The held-out-type radius mainly restores coverage, at a further regret of 0.36, 0.68 and 1.19 points (six types) and 0.04, 0.23 and 0.05 points (15 ty` | s12_interval_value_by_type.py |  |
| I542 | suppN2.tex:113 | main panel | `The interval did not lower regret.` | group chain |  |
| I543 | suppN2.tex:113 | both | `The point rule had lower regret than both KGA gates on all six panels, and its false adaptations were mostly small: they cost 0.31 to 0.69 points on a` | s12_interval_value_by_type.py | yes |
| I544 | suppN2.tex:113 | both | `With the held-out-type radius the interval removed at most 0.034 points of harm and gave up 0.22 to 1.33 points of further benefit; with the usual rad` | s12_interval_value_by_type.py |  |
| I545 | suppN2.tex:113 | 15-type grid | `The $t$ interval of the regret difference between the point rule and KGA with the held-out-type radius excludes zero for Tent and EATA on the 15-type ` | group chain |  |
| I546 | suppN2.tex:113 | both | `It includes zero for Tent and EATA on the six-type grid and for SAR on the 15-type grid, and for SAR on the six-type grid the answer depends on the so` | group chain |  |
| I547 | suppN2.tex:113 | both | `Always-adapt also had lower regret than KGA with the held-out-type radius for EATA (0.328 against 0.854 points) and SAR (0.034 against 1.345) on the s` | s12_interval_value_by_type.py |  |
| I548 | suppN2.tex:113 | main panel | `The case for the interval is therefore about how often, and on which types, the gate adapts wrongly, and not about regret.` | group chain |  |
| I549 | suppN2.tex:115 | main panel | `The lower part of Table~\ref{tab:fur-interval-value} shows why the interval abstains so often.` | group chain |  |
| I550 | suppN2.tex:115 | both | `The point prediction had the wrong sign on 7.9\%, 6.7\% and 9.6\% of cells for Tent, EATA and SAR on the six-type grid and on 6.7\%, 4.7\% and 2.3\% o` | s12_interval_value_by_type.py |  |
| I551 | suppN2.tex:115 | main panel | `KGA's interval must cover the size of the benefit and not only its sign.` | group chain |  |
| I552 | suppN2.tex:115 | both | `The share of wrong signs is known only after the fact, and on single types it reached 25.0\% (SAR, defocus blur).` | group chain |  |
| I553 | suppN2.tex:117 | main panel | `The worst type was identified after the outcomes were seen, so its share is a maximum, is biased upwards and carries no interval; a type has 360 cells` | group chain |  |
| I554 | suppN2.tex:117 | both | `No false adaptation on six or 15 types does not show a zero rate (Section~\ref{sec:fur-few-clusters}), and single random divisions of the types into f` | group chain |  |
| I555 | suppN2.tex:117 | both | `The held-out-type radius has no exact finite-sample guarantee, and its inclusion by type goes down to 34\%.` | group chain |  |
| I556 | suppN2.tex:117 | 15-type grid | `The 15-type grid comes from a campaign in which favourable results were sought, its SAR configuration is not the reference one, and 89\% of its SAR ce` | group chain |  |
| I557 | suppN2.tex:121 | both | `\caption{What the interval buys and what it costs, by corruption type, on the two CIFAR-10-C grids of Tables~\ref{tab:fur-type-six} and~\ref{tab:fur-t` | group chain |  |
| I558 | suppN2.tex:121 | both | `(2,160 and 1,350 cells per candidate; 360 and 90 cells per type).` | group chain |  |
| I559 | suppN2.tex:121 | main panel | `KGA adapts if prediction minus radius is positive: with the usual radius (D2) the residuals come from types also used in fitting, and with the held-ou` | group chain |  |
| I560 | suppN2.tex:121 | both | `Top: a false \ADAPT{} is an \ADAPT{} with $B \le 0$, given as a count and as a percentage of all cells, and for the type with the largest percentage o` | group chain |  |
| I561 | suppN2.tex:121 | both | `Bottom: cells on which the point rule's prediction has the wrong sign (positive with $B \le 0$, or not positive with $B > 0$).` | group chain |  |
| I562 | suppN2.tex:121 | main panel | `The worst type is chosen after seeing the outcomes, separately in each row, so its percentage is biased upwards and carries no interval.` | group chain |  |
| I563 | suppN2.tex:121 | main panel | `KGA with the held-out-type radius uses the point rule's predictor and adapts on a subset of its cells, so it cannot make more false adaptations; only ` | group chain |  |
| I564 | suppN2.tex:121 | both | `That reduction is 4.72, 2.96 and 6.34 points of cells (six types) and 3.11, 2.81 and 0.81 points (15 types) for Tent, EATA and SAR; the 95\% Student $` | s12_interval_value_by_type.py |  |
| I565 | suppN2.tex:121 | both | `The point rule has the lower regret on all six panels, but against KGA with the held-out-type radius the $t$ interval of that difference excludes zero` | group chain | yes |
| I566 | suppN2.tex:121 | both | `Always adapt also has lower regret than KGA with the held-out-type radius for EATA on both grids and for SAR on the six-type grid.` | group chain |  |
| I567 | suppN2.tex:121 | both | `No false adaptation on 6 or 15 types does not show a zero rate.` | group chain |  |
| I568 | suppN2.tex:121 | both | `Computed with scikit-learn 1.9.0, as Tables~\ref{tab:fur-type-six} and~\ref{tab:fur-type-fifteen}.` | group chain |  |
| I569 | suppN2.tex:121 | 15-type grid | `The 15-type grid is exploratory and its SAR configuration is not the reference one.` | group chain |  |
| I620 | tab_n10.tex:8-10, 27-29, 46-48 (S56) | main panel | `CIFAR-10-C Tent & 0 & 100 & 0.798 & 12.394 & 0.179 (32.0) & 0.182 [0.172, 0.197] & 100.0 \\` | s5_fold_assignment_sensitivity.py, s9_duplicate_cells.py; written by revision_r5_paper_support/make_tables.py | yes |
| I622 | tab_n14.tex:8-23, 26-41, 44-59 (S61) | main panel | `KGA, D1: random cells & 0.179 & 1094/334/732 & 0 & 90.5 & 81.1--96.1 & -- \\` | s7_unseen_type_designs.py; written by revision_r5_paper_support/make_tables.py |  |
| I623 | tab_n15.tex:8-23, 26-41, 44-59 (S62) | 15-type grid | `KGA, D1: random cells & 0.177 & 691/241/418 & 0 & 90.6 & 72.2--98.9 & -- \\` | s7_unseen_type_designs.py; written by revision_r5_paper_support/make_tables.py |  |
| I625 | tab_n18.tex:8-28, 31-39, 42-50, 53-58 (S65) | both | `Tent & Always adapt & 6 & $+0.618$ & [$+0.231$, $+0.954$] & [$+0.092$, $+1.145$] & $\bullet$ \\` | s10_few_cluster_intervals.py; written by revision_r5_paper_support/make_tables.py |  |
| I626 | tab_n19.tex:11-15, 18-22, 25-29, 40-42 (S66) | both | `Point rule & 102 (4.72) & 11.9 (JPEG) & 0.049 & 42 (3.11) & 16.7 (JPEG) & 0.065 \\` | s12_interval_value_by_type.py; written by revision_r5_paper_support/make_tables.py |  |

## Group `transfer`: 77 rows

Scripts: revision_r2 c3; revision_r3 t1; r5 s3, s13.

| Id | Place | Panel | Locating quotation | Script | Mixed |
|---|---|---|---|---|---|
| I003 | main.tex:69 | main panel | `Pooled inclusion of 90\% intervals was 86--91\% within that grid's nuisance factors, 50.5--60.7\% on unseen corruption types, and below nominal for un` | group chain |  |
| I014 | sec1_intro.tex:32 | main panel | `\item \rev{\textbf{Calibration was lost under most unseen shift types.}` | group chain |  |
| I015 | sec1_intro.tex:32 | main panel | `On CIFAR-10-C, pooled inclusion of nominal 90\% intervals was 86.1--91.4\% within the grid's nuisance factors (on ImageNet-C it was not reliable even ` | group chain | yes |
| I016 | sec1_intro.tex:32 | main panel | `Calibration also failed for unseen severities, adaptation strengths (Tent and EATA), domains and hospital groups (Table~\ref{tab:transfer}).` | group chain |  |
| I140 | sec8_results.tex:223 | main panel | `Stream seed & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 90.0--90.4 & 5 / 4,156 & Suppl.\ Table~S53 \\` | group chain |  |
| I141 | sec8_results.tex:224 | main panel | `Stream replicate & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 89.4--90.9 & 5 / 4,171 & Suppl.\ Table~S53 \\` | group chain |  |
| I142 | sec8_results.tex:225 | main panel | `Class-balance protocol & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 88.4--89.7 & 4 / 4,163 & Suppl.\ Table~S53 \\` | group chain |  |
| I143 | sec8_results.tex:226 | main panel | `Batch regime & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 86.1--91.4 & 7 / 3,797 & Suppl.\ Table~S53 \\` | group chain |  |
| I146 | sec8_results.tex:237 | main panel | `Severity & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 10.5--51.6 & 228 / 4,534 & Suppl.\ Table~S52 \\` | group chain |  |
| I147 | sec8_results.tex:239 | main panel | `Adaptation strength & CIFAR-10-C; Tent, EATA, SAR & $3 \times 2{,}160$ & 38.9--89.0 & 131 / 3,983 & Suppl.\ Table~S53 \\` | group chain |  |
| I148 | sec8_results.tex:247 | main panel | `\rev{In the first group pooled inclusion on CIFAR-10-C was 86.1--91.4\%, but with large batches held out it was 76.2\% for Tent and 71.1\% for EATA.` | t1_transfer_map.py, s3_split_sensitivity.py |  |
| I149 | sec8_results.tex:247 | main panel | `In the third group coverage failed, except for SAR with adaptation strength held out, the radius from held-out types, the ImageNet-C corruption types,` | group chain |  |
| I150 | sec8_results.tex:247 | main panel | `Wrong decisions followed the size of the benefits, not the coverage: for SAR at severity 1, 224 of 1,080 \ADAPT{} decisions were wrong.` | group chain |  |
| I151 | sec8_results.tex:247 | main panel | `Covering the missing severity through three other corruption types helped only in part (Supplementary Table~S67).` | group chain |  |
| I152 | sec8_results.tex:247 | main panel | `At severity 1 mean inclusion over 20 splits rose from 75.0 to 96.2\% for EATA and from 16.9 to 83.3\% for SAR, where false adaptations fell from 112 t` | c3_heldout_severity.py; s13_severity_cover_test.py |  |
| I153 | sec8_results.tex:247 | main panel | `At severity 5 inclusion stayed below 80\% in every split for all three candidates.` | s13_severity_cover_test.py |  |
| I165 | sec10_conclusion.tex:11 | main panel | `On CIFAR-10-C, pooled inclusion was near nominal within the grid's nuisance factors, although not for every level, and was lost on unseen corruption t` | group chain |  |
| I210 | suppC_F.tex:38 | main panel | `10.5--51.6\% on severities` | group chain |  |
| I353 | suppR.tex:152 | main panel | `They are not protected by the calibration guarantee once coverage fails, and Section~\ref{sec:add-small} shows that the point rule often errs when ben` | group chain |  |
| I354 | suppR.tex:152 | main panel | `A held-out type whose benefits were small would not be shielded in this way.` | group chain |  |
| I355 | suppR.tex:152 | main panel | `Section~\ref{sec:fur-severity} gives such a case: with severity~1 held out for SAR, 224 of 1,080 decisions were wrong.` | group chain |  |
| I356 | suppR.tex:152 | main panel | `Section~S23.11 examines a radius calibrated on corruption types that the fit has not seen.` | group chain |  |
| I430 | suppN.tex:158 | main panel | `Calibration did not transfer across severity on either benchmark (Table~\ref{tab:fur-severity}).` | group chain |  |
| I431 | suppN.tex:158 | main panel | `Pooled inclusion on CIFAR-10-C was 51.6\%, 42.2\% and 10.5\% for Tent, EATA and SAR, lower than with corruption types held out (60.7\%, 54.4\% and 50.` | c3_heldout_severity.py |  |
| I432 | suppN.tex:158 | main panel | `When severity 5 was held out, the models under-predicted the benefit by about 0.20 and inclusion fell to 4--12\%, but the sign was usually still right` | group chain |  |
| I433 | suppN.tex:158 | main panel | `When severity 1 was held out, the consequence was different for SAR: a model that had seen only severity 5, where SAR helps on every one of the 1,080 ` | group chain |  |
| I434 | suppN.tex:158 | main panel | `The gate did not abstain once.` | group chain |  |
| I435 | suppN.tex:160 | main panel | `Over 30 other splits, pooled CIFAR-10-C inclusion was 44.3--52.8\%, 21.3--46.2\% and 3.7--9.1\% for Tent, EATA and SAR, so the tabulated 10.5\% for SA` | group chain |  |
| I436 | suppN.tex:160 | main panel | `SAR adapted on all severity-1 cells every time, EATA made 169--551 false adaptations at severity 1 in six of the 30, and Tent made 1--25 wrong decisio` | group chain |  |
| I437 | suppN.tex:160 | main panel | `With the pinned library versions the CIFAR-10-C action and error counts of Table~\ref{tab:fur-severity} are unchanged, and pooled ImageNet-C inclusion` | group chain | yes |
| I438 | suppN.tex:162 | main panel | `SAR's 10.5\% is the lowest pooled inclusion of KGA intervals in the stored runs of this paper, although decision errors were more frequent on the Came` | group chain |  |
| I439 | suppN.tex:162 | main panel | `On severity-1 SAR cells the mean benefit is small (0.016), and one decision in five was wrong.` | group chain |  |
| I440 | suppN.tex:162 | main panel | `Section~\ref{sec:fur-heldout-more} tests whether development cells of the missing severity from other corruption types repair the gate; they do so onl` | group chain |  |
| I441 | suppN.tex:166 | main panel | `is applied here to every factor of the two grids` | group chain |  |
| I442 | suppN.tex:170 | main panel | `\caption{KGA with one level of each CIFAR-10-C factor held out (2,160 cells per candidate, pooled over levels; nominal 90\% intervals).` | group chain |  |
| I443 | suppN.tex:170 | main panel | `Brackets are 95\% percentile intervals from 2,000 resamples of condition groups with fitted models and radii held fixed. ''Strict'' means that the sco` | group chain |  |
| I444 | suppN.tex:170 | main panel | `Inclusion over splits is the lowest and highest value over 30 other development splits.` | group chain |  |
| I445 | suppN.tex:170 | main panel | `Values are a macOS rerun: SAR with the corruption type held out is 49.5\% here and 50.5\% in the stored Linux run of Table~11 of the main text.` | t1_transfer_map.py, s3_split_sensitivity.py |  |
| I446 | suppN.tex:182 | main panel | `The corruption-type rows reproduce the stored Linux run of Table~\ref{tab:add-family} exactly for Tent and up to two cells for EATA.` | group chain |  |
| I447 | suppN.tex:182 | main panel | `For SAR two types differ by more than a few cells, Gaussian noise most, where inclusion is 20.8\% here and 26.7\% there.` | group chain |  |
| I448 | suppN.tex:182 | main panel | `The boosted trees leave ties between equally good splits, and over 100 seeds that only break these ties the value ranged from 17.2\% to 42.5\%; it is ` | group chain |  |
| I449 | suppN.tex:184 | main panel | `On CIFAR-10-C, inclusion was 88.4--90.9\% when the stream seed, replicate or class-balance protocol was new, which this design cannot distinguish from` | t1_transfer_map.py, s3_split_sensitivity.py |  |
| I450 | suppN.tex:184 | main panel | `For a new batch regime it was 86.1--91.4\%, but with the large-batch level held out it was 76.2\% for Tent and 71.1\% for EATA.` | t1_transfer_map.py, s3_split_sensitivity.py |  |
| I451 | suppN.tex:184 | main panel | `It was far below nominal for a new corruption type or severity for all three candidates, and for a new adaptation strength for Tent (38.9\%) and EATA ` | t1_transfer_map.py, s3_split_sensitivity.py |  |
| I452 | suppN.tex:184 | main panel | `Wrong decisions were concentrated in a few levels and did not follow inclusion.` | group chain |  |
| I453 | suppN.tex:184 | main panel | `With severity 1 held out, SAR adapted on all 1,080 cells and 224 were wrong.` | group chain |  |
| I454 | suppN.tex:184 | main panel | `With aggressive updates held out, Tent had 7.6\% inclusion and 109 wrong decisions in 675 commitments.` | group chain |  |
| I455 | suppN.tex:188 | main panel | `Several values depend too much on the split or on ties to be read as point values: SAR on Gaussian noise; the wrong decisions of Tent and EATA with ag` | group chain |  |
| I470 | suppN.tex:216 | main panel | `The failures of Section~\ref{sec:fur-factors} for a new corruption type, a new severity and, for Tent and EATA, a new adaptation strength occurred in ` | group chain |  |
| I471 | suppN.tex:216 | main panel | `The wrong decisions, pooled over levels, were 1--33, 0--6 and 0--2 for Tent, EATA and SAR with the corruption type held out, 1--26, 0--554 and 224 in ` | group chain |  |
| I570 | suppN2.tex:128 | main panel | `At severity 1 mean inclusion in arm B rose from 75.0\% to 96.2\% for EATA and from 16.9\% to 83.3\% for SAR; for Tent it was near nominal already (90.` | s13_severity_cover_test.py |  |
| I571 | suppN2.tex:128 | main panel | `For SAR it stayed below 80\% in 10 of 20 splits, exactly those that score Gaussian noise, where inclusion was 11\% against 46\% in arm A.` | group chain |  |
| I572 | suppN2.tex:128 | main panel | `SAR's false adaptations fell from 112 per split on average (3 to 221) to 0.25 (0 to 1).` | group chain |  |
| I573 | suppN2.tex:128 | main panel | `Only SAR shows such a reduction, since Tent and EATA made no false adaptation at severity 1 in arm A.` | group chain |  |
| I574 | suppN2.tex:128 | main panel | `It had a price: the gate abstained on 350 of 540 cells on average, and SAR's mean regret rose from 0.067 to 0.293 points, above that of always-adapt i` | group chain |  |
| I575 | suppN2.tex:128 | main panel | `The point rule still adapted on every non-beneficial SAR cell, so the reduction comes from abstention and not from a better predictor.` | group chain |  |
| I576 | suppN2.tex:130 | main panel | `At severity 5 the repair failed.` | group chain |  |
| I577 | suppN2.tex:130 | main panel | `Mean inclusion rose to 30.4\%, 25.5\% and 12.7\% for Tent, EATA and SAR but was below 80\% in every split, and for SAR it fell in 6 of 20.` | s13_severity_cover_test.py |  |
| I578 | suppN2.tex:130 | main panel | `Mean false adaptations rose from 2.00 to 3.50 for Tent (the largest count from 4 to 21) and from 0 to 0.25 for EATA, and mean regret rose from 0.026 t` | group chain |  |
| I579 | suppN2.tex:130 | main panel | `SAR benefits on every cell of this severity, and every arm adapted on all of them.` | group chain |  |
| I580 | suppN2.tex:130 | main panel | `Taking the radius from the scored severity alone (arm B2) is not a general improvement.` | group chain |  |
| I581 | suppN2.tex:130 | main panel | `At severity 5 it raised mean inclusion further, but to 85\% in no split, and at severity 1 it lowered mean inclusion below that of arm B and brought b` | group chain |  |
| I582 | suppN2.tex:136 | main panel | `\caption{A severity that calibration covers only through other corruption types (CIFAR-10-C, severities 1 and 5).` | group chain |  |
| I583 | suppN2.tex:136 | main panel | `Three of the six types are cover types and the other three are scored, in all 20 ways; every arm is scored on the same 540 cells of the scored severit` | group chain |  |
| I584 | suppN2.tex:136 | main panel | `Arm A is developed on all six types at the other severity (1,080 cells).` | group chain |  |
| I585 | suppN2.tex:136 | main panel | `Arm B adds the 540 cells of the cover types at the scored severity.` | group chain |  |
| I586 | suppN2.tex:136 | main panel | `Arm B2 has the predictor of B, with the radius taken only from B's calibration cells of the scored severity (110--200 cells, in 11--20 groups of ten d` | group chain |  |
| I587 | suppN2.tex:136 | main panel | `Entries are the mean [minimum, maximum] over the 20 splits.` | group chain |  |
| I588 | suppN2.tex:136 | main panel | `Inclusion is the percentage of scored cells whose benefit $B$ lies within the radius of the prediction (nominal 90\%), and the next column counts the ` | group chain |  |
| I589 | suppN2.tex:136 | main panel | `A false \ADAPT{} is an \ADAPT{} with $B \le 0$, counted per 540 cells.` | group chain |  |
| I590 | suppN2.tex:136 | main panel | `At severity 1, arm B repairs inclusion for EATA and only partly for SAR, which stays below 80\% in 10 of 20 splits; in arm B2 inclusion is below 80\% ` | s13_severity_cover_test.py |  |
| I591 | suppN2.tex:136 | main panel | `The drop in SAR's false adaptations comes with more abstention and higher regret, above that of always adapt in 16 of 20 splits of arm B.` | group chain |  |
| I592 | suppN2.tex:136 | main panel | `At severity 5 mean inclusion rises but stays below 80\% in every split of arm B (for SAR it falls in 6 of 20), and mean regret and mean false adaptati` | group chain |  |
| I593 | suppN2.tex:136 | main panel | `Computed with scikit-learn 1.9.0, one role assignment per split and one regressor seed.` | group chain |  |
| I617 | tab_n5.tex:5-13 (S52) | main panel | `CIFAR-10-C & Tent & 1 & 90.8 [87.4, 93.8] & 0.0132 & 0.0293 & 121/0 & 0 / 0 \\` | c3_heldout_severity.py; written by revision_r5_paper_support/make_tables.py | yes |
| I618 | tab_n6.tex:7, 9-15 (S53) | main panel | `In-distribution, six folds$^{\dagger}$ & 6 & 90.3 [88.1, 92.4] & 89.6 [87.2, 91.7] & 89.1 [87.1, 91.1] & 1/1445 & 0/1308 & 1/1454 & 87.1--92.9 & 88.2-` | t1_transfer_map.py, s3_split_sensitivity.py; written by revision_r5_paper_support/make_tables.py |  |
| I627 | tab_n20.tex:7-12, 14-19, 21-26 (S67) | main panel | `Tent & 1 & A & 90.8 [87.2, 94.4] & 0 & 0.00 [0, 0] & 0.284 [0.073, 0.495] & 0.111 [0.039, 0.183] & 1.502 [0.985, 2.019] \\` | s13_severity_cover_test.py; written by revision_r5_paper_support/make_tables.py |  |

## Group `controls`: 50 rows

Scripts: revision_r2 c1, c2; revision_r3 t2; necessity_nn.py; beta_sweep.py; episode_beta.py; r5 s2.

| Id | Place | Panel | Locating quotation | Script | Mixed |
|---|---|---|---|---|---|
| I154 | sec8_results.tex:247 | main panel | `Budgets from past labeled deployments also lose coverage on unseen types and severities (Supplementary Section~S23.3).}` | episode_beta.py, s2_episode_budget_ranges.py |  |
| I155 | sec9_limitations.tex:7 | main panel | `\rev{A single percentile of the development residuals of the same grid gave too small a budget in most tests and is not used (Supplementary Sections~S` | group chain |  |
| I156 | sec9_limitations.tex:7 | main panel | `The budget of Section~\ref{sec:frontier-limits} is built differently, from held-out corruption types, and rests on a stated transfer assumption.}` | group chain |  |
| I203 | suppB.tex:417 | main panel | `The ranges reported in that draft (1.4--50$\times$ undersizing, 24--73\% proxy interval violations, and 0.4--16.6\% decision errors on CIFAR-10-C) wer` | group chain |  |
| I204 | suppB.tex:417 | main panel | `\rev{Section~\ref{sec:add-realgrid} also declares a benefit-scale budget from development cells, but as the largest of five percentiles, each from a h` | group chain |  |
| I211 | suppC_F.tex:39 | main panel | `\leavevmode\rev{Benefit-scale budget from labeled history (retrospective)} & \leavevmode\rev{Table~\ref{tab:fur-episode}; history exchangeable with th` | episode_beta.py, s2_episode_budget_ranges.py |  |
| I212 | suppC_F.tex:40 | main panel | `\leavevmode\rev{Empirical analogue of the non-identifiable configuration (retrospective)} & \leavevmode\rev{Table~\ref{tab:fur-necessity}; eleven feat` | necessity_nn.py | yes |
| I392 | suppN.tex:18 | main panel | `Cells / laws & 6,480 / 648 & 405 / 81 \\` | necessity_nn.py |  |
| I393 | suppN.tex:19 | main panel | `Indistinguishable law pairs, same method & 1,450 & 230 \\` | group chain |  |
| I394 | suppN.tex:20 | main panel | `\quad of which both signs resolved & 1,023 & 169 \\` | group chain |  |
| I395 | suppN.tex:21 | main panel | `\quad of which opposite sign & 0 & 3 \\` | group chain |  |
| I396 | suppN.tex:23 | main panel | `Matched cell pairs, both signs resolved & 252,552 & 9,901 \\` | group chain |  |
| I397 | suppN.tex:24 | main panel | `\quad opposite sign & 1,572 (0.62\%) & 1,588 (16.0\%) \\` | group chain |  |
| I398 | suppN.tex:25 | main panel | `\quad expected under the permutation null & 14.9\% & 24.0\% \\` | group chain |  |
| I399 | suppN.tex:30 | main panel | `Such pairs exist on ImageNet-C and not on CIFAR-10-C (Table~\ref{tab:fur-necessity}).` | necessity_nn.py | yes |
| I400 | suppN.tex:32 | main panel | `Among matched cells, opposite signs occur far less often than under the permutation null, about 24 times less on CIFAR-10-C and 1.5 times less on Imag` | necessity_nn.py | yes |
| I401 | suppN.tex:38 | main panel | `On the panel used by the earlier draft the recorded ranges were reproduced up to small platform differences: the declared budget was too small by a fa` | group chain |  |
| I402 | suppN.tex:38 | main panel | `That panel differs from the current one only in its SAR records; the Tent and EATA records are identical.` | group chain |  |
| I403 | suppN.tex:38 | main panel | `One of its five SAR stream seeds had been produced under a different software stack, could not be reproduced, and differed sharply from the other four` | group chain |  |
| I404 | suppN.tex:38 | main panel | `All five SAR seeds were therefore rerun under one pinned stack, and the current panel, like every CIFAR-10-C SAR result in this paper, uses that rerun` | group chain |  |
| I405 | suppN.tex:38 | main panel | `On the current panel the corresponding ranges are a factor of 1.3 to 6.5, 25.6--68.1\% and 0.14--16.53\%.` | group chain |  |
| I406 | suppN.tex:38 | main panel | `The factors above 6.5 do not recur.` | group chain |  |
| I407 | suppN.tex:38 | main panel | `The conclusion of Section~\ref{sec:withdrawn-proxy} is unchanged: a budget taken from development cells of the same grid is violated on a quarter to t` | group chain |  |
| I409 | suppN.tex:103 | main panel | `When history and deployment differed in nothing, in the stream seed, in the class-balance protocol or in batch size, average coverage on CIFAR-10-C wa` | episode_beta.py, s2_episode_budget_ranges.py |  |
| I410 | suppN.tex:103 | main panel | `It fell when the deployment came from an unseen adaptation method (84.8--88.0\%), adaptation strength (73.6--81.9\%), corruption type (61.3--77.5\%) o` | group chain |  |
| I411 | suppN.tex:103 | main panel | `The averages hide large differences between levels: with severity 5 held out coverage was 8.7\% and 10.0\% for the two margins, and with severity 1 he` | group chain |  |
| I412 | suppN.tex:103 | main panel | `With fewer than nine histories the conformal rank gives no finite budget at this level, and by Proposition~\ref{prop:history-length} no nonrandomized ` | group chain |  |
| I413 | suppN.tex:105 | main panel | `Covariate-weighted calibration raised coverage under the larger CIFAR-10-C shifts at the cost of commitments.` | group chain |  |
| I414 | suppN.tex:105 | main panel | `On unseen severity, coverage was 100\% with no commitment at all.` | group chain |  |
| I415 | suppN.tex:105 | main panel | `On unseen method and strength it was 90.2\% and 95.1\% with about a third fewer commitments.` | group chain |  |
| I416 | suppN.tex:105 | main panel | `On unseen corruption type it stayed below nominal, at 85.7\% on average and 46.6\% for defocus blur, while yield fell from 64.7\% to 23.9\%.` | episode_beta.py, s2_episode_budget_ranges.py |  |
| I417 | suppN.tex:105 | main panel | `And a label-free score of how separable the deployment evidence is from the history evidence was negatively correlated with realized coverage (Pearson` | group chain |  |
| I418 | suppN.tex:136 | main panel | `On CIFAR-10-C the benefit predictor is very accurate ($R^2$ above 0.99 on scored cells), which invites the question of whether the pipeline could prod` | c1_label_shuffle.py, c2_noise_features.py |  |
| I419 | suppN.tex:136 | main panel | `Two controls on the primary design (per-seed fits, random cell folds, the primary regressor settings) answer it.` | group chain |  |
| I420 | suppN.tex:136 | main panel | `Random cell folds are not group-disjoint: the repeat of a scored condition can be in the fitting or calibration set; Section~\ref{sec:add-coverage} sh` | group chain |  |
| I421 | suppN.tex:136 | main panel | `In the first, the measured benefits of the fitting and calibration cells were permuted within candidate and stream seed, so that the features carry no` | group chain |  |
| I422 | suppN.tex:136 | main panel | `Each control was repeated with ten seeds, and Table~\ref{tab:fur-controls} reports means.` | group chain |  |
| I423 | suppN.tex:140 | main panel | `\caption{Negative controls on the primary CIFAR-10-C design (2,160 cells per candidate; control rows are means over ten seeds).` | group chain |  |
| I424 | suppN.tex:140 | main panel | `Regret is in percentage points; always-freeze has regret 12.39, 13.13 and 14.05 for Tent, EATA and SAR.` | c1_label_shuffle.py, c2_noise_features.py |  |
| I425 | suppN.tex:145 | main panel | `With permuted benefits or noise features the predictor has no skill ($R^2$ between $-0.19$ and $-0.16$), the calibrated radius widens from about 0.02 ` | group chain |  |
| I426 | suppN.tex:145 | main panel | `The calibration step therefore does what it should when the predictor is uninformative: inclusion stays near 90\% and commitments nearly vanish.` | group chain |  |
| I427 | suppN.tex:145 | main panel | `The gate still issued \ADAPT{} on 2--3\% of cells, and 11--37\% of those decisions were wrong, against shares of non-beneficial cells of 33.4\%, 25.9\` | group chain |  |
| I428 | suppN.tex:145 | main panel | `Adding eleven irrelevant columns to the real features changed little: the radius grew by 2--4\%, mean \ADAPT{} and \FREEZE{} counts changed by at most` | c1_label_shuffle.py, c2_noise_features.py |  |
| I429 | suppN.tex:145 | main panel | `The zero for Tent belongs to the reported fold assignment (Section~\ref{sec:fur-stability}).` | group chain |  |
| I457 | suppN.tex:196 | main panel | `\caption{Primary CIFAR-10-C design under ten other regressor seeds and ten other fold assignments (2,160 cells per candidate; lowest to highest value)` | group chain |  |
| I458 | suppN.tex:196 | main panel | `It used other library versions, and its SAR inclusion (89.5\%) lies just below the ten-seed range.` | t2_seed_sensitivity.py |  |
| I461 | suppN.tex:208 | main panel | `In the 20 refits of Table~\ref{tab:fur-seeds} no run had more than two wrong decisions in 2,160, and the order of KGA's regret against the fixed polic` | t2_seed_sensitivity.py |  |
| I615 | tab_n3.tex:5-12 (S50) | main panel | `CIFAR-10-C & Nothing (random split) & 90.3 [89.8, 91.3] & 90.7 [90.3, 90.9] & 64.8 & 91.0 & 64.8 \\` | episode_beta.py, s2_episode_budget_ranges.py; written by revision_r5_paper_support/make_tables.py | yes |
| I616 | tab_n4.tex:5-8, 10-13, 15-18 (S51) | main panel | `Tent & Recorded features and benefits & +0.992 & 0.0234 & 90.4 & 1094/333/733 & 0.0 & 0.18 \\` | c1_label_shuffle.py, c2_noise_features.py; written by revision_r5_paper_support/make_tables.py |  |
| I619 | tab_n8.tex:7-12 (S55) | main panel | `\ADAPT{} & 1094 & 1088--1096 & 1082--1100 & 1207 & 1197--1207 & 1208--1236 & 1430 & 1413--1430 & 1409--1430 \\` | t2_seed_sensitivity.py; published columns from the canonical panel; written by revision_r5_paper_support/make_tables.py |  |
